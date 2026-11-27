from __future__ import annotations
import dataclasses, os, time, uuid, threading, math, wave, fcntl
from pathlib import Path
from .core import (Limits, EditorError, WallClockAbort, LocalAuKServer, atomic_json, atomic_bytes, sha256_file,
 scoped_limits, probe_audio, prepare_audio, validate_output, decode_response, command, utc_now, normalized_tokens,
 _quote_words)
from .policy import plan_request, RETRYABLE, PROFILES
from .qa import SemanticQAGate
from .segment import normalize_recording, verify_alignment, verify_segment_in_context, splice
from .transplant import insert_transplant, localized_transplant
from .diagnostics import outside_interval_pcm_exact, classify_transcript_disagreement
from .seam import seam_report
from .nvdel_surgical import remove_nonverbal
from .trimdelete import boundary_estimate, candidate_cuts, trim_delete
from .stylefix import prosody_transplant
from .enhance import run_voice_enhancer

# 2026-12-04 (engineer small-word report; owner approved the fit-layer fix with his
# 'Fix' reply Dec 4): localized replace/insert fits that fail inside the requested
# interval now retry with the interval auto-widened up to this cap per side before
# failing closed. Only room tone outside the requested interval is regenerated
# (neighbor words stay protected by their ASR bounds), the output stays frame-exact,
# every candidate faces the unchanged splice + transcript + speaker QA, and the
# splice record reports the effective interval for listening review.
LOCALIZED_AUTO_WIDEN_SECONDS = 1.0

@dataclasses.dataclass
class Result:
 request_id: str
 outcome: str
 technical_success: bool
 automatic_qa_pass: bool
 semantic_success: bool | None
 output_path: str | None
 reason: str | None
 profile: str
 latency_seconds: float
 attempts: list
 request_dir: str

class ReliabilityWorker:
 """Single-worker backend with bounded retries and isolated request artifacts."""
 def __init__(self, adapter, root, *, limits=Limits(), semantic_gate=None, runtime_profile=None, max_attempts=3,
              experimental_context_readback=False):
  if max_attempts not in (1,2,3): raise ValueError('max_attempts must be 1-3')
  self.adapter=adapter;self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
  self.limits=limits;self.gate=semantic_gate or SemanticQAGate();self.runtime_profile=runtime_profile or {}
  self.max_attempts=max_attempts;self.lock=threading.Lock();self.deadline=None
  # Experimental and unvalidated on real audio (ASR word times are approximate): a constructor-only
  # switch, never a request parameter. Off in production; requests that ask for it are refused.
  self.experimental_context_readback=bool(experimental_context_readback)
  # Worker-owned flow registry: corrected-transcript session keys live here, inside
  # the worker's runs root, so verification never follows a caller-supplied path.
  self.flow_registry=self.root/'.flow-registry';self.flow_registry.mkdir(exist_ok=True)
  try:os.chmod(self.flow_registry,0o700)
  except OSError:pass
  self.lockfile=(self.root/'.worker.lock').open('a+')
  try:fcntl.flock(self.lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError as exc:
   self.lockfile.close();raise EditorError('worker_busy','Another process owns this backend root.') from exc
 def set_deadline(self, budget_seconds):
  if budget_seconds is None:self.deadline=None;return
  if not isinstance(budget_seconds,(int,float)) or not math.isfinite(budget_seconds) or budget_seconds<=0:
   raise ValueError('wall_clock_budget_seconds must be a positive finite number of seconds.')
  self.deadline=time.monotonic()+budget_seconds
 def edit_audio(self, input_audio, mode, operation, parameters):
  if not self.lock.acquire(False): raise EditorError('worker_busy','One edit already runs in this worker.')
  try: return self._edit(input_audio,mode,operation,parameters)
  finally:self.lock.release()
 def _edit(self, input_audio, mode, operation, p):
  # v033: evidence-bounded scope for nonverbal_remove (see core.scoped_limits); all
  # other operations keep the default conservative caps. Scoped limits flow through
  # preparation, planning and output validation for this request only.
  limits=scoped_limits(self.limits, operation)
  p=dict(p);profile=p.get('profile','base_f32')
  if profile not in PROFILES: raise EditorError('unknown_profile','Use base_f32, base_q8 or flash_f16.')
  if p.get('readback_context_seconds') is not None and not self.experimental_context_readback:
   raise EditorError('experimental_readback_disabled','Context readback is experimental and disabled in this worker; use the human-confirmed wider-window flow.')
  source=Path(input_audio).resolve();meta=probe_audio(source,limits);digest=sha256_file(source)
  start=p.get('segment_start_seconds',0) if mode=='transcript_editor' else p.get('start_seconds',0)
  end=p.get('segment_end_seconds') if mode=='transcript_editor' else p.get('end_seconds')
  whole_clip=mode=='transcript_editor' and p.get('segment_scope')=='whole_clip'
  if whole_clip:
   if float(start)!=0 or (end is not None and abs(float(end)-meta['duration_seconds'])>.02):
    raise EditorError('whole_clip_interval','Whole-clip scope must use start 0 and the full clip duration.')
   end=meta['duration_seconds']
  if mode=='transcript_editor' and end is None: raise EditorError('missing_interval','Transcript editing requires explicit segment_start/end_seconds.')
  localized=mode=='transcript_editor' and not whole_clip
  if localized:
   src_txt=p.get('source_text','');seg_txt=p.get('segment_text','')
   if not seg_txt or src_txt.count(seg_txt)!=1:
    raise EditorError('localized_segment_not_unique','Localized edits need segment_text to occur exactly once in source_text.')
   full_edited=src_txt.replace(seg_txt,p.get('edited_segment_text',''),1)
   single_word_replace=(operation=='replace'
    and p.get('instruction_style','replace_prompt')=='replace_prompt'
    and len(normalized_tokens(p.get('original_text','')))==1)
  rid=uuid.uuid4().hex;folder=self.root/rid;folder.mkdir()
  request_started=time.monotonic();attempts=[];selected=None;technical=False;qa_pass=False;reason=None
  atomic_json(folder/'request.json',{'id':rid,'mode':mode,'operation':operation,'parameters':p,
    'source_sha256':digest,'source_path':str(source),'runtime_profile':self.runtime_profile,'created_at':utc_now()})
  prepared=folder/'input.wav'
  try:
   prep=prepare_audio(source,prepared,start,end,limits)
   plan=plan_request(mode,operation,p,prep['signal']['duration_seconds'],limits)
   if sha256_file(source)!=digest:raise EditorError('source_changed','Source changed during preparation.')
   if mode=='transcript_editor':
    verify_alignment(prepared,p,self.gate.transcriber,flow_registry=self.flow_registry,
     context_check=(lambda:verify_segment_in_context(source,p,self.gate.transcriber,float(start),float(end),folder,limits)) if self.experimental_context_readback else None)
  except Exception as exc:
   atomic_json(folder/'preflight_failure.json',{'reason':getattr(exc,'code',type(exc).__name__),'message':str(exc)})
   exc.request_dir=str(folder)
   raise
  full=folder/'normalized-source.wav'
  if mode=='transcript_editor':full_duration=normalize_recording(source,full,limits)
  if localized:
   # Localized edits generate from the full clip (speaker context intact) and
   # transplant the changed phrase back into the verified interval. The old
   # standalone-segment generation lost speaker identity (A/B 2026-10-17).
   plan_full=plan_request(mode,operation,{**p,'segment_scope':'whole_clip','segment_text':src_txt,
    'edited_segment_text':full_edited},full_duration,limits)
   gen_input=full;active_plan=plan_full
  else:
   gen_input=prepared;active_plan=plan
  if operation=='nonverbal_remove' and not localized and self.gate.transcriber is not None:
   # Surgical tonal-hum removal (v034): DSP on the source - free hum excised, overlap hum
   # comb-notched - with no speech resynthesis (vendor regeneration garbles words, W3 3/17).
   # Falls back to the vendor path when no tonal hum is detected in the clip.
   try:
    _obs=self.gate.transcriber(prepared)
    _words=(_obs.get('words') if isinstance(_obs,dict) else None) or []
    _spans=[(float(w.get('start',0)),float(w.get('end',0))) for w in _words if isinstance(w,dict)]
    _surg_path=folder/'surgical.wav'
    _surg=remove_nonverbal(prepared,_surg_path,_spans)
   except Exception as _surg_exc:
    _surg={'hum_detected':False,'error':getattr(_surg_exc,'code',type(_surg_exc).__name__)}
   if _surg.get('hum_detected'):
    began=time.monotonic()
    record={'attempt':1,'seed':plan['seed'],'model_profile':profile,'runtime_profile':self.runtime_profile,
      'started_at':utc_now(),'technical_success':True,'automatic_qa_pass':False,'failure_reason':None,
      'artifact_paths':[str(_surg_path)],'plan':dict(plan),'selected':False,'surgical':_surg,
      'mechanism':'dsp_excise_comb_notch_no_resynthesis','requested_target_seconds':plan['target_seconds']}
    try:
     validate_output(_surg_path,_surg['out_duration'],limits)
     qa=self.gate.check(prepared,_surg_path,plan);record['qa']=qa
     qa_pass=qa['automatic_pass'];record['automatic_qa_pass']=qa_pass
     if qa_pass:record['selected']=True
     else:record['failure_reason']='qa_unverified' if qa['unverified'] else 'qa_failed'
    except Exception as exc:
     record['technical_success']=False;record['failure_reason']=getattr(exc,'code',type(exc).__name__)
     record['error_detail']=str(exc)[:1800];qa_pass=False
    record['latency_seconds']=time.monotonic()-began
    ad=folder/'attempt-01';ad.mkdir(exist_ok=True)
    atomic_json(ad/'attempt.json',record);atomic_json(folder/'attempts.json',[record])
    result=Result(rid,'qa_pass_review_pending' if qa_pass else 'review_required',True,qa_pass,None,
     str(_surg_path) if qa_pass else None,record['failure_reason'],profile,time.monotonic()-request_started,[record],str(folder))
    atomic_json(folder/'result.json',dataclasses.asdict(result));return result
  if mode=='voice_enhancer':
   # Adaptive enhancement (v0.5.0, enhance.py): measured analysis decides bypass/light/full;
   # generative cleanup runs in overlapped chunks with per-chunk length restore and a
   # raised-cosine stitch, the result is blended against the dry source, mastered to the
   # loudness target with true-peak limiting, restored sample-exact, then gated by the
   # same immutable transcript + speaker checks as every other mode.
   return run_voice_enhancer(self,source,folder,rid,plan,profile,p,limits,request_started)
  if mode=='transcript_editor' and operation=='delete' and whole_clip and self.gate.transcriber is not None:
   # Boundary-delete DSP trim (v0.4.0, see trimdelete.py): candidate cuts around the ASR
   # boundary, each gated by the standard transcript+speaker checks, first pass selected.
   # No model call, no resynthesis. Falls through to the vendor verbatim path when the
   # delete is mid-segment or no candidate passes; the evaluation is recorded either way.
   try:
    _obs=self.gate.transcriber(prepared)
    _words=(_obs.get('words') if isinstance(_obs,dict) else None) or []
    _est=boundary_estimate(_words,p.get('segment_text',''),p.get('text',''))
   except Exception:
    _est=None
   if _est is not None:
    began=time.monotonic()
    record={'attempt':1,'seed':plan['seed'],'model_profile':profile,'runtime_profile':self.runtime_profile,
      'started_at':utc_now(),'technical_success':True,'automatic_qa_pass':False,'failure_reason':None,
      'artifact_paths':[],'plan':dict(plan),'selected':False,
      'mechanism':'dsp_boundary_trim_candidate_selection',
      'trim':{'direction':_est['direction'],'estimate_seconds':_est['estimate'],'candidates':[]}}
    _selected=None
    for _ci,_cut in enumerate(candidate_cuts(_est['direction'],_est['estimate'],meta['duration_seconds'])):
     _cand=folder/('trim-candidate-%02d.wav'%_ci)
     try:
      _ti=trim_delete(prepared,_cand,_cut,_est['direction'])
      validate_output(_cand,_ti['out_duration'],limits)
      _cqa=self.gate.check(prepared,_cand,plan)
      _ce={'cut_seconds':_cut,'qa_pass':_cqa['automatic_pass'],'qa':_cqa}
      record['trim']['candidates'].append(_ce);record['artifact_paths'].append(str(_cand))
      if _cqa['automatic_pass']:
       _selected=str(_cand);_ce['selected']=True;break
     except Exception as _cand_exc:
      record['trim']['candidates'].append({'cut_seconds':_cut,'error':getattr(_cand_exc,'code',type(_cand_exc).__name__)})
    record['latency_seconds']=time.monotonic()-began
    if _selected is not None:
     record['selected']=True;record['automatic_qa_pass']=True
     ad=folder/'attempt-01';ad.mkdir(exist_ok=True)
     atomic_json(ad/'attempt.json',record);atomic_json(folder/'attempts.json',[record])
     result=Result(rid,'qa_pass_review_pending',True,True,None,_selected,None,profile,time.monotonic()-request_started,[record],str(folder))
     atomic_json(folder/'result.json',dataclasses.asdict(result));return result
    # No candidate passed: keep the evaluation on record and fall through to the vendor path.
    record['failure_reason']='trim_no_candidate_passed'
    atomic_json(folder/'trim-delete.json',record)
  for number in range(1,self.max_attempts+1):
   if self.deadline is not None and time.monotonic()>=self.deadline:
    raise WallClockAbort(f'Wall-clock budget exhausted before attempt {number} of request {rid}.')
   if hasattr(self.adapter,'deadline'):self.adapter.deadline=self.deadline
   ad=folder/f'attempt-{number:02d}';ad.mkdir();began=time.monotonic()
   active_plan['seed']=(p.get('seed',42)+number-1)%(2**31)
   template_fallback_used=False
   template_primary=False
   if localized and single_word_replace and active_plan.get('operation')!='custom':
    # 2026-12-04 (Dec 3 GPU regression 0/6 localized replace; Dec 4 engineer report:
    # and/or/the/a/in/on "most of the time" keep the old word): the Replace-span phrasing
    # loses to the acoustic copy prior on short reduced function words - the full-clip
    # donor literally speaks the old word. Single-word localized replaces now generate
    # with the vendor zero-shot template phrasing from the first attempt (12/12 exact
    # transcripts at whole-sentence scope, v0.2.9; 9/12 deletes, v0.4.0). The localized
    # splice still takes only the changed phrase, so unchanged audio - background
    # noise/music included - stays byte-exact, unlike the whole_clip "re-speak the line"
    # workaround, which replaces the entire recording. Expected transcript and every
    # splice/transcript/speaker gate are unchanged.
    _sw_instruction=f"Say the following with the same voice: {_quote_words(full_edited)}"
    if len(_sw_instruction)<=4000:
     active_plan['operation']='custom';active_plan['instruction']=_sw_instruction
   if localized and single_word_replace and active_plan.get('operation')=='custom':template_primary=True
   record={'attempt':number,'seed':active_plan['seed'],'model_profile':profile,'runtime_profile':self.runtime_profile,
      'started_at':utc_now(),'technical_success':False,'automatic_qa_pass':False,'failure_reason':None,
      'artifact_paths':[],'plan':dict(active_plan),'selected':False}
   if template_primary:record['template_primary']='single_word_replace_zeroshot_template'
   raw=ad/'raw.wav';out=ad/'output.wav'
   try:
    response,timing=self.adapter.run(profile,gen_input,active_plan);record['model_timing']=timing
    # Runtime evidence: keep every non-audio response field (e.g. effective option echoes,
    # rtf/wall_ms) for the attempt record; audio bytes are captured separately below.
    record['server_response_meta']={k:(v if isinstance(v,(str,int,float,bool,type(None))) else str(v)[:500]) for k,v in response.items() if k!='audio'} if isinstance(response,dict) else None
    atomic_bytes(raw,decode_response(response,self.limits));record['artifact_paths'].append(str(raw))
    checks=validate_output(raw,active_plan['target_seconds'],limits)
    if checks['signal']['near_full_scale_fraction']>.005:raise EditorError('clipped_output','Clipping exceeds application QA threshold.')
    if checks['signal']['rms_dbfs']< -55:raise EditorError('quiet_output','Output is below application audibility threshold.')
    command(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(raw),'-c:a','pcm_s16le','-y',str(out)],timeout=self.limits.ffmpeg_timeout)
    validate_output(out,active_plan['target_seconds'],limits);record['artifact_paths'].append(str(out))
    if mode=='transcript_editor' and whole_clip:
     final=out;record['splice']={'skipped':'whole_clip scope: the output replaces the entire clip; unchanged-region identity is not applicable'}
    elif mode=='transcript_editor':
     final=ad/'spliced.wav'
     _measured=p.get('changed_span_words') if p.get('alignment_source') in ('user_corrected','asr_accepted') else None
     try:
      record['splice']=localized_transplant(full,out,self.gate.transcriber,float(start),float(end),src_txt,full_edited,final,measured_span=_measured,reviewed_span= p.get('reviewed_span_words') if _measured else None,auto_widen_seconds=LOCALIZED_AUTO_WIDEN_SECONDS)
     except EditorError as _tm:
      if not (_tm.code in ('transplant_generation_mismatch','transplant_duration_mismatch')
              and operation=='replace' and not template_fallback_used
              and p.get('instruction_style','replace_prompt')=='replace_prompt'):
       raise
      template_fallback_used=True
      # 2026-12-02 (Nov 27 staging report): the Replace phrasing regenerated the OLD words
      # ('goddess'->'spirit' kept 'goddess'; 'my higher self'->'your inner voice' unchanged;
      # confirmed not the port by feeding the prototype's own input, 3 seeds each). Retry with
      # the vendor zero-shot template phrasing that fixed whole-sentence replace blends
      # (v0.2.9: 12/12 exact transcripts) and deletes (v0.4.0: 9/12 on the previously failing
      # cases). The candidate faces the identical localized splice and transcript+speaker gate
      # before it can be selected; a miss keeps the original failure.
      # 2026-12-04 (Dec 3 GPU regression: the once-per-request, same-seed fallback fired on 2
      # of 6 replace cases and rescued neither; duration mismatch, the dominant failure, never
      # triggered it): the fallback is now per attempt, uses a FRESH seed (the seed that just
      # failed is never reused), and also fires on transplant_duration_mismatch - a different
      # phrasing paces the donor differently, another frame-exact fit chance.
      _fb_instruction=f"Say the following with the same voice: {_quote_words(full_edited)}"
      if len(_fb_instruction)>4000:
       record['template_fallback']={'mechanism':'zeroshot_template_phrasing','skipped':'instruction_over_4000_char_cap'}
       raise
      _fb_plan=dict(active_plan);_fb_plan['operation']='custom';_fb_plan['instruction']=_fb_instruction
      _fb_plan['seed']=(active_plan['seed']+1000003)%(2**31)
      _fb_resp,_fb_timing=self.adapter.run(profile,gen_input,_fb_plan)
      record['template_fallback']={'mechanism':'zeroshot_template_phrasing','instruction':_fb_instruction,
       'seed':_fb_plan['seed'],'model_timing':_fb_timing}
      _fb_raw=ad/'raw-template.wav';_fb_out=ad/'output-template.wav'
      atomic_bytes(_fb_raw,decode_response(_fb_resp,self.limits));record['artifact_paths'].append(str(_fb_raw))
      _fb_checks=validate_output(_fb_raw,active_plan['target_seconds'],limits)
      if _fb_checks['signal']['near_full_scale_fraction']>.005:raise EditorError('clipped_output','Clipping exceeds application QA threshold.')
      if _fb_checks['signal']['rms_dbfs']< -55:raise EditorError('quiet_output','Output is below application audibility threshold.')
      command(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(_fb_raw),'-c:a','pcm_s16le','-y',str(_fb_out)],timeout=self.limits.ffmpeg_timeout)
      validate_output(_fb_out,active_plan['target_seconds'],limits);record['artifact_paths'].append(str(_fb_out))
      record['splice']=localized_transplant(full,_fb_out,self.gate.transcriber,float(start),float(end),src_txt,full_edited,final,measured_span=_measured,reviewed_span= p.get('reviewed_span_words') if _measured else None,auto_widen_seconds=LOCALIZED_AUTO_WIDEN_SECONDS)
      record['splice']['phrasing']='zeroshot_template_fallback'
     record['artifact_paths'].append(str(final))
     try:
      _seam_bounds=record['splice'].get('source_cut_seconds',[float(start),float(end)])
      record['seam']=seam_report(final,_seam_bounds)
     except Exception as seam_exc:record['seam_error']=getattr(seam_exc,'code',type(seam_exc).__name__)
    else:
     final=out
     if operation=='custom':
      # Style-scope custom edits (expected transcript == source transcript): the vendor
      # re-synthesizes the voice on style instructions (W3 3/17), so keep only its prosody:
      # resynthesize the SOURCE with the styled generation's smoothed median-normalized F0
      # (WORLD transplant, offline-validated 2026-10-28). Content-changing custom
      # instructions stay on the vendor output.
      _src_txt=str(p.get('source_text',''));_exp_txt=str(p.get('expected_text') or plan.get('expected_transcript',''))
      if _src_txt.strip() and normalized_tokens(_src_txt)==normalized_tokens(_exp_txt):
       try:
        styled=ad/'styled.wav'
        record['prosody_transplant']=prosody_transplant(prepared,out,styled)
        record['artifact_paths'].append(str(styled));final=styled
       except Exception as _pt_exc:
        record['prosody_transplant_error']=getattr(_pt_exc,'code',type(_pt_exc).__name__)
      else:
       record['prosody_transplant']={'skipped':'expected transcript differs from source; vendor output kept for content-changing custom instruction'}
    record['technical_success']=True;technical=True
    if localized:
     qa=self.gate.check(full,final,active_plan);record['qa']=qa
    else:
     qa=self.gate.check(prepared,final,plan);record['qa']=qa
    qa_pass=qa['automatic_pass'];record['automatic_qa_pass']=qa_pass
    if qa_pass:selected=str(final);record['selected']=True;reason=None
    else:
     reason='qa_unverified' if qa['unverified'] else 'qa_failed';record['failure_reason']=reason
     if (mode=='transcript_editor' and operation=='insert' and self.gate.transcriber is not None
         and qa.get('checks',{}).get('transcript',{}).get('passed') is False):
      # Sentence-restart salvage: keep the cleanly spoken [anchor+insert] span from this
      # attempt's full-context generation and transplant it into the original. The candidate
      # must pass the same unchanged QA gates before it can be selected; any alignment
      # ambiguity fails closed and the attempt keeps its original failure.
      try:
       candidate=ad/'candidate.wav'
       tinfo=insert_transplant(prepared,out,self.gate.transcriber,p.get('anchor',''),p.get('text',''),p.get('position'),candidate)
       salvage_qa=self.gate.check(prepared,candidate,plan)
       record['salvage']={**tinfo,'qa':salvage_qa};record['artifact_paths'].append(str(candidate))
       if salvage_qa['automatic_pass']:
        selected=str(candidate);record['selected']=True;qa_pass=True;reason=None
        record['automatic_qa_pass']=True;record['failure_reason']=None
      except Exception as salvage_exc:
       record['salvage_error']=getattr(salvage_exc,'code',type(salvage_exc).__name__)
    if (not qa_pass and mode=='voice_editor' and operation=='emotion' and technical
        and reason in ('qa_failed','qa_unverified')):
     # 2026-11-27 content-preserving fallback: the raw emotion edit changed words or lost the speaker
     # (Oct 28 measurements, Nov 27 staging report). Resynthesize the SOURCE with only the raw
     # generation's pitch movement (stylefix.py). Intonation cues only: no whisper, no timbre.
     # The candidate passes the identical transcript + speaker gate before it can be selected.
     try:
      _emo=ad/'emotion-prosody.wav'
      _pt=prosody_transplant(prepared,out,_emo)
      validate_output(_emo,active_plan['target_seconds'],limits)
      _emo_qa=self.gate.check(prepared,_emo,plan)
      record['emotion_prosody_fallback']={**_pt,'qa':_emo_qa,'mechanism':'prosody_transplant_intonation_only'}
      record['artifact_paths'].append(str(_emo))
      if _emo_qa['automatic_pass']:
       selected=str(_emo);record['selected']=True;qa_pass=True;reason=None
       record['automatic_qa_pass']=True;record['failure_reason']=None
       record['selected_mechanism']='emotion_prosody_transplant'
     except Exception as _emo_exc:
      record['emotion_prosody_fallback_error']=getattr(_emo_exc,'code',type(_emo_exc).__name__)
    if localized and reason=='qa_failed':
     try:
      _outside=outside_interval_pcm_exact(full,final,float(start),float(end))
      record['outside_interval_pcm_exact']=_outside
      _txw=(qa.get('checks',{}).get('transcript',{}) or {}).get('words')
      _cut=(record.get('splice') or {}).get('source_cut_seconds')
      _cls=classify_transcript_disagreement(qa,outside_exact=_outside,cut=_cut,timed_words=_txw)
      if _cls:record['failure_class']=_cls
     except Exception as cls_exc:record['classification_error']=getattr(cls_exc,'code',type(cls_exc).__name__)
   except Exception as exc:
    reason=getattr(exc,'code',type(exc).__name__);record['failure_reason']=reason
    record['error_detail']=str(exc)[:1800]
    if localized and reason=='transplant_duration_mismatch':
     # 2026-11-27: the fixed-duration patch did not fit. A different seed gives different donor timing, so
     # retry within the attempt budget.
     # 2026-12-04: the interval is now auto-widened up to LOCALIZED_AUTO_WIDEN_SECONDS per side
     # (owner-approved) before this failure is reached, so a transplant_duration_mismatch here means
     # even the widened interval could not fit. The two other recoveries still change the contract
     # and need the owner's explicit choice.
     _span=float(end)-float(start)
     record['recovery_options']=[
      {'option':'retry_other_seed','automatic':True,'note':'Remaining attempts use new seeds.'},
      {'option':'widen_interval','automatic':False,'current_interval_seconds':round(_span,3),
       'max_interval_seconds':limits.max_input_seconds,
       'note':'Review a wider segment_start/end explicitly; duration stays frame-exact.'},
      {'option':'whole_clip_scope','automatic':False,
       'note':'Output duration scales with the word-count change; whole-clip speaker identity is a known weak spot.'}]
    # A technically valid artifact is never lost merely because later QA failed.
    qa_pass=False
   record['latency_seconds']=time.monotonic()-began;attempts.append(record)
   atomic_json(ad/'attempt.json',record)
   atomic_json(folder/'attempts.json',attempts)
   _retry_ok=reason in RETRYABLE or (localized and reason=='transplant_duration_mismatch')
   if selected or not _retry_ok:break
   if number<self.max_attempts:
    self.adapter.stop();time.sleep(min(.25*2**(number-1),1))
  result=Result(rid,'qa_pass_review_pending' if selected else ('review_required' if technical else 'failed'),
   technical,qa_pass,None,selected,reason,profile,time.monotonic()-request_started,attempts,str(folder))
  atomic_json(folder/'result.json',dataclasses.asdict(result));return result
 def close(self):
  if self.lockfile.closed:return
  self.adapter.stop();fcntl.flock(self.lockfile,fcntl.LOCK_UN);self.lockfile.close()

_default_worker=None

def configure_default_worker(worker):
 global _default_worker
 _default_worker=worker

def edit_audio(input_audio,mode,operation,parameters):
 if _default_worker is None:raise EditorError('worker_not_configured','Configure a worker first.')
 return _default_worker.edit_audio(input_audio,mode,operation,parameters)
