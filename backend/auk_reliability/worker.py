from __future__ import annotations
import dataclasses, os, time, uuid, threading, math, wave, fcntl
from copy import deepcopy
from pathlib import Path
from .core import (Limits, EditorError, WallClockAbort, LocalAuKServer, atomic_json, atomic_bytes, sha256_file,
 scoped_limits, probe_audio, prepare_audio, validate_output, decode_response, command, utc_now, normalized_tokens)
from .policy import plan_request, RETRYABLE, PROFILES
from .phrase import phrase_spans, replace_span
from .qa import SemanticQAGate
from .segment import normalize_recording, verify_alignment, splice
from .transplant import insert_transplant, localized_transplant, _read_mono
from .diagnostics import outside_interval_pcm_exact, classify_transcript_disagreement
from .seam import seam_report
from .nvdel_surgical import remove_nonverbal
from .trimdelete import boundary_estimate, candidate_cuts, trim_delete
from .stylefix import prosody_transplant
from .enhance import run_voice_enhancer
from .remix import check_bed_format, remix_aligned_bed
from .verified_delivery import MixProofRegistry, qualify_mp3, short_local_context, FULL_SENTENCE_REFERENCE_MODE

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
 verified_delivery_required: bool = False
 verified_delivery: dict | None = None

class ReliabilityWorker:
 """Single-worker backend with bounded retries and isolated request artifacts."""
 def __init__(self, adapter, root, *, limits=Limits(), semantic_gate=None, runtime_profile=None, max_attempts=3, verified_delivery=False, experimental_saved_donor=False, experimental_complete_review=False, experimental_local_literal=False, local_literal_adapter=None, experimental_short_word_recovery=False, experimental_duration_recovery=False, experimental_acoustic_timing=False, acoustic_aligner=None, experimental_fit_seed_retry=False, experimental_local_readback=False, experimental_full_sentence_context=False):
  if max_attempts not in (1,2,3): raise ValueError('max_attempts must be 1-3')
  self.adapter=adapter;self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
  self.limits=limits;self.gate=semantic_gate or SemanticQAGate();self.runtime_profile=runtime_profile or {}
  # Donor-recovery research must not change the default production retry path.
  self.experimental_short_word_recovery_enabled=(experimental_short_word_recovery is True)
  # Independent, off-by-default seed retry for an exact but unfit short-word
  # donor. Neither a caller parameter nor the other recovery flags enables it.
  self.experimental_fit_seed_retry_enabled=(experimental_fit_seed_retry is True)
  if self.experimental_fit_seed_retry_enabled and (self.gate.transcriber is None or
      self.gate.speaker_verifier is None or self.gate.speaker_threshold!=.75 or self.gate.max_text_error!=0):
   raise ValueError('Fit seed retry requires strict transcript and speaker QA.')
  self.verified_delivery_enabled=(verified_delivery is True)
  self.experimental_local_readback_enabled=(experimental_local_readback is True)
  if self.experimental_local_readback_enabled and not self.verified_delivery_enabled:
   raise ValueError('Local readback requires the verified delivery server flag.')
  self.experimental_acoustic_timing_enabled=(experimental_acoustic_timing is True)
  self.acoustic_aligner=acoustic_aligner
  if self.experimental_acoustic_timing_enabled:
   if (self.verified_delivery_enabled or not callable(acoustic_aligner) or
       self.gate.transcriber is None or self.gate.speaker_verifier is None or
       self.gate.speaker_threshold!=.75 or self.gate.max_text_error!=0):
    raise ValueError('Acoustic timing requires private ordinary path, host aligner and strict QA.')
  elif acoustic_aligner is not None:
   raise ValueError('Acoustic aligner requires explicit host experiment opt-in.')
  self.experimental_saved_donor_enabled=(experimental_saved_donor is True)
  if self.experimental_saved_donor_enabled and not self.verified_delivery_enabled:
   raise ValueError('Saved donor requires the verified delivery server flag.')
  self.experimental_duration_recovery_enabled=(experimental_duration_recovery is True)
  if self.experimental_duration_recovery_enabled and not (self.verified_delivery_enabled and self.experimental_saved_donor_enabled):
   raise ValueError('Duration recovery requires verified delivery and saved donor server flags.')
  self.experimental_complete_review_enabled=(experimental_complete_review is True)
  if self.experimental_complete_review_enabled and not (self.verified_delivery_enabled and self.experimental_saved_donor_enabled):
   raise ValueError('Complete review requires verified delivery and saved donor server flags.')
  self.experimental_local_literal_enabled=(experimental_local_literal is True)
  self.local_literal_adapter=local_literal_adapter
  if self.experimental_local_literal_enabled:
   from .local_literal import LocalLiteralAdapter
   if not self.experimental_complete_review_enabled or not isinstance(local_literal_adapter,LocalLiteralAdapter):
    raise ValueError('Local literal requires complete review and explicitly configured host adapter.')
  elif local_literal_adapter is not None:raise ValueError('Local adapter cannot be configured without explicit local literal opt-in.')
  self.experimental_full_sentence_context_enabled=(experimental_full_sentence_context is True)
  if self.experimental_full_sentence_context_enabled and (not self.experimental_local_literal_enabled or
      not self.experimental_local_readback_enabled or self.gate.transcriber is None or
      self.gate.speaker_verifier is None or self.gate.speaker_threshold!=.75 or self.gate.max_text_error!=0):
   raise ValueError('Full-sentence context requires local literal, verified local readback and strict QA.')
  self.mix_proofs=MixProofRegistry(self.root/'.mix-proofs') if self.verified_delivery_enabled else None
  self.max_attempts=max_attempts;self.lock=threading.Lock();self.deadline=None
  # Worker-owned flow registry: corrected-transcript session keys live here, inside
  # the worker's runs root, so verification never follows a caller-supplied path.
  self.flow_registry=self.root/'.flow-registry';self.flow_registry.mkdir(exist_ok=True)
  try:os.chmod(self.flow_registry,0o700)
  except OSError:pass
  self.lockfile=(self.root/'.worker.lock').open('a+')
  try:fcntl.flock(self.lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError as exc:
   self.lockfile.close();raise EditorError('worker_busy','Another process owns this backend root.') from exc
 def register_verified_mix(self,dry,bed,original_mix):
  if not self.verified_delivery_enabled:raise EditorError('delivery_disabled','Verified artifact delivery is server-disabled.')
  for path in (dry,bed,original_mix):
   probe_audio(Path(path),self.limits)
  return self.mix_proofs.register(dry,bed,original_mix)
 def register_saved_donor(self,proof_id,donor):
  if not self.experimental_saved_donor_enabled:raise EditorError('saved_donor_disabled','Saved donor server flag is disabled.')
  probe_audio(Path(donor),self.limits)
  return self.mix_proofs.register_donor(proof_id,donor)
 def register_local_literal(self,proof_id):
  if not self.experimental_local_literal_enabled:raise EditorError('local_literal_disabled','Local literal server flag disabled.')
  return self.mix_proofs.register_local_literal(proof_id,self.local_literal_adapter.fingerprint)
 def register_full_sentence_context(self,proof_id):
  if not self.experimental_full_sentence_context_enabled:
   raise EditorError('full_sentence_context_disabled','Full-sentence context server flag disabled.')
  return self.mix_proofs.register_local_literal(proof_id,self.local_literal_adapter.fingerprint,full_sentence_context=True)
 def set_deadline(self, budget_seconds):
  if budget_seconds is None:self.deadline=None;return
  if not isinstance(budget_seconds,(int,float)) or not math.isfinite(budget_seconds) or budget_seconds<=0:
   raise ValueError('wall_clock_budget_seconds must be a positive finite number of seconds.')
  self.deadline=time.monotonic()+budget_seconds
 def edit_audio(self, input_audio, mode, operation, parameters):
  if not self.lock.acquire(False): raise EditorError('worker_busy','One edit already runs in this worker.')
  try:
   if self.mix_proofs is not None:self.mix_proofs.prune_duration_recoveries()
   return self._edit(input_audio,mode,operation,parameters)
  finally:self.lock.release()
 def _edit(self, input_audio, mode, operation, p):
  # v033: evidence-bounded scope for nonverbal_remove (see core.scoped_limits); all
  # other operations keep the default conservative caps. Scoped limits flow through
  # preparation, planning and output validation for this request only.
  limits=scoped_limits(self.limits, operation)
  p=dict(p)
  # Only the opt-in verified local-readback route needs this detached snapshot.
  # The same nested review data is subsequently MAC-verified and used; an
  # adapter/host callback cannot mutate caller-owned timing after verification.
  if (self.experimental_local_readback_enabled and self.verified_delivery_enabled and
      mode=='transcript_editor' and operation=='replace' and p.get('segment_scope')!='whole_clip'):
   p=deepcopy(p)
  profile=p.get('profile','base_f32')
  if profile not in PROFILES: raise EditorError('unknown_profile','Use base_f32, base_q8 or flash_f16.')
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
  bed=p.get('background_bed_path')
  qualified=self.verified_delivery_enabled and localized and operation=='replace'
  if ('delivery_review' in p or 'delivery_mac' in p) and not qualified:
   raise EditorError('delivery_disabled','Verified delivery is not enabled for this operation.')
  proof=None;delivery_record=None;local_context=None;full_sentence_context=False
  if qualified:
   if self.gate.transcriber is None or self.gate.speaker_verifier is None or self.gate.speaker_threshold!=.75 or self.gate.max_text_error!=0:
    raise EditorError('delivery_qa_unavailable','Exact transcript and .75 speaker QA required.')
   # Review proof must be valid before any inference. Full flow MAC verified below.
   if 'complete_review' in (p.get('delivery_review') or {}):
    from .complete_review import MAX_SECONDS
    if not 0<meta['duration_seconds']<=MAX_SECONDS:
     raise EditorError('complete_review_invalid','Complete review limited to short original utterances at most five seconds.')
   proof=self.mix_proofs.claim(p,digest,self.flow_registry,allow_saved_donor=self.experimental_saved_donor_enabled,
                               allow_complete_review=self.experimental_complete_review_enabled,
                               allow_local_literal=self.experimental_local_literal_enabled,
                               allow_duration_recovery=self.experimental_duration_recovery_enabled,
                               allow_full_sentence_context=self.experimental_full_sentence_context_enabled)
   bed=proof['paths']['bed']
   full_sentence_context=((proof.get('local_literal') or {}).get('reference_mode')==FULL_SENTENCE_REFERENCE_MODE)
  if bed and (not localized or operation!='replace'):
   raise EditorError('remix_scope_invalid','A supplied background bed is supported only for localized replacement on isolated dry voice.')
  if localized:
   src_txt=p.get('source_text','');seg_txt=p.get('segment_text','')
   spans=phrase_spans(src_txt,seg_txt)
   if len(spans)!=1:
    raise EditorError('localized_segment_not_unique','Localized edits need segment_text to occur exactly once in source_text.')
   full_edited=replace_span(src_txt,spans[0],p.get('edited_segment_text',''))
  rid=uuid.uuid4().hex;folder=self.root/rid;folder.mkdir()
  request_started=time.monotonic();attempts=[];selected=None;technical=False;qa_pass=False;reason=None
  atomic_json(folder/'request.json',{'id':rid,'mode':mode,'operation':operation,'parameters':p,
    'source_sha256':digest,'source_path':str(source),'runtime_profile':self.runtime_profile,'created_at':utc_now()})
  prepared=folder/'input.wav'
  try:
   prep=prepare_audio(source,prepared,start,end,limits)
   plan=plan_request(mode,operation,p,prep['signal']['duration_seconds'],limits)
   if sha256_file(source)!=digest:raise EditorError('source_changed','Source changed during preparation.')
   if mode=='transcript_editor':verify_alignment(prepared,p,self.gate.transcriber,flow_registry=self.flow_registry)
   if qualified and self.experimental_local_readback_enabled:
    # Derive once from the authenticated, detached review before any model or
    # donor callback. Complete review has its own MAC-bound nested descriptor.
    review=p
    nested=p['delivery_review'].get('complete_review')
    if nested is not None:
     from .complete_review import nested_parameters
     review=nested_parameters(p,nested,full_sentence_context=full_sentence_context)
    local_context=short_local_context(review,full_edited)
    if full_sentence_context and local_context is None:
     raise EditorError('full_sentence_context_ineligible','Exact short-word local context is required.')
  except Exception as exc:
   atomic_json(folder/'preflight_failure.json',{'reason':getattr(exc,'code',type(exc).__name__),'message':str(exc)})
   exc.request_dir=str(folder)
   raise
  full=folder/'normalized-source.wav'
  if mode=='transcript_editor':full_duration=normalize_recording(source,full,limits)
  if bed:check_bed_format(source,bed)
  if qualified:
   self.mix_proofs.recheck(proof)
   if sha256_file(source)!=digest or _read_mono(full)!=_read_mono(proof['paths']['dry']):
    raise EditorError('delivery_proof_stale','Normalized worker input differs from the verified dry stem.')
  if qualified and ('saved_donor' in p['delivery_review'] or 'local_literal' in p['delivery_review']):
   # No vendor adapter call, one immutable candidate; default path remains below.
   return self._saved_donor(folder,rid,full,bed,p,proof,full_edited,profile,request_started,local_context=local_context)
  fit_retry_eligible=False
  if localized:
   # Localized edits generate from the full clip (speaker context intact) and
   # transplant the changed phrase back into the verified interval. The old
   # standalone-segment generation lost speaker identity (A/B 2026-10-17).
   full_params={**p,'segment_scope':'whole_clip','segment_text':src_txt,'edited_segment_text':full_edited}
   if operation=='replace' and len(phrase_spans(src_txt,p.get('original_text','')))!=1:
    # The short word can repeat elsewhere in the source, even when the reviewed
    # context is unambiguous. Give the model the unique context instead.
    full_params.update(original_text=seg_txt,replacement_text=p['edited_segment_text'])
   plan_full=plan_request(mode,operation,full_params,full_duration,limits)
   gen_input=full;active_plan=plan_full
   exact_donor=None
   if operation=='replace' and (self.experimental_short_word_recovery_enabled or self.experimental_fit_seed_retry_enabled):
    before=normalized_tokens(seg_txt); after=normalized_tokens(p['edited_segment_text'])
    differences=[(a,b) for a,b in zip(before,after) if a!=b]
    short_word=(len(before)==len(after) and len(differences)==1 and min(map(len,differences[0]))<=3)
    if short_word:
     fit_retry_eligible=self.experimental_fit_seed_retry_enabled
     if fit_retry_eligible:
      fit_source_sha=sha256_file(full)
      fit_bed_sha=sha256_file(bed) if bed else None
     if self.experimental_short_word_recovery_enabled:
      # If AuK ignores a tiny edit, retry using its verbatim donor prompt.
      # Donor generation must still pass alignment, localized splice and final QA.
      exact_donor=plan_request(mode,operation,{**full_params,'original_text':src_txt,
                       'replacement_text':full_edited},full_duration,limits)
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
  exact_donor_used=False
  fit_retry_used=False;fit_retry_pending=None
  for number in range(1,self.max_attempts+1):
   if self.deadline is not None and time.monotonic()>=self.deadline:
    raise WallClockAbort(f'Wall-clock budget exhausted before attempt {number} of request {rid}.')
   if hasattr(self.adapter,'deadline'):self.adapter.deadline=self.deadline
   ad=folder/f'attempt-{number:02d}';ad.mkdir();began=time.monotonic()
   # Never let an alternative prompt stick across ordinary later attempts.
   # The explicitly scheduled fit retry is the one exception: it keeps the
   # exact successful-text generation plan and changes only its seed.
   fit_retry_attempt=fit_retry_pending is not None
   active_plan=dict(fit_retry_pending if fit_retry_attempt else (plan_full if localized else plan))
   fit_retry_pending=None
   previous=attempts[-1] if attempts else {}
   text_failed=(reason=='transplant_generation_mismatch' or (reason=='qa_failed' and
     (previous.get('qa',{}).get('checks',{}).get('transcript',{}).get('passed') is False
       or previous.get('local_donor_final_exact_transcript') is False)))
   if localized and number>1 and exact_donor is not None and not exact_donor_used and text_failed and not fit_retry_attempt:
    active_plan=dict(exact_donor);exact_donor_used=True
   active_plan['seed']=(p.get('seed',42)+number-1)%(2**31)
   record={'attempt':number,'seed':active_plan['seed'],'model_profile':profile,'runtime_profile':self.runtime_profile,
      'started_at':utc_now(),'technical_success':False,'automatic_qa_pass':False,'failure_reason':None,
      'artifact_paths':[],'plan':dict(plan),'generation_plan':dict(active_plan),'selected':False}
   raw=ad/'raw.wav';out=ad/'output.wav'
   try:
    if fit_retry_attempt:record['retry_after_exact_donor_fit']=True
    if fit_retry_used:
     if sha256_file(full)!=fit_source_sha or (bed and sha256_file(bed)!=fit_bed_sha):
      raise EditorError('fit_retry_input_changed','Original normalized voice or bed changed before the retry.')
     if qualified:self.mix_proofs.recheck(proof)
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
      record['splice']=localized_transplant(full,out,self.gate.transcriber,float(start),float(end),src_txt,full_edited,final,measured_span=_measured,reviewed_span= p.get('reviewed_span_words') if _measured else None,allow_local_donor=(self.experimental_short_word_recovery_enabled and operation=='replace'))
     except EditorError as exc:
      if (self.experimental_acoustic_timing_enabled and not qualified and
          not self.verified_delivery_enabled and operation=='replace' and
          p.get('alignment_source') not in ('user_corrected','asr_accepted') and
          not any(k in p for k in ('changed_span_words','reviewed_span_words','delivery_review','delivery_mac')) and
          exc.code=='transplant_duration_mismatch'):
       from .acoustic_timing_recovery import acoustic_candidate
       try:
        record['splice']=acoustic_candidate(full,out,float(start),float(end),src_txt,full_edited,final,
             asr=self.gate.transcriber,aligner=self.acoustic_aligner,prior_error=exc.code)
       except EditorError as recovery_exc:
        record['acoustic_timing_rejected']=recovery_exc.code
        raise exc
      elif (self.experimental_duration_recovery_enabled and qualified and exc.code=='transplant_duration_mismatch'
          and getattr(exc,'exact_donor_fit_rejected',False) is True):
       # No edit or delivery occurs here. Only a private, same-request donor
       # snapshot can be offered for a fresh explicit host action.
       try:
        record['duration_recovery']=self._offer_duration_recovery(full,out,p,proof,full_edited,rid)
       except Exception as offer_exc:
        record['duration_recovery_unavailable']=getattr(offer_exc,'code',type(offer_exc).__name__)
       raise
      elif (fit_retry_eligible and not fit_retry_used and number<self.max_attempts and
          exc.code=='transplant_duration_mismatch' and getattr(exc,'exact_donor_fit_rejected',False) is True):
       # The source preflight and donor text alignment already passed; only
       # this donor's fixed-duration fit was rejected. Spend one remaining
       # seed on this exact generation plan, never change the approved
       # interval. Existing acoustic and explicit host recovery take precedence.
       fit_retry_used=True;fit_retry_pending=dict(active_plan)
       record['retry_policy']='one_new_seed_after_exact_donor_fit_rejected'
       raise
      else:
       raise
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
     if record.get('splice',{}).get('donor_alignment')=='unique_anchored_word':
      observed=qa.get('checks',{}).get('transcript',{}).get('observed','')
      if normalized_tokens(observed)!=normalized_tokens(full_edited):
       qa['automatic_pass']=False
       record['local_donor_final_exact_transcript']=False
      else:
       record['local_donor_final_exact_transcript']=True
    else:
     qa=self.gate.check(prepared,final,plan);record['qa']=qa
    if record.get('splice',{}).get('experimental')=='independent_acoustic_timing_research_only':
     checks=qa.get('checks',{})
     if normalized_tokens(checks.get('transcript',{}).get('observed',''))!=normalized_tokens(full_edited) or not checks.get('speaker',{}).get('passed'):
      qa['automatic_pass']=False
    if fit_retry_used and localized:
     # The new seed and any later ordinary attempts may not accept a caller's
     # output-ASR variant for the changed word or neighboring text.
     checks=qa.get('checks',{})
     record['fit_retry_final_exact_transcript']=(normalized_tokens(checks.get('transcript',{}).get('observed',''))==normalized_tokens(full_edited))
     if not record['fit_retry_final_exact_transcript'] or not checks.get('speaker',{}).get('passed'):
      qa['automatic_pass']=False
     if sha256_file(full)!=fit_source_sha or (bed and sha256_file(bed)!=fit_bed_sha):
      raise EditorError('fit_retry_input_changed','Original normalized voice or bed changed during the retry.')
    qa_pass=qa['automatic_pass'];record['automatic_qa_pass']=qa_pass
    if qa_pass:
     if bed:
      mixed=ad/'remixed.wav'
      record['remix']=remix_aligned_bed(full,final,bed,mixed,float(start),float(end))
      record['artifact_paths'].append(str(mixed))
      if fit_retry_used and (record['remix']['bed_sha256']!=fit_bed_sha or sha256_file(full)!=fit_source_sha):
       raise EditorError('fit_retry_input_changed','Original normalized voice or bed changed during remix.')
      final=mixed
     if record.get('splice',{}).get('experimental')=='independent_acoustic_timing_research_only':
      from .acoustic_timing_recovery import qualify_acoustic_preview
      record['acoustic_preview']=qualify_acoustic_preview(ad,full,final,self.gate,full_edited,limits.ffmpeg_timeout)
      record['artifact_paths'].extend([record['acoustic_preview']['path'],record['acoustic_preview']['decoded_path']])
     if qualified:
      delivery_record=qualify_mp3(ad,ad/'spliced.wav',final,proof,p['changed_span_words'][0],self.gate,full_edited,
                                  local_context=local_context)
      record['verified_delivery']=delivery_record
      record['artifact_paths'].extend([delivery_record['output_path'],str(ad/'qualified-decoded.wav'),
                                  str(ad/'qualified-dry-qa.json'),str(ad/'qualified-decoded-qa.json')])
      if (ad/'qualified-local-qa.json').is_file():record['artifact_paths'].append(str(ad/'qualified-local-qa.json'))
     selected=str(final);record['selected']=True;reason=None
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
    # Keep QA evidence even when rejected MP3 is withdrawn.
    if qualified:
     for evidence in (ad/'qualified-dry-qa.json',ad/'qualified-decoded-qa.json',ad/'qualified-decoded.wav',ad/'qualified-local-qa.json'):
      if evidence.is_file():record['artifact_paths'].append(str(evidence))
    # A technically valid artifact is never lost merely because later QA failed.
    qa_pass=False;record['automatic_qa_pass']=False
   record['latency_seconds']=time.monotonic()-began;attempts.append(record)
   atomic_json(ad/'attempt.json',record)
   atomic_json(folder/'attempts.json',attempts)
   if selected or (reason not in RETRYABLE and fit_retry_pending is None):break
   if number<self.max_attempts:
    self.adapter.stop();time.sleep(min(.25*2**(number-1),1))
  result=Result(rid,'qa_pass_review_pending' if selected else ('review_required' if technical else 'failed'),
   technical,qa_pass,None,selected,reason,profile,time.monotonic()-request_started,attempts,str(folder),qualified,delivery_record if selected else None)
  atomic_json(folder/'result.json',dataclasses.asdict(result))
  if selected and qualified:
   # Publish immutable qualified artifact metadata without ever re-encoding.
   atomic_json(folder/'final-export.json',delivery_record)
   atomic_json(folder/'final-result.json',{'output_path':delivery_record['output_path'],
    'mp3_sha256':delivery_record['mp3_sha256'],'format':'mp3','mime_type':'audio/mpeg',
    'technical_success':True,'processing_automatic_qa_pass':True,'encoded_file_decode_pass':True,
    'final_decoded_automatic_qa_pass':True,'lossy':True,'semantic_success':None,
    'quality_review_required':True,'human_listening':'unscored','export_record':str(folder/'final-export.json')})
  return result

 def _offer_duration_recovery(self,full,donor,p,proof,expected,rid):
  from .saved_donor import inspect_saved_donor
  if self.deadline is not None and time.monotonic()>=self.deadline:
   raise WallClockAbort('No budget remaining to inspect duration recovery.')
  self.mix_proofs.recheck(proof)
  donor_sha=sha256_file(donor);source_sha=sha256_file(full)
  timing=inspect_saved_donor(len(_read_mono(full)),len(_read_mono(donor)),p,
    self.gate.transcriber(full),self.gate.transcriber(donor),expected,retime_neighbors=True)
  if (timing['route']!='exact_full_donor' or sha256_file(donor)!=donor_sha
      or sha256_file(full)!=source_sha or _read_mono(full)!=_read_mono(proof['paths']['dry'])):
   raise EditorError('delivery_proof_stale','Exact original source or generated donor changed during inspection.')
  if self.deadline is not None and time.monotonic()>=self.deadline:
   raise WallClockAbort('No budget remaining to register duration recovery.')
  proof_id,descriptor=self.mix_proofs.register_duration_recovery(proof,donor,p,rid,donor_sha,timing,self.flow_registry)
  return {'proof_id':proof_id,'saved_donor_proof':descriptor,'failed_request_id':rid,
          'source_word_samples':timing['source_word_samples'],'donor_word_samples':timing['donor_word_samples'],
          'authorized_samples':timing['authorized_samples'],
          'actual_flank_fit_ratios':timing['flank_budget']['actual_flank_fit_ratios'],
          'requires_fresh_explicit_retime_review':True}

 def _saved_donor(self,folder,rid,full,bed,p,proof,expected,profile,began,*,local_context=None):
  from .saved_donor import run_saved_donor
  ad=folder/'attempt-01';ad.mkdir(mode=0o700 if 'local_literal' in p['delivery_review'] else 0o777)
  record={'attempt':1,'mechanism':'experimental_saved_donor','model_calls':0,
          'artifact_paths':[],'technical_success':False,'automatic_qa_pass':False,
          'selected':False,'started_at':utc_now()}
  selected=None;delivery=None;reason=None;technical=False;context_source_report=None;full_sentence_context=False
  try:
   local=p['delivery_review'].get('local_literal')
   if local is not None:
    from .local_literal import preflight_local_reference
    full_sentence_context=local['reference_mode']==FULL_SENTENCE_REFERENCE_MODE
    record['mechanism']='experimental_full_sentence_context' if full_sentence_context else 'experimental_local_literal'
    if local['adapter_sha256']!=self.local_literal_adapter.fingerprint:
     raise EditorError('delivery_proof_stale','Local literal configuration changed.')
    self.mix_proofs.recheck(proof)
    if full_sentence_context:
     from .full_sentence_context import preflight_full_sentence
     if p['delivery_review'].get('resynthesize_context') is not True or p['delivery_review']['retime_neighbors'] is not True:
      raise EditorError('delivery_review_invalid','Full-sentence context requires explicit resynthesis and retiming authorization.')
     full_hash=sha256_file(full)
     active,ref,reference_text,context_source_report=preflight_full_sentence(full,p,proof,self.gate,ad,local_context)
     synthesize=self.local_literal_adapter.synthesize_full_sentence_context
     literal=p['edited_segment_text']
    else:
     active,ref,reference_text=preflight_local_reference(full,p,proof,self.gate,ad)
     synthesize=self.local_literal_adapter.synthesize
     literal=active['edited_segment_text']
    self.mix_proofs.recheck(proof)
    donor,generation=synthesize(ref,proof['hashes']['dry'],reference_text,literal,ad,deadline=self.deadline)
    if full_sentence_context and (sha256_file(full)!=full_hash or _read_mono(full)!=_read_mono(ref)):
     raise EditorError('delivery_proof_stale','Full source changed during context generation.')
    if Path(donor).is_symlink() or Path(donor).resolve()!=(ad/'generated-donor.wav').resolve():
     raise EditorError('local_literal_ineligible','Local adapter returned unbound output.')
    record['local_generation']=generation
    record['model_calls']=generation['model_calls']
    if record['model_calls']!=1 or sha256_file(donor)!=generation.get('output_sha256'):
     raise EditorError('local_literal_ineligible','Expected exactly one bounded model call.')
    # Strict raw donor literal context BEFORE the existing exact nested splice.
    from .saved_donor import _strict_words
    if not full_sentence_context:
     raw=self.gate.transcriber(donor);words=_strict_words(raw,len(_read_mono(donor)))
     if [w['word'] for w in words]!=normalized_tokens(active['edited_segment_text']):
      raise EditorError('local_literal_ineligible','Local donor did not say exact literal nested context.')
     if sha256_file(donor)!=generation['output_sha256']:
      raise EditorError('delivery_proof_stale','Local donor changed during literal ASR.')
     record['local_raw_donor_asr']=raw
    proof['donor']={'descriptor':{'donor_id':local['token_id'],'donor_sha256':generation['output_sha256']},'path':donor}
   saved=proof['donor']
   if 'duration_recovery' in proof:
    record['duration_recovery_from']=proof['duration_recovery']['failed_request_id']
   donor=saved['path']
   if sha256_file(donor)!=saved['descriptor']['donor_sha256']:
    raise EditorError('delivery_proof_stale','Registered donor changed before use.')
   self.mix_proofs.recheck(proof)
   dry=ad/'spliced.wav';mixed=ad/'remixed.wav'
   active=p
   nested=p['delivery_review'].get('complete_review')
   if nested is not None:
    from .complete_review import nested_parameters
    active=nested_parameters(p,nested,full_sentence_context=full_sentence_context)
    if local is None:record['mechanism']='experimental_complete_review_saved_donor'
    record['complete_review']=nested
   if full_sentence_context:
    from .full_sentence_context import resynthesize_reviewed_context
    edit=resynthesize_reviewed_context(full,donor,active,expected,local_context,context_source_report,self.gate,dry)
   else:
    edit=run_saved_donor(full,donor,active,self.gate,expected,dry,
                        retime_neighbors=p['delivery_review']['retime_neighbors'])
   if sha256_file(donor)!=saved['descriptor']['donor_sha256']:
    raise EditorError('delivery_proof_stale','Registered donor changed during use.')
   if 'duration_recovery' in proof:
    inspected=proof['duration_recovery']['timing']
    if any(edit.get(k)!=v for k,v in inspected.items()):
     raise EditorError('delivery_review_invalid','Recovery timing changed from the inspected and acknowledged offer.')
   record['saved_donor']={**saved['descriptor'],**edit}
   record['artifact_paths'].append(str(dry))
   authorized=tuple(edit['authorized_samples'])
   if p['delivery_review']['retime_neighbors']:
    # Derive authorization independently from authenticated measured context;
    # NEVER use the helper's returned support as the authority.
    words=active.get('reviewed_span_words',{}).get('words',[])
    if len(words)!=5:raise EditorError('delivery_review_invalid','Five authenticated measured review words required.')
    bounds=tuple(round(float(word[key])*24000) for word,key in ((words[0],'start'),(words[-1],'end')))
    selected_bounds=tuple(round(float(active[key])*24000) for key in ('segment_start_seconds','segment_end_seconds'))
    if authorized!=bounds or not 0<=selected_bounds[0]<=bounds[0]<bounds[1]<=selected_bounds[1]<=proof['frames']:
     raise EditorError('delivery_review_invalid','Saved donor returned support outside authenticated measured context.')
    if nested is not None and list(bounds)!=nested['nested_samples']:
     raise EditorError('complete_review_invalid','Saved donor changed outside nested authorization.')
   else:
    word=p['changed_span_words'][0]
    bounds=tuple(round(float(word[k])*24000) for k in ('start','end'))
    if authorized!=bounds:raise EditorError('delivery_review_invalid','Saved donor changed unauthorized support.')
   st,en=(math.nextafter(i/24000,math.inf) for i in bounds)
   record['remix']=remix_aligned_bed(full,dry,bed,mixed,st,en)
   record['artifact_paths'].append(str(mixed))
   technical=True;record['technical_success']=True
   delivery=qualify_mp3(ad,dry,mixed,proof,p['changed_span_words'][0],self.gate,expected,
                        authorized_samples=bounds if p['delivery_review']['retime_neighbors'] else None,
                        local_context=local_context,context_source_report=context_source_report)
   selected=str(mixed);record['selected']=True;record['automatic_qa_pass']=True
   record['verified_delivery']=delivery
   record['artifact_paths'].append(delivery['output_path'])
  except Exception as exc:
   reason=getattr(exc,'code',type(exc).__name__)
   record.update(failure_reason=reason,error_detail=str(exc)[:1800])
   if 'local_literal' in p['delivery_review']:
    record['model_calls']=int((ad/'generation-started.json').is_file())
  for f in ('qualified-dry-qa.json','qualified-decoded-qa.json','qualified-decoded.wav','qualified-local-qa.json','full-context-source-qa.json','full-context-fit.json','full-context-output-qa.json'):
   if (ad/f).is_file():record['artifact_paths'].append(str(ad/f))
  record['latency_seconds']=time.monotonic()-began
  atomic_json(ad/'attempt.json',record);atomic_json(folder/'attempts.json',[record])
  result=Result(rid,'qa_pass_review_pending' if selected else ('review_required' if technical else 'failed'),
   technical,bool(selected),None,selected,reason,profile,time.monotonic()-began,[record],str(folder),True,delivery)
  atomic_json(folder/'result.json',dataclasses.asdict(result))
  if selected:
   atomic_json(folder/'final-export.json',delivery)
   atomic_json(folder/'final-result.json',{'output_path':delivery['output_path'],'mp3_sha256':delivery['mp3_sha256'],
    'format':'mp3','mime_type':'audio/mpeg','technical_success':True,'processing_automatic_qa_pass':True,
    'final_decoded_automatic_qa_pass':True,'encoded_file_decode_pass':True,'lossy':True,
    'semantic_success':None,'quality_review_required':True,'human_listening':'unscored',
    'export_record':str(folder/'final-export.json')})
  return result
 def close(self):
  if self.lockfile.closed:return
  try:
   if self.mix_proofs is not None:self.mix_proofs.prune_duration_recoveries(all_unused=True)
   self.adapter.stop()
  finally:
   fcntl.flock(self.lockfile,fcntl.LOCK_UN);self.lockfile.close()
  if self.mix_proofs is not None and any('duration_recovery' in p for p in self.mix_proofs.pending.values()):
   raise EditorError('duration_recovery_cleanup_failed','Revoked recovery snapshots could not be removed; private artifact cleanup required.')

_default_worker=None

def configure_default_worker(worker):
 global _default_worker
 _default_worker=worker

def edit_audio(input_audio,mode,operation,parameters):
 if _default_worker is None:raise EditorError('worker_not_configured','Configure a worker first.')
 return _default_worker.edit_audio(input_audio,mode,operation,parameters)
