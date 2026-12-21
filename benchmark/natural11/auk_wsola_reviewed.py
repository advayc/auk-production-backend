"""Private research eval only. Plug in one approved local donor call per case, or replay donors."""
import hashlib, json, math, subprocess
from pathlib import Path
import numpy as np
from scipy.io import wavfile

from auk_donor_tokens import exact_context_guard
from auk_anchored_wsola import fit_wsola, apply_seams
from auk_reliability.core import normalized_tokens
from auk_reliability.qa import SemanticQAGate
from auk_orthography_review import h07_case_view,h07_transcript_view,h06_aux_transcript_view
from auk_reliability.transplant import _flat_word_tokens
from auk_reliability.remix import remix_aligned_bed
import natural11 as n

SR=24000
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def locate(words,want):
    seq=[w['token'] for w in words]
    starts=[i for i in range(len(words)-len(want)+1) if seq[i:i+len(want)]==want]
    if len(starts)!=1:raise ValueError('Measured phrase is absent or ambiguous')
    i=starts[0]; j=i+len(want); span=words[i:j]
    if any(not 0<=w['start']<w['end'] for w in span) or any(a['end']>b['start'] for a,b in zip(span,span[1:])):
        raise ValueError('Invalid or overlapping word timing')
    if (i and words[i-1]['end']>span[0]['start']) or (j<len(words) and words[j]['start']<span[-1]['end']):
        raise ValueError('Outside neighbor would be touched')
    return round(span[0]['start']*SR),round(span[-1]['end']*SR)

def registered(case):
    old,new=[normalized_tokens(case[k]) for k in ('source_transcript','expected_transcript')]
    i=case['source_token_index_0based']; a,b=case['context_token_range_0based']
    if not (0<=a<i<i+1<b<=len(old)):
        raise ValueError('Both immediate neighbors must be in the registered case context')
    if len(old)!=len(new) or [k for k,(x,y) in enumerate(zip(old,new)) if x!=y]!=[i]:
        raise ValueError('Not one fixed-position substitution')
    return old,new,old[a:b],new[a:b],old[i-1:i+2],new[i-1:i+2],a,b

def ff(args):
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror',*map(str,args)],check=True,timeout=45)
def encode(a,b):ff(['-i',a,'-map_metadata','-1','-ar',48000,'-c:a','libmp3lame','-b:a','320k',b])
def decode(a,b):ff(['-i',a,'-ar',24000,'-ac',1,'-c:a','pcm_s16le',b])
def rms(a):return float(np.sqrt(np.mean(a.astype(float)**2)))

def run(fixtures,out,case_ids,manifest_sha,gate,*,donors=None,generate=None,max_calls=0,reviewed_refs=None,allow_discarded_donor_mismatch=False,review_h07_orthography=False,research_wider_tempo=False):
    """generate(spec)->existing local WAV path. No default generation; max one call per row."""
    fixtures,out=Path(fixtures),Path(out)
    if not 0<=max_calls<=11 or (not generate and max_calls):
        raise ValueError('Explicit call budget 0..11 required')
    manifest=fixtures/'natural11.json'
    if sha(manifest)!=manifest_sha:raise ValueError('Fixture manifest differs from registered SHA256')
    meta=json.loads(manifest.read_text())
    cases={c['id']:c for c in meta['cases']}
    if research_wider_tempo and (meta.get('suite')!='historical11' or case_ids!=['H05','H09','H06']
        or generate is not None or set(donors or {})!=set(case_ids) or max_calls):
        raise ValueError('Wider-tempo experiment requires exactly three prerecorded, pinned historical donors and no native calls')
    if not 1<=len(case_ids)<=11 or len(set(case_ids))!=len(case_ids) or not set(case_ids)<=cases.keys():
        raise ValueError('Use one suite and a predeclared case list')
    out.mkdir(parents=True)
    raw_transcriber=gate.transcriber; donors=donors or {}
    if not raw_transcriber or not gate.speaker_verifier: raise ValueError('Pinned ASR and speaker QA both required')
    report={'suite':meta.get('suite','natural11'),'manifest_sha256':manifest_sha,'human_listening':'unscored',
            'release_eligible':False,'model_calls':0,'cases':[],
            'tempo_scope': 'diagnostic_wider_bound_only' if research_wider_tempo else 'standard_research_bound'}
    def save():
        temp=out/'report.tmp.json'
        temp.write_text(json.dumps(report,indent=2,default=str))
        temp.replace(out/'report.json')
    save()
    for cid in case_ids:
        c=cases[cid]; refs=n._refs(fixtures,c); folder=out/cid; folder.mkdir()
        r={'case':cid,'candidates':[],'technical_pass':False};report['cases'].append(r)
        try:
            if any(sha(path)!=c['files'][key]['sha256'] for key,path in refs.items()):
                raise ValueError('Frozen selected fixture SHA mismatch')
            voice, bed0, original=(n.read_pcm(refs[k]) for k in ('voice','bed','original_mix'))
            if not len(voice)==len(bed0)==len(original)==c['frames'] or not np.array_equal(voice+bed0,original):
                raise ValueError('Exact frozen stem identity failed')
            check_gate=gate; t=raw_transcriber
            if review_h07_orthography:
                if meta.get('suite')!='historical11' or case_ids!=['H07']:
                    raise ValueError('Orthographic review must be separate from the frozen scorer')
                c=h07_case_view(c,hashlib.sha256(voice.astype('<i2').tobytes()).hexdigest())
                r['raw_h07_asr']={}
                def t(path):
                    observed=raw_transcriber(path)
                    r['raw_h07_asr'][Path(path).name]=observed['text']
                    return h07_transcript_view(observed)
                check_gate=SemanticQAGate(t,gate.speaker_verifier,gate.speaker_threshold,gate.max_text_error)
                r['score_scope']='H07-only orthographic adjudication; frozen strict score unchanged'
                r['canonicalized_prefix_scope']='sun light/sunlight and rain drops/raindrops in the fixed first clause'
            if cid=='H08': raise ValueError('Frozen H08 canonical transcript not supported by this exact-source route')
            old,new,outer_before,outer_after,inner_before,inner_after,a,b=registered(c)
            observed=t(refs['voice']);r['source_asr']=observed['text']
            control=folder/'untouched.mp3';ctl=folder/'untouched-decoded.wav'
            encode(refs['original_mix'],control);decode(control,ctl)
            r['no_op_asr']=t(ctl)['text']
            if normalized_tokens(r['source_asr'])!=old or normalized_tokens(r['no_op_asr'])!=old:
                raise ValueError('Untouched dry and same-codec no-op both must decode exact')
            src_words=_flat_word_tokens(observed)
            if [w["token"] for w in src_words]!=old:raise ValueError("Timed source tokens do not exactly match frozen wording")
            outer_l,outer_h=locate(src_words,outer_before)
            lo,hi=locate(src_words,inner_before)
            v=n.read_pcm(refs['voice']); bed=n.read_pcm(refs['bed'])
            if not 0<=outer_l<=lo<hi<=outer_h<=len(v):raise ValueError('Inner target exceeds frozen context')
            donor=donors.get(cid)
            if donor is None:
                if not generate or report['model_calls']>=max_calls: raise ValueError('No donor and no available explicit generation budget')
                rr=(reviewed_refs or {}).get(cid)
                if not rr:raise ValueError('No preregistered CPU-exact reference for this case')
                if rr['route'] in ('exact_disjoint_same_recording','exact_short_outside_splice'):
                    s,e=rr['start'],rr['end']
                    short=rr['route']=='exact_short_outside_splice'
                    left,right,minimum=(lo,hi,round(1.5*SR)) if short else (outer_l,outer_h,2*SR)
                    if not (0<=s<e<=left or right<=s<e<=len(v)) or not minimum<=e-s<=5*SR:
                        raise ValueError('Registered reference exceeds time or disjointness bounds')
                    ref=folder/'same-speaker-reference.wav'
                    wavfile.write(ref,SR,v[s:e].astype(np.int16))
                    if sha(ref)!=rr['wav_sha256'] or normalized_tokens(raw_transcriber(ref)['text'])!=normalized_tokens(rr['transcript']):
                        raise ValueError('Registered source crop failed hash or exact ASR')
                    ref_text=rr['transcript']
                    r['reference_proof']={'reference_route':rr['route'],'sha256':sha(ref),'samples':[s,e],'transcript':ref_text}
                    if short:
                        rtokens=normalized_tokens(ref_text)
                        if c['old'] in rtokens or c['new'] in rtokens:
                            raise ValueError('Short reference must exclude old and new target words')
                        vqa=gate.check(refs['voice'],ref,{'expected_transcript':ref_text,'identity_required':True})
                        if not vqa['automatic_pass'] or not vqa['checks']['speaker']['passed']:
                            raise ValueError('Short reference speaker verification failed')
                        r['reference_proof']['speaker']=vqa['checks']['speaker']
                elif rr['route']=='official_auxiliary':
                    if rr['edition']!='VCTK-0.92' or rr['doi']!='10.7488/ds/2645':
                        raise ValueError('Unapproved auxiliary data source')
                    import re
                    ref=Path(rr['wav']);raw=Path(rr['raw'])
                    original_id=re.search(r'(p\d+)_(\d+)-?(mic[12])',c['source_fixture'])
                    auxiliary_id=re.fullmatch(r'(p\d+)_(\d+)_(mic[12])\.flac',raw.name)
                    if not original_id or not auxiliary_id or original_id[1]!=auxiliary_id[1] or original_id[2]==auxiliary_id[2] or original_id[3]!=auxiliary_id[3]:
                        raise ValueError('Must use a different verified utterance, same corpus speaker and channel')
                    if rr['member']!=f'wav48_silence_trimmed/{auxiliary_id[1]}/{raw.name}':
                        raise ValueError('Archive member identity mismatch')
                    a_pcm=n.read_pcm(ref)
                    if sha(raw)!=rr['raw_sha256'] or hashlib.sha256(a_pcm.astype('<i2').tobytes()).hexdigest()!=rr['pcm_sha256']:
                        raise ValueError('Official auxiliary FLAC or 24k PCM SHA mismatch')
                    if not 2*SR<=len(a_pcm)<=5*SR or np.array_equal(a_pcm,v):
                        raise ValueError('Reference duration or non-duplicate proof failed')
                    ref_text=rr['transcript']
                    wanted=normalized_tokens(ref_text)
                    if not wanted or any(old[j:j+len(wanted)]==wanted for j in range(len(old)-len(wanted)+1)):
                        raise ValueError('Auxiliary transcript must be distinct')
                    auxgate=gate
                    if rr.get('allow_h06_schoolteacher_split'):
                        if (cid!='H06' or raw.name!='p351_033_mic1.flac' or
                            rr['raw_sha256']!='f96c8f6cc43442572d2bb67e2e3af94d8cb58eb2e8d89ffbd7d2a8b25b11ceee' or
                            normalized_tokens(ref_text)!='as a schoolteacher he was an excellent coach'.split()):
                            raise ValueError('Auxiliary orthography exception scope mismatch')
                        raw_aux=raw_transcriber(ref)
                        r['auxiliary_raw_asr']=raw_aux['text']
                        auxgate=SemanticQAGate(lambda _: h06_aux_transcript_view(raw_aux),
                            gate.speaker_verifier,gate.speaker_threshold,gate.max_text_error)
                    same=auxgate.check(refs['voice'],ref,{'expected_transcript':ref_text,'identity_required':True})
                    qa=same['checks']
                    if not same['automatic_pass'] or normalized_tokens(qa['transcript']['observed'])!=wanted or not qa['speaker']['passed']:
                        raise ValueError('Official auxiliary exact ASR/speaker gate failed')
                    r['reference_proof']={'reference_route':rr['route'],'auxiliary_only':True,'member':rr['member'],
                       'doi':rr['doi'],'raw_sha256':rr['raw_sha256'],'pcm_sha256':rr['pcm_sha256'],'speaker':qa['speaker'],
                       'transcript':ref_text,'observed':qa['transcript']['observed']}
                else:raise ValueError('Invalid preregistered reference route')
                spec={'case_id':cid,'ref_audio':str(ref),'ref_text':ref_text,
                      'text':' '.join(outer_after),'target_seconds':(outer_h-outer_l)/SR,
                      'seed':42,'directory':str(folder)}
                r['donor_request']=spec; report['model_calls']+=1;save()
                donor=generate(spec)
            donor=Path(donor);r['donor_sha256']=sha(donor)
            if research_wider_tempo:
                pins={'H05':'c50a483c9f22cebe2daf916e14e874242adf66d37c08c6f7189184a35fb11943',
                      'H09':'b0c9961f756b236fa6f059e913926b6abe4d1d870030e85708521e881b10ab34',
                      'H06':'40345b74fc37f813ce5be724a0ef69b18bac4edcc91096b72d67283dbda1e6af'}
                if r['donor_sha256']!=pins[cid]:raise ValueError('Wider-tempo donor hash mismatch')
            d=n.read_pcm(donor); obs=t(donor);r['donor_asr']=obs['text']
            tokens=normalized_tokens(obs['text'])
            dw=_flat_word_tokens(obs)
            if [w["token"] for w in dw]!=tokens:raise ValueError("Timed donor words do not exactly match donor ASR")
            if tokens!=outer_after:
                guard=exact_context_guard(outer_after,tokens,inner_after) if allow_discarded_donor_mismatch else None
                if not guard:
                    raise ValueError('Whole donor did not say exact requested context')
                r['donor_guard_tokens']=guard
            d0,d1=locate(dw,inner_after)
            if not 0<=d0<d1<=len(d):raise ValueError('Donor timing outside waveform')
            r.update(source_samples=[lo,hi],donor_samples=[d0,d1],tempo_ratio=(d1-d0)/(hi-lo))
            if r.get('donor_guard_tokens'):
                g0,g1=locate(dw,r['donor_guard_tokens'])
                if not 0<=g0<=d0<d1<=g1<=len(d):raise ValueError('Donor audit bounds invalid')
                inner_wav=folder/'donor-inner-audit.wav'
                wavfile.write(inner_wav,SR,d[g0:g1].astype(np.int16))
                r['donor_guard_asr']=t(inner_wav)['text']
                if normalized_tokens(r['donor_guard_asr'])!=r['donor_guard_tokens']:
                    raise ValueError('Isolated guarded donor crop did not say the exact anchored phrase')
            fit=fit_wsola(d[d0:d1],hi-lo,research_wider_ratio=research_wider_tempo); level=min(1.,rms(v[lo:hi])/max(1.,rms(fit)))
            bounds=[math.nextafter(q/SR,math.inf) for q in (lo,hi)]
            plan={'expected_transcript':c['expected_transcript'],'identity_required':True}
            for ms in (6,12):
                row={'fade_ms':ms,'technical_pass':False}; r['candidates'].append(row)
                target=folder/f'fade-{ms}';target.mkdir()
                try:
                    for gain in np.linspace(min(1.,level*10**(1/20)),level,41):
                        ed=apply_seams(v,lo,hi,fit*gain,ms=ms)
                        audio=ed[lo:hi]+bed[lo:hi]
                        if audio.min()>=-32112 and audio.max()<=32112:break
                    else:raise ValueError('Insufficient unchanged headroom')
                    row['gain']=float(gain)
                    dry,mix,mp3,decoded=(target/p for p in ('dry.wav','mix.wav','proof.mp3','proof-decoded.wav'))
                    wavfile.write(dry,SR,ed.astype(np.int16))
                    for key,p in [('dry',dry),('decoded',decoded)]:
                        if key=='decoded':
                            row['remix']=remix_aligned_bed(refs['voice'],dry,refs['bed'],mix,*bounds)
                            encode(mix,mp3);decode(mp3,decoded)
                            row['integrity']=n.verify_output(refs,dry,mix,mp3,*bounds)
                            if not all(row['integrity'].values()):raise ValueError('Lossless bed/outside or MP3 integrity failed')
                        result=check_gate.check(refs['voice'],p,plan); row[key+'_checks']=result['checks']
                        if not result['automatic_pass'] or normalized_tokens(result['checks']['transcript'].get('observed',''))!=new:
                            raise ValueError('Exact ASR or speaker QA failed on '+key)
                    row['technical_pass']=True
                except Exception as exc:
                    row['reason']=str(exc)
                finally:save()
            r['technical_pass']=any(x['technical_pass'] for x in r['candidates'])
        except Exception as exc:r['reason']=str(exc)
        finally:save()
    return report

def local_native(endpoint, model):
    """Build callback for one separately started, licensed pinned localhost TTS server."""
    from urllib.parse import urlsplit
    from urllib.request import Request,ProxyHandler,build_opener
    uri=urlsplit(endpoint)
    if uri.scheme!='http' or uri.hostname!='127.0.0.1' or not uri.port or uri.path not in ('','/') or uri.username:
        raise ValueError('Local pinned TTS loopback only')
    opener=build_opener(ProxyHandler({}))
    def synth(spec):
        args={'model':model,'input':"Say the following with the same voice: '"+spec['text']+"'",
              'voice_ref':str(Path(spec['ref_audio']).resolve()),'seed':spec['seed'],'response_format':'wav',
              'options':{'duration_sec':spec['target_seconds'],'num_inference_steps':32,
                         'guidance_scale':2.0,'sway_sampling_coef':-1.0}}
        req=Request(endpoint.rstrip('/')+'/v1/audio/speech',json.dumps(args).encode(),
                    {'Content-Type':'application/json'})
        with opener.open(req,timeout=240) as response:
            data=response.read(2_000_001)
        if len(data)>2_000_000 or data[:4]!=b'RIFF':raise ValueError('Expected bounded native WAV')
        folder=Path(spec['directory'])
        raw,donor=(folder/f for f in ('native-raw.wav','native-donor.wav'))
        with raw.open('xb') as handle:handle.write(data)
        ff(['-i',raw,'-ar',SR,'-ac',1,'-c:a','pcm_s16le',donor])
        return donor
    return synth
