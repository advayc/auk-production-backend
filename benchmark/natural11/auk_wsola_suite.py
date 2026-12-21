"""Private research eval only. Plug in one approved local donor call per case, or replay donors."""
import hashlib, json, math, subprocess
from pathlib import Path
import numpy as np
from scipy.io import wavfile

from auk_anchored_wsola import fit_wsola, apply_seams
from auk_reliability.core import normalized_tokens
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

def run(fixtures,out,case_ids,manifest_sha,gate,*,donors=None,generate=None,max_calls=0):
    """generate(spec)->existing local WAV path. No default generation; max one call per row."""
    fixtures,out=Path(fixtures),Path(out)
    if not 0<=max_calls<=11 or (not generate and max_calls):
        raise ValueError('Explicit call budget 0..11 required')
    manifest=fixtures/'natural11.json'
    if sha(manifest)!=manifest_sha:raise ValueError('Fixture manifest differs from registered SHA256')
    meta=json.loads(manifest.read_text())
    cases={c['id']:c for c in meta['cases']}
    if not 1<=len(case_ids)<=11 or len(set(case_ids))!=len(case_ids) or not set(case_ids)<=cases.keys():
        raise ValueError('Use one suite and a predeclared case list')
    out.mkdir(parents=True)
    t=gate.transcriber; donors=donors or {}
    if not t or not gate.speaker_verifier: raise ValueError('Pinned ASR and speaker QA both required')
    report={'suite':meta.get('suite','natural11'),'manifest_sha256':manifest_sha,'human_listening':'unscored',
            'release_eligible':False,'model_calls':0,'cases':[]}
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
                # Use the longest disjoint whole-word prefix/suffix; no cut through a reference word.
                zones=[(0,a),(b,len(old))]
                choices=[]
                for first,last in zones:
                    for x in range(first,last):
                        for y in range(x+1,last+1):
                            s,e=round(src_words[x]['start']*SR),round(src_words[y-1]['end']*SR)
                            if 2*SR<=e-s<=5*SR:choices.append((e-s,-x,x,y,s,e))
                if not choices:raise ValueError('No disjoint 2–5 s same-speaker reference')
                _,_,x,y,s,e=max(choices)
                if not (0<=s<e<=outer_l or outer_h<=s<e<=len(v)):raise ValueError('Reference overlaps edited support')
                ref=folder/'same-speaker-reference.wav';wavfile.write(ref,SR,v[s:e].astype(np.int16))
                if normalized_tokens(t(ref)['text'])!=old[x:y]:raise ValueError('Reference transcript failed exact preflight')
                spec={'case_id':cid,'ref_audio':str(ref),'ref_text':' '.join(old[x:y]),
                      'text':' '.join(outer_after),'target_seconds':(outer_h-outer_l)/SR,
                      'seed':42,'directory':str(folder)}
                r['donor_request']=spec; report['model_calls']+=1;save()
                donor=generate(spec)
            donor=Path(donor);r['donor_sha256']=sha(donor)
            d=n.read_pcm(donor); obs=t(donor);r['donor_asr']=obs['text']
            if normalized_tokens(obs['text'])!=outer_after:raise ValueError('Whole donor did not say exact requested context')
            dw=_flat_word_tokens(obs)
            if [w["token"] for w in dw]!=outer_after:raise ValueError("Timed donor words do not exactly match frozen context")
            d0,d1=locate(dw,inner_after)
            if not 0<=d0<d1<=len(d):raise ValueError('Donor timing outside waveform')
            fit=fit_wsola(d[d0:d1],hi-lo); level=min(1.,rms(v[lo:hi])/max(1.,rms(fit)))
            r.update(source_samples=[lo,hi],donor_samples=[d0,d1],tempo_ratio=(d1-d0)/(hi-lo))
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
                        result=gate.check(refs['voice'],p,plan); row[key+'_checks']=result['checks']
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
