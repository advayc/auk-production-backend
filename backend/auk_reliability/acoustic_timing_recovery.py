"""Private research prototype for exact-text, single-word donor timing recovery.

Private host-only experiment; no CLI, notebook, or public release path. Run only on authorized full
context PCM with independently verified source and donor transcripts. CTC
scores are fit heuristics, not correctness probabilities. Final real ASR,
speaker, encoded-format, original-bed and human review are separate gates.
"""
from __future__ import annotations
import math, tempfile, wave, os
from pathlib import Path
from .core import EditorError, normalized_tokens, sha256_file, command
from .transplant import localized_transplant
SAMPLE_RATE=24000

def abort(reason):
    raise EditorError('acoustic_timing_unqualified',reason)

def checked_pcm(path):
    with wave.open(str(path)) as w:
        if (w.getframerate(),w.getnchannels(),w.getsampwidth(),w.getcomptype())!=(SAMPLE_RATE,1,2,'NONE'):abort('Expected normalized mono PCM16 audio')
        n=w.getnframes()
        if not 0<n<=30*SAMPLE_RATE:abort('Research scope is at most 30 seconds')
        data=w.readframes(n)
        if len(data)!=2*n:abort('Invalid PCM length')
        return data,n

def validate_words(observation,expected,frames):
    if normalized_tokens(observation.get('text',''))!=expected:abort('Non-exact transcript')
    ws=observation.get('words')
    if not isinstance(ws,list) or len(ws)!=len(expected):abort('Word count mismatch')
    prev=0
    for token,w in zip(expected,ws):
        if normalized_tokens(w.get('word',''))!=[token]:abort('Word index mismatch')
        a,b=w.get('start'),w.get('end')
        if type(a) not in (int,float) or type(b) not in (int,float) or not(math.isfinite(a) and math.isfinite(b) and prev<=a<b<=frames/SAMPLE_RATE+1e-8):abort('Invalid or overlapping bounds')
        prev=b
    return ws

def acoustic_candidate(source,donor,start,end,source_text,edited_text,output,*,asr,aligner, prior_error):
    """Create a private *unqualified* candidate after ordinary duration failure.

    Host must provide independent callable ASR and CTC services; never accept
    CTC timings from request parameters. Passing ordinary worker outputs are
    never replaced here. No signed/reviewed transcript or verified-delivery
    path is modified. All input/output paths must belong to a private scratch
    request directory. Caller must perform actual final quality review.
    """
    if prior_error!='transplant_duration_mismatch':abort('Only ordinary duration failures are eligible')
    source,donor,output=[Path(x).resolve() for x in (source,donor,output)]
    if source==donor or output in (source,donor) or output.exists():abort('Output must be a new private file')
    src,sn=checked_pcm(source);_,dn=checked_pcm(donor)
    if not all(type(x) in (int,float) and math.isfinite(x) for x in (start,end)) or not 0<=start<end<=sn/SAMPLE_RATE:abort('Invalid verified source interval')
    a,b=normalized_tokens(source_text),normalized_tokens(edited_text)
    idx=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]
    if len(a)!=len(b) or len(idx)!=1 or not 0<idx[0]<len(a)-1:abort('Exactly one internal word replacement required')
    i=idx[0]
    if not all(len(w)>0 for w in (a[i],b[i])):abort('Empty target')
    # Context tokens may be repeated, but full sequence and aligned position must be exact.
    hashes={p:sha256_file(p) for p in (source,donor)}
    timing={}
    inputs=((source,a,sn),(donor,b,dn))
    independently_observed={path:validate_words(asr(path),tokens,n) for path,tokens,n in inputs}
    for path,tokens,n in inputs:
        independent=independently_observed[path]
        # No punctuation or digits sent to forced aligner: normalized exact ASR
        # identity above already checked. Only English word tokens supported.
        aligned=aligner(path,' '.join(tokens))
        cwords=validate_words(aligned,tokens,n)
        for k in (i-1,i,i+1):
            score=cwords[k].get('alignment_score')
            if type(score) not in (float,int) or not math.isfinite(score) or not .75<=score<=1:abort('Weak local acoustic fit')
            if min(cwords[k]['end'],independent[k]['end'])<=max(cwords[k]['start'],independent[k]['start']):abort('Acoustic and ASR local cores do not intersect')
        timing[path]=aligned
    if any(sha256_file(p)!=h for p,h in hashes.items()):abort('Input changed during alignment')
    if not start<=timing[source]['words'][i]['start']<timing[source]['words'][i]['end']<=end:abort('Acoustic target outside verified selection')
    # Existing strict transplant uses the CTC acoustic timing only. The CTC
    # text is not an independent transcript/acceptance gate.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        candidate=Path(tmp)/'candidate.wav'
        info=localized_transplant(source,donor,lambda p: timing[p.resolve()],start,end,source_text,edited_text,candidate,allow_local_donor=False,allow_borrowed_room=False)
        if info.get('span_strategy')!='changed_only' or info.get('regenerated_neighbor_words'):abort('Refuse neighbor regeneration')
        raw,num=checked_pcm(candidate)
        lo,hi=round(start*SAMPLE_RATE),round(end*SAMPLE_RATE)
        if num!=sn or raw[:2*lo]!=src[:2*lo] or raw[2*hi:]!=src[2*hi:] or raw==src:abort('Candidate violates exact frame or protected PCM')
        if any(sha256_file(p)!=h for p,h in hashes.items()):abort('Input changed during split')
        try:os.link(candidate,output)
        except FileExistsError:abort('Output already exists')
    return {**info,'experimental':'independent_acoustic_timing_research_only','promotion':'pending final independent transcript/speaker/encoded/background/naturalness checks','source_sha256':hashes[source],'donor_sha256':hashes[donor],'output_sha256':sha256_file(output)}

def qualify_acoustic_preview(folder, source, processing, gate, expected, timeout):
    """Private research preview, not verified delivery or final export."""
    from .verified_delivery import strict_gate
    import json
    folder=Path(folder);source=Path(source);processing=Path(processing)
    original,n=checked_pcm(source); proc,m=checked_pcm(processing)
    if n!=m:abort('Processing length changed')
    target=folder/'acoustic-preview.mp3';decoded=folder/'acoustic-preview-decoded.wav'
    if target.exists() or decoded.exists():abort('Preview paths must be new')
    saved=sha256_file(processing);source_sha=sha256_file(source)
    try:
        command(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(processing),'-map','0:a:0','-map_metadata','-1','-ar','48000','-c:a','libmp3lame','-b:a','320k','-n',str(target)],timeout=timeout)
        digest=sha256_file(target)
        meta=json.loads(command(['ffprobe','-v','error','-show_entries','stream=codec_name,sample_rate,channels,bit_rate:format=duration','-of','json',str(target)],timeout=timeout))
        stream=meta['streams'][0];duration=float(meta['format']['duration'])
        if stream['codec_name']!='mp3' or int(stream['sample_rate'])!=48000 or int(stream['channels'])!=1 or int(stream['bit_rate'])!=320000 or not math.isfinite(duration) or abs(duration-n/SAMPLE_RATE)>.15:
            abort('Invalid preview codec')
        command(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(target),'-map','0:a:0','-ac','1','-ar','24000','-c:a','pcm_s16le','-n',str(decoded)],timeout=timeout)
        import array
        raw,k=checked_pcm(decoded);x=array.array('h');x.frombytes(raw)
        if k!=n or any(abs(v)>=32767 for v in x):abort('Decoded sample count or clipping failure')
        qa=strict_gate(gate,source,decoded,expected,folder/'acoustic-preview-qa.json')
        if sha256_file(target)!=digest or sha256_file(processing)!=saved or sha256_file(source)!=source_sha:abort('Preview inputs changed')
        return {'path':str(target),'sha256':digest,'decoded_path':str(decoded),'decoded_qa':qa,'processing_sha256':saved,'frames':n,'human_listening':'pending','research_only':True}
    except Exception:
        target.unlink(missing_ok=True)
        raise
