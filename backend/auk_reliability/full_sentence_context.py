"""Private full-sentence generation, exact five-word context resynthesis.

Unlike the existing saved-donor route, all five authorized words may be
acoustically regenerated. Never use this helper without authenticated explicit
context resynthesis consent and exact registered aligned stems.
"""
from pathlib import Path
import json, subprocess, tempfile
from .core import EditorError, atomic_json, normalized_tokens as tokens, sha256_file
from .local_literal import preflight_local_reference
from .saved_donor import _strict_words, _fit_wsola, _apply_seams
from .transplant import _read_mono, _write_mono, SAMPLE_RATE


def _fail(message):
    raise EditorError('full_sentence_context_ineligible',message)


def _readback(gate,path,expected,*,timed=False):
    path=Path(path);before=sha256_file(path)
    raw=gate.transcriber(path)
    if sha256_file(path)!=before:_fail('Audio changed during context readback.')
    text=raw.get('text','') if isinstance(raw,dict) else raw
    if not isinstance(text,str) or tokens(text)!=tokens(expected):
        _fail('Exact full or fixed local context readback failed.')
    result={'expected':expected,'observed':text,'exact':True,'sha256':before}
    if timed:
        words=_strict_words(raw,len(_read_mono(path)))
        if any(a['end']>b['start'] for a,b in zip(words,words[1:])):
            _fail('Context ASR timings overlap.')
        result['words']=words
    return result


def _pcm(p,frames=None):
    pcm=_read_mono(p)
    if not pcm or (frames is not None and len(pcm)!=frames) or any(abs(x)>=32767 for x in pcm):
        _fail('Missing, clipped or frame-mismatched PCM.')
    return pcm


def _codec(source,folder,stem,frames):
    path=folder/(stem+'.mp3');decoded=folder/(stem+'-decoded.wav')
    def ff(args):subprocess.run(args,check=True,capture_output=True,timeout=30)
    ff(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(source),'-map','0:a:0','-map_metadata','-1','-ar','48000','-c:a','libmp3lame','-b:a','320k','-n',str(path)])
    ff(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(path),'-map','0:a:0','-ac','1','-ar','24000','-c:a','pcm_s16le','-n',str(decoded)])
    _pcm(decoded,frames)
    return decoded


def preflight_full_sentence(full,p,proof,gate,folder,spec):
    """All original raw/MP3 full and fixed local controls precede generation."""
    folder=Path(folder);full=Path(full);full_hash=sha256_file(full)
    if not spec or spec['sample_range']!=p['delivery_review']['complete_review']['nested_samples']:
        _fail('Authenticated fixed local crop required.')
    active,ref,reftext,codec_hashes=preflight_local_reference(full,p,proof,gate,folder,full_sentence_context=True)
    if sha256_file(full)!=full_hash or _pcm(full)!=_pcm(ref,proof['frames']):
        _fail('Full source reference changed during preflight.')
    lo,hi=spec['sample_range'];frames=proof['frames'];old=p['source_text'];before=spec['before']
    for path in proof['paths'].values():_pcm(path,frames)
    if not 0<=lo<hi<=frames:_fail('Invalid authenticated context frame bounds.')
    report={'sample_range':[lo,hi],'checks':{},'status':'not_completed','first_mixed_noop_codec_hashes':codec_hashes}
    evidence=folder/'full-context-source-qa.json'
    # Bind all original controls before any callbacks above or in this loop
    # can alter a different control that has not yet been read back.
    control_hashes={full:full_hash,**{path:proof['hashes'][name] for name,path in proof['paths'].items()},
                    folder/'untouched.mp3':codec_hashes['noop_mp3_sha256'],folder/'untouched-decoded.wav':codec_hashes['noop_decoded_sha256']}
    def recheck_controls():
        if any(sha256_file(path)!=h for path,h in control_hashes.items()):
            _fail('Original source or no-op control changed before/during context readback.')
    def check(name,path,text,timed=False):
        recheck_controls();report['checks'][name]=_readback(gate,path,text,timed=timed);recheck_controls();atomic_json(evidence,report)
    try:
        with tempfile.TemporaryDirectory(prefix='full-context-source-',dir=folder) as tmp:
            d=Path(tmp)
            # The shared preflight already established these full texts. Repeat
            # with the same hash-bound readback helper, including strict timed source.
            mixed=proof['paths']['original_mix'];decoded=folder/'untouched-decoded.wav'
            recheck_controls()
            dry_decoded=_codec(ref,d,'dry-noop',frames)
            control_hashes[d/'dry-noop.mp3']=sha256_file(d/'dry-noop.mp3');control_hashes[dry_decoded]=sha256_file(dry_decoded)
            recheck_controls()
            for label,path in [('source-dry',ref),('source-mixed',mixed),
                               ('source-dry-noop',dry_decoded),('source-mixed-noop',decoded)]:
                pcm=_pcm(path,frames);check(label+'-full',path,old,timed=(label=='source-dry'))
                cut=d/(label+'-fixed-cut.wav');_write_mono(cut,pcm[lo:hi]);check(label+'-local',cut,before,timed=(label=='source-dry'))
            source_words=report['checks']['source-dry-full']['words'];i=active['reviewed_span_words']['source_token_start']
            authenticated=[{'word':tokens(w['word'])[0],'start':round(float(w['start'])*SAMPLE_RATE),'end':round(float(w['end'])*SAMPLE_RATE)} for w in active['reviewed_span_words']['words']]
            if source_words[i:i+5]!=authenticated or [authenticated[0]['start'],authenticated[-1]['end']]!=[lo,hi]:
                _fail('Source full timing differs from authenticated nested crop.')
            recheck_controls()
        if sha256_file(full)!=full_hash or _pcm(full)!=_pcm(ref,frames):_fail('Full source changed during source controls.')
        report['status']='exact_source_controls';atomic_json(evidence,report)
        return active,ref,reftext,report
    except Exception as exc:
        report['status']='abstained';report['reason']=getattr(exc,'code',type(exc).__name__);atomic_json(evidence,report);raise


def resynthesize_reviewed_context(full,donor,active,expected,spec,source_report,gate,output):
    """Crop the unique full donor five-word span; fit once with existing WSOLA."""
    import numpy as np
    full,donor,output=map(Path,(full,donor,output));source_hash=sha256_file(full);donor_hash=sha256_file(donor)
    source=np.asarray(_pcm(full),dtype=np.int32);generated=np.asarray(_pcm(donor),dtype=np.int32)
    if not 12000<=len(generated)<=168000 or source_report.get('status')!='exact_source_controls':
        _fail('Full donor duration or source controls invalid.')
    lo,hi=spec['sample_range'];after=spec['after'];before=spec['before'];i=active['reviewed_span_words']['source_token_start']
    if (tokens(expected)[i:i+5]!=tokens(after) or tokens(active['source_text'])[i:i+5]!=tokens(before)
        or not 0<=lo<hi<=len(source)):_fail('Context occurrence differs from authenticated review.')
    evidence=output.parent/'full-context-fit.json';report={'status':'not_completed','source_sha256':source_hash,'donor_sha256':donor_hash,'authorized_samples':[lo,hi]}
    def save():atomic_json(evidence,report)
    try:
        raw=_readback(gate,donor,expected,timed=True);report['full_donor']=raw;save()
        selected=raw['words'][i:i+5];dl,dh=selected[0]['start'],selected[-1]['end']
        if [w['word'] for w in selected]!=tokens(after) or not 0<=dl<dh<=len(generated):
            _fail('Donor context timing invalid.')
        with tempfile.TemporaryDirectory(prefix='full-donor-crop-',dir=output.parent) as tmp:
            cut=Path(tmp)/'donor-fixed-five.wav';_write_mono(cut,generated[dl:dh].astype(np.int16));local=_readback(gate,cut,after,timed=True)
        report['local_donor']=local;report['donor_crop_samples']=[dl,dh]
        source_words=source_report['checks']['source-dry-local']['words'];donor_words=local['words']
        source_span=source_words[-1]['end']-source_words[0]['start'];donor_span=donor_words[-1]['end']-donor_words[0]['start']
        if min(source_span,donor_span)<=0:_fail('Invalid local spoken duration.')
        total=(dh-dl)/(hi-lo);spoken=donor_span/source_span
        report.update(total_duration_ratio=total,spoken_duration_ratio=spoken);save()
        if not (.85<=total<=1.15 and .85<=spoken<=1.15):_fail('Full context fit outside unchanged 15% duration bounds.')
        edited=_apply_seams(source,lo,hi,_fit_wsola(generated[dl:dh],hi-lo))
        if sha256_file(full)!=source_hash or sha256_file(donor)!=donor_hash:
            _fail('Source or donor changed after exact readback.')
        if output.exists():_fail('Output already exists.')
        _write_mono(output,edited.astype(np.int16))
        if not np.array_equal(np.asarray(_pcm(output,len(source))),edited):_fail('Context output PCM differs.')
        report.update(status='context_resynthesized',changed_samples=int(np.count_nonzero(edited!=source)),fade_ms=6,gain=1.,resynthesized_neighbor_words=True,output_sha256=sha256_file(output));save()
        return report
    except Exception as exc:
        report['status']='abstained';report['reason']=getattr(exc,'code',type(exc).__name__);save();raise


def postflight_full_sentence(folder,dry,mixed,decoded,proof,gate,expected,spec,source_report):
    """Additional full raw mix, dry codec full/local and paired mixed identity.

    The existing verified final MP3 gate still checks the decoded mix, all fixed
    raw and decoded local crops, original bed and exact exterior.
    """
    from .verified_delivery import strict_gate
    folder=Path(folder);lo,hi=spec['sample_range'];frames=proof['frames'];evidence=folder/'full-context-output-qa.json'
    report={'status':'not_completed','checks':{}}
    def check(name,path,text):
        report['checks'][name]=_readback(gate,path,text);atomic_json(evidence,report)
    try:
        _pcm(mixed,frames)
        check('candidate-mixed-raw-full',mixed,expected)
        with tempfile.TemporaryDirectory(prefix='full-context-output-',dir=folder) as tmp:
            d=Path(tmp);codec=_codec(dry,d,'dry',frames)
            check('candidate-dry-decoded-full',codec,expected)
            cut=d/'candidate-dry-decoded-local.wav';_write_mono(cut,_pcm(codec,frames)[lo:hi]);check('candidate-dry-decoded-local',cut,spec['after'])
        original=folder/'untouched-decoded.wav';_pcm(original,frames);h=sha256_file(original)
        if (h!=source_report['checks']['source-mixed-noop-full']['sha256'] or
            h!=source_report['first_mixed_noop_codec_hashes']['noop_decoded_sha256'] or
            sha256_file(folder/'untouched.mp3')!=source_report['first_mixed_noop_codec_hashes']['noop_mp3_sha256']):
            _fail('Original mixed no-op no longer equals qualified source control.')
        report['paired_mixed_identity']=strict_gate(gate,original,decoded,expected)
        if sha256_file(original)!=h or sha256_file(folder/'untouched.mp3')!=source_report['first_mixed_noop_codec_hashes']['noop_mp3_sha256']:
            _fail('Original mixed no-op changed during speaker gate.')
        report['status']='exact_full_context_output';atomic_json(evidence,report);return report
    except Exception as exc:
        report['status']='abstained';report['reason']=getattr(exc,'code',type(exc).__name__);atomic_json(evidence,report);raise
