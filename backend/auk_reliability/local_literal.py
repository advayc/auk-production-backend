"""Opt-in local literal donor boundary, offline pinned model, one bounded call."""
import hashlib,json,os,re,signal,subprocess,time,wave
from pathlib import Path
from .core import EditorError,atomic_json,sha256_file,normalized_tokens
from .transplant import _read_mono
from .saved_donor import _strict_words
from .complete_review import nested_parameters

MAX_RUNTIME_SECONDS=90
FULL_SENTENCE_RUNTIME_SECONDS=180
RSS_CAP_BYTES=int(4.8*1024**3)
MIN_AVAILABLE_BYTES=int(.7*1024**3)


def _fail(reason):raise EditorError('local_literal_ineligible',reason)


class LocalLiteralAdapter:
    """Host-owned configuration only; never expose runtime path/config to clients."""
    def __init__(self,python,model_dir):
        # Retain virtualenv invocation path (resolving symlink would bypass venv).
        self.python=Path(python).absolute();self.model=Path(model_dir).resolve()
        self.runner=Path(__file__).with_name('local_literal_runner.py').resolve()
        self.lock=Path(__file__).with_name('local_literal_model_lock.json').resolve()
        self.integrity={str(p):sha256_file(p) for p in (self.python,self.runner,self.lock)}
        self.fingerprint=hashlib.sha256(json.dumps(self.integrity,sort_keys=True).encode()).hexdigest()
        if not self.model.is_dir():_fail('Local model directory unavailable; no download fallback.')
    def synthesize(self,reference,reference_hash,reference_text,literal_text,folder,*,deadline=None):
        return self._synthesize(reference,reference_hash,reference_text,literal_text,folder,deadline=deadline,full_sentence_context=False)

    def synthesize_full_sentence_context(self,reference,reference_hash,reference_text,literal_text,folder,*,deadline=None):
        """Host-selected single complete utterance donor; no per-request tuning."""
        return self._synthesize(reference,reference_hash,reference_text,literal_text,folder,deadline=deadline,full_sentence_context=True)

    def _synthesize(self,reference,reference_hash,reference_text,literal_text,folder,*,deadline,full_sentence_context):
        if any(sha256_file(Path(p))!=h for p,h in self.integrity.items()):_fail('Configured local runtime changed.')
        if sha256_file(reference)!=reference_hash:_fail('Reference snapshot changed.')
        if any((folder/name).exists() for name in ('literal-request.json','generation-started.json','generated-donor.wav')):_fail('Local donor request already used.')
        try:import psutil
        except ImportError:_fail('Local memory watchdog unavailable.')
        cap=FULL_SENTENCE_RUNTIME_SECONDS if full_sentence_context else MAX_RUNTIME_SECONDS
        budget=min(cap,deadline-time.monotonic()) if deadline is not None else cap
        if budget<=0 or psutil.virtual_memory().available<MIN_AVAILABLE_BYTES:_fail('Local generation budget or memory unavailable.')
        atomic_json(folder/'literal-request.json',{'reference_path':str(Path(reference).resolve()),'reference_sha256':reference_hash,'reference_text':reference_text,'literal_text':literal_text})
        # No inherited auth/proxy environment or remote provider configuration.
        home=folder/'local-home';home.mkdir(mode=0o700)
        env={'PATH':'/usr/bin:/bin','HOME':str(home),'HF_HOME':str(home/'hf'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'-1','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','NUMBA_NUM_THREADS':'2','LANG':'C.UTF-8'}
        start=time.monotonic();peak=0;reason=None;proc=None
        try:
            with (folder/'local-literal.log').open('x') as log:
                proc=subprocess.Popen([str(self.python),'-u',str(self.runner),str(self.model),str(folder.resolve()),self.integrity[str(self.lock)]]+(['--full-sentence-context'] if full_sentence_context else []),cwd=str(folder),env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                while proc.poll() is None:
                    try:
                        parent=psutil.Process(proc.pid);rss=sum(x.memory_info().rss for x in [parent]+parent.children(recursive=True) if x.is_running());peak=max(peak,rss)
                    except psutil.NoSuchProcess:rss=0
                    except psutil.AccessDenied:reason='memory_watchdog_unavailable';break
                    if rss>RSS_CAP_BYTES or psutil.virtual_memory().available<MIN_AVAILABLE_BYTES:reason='memory_cap';break
                    if time.monotonic()-start>=budget:reason='timeout';break
                    time.sleep(.25)
        finally:
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=5)
            report={'adapter_sha256':self.fingerprint,'returncode':None if proc is None else proc.returncode,'elapsed_seconds':time.monotonic()-start,'peak_rss_bytes':peak,'reason':reason,'model_calls':int((folder/'generation-started.json').is_file())}
            atomic_json(folder/'local-supervisor.json',report)
        out=folder/'generated-donor.wav'
        if reason or proc is None or proc.returncode or report['model_calls']!=1 or not out.is_file() or out.is_symlink():_fail('Single local donor attempt failed; no retry or fallback.')
        if sha256_file(reference)!=reference_hash:_fail('Reference changed during generation.')
        with wave.open(str(out)) as w:
            if w.getframerate()!=24000 or w.getnchannels()!=1 or w.getsampwidth()!=2 or w.getcomptype()!='NONE' or not 12000<=w.getnframes()<=(168000 if full_sentence_context else 120000):_fail('Generated donor PCM format or duration invalid.')
            frames=w.getnframes()
        pcm=_read_mono(out)
        if len(pcm)!=frames or any(abs(x)>=32767 for x in pcm):_fail('Generated donor PCM missing/clipped.')
        report['output_sha256']=sha256_file(out);atomic_json(folder/'local-supervisor.json',report)
        return out,report


def preflight_local_reference(full,p,proof,gate,folder,*,full_sentence_context=False):
    """Require raw full source and exact no-op decoded readback before generation."""
    if p.get('rights_confirmed') is not True:_fail('Rights not confirmed.')
    active=nested_parameters(p,p['delivery_review']['complete_review'],full_sentence_context=full_sentence_context)
    old=normalized_tokens(p['source_text']);after=normalized_tokens(active['edited_segment_text']);before=normalized_tokens(active['segment_text'])
    if after[2] in old:_fail('Requested replacement occurs in original reference; target leakage guard.')
    ref=proof['paths']['dry'];frames=proof['frames']
    if not 48000<=frames<=120000:_fail('Original reference must be two to five seconds.')
    if sha256_file(ref)!=proof['hashes']['dry']:_fail('Reference snapshot mismatch.')
    full_hash=sha256_file(full) if full_sentence_context else None
    def recheck_source():
        if full_sentence_context and (sha256_file(full)!=full_hash or any(sha256_file(path)!=proof['hashes'][name] for name,path in proof['paths'].items())):
            _fail('Full source or original stems changed during context preflight.')
    recheck_source()
    raw=gate.transcriber(full);recheck_source();words=_strict_words(raw,frames)
    if [w['word'] for w in words]!=old or words[-1]['end']-words[0]['start']<48000:_fail('Raw full source/timed reference insufficient or not exact.')
    i=active['reviewed_span_words']['source_token_start'];selected=words[i:i+5]
    expected=[{'word':normalized_tokens(w['word'])[0],'start':round(float(w['start'])*24000),'end':round(float(w['end'])*24000)} for w in active['reviewed_span_words']['words']]
    if selected!=expected or [w['word'] for w in selected]!=before:_fail('Raw nested source timings differ from complete review.')
    no_op=folder/'untouched.mp3';decoded=folder/'untouched-decoded.wav'
    def ff(args):subprocess.run(args,check=True,capture_output=True,timeout=30)
    ff(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(proof['paths']['original_mix']),'-map','0:a:0','-map_metadata','-1','-ar','48000','-c:a','libmp3lame','-b:a','320k','-n',str(no_op)])
    ff(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(no_op),'-map','0:a:0','-ac','1','-ar','24000','-c:a','pcm_s16le','-n',str(decoded)])
    if len(_read_mono(decoded))!=frames:_fail('Original no-op decoded frame count differs.')
    # Full-context qualification must bind the *first* codec artifact before
    # any readback callback; a later good transcript cannot bless changed PCM.
    recheck_source()
    codec_hashes={'noop_mp3_sha256':sha256_file(no_op),'noop_decoded_sha256':sha256_file(decoded)} if full_sentence_context else None
    no_op_asr=gate.transcriber(decoded)
    recheck_source()
    if full_sentence_context and codec_hashes!={'noop_mp3_sha256':sha256_file(no_op),'noop_decoded_sha256':sha256_file(decoded)}:
        _fail('Original mixed no-op codec artifact changed during first readback.')
    if normalized_tokens(no_op_asr.get('text',''))!=old:_fail('Original no-op decoded transcript not exact.')
    atomic_json(folder/'local-reference-preflight.json',{'source_asr':raw,'no_op_asr':no_op_asr,'reference_sha256':proof['hashes']['dry'],'literal_text':active['edited_segment_text'],'reference_seconds':frames/24000,**(codec_hashes or {})})
    if full_sentence_context:return active,ref,raw['text'],codec_hashes
    return active,ref,raw['text']
