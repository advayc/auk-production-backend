"""Private subprocess only; fixed pinned offline Qwen literal donor call."""
import hashlib, importlib.util, json, os, shutil, socket, sys, wave
from pathlib import Path


def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def run():
    if len(sys.argv) not in (4,5) or (len(sys.argv)==5 and sys.argv[4]!='--full-sentence-context'):
        raise RuntimeError('Private server arguments required')
    full_sentence_context=len(sys.argv)==5
    cap=84 if full_sentence_context else 48
    model,folder,expected_lock=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    lock_path=Path(__file__).with_name('local_literal_model_lock.json')
    if digest(lock_path)!=expected_lock:raise RuntimeError('Unexpected local literal lock hash')
    lock=json.loads(lock_path.read_text());req=json.loads((folder/'literal-request.json').read_text())
    if set(req)!= {'reference_path','reference_sha256','reference_text','literal_text'}:raise RuntimeError('Invalid fixed worker request')
    ref=Path(req['reference_path'])
    if digest(ref)!=req['reference_sha256']:raise RuntimeError('Reference changed')
    with wave.open(str(ref)) as w:
        if w.getframerate()!=24000 or w.getnchannels()!=1 or w.getsampwidth()!=2 or w.getcomptype()!='NONE' or not 48000<=w.getnframes()<=120000:raise RuntimeError('Reference format/duration not qualified')
    for key,val in lock['model_files'].items():
        file=model/key
        if file.is_symlink() or digest(file)!=val:raise RuntimeError('Local pinned model file missing or changed')
    actual_files={str(p.relative_to(model)) for p in model.rglob('*') if p.is_file() and '.cache' not in p.relative_to(model).parts}
    if actual_files!=set(lock['model_files']):raise RuntimeError('Unexpected local model file')
    spec=importlib.util.find_spec('qwen_tts');pkg=Path(spec.origin).parent
    actual={str(p.relative_to(pkg)):digest(p) for p in pkg.rglob('*') if p.is_file() and '__pycache__' not in p.relative_to(pkg).parts}
    if actual!=lock['package_files']:raise RuntimeError('Pinned Qwen code mismatch')
    # Load the verified bytes from a private copy without stale compiled pyc.
    stage=folder/'pinned-code';stage.mkdir(mode=0o700)
    for name,h in lock['package_files'].items():
        target=stage/'qwen_tts'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(pkg/name,target)
        if digest(target)!=h:raise RuntimeError('Staged pinned code changed')
    sys.path.insert(0,str(stage))
    if not all(os.environ.get(k)=='1' for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE')):raise RuntimeError('Offline environment required')
    # Defense in depth for a verified local Python model. Host deployment must
    # additionally restrict network/filesystem at OS level; no internet sockets.
    old_connect,old_connect_ex=socket.socket.connect,socket.socket.connect_ex
    def connect(s,*args,**kwargs):
        if s.family in (socket.AF_INET,socket.AF_INET6):raise RuntimeError('Network forbidden for local generation')
        return old_connect(s,*args,**kwargs)
    def connect_ex(s,*args,**kwargs):
        if s.family in (socket.AF_INET,socket.AF_INET6):raise RuntimeError('Network forbidden for local generation')
        return old_connect_ex(s,*args,**kwargs)
    socket.socket.connect=connect;socket.socket.connect_ex=connect_ex
    import torch,numpy as np,soundfile as sf
    from qwen_tts import Qwen3TTSModel
    if torch.__version__!=lock['torch']:raise RuntimeError('Pinned CPU Torch runtime mismatch')
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    model=Qwen3TTSModel.from_pretrained(str(model),device_map={'':'cpu'},dtype=torch.bfloat16,attn_implementation='eager',local_files_only=True,trust_remote_code=False,use_safetensors=True)
    if digest(ref)!=req['reference_sha256']:raise RuntimeError('Reference changed before inference')
    torch.manual_seed(42)
    with (folder/'generation-started.json').open('x') as f:json.dump({'model':lock['model'],'revision':lock['model_revision'],'code':lock['code_revision'],'seed':42,'cap':cap,'sampling':'checkpoint defaults','model_calls':1},f)
    with torch.inference_mode():
        waves,sr=model.generate_voice_clone(text=req['literal_text'],language='English',ref_audio=str(ref),ref_text=req['reference_text'],x_vector_only_mode=False,non_streaming_mode=True,max_new_tokens=cap)
    if len(waves)!=1 or sr!=24000:raise RuntimeError('Unexpected literal donor output')
    z=np.asarray(waves[0]);
    if z.ndim!=1 or not 12000<=len(z)<=(168000 if full_sentence_context else 120000) or not np.isfinite(z).all() or np.max(np.abs(z))>=1:raise RuntimeError('Donor PCM duration/amplitude invalid')
    out=folder/'generated-donor.wav'
    if out.exists():raise RuntimeError('Output already exists')
    sf.write(str(out),z,sr,subtype='PCM_16')
    print('Single local literal donor completed',len(z),digest(out),flush=True)

if __name__=='__main__':run()
