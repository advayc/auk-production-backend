"""Explicit manually launched private Colab pilot; no production changes or listening score."""
from pathlib import Path
import hashlib, json, os, secrets, shutil, signal, socket, subprocess, sys, tempfile, threading, time, traceback, urllib.request
from google.colab import runtime
from IPython.display import Audio, display

RESEARCH_COMMIT='b10d7f6928265b8cd108d7da5bef139fc5ac52be'
BENCH_PIN='273d9e8ff97f27626f51adf26d347b356a956779'
RAW=f'https://raw.githubusercontent.com/advayc/auk-production-backend/{BENCH_PIN}'
CASE_PLAN={'historical11':['H02','H10'],'natural11':['N05','N08']}
MAX_CALLS=4

def run_explicitly(*, approved_local_pilot=False):
    if approved_local_pilot is not True:
        raise RuntimeError('Explicit opt-in required; never run this on production input.')
    print('Preregistered, independently reported pilot:', CASE_PLAN, 'max calls:',MAX_CALLS,flush=True)
    base=Path(tempfile.mkdtemp(prefix='auk-wsola-pilot-',dir='/content'))
    evidence=base/'evidence';evidence.mkdir()
    ctx={'__name__':'__main__'}
    status={'model_calls':0,'maximum_model_calls':MAX_CALLS,'cases':CASE_PLAN,
            'human_listening':'unscored','release_eligible':False}
    proc=worker=None
    watchdog=threading.Timer(1800,runtime.unassign);watchdog.daemon=True;watchdog.start()
    def fetch(url):
        with urllib.request.urlopen(url,timeout=35) as r:
            data=r.read(1024*1024+1)
        if len(data)>1024*1024:raise ValueError('Unexpected source size')
        return data
    def summary(report):
        return {'suite':report['suite'],'model_calls':report['model_calls'],'cases':[{
            'case':r['case'],'technical_pass':r['technical_pass'],'source_asr':r.get('source_asr'),
            'original_mp3_asr':r.get('no_op_asr'),'donor_asr':r.get('donor_asr'),
            'reason':r.get('reason'),'donor_request':r.get('donor_request'),'donor_sha256':r.get('donor_sha256'),
            'source_samples':r.get('source_samples'),'donor_samples':r.get('donor_samples'),
            'candidates':[{'fade_ms':c['fade_ms'],'technical_pass':c['technical_pass'],
                'reason':c.get('reason'),'gain':c.get('gain'),
                'dry':c.get('dry_checks',{}).get('transcript',{}).get('observed'),
                'mixed':c.get('decoded_checks',{}).get('transcript',{}).get('observed'),
                'dry_speaker':c.get('dry_checks',{}).get('speaker'),
                'mixed_speaker':c.get('decoded_checks',{}).get('speaker'),
                'waveform':c.get('integrity')} for c in r['candidates']]
            } for r in report['cases']]}
    try:
        notebook=json.loads(fetch(RAW+'/AI_Voice_Editor_Production_Colab.ipynb'))
        for step in (1,2,3):
            marker=f'# @title Step {step}.'
            cells=[''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code'
                    and ''.join(c['source']).startswith(marker)]
            assert len(cells)==1, marker
            print('Pinned setup step',step,flush=True)
            exec(compile(cells[0],f'pinned_colab_step_{step}','exec'),ctx)
        worker=ctx['AUK_WORKER'];repo=Path(ctx['REPO_DIR']);remote=ctx['BACKEND_REPO']
        for pin,paths in (
            (BENCH_PIN,['natural11.py','historical11.py','fixtures/natural11.json','fixtures/historical_function_words.json']),
            (RESEARCH_COMMIT,['auk_wsola_suite.py','auk_anchored_wsola.py']),
        ):
            subprocess.run(['git','-C',str(repo),'fetch','--quiet',remote,pin],check=True,timeout=90)
            for rel in paths:
                dst=base/rel;dst.parent.mkdir(exist_ok=True)
                dst.write_bytes(subprocess.check_output(['git','-C',str(repo),'show',
                    f'{pin}:benchmark/natural11/{rel}'],timeout=30))
        sys.path.insert(0,str(base))
        import natural11 as n
        import historical11 as h
        from auk_wsola_suite import run,local_native
        from auk_reliability.core import PROFILE_FILES, SHARED_FILES
        natural=base/'natural';historical=base/'historical'
        status['fixture_builds']={'natural11':n.build(repo,natural),'historical11':h.build(repo,historical)}
        assert (natural/'natural11.json').read_bytes()==(base/'fixtures/natural11.json').read_bytes()
        for name,location in [('natural11',natural),('historical11',historical)]:
            shutil.copy2(location/'natural11.json',evidence/f'{name}-verified-fixtures.json')
        adapter=worker.adapter
        if adapter.process is not None and adapter.process.poll() is None:
            raise RuntimeError('Another model owns the GPU')
        variant,generator=PROFILE_FILES['base_f32']
        with socket.socket() as s:
            s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        model='auk-native-tts-wsola-research'
        cfg={'host':'127.0.0.1','port':port,'backend':'cuda','device':0,'threads':2,'lazy_load':False,
             'max_loaded_models':1,'log_request_body':False,'max_request_body_bytes':65536,
             'models':[{'id':model,'family':'auk','path':str(adapter.model_dir),'task':'tts','mode':'offline',
                'session_options':{'auk.variant':variant,'auk.model_gguf':generator,
                 'auk.qwen_gguf':SHARED_FILES[0],'auk.vae_gguf':SHARED_FILES[1],
                 'auk.mem_saver':str(adapter.memory_saver).lower()}}]}
        override=adapter.binary.parent/'model_specs'/'auk.json'
        if override.is_file():cfg['model_spec_override']=str(override)
        cfgfile=base/'native-server.json';cfgfile.write_text(json.dumps(cfg))
        endpoint=f'http://127.0.0.1:{port}'
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        warm=local_native(endpoint,model)
        attempted=[]
        def generate(spec):
            # Same .18s generation headroom as N03; fit gates still use measured spoken support.
            if spec['case_id'] in attempted or len(attempted)>=MAX_CALLS:
                raise RuntimeError('Pilot model budget exhausted')
            spec['target_seconds']+=.18
            attempted.append(spec['case_id']);status['model_calls']=len(attempted)
            print('Generating one donor',spec['case_id'],spec['target_seconds'],flush=True)
            return warm(spec)
        with (evidence/'native-server.log').open('wb') as log:
            proc=subprocess.Popen([str(adapter.binary),'--config',str(cfgfile),'--no-ui'],
                    cwd=adapter.binary.parent,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            ready=time.monotonic()+180
            while time.monotonic()<ready:
                if proc.poll() is not None:raise RuntimeError('Native server exited; see log')
                try:
                    with opener.open(endpoint+'/v1/models',timeout=2) as rsp:
                        if any(x['id']==model for x in json.load(rsp).get('data',[])):break
                except OSError:pass
                time.sleep(.5)
            else:raise TimeoutError('Native server not ready in 180 seconds')
            for name,location in [('historical11',historical),('natural11',natural)]:
                sha=hashlib.sha256((location/'natural11.json').read_bytes()).hexdigest()
                result=run(location,evidence/name,CASE_PLAN[name],sha,worker.gate,generate=generate,max_calls=2)
                status[name]=summary(result)
                print(name,json.dumps(status[name],indent=2),flush=True)
    except Exception as exc:
        status.update(error=type(exc).__name__,detail=str(exc));print(traceback.format_exc(),flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=8)
        if worker is None:worker=ctx.get('AUK_WORKER')
        if worker is not None:
            try:worker.close()
            except Exception as exc:status['worker_close_error']=repr(exc)
        (evidence/'summary.json').write_text(json.dumps(status,indent=2))
        print('PILOT SUMMARY',json.dumps(status,indent=2),flush=True)
        finish=threading.Timer(240,runtime.unassign);finish.daemon=True;finish.start()
        # Emit only the authorized notebook's local research evidence. No external audio uploads.
        for name,case_ids in CASE_PLAN.items():
            results={x['case']:x for x in status.get(name,{}).get('cases',[])}
            for cid in case_ids:
                row=results.get(cid)
                if not row:continue
                folder=evidence/name/cid
                donor=folder/'native-donor.wav'
                if donor.is_file():
                    print('Research donor',cid,hashlib.sha256(donor.read_bytes()).hexdigest(),flush=True)
                    display(Audio(filename=str(donor)))
                approved=[x for x in row['candidates'] if x['technical_pass']]
                if approved:
                    proof=folder/f"fade-{approved[0]['fade_ms']}"/'proof.mp3'
                    pair=[('original',folder/'untouched.mp3'),('edit',proof)]
                    if secrets.randbelow(2):pair.reverse()
                    (folder/'blind-key.json').write_text(json.dumps([s for s,_ in pair]))
                    for tag,(_,clip) in zip(('A','B'),pair):
                        print('Blind pilot pair',cid,tag,flush=True)
                        display(Audio(filename=str(clip)))
    return status
