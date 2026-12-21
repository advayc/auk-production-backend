"""Explicit manually launched private Colab pilot; no production changes or listening score."""
from pathlib import Path
import hashlib, json, os, secrets, shutil, signal, socket, subprocess, sys, tempfile, threading, time, traceback, urllib.request
from google.colab import runtime
from IPython.display import Audio, display

RESEARCH_COMMIT='f228055c7e3709f0bc1caf7211a9eca3cb84e670'
BENCH_PIN='273d9e8ff97f27626f51adf26d347b356a956779'
RAW=f'https://raw.githubusercontent.com/advayc/auk-production-backend/{BENCH_PIN}'
UPLOAD_SHA='7a74cb264a78fe46b97c31dca13277c51f4471b80b0a8e84a45642a4b8e047f3'
CASE_PLAN={'historical11':['H03','H04','H02','H05','H09'],'natural11':['N05']}
REFERENCE_REGISTRY={'H03': {'route': 'exact_disjoint_same_recording', 'start': 14160, 'end': 83760, 'transcript': 'the greeks used to imagine that it was a sign from the gods', 'wav_sha256': 'f13f4485bbc1147ca3d6eebae7d54019d8e613c36c18a35c0095aa139dd0aeb3'}, 'H04': {'route': 'exact_disjoint_same_recording', 'start': 9600, 'end': 84480, 'transcript': 'the greeks used to imagine that it was a sign from the gods', 'wav_sha256': '115c920237aef6fd927f3028cb7cb5dfc63ac32dbd8a8d1e60e6eb4bfdfbe471'}, 'N05': {'route': 'exact_disjoint_same_recording', 'start': 52800, 'end': 125280, 'transcript': 'his reach his friends say he is looking for the pot of gold at the', 'wav_sha256': 'adeb34376cc89f2ec5984b5553ad36a10196b6dd9f9b025c33fefbeed75babce'}, 'H02': {'route': 'official_auxiliary', 'edition': 'VCTK-0.92', 'doi': '10.7488/ds/2645', 'member': 'wav48_silence_trimmed/p300/p300_029_mic1.flac', 'text_member': 'txt/p300/p300_029.txt', 'raw_sha256': '4305b2923e70f5672cf9241c37e789fa0b5123e9534785def7c9340fae46b1e1', 'text_sha256': 'bdfd36e16e85e8264803cfa006dff531131f845915232d8adabf2a8a20e7d24c', 'pcm_sha256': '446e92c961defeb5e88c74db9792da1e937d131f36efa0fed9936d02a7107327', 'transcript': 'Of course, this is nice to hear.'}, 'H05': {'route': 'official_auxiliary', 'edition': 'VCTK-0.92', 'doi': '10.7488/ds/2645', 'member': 'wav48_silence_trimmed/p317/p317_026_mic1.flac', 'text_member': 'txt/p317/p317_026.txt', 'raw_sha256': 'e7838771c16d7e011876615b3a09ee0b65e0e9b18a3d4ac3c8138c2d1783fba4', 'text_sha256': 'bcd7030c367fb2e0fd04f5a251aa98a5800062d609d520a1f2e13cd697435836', 'pcm_sha256': '8d0e5c8e66794124d844f202ae100656005d7c40eb214a790474c1454a1c3bc0', 'transcript': 'There was a fine line to tread.'}, 'H09': {'route': 'official_auxiliary', 'edition': 'VCTK-0.92', 'doi': '10.7488/ds/2645', 'member': 'wav48_silence_trimmed/p376/p376_031_mic2.flac', 'text_member': 'txt/p376/p376_031.txt', 'raw_sha256': '02035b19cff773ad1b9d0d345cca36255c7f8bac429d1c4dc8e050e2dc424109', 'text_sha256': '3c9489da835736deba88c6039804a4c183f96d4badf979a7ab10d9ba7aeca37c', 'pcm_sha256': '37265041ac79800fd6a5e518eb6ddf256129e59a4cddcb76d417033627fd9d94', 'transcript': 'They have done nothing of the sort.'}}
REFERENCE_REGISTRY['H11']={'route':'exact_short_outside_splice','start':14160,'end':52560,
                           'transcript':'he scored one goal and',
                           'wav_sha256':'ac7425330f08a15abe9ff0f5bc892dc8ac6e66cbeb1f5cd4829e3ba3bd4716ed'}
REFERENCE_REGISTRY['H07']={'route':'exact_disjoint_same_recording','start':13440,'end':83520,
                           'transcript':'when the sunlight strikes rain drops in the air',
                           'wav_sha256':'d382c116d42440eb3bf700812a932942942b774670958dab6921c190d5651c88'}
REFERENCE_REGISTRY['H06']={'route':'official_auxiliary','edition':'VCTK-0.92','doi':'10.7488/ds/2645',
    'member':'wav48_silence_trimmed/p351/p351_033_mic1.flac','text_member':'txt/p351/p351_033.txt',
    'raw_sha256':'f96c8f6cc43442572d2bb67e2e3af94d8cb58eb2e8d89ffbd7d2a8b25b11ceee',
    'text_sha256':'ed35c772e266e33f898c4292187df872abeb69e887bda297d20f8bf1b7b540fb',
    'pcm_sha256':'622475fa14ab2026e11b7deadb0bb0a2d434cbf40c67978eaec7ce22048d6801',
    'transcript':'As a schoolteacher he was an excellent coach.','allow_h06_schoolteacher_split':True}


def run_explicitly(*, approved_local_pilot=False, indexed_followup=False, orthographic_followup=False, reference_pin=None, private_reference_bundle=None):
    if approved_local_pilot is not True:
        raise RuntimeError('Explicit opt-in required; never run this on production input.')
    uploaded=private_reference_bundle is not None
    if sum(map(bool,(indexed_followup,orthographic_followup,uploaded)))>1:
        raise ValueError('Choose at most one cohort.')
    indexed=indexed_followup or orthographic_followup or uploaded
    if uploaded:
        p=Path(private_reference_bundle)
        if not p.is_file() or not 0<p.stat().st_size<=2_000_000:
            raise ValueError('Reference bundle is missing or too large')
        plan={'historical11':['H02','H05','H09','H11','H06'],'historical11_h07_orthographic_review':['H07']}
    elif orthographic_followup:
        plan={'historical11':['H06'],'historical11_h07_orthographic_review':['H07']}
    else:
        plan=({'historical11':['H02','H05','H09','H11']} if indexed_followup else CASE_PLAN)
    max_calls=sum(map(len,plan.values()))
    research=reference_pin or RESEARCH_COMMIT
    if indexed and reference_pin is None:
        raise RuntimeError('An immutable indexed-reference commit is required.')
    if uploaded and hashlib.sha256(p.read_bytes()).hexdigest()!=UPLOAD_SHA:
        raise ValueError('Private reference bundle does not match its pinned checksum')
    print('Preregistered, independently reported pilot:', plan, 'max calls:',max_calls,flush=True)
    base=Path(tempfile.mkdtemp(prefix='auk-wsola-pilot-',dir='/content'))
    evidence=base/'evidence';evidence.mkdir()
    ctx={'__name__':'__main__'}
    status={'model_calls':0,'maximum_model_calls':max_calls,'cases':plan,
            'human_listening':'unscored','release_eligible':False,
            'orthographic_followup':orthographic_followup or uploaded,'private_bundle_staging':uploaded}
    proc=worker=None
    watchdog=threading.Timer(1800,runtime.unassign);watchdog.daemon=True;watchdog.start()
    def fetch(url):
        with urllib.request.urlopen(url,timeout=35) as r:
            data=r.read(1024*1024+1)
        if len(data)>1024*1024:raise ValueError('Unexpected source size')
        return data
    def summary(report):
        return {'suite':report['suite'],'model_calls':report['model_calls'],'cases':[{
            'case':r['case'],'technical_pass':r['technical_pass'],'source_asr':r.get('source_asr'),'reference_proof':r.get('reference_proof'),
            'original_mp3_asr':r.get('no_op_asr'),'donor_asr':r.get('donor_asr'),
            'score_scope':r.get('score_scope'),'auxiliary_raw_asr':r.get('auxiliary_raw_asr'),'raw_h07_asr':r.get('raw_h07_asr'),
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
            (research, ['auk_wsola_reviewed.py','auk_anchored_wsola.py','reference_fetch.py'] +
             (['auk_donor_tokens.py','auk_orthography_review.py','fixtures/auk_auxiliary_zip_members.json'] if indexed else [])),
        ):
            subprocess.run(['git','-C',str(repo),'fetch','--quiet',remote,pin],check=True,timeout=90)
            for rel in paths:
                dst=base/rel;dst.parent.mkdir(exist_ok=True)
                dst.write_bytes(subprocess.check_output(['git','-C',str(repo),'show',
                    f'{pin}:benchmark/natural11/{rel}'],timeout=30))
        sys.path.insert(0,str(base))
        import natural11 as n
        import historical11 as h
        from auk_wsola_reviewed import run,local_native
        from reference_fetch import stage
        if uploaded:
            from reference_fetch import stage_bundle
        from auk_reliability.core import PROFILE_FILES, SHARED_FILES
        natural=base/'natural';historical=base/'historical'
        status['fixture_builds']={'natural11':n.build(repo,natural),'historical11':h.build(repo,historical)}
        assert (natural/'natural11.json').read_bytes()==(base/'fixtures/natural11.json').read_bytes()
        for name,location in [('natural11',natural),('historical11',historical)]:
            shutil.copy2(location/'natural11.json',evidence/f'{name}-verified-fixtures.json')
        registrations={k:v for k,v in REFERENCE_REGISTRY.items() if v['route']=='exact_disjoint_same_recording'}
        if uploaded:
            selected={k:REFERENCE_REGISTRY[k] for v in plan.values() for k in v}
            registrations=stage_bundle(selected,base/'official-auxiliary',p,UPLOAD_SHA)
            print('Private upload verified: all four corpus references matched pinned audio and text.',flush=True)
        elif indexed:
            index=json.loads((base/'fixtures/auk_auxiliary_zip_members.json').read_bytes())
            selected={k:REFERENCE_REGISTRY[k] for v in plan.values() for k in v}
            required={row[k] for row in selected.values() if row['route']=='official_auxiliary'
                      for k in ('member','text_member')}
            registrations=stage(selected,base/'official-auxiliary',
                                pinned_members={k:index[k] for k in required})
            print('Indexed licensed auxiliary references staged before model launch.',flush=True)
        else:
            try:
                registrations=stage(REFERENCE_REGISTRY,base/'official-auxiliary')
            except Exception as exc:
                status['auxiliary_stage_error']=repr(exc)
                print('Official auxiliary unavailable; self-contained cases remain eligible',flush=True)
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
            if spec['case_id'] in attempted or len(attempted)>=max_calls:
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
            for name in plan:
                location=natural if name=='natural11' else historical
                sha=hashlib.sha256((location/'natural11.json').read_bytes()).hexdigest()
                opts={'review_h07_orthography':True} if name=='historical11_h07_orthographic_review' else {}
                result=run(location,evidence/name,plan[name],sha,worker.gate,generate=generate,
                           max_calls=len(plan[name]),reviewed_refs=registrations,**opts)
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
        for name,case_ids in plan.items():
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
