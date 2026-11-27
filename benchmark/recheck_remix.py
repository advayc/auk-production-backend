"""Recheck retained remix fixtures in the same Colab runtime, without GPU inference."""
import json, wave
from pathlib import Path
from auk_reliability.core import Limits, setup_asr, validate_output
from auk_reliability.colab import setup_optional_speaker_qa
from auk_reliability.qa import SemanticQAGate
from auk_reliability.remix import remix_full_line
root=Path('/content/auk-regress')
limits=Limits()
rows=json.loads((root/'remix-results.json').read_text())
assert rows, 'No completed remix cases found'
asr,_=setup_asr(root/'shared-qa',limits,'en')
spk,_,_=setup_optional_speaker_qa(root/'shared-speaker-qa',enabled=True)
assert spk is not None, 'Speaker QA unavailable'
gate=SemanticQAGate(asr,spk)
requests={}
for d in (root/'requests').iterdir():
    if not (d/'request.json').is_file() or not (d/'result.json').is_file():
        continue
    req=json.loads((d/'request.json').read_text())
    result=json.loads((d/'result.json').read_text())
    if req['mode']=='transcript_editor' and req['parameters'].get('segment_scope')=='whole_clip':
        requests[Path(req['source_path']).name]=(req,result)
art=root/'remix-artifacts'
results=[]
for i,row in enumerate(rows,1):
    tag=f'{i:02d}'
    candidate={'case':row['case'],'old':row['old'],'new':row['new'],'dry_passed':row['dry_passed'],'original_remix_passed':row['remix_passed'],'fit_remix_passed':False}
    if not row['dry_passed']:
        results.append(candidate); continue
    try:
        req,r=requests[tag+'-source.wav']
        dry=Path(r['output_path']); plan=[a['plan'] for a in r['attempts'] if a['selected']][-1]
        src=art/f'{tag}-original-mix.wav'; bg=art/f'{tag}-background.wav'; dst=art/f'{tag}-fit.wav'
        with wave.open(str(bg),'rb') as w: seconds=w.getnframes()/w.getframerate()
        candidate['mix']=remix_full_line(dry,bg,dst,fit_speech=True)
        sig=validate_output(dst,seconds,limits)['signal']
        if sig['near_full_scale_fraction'] > .005 or sig['rms_dbfs'] < -55:
            raise ValueError('Remix failed clipping or audibility checks')
        qa=gate.check(src,dst,plan)
        candidate['fit_remix_passed']=qa['automatic_pass']
        candidate['checks']={k:{x:v for x,v in c.items() if x in ('passed','score','observed','expected')} for k,c in qa['checks'].items()}
        if qa['automatic_pass']:
            candidate['listen']=[str(src),str(dry),str(dst)]
    except Exception as exc:
        candidate['error']=f'{getattr(exc,"code",type(exc).__name__)}: {exc}'
    results.append(candidate)
    print('AUK_FIT_RESULT',json.dumps(candidate),flush=True)
print('AUK_FIT_SUMMARY',sum(r['fit_remix_passed'] for r in results),len(results),flush=True)
(root/'fit-results.json').write_text(json.dumps(results,indent=2))

import base64, io, json, subprocess, zipfile
from pathlib import Path
root=Path('/content/auk-regress'); output=root/'fit-results.json'
if output.is_file():
    rows=[r for r in json.loads(output.read_text()) if r.get('fit_remix_passed') and r.get('listen')]
else:
    output=root/'remix-results.json'
    rows=[r for r in json.loads(output.read_text()) if r.get('remix_passed') and r.get('listen')]
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
    z.write(output,'remix-results.json')
    for i,r in enumerate(rows[:1],1):
        for s,path in zip(('original-with-background','edited-speech-only','edited-with-background'),r['listen']):
            mp3=subprocess.check_output(['ffmpeg','-v','error','-i',path,'-c:a','libmp3lame','-b:a','64k','-f','mp3','pipe:1'])
            z.writestr(f'{i:02d}-auk-{s}.mp3',mp3)
text=base64.b64encode(buf.getvalue()).decode()
print('AUK_EXPORT_START',len(text))
for i in range(0,len(text),1000):
    print('AUKZIP',i//1000,text[i:i+1000])
print('AUK_EXPORT_DONE')
