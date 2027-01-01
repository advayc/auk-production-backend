"""Real PCM and FFmpeg, controlled ASR/CTC/speaker/vendor. No musical material."""
from pathlib import Path
import base64, tempfile, unittest
from auk_reliability.qa import SemanticQAGate
from auk_reliability.worker import ReliabilityWorker
from auk_reliability.transplant import _write_mono,_read_mono
from auk_reliability.core import EditorError

SOURCE="cats run and birds fly"
EDIT="cats run or birds fly"
TIMES=[(.10,.25),(.35,.5),(.60,.70),(.80,.95),(1.10,1.25)]
LONG=[(.10,.25),(.35,.5),(.60,1.04),(1.10,1.25),(1.40,1.55)]
CTC_DONOR=[(.10,.25),(.35,.5),(.80,.89),(1.10,1.25),(1.40,1.55)]
def obs(text,times,fit=.99):
 return {'text':text,'words':[{'word':w,'start':a,'end':b,'probability':.99,'alignment_score':fit} for w,(a,b) in zip(text.split(),times)]}

class AcousticTimingWorker(unittest.TestCase):
 def run_case(self,*,enabled=False,ordinary_pass=False,wrong_donor=False,weak=False,wrong_decoded=False,decoded_speaker_fail=False,spoof=False,background=True):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);source,donor,bed=[p/f'{n}.wav' for n in ('source','donor','bed')]
   _write_mono(source,[2500,-2500]*24000);_write_mono(donor,[4000,-4000]*24000);_write_mono(bed,[100,120,140]*16000)
   call={'vendor':0,'align':0,'decoded':0}
   class Adapter:
    def run(self,*args):
     call['vendor']+=1
     return {'audio':base64.b64encode(donor.read_bytes()).decode()},{}
    def stop(self):pass
   def asr(x):
    n=Path(x).name
    if n=='input.wav':return obs('run and birds',[(.02,.18),(.20,.32),(.34,.46)])
    if n=='normalized-source.wav':return obs(SOURCE,TIMES)
    if n=='output.wav':return obs(SOURCE if wrong_donor else EDIT,TIMES if ordinary_pass else LONG)
    if n=='acoustic-preview-decoded.wav':
     call['decoded']+=1
     return obs(SOURCE if wrong_decoded else EDIT,TIMES)
    if n=='spliced.wav':return obs(EDIT,TIMES)
    raise AssertionError(n)
   def align(x,text):
    call['align']+=1
    return obs(text,TIMES if Path(x).name=='normalized-source.wav' else CTC_DONOR,.1 if weak else .99)
   def speaker(x,y):return .4 if decoded_speaker_fail and Path(y).name=='acoustic-preview-decoded.wav' else .95
   kw={'experimental_acoustic_timing':True,'acoustic_aligner':align} if enabled else {}
   w=ReliabilityWorker(Adapter(),p/'runs',semantic_gate=SemanticQAGate(asr,speaker),max_attempts=1,**kw)
   params=dict(rights_confirmed=True,alignment_verified=True,source_text=SOURCE,segment_text='run and birds',edited_segment_text='run or birds',original_text='and',replacement_text='or',segment_start_seconds=.3,segment_end_seconds=1.)
   if background:params['background_bed_path']=str(bed)
   if spoof:params['experimental_acoustic_timing']=True
   try:r=w.edit_audio(source,'transcript_editor','replace',params)
   finally:w.close()
   if r.output_path and background:
    out=Path(r.output_path);dry=_read_mono(out.with_name('spliced.wav'));b=_read_mono(bed);mixed=_read_mono(out)
    self.assertEqual([x+y for x,y in zip(dry,b)],list(mixed))
   if not r.output_path:
    self.assertFalse(list((p/'runs').glob('*/attempt-*/acoustic-preview.mp3')))
   return r,call
 def test_default_off_and_no_caller_opt_in(self):
  r,c=self.run_case(spoof=True);self.assertEqual(r.reason,'transplant_duration_mismatch');self.assertFalse(r.output_path);self.assertEqual(c['align'],0)
 def test_duration_only_fallback_with_verified_preview(self):
  r,c=self.run_case(enabled=True);self.assertTrue(r.automatic_qa_pass,r.attempts);self.assertEqual(c,{'vendor':1,'align':2,'decoded':1});self.assertTrue(r.attempts[0]['acoustic_preview']['research_only']);self.assertIsNone(r.semantic_success)
 def test_pass_unchanged(self):
  r,c=self.run_case(enabled=True,ordinary_pass=True);self.assertTrue(r.automatic_qa_pass);self.assertEqual(c['align'],0);self.assertNotIn('acoustic_preview',r.attempts[0])
 def test_wrong_donor_abstains(self):
  r,c=self.run_case(enabled=True,wrong_donor=True);self.assertFalse(r.output_path);self.assertEqual(c['align'],0)
 def test_weak_fit_abstains(self):
  r,c=self.run_case(enabled=True,weak=True);self.assertFalse(r.output_path);self.assertEqual(r.reason,'transplant_duration_mismatch')
 def test_wrong_readback_abstains(self):
  r,c=self.run_case(enabled=True,wrong_decoded=True);self.assertFalse(r.output_path);self.assertEqual(c['decoded'],1);self.assertFalse(r.automatic_qa_pass)
 def test_bad_readback_speaker_abstains(self):
  r,c=self.run_case(enabled=True,decoded_speaker_fail=True);self.assertFalse(r.output_path);self.assertEqual(c['decoded'],1);self.assertFalse(r.automatic_qa_pass)
 def test_existing_preview_is_not_removed(self):
  from auk_reliability.acoustic_timing_recovery import qualify_acoustic_preview
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);source=p/'source.wav';_write_mono(source,[1000,-1000]*12000)
   target=p/'acoustic-preview.mp3';target.write_bytes(b'preserve')
   with self.assertRaises(EditorError):qualify_acoustic_preview(p,source,source,None,EDIT,30)
   self.assertEqual(target.read_bytes(),b'preserve')
 def test_constructor_gates(self):
  with tempfile.TemporaryDirectory() as t:
   for kwargs in ({'experimental_acoustic_timing':True}, {'acoustic_aligner':lambda *_:None}, {'experimental_acoustic_timing':True,'acoustic_aligner':lambda *_:None,'verified_delivery':True}, {'experimental_acoustic_timing':True,'acoustic_aligner':lambda *_:None,'semantic_gate':SemanticQAGate(lambda *_:{},None)}):
    with self.assertRaises(ValueError):ReliabilityWorker(None,Path(t)/'runs',**kwargs)
if __name__=='__main__':unittest.main()
