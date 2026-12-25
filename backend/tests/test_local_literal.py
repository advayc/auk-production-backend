"""Host-only synthetic adapter contract; no actual model calls or human review."""
import copy,math,tempfile,unittest
from pathlib import Path
from auk_reliability.worker import ReliabilityWorker
from auk_reliability.transcriptflow import TranscriptSession
from auk_reliability.local_literal import LocalLiteralAdapter
from auk_reliability.core import EditorError,sha256_file,atomic_json
from auk_reliability.qa import SemanticQAGate
from auk_reliability.transplant import _write_mono

OLD='we saw a blue bird today outside';NEW='we saw a red bird today outside';CTX={'before':'saw a blue bird today','after':'saw a red bird today'}
WORDS=[dict(word=w,start=round(.25+i*.3,3),end=round(.55+i*.3,3),probability=.99) for i,w in enumerate(OLD.split())]
class FakeLocal(LocalLiteralAdapter):
    def __init__(self):self.fingerprint='a'*64;self.calls=0
    def synthesize(self,ref,h,ref_text,literal,folder,**kwargs):
        self.calls+=1;assert sha256_file(ref)==h;assert ref_text==OLD and literal==CTX['after'];atomic_json(folder/'generation-started.json',{'model_calls':1,'simulation':True});out=folder/'generated-donor.wav';_write_mono(out,[int(4000*math.sin(i*.08)) for i in range(72000)]);return out,{'model_calls':1,'output_sha256':sha256_file(out),'simulation':True}
class NoVendor:
    calls=0
    def run(self,*args):self.calls+=1;raise AssertionError('No vendor fallback')
    def stop(self):pass
class LocalLiteral(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.adapter=FakeLocal();self.vendor=NoVendor();self.dry,self.bed,self.mix=(self.root/(s+'.wav') for s in ('dry','bed','mix'));d=[int(4000*math.sin(i*.09)) for i in range(72000)];b=[100]*len(d)
        for p,z in ((self.dry,d),(self.bed,b),(self.mix,[x+y for x,y in zip(d,b)])):_write_mono(p,z)
        self.bad_crop=self.bad_noop=self.bad_donor=self.bad_full=self.bad_final=False;self.w=ReliabilityWorker(self.vendor,self.root/'runs',verified_delivery=True,experimental_saved_donor=True,experimental_complete_review=True,experimental_local_literal=True,local_literal_adapter=self.adapter,semantic_gate=SemanticQAGate(self.asr,lambda *_:.95));self.s=TranscriptSession(self.dry,self.asr,self.root/'session',flow_registry=self.w.flow_registry);self.s.transcribe()
    def tearDown(self):self.w.close();self.tmp.cleanup()
    def asr(self,path):
        n=Path(path).name;w=copy.deepcopy(WORDS)
        if n=='generated-donor.wav':
            w=w[1:6];w[2]['word']='green' if self.bad_donor else 'red';w[2]['end']+=.05
            for z in w[3:]:z['start']+=.05;z['end']+=.05
        if n in ('spliced.wav','qualified-decoded.wav'):w[3]['word']='green' if self.bad_final and n=='qualified-decoded.wav' else 'red'
        if (n=='input.wav' and self.bad_crop) or (n=='untouched-decoded.wav' and self.bad_noop) or (n=='normalized-source.wav' and self.bad_full):w=w[1:]
        return {'text':' '.join(z['word'] for z in w),'words':w}
    def params(self,retime=True):
        token=self.s.confirm_span(self.s.review_candidates(OLD)[0]);proof=self.w.register_verified_mix(self.dry,self.bed,self.mix);local=self.w.register_local_literal(proof);p=self.s.span_params(OLD,NEW,confirmation_token=token,verified_mix_proof=proof,local_literal_proof=local,complete_review_context=CTX,retime_neighbors=retime);p['rights_confirmed']=True;return p
    def test_one_call_exact_output_and_replay(self):
        p=self.params();r=self.s.preview(self.w.edit_audio,'replace',p);self.assertTrue(r['automatic_qa_pass'],r);self.assertEqual(self.adapter.calls,1);self.assertEqual(self.vendor.calls,0)
        with self.assertRaises(EditorError):self.w.edit_audio(self.dry,'transcript_editor','replace',p)
        self.assertEqual(self.adapter.calls,1)
    def test_donor_mismatch_abstains_single_call(self):
        self.bad_donor=True;r=self.s.preview(self.w.edit_audio,'replace',self.params());self.assertFalse(r['automatic_qa_pass']);self.assertIsNone(r['output_path']);self.assertEqual(self.adapter.calls,1);self.assertEqual(self.vendor.calls,0)
    def test_final_decoded_mismatch_never_serves_and_no_retry(self):
        self.bad_final=True;r=self.s.preview(self.w.edit_audio,'replace',self.params());self.assertFalse(r['automatic_qa_pass']);self.assertIsNone(r['output_path']);self.assertEqual(self.adapter.calls,1);self.assertEqual(self.vendor.calls,0);self.assertEqual(list(self.w.root.rglob('qualified.mp3')),[])
    def test_noop_and_full_preflight_before_inference(self):
        for attr in ('bad_noop','bad_full'):
            setattr(self,attr,True);r=self.s.preview(self.w.edit_audio,'replace',self.params());self.assertFalse(r['automatic_qa_pass']);setattr(self,attr,False)
        self.assertEqual(self.adapter.calls,0);self.assertEqual(self.vendor.calls,0)
    def test_invalid_crop_rights_and_tamper_before_inference(self):
        p=self.params();q=copy.deepcopy(p);q['delivery_review']['local_literal']['adapter_sha256']='b'*64
        with self.assertRaisesRegex(EditorError,'MAC mismatch'):self.w.edit_audio(self.dry,'transcript_editor','replace',q)
        q=copy.deepcopy(p);q['rights_confirmed']=False
        with self.assertRaises(EditorError):self.w.edit_audio(self.dry,'transcript_editor','replace',q)
        self.bad_crop=True
        with self.assertRaises(EditorError):self.w.edit_audio(self.dry,'transcript_editor','replace',self.params())
        self.assertEqual(self.adapter.calls,0);self.assertEqual(self.vendor.calls,0)
    def test_explicit_optin_and_retime_required(self):
        with self.assertRaises(EditorError):self.params(retime=False)
        p=self.params();self.w.experimental_local_literal_enabled=False
        with self.assertRaises(EditorError):self.w.edit_audio(self.dry,'transcript_editor','replace',p)
        self.assertEqual(self.adapter.calls,0)
    def test_no_registered_route_substitution(self):
        p=self.params();proof=p['delivery_review']['proof_id']
        with self.assertRaises(EditorError):self.w.register_saved_donor(proof,self.dry)
        with self.assertRaises(EditorError):self.w.register_local_literal(proof)
        self.assertEqual(self.adapter.calls,0)

if __name__=='__main__':unittest.main()
