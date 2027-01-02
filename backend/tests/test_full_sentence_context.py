"""Host opt-in route tests with synthetic PCM/ASR. No model quality claim."""
import copy,math,tempfile,unittest
from pathlib import Path
from auk_reliability.worker import ReliabilityWorker
from auk_reliability.transcriptflow import TranscriptSession
from auk_reliability.local_literal import LocalLiteralAdapter
from auk_reliability.complete_review import derive_nested_review
from auk_reliability.core import EditorError,sha256_file,atomic_json
from auk_reliability.qa import SemanticQAGate
from auk_reliability.transplant import _read_mono,_write_mono
from auk_reliability.export import export_mp3_final

OLD='why did he give that so odd a shape or so strange a covering';NEW=OLD.replace('shape or','shape and');CTX={'before':'a shape or so strange','after':'a shape and so strange'}
WORDS=[dict(word=w,start=round(.2+i*.22,3),end=round(.42+i*.22,3),probability=.99) for i,w in enumerate(OLD.split())]
class FakeContext(LocalLiteralAdapter):
    def __init__(self):self.fingerprint='c'*64;self.calls=0;self.mutate=False;self.rail=False
    def synthesize(self,*a,**kw):raise AssertionError('Ordinary literal is not the new route')
    def synthesize_full_sentence_context(self,ref,h,ref_text,literal,folder,**kw):
        self.calls+=1;assert sha256_file(ref)==h and ref_text==OLD and literal==NEW
        atomic_json(folder/'generation-started.json',{'model_calls':1,'simulation':True});out=folder/'generated-donor.wav'
        _write_mono(out,[32000]*96000 if self.rail else [int(5000*math.sin(i*.08)) for i in range(96000)])
        if self.mutate:_write_mono(folder.parent/'normalized-source.wav',[100]*96000)
        return out,{'model_calls':1,'output_sha256':sha256_file(out),'simulation':True}
class NoVendor:
    calls=0
    def run(self,*a):self.calls+=1;raise AssertionError('Never fallback')
    def stop(self):pass
class FullContext(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.adapter=FakeContext();self.vendor=NoVendor()
        self.dry,self.bed,self.mix=(self.root/(s+'.wav') for s in ('dry','bed','mix'));d=[int(4000*math.sin(i*.09)) for i in range(96000)];b=[100]*len(d)
        for p,z in ((self.dry,d),(self.bed,b),(self.mix,[x+y for x,y in zip(d,b)])):_write_mono(p,z)
        self.bad=None;self.short=False;self.mutate_output=False;self.bad_speaker=False;self.mutate_noop=None
        self.w=ReliabilityWorker(self.vendor,self.root/'runs',verified_delivery=True,experimental_saved_donor=True,experimental_complete_review=True,experimental_local_literal=True,experimental_local_readback=True,experimental_full_sentence_context=True,local_literal_adapter=self.adapter,semantic_gate=SemanticQAGate(self.asr,self.speaker))
        self.s=TranscriptSession(self.dry,self.asr,self.root/'session',flow_registry=self.w.flow_registry);self.s.transcribe()
    def tearDown(self):self.w.close();self.tmp.cleanup()
    def speaker(self,a,b):
        return .3 if self.bad_speaker and Path(a).name=='untouched-decoded.wav' else .95
    def asr(self,path):
        p=Path(path);n=p.name;w=copy.deepcopy(WORDS)
        is_local=('fixed-cut' in n or n.endswith('-local.wav') or n=='donor-fixed-five.wav')
        is_candidate=(n in ('generated-donor.wav','spliced.wav','remixed.wav','qualified-decoded.wav','dry-decoded.wav','donor-fixed-five.wav') or n.startswith('candidate-'))
        if is_candidate:w[9]['word']='and'
        if is_local:
            w=w[7:12];offset=w[0]['start']
            for z in w:z['start']=round(z['start']-offset,3);z['end']=round(z['end']-offset,3)
        if self.short and n=='generated-donor.wav':
            for i,z in enumerate(w):z['start']=round(.2+i*.15,3);z['end']=round(.35+i*.15,3)
        if self.short and n=='donor-fixed-five.wav':
            for i,z in enumerate(w):z['start']=round(i*.15,3);z['end']=round((i+1)*.15,3)
        if n==self.bad:w[-1]['word']='wrong'
        if self.mutate_output and n=='spliced.wav':
            _write_mono(p.parent/'remixed.wav',[100]*96000)
        if self.mutate_noop=='first' and n=='untouched-decoded.wav':
            _write_mono(p,[100]*96000)
        if self.mutate_noop=='later' and n=='dry.wav' and '.mix-proofs' in p.parts:
            no_op=max(self.w.root.rglob('untouched-decoded.wav'),key=lambda q:q.stat().st_mtime_ns)
            _write_mono(no_op,[200]*96000)
        return {'text':' '.join(z['word'] for z in w),'words':w}
    def params(self,*,consent=True,retime=True,ordinary=False):
        token=self.s.confirm_span(self.s.review_candidates(OLD)[0]);proof=self.w.register_verified_mix(self.dry,self.bed,self.mix)
        local=self.w.register_local_literal(proof) if ordinary else self.w.register_full_sentence_context(proof)
        p=self.s.span_params(OLD,NEW,confirmation_token=token,verified_mix_proof=proof,local_literal_proof=local,complete_review_context=CTX,retime_neighbors=retime,resynthesize_context=consent);p['rights_confirmed']=True;return p
    def edit(self,p):return self.w.edit_audio(self.dry,'transcript_editor','replace',p)
    def test_explicit_route_14_words_and_exact_artifact_replay_rejected(self):
        p=self.params();r=self.s.preview(self.w.edit_audio,'replace',p);self.assertTrue(r['automatic_qa_pass'],r)
        self.assertEqual(self.adapter.calls,1);self.assertEqual(self.vendor.calls,0)
        folder=Path(r['request_dir']) if 'request_dir' in r else next(x for x in self.w.root.iterdir() if (x/'result.json').is_file())
        ad=folder/'attempt-01';lo,hi=p['delivery_review']['complete_review']['nested_samples'];a=_read_mono(self.dry);d=_read_mono(ad/'spliced.wav');m=_read_mono(ad/'remixed.wav')
        self.assertEqual(a[:lo],d[:lo]);self.assertEqual(a[hi:],d[hi:]);self.assertEqual([x-y for x,y in zip(m,d)],list(_read_mono(self.bed)))
        import json
        record=json.loads((folder/'result.json').read_text());self.assertEqual(record['attempts'][0]['mechanism'],'experimental_full_sentence_context');self.assertTrue(record['verified_delivery']['context_resynthesis']);self.assertEqual(record['verified_delivery']['sample_range'],[lo,hi]);self.assertTrue(record['attempts'][0]['saved_donor']['resynthesized_neighbor_words'])
        dest=self.root/'saved.mp3';self.s.finalize(r['preview_id'],dest);self.assertEqual(sha256_file(dest),export_mp3_final(folder)['mp3_sha256'])
        with self.assertRaises(EditorError):self.edit(p)
        self.assertEqual(self.adapter.calls,1)
    def test_consent_tamper_disabled_and_old_ceiling(self):
        for kwargs in ({'consent':False},{'retime':False},{'ordinary':True}):
            with self.assertRaises(EditorError):self.params(**kwargs)
        p=self.params()
        with self.assertRaises(EditorError):derive_nested_review(p,CTX) # old 12-word limit unchanged
        for change in (lambda q:q['delivery_review'].update(resynthesize_context=False),lambda q:q['delivery_review']['complete_review']['nested_samples'].__setitem__(0,0),lambda q:q['delivery_review']['local_literal'].update(reference_mode='complete_original_dry')):
            q=copy.deepcopy(p);change(q)
            with self.assertRaises(EditorError):self.edit(q)
        self.w.experimental_full_sentence_context_enabled=False
        with self.assertRaises(EditorError):self.edit(p)
        with self.assertRaises(EditorError):self.w.register_full_sentence_context('not-used')
        self.assertEqual(self.adapter.calls,0);self.assertEqual(self.vendor.calls,0)
    def test_source_local_and_mixed_noop_fail_before_generation(self):
        for name in ('source-dry-fixed-cut.wav','source-mixed-fixed-cut.wav','source-mixed-noop-fixed-cut.wav','source-dry-noop-fixed-cut.wav','original_mix.wav'):
            self.bad=name;r=self.edit(self.params());self.assertFalse(r.automatic_qa_pass,name);self.assertIsNone(r.output_path)
        self.assertEqual(self.adapter.calls,0);self.assertEqual(self.vendor.calls,0)
    def test_wrong_full_or_cropped_donor_and_same_duration_gate(self):
        for name in ('generated-donor.wav','donor-fixed-five.wav'):
            self.bad=name;r=self.edit(self.params());self.assertFalse(r.automatic_qa_pass,name);self.assertIsNone(r.output_path)
        self.bad=None;self.short=True;r=self.edit(self.params());self.assertFalse(r.automatic_qa_pass);self.assertIsNone(r.output_path);self.assertEqual(self.adapter.calls,3);self.assertEqual(self.vendor.calls,0)
    def test_output_full_local_codec_fail_and_no_mp3_selected(self):
        for name in ('qualified-decoded.wav','candidate-decoded-local.wav','remixed.wav','dry-decoded.wav','candidate-dry-decoded-local.wav'):
            self.bad=name;r=self.edit(self.params());self.assertFalse(r.automatic_qa_pass,name);self.assertIsNone(r.output_path);self.assertFalse(list(Path(r.request_dir).rglob('qualified.mp3')))
        self.bad=None;self.bad_speaker=True;r=self.edit(self.params());self.assertFalse(r.automatic_qa_pass);self.assertIsNone(r.output_path);self.assertFalse(list(Path(r.request_dir).rglob('qualified.mp3')))
        self.assertEqual(self.adapter.calls,6);self.assertEqual(self.vendor.calls,0)
    def test_source_and_output_mutation_fail_closed(self):
        self.adapter.mutate=True;r=self.edit(self.params());self.assertFalse(r.automatic_qa_pass);self.assertIsNone(r.output_path)
        self.adapter.mutate=False;self.mutate_output=True;r=self.edit(self.params());self.assertFalse(r.automatic_qa_pass);self.assertIsNone(r.output_path);self.assertFalse(list(Path(r.request_dir).rglob('qualified.mp3')))
        self.assertEqual(self.adapter.calls,2);self.assertEqual(self.vendor.calls,0)
    def test_first_and_cross_callback_noop_mutation_before_generation(self):
        for which in ('first','later'):
            self.mutate_noop=which;r=self.edit(self.params());self.assertFalse(r.automatic_qa_pass,which);self.assertIsNone(r.output_path);self.assertIn('changed',r.attempts[0]['error_detail'])
            self.assertFalse(list(Path(r.request_dir).rglob('qualified.mp3')))
        self.assertEqual(self.adapter.calls,0);self.assertEqual(self.vendor.calls,0)
    def test_raw_mix_exact_clipping_rail_is_rejected(self):
        d=_read_mono(self.dry);b=[767]*len(d);_write_mono(self.bed,b);_write_mono(self.mix,[x+y for x,y in zip(d,b)])
        self.adapter.rail=True;r=self.edit(self.params());self.assertFalse(r.automatic_qa_pass);self.assertIsNone(r.output_path)
        self.assertEqual(r.reason,'delivery_pcm_failed',r.attempts);self.assertIn('clipping rail',r.attempts[0]['error_detail']);self.assertFalse(list(Path(r.request_dir).rglob('qualified.mp3')))
        self.assertEqual(self.adapter.calls,1);self.assertEqual(self.vendor.calls,0)
    def test_flag_dependency(self):
        with self.assertRaises(ValueError):ReliabilityWorker(self.vendor,self.root/'bad',experimental_full_sentence_context=True)

if __name__=='__main__':unittest.main()
