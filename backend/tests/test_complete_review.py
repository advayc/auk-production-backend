"""Complete-review candidate contract tests: synthetic PCM/ASR, not listening."""
from pathlib import Path
import copy, math, tempfile, unittest
from auk_reliability.complete_review import derive_nested_review, nested_parameters
from auk_reliability.worker import ReliabilityWorker
from auk_reliability.transcriptflow import TranscriptSession
from auk_reliability.core import EditorError, sha256_file
from auk_reliability.qa import SemanticQAGate
from auk_reliability.transplant import _read_mono, _write_mono
from auk_reliability.export import export_mp3_final

WORDS=[dict(word=w,start=.25+i*.25,end=.5+i*.25,probability=.99) for i,w in enumerate('we saw a blue bird today outside'.split())]
OLD='we saw a blue bird today outside';NEW='we saw a red bird today outside'
CONTEXT={'before':'saw a blue bird today','after':'saw a red bird today'}
class NoVendor:
    calls=0
    def run(self,*args): self.calls+=1;raise AssertionError('Must not call vendor.')
    def stop(self):pass

class CompleteReviewTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.vendor=NoVendor();self.dry,self.bed,self.mix,self.donor=(self.root/(s+'.wav') for s in ('dry','bed','mix','donor'))
        a=[int(4000*math.sin(i*.09)) for i in range(72000)];b=[100]*len(a)
        for p,z in ((self.dry,a),(self.bed,b),(self.mix,[x+y for x,y in zip(a,b)]),(self.donor,[int(4300*math.sin(i*.08)) for i in range(len(a))])):_write_mono(p,z)
        self.bad_crop=False;self.worker=ReliabilityWorker(self.vendor,self.root/'runs',verified_delivery=True,experimental_saved_donor=True,experimental_complete_review=True,semantic_gate=SemanticQAGate(self.asr,lambda *_:.95))
        self.session=TranscriptSession(self.dry,self.asr,self.root/'session',flow_registry=self.worker.flow_registry);self.session.transcribe()
    def tearDown(self):self.worker.close();self.tmp.cleanup()
    def asr(self,p):
        name=Path(p).name;w=copy.deepcopy(WORDS)
        if name=='input.wav' and self.bad_crop:w=w[1:]
        if name in ('saved-donor.wav','spliced.wav','qualified-decoded.wav'):
            w[3]['word']='red'
            if name=='saved-donor.wav':
                w[3]['end']+=.05
                for z in w[4:]:z['start']+=.05;z['end']+=.05
        return {'text':' '.join(z['word'] for z in w),'words':w}
    def params(self,nested=CONTEXT,retime=True):
        c=self.session.review_candidates(OLD)[0];t=self.session.confirm_span(c);proof=self.worker.register_verified_mix(self.dry,self.bed,self.mix);donor=self.worker.register_saved_donor(proof,self.donor)
        p=self.session.span_params(OLD,NEW,confirmation_token=t,verified_mix_proof=proof,saved_donor_proof=donor,retime_neighbors=retime,complete_review_context=nested);p['rights_confirmed']=True;return p
    def test_nested_authorizes_only_inner_and_exact_deliverable(self):
        p=self.params();r=self.session.preview(self.worker.edit_audio,'replace',p);self.assertTrue(r['automatic_qa_pass'],r);self.assertEqual(self.vendor.calls,0)
        folder=next(x for x in self.worker.root.iterdir() if x.is_dir() and (x/'result.json').is_file());import json;proof=json.loads((folder/'result.json').read_text())['attempts'][0];self.assertEqual(proof['complete_review']['reviewed_samples'],[6000,48000]);self.assertEqual(proof['complete_review']['nested_samples'],[12000,42000]);self.assertEqual(proof['saved_donor']['authorized_samples'],[12000,42000]);
        d=_read_mono(folder/'attempt-01/spliced.wav');o=_read_mono(self.dry);m=_read_mono(folder/'attempt-01/remixed.wav');self.assertEqual(d[:12000],o[:12000]);self.assertEqual(d[42000:],o[42000:]);self.assertEqual([x-y for x,y in zip(m,d)],list(_read_mono(self.bed)))
        dest=self.root/'save.mp3';self.session.finalize(r['preview_id'],dest);self.assertEqual(sha256_file(dest),export_mp3_final(folder)['mp3_sha256'])
        with self.assertRaises(EditorError):self.worker.edit_audio(self.dry,'transcript_editor','replace',p)
    def test_disabled_and_tampered_descriptor_rejected_before_donor(self):
        p=self.params();q=copy.deepcopy(p);q['delivery_review']['complete_review']['nested_samples'][0]-=1
        with self.assertRaisesRegex(EditorError,'MAC mismatch'):self.worker.edit_audio(self.dry,'transcript_editor','replace',q)
        self.worker.experimental_complete_review_enabled=False
        with self.assertRaises(EditorError):self.worker.edit_audio(self.dry,'transcript_editor','replace',p)
        self.assertEqual(self.vendor.calls,0)
    def test_reviewed_crop_mismatch_fails(self):
        p=self.params();self.bad_crop=True
        with self.assertRaisesRegex(EditorError,'does not exactly match'): self.worker.edit_audio(self.dry,'transcript_editor','replace',p)
        self.assertEqual(self.vendor.calls,0)
    def test_no_implicit_retime(self):
        r=self.session.preview(self.worker.edit_audio,'replace',self.params(retime=False));self.assertFalse(r['automatic_qa_pass']);self.assertIsNone(r['output_path']);self.assertEqual(self.vendor.calls,0)
    def test_derive_refuses_ambiguity_extent_malformed_and_corrections(self):
        p=self.params();proof=p['delivery_review']['complete_review'];self.assertEqual(derive_nested_review(p,CONTEXT),proof);q=nested_parameters(p,proof);self.assertEqual(q['segment_text'],CONTEXT['before']);self.assertEqual(q['reviewed_span_words']['source_token_start'],1)
        for change in (lambda q:q.update(alignment_source='user_corrected'),lambda q:q.update(segment_text='saw a blue bird today'),lambda q:q.update(edited_segment_text='he saw a red bird today outside'),lambda q:q['reviewed_span_words']['words'][1].update(start='0.0'),lambda q:q['reviewed_span_words']['words'][1].update(end='nan'),lambda q:q['changed_span_words'][0].update(start='1.1')):
            q=copy.deepcopy(p);change(q)
            with self.assertRaises(EditorError):derive_nested_review(q,CONTEXT)
        with self.assertRaises(EditorError):derive_nested_review(p,{'before':'we saw a blue bird','after':'we saw a red bird'})
        with self.assertRaises(EditorError):nested_parameters(p,{**proof,'nested_samples':[0,42000]})
        q=copy.deepcopy(p);q.update(source_text='saw a blue bird today saw a blue bird today',segment_text='saw a blue bird today saw a blue bird today',edited_segment_text='saw a red bird today saw a blue bird today')
        with self.assertRaisesRegex(EditorError,'unique'):derive_nested_review(q,CONTEXT)
        q=copy.deepcopy(p);q['reviewed_span_words']['words'][-1]['end']='5.1'
        with self.assertRaises(EditorError):derive_nested_review(q,CONTEXT)
        q=copy.deepcopy(p);q['reviewed_span_words']['words'][2]['start']='0.1'
        with self.assertRaises(EditorError):derive_nested_review(q,CONTEXT)
    def test_flag_requires_dependencies(self):
        with self.assertRaises(ValueError):ReliabilityWorker(self.vendor,self.root/'other',experimental_complete_review=True)

if __name__=='__main__':unittest.main()
