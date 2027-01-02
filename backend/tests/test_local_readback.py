"""Local verified readback contract tests, synthetic PCM and mocked recognizer only."""
import base64, json, math, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from auk_reliability.core import EditorError
from auk_reliability.export import export_mp3_final
from auk_reliability.qa import SemanticQAGate
from auk_reliability.transcriptflow import TranscriptSession
from auk_reliability.transplant import _write_mono
from auk_reliability.verified_delivery import short_local_context
from auk_reliability.worker import ReliabilityWorker

WORDS=[dict(word=w,start=a,end=b,probability=.99) for w,a,b in
       [('we',.25,.5),('saw',.5,.75),('a',.75,1.),('blue',1.,1.25),('bird',1.25,1.5),('today',1.5,1.75)]]
NEW=[dict(w) for w in WORDS];NEW[3]['word']='red'

class Adapter:
    def __init__(self,p):self.p=p;self.calls=0
    def run(self,*_):
        self.calls+=1
        return {'audio':base64.b64encode(self.p.read_bytes()).decode()},{}
    def stop(self):pass

class LocalReadback(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.src,self.bed,self.mix,self.donor=[self.root/(x+'.wav') for x in ('dry','bed','mix','donor')]
        v=[int(4100*math.sin(i*.09)) for i in range(72000)]
        b=[70]*len(v)
        for p,x in ((self.src,v),(self.bed,b),(self.mix,[a+c for a,c in zip(v,b)]),
                    (self.donor,[int(4500*math.sin(i*.08)) for i in range(len(v))])):
            _write_mono(p,x)
        self.adapter=Adapter(self.donor);self.fail_name=None;self.reads=[];self.scope=5;self.complete=False
        self.worker=None
    def tearDown(self):
        if self.worker:self.worker.close()
        self.tmp.cleanup()
    def asr(self,p):
        n=Path(p).name;self.reads.append(n)
        if n=='input.wav':w=WORDS if self.complete else WORDS[1:1+self.scope]
        elif n.startswith('source-') and n.endswith('-local.wav'):w=WORDS[1:] if n!=self.fail_name else WORDS[1:5]
        elif n.startswith('candidate-') and n.endswith('-local.wav'):w=NEW[1:] if n!=self.fail_name else WORDS[1:]
        elif n in ('output.wav','saved-donor.wav','spliced.wav','qualified-decoded.wav'):w=NEW
        else:w=WORDS
        w=[dict(x) for x in w]
        if self.complete and n=='saved-donor.wav':
            w[3]['end']+=.05
            for q in w[4:]:q['start']+=.05;q['end']+=.05
        return {'text':' '.join(x['word'] for x in w),'words':w}
    def setup_worker(self,enabled=True,verified=True,complete=False):
        self.worker=ReliabilityWorker(self.adapter,self.root/'runs',max_attempts=1,
            verified_delivery=verified,experimental_saved_donor=verified,experimental_complete_review=complete,
            experimental_local_readback=enabled,semantic_gate=SemanticQAGate(self.asr,lambda *_:.95))
        self.session=TranscriptSession(self.src,self.asr,self.root/'session',flow_registry=self.worker.flow_registry)
        self.session.transcribe()
    def params(self,saved=False):
        orig=' '.join(w['word'] for w in WORDS[1:1+self.scope]);edited=' '.join(w['word'] for w in NEW[1:1+self.scope])
        token=self.session.confirm_span(self.session.review_candidates(orig)[0])
        mix=self.worker.register_verified_mix(self.src,self.bed,self.mix)
        donor=self.worker.register_saved_donor(mix,self.donor) if saved else None
        p=self.session.span_params(orig,edited,confirmation_token=token,verified_mix_proof=mix,saved_donor_proof=donor)
        p['rights_confirmed']=True
        return p
    def run_preview(self,saved=False):
        pv=self.session.preview(self.worker.edit_audio,'replace',self.params(saved))
        folder=next(x for x in self.worker.root.iterdir() if (x/'result.json').is_file())
        return pv,folder,folder/'attempt-01'
    def test_server_off_ignores_old_word_in_crop_and_no_extra_encodes(self):
        self.setup_worker(False);self.fail_name='candidate-decoded-local.wav'
        pv,folder,attempt=self.run_preview()
        self.assertTrue(pv['automatic_qa_pass'],pv)
        self.assertNotIn('candidate-decoded-local.wav',self.reads)
        self.assertFalse((attempt/'qualified-local-qa.json').exists())
    def test_exact_paired_controls_keep_byte_bound_qualified_output(self):
        self.setup_worker();pv,folder,attempt=self.run_preview()
        self.assertTrue(pv['automatic_qa_pass'],pv)
        q=json.loads((attempt/'qualified-local-qa.json').read_text())
        self.assertEqual(q['status'],'exact_local_readback')
        self.assertEqual(q['sample_range'],[12000,42000])
        self.assertEqual(len(q['checks']),6)
        self.assertTrue(all(x['exact'] for x in q['checks'].values()))
        self.assertEqual(export_mp3_final(folder)['mp3_sha256'],json.loads((folder/'final-export.json').read_text())['mp3_sha256'])
        self.assertFalse(any(attempt.glob('local-readback-*')))
    def test_complete_full_pass_with_old_local_word_withdraws_mp3(self):
        self.setup_worker();self.fail_name='candidate-decoded-local.wav'
        pv,folder,attempt=self.run_preview()
        self.assertFalse(pv['automatic_qa_pass'],pv)
        self.assertEqual(pv['reason'],'delivery_local_qa_failed')
        self.assertTrue(json.loads((attempt/'qualified-decoded-qa.json').read_text())['automatic_pass'])
        q=json.loads((attempt/'qualified-local-qa.json').read_text())
        self.assertFalse(q['checks']['candidate-decoded-local']['exact'])
        self.assertFalse((attempt/'qualified.mp3').exists());self.assertFalse((folder/'final-export.json').exists())
        self.assertEqual(self.adapter.calls,1)
        with self.assertRaises(EditorError):export_mp3_final(folder)
    def test_saved_donor_route_guard_applies_and_does_not_generate(self):
        self.setup_worker();self.fail_name='candidate-mixed-local.wav'
        pv,folder,attempt=self.run_preview(saved=True)
        self.assertFalse(pv['automatic_qa_pass'],pv)
        self.assertEqual(pv['reason'],'delivery_local_qa_failed')
        self.assertEqual(self.adapter.calls,0)
        self.assertFalse((attempt/'qualified.mp3').exists())
        self.assertIn('candidate-decoded-local',json.loads((attempt/'qualified-local-qa.json').read_text())['checks'])
    def test_unreadable_source_control_abstains_no_candidate_local_check(self):
        self.setup_worker();self.fail_name='source-decoded-local.wav'
        pv,folder,attempt=self.run_preview()
        self.assertFalse(pv['automatic_qa_pass'],pv)
        self.assertEqual(pv['reason'],'delivery_local_qa_unavailable')
        self.assertNotIn('candidate-decoded-local.wav',self.reads)
        self.assertFalse((attempt/'qualified.mp3').exists())
    def test_generic_four_word_review_unchanged(self):
        self.scope=4;self.setup_worker();pv,_,attempt=self.run_preview()
        self.assertTrue(pv['automatic_qa_pass'],pv)
        self.assertFalse((attempt/'qualified-local-qa.json').exists())
    def test_local_flag_requires_verified_delivery(self):
        with self.assertRaisesRegex(ValueError,'verified delivery'):
            self.setup_worker(verified=False)
    def test_adapter_cannot_move_authenticated_local_crop_after_verification(self):
        self.setup_worker()
        p=self.params()
        original=self.adapter.run
        def mutate(*args):
            p['reviewed_span_words']['words'][0]['start']='0.55'
            p['reviewed_span_words']['words'][-1]['end']='1.70'
            return original(*args)
        with patch.object(self.adapter,'run',side_effect=mutate):
            pv=self.session.preview(self.worker.edit_audio,'replace',p)
        self.assertTrue(pv['automatic_qa_pass'],pv)
        self.assertEqual(p['reviewed_span_words']['words'][0]['start'],'0.55')
        evidence=next(self.worker.root.glob('*/attempt-01/qualified-local-qa.json'))
        self.assertEqual(json.loads(evidence.read_text())['sample_range'],[12000,42000])
    def test_saved_donor_cannot_move_authenticated_local_crop_after_splice(self):
        from auk_reliability.saved_donor import run_saved_donor
        self.setup_worker()
        p=self.params(saved=True)
        def mutate(*args,**kwargs):
            edit=run_saved_donor(*args,**kwargs)
            p['reviewed_span_words']['words'][0]['start']='0.55'
            p['reviewed_span_words']['words'][-1]['end']='1.70'
            return edit
        with patch('auk_reliability.saved_donor.run_saved_donor',side_effect=mutate):
            pv=self.session.preview(self.worker.edit_audio,'replace',p)
        self.assertTrue(pv['automatic_qa_pass'],pv)
        self.assertEqual(p['reviewed_span_words']['words'][-1]['end'],'1.70')
        self.assertEqual(self.adapter.calls,0)
        evidence=next(self.worker.root.glob('*/attempt-01/qualified-local-qa.json'))
        self.assertEqual(json.loads(evidence.read_text())['sample_range'],[12000,42000])
    def test_complete_nested_review_is_detached_before_donor_callback(self):
        from auk_reliability.saved_donor import run_saved_donor
        self.complete=True;self.setup_worker(complete=True)
        old,new=(' '.join(w['word'] for w in x) for x in (WORDS,NEW))
        before,after=(' '.join(w['word'] for w in x[1:]) for x in (WORDS,NEW))
        token=self.session.confirm_span(self.session.review_candidates(old)[0])
        mix=self.worker.register_verified_mix(self.src,self.bed,self.mix)
        donor=self.worker.register_saved_donor(mix,self.donor)
        p=self.session.span_params(old,new,confirmation_token=token,verified_mix_proof=mix,
            saved_donor_proof=donor,retime_neighbors=True,complete_review_context={'before':before,'after':after})
        p['rights_confirmed']=True
        def mutate(*args,**kwargs):
            edit=run_saved_donor(*args,**kwargs)
            p['reviewed_span_words']['words'][1]['start']='0.55'
            p['delivery_review']['complete_review']['nested_samples'][0]=13200
            return edit
        with patch('auk_reliability.saved_donor.run_saved_donor',side_effect=mutate):
            pv=self.session.preview(self.worker.edit_audio,'replace',p)
        self.assertTrue(pv['automatic_qa_pass'],pv)
        self.assertEqual(p['delivery_review']['complete_review']['nested_samples'][0],13200)
        self.assertEqual(self.adapter.calls,0)
        evidence=next(self.worker.root.glob('*/attempt-01/qualified-local-qa.json'))
        self.assertEqual(json.loads(evidence.read_text())['sample_range'],[12000,42000])
    def test_measured_review_mismatch_is_not_a_caller_crop(self):
        self.setup_worker();p=self.params()
        expected=' '.join(w['word'] for w in NEW)
        q=short_local_context(p,expected)
        self.assertEqual(q['sample_range'],[12000,42000])
        p['reviewed_span_words']['words'][0]['start']=0
        with self.assertRaisesRegex(EditorError,'timing disagrees'):short_local_context(p,expected)

if __name__=='__main__':unittest.main()
