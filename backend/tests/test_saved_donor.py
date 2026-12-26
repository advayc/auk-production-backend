"""Synthetic PCM/codec contract regressions, mocked ASR and speaker, never human review."""
from pathlib import Path
import math, tempfile, unittest
from auk_reliability.worker import ReliabilityWorker
from auk_reliability.transcriptflow import TranscriptSession
from auk_reliability.core import EditorError, sha256_file
from auk_reliability.qa import SemanticQAGate
from auk_reliability.transplant import _read_mono, _write_mono
from auk_reliability.export import export_mp3_final

WORDS=[dict(word=w,start=a,end=b,probability=.99) for w,a,b in
       [('we',.25,.5),('saw',.5,.75),('a',.75,1.),('blue',1.,1.25),('bird',1.25,1.5),('today',1.5,1.75)]]
class NoVendor:
    def __init__(self):self.calls=0
    def run(self,*args):
        self.calls+=1
        raise AssertionError('Experimental saved-donor path must never generate.')
    def stop(self):pass

class SavedDonor(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.dry,self.bed,self.mix,self.donor=(self.root/(s+'.wav') for s in ('dry','bed','mix','donor'))
        d=[int(4000*math.sin(i*.09)) for i in range(72000)]
        b=[120]*len(d)
        for p,v in ((self.dry,d),(self.bed,b),(self.mix,[x+y for x,y in zip(d,b)]),
                    (self.donor,[int(4300*math.sin(i*.08)) for i in range(len(d))])):_write_mono(p,v)
        self.long=False;self.bad_donor=False;self.adapter=NoVendor()
        self.worker=ReliabilityWorker(self.adapter,self.root/'runs',max_attempts=3,verified_delivery=True,
                                      experimental_saved_donor=True,semantic_gate=SemanticQAGate(self.asr,lambda *_:.95))
        self.session=TranscriptSession(self.dry,self.asr,self.root/'session',flow_registry=self.worker.flow_registry)
        self.session.transcribe()
    def tearDown(self):
        self.worker.close();self.tmp.cleanup()
    def asr(self,path):
        n=Path(path).name
        w=[dict(x) for x in (WORDS[1:] if n=='input.wav' else WORDS)]
        if n in ('saved-donor.wav','spliced.wav','qualified-decoded.wav'):
            w[3]['word']='green' if self.bad_donor and n=='saved-donor.wav' else 'red'
            if self.long and n=='saved-donor.wav':
                w[3]['end']+=.05
                for q in w[4:]:q['start']+=.05;q['end']+=.05
        return {'text':' '.join(q['word'] for q in w),'words':w}
    def params(self,retime=False):
        context='saw a blue bird today';edit='saw a red bird today'
        token=self.session.confirm_span(self.session.review_candidates(context)[0])
        mix=self.worker.register_verified_mix(self.dry,self.bed,self.mix)
        donor=self.worker.register_saved_donor(mix,self.donor)
        p=self.session.span_params(context,edit,confirmation_token=token,verified_mix_proof=mix,
                                   saved_donor_proof=donor,retime_neighbors=retime)
        p['rights_confirmed']=True
        return p
    def run_preview(self,p):
        pv=self.session.preview(self.worker.edit_audio,'replace',p)
        import json
        folder=next(x for x in self.worker.root.iterdir() if x.is_dir() and (x/'result.json').is_file())
        result=json.loads((folder/'result.json').read_text())
        return pv,result,folder
    def test_equal_word_registered_donor_no_vendor_and_qualified_exact_mp3(self):
        pv,r,f=self.run_preview(self.params())
        self.assertTrue(pv['automatic_qa_pass'],r)
        self.assertEqual(self.adapter.calls,0)
        proof=r['attempts'][0]['saved_donor']
        self.assertEqual(proof['authorized_samples'],[24000,30000])
        self.assertFalse(proof['retime_neighbors'])
        dest=self.root/'saved.mp3';self.session.finalize(pv['preview_id'],dest)
        self.assertEqual(sha256_file(dest),export_mp3_final(f)['mp3_sha256'])
        dry=_read_mono(Path(r['output_path']).with_name('spliced.wav'))
        old=_read_mono(self.dry);mix=_read_mono(Path(r['output_path']))
        self.assertEqual(dry[:24000],old[:24000]);self.assertEqual(dry[30000:],old[30000:])
        self.assertEqual([x-y for x,y in zip(mix,dry)],list(_read_mono(self.bed)))
    def test_native_route_explicit_consent_and_exact_outer_support(self):
        self.long=True;pv,r,_=self.run_preview(self.params(True))
        self.assertTrue(pv['automatic_qa_pass'],r)
        self.assertEqual(self.adapter.calls,0)
        proof=r['attempts'][0]['saved_donor']
        self.assertTrue(proof['retime_neighbors'])
        self.assertEqual(proof['authorized_samples'],[12000,42000])
        self.assertEqual(proof['flank_budget']['window_frames'],30000)
        dry=_read_mono(Path(r['output_path']).with_name('spliced.wav'));old=_read_mono(self.dry)
        self.assertEqual(dry[:12000],old[:12000]);self.assertEqual(dry[42000:],old[42000:])
    def test_unequal_word_without_consent_abstains_without_vendor(self):
        self.long=True;pv,r,_=self.run_preview(self.params(False))
        self.assertFalse(pv['automatic_qa_pass']);self.assertIsNone(pv['output_path'])
        self.assertIn('no permission to retime',r['attempts'][0]['error_detail'])
        self.assertEqual(self.adapter.calls,0)
    def test_donor_text_mismatch_fails(self):
        self.bad_donor=True;pv,r,_=self.run_preview(self.params())
        self.assertFalse(pv['automatic_qa_pass']);self.assertEqual(r['reason'],'saved_donor_ineligible')
        self.assertEqual(self.adapter.calls,0)
    def test_donor_hash_tampering_and_stale_donor_abstain(self):
        p=self.params()
        altered={**p,'delivery_review':{**p['delivery_review'],'saved_donor':{'donor_id':'a'*32,'donor_sha256':'b'*64}}}
        with self.assertRaisesRegex(EditorError,'MAC mismatch'):
            self.worker.edit_audio(self.dry,'transcript_editor','replace',altered)
        item=self.worker.mix_proofs.pending[p['delivery_review']['proof_id']]['donor']['path']
        _write_mono(item,[0]*72000)
        with self.assertRaisesRegex(EditorError,'donor changed'):
            self.worker.edit_audio(self.dry,'transcript_editor','replace',p)
        self.assertEqual(self.adapter.calls,0)
    def test_server_flag_default_off(self):
        self.worker.close()
        self.worker=ReliabilityWorker(self.adapter,self.root/'runs',verified_delivery=True,
                                      semantic_gate=SemanticQAGate(self.asr,lambda *_:.95))
        mix=self.worker.register_verified_mix(self.dry,self.bed,self.mix)
        with self.assertRaisesRegex(EditorError,'server flag is disabled'):self.worker.register_saved_donor(mix,self.donor)

if __name__=='__main__':unittest.main()
