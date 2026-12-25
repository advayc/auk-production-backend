"""CPU contract tests: no speech generation/real ASR, never human listening attestations."""
import array, base64, math, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from auk_reliability.core import EditorError, sha256_file
from auk_reliability.export import export_mp3_final
from auk_reliability.qa import SemanticQAGate
from auk_reliability.transcriptflow import TranscriptSession
from auk_reliability.transplant import _write_mono, _read_mono
from auk_reliability.worker import ReliabilityWorker

WORDS=[dict(word=w,start=a,end=b,probability=.99) for w,a,b in
       [('we',.25,.5),('saw',.5,.75),('a',.75,1.),('blue',1.,1.25),('bird',1.25,1.5),('today',1.5,1.75)]]
EXPECTED=[dict(w) for w in WORDS];EXPECTED[3]['word']='red'
class Adapter:
    def __init__(self, donor): self.donor=donor;self.calls=0
    def run(self,*_):
        self.calls+=1
        return {'audio':base64.b64encode(self.donor.read_bytes()).decode()},{}
    def stop(self):pass

class VerifiedDelivery(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.dry,self.bed,self.mix,self.donor=(self.root/(n+'.wav') for n in ('dry','bed','mix','donor'))
        dry=[int(4000*math.sin(i*.09)) for i in range(72000)]
        bed=[60]*len(dry);mixed=[x+y for x,y in zip(dry,bed)]
        donor=[int(4500*math.sin(i*.08)) for i in range(72000)]
        for path,signal in ((self.dry,dry),(self.bed,bed),(self.mix,mixed),(self.donor,donor)):
            _write_mono(path,signal)
        self.fail_text=False;self.fail_speaker=False
        self.adapter=Adapter(self.donor)
        self.worker=ReliabilityWorker(self.adapter,self.root/'runs',max_attempts=1,verified_delivery=True,
                                      semantic_gate=SemanticQAGate(self.asr,self.spk))
        self.session=TranscriptSession(self.dry,self.asr,self.root/'session',flow_registry=self.worker.flow_registry)
        self.session.transcribe()
    def tearDown(self):
        self.worker.close();self.tmp.cleanup()
    def asr(self,path):
        path=Path(path)
        if path.name=='input.wav':w=WORDS[1:5]
        elif path.name in ('output.wav','spliced.wav','qualified-decoded.wav'):
            w=WORDS if path.name=='qualified-decoded.wav' and self.fail_text else EXPECTED
        else:w=WORDS
        return dict(text=' '.join(q['word'] for q in w),words=[dict(q) for q in w])
    def spk(self,_,path):
        return .50 if self.fail_speaker and Path(path).name=='qualified-decoded.wav' else .95
    def params(self, proof=True):
        verified=self.worker.register_verified_mix(self.dry,self.bed,self.mix) if proof else None
        candidate=self.session.review_candidates('saw a blue bird')[0]
        token=self.session.confirm_span(candidate)
        p=self.session.span_params('saw a blue bird','saw a red bird',confirmation_token=token,verified_mix_proof=verified)
        p['rights_confirmed']=True
        return p
    def test_proof_missing_or_bad_mix_never_infers(self):
        p=self.params(False)
        with self.assertRaises(EditorError):self.worker.edit_audio(self.dry,'transcript_editor','replace',p)
        _write_mono(self.mix,[0]*72000)
        with self.assertRaisesRegex(EditorError,'Original mixed PCM'):self.worker.register_verified_mix(self.dry,self.bed,self.mix)
        self.assertEqual(self.adapter.calls,0)
    def test_review_tamper_and_stale_never_infer(self):
        p=self.params()
        with self.assertRaisesRegex(EditorError,'MAC mismatch'):
            self.worker.edit_audio(self.dry,'transcript_editor','replace',{**p,'edited_segment_text':'saw a gold bird'})
        self.session.correct('we saw a blue bird yesterday')
        with self.assertRaisesRegex(EditorError,'stale or already used'):
            self.worker.edit_audio(self.dry,'transcript_editor','replace',p)
        self.assertEqual(self.adapter.calls,0)
    def test_byte_bound_preview_save_and_no_second_encode(self):
        p=self.params()
        import auk_reliability.verified_delivery as vd
        with patch.object(vd.subprocess,'run', wraps=vd.subprocess.run) as run:
            pv=self.session.preview(self.worker.edit_audio,'replace',p)
            self.assertTrue(pv['automatic_qa_pass'],pv)
            self.assertTrue(pv['verified_delivery'])
            preview=Path(pv['output_path']);before=preview.read_bytes()
            result_dir=preview.parent.parent
            export=export_mp3_final(result_dir)
            self.assertEqual(export['mp3_sha256'],sha256_file(preview))
            dest=self.root/'saved.mp3'
            self.session.finalize(pv['preview_id'],dest)
            self.assertEqual(dest.read_bytes(),before)
            self.assertEqual(sum('libmp3lame' in a.args[0] for a in run.call_args_list),1)
            self.assertEqual(sum(str(preview) in a.args[0] and '-c:a' in a.args[0] and 'pcm_s16le' in a.args[0] for a in run.call_args_list),1)
            dry_edit=_read_mono(preview.with_name('spliced.wav'))
            actual=_read_mono(preview.with_name('remixed.wav'))
            self.assertEqual([a-b for a,b in zip(actual,dry_edit)],_read_mono(self.bed).tolist())
            preview.write_bytes(b'mutated')
            with self.assertRaises(EditorError):self.session.finalize(pv['preview_id'],self.root/'mutated.mp3')
            with self.assertRaises(EditorError):export_mp3_final(result_dir)
        self.assertEqual(self.adapter.calls,1)
        with self.assertRaises(EditorError):self.worker.edit_audio(self.dry,'transcript_editor','replace',p)
    def test_final_decoded_text_fails_closed(self):
        self.fail_text=True;pv=self.session.preview(self.worker.edit_audio,'replace',self.params())
        self.assertFalse(pv['automatic_qa_pass']);self.assertIsNone(pv['output_path'])
        self.assertFalse(any(self.worker.root.glob('*/attempt-*/qualified.mp3')))
        import json
        evidence=next(self.worker.root.glob('*/attempt-*/qualified-decoded-qa.json'))
        self.assertFalse(json.loads(evidence.read_text())['checks']['transcript']['passed'])
        self.assertTrue(pv['processing_technical_success']);self.assertEqual(pv['reason'],'delivery_qa_failed')
        with self.assertRaises(EditorError): self.session.finalize(pv['preview_id'],self.root/'failed.mp3')
    def test_final_decoded_speaker_fails_closed(self):
        self.fail_speaker=True;pv=self.session.preview(self.worker.edit_audio,'replace',self.params())
        self.assertFalse(pv['automatic_qa_pass']);self.assertIsNone(pv['output_path'])
        self.assertFalse(any(self.worker.root.glob('*/attempt-*/qualified.mp3')))
    def test_worker_owned_stems_tamper_abstains_before_inference(self):
        p=self.params()
        proof_id=p['delivery_review']['proof_id']
        staged=self.worker.mix_proofs.pending[proof_id]['paths']['bed']
        _write_mono(staged,[120]*72000)
        with self.assertRaisesRegex(EditorError,"stems changed"):
            self.worker.edit_audio(self.dry,'transcript_editor','replace',p)
        self.assertEqual(self.adapter.calls,0)
    def test_expired_review_fails_before_inference(self):
        p=self.params()
        from auk_reliability import verified_delivery as vd
        from auk_reliability.core import atomic_json
        import json
        state=vd._state_path(self.worker.flow_registry,self.session.session_id)
        data=json.loads(state.read_text());data['issued']-=vd.TTL_SECONDS+1;atomic_json(state,data)
        with self.assertRaisesRegex(EditorError,"stale or superseded"):
            self.worker.edit_audio(self.dry,'transcript_editor','replace',p)
        self.assertEqual(self.adapter.calls,0)
    def test_no_unauthorized_neighbor_timing_change_even_within_reviewed_context(self):
        from auk_reliability import worker as module
        orig=module.localized_transplant
        def corrupt(*args,**kwargs):
            result=orig(*args,**kwargs)
            output=Path(args[7])
            samples=_read_mono(output);samples[20000]+=1;_write_mono(output,samples)
            return result
        p=self.params()
        with patch('auk_reliability.worker.localized_transplant',side_effect=corrupt):
            preview=self.session.preview(self.worker.edit_audio,'replace',p)
        self.assertFalse(preview['automatic_qa_pass'])
        self.assertIsNone(preview['output_path'])
        self.assertFalse(any(self.worker.root.glob('*/attempt-*/qualified.mp3')))
    def test_default_off_rejects_opt_in_but_plain_route_preserved(self):
        p=self.params()
        self.worker.close()
        self.worker=ReliabilityWorker(self.adapter,self.root/'runs',max_attempts=1,
                                      semantic_gate=SemanticQAGate(self.asr,self.spk))
        with self.assertRaisesRegex(EditorError,'not enabled'):
            self.worker.edit_audio(self.dry,'transcript_editor','replace',p)
        p.pop('delivery_review');p.pop('delivery_mac')
        result=self.worker.edit_audio(self.dry,'transcript_editor','replace',p)
        self.assertTrue(result.automatic_qa_pass,result.attempts)
        self.assertFalse(result.verified_delivery_required)
        self.assertEqual(Path(result.output_path).name,'spliced.wav')

if __name__=='__main__':unittest.main()
