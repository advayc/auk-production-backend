"""Private CPU workflow contract tests: synthetic PCM, mocked vendor/ASR/speaker.

Actual worker, transplant, WSOLA, remix, strict MP3 encode/decode and proof
registries. No real speech, listening permission or production claims.
"""
import base64
import math
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from auk_reliability.worker import ReliabilityWorker
from auk_reliability.transcriptflow import TranscriptSession
from auk_reliability.core import EditorError, sha256_file
from auk_reliability.qa import SemanticQAGate
from auk_reliability.transplant import _read_mono, _write_mono
from auk_reliability.export import export_mp3_final
from auk_reliability.verified_delivery import TTL_SECONDS

WORDS=[dict(word=w,start=a,end=b,probability=.99) for w,a,b in [
    ('we',.25,.5),('saw',.5,.75),('a',.75,1.),('blue',1.,1.25),
    ('bird',1.25,1.5),('today',1.5,1.75)]]
CONTEXT='saw a blue bird today'
EDIT='saw a red bird today'

class Adapter:
    def __init__(self,donor):self.donor=donor;self.calls=0
    def run(self,*_):self.calls+=1;return {'audio':base64.b64encode(self.donor.read_bytes()).decode()},{}
    def stop(self):pass

class DurationRecovery(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.dry,self.bed,self.mix,self.donor=(self.root/(s+'.wav') for s in ('dry','bed','mix','donor'))
        v=[int(4000*math.sin(i*.09)) for i in range(72000)]
        b=[120]*len(v)
        for p,s in ((self.dry,v),(self.bed,b),(self.mix,[x+y for x,y in zip(v,b)]),
                    (self.donor,[int(4300*math.sin(i*.08)) for i in range(len(v))])):_write_mono(p,s)
        self.long=True;self.bad_donor=False;self.bad_final=False;self.bad_speaker=False
        self.adapter=Adapter(self.donor)
        self.reset_worker(True)
        self.results=[]

    def reset_worker(self,enabled,*,fit_retry=False,local_readback=False,max_attempts=1):
        if hasattr(self,'worker'):self.worker.close()
        self.worker=ReliabilityWorker(self.adapter,self.root/'runs',verified_delivery=True,
                      experimental_saved_donor=True,experimental_duration_recovery=enabled,
                      semantic_gate=SemanticQAGate(self.asr,self.speaker),max_attempts=max_attempts,
                      experimental_fit_seed_retry=fit_retry,experimental_local_readback=local_readback)
        self.session=TranscriptSession(self.dry,self.asr,self.root/'session',flow_registry=self.worker.flow_registry)
        self.session.transcribe()
    def tearDown(self):
        self.worker.close();self.tmp.cleanup()

    def asr(self,path):
        n=Path(path).name
        w=[dict(q) for q in (WORDS[1:] if n=='input.wav' else WORDS)]
        if n in ('output.wav','saved-donor.wav'):
            w[3]['word']='gold' if self.bad_donor else 'red'
            if self.long:
                w[3]['end']+=.060
                for q in w[4:]:q['start']+=.060;q['end']+=.060
        elif n in ('spliced.wav','qualified-decoded.wav'):
            w[3]['word']='gold' if self.bad_final else 'red'
        return {'text':' '.join(q['word'] for q in w),'words':w}
    def speaker(self,_,path):
        return .5 if self.bad_speaker else .95

    def invoke(self,*args):
        self.params_used=args[-1]
        result=self.worker.edit_audio(*args)
        self.results.append(result)
        return result

    def first(self):
        self.candidate=self.session.review_candidates(CONTEXT)[0]
        self.old_token=self.session.confirm_span(self.candidate)
        mix=self.worker.register_verified_mix(self.dry,self.bed,self.mix)
        p=self.session.span_params(CONTEXT,EDIT,confirmation_token=self.session.confirm_span(self.candidate),
                                   verified_mix_proof=mix)
        p['rights_confirmed']=True
        # Caller flags cannot opt in or authorize retiming by themselves.
        p['experimental_duration_recovery']=True
        self.first_params=p
        return self.session.preview(self.invoke,'replace',p)

    def offer(self,preview):
        self.assertEqual(preview['reason'],'transplant_duration_mismatch',self.results[-1].attempts)
        self.assertFalse(preview['automatic_qa_pass'])
        self.assertIsNone(preview['output_path'])
        self.assertEqual(preview['duration_recovery_available']['authorized_samples'],[12000,42000])
        return self.results[-1].attempts[-1]['duration_recovery']

    def fresh_params(self,offer,edit=EDIT,session=None,*,retime=True):
        session=session or self.session
        candidate=session.review_candidates(CONTEXT)[0]
        p=session.span_params(CONTEXT,edit,confirmation_token=session.confirm_span(candidate),
                   verified_mix_proof=offer['proof_id'],saved_donor_proof=offer['saved_donor_proof'],retime_neighbors=retime)
        p['rights_confirmed']=True
        return p

    def recover(self,preview,*,consent=True,token=None):
        if token is None:token=self.session.confirm_span(self.candidate)
        return self.session.retry_duration_mismatch(self.invoke,preview['preview_id'],confirmation_token=token,
                                                    retime_neighbors=consent)

    def test_actual_failure_then_fresh_explicit_recovery_without_new_model_call(self):
        first=self.first();offer=self.offer(first);initial=self.results[-1]
        self.assertEqual(self.adapter.calls,1)
        self.assertNotIn(self.first_params['delivery_review']['proof_id'],self.worker.mix_proofs.pending)
        self.assertNotEqual(offer['proof_id'],self.first_params['delivery_review']['proof_id'])
        self.assertFalse(any(Path(initial.request_dir).glob('*/qualified.mp3')))
        self.assertFalse(any(Path(initial.request_dir).glob('*/spliced.wav')))
        with self.assertRaisesRegex(EditorError,'explicitly consent'):self.recover(first,consent=False)
        with self.assertRaisesRegex(EditorError,'after seeing'):self.recover(first,token=self.old_token)
        second=self.recover(first);result=self.results[-1]
        self.assertTrue(second['automatic_qa_pass'],result.attempts)
        self.assertEqual(self.adapter.calls,1)
        self.assertEqual(result.attempts[0]['model_calls'],0)
        self.assertEqual(result.attempts[0]['duration_recovery_from'],initial.request_id)
        self.assertEqual(result.verified_delivery['sample_range'],[12000,42000])
        self.assertEqual(result.attempts[0]['saved_donor']['authorized_samples'],offer['authorized_samples'])
        self.assertEqual(result.attempts[0]['saved_donor']['donor_sha256'],offer['saved_donor_proof']['donor_sha256'])
        old=_read_mono(self.dry);edited=_read_mono(Path(result.output_path).with_name('spliced.wav'))
        mix=_read_mono(result.output_path);bed=_read_mono(self.bed)
        self.assertEqual(len(old),len(edited));self.assertEqual(old[:12000],edited[:12000])
        self.assertEqual(old[42000:],edited[42000:]);self.assertEqual([m-e for m,e in zip(mix,edited)],bed.tolist())
        self.assertEqual(export_mp3_final(result.request_dir)['mp3_sha256'],sha256_file(second['output_path']))
        self.assertNotIn(offer['proof_id'],self.worker.mix_proofs.pending)
        with self.assertRaises(EditorError):self.recover(first)
        with self.assertRaises(EditorError):self.worker.edit_audio(self.dry,'transcript_editor','replace',self.params_used)
        self.assertEqual(self.adapter.calls,1)

    def test_default_off_cannot_be_overridden_by_request(self):
        self.reset_worker(False);preview=self.first()
        self.assertEqual(preview['reason'],'transplant_duration_mismatch')
        self.assertNotIn('duration_recovery_available',preview)
        self.assertFalse(self.worker.mix_proofs.pending)

    def test_fresh_mac_for_different_session_or_edit_cannot_use_offer(self):
        first=self.first();offer=self.offer(first)
        other=TranscriptSession(self.dry,self.asr,self.root/'other',flow_registry=self.worker.flow_registry)
        other.transcribe()
        for p in [self.fresh_params(offer,session=other),self.fresh_params(offer,edit='saw a gold bird today')]:
            with self.assertRaisesRegex(EditorError,'same failed edit and session'):
                self.worker.edit_audio(self.dry,'transcript_editor','replace',p)
        self.assertEqual(self.adapter.calls,1)

    def test_retime_false_fresh_signed_proof_fails_closed(self):
        offer=self.offer(self.first());params=self.fresh_params(offer,retime=False)
        with self.assertRaisesRegex(EditorError,'new explicit retime'):
            self.worker.edit_audio(self.dry,'transcript_editor','replace',params)
        self.assertEqual(self.adapter.calls,1)

    def test_expired_offer_rejected_even_after_fresh_review(self):
        first=self.first();offer=self.offer(first)
        self.worker.mix_proofs.pending[offer['proof_id']]['issued']-=TTL_SECONDS+1
        directory=self.worker.mix_proofs.root/offer['proof_id']
        with self.assertRaisesRegex(EditorError,'missing, expired'):
            self.recover(first)
        self.assertFalse(directory.exists())
        self.assertNotIn(offer['proof_id'],self.worker.mix_proofs.pending)
        self.assertEqual(self.adapter.calls,1)

    def test_mutated_snapshotted_donor_fails_closed(self):
        first=self.first();offer=self.offer(first)
        donor=self.worker.mix_proofs.pending[offer['proof_id']]['donor']['path']
        _write_mono(donor,[1]*72000)
        with self.assertRaisesRegex(EditorError,'donor changed'):self.recover(first)
        self.assertEqual(self.adapter.calls,1)

    def test_same_error_code_without_exact_fit_marker_does_not_create_offer(self):
        with patch('auk_reliability.worker.localized_transplant',side_effect=EditorError(
                'transplant_duration_mismatch','Donor patch not frame exact')):
            preview=self.first()
        self.assertNotIn('duration_recovery_available',preview);self.assertFalse(self.worker.mix_proofs.pending)

    def test_wrong_donor_never_offered(self):
        self.bad_donor=True;preview=self.first()
        self.assertNotIn('duration_recovery_available',preview)
        self.assertFalse(self.worker.mix_proofs.pending)

    def test_ordinary_success_no_recovery_offer(self):
        self.long=False;preview=self.first()
        self.assertTrue(preview['automatic_qa_pass'],self.results[-1].attempts)
        self.assertNotIn('duration_recovery_available',preview);self.assertFalse(self.worker.mix_proofs.pending)
        self.assertEqual(self.adapter.calls,1)

    def test_changed_context_or_boundary_cannot_widen_review(self):
        first=self.first();self.offer(first)
        candidate=self.session.review_candidates(CONTEXT,start_adjust_seconds=-.01)[0]
        token=self.session.confirm_span(candidate)
        with self.assertRaisesRegex(EditorError,'exact same selection'):self.recover(first,token=token)
        self.session.correct('we saw a blue bird tomorrow')
        with self.assertRaises(EditorError):self.recover(first,token=self.old_token)

    def test_worker_independent_authenticated_bounds_even_if_helper_reports_other_support(self):
        first=self.first();self.offer(first)
        from auk_reliability.saved_donor import run_saved_donor
        def corrupt(*a,**kw):
            r=run_saved_donor(*a,**kw);r['authorized_samples'][0]-=1;return r
        with patch('auk_reliability.saved_donor.run_saved_donor',side_effect=corrupt):
            preview=self.recover(first)
        self.assertFalse(preview['automatic_qa_pass']);self.assertIsNone(preview['output_path'])
        self.assertEqual(self.results[-1].reason,'delivery_review_invalid')
        self.assertEqual(self.adapter.calls,1)

    def test_nonrecovery_saved_donor_uses_independent_review_bounds(self):
        self.candidate=self.session.review_candidates(CONTEXT)[0]
        mix=self.worker.register_verified_mix(self.dry,self.bed,self.mix)
        donor=self.worker.register_saved_donor(mix,self.donor)
        params=self.session.span_params(CONTEXT,EDIT,confirmation_token=self.session.confirm_span(self.candidate),
                       verified_mix_proof=mix,saved_donor_proof=donor,retime_neighbors=True)
        params['rights_confirmed']=True
        from auk_reliability.saved_donor import run_saved_donor
        def corrupt(*a,**kw):
            r=run_saved_donor(*a,**kw);r['authorized_samples'][0]+=1;return r
        with patch('auk_reliability.saved_donor.run_saved_donor',side_effect=corrupt):
            result=self.worker.edit_audio(self.dry,'transcript_editor','replace',params)
        self.assertEqual(result.reason,'delivery_review_invalid')
        self.assertFalse(result.automatic_qa_pass)
        self.assertEqual(self.adapter.calls,0)

    def test_recovery_inspected_donor_timing_cannot_drift(self):
        first=self.first();self.offer(first)
        from auk_reliability.saved_donor import run_saved_donor
        def corrupt(*a,**kw):
            r=run_saved_donor(*a,**kw);r['donor_word_samples'][1]+=1;return r
        with patch('auk_reliability.saved_donor.run_saved_donor',side_effect=corrupt):
            preview=self.recover(first)
        self.assertFalse(preview['automatic_qa_pass'])
        self.assertEqual(self.results[-1].reason,'delivery_review_invalid')
        self.assertEqual(self.adapter.calls,1)

    def test_competing_worker_claims_can_select_at_most_one_artifact(self):
        offer=self.offer(self.first());p=self.fresh_params(offer)
        barrier=threading.Barrier(2);out=[]
        def attempt():
            barrier.wait()
            try:out.append(self.worker.edit_audio(self.dry,'transcript_editor','replace',p))
            except EditorError as exc:out.append(exc.code)
        workers=[threading.Thread(target=attempt) for _ in range(2)]
        for t in workers:t.start()
        for t in workers:t.join(30)
        self.assertTrue(all(not t.is_alive() for t in workers))
        self.assertEqual(sum(getattr(x,'automatic_qa_pass',False) for x in out),1,out)
        self.assertEqual(sum(isinstance(x,str) and x in ('worker_busy','delivery_review_stale','delivery_proof_stale') for x in out),1,out)
        self.assertEqual(self.adapter.calls,1)

    def test_new_offer_same_session_supersedes_old_snapshot(self):
        old=self.offer(self.first());new=self.offer(self.first())
        self.assertNotEqual(old['proof_id'],new['proof_id'])
        self.assertNotIn(old['proof_id'],self.worker.mix_proofs.pending)
        self.assertFalse((self.worker.mix_proofs.root/old['proof_id']).exists())
        self.assertIn(new['proof_id'],self.worker.mix_proofs.pending)
        p=self.fresh_params(old)
        with self.assertRaisesRegex(EditorError,'missing, expired'):
            self.worker.edit_audio(self.dry,'transcript_editor','replace',p)
        self.assertEqual(self.adapter.calls,2)

    def test_snapshot_not_mutable_generation_path_on_retry(self):
        first=self.first();offer=self.offer(first)
        failed=self.results[-1]
        original=Path(failed.request_dir)/'attempt-01/output.wav'
        self.assertEqual(sha256_file(original),offer['saved_donor_proof']['donor_sha256'])
        _write_mono(original,[2]*72000)
        second=self.recover(first)
        self.assertTrue(second['automatic_qa_pass'],self.results[-1].attempts)
        self.assertEqual(self.results[-1].attempts[0]['saved_donor']['donor_sha256'],offer['saved_donor_proof']['donor_sha256'])
        self.assertEqual(self.adapter.calls,1)

    def test_snapshot_bed_change_invalidates_retry(self):
        first=self.first();offer=self.offer(first)
        target=self.worker.mix_proofs.pending[offer['proof_id']]['paths']['bed']
        _write_mono(target,[10]*72000)
        with self.assertRaisesRegex(EditorError,'stems changed'):self.recover(first)
        self.assertEqual(self.adapter.calls,1)

    def test_direct_span_params_pre_failure_token_cannot_bypass_post_offer_review(self):
        first=self.first();offer=self.offer(first)
        p=self.session.span_params(CONTEXT,EDIT,confirmation_token=self.old_token,
                verified_mix_proof=offer['proof_id'],saved_donor_proof=offer['saved_donor_proof'],retime_neighbors=True)
        p['rights_confirmed']=True
        with self.assertRaisesRegex(EditorError,'post-offer confirmation'):
            self.worker.edit_audio(self.dry,'transcript_editor','replace',p)
        # The worker also rejects a caller modifying the authenticated time.
        fresh=self.fresh_params(offer)
        fresh['delivery_review']['confirmation']['confirmed_monotonic']+=1
        with self.assertRaisesRegex(EditorError,'MAC mismatch'):
            self.worker.edit_audio(self.dry,'transcript_editor','replace',fresh)
        self.assertEqual(self.adapter.calls,1)
        # Fresh exact confirmation still works after invalid attempts.
        good=self.recover(first)
        self.assertTrue(good['automatic_qa_pass'],self.results[-1].attempts)
        self.assertEqual(self.adapter.calls,1)

    def test_correction_revokes_offer_even_if_transcript_is_restored(self):
        offer=self.offer(self.first())
        self.session.correct('we saw a blue bird tomorrow')
        self.session.correct('we saw a blue bird today')
        # The old proof cannot be restored by reconstructing the original
        # text and signing a fresh review; correction revoked its marker.
        p=self.worker.mix_proofs.pending[offer['proof_id']]
        self.assertFalse(p['duration_recovery']['marker'].exists())
        path=p['paths']['dry'].parent
        self.worker.mix_proofs.prune_duration_recoveries()
        self.assertFalse(path.exists())
        self.assertNotIn(offer['proof_id'],self.worker.mix_proofs.pending)
        self.assertEqual(self.adapter.calls,1)

    def test_close_cleans_pending_recovery_only_not_original_proof(self):
        offer=self.offer(self.first())
        original=self.worker.mix_proofs.root/self.first_params['delivery_review']['proof_id']
        path=self.worker.mix_proofs.root/offer['proof_id']
        marker=self.worker.mix_proofs.pending[offer['proof_id']]['duration_recovery']['marker']
        self.assertTrue(original.is_dir() and path.is_dir() and marker.is_file())
        self.worker.close()
        self.assertFalse(path.exists());self.assertFalse(marker.exists())
        self.assertTrue(original.is_dir())

    def test_ordinary_success_does_not_silently_consume_another_immutable_preview(self):
        first=self.first();offer=self.offer(first)
        self.long=False
        ordinary=self.first()
        self.assertTrue(ordinary['automatic_qa_pass'],self.results[-1].attempts)
        self.assertIn(offer['proof_id'],self.worker.mix_proofs.pending)
        self.assertNotIn('duration_recovery_available',ordinary)
        # Existing session semantics permit independent immutable previews;
        # the old one can only be invoked deliberately with new review.
        self.long=True
        previous=self.recover(first)
        self.assertTrue(previous['automatic_qa_pass'],self.results[-1].attempts)
        self.assertEqual(self.adapter.calls,2)

    def test_correction_after_delivery_mac_issued_revokes_before_claim(self):
        offer=self.offer(self.first());p=self.fresh_params(offer)
        self.session.correct('we saw a blue bird tomorrow')
        self.session.correct('we saw a blue bird today')
        with self.assertRaises(EditorError):
            self.worker.edit_audio(self.dry,'transcript_editor','replace',p)
        self.assertNotIn(offer['proof_id'],self.worker.mix_proofs.pending)
        self.assertFalse((self.worker.mix_proofs.root/offer['proof_id']).exists())
        self.assertEqual(self.adapter.calls,1)

    def test_second_action_still_rejects_bad_final_speaker(self):
        first=self.first();self.offer(first);self.bad_speaker=True
        preview=self.recover(first)
        self.assertFalse(preview['automatic_qa_pass']);self.assertIsNone(preview['output_path'])
        self.assertEqual(self.results[-1].reason,'delivery_qa_failed')
        self.assertFalse(any(Path(self.results[-1].request_dir).glob('*/qualified.mp3')))
        self.assertEqual(self.adapter.calls,1)


    def test_fit_seed_retry_uses_same_review_and_normal_word_only_mp3_gate(self):
        self.reset_worker(False,fit_retry=True,max_attempts=2)
        original_run=self.adapter.run
        def run(profile,path,plan):
            self.long=plan['seed']==42
            return original_run(profile,path,plan)
        with patch.object(self.adapter,'run',side_effect=run):
            preview=self.first()
        result=self.results[-1]
        self.assertTrue(preview['automatic_qa_pass'],result.attempts)
        self.assertEqual(self.adapter.calls,2)
        self.assertEqual(result.attempts[0]['failure_reason'],'transplant_duration_mismatch')
        self.assertTrue(result.attempts[1]['retry_after_exact_donor_fit'])
        self.assertEqual(result.verified_delivery['sample_range'],[24000,30000])
        self.assertTrue(result.verified_delivery['original_bed_bit_exact_in_lossless_mix'])
        self.assertTrue(result.verified_delivery['unchanged_outside_interval_pcm_exact'])
        self.assertTrue(result.verified_delivery['decoded_qa']['automatic_pass'])
        self.assertEqual(export_mp3_final(result.request_dir)['mp3_sha256'],sha256_file(preview['output_path']))
        self.assertFalse(self.worker.mix_proofs.pending)
        with self.assertRaises(EditorError):self.worker.edit_audio(self.dry,'transcript_editor','replace',self.params_used)
        self.assertEqual(self.adapter.calls,2)

    def test_both_flags_accept_only_exact_local_seed_retry(self):
        for fail in (False,True):
            with self.subTest(fail=fail):
                self.reset_worker(False,fit_retry=True,local_readback=True,max_attempts=2)
                self.adapter.calls=0
                original_run=self.adapter.run
                original_asr=self.asr
                def run(profile,path,plan):
                    self.long=plan['seed']==42
                    return original_run(profile,path,plan)
                def asr(path):
                    name=Path(path).name
                    observed=original_asr(path)
                    if name.startswith(('source-','candidate-')) and name.endswith('-local.wav'):
                        observed['words']=observed['words'][1:]
                        if name.startswith('candidate-') and not (fail and name=='candidate-decoded-local.wav'):
                            observed['words'][2]['word']='red'
                        observed['text']=' '.join(w['word'] for w in observed['words'])
                    return observed
                self.worker.gate.transcriber=asr
                with patch.object(self.adapter,'run',side_effect=run):
                    preview=self.first()
                result=self.results[-1]
                self.assertEqual(self.adapter.calls,2)
                self.assertTrue(result.attempts[1]['retry_after_exact_donor_fit'])
                self.assertEqual(preview['automatic_qa_pass'],not fail)
                if fail:
                    self.assertEqual(result.reason,'delivery_local_qa_failed')
                    self.assertIsNone(preview['output_path'])
                    self.assertFalse(any(Path(result.request_dir).glob('*/qualified.mp3')))
                else:
                    self.assertEqual(result.verified_delivery['local_context_qa']['status'],'exact_local_readback')
                    self.assertEqual(export_mp3_final(result.request_dir)['mp3_sha256'],sha256_file(preview['output_path']))

    def test_explicit_duration_recovery_offer_takes_precedence_over_fit_retry(self):
        self.reset_worker(True,fit_retry=True,max_attempts=3)
        offer=self.offer(self.first())
        self.assertEqual(self.adapter.calls,1)
        self.assertIn(offer['proof_id'],self.worker.mix_proofs.pending)
        self.assertNotIn('retry_policy',self.results[-1].attempts[0])

    def test_fit_seed_retry_rejects_mixed_decoder_qa_even_when_dry_passed(self):
        self.reset_worker(False,fit_retry=True,max_attempts=2)
        original_run=self.adapter.run
        original_asr=self.asr
        def run(profile,path,plan):
            self.long=plan['seed']==42
            return original_run(profile,path,plan)
        def asr(path):
            observed=original_asr(path)
            if Path(path).name=='qualified-decoded.wav':
                observed['words'][3]['word']='blue'
                observed['text']=' '.join(w['word'] for w in observed['words'])
            return observed
        self.worker.gate.transcriber=asr
        with patch.object(self.adapter,'run',side_effect=run):
            preview=self.first()
        result=self.results[-1]
        self.assertFalse(preview['automatic_qa_pass'])
        self.assertIsNone(preview['output_path'])
        self.assertEqual(result.reason,'delivery_qa_failed')
        self.assertFalse(any(Path(result.request_dir).glob('*/qualified.mp3')))
        self.assertEqual(self.adapter.calls,2)

if __name__=='__main__':unittest.main()
