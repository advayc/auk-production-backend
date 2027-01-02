"""Deterministic worker controls; real PCM/FFmpeg, mocked vendor/ASR/speaker.

These prove retry semantics, not production voice quality. Every model response
is a synthetic WAV; the fixture transcriber provides controlled observations.
"""
from pathlib import Path
from contextlib import nullcontext
import base64
import tempfile
import unittest
from unittest.mock import patch

from auk_reliability.core import EditorError
from auk_reliability.qa import SemanticQAGate
from auk_reliability.remix import remix_aligned_bed
from auk_reliability.transplant import _read_mono, _write_mono
from auk_reliability.worker import ReliabilityWorker

SOURCE="cats run and birds fly"
EDIT="cats run or birds fly"
TIMES=[(.10,.25),(.35,.5),(.60,.70),(.80,.95),(1.10,1.25)]
LONG_DONOR_TIMES=[(.10,.25),(.35,.5),(.6,1.04),(1.10,1.25),(1.40,1.55)]


def observation(text, times=TIMES):
    return {"text":text,"words":[dict(word=w,start=a,end=b,probability=.99)
        for w,(a,b) in zip(text.split(),times)]}


class RecoveryRegression(unittest.TestCase):
    def exercise(self, scenario, *, enabled=False, use_bed=False, first_cut_bad=False, spoof_flag=False,
                 fit_retry=False, spoof_fit=False, max_attempts=3, mutate_bed=False, source_bad=False):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            dry,donor,bed=(root/f"{name}.wav" for name in ("dry","donor","bed"))
            _write_mono(dry, [3000,-3000]*24000)
            _write_mono(donor, [4500,-4500]*24000)
            _write_mono(bed, [100,120,140]*16000)
            calls=[]
            current={"donor":observation(SOURCE)}
            class Adapter:
                def stop(self):pass
                def run(self, profile, path, plan):
                    seed=plan["seed"]
                    literal=plan["instruction"].startswith("Replace")
                    calls.append((seed,literal))
                    if scenario=="duration":
                        current["donor"]=(observation("dogs run or birds fly",LONG_DONOR_TIMES)
                            if seed==42 else observation(EDIT))
                    elif scenario=="exact_duration":
                        current["donor"]=observation(EDIT,LONG_DONOR_TIMES)
                    elif scenario in ("fit_retry","fit_retry_bad_speaker","fit_retry_bad_text","fit_retry_variant"):
                        current["donor"]=observation(EDIT,LONG_DONOR_TIMES if seed==42 else TIMES)
                        if mutate_bed is True and seed==42:_write_mono(bed,[200]*48000)
                    elif scenario=="fit_retry_after_prompt":
                        current["donor"]=(observation(SOURCE) if seed==42 else
                            observation(EDIT,LONG_DONOR_TIMES if seed==43 else TIMES))
                    elif scenario=="prompt":
                        current["donor"]=observation(EDIT if seed==43 and literal else SOURCE)
                    elif scenario=="fallback":
                        current["donor"]=observation(EDIT if seed==43 and not literal else SOURCE)
                    elif scenario=="sticky":
                        if seed==43 and not literal:raise EditorError("http_timeout","controlled timeout")
                        current["donor"]=observation(EDIT if seed==44 and literal else SOURCE)
                    elif scenario=="anchored":
                        current["donor"]=observation("dogs run or birds fly")
                    else:
                        current["donor"]=observation(EDIT)
                    return {"audio":base64.b64encode(donor.read_bytes()).decode()},{}
            def asr(path):
                if path.name=="input.wav":
                    return observation("cats run and" if first_cut_bad else "run and birds",TIMES[1:4])
                if path.name=="normalized-source.wav":
                    return observation(SOURCE,[(.1,.25),(.35,.5),(.1,.2),(.8,.95),(1.1,1.25)] if source_bad else TIMES)
                if path.name=="spliced.wav":
                    if scenario=="text_qa" and calls[-1][0]==42:
                        return observation(SOURCE)
                    if scenario in ("fit_retry_bad_text","fit_retry_variant"):return observation(SOURCE)
                    return observation(EDIT)
                return current["donor"]
            def speaker(*_):
                if scenario=="fit_retry_bad_speaker" or (scenario=="speaker" and (calls[-1][0]==42 or not calls[-1][1])):return .6
                return .95
            kwargs={"experimental_short_word_recovery":True} if enabled else {}
            worker=ReliabilityWorker(Adapter(),root/"runs",
                semantic_gate=SemanticQAGate(asr,speaker),max_attempts=max_attempts,
                experimental_fit_seed_retry=fit_retry,**kwargs)
            try:
                parameters=dict(rights_confirmed=True,alignment_verified=True,
                    source_text=SOURCE,segment_text="run and birds",
                    edited_segment_text="run or birds",original_text="and",
                    replacement_text="or",segment_start_seconds=.3,segment_end_seconds=1.0)
                if use_bed:parameters["background_bed_path"]=str(bed)
                if spoof_flag:parameters["experimental_short_word_recovery"]=True
                if spoof_fit:parameters["experimental_fit_seed_retry"]=True
                if scenario=="fit_retry_variant":parameters["output_asr_variants"]=[dict(position=2,expected="or",observed="and")]
                if first_cut_bad:
                    with self.assertRaisesRegex(EditorError,"Selected segment does not exactly match"):
                        worker.edit_audio(dry,"transcript_editor","replace",parameters)
                    self.assertEqual(calls,[])
                    return None,calls
                def swap_during_remix(*args):
                    _write_mono(bed,[200]*48000)
                    return remix_aligned_bed(*args)
                with patch("auk_reliability.worker.remix_aligned_bed",side_effect=swap_during_remix) if mutate_bed=="during_mix" else nullcontext():
                    result=worker.edit_audio(dry,"transcript_editor","replace",parameters)
                if use_bed and not mutate_bed and scenario!="fit_retry":
                    self.assertTrue(result.automatic_qa_pass,result.attempts)
                if use_bed and result.automatic_qa_pass:
                    out=Path(result.output_path)
                    self.assertEqual(out.name,"remixed.wav")
                    changed=_read_mono(out.with_name("spliced.wav"))
                    self.assertEqual([x-y for x,y in zip(_read_mono(out),changed)],_read_mono(bed).tolist())
                    source_pcm=_read_mono(dry)
                    self.assertEqual(changed[:7200],source_pcm[:7200])
                    self.assertEqual(changed[24000:],source_pcm[24000:])
                return result,calls
            finally:worker.close()

    def test_default_unfit_local_donor_does_not_stop_seed_retry(self):
        result,calls=self.exercise("duration")
        self.assertTrue(result.automatic_qa_pass,result.attempts)
        self.assertEqual(calls,[(42,True),(43,True)])
        self.assertEqual(result.attempts[0]["failure_reason"],"transplant_generation_mismatch")

    def test_default_literal_retry_and_original_bed(self):
        result,calls=self.exercise("prompt",use_bed=True)
        self.assertEqual(calls,[(42,True),(43,True)])
        self.assertTrue(result.automatic_qa_pass,result.attempts)

    def test_default_speaker_failure_keeps_literal(self):
        result,calls=self.exercise("speaker")
        self.assertTrue(result.automatic_qa_pass,result.attempts)
        self.assertEqual(calls,[(42,True),(43,True)])
        self.assertEqual(result.attempts[0]["failure_reason"],"qa_failed")

    def test_default_first_pass_no_retry(self):
        result,calls=self.exercise("first")
        self.assertTrue(result.automatic_qa_pass,result.attempts)
        self.assertEqual(calls,[(42,True)])

    def test_invalid_source_cut_still_stops_before_model(self):
        _,calls=self.exercise("first",first_cut_bad=True)
        self.assertEqual(calls,[])

    def test_caller_parameter_cannot_enable_recovery(self):
        result,calls=self.exercise("prompt",spoof_flag=True)
        self.assertTrue(result.automatic_qa_pass,result.attempts)
        self.assertEqual(calls,[(42,True),(43,True)])

    def test_exact_donor_duration_failure_stays_terminal(self):
        for enabled in (False,True):
            with self.subTest(enabled=enabled):
                result,calls=self.exercise("exact_duration",enabled=enabled)
                self.assertFalse(result.automatic_qa_pass,result.attempts)
                self.assertEqual(calls,[(42,True)])
                self.assertEqual(result.attempts[0]["failure_reason"],"transplant_duration_mismatch")

    def test_opt_in_exact_donor_used_at_most_once_and_returns_to_literal(self):
        result,calls=self.exercise("sticky",enabled=True)
        self.assertTrue(result.automatic_qa_pass,result.attempts)
        self.assertEqual(calls,[(42,True),(43,False),(44,True)])
        self.assertEqual(result.attempts[1]["failure_reason"],"http_timeout")

    def test_opt_in_allows_exact_donor_after_text_failure(self):
        for scenario in ("fallback","text_qa"):
            with self.subTest(scenario=scenario):
                result,calls=self.exercise(scenario,enabled=True)
                self.assertTrue(result.automatic_qa_pass,result.attempts)
                self.assertEqual(calls,[(42,True),(43,False)])

    def test_opt_in_speaker_failure_keeps_literal(self):
        result,calls=self.exercise("speaker",enabled=True)
        self.assertTrue(result.automatic_qa_pass,result.attempts)
        self.assertEqual(calls,[(42,True),(43,True)])

    def test_opt_in_unfit_local_donor_can_retry_without_widening(self):
        result,calls=self.exercise("duration",enabled=True)
        self.assertTrue(result.automatic_qa_pass,result.attempts)
        self.assertEqual(calls,[(42,True),(43,False)])
        self.assertEqual(result.attempts[0]["failure_reason"],"transplant_generation_mismatch")

    def test_opt_in_valid_anchored_donor_still_works(self):
        result,calls=self.exercise("anchored",enabled=True)
        self.assertTrue(result.automatic_qa_pass,result.attempts)
        self.assertEqual(calls,[(42,True)])
        self.assertEqual(result.attempts[0]["splice"]["donor_alignment"],"unique_anchored_word")


    def test_new_seed_after_exact_donor_fit_rejected_preserves_legacy_success_and_bed(self):
        # Same fixture, request and first generated candidate: old route stops.
        before,calls0=self.exercise("fit_retry",use_bed=True)
        after,calls1=self.exercise("fit_retry",fit_retry=True,use_bed=True)
        self.assertFalse(before.automatic_qa_pass)
        self.assertIsNone(before.output_path)
        self.assertEqual(calls0,[(42,True)])
        self.assertEqual(before.reason,"transplant_duration_mismatch")
        self.assertTrue(after.automatic_qa_pass,after.attempts)
        self.assertEqual(calls1,[(42,True),(43,True)])
        self.assertEqual(after.attempts[0]["failure_reason"],before.reason)
        self.assertEqual(after.attempts[0]["retry_policy"],"one_new_seed_after_exact_donor_fit_rejected")
        self.assertFalse(after.attempts[0]["selected"])
        self.assertTrue(after.attempts[1]["retry_after_exact_donor_fit"])
        self.assertEqual({k:v for k,v in after.attempts[0]["generation_plan"].items() if k!="seed"},
                         {k:v for k,v in after.attempts[1]["generation_plan"].items() if k!="seed"})

    def test_fit_retry_preserves_verbatim_plan_after_prior_wrong_word_retry(self):
        result,calls=self.exercise("fit_retry_after_prompt",enabled=True,fit_retry=True,max_attempts=3)
        self.assertTrue(result.automatic_qa_pass,result.attempts)
        self.assertEqual(calls,[(42,True),(43,False),(44,False)])
        self.assertEqual(result.attempts[0]["failure_reason"],"transplant_generation_mismatch")
        self.assertEqual(result.attempts[1]["failure_reason"],"transplant_duration_mismatch")
        self.assertTrue(result.attempts[2]["retry_after_exact_donor_fit"])
        first,second,third=[{k:v for k,v in a["generation_plan"].items() if k!="seed"} for a in result.attempts]
        self.assertNotEqual(first,second)
        self.assertEqual(second,third)

    def test_fit_retry_opt_in_first_success_and_no_caller_override(self):
        baseline,baseline_calls=self.exercise("first",use_bed=True)
        first,calls=self.exercise("first",fit_retry=True,use_bed=True)
        self.assertTrue(baseline.automatic_qa_pass)
        self.assertTrue(first.automatic_qa_pass)
        self.assertEqual(calls,baseline_calls)
        self.assertEqual(calls,[(42,True)])
        self.assertEqual(first.attempts[0]["splice"]["candidate_sha256"],
                         baseline.attempts[0]["splice"]["candidate_sha256"])
        self.assertEqual(first.attempts[0]["remix"]["mix_sha256"],
                         baseline.attempts[0]["remix"]["mix_sha256"])
        spoof,calls=self.exercise("fit_retry",spoof_fit=True)
        self.assertFalse(spoof.automatic_qa_pass)
        self.assertEqual(calls,[(42,True)])

    def test_fit_retry_is_bounded_and_no_unspent_seed_no_retry(self):
        for n,count in ((1,1),(2,2),(3,2)):
            result,calls=self.exercise("exact_duration",fit_retry=True,max_attempts=n)
            self.assertEqual(len(calls),count)
            self.assertFalse(result.automatic_qa_pass)
            self.assertIsNone(result.output_path)
            self.assertEqual(result.reason,"transplant_duration_mismatch")

    def test_fit_retry_never_retries_unmarked_duration_or_source_failure(self):
        # The marker originates in the actual transplantation fit branch;
        # a generic same-code duration error is not permission to retry.
        with patch("auk_reliability.worker.localized_transplant",side_effect=EditorError(
                "transplant_duration_mismatch","Donor patch not frame exact")):
            result,calls=self.exercise("first",fit_retry=True)
        self.assertFalse(result.automatic_qa_pass)
        self.assertEqual(calls,[(42,True)])
        result,calls=self.exercise("first",fit_retry=True,source_bad=True)
        self.assertEqual(result.reason,"transplant_span_ambiguous")
        self.assertEqual(calls,[(42,True)])
        _,calls=self.exercise("first",fit_retry=True,first_cut_bad=True)
        self.assertEqual(calls,[])

    def test_fit_retry_never_returns_wrong_word_or_bad_speaker(self):
        for scenario in ("fit_retry_bad_text","fit_retry_bad_speaker","fit_retry_variant"):
            with self.subTest(scenario=scenario):
                result,calls=self.exercise(scenario,fit_retry=True,max_attempts=2)
                self.assertFalse(result.automatic_qa_pass)
                self.assertIsNone(result.output_path)
                self.assertEqual(calls,[(42,True),(43,True)])
                self.assertEqual(result.reason,"qa_failed")

    def test_fit_retry_stops_if_original_bed_changed(self):
        result,calls=self.exercise("fit_retry",fit_retry=True,use_bed=True,mutate_bed=True)
        self.assertEqual(result.reason,"fit_retry_input_changed")
        self.assertFalse(result.automatic_qa_pass)
        self.assertIsNone(result.output_path)
        self.assertEqual(calls,[(42,True)])
        result,calls=self.exercise("fit_retry",fit_retry=True,use_bed=True,mutate_bed="during_mix")
        self.assertEqual(result.reason,"fit_retry_input_changed")
        self.assertFalse(result.automatic_qa_pass)
        self.assertIsNone(result.output_path)
        self.assertEqual(calls,[(42,True),(43,True)])


if __name__=="__main__":unittest.main()
