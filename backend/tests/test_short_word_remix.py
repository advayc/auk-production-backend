"""CPU contract tests for short-word replacement and exact aligned-bed remix."""
from pathlib import Path
import array
import base64
import tempfile
import unittest
import wave

from auk_reliability.core import EditorError, Limits
from auk_reliability.phrase import phrase_spans
from auk_reliability.policy import plan_request
from auk_reliability.qa import SemanticQAGate
from auk_reliability.remix import remix_aligned_bed
from auk_reliability.transplant import _read_mono, _write_mono
from auk_reliability.worker import ReliabilityWorker


class ShortWordTests(unittest.TestCase):
    def test_word_boundaries(self):
        self.assertEqual(phrase_spans("a cat and candy", "a"), [(0, 1)])
        self.assertEqual(len(phrase_spans("the theater the", "the")), 2)
        self.assertEqual(phrase_spans("don't don", "don"), [(6, 9)])
        self.assertEqual(phrase_spans("in training", "in"), [(0, 2)])
        self.assertEqual(len(phrase_spans("a a a", "a a")), 2)

    def test_short_word_plan_ignores_substrings(self):
        p = dict(rights_confirmed=True, source_text="a cat and candy",
                 segment_text="a cat", edited_segment_text="the cat",
                 original_text="a", replacement_text="the")
        out = plan_request("transcript_editor", "replace", p, 2., Limits())
        self.assertEqual(out["expected_transcript"], "the cat")

    def test_repeated_short_word_uses_context_and_exact_donor_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dry, donor, bed = (root / f"{x}.wav" for x in ("dry", "donor", "bed"))
            _write_mono(dry, [3000, -3000] * 36000)
            _write_mono(donor, [4500, -4500] * 36000)
            _write_mono(bed, [120, 130, 140] * 24000)
            source_words = [
                dict(word=w, start=a, end=b) for w, a, b in
                (("the", .1, .22), ("orange", .32, .75), ("and", .95, 1.15),
                 ("the", 1.35, 1.48), ("pear", 1.62, 2.02))
            ]
            edited_words = [dict(w) for w in source_words]
            edited_words[3]["word"] = "a"
            def asr(path):
                if path.name == "input.wav":
                    ws = source_words[3:]
                elif path.name == "normalized-source.wav" or path.parent.name == "attempt-01":
                    ws = source_words
                else:
                    ws = edited_words
                return dict(words=ws, text=" ".join(x["word"] for x in ws))
            calls = []
            class Adapter:
                def stop(self): pass
                def run(self, profile, path, plan):
                    calls.append(dict(plan))
                    return {"audio": base64.b64encode(donor.read_bytes()).decode()}, {}
            worker = ReliabilityWorker(Adapter(), root / "runs", max_attempts=2,
                                        experimental_short_word_recovery=True,
                                        semantic_gate=SemanticQAGate(asr, lambda *_: .95))
            try:
                result = worker.edit_audio(dry, "transcript_editor", "replace",
                    dict(rights_confirmed=True, alignment_verified=True,
                         source_text="the orange and the pear", segment_text="the pear",
                         edited_segment_text="a pear", original_text="the", replacement_text="a",
                         segment_start_seconds=1.3, segment_end_seconds=2.3,
                         background_bed_path=str(bed)))
            finally:
                worker.close()
            self.assertTrue(result.automatic_qa_pass, result.attempts)
            self.assertEqual(result.attempts[0]["failure_reason"], "transplant_generation_mismatch")
            self.assertIn("the pear", calls[0]["instruction"])
            self.assertIn("same voice", calls[1]["instruction"])
            self.assertEqual(calls[1]["expected_transcript"], "the orange and a pear")
            self.assertEqual(Path(result.output_path).name, "remixed.wav")
            final = _read_mono(Path(result.output_path))
            exact_bed = _read_mono(bed)
            dry_edit = _read_mono(Path(result.output_path).with_name("spliced.wav"))
            self.assertEqual([x-y for x,y in zip(final,dry_edit)], exact_bed.tolist())
            self.assertIsNone(result.semantic_success)

    def test_exact_bed_and_unchanged_outside(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dry, edit, bed, out = (root / f"{x}.wav" for x in ("dry", "edit", "bed", "out"))
            original = [7] * 12
            changed = [7] * 3 + [11] * 5 + [7] * 4
            background = [i * (-1) ** i for i in range(12)]
            for path, signal in ((dry, original), (edit, changed), (bed, background)):
                _write_mono(path, signal)
            result = remix_aligned_bed(dry, edit, bed, out, 3/24000, 8/24000)
            self.assertEqual(_read_mono(out).tolist(), [x+y for x,y in zip(changed,background)])
            self.assertTrue(result["dry_voice_outside_interval_exact"])
            with self.assertRaisesRegex(EditorError, "outside the verified"):
                remix_aligned_bed(dry, edit, bed, out, 4/24000, 8/24000)
            for path, signal in ((edit, [7]*3+[32767]*5+[7]*4), (bed, [1]*12)):
                _write_mono(path, signal)
            with self.assertRaisesRegex(EditorError, "would clip"):
                remix_aligned_bed(dry, edit, bed, out, 3/24000, 8/24000)


if __name__ == "__main__":
    unittest.main()
