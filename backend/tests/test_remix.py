import array
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from auk_reliability.core import EditorError
from auk_reliability.remix import remix_full_line
from auk_reliability.transplant import _read_mono, _write_mono


class RemixTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / 'out.wav'

    def mix(self, speech, bed, **kwargs):
        voice = self.root / 'voice.wav'
        background = self.root / 'bed.wav'
        _write_mono(voice, speech)
        _write_mono(background, bed)
        return remix_full_line(voice, background, self.output, **kwargs)

    def test_background_is_preserved_sample_for_sample(self):
        speech = [244, -317, 0, 971] * 3000
        bed = [-135, 761, 730, 202] * 3000
        meta = self.mix(speech, bed)
        actual = _read_mono(self.output)
        self.assertEqual([x-y for x,y in zip(actual, speech)], bed)
        self.assertEqual(meta['frames'], len(bed))

    def test_small_length_skew_keeps_background_duration(self):
        bed = [111] * 12000
        self.assertEqual(self.mix([200] * 11999, bed)['speech_adjustment_frames'], 1)
        self.assertEqual(_read_mono(self.output)[-1], 111)
        self.assertEqual(self.mix([200] * 12000 + [0], bed)['speech_adjustment_frames'], -1)
        self.assertEqual(len(_read_mono(self.output)), len(bed))

    def test_opt_in_fits_overlong_speech_without_truncating_its_tail(self):
        speech = [0] * 24000 + [8000] * 320
        bed = [100] * 24000
        meta = self.mix(speech, bed, fit_speech=True)
        voice = [x-y for x,y in zip(_read_mono(self.output), bed, strict=True)]
        self.assertTrue(meta['speech_rate_fit'])
        self.assertGreater(sum(abs(x)>3500 for x in voice[-350:]), 280)
        self.assertEqual(voice[:-400], [0] * (24000-400))

    def test_opt_in_refuses_overlong_speech_beyond_ratio_limit(self):
        with self.assertRaises(EditorError) as exc:
            self.mix([100] * 12000 + [5000] * 480, [50] * 12000, fit_speech=True)
        self.assertEqual(exc.exception.code,'remix_audible_tail')
        self.assertFalse(self.output.exists())

    def test_length_fit_corrects_four_frames_and_applies_only_speech_headroom(self):
        speech = [8000] * 24120
        bed = [500] * 24000
        samples = array.array('f', [1.0] * 24004)
        if sys.byteorder != 'little':
            samples.byteswap()
        with patch('auk_reliability.remix.command', return_value=samples.tobytes()):
            meta = self.mix(speech, bed, fit_speech=True)
        self.assertEqual(meta['background_gain'], 1.0)
        self.assertGreater(meta['speech_gain'], .98)
        self.assertLess(meta['speech_gain'], 1.0)
        self.assertEqual(_read_mono(self.output).tolist(), [32767] * 24000)

    def test_refuses_clipping_audible_tail_and_large_skew(self):
        for speech, bed, code in [([32767], [1], 'remix_clipping'),
                                  ([-32768], [-1], 'remix_clipping'),
                                  ([200, 100], [100], 'remix_audible_tail'),
                                  ([100] * 2000, [100], 'remix_duration_mismatch')]:
            with self.subTest(code=code), self.assertRaises(EditorError) as exc:
                self.mix(speech, bed)
            self.assertEqual(exc.exception.code, code)
            self.assertFalse(self.output.exists())
