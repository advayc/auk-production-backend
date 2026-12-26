import tempfile
from pathlib import Path
import unittest

from auk_reliability.transplant import localized_transplant, _read_mono
from auk_reliability.core import EditorError
from test_transplant import tone, words_obs

SOURCE = 'this is a very common type of bow one showing mainly red and yellow with little or no green or blue'
EXPECTED = SOURCE.replace('red and yellow', 'red or yellow')
DONOR = 'this is a very common type of bow one showing mainly red or yellow one showing mainly red or blue'


class VerifiedLocalDonorTest(unittest.TestCase):
    def exercise(self, donor, enable=True):
        def obs(text):
            return words_obs(text, [(word, i*.18+.05, i*.18+.13) for i, word in enumerate(text.split())])
        with tempfile.TemporaryDirectory() as folder:
            source = tone(Path(folder)/'source.wav', 4.5)
            generation = tone(Path(folder)/'donor.wav', 4.5, freq_step=.091)
            out = Path(folder)/'out.wav'
            def asr(path):
                return obs(SOURCE if path == source else donor)
            start, end = 2.01, 2.58
            m = localized_transplant(source, generation, asr, start, end, SOURCE, EXPECTED, out,
                                     allow_local_donor=enable)
            a, b = _read_mono(source), _read_mono(out)
            # Immediate unchanged neighbors end before and start after these samples.
            lo, hi = int(2.11*24000), int(2.39*24000)
            self.assertEqual(len(a), len(b))
            self.assertEqual(a[:lo], b[:lo])
            self.assertEqual(a[hi:], b[hi:])
            self.assertNotEqual(a[lo:hi], b[lo:hi])
            self.assertEqual(m['regenerated_neighbor_words'], '')
            self.assertEqual(m['donor_alignment'], 'unique_anchored_word')

    def test_actual_n03_repeated_donor_matches_unique_local_anchors(self):
        self.exercise(DONOR)

    def test_wrong_duplicate_or_disabled_donor_fails_closed(self):
        for donor, enabled in ((DONOR.replace('red or yellow','red and yellow'), True),
                               (DONOR.replace('red or blue','red or yellow'), True),
                               (DONOR, False)):
            with self.subTest(donor=donor, enabled=enabled), self.assertRaises(EditorError) as err:
                self.exercise(donor, enabled)
            self.assertEqual(err.exception.code, 'transplant_generation_mismatch')
