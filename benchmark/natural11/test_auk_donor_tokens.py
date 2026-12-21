import unittest
from auk_donor_tokens import exact_context_guard


class DonorTokensTest(unittest.TestCase):
    def check_tokens(self, observed, inner='war and heavy', expected='foretell war and heavy rain'):
        return exact_context_guard(expected.split(), observed.split(), inner.split())

    def test_discarded_outer_token_can_have_local_mismatch(self):
        self.assertEqual(self.check_tokens('for tell war and heavy rain'), 'war and heavy rain'.split())

    def test_no_relaxation_inside_splice_or_both_edges(self):
        for bad in ('for sale war and heavy snow', 'for tell war or heavy rain',
                    'for tell war and heavy rain again', 'for tell war and heavy rain war and heavy'):
            with self.subTest(bad=bad):
                self.assertFalse(self.check_tokens(bad))

    def test_no_split_inside_splice(self):
        self.assertFalse(self.check_tokens('foretell w ar and heavy rain'))
        self.assertFalse(self.check_tokens('foretell war an d heavy rain'))

    def test_discarded_tail_can_split(self):
        self.assertEqual(self.check_tokens('foretell war and heavy rain drops', expected='foretell war and heavy raindrops'), 'foretell war and heavy'.split())
