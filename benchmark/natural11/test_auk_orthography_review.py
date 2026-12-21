import unittest
import numpy as np
from auk_anchored_wsola import fit_wsola
from auk_orthography_review import (h07_transcript_view,h07_case_view,
                                    h06_aux_transcript_view,H07_SOURCE,H07_VOICE_PCM)


class TestOrthography(unittest.TestCase):
    def obs(self,text):
        return {'text':text,'words':[{'word':s,'start':i,'end':i+1}
                                     for i,s in enumerate(text.split())]}

    def test_approved_prefix_only(self):
        r=h07_transcript_view(self.obs('when the sun light strikes rain drops in the air they act as one prism and form a rainbow'))
        self.assertEqual(r['text'],'when the sunlight strikes raindrops in the air they act as one prism and form a rainbow')
        self.assertEqual((r['words'][2]['start'],r['words'][2]['end']),(2,4))
        self.assertEqual((r['words'][11]['word'],r['words'][15]['word']),('one','a'))

    def test_no_other_edit_relabeling(self):
        r=self.obs('when the sun light strikes rain drops in the air they act as one prism and form one rainbow')
        self.assertTrue(h07_transcript_view(r)['text'].endswith('form one rainbow'))
        altered=self.obs('when the sun light hits rain drops in the air they act as one prism and form a rainbow')
        self.assertIs(h07_transcript_view(altered),altered)

    def test_guard_frozen_hash_positions(self):
        p='When the sun light strikes rain drops in the air. They act as '
        c={'id':'H07','source_sha256':H07_SOURCE,'files':{'voice':{'sha256':'independently-verified-in-fixture-report'}},
           'source_token_index_0based':13,'context_token_range_0based':[11,16],
           'source_transcript':p+'a prism and form a rainbow.',
           'expected_transcript':p+'one prism and form a rainbow.'}
        self.assertEqual(h07_case_view(c,H07_VOICE_PCM)['source_token_index_0based'],11)
        self.assertEqual(h07_case_view(c,H07_VOICE_PCM)['context_token_range_0based'],[9,14])
        self.assertEqual(c['source_token_index_0based'],13)
        with self.assertRaises(ValueError):
            h07_case_view({**c,'expected_transcript':p+'one prism and form one rainbow.'},H07_VOICE_PCM)
        with self.assertRaises(ValueError):
            h07_case_view({**c,'source_sha256':'wrong'},H07_VOICE_PCM)
        with self.assertRaises(ValueError):
            h07_case_view(c,'wrong PCM')

    def test_aux_exact_full_transcript(self):
        self.assertEqual(h06_aux_transcript_view(self.obs('As a school teacher he was an excellent coach.'))['text'],
                         'as a schoolteacher he was an excellent coach')
        changed=self.obs('As a school teacher she was an excellent coach.')
        self.assertIs(h06_aux_transcript_view(changed),changed)

class TestWiderTempo(unittest.TestCase):
    def test_opt_in_only_and_exact_frames(self):
        vals=np.sin(np.arange(7776)*2*np.pi/121)*1000
        with self.assertRaises(ValueError):
            fit_wsola(vals,10000)
        out=fit_wsola(vals,10000,research_wider_ratio=True)
        self.assertEqual(len(out),10000)
        self.assertTrue(np.isfinite(out).all())
        with self.assertRaises(ValueError):
            fit_wsola(vals,11000,research_wider_ratio=True)
