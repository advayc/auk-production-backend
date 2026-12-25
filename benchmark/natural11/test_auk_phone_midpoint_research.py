import copy
import unittest
import numpy as np
from auk_phone_midpoint_research import derive_phone_midpoint,splice_phone_midpoint

def runs():
    return [dict(phone=p,frame_start=j,frame_end=j) for p,j in [('ɹ',220),('æ',225),('n',228),('d',229),('h',232)]]

def derive(q,**kwargs):return derive_phone_midpoint(q,1,['æ','n','d'],'ɹ','h',kwargs.get('frames',130560))

class PhoneMidpointTests(unittest.TestCase):
    def test_registered_midpoint_and_internal_overlap(self):self.assertEqual(derive(runs()),(107100,110940))
    def test_invalid_labels_adjacent_overlap_order_duplicate_and_seam(self):
        for mutate in (lambda q:q[2].update(phone='m'),lambda q:q[0].update(frame_end=225),lambda q:q[4].update(frame_start=230,frame_end=230),lambda q:q[0].update(frame_start=220.0),lambda q:q[2].update(frame_end=240),lambda q:q.extend(copy.deepcopy(q)),lambda q:q[0].update(frame_end=224)):
            q=runs();mutate(q)
            with self.subTest(q=q),self.assertRaises(ValueError):derive(q)
    def test_boundary_and_unsupported_index(self):
        with self.assertRaises(ValueError):derive(runs(),frames=109000)
        with self.assertRaises(ValueError):derive_phone_midpoint(runs(),0,['æ','n','d'],'ɹ','h',130560)
    def test_pcm_and_protected_support(self):
        x=(2000*np.sin(np.arange(132000)*.03)).astype(np.int16);d=(2000*np.sin(np.arange(130560)*.04)).astype(np.int16)
        y,p=splice_phone_midpoint(x,d,(88560,126480),(107280,113520),derive(runs()))
        self.assertEqual(len(y),len(x));self.assertTrue(np.array_equal(y[:88560],x[:88560]));self.assertTrue(np.array_equal(y[126480:],x[126480:]));self.assertEqual(p['flank_render_samples'],[20282,14086])
        with self.assertRaises(ValueError):splice_phone_midpoint(x.astype(np.uint16),d,(88560,126480),(107280,113520),(107100,110940))
        with self.assertRaises(ValueError):splice_phone_midpoint(x,d,(88560,126480),(107280,113520),(0,100))
