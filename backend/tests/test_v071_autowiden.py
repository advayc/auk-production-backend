import unittest, tempfile, wave, array, math
from pathlib import Path
from auk_reliability.transplant import localized_transplant
from auk_reliability.core import EditorError

def tone(path, seconds, freq_step=.057, amp=6000):
    a=array.array('h',(int(amp*math.sin(i*freq_step)) for i in range(round(seconds*24000))))
    with wave.open(str(path),'wb') as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(24000);f.writeframes(a.tobytes())
    return path

def words_obs(text, entries):
    return {'text':text,'words':[{'word':w,'start':a,'end':b} for w,a,b in entries]}

def _frames(path):
    with wave.open(str(path)) as w:
        return w.getnframes(), w.readframes(w.getnframes())

class AutoWidenReplaceTests(unittest.TestCase):
    """v0.7.1 (2026-12-04, owner-approved after the engineer's small-word
    report): when the donor cannot fit the requested interval, the replace fit
    is retried with the interval grown outward up to auto_widen_seconds per
    side before failing closed. Only room tone outside the requested interval
    is regenerated - neighbor-word ASR bounds remain the hard guard, the text
    never changes, duration stays frame-exact, and the splice record reports
    the effective interval for listening review. Default is unchanged (off)."""
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.src=tone(self.root/'asrc.wav',3.0)
        self.gen=tone(self.root/'agen.wav',3.0,freq_step=.091)
    def tearDown(self):self.temp.cleanup()
    def _run(self, start, end, src_words, src_text, edited_text, gen_words, **kw):
        def tx(path):
            name=Path(path).name
            if name==Path(self.src).name: return words_obs(src_text,src_words)
            return words_obs(edited_text,gen_words)
        out=self.root/'aout.wav'
        return localized_transplant(self.src,self.gen,tx,start,end,src_text,edited_text,out,**kw), out

    SRC_W=[('the',.59,1.07),('better',1.39,1.75),('team',1.79,2.05),('on',2.09,2.41)]
    SRC_T='the better team on'
    EDIT_T='the stronger team on'
    # Donor 'stronger' is 0.70s; the tight 'better' interval offers a 0.36s cut.
    # The room tone between the neighbors ('the' ends 1.07, 'team' starts 1.79)
    # allows a 0.72s cut, so widening 0.5s per side fits.
    GEN_W=[('the',.70,1.10),('stronger',1.30,2.00),('team',2.40,2.66),('on',2.70,3.00)]

    def test_widen_rescues_donor_that_needs_neighbor_room(self):
        info,out=self._run(1.39,1.75,self.SRC_W,self.SRC_T,self.EDIT_T,self.GEN_W,
                           auto_widen_seconds=1.0)
        self.assertEqual(info['span_strategy'],'changed_only')
        note=info['interval_auto_widened']
        self.assertEqual(note['cap_seconds_per_side'],1.0)
        self.assertEqual(note['widened_seconds_per_side'],0.5)
        self.assertEqual(note['effective_interval_seconds'],[0.89,2.25])
        cut0,cut1=info['source_cut_seconds']
        # The cut grows into room tone only: never past the neighbor words.
        self.assertGreaterEqual(cut0,1.07);self.assertLessEqual(cut1,1.79)
        sn,sb=_frames(self.src); on,ob=_frames(out)
        self.assertEqual(on,sn)  # fixed duration
        self.assertEqual(ob[:round(cut0*24000)*2],sb[:round(cut0*24000)*2])  # head byte-exact
        self.assertEqual(ob[round(cut1*24000)*2:],sb[round(cut1*24000)*2:])  # tail byte-exact
        self.assertTrue(info['duration_preserved'])
        self.assertIn('EFFECTIVE auto-widened interval',info['outside_pcm'])

    def test_default_off_keeps_fail_closed(self):
        with self.assertRaises(EditorError) as ctx:
            self._run(1.39,1.75,self.SRC_W,self.SRC_T,self.EDIT_T,self.GEN_W)
        self.assertEqual(ctx.exception.code,'transplant_duration_mismatch')
        self.assertNotIn('auto-widen',str(ctx.exception))

    def test_cap_respected_still_fails_closed(self):
        # Donor 'stronger' is 0.90s; even the full room between the neighbors
        # (0.72s) cannot hold it, so no widen amount inside the cap may fit.
        gen_w=[('the',.70,1.10),('stronger',1.30,2.20),('team',2.50,2.76),('on',2.80,3.00)]
        with self.assertRaises(EditorError) as ctx:
            self._run(1.39,1.75,self.SRC_W,self.SRC_T,self.EDIT_T,gen_w,
                      auto_widen_seconds=1.0)
        self.assertEqual(ctx.exception.code,'transplant_duration_mismatch')
        self.assertIn('auto-widen',str(ctx.exception))

    def test_widening_refuses_new_neighbor_words_outside_original_interval(self):
        # "stronger" alone cannot fit. "stronger team" would fit after widening,
        # but the original selection did not authorize replacing "team" audio.
        src = [('the',.59,1.36),*self.SRC_W[1:]]
        gen = [('the',.90,1.28),('stronger',1.32,1.86),('team',1.90,2.00),('on',2.14,2.50)]
        with self.assertRaises(EditorError) as ctx:
            self._run(1.34,1.75,src,self.SRC_T,self.EDIT_T,gen,
                      auto_widen_seconds=1.0)
        self.assertEqual(ctx.exception.code,'transplant_duration_mismatch')
        info,_ = self._run(1.34,2.05,src,self.SRC_T,self.EDIT_T,gen,
                           auto_widen_seconds=1.0)
        self.assertEqual(info['regenerated_neighbor_words'], 'team')

    def test_huge_cap_never_crosses_neighbor_words(self):
        # A cap far larger than the available room still clamps the cut at the
        # neighbor-word bounds and fits with the smallest sufficient widen.
        info,out=self._run(1.39,1.75,self.SRC_W,self.SRC_T,self.EDIT_T,self.GEN_W,
                           auto_widen_seconds=10.0)
        cut0,cut1=info['source_cut_seconds']
        self.assertGreaterEqual(cut0,1.07);self.assertLessEqual(cut1,1.79)
        self.assertEqual(info['interval_auto_widened']['widened_seconds_per_side'],0.5)

class AutoWidenInsertTests(unittest.TestCase):
    """Insertions: the interval may widen up to the cap per side, but the gap
    between the kept neighbor words remains the hard guard."""
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.src=tone(self.root/'isrc.wav',3.0)
        self.gen=tone(self.root/'igen.wav',3.0,freq_step=.091)
    def tearDown(self):self.temp.cleanup()
    def _run(self, start, end, **kw):
        src_w=[('the',.50,1.00),('team',2.00,2.50)]
        gen_w=[('the',.60,1.00),('really',1.20,1.80),('team',2.20,2.70)]
        def tx(path):
            name=Path(path).name
            if name==Path(self.src).name: return words_obs('the team',src_w)
            return words_obs('the really team',gen_w)
        out=self.root/'iout.wav'
        return localized_transplant(self.src,self.gen,tx,start,end,'the team','the really team',out,**kw), out

    def test_insert_uses_widened_room(self):
        # The requested interval [1.60, 2.50] clips the gap (1.00-2.00): the
        # centered 0.78s patch would cross 'team'. Widening 1.0s per side lets
        # the patch sit centered in the gap, all of it room tone.
        info,out=self._run(1.60,2.50,auto_widen_seconds=1.0)
        self.assertEqual(info['span_strategy'],'insertion')
        note=info['interval_auto_widened']
        self.assertAlmostEqual(note['widened_seconds_per_side'],0.49,places=2)
        cut0,cut1=info['source_cut_seconds']
        self.assertGreaterEqual(cut0,1.00);self.assertLessEqual(cut1,2.00)
        sn,sb=_frames(self.src); on,ob=_frames(out)
        self.assertEqual(on,sn)
        # +/-1 frame tolerance: source_cut_seconds is rounded to 3 decimals;
        # the splice itself asserts byte-exactness at the true frame boundary.
        self.assertEqual(ob[:(round(cut0*24000)-1)*2],sb[:(round(cut0*24000)-1)*2])
        self.assertEqual(ob[(round(cut1*24000)+1)*2:],sb[(round(cut1*24000)+1)*2:])

    def test_insert_keeps_original_placement_when_it_fits(self):
        strict, path = self._run(1.20,2.10)
        strict_bytes = path.read_bytes()
        widened, path = self._run(1.20,2.10,auto_widen_seconds=1.0)
        self.assertEqual(strict['source_cut_seconds'], widened['source_cut_seconds'])
        self.assertEqual(strict_bytes, path.read_bytes())
        self.assertNotIn('interval_auto_widened', widened)

    def test_insert_default_off_fails_closed(self):
        with self.assertRaises(EditorError) as ctx:
            self._run(1.60,2.50)
        self.assertEqual(ctx.exception.code,'transplant_duration_mismatch')

    def test_insert_never_crosses_the_gap(self):
        # The patch is longer than the whole gap: no cap may let it through.
        def tx(path):
            name=Path(path).name
            if name==Path(self.src).name:
                return words_obs('the team',[('the',.50,1.00),('team',2.00,2.50)])
            return words_obs('the really team',[('the',.60,1.00),('really',1.20,2.40),('team',2.60,3.00)])
        out=self.root/'iout2.wav'
        with self.assertRaises(EditorError) as ctx:
            localized_transplant(self.src,self.gen,tx,1.60,2.50,'the team','the really team',out,
                                 auto_widen_seconds=10.0)
        self.assertEqual(ctx.exception.code,'transplant_duration_mismatch')

if __name__ == '__main__':
    unittest.main()
