import json,hashlib,tempfile,unittest
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from auk_native_word_reallocation import allocate_flanks,splice_native_word,replay
from auk_reliability.qa import SemanticQAGate


def timed(tokens,durations):
    out=[];t=.2
    for w,d in zip(tokens,durations):
        out.append({"word":w,"start":t,"end":t+d,"probability":.99});t+=d
    return {"text":" ".join(tokens),"words":out}


class NativeWordTest(unittest.TestCase):
    def setUp(self):
        self.old="act as a prism and".split()
        self.new="act as one prism and".split()
        self.c={"source_transcript":" ".join(self.old),"expected_transcript":" ".join(self.new),"source_token_index_0based":2,
            "context_token_range_0based":[0,5],"old":"a","new":"one","old_word_count":1,"occurrence_1based":1,
            "prev_word":"as","next_word":"prism","review_context":" ".join(self.old),"replacement_context":" ".join(self.new)}
        self.s=timed(self.old,[.28,.14,.08,.38,.26])
        self.d=timed(self.new,[.6,.2,.2,.5,.26])
        self.v=np.zeros(45000,dtype=np.int32);self.z=np.full(60000,200,dtype=np.int32)

    def test_mathematical_budget(self):
        a=allocate_flanks(10080,15360,1920,4800)
        self.assertEqual(a["net_flank_budgets"],[8939,13621])
        self.assertEqual(a["flank_render_samples"],[9083,13765])
        self.assertEqual(sum(a["flank_render_samples"])+4800-288,27360)
        self.assertTrue(all(.85<=x<=1.15 for x in a["net_flank_ratios"]+a["actual_flank_fit_ratios"]))

    def test_shorter_word_budget_and_native_duration(self):
        q=allocate_flanks(18720,12960,6240,5760)
        self.assertEqual(q["native_target_word_frames"],5760)
        self.assertEqual(sum(q["flank_render_samples"])+5760-288,37920)
        self.assertTrue(all(.85<=x<=1.15 for x in q["net_flank_ratios"]+q["actual_flank_fit_ratios"]))
        old="foretell war or heavy rain".split();new="foretell war and heavy rain".split()
        c={**self.c,"source_transcript":" ".join(old),"expected_transcript":" ".join(new),
           "old":"or","new":"and","prev_word":"war","next_word":"heavy",
           "review_context":" ".join(old),"replacement_context":" ".join(new)}
        ed,p=splice_native_word(np.zeros(60000,dtype=np.int32),self.z,c,timed(old,[.48,.30,.26,.22,.32]),timed(new,[.48,.30,.24,.22,.32]))
        lo,hi=p["outer_source_samples"];ln,_=p["net_flank_budgets"]
        self.assertEqual(hi-lo,37920)
        self.assertTrue(np.all(ed[lo+ln+144:lo+ln+5760-144]==200))
        self.assertTrue(np.all(ed[:lo]==0));self.assertTrue(np.all(ed[hi:]==0))

    def test_impossible_budgets(self):
        for args in ((10080,15360,1920,9600),(10080,15360,1920,1920),(1000,19000,1920,2040),(10080,15360,1920,30000),(10080,15360,1920,4800.0)):
            with self.subTest(args=args),self.assertRaises(ValueError):allocate_flanks(*args)

    def test_one_fixed_allocation_native_interior_seam_endpoints_and_outside(self):
        ed,p=splice_native_word(self.v,self.z,self.c,self.s,self.d)
        ol,oh=p["outer_source_samples"];ln,_=p["net_flank_budgets"]
        self.assertEqual(oh-ol,27360);self.assertEqual(len(ed),len(self.v))
        self.assertTrue(np.array_equal(ed[:ol],self.v[:ol]))
        self.assertTrue(np.array_equal(ed[oh:],self.v[oh:]))
        self.assertEqual(ed[ol],0);self.assertEqual(ed[oh-1],0)
        self.assertEqual(ed[ol+ln],0);self.assertEqual(ed[ol+ln+143],200)
        self.assertTrue(np.all(ed[ol+ln+144:ol+ln+4800-144]==200))
        self.assertEqual(ed[ol+ln+4800-144],200);self.assertEqual(ed[ol+ln+4800-1],0)
        repeat,q=splice_native_word(self.v,self.z,self.c,self.s,self.d)
        self.assertTrue(np.array_equal(ed,repeat));self.assertEqual(p,q);self.assertEqual(p["gain"],1.)

    def test_invalid_donor_context_and_unsplit_timestamps_fail(self):
        wrong=timed("act as a prism and".split(),[.6,.2,.2,.5,.26])
        with self.assertRaisesRegex(ValueError,"Donor whole"):splice_native_word(self.v,self.z,self.c,self.s,wrong)
        mix=timed(self.new,[.6,.2,.2,.5,.26]);mix["words"][1]["word"]="as one";del mix["words"][2]
        with self.assertRaisesRegex(ValueError,"interpolated"):splice_native_word(self.v,self.z,self.c,self.s,mix)

    def test_invalid_outer_overlap_and_outside(self):
        for end in (self.d["words"][1]["end"]+.01,10):
            bad=timed(self.new,[.6,.2,.2,.5,.26]);bad["words"][1]["end"]=end
            with self.assertRaises(ValueError):splice_native_word(self.v,self.z,self.c,self.s,bad)
        bad=timed(self.old,[.28,.14,.08,.38,.26]);bad["words"][0]["end"]+=.01
        with self.assertRaisesRegex(ValueError,"Overlapping"):splice_native_word(self.v,self.z,self.c,bad,self.d)
        with self.assertRaisesRegex(ValueError,"two pre-registered"):
            splice_native_word(self.v,self.z,{**self.c,"context_token_range_0based":[1,4]},self.s,self.d)

    def test_synthetic_replay_exact_bed_and_final_gate(self):
        # Real PCM/remix/MP3 controls, mock ASR/speaker only; no real speech score.
        with tempfile.TemporaryDirectory() as root:
            b=Path(root);fixtures=b/"fixtures";fixtures.mkdir()
            voice=self.v.astype(np.int16);bed=np.full(len(voice),100,dtype=np.int16)
            donor=b/"donor.wav";wavfile.write(donor,24000,self.z.astype(np.int16))
            paths={}
            for name,data in (("voice",voice),("bed",bed),("original_mix",voice+bed)):
                path=fixtures/(name+".wav");wavfile.write(path,24000,data)
                paths[name]={"path":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
            case={**self.c,"id":"T01","frames":len(voice),"files":paths}
            m=fixtures/"natural11.json";m.write_text(json.dumps({"suite":"synthetic_test","cases":[case]}))
            digest=hashlib.sha256(m.read_bytes()).hexdigest()
            ds={"T01":{"path":str(donor),"sha256":hashlib.sha256(donor.read_bytes()).hexdigest()}}
            def oracle(path):
                return self.s if Path(path).name in ("voice.wav","untouched-decoded.wav") else self.d
            good=replay(fixtures,b/"good",["T01"],digest,SemanticQAGate(oracle,lambda *_:1.),ds)["cases"][0]
            self.assertTrue(good["technical_pass"],good.get("reason"))
            self.assertTrue(all(good["integrity"].values()))
            _,dry=wavfile.read(b/"good/T01/dry.wav");_,mixed=wavfile.read(b/"good/T01/mix.wav")
            self.assertTrue(np.array_equal(mixed.astype(np.int32)-dry.astype(np.int32),bed))
            def wrong(path):
                return self.s if Path(path).name=="candidate-decoded.wav" else oracle(path)
            bad=replay(fixtures,b/"bad",["T01"],digest,SemanticQAGate(wrong,lambda *_:1.),ds)["cases"][0]
            self.assertFalse(bad["technical_pass"])
            self.assertFalse(bad["decoded_raw_exact"])
            self.assertTrue(all(bad["integrity"].values()))

    def test_replay_refuses_relaxed_or_unscoped_orthography(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);m=base/"natural11.json";m.write_text(json.dumps({"suite":"historical11","cases":[{"id":"H01"}]}))
            digest=hashlib.sha256(m.read_bytes()).hexdigest()
            gate=SemanticQAGate(lambda _: {},lambda *_:1,speaker_threshold=.74)
            with self.assertRaisesRegex(ValueError,"unchanged"):replay(base,base/"out",["H01"],digest,gate,{"H01":{}})
            gate=SemanticQAGate(lambda _: {},lambda *_:1)
            with self.assertRaisesRegex(ValueError,"limited"):replay(base,base/"out",["H01"],digest,gate,{"H01":{}},review_h07_orthography=True)
            self.assertFalse((base/"out").exists())

if __name__=="__main__":unittest.main()
