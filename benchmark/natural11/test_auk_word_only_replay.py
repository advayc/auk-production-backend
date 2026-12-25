import unittest
import tempfile,json,hashlib
from pathlib import Path
from auk_reliability.qa import SemanticQAGate
import numpy as np
from auk_word_only_replay import replay, splice_word_only


def timed(tokens, durations=None):
    durations=durations or [0.16]*len(tokens);out=[];t=.2
    for word,d in zip(tokens,durations):
        out.append({"word":word,"start":t,"end":t+d,"probability":.99});t+=d
    return {"text":" ".join(tokens),"words":out}


class WordOnlyTest(unittest.TestCase):
    def setUp(self):
        self.old="we have the same desire".split()
        self.new="we have that same desire".split()
        self.c={"source_transcript":" ".join(self.old),"expected_transcript":" ".join(self.new),
             "source_token_index_0based":2,"context_token_range_0based":[0,5],"old":"the","new":"that",
             "old_word_count":1,"occurrence_1based":1,"prev_word":"have","next_word":"same",
             "review_context":" ".join(self.old),"replacement_context":" ".join(self.new)}
        self.v=np.zeros(30000,dtype=np.int32);self.d=np.full(30000,200,dtype=np.int32)

    def check(self,src=None,dst=None,case=None):
        return splice_word_only(self.v,self.d,case or self.c,src or timed(self.old),dst or timed(self.new))

    def test_equal_fixed_support(self):
        e,p=self.check();lo,hi=p["source_samples"];dl,dh=p["donor_samples"]
        self.assertEqual(hi-lo,3840);self.assertEqual(dh-dl,3840)
        self.assertEqual(p["fade_ms"],6);self.assertEqual(p["tempo_ratio"],1.)
        self.assertTrue(np.array_equal(e[:lo],self.v[:lo]))
        self.assertTrue(np.array_equal(e[hi:],self.v[hi:]))
        self.assertEqual(e[lo],0);self.assertEqual(e[hi-1],0);self.assertEqual(e[lo+144],200)

    def test_repeated_target_ordinal_not_first(self):
        a="we have the same desire and have the same goal".split()
        b=a.copy();b[7]="that"
        c={**self.c,"source_transcript":" ".join(a),"expected_transcript":" ".join(b),
           "source_token_index_0based":7,"context_token_range_0based":[5,10],"old_word_count":2,"occurrence_1based":2,
           "review_context":" ".join(a[5:10]),"replacement_context":" ".join(b[5:10])}
        self.v=np.zeros(50000,dtype=np.int32);self.d=np.full(50000,200,dtype=np.int32)
        e,p=self.check(timed(a),timed(b),c)
        self.assertEqual(p["source_token_index_0based"],7)
        self.assertTrue(np.array_equal(e[:p["source_samples"][0]],self.v[:p["source_samples"][0]]))
        with self.assertRaisesRegex(ValueError,"occurrence"):
            self.check(timed(a),timed(b),{**c,"occurrence_1based":1})

    def test_exact_local_context_and_source_boundary(self):
        a="he added we have the same desire".split();b=a.copy();b[4]="that"
        c={**self.c,"source_transcript":" ".join(a),"expected_transcript":" ".join(b),
           "source_token_index_0based":4,"context_token_range_0based":[2,7]}
        self.v=np.zeros(50000,dtype=np.int32)
        _,proof=self.check(timed(a),timed(b[2:7]),c)
        self.assertEqual(proof["route"],"exact_registered_context")
        self.assertEqual(proof["source_token_index_0based"],4)
        self.assertEqual(proof["donor_token_index_0based"],2)
        with self.assertRaises(ValueError):
            self.check(timed(a),timed(b[2:7]),{**c,"source_token_index_0based":0})

    def test_repeated_local_context_rejected(self):
        a="we have the same desire we have the same desire".split();b=a.copy();b[7]="that"
        c={**self.c,"source_transcript":" ".join(a),"expected_transcript":" ".join(b),"source_token_index_0based":7,
           "context_token_range_0based":[5,10],"old_word_count":2,"occurrence_1based":2}
        with self.assertRaisesRegex(ValueError,"context"):
            self.check(timed(a),timed(b),c)

    def test_wrong_donor_and_neighbors_fail(self):
        for bad in ("we have the same desire","we had that same desire","we have that same desire now"):
            with self.subTest(bad=bad),self.assertRaisesRegex(ValueError,"Donor"):
                self.check(dst=timed(bad.split()))

    def test_overlap_boundary_and_unequal_duration_fail(self):
        dst=timed(self.new);dst["words"][1]["end"]+=.01
        with self.assertRaisesRegex(ValueError,"overlaps"): self.check(dst=dst)
        with self.assertRaisesRegex(ValueError,"equal-duration"): self.check(dst=timed(self.new,[.16,.16,.17,.16,.16]))
        with self.assertRaisesRegex(ValueError,"outside"):
            self.d=np.full(3000,200,dtype=np.int32);self.check()

    def test_adjacent_timestamp_outside_and_malformed_rejected(self):
        dst=timed(self.new);dst["words"][3]["end"]=len(self.d)/24000+.01
        with self.assertRaisesRegex(ValueError,"outside"): self.check(dst=dst)
        for bad in ("0.52",True,float("nan"),None):
            dst=timed(self.new);dst["words"][2]["start"]=bad
            with self.assertRaisesRegex(ValueError,"Malformed"): self.check(dst=dst)

    def test_unseparated_timing_and_noninteger_pcm_rejected(self):
        dst=timed(self.new)
        dst["words"][1]={"word":"have that","start":dst["words"][1]["start"],"end":dst["words"][2]["end"]}
        del dst["words"][2]
        with self.assertRaisesRegex(ValueError,"interpolated"): self.check(dst=dst)
        for dtype in (np.float32,np.uint16):
            self.d=self.d.astype(dtype)
            with self.assertRaisesRegex(ValueError,"PCM"): self.check()

    def test_relaxed_gate_fails_before_any_case(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);manifest=base/"natural11.json"
            manifest.write_text(json.dumps({"suite":"test","cases":[{"id":"H01"}]}))
            digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
            for sp,tx in ((.74,0.),(.75,.01)):
                gate=SemanticQAGate(lambda _: {},lambda *_: 1,speaker_threshold=sp,max_text_error=tx)
                with self.assertRaisesRegex(ValueError,"Unchanged"):
                    replay(base,base/"results",["H01"],digest,gate,{"H01":{}})
            self.assertFalse((base/"results").exists())

    def test_no_change_fails(self):
        self.d=self.v.copy()
        with self.assertRaisesRegex(ValueError,"did not change"):self.check()

if __name__=="__main__": unittest.main()
