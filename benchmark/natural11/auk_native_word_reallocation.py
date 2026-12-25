"""Opt-in prerecorded unequal-length native-word reallocation research; never production routing."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from auk_anchored_wsola import apply_seams, fit_wsola
from auk_orthography_review import h07_case_view, h07_transcript_view, PREFIX
from auk_reliability.core import normalized_tokens
from auk_reliability.qa import SemanticQAGate
from auk_reliability.remix import remix_aligned_bed
from auk_word_only_replay import _hits, _measure, _strict_words, FADE_MS
from auk_wsola_reviewed import encode, decode, registered, locate, sha, SR
import natural11 as n

FADE_SAMPLES = round(FADE_MS * SR / 1000)
MIN_WSOLA = 4 * round(.030 * SR)


def allocate_flanks(left, right, old_word, native_word):
    """Allocate net timing proportionally, with fixed overlap support.

    Both net and actual WSOLA ratios must qualify, including the extra overlap
    renders. The native target retains its full duration with only fixed edge
    blending. This function never searches alternative allocations.
    """
    values=(left,right,old_word,native_word)
    if any(type(x) is not int or x<=0 for x in values):
        raise ValueError("Positive integral frame counts required")
    k=FADE_SAMPLES
    if native_word==old_word or native_word<=2*k:
        raise ValueError("This route requires an unequal-length native target and nonoverlapping seams")
    window=left+old_word+right
    remaining=window-native_word
    if remaining<=0:raise ValueError("No remaining flank support")
    ln=round(remaining*left/(left+right));rn=remaining-ln
    if min(ln,rn)<=0:raise ValueError("Invalid proportional flank budget")
    net=(ln,rn);render=(ln+k,rn+k)
    nr=tuple(src/tgt for src,tgt in zip((left,right),net))
    ar=tuple(src/tgt for src,tgt in zip((left,right),render))
    if any(not .85<=x<=1.15 for x in (*nr,*ar)):
        raise ValueError("Proportional flank timing exceeds registered 15% ratio")
    if any(min(src,tgt)<MIN_WSOLA or tgt<=2*k for src,tgt in zip((left,right),render)):
        raise ValueError("Insufficient separately anchored WSOLA flank or seam support")
    if sum(render)+native_word-2*k!=window:
        raise ValueError("Native-length window accounting failure")
    return {"net_flank_budgets":list(net),"flank_render_samples":list(render),
            "net_flank_ratios":list(nr),"actual_flank_fit_ratios":list(ar),
            "native_target_word_frames":native_word,"window_frames":window,
            "inner_and_outer_fade_ms":FADE_MS,"gain":1.0}


def splice_native_word(source, donor, case, source_asr, donor_asr):
    """One registered five-word outer window, original flanks, native replacement.

    Inputs must already come from an exact case view and genuine separately timed
    ASR words; this pure function creates no alias or timing evidence.
    """
    v,d=np.asarray(source),np.asarray(donor)
    if any(x.ndim!=1 or x.dtype.kind!="i" or x.dtype.itemsize<2 or not len(x)
           or x.min()<-32768 or x.max()>32767 for x in (v,d)):
        raise ValueError("Signed mono PCM16-scale samples required")
    old,new,before,after,inner_before,inner_after,a,b=registered(case)
    i=case["source_token_index_0based"]
    if i-a!=2 or b-i-1!=2:
        raise ValueError("Exactly two pre-registered unaffected words per flank required")
    hits=[k for k,x in enumerate(old) if x==case["old"]]
    if (len(hits)!=case["old_word_count"] or i not in hits or hits.index(i)+1!=case["occurrence_1based"]
        or old[i]!=case["old"] or new[i]!=case["new"]
        or case["prev_word"]!=old[i-1] or case["next_word"]!=old[i+1]
        or normalized_tokens(case["review_context"])!=before or normalized_tokens(case["replacement_context"])!=after
        or _hits(old,before)!=[a] or _hits(new,after)!=[a]):
        raise ValueError("Frozen occurrence or unique contextual anchors mismatch")
    sw,dw=_strict_words(source_asr),_strict_words(donor_asr)
    st,dt=normalized_tokens(source_asr["text"]),normalized_tokens(donor_asr["text"])
    if st!=old or [w["token"] for w in sw]!=old:
        raise ValueError("Source whole transcript or genuine timed words not exact")
    if [w["token"] for w in dw]!=dt:raise ValueError("Genuine donor timed words not exact")
    if dt==new:j=i;route="full_exact_utterance"
    elif dt==after:j=i-a;route="exact_registered_context"
    else:raise ValueError("Donor whole text must match expected utterance or registered context")
    if [w["token"] for w in dw[j-1:j+2]]!=inner_after:
        raise ValueError("Donor immediate contextual anchors differ")
    # All five genuine source/donor timings must be nonoverlapping and within PCM.
    for span,frames in ((sw[a:b],len(v)),(dw[j-2:j+3],len(d))):
        if len(span)!=5 or any(not 0<=w["start"]<w["end"]<=frames/SR for w in span):
            raise ValueError("Invalid or outside five-word anchor timestamp")
        if any(p["end"]>q["start"] for p,q in zip(span,span[1:])):
            raise ValueError("Overlapping five-word anchor timestamps")
    ol,oh=locate(sw,before)
    lo,hi=_measure(sw,i,len(v));dl,dh=_measure(dw,j,len(d))
    if not 0<=ol<lo<hi<oh<=len(v):raise ValueError("Target not strictly inside registered outer window")
    left,right,token=v[ol:lo],v[hi:oh],d[dl:dh]
    proof=allocate_flanks(len(left),len(right),hi-lo,len(token))
    ln,rn=proof["net_flank_budgets"];lt,rt=proof["flank_render_samples"];k=FADE_SAMPLES
    lfit=fit_wsola(left,lt);rfit=fit_wsola(right,rt)
    w=(1-np.cos(np.linspace(0,np.pi,k)))/2
    patch=np.concatenate([lfit[:-k],lfit[-k:]*(1-w)+token[:k]*w,
                          token[k:-k],token[-k:]*(1-w)+rfit[:k]*w,rfit[k:]])
    if len(patch)!=oh-ol or not np.isfinite(patch).all():
        raise ValueError("Native-length output shape or finite check failed")
    if not np.array_equal(patch[ln+k:ln+len(token)-k],token[k:-k]):
        raise ValueError("Native target interior was altered")
    edited=apply_seams(v,ol,oh,patch,ms=FADE_MS)
    if len(edited)!=len(v) or not np.array_equal(edited[:ol],v[:ol]) or not np.array_equal(edited[oh:],v[oh:]):
        raise ValueError("Source changed outside registered outer support")
    if np.array_equal(edited[ol:oh],v[ol:oh]):raise ValueError("No actual dry edit")
    proof.update(route=route,outer_source_samples=[ol,oh],old_word_samples=[lo,hi],
                 donor_word_samples=[dl,dh],source_token_index_0based=i,donor_token_index_0based=j)
    return edited,proof


def replay(fixtures,out,case_ids,manifest_sha,gate,donors,*,review_h07_orthography=False):
    """Experimental one-candidate replay; never historical standard scoring.

    Only the existing H07-specific prefix-only view can be requested separately.
    No synthesis, arbitrary aliases, relaxed metric, window or gain search.
    """
    fixtures,out=Path(fixtures),Path(out);manifest=fixtures/"natural11.json"
    if sha(manifest)!=manifest_sha:raise ValueError("Fixture manifest SHA mismatch")
    meta=json.loads(manifest.read_text());cases={c["id"]:c for c in meta["cases"]}
    if not case_ids or len(set(case_ids))!=len(case_ids) or set(case_ids)!=set(donors) or not set(case_ids)<=cases.keys():
        raise ValueError("Register distinct frozen cases and donor SHA list")
    if review_h07_orthography and (meta["suite"]!="historical11" or case_ids!=["H07"]):
        raise ValueError("Orthographic view limited to separate frozen H07 research")
    if not gate.transcriber or not gate.speaker_verifier or gate.speaker_threshold!=.75 or gate.max_text_error!=0.0:
        raise ValueError("Pinned speech verifiers and unchanged exact/.75 gates required")
    out.mkdir(parents=True)
    result={"suite":meta["suite"],"manifest_sha256":manifest_sha,"scope":"native-length word reallocation experimental only; excluded from standard score",
            "human_listening":"unscored","release_eligible":False,"model_calls":0,"cases":[]}
    def save():
        tmp=out/"report.tmp.json";tmp.write_text(json.dumps(result,indent=2,default=str));tmp.replace(out/"report.json")
    for cid in case_ids:
        c=cases[cid];folder=out/cid;folder.mkdir()
        r={"case":cid,"technical_pass":False};result["cases"].append(r)
        try:
            refs=n._refs(fixtures,c)
            if any(sha(p)!=c["files"][k]["sha256"] for k,p in refs.items()):
                raise ValueError("Frozen fixture SHA mismatch")
            v,bg,original=(n.read_pcm(refs[k]) for k in ("voice","bed","original_mix"))
            if not len(v)==len(bg)==len(original)==c["frames"] or not np.array_equal(v+bg,original):
                raise ValueError("Original stems fail exact sum")
            if review_h07_orthography:
                c=h07_case_view(c,hashlib.sha256(v.astype("<i2").tobytes()).hexdigest())
                r["orthography_scope"]="existing H07 fixed sunlight/raindrops prefix only"
            rawlog=[]
            def t(path):
                raw=gate.transcriber(path)
                view=h07_transcript_view(raw) if review_h07_orthography else raw
                rawlog.append({"path":str(path),"raw":raw,"canonical":view})
                (folder/"raw-canonical.json").write_text(json.dumps(rawlog,indent=2))
                return view
            active_gate=SemanticQAGate(t,gate.speaker_verifier,gate.speaker_threshold,gate.max_text_error)
            observed=t(refs["voice"])
            control=folder/"untouched.mp3";ctl=folder/"untouched-decoded.wav"
            encode(refs["original_mix"],control);decode(control,ctl)
            no_op=t(ctl);old,new=map(normalized_tokens,(c["source_transcript"],c["expected_transcript"]))
            if normalized_tokens(observed["text"])!=old or normalized_tokens(no_op["text"])!=old:
                raise ValueError("Untouched dry/decoded must say frozen case-view words")
            if review_h07_orthography:
                # Target suffix must be literal in raw observation, even when prefix
                # spans are orthographically canonicalized; preserve second article.
                suffix=old[len(PREFIX):]
                if any(normalized_tokens(q["raw"]["text"])[-len(suffix):]!=suffix for q in rawlog):
                    raise ValueError("Raw H07 source/no-op target suffix differs")
                # Confirm genuine separate raw timing for the same source outer context.
                raw_words=_strict_words(rawlog[0]["raw"]);raw_tokens=[w["token"] for w in raw_words]
                _,_,before,_,_,_,_,_=registered(c)
                ix=_hits(raw_tokens,before)
                if len(ix)!=1:raise ValueError("Raw H07 target context not unique")
                canonical_words=_strict_words(observed);ci=_hits([w["token"] for w in canonical_words],before)
                if len(ci)!=1 or raw_words[ix[0]:ix[0]+len(before)]!=canonical_words[ci[0]:ci[0]+len(before)]:
                    raise ValueError("Orthographic view changed genuine timed target anchors")
                l,h=locate(raw_words,before);cl,ch=locate(canonical_words,before)
                if (l,h)!=(cl,ch):raise ValueError("Orthographic view changed target window")
            obj=donors[cid];p=Path(obj["path"])
            if sha(p)!=obj["sha256"]:raise ValueError("Registered donor SHA mismatch")
            r["donor_sha256"]=obj["sha256"]
            donor_asr=t(p)
            if review_h07_orthography:
                # Literal local donor has no prefix aliases; its raw timing must
                # remain identical to the case-view timing.
                if donor_asr!=rawlog[-1]["raw"] or normalized_tokens(donor_asr["text"])!=normalized_tokens(c["replacement_context"]):
                    raise ValueError("H07 donor must be raw exact registered replacement context")
            edited,proof=splice_native_word(v,n.read_pcm(p),c,observed,donor_asr)
            r["edit"]=proof;ol,oh=proof["outer_source_samples"]
            dry,mix,mp3,dec=(folder/f for f in ("dry.wav","mix.wav","candidate.mp3","candidate-decoded.wav"))
            wavfile.write(dry,SR,edited.astype(np.int16))
            bounds=[math.nextafter(q/SR,math.inf) for q in (ol,oh)]
            r["remix"]=remix_aligned_bed(refs["voice"],dry,refs["bed"],mix,*bounds)
            encode(mix,mp3);decode(mp3,dec)
            r["integrity"]=n.verify_output(refs,dry,mix,mp3,*bounds)
            if not all(r["integrity"].values()):raise ValueError("Lossless/codec integrity failed")
            for key,path in (("dry",dry),("decoded",dec)):
                q=active_gate.check(refs["voice"],path,{"expected_transcript":c["expected_transcript"],"identity_required":True})
                raw=normalized_tokens(rawlog[-1]["raw"]["text"])
                r[key]=q
                r[key+"_canonical_full_exact"]=normalized_tokens(q["checks"]["transcript"]["observed"])==new
                r[key+"_raw_exact"]=raw[-len(new[len(PREFIX):]):]==new[len(PREFIX):] if review_h07_orthography else raw==new
            r["technical_pass"]=all(r[k]["automatic_pass"] and r[k+"_canonical_full_exact"] and r[k+"_raw_exact"] for k in ("dry","decoded"))
            r["candidate_sha256"]={p.name:sha(p) for p in (dry,mix,mp3,dec)}
        except Exception as exc:r["reason"]=str(exc)
        finally:save()
    return result
