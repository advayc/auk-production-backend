"""Opt-in, prerecorded word-only research. No generation, listening attestation or release."""
import math
import json
from numbers import Real
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from auk_anchored_wsola import apply_seams
from auk_reliability.core import normalized_tokens
from auk_reliability.remix import remix_aligned_bed
from auk_wsola_reviewed import encode, decode, registered, sha, SR
import natural11 as n

FADE_MS = 6
MAX_TOKEN_SECONDS = .5


def _hits(tokens, context):
    return [k for k in range(len(tokens)-len(context)+1)
            if tokens[k:k+len(context)] == context]


def _strict_words(asr):
    """Do not interpolate/split compound ASR timing into inferred token bounds."""
    result=[]
    for item in asr.get("words",[]):
        token=normalized_tokens(item.get("word",""))
        if len(token)!=1:
            raise ValueError("Genuinely separate timed ASR words required; no interpolated spans")
        times=[item.get(k) for k in ("start","end")]
        if any(not isinstance(x,Real) or isinstance(x,bool) or not math.isfinite(x) for x in times):
            raise ValueError("Malformed ASR timestamp")
        result.append({"token":token[0],"start":float(times[0]),"end":float(times[1])})
    return result


def _measure(words, i, frames):
    if not 0 < i < len(words)-1:
        raise ValueError("Both immediate unchanged neighbors are required")
    prev, w, nxt = words[i-1:i+2]
    intervals = [(v["start"], v["end"]) for v in (prev,w,nxt)]
    if any(not math.isfinite(x) or x < 0 or x > frames/SR for pair in intervals for x in pair) or any(a>=b for a,b in intervals):
        raise ValueError("Invalid or outside timed token/neighbor")
    if prev["end"] > w["start"] or w["end"] > nxt["start"]:
        raise ValueError("Target overlaps an unchanged neighbor")
    lo, hi = (round(w[k]*SR) for k in ("start","end"))
    if not 0 <= lo < hi <= frames:
        raise ValueError("Target timing outside supplied waveform")
    if hi-lo <= 2*round(FADE_MS*SR/1000) or hi-lo > round(MAX_TOKEN_SECONDS*SR):
        raise ValueError("Token too short/long for this bounded word-only route")
    return lo, hi


def splice_word_only(source, donor, case, source_asr, donor_asr):
    """Use one registered substitution and direct equal-length token reuse.

    Accept only full exact expected utterance or exact registered replacement
    context with both neighbors. No timing search, gain fit, duration stretch,
    candidate retries, or relaxed text. Ineligible input returns an exception;
    caller may independently use the existing contextual path.
    """
    v,d=np.asarray(source),np.asarray(donor)
    if any(x.ndim!=1 or x.dtype.kind != "i" or x.dtype.itemsize<2
           or not len(x) or x.min()<-32768 or x.max()>32767 for x in (v,d)):
        raise ValueError("Finite mono PCM16-scale samples required")
    old,new,before,after,inner_before,inner_after,a,b=registered(case)
    i=case["source_token_index_0based"]
    old_hits=[j for j,x in enumerate(old) if x==case["old"]]
    if (len(old_hits)!=case["old_word_count"] or i not in old_hits
        or old_hits.index(i)+1!=case["occurrence_1based"]
        or case["old"]!=old[i] or case["new"]!=new[i]
        or case["prev_word"]!=old[i-1] or case["next_word"]!=old[i+1]
        or normalized_tokens(case["review_context"])!=before
        or normalized_tokens(case["replacement_context"])!=after
        or _hits(old,before)!=[a] or _hits(new,after)!=[a]):
        raise ValueError("Frozen occurrence or unique contextual anchors mismatch")
    so=normalized_tokens(source_asr["text"])
    do=normalized_tokens(donor_asr["text"])
    sw,dw=_strict_words(source_asr),_strict_words(donor_asr)
    if so!=old or [w["token"] for w in sw]!=old:
        raise ValueError("Source and timed words must exactly match frozen full transcript")
    if [w["token"] for w in dw]!=do:
        raise ValueError("Timed donor words must exactly match donor ASR")
    if do==new:
        j=i; route="full_exact_utterance"
    elif do==after:
        j=i-a; route="exact_registered_context"
    else:
        raise ValueError("Donor must say exact expected utterance or registered context")
    if dw[j-1]["token"]!=inner_after[0] or dw[j+1]["token"]!=inner_after[2]:
        raise ValueError("Donor immediate contextual anchors differ")
    lo,hi=_measure(sw,i,len(v)); dl,dh=_measure(dw,j,len(d))
    if hi-lo!=dh-dl:
        raise ValueError("Word-only equal-duration requirement failed; use separate contextual route")
    edited=apply_seams(v,lo,hi,d[dl:dh],ms=FADE_MS)
    if np.array_equal(edited[lo:hi],v[lo:hi]):
        raise ValueError("Edit did not change source samples")
    assert np.array_equal(edited[:lo],v[:lo]) and np.array_equal(edited[hi:],v[hi:])
    return edited, {"route":route,"source_samples":[lo,hi],"donor_samples":[dl,dh],
        "source_token_index_0based":i,"donor_token_index_0based":j,
        "fade_ms":FADE_MS,"gain":1.0,"tempo_ratio":1.0}


def replay(fixtures,out,case_ids,manifest_sha,gate,donors):
    """One candidate per case, no generation, exact original bed and decoded checks.

    A donor mapping entry must specify an existing local path and immutable SHA.
    This is separate experimental evidence; never alters historical score.
    """
    fixtures,out=Path(fixtures),Path(out)
    manifest=fixtures/"natural11.json"
    if sha(manifest)!=manifest_sha:raise ValueError("Fixture manifest SHA mismatch")
    meta=json.loads(manifest.read_text()); cases={c["id"]:c for c in meta["cases"]}
    if not case_ids or len(set(case_ids))!=len(case_ids) or set(case_ids)!=set(donors) or not set(case_ids)<=cases.keys():
        raise ValueError("Register exact distinct case and donor list")
    if not gate.transcriber or not gate.speaker_verifier:
        raise ValueError("Both pinned speech verifiers required")
    if gate.speaker_threshold != .75 or gate.max_text_error != 0.0:
        raise ValueError("Unchanged .75 speaker and exact-text gates required")
    t=gate.transcriber
    out.mkdir(parents=True)
    result={"suite":meta["suite"],"manifest_sha256":manifest_sha,"scope":"word-only equal-length experimental replay; excluded from standard score",
            "human_listening":"unscored","release_eligible":False,"model_calls":0,"cases":[]}
    def save():
        tmp=out/"report.tmp.json";tmp.write_text(json.dumps(result,indent=2,default=str));tmp.replace(out/"report.json")
    for cid in case_ids:
        c=cases[cid]; folder=out/cid;folder.mkdir();r={"case":cid,"technical_pass":False};result["cases"].append(r)
        try:
            refs=n._refs(fixtures,c)
            if any(sha(p)!=c["files"][k]["sha256"] for k,p in refs.items()):
                raise ValueError("Frozen fixture SHA mismatch")
            voice,bed,original=(n.read_pcm(refs[k]) for k in ("voice","bed","original_mix"))
            if not len(voice)==len(bed)==len(original)==c["frames"] or not np.array_equal(voice+bed,original):
                raise ValueError("Original stems do not exactly sum")
            observed=t(refs["voice"]);r["source_asr"]=observed["text"]
            control=folder/"untouched.mp3"; ctl=folder/"untouched-decoded.wav";encode(refs["original_mix"],control);decode(control,ctl)
            readback=t(ctl);r["no_op_asr"]=readback["text"]
            old=normalized_tokens(c["source_transcript"]);expected=normalized_tokens(c["expected_transcript"])
            if normalized_tokens(observed["text"])!=old or normalized_tokens(readback["text"])!=old:
                raise ValueError("Original dry or untouched decoded MP3 differs from frozen text")
            # Diagnostic only; never substitutes mixed-control identity for required dry→candidate check.
            r["original_dry_to_untouched_mix_speaker"]=gate.check(refs["voice"],ctl,{"expected_transcript":c["source_transcript"],"identity_required":True})["checks"]["speaker"]
            ds=donors[cid];p=Path(ds["path"])
            if sha(p)!=ds["sha256"]:raise ValueError("Registered donor SHA mismatch")
            r["donor_sha256"]=ds["sha256"];d=n.read_pcm(p);obs=t(p);r["donor_asr"]=obs["text"]
            edited,proof=splice_word_only(voice,d,c,observed,obs);r["edit"]=proof
            lo,hi=proof["source_samples"];bounds=[math.nextafter(q/SR,math.inf) for q in (lo,hi)]
            dry,mix,mp3,dec=(folder/f for f in ("dry.wav","mix.wav","candidate.mp3","candidate-decoded.wav"))
            wavfile.write(dry,SR,edited.astype(np.int16))
            r["remix"]=remix_aligned_bed(refs["voice"],dry,refs["bed"],mix,*bounds)
            encode(mix,mp3);decode(mp3,dec)
            r["integrity"]=n.verify_output(refs,dry,mix,mp3,*bounds)
            if not all(r["integrity"].values()):raise ValueError("Lossless or codec integrity failure")
            for key,target in (("dry",dry),("decoded",dec)):
                row=gate.check(refs["voice"],target,{"expected_transcript":c["expected_transcript"],"identity_required":True})
                r[key]=row
                if normalized_tokens(row["checks"]["transcript"]["observed"])!=expected:
                    raise ValueError(f"{key} exact transcript failed")
            r["technical_pass"]=all(r[k]["automatic_pass"] for k in ("dry","decoded"))
            r["candidate_sha256"]={p.name:sha(p) for p in (dry,mix,mp3,dec)}
        except Exception as exc:
            r["reason"]=str(exc)
        finally:save()
    return result
