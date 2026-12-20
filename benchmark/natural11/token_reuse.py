"""N03 research-only reuse of recorded speech; no synthetic donor or listening claim."""
import math
from pathlib import Path
import subprocess

import natural11 as n
from auk_reliability.core import atomic_json, normalized_tokens
from auk_reliability.remix import remix_aligned_bed
from auk_reliability.transplant import _flat_word_tokens

SR = n.SR
MANIFEST_SHA = "bdb7d20a176d373c57bcd59969e612a52ee3be96ed1cb4d0a0258b11cb19c8f3"


def bounds(ws, i, frames):
    s, e = [float(ws[i][k]) for k in ("start", "end")]
    p = float(ws[i-1]["end"]) if i else 0.
    f = float(ws[i+1]["start"]) if i+1 < len(ws) else frames/SR
    if not all(map(math.isfinite,(s,e,p,f))) or not (0 <= s < e <= frames/SR and 0 <= p <= f <= frames/SR):
        raise ValueError("invalid measured boundaries")
    lo, hi = math.ceil(max(s,p)*SR), math.floor(min(e,f)*SR)
    if not .025*SR <= hi-lo <= .45*SR or hi-lo < .80*(e-s)*SR:
        raise ValueError("token does not fit independently of measured neighbors")
    return lo, hi


def fit(values, target, donor, mode):
    lo, hi = target
    d0, d1 = donor
    if not (0 <= lo < hi <= len(values) and 0 <= d0 < d1 <= len(values)
            and (hi <= d0 or d1 <= lo)):
        raise ValueError("invalid or overlapping source and target")
    a, b = hi-lo, d1-d0
    source = list(map(int, values[d0:d1]))
    if min(a,b) < 2:
        raise ValueError("too few samples")
    if mode == "pad" and 0 <= a-b <= round(.035*SR):
        lead=(a-b)//2
        patch=[0]*lead+source+[0]*(a-b-lead)
    elif mode == "fit" and abs(a-b) <= round(.035*SR) and .80 <= a/b <= 1.25:
        patch=[]
        for j in range(a):
            k,r=divmod(j*(b-1),a-1)
            patch.append(round((source[k]*(a-1-r)+source[min(k+1,b-1)]*r)/(a-1)))
    else:
        raise ValueError("donor cannot fit within 35ms and bounded timing adjustment without cutting speech")
    fade=min(round(.004*SR),a//6)
    for j in range(fade):
        w=.5-.5*math.cos(math.pi*j/fade)
        patch[j]=round(w*patch[j]+(1-w)*int(values[lo+j]))
        patch[-1-j]=round(w*patch[-1-j]+(1-w)*int(values[hi-1-j]))
    if patch == list(values[lo:hi]):
        raise ValueError("no waveform change")
    return patch, fade


def edge_step(values, point):
    return max(abs(int(values[j])-int(values[j-1]))
               for j in range(max(1,point-12),min(len(values),point+13)))


def run(worker, fixtures, output, *, enable=False):
    """Try at most three deterministic fits. Never calls the AuK generator."""
    import numpy as np
    from scipy.io import wavfile
    if enable is not True or worker.runtime_profile.get("simulation") is not False:
        raise ValueError("explicit diagnostic opt-in and live nonsimulated ASR are required")
    fixtures, output = Path(fixtures), Path(output)
    if n.sha(fixtures/"natural11.json") != MANIFEST_SHA:
        raise ValueError("use the exact frozen Natural11 manifest")
    case = next(c for c in n._cases(fixtures) if c["id"]=="N03")
    refs = n._refs(fixtures,case)
    if any(n.sha(p)!=case["files"][k]["sha256"] for k,p in refs.items()):
        raise ValueError("frozen N03 stems do not match")
    if not worker.lock.acquire(blocking=False):
        raise RuntimeError("wait for active worker")
    report={"case":"N03","research_only":True,"release_eligible":False,"human_listening":"unscored",
            "auk_model_calls":0,"max_fits":3,"candidates":[],"excluded_donors":[]}
    opened=False
    try:
        output.mkdir(parents=True)
        opened=True
        raw=n.read_pcm(refs["voice"])
        obs=worker.gate.transcriber(refs["voice"])
        ws=_flat_word_tokens(obs)
        report["source_asr"]=obs.get("text")
        tokens=normalized_tokens(case["source_transcript"])
        wanted=normalized_tokens(case["expected_transcript"])
        i=case["source_token_index_0based"]
        if [w["token"] for w in ws]!=tokens or tokens[i]!="and" or wanted[i]!="or":
            raise ValueError("full dry ASR must match the frozen source at every token")
        lo,hi=bounds(ws,i,len(raw))
        report["target_samples"]=[lo,hi]
        donors=[]
        for j,w in enumerate(ws):
            if w["token"]!="or":
                continue
            try:
                donors.append((j,*bounds(ws,j,len(raw))))
            except ValueError as exc:
                report["excluded_donors"].append({"index":j,"reason":str(exc)})
        donors.sort(key=lambda d:(abs(d[2]-d[1]-(hi-lo)),d[0]))
        configs=[(d,"fit") for d in donors[:2]]
        native=next((d for d in donors if 0 < hi-lo-(d[2]-d[1]) <= round(.035*SR)),None)
        if native is not None:
            configs.append((native,"pad"))
        seconds=[math.nextafter(s/SR,math.inf) for s in (lo,hi)]
        if hi==len(raw):
            seconds[1]=hi/SR
        seen=set()
        for k,((j,d0,d1),mode) in enumerate(configs[:3],1):
            m={"candidate":k,"fit":mode,"donor_index":j,"donor_samples":[d0,d1],
               "donor_context":[w["token"] for w in ws[max(0,j-1):j+2]],
               "duration_ratio":(hi-lo)/(d1-d0),"automatic_checks_pass":False}
            report["candidates"].append(m)
            try:
                patch,fade=fit(raw,(lo,hi),(d0,d1),mode)
                if tuple(patch) in seen:
                    raise ValueError("duplicate PCM candidate")
                seen.add(tuple(patch))
                ed=raw.copy()
                ed[lo:hi]=patch
                if not np.array_equal(raw[:lo],ed[:lo]) or not np.array_equal(raw[hi:],ed[hi:]):
                    raise ValueError("protected neighboring samples changed")
                m["fade_frames"]=fade
                m["seam_pcm_steps"]={"before":[edge_step(raw,q) for q in (lo,hi)],
                                     "after":[edge_step(ed,q) for q in (lo,hi)],
                                     "note":"Waveform diagnostic only; check clips, clicks, neighbors, and rhythm by ear."}
                folder=output/f"candidate-{k:02d}"
                folder.mkdir()
                dry,final,mp3=(folder/f for f in ("diagnostic-dry.wav","diagnostic-mix.wav","diagnostic-only.mp3"))
                wavfile.write(dry,SR,ed.astype(np.int16))
                qa=worker.gate.check(refs["voice"],dry,{"expected_transcript":case["expected_transcript"],"identity_required":True})
                m["dry_asr"]=qa.get("checks",{}).get("transcript",{}).get("observed","")
                m["speaker"]=qa.get("checks",{}).get("speaker")
                if normalized_tokens(m["dry_asr"])!=wanted or not qa.get("automatic_pass"):
                    m["reason"]="strict full dry transcript or speaker QA failed"
                    continue
                m["remix"]=remix_aligned_bed(refs["voice"],dry,refs["bed"],final,*seconds)
                subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-i",str(final),"-map_metadata","-1",
                                "-ar","48000","-c:a","libmp3lame","-b:a","320k",str(mp3)],
                               check=True,capture_output=True,timeout=45)
                m["integrity"]=n.verify_output(refs,dry,final,mp3,*seconds)
                m["automatic_checks_pass"]=all(m["integrity"].values())
            except Exception as exc:
                m.update(reason=getattr(exc,"code",type(exc).__name__),detail=str(exc)[:400])
            finally:
                atomic_json(output/"report.json",report)
        report["status"]="automatic-only; no listening verdict" if configs else "no eligible source donor"
    except Exception as exc:
        if not opened:
            raise
        report.update(status="diagnostic blocked",reason=getattr(exc,"code",type(exc).__name__),detail=str(exc)[:400])
    finally:
        worker.lock.release()
        if opened:
            atomic_json(output/"report.json",report)
    return report
