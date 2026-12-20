"""Research only: bounded N03 three-word context patch on an existing acoustic donor."""
from pathlib import Path
import math
import subprocess

import natural11 as n
from auk_reliability.core import atomic_json, normalized_tokens, sha256_file
from auk_reliability.remix import remix_aligned_bed
from auk_reliability.transplant import _flat_word_tokens

SR = n.SR


def phrase(words, wanted):
    seq = [w["token"] for w in words]
    hits = [i for i in range(len(seq)-2) if seq[i:i+3] == wanted]
    if len(hits) != 1:
        raise ValueError("The exact three-word context must be unique")
    i = hits[0]
    a, b, c = words[i:i+3]
    if not 0 <= a["start"] < a["end"] <= b["start"] < b["end"] <= c["start"] < c["end"]:
        raise ValueError("Context timestamps overlap or are invalid")
    if i and words[i-1]["end"] > a["start"]:
        raise ValueError("Context would overlap the preceding word")
    if i+3 < len(words) and words[i+3]["start"] < c["end"]:
        raise ValueError("Context would overlap the following word")
    return round(a["start"]*SR), round(c["end"]*SR)


def fit(values, length):
    """Pitch-preserving atempo, with only a tiny, quiet codec-length correction."""
    import numpy as np
    ratio = len(values)/length
    if not .85 <= ratio <= 1.15:
        raise ValueError("Donor requires more than the bounded 15 percent tempo adjustment")
    if len(values) == length:
        return values.copy(), ratio, 0
    result = subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-f","s16le","-ar",str(SR),"-ac","1",
                             "-i","pipe:0","-af",f"atempo={ratio:.9f}","-f","s16le","pipe:1"],
                            input=values.astype("<i2").tobytes(),check=True,capture_output=True,timeout=20)
    fitted = np.frombuffer(result.stdout,dtype="<i2").astype(np.int32)
    delta = len(fitted)-length
    if not len(fitted) or abs(delta) > round(.012*SR):
        raise ValueError("Tempo fit misses exact required duration by more than 12 ms")
    tail = fitted[-max(1,abs(delta),round(.004*SR)):]
    if delta and math.sqrt(np.mean(tail.astype(float)**2)) > 550:
        raise ValueError("Tempo correction would cut or pad an audible tail")
    if delta > 0:
        fitted = fitted[:length]
    elif delta < 0:
        fitted = np.pad(fitted,(0,-delta))
    return fitted,ratio,delta


def run(worker, fixtures, donor, output, *, enable=False):
    """At most two fades on the same donor; no new model generation or approval."""
    import numpy as np
    from scipy.io import wavfile
    if enable is not True or worker.runtime_profile.get("simulation") is not False:
        raise ValueError("Explicit research opt-in and real ASR are required")
    fixtures, donor, output = map(Path,(fixtures,donor,output))
    n.verify(fixtures)
    case = next(c for c in n._cases(fixtures) if c["id"]=="N03")
    if case["old"]!="and" or case["new"]!="or":
        raise ValueError("This trial uses only licensed fixed N03")
    refs = n._refs(fixtures,case)
    if not worker.lock.acquire(blocking=False):
        raise RuntimeError("Wait for active inference")
    report={"case":"N03","study":"three_word_context","donor_sha256":sha256_file(donor),
            "human_listening":"unscored","release_eligible":False,"auk_model_calls":0,"candidates":[]}
    opened=False
    try:
        output.mkdir(parents=True)
        opened=True
        v, d = n.read_pcm(refs["voice"]), n.read_pcm(donor)
        obs = _flat_word_tokens(worker.gate.transcriber(refs["voice"]))
        if [w["token"] for w in obs] != normalized_tokens(case["source_transcript"]):
            raise ValueError("Full source ASR must be exact")
        lo,hi = phrase(obs,["red","and","yellow"])
        d0,d1 = phrase(_flat_word_tokens(worker.gate.transcriber(donor)),["red","or","yellow"])
        report.update(cut_samples=[lo,hi],donor_samples=[d0,d1],
                      cut_seconds=[lo/SR,hi/SR],donor_seconds=[d0/SR,d1/SR])
        if not round(3.19*SR) <= lo < hi <= min(len(v),round(4.39*SR)) or not 0 <= d0 < d1 <= len(d):
            raise ValueError("Three-word cut exceeds existing experiment bounds")
        patch, ratio, delta = fit(d[d0:d1],hi-lo)
        report.update(tempo_factor=ratio,tempo_sample_correction=delta)
        bounds = [math.nextafter(x/SR,math.inf) for x in (lo,hi)]
        for ms in (6,12):
            folder = output/f"fade-{ms}ms"
            folder.mkdir()
            c={"fade_ms":ms,"pass":False}
            report["candidates"].append(c)
            try:
                candidate=patch.copy()
                k=round(ms*SR/1000)
                if k*2>=len(candidate):
                    raise ValueError("Context too short for symmetric smooth boundaries")
                w=(1-np.cos(np.linspace(0,np.pi,k)))*.5
                candidate[:k]=np.rint(candidate[:k]*w+v[lo:lo+k]*(1-w)).astype(np.int32)
                candidate[-k:]=np.rint(candidate[-k:]*w[::-1]+v[hi-k:hi]*(1-w[::-1])).astype(np.int32)
                e=v.copy()
                e[lo:hi]=candidate
                if not (np.array_equal(e[:lo],v[:lo]) and np.array_equal(e[hi:],v[hi:])):
                    raise ValueError("Outside context samples changed")
                dry,mix,mp3=(folder/f for f in ("dry.wav","mix.wav","proof.mp3"))
                wavfile.write(dry,SR,e.astype(np.int16))
                qa=worker.gate.check(refs["voice"],dry,{"expected_transcript":case["expected_transcript"],"identity_required":True})
                c["qa"]=qa
                heard=qa.get("checks",{}).get("transcript",{}).get("observed","")
                if not qa.get("automatic_pass") or normalized_tokens(heard)!=normalized_tokens(case["expected_transcript"]):
                    raise ValueError("Full edited dry ASR or speaker QA did not pass")
                c["remix"]=remix_aligned_bed(refs["voice"],dry,refs["bed"],mix,*bounds)
                subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-i",str(mix),"-map_metadata","-1",
                                "-ar","48000","-c:a","libmp3lame","-b:a","320k",str(mp3)],
                               check=True,capture_output=True,timeout=45)
                c["integrity"]=n.verify_output(refs,dry,mix,mp3,*bounds)
                c["pass"]=all(c["integrity"].values())
            except Exception as exc:
                c.update(reason=getattr(exc,"code",type(exc).__name__), detail=str(exc)[:400])
    except Exception as exc:
        if not opened:
            raise
        report.update(reason=getattr(exc,"code",type(exc).__name__),detail=str(exc)[:400])
    finally:
        worker.lock.release()
        if opened:
            atomic_json(output/"report.json",report)
    return report
