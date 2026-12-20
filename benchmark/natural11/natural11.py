#!/usr/bin/env python3
"""Natural11: authored one-word replacements on real VCTK recordings.

No setup, inference, network or GPU action runs on import. Use `build` to
reproduce fixtures and `verify` to check them. Colab helpers use the existing
worker/transcript session and still require a person to listen to each cut.
"""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import secrets
import shutil
import subprocess

BASELINE = "576bf2d28fc7e9a3de7ce6cffebc066687fd685a"
SR = 24000
RECIPE_SHA = {
    "gen_benchmark_corpus.py": "2c9304a8994d5d4d6a83c32e533485eb919c75748e05be02eba858c5a50d124b",
    "gen_eval_set_v2.py": "15b1e7bcf38108a2bdfbaf0ee7dd110b34ccbc330550bbbac972e4378c8a8a26",
    "eval-v2/manifest.json": "50f5382cf472b2345f10fcf79e39670a6dfcb1223249d170ec96d52884c77227",
}
# Source id, old word, 1-based occurrence in full sentence, new word, original bed.
SPECS = (
    ("p226_006-mic1", "in",   1, "through", "music-12db"),
    ("p228_018-mic1", "by",   2, "in",      "noisy-cafe-10db"),
    ("p232_024-mic1", "and",  1, "or",      "noisy-cafe-10db"),
    ("p232_024-mic1", "or",   1, "to",      "music-12db"),
    ("p237_011-mic1", "a",    1, "the",     "noisy-cafe-10db"),
    ("p240_015-mic1", "or",   1, "and",     "music-12db"),
    ("p248_012-mic1", "the",  1, "past",    "noisy-cafe-10db"),
    ("p254_018-mic1", "the",  2, "our",     "noisy-cafe-10db"),
    ("p261_015-mic1", "from", 1, "of",      "noisy-cafe-10db"),
    ("p267_018-mic1", "by",   1, "via",     "music-12db"),
    ("p272_005-mic1", "at",   1, "near",    "noisy-cafe-10db"),
)
ATTRIBUTION = {
    "name": "CSTR VCTK Corpus, version 0.92",
    "creators": ["Junichi Yamagishi", "Christophe Veaux", "Kirsten MacDonald"],
    "source": "https://doi.org/10.7488/ds/2645",
    "license": "https://creativecommons.org/licenses/by/4.0/",
    "modifications": "Speech source downsampled and jointly gain-adjusted; repo café noise reconstructed or repo music generator reused on selected speech; test edits authored separately.",
}
WORD = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?", re.I)


def words(text):
    return WORD.findall(text.casefold().replace("’", "'"))


def write_json(path, obj):
    path = Path(path)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_pcm(path, expected_rate=SR):
    import numpy as np
    from scipy.io import wavfile
    rate, x = wavfile.read(path)
    if not rate == expected_rate or x.ndim != 1 or x.dtype != np.int16 or not x.size:
        raise ValueError(f"expected mono PCM16 at {expected_rate} Hz: {path.name}")
    return x.astype(np.int32)


def recipe_functions(path, names, seed):
    import numpy as np
    import scipy.signal as sig
    root = ast.parse(path.read_text())
    # Only the audited math functions, not the repo generator's CLI or imports.
    root.body = [n for n in root.body if isinstance(n, ast.FunctionDef) and n.name in names]
    env = dict(np=np, sig=sig, hashlib=hashlib, SR=48000, SEED=seed)
    exec(compile(root, str(path), "exec"), env)
    return env


def build(repo, out):
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    repo, out = Path(repo), Path(out)
    source_repo = repo / "benchmark"
    for rel, digest in RECIPE_SHA.items():
        if sha(source_repo / rel) != digest:
            raise ValueError(f"baseline recipe changed: {rel}")
    history = json.loads((source_repo / "eval-v2/manifest.json").read_text())
    entries = {entry["source"]: entry for entry in history["files"] if entry["condition"] == "noisy-cafe-10db"}
    C = recipe_functions(source_repo / "gen_eval_set_v2.py", ("clip_seed", "babble", "rms", "mix_at_snr", "to16"), 20261104)
    M = recipe_functions(source_repo / "gen_benchmark_corpus.py", ("music_bed", "seeded_rng", "rms", "mix_at_snr", "to16"), 20261103)
    cases = []
    out.mkdir(parents=True, exist_ok=True)
    for n, (speaker, old, occurrence, new, kind) in enumerate(SPECS, start=1):
        ident = f"N{n:02d}"
        source = f"vctk-{speaker}.wav"
        row = entries[source]
        source_path = source_repo / "clean-vctk2" / source
        if sha(source_path) != row["source_sha256"]:
            raise ValueError(f"source hash mismatch: {source}")
        dry = read_pcm(source_path, 48000).astype(float) / 32768
        dry = dry / (np.max(np.abs(dry)) + 1e-12) * .9
        if kind == "noisy-cafe-10db":
            rng = np.random.default_rng(C["clip_seed"](speaker, kind))
            noisy = C["mix_at_snr"](dry, C["babble"](len(dry), rng), 10)
            original = read_pcm(source_repo / "eval-v2" / row["file"], 48000)
            if not np.array_equal(C["to16"](noisy), original):
                raise ValueError(f"legacy café does not reconstruct exactly: {speaker}")
        else:
            rng = M["seeded_rng"](kind, speaker)
            noisy, _ = M["mix_at_snr"](dry, M["music_bed"](len(dry), rng), 12)
        gain = min(1., .98 / np.max(np.abs(noisy)))
        voice = resample_poly(dry * gain, 1, 2)
        background = resample_poly((noisy - dry) * gain, 1, 2)
        # Reserve headroom without attenuating a bed after editing.
        head = min(1., .90 / max(np.max(abs(voice)), np.max(abs(background)), np.max(abs(voice+background))))
        voice = np.rint(voice * head * 32767).astype(np.int32)
        background = np.rint(background * head * 32767).astype(np.int32)
        mix = voice + background

        text = row["transcript"]
        matches = list(WORD.finditer(text))
        toks = words(text)
        occurrences = [i for i, w in enumerate(toks) if w == old]
        index = occurrences[occurrence-1]
        m = matches[index]
        replacement_spelled = new.capitalize() if m[0][0].isupper() else new
        expected = f"{text[:m.start()]}{replacement_spelled}{text[m.end():]}"
        # Deterministic compact context, with both neighboring words unless clip edge.
        left, right = max(0, index-2), min(len(toks), index+3)
        while _find(toks, toks[left:right]) != [left]:
            if left == 0 and right == len(toks):
                raise ValueError(f"unique reviewed context cannot be constructed: {ident}")
            left, right = max(0,left-1), min(len(toks),right+1)
        case_dir = out / ident
        case_dir.mkdir(exist_ok=True)
        refs = {}
        for label, x in (("voice",voice), ("bed",background), ("original_mix",mix)):
            f = case_dir / f"{label}.wav"
            wavfile.write(f, SR, x.astype(np.int16))
            refs[label] = {"path": f"{ident}/{f.name}", "sha256": sha(f)}
        cases.append({
            "id": ident, "source_fixture": f"benchmark/clean-vctk2/{source}",
            "source_sha256": row["source_sha256"], "source_transcript": text, "expected_transcript": expected,
            "old": old, "new": new, "occurrence_1based": occurrence,
            "source_token_index_0based": index, "old_word_count": len(occurrences),
            "prev_word": toks[index-1] if index else None, "next_word": toks[index+1] if index+1 < len(toks) else None,
            "context_token_range_0based": [left, right],
            "review_context": " ".join(toks[left:right]),
            "replacement_context": " ".join(toks[left:index] + [new] + toks[index+1:right]),
            "bed_id": f"{kind}:{speaker}", "bed_kind": kind,
            "bed_reference": (f"benchmark/eval-v2/{row['file']}" if kind.startswith("noisy") else
                              "benchmark/gen_benchmark_corpus.py:music_bed"),
            "sample_rate_hz": SR, "frames": int(len(mix)), "files": refs,
        })
    write_json(out / "natural11.json", {
        "title": "AuK Natural11 short-word remix evaluation",
        "scope": "New reproducible test set, not the engineer's historical 11 clips or an inference result.",
        "reference_repo_commit": BASELINE, "attribution": ATTRIBUTION,
        "cases": cases,
    })
    return verify(out)


def _find(sequence, needle):
    return [i for i in range(len(sequence)-len(needle)+1) if sequence[i:i+len(needle)] == needle]


def _refs(root, case):
    return {key: Path(root)/value["path"] for key,value in case["files"].items()}


def _manifest(root):
    return json.loads((Path(root)/"natural11.json").read_text())


def _cases(root):
    return _manifest(root)["cases"]


def verify(root):
    import numpy as np
    manifest = _manifest(root)
    cases = manifest["cases"]
    prefix = {"natural11": "N", "historical11": "H"}[manifest.get("suite", "natural11")]
    if [c["id"] for c in cases] != [f"{prefix}{i:02d}" for i in range(1,12)]:
        raise ValueError("expected the preregistered 11 cases")
    for case in cases:
        i = case["source_token_index_0based"]
        old, new = words(case["source_transcript"]), words(case["expected_transcript"])
        a,b = case["context_token_range_0based"]
        if old[:i]+[case["new"]]+old[i+1:] != new or old[i] != case["old"]:
            raise ValueError("wrong target, neighbour or non-local text change")
        positions = [n for n,x in enumerate(old) if x==case["old"]]
        if not len(positions)==case["old_word_count"] or positions[case["occurrence_1based"]-1]!=i:
            raise ValueError("wrong target occurrence")
        if not (a<=i<b and _find(old,words(case["review_context"])) == [a] and
                words(case["replacement_context"]) == new[a:b]):
            raise ValueError("context is not unique or edits unrelated words")
        if case["prev_word"]!=(old[i-1] if i else None) or case["next_word"]!=(old[i+1] if i+1<len(old) else None):
            raise ValueError("wrong target neighbors")
        refs = _refs(root,case)
        for k,path in refs.items():
            if sha(path) != case["files"][k]["sha256"]:
                raise ValueError(f"fixture hash mismatch {case['id']} {k}")
        v,bg,m = (read_pcm(refs[k]) for k in ("voice","bed","original_mix"))
        if not len(v)==len(bg)==len(m)==case["frames"] or not np.array_equal(v+bg,m):
            raise ValueError("unaligned or incorrect fixture stems")
    return {"fixture_integrity": f"{len(cases)}/{len(cases)}", "real_inference_executed": False,
            "word_correctness": "not tested", "naturalness": "not tested"}


def prepare_review(worker, root, output, case_id, *, aligner=None):
    """Prepare an exact candidate WAV; no edit generation yet. Listen before running."""
    from auk_reliability.transcriptflow import TranscriptSession
    from auk_reliability.core import normalized_tokens
    cases = {c["id"]:c for c in _cases(root)}
    case = cases[case_id]
    refs = _refs(root,case)
    for k,path in refs.items():
        if sha(path)!=case["files"][k]["sha256"]:
            raise ValueError(f"fixture changed: {k}")
    when = Path(output)/"review-candidates"/case_id
    session = TranscriptSession(refs["voice"], worker.gate.transcriber, when,
                                flow_registry=worker.flow_registry, aligner=aligner)
    session.transcribe()
    if normalized_tokens(session.text) != normalized_tokens(case["source_transcript"]):
        session.correct(case["source_transcript"])  # corpus text, not ASR's wording
    if normalized_tokens(session.text) != normalized_tokens(case["source_transcript"]):
        raise ValueError("session transcript is still inconsistent with source")
    a,b=case["context_token_range_0based"]
    mapped_text=[normalized_tokens(w.word) for w in session.words]
    if [t for tt in mapped_text for t in tt] != normalized_tokens(case["source_transcript"]) or any(len(t)!=1 for t in mapped_text):
        raise ValueError("session requires manual token-boundary review; no model run")
    before=" ".join(w.word for w in session.words[a:b])
    edited_items=[w.word for w in session.words[a:b]]
    p=case["source_token_index_0based"]-a
    edited_items[p]=WORD.sub(case["new"],edited_items[p],count=1)
    after=" ".join(edited_items)
    if normalized_tokens(after) != normalized_tokens(case["replacement_context"]):
        raise ValueError("selected context does not match the requested edit")
    return {"session":session, "case":case, "refs":refs, "output":Path(output), "before":before, "after":after,
            "candidates":session.review_candidates(before)}


def run_reviewed(worker, job, candidate, *, reviewer, confirm_listened=False, profile="base_f32", seed=42):
    """Run ONE real edit. Cannot generate until the human confirms exact listened cut."""
    from auk_reliability.export import export_mp3_final
    if confirm_listened is not True or not str(reviewer).strip():
        raise ValueError("Listen to the exact candidate, verify its words and timing, then confirm.")
    runtime=dict(getattr(worker,"runtime_profile",{}))
    if runtime.get("simulation") is not False:
        raise ValueError("An explicitly non-simulated production worker is required for this benchmark.")
    if getattr(worker,"max_attempts",99) > 3:
        raise ValueError("maximum three attempts")
    case, session = job["case"], job["session"]
    folder = job["output"]/case["id"]
    folder.mkdir(parents=True)
    review={"reviewer":reviewer,"start_seconds":candidate["start"],"end_seconds":candidate["end"],
            "slice_sha256":candidate["slice_sha256"], "profile":profile,"seed":seed}
    write_json(folder/"cut-review.json",review)
    report = {"approved":False,"case_id":case["id"],"technical_checks_pass":False,
              "runtime_provenance": {k:runtime[k] for k in ("simulation","runtime","model","environment","gpu","asr_fingerprint","speaker_fingerprint") if k in runtime}}
    try:
        evidence=session.confirm_span(candidate)
        p=session.span_params(job["before"],job["after"],confirmation_token=evidence)
        p.update(rights_confirmed=True, profile=profile, seed=seed,
                 background_bed_path=str(job["refs"]["bed"].resolve()))
        r=worker.edit_audio(str(job["refs"]["voice"]), "transcript_editor", "replace", p)
        from auk_reliability import worker as worker_module
        report.update(worker_outcome=r.outcome,reason=r.reason,request_id=r.request_id,
                      worker_module_sha256=sha(worker_module.__file__),
                      attempts=[{k:a.get(k) for k in ("attempt","seed","failure_reason","selected")} for a in r.attempts])
        if not r.output_path:
            return report
        chosen=next(x for x in r.attempts if x.get("selected"))
        dry_paths=[Path(x) for x in chosen["artifact_paths"] if Path(x).name=="spliced.wav"]
        if len(dry_paths)!=1:
            raise ValueError("Missing pre-remix dry path; cannot independently verify the bed.")
        result=export_mp3_final(r.request_dir)
        checks=verify_output(job["refs"],dry_paths[0],Path(r.output_path),result["output_path"],
                             candidate["start"],candidate["end"])
        for name,src in {"edited_dry.wav":dry_paths[0], "final_mix.wav":r.output_path,
                         "final.mp3":result["output_path"]}.items():
            shutil.copyfile(src,folder/name)
        report.update(evidence=checks,technical_checks_pass=all(checks.values()),
                      listening_status="pending",export_sha256=sha(folder/"final.mp3"))
    except Exception as exc:
        report.update(reason=getattr(exc,"code",type(exc).__name__),detail=str(exc))
    finally:
        write_json(folder/"run.json",report)
    return report


def verify_output(refs, edited_dry, final_wav, mp3, start, end):
    import numpy as np
    v,b,old,e,new = [read_pcm(Path(x)) for x in (refs["voice"],refs["bed"],refs["original_mix"],edited_dry,final_wav)]
    same_len = len(v)==len(b)==len(old)==len(e)==len(new)
    i,j=int(start*SR),int(end*SR)
    range_ok = 0<=i<j<=len(v) and same_len
    # Check final as encoded, not just container metadata; gapless decode may be off
    # by a codec frame in another FFmpeg build, so allow one 24 kHz 576-sample frame.
    cmd=["ffmpeg","-nostdin","-v","error","-xerror","-i",str(mp3),"-ar",str(SR),"-ac","1","-f","s16le","pipe:1"]
    decoded=subprocess.run(cmd,capture_output=True,check=True,timeout=45).stdout
    meta=json.loads(subprocess.run(["ffprobe","-v","error","-select_streams","a:0","-show_streams","-of","json",str(mp3)],
                                   check=True,capture_output=True,timeout=30).stdout)["streams"][0]
    return dict(exact_frame_count=same_len, valid_verified_interval=range_ok,
                verified_dry_edit=bool(range_ok and np.any(v[i:j]!=e[i:j])),
                dry_outside_exact=bool(range_ok and np.array_equal(v[:i],e[:i]) and np.array_equal(v[j:],e[j:])),
                mix_outside_exact=bool(range_ok and np.array_equal(old[:i],new[:i]) and np.array_equal(old[j:],new[j:])),
                original_bed_bit_exact=bool(same_len and np.array_equal(new-e,b)),
                no_pcm_clipping=bool(np.max(new)<32767 and np.min(new)>-32768),
                mp3_spec=meta["codec_name"]=="mp3" and meta["channels"]==1 and int(meta["sample_rate"])==48000,
                mp3_decodes_at_expected_duration=abs(len(decoded)//2-len(new))<=576)


def make_blind(fixtures, runs, public_dir, private_key):
    """Create shuffled, outcome-obscured final MP3 reviews and same-codec no-op controls."""
    public_dir,private_key=Path(public_dir),Path(private_key)
    if private_key.resolve().is_relative_to(public_dir.resolve()) or private_key.exists():
        raise ValueError("private key must be new and outside the listener directory")
    public_dir.mkdir(parents=True)
    items=[]
    for case in _cases(fixtures):
        refs=_refs(fixtures,case)
        items.append((case,"no_op",refs["original_mix"]))
        result=Path(runs)/case["id"]/"final.mp3"
        if result.is_file():
            items.append((case,"edited",result))
    random.SystemRandom().shuffle(items)
    key={}
    for case,kind,src in items:
        blind=secrets.token_hex(4)
        dest=public_dir/f"{blind}.mp3"
        if kind=="no_op":
            subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-i",str(src),"-map_metadata","-1",
                            "-ar","48000","-c:a","libmp3lame","-b:a","320k",str(dest)],check=True,timeout=45)
        else:
            shutil.copyfile(src,dest)
        key[blind]={"id":case["id"],"kind":kind,"sha256":sha(dest)}
    write_json(private_key,key)
    with (public_dir/"reviews.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["blind_id","transcript","same_speaker_pass","rhythm_stress_pass",
                    "join_clean_pass","bed_continuous_pass","notes"])
        w.writerows((blind,"","","","","","") for blind in key)
    return len(key)


def score(fixtures,runs,public_dir,private_key,reviews):
    """Score only cleanly heard real exports, never the cue/expected text as evidence."""
    key=json.loads(Path(private_key).read_text())
    with Path(reviews).open(newline="") as file:
        rows=list(csv.DictReader(file))
    idx={row["blind_id"]:row for row in rows}
    if len(idx)!=len(rows) or not set(idx).issubset(key):
        raise ValueError("duplicate or unknown blind ids in review")
    counts=dict(passed=0, word_correct=0, natural=0, same_bed=0, first_attempt_passed=0)
    result=[]
    reviewed_cases=0
    for c in _cases(fixtures):
        run_path=Path(runs)/c["id"]/"run.json"
        r=json.loads(run_path.read_text()) if run_path.is_file() else {}
        b=next((blind for blind,x in key.items() if x["kind"]=="edited" and x["id"]==c["id"]),None)
        review=idx.get(b,{})
        file_ok=bool(b and r.get("runtime_provenance",{}).get("simulation") is False
                     and sha(Path(public_dir)/f"{b}.mp3")==key[b]["sha256"]==r.get("export_sha256"))
        reviewed_cases += bool(file_ok and review.get("transcript","").strip())
        exact=file_ok and words(review.get("transcript",""))==words(c["expected_transcript"])
        natural=file_ok and all(review.get(k,"").lower()=="pass" for k in
                               ("same_speaker_pass","rhythm_stress_pass","join_clean_pass"))
        bed=file_ok and r.get("evidence",{}).get("original_bed_bit_exact") is True and review.get("bed_continuous_pass","").lower()=="pass"
        passed=bool(exact and natural and bed and r.get("technical_checks_pass") is True)
        first=bool(passed and any(a.get("selected") and a.get("attempt")==1 for a in r.get("attempts",[])))
        counts["passed"]+=passed
        counts["word_correct"]+=exact
        counts["natural"]+=natural
        counts["same_bed"]+=bed
        counts["first_attempt_passed"]+=first
        result.append({"case":c["id"],"word_correct":exact,"natural":natural,"same_bed":bed,"passed":passed,
                       "first_attempt_passed":first,"worker_outcome":r.get("worker_outcome","not run"),
                       "listener_transcript":review.get("transcript"),"reason":r.get("reason")})
    controls=[]
    for blind,x in key.items():
        if x["kind"]!="no_op": continue
        c=next(c for c in _cases(fixtures) if c["id"]==x["id"])
        observed=words(idx.get(blind,{}).get("transcript",""))
        controls.append({"case":c["id"],"source_heard":observed==words(c["source_transcript"]),
                         "incorrectly_heard_as_edit":observed==words(c["expected_transcript"])})
    return {"total":11,**counts,"edited_cases_listened":reviewed_cases,
            "status":"unscored" if not reviewed_cases else "partial" if reviewed_cases<11 else "scored",
            "cases":result,"controls":controls,
            "scope":_manifest(fixtures)["scope"],
            "acceptance":"Passing requires real model outputs plus actual listening."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    cmd=p.add_subparsers(dest="command",required=True)
    for name,arguments in {
        "build":("repo","output"),"verify":("fixtures",),
        "blind":("fixtures","runs","listener_directory","private_key"),
        "score":("fixtures","runs","listener_directory","private_key","reviews"),
    }.items():
        sub=cmd.add_parser(name)
        for a in arguments:sub.add_argument(a,type=Path)
    a=vars(p.parse_args());which=a.pop("command")
    f={"build":build,"verify":verify,"blind":make_blind,"score":score}[which]
    print(json.dumps(f(*a.values()),indent=2))


if __name__=="__main__":
    main()
