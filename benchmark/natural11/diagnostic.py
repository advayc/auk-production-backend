#!/usr/bin/env python3
"""Research-only live donor comparison; never acts as a production review."""
from pathlib import Path
import hashlib
import math
import subprocess
import time

import natural11
from auk_reliability.core import (
    atomic_bytes, atomic_json, command, decode_response, normalized_tokens, prepare_audio, validate_output,
)
from auk_reliability.policy import plan_request
from auk_reliability.remix import remix_aligned_bed
from auk_reliability.transplant import _flat_word_tokens, localized_transplant


def _checks(worker, source, audio, plan):
    qa = worker.gate.check(source, audio, plan)
    return {"automatic_pass": qa.get("automatic_pass") is True,
            "checks": {name: {k: v for k, v in detail.items() if k in (
                "passed", "observed", "expected", "score", "reason", "available", "error_rate")}
                       for name, detail in qa.get("checks", {}).items()}}


def _whole_mix(donor, background, output):
    import numpy as np
    from scipy.io import wavfile
    v, b = (natural11.read_pcm(p) for p in (donor, background))
    if v.shape != b.shape:
        return "not mixed: entire donor is not frame-exact"
    mixed = v + b
    if mixed.min() < -32768 or mixed.max() > 32767:
        return "not mixed: addition would clip"
    wavfile.write(output, natural11.SR, mixed.astype(np.int16))
    assert np.array_equal(natural11.read_pcm(output) - v, b)
    return "same bed added sample-for-sample; entire voice regenerated"


def _plans(case, seed):
    text, expected = case["source_transcript"], case["expected_transcript"]
    positions = list(natural11.WORD.finditer(text))
    if case["old_word_count"] == 1:
        a = case["source_token_index_0based"]
        b = a+1
    else:
        a, b = case["context_token_range_0based"]
    lo, hi = positions[a].start(), positions[b-1].end()
    end_diff = len(expected) - (len(text) - hi)
    before, after = text[lo:hi], expected[lo:end_diff]
    params = {"source_text": text, "segment_text": text, "edited_segment_text": expected,
              "segment_scope": "whole_clip", "rights_confirmed": True, "seed": seed}
    exact = dict(params, original_text=text, replacement_text=expected)
    return {"literal": dict(params, original_text=before, replacement_text=after), "exact_text": exact}


def _short_window(worker, case, src, interval, arm_dir, seed):
    """An exact short donor from measured original-speaker context, not a release path."""
    if interval is None:
        raise ValueError("Short-window arm requires exact source-ASR alignment")
    a, b = case["context_token_range_0based"]
    source = " ".join(normalized_tokens(case["source_transcript"])[a:b])
    expected = " ".join(normalized_tokens(case["expected_transcript"])[a:b])
    ref = arm_dir / "original-speaker-context.wav"
    length = prepare_audio(src, ref, *interval, worker.limits)["signal"]["duration_seconds"]
    args = {"source_text": source, "segment_text": source, "edited_segment_text": expected,
            "original_text": source, "replacement_text": expected, "segment_scope": "whole_clip",
            "rights_confirmed": True, "seed": seed}
    return ref, plan_request("transcript_editor", "replace", args, length, worker.limits)


def _assemble_real_donor(src, donor, interval, destination):
    """Experimental alignment aid: actual decoded audio, no manufactured ASR results."""
    import numpy as np
    from scipy.io import wavfile
    original, short = (natural11.read_pcm(p) for p in (src, donor))
    lo, hi = (round(t * natural11.SR) for t in interval)
    if not 0 <= lo < hi <= len(original):
        raise ValueError("Short donor reference interval is invalid")
    assembled = np.concatenate((original[:lo], short, original[hi:]))
    wavfile.write(destination, natural11.SR, assembled.astype(np.int16))
    return destination


def _case(worker, fixtures, case, folder, profile, seed, deadline, arms):
    refs = natural11._refs(fixtures, case)
    src = refs["voice"]
    rate = natural11.SR
    duration = len(natural11.read_pcm(src)) / rate
    transcribe = worker.gate.transcriber
    source_readback = transcribe(src)
    readback = _flat_word_tokens(source_readback)
    expected_source = normalized_tokens(case["source_transcript"])
    row = {"id": case["id"], "source_text": case["source_transcript"],
           "expected_text": case["expected_transcript"], "source_asr": source_readback.get("text"),
           "candidate_boundary_status": "ASR only; no listening confirmation", "arms": {}}
    interval = None
    if [w["token"] for w in readback] == expected_source:
        a, b = case["context_token_range_0based"]
        start, end = float(readback[a]["start"]), float(readback[b-1]["end"])
        if math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration and end-start >= .5:
            interval = (start, end)
    row["asr_context_seconds"] = interval
    plans = _plans(case, seed)
    # No-edit control checks that strict ASR does not accept the old word as the new one.
    row["unchanged_voice_exact_target"] = [w["token"] for w in readback] == normalized_tokens(case["expected_transcript"])
    atomic_json(folder / "case.json", row)
    for name in arms:
        params = plans['exact_text' if name == 'short_window' else name]
        arm = {"seed": seed, "elapsed_seconds": None, "model_generated": False,
               "listening_status": "not performed", "release_eligible": False}
        row["arms"][name] = arm
        if time.monotonic() >= deadline:
            arm["reason"] = "shared diagnostic wall-clock budget exhausted"
            break
        started = time.monotonic()
        arm_dir = folder / name
        arm_dir.mkdir()
        try:
            plan = plan_request("transcript_editor", "replace", params, duration, worker.limits)
            donor_plan, reference = plan, src
            if name == "short_window":
                reference, donor_plan = _short_window(worker, case, src, interval, arm_dir, seed)
                arm["reference_seconds"] = interval
            arm["instruction"] = donor_plan.get("instruction")
            arm["model_call_attempted"] = True
            result, timing = worker.adapter.run(profile, reference, donor_plan)
            arm["model_generated"] = True
            arm["model_timing"] = timing
            raw, donor = arm_dir / "donor-raw.wav", arm_dir / "donor.wav"
            atomic_bytes(raw, decode_response(result, worker.limits))
            signal = validate_output(raw, donor_plan["target_seconds"], worker.limits)["signal"]
            if signal["near_full_scale_fraction"] > .005 or signal["rms_dbfs"] < -55:
                raise ValueError("model donor is clipped or effectively inaudible")
            command(["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-i", str(raw),
                     "-c:a", "pcm_s16le", "-y", str(donor)], timeout=worker.limits.ffmpeg_timeout)
            if name == "short_window":
                arm["short_context_qa"] = _checks(worker, reference, donor, donor_plan)
                # No token fixes: verify actual short donor ASR before embedding audio.
                if not arm["short_context_qa"].get("checks", {}).get("transcript", {}).get("passed"):
                    arm["localized_status"] = "short donor transcript did not match"
                    continue
                donor = _assemble_real_donor(src, donor, interval, arm_dir/"context-assembled-donor.wav")
                arm["assembled_donor_qa"] = _checks(worker, src, donor, plan)
            else:
                arm["whole_line_control"] = _checks(worker, src, donor, plan)
            if name == "exact_text":
                arm["whole_line_control"]["mix"] = _whole_mix(donor, refs["bed"], arm_dir/"control-entire-voice.wav")
            if interval is None:
                arm["localized_status"] = "not attempted: source ASR does not align exactly or interval unusable"
                continue
            dry, mixed = arm_dir/"diagnostic-local-dry.wav", arm_dir/"diagnostic-local-mix.wav"
            arm["splice"] = localized_transplant(
                src, donor, transcribe, *interval, case["source_transcript"], case["expected_transcript"], dry)
            arm["localized_dry_qa"] = _checks(worker, src, dry, plan)
            if not arm["localized_dry_qa"]["automatic_pass"]:
                arm["localized_status"] = "dry automatic QA failed"
                continue
            arm["remix"] = remix_aligned_bed(src, dry, refs["bed"], mixed, *interval)
            mp3 = arm_dir / "diagnostic-only.mp3"
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-i", str(mixed), "-map_metadata", "-1",
                            "-ar", "48000", "-c:a", "libmp3lame", "-b:a", "320k", str(mp3)],
                           check=True, timeout=45, capture_output=True)
            arm["integrity"] = natural11.verify_output(refs, dry, mixed, mp3, *interval)
            arm["local_automatic_only_pass"] = all(arm["integrity"].values())
        except Exception as exc:
            arm["reason"] = getattr(exc, "code", type(exc).__name__)
            arm["detail"] = str(exc)[:500]
        finally:
            arm["elapsed_seconds"] = round(time.monotonic()-started, 2)
            atomic_json(folder/"case.json", row)
    return row


def run(worker, fixtures, output, case_ids, *, enable=False, profile="base_f32", seed=42, budget_seconds=900,
        arms=("literal", "exact_text")):
    """At most 4 cases × two selected arms; one vendor call per arm, no retries."""
    if enable is not True:
        raise ValueError("This will run live inference; explicitly enable the approved bounded diagnostic.")
    runtime = worker.runtime_profile
    if runtime.get("simulation") is not False or not worker.gate.transcriber:
        raise ValueError("Live runtime and its ASR are required.")
    if not (60 <= budget_seconds <= 1800 and 1 <= len(case_ids) <= 4 and len(case_ids)==len(set(case_ids))):
        raise ValueError("Supply 1–4 unique cases and 60–1800 s wall clock budget.")
    if not 1 <= len(arms) <= 2 or len(set(arms)) != len(arms) or not set(arms) <= {"literal", "exact_text", "short_window"}:
        raise ValueError("Select one or two distinct diagnostic arms.")
    natural11.verify(fixtures)
    index = {c["id"]: c for c in natural11._cases(fixtures)}
    selected = [index[c] for c in case_ids]
    if not worker.lock.acquire(blocking=False):
        raise RuntimeError("Production worker already has an active request.")
    previous = getattr(worker.adapter, "deadline", None)
    output, deadline = Path(output), time.monotonic()+budget_seconds
    rows = []
    try:
        output.mkdir(parents=True)
        worker.adapter.deadline = deadline
        for case in selected:
            if time.monotonic() >= deadline:
                break
            case_dir = output / case["id"]
            case_dir.mkdir()
            rows.append(_case(worker, fixtures, case, case_dir, profile, seed, deadline, arms))
            atomic_json(output/"report.json", {"status": "research diagnostic only", "release_eligible": False,
                "human_listening": "not performed", "profile": profile, "seed": seed, "budget_seconds": budget_seconds,
                "arms": list(arms), "max_model_calls": len(selected)*len(arms), "cases": rows,
                "attempted_model_calls": sum(a.get("model_call_attempted", False) for c in rows for a in c["arms"].values()),
                "manifest_sha256": hashlib.sha256((Path(fixtures)/"natural11.json").read_bytes()).hexdigest()})
    finally:
        worker.adapter.deadline = previous
        worker.lock.release()
    return rows
