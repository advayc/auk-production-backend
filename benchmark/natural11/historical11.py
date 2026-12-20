#!/usr/bin/env python3
"""Recreate the historical VCTK inputs for a new, localized listening run."""
import argparse
import json
import math
from pathlib import Path
import random

from natural11 import ATTRIBUTION, SR, _find, read_pcm, sha, verify, words, write_json

HISTORICAL_REV = "e801cb0f0c51a08943c53c39a768875db21cb22c"
MANIFEST_SHA = "a591ce313fd2742ec0708987c34aaa67b045b22aa4a54c6be207826a63defc22"
FROZEN = Path(__file__).with_name("fixtures") / "historical_function_words.json"


def build(repo, out):
    import numpy as np
    from scipy.io import wavfile
    from auk_reliability.core import Limits, prepare_audio

    if sha(FROZEN) != MANIFEST_SHA:
        raise ValueError("Original historical manifest is not byte-identical")
    rows = json.loads(FROZEN.read_text())
    repo, out = Path(repo).resolve(), Path(out).resolve()
    if out == repo or out.is_relative_to(repo):
        raise ValueError("Write generated audio outside the repository")
    cases = []
    out.mkdir(parents=True)
    for offset, row in enumerate(rows):
        case = f"H{offset+1:02d}"
        folder = out / case
        folder.mkdir()
        source = repo / row["clip"]
        if sha(source) != row["sha256"]:
            raise ValueError(f"{case} source hash mismatch")
        a, b = words(row["source_text"]), words(row["edited_text"])
        i, old, new = row["word_index"], row["old"], row["new"]
        if a[i] != old or a[:i] + [new] + a[i+1:] != b:
            raise ValueError(f"{case} would edit other words")
        same = [j for j, token in enumerate(a) if token == old]
        left, right = max(i-2, 0), min(i+3, len(a))
        while _find(a, a[left:right]) != [left]:
            if left == 0 and right == len(a):
                raise ValueError(f"{case} could not anchor the target")
            left, right = max(left-1, 0), min(right+1, len(a))
        voice_path = folder / "voice.wav"
        prepare_audio(source, voice_path, 0, None, Limits())
        voice = read_pcm(voice_path)
        rng = random.Random(839 + offset)
        bg = np.fromiter((round(sum(115 * math.sin(2 * math.pi * f * j / SR) for f in (196, 247, 294))
                                + rng.randrange(-90, 91)) for j in range(len(voice))),
                         dtype=np.int32, count=len(voice))
        mix = voice + bg
        if mix.min() < -32768 or mix.max() > 32767:
            raise ValueError(f"{case} would clip; no normalization applied")
        for label, samples in (("bed", bg), ("original_mix", mix)):
            wavfile.write(folder / f"{label}.wav", SR, samples.astype(np.int16))
        cases.append({
            "id": case, "historical_row_1based": offset+1, "source_fixture": row["clip"], "source_sha256": row["sha256"],
            "source_transcript": row["source_text"], "expected_transcript": row["edited_text"],
            "old": old, "new": new, "occurrence_1based": same.index(i)+1, "source_token_index_0based": i,
            "old_word_count": len(same), "prev_word": a[i-1] if i else None,
            "next_word": a[i+1] if i+1 < len(a) else None, "context_token_range_0based": [left, right],
            "review_context": " ".join(a[left:right]), "replacement_context": " ".join(b[left:right]),
            "bed_reference": f"{HISTORICAL_REV}:benchmark/staging_regression.py",
            "bed_kind": "historical_synthetic", "bed_id": f"historic-seeded-{839+offset}",
            "sample_rate_hz": SR, "frames": len(voice),
            "files": {key: {"path": f"{case}/{key}.wav", "sha256": sha(folder/f"{key}.wav")}
                      for key in ("voice", "bed", "original_mix")},
        })
    write_json(out / "natural11.json", {
        "title": "Historical11: localized rerun of Instinct's VCTK fixtures",
        "suite": "historical11", "reference_repo_commit": HISTORICAL_REV,
        "scope": ("New localized run using the frozen historical VCTK inputs; not the legacy whole-line "
                  "automatic score, the engineer's private staging clips, or the separate Natural11 dataset."),
        "attribution": {**ATTRIBUTION, "modifications": "Speech converted to PCM16 at 24 kHz; original seeded synthetic bed recreated."},
        "cases": cases,
    })
    return verify(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.repo, args.output), indent=2))
