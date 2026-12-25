# Native-length unequal-word reallocation (opt-in research only)

This independent replay helper tests one unequal-duration replacement word without shortening
the donor word itself or regenerating its neighbors. It requires a unique registered
five-word outer context, two original unaffected anchor words on either side,
the exact source transcript and either the exact full target transcript or exact
registered donor context, a frozen occurrence/ordinal, genuine separately timed
ASR tokens and non-overlapping in-bounds timing for all five source/donor words.

The target's independently measured native length must differ from the old word length (equal-length edits use the separate route).
The remaining sample budget is split proportionally between the original source
flanks. Render each flank once with the pinned pitch-preserving WSOLA helper using
one extra 6 ms overlap with the donor. Both net and actual flank ratios must be
inside the unchanged 15% bound, with existing minimum WSOLA support and disjoint
seams. Make fixed cosine 6 ms overlapping internal seams, then the existing 6 ms
outer seam. The target interior samples retain their native timing and amplitude.
The entire registered outer sample count is unchanged. No timing window, gain,
threshold, or allocation search exists; ineligible inputs abstain.

`auk_native_word_reallocation.replay(fixtures, out, case_ids, manifest_sha, gate, donors)`
accepts immutable local donor paths and hashes, requires the same exact transcript
and 0.75 speaker gates, and measures the original untouched mixed MP3 control.
The lossless remix adds the exact original bed at unity gain; PCM before and after
the fixed registered outer window must be identical, and duration, format and
clipping checks apply. Both full dry and decoded-MP3 checks must pass.

The only optional alias mode is the preexisting single H07 case-scoped orthographic
view for compound spellings sunlight/sun light and raindrops/rain drops in the
fixed prefix. No broader aliases, and raw timing/target suffix must remain exact.
No standard-score credit or human listening attestation is possible in this helper.

## Recorded H07 research replay, 2026-12-25

Pinned historical PCM source and separate disjoint same-recording reference passed
the existing H07-only orthographic preflight. Literal donor passed exact phrase QA,
but 900 ms vs 600 ms original inner context exceeded the normal 15% fit. Original
target duration 80 ms vs donor native 200 ms. Full 1,140 ms registered original outer
window was exactly preserved; net flank budgets 8,939 and 13,621 frames, rendered
with 144-frame overlaps. Actual flank ratios 1.10977 and 1.11587 were within bound.
Both dry and delivered decoded MP3 had the exact raw target suffix, including the
later unchanged article, and exact full case-view transcript; dry speaker 0.99133,
decoded speaker 0.93227. All waveform/bed/codec gates passed. This remains a separate
experimental technical-positive case, not a frozen strict score, and naturalness
has not been reviewed. No audio or private diagnostics committed.

Run unit tests from repo root:
```sh
PYTHONPATH=backend:benchmark/natural11 python -m unittest discover -s benchmark/natural11 -p 'test_auk_native_word_reallocation.py'
```
