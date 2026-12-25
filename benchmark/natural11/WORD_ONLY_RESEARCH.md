# Word-only equal-length replay experiment (not production)

A previous broad context replacement may say the correct word yet change surrounding voice.
This optional research helper takes a **pre-existing separately verified donor** and attempts
one direct token substitution (no generation, fit, gain or window search).
It uses the registered occurrence, exact full source text, exact full donor expected text
or exact registered replacement context, unique context on both sides, and independently
timed non-overlapping neighbors. Both token spans must have identical sample lengths
(tempo ratio exactly 1.0), be longer than two 6 ms fades and at most 500 ms.
The old sample interval is the only mutable support. A case that cannot meet these conditions
is ineligible; callers may choose the existing contextual research path independently,
but this helper never silently retries or changes timing.

`auk_word_only_replay.replay(fixtures, out, case_ids, manifest_sha, gate, donors)`
takes a mapping of case ID to `{"path": <local WAV>, "sha256": <immutable digest>}`.
The untouched decoded MP3 and original dry must say the frozen words. It records original dry→
untouched mixed speaker similarity as a **diagnostic**, not a substitution for the unchanged
dry→candidate dry and dry→candidate decoded mixed MP3 identity gates. Exact original background
at unity gain, exact waveform outside support, sample count, no clipping and codec integrity
must all hold. Both edited full dry and final decoded MP3 must exactly match frozen expected
text and pass existing speaker checks. No generation or human listening attestation exists
in this route; `release_eligible` is false. It does not edit the historical manifest or
standard benchmark counters. Keep private speech artifacts and verifier outputs out of Git.

Run unit tests from repo root:

```sh
PYTHONPATH=backend:benchmark/natural11 python -m unittest discover -s benchmark/natural11 -p 'test_auk_word_only_replay.py'
```

This is a research experiment only. Correct audible words, natural fit and original bed
still require independently reviewed delivered audio.

## Recorded CPU replay, 2026-12-25

Frozen Historical11 manifest SHA-256:
`8894f47458c69dab95163a3825f91c73f6c0c0adf82aae0b68c0a106e7ff6ce3`.

- H06, previously generated auxiliary/wider-fit dry donor: one equal 160 ms edit,
  original/no-op exact, exact dry and decoded words, dry speaker 0.96894,
  decoded mixed speaker 0.81949, all waveform and codec gates passed.
  This is an **experimental technical pass only**, not the standard score.
- H09, archived donor: one equal 220 ms edit, original/no-op exact,
  exact edited dry and decoded words, dry speaker 0.95271, decoded mixed
  speaker 0.68111 (failed unchanged 0.75 threshold). The untouched
  dry→decoded mix speaker was already 0.71391; it is diagnostic only.
  All waveform and codec gates passed. H09 remains a technical failure.

Strict separate-ASR-token, neighbor bounds, signed PCM and gate-default guards
leave both waveform results byte-identical to initial replay. Human naturalness
and audible replacement are unscored for both. No model calls, no audio artifacts,
credentials, cache or listening attestations are committed.
