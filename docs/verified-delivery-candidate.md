# Verified deliverable QA: review candidate, default OFF

This is a separate candidate for reviewed localized replacement, not the research
native-length reallocation algorithm or a change to the production donor. Default
worker behavior is unchanged. Explicit server construction with
`ReliabilityWorker(..., verified_delivery=True)` opts localized replacement into
this stricter workflow. Other operations remain unchanged; request parameters
cannot enable it when server configuration disables it.

A host-controlled registration of actual aligned, 24 kHz mono PCM16 dry speech,
known original background and original mix proves the dry + bed exactly equals
the supplied original mixed samples at unity gain, without clipping. It captures
private hash-bound copies and produces a one-use proof ID. This is **not source
separation** or proof that a caller's unknown mixture is isolated speech. A
flattened file without separate, provenance-known original dry voice and bed
inputs must abstain. Rights and original stem provenance still need the host to
confirm.
The private hash-bound stem snapshots remain in the worker WORK_DIR alongside
request evidence after the one-use proof is consumed or expires; operators must
apply the same private storage/retention and deliberate cleanup policy used for
other request artifacts. No automatic deletion occurs before or during QA.

Use `TranscriptSession.span_params(..., verified_mix_proof=proof_id)` after an
actual listened cut and confirmation. The worker-owned flow MAC binds review,
text edit, proof ID, source SHA and no permission to retime neighbors; the separate
review state is consumed once and expires after 15 minutes. Correcting text or
issuing another span invalidates previous pending evidence. A candidate changing
anything outside the **single measured changed word** (including regenerated
trailing words) fails closed even if a wider context was reviewed. This branch
deliberately does not enable flank reallocation or neighbor retiming; that would
require an independently reviewed route and explicit additional consent.

The existing localized vendor edit first has to pass dry QA. Then the exact
sample counts, unchanged source and original mixture samples outside the measured
word, and lossless mixture equal to edited dry + original bed are checked against
the registered originals. The mixed WAV is encoded once (mono 48 kHz 320 kbps)
and its exact MP3 bytes decoded once (24 kHz mono PCM16) for the same pinned
transcriber and speaker verifier. Decoded frame count, clipping, exact full
transcript (zero variants), and speaker >=0.75 must all pass; failures cannot
select an MP3. Original-bed PCM exactness is a **lossless mix** claim, not a
bit-exact claim about a lossy MP3 decode. Exact output bytes are hash-bound for
preview, save and later export; no second encoding. Human listening remains
unscored; this is not proof of perceptual quality or general correctness.

## CPU candidate review

The tests use real WAV/MP3 operations with explicitly mocked vendor, transcript,
and speaker callbacks; they establish contract/failure behavior, not real voice
quality. No claimed benchmark or real premixed-input success.

## Operator's next live test (not yet executed)

Use a fresh Colab copy and WORK_DIR. Explicitly set Step 1's
`REVIEWED_CANDIDATE_COMMIT` to the reviewed immutable candidate SHA (blank
retains established production pin), then in Step 3 explicitly enable
`ENABLE_VERIFIED_DELIVERY_CANDIDATE`; set up the pinned QA. In Step 4b choose an
authorized real isolated dry voice and review exact single-word context. In Step
4c provide that recording's known aligned original bed and original mixed PCM,
confirm rights and the actual cut, then run preview. The existing adapter is
unchanged. If the stricter word-only sample gate cannot qualify the donor, fail
closed; do not widen/re-time neighbors. If it succeeds, listen to the exact
qualified MP3—the word, speaker, unchanged background and natural seams—then
explicitly save it. Preview and saved delivery must match the qualified SHA.
Record original/mixed no-op controls and blind listening separately. An
unseparated real-world music/ambient file remains unsupported and needs an
independently validated separation workflow plus real paired stems before any
claim. No deployment or default enablement is justified by CPU mocks.

## Optional paired local readback (host-only, default OFF)

For a single central short-word replacement in an authenticated five-word
context, a full-utterance recognizer can select the expected sentence while an
isolated fixed local readback still disagrees on the replacement or a neighbor.
The private host can additionally construct the worker with
`experimental_local_readback=True` and `verified_delivery=True`. The ordinary
and saved-donor/nested verified paths derive the same fixed local sample range
from the authenticated measured review; other edit shapes and all default paths
remain unchanged. There is no request or notebook switch.

Before judging a candidate's local crop, the exact source dry crop, original
mix crop and the original mix encoded and decoded as an unchanged codec control
must independently match the same original five words. Otherwise this stricter
experiment abstains (not an assertion that the edit was wrong). The candidate
dry, mixed and final decoded crops must then match the exact edited five words.
Any disagreement with the local expected text withholds the candidate MP3 even
when the existing full text/speaker gate passed. Rejected local readbacks are
recorded in `qualified-local-qa.json`. A separate private no-op control encode
is not a second encoding of the deliverable; temporary control and crop files
are removed. This adds compute/latency, does not add donor generation, and never
widens or modifies the edit. It measures recognition consistency, not an audible
verdict or a production-quality result. No deployment/default activation.
