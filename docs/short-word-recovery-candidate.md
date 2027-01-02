# Optional short-word donor recovery

The ordinary worker preserves its literal replacement retry plan. Word-boundary
matching, disambiguation within checked context, and the optional aligned-bed
remix remain available with the default configuration.

Two experimental changes to the donor path (retrying once with an exact
utterance instruction and permitting a uniquely anchored local donor) are
**off by default**. They can be enabled only by the host constructing
`ReliabilityWorker(..., experimental_short_word_recovery=True)`; a request
parameter cannot enable them. The flag is independent of
`verified_delivery`, `experimental_saved_donor`,
`experimental_complete_review` and `experimental_local_literal`. Those flags
do not implicitly opt ordinary vendor generation into experimental recovery.
The notebook does not enable this new flag automatically.

For a localized one-token short-word replacement, the optional exact-text
prompt consumes at most one attempt from the existing bounded retry budget,
only after a donor transcript mismatch or actual failed transcript check.
After that attempt, subsequent retries use the independent original literal
plan. Speaker-only failures and transport failures do not trigger a prompt
change. The uniquely anchored local donor must still meet the checked source
span, duration, transcript, speaker and exact aligned-bed gates; inability
to fit that particular mismatching donor is treated as a donor mismatch.
An invalid reviewed source span or source alignment failure remains a hard
stop. A fully matching but ill-fitting donor remains a hard stop on the
default route.

A separate **off-by-default** host option,
`ReliabilityWorker(..., experimental_fit_seed_retry=True)`, allows exactly
one remaining seed to be spent on a new donor for a localized one-token
replacement involving a short word. The original donor must have the exact
edited transcript and explicitly reach the transplant's donor-fit-rejected
marker. Other duration failures, invalid source interval, wrong donor text,
or preflight errors do not trigger this option. The retry uses the exact
preceding generation plan with a different seed (normally the literal
instruction; the existing exact-text prompt if it was the preceding attempt).
It does not widen the selection, retime neighbors, change the instruction,
or increase the attempt allowance. Existing explicitly configured
acoustic timing and host duration-recovery offer paths take precedence.
The source snapshot and any aligned original bed are hash-checked before
subsequent attempts and before accepting their result; the same frame-fit,
splice, lexical (no ASR variant on recovery), and speaker checks apply.
A configured verified-delivery path still requires its original one-use
review proof and exact decoded MP3 qualification. Host setup requires strict
transcript and speaker QA; caller parameters cannot enable the option.
No change is made when the original first attempt succeeds, the option is
off, or the remaining attempt budget is already exhausted.

This addresses the documented type of failure where a correctly spoken
donor cannot fit the original word's reviewed duration. CPU tests force
an unfit first donor and fitting second donor without new audio model
inference. They verify control flow, byte-exact exterior/bed preservation,
and authenticated delivery behavior; they do not prove a real model will
generate a fitting donor on the next seed or that the audio will sound
natural. Do not enable it by default or claim production superiority from
these tests.

This candidate is for staging review, not an assertion of better production
audio. CPU tests use synthetic PCM and deterministic model/ASR/speaker doubles;
the production comparison still needs the same real source, target, profile
and settings on both paths, with blind listening to the final audio. Do not
enable this flag in production solely on the basis of mocked tests.
