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
A fully matching but ill-fitting donor, invalid reviewed source span, or
source alignment failure remains a hard stop.

This candidate is for staging review, not an assertion of better production
audio. CPU tests use synthetic PCM and deterministic model/ASR/speaker doubles;
the production comparison still needs the same real source, target, profile
and settings on both paths, with blind listening to the final audio. Do not
enable this flag in production solely on the basis of mocked tests.
