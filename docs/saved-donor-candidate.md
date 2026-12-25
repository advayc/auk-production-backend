# Injected saved-donor path: separate default-OFF review candidate

This child draft depends on the verified-deliverable gate draft. It is not a new
voice generator and does not change the vendor route. The host must explicitly
enable **both** `verified_delivery=True` and `experimental_saved_donor=True` when
constructing the worker. The existing notebook default remains unchanged. The
experimental helper uses optional NumPy, imported only when invoked; missing
NumPy abstains. There are no model downloads or vendor calls on this route.

Host registers exact original mixture and known aligned dry/bed as described in
the delivery gate documentation. Then `worker.register_saved_donor(mix_proof,
donor_pcm_path)` snapshots and hashes a pre-existing authorized PCM donor,
bound to one mix proof. No arbitrary caller file path, no fallback generation,
no donor refresh or unbounded retries. Private donor and stem snapshots follow
worker artifact retention. The session's explicit
`span_params(..., verified_mix_proof=..., saved_donor_proof=...,
retime_neighbors=False)` MAC binds exact source/target text, reviewed span and
changed-word timing, one-use donor ID and hash, and retiming consent. Correction,
expiry, changed source/bed/donor or proof tampering fails closed.

The exact reviewed context is five words with the changed word in the middle;
fresh full source ASR and genuine timed words must agree with authenticated
reviewed context and unique occurrence. The full donor transcript or its exact
five-word replacement context must match. No broad spellings or token aliases;
overlapping, malformed, split or insufficient timing abstains. Default
`retime_neighbors=False` permits only equal-duration short replacement token
with fixed 6 ms seam and unchanged samples outside it. Explicitly setting
`retime_neighbors=True` on the reviewed request allows one unequal-duration
native token with proportional original left/right flank timing inside the
verified five-word context, separately anchored pinned ±15% WSOLA fit, fixed
six-ms inner and outer transitions, unity gain, no context/timing/gain search.
All samples outside authorized support and the exact original bed are retained.
The strict verified actual exported MP3 gate still applies, including dry and
decoded exact words, .75 speaker, aligned frame count, no clipping and proof
hash. Preview/save reuse the exact qualified MP3.

This is a testable opt-in route, not production qualification. Initial live
fixture evidence must be separately labeled CPU replay on a known archived donor,
no generation and test-only fixture confirmation, not human listening. H07
native research fixture has an actual crop readback dropping “and”, so existing
ASR-accepted authorization fails closed; do not invent a correction or wider
context. No frozen score or quality claims. The unknown flattened mixed-audio
case remains unsupported without verified aligned stems.

## CPU replay result on one authorized saved donor (H06, Dec 25)

A real pinned QA CPU fixture replay passed through the worker's default-OFF
injected path, using test-only fixture confirmation (not a human review).
Original full source and selected crop both had exact ASR, then fresh full
source and archived donor readbacks were exact. Equal 160 ms token splice:
source [44880,48720], donor [43920,47760], no neighbor retiming. The final
dry and decoded MP3 both returned “He added, we have that same desire.”
(WER 0). ECAPA source-to-dry 0.9689416289, source-to-delivered decoded MP3
0.8194933534; all known-bed/sample and final codec gates passed.

Qualified preview and saved MP3 exactly matched the prior H06 research file
SHA-256 bc3ec97bdb03da44a68232cd103bfc128033a0fa5903ca2cc18173369846c4a0.
No vendor calls, no new synthesis, no broad alias, no human listening or
deployment claim. Pinned source/donor and model files retained privately;
no recordings or model weights in this branch. ASR model revision
536b0662742c02347bc0e980a01041f333bce120, verification fingerprint
b6efa03d8c3c1196a3703995478eababf31ca1f37bfe9e120f98b21ca1007d14;
speaker model revision 0f99f2d0ebe89ac095bcc5903c4dd8f72b367286,
fingerprint 222d8a1039ed692f93456b7ae0d2725b8073e0c8f6cdc57716c91ede66a00fdb.
The H07 native helper's synthetic CPU regression passes, but actual H07
ASR-accepted crop preflight fails and it was not executed through this worker.
