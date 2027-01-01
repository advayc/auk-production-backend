# Explicit one-use duration recovery (private staging candidate; default OFF)

The ordinary localized path and its existing gates are still authoritative. This
prototype is an optional **host workflow**, not an automatic editing fallback.
It is an addendum to the separate staged default-path retry containment. Keep
all flags OFF in a production deployment until same-input comparisons and
naturalness review clear the release gate. This repository is a distribution copy;
the canonical notebook and deployed service are not updated by this patch.

## Scope

Enable `verified_delivery=True`, `experimental_saved_donor=True`, and
`experimental_duration_recovery=True` at worker construction in a private
staging host. This flag does not imply the unrelated
`experimental_short_word_recovery` alternative-prompt flag, which can stay off.
Caller request flags never enable the feature. Only an ordinary verified one-word
localized replacement that fails the **specific exact-donor speech/room fit**
check is eligible. The previous result remains failed and no audio is selected.
A metadata-only eligibility inspection reuses the saved-donor validator:
fresh full exact ASR, unique centered five-word context, authenticated measured
timings, unequal short native token, and both adjacent-original-flank fit ratios
within 0.85–1.15. No retimed audio is made at this point, no new synthesis call
is made, and source/cut/text/bed remain fixed. Generic duration/frame errors,
ambiguous timing, wrong donor words, missing known aligned stems and failed QA
are not silently recovered.

The worker creates a new immutable known-mix snapshot and one donor descriptor
from the **actual failed attempt**. The original proof was already consumed.
The new proof is bound to that failed request's exact transcript, edit, span
MAC and original session, plus inspected source/donor/support sample timings.
No arbitrary caller-supplied path, unreviewed stem, newer donor, additional model
attempt, or interval widening is allowed. Offers expire after 15 minutes, are
superseded by the next offer in the same session, are revoked by transcript
correction even if reverted, and cannot survive a worker restart. The worker
MAC authenticates the actual confirmation time and reviewed slice SHA; a
pre-failure confirmation passed directly to span_params is rejected. Revoked or
expired unused snapshots are pruned on the next worker operation or on close;
consumed proofs stay under the existing artifact retention rules. The host
must retain session/worker ownership and authenticate the actual end user;
the library does not implement external HTTP authentication or permission UI.
As with existing immutable previews, a successful unrelated ordinary preview
does not silently invoke or consume an older offer: it may coexist until
expiry, correction, or a newer recovery offer in that session. The host may
deliberately retry the old failure only after new review of that same selection
and permission for the same failed edit. No state is transferred to another
preview. The host serializes session corrections/review/preview actions. A
correction before claim revokes the marker and review, including a correction
later reverted; once an authorized worker claim is consumed, in-flight work
is not a cancellation API.

## Host integration sequence

1. Run the existing normal verified preview, with the existing user-approved
   reviewed audio selection and registered exact original mixture/dry/bed.
2. If preview contains `duration_recovery_available` and no selected output,
   display the fixed authorized sample range (24,000 Hz), original/replacement
   native word lengths and exact proposed neighboring-flank fit ratios. Explain
   that the replacement would require shortening/lengthening the adjacent
   original voice words, only inside the original reviewed selection; the
   original background and outside PCM remain exact. Do not imply naturalness.
3. Only upon explicit affirmative user permission, render the exact same
   source selection for fresh review and obtain a new confirmation token after
   this failed preview. Do not reuse a pre-failure token or infer permission
   from a previous selection. Then the trusted host invokes:

   ```python
   recovered = session.retry_duration_mismatch(
       worker.edit_audio, failed_preview["preview_id"],
       confirmation_token=confirmed_after_failure,
       retime_neighbors=True,
   )
   ```

   This issues a fresh signed review for the original edit/selection and the
   worker-owned saved donor; the new proof and delivery nonce are both consumed
   before reconstruction. Competing clicks must not result in multiple
   selected outputs. No model call occurs for the second action. A declined,
   rejected, expired or already consumed offer is never a prompt to resynthesize,
   bypass proof/QA, or automatically widen the cut.

4. Use the existing qualified preview/export and listening workflow. The worker
   independently derives authorization from the signed first/last measured
   context words, checks actual helper support equals those samples and the
   previously inspected timing, and verifies frame/unchanged dry/bed integrity,
   strict full dry and decoded MP3 transcript, speaker threshold .75, and exact
   qualified preview/export bytes. Retime is opt-in, not a guarantee the
   candidate sounds natural. No flattening a mixed source into fake dry+zero
   bed. If any QA fails, withhold audio and report the ordinary failure.

## Qualification limits

Unit tests are synthetic PCM/real local FFmpeg and mocked vendor/ASR/speaker.
The earlier independent real AB02 saved-donor route verified one real edited
artifact with a locally recreated known nonmusical bed, not this new offer
route or production parity. This prototype must still be run on identical
production/staging inputs and compared to the actual deployed baseline using
pinned ASR/speaker and blind listening. Do not pool synthetic controls and one
archival proof into a production success rate. No commercial use of the
research-only Qwen model without licensing clearance. No deploy/push.
