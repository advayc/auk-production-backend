# Experimental full-sentence context donor (review only)

This **default-off** host route is distinct from ordinary AuK edits, saved-donor
word-only replacement, neighbor retiming, and local five-word literal donors.
It addresses short replacement words whose standalone context is rhythmically
too short or whose neighboring consonants do not survive re-speech. It generates
one complete edited utterance with the pinned local voice reference, but only
**one authenticated five-word context** is regenerated in the output. The four
unchanged words in that context can sound different; their text must not change.
It must never be presented as a word-only acoustic repair or an automatic
fallback. No production integration, remote inference, downloads, or rollout
is enabled by this patch.

## Host contract

- Requires `verified_delivery=True`, `experimental_saved_donor=True`,
  `experimental_complete_review=True`, `experimental_local_literal=True`,
  `experimental_local_readback=True`, and the new
  `experimental_full_sentence_context=True` with a configured `LocalLiteralAdapter`.
  Strict exact ASR and .75 speaker QA remain mandatory; other routes/flags alone
  cannot activate this route.
- Register **known, time-aligned original dry voice, original isolated bed, and
  original mix**. Their 24 kHz mono PCM16 sample counts and exact dry+bed sum
  are checked; no source separation or background generation is performed.
- For a **fresh** mix proof, the host calls
  `worker.register_full_sentence_context(proof_id)` to obtain a one-use
  `complete_original_dry_full_sentence_context` descriptor tied to the pinned
  adapter. An ordinary local literal descriptor cannot be substituted.
- The selected complete utterance must be ASR accepted, have six to fourteen
  measured words and be two to five seconds, with one unique central short-word
  replacement in five measured context words. The replacement must be absent
  from the original reference. Only this new signed mode permits 13–14 words;
  the existing complete-review route remains capped at twelve.
- After the user listens to and confirms the original complete utterance, the
  host must **separately disclose and obtain explicit approval** to retime and
  acoustically regenerate all five selected words (with just one lexical edit).
  Pass the issued confirmation token to `TranscriptSession.span_params` with
  `verified_mix_proof`, `local_literal_proof` from the new registration,
  `complete_review_context={'before': ..., 'after': ...}`,
  `retime_neighbors=True`, and `resynthesize_context=True`. The exact original
  span, narrower sample bounds, edited transcript, resynthesis consent and
  descriptor are MAC-bound. A missing or altered approval/descriptor fails
  closed. `rights_confirmed=True` is also required as with other edits. Do not
  programmatically substitute the test fixture's confirmation for a human's
  listening review in the product.
- The worker first verifies original raw/MP3-decoded dry and mixed full and
  fixed-context exact ASR, binds the original codec control bytes before the
  first ASR callback and across each control, rechecks original typed PCM and
  signed nested source timing, then calls the pinned local CPU model **once** at seed 42, cap 84,
  checkpoint sampling defaults, with 180-second / 4.8-GiB worker guards. The
  host-configured interpreter and fully hash-locked existing Qwen model/code
  are used; no caller-selectable model, seed, crop or tuning. Ordinary local
  literal remains cap 48 / 90 seconds.
- Strict full donor and repeated five-word cropped donor ASR are mandatory.
  Crop the exact measured donor occurrence with no padding or timing search;
  require both total context and spoken duration ratios in [.85,1.15]. Apply
  the existing bounded WSOLA and 6 ms seams only to the authorized five-word
  sample interval. Outside dry and mixed samples and the entire original bed
  must remain exact, with the same frame count and no samples at the clipping rails.
- Verify the final raw and decoded dry/mixed complete text and same fixed
  original sample crop, source control exactness, dry and both dry-reference
  and mixed-reference decoded mix speaker gates. Unqualified final MP3 is
  withheld; no vendor fallback or candidate sweep. `qa_pass_review_pending`
  signifies automatic checks only, not human listening or approval to deploy.

## Research evidence preceding integration

Two previously failed frozen controls passed single independently recorded
full-sentence donor experiments with the same pinned model and thresholds:

| Case | Previous failure | New total / spoken ratio | Dry / paired decoded mix speaker |
| --- | --- | --- | --- |
| F01 | Whole-context add-back missed neighboring `cap` in local readback | 0.9855 / 0.9853 | .9435 / .9297 |
| F08 | Five-word donor spoken ratio 0.6739, withheld | 1.0612 / 1.0217 | .9475 / .9407 |

F01 used licensed recorded babble added to a known dry reference; F08 used an
exact frozen synthetic nonmusical bed. Both passed exact raw and decoded dry/mix
full and fixed local readback, preserved exterior and bed PCM, and retained
frame counts. Neither is a real-world mixed-input separation test, fresh holdout,
human naturalness assessment or production A/B. Do not combine these exploratory
alternatives with incompatible route scores or claim 11/11 from two examples.
No audio, licensed datasets or model weights are added by this patch.
