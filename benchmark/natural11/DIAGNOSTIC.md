# Live diagnostic: short-word donor comparison

Research only; this does not use or replace production's human cut confirmation and listening gates. It never writes a production approval or releases an export. Keep artifacts private.

Use an existing, authorized Colab notebook session after steps 1–3. Copy this script beside `natural11.py` and use a new output folder outside the checkout. Choose cases and time budget explicitly before enabling live inference. Start with Natural11 `N03` (and→or) plus historical `H01` (and→then) in **separate** fixture folders/runs; once one case works, select up to four from the same fixture set, with fixed seeds and capped runs. Exact same case, profile, seed and source for both donor arms; only prompt changes.

```python
import diagnostic
rows = diagnostic.run(AUK_WORKER, root/'fixtures', root/'diagnostics-N03',
                      ['N03'], enable=True, seed=42, budget_seconds=600)
```

* **Literal baseline:** replace the literal target (or a unique context for a repeated word); **exact-text candidate**: request the full amended transcript as a donor.
* **Whole-line control:** inspect the same unspliced donor under strict transcript/speaker QA; the exact-text arm attempts the whole-voice-plus-same-bed control only if exactly frame-aligned and unclipped. No additional generation call. This is not a replay of the original staging suite.
* **Localized diagnostic:** without asserting human confirmation, derive an exploratory cut only from an exact source ASR word sequence and apply the usual fixed-duration transplant. Refuse wrong donor wording and no auto-widen. Dry QA, frame count, outside-interval identity, bed subtraction and final MP3 decode are automatic evidence only. Never report this as listening success or as a user-facing edit.
* **Unchanged control:** compare source ASR to the expected edited transcript; the original must not count as an acceptable replacement.
* At most two model calls per case, no retries, one active inference worker. Timeout is shared with the backend adapter; ASR/FFmpeg have their own bounded calls. Use the per-case JSON and report for failures; unreviewed WAVs/MP3s stay local. More coverage is separate batches with predetermined seeds, not silently increasing one run.

The historical 8/11 automatic result and 2/12 private staging result are distinct from all diagnostics here. Do not aggregate them or treat a successful donor transcript as naturalness or a production gate pass.

## Optional short-window exact donor

When the full-sentence literal donor retains the old word or exact-text donor repeats a phrase, run a separate single model call (do not rerun already-recorded controls):

```python
rows = diagnostic.run(AUK_WORKER, root/'fixtures', root/'diagnostics-N03-window',
                      ['N03'], enable=True, seed=42, budget_seconds=600,
                      arms=('short_window',))
```

It feeds the same speaker’s actual ASR-bounded reference crop to the model, using only the short amended context as target (N03: “mainly red or yellow with”). This is a distinct prompt and acoustic input. The short donor must pass exact transcript ASR. The runner then joins the actual short candidate between the original source prefix and suffix **only as an intermediate donor**. This assembly is transcribed again in full and never used as the final clip. The original bounded transplant extracts a patch from the verified donor and cannot change any sample outside the same ASR context. Any failure retains the diagnostic reason. Short-context speaker score is recorded separately and never substitutes for production review; whole assembled speaker QA can be dominated by unchanged source speech. All outputs still require genuine listening before any production claim.

## N03 only: same-recording token reuse (zero AuK generation calls)

The original speech in N03 already contains two “or” tokens. This optional research control independently measures both original donor timings and the target “and” timing using exact full-source ASR. It tries at most three deterministic candidates, rejects distant fits, keeps both adjacent words outside the sample support, and does not manipulate the separate bed. Only technical-passing candidates are exported as research MP3s. Speaker QA on near-identical full audio is not evidence that the borrowed transition sounds natural.

```python
import token_reuse
print(token_reuse.run(AUK_WORKER, root/'fixtures', root/'diagnostics-N03-token', enable=True))
```

Get `token_reuse.py` from a pinned commit beside `natural11.py`. Only the exact frozen Natural11 data are accepted. A small PCM fade is inside the replaced token and adjacent-sample steps at the cut are logged as hints, not click scores. A real listener must independently check the target, both neighbours, coarticulation, audible clicks and background continuity. This test has no production or naturalness pass field.
