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
