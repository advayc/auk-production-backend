# Audited multi-case research run (not a release score)
Place auk_wsola_suite.py, auk_anchored_wsola.py, and the pinned benchmark/natural11/natural11.py on the Colab Python import path. Install the already pinned AuK package for PCM/ASR/QA utilities and use its exact ASR, speaker model, and fingerprints. Build one suite's frozen fixtures, verify its manifest identity against the fixed manifest (for H, canonical original input rows and generator), and record the manifest SHA externally before an attempt.

```python
from auk_wsola_suite import run, local_native
from auk_reliability.qa import SemanticQAGate
gate = SemanticQAGate(pinned_transcriber, pinned_speaker_callback)
# First replay only, no generation by default:
results = run(fixtures, output, ['N03'], registered_manifest_sha, gate,
              donors={'N03': retained_native_wav})
# Optional separate authorized session: one local TTS model, no retries:
# results = run(fixtures, output, ['N04','N05','N08'], registered_manifest_sha,
#               gate, generate=local_native(server_127_loopback_url, native_model_id), max_calls=3)
```

Natural11 holdouts N04/N05/N08, then the complete fixed suite; separate Historical11 initial H01/H07/H10/H11, then complete historical suite, with H08 an explicit unresolved row under exact input QA. Run a fresh output folder per suite and keep baseline controls and no-score rows. Every row has one donor max and two fixed fade candidates. Never keep searching after the declared batch. Scope is isolated research only, model may fail exact source/no-op/reference/donor/fit and records why. Stop serving the model and preserve evidence after a run. Do not publish audio or merge. A blind listener must hear the entire decoded final MP3, report exact target and neighbors before seeing reference text, then judge naturalness and ambient continuity. Technical passes alone cannot be called 11/11; H08 requires separate evidence and cannot be altered to substitute a case.
