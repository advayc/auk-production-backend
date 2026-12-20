# Natural11: real-speech short-word remix test

This is a **new** benchmark, not the engineer's original 11 clips. It uses 11 bounded, one-word edits on 10 English speakers from the licensed **CSTR VCTK Corpus v0.92**. It covers café and music backgrounds, repeated words (with the exact occurrence fixed), and short words like `and`, `or`, `the`, `a`, and `in`. Each source is a real human recording, not synthesized speech. The added café/music is generated from the repo's reproducible recipes. Seven mixes use the original café recipe confirmed against the repository WAV at 48 kHz; four use the repository's music-bed synthesis applied to the selected VCTK recordings. Voice and bed are then downsampled together and stored as aligned mono PCM16 24 kHz PCM. Every test's original mix is exactly its two stored stems summed together. This is the **separate, aligned-stems** path, not arbitrary source separation from a flattened input.

## Reproduce the inputs (CPU, no network)

Use a checkout of the AuK repo and Python 3.11+ with NumPy and SciPy. FFmpeg/FFprobe are needed for export/listening checks. Run from the repository root, and generate WAVs outside the checkout.

```sh
python benchmark/natural11/natural11.py build . /tmp/auk-natural11-fixtures
python benchmark/natural11/natural11.py verify /tmp/auk-natural11-fixtures
cmp benchmark/natural11/fixtures/natural11.json /tmp/auk-natural11-fixtures/natural11.json
```

The script checks source and recipe hashes and the 11 manifest definitions. The distributed `natural11.json` is the frozen reference. Check its byte match to the regenerated manifest when using the same Python/NumPy/SciPy environment; if a library produces different hashes, record versions and report it before comparative testing. `11/11 fixture integrity` is **not** an inference result.

## Run through the candidate Colab

Start the patched candidate notebook and finish setup steps 1–3. Only start a GPU runtime with the owner's approval. Extract the script and `fixtures/` into one private working folder. Copy the following to a new Colab code cell, change only the case ID and working path, then audition the proposed cut. Nothing below runs all 11 or automatically approves a cut.

```python
from pathlib import Path
import sys
from IPython.display import Audio, display

base = Path("/content/auk-natural11")
sys.path.insert(0, str(base))
import natural11

case_id = "N01"
job = natural11.prepare_review(AUK_WORKER, base / "fixtures", base / "runs", case_id)
print("Review this old phrase:", job["before"], " → ", job["after"])
print("Ordinal:", job["case"]["occurrence_1based"], "of", job["case"]["old_word_count"])
for i, c in enumerate(job["candidates"]):
    print(i, c["start"], c["end"])
    display(Audio(filename=c["path"], normalize=False))
```

If source ASR differs, the helper uses the VCTK source transcript; it never invents timing or silently widens the cut. You can pass the notebook's acoustic aligner to `prepare_review(..., aligner=aligner)` when available. If an audible boundary needs adjusting, use `job["session"].review_candidates(job["before"], start_adjust_seconds=..., end_adjust_seconds=...)`, then listen again. Do not click through a cut with audible neighbours missing, wrong target, or duration below the 0.5s policy floor. Record it unresolved if it cannot be safely bounded.

Only after you heard and accepted that particular candidate, set its index, put your name or initials in the cell, and explicitly set the flag. Use a new run directory for comparisons; existing case evidence is never overwritten.

```python
selection = 0
reviewer = ""
listened_and_approved = False
report = natural11.run_reviewed(
    AUK_WORKER, job, job["candidates"][selection],
    reviewer=reviewer, confirm_listened=listened_and_approved, seed=42,
)
print(report)
```

This calls the existing production transcript worker and then the real MP3 exporter. It saves per-attempt metadata, the independently checked dry/mix WAVs and the final 48 kHz mono MP3 for successes. If no valid edited output is produced, the test stays failed or unresolved. Compare first-try and capped-retry results separately. Don't substitute a different case or seed after seeing the run.

## Score the delivered audio, independently

```sh
python natural11.py blind fixtures runs listener-review private-blind-key.json
# Give only listener-review/ to a reviewer. Do not show case targets or the key.
python natural11.py score fixtures runs listener-review private-blind-key.json listener-review/reviews.csv
```

The blinded folder includes source/no-op controls and all available final MP3s. First write exactly what you hear, including other occurrences of the old word. Record uncertainty as `?`, not the expected word. Next listen for speaker consistency, timing/stress, clipped consonants, clicks, abrupt pauses, and music/ambient drops; each pass field uses the literal word `pass` or `fail`. If needed, compare with the matched source only after locking the blind transcript, at the same playback gain. The exact sentence must contain the new word in the requested position and preserve every other word. Naturalness, same-bed listening, and an independent bit-exact lossless check (edited mix minus edited dry = original bed at every sample) must each pass. Audio outside the reviewed interval must remain PCM-identical; this is a WAV requirement, not an MP3 byte-comparison. The listener hears the same MP3 the user would receive. The source controls show whether listeners can hear ambiguous unedited speech or are guessing the expected edit. No score is evidence of actual audio quality until the real worker ran and a human completed the listening review.

## Attribution

Junichi Yamagishi, Christophe Veaux, and Kirsten MacDonald. *CSTR VCTK Corpus: English Multi-speaker Corpus for CSTR Voice Cloning Toolkit (version 0.92)*. University of Edinburgh, 2019. [Dataset DOI](https://doi.org/10.7488/ds/2645) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example inputs are modified (resampled, gain-adjusted, combined with generated backgrounds). No customer audio is included. This dataset's license does not grant commercial rights to the separately licensed Qwen/AuK model stack; preserve the notebook safeguards.

For the separate locked Instinct fixture rerun, see [Historical11](HISTORICAL11.md).
