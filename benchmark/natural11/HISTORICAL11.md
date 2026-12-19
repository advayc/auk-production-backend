# Historical11: rerun the locked Instinct fixtures separately

The [frozen Instinct manifest](fixtures/historical_function_words.json) is copied
byte for byte from recovery commit
[`e801cb0`](https://github.com/advayc/auk-production-backend/tree/e801cb0f0c51a08943c53c39a768875db21cb22c).
It uses 11 fixed word replacements and real VCTK recordings, not the engineer's
private staging clips. It is also distinct from [Natural11](README.md), which
uses a different case list with music and café beds.

**Historical result: 8/11 automatic checks**, as reported in Instinct's handoff.
That was a whole-line re-speak plus synthetic-bed remix; it is not a listening
score. No new result replaces it. Cases 7, 8 and 10 were not automatic passes.
Research alternatives for 7 and 8 are not substitutes for these frozen rows.

From the repository root with the backend installed, FFmpeg and NumPy/SciPy:

```sh
python benchmark/natural11/historical11.py . /tmp/auk-historical11-fixtures
python benchmark/natural11/natural11.py verify /tmp/auk-historical11-fixtures
```

The adapter checks the original manifest and source PCM-file hashes, keeps the
index and both transcripts fixed, and recreates the legacy 24 kHz dry
preparation and deterministic bed at its original level. The program does not
start a model, download audio, or run the historical benchmark. It writes the
shared harness manifest format (`natural11.json`) into a *separate* generated
folder; historical cases are labeled H01–H11.

Use the [review and scoring procedure](README.md#run-through-the-candidate-colab)
with this fixture folder and an independent run directory, and set the case ID
to e.g. `H01`. The new worker uses a reviewed **localized** cut and the same
original bed, not whole-line regeneration or silent auto-widening. Cases 7, 8
and 10 should be reported separately. If hearing the real recording doesn't
support frozen source text or if the proposed cut doesn't contain the right
word and intact neighbors, mark it unresolved; don't change the transcript
conditions or stretch the authorized cut to obtain a pass. The frozen
manifest's checksum and repeat indexes are never changed by the adapter.

No generated WAVs, MP3s, listener data, or historical outputs are committed.
Source VCTK files already present in the repository retain their corpus
attribution ([vers. 0.92, CC BY 4.0](README.md#attribution)).
