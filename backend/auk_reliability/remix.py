"""Exact sample-aligned dry-voice replacement over a supplied original bed."""
from pathlib import Path
import array
import math
import wave

from .core import EditorError, sha256_file
from .transplant import SAMPLE_RATE, _read_mono, _write_mono


def check_bed_format(voice_path, bed_path):
    """Reject invalid stems before starting model inference."""
    try:
        with wave.open(str(voice_path)) as voice, wave.open(str(bed_path)) as bed:
            for stream in (voice, bed):
                if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, SAMPLE_RATE):
                    raise EditorError('remix_input_invalid', 'Remix inputs must be mono PCM16 24 kHz WAVs.')
            if bed.getnframes() != voice.getnframes():
                raise EditorError('remix_frame_mismatch', 'Dry voice and original bed must have matching frame counts.')
    except (OSError, EOFError, wave.Error) as exc:
        raise EditorError('remix_input_invalid', 'Remix needs readable dry-voice and background WAV files.') from exc


def remix_aligned_bed(original_voice, edited_voice, bed_path, output, start, end):
    """Add the original bed at unity gain; do not shift, truncate or normalize it.

    All inputs must already be sample-aligned mono PCM16 24 kHz WAVs. This is
    not source separation and must not be run on an already mixed voice input.
    Fail on clipping rather than quietly changing the supplied bed's gain.
    """
    inputs = tuple(map(Path, (original_voice, edited_voice, bed_path)))
    out = Path(output)
    if out.resolve() in {path.resolve() for path in inputs}:
        raise EditorError('remix_over_input', 'Remix output must not overwrite any input.')
    try:
        bed_sha = sha256_file(inputs[2])
        original, edited, bed = map(_read_mono, inputs)
        if sha256_file(inputs[2]) != bed_sha:
            raise EditorError('remix_bed_changed', 'The original bed changed while it was read.')
    except (FileNotFoundError, PermissionError, EOFError, wave.Error) as exc:
        raise EditorError('remix_input_invalid', 'Read three aligned PCM16 24 kHz mono WAV files.') from exc
    frames = len(original)
    if not frames or not len(edited) == len(bed) == frames:
        raise EditorError('remix_frame_mismatch', 'Dry voice, edited voice, and original bed must have identical frame counts.')
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= frames / SAMPLE_RATE):
        raise EditorError('remix_invalid_interval', 'The verified edit interval must be within the dry recording.')
    lo, hi = int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)
    if original[:lo] != edited[:lo] or original[hi:] != edited[hi:]:
        raise EditorError('remix_outside_changed', 'Dry voice changed outside the verified interval.')
    if original[lo:hi] == edited[lo:hi]:
        raise EditorError('remix_no_voice_change', 'The edit did not change any voice samples.')
    mixed = array.array('h')
    for voice, background in zip(edited, bed):
        sample = voice + background
        if not -32768 <= sample <= 32767:
            raise EditorError('remix_clipping', 'The mix would clip. Supply an original bed and dry stem with enough headroom.')
        mixed.append(sample)
    _write_mono(out, mixed)
    return {'method': 'aligned_dry_voice_plus_original_bed_at_unity_gain',
            'frames': frames, 'sample_rate': SAMPLE_RATE,
            'bed_sha256': bed_sha, 'mix_sha256': sha256_file(out),
            'dry_voice_outside_interval_exact': True,
            'automatic_transcript_qa_applies_to': 'edited dry voice',
            'final_mixed_listening_review': 'unscored'}
