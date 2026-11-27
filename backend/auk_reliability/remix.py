"""Experimental full-line remix with a separate, time-aligned mono background stem.

No separation is done here. Preserve the background samples and reject clipped
mixes. Matching the clip length is not a word-timing or lip-sync guarantee.
"""
import array
import sys
from pathlib import Path

from .core import EditorError, Limits, command
from .transplant import SAMPLE_RATE, _read_mono, _write_mono


def remix_full_line(speech: Path, background: Path, output: Path, *, fit_speech: bool = False) -> dict:
    """Mix PCM16/24kHz stems. A bounded opt-in fits an overlong speech stem in full."""
    voice = _read_mono(speech)
    bed = _read_mono(background)
    original_frames = len(voice)
    delta = original_frames - len(bed)
    if not voice or not bed or abs(delta) > round(0.06 * SAMPLE_RATE):
        raise EditorError('remix_duration_mismatch', 'Speech and background must be within 60 ms.')
    fit_used = False
    voice_gain = 1.0
    if delta > 0 and any(abs(sample) > 1 for sample in voice[len(bed):]):
        if not fit_speech or original_frames / len(bed) > 1.025:
            raise EditorError('remix_audible_tail', 'Cannot cut audible speech to match the background length.')
        # Change the sampling pace of speech only. The rate ratio is small and
        # bounded; this is not pitch preserving and still needs listening review.
        scaled_rate = round(SAMPLE_RATE * original_frames / len(bed))
        raw = command(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(speech),
                       '-af',f'asetrate={scaled_rate},aresample={SAMPLE_RATE}',
                       '-f','f32le','-c:a','pcm_f32le','pipe:1'], timeout=Limits().ffmpeg_timeout, binary=True)
        samples = array.array('f'); samples.frombytes(raw)
        if sys.byteorder != 'little':
            samples.byteswap()
        # Ratio rounding and resampler boundaries can leave a few samples of
        # skew. Absorb at most 0.17 ms; never discard a significant speech tail.
        if not samples or abs(len(samples) - len(bed)) > 4:
            raise EditorError('remix_duration_mismatch', 'Speech fit was more than four samples off the background length.')
        if any(not -2.0 <= sample <= 2.0 for sample in samples):
            raise EditorError('remix_clipping', 'Length fitting produced an out-of-range speech stem.')
        # Leave background samples unscaled. Only adjust speech gain for
        # resampler/stacking headroom, never by more than roughly 1 dB.
        for i, sample in enumerate(samples[:len(bed)]):
            if sample > 0:
                voice_gain = min(voice_gain, (32767 - bed[i]) / (sample * 32768))
            elif sample < 0:
                voice_gain = min(voice_gain, (-32768 - bed[i]) / (sample * 32768))
        if voice_gain < 0.89125:
            raise EditorError('remix_clipping', 'Length fitting needs more than 1 dB of speech headroom.')
        voice = [round(sample * 32768 * voice_gain) for sample in samples]
        fit_used = True
    mixed = [value + (voice[i] if i < len(voice) else 0) for i, value in enumerate(bed)]
    if min(mixed) < -32768 or max(mixed) > 32767:
        raise EditorError('remix_clipping', 'The two stems would clip; no mix was written.')
    _write_mono(output, mixed)
    return {'frames': len(bed), 'speech_frames': original_frames, 'background_gain': 1.0,
            'speech_adjustment_frames': -delta, 'speech_rate_fit': fit_used,
            'speech_original_to_target_ratio': original_frames / len(bed),
            'speech_gain': voice_gain, 'peak_pcm16': max(map(abs, mixed))}
