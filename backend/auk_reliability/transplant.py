"""ASR-guided generative transplant for transcript_editor inserts.

Why this exists: whole-clip insert generations often speak the edited phrase
correctly and then restart the sentence from the anchor ("I managed really,
I managed to take her ... by surprise, by surprise."). The words the user
asked for are present and cleanly spoken; the defect is the duplicated
restart. The transplant keeps only the cleanly spoken [anchor + insert]
phrase span from the full-context generation and splices it into the
original recording in place of the anchor, so the rest of the sentence
stays the original audio.

Honesty contract:
- Outside the replaced span the original PCM is preserved byte-exact. The
  tail may shift in time when the patch length differs from the source
  span; its samples are identical, only their position moves.
- Word spans come from ASR word timestamps with explicit padding. A span
  that is missing or occurs more than once fails closed with an
  EditorError; nothing is guessed.
- A transplant candidate must pass the same automatic QA gates as a direct
  generation before it is selected. An exact ASR transcript match on the
  candidate proves word correctness only, never naturalness, join
  inaudibility, or phrase-level voice match; human listening review is
  still required (the result remains review-pending).
"""
from __future__ import annotations
import array, wave
from pathlib import Path
from .core import EditorError, Limits, normalized_tokens, measure_signal, sha256_file

SAMPLE_RATE = 24000
DEFAULT_PAD_PRE_SECONDS = 0.06
DEFAULT_PAD_POST_SECONDS = 0.12
DEFAULT_CROSSFADE_MS = 25


def _read_mono(path: Path) -> array.array:
    with wave.open(str(path)) as stream:
        if stream.getnchannels() != 1 or stream.getsampwidth() != 2 or stream.getframerate() != SAMPLE_RATE:
            raise EditorError('wrong_output_format', 'Transplant needs mono PCM16 24kHz audio.')
        return array.array('h', stream.readframes(stream.getnframes()))


def _write_mono(path: Path, samples) -> None:
    with wave.open(str(path), 'wb') as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(SAMPLE_RATE)
        stream.writeframes(array.array('h', samples).tobytes())


def _word_tokens(observed: dict) -> list[dict]:
    words = observed.get('words') if isinstance(observed, dict) else None
    if not isinstance(words, list):
        raise EditorError('transplant_alignment_unavailable', 'ASR did not return word timestamps; cannot align a transplant safely.')
    out = []
    for entry in words:
        tokens = normalized_tokens(str(entry.get('word', '')))
        if not tokens:
            continue
        start, end = entry.get('start'), entry.get('end')
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)) or not end > start >= 0:
            raise EditorError('transplant_alignment_unavailable', 'ASR word timestamps are missing or invalid.')
        out.append({'token': ' '.join(tokens), 'start': float(start), 'end': float(end)})
    if not out:
        raise EditorError('transplant_alignment_unavailable', 'ASR returned no words.')
    return out



def _borrowed_room_fit(source_words, gen_words, generation_samples,
                       prefix, suffix, s1i, m, start, end,
                       lo_f, hi_f, prev_f, w0f, pad_pre, pad_post, crossfade, *, strict_outer_room=False):
    """Fit a packed donor whose words are
    shorter than the in-interval cut but lack adjacent natural room tone.

    The legacy broad search remains experimental and opt-in. Session-measured
    use requires bound neighbor limits and strict_outer_room validation.

    Assembles patch = verified_room(pre) + donor words + verified_room(post).
    The donor word region is copied byte-exact (never faded, never clipped);
    crossfades sit inside the room segments only. Room must be VERIFIED
    low-energy donor audio (before the first / after the last donor word,
    rms <= 5% of donor speech rms); it is tiled with internal crossfades when
    shorter than needed. Refuses (returns None) when the span does not fit
    lengthwise, when slack is too small to keep external crossfades out of
    the words, or when no verified room exists."""
    import numpy as _np
    SR = SAMPLE_RATE
    gen = _np.asarray(generation_samples, dtype=_np.int32)
    xf = int(crossfade)
    first_w = gen_words[prefix]
    # donor speech rms across the full word span of the generation
    g_all0 = int(gen_words[0]['start'] * SR); g_all1 = int(gen_words[-1]['end'] * SR)
    speech = gen[g_all0:g_all1]
    if len(speech) == 0:
        return None
    speech_rms = float(_np.sqrt((speech ** 2).mean()))
    if speech_rms <= 0:
        return None
    # Verified room = the longest contiguous low-energy run in the donor
    # (25ms windows at <= 5% of donor speech rms, never digital silence).
    # Energy-profiled, not word-timing-based: ASR word starts often absorb
    # the true pre-speech room (donor B: 125ms head room inside "word" 0.0).
    win = int(0.025 * SR)
    if len(gen) < win:
        return None
    thresh = 0.05 * speech_rms
    prof = [float(_np.sqrt((gen[i:i + win] ** 2).mean())) for i in range(0, len(gen) - win, win)]
    runs = []
    cur = None
    for i, r in enumerate(prof):
        outside_speech = (i + 1) * win <= g_all0 or i * win >= g_all1
        # A timestamp may absorb the donor's silent lead-in. Only quantization-
        # floor samples (peak <= 2 PCM16 units, below -84 dBFS) may override
        # that speech exclusion. Quiet consonants at normal levels cannot.
        quantization_floor = bool(_np.max(_np.abs(gen[i*win:(i+1)*win])) <= 2)
        if 0 < r <= thresh and (not strict_outer_room or outside_speech or quantization_floor):
            if cur is None:
                cur = i
        else:
            if cur is not None:
                runs.append((cur * win, i * win)); cur = None
    if cur is not None:
        runs.append((cur * win, len(prof) * win))
    runs = [(a, b) for a, b in runs if b - a > xf]
    if not runs:
        return None  # no verified room: refuse
    a, b = max(runs, key=lambda ab: ab[1] - ab[0])
    room_src = gen[a:b]
    def _room(n):
        out = room_src.copy()
        while len(out) < n + xf:
            t = _np.linspace(0, _np.pi, xf); ca = (_np.cos(t) + 1) / 2
            blend = (out[-xf:] * ca + room_src[:xf] * (1 - ca)).astype(_np.int32)
            out = _np.concatenate([out[:-xf], blend, room_src[xf:]])
        return out[:n]
    for extra in range(0, suffix + 1):
        s1e = s1i + extra
        e1 = m - suffix + extra
        if s1e > len(source_words) or e1 > m:
            break
        sw1 = source_words[s1e - 1]
        if sw1['end'] > end + 0.05:
            break
        w1f_e = int(sw1['end'] * SR)
        nxt = source_words[s1e]['start'] if s1e < len(source_words) else None
        next_f_e = int(nxt * SR) if nxt is not None else None
        cut0_e = max(w0f - int(pad_pre * SR), lo_f, prev_f)
        cut1_e = min(w1f_e + int(pad_post * SR), hi_f, next_f_e) if next_f_e is not None else min(w1f_e + int(pad_post * SR), hi_f)
        if cut1_e <= cut0_e:
            break
        cut_frames_e = cut1_e - cut0_e
        d0 = int(gen_words[prefix]['start'] * SR); d1 = int(gen_words[e1 - 1]['end'] * SR)
        word_frames = d1 - d0
        if word_frames > cut_frames_e:
            continue  # length still fails; borrowed room cannot fix that
        slack = cut_frames_e - word_frames
        pre = slack // 2; post = slack - pre
        if pre < xf or post < xf:
            return None  # external crossfades would touch word audio: refuse
        patch = _np.concatenate([_room(pre), gen[d0:d1], _room(post)]).tolist()
        return {'cut0': cut0_e, 'cut1': cut1_e, 'extra': extra, 'patch': patch,
                'g_span': [round(d0 / SR, 3), round(d1 / SR, 3)],
                'room_source_seconds': [a / SR, b / SR],
                'room_rms_ratio': float(_np.sqrt((room_src ** 2).mean())) / speech_rms,
                'strict_room_validation': strict_outer_room,
                'room_peak_pcm16': int(_np.max(_np.abs(room_src)))}
    return None


def _find_unique_span(tokens: list[str], phrase: list[str], label: str) -> tuple[int, int]:
    n = len(phrase)
    hits = [i for i in range(len(tokens) - n + 1) if tokens[i:i + n] == phrase]
    if len(hits) != 1:
        raise EditorError('transplant_span_ambiguous',
                          f'{label} must occur exactly once for a safe transplant; found {len(hits)}.')
    return hits[0], hits[0] + n


def _ramp_join(head_last: int, segment: list[int], tail_first: int, crossfade: int) -> list[int]:
    """Smooth the patch edges toward the boundary sample values. Only patch
    samples are modified, so the kept original audio stays byte-exact."""
    segment = list(segment)
    m = min(crossfade, len(segment) // 2)
    for k in range(m):
        t = (k + 1) / (m + 1)
        segment[k] = round(head_last * (1 - t) + segment[k] * t)
        segment[len(segment) - 1 - k] = round(tail_first * (1 - t) + segment[len(segment) - 1 - k] * t)
    return segment


def _flat_word_tokens(observed: dict) -> list[dict]:
    """One entry per normalized token; multi-token ASR words are split with
    linearly interpolated timestamps so indices align with
    normalized_tokens(full text)."""
    flat = []
    for entry in _word_tokens(observed):
        parts = entry['token'].split(' ')
        if len(parts) == 1:
            flat.append(entry)
            continue
        step = (entry['end'] - entry['start']) / len(parts)
        for k, part in enumerate(parts):
            flat.append({'token': part, 'start': entry['start'] + k * step,
                         'end': entry['start'] + (k + 1) * step})
    return flat


def _splice_replace(source_samples, cut0: int, cut1: int, patch: list[int],
                    crossfade: int, output: Path) -> None:
    """Replace source[cut0:cut1] with patch (length may differ). Audio outside
    the span stays byte-exact; the tail is time-shifted, never altered."""
    head = source_samples[:cut0].tolist()
    tail = source_samples[cut1:].tolist()
    patch = _ramp_join(head[-1] if head else 0, list(patch), tail[0] if tail else 0, crossfade)
    _write_mono(output, head + patch + tail)
    saved = _read_mono(output).tolist()
    if saved[:cut0] != head:
        raise EditorError('outside_segment_changed', 'Transplant altered audio before the replaced span.')
    if tail and saved[len(saved) - len(tail):] != tail:
        raise EditorError('outside_segment_changed', 'Transplant altered audio after the replaced span.')


def insert_transplant(source: Path, generation: Path, transcriber, anchor: str, text: str,
                      position: str, output: Path, *, pad_pre: float = DEFAULT_PAD_PRE_SECONDS,
                      pad_post: float = DEFAULT_PAD_POST_SECONDS,
                      crossfade_ms: int = DEFAULT_CROSSFADE_MS) -> dict:
    """Build an insert candidate: generation's [anchor+text] (after) or
    [text+anchor] (before) span replaces source's [anchor] span.

    Fails closed with EditorError on any ambiguity. Returns span metadata
    for the attempt record."""
    if position not in ('before', 'after'):
        raise EditorError('transplant_span_ambiguous', 'Insert transplant needs position before|after.')
    anchor_tokens = normalized_tokens(anchor)
    insert_tokens = normalized_tokens(text)
    if not anchor_tokens or not insert_tokens:
        raise EditorError('transplant_span_ambiguous', 'Anchor and insert text must be nonempty.')
    source_observed = transcriber(Path(source))
    generation_observed = transcriber(Path(generation))
    source_words = _word_tokens(source_observed)
    generation_words = _word_tokens(generation_observed)
    source_tokens = [w['token'] for w in source_words]
    generation_tokens = [w['token'] for w in generation_words]
    phrase = anchor_tokens + insert_tokens if position == 'after' else insert_tokens + anchor_tokens
    gs = _find_unique_span(generation_tokens, phrase, 'The anchor+insert phrase in the generation')
    ss = _find_unique_span(source_tokens, anchor_tokens, 'The anchor in the source')
    duration = len(_read_mono(generation)) / SAMPLE_RATE
    prev_end = generation_words[gs[0] - 1]['end'] if gs[0] else 0.0
    next_start = generation_words[gs[1]]['start'] if gs[1] < len(generation_words) else duration
    # Join padding carries room tone only - never a neighboring generation
    # word's audio. A sentence-restart onset inside pad_post contaminated a
    # salvage join and the following source word was lost at the seam.
    # ...but never let a neighbor clamp truncate the phrase words themselves
    # (overlapping ASR word times): the anchor+insert span stays fully covered.
    g0 = min(max(0.0, generation_words[gs[0]]['start'] - pad_pre, prev_end), generation_words[gs[0]]['start'])
    g1 = max(min(duration, generation_words[gs[1] - 1]['end'] + pad_post, next_start), generation_words[gs[1] - 1]['end'])
    src_dur = len(_read_mono(source)) / SAMPLE_RATE
    s_prev_end = source_words[ss[0] - 1]['end'] if ss[0] else 0.0
    s_next_start = source_words[ss[1]]['start'] if ss[1] < len(source_words) else src_dur
    # The cut never eats a neighboring source word: when words run together,
    # pad_post would otherwise amputate the next word's onset (the /t/ burst
    # of a following 'to' was lost this way in a run-3 salvage candidate).
    # The anchor words themselves are always fully cut: a neighbor clamp only
    # shrinks padding, never the anchor span (overlapping ASR word times).
    s0 = min(max(0.0, source_words[ss[0]]['start'] - pad_pre, s_prev_end), source_words[ss[0]]['start'])
    s1 = max(min(src_dur, source_words[ss[1] - 1]['end'] + pad_post, s_next_start), source_words[ss[1] - 1]['end'])
    source_samples = _read_mono(source)
    generation_samples = _read_mono(generation)
    cut0, cut1 = int(s0 * SAMPLE_RATE), int(s1 * SAMPLE_RATE)
    patch = generation_samples[int(g0 * SAMPLE_RATE):int(g1 * SAMPLE_RATE)].tolist()
    if not patch:
        raise EditorError('transplant_span_ambiguous', 'Aligned patch is empty.')
    _splice_replace(source_samples, cut0, cut1, patch, int(SAMPLE_RATE * crossfade_ms / 1000), output)
    signal = measure_signal(output, Limits())
    if signal['rms_dbfs'] <= -100:
        raise EditorError('silent_output', 'Transplant candidate is effectively silent.')
    if signal['peak'] > 1.001:
        raise EditorError('out_of_range_output', 'Transplant candidate exceeds full scale.')
    info = {'method': 'asr_guided_transplant', 'operation': 'insert',
            'generation_span_seconds': [round(g0, 3), round(g1, 3)],
            'source_span_seconds': [round(s0, 3), round(s1, 3)],
            'pad_pre_seconds': pad_pre, 'pad_post_seconds': pad_post,
            'crossfade_ms': crossfade_ms,
            'outside_pcm': 'byte-exact outside replaced span; tail time-shifted by patch delta',
            'candidate_sha256': sha256_file(output),
            'note': 'Word correctness gated by ASR exact match; naturalness and joins need human listening review.'}
    return info


def localized_transplant(source: Path, generation: Path, transcriber, start: float, end: float,
                         source_text: str, edited_text: str, output: Path, *,
                         pad_pre: float = DEFAULT_PAD_PRE_SECONDS,
                         pad_post: float = DEFAULT_PAD_POST_SECONDS,
                         crossfade_ms: int = DEFAULT_CROSSFADE_MS,
                         allow_borrowed_room: bool = False,
                         measured_span: list | None = None,
                         reviewed_span: dict | None = None,
                         auto_widen_seconds: float = 0.0) -> dict:
    """Localized edit with a full-context donor.

    The generation is produced from the WHOLE clip (speaker context intact);
    only the changed phrase region - found by diffing the human-checked
    source and edited transcripts, then ASR-aligned on the source - is
    transplanted inside the caller's verified [start, end] interval.
    Unchanged words that share the interval keep their original PCM. The
    checked interval is fixed-duration: the donor patch must fit the source
    cut frame-exact (no time stretch, no padding of speech, no tail shift),
    and the cut itself - changed words plus join padding - is clamped
    strictly inside [start, end] so everything outside the interval remains
    the original PCM, byte-exact and unmoved. A patch that cannot fit fails
    closed ('transplant_duration_mismatch'): a longer localized edit needs a
    wider verified interval or whole_clip scope. When auto_widen_seconds > 0
    (owner-approved bounded auto-widen), the fit is retried with the interval
    grown outward in 0.25 s steps up to that cap per side before failing
    closed: the cut still never crosses a neighbor word (ASR bounds remain the
    hard guard), only room tone outside the requested interval is regenerated,
    duration stays frame-exact, and the effective interval is reported. Fails
    closed when the
    generation's ASR transcript is
    not already an exact match for the edited text (the unchanged QA gate
    requires that anyway) or the diff is degenerate."""
    source_tokens = normalized_tokens(source_text)
    edited_tokens = normalized_tokens(edited_text)
    if not source_tokens or source_tokens == edited_tokens:
        raise EditorError('transplant_span_ambiguous', 'Localized transplant needs a real text change.')
    prefix = 0
    while prefix < min(len(source_tokens), len(edited_tokens)) and source_tokens[prefix] == edited_tokens[prefix]:
        prefix += 1
    suffix = 0
    while (suffix < min(len(source_tokens), len(edited_tokens)) - prefix
           and source_tokens[len(source_tokens) - 1 - suffix] == edited_tokens[len(edited_tokens) - 1 - suffix]):
        suffix += 1
    if prefix == 0 and suffix == 0:
        raise EditorError('transplant_span_ambiguous', 'Changed span touches both edges; use whole_clip scope.')
    observed = transcriber(Path(generation))
    gen_words = _flat_word_tokens(observed)
    gen_tokens = [w['token'] for w in gen_words]
    if gen_tokens != edited_tokens:
        raise EditorError('transplant_generation_mismatch',
                          'Generation transcript does not exactly match the edited text; no safe transplant span.')
    m = len(edited_tokens)
    duration = len(_read_mono(generation)) / SAMPLE_RATE
    if m - suffix > prefix:
        g0 = max(0.0, gen_words[prefix]['start'] - pad_pre)
        g1 = min(duration, gen_words[m - suffix - 1]['end'] + pad_post)
    else:
        # Pure deletion: the patch is the generation's natural gap between the
        # kept words, so the join carries room tone instead of a hard cut.
        left = gen_words[prefix - 1]['end'] if prefix else 0.0
        right = gen_words[prefix]['start'] if prefix < m else duration
        g0 = max(0.0, left - pad_pre)
        g1 = min(duration, right + pad_post)
    source_samples = _read_mono(source)
    generation_samples = _read_mono(generation)
    total = len(source_samples)
    if not (0 <= start < end <= total / SAMPLE_RATE):
        raise EditorError('transplant_span_ambiguous', 'Verified interval is outside the recording.')
    changed_source = source_tokens[prefix:len(source_tokens) - suffix]
    crossfade = int(SAMPLE_RATE * crossfade_ms / 1000)
    widen_note = None
    if changed_source:
        # The verified interval authorizes the edit region; the cut is
        # narrowed to the changed words inside it so unchanged
        # words that share the interval (e.g. 'team' next to 'better') keep
        # their original PCM. The cut - words plus join padding - is clamped
        # strictly inside the interval and never clips a neighboring word.
        # Any ambiguity fails closed.
        if measured_span is not None:
            # Corrected-transcript flow: the bound session evidence carries the
            # aligner-MEASURED timings of the changed words (MAC-verified upstream).
            # ASR re-transcription cannot locate these words when its
            # misrecognition is the very reason for the correction, so measured
            # timings replace the ASR search. Token identity is still checked.
            if len(measured_span) != len(changed_source):
                raise EditorError('transplant_span_ambiguous',
                                  'Measured span word count differs from the changed source words.')
            for tok, entry in zip(changed_source, measured_span):
                if normalized_tokens(str(entry.get('word', ''))) != [tok]:
                    raise EditorError('transplant_span_ambiguous',
                                      'Measured span words diverge from the changed source words.')
            w0 = {'start': float(measured_span[0]['start']), 'end': float(measured_span[0]['end'])}
            w1 = {'start': float(measured_span[-1]['start']), 'end': float(measured_span[-1]['end'])}
            # Neighbor PCM protection without ASR words: the measured timings carry
            # the alignment score upstream (low scores forced human review), and the
            # cut stays clamped inside the verified interval either way.
            source_words = None
            if reviewed_span is not None:
                # The worker has MAC-verified this selected context. Independently
                # check token positions and acoustic bounds before using it for fit.
                def invalid_context():
                    raise EditorError('transplant_span_ambiguous',
                                      'Reviewed context does not match the selected source words and bounds.')
                if not isinstance(reviewed_span, dict):
                    invalid_context()
                offset = reviewed_span.get('source_token_start')
                entries = reviewed_span.get('words')
                if type(offset) is not int or offset < 0 or not isinstance(entries, list) or not entries:
                    invalid_context()
                context_words = []
                for entry in entries:
                    if not isinstance(entry, dict):
                        invalid_context()
                    tokens = normalized_tokens(str(entry.get('word', '')))
                    try:
                        a, b = float(entry['start']), float(entry['end'])
                    except (KeyError, TypeError, ValueError):
                        invalid_context()
                    if len(tokens) != 1 or not start <= a < b <= end:
                        invalid_context()
                    if context_words and a < context_words[-1]['end']:
                        invalid_context()
                    context_words.append({'token': tokens[0], 'start': a, 'end': b})
                if [w['token'] for w in context_words] != source_tokens[offset:offset + len(entries)]:
                    invalid_context()
                s0i = prefix - offset
                s1i = s0i + len(changed_source)
                if not 0 <= s0i < s1i <= len(context_words):
                    invalid_context()
                for actual, bound in zip(context_words[s0i:s1i], measured_span):
                    if actual['start'] != float(bound['start']) or actual['end'] != float(bound['end']):
                        invalid_context()
                try:
                    outer_prev = float(reviewed_span['previous_word_end'])
                    outer_next = float(reviewed_span['next_word_start'])
                except (KeyError, ValueError, TypeError):
                    invalid_context()
                if not (0 <= outer_prev <= context_words[0]['start'] and
                        context_words[-1]['end'] <= outer_next <= total / SAMPLE_RATE):
                    invalid_context()
                source_words = context_words
                w0, w1 = source_words[s0i], source_words[s1i - 1]
        else:
            source_words = _flat_word_tokens(transcriber(Path(source)))
            stokens = [w['token'] for w in source_words]
            s0i, s1i = _find_unique_span(stokens, changed_source, 'The changed source words')
            w0, w1 = source_words[s0i], source_words[s1i - 1]
        if w0['start'] < start - 0.05 or w1['end'] > end + 0.05:
            raise EditorError('transplant_span_ambiguous',
                              'Changed words are not inside the verified interval.')
        lo_f, hi_f = int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)
        if source_words is not None:
            prev_end = source_words[s0i - 1]['end'] if s0i else (outer_prev if reviewed_span is not None else 0.0)
            next_start = source_words[s1i]['start'] if s1i < len(source_words) else (outer_next if reviewed_span is not None else total / SAMPLE_RATE)
        else:
            # Without ASR neighbor words, the verified interval boundaries are the
            # only neighbor protection: padding never extends past them.
            prev_end = max(start, float(measured_span[0].get('previous_word_end', start)))
            next_start = min(end, float(measured_span[-1].get('next_word_start', end)))
        prev_f, next_f = int(prev_end * SAMPLE_RATE), int(next_start * SAMPLE_RATE)
        w0f, w1f = int(w0['start'] * SAMPLE_RATE), int(w1['end'] * SAMPLE_RATE)
        cut0 = max(w0f - int(pad_pre * SAMPLE_RATE), lo_f, prev_f)
        cut1 = min(w1f + int(pad_post * SAMPLE_RATE), hi_f, next_f)
        if cut0 > w0f or cut1 < w1f or cut1 <= cut0:
            raise EditorError('transplant_span_ambiguous',
                              'No room for the changed words inside the verified interval.')
        cut_frames = cut1 - cut0
        if m - suffix > prefix:
            # Replace: the donor patch must fit the cut frame-exact. Only the
            # amount of surrounding donor room tone flexes; the donor's spoken
            # words are never trimmed, stretched or padded. When the donor
            # words are longer than the default cut, the cut grows into the
            # room tone left inside the interval (never into neighbor words,
            # never past the interval) before failing closed.
            # Fit search over span width: try the changed words alone first
            # (unchanged behavior), then widen the span with trailing EQUAL
            # words that sit fully inside the verified interval (multi-word
            # donor context). Widening never crosses the interval, never
            # changes the text (trailing words are token-identical), and
            # keeps outside-interval PCM byte-exact; the included neighbor
            # words are re-generated donor audio of the SAME words and the
            # candidate still faces the unchanged full QA gate. The smallest
            # fitting span wins; anything that cannot fit fails closed.
            fitted = None
            widen_used = 0.0
            if source_words is None:
                # Measured-timing mode has no ASR neighbor words, so widening into a
                # trailing equal word is unavailable. The BASE cut still gets the full
                # fit computation: donor words plus as much surrounding donor room tone
                # as fits inside the interval-clamped cut (neighbor protection here is
                # the verified interval itself: prev_f/next_f are the interval bounds).
                # Donor words longer than the interval allows fail closed below -
                # never trimmed, stretched or padded.
                d0 = int(gen_words[prefix]['start'] * SAMPLE_RATE)
                d1 = int(gen_words[m - suffix - 1]['end'] * SAMPLE_RATE)
                word_frames = d1 - d0
                cut0_b, cut1_b = cut0, cut1
                cut_frames_b = cut_frames
                grow = 0
                if word_frames > cut_frames_b:
                    grow = word_frames - cut_frames_b
                    add = min(grow, min(hi_f, next_f) - cut1_b)
                    cut1_b += add; grow -= add
                    add = min(grow, cut0_b - max(lo_f, prev_f))
                    cut0_b -= add; grow -= add
                    cut_frames_b = cut1_b - cut0_b
                if grow <= 0:
                    slack = cut_frames_b - word_frames
                    prev_g_end = int(gen_words[prefix - 1]['end'] * SAMPLE_RATE) if prefix else 0
                    next_g_start = int(gen_words[m - suffix]['start'] * SAMPLE_RATE) if m - suffix < m else len(generation_samples)
                    room_pre = d0 - prev_g_end
                    room_post = next_g_start - d1
                    if slack <= room_pre + room_post:
                        # Same slack distribution as the ASR path: pad_pre is capped
                        # by slack so pad_post never goes negative (a negative pad_post
                        # would silently clip the donor word tail).
                        pad_pre_f = min(int(pad_pre * SAMPLE_RATE), room_pre, slack)
                        if slack - pad_pre_f > room_post:
                            pad_pre_f = slack - room_post
                        pad_post_f = slack - pad_pre_f
                        p0 = d0 - pad_pre_f
                        fitted = (cut0_b, cut1_b, p0, 0,
                                  [round(p0 / SAMPLE_RATE, 3), round((p0 + cut_frames_b) / SAMPLE_RATE, 3)])
            else:
                def _fit_span(eff_lo_f, eff_hi_f, eff_end):
                    # One fit search at the given effective interval bounds.
                    # Neighbor-word ASR bounds (prev_f/next_f) remain the hard
                    # guard: the cut never clips a neighbor word no matter how
                    # wide the interval is allowed to grow.
                    for extra in range(0, suffix + 1):
                        s1e = s1i + extra
                        e1 = m - suffix + extra
                        if s1e > len(source_words) or e1 > m:
                            break
                        sw1 = source_words[s1e - 1]
                        # Widening permits adjacent room, not re-speaking words
                        # outside the requested selection.
                        if extra and int(sw1['end'] * SAMPLE_RATE) > hi_f:
                            break
                        if sw1['end'] > eff_end + 0.05:
                            break  # span would leave the interval; a longer one only gets worse
                        w1f_e = int(sw1['end'] * SAMPLE_RATE)
                        nxt = source_words[s1e]['start'] if s1e < len(source_words) else (min(eff_end, outer_next) if reviewed_span is not None else eff_end)
                        next_f_e = int(nxt * SAMPLE_RATE)
                        cut0_e = max(w0f - int(pad_pre * SAMPLE_RATE), eff_lo_f, prev_f)
                        cut1_e = min(w1f_e + int(pad_post * SAMPLE_RATE), eff_hi_f, next_f_e)
                        if cut0_e > w0f or cut1_e < w1f_e or cut1_e <= cut0_e:
                            break
                        cut_frames_e = cut1_e - cut0_e
                        dw0e, dw1e = gen_words[prefix], gen_words[e1 - 1]
                        d0, d1 = int(dw0e['start'] * SAMPLE_RATE), int(dw1e['end'] * SAMPLE_RATE)
                        word_frames = d1 - d0
                        if word_frames > cut_frames_e:
                            grow = word_frames - cut_frames_e
                            add = min(grow, min(eff_hi_f, next_f_e) - cut1_e)
                            cut1_e += add; grow -= add
                            add = min(grow, cut0_e - max(eff_lo_f, prev_f))
                            cut0_e -= add; grow -= add
                            cut_frames_e = cut1_e - cut0_e
                            if grow > 0:
                                continue  # try a longer span
                        slack = cut_frames_e - word_frames
                        prev_g_end = int(gen_words[prefix - 1]['end'] * SAMPLE_RATE) if prefix else 0
                        next_g_start = int(gen_words[e1]['start'] * SAMPLE_RATE) if e1 < m else len(generation_samples)
                        room_pre = d0 - prev_g_end
                        room_post = next_g_start - d1
                        if slack > room_pre + room_post:
                            continue  # not enough donor room for this span; a longer one may differ
                        # Distribute slack as room-tone padding around the donor words.
                        # pad_pre is capped by slack so pad_post never goes negative:
                        # a negative pad_post would silently clip the donor word tail.
                        pad_pre_f = min(int(pad_pre * SAMPLE_RATE), room_pre, slack)
                        if slack - pad_pre_f > room_post:
                            pad_pre_f = slack - room_post
                        pad_post_f = slack - pad_pre_f
                        p0 = d0 - pad_pre_f
                        return (cut0_e, cut1_e, p0, extra,
                                [round(p0 / SAMPLE_RATE, 3), round((p0 + cut_frames_e) / SAMPLE_RATE, 3)])
                    return None
                # 2026-12-04 (engineer small-word report; owner approved bounded
                # auto-widen, 'Fix' reply Dec 4): when the donor cannot fit the
                # requested interval, retry the SAME fit search with the interval
                # grown outward in 0.25 s steps up to auto_widen_seconds per side
                # before failing closed. Only the room tone between the requested
                # interval and the neighbor words is regenerated; neighbor words
                # stay protected by their ASR bounds, the text never changes, the
                # output stays frame-exact, and every candidate faces the unchanged
                # splice + transcript + speaker QA.
                widen_tries = [0.0]
                if auto_widen_seconds > 0:
                    step = 0.25
                    whole = int(auto_widen_seconds / step)
                    widen_tries += [step * i for i in range(1, whole + 1)]
                    if auto_widen_seconds - whole * step > 1e-9:
                        widen_tries.append(auto_widen_seconds)
                for widen in widen_tries:
                    eff_start = max(start - widen, 0.0)
                    eff_end = min(end + widen, total / SAMPLE_RATE)
                    fitted = _fit_span(int(eff_start * SAMPLE_RATE), int(eff_end * SAMPLE_RATE), eff_end)
                    if fitted is not None:
                        widen_used = widen
                        break
            if fitted is None and source_words is None:
                # Session-measured changed words may have a packed donor with no
                # adjacent room. Reuse verified low-energy DONOR room only when
                # bound neighbor limits are available. Spoken donor PCM is copied
                # intact; no time stretching, speech padding or shifted tail.
                if ('previous_word_end' in measured_span[0] and
                        'next_word_start' in measured_span[-1]):
                    protected_words = [dict(start=float(w['start']), end=float(w['end']))
                                       for w in measured_span]
                    fitted = _borrowed_room_fit(
                        protected_words, gen_words, generation_samples,
                        prefix, suffix, len(protected_words), m, start, end,
                        lo_f, min(hi_f, next_f), prev_f, w0f,
                        pad_pre, pad_post, crossfade, strict_outer_room=True)
            if fitted is None and allow_borrowed_room and source_words is not None:
                # EXPERIMENTAL (unqualified): borrowed-room assembly for packed
                # donors whose words fit lengthwise but carry no natural room
                # tone. Word audio is never faded or clipped; padding is
                # VERIFIED low-energy donor room (head/tail), tiled with
                # internal crossfades when short; external crossfades land
                # inside room only. Refuses when no verified room exists.
                fitted = _borrowed_room_fit(
                    source_words, gen_words, generation_samples,
                    prefix, suffix, s1i, m, start, end,
                    lo_f, hi_f, prev_f, w0f, pad_pre, pad_post, crossfade)
            if fitted is None:
                widen_detail = (' Bounded auto-widen up to %.2f s per side was also tried and still could not fit.' % auto_widen_seconds) if auto_widen_seconds > 0 else ''
                raise EditorError('transplant_duration_mismatch',
                                  'The donor speech and safe surrounding room cannot fit inside the verified interval without clipping words or changing protected audio.' + widen_detail + ' Review a different interval explicitly, try another donor, or choose whole_clip scope; no boundaries were changed.')
            borrowed = isinstance(fitted, dict)
            room_evidence = {k: fitted[k] for k in ('room_source_seconds', 'room_rms_ratio', 'strict_room_validation', 'room_peak_pcm16') if k in fitted} if borrowed else {}
            if borrowed:
                cut0, cut1, extra_words, g_span = fitted['cut0'], fitted['cut1'], fitted['extra'], fitted['g_span']
                patch = fitted['patch']
            else:
                cut0, cut1, p0, extra_words, g_span = fitted
                patch = generation_samples[p0:p0 + (cut1 - cut0)].tolist()
            span_strategy = (('changed_only' if extra_words == 0 else 'changed_plus_trailing_equal_words')
                             + ('_borrowed_room' if borrowed else ''))
            regen_words = ' '.join(source_tokens[len(source_tokens) - suffix:len(source_tokens) - suffix + extra_words])
            if widen_used > 0:
                widen_note = {'cap_seconds_per_side': auto_widen_seconds,
                              'widened_seconds_per_side': widen_used,
                              'effective_interval_seconds': [round(max(start - widen_used, 0.0), 3),
                                                             round(min(end + widen_used, total / SAMPLE_RATE), 3)],
                              'note': 'Owner-approved bounded auto-widen: only room tone outside the requested interval was regenerated; neighbor words stayed protected by their ASR bounds; output duration unchanged; listening review required.'}
        else:
            # Pure localized deletion: the removed words' span is replaced by
            # exactly the same number of frames of the generation's natural
            # gap (room tone, never digital silence).
            left = gen_words[prefix - 1]['end'] if prefix else 0.0
            right = gen_words[prefix]['start'] if prefix < m else len(generation_samples) / SAMPLE_RATE
            g0f, g1f = int(left * SAMPLE_RATE), int(right * SAMPLE_RATE)
            if g1f - g0f < cut_frames:
                raise EditorError('transplant_duration_mismatch',
                                  'The generation gap is shorter than the deleted span; cannot keep the verified interval at fixed duration.')
            off = (g1f - g0f - cut_frames) // 2
            patch = generation_samples[g0f + off:g0f + off + cut_frames].tolist()
            g_span = [round((g0f + off) / SAMPLE_RATE, 3), round((g0f + off + cut_frames) / SAMPLE_RATE, 3)]
            span_strategy = 'deletion'
            regen_words = ''
    else:
        # Pure localized insertion at the natural gap between the kept words.
        # The inserted donor words plus join padding replace an equal number
        # of frames of source room tone around the insertion point, all inside
        # the verified interval. A longer localized insert needs a wider
        # interval; it never shifts the tail.
        source_words = _flat_word_tokens(transcriber(Path(source)))
        stokens = [w['token'] for w in source_words]
        kept = source_tokens[:prefix] + source_tokens[len(source_tokens) - suffix:]
        if stokens != kept:
            raise EditorError('transplant_span_ambiguous',
                              'Source ASR transcript does not match the source text; no safe insertion point.')
        left_end = source_words[prefix - 1]['end'] if prefix else 0.0
        right_start = source_words[prefix]['start'] if prefix < len(source_words) else total / SAMPLE_RATE
        dw0, dw1 = gen_words[prefix], gen_words[m - suffix - 1]
        prev_g_end = gen_words[prefix - 1]['end'] if prefix else 0.0
        next_g_start = gen_words[m - suffix]['start'] if m - suffix < m else len(generation_samples) / SAMPLE_RATE
        # Same room-tone-only rule as the replace path: join padding never
        # absorbs a neighboring generation word.
        g0 = min(max(0.0, dw0['start'] - pad_pre, prev_g_end), dw0['start'])
        g1 = max(min(len(generation_samples) / SAMPLE_RATE, dw1['end'] + pad_post, next_g_start), dw1['end'])
        patch_frames = int(g1 * SAMPLE_RATE) - int(g0 * SAMPLE_RATE)
        gap0, gap1 = int(left_end * SAMPLE_RATE), int(right_start * SAMPLE_RATE)
        if gap1 - gap0 < patch_frames:
            raise EditorError('transplant_duration_mismatch',
                              'Inserted words are longer than the room tone inside the verified interval; widen the interval or use whole_clip scope.')
        point = (gap0 + gap1) // 2
        req_lo, req_hi = int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)

        def place_in_gap(lo, hi):
            lo, hi = max(lo, gap0), min(hi, gap1)
            if hi - lo < patch_frames:
                return None
            left = min(max(point - patch_frames // 2, lo), hi - patch_frames)
            return left, left + patch_frames

        placement = place_in_gap(req_lo, req_hi)
        if placement is None and auto_widen_seconds > 0:
            placement = place_in_gap(int(max(start - auto_widen_seconds, 0.0) * SAMPLE_RATE),
                                     int(min(end + auto_widen_seconds, total / SAMPLE_RATE) * SAMPLE_RATE))
        if placement is None:
            raise EditorError('transplant_duration_mismatch',
                              'Inserted words do not fit inside the verified interval at fixed duration; widen the interval or use whole_clip scope.')
        cut0, cut1 = placement
        if cut0 < req_lo or cut1 > req_hi:
            widen_note = {'cap_seconds_per_side': auto_widen_seconds,
                          'widened_seconds_per_side': round(max(req_lo - cut0, cut1 - req_hi) / SAMPLE_RATE, 3),
                          'effective_interval_seconds': [round(min(cut0, req_lo) / SAMPLE_RATE, 3),
                                                         round(max(cut1, req_hi) / SAMPLE_RATE, 3)],
                          'note': 'Owner-approved bounded auto-widen: only room tone outside the requested interval was replaced; neighbor words stayed protected by the gap bounds; output duration unchanged; listening review required.'}
        patch = generation_samples[int(g0 * SAMPLE_RATE):int(g0 * SAMPLE_RATE) + patch_frames].tolist()
        g_span = [round(g0, 3), round(g1, 3)]
        span_strategy = 'insertion'
        regen_words = ''
    if not patch:
        raise EditorError('transplant_span_ambiguous', 'Aligned patch is empty.')
    if not (0 <= cut0 <= cut1 <= total):
        raise EditorError('transplant_span_ambiguous', 'Aligned source span is outside the recording.')
    if len(patch) != cut1 - cut0:
        raise EditorError('transplant_duration_mismatch', 'Donor patch is not frame-exact; refusing to shift the tail.')
    _splice_replace(source_samples, cut0, cut1, patch, crossfade, output)
    signal = measure_signal(output, Limits())
    if signal['rms_dbfs'] <= -100:
        raise EditorError('silent_output', 'Transplant candidate is effectively silent.')
    if signal['peak'] > 1.001:
        raise EditorError('out_of_range_output', 'Transplant candidate exceeds full scale.')
    result = {'method': 'localized_context_transplant',
            'generation_span_seconds': g_span,
            'source_interval_seconds': [round(start, 3), round(end, 3)],
            'source_cut_seconds': [round(cut0 / SAMPLE_RATE, 3), round(cut1 / SAMPLE_RATE, 3)],
            'changed_source_words': ' '.join(source_tokens[prefix:len(source_tokens) - suffix]),
            'span_strategy': span_strategy,
            'room_evidence': locals().get('room_evidence', {}),
            'regenerated_neighbor_words': regen_words,
            'changed_edited_words': ' '.join(edited_tokens[prefix:m - suffix]),
            'pad_pre_seconds': pad_pre, 'pad_post_seconds': pad_post, 'crossfade_ms': crossfade_ms,
            'cut_clamped_to_interval': True,
            'duration_preserved': True,
            'outside_pcm': 'byte-exact and unmoved outside the verified interval; cut clamped inside the interval; output duration identical to source (frame-exact donor fit)',
            'candidate_sha256': sha256_file(output),
            'note': 'Word correctness gated by ASR exact match; naturalness, joins and phrase voice need human listening review.'}
    if widen_note is not None:
        result['interval_auto_widened'] = widen_note
        result['outside_pcm'] = ('byte-exact and unmoved outside the EFFECTIVE auto-widened interval '
                                 + str(widen_note['effective_interval_seconds'])
                                 + '; only room tone outside the requested interval was regenerated; output duration identical to source (frame-exact donor fit)')
    return result
