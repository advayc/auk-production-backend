"""Representative GPU regression for the Nov 27 staging failure classes (run on a Colab L4/T4).

Usage in a fresh Colab GPU runtime:  !python -u staging_regression.py
Uses real human speech from benchmark/clean-vctk (NOT Simon's clips, which were never provided), so
results are a representative regression, not exact-case resolution. Pass = automatic QA pass only;
listening review is still required and nothing here is a naturalness verdict."""
import json, os, pathlib, subprocess, sys, time

ROOT = pathlib.Path('/content/auk-regress'); ROOT.mkdir(parents=True, exist_ok=True); os.umask(0o077)
BRANCH = os.environ.get('AUK_BRANCH', 'recovery-paths-20261127')
REPO = ROOT / 'repo'

def sh(*a, **k):
    return subprocess.run(list(a), check=True, **k)

sh('apt-get', '-qq', 'update')
sh('apt-get', '-qq', 'install', '-y', 'ca-certificates', 'curl', 'ffmpeg', 'libgomp1', 'libssl-dev', 'git', 'cmake', 'build-essential', 'python3-venv')
if not REPO.is_dir():
    sh('git', 'clone', '--quiet', '--branch', BRANCH, 'https://github.com/advayc/auk-production-backend.git', str(REPO))
else:
    sh('git', '-C', str(REPO), 'fetch', '--quiet', 'origin', BRANCH)
    sh('git', '-C', str(REPO), 'checkout', '--quiet', 'FETCH_HEAD')
HEAD = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
print('backend head', HEAD, flush=True)
sh(sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps', str(REPO / 'backend'))
sh(sys.executable, '-m', 'pip', 'install', '--quiet', 'pyworld==0.3.5', 'setuptools<81')

import site
from auk_reliability.core import (Limits, gpu_details, setup_runtime, setup_models, setup_asr, LocalAuKServer, command, prepare_audio, normalized_tokens)
from auk_reliability.colab import setup_optional_speaker_qa
from auk_reliability.qa import SemanticQAGate
from auk_reliability.worker import ReliabilityWorker
from auk_reliability.stylefix import prosody_transplant_health

print('pyworld health', prosody_transplant_health(), flush=True)
LIMITS = Limits(); GPU = gpu_details(); print(GPU, flush=True)
sh(sys.executable, '-m', 'pip', 'install', '--quiet', 'nvidia-cublas-cu12==12.8.4.1', 'nvidia-cuda-runtime-cu12==12.8.90', 'nvidia-cufft-cu12==11.3.3.83')
libdirs = []
for r in set(site.getsitepackages() + [site.getusersitepackages()]):
    for c in ('cublas', 'cuda_runtime', 'cufft'):
        p = pathlib.Path(r) / 'nvidia' / c / 'lib'
        if p.is_dir(): libdirs.append(str(p))
os.environ['LD_LIBRARY_PATH'] = ':'.join(libdirs + [os.environ.get('LD_LIBRARY_PATH', '')])
BINARY, RLOCK = setup_runtime(ROOT, mode='t4_prebuilt', gpu=GPU)
MODEL_DIR, MLOCK = setup_models(ROOT, ['base_f32'])
asr, asr_fp = setup_asr(ROOT / 'shared-qa', LIMITS, 'en')
spk, spk_fp, spk_setup = setup_optional_speaker_qa(ROOT / 'shared-speaker-qa', enabled=True)
assert spk is not None, 'speaker QA unavailable'
transport = LocalAuKServer(BINARY, MODEL_DIR, ROOT / 'shared-runtime', LIMITS, True)
worker = ReliabilityWorker(transport, ROOT / 'requests', semantic_gate=SemanticQAGate(asr, spk),
                           runtime_profile={'gpu': GPU, 'backend_head': HEAD})
print('worker ready', flush=True)

CLIPS = sorted((REPO / 'benchmark' / 'clean-vctk').glob('*.wav'))
print('clips', [c.name for c in CLIPS], flush=True)
CATS = set(c.strip() for c in os.environ.get('AUK_CATEGORIES', 'delivery,transcript').split(',') if c.strip())
print('categories', sorted(CATS), flush=True)

def words_of(path):
    o = asr(pathlib.Path(path))
    ws = [w for w in (o.get('words') or []) if isinstance(w, dict)]
    return o.get('text', '').strip(), ws

def wtext(w): return str(w.get('word', w.get('token', ''))).strip()

results = []
def record(category, name, res=None, error=None, extra=None):
    row = {'category': category, 'case': name, 'extra': extra or {}}
    if error is not None:
        row.update(passed=False, outcome='exception', reason=error)
    else:
        att = res.attempts
        row.update(passed=bool(res.automatic_qa_pass and res.output_path), outcome=res.outcome, reason=res.reason,
                   attempts=len(att),
                   mechanisms=sorted({k for a in att for k in ('template_fallback', 'emotion_prosody_fallback', 'salvage') if k in a}),
                   failure_reasons=[a.get('failure_reason') for a in att],
                   observed=[(a.get('qa', {}).get('checks', {}).get('transcript', {}) or {}).get('observed') for a in att][:3],
                   speaker=[(a.get('qa', {}).get('checks', {}).get('speaker', {}) or {}).get('score') for a in att][:3],
                   out=res.output_path)
    results.append(row)
    print('RESULT', json.dumps({k: v for k, v in row.items() if k != 'observed'}), flush=True)
    pathlib.Path(ROOT / 'results.json').write_text(json.dumps(results, indent=1, default=str))

def run(category, name, clip, mode, op, params, extra=None):
    t = time.time()
    try:
        res = worker.edit_audio(clip, mode, op, params)
        record(category, name, res, extra=dict(extra or {}, seconds=round(time.time() - t)))
    except Exception as exc:
        record(category, name, error='%s: %s' % (getattr(exc, 'code', type(exc).__name__), str(exc)[:200]), extra=dict(extra or {}, seconds=round(time.time() - t)))

texts = {}
for c in CLIPS:
    texts[c.name] = words_of(c)

# Delivery edits (Simon: 4 failed = calm, whisper, excited, sad) on 4 clips
D = [('calm', 'voice_editor', 'emotion', {'emotion': 'calm'}), ('whisper', 'voice_editor', 'whisper', {}),
     ('excited', 'voice_editor', 'emotion', {'emotion': 'excited'}), ('sad', 'voice_editor', 'emotion', {'emotion': 'sad'})]
if 'delivery' in CATS:
    for i, (name, mode, op, extra) in enumerate(D):
        clip = CLIPS[i % len(CLIPS)]
        run('delivery_failed_classes', '%s on %s' % (name, clip.name), clip, mode, op,
            {'source_text': texts[clip.name][0], 'rights_confirmed': True, 'seed': 42, **extra})

# Delivery success cases as regression (angry, voice, speed 1.25, speed 0.5, custom)
R = [('angry', 'voice_editor', 'emotion', {'emotion': 'angry'}),
     ('voice bright young female', 'voice_editor', 'voice_characteristics', {'description': 'a bright, young female voice'}),
     ('speed 1.25', 'voice_editor', 'speed', {'speed_factor': 1.25}),
     ('speed 0.5', 'voice_editor', 'speed', {'speed_factor': 0.5}),
     ('custom news anchor', 'voice_editor', 'custom', {'instruction': 'slowly and seriously, like a news anchor', 'semantic_contract': {'preserve_transcript': True}})]
if 'delivery' in CATS:
    for i, (name, mode, op, extra) in enumerate(R):
        clip = CLIPS[(i + 4) % len(CLIPS)]
        run('delivery_success_regression', '%s on %s' % (name, clip.name), clip, mode, op,
            {'source_text': texts[clip.name][0], 'rights_confirmed': True, 'seed': 42, **extra})

# Transcript edits, localized, on real word timings from the clip's own ASR.
# The worker enforces a 0.5s-15s segment window (Limits.min_audio_seconds) and re-transcribes
# the exact [start, end] crop, requiring segment_text to match its ASR tokens exactly and to occur
# exactly once in source_text. Single-word spans fall below the 0.5s floor (first run of this
# harness hit invalid_argument on all of them - a harness bug, not a backend result), so each case
# below picks a multi-word window on exact ASR boundaries and pre-checks the crop with the same
# prepare_audio + ASR pipeline the gate uses. No gate is relaxed: the worker still re-verifies.
CROP = ROOT / 'span-check.wav'

def crop_reads(clip, start, end, seg_text):
    try:
        prepare_audio(pathlib.Path(clip), CROP, float(start), float(end), LIMITS)
    except Exception:
        return False
    o = asr(CROP)
    obs = o.get('text', '') if isinstance(o, dict) else str(o)
    return normalized_tokens(obs) == normalized_tokens(seg_text)

def pick_span(clip):
    # returns (ws_window, k_local, start, end, seg_text) or None; k_local indexes the window
    text, ws = texts[clip.name]
    n = len(ws)
    if n < 6:
        return None
    for k in sorted(range(n), key=lambda x: abs(x - n // 2)):
        tok = wtext(ws[k])
        if not tok:
            continue
        for rad in range(0, 8):
            i = max(0, k - rad); j = min(n - 1, k + rad)
            start = float(ws[i]['start']); end = float(ws[j]['end'])
            if end - start > 12.0:
                break
            if end - start < 0.6:
                continue
            seg = ' '.join(wtext(x) for x in ws[i:j + 1])
            if seg.count(tok) != 1:
                break  # widening can never make the target unique again
            if text.count(seg) != 1:
                continue
            if crop_reads(clip, start, end, seg):
                return ws[i:j + 1], k - i, start, end, seg
    return None

if 'transcript' in CATS:
    REPL = ['spirit', 'garden', 'river', 'window', 'mountain', 'voice']
    for i, clip in enumerate(CLIPS[:6]):
        pick = pick_span(clip)
        if pick is None:
            record('transcript_replace_ignored_words_class', clip.name, error='no stable span found on clip ASR')
            continue
        win, k, start, end, seg = pick
        old = wtext(win[k]); new = REPL[i]
        run('transcript_replace_ignored_words_class', '%s: %s -> %s' % (clip.name, old, new), clip, 'transcript_editor', 'replace',
            {'source_text': texts[clip.name][0], 'segment_text': seg, 'original_text': old, 'replacement_text': new,
             'edited_segment_text': seg.replace(old, new, 1),
             'segment_start_seconds': start, 'segment_end_seconds': end, 'alignment_verified': True,
             'rights_confirmed': True, 'seed': 42}, extra={'old': old, 'new': new, 'span': round(end - start, 2)})

    for i, clip in enumerate(CLIPS[6:9]):
        pick = pick_span(clip)
        if pick is None:
            cat = 'transcript_insert_regression' if i < 2 else 'transcript_delete_regression'
            record(cat, clip.name, error='no stable span found on clip ASR')
            continue
        win, k, start, end, seg = pick
        a = wtext(win[k])
        if i < 2:
            run('transcript_insert_regression', '%s: insert really before %s' % (clip.name, a), clip, 'transcript_editor', 'insert',
                {'source_text': texts[clip.name][0], 'segment_text': seg, 'anchor': a, 'text': 'really', 'position': 'before',
                 'edited_segment_text': seg.replace(a, 'really ' + a, 1),
                 'segment_start_seconds': start, 'segment_end_seconds': end,
                 'alignment_verified': True, 'rights_confirmed': True, 'seed': 42}, extra={'span': round(end - start, 2)})
        else:
            run('transcript_delete_regression', '%s: delete %s' % (clip.name, a), clip, 'transcript_editor', 'delete',
                {'source_text': texts[clip.name][0], 'segment_text': seg, 'text': a,
                 'edited_segment_text': ' '.join(seg.replace(a, '', 1).split()),
                 'segment_start_seconds': start, 'segment_end_seconds': end,
                 'alignment_verified': True, 'rights_confirmed': True, 'seed': 42}, extra={'span': round(end - start, 2)})

worker.close()
print('=== SUMMARY (automatic QA pass only; not a listening verdict) ===')
cats = {}
for r in results:
    c = cats.setdefault(r['category'], [0, 0]); c[1] += 1; c[0] += 1 if r['passed'] else 0
for c, (p, t) in cats.items(): print('SUMMARY', c, '%d/%d' % (p, t))
print('DONE', flush=True)
