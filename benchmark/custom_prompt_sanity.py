"""Opt-in AuK Colab custom-prompt checks, separate from Natural11/Historical11.

This module never downloads, starts a runtime, runs an edit, or marks listening
complete on import. Use only licensed inputs in a noncommercial evaluation.

Colab quick start after notebook Step 3 (with this module downloaded from a
pinned commit and imported as `custom_prompt_sanity as s`):

    base = Path("/content/auk-prompt-sanity")
    case = "anchor"                      # or "smile", one request each
    s.fetch_fixture(case, base / "fixtures")
    job = s.prepare(case, AUK_WORKER, base / "runs", fixtures=base / "fixtures")
    # Licensed VCTK: explicit research opt-in, no claim of human listening.
    report = s.run_research(AUK_WORKER, job, research_only=True)
    print(report)

Keep original/exported MP3 and report private. Give only the files under
`job["folder"] / "blind"` to a listener; do not provide the key. For "anchor",
ask which sounds intentionally slower, serious and presenter-like without
new pauses, lost words, or a different speaker. Total length alone does not
prove slower articulation; `measure_speech_span` provides optional ASR timing.
For "smile", use the actual decoded 3.00s target check (±60ms); ask which
sounds naturally smiling without squeeze, lost words or identity drift.
The current backend may transplant only pitch back onto the original timing
and spectral shape. A correct transcript alone never passes either prompt.
When both research runs are complete, preserve evidence then stop the runtime.
"""
from pathlib import Path
import hashlib
import json
import math
import random
import secrets
import shutil
import subprocess
from urllib.request import urlopen

BASE = "576bf2d28fc7e9a3de7ce6cffebc066687fd685a"
REPO = "https://raw.githubusercontent.com/advayc/auk-production-backend/" + BASE
CREDIT = ("CSTR VCTK Corpus v0.92, Yamagishi, Veaux, MacDonald, University of Edinburgh; "
          "https://doi.org/10.7488/ds/2645; CC BY 4.0 https://creativecommons.org/licenses/by/4.0/")
CASES = {
    "anchor": ("slowly and seriously, like a news anchor", "p228_018-mic1",
               "6306f4c80b974f24076ae7a9fa5dfba5f83bb26c85c0b05039a84e808b86088d",
               "Aristotle thought that the rainbow was caused by reflection of the sun's rays by the rain.", None),
    "smile": ("with a big smile", "p232_024-mic1",
              "bb961bcfbdfa6d09fd29fe31a41cba0e2e3787e3823e806bd7cc8f4c255e5ca6",
              "This is a very common type of bow.", "2.50"),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch_fixture(case, directory):
    """Explicitly fetch one public WAV at a pinned revision. No uploaded file is read or sent."""
    _, stem, expected, _, _ = CASES[case]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / f"vctk-{stem}.wav"
    if dest.exists():
        if sha(dest) != expected:
            raise ValueError(f"Refusing to overwrite a file with mismatching SHA-256: {dest.name}")
        return dest
    with urlopen(f"{REPO}/benchmark/clean-vctk2/{dest.name}", timeout=25) as src:
        blob = src.read(2_000_001)
    if len(blob) > 2_000_000 or hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"Unexpected WAV hash or size: {dest.name}")
    with dest.open("xb") as out:
        out.write(blob)
    return dest


def ff(*args):
    return subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror",*map(str,args)],
                          capture_output=True,check=True,timeout=45).stdout


def decoded_seconds(path):
    return len(ff("-i",path,"-ac","1","-ar","24000","-f","s16le","pipe:1")) / 48000


def prepare(case, worker, directory, *, fixtures=None, user_input=None,
            checked_transcript=None, historical_output=None):
    """Returns the exact audio path to listen to and plan to review. Never runs inference."""
    from auk_reliability.policy import plan_request
    prompt, stem, expected, reference, crop = CASES[case]
    if user_input:
        if not checked_transcript or not checked_transcript.strip():
            raise ValueError("Supply a checked transcript of the words actually spoken.")
        source, transcript, crop = Path(user_input), checked_transcript.strip(), None
    else:
        if fixtures is None:
            raise ValueError("Call fetch_fixture explicitly, or supply the path to a pinned fixture directory.")
        source, transcript = Path(fixtures) / f"vctk-{stem}.wav", reference
        if sha(source) != expected:
            raise ValueError("VCTK source hash does not match")
    folder = Path(directory) / (case + "-" + secrets.token_hex(4))
    folder.mkdir(parents=True)
    original = folder / ("original" + source.suffix.lower())
    shutil.copyfile(source, original)
    if historical_output:
        old_path = Path(historical_output)
        shutil.copyfile(old_path, folder / ("historical-output" + old_path.suffix.lower()))
    test = original
    if crop:
        # Repo timing evidence: end of "bow" ~2.33s; next word begins ~2.69s.
        # This window must still be listened to before inference is approved.
        test = folder / "inference-input-2.50s.wav"
        ff("-i",original,"-t",crop,"-ac","1","-ar","24000","-c:a","pcm_s16le",test)
    seconds = decoded_seconds(test)
    target = 3.0 if case == "smile" else math.ceil(seconds*1.25*50)/50
    params = {"source_text":transcript,"semantic_contract":{"preserve_transcript":True},
              "instruction":prompt,"target_seconds":target,"rights_confirmed":True,
              "profile":"base_f32","seed":42}
    plan = plan_request("voice_editor","custom",params,seconds,worker.limits)
    return {"case":case,"folder":folder,"original":original,"audio_to_review":test,
            "audio_sha256":sha(test),"input_seconds":seconds,"plan":plan,"params":params,
            "fixture":"user original" if user_input else "licensed VCTK stand-in",
            "attribution":None if user_input else CREDIT}


def _export_evidence(job, report, result):
    from auk_reliability.export import export_mp3_final
    folder = job["folder"]
    export = export_mp3_final(result.request_dir)
    final = folder / "exported.mp3"
    shutil.copyfile(export["output_path"], final)
    report["exported_sha256"] = sha(final)
    report["exported_decoded_seconds"] = decoded_seconds(final)
    report["target_duration_met"] = abs(report["exported_decoded_seconds"]-report["target_seconds"]) <= .06
    # Same codec / same playback gain. Key and report stay private; no listening scored here.
    before = folder / "review-original.mp3"
    ff("-i",job["audio_to_review"],"-map_metadata","-1","-c:a","libmp3lame","-ar","48000","-b:a","320k",before)
    blind = folder / "blind"
    blind.mkdir()
    files = [("source",before),("exported",final)]
    random.SystemRandom().shuffle(files)
    key = {}
    for tag, path in files:
        name = secrets.token_hex(6) + ".mp3"
        shutil.copyfile(path, blind/name)
        key[name] = tag
    (folder/"private-blind-key.json").write_text(json.dumps(key, indent=2) + "\n")


def run_research(worker, job, *, research_only=False, private_scope_confirmed=False,
                 reviewed_sha256=None, reviewer=None):
    """Runs one explicit noncommercial test without ever approving output quality."""
    if research_only is not True:
        raise ValueError("AuK model is for noncommercial research/evaluation unless separately licensed.")
    if sha(job["audio_to_review"]) != job["audio_sha256"]:
        raise ValueError("Prepared audio changed; prepare it again.")
    if job["fixture"] == "licensed VCTK stand-in":
        if sha(job["original"]) != CASES[job["case"]][2]:
            raise ValueError("VCTK original changed after preparation.")
        input_review = "pinned licensed fixture; no human listening asserted"
    else:
        if private_scope_confirmed is not True or not str(reviewer or "").strip() or reviewed_sha256 != job["audio_sha256"]:
            raise ValueError("For private audio, confirm processing scope/rights and verify the transcript and exact source SHA.")
        input_review = "owner-authorized private input; human verified source"
    if worker.runtime_profile.get("simulation") is not False:
        raise ValueError("A nonsimulated worker from Colab Step 3 is required.")
    report_file = job["folder"] / "report.json"
    with report_file.open("x") as file:
        file.write('{"status":"started","listening":"unscored"}\n')
    previous_attempts, previous_deadline = worker.max_attempts, worker.deadline
    old_adapter_deadline = getattr(worker.adapter, "deadline", None)
    report = {"case":job["case"],"suite":"custom prompts only; excluded from Natural11/Historical11",
              "fixture":job["fixture"],"attribution":job["attribution"],
              "input_review":input_review,"private_input_reviewer":reviewer if job["fixture"]=="user original" else None,
              "instruction":job["params"]["instruction"],"target_seconds":job["params"]["target_seconds"],
              "input_seconds":job["input_seconds"],"original_sha256":sha(job["original"]),
              "input_sha256":job["audio_sha256"],"listening":"unscored","retries":0}
    try:
        worker.max_attempts = 1
        worker.set_deadline(360)
        result = worker.edit_audio(job["audio_to_review"],"voice_editor","custom",job["params"])
        report.update(outcome=result.outcome, reason=result.reason, request_id=result.request_id)
        picked = next((a for a in result.attempts if a.get("selected")),None)
        if picked:
            report["seed"] = picked.get("seed")
            report["prosody_transplant"] = picked.get("prosody_transplant")
            report["automated_checks"] = (picked.get("qa") or {}).get("checks",{})
        if result.output_path:
            _export_evidence(job,report,result)
    except Exception as exc:
        report.update(outcome="failed",reason=getattr(exc,"code",type(exc).__name__),detail=str(exc))
    finally:
        worker.max_attempts = previous_attempts
        worker.deadline = previous_deadline
        if hasattr(worker.adapter,"deadline"):
            worker.adapter.deadline = old_adapter_deadline
        report_file.write_text(json.dumps(report,indent=2,default=str) + "\n")
    return report


def measure_speech_span(worker, job, export_path):
    """Optional ASR timing diagnostic only. Audio review decides the actual style."""
    from auk_reliability.core import normalized_tokens
    expected = normalized_tokens(job["params"]["source_text"])
    if not expected:
        raise ValueError("missing checked transcript")
    evidence = {}
    for kind,path in (("source",job["audio_to_review"]),("exported",Path(export_path))):
        result = worker.gate.transcriber(path)
        heard = normalized_tokens(result.get("text","")) if isinstance(result,dict) else []
        words = result.get("words",[]) if isinstance(result,dict) else []
        if heard != expected or not words:
            evidence[kind] = {"status":"inconclusive; transcription or timing mismatch"}
            continue
        sec = float(words[-1]["end"])-float(words[0]["start"])
        evidence[kind] = {"status":"ASR-derived timing only","spoken_span_seconds":sec,
                          "words_per_minute":60*len(expected)/sec if sec>0 else None}
    return evidence
