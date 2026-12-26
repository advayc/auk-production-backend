"""PR15 proof: one acoustic donor per case, same donor in both arms; research only."""
import importlib.util
from pathlib import Path
import subprocess

import diagnostic
import natural11 as n
from auk_reliability.core import atomic_json, normalized_tokens, sha256_file
from auk_reliability.remix import remix_aligned_bed

CANDIDATE_SHA256 = "6baacc12ac25f6e309eb0c31a8646464d1814896ec410f23088929b2a8128506"
CASES = {"N03", "N04", "N05", "N08"}


def run(worker, fixtures, output, candidate, *, case_ids=("N03",), enable=False, budget_seconds=600):
    if enable is not True or not case_ids or len(set(case_ids)) != len(case_ids) or not set(case_ids) <= CASES:
        raise ValueError("Enable explicitly and select unique fixed proof cases")
    candidate = Path(candidate)
    if sha256_file(candidate) != CANDIDATE_SHA256:
        raise ValueError("Import only the checked PR15 transplant source")
    spec = importlib.util.spec_from_file_location("auk_reliability._local_donor_proof", candidate)
    patched = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patched)
    fixtures, output = Path(fixtures), Path(output)
    cases = {c["id"]: c for c in n._cases(fixtures)}
    rows = diagnostic.run(worker, fixtures, output, case_ids, enable=True, seed=42,
                          budget_seconds=budget_seconds, arms=("exact_text",))
    report = {"seed": 42, "at_most_model_calls": len(case_ids), "listening": "pending",
              "release_eligible": False, "patched_source_sha256": CANDIDATE_SHA256, "cases": []}
    if not worker.lock.acquire(blocking=False):
        raise RuntimeError("Production worker busy")
    try:
        for row in rows:
            ident = row["id"]
            case = cases[ident]
            folder = output / ident
            refs = n._refs(fixtures, case)
            donor = folder / "exact_text" / "donor.wav"
            start_end = row["asr_context_seconds"]
            result = {"id": ident, "baseline": row["arms"].get("exact_text"), "candidate_pass": False}
            report["cases"].append(result)
            try:
                if not donor.is_file() or not start_end:
                    raise ValueError("Shared acoustic donor or exact source ASR bounds unavailable")
                result["donor_sha256"] = sha256_file(donor)
                result["verified_for_research_only_seconds"] = start_end
                dry, mix, mp3 = (folder / label for label in
                                 ("patched-dry.wav", "patched-mix.wav", "patched-proof.mp3"))
                result["splice"] = patched.localized_transplant(
                    refs["voice"], donor, worker.gate.transcriber, *start_end,
                    case["source_transcript"], case["expected_transcript"], dry,
                    allow_local_donor=True)
                qa = worker.gate.check(refs["voice"], dry, {
                    "expected_transcript": case["expected_transcript"], "identity_required": True})
                result["qa"] = qa
                observed = qa.get("checks", {}).get("transcript", {}).get("observed", "")
                if not qa.get("automatic_pass") or normalized_tokens(observed) != normalized_tokens(case["expected_transcript"]):
                    raise ValueError("Strict full dry ASR and speaker QA did not pass")
                result["remix"] = remix_aligned_bed(refs["voice"], dry, refs["bed"], mix, *start_end)
                subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-i",str(mix),"-map_metadata","-1",
                                "-ar","48000","-c:a","libmp3lame","-b:a","320k",str(mp3)],
                               check=True,capture_output=True,timeout=45)
                result["integrity"] = n.verify_output(refs,dry,mix,mp3,*start_end)
                result["candidate_pass"] = all(result["integrity"].values())
            except Exception as exc:
                result["reason"] = getattr(exc, "code", type(exc).__name__)
                result["detail"] = str(exc)[:500]
                # Compare measured duration/neighbor space after a fit failure; no retries.
                if result["reason"] == "transplant_duration_mismatch":
                    result["fit_advice"] = "Inspect source target plus real neighbor gaps against donor word duration; never widen unreviewed cut or truncate the donor."
            finally:
                atomic_json(output/"pr15-proof.json", report)
    finally:
        worker.lock.release()
    return report
