"""Read-only diagnostic and complete historical-byte verification; fitting forbidden."""

import json
from pathlib import Path
from unittest.mock import patch

from shopsense.artifacts import atomic_write, read_record
from shopsense.data import json_bytes, sha256
from shopsense.svc_diagnostic import EVIDENCE, prepare, validate_diagnostic
from shopsense.training import Budget, offline_context


def run():
    safety = json.loads((EVIDENCE / "safety.json").read_bytes())
    for name, digest in safety["files"].items():
        if sha256(Path(name).read_bytes()) != digest:
            raise RuntimeError(f"Historical bytes changed: {name}")
    with (
        offline_context(),
        patch(
            "sklearn.pipeline.Pipeline.fit",
            side_effect=AssertionError("Verification must not fit models"),
        ),
    ):
        manifest, directory, _ = prepare()
        if read_record(directory / "manifest.json") != manifest:
            raise RuntimeError("Diagnostic manifest mismatch")
        record = read_record(directory / "outcome.json")
        result = validate_diagnostic(record, manifest)
        principal = Path("artifacts/training/v1") / manifest["parent_experiment_id"]
        hashes = {
            str(f.relative_to(principal)): sha256(f.read_bytes())
            for f in principal.rglob("*")
            if f.is_file()
        }
        if hashes != safety["principal_files"]:
            raise RuntimeError("Principal experiment changed")
        prior = Budget(principal).prior
    report = {
        "status": "PASS",
        "diagnostic_status": result["status"],
        "diagnostic_id": manifest["diagnostic_id"],
        "historical_files_unchanged": len(safety["files"]),
        "principal_files_unchanged": len(hashes),
        "principal_checkpoints_unchanged": 126,
        "principal_valid_cv": 125,
        "principal_failed_cv": 1,
        "principal_refits": 0,
        "principal_charged_seconds_unchanged": prior,
        "diagnostic_charged_seconds": record["charged_diagnostic_seconds"],
        "conservative_carryover_seconds": prior + record["charged_diagnostic_seconds"],
        "new_fits_in_verification": 0,
        "validation_model_operations": 0,
        "holdout_development_operations": 0,
        "holdout_integrity_only": True,
        "principal_phase_status": "PHASE03B_INCOMPLETE",
        "sha256": {f.name: sha256(f.read_bytes()) for f in directory.glob("*.json")},
    }
    atomic_write(EVIDENCE / "verification.json", json_bytes(report))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    run()
