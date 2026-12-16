"""Verify the completed Phase 3B run offline with all additional fitting forbidden."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from shopsense.artifacts import atomic_write, read_record
from shopsense.data import json_bytes, sha256
from shopsense.modeling import inventory
from shopsense.search import comparison_tables, execute, validate_result
from shopsense.training import context, offline_context, verify


def run():
    evidence = Path("artifacts/phase03b_verification")
    safety = json.loads((evidence / "safety.json").read_bytes())
    if sha256(Path(safety["archive"]).read_bytes()) != safety["archive_sha256"]:
        raise RuntimeError("Safety archive checksum mismatch")
    with tarfile.open(safety["archive"]) as saved:
        for name, digest in safety["files"].items():
            if sha256(saved.extractfile(name).read()) != digest:
                raise RuntimeError(f"Backup payload mismatch: {name}")
    allowed = {"README.md", "MANIFEST.in", "docs/EXPERIMENT_PROTOCOL.md"}
    preserved = {n: d for n, d in safety["files"].items() if n not in allowed}
    for name, digest in preserved.items():
        if sha256(Path(name).read_bytes()) != digest:
            raise RuntimeError(f"Historical file changed: {name}")
    with offline_context():
        data, manifest, directory = context(Path("configs/training-v1.toml"))
        candidates = {c["candidate_id"]: c for c in inventory()}
        partial = []
        for checkpoint in (directory / "checkpoints").glob("*.json"):
            record = read_record(checkpoint)
            outcome = record.get("outcome", {})
            result = outcome.get("result", {})
            if not result:
                raise RuntimeError("Worker execution failure requires separate diagnostic review")
            candidate = candidates[result["candidate_id"]]
            fold = result["fold"]
            expected_key = sha256(
                json_bytes([manifest["experiment_id"], candidate["candidate_id"], fold])
            )
            if (
                checkpoint.stem != expected_key
                or record.get("task_id") != expected_key
                or record.get("experiment_id") != manifest["experiment_id"]
                or record.get("schema_version") != 2
                or record.get("status") != result["status"]
            ):
                raise RuntimeError("Partial checkpoint identity/schema mismatch")
            for key in ("fit_ids_sha256", "validation_ids_sha256"):
                if result[key] != manifest["folds"][fold][key]:
                    raise RuntimeError("Partial fitting/validation row identity mismatch")
            if result["status"] != "FAILED":
                validate_result(result, candidate, fold, manifest)
            elif result.get("eligible") is not False:
                raise RuntimeError("Failed result incorrectly eligible")
            partial.append(
                {
                    "candidate": candidate,
                    "result": result,
                    "checkpoint": str(checkpoint.relative_to(directory)),
                }
            )
        partial.sort(key=lambda r: (r["candidate"]["candidate_id"], r["result"]["fold"]))
        failed = [r for r in partial if r["result"]["status"] == "FAILED"]
        if failed or len(partial) != 330:
            if (directory / "selection.json").exists() or list(
                (directory / "models").glob("*/pipeline.joblib")
            ):
                raise RuntimeError("Incomplete CV produced selection/model artifacts")
            rows = []
            for entry in partial:
                c, r = entry["candidate"], entry["result"]
                rows.append(
                    {
                        "candidate_id": c["candidate_id"],
                        "family": c["family"],
                        "feature_set": c["feature_set"],
                        "weighting": c["weighting"],
                        "base": c["base"],
                        "params": json_bytes(c["params"]).decode(),
                        "fold": r["fold"],
                        "status": r["status"],
                        "warnings": json_bytes(r["warnings"]).decode(),
                        "observed_iterations": None
                        if r["status"] == "FAILED"
                        else json_bytes(r["iterations"]).decode(),
                        **r.get("metrics", {}),
                    }
                )
            atomic_write(evidence / "partial_fold_results.json", json_bytes(partial))
            atomic_write(
                evidence / "partial_fold_results.csv",
                pd.DataFrame(rows).to_csv(index=False).encode(),
            )
            charges = [read_record(p) for p in (directory / "budget/charges").glob("*.json")]
            output = {
                "status": "PASS",
                "completion": "PHASE03B_INCOMPLETE",
                "experiment_id": manifest["experiment_id"],
                "attempted_cv_fits": len(partial),
                "valid_cv_fits": len(partial) - len(failed),
                "failed_cv_fits": len(failed),
                "unattempted_cv_fits": 330 - len(partial),
                "refits": 0,
                "new_training_fits": 0,
                "charged_compute_seconds": sum(r["charged_seconds"] for r in charges),
                "network": "blocked",
                "archive_members_verified": len(safety["files"]),
                "historical_files_unchanged": len(preserved),
                "historical_sha256": preserved,
                "failed_cases": failed,
                "holdout_predictions": 0,
                "holdout_evaluations": 0,
                "phase4_ready": False,
            }
            atomic_write(evidence / "verification.json", json_bytes(output))
            atomic_write(
                evidence / "partial_reference.json",
                json_bytes(
                    {
                        "experiment_id": manifest["experiment_id"],
                        "directory": str(directory),
                        "completion": "PHASE03B_INCOMPLETE",
                    }
                ),
            )
            print(
                json.dumps(
                    {
                        k: v
                        for k, v in output.items()
                        if k not in ("failed_cases", "historical_sha256")
                    },
                    sort_keys=True,
                )
            )
            return 0
        before = {
            str(p.relative_to(directory)): sha256(p.read_bytes())
            for p in directory.rglob("*")
            if p.is_file()
        }
        forbidden = AssertionError("Verification must not fit or launch training workers")
        with (
            patch("sklearn.pipeline.Pipeline.fit", side_effect=forbidden),
            patch("shopsense.preprocessing.FeatureAdapter.fit", side_effect=forbidden),
        ):
            result = verify(data, manifest, directory)

            def no_worker(*args):
                raise forbidden

            replay = execute(
                data, inventory(), list(range(5)), directory, manifest, worker=no_worker
            )
        if before != {
            str(p.relative_to(directory)): sha256(p.read_bytes())
            for p in directory.rglob("*")
            if p.is_file()
        }:
            raise RuntimeError("Read-only verification changed experiment artifacts")
        # Reconcile all exported numeric summaries with the accepted raw fold records.
        tables = comparison_tables(replay, manifest)
        for name, rows in tables.items():
            expected = pd.DataFrame(rows)
            for column in expected:
                expected[column] = expected[column].map(
                    lambda v: (
                        json_bytes(v).decode().strip() if isinstance(v, (dict, list, tuple)) else v
                    )
                )
            expected_bytes = expected.to_csv(index=False).encode()
            if sha256(expected_bytes) != sha256((directory / f"{name}.csv").read_bytes()):
                raise RuntimeError(f"Export does not reproduce raw CV records: {name}")
        charges = [read_record(p) for p in (directory / "budget/charges").glob("*.json")]
        if (
            sum(r["phase"] == "cv" for r in charges) != 330
            or sum(r["phase"] == "refit" for r in charges) != 10
        ):
            raise RuntimeError("Budget ledger fit counts differ from 330 + 10")
        if len(list((directory / "models").glob("*/manifest.json"))) != 10:
            raise RuntimeError("Wrong number of serialized model manifests")
    output = {
        **result,
        "status": "PASS",
        "new_training_fits": 0,
        "checkpoints_reused": len(replay),
        "network": "blocked",
        "archive_members_verified": len(safety["files"]),
        "historical_files_unchanged": len(preserved),
        "historical_sha256": preserved,
        "candidate_inventory_sha256": sha256(json_bytes(inventory())),
        "output_sha256": before,
    }
    atomic_write(evidence / "verification.json", json_bytes(output))
    print(
        json.dumps(
            {k: v for k, v in output.items() if k not in ("output_sha256", "historical_sha256")},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
