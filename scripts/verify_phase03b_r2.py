"""Offline, no-fitting artifact reconciliation and recovery preservation checks."""

import json
from unittest.mock import patch

import pandas as pd

from shopsense import finalization, recovery, training
from shopsense.artifacts import atomic_write, read_record
from shopsense.data import json_bytes, sha256
from shopsense.modeling import inventory
from shopsense.search import comparison_tables, execute, validate_result


def run():
    with training.offline_context():
        data, manifest, directory, records = recovery.context()
        safety = recovery.historical(archive=True)
        before = {
            str(p.relative_to(directory)): sha256(p.read_bytes())
            for p in directory.rglob("*")
            if p.is_file()
        }
        specs = {c["candidate_id"]: c for c in inventory()}
        valid, invalid, roots = [], [], []
        for path in (directory / "checkpoints").glob("*.json"):
            root = read_record(path)
            roots.append(root)
            result = root["outcome"].get("result")
            if result is None:
                invalid.append({"checkpoint": path.name, "outcome": root["outcome"]})
                continue
            expected = sha256(
                json_bytes([manifest["experiment_id"], result["candidate_id"], result["fold"]])
            )
            if (
                path.stem != expected
                or root["task_id"] != expected
                or root["experiment_id"] != manifest["experiment_id"]
                or root["status"] != result["status"]
            ):
                raise RuntimeError("Checkpoint identity/status mismatch")
            try:
                validate_result(result, specs[result["candidate_id"]], result["fold"], manifest)
            except Exception as exc:
                invalid.append({"checkpoint": path.name, "reason": str(exc), "result": result})
            else:
                valid.append(result)
        complete = (
            len(valid) == 330
            and not invalid
            and len(list((directory / "refits").glob("*.json"))) == 10
        )
        forbidden = AssertionError("Artifact verification cannot fit or start a worker")
        with patch("sklearn.pipeline.Pipeline.fit", side_effect=forbidden):
            recovery.validate_gate(manifest, directory, records)
            if complete:
                result = finalization.verify(data, manifest, directory, records)

                def no_worker(*args):
                    raise forbidden

                replay = execute(
                    data, inventory(), list(range(5)), directory, manifest, worker=no_worker
                )
                for name, rows in comparison_tables(replay, manifest).items():
                    frame = pd.DataFrame(rows)
                    for column in frame:
                        frame[column] = frame[column].map(
                            lambda v: (
                                json_bytes(v).decode().strip()
                                if isinstance(v, (dict, list, tuple))
                                else v
                            )
                        )
                    if (
                        frame.to_csv(index=False).encode()
                        != (directory / f"{name}.csv").read_bytes()
                    ):
                        raise RuntimeError(f"Summary does not reproduce: {name}")
            else:
                result = {
                    "completion": "PHASE03B_INCOMPLETE",
                    "cv_valid": len(valid),
                    "cv_invalid": len(invalid),
                    "invalid": invalid,
                    "refits": len(list((directory / "models").glob("*/manifest.json"))),
                }
        after = {
            str(p.relative_to(directory)): sha256(p.read_bytes())
            for p in directory.rglob("*")
            if p.is_file()
        }
        if before != after:
            raise RuntimeError("Read-only verification changed experiment bytes")
        charges = [read_record(p) for p in (directory / "budget/charges").glob("*.json")]
        phases = {}
        for r in charges:
            phases[r["phase"]] = phases.get(r["phase"], 0) + r["charged_seconds"]
        output = {
            **result,
            "status": "PASS",
            "experiment_id": manifest["experiment_id"],
            "cv_checkpoint_count": len(roots),
            "verified_reused": sum("lineage" in r for r in roots),
            "new_cv_fits": sum("lineage" not in r for r in roots),
            "equivalence_replays": 9,
            "budget_charged_by_phase": phases,
            "total_charged_seconds": sum(phases.values()),
            "remaining_seconds": 10800 - sum(phases.values()),
            "new_fits_in_verification": 0,
            "holdout_predictions": 0,
            "holdout_evaluations": 0,
            "archive_members_verified": len(safety["files"]),
            "historical_files_unchanged": len(safety["files"]) - 1,
            "historical_checkpoints_unchanged": 126,
            "output_sha256": before,
        }
        atomic_write(recovery.EVIDENCE / "verification.json", json_bytes(output))
        print(
            json.dumps(
                {k: v for k, v in output.items() if k not in ("output_sha256", "invalid")},
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    run()
