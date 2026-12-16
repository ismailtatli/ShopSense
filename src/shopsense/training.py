"""Phase 3B orchestration around the unchanged, frozen Phase 3A-R2 model core."""

from __future__ import annotations

import json
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np

from shopsense.artifacts import (
    atomic_write,
    load_pipeline,
    publish_pipeline,
    read_record,
    safe_path,
    write_record,
)
from shopsense.cli import phase2_configuration
from shopsense.data import SOURCE, json_bytes, sha256
from shopsense.modeling import LIMITS, inventory
from shopsense.modeling import configuration as model_configuration
from shopsense.preprocessing import fitted_state
from shopsense.schema import FEATURES, DataError
from shopsense.scoring import positive_scores
from shopsense.search import (
    bounded,
    comparison_tables,
    execute,
    export_comparison,
    identity,
    run_refit,
    validate_result,
)
from shopsense.split import training


def configuration(path: Path) -> dict:
    try:
        raw = tomllib.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise DataError(f"Cannot read Phase 3B config: {exc}") from exc
    required = {
        "schema_version": 1,
        "phase": "3B",
        "execution": "full_training",
        "cv_fits": 330,
        "refits": 10,
        "global_seconds": 10800,
        "seed": 42,
        "selection_metric": "average_precision",
        "tie_tolerance": 1e-12,
        "modeling_config": "configs/modeling-v2.toml",
        "output": "artifacts/training/v1",
    }
    if json_bytes(raw) != json_bytes(required):
        raise DataError("Phase 3B configuration differs from approved execution contract")
    root = path.resolve().parent.parent
    return {
        **raw,
        "root": root,
        "modeling_config": root / raw["modeling_config"],
        "output": safe_path(root / raw["output"]),
    }


def context(path: Path):
    cfg = configuration(path)
    base = model_configuration(cfg["modeling_config"])
    source = phase2_configuration(base["experiment_config"])
    data = training(source["raw_dir"], source["split"]["directory"], source["split"])
    execution = {k: v for k, v in cfg.items() if k not in ("root", "modeling_config", "output")}
    execution.update(modeling_config="configs/modeling-v2.toml", output="artifacts/training/v1")
    settings = {
        **base,
        "phase": "3B",
        "execution": "full_training",
        "experiment_config": "configs/experiment.toml",
        "output": "artifacts/training/v1",
        "phase3b_execution": execution,
        "driver_sha256": {"training.py": sha256(Path(__file__).read_bytes())},
    }
    manifest = identity(data, settings)
    if len(inventory()) != 66 or manifest["budget"]["total_fits"] != 340:
        raise DataError("Principal inventory/budget mismatch")
    directory = cfg["output"] / manifest["experiment_id"]
    return data, manifest, directory


class Budget:
    """Append-only charges include worker time and orchestration between workers.

    An unfinished reservation is charged conservatively and blocks automatic
    rerun. Normal restart reuses valid checkpoints; no reset of spent computation.
    """

    def __init__(self, directory: Path, limit=10800, *, clock=time.monotonic, worker=bounded):
        self.directory = safe_path(directory) / "budget"
        self.clock = clock
        self.worker = worker
        self.limit = limit
        self.start = clock()
        self.boundary = self.start
        self.closed = False
        self.prior = self.spent()
        if self.prior > limit:
            raise DataError("Cumulative computational budget exhausted")
        self.session = sha256(json_bytes([datetime.now(UTC).isoformat(), time.time_ns()]))

    def spent(self):
        charges = {p.stem: read_record(p) for p in (self.directory / "charges").glob("*.json")}
        for charge in charges.values():
            value = charge.get("charged_seconds")
            if type(value) not in (float, int) or not np.isfinite(value) or value < 0:
                raise DataError("Invalid cumulative budget charge")
        seconds = sum(r["charged_seconds"] for r in charges.values())
        for p in (self.directory / "reservations").glob("*.json"):
            if p.stem not in charges:
                value = read_record(p).get("reserved_seconds")
                if type(value) not in (float, int) or not np.isfinite(value) or value <= 0:
                    raise DataError("Invalid interrupted worker reservation")
                seconds += value
        return seconds

    def remaining(self):
        return self.limit - self.prior - (self.clock() - self.start)

    def call(self, phase, task, function, args, seconds):
        if self.closed:
            raise DataError("Budget session is closed")
        key = sha256(json_bytes([phase, task]))
        reservation = self.directory / "reservations" / f"{key}.json"
        if reservation.exists():
            raise DataError(
                "Reserved fit has no reusable checkpoint; review required before any rerun"
            )
        allowance = min(seconds, self.remaining() - 0.5)
        if allowance <= 0:
            raise DataError("Cumulative computational budget exhausted before fit")
        write_record(
            reservation,
            {
                "phase": phase,
                "task": task,
                "reserved_seconds": allowance,
                "started_utc": datetime.now(UTC).isoformat(),
            },
        )
        try:
            outcome = self.worker(function, args, allowance)
        except Exception as exc:
            outcome = {
                "kind": "error",
                "error_type": type(exc).__name__,
                "message": str(exc),
                "wall_seconds": self.clock() - self.boundary,
            }
        charged = self.clock() - self.boundary
        write_record(
            self.directory / "charges" / f"{key}.json",
            {
                "phase": phase,
                "task": task,
                "charged_seconds": charged,
                "worker_wall_seconds": outcome["wall_seconds"],
                "outcome_kind": outcome["kind"],
            },
        )
        self.boundary = self.clock()
        print(
            json.dumps(
                {
                    "phase": phase,
                    "task": task,
                    "kind": outcome["kind"],
                    "status": outcome.get("result", {}).get("status"),
                    "charged_seconds": round(charged, 3),
                    "remaining_seconds": round(self.remaining(), 3),
                }
            ),
            flush=True,
        )
        return outcome

    def cv_worker(self, function, args, seconds):
        _, candidate, fold, *_ = args
        return self.call("cv", f"{candidate['candidate_id']}:{fold}", function, args, seconds)

    def close(self):
        if not self.closed:
            write_record(
                self.directory / "charges" / f"tail-{self.session}.json",
                {"phase": "orchestration", "charged_seconds": self.clock() - self.boundary},
            )
            self.closed = True


def read_cv(data, manifest, directory):
    """Read/validate every expected task without fitting, including checkpoint roots."""
    results = []
    for candidate in inventory():
        for fold in range(5):
            key = sha256(json_bytes([manifest["experiment_id"], candidate["candidate_id"], fold]))
            record = read_record(directory / "checkpoints" / f"{key}.json")
            if (
                record.get("task_id") != key
                or record.get("experiment_id") != manifest["experiment_id"]
                or record.get("schema_version") != 2
                or record.get("outcome", {}).get("kind") != "result"
            ):
                raise DataError("Incomplete/corrupt principal checkpoint")
            result = record["outcome"]["result"]
            if record.get("status") != result.get("status"):
                raise DataError("Checkpoint/root status mismatch")
            validate_result(result, candidate, fold, manifest)
            results.append(result)
    if len(list((directory / "checkpoints").glob("*.json"))) != 330:
        raise DataError("Unexpected principal checkpoint count")
    data.verify()
    return results


def search(data, manifest, directory, *, worker=bounded):
    budget = Budget(directory, worker=worker)
    try:
        results = execute(
            data,
            inventory(),
            list(range(5)),
            directory,
            manifest,
            worker=budget.cv_worker,
            global_seconds=10800,
        )
        verified = read_cv(data, manifest, directory)
        if json_bytes(results) != json_bytes(verified):
            raise DataError("Search result reconciliation failed")
        selection = export_comparison(results, manifest, directory)
        return selection
    finally:
        budget.close()


def verify_model(data, candidate, model):
    selected = [
        c for c in FEATURES if not (candidate["feature_set"] != "full" and c == "PageValues")
    ]
    X = data.X.iloc[:32].loc[:, selected]
    predictions = np.asarray(model.predict(X))
    scores, kind = positive_scores(model, X)
    if predictions.shape != (len(X),) or not set(predictions.tolist()) <= {0, 1}:
        raise DataError("Serialized pipeline produced invalid training predictions")
    return {
        "training_probe_rows": len(X),
        "row_ids_sha256": sha256(json_bytes(data.assignments.iloc[:32].row_id.tolist())),
        "prediction_sha256": sha256(json_bytes(predictions.astype(int).tolist())),
        "scores_sha256": sha256(json_bytes(scores.tolist())),
        "score_type": kind,
    }


def refit(data, manifest, directory, *, worker=bounded):
    budget = Budget(directory, worker=worker)
    try:
        results = read_cv(data, manifest, directory)
        selection = export_comparison(results, manifest, directory)
        selected_hash = sha256(json_bytes(selection))
        receipts = []
        candidates = {c["candidate_id"]: c for c in inventory()}
        for winner in selection["selected"]:
            candidate = candidates[winner["candidate_id"]]
            target = directory / "models" / candidate["candidate_id"]
            receipt = directory / "refits" / f"{candidate['candidate_id']}.json"
            if receipt.exists():
                record = read_record(receipt)
                if (
                    record.get("status") != "SUCCESS"
                    or record.get("selection_sha256") != selected_hash
                    or record.get("candidate") != json.loads(json_bytes(candidate))
                ):
                    raise DataError("Failed/inconsistent final-refit checkpoint")
                loaded = load_pipeline(
                    target, trusted_local=True, expected_manifest_sha256=record["manifest_sha256"]
                )
                if verify_model(data, candidate, loaded) != record["roundtrip"]:
                    raise DataError("Saved model no longer reproduces its training probe")
                receipts.append(record)
                continue
            outcome = budget.call(
                "refit",
                candidate["candidate_id"],
                run_refit,
                (data, candidate, manifest["config"]["optimization"]),
                LIMITS[candidate["family"]],
            )
            if outcome["kind"] != "result":
                write_record(
                    receipt,
                    {
                        "status": "FAILED",
                        "candidate": candidate,
                        "selection_sha256": selected_hash,
                        "outcome": outcome,
                    },
                )
                raise DataError(f"Final refit failed: {outcome}")
            fitted = outcome["result"]
            model = fitted["pipeline"]
            before = verify_model(data, candidate, model)
            metadata = {
                "scope": "complete_training_selection",
                "result_schema_version": 2,
                "candidate": candidate,
                "model_family": candidate["family"],
                "feature_set": candidate["feature_set"],
                "selected_hyperparameters": model.named_steps["model"].get_params(deep=False),
                "complete_cv_results": 330,
                "selection_sha256": selected_hash,
                "selection_evidence": winner,
                "experiment_id": manifest["experiment_id"],
                "source_sha256": manifest["source_sha256"],
                "assignment_sha256": manifest["assignment_sha256"],
                "split_id": manifest["split_id"],
                "training_fingerprint": data.fingerprint,
                "training_rows": len(data.X),
                "training_row_ids_sha256": sha256(json_bytes(data.assignments.row_id.tolist())),
                "predictor_contract": [
                    c
                    for c in FEATURES
                    if not (candidate["feature_set"] != "full" and c == "PageValues")
                ],
                "preprocessing": fitted_state(model.named_steps["preprocess"]),
                "optimization": fitted["optimization"],
                "warnings": fitted["warnings"],
                "prediction_checks": fitted["prediction_checks"],
                "source_url": SOURCE,
                "license": "CC BY 4.0",
                "doi": "10.24432/C5F88Q",
                "positive_class": 1,
                "decision_policy": "native_predict; no threshold tuning",
                "roundtrip_training_probe": before,
            }
            digest = publish_pipeline(model, target, metadata=metadata, phase3b_authorized=True)
            loaded = load_pipeline(target, trusted_local=True, expected_manifest_sha256=digest)
            after = verify_model(data, candidate, loaded)
            if before != after:
                raise DataError("Serialization changed training-only predictions/scores")
            record = {
                "status": "SUCCESS",
                "candidate": candidate,
                "selection_sha256": selected_hash,
                "manifest_sha256": digest,
                "model_directory": str(target.relative_to(directory)),
                "fit_seconds": fitted["fit_seconds"],
                "wall_seconds": outcome["wall_seconds"],
                "optimization": fitted["optimization"],
                "warnings": fitted["warnings"],
                "roundtrip": after,
            }
            write_record(receipt, record)
            receipts.append(record)
        if len(receipts) != 10:
            raise DataError("Ten selected models are required")
        atomic_write(directory / "refit_summary.json", json_bytes(receipts))
        return receipts
    finally:
        budget.close()


def verify(data, manifest, directory):
    """Validate selections, checkpoints and all ten bundles using training only."""
    saved = json.loads((directory / "inventory.json").read_bytes())
    if json_bytes(saved) != json_bytes(manifest):
        raise DataError("Experiment manifest identity mismatch")
    results = read_cv(data, manifest, directory)
    selected = comparison_tables(results, manifest)["cv_comparison"]
    selection_bytes = (directory / "selection.json").read_bytes()
    selection = json.loads(selection_bytes)
    expected_selection = {
        "schema_version": 2,
        "experiment_id": manifest["experiment_id"],
        "optimization_policy": manifest["config"]["optimization"],
        "source_sha256": manifest["source_sha256"],
        "split_id": manifest["split_id"],
        "complete_cv_results": 330,
        "development_estimates_only": True,
        "selection_policy": ["mean_average_precision", "mean_f1", "mean_recall", "candidate_id"],
        "selected": selected,
    }
    if json_bytes(expected_selection) != json_bytes(selection):
        raise DataError("Selection changed")
    receipts = json.loads((directory / "refit_summary.json").read_bytes())
    if len(receipts) != 10 or {r["candidate"]["candidate_id"] for r in receipts} != {
        r["candidate_id"] for r in selected
    }:
        raise DataError("Selected model inventory mismatch")
    for record in receipts:
        if record["selection_sha256"] != sha256(selection_bytes):
            raise DataError("Model selection checksum mismatch")
        checkpoint = read_record(
            directory / "refits" / f"{record['candidate']['candidate_id']}.json"
        )
        if json_bytes(checkpoint) != json_bytes(record):
            raise DataError("Refit summary/checkpoint mismatch")
        target = directory / record["model_directory"]
        loaded = load_pipeline(
            target, trusted_local=True, expected_manifest_sha256=record["manifest_sha256"]
        )
        metadata = json.loads((target / "manifest.json").read_bytes())["metadata"]
        if (
            metadata["source_sha256"] != manifest["source_sha256"]
            or metadata["split_id"] != manifest["split_id"]
            or metadata["training_fingerprint"] != data.fingerprint
        ):
            raise DataError("Model data identity mismatch")
        if verify_model(data, record["candidate"], loaded) != record["roundtrip"]:
            raise DataError("Model training-only roundtrip verification failed")
        if json_bytes(metadata["preprocessing"]) != json_bytes(
            fitted_state(loaded.named_steps["preprocess"])
        ) or json_bytes(metadata["selected_hyperparameters"]) != json_bytes(
            loaded.named_steps["model"].get_params(deep=False)
        ):
            raise DataError("Fitted model/feature contract differs from metadata")
    charges = [read_record(p) for p in (directory / "budget/charges").glob("*.json")]
    expected_cv = {f"{c['candidate_id']}:{f}" for c in inventory() for f in range(5)}
    expected_refits = {r["candidate"]["candidate_id"] for r in receipts}
    if {r["task"] for r in charges if r["phase"] == "cv"} != expected_cv or {
        r["task"] for r in charges if r["phase"] == "refit"
    } != expected_refits:
        raise DataError("Budget ledger does not reconcile with 340 principal fits")
    statuses = {
        key: sum(r["status"] == key for r in results)
        for key in ("SUCCESS", "CONVERGED", "BUDGET_CAPPED", "FAILED")
    }
    budget = Budget(directory)
    spent = budget.prior
    if spent > 10800:
        raise DataError("Cumulative budget exceeded")
    return {
        "status": "PASS",
        "phase": "3B",
        "experiment_id": manifest["experiment_id"],
        "cv_fits": len(results),
        "refits": len(receipts),
        "principal_fits": len(results) + len(receipts),
        "cv_statuses": statuses,
        "charged_compute_seconds": spent,
        "holdout_predictions": 0,
        "holdout_evaluations": 0,
        "development_cv_only": True,
    }


def offline_context():
    """Parent networking is blocked; existing spawned worker also blocks networking."""
    from contextlib import ExitStack

    stack = ExitStack()
    forbidden = AssertionError("Phase 3B must operate offline")
    for name in (
        "socket.socket.connect",
        "socket.socket.connect_ex",
        "socket.create_connection",
        "socket.getaddrinfo",
    ):
        stack.enter_context(patch(name, side_effect=forbidden))
    return stack
