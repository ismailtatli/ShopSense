"""Frozen-fold runner, bounded spawned workers and deterministic result selection."""

from __future__ import annotations

import multiprocessing as mp
import resource
import time
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_info, threadpool_limits

from shopsense.artifacts import atomic_write, read_record, safe_path, write_record
from shopsense.data import environment, json_bytes, sha256
from shopsense.modeling import FAMILIES, LIMITS, budget, inventory, pipeline, validate_candidate
from shopsense.preprocessing import fitted_state
from shopsense.schema import FEATURES, DataError
from shopsense.scoring import METRICS, metrics, positive_scores
from shopsense.split import TrainingData


def folds(data: TrainingData) -> list[tuple[np.ndarray, np.ndarray]]:
    data.verify()
    pairs = list(data.folds())
    labels = data.assignments.cv_fold.to_numpy()
    if len(pairs) != 5 or not set(labels.tolist()) == set(range(5)):
        raise DataError("Five nonempty frozen training folds required")
    for i, (fit, val) in enumerate(pairs):
        if (
            not np.array_equal(val, np.flatnonzero(labels == i))
            or not np.array_equal(fit, np.flatnonzero(labels != i))
            or not set(data.y.iloc[fit].astype(int)) == {0, 1}
            or not set(data.y.iloc[val].astype(int)) == {0, 1}
            or set(data.assignments.iloc[fit].group_id) & set(data.assignments.iloc[val].group_id)
        ):
            raise DataError("Frozen training fold identity/group separation failed")
    return pairs


def identity(data: TrainingData, config: dict) -> dict:
    pairs = folds(data)
    code = {
        name: sha256(Path(__file__).with_name(name).read_bytes())
        for name in (
            "modeling.py",
            "search.py",
            "scoring.py",
            "artifacts.py",
            "preprocessing.py",
            "schema.py",
            "split.py",
        )
    }
    if config.get("schema_version") == 2:
        code["optimization.py"] = sha256(Path(__file__).with_name("optimization.py").read_bytes())
    body = {
        "schema_version": config.get("schema_version", 1),
        "config": config,
        "environment": environment(),
        "source_sha256": data.manifest["source_sha256"],
        "assignment_sha256": data.manifest["assignment_sha256"],
        "split_id": data.manifest["split_id"],
        "training_fingerprint": data.fingerprint,
        "training_rows": len(data.X),
        "candidates": inventory(),
        "budget": {
            **budget(),
            **({"preflight_fits": 4} if config.get("schema_version") == 2 else {}),
        },
        "code_sha256": code,
        "folds": [
            {
                "fold": i,
                "fit_rows": len(a),
                "validation_rows": len(b),
                "fit_ids_sha256": sha256(json_bytes(data.assignments.iloc[a].row_id.tolist())),
                "validation_ids_sha256": sha256(
                    json_bytes(data.assignments.iloc[b].row_id.tolist())
                ),
            }
            for i, (a, b) in enumerate(pairs)
        ],
    }
    # Paths are converted to portable project-relative strings by callers.
    return {**body, "experiment_id": sha256(json_bytes(body))}


def fit_parameters(candidate: dict, y) -> dict:
    validate_candidate(candidate)
    if candidate["family"] == "mlp" and candidate["weighting"] == "balanced":
        return {"model__sample_weight": compute_sample_weight("balanced", y)}
    return {}


def run_fold(
    data: TrainingData, candidate: dict, fold: int, optimization: dict | None = None
) -> dict:
    """In-process primitive for instrumentation and synthetic tests; no persistence."""
    if optimization is not None:
        return _run_fold_v2(data, candidate, fold, optimization)
    candidate = validate_candidate(candidate)
    pairs = folds(data)
    if type(fold) is not int or fold not in range(5):
        raise DataError("Invalid frozen fold")
    fit, val = pairs[fold]
    columns = [
        c for c in FEATURES if not (candidate["feature_set"] != "full" and c == "PageValues")
    ]
    Xfit, Xval = data.X.iloc[fit].loc[:, columns], data.X.iloc[val].loc[:, columns]
    yfit, yval = data.y.iloc[fit].astype(int), data.y.iloc[val].astype(int)
    model = pipeline(candidate)
    params = fit_parameters(candidate, yfit)
    notices = []
    try:
        with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always")
            start = time.perf_counter()
            model.fit(Xfit, yfit, **params)
            duration = time.perf_counter() - start
            state = fitted_state(model.named_steps["preprocess"])
            scoring_start = time.perf_counter()
            scores, score_type = positive_scores(model, Xval)
            predictions = model.predict(Xval)
            result = metrics(yval, predictions, scores)
            scoring_duration = time.perf_counter() - scoring_start
            pools = threadpool_info()
            if fitted_state(model.named_steps["preprocess"]) != state:
                raise DataError("Validation changed fitted preprocessing state")
    except Exception as exc:
        messages = [str(w.message) for w in notices]
        raise DataError(
            f"Fit/scoring failed: {type(exc).__name__}: {exc}; warnings={messages}"
        ) from exc
    estimator = model.named_steps["model"]
    messages = [{"category": type(w.message).__name__, "message": str(w.message)} for w in notices]
    convergence = any(issubclass(w.category, ConvergenceWarning) for w in notices)
    if candidate["family"] == "svc":
        if estimator._effective_probability or estimator.classes_.tolist() != [0, 1]:
            raise DataError("SVC orientation/calibration contract violated")
        convergence |= bool(estimator.fit_status_)
    iterations = getattr(estimator, "n_iter_", None)
    loss = getattr(estimator, "loss_curve_", [])
    data.verify()
    return {
        "candidate_id": candidate["candidate_id"],
        "family": candidate["family"],
        "fold": fold,
        "status": "nonconverged" if convergence else "success",
        "metrics": result,
        "score_type": score_type,
        "warnings": messages,
        "fit_seconds": duration,
        "score_seconds": scoring_duration,
        "iterations": None if iterations is None else np.asarray(iterations).tolist(),
        "loss_summary": None
        if not loss
        else {
            "initial": float(loss[0]),
            "final": float(loss[-1]),
            "minimum": float(min(loss)),
            "epochs": len(loss),
        },
        "weights": None
        if not params
        else {
            "min": float(params["model__sample_weight"].min()),
            "max": float(params["model__sample_weight"].max()),
            "sum": float(params["model__sample_weight"].sum()),
        },
        "fit_ids_sha256": sha256(json_bytes(data.assignments.iloc[fit].row_id.tolist())),
        "validation_ids_sha256": sha256(json_bytes(data.assignments.iloc[val].row_id.tolist())),
        "preprocessing_sha256": sha256(json_bytes(state)),
        "predictions_sha256": sha256(json_bytes(predictions.astype(int).tolist())),
        "scores_sha256": sha256(json_bytes(scores.tolist())),
        "peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_rss_units": "bytes on macOS; KiB on Linux",
        "threadpools": pools,
    }


def _child(connection, function, args):
    try:
        forbidden = AssertionError("Model workers must operate offline")
        with (
            patch("socket.socket.connect", side_effect=forbidden),
            patch("socket.socket.connect_ex", side_effect=forbidden),
            patch("socket.create_connection", side_effect=forbidden),
            patch("socket.getaddrinfo", side_effect=forbidden),
            warnings.catch_warnings(record=True) as notices,
        ):
            warnings.simplefilter("always")
            try:
                result = function(*args)
            except Exception as exc:
                connection.send(
                    {
                        "kind": "error",
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                        "diagnostics": getattr(exc, "evidence", None),
                        "warnings": [
                            {"category": type(w.message).__name__, "message": str(w.message)}
                            for w in notices
                        ],
                    }
                )
            else:
                connection.send({"kind": "result", "result": result})
    except Exception as exc:
        connection.send({"kind": "error", "error_type": type(exc).__name__, "message": str(exc)})
    finally:
        connection.close()


def bounded(function, args: tuple, seconds: float) -> dict:
    """Spawn without source-file paths; enforce deadlines and always reap worker."""
    if not np.isfinite(seconds) or seconds <= 0:
        raise DataError("Positive finite worker timeout required")
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(child, function, args))
    start = time.monotonic()
    process.start()
    child.close()
    try:
        if parent.poll(max(0, seconds - (time.monotonic() - start))):
            try:
                response = parent.recv()
            except EOFError:
                response = {
                    "kind": "error",
                    "error_type": "WorkerExit",
                    "message": "Worker exited without a complete result",
                }
        else:
            response = {"kind": "timeout", "message": f"Worker exceeded {seconds} seconds"}
    finally:
        process.join(timeout=0.1)
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)
        if process.is_alive():
            process.kill()
            process.join()
        parent.close()
    response["wall_seconds"] = time.monotonic() - start
    return response


def validate_result(result: dict, candidate: dict, fold: int, manifest: dict) -> None:
    if manifest["config"].get("schema_version") == 2:
        _validate_v2(result, candidate, manifest["config"]["optimization"])
        legacy = {**result, "status": "success"}
        prior = {**manifest, "config": {**manifest["config"], "schema_version": 1}}
        validate_result(legacy, candidate, fold, prior)
        return
    expected_fold = manifest["folds"][fold]
    if (
        not isinstance(result, dict)
        or result.get("candidate_id") != candidate["candidate_id"]
        or result.get("family") != candidate["family"]
        or result.get("fold") != fold
        or result.get("status") not in ("success", "nonconverged")
        or any(
            result.get(k) != expected_fold[k] for k in ("fit_ids_sha256", "validation_ids_sha256")
        )
    ):
        raise DataError("Checkpoint result identity/schema mismatch")
    values = result.get("metrics", {})
    if any(
        type(values.get(k)) not in (float, int)
        or not np.isfinite(values[k])
        or not 0 <= values[k] <= 1
        for k in METRICS
    ):
        raise DataError("Checkpoint metrics invalid")
    if sum(values.get(k, -1) for k in ("tn", "fp", "fn", "tp")) != expected_fold["validation_rows"]:
        raise DataError("Checkpoint confusion counts invalid")
    if not isinstance(result.get("warnings"), list) or "preprocessing_sha256" not in result:
        raise DataError("Incomplete checkpoint diagnostics")
    for key in ("fit_seconds", "score_seconds", "peak_rss_raw"):
        value = result.get(key)
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
            raise DataError("Incomplete/invalid checkpoint resource diagnostics")
    for key in ("preprocessing_sha256", "predictions_sha256", "scores_sha256"):
        value = result.get(key)
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise DataError("Incomplete/invalid checkpoint fingerprints")
    expected_score = (
        "decision_margin" if candidate["family"] == "svc" else "uncalibrated_probability"
    )
    if result.get("score_type") != expected_score:
        raise DataError("Checkpoint score type mismatch")
    if any(type(values.get(k)) is not int or values[k] < 0 for k in ("tn", "fp", "fn", "tp")):
        raise DataError("Invalid checkpoint confusion count types")
    if any(key not in result for key in ("iterations", "weights", "loss_summary", "threadpools")):
        raise DataError("Incomplete estimator diagnostics")


def execute(
    data: TrainingData,
    candidates: list[dict],
    fold_numbers: list[int],
    directory: Path,
    manifest: dict,
    *,
    worker=bounded,
    global_seconds=10800,
) -> list[dict]:
    """Checkpointed runner; callers must explicitly choose the bounded workload."""
    directory = safe_path(directory)
    current = identity(data, manifest["config"])
    if json_bytes(current) != json_bytes(manifest):
        raise DataError("Experiment identity does not match training data/code/environment")
    if not candidates or len({c["candidate_id"] for c in candidates}) != len(candidates):
        raise DataError("Empty or duplicate candidate workload")
    if not fold_numbers or len(set(fold_numbers)) != len(fold_numbers):
        raise DataError("Empty or duplicate fold workload")
    if any(type(f) is not int or f not in range(5) for f in fold_numbers):
        raise DataError("Invalid frozen fold workload")
    for c in candidates:
        validate_candidate(c)
    atomic_write(directory / "inventory.json", json_bytes(manifest))
    results, start = [], time.monotonic()
    prior_seconds = sum(
        read_record(p).get("outcome", {}).get("wall_seconds", 0.0)
        for p in (directory / "checkpoints").glob("*.json")
    )
    for candidate in candidates:
        for fold in fold_numbers:
            key = sha256(json_bytes([manifest["experiment_id"], candidate["candidate_id"], fold]))
            path = directory / "checkpoints" / f"{key}.json"
            if path.exists() or path.is_symlink():
                record = read_record(path)
                if (
                    record.get("task_id") != key
                    or record.get("experiment_id") != manifest["experiment_id"]
                ):
                    raise DataError("Checkpoint task identity mismatch")
                if record.get("outcome", {}).get("kind") != "result":
                    raise DataError("Prior failed checkpoint requires explicit review")
                result = record["outcome"]["result"]
            else:
                remaining = global_seconds - prior_seconds - (time.monotonic() - start)
                if remaining <= 0:
                    raise DataError("Global experiment budget exhausted; no selection permitted")
                outcome = worker(
                    run_fold,
                    (data, candidate, fold, manifest["config"]["optimization"])
                    if manifest["config"].get("schema_version") == 2
                    else (data, candidate, fold),
                    min(LIMITS[candidate["family"]], remaining),
                )
                record = {
                    "task_id": key,
                    "experiment_id": manifest["experiment_id"],
                    "outcome": outcome,
                }
                if manifest["config"].get("schema_version") == 2:
                    record.update(
                        schema_version=2, status=outcome.get("result", {}).get("status", "FAILED")
                    )
                write_record(path, record)
                if outcome["kind"] != "result":
                    raise DataError(f"Controlled worker failure: {outcome}")
                result = outcome["result"]
            if manifest["config"].get("schema_version") == 2:
                if record.get("schema_version") != 2 or record.get("status") != result.get(
                    "status"
                ):
                    raise DataError("Inconsistent/incompatible checkpoint schema or status")
            validate_result(result, candidate, fold, manifest)
            results.append(result)
    return results


def summarize(
    results: list[dict], candidates: list[dict], optimization: dict | None = None
) -> list[dict]:
    summaries = []
    if len(results) != 5 * len(candidates):
        raise DataError("Selection requires complete five-fold results")
    for candidate in candidates:
        rows = [r for r in results if r["candidate_id"] == candidate["candidate_id"]]
        if len(rows) != 5 or sorted(r["fold"] for r in rows) != list(range(5)):
            raise DataError("Missing or duplicate CV result")
        if optimization is not None:
            for row in rows:
                _validate_v2(row, candidate, optimization)
        if optimization is None and any(r["status"] != "success" for r in rows):
            raise DataError("Unresolved convergence/failure blocks selection")
        summary = {**candidate, "fit_seconds": sum(r["fit_seconds"] for r in rows)}
        if optimization is not None:
            summary.update(_status_summary(rows))
        for metric in METRICS:
            values = [r["metrics"][metric] for r in rows]
            if not np.isfinite(values).all():
                raise DataError("Non-finite selection metric")
            summary[f"mean_{metric}"] = float(np.mean(values))
            summary[f"std_{metric}"] = float(np.std(values, ddof=1))
        summaries.append(summary)
    return summaries


def select(summaries: list[dict]) -> dict:
    if not summaries:
        raise DataError("No valid candidates")
    remaining = summaries
    for metric in ("average_precision", "f1", "recall"):
        best = max(r[f"mean_{metric}"] for r in remaining)
        if not np.isfinite(best):
            raise DataError("Non-finite selection score")
        remaining = [r for r in remaining if best - r[f"mean_{metric}"] <= 1e-12]
    return min(remaining, key=lambda r: r["candidate_id"])


def preflight(data: TrainingData, directory: Path, config: dict) -> dict:
    manifest = identity(data, config)
    candidates = [
        c
        for c in inventory()
        if c["base"] == 0 and (config.get("schema_version") != 2 or c["family"] == "mlp")
    ]
    # 4 families * 2 weights * 2 features + 2 Dummy = 18; paired routing costs 18 fits.
    results = execute(data, candidates, [0], directory, manifest)
    report = {
        "schema_version": config.get("schema_version", 1),
        "scope": "runtime/correctness preflight only",
        "experiment_id": manifest["experiment_id"],
        "fits": len(results),
        "selection_permitted": False,
        "holdout_fit_transform_score_calls": 0,
        "successful": sum(
            r["status"] in ("success", "SUCCESS", "CONVERGED", "BUDGET_CAPPED") for r in results
        ),
        "nonconverged": sum(r["status"] in ("nonconverged", "BUDGET_CAPPED") for r in results),
        "converged": sum(r["status"] == "CONVERGED" for r in results),
        "budget_capped": sum(r["status"] == "BUDGET_CAPPED" for r in results),
        "failed": sum(r["status"] == "FAILED" for r in results),
        "results": results,
    }
    atomic_write(directory / "preflight.json", json_bytes(report))
    frame = pd.DataFrame(
        [
            {
                k: r[k]
                for k in (
                    "family",
                    "candidate_id",
                    "fold",
                    "status",
                    "fit_seconds",
                    "score_seconds",
                    "peak_rss_raw",
                )
            }
            for r in results
        ]
    )
    if config.get("schema_version") == 2:
        for key in ("stop_reason", "warning_count", "iterations", "eligible"):
            frame[key] = [r[key] for r in results]
        frame["warnings"] = [json_bytes(r["warnings"]).decode() for r in results]
    atomic_write(directory / "runtime.csv", frame.to_csv(index=False).encode())
    return report


def comparison_tables(results: list[dict], manifest: dict) -> dict:
    """Complete-CV tables; this function never selects from a preflight subset."""
    expected = inventory()
    if json_bytes(manifest.get("candidates")) != json_bytes(expected):
        raise DataError("Comparison inventory mismatch")
    if len(results) != 330:
        raise DataError("All 330 frozen CV results are required before comparison")
    by_id = {c["candidate_id"]: c for c in expected}
    for result in results:
        spec = by_id.get(result.get("candidate_id"))
        if spec is None or type(result.get("fold")) is not int or result["fold"] not in range(5):
            raise DataError("Unexpected comparison result")
        validate_result(result, spec, result["fold"], manifest)
    summaries = summarize(results, expected, manifest["config"].get("optimization"))
    winners = []
    for family in (*FAMILIES, "dummy"):
        for feature in ("full", "without_PageValues"):
            winners.append(
                select(
                    [r for r in summaries if r["family"] == family and r["feature_set"] == feature]
                )
            )
    imbalance = []
    for row in summaries:
        if row["family"] == "dummy" or row["weighting"] != "balanced":
            continue
        reference = next(
            r
            for r in summaries
            if r["family"] == row["family"]
            and r["base"] == row["base"]
            and r["feature_set"] == row["feature_set"]
            and r["weighting"] == "unweighted"
        )
        imbalance.append(
            {
                "family": row["family"],
                "base": row["base"],
                "feature_set": row["feature_set"],
                **{f"delta_{m}": row[f"mean_{m}"] - reference[f"mean_{m}"] for m in METRICS},
            }
        )
    ablation = []
    for full in winners:
        if full["feature_set"] != "full":
            continue
        fixed = next(
            r
            for r in summaries
            if r["family"] == full["family"]
            and r["base"] == full["base"]
            and r["weighting"] == full["weighting"]
            and r["feature_set"] == "without_PageValues"
        )
        retuned = next(
            r
            for r in winners
            if r["family"] == full["family"] and r["feature_set"] == "without_PageValues"
        )
        for kind, other in [("fixed_parameters", fixed), ("equal_budget_retuned", retuned)]:
            ablation.append(
                {
                    "family": full["family"],
                    "comparison": kind,
                    "full_candidate_id": full["candidate_id"],
                    "ablated_candidate_id": other["candidate_id"],
                    **{
                        f"delta_without_minus_full_{m}": other[f"mean_{m}"] - full[f"mean_{m}"]
                        for m in METRICS
                    },
                }
            )
    if manifest["config"].get("schema_version") == 2:
        keys = (
            "status",
            "warning_count",
            "stopping_reasons",
            "actual_iterations",
            "converged_folds",
            "budget_capped_folds",
            "failed_folds",
            "warnings",
        )
        for comparison in imbalance:
            for label in ("balanced", "unweighted"):
                row = next(
                    r
                    for r in summaries
                    if r["family"] == comparison["family"]
                    and r["base"] == comparison["base"]
                    and r["feature_set"] == comparison["feature_set"]
                    and r["weighting"] == label
                )
                comparison.update({f"{label}_{k}": row[k] for k in keys})
        for comparison in ablation:
            for label, key in (("full", "full_candidate_id"), ("ablated", "ablated_candidate_id")):
                row = next(r for r in summaries if r["candidate_id"] == comparison[key])
                comparison.update({f"{label}_{k}": row[k] for k in keys})
    return {
        "candidate_summary": summaries,
        "cv_comparison": winners,
        "imbalance_comparison": imbalance,
        "pagevalues_ablation": ablation,
    }


def export_comparison(results: list[dict], manifest: dict, directory: Path) -> dict:
    tables = comparison_tables(results, manifest)
    selection = {
        "schema_version": manifest["config"].get("schema_version", 1),
        "experiment_id": manifest["experiment_id"],
        "optimization_policy": manifest["config"].get("optimization"),
        "source_sha256": manifest["source_sha256"],
        "split_id": manifest["split_id"],
        "complete_cv_results": 330,
        "development_estimates_only": True,
        "selection_policy": ["mean_average_precision", "mean_f1", "mean_recall", "candidate_id"],
        "selected": tables["cv_comparison"],
    }
    for name, rows in tables.items():
        frame = pd.DataFrame(rows)
        if manifest["config"].get("schema_version") == 2:
            for column in frame:
                frame[column] = frame[column].map(
                    lambda v: (
                        json_bytes(v).decode().strip() if isinstance(v, (list, tuple, dict)) else v
                    )
                )
        atomic_write(directory / f"{name}.csv", frame.to_csv(index=False).encode())
    atomic_write(directory / "fold_results.json", json_bytes(results))
    if manifest["config"].get("schema_version") == 2:
        exported = [
            {
                **r,
                "warnings": json_bytes(r["warnings"]).decode(),
                "optimization": "see fold_results.json",
                "metrics": "see fold_results.json",
            }
            for r in results
        ]
        atomic_write(
            directory / "fold_results.csv", pd.DataFrame(exported).to_csv(index=False).encode()
        )
    atomic_write(directory / "selection.json", json_bytes(selection))
    return selection


def run_refit(data: TrainingData, candidate: dict, optimization: dict | None = None) -> dict:
    """Fresh full-training fit, called only after complete selection in Phase 3B."""
    if optimization is not None:
        return _run_refit_v2(data, candidate, optimization)
    data.verify()
    spec = validate_candidate(candidate)
    columns = [c for c in FEATURES if not (spec["feature_set"] != "full" and c == "PageValues")]
    model = pipeline(spec)
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        start = time.perf_counter()
        model.fit(
            data.X.loc[:, columns], data.y.astype(int), **fit_parameters(spec, data.y.astype(int))
        )
        seconds = time.perf_counter() - start
    if any(issubclass(w.category, ConvergenceWarning) for w in notices):
        raise DataError("Selected full-training refit did not converge")
    data.verify()
    return {
        "pipeline": model,
        "fit_seconds": seconds,
        "warnings": [
            {"category": type(w.message).__name__, "message": str(w.message)} for w in notices
        ],
    }


def refit_selected(
    data: TrainingData,
    results: list[dict],
    manifest: dict,
    directory: Path,
    *,
    phase3b_authorized: bool = False,
) -> dict:
    """Guarded handoff infrastructure; never invoked on real data during Phase 3A."""
    if not phase3b_authorized:
        raise DataError("Explicit Phase 3B authorization required before final refits")
    if json_bytes(identity(data, manifest["config"])) != json_bytes(manifest):
        raise DataError("Final-refit experiment identity mismatch")
    selection = export_comparison(results, manifest, directory)
    selection_hash = sha256(json_bytes(selection))
    records = []
    cv_records = list((directory / "checkpoints").glob("*.json"))
    if len(cv_records) != 330:
        raise DataError("Complete persisted CV checkpoints required before final refits")
    remaining = 10800 - sum(read_record(p)["outcome"]["wall_seconds"] for p in cv_records)
    for winner in selection["selected"]:
        spec = next(c for c in inventory() if c["candidate_id"] == winner["candidate_id"])
        target = directory / "models" / spec["candidate_id"]
        checkpoint = directory / "refits" / f"{spec['candidate_id']}.json"
        if checkpoint.exists():
            from shopsense.artifacts import load_pipeline

            saved = read_record(checkpoint)
            if "failure" in saved or "manifest_sha256" not in saved:
                raise DataError("Prior failed/incomplete final refit requires review")
            if saved.get("selection_sha256") != selection_hash:
                raise DataError("Final-refit checkpoint selection mismatch")
            load_pipeline(
                target, trusted_local=True, expected_manifest_sha256=saved["manifest_sha256"]
            )
            records.append(saved)
            remaining -= saved["wall_seconds"]
            continue
        if remaining <= 0:
            raise DataError("Global budget exhausted before final refits")
        refit_args = (
            (data, spec, manifest["config"]["optimization"])
            if manifest["config"].get("schema_version") == 2
            else (data, spec)
        )
        outcome = bounded(run_refit, refit_args, min(remaining, LIMITS[spec["family"]]))
        if outcome["kind"] != "result":
            write_record(checkpoint, {"failure": outcome, "selection_sha256": selection_hash})
            raise DataError(f"Final refit failed: {outcome}")
        from shopsense.artifacts import publish_pipeline

        fitted = outcome["result"]
        digest = publish_pipeline(
            fitted["pipeline"],
            target,
            phase3b_authorized=True,
            metadata={
                "scope": "complete_training_selection",
                "selection_sha256": selection_hash,
                "complete_cv_results": 330,
                "candidate": spec,
                "training_fingerprint": data.fingerprint,
                "experiment_id": manifest["experiment_id"],
                "optimization": fitted.get("optimization"),
                "prediction_checks": fitted.get("prediction_checks"),
                "warnings": fitted["warnings"],
                "result_schema_version": manifest["config"].get("schema_version", 1),
            },
        )
        saved = {
            "selection_sha256": selection_hash,
            "manifest_sha256": digest,
            "candidate_id": spec["candidate_id"],
            "wall_seconds": outcome["wall_seconds"],
            "fit_seconds": fitted["fit_seconds"],
            "warnings": fitted["warnings"],
            "optimization": fitted.get("optimization"),
        }
        write_record(checkpoint, saved)
        records.append(saved)
        remaining -= outcome["wall_seconds"]
    return {"selection_sha256": selection_hash, "models": records}


def _run_fold_v2(data: TrainingData, candidate: dict, fold: int, optimization: dict) -> dict:
    from shopsense.optimization import FitFailure, checked_fit, policy

    policy(optimization)
    spec = validate_candidate(candidate)
    pairs = folds(data)
    if type(fold) is not int or fold not in range(5):
        raise DataError("Invalid frozen fold")
    fit, val = pairs[fold]
    selected = [c for c in FEATURES if not (spec["feature_set"] != "full" and c == "PageValues")]
    model = pipeline(spec, optimization=optimization)
    yfit = data.y.iloc[fit].astype(int)
    Xfit = data.X.iloc[fit].loc[:, selected]
    base = {
        "schema_version": 2,
        "candidate_id": spec["candidate_id"],
        "family": spec["family"],
        "fold": fold,
        "fit_ids_sha256": sha256(json_bytes(data.assignments.iloc[fit].row_id.tolist())),
        "validation_ids_sha256": sha256(json_bytes(data.assignments.iloc[val].row_id.tolist())),
    }
    try:
        result = checked_fit(
            model, Xfit, yfit, data.X.iloc[val].loc[:, selected], fit_parameters(spec, yfit)
        )
        diagnostic = result["optimization"]
        scores = result.pop("scores")
        predictions = result.pop("predictions")
        state = result.pop("preprocessing")
        options = fit_parameters(spec, yfit)
        record = {
            **base,
            **result,
            "status": diagnostic["status"],
            "stop_reason": diagnostic["stop_reason"],
            "eligible": True,
            "warning_count": len(result["warnings"]),
            "metrics": metrics(data.y.iloc[val].astype(int), predictions, scores),
            "iterations": diagnostic.get("n_iter"),
            "loss_summary": None
            if spec["family"] != "mlp"
            else {
                "initial": diagnostic["loss_curve"][0],
                "final": diagnostic["loss_curve"][-1],
                "minimum": min(diagnostic["loss_curve"]),
                "epochs": diagnostic["n_iter"],
            },
            "weights": None
            if not options
            else {
                "min": float(options["model__sample_weight"].min()),
                "max": float(options["model__sample_weight"].max()),
                "sum": float(options["model__sample_weight"].sum()),
            },
            "preprocessing_sha256": sha256(json_bytes(state)),
            "predictions_sha256": sha256(json_bytes(predictions.astype(int).tolist())),
            "scores_sha256": sha256(json_bytes(scores.tolist())),
            "peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_rss_units": "bytes on macOS; KiB on Linux",
        }
    except FitFailure as exc:
        record = {
            **base,
            "status": "FAILED",
            "eligible": False,
            "optimization": exc.evidence,
            "warnings": exc.evidence["warnings"],
            "failure": str(exc),
            "stop_reason": exc.evidence["stop_reason"],
            "warning_count": len(exc.evidence["warnings"]),
            "iterations": len(exc.evidence["epochs"]),
        }
    data.verify()
    return record


def _validate_v2(result: dict, candidate: dict, optimization: dict) -> None:
    from shopsense.optimization import policy, validate_evidence, validate_warnings

    policy(optimization)
    try:
        if result.get("schema_version") != 2:
            raise DataError("Incompatible old-schema result; cannot reuse under v2")
        if result["status"] == "FAILED" or result.get("eligible") is not True:
            raise DataError("FAILED/ineligible fit cannot be accepted")
        if result["warning_count"] != len(result["warnings"]):
            raise DataError("Warning count mismatch")
        diagnostic = result["optimization"]
        if candidate["family"] == "mlp":
            validate_evidence(diagnostic, result["warnings"])
            if result["iterations"] != diagnostic["n_iter"] or result["loss_summary"] != {
                "initial": diagnostic["loss_curve"][0],
                "final": diagnostic["loss_curve"][-1],
                "minimum": min(diagnostic["loss_curve"]),
                "epochs": diagnostic["n_iter"],
            }:
                raise DataError("Loss/iteration summary inconsistent with trajectory")
        else:
            validate_warnings(result["warnings"], cap=None)
            if (
                diagnostic.get("status") != "SUCCESS"
                or diagnostic.get("policy") != optimization
                or diagnostic.get("eligible") is not True
            ):
                raise DataError("MLP cap eligibility cannot be applied to other estimators")
        if (
            result["status"] != diagnostic["status"]
            or result["stop_reason"] != diagnostic["stop_reason"]
        ):
            raise DataError("Inconsistent optimization status/stopping metadata")
        checks = result["prediction_checks"]
        if (
            checks["finite"] is not True
            or checks["binary_labels"] is not True
            or checks["classes"] != [0, 1]
            or checks["probability_rows_normalized"] != (candidate["family"] != "svc")
        ):
            raise DataError("Invalid prediction-check evidence")
    except (KeyError, TypeError, IndexError) as exc:
        raise DataError(f"Incomplete v2 result: {exc}") from exc


def _status_summary(rows: list[dict]) -> dict:
    return {
        "converged_folds": sum(r["status"] == "CONVERGED" for r in rows),
        "budget_capped_folds": sum(r["status"] == "BUDGET_CAPPED" for r in rows),
        "failed_folds": sum(r["status"] == "FAILED" for r in rows),
        "status": "BUDGET_CAPPED"
        if any(r["status"] == "BUDGET_CAPPED" for r in rows)
        else rows[0]["status"],
        "warning_count": sum(r["warning_count"] for r in rows),
        "stopping_reasons": sorted({r["stop_reason"] for r in rows}),
        "actual_iterations": [r["iterations"] for r in rows],
        "warnings": [{"fold": r["fold"], **w} for r in rows for w in r["warnings"]],
    }


def _run_refit_v2(data: TrainingData, candidate: dict, optimization: dict) -> dict:
    from shopsense.optimization import checked_fit, policy

    policy(optimization)
    data.verify()
    spec = validate_candidate(candidate)
    selected = [c for c in FEATURES if not (spec["feature_set"] != "full" and c == "PageValues")]
    X = data.X.loc[:, selected]
    y = data.y.astype(int)
    model = pipeline(spec, optimization=optimization)
    result = checked_fit(model, X, y, X, fit_parameters(spec, y))
    data.verify()
    return {
        "pipeline": model,
        "fit_seconds": result["fit_seconds"],
        "warnings": result["warnings"],
        "optimization": result["optimization"],
        "prediction_checks": result["prediction_checks"],
    }
