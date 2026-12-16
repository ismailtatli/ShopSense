"""Phase 3A-R1: fixed-anchor, training-loss diagnostics; no model selection."""

from __future__ import annotations

import inspect
import resource
import time
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_info, threadpool_limits

from shopsense.data import json_bytes, sha256
from shopsense.modeling import inventory, pipeline, validate_candidate
from shopsense.preprocessing import fitted_state
from shopsense.schema import CATEGORICAL, FEATURES, NUMERIC, DataError, prepare_features
from shopsense.search import fit_parameters, folds
from shopsense.split import TrainingData

CAPS = (500, 1000)
FOLD = 0


def anchors() -> list[dict]:
    return [c for c in inventory() if c["family"] == "mlp" and c["base"] == 0]


def stopping_trace(losses, tol=1e-4) -> list[dict]:
    """Replay installed training-loss rule, including strict '>' and running best."""
    values = np.asarray(losses, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise DataError("Training losses must be a nonempty finite vector")
    best, counter, records = float("inf"), 0, []
    for epoch, loss in enumerate(values, start=1):
        previous = best
        insufficient = bool(loss > best - tol)
        counter = counter + 1 if insufficient else 0
        best = min(best, float(loss))
        records.append(
            {
                "epoch": epoch,
                "loss": float(loss),
                "previous_best": None if not np.isfinite(previous) else previous,
                "best_loss": best,
                "no_improvement_count": counter,
                "sufficient_improvement": not insufficient,
            }
        )
    return records


def loss_summary(losses) -> dict:
    values = np.asarray(losses, dtype=float)
    trace = stopping_trace(values)
    windows = {}
    for width in (20, 50):
        if len(values) < width:
            continue
        tail = values[-width:]
        before = values[:-width]
        best_before = float(np.min(before)) if len(before) else float(tail[0])
        improvement = best_before - float(np.min(tail))
        windows[str(width)] = {
            "values": tail.tolist(),
            "first_epoch": len(values) - width + 1,
            "net_loss_drop": float(tail[0] - tail[-1]),
            "relative_net_loss_drop": float((tail[0] - tail[-1]) / tail[0]),
            "linear_slope_per_epoch": float(np.polyfit(np.arange(width), tail, 1)[0]),
            "running_best_drop": improvement,
            "running_best_drop_in_tol_units": improvement / 1e-4,
            "loss_increases": int(np.sum(np.diff(tail) > 0)),
            "sufficient_improvement_epochs": sum(
                r["sufficient_improvement"] for r in trace[-width:]
            ),
        }
    return {
        "epochs": len(values),
        "initial": float(values[0]),
        "final": float(values[-1]),
        "best": float(values.min()),
        "best_epoch": int(values.argmin()) + 1,
        "terminal_no_improvement_count": trace[-1]["no_improvement_count"],
        "max_no_improvement_count": max(r["no_improvement_count"] for r in trace),
        "windows": windows,
    }


def finite_state(value) -> bool:
    if isinstance(value, dict):
        return all(finite_state(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return all(finite_state(v) for v in value)
    if isinstance(value, (np.ndarray, float, int, np.number)):
        return bool(np.isfinite(value).all())
    return True


def preprocessing_audit(processor, X) -> dict:
    clean, _ = prepare_features(X, without_pagevalues="PageValues" not in X)
    numeric = [c for c in NUMERIC if c in X]
    state = fitted_state(processor)
    transformed = processor.transform(X)
    actual_means = np.asarray(state["means"])
    expected_means = clean[numeric].mean().to_numpy(dtype=float)
    expected_medians = clean[numeric].median().to_numpy(dtype=float)
    continuous = transformed[:, : len(numeric)]
    categories = transformed[:, len(numeric) :]
    checks = {
        "medians_fit_only": bool(np.allclose(state["medians"], expected_medians)),
        "means_fit_only": bool(np.allclose(actual_means, expected_means)),
        "variances_fit_only": bool(np.allclose(state["variances"], clean[numeric].var(ddof=0))),
        "fitted_rows_correct": state["fitted_rows"] == len(X),
        "numeric_zero_mean": bool(np.allclose(continuous.mean(axis=0), 0, atol=1e-10)),
        "numeric_unit_variance": bool(
            np.allclose(
                continuous.std(axis=0),
                np.where(np.asarray(state["variances"]) > 0, 1, 0),
                atol=1e-10,
            )
        ),
        "one_hot_binary": bool(np.isin(categories, [0.0, 1.0]).all()),
        "one_hot_sum_seven": bool(np.all(categories.sum(axis=1) == len(CATEGORICAL))),
        "finite": bool(np.isfinite(transformed).all()),
    }
    if not all(checks.values()):
        raise DataError(f"Diagnostic preprocessing audit failed: {checks}")
    return {
        "checks": checks,
        "state": state,
        "state_sha256": sha256(json_bytes(state)),
        "transformed_shape": list(transformed.shape),
        "numeric_max_absolute": dict(
            zip(numeric, np.abs(continuous).max(axis=0).tolist(), strict=True)
        ),
        "numeric_zero_fractions": clean[numeric].eq(0).mean().to_dict(),
    }


def fit_anchor(data: TrainingData, candidate: dict, cap: int) -> dict:
    """Fresh independent fit on saved fold 0 fitting rows only; never predicts."""
    spec = validate_candidate(candidate)
    if spec not in anchors() or type(cap) is not int or cap not in CAPS:
        raise DataError("Only approved MLP anchors and caps 500/1000 are authorized")
    data.verify()
    fit, _ = folds(data)[FOLD]
    columns = [c for c in FEATURES if not (spec["feature_set"] != "full" and c == "PageValues")]
    X = data.X.iloc[fit].loc[:, columns]
    y = data.y.iloc[fit].astype(int)
    model = pipeline(spec)
    model.set_params(model__max_iter=cap)
    estimator = model.named_steps["model"]
    if estimator.early_stopping or estimator.warm_start or estimator.random_state != 42:
        raise DataError("Diagnostic MLP safeguards changed")
    options = fit_parameters(spec, y)
    original = MLPClassifier._update_no_improvement_count
    epochs = []

    def observe(self, *args, **kwargs):
        previous = self.best_loss_
        original(self, *args, **kwargs)
        epochs.append(
            {
                "epoch": int(self.n_iter_),
                "loss": float(self.loss_curve_[-1]),
                "previous_best": None if not np.isfinite(previous) else float(previous),
                "best_loss": float(self.best_loss_),
                "no_improvement_count": int(self._no_improvement_count),
                "parameters_finite": finite_state([self.coefs_, self.intercepts_]),
                "optimizer_finite": finite_state(vars(self._optimizer)),
                "coefficient_l2": float(np.sqrt(sum(np.sum(v * v) for v in self.coefs_))),
                "optimizer_learning_rate": float(self._optimizer.learning_rate),
            }
        )

    with (
        threadpool_limits(limits=1),
        warnings.catch_warnings(record=True) as notices,
        patch.object(MLPClassifier, "_update_no_improvement_count", observe),
    ):
        warnings.simplefilter("always")
        start = time.perf_counter()
        model.fit(X, y, **options)
        seconds = time.perf_counter() - start
        audit = preprocessing_audit(model.named_steps["preprocess"], X)
        pools = threadpool_info()
    losses = estimator.loss_curve_
    replay = stopping_trace(losses, estimator.tol)
    for actual, expected in zip(epochs, replay, strict=True):
        if any(
            actual[k] != expected[k] for k in ("epoch", "loss", "best_loss", "no_improvement_count")
        ):
            raise DataError("Recorded stopping counters do not match the installed rule")
    finite = all(r["parameters_finite"] and r["optimizer_finite"] for r in epochs)
    finite &= bool(np.isfinite(losses).all())
    convergence_warning = any(issubclass(w.category, ConvergenceWarning) for w in notices)
    stopped_by_criterion = estimator._no_improvement_count > estimator.n_iter_no_change
    data.verify()
    return {
        "schema_version": 1,
        "candidate": spec,
        "cap": cap,
        "fold": FOLD,
        "fit_rows": len(X),
        "fit_ids_sha256": sha256(json_bytes(data.assignments.iloc[fit].row_id.tolist())),
        "status": "converged"
        if stopped_by_criterion and not convergence_warning and finite
        else "nonconverged",
        "n_iter": int(estimator.n_iter_),
        "fit_seconds": seconds,
        "warnings": [
            {"category": type(w.message).__name__, "message": str(w.message)} for w in notices
        ],
        "params": estimator.get_params(deep=False),
        "loss_curve": list(losses),
        "loss_summary": loss_summary(losses),
        "epoch_diagnostics": epochs,
        "finite_parameters_optimizer_and_loss": bool(finite),
        "preprocessing": audit,
        "threadpools": pools,
        "weights": None
        if not options
        else {
            "sha256": sha256(json_bytes(options["model__sample_weight"].tolist())),
            "min": float(options["model__sample_weight"].min()),
            "max": float(options["model__sample_weight"].max()),
            "sum": float(options["model__sample_weight"].sum()),
        },
        "peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "validation_transform_or_score_calls": 0,
        "holdout_fit_transform_score_calls": 0,
        "installed_stopping_source_sha256": sha256(inspect.getsource(original).encode()),
    }


def historical_records(root: Path) -> list[dict]:
    """Extract every old nonconverged MLP record without altering its artifact."""
    import json

    records = []
    for path in sorted(root.glob("*/preflight.json")):
        report = json.loads(path.read_bytes())
        manifest = json.loads(path.with_name("inventory.json").read_bytes())
        candidates = {c["candidate_id"]: c for c in manifest["candidates"]}
        for result in report["results"]:
            if result["family"] == "mlp" and result["status"] == "nonconverged":
                records.append(
                    {
                        "artifact": str(path),
                        "artifact_sha256": sha256(path.read_bytes()),
                        "experiment_id": report["experiment_id"],
                        "candidate": candidates[result["candidate_id"]],
                        "result": result,
                        "complete_loss_curve_recorded": False,
                        "historical_finite_parameters_recorded": False,
                    }
                )
    if not records:
        raise DataError("No historical MLP evidence found")
    return records
