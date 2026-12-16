"""Versioned strict SVC adapter; legacy scientific modules remain immutable."""

from __future__ import annotations

import resource
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_info, threadpool_limits

from shopsense.data import json_bytes, sha256
from shopsense.modeling import pipeline, validate_candidate
from shopsense.optimization import POLICY, finite
from shopsense.preprocessing import fitted_state
from shopsense.schema import FEATURES, DataError
from shopsense.scoring import metrics, positive_scores
from shopsense.search import folds, run_fold, run_refit

SVC_POLICY = {
    "name": "svc_strict_solver",
    "version": 2,
    "max_iter": 300000,
    "require_fit_status_zero": True,
    "convergence_warning_eligible": False,
}


def amended_pipeline(candidate, optimization):
    model = pipeline(candidate, optimization=optimization)
    if candidate["family"] == "svc":
        before = model.named_steps["model"].get_params(deep=False)
        model.set_params(model__max_iter=300000)
        after = model.named_steps["model"].get_params(deep=False)
        if {k for k in before if before[k] != after[k]} != {"max_iter"}:
            raise DataError("SVC amendment changes more than the cap")
    return model


def checked_svc(model, Xfit, yfit, Xscore):
    estimator = model.named_steps["model"]
    if estimator.max_iter != 300000 or estimator.tol != 0.001:
        raise DataError("Unapproved SVC solver policy")
    notices, error = [], None
    result = {}
    fit_seconds = None
    try:
        with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always")
            start = time.perf_counter()
            try:
                model.fit(Xfit, yfit.astype(int))
            finally:
                fit_seconds = time.perf_counter() - start
            state = fitted_state(model.named_steps["preprocess"])
            arrays = {
                k: getattr(estimator, k)
                for k in (
                    "support_vectors_",
                    "support_",
                    "dual_coef_",
                    "intercept_",
                    "class_weight_",
                    "_gamma",
                )
            }
            if not finite([arrays, state]):
                raise DataError("Non-finite SVC parameters or preprocessing")
            start = time.perf_counter()
            scores, kind = positive_scores(model, Xscore)
            predictions = np.asarray(model.predict(Xscore))
            if (
                predictions.shape != (len(Xscore),)
                or not finite(predictions)
                or not set(predictions.tolist()) <= {0, 1}
                or estimator.classes_.tolist() != [0, 1]
                or estimator._effective_probability
                or fitted_state(model.named_steps["preprocess"]) != state
            ):
                raise DataError("Invalid SVC outputs or changed preprocessing")
            result = {
                "preprocessing": state,
                "scores": scores,
                "predictions": predictions,
                "fit_seconds": fit_seconds,
                "score_seconds": time.perf_counter() - start,
                "score_type": kind,
                "threadpools": threadpool_info(),
                "prediction_checks": {
                    "finite": True,
                    "binary_labels": True,
                    "classes": [0, 1],
                    "probability_rows_normalized": False,
                },
                "fitted_svc_state_sha256": sha256(
                    json_bytes({k: np.asarray(v).tolist() for k, v in arrays.items()})
                ),
            }
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    messages = [{"category": w.category.__name__, "message": str(w.message)} for w in notices]
    iterations = None if not hasattr(estimator, "n_iter_") else estimator.n_iter_.tolist()
    fit_status = None if not hasattr(estimator, "fit_status_") else int(estimator.fit_status_)
    convergence = any(issubclass(w.category, ConvergenceWarning) for w in notices)
    numeric_warning = any(issubclass(w.category, RuntimeWarning) for w in notices)
    if error:
        reason = "numerical_failure" if "Non-finite" in error["message"] else "execution_error"
        status = "FAILED"
    elif convergence or fit_status != 0:
        status, reason = "FAILED", "solver_iteration_limit" if fit_status == 1 else "solver_error"
    elif numeric_warning:
        status, reason = "FAILED", "numerical_warning"
    elif not iterations or any(n <= 0 or n > 300000 for n in iterations):
        status, reason = "FAILED", "invalid_solver_diagnostics"
    else:
        status, reason = "SUCCESS", "solver_stopping_criterion_met"
    diagnostic = {
        "status": status,
        "eligible": status == "SUCCESS",
        "stop_reason": reason,
        "n_iter": iterations,
        "fit_status": fit_status,
        "policy": POLICY,
        "solver_policy": SVC_POLICY,
        "warnings": messages,
        "error": error,
        "fit_seconds": fit_seconds,
        "n_support": None
        if not hasattr(estimator, "n_support_")
        else estimator.n_support_.tolist(),
        "finite_parameters_and_preprocessing": bool(result),
        "observation_scope": "final_parameters_preprocessing_and_outputs",
    }
    return {**result, "optimization": diagnostic, "warnings": messages}


def amended_fold(data, candidate, fold, optimization):
    if candidate["family"] != "svc":
        return run_fold(data, candidate, fold, optimization)
    spec = validate_candidate(candidate)
    if type(fold) is not int or fold not in range(5):
        raise DataError("Invalid frozen fold")
    fit, val = folds(data)[fold]
    columns = [c for c in FEATURES if not (spec["feature_set"] != "full" and c == "PageValues")]
    model = amended_pipeline(spec, optimization)
    result = checked_svc(
        model, data.X.iloc[fit][columns], data.y.iloc[fit], data.X.iloc[val][columns]
    )
    diagnostic = result["optimization"]
    base = {
        "schema_version": 2,
        "candidate_id": spec["candidate_id"],
        "family": "svc",
        "fold": fold,
        "fit_ids_sha256": sha256(json_bytes(data.assignments.iloc[fit].row_id.tolist())),
        "validation_ids_sha256": sha256(json_bytes(data.assignments.iloc[val].row_id.tolist())),
        "status": diagnostic["status"],
        "stop_reason": diagnostic["stop_reason"],
        "eligible": diagnostic["eligible"],
        "iterations": diagnostic["n_iter"],
        "optimization": diagnostic,
        "warnings": result["warnings"],
        "warning_count": len(result["warnings"]),
    }
    if diagnostic["status"] == "FAILED":
        return {**base, "failure": diagnostic["stop_reason"]}
    scores, predictions, state = (result.pop(k) for k in ("scores", "predictions", "preprocessing"))
    data.verify()
    return {
        **base,
        **result,
        "metrics": metrics(data.y.iloc[val].astype(int), predictions, scores),
        "weights": None,
        "loss_summary": None,
        "preprocessing_sha256": sha256(json_bytes(state)),
        "predictions_sha256": sha256(json_bytes(predictions.astype(int).tolist())),
        "scores_sha256": sha256(json_bytes(scores.tolist())),
        "peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_rss_units": "bytes on macOS; KiB on Linux",
    }


def amended_refit(data, candidate, optimization):
    if candidate["family"] != "svc":
        return run_refit(data, candidate, optimization)
    data.verify()
    columns = [
        c for c in FEATURES if not (candidate["feature_set"] != "full" and c == "PageValues")
    ]
    model = amended_pipeline(candidate, optimization)
    result = checked_svc(model, data.X[columns], data.y, data.X.iloc[:32][columns])
    if result["optimization"]["status"] != "SUCCESS":
        exc = DataError("SVC final refit failed")
        exc.evidence = result["optimization"]
        raise exc
    result.pop("scores")
    result.pop("predictions")
    result.pop("preprocessing")
    data.verify()
    return {**result, "pipeline": model}
