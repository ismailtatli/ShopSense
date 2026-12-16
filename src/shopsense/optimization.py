"""Versioned MLP bounded-training eligibility. Convergence means criterion only."""

from __future__ import annotations

import time
import warnings
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_info, threadpool_limits

from shopsense.data import json_bytes
from shopsense.preprocessing import fitted_state
from shopsense.schema import DataError
from shopsense.scoring import positive_scores

POLICY = {
    "version": 1,
    "name": "mlp_bounded_finite",
    "max_iter": 1000,
    "early_stopping": False,
    "warm_start": False,
    "random_state": 42,
}
ELIGIBLE = ("CONVERGED", "BUDGET_CAPPED")


def policy(value: dict) -> dict:
    if json_bytes(value) != json_bytes(POLICY):
        raise DataError("Unapproved optimization policy")
    return dict(POLICY)


def finite(value) -> bool:
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return all(finite(v) for v in value)
    if isinstance(value, (np.ndarray, np.number, float, int)):
        return bool(np.isfinite(value).all())
    return True


def clean_failure(value):
    """JSON-safe evidence of failed arithmetic; never used to repair fit outputs."""
    if isinstance(value, dict):
        return {k: clean_failure(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [clean_failure(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else str(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def replay(losses: list, tol=1e-4) -> list[int]:
    if not losses or not finite(losses):
        raise DataError("Non-finite or missing training losses")
    best, counter, counters = float("inf"), 0, []
    for loss in losses:
        counter = counter + 1 if loss > best - tol else 0
        best = min(best, loss)
        counters.append(counter)
    return counters


def expected_cap_warning(cap: int) -> str:
    return (
        f"Stochastic Optimizer: Maximum iterations ({cap}) reached "
        "and the optimization hasn't converged yet."
    )


def validate_warnings(notices: list[dict], *, cap: int | None) -> None:
    for w in notices:
        if not isinstance(w, dict) or set(w) != {"category", "message"}:
            raise DataError("Malformed warning record")
        if w["category"] == "ConvergenceWarning":
            if cap is None or w["message"] != expected_cap_warning(cap):
                raise DataError("Unexpected convergence warning; fit ineligible")
        elif w["category"] == "UserWarning" and w["message"].startswith(
            (
                "Unseen categorical values (one-hot unknown handling):",
                "Missing feature cells passed to configured imputers:",
            )
        ):
            continue
        else:
            raise DataError(f"Unexpected/numerical warning: {w}")


def validate_evidence(evidence: dict, notices: list[dict]) -> None:
    try:
        if not isinstance(evidence, dict) or evidence["policy"] != POLICY:
            raise DataError("Missing/incompatible optimization policy")
        n, cap = evidence["n_iter"], evidence["max_iter"]
        losses = evidence["loss_curve"]
        epochs = evidence["epochs"]
        if (
            type(n) is not int
            or n < 1
            or n > cap
            or cap != 1000
            or len(losses) != n
            or len(epochs) != n
        ):
            raise DataError("Incomplete optimization trajectory")
        if evidence["observation_scope"] != "epoch_end_and_final_state":
            raise DataError("Unexpected diagnostic observation scope")
        counters = replay(losses)
        for i, epoch in enumerate(epochs):
            if (
                epoch["epoch"] != i + 1
                or epoch["loss"] != losses[i]
                or epoch["no_improvement_count"] != counters[i]
                or epoch["parameters_finite"] is not True
                or epoch["optimizer_finite"] is not True
            ):
                raise DataError("Numerical failure or inconsistent epoch diagnostics")
        if (
            evidence["final_parameters_finite"] is not True
            or evidence["final_optimizer_finite"] is not True
        ):
            raise DataError("Non-finite final learned state")
        if (
            evidence["stopping_counter"] != counters[-1]
            or evidence["tol"] != 1e-4
            or evidence["patience"] != 20
        ):
            raise DataError("Optimization stopping metadata mismatch")
        validate_warnings(notices, cap=cap)
        caps = [w for w in notices if w["category"] == "ConvergenceWarning"]
        criterion = counters[-1] > 20
        if criterion and not caps:
            status, reason = "CONVERGED", "training_loss_criterion"
        elif n == cap and not criterion and len(caps) == 1:
            status, reason = "BUDGET_CAPPED", "max_iter_reached"
        else:
            raise DataError("Unexplained or inconsistent MLP stopping outcome")
        if (
            evidence["status"] != status
            or evidence["stop_reason"] != reason
            or evidence["criterion_converged"] is not criterion
            or evidence["eligible"] is not True
        ):
            raise DataError("Optimization status/eligibility mismatch")
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise DataError(f"Incomplete optimization diagnostics: {exc}") from exc


def mlp_evidence(estimator, epochs: list[dict], notices: list[dict]) -> dict:
    losses = [float(v) for v in estimator.loss_curve_]
    counter = int(estimator._no_improvement_count)
    criterion = counter > estimator.n_iter_no_change
    capped = estimator.n_iter_ == estimator.max_iter and not criterion
    evidence = {
        "policy": dict(POLICY),
        "max_iter": int(estimator.max_iter),
        "n_iter": int(estimator.n_iter_),
        "tol": estimator.tol,
        "patience": estimator.n_iter_no_change,
        "loss_curve": losses,
        "epochs": epochs,
        "stopping_counter": counter,
        "observation_scope": "epoch_end_and_final_state",
        "final_parameters_finite": finite([estimator.coefs_, estimator.intercepts_]),
        "final_optimizer_finite": finite(vars(estimator._optimizer)),
        "status": "BUDGET_CAPPED" if capped else "CONVERGED",
        "stop_reason": "max_iter_reached" if capped else "training_loss_criterion",
        "criterion_converged": bool(criterion),
        "eligible": True,
    }
    validate_evidence(evidence, notices)
    return evidence


class FitFailure(DataError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = clean_failure(evidence)


def checked_fit(model, Xfit, yfit, Xscore, options: dict) -> dict:
    """One shared check path for CV and future training refits; never selects."""
    estimator = model.named_steps["model"]
    is_mlp = isinstance(estimator, MLPClassifier)
    epochs = []
    notices = []
    start = time.perf_counter()
    original = MLPClassifier._update_no_improvement_count

    def observe(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if self is estimator:
            epochs.append(
                {
                    "epoch": int(self.n_iter_),
                    "loss": float(self.loss_curve_[-1]),
                    "no_improvement_count": int(self._no_improvement_count),
                    "parameters_finite": finite([self.coefs_, self.intercepts_]),
                    "optimizer_finite": finite(vars(self._optimizer)),
                }
            )

    observer = (
        patch.object(MLPClassifier, "_update_no_improvement_count", observe)
        if is_mlp
        else nullcontext()
    )
    try:
        with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as notices, observer:
            warnings.simplefilter("always")
            if is_mlp and (
                estimator.max_iter != 1000
                or estimator.early_stopping
                or estimator.warm_start
                or estimator.random_state != 42
                or estimator.tol != 1e-4
                or estimator.n_iter_no_change != 20
                or estimator.solver != "adam"
                or estimator.activation != "relu"
            ):
                raise DataError("MLP parameters differ from approved bounded policy")
            model.fit(Xfit, yfit, **options)
            fit_seconds = time.perf_counter() - start
            state = fitted_state(model.named_steps["preprocess"])
            scoring_start = time.perf_counter()
            scores, kind = positive_scores(model, Xscore)
            predictions = np.asarray(model.predict(Xscore))
            if (
                predictions.shape != (len(Xscore),)
                or not finite(predictions)
                or not set(predictions.tolist()) <= {0, 1}
            ):
                raise DataError("Invalid binary predictions")
            if model.classes_.tolist() != [0, 1]:
                raise DataError("Model class orientation mismatch")
            if fitted_state(model.named_steps["preprocess"]) != state or not finite(state):
                raise DataError("Invalid or changed preprocessing state")
            score_seconds = time.perf_counter() - scoring_start
            pools = threadpool_info()
        messages = [{"category": w.category.__name__, "message": str(w.message)} for w in notices]
        if is_mlp:
            diagnostic = mlp_evidence(estimator, epochs, messages)
        else:
            validate_warnings(messages, cap=None)
            if getattr(estimator, "fit_status_", 0) != 0:
                raise DataError("SVC solver did not converge; MLP policy does not apply")
            if getattr(estimator, "_effective_probability", False):
                raise DataError("Implicit SVC calibration is forbidden")
            diagnostic = {
                "n_iter": None
                if not hasattr(estimator, "n_iter_")
                else np.asarray(estimator.n_iter_).tolist(),
                "status": "SUCCESS",
                "stop_reason": "estimator_fit_completed",
                "criterion_converged": None,
                "eligible": True,
                "observation_scope": "outputs_and_preprocessing",
                "policy": dict(POLICY),
            }
        return {
            "optimization": diagnostic,
            "warnings": messages,
            "fit_seconds": fit_seconds,
            "score_seconds": score_seconds,
            "predictions": predictions,
            "scores": scores,
            "score_type": kind,
            "preprocessing": state,
            "threadpools": pools,
            "prediction_checks": {
                "finite": True,
                "binary_labels": True,
                "classes": [0, 1],
                "probability_rows_normalized": kind != "decision_margin",
            },
        }
    except Exception as exc:
        failed = {
            "status": "FAILED",
            "eligible": False,
            "stop_reason": "numerical_or_execution_error",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "epochs": epochs,
            "warnings": [
                {"category": w.category.__name__, "message": str(w.message)} for w in notices
            ],
            "policy": dict(POLICY),
        }
        raise FitFailure(str(exc), failed) from exc
