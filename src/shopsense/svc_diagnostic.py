"""One authorized SVC cap diagnostic; never changes the principal experiment."""

from __future__ import annotations

import json
import resource
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_info, threadpool_limits

from shopsense.artifacts import read_record
from shopsense.data import json_bytes, sha256
from shopsense.mlp_diagnostic import preprocessing_audit
from shopsense.modeling import inventory, pipeline
from shopsense.optimization import finite
from shopsense.preprocessing import fitted_state
from shopsense.schema import FEATURES, DataError
from shopsense.scoring import positive_scores
from shopsense.search import folds, validate_result
from shopsense.training import context

PARENT = "c07c5a4be7dc4c6e2afaaae5747f88abce53831f2c89b49b354eefac683f1e28"
CANDIDATE = "7fea2622a3fb19bc344037aa0ca076d9e6921e1a8a3762820bbf3619680bfa44"
CHECKPOINT = "31889aa68b0e037ce507ea8734b4daf01779df9c138950419987646830df201b"
CAP = 300000
FOLD = 0
EVIDENCE = Path("artifacts/phase03b_r1_verification")


def candidate():
    return next(c for c in inventory() if c["candidate_id"] == CANDIDATE)


def cap_warning(cap):
    return (
        f"Solver terminated early (max_iter={cap}).  Consider pre-processing your data "
        "with StandardScaler or MinMaxScaler."
    )


def solver_status(n_iter, fit_status, notices, numerical, outputs, *, error=None):
    """Cap termination is distinct from instability; absent iterations stay null."""
    if error is not None:
        return "FAILED", "execution_error"
    if not numerical:
        return "FAILED", "non_finite_state"
    if not outputs:
        return "FAILED", "invalid_decision_outputs"
    if (
        n_iter is None
        or not isinstance(n_iter, list)
        or len(n_iter) != 1
        or any(type(n) is not int or n <= 0 or n > CAP for n in n_iter)
        or type(fit_status) is not int
    ):
        return "FAILED", "missing_or_invalid_solver_diagnostics"
    convergence = [w for w in notices if w["is_convergence"]]
    if any(w["is_numerical"] for w in notices):
        return "FAILED", "numerical_warning"
    if (
        fit_status == 1
        and n_iter == [CAP]
        and len(convergence) == 1
        and convergence[0]["message"] == cap_warning(CAP)
    ):
        return "ITERATION_CAPPED", "solver_iteration_limit"
    if convergence:
        return "FAILED", "unexpected_convergence_warning"
    if fit_status != 0:
        return "FAILED", "unsuccessful_solver_termination"
    return "CONVERGED", "solver_stopping_criterion_met"


def diagnostic_pipeline():
    model = pipeline(candidate())
    original = model.named_steps["model"].get_params(deep=False)
    if original["max_iter"] != 100000:
        raise DataError("Historical SVC cap changed")
    model.set_params(model__max_iter=CAP)
    changed = model.named_steps["model"].get_params(deep=False)
    if {k for k in changed if changed[k] != original[k]} != {"max_iter"}:
        raise DataError("Diagnostic may change only the SVC iteration cap")
    return model, original, changed


def fit_case(X, y, row_ids, expected_preprocessing_sha256=None):
    """Worker gets only fitting rows; no validation/holdout frame or target."""
    columns = [c for c in FEATURES if c != "PageValues"]
    if (
        list(X.columns) != columns
        or len(X) != len(y)
        or len(X) != len(row_ids)
        or not X.index.equals(y.index)
        or set(y.astype(int)) != {0, 1}
    ):
        raise DataError("Invalid fitting-only diagnostic input")
    model, original, params = diagnostic_pipeline()
    estimator = model.named_steps["model"]
    notices, error, audit = [], None, None
    numerical = outputs = False
    output_checks = {}
    fit_seconds = None
    checks_seconds = None
    pools = []
    try:
        with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always")
            start = time.perf_counter()
            try:
                model.fit(X, y.astype(int))
            finally:
                fit_seconds = time.perf_counter() - start
            start = time.perf_counter()
            audit = preprocessing_audit(model.named_steps["preprocess"], X)
            state = fitted_state(model.named_steps["preprocess"])
            margins, kind = positive_scores(model, X)
            predictions = np.asarray(model.predict(X))
            output_checks = {
                "finite_margins": bool(np.isfinite(margins).all()),
                "margin_shape": list(margins.shape) == [len(X)],
                "decision_margin_kind": kind == "decision_margin",
                "binary_predictions": bool(
                    predictions.shape == (len(X),)
                    and finite(predictions)
                    and set(predictions.tolist()) <= {0, 1}
                ),
                "positive_class_orientation": estimator.classes_.tolist() == [0, 1],
                "no_calibration": not estimator._effective_probability,
                "preprocessing_unchanged": fitted_state(model.named_steps["preprocess"]) == state,
                "preprocessing_matches_reference": expected_preprocessing_sha256 is None
                or sha256(json_bytes(state)) == expected_preprocessing_sha256,
            }
            numerical = finite(
                [
                    estimator.support_vectors_,
                    estimator.dual_coef_,
                    estimator.intercept_,
                    estimator._gamma,
                    estimator.class_weight_,
                    state,
                ]
            )
            outputs = all(output_checks.values())
            output_checks.update(
                margins_sha256=sha256(json_bytes(margins.tolist())),
                predictions_sha256=sha256(json_bytes(predictions.tolist())),
                margin_min=float(margins.min()),
                margin_max=float(margins.max()),
            )
            checks_seconds = time.perf_counter() - start
            pools = threadpool_info()
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    messages = [
        {
            "category": w.category.__name__,
            "message": str(w.message),
            "is_convergence": issubclass(w.category, ConvergenceWarning),
            "is_numerical": issubclass(w.category, RuntimeWarning),
        }
        for w in notices
    ]
    n_iter = None if not hasattr(estimator, "n_iter_") else estimator.n_iter_.tolist()
    fit_status = None if not hasattr(estimator, "fit_status_") else int(estimator.fit_status_)
    status, reason = solver_status(n_iter, fit_status, messages, numerical, outputs, error=error)
    return {
        "schema_version": 1,
        "candidate": candidate(),
        "fold": FOLD,
        "fit_rows": len(X),
        "fit_ids_sha256": sha256(json_bytes(row_ids)),
        "original_params": original,
        "params": params,
        "status": status,
        "stop_reason": reason,
        "eligible_for_principal_experiment": False,
        "n_iter": n_iter,
        "fit_status": fit_status,
        "fit_seconds": fit_seconds,
        "checks_seconds": checks_seconds,
        "n_support": None
        if not hasattr(estimator, "n_support_")
        else estimator.n_support_.tolist(),
        "support_indices_sha256": None
        if not hasattr(estimator, "support_")
        else sha256(json_bytes(estimator.support_.tolist())),
        "finite_parameters": numerical,
        "valid_outputs": outputs,
        "output_checks": output_checks,
        "preprocessing": audit,
        "warnings": messages,
        "error": error,
        "threadpools": pools,
        "peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_rss_units": "bytes on macOS; KiB on Linux",
        "validation_fit_transform_predict_score_calls": 0,
        "holdout_fit_transform_predict_score_calls": 0,
        "performance_metrics_calculated": False,
    }


def prepare():
    """Verify original lineage and extract fitting-only worker arguments."""
    data, parent, directory = context(Path("configs/training-v1.toml"))
    saved = json.loads((directory / "inventory.json").read_bytes())
    if parent["experiment_id"] != PARENT or json_bytes(saved) != json_bytes(parent):
        raise DataError("Principal experiment identity changed")
    checkpoint = directory / "checkpoints" / f"{CHECKPOINT}.json"
    failed = read_record(checkpoint)
    result = failed["outcome"]["result"]
    fold = parent["folds"][FOLD]
    if (
        failed["experiment_id"] != PARENT
        or failed["task_id"] != CHECKPOINT
        or result["candidate_id"] != CANDIDATE
        or result["status"] != "FAILED"
        or result["eligible"] is not False
        or result["fold"] != FOLD
        or result["fit_ids_sha256"] != fold["fit_ids_sha256"]
        or result["validation_ids_sha256"] != fold["validation_ids_sha256"]
        or result["warnings"]
        != [{"category": "ConvergenceWarning", "message": cap_warning(100000)}]
    ):
        raise DataError("Original failed checkpoint lineage changed")
    specs = {c["candidate_id"]: c for c in inventory()}
    references = []
    for p in sorted((directory / "checkpoints").glob("*.json")):
        r = read_record(p)["outcome"]["result"]
        spec = specs[r["candidate_id"]]
        if r["status"] != "FAILED":
            validate_result(r, spec, r["fold"], parent)
        if (spec["family"], spec["feature_set"], r["fold"], r["status"]) == (
            "svc",
            "without_PageValues",
            FOLD,
            "SUCCESS",
        ):
            references.append(
                {
                    "checkpoint": p.name,
                    "sha256": sha256(p.read_bytes()),
                    "preprocessing_sha256": r["preprocessing_sha256"],
                }
            )
    hashes = {r["preprocessing_sha256"] for r in references}
    if len(hashes) != 1:
        raise DataError("No unambiguous fitting-fold preprocessing reference")
    fitting, _ = folds(data)[FOLD]
    X = data.X.iloc[fitting].drop(columns="PageValues").copy(deep=True)
    y = data.y.iloc[fitting].astype(int).copy(deep=True)
    row_ids = data.assignments.iloc[fitting].row_id.tolist()
    if len(X) != 7891 or sha256(json_bytes(row_ids)) != fold["fit_ids_sha256"]:
        raise DataError("Wrong frozen fitting observations")
    body = {
        "schema_version": 1,
        "phase": "3B-R1",
        "execution": "one_targeted_diagnostic_only",
        "parent_experiment_id": PARENT,
        "parent_inventory_sha256": sha256((directory / "inventory.json").read_bytes()),
        "original_checkpoint": str(checkpoint.relative_to(Path.cwd())),
        "original_checkpoint_sha256": sha256(checkpoint.read_bytes()),
        "candidate": candidate(),
        "fold": fold,
        "source_sha256": parent["source_sha256"],
        "assignment_sha256": parent["assignment_sha256"],
        "split_id": parent["split_id"],
        "training_fingerprint": data.fingerprint,
        "environment": parent["environment"],
        "max_iter": CAP,
        "original_max_iter": 100000,
        "worker_seconds": 300,
        "threads": 1,
        "preprocessing_references": references,
        "code_sha256": {
            **parent["code_sha256"],
            "svc_diagnostic.py": sha256(Path(__file__).read_bytes()),
            "mlp_diagnostic.py": sha256(Path(__file__).with_name("mlp_diagnostic.py").read_bytes()),
            "diagnose_svc.py": sha256(Path("scripts/diagnose_svc.py").read_bytes()),
        },
    }
    manifest = {**body, "diagnostic_id": sha256(json_bytes(body))}
    output = Path("artifacts/diagnostics/svc/v1") / manifest["diagnostic_id"]
    return manifest, output, (X, y, row_ids, next(iter(hashes)))


def validate_diagnostic(record, manifest):
    """Validate finite completed diagnostics without any further fitting."""
    if record["diagnostic_id"] != manifest["diagnostic_id"]:
        raise DataError("Wrong diagnostic identity")
    outcome = record["outcome"]
    if outcome["kind"] != "result":
        raise DataError("Diagnostic worker did not complete")
    r = outcome["result"]
    if (
        r["candidate"] != manifest["candidate"]
        or r["fit_rows"] != 7891
        or r["fit_ids_sha256"] != manifest["fold"]["fit_ids_sha256"]
        or r["fold"] != FOLD
        or r["params"] != {**r["original_params"], "max_iter": CAP}
        or r["original_params"] != diagnostic_pipeline()[1]
        or r["eligible_for_principal_experiment"] is not False
        or not finite([r["fit_seconds"], r["checks_seconds"], outcome["wall_seconds"]])
        or not 0 < outcome["wall_seconds"] <= 300
        or r["validation_fit_transform_predict_score_calls"] != 0
        or r["holdout_fit_transform_predict_score_calls"] != 0
        or r["performance_metrics_calculated"] is not False
    ):
        raise DataError("Diagnostic contract mismatch")
    expected = solver_status(
        r["n_iter"],
        r["fit_status"],
        r["warnings"],
        r["finite_parameters"],
        r["valid_outputs"],
        error=r["error"],
    )
    if (r["status"], r["stop_reason"]) != expected:
        raise DataError("Inconsistent diagnostic stopping status")
    if r["status"] == "CONVERGED" and (
        not all(r["preprocessing"]["checks"].values())
        or r["preprocessing"]["state_sha256"]
        != manifest["preprocessing_references"][0]["preprocessing_sha256"]
        or sum(r["n_support"]) > r["fit_rows"]
        or any(p["num_threads"] > 1 for p in r["threadpools"])
    ):
        raise DataError("Invalid converged diagnostic evidence")
    return r
