"""Frozen, once-only holdout inference and inference-free result reproduction."""

from __future__ import annotations

import csv
import io
import json
import pickle
import tarfile
import time
import tomllib
import warnings
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve
from threadpoolctl import threadpool_limits

from shopsense.artifacts import atomic_write, load_pipeline, read_record, write_record
from shopsense.cli import phase2_configuration
from shopsense.data import CSV_NAME, environment, json_bytes, sha256
from shopsense.preprocessing import fitted_state
from shopsense.schema import FEATURES, DataError
from shopsense.scoring import metrics, positive_scores
from shopsense.search import folds, select
from shopsense.split import load, training

EXPERIMENT = "8c8a5865b33be1aede5b955107ba1dd5564c50fb48b1d843a1dcca98a576864d"
PRIMARY = "21f1df6b5693cfe0557c2aa28effc7a354f0428e2fb470f80df087e08cd8e1d4"
REGISTRY_SHA = "c6cd9e8ee17cf442ba1e256d89f31fb442c97b41b9eb22eb29e15d03b8d5686c"
ROOT = Path("artifacts/training/v2") / EXPERIMENT
EVIDENCE = Path("artifacts/phase04_verification")
CONFIG = {
    "schema_version": 1,
    "phase": "4",
    "experiment_id": EXPERIMENT,
    "registry": "artifacts/phase03b_r2_verification/model_registry.json",
    "registry_sha256": REGISTRY_SHA,
    "output": "artifacts/evaluation/v1",
    "primary_candidate": PRIMARY,
    "model_order": ["tree", "svc", "mlp", "forest", "dummy"],
    "feature_sets": ["full", "without_PageValues"],
    "metrics": ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"],
    "class_order": [0, 1],
    "positive_class": 1,
    "zero_division": 0,
    "holdout_rows": 2466,
    "negative_support": 2084,
    "positive_support": 382,
    "native_decisions": True,
    "roc_drop_intermediate": False,
    "pr_drop_intermediate": False,
    "figure_dpi": 300,
    "figure_font": "DejaVu Sans",
    "figure_version": 1,
}
POLICY = {
    "selection": "none; primary frozen by development CV regardless of holdout outcomes",
    "decisions": "native predict(); no thresholds changed",
    "ranking": "SVC: oriented decision_function; others: Revenue=1 predict_proba column",
    "roc": "sklearn roc_curve(pos_label=1, drop_intermediate=False); all empirical cutoffs",
    "pr": "sklearn precision_recall_curve(pos_label=1, drop_intermediate=False); steps-post",
    "ap": "average_precision_score; not trapezoidal PR-AUC",
    "confusion": "rows actual, columns predicted; labels [0,1]; integer counts",
    "feature_contrast": (
        "separately development-CV-selected full vs ablated pipelines; "
        "not fixed-parameter causal effect"
    ),
    "comparison_order": "family then feature set; never ordered by holdout performance",
    "uncertainty": (
        "point estimates; no post-hoc bootstrap, significance test, calibration or tuning"
    ),
    "repeat": "one global inference reservation; reports only consume frozen outputs",
}
METRIC_COLUMNS = [
    "model_id",
    "family",
    "feature_set",
    "primary",
    "rows",
    "support_0",
    "support_1",
    *CONFIG["metrics"],
    "tn",
    "fp",
    "fn",
    "tp",
    "no_predicted_positives",
    "score_kind",
    "optimization_status",
    "warning_count",
]
OUTPUT_SCHEMAS = {
    "prediction_row": ["row_id", "y_true", "y_pred", "score"],
    "metrics": METRIC_COLUMNS,
    "roc_points": ["model_id", "point", "fpr", "tpr", "threshold", "positive_infinite_threshold"],
    "pr_points": ["model_id", "point", "precision", "recall", "threshold", "terminal_point"],
    "confusion_matrices": ["model_id", "labels", "matrix"],
    "cv_holdout_comparison": [
        "model_id",
        "family",
        "feature_set",
        *[
            prefix + k
            for prefix in ["cv_mean_", "cv_sd_", "holdout_", "holdout_minus_cv_"]
            for k in CONFIG["metrics"]
        ],
    ],
    "feature_set_comparison": [
        "family",
        "contrast",
        "full_model_id",
        "ablated_model_id",
        *["without_minus_full_" + k for k in CONFIG["metrics"]],
    ],
}


def configuration(path=Path("configs/evaluation-v1.toml")):
    value = tomllib.loads(path.read_text())
    if json_bytes(value) != json_bytes(CONFIG):
        raise DataError("Evaluation configuration differs from authorized fixed policy")
    return value


def no_fitting():
    """Protect both complete pipelines and every learned component during evaluation."""
    names = [
        "sklearn.pipeline.Pipeline.fit",
        "sklearn.pipeline.Pipeline.fit_transform",
        "shopsense.preprocessing.FeatureAdapter.fit",
        "sklearn.impute.SimpleImputer.fit",
        "sklearn.preprocessing.StandardScaler.fit",
        "sklearn.preprocessing.StandardScaler.partial_fit",
        "sklearn.preprocessing.OneHotEncoder.fit",
        "sklearn.tree.DecisionTreeClassifier.fit",
        "sklearn.svm.SVC.fit",
        "sklearn.neural_network.MLPClassifier.fit",
        "sklearn.neural_network.MLPClassifier.partial_fit",
        "sklearn.ensemble.RandomForestClassifier.fit",
        "sklearn.dummy.DummyClassifier.fit",
    ]
    stack = ExitStack()
    for name in names:
        stack.enter_context(
            patch(name, side_effect=AssertionError("Evaluation cannot fit any component"))
        )
    return stack


def state_digest(model):
    return sha256(pickle.dumps(model, protocol=5))


def history(*, archive=False):
    saved = json.loads((EVIDENCE / "safety.json").read_bytes())
    for name, digest in saved["files"].items():
        if name != "MANIFEST.in" and sha256(Path(name).read_bytes()) != digest:
            raise DataError(f"Historical bytes changed: {name}")
    if archive:
        if sha256(Path(saved["archive"]).read_bytes()) != saved["archive_sha256"]:
            raise DataError("Phase 4 safety archive changed")
        with tarfile.open(saved["archive"]) as t:
            for name, digest in saved["files"].items():
                if sha256(t.extractfile(name).read()) != digest:
                    raise DataError("Safety archive payload mismatch")
    return saved


def input_snapshot():
    """Integrity/class-support accounting only; no transformation or inference."""
    source = phase2_configuration(Path("configs/experiment.toml"))
    data = training(source["raw_dir"], source["split"]["directory"], source["split"])
    manifest = json.loads((ROOT / "inventory.json").read_bytes())
    if (
        manifest["experiment_id"] != EXPERIMENT
        or data.fingerprint != manifest["training_fingerprint"]
    ):
        raise DataError("Accepted training/source identity differs")
    for i, (fit, val) in enumerate(folds(data)):
        original = manifest["folds"][i]
        if (
            sha256(json_bytes(data.assignments.iloc[fit].row_id.tolist()))
            != original["fit_ids_sha256"]
            or sha256(json_bytes(data.assignments.iloc[val].row_id.tolist()))
            != original["validation_ids_sha256"]
        ):
            raise DataError("Frozen development fold changed")
    frame, assignments, split = load(
        source["raw_dir"], source["split"]["directory"], source["split"]
    )
    mask = assignments.partition.eq("holdout")
    X, y, rows = (
        frame.loc[mask, FEATURES].copy(),
        frame.loc[mask, "Revenue"].astype(int).copy(),
        assignments.loc[mask].copy(),
    )
    if (
        len(data.X) != 9864
        or len(X) != 2466
        or y.value_counts().to_dict() != {0: 2084, 1: 382}
        or not rows.cv_fold.eq(-1).all()
        or rows.row_id.duplicated().any()
        or not X.index.equals(y.index)
        or not y.index.equals(rows.index)
    ):
        raise DataError("Holdout schema/support/identity differs from the approved partition")
    info = {
        "source_path": str(Path("data/raw") / CSV_NAME),
        "source_sha256": split["source_sha256"],
        "assignment_sha256": split["assignment_sha256"],
        "split_id": split["split_id"],
        "split_manifest_sha256": sha256(Path("data/splits/v1/manifest.json").read_bytes()),
        "training_fingerprint": data.fingerprint,
        "training_rows": len(data.X),
        "development_folds": manifest["folds"],
        "holdout_rows": len(X),
        "class_support": {"0": 2084, "1": 382},
        "row_ids": rows.row_id.tolist(),
        "targets_sha256": sha256(json_bytes(y.tolist())),
        "raw_feature_columns": list(FEATURES),
    }
    return X, y, rows, info


def registry_specs():
    cfg = configuration()
    registry_path = Path(cfg["registry"])
    if sha256(registry_path.read_bytes()) != REGISTRY_SHA:
        raise DataError("Independent trusted model registry checksum mismatch")
    proof = json.loads(Path("artifacts/phase03b_r2_verification/final_proof.json").read_bytes())
    if (
        proof["sha256"][str(registry_path)] != REGISTRY_SHA
        or proof["completion"] != "PHASE03B_COMPLETE"
    ):
        raise DataError("Accepted final proof does not bind the registry")
    registry = json.loads(registry_path.read_bytes())
    selection = json.loads((ROOT / "selection.json").read_bytes())
    parent_manifest = json.loads((ROOT / "inventory.json").read_bytes())
    if selection["experiment_id"] != EXPERIMENT or len(registry) != 10:
        raise DataError("Ten accepted frozen selections are required")
    indexed = {(r["family"], r["feature_set"]): r for r in registry}
    if len(indexed) != 10:
        raise DataError("Duplicate model registry identities")
    leader = select(
        [r for r in selection["selected"] if r["feature_set"] == "full" and r["family"] != "dummy"]
    )
    if leader["candidate_id"] != PRIMARY:
        raise DataError("Predeclared CV-selected primary model changed")
    specs = []
    for family in cfg["model_order"]:
        for feature in cfg["feature_sets"]:
            entry = indexed[family, feature]
            winner = next(
                r
                for r in selection["selected"]
                if (r["family"], r["feature_set"]) == (family, feature)
            )
            directory = ROOT / "models" / winner["candidate_id"]
            if Path(entry["directory"]) != directory:
                raise DataError("Frozen model location/replacement mismatch")
            payload = (directory / "manifest.json").read_bytes()
            meta = json.loads(payload)["metadata"]
            if (
                sha256(payload) != entry["manifest_sha256"]
                or sha256((directory / "pipeline.joblib").read_bytes()) != entry["pipeline_sha256"]
                or meta["experiment_id"] != EXPERIMENT
                or meta["positive_class"] != 1
                or meta["training_rows"] != 9864
                or meta["source_sha256"] != parent_manifest["source_sha256"]
                or meta["assignment_sha256"] != parent_manifest["assignment_sha256"]
                or meta["split_id"] != parent_manifest["split_id"]
                or meta["training_fingerprint"] != parent_manifest["training_fingerprint"]
                or meta["decision_policy"] != "native_predict; no threshold tuning"
                or meta["candidate"]["candidate_id"] != winner["candidate_id"]
                or meta["selection_sha256"] != sha256((ROOT / "selection.json").read_bytes())
            ):
                raise DataError("Trusted model metadata or payload mismatch")
            specs.append(
                {
                    **entry,
                    "model_id": winner["candidate_id"],
                    "primary": winner["candidate_id"] == PRIMARY,
                    "predictors": meta["predictor_contract"],
                    "selected_hyperparameters": meta["selected_hyperparameters"],
                    "preprocessing_sha256": sha256(json_bytes(meta["preprocessing"])),
                    "optimization_status": meta["optimization"]["status"],
                    "cv": {k: winner[k] for k in winner if k.startswith(("mean_", "std_"))},
                    "score_kind": "decision_margin"
                    if family == "svc"
                    else "uncalibrated_probability",
                }
            )
    return specs


def loaded_model(spec):
    model = load_pipeline(
        Path(spec["directory"]),
        trusted_local=True,
        expected_manifest_sha256=spec["manifest_sha256"],
    )
    expected = [c for c in FEATURES if not (spec["feature_set"] != "full" and c == "PageValues")]
    if (
        spec["predictors"] != expected
        or model.classes_.tolist() != [0, 1]
        or sha256(json_bytes(fitted_state(model.named_steps["preprocess"])))
        != spec["preprocessing_sha256"]
        or json_bytes(model.named_steps["model"].get_params(deep=False))
        != json_bytes(spec["selected_hyperparameters"])
    ):
        raise DataError("Loaded fitted model, features or label conventions differ")
    return model


def code_hashes():
    names = [
        "evaluation.py",
        "evaluation_figures.py",
        "scoring.py",
        "artifacts.py",
        "preprocessing.py",
        "schema.py",
        "split.py",
        "data.py",
    ]
    return {
        **{name: sha256(Path(__file__).with_name(name).read_bytes()) for name in names},
        **{
            name: sha256(Path("scripts", name).read_bytes())
            for name in ["evaluate_phase04.py", "verify_phase04.py"]
        },
    }


def freeze():
    """Run only after actual baseline/fixture tests; no holdout predictions."""
    from shopsense.evaluation_figures import FIGURE_POLICY

    if (EVIDENCE / "freeze_receipt.json").exists() or (EVIDENCE / "holdout_attempt.json").exists():
        raise DataError("Evaluation already frozen or attempted; a new freeze is not authorized")
    cfg = configuration()
    history(archive=True)
    checks = json.loads((EVIDENCE / "pre_evaluation_checks.json").read_bytes())
    junit_path = EVIDENCE / "pre_evaluation.xml"
    suites = ElementTree.parse(junit_path).findall("testsuite")
    if (
        checks["baseline_tests"] != 464
        or checks["baseline_exit_code"] != 0
        or checks["lint_exit_code"] != 0
        or checks["format_exit_code"] != 0
        or checks["fixture_junit_sha256"] != sha256(junit_path.read_bytes())
        or not suites
        or sum(int(s.attrib["tests"]) for s in suites) == 0
        or any(int(s.attrib[k]) for s in suites for k in ["failures", "errors", "skipped"])
    ):
        raise DataError("Pre-evaluation test/freeze gates did not pass")
    _, _, _, inputs = input_snapshot()
    specs = registry_specs()
    with no_fitting():
        for spec in specs:
            loaded_model(spec)
    body = {
        "schema_version": 1,
        "phase": "4",
        "experiment_id": EXPERIMENT,
        "configuration": cfg,
        "policy": POLICY,
        "inputs": inputs,
        "models": specs,
        "metric_columns": METRIC_COLUMNS,
        "output_schemas": OUTPUT_SCHEMAS,
        "figure_policy": FIGURE_POLICY,
        "environment": environment(),
        "code_sha256": code_hashes(),
        "selection_sha256": sha256((ROOT / "selection.json").read_bytes()),
        "experiment_manifest_sha256": sha256((ROOT / "inventory.json").read_bytes()),
        "execution_handoff_sha256": sha256((ROOT / "finalization_handoff.json").read_bytes()),
        "checks_sha256": sha256((EVIDENCE / "pre_evaluation_checks.json").read_bytes()),
        "fixture_junit_sha256": sha256(junit_path.read_bytes()),
        "safety_sha256": sha256((EVIDENCE / "safety.json").read_bytes()),
    }
    contract = {**body, "evaluation_id": sha256(json_bytes(body))}
    directory = Path(cfg["output"]) / contract["evaluation_id"]
    write_record(directory / "contract.json", contract)
    write_record(
        EVIDENCE / "freeze_receipt.json",
        {
            "evaluation_id": contract["evaluation_id"],
            "directory": str(directory),
            "contract_sha256": sha256((directory / "contract.json").read_bytes()),
            "created_utc": datetime.now(UTC).isoformat(),
            "holdout_inference_before_freeze": 0,
        },
    )
    return contract, directory


def frozen():
    receipt = read_record(EVIDENCE / "freeze_receipt.json")
    directory = Path(receipt["directory"])
    if sha256((directory / "contract.json").read_bytes()) != receipt["contract_sha256"]:
        raise DataError("Frozen evaluation contract changed")
    contract = read_record(directory / "contract.json")
    body = {k: v for k, v in contract.items() if k != "evaluation_id"}
    if (
        sha256(json_bytes(body)) != contract["evaluation_id"]
        or receipt["evaluation_id"] != contract["evaluation_id"]
        or contract["configuration"] != configuration()
        or contract["policy"] != POLICY
        or contract["environment"] != environment()
        or contract["code_sha256"] != code_hashes()
        or contract["models"] != registry_specs()
    ):
        raise DataError("Evaluation identity, environment, models or frozen policy differs")
    for p, digest in [
        (contract["inputs"]["source_path"], contract["inputs"]["source_sha256"]),
        ("data/splits/v1/row_assignments.csv", contract["inputs"]["assignment_sha256"]),
        ("data/splits/v1/manifest.json", contract["inputs"]["split_manifest_sha256"]),
        (str(ROOT / "selection.json"), contract["selection_sha256"]),
        (str(ROOT / "inventory.json"), contract["experiment_manifest_sha256"]),
        (str(ROOT / "finalization_handoff.json"), contract["execution_handoff_sha256"]),
        (str(EVIDENCE / "pre_evaluation_checks.json"), contract["checks_sha256"]),
        (str(EVIDENCE / "pre_evaluation.xml"), contract["fixture_junit_sha256"]),
        (str(EVIDENCE / "safety.json"), contract["safety_sha256"]),
    ]:
        if sha256(Path(p).read_bytes()) != digest:
            raise DataError("Source or immutable split changed")
    return contract, directory


def validate_predictions(record, contract, spec):
    rows = record.get("rows", [])
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise DataError("Malformed holdout record collection")
    if (
        record.get("evaluation_id") != contract["evaluation_id"]
        or record.get("model_id") != spec["model_id"]
        or record.get("model_manifest_sha256") != spec["manifest_sha256"]
        or record.get("score_kind") != spec["score_kind"]
        or len(rows) != contract["inputs"]["holdout_rows"]
        or [r.get("row_id") for r in rows] != contract["inputs"]["row_ids"]
    ):
        raise DataError("Missing, duplicate, reordered or incompatible holdout prediction records")
    if len({r["row_id"] for r in rows}) != len(rows):
        raise DataError("Duplicate holdout records")
    if any(
        set(r) != {"row_id", "y_true", "y_pred", "score"}
        or type(r["y_true"]) is not int
        or r["y_true"] not in (0, 1)
        or type(r["y_pred"]) is not int
        or r["y_pred"] not in (0, 1)
        or type(r["score"]) not in (float, int)
        or not np.isfinite(r["score"])
        for r in rows
    ):
        raise DataError("Malformed/non-finite holdout values")
    if sha256(json_bytes([r["y_true"] for r in rows])) != contract["inputs"]["targets_sha256"]:
        raise DataError("Holdout truth identity differs")
    if spec["score_kind"] != "decision_margin" and any(not 0 <= r["score"] <= 1 for r in rows):
        raise DataError("Probability score outside [0,1]")
    return (
        np.asarray([r["y_true"] for r in rows]),
        np.asarray([r["y_pred"] for r in rows]),
        np.asarray([r["score"] for r in rows]),
    )


def predict_record(model, X, y, row_ids, contract, spec):
    before = state_digest(model)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as notices, threadpool_limits(limits=1), no_fitting():
        warnings.simplefilter("always")
        predictions = np.asarray(model.predict(X))
        scores, kind = positive_scores(model, X)
    if predictions.shape != (len(X),) or not set(predictions.tolist()) <= {0, 1}:
        raise DataError("Malformed native prediction outputs")
    messages = [{"category": w.category.__name__, "message": str(w.message)} for w in notices]
    if any(
        w["category"] != "UserWarning"
        or not w["message"].startswith(
            (
                "Unseen categorical values (one-hot unknown handling):",
                "Missing feature cells passed to configured imputers:",
            )
        )
        for w in messages
    ):
        raise DataError(f"Unexpected holdout inference warning: {messages}")
    after = state_digest(model)
    if before != after:
        raise DataError("Evaluation changed fitted pipeline state")
    record = {
        "schema_version": 1,
        "evaluation_id": contract["evaluation_id"],
        "model_id": spec["model_id"],
        "model_manifest_sha256": spec["manifest_sha256"],
        "score_kind": kind,
        "rows": [
            {"row_id": str(i), "y_true": int(t), "y_pred": int(p), "score": float(s)}
            for i, t, p, s in zip(row_ids, y, predictions, scores, strict=True)
        ],
        "warnings": messages,
        "pipeline_state_sha256_before": before,
        "pipeline_state_sha256_after": after,
        "inference_seconds": time.perf_counter() - start,
        "native_predict_calls": 1,
        "ranking_score_calls": 1,
        "fit_calls": 0,
    }
    validate_predictions(record, contract, spec)
    return record


def evaluate():
    contract, directory = frozen()
    if (EVIDENCE / "holdout_attempt.json").exists():
        raise DataError(
            "Holdout inference already attempted; only frozen-result "
            "rendering/verification is allowed"
        )
    history()
    X, y, rows, inputs = input_snapshot()
    if inputs != contract["inputs"]:
        raise DataError("Holdout input identity differs before opening evaluation gate")
    with no_fitting():
        models = [loaded_model(spec) for spec in contract["models"]]
    write_record(
        EVIDENCE / "holdout_attempt.json",
        {
            "evaluation_id": contract["evaluation_id"],
            "contract_sha256": sha256((directory / "contract.json").read_bytes()),
            "started_utc": datetime.now(UTC).isoformat(),
            "model_count": 10,
            "retries_authorized": False,
        },
    )
    current = None
    try:
        output = []
        for spec, model in zip(contract["models"], models, strict=True):
            current = spec["model_id"]
            write_record(
                directory / "events" / f"{current}.json",
                {
                    "model_id": current,
                    "evaluation_id": contract["evaluation_id"],
                    "inference_started": True,
                },
            )
            record = predict_record(
                model,
                X.loc[:, spec["predictors"]],
                y.tolist(),
                rows.row_id.tolist(),
                contract,
                spec,
            )
            path = directory / "predictions" / f"{current}.json"
            write_record(path, record)
            output.append(
                {
                    "model_id": current,
                    "file": str(path.relative_to(directory)),
                    "sha256": sha256(path.read_bytes()),
                }
            )
        write_record(
            directory / "inference_complete.json",
            {
                "evaluation_id": contract["evaluation_id"],
                "model_count": 10,
                "predictions": output,
                "fit_calls": 0,
                "native_predict_calls": 10,
                "ranking_score_calls": 10,
            },
        )
    except Exception as exc:
        write_record(
            directory / "failure.json",
            {
                "evaluation_id": contract["evaluation_id"],
                "model_id": current,
                "error_type": type(exc).__name__,
                "message": str(exc),
                "retries_authorized": False,
            },
        )
        raise
    return contract, directory


def prediction_records(contract, directory):
    receipt = read_record(directory / "inference_complete.json")
    if receipt["evaluation_id"] != contract["evaluation_id"] or receipt["model_count"] != 10:
        raise DataError("Incomplete or incompatible holdout inference")
    if (directory / "failure.json").exists() or len(
        list((directory / "predictions").glob("*.json"))
    ) != 10:
        raise DataError("Failed or unexpected prediction inventory")
    by_id = {r["model_id"]: r for r in receipt["predictions"]}
    if len(receipt["predictions"]) != 10 or set(by_id) != {
        r["model_id"] for r in contract["models"]
    }:
        raise DataError("Missing or duplicate model references in inference receipt")
    records = []
    for spec in contract["models"]:
        ref = by_id[spec["model_id"]]
        path = directory / ref["file"]
        if (
            path != directory / "predictions" / f"{spec['model_id']}.json"
            or sha256(path.read_bytes()) != ref["sha256"]
        ):
            raise DataError("Frozen prediction artifact integrity mismatch")
        record = read_record(path)
        validate_predictions(record, contract, spec)
        if (
            record["pipeline_state_sha256_before"] != record["pipeline_state_sha256_after"]
            or record["fit_calls"] != 0
            or record["native_predict_calls"] != 1
            or record["ranking_score_calls"] != 1
        ):
            raise DataError("Inference state/call contract violated")
        records.append(record)
    return records


def derive(contract, records):
    if len(records) != len(contract["models"]) or len({r["model_id"] for r in records}) != len(
        records
    ):
        raise DataError("Missing or duplicate model prediction records")
    by_id = {r["model_id"]: r for r in records}
    metric_rows, roc_rows, pr_rows, cv_rows, confusion = [], [], [], [], []
    for spec in contract["models"]:
        record = by_id[spec["model_id"]]
        y, predictions, scores = validate_predictions(record, contract, spec)
        values = metrics(y, predictions, scores)
        if sum(values[k] for k in ["tn", "fp", "fn", "tp"]) != len(y):
            raise DataError("Confusion counts do not reconcile")
        row = {
            "model_id": spec["model_id"],
            "family": spec["family"],
            "feature_set": spec["feature_set"],
            "primary": spec["primary"],
            "rows": len(y),
            "support_0": int((y == 0).sum()),
            "support_1": int((y == 1).sum()),
            **values,
            "score_kind": record["score_kind"],
            "optimization_status": spec["optimization_status"],
            "warning_count": len(record.get("warnings", [])),
        }
        metric_rows.append(row)
        fpr, tpr, thresholds = roc_curve(y, scores, pos_label=1, drop_intermediate=False)
        for i, (f, t, threshold) in enumerate(zip(fpr, tpr, thresholds, strict=True)):
            roc_rows.append(
                {
                    "model_id": spec["model_id"],
                    "point": i,
                    "fpr": float(f),
                    "tpr": float(t),
                    "threshold": None if np.isposinf(threshold) else float(threshold),
                    "positive_infinite_threshold": bool(np.isposinf(threshold)),
                }
            )
        precision, recall, thresholds = precision_recall_curve(
            y, scores, pos_label=1, drop_intermediate=False
        )
        for i, (p, r) in enumerate(zip(precision, recall, strict=True)):
            pr_rows.append(
                {
                    "model_id": spec["model_id"],
                    "point": i,
                    "precision": float(p),
                    "recall": float(r),
                    "threshold": float(thresholds[i]) if i < len(thresholds) else None,
                    "terminal_point": i == len(thresholds),
                }
            )
        confusion.append(
            {
                "model_id": spec["model_id"],
                "labels": [0, 1],
                "matrix": [[values["tn"], values["fp"]], [values["fn"], values["tp"]]],
            }
        )
        cv_rows.append(
            {
                "model_id": spec["model_id"],
                "family": spec["family"],
                "feature_set": spec["feature_set"],
                **{f"cv_mean_{k}": spec["cv"][f"mean_{k}"] for k in CONFIG["metrics"]},
                **{f"cv_sd_{k}": spec["cv"][f"std_{k}"] for k in CONFIG["metrics"]},
                **{f"holdout_{k}": values[k] for k in CONFIG["metrics"]},
                **{
                    f"holdout_minus_cv_{k}": values[k] - spec["cv"][f"mean_{k}"]
                    for k in CONFIG["metrics"]
                },
            }
        )
    contrasts = []
    for family in CONFIG["model_order"]:
        full = next(r for r in metric_rows if r["family"] == family and r["feature_set"] == "full")
        ablated = next(
            r for r in metric_rows if r["family"] == family and r["feature_set"] != "full"
        )
        contrasts.append(
            {
                "family": family,
                "contrast": "separately_cv_selected_pipelines",
                "full_model_id": full["model_id"],
                "ablated_model_id": ablated["model_id"],
                **{f"without_minus_full_{k}": ablated[k] - full[k] for k in CONFIG["metrics"]},
            }
        )
    return {
        "metrics": metric_rows,
        "roc_points": roc_rows,
        "pr_points": pr_rows,
        "confusion_matrices": confusion,
        "cv_holdout_comparison": cv_rows,
        "feature_set_comparison": contrasts,
    }


def csv_bytes(rows, columns=None):
    columns = list(rows[0]) if columns is None else columns
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: json_bytes(v).decode().strip() if isinstance(v, (dict, list, tuple)) else v
                for k, v in row.items()
            }
        )
    return buffer.getvalue().encode()


def render(contract, directory, destination=None):
    """No model loading, inference, training, or new experimental choices."""
    from shopsense.evaluation_figures import render_figures

    destination = directory if destination is None else Path(destination)
    records = prediction_records(contract, directory)
    results = derive(contract, records)
    for name, rows in results.items():
        atomic_write(destination / f"{name}.json", json_bytes(rows))
        atomic_write(
            destination / f"{name}.csv",
            csv_bytes(rows, METRIC_COLUMNS if name == "metrics" else None),
        )
    source_data = {
        "evaluation_id": contract["evaluation_id"],
        "figure_policy": contract["figure_policy"],
        "input_hashes": {name: sha256(json_bytes(rows)) for name, rows in results.items()},
        "model_order": [r["model_id"] for r in contract["models"]],
    }
    atomic_write(destination / "figure_source_data.json", json_bytes(source_data))
    render_figures(contract, results, destination / "figures")
    files = {
        str(p.relative_to(destination)): sha256(p.read_bytes())
        for p in destination.rglob("*")
        if p.is_file()
        and (
            p.suffix in (".png", ".pdf")
            or p.name
            in [
                *(f"{name}.{suffix}" for name in results for suffix in ("json", "csv")),
                "figure_source_data.json",
            ]
        )
    }
    atomic_write(
        destination / "derived_manifest.json",
        json_bytes(
            {
                "evaluation_id": contract["evaluation_id"],
                "files": files,
                "source_prediction_sha256": {r["model_id"]: sha256(json_bytes(r)) for r in records},
            }
        ),
    )
    return results
