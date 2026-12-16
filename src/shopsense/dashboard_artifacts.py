"""Read-only, independently anchored adapters for accepted scientific artifacts.

Every read checks the bytes, including after a Streamlit rerun. No mutable
Streamlit cache or caller-supplied artifact/model path participates in trust.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shopsense.artifacts import safe_path
from shopsense.data import sha256
from shopsense.schema import DataError

CATALOG_SHA256 = "ba2a9ab46467fbabca296045458dbf7e9cb20b1bfdf6a0c47ce19a82bb1f34fe"
EXPERIMENT = "8c8a5865b33be1aede5b955107ba1dd5564c50fb48b1d843a1dcca98a576864d"
EVALUATION = "d3074944ca39d2cee7461d4c0ee2be0ce956860959e452e997fe64bf9782bcbb"
PRIMARY = "21f1df6b5693cfe0557c2aa28effc7a354f0428e2fb470f80df087e08cd8e1d4"
EVAL_DIR = f"artifacts/evaluation/v1/{EVALUATION}"
EDA_DIR = "artifacts/eda/v1"
REGISTRY = "artifacts/phase03b_r2_verification/model_registry.json"
FAMILIES = {
    "tree": "Decision Tree",
    "svc": "SVC",
    "mlp": "MLP",
    "forest": "Random Forest",
    "dummy": "Dummy",
}
FEATURE_SETS = {
    "full": "Full · 17 predictors",
    "without_PageValues": "Without PageValues · 16 predictors",
}
METRICS = {
    "average_precision": "Average Precision",
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
}


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    family: str
    feature_set: str
    directory: str
    manifest_sha256: str
    pipeline_sha256: str
    score_kind: str
    optimization_status: str
    primary: bool
    parameters: dict[str, Any]


@dataclass(frozen=True)
class Results:
    contract: dict[str, Any]
    metrics: tuple[dict[str, Any], ...]
    cv: tuple[dict[str, Any], ...]
    models: tuple[ModelSpec, ...]

    @property
    def primary(self) -> dict[str, Any]:
        return next(r for r in self.metrics if r["model_id"] == PRIMARY)

    def model(self, family: str, feature_set: str) -> ModelSpec:
        matches = [m for m in self.models if (m.family, m.feature_set) == (family, feature_set)]
        if len(matches) != 1:
            raise DataError("Choose one of the ten accepted family / feature configurations")
        return matches[0]


class Artifacts:
    def __init__(self, root: Path | None = None):
        self.root = safe_path(root or Path.cwd())
        try:
            raw = safe_path(self.root / "configs/dashboard-artifacts-v1.json").read_bytes()
            if sha256(raw) != CATALOG_SHA256:
                raise DataError("Dashboard trust catalog checksum mismatch")
            catalog = json.loads(raw)
            if catalog["schema_version"] != 1 or len(catalog["files"]) != 128:
                raise DataError("Incompatible dashboard trust catalog")
            self.files: dict[str, str] = catalog["files"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise DataError(f"Verified local study unavailable: {exc}") from exc

    def payload(self, name: str) -> bytes:
        """Verify and return the same bytes; arbitrary or traversing paths fail closed."""
        if name not in self.files:
            raise DataError("Artifact is outside the accepted dashboard inventory")
        try:
            value = safe_path(self.root / name).read_bytes()
        except OSError as exc:
            raise DataError(f"Required local artifact is missing: {name}") from exc
        if sha256(value) != self.files[name]:
            raise DataError(f"Scientific artifact checksum mismatch: {name}")
        return value

    def document(self, name: str) -> Any:
        value = self.payload(name)
        try:
            return json.loads(value)
        except (ValueError, TypeError) as exc:
            raise DataError(f"Invalid scientific JSON: {name}") from exc

    def table(self, name: str) -> pd.DataFrame:
        # These are frozen aggregate tables, never raw holdout examples.
        return pd.read_csv(io.BytesIO(self.payload(name)))

    def verify_all(self) -> None:
        for name in self.files:
            self.payload(name)

    def results(self) -> Results:
        self.verify_all()
        contract = self.document(f"{EVAL_DIR}/contract.json")["record"]
        registry = self.document(REGISTRY)
        metrics = self.document(f"{EVAL_DIR}/metrics.json")
        cv = self.document(f"{EVAL_DIR}/cv_holdout_comparison.json")
        if contract["evaluation_id"] != EVALUATION or contract["experiment_id"] != EXPERIMENT:
            raise DataError("Unaccepted scientific experiment/evaluation identity")
        models = []
        for s, r in zip(contract["models"], registry, strict=True):
            if any(
                s[k] != r[k]
                for k in [
                    "directory",
                    "family",
                    "feature_set",
                    "manifest_sha256",
                    "pipeline_sha256",
                ]
            ):
                raise DataError("Registry and evaluation model identities differ")
            models.append(
                ModelSpec(
                    **{
                        k: s[k]
                        for k in [
                            "model_id",
                            "family",
                            "feature_set",
                            "directory",
                            "manifest_sha256",
                            "pipeline_sha256",
                            "score_kind",
                            "optimization_status",
                            "primary",
                        ]
                    },
                    parameters=s["selected_hyperparameters"],
                )
            )
        if len(models) != 10 or len(metrics) != 10 or len(cv) != 10:
            raise DataError("Incomplete frozen model comparison")
        for s, m, v in zip(models, metrics, cv, strict=True):
            if s.model_id != m["model_id"] or s.model_id != v["model_id"]:
                raise DataError("Misaligned frozen result rows")
            if m["rows"] != 2466 or (m["support_0"], m["support_1"]) != (2084, 382):
                raise DataError("Frozen result support differs")
            if m["tn"] + m["fp"] != 2084 or m["fn"] + m["tp"] != 382:
                raise DataError("Confusion counts do not reconcile")
            values = np.asarray([m[k] for k in METRICS], dtype=float)
            if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
                raise DataError("Invalid frozen metric values")
        if [s.model_id for s in models if s.primary] != [PRIMARY]:
            raise DataError("Development-selected primary model changed")
        return Results(contract, tuple(metrics), tuple(cv), tuple(models))


def comparison(
    results: Results,
    feature_set: str = "all",
    metric: str = "average_precision",
    descending: bool = False,
) -> pd.DataFrame:
    """Presentation sorting/filtering only; never changes the scientific primary."""
    if feature_set not in ("all", *FEATURE_SETS) or metric not in METRICS:
        raise DataError("Unknown presentation filter or metric")
    rows = []
    for m, cv in zip(results.metrics, results.cv, strict=True):
        if feature_set != "all" and m["feature_set"] != feature_set:
            continue
        rows.append(
            {
                "Model": FAMILIES[m["family"]],
                "Features": FEATURE_SETS[m["feature_set"]],
                "Designation": "CV primary" if m["primary"] else "Comparator",
                **{METRICS[k]: m[k] for k in METRICS},
                "CV mean": cv[f"cv_mean_{metric}"],
                "CV fold SD": cv[f"cv_sd_{metric}"],
                "Holdout": m[metric],
                "Optimization": m["optimization_status"],
            }
        )
    frame = pd.DataFrame(rows)
    return (
        frame.sort_values("Holdout", ascending=False, kind="stable", ignore_index=True)
        if descending
        else frame
    )
