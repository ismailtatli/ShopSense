"""Approved finite candidate inventory and fresh complete model pipelines."""

from __future__ import annotations

import inspect
import tomllib
from copy import deepcopy
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from shopsense.data import json_bytes, sha256
from shopsense.preprocessing import build_preprocessor
from shopsense.schema import DataError

FAMILIES = ("tree", "svc", "mlp", "forest")
FEATURE_SETS = ("full", "without_PageValues")
SPACES = {
    "tree": {
        "max_depth": [3, 6, 10, None],
        "min_samples_leaf": [1, 5, 20, 50],
        "ccp_alpha": [0.0, 0.001],
    },
    "svc": {"C": [0.1, 1.0, 10.0, 100.0], "gamma": ["scale", 0.001, 0.01, 0.1]},
    "mlp": {
        "hidden_layer_sizes": [(32,), (64,), (32, 16)],
        "alpha": [0.0001, 0.001, 0.01],
        "learning_rate_init": [0.0003, 0.001],
    },
    "forest": {
        "max_depth": [8, 16, None],
        "min_samples_leaf": [1, 3, 10],
        "max_features": ["sqrt", 0.5],
    },
}
ANCHORS = {
    "tree": {"max_depth": 6, "min_samples_leaf": 5, "ccp_alpha": 0.0},
    "svc": {"C": 1.0, "gamma": "scale"},
    "mlp": {"hidden_layer_sizes": (32,), "alpha": 0.001, "learning_rate_init": 0.001},
    "forest": {"max_depth": None, "min_samples_leaf": 3, "max_features": "sqrt"},
}
LIMITS = {"dummy": 120, "tree": 120, "svc": 300, "mlp": 300, "forest": 180}


def configuration(path: Path) -> dict:
    try:
        config = tomllib.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise DataError(f"Cannot read modeling config: {exc}") from exc
    expected = {
        "schema_version": 1,
        "phase": "3A",
        "seed": 42,
        "base_configurations": 4,
        "weighting": ["unweighted", "balanced"],
        "feature_sets": list(FEATURE_SETS),
        "cv_folds": 5,
        "selection_metric": "average_precision",
        "tie_tolerance": 1e-12,
        "global_seconds": 10800,
        "preflight_fold": 0,
        "execution": "preflight_only",
        "threads": 1,
    }
    if config.get("schema_version") == 2:
        from shopsense.optimization import policy

        expected.update(schema_version=2, phase="3A-R2")
        policy(config.get("optimization"))
    elif "optimization" in config:
        raise DataError("Legacy schema cannot declare a new optimization policy")
    if any(json_bytes(config.get(k)) != json_bytes(v) for k, v in expected.items()):
        raise DataError("Modeling protocol differs from approved Phase 3A configuration")
    if config.get("limits") != LIMITS:
        raise DataError("Unapproved worker limits")
    recorded = {
        k: {p: ["none" if v is None else v for v in values] for p, values in space.items()}
        for k, space in SPACES.items()
    }
    # TOML arrays represent MLP layer tuples as nested arrays.
    if json_bytes(config.get("spaces")) != json_bytes(recorded):
        raise DataError("Unapproved search space")
    root = path.resolve().parent.parent
    for key, parent in (("experiment_config", "configs"), ("output", "artifacts/modeling")):
        value = config.get(key)
        if not isinstance(value, str) or not value:
            raise DataError(f"Missing modeling {key}")
        from shopsense.artifacts import safe_path

        resolved = safe_path(root / value)
        if resolved.is_symlink() or not resolved.resolve().is_relative_to(root / parent):
            raise DataError(f"Unsafe modeling {key}")
        config[key] = resolved.resolve()
    return config


def inventory() -> list[dict]:
    """One fixed anchor plus three seeded grid samples, frozen before fitting."""
    rows = []
    for family in (*FAMILIES, "dummy"):
        bases = [{}]
        if family != "dummy":
            choices = [p for p in ParameterGrid(SPACES[family]) if p != ANCHORS[family]]
            indices = np.random.RandomState(42).choice(len(choices), 3, replace=False)
            bases = [ANCHORS[family], *(choices[int(i)] for i in indices)]
        for base, params in enumerate(bases):
            for weighting in ("unweighted",) if family == "dummy" else ("unweighted", "balanced"):
                for feature_set in FEATURE_SETS:
                    spec = {
                        "family": family,
                        "base": base,
                        "params": deepcopy(params),
                        "weighting": weighting,
                        "feature_set": feature_set,
                    }
                    rows.append({**spec, "candidate_id": sha256(json_bytes(spec))})
    return rows


def validate_candidate(candidate: dict) -> dict:
    for expected in inventory():
        if json_bytes(candidate) == json_bytes(expected):
            return expected
    raise DataError("Candidate is not in the frozen approved inventory")


def budget() -> dict:
    return {
        "candidates": len(inventory()),
        "principal_cv_fits": 320,
        "dummy_cv_fits": 10,
        "final_refits": 10,
        "total_fits": 340,
        "preflight_fits": 18,
    }


def pipeline(candidate: dict, *, optimization: dict | None = None) -> Pipeline:
    spec = validate_candidate(candidate)
    if optimization is not None:
        from shopsense.optimization import policy

        policy(optimization)
    family, balanced = spec["family"], spec["weighting"] == "balanced"
    weight = "balanced" if balanced else None
    models = {
        "dummy": lambda: DummyClassifier(strategy="most_frequent", random_state=42),
        "tree": lambda: DecisionTreeClassifier(class_weight=weight, random_state=42),
        # In sklearn 1.9 the unset probability='deprecated' default disables calibration.
        "svc": lambda: SVC(
            kernel="rbf",
            max_iter=100000,
            cache_size=256,
            tol=0.001,
            class_weight=weight,
            random_state=42,
        ),
        "mlp": lambda: MLPClassifier(
            solver="adam",
            activation="relu",
            max_iter=500 if optimization is None else optimization["max_iter"],
            early_stopping=False,
            warm_start=False,
            tol=1e-4,
            n_iter_no_change=20,
            random_state=42,
        ),
        "forest": lambda: RandomForestClassifier(
            n_estimators=200,
            bootstrap=True,
            oob_score=False,
            n_jobs=1,
            class_weight=weight,
            random_state=42,
        ),
    }
    model = models[family]().set_params(**spec["params"])
    processor = build_preprocessor(
        "scaled" if family in ("svc", "mlp") else "tree",
        without_pagevalues=spec["feature_set"] != "full",
    )
    return Pipeline([("preprocess", processor), ("model", model)])


def api_contract() -> dict:
    if "sample_weight" not in inspect.signature(MLPClassifier.fit).parameters:
        raise DataError("Installed MLP API lacks sample_weight")
    svc = pipeline(next(c for c in inventory() if c["family"] == "svc")).named_steps["model"]
    if svc.probability != "deprecated":
        raise DataError("Review installed SVC probability API before execution")
    return {
        "mlp_fit": str(inspect.signature(MLPClassifier.fit)),
        "svc_signature": str(inspect.signature(SVC)),
        "svc_calibration": "disabled by unset sklearn 1.9 default",
    }
