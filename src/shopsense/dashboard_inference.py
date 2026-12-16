"""Audited inference for manually entered or authored synthetic sessions only."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from shopsense.artifacts import load_pipeline
from shopsense.dashboard_artifacts import Artifacts
from shopsense.dashboard_schema import session_frame
from shopsense.data import json_bytes, sha256
from shopsense.evaluation import no_fitting, state_digest
from shopsense.preprocessing import fitted_state
from shopsense.schema import DataError
from shopsense.scoring import positive_scores
from shopsense.training import offline_context


@dataclass(frozen=True)
class Prediction:
    model_id: str
    family: str
    feature_set: str
    predicted_class: int
    score: float
    score_kind: str
    optimization_status: str
    warnings: tuple[str, ...]
    fitted_state_unchanged: bool
    fit_calls: int = 0


def predict(
    values: dict, family: str, feature_set: str, artifacts: Artifacts | None = None
) -> Prediction:
    frame = session_frame(values, feature_set)
    store = artifacts or Artifacts()
    results = store.results()  # Fresh hash checks precede every deserialization.
    spec = results.model(family, feature_set)
    contract_spec = next(s for s in results.contract["models"] if s["model_id"] == spec.model_id)
    with offline_context(), no_fitting(), threadpool_limits(limits=1):
        model = load_pipeline(
            store.root / spec.directory,
            trusted_local=True,
            expected_manifest_sha256=spec.manifest_sha256,
        )
        if model.classes_.tolist() != [0, 1]:
            raise DataError("Frozen model class orientation differs")
        if (
            sha256(json_bytes(fitted_state(model.named_steps["preprocess"])))
            != contract_spec["preprocessing_sha256"]
        ):
            raise DataError("Frozen preprocessing state differs")
        if json_bytes(model.named_steps["model"].get_params(deep=False)) != json_bytes(
            spec.parameters
        ):
            raise DataError("Frozen estimator parameters differ")
        before = state_digest(model)
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always")
            labels = np.asarray(model.predict(frame))
            scores, kind = positive_scores(model, frame)
        if labels.shape != (1,) or labels[0] not in (0, 1) or kind != spec.score_kind:
            raise DataError("Invalid native prediction or score contract")
        if before != state_digest(model):
            raise DataError("Prediction altered fitted pipeline state")
        messages = tuple(f"{w.category.__name__}: {w.message}" for w in notices)
        if any(
            w.category is not UserWarning
            or not str(w.message).startswith(
                "Unseen categorical values (one-hot unknown handling):"
            )
            for w in notices
        ):
            raise DataError(f"Unexpected prediction warning: {messages}")
    return Prediction(
        spec.model_id,
        family,
        feature_set,
        int(labels[0]),
        float(scores[0]),
        kind,
        spec.optimization_status,
        messages,
        True,
    )
