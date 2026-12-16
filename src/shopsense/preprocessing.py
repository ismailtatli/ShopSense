"""Unfitted, estimator-free preprocessing factories and training-fold checks."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from shopsense.data import json_bytes, sha256
from shopsense.schema import CATEGORICAL, FEATURES, NUMERIC, DataError, prepare_features
from shopsense.split import TrainingData


class FeatureAdapter(TransformerMixin, BaseEstimator):
    def __init__(self, without_pagevalues: bool = False):
        self.without_pagevalues = without_pagevalues

    def fit(self, X: pd.DataFrame, y=None):
        clean, _ = prepare_features(X, without_pagevalues=self.without_pagevalues)
        numeric = [c for c in NUMERIC if c in clean]
        if clean[numeric].isna().all().any():
            raise DataError(
                "An entirely missing numerical training feature has no defensible median"
            )
        self.feature_names_in_ = np.asarray(clean.columns, dtype=object)
        self.n_features_in_ = len(clean.columns)
        self.categories_ = {c: set(clean[c].dropna().unique()) for c in CATEGORICAL}
        return self

    def transform(self, X: pd.DataFrame):
        check_is_fitted(self, "feature_names_in_")
        clean, diagnostics = prepare_features(X, without_pagevalues=self.without_pagevalues)
        novel = {
            c: int((clean[c].notna() & ~clean[c].isin(self.categories_[c])).sum())
            for c in CATEGORICAL
        }
        if any(novel.values()):
            warnings.warn(
                f"Unseen categorical values (one-hot unknown handling): {novel}",
                UserWarning,
                stacklevel=2,
            )
        if any(diagnostics["missing"].values()):
            warnings.warn(
                f"Missing feature cells passed to configured imputers: {diagnostics['missing']}",
                UserWarning,
                stacklevel=2,
            )
        return clean

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return self.feature_names_in_.copy()


def build_preprocessor(kind: str = "scaled", *, without_pagevalues: bool = False) -> Pipeline:
    if kind not in ("scaled", "tree"):
        raise DataError(f"Unknown preprocessing configuration: {kind}")
    numerical = [c for c in NUMERIC if not (without_pagevalues and c == "PageValues")]
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if kind == "scaled":
        steps.append(("scale", StandardScaler()))
    numeric = Pipeline(steps)
    categorical = Pipeline(
        [
            (
                "impute",
                SimpleImputer(
                    strategy="constant", fill_value="__missing__", keep_empty_features=True
                ),
            ),
            (
                "encode",
                OneHotEncoder(
                    handle_unknown="ignore", drop=None, sparse_output=False, dtype=np.float64
                ),
            ),
        ]
    )
    columns = ColumnTransformer(
        [
            ("numeric", numeric, numerical),
            ("categorical", categorical, list(CATEGORICAL)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline(
        [("schema", FeatureAdapter(without_pagevalues=without_pagevalues)), ("columns", columns)]
    )


def fitted_state(pipeline: Pipeline) -> dict:
    """Small serializable learned-state fingerprint; no fitted objects are persisted."""
    columns = pipeline.named_steps["columns"]
    numeric = columns.named_transformers_["numeric"]
    categorical = columns.named_transformers_["categorical"]
    state = {
        "medians": numeric.named_steps["impute"].statistics_.tolist(),
        "categories": [v.tolist() for v in categorical.named_steps["encode"].categories_],
        "feature_names": pipeline.get_feature_names_out().tolist(),
    }
    if "scale" in numeric.named_steps:
        scaler = numeric.named_steps["scale"]
        state.update(
            means=scaler.mean_.tolist(),
            variances=scaler.var_.tolist(),
            fitted_rows=int(scaler.n_samples_seen_),
        )
    return state


def check_training_folds(data: TrainingData) -> dict:
    data.verify()
    results = []
    for fold, (fit, validation) in enumerate(data.folds()):
        for ablated in (False, True):
            selected = [c for c in FEATURES if not (ablated and c == "PageValues")]
            Xfit = data.X.iloc[fit].loc[:, selected]
            Xval = data.X.iloc[validation].loc[:, selected]
            for kind in ("scaled", "tree"):
                processor = clone(build_preprocessor(kind, without_pagevalues=ablated))
                transformed_fit = processor.fit_transform(Xfit)
                before = fitted_state(processor)
                with warnings.catch_warnings(record=True) as notices:
                    warnings.simplefilter("always", UserWarning)
                    transformed_val = processor.transform(Xval)
                    repeated = processor.transform(Xval)
                after = fitted_state(processor)
                clean, _ = prepare_features(Xfit, without_pagevalues=ablated)
                numeric = [c for c in NUMERIC if c in selected]
                if not np.allclose(before["medians"], clean[numeric].median().to_numpy()):
                    raise DataError("Fold median differs from fitting rows")
                expected_categories = [
                    sorted(clean[c].fillna("__missing__").unique().tolist()) for c in CATEGORICAL
                ]
                if before["categories"] != expected_categories:
                    raise DataError("Encoder categories differ from fitting rows")
                if kind == "scaled":
                    if before["fitted_rows"] != len(fit) or not np.allclose(
                        before["means"], clean[numeric].mean().to_numpy()
                    ):
                        raise DataError("Scaler statistics differ from fold fitting rows")
                if (
                    before != after
                    or not np.array_equal(transformed_val, repeated)
                    or not np.isfinite(transformed_fit).all()
                    or not np.isfinite(transformed_val).all()
                    or transformed_fit.shape[1] != transformed_val.shape[1]
                ):
                    raise DataError("Preprocessing determinism/finite-state check failed")
                results.append(
                    {
                        "fold": fold,
                        "kind": kind,
                        "feature_set": "without_PageValues" if ablated else "full",
                        "fitting_rows": len(fit),
                        "validation_rows": len(validation),
                        "output_columns": transformed_fit.shape[1],
                        "fitting_row_ids_sha256": sha256(
                            json_bytes(data.assignments.iloc[fit].row_id.tolist())
                        ),
                        "validation_row_ids_sha256": sha256(
                            json_bytes(data.assignments.iloc[validation].row_id.tolist())
                        ),
                        "learned_state_sha256": sha256(json_bytes(before)),
                        "warnings": sorted({str(w.message) for w in notices}),
                        "status": "PASS",
                    }
                )
    data.verify()
    return {
        "status": "PASS",
        "split_id": data.manifest["split_id"],
        "training_fingerprint": data.fingerprint,
        "configurations_checked": len(results),
        "holdout_fit_calls": 0,
        "holdout_transform_calls": 0,
        "checks": results,
    }
