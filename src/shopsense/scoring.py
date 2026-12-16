"""Positive Revenue=1 scoring; margins and probabilities remain distinct."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from shopsense.schema import DataError

METRICS = ("average_precision", "accuracy", "precision", "recall", "f1", "roc_auc")


def positive_scores(estimator, X) -> tuple[np.ndarray, str]:
    classes = np.asarray(estimator.classes_)
    if len(classes) != 2 or set(classes.tolist()) != {0, 1}:
        raise DataError("Scoring requires binary classes 0 and 1")
    if hasattr(estimator, "decision_function"):
        score = np.asarray(estimator.decision_function(X), dtype=float)
        if score.ndim != 1:
            raise DataError("Expected binary decision margins")
        score = score if classes[1] == 1 else -score
        kind = "decision_margin"
    else:
        probabilities = np.asarray(estimator.predict_proba(X), dtype=float)
        if probabilities.shape != (len(X), 2) or not np.isfinite(probabilities).all():
            raise DataError("Malformed probabilities")
        if (probabilities < 0).any() or (probabilities > 1).any():
            raise DataError("Probability outside [0,1]")
        if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-7, atol=1e-10):
            raise DataError("Probability rows do not sum to one")
        score = probabilities[:, int(np.flatnonzero(classes == 1)[0])]
        kind = "uncalibrated_probability"
    if score.shape != (len(X),) or not np.isfinite(score).all():
        raise DataError("Malformed/non-finite positive-class scores")
    return score, kind


def metrics(y, predictions, scores) -> dict:
    y, predictions, scores = map(np.asarray, (y, predictions, scores))
    if (
        y.ndim != 1
        or y.shape != predictions.shape
        or y.shape != scores.shape
        or set(y.tolist()) != {0, 1}
        or not set(predictions.tolist()) <= {0, 1}
        or not np.isfinite(scores).all()
    ):
        raise DataError("Invalid binary scoring inputs")
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(y, scores, pos_label=1)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y, predictions, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y, predictions, pos_label=1, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "no_predicted_positives": bool(not np.any(predictions == 1)),
    }
