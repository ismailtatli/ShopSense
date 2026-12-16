"""Read-only presentation derivations; never train or predict on the holdout."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from numbers import Integral
from pathlib import Path

import numpy as np

from shopsense.artifacts import atomic_write, load_pipeline, safe_path
from shopsense.cli import phase2_configuration
from shopsense.dashboard_artifacts import EXPERIMENT, Artifacts
from shopsense.data import json_bytes, sha256
from shopsense.evaluation import no_fitting
from shopsense.preprocessing import fitted_state
from shopsense.schema import NUMERIC, DataError
from shopsense.split import training
from shopsense.training import offline_context

DIRECTORY = "artifacts/presentation/v1"
MANIFEST_SHA256 = "86d8c73bc4d8ccbcd1f2d87acedf554db0e20c894189fa5f5745062dd16f2cb8"
EXTRA_METRICS = ("mcc", "specificity", "kappa", "balanced_accuracy")


def derived_counts(row):
    """sklearn-compatible zero_division=0 for undefined class precision/recall."""
    values = [row[k] for k in ("tn", "fp", "fn", "tp")]
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in values):
        raise DataError("Karmaşıklık matrisi hücreleri tam sayı olmalı")
    tn, fp, fn, tp = map(int, values)
    if min(tn, fp, fn, tp) < 0 or sum((tn, fp, fn, tp)) == 0:
        raise DataError("Geçersiz karmaşıklık matrisi sayıları")
    n = tn + fp + fn + tp
    if "rows" in row and row["rows"] != n:
        raise DataError("Karmaşıklık matrisi toplamı destekle eşleşmiyor")

    def ratio(a, b):
        return a / b if b else 0.0

    specificity, recall = ratio(tn, tn + fp), ratio(tp, tp + fn)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    expected = ((tn + fp) * (tn + fn) + (tp + fn) * (tp + fp)) / n**2
    classes = {}
    for label, correct, false_positive, false_negative, support in [
        ("0", tn, fn, fp, tn + fp),
        ("1", tp, fp, fn, tp + fn),
    ]:
        classes[label] = {
            "precision": ratio(correct, correct + false_positive),
            "recall": ratio(correct, correct + false_negative),
            "f1-score": ratio(2 * correct, 2 * correct + false_positive + false_negative),
            "support": support,
        }
    report = {**classes, "accuracy": (tn + tp) / n}
    for name, weights in [
        ("macro avg", [0.5, 0.5]),
        ("weighted avg", [(tn + fp) / n, (tp + fn) / n]),
    ]:
        report[name] = {
            k: sum(classes[str(i)][k] * weights[i] for i in range(2))
            for k in ("precision", "recall", "f1-score")
        } | {"support": n}
    return {
        "mcc": ratio(tp * tn - fp * fn, denominator),
        "specificity": specificity,
        "kappa": ((tn + tp) / n - expected) / (1 - expected) if expected != 1 else None,
        "balanced_accuracy": (specificity + recall) / 2,
        "classification_report": report,
        "row_normalized_confusion": [
            [specificity, ratio(fp, tn + fp)],
            [ratio(fn, tp + fn), recall],
        ],
        "undefined_positive_precision": tp + fp == 0,
        "zero_division_policy": 0,
    }


def importance_mapping(model):
    """Map each encoded column through fitted transformer metadata, never prefix guesses."""
    prep = model.named_steps["preprocess"]
    columns = prep.named_steps["columns"]
    numeric = list(columns.transformers_[0][2])
    categorical = list(columns.transformers_[1][2])
    encoder = columns.named_transformers_["categorical"].named_steps["encode"]
    if (
        encoder.drop is not None
        or encoder.min_frequency is not None
        or encoder.max_categories is not None
    ):
        raise DataError("Bu kodlama düzeni için önem eşlemesi doğrulanmamış")
    origins = numeric + [
        name for name, levels in zip(categorical, encoder.categories_, strict=True) for _ in levels
    ]
    names = prep.get_feature_names_out().tolist()
    values = model.named_steps["model"].feature_importances_
    if len(origins) != len(names) or len(names) != len(values):
        raise DataError("Kodlanmış özellik ve önem boyutları eşleşmiyor")
    aggregate = defaultdict(float)
    encoded = []
    for name, origin, value in zip(names, origins, values, strict=True):
        if not math.isfinite(value) or value < 0:
            raise DataError("Sonlu olmayan özellik önemi")
        aggregate[origin] += float(value)
        encoded.append({"encoded": name, "original": origin, "importance": float(value)})
    return {
        "method": "impurity_decrease",
        "encoded": encoded,
        "original": [
            {"feature": k, "importance": v}
            for k, v in sorted(aggregate.items(), key=lambda x: (-x[1], x[0]))
        ],
    }


def box_summary(values):
    x = np.asarray(values, dtype=float)
    if not np.isfinite(x).all() or not len(x):
        raise DataError("Kutu grafiği girdileri geçersiz")
    q1, median, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    fence_low, fence_high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    within = x[(x >= fence_low) & (x <= fence_high)]
    return {
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "low": float(within.min()),
        "high": float(within.max()),
        "minimum": float(x.min()),
        "maximum": float(x.max()),
        "outliers": int(((x < fence_low) | (x > fence_high)).sum()),
        "rows": len(x),
    }


def research_inputs(store, results):
    root = f"artifacts/training/v2/{EXPERIMENT}"
    values, hashes = {}, {}
    for name, key in [
        ("inventory.json", "experiment_manifest_sha256"),
        ("selection.json", "selection_sha256"),
    ]:
        path = f"{root}/{name}"
        raw = safe_path(store.root / path).read_bytes()
        if sha256(raw) != results.contract[key]:
            raise DataError("Donmuş arama kaydı özeti eşleşmiyor")
        values[name] = json.loads(raw)
        hashes[path] = sha256(raw)
    return values, hashes


def build():
    store = Artifacts()
    results = store.results()
    research, extra_hashes = research_inputs(store, results)
    config = phase2_configuration(Path("configs/experiment.toml"))
    data = training(config["raw_dir"], config["split"]["directory"], config["split"])
    if (
        len(data.X) != 9864
        or data.fingerprint != results.contract["inputs"]["training_fingerprint"]
    ):
        raise DataError("Eğitim verisi kimliği eşleşmiyor")
    output = {
        "schema_version": 1,
        "experiment_id": EXPERIMENT,
        "evaluation_id": results.contract["evaluation_id"],
        "training_rows": len(data.X),
        "training_fingerprint": data.fingerprint,
        "models": {},
        "numeric_training": {},
        "candidates": research["inventory.json"]["candidates"],
        "selected": research["selection.json"]["selected"],
    }
    for feature in NUMERIC:
        output["numeric_training"][feature] = box_summary(data.X[feature])
    with offline_context(), no_fitting():
        for spec, row in zip(results.models, results.metrics, strict=True):
            model = load_pipeline(
                store.root / spec.directory,
                trusted_local=True,
                expected_manifest_sha256=spec.manifest_sha256,
            )
            state = fitted_state(model.named_steps["preprocess"])
            contract = next(m for m in results.contract["models"] if m["model_id"] == spec.model_id)
            if (
                sha256(json_bytes(state)) != contract["preprocessing_sha256"]
                or json_bytes(model.named_steps["model"].get_params(deep=False))
                != json_bytes(spec.parameters)
                or model.classes_.tolist() != [0, 1]
            ):
                raise DataError("Modelin kayıtlı ön işleme veya parametreleri farklı")
            record = derived_counts(row) | {
                "family": spec.family,
                "feature_set": spec.feature_set,
                "preprocessing": state,
            }
            if spec.family in ("tree", "forest"):
                record["importance"] = importance_mapping(model)
            if spec.family in ("svc", "mlp"):
                columns = model.named_steps["preprocess"].named_steps["columns"]
                scaler = columns.named_transformers_["numeric"].named_steps["scale"]
                features = list(columns.transformers_[0][2])
                scaled = (data.X[features].to_numpy(dtype=float) - scaler.mean_) / scaler.scale_
                record["scaled_training"] = {
                    name: box_summary(scaled[:, i]) for i, name in enumerate(features)
                }
            output["models"][spec.model_id] = record
    destination = Path(DIRECTORY)
    payload = json_bytes(output)
    atomic_write(destination / "analysis.json", payload)
    manifest = {
        "schema_version": 1,
        "inputs": store.files | extra_hashes,
        "outputs": {"analysis.json": sha256(payload)},
        "holdout_predictions": 0,
        "fit_calls": 0,
        "derivation": "confusion-count arithmetic; fitted tree metadata; training-only summaries",
    }
    raw = json_bytes(manifest)
    atomic_write(destination / "manifest.json", raw)
    print(
        f"Manifest SHA-256: {sha256(raw)}; "
        "10 models, training-only summaries; zero fits/predictions"
    )


def load(store):
    """Every rerun rechecks source trust and the separately pinned derived output."""
    results = store.results()
    _, extra = research_inputs(store, results)
    raw = safe_path(store.root / DIRECTORY / "manifest.json").read_bytes()
    if sha256(raw) != MANIFEST_SHA256:
        raise DataError("Sunum manifesti doğrulanamadı")
    manifest = json.loads(raw)
    if manifest["inputs"] != store.files | extra:
        raise DataError("Sunum analizi kaynakları farklı")
    payload = safe_path(store.root / DIRECTORY / "analysis.json").read_bytes()
    if sha256(payload) != manifest["outputs"]["analysis.json"]:
        raise DataError("Türetilmiş sunum çıktısı özeti farklı")
    return json.loads(payload)


if __name__ == "__main__":
    build()
