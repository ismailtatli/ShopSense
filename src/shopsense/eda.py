"""Training-only descriptive analysis. Never selects features or fits models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from shopsense.data import environment, json_bytes, sha256
from shopsense.schema import CATEGORICAL, NUMERIC, DataError
from shopsense.split import TrainingData
from shopsense.visualization import BLUE, GRAY, ORANGE, render


def tables(data: TrainingData) -> dict[str, pd.DataFrame]:
    data.verify()
    X, y = data.X, data.y
    if not len(X) or set(y.astype(int).unique()) != {0, 1}:
        raise DataError("EDA requires nonempty training data with both classes")
    balance = pd.DataFrame(
        [
            {"Revenue": c, "sessions": int(y.eq(c).sum()), "fraction": float(y.eq(c).mean())}
            for c in (0, 1)
        ]
    )
    categories = []
    for column in CATEGORICAL:
        labels = X[column].astype("string")
        for category in sorted(labels.unique()):
            mask = labels.eq(category)
            count, positives = int(mask.sum()), int(y[mask].sum())
            categories.append(
                {
                    "feature": column,
                    "category": category,
                    "sessions": count,
                    "positives": positives,
                    "purchase_rate": positives / count,
                    "small_support": count < 30,
                }
            )
    descriptive, histograms, ecdfs = [], [], []
    for column in NUMERIC:
        all_values = X[column].to_numpy(dtype=float)
        for c in (0, 1):
            values = X.loc[y.eq(c), column].to_numpy(dtype=float)
            descriptive.append(
                {
                    "feature": column,
                    "Revenue": c,
                    "sessions": len(values),
                    "minimum": float(values.min()),
                    "median": float(np.median(values)),
                    "maximum": float(values.max()),
                    "mean": float(values.mean()),
                    "p95": float(np.quantile(values, 0.95)),
                    "p99": float(np.quantile(values, 0.99)),
                    "zeros": int(np.sum(values == 0)),
                    "zero_fraction": float(np.mean(values == 0)),
                }
            )
            unique, counts = np.unique(values, return_counts=True)
            for value, count, cumulative in zip(unique, counts, np.cumsum(counts), strict=True):
                ecdfs.append(
                    {
                        "feature": column,
                        "Revenue": c,
                        "raw_value": float(value),
                        "sessions": int(count),
                        "cumulative_fraction": float(cumulative / len(values)),
                    }
                )
            for view in ("raw", "log1p"):
                edges = np.histogram_bin_edges(
                    all_values if view == "raw" else np.log1p(all_values), bins=40
                )
                displayed = values if view == "raw" else np.log1p(values)
                binned, _ = np.histogram(displayed, bins=edges)
                for left, right, count in zip(edges[:-1], edges[1:], binned, strict=True):
                    histograms.append(
                        {
                            "feature": column,
                            "Revenue": c,
                            "view": view,
                            "left": float(left),
                            "right": float(right),
                            "sessions": int(count),
                            "density": float(count / (len(values) * (right - left))),
                        }
                    )
    return {
        "class_balance": balance,
        "categorical_rates": pd.DataFrame(categories),
        "numeric_by_class": pd.DataFrame(descriptive),
        "numeric_histograms": pd.DataFrame(histograms),
        "ecdf_points": pd.DataFrame(ecdfs),
        "numeric_spearman": X.loc[:, list(NUMERIC)].astype(float).corr(method="spearman"),
    }


def generate(data: TrainingData, directory: Path) -> dict:
    data.verify()
    profiles = tables(data)
    directory.mkdir(parents=True, exist_ok=True)
    table_dir = directory / "tables"
    table_dir.mkdir(exist_ok=True)
    # All rendering receives copies; caller data are verified again afterward.
    profiles["behavior_hexagons"] = render(
        data.X.copy(deep=True), data.y.copy(deep=True), profiles, directory / "figures"
    )
    for name, frame in profiles.items():
        frame.to_csv(
            table_dir / f"{name}.csv",
            index=name == "numeric_spearman",
            float_format="%.17g",
            lineterminator="\n",
        )
    data.verify()
    output_hashes = {
        str(p.relative_to(directory)): sha256(p.read_bytes())
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    manifest = {
        "schema_version": 1,
        "scope": "training only",
        "split_id": data.manifest["split_id"],
        "source_sha256": data.manifest["source_sha256"],
        "training_rows": len(data.X),
        "training_fingerprint": data.fingerprint,
        "training_row_ids_sha256": sha256(json_bytes(data.assignments.row_id.tolist())),
        "environment": environment(),
        "seed": 42,
        "png_dpi": 300,
        "display_transforms": ["log1p for nonnegative numeric views", "positive PageValues ECDF"],
        "small_support_threshold": 30,
        "display_settings": {
            "histogram_bins": 40,
            "hexbin_gridsize": 30,
            "palette": {"negative": BLUE, "positive": ORANGE, "small_support": GRAY},
            "font": "DejaVu Sans",
            "pdf_timestamps": "omitted for reproducibility",
        },
        "generator_sha256": {
            name: sha256(Path(__file__).with_name(name).read_bytes())
            for name in ("eda.py", "visualization.py")
        },
        "source_modified": False,
        "confidence_intervals": "omitted: row independence cannot be assumed",
        "output_sha256": output_hashes,
    }
    (directory / "manifest.json").write_bytes(json_bytes(manifest))
    return manifest
