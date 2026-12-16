"""Raw marginal integrity statistics only; no target-directed feature analysis."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from shopsense.data import json_bytes
from shopsense.schema import (
    BOOL_MAP,
    CATEGORICAL,
    FEATURES,
    IDENTIFIERS,
    MISSING_TOKENS,
    MONTHS,
    NUMERIC,
    issues,
    logical_dtype,
    missing_mask,
)


def profile(raw: pd.DataFrame, *, full: bool = True, multiplier: float = 1.5) -> dict:
    """Describe raw cells without altering values, order, columns or index."""
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("IQR multiplier must be finite and positive")
    errors = issues(raw, full=full)
    if not raw.columns.is_unique:
        return {"valid": False, "errors": errors, "rows": len(raw), "columns": list(raw.columns)}
    quality, numerical, categories, candidates = {}, {}, {}, []
    for column in raw.columns:
        values = raw[column]
        text = values.astype("string")
        blank = text.eq("").fillna(False)
        whitespace = (text.str.strip().eq("") & ~blank).fillna(False)
        missing = missing_mask(values)
        q = {
            "raw_dtype": str(values.dtype),
            "logical_dtype": logical_dtype(column),
            "nulls": int(values.isna().sum()),
            "empty_strings": int(blank.sum()),
            "whitespace_only": int(whitespace.sum()),
            "missing_tokens": int(text.isin(MISSING_TOKENS).sum()),
            "missing_total": int(missing.sum()),
            "malformed_numeric": 0,
            "nonfinite_numeric": 0,
        }
        quality[column] = q
        if column in IDENTIFIERS:
            numeric_id = pd.to_numeric(values, errors="coerce").astype("Float64")
            finite_id = pd.Series(
                np.isfinite(numeric_id.to_numpy(dtype=float, na_value=np.nan)), index=raw.index
            )
            q["malformed_numeric"] = int((numeric_id.isna() & ~missing).sum())
            q["nonfinite_numeric"] = int((numeric_id.notna() & ~finite_id & ~missing).sum())
        if column in NUMERIC:
            numeric = pd.to_numeric(values, errors="coerce").astype("Float64")
            array = numeric.to_numpy(dtype=float, na_value=np.nan)
            finite = pd.Series(np.isfinite(array), index=raw.index)
            q["malformed_numeric"] = int((numeric.isna() & ~missing).sum())
            q["nonfinite_numeric"] = int((numeric.notna() & ~finite & ~missing).sum())
            clean = numeric[finite & ~missing].astype(float)
            quantiles = clean.quantile([0, 0.01, 0.25, 0.5, 0.75, 0.95, 0.99, 1])
            stats = {
                f"p{int(p * 100):02d}": float(v) if pd.notna(v) else None
                for p, v in quantiles.items()
            }
            q1, q3 = stats["p25"], stats["p75"]
            iqr = q3 - q1 if q1 is not None and q3 is not None else None
            lower = q1 - multiplier * iqr if iqr is not None else None
            upper = q3 + multiplier * iqr if iqr is not None else None
            flags = (clean.lt(lower) | clean.gt(upper)) if iqr is not None else clean.eq(np.nan)
            for index, value in clean[flags].items():
                candidates.append(
                    {"row_index": int(index), "feature": column, "value": float(value)}
                )
            skew = clean.skew() if len(clean) >= 3 else np.nan
            std = clean.std() if len(clean) >= 2 else np.nan
            numerical[column] = {
                **stats,
                "finite_count": len(clean),
                "mean": float(clean.mean()) if len(clean) else None,
                "std": float(std) if pd.notna(std) else None,
                "skewness": float(skew) if pd.notna(skew) else None,
                "zeros": int(clean.eq(0).sum()),
                "zero_fraction": float(clean.eq(0).mean()) if len(clean) else None,
                "negative_count": int(clean.lt(0).sum()),
                "above_one_count": int(clean.gt(1).sum())
                if column in ("BounceRates", "ExitRates", "SpecialDay")
                else None,
                "iqr": iqr,
                "iqr_zero": iqr == 0 if iqr is not None else None,
                "lower_fence": lower,
                "upper_fence": upper,
                "outlier_candidates": int(flags.sum()),
            }
        if column in CATEGORICAL or column == "Revenue":
            counts = text.fillna("<NULL>").value_counts().sort_index()
            categories[column] = {str(k): int(v) for k, v in counts.items()}
    duplicates = {
        "exact_excess_rows": int(raw.duplicated().sum()),
        "exact_group_members": int(raw.duplicated(keep=False).sum()),
    }
    if set(FEATURES).issubset(raw.columns):
        duplicates["predictor_excess_rows"] = int(raw.duplicated(subset=list(FEATURES)).sum())
        duplicates["predictor_group_members"] = int(
            raw.duplicated(subset=list(FEATURES), keep=False).sum()
        )
        if "Revenue" in raw:
            grouped = raw.groupby(list(FEATURES), dropna=False, observed=True)["Revenue"]
            conflicts = grouped.nunique(dropna=False).gt(1)
            duplicates["conflicting_predictor_groups"] = int(conflicts.sum())
            duplicates["conflicting_group_rows"] = int(grouped.size()[conflicts].sum())
    target = (
        raw["Revenue"].astype("string").map(BOOL_MAP)
        if "Revenue" in raw
        else pd.Series(dtype=float)
    )
    target_counts = {str(int(k)): int(v) for k, v in target.value_counts().sort_index().items()}
    return {
        "schema_version": 1,
        "valid": not errors,
        "errors": errors,
        "rows": len(raw),
        "predictors": len(raw.columns) - int("Revenue" in raw),
        "columns": list(raw.columns),
        "quality": quality,
        "numeric": numerical,
        "categories": categories,
        "target_counts": target_counts,
        "duplicates": duplicates,
        "iqr_multiplier": multiplier,
        "outlier_candidates": candidates,
        "policy": "Raw integrity only; no rows or values changed; no fitted transformations.",
    }


def export(summary: dict, output: Path, *, source_hash: str, figures: bool = True) -> None:
    """Export deterministic machine-readable summaries and a readable report."""
    output.mkdir(parents=True, exist_ok=True)
    summary = {**summary, "source_sha256": source_hash}
    (output / "summary.json").write_bytes(json_bytes(summary))
    for key, filename in (("numeric", "numeric_summary.csv"), ("quality", "quality_summary.csv")):
        pd.DataFrame.from_dict(summary.get(key, {}), orient="index").rename_axis("feature").to_csv(
            output / filename, float_format="%.12g", lineterminator="\n"
        )
    rows = [
        {"feature": column, "category": token, "count": count}
        for column, counts in summary.get("categories", {}).items()
        for token, count in counts.items()
    ]
    pd.DataFrame(rows, columns=["feature", "category", "count"]).to_csv(
        output / "category_counts.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(
        summary.get("outlier_candidates", []), columns=["row_index", "feature", "value"]
    ).to_csv(
        output / "outlier_candidates.csv", index=False, float_format="%.12g", lineterminator="\n"
    )
    lines = [
        "# ShopSense — raw dataset integrity audit",
        "",
        f"Validation: {'PASS' if summary['valid'] else 'FAIL'}",
        "",
        f"Rows: {summary['rows']}; columns: {len(summary['columns'])}.",
        f"Source SHA-256: `{source_hash}`",
        "",
        "## Contract violations",
        "",
    ]
    lines += [f"- {error}" for error in summary["errors"]] or ["None."]
    lines += [
        "",
        "## Target and duplicates",
        "",
        f"Revenue counts: {summary.get('target_counts', {})}",
        "",
    ]
    lines += [f"- {key}: {value}" for key, value in summary.get("duplicates", {}).items()]
    lines += [
        "",
        "## Cell quality",
        "",
        "| Feature | Null | Empty | Whitespace | Missing tokens | Malformed numeric | Non-finite |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for column, q in summary.get("quality", {}).items():
        lines.append(
            f"| {column} | {q['nulls']} | {q['empty_strings']} | {q['whitespace_only']} | "
            f"{q['missing_tokens']} | {q['malformed_numeric']} | {q['nonfinite_numeric']} |"
        )
    lines += [
        "",
        "## Raw distributions and candidate outliers",
        "",
        "| Feature | Min | Median | Max | Zeros | IQR candidates | Zero IQR |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for column, s in summary.get("numeric", {}).items():
        lines.append(
            f"| {column} | {s['p00']} | {s['p50']} | {s['p100']} | {s['zeros']} | "
            f"{s['outlier_candidates']} | {s['iqr_zero']} |"
        )
    lines += [
        "",
        f"Fences: Q1 − {summary.get('iqr_multiplier')} × IQR and Q3 + multiplier × IQR.",
        "Flags are candidate unusual values, not errors. Zero IQR can flag every nonzero value.",
        "Zeros are retained. Percentiles, skewness, dtypes and category counts are in JSON/CSV.",
        "Duplicate counts distinguish excess rows from all members of repeated groups.",
        "No imputation, capping, scaling, resampling, row removal, splitting or modeling occurred.",
        "Only marginal raw distributions are shown; target-directed EDA is deferred.",
        "Session features do not establish early prediction; PageValues timing needs later study.",
        "Data: Sakar & Kastro (2018), UCI 468, DOI 10.24432/C5F88Q, CC BY 4.0.",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    if figures and summary.get("numeric") and summary["rows"] > 0:
        _figures(summary, output / "figures")


def plot_raw(raw: pd.DataFrame, output: Path) -> None:
    """Histograms use full linear ranges, with explicit zero shares and no clipping."""
    plt = _pyplot()
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(_theme()):
        fig, axes = plt.subplots(5, 2, figsize=(13, 17), layout="constrained")
        for column, ax in zip(NUMERIC, axes.flat, strict=True):
            numeric = pd.to_numeric(raw[column], errors="coerce").astype(float)
            numeric = numeric[np.isfinite(numeric)]
            ax.hist(numeric, bins=40, color="#24658B", edgecolor="white", linewidth=0.3)
            ax.set(title=column, xlabel="Raw value", ylabel="Sessions")
            ax.text(
                0.97,
                0.90,
                f"Zero: {numeric.eq(0).mean():.1%}",
                transform=ax.transAxes,
                ha="right",
                fontsize=10,
            )
            ax.ticklabel_format(style="sci", axis="x", scilimits=(-3, 5))
        fig.suptitle("Raw numerical distributions — all observations retained", fontsize=17)
        fig.savefig(output / "numeric_distributions.png", dpi=180)
        plt.close(fig)


def _pyplot():
    os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _theme() -> dict:
    return {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.18,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }


def _figures(summary: dict, output: Path) -> None:
    plt = _pyplot()
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(_theme()):
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        counts = [summary["target_counts"].get(str(k), 0) for k in (0, 1)]
        bars = ax.bar(["No purchase (0)", "Purchase (1)"], counts, color=["#24658B", "#C46A21"])
        ax.set(
            title="Revenue class distribution — raw sessions",
            ylabel="Sessions",
            ylim=(0, max(counts, default=1) * 1.2 + 1),
        )
        ax.bar_label(bars, labels=[f"{c:,}\n{c / summary['rows']:.2%}" for c in counts], padding=5)
        fig.savefig(output / "target_balance.png", dpi=180)
        plt.close(fig)
        fig, axes = plt.subplots(4, 2, figsize=(14, 17), layout="constrained")
        for column, ax in zip(CATEGORICAL, axes.flat, strict=False):
            counts = summary["categories"].get(column, {})
            labels = list(counts)
            if column == "Month":
                labels = [label for label in MONTHS if label in counts]
                labels += sorted(set(counts) - set(labels))
            elif column in IDENTIFIERS and all(label.isdigit() for label in labels):
                labels.sort(key=int)
            ax.bar(range(len(labels)), [counts[label] for label in labels], color="#24658B")
            ax.set_xticks(range(len(labels)), labels, rotation=50, ha="right")
            ax.set(title=column, ylabel="Sessions", ylim=(0, max(counts.values(), default=1) * 1.1))
        axes.flat[-1].set_visible(False)
        fig.suptitle("Raw categorical frequencies — integer identifiers are nominal", fontsize=17)
        fig.savefig(output / "categorical_distributions.png", dpi=180)
        plt.close(fig)
