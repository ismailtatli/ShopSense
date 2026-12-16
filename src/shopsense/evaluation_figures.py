"""Predeclared holdout figures; all inputs are validated frozen prediction results."""

from __future__ import annotations

import io
import os
from datetime import UTC, datetime

os.environ.setdefault("MPLCONFIGDIR", ".mplconfig")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from shopsense.artifacts import atomic_write
from shopsense.schema import DataError

NAMES = {
    "tree": "Decision Tree",
    "svc": "SVC",
    "mlp": "MLP",
    "forest": "Random Forest",
    "dummy": "Dummy",
}
COLORS = {
    "tree": "#0072B2",
    "svc": "#D55E00",
    "mlp": "#CC79A7",
    "forest": "#009E73",
    "dummy": "#737373",
}
FIGURE_NAMES = [
    "roc_full",
    "pr_full",
    "roc_without_PageValues",
    "pr_without_PageValues",
    "confusion_full",
    "model_comparison",
    "pagevalues_sensitivity",
    *[f"cm_{family}_full" for family in NAMES],
]
FIGURE_POLICY = {
    "version": 1,
    "names": FIGURE_NAMES,
    "formats": ["png", "pdf"],
    "dpi": 300,
    "font": "DejaVu Sans",
    "palette": COLORS,
    "model_names": NAMES,
    "model_order": list(NAMES),
    "comparison_order": "family then full/without_PageValues",
    "axes": {"roc": [0, 1, 0, 1], "pr": [0, 1, 0, 1], "metrics": [0, 1]},
    "roc_draw": "joined observed empirical points; no smoothing or synthetic points",
    "pr_draw": "steps-post at observed cutoffs; AP labels, not trapezoidal PR area",
    "confusion": "actual rows / predicted columns; [0,1]; integer counts; common scale 0..N",
    "comparison": "all ten fixed-order models; annotated metric heatmap 0..1; primary outlined",
    "sensitivity": "AP/F1/ROC-AUC; separately CV-selected pipelines; without minus full deltas",
    "pdf_metadata_timestamp": "2000-01-01T00:00:00+00:00",
    "no_confidence_intervals": True,
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 15,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#64748B",
    "text.color": "#172033",
    "axes.labelcolor": "#172033",
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.65,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
}


def save(fig, directory, name):
    for kind in ("png", "pdf"):
        buffer = io.BytesIO()
        if kind == "png":
            metadata = {"Software": "ShopSense frozen evaluation v1"}
        else:
            date = datetime(2000, 1, 1, tzinfo=UTC)
            metadata = {
                "Creator": "ShopSense",
                "Producer": "ShopSense evaluation v1",
                "CreationDate": date,
                "ModDate": date,
            }
        fig.savefig(
            buffer, format=kind, dpi=300, bbox_inches="tight", pad_inches=0.18, metadata=metadata
        )
        atomic_write(directory / f"{name}.{kind}", buffer.getvalue())
    plt.close(fig)


def curve_plot(contract, data, directory, feature, kind):
    fig, ax = plt.subplots(figsize=(8.3, 6.3), layout="constrained")
    selected = [m for m in contract["models"] if m["feature_set"] == feature]
    metric = "roc_auc" if kind == "roc" else "average_precision"
    field = "roc_points" if kind == "roc" else "pr_points"
    values = {r["model_id"]: r for r in data["metrics"]}
    for spec in selected:
        points = [r for r in data[field] if r["model_id"] == spec["model_id"]]
        label = (
            f"{NAMES[spec['family']]} · {'AUC' if kind == 'roc' else 'AP'} "
            f"{values[spec['model_id']][metric]:.3f}"
        )
        if spec["primary"]:
            label += " [CV primary]"
        options = {
            "color": COLORS[spec["family"]],
            "label": label,
            "linewidth": 2.8 if spec["primary"] else 2.0,
            "linestyle": ":" if spec["family"] == "dummy" else "-",
        }
        if kind == "roc":
            ax.plot([r["fpr"] for r in points], [r["tpr"] for r in points], **options)
        else:
            ax.step(
                [r["recall"] for r in points],
                [r["precision"] for r in points],
                where="post",
                **options,
            )
    if kind == "roc":
        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="#94A3B8",
            linewidth=1.2,
            label="Chance · AUC 0.500",
        )
        ax.set(xlabel="False positive rate", ylabel="True positive rate (Recall)")
    else:
        support = contract["inputs"]["class_support"]
        prevalence = support["1"] / contract["inputs"]["holdout_rows"]
        ax.axhline(
            prevalence,
            linestyle="--",
            linewidth=1.2,
            color="#94A3B8",
            label=f"Prevalence · {prevalence:.1%}",
        )
        ax.set(xlabel="Recall", ylabel="Precision")
    title = "ROC" if kind == "roc" else "Precision–Recall"
    features = "Full 17 predictors" if feature == "full" else "Without PageValues · 16 predictors"
    fig.suptitle(f"Independent holdout · {title}", fontweight="bold")
    ax.set_title(
        f"{features}  |  N = {contract['inputs']['holdout_rows']:,}", color="#64748B", pad=12
    )
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.grid(alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower right" if kind == "roc" else "upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.95,
    )
    save(fig, directory, f"{kind}_{feature}")


def draw_matrix(ax, row, count):
    matrix = np.asarray([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=count)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["No purchase (0)", "Purchase (1)"],
        yticklabels=["No purchase (0)", "Purchase (1)"],
        xlabel="Predicted class",
        ylabel="Actual class",
    )
    ax.set_title(
        f"{NAMES[row['family']]}\nF1 {row['f1']:.3f} · AP {row['average_precision']:.3f}", pad=10
    )
    tags = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{matrix[i, j]:,}\n{tags[i][j]}",
                ha="center",
                va="center",
                fontsize=14,
                color="white" if matrix[i, j] > count * 0.48 else "#172033",
            )
    return image


def confusion_plots(contract, data, directory):
    selected = [r for r in data["metrics"] if r["feature_set"] == "full"]
    count = contract["inputs"]["holdout_rows"]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.8), layout="constrained")
    for ax, row in zip(axes.ravel(), selected, strict=False):
        image = draw_matrix(ax, row, count)
    axes[1, 2].set_axis_off()
    support = contract["inputs"]["class_support"]
    axes[1, 2].text(
        0.05,
        0.65,
        f"Frozen holdout\n{count:,} sessions\n\nNo purchase: {support['0']:,}\n"
        f"Purchase: {support['1']:,}\n\nNative decisions · no retuning",
        va="center",
        fontsize=12,
        linespacing=1.5,
        color="#475569",
    )
    fig.suptitle("Independent holdout · Full-feature confusion matrices", fontweight="bold")
    fig.colorbar(
        image, ax=list(axes.ravel()[:5]), shrink=0.85, fraction=0.025, label="Session count"
    )
    save(fig, directory, "confusion_full")
    for row in selected:
        fig, ax = plt.subplots(figsize=(5.2, 4.7), layout="constrained")
        image = draw_matrix(ax, row, count)
        fig.suptitle(f"Holdout · Full features · N = {count:,}", fontsize=12)
        fig.colorbar(image, ax=ax, shrink=0.85, label="Session count")
        save(fig, directory, f"cm_{row['family']}_full")


def comparison_plot(contract, data, directory):
    rows = data["metrics"]
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    matrix = np.asarray([[r[k] for k in keys] for r in rows])
    fig, ax = plt.subplots(figsize=(12.6, 8.1), layout="constrained")
    image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    labels = [
        f"{NAMES[r['family']]} · "
        f"{'Full (17)' if r['feature_set'] == 'full' else 'No PageValues (16)'}"
        + (" [CV primary]" if r["primary"] else "")
        for r in rows
    ]
    ax.set(
        xticks=np.arange(6),
        xticklabels=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "AP"],
        yticks=np.arange(len(rows)),
        yticklabels=labels,
    )
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=10)
    for i, row in enumerate(rows):
        for j in range(6):
            ax.text(
                j,
                i,
                f"{matrix[i, j]:.3f}",
                ha="center",
                va="center",
                fontsize=11,
                color="white" if matrix[i, j] < 0.56 else "#111827",
            )
        if row["primary"]:
            ax.add_patch(
                Rectangle((-0.5, i - 0.5), 6, 1, linewidth=2.2, edgecolor="#172033", fill=False)
            )
    fig.suptitle("Independent holdout · All ten frozen models", fontweight="bold")
    support = contract["inputs"]["class_support"]
    n = contract["inputs"]["holdout_rows"]
    ax.set_xlabel(
        f"Revenue=1 prevalence {support['1'] / n:.1%}  ·  "
        f"Majority-only accuracy {support['0'] / n:.1%}\n"
        "Fixed family / feature ordering; the CV-selected primary remains unchanged",
        labelpad=15,
    )
    fig.colorbar(image, ax=ax, shrink=0.8, label="Metric value (0–1)")
    save(fig, directory, "model_comparison")


def sensitivity_plot(contract, data, directory):
    families = list(NAMES)[:4]
    fig, axes = plt.subplots(1, 3, figsize=(13.7, 5.6), layout="constrained")
    for ax, key, label in zip(
        axes,
        ["average_precision", "f1", "roc_auc"],
        ["Average Precision", "F1", "ROC-AUC"],
        strict=True,
    ):
        for i, family in enumerate(families):
            full = next(
                r for r in data["metrics"] if r["family"] == family and r["feature_set"] == "full"
            )
            ablated = next(
                r for r in data["metrics"] if r["family"] == family and r["feature_set"] != "full"
            )
            a, b = full[key], ablated[key]
            color = COLORS[family]
            ax.plot([i, i], [a, b], color=color, linewidth=2, alpha=0.7)
            ax.scatter(i, a, s=70, color=color, zorder=3)
            ax.scatter(i, b, s=70, edgecolor=color, facecolor="white", linewidth=1.8, zorder=3)
            ax.text(i + 0.08, (a + b) / 2, f"{b - a:+.3f}", fontsize=9, color="#475569")
        ax.set(
            xticks=range(4),
            xticklabels=["Tree", "SVC", "MLP", "Forest"],
            ylim=(0, 1),
            xlim=(-0.45, 3.65),
            ylabel=label,
        )
        ax.grid(axis="y", alpha=0.8)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Holdout PageValues sensitivity · Separately CV-selected pipelines", fontweight="bold"
    )
    axes[1].set_xlabel(
        "Annotations: without minus full; not a fixed-parameter causal contrast", labelpad=48
    )
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            color="#475569",
            linestyle="None",
            markersize=8,
            label="Full features",
        ),
        Line2D(
            [],
            [],
            marker="o",
            markerfacecolor="white",
            markeredgecolor="#475569",
            linestyle="None",
            markersize=8,
            label="Without PageValues",
        ),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    save(fig, directory, "pagevalues_sensitivity")


def render_figures(contract, data, directory):
    if contract["figure_policy"] != FIGURE_POLICY:
        raise DataError("Figure choices differ from frozen contract")
    with plt.rc_context(STYLE):
        for feature in ("full", "without_PageValues"):
            for kind in ("roc", "pr"):
                curve_plot(contract, data, directory, feature, kind)
        confusion_plots(contract, data, directory)
        comparison_plot(contract, data, directory)
        sensitivity_plot(contract, data, directory)
