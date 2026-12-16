"""Shared academic styling and ten deterministic training-only figure families."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from shopsense.schema import MONTHS

BLUE, ORANGE, GRAY = "#24658B", "#C46A21", "#64748B"
COLORS = {0: BLUE, 1: ORANGE}
LABELS = {0: "No purchase", 1: "Purchase"}


def pyplot():
    os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logging.getLogger("fontTools").setLevel(logging.WARNING)

    return plt


def theme() -> dict:
    return {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.16,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }


def human(column: str) -> str:
    names = {
        "ProductRelated": "Product-related pages",
        "Administrative": "Administrative pages",
        "Informational": "Informational pages",
        "PageValues": "Page value",
        "BounceRates": "Bounce rate",
        "ExitRates": "Exit rate",
        "TrafficType": "Traffic type",
        "OperatingSystems": "Operating system",
        "VisitorType": "Visitor type",
    }
    if column.endswith("_Duration"):
        return human(column.removesuffix("_Duration")).replace("pages", "duration")
    return names.get(column, column.replace("_", " "))


def finish(fig, directory: Path, name: str, title: str, n: int, note: str = "") -> None:
    fig.suptitle(title, fontsize=17, fontweight="bold")
    fig.supxlabel(
        f"Training sessions only · n = {n:,} · UCI 468" + ("\n" + note if note else ""),
        fontsize=9,
        color=GRAY,
    )
    # Matplotlib rasterizes long colorbar meshes by default. Keep PDF companions
    # vector throughout, including gradients, heatmap cells and hexagon geometry.
    for ax in fig.axes:
        for collection in ax.collections:
            collection.set_rasterized(False)
    for extension in ("png", "pdf"):
        metadata = (
            {"Software": "ShopSense"}
            if extension == "png"
            else {"Creator": "ShopSense", "CreationDate": None, "ModDate": None}
        )
        fig.savefig(directory / f"{name}.{extension}", dpi=300, metadata=metadata)
    pyplot().close(fig)


def category_order(column: str, labels: list[str]) -> list[str]:
    if column == "Month":
        return [m for m in MONTHS if m in labels]
    if all(str(v).isdigit() for v in labels):
        return sorted(labels, key=int)
    return sorted(labels)


def category_labels(column: str, labels: list[str]) -> list[str]:
    if column == "Weekend":
        return [{"0": "Weekday (0)", "1": "Weekend (1)"}.get(str(v), str(v)) for v in labels]
    return [str(v).replace("_", " ") for v in labels]


def rate_bars(ax, table: pd.DataFrame, column: str) -> None:
    subset = table[table.feature.eq(column)].set_index("category")
    labels = category_order(column, subset.index.tolist())
    subset = subset.loc[labels]
    ax.barh(
        range(len(labels)),
        subset.purchase_rate.to_numpy() * 100,
        color=[GRAY if n < 30 else BLUE for n in subset.sessions],
        height=0.67,
    )
    ax.set_yticks(range(len(labels)), category_labels(column, labels))
    ax.invert_yaxis()
    ax.set(title=human(column), xlabel="Sessions ending in purchase (%)", xlim=(0, 100))
    for i, row in enumerate(subset.itertuples()):
        mark = " †" if row.sessions < 30 else ""
        ax.text(
            98,
            i,
            f"{row.positives:,}/{row.sessions:,}{mark}",
            va="center",
            ha="right",
            fontsize=9,
            color=GRAY,
        )


def frequency_bars(ax, table: pd.DataFrame, column: str) -> None:
    subset = table[table.feature.eq(column)].set_index("category")
    labels = category_order(column, subset.index.tolist())
    counts = subset.loc[labels].sessions.to_numpy()
    bars = ax.barh(range(len(labels)), counts, color=BLUE, height=0.65)
    ax.set_yticks(range(len(labels)), category_labels(column, labels))
    ax.invert_yaxis()
    ax.set(title=f"{human(column)} · support", xlabel="Sessions", xlim=(0, max(counts) * 1.3))
    ax.bar_label(bars, labels=[f"{n:,}" for n in counts], padding=4, fontsize=9)


def ecdf(ax, values: np.ndarray, label: str, color: str) -> None:
    unique, counts = np.unique(values, return_counts=True)
    if len(unique):
        ax.step(
            unique,
            np.cumsum(counts) / len(values),
            where="post",
            label=label,
            color=color,
            linewidth=1.8,
        )


def render(
    X: pd.DataFrame, y: pd.Series, tables: dict[str, pd.DataFrame], directory: Path
) -> pd.DataFrame:
    """Render from the caller's verified training-only copies; return hexagon counts."""
    plt = pyplot()
    directory.mkdir(parents=True, exist_ok=True)
    n = len(X)
    categories = tables["categorical_rates"]
    with plt.rc_context(theme()):
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        counts = [int(y.eq(c).sum()) for c in (0, 1)]
        bars = ax.bar([LABELS[c] for c in (0, 1)], counts, color=[BLUE, ORANGE], width=0.6)
        ax.bar_label(bars, labels=[f"{v:,}\n{v / n:.2%}" for v in counts], padding=6)
        ax.set(ylabel="Sessions", ylim=(0, max(counts) * 1.24))
        finish(
            fig,
            directory,
            "01_train_class_balance",
            "Purchase outcomes in the training partition",
            n,
        )

        fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
        for column, ax in zip(
            ("Administrative", "Informational", "ProductRelated"), axes, strict=True
        ):
            for c in (0, 1):
                ecdf(
                    ax, np.log1p(X.loc[y.eq(c), column].to_numpy(dtype=float)), LABELS[c], COLORS[c]
                )
            ax.set(
                title=human(column),
                xlabel="log1p(page count) · display only",
                ylabel="Cumulative share",
                ylim=(0, 1.02),
            )
            ax.legend(loc="lower right", fontsize=9)
        finish(
            fig,
            directory,
            "02_train_activity_counts",
            "Page activity has a long right tail",
            n,
            "ECDFs retain zeros and all observations; log1p is a display transformation.",
        )

        durations = ("Administrative_Duration", "Informational_Duration", "ProductRelated_Duration")
        fig, axes = plt.subplots(3, 2, figsize=(13, 12), layout="constrained")
        histograms = tables["numeric_histograms"]
        for row, column in enumerate(durations):
            for col, view in enumerate(("raw", "log1p")):
                ax = axes[row, col]
                for c in (0, 1):
                    cells = histograms[
                        histograms.feature.eq(column)
                        & histograms.view.eq(view)
                        & histograms.Revenue.eq(c)
                    ]
                    ax.stairs(
                        cells.density,
                        np.r_[cells.left.to_numpy(), cells.right.iloc[-1]],
                        color=COLORS[c],
                        label=LABELS[c],
                        linewidth=1.7,
                    )
                ax.set(
                    title=f"{human(column)} · {view}",
                    ylabel="Within-class density",
                    xlabel="Raw duration (source units)"
                    if view == "raw"
                    else "log1p(duration) · display only",
                )
                ax.legend(fontsize=9)
        finish(
            fig,
            directory,
            "03_train_durations",
            "Session durations: raw scale and transformed display",
            n,
            "Shared bin edges within each panel; densities normalize each class separately.",
        )

        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        for row, column in enumerate(("BounceRates", "ExitRates")):
            for c in (0, 1):
                values = X.loc[y.eq(c), column].to_numpy(dtype=float)
                cells = histograms[
                    histograms.feature.eq(column)
                    & histograms.view.eq("raw")
                    & histograms.Revenue.eq(c)
                ]
                axes[row, 0].stairs(
                    cells.density,
                    np.r_[cells.left.to_numpy(), cells.right.iloc[-1]],
                    color=COLORS[c],
                    label=LABELS[c],
                    linewidth=1.7,
                )
                ecdf(axes[row, 1], values, LABELS[c], COLORS[c])
            axes[row, 0].set(
                title=f"{human(column)} · distribution",
                xlabel="Raw fraction",
                ylabel="Within-class density",
            )
            axes[row, 1].set(
                title=f"{human(column)} · cumulative distribution",
                xlabel="Raw fraction",
                ylabel="Cumulative share",
                ylim=(0, 1.02),
            )
            for ax in axes[row]:
                ax.legend(fontsize=9)
        finish(
            fig,
            directory,
            "04_train_bounce_exit",
            "Bounce and exit rates describe different session behavior",
            n,
        )

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
        zero_rates, zero_labels = [], []
        for c in (0, 1):
            values = X.loc[y.eq(c), "PageValues"].to_numpy(dtype=float)
            zero_rates.append(float(np.mean(values == 0)))
            zero_labels.append(f"{np.sum(values == 0):,}/{len(values):,}")
            positive = values[values > 0]
            ecdf(axes[1], positive, LABELS[c], COLORS[c])
            ecdf(axes[2], np.log1p(positive), LABELS[c], COLORS[c])
        bars = axes[0].bar(
            [LABELS[c] for c in (0, 1)], np.asarray(zero_rates) * 100, color=[BLUE, ORANGE]
        )
        axes[0].bar_label(
            bars,
            labels=[f"{r:.1%}\n{label}" for r, label in zip(zero_rates, zero_labels, strict=True)],
            padding=5,
            fontsize=10,
        )
        axes[0].set(title="Zero page values", ylabel="Within-class sessions (%)", ylim=(0, 115))
        for ax, view in zip(
            axes[1:], ("Positive page value", "log1p(positive page value)"), strict=True
        ):
            ax.set(
                title="Positive values only", xlabel=view, ylabel="Cumulative share", ylim=(0, 1.02)
            )
            ax.legend(fontsize=9, loc="lower right")
        finish(
            fig,
            directory,
            "05_train_pagevalues",
            "Page values: zero mass and conditional distributions",
            n,
            "Timing unresolved; association establishes neither leakage nor causality.",
        )

        fig, axes = plt.subplots(
            2, 2, figsize=(13, 9), layout="constrained", gridspec_kw={"height_ratios": [3, 1]}
        )
        for row, column in enumerate(("Month", "Weekend")):
            frequency_bars(axes[row, 0], categories, column)
            rate_bars(axes[row, 1], categories, column)
        finish(
            fig,
            directory,
            "06_train_calendar",
            "Calendar categories: support and observed purchase rates",
            n,
            "Observed months only, in chronological order; labels are purchases/sessions.",
        )

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
        frequency_bars(axes[0], categories, "VisitorType")
        rate_bars(axes[1], categories, "VisitorType")
        finish(
            fig,
            directory,
            "07_train_visitors",
            "Visitor categories differ in support and observed outcomes",
            n,
            "Descriptive rates only; † marks fewer than 30 sessions.",
        )

        fig, axes = plt.subplots(2, 2, figsize=(14, 12), layout="constrained")
        for column, ax in zip(
            ("TrafficType", "Browser", "OperatingSystems", "Region"), axes.flat, strict=True
        ):
            rate_bars(ax, categories, column)
        finish(
            fig,
            directory,
            "08_train_category_rates",
            "Nominal categories: purchase rates with explicit support",
            n,
            "Labels: purchases/sessions. Gray and † mark n < 30; tiny groups are inconclusive.",
        )

        from matplotlib.colors import LinearSegmentedColormap

        matrix = tables["numeric_spearman"]
        fig, ax = plt.subplots(figsize=(12, 10), layout="constrained")
        cmap = LinearSegmentedColormap.from_list("academic_diverging", [BLUE, "#F8FAFC", ORANGE])
        edges = np.arange(len(matrix) + 1) - 0.5
        image = ax.pcolormesh(
            edges,
            edges,
            matrix.to_numpy(),
            cmap=cmap,
            vmin=-1,
            vmax=1,
            shading="flat",
            rasterized=False,
        )
        ax.set(xlim=(-0.5, len(matrix) - 0.5), ylim=(len(matrix) - 0.5, -0.5), aspect="equal")
        labels = [human(c) for c in matrix.columns]
        ax.set_xticks(range(len(labels)), labels, rotation=50, ha="right", fontsize=9)
        ax.set_yticks(range(len(labels)), labels, fontsize=9)
        ax.grid(False)
        for i in range(len(labels)):
            for j in range(len(labels)):
                value = matrix.iloc[i, j]
                if pd.notna(value):
                    ax.text(
                        j,
                        i,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if abs(value) > 0.75 else "#1E293B",
                    )
        fig.colorbar(image, ax=ax, shrink=0.75, label="Spearman rank correlation")
        finish(
            fig,
            directory,
            "09_train_numeric_associations",
            "Monotonic associations among numerical predictors",
            n,
            "Nominal identifiers and Revenue excluded. Correlation does not imply causality.",
        )

        pairs = [
            ("ProductRelated", "ProductRelated_Duration"),
            ("Administrative", "Administrative_Duration"),
            ("Informational", "Informational_Duration"),
            ("BounceRates", "ExitRates"),
        ]
        fig, axes = plt.subplots(2, 2, figsize=(13, 10), layout="constrained")
        cells = []
        for (a, b), ax in zip(pairs, axes.flat, strict=True):
            log = a not in ("BounceRates", "ExitRates")
            x, z = X[a].to_numpy(dtype=float), X[b].to_numpy(dtype=float)
            if log:
                x, z = np.log1p(x), np.log1p(z)
            collection = ax.hexbin(
                x, z, gridsize=30, mincnt=1, bins="log", cmap="Blues", linewidths=0
            )
            ax.set(
                title=f"{human(a)} and {human(b)}",
                xlabel=f"log1p({human(a)})" if log else human(a),
                ylabel=f"log1p({human(b)})" if log else human(b),
            )
            fig.colorbar(
                collection, ax=ax, label="Sessions per hexagon · log color scale", shrink=0.85
            )
            for (xcenter, ycenter), count in zip(
                collection.get_offsets(), collection.get_array(), strict=True
            ):
                cells.append(
                    {
                        "x_feature": a,
                        "y_feature": b,
                        "display": "log1p" if log else "raw",
                        "x_center": float(xcenter),
                        "y_center": float(ycenter),
                        "sessions": int(count),
                    }
                )
        finish(
            fig,
            directory,
            "10_train_behavior_pairs",
            "Activity and duration relationships in training sessions",
            n,
            "log1p axes are display-only; all observations contribute to hexagon counts.",
        )
    return pd.DataFrame(cells)
