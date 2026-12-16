"""Final presentation adapters; source charts and numerical data remain unchanged."""

import re
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from shopsense import dashboard_components as ui
from shopsense.dashboard_design import PALETTE
from shopsense.dashboard_page_common import HELP as BASE_HELP
from shopsense.dashboard_page_common import metric
from shopsense.dashboard_tr import FEATURE_TR, number
from shopsense.dashboard_tr_charts import DECIMAL, style

MODELS = {
    "tree": "Decision Tree",
    "svc": "SVM",
    "mlp": "MLP",
    "forest": "Random Forest",
    "dummy": "Dummy Classifier",
}
TARGETS = {0: "Alışveriş yapmadı", 1: "Alışveriş yaptı"}
LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "roc_auc": "ROC-AUC",
    "average_precision": "Average Precision",
    "mcc": "MCC",
    "specificity": "Specificity",
    "kappa": "Cohen's Kappa",
    "balanced_accuracy": "Balanced Accuracy",
}
TERMS = {
    "Ortalama kesinlik (AP)": "Average Precision",
    "Ortalama kesinlik": "Average Precision",
    "Doğruluk": "Accuracy",
    "Kesinlik": "Precision",
    "Duyarlılık": "Recall",
    "Özgüllük": "Specificity",
    "Karar Ağacı": "Decision Tree",
    "Dummy (temel)": "Dummy Classifier",
    "SVC": "SVM",
    "özellik önemi": "Feature Importance",
    "one-hot": "One-Hot Encoding",
    "çapraz doğrulama": "Cross-Validation",
    "Eğitim verisinde": "Training Set içinde",
    "eğitim verisinde": "Training Set içinde",
    "Doğru pozitif (TP)": "True Positive (TP)",
    "Yanlış pozitif (FP)": "False Positive (FP)",
    "Doğru negatif (TN)": "True Negative (TN)",
    "Yanlış negatif (FN)": "False Negative (FN)",
}


def terminology(text):
    for old, new in TERMS.items():
        text = text.replace(old, new)
    return re.sub(r"\bF1\b(?!-score)", "F1-score", text)


HELP = {k: terminology(v) for k, v in BASE_HELP.items()}


def text_table(rows, columns):
    numeric = {
        col
        for col in columns
        if rows and all(re.fullmatch(r"[%+−-]?[\d.,]+", str(row.get(col, ""))) for row in rows)
    }
    ui.html(
        '<div class="ss-tablewrap"><table class="ss-table ss-quality-table"><thead><tr>'
        + "".join(
            f'<th class="{"numeric" if c in numeric else "text"}">{escape(c)}</th>' for c in columns
        )
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>"
            + "".join(
                f'<td class="{"numeric" if c in numeric else "text"}">'
                f"{escape(str(row.get(c, '—')))}</td>"
                for c in columns
            )
            + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def feature_label(name):
    label = FEATURE_TR[name]
    return label if name in label else f"{label} ({name})"


def chart_spec(chart):
    labels = {
        "Satın alma yok": TARGETS[0],
        "Satın alma": TARGETS[1],
        "SVC": "SVM",
        "Dummy (temel)": "Dummy Classifier",
        "Karar Ağacı": "Decision Tree",
    }
    labels.update({FEATURE_TR[n]: feature_label(n) for n in FEATURE_TR})

    def translated(value):
        if isinstance(value, dict):
            result = {k: translated(v) for k, v in value.items()}
            if result.get("field") in ("Gerçek", "Tahmin"):
                axis = result.setdefault("axis", {})
                axis.update(labelExpr="split(datum.label, ' ')", labelLimit=0, labelLineHeight=16)
            return result
        if isinstance(value, list):
            return [translated(v) for v in value]
        if isinstance(value, str):
            return (
                terminology(labels.get(value, value))
                .replace("SVC ·", "SVM ·")
                .replace("Dummy (temel) ·", "Dummy Classifier ·")
            )
        return value

    return translated(chart.to_dict())


def show(chart):
    st.vega_lite_chart(spec=chart_spec(chart), width="stretch")


def heading(page, message, subtitle):
    ui.header(page, message, subtitle)


def table(rows, keys):
    data = pd.DataFrame(
        [{"Model": MODELS[r["family"]], **{LABELS[k]: r[k] for k in keys}} for r in rows]
    ).set_index("Model")

    def highlight(column):
        maximum = column.max()
        return [
            "background-color:#DDEFEA;color:#065E54;font-weight:bold"
            if abs(v - maximum) < 1e-12
            else ""
            for v in column
        ]

    compact = {"average_precision": "Average Precision", "mcc": "MCC"}
    styled = data.style.apply(highlight).format(
        {LABELS[k]: lambda v, key=k: metric(v, key) for k in keys}
    )
    st.dataframe(
        styled,
        width="stretch",
        height=248,
        column_config={
            LABELS[k]: st.column_config.NumberColumn(
                compact.get(k, LABELS[k]), help=HELP[k], width="medium"
            )
            for k in keys
        },
    )


def metric_bar(rows, key):
    data = pd.DataFrame(
        [
            {
                "Model": MODELS[r["family"]],
                "Değer": r[key],
                "Gösterim": metric(r[key], key),
                "Aile": r["family"],
            }
            for r in rows
        ]
    )
    plot = (
        alt.Chart(data)
        .mark_bar(size=22)
        .encode(
            y=alt.Y("Model:N", sort="-x", title=None, axis=alt.Axis(labelLimit=0)),
            x=alt.X(
                "Değer:Q",
                title=LABELS[key],
                axis=alt.Axis(labelExpr=DECIMAL),
                scale=alt.Scale(domain=[-1, 1] if key in ("mcc", "kappa") else [0, 1]),
            ),
            color=alt.Color(
                "Aile:N",
                legend=None,
                scale=alt.Scale(domain=list(PALETTE), range=list(PALETTE.values())),
            ),
            tooltip=["Model:N", "Gösterim:N"],
        )
    )
    show(style(plot.properties(height=220)))
    best = max(r[key] for r in rows)
    winners = ", ".join(MODELS[r["family"]] for r in rows if abs(r[key] - best) < 1e-12)
    st.caption(f"{LABELS[key]} için gözlenen en yüksek değer {metric(best, key)}: {winners}.")


def importance_chart(record):
    data = pd.DataFrame(
        [
            {
                "Özellik": feature_label(r["feature"]),
                "Önem": r["importance"],
                "Pay": number(r["importance"]),
            }
            for r in record["importance"]["original"]
        ]
    )
    plot = (
        alt.Chart(data)
        .mark_bar(color="#007D74")
        .encode(
            y=alt.Y("Özellik:N", title=None, sort="-x", axis=alt.Axis(labelLimit=220)),
            x=alt.X(
                "Önem:Q", title="Safsızlık azalmasındaki pay", axis=alt.Axis(labelExpr=DECIMAL)
            ),
            tooltip=["Özellik:N", "Pay:N"],
        )
    )
    show(style(plot.properties(height=350)))
    top = record["importance"]["original"][0]
    st.caption(
        f"En yüksek pay {feature_label(top['feature'])}: {number(top['importance'])}; "
        "one-hot sütunları özgün alana toplandı, bu nedensel etki değildir."
    )
