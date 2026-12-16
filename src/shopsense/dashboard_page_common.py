"""Shared Turkish primitives for eight independent pages."""

import altair as alt
import pandas as pd
import streamlit as st

from shopsense import dashboard_components as ui
from shopsense.dashboard_design import PALETTE
from shopsense.dashboard_presentation import load
from shopsense.dashboard_tr import FAMILY_TR, number, percent
from shopsense.dashboard_tr_charts import DECIMAL, style
from shopsense.schema import DataError

LABELS = {
    "accuracy": "Doğruluk",
    "precision": "Kesinlik",
    "recall": "Duyarlılık",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
    "average_precision": "Ortalama kesinlik (AP)",
    "mcc": "Matthews korelasyonu (MCC)",
    "specificity": "Özgüllük",
    "kappa": "Cohen kappa",
    "balanced_accuracy": "Dengeli doğruluk",
}
PERCENTAGES = {"accuracy", "precision", "recall", "specificity", "balanced_accuracy"}
HELP = {
    "accuracy": "2.466 oturum içindeki doğru kararların payı; çoğunluk sınıfından etkilenir.",
    "precision": "Satın alma denen oturumların gerçekten satın alan payı.",
    "recall": "382 gerçek satın almanın yakalanan payı.",
    "f1": "Satın alma sınıfında kesinlik ve duyarlılığın harmonik ortalaması.",
    "roc_auc": "Skor sıralamasının iki sınıfı ayırması; doğal karar eşiğinden bağımsızdır.",
    "average_precision": "Satın alma sınıfının sıralanmasını özetler; trapez PR alanı değildir.",
    "mcc": "Dört matris hücresini kullanan korelasyon; −1 ile 1 arasında.",
    "specificity": "2.084 gerçek satın almayan oturumun doğru tanınan payı.",
    "kappa": "Gözlenen doğruluğun marjinal dağılımlarla beklenen uyumun üzerindeki kısmı.",
    "balanced_accuracy": "Satın alma duyarlılığı ile satın almama özgüllüğünün eşit ortalaması.",
}


def metric(value, key):
    if value is None:
        return "Tanımsız"
    return percent(value) if key in PERCENTAGES else number(value)


def heading(title, description):
    ui.header("ShopSense · Karşılaştırmalı veri madenciliği", title, description)


def analysis(store):
    try:
        return load(store)
    except (DataError, OSError, ValueError, KeyError):
        st.warning("Türetilmiş sunum analizi bulunamadı veya doğrulanamadı. Sonuç uydurulmadı.")
        return None


def scoped(results, mode):
    return [row for row in results.metrics if row["feature_set"] == mode]


def scope_note(mode):
    st.caption(
        "Aynı 2.466 bağımsız test oturumu · "
        + (
            "17 özgün özellik"
            if mode == "full"
            else "16 özellik · PageValues hariç duyarlılık analizi"
        )
        + " · modelin doğal kararı · yeniden değerlendirme yapılmaz"
    )


def model_bar(rows, key):
    data = pd.DataFrame(
        [
            {
                "Model": FAMILY_TR[r["family"]],
                "Değer": r[key],
                "Gösterim": metric(r[key], key),
                "Aile": r["family"],
            }
            for r in rows
        ]
    )
    chart = (
        alt.Chart(data)
        .mark_bar(size=22)
        .encode(
            y=alt.Y("Model:N", sort="-x", title=None, axis=alt.Axis(labelLimit=160)),
            x=alt.X(
                "Değer:Q",
                title=LABELS[key],
                axis=alt.Axis(labelExpr=DECIMAL),
                scale=alt.Scale(domain=[-1, 1] if key in ("mcc", "kappa") else [0, 1]),
            ),
            color=alt.Color(
                "Aile:N",
                scale=alt.Scale(domain=list(PALETTE), range=list(PALETTE.values())),
                legend=None,
            ),
            tooltip=["Model:N", alt.Tooltip("Gösterim:N", title=LABELS[key])],
        )
    )
    st.altair_chart(style(chart.properties(height=220)), width="stretch", theme=None)


def boxplot(rows):
    base = alt.Chart(pd.DataFrame(rows)).encode(y=alt.Y("Durum:N", title=None, sort=None))
    whisker = base.mark_rule(color="#516579").encode(
        x=alt.X("low:Q", title="Değer", axis=alt.Axis(labelExpr=DECIMAL)), x2="high:Q"
    )
    box = base.mark_bar(size=22, color="#007D74", opacity=0.7).encode(
        x="q1:Q",
        x2="q3:Q",
        tooltip=["Durum:N", alt.Tooltip("Gösterim:N", title="Q1 / medyan / Q3")],
    )
    center = base.mark_tick(color="#102A43", thickness=3, size=25).encode(x="median:Q")
    extremes = base.mark_point(shape="diamond", color="#516579", size=45).encode(
        x="maximum:Q", tooltip=["Durum:N", alt.Tooltip("Üst:N", title="Korunan en büyük değer")]
    )
    st.altair_chart(
        style((whisker + box + center + extremes).properties(height=max(130, len(rows) * 55))),
        width="stretch",
        theme=None,
    )


def boxrow(summary, label):
    return summary | {
        "Durum": label,
        "Gösterim": " / ".join(number(summary[k]) for k in ("q1", "median", "q3")),
        "Üst": number(summary["maximum"]),
    }


def show_importance(record):
    if "importance" not in record:
        st.info("Bu model için ağaç tabanlı özellik önemi tanımlı değil; sonuç üretilmedi.")
        return
    from shopsense.dashboard_tr import FEATURE_TR

    rows = [
        {
            "Özellik": FEATURE_TR[r["feature"]],
            "Önem": r["importance"],
            "Pay": percent(r["importance"]),
        }
        for r in record["importance"]["original"]
    ]
    chart = (
        alt.Chart(pd.DataFrame(rows))
        .mark_bar(color="#007D74")
        .encode(
            y=alt.Y("Özellik:N", sort="-x", title=None, axis=alt.Axis(labelLimit=190)),
            x=alt.X(
                "Önem:Q", title="Safsızlık azalmasından gelen pay", axis=alt.Axis(labelExpr=DECIMAL)
            ),
            tooltip=["Özellik:N", "Pay:N"],
        )
    )
    st.altair_chart(style(chart.properties(height=360)), width="stretch", theme=None)
    ui.caption(
        "One-hot sütunları, öğrenilmiş dönüştürücünün kategori sırası "
        "üzerinden özgün değişkenlere toplandı. "
        "Önemler eğitimdeki bölünmelere aittir; yüksek kardinalite "
        "yanlılığı olabilir ve nedensellik göstermez."
    )
