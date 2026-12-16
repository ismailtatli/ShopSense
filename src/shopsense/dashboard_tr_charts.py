"Turkish views of already-frozen aggregates and empirical points, without new analyses."

from __future__ import annotations

import altair as alt
import pandas as pd

from shopsense.dashboard_artifacts import EDA_DIR, Artifacts, Results
from shopsense.dashboard_design import PALETTE
from shopsense.dashboard_tr import (
    FAMILY_TR,
    FEATURE_TR,
    METRIC_SHORT,
    MONTH_TR,
    category,
    integer,
    metric_value,
    number,
    percent,
)
from shopsense.schema import DataError

DECIMAL = "replace(replace(replace(format(datum.value, ',.1f'), /,/g, '§'), '.', ','), /§/g, '.')"
PERCENT = "'%' + replace(format(datum.value * 100, '.0f'), '.', ',')"
COUNT = "replace(format(datum.value, ',.0f'), /,/g, '.')"


def style(chart):
    return (
        chart.configure(background="#FFFFFF", font="sans-serif")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelFontSize=14,
            titleFontSize=14,
            labelColor="#34465D",
            titleColor="#263D56",
            domain=False,
            gridColor="#E1E7EE",
            titlePadding=10,
        )
        .configure_legend(labelFontSize=14, titleFontSize=14, labelColor="#34465D")
    )


def overview(results: Results):
    rows = sorted(
        (r for r in results.metrics if r["feature_set"] == "full"),
        key=lambda r: -r["average_precision"],
    )
    data = pd.DataFrame(
        [
            {
                "Model": FAMILY_TR[r["family"]],
                "AP": r["average_precision"],
                "Etiket": number(r["average_precision"]),
                "Tür": r["family"],
                "model_id": r["model_id"],
            }
            for r in rows
        ]
    )
    base = alt.Chart(data).encode(
        y=alt.Y("Model:N", sort=data.Model.tolist(), title=None, axis=alt.Axis(labelLimit=0)),
        x=alt.X(
            "AP:Q",
            title="Ortalama Kesinlik (AP) · yüksek daha iyi",
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(labelExpr=DECIMAL, tickCount=6),
        ),
        tooltip=["Model:N", alt.Tooltip("Etiket:N", title="Ortalama kesinlik")],
    )
    color = alt.condition(
        alt.datum.Tür == "forest", alt.value(PALETTE["forest"]), alt.value("#64788D")
    )
    rails = base.mark_bar(size=4).encode(color=color)
    dots = base.mark_point(filled=True, size=160, stroke="white", strokeWidth=2).encode(color=color)
    labels = base.mark_text(
        dx=13, align="left", fontSize=15, fontWeight=600, color="#19344B"
    ).encode(text="Etiket:N")
    return style((rails + dots + labels).properties(height=235))


def arena(results, mode, metric, *, family="all", evidence="Birlikte"):
    if (
        mode not in ("full", "without_PageValues", "all")
        or metric not in METRIC_SHORT
        or family not in ("all", *PALETTE)
        or evidence not in ("Birlikte", "Geliştirme ÇD", "Bağımsız test")
    ):
        raise DataError("Bilinmeyen model görünümü")
    rows = []
    for r, v in zip(results.metrics, results.cv, strict=True):
        if (mode != "all" and r["feature_set"] != mode) or (
            family != "all" and r["family"] != family
        ):
            continue
        name = (
            FAMILY_TR[r["family"]]
            + " · "
            + ("Tam" if r["feature_set"] == "full" else "Sayfa değeri yok")
        )
        for label, value in [
            ("Geliştirme ÇD", v[f"cv_mean_{metric}"]),
            ("Bağımsız test", r[metric]),
        ]:
            if evidence == "Birlikte" or evidence == label:
                rows.append(
                    {
                        "Yapılandırma": name,
                        "Ölçüm": label,
                        "Değer": value,
                        "Gösterim": metric_value(metric, value),
                    }
                )
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(
        y=alt.Y(
            "Yapılandırma:N",
            sort=df.Yapılandırma.unique().tolist(),
            title=None,
            axis=alt.Axis(labelLimit=230),
        ),
        x=alt.X(
            "Değer:Q",
            title=METRIC_SHORT[metric],
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(
                labelExpr=PERCENT if metric in ("accuracy", "precision", "recall") else DECIMAL,
                tickCount=6,
            ),
        ),
    )
    lines = base.mark_line(color="#C1CDDA", strokeWidth=3).encode(detail="Yapılandırma:N")
    dots = base.mark_point(filled=True, size=100).encode(
        color=alt.Color(
            "Ölçüm:N",
            scale=alt.Scale(
                domain=["Geliştirme ÇD", "Bağımsız test"], range=["#516579", "#007D74"]
            ),
            legend=alt.Legend(title=None, orient="bottom"),
        ),
        tooltip=[
            "Yapılandırma:N",
            "Ölçüm:N",
            alt.Tooltip("Gösterim:N", title=METRIC_SHORT[metric]),
        ],
    )
    return style((lines + dots).properties(height=max(235, len(df.Yapılandırma.unique()) * 34)))


def curves(records, results, mode, kind, *, emphasis="all"):
    if (
        kind not in ("roc", "pr")
        or mode not in ("full", "without_PageValues")
        or emphasis not in ("all", *PALETTE)
    ):
        raise DataError("Bilinmeyen eğri görünümü")
    selected = {r["model_id"]: r for r in results.metrics if r["feature_set"] == mode}
    metric = "roc_auc" if kind == "roc" else "average_precision"
    labels = {k: FAMILY_TR[r["family"]] + " · " + number(r[metric]) for k, r in selected.items()}
    x, y = ("fpr", "tpr") if kind == "roc" else ("recall", "precision")
    xt, yt = ("Yanlış pozitif oranı", "Duyarlılık") if kind == "roc" else ("Duyarlılık", "Kesinlik")
    data = [
        {**p, "Model": labels[p["model_id"]], "Yatay": number(p[x]), "Dikey": number(p[y])}
        for p in records
        if p["model_id"] in selected
    ]
    focus = alt.selection_point(fields=["Model"], bind="legend")
    line = (
        alt.Chart(alt.InlineData(values=data))
        .mark_line(strokeWidth=2.5, interpolate="linear" if kind == "roc" else "step-after")
        .encode(
            x=alt.X(
                f"{x}:Q",
                title=xt,
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(labelExpr=DECIMAL, tickCount=6),
            ),
            y=alt.Y(
                f"{y}:Q",
                title=yt,
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(labelExpr=DECIMAL, tickCount=6),
            ),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(
                    domain=list(labels.values()),
                    range=[PALETTE[r["family"]] for r in selected.values()],
                ),
                legend=alt.Legend(
                    orient="bottom",
                    columns=2,
                    title="Model · ROC-AUC" if kind == "roc" else "Model · Ortalama kesinlik",
                ),
            ),
            order="point:Q",
            opacity=alt.condition(
                focus
                if emphasis == "all"
                else alt.datum.Model
                == next(labels[k] for k, r in selected.items() if r["family"] == emphasis),
                alt.value(1),
                alt.value(0.14),
            ),
            tooltip=["Model:N", alt.Tooltip("Yatay:N", title=xt), alt.Tooltip("Dikey:N", title=yt)],
        )
        .add_params(focus)
    )
    ref = (
        alt.Chart(
            pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0] if kind == "roc" else [382 / 2466] * 2})
        )
        .mark_line(strokeDash=[5, 5], color="#8B9AAB")
        .encode(
            x=alt.X("x:Q", title=xt, axis=alt.Axis(labelExpr=DECIMAL, tickCount=6)),
            y=alt.Y("y:Q", title=yt, axis=alt.Axis(labelExpr=DECIMAL, tickCount=6)),
        )
    )
    return style((ref + line).properties(height=380))


def confusion(row):
    data = pd.DataFrame(
        [
            {"Gerçek": a, "Tahmin": b, "Adet": row[k], "Gösterim": integer(row[k]), "Sonuç": label}
            for a, b, k, label in [
                ("Satın alma yok", "Satın alma yok", "tn", "Doğru negatif (TN)"),
                ("Satın alma yok", "Satın alma", "fp", "Yanlış pozitif (FP)"),
                ("Satın alma", "Satın alma yok", "fn", "Yanlış negatif (FN)"),
                ("Satın alma", "Satın alma", "tp", "Doğru pozitif (TP)"),
            ]
        ]
    )
    base = alt.Chart(data).encode(
        x=alt.X(
            "Tahmin:N",
            sort=["Satın alma yok", "Satın alma"],
            title="Modelin kararı",
            axis=alt.Axis(labelAngle=0),
        ),
        y=alt.Y("Gerçek:N", sort=["Satın alma yok", "Satın alma"], title="Gerçek sonuç"),
    )
    blocks = base.mark_rect(stroke="white", strokeWidth=5, cornerRadius=5).encode(
        color=alt.Color(
            "Adet:Q", scale=alt.Scale(domain=[0, 2466], range=["#ECF2F6", "#096C65"]), legend=None
        ),
        tooltip=["Gerçek:N", "Tahmin:N", "Sonuç:N", "Gösterim:N"],
    )
    labels = base.mark_text(fontSize=30, fontWeight="bold").encode(
        text="Gösterim:N",
        color=alt.condition(alt.datum.Adet > 1200, alt.value("white"), alt.value("#18324C")),
    )
    return style((blocks + labels).properties(height=270))


def sensitivity(results):
    rows = []
    for r in results.metrics:
        if r["family"] == "dummy":
            continue
        rows.append(
            {
                "Model": FAMILY_TR[r["family"]],
                "Özellikler": "Tam" if r["feature_set"] == "full" else "PageValues olmadan",
                "AP": r["average_precision"],
                "Değer": number(r["average_precision"]),
            }
        )
    return style(
        alt.Chart(pd.DataFrame(rows))
        .mark_bar(cornerRadiusEnd=2)
        .encode(
            y=alt.Y("Model:N", title=None, sort=list(FAMILY_TR.values())),
            yOffset="Özellikler:N",
            x=alt.X(
                "AP:Q",
                title="Ortalama kesinlik",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(labelExpr=DECIMAL, tickCount=6),
            ),
            color=alt.Color(
                "Özellikler:N",
                scale=alt.Scale(domain=["Tam", "PageValues olmadan"], range=["#087F75", "#BB8536"]),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=["Model:N", "Özellikler:N", "Değer:N"],
        )
        .properties(height=290)
    )


def eda(store: Artifacts, view: str, feature: str, *, target="all", minimum=0):
    if view == "Class distribution":
        df = store.table(f"{EDA_DIR}/tables/class_balance.csv")
        df["Sonuç"] = df.Revenue.map({0: "Satın alma yok", 1: "Satın alma"})
        df["Adet"] = df.sessions.map(integer)
        chart = (
            alt.Chart(df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Sonuç:N", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y(
                    "sessions:Q", title="Eğitim oturumu sayısı", axis=alt.Axis(labelExpr=COUNT)
                ),
                color=alt.Color(
                    "Sonuç:N",
                    scale=alt.Scale(
                        domain=["Satın alma yok", "Satın alma"], range=["#5E7897", "#087F75"]
                    ),
                    legend=None,
                ),
                tooltip=["Sonuç:N", alt.Tooltip("Adet:N", title="Oturum")],
            )
        )
    elif view in ["Calendar", "Visitors", "Categorical associations"]:
        df = store.table(f"{EDA_DIR}/tables/categorical_rates.csv")
        df = df[df.feature.eq(feature) & df.sessions.ge(minimum)].copy()
        df["Kategori"] = [category(feature, v) for v in df.category]
        df["Oran"] = df.purchase_rate.map(percent)
        df["Oturum"] = df.sessions.map(integer)
        chart = (
            alt.Chart(df)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X(
                    "Kategori:N",
                    title=FEATURE_TR[feature],
                    sort=list(MONTH_TR.values()) if feature == "Month" else None,
                    axis=alt.Axis(labelAngle=-25),
                ),
                y=alt.Y(
                    "purchase_rate:Q",
                    title="Eğitim verisinde satın alma oranı",
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(labelExpr=DECIMAL, tickCount=6),
                ),
                color=alt.condition(
                    alt.datum.small_support, alt.value("#9AA7B5"), alt.value("#087F75")
                ),
                tooltip=["Kategori:N", "Oran:N", "Oturum:N"],
            )
        )
    elif view == "Numeric associations":
        df = (
            store.table(f"{EDA_DIR}/tables/numeric_spearman.csv")
            .rename(columns={"Unnamed: 0": "Özellik"})
            .melt(id_vars="Özellik", var_name="Diğer", value_name="Bağıntı")
        )
        df["Özellik"] = df["Özellik"].map(FEATURE_TR)
        df["Diğer"] = df["Diğer"].map(FEATURE_TR)
        df["Değer"] = df["Bağıntı"].map(number)
        chart = (
            alt.Chart(df)
            .mark_rect()
            .encode(
                x=alt.X("Özellik:N", title=None, axis=alt.Axis(labelAngle=-45, labelLimit=170)),
                y=alt.Y("Diğer:N", title=None),
                color=alt.Color(
                    "Bağıntı:Q",
                    scale=alt.Scale(
                        domain=[-1, 0, 1],
                        range=["#A86B1D", "#F3F6F8", "#007D74"],
                        interpolate="rgb",
                    ),
                    legend=alt.Legend(
                        title="Spearman bağıntısı",
                        orient="bottom",
                        values=[-1, 0, 1],
                        labelExpr=DECIMAL,
                        gradientLength=180,
                    ),
                ),
                tooltip=["Özellik:N", "Diğer:N", "Değer:N"],
            )
        )
    elif view == "Behavior pairs":
        df = store.table(f"{EDA_DIR}/tables/behavior_hexagons.csv")
        pair = df[["x_feature", "y_feature"]].drop_duplicates().iloc[0]
        df = df[df.x_feature.eq(pair.x_feature) & df.y_feature.eq(pair.y_feature)].copy()
        df["Oturum"] = df.sessions.map(integer)
        chart = (
            alt.Chart(df)
            .mark_circle(color="#087F75", opacity=0.65)
            .encode(
                x=alt.X(
                    "x_center:Q",
                    title=FEATURE_TR[pair.x_feature] + " · ln(1+x)",
                    axis=alt.Axis(labelExpr=DECIMAL, tickCount=6),
                ),
                y=alt.Y(
                    "y_center:Q",
                    title=FEATURE_TR[pair.y_feature] + " · ln(1+x)",
                    axis=alt.Axis(labelExpr=DECIMAL, tickCount=6),
                ),
                size=alt.Size("sessions:Q", legend=None),
                tooltip=["Oturum:N"],
            )
        )
    else:
        df = store.table(f"{EDA_DIR}/tables/numeric_histograms.csv")
        df = df[df.feature.eq(feature) & df["view"].eq("raw")].copy()
        if target != "all":
            df = df[df.Revenue.eq(int(target))]
        df["Sonuç"] = df.Revenue.map({0: "Satın alma yok", 1: "Satın alma"})
        df["Oturum"] = df.sessions.map(integer)
        df["Alt"] = df.left.map(number)
        df["Üst"] = df.right.map(number)
        chart = (
            alt.Chart(df)
            .mark_bar(opacity=0.6)
            .encode(
                x=alt.X(
                    "left:Q",
                    bin="binned",
                    title=FEATURE_TR[feature],
                    axis=alt.Axis(labelExpr=DECIMAL, tickCount=6),
                ),
                x2="right:Q",
                y=alt.Y(
                    "sessions:Q",
                    stack=None,
                    title="Eğitim oturumu sayısı",
                    axis=alt.Axis(labelExpr=COUNT),
                ),
                color=alt.Color(
                    "Sonuç:N",
                    scale=alt.Scale(
                        domain=["Satın alma yok", "Satın alma"], range=["#5E7897", "#087F75"]
                    ),
                    legend=alt.Legend(title=None, orient="bottom"),
                ),
                tooltip=[
                    "Sonuç:N",
                    "Oturum:N",
                    alt.Tooltip("Alt:N", title="Alt sınır"),
                    alt.Tooltip("Üst:N", title="Üst sınır"),
                ],
            )
        )
    return style(chart.properties(height=340))


def balance(store):
    df = store.table(f"{EDA_DIR}/tables/class_balance.csv")
    df["Sonuç"] = df.Revenue.map({0: "Satın alma yok", 1: "Satın alma"})
    df["Oturum"] = df.sessions.map(integer)
    df["Pay"] = df.fraction.map(percent)
    position = {
        "x": alt.value(alt.ExprRef(expr="width / 2")),
        "y": alt.value(alt.ExprRef(expr="height / 2")),
    }
    ring = (
        alt.Chart(df)
        .mark_arc(innerRadius=70, outerRadius=106, stroke="white", strokeWidth=3)
        .encode(
            **position,
            theta=alt.Theta("sessions:Q", stack=True),
            color=alt.Color(
                "Sonuç:N",
                scale=alt.Scale(
                    domain=["Satın alma yok", "Satın alma"], range=["#516579", "#007D74"]
                ),
                legend=alt.Legend(title=None, orient="bottom", direction="horizontal", offset=16),
            ),
            tooltip=["Sonuç:N", "Oturum:N", "Pay:N"],
        )
    )
    center = (
        alt.Chart(pd.DataFrame({"Sayı": [integer(df.sessions.sum())]}))
        .mark_text(
            fontSize=29, fontWeight=700, color="#102A43", align="center", baseline="middle", dy=-9
        )
        .encode(**position, text="Sayı:N")
    )
    label = (
        alt.Chart(pd.DataFrame({"Etiket": ["eğitim oturumu"]}))
        .mark_text(fontSize=14, color="#516579", align="center", baseline="middle", dy=17)
        .encode(**position, text="Etiket:N")
    )
    # Balance the bottom legend with matching headroom; keep the plot center shared.
    return style(
        (ring + center + label).properties(
            height=340, padding={"left": 16, "right": 16, "top": 43, "bottom": 12}
        )
    )


def tradeoff(results, mode, *, family="all"):
    rows = [
        {
            "Model": FAMILY_TR[r["family"]],
            "Kapsam": "Tam 17" if r["feature_set"] == "full" else "Eksiltilmiş 16",
            "Kesinlik": r["precision"],
            "Duyarlılık": r["recall"],
            "Kesinlik gösterimi": percent(r["precision"]),
            "Duyarlılık gösterimi": percent(r["recall"]),
            "model_id": r["model_id"],
        }
        for r in results.metrics
        if (mode == "all" or r["feature_set"] == mode)
        and (family == "all" or r["family"] == family)
    ]
    chart = (
        alt.Chart(pd.DataFrame(rows))
        .mark_point(size=160, filled=True, stroke="white", strokeWidth=1)
        .encode(
            x=alt.X(
                "Duyarlılık:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(labelExpr=DECIMAL, tickCount=6),
            ),
            y=alt.Y(
                "Kesinlik:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(labelExpr=DECIMAL, tickCount=6),
            ),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(domain=list(FAMILY_TR.values()), range=list(PALETTE.values())),
                legend=alt.Legend(orient="bottom", title=None, columns=3),
            ),
            shape=alt.Shape(
                "Kapsam:N",
                scale=alt.Scale(domain=["Tam 17", "Eksiltilmiş 16"], range=["circle", "diamond"]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["Model:N", "Kapsam:N", "Kesinlik gösterimi:N", "Duyarlılık gösterimi:N"],
        )
    )
    return style(chart.properties(height=250))


def native_scores(outputs):
    kinds = {p.score_kind for p in outputs}
    if len(kinds) != 1:
        raise DataError("Farklı skor türleri aynı grafikte karşılaştırılamaz")
    margin = next(iter(kinds)) == "decision_margin"
    rows = [
        {
            "Model": FAMILY_TR[p.family],
            "Skor": p.score,
            "Kapsam": "Tam 17" if p.feature_set == "full" else "Eksiltilmiş 16",
            "Değer": number(p.score, 6, signed=margin),
        }
        for p in outputs
    ]
    scale = alt.Scale(zero=True) if margin else alt.Scale(domain=[0, 1])
    chart = (
        alt.Chart(pd.DataFrame(rows))
        .mark_point(filled=True, size=130)
        .encode(
            y=alt.Y("Model:N", sort=list(FAMILY_TR.values()), title=None),
            x=alt.X(
                "Skor:Q",
                scale=scale,
                title="İşaretli SVC marjı · olasılık değil"
                if margin
                else "Kalibre edilmemiş model skoru",
                axis=alt.Axis(labelExpr=DECIMAL, tickCount=6),
            ),
            color=alt.Color(
                "Kapsam:N",
                scale=alt.Scale(domain=["Tam 17", "Eksiltilmiş 16"], range=["#007D74", "#19344B"]),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            shape=alt.Shape("Kapsam:N", legend=None),
            tooltip=["Model:N", "Kapsam:N", "Değer:N"],
        )
    )
    return style(chart.properties(height=110 if margin else 235))


def ab_scores(a, b):
    from shopsense.dashboard_scenario_views import score_difference

    score_difference(a, b)
    margin = a.score_kind == "decision_margin"
    df = pd.DataFrame(
        [
            {
                "Senaryo": "Senaryo " + name,
                "Skor": p.score,
                "Karar": "Satın alma" if p.predicted_class else "Satın alma yok",
                "Değer": number(p.score, 6, signed=margin),
            }
            for name, p in [("A", a), ("B", b)]
        ]
    )
    base = alt.Chart(df).encode(
        x=alt.X(
            "Skor:Q",
            scale=alt.Scale(zero=True) if margin else alt.Scale(domain=[0, 1]),
            title="Aynı modelin işaretli marjı"
            if margin
            else "Aynı modelin kalibre edilmemiş skoru",
            axis=alt.Axis(labelExpr=DECIMAL, tickCount=6),
        ),
        y=alt.Y("Senaryo:N", sort=["Senaryo A", "Senaryo B"], title=None),
        tooltip=["Senaryo:N", "Karar:N", "Değer:N"],
    )
    points = base.mark_point(filled=True, size=160, color="#007D74")
    midpoint = (min(0, a.score, b.score) + max(0, a.score, b.score)) / 2 if margin else 0.5
    text = base.mark_text(
        dx=alt.ExprRef(expr=f"datum.Skor > {midpoint} ? -12 : 12"),
        align=alt.ExprRef(expr=f"datum.Skor > {midpoint} ? 'right' : 'left'"),
        fontSize=14,
        color="#19344B",
    ).encode(text="Değer:N")
    return style((points + text).properties(height=115))
