"""Four-page, Turkish-explained, presentation-first dashboard over immutable ShopSense evidence.

Only reads checksum-verified study artifacts. No training, holdout predictions,
reselection, score calibration, or scientific file writes occur here.
"""

from __future__ import annotations

import json
import logging
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from shopsense.dashboard_artifacts import EDA_DIR, EVAL_DIR, Artifacts
from shopsense.dashboard_final_theme_en import CSS, MODEL_COLORS
from shopsense.dashboard_inference import predict
from shopsense.dashboard_presentation import load as load_presentation
from shopsense.dashboard_presentation import research_inputs
from shopsense.dashboard_schema import EXAMPLES, FIELDS, session_frame
from shopsense.schema import CATEGORICAL, NUMERIC, DataError

# The saved empirical ROC curves exceed Altair's default row cap. Keep all points.
alt.data_transformers.disable_max_rows()

MODEL_NAMES = {
    "tree": "Decision Tree (DT)",
    "svc": "Support Vector Machine (SVM)",
    "mlp": "Multi-Layer Perceptron (MLP)",
    "forest": "Random Forest (RF)",
    "dummy": "Dummy Classifier",
}
MAIN_MODELS = ("tree", "svc", "mlp", "forest")
ALL_MODELS = (*MAIN_MODELS, "dummy")
CLASS_NAMES = {0: "No Purchase", 1: "Purchase"}
METRICS = {
    "accuracy": ("Accuracy", "Tüm oturumlar içindeki doğru kararların payı."),
    "precision": (
        "Precision",
        "Purchase olarak tahmin edilenler içindeki gerçek satın almaların payı.",
    ),
    "recall": ("Recall", "Gerçek satın almaların ne kadarının yakalandığı."),
    "f1": ("F1-score", "Precision ve Recall değerlerinin harmonik ortalaması."),
    "roc_auc": ("ROC-AUC", "Threshold boyunca sınıfları ayırma ve sıralama gücü."),
    "average_precision": (
        "Average Precision (AP)",
        "Precision–Recall performansının sıralama temelli özeti.",
    ),
    "mcc": ("MCC", "Confusion Matrix hücrelerinin tamamını kullanan ilişki ölçüsü."),
    "specificity": ("Specificity", "Gerçek No Purchase oturumlarını doğru tanıma oranı."),
    "kappa": ("Cohen's Kappa", "Rastlantısal uyumun üzerindeki karar uyumu."),
    "balanced_accuracy": ("Balanced Accuracy", "Recall ve Specificity değerlerinin ortalaması."),
}
ALGORITHMS = {
    "tree": (
        "Decision Tree (DT)",
        (
            "Feature değerlerini ardışık Split işlemleriyle ayırır ve "
            "Leaf Nodes içinde bir Class kararı üretir. Decision Rules yapısı kolay "
            "izlenebilir; ancak derin bir ağaç Training örneklerinde Overfitting "
            "oluşturabilir. max_depth ve min_samples_leaf model karmaşıklığını "
            "sınırlar. Bu projede Standardization uygulanmaz."
        ),
    ),
    "svc": (
        "Support Vector Machine (SVM)",
        (
            "Class'ları ayıran Decision Boundary ile örnekler arasındaki "
            "Margin'i öğrenir. Kernel yaklaşımı Nonlinear ilişkileri temsil "
            "edebilir; C, hatalı Classification ile Margin arasındaki dengeyi "
            "etkiler. Bu projede Numerical Features için Standardization "
            "kullanılır. Inference çıktısındaki Decision Margin bir olasılık "
            "değildir."
        ),
    ),
    "mlp": (
        "Multi-Layer Perceptron (MLP)",
        (
            "Input Layer, Hidden Layers ve Output Layer üzerinden Nonlinear "
            "ilişkiler öğrenen bir Neural Network'tür. Training sırasında "
            "Backpropagation ile Weights güncellenir; Feature Scaling, "
            "Optimization sürecini etkiler. Bu projede Standardization "
            "uygulanır. Kayıtlı iteration bütçesine ulaşan modelin Optimization "
            "Status değeri görünürdür; bu durum yakınsama kanıtı sayılmaz."
        ),
    ),
    "forest": (
        "Random Forest (RF)",
        (
            "Bootstrap Sampling ve rastgele Feature Subsets ile birden fazla "
            "Decision Tree eğitir; sonuçları Ensemble içinde birleştirir. Tek "
            "bir ağaca göre Variance'ı azaltmayı amaçlar ve Nonlinear "
            "etkileşimleri temsil edebilir. Bu projede Standardization "
            "uygulanmaz. Impurity-based Feature Importance, modelin hangi "
            "Feature'ları kullandığını özetler; Causation göstermez."
        ),
    ),
}
COMPARISON_METRICS = ("average_precision", "accuracy", "precision", "recall", "f1", "roc_auc")
PERCENT_METRICS = {"accuracy", "precision", "recall", "specificity", "balanced_accuracy"}
FEATURE_GROUPS = {
    "Sayfa ziyaretleri": (
        "Administrative",
        "Administrative_Duration",
        "Informational",
        "Informational_Duration",
        "ProductRelated",
        "ProductRelated_Duration",
    ),
    "Davranış ölçüleri": ("BounceRates", "ExitRates", "PageValues"),
    "Ziyaret zamanı": ("Month", "SpecialDay", "Weekend"),
    "Ziyaretçi ve teknik bağlam": (
        "OperatingSystems",
        "Browser",
        "Region",
        "TrafficType",
        "VisitorType",
    ),
}
FEATURE_LABELS = {
    "Administrative": "İdari sayfa sayısı",
    "Administrative_Duration": "İdari sayfalarda süre",
    "Informational": "Bilgi sayfası sayısı",
    "Informational_Duration": "Bilgi sayfalarında süre",
    "ProductRelated": "Ürün sayfası sayısı",
    "ProductRelated_Duration": "Ürün sayfalarında süre",
    "BounceRates": "Hemen çıkma ölçüsü",
    "ExitRates": "Sayfadan çıkış ölçüsü",
    "PageValues": "Sayfa değeri özeti",
    "SpecialDay": "Özel güne yakınlık",
    "Month": "Ziyaret ayı",
    "OperatingSystems": "İşletim sistemi kodu",
    "Browser": "Tarayıcı kodu",
    "Region": "Bölge kodu",
    "TrafficType": "Trafik kaynağı kodu",
    "VisitorType": "Ziyaretçi türü",
    "Weekend": "Hafta sonu ziyareti",
}
FEATURE_HELP = {
    "Administrative": "Ziyaret edilen idari sayfaların adedi; tam sayı girilir.",
    "Administrative_Duration": (
        "İdari sayfalarda geçirilen süre; kaynak ölçüm birimini belirtmiyor."
    ),
    "Informational": "Ziyaret edilen bilgi sayfalarının adedi; tam sayı girilir.",
    "Informational_Duration": (
        "Bilgi sayfalarında geçirilen süre; kaynak ölçüm birimini belirtmiyor."
    ),
    "ProductRelated": (
        "Ziyaret edilen ürün sayfalarının adedi; aynı 17 Feature dört modele de verilir."
    ),
    "ProductRelated_Duration": (
        "Ürün sayfalarında geçirilen süre; kaynak ölçüm birimini belirtmiyor."
    ),
    "BounceRates": "Oturumdaki sayfaların hemen çıkma özeti; 0–1 aralığında bir oran.",
    "ExitRates": "Oturumdaki sayfaların çıkış özeti; 0–1 aralığında bir oran.",
    "PageValues": (
        "Dönüşümle ilişkili sayfa değeri özeti; birimi ve satın alma öncesi "
        "erişilebilirliği belirsiz."
    ),
    "SpecialDay": "Özel güne yakınlık; 0 uzaklığı, 1 en yüksek yakınlığı gösterir.",
    "Month": "Ziyaret ayı; Dataset içindeki özgün değerler korunur.",
    "OperatingSystems": "Nominal işletim sistemi kodu; sayısal büyüklük veya sıralama değildir.",
    "Browser": "Nominal tarayıcı kodu; sayısal büyüklük veya sıralama değildir.",
    "Region": "Nominal bölge kodu; kişi kimliği veya koordinat değildir.",
    "TrafficType": "Nominal trafik kaynağı kodu; sayısal uzaklık anlamına gelmez.",
    "VisitorType": "Yeni, geri dönen veya diğer ziyaretçi türü; bir kişi kimliği değildir.",
    "Weekend": "Ziyaretin hafta sonuna denk gelip gelmediği; True / False olarak saklanır.",
}
STEPS = (
    ("Dataset", "Araştırma sorusu ve Dataset"),
    ("Preparation", "Data Preprocessing ve veri ayrımı"),
    ("Models & Results", "Training, Evaluation ve yorum"),
    ("Live Demo", "Kayıtlı modellerle Inference"),
)


PAGE_LABELS = {
    "Dataset": "Dataset",
    "Preparation": "Hazırlık",
    "Models & Results": "Modeller ve Sonuçlar",
    "Live Demo": "Canlı Demo",
}


def html(content: str) -> None:
    st.markdown(content, unsafe_allow_html=True)


def count(value) -> str:
    return f"{int(value):,}".replace(",", ".")


def pct(value) -> str:
    return "%" + f"{100 * float(value):.2f}".replace(".", ",")


def dec(value, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}".replace(".", ",")


def metric_text(value, key: str) -> str:
    return pct(value) if key in PERCENT_METRICS else dec(value)


def heading(step: int, title: str, description: str) -> None:
    # The sidebar already identifies the current page; avoid repeated progress labels.
    st.title(title)
    html(f'<div class="ss-lead">{escape(description)}</div>')


def metrics(items: list[tuple[str, str, str]]) -> None:
    html(
        '<div class="ss-metrics">'
        + "".join(
            f'<div class="ss-metric"><div class="label">{escape(label)}</div>'
            f'<div class="value">{escape(value)}</div>'
            f'<div class="detail">{escape(detail)}</div></div>'
            for label, value, detail in items
        )
        + "</div>"
    )


def section(text: str) -> None:
    html(f'<div class="ss-section-title">{escape(text)}</div>')


def note(text: str, warning: bool = False) -> None:
    html(f'<div class="ss-note{" warning" if warning else ""}">{escape(text)}</div>')


def view(chart: alt.Chart) -> None:
    st.altair_chart(chart, width="stretch", theme=None)


def chart_style(chart):
    return (
        chart.configure_view(stroke=None)
        .configure_axis(
            labelColor="#607386",
            titleColor="#506477",
            domain=False,
            tickColor="#C8D5DA",
            gridColor="#EDF2F4",
            labelFontSize=12,
            titleFontSize=12,
        )
        .configure_legend(labelColor="#40566A", titleColor="#40566A", labelFontSize=12)
    )


def simple_table(rows, columns, *, highlights=None, primary=None, dummy=None):
    highlights = highlights or set()
    numeric = {
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "F1",
        "ROC-AUC",
        "AP",
        "MCC",
        "Specificity",
        "Cohen's Kappa",
        "Balanced Accuracy",
        "Score",
        "Support",
        "Median",
        "Maximum",
        "Missing cells",
        "IQR adayları",
        "Silinen",
        "Korunan Maximum",
    }
    head = "".join(
        f'<th scope="col" class="{"numeric" if c in numeric else "text"}">{escape(c)}</th>'
        for c in columns
    )
    body = ""
    for row in rows:
        row_name = row.get("Model")
        cls = "primary" if row_name == primary else "reference" if row_name == dummy else ""
        cells = "".join(
            (
                '<td class="'
                f"{('numeric' if key in numeric else 'text')}"
                f"{(' best' if (row_name, key) in highlights else '')}"
                '">'
                f"{escape(str(row.get(key, '—')))}"
                "</td>"
            )
            for key in columns
        )
        body += f'<tr class="{cls}">{cells}</tr>'
    html(
        '<div class="ss-table-wrap"><table class="ss-table"><thead><tr>'
        f"{head}"
        "</tr></thead><tbody>"
        f"{body}"
        "</tbody></table></div>"
    )


def model_rows(results) -> list[dict]:
    return [
        next(r for r in results.metrics if r["family"] == family and r["feature_set"] == "full")
        for family in ALL_MODELS
    ]


def evidence(store):
    return load_presentation(store)


def page_dataset(store, results):
    audit = store.document("artifacts/audit/summary.json")
    total = int(audit["rows"])
    yes = int(audit["target_counts"]["1"])
    no = int(audit["target_counts"]["0"])
    heading(
        1,
        "Bir ziyaret satın almayla sonuçlanır mı?",
        (
            "Revenue Target için Supervised Learning ile Binary Classification; "
            "geçmiş ziyaretlerden satın alma niyeti inceleniyor."
        ),
    )
    metrics(
        [
            ("Sessions", count(total), "UCI kaynak verisinin tamamı"),
            (
                "Attributes",
                count(audit["predictors"] + 1),
                f"{audit['predictors']} Input Features + Revenue Target",
            ),
            ("Purchase oranı", pct(yes / total), f"{count(yes)} / {count(total)} Sessions"),
        ]
    )
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.subheader("Class Imbalance · Purchase dağılımı")
        distribution = pd.DataFrame(
            [
                {"Class": CLASS_NAMES[0], "Sessions": no},
                {"Class": CLASS_NAMES[1], "Sessions": yes},
            ]
        )
        # Separate the legend from the chart to prevent Altair's responsive
        # canvas from clipping the arc or its labels at laptop widths.
        donut = (
            alt.Chart(distribution)
            .mark_arc(innerRadius=66, outerRadius=91)
            .encode(
                theta=alt.Theta("Sessions:Q"),
                color=alt.Color(
                    "Class:N",
                    scale=alt.Scale(
                        domain=[CLASS_NAMES[0], CLASS_NAMES[1]],
                        range=["#23455D", MODEL_COLORS["forest"]],
                    ),
                    legend=None,
                ),
                tooltip=["Class:N", alt.Tooltip("Sessions:Q", format=",d")],
            )
            .properties(height=236)
        )
        view(chart_style(donut))
        html(
            '<div class="ss-donut-legend" aria-label="Class distribution">'
            '<span><i class="ss-legend-dot no-purchase"></i>No Purchase (0)</span>'
            '<span><i class="ss-legend-dot purchase"></i>Purchase (1)</span>'
            "</div>"
        )
        st.caption(
            "Halka tüm UCI Sessions verisini gösterir. Purchase azınlık "
            "sınıftır; yüksek Accuracy tek başına başarı kanıtı değildir."
        )
    with right:
        st.subheader("Araştırma sorusu ve Target")
        st.caption(f"{len(NUMERIC)} Numerical Features · {len(CATEGORICAL)} Categorical Features")
        note(
            "Target: Revenue → Purchase (1) veya No Purchase (0). Amaç oturum "
            "sonucunu tahmin etmektir; satış tutarı tahmin edilmez."
        )
        st.markdown("**Dataset**  ·  UCI Online Shoppers Purchasing Intention (2018)")
        st.markdown(
            "**Kaynak**  ·  [UCI dataset 468 / DOI: "
            "10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q)"
        )
        st.markdown(
            "**Gizlilik**  ·  Doğrudan kişi kimliği bulunmuyor; davranışsal "
            "profilleme ve dolaylı tanımlayıcılar yine de dikkate alınmalı."
        )
        st.caption(
            "Dataset tarihseldir; gelecekteki başarıyı veya Feature değerlerinin "
            "gerçek zamanda erişilebilirliğini tek başına kanıtlamaz."
        )
    st.caption(
        "Session bir ziyaret oturumudur. Attribute, Dataset içindeki sütunu "
        "ifade eder; Input Features model girdileri, Revenue ise öğrenilen "
        "Target'tır. Classification iki Class arasında karar verir; satış "
        "tutarı veya müşteri kimliği tahmin edilmez."
    )
    section("17 Input Feature · içerik grupları")
    detail = {
        "Sayfa ziyaretleri": (
            "İdari, bilgi ve ürün sayfalarının ziyaret adetleri ile bu "
            "sayfalarda geçirilen süreler."
        ),
        "Davranış ölçüleri": (
            "Hemen çıkma, sayfadan çıkış ve dönüşümle ilişkili sayfa değeri ölçüleri."
        ),
        "Ziyaret zamanı": "Ay, hafta sonu ve özel güne yakınlık.",
        "Ziyaretçi ve teknik bağlam": (
            "Ziyaretçi türü; tarayıcı, işletim sistemi, bölge ve trafik kaynağı kodları."
        ),
    }
    html(
        '<div class="ss-feature-grid">'
        + "".join(
            (
                '<div class="ss-feature"><b>'
                f"{escape(name)}"
                " · "
                f"{len(fields)}"
                "</b><span>"
                f"{escape(detail[name])}"
                "</span></div>"
            )
            for name, fields in FEATURE_GROUPS.items()
        )
        + "</div>"
    )
    with st.expander("Data Dictionary ve Training Set keşfi"):
        dictionary = [
            {
                "Feature": f.name,
                "Tür": "Categorical" if f.name in CATEGORICAL else "Numerical",
                "Anlamı": FEATURE_HELP[f.name],
            }
            for f in FIELDS
        ]
        st.dataframe(pd.DataFrame(dictionary), hide_index=True, width="stretch")
        st.caption(
            f"{len(NUMERIC)}"
            " Numerical Features + "
            f"{len(CATEGORICAL)}"
            " Categorical Features. Duration ve PageValues için ölçüm birimi "
            "kaynakta belirtilmiyor. Kodlanmış işletim sistemi, tarayıcı, bölge "
            "ve trafik kodları Categorical olarak ele alınır."
        )
        st.subheader("Month bazında Purchase Rate · Training Set")
        rates = store.table(f"{EDA_DIR}/tables/categorical_rates.csv")
        months = rates.loc[rates["feature"].eq("Month")].copy()
        axis_order = [
            "Jan",
            "Feb",
            "Mar",
            "Apr",
            "May",
            "June",
            "Jul",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        ]
        month_chart = (
            alt.Chart(months)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color=MODEL_COLORS["forest"])
            .encode(
                x=alt.X(
                    "category:N",
                    title="Month · ziyaret ayı",
                    sort=axis_order,
                    axis=alt.Axis(labelAngle=0),
                ),
                y=alt.Y(
                    "purchase_rate:Q",
                    title="Purchase Rate · satın alma oranı",
                    axis=alt.Axis(format=".0%"),
                ),
                tooltip=[
                    alt.Tooltip("category:N", title="Month · ziyaret ayı"),
                    alt.Tooltip("sessions:Q", title="Sessions · oturum sayısı", format=",d"),
                    alt.Tooltip(
                        "purchase_rate:Q", title="Purchase Rate · satın alma oranı", format=".1%"
                    ),
                ],
            )
            .properties(height=240)
        )
        view(chart_style(month_chart))
        if not months.empty:
            best_month = months.loc[months.purchase_rate.idxmax()]
            st.caption(
                "Training Set içinde en yüksek gözlenen Purchase Rate: "
                f"{best_month['category']}"
                " ("
                f"{pct(best_month['purchase_rate'])}"
                "; "
                f"{count(best_month['positives'])}"
                "/"
                f"{count(best_month['sessions'])}"
                " Sessions. Her bar o ayın kendi paydasını kullanır; mevsimsel bir "
                "Causation kanıtı değildir."
            )
        st.subheader("Correlation Heatmap · Numerical Features · Training Set")
        corr = store.table(f"{EDA_DIR}/tables/numeric_spearman.csv").set_index("Unnamed: 0")
        flattened = corr.stack().rename("Spearman rho").reset_index()
        flattened.columns = ["Feature X", "Feature Y", "Spearman rho"]
        heat = (
            alt.Chart(flattened)
            .mark_rect()
            .encode(
                x=alt.X(
                    "Feature X:N",
                    sort=list(corr.columns),
                    title=None,
                    axis=alt.Axis(labelAngle=-45, labelLimit=240),
                ),
                y=alt.Y(
                    "Feature Y:N",
                    sort=list(reversed(corr.index.tolist())),
                    title=None,
                    axis=alt.Axis(labelLimit=240),
                ),
                color=alt.Color(
                    "Spearman rho:Q",
                    scale=alt.Scale(scheme="redblue", domain=[-1, 1]),
                    legend=alt.Legend(title="Spearman ρ"),
                ),
                tooltip=["Feature X:N", "Feature Y:N", alt.Tooltip("Spearman rho:Q", format=".3f")],
            )
            .properties(height=395)
        )
        view(chart_style(heat))
        st.caption(
            "Spearman Correlation, birlikte değişimi gösterir; Causation kanıtı "
            "değildir. Heatmap yalnız Training Set içindeki Numerical Features "
            "ilişkilerini gösterir; Independent Test Set sonuçları kullanılmaz."
        )


def page_preparation(store, results):
    heading(
        2,
        "Ham veri modellemeye nasıl hazırlandı?",
        (
            "Data Preprocessing, önceden dondurulmuş veri ayrımı ve "
            "Training-only öğrenilen dönüşümler."
        ),
    )
    study = evidence(store)
    inputs = results.contract["inputs"]
    train = int(inputs["training_rows"])
    holdout = int(inputs["holdout_rows"])
    metrics(
        [
            ("Development Set", count(train), "Training ve 5-fold Cross-Validation"),
            (
                "Independent Test Set",
                count(holdout),
                "Model seçimi sonrasında bir kez değerlendirildi",
            ),
            ("Cross-Validation", "5-fold", "Stratified ve Group-aware"),
        ]
    )
    section("Veri ayrımı · 80/20")
    html(
        '<div class="ss-split"><div><strong>'
        f"{count(train)}"
        " Sessions</strong><small>Training / Development · "
        f"{pct(train / (train + holdout))}"
        "</small></div><div><strong>"
        f"{count(holdout)}"
        "</strong><small>Test · "
        f"{pct(holdout / (train + holdout))}"
        "</small></div></div>"
    )
    steps = [
        (
            "Missing Values",
            "Kontrol edildi; eksik hücre yok",
            "Gözlenen hücrelerde Imputation gerekmedi.",
        ),
        ("Outlier Detection", "IQR analizi; değerler korundu", "Makul uç değerler silinmedi."),
        (
            "Feature Scaling",
            "SVM ve MLP için Standardization",
            "SVM ve MLP Numerical Features değerlerini ölçekler.",
        ),
        ("Categorical Encoding", "One-Hot Encoding", "Kodlar Nominal Categorical değerlerdir."),
        (
            "Class Imbalance",
            "Weighted / Unweighted; SMOTE uygulanmadı",
            "SMOTE uygulanmadı; yeni örnek üretilmedi.",
        ),
    ]
    section("Beş Data Preprocessing kontrolü")
    html(
        '<div class="ss-steps">'
        + "".join(
            (
                '<div class="ss-step"><div class="no">0'
                f"{i}"
                "</div><b>"
                f"{escape(name)}"
                "</b><span>"
                f"{escape(outcome)}"
                "</span></div>"
            )
            for i, (name, outcome, _) in enumerate(steps, 1)
        )
        + "</div>"
    )
    note(
        "Data Leakage önlemi: dönüşümler yalnız her Training fold içinde fit "
        "edilir. Independent Test Set, dönüşüm öğrenmek veya model seçmek "
        "için kullanılmaz; aynı Predictor grupları aynı tarafta tutulur. "
        "Cross-Validation sırasında her fold sırayla Validation için "
        "ayrılır; kalan fold'lar Training için kullanılır. Hyperparameter "
        "Tuning bu Development Set içinde yapılır; Independent Test Set son "
        "değerlendirmeye kadar kapalıdır."
    )
    with st.expander("Before / After · gerçek dönüşüm kanıtları"):
        st.caption(
            "Before / After, veri ve dönüşüm kanıtıdır. Ayrı bir preprocessing "
            "öncesi / sonrası model performansı deneyi yapılmadı."
        )
        tabs = st.tabs([s[0] for s in steps])
        audit = store.document("artifacts/audit/summary.json")
        with tabs[0]:
            missing = sum(int(v["missing_total"]) for v in audit["quality"].values())
            simple_table(
                [
                    {"Stage": "Önce", "Missing cells": count(missing)},
                    {"Stage": "Sonra", "Missing cells": count(missing)},
                ],
                ["Stage", "Missing cells"],
            )
            st.caption(
                "Sonuç: eksik hücre bulunmadı; Before ve After aynıdır. Geçerli "
                "sıfırlar Missing Value sayılmaz. Pipeline içindeki koruyucu "
                "Imputation bu veride hücre doldurmayı gerektirmedi."
            )
        with tabs[1]:
            selected_feature = st.selectbox(
                "Numerical Feature",
                list(NUMERIC),
                format_func=lambda n: f"{FEATURE_LABELS[n]} ({n})",
                key="en_outlier",
            )
            source = study["numeric_training"][selected_feature]
            simple_table(
                [
                    {
                        "IQR adayları": count(source["outliers"]),
                        "Silinen": count(0),
                        "Korunan Maximum": dec(source["maximum"], 2),
                    }
                ],
                ["IQR adayları", "Silinen", "Korunan Maximum"],
            )
            summary_frame = pd.DataFrame(
                [source | {"Stage": stage} for stage in ("Önce", "Sonra: korundu")]
            )
            base = alt.Chart(summary_frame).encode(y=alt.Y("Stage:N", title=None))
            whiskers = base.mark_rule(color="#687B89", strokeWidth=2).encode(
                x=alt.X("low:Q", title=selected_feature), x2="high:Q"
            )
            box = base.mark_bar(size=24, color=MODEL_COLORS["forest"], opacity=0.65).encode(
                x="q1:Q", x2="q3:Q"
            )
            median = base.mark_tick(color="#102D44", thickness=3, size=27).encode(x="median:Q")
            view(chart_style((whiskers + box + median).properties(height=120)))
            st.caption(
                "IQR adayları inceleme işaretidir. Makul uzun kuyruklu davranışlar "
                "korundu; iki boxplot aynı kayıtlı Training özetini gösterir ve "
                "satır silinmedi."
            )
        with tabs[2]:
            feature = st.selectbox(
                "Numerical Feature",
                list(NUMERIC),
                format_func=lambda n: f"{FEATURE_LABELS[n]} ({n})",
                key="en_scale_feature",
            )
            family = st.selectbox(
                "Kayıtlı StandardScaler modeli",
                ["svc", "mlp"],
                format_func=lambda k: MODEL_NAMES[k],
                key="en_scale_family",
            )
            before = study["numeric_training"][feature]
            after = study["models"][results.model(family, "full").model_id]["scaled_training"][
                feature
            ]
            simple_table(
                [
                    {
                        "Stage": "Önce",
                        "Median": dec(before["median"]),
                        "Maximum": dec(before["maximum"]),
                    },
                    {
                        "Stage": "Standardization sonrası",
                        "Median": dec(after["median"]),
                        "Maximum": dec(after["maximum"]),
                    },
                ],
                ["Stage", "Median", "Maximum"],
            )
            st.caption(
                "Standardization, SVM ve MLP için Numerical Features ölçeklerini "
                "karşılaştırılabilir yapar. DT ve RF ölçeklenmez. Tablo kaydedilmiş "
                "Development Set ve fitted scaler kanıtıdır."
            )
        with tabs[3]:
            state = study["models"][results.model("svc", "full").model_id]["preprocessing"]
            original = list(CATEGORICAL)
            simple_table(
                [
                    {
                        "Categorical Feature": n,
                        "Önce": "Tek Nominal Categorical değer",
                        "Sonra": f"{len(levels)} One-Hot sütunu",
                    }
                    for n, levels in zip(original, state["categories"], strict=True)
                ],
                ["Categorical Feature", "Önce", "Sonra"],
            )
            st.caption(
                "One-Hot Encoding, kategori kodlarına yapay sayısal uzaklık "
                "yüklemez. Yeni kategoriler kayıtlı encoder politikasına göre "
                "işlenir."
            )
        with tabs[4]:
            balance = store.table(f"{EDA_DIR}/tables/class_balance.csv")
            bars = pd.DataFrame(
                [
                    {
                        "Class": CLASS_NAMES[int(row.Revenue)],
                        "Stage": stage,
                        "Sessions": int(row.sessions),
                    }
                    for row in balance.itertuples()
                    for stage in ("Önce", "Sonra")
                ]
            )
            chart = (
                alt.Chart(bars)
                .mark_bar(cornerRadiusEnd=3)
                .encode(
                    y=alt.Y("Class:N", title=None),
                    x=alt.X("Sessions:Q", title="Sessions · oturum sayısı"),
                    yOffset="Stage:N",
                    color=alt.Color(
                        "Stage:N",
                        scale=alt.Scale(
                            domain=["Önce", "Sonra"], range=["#8193A2", MODEL_COLORS["forest"]]
                        ),
                        title=None,
                    ),
                    tooltip=["Class:N", "Stage:N", alt.Tooltip("Sessions:Q", format=",d")],
                )
                .properties(height=155)
            )
            view(chart_style(chart))
            st.caption(
                "Class Imbalance için Weighted ve Unweighted Training "
                "karşılaştırıldı. Class Weighting / Sample Weighting kayıp "
                "ağırlıklarını değiştirir; Session sayısını değiştirmez. Bu yüzden "
                "Before / After barları aynıdır; SMOTE uygulanmadı."
            )
            chosen = [
                r
                for r in study["selected"]
                if r["feature_set"] == "full" and r["family"] in MAIN_MODELS
            ]
            simple_table(
                [
                    {
                        "Model": MODEL_NAMES[r["family"]],
                        "Seçilmiş Training stratejisi": (
                            "Sample Weighting (balanced)"
                            if r["family"] == "mlp"
                            else "Class Weighting (balanced)"
                        )
                        if r["weighting"] == "balanced"
                        else "Unweighted",
                    }
                    for r in chosen
                ],
                ["Model", "Seçilmiş Training stratejisi"],
            )


def comparison_chart(rows, metric):
    if metric not in COMPARISON_METRICS:
        raise ValueError("Bilinmeyen Comparison Metric")
    frame = pd.DataFrame(
        [
            {
                "Model": MODEL_NAMES[row["family"]],
                "Value": float(row[metric]),
                "Gösterim": metric_text(row[metric], metric),
                "Role": "Majority-class Baseline" if row["family"] == "dummy" else "Classifier",
            }
            for row in rows
        ]
    ).sort_values("Value", ascending=False, kind="stable")
    order = frame.Model.tolist()
    domain = [MODEL_NAMES[row["family"]] for row in rows]
    colors = [MODEL_COLORS[row["family"]] for row in rows]
    base = alt.Chart(frame).encode(
        y=alt.Y("Model:N", sort=order, title=None, axis=alt.Axis(labelLimit=300)),
        x=alt.X(
            "Value:Q",
            title=METRICS[metric][0],
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format=".0%" if metric in PERCENT_METRICS else ".1f", tickCount=6),
        ),
        tooltip=[
            alt.Tooltip("Model:N", title="Model"),
            alt.Tooltip("Gösterim:N", title=METRICS[metric][0]),
            alt.Tooltip("Role:N", title="Karşılaştırmadaki rolü"),
        ],
    )
    bars = base.mark_bar(size=23, cornerRadiusEnd=4).encode(
        color=alt.Color("Model:N", scale=alt.Scale(domain=domain, range=colors), legend=None)
    )
    values = base.mark_text(align="left", dx=6, color="#172E40", fontSize=12).encode(
        text="Gösterim:N"
    )
    return chart_style((bars + values).properties(height=205, padding={"right": 65}))


def roc_chart(store, rows):
    points = store.document(f"{EVAL_DIR}/roc_points.json")
    ids = {r["model_id"]: r["family"] for r in rows}
    records = [
        {
            "False positive rate": float(p["fpr"]),
            "True positive rate": float(p["tpr"]),
            "Model": MODEL_NAMES[ids[p["model_id"]]],
        }
        for p in points
        if p["model_id"] in ids
    ]
    color_domain = [MODEL_NAMES[r["family"]] for r in rows]
    color_range = [MODEL_COLORS[r["family"]] for r in rows]
    chart = (
        alt.Chart(pd.DataFrame(records))
        .mark_line(strokeWidth=2.4, clip=True)
        .encode(
            x=alt.X(
                "False positive rate:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".1f")
            ),
            y=alt.Y(
                "True positive rate:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".1f")
            ),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(domain=color_domain, range=color_range),
                legend=alt.Legend(title=None, orient="bottom", columns=1, labelLimit=0),
            ),
            detail="Model:N",
            order=alt.Order("False positive rate:Q"),
            tooltip=[
                "Model:N",
                alt.Tooltip("False positive rate:Q", format=".3f"),
                alt.Tooltip("True positive rate:Q", format=".3f"),
            ],
        )
        .properties(height=305)
    )
    return chart_style(chart)


def confusion(row):
    tn, fp, fn, tp = (int(row[k]) for k in ("tn", "fp", "fn", "tp"))
    html(
        '<div class="ss-matrix" role="group" aria-label="Confusion Matrix: '
        'satırlar gerçek, sütunlar tahmin"><div></div><div '
        'class="caption">Prediction:<br>No Purchase (0)</div><div '
        'class="caption">Prediction:<br>Purchase (1)</div><div '
        'class="caption">Gerçek:<br>No Purchase (0)</div><div class="val"><b>'
        f"{count(tn)}"
        "</b><span>TN · True Negative</span><small>Satın alma yok, karar "
        'doğru</small></div><div class="val miss"><b>'
        f"{count(fp)}"
        "</b><span>FP · False Positive</span><small>Satın alma yok, yanlış "
        'alarm</small></div><div class="caption">Gerçek:<br>Purchase '
        '(1)</div><div class="val miss"><b>'
        f"{count(fn)}"
        "</b><span>FN · False Negative</span><small>Gerçek satın alma "
        'kaçırıldı</small></div><div class="val"><b>'
        f"{count(tp)}"
        "</b><span>TP · True Positive</span><small>Gerçek satın alma "
        "yakalandı</small></div></div>"
    )
    st.caption(
        "Recall: "
        f"{count(tp)}"
        " / "
        f"{count(tp + fn)}"
        " = "
        f"{pct(row['recall'])}"
        ". Yanlış Purchase alarmı: "
        f"{count(fp)}"
        ". Aynı Independent Test Set; satırlar gerçek, sütunlar Prediction "
        "sınıfıdır."
    )


def importance_chart(study, row):
    record = study["models"][row["model_id"]]
    if row["family"] not in ("forest", "tree"):
        st.info("Bu model için ağaç tabanlı Feature Importance tanımlı değil.")
        return
    items = record["importance"]["original"][:9]
    imp = pd.DataFrame(
        [
            {
                "Feature": v["feature"],
                "Importance": float(v["importance"]),
                "Anlamı": FEATURE_LABELS[v["feature"]],
            }
            for v in items
        ]
    )
    chart = (
        alt.Chart(imp)
        .mark_bar(color=MODEL_COLORS[row["family"]], cornerRadiusEnd=4)
        .encode(
            y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
            x=alt.X("Importance:Q", title="Impurity-based Feature Importance"),
            tooltip=[
                "Feature:N",
                "Anlamı:N",
                alt.Tooltip("Importance:Q", title="Feature Importance", format=".4f"),
            ],
        )
        .properties(height=275)
    )
    view(chart_style(chart))
    st.caption(
        "Kayıtlı One-Hot Encoding sütunlarının katkıları doğru orijinal "
        "Feature altında toplandı. Impurity-based Feature Importance, "
        "ağaçtaki safsızlık azalmasını özetler; Causation göstermez."
    )


def modeling_details(results, study):
    research, _ = research_inputs(Artifacts(), results)
    selection = research["selection.json"]
    inputs = results.contract["inputs"]
    candidates = [c for c in study["candidates"] if c["feature_set"] == "full"]
    st.caption(
        f"{count(inputs['training_rows'])}"
        " Development Set / "
        f"{count(inputs['holdout_rows'])}"
        " Independent Test Set. İki Feature Set için "
        f"{count(len(study['candidates']))}"
        " aday ve "
        f"{count(selection['complete_cv_results'])}"
        " tamamlanmış fold değerlendirmesi; bunların "
        f"{count(len(candidates))}"
        " adayı 17 Feature içindir. Bounded Hyperparameter Tuning "
        "kullanıldı; GridSearchCV çağrılmadı. Seçim: ortalama CV Average "
        "Precision; eşitlikte önceden belirlenmiş F1-score, Recall ve "
        "candidate_id sırası."
    )
    family = st.selectbox(
        "Hyperparameter Tuning · model seç",
        MAIN_MODELS,
        format_func=MODEL_NAMES.get,
        key="en_tuning_model",
    )
    spec = results.model(family, "full")
    selected = next(s for s in study["selected"] if s["candidate_id"] == spec.model_id)
    st.markdown(
        "**Seçilmiş CV Average Precision: "
        f"{dec(selected['mean_average_precision'])}"
        "** · fold SD "
        f"{dec(selected['std_average_precision'])}"
        "."
    )
    trials = [c for c in candidates if c["family"] == family]
    trial_rows = [
        {
            "Aday": str(x["base"] + 1),
            "Weighting": x["weighting"],
            "Parameters": json.dumps(x["params"], sort_keys=True),
            "Seçildi": "Evet" if x["candidate_id"] == spec.model_id else "",
        }
        for x in trials
    ]
    st.dataframe(
        pd.DataFrame(trial_rows),
        hide_index=True,
        width="stretch",
        height=min(280, 45 + len(trial_rows) * 36),
    )
    st.markdown("**Kayıtlı modelin gerçek Parameters değerleri**")
    st.json(spec.parameters, expanded=False)
    st.caption(
        "Optimization Status: "
        f"{spec.optimization_status}"
        ". BUDGET_CAPPED bir iteration bütçesi sonucudur; yakınsama iddiası "
        "değildir."
    )


def metric_formulas(row):
    with st.expander("Metric Formulas · tanımlar ve kayıtlı sayılar"):
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"):
            st.markdown(f"**{METRICS[key][0]}:** {METRICS[key][1]}")
        st.latex(r"N=TP+TN+FP+FN,\quad Accuracy=\frac{TP+TN}{N}")
        st.latex(r"Precision=\frac{TP}{TP+FP},\quad Recall=TPR=\frac{TP}{TP+FN}")
        st.latex(r"F_1=\frac{2PR}{P+R}=\frac{2TP}{2TP+FP+FN},\quad FPR=\frac{FP}{FP+TN}")
        st.latex(r"ROC\! -\! AUC=\int_0^1 TPR\,d(FPR),\quad AP=\sum_n (R_n-R_{n-1})P_n")
        st.caption(
            "Birincil modelin kayıtlı sayıları: TP="
            f"{count(row['tp'])}"
            ", TN="
            f"{count(row['tn'])}"
            ", FP="
            f"{count(row['fp'])}"
            ", FN="
            f"{count(row['fn'])}"
            "; N="
            f"{count(row['rows'])}"
            ". P: Precision, R: Recall. ROC-AUC ve AP tek bir Confusion "
            "Matrix'ten çıkarılmaz; kayıtlı score sıralaması ve Threshold "
            "eğrilerine dayanır. Payda sıfırsa sınıflandırma raporundaki "
            "zero_division=0 politikası geçerlidir."
        )


def page_models(store, results):
    study = evidence(store)
    rows = model_rows(results)
    primary = results.primary
    primary_name = MODEL_NAMES[primary["family"]]
    heading(
        3,
        "Hangi model daha başarılı, neden?",
        (
            "Dört Classification yaklaşımı, aynı Independent Test Set ve CV ile "
            "önceden seçilmiş birincil model."
        ),
    )
    section("Algorithms · karşılaştırmanın amacı")
    html(
        '<div class="ss-algorithms">'
        + "".join(
            f"<div><b>{escape(title)}</b><span>{escape(explanation)}</span></div>"
            for title, explanation in ALGORITHMS.values()
        )
        + "</div>"
    )
    st.caption(
        "Farklı öğrenme yaklaşımları aynı protokolde karşılaştırıldı. Dummy "
        "Classifier çoğunluk sınıfı Baseline’dır."
    )
    research, _ = research_inputs(store, results)
    selection = research["selection.json"]
    st.markdown(
        "**Training Methodology:** 5-fold, Stratified ve Group-aware "
        "Cross-Validation. İki Feature Set için **"
        f"{count(len(study['candidates']))}"
        " yapılandırma / "
        f"{count(selection['complete_cv_results'])}"
        " fold değerlendirmesi**. Bounded Hyperparameter Tuning; seçim "
        "ölçütü **Average Precision**."
    )
    selected = next(s for s in study["selected"] if s["candidate_id"] == primary["model_id"])
    metrics(
        [
            (
                "CV-selected model",
                primary_name,
                f"Training CV AP: {dec(selected['mean_average_precision'])}",
            ),
            (
                "Independent Test · Accuracy",
                pct(primary["accuracy"]),
                "Tüm Sessions içindeki doğru kararlar",
            ),
            (
                "Independent Test · ROC-AUC",
                dec(primary["roc_auc"]),
                "Threshold boyunca sınıfları ayırma gücü",
            ),
        ]
    )
    st.subheader("Model Comparison · Horizontal Bar Chart")
    comparison_metric = st.selectbox(
        "Comparison Metric",
        COMPARISON_METRICS,
        format_func=lambda key: METRICS[key][0],
        key="en_comparison_metric",
        help="Yalnız grafik görünümünü değiştirir; CV ile belirlenen birincil model aynı kalır.",
    )
    view(comparison_chart(rows, comparison_metric))
    st.caption(METRICS[comparison_metric][1])
    st.caption(
        f"Her bar aynı {count(primary['rows'])} Independent Test Set oturumunu kapsar. "
        "Yüksek değer o metrik için daha iyidir; gri bar Dummy Classifier Baseline'ıdır. "
        "Grafikte metrik değiştirmek model seçimini veya kayıtlı sonuçları değiştirmez."
    )
    section("Model Comparison · 17 Features · aynı Independent Test Set")
    cols = ["Model", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "AP"]
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    best = {k: max(r[k] for r in rows) for k in keys}
    display = []
    highlights = set()
    for r in rows:
        name = MODEL_NAMES[r["family"]]
        item = {"Model": name}
        for key, col in zip(keys, cols[1:], strict=True):
            item[col] = metric_text(r[key], key)
            if abs(r[key] - best[key]) < 1e-12:
                highlights.add((name, col))
        display.append(item)
    simple_table(
        display, cols, highlights=highlights, primary=primary_name, dummy=MODEL_NAMES["dummy"]
    )
    st.caption(
        "Yeşil hücreler o metrikteki en yüksek gözlenen değeri ve "
        "eşitlikleri gösterir. Birincil model Training CV ile seçildi; Test "
        "Set sıralamasıyla yeni model seçilmedi."
    )
    html(
        '<div class="ss-metric-help">'
        + "".join(
            f"<div><b>{escape(METRICS[k][0])}</b><span>{escape(METRICS[k][1])}</span></div>"
            for k in keys
        )
        + "</div>"
    )
    dummy = next(r for r in rows if r["family"] == "dummy")
    note(
        "Class Imbalance: Dummy Classifier, Purchase yakalamadan "
        f"{pct(dummy['accuracy'])}"
        " Accuracy elde ediyor (Recall "
        f"{pct(dummy['recall'])}"
        "). Bu nedenle Precision, Recall ve Average Precision birlikte "
        "okunmalı."
    )
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.subheader("ROC Curves · bütün modeller birlikte")
        view(roc_chart(store, rows))
        st.caption(
            "TPR, gerçek Purchase oturumlarını yakalama oranıdır; FPR, gerçek No "
            "Purchase oturumlarındaki yanlış alarmlardır. Threshold karar "
            "eşiğidir; eğri farklı eşikleri gösterir."
        )
        st.caption(
            "Diyagonal Dummy Baseline ayırt etme gücü olmayan sıralamayı "
            "gösterir. ROC-AUC, eğrinin altındaki alandır; Accuracy ile aynı "
            "ölçü değildir."
        )
    with right:
        st.subheader(f"{primary_name} · Confusion Matrix")
        confusion(primary)
        st.caption(
            "Doğru karar: "
            f"{count(primary['tn'] + primary['tp'])}"
            " / "
            f"{count(primary['rows'])}"
            " Sessions. Hücreler doğrulanmış sonuç kaydından gelir."
        )
    metric_formulas(primary)
    with st.expander("Training Methodology ve Hyperparameter Tuning · Parameters"):
        modeling_details(results, study)
    with st.expander(
        "Model inceleme · Confusion Matrix, Classification Report, Feature Importance"
    ):
        family = st.selectbox(
            "İncelenecek model",
            MAIN_MODELS,
            format_func=MODEL_NAMES.get,
            index=3,
            key="en_detail_model",
        )
        row = next(r for r in rows if r["family"] == family)
        a, b = st.columns(2)
        with a:
            st.subheader("Confusion Matrix")
            confusion(row)
        with b:
            st.subheader("Classification Report")
            report = study["models"][row["model_id"]]["classification_report"]
            summary = [
                {
                    "Class": label,
                    "Precision": pct(report[key]["precision"]),
                    "Recall": pct(report[key]["recall"]),
                    "F1-score": dec(report[key]["f1-score"]),
                    "Support": count(report[key]["support"]),
                }
                for key, label in (
                    ("0", "No Purchase (0)"),
                    ("1", "Purchase (1)"),
                    ("macro avg", "Macro avg"),
                    ("weighted avg", "Weighted avg"),
                )
            ]
            simple_table(summary, ["Class", "Precision", "Recall", "F1-score", "Support"])
        if family in ("tree", "forest"):
            st.subheader("Feature Importance · kayıtlı ağaç modeli")
            importance_chart(study, row)
            leading = study["models"][row["model_id"]]["importance"]["original"][0]["feature"]
            st.caption(
                "Bu modelde en yüksek Feature Importance: "
                f"{leading}"
                ". PageValues'in yüksek olması, dönüşümle ilişkili bu ölçünün ağaç "
                "ayrımlarındaki katkısını gösterir; satın almanın nedeni olduğunu "
                "kanıtlamaz. Satın alma öncesinde erişilebilirliği ayrıca "
                "sorgulanmalıdır."
            )
    with st.expander("Ablation Study, ek metrikler ve sınırlamalar"):
        extra_keys = ["average_precision", "mcc", "specificity", "kappa", "balanced_accuracy"]
        headings = ["Model", "AP", "MCC", "Specificity", "Cohen's Kappa", "Balanced Accuracy"]
        extended = [
            {
                "Model": MODEL_NAMES[r["family"]],
                **{
                    label: metric_text(study["models"][r["model_id"]].get(key, r.get(key)), key)
                    for key, label in zip(extra_keys, headings[1:], strict=True)
                },
            }
            for r in rows
        ]
        simple_table(extended, headings, primary=primary_name, dummy=MODEL_NAMES["dummy"])
        ablated = next(
            r
            for r in results.metrics
            if r["family"] == "forest" and r["feature_set"] == "without_PageValues"
        )
        simple_table(
            [
                {
                    "Feature Set": "17 Features · full",
                    "Model": primary_name,
                    "AP": dec(primary["average_precision"]),
                },
                {
                    "Feature Set": "16 Features · without_PageValues",
                    "Model": MODEL_NAMES["forest"],
                    "AP": dec(ablated["average_precision"]),
                },
            ],
            ["Feature Set", "Model", "AP"],
        )
        st.caption(
            "PageValues çıkarılınca, kendi CV aramasıyla seçilmiş RF modelinin "
            "AP değeri düşüyor. Bu sonuç Feature Set duyarlılığıdır; tek başına "
            "Causation veya Data Leakage kanıtı değildir. Ana tabloda yalnız 17 "
            "Feature sonuçları vardır."
        )
        mlp = results.model("mlp", "full")
        st.caption(
            "Sınırlamalar: tarihsel tek Dataset, Class Imbalance, PageValues'in "
            "gerçek zamanda erişilebilirliği ve harici doğrulama eksikliği. MLP: "
            f"{mlp.optimization_status}"
            ", max_iter="
            f"{mlp.parameters['max_iter']}"
            "; iteration bütçesinde durmak yakınsama anlamına gelmez."
        )
        st.caption(
            "Pratik anlam: kayıtlı modeller, benzer oturumları sıralama "
            "araştırmasını destekler; gelecekteki satış artışı, erken Prediction "
            "veya kalibre edilmiş olasılık garantisi vermez."
        )


PROFILES = {
    "Quick visit": EXAMPLES["Brief browsing"]
    | {
        "ProductRelated": 1,
        "ProductRelated_Duration": 8.0,
        "BounceRates": 0.18,
        "ExitRates": 0.20,
        "PageValues": 0.0,
    },
    "Product research": dict(EXAMPLES["Brief browsing"]),
    "High engagement": dict(EXAMPLES["Extended browsing"]),
}
PROFILE_LABELS = {
    "Quick visit": "Kısa ziyaret",
    "Product research": "Ürün araştırması",
    "High engagement": "Yoğun etkileşim",
}
PROFILES_DESC = {
    "Quick visit": "Az ürün sayfası ve kısa etkileşim içeren Synthetic Profile.",
    "Product research": "Birkaç ürün sayfası arasında dolaşan Synthetic Profile.",
    "High engagement": "Daha çok ürün sayfası ve daha uzun etkileşim içeren Synthetic Profile.",
}


def reset_demo():
    choice = st.session_state["en_demo_profile"]
    for f in FIELDS:
        st.session_state[f"en_{f.name}"] = PROFILES[choice][f.name]
    st.session_state.pop("en_demo_results", None)


def clear_demo():
    st.session_state.pop("en_demo_results", None)


def current_demo_values():
    values = {f.name: st.session_state[f"en_{f.name}"] for f in FIELDS}
    session_frame(values, "full")
    return values


def advanced_input(f):
    key = f"en_{f.name}"
    label = f"{f.name} · {FEATURE_LABELS[f.name]}"
    if f.kind == "category":
        st.selectbox(
            label,
            f.choices,
            key=key,
            format_func=lambda v: (
                f"{v} · Geri dönen ziyaretçi"
                if v == "Returning_Visitor"
                else f"{v} · Yeni ziyaretçi"
                if v == "New_Visitor"
                else "Other · Diğer"
                if v == "Other"
                else "True · Hafta sonu"
                if v is True
                else "False · Hafta içi"
                if v is False
                else str(v)
            ),
            on_change=clear_demo,
            help=FEATURE_HELP[f.name],
        )
    elif f.kind == "count":
        st.number_input(
            label,
            min_value=0,
            max_value=1_000_000_000,
            step=1,
            key=key,
            on_change=clear_demo,
            help=FEATURE_HELP[f.name],
        )
    else:
        st.number_input(
            label,
            min_value=0.0,
            max_value=f.maximum if f.maximum is not None else 1_000_000_000.0,
            step=0.01,
            format="%.4f",
            key=key,
            on_change=clear_demo,
            help=FEATURE_HELP[f.name],
        )


def page_live(store, results):
    heading(
        4,
        "Bu ziyaretçi satın alır mı?",
        (
            "Bir Synthetic Profile seç, iki temel girdiyi düzenle ve dört "
            "kayıtlı modelin Prediction sonuçlarını karşılaştır."
        ),
    )
    profiles = list(PROFILES)
    st.selectbox(
        "Synthetic Profile seç",
        profiles,
        format_func=PROFILE_LABELS.get,
        key="en_demo_profile",
        on_change=reset_demo,
    )
    st.caption(
        PROFILES_DESC[st.session_state["en_demo_profile"]]
        + " Bu profiller oluşturulmuş örneklerdir; gerçek kişi veya gözlenmiş oturum değildir."
    )
    for f in FIELDS:
        st.session_state.setdefault(
            f"en_{f.name}", PROFILES[st.session_state["en_demo_profile"]][f.name]
        )
    left, right = st.columns(2, gap="large")
    with left:
        product = next(f for f in FIELDS if f.name == "ProductRelated")
        advanced_input(product)
    with right:
        visitor = next(f for f in FIELDS if f.name == "VisitorType")
        advanced_input(visitor)
    st.caption(
        "ProductRelated, oturumda ziyaret edilen ürün sayfalarının adedidir. "
        "VisitorType, ziyaretçinin yeni, geri dönen veya diğer kategorisidir. "
        "Bu iki girdi tek başına kullanılmaz; dört model de aynı 17 Feature değerini alır."
    )
    with st.expander("Gelişmiş girdiler · kalan 15 Feature"):
        st.caption(
            "Seçili Synthetic Profile, 17 Feature değerinin tamamını sağlar. Tüm "
            "değerler burada görülebilir ve düzenlenebilir; rastgele gizli girdi "
            "üretilmez."
        )
        cols = st.columns(2)
        extra = [f for f in FIELDS if f.name not in {"ProductRelated", "VisitorType"}]
        for i, f in enumerate(extra):
            with cols[i % 2]:
                advanced_input(f)
    if st.button("Run Prediction", type="primary", width="stretch", key="en_run_demo"):
        st.session_state.pop("en_demo_results", None)
        try:
            values = current_demo_values()
            predictions = [predict(values.copy(), family, "full", store) for family in MAIN_MODELS]
            st.session_state["en_demo_results"] = (values, predictions)
        except (DataError, ValueError, TypeError) as exc:
            logging.getLogger(__name__).exception("Live Inference failed")
            st.error(
                "Prediction tamamlanamadı: "
                f"{exc}"
                ". Kurulum için README ve yerel hata kaydını kontrol edin. ("
                f"{type(exc).__name__}"
                ")"
            )
    saved = st.session_state.get("en_demo_results")
    if saved is not None:
        try:
            if saved[0] != current_demo_values():
                clear_demo()
                saved = None
        except (DataError, ValueError, TypeError):
            clear_demo()
            saved = None
    if saved is None:
        note(
            "Run Prediction, aynı geçerli 17 Feature ile dört kayıtlı modelde "
            "Inference yapar. Training sırasında model öğrenilir; burada kayıtlı "
            "model sabittir. Independent Test Set yeniden değerlendirilmez."
        )
        return
    section("Aynı ziyaretçi için Prediction sonuçları")
    rows = [
        {
            "Model": MODEL_NAMES[p.family],
            "Prediction": CLASS_NAMES[p.predicted_class],
            "Score": f"{p.score:+.4f}".replace(".", ",")
            if p.score_kind == "decision_margin"
            else dec(p.score),
            "Score Type": "Decision Margin · olasılık değildir"
            if p.score_kind == "decision_margin"
            else "Uncalibrated Positive-class Score",
        }
        for p in saved[1]
    ]
    simple_table(
        rows, ["Model", "Prediction", "Score", "Score Type"], primary=MODEL_NAMES["forest"]
    )
    st.caption(
        "SVM, işaretli Decision Margin üretir; bu bir olasılık değildir. "
        "Diğer modellerin Positive-class Score değerleri kalibre edilmiş "
        "satın alma olasılığı değildir. Her model kendi kayıtlı Decision "
        "Rule ile karar verir; farklı öğrenme yapıları farklı sonuç "
        "üretebilir."
    )
    if any(p.optimization_status == "BUDGET_CAPPED" for p in saved[1]):
        st.caption("MLP kayıtlı iteration bütçesinde durdu; bu, yakınsama kanıtı değildir.")
    if any(p.warnings for p in saved[1]):
        st.warning(
            "Training sırasında görülmeyen bir kategori, kayıtlı One-Hot "
            "Encoding politikasına göre işlendi."
        )


def main():
    st.set_page_config(
        page_title="ShopSense | Data Mining",
        page_icon=":material/analytics:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    html(CSS)
    with st.sidebar:
        html(
            '<div class="ss-sidebar-brand">ShopSense<span '
            'style="color:#2BC1AB">.</span></div><div '
            'class="ss-sidebar-deck">Satın alma niyeti araştırması<br>UCI Online '
            "Shoppers Dataset</div>"
        )
        page = st.radio(
            "Sayfalar",
            [name for name, _ in STEPS],
            key="en_academic_page",
            format_func=PAGE_LABELS.get,
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Dataset kaynağı: UCI Repository · CC BY 4.0")
    with st.container(key="ss_en_workspace"):
        try:
            store = Artifacts()
            results = store.results()
            routes = {
                "Dataset": page_dataset,
                "Preparation": page_preparation,
                "Models & Results": page_models,
                "Live Demo": page_live,
            }
            routes[page](store, results)
        except (DataError, OSError, ValueError, KeyError, TypeError, AssertionError):
            logging.getLogger(__name__).exception("Verified study unavailable")
            st.error(
                "Doğrulanmış çalışma dosyaları açılamadı. Dataset, model veya sonuç "
                "dosyaları eksik ya da değişmiş olabilir; sonuç üretilmedi."
            )
        html(
            '<div class="ss-footer"><span>ShopSense · Karşılaştırmalı Data '
            "Mining Çalışması</span><span>UCI Online Shoppers Purchasing "
            "Intention · CC BY 4.0</span></div>"
        )
