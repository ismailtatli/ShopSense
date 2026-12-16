"""Five final pages using verified records and the accepted visual components."""

import altair as alt
import pandas as pd
import streamlit as st

from shopsense import dashboard_components as ui
from shopsense import dashboard_tr_charts as plots
from shopsense.dashboard_artifacts import EDA_DIR, EVAL_DIR
from shopsense.dashboard_final_common import (
    HELP,
    LABELS,
    MODELS,
    TARGETS,
    feature_label,
    heading,
    importance_chart,
    metric_bar,
    show,
    table,
    terminology,
    text_table,
)
from shopsense.dashboard_page_common import analysis, boxplot, boxrow
from shopsense.dashboard_pages_models import LOGIC, combined_rows, normalized_matrix
from shopsense.dashboard_schema import FIELDS
from shopsense.dashboard_tr import (
    FEATURE_HELP,
    FEATURE_TR,
    STATUS_TR,
    category,
    integer,
    number,
    percent,
)
from shopsense.schema import CATEGORICAL, NUMERIC


def summary(store, results):
    audit = store.document("artifacts/audit/summary.json")
    total, positive = audit["rows"], audit["target_counts"]["1"]
    heading(
        "Veri Seti",
        "Ziyaretçiler alışveriş yapacak mı?",
        "ShopSense, çevrimiçi ziyaretlerin alışverişle sonuçlanmasını "
        "beş sınıflandırma yöntemiyle inceler.",
    )
    ui.metrics(
        [
            ("Oturum", integer(total), "Doğrulanmış UCI veri kümesi"),
            (
                "Özellik",
                integer(audit["predictors"]),
                f"{len(NUMERIC)} sayısal + {len(CATEGORICAL)} kategorik",
            ),
            ("Alışveriş oranı", percent(positive / total), "Veri kümesinin tamamında"),
        ],
        columns=3,
    )
    left, right = st.columns([1, 1.2], gap="large")
    with left:
        show(plots.balance(store))
        balance = store.table(f"{EDA_DIR}/tables/class_balance.csv")
        positive_train = balance[balance.Revenue.eq(1)].iloc[0]
        st.caption(
            f"Halka yalnız {integer(balance.sessions.sum())} Training Set oturumunu kapsar; "
            f"{integer(positive_train.sessions)} alışveriş ({percent(positive_train.fraction)})."
        )
    with right:
        st.subheader("Veri neyi anlatıyor?")
        st.markdown(
            "[UCI Online Shoppers Purchasing Intention · ID "
            "468](https://doi.org/10.24432/C5F88Q) "
            "· Sakar ve Kastro (2018) · CC BY 4.0."
        )
        st.write(
            f"**Hedef: Revenue.** Tüm veri kümesinde {integer(positive)} alışveriş yaptı, "
            f"{integer(total - positive)} alışveriş yapmadı. Üstteki sayılar tüm veri setine; "
            "halka ve keşif grafikleri yalnız Training Setne aittir."
        )
        groups = {
            "Sayfa ziyaretleri": ["Administrative", "Informational", "ProductRelated"],
            "Davranış": [
                "Administrative_Duration",
                "Informational_Duration",
                "ProductRelated_Duration",
                "BounceRates",
                "ExitRates",
                "PageValues",
            ],
            "Zaman": ["Month", "SpecialDay", "Weekend"],
            "Ziyaretçi bilgileri": [
                "OperatingSystems",
                "Browser",
                "Region",
                "TrafficType",
                "VisitorType",
            ],
        }
        text_table(
            [{"Giriş grubu": name, "Alan sayısı": len(values)} for name, values in groups.items()],
            ["Giriş grubu", "Alan sayısı"],
        )
        st.caption(
            "Doğrudan kişi kimliği yoktur; davranışsal profilleme ve "
            "tarihsel temsil sınırlılıkları sürer."
        )
    with st.expander("17 değişken · ad, anlam, tür ve birim"):
        rows = []
        for f in FIELDS:
            unit = (
                "Sayfa"
                if f.kind == "count"
                else "Kaynakta belirtilmedi"
                if f.name.endswith("Duration") or f.name == "PageValues"
                else "Boyutsuz oran (0–1)"
                if f.name in ("BounceRates", "ExitRates")
                else "Boyutsuz yakınlık (0–1)"
                if f.name == "SpecialDay"
                else "Uygulanmaz (kategori)"
            )
            rows.append(
                {
                    "Türkçe ad": FEATURE_TR[f.name],
                    "Özgün ad": f.name,
                    "Anlamı": FEATURE_HELP[f.name],
                    "Veri tipi": "Categorical"
                    if f.kind == "category"
                    else "Tam sayı"
                    if f.kind == "count"
                    else "Sayısal ölçüm",
                    "Birim": unit,
                }
            )
        text_table(rows, ["Türkçe ad", "Özgün ad", "Anlamı", "Veri tipi", "Birim"])
    with st.expander("Akademik keşif · aylar, dağılımlar ve korelasyon"):
        academic_eda(store)


def academic_eda(store):
    st.subheader("Ay bazında dönüşüm · Training Set")
    show(plots.eda(store, "Calendar", "Month"))
    rates = store.table(f"{EDA_DIR}/tables/categorical_rates.csv")
    best = rates[rates.feature.eq("Month")].sort_values("purchase_rate", ascending=False).iloc[0]
    st.caption(
        f"En yüksek gözlenen aylık oran {category('Month', best.category)}: "
        f"{percent(best.purchase_rate)} ({integer(best.positives)} / {integer(best.sessions)})."
    )
    st.subheader("Sayısal değişkenler birlikte nasıl değişiyor?")
    show(plots.eda(store, "Numeric associations", "ProductRelated"))
    matrix = store.table(f"{EDA_DIR}/tables/numeric_spearman.csv").set_index("Unnamed: 0")
    pairs = [
        (a, b, float(matrix.loc[a, b]))
        for i, a in enumerate(matrix.index)
        for b in matrix.columns[i + 1 :]
    ]
    a, b, value = max(pairs, key=lambda p: abs(p[2]))
    st.caption(
        f"En güçlü gözlenen sıralama ilişkisi {feature_label(a)} ile {feature_label(b)} arasında "
        f"({number(value)}); bu birlikte değişim nedensellik göstermez."
    )


def preparation(store, results):
    heading(
        "Veri Hazırlama",
        "Ham veriyi model eğitimine nasıl hazırladık?",
        "Aynı girdili gruplar birlikte tutuldu; dönüşümler yalnız öğrenme verisinden elde edildi.",
    )
    evidence = analysis(store)
    if evidence is None:
        return
    inputs = results.contract["inputs"]
    ui.html(f"""<style>
.ss-split{{text-align:center;margin:10px 0 18px;}}
.ss-split-root{{padding:8px 0 16px;border-bottom:2px solid #007d74;}}
.ss-split-branches{{display:grid;grid-template-columns:1fr 1fr;gap:24px;}}
.ss-split-branches section{{padding:12px 0;border-top:1px solid #dce4eb;}}
.ss-split strong{{font-size:25px;color:#102a43;display:block;}}
.ss-split p{{font-size:14px;color:#516579;margin:2px 0;}}
</style><div class="ss-split"><div class="ss-split-root">
<strong>{integer(inputs["training_rows"] + inputs["holdout_rows"])} oturum</strong>
<p>Önceden sabitlenmiş, grup duyarlı ayrım</p></div>
<div class="ss-split-branches"><section>
<strong>{integer(inputs["training_rows"])} Training Set</strong>
<p>Beş kat Cross-Validation ve Hyperparameter Tuning</p></section>
<section><strong>{integer(inputs["holdout_rows"])} Test Set</strong>
<p>Seçim sonrası bir kez değerlendirme; yeniden açılmaz</p></section></div></div>""")
    audit = store.document("artifacts/audit/summary.json")
    missing = sum(v["missing_total"] for v in audit["quality"].values())
    steps = [
        (
            "1 · Missing Values",
            f"{integer(missing)} eksik hücre; değerler değiştirilmedi.",
            "Geçerli sıfırları eksik saymamak.",
        ),
        (
            "2 · Outliers",
            "IQR adayları incelendi ve korundu.",
            "Geçerli uzun kuyrukları kaybetmemek.",
        ),
        (
            "3 · Feature Scaling",
            "SVM/MLP Standardization uygulandı; ağaçlar ölçeklenmedi.",
            "Farklı büyüklükteki girdileri dengelemek.",
        ),
        (
            "4 · One-Hot Encoding",
            "Nominal alanlar One-Hot Encoding sütunlarına dönüştürüldü.",
            "Kategori kodlarına sayısal uzaklık yüklememek.",
        ),
        (
            "5 · Class Weighting",
            "Ağırlıksız/dengeli stratejiler karşılaştırıldı; SMOTE yok.",
            "Sınıfları önemserken gözlemleri korumak.",
        ),
    ]
    text_table(
        [dict(zip(["Kontrol", "Ne yaptık?", "Neden?"], row, strict=True)) for row in steps],
        ["Kontrol", "Ne yaptık?", "Neden?"],
    )
    with st.expander("İşlem ayrıntıları · gerçek önce / sonra sonuçları"):
        tabs = st.tabs(
            [
                "Missing Values",
                "Outliers",
                "Feature Scaling",
                "One-Hot Encoding",
                "Class Imbalance",
            ]
        )
        audit = store.document("artifacts/audit/summary.json")
        with tabs[0]:
            count = sum(v["missing_total"] for v in audit["quality"].values())
            text_table(
                [{"Durum": "Önce", "Eksik hücre": count}, {"Durum": "Sonra", "Eksik hücre": count}],
                ["Durum", "Eksik hücre"],
            )
            st.write(
                "Eksik gözlenmediği için gerçek değerler değiştirilmedi; geçerli sıfırlar korunur."
            )
            st.caption(
                "Pipeline'daki sayısal medyan ve kategorik sabit doldurma, "
                "yalnız öğrenme verisine uyan "
                "savunmacı adımlardır; eksik yokken doldurulmuş veri varmış "
                "gibi gösterilmez."
            )
        with tabs[1]:
            feature = st.selectbox(
                "Kutu grafiğinde incelenecek özellik",
                list(NUMERIC),
                format_func=feature_label,
                key="outlier_feature",
            )
            values = evidence["numeric_training"][feature]
            boxplot([boxrow(values, "Önce"), boxrow(values, "Sonra · korundu")])
            st.caption(
                f"1,5 × IQR kuralında {integer(values['outliers'])} aday var; "
                "silinen ve kırpılan 0, "
                f"korunan en büyük değer {number(values['maximum'])} (elmas)."
            )
            st.write("Uzun kuyruklu fakat geçerli davranışları kaybetmemek için adaylar korundu.")
        with tabs[2]:
            family = st.selectbox(
                "Kayıtlı ölçekleyici", ["svc", "mlp"], format_func=MODELS.get, key="scale_family"
            )
            feature = st.selectbox(
                "Feature Scaling örneği",
                list(NUMERIC),
                format_func=feature_label,
                key="scale_feature",
            )
            spec = results.model(family, "full")
            record = evidence["models"][spec.model_id]
            a, b = st.columns(2)
            with a:
                st.write("**Önce · özgün birim**")
                raw = evidence["numeric_training"][feature]
                boxplot([boxrow(raw, "Özgün")])
                st.caption(
                    f"Eğitimde medyan {number(raw['median'])}, "
                    f"korunan en büyük değer {number(raw['maximum'])}."
                )
            with b:
                st.write("**Sonra · Standardization sonrası birim**")
                scaled = record["scaled_training"][feature]
                boxplot([boxrow(scaled, "Standart")])
                st.caption(
                    f"Kayıtlı {MODELS[family]} dönüşümünde medyan {number(scaled['median'])}, "
                    f"en büyük değer {number(scaled['maximum'])}."
                )
            st.write(
                "SVM ve MLP farklı büyüklükteki alanları dengelemek için "
                "StandardScaler kullanır; "
                "ağaçlar ölçeklenmez ve Cross-Validationda her katın dönüşümü "
                "ayrı öğrenilmiştir."
            )
        with tabs[3]:
            state = evidence["models"][results.model("svc", "full").model_id]["preprocessing"]
            text_table(
                [
                    {
                        "Özellik": feature_label(name),
                        "Önce": "Nominal alan",
                        "Sonra · One-Hot Encoding sütunu": len(levels),
                        "Kategoriler": ", ".join(category(name, level) for level in levels),
                    }
                    for name, levels in zip(CATEGORICAL, state["categories"], strict=True)
                ],
                ["Özellik", "Önce", "Sonra · One-Hot Encoding sütunu", "Kategoriler"],
            )
            st.write(
                "Kategorilere sayısal uzaklık yüklenmemesi için One-Hot Encoding"
                " kullanıldı; "
                "bilinmeyen kategori kayıtlı ignore kuralıyla işlenir, yeni "
                "öğrenme yapılmaz."
            )
        with tabs[4]:
            balance = store.table(f"{EDA_DIR}/tables/class_balance.csv")
            data = pd.DataFrame(
                [
                    {
                        "Sınıf": TARGETS[int(r.Revenue)],
                        "Durum": state,
                        "Oturum": int(r.sessions),
                        "Adet": integer(r.sessions),
                    }
                    for r in balance.itertuples()
                    for state in ("Önce", "Sonra")
                ]
            )
            plot = (
                alt.Chart(data)
                .mark_bar()
                .encode(
                    x=alt.X("Sınıf:N", title=None, axis=alt.Axis(labelAngle=0)),
                    xOffset="Durum:N",
                    y=alt.Y("Oturum:Q", axis=alt.Axis(labelExpr=plots.COUNT)),
                    color=alt.Color(
                        "Durum:N",
                        scale=alt.Scale(domain=["Önce", "Sonra"], range=["#516579", "#007D74"]),
                    ),
                    tooltip=["Sınıf:N", "Durum:N", "Adet:N"],
                )
            )
            show(plots.style(plot.properties(height=230)))
            st.caption(
                "Önce ve sonra sınıf sayıları aynıdır: "
                + " / ".join(integer(v) for v in balance.sessions)
                + "; Class Weighting gözlem üretmediği için dağılım değişmedi."
            )
            st.write(
                "Tree/SVM/Forest'ta ağırlıksız ve class_weight='balanced'; "
                "MLP'de ağırlıksız ve "
                "öğrenme hedeflerinden compute_sample_weight karşılaştırıldı; "
                "SMOTE/SMOTENC uygulanmadı."
            )
            selected = [r for r in evidence["selected"] if r["feature_set"] == "full"]
            text_table(
                [
                    {
                        "Model": MODELS[r["family"]],
                        "Seçilen ağırlık": "Dengeli"
                        if r["weighting"] == "balanced"
                        else "Ağırlıksız",
                    }
                    for r in selected
                ],
                ["Model", "Seçilen ağırlık"],
            )


def modeling_details(results, evidence):
    inputs = results.contract["inputs"]
    candidates = [c for c in evidence["candidates"] if c["feature_set"] == "full"]
    st.write(
        f"{integer(inputs['training_rows'])} Training Set / "
        f"{integer(inputs['holdout_rows'])} bağımsız Test Set; "
        f"5 donmuş grup duyarlı kat, tohum 42; bu görünümde {len(candidates)} aday "
        f"ve {len(candidates) * 5} kat sonucu."
    )
    st.write(
        "Önceden belirlenmiş sınırlı aday listesi özel deney "
        "yürütücüsüyle tarandı; "
        "bir GridSearchCV çağrısı yapılmadı. Seçim: Average Precision, "
        "eşitlikte F1-score, Recall ve sabit kimlik."
    )
    family = st.selectbox(
        "Algoritma ve kayıtlı parametreleri",
        list(MODELS),
        format_func=MODELS.get,
        key="final_modeling_family",
    )
    st.write(terminology(LOGIC[family]))
    spec = results.model(family, "full")
    text_table(
        [
            {
                "Ayar": c["base"],
                "Ağırlık": "Dengeli" if c["weighting"] == "balanced" else "Ağırlıksız",
                "Denenen parametreler": str(c["params"]),
                "Seçildi": "Evet" if c["candidate_id"] == spec.model_id else "Hayır",
            }
            for c in candidates
            if c["family"] == family
        ],
        ["Ayar", "Ağırlık", "Denenen parametreler", "Seçildi"],
    )
    st.write("**Seçilen modelin gerçek parametreleri**")
    st.json(spec.parameters)
    st.caption(STATUS_TR[spec.optimization_status])


def comparison(store, results):
    primary = results.primary
    heading(
        "Model Karşılaştırması",
        "Hangi algoritma daha başarılı ve neden?",
        "Birincil model, Test Set görülmeden Cross-Validation ile seçildi; seçim değişmez.",
    )
    evidence = analysis(store)
    if evidence is None:
        return
    rows = combined_rows(results, evidence, "full")
    ui.metrics(
        [
            (
                "Birincil model",
                MODELS[primary["family"]],
                "Eğitimde Average Precision (AP) ile seçildi",
            ),
            ("Accuracy", percent(primary["accuracy"]), "Test Set içinde doğru kararların payı"),
            ("ROC-AUC", number(primary["roc_auc"]), "İki sınıfı sıralamayla ayırma başarısı"),
        ],
        columns=3,
    )
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.subheader("Alışverişçileri hangi model daha iyi sıralıyor?")
        metric_bar(rows, "average_precision")
        st.caption(
            "Average Precision (AP), alışveriş yapanların skor "
            "sıralamasında öne taşınmasını özetler."
        )
    with right:
        st.subheader("Birincil model · Confusion Matrix")
        show(plots.confusion(primary))
        st.caption(
            f"{integer(primary['fn'])} alışveriş kaçırıldı; "
            f"{integer(primary['fp'])} yanlış alarm oluştu."
        )
    st.write(
        f"**Doğru karar: {integer(primary['tn'] + primary['tp'])} / "
        f"{integer(primary['rows'])}.** "
        f"**Yakalanan alışverişçi: {integer(primary['tp'])} / "
        f"{integer(primary['support_1'])}** "
        f"({percent(primary['recall'])} Recall). "
        "Bu ölçüler aynı bağımsız Test Set oturumlarına aittir."
    )
    dummy = next(r for r in rows if r["family"] == "dummy")
    st.caption(
        f"Dummy Classifier: Accuracy {percent(dummy['accuracy'])}, "
        f"bulunan alışveriş {dummy['tp']}; "
        "her ölçütte aynı model üstün değildir. PageValues zamanlaması "
        "ve dış veriye genelleme belirsizdir."
    )
    with st.expander("Zorunlu karşılaştırma tablosu · Accuracy, Precision, Recall, F1, ROC-AUC"):
        table(rows, ["accuracy", "precision", "recall", "f1", "roc_auc"])
        st.caption(
            "Teal hücreler gözlenen en yüksek değerleri ve eşitlikleri "
            "gösterir; tablo yeni model seçmez."
        )
    with st.expander("Bütün modellerin ortak ROC grafiği"):
        show(plots.curves(store.document(f"{EVAL_DIR}/roc_points.json"), results, "full", "roc"))
        st.caption(
            "Beş modelin tüm özgün noktaları aynı Test Set içinde gösterilir; "
            f"birincil modelin ROC-AUC değeri {number(primary['roc_auc'])}."
        )
    with st.expander("Yöntem, Hyperparameter Tuning ve ek ölçütler"):
        modeling_details(results, evidence)
        table(rows, ["average_precision", "mcc", "specificity", "kappa", "balanced_accuracy"])
        key = st.selectbox(
            "Ayrıntıdaki karşılaştırma ölçütü",
            list(LABELS),
            index=5,
            format_func=LABELS.get,
            key="final_metric",
        )
        metric_bar(rows, key)
        st.caption(HELP[key])
    with st.expander(
        "Model inceleme · Confusion Matrix, Classification Report ve Feature Importance"
    ):
        detail(store, results, embedded=True)
    st.caption(
        "Oturum özetleri erken tahmini kanıtlamaz; Feature Importance "
        "nedensellik değildir. "
        "Skorlar kalibre edilmedi, MLP kayıtlı öğrenme bütçesinde "
        "yakınsamadan durdu."
    )


def detail(store, results, *, embedded=False):
    current = st.session_state.get("detail_family", "forest")
    if not embedded:
        heading(
            "Model Detayı",
            f"{MODELS[current]} hangi hataları yapıyor?",
            "Aynı bağımsız Test Sette doğal kararlar · 17 özellik",
        )
    family = st.selectbox(
        "İncelenecek model", list(MODELS), index=3, format_func=MODELS.get, key="detail_family"
    )
    evidence = analysis(store)
    if evidence is None:
        return
    row = next(r for r in results.metrics if r["family"] == family and r["feature_set"] == "full")
    record = evidence["models"][row["model_id"]]
    st.caption(STATUS_TR[row["optimization_status"]])
    left, right = st.columns(2)
    with left:
        st.subheader("Confusion Matrix · adet")
        show(plots.confusion(row))
        st.caption(
            f"{row['tp']} doğru alışveriş, {row['fp']} yanlış alarm; "
            f"toplam {integer(row['rows'])} oturum."
        )
    with right:
        st.subheader("Confusion Matrix · satır yüzdeleri")
        show(normalized_matrix(row, record))
        st.caption(
            f"Satır paydaları {integer(row['support_0'])} / {integer(row['support_1'])}; "
            f"alışveriş duyarlılığı {percent(row['recall'])}."
        )
    with st.expander("Classification Report"):
        report = record["classification_report"]
        labels = {
            "0": TARGETS[0],
            "1": TARGETS[1],
            "macro avg": "Macro Average",
            "weighted avg": "Weighted Average",
        }
        text_table(
            [
                {
                    "Sınıf / özet": label,
                    "Precision": percent(report[k]["precision"]),
                    "Recall": percent(report[k]["recall"]),
                    "F1-score": number(report[k]["f1-score"]),
                    "Support": integer(report[k]["support"]),
                }
                for k, label in labels.items()
            ],
            ["Sınıf / özet", "Precision", "Recall", "F1-score", "Support"],
        )
        if record["undefined_positive_precision"]:
            st.warning(
                "Alışveriş kararı yok: pozitif Precision tanımsızdır; kayıtlı "
                "zero_division=0 kuralı uygulanır."
            )
    if family in ("tree", "forest"):
        st.subheader("Feature Importance · özgün değişkenler")
        importance_chart(record)
    else:
        st.caption(
            "Bu yöntem için ağaç tabanlı Feature Importance uygulanamaz; boş grafik üretilmez."
        )
