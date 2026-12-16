"""Model process, comparison, individual evidence and conclusions."""

import altair as alt
import pandas as pd
import streamlit as st

from shopsense import dashboard_components as ui
from shopsense import dashboard_tr_charts as plots
from shopsense.dashboard_artifacts import EVAL_DIR
from shopsense.dashboard_page_common import (
    HELP,
    LABELS,
    analysis,
    heading,
    metric,
    model_bar,
    scope_note,
    scoped,
    show_importance,
)
from shopsense.dashboard_tr import FAMILY_TR, STATUS_TR, integer, number, percent

LOGIC = {
    "tree": "Özellik eşikleriyle ardışık bölünmeler yapar; yaprak çoğunluğuna göre karar verir.",
    "svc": "Standartlaştırılmış girdide RBF çekirdeğiyle ayırıcı sınır "
    "öğrenir; karar marjı olasılık değildir.",
    "mlp": "Katmanlı sinir ağı, ağırlıklarını kayıp üzerinden günceller; "
    "sayısal alanlar ölçeklenir.",
    "forest": "Birden çok karar ağacının çıktılarını birleştirir; tek ağacın "
    "değişkenliğini azaltmayı amaçlar.",
    "dummy": "Özellikleri kullanmadan eğitimdeki çoğunluk sınıfını söyler; "
    "bilimsel temel karşılaştırmadır.",
}


def modeling(store, results, mode):
    heading(
        "Modelleme", "Aynı veri bölmesi, kayıtlı parametre denemeleri ve değişmeyen seçim kuralı."
    )
    st.write(
        "**9.864 geliştirme / 2.466 bağımsız test.** Beş donmuş, tabakalı"
        " ve grup duyarlı eğitim katı; "
        "tohum 42. Özdeş girdili gruplar sınırları geçmez. Ön işleme her "
        "öğrenme katında öğrenildi."
    )
    ui.table(
        [{"Yöntem": FAMILY_TR[k], "Çalışma mantığı": v} for k, v in LOGIC.items()],
        ["Yöntem", "Çalışma mantığı"],
    )
    st.subheader("Gerçek arama ve seçim süreci")
    st.write(
        "Sınırlı ve önceden dondurulmuş aday listesi: dört temel "
        "parametre ayarı × iki ağırlık "
        "stratejisi × iki özellik kümesi × dört ana aile; iki Dummy ile "
        "**66 aday** ve **330 CV kat sonucu**. "
        "Bu özel deney yürütücüsüdür; GridSearchCV çalıştırıldığı iddia edilmez."
    )
    st.write(
        "Birincil ölçüt beş kat ortalama AP; eşitlikte F1, duyarlılık ve "
        "10⁻¹² toleransla aday kimliği. "
        "17 özellikli Random Forest testten önce seçildi. Bağımsız test "
        "model/parametre seçimine katılmadı."
    )
    evidence = analysis(store)
    if evidence is None:
        return
    family = st.selectbox(
        "Algoritma", list(LOGIC), format_func=FAMILY_TR.get, key="modeling_family"
    )
    spec = results.model(family, mode)
    st.write(LOGIC[family])
    candidates = [
        c for c in evidence["candidates"] if c["family"] == family and c["feature_set"] == mode
    ]
    ui.table(
        [
            {
                "Temel ayar": c["base"],
                "Ağırlık": "Dengeli" if c["weighting"] == "balanced" else "Ağırlıksız",
                "Denenen parametreler": str(c["params"]),
                "Seçildi": "Evet" if c["candidate_id"] == spec.model_id else "Hayır",
            }
            for c in candidates
        ],
        ["Temel ayar", "Ağırlık", "Denenen parametreler", "Seçildi"],
    )
    selected = next(c for c in evidence["selected"] if c["candidate_id"] == spec.model_id)
    st.caption(
        f"Seçilen adayın CV AP ortalaması {number(selected['mean_average_precision'])}. "
        f"Son pipeline durumu: {STATUS_TR[spec.optimization_status]}."
    )
    st.subheader("Seçilen pipeline'ın gerçek parametreleri")
    st.json(spec.parameters)
    st.caption(
        "Anahtarlar özgün program parametreleridir. Modelin tamamı "
        "yeniden yüklenebilir; yeni eğitim yapılmaz."
    )
    st.warning(
        "İki son MLP modeli 1.000 epoch bütçesinde sonlu sonuçla durdu; "
        "yakınsamış değildir. "
        "early_stopping=False ve warm_start=False korunur. SVM sınırı "
        "300.000; sonlandırma durumu görünürdür."
    )


def combined_rows(results, evidence, mode):
    return [
        r | {k: evidence["models"][r["model_id"]][k] for k in LABELS if k not in r}
        for r in scoped(results, mode)
    ]


def comparison(store, results, mode):
    heading("Model Karşılaştırma", "On ölçüt, tek tablo; aynı bağımsız testte beş kayıtlı yöntem.")
    scope_note(mode)
    evidence = analysis(store)
    if evidence is None:
        return
    rows = combined_rows(results, evidence, mode)
    data = pd.DataFrame(
        [{"Model": FAMILY_TR[r["family"]], **{LABELS[k]: r[k] for k in LABELS}} for r in rows]
    ).set_index("Model")

    def highlight(column):
        maximum = column.max()
        return [
            "background-color:#DDEFEA;color:#065E54;font-weight:bold"
            if abs(v - maximum) < 1e-12
            else ""
            for v in column
        ]

    styled = data.style.apply(highlight).format(
        {LABELS[k]: lambda v, key=k: metric(v, key) for k in LABELS}
    )
    short = {
        "average_precision": "AP",
        "mcc": "MCC",
        "kappa": "Kappa",
        "balanced_accuracy": "Dengeli doğruluk",
    }
    st.dataframe(
        styled,
        width="stretch",
        height=248,
        column_config={
            LABELS[k]: st.column_config.NumberColumn(
                short.get(k, LABELS[k]), width="small", help=HELP[k]
            )
            for k in LABELS
        },
    )
    st.caption(
        "Teal hücreler bu özellik kümesinde gözlenen en yüksek değeri "
        "gösterir; eşitlikler birlikte vurgulanır. "
        "Tüm ölçütlerde yüksek daha iyidir. Bu tablo testten yeni model "
        "seçmez; AP, trapez PR alanı değildir."
    )
    st.caption("MLP, 1.000 epoch bütçesinde sonlu sonuçla durdu; yakınsamış değildir.")
    key = st.selectbox(
        "Grafikteki ölçüt",
        list(LABELS),
        index=list(LABELS).index("average_precision"),
        format_func=LABELS.get,
        key="final_metric",
    )
    model_bar(rows, key)
    st.caption(HELP[key])
    st.subheader("Bütün modellerin ortak ROC eğrisi")
    st.altair_chart(
        plots.curves(store.document(f"{EVAL_DIR}/roc_points.json"), results, mode, "roc"),
        width="stretch",
        theme=None,
    )
    st.caption(
        "Beş modelin bütün özgün ampirik ROC noktaları korunur. Diyagonal"
        " rastgele sıralamadır; "
        "SVM karar marjı, diğer modeller kalibre edilmemiş sınıf skoru kullanır."
    )
    st.download_button(
        "Türetilmiş ölçütleri JSON olarak indir",
        pd.DataFrame(rows).to_json(orient="records", force_ascii=False),
        file_name="shopsense_sunum_olcutleri.json",
        mime="application/json",
    )


def normalized_matrix(row, record):
    values = record["row_normalized_confusion"]
    data = [
        {"Gerçek": actual, "Tahmin": predicted, "Pay": values[i][j], "Yüzde": percent(values[i][j])}
        for i, actual in enumerate(["Satın alma yok", "Satın alma"])
        for j, predicted in enumerate(["Satın alma yok", "Satın alma"])
    ]
    base = alt.Chart(pd.DataFrame(data)).encode(
        x=alt.X(
            "Tahmin:N",
            title="Modelin kararı",
            sort=["Satın alma yok", "Satın alma"],
            axis=alt.Axis(labelAngle=0),
        ),
        y=alt.Y("Gerçek:N", title="Gerçek sonuç", sort=["Satın alma yok", "Satın alma"]),
    )
    rect = base.mark_rect(stroke="white", strokeWidth=5).encode(
        color=alt.Color(
            "Pay:Q", scale=alt.Scale(domain=[0, 1], range=["#ECF2F6", "#096C65"]), legend=None
        ),
        tooltip=["Gerçek:N", "Tahmin:N", "Yüzde:N"],
    )
    text = base.mark_text(fontSize=19, fontWeight=600).encode(
        text="Yüzde:N",
        color=alt.condition(alt.datum.Pay > 0.5, alt.value("white"), alt.value("#18324C")),
    )
    return plots.style((rect + text).properties(height=270))


def detail(store, results, mode):
    heading(
        "Model Detayı", "Doğal kararlar, sınıf bazında başarı ve kayıtlı modelin özellik kullanımı."
    )
    scope_note(mode)
    evidence = analysis(store)
    if evidence is None:
        return
    family = st.selectbox(
        "İncelenecek model", list(LOGIC), index=3, format_func=FAMILY_TR.get, key="detail_family"
    )
    row = next(r for r in scoped(results, mode) if r["family"] == family)
    record = evidence["models"][row["model_id"]]
    st.caption("Kayıtlı optimizasyon durumu: " + STATUS_TR[row["optimization_status"]])
    left, right = st.columns(2)
    with left:
        st.subheader("Oturum sayıları")
        st.altair_chart(plots.confusion(row), width="stretch", theme=None)
    with right:
        st.subheader("Her gerçek sınıf içinde pay")
        st.altair_chart(normalized_matrix(row, record), width="stretch", theme=None)
    st.caption(
        "Satırlar gerçek, sütunlar model kararıdır. Paydalar: "
        f"satın almama {integer(row['support_0'])}, "
        f"satın alma {integer(row['support_1'])}; toplam {integer(row['rows'])}. "
        f"TP {row['tp']}, FP {row['fp']}, FN {row['fn']}, TN {integer(row['tn'])}. "
        "Yeni eşik seçilmedi."
    )
    st.subheader("Sınıflandırma raporu")
    report = record["classification_report"]
    labels = {
        "0": "Satın alma yok · 0",
        "1": "Satın alma · 1",
        "macro avg": "Makro ortalama",
        "weighted avg": "Destek ağırlıklı ortalama",
    }
    ui.table(
        [
            {
                "Sınıf / özet": label,
                "Kesinlik": percent(report[k]["precision"]),
                "Duyarlılık": percent(report[k]["recall"]),
                "F1": number(report[k]["f1-score"]),
                "Destek": integer(report[k]["support"]),
            }
            for k, label in labels.items()
        ],
        ["Sınıf / özet", "Kesinlik", "Duyarlılık", "F1", "Destek"],
    )
    st.caption(
        "Toplam doğruluk: "
        + percent(report["accuracy"])
        + "; rapor, donmuş dört matris hücresinden türetildi."
    )
    if record["undefined_positive_precision"]:
        st.warning(
            "Model hiç satın alma kararı vermedi. Pozitif kesinlik "
            "tanımsızdır; kayıtlı zero_division=0 kuralıyla 0 gösterilir."
        )
    st.subheader("Özgün değişkenlere toplanmış önem")
    show_importance(record)


def conclusions(store, results, mode):
    heading("Sonuç ve Yorum", "Başarı, hata maliyeti ve bilimsel sınırlar birlikte okunmalıdır.")
    r = results.primary
    cv = next(v for v in results.cv if v["model_id"] == r["model_id"])
    st.write(
        f"**Birincil model: 17 özellikli Random Forest.** Test açılmadan beş kat CV AP "
        f"{number(cv['cv_mean_average_precision'])} ile seçildi. "
        f"Bağımsız test AP {number(r['average_precision'])}, "
        f"ROC-AUC {number(r['roc_auc'])}. Bu sayfa model seçimini değiştirmez."
    )
    evidence = analysis(store)
    if evidence is None:
        return
    rows = combined_rows(results, evidence, mode)
    st.subheader("Ölçüte göre gözlenen avantajlar")
    ui.table(
        [
            {
                "Ölçüt": LABELS[k],
                "En yüksek gözlenen değer": metric(max(r[k] for r in rows), k),
                "Yöntem": ", ".join(
                    FAMILY_TR[r["family"]]
                    for r in rows
                    if abs(r[k] - max(v[k] for v in rows)) < 1e-12
                ),
            }
            for k in ("accuracy", "precision", "recall", "roc_auc", "specificity", "mcc")
        ],
        ["Ölçüt", "En yüksek gözlenen değer", "Yöntem"],
    )
    st.caption(
        ("17" if mode == "full" else "16")
        + " özellikli bağımsız test sonuçları. Farklı hata türleri farklı "
        "yöntemleri öne çıkarabilir; "
        "bu gözlem yeni model/parametre seçimi değildir."
    )
    dummy = next(row for row in rows if row["family"] == "dummy")
    ui.note(
        f"Dummy doğruluk yanılsaması: {percent(dummy['accuracy'])} doğruluk, "
        f"fakat {dummy['tp']} yakalanan satın alma ve {percent(dummy['recall'])} duyarlılık. "
        "Yüksek çoğunluk başarısı, satın alma sınıfını bulmak demek değildir."
    )
    st.subheader("PageValues duyarlılığı")
    st.altair_chart(plots.sensitivity(results), width="stretch", theme=None)
    st.caption(
        "17 ve 16 özellikli modeller, aynı bölmede ayrı CV seçimleriyle "
        "elde edildi. "
        "Bu, sabit parametreli veya nedensel bir özellik çıkarma deneyi "
        "değildir; kapsamlar açıkça ayrılmıştır."
    )
    st.subheader("Random Forest hangi değişkenlere dayanıyor?")
    spec = results.model("forest", mode)
    show_importance(evidence["models"][spec.model_id])
    st.write(
        f"Birincil model {r['support_1']} gerçek satın almanın {r['tp']}'ini buldu; "
        f"{r['fn']}'ini kaçırdı, {r['fp']} yanlış alarm verdi. "
        "İşletme eylemleri için hata maliyeti ve zamanında özellik erişimi "
        "ayrıca değerlendirilmeli; "
        "satış artışı veya finansal getiri ölçülmedi."
    )
    st.subheader("Sınırlamalar")
    st.write(
        "Oturum özetleri erken gerçek zamanlı tahmini kanıtlamaz. "
        "PageValues'ın karar anında erişimi belirsizdir. "
        "Dış veri ve zamansal doğrulama yoktur; özdeş-girdi grupları kişi"
        " kimliği değildir. "
        "Davranışsal vekiller ve adalet incelenmemiş risklerdir. Olasılık"
        " skorları kalibre edilmedi. "
        "İki son MLP sonlu fakat 1.000 epoch sınırında yakınsamamış sonuç"
        " verir. Özellik önemi nedensel açıklama değildir."
    )
