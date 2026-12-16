"""One submitted session, five saved models, no training."""

import streamlit as st

from shopsense.dashboard_final_common import MODELS, TARGETS, feature_label, heading, text_table
from shopsense.dashboard_inference import predict
from shopsense.dashboard_schema import EXAMPLES, FIELDS, session_frame
from shopsense.dashboard_tr import (
    FEATURE_HELP,
    category,
    number,
    parse_number,
)
from shopsense.schema import DataError

PROFILES = {
    "Kısa ziyaret": EXAMPLES["Brief browsing"]
    | {
        "ProductRelated": 1,
        "ProductRelated_Duration": 8.0,
        "BounceRates": 0.18,
        "ExitRates": 0.20,
        "PageValues": 0.0,
    },
    "Ürün araştırıyor": EXAMPLES["Brief browsing"].copy(),
    "Yoğun ilgi": EXAMPLES["Extended browsing"].copy(),
}
PROFILE_HELP = {
    "Kısa ziyaret": "Tek ürün sayfası ve kısa etkileşim içeren sentetik bir ziyaret.",
    "Ürün araştırıyor": "Birkaç ürün sayfası arasında gezinen sentetik bir ziyaret.",
    "Yoğun ilgi": "Daha çok ürün sayfası ve daha uzun etkileşim içeren sentetik bir ziyaret.",
}
BASIC = {"ProductRelated", "VisitorType"}


def defaults():
    return {
        f"live_{f.name}": value
        if f.kind == "category"
        else number(value, 0 if f.kind == "count" else 4)
        for f in FIELDS
        for value in [PROFILES[st.session_state.get("live_profile", "Kısa ziyaret")][f.name]]
    }


def change_profile():
    st.session_state.update(defaults())
    invalidate()


def invalidate():
    st.session_state.pop("live_results", None)


def submitted_values(mode="full"):
    if mode != "full":
        raise DataError("Bu arayüz yalnız 17 özellikli modelleri gösterir")
    values = {}
    for f in FIELDS:
        if mode != "full" and f.name == "PageValues":
            continue
        value = st.session_state[f"live_{f.name}"]
        values[f.name] = (
            value if f.kind == "category" else parse_number(value, count=f.kind == "count")
        )
    session_frame(values, mode)  # Validate everything before any of the five calls.
    return values


def fields(names):
    columns = st.columns(2)
    chosen = [f for f in FIELDS if f.name in names]
    for i, f in enumerate(chosen):
        with columns[i % 2]:
            if f.kind == "category":
                st.selectbox(
                    feature_label(f.name),
                    f.choices,
                    key=f"live_{f.name}",
                    format_func=lambda value, name=f.name: category(name, value),
                    help=FEATURE_HELP[f.name],
                    on_change=invalidate,
                )
            else:
                st.text_input(
                    feature_label(f.name),
                    key=f"live_{f.name}",
                    help=FEATURE_HELP[f.name] + " Türkçe sayı biçimi: 1.200,50.",
                    on_change=invalidate,
                )


def live(store, results):
    heading(
        "Canlı Demo",
        "Bu ziyaretçi alışveriş yapar mı?",
        "Aynı sentetik oturumu beş kayıtlı modelle karşılaştırın.",
    )
    st.selectbox(
        "Sentetik hazır profil", list(PROFILES), key="live_profile", on_change=change_profile
    )
    st.caption(PROFILE_HELP[st.session_state["live_profile"]])
    for key, value in defaults().items():
        st.session_state.setdefault(key, value)
    fields(BASIC)
    with st.expander("Gelişmiş ayarlar · diğer girdiler"):
        fields({f.name for f in FIELDS} - BASIC)
        st.caption("Buradaki değerler profilin tam giriş vektörüdür; rastgele girdi üretilmez.")
    submit = st.button("Tahmin Et", type="primary", key="live_predict", width="stretch")
    if submit:
        st.session_state.pop("live_results", None)
        try:
            values = submitted_values()
            outputs = [predict(values.copy(), family, "full", store) for family in MODELS]
            st.session_state["live_results"] = ("full", values, outputs)
        except (DataError, ValueError, TypeError):
            st.error(
                "Tahmin tamamlanamadı. Tam sayı alanlarını, sonlu sayıları ve 0–1"
                " oran sınırlarını kontrol edin. "
                "Tüm 17 alan geçerli olmalıdır; eksik bilgi "
                "varsayımla doldurulmaz."
            )
    saved = st.session_state.get("live_results")
    if saved:
        try:
            if saved[1] != submitted_values():
                invalidate()
                saved = None
        except (DataError, ValueError, TypeError):
            invalidate()
            saved = None
    if saved:
        rows = []
        for p in saved[2]:
            rows.append(
                {
                    "Model": MODELS[p.family],
                    "Tahmin": TARGETS[p.predicted_class],
                    "Model Score": number(p.score, 6, signed=p.score_kind == "decision_margin"),
                }
            )
        text_table(rows, ["Model", "Tahmin", "Model Score"])
        if any(p.optimization_status == "BUDGET_CAPPED" for p in saved[2]):
            st.caption("MLP kayıtlı öğrenme bütçesinde durdu; yakınsamış değildir.")
        st.caption(
            "SVM karar skoru olasılık değildir ve diğer skorlarla aynı ölçeğe konulamaz. "
            "Diğer modellerin Revenue=1 skorları kalibre edilmemiştir; "
            "gelecekteki satın almaya garanti vermez. "
            "Kararlar modelin doğal predict çıktısıdır; eşik ayarlanmaz. "
            "Girdi değiştiğinde bu sonuçlar geçersiz kılınır."
        )
        if any(p.warnings for p in saved[2]):
            st.warning(
                "Öğrenmede görülmemiş kategori için kayıtlı One-Hot Encoding bilinmeyen "
                "kategori kuralı kullanıldı."
            )
