"ShopSense Design System v3: escaped presentation, native controls, local assets."

from __future__ import annotations

from html import escape

import streamlit as st

from shopsense.dashboard_artifacts import Artifacts
from shopsense.dashboard_design import CSS
from shopsense.dashboard_tr import FAMILY_TR, MODE_TR, STATUS_TR, decision, number

DESIGN_VERSION = 5


def html(value):
    st.markdown(value, unsafe_allow_html=True)


def design():
    html(CSS)


def brand():
    html(
        '<div class="ss-brandbar"><div class="ss-brandname">ShopSense</div>'
        "<p>Satın alma niyeti · karşılaştırmalı veri madenciliği</p>"
        '<div class="ss-brandcontext">UCI 468</div></div>'
    )


def header(kicker, title, subtitle):
    html(f'<div class="ss-eyebrow">{escape(kicker)}</div>')
    st.title(title)
    st.write(subtitle)


def note(text):
    html(f'<div class="ss-note">{escape(text)}</div>')


def caption(text):
    html(f'<p class="ss-caption">{escape(text)}</p>')


def metrics(items, *, columns=4):
    """Each item is label, already-formatted value, interpretation; no fake trends."""
    html(
        (
            '<div class="ss-grid ss-grid-six">'
            if columns == 6
            else '<div class="ss-grid ss-grid-three">'
            if columns == 3
            else '<div class="ss-grid">'
        )
        + "".join(
            f'<div class="ss-metric{" ss-primary" if i == 0 else ""}">'
            f'<div class="label">{escape(label)}</div><div class="value">{escape(value)}</div>'
            f'<div class="detail">{escape(detail)}</div></div>'
            for i, (label, value, detail) in enumerate(items)
        )
        + "</div>"
    )


def insight(title, text, *, source=None):
    html(
        f'<div class="ss-insight"><h3>{escape(title)}</h3><p>{escape(text)}</p>'
        + (f'<div class="ss-evidence">Kanıt: {escape(source)}</div>' if source else "")
        + "</div>"
    )


def panel(title, text, *, scenario=False):
    css = "ss-panel ss-scenario" if scenario else "ss-panel"
    html(f'<div class="{css}"><h3>{escape(title)}</h3><p>{escape(text)}</p></div>')


def model_identity(family, mode, *, primary=False):
    html(
        f'<div class="ss-model"><strong>{escape(FAMILY_TR[family])}</strong>'
        f"<span>{escape(MODE_TR[mode])}</span>"
        + (
            '<span class="ss-tag">Geliştirme ÇD ile seçilen birincil model</span>'
            if primary
            else ""
        )
        + "</div>"
    )


def outcome_strip(items):
    html(
        '<div class="ss-outcomes">'
        + "".join(f"<span><strong>{escape(v)}</strong>{escape(k)}</span>" for k, v in items)
        + "</div>"
    )


def guided_step(number_, title):
    html(
        f'<div class="ss-step"><b>{escape(str(number_))}</b><strong>{escape(title)}</strong></div>'
    )


def empty(title, text):
    html(f'<div class="ss-empty"><strong>{escape(title)}</strong><p>{escape(text)}</p></div>')


def error(text):
    st.error(text)
    st.info(
        "Zorunlu alanları ve doğrulanmış yerel dosyaları kontrol edin. "
        "Uygulama dosya indirmez, bilimsel sonuçları onarmaz ve kendiliğinden model eğitmez."
    )


def decision_result(p, *, label="Model çıktısı", novice=False):
    margin = p.score_kind == "decision_margin"
    warning = p.optimization_status == "BUDGET_CAPPED"
    native = decision(p.predicted_class)
    if novice:
        native = "Satın alma bekleniyor" if p.predicted_class else "Satın alma beklenmiyor"
    html(
        '<section class="ss-result" aria-label="Tahmin sonucu">'
        f'<div class="ss-result-head">{escape(label)} · {escape(FAMILY_TR[p.family])}'
        f'<br>{escape(MODE_TR[p.feature_set])}</div><div class="ss-result-body">'
        f'<div class="ss-result-class">{escape(native)}</div>'
        f"<p>{'İşaretli karar marjı' if margin else 'Kalibre edilmemiş olasılık skoru'}</p>"
        f'<div class="ss-result-score">{escape(number(p.score, 6, signed=margin))}</div>'
        "<p>"
        + (
            "SVC karar fonksiyonunun işaretli çıktısıdır; olasılık değildir."
            if margin
            else (
                "Modelin satın alma sınıfı skorudur; gerçekleşecek satın alma"
                " olasılığına dair garanti değildir."
            )
        )
        + '</p></div><div class="ss-status'
        + (" ss-status-warning" if warning else "")
        + f'">{escape(STATUS_TR[p.optimization_status])}</div></section>'
    )
    if p.warnings:
        st.info(
            "Girdide öğrenmede görülmemiş kategori var. Kayıtlı kodlayıcının "
            "bilinmeyen kategori kuralı uygulandı; yeni öğrenme yapılmadı."
        )


def table(rows, columns, *, decision_columns=()):
    """Readable wrapped HTML table for short presentation data; exact raw tables stay native."""
    html(
        '<div class="ss-tablewrap"><table class="ss-table"><thead><tr>'
        + "".join(f'<th scope="col">{escape(c)}</th>' for c in columns)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>"
            + "".join(
                "<td"
                + (
                    (
                        ' class="ss-positive"'
                        if str(row.get(c, "")).endswith("· 1")
                        else ' class="ss-negative"'
                    )
                    if c in decision_columns
                    else ""
                )
                + f">{escape(str(row.get(c, '—')))}</td>"
                for c in columns
            )
            + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def footer():
    html(
        '<div class="ss-footer"><span>ShopSense · Karşılaştırmalı Veri Madenciliği Çalışması</span>'
        "<span>UCI 468 · CC BY 4.0</span></div>"
    )


def downloads(store: Artifacts, directory: str, name: str, key: str):
    a, b = st.columns(2)
    a.download_button(
        "Özgün PNG dosyasını indir",
        store.payload(f"{directory}/figures/{name}.png"),
        file_name=f"shopsense_ozgun_{name}.png",
        mime="image/png",
        key=f"{key}_png",
        width="stretch",
    )
    b.download_button(
        "Özgün vektör PDF dosyasını indir",
        store.payload(f"{directory}/figures/{name}.pdf"),
        file_name=f"shopsense_ozgun_{name}.pdf",
        mime="application/pdf",
        key=f"{key}_pdf",
        width="stretch",
    )
