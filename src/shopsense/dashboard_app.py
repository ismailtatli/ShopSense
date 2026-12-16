"Four presentation-first screens; only the five full-feature models are exposed."

import streamlit as st

from shopsense import dashboard_components as ui
from shopsense import dashboard_final_pages as pages
from shopsense.dashboard_artifacts import Artifacts
from shopsense.dashboard_pages_live import live
from shopsense.schema import DataError

PAGES = {
    "Veri Seti": pages.summary,
    "Veri Hazırlama": pages.preparation,
    "Model Karşılaştırması": pages.comparison,
    "Canlı Demo": live,
}


def main():
    st.set_page_config(
        page_title="ShopSense · Akademik Veri Madenciliği",
        page_icon=":material/analytics:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    ui.design()
    ui.html("""<style>
.ss-quality-table{table-layout:auto;width:100%;}
.ss-quality-table th,.ss-quality-table td{padding:10px 12px;vertical-align:top;
 white-space:normal;overflow-wrap:anywhere;line-height:1.5;}
.ss-quality-table .text{text-align:left;}
.ss-quality-table .numeric{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums;}
.ss-quality-table th{font-weight:650;min-width:80px;}
</style>""")
    with st.sidebar:
        st.title("ShopSense")
        st.caption("Satın alma niyeti araştırması")
        page = st.radio("Sayfalar", list(PAGES), key="academic_page", label_visibility="collapsed")
        st.divider()
        st.caption("UCI 468 · CC BY 4.0\n\n25 Kasım 2026 · Veri Madenciliği")
    with st.container(key="ss_workspace"):
        try:
            store = Artifacts()
            results = store.results()
            PAGES[page](store, results)
            ui.footer()
        except (DataError, OSError, ValueError, KeyError, TypeError, AssertionError):
            st.error(
                "Doğrulanmış çalışma veya istenen analiz açılamadı. Kaynak dosyalar"
                " eksik ya da değişmiş olabilir; sonuç üretilmedi."
            )
