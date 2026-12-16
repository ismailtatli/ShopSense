"""Presentation-only visual system for the four-page ShopSense dashboard."""

MODEL_COLORS = {
    "tree": "#B7793F",
    "svc": "#5279B7",
    "mlp": "#8A70B4",
    "forest": "#078F7F",
    "dummy": "#8795A6",
}

CSS = """<style>
:root{--ss-navy:#142D43;


--ss-ink:#172E40;


--ss-accent:#078F7F;


--ss-muted:#607386;



 --ss-border:#DEE7EA;


--ss-paper:#FFFFFF;


--ss-bg:#F7F9FA;


--ss-soft:#EAF6F3;


}
html,
body,
[class*='css'],
[data-testid='stApp']{font-family:Inter,
-apple-system,
BlinkMacSystemFont,
'Segoe UI',
sans-serif;


}
[data-testid='stAppViewContainer']{background:var(--ss-bg);


}
[data-testid='stHeader']{background:transparent;


}
.block-container{max-width:1340px;


padding-top:1.65rem;


padding-bottom:3.2rem;


}
[data-testid='stSidebar']{background:#132B40;


color:#E7F1F4;


}
[data-testid='stSidebar'] [data-testid='stMarkdownContainer'] p,
[data-testid='stSidebar'] label,[data-testid='stSidebar'] span{color:#D6E5EC;


}
[data-testid='stSidebar'] [data-testid='stRadio'] label[data-checked='true']{background:#23465B;


}
[data-testid='stSidebar'] [data-testid='stRadio'] label{border-radius:9px;


}
[data-testid='stSidebar'] hr{border-color:#355168;


}
.ss-sidebar-brand{font-size:28px;


font-weight:760;


letter-spacing:-1px;


color:#fff;


margin:14px 0 2px;


}
.ss-sidebar-deck{color:#B9CED8;


font-size:12px;


line-height:1.65;


margin:0 0 20px;


}
.ss-donut-legend{display:flex;


justify-content:center;


gap:23px;


align-items:center;



 flex-wrap:wrap;


margin:2px 0 10px;


padding:0 8px;


color:#475E72;


font-size:12px;


}
.ss-donut-legend span{display:inline-flex;


align-items:center;


gap:7px;


white-space:nowrap;


}
.ss-legend-dot{display:inline-block;


width:11px;


height:11px;


border-radius:50%;


flex-shrink:0;


}
.ss-legend-dot.no-purchase{background:#23455D;


}
.ss-legend-dot.purchase{background:#078F7F;


}
.ss-lead{font-size:15px;


line-height:1.6;


color:#607386;


max-width:860px;


margin:0 0 12px;


}
.st-key-ss_en_workspace h1{font-size:clamp(1.75rem,2.4vw,2.25rem);


font-weight:760;



 letter-spacing:-.045em;


line-height:1.16;


color:#142D43;


margin:2px 0 8px;


}
.st-key-ss_en_workspace h2{font-size:1.22rem;


letter-spacing:-.023em;


margin-top:14px;


color:#142D43;


}
.st-key-ss_en_workspace h3{font-size:1.02rem;


color:#142D43;


}
.st-key-ss_en_workspace p{line-height:1.55;


}
.ss-metrics{display:grid;


grid-template-columns:repeat(3,minmax(0,1fr));


gap:12px;


margin:14px 0 22px;


}
.ss-metric{padding:12px 15px;


background:#fff;


border:1px solid #DEE7EA;


border-radius:13px;



 box-shadow:0 3px 14px #17354907;


min-height:88px;


}
.ss-metric .label{font-size:11px;


letter-spacing:.75px;


text-transform:uppercase;


font-weight:750;


color:#607386;


}
.ss-metric .value{font-size:25px;


font-weight:760;


line-height:1.25;


color:#142D43;



 margin:8px 0 3px;


font-variant-numeric:tabular-nums;


letter-spacing:-.8px;


}
.ss-metric:first-child .value{color:#078F7F;


}
.ss-metric .detail{font-size:12px;


color:#607386;


line-height:1.35;


}
.ss-section-title{font-size:11px;


font-weight:770;


letter-spacing:1.7px;


color:#607386;



 text-transform:uppercase;


margin:12px 0 8px;


}
.ss-feature-grid{display:grid;


grid-template-columns:repeat(4,minmax(0,1fr));


gap:11px;


margin:12px 0 19px;


}
.ss-feature{background:#fff;


border:1px solid #DEE7EA;


padding:16px 15px 17px;


border-radius:11px;


min-height:98px;


}
.ss-feature b{font-size:13px;


color:#142D43;


display:block;


margin-bottom:6px;


}
.ss-feature span{font-size:12px;


color:#607386;


line-height:1.5;


display:block;


}
.ss-steps{display:grid;


grid-template-columns:repeat(5,minmax(0,1fr));


gap:9px;


margin:18px 0;


}
.ss-step{background:#fff;


border:1px solid #DEE7EA;


border-radius:11px;


padding:13px 11px;


min-height:116px;


}
.ss-step .no{display:inline-block;


color:#078F7F;


font-weight:800;


font-size:12px;


margin-bottom:11px;


}
.ss-step b{display:block;


font-size:13px;


line-height:1.35;


color:#142D43;


margin-bottom:5px;


}
.ss-step span{display:block;


color:#607386;


font-size:12px;


line-height:1.45;


}
.ss-split{display:grid;


grid-template-columns:4fr 1fr;


gap:6px;


margin:12px 0 8px;


}
.ss-split div{padding:15px;


border-radius:10px;


background:#E1F2EE;


color:#15463F;


}
.ss-split div:last-child{background:#EDF0F5;


color:#344B61;


}
.ss-split strong{font-size:23px;


display:block;


font-variant-numeric:tabular-nums;


}
.ss-split small{font-size:12px;


display:block;


margin-top:3px;


}
.ss-table-wrap{width:100%;


overflow-x:auto;


border:1px solid #DEE7EA;


border-radius:12px;


background:#fff;


margin:12px 0;


}
.ss-table{border-collapse:separate;


border-spacing:0;


width:100%;


font-size:13px;


}
.ss-table th{text-align:right;


color:#50657A;


background:#ECF1F4;


font-weight:720;


font-size:12px;



 padding:9px 9px;


white-space:normal;


overflow-wrap:anywhere;


border-bottom:1px solid #DEE7EA;


}
.ss-table th:first-child,.ss-table td:first-child{text-align:left;


}
.ss-table td{text-align:right;


color:#243C50;


padding:9px 9px;


white-space:normal;


overflow-wrap:anywhere;



 border-bottom:1px solid #EEF1F3;


font-variant-numeric:tabular-nums;


}
.ss-table tr:last-child td{border-bottom:0;


}
.ss-table tr:hover td{background:#F7FAFA;


}
.ss-table .primary td:first-child{font-weight:800;


color:#067B6E;


border-left:3px solid #078F7F;


}
.ss-table .reference td{color:#728394;


background:#FAFBFC;


}
.ss-table .best{font-weight:770;


color:#067B6E;


background:#EAF6F3;


}
.ss-note{background:#EDF6F4;


border-left:3px solid #078F7F;


padding:13px 15px;



 border-radius:0 8px 8px 0;


margin:12px 0;


color:#244A48;


font-size:13px;


line-height:1.55;


}
.ss-note.warning{background:#FBF6EE;


border-color:#D69D49;


color:#6A4B26;


}
.ss-matrix{display:grid;


grid-template-columns:88px repeat(2,minmax(0,1fr));


gap:7px;



 margin:12px 0;


max-width:560px;


}
.ss-matrix .caption{font-size:11px;


color:#607386;


text-align:center;


align-self:center;


}
.ss-matrix .val{padding:12px 8px;


border-radius:10px;


text-align:center;


background:#E1F2EE;


}
.ss-matrix .val.miss{background:#F9E7E1;


}
.ss-matrix .val b{display:block;


font-size:25px;


font-variant-numeric:tabular-nums;


color:#142D43;


}
.ss-matrix .val span{display:block;


font-size:11px;


color:#536D72;


}
.ss-footer{font-size:11px;


color:#738393;


border-top:1px solid #DEE7EA;


padding-top:15px;


margin-top:36px;



 display:flex;


justify-content:space-between;


gap:12px;


flex-wrap:wrap;


}
.st-key-ss_en_workspace [data-testid='stExpander']{background:#fff;


border:1px solid #DEE7EA;


border-radius:10px;


}
.st-key-ss_en_workspace [data-testid='stMetric']{background:#fff;


border:1px solid #DEE7EA;


border-radius:12px;


padding:15px;


}
.st-key-ss_en_workspace [data-testid='stVerticalBlock']{row-gap:.5rem;


}
.st-key-ss_en_workspace .stButton button[kind='primary']{background:#078F7F;


border-color:#078F7F;



 border-radius:9px;


font-weight:700;


min-height:45px;


}
.st-key-ss_en_workspace .stButton button[kind='primary']:hover{background:#057667;


border-color:#057667;


}
.st-key-ss_en_workspace [data-testid='stDataFrame']{border-radius:10px;


overflow:hidden;


}
@media(max-width:1080px){.block-container{padding:1.15rem 1.15rem 2.5rem;


}
.ss-feature-grid{grid-template-columns:repeat(2,minmax(0,1fr));


}
.ss-steps{grid-template-columns:repeat(3,minmax(0,1fr));


}.ss-metric{padding:14px;


}}
@media(max-width:690px){.ss-metrics{grid-template-columns:repeat(2,minmax(0,1fr));


}
.ss-feature-grid{grid-template-columns:1fr;


}.ss-steps{grid-template-columns:1fr 1fr;


}
.ss-metric .value{font-size:24px;


}.ss-split{grid-template-columns:1fr;


}}

.ss-table{table-layout:auto;


}
.ss-table th.text,.ss-table td.text{text-align:left;


white-space:normal;


overflow-wrap:anywhere;


}
.ss-table th.numeric,.ss-table td.numeric{text-align:right;


white-space:nowrap;


}
.ss-table th{line-height:1.35;


}
.ss-matrix small{display:block;


font-size:10px;


line-height:1.4;


color:#536D72;


margin-top:5px;


}
.ss-algorithms,.ss-metric-help{display:grid;


grid-template-columns:repeat(2,minmax(0,1fr));


gap:10px 22px;


margin:8px 0 12px;


}
.ss-algorithms b,.ss-metric-help b{display:block;


color:#172E40;


font-size:13px;


}
.ss-algorithms span,.ss-metric-help span{display:block;


color:#607386;


font-size:12px;


line-height:1.5;


margin-top:2px;


}
.ss-metric-help{grid-template-columns:repeat(3,minmax(0,1fr));


gap:8px 16px;


}
.st-key-ss_en_workspace [data-testid='stCaptionContainer']{line-height:1.5;


}
.st-key-ss_en_workspace [data-testid='stVegaLiteChart']{min-width:0;


}
@media(max-width:1100px){.ss-metric .value{font-size:23px;


}.ss-table{font-size:12px;


}.ss-table th{font-size:11px;


}}
@media(max-width:750px){.ss-algorithms,.ss-metric-help{grid-template-columns:1fr;


}}
.ss-algorithms span{font-size:13px;line-height:1.6;}
.ss-algorithms{gap:16px 24px;}
</style>
"""
