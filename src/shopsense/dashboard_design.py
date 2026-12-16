"""ShopSense Design System v3.0: presentation tokens, never scientific policy."""

VERSION = "5.0"
COLORS = {
    "navy": "#102A43",
    "ink": "#19344B",
    "teal": "#007D74",
    "muted": "#516579",
    "surface": "#F3F6F8",
    "paper": "#FFFFFF",
    "border": "#DCE4EB",
    "amber": "#99631B",
    "error": "#A43834",
}
PALETTE = {
    "tree": "#A86B1D",
    "svc": "#3C65A4",
    "mlp": "#7F5AA2",
    "forest": COLORS["teal"],
    "dummy": "#64788D",
}
SPACING = (4, 8, 12, 16, 24, 32)
NAV = {
    "Executive Overview": "Genel Bakış",
    "Prediction Lab": "Tahmin Laboratuvarı",
    "Academic Analysis Center": "Akademik Analiz",
}

CSS = """<style>
/* One root layout selector; all component styling is owned/scoped. No controls are hidden. */
.block-container{max-width:1420px;padding:1rem 2rem 3rem;}
.st-key-ss_workspace{color:#19344b;}
.st-key-ss_workspace h1{font-size:1.65rem;line-height:1.25;letter-spacing:-.02em;
 padding-top:0;padding-bottom:.25rem;}
.st-key-ss_workspace h2{font-size:1.35rem;letter-spacing:-.02em;}
.st-key-ss_workspace h3{font-size:1.1rem;}
.st-key-ss_workspace p{line-height:1.55;}
.st-key-ss_navigation{padding:2px 0 12px;border-bottom:1px solid #dce4eb;}
.st-key-ss_navigation button{border:0;border-radius:7px;font-weight:600;min-height:38px;}
.st-key-ss_navigation button:focus-visible{outline:2px solid #007d74;outline-offset:3px;}
.ss-brandbar{color:#102a43;display:flex;align-items:baseline;justify-content:space-between;
 gap:12px;flex-wrap:wrap;padding:6px 0 14px;border-bottom:2px solid #102a43;}
.ss-brandname{font-size:24px;font-weight:700;letter-spacing:-.8px;}
.ss-brandbar p{margin:0;font-size:14px;color:#516579;}
.ss-brandcontext{font-size:13px;color:#516579;}
.ss-eyebrow{font-size:13px;color:#516579;margin:8px 0 4px;}
.ss-caption{font-size:14px;color:#516579;line-height:1.5;margin:3px 0;}
.ss-summary-inline{font-size:14px;color:#516579;border-bottom:1px solid #dce4eb;
 padding:6px 0 10px;line-height:1.5;}
.ss-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:0;
 border-block:1px solid #dce4eb;}
.ss-grid-three{grid-template-columns:repeat(3,minmax(0,1fr));}
.ss-grid-six{grid-template-columns:repeat(6,minmax(0,1fr));gap:0;background:white;
 border-top:1px solid #dce4eb;border-bottom:1px solid #dce4eb;margin:8px 0 14px;}
.ss-grid-six .ss-metric{background:transparent;border:0;border-right:1px solid #dce4eb;
 border-radius:0;padding:12px;}.ss-grid-six .ss-metric:last-child{border-right:0;}
.ss-grid-six .value{font-size:24px;}.ss-grid-six .detail{font-size:13px;}
.st-key-academic_navigation{border-bottom:1px solid #dce4eb;padding:4px 0 12px;}
.st-key-academic_navigation button{font-size:14px;min-height:38px;}
.ss-session{border-left:4px solid #007d74;background:white;padding:22px 26px;
 border-radius:0 10px 10px 0;margin:8px 0 16px;}
.ss-session h3{margin:0 0 8px;}.ss-session p{margin:6px 0;line-height:1.6;}
.ss-preprocess{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;}
.ss-preprocess section{border-top:3px solid #007d74;padding:12px 0;}
.ss-preprocess h3{margin:0 0 8px;}.ss-preprocess p{font-size:15px;}
.ss-metric{background:transparent;border:0;border-right:1px solid #dce4eb;
 border-radius:0;padding:14px 18px;
 min-width:0;font-variant-numeric:tabular-nums;}
.ss-metric:last-child{border-right:0;}
.ss-metric .label{color:#516579;font-size:14px;font-weight:550;line-height:1.4;}
.ss-metric .value{font-size:30px;font-weight:700;letter-spacing:-1px;line-height:1.3;color:#102a43;}
.ss-metric .detail{font-size:13px;color:#516579;margin-top:3px;}
.ss-primary .value{color:#007d74;}
.ss-panel{background:white;border:1px solid #dce4eb;border-radius:4px;padding:20px;}
.ss-panel h3{margin:0 0 10px;color:#102a43;}.ss-panel p{margin:5px 0;font-size:15px;}
.ss-scenario{min-height:190px;padding:14px;}
.ss-scenario h3{font-size:16px;}.ss-scenario p{font-size:14px;}
.ss-insight{border-left:3px solid #007d74;padding:3px 0 3px 16px;margin:12px 0;}
.ss-insight h3{margin:0 0 5px;}.ss-insight p{margin:0;color:#344f65;font-size:15px;}
.ss-note{background:#faf5eb;border:1px solid #e7d7b9;border-radius:8px;padding:13px 16px;
 color:#68491c;font-size:14px;line-height:1.5;}
.ss-evidence{font-size:12px;color:#516579;margin-top:10px;overflow-wrap:anywhere;}
.ss-model{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;
 padding:12px 16px;border-radius:8px;background:#e8f2f0;color:#164d48;font-size:14px;}
.ss-model strong{font-size:16px;}.ss-tag{border:1px solid #c0d2d8;border-radius:5px;
 padding:3px 7px;font-size:12px;line-height:1.4;display:inline-block;}
.ss-outcomes{display:flex;gap:18px;flex-wrap:wrap;padding:12px 0;border-top:1px solid #dce4eb;
 border-bottom:1px solid #dce4eb;margin:14px 0;}
.ss-outcomes strong{display:block;font-size:24px;color:#102a43;font-variant-numeric:tabular-nums;}
.ss-outcomes span{font-size:14px;color:#516579;}
.ss-result{border:1px solid #bfd5d0;background:white;border-radius:12px;overflow:hidden;}
.ss-result-head{background:#102a43;color:#e4efef;padding:14px 18px;font-size:14px;}
.ss-result-body{padding:18px;}.ss-result-class{font-size:26px;font-weight:700;letter-spacing:-.6px;
 color:#007d74;line-height:1.3;}.ss-result-score{font-size:29px;font-weight:650;color:#102a43;
 font-variant-numeric:tabular-nums;margin:5px 0;}
.ss-result-body p{font-size:14px;color:#516579;margin:6px 0;}
.ss-status{font-size:13px;padding:10px 18px;background:#f3f6f8;color:#344f65;}
.ss-status-warning{background:#faf5eb;color:#68491c;}
.ss-summary{display:flex;flex-wrap:wrap;gap:10px 24px;border-bottom:1px solid #dce4eb;
 padding:10px 0;margin-bottom:12px;}
.ss-summary span{color:#516579;font-size:13px;}.ss-summary strong{display:block;font-size:16px;
 color:#19344b;overflow-wrap:anywhere;}
.ss-step{display:flex;gap:10px;align-items:baseline;margin:6px 0 10px;}
.ss-step b{font-size:12px;background:#e2eeeb;color:#00675f;border-radius:5px;padding:3px 7px;}
.ss-step strong{font-size:15px;color:#19344b;}
.ss-path{margin-left:12px;padding-left:24px;border-left:2px solid #95c0b6;}
.ss-node{position:relative;padding:4px 0 17px;}
.ss-node:before{content:"";position:absolute;left:-31px;top:12px;width:12px;height:12px;
 border:2px solid #f3f6f8;border-radius:50%;background:#007d74;}
.ss-node small{font-size:13px;color:#516579;}.ss-node h3{margin:4px 0;}
.ss-node p{margin:3px 0;font-size:15px;overflow-wrap:anywhere;}
.ss-leaf{background:#e8f2f0;border-radius:8px;padding:14px 18px;margin-top:4px;}
.ss-timeline{counter-reset:stage;margin:16px 0 24px 19px;border-left:2px solid #b4c9cd;
 padding-left:32px;}
.ss-stage{position:relative;padding:0 0 24px;}.ss-stage:before{counter-increment:stage;
 content:counter(stage,decimal-leading-zero);position:absolute;left:-52px;top:0;
 border:3px solid #f3f6f8;
 background:#102a43;color:white;border-radius:8px;font-size:12px;font-weight:700;padding:5px 7px;}
.ss-stage h3{margin:0 0 6px;}.ss-stage p{margin:0;color:#344f65;font-size:15px;}
.ss-stage .ss-branch{display:flex;flex-wrap:wrap;gap:12px;margin-top:12px;}
.ss-branch div{flex:1;min-width:180px;border:1px solid #dce4eb;background:white;border-radius:8px;
 padding:12px 16px;font-size:14px;}.ss-branch strong{display:block;font-size:22px;color:#102a43;}
.ss-choice{padding:12px 14px;border-top:3px solid #007d74;background:#e8f2f0;margin-top:10px;
 border-radius:0 0 8px 8px;font-size:15px;}
.ss-footer{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;
 border-top:1px solid #dce4eb;
 padding-top:16px;margin-top:20px;font-size:13px;color:#516579;}
.ss-empty{border:1px dashed #b9cbd3;border-radius:10px;padding:25px 20px;background:#f8fafb;}
.ss-empty strong{font-size:17px;color:#19344b;}
.ss-empty p{font-size:14px;color:#516579;margin:8px 0 0;}
.ss-tablewrap{overflow:auto;}.ss-table{border-collapse:collapse;width:100%;font-size:14px;
 font-variant-numeric:tabular-nums;background:white;}
.ss-table th{text-align:left;color:#516579;background:#edf2f5;font-weight:600;}
.ss-table td,.ss-table th{padding:10px 12px;border-bottom:1px solid #e1e7ec;white-space:normal;}
.ss-table .ss-positive{color:#006b60;font-weight:700;background:#e8f2f0;}
.ss-table .ss-negative{color:#344f65;background:#f6f8fa;}
@media(max-width:1100px){.block-container{padding:1rem 1.25rem 2rem;}
 .st-key-ss_workspace h1{font-size:1.6rem;}.ss-metric{padding:12px;}.ss-panel{padding:16px;}}
@media(max-width:760px){.ss-grid{grid-template-columns:repeat(2,minmax(0,1fr));}
 .ss-preprocess{grid-template-columns:1fr;}
 .ss-brandbar{padding:12px 16px;}.ss-brandname{font-size:22px;}.ss-metric .value{font-size:27px;}
 .ss-timeline{padding-left:24px;}.ss-stage:before{left:-44px;}}
</style>"""
