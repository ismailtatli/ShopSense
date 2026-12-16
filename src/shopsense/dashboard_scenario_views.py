"""Exact synthetic-input differences and presentation of existing audited inference."""

from __future__ import annotations

import math
from decimal import Decimal
from html import escape

from shopsense.dashboard_components import html, insight, table
from shopsense.dashboard_schema import session_frame
from shopsense.dashboard_tr import (
    FAMILY_TR,
    FEATURE_TR,
    MODE_TR,
    category,
    decision,
    integer,
    number,
)
from shopsense.schema import COUNTS, NUMERIC, DataError


def exact(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return format(Decimal(str(value)), ",f").translate(str.maketrans({",": ".", ".": ","}))
    return str(value)


def display_value(name, value):
    return (
        integer(value)
        if name in COUNTS
        else exact(value)
        if name in NUMERIC
        else category(name, value)
    )


def input_differences(a, b, mode):
    columns = session_frame(a, mode).columns
    session_frame(b, mode)
    return tuple(
        {
            "feature": name,
            "Özellik": FEATURE_TR[name],
            "Senaryo A": display_value(name, a[name]),
            "Senaryo B": display_value(name, b[name]),
        }
        for name in columns
        if a[name] != b[name]
    )


def score_difference(a, b):
    if any(
        getattr(a, k) != getattr(b, k) for k in ("model_id", "family", "feature_set", "score_kind")
    ):
        raise DataError("Skor farkı aynı model, kapsam ve skor türünü gerektirir")
    expected = "decision_margin" if a.family == "svc" else "uncalibrated_probability"
    if a.score_kind != expected or not all(math.isfinite(p.score) for p in (a, b)):
        raise DataError("Skor türü veya sonluluk doğrulanamadı")
    if expected != "decision_margin" and any(not 0 <= p.score <= 1 for p in (a, b)):
        raise DataError("Olasılık skoru aralık dışında")
    if any(p.predicted_class not in (0, 1) for p in (a, b)):
        raise DataError("Doğal sınıf kararı geçersiz")
    delta = b.score - a.score
    if not math.isfinite(delta):
        raise DataError("Skor farkı sonlu değil")
    return {
        "difference": delta,
        "class_changed": a.predicted_class != b.predicted_class,
        "score_kind": a.score_kind,
        "model_id": a.model_id,
    }


def scenario_summary(draft, which, *, compact=False):
    if compact:
        html(
            '<div class="ss-summary-inline">'
            + escape(
                f"Senaryo {which} · {draft['ProductRelated']} ürün sayfası · "
                + category("Month", draft["Month"])
                + " · "
                + category("VisitorType", draft["VisitorType"])
            )
            + "</div>"
        )
        return
    html(
        '<div class="ss-summary">'
        + "".join(
            f"<span>{escape(label)}<strong>{escape(str(value))}</strong></span>"
            for label, value in [
                ("Taslak", "Senaryo " + which),
                ("Ürün sayfası", draft["ProductRelated"]),
                ("Ziyaret ayı", category("Month", draft["Month"])),
                ("Ziyaretçi", category("VisitorType", draft["VisitorType"])),
            ]
        )
        + "</div>"
    )


def difference_panel(a, b, inputs_a, inputs_b, mode):
    stats = score_difference(a, b)
    changes = input_differences(inputs_a, inputs_b, mode)
    insight(
        "Sınıf kararı değişti" if stats["class_changed"] else "Sınıf kararı aynı kaldı",
        f"A: {decision(a.predicted_class)}. B: {decision(b.predicted_class)}. "
        f"Aynı {FAMILY_TR[a.family]} için B − A skor farkı "
        + number(stats["difference"], 6, signed=True)
        + (
            " işaretli marj birimi."
            if a.score_kind == "decision_margin"
            else " model skoru birimi."
        )
        + " Girdi farkları nedensel etki veya doğrulanmış iyileşme göstermez.",
    )
    if changes:
        table(changes, ["Özellik", "Senaryo A", "Senaryo B"])
    else:
        insight(
            "Girdiler aynı", "Bu kapsamda değişen özellik yok; iki senaryo aynı vektörü kullanıyor."
        )
    return changes, stats


def decision_matrix(outputs):
    modes = [m for m in ("full", "without_PageValues") if any(p.feature_set == m for p in outputs)]
    columns = [
        "Algoritma",
        *["Tam · 17 özellik" if m == "full" else "PageValues olmadan · 16" for m in modes],
    ]
    rows = []
    for family in FAMILY_TR:
        row = {"Algoritma": FAMILY_TR[family]}
        for mode, col in zip(modes, columns[1:], strict=True):
            p = next(p for p in outputs if p.family == family and p.feature_set == mode)
            row[col] = decision(p.predicted_class)
        rows.append(row)
    table(rows, columns, decision_columns=columns[1:])


def explanation_panel(path):
    blocks = []
    for index, rule in enumerate(path.rules, 1):
        source = rule["source_feature"]
        name = FEATURE_TR[source]
        if rule["category"] is not None:
            condition = name + " = " + category(source, rule["category"])
            branch = "Koşul sağlandı" if rule["transformed_value"] == 1 else "Koşul sağlanmadı"
        else:
            condition = (
                name + " " + rule["operator"].replace("<=", "≤") + " " + exact(rule["threshold"])
            )
            branch = "Sol dal" if rule["operator"] == "<=" else "Sağ dal"
        blocks.append(
            '<div class="ss-node">'
            f"<small>{index}. adım · Düğüm {rule['node_id']} → {rule['next_node']}</small>"
            f"<h3>{escape(condition)}</h3><p>{escape(branch)} · Gerçek ağaç girdisi "
            f"{escape(exact(rule['transformed_value']))} {escape(rule['operator'])} "
            f"{escape(exact(rule['threshold']))}</p></div>"
        )
    html(
        '<div class="ss-path">'
        + "".join(blocks)
        + "</div>"
        + f'<div class="ss-leaf"><strong>Yaprak {path.leaf_id} · '
        + f"{escape(decision(path.predicted_class))}</strong>"
        + f"<br>Karar Ağacı · {escape(MODE_TR[path.feature_set])}</div>"
    )
