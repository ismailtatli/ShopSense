"""Strict single-session UI contract and deliberately invented demo inputs."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from shopsense.schema import (
    CATEGORICAL,
    COUNTS,
    FEATURES,
    IDENTIFIERS,
    MONTHS,
    NUMERIC,
    VISITORS,
    DataError,
)


@dataclass(frozen=True)
class Feature:
    name: str
    description: str
    kind: str
    maximum: float | None = None
    choices: tuple[Any, ...] = ()


DESCRIPTIONS = {
    "Administrative": "Administrative pages visited; whole-number count.",
    "Administrative_Duration": "Time on administrative pages; original dataset unit unspecified.",
    "Informational": "Informational pages visited; whole-number count.",
    "Informational_Duration": "Time on informational pages; original dataset unit unspecified.",
    "ProductRelated": "Product-related pages visited; whole-number count.",
    "ProductRelated_Duration": "Time on product pages; original dataset unit unspecified.",
    "BounceRates": "Session page bounce-rate summary, as a fraction from 0 to 1.",
    "ExitRates": "Session page exit-rate summary, as a fraction from 0 to 1.",
    "PageValues": (
        "Page conversion-value summary; monetary unit unspecified. "
        "Availability before purchase is unresolved."
    ),
    "SpecialDay": "Proximity to a special day, from 0 to 1.",
    "Month": "Calendar month label; source spells June in full.",
    "OperatingSystems": "Nominal operating-system identifier (1–8), not an ordered quantity.",
    "Browser": "Nominal browser identifier (1–13), not an ordered quantity.",
    "Region": "Nominal region identifier (1–9), not an ordered quantity.",
    "TrafficType": "Nominal traffic-source identifier (1–20), not an ordered quantity.",
    "VisitorType": "Returning_Visitor, New_Visitor or Other; no customer identity is supplied.",
    "Weekend": "Whether the shopping session occurred on a weekend.",
}
FIELDS = tuple(
    Feature(
        n,
        DESCRIPTIONS[n],
        "count" if n in COUNTS else "number" if n in NUMERIC else "category",
        1.0 if n in ("BounceRates", "ExitRates", "SpecialDay") else None,
        tuple(range(1, IDENTIFIERS[n] + 1))
        if n in IDENTIFIERS
        else MONTHS
        if n == "Month"
        else VISITORS
        if n == "VisitorType"
        else (False, True)
        if n == "Weekend"
        else (),
    )
    for n in FEATURES
)

# Authored examples, not retrieved sessions, targets or a promise of model output.
EXAMPLES = {
    "Brief browsing": dict(
        zip(
            FEATURES,
            [
                0,
                0.0,
                0,
                0.0,
                3,
                45.0,
                0.08,
                0.12,
                0.0,
                0.0,
                "May",
                2,
                2,
                1,
                2,
                "Returning_Visitor",
                False,
            ],
            strict=True,
        )
    ),
    "Extended browsing": dict(
        zip(
            FEATURES,
            [
                3,
                90.0,
                2,
                60.0,
                28,
                1200.0,
                0.0,
                0.02,
                24.0,
                0.0,
                "Nov",
                2,
                2,
                3,
                2,
                "New_Visitor",
                True,
            ],
            strict=True,
        )
    ),
    "Zero activity": dict(
        zip(
            FEATURES,
            [0, 0.0, 0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, "Feb", 1, 1, 1, 1, "Other", False],
            strict=True,
        )
    ),
}


def example(name: str, feature_set: str) -> dict[str, Any]:
    if name not in EXAMPLES or feature_set not in ("full", "without_PageValues"):
        raise DataError("Unknown synthetic example or feature mode")
    return {k: v for k, v in EXAMPLES[name].items() if feature_set == "full" or k != "PageValues"}


def session_frame(values: dict[str, Any], feature_set: str) -> pd.DataFrame:
    if feature_set not in ("full", "without_PageValues"):
        raise DataError("Choose the full or approved without-PageValues model")
    expected = [n for n in FEATURES if feature_set == "full" or n != "PageValues"]
    if not isinstance(values, dict) or set(values) != set(expected):
        raise DataError(
            "Supply exactly the declared predictors; Revenue and extra/missing fields are forbidden"
        )
    for f in FIELDS:
        if f.name not in expected:
            continue
        v = values[f.name]
        if f.name in NUMERIC:
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) or not np.isfinite(v):
                raise DataError(f"{f.name}: enter a finite numeric value, not missing/text/Boolean")
            if (
                v < 0
                or (f.maximum is not None and v > f.maximum)
                or (f.name in COUNTS and int(v) != v)
            ):
                raise DataError(f"{f.name}: outside the nonnegative count/rate domain")
            if v > 1e12:
                raise DataError(f"{f.name}: exceeds the documented demo interface limit of 10^12")
        elif f.name == "Weekend":
            if type(v) is not bool:
                raise DataError("Weekend: choose a Boolean value")
        elif f.name in IDENTIFIERS:
            if type(v) is not int or v not in f.choices:
                raise DataError(f"{f.name}: select a documented integer category")
        elif not isinstance(v, str) or v not in f.choices:
            raise DataError(f"{f.name}: select a documented category")
    typed = pd.DataFrame([values], columns=expected)
    for name in expected:
        if name in NUMERIC:
            typed[name] = typed[name].astype("Int64" if name in COUNTS else "Float64")
        else:
            if name in IDENTIFIERS:
                typed[name] = typed[name].astype("Int64")
            elif name == "Weekend":
                typed[name] = typed[name].astype("Int8")
            typed[name] = typed[name].astype("category")
    return typed


def dictionary() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Feature": f.name,
                "Type": "Nominal category"
                if f.name in CATEGORICAL
                else "Integer count"
                if f.name in COUNTS
                else "Numeric measurement",
                "Description": f.description,
                "Domain": str(f.choices)
                if f.choices
                else "[0, 1]"
                if f.maximum == 1
                else "Nonnegative; demo limit 10^12",
            }
            for f in FIELDS
        ]
    )
