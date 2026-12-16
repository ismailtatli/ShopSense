"""Fixed semantic schema; validation never repairs or removes observations."""

from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC = (
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
)
COUNTS = ("Administrative", "Informational", "ProductRelated")
IDENTIFIERS = {"OperatingSystems": 8, "Browser": 13, "Region": 9, "TrafficType": 20}
CATEGORICAL = ("Month", *IDENTIFIERS, "VisitorType", "Weekend")
FEATURES = (*NUMERIC, *CATEGORICAL)
COLUMNS = (*FEATURES, "Revenue")
BOOL_MAP = {"FALSE": 0, "TRUE": 1, "False": 0, "True": 1, "0": 0, "1": 1}
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
VISITORS = ("Returning_Visitor", "New_Visitor", "Other")
MISSING_TOKENS = ("NA", "N/A", "NaN", "nan", "null", "NULL", "None", "?")


class DataError(ValueError):
    """An acquisition, integrity or schema error that must be reported explicitly."""


def logical_dtype(column: str) -> str:
    if column in COUNTS:
        return "Int64 (nonnegative page count)"
    if column in NUMERIC:
        return "Float64 (nonnegative measurement)"
    if column == "Revenue":
        return "Int8 (False=0, True=1)"
    return "category (nominal)"


def missing_mask(series: pd.Series) -> pd.Series:
    text = series.astype("string")
    return (series.isna() | text.str.strip().eq("") | text.isin(MISSING_TOKENS)).fillna(True)


def issues(raw: pd.DataFrame, *, full: bool = True) -> list[str]:
    """Return all detectable contract violations, without mutating the frame."""
    errors: list[str] = []
    if list(raw.columns) != list(COLUMNS):
        errors.append(f"Expected exact column order {list(COLUMNS)}; got {list(raw.columns)}")
    if not raw.columns.is_unique:
        errors.append("Duplicate column names")
        return errors
    if full and len(raw) != 12330:
        errors.append(f"Expected 12330 rows; got {len(raw)}")
    for column in raw.columns:
        values = raw[column]
        text = values.astype("string")
        missing = missing_mask(values)
        if missing.any():
            errors.append(f"{column}: {int(missing.sum())} missing/blank values")
        if column in NUMERIC or column in IDENTIFIERS:
            numeric = pd.to_numeric(values, errors="coerce").astype("Float64")
            finite = pd.Series(
                np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan)), index=values.index
            )
            bad = ~missing & ~finite
            if bad.any():
                errors.append(f"{column}: {int(bad.sum())} malformed/non-finite numeric values")
            good = numeric[finite & ~missing]
            if column in IDENTIFIERS:
                invalid = ~good.isin(range(1, IDENTIFIERS[column] + 1))
            else:
                invalid = good.lt(0)
                if column in COUNTS:
                    invalid |= good.mod(1).ne(0)
                if column in ("BounceRates", "ExitRates", "SpecialDay"):
                    invalid |= good.gt(1)
            if invalid.any():
                errors.append(f"{column}: {int(invalid.sum())} values outside semantic domain")
        elif column in ("Revenue", "Weekend", "Month", "VisitorType"):
            allowed = (
                BOOL_MAP
                if column in ("Revenue", "Weekend")
                else MONTHS
                if column == "Month"
                else VISITORS
            )
            invalid = ~missing & ~text.isin(allowed)
            if invalid.any():
                examples = sorted(text[invalid].unique().tolist())[:5]
                errors.append(f"{column}: unexpected tokens {examples}")
    if full and "Revenue" in raw:
        mapped = raw["Revenue"].astype("string").map(BOOL_MAP)
        counts = mapped.value_counts().to_dict()
        if counts != {0: 10422, 1: 1908}:
            errors.append(f"Revenue: expected {{0: 10422, 1: 1908}}; got {counts}")
    return errors


def validate(raw: pd.DataFrame, *, full: bool = True) -> pd.DataFrame:
    """Create a typed copy only after successful validation; preserve the raw input."""
    errors = issues(raw, full=full)
    if errors:
        raise DataError("Dataset validation failed:\n" + "\n".join(errors))
    typed = raw.copy(deep=True)
    for column in NUMERIC:
        typed[column] = pd.to_numeric(raw[column]).astype(
            "Int64" if column in COUNTS else "Float64"
        )
    for column in CATEGORICAL:
        values = raw[column]
        if column in IDENTIFIERS:
            values = pd.to_numeric(values).astype("Int64")
        elif column == "Weekend":
            values = values.astype("string").map(BOOL_MAP).astype("Int8")
        typed[column] = values.astype("category")
    typed["Revenue"] = raw["Revenue"].astype("string").map(BOOL_MAP).astype("Int8")
    return typed


def prepare_features(
    frame: pd.DataFrame, *, without_pagevalues: bool = False
) -> tuple[pd.DataFrame, dict]:
    """Separate inference contract. Raw-source validation above stays strict.

    Missing tokens are explicitly normalized in a copy; missing columns, malformed
    measurements, targets and metadata are rejected. Novel nominal levels are
    retained for the fitted encoder to handle, never coerced to a known level.
    """
    expected = [c for c in FEATURES if not (without_pagevalues and c == "PageValues")]
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise DataError("Features require a DataFrame with unique column names")
    if not all(isinstance(column, str) for column in frame.columns):
        raise DataError("Feature column names must be text")
    if set(frame.columns) != set(expected):
        raise DataError(
            f"Feature columns mismatch; missing={sorted(set(expected) - set(frame.columns))}; "
            f"extra/forbidden={sorted(set(frame.columns) - set(expected))}"
        )
    result = pd.DataFrame(index=frame.index)
    diagnostics = {"missing": {}, "novel_source_levels": {}}
    for column in expected:
        values = frame[column]
        text = values.astype("string")
        missing = missing_mask(values)
        diagnostics["missing"][column] = int(missing.sum())
        if column in NUMERIC or column in IDENTIFIERS:
            numeric = pd.to_numeric(values.mask(missing), errors="coerce").astype(float)
            bad = (~missing) & ~np.isfinite(numeric)
            bad |= numeric.lt(0)
            if column in COUNTS or column in IDENTIFIERS:
                bad |= numeric.mod(1).ne(0) & ~missing
            if column in IDENTIFIERS:
                bad |= numeric.lt(1)
            if column in ("BounceRates", "ExitRates", "SpecialDay"):
                bad |= numeric.gt(1)
            if bad.any():
                raise DataError(f"{column}: malformed/non-finite or invalid feature values")
            if column in NUMERIC:
                result[column] = numeric
            else:
                result[column] = pd.Series(
                    [np.nan if pd.isna(v) else str(int(v)) for v in numeric],
                    index=frame.index,
                    dtype=object,
                )
                diagnostics["novel_source_levels"][column] = int(
                    (numeric.gt(IDENTIFIERS[column]) & ~missing).sum()
                )
        elif column == "Weekend":
            if (~missing & ~text.isin(BOOL_MAP)).any():
                raise DataError("Weekend: invalid Boolean token")
            result[column] = text.map(BOOL_MAP).map({0: "0", 1: "1"}).astype(object)
            result.loc[missing, column] = np.nan
        else:
            if column == "Month" and (~missing & ~text.isin(MONTHS)).any():
                raise DataError("Month: invalid month label")
            result[column] = text.astype(object).where(~missing, np.nan)
            if column == "VisitorType":
                diagnostics["novel_source_levels"][column] = int(
                    (~text.isin(VISITORS) & ~missing).sum()
                )
    return result.loc[:, expected], diagnostics
