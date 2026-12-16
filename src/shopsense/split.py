"""Frozen predictor-group assignments. Integrity access never fits a transformation."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from shopsense.data import cached, environment, json_bytes, sha256
from shopsense.schema import COUNTS, FEATURES, IDENTIFIERS, NUMERIC, DataError, validate

CANONICAL_VERSION = "typed-predictors-v1"
POLICY = {
    "method": "StratifiedGroupKFold",
    "n_splits": 5,
    "shuffle": True,
    "seed": 42,
    "holdout_fold": 0,
    "holdout_size_bounds": [0.19, 0.21],
    "holdout_prevalence_tolerance": 0.01,
    "cv_size_bounds": [0.18, 0.22],
    "cv_prevalence_tolerance": 0.01,
}
ASSIGNMENT_COLUMNS = ["source_position", "row_id", "group_id", "partition", "cv_fold"]


def policy(config: dict) -> dict:
    for key, expected in POLICY.items():
        if json_bytes(config.get(key)) != json_bytes(expected):
            raise DataError(f"Unapproved split setting {key}: expected {expected!r}")
    return dict(POLICY)


def group_ids(features: pd.DataFrame) -> np.ndarray:
    """Target-independent SHA-256 keys; no rounding or source/index metadata."""
    if list(features.columns) != list(FEATURES):
        raise DataError("Group identification requires the 17 ordered predictors only")
    keys, seen = [], {}
    for row in features.itertuples(index=False, name=None):
        cells = []
        for column, value in zip(FEATURES, row, strict=True):
            if pd.isna(value):
                raise DataError("Missing group predictor")
            if column in COUNTS or column in IDENTIFIERS or column == "Weekend":
                numeric = float(value)
                if not np.isfinite(numeric) or not numeric.is_integer():
                    raise DataError(f"Invalid integer group predictor: {column}")
                cells.append([column, "integer", str(int(numeric))])
            elif column in NUMERIC:
                numeric = float(value)
                if not np.isfinite(numeric):
                    raise DataError(f"Non-finite group predictor: {column}")
                cells.append([column, "float64", (0.0 if numeric == 0 else numeric).hex()])
            else:
                cells.append([column, "text", str(value)])
        serialized = json_bytes([CANONICAL_VERSION, cells])
        key = sha256(serialized)
        if key in seen and seen[key] != serialized:
            raise DataError("Predictor hash collision")
        seen[key] = serialized
        keys.append(key)
    return np.asarray(keys)


def row_ids(digest: str, count: int) -> list[str]:
    return [f"{digest}:{index:05d}" for index in range(count)]


def _stats(positions: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    counts = {str(c): int(np.sum(y[positions] == c)) for c in (0, 1)}
    return {
        "rows": len(positions),
        "groups": len(set(groups[positions])),
        "class_counts": counts,
        "positive_fraction": counts["1"] / len(positions),
    }


def _balance(
    stats: dict, fraction: float, prevalence: float, bounds: list, tolerance: float, label: str
) -> None:
    if not bounds[0] <= fraction <= bounds[1]:
        raise DataError(f"{label}: size fraction {fraction:.6f} outside approved bounds {bounds}")
    if abs(stats["positive_fraction"] - prevalence) > tolerance:
        raise DataError(f"{label}: positive fraction outside approved tolerance {tolerance}")
    if any(stats["class_counts"][str(c)] == 0 for c in (0, 1)):
        raise DataError(f"{label}: both classes must be present")


def integrity(frame: pd.DataFrame, assignments: pd.DataFrame, digest: str) -> dict:
    """Check source order, complete coverage, grouping, CV and approved tolerances."""
    n = len(frame)
    if list(assignments.columns) != ASSIGNMENT_COLUMNS or len(assignments) != n:
        raise DataError("Invalid assignment schema or row count")
    if assignments.source_position.tolist() != list(range(n)):
        raise DataError("Assignment source row ordering changed")
    if assignments.row_id.tolist() != row_ids(digest, n):
        raise DataError("Assignment row identity mismatch")
    groups = group_ids(frame.loc[:, FEATURES])
    if assignments.group_id.tolist() != groups.tolist():
        raise DataError("Assignment predictor-group identity mismatch")
    if not assignments.partition.isin(["train", "holdout"]).all():
        raise DataError("Unknown partition")
    train = np.flatnonzero(assignments.partition.eq("train"))
    holdout = np.flatnonzero(assignments.partition.eq("holdout"))
    if len(train) == 0 or len(holdout) == 0:
        raise DataError("Both partitions must be nonempty")
    if set(groups[train]) & set(groups[holdout]):
        raise DataError("Predictor group crosses the holdout boundary")
    if not assignments.iloc[holdout].cv_fold.eq(-1).all():
        raise DataError("Holdout rows occur in development folds")
    if not assignments.iloc[train].cv_fold.isin(range(5)).all():
        raise DataError("Training rows require CV fold 0 through 4")
    y = frame.Revenue.to_numpy(dtype=int)
    overall = _stats(np.arange(n), y, groups)
    train_stats, holdout_stats = _stats(train, y, groups), _stats(holdout, y, groups)
    _balance(
        holdout_stats,
        len(holdout) / n,
        overall["positive_fraction"],
        POLICY["holdout_size_bounds"],
        POLICY["holdout_prevalence_tolerance"],
        "Holdout",
    )
    folds, covered = [], []
    for fold in range(5):
        validation = train[assignments.iloc[train].cv_fold.to_numpy() == fold]
        fitting = train[assignments.iloc[train].cv_fold.to_numpy() != fold]
        if not len(validation) or not len(fitting):
            raise DataError("Empty CV partition")
        if set(groups[validation]) & set(groups[fitting]):
            raise DataError(f"Predictor group crosses CV fold {fold}")
        stats = _stats(validation, y, groups)
        _balance(
            stats,
            len(validation) / len(train),
            train_stats["positive_fraction"],
            POLICY["cv_size_bounds"],
            POLICY["cv_prevalence_tolerance"],
            f"CV {fold}",
        )
        fitting_stats = _stats(fitting, y, groups)
        if any(fitting_stats["class_counts"][str(c)] == 0 for c in (0, 1)):
            raise DataError("CV fitting partition lacks a class")
        covered.extend(validation.tolist())
        folds.append(
            {
                "fold": fold,
                "fitting": fitting_stats,
                "validation": stats,
                "group_overlap": 0,
                "row_overlap": 0,
                "holdout_members": 0,
            }
        )
    if sorted(covered) != train.tolist():
        raise DataError("CV validation coverage is incomplete or repeated")
    # Same frozen grouping also protects the prespecified PageValues ablation.
    ablated = frame.drop(columns=["PageValues", "Revenue"])
    temporary = assignments[["partition", "cv_fold"]].copy()
    temporary["key"] = list(ablated.itertuples(index=False, name=None))
    if temporary.groupby("key").partition.nunique().gt(1).any():
        raise DataError("PageValues ablation creates predictor overlap across holdout")
    development = temporary[temporary.partition.eq("train")]
    if development.groupby("key").cv_fold.nunique().gt(1).any():
        raise DataError("PageValues ablation creates predictor overlap across CV folds")
    return {
        "overall": overall,
        "training": train_stats,
        "holdout": holdout_stats,
        "holdout_fraction": len(holdout) / n,
        "holdout_group_overlap": 0,
        "holdout_row_overlap": 0,
        "cv_validation_coverage": len(covered),
        "folds": folds,
        "pagevalues_ablation_overlap": 0,
    }


def assign(frame: pd.DataFrame, digest: str) -> tuple[pd.DataFrame, dict]:
    groups = group_ids(frame.loc[:, FEATURES])
    y = frame.Revenue.to_numpy(dtype=int)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train, holdout = next(splitter.split(np.zeros(len(frame)), y, groups))
    assignments = pd.DataFrame(
        {
            "source_position": range(len(frame)),
            "row_id": row_ids(digest, len(frame)),
            "group_id": groups,
            "partition": "train",
            "cv_fold": -1,
        }
    )
    assignments.loc[holdout, "partition"] = "holdout"
    for fold, (_, validation) in enumerate(
        splitter.split(np.zeros(len(train)), y[train], groups[train])
    ):
        assignments.loc[train[validation], "cv_fold"] = fold
    return assignments, integrity(frame, assignments, digest)


def _source(raw_dir: Path, expected: str) -> tuple[pd.DataFrame, dict]:
    raw, source = cached(raw_dir)
    if source["sha256"] != expected:
        raise DataError("Source differs from the approved frozen SHA-256")
    return validate(raw), source


def _payload(assignments: pd.DataFrame) -> bytes:
    return assignments.to_csv(index=False, lineterminator="\n").encode()


def _identity(digest: str, assignment_hash: str) -> str:
    return sha256(
        json_bytes(
            {
                "source_sha256": digest,
                "assignment_sha256": assignment_hash,
                "canonicalization": CANONICAL_VERSION,
                "policy": POLICY,
            }
        )
    )


def freeze(raw_dir: Path, directory: Path, settings: dict) -> dict:
    policy(settings)
    if directory.exists():
        return load(raw_dir, directory, settings)[2]
    frame, source = _source(raw_dir, settings["source_sha256"])
    assignments, diagnostics = assign(frame, source["sha256"])
    payload = _payload(assignments)
    digest = sha256(payload)
    if settings.get("assignment_sha256") not in (None, digest):
        raise DataError("Generated assignments differ from the approved pinned digest")
    manifest = {
        "schema_version": 1,
        "canonicalization": CANONICAL_VERSION,
        "predictors": list(FEATURES),
        "source_sha256": source["sha256"],
        "source_rows": len(frame),
        "policy": POLICY,
        "assignment_sha256": digest,
        "split_id": _identity(source["sha256"], digest),
        "diagnostics": diagnostics,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "environment": environment(),
        "generator_sha256": sha256(Path(__file__).read_bytes()),
        "independence": "Exact predictor groups; genuine user identifiers unavailable",
    }
    directory.parent.mkdir(parents=True, exist_ok=True)
    # Stage complete files before publishing; never overwrite an existing split.
    with tempfile.TemporaryDirectory(prefix=".split-stage-", dir=directory.parent) as tmp:
        staged = Path(tmp) / "v1"
        staged.mkdir()
        (staged / "row_assignments.csv").write_bytes(payload)
        (staged / "manifest.json").write_bytes(json_bytes(manifest))
        if directory.exists():
            raise DataError("Split appeared during creation; refusing overwrite")
        staged.rename(directory)
    return load(raw_dir, directory, settings)[2]


def load(raw_dir: Path, directory: Path, settings: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    policy(settings)
    frame, source = _source(raw_dir, settings["source_sha256"])
    try:
        manifest = json.loads((directory / "manifest.json").read_text())
        payload = (directory / "row_assignments.csv").read_bytes()
    except (OSError, ValueError) as exc:
        raise DataError(f"Frozen split unavailable or invalid: {exc}") from exc
    if not isinstance(manifest, dict):
        raise DataError("Invalid split manifest")
    digest = sha256(payload)
    expected = {
        "schema_version": 1,
        "canonicalization": CANONICAL_VERSION,
        "source_sha256": source["sha256"],
        "source_rows": len(frame),
        "predictors": list(FEATURES),
        "policy": POLICY,
        "assignment_sha256": digest,
        "split_id": _identity(source["sha256"], digest),
    }
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise DataError("Split manifest/checksum/protocol mismatch")
    pinned = settings.get("assignment_sha256")
    if pinned is not None and digest != pinned:
        raise DataError("Split assignments differ from the approved pinned digest")
    import io

    try:
        assignments = pd.read_csv(
            io.BytesIO(payload),
            keep_default_na=False,
            dtype={"source_position": int, "cv_fold": int},
        )
    except (ValueError, pd.errors.ParserError) as exc:
        raise DataError(f"Invalid assignment CSV: {exc}") from exc
    if integrity(frame, assignments, source["sha256"]) != manifest.get("diagnostics"):
        raise DataError("Split diagnostics were tampered with")
    return frame, assignments, manifest


@dataclass
class TrainingData:
    """Verified training-only development input; identifiers are never predictors."""

    X: pd.DataFrame
    y: pd.Series
    assignments: pd.DataFrame
    manifest: dict
    fingerprint: str

    def verify(self) -> None:
        if not self.assignments.partition.eq("train").all():
            raise DataError("Development input contains holdout rows")
        if list(self.X.columns) != list(FEATURES) or len(self.X) != len(self.y):
            raise DataError("Training feature schema/target alignment changed")
        if not self.X.index.equals(self.y.index) or not self.X.index.equals(self.assignments.index):
            raise DataError("Training row order/alignment changed")
        if self.fingerprint != _training_fingerprint(self.X, self.y, self.assignments):
            raise DataError("Verified training input was modified")

    def folds(self):
        self.verify()
        labels = self.assignments.cv_fold.to_numpy()
        for fold in range(5):
            yield np.flatnonzero(labels != fold), np.flatnonzero(labels == fold)


def _training_fingerprint(X: pd.DataFrame, y: pd.Series, assignments: pd.DataFrame) -> str:
    return sha256(
        json_bytes(
            [group_ids(X).tolist(), y.astype(int).tolist(), assignments.to_dict(orient="list")]
        )
    )


def training(raw_dir: Path, directory: Path, settings: dict) -> TrainingData:
    frame, assignments, manifest = load(raw_dir, directory, settings)
    positions = assignments.index[assignments.partition.eq("train")]
    X = frame.loc[positions, FEATURES].copy(deep=True)
    y = frame.loc[positions, "Revenue"].copy(deep=True)
    rows = assignments.loc[positions].copy(deep=True)
    return TrainingData(X, y, rows, manifest, _training_fingerprint(X, y, rows))
