"""Checked publication handoff for legacy nested-object CSV representations.

Learning, scoring and selection code are unchanged. An append-only execution
manifest binds this handoff and every subsequently published model to its code.
"""

import ast
import io
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from shopsense import recovery, training
from shopsense.artifacts import atomic_write
from shopsense.data import json_bytes, sha256
from shopsense.schema import DataError
from shopsense.search import comparison_tables


def normalize_csv(payload):
    frame = pd.read_csv(io.BytesIO(payload), dtype=str, keep_default_na=False)
    for name in ["prediction_checks", "threadpools", "weights", "loss_summary", "iterations"]:
        if name in frame:

            def normalized(value):
                if not value:
                    return value
                parsed = ast.literal_eval(value)
                return json_bytes(parsed).decode().strip()

            frame[name] = frame[name].map(normalized)
    return frame


def canonical_folds(results):
    exported = [
        {
            **r,
            "warnings": json_bytes(r["warnings"]).decode(),
            "optimization": "see fold_results.json",
            "metrics": "see fold_results.json",
        }
        for r in results
    ]
    frame = pd.DataFrame(exported)
    for column in frame:
        frame[column] = frame[column].map(
            lambda value: (
                json_bytes(value).decode().strip()
                if isinstance(value, (dict, list, tuple))
                else value
            )
        )
    return frame.to_csv(index=False).encode()


def checked_selection(results, manifest, directory):
    tables = comparison_tables(results, manifest)
    expected = {
        "schema_version": 2,
        "experiment_id": manifest["experiment_id"],
        "optimization_policy": manifest["config"]["optimization"],
        "source_sha256": manifest["source_sha256"],
        "split_id": manifest["split_id"],
        "complete_cv_results": 330,
        "development_estimates_only": True,
        "selection_policy": ["mean_average_precision", "mean_f1", "mean_recall", "candidate_id"],
        "selected": tables["cv_comparison"],
    }
    if json_bytes(expected) != (directory / "selection.json").read_bytes():
        raise DataError("Saved selection differs from all 330 validated results")
    if json_bytes(results) != (directory / "fold_results.json").read_bytes():
        raise DataError("Saved raw CV JSON changed")
    for name, rows in tables.items():
        frame = pd.DataFrame(rows)
        for column in frame:
            frame[column] = frame[column].map(
                lambda value: (
                    json_bytes(value).decode().strip()
                    if isinstance(value, (dict, list, tuple))
                    else value
                )
            )
        if frame.to_csv(index=False).encode() != (directory / f"{name}.csv").read_bytes():
            raise DataError(f"Saved comparison differs: {name}")
    return expected


def prepare_handoff(data, manifest, directory):
    results = training.read_cv(data, manifest, directory)
    selection = checked_selection(results, manifest, directory)
    exported = [
        {
            **r,
            "warnings": json_bytes(r["warnings"]).decode(),
            "optimization": "see fold_results.json",
            "metrics": "see fold_results.json",
        }
        for r in results
    ]
    regenerated = pd.DataFrame(exported).to_csv(index=False).encode()
    saved = (directory / "fold_results.csv").read_bytes()
    if not normalize_csv(saved).equals(normalize_csv(regenerated)):
        raise DataError("Fold CSV has semantic differences; handoff prohibited")
    a = pd.read_csv(io.BytesIO(saved), dtype=str, keep_default_na=False)
    b = pd.read_csv(io.BytesIO(regenerated), dtype=str, keep_default_na=False)
    changed = [c for c in a if not a[c].equals(b[c])]
    canonical = canonical_folds(results)
    atomic_write(directory / "fold_results_canonical.csv", canonical)
    body = {
        "schema_version": 1,
        "purpose": "nested_csv_repr_handoff_v1",
        "scientific_experiment_id": manifest["experiment_id"],
        "selection_sha256": sha256((directory / "selection.json").read_bytes()),
        "original_fold_csv_sha256": sha256(saved),
        "canonical_fold_csv_sha256": sha256(canonical),
        "raw_cv_json_sha256": sha256((directory / "fold_results.json").read_bytes()),
        "representation_only_columns": changed,
        "semantic_equality": True,
        "scientific_settings_changed": False,
        "code_sha256": {
            "finalization.py": sha256(Path(__file__).read_bytes()),
            "finalize_phase03b_r2.py": sha256(Path("scripts/finalize_phase03b_r2.py").read_bytes()),
        },
    }
    handoff = {**body, "execution_handoff_id": sha256(json_bytes(body))}
    atomic_write(directory / "finalization_handoff.json", json_bytes(handoff))
    return selection, sha256(json_bytes(handoff))


def refit(data, manifest, directory, records):
    recovery.validate_gate(manifest, directory, records)
    selection, handoff_hash = prepare_handoff(data, manifest, directory)
    original = training.publish_pipeline

    def publish(model, target, *, metadata, phase3b_authorized):
        return original(
            model,
            target,
            metadata={**metadata, "execution_handoff_sha256": handoff_hash},
            phase3b_authorized=phase3b_authorized,
        )

    def existing(results, current_manifest, current_directory):
        current = checked_selection(results, current_manifest, current_directory)
        if json_bytes(current) != json_bytes(selection):
            raise DataError("Selection changed during handoff")
        return current

    with (
        patch("shopsense.training.export_comparison", existing),
        patch("shopsense.training.publish_pipeline", publish),
    ):
        return training.refit(data, manifest, directory, worker=recovery.recovery_worker)


def verify(data, manifest, directory, records):
    _, handoff_hash = prepare_handoff(data, manifest, directory)
    result = recovery.verify(data, manifest, directory, records)
    for r in json.loads((directory / "refit_summary.json").read_bytes()):
        metadata = json.loads((directory / r["model_directory"] / "manifest.json").read_bytes())[
            "metadata"
        ]
        if metadata.get("execution_handoff_sha256") != handoff_hash:
            raise DataError("Model lacks checked export execution lineage")
    return {**result, "execution_handoff_sha256": handoff_hash, "canonical_fold_csv_verified": True}
