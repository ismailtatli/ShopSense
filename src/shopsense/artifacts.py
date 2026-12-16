"""Checksummed local records. Joblib is restricted to explicitly trusted artifacts."""

from __future__ import annotations

import io
import json
import os
import tempfile
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from shopsense.data import environment, json_bytes, sha256
from shopsense.schema import DataError


def safe_path(path: Path) -> Path:
    path = Path(path).absolute()
    if ".." in path.parts or any(p.is_symlink() for p in (path, *path.parents)):
        raise DataError("Artifact path traversal or symlink rejected")
    return path


def atomic_write(path: Path, payload: bytes) -> None:
    """Publish complete bytes without replacing any existing artifact."""
    path = safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == payload:
            return
        raise DataError("Existing artifact differs; refusing overwrite")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".stage-", delete=False) as f:
            temporary = Path(f.name)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.link(temporary, path)
    except FileExistsError as exc:
        raise DataError("Artifact appeared during publication") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_record(path: Path, record: dict) -> None:
    atomic_write(
        path,
        json_bytes({"schema_version": 1, "record": record, "sha256": sha256(json_bytes(record))}),
    )


def read_record(path: Path) -> dict:
    try:
        value = json.loads(safe_path(path).read_bytes())
        if (
            set(value) != {"schema_version", "record", "sha256"}
            or value["schema_version"] != 1
            or not isinstance(value["record"], dict)
            or value["sha256"] != sha256(json_bytes(value["record"]))
        ):
            raise ValueError("invalid envelope")
        return value["record"]
    except (OSError, ValueError, TypeError) as exc:
        raise DataError(f"Invalid/partial checkpoint: {exc}") from exc


def publish_pipeline(
    pipeline: Pipeline, directory: Path, *, metadata: dict, phase3b_authorized: bool = False
) -> str:
    """Only fixture bundles or complete Phase 3B selections may be published."""
    if metadata.get("scope") not in ("synthetic_fixture", "complete_training_selection"):
        raise DataError("Cannot persist a preflight or incomplete selected model")
    if metadata["scope"] == "complete_training_selection":
        if not phase3b_authorized:
            raise DataError("Phase 3B authorization required for selected-model publication")
        if (
            metadata.get("complete_cv_results") != 330
            or not isinstance(metadata.get("selection_sha256"), str)
            or len(metadata["selection_sha256"]) != 64
        ):
            raise DataError("Complete verified selection metadata required")
    _validate_optimization_metadata(metadata)
    _validate_fitted_evidence(pipeline, metadata)
    check_is_fitted(pipeline)
    directory = safe_path(directory)
    if directory.exists():
        raise DataError("Model bundle already exists")
    directory.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer, compress=3, protocol=5)
    payload = buffer.getvalue()
    manifest = {
        "schema_version": 1,
        "file": "pipeline.joblib",
        "sha256": sha256(payload),
        "bytes": len(payload),
        "environment": environment(),
        "metadata": metadata,
    }
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".bundle-") as tmp:
        staged = Path(tmp) / "complete"
        staged.mkdir()
        (staged / "pipeline.joblib").write_bytes(payload)
        (staged / "manifest.json").write_bytes(json_bytes(manifest))
        if directory.exists():
            raise DataError("Model bundle appeared during publication")
        staged.rename(directory)
    return sha256(json_bytes(manifest))


def load_pipeline(
    directory: Path, *, trusted_local: bool = False, expected_manifest_sha256: str
) -> Pipeline:
    """Hash must come from a trusted record; a self-consistent bundle is not trust."""
    if not trusted_local:
        raise DataError("Joblib loading requires explicit trusted-local provenance")
    directory = safe_path(directory)
    try:
        manifest_bytes = safe_path(directory / "manifest.json").read_bytes()
        if sha256(manifest_bytes) != expected_manifest_sha256:
            raise DataError("Model manifest checksum mismatch")
        manifest = json.loads(manifest_bytes)
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != 1
            or manifest.get("file") != "pipeline.joblib"
            or manifest.get("environment") != environment()
            or not isinstance(manifest.get("metadata"), dict)
            or manifest["metadata"].get("scope")
            not in ("synthetic_fixture", "complete_training_selection")
        ):
            raise DataError("Invalid model schema or incompatible environment")
        _validate_optimization_metadata(manifest["metadata"])
        payload = safe_path(directory / "pipeline.joblib").read_bytes()
        if len(payload) != manifest.get("bytes") or sha256(payload) != manifest.get("sha256"):
            raise DataError("Model payload checksum mismatch")
    except (OSError, ValueError, TypeError) as exc:
        raise DataError(f"Model bundle invalid: {exc}") from exc
    # Verification is completed on the same bytes passed to deserialization.
    fitted = joblib.load(io.BytesIO(payload))
    if not isinstance(fitted, Pipeline) or list(fitted.named_steps) != ["preprocess", "model"]:
        raise DataError("Unexpected serialized model structure")
    check_is_fitted(fitted)
    _validate_fitted_evidence(fitted, manifest["metadata"])
    return fitted


def _validate_optimization_metadata(metadata: dict) -> None:
    if metadata.get("result_schema_version") != 2:
        return
    from shopsense.optimization import validate_evidence, validate_warnings

    checks = metadata.get("prediction_checks", {})
    if (
        checks.get("finite") is not True
        or checks.get("binary_labels") is not True
        or checks.get("classes") != [0, 1]
        or checks.get("probability_rows_normalized")
        != (metadata.get("candidate", {}).get("family") != "svc")
    ):
        raise DataError("Missing/invalid fitted-model prediction checks")
    diagnostic = metadata.get("optimization")
    candidate = metadata.get("candidate", {})
    if not isinstance(diagnostic, dict):
        raise DataError("Missing model optimization diagnostics")
    if candidate.get("family") == "mlp":
        validate_evidence(diagnostic, metadata.get("warnings", []))
    else:
        validate_warnings(metadata.get("warnings", []), cap=None)
        if diagnostic.get("status") != "SUCCESS" or diagnostic.get("eligible") is not True:
            raise DataError("Invalid non-MLP fitted-model status")


def _validate_fitted_evidence(pipeline: Pipeline, metadata: dict) -> None:
    if metadata.get("result_schema_version") != 2:
        return
    if not isinstance(pipeline, Pipeline) or list(pipeline.named_steps) != ["preprocess", "model"]:
        raise DataError("Unexpected fitted pipeline structure")
    from shopsense.optimization import finite

    estimator = pipeline.named_steps["model"]
    family = metadata.get("candidate", {}).get("family")
    classes = {
        "mlp": "MLPClassifier",
        "svc": "SVC",
        "tree": "DecisionTreeClassifier",
        "forest": "RandomForestClassifier",
        "dummy": "DummyClassifier",
    }
    if type(estimator).__name__ != classes.get(family):
        raise DataError("Fitted estimator family differs from metadata")
    if family == "mlp":
        e = metadata["optimization"]
        if (
            estimator.max_iter != e["max_iter"]
            or estimator.n_iter_ != e["n_iter"]
            or estimator.loss_curve_ != e["loss_curve"]
            or estimator._no_improvement_count != e["stopping_counter"]
            or not finite([estimator.coefs_, estimator.intercepts_, vars(estimator._optimizer)])
        ):
            raise DataError("Fitted MLP differs from numerical/optimization evidence")
