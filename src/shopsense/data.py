"""Official acquisition and checksum-verified local snapshots. No implicit networking."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import platform
import socket
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

import pandas as pd

from shopsense.schema import DataError, validate

SOURCE = "https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset"
CSV_NAME = "online_shoppers_intention.csv"
MANIFEST_NAME = "provenance.json"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def environment() -> dict:
    packages = {}
    for name in (
        "shopsense",
        "pandas",
        "numpy",
        "matplotlib",
        "ucimlrepo",
        "pytest",
        "ruff",
        "build",
        "pip",
        "setuptools",
        "wheel",
        "scikit-learn",
        "scipy",
        "joblib",
        "threadpoolctl",
        "narwhals",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "not installed"
    return {
        "python": platform.python_version(),
        "platform": sys.platform,
        "architecture": platform.machine(),
        "packages": packages,
    }


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def read_raw(payload: bytes) -> pd.DataFrame:
    """Read lexical cells faithfully, rejecting structurally malformed CSV."""
    try:
        rows = list(csv.reader(io.StringIO(payload.decode("utf-8-sig")), strict=True))
    except (UnicodeError, csv.Error) as exc:
        raise DataError(f"Invalid UTF-8 CSV: {exc}") from exc
    if not rows or not rows[0]:
        raise DataError("CSV is empty")
    header, *records = rows
    if len(set(header)) != len(header):
        raise DataError("CSV has duplicate column names")
    for index, row in enumerate(records, start=2):
        if len(row) != len(header):
            raise DataError(f"CSV row {index}: expected {len(header)} fields; got {len(row)}")
    return pd.DataFrame(records, columns=header, dtype="string")


def cached(raw_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Verify the original bytes before parsing. This function never uses a network."""
    try:
        manifest = json.loads((raw_dir / MANIFEST_NAME).read_text())
        payload = (raw_dir / CSV_NAME).read_bytes()
    except (OSError, ValueError) as exc:
        raise DataError(
            f"Offline cache unavailable at {raw_dir}: {exc}; run shopsense acquire"
        ) from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("dataset_id") != 468
        or manifest.get("file") != CSV_NAME
        or manifest.get("original_bytes") is not True
    ):
        raise DataError("Invalid provenance manifest: expected official dataset 468 original CSV")
    if sha256(payload) != manifest.get("sha256") or len(payload) != manifest.get("size_bytes"):
        raise DataError(
            "Cache checksum/size mismatch: source bytes changed; cache was not overwritten"
        )
    return read_raw(payload), manifest


def _fetch() -> tuple[bytes, dict]:
    """Prefer ucimlrepo ID lookup, then preserve its official data URL bytes."""
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise DataError("Acquisition requires shopsense[acquisition]") from exc
    previous_timeout = socket.getdefaulttimeout()
    try:
        # ucimlrepo 0.0.7 has no timeout argument. Bound its urllib calls and
        # restore the process setting even on failure. The CLI is synchronous.
        socket.setdefaulttimeout(30)
        dataset = fetch_ucirepo(id=468)
        metadata = dict(dataset.metadata)
        if metadata.get("uci_id") != 468:
            raise DataError(f"UCI metadata ID mismatch: {metadata.get('uci_id')!r}")
        url = metadata.get("data_url", "")
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname != "archive.ics.uci.edu":
            raise DataError(f"UCI returned an unapproved data URL: {url!r}")
        with urlopen(url, timeout=60) as response:
            resolved = response.geturl()
            resolved_url = urlparse(resolved)
            if resolved_url.hostname != "archive.ics.uci.edu" or resolved_url.scheme != "https":
                raise DataError("Official download redirected outside UCI")
            payload = response.read()
        metadata["resolved_download_url"] = resolved
        return payload, metadata
    except DataError:
        raise
    except Exception as exc:
        # ucimlrepo exposes generic exceptions for some remote failures.
        raise DataError(f"Official UCI acquisition failed: {type(exc).__name__}: {exc}") from exc
    finally:
        socket.setdefaulttimeout(previous_timeout)


def acquire(raw_dir: Path) -> dict:
    """Acquire once; reuse verified cache. Never overwrite an existing source/manifest."""
    if (raw_dir / CSV_NAME).exists() or (raw_dir / MANIFEST_NAME).exists():
        raw, manifest = cached(raw_dir)
        validate(raw)
        return manifest
    payload, metadata = _fetch()
    # Preserve an acquired source even if its actual contents violate expectations.
    manifest = {
        "schema_version": 1,
        "dataset_id": 468,
        "source_url": SOURCE,
        "download_url": metadata["data_url"],
        "resolved_download_url": metadata["resolved_download_url"],
        "doi": "10.24432/C5F88Q",
        "citation": (
            "Sakar, C. & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI."
        ),
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "acquired_at_utc": datetime.now(UTC).isoformat(),
        "file": CSV_NAME,
        "original_bytes": True,
        "size_bytes": len(payload),
        "sha256": sha256(payload),
        "method": "ucimlrepo.fetch_ucirepo(id=468) + official CSV bytes",
        "transformations": [],
        "environment": environment(),
        "uci_metadata": metadata,
    }
    manifest_payload = json_bytes(manifest)
    raw_dir.mkdir(parents=True, exist_ok=True)
    # Exclusive creation ensures existing artifacts cannot be overwritten.
    with (raw_dir / CSV_NAME).open("xb") as handle:
        handle.write(payload)
    with (raw_dir / MANIFEST_NAME).open("xb") as handle:
        handle.write(manifest_payload)
    validate(read_raw(payload))
    return manifest
