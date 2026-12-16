"""Verify existing Phase 3A preflight offline, without launching any further fits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from shopsense.artifacts import atomic_write
from shopsense.cli import main, phase2_configuration
from shopsense.data import json_bytes, sha256
from shopsense.modeling import configuration
from shopsense.search import execute, identity
from shopsense.split import training


def protected(name: str) -> bool:
    return name.startswith(("data/raw/", "data/splits/", "artifacts/", "dist/")) or name in (
        "docs/PHASE01_COMPLETION.md",
        "docs/PHASE02_COMPLETION.md",
        "docs/data-mining-template.pdf",
        "requirements/phase01.lock",
        "requirements/phase02.lock",
    )


def run() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--safety-record", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/modeling-v1.toml"))
    args = parser.parse_args()
    record = json.loads(args.safety_record.read_bytes())
    archive = Path(record["archive"])
    if sha256(archive.read_bytes()) != record["archive_sha256"]:
        raise RuntimeError("Safety archive checksum mismatch")
    import tarfile

    with tarfile.open(archive) as saved:
        for name, digest in record["files"].items():
            if sha256(saved.extractfile(name).read()) != digest:
                raise RuntimeError(f"Safety archive member mismatch: {name}")
    expected = {n: h for n, h in record["files"].items() if protected(n)}
    for name, digest in expected.items():
        if sha256(Path(name).read_bytes()) != digest:
            raise RuntimeError(f"Historical artifact changed: {name}")
    cfg = configuration(args.config)
    source = phase2_configuration(cfg["experiment_config"])
    data = training(source["raw_dir"], source["split"]["directory"], source["split"])
    portable = {
        **cfg,
        "experiment_config": "configs/experiment.toml",
        "output": "artifacts/modeling/v1",
    }
    manifest = identity(data, portable)
    directory = cfg["output"] / manifest["experiment_id"]
    before = {
        str(p.relative_to(directory)): sha256(p.read_bytes())
        for p in directory.rglob("*")
        if p.is_file()
    }
    forbidden = AssertionError("Verification must not fit models or access the network")
    with (
        patch("socket.socket.connect", side_effect=forbidden),
        patch("socket.socket.connect_ex", side_effect=forbidden),
        patch("socket.create_connection", side_effect=forbidden),
        patch("socket.getaddrinfo", side_effect=forbidden),
    ):
        if main(["verify-models", "--offline", "--config", str(args.config)]) != 0:
            raise RuntimeError("Preflight verification failed")

        def no_worker(*args):
            raise forbidden

        results = execute(
            data,
            [c for c in manifest["candidates"] if c["base"] == 0],
            [0],
            directory,
            manifest,
            worker=no_worker,
        )
    after = {
        str(p.relative_to(directory)): sha256(p.read_bytes())
        for p in directory.rglob("*")
        if p.is_file()
    }
    if before != after:
        raise RuntimeError("Restart changed existing preflight artifacts")
    report = {
        "status": "PASS",
        "verified_archive_members": len(record["files"]),
        "protected_files_unchanged": len(expected),
        "checkpoints_reused": len(results),
        "new_model_fits": 0,
        "network": "blocked",
        "selection_permitted": False,
        "experiment_id": manifest["experiment_id"],
        "protected_sha256": expected,
    }
    atomic_write(Path("artifacts/phase03_verification/preservation.json"), json_bytes(report))
    print(json.dumps({k: v for k, v in report.items() if k != "protected_sha256"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
