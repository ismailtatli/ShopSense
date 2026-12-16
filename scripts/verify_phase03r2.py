"""Read-only historical preservation and offline R2 checkpoint replay; zero fits."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path
from unittest.mock import patch

from shopsense.artifacts import atomic_write
from shopsense.cli import main, phase2_configuration
from shopsense.data import json_bytes, sha256
from shopsense.modeling import configuration, inventory
from shopsense.search import execute, identity
from shopsense.split import training


def run() -> int:
    evidence = Path("artifacts/phase03a_r2_verification")
    safety = json.loads((evidence / "safety.json").read_bytes())
    archive = Path(safety["archive"])
    if sha256(archive.read_bytes()) != safety["archive_sha256"]:
        raise RuntimeError("Safety archive checksum mismatch")
    with tarfile.open(archive) as saved:
        for name, digest in safety["files"].items():
            if sha256(saved.extractfile(name).read()) != digest:
                raise RuntimeError(f"Backup member mismatch: {name}")

    def protected(name):
        return name.startswith(
            ("artifacts/", "data/raw/", "data/splits/", "dist/", "tests/", "requirements/")
        ) or name in (
            "configs/experiment.toml",
            "configs/modeling-v1.toml",
            "docs/data-mining-template.pdf",
            "docs/PHASE01_COMPLETION.md",
            "docs/PHASE02_COMPLETION.md",
            "docs/PHASE03A_COMPLETION.md",
            "docs/PHASE03A_R1_COMPLETION.md",
            "src/shopsense/mlp_diagnostic.py",
            "scripts/diagnose_mlp.py",
        )

    expected = {n: d for n, d in safety["files"].items() if protected(n)}
    for name, digest in expected.items():
        if sha256(Path(name).read_bytes()) != digest:
            raise RuntimeError(f"Historical file changed: {name}")
    cfg = configuration(Path("configs/modeling-v2.toml"))
    source = phase2_configuration(cfg["experiment_config"])
    data = training(source["raw_dir"], source["split"]["directory"], source["split"])
    portable = {
        **cfg,
        "experiment_config": "configs/experiment.toml",
        "output": "artifacts/modeling/v2",
    }
    manifest = identity(data, portable)
    directory = cfg["output"] / manifest["experiment_id"]
    legacy = json.loads(
        Path(
            "artifacts/modeling/v1/4ed8d715a7660d054407d486fc67cfc983ba8d741f6e4fb9bd6f60cddcb702b9/inventory.json"
        ).read_bytes()
    )
    if json_bytes(manifest["candidates"]) != json_bytes(legacy["candidates"]):
        raise RuntimeError("Approved candidate inventory changed")

    def snapshot():
        return {
            str(p.relative_to(directory)): sha256(p.read_bytes())
            for p in directory.rglob("*")
            if p.is_file()
        }

    before = snapshot()
    forbidden = AssertionError("R2 verification must not fit or network")
    with (
        patch("socket.socket.connect", side_effect=forbidden),
        patch("socket.socket.connect_ex", side_effect=forbidden),
        patch("socket.create_connection", side_effect=forbidden),
        patch("socket.getaddrinfo", side_effect=forbidden),
    ):
        if main(["verify-models", "--offline", "--config", "configs/modeling-v2.toml"]):
            raise RuntimeError("Preflight verification failed")

        def no_worker(*args):
            raise forbidden

        results = execute(
            data,
            [c for c in inventory() if c["family"] == "mlp" and c["base"] == 0],
            [0],
            directory,
            manifest,
            worker=no_worker,
        )
    if snapshot() != before:
        raise RuntimeError("Restart changed preflight evidence")
    output = {
        "status": "PASS",
        "archive_members_verified": len(safety["files"]),
        "historical_files_unchanged": len(expected),
        "historical_sha256": expected,
        "candidate_specs_unchanged": len(inventory()),
        "principal_fit_budget": 340,
        "checkpoints_reused": len(results),
        "new_fits": 0,
        "network": "blocked",
        "experiment_id": manifest["experiment_id"],
        "result_statuses": [r["status"] for r in results],
    }
    atomic_write(evidence / "preservation.json", json_bytes(output))
    print(json.dumps({k: v for k, v in output.items() if k != "historical_sha256"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
