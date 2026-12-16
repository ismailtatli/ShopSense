"""Reproduce Phase 2 artifacts with networking blocked and historical bytes protected."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from shopsense.cli import main, phase2_configuration
from shopsense.data import sha256


def snapshot(directory: Path) -> dict[str, str]:
    return {
        str(p.relative_to(directory)): sha256(p.read_bytes())
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def run() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    args = parser.parse_args()
    config = phase2_configuration(args.config)
    root = args.config.resolve().parent.parent
    protected = {
        str(path.relative_to(root)): snapshot(path)
        for path in (config["raw_dir"], config["split"]["directory"], root / "artifacts/audit")
    }
    forbidden = AssertionError("Phase 2 reproduction attempted network access")
    rounds = []
    with (
        patch("socket.socket.connect", side_effect=forbidden),
        patch("socket.socket.connect_ex", side_effect=forbidden),
        patch("socket.getaddrinfo", side_effect=forbidden),
        patch("socket.create_connection", side_effect=forbidden),
    ):
        for _ in range(2):
            for command in ("verify-split", "check-preprocessing", "eda"):
                if main([command, "--offline", "--config", str(args.config)]) != 0:
                    raise RuntimeError(f"Offline {command} failed")
            rounds.append(
                {
                    "eda": snapshot(config["development"]["eda_directory"]),
                    "preprocessing": sha256(
                        config["development"]["preprocessing_report"].read_bytes()
                    ),
                }
            )
    if rounds[0] != rounds[1]:
        raise RuntimeError("Phase 2 outputs are not byte-reproducible")
    if protected != {name: snapshot(root / name) for name in protected}:
        raise RuntimeError("Historical source, split or Phase 1 audit was changed")
    result = {
        "status": "PASS",
        "network": "blocked",
        "identical_eda_files": len(rounds[0]["eda"]),
        "preprocessing_reproduced": True,
        "protected_bytes_unchanged": True,
        "outputs": rounds[0],
    }
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
