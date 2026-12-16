"""Reproduce every audit export with socket networking blocked, preserving source bytes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from shopsense.cli import configuration, main
from shopsense.data import CSV_NAME, MANIFEST_NAME, sha256


def run() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    args = parser.parse_args()
    config = configuration(args.config)

    def snapshot(directory: Path) -> dict[str, str]:
        return {
            str(p.relative_to(directory)): sha256(p.read_bytes())
            for p in sorted(directory.rglob("*"))
            if p.is_file()
        }

    source_before = {
        name: sha256((config["raw_dir"] / name).read_bytes()) for name in (CSV_NAME, MANIFEST_NAME)
    }
    blocked = AssertionError("Offline verification attempted network access")
    with (
        patch("socket.create_connection", side_effect=blocked),
        patch("socket.socket.connect", side_effect=blocked),
        patch("socket.socket.connect_ex", side_effect=blocked),
        patch("socket.getaddrinfo", side_effect=blocked),
    ):
        if main(["verify", "--config", str(args.config)]) != 0:
            raise RuntimeError("Offline dataset verification failed")
        arguments = ["audit", "--offline", "--config", str(args.config)]
        if main(arguments) != 0:
            raise RuntimeError("First offline audit failed")
        first = snapshot(config["audit_dir"])
        if main(arguments) != 0:
            raise RuntimeError("Second offline audit failed")
        second = snapshot(config["audit_dir"])
        if first != second:
            raise RuntimeError("Audit exports differ between identical offline runs")
    source_after = {
        name: sha256((config["raw_dir"] / name).read_bytes()) for name in (CSV_NAME, MANIFEST_NAME)
    }
    if source_before != source_after:
        raise RuntimeError("Source or provenance bytes changed")
    print(
        json.dumps(
            {
                "status": "PASS",
                "network": "blocked",
                "source_unchanged": True,
                "deterministic_files": len(first),
                "output_sha256": first,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
