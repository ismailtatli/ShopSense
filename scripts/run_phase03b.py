"""Authorized frozen Phase 3B execution. Never reads holdout for model development."""

import argparse
import json
from pathlib import Path

from shopsense.artifacts import atomic_write
from shopsense.data import json_bytes
from shopsense.training import context, offline_context, refit, search, verify


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "search", "refit", "verify"))
    parser.add_argument("--config", type=Path, default=Path("configs/training-v1.toml"))
    args = parser.parse_args()
    with offline_context():
        data, manifest, directory = context(args.config)
        if args.stage == "plan":
            atomic_write(directory / "inventory.json", json_bytes(manifest))
            result = {
                "status": "PASS",
                "experiment_id": manifest["experiment_id"],
                "candidate_specs": len(manifest["candidates"]),
                "cv_fits": 330,
                "refits": 10,
            }
        elif args.stage == "search":
            selection = search(data, manifest, directory)
            result = {"status": "PASS", "cv_fits": 330, "selected": len(selection["selected"])}
        elif args.stage == "refit":
            receipts = refit(data, manifest, directory)
            result = {"status": "PASS", "refits": len(receipts)}
        else:
            result = verify(data, manifest, directory)
        print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
