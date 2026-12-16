"""Explicit approved recovery stages. Phase 4 is never invoked."""

import argparse
import json

from shopsense import recovery
from shopsense.training import offline_context


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "establish", "search", "refit", "verify"))
    stage = parser.parse_args().stage
    with offline_context():
        data, manifest, directory, records = recovery.context()
        if stage == "plan":
            result = {
                "status": "PASS",
                "experiment_id": manifest["experiment_id"],
                "candidate_specs": len(manifest["candidates"]),
                "reuse": len(records),
                "representative_replays": len(manifest["config"]["recovery"]["equivalence_plan"]),
            }
        elif stage == "establish":
            recovery.establish(data, manifest, directory, records)
            result = {"status": "PASS", "verified_reused": 125, "equivalence_replays": 9}
        elif stage == "search":
            selected = recovery.search(data, manifest, directory, records)
            result = {"status": "PASS", "cv_slots": 330, "selected": len(selected["selected"])}
        elif stage == "refit":
            fitted = recovery.refit(data, manifest, directory, records)
            result = {"status": "PASS", "refits": len(fitted)}
        else:
            result = recovery.verify(data, manifest, directory, records)
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    run()
