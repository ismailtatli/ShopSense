"""Final refits with checked, immutable CSV publication handoff; no Phase 4."""

import argparse
import json

from shopsense import finalization, recovery, training


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("refit", "verify"))
    stage = parser.parse_args().stage
    with training.offline_context():
        data, manifest, directory, records = recovery.context()
        if stage == "refit":
            result = {
                "status": "PASS",
                "refits": len(finalization.refit(data, manifest, directory, records)),
            }
        else:
            result = finalization.verify(data, manifest, directory, records)
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    run()
