"""Frozen Phase 4 stages: no fitting, retuning, model replacement or dashboard."""

import argparse
import json

from shopsense import evaluation
from shopsense.training import offline_context


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "evaluate", "render"))
    stage = parser.parse_args().stage
    with offline_context(), evaluation.no_fitting():
        if stage == "freeze":
            contract, directory = evaluation.freeze()
        elif stage == "evaluate":
            contract, directory = evaluation.evaluate()
        else:
            contract, directory = evaluation.frozen()
            evaluation.render(contract, directory)
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "stage": stage,
                    "evaluation_id": contract["evaluation_id"],
                    "directory": str(directory),
                }
            )
        )


if __name__ == "__main__":
    run()
