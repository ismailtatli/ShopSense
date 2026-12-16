"""Run or verify the one authorized Phase 3B-R1 fit; never resumes Phase 3B."""

import argparse
import json
import time
from datetime import UTC, datetime

from shopsense.artifacts import read_record, write_record
from shopsense.schema import DataError
from shopsense.search import bounded
from shopsense.svc_diagnostic import fit_case, prepare, validate_diagnostic
from shopsense.training import offline_context


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    stage = parser.parse_args().stage
    with offline_context():
        manifest, directory, inputs = prepare()
        write_record(directory / "manifest.json", manifest)
        outcome_file = directory / "outcome.json"
        new_fit = False
        if not outcome_file.exists():
            if stage != "run":
                raise DataError("No completed diagnostic to verify")
            reservation = directory / "reservation.json"
            if reservation.exists():
                raise DataError("Unfinished diagnostic reservation; no automatic retry")
            start = time.monotonic()
            write_record(
                reservation,
                {
                    "diagnostic_id": manifest["diagnostic_id"],
                    "started_utc": datetime.now(UTC).isoformat(),
                    "reserved_seconds": 300,
                },
            )
            outcome = bounded(fit_case, inputs, 300)
            new_fit = True
            write_record(
                outcome_file,
                {
                    "diagnostic_id": manifest["diagnostic_id"],
                    "outcome": outcome,
                    "charged_diagnostic_seconds": time.monotonic() - start,
                },
            )
        record = read_record(outcome_file)
        result = validate_diagnostic(record, manifest)
        print(
            json.dumps(
                {
                    "diagnostic_id": manifest["diagnostic_id"],
                    "directory": str(directory),
                    "new_fit": new_fit,
                    **{
                        k: result[k]
                        for k in [
                            "status",
                            "stop_reason",
                            "n_iter",
                            "fit_status",
                            "fit_seconds",
                            "n_support",
                            "warnings",
                        ]
                    },
                    "worker_wall_seconds": record["outcome"]["wall_seconds"],
                    "charged_diagnostic_seconds": record["charged_diagnostic_seconds"],
                },
                sort_keys=True,
            )
        )
    return 0 if result["status"] == "CONVERGED" else 1


if __name__ == "__main__":
    raise SystemExit(run())
