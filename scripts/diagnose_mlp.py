"""Run only the eight authorized Phase 3A-R1 anchor fits, offline on frozen fold 0."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from shopsense.artifacts import atomic_write, read_record, write_record
from shopsense.cli import phase2_configuration
from shopsense.data import environment, json_bytes, sha256
from shopsense.mlp_diagnostic import CAPS, anchors, fit_anchor, historical_records
from shopsense.schema import DataError
from shopsense.search import bounded, folds
from shopsense.split import training


def verify_preserved(snapshot: Path) -> dict:
    expected = json.loads(snapshot.read_bytes())
    for name, digest in expected.items():
        if sha256(Path(name).read_bytes()) != digest:
            raise DataError(f"Historical file changed: {name}")
    return {
        "status": "PASS",
        "unchanged_files": len(expected),
        "snapshot_sha256": sha256(snapshot.read_bytes()),
    }


def figures(results: list[dict], directory: Path) -> None:
    from shopsense.visualization import pyplot, theme

    plt = pyplot()
    with plt.rc_context(theme()):
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
        for spec, ax in zip(anchors(), axes.flat, strict=True):
            for cap in CAPS:
                r = next(
                    r
                    for r in results
                    if r["candidate"]["candidate_id"] == spec["candidate_id"] and r["cap"] == cap
                )
                ax.plot(
                    range(1, r["n_iter"] + 1),
                    r["loss_curve"],
                    label=f"cap={cap}; n={r['n_iter']}; {r['status']}",
                    linestyle="--" if cap == 500 else "-",
                    linewidth=1.5,
                )
            ax.axvline(500, color="#64748B", linewidth=0.8)
            ax.set(
                title=f"{spec['feature_set']} · {spec['weighting']}",
                xlabel="Training epoch",
                ylabel="Recorded stochastic training loss",
            )
            ax.legend(fontsize=8)
        fig.suptitle("MLP anchor optimization · frozen fitting fold 0 only", fontsize=16)
        fig.supxlabel(
            "Fresh fits · seed 42 · no validation/test predictions · weighted objectives differ",
            fontsize=9,
        )
        for ext in ("png", "pdf"):
            fig.savefig(
                directory / f"loss_curves.{ext}",
                dpi=300,
                metadata=None if ext == "png" else {"CreationDate": None, "ModDate": None},
            )
        plt.close(fig)


def run() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="Explicit intent; networking is always blocked"
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="Require all checkpoints; zero fits"
    )
    args = parser.parse_args()
    snapshot = Path("artifacts/phase03a_r1_verification/preserved_before.json")
    preservation = verify_preserved(snapshot)
    forbidden = AssertionError("MLP diagnostics must run offline")
    with (
        patch("socket.socket.connect", side_effect=forbidden),
        patch("socket.socket.connect_ex", side_effect=forbidden),
        patch("socket.create_connection", side_effect=forbidden),
        patch("socket.getaddrinfo", side_effect=forbidden),
    ):
        config = phase2_configuration(Path("configs/experiment.toml"))
        data = training(config["raw_dir"], config["split"]["directory"], config["split"])
        fit, _ = folds(data)[0]
        old = historical_records(Path("artifacts/modeling/v1"))
        manifest = {
            "schema_version": 1,
            "scope": "Phase 3A-R1 training-loss diagnosis only",
            "caps": list(CAPS),
            "fold": 0,
            "seed": 42,
            "fresh_independent_fits": True,
            "selection_permitted": False,
            "environment": environment(),
            "source_sha256": data.manifest["source_sha256"],
            "assignment_sha256": data.manifest["assignment_sha256"],
            "split_id": data.manifest["split_id"],
            "training_fingerprint": data.fingerprint,
            "fit_ids_sha256": sha256(json_bytes(data.assignments.iloc[fit].row_id.tolist())),
            "fit_rows": len(fit),
            "anchors": anchors(),
            "historical_artifacts_sha256": {r["artifact"]: r["artifact_sha256"] for r in old},
            "code_sha256": {
                str(p): sha256(p.read_bytes())
                for p in (
                    Path(__file__),
                    Path("src/shopsense/mlp_diagnostic.py"),
                    Path("src/shopsense/modeling.py"),
                    Path("src/shopsense/preprocessing.py"),
                    Path("src/shopsense/search.py"),
                )
            },
            "worker_seconds": 300,
            "global_seconds": 600,
        }
        diagnostic_id = sha256(json_bytes(manifest))
        directory = Path("artifacts/diagnostics/phase03a_r1/v1") / diagnostic_id
        atomic_write(directory / "manifest.json", json_bytes(manifest))
        atomic_write(directory / "historical_records.json", json_bytes(old))
        results = []
        outcomes = []
        new_fits = 0
        start = time.monotonic()
        previous_seconds = 0.0
        for p in (directory / "checkpoints").glob("*.json"):
            previous_seconds += read_record(p)["outcome"]["wall_seconds"]
        for spec in anchors():
            for cap in CAPS:
                key = f"{spec['candidate_id']}__{cap}"
                path = directory / "checkpoints" / f"{key}.json"
                if path.exists():
                    record = read_record(path)
                    if record.get("diagnostic_id") != diagnostic_id or record.get("task_id") != key:
                        raise DataError("Diagnostic checkpoint identity mismatch")
                    outcome = record["outcome"]
                else:
                    if args.verify_only:
                        raise DataError("Incomplete diagnostics; verify-only cannot fit")
                    remaining = 600 - previous_seconds - (time.monotonic() - start)
                    if remaining <= 0:
                        raise DataError("Diagnostic global budget exhausted")
                    outcome = bounded(fit_anchor, (data, spec, cap), min(300, remaining))
                    outcome = json.loads(json_bytes(outcome))
                    write_record(
                        path, {"diagnostic_id": diagnostic_id, "task_id": key, "outcome": outcome}
                    )
                    new_fits += 1
                if outcome["kind"] != "result":
                    raise DataError(f"Diagnostic worker failed: {outcome}")
                result = outcome["result"]
                if (
                    result["candidate"] != json.loads(json_bytes(spec))
                    or result["cap"] != cap
                    or result["fit_ids_sha256"] != manifest["fit_ids_sha256"]
                    or result["n_iter"] != len(result["loss_curve"])
                    or not result["finite_parameters_optimizer_and_loss"]
                ):
                    raise DataError("Invalid diagnostic result")
                outcomes.append(outcome)
                results.append(result)
                print(
                    f"{spec['feature_set']} {spec['weighting']} cap={cap}: "
                    f"{result['status']} n={result['n_iter']} fit={result['fit_seconds']:.3f}s",
                    flush=True,
                )
        comparisons = []
        for spec in anchors():
            base = next(
                r
                for r in results
                if r["candidate"] == json.loads(json_bytes(spec)) and r["cap"] == 500
            )
            long = next(
                r
                for r in results
                if r["candidate"] == json.loads(json_bytes(spec)) and r["cap"] == 1000
            )
            if not np.array_equal(base["loss_curve"], long["loss_curve"][: base["n_iter"]]):
                raise DataError("Fresh 500/1000 optimization prefixes differ")
            matches = [r for r in old if r["candidate"]["candidate_id"] == spec["candidate_id"]]
            if not matches:
                raise DataError("Missing historical anchor")
            for historical in matches:
                prior = historical["result"]
                if (
                    prior["iterations"] != base["n_iter"]
                    or prior["preprocessing_sha256"] != base["preprocessing"]["state_sha256"]
                    or prior["loss_summary"]["final"] != base["loss_summary"]["final"]
                    or prior["loss_summary"]["minimum"] != base["loss_summary"]["best"]
                ):
                    raise DataError("500-epoch reconstruction differs from recorded evidence")
            comparisons.append(
                {
                    "candidate_id": spec["candidate_id"],
                    "feature_set": spec["feature_set"],
                    "weighting": spec["weighting"],
                    "prefix_identical": True,
                    "historical_matches": len(matches),
                    "loss_drop_500_to_final": base["loss_summary"]["final"]
                    - long["loss_summary"]["final"],
                    "best_loss_drop_500_to_final": base["loss_summary"]["best"]
                    - long["loss_summary"]["best"],
                    "status_1000": long["status"],
                }
            )
        atomic_write(directory / "results.json", json_bytes(results))
        atomic_write(directory / "comparisons.json", json_bytes(comparisons))
        rows = [
            {
                "candidate_id": r["candidate"]["candidate_id"],
                "feature_set": r["candidate"]["feature_set"],
                "weighting": r["candidate"]["weighting"],
                "cap": r["cap"],
                **epoch,
            }
            for r in results
            for epoch in r["epoch_diagnostics"]
        ]
        atomic_write(
            directory / "loss_curves.csv",
            pd.DataFrame(rows).to_csv(index=False, float_format="%.17g").encode(),
        )
        if not args.verify_only:
            figures(results, directory)
        preservation = verify_preserved(snapshot)
        status = {
            "diagnostic_id": diagnostic_id,
            "directory": str(directory),
            "fits": len(results),
            "converged_1000": sum(r["status"] == "converged" and r["cap"] == 1000 for r in results),
            "total_worker_seconds": sum(r["wall_seconds"] for r in outcomes),
            "total_fit_seconds": sum(r["fit_seconds"] for r in results),
            "preservation": preservation,
            "selection_permitted": False,
        }
        atomic_write(directory / "summary.json", json_bytes(status))
        atomic_write(
            Path("artifacts/phase03a_r1_verification/diagnostic_reference.json"), json_bytes(status)
        )
        print(json.dumps({**status, "new_fits_this_command": new_fits}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
