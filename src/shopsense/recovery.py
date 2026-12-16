"""Approved Phase 3B-R2 recovery, explicit equivalence gates and immutable lineage."""

from __future__ import annotations

import json
import tarfile
import tomllib
from pathlib import Path

from shopsense import training
from shopsense.artifacts import atomic_write, read_record, write_record
from shopsense.data import environment, json_bytes, sha256
from shopsense.modeling import inventory
from shopsense.optimization import POLICY
from shopsense.schema import DataError
from shopsense.search import bounded, identity, run_fold, run_refit, validate_result
from shopsense.svc_diagnostic import CANDIDATE, CHECKPOINT, PARENT
from shopsense.svc_recovery import SVC_POLICY, amended_fold, amended_refit

EVIDENCE = Path("artifacts/phase03b_r2_verification")
R1 = Path(
    "artifacts/diagnostics/svc/v1/59aebd0f6bd49fdf875b814bbfca053d3f436e15ad0ad7bb54856561cbd687ae"
)
CONTRACT = {
    "schema_version": 1,
    "phase": "3B-R2",
    "parent_config": "configs/training-v1.toml",
    "parent_experiment": PARENT,
    "output": "artifacts/training/v2",
    "global_seconds": 10800,
    "svc_max_iter": 300000,
    "equivalence_fold": 0,
    "equivalence_atol": 0.0,
    "equivalence_rtol": 0.0,
    "reuse_tree": 80,
    "reuse_svc": 45,
}


def configuration(path=Path("configs/training-v2.toml")):
    cfg = tomllib.loads(path.read_text())
    if json_bytes(cfg) != json_bytes(CONTRACT):
        raise DataError("Unapproved recovery configuration")
    return cfg


def historical(*, archive=False):
    saved = json.loads((EVIDENCE / "safety.json").read_bytes())
    for name, digest in saved["files"].items():
        if name != "MANIFEST.in" and sha256(Path(name).read_bytes()) != digest:
            raise DataError(f"Historical bytes changed: {name}")
    if archive:
        payload = Path(saved["archive"])
        if sha256(payload.read_bytes()) != saved["archive_sha256"]:
            raise DataError("Safety archive changed")
        with tarfile.open(payload) as t:
            for name, digest in saved["files"].items():
                if sha256(t.extractfile(name).read()) != digest:
                    raise DataError("Safety archive payload changed")
    return saved


def parent_records(data, parent, directory):
    specs = {c["candidate_id"]: c for c in inventory()}
    results, failures = [], []
    for p in sorted((directory / "checkpoints").glob("*.json")):
        root = read_record(p)
        r = root["outcome"]["result"]
        spec = specs[r["candidate_id"]]
        key = sha256(json_bytes([PARENT, spec["candidate_id"], r["fold"]]))
        if (
            p.stem != key
            or root["experiment_id"] != PARENT
            or root["task_id"] != key
            or root["schema_version"] != 2
            or root["status"] != r["status"]
            or r["fit_ids_sha256"] != parent["folds"][r["fold"]]["fit_ids_sha256"]
            or r["validation_ids_sha256"] != parent["folds"][r["fold"]]["validation_ids_sha256"]
        ):
            raise DataError("Historical checkpoint/fold identity mismatch")
        item = {
            "path": str(p),
            "sha256": sha256(p.read_bytes()),
            "root": root,
            "result": r,
            "candidate": spec,
        }
        if r["status"] == "FAILED":
            failures.append(item)
            continue
        validate_result(r, spec, r["fold"], parent)
        if spec["family"] not in ("tree", "svc") or r["status"] != "SUCCESS":
            raise DataError("Unexpected reusable historical family/status")
        if spec["family"] == "svc" and (
            len(r["iterations"]) != 1
            or not 0 < r["iterations"][0] < 100000
            or any(w["category"] in ("ConvergenceWarning", "RuntimeWarning") for w in r["warnings"])
        ):
            raise DataError("SVC has insufficient successful termination evidence")
        results.append(item)
    if (
        len(results) != 125
        or len(failures) != 1
        or sum(r["candidate"]["family"] == "tree" for r in results) != 80
        or sum(r["candidate"]["family"] == "svc" for r in results) != 45
        or Path(failures[0]["path"]).stem != CHECKPOINT
    ):
        raise DataError("Historical 80/45/1 inventory mismatch")
    data.verify()
    return results, failures[0]


def context():
    cfg = configuration()
    historical()
    data, parent, olddir = training.context(Path(cfg["parent_config"]))
    if (
        parent["experiment_id"] != PARENT
        or json_bytes(parent) != json_bytes(json.loads((olddir / "inventory.json").read_bytes()))
        or parent["environment"] != environment()
    ):
        raise DataError("Original source/code/environment identity changed")
    records, failure = parent_records(data, parent, olddir)
    review = json.loads(
        Path("artifacts/phase03b_r1_verification/solver_source_review.json").read_bytes()
    )
    import sklearn.svm

    base = Path(sklearn.svm.__file__).parent
    for name, digest in review["installed_source_files"].items():
        if sha256((base / name).read_bytes()) != digest:
            raise DataError("LibSVM source or binary changed since R1")
    diagnostic = read_record(R1 / "outcome.json")
    r = diagnostic["outcome"]["result"]
    if r["status"] != "CONVERGED" or r["fit_status"] != 0 or r["n_iter"] != [114806]:
        raise DataError("R1 diagnostic evidence changed")
    plan = [
        {"candidate_id": r["candidate"]["candidate_id"], "fold": 0, "origin_sha256": r["sha256"]}
        for r in records
        if r["candidate"]["family"] == "svc" and r["result"]["fold"] == 0
    ]
    plan.sort(key=lambda r: r["candidate_id"])
    if len(plan) != 9:
        raise DataError("Expected nine predetermined successful SVC configurations")
    settings = {
        **parent["config"],
        "phase": "3B-R2",
        "output": cfg["output"],
        "recovery": {
            "contract": cfg,
            "parent_experiment_id": PARENT,
            "parent_inventory_sha256": sha256((olddir / "inventory.json").read_bytes()),
            "historical_checkpoint_sha256": {r["path"]: r["sha256"] for r in [*records, failure]},
            "diagnostic_sha256": sha256((R1 / "outcome.json").read_bytes()),
            "svc_policy": SVC_POLICY,
            "equivalence_plan": plan,
            "installed_solver_sha256": review["installed_source_files"],
            "adapter_sha256": {
                name: sha256(Path(__file__).with_name(name).read_bytes())
                for name in ["recovery.py", "svc_recovery.py"]
            },
            "runner_sha256": sha256(Path("scripts/run_phase03b_r2.py").read_bytes()),
        },
    }
    manifest = identity(data, settings)
    if manifest["folds"] != parent["folds"] or json_bytes(manifest["candidates"]) != json_bytes(
        parent["candidates"]
    ):
        raise DataError("Candidate inventory or frozen folds changed")
    return data, manifest, Path(cfg["output"]) / manifest["experiment_id"], records


def seed_budget(directory):
    old = Path("artifacts/training/v1") / PARENT
    prior = training.Budget(old).prior
    diagnostic = read_record(R1 / "outcome.json")["charged_diagnostic_seconds"]
    for phase, amount, origin in [
        ("historical_principal", prior, old / "inventory.json"),
        ("approved_diagnostic", diagnostic, R1 / "outcome.json"),
    ]:
        write_record(
            directory / "budget/charges" / f"carryover-{phase}.json",
            {
                "phase": "carryover",
                "task": phase,
                "charged_seconds": amount,
                "origin": str(origin),
                "origin_sha256": sha256(origin.read_bytes()),
            },
        )
    return prior + diagnostic


def equivalent(old, new):
    # Bit-exact checks are predeclared: same build, inputs, seed and one thread.
    for key in [
        "candidate_id",
        "fold",
        "fit_ids_sha256",
        "validation_ids_sha256",
        "preprocessing_sha256",
        "predictions_sha256",
        "scores_sha256",
        "iterations",
        "metrics",
        "warnings",
        "score_type",
        "prediction_checks",
    ]:
        if json_bytes(old.get(key)) != json_bytes(new.get(key)):
            raise DataError(f"Representative SVC equivalence failed: {key}")
    if new["optimization"].get("fit_status") != 0 or new["status"] != "SUCCESS":
        raise DataError("Representative SVC did not terminate successfully")


def establish(data, manifest, directory, records):
    atomic_write(directory / "inventory.json", json_bytes(manifest))
    seed_budget(directory)
    budget = training.Budget(directory)
    plan = manifest["config"]["recovery"]["equivalence_plan"]
    proofs = []
    try:
        for task in plan:
            origin = next(
                r
                for r in records
                if r["candidate"]["candidate_id"] == task["candidate_id"]
                and r["result"]["fold"] == 0
            )
            target = directory / "equivalence" / f"{task['candidate_id']}-0.json"
            if target.exists():
                proof = read_record(target)
            else:
                outcome = budget.call(
                    "equivalence",
                    f"{task['candidate_id']}:0",
                    amended_fold,
                    (data, origin["candidate"], 0, POLICY),
                    300,
                )
                proof = {
                    "experiment_id": manifest["experiment_id"],
                    "origin": task,
                    "outcome": outcome,
                }
                write_record(target, proof)
            if (
                proof["experiment_id"] != manifest["experiment_id"]
                or proof["origin"] != task
                or proof["outcome"]["kind"] != "result"
            ):
                raise DataError("Incomplete/incompatible equivalence proof")
            equivalent(origin["result"], proof["outcome"]["result"])
            proofs.append({"path": str(target), "sha256": sha256(target.read_bytes()), **task})
        gate = {
            "experiment_id": manifest["experiment_id"],
            "status": "PASS",
            "atol": 0.0,
            "rtol": 0.0,
            "proofs": proofs,
            "tree_verified": 80,
            "svc_verified": 45,
            "svc_actual_old_cap": 100000,
            "svc_amended_cap": 300000,
            "svc_fit_status_evidence": (
                "original checked_fit SUCCESS requires fit_status_=0; "
                "not separately observed in old record"
            ),
            "unreplayed_svc_basis": (
                "inactive iteration guard, identical source/folds/parameters/"
                "preprocessing/build; nine representative exact replays"
            ),
        }
        write_record(directory / "recovery_gate.json", gate)
        gate_hash = sha256((directory / "recovery_gate.json").read_bytes())
        for origin in records:
            r = origin["result"]
            task_id = sha256(json_bytes([manifest["experiment_id"], r["candidate_id"], r["fold"]]))
            lineage = {
                "parent_experiment_id": PARENT,
                "origin_path": origin["path"],
                "origin_sha256": origin["sha256"],
                "origin_result_sha256": sha256(json_bytes(r)),
                "recovery_gate_sha256": gate_hash,
                "method": "unchanged_tree" if r["family"] == "tree" else "inactive_cap_equivalence",
                "origin_svc_max_iter": 100000 if r["family"] == "svc" else None,
                "target_svc_max_iter": 300000 if r["family"] == "svc" else None,
            }
            write_record(
                directory / "checkpoints" / f"{task_id}.json",
                {
                    "task_id": task_id,
                    "experiment_id": manifest["experiment_id"],
                    "schema_version": 2,
                    "status": r["status"],
                    "outcome": origin["root"]["outcome"],
                    "lineage": lineage,
                },
            )
            key = sha256(json_bytes(["cv", f"{r['candidate_id']}:{r['fold']}"]))
            write_record(
                directory / "budget/charges" / f"{key}.json",
                {
                    "phase": "cv",
                    "task": f"{r['candidate_id']}:{r['fold']}",
                    "charged_seconds": 0,
                    "worker_wall_seconds": 0,
                    "outcome_kind": "reused",
                    "origin_sha256": origin["sha256"],
                },
            )
        atomic_write(
            directory / "lineage.json",
            json_bytes(
                {
                    "experiment_id": manifest["experiment_id"],
                    "reused": [
                        {
                            "candidate_id": r["result"]["candidate_id"],
                            "fold": r["result"]["fold"],
                            "path": r["path"],
                            "sha256": r["sha256"],
                        }
                        for r in records
                    ],
                    "recovery_gate_sha256": gate_hash,
                    "historical_failed_checkpoint": CHECKPOINT,
                    "historical_failed_reused": False,
                }
            ),
        )
    finally:
        budget.close()


def recovery_worker(function, args, seconds):
    replacement = (
        amended_fold
        if function is run_fold
        else amended_refit
        if function is run_refit
        else function
    )
    return bounded(replacement, args, seconds)


def validate_gate(manifest, directory, records):
    gate = read_record(directory / "recovery_gate.json")
    if (
        gate["status"] != "PASS"
        or gate["experiment_id"] != manifest["experiment_id"]
        or len(gate["proofs"]) != 9
    ):
        raise DataError("Recovery compatibility gate missing")
    for p in gate["proofs"]:
        path = Path(p["path"])
        if sha256(path.read_bytes()) != p["sha256"]:
            raise DataError("Equivalence evidence changed")
        proof = read_record(path)
        origin = next(
            r
            for r in records
            if r["candidate"]["candidate_id"] == p["candidate_id"] and r["result"]["fold"] == 0
        )
        equivalent(origin["result"], proof["outcome"]["result"])
    expected = {r["sha256"] for r in records}
    actual = set()
    for p in (directory / "checkpoints").glob("*.json"):
        r = read_record(p)
        if "lineage" not in r:
            continue
        link = r["lineage"]
        old = next((r for r in records if r["sha256"] == link["origin_sha256"]), None)
        if (
            old is None
            or sha256(Path(link["origin_path"]).read_bytes()) != link["origin_sha256"]
            or json_bytes(r["outcome"]) != json_bytes(old["root"]["outcome"])
            or link["recovery_gate_sha256"]
            != sha256((directory / "recovery_gate.json").read_bytes())
        ):
            raise DataError("Imported checkpoint lineage mismatch")
        actual.add(link["origin_sha256"])
    if actual != expected:
        raise DataError("All 125 verified imports are required")
    seed_budget(directory)


def recover_failed(data, manifest, directory):
    candidate = next(c for c in inventory() if c["candidate_id"] == CANDIDATE)
    key = sha256(json_bytes([manifest["experiment_id"], CANDIDATE, 0]))
    path = directory / "checkpoints" / f"{key}.json"
    budget = training.Budget(directory, worker=recovery_worker)
    try:
        if path.exists():
            record = read_record(path)
        else:
            outcome = budget.call(
                "cv", f"{CANDIDATE}:0", run_fold, (data, candidate, 0, POLICY), 300
            )
            record = {
                "task_id": key,
                "experiment_id": manifest["experiment_id"],
                "schema_version": 2,
                "status": outcome.get("result", {}).get("status", "FAILED"),
                "outcome": outcome,
                "recovers_historical_failure": CHECKPOINT,
            }
            write_record(path, record)
        if record["outcome"]["kind"] != "result":
            raise DataError("Official failed-candidate recovery failed")
        validate_result(record["outcome"]["result"], candidate, 0, manifest)
        if record["outcome"]["result"]["optimization"].get("fit_status") != 0:
            raise DataError("Official SVC recovery did not terminate successfully")
    finally:
        budget.close()


def search(data, manifest, directory, records):
    validate_gate(manifest, directory, records)
    recover_failed(data, manifest, directory)
    return training.search(data, manifest, directory, worker=recovery_worker)


def refit(data, manifest, directory, records):
    validate_gate(manifest, directory, records)
    return training.refit(data, manifest, directory, worker=recovery_worker)


def verify(data, manifest, directory, records):
    validate_gate(manifest, directory, records)
    result = training.verify(data, manifest, directory)
    historical(archive=True)
    for candidate in inventory():
        if candidate["family"] == "svc":
            for fold in range(5):
                key = sha256(
                    json_bytes([manifest["experiment_id"], candidate["candidate_id"], fold])
                )
                record = read_record(directory / "checkpoints" / f"{key}.json")
                if "lineage" not in record:
                    d = record["outcome"]["result"]["optimization"]
                    if (
                        d.get("fit_status") != 0
                        or d.get("solver_policy") != SVC_POLICY
                        or d.get("finite_parameters_and_preprocessing") is not True
                    ):
                        raise DataError("Missing strict SVC solver evidence")
    from shopsense.artifacts import load_pipeline

    receipts = json.loads((directory / "refit_summary.json").read_bytes())
    for receipt in receipts:
        if receipt["candidate"]["family"] == "svc":
            model = load_pipeline(
                directory / receipt["model_directory"],
                trusted_local=True,
                expected_manifest_sha256=receipt["manifest_sha256"],
            ).named_steps["model"]
            diagnostic = receipt["optimization"]
            if (
                model.max_iter != 300000
                or model.fit_status_ != 0
                or diagnostic.get("solver_policy") != SVC_POLICY
                or diagnostic["n_iter"] != model.n_iter_.tolist()
                or diagnostic["fit_status"] != model.fit_status_
            ):
                raise DataError("SVC final bundle differs from strict solver evidence")
    return {
        **result,
        "phase": "3B-R2",
        "completion": "PHASE03B_COMPLETE",
        "reused_cv": 125,
        "new_cv": 205,
        "representative_replays": 9,
        "historical_checkpoints_unchanged": 126,
    }
