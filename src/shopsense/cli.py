"""Small CLI: only acquire can access the network."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import tomllib
from pathlib import Path

from shopsense.audit import export, plot_raw, profile
from shopsense.data import acquire, cached
from shopsense.schema import DataError, validate

PHASE2_COMMANDS = ("split", "verify-split", "eda", "check-preprocessing")
MODELING_COMMANDS = (
    "plan-models",
    "preflight-models",
    "verify-models",
    "search-models",
    "refit-models",
)


def run_modeling(command: str, path: Path) -> int:
    from shopsense.artifacts import atomic_write, read_record
    from shopsense.data import json_bytes
    from shopsense.modeling import api_contract
    from shopsense.modeling import configuration as model_configuration
    from shopsense.search import identity, preflight, validate_result
    from shopsense.split import training

    config = model_configuration(path)
    if command in ("search-models", "refit-models"):
        raise DataError("Phase 3A permits preflight only; explicit Phase 3B authorization required")
    source = phase2_configuration(config["experiment_config"])
    data = training(source["raw_dir"], source["split"]["directory"], source["split"])
    portable = {
        **config,
        "experiment_config": "configs/experiment.toml",
        "output": str(config["output"].relative_to(path.resolve().parent.parent)),
    }
    manifest = identity(data, portable)
    directory = config["output"] / manifest["experiment_id"]
    api_contract()
    if command == "plan-models":
        atomic_write(directory / "inventory.json", json_bytes(manifest))
        result = {
            "status": "PASS",
            "experiment_id": manifest["experiment_id"],
            "budget": manifest["budget"],
            "api": api_contract(),
        }
    elif command == "preflight-models":
        report = preflight(data, directory, portable)
        result = {
            k: report[k]
            for k in (
                "scope",
                "fits",
                "successful",
                "nonconverged",
                "converged",
                "budget_capped",
                "failed",
                "selection_permitted",
                "experiment_id",
            )
        }
    else:
        from shopsense.artifacts import safe_path

        saved = json.loads(safe_path(directory / "inventory.json").read_bytes())
        if json_bytes(saved) != json_bytes(manifest):
            raise DataError("Saved experiment inventory mismatch")
        report = json.loads(safe_path(directory / "preflight.json").read_bytes())
        expected = [
            c
            for c in manifest["candidates"]
            if c["base"] == 0 and (config.get("schema_version") != 2 or c["family"] == "mlp")
        ]
        if report.get("fits") != len(expected) or len(report.get("results", [])) != len(expected):
            raise DataError("Incomplete preflight report")
        from shopsense.data import sha256

        for candidate in expected:
            key = sha256(json_bytes([manifest["experiment_id"], candidate["candidate_id"], 0]))
            record = read_record(directory / "checkpoints" / f"{key}.json")
            outcome = record.get("outcome", {})
            if record.get("task_id") != key or outcome.get("kind") != "result":
                raise DataError("Preflight checkpoint failed")
            validate_result(outcome["result"], candidate, 0, manifest)
            if outcome["result"] not in report["results"]:
                raise DataError("Preflight report/checkpoint mismatch")
        result = {
            "status": "PASS",
            "verified_checkpoints": len(expected),
            "selection_permitted": False,
        }
    print(json.dumps(result, sort_keys=True))
    return 0


def phase2_configuration(path: Path) -> dict:
    config = configuration(path)
    if any(not isinstance(config.get(section), dict) for section in ("split", "development")):
        raise DataError("Phase 2 requires split and development configuration tables")
    root = path.resolve().parent.parent
    for section, key, parent in (
        ("split", "directory", "data/splits"),
        ("development", "eda_directory", "artifacts/eda"),
        ("development", "preprocessing_report", "artifacts/preprocessing"),
    ):
        value = config.get(section, {}).get(key)
        if not isinstance(value, str) or not value:
            raise DataError(f"Config requires {section}.{key}")
        resolved = (root / value).resolve()
        if (
            not resolved.is_relative_to((root / parent).resolve())
            or resolved == (root / parent).resolve()
        ):
            raise DataError(f"{section}.{key} must be a versioned path inside {parent}")
        config[section][key] = resolved
    expected_future = {
        "seed": 42,
        "holdout_fraction": 0.2,
        "cv_folds": 5,
        "selection_metric": "average_precision",
    }
    if config.get("future_protocol") != expected_future:
        raise DataError("Approved future experiment protocol changed")
    expected_development = {
        "numeric_imputation": "median",
        "categorical_imputation": "__missing__",
        "unknown_categories": "ignore",
        "numeric_transform": "identity",
        "output": "dense_float64",
        "figure_dpi": 300,
    }
    if any(config["development"].get(k) != v for k, v in expected_development.items()):
        raise DataError("Unapproved preprocessing/visualization setting")
    from shopsense.split import policy

    policy(config["split"])
    for key in ("source_sha256", "assignment_sha256"):
        value = config["split"].get(key)
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise DataError(f"Phase 2 requires a pinned {key}")
    return config


def run_phase2(command: str, path: Path) -> int:
    # Lazy imports preserve the Phase 1 base package's optional-dependency boundary.
    from shopsense.data import json_bytes
    from shopsense.split import freeze, load, training

    config = phase2_configuration(path)
    args = config["raw_dir"], config["split"]["directory"], config["split"]
    if command in ("split", "verify-split"):
        manifest = freeze(*args) if command == "split" else load(*args)[2]
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "split_id": manifest["split_id"],
                    "assignment_sha256": manifest["assignment_sha256"],
                    "diagnostics": manifest["diagnostics"],
                },
                sort_keys=True,
            )
        )
    elif command == "eda":
        from shopsense.eda import generate

        result = generate(training(*args), config["development"]["eda_directory"])
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "training_rows": result["training_rows"],
                    "files": len(result["output_sha256"]),
                    "split_id": result["split_id"],
                },
                sort_keys=True,
            )
        )
    else:
        from shopsense.preprocessing import check_training_folds

        result = check_training_folds(training(*args))
        target = config["development"]["preprocessing_report"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(json_bytes(result))
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "status",
                        "split_id",
                        "configurations_checked",
                        "holdout_fit_calls",
                        "holdout_transform_calls",
                    )
                },
                sort_keys=True,
            )
        )
    return 0


def configuration(path: Path) -> dict:
    try:
        config = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise DataError(f"Cannot read config {path}: {exc}") from exc
    expected = {
        "dataset_id": 468,
        "expected_rows": 12330,
        "expected_features": 17,
        "negative_count": 10422,
        "positive_count": 1908,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise DataError(f"Config {key}: expected {value}; protocol changes require review")
    root = path.resolve().parent.parent
    for key in ("raw_dir", "audit_dir"):
        value = config.get(key)
        if not isinstance(value, str) or not value:
            raise DataError(f"Config requires {key}")
        location = (root / value).resolve()
        if not location.is_relative_to(root):
            raise DataError(f"Config {key} must stay inside the project root")
        config[key] = location
    if config["raw_dir"] == config["audit_dir"] or config["audit_dir"].is_relative_to(
        config["raw_dir"]
    ):
        raise DataError("Audit outputs must be separate from the raw snapshot")
    multiplier = config.get("iqr_multiplier", 1.5)
    if (
        isinstance(multiplier, bool)
        or not isinstance(multiplier, (int, float))
        or not math.isfinite(multiplier)
        or multiplier <= 0
    ):
        raise DataError("Config iqr_multiplier must be finite and positive")
    return config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ShopSense Phase 0–1 data integrity tools")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("acquire", "verify", "audit", *PHASE2_COMMANDS, *MODELING_COMMANDS):
        sub = subparsers.add_parser(command)
        sub.add_argument(
            "--config",
            type=Path,
            default=Path(
                "configs/modeling-v1.toml"
                if command in MODELING_COMMANDS
                else "configs/experiment.toml"
            ),
        )
        if command == "audit" or command in (*PHASE2_COMMANDS, *MODELING_COMMANDS):
            sub.add_argument(
                "--offline", action="store_true", help="Explicit intent; audit is always offline"
            )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.command in MODELING_COMMANDS:
            return run_modeling(args.command, args.config)
        if args.command in PHASE2_COMMANDS:
            return run_phase2(args.command, args.config)
        config = configuration(args.config)
        if args.command == "acquire":
            manifest = acquire(config["raw_dir"])
            print(json.dumps({"status": "PASS", "sha256": manifest["sha256"]}, sort_keys=True))
            return 0
        raw, manifest = cached(config["raw_dir"])
        if args.command == "verify":
            typed = validate(raw)
            print(
                json.dumps(
                    {
                        "status": "PASS",
                        "rows": len(typed),
                        "features": len(typed.columns) - 1,
                        "target_counts": {
                            str(k): int(v) for k, v in typed.Revenue.value_counts().items()
                        },
                        "sha256": manifest["sha256"],
                    },
                    sort_keys=True,
                )
            )
        else:
            summary = profile(raw, multiplier=config.get("iqr_multiplier", 1.5))
            export(summary, config["audit_dir"], source_hash=manifest["sha256"])
            if summary["valid"]:
                plot_raw(raw, config["audit_dir"] / "figures")
            logging.info(
                "Audit %s: %s", "PASS" if summary["valid"] else "FAIL", config["audit_dir"]
            )
            if not summary["valid"]:
                raise DataError("; ".join(summary["errors"]))
        return 0
    except (DataError, OSError, ValueError) as exc:
        logging.error("%s", exc)
        return 2
    except ImportError as exc:
        logging.error(
            "Optional dependency unavailable: %s; install shopsense[analysis] for Phase 2", exc
        )
        return 2


if __name__ == "__main__":
    sys.exit(main())
