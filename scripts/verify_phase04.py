"""Verify and reproduce frozen holdout outputs offline; all model inference forbidden."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from shopsense import evaluation
from shopsense.artifacts import atomic_write
from shopsense.data import json_bytes, sha256
from shopsense.training import offline_context


def run():
    forbidden = AssertionError("Offline verification cannot load models or make predictions")
    with (
        offline_context(),
        evaluation.no_fitting(),
        patch("shopsense.evaluation.load_pipeline", side_effect=forbidden),
        patch("sklearn.pipeline.Pipeline.predict", side_effect=forbidden),
        patch("sklearn.pipeline.Pipeline.predict_proba", side_effect=forbidden),
        patch("sklearn.pipeline.Pipeline.decision_function", side_effect=forbidden),
    ):
        contract, directory = evaluation.frozen()
        history = evaluation.history(archive=True)
        before = {
            str(p.relative_to(directory)): sha256(p.read_bytes())
            for p in directory.rglob("*")
            if p.is_file()
        }
        records = evaluation.prediction_records(contract, directory)
        with tempfile.TemporaryDirectory(prefix="shopsense-phase04-reproduce-") as temp:
            evaluation.render(contract, directory, Path(temp))
            for p in Path(temp).rglob("*"):
                if p.is_file() and p.read_bytes() != (directory / p.relative_to(temp)).read_bytes():
                    raise RuntimeError(
                        f"Frozen result/figure does not reproduce: {p.relative_to(temp)}"
                    )
        if before != {
            str(p.relative_to(directory)): sha256(p.read_bytes())
            for p in directory.rglob("*")
            if p.is_file()
        }:
            raise RuntimeError("Read-only verification altered evaluation artifacts")
        output = {
            "status": "PASS",
            "completion": "PHASE04_COMPLETE",
            "evaluation_id": contract["evaluation_id"],
            "experiment_id": contract["experiment_id"],
            "primary_model_id": contract["configuration"]["primary_candidate"],
            "models": len(records),
            "holdout_rows": contract["inputs"]["holdout_rows"],
            "class_support": contract["inputs"]["class_support"],
            "figure_files": sum(p.endswith((".png", ".pdf")) for p in before),
            "historical_files_unchanged": len(history["files"]) - 1,
            "archive_members_verified": len(history["files"]),
            "new_predictions_in_verification": 0,
            "fit_calls": 0,
            "retuning": False,
            "output_sha256": before,
        }
        atomic_write(evaluation.EVIDENCE / "verification.json", json_bytes(output))
        print(json.dumps({k: v for k, v in output.items() if k != "output_sha256"}, sort_keys=True))


if __name__ == "__main__":
    run()
