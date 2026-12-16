"""Actual four-screen entry point plus independent count-arithmetic checks.

The older UI suites exercise the retained R5 components through their own renderer;
this suite verifies the public application and its new presentation contract.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    matthews_corrcoef,
)
from streamlit.testing.v1 import AppTest

from shopsense import dashboard_final_en as live_page
from shopsense import dashboard_presentation as presentation
from shopsense import evaluation
from shopsense.artifacts import load_pipeline
from shopsense.dashboard_artifacts import Artifacts
from shopsense.dashboard_pages_models import combined_rows
from shopsense.dashboard_schema import session_frame
from shopsense.schema import DataError


def app(page="Dataset", *, expected_error=False):
    at = AppTest.from_file(Path("app/streamlit_app.py").absolute(), default_timeout=60).run()
    at.radio(key="en_academic_page").set_value(page).run()
    assert not at.exception
    assert bool(at.error) is expected_error
    return at


@pytest.mark.parametrize("counts", [(80, 5, 7, 8), (85, 0, 15, 0), (0, 85, 0, 15), (85, 0, 0, 15)])
def test_derived_metrics_and_report_match_independent_sklearn(counts):
    tn, fp, fn, tp = counts
    row = dict(zip(("tn", "fp", "fn", "tp"), counts, strict=True))
    derived = presentation.derived_counts(row)
    y = [0] * (tn + fp) + [1] * (fn + tp)
    pred = [0] * tn + [1] * fp + [0] * fn + [1] * tp
    assert derived["mcc"] == pytest.approx(matthews_corrcoef(y, pred))
    assert derived["kappa"] == pytest.approx(cohen_kappa_score(y, pred))
    assert derived["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, pred))
    report = classification_report(y, pred, labels=[0, 1], zero_division=0, output_dict=True)
    for label in ("0", "1", "macro avg", "weighted avg"):
        assert derived["classification_report"][label] == pytest.approx(report[label])
    assert np.asarray(derived["row_normalized_confusion"]).sum(axis=1).tolist() == [1, 1]


@pytest.mark.parametrize("counts", [(-1, 2, 3, 4), (1.5, 2, 3, 4), (True, 2, 3, 4), (0, 0, 0, 0)])
def test_invalid_counts_are_not_silently_repaired(counts):
    with pytest.raises(DataError):
        presentation.derived_counts(dict(zip(("tn", "fp", "fn", "tp"), counts, strict=True)))


@pytest.mark.integration
def test_presentation_is_bound_to_original_sources_and_modes():
    store = Artifacts()
    results = store.results()
    evidence = presentation.load(store)
    assert evidence["training_rows"] == 9864
    assert len(evidence["models"]) == 10 and len(evidence["candidates"]) == 66
    assert evidence["training_fingerprint"] == results.contract["inputs"]["training_fingerprint"]
    for mode in ("full", "without_PageValues"):
        rows = combined_rows(results, evidence, mode)
        assert len(rows) == 5 and {r["feature_set"] for r in rows} == {mode}
        for row in rows:
            report = evidence["models"][row["model_id"]]["classification_report"]
            assert report["1"]["support"] == 382 and report["0"]["support"] == 2084
            assert report["1"]["f1-score"] == pytest.approx(row["f1"])
    dummy = results.model("dummy", "full")
    assert evidence["models"][dummy.model_id]["undefined_positive_precision"]


@pytest.mark.integration
@pytest.mark.parametrize(
    "family,mode", [(f, m) for f in ("tree", "forest") for m in ("full", "without_PageValues")]
)
def test_onehot_importances_preserve_mass_and_exact_transformer_order(family, mode):
    store = Artifacts()
    spec = store.results().model(family, mode)
    with evaluation.no_fitting():
        model = load_pipeline(
            store.root / spec.directory,
            trusted_local=True,
            expected_manifest_sha256=spec.manifest_sha256,
        )
        mapped = presentation.importance_mapping(model)
    assert [r["encoded"] for r in mapped["encoded"]] == model.named_steps[
        "preprocess"
    ].get_feature_names_out().tolist()
    np.testing.assert_array_equal(
        [r["importance"] for r in mapped["encoded"]],
        model.named_steps["model"].feature_importances_,
    )
    assert sum(r["importance"] for r in mapped["original"]) == pytest.approx(1)
    assert len(mapped["original"]) == (17 if mode == "full" else 16)
    assert ("PageValues" in {r["feature"] for r in mapped["original"]}) == (mode == "full")


@pytest.mark.integration
def test_changed_derived_output_fails_closed(tmp_path, monkeypatch):
    store = Artifacts()
    results = store.results()
    research, hashes = presentation.research_inputs(store, results)
    directory = tmp_path / presentation.DIRECTORY
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_bytes(
        (Path(presentation.DIRECTORY) / "manifest.json").read_bytes()
    )
    (directory / "analysis.json").write_text("{}")
    fake = SimpleNamespace(root=tmp_path, files=store.files, results=lambda: results)
    monkeypatch.setattr(presentation, "research_inputs", lambda *args: (research, hashes))
    with pytest.raises(DataError, match="özeti"):
        presentation.load(fake)


@pytest.mark.integration
def test_all_four_localized_screens_show_the_instructor_evidence():
    with (
        evaluation.no_fitting(),
        patch.object(evaluation, "input_snapshot", side_effect=AssertionError("Holdout closed")),
        patch.object(live_page, "predict", side_effect=AssertionError("Click required")),
    ):
        at = app()
        names = [name for name, _ in live_page.STEPS]
        assert at.radio(key="en_academic_page").options == [live_page.PAGE_LABELS[n] for n in names]
        for name in names:
            at.radio(key="en_academic_page").set_value(name).run()
            assert not at.exception and not at.error, name
            assert at.title
        at.radio(key="en_academic_page").set_value("Models & Results").run()
        text = " ".join(m.value for m in at.markdown)
        assert any("ROC Curves" in heading.value for heading in at.subheader)
        assert "Precision" in text and "Recall" in text
        assert any("Confusion Matrix" in heading.value for heading in at.subheader)
        assert "Dummy Classifier" in text


@pytest.mark.integration
@pytest.mark.parametrize("profile", list(live_page.PROFILES))
def test_live_demo_calls_only_four_real_classifiers_with_identical_inputs(profile):
    with (
        evaluation.no_fitting(),
        patch.object(evaluation, "input_snapshot", side_effect=AssertionError("Holdout closed")),
        patch.object(live_page, "predict", wraps=live_page.predict) as calls,
    ):
        at = app("Live Demo")
        at.selectbox(key="en_demo_profile").set_value(profile).run()
        assert calls.call_count == 0
        at.button(key="en_run_demo").click().run()
        assert not at.exception and not at.error
        assert calls.call_count == 4
        assert [call.args[1] for call in calls.call_args_list] == list(live_page.MAIN_MODELS)
        assert all(call.args[2] == "full" for call in calls.call_args_list)
        assert all(call.args[0] == live_page.PROFILES[profile] for call in calls.call_args_list)
        predictions = at.session_state["en_demo_results"][1]
        assert len(predictions) == 4
        assert predictions[1].score_kind == "decision_margin"
        assert all(p.fitted_state_unchanged and p.fit_calls == 0 for p in predictions)
        text = " ".join(x.value for x in [*at.markdown, *at.caption])
        assert (
            "olasılık değildir" in text and "kalibre edilmiş satın alma olasılığı değildir" in text
        )


def test_synthetic_profiles_are_complete_and_valid_in_both_scopes():
    for values in live_page.PROFILES.values():
        assert session_frame(values, "full").shape == (1, 17)
        assert session_frame(
            {k: v for k, v in values.items() if k != "PageValues"}, "without_PageValues"
        ).shape == (1, 16)


@pytest.mark.integration
def test_evidence_and_primary_counts_are_visible_and_localized():
    at = app("Dataset")
    assert len(at.radio(key="en_academic_page").options) == 4
    text = " ".join(x.value for x in [*at.markdown, *at.caption])
    assert "Sessions" in text
    assert "UCI" in text
    assert at.dataframe
    at.radio(key="en_academic_page").set_value("Models & Results").run()
    text = " ".join(x.value for x in [*at.markdown, *at.caption])
    assert "Random Forest" in text and "ROC-AUC" in text
    assert "True Positive" in text and "False Positive" in text


@pytest.mark.integration
def test_committed_field_edit_invalidates_saved_predictions():
    at = app("Live Demo")
    at.button(key="en_run_demo").click().run()
    assert len(at.session_state["en_demo_results"][1]) == 4
    original = at.session_state["en_ProductRelated"]
    at.number_input(key="en_ProductRelated").set_value(original + 1).run()
    assert "en_demo_results" not in at.session_state
    assert not at.exception and not at.error
    at.button(key="en_run_demo").click().run()
    assert len(at.session_state["en_demo_results"][1]) == 4


@pytest.mark.integration
def test_preprocessing_and_model_selectors_show_technical_terms_and_only_full_models():
    at = app("Preparation")
    assert [tab.label for tab in at.tabs] == [
        "Missing Values",
        "Outlier Detection",
        "Feature Scaling",
        "Categorical Encoding",
        "Class Imbalance",
    ]
    at.radio(key="en_academic_page").set_value("Models & Results").run()
    assert at.selectbox(key="en_detail_model").options == [
        live_page.MODEL_NAMES[family] for family in live_page.MAIN_MODELS
    ]
    assert at.selectbox(key="en_tuning_model").options == [
        live_page.MODEL_NAMES[family] for family in live_page.MAIN_MODELS
    ]
    at.radio(key="en_academic_page").set_value("Live Demo").run()
    assert at.selectbox(key="en_demo_profile").options == [
        live_page.PROFILE_LABELS[k] for k in live_page.PROFILES
    ]
    assert "ProductRelated" in at.number_input(key="en_ProductRelated").label
    at.button(key="en_run_demo").click().run()
    text = " ".join(item.value for item in at.markdown)
    assert "Score Type" in text
    assert "No Purchase" in text or "Purchase" in text
    assert not at.exception and not at.error


@pytest.mark.integration
def test_missing_presentation_evidence_fails_closed(monkeypatch):
    def broken(*args):
        raise DataError("Missing research output")

    monkeypatch.setattr(live_page, "load_presentation", broken)
    at = app("Models & Results", expected_error=True)
    assert len(at.error) == 1 and not at.exception
    assert "Doğrulanmış çalışma dosyaları açılamadı" in at.error[0].value


@pytest.mark.integration
def test_dataset_attribute_target_and_original_feature_dictionary():
    at = app("Dataset")
    text = " ".join(m.value for m in [*at.markdown, *at.caption, *at.subheader])
    assert "18" in text and "17 Input Features + Revenue Target" in text
    assert "10 Numerical Features + 7 Categorical Features" in text
    assert "Causation" in text and "Class Imbalance" in text
    dictionary = at.dataframe[0].value
    assert dictionary["Feature"].tolist() == [f.name for f in live_page.FIELDS]
    assert all(dictionary["Anlamı"].str.len() > 15)


@pytest.mark.integration
def test_common_roc_preserves_every_persisted_full_feature_point():
    from shopsense.dashboard_artifacts import EVAL_DIR

    store = Artifacts()
    results = store.results()
    rows = live_page.model_rows(results)
    chart = live_page.roc_chart(store, rows)
    sources = store.document(f"{EVAL_DIR}/roc_points.json")
    ids = {row["model_id"]: row["family"] for row in rows}
    expected = [p for p in sources if p["model_id"] in ids]
    assert chart.data["False positive rate"].tolist() == [p["fpr"] for p in expected]
    assert chart.data["True positive rate"].tolist() == [p["tpr"] for p in expected]
    assert set(chart.data.Model) == {live_page.MODEL_NAMES[k] for k in live_page.ALL_MODELS}


@pytest.mark.integration
def test_model_methodology_formulas_and_counts_use_frozen_results():
    store = Artifacts()
    results = store.results()
    at = app("Models & Results")
    text = " ".join(m.value for m in [*at.markdown, *at.caption, *at.subheader])
    assert "66 yapılandırma / 330 fold değerlendirmesi" in text
    assert "GridSearchCV çağrılmadı" in text
    assert all(title in text for title, _ in live_page.ALGORITHMS.values())
    assert all(live_page.count(results.primary[k]) in text for k in ("tn", "fp", "fn", "tp"))
    assert any("Metric Formulas" in e.label for e in at.expander)
    assert len(at.latex) == 4
    assert "ROC-AUC ve AP tek bir Confusion Matrix'ten çıkarılmaz" in text
    assert "16 Features · without_PageValues" in text and "17 Features · full" in text


@pytest.mark.integration
def test_inference_integrity_error_is_logged_and_explained_without_fallback(monkeypatch, caplog):
    def corrupted(*args, **kwargs):
        raise DataError("Model manifest checksum mismatch")

    monkeypatch.setattr(live_page, "predict", corrupted)
    at = app("Live Demo")
    at.button(key="en_run_demo").click().run()
    assert not at.exception and len(at.error) == 1
    assert "Model manifest checksum mismatch" in at.error[0].value
    assert "en_demo_results" not in at.session_state
    assert "Live Inference failed" in caplog.text
    assert any(record.exc_info for record in caplog.records)


@pytest.mark.integration
@pytest.mark.parametrize("metric", live_page.COMPARISON_METRICS)
def test_horizontal_comparison_preserves_all_five_frozen_metric_values(metric):
    store = Artifacts()
    results = store.results()
    rows = live_page.model_rows(results)
    spec = live_page.comparison_chart(rows, metric).to_dict()
    records = next(iter(spec["datasets"].values()))
    expected = {live_page.MODEL_NAMES[row["family"]]: row[metric] for row in rows}
    assert len(records) == 5
    assert {r["Model"]: r["Value"] for r in records} == expected
    assert [r["Value"] for r in records] == sorted(expected.values(), reverse=True)
    assert (
        next(r for r in records if r["Model"] == "Dummy Classifier")["Role"]
        == "Majority-class Baseline"
    )
    assert all(
        r["Gösterim"] == live_page.metric_text(expected[r["Model"]], metric) for r in records
    )
    assert spec["layer"][0]["mark"]["type"] == "bar"
    encoding = spec["encoding"] if "encoding" in spec else spec["layer"][0]["encoding"]
    assert encoding["y"]["field"] == "Model"


def test_algorithm_names_use_full_name_then_abbreviation_and_teach_model_behavior():
    names = {
        "tree": "Decision Tree (DT)",
        "svc": "Support Vector Machine (SVM)",
        "mlp": "Multi-Layer Perceptron (MLP)",
        "forest": "Random Forest (RF)",
    }
    for family, title in names.items():
        assert live_page.MODEL_NAMES[family] == title
        assert live_page.ALGORITHMS[family][0] == title
        assert len(live_page.ALGORITHMS[family][1].split()) >= 30
    assert "Decision Margin" in live_page.ALGORITHMS["svc"][1]
    assert "yakınsama" in live_page.ALGORITHMS["mlp"][1]
    assert "Causation" in live_page.ALGORITHMS["forest"][1]
