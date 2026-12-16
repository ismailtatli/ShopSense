# ShopSense — Online Purchase Intention Prediction

**Student:** İsmail Tatlı · **Student ID:** 220303044  
**Course:** Data Mining · **Instructor:** Assoc. Prof. Dr. Nazife ÇEVİK  
**Dataset:** UCI Online Shoppers Purchasing Intention (ID 468)

ShopSense is an offline-capable, presentation with Turkish explanations and English technical terminology of a completed Data Mining study. It compares **Decision Tree, SVM, MLP and Random Forest** for binary purchase-intention classification. A **Dummy majority-class classifier** appears only as an evaluation reference. The 17-feature models are used in the live demonstration; the original 10 saved model files and all 128 trusted scientific artifacts remain unchanged.

## Project map — files to show during the presentation

Open this single **ShopSense** folder in VS Code. Launch from this folder with
`sh run_demo.sh` after setup. All source, data, models and results are inside it.

| What the instructor asks for | File to open |
|---|---|
| Main application / entry point | [`app/streamlit_app.py`](app/streamlit_app.py) |
| Four presentation pages | [`src/shopsense/dashboard_final_en.py`](src/shopsense/dashboard_final_en.py) |
| Algorithm definitions and pipelines | [`src/shopsense/modeling.py`](src/shopsense/modeling.py) — `pipeline()` |
| Preprocessing: encoding, imputation, scaling | [`src/shopsense/preprocessing.py`](src/shopsense/preprocessing.py) — `build_preprocessor()` |
| Model fitting: the actual `.fit(...)` call | [`src/shopsense/optimization.py`](src/shopsense/optimization.py) — `checked_fit()` |
| Frozen Cross-Validation, search and final fits | [`src/shopsense/search.py`](src/shopsense/search.py) — `_run_fold_v2()`, `_run_refit_v2()`; SVC recovery uses [`src/shopsense/svc_recovery.py`](src/shopsense/svc_recovery.py) |
| Approved training-run orchestration | [`scripts/run_phase03b_r2.py`](scripts/run_phase03b_r2.py), [`src/shopsense/recovery.py`](src/shopsense/recovery.py) |
| Metrics and independent evaluation code | [`src/shopsense/scoring.py`](src/shopsense/scoring.py), [`src/shopsense/evaluation.py`](src/shopsense/evaluation.py) |
| Live prediction from the saved models | [`src/shopsense/dashboard_inference.py`](src/shopsense/dashboard_inference.py) — `predict()` |
| Original data | [`data/raw/online_shoppers_intention.csv`](data/raw/online_shoppers_intention.csv) |
| Frozen split, CV and parameter settings | `data/splits/v1/`, `configs/modeling-v2.toml`, `configs/training-v2.toml` |
| Ten saved models | `artifacts/training/v2/8c8a5865b33be1aede5b955107ba1dd5564c50fb48b1d843a1dcca98a576864d/models/` — each bundle contains `pipeline.joblib` and its integrity manifest |
| Completed scientific results | `artifacts/evaluation/v1/`, `artifacts/eda/v1/`, `artifacts/presentation/v1/` |

For a code walkthrough: **main → pipeline → preprocessing → checked_fit → CV → evaluation**.
The training and evaluation files are shown as source during the presentation;
the live application loads the existing verified models without retraining or repeating holdout evaluation.

## Setup and launch

The saved models were verified on **macOS Apple Silicon, Python 3.13.9**, with the exact pinned project dependencies. This environment matters because the trusted model loader validates Python and package versions. Other platforms have not been independently validated.

From the extracted ZIP's **ShopSense** folder:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv/bin/python -m pip check
sh run_demo.sh
```

The launcher always uses this project's `.venv/bin/python`, even when Anaconda
is active. Do not use a global `streamlit` command: the frozen model loader rejects
incompatible environments. For example, the verified scikit-learn version is
**1.9.1**, whereas the failing Anaconda environment used **1.7.2**. Install all
included pins, including the editable `shopsense` package; retain model integrity checks.
The direct equivalent is `.venv/bin/python -m streamlit run app/streamlit_app.py`.

Then open `http://127.0.0.1:8501`. Once dependencies are installed, the live presentation uses locally saved data and models. It does not download datasets, train models or retune outcomes.

## Presentation route (about 5–6 minutes)

1. **Dataset.** Introduce the purchase/no-purchase target, UCI provenance, the 12,330 historical sessions, 17 predictors and class imbalance. The expandable section contains training-only month rates, a correlation heatmap and the full data dictionary.
2. **Hazırlık.** Show the frozen train/test split and five preprocessing checks: missing values, outliers, feature scaling, one-hot encoding and class imbalance. Open the evidence tabs if asked. No SMOTE or arbitrary outlier deletion is claimed.
3. **Modeller ve Sonuçlar.** Show the four classifiers and one Dummy reference in a single performance table. Review the **common ROC plot** and selected model **Confusion Matrix**. Open hyperparameter tuning and feature-importance details for the instructor; Average Precision selected the primary Random Forest using training CV.
4. **Canlı Demo.** Choose a synthetic browsing profile, optionally edit product pages viewed and visitor type, and click **Run Prediction**. All four trained classifiers predict the **same 17-field input**; other inputs are visible in the advanced panel. SVM's margin is not labeled a probability.

### Key scientific cautions

- `Revenue` is the observed binary session outcome. Scores are not calibrated purchase probabilities or guarantees of future customer behavior.
- The data are historical; feature timing (especially `PageValues`) and external validity remain uncertain. A saved optional 16-feature sensitivity analysis is not proof of causation or leakage.
- Dummy always predicts the majority class; its high Accuracy with zero purchase Recall explains why additional metrics matter.
- Some MLP fits reached their recorded iteration budget; convergence must not be claimed.
- No holdout evaluation, refitting, retraining, model re-selection or prediction threshold optimization occurs on app launch.

## Files and submission

- `app/streamlit_app.py` — the single launch entry point for the approved four-page dashboard.
- `src/shopsense/dashboard_final_en.py` and `dashboard_final_theme_en.py` — Turkish-explained presentation layer and visual tokens.
- `src/shopsense/` — original scientific source, preprocessing, training, evaluation and validated inference.
- `data/`, `configs/`, `requirements/`, `artifacts/` — UCI source data, configuration, saved models and frozen scientific outputs.
- `docs/data-mining-template.pdf` — original instructor instructions.

**Submission:** Upload the project ZIP under the instructor's current `ID_NameSurname` filename rule. Submit the separate **one-page printed report** on the course date. No slide deck is required.

**Data attribution:** Sakar & Kastro (2018), *Online Shoppers Purchasing Intention Dataset*, UCI Machine Learning Repository, [DOI: 10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q), CC BY 4.0.

## UI verification

Run the included application tests with `.venv/bin/python -m pytest -q`.
The navigation has four pages: Dataset, Hazırlık, Modeller ve Sonuçlar and Canlı Demo.
Explanations are Turkish; technical terms, Feature identifiers and internal model IDs remain unchanged.
Before/After shows actual data transformations, not a separate model-performance experiment.

The Models & Results page includes a Horizontal Bar Chart for the six existing primary metrics.
Metric selection changes the view only; the CV-selected primary model and scientific results remain fixed.
Algorithm display names use full names followed by abbreviations; model IDs remain unchanged.
