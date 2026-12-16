# ShopSense

**Online Purchase Intention Prediction Using Comparative Data Mining Algorithms**

ShopSense is a reproducible Data Mining project that compares four classification algorithms on the UCI Online Shoppers Purchasing Intention dataset. It includes the original data, preprocessing and training code, frozen experiment outputs, saved models, and a four-page Streamlit application for exploring results and running predictions.

## Dataset

| Attribute | Description |
| --- | --- |
| Source | [UCI Online Shoppers Purchasing Intention, ID 468](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) |
| Observations | 12,330 online shopping sessions |
| Predictors | 17 numerical and categorical attributes |
| Target | `Revenue`: whether the session resulted in a purchase |
| Class distribution | 10,422 non-purchase sessions; 1,908 purchase sessions |
| License | [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) |

The original CSV is included in [`data/raw/`](data/raw/). Source attribution, acquisition metadata, and the dataset checksum are documented in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).

## Methodology

The study compares **Decision Tree (DT)**, **Support Vector Machine (SVM)**, **Multilayer Perceptron (MLP)**, and **Random Forest (RF)**. A majority-class **Dummy Classifier** provides a baseline.

- **Data partitioning:** a frozen Training Set of 9,864 sessions and an independent Test Set of 2,466 sessions. Identical predictor vectors are grouped to prevent overlap between partitions and Cross-Validation folds.
- **Model selection:** five-fold stratified group-aware Cross-Validation on the Training Set. Average Precision is the primary selection metric; Random Forest was selected before independent Test Set evaluation.
- **Preprocessing:** model-specific pipelines handle numerical transformations and One-Hot Encoding. Coded identifiers such as `Browser` and `Region` are treated as categorical variables. Learned preprocessing is fitted within each training fold.
- **Class Imbalance:** unweighted and balanced-weight configurations are compared. SMOTE is not applied, and observed Outliers are retained.
- **Feature sensitivity:** separate experiments use all 17 predictors and 16 predictors excluding `PageValues`. Their results remain distinct.

The repository preserves 10 model bundles: five model families across the two feature sets. Configuration files and experiment artifacts record the bounded parameter search, optimization diagnostics, selected parameters, and evaluation results.

## Results

The following results are read from the saved independent Test Set evaluation for the **17-feature** models. The positive class is `Revenue = 1`; all metrics below are expressed on a 0–1 scale.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | Average Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 0.8475 | 0.5047 | 0.8482 | 0.6328 | 0.9204 | 0.6855 |
| Support Vector Machine | 0.8938 | 0.7308 | 0.4974 | 0.5919 | 0.8907 | 0.7022 |
| Multilayer Perceptron | 0.8921 | 0.6726 | 0.5916 | 0.6295 | 0.9121 | 0.6932 |
| Random Forest | 0.9124 | 0.7627 | 0.6309 | 0.6905 | 0.9372 | 0.7680 |
| Dummy Classifier | 0.8451 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1549 |

Random Forest was selected using Training Set Cross-Validation, rather than these Test Set results. The Dummy Classifier's Accuracy illustrates why Accuracy alone is insufficient for this imbalanced dataset.

Saved evaluation tables, Confusion Matrices, and ROC and Precision–Recall curves are available under [`artifacts/evaluation/v1/`](artifacts/evaluation/v1/).

## Application

| Page | Content |
| --- | --- |
| Dataset | Dataset provenance, class distribution, feature definitions, and training-only exploratory analysis |
| Preparation | Missing Values, Outliers, Feature Scaling, One-Hot Encoding, and Class Weighting evidence |
| Models & Results | Algorithm descriptions, Hyperparameter Tuning, metric comparisons, horizontal charts, common ROC curves, Confusion Matrices, and Feature Importance |
| Live Demo | Three synthetic profiles, editable inputs, and predictions from all four classifiers using the same 17-feature session |

The interface uses Turkish explanations with English technical terminology. It loads saved models and verified local artifacts; application startup and prediction do not retrain models or repeat Test Set evaluation. After dependency installation, the demo operates offline.

## Installation

The saved models were verified on **macOS Apple Silicon with Python 3.13.9**. The model loader checks environment compatibility and artifact integrity. Use the pinned dependencies; other platforms and Python versions have not been independently validated.

```bash
git clone https://github.com/ismailtatli/ShopSense.git
cd ShopSense
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv/bin/python -m pip check
```

Ensure that `python3.13` resolves to **Python 3.13.9** before creating the environment. The dependency entry point is [`requirements.txt`](requirements.txt), which includes the pinned lock files under [`requirements/`](requirements/).

## Run

From the repository root:

```bash
sh run_demo.sh
```

Open [http://localhost:8501](http://localhost:8501). The launcher uses the repository's `.venv` environment. The equivalent direct command is:

```bash
.venv/bin/python -m streamlit run app/streamlit_app.py
```

## Repository Structure

| Path | Purpose |
| --- | --- |
| [`app/streamlit_app.py`](app/streamlit_app.py) | Application entry point |
| [`src/shopsense/`](src/shopsense/) | Data validation, analysis, preprocessing, modeling, evaluation, and dashboard modules |
| [`src/shopsense/preprocessing.py`](src/shopsense/preprocessing.py) | Preprocessing pipeline construction |
| [`src/shopsense/modeling.py`](src/shopsense/modeling.py) | Estimator definitions and model-specific pipelines |
| [`src/shopsense/search.py`](src/shopsense/search.py) | Cross-Validation, candidate evaluation, and final fitting implementation |
| [`src/shopsense/evaluation.py`](src/shopsense/evaluation.py) | Independent evaluation implementation |
| [`src/shopsense/dashboard_inference.py`](src/shopsense/dashboard_inference.py) | Validated inference from saved models |
| [`configs/`](configs/) | Frozen experiment configuration and artifact catalog |
| [`data/`](data/) | Original dataset and frozen partition assignments |
| [`artifacts/`](artifacts/) | Scientific outputs, optimization diagnostics, model bundles, and dashboard analysis |
| [`tests/`](tests/) | Application and inference tests |
| [`report.pdf`](report.pdf) | Academic report |

## Verification and Reproducibility

```bash
.venv/bin/python -m pytest -q
```

The application verifies the hashes of 128 trusted scientific files and validates saved model bundles before inference. Dataset provenance and experiment records retain checksums, random seeds, configuration, and environment information. The source code for training and evaluation is included for inspection; neither process is required to run the dashboard.

## Interpretation and Limitations

- Predictions describe the historical session outcome represented by `Revenue`; they are not guarantees of future customer behavior.
- SVM outputs are decision scores, not probabilities. Scores from the other classifiers are not calibrated purchase probabilities.
- `PageValues` availability at prediction time requires care. The separate 16-feature experiment is a sensitivity analysis, not proof of causality or leakage.
- Some MLP fits reached their fixed iteration budget. Finite, budget-capped results are recorded without claiming convergence.
- Feature Importance describes model behavior and does not establish causal relationships.
- Performance on this historical dataset does not establish generalization to another retailer or a current production environment.

## Attribution

**Author:** İsmail Tatlı · **Student ID:** 220303044
**Course:** Data Mining · **Instructor:** Assoc. Prof. Dr. Nazife ÇEVİK

**Dataset citation:** Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. [https://doi.org/10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q). Dataset licensed under CC BY 4.0.
