# ShopSense — Project Blueprint v1.0

**Academic title:** Online Purchase Intention Prediction Using Comparative Data Mining Algorithms  
**Working product name:** ShopSense  
**Scope:** University Data Mining term project; binary classification, scientific model comparison, interactive local presentation  
**Planning date:** 2026-11-04  
**Deadline:** 2026-11-25 (presentation 2026-11-25 through 2026-12-02 if necessary)

## 1. Source of truth and mandatory submission rules

Teacher's PDF template is the overriding acceptance specification. Requirements:

- Introduce the topic, objective, and dataset.
- Describe the source, sample and feature counts, variable types, target, ethical/privacy issues.
- Audit and address missing values, outliers, feature scaling, categorical encoding, and class balancing / SMOTE where applicable. Explain justified non-action where a technique is inappropriate or unnecessary.
- Demonstrate at least three prescribed algorithms: Decision Tree, Naive Bayes, SVM, MLP/CNN; Random Forest and Logistic Regression are optional.
- Use train/test split or 5-fold cross-validation; explain tuning.
- Show Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix; plot ALL main models' ROC curves on ONE plot; create model comparison table.
- Identify best model, discuss why, limitations, important variables and practical implications.
- Report <= 1 page, hardcopy due 2026-11-25; student name and ID at the top. Section 4 (Modeling) and Section 5 (Evaluation) are demonstrated, not written on the 1-page report. No PowerPoint required.
- Upload code to UZEM; ZIP filename format: `Name Surname_StudentID_Project.zip`.

The teacher weights: dataset relevance 10%; preprocessing 15%; analysis/visualization 15%; modeling/metrics 25%; interpretation 20%; report 15%.

## 2. Dataset contract

**Canonical source:** https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset  
**UCI identifier:** 468  
**DOI:** https://doi.org/10.24432/C5F88Q  
**Citation:** Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository.  
**License:** CC BY 4.0, source acknowledgement required.

Expected raw dataset:

- 12,330 session rows, 17 predictor features and 1 binary target = 18 columns.
- `Revenue=False` 10,422 (84.5%); `Revenue=True` 1,908 (15.5%).
- 10 numerical predictor attributes and 7 categorical predictor attributes. The UCI description counts 10 numeric + 8 categorical *including the target*.
- Metadata reports no missing values; do not assume this without auditing actual bytes.
- Each session represents a distinct user within the covered one-year period according to UCI; no participant ID or timestamp suitable for a faithful time split is provided.

Numerical predictors:
`Administrative`, `Administrative_Duration`, `Informational`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration`, `BounceRates`, `ExitRates`, `PageValues`, `SpecialDay`.

Categorical predictors:
`Month`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`, `Weekend`.

**Important:** Some categorical codes are integers but represent categories, not continuous numeric distances. Preserve valid zeros, which can mean no activity (not missing by default). Validate nominal categories, boolean target, dtypes, numeric bounds, duplicates, possible near-duplicates, and schema consistency. Never invent successful audit results.

**Feature availability caveat:** Session-level features summarize actions occurring through the visit; this dataset cannot alone validate how early before purchase a prediction could be made. `PageValues` is linked to page-level conversion value; verify it could exist at intended prediction time, and report a mandatory full-feature versus without-`PageValues` sensitivity study. Do not assert established target leakage without evidence.

**Ethics:** No direct personal identifiers are supplied in the known schema. Discuss indirect behavioral profiling, proxy variables, performance differences across groups, limited representativeness (data from 2018), and the danger of treating prediction as causal explanation.

## 3. Scientific aims and research questions

**Primary goal:** Predict whether an e-commerce session ends in a purchase, with defensible evaluation under strong class imbalance.

- RQ1. Which of Decision Tree, SVM, MLP, and Random Forest achieves the best generalization on this dataset?
- RQ2. How do class-balancing strategies alter minority-class recall, precision and overall discrimination?
- RQ3. Which behavioral features are most associated with predicted conversion?
- RQ4. How much do classification results depend on reasonable preprocessing choices?
- RQ5. What happens when `PageValues` is excluded?

These are questions, not known experimental findings. Hypotheses (optional) may include that class imbalance makes accuracy misleading and that preprocessing affects SVM/MLP more than tree methods; test rather than assume.

## 4. Experimental design: no data leakage

1. Freeze raw source with download method, retrieval date, SHA-256 checksum and file schema. Keep an immutable raw snapshot; a cached local CSV enables offline demonstration.
2. Perform a raw integrity audit. **Approved Phase 2 amendment:** derive canonical groups from the 17 predictors only and use `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, with fold 0 predetermined as the approximately 20% holdout. Retain all observations; freeze source-bound row IDs, source positions, group IDs, assignments and hashes. Record actual sizes and class counts. Require holdout fraction 19–21%, positive prevalence within one percentage point of the raw dataset, both classes, and zero row/group overlap. Stop for review if these checks fail; never search seeds/folds. The verified snapshot yields training 9,864 and holdout 2,466 rows. Exact predictor grouping does not establish user independence.
3. Do all target-informed EDA, feature selection, threshold selection and hyperparameter tuning on the training partition only. Pure data integrity statistics may be computed for the raw file.
4. Build `sklearn` `ColumnTransformer` and `Pipeline` steps. Foldwise imputation, scaling, outlier transforms and encoding must be fitted inside each training fold only. Use `handle_unknown='ignore'` for one-hot encoders (or equivalent schema-safe handling).
5. Compare at least **four** main classifiers: `DecisionTreeClassifier`, `SVC`, `MLPClassifier`, and `RandomForestClassifier`. Add `DummyClassifier(strategy='most_frequent')` as a diagnostic baseline; optionally Logistic Regression as a simple reference.
6. Use a second `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` **only within training**, with the same predictor-only groups. Freeze these validation assignments for later model development. Require validation fractions 18–22% of training, positive prevalence within one percentage point of training, both classes, complete coverage, and zero row/group overlap. The approved Phase 3 runner evaluates a frozen sampled finite grid and must consume the saved folds, optimizing **Average Precision (AP)** or a prespecified minority-class metric. Document candidate ranges and search budget. Make all scores reproducible.
7. Determine one selection policy *before evaluating the final test*: primary = mean training-CV Average Precision; secondary = F1 and Recall at prespecified / training-derived threshold; apply a transparent tie-break rule. Report ROC-AUC and all instructor-required metrics regardless of primary score.
8. For any tuned classification threshold, use training-only out-of-fold predictions or a training-only validation subset. Never pick thresholds on final test observations.
9. Fit each model's selected pipeline on the complete training split. Produce one final held-out test prediction set and a fixed evaluation table for all four models. Report 0.5-threshold metrics or a justified training-selected threshold with the chosen policy clearly labeled. Compare models using identical test rows.
10. Plot all model ROC curves on a single graph, plus precision–recall curves; generate individual confusion matrices, a ranked comparison table, classification report and feature importance. Persist the results as CSV/JSON and images.
11. Explain known limits: session-level prediction rather than proven early real-time prediction; no external dataset; time drift and fairness cannot be fully tested; `PageValues` timing; no inference of causality.

**Metric handling:** Explicitly set `pos_label=1`, report positive-class precision/recall/F1, macro/weighted summaries optionally, use model scores for ROC-AUC, and check zero-division handling. `Average Precision` (AP, sklearn's `average_precision_score`) is a threshold-independent PR summary; it is not identical to trapezoidal PR-AUC. Do not interchange their labels.

## 5. Preprocessing and imbalance experiments

- Missing audit: nulls, whitespace strings, malformed numeric values, unexpected categories; report exact counts. UCI reports none, so no invented filling. Include a train-fitted imputer in the pipeline only where justified (may be retained as defensive component).
- Outliers: inspect per-feature distributions (zero inflation, long-tailed durations, rare category counts, IQR/percentiles), document count and rationale. Compare no treatment to train-fold-only transformations such as `log1p` for nonnegative durations or winsorization when valid. Never delete genuine purchase sessions merely for extreme but plausible behavior.
- Numerical normalization: `StandardScaler` for SVM and MLP where appropriate; scaling optional/unnecessary for tree methods. Every transform fitted solely on training folds.
- Categorical encoding: one-hot categorical codes including `OperatingSystems`, `Browser`, `Region`, `TrafficType`; do not use raw integer codes as meaningful distances in SVM/MLP. Unseen categories must not crash inference.
- Imbalance baseline: no resampling, class weighting for estimators that support it (e.g. Decision Tree, SVM, Random Forest); compare minority metrics.
- Optional stronger oversampling study: use `SMOTENC` for mixed categorical+numeric features via an `imblearn.pipeline.Pipeline`; resample **only each training fold**, handle categorical columns explicitly. Do not naively apply ordinary SMOTE to one-hot encodings in a way that synthesizes nonsensical fractional categories. Sampling does not alter validation or test class distributions.
- Main feature sensitivity: identical models/protocol with all 17 predictors and with `PageValues` excluded. Treat this as a *planned ablation*, not a post-hoc result hunt.

## 6. Models, search spaces, and runtime constraints

Primary 4:

| Model | Sample hyperparameters | Note |
| --- | --- | --- |
| Decision Tree | `max_depth`, `min_samples_leaf`, `class_weight` | interpretable structural baseline |
| SVM | `kernel='rbf'`, `C`, `gamma`, `class_weight` | scale numeric features; handle decision scores / probabilities |
| MLP | `hidden_layer_sizes`, `alpha`, `learning_rate_init`, `early_stopping=False` (approved Phase 3A safeguard) | scaling important; document convergence |
| Random Forest | `n_estimators`, `max_depth`, `min_samples_leaf`, `class_weight` | ensemble baseline |

Start modest (e.g. 10-20 random configurations per model, 5 folds), adjust based on available hardware and runs, and cap runtime. No unexplained hyperparameter fishing after test evaluation. Use probability calibration only if essential for probability interpretation and fitted within training, never on test.

## 7. Artifacts required for analysis and presentation

**EDA**: dataset overview; null/dtype/outlier report; target balance chart; page activity and duration distributions; numeric correlation heatmap; purchase rate by Month, VisitorType and selected traffic groups; meaningful cross-feature plots. Respect the training/test boundary for target-directed EDA.

**Evaluation**: comparison table with Accuracy, Precision, Recall, F1, ROC-AUC, AP, confusion matrix values; same-axis ROC curves for every model; PR curves; confusion matrices per model; top feature contributions; error breakdown (FP/FN) and feature ablation.

**Demo**: Streamlit local app with navigation for Overview, Dataset & EDA, Model Comparison, Error & Feature Analysis, and Prediction Lab. Display precomputed results, load a versioned trained pipeline, validate manual feature inputs, and optionally upload CSV for batch predictions. Model training must be a separate offline command; dashboard must not silently retrain or download data. Label output as estimated model probability, not factual purchase propensity or guaranteed real-time future conversion.

**Final report**: English, <=1 A4 page, teacher headings Introduction, Dataset Description, Data Preprocessing, Results and Discussion, student name/ID top. No standalone Modeling/Evaluation written sections as instructed. Hardcopy + electronic PDF/DOCX as requested, code ZIP naming per template.

## 8. Proposed repository structure

```text
ShopSense/
├── AGENTS.md
├── README.md
├── pyproject.toml
├── .gitignore
├── .python-version                 # optional, verified interpreter
├── configs/
│   └── experiment.yaml
├── data/
│   ├── raw/                       # immutable downloaded CSV (license permitting)
│   └── processed/                 # generated; no target leak
├── docs/
│   ├── PROJECT_BLUEPRINT.md
│   ├── DATA_DICTIONARY.md
│   ├── EXPERIMENT_PROTOCOL.md
│   ├── MODEL_CARD.md
│   └── report/                    # teacher's 1-page final report
├── src/shopsense/
│   ├── __init__.py
│   ├── data.py                     # acquisition, checksum, schema
│   ├── audit.py                    # profiling, missing/outlier audit
│   ├── split.py                    # immutable stratified indices
│   ├── preprocessing.py           # ColumnTransformer pipelines
│   ├── modeling.py                # classifiers, search spaces
│   ├── evaluate.py                # metrics, curves, comparison table
│   ├── explain.py                 # feature/ablation analysis
│   ├── artifacts.py               # stable JSON/CSV contracts
│   └── cli.py                     # reproducible commands
├── app/
│   └── streamlit_app.py
├── notebooks/
│   └── 01_exploration.ipynb        # optional, not source of truth
├── tests/
│   ├── test_data_contract.py
│   ├── test_split_leakage.py
│   ├── test_preprocessing.py
│   ├── test_model_metrics.py
│   ├── test_artifacts.py
│   └── test_smoke_app.py
├── artifacts/                     # reproducible outputs, version controlled selectively
└── scripts/
    └── make_submission.py
```

Keep implementation compact enough to finish by the deadline; a smaller tested module set is better than an oversized incomplete structure.

## 9. Phases and acceptance gates

### Phase 0 — Foundation (Nov 4–5)
Create repository, Python environment, lock/dependency strategy, README, license attribution, config, QA tools; verify empty test suite and installation. **Gate:** clean install, package import, lint and smoke tests pass.

### Phase 1 — Data provenance + audit (Nov 5–7)
Fetch UCI id 468; save source info/checksum; validate 12,330 rows, 17 predictors, `Revenue`; compile typed data dictionary and missing/duplicate/outlier audit. **Gate:** deterministic dataset checks, all audit figures generated, no silent row deletion.

### Phase 2 — EDA + split + preprocessing (Nov 7–10)
Freeze group-aware stratified holdout and training CV assignments before target-led EDA and learned transforms. Produce training-only graphics and estimator-free preprocessing pipelines. Verify preprocessing with training folds and synthetic inputs; do not fit or transform the real holdout. **Gate:** reproducibility, group separation, and explicit no-leakage tests pass. See `docs/EXPERIMENT_PROTOCOL.md` for the approved amendment.

### Phase 3 — Baseline + four models (Nov 10–14)
Implement Dummy, Decision Tree, SVM, MLP, Random Forest; 5-fold training CV and bounded parameter searches. **Gate:** all main models produce positive-class scores; runs restart and reproduce from config.

### Phase 4 — Evaluation + robustness (Nov 14–18)
Compute required test metrics and single-plot ROC; PR/AP; errors; imbalance strategies and preplanned `PageValues` ablation. **Gate:** accurate confusion-matrix arithmetic, metrics tested on synthetic cases, no test-driven retuning.

### Phase 5 — App + explainability (Nov 18–21)
Create local Streamlit dashboard; version model and artifacts; prediction inputs validation; interpret top features. **Gate:** no hidden training, demo works without network, outputs linked to correct model metadata.

### Phase 6 — Final acceptance + submission (Nov 21–24)
Run full tests and clean-environment installation; rehearse 5–7 minute demo; produce <=1-page English hardcopy report; zip final code in required name, inspect archive. **Gate:** instructor checklist 100%, reproducible run, offline presentation path, report date/format confirmed.

### Submission (Nov 25)
Submit signed/identified hardcopy report, present on own computer, upload code ZIP to UZEM according to actual opening/instructions. Reserve buffer against installation, data and app issues.

## 10. Suggested test suite / acceptance criteria

- Dataset shape and categorical feature/schema checks; target values only 0/1; count reconciliation.
- No learned transform or oversampler fitted on full dataset before split; class counts preserved for untouched test rows.
- Train and test index sets disjoint; seed and hashes deterministic; target proportions verified.
- Pipeline handles unknown visitor category/browser/traffic type safely (if allowed by schema); no silent predictor order mismatch.
- Every estimator returns one score per test sample; scores finite; probability-based app outputs in [0, 1].
- Metrics against known toy confusion matrix to verify Precision/Recall/F1, and missing-positive edge cases.
- Combined ROC plot has one curve for each of four main models; comparison CSV rows match model registry.
- Ablations use same saved split and evaluation methodology.
- Dashboard loads correct saved model and cannot call network or retrain during demo.
- CLI command failures raise useful errors; dependency versions and seeds recorded.
- Final ZIP inspected for required contents, no local credentials, no `.venv`, no huge intermediate caches.

## 11. Codex operating contract

- Work only on current approved phase; report files modified, commands executed, tests passed/failed and any remaining risks.
- Never claim PASS without running actual checks. Never invent evaluation scores.
- Do not modify the dataset in-place. Do not leak target or final test split into data processing or tuning.
- Avoid unrequested libraries, web services, cloud account integration or large deep-learning infrastructure.
- Make minimal, verifiable changes; if a dependency/API is incompatible, diagnose and document rather than silently downgrade other packages.
- Use `src/` package as sole training/evaluation source; notebooks are explanatory only.
- Stop before changing previously accepted scientific protocol and request explicit change approval in the coding workflow.
- Never upload code, create remote repo or push without the user's instruction.

## 12. References

1. UCI ML Repository. Online Shoppers Purchasing Intention Dataset (2018). https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
2. scikit-learn. Common pitfalls: data leakage and pipelines. https://scikit-learn.org/stable/common_pitfalls
3. scikit-learn. Precision–Recall example and Average Precision. https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html
4. imbalanced-learn. SMOTENC, mixed categorical/numerical resampling. https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html
5. scikit-learn. Permutation feature importance. https://scikit-learn.org/stable/modules/permutation_importance.html

**No experiment has been run at the planning stage. All empirical results and acceptance statuses must be established by code and tests.**

## Approved Phase 3A-R2 amendment

MLP uses a predeclared maximum of 1000 epochs with unchanged fitting-loss
stopping parameters and no internal validation split. Numerically valid, fully
scored budget-capped outcomes are eligible and reported as nonconverged. Failed
fits remain ineligible. See EXPERIMENT_PROTOCOL.md for the exact versioned policy.
The 66 candidate specifications, saved group-aware folds, AP selection and
340-fit principal budget remain unchanged. Phase 3B still requires authorization.
