# ShopSense — frozen experiment protocol, Phase 2 amendment

The instructor PDF remains authoritative. The approved amendment replaces row-wise
splitting/CV with group-aware stratification after the raw audit identified exact
duplicates. Dataset, observations, target, seed, approximate ratio and later AP
model-selection policy are unchanged. No model experiments occur in Phase 2.

## Source and identity

UCI 468, Sakar & Kastro (2018), CC BY 4.0, DOI 10.24432/C5F88Q.
Original CSV SHA-256:
`b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`.
Retain all 12,330 observations. No imputation, deduplication or treatment changes
source bytes. There are 12,205 predictor groups; 76 repeated groups include 201
negative-class rows, with 125 excess duplicates. The largest group has 14 members.

Canonicalization `typed-predictors-v1` uses the 17 ordered predictors, explicit
integer/text/float64 tags, exact float hexadecimal representation, and normalized
signed zero. Revenue, row position and source hash are excluded from group keys.
SHA-256 collisions are checked against canonical payloads. Each source row retains
a unique source-SHA-plus-position row ID. Numeric canonicalization is semantic
typing, not rounding or learned preprocessing.

## Holdout assignment

Use `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`. Fold **0** is
predetermined as holdout; all remaining rows form training. Do not search seeds,
choose a different fold, or inspect holdout performance. Group constraints are
hard; class stratification is approximate. Require holdout size fraction 19–21%,
prevalence within 0.01 absolute of the raw dataset, and both classes. Stop for
review if these fail, without publishing an accepted split or retrying alternatives.

Actual assignment:

| Partition | Rows | Negative | Positive | Positive fraction | Groups |
|---|---:|---:|---:|---:|---:|
| Training | 9,864 | 8,338 | 1,526 | 15.4704% | 9,766 |
| Holdout | 2,466 | 2,084 | 382 | 15.4907% | 2,439 |

Holdout row/group overlap: **0**. Training plus holdout covers all source positions
exactly once. Duplicate-group separation does not establish user independence.
Dropping PageValues introduces no new exact groups in this snapshot; boundary
checks explicitly verify the ablated feature set too.

Frozen files: `data/splits/v1/row_assignments.csv` and `manifest.json`.
Assignment SHA-256:
`d98929746dafd7de10f6a536f39cbf61dce23962c7d85638181ce23eac4c7568`.
Split ID:
`bb7f93e20224c704e5b7a2eaed0bf8b01803f0d95f29ca0b6439413318e6b82a`.
The manifest includes source identity, policy, canonicalization, environment,
creation UTC, diagnostics and generator-code hash. Its creation timestamp is
historical metadata; split identity derives from content, source and policy.
Configuration independently pins the assignment digest. Every load verifies
source bytes and source order before verifying assignments and diagnostics.
Existing or incomplete splits are never silently replaced. This is integrity
protection, not an independently signed authenticity or filesystem access system.

## Training cross-validation

Apply another five-fold StratifiedGroupKFold with shuffle=True and seed 42 only
inside training. Freeze its labels in the assignment CSV. Each training row occurs
in validation exactly once. Require validation size 18–22% of training, prevalence
within 0.01 absolute of training, both classes in fitting/validation, no group/row
overlap and no holdout members.

| Validation fold | Fitting rows | Validation rows | Negative | Positive |
|---|---:|---:|---:|---:|
| 0 | 7,891 | 1,973 | 1,667 | 306 |
| 1 | 7,891 | 1,973 | 1,668 | 305 |
| 2 | 7,891 | 1,973 | 1,668 | 305 |
| 3 | 7,891 | 1,973 | 1,668 | 305 |
| 4 | 7,892 | 1,972 | 1,667 | 305 |

Later model search must consume `TrainingData.folds()` in the verified training
row order. These indices are local to the training matrix, not full-source indices.
Do not replace this with an integer `cv=5`, ordinary StratifiedKFold or regenerated
random folds. Threshold OOF, calibration and internal early-stopping protocols
must be reviewed for group consistency in their later approved phases.

## Development boundary and preprocessing

After assignment, holdout access is limited to integrity and class-count accounting
until final evaluation. It is not plotted, fitted, transformed or scored in Phase 2.
TrainingData binds predictors, targets and assignments with a verified fingerprint.
Development functions reject holdout roles, changed values and misaligned rows.

Two factories return unfitted estimator-free pipelines. The stateless feature
adapter rejects targets and metadata, normalizes known representations in a copy,
and orders predictors. Numeric branches use fitting-row median imputation; scaled
branches additionally use StandardScaler. Tree branches omit scaling. Categorical
branches use a constant missing sentinel and OneHotEncoder(handle_unknown='ignore',
drop=None, sparse_output=False). Identifiers are categories, never numeric distances.
Vocabularies and numeric statistics are fitted only on the fitting fold. Output
order is stable for a fitted transformer; vocabularies may differ between folds.

Defensive imputation does not imply the dataset actually has missing values. The
source currently has none. Entirely missing numeric fitting features fail rather
than assume a meaningful zero. Missing/unseen cells are diagnosed. Baseline numeric
treatment is identity; no row deletion, capping, winsorization, feature selection,
scaling of nominal codes, SMOTE or SMOTENC occurs. Zero IQR does not justify deletion.

Phase 2 verifies 20 combinations: five folds × scaled/tree × full/without-PageValues.
Only temporary fitting-fold/validation-fold matrices exist; no global transformed
dataset or fitted classifier is saved. Phase 3 must place fresh clones inside each
model pipeline. No treatment is chosen by inspecting the final holdout.

## Training-only EDA and display

Ten figures use only verified training rows and export 300-DPI PNG plus vector PDF.
Colors are blue/orange for classes and gray for low support; typography is DejaVu
Sans. Tables retain exact support, positive counts, observed rates, distribution
summaries, histogram bins, ECDF points, numerical Spearman correlations and hexagon
counts. Month ordering is chronological and absent months are not fabricated.
Nominal IDs remain nominal. Log1p and positive-value views are explicitly labeled
display transformations; source observations are never changed. Groups below 30
sessions are flagged, and no row-independent confidence intervals are asserted.

PageValues timing remains unresolved. Associations establish neither early
prediction nor causality. Historical drift, behavioral profiling, proxies and
unverified user/group independence remain limitations. The prespecified PageValues
ablation uses the same saved assignment and CV folds.

## Later phases and verification

Later classification uses Dummy plus Decision Tree, SVM, MLP and Random Forest,
bounded tuning, AP selection, positive class Revenue=1, and all instructor metrics.
ROC/PR evaluation, threshold tuning, imbalance experiments and the dashboard are
outside Phase 2. The final holdout is evaluated only in the approved final protocol.

Run `shopsense verify-split`, `shopsense check-preprocessing`, the full tests,
lint/format checks, builds and `python scripts/verify_phase02.py`. The latter blocks
networking, reproduces EDA and preprocessing twice, and checks that raw/provenance,
frozen split and Phase 1 audit bytes remain unchanged. Exact executed results are
recorded in the Phase 2 completion report rather than inferred from this protocol.

## Approved Phase 3A implementation, 6 November 2026

Phase 3A implements infrastructure, automated tests and bounded preflight only.
Phase 3B authorization is required before the principal search or final training
refits. The CLI rejects `search-models` and `refit-models` during Phase 3A.
No holdout evaluation, threshold tuning, calibration, oversampling or app work is
permitted. Full-source parsing remains restricted to established integrity checks.

`configs/modeling-v1.toml` freezes seed 42, four base configurations per family,
paired unweighted/balanced training, both feature sets and the five saved folds.
One fixed anchor plus three finite-grid configurations sampled without replacement
with NumPy RandomState(42) are generated before any fitting. Candidate identities
bind parameters, weighting and feature set; experiment identities additionally
bind source/split, training fingerprint, fold row hashes, configuration, code and
environment. No preflight score changes candidates or budgets.

There are 64 principal candidates and two Dummy candidates: 320 principal CV fits,
10 Dummy CV fits and 10 eventual final training refits = **340 fits**. The separate
preflight is **18 fits**, comprising fold 0 anchors across four families, both
weighting variants and both feature sets (16), plus two Dummy feature sets.
Preflight does not estimate final model performance or permit model selection.

Decision Tree and Random Forest use the existing tree preprocessing; SVC and MLP
use the existing scaled preprocessing. Every fit constructs a fresh complete
pipeline. No full-training transformed matrix or fitted transformer is cached.
Weights are derived only from fitting-fold targets: class_weight='balanced' for
tree/SVC/forest; compute_sample_weight('balanced', yfit) passed as
model__sample_weight for MLP. Validation observations remain unweighted and intact.

MLP uses Adam/ReLU, max_iter=500, tol=1e-4, n_iter_no_change=20,
early_stopping=False, warm_start=False. Training-loss stopping is allowed; hidden
random validation is not. SVC uses RBF, max_iter=100000, tol=0.001 and cache_size=256.
In pinned sklearn 1.9.1 the unset probability='deprecated' default disables internal
probability fitting; this API is checked explicitly. AP/ROC-AUC use positive-class
SVC decision margins, never described as probabilities. Other models return native
uncalibrated positive-class probabilities. Native predict decisions are used;
there is no threshold optimization. Dummy uses most_frequent, without tuning.

Every fold records Accuracy, positive-class Precision/Recall/F1, ROC-AUC, AP,
confusion counts, zero-positive-prediction flags, fit/score times, row/state/output
hashes, warnings, convergence and resource indicators. Selection requires all five
folds and successful convergence. It orders mean AP, then F1, then Recall using
1e-12 tolerance, then stable candidate ID. Report sample fold SD (ddof=1), not a
confidence interval. Selected CV scores are optimistically selected development
estimates. Final generalization assessment remains Phase 4.

PageValues ablation reuses the same candidates/folds/seeds, with fixed-parameter
and independently retuned equal-budget comparisons reported separately. It cannot
prove causation, leakage or early prediction availability. Weighting comparisons
pair identical base parameters/folds. SMOTENC is deferred: weighting is the first
bounded imbalance experiment and synthetic sampling is not assumed necessary.

Workers run sequentially, use one numerical thread, block network/DNS, and have
per-fit limits: tree/Dummy 120 s, forest 180 s, SVC/MLP 300 s. The principal global
budget is 10,800 s. Recorded prior worker wall time counts on resume. Timeout,
exception, partial or corrupt checkpoints cannot silently become successful.
Unresolved convergence prevents candidate selection; any budget/convergence
amendment requires reporting and approval, not score-driven adaptive changes.

Artifacts are published atomically without overwriting different existing bytes.
Checksummed envelopes bind checkpoints to experiment, candidate and fold. Selected
models are not persisted from preflight. Phase 3A serialization tests publish only
explicit synthetic-fixture bundles; real selected-model publication remains gated
until Phase 3B. Joblib loading requires explicit local trust and an independently
trusted expected manifest hash, matching metadata/environment, safe paths and
payload checksum before deserialization. Checksums provide integrity, not trust in
arbitrary pickles. User uploads and external models are never deserialized.

Phase 4 will freeze selected pipelines, decision policies and artifact identities
before generating one protected prediction set per approved pipeline. Metrics,
combined ROC/PR figures and confusion matrices will reuse those predictions.
Holdout results cannot trigger tuning or switching the selected model.

## Approved Phase 3A-R2 bounded MLP policy

`configs/modeling-v2.toml` declares schema 2 and policy
`mlp_bounded_finite` version 1. Every MLP candidate has a maximum budget of
1000 epochs; the unchanged training-loss criterion may stop earlier. Adam, ReLU,
seed 42, tol=1e-4, n_iter_no_change=20, early_stopping=False, warm_start=False,
architectures, learning rates and class weights are unchanged. Candidate inventory
is byte-equivalent to the 66 approved specifications. Principal budget remains
330 CV fits plus ten eventual final training refits. New code/config/environment
produces a new experiment identity under artifacts/modeling/v2; no old result is
reinterpreted or reused as a 1000-epoch fit.

MLP statuses:

- CONVERGED: the configured training-loss criterion was met, with valid numerical
  evidence, predictions and scoring. This means criterion convergence only.
- BUDGET_CAPPED: max_iter reached, criterion unmet, exactly the expected iteration
  cap warning retained, and all numerical/output/scoring checks passed. Eligible
  but explicitly nonconverged; mathematical/global convergence is not claimed.
- FAILED: execution/timeout, unexpected warning, non-finite state/loss, invalid
  output or incomplete/inconsistent diagnostics. Ineligible; no partial averaging.

Numerical observations cover each **epoch end** and final parameter/optimizer
state, plus complete loss history and output checks. They do not observe every
mini-batch intermediate or prove absence of all possible numerical pathology.
Probability outputs must have finite values in [0,1] and normalized rows.
Loss histories, counters, warning text, stopping reasons and actual iterations are
retained in checkpoints, JSON, CSV summaries and eventual model metadata.

The exception is MLP-specific: SVC convergence warnings/fit_status failures remain
ineligible. Non-MLP successful fits retain SUCCESS with estimator-fit-completed
stopping reason, without making an MLP training-loss-convergence claim.

All five folds must be complete and valid. Mixed CONVERGED/BUDGET_CAPPED MLP folds
contribute equally to the same mean-AP selection and F1/Recall/ID tie-break. No
convergence-status preference or score penalty is introduced. Any required failed,
missing, duplicate or corrupt result blocks an accepted complete experiment.
The same checked fitting/classification path is implemented for future final
refits; no real final refits are authorized in Phase 3A-R2.

The only authorized real preflight in R2 is four fresh MLP anchors on saved
training fold 0: full/without-PageValues × unweighted/balanced. Preflight is for
correctness and resource checks; it cannot select a winner. Phase 3B search and
real final refits remain blocked in the CLI until separate authorization.

Historical v1 configurations, checkpoints, diagnostic results, reports and builds
remain unchanged. Their original code is retained in the verified safety archive.
The R2 offline verifier checks historical byte preservation independently of the
new code-bound identity, rather than forcing old experiments through new rules.

## Authorized Phase 3B execution, 7 November 2026

The user explicitly authorized the full comparison and training-only final refits.
`configs/training-v1.toml` references the unchanged approved modeling-v2 settings.
`scripts/run_phase03b.py` is the explicit phase-specific entry point. Earlier
preflight-only configs and their CLI restrictions remain intact. No historical
checkpoint is imported into this principal run. No scientific candidate, fold,
preprocessor, metric, threshold or optimization setting changes.

The principal execution freezes all 66 specifications, runs all five saved folds
(330 fits), validates every result, freezes the AP/F1/Recall/ID selection, and only
then refits ten selected pipelines on all 9,864 training observations. These
refits are distinct from CV folds. Fresh complete pipelines and the R2 optimizer
checks apply throughout. Full-feature results remain principal; without-PageValues
results are a controlled sensitivity study. Validation metrics are development
estimates, not independent holdout performance.

A new code/config-bound identity uses artifacts/training/v1/<experiment-id>.
The existing modeling/search/scoring/artifact code and candidate inventory remain
unchanged; the new orchestration code hash is included in the execution config
bound into experiment identity. The package core remains 0.3.1; Phase 3B packages
are written separately under artifacts/phase03b_verification/dist so historical
distributions are not overwritten. Distribution hashes identify the exact build.

A shared append-only budget journal covers CV and refits across restarts. Each
worker has an exclusive task reservation and a charged wall-time account. Charges
include worker computation and orchestration since the previous completed charge;
per-command trailing orchestration is also charged. Completed accounts persist
across commands/restarts. An interrupted reservation without a complete reusable
checkpoint is conservatively charged and cannot trigger an automatic rerun;
partial/failure recovery requires review. Worker timeouts and failed numerical or
scoring outcomes preserve diagnostics and block completion. The budget remains
10,800 seconds, with original per-family limits and one numerical thread.

Selected model bundles bind source/split, training fingerprints, feature and
preprocessing contracts, selected parameters, optimization state, warnings,
selection evidence and checksums. Serialization is verified on training-only
probes. Trusted-local loading uses the independently stored expected manifest
hash; no external/uploaded model is deserialized. All verification and restart
checks forbid further fitting and network access.

The protected 2,466-row holdout is still unused for model fit, transform,
prediction, scoring, selection, calibration or threshold decisions. Phase 4 needs
separate authorization. No test-set ROC/PR presentation, resampling, app work,
commit, push, deployment or upload is included in Phase 3B.
