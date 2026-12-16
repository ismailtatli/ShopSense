# ShopSense

Online Purchase Intention Prediction Using Comparative Data Mining Algorithms.
University Data Mining project; deadline **25 November 2026**.

Phase 0–1 provides official-source acquisition, validation, and a non-destructive
raw-data audit. Phase 2 adds a frozen duplicate-safe holdout, training-only CV/EDA,
and preprocessing factories verified within training folds. No classifier, model
evaluation, resampling, feature selection, or dashboard has been implemented.

## macOS / VS Code setup

Use the existing Python **3.13.9** virtual environment; do not recreate it. In VS Code,
run **Python: Select Interpreter**, then choose `.venv/bin/python`.
From the repository root:

```bash
source .venv/bin/activate
python -c 'import sys; print(sys.executable); print(sys.version)'
python -m pip install -r requirements/phase02.lock
python -m pip install --no-deps --no-build-isolation -e '.[analysis,acquisition,dev]'
python -m pip check
```

For another machine, create a Python 3.13 environment first. The lock records the
versions verified on macOS ARM64; other platforms require their compatible wheels.
Never install into system Python or Conda base. Project configuration uses TOML,
parsed with the standard library. Relative paths resolve against the project root
(the parent of `configs/`).

## Commands

```bash
# Explicit network operation; existing cache is verified and reused, never replaced.
shopsense acquire --config configs/experiment.toml
# Always offline: checksum, schema, dimensions, class counts.
shopsense verify --config configs/experiment.toml
# Always offline: reports and figures; no row changes or learned transforms.
shopsense audit --config configs/experiment.toml --offline

python -m pytest -q -m 'not integration'
python -m pytest -q -m integration
python -m ruff check .
python -m ruff format --check .
python -m build --no-isolation
python scripts/verify_offline.py
```

Only `acquire` may access UCI. An incomplete/corrupted cache fails explicitly;
there is no automatic redownload or refresh. Preserve the snapshot for investigation
and choose a new `raw_dir` in a reviewed configuration to acquire a different snapshot.
Exit status 0 means success, 2 means a reported input/integrity/configuration error.
Audit exports diagnostics even when the raw contract fails; it then exits 2.

## Source and license

Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*.
UCI Machine Learning Repository, ID 468. DOI: <https://doi.org/10.24432/C5F88Q>.
Official source: <https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset>.
Dataset license: **CC BY 4.0**, <https://creativecommons.org/licenses/by/4.0/>.
This dataset attribution does not assert a license for the project code.

Original official CSV bytes and `provenance.json` are stored under `data/raw/`
(ignored by Git). The manifest records SHA-256, byte size, UTC acquisition time,
URLs, UCI metadata, environment versions, and an empty transformation list.
No DataFrame export is described as original data. See `docs/DATA_PROVENANCE.md`
and `docs/DATA_DICTIONARY.md`.

## Audit interpretation

Outputs under `artifacts/audit/`: `summary.json`, `numeric_summary.csv`,
`quality_summary.csv`, `category_counts.csv`, `outlier_candidates.csv`,
`report.md`, and `figures/*.png`. JSON and CSV are deterministic for identical
inputs and settings; there are no run timestamps in analytical outputs. Figures
use a noninteractive backend, fixed styling, and 180 DPI. Reproducibility across
different dependency/font versions is not asserted.

Zeros are valid observations. Missingness, blanks and malformed values are counted
separately. IQR fences identify candidates only; a zero IQR is explicitly flagged.
Skewness and zero proportions describe raw distributions. No outliers, duplicates
or observations are removed or changed. Duplicate counts distinguish excess rows
from all members of repeated groups. Exact predictor groups with conflicting
targets are flagged, without prescribing a later split-policy change.

Normal tests use synthetic data and blocked networking. Integration tests require
the genuine checksum-verified cache and skip explicitly when absent; a skip is
not successful real-data validation. No target-directed EDA is performed.

## Scientific limits and next phase

The data contains session summaries, with no suitable timestamp or participant ID
for faithful temporal/group validation. Session-level performance cannot establish
early prediction. `PageValues` availability requires investigation and the planned
full-feature/without-`PageValues` study. Do not infer established leakage or causality.
Behavioral profiling, proxy variables, representativeness of the 2018 release,
and group differences require discussion; no direct identifiers are supplied.

Phase 2 uses the approved group-aware amendment documented in
`docs/EXPERIMENT_PROTOCOL.md`. All observations remain; identical predictor groups
cannot cross the holdout or training-CV boundaries. Later modeling must use the
saved folds and AP-based selection. The instructor PDF and blueprint remain authoritative.

## Phase 2 — offline development commands

```bash
# Create once, or verify/reuse the existing frozen split. Never searches seeds.
shopsense split --offline --config configs/experiment.toml
shopsense verify-split --offline --config configs/experiment.toml
# Both commands below load only verified training rows for development.
shopsense eda --offline --config configs/experiment.toml
shopsense check-preprocessing --offline --config configs/experiment.toml
python scripts/verify_phase02.py
```

Split assignments and the manifest live in `data/splits/v1/`. Configuration pins
the source and assignment SHA-256. Every load rechecks source bytes, row order,
row/group identities, complete coverage, class balance, holdout separation and CV
integrity. Tampered, incomplete or changed artifacts fail rather than regenerate.
The holdout remains reserved for the final evaluation phase; Phase 2 does not
fit or transform it. Whole-source access is limited to raw integrity, predictor
group identification, stratified assignment and class-count accounting.

The source yields **9,864 training sessions** (8,338 negative / 1,526 positive)
and **2,466 holdout sessions** (2,084 negative / 382 positive). Training CV uses
five frozen group-aware folds with seed 42. These exact predictor groups are not
verified user IDs, and near-duplicate/user-level independence is not established.

EDA: `artifacts/eda/v1/figures/` contains ten 300-DPI PNGs and matching vector PDFs;
`tables/` holds seven CSV tables. Its manifest binds outputs to the source, split,
training-row fingerprint, display settings and environment. Figures preserve raw
observations; log1p and positive-value views are explicitly display-only. Small
category support is disclosed. Original Phase 1 audit figures remain separate.

Preprocessing evidence: `artifacts/preprocessing/v1/checks.json` records 20 checks
(five folds × scaled/tree × full/without-PageValues). It records fitted-row hashes,
learned-state hashes, dimensions and unknown-category warnings. No preprocessed
global dataset or fitted model is saved. Phase 3 must clone these factories inside
each model pipeline and consume `TrainingData.folds()` in verified training order.

The strict raw contract is unchanged. The separate feature adapter permits explicit
missing cells and novel nominal levels, rejects malformed values/targets/metadata,
and restores schema order. Missing cells and unseen fitted categories produce
diagnostics; unknown one-hot blocks are zero. Scaled preprocessing uses median
imputation and StandardScaler; tree preprocessing omits scaling. Entirely missing
numerical fitting columns are rejected. No clipping, outlier deletion or SMOTE occurs.

Phase 3 requires separate approval. No classification model has been trained.

## Phase 3A: modeling infrastructure and bounded preflight

Use the existing Python 3.13.9 environment; no new external dependency is required.
The exact environment is in `requirements/phase03.lock`. From the project root in
VS Code's macOS terminal:

```bash
.venv/bin/shopsense plan-models --offline --config configs/modeling-v1.toml
.venv/bin/shopsense preflight-models --offline --config configs/modeling-v1.toml
.venv/bin/shopsense verify-models --offline --config configs/modeling-v1.toml
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest -q -m integration
.venv/bin/python -m pip check
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
.venv/bin/python -m build --no-isolation
```

`plan-models` freezes 66 candidates before fitting. `preflight-models` fits only
fold 0 anchors: 18 fits across both feature sets and weighting variants, including
Dummy. Restart reuses valid checkpoints. Results under
`artifacts/modeling/v1/<experiment-id>/` are runtime/correctness diagnostics,
not a completed CV comparison. Convergence warnings remain visible in JSON.
Corruption, incomplete records and failures stop execution rather than rerun
silently. Full search and final refits require separate Phase 3B authorization;
the current CLI rejects those operations. No holdout prediction is performed.

The offline preservation/restart check requires the locally retained Phase 2
safety record (its location is recorded in the Phase 3A completion evidence):

```bash
.venv/bin/python scripts/verify_phase03.py --safety-record /path/to/verification.json
```

This verifies the archive and protected historical bytes, blocks networking and
reuses completed preflight checkpoints with new fitting forbidden. It performs
zero model fits. Artifact loading is restricted to explicitly trusted local
bundles with a trusted expected hash; arbitrary joblib files must not be loaded.
See `docs/EXPERIMENT_PROTOCOL.md` and `docs/PHASE03A_COMPLETION.md` for scope,
scientific safeguards, actual checks and warnings.

## Phase 3A-R2: bounded MLP optimization

Use the existing Python 3.13.9 environment. Package 0.3.1 adds a versioned policy
without changing external dependency versions. Explicitly select the v2 config:

```bash
.venv/bin/shopsense plan-models --offline --config configs/modeling-v2.toml
.venv/bin/shopsense preflight-models --offline --config configs/modeling-v2.toml
.venv/bin/shopsense verify-models --offline --config configs/modeling-v2.toml
.venv/bin/python scripts/verify_phase03r2.py
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest -q -m integration
.venv/bin/python -m pip check
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
```

The v2 preflight runs exactly four fresh 1000-epoch-cap MLP anchors on frozen
training fold 0. Valid finite BUDGET_CAPPED outcomes are eligible and visibly
nonconverged; CONVERGED means the training-loss stopping criterion was met.
FAILED fits remain ineligible. All warnings and complete loss/epoch diagnostics
are retained. Full search and final refits remain prohibited pending Phase 3B.

Historical artifacts/configs remain intact. New results are separate under
`artifacts/modeling/v2/<experiment-id>/`. The R2 verifier uses the retained safety
record in `artifacts/phase03a_r2_verification/safety.json`, checks the external
archive and historical bytes, blocks networking and replays checkpoints with
fitting forbidden. Legacy reproduction commands require their corresponding
historical code/environment; old records are not migrated to the new policy.
See `docs/PHASE03A_R2_COMPLETION.md` for executed checks and preflight findings.

## Phase 3B: authorized full training

**Current result: PHASE03B_INCOMPLETE.** Search stopped at an ineligible SVC
iteration-cap warning after 125 valid fits and one failed fit. No selection or
final refits were performed. Do not resume training or change the SVC limit
without separate protocol approval. The verification commands remain safe to run.

The approved 66-candidate inventory and modeling-v2 settings are unchanged.
Use the explicit Phase 3B runner; older preflight commands stay restricted:

```bash
.venv/bin/python scripts/run_phase03b.py plan
.venv/bin/python scripts/run_phase03b.py search
.venv/bin/python scripts/run_phase03b.py refit
.venv/bin/python scripts/run_phase03b.py verify
.venv/bin/python scripts/verify_phase03b.py
```

Search consumes only the saved training CV folds. It requires all 330 valid CV
results before publishing selection. Refit then trains ten selected complete
pipelines on the 9,864 training rows. Commands operate offline; none predicts the
protected holdout. Restart reuses valid checkpoints. A shared persistent ledger
accounts for CV/refit computation and orchestration under the three-hour budget.
Incomplete or failed task reservations stop for review; no automatic changes to
parameters or candidate omission occur.

Artifacts are separate under `artifacts/training/v1/<experiment-id>/`. CV scores
are development results, not final test performance. See
`docs/PHASE03B_COMPLETION.md` for actual counts, selected parameters, metrics,
serialization hashes, checks and completion status. Phase 4 remains a separate
approval gate. Historical source distributions and wheels are preserved; Phase 3B
packaging uses `artifacts/phase03b_verification/dist`.
