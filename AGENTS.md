# ShopSense — Codex Project Instructions

You are developing a university Data Mining term project named **ShopSense**.

## Authoritative references

1. The instructor's `data-mining-template.pdf` (if available in workspace).
2. `docs/PROJECT_BLUEPRINT.md`.
3. Actual project tests and frozen experiment config.

## Mandatory academic constraints

- 12,330 UCI online-shopper sessions (dataset ID 468), 17 input attributes + `Revenue` target; validate against actual data, do not assume.
- At least 3 instructor-listed classification methods. Project plan uses Decision Tree, SVM, MLP, and Random Forest.
- 5-fold stratified training CV and an untouched stratified holdout set; split and random states must be reproducible.
- Required evaluation: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix, combined ROC plot of all principal models, comparison table.
- Correct treatment of missing values, outliers, scaling, categorical encoding, imbalance; document justified non-actions.
- Source code must support an offline live demo without retraining.

## Engineering constraints

- Python package under `src/shopsense` and tests under `tests`.
- No unrecorded external data, no fabricated metrics, no target/test leakage.
- Use pipelines so learned transforms are fitted only within each training fold.
- Maintain a fixed data dictionary; encoded integer identifiers are categories.
- Correct imbalanced-data evaluation (positive class `Revenue=1`, PR/AP supplement).
- For categorical+numeric oversampling, use appropriate SMOTENC only inside training-fold pipeline, or document why not applied.
- Never change accepted split, metric selection, datasets, or major scope without reporting it.
- Never commit credentials, temporary files, machine-specific paths, or Python virtual environments.

## Work style

- Complete only the current phase given by the user.
- First inspect existing files; do not overwrite unrelated changes.
- Before edits, present a brief file-level implementation plan.
- After edits: provide files changed, checks performed, exact PASS/FAIL statuses, unresolved issues and next-step recommendation.
- Run tests rather than inferring results. Use deterministic seeds and clear logging.
- No GitHub push, deployment, cloud service or external upload unless user explicitly asks.

Deadline: 25 November 2026. Academic validity outweighs UI embellishments.
