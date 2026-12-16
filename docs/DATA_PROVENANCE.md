# Dataset provenance

- UCI ID: **468**.
- Source: <https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset>.
- DOI: <https://doi.org/10.24432/C5F88Q>.
- Citation: Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository.
- Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

`shopsense acquire` resolves the official CSV through `ucimlrepo.fetch_ucirepo(id=468)`
and downloads bytes from its UCI `data_url`. It stores those bytes directly, without
DataFrame re-export. It retains UCI metadata in `data/raw/provenance.json` along
with the resolved URL, UTC acquisition time, byte size, SHA-256, environment and
package versions, and `transformations: []`.

The checksum detects local changes against the recorded manifest; it is not an
independently UCI-signed authenticity guarantee. Both files should be preserved
together. A cache is accepted only after checking dataset identity, byte size and
checksum. An existing incomplete or corrupt cache is never silently replaced.

`verify` and `audit` are always offline. No source bytes are changed. The typed
in-memory copy uses explicit numeric/category conversions and target mapping;
there is no derived CSV cache in Phase 0–1. Analytical exports are separate under
`artifacts/audit/`. The acquisition timestamp describes retrieval, not collection.

Raw data and analytical artifacts are ignored by Git. Keep the local snapshot for
the eventual offline presentation. This phase does not upload or redistribute it.
The observed snapshot is recorded below.

## Verified snapshot

- Acquisition UTC: **2026-11-05T15:13:18.451349+00:00**.
- Official CSV: <https://archive.ics.uci.edu/static/public/468/data.csv>.
- Local file: `data/raw/online_shoppers_intention.csv`.
- Original size: **1,072,063 bytes**.
- SHA-256: `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`.
- Actual dimensions: **12,330 rows × 18 columns**, including Revenue.
- Actual Revenue counts: **0 = 10,422; 1 = 1,908**.
- No mismatches against the fixed schema or numeric domains.

The acquisition environment is frozen in the immutable manifest. Build tools added
after acquisition are recorded in `requirements/phase01.lock`; the earlier manifest
is retained rather than rewritten. The audit reports 125 excess duplicate rows
(201 members of repeated groups), with no conflicting targets for identical raw
predictor vectors. No rows were removed. Distinct-user provenance cannot be
independently verified without an ID; exact duplicate vectors do not prove a shared user.
