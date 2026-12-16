# Fixed raw data dictionary

Source: UCI dataset 468, Sakar & Kastro (2018), DOI 10.24432/C5F88Q,
CC BY 4.0. Original column order is the order below. CSV cells are initially
read as strings, without automatic NA inference or whitespace stripping. A
validated typed copy is separate; no CSV bytes or rows are modified.

| Column | Logical dtype | Meaning / domain |
|---|---|---|
| Administrative | Int64 | Administrative pages visited; nonnegative integer |
| Administrative_Duration | Float64 | Time spent on administrative pages; nonnegative |
| Informational | Int64 | Informational pages visited; nonnegative integer |
| Informational_Duration | Float64 | Time spent on informational pages; nonnegative |
| ProductRelated | Int64 | Product-related pages visited; nonnegative integer |
| ProductRelated_Duration | Float64 | Time spent on product-related pages; nonnegative |
| BounceRates | Float64 | Session page bounce-rate summary; fraction in [0, 1] |
| ExitRates | Float64 | Session page exit-rate summary; fraction in [0, 1] |
| PageValues | Float64 | Page conversion-value summary; nonnegative, monetary unit unspecified |
| SpecialDay | Float64 | Proximity to a special day; [0, 1] |
| Month | category | Month label: Jan, Feb, Mar, Apr, May, June, Jul, Aug, Sep, Oct, Nov, Dec |
| OperatingSystems | category | Nominal integer identifier 1–8; no continuous distance |
| Browser | category | Nominal integer identifier 1–13; no continuous distance |
| Region | category | Nominal integer identifier 1–9; no continuous distance |
| TrafficType | category | Nominal integer identifier 1–20; no continuous distance |
| VisitorType | category | Returning_Visitor, New_Visitor, Other |
| Weekend | category | Weekend indicator, binary |
| Revenue | Int8 target | Purchase outcome: False → 0 (negative), True → 1 (positive) |

Ten numerical predictors, seven categorical predictors, one categorical binary
target. UCI's prose counts eight categorical attributes including the target.
The listed domains need not all occur in the snapshot; observed levels and counts
are exported. The identifier ranges are the frozen source-code domains for this
dataset; they do not imply ordinal meaning. Novel values require explicit review.

The loader explicitly accepts `FALSE`, `TRUE`, `False`, `True`, `0`, `1` for binary
fields; spelling and whitespace variants outside this table are rejected. Revenue
is never inferred from generic truthiness. Raw representations are retained.

The UCI variable table labels some durations, PageValues and SpecialDay as integers;
the local contract uses floating point to preserve fractional source values.
Duration measurement units are not specified in the UCI variable table; no unit
conversion or unsupported unit assertion is made. The audit records actual ranges.
Rates use the semantic [0, 1] domain; a smaller observed maximum is not a new hard bound.
Month labels absent from the source remain valid month-domain values.

Zeros are valid, not missing by default. Empty and whitespace-only cells, actual
nulls and the explicit tokens `NA`, `N/A`, `NaN`, `nan`, `null`, `NULL`, `None`, `?`
are reported as missing, with separate counts. Malformed/non-finite numbers,
negative activity and fractional counts are rejected without repair.

Dataset contract: 12,330 rows; 17 predictors; Revenue 0: 10,422 and 1: 1,908.
Small synthetic fixtures use the same schema with full-dataset count checks
disabled explicitly. Production commands always enable those checks.

## Phase 2 feature-only input contract

The raw contract above remains strict and unchanged. `prepare_features` is a
separate adapter for fitting-fold and future inference inputs. It requires exactly
17 predictors, or exactly 16 for the explicitly configured without-PageValues
variant. It rejects Revenue, row/group IDs, split metadata, missing/extra columns
and duplicate names. Supplied columns are restored to documented order.

Numeric measurements become float64; malformed/non-finite numbers, negative values,
fractional counts and out-of-domain rate values are rejected. Explicit missing
tokens are normalized to NaN in a copy and passed to the configured imputers with
a warning. Nominal integer identifiers become canonical text labels. Novel positive
integer identifiers and novel VisitorType labels remain distinct unknown levels;
they are never coerced to an existing category. Invalid Month or Weekend tokens
remain errors. Weekend is normalized to the nominal text labels `0` and `1`.

One-hot vocabularies are learned on fitting rows only. Unseen fitted categories
produce a diagnostic and an all-zero feature block. Missing categories use an
explicit `__missing__` sentinel; if unseen at fitting time it also follows the
unknown policy. Entirely missing numeric fitting columns fail explicitly. The
adapter never changes or writes raw source cells.

There are no direct personal identifiers in the supplied schema. Behavioral
profiling, proxies and historical representativeness remain limitations. These
session summaries do not prove early-prediction availability. PageValues timing
must be investigated later with the prespecified feature ablation.
