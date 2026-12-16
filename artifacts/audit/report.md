# ShopSense — raw dataset integrity audit

Validation: PASS

Rows: 12330; columns: 18.
Source SHA-256: `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`

## Contract violations

None.

## Target and duplicates

Revenue counts: {'0': 10422, '1': 1908}

- exact_excess_rows: 125
- exact_group_members: 201
- predictor_excess_rows: 125
- predictor_group_members: 201
- conflicting_predictor_groups: 0
- conflicting_group_rows: 0

## Cell quality

| Feature | Null | Empty | Whitespace | Missing tokens | Malformed numeric | Non-finite |
|---|---:|---:|---:|---:|---:|---:|
| Administrative | 0 | 0 | 0 | 0 | 0 | 0 |
| Administrative_Duration | 0 | 0 | 0 | 0 | 0 | 0 |
| Informational | 0 | 0 | 0 | 0 | 0 | 0 |
| Informational_Duration | 0 | 0 | 0 | 0 | 0 | 0 |
| ProductRelated | 0 | 0 | 0 | 0 | 0 | 0 |
| ProductRelated_Duration | 0 | 0 | 0 | 0 | 0 | 0 |
| BounceRates | 0 | 0 | 0 | 0 | 0 | 0 |
| ExitRates | 0 | 0 | 0 | 0 | 0 | 0 |
| PageValues | 0 | 0 | 0 | 0 | 0 | 0 |
| SpecialDay | 0 | 0 | 0 | 0 | 0 | 0 |
| Month | 0 | 0 | 0 | 0 | 0 | 0 |
| OperatingSystems | 0 | 0 | 0 | 0 | 0 | 0 |
| Browser | 0 | 0 | 0 | 0 | 0 | 0 |
| Region | 0 | 0 | 0 | 0 | 0 | 0 |
| TrafficType | 0 | 0 | 0 | 0 | 0 | 0 |
| VisitorType | 0 | 0 | 0 | 0 | 0 | 0 |
| Weekend | 0 | 0 | 0 | 0 | 0 | 0 |
| Revenue | 0 | 0 | 0 | 0 | 0 | 0 |

## Raw distributions and candidate outliers

| Feature | Min | Median | Max | Zeros | IQR candidates | Zero IQR |
|---|---:|---:|---:|---:|---:|---|
| Administrative | 0.0 | 1.0 | 27.0 | 5768 | 404 | False |
| Administrative_Duration | 0.0 | 7.5 | 3398.75 | 5903 | 1172 | False |
| Informational | 0.0 | 0.0 | 24.0 | 9699 | 2631 | True |
| Informational_Duration | 0.0 | 0.0 | 2549.375 | 9925 | 2405 | True |
| ProductRelated | 0.0 | 18.0 | 705.0 | 38 | 987 | False |
| ProductRelated_Duration | 0.0 | 598.9369047499999 | 63973.52223 | 755 | 961 | False |
| BounceRates | 0.0 | 0.0031124675 | 0.2 | 5518 | 1551 | False |
| ExitRates | 0.0 | 0.0251564025 | 0.2 | 76 | 1099 | False |
| PageValues | 0.0 | 0.0 | 361.7637419 | 9600 | 2730 | True |
| SpecialDay | 0.0 | 0.0 | 1.0 | 11079 | 1251 | True |

Fences: Q1 − 1.5 × IQR and Q3 + multiplier × IQR.
Flags are candidate unusual values, not errors. Zero IQR can flag every nonzero value.
Zeros are retained. Percentiles, skewness, dtypes and category counts are in JSON/CSV.
Duplicate counts distinguish excess rows from all members of repeated groups.
No imputation, capping, scaling, resampling, row removal, splitting or modeling occurred.
Only marginal raw distributions are shown; target-directed EDA is deferred.
Session features do not establish early prediction; PageValues timing needs later study.
Data: Sakar & Kastro (2018), UCI 468, DOI 10.24432/C5F88Q, CC BY 4.0.
