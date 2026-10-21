# Scalar input formats

All inputs are UTF-8 CSVs; UTF-8 with BOM is also accepted. Missing/nonfinite
numerical values and duplicate unit-condition records are rejected. The code
does not impute values, silently remove units, or search for alternative
budgets or SI shrinkage values.

## Main risk input

`data/risk_inputs.csv` has 12,024 rows: 1,002 recognition units across four SI
definitions and three shrinkage values. SI rows reuse their unit's recognizer
outcome and RI.

| Column | Meaning |
| --- | --- |
| dataset | DB6, GRABMyo, or UniBo; UniBo-INAIL is an accepted alias |
| unit | Unique recognition unit within a dataset |
| subject | Integer participant identifier within the dataset |
| target_session | Recording-session identifier |
| budget_seconds | 1 or 2; UniBo accepts 1 only |
| rho | SI shrinkage coefficient: 0.05, 0.10, or 0.20 |
| variant | SP, SC, TP, or TC |
| si_value | Nonnegative SI value under the specified definition |
| ri_mean | Nonnegative equal-class RI, with its original rho=0.10 |
| lda_error | Reserved-test recognition error as a fraction from 0 to 1 |
| mean_day_gap | Historical-source time-gap variable under the dataset protocol |
| source_windows | Positive integer full-source training-window count |

The predictor H comprises mean_day_gap and log1p(source_windows). SI and RI
are transformed by log1p before fold-specific predictor scaling. Prediction
MAEs and paired effects are reported in percentage points.

For each budget and SI condition, the expected unit counts are DB6 180 units
from 10 participants, GRABMyo 258 from 43, and UniBo 126 from 7. Subject,
session and calibration-repetition coverage is checked before fitting.

## Matched source input

`data/matched_risk_inputs.csv` has 40,080 rows: 1,002 recognition units,
twenty source draws, and the source SP/SC variants. It retains the main-input
columns except rho and adds calibration_rep, source_anchor, draw,
source_cov_windows_per_class, and target_cov_windows_per_class.

Draw identifiers are 1–20. Source and target counts must both be 16 for a
1-s condition or 36 for a 2-s condition. The anchor is the fixed positive
full-source anchor. Full-source training count, H, RI and recognition error
must agree with the parent main input. Target TP/TC rows come from that parent
input and remain unchanged.

## Window-control input

`data/window_inputs.csv` contains DB6 2-s units under W1, W2 and W3, each with
TP and TC. Its key columns include unit, subject, target_session,
calibration_rep, condition, variant, si_value, ri_mean, lda_error,
source_windows and mean_day_gap. Target means, RI and recognizer outcomes
remain the full 2-s values. Only the covariance estimation windows change.

## Original DB6 input

`data/db6_original_inputs.csv` contains 360 original six-repetition units. Its
si_source and si_target_reg columns correspond to SP and TC. lda_error and
ri_error are separate reserved-test outcomes for LDA adaptation and RI-selected
adaptation. The original protocol is selected explicitly rather than pooled
with the common-test paired-budget protocol.

## Figure and reference tables

`data/figures/` contains the numerical sources for Figures 2–4, S1 and S2.
Figure 1 is a flowchart. The Figure 3 interval bands also use
`data/reference/recognition_duration_summary.csv`. Figure S2 uses the recorded
deletion estimates; its violins are sensitivity distributions, not bootstrap
confidence distributions.

Reference-table source fields use historical identifiers prefixed with
research-source:. These are provenance descriptions, not paths to open on
the user's computer. Scientific values were retained when home-directory
paths were removed.
