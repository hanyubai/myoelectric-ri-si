# Myoelectric RI/SI error prediction

Research code for evaluating whether the repeatability index (RI) adds predictive value for **recognition error after calibration**, conditional on the accompanying separation index (SI) and historical-source predictors. The analysis covers Ninapro DB6, GRABMyo and UniBo-INAIL. Prediction models are fitted separately within each dataset using nested leave-one-participant-out validation.

[中文说明](README_zh.md) · [Command reference](docs/run_interface.md) · [Input tables](docs/input_formats.md) · [Data sources and usage](docs/data_sources.md)

## Install

Use **Python 3.12**. The tested environment is macOS with Python 3.12.14; other operating systems have not been tested. Download this repository and open a terminal in its root folder, then run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. Use `python` instead of `python3.12` to create it if that command already selects Python 3.12. The complete dependency snapshot for that check is in `requirements-lock.txt`. No MATLAB, GPU, scikit-learn, pandas or WFDB package is required. The GRABMyo adapter reads the expected WFDB record format directly.

## Quick start: reproduce predictions from supplied tables

These commands use the included scalar RI/SI values and recognition outcomes. They **do not retrain the gesture recognizers** or require raw recordings.

```bash
python scripts/run.py validate
python scripts/run.py predict --check-reference
python scripts/run.py figures
```

Expected checks: validation reads 12,024 rows from three datasets; the prediction run produces **160 MAEs and 40 paired contrasts** for the 1-s and available 2-s conditions at SI shrinkage rho=0.10. `outputs/predictions/summary.json` records whether all selected results and intervals match the supplied references (absolute tolerance 1e-8 percentage points). Figures 1–4, S1 and S2 are saved under `outputs/figures/` as 600-dpi PNG, PDF and SVG. Figures read saved figure tables, so a prediction run does not automatically replace their source values.

A smaller first run is:

```bash
python scripts/run.py predict --dataset DB6 --budget 1 --si TC --check-reference --output outputs/DB6_1s_TC
```

Additional analyses:

```bash
python scripts/run.py matched-predict --check-reference
python scripts/run.py window-predict
python scripts/run.py predict --rho 0.05 --output outputs/rho_005
python scripts/run.py predict --rho 0.20 --output outputs/rho_020
python scripts/run.py deletions --dataset DB6 --budget 1 --si TC --output outputs/deletions_DB6_1s_TC
python scripts/run.py deletions --dataset GRABMyo --budget 1 --si SC --output outputs/deletions_GRABMyo_1s_SC
python scripts/run.py predict --protocol original --outcome lda_error --output outputs/original_lda
python scripts/run.py predict --protocol original --outcome ri_error --output outputs/original_ri
```

The matching analysis retains all 20 source draws per condition, refits prediction models for each draw and averages participant MAEs over draws. It checks 200 draw conditions and 452 participant effects. Target SI, RI and recognition outcomes remain fixed. The bundled window analysis contains DB6 W1/W2/W3 × TP/TC (six conditions, eight models). UniBo-INAIL has no full-sample 2-s condition. The original DB6 six-repetition analysis is a separate protocol and is not pooled with the paired-budget analysis.

## What B0–B7 predict

The outcome is held-out offline gesture recognition error. All B models below are **error-rate prediction models**, not eight gesture classifiers.

| Model | B0 | B1 | B2 | B3 | B4 | B5 | B6 | B7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Predictors | Training mean | H | H + SI | H + RI | H + SI + RI | RI | SI | SI + RI |

H comprises the mean historical-source time gap and log1p(source-window count). RI and SI use log1p transforms; predictor scaling is fitted on training participants only. SP/SC/TP/TC denote source pooled, source class, target pooled and target class SI. The default condition is a **1-s calibration segment per class** with rho=0.10; DB6 and GRABMyo also have a paired 2-s analysis. The default prediction command retains all available budgets.

Ridge alpha is selected from 0.01, 0.1, 1, 10 and 100 by inner participant validation. Prediction MAEs are averaged across sessions within participants, then across participants. The primary RI increment is MAE(B2) − MAE(B4), in percentage points; positive values favor adding RI. MAE(B0) − MAE(B4) is a separate comparison of the full model with the training-mean baseline. Intervals use 5,000 participant bootstrap resamples conditional on the saved out-of-fold predictions. These are exploratory comparisons.

## Recompute from raw recordings

Download raw data independently from the [original providers](docs/data_sources.md). Do not place recordings inside the repository. To store your local paths, copy `configs/example.json` to `configs/local.json` and replace the relevant null values with your dataset roots. Keep this local configuration off GitHub.

The raw roots must contain:

- **DB6:** extracted `S*_D*_T*.mat` files, optionally in participant subfolders.
- **GRABMyo:** `Session1/`, `Session2/`, `Session3/` with WFDB `.hea`/`.dat` records, not converted MAT files.
- **UniBo:** `data/user_*_day_*_posture_1.mat` under the extracted repository root.

For DB6, using the local configuration:

```bash
python scripts/run.py indices --config configs/local.json --dataset DB6 --output outputs/work
python scripts/run.py check-indices --config configs/local.json --dataset DB6 --output outputs/work
python scripts/run.py features --config configs/local.json --dataset DB6 --output outputs/work
python scripts/run.py recognize --config configs/local.json --dataset DB6 --output outputs/work
python scripts/run.py matched-metrics --config configs/local.json --dataset DB6 --output outputs/work
python scripts/run.py window-metrics --config configs/local.json --dataset DB6 --budget 2 --output outputs/work
```

Use `--dataset GRABMyo` or `--dataset UniBo` for the corresponding datasets. Do not run `window-metrics` for UniBo. You may use `--raw-data /path/to/dataset` instead of a configured root. Pass `--protocol original` in each raw task for the original DB6 protocol.

The common work root contains `DATASET/PROTOCOL/indices/`, `features/`, `models/`, `predictions/`, `recognition.csv` and `risk_inputs.csv`. Recognition outcomes and metrics are recomputed after fitting the gesture recognizers. Then run the prediction stage on that dataset's newly generated scalar input, for example:

```bash
python scripts/run.py predict --dataset DB6 --input outputs/work/DB6/paired/risk_inputs.csv --output outputs/retrained_DB6
```

The complete per-dataset raw input must contain all protocol units. `--limit N` or `--unit UNIT_ID` provides a partial interface check for features/recognition; keep such checks in a separate output root. They cannot substitute for complete main analyses. See the [command reference](docs/run_interface.md) for covariance-control inputs and output behavior.

## Files and validation

| Folder | Contents |
| --- | --- |
| `src/` | Metric definitions, dataset adapters, recognizers, nested prediction, controls and plotting |
| `scripts/` | Portable command entry point |
| `configs/` | Example path configuration |
| `data/` | Derived scalar inputs, numerical references and figure tables (14 CSVs) |
| `docs/` | Interface, formats, provenance, citation and release scope |
| `tests/` | Interface tests; budget-index tests are in `src/budget/` |

```bash
python -m unittest tests.test_interfaces src.budget.test_budget_indices
```

The portable version has been compared with the original analysis for all 160 main MAEs and 40 contrasts/intervals, the source-matching analyses, selected deletion analyses and window controls. All three datasets' session indices were compared. Six recognition units were checked from raw waveforms, including a DB6 original-protocol unit; the entire raw-data training pipeline was not rerun for this packaging check. Further details are in [validation notes](docs/validation.md).

Generated outputs, raw recordings, feature caches, trained models, local environment files and manuscript drafts are not included in the repository. See [release contents](docs/release_contents.md) and [citation guidance](docs/citation.md). Code and dataset licensing are described below and in [data sources](docs/data_sources.md).

## License

The original project code in `src/`, `scripts/` and `tests/`, its example configuration and project documentation are released under the [MIT License](LICENSE). Copyright notices and the license text must be retained when distributing copies or substantial portions of the software.

This code license does not apply to the `data/` tables, original recordings, dataset license texts or third-party dependencies. Those materials retain their applicable terms; see [data sources and attribution](docs/data_sources.md). Please cite the accompanying study and datasets when using their analyses or results; see [citation guidance](docs/citation.md).
