# Data sources and usage

## Original recordings

Raw sEMG recordings and the providers' example programs are not redistributed in this repository. Obtain the recordings from the original providers and retain their notices. The code license does not grant rights in those datasets.

| Dataset | Original source and requested citation | Published usage information |
| --- | --- | --- |
| Ninapro DB6 | [Official DB6 page](https://ninapro.hevs.ch/instructions/DB6.html). Palermo et al., *Analysis of the repeatability of grasp recognition for hand robotic prosthesis control based on sEMG data*, IEEE ICORR, 2017. | The official page provides public downloads and requests citation of the dataset paper. It does not identify a standard SPDX data license on the inspected page; no new license is assigned to DB6 recordings here. Follow the provider's download/access conditions. |
| GRABMyo v1.1.0 | Jiang, N., Pradhan, A., and He, J. (2024). *Gesture Recognition and Biometrics ElectroMyogram (GRABMyo)*, PhysioNet, version 1.1.0. [Version DOI](https://doi.org/10.13026/89dm-f662); [dataset page](https://physionet.org/content/grabmyo/1.1.0/). | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as stated for version 1.1.0 and in the downloaded LICENSE.txt. Earlier versions have different notices; use the terms accompanying the version obtained. |
| UniBo-INAIL | [Provider repository](https://github.com/pulp-bio/unibo-inail-semg-dataset). Zanghieri et al., *Online Unsupervised Arm Posture Adaptation for sEMG-based Gesture Recognition on a Parallel Ultra-Low-Power Microcontroller*, IEEE BioCAS, 2023. [DOI](https://doi.org/10.1109/BioCAS58349.2023.10388902). | The provider README states that all files are released under [LGPL-2.1](https://github.com/pulp-bio/unibo-inail-semg-dataset/blob/main/LICENSE). Preserve the applicable provider notices when obtaining or redistributing original files. |

Usage information was checked on 21 October 2026 against the provider pages and downloaded license files. Copies of the GRABMyo CC BY 4.0 notice and UniBo-INAIL LGPL-2.1 text are retained under `docs/licenses/` as dataset notices, not as the license for this repository's Python code.

## Included derived tables

The 14 CSVs in `data/` contain study-derived RI/SI values, recognition error fractions, predictor covariates, participant-level sensitivity estimates and numerical figure/reference tables. They do not contain raw signal traces, TD5 feature vectors or demographics. Integer participant identifiers and session identifiers are retained to reproduce participant splits and paired comparisons. Those identifiers originate within each dataset and should not be interpreted as identities across datasets.

The transformations from recordings comprise protocol-specific channel and class selection, calibration/test splitting, TD5 extraction, recognizer fitting, metric computation and aggregation. These are analysis outputs rather than unmodified provider files. Retain this attribution and identify any subsequent changes when redistributing them. No blanket MIT license is applied to `data/`; underlying dataset terms remain applicable where relevant. This repository does not purport to relicense the original recordings or the providers' software.

| File | Role |
| --- | --- |
| `risk_inputs.csv` | Main paired-budget scalar prediction inputs, four SI definitions × three shrinkage values |
| `matched_risk_inputs.csv` | Source covariance count-matched inputs, all 20 draws |
| `window_inputs.csv` | DB6 2-s covariance-window controls, W1/W2/W3 × TP/TC |
| `db6_original_inputs.csv` | Original DB6 six-repetition scalar inputs, including both recognition outcomes |
| `db6_budget_inputs.csv` | DB6 paired-budget recognition/metric reference inputs |
| `reference/main_mae.csv` | Main eight-model MAE references |
| `reference/main_contrasts.csv` | RI increments and full-model baseline contrasts with exploratory intervals |
| `reference/matched_participant_effects.csv` | Before/after matching effects for each participant |
| `reference/recognition_duration_summary.csv` | Paired calibration-duration recognition-error summaries |
| `figures/Figure2_source.csv` | Figure 2 values |
| `figures/Figure3_source.csv` | Figure 3 participant values |
| `figures/Figure4_source.csv` | Figure 4 source comparison estimates and intervals |
| `figures/FigureS1_source.csv` | Figure S1 model-MAE values |
| `figures/FigureS2_source.csv` | Figure S2 participant-deletion sensitivity values |

See [input formats](input_formats.md) for units, columns and design coverage. Recognition error columns are fractions, whereas prediction MAEs and contrasts are percentage points. Historical `research-source:` strings in provenance columns describe earlier analysis sources; they are not input paths and are not accessed during execution.

## Scope of inference

UniBo-INAIL uses posture 1 and five active classes, with a complete 1-s condition only. GRABMyo uses record-level gesture labels: stable contraction onset/offset is not independently labeled in this analysis. Such labeling limitations can affect RI, SI and recognition error. External analyses reproduce the analysis procedure within each dataset; they do not apply DB6 ridge coefficients to external participants.
