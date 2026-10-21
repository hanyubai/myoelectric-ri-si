# Command interface

Run commands from the repository root with an environment containing NumPy,
SciPy, Matplotlib and threadpoolctl. See [README](../README.md) and [requirements.txt](../requirements.txt) for
installation instructions and tested dependency versions.

```bash
python scripts/run.py --help
python scripts/run.py validate
python scripts/run.py predict --check-reference
python scripts/run.py matched-predict --check-reference
python scripts/run.py window-predict
python scripts/run.py figures
```

The script also works from another working directory when its full path is
supplied. It locates the repository from its own file, rather than the working
directory or an author's home directory.

## Paths

`--config` selects a JSON configuration. The default is `configs/example.json`.
Relative paths inside that JSON are resolved relative to the JSON file.
`data_dir` locates the bundled scalar inputs and figure tables. `output_dir`
locates generated results. `raw_data` gives the independently downloaded roots
for DB6, GRABMyo and UniBo. Its example values are null.

`--input` overrides a scalar input CSV. `--output` overrides the result folder.
Relative command-line paths are resolved from the current working directory.
Configuration files containing personal dataset paths should be kept local.

## Scalar tasks

| Stage | Input | Default output below output_dir |
| --- | --- | --- |
| validate | data/risk_inputs.csv | Console schema-check result |
| predict | data/risk_inputs.csv | predictions/ |
| matched-predict | data/matched_risk_inputs.csv and full-source risk_inputs.csv | matched_predictions/ |
| window-predict | data/window_inputs.csv | window_predictions/ |
| deletions | One selected dataset, budget and SI from risk_inputs.csv | deletions/ |
| figures | data/figures/ and the recognition-duration summary | figures/ |

`predict` accepts `--dataset`, `--budget`, `--si` and `--rho`. Each selected
condition must retain the full participant/session/repetition coverage. The
default rho is 0.10. `--check-reference` verifies all selected main-condition
MAEs, paired effects and intervals against the bundled numerical tables.

```bash
python scripts/run.py predict --dataset DB6 --budget 1 --si TC --check-reference
python scripts/run.py deletions --dataset DB6 --budget 1 --si TC
python scripts/run.py deletions --dataset GRABMyo --budget 1 --si SC
```

The GRABMyo SC deletion task uses the original cached deletion implementation
with independent normal-equation and augmented least-squares checks. Deletion
ranges are sensitivity summaries, rather than confidence intervals.

`matched-predict` keeps all twenty draws for each selected source condition.
It averages participant MAEs over draws. It retains target-SI predictions and
can reconstruct the source contrasts shown in the final Figure 4. Its default
run checks 200 source conditions and 452 participant effects.

For the original DB6 six-repetition inputs, SP and TC are available in the
bundled scalar table:

```bash
python scripts/run.py predict --protocol original --outcome lda_error --output outputs/original_lda
python scripts/run.py predict --protocol original --outcome ri_error --output outputs/original_ri
```

These original-protocol tasks use their own 360 units. The main paired-protocol
reference check is not applicable to them. The CLI B0–B7 definitions are in
`src/analysis/ablation.py`; the weighted-ridge primitives in
`src/prediction/risk_prediction.py` also retain historical four-model helper
functions and naming. The main CLI uses the eight-model implementation in
`src/prediction/reproduce_predictions.py`.

## Raw-data tasks

The three datasets retain separate reading and indexing rules. Raw roots are:

- DB6: an extracted directory containing the S*_D*_T*.mat recordings, possibly
  in participant subdirectories. Duplicate recording names are rejected.
- GRABMyo: the WFDB root containing Session1, Session2 and Session3, not a
  converted-MAT directory.
- UniBo: the extracted repository root containing data/user_*_day_*_posture_1.mat.

Download and use each dataset under its original access and usage conditions.
The pipeline does not download datasets or add filtering to the released signals.

```bash
python scripts/run.py indices --dataset DB6 --raw-data /path/to/DB6 --output outputs/work
python scripts/run.py features --dataset DB6 --raw-data /path/to/DB6 --output outputs/work
python scripts/run.py recognize --dataset DB6 --output outputs/work
python scripts/run.py matched-metrics --dataset DB6 --output outputs/work
python scripts/run.py window-metrics --dataset DB6 --budget 2 --output outputs/work
```

Replace DB6 and the raw root with GRABMyo or UniBo for their corresponding
protocols. UniBo has a 1-s condition only. The original DB6 six-repetition
protocol is selected with `--protocol original` in each raw-data command.

Raw tasks share the work directory
`<output>/DATASET/PROTOCOL/`. They write `indices/`, `features/`, `models/`,
`predictions/`, `recognition.csv` and `risk_inputs.csv`. Once features exist,
recognition and covariance controls do not require the raw-waveform directory.

`indices` generates label-based partitions and validates their isolation and
historical-source ordering. `features` produces unscaled TD5 features and
checks cached inputs before reuse. `recognize` fits and selects parameters
from historical source and calibration data before retrieving reserved test
feature values. It saves LDA models, predictions, and RI/SI. The original DB6
protocol also saves RI-selected recognition models and errors.

For a short interface check, use `--unit UNIT_ID` or `--limit N` with features
and recognition. Such outputs are explicitly marked as partial runs and are
not accepted as full main prediction conditions. `--subject` can select a
participant when generating indices. Keep partial checks in a separate work
directory from a complete reproduction.

Source count matching and target-window controls verify saved recognition
artifacts and keep their outcomes, RI, scaling and covariance anchor fixed.
Controls use rho=0.10. Use the resulting scalar CSVs as inputs to the matching
or window prediction tasks. A full three-dataset main prediction input is
formed by concatenating the three complete paired-protocol risk_inputs.csv
files, retaining all rows and headers consistently.

## Final figures

The figures task generates PNG at 600 dpi, PDF and SVG. Its explicit drawing
list contains Figure 1, Figure 2, Figure 3, Figure 4, Figure S1 and Figure S2.
Figure S1 uses the blue heatmap function. Figure 4 uses the paired forest plot.
The former all-figures entry point that could overwrite final figures is not
used. Drawing figures reads the supplied numerical tables without fitting models.

## Output behavior

Prediction and figure tasks replace files in their chosen generated-output
folder when rerun. Raw index creation and recognition reject existing complete
results; choose a fresh work root for a new reproduction. Feature caches are
reused only after their saved raw-file and index checks pass.
