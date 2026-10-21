# Validation of the portable code

The following checks concern conversion of the research code to a portable package. They do not constitute a new independent scientific validation.

- Recomputed 160 main-condition MAEs and 40 paired contrasts with intervals from the scalar inputs. The largest difference from the original results was 5.33e-15 percentage points.
- Recomputed 200 source-matching draw conditions, with all 20 draws retained. Checked 452 participant effects and the corresponding Figure 4 estimates and intervals against the existing references.
- Checked 24 original SI-containing model results across the six DB6 covariance-window conditions. The portable window command also reports the other four models for each condition.
- Checked all ten participant-deletion refits for DB6 1-s target-class SI, and the original DB6 RI-selected recognition-outcome prediction results.
- Compared all session-index arrays with the previous analysis: 98 DB6, 129 GRABMyo and 56 UniBo-INAIL sessions. Also checked the DB6 original-protocol indices.
- Checked six recognition units from raw recordings: DB6 1-s and 2-s, GRABMyo 1-s and 2-s, UniBo-INAIL 1-s, and one DB6 original-protocol unit. Recognition errors, RI and the applicable SI values agreed. The full set of recognizers was not retrained for packaging validation.
- Checked source-matching metric values for the five paired-protocol units (200 rows) and the DB6 six-condition target-window metric values.
- Passed 24 interface and budget-index tests, compiled all 56 Python files, and imported all modules without generating figures or running experiments.
- Copied the package outside the original project tree and ran the full main scalar reproduction from another working directory while blocking reads of original project code/data. Reference checks passed.
- Generated and visually inspected all six final figures. Figure S1 uses the blue heatmap and Figure 4 uses the paired forest plot.

The numerical comparison tolerance in the public main reference check is 1e-8 percentage points. Small platform/linear-algebra differences may occur. The tested Python and direct dependency versions are in [requirements.txt](../requirements.txt). The README commands were additionally checked in a fresh virtual environment using that file.

The public tests focus on input validity, data partition rules and import behavior. The bundled reference tables support output comparisons. Neither is a substitute for checking the appropriateness of the scientific protocol for a new dataset.
