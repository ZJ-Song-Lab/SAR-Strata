# Numerical tables

Open the NPZ files with NumPy and `allow_pickle=False`. All arrays are numeric. Integer group identifiers preserve grouping and are local to a particular analysis. Rows refer to observations, so identical groups and identical background estimates can occur more than once.

| File | Contents |
|---|---|
| `original.npz` | Original DSSDD split, grouped by test tile, including twelve matched-box decision arrays |
| `orbit.npz` | Orbit-separated DSSDD, including seed, padding and focal-box checks |
| `hrsid.npz` | Nonoverlapping HRSID evaluation crops, grouped by parent prefix |
| `ssdd.npz` | Deduplicated SSDD evaluation images, grouped by image |
| `paired.csv` | Output of `analysis/reproduce.py` with per-tertile counts, rates, uncertainty and paired contrasts |
| `training.csv`, `training_changes.csv` | Run summaries and conditional paired differences relative to the reference seed |
| `shift_inputs.npz`, `shift_draws.csv`, `shift_summary.csv` | Rank inputs, individual placement sets and summaries described in [SHIFT.md](../analysis/SHIFT.md) |
| `rasterization.csv` | Three-run mean and sample SD of matched-box AP at 0.50 IoU and pooled pixel AP under each box-to-pixel rule |

## Additional checks

* `transitions.csv` gives 36 cells for the four window analyses. The bins use indices 1 to 3. A value of 1 in `moved` marks off-diagonal cells. Add their denominators to count reassignments.
* `orbit_boxes.npz` holds two binary hit vectors aligned to the 704 target rows of `orbit.npz`. `endpoint_comparison.csv` pairs the window and matched-box analyses on identical orbit draws. The last three columns subtract each matched-box contrast from the window contrast. The window row is its own reference.
* `orbit_ap.csv` records the two aggregate detector results. The candidate count precedes the F1 cutoff. TP, FP and FN are at the selected cutoff. Recall intervals use orbit draws and fixed thresholds. See [ORBIT_BOX.md](../engine/ORBIT_BOX.md).
* `tile_counts.npz` stores the total number of annotated ships on the parent tile for each target in the same row order. `sensitivity.csv` contains the six window comparisons and checks within single- and multiple-ship subsets. Tertiles are recomputed in each subset and bootstrap replicate.
* `boxes.npz` and `boxes.csv` contain original-split matches and estimates for all 27 fits. See [BOXES.md](../analysis/BOXES.md) for the array layout and limitations.

## Main array schema

* `group`, `background_group` and `calibration_group` align to ship, held-out background and calibration windows, respectively. Calibration group codes belong to their own namespace.
* `calibration` has raw and quotient score columns, in that order. `target_*` and `background_*` hold corresponding window maxima. Additional `cal_*` vectors are for alternative fits. For SSDD, reconstruction of the quotient threshold from saved calibration measurements differs from the original threshold by about 0.00071. All saved test decisions agree.
* `cv_ship` and `cv_sea` contain the ship-window and tile background estimates of variance divided by squared mean. `sea_n` is the number of archived background windows used before fallback. `log_ship` and `log_sea` are log-intensity variance estimates. `proxy4` is focal mean power divided by the median outside a four-pixel guard within the window, using the unexpanded exterior if fewer than 64 pixels remain. Missing ratios affect correlation analyses only.
* `cv_local` excludes the union of annotated boxes in the supplied ship window. `cv_full` uses the entire tile. `cv_blind` removes high log-intensity outliers and a four-pixel guard. `cv_grid*` uses a common shuffled grid across guard widths, separate from the archived background samples. `grid16_n` and `gridunguided_n` give accepted counts before fallback.
* `in_hit` and `out_hit` indicate any pixel exceeding the threshold inside and outside the focal box. `peak_in` refers to the global maximum irrespective of threshold. `above_out_other` counts above-threshold outside pixels in a different annotated box.
* `box_*` contains per-target matched detections at IoU 0.50 for four models with three seeds. Validation F1 set each confidence cutoff. In the paired table, the endpoint is recall for these rows. Pixel AP treats the union of annotated boxes as positive and groups tied scores. Uniform, Gaussian and linear taper conversion keep the predicted boxes fixed. The Gaussian standard deviations equal half the box width and height. Overlaps take the maximum score.

An interval is conditional on the corresponding model fit. Seed-to-seed variation and the group-bootstrap uncertainty within one fit have different interpretations.
