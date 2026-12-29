# Matched-box recall on the original DSSDD split

Run from the release root with Python and NumPy.

~~~sh
python analysis/boxes.py
python analysis/boxes.py --output box_results.csv
~~~

The first command checks all 27 rows in `tables/boxes.csv`. The second exports per-fit results to the specified file. Both print the mean and sample standard deviation across seeds 20261226, 20261227 and 20261228 for each model.

## Inputs and scope

`tables/boxes.npz` contains only numerical arrays. The model order follows `MODELS` in the script. The final dimension of `hits` (9 × 3 × 1,203) follows the annotation order of `group`, `cv_ship` and `cv_sea` in `tables/original.npz`. Each flag indicates a matched ground-truth box at IoU ≥ 0.50 and the frozen confidence cutoff. A hit here requires box matching. A response anywhere in a target-centered window uses a different endpoint.

`AP` (9 × 3 × 2) contains archived per-run box AP50 and AP50:95. `AP_summary` (9 × 2 × 2) contains the audited mean and sample SD for each AP metric. The script verifies agreement between these records. Recomputing AP, matching, confidence selection or training requires predictions or inputs outside this package. Binary hits alone omit unmatched predictions and score rankings.

## Models and scoring

Five box-supervised U-Net variants used identical six-channel architectures and a binary cross-entropy plus Dice loss against box unions. Checkpoints maximized validation small-box pixel AP. L2 used normalized clipped log intensity, log texture quotient, its log local-mean ratio, and three broadcast tile statistics (log median intensity, log(1 + CV²), spectral bandwidth).

| Variant | Change from L2 |
| --- | --- |
| A_no_theta | Zero all three tile statistics |
| A_no_quotient | Replace both quotient-derived maps by globally adjusted log intensity and the log local-mean ratio of raw intensity |
| A_no_cfar | Zero the local-mean ratio channel |
| L1 | Apply both A_no_theta and A_no_quotient |

The 39 × 39 reflected mean includes the center pixel. Validation AP50:95 selected 0.7 from 0.3 to 0.7 in steps of 0.1 for all 15 U-Net fits. Eight-connected components of at least four pixels produced boxes scored by mean probability. L0 had only pixel scores and was excluded. YOLOv8n, YOLOv8s, YOLO11n and YOLO11s were trained from scratch for 60 epochs on 256 × 256 pseudo-color inputs.

The common evaluator retained at most 100 predictions per tile. Each prediction, in descending confidence order, matched the available annotation with largest qualifying IoU. Recall used the highest cutoff maximizing validation F1 at IoU 0.50. AP used the precision envelope at 101 recall levels. AP50:95 averages ten IoU thresholds in steps of 0.05.

## Paired analysis and limits

R is the maximum minus minimum recall across feature tertiles. Boundary ties enter the higher tertile. Delta R subtracts the background-based range from the target-window range. Each of 1,000 paired replicates resamples 380 test tiles with replacement, carries along every annotation, and recomputes both partitions. The 2.5th and 97.5th percentiles condition on each fit and cutoff. The printed seed SD measures variation across fits.

This exploratory comparison used 770 training, 86 validation and 380 test tiles. Checkpoint and threshold selection reused validation data. Background fitting upstream of the U-Net features included windows from 74 validation tiles. Training and test tiles shared 40 mapped orbits and 524 identical aligned 64 × 64 blocks. Tile resampling cannot remove these dependencies. Interpret the contrasts within this split only.
