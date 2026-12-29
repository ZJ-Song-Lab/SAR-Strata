# Matched-box recall on held-out DSSDD orbits

This experiment asks whether changing the texture grouping also changes the range of one-to-one matched-box recall. Each model is fitted once. The same 704 annotated ships enter both groupings. The supervised detector processes full tiles and receives no test boxes as inputs. The annotations define the evaluation matches and the texture strata.

## Run from the engine directory

Use the original DSSDD distribution as described in [the reconstruction guide](README.md). The directory named DSSDD below contains originalTIF, annotations/HorizontalBox and annotations/RotatableBox. The script imports corpus.py and stratify.py from this directory and checks the split against orbit_roles.json. No previous window fit is needed.

Install PyTorch and torchvision for the intended device. The reference environment used Python 3.12.10, PyTorch 2.5.1 with CUDA 12.1, torchvision 0.20.1, NumPy 2.5.3, SciPy 1.18.1, tifffile 2026.9.9, OpenCV 5.0.0.93 and Ultralytics 8.4.189. The detector experiment adds dependencies beyond those for numerical reproduction. After installing PyTorch and torchvision, install the remaining dependencies with

~~~sh
python -m pip install numpy scipy tifffile opencv-python ultralytics==8.4.189
~~~

The script uses the installed architecture definitions offline. The optional export check needs NumPy, SciPy, tifffile and OpenCV and writes no model. Use a new or empty output directory for each check or training run.

~~~sh
python orbit_box.py check --model yolo11n --data DSSDD --out box-check
~~~

Run each command from this same directory. The two model runs have separate output directories. The default device for training and inference is CUDA. For CPU execution append --device cpu to train and evaluate. The verify command replays matching and stratification on CPU from saved predictions and checks the local files. It does not run the network again.

~~~sh
python orbit_box.py train --model yolo11n --data DSSDD --out box-11
python orbit_box.py evaluate --model yolo11n --data DSSDD --out box-11
python orbit_box.py verify --model yolo11n --data DSSDD --out box-11
python orbit_box.py train --model yolo26n --data DSSDD --out box-26
python orbit_box.py evaluate --model yolo26n --data DSSDD --out box-26
python orbit_box.py verify --model yolo26n --data DSSDD --out box-26
~~~

The evaluation step writes predictions_val.json, validation.json, predictions_test.json, hits.csv and metrics.json. The two prediction files retain the candidate boxes and confidence scores used for matching. Each hit row uses a tile key and a zero-based annotation index in XML order. A blank score denotes no match at the inference confidence floor. A matched score below the validation cutoff counts as a miss. Keep the run directories with the licensed source data. They contain image exports, annotations, predictions, local paths and checkpoints.

## Design and settings

The original splits were pooled for the grouped internal replication. Training used 592 tiles with 1,609 boxes from 16 orbits. Validation used 120 tiles with 365 boxes from four other orbits. Evaluation used 294 tiles with 704 boxes from 12 further orbits. The 181 calibration tiles for the window experiment were omitted from detector training, validation and testing. The initial reconstruction still scans the full dataset to recover the same background sample identifiers.

The RGB channels are the two diagonal intensities in dB and their arithmetic mean in dB, in the order C22, C11 and mean. The shared clipping limits are the 0.2 and 99.8 percentiles of both channels sampled from every fourth sorted training tile and every fourth pixel along each axis. This used 1,212,416 values from 148 fitting tiles. The limits were −60.0 and −0.7716668 dB. We scaled clipped values to 8-bit PNG. Both grouping variables were computed separately from reconstructed radar power.

Both models used seed 20261229, random initialization, 60 epochs, 256-pixel inputs, batches of 16, four loader workers, deterministic settings and full precision. Ultralytics selected best.pt by its default validation fitness. We then selected a confidence threshold separately for each detector by maximizing validation F1 at IoU 0.50, preferring the highest threshold in a tie. We froze that threshold before evaluating the test predictions.

**YOLO26n has two inference branches.** In Ultralytics 8.4.189, training-time checkpoint selection used the default validator with nms unset, which uses the one-to-many branch. For the subsequent validation F1 sweep and test evaluation, the script explicitly selects the one-to-one branch with nms=False and checks that the backend reports end-to-end mode. These predictions receive no IoU suppression. YOLO11n uses its usual suppression at IoU 0.70. Both retain up to 100 candidates per tile above a confidence floor of 0.001. The reported AP and recall use these final predictions.

The single-class evaluator orders candidates by confidence and breaks ties by box coordinates. At each IoU threshold it greedily pairs each candidate with the available annotation of highest IoU. Equal confidence scores enter the precision–recall curve together. AP uses the precision envelope at 101 recall values. AP50–95 averages ten IoU cutoffs from 0.50 to 0.95 in steps of 0.05. Recall50 counts matches at IoU at least 0.50 and confidence at least the validation threshold. The toolkit's training-time validation metrics can differ from these results.

## Reference results

| Model | Cutoff | TP / FP / FN | AP50 | AP50–95 | Recall50 | R ship | R background | ΔR and 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 0.371240 | 618 / 54 / 86 | .914 | .509 | .878 | .140 | .200 | −.059 [−.184, .029] |
| YOLO26n | 0.302032 | 549 / 85 / 155 | .863 | .481 | .780 | .170 | .281 | −.111 [−.291, .009] |

R is the maximum minus minimum recall across the three texture groups. ΔR subtracts the background-based R from the ship-window R using unrounded rates. The paired bootstrap redraws 12 orbits with replacement 1,000 times using seed 20261226. Each draw retains the paired match decisions and recalculates both sets of tertile boundaries. The reported limits are the 2.5th and 97.5th percentiles, conditional on the fit and validation cutoff.

Both intervals include zero. These two runs give no clear evidence of a reduction in matched-box recall spread. They cannot establish a detector ranking or estimate variability over training seeds. The two checkpoints, input identifiers, candidate predictions, hit rows and reported metrics were checked locally. CPU replay reproduced both estimates and intervals. A fresh fit may differ across devices or library versions.
