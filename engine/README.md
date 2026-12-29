# Orbit-separated DSSDD window experiment

This is a post-hoc internal replication. It pools the original train and test tiles before grouping by satellite and absolute orbit. Orbit separation does not establish geographic independence.

## Run from this directory

Use Python 3.12 with NumPy, SciPy, PyTorch and tifffile. The validation environment used Python 3.12.10, NumPy 2.5.3, SciPy 1.18.1, PyTorch 2.5.1 and tifffile 2026.9.9. Supply the original DSSDD distribution under `DSSDD`, with `train` and `test` inside each of `originalTIF`, `annotations/HorizontalBox` and `annotations/RotatableBox`. The distribution and trained weights are separate from this source.

```sh
python orbit.py --data DSSDD --out split-check --check
python orbit.py --data DSSDD --out fit-run --fit --device cuda
python stratify.py --data DSSDD --run fit-run
python check_reference.py fit-run --strata
python orbit.py --data DSSDD --out cpu-run --checkpoint fit-run/best.pt --device cpu
```

Each output directory must be empty or new. Use `--device cpu` to fit without CUDA. A fit writes `best.pt` and `training.json`. Evaluation writes `orbit_split.json`, `orbit_summary.json` and `orbit_scores.npz`. The NPZ contains locally reconstructed box coordinates. Keep those generated files with the licensed data.

## Training sensitivity

The default training seed is 20261229. For the two additional fits and the padding sensitivity, run the following commands from this directory.

```sh
python orbit.py --data DSSDD --out fit-30 --fit --training-seed 20261230 --device cuda
python orbit.py --data DSSDD --out fit-31 --fit --training-seed 20261231 --device cuda
python orbit.py --data DSSDD --out fit-no-pad --fit --exclude-padded-fit --device cuda
python stratify.py --data DSSDD --run fit-30
python stratify.py --data DSSDD --run fit-31
python stratify.py --data DSSDD --run fit-no-pad
```

`--training-seed` controls initialization and minibatch order. The orbit split, background candidates and secondary calibration subset have fixed seeds independent of the fit. Each model calibrates its own scores. `--exclude-padded-fit` removes 24 training windows whose two channels are entirely −60 dB before fitting and computing normalization. It retains 3,481 training windows and leaves all other roles unchanged. Both options apply only to `--fit`.

Check each run with `python check_reference.py fit-30 --strata`, substituting the run name. This checks common inputs while allowing learned decisions to differ. The `fit` object in `training.json` records the training seed, retained window count and excluded filenames. The split file continues to describe all 3,505 assigned training windows.

## Reconstruction

1. Read all 1,236 TIFFs, convert zero-based channels 3 and 0 to float32 dB with a power floor of 10⁻⁶, and recover orbit identifiers from the XML. Exclude 49 tiles without identifiers from the analysis. Force orbits containing full 64 × 64 floor patches into training. Seed 20261229 selects the first minimum squared tile-fraction error among 10,000 group permutations.
2. Generate 64 × 64 background candidates on a 32-pixel grid. Exclude boxes expanded by 16 pixels, require the first power channel's 99th percentile divided by its median to be below 15, and shuffle with seed 20261223. Keep up to six windows per tile. Sampling traverses every original train tile followed by every original test tile, including those later excluded. The code checks the ordered window identifiers and role membership against `orbit_roles.json`.
3. Fit DeltaNet on background windows to a circular low-pass log-power target with cutoff 0.05 cycles per pixel. Select the lowest internal validation MSE and check centered validation gains every 20 epochs. The reference run stopped at 140 epochs with best zero-based epoch 130. The training, validation, calibration and holdout sets have 16, 4, 8 and 12 orbits and 3,505, 684, 1,027 and 1,705 background windows.
4. Score raw power (`S_a`) and power divided by the predicted texture (`S_b`) using the maximum local ratio. The reflected 39 × 39 mean includes the tested pixel. Use strict exceedance of calibration rank 1,018 of 1,027. The secondary rule draws one window per calibration tile. Each ship window is centered on a known box and shifted inside the tile at edges. A hit means an exceedance anywhere in the window. These rates measure window responses, and windows from the same tile can be dependent.

## Paired stratification

`stratify.py` rebuilds the holdout windows from the raw data, checks their order against the score archive and writes `orbit_cv.csv` and `orbit_stratification.json` inside the run directory. It needs no checkpoint. Each CSV row identifies a tile and a zero-based annotation index in XML order.

For linear power, C is the population variance divided by the squared mean. C_ship uses the 64 × 64 target window. C_bg is exp(median(log(1 + C))) − 1 over the tile's selected background windows. On four tiles with 33 targets and no eligible window, the computation uses pixels outside all boxes expanded by 16 pixels. Q divides mean intensity in the target box by median intensity outside its four-pixel expansion within the window. It uses the unexpanded exterior if fewer than 64 pixels remain.

For each C, reassign windows to tertiles with ties going upward. R is the largest minus the smallest tertile exceedance rate. ΔR subtracts R(C_bg) from R(C_ship). Both groupings use the same decisions. Recompute tertiles in each paired resample of 12 holdout orbits. The fixed-threshold interval uses 1,000 resamples. A second interval uses 2,000 independent draws of calibration and holdout orbits and refits the cutoffs each time. Both use seed 20261226 and percentile limits of 2.5% and 97.5%.

## Validation

CPU checks confirmed that the default and explicit seed 20261229 produced identical initialization and minibatch order. Seeds 20261230 and 20261231 changed both while preserving the split and normalization. The padding check recovered the exact 24 excluded filenames and the original filtered training mean and standard deviation. These checks covered preprocessing and initialization. A separate in-memory test checked checkpoint loading after a training step.

A CPU replay with the original checkpoint exactly matched all 704 ordered tile and box identities, all 3,436 raw scores, and all ship and background decisions under both rules. With pooled calibration, the raw and learned methods hit 526 and 456 of 704 ship windows and flagged 26 and 25 of 1,705 background windows. The learned cutoff was 112.24908 on CPU and 112.17314 in the reference CUDA run. A separate one-epoch CPU training check reproduced the training mean and population standard deviation exactly.

The reconstructed C_ship, C_bg and Q values matched the original 704 rows exactly. Quotient-score tertile rates were 69/235, 157/234 and 230/235 for C_ship and 150/233, 141/236 and 165/235 for C_bg. ΔR was 0.58044 with 95% intervals [0.41805, 0.71343] at a fixed cutoff and [0.19888, 0.70807] after refitting. All 12 leave-one-orbit-out estimates also matched.

`check_reference.py` verifies the ordered target identities and raw scores by SHA-256 and reports decision agreement. Use `--strata` to check the ordered feature matrix. Add `--strict` to require identical learned decisions and, with `--strata`, matching tertile rates, ΔR and both intervals. Device arithmetic and random permutations during a fresh fit can change learned results.
