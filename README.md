# SAR-Strata

Reproduction materials for an analysis of target contamination in clutter-stratified SAR ship detection.

A fixed detector gives a score for each annotated ship window. We compare two assignments of those same decisions to low, middle and high texture groups. The first uses the squared coefficient of variation of intensity in the ship window. The second uses background windows from the same tile. R is the highest minus the lowest exceedance rate across the three groups. ΔR is R for the ship-window grouping minus R for the background grouping.

## Quick numerical reproduction

The first two analyses need only Python and NumPy. Tested with Python 3.12.10 and NumPy 2.5.3. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python analysis/reproduce.py --output results.csv
python analysis/translated.py
python analysis/translated.py --output shift_results
```

To draw the numerical panels, install Matplotlib and run

```sh
python -m pip install matplotlib
python analysis/plot.py --paired results.csv --output plots
```

The plots use the recalculated profiles and the verified control summary. Error bars on profiles are pointwise group-bootstrap intervals. Whiskers for the translated masks show variability across placement sets at fixed windows.

## Reference results

| Evaluation | Ship exceedances | Background exceedances | R ship | R background | ΔR and 95% interval |
|---|---:|---:|---:|---:|---:|
| DSSDD original | 768/1203 | 17/2166 | .728 | .076 | .652 [.520, .732] |
| DSSDD held-out orbits | 456/704 | 25/1705 | .685 | .105 | .580 [.418, .713] |
| HRSID | 499/2505 | 39/5514 | .290 | .173 | .117 [.006, .193] |
| SSDD deduplicated | 94/533 | 14/1212 | .466 | .525 | −.059 [−.111, .007] |

Rates use a strict exceedance anywhere in a 64 × 64 window. For the calibration sample of size n, sort the scores in increasing order and use one-based rank ceil((n+1)(1−α)), with α = 0.01. The threshold is infinite if this rank exceeds n. The observed background rate can differ from α. Window-level responses, pixel AP and matched-object recall measure different endpoints.

For the paired bootstrap, sample whole groups with replacement and repeat every member of a sampled group together. Recompute both sets of tertiles in each of 1,000 draws, assigning boundary ties upward. The table conditions on the fitted score and threshold. Independently resampling calibration and evaluation orbits and refitting the threshold in 2,000 draws gives [.199, .708] for the grouped DSSDD contrast. All intervals are exploratory and pointwise.

## From original SAR imagery

The [DSSDD engine](engine/README.md) reconstructs the grouped orbit experiment from locally supplied TIFFs and XML. It includes role construction, window selection, raw and learned score generation, training, calibration, and paired stratification. It supports training seeds 20261229, 20261230 and 20261231 and an additional sensitivity fit excluding fully padded windows. The three seed-specific reductions are .580, .563 and .614. Only the first run is the primary fit. Device arithmetic can affect a new fit.

The [translation analysis](analysis/SHIFT.md) reconstructs all 1,024 placement rows and 8,192 joint resampling draws from anonymized ranks. To check the 512 grouped-placement rows [directly against locally supplied images](engine/MASKS.md), install tifffile and run `python engine/masks.py --data DSSDD --strict`. For the 704 grouped windows the annotated-mask range is .119, and random translations give a median of .643 across 256 placement sets.

## Data and scope

Obtain imagery under the terms of the dataset providers. The dataset publications describe [DSSDD](https://doi.org/10.3390/s21248478), [HRSID](https://doi.org/10.1109/ACCESS.2020.3005861) and [SSDD](https://doi.org/10.3390/rs13183690). This repository distributes code, split identifiers and numerical measurements. It omits SAR images, original annotations and model checkpoints.

* The original DSSDD training and test tiles share exact image patches. The grouped experiment reallocates the previously available pool by satellite and absolute orbit. It holds out 12 orbits. Geographic independence remains unverified.
* HRSID uses 27 calibration and 109 evaluation filename prefixes after crop filtering. Prefixes are proxies for parent acquisitions. The SSDD export excludes 46 re-encodings and seven evaluation images also seen in calibration. Its original calibration set contains repeated images. JPEG intensities are display-derived proxies.
* For both external products, the original DSSDD network used calibration-based normalization. The numerical release reproduces stratification from the archived measurements. Raw-image reconstruction in this repository covers the grouped DSSDD experiment. External preprocessing, training the box detectors, and full raster AP computation require additional source data and pipelines.
* The original and grouped DSSDD analyses share targets. Repeating a mask translation or training seed supplies a sensitivity check, without adding independent scenes. These results cannot establish sea-state robustness.

See the [table guide](tables/README.md) for the inputs and endpoint definitions.
