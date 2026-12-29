# Rebuild the orbit translation control

From the `engine` directory, use Python 3.12, NumPy and tifffile with your local DSSDD distribution. The data layout is described in [README.md](README.md). This check needs no trained weights or GPU.

~~~sh
python masks.py --data DSSDD
python masks.py --data DSSDD --scores fit-run/orbit_scores.npz
~~~

The first command uses the released scores in `../tables/orbit.npz`. The second uses a local archive from `orbit.py`. Both apply strict exceedance of the 1,018th smallest of 1,027 calibration scores. Add `--output orbit_masks.csv` to create a new aggregate CSV. No files are written by default.

The script reads the 294 holdout TIFFs and their XML annotations, checks the ordered 704 boxes across 12 orbits, and reconstructs the 64 × 64 chips. Each of 256 placements translates the clipped union of all boxes within each chip. The script checks three shifts per case by direct pixel removal. See [SHIFT.md](../analysis/SHIFT.md) for the seed, overlap convention and resampling analysis.

The comparison covers all 512 orbit rows in `../tables/shift_draws.csv`. Coverage must agree in both modes. A fresh fit can change hit decisions, so the local-score mode reports rate differences and accepts them unless `--strict` is supplied. The released-score mode always requires agreement to 1e-12.

The reference run yielded 456 hits. For CV², the tertile rate spread was 0.68511 without masking, 0.11915 with the annotated mask and 0.64255 at the median shifted placement. The displayed limits describe placement quantiles conditional on fixed decisions.
