# Area-preserving mask translations on DSSDD

This post hoc control asks whether the position of the omitted pixels affects the spread of hit fractions across feature tertiles. Each case is a labeled target window. Its binary decision stays fixed while the pixels used to estimate the stratification feature change.

## Run the analysis

Use Python with NumPy 1.22 or newer. The verification run used Python 3.12 and NumPy 2.5.3. From the release root, run

~~~sh
python analysis/translated.py
~~~

The command recomputes the statistics on CPU, checks four summary rows and 1,024 placement rows against the supplied CSV files, and exits with an error if a numerical difference exceeds 1e-12. It leaves the inputs unchanged.

To recalculate from the NPZ alone and save all tables to a separate directory, run

~~~sh
python analysis/translated.py --output shift_results
~~~

The second command writes `shift_summary.csv`, `shift_draws.csv`, and `shift_joint.csv`. The last contains 8,192 paired resamples across the two splits and two features. The command replaces files of the same names in the selected output directory.

## Numerical inputs

The script reads `tables/shift_inputs.npz` with pickle disabled. It needs no other study tables for recalculation. The two splits have separate anonymous row orders and group codes.

| Prefix | Windows | Resampling unit | Groups |
| --- | ---: | --- | ---: |
| `frozen` | 1,203 | Image tile | 380 |
| `orbit` | 704 | Satellite and absolute orbit | 12 |

For each prefix the archive contains four arrays. The case dimension is aligned within a split.

| Suffix | Shape | Meaning |
| --- | --- | --- |
| `_hits` | N | One if the whole-window maximum strictly exceeded the fixed calibration threshold |
| `_groups` | N | Anonymous integer cluster membership |
| `_ranks` | 2 × 258 × N | Dense integer ranks within each feature and mask condition, with equal values sharing a rank |
| `_coverage` | 3 × 256 | Precomputed mean fractions of the box union and focal box removed, then the fraction of windows with any union overlap |

The two feature rows are population variance divided by squared mean intensity (CV²) and population variance of log intensity. The 258 conditions are the unmasked chip, the annotated mask, and 256 shifted masks in draw order. Ranks preserve all order and tie information needed here. Absolute feature scales and pixel values are unavailable.

## How the placement sets were generated

Each 64 × 64 chip was centered on a focal box with the chip origin constrained to stay in the tile. The mask was the union of all annotated boxes clipped to this chip, without a buffer. Each case retained at least 64 pixels. The translated masks move this same union on a torus and preserve its area. Wrapping can split a region across edges, and a translated mask can still remove part of the target. No draw was discarded for overlap.

For each unique case the original analysis initialized a NumPy generator with 20261226 plus the CRC32 of its internal tile and box key. It drew 256 uniform integers from 1 through 4,095 with replacement. The quotient and remainder on division by 64 give the vertical and horizontal offsets. Each placement set contains one draw per case. The 189 cases shared by the splits used the same placements. The splits therefore provide related comparisons.

The original pipeline used circular cross-correlation to compute retained sums and sums of squares. Direct pixel calculations verified 5,155 shifted cases with maximum relative discrepancy below 5.3 × 10⁻¹¹. One potentially unstable computation was replaced by a direct calculation. These image-level checks describe the preparation of the released inputs.

## Statistics and interpretation

For each feature and mask condition, compute the one-third and two-thirds quantiles using linear interpolation. Values at a boundary enter the higher group. Let R be the largest minus the smallest hit fraction among the three groups. The principal paired contrast is R for a shifted mask minus R for the annotated mask. A positive value indicates a smaller spread after omitting the annotated pixels.

`shift_draws.csv` contains one row per split, feature, and placement set. The 2.5th and 97.5th percentiles of shifted R in `shift_summary.csv` describe variation in placement for the fixed windows. The 256 draws do not increase the number of observed targets. The count at or below the annotated value is descriptive and has no randomization-test interpretation.

For the joint distribution, each placement set is paired with eight whole-cluster resamples. The schedule uses seed 20261227. Cluster sampling uses seed 20261226. Each resample draws the original number of groups with replacement, carries along every window of each sampled group, and recomputes both tertile partitions on the same rows. Duplicate copies retain the same placement. The `joint_shift_minus_real` quantiles summarize 2,048 paired differences per split and feature. They include placement and cluster variation conditional on the fixed decisions. The orbit split has only 12 clusters, and tiles in the original split can share acquisitions.

## Reproduction boundary

The package reproduces the rank-based spreads, placement contrasts, and joint resampling distributions. Coverage is supplied as aggregated metadata. Recreating masks, recomputing the numerical features, checking pixel overlap, fitting the detector, and calibrating its threshold require sources outside this analysis. The archive omits images, coordinates, source keys, model parameters, and any mapping between split-specific row orders.

During preparation, all 1,024 placement rows and 8,192 joint resampling rows matched the corresponding fields computed from the original continuous features. Only numerical ranks, group memberships, fixed decisions, and aggregate coverage enter the released calculation.
