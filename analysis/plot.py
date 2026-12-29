"""Plot the numerical profiles and the mask control, without redistributing SAR imagery."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False})
tables = Path(__file__).resolve().parents[1] / "tables"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--paired", type=Path, default=tables / "paired.csv")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(exist_ok=True, parents=True)
with args.paired.open(encoding="utf8") as source:
    rows = [r for r in csv.DictReader(source) if r["score"] == "quotient" and float(r["alpha"]) == .01]
with (tables / "shift_summary.csv").open(encoding="utf8") as source:
    controls = list(csv.DictReader(source))
fig, axes = plt.subplots(1, 4, figsize=(7.15, 2.05), sharey=True)
for ax, row, label in zip(axes, rows, ["DSSDD original", "DSSDD orbit", "HRSID", "SSDD dedup."]):
    ax.set_title(label, fontsize=8.5)
    ax.axhline(float(row["hits"]) / float(row["n"]), color="#405566", linestyle="--", lw=.8)
    ax.grid(axis="y", color="#d7dfe5", lw=.5)
    for var, color, offset, marker, name in [("ship", "#BF4F08", -.06, "s", "Ship window"),
                                             ("bg", "#006FA9", .06, "o", "Tile background")]:
        pts, lo, hi = [np.array([float(row[f"{var}_{part}{s}"]) for part in ("low", "mid", "high")])
                       for s in ("", "_lo", "_hi")]
        ax.errorbar(np.arange(3) + offset, pts, yerr=[pts-lo, hi-pts], color=color, marker=marker,
                    ms=4, linewidth=1.1, capsize=2, label=name)
    ax.set_xticks([0, 1, 2], ["Low", "Mid", "High"])
    ax.set(xlim=(-.4, 2.4), ylim=(-.035, 1.035), yticks=np.arange(5)/4)
axes[0].set_ylabel("Exceedance rate")
fig.subplots_adjust(left=.09, right=.99, bottom=.32, top=.86, wspace=.17)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
fig.savefig(args.output / "profiles.pdf")
fig, ax = plt.subplots(figsize=(6, 2.25))
for j, row in enumerate(controls):
    y = 3-j
    v = float(row["R_shift_median"])
    err = [[v-float(row["R_shift_q025"])], [float(row["R_shift_q975"])-v]]
    ax.errorbar(v, y, xerr=err, capsize=3, marker="s", color="#BF4F08", label="Shifted" if not j else None)
    ax.scatter(float(row["R_real"]), y-.13, color="#006FA9", s=24, marker="D", label="Annotated" if not j else None)
    ax.scatter(float(row["R_ship"]), y+.13, color="#142737", s=28, marker="o", label="Unmasked" if not j else None)
names = {"frozen": "Original", "orbit": "Orbit", "CV2": "CV²", "Var_log_z": "Var(log z)"}
ax.set_yticks([3, 2, 1, 0], [names[r["dataset"]] + " / " + names[r["feature"]] for r in controls])
ax.set(ylim=(-.5, 3.5), xlim=(0, .8), xlabel="Rate range across tertiles")
ax.grid(axis="x", color="#d7dfe5", lw=.5)
ax.legend(loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig(args.output / "placements.pdf")
