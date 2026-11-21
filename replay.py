"""Regenerate the plotted dots of Figure 6 (page 25) and compare them with the dots read from the PDF.

NumPy only. Two recipes, both run here:

  ROC-AUC (y axis): for box k = 0..8 (seed 100 + k), 15 standard-normal draws z (PCG64, default_rng),
      z <- (z - mean(z)) / std(z, ddof=1)                 # sample mean 0, sample SD 1
      ROC-AUC = mean_k + ci_k * sqrt(5) / 2.776 * z      # mean_k, ci_k = Table 6, ROC-AUC column
  x position (sideways jitter): one generator, seed 2026, 135 uniform draws taken in order
      x = k + uniform(-0.15, 0.15)

`<name>.csv` (written by extract_figure_points.py) holds the dots read from the article PDF.
Writes compare.csv (published, generated, diff for both coordinates) and exits non-zero unless every
dot is reproduced: ROC-AUC within 1e-7 and x within 5e-6 axis units. The PDF stores coordinates as 32-bit
floats (about 3e-5 pt near y = 500, i.e. 1e-8 ROC-AUC), and a dot is 3.2 pt (0.0012 ROC-AUC) wide.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DOTS = HERE / "Sensors-2026-PMC13709099-10.3390--s26206488-ablation-roc-auc-dots.csv"
TOL_Y, TOL_X = 1e-7, 5e-6

# Table 6, ROC-AUC column: mean and 95% CI half-width of the nine configurations (box order of Figure 6)
MEAN = [0.862, 0.879, 0.875, 0.872, 0.892, 0.895, 0.889, 0.901, 0.909]
CI = [0.006, 0.005, 0.005, 0.006, 0.005, 0.004, 0.005, 0.006, 0.004]
N_DOTS = 15

y_gen = []
for k in range(9):
    z = np.random.default_rng(100 + k).standard_normal(N_DOTS)
    z = (z - z.mean()) / z.std(ddof=1)
    y_gen.append(MEAN[k] + CI[k] * np.sqrt(5) / 2.776 * z)
x_gen = np.repeat(np.arange(9), N_DOTS) + np.random.default_rng(2026).uniform(-0.15, 0.15, 9 * N_DOTS)

rows = list(csv.DictReader(open(DOTS, encoding="utf-8")))
out, ok_y, ok_x, worst_y, worst_x = [], 0, 0, 0.0, 0.0
for r in rows:
    k, i = int(r["box"]) - 1, int(r["dot"]) - 1
    py, px = float(r["ROC-AUC"]), float(r["x_position"])
    gy, gx = float(y_gen[k][i]), float(x_gen[k * N_DOTS + i])
    dy, dx = py - gy, px - gx
    ok_y += abs(dy) <= TOL_Y
    ok_x += abs(dx) <= TOL_X
    worst_y, worst_x = max(worst_y, abs(dy)), max(worst_x, abs(dx))
    out.append({"box": r["box"], "configuration": r["configuration"], "dot": r["dot"],
                "stream_position_y": i, "stream_position_x": k * N_DOTS + i,
                "ROC-AUC_published": r["ROC-AUC"], "ROC-AUC_generated": repr(gy), "ROC-AUC_diff": f"{dy:.2e}",
                "x_position_published": r["x_position"], "x_position_generated": repr(gx),
                "x_position_diff": f"{dx:.2e}"})
with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)
n = len(rows)
print(f"ROC-AUC: {ok_y} of {n} dots reproduced (largest |published - generated| {worst_y:.2e})")
print(f"x position: {ok_x} of {n} dots reproduced (largest |published - generated| {worst_x:.2e})")
print(f"\n{ok_y + ok_x} of {2 * n} dot coordinates reproduced ({ok_y} of {n} ROC-AUC values, {ok_x} of {n} x positions).")
sys.exit(0 if ok_y == n and ok_x == n else 1)
