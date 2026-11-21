"""Consistency checks on the Figure 6 dots that need no generator, plus a seed scan.

Reads <name>.csv (extract_figure_points.py) and table6.csv (Table 6 of the article, transcribed from the
article XML). Check 5 also reads the box rectangles from sources/10.3390--s26206488.pdf if it is present.
Run:  python checks.py
"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DOTS = list(csv.DictReader(open(HERE / "Sensors-2026-PMC13709099-10.3390--s26206488-ablation-roc-auc-dots.csv", encoding="utf-8")))
T6 = list(csv.DictReader(open(HERE / "table6.csv", encoding="utf-8")))
PDF = HERE / "sources" / "10.3390--s26206488.pdf"
T975_DF4, T975_DF14 = 2.776, 2.145
box = lambda k: np.array([float(r["ROC-AUC"]) for r in DOTS if int(r["box"]) == k + 1])
mean_t = [float(r["ROC-AUC"]) for r in T6]
ci_t = [float(r["ROC-AUC CI"]) for r in T6]

print("1. Dots per box (the Table 6 caption says 'five independent runs'; the Methods say the same)")
print("   ", [len(box(k)) for k in range(9)], "dots in the nine boxes, total", len(DOTS))

print("\n2. Sample mean of the dots of each box against the Table 6 ROC-AUC mean")
d = [box(k).mean() - mean_t[k] for k in range(9)]
for k in range(9):
    print(f"    {T6[k]['Configuration']:<38} dots {box(k).mean():.7f}  Table 6 {mean_t[k]:.3f}  diff {d[k]:+.1e}")
print(f"    largest |difference| {max(map(abs, d)):.1e} (the PDF's coordinate resolution is about 1e-8)")

print("\n3. Sample SD of the dots against the Table 6 half-width of the 95% CI")
print("    CI recomputed from the dots as t(0.975, df=4) * SD / sqrt(5), the interval of a mean of five runs:")
for k in range(9):
    sd = box(k).std(ddof=1)
    ci4 = T975_DF4 * sd / np.sqrt(5)
    ci14 = T975_DF14 * sd / np.sqrt(15)
    print(f"    {T6[k]['Configuration']:<38} SD {sd:.6f}  SD/CI {sd / ci_t[k]:.5f}  "
          f"CI(n=5) {ci4:.6f}  Table 6 {ci_t[k]:.3f}  CI(n=15) {ci14:.4f}")
print(f"    sqrt(5)/2.776 = {np.sqrt(5) / 2.776:.5f}: SD/CI is this constant in every box;")
print("    with t(0.975, df=14) and n = 15 (the number of dots) the interval would be 0.0018-0.0027.")

print("\n4. Seed scan: correlation of each box's dots with the first 15 standard-normal draws of")
print("    default_rng(seed), seeds 0-2999, and of the x positions with 135 uniform draws")
for k in range(9):
    v = box(k)
    r = np.array([abs(np.corrcoef(np.random.default_rng(s).standard_normal(15), v)[0, 1]) for s in range(3000)])
    print(f"    box {k + 1}: seeds with |r| > 0.9: {[int(s) for s in np.nonzero(r > 0.9)[0]]}   (seed 100+{k}: r = {r[100 + k]:.9f})")
xp = np.array([float(r["x_position"]) for r in DOTS]) - np.repeat(np.arange(9), 15)
r = np.array([abs(np.corrcoef(np.random.default_rng(s).uniform(size=135), xp)[0, 1]) for s in range(3000)])
print(f"    x positions: seeds with |r| > 0.9: {[int(s) for s in np.nonzero(r > 0.9)[0]]}   (seed 2026: r = {r[2026]:.9f})")
print(f"    sideways offsets lie in [{xp.min():.4f}, {xp.max():.4f}] (generated as uniform(-0.15, 0.15))")

print("\n5. Box rectangles of the figure against the quartiles of the dots (matplotlib boxplot default)")
try:
    import fitz
except ImportError:
    fitz = None
if fitz is None or not PDF.exists():
    print("    skipped (needs PyMuPDF and sources/10.3390--s26206488.pdf)")
else:
    page = fitz.open(str(PDF))[24]
    axes = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
    ty = np.array([float(a["tick_pt"]) for a in axes if a["axis"] == "y"])
    tv = np.array([float(a["tick_label"]) for a in axes if a["axis"] == "y"])
    sl, ic = np.polyfit(ty, tv, 1)
    rects = sorted((dr["rect"] for dr in page.get_drawings(extended=True)
                    if dr.get("type") == "f" and [i[0] for i in dr["items"]] == ["l"] * 4 and abs(dr["rect"].width - 21.4) < 0.1),
                   key=lambda r: r.x0)
    worst = 0.0
    for k, rc in enumerate(rects):
        q1, q3 = np.percentile(box(k), [25, 75])
        top, bottom = ic + sl * rc.y0, ic + sl * rc.y1
        worst = max(worst, abs(q3 - top), abs(q1 - bottom))
    print(f"    {len(rects)} boxes: largest |rectangle edge - quartile of the dots| = {worst:.1e} ROC-AUC")
