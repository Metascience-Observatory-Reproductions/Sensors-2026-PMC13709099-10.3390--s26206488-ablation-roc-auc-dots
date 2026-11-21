"""Read the plotted dots of Figure 6 (page 25) out of the article PDF and convert them to ROC-AUC units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as sources/10.3390--s26206488.pdf
(open access, not redistributed with this repository). Writes

  axes.csv        the y-axis tick marks and the x-axis tick marks (PDF coordinate in pt and tick label)
  <name>.csv      one row per plotted dot: box, configuration, dot number (drawing order within the box),
                  PDF x and y coordinates (pt), the ROC-AUC read off the y axis and the x position in axis
                  units (the nine boxes sit at 0, 1, ..., 8)

Every dot of the figure is a filled circle (eight Bezier curves, 3.2 pt wide); its centre is the centre of
its bounding box. The y axis is calibrated from its eight tick marks (short horizontal line next to a
numeric label): value = a + b * y_pt, fitted by least squares (the largest tick residual is printed).
The boxes are the nine x-axis tick marks (0, 1, ..., 8, spaced 38.84 pt); a dot belongs to the nearest one.

Run:  python extract_figure_points.py
"""
import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26206488.pdf"
OUT = HERE / "Sensors-2026-PMC13709099-10.3390--s26206488-ablation-roc-auc-dots.csv"
AXES = HERE / "axes.csv"
PAGE = 25
CONFIGS = ["Base", "Base + CIR", "Base + CCA", "Base + USW", "Base + CIR + CCA", "Base + CIR + USW",
           "Base + CCA + USW", "w/o Weight Stab.", "Full Model"]   # x tick labels of Figure 6, left to right


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    words = page.get_text("words")
    dots, yt, xt = [], [], []
    order = 0
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group"):
            continue
        order += 1
        r, ops = d["rect"], [it[0] for it in d["items"]]
        if d.get("type") == "f" and ops == ["c"] * 8 and abs(r.width - 3.2) < 0.1 and abs(r.width - r.height) < 0.05:
            dots.append({"order": order, "x": (r.x0 + r.x1) / 2, "y": (r.y0 + r.y1) / 2})
        elif d.get("type") == "fs" and ops == ["l"] and r.height == 0 and abs(r.width - 1.9) < 0.1:
            yt.append((r.x0, r.y0))
        elif d.get("type") == "fs" and ops == ["l"] and r.width == 0 and abs(r.height - 1.9) < 0.1:
            xt.append(r.x0)
    ticks = []
    for x, y in yt:
        lab = [w[4] for w in words if abs((w[1] + w[3]) / 2 - y) < 4 and x - 30 < w[2] < x + 1
               and re.fullmatch(r"\d+\.\d+", w[4])]
        ticks.append((y, float(lab[0])))
    ty, tv = np.array([t[0] for t in ticks]), np.array([t[1] for t in ticks])
    b, a = np.polyfit(ty, tv, 1)
    print(f"{len(ticks)} y ticks: value = {a:.6f} + {b:.8f} * y_pt, largest tick residual {np.abs(a + b * ty - tv).max():.2e}")
    xt = sorted(xt)
    assert len(xt) == len(CONFIGS), len(xt)
    unit = float(np.mean(np.diff(xt)))   # pt per x-axis unit
    rows = []
    for d in dots:
        d["box"] = int(np.argmin([abs(d["x"] - t) for t in xt]))
    for k in range(len(CONFIGS)):
        ds = sorted((d for d in dots if d["box"] == k), key=lambda d: d["order"])
        for i, d in enumerate(ds, 1):
            rows.append({"box": k + 1, "configuration": CONFIGS[k], "dot": i, "draw_order": d["order"],
                         "x_pt": f"{d['x']:.4f}", "y_pt": f"{d['y']:.4f}", "ROC-AUC": f"{a + b * d["y"]:.8f}",
                         "x_position": f"{(d['x'] - xt[0]) / unit:.7f}"})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["figure", "page", "axis", "tick_pt", "tick_label"])
        for y, v in ticks:
            w.writerow(["Figure 6", PAGE, "y", f"{y:.4f}", f"{v:g}"])
        for t, c in zip(xt, CONFIGS):
            w.writerow(["Figure 6", PAGE, "x", f"{t:.4f}", c])
    counts = [sum(r["box"] == k + 1 for r in rows) for k in range(len(CONFIGS))]
    print(f"wrote {OUT.name}: {len(rows)} dots; dots per box {counts}; wrote {AXES.name}")


if __name__ == "__main__":
    main()
