"""Overlay the generated values on Figure 6 (page 25) of the article PDF.

Left: the figure as published. Right: the same figure with
  - a red ring around every dot that replay.py reproduces,
  - a black + at the generated position (x from the seed-2026 uniform stream, ROC-AUC from the seeded
    normal draws), converted to PDF points with the axis calibration of extract_figure_points.py,
  - a grey ring around every dot that is not reproduced (none),
  - above each box: its seed and the constants of its recipe.
Writes overlays/figure_6_overlay.png and overlays/figure_6_zoom_base.png.
Needs PyMuPDF, NumPy and matplotlib. Run replay.py first: it writes compare.csv.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26206488.pdf"
DOTS = HERE / "Sensors-2026-PMC13709099-10.3390--s26206488-ablation-roc-auc-dots.csv"
OUT = HERE / "overlays"
ZOOM = 6  # render scale (pixels per pt)
TOL_Y, TOL_X = 1e-7, 5e-6   # as in replay.py
MEAN = [0.862, 0.879, 0.875, 0.872, 0.892, 0.895, 0.889, 0.901, 0.909]
CI = [0.006, 0.005, 0.005, 0.006, 0.005, 0.004, 0.005, 0.006, 0.004]


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def main():
    OUT.mkdir(exist_ok=True)
    axes_rows = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
    ty = np.array([float(a["tick_pt"]) for a in axes_rows if a["axis"] == "y"])
    tv = np.array([float(a["tick_label"]) for a in axes_rows if a["axis"] == "y"])
    tx = np.array([float(a["tick_pt"]) for a in axes_rows if a["axis"] == "x"])
    sy, iy = np.polyfit(tv, ty, 1)          # y_pt = iy + sy * value
    ux = float(np.mean(np.diff(tx)))        # pt per x-axis unit
    cmp_ = {(r["box"], r["dot"]): r for r in csv.DictReader(open(HERE / "compare.csv", encoding="utf-8"))}
    d = []
    for r in csv.DictReader(open(DOTS, encoding="utf-8")):
        c = cmp_[(r["box"], r["dot"])]
        ok = abs(float(c["ROC-AUC_diff"])) <= TOL_Y and abs(float(c["x_position_diff"])) <= TOL_X
        d.append({"box": int(r["box"]), "x": float(r["x_pt"]), "y": float(r["y_pt"]), "ok": ok,
                  "xg": tx[0] + ux * float(c["x_position_generated"]),
                  "yg": iy + sy * float(c["ROC-AUC_generated"]),
                  "dy": abs(float(c["ROC-AUC_diff"])), "dx": abs(float(c["x_position_diff"]))})
    doc = fitz.open(str(PDF))
    page = doc[24]
    # crop: the plot area with its y-axis labels, x-axis labels and the caption-free margin
    clip = fitz.Rect(205 - 40, 333.9 - 12, 547.5 + 14, 516.6 + 47)
    img = render(page, clip)
    ext = [clip.x0, clip.x1, clip.y1, clip.y0]
    good, bad = [r for r in d if r["ok"]], [r for r in d if not r["ok"]]
    w_in = 7.0 * clip.width / clip.height
    fig, axs = plt.subplots(1, 2, figsize=(2 * w_in * 0.9 + 0.3, 7.0 * 0.9 + 0.9), dpi=170)
    for ax in axs:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axs[0].set_title("Figure 6 as published", fontsize=10)
    axs[1].set_title(f"Figure 6: {len(good)} of {len(d)} dots reproduced by NumPy default_rng (seeds 100-108, 2026)",
                     fontsize=9)
    ax = axs[1]
    if bad:
        ax.scatter([r["x"] for r in bad], [r["y"] for r in bad], s=30, facecolors="none", edgecolors="0.55", linewidths=0.8)
    ax.scatter([r["x"] for r in good], [r["y"] for r in good], s=34, facecolors="none", edgecolors="#d62728", linewidths=0.9)
    ax.scatter([r["xg"] for r in d], [r["yg"] for r in d], s=14, marker="+", color="black", linewidths=0.7)
    for k in range(9):
        lab = f"seed {100 + k}, draws 0-14\n{MEAN[k]:.3f} + {CI[k] * np.sqrt(5) / 2.776:.5f} z"
        ax.annotate(lab, (tx[k], iy + sy * 0.9195 + (0 if k % 2 == 0 else 15)), ha="center", va="top",
                    fontsize=4.2, color="#d62728",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#d62728", lw=0.3, alpha=0.9))
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec="#d62728", label="published dot, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated position"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced (none)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.text(0.5, 0.045, "x position: seed 2026, 135 uniform draws in order, k + uniform(-0.15, 0.15); "
             f"largest |published - generated|: {max(r['dy'] for r in d):.1e} ROC-AUC, {max(r['dx'] for r in d):.1e} x units",
             ha="center", fontsize=7, color="0.3")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.1, wspace=0.03)
    fig.savefig(OUT / "figure_6_overlay.png")
    plt.close(fig)

    # close-up of the first box
    col = [r for r in d if r["box"] == 1]
    zc = fitz.Rect(min(r["x"] for r in col) - 8, min(r["y"] for r in col) - 8,
                   max(r["x"] for r in col) + 8, max(r["y"] for r in col) + 8)
    zimg = render(page, zc)
    fz, axz = plt.subplots(figsize=(4.2, 4.2 * zc.height / zc.width + 0.6), dpi=250)
    axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    axz.scatter([r["x"] for r in col], [r["y"] for r in col], s=90, facecolors="none", edgecolors="#d62728", linewidths=0.8)
    axz.scatter([r["xg"] for r in col], [r["yg"] for r in col], s=60, marker="+", color="black", linewidths=0.8)
    axz.set_xlim(zc.x0, zc.x1)
    axz.set_ylim(zc.y1, zc.y0)
    axz.axis("off")
    axz.set_title("Figure 6, Base (close-up)\nred ring = published dot, black + = generated position", fontsize=7)
    fz.tight_layout()
    fz.savefig(OUT / "figure_6_zoom_base.png")
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
