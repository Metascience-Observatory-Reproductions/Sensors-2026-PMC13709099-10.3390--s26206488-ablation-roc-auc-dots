# Reproducing data in "Environmental Sensing and Borrower Feature Interaction for Uncertainty-Aware Loan Risk Prediction Under Extreme Climatic Conditions" with a random number generator

**Summary**
- All 135 dots of the box-and-dot plot in Figure 6 (ablation study, ROC-AUC) are reproduced on **both axes** by NumPy `default_rng` (PCG64): 135 of 135 ROC-AUC values and 135 of 135 sideways positions, 270 coordinates in all.
- Recipe: for each of the nine boxes, 15 standard-normal draws from seed 100, 101, ..., 108, rescaled to the mean and 95% CI of that configuration's ROC-AUC in Table 6 (CI turned into an SD with t = 2.776, n = 5); the sideways jitter is one seed-2026 uniform stream, drawn in order across all dots.
- The paper presents the dots as "Distribution of ROC-AUC values for different module combinations and the full model in the ablation study." (Figure 6 caption) and the table as "mean ± 95% confidence interval over five independent runs". It does not say the dots were generated, and the figure has 15 dots per box, not five.
- The sample mean of each box's 15 dots equals the Table 6 mean (largest difference 6.7e-9) and the sample SD equals the Table 6 CI × sqrt(5)/2.776 in all nine boxes.

## Paper

Xinhan Wu, Jingyi Yuan, Lanteng Zhang, Biao Wu, Yongshun Zhang, Layun Yuan, Manzhou Li. "Environmental Sensing and Borrower Feature Interaction for Uncertainty-Aware Loan Risk Prediction Under Extreme Climatic Conditions". *Sensors* 2026, 26(20), 6488. DOI: [10.3390/s26206488](https://doi.org/10.3390/s26206488). Europe PMC: [PMC13709099](https://europepmc.org/article/PMC/PMC13709099).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 6 (page 25) draws nine boxes, one per ablation configuration, each with 15 blue (the last box orange) jittered dots on a ROC-AUC axis from 0.85 to 0.92. The paper says:
- Figure 6 caption: "Distribution of ROC-AUC values for different module combinations and the full model in the ablation study."
- Table 6 caption: "Results are reported as mean ± 95% confidence interval over five independent runs."
- Section 3.4.1: "models were trained on the training set and evaluated over five independent runs with distinct random initialization seeds."
- Section 3.4.3: "All experimental metrics are reported as the mean ± 95% confidence interval over n=5 independent experimental runs on the fixed test set." and "the critical value is t0.025,4≈2.776".
- Data Availability Statement: "The original contributions presented in this study are included in the article. Further inquiries can be directed to the corresponding author."

Section 4.3 discusses the ablation values ("As shown in Table 6 and Figure 6, the Base Model achieved PR-AUC, ROC-AUC, and F1-score values of 0.721, 0.862, and 0.718"). Nothing in the article says the plotted dots are simulated, illustrative or drawn at random.

`extract_figure_points.py` reads the 135 dots (filled circles) and the axis ticks from the article PDF and writes `Sensors-2026-PMC13709099-10.3390--s26206488-ablation-roc-auc-dots.csv`; the y axis is calibrated from its eight ticks (largest tick residual 5e-9).

## Finding

```python
import numpy as np

mean = [0.862, 0.879, 0.875, 0.872, 0.892, 0.895, 0.889, 0.901, 0.909]  # Table 6, ROC-AUC, nine configurations
ci = [0.006, 0.005, 0.005, 0.006, 0.005, 0.004, 0.005, 0.006, 0.004]    # Table 6, 95% CI half-width

roc_auc = []
for k in range(9):
    z = np.random.default_rng(100 + k).standard_normal(15)   # seeds 100-108, draws 0-14
    z = (z - z.mean()) / z.std(ddof=1)                       # sample mean 0, sample SD 1
    roc_auc.append(mean[k] + ci[k] * np.sqrt(5) / 2.776 * z)  # SD = CI * sqrt(n) / t, n = 5, t = 2.776

x = np.repeat(np.arange(9), 15) + np.random.default_rng(2026).uniform(-0.15, 0.15, 135)  # one stream, draws 0-134
print(np.round(roc_auc[0], 6), np.round(x[:15], 5))
```

- **ROC-AUC (y).** Each box has its own generator: seed 100 + k (k = 0 to 8), stream positions 0-14, drawn in the dots' drawing order. The draws are standardised with the sample mean and SD (`ddof=1`) of the 15 draws, so the dots have exactly the Table 6 mean and an SD of CI × sqrt(5) / 2.776 (0.8055 × CI).
- **Sideways position (x).** Box k sits at x = k; each dot is offset by `uniform(-0.15, 0.15)`, from one seed-2026 stream whose draws 15k to 15k + 14 belong to box k. The screen reported only the y axis; the x match was found by fitting the offsets.
- The screen's replay kit lists 122 of the 135 y values as claimed and reports "0 reproduced": its tolerance on the page coordinate (about 5e-8 pt) is far below the 32-bit float resolution of the PDF (about 3e-5 pt), and 13 values were set aside as "held at the column's bound". Read directly with the Table 6 constants, all 135 reproduce within 1e-7 ROC-AUC (largest difference 1.9e-8; a dot is 0.0012 wide), including those 13.
- No derived columns. The paper does not say the dots were simulated.

Run: `python replay.py` writes `compare.csv` and prints, last line:

`270 of 270 dot coordinates reproduced (135 of 135 ROC-AUC values, 135 of 135 x positions).`

## Published vs generated values

Published = read from the PDF; generated = the program above. First, second and last dot of each box; all 135 are in `compare.csv` (full precision, with differences).

<table>
<tr><th rowspan="2">box</th><th rowspan="2">configuration</th><th rowspan="2">dot</th><th colspan="2">ROC-AUC (y axis)</th><th colspan="2">x position</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>Base</td><td>1</td><td>0.854778</td><td>0.854778</td><td>-0.09632</td><td>-0.09632</td></tr>
<tr><td>1</td><td>Base</td><td>2</td><td>0.861513</td><td>0.861513</td><td>0.04197</td><td>0.04197</td></tr>
<tr><td>1</td><td>Base</td><td>15</td><td>0.853939</td><td>0.853939</td><td>0.00455</td><td>0.00455</td></tr>
<tr><td>2</td><td>Base + CIR</td><td>1</td><td>0.875878</td><td>0.875878</td><td>1.09777</td><td>1.09777</td></tr>
<tr><td>2</td><td>Base + CIR</td><td>2</td><td>0.871133</td><td>0.871133</td><td>0.98451</td><td>0.98451</td></tr>
<tr><td>2</td><td>Base + CIR</td><td>15</td><td>0.877223</td><td>0.877223</td><td>0.94000</td><td>0.94000</td></tr>
<tr><td>3</td><td>Base + CCA</td><td>1</td><td>0.876240</td><td>0.876240</td><td>1.91282</td><td>1.91282</td></tr>
<tr><td>3</td><td>Base + CCA</td><td>2</td><td>0.881036</td><td>0.881036</td><td>2.11239</td><td>2.11239</td></tr>
<tr><td>3</td><td>Base + CCA</td><td>15</td><td>0.873139</td><td>0.873139</td><td>1.91837</td><td>1.91837</td></tr>
<tr><td>4</td><td>Base + USW</td><td>1</td><td>0.879084</td><td>0.879084</td><td>2.99793</td><td>2.99793</td></tr>
<tr><td>4</td><td>Base + USW</td><td>2</td><td>0.868455</td><td>0.868455</td><td>3.02401</td><td>3.02401</td></tr>
<tr><td>4</td><td>Base + USW</td><td>15</td><td>0.870535</td><td>0.870535</td><td>3.08821</td><td>3.08821</td></tr>
<tr><td>5</td><td>Base + CIR + CCA</td><td>1</td><td>0.893643</td><td>0.893643</td><td>4.00581</td><td>4.00582</td></tr>
<tr><td>5</td><td>Base + CIR + CCA</td><td>2</td><td>0.893633</td><td>0.893633</td><td>3.94796</td><td>3.94796</td></tr>
<tr><td>5</td><td>Base + CIR + CCA</td><td>15</td><td>0.894721</td><td>0.894721</td><td>4.11652</td><td>4.11652</td></tr>
<tr><td>6</td><td>Base + CIR + USW</td><td>1</td><td>0.893694</td><td>0.893694</td><td>5.03628</td><td>5.03628</td></tr>
<tr><td>6</td><td>Base + CIR + USW</td><td>2</td><td>0.897566</td><td>0.897566</td><td>4.89808</td><td>4.89808</td></tr>
<tr><td>6</td><td>Base + CIR + USW</td><td>15</td><td>0.891123</td><td>0.891123</td><td>5.11714</td><td>5.11714</td></tr>
<tr><td>7</td><td>Base + CCA + USW</td><td>1</td><td>0.892898</td><td>0.892898</td><td>6.12552</td><td>6.12552</td></tr>
<tr><td>7</td><td>Base + CCA + USW</td><td>2</td><td>0.890372</td><td>0.890372</td><td>5.90648</td><td>5.90648</td></tr>
<tr><td>7</td><td>Base + CCA + USW</td><td>15</td><td>0.892765</td><td>0.892765</td><td>6.07981</td><td>6.07981</td></tr>
<tr><td>8</td><td>w/o Weight Stab.</td><td>1</td><td>0.902810</td><td>0.902810</td><td>6.87031</td><td>6.87031</td></tr>
<tr><td>8</td><td>w/o Weight Stab.</td><td>2</td><td>0.894483</td><td>0.894483</td><td>7.03204</td><td>7.03204</td></tr>
<tr><td>8</td><td>w/o Weight Stab.</td><td>15</td><td>0.895311</td><td>0.895311</td><td>7.00483</td><td>7.00482</td></tr>
<tr><td>9</td><td>Full Model</td><td>1</td><td>0.914113</td><td>0.914113</td><td>8.04787</td><td>8.04787</td></tr>
<tr><td>9</td><td>Full Model</td><td>2</td><td>0.907571</td><td>0.907571</td><td>8.11435</td><td>8.11436</td></tr>
<tr><td>9</td><td>Full Model</td><td>15</td><td>0.913215</td><td>0.913215</td><td>7.91474</td><td>7.91474</td></tr>
</table>

## Figure overlays

Red ring: published dot that the generator reproduces; black `+`: the generated position; grey ring: a dot that is not reproduced (none).

![Figure 6: 135 of 135 points reproduced](overlays/figure_6_overlay.png)

Figure 6 of Wu et al. 2026 (CC BY 4.0), with markers added.

![Figure 6, Base: close-up](overlays/figure_6_zoom_base.png)

Figure 6 of Wu et al. 2026 (CC BY 4.0), with markers added (close-up of the first box).

## Supporting observations (`python checks.py`)

1. Each box has 15 dots (135 in all); the text says five runs per configuration.
2. The sample mean of each box's dots equals the Table 6 ROC-AUC mean in all nine boxes (largest difference 6.7e-9).
3. The sample SD of the dots divided by the Table 6 CI is 0.80550 in all nine boxes, which is sqrt(5)/2.776. The CI recomputed from the dots as t(0.975, df=4) × SD / sqrt(5) is the Table 6 CI. With the 15 dots as n = 15 the interval would be 0.0018-0.0027.
4. Seed scan, seeds 0-2999: each box's dots correlate (|r| > 0.9) with exactly one seed (100 to 108); the x offsets with exactly one seed, 2026.
5. The box rectangles of the figure equal the quartiles of the dots (largest difference 2.9e-8), so the boxes are drawn from the same 135 values; this is a consistency check, not independent evidence.
6. Sideways offsets lie in [-0.1495, 0.1469], as `uniform(-0.15, 0.15)` gives.

## Not explained

- What each of the 15 dots per box is. The paper reports five runs per configuration and does not mention the other ten dots; no run-level results are published.
- Why the dots sit exactly at the Table 6 mean with an SD tied to the CI. Table 6 values are printed to three decimals, so they carry no testable generator signal themselves.
- Other figures: only page 25 has vector dot markers (page 22's Figure 5 has bars and a line, no dots); the raster images on pages 11 and 14 were not examined.

## Open checks

- Whether the authors have run-level ROC-AUC values for the ablation (not published; the authors have not been asked).
- An earlier version of the work (preprint, thesis) was not searched for.
- Whether Table 6's other metrics were produced the same way (no per-run points are plotted for them).

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-21).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents as data or results exactly from a standard random-number generator with a well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used that language), so you do not need to trust any detection tool: run them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every cell it reports as reproduced equals the published value, and any published cell that does not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's output. It does not show how they got there. There can be innocent explanations, such as a placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed anonymisation. The sections above state what the paper says about the values and what is still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13709099.1/PMC13709099.1.pdf [page 25], y 'p25-fam0' | `rng = np.random.default_rng(100)`, then `490.10168705988843 + -12.145419278848037 * rng.standard_normal(15)` | — | 0–14 | 0 of 14 |
| F2B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13709099.1/PMC13709099.1.pdf [page 25], y 'p25-fam0' | `rng = np.random.default_rng(101)`, then `441.2205319698419 + -9.953171258553885 * rng.standard_normal(15)` | — | 0–14 | 0 of 13 |
| F3B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13709099.1/PMC13709099.1.pdf [page 25], y 'p25-fam0' | `rng = np.random.default_rng(102)`, then `453.23202582191993 + -8.137031292092288 * rng.standard_normal(15)` | — | 0–14 | 0 of 13 |
| F4B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13709099.1/PMC13709099.1.pdf [page 25], y 'p25-fam0' | `rng = np.random.default_rng(103)`, then `453.56159299090393 + -11.64202446238428 * rng.standard_normal(15)` | — | 0–14 | 0 of 13 |
| F5B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13709099.1/PMC13709099.1.pdf [page 25], y 'p25-fam0' | `rng = np.random.default_rng(104)`, then `410.64686317116434 + -14.114560619527953 * rng.standard_normal(15)` | — | 0–14 | 0 of 13 |
| F6B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13709099.1/PMC13709099.1.pdf [page 25], y 'p25-fam0' | `rng = np.random.default_rng(105)`, then `402.0918815382624 + -7.699143691561895 * rng.standard_normal(15)` | — | 0–14 | 0 of 14 |
| F7B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13709099.1/PMC13709099.1.pdf [page 25], y 'p25-fam0' | `rng = np.random.default_rng(106)`, then `415.0818376834995 + -11.810072634071105 * rng.standard_normal(15)` | — | 0–14 | 0 of 14 |
| F8B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13709099.1/PMC13709099.1.pdf [page 25], y 'p25-fam0' | `rng = np.random.default_rng(107)`, then `382.42432196195847 + -9.587161894266442 * rng.standard_normal(15)` | — | 0–14 | 0 of 14 |
| F9B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13709099.1/PMC13709099.1.pdf [page 25], y 'p25-fam0' | `rng = np.random.default_rng(108)`, then `366.6617231618526 + -5.942525176816825 * rng.standard_normal(15)` | — | 0–14 | 0 of 14 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this file |
| `Sensors-2026-PMC13709099-10.3390--s26206488-ablation-roc-auc-dots.csv` | the 135 plotted dots read from the PDF (PDF coordinates, ROC-AUC, x position) |
| `axes.csv` | the axis ticks used for the conversion |
| `table6.csv` | Table 6 transcribed from the article XML |
| `replay.py` | regenerates the dots with NumPy, compares both coordinates, writes `compare.csv` |
| `compare.csv` | published, generated and diff for all 135 dots |
| `checks.py` | the supporting observations above |
| `extract_figure_points.py` | reads the dots and ticks from `sources/10.3390--s26206488.pdf` |
| `make_overlays.py`, `overlays/` | the overlay figures |
| `requirements.txt` | `numpy`, `pymupdf`, `matplotlib` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python make_overlays.py   # needs sources/10.3390--s26206488.pdf (open access, not redistributed)
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "This research received no external funding."
