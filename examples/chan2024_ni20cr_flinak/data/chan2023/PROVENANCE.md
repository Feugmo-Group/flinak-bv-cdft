# Chan et al. (2023), pure Cr in FLiNaK at 600 °C: digitised data

Source: H. L. Chan, E. Romanovskaia, V. Romanovski, D. Sur, M. Hong, P. Hosemann, J. R. Scully,
"Corrosion Electrochemistry of Chromium in Molten FLiNaK Salt at 600 °C", *J. Electrochem. Soc.*
**170**, 081502 (2023), doi:10.1149/1945-7111/ace8c0 (CC BY 4.0).

These files are the fitting targets for the Cr Butler–Volmer kinetics and the K3CrF6 salt-film
model. The interpretation (which figure holds what, and the internal inconsistencies) is in
`MoltenFLiNaKSalt/analysis/chan2023_cr.md`.

## Reproducing

```
python examples/chan2024_ni20cr_flinak/data/chan2023/digitize_chan2023.py          # all panels
python examples/chan2024_ni20cr_flinak/data/chan2023/digitize_chan2023.py fig4a    # one panel
```

The script reads the local, gitignored source images in `MoltenFLiNaKSalt/papers/chan2023_cr/`
(`figures/Figure N.jpg`, `supplements/SI_images/imageN.png`). It rewrites every CSV here and the
overlays in `check/`. `check/` is gitignored because the overlays contain publisher pixels.
Panel names: `fig4a fig4bc si_image6 si_image5 fig7a fig7b fig5d fig5ef si_image3 fig6 fig14
fig15 tables`.

The PDF embeds the same 300 ppi rasters as the jpg/png files (checked with `pdfimages -list`), so
rendering at 600 dpi adds no information. The images were used directly.

## Method

1. **Axis calibration.** Tick marks are detected automatically as short dark runs in a pixel
   row or column just outside (or inside) the frame. They are paired with the tick labels read
   from the figure, and a linear or log10-linear map is fitted by least squares. Every map uses
   at least 3 ticks, usually 5–18. The script refuses any fit whose worst tick residual exceeds
   2 px. The largest residual in the final set is 0.87 px. This guard caught a curve crossing
   that had been taken for a tick in SI Fig. S5a (fixed). Each CSV header lists the ticks, the
   pixel positions and the residual.
2. **Curve isolation.** Each curve is isolated with an RGB colour mask. Legends, labels, call-out
   arrows and frame tick marks are removed with exclusion boxes, fitted-line erasure or
   small-blob filters.
3. **Extraction**, by curve type:
   - *Time series* (single valued in t): the column-wise median of the trace pixels, plus the
     min/max noise envelope, one row per pixel column.
   - *Folding curves* (LSV peaks and loops, Evans curves): a direction-aware "centroid
     marching" tracer. It bridges dash gaps and occlusions with straight segments, and can
     reverse once at a hairpin when allowed. Paths are resampled to 200 points by arc length
     (150 for CV segments).
   - *Heavily overlapped CV (Fig. 5d)*: every visible centreline run per cycle colour and per
     pixel column, not ordered loops.
   - *Markers*: the centroid of the largest blob near each expected x, after a morphological
     opening that removes the dashed connector lines.
4. **Validation.**
   - Every panel was checked visually on its `check/*.png` overlay, and misfits were fixed.
   - Numbers the paper prints were recovered: Fig. 5f endpoints 74.9/16.5 mA/cm² and
     16.3/73.9 µm (digitised 74.9/16.6 and 16.5/73.9); Fig. S3b τ markers within 0.02–3 % of
     their printed labels; Fig. 6 OCPs within 1 mV of Table I for 0.14 and 0.28 wt % (0 wt % reads 21 mV low, 1.00 wt % 38 mV low; see below);
     Fig. 14 limiting currents vs Table II; the Fig. 14 right axis agrees with the paper's
     −4.681 V offset to ~1 mV.
5. **Uncertainty.** Each header quotes (line half-width + tick residual) × data-per-pixel. This
   is the reading precision of a well-defined line, not the experimental error. Where the trace
   is a dense noise band (SI Fig. S5b, the end of Fig. S5c), the median is only a band centre and
   the envelope columns are the meaningful quantity.

Potentials are in V vs the pseudo K+/K reference unless a column says `V_F2F`. The paper's
conversion is E(K+/K) = E(F2/F−) + 4.681 V.

## Files

| CSV | Source | Content | Reading precision |
|---|---|---|---|
| `fig4a_lsv_1mVs.csv` | Fig. 4a (p.5) | 1 mV/s LSV after 1 h OCP: cathodic, CT and MT branches in sweep order, 200 pts each | ±7 mV, ±0.014 dec |
| `fig4b_hold_0.95V.csv` | Fig. 4b | i(t) at +0.95 V for 700 s, median + envelope | ±1.7 s, ±0.5 mA/cm² |
| `fig4c_hold_1.20V.csv` | Fig. 4c | i(t) at +1.20 V for 1000 s | ±2 s, ±1.6 mA/cm² |
| `si_figS5_1ks_hold_1.08V.csv` | SI image6 (a) (second "Fig. S5") | 1 ks hold at +1.08 V, log–log | ±0.01 dec |
| `si_figS5_1ks_hold_1.80V.csv` | SI image6 (b) | 1 ks hold at +1.80 V: film-onset collapse and spikes | ±0.01 dec |
| `si_figS5_50h_hold_0.18V.csv` | SI image5 (a) | 50 h hold at +0.18 V (cathodic), \|i\| | ±0.02 dec |
| `si_figS5_50h_hold_1.08V.csv` | SI image5 (b) | 50 h hold at +1.08 V, \|i\| (noise band 1e-7–1e-2) | ±0.05 dec on the median |
| `si_figS5_50h_hold_1.80V.csv` | SI image5 (c) | 50 h hold at +1.80 V | ±0.01 dec |
| `fig7a_ocp_50h.csv` | Fig. 7a (p.8) | 50 h OCP transient, with the authors' CT/MT colour flag | ±10 min, ±7 mV |
| `fig7b_lsv_after_1h_ocp.csv`, `fig7b_lsv_after_50h_ocp.csv` | Fig. 7b | LSV after 1 h and after 50 h OCP | ±10 mV, ±0.02 dec |
| `fig5d_cv_cycles1-5.csv` | Fig. 5d (p.7) | CV 0–600 mV vs OCP, 10 mV/s, cycles 1–5, visible centreline runs | ±3 mV, ±1.3 mA/cm² |
| `fig5ef_film_charge_iL_per_cycle.csv` | Figs 5e, 5f | Q_film, uniform film thickness, iL and δ for cycles 1–10 | ±0.006 C/cm², ±0.4 mA/cm² |
| `si_figS3a_lsv_scanrates.csv` | SI image3 (a) | LSVs at 0.5, 1.0, 2.5 and 10 mV/s | ±15 mV, ±0.02 dec |
| `si_figS3b_iL_tau_vs_scanrate.csv` | SI image3 (b) | iL and Sand τ vs scan rate (markers + printed labels) | ±1.5 mA/cm², ±240 s |
| `fig6_lsv_crf3_additions.csv` | Fig. 6 (p.7) | 0.5 mV/s LSVs with 0, 0.14, 0.28 and 1.00 wt% CrF3 | ±11 mV, ±0.02 dec |
| `fig14_evans_model.csv` | Fig. 14 (p.12) | **Simulated** Evans curves: Cr anodic; HF at 10/100/1000 ppm; Cr(III)/Cr(II) under 3 conditions | ±15 mV, ±0.013 dec |
| `fig15_evans_tafel_validity.csv` | Fig. 15 (p.13) | **Simulated**: Cr anodic, HF 10 / 1000 ppm, net-curve branches near E_corr | ±12 mV, ±0.014 dec |
| `table_I_kinetics.csv` | Table I (p.7) | OCP, βa, βc, i0a, i0c, αa, n per CrF3 level (verbatim) | — |
| `table_II_evans_parameters.csv` | Table II (p.13, checked on a page render) | Nernst E, i0, iL, concentrations (verbatim; E_V_K derived) | — |
| `table_S1_reaction_order.csv` | SI Table S1 + Fig. S4 (image4) | anodic i at 1–10 mV vs OCP; printed and plotted concentrations | plotted conc. ±0.03 dec |

## Key digitised numbers vs the analysis report (`chan2023_cr.md`, by-eye values)

| Quantity | Digitised | Report / paper |
|---|---|---|
| Fig. 4a OCP | 0.918 V | ≈0.92 (text 0.92; Table I 0.977) |
| Fig. 4a peak | visible max 0.079 A/cm² at 1.004 V; tip hidden, ≈0.09 at ≈1.02 V; Fig. 7b 1 h: 0.083 at 1.024 V | 0.08–0.10 at 1.02–1.03 V |
| Fig. 4a post-peak minimum | 0.043 A/cm² at 1.067 V | ≈0.045 at ≈1.05 V |
| Fig. 4a MT branch | 0.086 (1.2 V), 0.158 (1.4 V), 0.196 A/cm² (1.85 V) | ≈0.07, ≈0.15, 0.15–0.2 |
| Fig. 4a red Tafel line as drawn | ≈124 mV/dec | Table I βa = 54.2 (after corrections) |
| Fig. 4b/4c integrated charge | 3.5 / 57.7 C/cm² | analysis by eye ≈3.5 / ≈60; printed 8.123 / 32.96 |
| Fig. 4c film step | drop at 338 s, from 0.098 to 0.053 A/cm² | ≈330–340 s |
| image6 (b), +1.80 V 1 ks | plateau 0.43 A/cm² at ~150 s; collapse at 202 s; spikes at 248, 309, 413, 521 s (0.11–0.15 A/cm²) | ≈200 s; spikes ≈250/310/420/530 s |
| image5 (c), +1.80 V 50 h | i(1173 s) = 0.127; log–log slope over 2e3–1.5e5 s = −0.23 | 0.13; paper −0.259 |
| image5 (a), +0.18 V | ≈0.044 A/cm², overload at 3.5e3 s | ≈0.045, ≈3.5e3 s |
| Fig. 7a E_oc | 0.928 V → 1.025 V at the 5.44 h colour switch; steepest rise at 9.0 h; 1.270 V at 10 h; 1.502 V at 50 h | 0.92 → 1.02 at 5.3 h; jump at 9.5–10 h; 1.50 V |
| Fig. 7b, after 50 h | OCP 1.782 V; cathodic end 0.133 A/cm² at 1.52 V; anodic 0.025–0.04 A/cm² at 2.0–2.5 V | 1.78; 0.12 at 1.5; 0.01–0.04 |
| Fig. 5d return plateau, cycles 2–5 | 68.8, 47.3, 34.7, 21.0 mA/cm² (cycle 1 hidden) | Fig. 5f: 64.1, 45.3, 36.3, 22.5 |
| Fig. 5d rejoin potential, cycles 2–5 | 436, 383, 302, 206 mV | ≈470, 390, 290, 200 |
| Fig. 5d linear branch | i = 0.2185·V − 0.56 mA/cm² (50–500 mV), i.e. 4.6 Ω cm² apparent | ≈5 Ω cm² |
| Fig. 5e Q_film, cycles 1–10 | 0.89, 1.09, 1.31, 1.69, 2.05, 2.11, 2.05, 2.10, 2.07, 2.01 C/cm² | same to ±0.01 |
| Fig. 5f iL, cycles 1–10 | 74.9, 64.1, 45.3, 36.3, 22.5, 19.4, 18.7, 18.1, 18.1, 16.6 mA/cm² | text 74.9 → 16.5 |
| Fig. S3b iL | 0.406, 0.157, 0.106, 0.066 A/cm² | 0.405, 0.157, 0.105, 0.065 |
| Fig. 6 OCP | 0.956, 1.104, 1.342, 1.374 V | Table I: 0.977, 1.103, 1.341, 1.412 |
| Fig. 14 iL | HF: 9.6e-4, 9.7e-3, 9.7e-2; Cr(III)/Cr(II): 9.8e-3 (unpurified), 0.49, 0.49; Cr anodic vertical 0.048 A/cm² | Table II: HF 9.65e-4/-3/-2 (match); Cr(III)/Cr(II) 9.65e-4 and 4.88e-2 (10× lower); Cr 4.79e-2 (match) |
| Fig. S4 plotted CrF3 concentrations | 0.00099, 0.026, 0.051, 0.183 M | Table S1: 1.0e-3, 2.1e-3, 4.3e-3, 1.5e-2 M |

## Known issues and caveats

**Experimental conditions**
- **Unpurified salt.** HF and O²⁻ were not controlled (O²⁻ ≈ 79 ppm by SWV). The cathodic
  branches, OCP and MT onset therefore depend on unmeasured oxidant levels.
- **Reference drift.** The Pt/PtOx/O²⁻ pseudo reference, converted to K+/K, shifts by
  ~100–150 mV after an LSV or potentiostatic hold. It shifts by only ~10 mV after 50 h at OCP
  (SI Fig. S1). The absolute Pt vs K+/K offset varies by ~0.5 V between runs. Treat the absolute
  potentials in all anodic tests as uncertain to ~0.15 V.
- **Missing parameters.** The exposed electrode area is not stated. R_e was measured but not
  reported. Holds and LSVs are plotted without iR correction; only Table I βa is corrected.
- **Poor reproducibility.** The +1.80 V 1 ks run (image6 b) and the first 1000 s of the +1.80 V
  50 h run (image5 c) differ qualitatively: a 0.43 A/cm² plateau with a collapse at 202 s,
  against a monotonic 0.25 → 0.13 A/cm² decay.

**Numbers the paper prints that do not reproduce** (all flagged in the CSV headers; none corrected)
- Q and n_eff printed in Fig. 4b,c do not match the plotted traces (3.5 vs 8.1 and 58 vs
  33 C/cm²).
- The Sand-equation τ values (Fig. S3b) are ~1e5× too long for the paper's own inputs.
- The Fig. 5e thickness corresponds to n = 1, not the stated n = 2.5.
- Table I αa at 0.28 wt% does not reproduce. The text gives βa = 54.3 and βc(0.28 wt%) = −597
  mV/dec against 54.2 and −425 in the table.
- The red anodic "Tafel fit" drawn in Fig. 4a is ~124 mV/dec, not 54 mV/dec. The table value
  is after iR, cathodic and iL corrections (SI Fig. S2).
- **Table S1 concentrations** are ~10× below the positions at which the same points are plotted
  in Fig. S4. The printed slopes (0.44–0.49) reproduce only with the plotted concentrations.
  Table S1's 0 wt% currents (13–15 mA/cm²) are also ~20–100× above Fig. 5c and Table I i0a.
- **Table II HF labels are scrambled** ("5e-4 M or 10 ppm", "5e-2 M or 100 ppm", "5e-3 M or
  1000 ppm"). The iL column implies 1e-3, 1e-2 and 1e-1 M.
- **Figure vs table mismatches.** The Fig. 14b Cr(III)/Cr(II) limiting currents are ~10× the
  Table II values. The Fig. 15a caption says 100 ppm HF but its legend says 10 ppm (the legend
  is followed).

**Digitisation limitations**
- **Fig. 4a peak.** The CT/MT junction lies under a red dash and an arrow head, so the tabulated
  maximum is a lower bound (see the header).
- **SI Fig. S3a.** Between OCP and ~1.0–1.1 V the four thin anodic lines sit within 2–3 px of
  each other at 0.021 V/px and cannot be separated. The anodic branches (except 2.5 mV/s) start
  where the tracer could follow them. For the CT region use Fig. 4a.
- **Fig. 5d.** Later cycles hide earlier ones. The cycle-1 return plateau is not visible. The
  file lists visible runs rather than ordered loops, and the black arrows forced the grey
  (cycle 1) mask to be restricted to 420–605 mV. Fig. 5c (±30 mV CV markers, five overlapping
  cycles) was **not digitised**.
- **Fig. 6.**
  - The 0 wt% trace shares its grey with the dash-dot Nernst lines. Rows within 2–3 px of those
    lines were blanked and bridged, so the small 0 wt% spike at ~1.0 V is partly lost.
  - The narrow 0.14 wt% hairpin at 1.10–1.14 V is short-cut by the tracer.
  - The OCP read at the end of the cathodic trace is 0.956 V for 0 wt% (Table I 0.977 V) and
    1.374 V for 1.00 wt% (Table I 1.412 V). Both curves reach OCP in a noisy horizontal segment,
    and Table I may define OCP differently.
- **SI Fig. S5b (+1.08 V, 50 h).** |i| is plotted, so the anodic→cathodic sign change at
  ~1.4e4 s is known only from the figure labels. The trace is a noise band spanning 1e-7 to
  1e-2 A/cm².
- **Figs 14–15.**
  - These are the authors' model curves, not data.
  - In Fig. 14b the long-dash (bulk saturated) and short-dash (salt film) curves merge onto the
    same vertical below ≈ −4.9 V_F2F. Curves were identified by their start potential against
    the Table II Nernst values.
  - In Fig. 15 only the part of the combined curve that differs from the red and blue curves
    (near E_corr) is given.
