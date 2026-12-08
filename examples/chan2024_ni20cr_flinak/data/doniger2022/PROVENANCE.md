# Doniger et al. (2022): digitised data provenance

Source: W. H. Doniger, A. Couet, K. Sridharan, "Potentiodynamic Polarization of Pure Metals and Alloys in Molten LiF-NaF-KF (FLiNaK) Using the K/K+ Dynamic Reference Electrode", *J. Electrochem. Soc.* **169**, 071502 (2022), doi:10.1149/1945-7111/ac7a66.

**Read before use**

- **700 °C, not 600 °C.** 2.303RT/F is 193 mV at 973 K and 173 mV at 873 K.
- **Doniger's K/K+ convention, not Chan's.** The reference is a Mo-wire dynamic reference: the zero-current intercept of the linearly extrapolated K reduction branch. No offset to Chan's pseudo-K+/K scale can be determined. **Transfer only slopes and potential differences to the 600 °C model, never absolute potentials.**
- **Unpurified salt.** Baked only; Fe ≈ 78 µg/g and S ≈ 54 µg/g (Table I).
- **Ni crucible and Ni thermocouple sheath** in contact with the salt.
- Every "E_M" or "E_apparent" is a mixed potential (E_corr), and "j_o" is a corrosion current.
- Single sweeps on fresh 0.5 mm wires. The area is 0.07–0.21 cm², measured after the test and not reported per test. Scan rate 0.166 mV/s (Cr: 1 mV/s after only 5 min of exposure). The authors iR-corrected the curves with R_s = 1.3 Ω.

Local sources (copyrighted, untracked, never copied here): `MoltenFLiNaKSalt/papers/doniger2022_polarization/pages_300dpi/p-07.png` (Fig. 4), `p-08.png` (Figs. 5, 7), `p-10.png` (Fig. 9), and `paper.txt`/`paper.pdf` for the tables. The figure rasters embedded in the PDF are 300 ppi, so the 300 dpi page renders lose nothing. Background: `MoltenFLiNaKSalt/analysis/doniger2022_polarization.md`.

Reproduce everything with:

```
.venv-gb10/bin/python examples/chan2024_ni20cr_flinak/data/doniger2022/digitize_doniger2022.py
```

It rewrites all CSVs and the overlay PNGs in `check/` (gitignored).

## Files

| CSV | Source | Content |
|---|---|---|
| `fig4a_ni_eta{100,200,300}mV.csv` | Fig. 4a (p-07) | Ni, E vs log\|j\| |
| `fig4b_fe_eta{100,200,300}mV.csv` | Fig. 4b (p-07) | Fe |
| `fig4c_cr_eta{200,300}mV.csv` | Fig. 4c (p-07) | Cr (1 mV/s, 5 min exposure) |
| `fig7_ni20cr_eta{300,400,500}mV.csv` | Fig. 7 (p-08) | Ni-20Cr |
| `fig9_316l_eta{250,300,500,550}mV.csv` | Fig. 9 (p-10) | 316L (lower priority) |
| `fig5_ni_eta300mV_tafel_lines.csv` | Fig. 5 (p-08) | slopes of the drawn blue Tafel lines and of the red fitted regions, Ni η = 300 mV |
| `tableII_ni_tafel.csv` … `tableVI_316l_tafel.csv` | Tables II–VI | as printed, plus added columns (below) |
| `tableI_salt_composition.csv` | Table I (p-04) | salt ICP composition, µg/g, as printed |

Curve CSV columns:

- `branch`: cathodic, plateau or anodic;
- `E_V_KK`: E in V vs K/K+ (Doniger);
- `log10_abs_j` and `abs_j_A_cm2`: |j| in A/cm² (the cathodic current is negative in sign);
- `overlap = 1`: within 4 px of another curve colour.

Each header also gives the digitised E_corr, the calibration ticks, the uncertainty and the local slopes.

## Method

1. **Frames and calibration.** The MATLAB box frames are snapped to the strongest grey line near a hand-given approximate box. The script then detects the inward major ticks on all four sides and keeps only those present on both opposite sides, which rejects curve and dashed-line crossings.
   - x: the frame edges (10⁻⁷, 10⁰) and the ticks at 10⁻⁶, 10⁻⁴ and 10⁻² are fitted linearly (log10 j vs column). The rms residual is 0.005–0.006 decade.
   - y: the frame edges (0.6, 2.2 V) and the 0.2 V ticks are fitted linearly. The rms residual is 0.9–1.5 mV.
   - Fig. 5 uses η from −0.4 to 0.4 V (0.1 V ticks) and log j from −8 to 0.
2. **Colour masks.** Each pixel goes to its nearest MATLAB colour (red, orange, green, blue, purple; black for 316L η = 250), followed by a 3×3 neighbour filter.
   - Purple needs a 5×5 neighbourhood that is at least half purple. Otherwise the 1–2 px red+blue anti-aliasing seams, which have the same colour, would be picked up.
   - The legend box is excluded. For Fig. 9, so are the black dashed E_Fe/E_Cr lines and their labels.
3. **Tracing.**
   - Every vertical and horizontal run of mask pixels contributes its centre as a curve point, so shallow and steep segments are both sampled.
   - The points are split at the digitised E_corr ± half a line width into cathodic, plateau and anodic branches. The E_corr row is the median row of the leftmost 3 % of the curve.
   - Each branch is ordered along its length, median-smoothed over 11 points and resampled by arc length (about 200 points per curve).
   - Resampled points more than 3 px from any raw pixel, where a curve drawn on top hides this one, are **dropped, not interpolated**. Fragments shorter than 4 points are also dropped.
4. **Fig. 5 Tafel lines.** Plain channel-difference masks are used for the thin (1–2 px) blue lines and red regions. Blue pixels within ±14 px of η = 0 (the j_o star) are excluded. Straight lines are fitted as both η(log j) and log j(η), which bracket the slope.

Uncertainty: ±1 px corresponds to ±2.5 mV in E and ±0.008 decade in log|j|. Points scatter by about 1–2 px on the stroke. Where `overlap = 1`, a bias of up to half a line width (about 3 px, ≈ 7 mV or 0.025 decade) is possible. In the E_corr plateau the anodic and cathodic strokes merge, so |j| there is unresolved (below about 10⁻⁴ A/cm²).

All overlays in `check/` were inspected. The traces follow the source strokes, and the ticks land on the drawn tick marks.

## Tafel slopes: printed vs. re-measured (mV/dec)

"×10" is the printed value times 10. "Fig. 5 line" is the drawn blue line. "dig" is the least-squares dE/dlog|j| of the digitised curve over E − E_corr windows (Fig. 5's red regions span +80…+127 mV anodic and −51…−153 mV cathodic). The authors' actual fit windows are known only for Ni η = 300, so the "dig" slopes are local slopes, not re-fits.

| Material, η | β_a printed | ×10 | Fig. 5 line | dig 80–130 mV | dig 30–130 mV | β_c ×10 | Fig. 5 line | dig −150…−50 mV |
|---|---|---|---|---|---|---|---|---|
| Ni 100 | 8.8 | 88 | – | 89 | 79 | −403 | – | −369 |
| Ni 200 | 10.4 | 104 | – | 116 | n/a | −585 | – | −457 |
| Ni 300 | 9.6 | 96 | **95.6** | 105 | 86 | −378 | **−371** | n/a |
| Fe 100/200/300 | 11.7/9.0/17.5 | 117/90/175 | – | 116/103/173 | 100/85/133 | −370/−356/−428 | – | −338/−412/−310 |
| Cr 200/300 | 12.9/12.8 | 129/128 | – | 152/159 | 103/n/a | −465/−425 | – | −366/−347 |
| Ni-20Cr 300/400/500 | 39.0/55.4/39.2 | 390/554/392 | – | 215/242/223 | 135/147/146 | −147/−82/−86 | – | −214/n/a/n/a |

Fig. 5 in detail:

- Anodic blue line: 95.6 mV/dec (95.8 by the inverse regression). It meets η = 0 at log j = −3.971, i.e. 107 µA/cm², which matches the label.
- Red anodic region: 107–111 mV/dec over log j −3.19…−2.68 and η 0.080–0.128 V.
- Cathodic line: −371 mV/dec. Red cathodic region: −326…−377 mV/dec.

This confirms that the printed slopes (9.6 and −37.8) are 10× too small.

For **Ni-20Cr**, the ×10 anodic values (390–554) are far above every local slope of the drawn curves (135–147 over 30–130 mV, 215–242 over 80–130 mV). Either the authors' Ni-20Cr fit window lay higher on the curve, where the local slope reaches 250–580 mV/dec, or the ×10 correction does not apply to Table V. This cannot be resolved from the paper.

## Other checks against the analysis report

- E_corr (digitised) vs. the printed E_M/E_apparent: within 1–9 mV for every curve except **Fe η = 200** (digitised 1.283 V, printed 1.258 V). For that curve, digitised E_corr + η_finish (1.283 + 0.267 = 1.550 V) matches the curve's end point (1.546 V), so the printed E_M for that run seems to differ from the plotted curve's E_corr.
- Maximum anodic j: Ni 5.2e-2 A/cm² at 1.93 V; Fe 0.26 at 1.65 V; Cr 4.0e-2 at 1.13 V; Ni-20Cr 7.8e-3 at 1.88 V. These agree with the analysis report (5e-2, 0.26, 4e-2, 8e-3).
- The local slopes near E_corr match the report's reads: Ni 79–86 (report 76–82), Ni-20Cr 135–147 (report 120–135), Cr 103 (report 95–127).

## Known issues

- Curves overlap heavily. The overlap fraction of each anodic window is given in the table CSVs (`dig_overlap_frac_30_130mV`). Occluded stretches are missing from the CSVs; in particular, 316L η = 500 is hidden under η = 250 from E_corr up to about 1.37 V, and Ni-20Cr η = 400 lies under η = 300 on the cathodic side.
- The Cr cathodic branches run into the 0.6 V frame and are truncated (the last ≈ 20 mV next to the frame is not traced).
- The Table I Li and K entries look swapped (kept as printed).
- For the full list of paper inconsistencies (text/table cross-references, the reversed "above/below E_Ni" statement, the 316L η list), see the analysis report.
