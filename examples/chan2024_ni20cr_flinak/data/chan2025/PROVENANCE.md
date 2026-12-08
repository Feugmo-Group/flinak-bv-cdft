# Chan et al. (2025): digitised data provenance

Source: H. L. Chan, E. Romanovskaia, S. H. Mills, V. Romanovski, X. Wang, I. Marrujo, H. Singh, A. M. Minor, P. Hosemann, J. R. Scully, "Modification of Ni-20Cr corrosion dealloying behavior in molten fluorides via cold work induced plastic deformation", *npj Materials Degradation* **9**, 135 (2025), doi:10.1038/s41529-025-00678-4.

Conditions: Ni-20Cr (wt%), 0/10/30/50 % cold work (CW = % cross-section reduction by rolling), unpurified FLiNaK, 600 °C, potentiostatic holds at +1.75 and +1.90 V vs K+/K. The K+/K reference is the Chan/Scully dynamic reference (Pt CV every 1 ks, drift ≤ ±50 mV over 10 ks).

Local sources (copyrighted, untracked, never copied here): `MoltenFLiNaKSalt/papers/chan2025_coldwork/figures/Figure 4.jpg` and `Figure 7.jpg` (the 300 ppi rasters embedded in the PDF, so they are the best available resolution), and `paper.pdf`/`paper.txt` for the tables. Background: `MoltenFLiNaKSalt/analysis/chan2025_coldwork.md`.

Reproduce everything with:

```
.venv-gb10/bin/python examples/chan2024_ni20cr_flinak/data/chan2025/digitize_chan2025.py
```

It rewrites all CSVs and the overlay PNGs in `check/` (gitignored, because they contain publisher figures).

## Files

| CSV | Source | Content |
|---|---|---|
| `fig4a_it_10CW_1.75V.csv` | Fig. 4a | i_electric(t), 10 % CW, +1.75 V |
| `fig4b_it_30CW_1.75V.csv` | Fig. 4b | i_electric(t), 30 % CW, +1.75 V |
| `fig4c_it_50CW_1.75V.csv` | Fig. 4c | i_electric(t), 50 % CW, +1.75 V |
| `fig7a_it_10CW_1.90V.csv` | Fig. 7a | i_electric(t), 10 % CW, +1.90 V |
| `fig7b_it_30CW_1.90V.csv` | Fig. 7b | i_electric(t), 30 % CW, +1.90 V |
| `fig7c_it_50CW_1.90V.csv` | Fig. 7c | i_electric(t), 50 % CW, +1.90 V |
| `table1_ielectric_190V.csv` | Table 1 (p. 6) | i_electric at +1.90 V: pure Ni, pure Cr, Ni20Cr 0–50 % CW, ratio to Ni |
| `table2_morphology_10ks.csv` | Table 2 (p. 6) | l_pore, λ_ligament, h_dissolved ± sd after 10 ks, both potentials, 0–50 % CW |
| `table3_depth_vs_time_50CW_190V.csv` | Table 3 (p. 10) | 50 % CW, +1.90 V, t = 0.5/1/5/10 ks: l_pore, λ_ligament, h_dealloyed ± sd |
| `table4_diffusivities.csv` | Table 4 (p. 11) | f·D terms, dislocation term, D_eff^Cr, D_surf^Ni (cm²/s) |
| `table5_dislocation_density.csv` | Table 5 (p. 12) | XRD dislocation density ± sd, lattice parameter |

The paper contains no 0 % CW i(t) transient. The only 0 % CW current is the Table 1 scalar, which the paper cites to Mills et al. 2025 (ref. 34).

## Method: i(t) panels (Figs. 4a–c, 7a–c)

1. Panels are found from the long black vertical spines in the top half of each figure. The bottom spine row is the longest black row to the right of each spine.
2. x axis (log t, 1–10⁴ s): the script detects all 5 major (decade) ticks and 32 minor ticks below the bottom spine, telling them apart by tick length. Each minor tick gets its log position (2…9 within its decade), and log10 t is fitted linearly to column. The rms tick residual is 0.0018–0.0029 decade.
3. y axis (log i, 10⁻⁸–10⁻¹ A/cm²): the 7 outward major ticks (10⁻¹…10⁻⁷) plus the centre of the bottom spine (10⁻⁸) are fitted linearly. The rms residual is 0.003–0.007 decade. Only panel (a) prints y tick labels. Panels (b) and (c) carry the same 7 ticks above the spine, and the script assumes they cover the same range.
4. Curve: a colour mask (red, blue or green) inside the frame. For each pixel column the script takes the top, median and bottom row of the mask. Columns are then grouped into 200 log-spaced time bins, and each bin gives:
   - `i_center`: the median-row current;
   - `i_upper`, `i_lower`: the extreme rows, pulled in by half the line thickness (4–5 px);
   - `noisy = 1` where the envelope spans more than 0.15 decade.
5. `Q_*` are derived columns: cumulative trapezoid integrals from the first point (t ≈ 1 s). Charge before 1 s is not included.

Uncertainty: in smooth segments, `i_center` is good to about ±0.02 decade (±5 %; this covers ±1 px and the calibration), and t to about ±0.006 decade. In the noisy segments, which are dense oscillating strokes after about 1 ks, `i_center` is only the pixel median and **not** a time average. Use `i_upper`/`i_lower` as bounds there; `Q_upper`/`Q_lower` bound the charge.

Every overlay in `check/` was inspected. The traces, envelopes and tick positions sit on the source strokes in all six panels.

## Key numbers (digitised) vs. the analysis report

| Panel | i(≈1 s) | i(100 s) | i(end, ≈10 ks) | Q(1 ks) C/cm² | Q(10 ks) C/cm² [lower–upper] | Analysis report |
|---|---|---|---|---|---|---|
| 4a 10 %, 1.75 V | 8.2e-4 | 1.2e-4 | noisy | 0.048 | 0.17 [0.07–0.83] | 8.5e-4 at 1 s; Q ≈ 0.18 (0.07–0.9) ✓ |
| 4b 30 %, 1.75 V | 1.26e-3 | 1.6e-4 | noisy | 0.090 | 0.35 [0.08–12] | 2.0e-3 at 1 s, Q ≈ 0.5 (0.1–20): report i(1 s) too high |
| 4c 50 %, 1.75 V | 1.82e-3 | 3.0e-4 | 6e-4 | 0.57 | 4.1 [2.8–6.9] | 2.7e-3 at 1 s, Q ≈ 6 (4–10): report ≈ 1.5× high |
| 7a 10 %, 1.90 V | 1.42e-3 | 5.6e-4 | 2.8e-4 | 0.42 | 4.1 [2.2–9.2] | 8.6e-4 at 1 s, Q ≈ 2.7: report ≈ 0.6× low |
| 7b 30 %, 1.90 V | 4.11e-3 | 3.4e-3 | 1.1e-3 | 2.9 | 15.7 [13.3–21.8] | 4.3e-3, Q ≈ 16 ✓ |
| 7c 50 %, 1.90 V | 3.24e-3 | 2.3e-3 | 1.2e-3 | 4.4 | 26.5 [21.8–34.2] | 2.2e-3 at 1 s, Q ≈ 18: report ≈ 0.7× low |

The analysis report's hand reads are within about ×1.5 of these values. Replace them with the pixel-based values above.

**Table 1 vs. Fig. 7.** Table 1 lists 1.48, 4.15 and 3.24 ×10⁻³ A/cm² for 10/30/50 % CW. The digitised first points of Figs. 7a–c are 1.42, 4.11 and 3.24 ×10⁻³. Table 1 therefore appears to report the initial current (t ≈ 1 s), not a hold average. This resolves the "Table 1 10 % value lies above the Fig. 7a trace" issue raised in the analysis report, which came from a low hand read of Fig. 7a.

## Tables

The tables were typed from the printed tables in `paper.pdf`, cross-checked against `paper.txt`, and for Table 4 against a 300 dpi render (because the extracted header is garbled). Values are exactly as printed.

- **Table 3** gives h(t) = 3.77 ± 0.48, 5.99 ± 0.85, 25.3 ± 4.84 and 30.2 ± 3.90 µm at t = 500, 1000, 5000 and 10000 s. This matches the analysis report. The error bars are the paper's ± values. The paper does not say whether the four times are separate samples or one interrupted sample.
- **Table 4:** f_tj·D_tj, f_gb·D_gb and f_l·D_l are printed only on the 0 % row and left blank here for 10–50 %. D_surf^Ni (10⁻⁹) is one merged cell, repeated on every row. The dislocation-term column header is f_dis^ε/(f_l+f_dis)^(ε−1)·D_dis^Cr, as printed.

## Known issues (cite, do not fit)

- **0 % CW baseline.** Chan 2025 cites its 0 % CW current to Mills et al. 2025 (ref. 34), not to Chan 2024. It also differs from Chan 2024 at +1.75 V: h = 1.60 vs 0.81 µm and λ = 0.55 vs 0.29 µm (about 2×). At +1.90 V the two agree within scatter (8.47 vs 10.9 µm). Treat replicate scatter as about 2× in depth and 3–5× in current.
- **Electrode area and normalisation are not stated** (bars 20×1×1 mm before rolling).
- The paper does not say whether the plotted i includes its impurity cathodic-current correction (Fig. S7/Table S3; the SI is not available). No iR correction is mentioned.
- Steps and spikes at multiples of 1 ks are the Pt-WE CV interruptions.
- **Table 4 is internally inconsistent.** D_eff for the CW rows equals ρb²·D_dis (ε = 1), while the dislocation-term column equals (ρb²)^1.4·D_dis (ε = 1.4). The 0 % D_eff needs Er1 + Er2 subtracted, although Eq. 10 prints "+". See the analysis report, §3 and §6.4.
- Table 5's ρ (4.5–7.5×10¹¹ cm⁻²) disagrees with the Discussion's "ρ ~ 10¹⁴ m⁻²".
- The Faraday h(t) panels (Figs. 4d–f, 7d–f) were **not** digitised. They are derived from the same i(t) through an equivalent-weight and porosity factor that cannot be reproduced (see the analysis report).
