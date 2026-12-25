# PC-1185 — Coupled 5-Component Fold-Bifurcation Langevin SDE Audit & Extended Analysis

**Claim:** *Partial result* — conceptual coupled Langevin network analysis, archive forensic audit, and solver repair for [PC-1185 (PC-001185)](https://openrsi.foundation/physics-commons/#commons/p/PC-1185): *Tipping and predictability of interacting components of the climate system*.

> **Scope disclaimer (honesty gate):** PC-1185 asks for interaction strengths, cascade thresholds, cascade timescales, and early-warning-signal (EWS) modifications *reproduced in process-based Earth-system models* and not only in conceptual network models. This repository does **not** run process-based ESMs; it resolves the conceptual 5-component coupled double-fold Langevin network (modeled on Wunderling et al. 2021, *Earth Syst. Dynam.* **12**, 601) via exact analytic calibration, archive auditing, and controlled numerical experiments, leaving the process-based ESM requirement open.

## Model Equations

Five subsystems ordered `0: GIS` (Greenland), `1: AMOC` (Atlantic overturning), `2: WAIS` (West Antarctica), `3: AMZ` (Amazon), `4: MON` (monsoon) obey the coupled Itô Langevin system

$$\tau_i\, \mathrm{d}x_i = \left(x_i - x_i^3 + \mu_c \frac{T(t)}{T_{0,i}} + k \sum_{j=0}^{4} S_{ij}\, y(x_j)\right)\mathrm{d}t + \sigma \sqrt{\tau_i}\, \mathrm{d}W_i,$$

with exact saddle-node fold constant $\mu_c = \sqrt{4/27} = 2/(3\sqrt{3}) \approx 0.384900179460$ ($x_c = -1/\sqrt{3}$), baseline thresholds $T_0 = (1.5, 3.0, 4.0, 3.5, 3.0)\exp(0.15 Z_i)$ ($Z_i \sim \mathcal{N}(0,1)$), relaxation timescales $\tau = (12, 3, 9, 5, 1)$, noise $\sigma = 0.07$, coupling $k = 0.1 a$, linear ramp $T(t) = 6 t / t_{\max}$ ($t_{\max} = n\,\Delta t = 1000$, $\Delta t = 0.025$, $\dot{T} = 0.006$), and directed coupling matrix (`drive` in the archived solver):
- `GIS <- -0.5 y[AMOC]` (AMOC collapse cools North Atlantic)
- `AMOC <- +1.0 y[GIS] + s_b y[WAIS]` with ambiguous bipolar-seesaw sign `s_b = -0.5` (`b=0`) or `+0.5` (`b=1`)
- `WAIS <- +0.6 y[AMOC]`
- `AMZ <- +0.7 y[AMOC] + 0.3 y[MON]`
- `MON <- -0.3 y[AMOC]` (sign-tested against `+0.3` in `CLAMP_MONPOS`)

Crucially, `h = dt / scale[i]` with additive increment `sigma * sqrt(h) * G()` is **not** a noise-scaling defect: its Fokker–Planck stationary distribution $p_{\mathrm{st}}(x) \propto \exp(-2V(x)/\sigma^2)$ is independent of $\tau_i$ (exact equipartition across all five timescales). By contrast, a naive `sigma * sqrt(dt) / scale[i]` scaling artificially suppresses slow-element variance by $1/\tau_i$ (tested explicitly as control mode `CLAMP_BADNOISE`).

## 1. Forensic Audit of the 4-Shard Production Archive (16,384 Runs)

All 4 shards (`4 × 4,096 = 16,384` trajectories, `0` failures) were verified and `case=0,1, rep=0..3` reproduced bit-for-bit against the archived binary (`data/pc1185_archive_summary.json`). Key archive findings and defects:

1. **`small` smoke-mode ramp distortion (20× faster):** Setting `small` cuts `n` from `40000` to `2000` at fixed `dt = 0.025`, accelerating $\dot{T}$ from `0.006` to `0.12`. On `case=0, rep=0`, `GIS` jumps from `2.31885` to `4.92` and `WAIS` censors (`-1`) instead of crossing at `3.55485`.
2. **Symmetric-hilltop crossing bias (`x > 0` vs fold `x_c = -1/sqrt(3)`):** Production `firstCrossing` records `x_i > 0`, which lags the true fold crossing $x_c = -1/\sqrt{3}$ by `+0.315, +0.374, +0.527, +0.469, +0.361 °C` at `k = 0`, expanding to **`+0.664 °C` for GIS** and shrinking to **`+0.068 °C` for AMZ** at `k = 0.5, b = 1` (because AMOC brakes GIS mid-transition while accelerating AMZ).
3. **Constant truncation:** `0.3849` truncates exact $2/(3\sqrt{3})$ by relative error `4.66e-7` (negligible relative to discretization and sampling error).
4. **CRN pairing & missing diagnostics:** All 8 cases share identical `rng(1000003*1185 + rep)` streams (`2048/2048` exact threshold pairings; `b=0` and `b=1` are bit-identical at `k=0`). The archive omits EWS, overshoot reversibility, coupling-kernel ablation, and independent-seed controls.
5. **Shard summary (`hit_mean ± SE`, censoring, order inversions; `N = 2048` per case):**

| Case | `k` | `b` | GIS | AMOC | WAIS | AMZ | MON | `P(AMOC<GIS)` | `P(WAIS<MON)` | Cens (W/M) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0/4 | 0.0 | 0/1 | 1.9563±0.0059 | 3.1797±0.0101 | 4.4439±0.0134 | 3.7877±0.0120 | 2.9880±0.0100 | 12/2048 (0.59%) | 56/2048 (2.73%) | 20/0 |
| 1 | 0.1 | 0 | 1.9728±0.0060 | 2.4919±0.0067 | 3.8428±0.0117 | 3.1003±0.0075 | 3.1890±0.0115 | 44/2048 (2.15%) | 386/2048 (18.85%) | 2/0 |
| 5 | 0.1 | 1 | 1.9735±0.0060 | 2.4423±0.0062 | 3.8393±0.0118 | 3.0903±0.0076 | 3.1939±0.0114 | 54/2048 (2.64%) | 390/2048 (19.04%) | 2/0 |
| 2 | 0.2 | 0 | 1.9978±0.0064 | 2.1476±0.0051 | 3.2358±0.0096 | 2.5896±0.0059 | 3.4460±0.0120 | 111/2048 (5.42%) | 1258/2048 (61.43%) | 0/0 |
| 6 | 0.2 | 1 | 2.0033±0.0065 | 2.1224±0.0050 | 3.2319±0.0097 | 2.5798±0.0060 | 3.4472±0.0120 | 178/2048 (8.69%) | 1263/2048 (61.67%) | 0/0 |
| 3 | 0.3 | 0 | 2.0417±0.0074 | 2.0833±0.0054 | 2.7331±0.0068 | 2.2959±0.0047 | 3.6843±0.0127 | 253/2048 (12.35%) | 1914/2048 (93.46%) | 0/1 |
| 7 | 0.3 | 1 | 2.0693±0.0083 | 2.0590±0.0052 | 2.7220±0.0069 | 2.2770±0.0045 | 3.6877±0.0126 | 448/2048 (21.88%) | 1925/2048 (93.99%) | 0/1 |

In cases `3` and `7`, `AMZ` tips **first** in `3/2048` realizations each.

## 2. Analytic Calibration & Numerical Convergence

- **Equipartition / Kramers & Pontryagin MFPT (`exp1_kramers`):** Across 19 `(mu, tau)` points spanning `mu in [0.26, 0.34]`, `tau in {1, 3, 5, 9, 12}`, and barrier ratios `Delta V / D in [0.99, 4.61]` (`sigma = 0.14`, `dt = 0.01`, `N = 400`, 0 censored), simulated MFPTs agree with exact Pontryagin quadrature (`sim/pont in [0.911, 1.043]`, confirming `tau_K / tau` invariance) and asymptotically with Kramers (`sim/kramers in [1.040, 1.204]`).
- **Slow-passage fold delay (`exp2_slow_passage`):** For `tau * dT/dt < 0.15` (`n = 30`), the deterministic fold-crossing delay scales as $(\tau \dot{T})^{0.6615}$ (exact Haberman fold-jump exponent $2/3 = 0.6667$). The hilltop crossing `dT_0` matches `0.868–0.991` of the Airy-zero asymptotic formula $a_1 (3/2)^{1/3} T_0^{1/3} (\tau \dot{T})^{2/3}$ ($a_1 \approx 2.338107$), while the true fold crossing `dT_c` sits at `0.422–0.433` of that asymptotic value.
- **Euler–Maruyama vs stochastic Heun (`exp2_dt_convergence`, `k = 0.3, b = 1, N = 512`, shared Brownian paths):** Both halve L1 error cleanly on `dt -> dt/2`. At `dt = 0.025`, stochastic Heun reduces mean `hitZero` bias by **1.5–25×** (`[+0.00024, +0.00026, +0.00039, +0.00040, +0.00027]` → `[+0.00016, -0.00001, +0.00012, +0.00004, -0.00004]`).

## 3. Core New Quantitative Findings

1. **Coupling-kernel dichotomy drives cascade-order reversal (`exp3`, `N = 1024`, `rate = 0.006`):**
   - At `k = 0.5, b = 1`, `P(AMOC < GIS)` is **`0.006`** under Heaviside `1_{x>0}` (`HEAV0`), **`0.730`** under clamped linear pre-tipping coupling (`CLAMP`), **`0.729`** under unclamped Wunderling coupling (`UNCLAMP`), and **`1.000`** under fold-triggered Heaviside `1_{x>x_c}` (`HEAVC`; where `AMZ` tips first `10.0%` of the time).
   - Upper-branch clipping in `CLAMP` shifts the static `MON` threshold at `k = 0.5, b = 1` from `4.412 °C` (`UNCLAMP`) down to `4.170 °C` (`-0.242 °C`).
   - Realistic timescale separation (`tau = {40, 2, 20, 3, 1}`, `CLAMP_REALT`) pushes `P(AMOC < GIS)` from `0.129` (`k = 0`) to `0.833` (`k = 0.3, b = 1`) and `0.999` (`k = 0.5, b = 1`).
   - Non-equipartition noise control (`CLAMP_BADNOISE`) shifts `WAIS` late by `+0.100 °C` (`4.450 -> 4.550 °C`) and `AMZ` by `+0.146 °C` (`3.787 -> 3.933 °C`) at `k = 0`.
2. **`MON` sign flip compresses cascade span by 4.6× (`exp3`, `CLAMP_MONPOS`):** Reversing `AMOC -> MON` from `-0.3` (stabilizing) to `+0.3` (destabilizing) shifts `MON` at `k = 0.5, b = 1` from `4.154 -> 2.112 °C` (`-2.042 °C`; static `4.170 -> 1.831 °C`), collapses `P(WAIS < MON)` from `0.996 -> 0.140`, and shrinks the 5-element cascade span `T_last - T_first` from `2.187 -> 0.474 °C` (**4.61×**, `b = 0`) and `2.187 -> 0.661 °C` (**3.31×**, `b = 1`).
3. **Non-monotonic bipolar-seesaw sensitivity & non-local Greenland amplification (`extra_out.json`, CRN-paired `N = 1024`):**
   - `|Delta T_AMOC(b=1 - b=0)|` peaks at **`0.0491 ± 0.0023 °C` (`k = 0.10`)**, drops **2.25×** to **`0.0218 ± 0.0009 °C` (`k = 0.25`)** as GIS pins AMOC near `2.10 °C` (where pre-tipping `y[WAIS]` bottoms out at `0.081`), then rises again to **`0.0613 ± 0.0024 °C` (`k = 0.50`)**. At slower `rate = 0.0015`, the dip reaches **9×** (`-0.0457 -> -0.0050 °C` at `k = 0.30`).
   - At `k >= 0.30`, the ambiguous `WAIS -> AMOC` sign shifts **Greenland more than AMOC itself**: at `k = 0.50`, `Delta T_GIS = +0.2116 ± 0.0106 °C` vs `Delta T_AMOC = -0.0613 ± 0.0024 °C` (**3.45× remote amplification** via `WAIS -> AMOC -> GIS`).
4. **Non-monotonic Early-Warning Signal (EWS) modification (`exp5_ews` & `ews_matched_tau`):**
   - In fixed-time windows (`W = 40`, `rate = 0.006`, `N = 256`), moderate coupling amplifies victim trends (`AMOC` `kt_var: 0.097 -> 0.197`, `WAIS` `0.007 -> 0.139`), flips driver-variance trend `kt_dv` from **`-0.308 -> +0.430`** (`GIS -> AMOC`, `k = 0.1`) and **`-0.164 -> +0.487`** (`AMOC -> WAIS`, `k = 0.4`), and pushes cross-correlation `|corr|` up to **`0.549`** (`AMOC -> AMZ`, `HEAV0 k = 0.3`).
   - In matched-relaxation-time windows (`W = 12 tau_i`, `rate = 0.003`, `N = 192`), strong abrupt coupling **truncates** critical slowing down: `HEAV0` drives `AMOC` `kt_ar1` from `0.051 -> 0.005` (`kt_var: 0.063 -> -0.021`, `ar1_diff: +0.267 -> +0.127`) and `AMZ` `ar1_diff` from `+0.259 (k=0.3) -> +0.111 (k=0.5)`.
5. **Coupling-kernel-dependent overshoot "AMOC-induced GIS rescue" (`exp6_overshoot` & `overshoot_modes`, `T_end = 1.0`, `rate = 0.006`, `N = 512`):**
   - At `T_peak = 2.2`, `CLAMP (k = 0.5, b = 1)` cuts irreversible GIS collapse from **`97.1%` (`k = 0`) → `50.2%`** (`P(GIS survives | AMOC tips) = 47.7%`, with `38.1%` recovering *after* crossing `x_c`), nearly double `b = 0` (`25.4%`), at the cost of **`95.9%`** locked-in AMOC/WAIS/AMZ collapse. Under `HEAV0`, rescue collapses to **`0.2%`** (AMOC tips only after GIS crosses `x = 0`).
   - At `T_peak = 2.6, k = 0.5, b = 1`, flipping `AMOC -> MON` (`MONPOS`) swings irreversible monsoon collapse from **`0.4%` → `99.6%` (`+99.2 pp`)**.

## Repository Layout & Reproduction

- `src/pc1185_suite.cpp`, `src/pc1185_extra.cpp`: C++17 OpenMP simulation suites (`g++ -O3 -std=c++17 -fopenmp`, tested at `OMP_NUM_THREADS=8`).
- `src/solve_fixed.cpp`: Minimal repaired standalone PC-1185 solver (fixed `small` ramp rate, exact `MU_C`, Heun/EM, `x_s`/`x_c`/`0` crossings, kernel & `MON`-sign flags, independent/CRN seeding).
- `data/pc1185_archive_summary.json`, `data/suite_out.json`, `data/extra_out.json`, `data/manifest.json`: Strict RFC 8259 JSON datasets and SHA-256 manifest.
- `verify.py`, `verify.sh`: Pure-stdlib deterministic verification (`PYTHONDONTWRITEBYTECODE=1 ./verify.sh`).
- `log.md`: Chronological audit and execution log.

## Verified References

All DOIs below were verified directly via the Crossref REST API:

1. N. Wunderling et al., "Climate tipping point interactions and cascades: a review," *Earth Syst. Dynam.* **15**, 41–74 (2024), DOI: `10.5194/esd-15-41-2024`. (Problem source)
2. S. Loriani et al., "Tipping points in ocean and atmosphere circulations," *Earth Syst. Dynam.* **16**, 1611–1653 (2025), DOI: `10.5194/esd-16-1611-2025`. (Restated as open)
3. H. A. Dijkstra and R. M. van Westen, "The Probability of an AMOC Collapse Onset in the Twenty-First Century," *Annu. Rev. Mar. Sci.* **18**, 23–46 (2026), DOI: `10.1146/annurev-marine-040324-024822`. (Progress source)
4. N. Wunderling, J. F. Donges, J. Kurths, and R. Winkelmann, "Interacting tipping elements increase risk of climate domino effects under global warming," *Earth Syst. Dynam.* **12**, 601–619 (2021), DOI: `10.5194/esd-12-601-2021`.
5. E. Kriegler, J. W. Hall, H. Held, R. Dawson, and H. J. Schellnhuber, "Imprecise probability assessment of tipping points in the climate system," *Proc. Natl. Acad. Sci. U.S.A.* **106**, 5041–5046 (2009), DOI: `10.1073/pnas.0809117106`.
6. D. I. Armstrong McKay et al., "Exceeding 1.5°C global warming could trigger multiple climate tipping points," *Science* **377** (2022), DOI: `10.1126/science.abn7950`.
7. P. D. L. Ritchie, J. J. Clarke, P. M. Cox, and C. Huntingford, "Overshooting tipping point thresholds in a changing climate," *Nature* **592**, 517–523 (2021), DOI: `10.1038/s41586-021-03263-2`.
8. N. Wunderling et al., "Global warming overshoots increase risks of climate tipping cascades in a network model," *Nat. Clim. Change* **13**, 75–82 (2023), DOI: `10.1038/s41558-022-01545-9`.
9. M. Scheffer et al., "Early-warning signals for critical transitions," *Nature* **461**, 53–59 (2009), DOI: `10.1038/nature08227`.
10. H. Held and T. Kleinen, "Detection of climate system bifurcations by degenerate fingerprinting," *Geophys. Res. Lett.* **31** (2004), DOI: `10.1029/2004GL020972`.
11. N. Boers, "Observation-based early-warning signals for a collapse of the Atlantic Meridional Overturning Circulation," *Nat. Clim. Change* **11**, 680–688 (2021), DOI: `10.1038/s41558-021-01097-4`.
12. C. Boettner and N. Boers, "Critical slowing down in dynamical systems driven by nonstationary correlated noise," *Phys. Rev. Res.* **4**, 013230 (2022), DOI: `10.1103/PhysRevResearch.4.013230`.
13. C. A. Boulton, T. M. Lenton, and N. Boers, "Pronounced loss of Amazon rainforest resilience since the early 2000s," *Nat. Clim. Change* **12**, 271–278 (2022), DOI: `10.1038/s41558-022-01287-8`.
14. H. A. Kramers, "Brownian motion in a field of force and the diffusion model of chemical reactions," *Physica* **7**, 284–304 (1940), DOI: `10.1016/S0031-8914(40)90098-2`.
15. R. Haberman, "Slowly varying jump and transition phenomena associated with algebraic bifurcation problems," *SIAM J. Appl. Math.* **37**, 69–106 (1979), DOI: `10.1137/0137006`.
16. N. Berglund and B. Gentz, "Pathwise description of dynamic pitchfork bifurcations with additive noise," *Probab. Theory Relat. Fields* **122**, 341–388 (2002), DOI: `10.1007/s004400100174`.
