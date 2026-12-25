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
5. **Shard summary (`hit_mean ± SE`, censoring, order inversions; `x > 0` crossings only, `N = 2048` per case):**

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

1. **Definition-dependent cascade ordering (`exp3` + `rev1_out.json`, `N = 2048`, `rate = 0.006`):**
   - Because `x > 0` lags the fold `x_c = -1/sqrt(3)` (by `+0.310 °C` for GIS and `+0.375 °C` for AMOC at `k = 0`), `P(AMOC < GIS)` differs sharply between **completion order** (`x = 0`) and **fold-onset order** (`x_c`, or instantaneous saddle `x_s(mu_eff)`). Earlier framing as a blanket cascade-order reversal is **restated** to separate the two definitions explicitly (`rev1_out.json`, `N = 2048`, binomial SEs):

   | Mode (`k = 0.5, b = 1` unless noted) | `P_0(A < G)` (`x > 0`) | `P_c(A < G)` (`x > x_c`) | `P_s(A < G)` (`x > x_s`) | `P(G_c < A_c & A_0 < G_0)` | Mean `hit_c` `G / A` | Median `hit_c` `G / A` | Transit `x_c → 0` `G / A` |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | `HEAV0` | `0.0059 ± 0.0017` | `0.0044 ± 0.0015` | `0.0010 ± 0.0007` | `0.0044` (`9/2048`) | `1.648 / 1.958` | `1.636 / 1.943` | `0.309 / 0.028` |
   | `CLAMP` | `0.7144 ± 0.0100` | `0.2656 ± 0.0098` | `0.2080 ± 0.0090` | `0.4531` (`928/2048`) | `1.837 / 1.838` | `1.732 / 1.830` | `0.654 / 0.150` |
   | `UNCLAMP` | `0.7261 ± 0.0099` | `0.2612 ± 0.0097` | `0.2080 ± 0.0090` | `0.4697` (`962/2048`) | `1.856 / 1.840` | `1.743 / 1.834` | `0.733 / 0.153` |
   | `HEAVC` | `1.0000 ± 0.0000` | `0.0093 ± 0.0021` | `0.0552 ± 0.0050` | `0.9907` (`2029/2048`) | `1.665 / 1.709` | `1.643 / 1.693` | `1.283 / 0.157` |
   | `MONPOS` | `0.7251 ± 0.0099` | `0.2847 ± 0.0100` | `0.2300 ± 0.0093` | `0.4468` (`915/2048`) | `1.861 / 1.838` | `1.748 / 1.835` | `0.657 / 0.161` |
   | `REALT` (`tau={40,2,20,3,1}`) | `0.9985 ± 0.0008` | `0.6313 ± 0.0107` | `0.5054 ± 0.0110` | `0.3672` (`752/2048`) | `2.346 / 1.939` | `2.113 / 1.933` | `0.904 / 0.202` |
   | `REALT` (`k = 0.3, b = 1`) | `0.8364 ± 0.0082` | `0.3228 ± 0.0103` | `0.1963 ± 0.0088` | `0.5151` (`1055/2048`) | `2.064 / 2.118` | `1.999 / 2.114` | `0.662 / 0.198` |

   - **What holds:** At the default timescales (`{12,3,9,5,1}`), GIS still reaches its fold `x_c` **first** in the large majority of runs across all four kernels (`73.4%` in `CLAMP`, `73.9%` in `UNCLAMP`, `99.1%` in `HEAVC`, `99.6%` in `HEAV0`). Once triggered, the AMOC collapse brakes GIS and delays completion of GIS's `x_c → 0` transition from `0.309 °C` (`k = 0`: `0.310 °C`) to `0.654 °C` (`CLAMP`), `0.733 °C` (`UNCLAMP`), and `1.283 °C` (`HEAVC`), causing AMOC to cross `x = 0` first in `61.7%` (`CLAMP`) and `100.0%` (`HEAVC`) of GIS-first fold crossings. Under `HEAVC (k = 0.5, b = 1)`, `AMZ` being first is likewise an `x = 0` completion effect (`0.1045` under `x = 0`, `0.0000` under `x_c`, `0.0015` under `x_s`). Only under the stronger timescale separation `REALT` (`tau = {40,2,20,3,1}`) at `k = 0.5, b = 1` does AMOC cross the fold `x_c` first in a majority of runs (`0.6313 ± 0.0107`).
   - *(Archival `exp3`, `N = 1024`, `x > 0` only, gave `P_0(AMOC < GIS) = 0.006, 0.730, 0.729, 1.000` for `HEAV0, CLAMP, UNCLAMP, HEAVC`, and `0.833, 0.999` for `REALT` at `k = 0.3, 0.5, b = 1`; `suite_out.json` already records mean `hit_c` `1.662 < 1.704` for `HEAVC`.)*
   - Upper-branch clipping in `CLAMP` shifts the static `MON` threshold at `k = 0.5, b = 1` from `4.412 °C` (`UNCLAMP`) down to `4.170 °C` (`-0.242 °C`).
   - Non-equipartition noise control (`CLAMP_BADNOISE`) shifts `WAIS` late by `+0.100 °C` (`4.450 -> 4.550 °C`) and `AMZ` by `+0.146 °C` (`3.787 -> 3.933 °C`) at `k = 0`.
2. **`MON` sign flip compresses cascade span by ~4.5× (`exp3` + `rev1_out.json`, `CLAMP_MONPOS`):** Reversing `AMOC -> MON` from `-0.3` (stabilizing) to `+0.3` (destabilizing) shifts `MON` at `k = 0.5, b = 1` from `4.154 -> 2.112 °C` (`-2.042 °C`; static `4.170 -> 1.831 °C`), collapses `P(WAIS < MON)` (`N = 2048`) from `0.9966 -> 0.1279` (`x = 0`), `0.9746 -> 0.1372` (`x_c`), and `0.9956 -> 0.2168` (`x_s`), and shrinks the 5-element cascade span `T_last - T_first` (`N = 2048`) from `2.177 -> 0.482 °C` (**4.52×**, `b = 0`; `4.61×` in `exp3`, `N = 1024`) and `2.185 -> 0.673 °C` (**3.25×**, `b = 1`) under `x = 0`, and from `2.111 -> 0.473 °C` (**4.46×**, `b = 0`) and `2.098 -> 0.501 °C` (**4.19×**, `b = 1`) under `x_c`.
3. **Non-monotonic bipolar-seesaw sensitivity & non-local Greenland amplification (`extra_out.json`, CRN-paired `N = 1024`):**
   - `|Delta T_AMOC(b=1 - b=0)|` peaks at **`0.0491 ± 0.0023 °C` (`k = 0.10`)**, drops **2.25×** to **`0.0218 ± 0.0009 °C` (`k = 0.25`)** as GIS pins AMOC near `2.10 °C` (where pre-tipping `y[WAIS]` bottoms out at `0.081`), then rises again to **`0.0613 ± 0.0024 °C` (`k = 0.50`)**. At slower `rate = 0.0015`, the dip reaches **9×** (`-0.0457 -> -0.0050 °C` at `k = 0.30`).
   - At `k >= 0.30`, the ambiguous `WAIS -> AMOC` sign shifts **Greenland more than AMOC itself**: at `k = 0.50`, `Delta T_GIS = +0.2116 ± 0.0106 °C` vs `Delta T_AMOC = -0.0613 ± 0.0024 °C` (**3.45× remote amplification** via `WAIS -> AMOC -> GIS`).
4. **Early-Warning Signal (EWS) modification with Revision 1 & 2 controls (`exp5_ews` + `rev1_out.json` + `rev2_out.json`):**
   - **Withdrawn claim — driver-variance Kendall-τ sign flip:** The earlier claim that coupling *flips* `kt_drv_var` from `-0.308` to `+0.430` (`GIS -> AMOC`, `k = 0.1`) and from `-0.164` to `+0.487` (`AMOC -> WAIS`, `k = 0.4`) is **withdrawn**. Because the `exp5_ews` window ends at the *victim's* crossing minus `guard`, coupling shifts the window right onto the *driver's* own jump (`drv_in_win = 99.9%–100.0%`). Running CRN-paired uncoupled (`k = 0`) controls (`rev1_out.json`, `N = 2000`, `W = 40`, `rate = 0.006`, `b = 1`):

   | Pair (`mode, k`) | Coupled victim-win (`drv_in`) | `k = 0` matched forcing win (`Δ ± SE`) | `k = 0` driver-aligned win (`Δ ± SE`) | Coupled pre-driver win (`drv_in = 0`) | `k = 0` pre-driver matched (`Δ ± SE`) |
   |---|---:|---:|---:|---:|---:|
   | `GIS->AMOC` (`CLAMP, 0.1`) | `+0.4305 ± 0.0051` (`0.999`) | `+0.4504 ± 0.0049` (`-0.0198 ± 0.0009`) | `+0.4364 ± 0.0051` (`-0.0059 ± 0.0016`) | `+0.0461 ± 0.0071` | `+0.0464 ± 0.0071` (`-0.0003 ± 0.0001`) |
   | `GIS->AMOC` (`HEAV0, 0.1`) | `+0.4153 ± 0.0052` (`1.000`) | `+0.4153 ± 0.0052` (`+0.0000 ± 0.0000`) | `+0.4153 ± 0.0052` (`+0.0000 ± 0.0000`) | `+0.0391 ± 0.0071` | `+0.0391 ± 0.0071` (`+0.0000 ± 0.0000`) |
   | `AMOC->WAIS` (`CLAMP, 0.4`) | `+0.4881 ± 0.0052` (`1.000`) | `+0.1236 ± 0.0075` (`+0.3645 ± 0.0053`) | `+0.3330 ± 0.0063` (`+0.1551 ± 0.0081`) | `+0.1988 ± 0.0072` | `+0.0880 ± 0.0076` (`+0.1109 ± 0.0025`) |
   | `AMOC->WAIS` (`HEAV0, 0.4`) | `+0.4254 ± 0.0054` (`1.000`) | `+0.1444 ± 0.0078` (`+0.2810 ± 0.0053`) | `+0.2676 ± 0.0069` (`+0.1578 ± 0.0091`) | `+0.1319 ± 0.0072` | `+0.1320 ± 0.0072` (`-0.0001 ± 0.0001`) |

   - **What remains for driver variance, cross-correlation, and `W = 40` victim EWS:** For `GIS -> AMOC` at `k = 0.1`, coupling does *not* raise `kt_drv_var` (slightly lower by `-0.020 ± 0.001` matched, `-0.006 ± 0.002` aligned, `0.000` pre-driver). For `AMOC -> WAIS` at `k = 0.4`, aligning to AMOC's own crossing explains most of the apparent jump (`-0.177 → +0.333`), leaving a residual `+0.155 ± 0.008` in the victim window and a pre-driver-crossing increase of `+0.111 ± 0.002` (`CLAMP`, matched; `+0.099 ± 0.011` aligned) driven by upstream `GIS -> AMOC` pre-tipping forcing (versus `0.000` for `HEAV0`). Similarly, the `AMOC -> AMZ` cross-correlation spike (`HEAV0, k = 0.3`: `0.5308 ± 0.0053` vs `0.2707 ± 0.0041` driver-aligned, `Δ = +0.2601 ± 0.0067`; `0.549` at `N = 256`) occurs *during* AMOC's transition; strictly before AMOC crosses `x_c`, `|corr|` changes by only `+0.0009 ± 0.0004` (`HEAV0, k = 0.3`) and `+0.021` (`CLAMP, k = 0.3`). For the fixed-duration (`W = 40`, crossing-anchored) victim EWS (`exp5_victim_controls`, `rev2_out.json`, `N = 2000`, `rate = 0.006`, `b = 1`), CRN-paired `k = 0` matched-window controls show `CLAMP, k = 0.4` retains positive paired `kt_var` increases (`AMOC`: `+0.1961 ± 0.0072` vs `+0.0869 ± 0.0075`, `Δ = +0.1092 ± 0.0025`; `WAIS`: `+0.1138 ± 0.0069` vs `+0.0211 ± 0.0072`, `Δ = +0.0927 ± 0.0033`), whereas under `HEAV0, k = 0.4`, `AMOC` is untouched (`+0.1303 ± 0.0075` vs `+0.1303 ± 0.0075`, `Δ = -0.0000 ± 0.0000`, `drv_nz = 0.002`, `exact = 0.999`) while `WAIS` rises (`+0.1881 ± 0.0067` vs `+0.0358 ± 0.0073`, `Δ = +0.1523 ± 0.0038`, `drv_nz = 1.000`).
   - **Withdrawn claims — matched-`tau_i` `kt_ar1`/`kt_var` truncation (Rev 1) AND `HEAV0` `ar1_diff`/`var_rat` amplitude drop (Rev 2):** The earlier claims that strong abrupt `HEAV0` coupling truncates matched-`tau_i` `AMOC` `kt_ar1` (`0.051 -> 0.005`) and `kt_var` (`0.063 -> -0.021`) were withdrawn in Revision 1 (`N = 192` sampling noise in archival `extra_out.json`, kept unmodified). **In Revision 2, we also withdraw the Revision 1 claim that `HEAV0` coupling reduces `AMOC` `ar1_diff` (`+0.2192 -> +0.1354`) and `var_rat` (`2.0659 -> 1.6234`) or lowers `AMZ` `ar1_diff` (`+0.2087 -> +0.1082`) at `k = 0.5`.** Because each evaluation window ends at the element's own crossing minus `2 tau_i`, coupling shifts the window to a lower temperature (`end_T`: `2.632 -> 1.756 °C` for `AMOC`, `3.124 -> 1.777 °C` for `AMZ` at `HEAV0, k = 0.5`). Adding CRN-paired uncoupled (`k = 0`) controls with the exact same noise and the coupled run's exact window across all 5 elements, both kernels (`CLAMP`, `HEAV0`), and `k = 0.1..0.5` (`rev2_out.json`, `N = 2048`, `W = 12 tau_i`, `rate = 0.003`, `b = 1`; exact `0.000e+00` match to `rev1_out.json` on all coupled metrics):

   | Element (`mode, k`) | `end_T` `c / k0` | `drv_nz` (`exact`) | `ar1_diff` `coupled` vs `k0_matched` (`Δ ± SE`) | `var_rat` `coupled` vs `k0_matched` (`Δ ± SE`) | `Δkt_var ± SE` | `Δkt_ar1 ± SE` |
   |---|---:|---:|---:|---:|---:|---:|
   | `AMOC` (`k = 0`) | `2.621 / 2.621` | `0.000` (`1.000`) | `+0.2192 ± 0.0051` vs `+0.2192 ± 0.0051` (`+0.0000 ± 0.0000`) | `2.0659 ± 0.0232` vs `2.0659 ± 0.0232` (`+0.0000 ± 0.0000`) | `+0.0000 ± 0.0000` | `+0.0000 ± 0.0000` |
   | `AMOC` (`CLAMP, 0.5`) | `1.738 / 2.637` | `1.000` (`0.000`) | `+0.2255 ± 0.0049` vs `+0.1011 ± 0.0049` (`+0.1244 ± 0.0017`) | `2.0637 ± 0.0232` vs `1.4306 ± 0.0137` (`+0.6331 ± 0.0119`) | `+0.0869 ± 0.0031` | `+0.0714 ± 0.0028` |
   | `AMOC` (`HEAV0, 0.3`) | `1.766 / 2.632` | `0.141` (`0.859`) | `+0.1292 ± 0.0052` vs `+0.1290 ± 0.0052` (`+0.0002 ± 0.0006`) | `1.6155 ± 0.0168` vs `1.5997 ± 0.0166` (`+0.0158 ± 0.0033`) | `+0.0008 ± 0.0002` | `+0.0001 ± 0.0001` |
   | `AMOC` (`HEAV0, 0.5`) | `1.756 / 2.632` | `0.000` (`1.000`) | `+0.1354 ± 0.0051` vs `+0.1354 ± 0.0051` (`+0.0000 ± 0.0000`) | `1.6234 ± 0.0178` vs `1.6234 ± 0.0178` (`+0.0000 ± 0.0000`) | `+0.0000 ± 0.0000` | `+0.0000 ± 0.0000` |
   | `AMZ` (`k = 0`) | `3.122 / 3.122` | `0.000` (`1.000`) | `+0.2087 ± 0.0052` vs `+0.2087 ± 0.0052` (`+0.0000 ± 0.0000`) | `2.0243 ± 0.0220` vs `2.0243 ± 0.0220` (`+0.0000 ± 0.0000`) | `+0.0000 ± 0.0000` | `+0.0000 ± 0.0000` |
   | `AMZ` (`CLAMP, 0.5`) | `1.860 / 3.127` | `1.000` (`0.000`) | `+0.1748 ± 0.0051` vs `+0.1115 ± 0.0051` (`+0.0633 ± 0.0014`) | `1.8448 ± 0.0209` vs `1.5160 ± 0.0155` (`+0.3288 ± 0.0076`) | `+0.0585 ± 0.0021` | `+0.0443 ± 0.0020` |
   | `AMZ` (`HEAV0, 0.3`) | `1.837 / 3.127` | `0.875` (`0.125`) | `+0.2574 ± 0.0057` vs `+0.1083 ± 0.0052` (`+0.1491 ± 0.0045`) | `2.4258 ± 0.0316` vs `1.4532 ± 0.0146` (`+0.9726 ± 0.0276`) | `+0.0788 ± 0.0028` | `+0.0604 ± 0.0026` |
   | `AMZ` (`HEAV0, 0.5`) | `1.777 / 3.124` | `0.088` (`0.912`) | `+0.1082 ± 0.0051` vs `+0.1094 ± 0.0051` (`-0.0012 ± 0.0004`) | `1.4996 ± 0.0154` vs `1.4930 ± 0.0153` (`+0.0066 ± 0.0017`) | `+0.0005 ± 0.0001` | `-0.0003 ± 0.0001` |

   - **What remains in matched-`tau_i` EWS after `k = 0` matched-window pairing:** Under `HEAV0, k = 0.5`, the `AMOC` drop is **100% window displacement** (`drv_nz = 0.000`, `2048/2048` bit-identical to uncoupled `k = 0` at the same window; pure uncoupled window shifts are `ar1_diff: -0.0799`, `var_rat: -0.4122`), and at `HEAV0, k = 0.3`, `AMOC` differs by only `Δar1_diff = +0.0002 ± 0.0006` and `Δvar_rat = +0.0158 ± 0.0033`. Likewise, `AMZ` at `HEAV0, k = 0.5` has `Δar1_diff = -0.0012 ± 0.0004` (`var_rat` rises by `+0.0066 ± 0.0017`; pure uncoupled window shift `ar1_diff: -0.1077`). Genuine paired differences occur only where upstream forcing is nonzero before `end_T`: `AMZ` at `HEAV0, k = 0.3` (`drv_nz = 0.875`, `Δar1_diff = +0.1491 ± 0.0045`, `Δvar_rat = +0.9726 ± 0.0276`, `Δkt_var = +0.0788 ± 0.0028`, `Δkt_ar1 = +0.0604 ± 0.0026`), smooth `CLAMP` at `k = 0.5` (`AMOC` `Δar1_diff = +0.1244 ± 0.0017`, `Δvar_rat = +0.6331 ± 0.0119`; `AMZ` `Δar1_diff = +0.0633 ± 0.0014`, `Δvar_rat = +0.3288 ± 0.0076`), and small negative paired shifts on stabilized `GIS` under `CLAMP` (reaching `Δar1_diff = -0.0280 ± 0.0008`, `Δvar_rat = -0.1708 ± 0.0049` at `k = 0.5`) and `MON` at `k = 0.1` (`CLAMP`: `-0.0508 ± 0.0015`, `HEAV0`: `-0.0479 ± 0.0015`, where the shifted uncoupled window extends past `MON`'s own tipping point). Full 5-element, 2-kernel, `k = 0..0.5` results including `k0_own` and `window_shift_k0` are in `data/rev2_out.json`. *(Note: `rev1_out.json` already reported `AMOC` `kt_var: +0.0318 -> +0.0569`, `kt_ar1: +0.0221 -> +0.0452` at `HEAV0, k = 0.5`, which match `k0_matched` identically to `0.0000`.)*
5. **Coupling-kernel-dependent overshoot "AMOC-induced GIS rescue" (`exp6_overshoot` & `overshoot_modes`, `T_end = 1.0`, `rate = 0.006`, `N = 512`):**
   - At `T_peak = 2.2`, `CLAMP (k = 0.5, b = 1)` cuts irreversible GIS collapse from **`97.1%` (`k = 0`) → `50.2%`** (`P(GIS survives | AMOC tips) = 47.7%`, with `38.1%` recovering *after* crossing `x_c`), nearly double `b = 0` (`25.4%`), at the cost of **`95.9%`** locked-in AMOC/WAIS/AMZ collapse. Under `HEAV0`, rescue collapses to **`0.2%`** (AMOC tips only after GIS crosses `x = 0`).
   - At `T_peak = 2.6, k = 0.5, b = 1`, flipping `AMOC -> MON` (`MONPOS`) swings irreversible monsoon collapse from **`0.4%` → `99.6%` (`+99.2 pp`)**.

## Repository Layout & Reproduction

- `src/pc1185_suite.cpp`, `src/pc1185_extra.cpp`, `src/pc1185_rev1.cpp`, `src/pc1185_rev2.cpp`: C++17 OpenMP simulation suites (`g++ -O3 -std=c++17 -fopenmp`). `pc1185_rev1.cpp` implements the Revision 1 high-`N` crossing-definition comparison (`N = 2048`), uncoupled/pre-driver EWS controls (`N = 2000`), and high-`N` matched-`tau_i` EWS (`N = 2048`). `pc1185_rev2.cpp` implements the Revision 2 CRN-paired uncoupled (`k = 0`) matched-window controls for all 5 elements, both kernels (`CLAMP`, `HEAV0`), and `k = 0..0.5` in both `ews_matched_tau_controls` (`N = 2048`, `rate = 0.003`) and `exp5_victim_controls` (`N = 2000`, `rate = 0.006`).
- `src/solve_fixed.cpp`: Minimal repaired standalone PC-1185 solver (fixed `small` ramp rate, exact `MU_C`, Heun/EM, `x_s`/`x_c`/`0` crossings, kernel & `MON`-sign flags, independent/CRN seeding).
- `data/pc1185_archive_summary.json`, `data/suite_out.json`, `data/extra_out.json`, `data/rev1_out.json`, `data/rev2_out.json`, `data/manifest.json`: Strict RFC 8259 JSON datasets and SHA-256 manifest.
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
