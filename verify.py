#!/usr/bin/env python3
"""Pure-stdlib verification script for the PC-1185 coupled tipping SDE audit."""
import hashlib
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
MU_C = 2.0 / (3.0 * math.sqrt(3.0))
X_C = -1.0 / math.sqrt(3.0)
AIRY_A1 = 2.338107410459767


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def potential(x: float, mu: float) -> float:
    return 0.25 * x**4 - 0.5 * x**2 - mu * x


def cubic_roots(mu: float):
    th = math.acos(max(-1.0, min(1.0, mu / MU_C))) / 3.0
    xm = (2.0 / math.sqrt(3.0)) * math.cos(th + 2.0 * math.pi / 3.0)
    xs = (2.0 / math.sqrt(3.0)) * math.cos(th - 2.0 * math.pi / 3.0)
    xp = (2.0 / math.sqrt(3.0)) * math.cos(th)
    return xm, xs, xp


def kramers_mfpt(mu: float, sigma: float, tau: float) -> float:
    xm, xs, _ = cubic_roots(mu)
    dv = potential(xs, mu) - potential(xm, mu)
    vpp_m = 3.0 * xm * xm - 1.0
    vpp_s = 1.0 - 3.0 * xs * xs
    return tau * (2.0 * math.pi / math.sqrt(vpp_m * vpp_s)) * math.exp(2.0 * dv / (sigma * sigma))


def pontryagin_mfpt(mu: float, sigma: float, tau: float, x_tgt: float = 0.2, n_grid: int = 2000) -> float:
    xm, _, _ = cubic_roots(mu)
    D = 0.5 * sigma * sigma
    zmin = -2.2
    ys = [zmin + (x_tgt - zmin) * i / n_grid for i in range(n_grid + 1)]
    dz = (x_tgt - zmin) / n_grid
    V0 = potential(xm, mu)
    vvals = [(potential(y, mu) - V0) / D for y in ys]
    cum = [0.0] * (n_grid + 1)
    for i in range(1, n_grid + 1):
        cum[i] = cum[i - 1] + 0.5 * dz * (math.exp(-vvals[i - 1]) + math.exp(-vvals[i]))
    tot = 0.0
    for i in range(1, n_grid + 1):
        if ys[i] <= xm:
            continue
        y0 = max(ys[i - 1], xm)
        f0 = math.exp(vvals[i - 1]) * cum[i - 1]
        f1 = math.exp(vvals[i]) * cum[i]
        tot += 0.5 * (ys[i] - y0) * (f0 + f1)
    return tau * tot / D


def load_strict_json(path: str):
    def bad_const(tok):
        raise ValueError(f"Non-RFC8259 JSON constant {tok!r} in {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f, parse_constant=bad_const)


def main() -> int:
    # 1. Manifest SHA-256 verification
    manifest = load_strict_json(os.path.join(ROOT, "data", "manifest.json"))
    for rel, expected_sha in sorted(manifest["files"].items()):
        fp = os.path.join(ROOT, rel)
        assert os.path.isfile(fp), f"Missing file in manifest: {rel}"
        actual = sha256_file(fp)
        assert actual == expected_sha, f"SHA-256 mismatch for {rel}: {actual} != {expected_sha}"
    print(f"[PASS] manifest: {len(manifest['files'])} files SHA-256 verified")

    arch = load_strict_json(os.path.join(ROOT, "data", "pc1185_archive_summary.json"))
    suite = load_strict_json(os.path.join(ROOT, "data", "suite_out.json"))
    extra = load_strict_json(os.path.join(ROOT, "data", "extra_out.json"))
    rev1 = load_strict_json(os.path.join(ROOT, "data", "rev1_out.json"))
    rev2 = load_strict_json(os.path.join(ROOT, "data", "rev2_out.json"))

    # 2. Analytic fold normal-form identity & cubic roots
    rel_mu_err = abs(0.3849 - MU_C) / MU_C
    assert 4.6e-7 < rel_mu_err < 4.7e-7, f"Unexpected mu_c truncation rel err: {rel_mu_err}"
    for mu in (0.0, 0.15, 0.26, 0.34):
        xm, xs, xp = cubic_roots(mu)
        for root in (xm, xs, xp):
            assert abs(root**3 - root - mu) < 1e-13, f"Cubic residual failed for mu={mu}"
        assert xm < X_C < xs <= 1e-13 and xp > 0.0
    print(f"[PASS] fold_normal_form: MU_C={MU_C:.12f}, rel_trunc_err={rel_mu_err:.3e}")

    # 3. Archive summary integrity
    assert arch["n_shards"] == 4 and arch["total_runs"] == 16384 and arch["total_failed"] == 0
    assert sum(s["n_rows"] for s in arch["shards"]) == 16384
    assert arch["exact_threshold_pairing_across_cases"] == 2048
    assert arch["exact_k0_b0_b1_identity"] is True
    assert arch["max_firstcrossing_quantization_err_steps"] < 1e-3
    cases = {c["case"]: c for c in arch["cases"]}
    assert cases[0]["cens"][2] == 20 and cases[3]["cens"][4] == 1 and cases[7]["cens"][4] == 1
    assert abs(cases[0]["amoc_lt_gis"] / 2048 - 12 / 2048) < 1e-12
    assert cases[7]["amoc_lt_gis"] == 448
    assert cases[7]["wais_lt_mon"] == 1925
    assert cases[3]["first_cnt"][3] == 3 and cases[7]["first_cnt"][3] == 3
    q0 = arch["witness_quick_rep0"]["c0_r0"]["firstCrossing"]
    p0 = arch["witness_prod_rep0"]["c0_r0"]["firstCrossing"]
    assert q0[0] > 4.9 and p0[0] < 2.4 and q0[2] == -1 and p0[2] > 3.5
    print(
        f"[PASS] archive: 4 shards x 4096 = 16384 runs, 0 failed, pairing=2048/2048, "
        f"P(AMOC<GIS) c0={cases[0]['amoc_lt_gis']}/2048 c7={cases[7]['amoc_lt_gis']}/2048, "
        f"P(WAIS<MON) c7={cases[7]['wais_lt_mon']}/2048, quick_GIS={q0[0]} vs prod_GIS={p0[0]}"
    )

    # 4. Exp 1: Kramers & exact Pontryagin MFPT equipartition across tau in {1,3,5,9,12}
    ratios_k, ratios_p = [], []
    for row in suite["exp1_kramers"]:
        k_th = kramers_mfpt(row["mu"], row["sigma"], row["tau"])
        assert abs(k_th - row["theory_mfpt"]) / k_th < 1e-8
        p_th = pontryagin_mfpt(row["mu"], row["sigma"], row["tau"])
        rk = row["sim_mfpt"] / k_th
        rp = row["sim_mfpt"] / p_th
        assert 0.85 < rp < 1.15, f"Pontryagin mismatch {rp} at mu={row['mu']}, tau={row['tau']}"
        ratios_k.append(rk)
        ratios_p.append(rp)
    print(
        f"[PASS] exp1_kramers: n={len(ratios_p)} (mu,tau) points, "
        f"sim/pont in [{min(ratios_p):.3f}, {max(ratios_p):.3f}], "
        f"sim/kramers in [{min(ratios_k):.3f}, {max(ratios_k):.3f}]"
    )

    # 5. Exp 2a: Berglund-Gentz slow-passage scaling exponent & independent pure-Python ODE check
    pts = [r for r in suite["exp2_slow_passage"] if r["dT_c"] is not None and r["tau_rate"] < 0.15]
    lx = [math.log(r["tau_rate"]) for r in pts]
    ly = [math.log(r["dT_c"]) for r in pts]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    slope = sum((x - mx) * (y - my) for x, y in zip(lx, ly)) / sum((x - mx) ** 2 for x in lx)
    assert abs(slope - 2.0 / 3.0) < 0.015, f"Unexpected BG slope: {slope}"
    bg_coeff = AIRY_A1 * (1.5 ** (1.0 / 3.0))
    # Independent pure-Python Heun check for (rate=0.006, tau=1.0, T0=1.5)
    dt_py = 0.01
    n_py = 100000
    x_py = -1.0
    tc_py = t0_py = -1.0
    for j in range(n_py):
        T = 6.0 * j / n_py
        Tn = 6.0 * (j + 1) / n_py
        f1 = x_py - x_py**3 + MU_C * T / 1.5
        xp = x_py + dt_py * f1
        f2 = xp - xp**3 + MU_C * Tn / 1.5
        x_py += 0.5 * dt_py * (f1 + f2)
        if x_py > X_C and tc_py < 0:
            tc_py = T
        if x_py > 0.0 and t0_py < 0:
            t0_py = T
            break
    ref_row = [r for r in suite["exp2_slow_passage"] if abs(r["rate"] - 0.006) < 1e-9 and r["tau"] == 1.0][0]
    assert abs((tc_py - 1.5) - ref_row["dT_c"]) < 1e-4
    assert abs((t0_py - 1.5) - ref_row["dT_0"]) < 1e-4
    print(
        f"[PASS] exp2_slow_passage: exponent={slope:.4f} (exact 2/3=0.6667), "
        f"BG_coeff={bg_coeff:.5f}, py_check dT_c={tc_py-1.5:.4f} dT_0={t0_py-1.5:.4f}"
    )

    # 6. Exp 2b: EM vs Heun convergence
    conv = sorted(suite["exp2_dt_convergence"], key=lambda r: r["dt"])
    assert len(conv) == 4
    for i in range(5):
        assert conv[0]["em_end_L1"][i] < conv[-1]["em_end_L1"][i] * 0.2
        assert conv[0]["heun_end_L1"][i] < conv[-1]["heun_end_L1"][i] * 0.2
    # At dt=0.025, Heun bias magnitude < EM bias magnitude for all 5 elements
    c25 = [r for r in conv if abs(r["dt"] - 0.025) < 1e-9][0]
    for i in range(5):
        assert abs(c25["heun_hit0_bias"][i]) < abs(c25["em_hit0_bias"][i])
    print(
        f"[PASS] exp2_dt_convergence: dt=0.025 EM_bias={[round(x,5) for x in c25['em_hit0_bias']]} "
        f"vs HEUN_bias={[round(x,5) for x in c25['heun_hit0_bias']]}"
    )

    # 7. Exp 3: Static coupled fold & stochastic ablation
    stat = {(r["mode"], round(r["k"], 1), r["b"]): r for r in suite["exp3_static_thresholds"]}
    assert abs(stat[(1, 0.5, 1)]["stat_hitc"][4] - 4.170) < 0.005
    assert abs(stat[(2, 0.5, 1)]["stat_hitc"][4] - 4.412) < 0.005
    assert abs(stat[(5, 0.5, 1)]["stat_hitc"][4] - 1.831) < 0.005
    ab = {(r["mode"], round(r["k"], 1), r["b"]): r for r in suite["exp3_stochastic_ablation"]}
    p_ag_clamp = ab[(1, 0.5, 1)]["P_amoc_lt_gis"]
    p_ag_heav0 = ab[(3, 0.5, 1)]["P_amoc_lt_gis"]
    p_ag_heavc = ab[(4, 0.5, 1)]["P_amoc_lt_gis"]
    assert p_ag_heav0 < 0.02 and p_ag_clamp > 0.70 and p_ag_heavc > 0.99
    span_arch = ab[(1, 0.5, 0)]["span_mean"]
    span_mpos = ab[(5, 0.5, 0)]["span_mean"]
    assert span_arch / span_mpos > 4.4
    assert ab[(6, 0.3, 1)]["P_amoc_lt_gis"] > 0.80
    assert ab[(7, 0.0, 0)]["hit0_mean"][2] > ab[(1, 0.0, 0)]["hit0_mean"][2] + 0.05
    print(
        f"[PASS] exp3_ablation: P(A<G) k=0.5,b=1 HEAV0={p_ag_heav0:.3f} CLAMP={p_ag_clamp:.3f} "
        f"HEAVC={p_ag_heavc:.3f}; MONPOS span ratio(b=0)={span_arch/span_mpos:.2f}x; "
        f"REALT P(A<G)={ab[(6,0.3,1)]['P_amoc_lt_gis']:.3f}"
    )

    # 8. Exp 4 & extra bipolar seesaw non-monotonicity + non-local GIS amplification
    bf = {round(r["k"], 2): r for r in extra["bipolar_fine"]}
    assert abs(bf[0.10]["d0_mean"][1]) > abs(bf[0.25]["d0_mean"][1]) * 2.0
    assert abs(bf[0.50]["d0_mean"][1]) > abs(bf[0.25]["d0_mean"][1]) * 2.5
    assert bf[0.50]["d0_mean"][0] > abs(bf[0.50]["d0_mean"][1]) * 3.0
    print(
        f"[PASS] bipolar_fine: dAMOC k=0.10:{bf[0.10]['d0_mean'][1]:+.5f}, "
        f"k=0.25:{bf[0.25]['d0_mean'][1]:+.5f}, k=0.50:{bf[0.50]['d0_mean'][1]:+.5f}; "
        f"dGIS k=0.50:{bf[0.50]['d0_mean'][0]:+.5f}"
    )

    # 9. Exp 5 & extra matched-tau EWS (archival raw outputs; see checks 12-13 for Revision 1 controls & N>=2000)
    ews = {(r["mode"], round(r["k"], 1)): r for r in suite["exp5_ews"]}
    assert ews[(1, 0.0)]["kt_drv_var"][0] < -0.25 and ews[(1, 0.1)]["kt_drv_var"][0] > 0.40
    assert ews[(1, 0.0)]["kt_drv_var"][1] < -0.10 and ews[(1, 0.4)]["kt_drv_var"][1] > 0.45
    assert ews[(3, 0.3)]["xcorr_end"][2] > 0.50
    em = {(r["mode"], round(r["k"], 1)): r for r in extra["ews_matched_tau"]}
    assert em[(0, 0.0)]["ar1_diff"][1] > 0.24 and em[(1, 0.5)]["ar1_diff"][1] < 0.14
    assert em[(1, 0.5)]["kt_ar1"][1] < 0.02
    print(
        f"[PASS] exp5_ews_archive: raw_N256 kt_drv_var(GIS->AMOC) {ews[(1,0.0)]['kt_drv_var'][0]:+.3f}->{ews[(1,0.1)]['kt_drv_var'][0]:+.3f} (superseded by rev1/rev2), "
        f"xcorr_max={ews[(3,0.3)]['xcorr_end'][2]:.3f}, "
        f"raw_N192 matched-tau HEAV0 AMOC ar1_diff {em[(0,0.0)]['ar1_diff'][1]:.3f}->{em[(1,0.5)]['ar1_diff'][1]:.3f} (superseded by rev1/rev2)"
    )

    # 10. Exp 6 & extra overshoot GIS rescue
    om = {(round(r["Tp"], 1), r["mode"], round(r["k"], 1), r["b"]): r for r in extra["overshoot_modes"]}
    g_k0 = om[(2.2, 0, 0.0, 0)]["end_tip"][0]
    g_b0 = om[(2.2, 0, 0.5, 0)]
    g_b1 = om[(2.2, 0, 0.5, 1)]
    g_hv = om[(2.2, 1, 0.5, 1)]
    r_b0 = g_b0["gis_ok_atip"] / g_b0["atip"]
    r_b1 = g_b1["gis_ok_atip"] / g_b1["atip"]
    r_hv = g_hv["gis_ok_atip"] / g_hv["atip"]
    assert g_k0 > 0.95 and 0.48 < g_b1["end_tip"][0] < 0.52
    assert r_b1 > 0.45 and r_b0 < 0.27 and r_hv < 0.01
    m_c = om[(2.6, 0, 0.5, 1)]["end_tip"][4]
    m_p = om[(2.6, 2, 0.5, 1)]["end_tip"][4]
    assert m_c < 0.01 and m_p > 0.99
    print(
        f"[PASS] exp6_overshoot: Tp=2.2 GIS end_tip k=0:{g_k0:.3f}->k=0.5,b=1:{g_b1['end_tip'][0]:.3f}; "
        f"P(GIS_ok|AMOC_tip) b=0:{r_b0:.3f}, b=1:{r_b1:.3f}, HEAV0:{r_hv:.3f}; "
        f"Tp=2.6 MON {m_c:.3f}->{m_p:.3f}"
    )

    # 11. Revision 1 Point 1: crossing-definition dependence (x=0 vs x_c vs x_s, N=2048)
    cd = {(r["mode"], round(r["k"], 1), r["b"]): r for r in rev1["crossing_defs"]}
    assert cd[(1, 0.5, 1)]["N"] == 2048
    hv = cd[(3, 0.5, 1)]
    cl = cd[(1, 0.5, 1)]
    hc = cd[(4, 0.5, 1)]
    rt = cd[(6, 0.5, 1)]
    assert hv["P0_amoc_lt_gis"] < 0.02 and hv["Pc_amoc_lt_gis"] < 0.02
    assert 0.68 < cl["P0_amoc_lt_gis"] < 0.75 and 0.22 < cl["Pc_amoc_lt_gis"] < 0.31
    assert hc["P0_amoc_lt_gis"] > 0.99 and hc["Pc_amoc_lt_gis"] < 0.02
    assert hc["P_joint_gc_first_a0_first"] > 0.98 and cl["P_joint_gc_first_a0_first"] > 0.42
    assert hc["hitc_mean"][0] < hc["hitc_mean"][1] and hc["P0_amz_first"] > 0.08 and hc["Pc_amz_first"] == 0.0
    assert rt["Pc_amoc_lt_gis"] > 0.58 and rt["P0_amoc_lt_gis"] > 0.99
    span0_ratio = cd[(1, 0.5, 0)]["span0_mean"] / cd[(5, 0.5, 0)]["span0_mean"]
    spanc_ratio = cd[(1, 0.5, 0)]["spanc_mean"] / cd[(5, 0.5, 0)]["spanc_mean"]
    assert span0_ratio > 4.4 and spanc_ratio > 4.3
    print(
        f"[PASS] rev1_crossing_defs: N=2048 k=0.5,b=1 P0/Pc(A<G) "
        f"HEAV0={hv['P0_amoc_lt_gis']:.4f}/{hv['Pc_amoc_lt_gis']:.4f}, "
        f"CLAMP={cl['P0_amoc_lt_gis']:.4f}/{cl['Pc_amoc_lt_gis']:.4f}, "
        f"HEAVC={hc['P0_amoc_lt_gis']:.4f}/{hc['Pc_amoc_lt_gis']:.4f}, "
        f"REALT={rt['P0_amoc_lt_gis']:.4f}/{rt['Pc_amoc_lt_gis']:.4f}; "
        f"MONPOS_span(b=0) x0={span0_ratio:.2f}x xc={spanc_ratio:.2f}x"
    )

    # 12. Revision 1 Point 2: uncoupled (k=0) matched-window & pre-driver EWS controls (N=2000)
    ec = {(r["mode"], round(r["k"], 1)): r for r in rev1["ews_driver_controls"]}
    ga = ec[(1, 0.1)]
    aw = ec[(1, 0.4)]
    az = ec[(3, 0.3)]
    assert ga["N"] == 2000 and aw["N"] == 2000
    assert ga["windows"]["vic_c"]["frac_drv_in_win"][0] > 0.99
    assert aw["windows"]["vic_c"]["frac_drv_in_win"][1] > 0.99
    assert ga["windows"]["pre_c"]["frac_drv_in_win"][0] == 0.0
    assert aw["windows"]["pre_c"]["frac_drv_in_win"][1] == 0.0
    assert abs(ga["paired_diffs"]["vic_minus_k0_drvalign"]["kt_dv"][0]) < 0.02
    assert abs(ga["paired_diffs"]["pre_minus_k0_matched"]["kt_dv"][0]) < 0.005
    assert aw["windows"]["vic_k0_drvalign"]["kt_dv"][1] > 0.30
    assert 0.12 < aw["paired_diffs"]["vic_minus_k0_drvalign"]["kt_dv"][1] < 0.19
    assert 0.09 < aw["paired_diffs"]["pre_minus_k0_matched"]["kt_dv"][1] < 0.13
    assert az["windows"]["vic_c"]["xc_end"][2] > 0.50 and az["paired_diffs"]["pre_minus_k0_matched"]["xc_end"][2] < 0.01
    print(
        f"[PASS] rev1_ews_controls: N=2000 GIS->AMOC(k=0.1) vic={ga['windows']['vic_c']['kt_dv'][0]:+.4f} "
        f"vs k0_mat={ga['windows']['vic_k0_matched']['kt_dv'][0]:+.4f} "
        f"pre_d={ga['paired_diffs']['pre_minus_k0_matched']['kt_dv'][0]:+.4f}; "
        f"AMOC->WAIS(k=0.4) vic={aw['windows']['vic_c']['kt_dv'][1]:+.4f} "
        f"vs k0_aln={aw['windows']['vic_k0_drvalign']['kt_dv'][1]:+.4f} "
        f"pre_d={aw['paired_diffs']['pre_minus_k0_matched']['kt_dv'][1]:+.4f}; "
        f"AMOC->AMZ(HEAV0,k=0.3) xc vic={az['windows']['vic_c']['xc_end'][2]:.4f} pre_d={az['paired_diffs']['pre_minus_k0_matched']['xc_end'][2]:+.4f}"
    )

    # 13. Revision 1 Point 3: matched-tau EWS at N=2048 raw vs k0_own (HEAV0 amplitude drop superseded by rev2 check 14)
    mt = {(r["mode"], round(r["k"], 1)): r for r in rev1["ews_matched_tau_highn"]}
    m0 = mt[(0, 0.0)]
    m5 = mt[(1, 0.5)]
    m3 = mt[(1, 0.3)]
    assert m0["N"] == 2048 and m5["N"] == 2048
    assert m5["kt_ar1"][1] > m0["kt_ar1"][1] and m5["kt_var"][1] > m0["kt_var"][1]
    z_ar1_diff = (m5["ar1_diff"][1] - m0["ar1_diff"][1]) / math.sqrt(m5["ar1_diff_se"][1] ** 2 + m0["ar1_diff_se"][1] ** 2)
    z_var_rat = (m5["var_rat"][1] - m0["var_rat"][1]) / math.sqrt(m5["var_rat_se"][1] ** 2 + m0["var_rat_se"][1] ** 2)
    z_amz_ad = (m5["ar1_diff"][3] - m0["ar1_diff"][3]) / math.sqrt(m5["ar1_diff_se"][3] ** 2 + m0["ar1_diff_se"][3] ** 2)
    assert z_ar1_diff < -10.0 and z_var_rat < -12.0 and z_amz_ad < -12.0
    assert m3["ar1_diff"][3] > m0["ar1_diff"][3] + 0.03
    print(
        f"[PASS] rev1_ews_matched_tau_raw: N=2048 AMOC kt_ar1 {m0['kt_ar1'][1]:+.4f}±{m0['kt_ar1_se'][1]:.4f}->{m5['kt_ar1'][1]:+.4f}±{m5['kt_ar1_se'][1]:.4f}, "
        f"kt_var {m0['kt_var'][1]:+.4f}±{m0['kt_var_se'][1]:.4f}->{m5['kt_var'][1]:+.4f}±{m5['kt_var_se'][1]:.4f}, "
        f"ar1_diff {m0['ar1_diff'][1]:+.4f}->{m5['ar1_diff'][1]:+.4f} (vs k0_own; see rev2 check 14)"
    )

    # 14. Revision 2: CRN-paired k=0 matched-window controls for matched-tau EWS (N=2048)
    r2mt = {(r["mode"], round(r["k"], 1)): r for r in rev2["ews_matched_tau_controls"]}
    assert len(r2mt) == 11
    for key, r1_row in mt.items():
        r2_row = r2mt[key]
        assert r2_row["N"] == 2048 and r2_row["coupled"]["valid"] == r1_row["valid"]
        assert r2_row["k0_matched"]["valid"] == r2_row["coupled"]["valid"]
        for fld in ("kt_var", "kt_var_se", "kt_ar1", "kt_ar1_se", "var_rat", "var_rat_se",
                    "ar1_diff", "ar1_diff_se", "var_base", "var_end", "ar1_base", "ar1_end"):
            for i in range(5):
                assert abs(r2_row["coupled"][fld][i] - r1_row[fld][i]) < 1e-6, f"rev1/rev2 mismatch {key} {fld}[{i}]"
        for i in range(5):
            if r2_row["coupled"]["valid"][i] == r2_row["k0_own"]["valid"][i] == r2_row["paired_diff_own"]["valid"][i]:
                for fld in ("kt_var", "kt_ar1", "var_rat", "ar1_diff"):
                    lhs = r2_row["paired_diff_own"][fld][i]
                    rhs = r2_row["paired_diff_matched"][fld][i] + r2_row["window_shift_k0"][fld][i]
                    assert abs(lhs - rhs) < 1e-6, f"decomp mismatch {key} {fld}[{i}]"
    for i in range(5):
        for fld in ("kt_var", "kt_ar1", "var_rat", "ar1_diff"):
            assert r2mt[(0, 0.0)]["paired_diff_matched"][fld][i] == 0.0
    h5 = r2mt[(1, 0.5)]
    h3 = r2mt[(1, 0.3)]
    c5 = r2mt[(0, 0.5)]
    assert h5["frac_drv_nz_by_end"][1] == 0.0 and h5["frac_exact_match_win"][1] == 1.0
    for fld in ("kt_var", "kt_ar1", "var_rat", "ar1_diff"):
        assert h5["paired_diff_matched"][fld][1] == 0.0
    assert abs(h3["paired_diff_matched"]["ar1_diff"][1]) < 0.002
    assert h3["paired_diff_matched"]["var_rat"][1] < 0.03
    assert -0.005 < h5["paired_diff_matched"]["ar1_diff"][3] < 0.005
    assert h5["paired_diff_matched"]["var_rat"][3] > 0.0
    assert h3["frac_drv_nz_by_end"][3] > 0.80
    assert h3["paired_diff_matched"]["ar1_diff"][3] > 0.12 and h3["paired_diff_matched"]["var_rat"][3] > 0.80
    assert c5["paired_diff_matched"]["ar1_diff"][1] > 0.10 and c5["paired_diff_matched"]["var_rat"][1] > 0.50
    assert c5["paired_diff_matched"]["ar1_diff"][0] < -0.02
    print(
        f"[PASS] rev2_ews_matched_tau_controls: exact rev1 match; HEAV0 k=0.5 AMOC drv_nz={h5['frac_drv_nz_by_end'][1]:.3f} "
        f"d_ad={h5['paired_diff_matched']['ar1_diff'][1]:+.4f} d_vr={h5['paired_diff_matched']['var_rat'][1]:+.4f}; "
        f"AMZ HEAV0 k=0.5 d_ad={h5['paired_diff_matched']['ar1_diff'][3]:+.4f}±{h5['paired_diff_matched']['ar1_diff_se'][3]:.4f}, "
        f"k=0.3 d_ad={h3['paired_diff_matched']['ar1_diff'][3]:+.4f}±{h3['paired_diff_matched']['ar1_diff_se'][3]:.4f}; "
        f"CLAMP k=0.5 AMOC d_ad={c5['paired_diff_matched']['ar1_diff'][1]:+.4f}±{c5['paired_diff_matched']['ar1_diff_se'][1]:.4f}"
    )

    # 15. Revision 2: CRN-paired k=0 matched-window controls for W=40 crossing-anchored exp5 victim EWS (N=2000)
    r2e5 = {(r["mode"], round(r["k"], 1)): r for r in rev2["exp5_victim_controls"]}
    assert len(r2e5) == 9
    for i in range(5):
        assert r2e5[(1, 0.0)]["paired_diff_matched"]["kt_var"][i] == 0.0
    ec4 = r2e5[(1, 0.4)]
    eh4 = r2e5[(3, 0.4)]
    assert ec4["N"] == 2000 and eh4["N"] == 2000
    assert 0.09 < ec4["paired_diff_matched"]["kt_var"][1] < 0.13
    assert 0.07 < ec4["paired_diff_matched"]["kt_var"][2] < 0.12
    assert abs(eh4["paired_diff_matched"]["kt_var"][1]) < 0.001 and eh4["frac_exact_match_win"][1] > 0.99
    assert eh4["paired_diff_matched"]["kt_var"][2] > 0.14
    print(
        f"[PASS] rev2_exp5_victim_controls: N=2000 k=0.4 kt_var paired_d "
        f"CLAMP AMOC={ec4['paired_diff_matched']['kt_var'][1]:+.4f} WAIS={ec4['paired_diff_matched']['kt_var'][2]:+.4f}; "
        f"HEAV0 AMOC={eh4['paired_diff_matched']['kt_var'][1]:+.4f} (ex={eh4['frac_exact_match_win'][1]:.3f}) "
        f"WAIS={eh4['paired_diff_matched']['kt_var'][2]:+.4f}"
    )

    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
