#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

using namespace std;

static constexpr double MU_C = 2.0 / (3.0 * 1.7320508075688772935274463415059);
static constexpr double X_C = -1.0 / 1.7320508075688772935274463415059;

enum Mode {
    CLAMP_ARCH = 0,
    CLAMP_EXACT = 1,
    UNCLAMP = 2,
    HEAV0 = 3,
    HEAVC = 4,
    CLAMP_MONPOS = 5,
    CLAMP_REALT = 6
};

struct Stats {
    int n = 0;
    double s = 0.0, s2 = 0.0;
    void add(double v) {
        if (!std::isfinite(v)) return;
        n++;
        s += v;
        s2 += v * v;
    }
    double mean() const { return n ? s / n : 0.0; }
    double se() const {
        if (n < 2) return 0.0;
        double m = s / n;
        return sqrt(max(0.0, s2 / n - m * m) * n / (n - 1.0) / n);
    }
};

static inline void compute_drive(const array<double,5>& x, int b, int mode, array<double,5>& drive) {
    array<double,5> y{};
    for (int i = 0; i < 5; i++) {
        if (mode == UNCLAMP) y[i] = 0.5 * (x[i] + 1.0);
        else if (mode == HEAV0) y[i] = (x[i] > 0.0) ? 1.0 : 0.0;
        else if (mode == HEAVC) y[i] = (x[i] > X_C) ? 1.0 : 0.0;
        else y[i] = clamp(0.5 * (x[i] + 1.0), 0.0, 1.0);
    }
    double mon_sgn = (mode == CLAMP_MONPOS) ? 0.3 : -0.3;
    drive[0] = -0.5 * y[1];
    drive[1] = y[0] + (b ? 0.5 : -0.5) * y[2];
    drive[2] = 0.6 * y[1];
    drive[3] = 0.7 * y[1] + 0.3 * y[4];
    drive[4] = mon_sgn * y[1];
}

static inline double kendall_tau_suite(const vector<double>& y) {
    int m = (int)y.size();
    if (m < 5) return NAN;
    vector<double> ys;
    if (m > 200) {
        int step = max(1, m / 200);
        for (int i = 0; i < m; i += step) ys.push_back(y[i]);
    } else {
        ys = y;
    }
    int k = (int)ys.size();
    long long c = 0, dc = 0;
    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; j++) {
            double d = ys[j] - ys[i];
            if (d > 0) c++;
            else if (d < 0) dc++;
        }
    }
    return (c + dc) ? double(c - dc) / double(c + dc) : 0.0;
}

static inline double kendall_tau_extra(const vector<double>& y) {
    int m = (int)y.size();
    if (m < 5) return NAN;
    int step = max(1, m / 120);
    vector<double> ys;
    for (int i = 0; i < m; i += step) ys.push_back(y[i]);
    int k = (int)ys.size();
    long long c = 0, dc = 0;
    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; j++) {
            if (ys[j] > ys[i]) c++;
            else if (ys[j] < ys[i]) dc++;
        }
    }
    return (c + dc) ? double(c - dc) / double(c + dc) : 0.0;
}

static inline void detrend_stats(const vector<double>& x, int start, int W, int lag,
                                 double& var, double& ar1, vector<double>& res) {
    res.resize(W);
    double mx = 0.5 * (W - 1), my = 0.0;
    for (int i = 0; i < W; i++) my += x[start + i];
    my /= W;
    double sxy = 0.0, sxx = 0.0;
    for (int i = 0; i < W; i++) {
        double dx = i - mx;
        sxy += dx * (x[start + i] - my);
        sxx += dx * dx;
    }
    double sl = sxy / sxx, ic = my - sl * mx;
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < W; i++) {
        double r = x[start + i] - (ic + sl * i);
        res[i] = r;
        m1 += r;
    }
    m1 /= W;
    for (int i = 0; i < W; i++) {
        res[i] -= m1;
        m2 += res[i] * res[i];
    }
    var = m2 / W;
    double c1 = 0.0, v0 = 0.0, v1 = 0.0;
    for (int i = 0; i < W - lag; i++) {
        c1 += res[i] * res[i + lag];
        v0 += res[i] * res[i];
        v1 += res[i + lag] * res[i + lag];
    }
    ar1 = (v0 > 1e-24 && v1 > 1e-24) ? c1 / sqrt(v0 * v1) : 0.0;
}

static inline double safe_val(double v) { return std::isfinite(v) ? v : 0.0; }

static void write_arr(ofstream& out, const array<double,5>& a) {
    out << "[";
    for (int i = 0; i < 5; i++) out << (i ? "," : "") << safe_val(a[i]);
    out << "]";
}

static void write_iarr(ofstream& out, const array<int,5>& a) {
    out << "[";
    for (int i = 0; i < 5; i++) out << (i ? "," : "") << a[i];
    out << "]";
}

struct EwsWin {
    bool ok = false;
    double kv = 0.0, ka = 0.0, vr = 0.0, ad = 0.0;
    double vb = 0.0, ab = 0.0, ve = 0.0, ae = 0.0;
    double st_T = 0.0, end_T = 0.0;
};

static EwsWin eval_ews_win(const vector<double>& ts, int Wi, int lagi, int sti, int endi, int stepi,
                           double Tmax, int n_samp, bool use_extra_kt, size_t min_pts, vector<double>& rtmp) {
    EwsWin out;
    if (endi < Wi + 20 || endi > n_samp) return out;
    double vb = 0.0, ab = 0.0;
    detrend_stats(ts, 0, Wi, lagi, vb, ab, rtmp);
    vector<double> vs, as;
    for (int s = sti; s <= endi - Wi; s += stepi) {
        double v = 0.0, a = 0.0;
        detrend_stats(ts, s, Wi, lagi, v, a, rtmp);
        vs.push_back(v);
        as.push_back(a);
    }
    if (vs.size() < min_pts) return out;
    out.ok = true;
    out.kv = use_extra_kt ? kendall_tau_extra(vs) : kendall_tau_suite(vs);
    out.ka = use_extra_kt ? kendall_tau_extra(as) : kendall_tau_suite(as);
    out.vb = vb;
    out.ab = ab;
    out.ve = vs.back();
    out.ae = as.back();
    out.vr = vs.back() / max(1e-12, vb);
    out.ad = as.back() - ab;
    out.st_T = Tmax * sti / n_samp;
    out.end_T = Tmax * endi / n_samp;
    return out;
}

struct ElemStats {
    array<int,5> valid{};
    array<Stats,5> kv, ka, vr, ad, vb, ab, ve, ae, stT, enT;
    void add(int i, const EwsWin& w) {
        if (!w.ok) return;
        valid[i]++;
        kv[i].add(w.kv);
        ka[i].add(w.ka);
        vr[i].add(w.vr);
        ad[i].add(w.ad);
        vb[i].add(w.vb);
        ab[i].add(w.ab);
        ve[i].add(w.ve);
        ae[i].add(w.ae);
        stT[i].add(w.st_T);
        enT[i].add(w.end_T);
    }
    void write(ofstream& out) const {
        auto m = [](const array<Stats,5>& a) { array<double,5> o{}; for (int i=0;i<5;i++) o[i]=a[i].mean(); return o; };
        auto s = [](const array<Stats,5>& a) { array<double,5> o{}; for (int i=0;i<5;i++) o[i]=a[i].se(); return o; };
        out << "{\"valid\":"; write_iarr(out, valid);
        out << ",\"kt_var\":"; write_arr(out, m(kv));
        out << ",\"kt_var_se\":"; write_arr(out, s(kv));
        out << ",\"kt_ar1\":"; write_arr(out, m(ka));
        out << ",\"kt_ar1_se\":"; write_arr(out, s(ka));
        out << ",\"var_rat\":"; write_arr(out, m(vr));
        out << ",\"var_rat_se\":"; write_arr(out, s(vr));
        out << ",\"ar1_diff\":"; write_arr(out, m(ad));
        out << ",\"ar1_diff_se\":"; write_arr(out, s(ad));
        out << ",\"var_base\":"; write_arr(out, m(vb));
        out << ",\"var_base_se\":"; write_arr(out, s(vb));
        out << ",\"var_end\":"; write_arr(out, m(ve));
        out << ",\"var_end_se\":"; write_arr(out, s(ve));
        out << ",\"ar1_base\":"; write_arr(out, m(ab));
        out << ",\"ar1_base_se\":"; write_arr(out, s(ab));
        out << ",\"ar1_end\":"; write_arr(out, m(ae));
        out << ",\"ar1_end_se\":"; write_arr(out, s(ae));
        out << ",\"st_T\":"; write_arr(out, m(stT));
        out << ",\"end_T\":"; write_arr(out, m(enT));
        out << "}";
    }
};

struct DiffStats {
    array<int,5> valid{};
    array<Stats,5> kv, ka, vr, ad, vb, ab, ve, ae;
    void add(int i, const EwsWin& a, const EwsWin& b) {
        if (!a.ok || !b.ok) return;
        valid[i]++;
        kv[i].add(a.kv - b.kv);
        ka[i].add(a.ka - b.ka);
        vr[i].add(a.vr - b.vr);
        ad[i].add(a.ad - b.ad);
        vb[i].add(a.vb - b.vb);
        ab[i].add(a.ab - b.ab);
        ve[i].add(a.ve - b.ve);
        ae[i].add(a.ae - b.ae);
    }
    void write(ofstream& out) const {
        auto m = [](const array<Stats,5>& a) { array<double,5> o{}; for (int i=0;i<5;i++) o[i]=a[i].mean(); return o; };
        auto s = [](const array<Stats,5>& a) { array<double,5> o{}; for (int i=0;i<5;i++) o[i]=a[i].se(); return o; };
        out << "{\"valid\":"; write_iarr(out, valid);
        out << ",\"kt_var\":"; write_arr(out, m(kv));
        out << ",\"kt_var_se\":"; write_arr(out, s(kv));
        out << ",\"kt_ar1\":"; write_arr(out, m(ka));
        out << ",\"kt_ar1_se\":"; write_arr(out, s(ka));
        out << ",\"var_rat\":"; write_arr(out, m(vr));
        out << ",\"var_rat_se\":"; write_arr(out, s(vr));
        out << ",\"ar1_diff\":"; write_arr(out, m(ad));
        out << ",\"ar1_diff_se\":"; write_arr(out, s(ad));
        out << ",\"var_base\":"; write_arr(out, m(vb));
        out << ",\"var_base_se\":"; write_arr(out, s(vb));
        out << ",\"var_end\":"; write_arr(out, m(ve));
        out << ",\"var_end_se\":"; write_arr(out, s(ve));
        out << ",\"ar1_base\":"; write_arr(out, m(ab));
        out << ",\"ar1_base_se\":"; write_arr(out, s(ab));
        out << ",\"ar1_end\":"; write_arr(out, m(ae));
        out << ",\"ar1_end_se\":"; write_arr(out, s(ae));
        out << "}";
    }
};

struct CtrlRec {
    array<double,5> hc_c{}, hc_0{};
    array<EwsWin,5> wc{}, w0m{}, w0o{};
    array<bool,5> drv_nz_by_end{}, drv_xc_by_end{}, drv_x0_by_end{};
    array<double,5> max_abs_drv_by_end{}, max_abs_drv_in_eval{};
    array<bool,5> exact_match_win{};
};

static inline void check_upstream(int i, const array<int,5>& ci0, const array<int,5>& ci_c,
                                  int end_samp, bool& any_xc, bool& any_x0) {
    auto chk = [&](int j) {
        if (ci_c[j] >= 0 && ci_c[j] < end_samp) any_xc = true;
        if (ci0[j] >= 0 && ci0[j] < end_samp) any_x0 = true;
    };
    any_xc = false;
    any_x0 = false;
    if (i == 0) { chk(1); }
    else if (i == 1) { chk(0); chk(2); }
    else if (i == 2) { chk(1); }
    else if (i == 3) { chk(1); chk(4); }
    else if (i == 4) { chk(1); }
}

static void write_section(ofstream& out, const char* key,
                          const vector<int>& modes, const vector<double>& ks,
                          bool is_matched_tau) {
    const int N = is_matched_tau ? 2048 : 2000;
    const int n_steps = is_matched_tau ? 80000 : 40000;
    const int stride = is_matched_tau ? 10 : 20;
    const int n_samp = n_steps / stride;
    const double dt = 0.025, sigma = 0.07, Tmax = 6.0;
    const array<double,5> scale = {12.0, 3.0, 9.0, 5.0, 1.0};
    const array<double,5> th = {1.5, 3.0, 4.0, 3.5, 3.0};
    const int b = 1;

    out << "\"" << key << "\": [\n";
    bool first = true;
    for (int mode : modes) {
        for (double k : ks) {
            if (k == 0.0 && ((is_matched_tau && mode == 1) || (!is_matched_tau && mode == HEAV0))) continue;
            int ex_mode = is_matched_tau ? (mode == 0 ? CLAMP_EXACT : HEAV0) : mode;
            uint64_t base_seed = is_matched_tau
                ? (8800001ULL + (uint64_t)mode * 100000ULL + (uint64_t)llround(k * 100.0) * 1000ULL)
                : (5500001ULL + (uint64_t)mode * 1000000ULL + (uint64_t)llround(k * 10.0) * 10000ULL);

            vector<CtrlRec> recs(N);
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < N; r++) {
                mt19937_64 rng(base_seed + r);
                normal_distribution<double> N01(0.0, 1.0);
                array<double,5> xc = {-1,-1,-1,-1,-1}, x0 = {-1,-1,-1,-1,-1};
                array<double,5> dr{};
                array<int,5> cic = {-1,-1,-1,-1,-1}, ci0 = {-1,-1,-1,-1,-1};
                array<int,5> c0c = {-1,-1,-1,-1,-1};
                array<double,5> hc_c = {-1,-1,-1,-1,-1}, hc_0 = {-1,-1,-1,-1,-1};
                array<vector<double>,5> tsc, ts0;
                array<vector<double>,5> samp_max_drv;
                for (int i = 0; i < 5; i++) {
                    tsc[i].reserve(n_samp);
                    ts0[i].reserve(n_samp);
                    samp_max_drv[i].reserve(n_samp);
                }
                array<double,5> blk_max_drv{};
                for (int j = 0; j < n_steps; j++) {
                    double T = Tmax * j / n_steps;
                    compute_drive(xc, b, ex_mode, dr);
                    for (int i = 0; i < 5; i++) {
                        double h = dt / scale[i];
                        double z = sigma * sqrt(h) * N01(rng);
                        double drv = k * dr[i];
                        double adrv = fabs(drv);
                        if (adrv > blk_max_drv[i]) blk_max_drv[i] = adrv;
                        xc[i] += h * (xc[i] - xc[i]*xc[i]*xc[i] + MU_C * T / th[i] + drv) + z;
                        x0[i] += h * (x0[i] - x0[i]*x0[i]*x0[i] + MU_C * T / th[i]) + z;
                        if (xc[i] > X_C && cic[i] < 0) { cic[i] = j / stride; hc_c[i] = T; }
                        if (xc[i] > 0.0 && c0c[i] < 0) { c0c[i] = j / stride; }
                        if (x0[i] > X_C && ci0[i] < 0) { ci0[i] = j / stride; hc_0[i] = T; }
                    }
                    if ((j + 1) % stride == 0) {
                        for (int i = 0; i < 5; i++) {
                            tsc[i].push_back(xc[i]);
                            ts0[i].push_back(x0[i]);
                            samp_max_drv[i].push_back(blk_max_drv[i]);
                            blk_max_drv[i] = 0.0;
                        }
                    }
                }
                CtrlRec rec;
                rec.hc_c = hc_c;
                rec.hc_0 = hc_0;
                vector<double> rtmp;
                for (int i = 0; i < 5; i++) {
                    int Wi, lagi, guardi, evali;
                    size_t min_pts;
                    bool use_extra_kt;
                    if (is_matched_tau) {
                        Wi = (int)round(12.0 * scale[i] / 0.25);
                        lagi = max(1, (int)round(0.5 * scale[i] / 0.25));
                        guardi = (int)round(2.0 * scale[i] / 0.25);
                        evali = (int)round(35.0 * scale[i] / 0.25);
                        min_pts = 12;
                        use_extra_kt = true;
                    } else {
                        Wi = 80;      // 40 time units at dt_s = 0.5
                        lagi = 1;     // matching exp5_ews
                        guardi = 10;  // 5 time units
                        evali = 240;  // 120 time units
                        min_pts = 20;
                        use_extra_kt = false;
                    }
                    int endi_c = (cic[i] >= 0 ? cic[i] : n_samp) - guardi;
                    int endi_0 = (ci0[i] >= 0 ? ci0[i] : n_samp) - guardi;
                    int sti_c = max(0, endi_c - Wi - evali);
                    int sti_0 = max(0, endi_0 - Wi - evali);
                    int stepi_c = is_matched_tau ? max(1, (endi_c - Wi - sti_c) / 35) : 2;
                    int stepi_0 = is_matched_tau ? max(1, (endi_0 - Wi - sti_0) / 35) : 2;

                    rec.wc[i]  = eval_ews_win(tsc[i], Wi, lagi, sti_c, endi_c, stepi_c, Tmax, n_samp, use_extra_kt, min_pts, rtmp);
                    rec.w0m[i] = eval_ews_win(ts0[i], Wi, lagi, sti_c, endi_c, stepi_c, Tmax, n_samp, use_extra_kt, min_pts, rtmp);
                    rec.w0o[i] = eval_ews_win(ts0[i], Wi, lagi, sti_0, endi_0, stepi_0, Tmax, n_samp, use_extra_kt, min_pts, rtmp);

                    if (rec.wc[i].ok) {
                        double mx_all = 0.0, mx_eval = 0.0;
                        for (int t = 0; t < endi_c; t++) {
                            if (samp_max_drv[i][t] > mx_all) mx_all = samp_max_drv[i][t];
                            if (t >= sti_c && samp_max_drv[i][t] > mx_eval) mx_eval = samp_max_drv[i][t];
                        }
                        rec.max_abs_drv_by_end[i] = mx_all;
                        rec.max_abs_drv_in_eval[i] = mx_eval;
                        rec.drv_nz_by_end[i] = (mx_all > 0.0);
                        bool axc = false, ax0 = false;
                        check_upstream(i, c0c, cic, endi_c, axc, ax0);
                        rec.drv_xc_by_end[i] = axc;
                        rec.drv_x0_by_end[i] = ax0;
                        rec.exact_match_win[i] = (rec.wc[i].ad == rec.w0m[i].ad && rec.wc[i].vr == rec.w0m[i].vr &&
                                                  rec.wc[i].ka == rec.w0m[i].ka && rec.wc[i].kv == rec.w0m[i].kv);
                    }
                }
                recs[r] = rec;
            }

            ElemStats sc, s0m, s0o;
            DiffStats d_cm, d_co, d_mo;
            array<Stats,5> shc_c, shc_0, smx_all, smx_eval;
            array<int,5> valid_c{}, n_nz{}, n_xc{}, n_x0{}, n_exact{};
            for (int r = 0; r < N; r++) {
                const auto& rec = recs[r];
                for (int i = 0; i < 5; i++) {
                    if (rec.hc_c[i] >= 0) shc_c[i].add(rec.hc_c[i]);
                    if (rec.hc_0[i] >= 0) shc_0[i].add(rec.hc_0[i]);
                    sc.add(i, rec.wc[i]);
                    s0m.add(i, rec.w0m[i]);
                    s0o.add(i, rec.w0o[i]);
                    d_cm.add(i, rec.wc[i], rec.w0m[i]);
                    d_co.add(i, rec.wc[i], rec.w0o[i]);
                    d_mo.add(i, rec.w0m[i], rec.w0o[i]);
                    if (rec.wc[i].ok) {
                        valid_c[i]++;
                        if (rec.drv_nz_by_end[i]) n_nz[i]++;
                        if (rec.drv_xc_by_end[i]) n_xc[i]++;
                        if (rec.drv_x0_by_end[i]) n_x0[i]++;
                        if (rec.exact_match_win[i]) n_exact[i]++;
                        smx_all[i].add(rec.max_abs_drv_by_end[i]);
                        smx_eval[i].add(rec.max_abs_drv_in_eval[i]);
                    }
                }
            }
            auto mean_arr = [](const array<Stats,5>& a) { array<double,5> o{}; for (int i=0;i<5;i++) o[i]=a[i].mean(); return o; };
            auto se_arr = [](const array<Stats,5>& a) { array<double,5> o{}; for (int i=0;i<5;i++) o[i]=a[i].se(); return o; };
            array<double,5> f_nz{}, f_xc{}, f_x0{}, f_ex{};
            for (int i = 0; i < 5; i++) {
                if (valid_c[i] > 0) {
                    f_nz[i] = (double)n_nz[i] / valid_c[i];
                    f_xc[i] = (double)n_xc[i] / valid_c[i];
                    f_x0[i] = (double)n_x0[i] / valid_c[i];
                    f_ex[i] = (double)n_exact[i] / valid_c[i];
                }
            }

            if (!first) out << ",\n";
            first = false;
            out << setprecision(8)
                << "{\"mode\":" << mode << ",\"k\":" << k << ",\"b\":" << b << ",\"N\":" << N
                << ",\"hitc_c_mean\":"; write_arr(out, mean_arr(shc_c));
            out << ",\"hitc_c_se\":"; write_arr(out, se_arr(shc_c));
            out << ",\"hitc_0_mean\":"; write_arr(out, mean_arr(shc_0));
            out << ",\"hitc_0_se\":"; write_arr(out, se_arr(shc_0));
            out << ",\"frac_drv_nz_by_end\":"; write_arr(out, f_nz);
            out << ",\"frac_drv_xc_by_end\":"; write_arr(out, f_xc);
            out << ",\"frac_drv_x0_by_end\":"; write_arr(out, f_x0);
            out << ",\"frac_exact_match_win\":"; write_arr(out, f_ex);
            out << ",\"max_abs_drv_by_end_mean\":"; write_arr(out, mean_arr(smx_all));
            out << ",\"max_abs_drv_in_eval_mean\":"; write_arr(out, mean_arr(smx_eval));
            out << ",\"coupled\":"; sc.write(out);
            out << ",\"k0_matched\":"; s0m.write(out);
            out << ",\"k0_own\":"; s0o.write(out);
            out << ",\"paired_diff_matched\":"; d_cm.write(out);
            out << ",\"paired_diff_own\":"; d_co.write(out);
            out << ",\"window_shift_k0\":"; d_mo.write(out);
            out << "}";
        }
    }
    out << "\n]";
}

int main(int argc, char** argv) {
    string outp = argc > 1 ? argv[1] : "rev2_out.json";
    ofstream out(outp);
    if (!out) return 1;
    double t0 = omp_get_wtime();
    out << "{\n";
    cerr << "Running 1/2: ews_matched_tau_controls (N=2048, rate=0.003)...\n";
    write_section(out, "ews_matched_tau_controls", {0, 1}, {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}, true);
    out << ",\n";
    cerr << "  done in " << (omp_get_wtime() - t0) << "s\n";
    double t1 = omp_get_wtime();
    cerr << "Running 2/2: exp5_victim_controls (N=2000, rate=0.006)...\n";
    write_section(out, "exp5_victim_controls", {CLAMP_EXACT, HEAV0}, {0.0, 0.1, 0.2, 0.3, 0.4}, false);
    out << "\n}\n";
    cerr << "  done in " << (omp_get_wtime() - t1) << "s\n";
    out.close();
    cerr << "All rev2 done in " << (omp_get_wtime() - t0) << "s -> " << outp << "\n";
    return 0;
}
