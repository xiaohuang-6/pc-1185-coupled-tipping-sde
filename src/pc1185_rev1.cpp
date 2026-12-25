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
static constexpr double PI = 3.1415926535897932384626433832795;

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

static inline double binom_se(double p, int n) {
    return n > 0 ? sqrt(max(0.0, p * (1.0 - p)) / n) : 0.0;
}

static inline double vec_median(vector<double> v) {
    if (v.empty()) return 0.0;
    sort(v.begin(), v.end());
    size_t m = v.size() / 2;
    return (v.size() % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

static inline double exact_saddle(double mu) {
    if (mu <= 0.0) return 0.0;
    if (mu >= MU_C) return X_C;
    double arg = clamp(mu / MU_C, -1.0, 1.0);
    double theta = acos(arg) / 3.0;
    return (2.0 / sqrt(3.0)) * cos(theta - 2.0 * PI / 3.0);
}

static inline array<double,5> get_scales(int mode) {
    if (mode == CLAMP_REALT) return {40.0, 2.0, 20.0, 3.0, 1.0};
    return {12.0, 3.0, 9.0, 5.0, 1.0};
}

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

// Kendall-tau matching pc1185_suite.cpp (max_pts=200) or pc1185_extra.cpp (step=max(1,m/120))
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

static inline double vec_corr(const vector<double>& a, const vector<double>& b) {
    int n = (int)a.size();
    if (n < 5) return 0.0;
    double sa = 0.0, sb = 0.0, s2a = 0.0, s2b = 0.0, sab = 0.0;
    for (int i = 0; i < n; i++) { sa += a[i]; sb += b[i]; }
    sa /= n; sb /= n;
    for (int i = 0; i < n; i++) {
        double u = a[i] - sa, v = b[i] - sb;
        s2a += u * u; s2b += v * v; sab += u * v;
    }
    return (s2a > 1e-24 && s2b > 1e-24) ? sab / sqrt(s2a * s2b) : 0.0;
}

static void write_arr(ofstream& out, const array<double,5>& a) {
    out << "[";
    for (int i = 0; i < 5; i++) out << (i ? "," : "") << (std::isfinite(a[i]) ? a[i] : 0.0);
    out << "]";
}

static void write_arr6(ofstream& out, const array<double,6>& a) {
    out << "[";
    for (int i = 0; i < 6; i++) out << (i ? "," : "") << (std::isfinite(a[i]) ? a[i] : 0.0);
    out << "]";
}

static void write_iarr(ofstream& out, const array<int,5>& a) {
    out << "[";
    for (int i = 0; i < 5; i++) out << (i ? "," : "") << a[i];
    out << "]";
}

static void write_iarr6(ofstream& out, const array<int,6>& a) {
    out << "[";
    for (int i = 0; i < 6; i++) out << (i ? "," : "") << a[i];
    out << "]";
}

// =========================================================================
// Section 1: Cascade ordering across crossing definitions (x=0, x_c, x_s)
// Matches exp3_stochastic_ablation physics & seed prefix on r=0..1023, N=2048
// =========================================================================
struct CrossRec {
    array<double,5> hit0{}, hitc{}, hits{};
};

void run_crossing_defs(ofstream& out) {
    struct Cfg { int mode; double k; int b; };
    vector<Cfg> cfgs;
    for (double k : {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}) {
        for (int b = 0; b <= 1; b++) {
            if (k == 0.0 && b == 1) continue;
            cfgs.push_back({CLAMP_EXACT, k, b});
        }
    }
    for (int mode : {UNCLAMP, HEAV0, HEAVC, CLAMP_MONPOS}) {
        for (double k : {0.3, 0.5}) {
            for (int b = 0; b <= 1; b++) cfgs.push_back({mode, k, b});
        }
    }
    for (double k : {0.0, 0.3, 0.5}) {
        for (int b = 0; b <= 1; b++) {
            if (k == 0.0 && b == 1) continue;
            cfgs.push_back({CLAMP_REALT, k, b});
        }
    }

    const int N = 2048;
    const int n_steps = 40000;
    const double dt = 0.025, sigma = 0.07, Tmax = 6.0;

    out << "\"crossing_defs\": [\n";
    bool first = true;
    for (const auto& cfg : cfgs) {
        int mode = cfg.mode;
        double k = cfg.k;
        int b = cfg.b;
        array<double,5> scale = get_scales(mode);
        uint64_t base_seed = 7770001ULL + (uint64_t)mode * 1000000ULL
                           + (uint64_t)llround(k * 100.0) * 10000ULL + (uint64_t)b * 5000ULL;
        vector<CrossRec> recs(N);
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < N; r++) {
            mt19937_64 rng(base_seed + r);
            normal_distribution<double> N01(0.0, 1.0);
            array<double,5> th = {1.5, 3.0, 4.0, 3.5, 3.0};
            for (int i = 0; i < 5; i++) th[i] *= exp(0.15 * N01(rng));
            array<double,5> x = {-1, -1, -1, -1, -1};
            array<double,5> h0 = {-1, -1, -1, -1, -1};
            array<double,5> hc = {-1, -1, -1, -1, -1};
            array<double,5> hs = {-1, -1, -1, -1, -1};
            array<double,5> dr{};
            for (int j = 0; j < n_steps; j++) {
                double T = Tmax * j / n_steps;
                compute_drive(x, b, mode, dr);
                for (int i = 0; i < 5; i++) {
                    double h = dt / scale[i];
                    double mu_eff = MU_C * T / th[i] + k * dr[i];
                    x[i] += h * (x[i] - x[i]*x[i]*x[i] + mu_eff) + sigma * sqrt(h) * N01(rng);
                    if (x[i] > 0.0 && h0[i] < 0) h0[i] = T;
                    if (x[i] > X_C && hc[i] < 0) hc[i] = T;
                    if (x[i] > exact_saddle(mu_eff) && hs[i] < 0) hs[i] = T;
                }
            }
            recs[r] = {h0, hc, hs};
        }

        // Deterministic serial aggregation
        array<Stats,5> sh0, shc, shs, strans;
        array<int,5> cens0{}, censc{}, censs{};
        array<vector<double>,5> vh0, vhc;
        Stats lag0_ga, lagc_ga, span0, spanc;
        vector<double> vlag0_ga, vlagc_ga;
        int n_a0_lt_g0 = 0, n_ac_lt_gc = 0, n_as_lt_gs = 0;
        int n_gc_lt_ac = 0, n_joint_rev = 0;
        int n_w0_lt_m0 = 0, n_wc_lt_mc = 0, n_ws_lt_ms = 0;
        int n_amz0_first = 0, n_amzc_first = 0, n_amzs_first = 0;
        int all0 = 0, allc = 0;
        for (int r = 0; r < N; r++) {
            const auto& rec = recs[r];
            double mn0 = 1e9, mx0 = -1e9, mnc = 1e9, mxc = -1e9, mns = 1e9;
            int fi0 = 0, fic = 0, fis = 0;
            bool ok0 = true, okc = true;
            for (int i = 0; i < 5; i++) {
                if (rec.hit0[i] >= 0) { sh0[i].add(rec.hit0[i]); vh0[i].push_back(rec.hit0[i]); mx0 = max(mx0, rec.hit0[i]); }
                else { cens0[i]++; ok0 = false; }
                if (rec.hitc[i] >= 0) { shc[i].add(rec.hitc[i]); vhc[i].push_back(rec.hitc[i]); mxc = max(mxc, rec.hitc[i]); }
                else { censc[i]++; okc = false; }
                if (rec.hits[i] >= 0) shs[i].add(rec.hits[i]);
                else censs[i]++;
                if (rec.hit0[i] >= 0 && rec.hitc[i] >= 0) strans[i].add(rec.hit0[i] - rec.hitc[i]);
                double v0 = rec.hit0[i] >= 0 ? rec.hit0[i] : 1e9;
                double vc = rec.hitc[i] >= 0 ? rec.hitc[i] : 1e9;
                double vs = rec.hits[i] >= 0 ? rec.hits[i] : 1e9;
                if (v0 < mn0) { mn0 = v0; fi0 = i; }
                if (vc < mnc) { mnc = vc; fic = i; }
                if (vs < mns) { mns = vs; fis = i; }
            }
            if (ok0) { all0++; span0.add(mx0 - mn0); }
            if (okc) { allc++; spanc.add(mxc - mnc); }
            if (fi0 == 3) n_amz0_first++;
            if (fic == 3) n_amzc_first++;
            if (fis == 3) n_amzs_first++;

            auto val = [](double t) { return t >= 0 ? t : 1e9; };
            bool a0_lt_g0 = val(rec.hit0[1]) < val(rec.hit0[0]);
            bool ac_lt_gc = val(rec.hitc[1]) < val(rec.hitc[0]);
            bool as_lt_gs = val(rec.hits[1]) < val(rec.hits[0]);
            bool gc_lt_ac = val(rec.hitc[0]) < val(rec.hitc[1]);
            if (a0_lt_g0) n_a0_lt_g0++;
            if (ac_lt_gc) n_ac_lt_gc++;
            if (as_lt_gs) n_as_lt_gs++;
            if (gc_lt_ac) {
                n_gc_lt_ac++;
                if (a0_lt_g0) n_joint_rev++;
            }
            if (val(rec.hit0[2]) < val(rec.hit0[4])) n_w0_lt_m0++;
            if (val(rec.hitc[2]) < val(rec.hitc[4])) n_wc_lt_mc++;
            if (val(rec.hits[2]) < val(rec.hits[4])) n_ws_lt_ms++;
            if (rec.hit0[0] >= 0 && rec.hit0[1] >= 0) {
                double d = rec.hit0[1] - rec.hit0[0];
                lag0_ga.add(d); vlag0_ga.push_back(d);
            }
            if (rec.hitc[0] >= 0 && rec.hitc[1] >= 0) {
                double d = rec.hitc[1] - rec.hitc[0];
                lagc_ga.add(d); vlagc_ga.push_back(d);
            }
        }

        auto mean_arr = [](const array<Stats,5>& a) {
            array<double,5> r{}; for (int i = 0; i < 5; i++) r[i] = a[i].mean(); return r;
        };
        auto se_arr = [](const array<Stats,5>& a) {
            array<double,5> r{}; for (int i = 0; i < 5; i++) r[i] = a[i].se(); return r;
        };
        array<double,5> med0{}, medc{};
        for (int i = 0; i < 5; i++) { med0[i] = vec_median(vh0[i]); medc[i] = vec_median(vhc[i]); }
        double p0_ag = (double)n_a0_lt_g0 / N;
        double pc_ag = (double)n_ac_lt_gc / N;
        double ps_ag = (double)n_as_lt_gs / N;
        double p0_wm = (double)n_w0_lt_m0 / N;
        double pc_wm = (double)n_wc_lt_mc / N;
        double ps_wm = (double)n_ws_lt_ms / N;
        double p_joint = (double)n_joint_rev / N;
        double p_cond = n_gc_lt_ac ? (double)n_joint_rev / n_gc_lt_ac : 0.0;

        if (!first) out << ",\n";
        first = false;
        out << setprecision(8)
            << "{\"mode\":" << mode << ",\"k\":" << k << ",\"b\":" << b << ",\"N\":" << N
            << ",\"P0_amoc_lt_gis\":" << p0_ag << ",\"P0_amoc_lt_gis_se\":" << binom_se(p0_ag, N)
            << ",\"Pc_amoc_lt_gis\":" << pc_ag << ",\"Pc_amoc_lt_gis_se\":" << binom_se(pc_ag, N)
            << ",\"Ps_amoc_lt_gis\":" << ps_ag << ",\"Ps_amoc_lt_gis_se\":" << binom_se(ps_ag, N)
            << ",\"n_gc_lt_ac\":" << n_gc_lt_ac
            << ",\"n_joint_gc_first_a0_first\":" << n_joint_rev
            << ",\"P_joint_gc_first_a0_first\":" << p_joint
            << ",\"P_a0_first_given_gc_first\":" << p_cond
            << ",\"P0_wais_lt_mon\":" << p0_wm << ",\"P0_wais_lt_mon_se\":" << binom_se(p0_wm, N)
            << ",\"Pc_wais_lt_mon\":" << pc_wm << ",\"Pc_wais_lt_mon_se\":" << binom_se(pc_wm, N)
            << ",\"Ps_wais_lt_mon\":" << ps_wm << ",\"Ps_wais_lt_mon_se\":" << binom_se(ps_wm, N)
            << ",\"P0_amz_first\":" << (double)n_amz0_first / N
            << ",\"Pc_amz_first\":" << (double)n_amzc_first / N
            << ",\"Ps_amz_first\":" << (double)n_amzs_first / N
            << ",\"hit0_mean\":"; write_arr(out, mean_arr(sh0));
        out << ",\"hit0_se\":"; write_arr(out, se_arr(sh0));
        out << ",\"hit0_med\":"; write_arr(out, med0);
        out << ",\"hitc_mean\":"; write_arr(out, mean_arr(shc));
        out << ",\"hitc_se\":"; write_arr(out, se_arr(shc));
        out << ",\"hitc_med\":"; write_arr(out, medc);
        out << ",\"hits_mean\":"; write_arr(out, mean_arr(shs));
        out << ",\"hits_se\":"; write_arr(out, se_arr(shs));
        out << ",\"transit_mean\":"; write_arr(out, mean_arr(strans));
        out << ",\"transit_se\":"; write_arr(out, se_arr(strans));
        out << ",\"lag0_ga_mean\":" << lag0_ga.mean() << ",\"lag0_ga_se\":" << lag0_ga.se()
            << ",\"lag0_ga_med\":" << vec_median(vlag0_ga)
            << ",\"lagc_ga_mean\":" << lagc_ga.mean() << ",\"lagc_ga_se\":" << lagc_ga.se()
            << ",\"lagc_ga_med\":" << vec_median(vlagc_ga)
            << ",\"all0\":" << all0 << ",\"span0_mean\":" << span0.mean() << ",\"span0_se\":" << span0.se()
            << ",\"allc\":" << allc << ",\"spanc_mean\":" << spanc.mean() << ",\"spanc_se\":" << spanc.se()
            << ",\"cens0\":"; write_iarr(out, cens0);
        out << ",\"censc\":"; write_iarr(out, censc);
        out << ",\"censs\":"; write_iarr(out, censs);
        out << "}";
    }
    out << "\n],\n";
}

// =========================================================================
// Section 2: Uncoupled (k=0) matched-window and pre-driver-crossing controls
// for exp5_ews driver-variance and cross-correlation diagnostics (N=2000)
// =========================================================================
struct PairWin {
    bool ok = false;
    double kt_dv = 0.0, kt_da = 0.0, xc_end = 0.0, kt_xc = 0.0;
    double st_T = 0.0, end_T = 0.0;
    bool drv_in_win = false;
};

struct CtrlRec {
    array<double,5> hc_c{}, hc_0{};
    // 6 windows x 6 pairs: 0=vic_c, 1=vic_k0_matched, 2=vic_k0_drvalign,
    //                      3=pre_c, 4=pre_k0_matched, 5=pre_k0_aligned
    PairWin w[6][6];
};

static PairWin eval_pair_window(const vector<double>& ts_drv, const vector<double>& ts_vic,
                                int drv_ci, int end_idx, int W, int eval_len, int n_samp,
                                double Tmax, vector<double>& rtmp_j, vector<double>& rtmp_i) {
    PairWin out;
    if (end_idx < W + 40 || end_idx > n_samp) return out;
    int st_idx = max(0, end_idx - W - eval_len);
    vector<double> dvs, das, xcs;
    double v_d, a_d, v_i, a_i;
    for (int s = st_idx; s <= end_idx - W; s += 4) {
        detrend_stats(ts_drv, s, W, 1, v_d, a_d, rtmp_j);
        detrend_stats(ts_vic, s, W, 1, v_i, a_i, rtmp_i);
        dvs.push_back(v_d);
        das.push_back(a_d);
        xcs.push_back(fabs(vec_corr(rtmp_j, rtmp_i)));
    }
    if (xcs.size() < 10) return out;
    out.ok = true;
    out.kt_dv = kendall_tau_suite(dvs);
    out.kt_da = kendall_tau_suite(das);
    out.xc_end = xcs.back();
    out.kt_xc = kendall_tau_suite(xcs);
    out.st_T = Tmax * st_idx / n_samp;
    out.end_T = Tmax * end_idx / n_samp;
    out.drv_in_win = (drv_ci >= 0 && drv_ci >= st_idx && drv_ci <= end_idx);
    return out;
}

void run_ews_driver_controls(ofstream& out) {
    const int pairs[6][2] = {{0,1},{1,2},{1,3},{1,0},{1,4},{4,3}};
    const char* wnames[6] = {
        "vic_c", "vic_k0_matched", "vic_k0_drvalign",
        "pre_c", "pre_k0_matched", "pre_k0_aligned"
    };
    const vector<int> modes = {CLAMP_EXACT, HEAV0};
    const vector<double> ks = {0.0, 0.1, 0.2, 0.3, 0.4};
    const int N = 2000;
    const int n_steps = 40000;
    const double dt = 0.025, sigma = 0.07, Tmax = 6.0;
    const int stride = 20; // dt_s = 0.5, n_samp = 2000
    const int n_samp = n_steps / stride;
    const int W = 80, guard = 10, eval_len = 240;
    const array<double,5> scale = {12.0, 3.0, 9.0, 5.0, 1.0};
    const array<double,5> th = {1.5, 3.0, 4.0, 3.5, 3.0};
    const int b = 1;

    out << "\"ews_driver_controls\": [\n";
    bool first = true;
    for (int mode : modes) {
        for (double k : ks) {
            if (k == 0.0 && mode == HEAV0) continue;
            vector<CtrlRec> recs(N);
            uint64_t base_seed = 5500001ULL + (uint64_t)mode * 1000000ULL
                               + (uint64_t)llround(k * 10.0) * 10000ULL;
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < N; r++) {
                mt19937_64 rng(base_seed + r);
                normal_distribution<double> N01(0.0, 1.0);
                array<double,5> xc = {-1,-1,-1,-1,-1}, x0 = {-1,-1,-1,-1,-1};
                array<double,5> drc{}, dr0{};
                array<int,5> cic = {-1,-1,-1,-1,-1}, ci0 = {-1,-1,-1,-1,-1};
                array<double,5> hc_c = {-1,-1,-1,-1,-1}, hc_0 = {-1,-1,-1,-1,-1};
                array<vector<double>,5> tsc, ts0;
                for (int i = 0; i < 5; i++) { tsc[i].reserve(n_samp); ts0[i].reserve(n_samp); }
                for (int j = 0; j < n_steps; j++) {
                    double T = Tmax * j / n_steps;
                    compute_drive(xc, b, mode, drc);
                    // Uncoupled control has k=0 so dr0 is unused, but sharing N01 gives exact CRN pairing
                    (void)dr0;
                    for (int i = 0; i < 5; i++) {
                        double h = dt / scale[i];
                        double z = sigma * sqrt(h) * N01(rng);
                        xc[i] += h * (xc[i] - xc[i]*xc[i]*xc[i] + MU_C * T / th[i] + k * drc[i]) + z;
                        x0[i] += h * (x0[i] - x0[i]*x0[i]*x0[i] + MU_C * T / th[i]) + z;
                        if (xc[i] > X_C && cic[i] < 0) { cic[i] = j / stride; hc_c[i] = T; }
                        if (x0[i] > X_C && ci0[i] < 0) { ci0[i] = j / stride; hc_0[i] = T; }
                    }
                    if ((j + 1) % stride == 0) {
                        for (int i = 0; i < 5; i++) { tsc[i].push_back(xc[i]); ts0[i].push_back(x0[i]); }
                    }
                }
                CtrlRec rec;
                rec.hc_c = hc_c;
                rec.hc_0 = hc_0;
                vector<double> rtmp_j, rtmp_i;
                for (int p = 0; p < 6; p++) {
                    int drv = pairs[p][0], vic = pairs[p][1];
                    int end_vc = (cic[vic] >= 0 ? cic[vic] : n_samp) - guard;
                    rec.w[0][p] = eval_pair_window(tsc[drv], tsc[vic], cic[drv], end_vc, W, eval_len, n_samp, Tmax, rtmp_j, rtmp_i);
                    rec.w[1][p] = eval_pair_window(ts0[drv], ts0[vic], ci0[drv], end_vc, W, eval_len, n_samp, Tmax, rtmp_j, rtmp_i);
                    if (cic[vic] >= 0 && cic[drv] >= 0 && ci0[drv] >= 0) {
                        int end_align = ci0[drv] + (cic[vic] - cic[drv]) - guard;
                        rec.w[2][p] = eval_pair_window(ts0[drv], ts0[vic], ci0[drv], end_align, W, eval_len, n_samp, Tmax, rtmp_j, rtmp_i);
                    }
                    int pre_c_ci = min(cic[vic] >= 0 ? cic[vic] : n_samp, cic[drv] >= 0 ? cic[drv] : n_samp);
                    int end_pc = pre_c_ci - guard;
                    rec.w[3][p] = eval_pair_window(tsc[drv], tsc[vic], cic[drv], end_pc, W, eval_len, n_samp, Tmax, rtmp_j, rtmp_i);
                    rec.w[4][p] = eval_pair_window(ts0[drv], ts0[vic], ci0[drv], end_pc, W, eval_len, n_samp, Tmax, rtmp_j, rtmp_i);
                    int pre_0_ci = min(ci0[vic] >= 0 ? ci0[vic] : n_samp, ci0[drv] >= 0 ? ci0[drv] : n_samp);
                    int end_p0 = pre_0_ci - guard;
                    rec.w[5][p] = eval_pair_window(ts0[drv], ts0[vic], ci0[drv], end_p0, W, eval_len, n_samp, Tmax, rtmp_j, rtmp_i);
                }
                recs[r] = rec;
            }

            array<Stats,5> shc_c, shc_0;
            for (int r = 0; r < N; r++) {
                for (int i = 0; i < 5; i++) {
                    if (recs[r].hc_c[i] >= 0) shc_c[i].add(recs[r].hc_c[i]);
                    if (recs[r].hc_0[i] >= 0) shc_0[i].add(recs[r].hc_0[i]);
                }
            }
            array<double,5> hcc_m{}, hcc_se{}, hc0_m{}, hc0_se{};
            for (int i = 0; i < 5; i++) {
                hcc_m[i] = shc_c[i].mean(); hcc_se[i] = shc_c[i].se();
                hc0_m[i] = shc_0[i].mean(); hc0_se[i] = shc_0[i].se();
            }

            if (!first) out << ",\n";
            first = false;
            out << setprecision(8) << "{\"mode\":" << mode << ",\"k\":" << k << ",\"b\":" << b << ",\"N\":" << N
                << ",\"hitc_c_mean\":"; write_arr(out, hcc_m);
            out << ",\"hitc_c_se\":"; write_arr(out, hcc_se);
            out << ",\"hitc_0_mean\":"; write_arr(out, hc0_m);
            out << ",\"hitc_0_se\":"; write_arr(out, hc0_se);
            out << ",\"windows\":{";
            for (int wi = 0; wi < 6; wi++) {
                array<int,6> vn{};
                array<Stats,6> dv, da, xc, kxc, stT, enT;
                array<int,6> drv_in{};
                for (int r = 0; r < N; r++) {
                    for (int p = 0; p < 6; p++) {
                        const auto& pw = recs[r].w[wi][p];
                        if (!pw.ok) continue;
                        vn[p]++;
                        dv[p].add(pw.kt_dv);
                        da[p].add(pw.kt_da);
                        xc[p].add(pw.xc_end);
                        kxc[p].add(pw.kt_xc);
                        stT[p].add(pw.st_T);
                        enT[p].add(pw.end_T);
                        if (pw.drv_in_win) drv_in[p]++;
                    }
                }
                array<double,6> dv_m{}, dv_se{}, da_m{}, da_se{}, xc_m{}, xc_se{}, kxc_m{}, st_m{}, en_m{}, f_in{};
                for (int p = 0; p < 6; p++) {
                    dv_m[p] = dv[p].mean(); dv_se[p] = dv[p].se();
                    da_m[p] = da[p].mean(); da_se[p] = da[p].se();
                    xc_m[p] = xc[p].mean(); xc_se[p] = xc[p].se();
                    kxc_m[p] = kxc[p].mean();
                    st_m[p] = stT[p].mean(); en_m[p] = enT[p].mean();
                    f_in[p] = vn[p] ? (double)drv_in[p] / vn[p] : 0.0;
                }
                if (wi > 0) out << ",";
                out << "\"" << wnames[wi] << "\":{"
                    << "\"valid\":"; write_iarr6(out, vn);
                out << ",\"kt_dv\":"; write_arr6(out, dv_m);
                out << ",\"kt_dv_se\":"; write_arr6(out, dv_se);
                out << ",\"kt_da\":"; write_arr6(out, da_m);
                out << ",\"kt_da_se\":"; write_arr6(out, da_se);
                out << ",\"xc_end\":"; write_arr6(out, xc_m);
                out << ",\"xc_end_se\":"; write_arr6(out, xc_se);
                out << ",\"kt_xc\":"; write_arr6(out, kxc_m);
                out << ",\"st_T\":"; write_arr6(out, st_m);
                out << ",\"end_T\":"; write_arr6(out, en_m);
                out << ",\"frac_drv_in_win\":"; write_arr6(out, f_in);
                out << "}";
            }
            out << "},\"paired_diffs\":{";
            const pair<const char*, pair<int,int>> dspecs[4] = {
                {"vic_minus_k0_matched", {0, 1}},
                {"vic_minus_k0_drvalign", {0, 2}},
                {"pre_minus_k0_matched", {3, 4}},
                {"pre_minus_k0_aligned", {3, 5}}
            };
            for (int di = 0; di < 4; di++) {
                int w1 = dspecs[di].second.first, w2 = dspecs[di].second.second;
                array<int,6> vn{};
                array<Stats,6> ddv, dda, dxc;
                for (int r = 0; r < N; r++) {
                    for (int p = 0; p < 6; p++) {
                        const auto& a = recs[r].w[w1][p];
                        const auto& c = recs[r].w[w2][p];
                        if (!a.ok || !c.ok) continue;
                        vn[p]++;
                        ddv[p].add(a.kt_dv - c.kt_dv);
                        dda[p].add(a.kt_da - c.kt_da);
                        dxc[p].add(a.xc_end - c.xc_end);
                    }
                }
                array<double,6> dv_m{}, dv_se{}, da_m{}, da_se{}, xc_m{}, xc_se{};
                for (int p = 0; p < 6; p++) {
                    dv_m[p] = ddv[p].mean(); dv_se[p] = ddv[p].se();
                    da_m[p] = dda[p].mean(); da_se[p] = dda[p].se();
                    xc_m[p] = dxc[p].mean(); xc_se[p] = dxc[p].se();
                }
                if (di > 0) out << ",";
                out << "\"" << dspecs[di].first << "\":{"
                    << "\"valid\":"; write_iarr6(out, vn);
                out << ",\"kt_dv\":"; write_arr6(out, dv_m);
                out << ",\"kt_dv_se\":"; write_arr6(out, dv_se);
                out << ",\"kt_da\":"; write_arr6(out, da_m);
                out << ",\"kt_da_se\":"; write_arr6(out, da_se);
                out << ",\"xc_end\":"; write_arr6(out, xc_m);
                out << ",\"xc_end_se\":"; write_arr6(out, xc_se);
                out << "}";
            }
            out << "}}";
        }
    }
    out << "\n],\n";
}

// =========================================================================
// Section 3: High-N matched-relaxation-time EWS (N=2048, exact SEs on all metrics)
// Matches pc1185_extra.cpp ews_matched_tau physics & seed prefix on r=0..191
// =========================================================================
struct MatchedRec {
    array<bool,5> ok{};
    array<double,5> kv{}, ka{}, vr{}, ad{}, vb{}, ab{}, ve{}, ae{}, hc{};
};

void run_ews_matched_tau_highn(ofstream& out) {
    const vector<int> emodes = {0, 1}; // 0=CLAMP, 1=HEAV0 (matching pc1185_extra.cpp)
    const vector<double> eks = {0.0, 0.1, 0.2, 0.3, 0.4, 0.5};
    const int eN = 2048;
    const int en_steps = 80000; // rate = 0.003
    const double dt = 0.025, sigma = 0.07;
    const int stride = 10;      // dt_s = 0.25 -> 8000 samples
    const int n_samp = en_steps / stride;
    const array<double,5> scale = {12.0, 3.0, 9.0, 5.0, 1.0};
    const array<double,5> th = {1.5, 3.0, 4.0, 3.5, 3.0};

    out << "\"ews_matched_tau_highn\": [\n";
    bool first = true;
    for (int mode : emodes) {
        for (double k : eks) {
            if (k == 0.0 && mode == 1) continue;
            int ex_mode = (mode == 0) ? CLAMP_EXACT : HEAV0;
            uint64_t base_seed = 8800001ULL + (uint64_t)mode * 100000ULL
                               + (uint64_t)llround(k * 100.0) * 1000ULL;
            vector<MatchedRec> recs(eN);
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < eN; r++) {
                mt19937_64 rng(base_seed + r);
                normal_distribution<double> N01(0.0, 1.0);
                array<double,5> x = {-1,-1,-1,-1,-1}, dr{};
                array<int,5> ci = {-1,-1,-1,-1,-1};
                array<double,5> hc = {-1,-1,-1,-1,-1};
                array<vector<double>,5> ts;
                for (int i = 0; i < 5; i++) ts[i].reserve(n_samp);
                for (int j = 0; j < en_steps; j++) {
                    double T = 6.0 * j / en_steps;
                    compute_drive(x, 1, ex_mode, dr);
                    for (int i = 0; i < 5; i++) {
                        double h = dt / scale[i];
                        x[i] += h * (x[i] - x[i]*x[i]*x[i] + MU_C * T / th[i] + k * dr[i]) + sigma * sqrt(h) * N01(rng);
                        if (x[i] > X_C && ci[i] < 0) { ci[i] = j / stride; hc[i] = T; }
                    }
                    if ((j + 1) % stride == 0) for (int i = 0; i < 5; i++) ts[i].push_back(x[i]);
                }
                MatchedRec rec;
                rec.hc = hc;
                vector<double> rtmp;
                for (int i = 0; i < 5; i++) {
                    int Wi = (int)round(12.0 * scale[i] / 0.25);
                    int lagi = max(1, (int)round(0.5 * scale[i] / 0.25));
                    int guardi = (int)round(2.0 * scale[i] / 0.25);
                    int evali = (int)round(35.0 * scale[i] / 0.25);
                    int endi = (ci[i] >= 0 ? ci[i] : n_samp) - guardi;
                    if (endi < Wi + 20) continue;
                    int sti = max(0, endi - Wi - evali);
                    int stepi = max(1, (endi - Wi - sti) / 35);
                    double vb, ab;
                    detrend_stats(ts[i], 0, Wi, lagi, vb, ab, rtmp);
                    vector<double> vs, as;
                    for (int s = sti; s <= endi - Wi; s += stepi) {
                        double v, a;
                        detrend_stats(ts[i], s, Wi, lagi, v, a, rtmp);
                        vs.push_back(v);
                        as.push_back(a);
                    }
                    if (vs.size() < 12) continue;
                    rec.ok[i] = true;
                    rec.kv[i] = kendall_tau_extra(vs);
                    rec.ka[i] = kendall_tau_extra(as);
                    rec.vb[i] = vb;
                    rec.ab[i] = ab;
                    rec.ve[i] = vs.back();
                    rec.ae[i] = as.back();
                    rec.vr[i] = vs.back() / max(1e-12, vb);
                    rec.ad[i] = as.back() - ab;
                }
                recs[r] = rec;
            }

            array<int,5> valid{};
            array<Stats,5> skv, ska, svr, sad, svb, sab, sve, sae, shc;
            for (int r = 0; r < eN; r++) {
                for (int i = 0; i < 5; i++) {
                    if (recs[r].hc[i] >= 0) shc[i].add(recs[r].hc[i]);
                    if (!recs[r].ok[i]) continue;
                    valid[i]++;
                    skv[i].add(recs[r].kv[i]);
                    ska[i].add(recs[r].ka[i]);
                    svr[i].add(recs[r].vr[i]);
                    sad[i].add(recs[r].ad[i]);
                    svb[i].add(recs[r].vb[i]);
                    sab[i].add(recs[r].ab[i]);
                    sve[i].add(recs[r].ve[i]);
                    sae[i].add(recs[r].ae[i]);
                }
            }
            auto m = [](const array<Stats,5>& a) { array<double,5> o{}; for (int i=0;i<5;i++) o[i]=a[i].mean(); return o; };
            auto s = [](const array<Stats,5>& a) { array<double,5> o{}; for (int i=0;i<5;i++) o[i]=a[i].se(); return o; };

            if (!first) out << ",\n";
            first = false;
            out << setprecision(8) << "{\"mode\":" << mode << ",\"k\":" << k << ",\"N\":" << eN
                << ",\"valid\":"; write_iarr(out, valid);
            out << ",\"hitc_mean\":"; write_arr(out, m(shc));
            out << ",\"hitc_se\":"; write_arr(out, s(shc));
            out << ",\"kt_var\":"; write_arr(out, m(skv));
            out << ",\"kt_var_se\":"; write_arr(out, s(skv));
            out << ",\"kt_ar1\":"; write_arr(out, m(ska));
            out << ",\"kt_ar1_se\":"; write_arr(out, s(ska));
            out << ",\"var_rat\":"; write_arr(out, m(svr));
            out << ",\"var_rat_se\":"; write_arr(out, s(svr));
            out << ",\"ar1_diff\":"; write_arr(out, m(sad));
            out << ",\"ar1_diff_se\":"; write_arr(out, s(sad));
            out << ",\"ar1_base\":"; write_arr(out, m(sab));
            out << ",\"ar1_base_se\":"; write_arr(out, s(sab));
            out << ",\"ar1_end\":"; write_arr(out, m(sae));
            out << ",\"ar1_end_se\":"; write_arr(out, s(sae));
            out << ",\"var_base\":"; write_arr(out, m(svb));
            out << ",\"var_base_se\":"; write_arr(out, s(svb));
            out << ",\"var_end\":"; write_arr(out, m(sve));
            out << ",\"var_end_se\":"; write_arr(out, s(sve));
            out << "}";
        }
    }
    out << "\n]\n";
}

int main(int argc, char** argv) {
    string outp = argc > 1 ? argv[1] : "rev1_out.json";
    ofstream out(outp);
    if (!out) return 1;
    double t0 = omp_get_wtime();
    out << "{\n";
    cerr << "Running 1/3: crossing_defs (N=2048)...\n";
    run_crossing_defs(out);
    cerr << "  done in " << (omp_get_wtime() - t0) << "s\n";
    double t1 = omp_get_wtime();
    cerr << "Running 2/3: ews_driver_controls (N=2000)...\n";
    run_ews_driver_controls(out);
    cerr << "  done in " << (omp_get_wtime() - t1) << "s\n";
    double t2 = omp_get_wtime();
    cerr << "Running 3/3: ews_matched_tau_highn (N=2048)...\n";
    run_ews_matched_tau_highn(out);
    cerr << "  done in " << (omp_get_wtime() - t2) << "s\n";
    out << "}\n";
    out.close();
    cerr << "All rev1 done in " << (omp_get_wtime() - t0) << "s -> " << outp << "\n";
    return 0;
}
