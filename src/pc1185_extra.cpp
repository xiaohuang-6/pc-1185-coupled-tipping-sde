#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <vector>

using namespace std;

static constexpr double MU_C = 2.0 / (3.0 * 1.7320508075688772935274463415059);
static constexpr double X_C = -1.0 / 1.7320508075688772935274463415059;

struct Stats {
    int n = 0; double s = 0, s2 = 0;
    void add(double v) { n++; s += v; s2 += v * v; }
    double mean() const { return n ? s / n : NAN; }
    double se() const {
        if (n < 2) return NAN;
        double m = s / n;
        return sqrt(max(0.0, s2 / n - m * m) * n / (n - 1.0) / n);
    }
};

static inline void compute_drive(const array<double,5>& x, int b, int mode, array<double,5>& d) {
    // mode: 0=CLAMP, 1=HEAV0, 2=CLAMP_MONPOS
    array<double,5> y;
    for (int i = 0; i < 5; i++) {
        if (mode == 1) y[i] = x[i] > 0.0 ? 1.0 : 0.0;
        else y[i] = clamp(0.5 * (x[i] + 1.0), 0.0, 1.0);
    }
    d[0] = -0.5 * y[1];
    d[1] = y[0] + (b ? 0.5 : -0.5) * y[2];
    d[2] = 0.6 * y[1];
    d[3] = 0.7 * y[1] + 0.3 * y[4];
    d[4] = (mode == 2 ? 0.3 : -0.3) * y[1];
}

static inline double kendall_tau(const vector<double>& y) {
    int m = (int)y.size();
    if (m < 5) return NAN;
    int step = max(1, m / 120);
    vector<double> ys;
    for (int i = 0; i < m; i += step) ys.push_back(y[i]);
    int k = (int)ys.size();
    long long c = 0, dc = 0;
    for (int i = 0; i < k; i++)
        for (int j = i + 1; j < k; j++)
            if (ys[j] > ys[i]) c++; else if (ys[j] < ys[i]) dc++;
    return (c + dc) ? double(c - dc) / double(c + dc) : 0.0;
}

static inline void detrend_stats(const vector<double>& x, int start, int W, int lag,
                                 double& var, double& ar1, vector<double>& res) {
    res.resize(W);
    double mx = 0.5 * (W - 1), my = 0;
    for (int i = 0; i < W; i++) my += x[start + i];
    my /= W;
    double sxy = 0, sxx = 0;
    for (int i = 0; i < W; i++) {
        double dx = i - mx;
        sxy += dx * (x[start + i] - my);
        sxx += dx * dx;
    }
    double sl = sxy / sxx, ic = my - sl * mx;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < W; i++) {
        double r = x[start + i] - (ic + sl * i);
        res[i] = r; m1 += r;
    }
    m1 /= W;
    for (int i = 0; i < W; i++) { res[i] -= m1; m2 += res[i] * res[i]; }
    var = m2 / W;
    double c1 = 0, v0 = 0, v1 = 0;
    for (int i = 0; i < W - lag; i++) {
        c1 += res[i] * res[i + lag];
        v0 += res[i] * res[i];
        v1 += res[i + lag] * res[i + lag];
    }
    ar1 = (v0 > 1e-24 && v1 > 1e-24) ? c1 / sqrt(v0 * v1) : 0.0;
}

int main(int argc, char** argv) {
    string outp = argc > 1 ? argv[1] : "extra_out.json";
    ofstream out(outp);
    out << "{\n";

    // A. Fine sweep of bipolar seesaw b=1 minus b=0 (CRN paired, N=1024, dt=0.025, n=40000)
    out << "\"bipolar_fine\": [\n";
    vector<double> ks = {0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50};
    int N = 1024, n_steps = 40000; double dt = 0.025;
    array<double,5> scale = {12, 3, 9, 5, 1};
    bool first = true;
    for (double k : ks) {
        array<Stats,5> d0, dc, h0_b0, h0_b1;
        Stats y2_at_amoc_b0, y2_at_amoc_b1;
        #pragma omp parallel for
        for (int r = 0; r < N; r++) {
            mt19937_64 rng0(1000003ULL * 1185 + r), rng1(1000003ULL * 1185 + r);
            normal_distribution<double> N0(0,1), N1(0,1);
            array<double,5> th = {1.5, 3.0, 4.0, 3.5, 3.0};
            for (int i = 0; i < 5; i++) {
                double g = N0(rng0); N1(rng1);
                th[i] *= exp(0.15 * g);
            }
            array<double,5> x0={-1,-1,-1,-1,-1}, x1={-1,-1,-1,-1,-1};
            array<double,5> ht0={-1,-1,-1,-1,-1}, ht1={-1,-1,-1,-1,-1};
            array<double,5> hc0={-1,-1,-1,-1,-1}, hc1={-1,-1,-1,-1,-1};
            array<double,5> dr0{}, dr1{};
            double y2a0 = NAN, y2a1 = NAN;
            for (int j = 0; j < n_steps; j++) {
                double T = 6.0 * j / n_steps;
                compute_drive(x0, 0, 0, dr0);
                compute_drive(x1, 1, 0, dr1);
                for (int i = 0; i < 5; i++) {
                    double h = dt / scale[i];
                    double z = 0.07 * sqrt(h) * N0(rng0);
                    x0[i] += h * (x0[i] - x0[i]*x0[i]*x0[i] + MU_C * T / th[i] + k * dr0[i]) + z;
                    x1[i] += h * (x1[i] - x1[i]*x1[i]*x1[i] + MU_C * T / th[i] + k * dr1[i]) + z;
                    if (x0[i] > X_C && hc0[i] < 0) hc0[i] = T;
                    if (x1[i] > X_C && hc1[i] < 0) hc1[i] = T;
                    if (x0[i] > 0.0 && ht0[i] < 0) { ht0[i] = T; if (i==1) y2a0 = clamp(0.5*(x0[2]+1.0),0.0,1.0); }
                    if (x1[i] > 0.0 && ht1[i] < 0) { ht1[i] = T; if (i==1) y2a1 = clamp(0.5*(x1[2]+1.0),0.0,1.0); }
                }
            }
            #pragma omp critical
            {
                for (int i = 0; i < 5; i++) {
                    if (ht0[i] >= 0) h0_b0[i].add(ht0[i]);
                    if (ht1[i] >= 0) h0_b1[i].add(ht1[i]);
                    if (ht0[i] >= 0 && ht1[i] >= 0) d0[i].add(ht1[i] - ht0[i]);
                    if (hc0[i] >= 0 && hc1[i] >= 0) dc[i].add(hc1[i] - hc0[i]);
                }
                if (!isnan(y2a0)) y2_at_amoc_b0.add(y2a0);
                if (!isnan(y2a1)) y2_at_amoc_b1.add(y2a1);
            }
        }
        if (!first) out << ",\n";
        first = false;
        out << setprecision(8) << "{\"k\":" << k
            << ",\"d0_mean\":["; for(int i=0;i<5;i++) out<<(i?",":"")<<d0[i].mean(); out<<"]"
            << ",\"d0_se\":["; for(int i=0;i<5;i++) out<<(i?",":"")<<d0[i].se(); out<<"]"
            << ",\"dc_mean\":["; for(int i=0;i<5;i++) out<<(i?",":"")<<dc[i].mean(); out<<"]"
            << ",\"y2_at_amoc_b0\":" << y2_at_amoc_b0.mean()
            << ",\"y2_at_amoc_b1\":" << y2_at_amoc_b1.mean()
            << ",\"amoc_hit0_b0\":" << h0_b0[1].mean()
            << ",\"amoc_hit0_b1\":" << h0_b1[1].mean() << "}";
    }
    out << "\n],\n";

    // B. Matched-relaxation-time EWS (scale-adaptive window W_i = 10*tau_i, eval = 25*tau_i)
    //    AND fixed slow ramp (rate = 0.002 -> n=120000) so even GIS gets 25+ relaxation times cleanly!
    out << "\"ews_matched_tau\": [\n";
    vector<int> emodes = {0, 1}; // CLAMP, HEAV0
    vector<double> eks = {0.0, 0.1, 0.2, 0.3, 0.4, 0.5};
    int eN = 192;
    int en_steps = 80000; // rate = 0.003 (2x slower than archive!)
    int stride = 10;      // dt_s = 0.25 -> 8000 samples over t in [0, 2000]
    int n_samp = en_steps / stride;
    first = true;
    for (int mode : emodes) {
        for (double k : eks) {
            if (k == 0.0 && mode == 1) continue;
            array<Stats,5> kt_var, kt_ar1, kt_var_far, kt_ar1_far, v_rat, a_diff;
            array<int,5> valid{};
            #pragma omp parallel for
            for (int r = 0; r < eN; r++) {
                mt19937_64 rng(8800001ULL + mode*100000 + (int)(k*100)*1000 + r);
                normal_distribution<double> N01(0,1);
                array<double,5> th = {1.5, 3.0, 4.0, 3.5, 3.0};
                array<double,5> x = {-1,-1,-1,-1,-1}, dr{};
                array<int,5> ci = {-1,-1,-1,-1,-1};
                array<vector<double>,5> ts;
                for (int i = 0; i < 5; i++) ts[i].reserve(n_samp);
                for (int j = 0; j < en_steps; j++) {
                    double T = 6.0 * j / en_steps;
                    compute_drive(x, 1, mode, dr);
                    for (int i = 0; i < 5; i++) {
                        double h = dt / scale[i];
                        x[i] += h * (x[i] - x[i]*x[i]*x[i] + MU_C * T / th[i] + k * dr[i]) + 0.07 * sqrt(h) * N01(rng);
                        if (x[i] > X_C && ci[i] < 0) ci[i] = j / stride;
                    }
                    if ((j + 1) % stride == 0) for (int i = 0; i < 5; i++) ts[i].push_back(x[i]);
                }
                vector<double> rtmp;
                for (int i = 0; i < 5; i++) {
                    // Window = 12 * tau_i time units (48 * tau_i samples), lag = 2 * tau_i samples (= 0.5 * tau_i time)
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
                        vs.push_back(v); as.push_back(a);
                    }
                    if (vs.size() < 12) continue;
                    double kv = kendall_tau(vs), ka = kendall_tau(as);
                    // Earlier segment [0, endi - evali/2]
                    int half = max(6, (int)vs.size() / 2);
                    double kvf = kendall_tau(vector<double>(vs.begin(), vs.begin()+half));
                    double kaf = kendall_tau(vector<double>(as.begin(), as.begin()+half));
                    #pragma omp critical
                    {
                        valid[i]++;
                        kt_var[i].add(kv); kt_ar1[i].add(ka);
                        kt_var_far[i].add(kvf); kt_ar1_far[i].add(kaf);
                        v_rat[i].add(vs.back() / max(1e-12, vb));
                        a_diff[i].add(as.back() - ab);
                    }
                }
            }
            if (!first) out << ",\n";
        first = false;
            out << setprecision(8) << "{\"mode\":" << mode << ",\"k\":" << k
                << ",\"valid\":["; for(int i=0;i<5;i++) out<<(i?",":"")<<valid[i]; out<<"]"
                << ",\"kt_var\":["; for(int i=0;i<5;i++) out<<(i?",":"")<<kt_var[i].mean(); out<<"]"
                << ",\"kt_var_se\":["; for(int i=0;i<5;i++) out<<(i?",":"")<<kt_var[i].se(); out<<"]"
                << ",\"kt_ar1\":["; for(int i=0;i<5;i++) out<<(i?",":"")<<kt_ar1[i].mean(); out<<"]"
                << ",\"kt_ar1_se\":["; for(int i=0;i<5;i++) out<<(i?",":"")<<kt_ar1[i].se(); out<<"]"
                << ",\"var_rat\":["; for(int i=0;i<5;i++) out<<(i?",":"")<<v_rat[i].mean(); out<<"]"
                << ",\"ar1_diff\":["; for(int i=0;i<5;i++) out<<(i?",":"")<<a_diff[i].mean(); out<<"]}";
        }
    }
    out << "\n],\n";

    // C. Overshoot comparison across modes (CLAMP, HEAV0, CLAMP_MONPOS) at Tp=2.2 and 2.6, b=0 and b=1
    out << "\"overshoot_modes\": [\n";
    vector<double> Tps = {2.2, 2.6};
    vector<int> omodes = {0, 1, 2};
    vector<double> oks = {0.0, 0.3, 0.5};
    double Tend = 1.0, rate = 0.006, hold = 200.0;
    int oN = 512;
    first = true;
    for (double Tp : Tps) {
        int n_up = (int)llround(Tp / (rate * dt));
        int n_dn = (int)llround((Tp - Tend) / (rate * dt));
        int n_hold = (int)llround(hold / dt);
        int n_tot = n_up + n_dn + n_hold;
        for (int mode : omodes) {
            for (double k : oks) {
                for (int b = 0; b <= 1; b++) {
                    if (k == 0.0 && b == 1) continue;
                    int end_tip[5]{}, recov[5]{}, gis_ok_atip = 0, atip = 0;
                    #pragma omp parallel for reduction(+:gis_ok_atip,atip)
                    for (int r = 0; r < oN; r++) {
                        mt19937_64 rng(6600001ULL + (uint64_t)(Tp*10)*100000ULL + r);
                        normal_distribution<double> N01(0,1);
                        array<double,5> th = {1.5, 3.0, 4.0, 3.5, 3.0};
                        for (int i = 0; i < 5; i++) th[i] *= exp(0.15 * N01(rng));
                        array<double,5> x = {-1,-1,-1,-1,-1}, dr{};
                        bool ec[5]{};
                        for (int j = 0; j < n_tot; j++) {
                            double T = (j < n_up) ? Tp*j/n_up : (j < n_up+n_dn ? Tp - (Tp-Tend)*(j-n_up)/n_dn : Tend);
                            compute_drive(x, b, mode, dr);
                            for (int i = 0; i < 5; i++) {
                                double h = dt / scale[i];
                                x[i] += h * (x[i] - x[i]*x[i]*x[i] + MU_C * T / th[i] + k * dr[i]) + 0.07 * sqrt(h) * N01(rng);
                                if (x[i] > X_C) ec[i] = true;
                            }
                        }
                        #pragma omp critical
                        {
                            for (int i = 0; i < 5; i++) {
                                if (x[i] > 0.0) end_tip[i]++;
                                if (ec[i] && x[i] <= 0.0) recov[i]++;
                            }
                            if (x[1] > 0.0) { atip++; if (x[0] <= 0.0) gis_ok_atip++; }
                        }
                    }
                    if (!first) out << ",\n";
        first = false;
                    out << setprecision(6) << "{\"Tp\":" << Tp << ",\"mode\":" << mode << ",\"k\":" << k << ",\"b\":" << b
                        << ",\"end_tip\":["; for(int i=0;i<5;i++) out<<(i?",":"")<<(double)end_tip[i]/oN; out<<"]"
                        << ",\"recov\":["; for(int i=0;i<5;i++) out<<(i?",":"")<<(double)recov[i]/oN; out<<"]"
                        << ",\"atip\":" << atip << ",\"gis_ok_atip\":" << gis_ok_atip << "}";
                }
            }
        }
    }
    out << "\n]\n}\n";
    return 0;
}
