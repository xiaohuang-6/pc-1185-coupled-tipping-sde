#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

static constexpr double MU_C = 2.0 / (3.0 * 1.7320508075688772935274463415059); // exact sqrt(4/27)
static constexpr double MU_C_ARCH = 0.3849;
static constexpr double X_C = -1.0 / 1.7320508075688772935274463415059;
static constexpr double PI = 3.1415926535897932384626433832795;

enum Mode {
    CLAMP_ARCH = 0,     // exact solve.cpp (MU_C_ARCH, EM, clamp)
    CLAMP_EXACT = 1,    // exact MU_C, clamp
    UNCLAMP = 2,        // Wunderling 2021 (x+1)/2
    HEAV0 = 3,          // 1_{x>0}
    HEAVC = 4,          // 1_{x>x_c}
    CLAMP_MONPOS = 5,   // MON coupling +0.3*y[1] (destabilizing)
    CLAMP_REALT = 6,    // realistic timescale separation {40,2,20,3,1}
    CLAMP_BADNOISE = 7, // sigma*sqrt(dt)/scale[i] (non-equipartition bug control)
    CLAMP_HEUN = 8      // stochastic Heun (RK2 drift) + exact MU_C
};

static inline double exact_saddle(double mu) {
    if (mu <= 0.0) return 0.0;
    if (mu >= MU_C) return X_C;
    double arg = clamp(mu / MU_C, -1.0, 1.0);
    double theta = acos(arg) / 3.0;
    return (2.0 / sqrt(3.0)) * cos(theta - 2.0 * PI / 3.0);
}

static inline double exact_lower(double mu) {
    if (mu >= MU_C) return X_C;
    double arg = clamp(mu / MU_C, -1.0, 1.0);
    double theta = acos(arg) / 3.0;
    return (2.0 / sqrt(3.0)) * cos(theta + 2.0 * PI / 3.0);
}

static inline double potential(double x, double mu) {
    return 0.25 * x * x * x * x - 0.5 * x * x - mu * x;
}

static inline double kramers_mfpt(double mu, double sigma, double tau) {
    double xm = exact_lower(mu);
    double xs = exact_saddle(mu);
    double dv = potential(xs, mu) - potential(xm, mu);
    double vpp_m = 3.0 * xm * xm - 1.0;
    double vpp_s = 1.0 - 3.0 * xs * xs;
    return tau * (2.0 * PI / sqrt(vpp_m * vpp_s)) * exp(2.0 * dv / (sigma * sigma));
}

static inline void compute_drive(const array<double,5>& x, int b, int mode, array<double,5>& drive) {
    array<double,5> y;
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

struct Stats {
    int n = 0;
    double sum = 0.0, sum2 = 0.0;
    void add(double v) { n++; sum += v; sum2 += v * v; }
    double mean() const { return n ? sum / n : NAN; }
    double sd() const {
        if (n < 2) return NAN;
        double m = sum / n;
        return sqrt(max(0.0, sum2 / n - m * m) * n / (n - 1.0));
    }
    double se() const { return n > 1 ? sd() / sqrt((double)n) : NAN; }
};

static inline double kendall_tau(const vector<double>& y) {
    int m = (int)y.size();
    if (m < 5) return NAN;
    long long conc = 0, disc = 0;
    // Subsample if large to keep O(m^2) instant
    vector<double> ys;
    if (m > 200) {
        int step = max(1, m / 200);
        for (int i = 0; i < m; i += step) ys.push_back(y[i]);
    } else {
        ys = y;
    }
    int k = (int)ys.size();
    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; j++) {
            double d = ys[j] - ys[i];
            if (d > 0) conc++;
            else if (d < 0) disc++;
        }
    }
    long long tot = conc + disc;
    return tot ? double(conc - disc) / double(tot) : 0.0;
}

static inline void detrend_stats(const vector<double>& x, int start, int W,
                                 double& var, double& ar1, double& skew,
                                 vector<double>& resid_out) {
    resid_out.resize(W);
    double mx = (W - 1) * 0.5;
    double my = 0.0;
    for (int i = 0; i < W; i++) my += x[start + i];
    my /= W;
    double sxy = 0.0, sxx = 0.0;
    for (int i = 0; i < W; i++) {
        double dx = i - mx;
        sxy += dx * (x[start + i] - my);
        sxx += dx * dx;
    }
    double slope = sxy / sxx;
    double intercept = my - slope * mx;
    double m1 = 0.0, m2 = 0.0, m3 = 0.0;
    for (int i = 0; i < W; i++) {
        double r = x[start + i] - (intercept + slope * i);
        resid_out[i] = r;
        m1 += r;
    }
    m1 /= W;
    for (int i = 0; i < W; i++) {
        double r = resid_out[i] - m1;
        resid_out[i] = r;
        m2 += r * r;
        m3 += r * r * r;
    }
    var = m2 / W;
    skew = (var > 1e-24) ? (m3 / W) / pow(var, 1.5) : 0.0;
    double c1 = 0.0, v0 = 0.0, v1 = 0.0;
    for (int i = 0; i < W - 1; i++) {
        c1 += resid_out[i] * resid_out[i + 1];
        v0 += resid_out[i] * resid_out[i];
        v1 += resid_out[i + 1] * resid_out[i + 1];
    }
    ar1 = (v0 > 1e-24 && v1 > 1e-24) ? c1 / sqrt(v0 * v1) : 0.0;
}

static inline double vec_corr(const vector<double>& a, const vector<double>& b, int lag = 0) {
    int n = (int)a.size() - lag;
    if (n < 5) return 0.0;
    double sa = 0, sb = 0, s2a = 0, s2b = 0, sab = 0;
    for (int i = 0; i < n; i++) {
        double u = a[i], v = b[i + lag];
        sa += u; sb += v;
    }
    sa /= n; sb /= n;
    for (int i = 0; i < n; i++) {
        double u = a[i] - sa, v = b[i + lag] - sb;
        s2a += u * u; s2b += v * v; sab += u * v;
    }
    return (s2a > 1e-24 && s2b > 1e-24) ? sab / sqrt(s2a * s2b) : 0.0;
}

static inline array<double,5> get_scales(int mode) {
    if (mode == CLAMP_REALT) return {40.0, 2.0, 20.0, 3.0, 1.0};
    return {12.0, 3.0, 9.0, 5.0, 1.0};
}

// Single trajectory integration returning hit times at 3 thresholds: x_s(mu), x_c, 0
struct TrajRes {
    array<double,5> th{};
    array<double,5> hit0{};
    array<double,5> hitc{};
    array<double,5> hits{};
    array<double,5> end{};
    int n_tipped_at_cut[6][5]{}; // cuts: 1.5, 2.0, 2.5, 3.0, 3.5, 4.0
};

TrajRes run_traj(uint64_t seed, double k, int b, int mode, int n_steps, double dt, double sigma,
                 double Tmax = 6.0, bool random_th = true) {
    mt19937_64 rng(seed);
    normal_distribution<double> N01(0.0, 1.0);
    array<double,5> th = {1.5, 3.0, 4.0, 3.5, 3.0};
    if (random_th) {
        for (int i = 0; i < 5; i++) th[i] *= exp(0.15 * N01(rng));
    }
    array<double,5> scale = get_scales(mode);
    double muc = (mode == CLAMP_ARCH) ? MU_C_ARCH : MU_C;
    array<double,5> x = {-1.0, -1.0, -1.0, -1.0, -1.0};
    array<double,5> hit0 = {-1, -1, -1, -1, -1};
    array<double,5> hitc = {-1, -1, -1, -1, -1};
    array<double,5> hits = {-1, -1, -1, -1, -1};
    array<double,5> drive{}, drive2{}, z{}, xp{};
    const double cuts[6] = {1.5, 2.0, 2.5, 3.0, 3.5, 4.0};
    TrajRes out;
    out.th = th;
    for (int j = 0; j < n_steps; j++) {
        double temp = Tmax * j / n_steps;
        compute_drive(x, b, mode, drive);
        if (mode == CLAMP_HEUN) {
            double temp_next = Tmax * (j + 1) / n_steps;
            for (int i = 0; i < 5; i++) {
                double h = dt / scale[i];
                double dW = sigma * sqrt(h) * N01(rng);
                z[i] = dW;
                double f1 = x[i] - x[i]*x[i]*x[i] + muc * temp / th[i] + k * drive[i];
                xp[i] = x[i] + h * f1 + dW;
            }
            compute_drive(xp, b, mode, drive2);
            for (int i = 0; i < 5; i++) {
                double h = dt / scale[i];
                double f1 = x[i] - x[i]*x[i]*x[i] + muc * temp / th[i] + k * drive[i];
                double f2 = xp[i] - xp[i]*xp[i]*xp[i] + muc * temp_next / th[i] + k * drive2[i];
                x[i] += 0.5 * h * (f1 + f2) + z[i];
                double mu_eff = muc * temp / th[i] + k * drive[i];
                if (x[i] > 0.0 && hit0[i] < 0) hit0[i] = temp;
                if (x[i] > X_C && hitc[i] < 0) hitc[i] = temp;
                if (x[i] > exact_saddle(mu_eff) && hits[i] < 0) hits[i] = temp;
            }
        } else {
            for (int i = 0; i < 5; i++) {
                double h = dt / scale[i];
                double noise = (mode == CLAMP_BADNOISE)
                    ? sigma * (sqrt(dt) / scale[i]) * N01(rng)
                    : sigma * sqrt(h) * N01(rng);
                double mu_eff = muc * temp / th[i] + k * drive[i];
                x[i] += h * (x[i] - x[i]*x[i]*x[i] + mu_eff) + noise;
                if (x[i] > 0.0 && hit0[i] < 0) hit0[i] = temp;
                if (x[i] > X_C && hitc[i] < 0) hitc[i] = temp;
                if (x[i] > exact_saddle(mu_eff) && hits[i] < 0) hits[i] = temp;
            }
        }
    }
    out.hit0 = hit0;
    out.hitc = hitc;
    out.hits = hits;
    out.end = x;
    for (int c = 0; c < 6; c++) {
        for (int i = 0; i < 5; i++) {
            out.n_tipped_at_cut[c][i] = (hit0[i] >= 0.0 && hit0[i] <= cuts[c]) ? 1 : 0;
        }
    }
    return out;
}

// Experiment 1: Kramers MFPT + equipartition check across tau in {1,3,5,9,12}
void exp_kramers(ofstream& out) {
    out << "\"exp1_kramers\": [\n";
    vector<double> mus = {0.26, 0.28, 0.30, 0.32, 0.34};
    vector<double> taus = {1.0, 3.0, 5.0, 9.0, 12.0};
    double sigma = 0.14; // moderate noise so Kramers transitions happen in O(10^2-10^4) time units
    double dt = 0.01;
    int N = 400;
    bool first = true;
    for (double mu : mus) {
        for (double tau : taus) {
            if (mu < 0.29 && tau > 3.0) continue; // keep runtime fast
            double theory = kramers_mfpt(mu, sigma, tau);
            if (theory > 2e4) continue;
            Stats st;
            double max_t = max(500.0, 12.0 * theory);
            int cens = 0;
            double xm = exact_lower(mu);
            double xs = exact_saddle(mu);
            double target = 0.2; // clearly over saddle
            #pragma omp parallel for reduction(+:cens)
            for (int r = 0; r < N; r++) {
                mt19937_64 rng(900001ULL + (uint64_t)(mu*1000)*10000 + (uint64_t)tau*1000 + r);
                normal_distribution<double> N01(0.0, 1.0);
                double x = xm;
                double h = dt / tau;
                double sq = sigma * sqrt(h);
                int max_steps = (int)(max_t / dt);
                double t_hit = -1.0;
                for (int j = 1; j <= max_steps; j++) {
                    x += h * (x - x*x*x + mu) + sq * N01(rng);
                    if (x > target) { t_hit = j * dt; break; }
                }
                #pragma omp critical
                {
                    if (t_hit >= 0) st.add(t_hit);
                    else cens++;
                }
            }
            if (!first) out << ",\n";
            first = false;
            out << setprecision(10)
                << "{\"mu\":" << mu << ",\"tau\":" << tau << ",\"sigma\":" << sigma
                << ",\"dt\":" << dt << ",\"N\":" << N << ",\"cens\":" << cens
                << ",\"theory_mfpt\":" << theory << ",\"sim_mfpt\":" << st.mean()
                << ",\"sim_se\":" << st.se() << ",\"ratio\":" << st.mean()/theory
                << ",\"ratio_over_tau\":" << (st.mean()/tau) << ",\"xs\":" << xs << "}";
        }
    }
    out << "\n],\n";
}

// Experiment 2: Exact Berglund-Gentz / Haberman slow-passage scaling + EM vs Heun convergence
void exp_convergence(ofstream& out) {
    out << "\"exp2_slow_passage\": [\n";
    vector<double> rates = {0.0006, 0.0012, 0.003, 0.006, 0.012, 0.024, 0.06, 0.12};
    vector<double> taus = {1.0, 3.0, 5.0, 9.0, 12.0};
    double T0 = 1.5;
    double a1 = 2.338107410459767;
    bool first = true;
    for (double rate : rates) {
        for (double tau : taus) {
            double dt = 0.01;
            double Tmax = 6.0;
            int n_steps = (int)llround(Tmax / (rate * dt));
            double x = -1.0;
            double tc = -1, t0 = -1, ts = -1;
            for (int j = 0; j < n_steps; j++) {
                double T = Tmax * j / n_steps;
                double mu = MU_C * T / T0;
                double h = dt / tau;
                double f1 = x - x*x*x + mu;
                double xp = x + h * f1;
                double Tn = Tmax * (j + 1) / n_steps;
                double f2 = xp - xp*xp*xp + MU_C * Tn / T0;
                x += 0.5 * h * (f1 + f2);
                if (x > exact_saddle(mu) && ts < 0) ts = T;
                if (x > X_C && tc < 0) tc = T;
                if (x > 0.0 && t0 < 0) t0 = T;
                if (t0 >= 0) break;
            }
            double bg_pred = a1 * pow(1.5, 1.0/3.0) * pow(T0, 1.0/3.0) * pow(tau * rate, 2.0/3.0);
            if (!first) out << ",\n";
            first = false;
            out << setprecision(10)
                << "{\"rate\":" << rate << ",\"tau\":" << tau << ",\"T0\":" << T0
                << ",\"dT_s\":" << (ts >= 0 ? ts - T0 : NAN)
                << ",\"dT_c\":" << (tc >= 0 ? tc - T0 : NAN)
                << ",\"dT_0\":" << (t0 >= 0 ? t0 - T0 : NAN)
                << ",\"bg_theory\":" << bg_pred
                << ",\"tau_rate\":" << (tau * rate) << "}";
        }
    }
    out << "\n],\n";

    // Weak + strong convergence of EM vs Heun using IDENTICAL fine Brownian increments
    out << "\"exp2_dt_convergence\": [\n";
    int N = 512;
    double dt_ref = 0.003125; // 40000 * 8 = 320000 steps over T_time = 1000
    int steps_ref = 320000;
    vector<int> stride_list = {16, 8, 4, 2}; // dt = 0.05, 0.025, 0.0125, 0.00625
    double k = 0.3; int b = 1; double sigma = 0.07;
    array<double,5> scale = {12,3,9,5,1};
    vector<array<Stats,5>> err_em(4), err_heun(4), diff0_em(4), diff0_heun(4);
    vector<array<Stats,5>> hit0_em(4), hit0_heun(4);
    array<Stats,5> hit0_ref;

    #pragma omp parallel for
    for (int r = 0; r < N; r++) {
        mt19937_64 rng(1000003ULL * 1185 + r);
        normal_distribution<double> N01(0.0, 1.0);
        array<double,5> th = {1.5, 3.0, 4.0, 3.5, 3.0};
        for (int i = 0; i < 5; i++) th[i] *= exp(0.15 * N01(rng));
        // Generate fine dW increments on the fly, accumulating into coarse buckets!
        // Use exact variance-preserving Brownian sum for each coarse step
        array<double,5> xr = {-1,-1,-1,-1,-1}, hr = {-1,-1,-1,-1,-1};
        array<array<double,5>,4> xe, xh, he, hh;
        for (int s = 0; s < 4; s++) {
            xe[s] = {-1,-1,-1,-1,-1}; xh[s] = {-1,-1,-1,-1,-1};
            he[s] = {-1,-1,-1,-1,-1}; hh[s] = {-1,-1,-1,-1,-1};
        }
        array<array<double,5>,4> acc_z{};
        array<double,5> dr{}, dr2{}, xp{};
        for (int j = 0; j < steps_ref; j++) {
            double T = 6.0 * j / steps_ref;
            double Tn = 6.0 * (j + 1) / steps_ref;
            array<double,5> dW;
            for (int i = 0; i < 5; i++) {
                double h = dt_ref / scale[i];
                dW[i] = sigma * sqrt(h) * N01(rng);
                for (int s = 0; s < 4; s++) acc_z[s][i] += dW[i];
            }
            // Reference Heun at dt_ref
            compute_drive(xr, b, CLAMP_EXACT, dr);
            for (int i = 0; i < 5; i++) {
                double h = dt_ref / scale[i];
                double f1 = xr[i] - xr[i]*xr[i]*xr[i] + MU_C * T / th[i] + k * dr[i];
                xp[i] = xr[i] + h * f1 + dW[i];
            }
            compute_drive(xp, b, CLAMP_EXACT, dr2);
            for (int i = 0; i < 5; i++) {
                double h = dt_ref / scale[i];
                double f1 = xr[i] - xr[i]*xr[i]*xr[i] + MU_C * T / th[i] + k * dr[i];
                double f2 = xp[i] - xp[i]*xp[i]*xp[i] + MU_C * Tn / th[i] + k * dr2[i];
                xr[i] += 0.5 * h * (f1 + f2) + dW[i];
                if (xr[i] > 0.0 && hr[i] < 0) hr[i] = T;
            }
            // Coarse updates
            for (int s = 0; s < 4; s++) {
                int stp = stride_list[s];
                if ((j + 1) % stp == 0) {
                    int j0 = j + 1 - stp;
                    double Tc = 6.0 * j0 / steps_ref;
                    double Tcn = 6.0 * (j + 1) / steps_ref;
                    double dtc = dt_ref * stp;
                    // EM
                    compute_drive(xe[s], b, CLAMP_EXACT, dr);
                    for (int i = 0; i < 5; i++) {
                        double h = dtc / scale[i];
                        xe[s][i] += h * (xe[s][i] - xe[s][i]*xe[s][i]*xe[s][i] + MU_C * Tc / th[i] + k * dr[i]) + acc_z[s][i];
                        if (xe[s][i] > 0.0 && he[s][i] < 0) he[s][i] = Tc;
                    }
                    // Heun
                    compute_drive(xh[s], b, CLAMP_EXACT, dr);
                    for (int i = 0; i < 5; i++) {
                        double h = dtc / scale[i];
                        double f1 = xh[s][i] - xh[s][i]*xh[s][i]*xh[s][i] + MU_C * Tc / th[i] + k * dr[i];
                        xp[i] = xh[s][i] + h * f1 + acc_z[s][i];
                    }
                    compute_drive(xp, b, CLAMP_EXACT, dr2);
                    for (int i = 0; i < 5; i++) {
                        double h = dtc / scale[i];
                        double f1 = xh[s][i] - xh[s][i]*xh[s][i]*xh[s][i] + MU_C * Tc / th[i] + k * dr[i];
                        double f2 = xp[i] - xp[i]*xp[i]*xp[i] + MU_C * Tcn / th[i] + k * dr2[i];
                        xh[s][i] += 0.5 * h * (f1 + f2) + acc_z[s][i];
                        if (xh[s][i] > 0.0 && hh[s][i] < 0) hh[s][i] = Tc;
                    }
                    acc_z[s] = {0,0,0,0,0};
                }
            }
        }
        #pragma omp critical
        {
            for (int i = 0; i < 5; i++) {
                if (hr[i] >= 0) hit0_ref[i].add(hr[i]);
                for (int s = 0; s < 4; s++) {
                    err_em[s][i].add(fabs(xe[s][i] - xr[i]));
                    err_heun[s][i].add(fabs(xh[s][i] - xr[i]));
                    if (he[s][i] >= 0) hit0_em[s][i].add(he[s][i]);
                    if (hh[s][i] >= 0) hit0_heun[s][i].add(hh[s][i]);
                    if (he[s][i] >= 0 && hr[i] >= 0) diff0_em[s][i].add(fabs(he[s][i] - hr[i]));
                    if (hh[s][i] >= 0 && hr[i] >= 0) diff0_heun[s][i].add(fabs(hh[s][i] - hr[i]));
                }
            }
        }
    }
    for (int s = 0; s < 4; s++) {
        double dtc = dt_ref * stride_list[s];
        if (s > 0) out << ",\n";
        out << setprecision(10) << "{\"dt\":" << dtc << ",\"N\":" << N << ",\"dt_ref\":" << dt_ref;
        out << ",\"em_end_L1\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<err_em[s][i].mean(); out<<"]";
        out << ",\"heun_end_L1\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<err_heun[s][i].mean(); out<<"]";
        out << ",\"em_hit0_L1\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<diff0_em[s][i].mean(); out<<"]";
        out << ",\"heun_hit0_L1\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<diff0_heun[s][i].mean(); out<<"]";
        out << ",\"em_hit0_bias\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<(hit0_em[s][i].mean()-hit0_ref[i].mean()); out<<"]";
        out << ",\"heun_hit0_bias\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<(hit0_heun[s][i].mean()-hit0_ref[i].mean()); out<<"]";
        out << "}";
    }
    out << "\n],\n";
}

// Experiment 3: Static coupled fold threshold (sigma=0, quasi-static) + stochastic ablation across modes, k, b
void exp_coupling_ablation(ofstream& out) {
    out << "\"exp3_static_thresholds\": [\n";
    vector<int> modes = {CLAMP_EXACT, UNCLAMP, HEAV0, HEAVC, CLAMP_MONPOS};
    vector<double> ks = {0.0, 0.1, 0.2, 0.3, 0.4, 0.5};
    bool first = true;
    array<double,5> th = {1.5, 3.0, 4.0, 3.5, 3.0};
    for (int mode : modes) {
        for (double k : ks) {
            for (int b = 0; b <= 1; b++) {
                // Quasi-static continuation: step T by 0.0005 and relax until residual < 1e-10
                array<double,5> x = {-1,-1,-1,-1,-1};
                array<double,5> hit0 = {-1,-1,-1,-1,-1}, hitc = {-1,-1,-1,-1,-1};
                array<double,5> dr{};
                int nT = 12000;
                double Tmax = 6.0;
                for (int step = 0; step <= nT; step++) {
                    double T = Tmax * step / nT;
                    // Relax with fixed T (adaptive pseudo-time)
                    for (int it = 0; it < 20000; it++) {
                        compute_drive(x, b, mode, dr);
                        double maxf = 0.0;
                        for (int i = 0; i < 5; i++) {
                            double f = x[i] - x[i]*x[i]*x[i] + MU_C * T / th[i] + k * dr[i];
                            x[i] += 0.05 * f;
                            maxf = max(maxf, fabs(f));
                        }
                        if (it > 20 && maxf < 1e-10) break;
                        // check crossing dynamically during cascade avalanche
                        for (int i = 0; i < 5; i++) {
                            if (x[i] > X_C && hitc[i] < 0) hitc[i] = T;
                            if (x[i] > 0.0 && hit0[i] < 0) hit0[i] = T;
                        }
                    }
                    for (int i = 0; i < 5; i++) {
                        if (x[i] > X_C && hitc[i] < 0) hitc[i] = T;
                        if (x[i] > 0.0 && hit0[i] < 0) hit0[i] = T;
                    }
                }
                if (!first) out << ",\n";
                first = false;
                out << setprecision(10) << "{\"mode\":" << mode << ",\"k\":" << k << ",\"b\":" << b;
                out << ",\"stat_hitc\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<hitc[i]; out<<"]";
                out << ",\"stat_hit0\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<hit0[i]; out<<"]";
                out << ",\"stat_end\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<x[i]; out<<"]}";
            }
        }
    }
    out << "\n],\n";

    out << "\"exp3_stochastic_ablation\": [\n";
    vector<int> smodes = {CLAMP_ARCH, CLAMP_EXACT, UNCLAMP, HEAV0, HEAVC, CLAMP_MONPOS, CLAMP_REALT, CLAMP_BADNOISE};
    vector<double> sks = {0.0, 0.1, 0.2, 0.3, 0.4, 0.5};
    int N = 1024;
    first = true;
    for (int mode : smodes) {
        for (double k : sks) {
            for (int b = 0; b <= 1; b++) {
                if (k == 0.0 && b == 1 && mode != CLAMP_ARCH) continue;
                int n_steps = (mode == CLAMP_REALT) ? 40000 : 40000;
                double dt = 0.025;
                array<Stats,5> h0, hc, hs, en;
                array<int,5> cens0{}, censc{};
                int amoc_lt_gis = 0, wais_lt_mon = 0, amz_first = 0;
                array<int,5> first_cnt{};
                Stats cascade_span, lag_gis_amoc, lag_amoc_wais, lag_amoc_amz;
                double cut_prob[6][5]{};
                int all_tipped = 0;
                // Independent seed per (mode, k, b) batch to avoid hidden CRN illusions
                uint64_t base_seed = 7770001ULL + (uint64_t)mode * 1000000ULL + (uint64_t)(k*100)*10000ULL + (uint64_t)b * 5000ULL;
                #pragma omp parallel for reduction(+:amoc_lt_gis,wais_lt_mon,amz_first,all_tipped)
                for (int r = 0; r < N; r++) {
                    TrajRes tr = run_traj(base_seed + r, k, b, mode, n_steps, dt, 0.07, 6.0, true);
                    #pragma omp critical
                    {
                        double mn = 1e9, mx = -1e9;
                        int fi = 0;
                        bool allok = true;
                        for (int i = 0; i < 5; i++) {
                            if (tr.hit0[i] >= 0) h0[i].add(tr.hit0[i]); else { cens0[i]++; allok = false; }
                            if (tr.hitc[i] >= 0) hc[i].add(tr.hitc[i]); else censc[i]++;
                            if (tr.hits[i] >= 0) hs[i].add(tr.hits[i]);
                            en[i].add(tr.end[i]);
                            double v = tr.hit0[i] >= 0 ? tr.hit0[i] : 1e9;
                            if (v < mn) { mn = v; fi = i; }
                            if (tr.hit0[i] >= 0) mx = max(mx, tr.hit0[i]);
                            for (int c = 0; c < 6; c++) cut_prob[c][i] += tr.n_tipped_at_cut[c][i];
                        }
                        first_cnt[fi]++;
                        if (fi == 3) amz_first++;
                        if (allok) { all_tipped++; cascade_span.add(mx - mn); }
                        double g = tr.hit0[0] >= 0 ? tr.hit0[0] : 1e9;
                        double a = tr.hit0[1] >= 0 ? tr.hit0[1] : 1e9;
                        double w = tr.hit0[2] >= 0 ? tr.hit0[2] : 1e9;
                        double m = tr.hit0[4] >= 0 ? tr.hit0[4] : 1e9;
                        if (a < g) amoc_lt_gis++;
                        if (w < m) wais_lt_mon++;
                        if (tr.hit0[0] >= 0 && tr.hit0[1] >= 0) lag_gis_amoc.add(tr.hit0[1] - tr.hit0[0]);
                        if (tr.hit0[1] >= 0 && tr.hit0[2] >= 0) lag_amoc_wais.add(tr.hit0[2] - tr.hit0[1]);
                        if (tr.hit0[1] >= 0 && tr.hit0[3] >= 0) lag_amoc_amz.add(tr.hit0[3] - tr.hit0[1]);
                    }
                }
                if (!first) out << ",\n";
                first = false;
                out << setprecision(8) << "{\"mode\":" << mode << ",\"k\":" << k << ",\"b\":" << b << ",\"N\":" << N;
                out << ",\"hit0_mean\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<h0[i].mean(); out<<"]";
                out << ",\"hit0_se\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<h0[i].se(); out<<"]";
                out << ",\"hitc_mean\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<hc[i].mean(); out<<"]";
                out << ",\"hits_mean\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<hs[i].mean(); out<<"]";
                out << ",\"end_mean\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<en[i].mean(); out<<"]";
                out << ",\"cens0\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<cens0[i]; out<<"]";
                out << ",\"P_amoc_lt_gis\":" << (double)amoc_lt_gis / N;
                out << ",\"P_wais_lt_mon\":" << (double)wais_lt_mon / N;
                out << ",\"P_amz_first\":" << (double)amz_first / N;
                out << ",\"first_cnt\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<first_cnt[i]; out<<"]";
                out << ",\"all_tipped\":" << all_tipped;
                out << ",\"span_mean\":" << cascade_span.mean();
                out << ",\"span_se\":" << cascade_span.se();
                out << ",\"lag_ga\":" << lag_gis_amoc.mean();
                out << ",\"lag_aw\":" << lag_amoc_wais.mean();
                out << ",\"lag_az\":" << lag_amoc_amz.mean();
                out << ",\"P_cut\":[";
                for (int c=0;c<6;c++) {
                    out << (c?",":"") << "[";
                    for (int i=0;i<5;i++) out << (i?",":"") << cut_prob[c][i]/N;
                    out << "]";
                }
                out << "]}";
            }
        }
    }
    out << "\n],\n";
}

// Experiment 4: Ramp-rate sweep x coupling x sign -> cascade reversal phase diagram
void exp_ramp_sweep(ofstream& out) {
    out << "\"exp4_ramp_sweep\": [\n";
    vector<double> rates = {0.0015, 0.003, 0.006, 0.012, 0.024, 0.06, 0.12};
    vector<double> ks = {0.0, 0.1, 0.2, 0.3, 0.4, 0.5};
    double dt = 0.025;
    int N = 512;
    bool first = true;
    for (double rate : rates) {
        int n_steps = (int)llround(6.0 / (rate * dt));
        for (double k : ks) {
            for (int b = 0; b <= 1; b++) {
                if (k == 0.0 && b == 1) continue;
                // Test both CLAMP_EXACT and HEAV0 at selected rates
                int n_modes = (rate == 0.0015 || rate == 0.006 || rate == 0.024 || rate == 0.12) ? 2 : 1;
                for (int mi = 0; mi < n_modes; mi++) {
                    int mode = (mi == 0) ? CLAMP_EXACT : HEAV0;
                    array<Stats,5> h0, hc;
                    int amoc_lt_gis = 0, wais_lt_mon = 0, amz_first = 0, all_tipped = 0;
                    array<int,5> cens0{};
                    Stats span;
                    uint64_t base_seed = 4400001ULL + (uint64_t)mode*5000000ULL + (uint64_t)n_steps*100ULL + (uint64_t)(k*10)*10000ULL + b*3000ULL;
                    #pragma omp parallel for reduction(+:amoc_lt_gis,wais_lt_mon,amz_first,all_tipped)
                    for (int r = 0; r < N; r++) {
                        // Use CRN paired between b=0 and b=1 within same (rate,k,mode) for crisp Δb!
                        uint64_t s_seed = 4400001ULL + (uint64_t)mode*5000000ULL + (uint64_t)n_steps*10ULL + (uint64_t)(k*10)*1000ULL + r;
                        (void)base_seed;
                        TrajRes tr = run_traj(s_seed, k, b, mode, n_steps, dt, 0.07, 6.0, true);
                        #pragma omp critical
                        {
                            double mn = 1e9, mx = -1e9; int fi = 0; bool ok = true;
                            for (int i = 0; i < 5; i++) {
                                if (tr.hit0[i] >= 0) h0[i].add(tr.hit0[i]); else { cens0[i]++; ok = false; }
                                if (tr.hitc[i] >= 0) hc[i].add(tr.hitc[i]);
                                double v = tr.hit0[i] >= 0 ? tr.hit0[i] : 1e9;
                                if (v < mn) { mn = v; fi = i; }
                                if (tr.hit0[i] >= 0) mx = max(mx, tr.hit0[i]);
                            }
                            if (fi == 3) amz_first++;
                            if (ok) { all_tipped++; span.add(mx - mn); }
                            double g = tr.hit0[0] >= 0 ? tr.hit0[0] : 1e9;
                            double a = tr.hit0[1] >= 0 ? tr.hit0[1] : 1e9;
                            double w = tr.hit0[2] >= 0 ? tr.hit0[2] : 1e9;
                            double m = tr.hit0[4] >= 0 ? tr.hit0[4] : 1e9;
                            if (a < g) amoc_lt_gis++;
                            if (w < m) wais_lt_mon++;
                        }
                    }
                    if (!first) out << ",\n";
                    first = false;
                    out << setprecision(8) << "{\"mode\":" << mode << ",\"rate\":" << rate << ",\"n_steps\":" << n_steps
                        << ",\"k\":" << k << ",\"b\":" << b << ",\"N\":" << N;
                    out << ",\"hit0_mean\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<h0[i].mean(); out<<"]";
                    out << ",\"hitc_mean\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<hc[i].mean(); out<<"]";
                    out << ",\"cens0\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<cens0[i]; out<<"]";
                    out << ",\"P_amoc_lt_gis\":" << (double)amoc_lt_gis / N;
                    out << ",\"P_wais_lt_mon\":" << (double)wais_lt_mon / N;
                    out << ",\"P_amz_first\":" << (double)amz_first / N;
                    out << ",\"all_tipped\":" << all_tipped;
                    out << ",\"span_mean\":" << span.mean();
                    out << "}";
                }
            }
        }
    }
    out << "\n],\n";
}

// Experiment 5: Early-Warning Signals (Var, AR(1), Skew, Kendall-tau, and Cross-Correlation)
void exp_ews(ofstream& out) {
    out << "\"exp5_ews\": [\n";
    vector<int> modes = {CLAMP_EXACT, HEAV0};
    vector<double> ks = {0.0, 0.1, 0.2, 0.3, 0.4};
    int N = 256;
    int n_steps = 40000;
    double dt = 0.025;
    int stride = 20; // sampling dt_s = 0.5, 2000 samples over t in [0, 1000]
    int W = 80;      // window length = 40 time units
    int guard = 10;  // exclude last 5 time units before crossing x_c to avoid jump contamination
    int eval_len = 240; // evaluate trend over last 120 time units before guard (if available)
    bool first = true;

    for (int mode : modes) {
        for (double k : ks) {
            int b = 1;
            if (k == 0.0 && mode == HEAV0) continue;
            array<Stats,5> kt_var, kt_ar1, kt_skew, kt_var_early, kt_ar1_early;
            array<Stats,5> mean_var_end, mean_ar1_end, mean_var_base, mean_ar1_base;
            array<Stats,5> hitc_st;
            // Cross-correlations between driver j and element i before element i tips:
            // pairs: (0->1 GIS->AMOC), (1->2 AMOC->WAIS), (1->3 AMOC->AMZ), (1->0 AMOC->GIS), (1->4 AMOC->MON), (4->3 MON->AMZ)
            const int pairs[6][2] = {{0,1},{1,2},{1,3},{1,0},{1,4},{4,3}};
            array<Stats,6> xcorr_end, xcorr_base, kt_xcorr, kt_drv_var;
            array<int,5> valid_n{};

            #pragma omp parallel for
            for (int r = 0; r < N; r++) {
                mt19937_64 rng(5500001ULL + (uint64_t)mode*1000000ULL + (uint64_t)(k*10)*10000ULL + r);
                normal_distribution<double> N01(0.0, 1.0);
                // Fixed baseline thresholds {1.5,3,4,3.5,3} so pre-tipping regimes are cleanly isolated!
                array<double,5> th = {1.5, 3.0, 4.0, 3.5, 3.0};
                array<double,5> scale = {12.0, 3.0, 9.0, 5.0, 1.0};
                array<double,5> x = {-1,-1,-1,-1,-1}, dr{};
                array<int,5> cross_idx = {-1,-1,-1,-1,-1};
                array<double,5> cross_T = {-1,-1,-1,-1,-1};
                int n_samp = n_steps / stride;
                array<vector<double>,5> ts;
                for (int i = 0; i < 5; i++) ts[i].reserve(n_samp);

                for (int j = 0; j < n_steps; j++) {
                    double T = 6.0 * j / n_steps;
                    compute_drive(x, b, mode, dr);
                    for (int i = 0; i < 5; i++) {
                        double h = dt / scale[i];
                        x[i] += h * (x[i] - x[i]*x[i]*x[i] + MU_C * T / th[i] + k * dr[i]) + 0.07 * sqrt(h) * N01(rng);
                        if (x[i] > X_C && cross_idx[i] < 0) {
                            cross_idx[i] = j / stride;
                            cross_T[i] = T;
                        }
                    }
                    if ((j + 1) % stride == 0) {
                        for (int i = 0; i < 5; i++) ts[i].push_back(x[i]);
                    }
                }
                // Compute sliding EWS strictly before cross_idx[i] - guard
                array<vector<double>,5> vs, as, sks;
                array<vector<double>,5> resid_last, resid_base;
                vector<double> rtmp_i, rtmp_j;

                array<double,5> lkt_v{}, lkt_a{}, lkt_s{}, lkt_ve{}, lkt_ae{};
                array<double,5> lv_e{}, la_e{}, lv_b{}, la_b{};
                array<bool,5> ok{};
                for (int i = 0; i < 5; i++) {
                    int end_i = (cross_idx[i] >= 0 ? cross_idx[i] : n_samp) - guard;
                    if (end_i < W + 40) continue;
                    int st_i = max(0, end_i - W - eval_len);
                    // Baseline window near start [0, W]
                    double vb, ab, sb;
                    detrend_stats(ts[i], 0, W, vb, ab, sb, resid_base[i]);
                    for (int s = st_i; s <= end_i - W; s += 2) {
                        double v, a, sk;
                        detrend_stats(ts[i], s, W, v, a, sk, rtmp_i);
                        vs[i].push_back(v);
                        as[i].push_back(a);
                        sks[i].push_back(sk);
                    }
                    if (vs[i].size() < 20) continue;
                    ok[i] = true;
                    lkt_v[i] = kendall_tau(vs[i]);
                    lkt_a[i] = kendall_tau(as[i]);
                    lkt_s[i] = kendall_tau(sks[i]);
                    // "Early" trend: first 2/3 of eval window (before immediate cascade spike)
                    int h2 = (int)(vs[i].size() * 2 / 3);
                    vector<double> v_early(vs[i].begin(), vs[i].begin() + h2);
                    vector<double> a_early(as[i].begin(), as[i].begin() + h2);
                    lkt_ve[i] = kendall_tau(v_early);
                    lkt_ae[i] = kendall_tau(a_early);
                    lv_e[i] = vs[i].back(); la_e[i] = as[i].back();
                    lv_b[i] = vb; la_b[i] = ab;
                }
                // Cross-correlations over sliding windows ending strictly before victim crosses x_c - guard
                array<double,6> lxc_e{}, lxc_b{}, lkt_xc{}, lkt_dv{};
                array<bool,6> okp{};
                for (int p = 0; p < 6; p++) {
                    int drv = pairs[p][0], vic = pairs[p][1];
                    int end_v = (cross_idx[vic] >= 0 ? cross_idx[vic] : n_samp) - guard;
                    if (end_v < W + 40) continue;
                    int st_v = max(0, end_v - W - eval_len);
                    double dummy1, dummy2, dummy3;
                    detrend_stats(ts[drv], 0, W, dummy1, dummy2, dummy3, rtmp_j);
                    detrend_stats(ts[vic], 0, W, dummy1, dummy2, dummy3, rtmp_i);
                    lxc_b[p] = vec_corr(rtmp_j, rtmp_i, 0);
                    vector<double> xcs, dvs;
                    for (int s = st_v; s <= end_v - W; s += 4) {
                        double vd;
                        detrend_stats(ts[drv], s, W, vd, dummy2, dummy3, rtmp_j);
                        detrend_stats(ts[vic], s, W, dummy1, dummy2, dummy3, rtmp_i);
                        xcs.push_back(fabs(vec_corr(rtmp_j, rtmp_i, 0)));
                        dvs.push_back(vd);
                    }
                    if (xcs.size() < 10) continue;
                    okp[p] = true;
                    lxc_e[p] = xcs.back();
                    lkt_xc[p] = kendall_tau(xcs);
                    lkt_dv[p] = kendall_tau(dvs);
                }

                #pragma omp critical
                {
                    for (int i = 0; i < 5; i++) {
                        if (cross_T[i] >= 0) hitc_st[i].add(cross_T[i]);
                        if (!ok[i]) continue;
                        valid_n[i]++;
                        kt_var[i].add(lkt_v[i]);
                        kt_ar1[i].add(lkt_a[i]);
                        kt_skew[i].add(lkt_s[i]);
                        kt_var_early[i].add(lkt_ve[i]);
                        kt_ar1_early[i].add(lkt_ae[i]);
                        mean_var_end[i].add(lv_e[i]);
                        mean_ar1_end[i].add(la_e[i]);
                        mean_var_base[i].add(lv_b[i]);
                        mean_ar1_base[i].add(la_b[i]);
                    }
                    for (int p = 0; p < 6; p++) {
                        if (!okp[p]) continue;
                        xcorr_base[p].add(lxc_b[p]);
                        xcorr_end[p].add(lxc_e[p]);
                        kt_xcorr[p].add(lkt_xc[p]);
                        kt_drv_var[p].add(lkt_dv[p]);
                    }
                }
            }
            if (!first) out << ",\n";
            first = false;
            out << setprecision(8) << "{\"mode\":" << mode << ",\"k\":" << k << ",\"b\":" << b << ",\"N\":" << N;
            out << ",\"valid_n\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<valid_n[i]; out<<"]";
            out << ",\"hitc_mean\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<hitc_st[i].mean(); out<<"]";
            out << ",\"kt_var_mean\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<kt_var[i].mean(); out<<"]";
            out << ",\"kt_var_se\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<kt_var[i].se(); out<<"]";
            out << ",\"kt_ar1_mean\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<kt_ar1[i].mean(); out<<"]";
            out << ",\"kt_ar1_se\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<kt_ar1[i].se(); out<<"]";
            out << ",\"kt_skew_mean\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<kt_skew[i].mean(); out<<"]";
            out << ",\"kt_var_early\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<kt_var_early[i].mean(); out<<"]";
            out << ",\"kt_ar1_early\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<kt_ar1_early[i].mean(); out<<"]";
            out << ",\"var_ratio\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<(mean_var_end[i].mean()/mean_var_base[i].mean()); out<<"]";
            out << ",\"ar1_end\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<mean_ar1_end[i].mean(); out<<"]";
            out << ",\"ar1_base\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<mean_ar1_base[i].mean(); out<<"]";
            out << ",\"xcorr_end\":["; for (int p=0;p<6;p++) out<<(p?",":"")<<xcorr_end[p].mean(); out<<"]";
            out << ",\"kt_xcorr\":["; for (int p=0;p<6;p++) out<<(p?",":"")<<kt_xcorr[p].mean(); out<<"]";
            out << ",\"kt_drv_var\":["; for (int p=0;p<6;p++) out<<(p?",":"")<<kt_drv_var[p].mean(); out<<"]";
            out << "}";
        }
    }
    out << "\n],\n";
}

// Experiment 6: Overshoot reversibility & AMOC-induced GIS rescue window
void exp_overshoot(ofstream& out) {
    out << "\"exp6_overshoot\": [\n";
    vector<double> Tpeaks = {1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.5, 4.0};
    vector<double> ks = {0.0, 0.1, 0.2, 0.3, 0.4, 0.5};
    double Tend = 1.0;
    double rate = 0.006; // matched to production ramp rate!
    double dt = 0.025;
    double hold_time = 200.0;
    int N = 512;
    bool first = true;
    for (double Tpeak : Tpeaks) {
        int n_up = (int)llround(Tpeak / (rate * dt));
        int n_dn = (int)llround((Tpeak - Tend) / (rate * dt));
        int n_hold = (int)llround(hold_time / dt);
        int n_tot = n_up + n_dn + n_hold;
        for (double k : ks) {
            for (int b = 0; b <= 1; b++) {
                if (k == 0.0 && b == 1) continue;
                int ever_c[5]{}, ever_0[5]{}, end_tip[5]{}, transient_recov[5]{};
                int gis_saved_when_amoc_tip = 0, amoc_tipped_n = 0;
                #pragma omp parallel for reduction(+:gis_saved_when_amoc_tip,amoc_tipped_n)
                for (int r = 0; r < N; r++) {
                    mt19937_64 rng(6600001ULL + (uint64_t)(Tpeak*10)*100000ULL + r);
                    normal_distribution<double> N01(0.0, 1.0);
                    array<double,5> th = {1.5, 3.0, 4.0, 3.5, 3.0};
                    for (int i = 0; i < 5; i++) th[i] *= exp(0.15 * N01(rng));
                    array<double,5> scale = {12, 3, 9, 5, 1};
                    array<double,5> x = {-1,-1,-1,-1,-1}, dr{};
                    bool ec[5]{}, e0[5]{};
                    for (int j = 0; j < n_tot; j++) {
                        double T;
                        if (j < n_up) T = Tpeak * j / n_up;
                        else if (j < n_up + n_dn) T = Tpeak - (Tpeak - Tend) * (j - n_up) / n_dn;
                        else T = Tend;
                        compute_drive(x, b, CLAMP_EXACT, dr);
                        for (int i = 0; i < 5; i++) {
                            double h = dt / scale[i];
                            x[i] += h * (x[i] - x[i]*x[i]*x[i] + MU_C * T / th[i] + k * dr[i]) + 0.07 * sqrt(h) * N01(rng);
                            if (x[i] > X_C) ec[i] = true;
                            if (x[i] > 0.0) e0[i] = true;
                        }
                    }
                    #pragma omp critical
                    {
                        for (int i = 0; i < 5; i++) {
                            if (ec[i]) ever_c[i]++;
                            if (e0[i]) ever_0[i]++;
                            if (x[i] > 0.0) end_tip[i]++;
                            if (ec[i] && x[i] <= 0.0) transient_recov[i]++;
                        }
                        if (x[1] > 0.0) {
                            amoc_tipped_n++;
                            if (x[0] <= 0.0) gis_saved_when_amoc_tip++;
                        }
                    }
                }
                if (!first) out << ",\n";
                first = false;
                out << setprecision(8) << "{\"Tpeak\":" << Tpeak << ",\"k\":" << k << ",\"b\":" << b << ",\"N\":" << N;
                out << ",\"P_ever_c\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<(double)ever_c[i]/N; out<<"]";
                out << ",\"P_ever_0\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<(double)ever_0[i]/N; out<<"]";
                out << ",\"P_end_tip\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<(double)end_tip[i]/N; out<<"]";
                out << ",\"P_recov\":["; for (int i=0;i<5;i++) out<<(i?",":"")<<(double)transient_recov[i]/N; out<<"]";
                out << ",\"amoc_tipped_n\":" << amoc_tipped_n << ",\"gis_saved_given_amoc\":" << gis_saved_when_amoc_tip << "}";
            }
        }
    }
    out << "\n]\n";
}

int main(int argc, char** argv) {
    string outpath = (argc > 1) ? argv[1] : "suite_out.json";
    ofstream out(outpath);
    if (!out) return 1;
    out << "{\n";
    double t0 = omp_get_wtime();
    cerr << "Running Exp 1 (Kramers)...\n"; exp_kramers(out);
    cerr << "  done in " << omp_get_wtime() - t0 << "s\n";
    cerr << "Running Exp 2 (Slow-passage + dt conv)...\n"; exp_convergence(out);
    cerr << "  done in " << omp_get_wtime() - t0 << "s\n";
    cerr << "Running Exp 3 (Coupling ablation + static)...\n"; exp_coupling_ablation(out);
    cerr << "  done in " << omp_get_wtime() - t0 << "s\n";
    cerr << "Running Exp 4 (Ramp sweep)...\n"; exp_ramp_sweep(out);
    cerr << "  done in " << omp_get_wtime() - t0 << "s\n";
    cerr << "Running Exp 5 (EWS)...\n"; exp_ews(out);
    cerr << "  done in " << omp_get_wtime() - t0 << "s\n";
    cerr << "Running Exp 6 (Overshoot)...\n"; exp_overshoot(out);
    cerr << "  done in " << omp_get_wtime() - t0 << "s\n";
    out << "}\n";
    out.close();
    cerr << "All done in " << omp_get_wtime() - t0 << "s -> " << outpath << "\n";
    return 0;
}
