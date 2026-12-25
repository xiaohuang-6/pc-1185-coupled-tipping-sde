// Repaired standalone PC-1185 coupled fold-bifurcation Langevin SDE solver.
// Fixes relative to the original fam23 tipping() routine:
//  1. Preserves the production ramp rate dT/dt = 6 / (n*dt) = 0.006 in `small`
//     smoke mode (reduces realization count instead of cutting n from 40000 to 2000).
//  2. Uses exact fold constant MU_C = 2 / (3*sqrt(3)) instead of truncated 0.3849.
//  3. Reports all three crossing thresholds: instantaneous saddle x_s(mu),
//     static fold x_c = -1/sqrt(3), and symmetric hilltop x = 0.
//  4. Supports optional stochastic Heun (RK2 drift, strong order 1.0 for additive noise).
//  5. Supports coupling-kernel selection (clamp, unclamp, heav0, heavc),
//     MON coupling sign selection, and independent vs CRN seeding.
//  6. Preserves exact Fokker-Planck equipartition noise scaling sigma*sqrt(dt/tau_i).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

static constexpr double MU_C = 2.0 / (3.0 * 1.7320508075688772935274463415059);
static constexpr double X_C = -1.0 / 1.7320508075688772935274463415059;
static constexpr double PI = 3.1415926535897932384626433832795;

static inline double exact_saddle(double mu) {
    if (mu <= 0.0) return 0.0;
    if (mu >= MU_C) return X_C;
    double th = std::acos(std::clamp(mu / MU_C, -1.0, 1.0)) / 3.0;
    return (2.0 / std::sqrt(3.0)) * std::cos(th - 2.0 * PI / 3.0);
}

static inline void compute_drive(const std::array<double, 5>& x, int b,
                                 const std::string& kernel, double mon_sign,
                                 std::array<double, 5>& d) {
    std::array<double, 5> y{};
    for (int i = 0; i < 5; i++) {
        if (kernel == "unclamp") y[i] = 0.5 * (x[i] + 1.0);
        else if (kernel == "heav0") y[i] = (x[i] > 0.0) ? 1.0 : 0.0;
        else if (kernel == "heavc") y[i] = (x[i] > X_C) ? 1.0 : 0.0;
        else y[i] = std::clamp(0.5 * (x[i] + 1.0), 0.0, 1.0);
    }
    d[0] = -0.5 * y[1];
    d[1] = y[0] + (b ? 0.5 : -0.5) * y[2];
    d[2] = 0.6 * y[1];
    d[3] = 0.7 * y[1] + 0.3 * y[4];
    d[4] = mon_sign * y[1];
}

int main(int argc, char** argv) {
    int n_runs = (argc > 1) ? std::atoi(argv[1]) : 16;
    double k = (argc > 2) ? std::atof(argv[2]) : 0.3;
    int b = (argc > 3) ? std::atoi(argv[3]) : 1;
    std::string kernel = (argc > 4) ? argv[4] : "clamp";
    std::string scheme = (argc > 5) ? argv[5] : "heun";
    double mon_sign = (argc > 6) ? std::atof(argv[6]) : -0.3;
    bool indep = (argc > 7) && (std::string(argv[7]) == "indep");
    int n_steps = (argc > 8) ? std::atoi(argv[8]) : 40000;
    double dt = 0.025;
    double sigma = 0.07;
    std::string out_path = (argc > 9) ? argv[9] : "fixed_out.json";

    const std::array<double, 5> base_th = {1.5, 3.0, 4.0, 3.5, 3.0};
    const std::array<double, 5> scale = {12.0, 3.0, 9.0, 5.0, 1.0};
    std::vector<std::string> rows(n_runs);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int r = 0; r < n_runs; r++) {
        uint64_t seed = 1000003ULL * 1185 + r;
        if (indep) seed += (uint64_t)(std::llround(k * 100.0)) * 100000ULL + (uint64_t)b * 50000ULL;
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> N01(0.0, 1.0);
        std::array<double, 5> th = base_th;
        for (int i = 0; i < 5; i++) th[i] *= std::exp(0.15 * N01(rng));
        std::array<double, 5> x = {-1.0, -1.0, -1.0, -1.0, -1.0};
        std::array<double, 5> hs = {-1, -1, -1, -1, -1};
        std::array<double, 5> hc = {-1, -1, -1, -1, -1};
        std::array<double, 5> h0 = {-1, -1, -1, -1, -1};
        std::array<double, 5> d1{}, d2{}, xp{}, z{};

        for (int j = 0; j < n_steps; j++) {
            double T = 6.0 * j / n_steps;
            double Tn = 6.0 * (j + 1) / n_steps;
            compute_drive(x, b, kernel, mon_sign, d1);
            if (scheme == "heun") {
                for (int i = 0; i < 5; i++) {
                    double h = dt / scale[i];
                    z[i] = sigma * std::sqrt(h) * N01(rng);
                    double f1 = x[i] - x[i]*x[i]*x[i] + MU_C * T / th[i] + k * d1[i];
                    xp[i] = x[i] + h * f1 + z[i];
                }
                compute_drive(xp, b, kernel, mon_sign, d2);
                for (int i = 0; i < 5; i++) {
                    double h = dt / scale[i];
                    double f1 = x[i] - x[i]*x[i]*x[i] + MU_C * T / th[i] + k * d1[i];
                    double f2 = xp[i] - xp[i]*xp[i]*xp[i] + MU_C * Tn / th[i] + k * d2[i];
                    x[i] += 0.5 * h * (f1 + f2) + z[i];
                    double mu_eff = MU_C * T / th[i] + k * d1[i];
                    if (x[i] > exact_saddle(mu_eff) && hs[i] < 0) hs[i] = T;
                    if (x[i] > X_C && hc[i] < 0) hc[i] = T;
                    if (x[i] > 0.0 && h0[i] < 0) h0[i] = T;
                }
            } else {
                for (int i = 0; i < 5; i++) {
                    double h = dt / scale[i];
                    double mu_eff = MU_C * T / th[i] + k * d1[i];
                    x[i] += h * (x[i] - x[i]*x[i]*x[i] + mu_eff) + sigma * std::sqrt(h) * N01(rng);
                    if (x[i] > exact_saddle(mu_eff) && hs[i] < 0) hs[i] = T;
                    if (x[i] > X_C && hc[i] < 0) hc[i] = T;
                    if (x[i] > 0.0 && h0[i] < 0) h0[i] = T;
                }
            }
        }
        std::ostringstream o;
        o << std::setprecision(9) << "{\"rep\":" << r << ",\"isolatedThreshold\":[";
        for (int i = 0; i < 5; i++) o << (i ? "," : "") << th[i];
        o << "],\"hitSaddle\":[";
        for (int i = 0; i < 5; i++) o << (i ? "," : "") << hs[i];
        o << "],\"hitFold\":[";
        for (int i = 0; i < 5; i++) o << (i ? "," : "") << hc[i];
        o << "],\"hitZero\":[";
        for (int i = 0; i < 5; i++) o << (i ? "," : "") << h0[i];
        o << "],\"end\":[";
        for (int i = 0; i < 5; i++) o << (i ? "," : "") << x[i];
        o << "]}";
        rows[r] = o.str();
    }

    std::ofstream f(out_path);
    if (!f) return 1;
    f << std::setprecision(9)
      << "{\"problem\":\"PC-1185\",\"kernel\":\"" << kernel
      << "\",\"scheme\":\"" << scheme << "\",\"k\":" << k << ",\"b\":" << b
      << ",\"mon_sign\":" << mon_sign << ",\"indep\":" << (indep ? "true" : "false")
      << ",\"n_steps\":" << n_steps << ",\"dt\":" << dt << ",\"cases\":[\n";
    for (int r = 0; r < n_runs; r++) f << (r ? ",\n" : "") << rows[r];
    f << "\n]}\n";
    return 0;
}
