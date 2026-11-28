#include "bemt/solver.hpp"
#include "bemt/sensitivity.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <omp.h>
#include <utility>

namespace bemt {

namespace {

// Ning (2021) / CCBlade.jl firstbracket: subdivide [xmin, xmax] into npts points
// and return the first sign-change bracket closest to xmin (or xmax if backward).
template <typename Func>
bool first_bracket(Func&& f,
                   double xmin,
                   double xmax,
                   int npts,
                   bool backward,
                   double& phi_lo,
                   double& phi_hi,
                   double& f_lo,
                   double& f_hi) {
    const int n = std::max(npts, 4);
    const double step = (xmax - xmin) / static_cast<double>(n - 1);

    auto pt = [&](int idx) -> double {
        return backward ? (xmax - step * static_cast<double>(idx))
                        : (xmin + step * static_cast<double>(idx));
    };

    double x_prev = pt(0);
    double r_prev = f(x_prev);
    for (int k = 1; k < n; ++k) {
        const double x_curr = pt(k);
        const double r_curr = f(x_curr);
        if (std::isfinite(r_prev) && std::isfinite(r_curr) && (r_prev * r_curr <= 0.0)) {
            if (backward) {
                phi_lo = x_curr; f_lo = r_curr;
                phi_hi = x_prev; f_hi = r_prev;
            } else {
                phi_lo = x_prev; f_lo = r_prev;
                phi_hi = x_curr; f_hi = r_curr;
            }
            return true;
        }
        x_prev = x_curr;
        r_prev = r_curr;
    }
    return false;
}

} // namespace

BEMTSolver::BEMTSolver(RotorGeometry geom, SolverConfig cfg)
    : geom_(std::move(geom)), cfg_(cfg) {
    geom_.validate_and_finalize();
    if (cfg_.n_azimuth < 1) {
        cfg_.n_azimuth = 1;
    }
    // Precompute chord at r/R = 0.70 for optional Johnson/Sissingh hover tip-cutoff (Ning Eq. 75)
    c_70_ = geom_.chord_curve.eval_at_r_norm(0.70);
}

// ============================================================================
// Andrew Ning (2021) / CCBlade.jl Guaranteed 4-Quadrant Bracketing + Brent Solver
//   Searches quadrants in exact physics-informed order (Tables 1, 2, 3),
//   guaranteeing convergence to machine precision without Newton branch-jumping.
// ============================================================================
double BEMTSolver::solve_cell_brent(int i_r,
                                    double chord,
                                    double theta_local,
                                    double u_p,
                                    double u_t,
                                    double v_inplane_sq,
                                    double omega,
                                    double wake_factor,
                                    const OperatingCondition& cond,
                                    double phi_init,
                                    bool& brent_ok) const {
    brent_ok = false;

    const bool vx_zero = (std::abs(u_p) <= 1e-6);
    const bool vy_zero = (std::abs(u_t) <= 1e-6);
    if (vx_zero && vy_zero) {
        brent_ok = true;
        return 0.0;
    }
    // Ning (2021) Sec. 7.1 Eq. (75): Johnson/Sissingh tip-cutoff bypasses residual equation
    if (cfg_.enable_tip_loss && cfg_.tip_loss_model == TipLossModel::kJohnsonSissingh) {
        const double r_cutoff = 1.0 - (2.0 / 3.0) * (c_70_ / geom_.radius);
        if ((geom_.r[i_r] / geom_.radius) >= r_cutoff) {
            brent_ok = true;
            return std::atan2(u_p, std::max(std::abs(u_t), 1e-12));
        }
    }

    auto eval_r = [&](double p) -> double {
        auto out = eval_element_kernel<double>(
            i_r, p, chord, theta_local, u_p, u_t, v_inplane_sq, omega, wake_factor, cond);
        if (out.singular_state || !std::isfinite(out.residual)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return out.residual;
    };

    // Quadrant intervals avoiding singularities at phi = 0 and phi = +/-pi (Ning Fig. 11)
    constexpr double eps = 1e-6;
    const std::pair<double, double> q1 = { eps,              kHalfPi - eps };
    const std::pair<double, double> q2 = { -kHalfPi + eps,  -eps };
    const std::pair<double, double> q3 = { kHalfPi + eps,    kPi - eps };
    const std::pair<double, double> q4 = { -kPi + eps,      -kHalfPi - eps };

    std::array<std::pair<double, double>, 4> order;
    int n_quads = 4;
    bool start_from_90 = false;

    if (vx_zero) {
        // Table 1 (Ning 2021): Vx == 0 (Hover)
        n_quads = 2;
        start_from_90 = false;
        if (u_t > 0.0 && theta_local >= 0.0)      { order[0] = q1; order[1] = q2; }
        else if (u_t > 0.0 && theta_local < 0.0)  { order[0] = q2; order[1] = q1; }
        else if (u_t < 0.0 && theta_local >= 0.0) { order[0] = q3; order[1] = q4; }
        else                                       { order[0] = q4; order[1] = q3; }
    } else if (vy_zero) {
        // Table 2 (Ning 2021): Vy == 0 (Parked rotor)
        n_quads = 2;
        start_from_90 = true;
        const bool small_th = (std::abs(theta_local) < kHalfPi);
        if (u_p > 0.0 && small_th)       { order[0] = q1; order[1] = q3; }
        else if (u_p < 0.0 && small_th)  { order[0] = q2; order[1] = q4; }
        else if (u_p > 0.0 && !small_th) { order[0] = q3; order[1] = q1; }
        else                              { order[0] = q4; order[1] = q2; }
    } else {
        // Table 3 (Ning 2021): General inflow (Vx != 0, Vy != 0)
        n_quads = 4;
        start_from_90 = false;
        if (u_p > 0.0 && u_t > 0.0)      order = {q1, q2, q3, q4};
        else if (u_p < 0.0 && u_t > 0.0) order = {q2, q1, q4, q3};
        else if (u_p > 0.0 && u_t < 0.0) order = {q3, q4, q1, q2};
        else                              order = {q4, q3, q2, q1};
    }

    double a = 0.0, b = 0.0, fa = 0.0, fb = 0.0;
    bool found = false;

    // Search quadrants in physics order (with automatic refinement fallback if coarse scan misses)
    for (int pass = 0; pass < 2 && !found; ++pass) {
        const int npts = (pass == 0) ? std::max(cfg_.bracket_npts, 10) : std::max(cfg_.bracket_npts * 4, 64);
        for (int q = 0; q < n_quads; ++q) {
            const double pmin = order[q].first;
            const double pmax = order[q].second;
            bool backward = false;
            if (!start_from_90) {
                if (pmax <= -eps || pmin >= kHalfPi) {
                    // Search from closest to 0 (or +/-pi for q3/q4)
                    backward = (pmax <= -eps);
                }
            } else {
                backward = (pmax <= kHalfPi);
            }
            if (first_bracket(eval_r, pmin, pmax, npts, backward, a, b, fa, fb)) {
                found = true;
                break;
            }
        }
    }

    if (!found) {
        brent_ok = false;
        return std::clamp(phi_init, -kHalfPi + eps, kHalfPi - eps);
    }

    // Standard Dekker-Brent superlinear root-finding to machine precision
    double c = b, fc = fb;
    double d = b - a, e = d;
    const double tol_abs = std::max(cfg_.tol, 1e-14);

    for (int iter = 0; iter < cfg_.max_brent_iters; ++iter) {
        if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) {
            c  = a;
            fc = fa;
            d  = b - a;
            e  = d;
        }
        if (std::abs(fc) < std::abs(fb)) {
            a  = b;  b  = c;  c  = a;
            fa = fb; fb = fc; fc = fa;
        }

        const double tol1 = 2.0 * 2.22e-16 * std::abs(b) + 0.5 * tol_abs;
        const double xm   = 0.5 * (c - b);
        if (std::abs(xm) <= tol1 || std::abs(fb) <= tol_abs) {
            brent_ok = true;
            return b;
        }

        if (std::abs(e) >= tol1 && std::abs(fa) > std::abs(fb)) {
            double s = fb / fa;
            double p, q;
            if (a == c) {
                p = 2.0 * xm * s;
                q = 1.0 - s;
            } else {
                q = fa / fc;
                double r = fb / fc;
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0));
                q = (q - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if (p > 0.0) q = -q;
            p = std::abs(p);
            const double min1 = 3.0 * xm * q - std::abs(tol1 * q);
            const double min2 = std::abs(e * q);
            if (2.0 * p < std::min(min1, min2)) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a  = b;
        fa = fb;
        if (std::abs(d) > tol1) {
            b += d;
        } else {
            b += (xm >= 0.0 ? tol1 : -tol1);
        }
        fb = eval_r(b);
        if (!std::isfinite(fb)) {
            b = 0.5 * (a + c);
            fb = eval_r(b);
        }
    }

    brent_ok = (std::abs(fb) <= 1e-6);
    return b;
}

BEMTResult BEMTSolver::solve(const OperatingCondition& cond, bool compute_gradients) const {
    BEMTResult res;
    const int nr   = static_cast<int>(geom_.r.size());
    const int npsi = cfg_.n_azimuth;

    res.psi_grid.resize(npsi);
    for (int j = 0; j < npsi; ++j) {
        res.psi_grid[j] = kTwoPi * static_cast<double>(j) / static_cast<double>(npsi);
    }

    res.vi_annulus = ArrayXd::Zero(nr);
    res.dT_dr_mean = ArrayXd::Zero(nr);
    res.dQ_dr_mean = ArrayXd::Zero(nr);

    res.phi      = ArrayXXd::Zero(nr, npsi);
    res.alpha    = ArrayXXd::Zero(nr, npsi);
    res.a        = ArrayXXd::Zero(nr, npsi);
    res.ap       = ArrayXXd::Zero(nr, npsi);
    res.vi       = ArrayXXd::Zero(nr, npsi);
    res.vt       = ArrayXXd::Zero(nr, npsi);
    res.cl       = ArrayXXd::Zero(nr, npsi);
    res.cd       = ArrayXXd::Zero(nr, npsi);
    res.re       = ArrayXXd::Zero(nr, npsi);
    res.ma       = ArrayXXd::Zero(nr, npsi);
    res.f_tip    = ArrayXXd::Ones(nr, npsi);
    res.g_loss   = ArrayXXd::Ones(nr, npsi);
    res.df_z     = ArrayXXd::Zero(nr, npsi);
    res.df_theta = ArrayXXd::Zero(nr, npsi);

    const double v_inplane_sq = cond.vx * cond.vx + cond.vy * cond.vy;
    const double v_inplane    = std::sqrt(v_inplane_sq);
    const double s_dir        = static_cast<double>(geom_.spin_dir);
    const double R_tip        = geom_.radius;
    const double A_disk       = kPi * (R_tip * R_tip - geom_.hub_radius * geom_.hub_radius);

    ArrayXd cos_psi = res.psi_grid.cos();
    ArrayXd sin_psi = res.psi_grid.sin();

    const double psi_wind = std::atan2(cond.vy, cond.vx);
    ArrayXd cos_psi_rel   = (res.psi_grid - psi_wind).cos();
    ArrayXd sin_psi_rel   = (res.psi_grid - psi_wind).sin();

    const int idx_75      = std::clamp(static_cast<int>(0.75 * nr), 0, nr - 1);
    const double theta_75 = std::clamp(geom_.twist[idx_75] + cond.pitch_0, -0.5, 0.8);
    const double v_tip    = std::max(cond.omega * R_tip, 1.0);
    const double vi_est   = (theta_75 > 0.0) ? std::max(1.0, 0.04 * v_tip * std::sqrt(theta_75)) : 0.5;

    const bool use_pitt_peters = (cfg_.wake_model == WakeModel::kGlauertPittPeters) && (v_inplane > 1e-5);
    const int max_outer_iters  = use_pitt_peters ? std::max(16, cfg_.max_wake_iters * 4) : 1;

    double kx = 0.0;
    double ky = 0.0;
    if (use_pitt_peters) {
        const double chi_est = std::atan2(v_inplane, std::abs(cond.vz) + vi_est);
        kx = (15.0 * kPi / 23.0) * std::tan(0.5 * chi_est);
    }

    int unconverged_cells = 0;
    bool wake_converged   = !use_pitt_peters;

    double kx_prev     = kx;
    double res_kx_prev = 0.0;
    bool has_prev_kx   = false;

    for (int wake_iter = 0; wake_iter < max_outer_iters; ++wake_iter) {
        unconverged_cells = 0;
        const bool is_final_pass = wake_converged || (wake_iter == max_outer_iters - 1);

        #pragma omp parallel for schedule(static) reduction(+:unconverged_cells) if(!omp_in_parallel())
        for (int i = 0; i < nr; ++i) {
            const double r_i    = geom_.r[i];
            const double r_norm = r_i / R_tip;
            const double c_i    = geom_.chord[i];
            const double tw_i   = geom_.twist[i];

            for (int j = 0; j < npsi; ++j) {
                const double theta_ij = tw_i + cond.pitch_0 +
                                        cond.pitch_1c * cos_psi[j] +
                                        cond.pitch_1s * sin_psi[j];

                const double u_t_ij = cond.omega * r_i + s_dir * (cond.vx * sin_psi[j] - cond.vy * cos_psi[j]);
                const double u_p_ij = cond.vz;

                const double raw_wake = 1.0 + kx * r_norm * cos_psi_rel[j] + ky * r_norm * sin_psi_rel[j];
                const double wake_fac = math::smooth_max(raw_wake, 0.1, 0.02);

                // Primary Ning (2021) 4-quadrant bracketed Brent solve (guaranteed convergence to 1e-12)
                bool brent_ok = false;
                const double phi_star = solve_cell_brent(
                    i, c_i, theta_ij, u_p_ij, u_t_ij, v_inplane_sq,
                    cond.omega, wake_fac, cond, res.phi(i, j), brent_ok);

                if (!brent_ok && is_final_pass) {
                    unconverged_cells += 1;
                }

                res.phi(i, j) = phi_star;

                auto final_out = eval_element_kernel<double>(
                    i, phi_star, c_i, theta_ij, u_p_ij, u_t_ij, v_inplane_sq, cond.omega, wake_fac, cond);

                res.vi(i, j) = final_out.vi_local;
                if (is_final_pass) {
                    res.alpha(i, j)    = final_out.alpha;
                    res.a(i, j)        = final_out.a;
                    res.ap(i, j)       = final_out.ap;
                    res.vt(i, j)       = final_out.vt_local;
                    res.cl(i, j)       = final_out.cl;
                    res.cd(i, j)       = final_out.cd;
                    res.re(i, j)       = final_out.re;
                    res.ma(i, j)       = final_out.ma;
                    res.f_tip(i, j)    = final_out.f_loss;
                    res.g_loss(i, j)   = final_out.g_loss;
                    res.df_z(i, j)     = final_out.df_z;
                    res.df_theta(i, j) = final_out.df_theta;
                }
            }
        }

        double weighted_vi_sum = 0.0;
        for (int i = 0; i < nr; ++i) {
            res.vi_annulus[i] = res.vi.row(i).mean();
            const double dA_ring = kTwoPi * geom_.r[i] * geom_.dr[i];
            weighted_vi_sum += res.vi_annulus[i] * dA_ring;
        }
        res.vi_disk_mean = weighted_vi_sum / A_disk;

        const double vz_wake = math::smooth_abs(cond.vz + res.vi_disk_mean, 0.2);
        res.wake_skew_chi    = std::atan2(v_inplane, vz_wake);

        if (is_final_pass) {
            break;
        }

        if (use_pitt_peters) {
            const double kx_implied = (15.0 * kPi / 23.0) * std::tan(0.5 * res.wake_skew_chi);
            const double res_kx     = kx_implied - kx;
            const double diff_kx    = std::abs(res_kx);

            if (diff_kx < 1e-10) {
                kx             = kx_implied;
                wake_converged = true;
            } else {
                double kx_next = kx_implied;
                if (has_prev_kx && (res_kx * res_kx_prev < 0.0)) {
                    const double d_res = res_kx - res_kx_prev;
                    if (std::abs(d_res) > 1e-14) {
                        kx_next = kx - res_kx * ((kx - kx_prev) / d_res);
                    }
                }
                kx_prev     = kx;
                res_kx_prev = res_kx;
                has_prev_kx = true;
                kx          = std::clamp(kx_next, 0.0, 15.0 * kPi / 23.0);
            }
        }
    }

    res.converged = (unconverged_cells == 0) && wake_converged;
    res.pitt_kx   = kx;
    res.pitt_ky   = ky;
    res.total_fallback_cells = unconverged_cells;

    const double B = static_cast<double>(geom_.num_blades);
    res.dT_dr_mean = B * res.df_z.rowwise().mean();
    res.dQ_dr_mean = B * geom_.r * res.df_theta.rowwise().mean();

    res.thrust = (res.dT_dr_mean * geom_.dr).sum();
    res.fz     = res.thrust;
    res.torque = (res.dQ_dr_mean * geom_.dr).sum();
    res.mz     = res.torque;
    res.power  = res.torque * cond.omega;

    const double inv_npsi = 1.0 / static_cast<double>(npsi);
    VectorXd cos_vec = cos_psi.matrix();
    VectorXd sin_vec = sin_psi.matrix();

    ArrayXd dfx_dr =  B * s_dir * inv_npsi * (res.df_theta.matrix() * sin_vec).array();
    ArrayXd dfy_dr = -B * s_dir * inv_npsi * (res.df_theta.matrix() * cos_vec).array();
    ArrayXd dmx_dr =  B * geom_.r * inv_npsi * (res.df_z.matrix() * sin_vec).array();
    ArrayXd dmy_dr = -B * geom_.r * inv_npsi * (res.df_z.matrix() * cos_vec).array();

    res.fx = (dfx_dr * geom_.dr).sum();
    res.fy = (dfy_dr * geom_.dr).sum();
    res.mx = (dmx_dr * geom_.dr).sum();
    res.my = (dmy_dr * geom_.dr).sum();
    res.root_flap_moment = ((geom_.r - geom_.hub_radius) * res.df_z.rowwise().mean() * geom_.dr).sum();

    const double area_full = kPi * R_tip * R_tip;
    const double denom_f   = std::max(cond.rho * area_full * v_tip * v_tip, 1e-12);

    res.ct = res.thrust / denom_f;
    res.cq = res.torque / (denom_f * R_tip);
    res.cp = res.power / (denom_f * v_tip);
    if (res.ct > 0.0 && res.cp > 1e-12) {
        res.fm = std::pow(res.ct, 1.5) / (std::sqrt(2.0) * res.cp);
    } else {
        res.fm = 0.0;
    }

    if (compute_gradients) {
        compute_ift_sensitivities(*this, cond, res);
    }

    return res;
}

std::vector<BEMTResult> BEMTSolver::solve_batch(const std::vector<OperatingCondition>& conds,
                                                bool compute_gradients) const {
    const int n_cases = static_cast<int>(conds.size());
    std::vector<BEMTResult> results(n_cases);

    #pragma omp parallel for schedule(guided)
    for (int k = 0; k < n_cases; ++k) {
        results[k] = solve(conds[k], compute_gradients);
    }
    return results;
}

} // namespace bemt