#pragma once

#include "bemt/config.hpp"
#include "bemt/dual.hpp"
#include "bemt/types.hpp"
#include <algorithm>
#include <cmath>

namespace bemt {

template <typename Scalar>
struct ElementKernelOut {
    Scalar residual;
    Scalar a;
    Scalar ap;
    Scalar g_loss;
    Scalar vi_base;
    Scalar vi_local;
    Scalar vt_local;
    Scalar alpha;
    Scalar cl;
    Scalar cd;
    Scalar cn;
    Scalar ct;
    Scalar f_loss;
    Scalar w_sq;
    Scalar re;
    Scalar ma;
    Scalar df_z;
    Scalar df_theta;
    bool   singular_state = false;
};

class BEMTSolver {
public:
    explicit BEMTSolver(RotorGeometry geom, SolverConfig cfg = SolverConfig{});

    BEMTResult solve(const OperatingCondition& cond, bool compute_gradients = false) const;

    std::vector<BEMTResult> solve_batch(const std::vector<OperatingCondition>& conds,
                                        bool compute_gradients = false) const;

    const RotorGeometry& geometry() const { return geom_; }
    const SolverConfig& config() const { return cfg_; }

    // ========================================================================
    // Andrew Ning (2021) / CCBlade.jl Unified 1D Single-Residual BEMT Kernel
    //   Supports:
    //     - Standard inflow (Vx != 0, Vy != 0): Eq. (70) 1D residual R(phi) = 0
    //     - Exact zero-inflow hover (Vx == 0):  Sec. 3.4.1 R(phi) = sign(phi) - kappa - Vx/(Vy*tan(phi))
    //       (bit-identical primal to Ning Eq. 62, plus exact dR/dVx sensitivity at Vx = 0!)
    //     - Exact parked rotor (Vy == 0):       Sec. 3.4.2 R(phi) = sign(Vx) + kappa'
    //     - Lønbæk / Buhl-F=1 continuous turbulent wake (kappa < -2/3) with L'Hôpital limit
    //     - Prandtl Tip+Hub, Prandtl Tip-only, and Johnson/Sissingh hover tip-cutoff
    //     - Du-Selig lift + optional Eggers drag rotational corrections & turbine mode
    //     - Full Dual<N> compatibility for machine-precision 1D Implicit Analytic AD
    // ========================================================================
    template <typename Scalar>
    inline ElementKernelOut<Scalar> eval_element_kernel(
        int i_r,
        const Scalar& phi,
        const Scalar& chord_in,
        const Scalar& theta_local,
        const Scalar& u_p,
        const Scalar& u_t,
        const Scalar& v_inplane_sq,
        const Scalar& omega_in,
        const Scalar& wake_factor,
        const OperatingCondition& cond,
        const Scalar& cl_2d_offset = Scalar(0.0),
        const Scalar& cd_2d_offset = Scalar(0.0)) const {

        using std::acos;
        using std::cos;
        using std::exp;
        using std::pow;
        using std::sin;
        using std::sqrt;

        ElementKernelOut<Scalar> out;

        const Scalar chord = math::smooth_max(chord_in, Scalar(1e-5), 1e-6);
        const double r_val = geom_.r[i_r];
        const double R_tip = geom_.radius;
        const double R_hub = geom_.hub_radius;
        const double B     = static_cast<double>(geom_.num_blades);
        const Scalar sigma = (B * chord) / (kTwoPi * r_val);

        const Scalar sin_phi = sin(phi);
        const Scalar cos_phi = cos(phi);
        const double phi_v   = val_of(phi);
        const double vx_v    = val_of(u_p);
        const double vy_v    = val_of(u_t);

        const bool vx_is_zero = (std::abs(vx_v) <= 1e-6);
        const bool vy_is_zero = (std::abs(vy_v) <= 1e-6);

        // Local Reynolds and Mach numbers (ignoring induction per Ning Sec. 2.3 Eq. 17)
        const Scalar w0 = sqrt(u_p * u_p + u_t * u_t + 1e-12);
        out.re = (cond.rho * w0 * chord) / std::max(cond.mu, 1e-12);
        out.ma = math::smooth_min(w0 / std::max(cond.a_sound, 1.0), Scalar(0.95), 1e-3);

        // Angle of attack: alpha = theta_local - phi (Eq. 16)
        const Scalar alpha_raw = math::wrap_to_pi(theta_local - phi);
        out.alpha = cfg_.turbine_mode ? (-alpha_raw) : alpha_raw;

        // 2D airfoil polar evaluation (with turbine camber flip per Ning Eq. 29)
        Scalar cl_2d_raw, cd_2d_raw;
        if (cfg_.turbine_mode) {
            auto [cl_t, cd_t] = geom_.airfoils[i_r]->eval(-alpha_raw, out.re, out.ma);
            cl_2d_raw = -cl_t;
            cd_2d_raw =  cd_t;
        } else {
            auto [cl_p, cd_p] = geom_.airfoils[i_r]->eval(alpha_raw, out.re, out.ma);
            cl_2d_raw = cl_p;
            cd_2d_raw = cd_p;
        }
        Scalar cl_2d = cl_2d_raw + cl_2d_offset;
        Scalar cd_2d = cd_2d_raw + cd_2d_offset;

        // Optional Prandtl-Glauert Mach correction (disabled by default when Airfoil3D includes Mach)
        if (cfg_.enable_mach_correction) {
            const Scalar beta = sqrt(math::smooth_max(Scalar(1.0) - out.ma * out.ma, Scalar(0.09), 1e-3));
            cl_2d = cl_2d / beta;
        }

        // Optional Du-Selig (1998) lift & Eggers (2003) drag 3D rotational stall-delay corrections
        Scalar cl = cl_2d;
        Scalar cd = cd_2d;
        if (cfg_.enable_stall_delay && !vy_is_zero) {
            const double alpha_0 = geom_.airfoils[i_r]->zero_lift_alpha();
            const double m_slope = geom_.airfoils[i_r]->linear_lift_slope();
            const Scalar alpha_eff = cfg_.turbine_mode ? (-alpha_raw) : alpha_raw;
            const Scalar cl_pot = m_slope * (alpha_eff - alpha_0);

            if (std::abs(val_of(alpha_eff)) < 85.0 * kDeg2Rad) {
                const Scalar omega_safe = math::smooth_max(omega_in, Scalar(1e-2), 1e-3);
                const Scalar c_over_r   = math::smooth_min(chord / r_val, Scalar(0.8), 1e-3);
                const Scalar v_tip      = omega_safe * R_tip;
                const Scalar v_tot      = sqrt(u_p * u_p + v_inplane_sq + v_tip * v_tip + 1e-4);
                const Scalar lambda_du  = v_tip / v_tot;
                const Scalar exp_term   = (R_tip / r_val) / math::smooth_max(lambda_du, Scalar(0.1), 1e-2);
                const Scalar d_factor   = math::smooth_min(exp_term, Scalar(12.0), 1e-1);

                const Scalar pow_cr  = pow(c_over_r, d_factor);
                const Scalar f_l     = (1.0 / kTwoPi) * ((1.6 * c_over_r / 0.1267) *
                                       (1.0 - pow_cr) / (1.0 + pow_cr) - 1.0);
                const Scalar f_l_pos = math::smooth_max(f_l, Scalar(0.0), 1e-3);
                const Scalar w_stall = Scalar(1.0) - math::sigmoid_weight(
                    math::smooth_abs(alpha_eff, 1e-3), 35.0 * kDeg2Rad, 5.0 * kDeg2Rad);

                const Scalar cl_in_sign = cfg_.turbine_mode ? (-cl_2d) : cl_2d;
                const Scalar delta_cl   = math::smooth_max(cl_pot - cl_in_sign, Scalar(0.0), 1e-3);
                const Scalar dcl_rot    = w_stall * f_l_pos * delta_cl;
                cl = cfg_.turbine_mode ? (cl_2d - dcl_rot) : (cl_2d + dcl_rot);

                if (cfg_.enable_eggers_drag) {
                    // Eggers (2003) rotational drag correction: dCd = dCl * (sin(alpha) - 0.12*cos(alpha)) / (cos(alpha) + 0.12*sin(alpha))
                    const Scalar sa = sin(alpha_eff);
                    const Scalar ca = cos(alpha_eff);
                    const Scalar eggers_ratio = (sa - 0.12 * ca) / math::smooth_max(ca + 0.12 * sa, Scalar(0.1), 1e-2);
                    cd = cd_2d + dcl_rot * math::smooth_max(eggers_ratio, Scalar(0.0), 1e-3);
                } else {
                    const Scalar cd_0 = geom_.airfoils[i_r]->eval<Scalar>(Scalar(alpha_0), out.re, out.ma).second;
                    const Scalar delta_cd = math::smooth_max(cd_2d - cd_0, Scalar(0.0), 1e-4);
                    cd = cd_2d - w_stall * 0.3 * f_l_pos * delta_cd;
                }
            }
        }

        // Johnson / Sissingh rotorcraft hover tip-loss cutoff (Ning Sec. 7.1 Eq. 75):
        // Sections with r/R >= 1 - (2/3)*c(0.7R)/R produce zero lift and zero induction.
        const TipLossModel active_tip = cfg_.enable_tip_loss ? cfg_.tip_loss_model : TipLossModel::kNone;
        if (active_tip == TipLossModel::kJohnsonSissingh) {
            const double r_cutoff = 1.0 - (2.0 / 3.0) * (c_70_ / R_tip);
            if ((r_val / R_tip) >= r_cutoff) {
                cl = Scalar(0.0);
                out.cl = Scalar(0.0);
                out.cd = math::smooth_max(cd, Scalar(1e-4), 1e-5);
                out.cn = -out.cd * sin_phi;
                out.ct =  out.cd * cos_phi;
                out.f_loss = Scalar(1.0);
                out.g_loss = Scalar(1.0);
                out.a = Scalar(0.0);
                out.ap = Scalar(0.0);
                out.vi_base = Scalar(0.0);
                out.vi_local = Scalar(0.0);
                out.vt_local = Scalar(0.0);
                out.w_sq = u_p * u_p + u_t * u_t;
                out.residual = phi - Scalar(std::atan2(vx_v, std::max(std::abs(vy_v), 1e-12)));
                const Scalar q_dyn_c = 0.5 * cond.rho * out.w_sq * chord;
                out.df_z     = q_dyn_c * out.cn;
                out.df_theta = q_dyn_c * out.ct;
                return out;
            }
        }

        out.cl = cl;
        out.cd = math::smooth_max(cd, Scalar(1e-4), 1e-5);

        // Resolve into normal (axial) and tangential force coefficients (Eq. 19)
        out.cn = out.cl * cos_phi - out.cd * sin_phi;
        out.ct = out.cl * sin_phi + out.cd * cos_phi;

        // Prandtl Tip / Hub loss factor F (Ning Eq. 3: exact R_hub in f_hub denominator)
        Scalar F = Scalar(1.0);
        if (active_tip == TipLossModel::kPrandtlTipHub || active_tip == TipLossModel::kPrandtlTipOnly) {
            const Scalar abs_sin = (phi_v >= 0.0) ? sin_phi : (-sin_phi);
            const Scalar abs_sin_safe = math::smooth_max(abs_sin, Scalar(1e-7), 1e-8);

            const Scalar f_tip   = (0.5 * B * std::max(R_tip - r_val, 1e-7)) / (r_val * abs_sin_safe);
            const Scalar exp_tip = exp(-math::smooth_min(f_tip, Scalar(40.0), 1e-2));
            const Scalar F_tip   = (2.0 / kPi) * acos(math::smooth_min(exp_tip, Scalar(1.0 - 1e-10), 1e-10));

            if (active_tip == TipLossModel::kPrandtlTipHub && R_hub > 1e-7) {
                const Scalar f_hub   = (0.5 * B * std::max(r_val - R_hub, 1e-7)) / (R_hub * abs_sin_safe);
                const Scalar exp_hub = exp(-math::smooth_min(f_hub, Scalar(40.0), 1e-2));
                const Scalar F_hub   = (2.0 / kPi) * acos(math::smooth_min(exp_hub, Scalar(1.0 - 1e-10), 1e-10));
                F = F_tip * F_hub;
            } else {
                F = F_tip;
            }
            F = math::smooth_max(F, Scalar(1e-4), 1e-5);
        }
        out.f_loss = F;

        // Core CCBlade nondimensional parameters kappa and kappa' (Eqs. 33 & 42)
        const Scalar sphi2 = sin_phi * sin_phi;
        const Scalar scphi = sin_phi * cos_phi;

        if (vx_is_zero && vy_is_zero) {
            out.a = Scalar(0.0);
            out.ap = Scalar(0.0);
            out.g_loss = Scalar(1.0);
            out.vi_base = Scalar(0.0);
            out.vi_local = Scalar(0.0);
            out.vt_local = Scalar(0.0);
            out.w_sq = Scalar(0.0);
            out.residual = Scalar(0.0);
            out.df_z = Scalar(0.0);
            out.df_theta = Scalar(0.0);
            return out;
        }

        if (vx_is_zero) {
            // ----------------------------------------------------------------
            // Case 1: Exact Zero-Inflow Hover (Vx == 0, Ning Sec. 3.4.1)
            //   Primal at Vx=0: R = sign(phi) - kappa = 0  (Eq. 62)
            //   Exact sensitivity unification for Dual dVx != 0:
            //     R = sign(phi) - kappa - (Vx / Vy) * (cos_phi / sin_phi)
            //     u_base = Vy * (sin_phi / cos_phi) - Vx  (exact at root, matches Eq. 60)
            // ----------------------------------------------------------------
            const double sgn_phi = (phi_v >= 0.0) ? 1.0 : -1.0;
            const Scalar k = (out.cn * sigma) / (4.0 * F * sphi2);
            const Scalar tan_phi = sin_phi / cos_phi;

            out.a        = Scalar(0.0);
            out.ap       = Scalar(0.0);
            out.vi_base  = u_t * tan_phi - u_p;
            out.vi_local = out.vi_base * wake_factor;
            out.vt_local = Scalar(0.0);
            out.g_loss   = sqrt(F);
            // Residual is bit-identical to sign(phi) - k when u_p == 0, and carries exact dR/du_p!
            out.residual = Scalar(sgn_phi) - k - (u_p / (u_t * tan_phi));
        } else if (vy_is_zero) {
            // ----------------------------------------------------------------
            // Case 2: Exact Parked Rotor (Vy == 0, Ning Sec. 3.4.2)
            //   R = sign(Vx) + kappa' = 0  (Eq. 66)
            //   v = kappa' * |Vx| / tan(phi) = ct * sigma * |Vx| / (4 * F * sin^2(phi))
            // ----------------------------------------------------------------
            const double sgn_vx = (vx_v >= 0.0) ? 1.0 : -1.0;
            const Scalar abs_vx = (vx_v >= 0.0) ? u_p : (-u_p);
            const Scalar kp     = (out.ct * sigma) / (4.0 * F * scphi);

            out.a        = Scalar(0.0);
            out.ap       = Scalar(0.0);
            out.vi_base  = Scalar(0.0);
            out.vi_local = Scalar(0.0);
            out.vt_local = (out.ct * sigma * abs_vx) / (4.0 * F * sphi2);
            out.g_loss   = F;
            out.residual = Scalar(sgn_vx) + kp;
        } else {
            // ----------------------------------------------------------------
            // Case 3: Standard Inflow (Vx != 0, Vy != 0, Ning Sec. 2.4 & 4)
            // ----------------------------------------------------------------
            Scalar k  = (out.cn * sigma) / (4.0 * F * sphi2);
            Scalar kp = (out.ct * sigma) / (4.0 * F * scphi);

            if (phi_v < 0.0) {
                k = -k;
            }
            if (std::abs(val_of(k) - 1.0) <= 1e-6) {
                out.singular_state = true;
                out.residual = Scalar(1.0);
                return out;
            }

            Scalar a_val;
            if (val_of(k) >= -2.0 / 3.0) {
                // Momentum region (propeller a > 0, turbine -0.4 <= a < 0, brake a <= -1)
                a_val = k / (Scalar(1.0) - k);
            } else {
                // Continuous empirical turbulent-wake region (Lønbæk / Buhl-F=1 * F, CCBlade.jl lines 274-277)
                const Scalar g1 = 2.0 * k + (1.0 / 9.0);
                const Scalar g2 = math::smooth_max(-2.0 * k - (1.0 / 3.0), Scalar(1e-12), 1e-12);
                const Scalar g3 = -2.0 * k - (7.0 / 9.0);
                if (std::abs(val_of(g3)) < 1e-8) {
                    // Exact L'Hôpital limit (Ning Eq. 40)
                    a_val = Scalar(0.5) / sqrt(g2) - Scalar(1.0);
                } else {
                    a_val = (g1 + sqrt(g2)) / g3;
                }
            }

            Scalar ap_val = Scalar(0.0);
            if (cfg_.enable_tangential_induction) {
                if (vx_v < 0.0) {
                    kp = -kp;
                }
                if (std::abs(val_of(kp) + 1.0) <= 1e-6) {
                    out.singular_state = true;
                    out.residual = Scalar(1.0);
                    return out;
                }
                ap_val = kp / (Scalar(1.0) + kp);
            }

            const Scalar a_eff = a_val * wake_factor;
            out.a        = a_val;
            out.ap       = ap_val;
            out.vi_base  = a_val * u_p;
            out.vi_local = a_eff * u_p;
            out.vt_local = ap_val * u_t;

            // Effective wake-velocity hub/tip loss factor G (CCBlade.jl lines 317)
            if (std::abs(val_of(a_val)) > 1e-6) {
                const Scalar disc = math::smooth_max(
                    Scalar(1.0) + 4.0 * a_val * (Scalar(1.0) + a_val) * F, Scalar(1e-12), 1e-12);
                out.g_loss = (Scalar(-1.0) + sqrt(disc)) / (2.0 * a_val);
            } else {
                out.g_loss = F;
            }

            // Ning (2021) Eq. (70) 1D single residual
            out.residual = sin_phi / (Scalar(1.0) + a_eff) - (u_p / u_t) * cos_phi / (Scalar(1.0) - ap_val);
        }

        // Sectional aerodynamic loads (Ning Eq. 44)
        const Scalar vx_tot = u_p + out.vi_local;
        const Scalar vy_tot = u_t - out.vt_local;
        out.w_sq     = vx_tot * vx_tot + vy_tot * vy_tot;
        const Scalar q_dyn_c = 0.5 * cond.rho * out.w_sq * chord;
        out.df_z     = q_dyn_c * out.cn;
        out.df_theta = q_dyn_c * out.ct;

        // Flip output signs if wind-turbine convention requested (Ning Eq. 30)
        if (cfg_.turbine_mode) {
            out.df_z     = -out.df_z;
            out.df_theta = -out.df_theta;
            out.a        = -out.a;
            out.ap       = -out.ap;
            out.vi_base  = -out.vi_base;
            out.vi_local = -out.vi_local;
            out.vt_local = -out.vt_local;
            out.cl       = -out.cl;
            out.cn       = -out.cn;
            out.ct       = -out.ct;
        }

        return out;
    }

private:
    RotorGeometry geom_;
    SolverConfig cfg_;
    double c_70_ = 0.0; // Chord at r/R = 0.70 (used by Johnson/Sissingh hover tip-cutoff)

    double solve_cell_brent(int i_r,
                            double chord,
                            double theta_local,
                            double u_p,
                            double u_t,
                            double v_inplane_sq,
                            double omega,
                            double wake_factor,
                            const OperatingCondition& cond,
                            double phi_init,
                            bool& brent_ok) const;
};

} // namespace bemt