#pragma once

#include "bemt/dual.hpp"
#include "bemt/types.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <omp.h>
#include <stdexcept>
#include <vector>

namespace bemt {

// ============================================================================
// Native C++17 NeuralFoil Airfoil Aerodynamics Engine (Header-Only)
//
// Exact mathematical parity with `peterdsharpe/NeuralFoil` (`neuralfoil/main.py`)
// AND `peterdsharpe/AeroSandbox` (`KulfanAirfoil.get_aero_from_neuralfoil()`):
//   - 25-D input vector (18 CST + sin(2a), cos(a), 1-cos^2(a), ln(Re), n_crit, xtr_u, xtr_l)
//   - Hidden layers: SiLU (Swish) activation; output layer: Identity
//   - Output layer preserves [conf, CL, CD, CM] plus all 2*N boundary-layer
//     edge velocities (upper_bl_ue/vinf, lower_bl_ue/vinf) so Cpmin_0 is
//     computed identically to AeroSandbox via softmin(1 - ue^2, softness=0.01)
//   - Exact AeroSandbox 360-deg post-stall Truong (2020) blending
//   - Exact AeroSandbox Laitone/PySR mach_crit, mach_dd, regularized beta,
//     transonic buffet knockdown, and 4-region Mason/Lock wave drag
//   - Exact analytical reverse-mode gradients w.r.t. (alpha, Re, CST_18) +
//     Dual<N> forward AD through the entire post-processing chain
// ============================================================================
class NeuralFoilModel {
public:
    bool use_float32 = false;
    int num_layers = 0;

    // Boundary-layer edge velocity slice layout for exact Cpmin_0
    bool has_ue_outputs = false;
    int n_bl_ue = 0;
    int ue_offset_upper = 0;
    int ue_offset_lower = 0;

    std::vector<Eigen::MatrixXd> W_d;
    std::vector<Eigen::VectorXd> b_d;
    std::vector<Eigen::MatrixXf> W_f;
    std::vector<Eigen::VectorXf> b_f;

    // Optional Mahalanobis input distribution for analysis_confidence
    bool has_mahalanobis = false;
    Eigen::VectorXd mah_mean;
    Eigen::MatrixXd mah_inv_cov;

    NeuralFoilModel(const std::vector<Eigen::MatrixXd>& weights,
                    const std::vector<Eigen::VectorXd>& biases,
                    bool use_fp32 = false,
                    bool slice_aero_outputs = true,
                    const Eigen::VectorXd& mean_inputs_scaled = Eigen::VectorXd(),
                    const Eigen::MatrixXd& inv_cov_inputs_scaled = Eigen::MatrixXd())
        : use_float32(use_fp32), num_layers(static_cast<int>(weights.size())) {
        if (weights.empty() || weights.size() != biases.size()) {
            throw std::invalid_argument("NeuralFoilModel: weights and biases must be non-empty and match in count.");
        }
        if (weights.front().cols() != 25) {
            throw std::invalid_argument(
                "NeuralFoilModel: first layer W.cols() must be 25 (standard NeuralFoil Kulfan input dim).");
        }
        const int L = num_layers;
        for (int l = 0; l < L; ++l) {
            if (weights[l].rows() != biases[l].size()) {
                throw std::invalid_argument("NeuralFoilModel: layer weight rows must match bias size.");
            }
            if (l > 0 && weights[l].cols() != weights[l - 1].rows()) {
                throw std::invalid_argument("NeuralFoilModel: layer dimension mismatch.");
            }
        }
        const Eigen::Index n_out_orig = weights.back().rows();
        if (n_out_orig < 4) {
            throw std::invalid_argument("NeuralFoilModel: output layer must have at least 4 outputs [conf, CL, CD, CM].");
        }

        // Standard NeuralFoil has 6 + 6*N outputs:
        // [0..5] = conf, CL, CD, CM, Top_Xtr, Bot_Xtr
        // [6 .. 6+6N-1] = upper_theta(N), upper_H(N), upper_ue(N), lower_theta(N), lower_H(N), lower_ue(N)
        if (n_out_orig >= 12 && ((n_out_orig - 6) % 6 == 0)) {
            has_ue_outputs = true;
            n_bl_ue = static_cast<int>((n_out_orig - 6) / 6);
        }

        if (mean_inputs_scaled.size() == 25 && inv_cov_inputs_scaled.rows() == 25 &&
            inv_cov_inputs_scaled.cols() == 25) {
            has_mahalanobis = true;
            mah_mean = mean_inputs_scaled;
            mah_inv_cov = inv_cov_inputs_scaled;
        }

        // Build compact final layer keeping [conf, CL, CD, CM] + upper_ue(N) + lower_ue(N)
        auto build_last_layer = [&](Eigen::MatrixXd& W_last, Eigen::VectorXd& b_last) {
            if (slice_aero_outputs && has_ue_outputs) {
                const int d_compact = 4 + 2 * n_bl_ue;
                W_last.resize(d_compact, weights.back().cols());
                b_last.resize(d_compact);
                W_last.topRows(4) = weights.back().topRows(4);
                b_last.head(4) = biases.back().head(4);
                const int orig_u = 6 + 2 * n_bl_ue;
                const int orig_l = 6 + 5 * n_bl_ue;
                W_last.middleRows(4, n_bl_ue) = weights.back().middleRows(orig_u, n_bl_ue);
                b_last.segment(4, n_bl_ue) = biases.back().segment(orig_u, n_bl_ue);
                W_last.middleRows(4 + n_bl_ue, n_bl_ue) = weights.back().middleRows(orig_l, n_bl_ue);
                b_last.segment(4 + n_bl_ue, n_bl_ue) = biases.back().segment(orig_l, n_bl_ue);
                ue_offset_upper = 4;
                ue_offset_lower = 4 + n_bl_ue;
            } else if (slice_aero_outputs && n_out_orig > 4) {
                W_last = weights.back().topRows(4);
                b_last = biases.back().head(4);
            } else {
                W_last = weights.back();
                b_last = biases.back();
                if (has_ue_outputs) {
                    ue_offset_upper = 6 + 2 * n_bl_ue;
                    ue_offset_lower = 6 + 5 * n_bl_ue;
                }
            }
        };

        Eigen::MatrixXd W_last_d;
        Eigen::VectorXd b_last_d;
        build_last_layer(W_last_d, b_last_d);

        if (use_float32) {
            W_f.resize(L);
            b_f.resize(L);
            for (int l = 0; l < L - 1; ++l) {
                W_f[l] = weights[l].cast<float>();
                b_f[l] = biases[l].cast<float>();
            }
            W_f[L - 1] = W_last_d.cast<float>();
            b_f[L - 1] = b_last_d.cast<float>();
        } else {
            W_d.resize(L);
            b_d.resize(L);
            for (int l = 0; l < L - 1; ++l) {
                W_d[l] = weights[l];
                b_d[l] = biases[l];
            }
            W_d[L - 1] = std::move(W_last_d);
            b_d[L - 1] = std::move(b_last_d);
        }
    }

    // ========================================================================
    // AeroSandbox smooth primitives (exact parity with aerosandbox.numpy)
    // ========================================================================
    template <typename Scalar>
    static inline Scalar asb_blend(const Scalar& sw, const Scalar& hi, const Scalar& lo) {
        using std::exp;
        const double sv = val_of(sw);
        if (sv > 20.0) return hi;
        if (sv < -20.0) return lo;
        // 0.5 * (1 + tanh(sw)) == 1 / (1 + exp(-2 * sw))
        const Scalar w = Scalar(1.0) / (Scalar(1.0) + exp(Scalar(-2.0) * sw));
        return w * hi + (Scalar(1.0) - w) * lo;
    }

    template <typename Scalar>
    static inline Scalar asb_softmax2(const Scalar& a, const Scalar& b, double softness = 1.0) {
        using std::exp;
        using std::log;
        const double av = val_of(a);
        const double bv = val_of(b);
        const double m = (av >= bv) ? av : bv;
        const Scalar ea = exp((a - Scalar(m)) / softness);
        const Scalar eb = exp((b - Scalar(m)) / softness);
        return Scalar(m) + Scalar(softness) * log(ea + eb);
    }

    template <typename Scalar>
    static inline Scalar asb_softmin2(const Scalar& a, const Scalar& b, double softness = 1.0) {
        return -asb_softmax2(-a, -b, softness);
    }

    // Exact AeroSandbox cosine_hermite_patch (aerosandbox/modeling/splines/hermite.py)
    template <typename Scalar>
    static inline Scalar cosine_hermite_patch(const Scalar& x,
                                              const Scalar& x_a,
                                              const Scalar& x_b,
                                              const Scalar& f_a,
                                              const Scalar& f_b,
                                              const Scalar& dfdx_a,
                                              const Scalar& dfdx_b) {
        using std::cos;
        const Scalar t = (x - x_a) / (x_b - x_a);
        const Scalar l1 = (x - x_a) * dfdx_a + f_a;
        const Scalar l2 = (x - x_b) * dfdx_b + f_b;
        const Scalar b = Scalar(0.5) + Scalar(0.5) * cos(Scalar(kPi) * t);
        return b * l1 + (Scalar(1.0) - b) * l2;
    }

    // Exact AeroSandbox KulfanAirfoil.get_aero_from_neuralfoil() post-processing:
    //   1. Truong (2020) 360-deg post-stall blending (when include_360_deg == true)
    //   2. Compressibility via Cpmin_0 -> PySR mach_crit -> mach_dd, regularized beta,
    //      transonic buffet lift knockdown, supersonic CL_alpha ratio, and 4-piece CD_wave
    template <typename Scalar>
    static inline std::pair<Scalar, Scalar> apply_aerosandbox_postprocessing(
        const Scalar& cl_nf,
        const Scalar& cd_nf,
        const Scalar& cpmin0_nf,
        const Scalar& alpha_rad,
        const Scalar& safe_re,
        const Scalar& ma,
        const Scalar& t_over_c,
        bool include_360_deg,
        bool enable_compressibility) {
        using std::cos;
        using std::exp;
        using std::log;
        using std::pow;
        using std::sin;
        using std::sqrt;

        Scalar CL = cl_nf;
        Scalar CD = cd_nf;
        Scalar Cpmin_0 = cpmin0_nf;

        // 1. 360-deg post-stall Truong (2020) blending (exact kulfan_airfoil.py lines 367-409)
        if (include_360_deg) {
            const Scalar alpha_wrapped = math::wrap_to_pi(alpha_rad);
            const Scalar alpha_deg = alpha_wrapped * Scalar(kRad2Deg);
            const Scalar sina = sin(alpha_wrapped);
            const Scalar cosa = cos(alpha_wrapped);
            const Scalar sina2 = sina * sina;
            const Scalar cosa2 = cosa * cosa;

            // Truong (2020) NACA 0012 post-stall constants (airfoil_polar_functions.py)
            const Scalar Cd90 = Scalar(2.08) + Scalar(8.36e-2) * cosa + Scalar(4.06e-1) * cosa2;
            const Scalar CN = Cd90 * sina;
            const Scalar CT = (Scalar(9.00e-2) - Scalar(1.78e-1) * cosa - Scalar(2.98e-1) * cosa2 * cosa) * sina2;
            const Scalar CL_sep = CN * cosa + CT * sina;
            const Scalar CD_sep = CN * sina - CT * cosa;

            // Turbulent flat-plate skin friction Cf_flat_plate(Re, method="turbulent")
            const Scalar Cf_turb = Scalar(0.074) * pow(safe_re, -0.2);

            const Scalar is_separated = asb_softmax2(
                alpha_deg - Scalar(20.0), Scalar(-20.0) - alpha_deg, 1.0) / Scalar(3.0);

            CL = asb_blend(is_separated, CL_sep, CL);
            const Scalar cd_sep_safe = math::smooth_max(CD_sep + Cf_turb, Scalar(1e-6), 1e-7);
            const Scalar cd_nf_safe = math::smooth_max(CD, Scalar(1e-6), 1e-7);
            CD = exp(asb_blend(is_separated, log(cd_sep_safe), log(cd_nf_safe)));
            Cpmin_0 = asb_blend(is_separated, Scalar(-1.0) - Scalar(0.5) * sina2, Cpmin_0);
        }

        // 2. Compressibility, buffet, and wave drag (exact kulfan_airfoil.py lines 411-492)
        if (enable_compressibility) {
            // Step 1: Critical Mach number from incompressible Cpmin_0 (PySR fit)
            Cpmin_0 = asb_softmin2(Cpmin_0, Scalar(0.0), 0.001);
            const Scalar neg_cp = -Cpmin_0;
            const Scalar mach_crit = pow(
                Scalar(1.011571026701678) + neg_cp +
                    Scalar(0.6582431351007195) * pow(neg_cp, 0.6724789439840343),
                -0.5504677038358711);
            constexpr double kDdOffset = 0.0678604404148723; // (0.1 / 320.0)^(1/3)
            const Scalar mach_dd = mach_crit + Scalar(kDdOffset);

            // Step 2: Regularized Prandtl-Glauert beta
            const Scalar beta_sq_ideal = Scalar(1.0) - ma * ma;
            const Scalar beta = sqrt(asb_softmax2(beta_sq_ideal, -beta_sq_ideal, 0.5));
            CL = CL / beta;

            // Step 3: Transonic buffet lift knockdown & supersonic CL_alpha factor
            const Scalar buffet_high = asb_blend((ma - Scalar(1.0)) / Scalar(0.1), Scalar(1.0), Scalar(0.5));
            const Scalar buffet_factor = asb_blend(
                Scalar(50.0) * (ma - (mach_dd + Scalar(0.04))), buffet_high, Scalar(1.0));
            const Scalar cla_supersonic_ratio = asb_blend(
                (ma - Scalar(1.0)) / Scalar(0.1), Scalar(4.0 / kTwoPi), Scalar(1.0));
            CL = CL * buffet_factor * cla_supersonic_ratio;

            // Step 4: 4-region Mason/Lock wave drag
            const double mv = val_of(ma);
            const double mcrit_v = val_of(mach_crit);
            const double mdd_v = val_of(mach_dd);
            Scalar CD_wave = Scalar(0.0);
            if (mv < mcrit_v) {
                CD_wave = Scalar(0.0);
            } else if (mv < mdd_v) {
                const Scalar dm = ma - mach_crit;
                const Scalar dm2 = dm * dm;
                CD_wave = Scalar(80.0) * dm2 * dm2;
            } else if (mv < 1.1) {
                constexpr double kFa = 0.0016965110103718075; // 80 * (0.1 / 320)^(4/3)
                const Scalar f_b = Scalar(0.8) * t_over_c;
                const Scalar dfdx_b = Scalar(-6.4) * t_over_c;
                CD_wave = cosine_hermite_patch(ma, mach_dd, Scalar(1.1), Scalar(kFa), f_b, Scalar(0.1), dfdx_b);
            } else {
                CD_wave = asb_blend(
                    Scalar(40.0) * (ma - Scalar(1.1)),
                    Scalar(0.64) * t_over_c,
                    Scalar(0.96) * t_over_c);
            }
            CD = CD + CD_wave;
        }

        return {CL, CD};
    }

    // Compute smooth C^inf maximum relative thickness t/c over x in [0.15, 0.55]
    // from NeuralFoil CST-18 layout [upper(0..7), lower(8..15), le(16), te(17)],
    // and optionally its exact gradient dtc_dcst_nf[18].
    // Matches AeroSandbox KulfanAirfoil.max_thickness(np.linspace(0, 1, 101)) to < 1e-4
    // while remaining C^inf smooth with exact analytical gradient dtc_dcst_nf[18].
    static inline double smooth_max_thickness_cst(const double* cst_nf, double* dtc_dcst_nf = nullptr) {
        constexpr int S = 101;
        constexpr double rho_ks = 5000.0;
        constexpr double binom7[8] = {1.0, 7.0, 21.0, 35.0, 35.0, 21.0, 7.0, 1.0};

        double x_s[S];
        double cb[S][8];
        double t_s[S];
        double t_max = -1e300;
        for (int s = 0; s < S; ++s) {
            const double x = static_cast<double>(s) / static_cast<double>(S - 1);
            x_s[s] = x;
            const double cx = std::sqrt(x) * (1.0 - x);
            double ts = x * cst_nf[17];
            double x_pow = 1.0;
            for (int k = 0; k < 8; ++k) {
                const double m_sk = cx * binom7[k] * x_pow * std::pow(1.0 - x, 7 - k);
                cb[s][k] = m_sk;
                ts += m_sk * (cst_nf[k] - cst_nf[8 + k]);
                x_pow *= x;
            }
            t_s[s] = ts;
            if (ts > t_max) t_max = ts;
        }

        double w_s[S];
        double sum_w = 0.0;
        for (int s = 0; s < S; ++s) {
            const double arg = rho_ks * (t_s[s] - t_max);
            w_s[s] = (arg > -80.0) ? std::exp(arg) : 0.0;
            sum_w += w_s[s];
        }
        const double tc_smooth = t_max + std::log(sum_w) / rho_ks;

        if (dtc_dcst_nf != nullptr) {
            const double inv_sum = 1.0 / sum_w;
            for (int j = 0; j < 18; ++j) dtc_dcst_nf[j] = 0.0;
            for (int s = 0; s < S; ++s) {
                const double p_s = w_s[s] * inv_sum;
                for (int k = 0; k < 8; ++k) {
                    const double d_k = p_s * cb[s][k];
                    dtc_dcst_nf[k]     += d_k;
                    dtc_dcst_nf[8 + k] -= d_k;
                }
                dtc_dcst_nf[17] += p_s * x_s[s];
            }
        }
        return std::max(tc_smooth, 0.0);
    }

    // Build [x, x_flipped] (25 x 2) from CST-18 [upper(8), lower(8), le_weight, te_thick]
    template <typename Scalar>
    static inline void build_input_pair(const double* cst_18,
                                        double alpha_rad,
                                        double re,
                                        double n_crit,
                                        double xtr_u,
                                        double xtr_l,
                                        Eigen::Matrix<Scalar, 25, 2>& X) {
        const double safe_re = std::max(re, 100.0);
        const double sin2a = std::sin(2.0 * alpha_rad);
        const double cosa = std::cos(alpha_rad);
        const double one_m_cos2 = 1.0 - cosa * cosa;
        const double re_scaled = (std::log(safe_re) - 12.5) / 3.5;
        const double ncrit_scaled = (n_crit - 9.0) / 4.5;
        const double te_scaled = cst_18[17] * 50.0;

        for (int i = 0; i < 8; ++i) {
            X(i, 0) = static_cast<Scalar>(cst_18[i]);
            X(8 + i, 0) = static_cast<Scalar>(cst_18[8 + i]);
        }
        X(16, 0) = static_cast<Scalar>(cst_18[16]);
        X(17, 0) = static_cast<Scalar>(te_scaled);
        X(18, 0) = static_cast<Scalar>(sin2a);
        X(19, 0) = static_cast<Scalar>(cosa);
        X(20, 0) = static_cast<Scalar>(one_m_cos2);
        X(21, 0) = static_cast<Scalar>(re_scaled);
        X(22, 0) = static_cast<Scalar>(ncrit_scaled);
        X(23, 0) = static_cast<Scalar>(xtr_u);
        X(24, 0) = static_cast<Scalar>(xtr_l);

        for (int i = 0; i < 8; ++i) {
            X(i, 1) = static_cast<Scalar>(-cst_18[8 + i]);
            X(8 + i, 1) = static_cast<Scalar>(-cst_18[i]);
        }
        X(16, 1) = static_cast<Scalar>(-cst_18[16]);
        X(17, 1) = static_cast<Scalar>(te_scaled);
        X(18, 1) = static_cast<Scalar>(-sin2a);
        X(19, 1) = static_cast<Scalar>(cosa);
        X(20, 1) = static_cast<Scalar>(one_m_cos2);
        X(21, 1) = static_cast<Scalar>(re_scaled);
        X(22, 1) = static_cast<Scalar>(ncrit_scaled);
        X(23, 1) = static_cast<Scalar>(xtr_l);
        X(24, 1) = static_cast<Scalar>(xtr_u);
    }

    // Fast scalar forward evaluation: returns {CL, CD}
    inline std::pair<double, double> eval_cl_cd(const double* cst_18,
                                                double alpha_rad,
                                                double re,
                                                double n_crit = 9.0,
                                                double xtr_u = 1.0,
                                                double xtr_l = 1.0) const {
        double cl = 0.0, cd = 0.0, cpmin0 = 0.0;
        eval_cl_cd_cpmin0(cst_18, alpha_rad, re, n_crit, xtr_u, xtr_l, cl, cd, cpmin0);
        return {cl, cd};
    }

    // Fast scalar forward evaluation returning (CL, CD, Cpmin_0)
    inline void eval_cl_cd_cpmin0(const double* cst_18,
                                  double alpha_rad,
                                  double re,
                                  double n_crit,
                                  double xtr_u,
                                  double xtr_l,
                                  double& cl_out,
                                  double& cd_out,
                                  double& cpmin0_out) const {
        if (use_float32) {
            eval_cl_cd_cpmin0_impl<float>(cst_18, alpha_rad, re, n_crit, xtr_u, xtr_l, cl_out, cd_out, cpmin0_out);
        } else {
            eval_cl_cd_cpmin0_impl<double>(cst_18, alpha_rad, re, n_crit, xtr_u, xtr_l, cl_out, cd_out, cpmin0_out);
        }
    }

    // Scalar forward + exact analytical reverse-mode gradients w.r.t. (alpha_rad, Re)
    // and optionally w.r.t. all 18 CST parameters (plus optional Cpmin_0 and its gradients).
    inline void eval_cl_cd_and_grad(const double* cst_18,
                                    double alpha_rad,
                                    double re,
                                    double n_crit,
                                    double xtr_u,
                                    double xtr_l,
                                    double& cl_out,
                                    double& cd_out,
                                    double& dcl_dalpha,
                                    double& dcl_dre,
                                    double& dcd_dalpha,
                                    double& dcd_dre,
                                    double* dcl_dcst_18 = nullptr,
                                    double* dcd_dcst_18 = nullptr,
                                    double* cpmin0_out = nullptr,
                                    double* dcpmin0_dalpha = nullptr,
                                    double* dcpmin0_dre = nullptr,
                                    double* dcpmin0_dcst_18 = nullptr) const {
        if (use_float32) {
            eval_grad_impl<float>(cst_18, alpha_rad, re, n_crit, xtr_u, xtr_l,
                                  cl_out, cd_out, dcl_dalpha, dcl_dre, dcd_dalpha, dcd_dre,
                                  dcl_dcst_18, dcd_dcst_18,
                                  cpmin0_out, dcpmin0_dalpha, dcpmin0_dre, dcpmin0_dcst_18);
        } else {
            eval_grad_impl<double>(cst_18, alpha_rad, re, n_crit, xtr_u, xtr_l,
                                   cl_out, cd_out, dcl_dalpha, dcl_dre, dcd_dalpha, dcd_dre,
                                   dcl_dcst_18, dcd_dcst_18,
                                   cpmin0_out, dcpmin0_dalpha, dcpmin0_dre, dcpmin0_dcst_18);
        }
    }

    // Vectorized batch evaluation for N_cases points (exact parity with neuralfoil.get_aero_from_kulfan_parameters)
    struct BatchAeroOut {
        ArrayXd cl;
        ArrayXd cd;
        ArrayXd cm;
        ArrayXd confidence;
    };

    BatchAeroOut eval_kulfan_batch(const ConstRefArrayXd& upper_weights,
                                   const ConstRefArrayXd& lower_weights,
                                   double leading_edge_weight,
                                   double te_thickness,
                                   const ConstRefArrayXd& alpha_deg,
                                   const ConstRefArrayXd& re_vec,
                                   double n_crit = 9.0,
                                   double xtr_u = 1.0,
                                   double xtr_l = 1.0) const {
        if (upper_weights.size() != 8 || lower_weights.size() != 8) {
            throw std::invalid_argument("NeuralFoilModel::eval_kulfan_batch requires 8 upper and 8 lower CST weights.");
        }
        const Eigen::Index N = alpha_deg.size();
        if (re_vec.size() != N) {
            throw std::invalid_argument("NeuralFoilModel::eval_kulfan_batch: alpha_deg and re_vec must have same length.");
        }
        double cst[18];
        for (int i = 0; i < 8; ++i) {
            cst[i] = upper_weights[i];
            cst[8 + i] = lower_weights[i];
        }
        cst[16] = leading_edge_weight;
        cst[17] = te_thickness;

        if (use_float32) {
            return eval_batch_impl<float>(cst, alpha_deg, re_vec, n_crit, xtr_u, xtr_l);
        }
        return eval_batch_impl<double>(cst, alpha_deg, re_vec, n_crit, xtr_u, xtr_l);
    }

    // Batched analytical CST Jacobian at converged BEMT element points (alpha_deg, Re, Ma).
    // Differentiates exactly through AeroSandbox's 360-deg post-stall + compressibility pipeline
    // using Dual<4> forward AD chained with exact reverse-mode network gradients!
    // Returns (dCL_dCST, dCD_dCST) of shape (N x n_cst) in fast_bemt.KulfanCSTAirfoil column order:
    //   [lower_weights(0..7), upper_weights(8..15), leading_edge_weight(16), (optional) TE_thickness(17)]
    std::pair<MatrixXd, MatrixXd> eval_kulfan_cst_jac_batch(
        const ConstRefArrayXd& upper_weights,
        const ConstRefArrayXd& lower_weights,
        double leading_edge_weight,
        double te_thickness,
        const ConstRefArrayXd& alpha_deg,
        const ConstRefArrayXd& re_vec,
        const ConstRefArrayXd& ma_vec,
        bool enable_compressibility = true,
        bool include_te = false,
        double n_crit = 9.0,
        double xtr_u = 1.0,
        double xtr_l = 1.0,
        bool include_360_deg = true) const {
        if (upper_weights.size() != 8 || lower_weights.size() != 8) {
            throw std::invalid_argument("eval_kulfan_cst_jac_batch: requires 8 upper & 8 lower CST weights.");
        }
        const Eigen::Index N = alpha_deg.size();
        if (re_vec.size() != N) {
            throw std::invalid_argument("eval_kulfan_cst_jac_batch: re_vec size must match alpha_deg size.");
        }
        const int n_cst = include_te ? 18 : 17;
        MatrixXd dcl_mat = MatrixXd::Zero(N, n_cst);
        MatrixXd dcd_mat = MatrixXd::Zero(N, n_cst);
        if (N == 0) return {dcl_mat, dcd_mat};

        double cst_nf[18];
        for (int i = 0; i < 8; ++i) {
            cst_nf[i] = upper_weights[i];
            cst_nf[8 + i] = lower_weights[i];
        }
        cst_nf[16] = leading_edge_weight;
        cst_nf[17] = te_thickness;

        double dtc_dcst_nf[18];
        const double tc_smooth = smooth_max_thickness_cst(cst_nf, dtc_dcst_nf);
        const bool use_comp = enable_compressibility && (ma_vec.size() == N);

        const bool use_omp = (!omp_in_parallel()) && (N >= 16) && (omp_get_max_threads() > 1);
        #pragma omp parallel for if(use_omp) schedule(static)
        for (Eigen::Index k = 0; k < N; ++k) {
            const double a_rad = alpha_deg[k] * kDeg2Rad;
            const double safe_re = std::max(re_vec[k], 100.0);
            const double ma_k = use_comp ? ma_vec[k] : 0.0;

            double cl_v = 0.0, cd_v = 0.0, cpmin0_v = -1.0;
            double dcl_da = 0.0, dcl_dre = 0.0, dcd_da = 0.0, dcd_dre = 0.0;
            double dcp_da = 0.0, dcp_dre = 0.0;
            double g_cl_nf[18], g_cd_nf[18], g_cp_nf[18];
            for (int j = 0; j < 18; ++j) g_cp_nf[j] = 0.0;

            eval_cl_cd_and_grad(
                cst_nf, a_rad, safe_re, n_crit, xtr_u, xtr_l,
                cl_v, cd_v, dcl_da, dcl_dre, dcd_da, dcd_dre,
                g_cl_nf, g_cd_nf,
                use_comp ? &cpmin0_v : nullptr,
                use_comp ? &dcp_da : nullptr,
                use_comp ? &dcp_dre : nullptr,
                use_comp ? g_cp_nf : nullptr);

            // Seed Dual<4>: [0]=cl_nf, [1]=cd_nf, [2]=cpmin0_nf, [3]=t_over_c
            using D4 = Dual<4>;
            D4 cl_d(cl_v, 0);
            D4 cd_d(cd_v, 1);
            D4 cp_d(cpmin0_v, 2);
            D4 tc_d(tc_smooth, 3);
            auto [cl_fin, cd_fin] = apply_aerosandbox_postprocessing<D4>(
                cl_d, cd_d, cp_d, D4(a_rad), D4(safe_re), D4(ma_k), tc_d,
                include_360_deg, use_comp);

            auto combine = [&](const D4& f_fin, int j) {
                return f_fin.d[0] * g_cl_nf[j]
                     + f_fin.d[1] * g_cd_nf[j]
                     + f_fin.d[2] * g_cp_nf[j]
                     + f_fin.d[3] * dtc_dcst_nf[j];
            };

            // Reorder from NeuralFoil [upper(0..7), lower(8..15), le(16), te(17)]
            // to KulfanCSTAirfoil [lower(0..7), upper(8..15), le(16), te(17)]
            for (int i = 0; i < 8; ++i) {
                dcl_mat(k, i)     = combine(cl_fin, 8 + i);
                dcd_mat(k, i)     = combine(cd_fin, 8 + i);
                dcl_mat(k, 8 + i) = combine(cl_fin, i);
                dcd_mat(k, 8 + i) = combine(cd_fin, i);
            }
            dcl_mat(k, 16) = combine(cl_fin, 16);
            dcd_mat(k, 16) = combine(cd_fin, 16);
            if (include_te) {
                dcl_mat(k, 17) = combine(cl_fin, 17);
                dcd_mat(k, 17) = combine(cd_fin, 17);
            }
        }
        return {dcl_mat, dcd_mat};
    }

private:
    template <typename Scalar>
    const std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>>& weights_ref() const;
    template <typename Scalar>
    const std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, 1>>& biases_ref() const;

    // Inline contiguous 2-column GEMM + bias (zero BLAS barrier overhead for B=2!)
    template <typename Scalar>
    static inline void gemm_col2_bias(
        const Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>& W,
        const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& b,
        const Eigen::Matrix<Scalar, Eigen::Dynamic, 2>& H,
        Eigen::Matrix<Scalar, Eigen::Dynamic, 2>& Z) {
        const Eigen::Index d_out = W.rows();
        const Eigen::Index d_in = W.cols();
        Scalar* z0 = Z.data();
        Scalar* z1 = Z.data() + d_out;
        const Scalar* bp = b.data();
        const Scalar* h0 = H.data();
        const Scalar* h1 = H.data() + d_in;
        std::memcpy(z0, bp, static_cast<std::size_t>(d_out) * sizeof(Scalar));
        std::memcpy(z1, bp, static_cast<std::size_t>(d_out) * sizeof(Scalar));
        for (Eigen::Index j = 0; j < d_in; ++j) {
            const Scalar a0 = h0[j];
            const Scalar a1 = h1[j];
            const Scalar* wc = W.data() + j * d_out;
            for (Eigen::Index i = 0; i < d_out; ++i) {
                const Scalar wij = wc[i];
                z0[i] += wij * a0;
                z1[i] += wij * a1;
            }
        }
    }

    template <typename Scalar>
    static inline void gemm_trans_col2(
        const Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>& W,
        const Eigen::Matrix<Scalar, Eigen::Dynamic, 2>& Y,
        Eigen::Matrix<Scalar, Eigen::Dynamic, 2>& X) {
        const Eigen::Index d_out = W.rows();
        const Eigen::Index d_in = W.cols();
        const Scalar* y0 = Y.data();
        const Scalar* y1 = Y.data() + d_out;
        Scalar* x0 = X.data();
        Scalar* x1 = X.data() + d_in;
        for (Eigen::Index j = 0; j < d_in; ++j) {
            const Scalar* wc = W.data() + j * d_out;
            Scalar s0 = Scalar(0);
            Scalar s1 = Scalar(0);
            for (Eigen::Index i = 0; i < d_out; ++i) {
                const Scalar wij = wc[i];
                s0 += wij * y0[i];
                s1 += wij * y1[i];
            }
            x0[j] = s0;
            x1[j] = s1;
        }
    }

    template <typename Scalar>
    struct PairScratch {
        Eigen::Matrix<Scalar, Eigen::Dynamic, 2> buf_a;
        Eigen::Matrix<Scalar, Eigen::Dynamic, 2> buf_b;
        std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, 2>> Z;
        Eigen::Matrix<Scalar, Eigen::Dynamic, 2> bar_cur;
        Eigen::Matrix<Scalar, Eigen::Dynamic, 2> bar_next;
        std::vector<double> cp_vals;
        std::vector<double> ue_vals;
        std::vector<double> softmin_w;
    };

    // Compute exact AeroSandbox Cpmin_0 = softmin(1 - ue^2, softness=0.01) across 2*n_bl_ue points
    template <typename Scalar>
    inline double compute_cpmin0_from_out(const Eigen::Matrix<Scalar, Eigen::Dynamic, 2>& Y,
                                          PairScratch<Scalar>& sc,
                                          bool fill_weights = false) const {
        if (!has_ue_outputs || n_bl_ue <= 0) {
            return -0.5; // Fallback if model was pre-sliced without ue/vinf rows
        }
        const int M = 2 * n_bl_ue;
        sc.ue_vals.resize(M);
        sc.cp_vals.resize(M);
        double cp_min = 1e300;
        for (int i = 0; i < n_bl_ue; ++i) {
            // Symmetry from neuralfoil/main.py:
            // upper_ue = 0.5 * (y[upper_ue, 0] - y[lower_ue, 1])
            // lower_ue = 0.5 * (y[lower_ue, 0] - y[upper_ue, 1])
            const double u_up = 0.5 * (static_cast<double>(Y(ue_offset_upper + i, 0))
                                     - static_cast<double>(Y(ue_offset_lower + i, 1)));
            const double u_lo = 0.5 * (static_cast<double>(Y(ue_offset_lower + i, 0))
                                     - static_cast<double>(Y(ue_offset_upper + i, 1)));
            const double cp_up = 1.0 - u_up * u_up;
            const double cp_lo = 1.0 - u_lo * u_lo;
            sc.ue_vals[i] = u_up;
            sc.ue_vals[n_bl_ue + i] = u_lo;
            sc.cp_vals[i] = cp_up;
            sc.cp_vals[n_bl_ue + i] = cp_lo;
            if (cp_up < cp_min) cp_min = cp_up;
            if (cp_lo < cp_min) cp_min = cp_lo;
        }
        constexpr double softness = 0.01;
        if (fill_weights) sc.softmin_w.resize(M);
        double sum_w = 0.0;
        for (int k = 0; k < M; ++k) {
            const double wk = std::exp(-(sc.cp_vals[k] - cp_min) / softness);
            if (fill_weights) sc.softmin_w[k] = wk;
            sum_w += wk;
        }
        if (fill_weights) {
            const double inv_sum = 1.0 / sum_w;
            for (int k = 0; k < M; ++k) sc.softmin_w[k] *= inv_sum;
        }
        return cp_min - softness * std::log(sum_w);
    }

    template <typename Scalar>
    inline void eval_cl_cd_cpmin0_impl(const double* cst_18,
                                       double alpha_rad,
                                       double re,
                                       double n_crit,
                                       double xtr_u,
                                       double xtr_l,
                                       double& cl_out,
                                       double& cd_out,
                                       double& cpmin0_out) const {
        static thread_local PairScratch<Scalar> sc;
        const auto& Ws = weights_ref<Scalar>();
        const auto& bs = biases_ref<Scalar>();
        const int L = num_layers;

        Eigen::Matrix<Scalar, 25, 2> X;
        build_input_pair<Scalar>(cst_18, alpha_rad, re, n_crit, xtr_u, xtr_l, X);
        sc.buf_a = X;

        for (int l = 0; l < L; ++l) {
            const Eigen::Index dout = Ws[l].rows();
            sc.buf_b.resize(dout, 2);
            gemm_col2_bias<Scalar>(Ws[l], bs[l], sc.buf_a, sc.buf_b);
            if (l < L - 1) {
                auto a = sc.buf_b.array();
                a = a / (Scalar(1) + (-a).min(Scalar(80)).exp());
            }
            sc.buf_a.swap(sc.buf_b);
        }

        cl_out = 0.25 * (static_cast<double>(sc.buf_a(1, 0)) - static_cast<double>(sc.buf_a(1, 1)));
        cd_out = std::exp(static_cast<double>(sc.buf_a(2, 0)) + static_cast<double>(sc.buf_a(2, 1)) - 4.0);
        cpmin0_out = compute_cpmin0_from_out<Scalar>(sc.buf_a, sc, false);
    }

    template <typename Scalar>
    inline void eval_grad_impl(const double* cst_18,
                               double alpha_rad,
                               double re,
                               double n_crit,
                               double xtr_u,
                               double xtr_l,
                               double& cl_out,
                               double& cd_out,
                               double& dcl_dalpha,
                               double& dcl_dre,
                               double& dcd_dalpha,
                               double& dcd_dre,
                               double* dcl_dcst_18,
                               double* dcd_dcst_18,
                               double* cpmin0_out,
                               double* dcpmin0_dalpha,
                               double* dcpmin0_dre,
                               double* dcpmin0_dcst_18) const {
        static thread_local PairScratch<Scalar> sc;
        const auto& Ws = weights_ref<Scalar>();
        const auto& bs = biases_ref<Scalar>();
        const int L = num_layers;
        if (static_cast<int>(sc.Z.size()) < L) sc.Z.resize(L);

        Eigen::Matrix<Scalar, 25, 2> X;
        build_input_pair<Scalar>(cst_18, alpha_rad, re, n_crit, xtr_u, xtr_l, X);
        sc.buf_a = X;

        for (int l = 0; l < L; ++l) {
            const Eigen::Index dout = Ws[l].rows();
            sc.Z[l].resize(dout, 2);
            gemm_col2_bias<Scalar>(Ws[l], bs[l], sc.buf_a, sc.Z[l]);
            sc.buf_a.resize(dout, 2);
            if (l < L - 1) {
                auto u = sc.Z[l].array();
                sc.buf_a.array() = u / (Scalar(1) + (-u).min(Scalar(80)).exp());
            } else {
                sc.buf_a = sc.Z[l];
            }
        }

        const double y1_0 = static_cast<double>(sc.buf_a(1, 0));
        const double y1_1 = static_cast<double>(sc.buf_a(1, 1));
        const double y2_0 = static_cast<double>(sc.buf_a(2, 0));
        const double y2_1 = static_cast<double>(sc.buf_a(2, 1));
        cl_out = 0.25 * (y1_0 - y1_1);
        cd_out = std::exp(y2_0 + y2_1 - 4.0);

        const double safe_re = std::max(re, 100.0);
        const double d_sin2a_da = 2.0 * std::cos(2.0 * alpha_rad);
        const double d_cosa_da = -std::sin(alpha_rad);
        const double d_one_m_cos2_da = 2.0 * std::cos(alpha_rad) * std::sin(alpha_rad);
        const double d_re_scaled_dre = (re > 100.0) ? (1.0 / (3.5 * safe_re)) : 0.0;

        auto backprop_from_bar_cur = [&](double& df_da, double& df_dre, double* df_dcst) {
            for (int l = L - 1; l >= 0; --l) {
                if (l < L - 1) {
                    auto u = sc.Z[l].array();
                    auto s = (Scalar(1) + (-u).min(Scalar(80)).exp()).inverse();
                    sc.bar_cur.array() *= s * (Scalar(1) + u * (Scalar(1) - s));
                }
                sc.bar_next.resize(Ws[l].cols(), 2);
                gemm_trans_col2<Scalar>(Ws[l], sc.bar_cur, sc.bar_next);
                sc.bar_cur.swap(sc.bar_next);
            }
            const double gx18_0 = static_cast<double>(sc.bar_cur(18, 0));
            const double gx18_1 = static_cast<double>(sc.bar_cur(18, 1));
            const double gx19_0 = static_cast<double>(sc.bar_cur(19, 0));
            const double gx19_1 = static_cast<double>(sc.bar_cur(19, 1));
            const double gx20_0 = static_cast<double>(sc.bar_cur(20, 0));
            const double gx20_1 = static_cast<double>(sc.bar_cur(20, 1));
            const double gx21_0 = static_cast<double>(sc.bar_cur(21, 0));
            const double gx21_1 = static_cast<double>(sc.bar_cur(21, 1));

            df_da = (gx18_0 - gx18_1) * d_sin2a_da +
                    (gx19_0 + gx19_1) * d_cosa_da +
                    (gx20_0 + gx20_1) * d_one_m_cos2_da;
            df_dre = (gx21_0 + gx21_1) * d_re_scaled_dre;

            if (df_dcst != nullptr) {
                for (int i = 0; i < 8; ++i) {
                    df_dcst[i] = static_cast<double>(sc.bar_cur(i, 0)) - static_cast<double>(sc.bar_cur(8 + i, 1));
                    df_dcst[8 + i] = static_cast<double>(sc.bar_cur(8 + i, 0)) - static_cast<double>(sc.bar_cur(i, 1));
                }
                df_dcst[16] = static_cast<double>(sc.bar_cur(16, 0)) - static_cast<double>(sc.bar_cur(16, 1));
                df_dcst[17] = 50.0 * (static_cast<double>(sc.bar_cur(17, 0)) + static_cast<double>(sc.bar_cur(17, 1)));
            }
        };

        auto backprop_seed = [&](int out_row, Scalar seed0, Scalar seed1,
                                 double& df_da, double& df_dre, double* df_dcst) {
            const Eigen::Index d_last = Ws[L - 1].rows();
            sc.bar_cur.resize(d_last, 2);
            sc.bar_cur.setZero();
            sc.bar_cur(out_row, 0) = seed0;
            sc.bar_cur(out_row, 1) = seed1;
            backprop_from_bar_cur(df_da, df_dre, df_dcst);
        };

        backprop_seed(1, Scalar(0.25), Scalar(-0.25), dcl_dalpha, dcl_dre, dcl_dcst_18);
        backprop_seed(2, static_cast<Scalar>(cd_out), static_cast<Scalar>(cd_out), dcd_dalpha, dcd_dre, dcd_dcst_18);

        if (cpmin0_out != nullptr) {
            const bool need_cp_grad = (dcpmin0_dalpha != nullptr || dcpmin0_dre != nullptr || dcpmin0_dcst_18 != nullptr);
            *cpmin0_out = compute_cpmin0_from_out<Scalar>(sc.buf_a, sc, need_cp_grad);
            if (need_cp_grad) {
                double da_tmp = 0.0, dre_tmp = 0.0;
                if (has_ue_outputs && n_bl_ue > 0) {
                    const Eigen::Index d_last = Ws[L - 1].rows();
                    sc.bar_cur.resize(d_last, 2);
                    sc.bar_cur.setZero();
                    for (int i = 0; i < n_bl_ue; ++i) {
                        const double g_u_up = -2.0 * sc.ue_vals[i] * sc.softmin_w[i];
                        const double g_u_lo = -2.0 * sc.ue_vals[n_bl_ue + i] * sc.softmin_w[n_bl_ue + i];
                        sc.bar_cur(ue_offset_upper + i, 0) += static_cast<Scalar>(0.5 * g_u_up);
                        sc.bar_cur(ue_offset_lower + i, 1) += static_cast<Scalar>(-0.5 * g_u_up);
                        sc.bar_cur(ue_offset_lower + i, 0) += static_cast<Scalar>(0.5 * g_u_lo);
                        sc.bar_cur(ue_offset_upper + i, 1) += static_cast<Scalar>(-0.5 * g_u_lo);
                    }
                    backprop_from_bar_cur(da_tmp, dre_tmp, dcpmin0_dcst_18);
                } else if (dcpmin0_dcst_18 != nullptr) {
                    for (int j = 0; j < 18; ++j) dcpmin0_dcst_18[j] = 0.0;
                }
                if (dcpmin0_dalpha != nullptr) *dcpmin0_dalpha = da_tmp;
                if (dcpmin0_dre != nullptr) *dcpmin0_dre = dre_tmp;
            }
        }
    }

    template <typename Scalar>
    BatchAeroOut eval_batch_impl(const double* cst_18,
                                 const ConstRefArrayXd& alpha_deg,
                                 const ConstRefArrayXd& re_vec,
                                 double n_crit,
                                 double xtr_u,
                                 double xtr_l) const {
        const Eigen::Index N = alpha_deg.size();
        const auto& Ws = weights_ref<Scalar>();
        const auto& bs = biases_ref<Scalar>();
        const int L = num_layers;

        Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic> cur(25, 2 * N);
        const double ncrit_s = (n_crit - 9.0) / 4.5;
        const double te_s = cst_18[17] * 50.0;
        for (Eigen::Index k = 0; k < N; ++k) {
            const double a_rad = alpha_deg[k] * kDeg2Rad;
            const double sin2a = std::sin(2.0 * a_rad);
            const double cosa = std::cos(a_rad);
            const double omc2 = 1.0 - cosa * cosa;
            const double re_s = (std::log(std::max(re_vec[k], 100.0)) - 12.5) / 3.5;

            for (int i = 0; i < 8; ++i) {
                cur(i, k) = static_cast<Scalar>(cst_18[i]);
                cur(8 + i, k) = static_cast<Scalar>(cst_18[8 + i]);
                cur(i, N + k) = static_cast<Scalar>(-cst_18[8 + i]);
                cur(8 + i, N + k) = static_cast<Scalar>(-cst_18[i]);
            }
            cur(16, k) = static_cast<Scalar>(cst_18[16]);
            cur(16, N + k) = static_cast<Scalar>(-cst_18[16]);
            cur(17, k) = cur(17, N + k) = static_cast<Scalar>(te_s);
            cur(18, k) = static_cast<Scalar>(sin2a);
            cur(18, N + k) = static_cast<Scalar>(-sin2a);
            cur(19, k) = cur(19, N + k) = static_cast<Scalar>(cosa);
            cur(20, k) = cur(20, N + k) = static_cast<Scalar>(omc2);
            cur(21, k) = cur(21, N + k) = static_cast<Scalar>(re_s);
            cur(22, k) = cur(22, N + k) = static_cast<Scalar>(ncrit_s);
            cur(23, k) = static_cast<Scalar>(xtr_u);
            cur(24, k) = static_cast<Scalar>(xtr_l);
            cur(23, N + k) = static_cast<Scalar>(xtr_l);
            cur(24, N + k) = static_cast<Scalar>(xtr_u);
        }

        ArrayXd mah_pen = ArrayXd::Zero(2 * N);
        if (has_mahalanobis) {
            for (Eigen::Index k = 0; k < 2 * N; ++k) {
                Eigen::VectorXd diff = cur.col(k).template cast<double>() - mah_mean;
                mah_pen[k] = diff.dot(mah_inv_cov * diff) / 50.0;
            }
        }

        Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic> nxt;
        for (int l = 0; l < L; ++l) {
            nxt.resize(Ws[l].rows(), 2 * N);
            nxt.noalias() = Ws[l] * cur;
            nxt.colwise() += bs[l];
            if (l < L - 1) {
                auto a = nxt.array();
                a = a / (Scalar(1) + (-a).min(Scalar(80)).exp());
            }
            cur.swap(nxt);
        }

        BatchAeroOut out;
        out.cl.resize(N);
        out.cd.resize(N);
        out.cm.resize(N);
        out.confidence.resize(N);
        for (Eigen::Index k = 0; k < N; ++k) {
            const double y0_0 = static_cast<double>(cur(0, k)) - mah_pen[k];
            const double y0_1 = static_cast<double>(cur(0, N + k)) - mah_pen[N + k];
            const double c_raw = 0.5 * (y0_0 + y0_1);
            out.confidence[k] = 0.5 * (1.0 + std::tanh(0.5 * c_raw));
            out.cl[k] = 0.25 * (static_cast<double>(cur(1, k)) - static_cast<double>(cur(1, N + k)));
            out.cd[k] = std::exp(static_cast<double>(cur(2, k)) + static_cast<double>(cur(2, N + k)) - 4.0);
            out.cm[k] = 0.025 * (static_cast<double>(cur(3, k)) - static_cast<double>(cur(3, N + k)));
        }
        return out;
    }
};

template <>
inline const std::vector<Eigen::MatrixXd>& NeuralFoilModel::weights_ref<double>() const { return W_d; }
template <>
inline const std::vector<Eigen::VectorXd>& NeuralFoilModel::biases_ref<double>() const { return b_d; }
template <>
inline const std::vector<Eigen::MatrixXf>& NeuralFoilModel::weights_ref<float>() const { return W_f; }
template <>
inline const std::vector<Eigen::VectorXf>& NeuralFoilModel::biases_ref<float>() const { return b_f; }

} // namespace bemt
