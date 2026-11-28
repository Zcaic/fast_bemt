#ifndef FAST_BEMT_FASTOPT_C_ABI_HPP
#define FAST_BEMT_FASTOPT_C_ABI_HPP

#include "bemt/config.hpp"
#include "bemt/sensitivity.hpp"
#include "bemt/solver.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <atomic>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <omp.h>
#include <vector>

// Binary-compatible C-ABI definitions matching fastopt/c_abi.h (ABI version 1)
extern "C" {

#define FASTOPT_BEMT_C_ABI_VERSION 1U
#define FASTOPT_BEMT_CAPSULE_NAME "fastopt.CBlackBox"

typedef int (*FastOptCEvalFn)(
    const double* u,
    int32_t n_in,
    double* y,
    int32_t m_out,
    void* user_data);

typedef int (*FastOptCJacFn)(
    const double* u,
    int32_t n_in,
    double* J_col_major,
    int32_t m_out,
    void* user_data);

typedef int (*FastOptCHvpFn)(
    const double* u,
    const double* y_bar,
    const double* u_dot,
    int32_t n_in,
    int32_t m_out,
    double* hvp_out,
    void* user_data);

typedef int (*FastOptCBatchEvalFn)(
    const double* U_col_major,
    int32_t n_pop,
    int32_t n_in,
    double* Y_col_major,
    int32_t m_out,
    void* user_data);

typedef void (*FastOptCDestroyFn)(void* user_data);

typedef struct FastOptCBlackBox {
    uint32_t abi_version;           /* Set to FASTOPT_BEMT_C_ABI_VERSION (1) */
    int32_t n_in;                   /* Expected input size (or <= 0 to infer from graph) */
    int32_t m_out;                  /* Expected output size (or <= 0 to infer from shape) */
    int32_t is_thread_safe;         /* 1 if safe for concurrent OpenMP threads, 0 otherwise */
    void* user_data;                /* Pointer to C++ solver instance */
    FastOptCEvalFn eval;            /* Required: 0th-order forward evaluation */
    FastOptCJacFn jac;              /* Optional: 1st-order analytical Jacobian */
    FastOptCHvpFn hvp;              /* Optional: 2nd-order HVP */
    FastOptCBatchEvalFn eval_batch; /* Optional: vectorized population batch evaluation */
    FastOptCDestroyFn destroy;      /* Optional: cleanup callback for user_data */
} FastOptCBlackBox;

} // extern "C"

namespace bemt {
namespace fastopt_bridge {

inline uint64_t next_holder_uid() {
    static std::atomic<uint64_t> counter{1};
    return counter.fetch_add(1, std::memory_order_relaxed);
}

inline void write_8_outputs(const BEMTResult& res, double* y) {
    y[0] = res.thrust;
    y[1] = res.torque;
    y[2] = res.power;
    y[3] = res.fx;
    y[4] = res.fy;
    y[5] = res.mx;
    y[6] = res.my;
    y[7] = res.root_flap_moment;
}

inline void fill_blade_geom_from_u(
    const RotorGeometry& base_geom,
    const double* u,
    int32_t n_c,
    int32_t n_t,
    bool use_ctrl_r,
    RotorGeometry& geom_out) {
    geom_out = base_geom;
    Eigen::Map<const ArrayXd> c_vals(u, n_c);
    Eigen::Map<const ArrayXd> t_vals(u + n_c, n_t);

    if (!use_ctrl_r) {
        geom_out.chord_curve = BSplineCurve(base_geom.chord_ctrl_r_norm, c_vals, base_geom.chord_curve.degree());
        geom_out.twist_curve = BSplineCurve(base_geom.twist_ctrl_r_norm, t_vals, base_geom.twist_curve.degree());
        geom_out.chord_ctrl = c_vals;
        geom_out.twist_ctrl = t_vals;
        geom_out.chord = (base_geom.chord_basis * c_vals.matrix()).array();
        geom_out.twist = (base_geom.twist_basis * t_vals.matrix()).array();
    } else {
        Eigen::Map<const ArrayXd> c_r(u + n_c + n_t, n_c);
        Eigen::Map<const ArrayXd> t_r(u + n_c + n_t + n_c, n_t);
        const ArrayXd r_norm_vec = base_geom.r / base_geom.radius;

        geom_out.chord_ctrl_r_norm = c_r;
        geom_out.twist_ctrl_r_norm = t_r;
        geom_out.chord_ctrl = c_vals;
        geom_out.twist_ctrl = t_vals;
        geom_out.chord_curve = BSplineCurve(c_r, c_vals, base_geom.chord_curve.degree());
        geom_out.twist_curve = BSplineCurve(t_r, t_vals, base_geom.twist_curve.degree());
        geom_out.chord_knots = geom_out.chord_curve.knots();
        geom_out.twist_knots = geom_out.twist_curve.knots();
        geom_out.chord_basis = geom_out.chord_curve.basis_matrix(r_norm_vec, &geom_out.chord_u_params);
        geom_out.twist_basis = geom_out.twist_curve.basis_matrix(r_norm_vec, &geom_out.twist_u_params);
        geom_out.chord = (geom_out.chord_basis * c_vals.matrix()).array();
        geom_out.twist = (geom_out.twist_basis * t_vals.matrix()).array();
        geom_out.dchord_dr_norm = bspline::compute_parametric_slope_dy_dx(
            geom_out.chord_u_params, c_r, c_vals, geom_out.chord_knots, geom_out.chord_curve.degree(), &r_norm_vec);
        geom_out.dtwist_dr_norm = bspline::compute_parametric_slope_dy_dx(
            geom_out.twist_u_params, t_r, t_vals, geom_out.twist_knots, geom_out.twist_curve.degree(), &r_norm_vec);
    }
}

template <typename MatType>
inline void write_blade_jacobian_block(
    const BEMTSensitivity& s,
    int32_t n_c,
    int32_t n_t,
    bool use_ctrl_r,
    int32_t cond_col_offset,
    MatType& J,
    int32_t row_offset = 0) {
    // Rows 0..6: [T, Q, P, Fx, Fy, Mx, My], Row 7: root_flap_moment
    J.row(row_offset + 0).head(n_c) = s.dT_dchord_ctrl.matrix().transpose();
    J.row(row_offset + 1).head(n_c) = s.dQ_dchord_ctrl.matrix().transpose();
    J.row(row_offset + 2).head(n_c) = s.dP_dchord_ctrl.matrix().transpose();
    J.row(row_offset + 3).head(n_c) = s.dFx_dchord_ctrl.matrix().transpose();
    J.row(row_offset + 4).head(n_c) = s.dFy_dchord_ctrl.matrix().transpose();
    J.row(row_offset + 5).head(n_c) = s.dMx_dchord_ctrl.matrix().transpose();
    J.row(row_offset + 6).head(n_c) = s.dMy_dchord_ctrl.matrix().transpose();
    J.row(row_offset + 7).head(n_c) = s.dMflap_dchord_ctrl.matrix().transpose();

    J.row(row_offset + 0).segment(n_c, n_t) = s.dT_dtwist_ctrl.matrix().transpose();
    J.row(row_offset + 1).segment(n_c, n_t) = s.dQ_dtwist_ctrl.matrix().transpose();
    J.row(row_offset + 2).segment(n_c, n_t) = s.dP_dtwist_ctrl.matrix().transpose();
    J.row(row_offset + 3).segment(n_c, n_t) = s.dFx_dtwist_ctrl.matrix().transpose();
    J.row(row_offset + 4).segment(n_c, n_t) = s.dFy_dtwist_ctrl.matrix().transpose();
    J.row(row_offset + 5).segment(n_c, n_t) = s.dMx_dtwist_ctrl.matrix().transpose();
    J.row(row_offset + 6).segment(n_c, n_t) = s.dMy_dtwist_ctrl.matrix().transpose();
    J.row(row_offset + 7).segment(n_c, n_t) = s.dMflap_dtwist_ctrl.matrix().transpose();

    if (use_ctrl_r) {
        const int32_t off_cr = n_c + n_t;
        const int32_t off_tr = off_cr + n_c;
        J.row(row_offset + 0).segment(off_cr, n_c) = s.dT_dchord_ctrl_r.matrix().transpose();
        J.row(row_offset + 1).segment(off_cr, n_c) = s.dQ_dchord_ctrl_r.matrix().transpose();
        J.row(row_offset + 2).segment(off_cr, n_c) = s.dP_dchord_ctrl_r.matrix().transpose();
        J.row(row_offset + 3).segment(off_cr, n_c) = s.dFx_dchord_ctrl_r.matrix().transpose();
        J.row(row_offset + 4).segment(off_cr, n_c) = s.dFy_dchord_ctrl_r.matrix().transpose();
        J.row(row_offset + 5).segment(off_cr, n_c) = s.dMx_dchord_ctrl_r.matrix().transpose();
        J.row(row_offset + 6).segment(off_cr, n_c) = s.dMy_dchord_ctrl_r.matrix().transpose();
        J.row(row_offset + 7).segment(off_cr, n_c) = s.dMflap_dchord_ctrl_r.matrix().transpose();

        J.row(row_offset + 0).segment(off_tr, n_t) = s.dT_dtwist_ctrl_r.matrix().transpose();
        J.row(row_offset + 1).segment(off_tr, n_t) = s.dQ_dtwist_ctrl_r.matrix().transpose();
        J.row(row_offset + 2).segment(off_tr, n_t) = s.dP_dtwist_ctrl_r.matrix().transpose();
        J.row(row_offset + 3).segment(off_tr, n_t) = s.dFx_dtwist_ctrl_r.matrix().transpose();
        J.row(row_offset + 4).segment(off_tr, n_t) = s.dFy_dtwist_ctrl_r.matrix().transpose();
        J.row(row_offset + 5).segment(off_tr, n_t) = s.dMx_dtwist_ctrl_r.matrix().transpose();
        J.row(row_offset + 6).segment(off_tr, n_t) = s.dMy_dtwist_ctrl_r.matrix().transpose();
        J.row(row_offset + 7).segment(off_tr, n_t) = s.dMflap_dtwist_ctrl_r.matrix().transpose();
    }

    J.block(row_offset, cond_col_offset, 7, 7) = s.dForces_dCond;
    J.row(row_offset + 7).segment(cond_col_offset, 7) = s.dMflap_dCond.matrix().transpose();
}

// ============================================================================
// 1. Operating-Condition Trim C-ABI Context (with Same-Point Cache):
//    Inputs u (7): [omega, pitch_0, vx, vy, vz, pitch_1c, pitch_1s]
//    Outputs y (8): [thrust, torque, power, fx, fy, mx, my, root_flap_moment]
// ============================================================================
struct CondCapsuleHolder {
    uint64_t uid;
    BEMTSolver solver;
    OperatingCondition base_cond;
    FastOptCBlackBox abi_desc{};

    struct ThreadCache {
        uint64_t uid{0};
        double last_u[7]{};
        bool valid{false};
        BEMTResult res;
    };

    static ThreadCache& tls_cache() {
        thread_local ThreadCache cache;
        return cache;
    }

    CondCapsuleHolder(const BEMTSolver& s, const OperatingCondition& c)
        : uid(next_holder_uid()), solver(s), base_cond(c) {
        abi_desc.abi_version = FASTOPT_BEMT_C_ABI_VERSION;
        abi_desc.n_in = 7;
        abi_desc.m_out = 8;
        abi_desc.is_thread_safe = 1;
        abi_desc.user_data = this;
        abi_desc.eval = &CondCapsuleHolder::eval_cb;
        abi_desc.jac = &CondCapsuleHolder::jac_cb;
        abi_desc.hvp = nullptr;
        abi_desc.eval_batch = &CondCapsuleHolder::batch_cb;
        abi_desc.destroy = nullptr;
    }

    OperatingCondition make_cond(const double* u) const {
        OperatingCondition c = base_cond;
        c.omega = u[0];
        c.pitch_0 = u[1];
        c.vx = u[2];
        c.vy = u[3];
        c.vz = u[4];
        c.pitch_1c = u[5];
        c.pitch_1s = u[6];
        return c;
    }

    static bool matches(const ThreadCache& tc, uint64_t u_id, const double* u) {
        if (!tc.valid || tc.uid != u_id) return false;
        for (int i = 0; i < 7; ++i) {
            if (tc.last_u[i] != u[i]) return false;
        }
        return true;
    }

    static int eval_cb(const double* u, int32_t n_in, double* y, int32_t n_out, void* user_data) {
        if (n_in != 7 || n_out != 8 || !user_data) return -1;
        const auto* self = static_cast<const CondCapsuleHolder*>(user_data);
        try {
            ThreadCache& tc = tls_cache();
            if (!matches(tc, self->uid, u)) {
                tc.res = self->solver.solve(self->make_cond(u), false);
                tc.uid = self->uid;
                std::memcpy(tc.last_u, u, 7 * sizeof(double));
                tc.valid = true;
            }
            write_8_outputs(tc.res, y);
            return 0;
        } catch (...) {
            return -2;
        }
    }

    static int jac_cb(const double* u, int32_t n_in, double* J_col_major, int32_t n_out, void* user_data) {
        if (n_in != 7 || n_out != 8 || !user_data) return -1;
        const auto* self = static_cast<const CondCapsuleHolder*>(user_data);
        try {
            ThreadCache& tc = tls_cache();
            const OperatingCondition cond = self->make_cond(u);
            if (!matches(tc, self->uid, u)) {
                tc.res = self->solver.solve(cond, true);
                tc.uid = self->uid;
                std::memcpy(tc.last_u, u, 7 * sizeof(double));
                tc.valid = true;
            } else if (!tc.res.sensitivity.valid) {
                compute_ift_sensitivities(self->solver, cond, tc.res);
            }
            Eigen::Map<Eigen::Matrix<double, 8, 7, Eigen::ColMajor>> J_map(J_col_major);
            J_map.topRows(7) = tc.res.sensitivity.dForces_dCond;
            J_map.row(7) = tc.res.sensitivity.dMflap_dCond.matrix().transpose();
            return 0;
        } catch (...) {
            return -2;
        }
    }

    static int batch_cb(const double* U_col_major, int32_t n_pop, int32_t n_in,
                        double* Y_col_major, int32_t n_out, void* user_data) {
        if (n_in != 7 || n_out != 8 || !user_data || n_pop < 0) return -1;
        if (n_pop == 0) return 0;
        const auto* self = static_cast<const CondCapsuleHolder*>(user_data);
        try {
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, 7, Eigen::ColMajor>> U_mat(U_col_major, n_pop, 7);
            std::vector<OperatingCondition> conds(static_cast<std::size_t>(n_pop), self->base_cond);
            for (int32_t p = 0; p < n_pop; ++p) {
                auto& c = conds[static_cast<std::size_t>(p)];
                c.omega = U_mat(p, 0);
                c.pitch_0 = U_mat(p, 1);
                c.vx = U_mat(p, 2);
                c.vy = U_mat(p, 3);
                c.vz = U_mat(p, 4);
                c.pitch_1c = U_mat(p, 5);
                c.pitch_1s = U_mat(p, 6);
            }
            std::vector<BEMTResult> results = self->solver.solve_batch(conds, false);
            Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 8, Eigen::ColMajor>> Y_mat(Y_col_major, n_pop, 8);
            for (int32_t p = 0; p < n_pop; ++p) {
                const BEMTResult& r = results[static_cast<std::size_t>(p)];
                Y_mat(p, 0) = r.thrust;
                Y_mat(p, 1) = r.torque;
                Y_mat(p, 2) = r.power;
                Y_mat(p, 3) = r.fx;
                Y_mat(p, 4) = r.fy;
                Y_mat(p, 5) = r.mx;
                Y_mat(p, 6) = r.my;
                Y_mat(p, 7) = r.root_flap_moment;
            }
            return 0;
        } catch (...) {
            return -2;
        }
    }
};

// ============================================================================
// 2. Coupled Blade-Planform + Condition C-ABI Context (with Same-Point Cache & ctrl_r):
//    Inputs u: [chord_ctrl (n_c), twist_ctrl (n_t), (opt chord_ctrl_r, twist_ctrl_r),
//               omega, pitch_0, vx, vy, vz, pitch_1c, pitch_1s]
//    Outputs y (8): [thrust, torque, power, fx, fy, mx, my, root_flap_moment]
// ============================================================================
struct BladeDesignCapsuleHolder {
    uint64_t uid;
    RotorGeometry base_geom;
    SolverConfig cfg;
    OperatingCondition base_cond;
    bool use_ctrl_r{false};
    int32_t n_c{0};
    int32_t n_t{0};
    int32_t cond_offset{0};
    int32_t n_total{0};
    FastOptCBlackBox abi_desc{};

    struct ThreadCache {
        uint64_t uid{0};
        std::vector<double> last_u;
        bool valid{false};
        RotorGeometry geom;
        OperatingCondition cond;
        BEMTResult res;
    };

    static ThreadCache& tls_cache() {
        thread_local ThreadCache cache;
        return cache;
    }

    BladeDesignCapsuleHolder(RotorGeometry g, SolverConfig sc, OperatingCondition bc, bool ctrl_r = false)
        : uid(next_holder_uid()), base_geom(std::move(g)), cfg(sc), base_cond(bc), use_ctrl_r(ctrl_r) {
        base_geom.validate_and_finalize();
        base_geom.section_airfoils.clear();
        base_geom.section_r_norm = ArrayXd();

        n_c = static_cast<int32_t>(base_geom.chord_ctrl.size());
        n_t = static_cast<int32_t>(base_geom.twist_ctrl.size());
        cond_offset = use_ctrl_r ? (2 * n_c + 2 * n_t) : (n_c + n_t);
        n_total = cond_offset + 7;

        abi_desc.abi_version = FASTOPT_BEMT_C_ABI_VERSION;
        abi_desc.n_in = n_total;
        abi_desc.m_out = 8;
        abi_desc.is_thread_safe = 1;
        abi_desc.user_data = this;
        abi_desc.eval = &BladeDesignCapsuleHolder::eval_cb;
        abi_desc.jac = &BladeDesignCapsuleHolder::jac_cb;
        abi_desc.hvp = nullptr;
        abi_desc.eval_batch = &BladeDesignCapsuleHolder::batch_cb;
        abi_desc.destroy = nullptr;
    }

    void unpack_and_build(const double* u, RotorGeometry& geom_out, OperatingCondition& cond_out) const {
        fill_blade_geom_from_u(base_geom, u, n_c, n_t, use_ctrl_r, geom_out);
        const double* u_cond = u + cond_offset;
        cond_out = base_cond;
        cond_out.omega = u_cond[0];
        cond_out.pitch_0 = u_cond[1];
        cond_out.vx = u_cond[2];
        cond_out.vy = u_cond[3];
        cond_out.vz = u_cond[4];
        cond_out.pitch_1c = u_cond[5];
        cond_out.pitch_1s = u_cond[6];
    }

    static bool matches(const ThreadCache& tc, uint64_t u_id, const double* u, int32_t n) {
        if (!tc.valid || tc.uid != u_id || static_cast<int32_t>(tc.last_u.size()) != n) return false;
        return std::memcmp(tc.last_u.data(), u, static_cast<std::size_t>(n) * sizeof(double)) == 0;
    }

    static int eval_cb(const double* u, int32_t n_in, double* y, int32_t n_out, void* user_data) {
        if (!user_data || n_out != 8) return -1;
        const auto* self = static_cast<const BladeDesignCapsuleHolder*>(user_data);
        if (n_in != self->n_total) return -1;
        try {
            ThreadCache& tc = tls_cache();
            if (!matches(tc, self->uid, u, n_in)) {
                self->unpack_and_build(u, tc.geom, tc.cond);
                BEMTSolver solver(tc.geom, self->cfg);
                tc.res = solver.solve(tc.cond, false);
                tc.uid = self->uid;
                tc.last_u.assign(u, u + n_in);
                tc.valid = true;
            }
            write_8_outputs(tc.res, y);
            return 0;
        } catch (...) {
            return -2;
        }
    }

    static int jac_cb(const double* u, int32_t n_in, double* J_col_major, int32_t n_out, void* user_data) {
        if (!user_data || n_out != 8) return -1;
        const auto* self = static_cast<const BladeDesignCapsuleHolder*>(user_data);
        if (n_in != self->n_total) return -1;
        try {
            ThreadCache& tc = tls_cache();
            if (!matches(tc, self->uid, u, n_in)) {
                self->unpack_and_build(u, tc.geom, tc.cond);
                BEMTSolver solver(tc.geom, self->cfg);
                tc.res = solver.solve(tc.cond, true);
                tc.uid = self->uid;
                tc.last_u.assign(u, u + n_in);
                tc.valid = true;
            } else if (!tc.res.sensitivity.valid) {
                BEMTSolver solver(tc.geom, self->cfg);
                compute_ift_sensitivities(solver, tc.cond, tc.res);
            }
            Eigen::Map<Eigen::Matrix<double, 8, Eigen::Dynamic, Eigen::ColMajor>> J(J_col_major, 8, self->n_total);
            write_blade_jacobian_block(tc.res.sensitivity, self->n_c, self->n_t, self->use_ctrl_r, self->cond_offset, J, 0);
            return 0;
        } catch (...) {
            return -2;
        }
    }

    static int batch_cb(const double* U_col_major, int32_t n_pop, int32_t n_in,
                        double* Y_col_major, int32_t n_out, void* user_data) {
        if (!user_data || n_out != 8 || n_pop < 0) return -1;
        if (n_pop == 0) return 0;
        const auto* self = static_cast<const BladeDesignCapsuleHolder*>(user_data);
        if (n_in != self->n_total) return -1;
        try {
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> U_mat(
                U_col_major, n_pop, self->n_total);
            Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 8, Eigen::ColMajor>> Y_mat(Y_col_major, n_pop, 8);

            std::atomic<bool> failed{false};
            #pragma omp parallel for schedule(static)
            for (int32_t p = 0; p < n_pop; ++p) {
                if (failed.load(std::memory_order_relaxed)) continue;
                try {
                    Eigen::VectorXd u_row = U_mat.row(p).transpose();
                    RotorGeometry geom;
                    OperatingCondition cond;
                    self->unpack_and_build(u_row.data(), geom, cond);
                    BEMTSolver solver(std::move(geom), self->cfg);
                    BEMTResult r = solver.solve(cond, false);
                    Y_mat(p, 0) = r.thrust;
                    Y_mat(p, 1) = r.torque;
                    Y_mat(p, 2) = r.power;
                    Y_mat(p, 3) = r.fx;
                    Y_mat(p, 4) = r.fy;
                    Y_mat(p, 5) = r.mx;
                    Y_mat(p, 6) = r.my;
                    Y_mat(p, 7) = r.root_flap_moment;
                } catch (...) {
                    failed.store(true, std::memory_order_relaxed);
                }
            }
            return failed.load(std::memory_order_relaxed) ? -2 : 0;
        } catch (...) {
            return -2;
        }
    }
};

// ============================================================================
// 3. OpenMP Parallel Multi-Point Coupled Blade Design C-ABI Context:
//    Inputs u: [chord_ctrl (n_c), twist_ctrl (n_t), (opt chord_ctrl_r, twist_ctrl_r),
//               cond_0 (7), cond_1 (7), ..., cond_{K-1} (7)]
//    Outputs y (8 * K): stacked [thrust, torque, power, fx, fy, mx, my, root_flap_moment] per point
// ============================================================================
struct MultiPointBladeCapsuleHolder {
    uint64_t uid;
    RotorGeometry base_geom;
    std::vector<SolverConfig> cfgs;
    std::vector<OperatingCondition> base_conds;
    bool use_ctrl_r{false};
    int32_t n_c{0};
    int32_t n_t{0};
    int32_t n_pts{0};
    int32_t cond_offset{0};
    int32_t n_total{0};
    int32_t m_total{0};
    FastOptCBlackBox abi_desc{};

    struct ThreadCache {
        uint64_t uid{0};
        std::vector<double> last_u;
        bool valid{false};
        RotorGeometry geom;
        std::vector<OperatingCondition> conds;
        std::vector<BEMTResult> results;
    };

    static ThreadCache& tls_cache() {
        thread_local ThreadCache cache;
        return cache;
    }

    MultiPointBladeCapsuleHolder(
        RotorGeometry g,
        std::vector<SolverConfig> scs,
        std::vector<OperatingCondition> bcs,
        bool ctrl_r = false)
        : uid(next_holder_uid()),
          base_geom(std::move(g)),
          cfgs(std::move(scs)),
          base_conds(std::move(bcs)),
          use_ctrl_r(ctrl_r) {
        if (cfgs.size() != base_conds.size() || cfgs.empty()) {
            throw std::invalid_argument("MultiPointBladeCapsuleHolder: cfgs and base_conds must be non-empty and equal length.");
        }
        base_geom.validate_and_finalize();
        base_geom.section_airfoils.clear();
        base_geom.section_r_norm = ArrayXd();

        n_c = static_cast<int32_t>(base_geom.chord_ctrl.size());
        n_t = static_cast<int32_t>(base_geom.twist_ctrl.size());
        n_pts = static_cast<int32_t>(cfgs.size());
        cond_offset = use_ctrl_r ? (2 * n_c + 2 * n_t) : (n_c + n_t);
        n_total = cond_offset + 7 * n_pts;
        m_total = 8 * n_pts;

        abi_desc.abi_version = FASTOPT_BEMT_C_ABI_VERSION;
        abi_desc.n_in = n_total;
        abi_desc.m_out = m_total;
        abi_desc.is_thread_safe = 1;
        abi_desc.user_data = this;
        abi_desc.eval = &MultiPointBladeCapsuleHolder::eval_cb;
        abi_desc.jac = &MultiPointBladeCapsuleHolder::jac_cb;
        abi_desc.hvp = nullptr;
        abi_desc.eval_batch = nullptr;
        abi_desc.destroy = nullptr;
    }

    void unpack_conds(const double* u, std::vector<OperatingCondition>& conds_out) const {
        conds_out.resize(static_cast<std::size_t>(n_pts));
        for (int32_t k = 0; k < n_pts; ++k) {
            const double* uk = u + cond_offset + 7 * k;
            OperatingCondition c = base_conds[static_cast<std::size_t>(k)];
            c.omega = uk[0];
            c.pitch_0 = uk[1];
            c.vx = uk[2];
            c.vy = uk[3];
            c.vz = uk[4];
            c.pitch_1c = uk[5];
            c.pitch_1s = uk[6];
            conds_out[static_cast<std::size_t>(k)] = c;
        }
    }

    static bool matches(const ThreadCache& tc, uint64_t u_id, const double* u, int32_t n) {
        if (!tc.valid || tc.uid != u_id || static_cast<int32_t>(tc.last_u.size()) != n) return false;
        return std::memcmp(tc.last_u.data(), u, static_cast<std::size_t>(n) * sizeof(double)) == 0;
    }

    static int eval_cb(const double* u, int32_t n_in, double* y, int32_t n_out, void* user_data) {
        if (!user_data) return -1;
        const auto* self = static_cast<const MultiPointBladeCapsuleHolder*>(user_data);
        if (n_in != self->n_total || n_out != self->m_total) return -1;
        try {
            ThreadCache& tc = tls_cache();
            if (!matches(tc, self->uid, u, n_in)) {
                fill_blade_geom_from_u(self->base_geom, u, self->n_c, self->n_t, self->use_ctrl_r, tc.geom);
                self->unpack_conds(u, tc.conds);
                tc.results.resize(static_cast<std::size_t>(self->n_pts));
                std::atomic<bool> failed{false};
                #pragma omp parallel for schedule(static) if(self->n_pts > 1 && !omp_in_parallel())
                for (int32_t k = 0; k < self->n_pts; ++k) {
                    if (failed.load(std::memory_order_relaxed)) continue;
                    try {
                        BEMTSolver solver(tc.geom, self->cfgs[static_cast<std::size_t>(k)]);
                        tc.results[static_cast<std::size_t>(k)] = solver.solve(tc.conds[static_cast<std::size_t>(k)], false);
                    } catch (...) {
                        failed.store(true, std::memory_order_relaxed);
                    }
                }
                if (failed.load(std::memory_order_relaxed)) return -2;
                tc.uid = self->uid;
                tc.last_u.assign(u, u + n_in);
                tc.valid = true;
            }
            for (int32_t k = 0; k < self->n_pts; ++k) {
                write_8_outputs(tc.results[static_cast<std::size_t>(k)], y + 8 * k);
            }
            return 0;
        } catch (...) {
            return -2;
        }
    }

    static int jac_cb(const double* u, int32_t n_in, double* J_col_major, int32_t n_out, void* user_data) {
        if (!user_data) return -1;
        const auto* self = static_cast<const MultiPointBladeCapsuleHolder*>(user_data);
        if (n_in != self->n_total || n_out != self->m_total) return -1;
        try {
            ThreadCache& tc = tls_cache();
            if (!matches(tc, self->uid, u, n_in)) {
                fill_blade_geom_from_u(self->base_geom, u, self->n_c, self->n_t, self->use_ctrl_r, tc.geom);
                self->unpack_conds(u, tc.conds);
                tc.results.resize(static_cast<std::size_t>(self->n_pts));
                std::atomic<bool> failed{false};
                #pragma omp parallel for schedule(static) if(self->n_pts > 1 && !omp_in_parallel())
                for (int32_t k = 0; k < self->n_pts; ++k) {
                    if (failed.load(std::memory_order_relaxed)) continue;
                    try {
                        BEMTSolver solver(tc.geom, self->cfgs[static_cast<std::size_t>(k)]);
                        tc.results[static_cast<std::size_t>(k)] = solver.solve(tc.conds[static_cast<std::size_t>(k)], true);
                    } catch (...) {
                        failed.store(true, std::memory_order_relaxed);
                    }
                }
                if (failed.load(std::memory_order_relaxed)) return -2;
                tc.uid = self->uid;
                tc.last_u.assign(u, u + n_in);
                tc.valid = true;
            } else {
                std::atomic<bool> failed{false};
                #pragma omp parallel for schedule(static) if(self->n_pts > 1 && !omp_in_parallel())
                for (int32_t k = 0; k < self->n_pts; ++k) {
                    if (failed.load(std::memory_order_relaxed)) continue;
                    try {
                        if (!tc.results[static_cast<std::size_t>(k)].sensitivity.valid) {
                            BEMTSolver solver(tc.geom, self->cfgs[static_cast<std::size_t>(k)]);
                            compute_ift_sensitivities(solver, tc.conds[static_cast<std::size_t>(k)], tc.results[static_cast<std::size_t>(k)]);
                        }
                    } catch (...) {
                        failed.store(true, std::memory_order_relaxed);
                    }
                }
                if (failed.load(std::memory_order_relaxed)) return -2;
            }

            Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> J(
                J_col_major, self->m_total, self->n_total);
            J.setZero();
            for (int32_t k = 0; k < self->n_pts; ++k) {
                const BEMTSensitivity& s = tc.results[static_cast<std::size_t>(k)].sensitivity;
                write_blade_jacobian_block(
                    s, self->n_c, self->n_t, self->use_ctrl_r, self->cond_offset + 7 * k, J, 8 * k);
            }
            return 0;
        } catch (...) {
            return -2;
        }
    }
};

// ============================================================================
// 4. Inner C++ Auto-Trim (T(pitch_0*, x) == T_req) Coupled Blade Design Capsule:
//    Inputs u: [chord_ctrl (n_c), twist_ctrl (n_t), (opt chord_ctrl_r, twist_ctrl_r),
//               omega, vx, vy, vz, pitch_1c, pitch_1s]  (no pitch_0!)
//    Outputs y (9): [thrust, torque, power, fx, fy, mx, my, root_flap_moment, pitch_0_trimmed]
// ============================================================================
struct AutoTrimBladeCapsuleHolder {
    uint64_t uid;
    RotorGeometry base_geom;
    SolverConfig cfg;
    OperatingCondition base_cond;
    double target_thrust;
    double pitch_lb;
    double pitch_ub;
    bool use_ctrl_r{false};
    int32_t n_c{0};
    int32_t n_t{0};
    int32_t cond_offset{0};
    int32_t n_total{0};
    FastOptCBlackBox abi_desc{};

    struct ThreadCache {
        uint64_t uid{0};
        std::vector<double> last_u;
        bool valid{false};
        double last_pitch0{0.0};
        RotorGeometry geom;
        OperatingCondition cond;
        BEMTResult res;
    };

    static ThreadCache& tls_cache() {
        thread_local ThreadCache cache;
        return cache;
    }

    AutoTrimBladeCapsuleHolder(
        RotorGeometry g,
        SolverConfig sc,
        OperatingCondition bc,
        double t_req,
        double p_lb = -0.35,
        double p_ub = 0.65,
        bool ctrl_r = false)
        : uid(next_holder_uid()),
          base_geom(std::move(g)),
          cfg(sc),
          base_cond(bc),
          target_thrust(t_req),
          pitch_lb(p_lb),
          pitch_ub(p_ub),
          use_ctrl_r(ctrl_r) {
        base_geom.validate_and_finalize();
        base_geom.section_airfoils.clear();
        base_geom.section_r_norm = ArrayXd();

        n_c = static_cast<int32_t>(base_geom.chord_ctrl.size());
        n_t = static_cast<int32_t>(base_geom.twist_ctrl.size());
        cond_offset = use_ctrl_r ? (2 * n_c + 2 * n_t) : (n_c + n_t);
        n_total = cond_offset + 6; // [omega, vx, vy, vz, pitch_1c, pitch_1s]

        abi_desc.abi_version = FASTOPT_BEMT_C_ABI_VERSION;
        abi_desc.n_in = n_total;
        abi_desc.m_out = 9;
        abi_desc.is_thread_safe = 1;
        abi_desc.user_data = this;
        abi_desc.eval = &AutoTrimBladeCapsuleHolder::eval_cb;
        abi_desc.jac = &AutoTrimBladeCapsuleHolder::jac_cb;
        abi_desc.hvp = nullptr;
        abi_desc.eval_batch = nullptr;
        abi_desc.destroy = nullptr;
    }

    void solve_inner_trim(const double* u, ThreadCache& tc, bool need_grad) const {
        fill_blade_geom_from_u(base_geom, u, n_c, n_t, use_ctrl_r, tc.geom);
        const double* u_cond = u + cond_offset;
        tc.cond = base_cond;
        tc.cond.omega = u_cond[0];
        tc.cond.vx = u_cond[1];
        tc.cond.vy = u_cond[2];
        tc.cond.vz = u_cond[3];
        tc.cond.pitch_1c = u_cond[4];
        tc.cond.pitch_1s = u_cond[5];

        double p0 = (tc.uid == uid) ? tc.last_pitch0 : base_cond.pitch_0;
        p0 = std::clamp(p0, pitch_lb, pitch_ub);

        BEMTSolver solver(tc.geom, cfg);
        const double t_tol = 1e-10 * std::max(1.0, std::abs(target_thrust));
        BEMTResult r;

        bool needs_resolve = false;
        for (int it = 0; it < 15; ++it) {
            tc.cond.pitch_0 = p0;
            r = solver.solve(tc.cond, true);
            needs_resolve = false;
            const double err = target_thrust - r.thrust;
            if (std::abs(err) <= t_tol) {
                break;
            }
            const double dT_dp = r.sensitivity.dForces_dCond(0, 1);
            double p_next = p0;
            if (std::abs(dT_dp) > 1e-3) {
                double dp = std::clamp(err / dT_dp, -0.05, 0.05);
                p_next = std::clamp(p0 + dp, pitch_lb, pitch_ub);
            } else {
                p_next = std::clamp(p0 + (err > 0 ? 0.02 : -0.02), pitch_lb, pitch_ub);
            }
            if (std::abs(p_next - p0) < 1e-12) break;
            p0 = p_next;
            needs_resolve = true;
        }
        tc.cond.pitch_0 = p0;
        if (needs_resolve) {
            r = solver.solve(tc.cond, need_grad);
        } else if (need_grad && !r.sensitivity.valid) {
            compute_ift_sensitivities(solver, tc.cond, r);
        }
        tc.res = std::move(r);
        tc.last_pitch0 = p0;
        tc.uid = uid;
    }

    static bool matches(const ThreadCache& tc, uint64_t u_id, const double* u, int32_t n) {
        if (!tc.valid || tc.uid != u_id || static_cast<int32_t>(tc.last_u.size()) != n) return false;
        return std::memcmp(tc.last_u.data(), u, static_cast<std::size_t>(n) * sizeof(double)) == 0;
    }

    static int eval_cb(const double* u, int32_t n_in, double* y, int32_t n_out, void* user_data) {
        if (!user_data || n_out != 9) return -1;
        const auto* self = static_cast<const AutoTrimBladeCapsuleHolder*>(user_data);
        if (n_in != self->n_total) return -1;
        try {
            ThreadCache& tc = tls_cache();
            if (!matches(tc, self->uid, u, n_in)) {
                self->solve_inner_trim(u, tc, false);
                tc.last_u.assign(u, u + n_in);
                tc.valid = true;
            }
            write_8_outputs(tc.res, y);
            y[8] = tc.cond.pitch_0;
            return 0;
        } catch (...) {
            return -2;
        }
    }

    static int jac_cb(const double* u, int32_t n_in, double* J_col_major, int32_t n_out, void* user_data) {
        if (!user_data || n_out != 9) return -1;
        const auto* self = static_cast<const AutoTrimBladeCapsuleHolder*>(user_data);
        if (n_in != self->n_total) return -1;
        try {
            ThreadCache& tc = tls_cache();
            if (!matches(tc, self->uid, u, n_in)) {
                self->solve_inner_trim(u, tc, true);
                tc.last_u.assign(u, u + n_in);
                tc.valid = true;
            } else if (!tc.res.sensitivity.valid) {
                BEMTSolver solver(tc.geom, self->cfg);
                compute_ift_sensitivities(solver, tc.cond, tc.res);
            }

            // Build full un-trimmed Jacobian J_full (8 x (cond_offset + 7)) then apply IFT elimination of pitch_0
            const BEMTSensitivity& s = tc.res.sensitivity;
            const int32_t n_full = self->cond_offset + 7;
            Eigen::MatrixXd J_full = Eigen::MatrixXd::Zero(8, n_full);
            write_blade_jacobian_block(s, self->n_c, self->n_t, self->use_ctrl_r, self->cond_offset, J_full, 0);

            const int32_t p0_col = self->cond_offset + 1;
            const double dT_dp0 = J_full(0, p0_col);
            const double t_tol_jac = 1e-6 * std::max(1.0, std::abs(self->target_thrust));
            const bool bound_clamped =
                (std::abs(self->target_thrust - tc.res.thrust) > t_tol_jac) &&
                ((tc.cond.pitch_0 <= self->pitch_lb + 1e-12) || (tc.cond.pitch_0 >= self->pitch_ub - 1e-12));
            const double inv_dT_dp0 = (!bound_clamped && std::abs(dT_dp0) > 1e-9) ? (-1.0 / dT_dp0) : 0.0;
            const Eigen::VectorXd dy_dp0 = J_full.col(p0_col);

            Eigen::Map<Eigen::Matrix<double, 9, Eigen::Dynamic, Eigen::ColMajor>> J_out(J_col_major, 9, self->n_total);
            for (int32_t j = 0; j < self->n_total; ++j) {
                const int32_t src_col = (j <= self->cond_offset) ? j : (j + 1); // skip pitch_0 column
                const double dp0_dx = J_full(0, src_col) * inv_dT_dp0;
                J_out.block(0, j, 8, 1) = J_full.col(src_col) + dy_dp0 * dp0_dx;
                J_out(8, j) = dp0_dx;
            }
            return 0;
        } catch (...) {
            return -2;
        }
    }
};

} // namespace fastopt_bridge
} // namespace bemt

#endif // FAST_BEMT_FASTOPT_C_ABI_HPP
