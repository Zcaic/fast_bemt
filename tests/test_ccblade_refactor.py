"""
Python-side verification suite for the Ning (2021) / CCBlade.jl BEMT refactor.

Verifies:
1. All 6 operating regimes (exact Vx=0 hover with PrandtlTipHub and
   JohnsonSissingh, 400 km/h axial cruise, forward Pitt-Peters oblique wake,
   wind turbine mode, and exact Vy=0 parked rotor).
2. Analytical IFT sensitivities vs. central finite differences (< 1e-4 rel err).
3. Newly exposed Python bindings (TipLossModel, BEMTResult.a / ap / g_loss,
   and fastopt blade-design capsule creation).
"""

from __future__ import annotations

import math
import numpy as np

import fast_bemt as fb


def clone_cond(cond: fb.OperatingCondition, **overrides: float) -> fb.OperatingCondition:
    """Clone an OperatingCondition instance with optional field overrides."""
    kwargs = dict(
        vx=cond.vx,
        vy=cond.vy,
        vz=cond.vz,
        omega=cond.omega,
        pitch_0=cond.pitch_0,
        pitch_1c=cond.pitch_1c,
        pitch_1s=cond.pitch_1s,
        rho=cond.rho,
        mu=cond.mu,
        a_sound=cond.a_sound,
    )
    kwargs.update(overrides)
    return fb.OperatingCondition(**kwargs)


def build_analytic_airfoil() -> fb.Airfoil3D:
    """Build a smooth NACA-like 3D airfoil polar matching the C++ reference test."""
    ag = np.deg2rad(np.arange(-20.0, 21.0, 1.0, dtype=np.float64))
    rg = np.array([1e5, 5e6], dtype=np.float64)
    mg = np.array([0.0, 0.8], dtype=np.float64)

    cl_1d = 2.0 * math.pi * np.sin(ag + np.deg2rad(2.0)) * np.exp(-0.5 * (ag / 0.35) ** 4)
    cd_1d = 0.010 + 0.025 * ag**2 + 0.5 * (np.sin(ag) ** 2) * (1.0 - np.exp(-((ag / 0.30) ** 4)))

    cl_3d = np.broadcast_to(cl_1d[:, None, None], (ag.size, rg.size, mg.size)).copy()
    cd_3d = np.broadcast_to(cd_1d[:, None, None], (ag.size, rg.size, mg.size)).copy()

    return fb.create_3d_airfoil(
        alpha_deg_or_rad=ag,
        re_grid=rg,
        ma_grid=mg,
        cl_3d=cl_3d,
        cd_3d=cd_3d,
        degrees=False,
    )


def make_geom(
    af: fb.Airfoil3D,
    ctrl_r: np.ndarray,
    c_ctrl: np.ndarray,
    tw_ctrl: np.ndarray,
) -> fb.RotorGeometry:
    """Construct a 3-blade R=2.1 m tiltrotor geometry with cubic B-spline planform."""
    g = fb.RotorGeometry()
    g.num_blades = 3
    g.radius = 2.1
    g.hub_radius = 0.21
    g.n_radial = 20
    g.spin_dir = 1
    g.chord_curve = fb.BSplineCurve(ctrl_r, c_ctrl, 3)
    g.twist_curve = fb.BSplineCurve(ctrl_r, tw_ctrl, 3)
    g.section_r_norm = np.array([0.10, 1.00], dtype=np.float64)
    g.section_airfoils = [af, af]
    g.validate_and_finalize()
    return g


def check_fd(
    label: str,
    af: fb.Airfoil3D,
    ctrl_r: np.ndarray,
    c_ctrl: np.ndarray,
    tw_ctrl: np.ndarray,
    cond: fb.OperatingCondition,
    cfg: fb.SolverConfig,
    eps: float = 1e-6,
) -> fb.BEMTResult:
    """Run BEMT solve with IFT gradients and verify against central finite differences."""
    g0 = make_geom(af, ctrl_r, c_ctrl, tw_ctrl)
    s0 = fb.BEMTSolver(g0, cfg)
    r0 = s0.solve(cond, compute_gradients=True)
    assert r0.converged, f"[{label}] solver did not converge"
    assert r0.sensitivity.valid, f"[{label}] sensitivity struct marked invalid"

    # Verify newly exposed induction and tip-loss factor fields
    expected_shape = (g0.n_radial, cfg.n_azimuth)
    assert np.asarray(r0.a).shape == expected_shape
    assert np.asarray(r0.ap).shape == expected_shape
    assert np.asarray(r0.g_loss).shape == expected_shape
    assert np.all(np.isfinite(r0.a))
    assert np.all(np.isfinite(r0.ap))
    assert np.all(np.isfinite(r0.g_loss))

    max_rel_err = 0.0

    # 1. Check dT/dchord_ctrl and dQ/dchord_ctrl
    dT_dc = np.asarray(r0.sensitivity.dT_dchord_ctrl)
    dQ_dc = np.asarray(r0.sensitivity.dQ_dchord_ctrl)
    for k in range(c_ctrl.size):
        cp = c_ctrl.copy()
        cm = c_ctrl.copy()
        cp[k] += eps
        cm[k] -= eps
        rp = fb.BEMTSolver(make_geom(af, ctrl_r, cp, tw_ctrl), cfg).solve(cond, False)
        rm = fb.BEMTSolver(make_geom(af, ctrl_r, cm, tw_ctrl), cfg).solve(cond, False)
        fd_T = (rp.thrust - rm.thrust) / (2.0 * eps)
        fd_Q = (rp.torque - rm.torque) / (2.0 * eps)
        err_T = abs(fd_T - dT_dc[k]) / max(abs(fd_T), 1.0)
        err_Q = abs(fd_Q - dQ_dc[k]) / max(abs(fd_Q), 1.0)
        max_rel_err = max(max_rel_err, err_T, err_Q)

    # 2. Check dT/dtwist_ctrl
    dT_dt = np.asarray(r0.sensitivity.dT_dtwist_ctrl)
    for k in range(tw_ctrl.size):
        tp = tw_ctrl.copy()
        tm = tw_ctrl.copy()
        tp[k] += eps
        tm[k] -= eps
        rp = fb.BEMTSolver(make_geom(af, ctrl_r, c_ctrl, tp), cfg).solve(cond, False)
        rm = fb.BEMTSolver(make_geom(af, ctrl_r, c_ctrl, tm), cfg).solve(cond, False)
        fd_T = (rp.thrust - rm.thrust) / (2.0 * eps)
        err_T = abs(fd_T - dT_dt[k]) / max(abs(fd_T), 1.0)
        max_rel_err = max(max_rel_err, err_T)

    # 3. Check dT/domega, dT/dpitch_0, and dT/dvz
    dF_dCond = np.asarray(r0.sensitivity.dForces_dCond)

    def check_cond_col(col: int, attr: str) -> None:
        nonlocal max_rel_err
        val0 = float(getattr(cond, attr))
        cp = clone_cond(cond, **{attr: val0 + eps})
        cm = clone_cond(cond, **{attr: val0 - eps})
        rp = s0.solve(cp, False)
        rm = s0.solve(cm, False)
        fd_T = (rp.thrust - rm.thrust) / (2.0 * eps)
        ad_T = dF_dCond[0, col]
        err = abs(fd_T - ad_T) / max(abs(fd_T), 1.0)
        max_rel_err = max(max_rel_err, err)

    check_cond_col(0, "omega")
    check_cond_col(1, "pitch_0")
    if abs(cond.vz) > 1e-3:
        check_cond_col(4, "vz")

    print(
        f"[{label}] converged={int(r0.converged)} | "
        f"T={r0.thrust:.2f} N, P={r0.power / 1e3:.2f} kW, FM={r0.fm:.4f} | "
        f"max_FD_rel_err={max_rel_err:.2e}"
    )
    assert max_rel_err < 1e-4, f"[{label}] FD gradient mismatch: {max_rel_err:.2e}"
    return r0


def main() -> None:
    af = build_analytic_airfoil()
    ctrl_r = np.array([0.10, 0.30, 0.60, 0.85, 1.00], dtype=np.float64)
    c_ctrl = np.array([0.32, 0.28, 0.25, 0.20, 0.15], dtype=np.float64)
    tw_ctrl = np.deg2rad(np.array([24.0, 16.0, 9.0, 4.0, 0.0], dtype=np.float64))

    # Case 1: Exact Zero-Inflow Hover (Vx == 0, Prandtl Tip+Hub)
    cfg_ax = fb.SolverConfig(
        n_azimuth=1,
        wake_model=fb.WakeModel.GlauertAnnulus,
        tip_loss_model=fb.TipLossModel.PrandtlTipHub,
        enable_stall_delay=False,
    )
    hov = fb.OperatingCondition(omega=110.0, pitch_0=math.radians(8.0), vz=0.0)
    check_fd("Hover Vx=0 (PrandtlTipHub) ", af, ctrl_r, c_ctrl, tw_ctrl, hov, cfg_ax)

    # Case 2: Hover with Johnson/Sissingh tip-cutoff (Ning Sec. 7.1 Eq. 75)
    cfg_js = fb.SolverConfig(
        n_azimuth=1,
        wake_model=fb.WakeModel.GlauertAnnulus,
        tip_loss_model=fb.TipLossModel.JohnsonSissingh,
        enable_stall_delay=False,
    )
    check_fd("Hover Vx=0 (JohnsonSissingh)", af, ctrl_r, c_ctrl, tw_ctrl, hov, cfg_js)

    # Case 3: Axial Cruise (400 km/h)
    cru = fb.OperatingCondition(
        omega=55.0,
        pitch_0=math.radians(48.0),
        vz=400.0 / 3.6,
        rho=0.777,
        mu=1.64477e-5,
        a_sound=322.573,
    )
    check_fd("Cruise 400km/h (Standard)  ", af, ctrl_r, c_ctrl, tw_ctrl, cru, cfg_ax)

    # Case 4: Forward Skewed Flight with Pitt-Peters (n_azimuth = 12)
    cfg_pp = fb.SolverConfig(
        n_azimuth=12,
        wake_model=fb.WakeModel.GlauertPittPeters,
        tip_loss_model=fb.TipLossModel.PrandtlTipHub,
        enable_stall_delay=False,
    )
    fwd = fb.OperatingCondition(omega=110.0, pitch_0=math.radians(8.0), vx=30.0, vz=5.0)
    check_fd("Forward Pitt-Peters n=12   ", af, ctrl_r, c_ctrl, tw_ctrl, fwd, cfg_pp)

    # Case 5: Wind Turbine Mode (turbine_mode = True)
    cfg_turb = fb.SolverConfig(
        n_azimuth=1,
        wake_model=fb.WakeModel.GlauertAnnulus,
        tip_loss_model=fb.TipLossModel.PrandtlTipHub,
        enable_stall_delay=False,
        turbine_mode=True,
    )
    wt = fb.OperatingCondition(omega=12.0, pitch_0=math.radians(-2.0), vz=10.0)
    r_wt = fb.BEMTSolver(make_geom(af, ctrl_r, c_ctrl, tw_ctrl), cfg_turb).solve(wt, True)
    assert r_wt.converged and r_wt.thrust > 0.0
    print(
        f"[Wind Turbine Mode          ] converged={int(r_wt.converged)} | "
        f"Drag(T)={r_wt.thrust:.2f} N, P_extract={r_wt.power / 1e3:.2f} kW"
    )

    # Case 6: Exact Parked Rotor (Vy == 0, omega = 0)
    parked = fb.OperatingCondition(omega=0.0, pitch_0=math.radians(15.0), vz=20.0)
    r_pk = fb.BEMTSolver(make_geom(af, ctrl_r, c_ctrl, tw_ctrl), cfg_ax).solve(parked, False)
    assert r_pk.converged
    print(
        f"[Parked Rotor Vy=0          ] converged={int(r_pk.converged)} | "
        f"T={r_pk.thrust:.2f} N, Q={r_pk.torque:.2f} N*m"
    )

    # Case 7: Smoke-check fastopt C-ABI capsule creation from Python
    g0 = make_geom(af, ctrl_r, c_ctrl, tw_ctrl)
    cap = fb.create_blade_design_capsule(base_geom=g0, cfg=cfg_ax, base_cond=hov)
    assert cap is not None
    print("[fastopt C-ABI Capsule      ] create_blade_design_capsule OK")

    print("[test_ccblade_refactor.py] ALL 6 REGIMES + IFT GRADIENT + CAPSULE CHECKS PASSED!")


if __name__ == "__main__":
    main()
