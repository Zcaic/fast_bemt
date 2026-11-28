"""
Caradonna & Tung (1981, NASA TM-81232) Hovering Model Rotor Benchmark for fast_bemt.

Geometry (NASA TM-81232):
  - B = 2 untwisted, untapered rectangular blades, NACA 0012 profile
  - R = 1.143 m (45.0 in), c = 0.1905 m (7.5 in), AR = 6.0, R_hub = 0.12 R

Experimental reference data (NASA TM-81232 Figs. 3-5):
  - Collective pitch sweep at 1250 RPM (M_tip = 0.439, Re_tip = 1.92e6):
      theta_0 = 5 deg  -> CT = 0.00213
      theta_0 = 8 deg  -> CT = 0.00459
      theta_0 = 12 deg -> CT = 0.00796
  - Tip-Mach sweep at theta_0 = 8 deg:
      1250 RPM (M_tip = 0.439) -> CT = 0.00459
      1750 RPM (M_tip = 0.612) -> CT = 0.00455
      2250 RPM (M_tip = 0.794) -> CT = 0.00462
      2500 RPM (M_tip = 0.877) -> CT = 0.00473

Compares TipLossModel.PrandtlTipHub vs TipLossModel.JohnsonSissingh vs NoTipLoss
using fast_bemt's native C++ NeuralFoilModel (AeroSandbox 1:1 compressibility & 360-deg
post-processing), and verifies analytical IFT gradients against central finite differences.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

import aerosandbox as asb
import neuralfoil as nf
import python.fast_bemt as fb


# NASA TM-81232 experimental thrust coefficients (US helicopter convention: T / (rho A V_tip^2))
CT_EXP_COLLECTIVE = {
    5.0: 0.00213,
    8.0: 0.00459,
    12.0: 0.00796,
}

CT_EXP_MACH_8DEG = [
    (1250.0, 0.439, 0.00459),
    (1750.0, 0.612, 0.00455),
    (2250.0, 0.794, 0.00462),
    (2500.0, 0.877, 0.00473),
]

RADIAL_STATIONS = np.array([0.50, 0.68, 0.80, 0.89, 0.96], dtype=np.float64)


def load_cpp_neuralfoil_model(model_size: str = "large", use_float32: bool = False) -> fb.NeuralFoilModel:
    """Load official NeuralFoil nn-*.npz weights directly into fast_bemt.NeuralFoilModel."""
    weights_dir = Path(nf.__file__).parent / "nn_weights_and_biases"
    nn_npz = np.load(weights_dir / f"nn-{model_size}.npz")
    dist_npz = np.load(weights_dir / "scaled_input_distribution.npz")

    layer_indices = sorted({int(k.split(".")[1]) for k in nn_npz.files})
    weights = [np.ascontiguousarray(nn_npz[f"net.{i}.weight"], dtype=np.float64) for i in layer_indices]
    biases = [np.ascontiguousarray(nn_npz[f"net.{i}.bias"], dtype=np.float64) for i in layer_indices]

    return fb.NeuralFoilModel(
        weights=weights,
        biases=biases,
        use_float32=use_float32,
        slice_aero_outputs=True,
        mean_inputs_scaled=np.ascontiguousarray(dist_npz["mean_inputs_scaled"], dtype=np.float64),
        inv_cov_inputs_scaled=np.ascontiguousarray(dist_npz["inv_cov_inputs_scaled"], dtype=np.float64),
    )


def build_ct_geometry(
    nf_model: fb.NeuralFoilModel,
    n_radial: int = 50,
    enable_compressibility: bool = True,
) -> fb.RotorGeometry:
    """Build Caradonna-Tung 2-bladed untwisted NACA 0012 RotorGeometry."""
    R = 1.143
    R_hub = 0.12 * R
    c = 0.1905

    kaf = asb.KulfanAirfoil("naca0012")
    af_naca0012 = fb.Airfoil3D.from_neuralfoil(
        model=nf_model,
        upper_weights=np.asarray(kaf.upper_weights, dtype=np.float64),
        lower_weights=np.asarray(kaf.lower_weights, dtype=np.float64),
        leading_edge_weight=float(kaf.leading_edge_weight),
        te_thickness=float(kaf.TE_thickness),
        n_crit=9.0,
        xtr_upper=1.0,
        xtr_lower=1.0,
        aspect_ratio=6.0,
        enable_extrapolation=True,
        enable_compressibility=enable_compressibility,
    )

    r_ctrl = np.array([R_hub / R, 1.0], dtype=np.float64)
    return fb.RotorGeometry(
        num_blades=2,
        radius=R,
        hub_radius=R_hub,
        n_radial=n_radial,
        chord_curve=fb.BSplineCurve(r_ctrl, np.array([c, c], dtype=np.float64), 1),
        twist_curve=fb.BSplineCurve(r_ctrl, np.array([0.0, 0.0], dtype=np.float64), 1),
        section_r_norm=np.array([0.5], dtype=np.float64),
        airfoils=[af_naca0012],
    )


def run_benchmark(model_size: str = "large", save_plot: bool = True, show_plot: bool = False) -> None:
    nf_model = load_cpp_neuralfoil_model(model_size=model_size, use_float32=False)
    geom = build_ct_geometry(nf_model, n_radial=50, enable_compressibility=True)
    R = geom.radius
    r_norm = np.asarray(geom.r, dtype=np.float64) / R

    modes = [
        ("PrandtlTipHub (Ning 2021)", True, fb.TipLossModel.PrandtlTipHub, "#1f77b4", "-"),
        ("JohnsonSissingh (B_eff)", True, fb.TipLossModel.JohnsonSissingh, "#d62728", "--"),
        ("No Tip Loss (F = 1)", False, fb.TipLossModel.NoTipLoss, "#7f7f7f", ":"),
    ]

    print("=" * 102)
    print("  Caradonna & Tung (1981, NASA TM-81232) Hover Validation (Native C++ NeuralFoil + Compressibility)")
    print("=" * 102)

    # 1. Collective pitch sweep at 1250 RPM (M_tip = 0.439)
    pitch_sweep = np.linspace(3.0, 13.0, 21)
    coll_results = {}
    cl_profiles = {}

    for label, use_tl, tl_model, color, ls in modes:
        cfg = fb.SolverConfig(
            n_azimuth=1,
            wake_model=fb.WakeModel.GlauertPittPeters,
            enable_tip_loss=use_tl,
            tip_loss_model=tl_model,
            enable_stall_delay=False,
            enable_mach_correction=False,  # Handled natively inside NeuralFoil Airfoil3D
            enable_tangential_induction=True,
        )
        solver = fb.BEMTSolver(geom, cfg)
        omega = 1250.0 * 2.0 * np.pi / 60.0
        a_sound = (omega * R) / 0.439

        print(f"\n--- [1250 RPM, M_tip=0.439] {label} ---")
        print(
            f"{'theta_0':>7s} | {'CT_exp':>8s} | {'CT_bemt':>8s} | {'Err(%)':>7s} | "
            f"{'CP':>9s} | {'FM':>6s} | "
            + " ".join(f"Cl@{s:.2f}" for s in RADIAL_STATIONS)
        )
        cl_profiles[label] = {}
        for th_deg, ct_exp in CT_EXP_COLLECTIVE.items():
            cond = fb.OperatingCondition(omega=omega, pitch_0=np.deg2rad(th_deg), vz=0.0, rho=1.225, a_sound=a_sound)
            res = solver.solve(cond, False)
            assert res.converged, f"Failed to converge at theta_0={th_deg} deg"
            err_pct = 100.0 * (res.ct - ct_exp) / ct_exp
            cl_r = np.asarray(res.cl, dtype=np.float64)[:, 0]
            cl_profiles[label][th_deg] = cl_r
            cl_st = [float(np.interp(s, r_norm, cl_r)) for s in RADIAL_STATIONS]
            print(
                f"{th_deg:7.1f} | {ct_exp:8.5f} | {res.ct:8.5f} | {err_pct:+7.2f} | "
                f"{res.cp:9.6f} | {res.fm:6.4f} | "
                + " ".join(f"{v:7.4f}" for v in cl_st)
            )

        cts = []
        for th_deg in pitch_sweep:
            cond = fb.OperatingCondition(omega=omega, pitch_0=np.deg2rad(th_deg), vz=0.0, rho=1.225, a_sound=a_sound)
            cts.append(solver.solve(cond, False).ct)
        coll_results[label] = (np.array(cts), color, ls)

    # 2. Tip-Mach sweep at theta_0 = 8 deg (1250..2500 RPM, M_tip = 0.439..0.877)
    print("\n--- [Tip-Mach Sweep at theta_0 = 8 deg] PrandtlTipHub vs JohnsonSissingh ---")
    print(
        f"{'RPM':>6s} | {'M_tip':>6s} | {'CT_exp':>8s} | "
        f"{'CT(Prandtl)':>11s} | {'Err(%)':>7s} | {'CT(Johnson)':>11s} | {'Err(%)':>7s}"
    )
    solver_pr = fb.BEMTSolver(
        geom,
        fb.SolverConfig(
            n_azimuth=1,
            enable_tip_loss=True,
            tip_loss_model=fb.TipLossModel.PrandtlTipHub,
            enable_stall_delay=False,
            enable_mach_correction=False,
        ),
    )
    solver_js = fb.BEMTSolver(
        geom,
        fb.SolverConfig(
            n_azimuth=1,
            enable_tip_loss=True,
            tip_loss_model=fb.TipLossModel.JohnsonSissingh,
            enable_stall_delay=False,
            enable_mach_correction=False,
        ),
    )
    mach_ct_pr, mach_ct_js = [], []
    for rpm, m_tip, ct_exp in CT_EXP_MACH_8DEG:
        omega = rpm * 2.0 * np.pi / 60.0
        a_sound = (omega * R) / m_tip
        cond = fb.OperatingCondition(omega=omega, pitch_0=np.deg2rad(8.0), vz=0.0, rho=1.225, a_sound=a_sound)
        r_pr = solver_pr.solve(cond, False)
        r_js = solver_js.solve(cond, False)
        mach_ct_pr.append(r_pr.ct)
        mach_ct_js.append(r_js.ct)
        print(
            f"{rpm:6.0f} | {m_tip:6.3f} | {ct_exp:8.5f} | "
            f"{r_pr.ct:11.5f} | {100.0*(r_pr.ct-ct_exp)/ct_exp:+7.2f} | "
            f"{r_js.ct:11.5f} | {100.0*(r_js.ct-ct_exp)/ct_exp:+7.2f}"
        )

    # 3. IFT analytical gradient check at 1250 RPM, 8 deg
    omega_1250 = 1250.0 * 2.0 * np.pi / 60.0
    a_1250 = (omega_1250 * R) / 0.439
    cond0 = fb.OperatingCondition(omega=omega_1250, pitch_0=np.deg2rad(8.0), vz=0.0, rho=1.225, a_sound=a_1250)
    res0 = solver_pr.solve(cond0, True)
    eps = 1e-6
    cond_p = fb.OperatingCondition(omega=omega_1250, pitch_0=np.deg2rad(8.0) + eps, vz=0.0, rho=1.225, a_sound=a_1250)
    cond_m = fb.OperatingCondition(omega=omega_1250, pitch_0=np.deg2rad(8.0) - eps, vz=0.0, rho=1.225, a_sound=a_1250)
    fd_dT_dpitch = (solver_pr.solve(cond_p, False).thrust - solver_pr.solve(cond_m, False).thrust) / (2.0 * eps)
    ad_dT_dpitch = float(res0.sensitivity.dForces_dCond[0, 1])
    rel_err = abs(ad_dT_dpitch - fd_dT_dpitch) / max(1.0, abs(fd_dT_dpitch))
    print(f"\n[IFT Gradient Check @ 1250 RPM, 8 deg] dT/dpitch_0: AD={ad_dT_dpitch:.6e}, FD={fd_dT_dpitch:.6e}, rel_err={rel_err:.2e}")
    assert rel_err < 1e-6, f"IFT gradient mismatch: {rel_err}"

    if not save_plot and not show_plot:
        return

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    ax1, ax2, ax3 = axes

    # Panel 1: CT vs collective pitch (1250 RPM)
    for label, (cts, color, ls) in coll_results.items():
        ax1.plot(pitch_sweep, cts * 1e3, color=color, ls=ls, lw=2.0, label=label)
    ax1.scatter(
        list(CT_EXP_COLLECTIVE.keys()),
        [v * 1e3 for v in CT_EXP_COLLECTIVE.values()],
        color="k",
        marker="o",
        s=55,
        zorder=6,
        label="NASA TM-81232 Exp (1250 RPM)",
    )
    ax1.set_xlabel(r"Collective Pitch $\theta_0$ [deg]")
    ax1.set_ylabel(r"$C_T \times 10^3$")
    ax1.set_title(r"Caradonna-Tung $C_T$ vs $\theta_0$ ($M_{\mathrm{tip}}=0.439$)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.0, loc="upper left")

    # Panel 2: Tip-Mach sweep at theta_0 = 8 deg
    m_vals = [x[1] for x in CT_EXP_MACH_8DEG]
    ct_exp_m = [x[2] * 1e3 for x in CT_EXP_MACH_8DEG]
    ax2.plot(m_vals, [v * 1e3 for v in mach_ct_pr], "o-", color="#1f77b4", lw=1.8, label="PrandtlTipHub")
    ax2.plot(m_vals, [v * 1e3 for v in mach_ct_js], "s--", color="#d62728", lw=1.8, label="JohnsonSissingh")
    ax2.scatter(m_vals, ct_exp_m, color="k", marker="D", s=55, zorder=6, label="NASA TM-81232 Exp (8 deg)")
    ax2.set_xlabel(r"Tip Mach Number $M_{\mathrm{tip}}$")
    ax2.set_ylabel(r"$C_T \times 10^3$")
    ax2.set_title(r"Tip-Mach Sensitivity ($\theta_0 = 8^\circ$)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.0, loc="upper left")

    # Panel 3: Spanwise Cl(r/R) at 1250 RPM
    colors_th = {5.0: "#2ca02c", 8.0: "#1f77b4", 12.0: "#d62728"}
    for th_deg in [5.0, 8.0, 12.0]:
        c = colors_th[th_deg]
        ax3.plot(r_norm, cl_profiles["PrandtlTipHub (Ning 2021)"][th_deg], color=c, ls="-", lw=1.8, label=rf"Prandtl $\theta_0={th_deg:.0f}^\circ$")
        ax3.plot(r_norm, cl_profiles["JohnsonSissingh (B_eff)"][th_deg], color=c, ls="--", lw=1.5, alpha=0.85, label=rf"Johnson $\theta_0={th_deg:.0f}^\circ$")
    ax3.set_xlabel(r"Normalized Radius $r/R$")
    ax3.set_ylabel(r"Sectional Lift Coefficient $C_l$")
    ax3.set_title(r"Spanwise $C_l(r/R)$ Distribution (1250 RPM)")
    ax3.set_xlim(0.12, 1.0)
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=7.2, ncol=2, loc="upper left")

    fig.suptitle("fast_bemt (Refactored) Validation on Caradonna-Tung Hovering Rotor (NASA TM-81232)", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    if save_plot:
        out_path = Path("ct_hover_validation.png")
        plt.savefig(out_path, dpi=160)
        print(f"[Saved Caradonna-Tung validation plot to {out_path.resolve()}]")
    if show_plot:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Caradonna-Tung (NASA TM-81232) hover validation for fast_bemt")
    parser.add_argument("--model-size", default="large", help="NeuralFoil model size (default: large)")
    parser.add_argument("--no-plot", action="store_true", help="Disable saving plot")
    parser.add_argument("--show", action="store_true", help="Display plot interactively")
    args = parser.parse_args()
    run_benchmark(model_size=args.model_size, save_plot=not args.no_plot, show_plot=args.show)
