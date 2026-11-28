"""
Full-Scale XV-15 Tiltrotor Unified Validation & Ablation Study for Refactored fast_bemt.

Standalone script (no fastopt dependency): loads NeuralFoil nn-*.npz weights directly
into fast_bemt.NeuralFoilModel with AeroSandbox 1:1 compressibility and 360-deg
post-processing, and validates both:
  1. Hover Mode (M_tip = 0.69):
     - NASA Ames OARF Exp (Felker et al., NASA TM-86833; Harris NASA TM-2017-219486 Table 1)
     - CAMRAD II BEMT & Free Wake reference curves (Harris 2018 Table 1)
  2. Airplane (Cruise) Mode (M_tip = 0.54, mu_z = 0.337 & 0.70):
     - NASA CR-114363 Exp & SU2-URANS CFD (Icke et al., AIAA 2020-3140 Table 1)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
import numpy as np

import aerosandbox as asb
import neuralfoil as nf
import python.fast_bemt as fb


# =============================================================================
# 1. Exact XV-15 Full-Scale Reference Data
# =============================================================================
XV15_SIGMA_REF = 0.0891
XV15_CT_EXP = np.array([
    0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.010,
    0.011, 0.012, 0.013, 0.014, 0.015, 0.016,
], dtype=np.float64)

XV15_CP_OARF = np.array([
    0.0003106, 0.0003833, 0.0004657, 0.0005582, 0.0006614, 0.0007756, 0.0009005,
    0.0010359, 0.0011829, 0.0013457, 0.0015346, 0.0017686, 0.0020800,
], dtype=np.float64)

XV15_CP_CAMRAD_BEMT = np.array([
    0.0003211, 0.0003939, 0.0004792, 0.0005748, 0.0006794, 0.0007926, 0.0009151,
    0.0010484, 0.0011952, 0.0013595, 0.0015463, 0.0017626, 0.0020175,
], dtype=np.float64)

XV15_CP_CAMRAD_FW = np.array([
    0.0003290, 0.0003971, 0.0004756, 0.0005622, 0.0006575, 0.0007632, 0.0008824,
    0.0010183, 0.0011755, 0.0013600, 0.0015813, 0.0018535, 0.0021985,
], dtype=np.float64)

XV15_FM_OARF = (XV15_CT_EXP ** 1.5) / (np.sqrt(2.0) * XV15_CP_OARF)
XV15_FM_CAMRAD_BEMT = (XV15_CT_EXP ** 1.5) / (np.sqrt(2.0) * XV15_CP_CAMRAD_BEMT)
XV15_FM_CAMRAD_FW = (XV15_CT_EXP ** 1.5) / (np.sqrt(2.0) * XV15_CP_CAMRAD_FW)

XV15_CRUISE_REF_EXP = {"ct_sigma": 0.0372, "eta": 0.9319, "label": "NASA CR-114363 Exp (Table 1)"}
XV15_CRUISE_REF_CFD = {"ct_sigma": 0.0367, "eta": 0.8456, "label": "SU2-URANS CFD (Icke 2020)"}


# =============================================================================
# 2. Analytical NACA 64-Series Generator & Standalone NeuralFoil Loader
# =============================================================================
def _naca64_coords(cl_design: float, max_tc: float, a_mean: float = 0.8, n_half: int = 81) -> np.ndarray:
    """Generate Selig-ordered (TE -> upper -> LE -> lower -> TE) NACA 64-series coordinates."""
    x_ref = np.array([
        0.0000, 0.0050, 0.0075, 0.0125, 0.0250, 0.0500, 0.0750, 0.1000,
        0.1500, 0.2000, 0.2500, 0.3000, 0.3500, 0.4000, 0.4500, 0.5000,
        0.5500, 0.6000, 0.6500, 0.7000, 0.7500, 0.8000, 0.8500, 0.9000,
        0.9500, 1.0000,
    ], dtype=np.float64)
    yt_ref_10 = np.array([
        0.00000, 0.00820, 0.00989, 0.01250, 0.01719, 0.02401, 0.02930, 0.03370,
        0.04059, 0.04545, 0.04858, 0.05012, 0.05012, 0.04870, 0.04574, 0.04151,
        0.03651, 0.03109, 0.02549, 0.01993, 0.01463, 0.00980, 0.00563, 0.00241,
        0.00053, 0.00000,
    ], dtype=np.float64)

    beta = np.linspace(0.0, np.pi, n_half)
    x = 0.5 * (1.0 - np.cos(beta))

    yt_base = np.interp(np.sqrt(x), np.sqrt(x_ref), yt_ref_10)
    yt = yt_base * (max_tc / (2.0 * np.max(yt_base)))

    eps = 1e-12
    xc = np.clip(x, eps, 1.0 - eps)
    a = float(np.clip(a_mean, 0.1, 0.999))
    g = (-1.0 / (1.0 - a)) * (0.5 * (a ** 2) * (0.5 * np.log(a) - 0.25) + 0.25)
    h = (1.0 / (1.0 - a)) * (0.5 * ((1.0 - a) ** 2) * np.log(1.0 - a) - 0.25 * ((1.0 - a) ** 2)) + g

    term1 = 0.5 * ((a - xc) ** 2) * np.log(np.abs(a - xc) + eps)
    term2 = -0.5 * ((1.0 - xc) ** 2) * np.log(1.0 - xc)
    term3 = 0.25 * ((1.0 - xc) ** 2) - 0.25 * ((a - xc) ** 2)
    yc = (cl_design / (2.0 * np.pi * (a + 1.0))) * (
        (1.0 / (1.0 - a)) * (term1 + term2 + term3) - xc * np.log(xc) + g - h * xc
    )
    yc[0] = 0.0
    yc[-1] = 0.0

    dyc_dx = np.gradient(yc, x, edge_order=2)
    theta = np.arctan(dyc_dx)

    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    xs = np.concatenate([xu[::-1], xl[1:]])
    ys = np.concatenate([yu[::-1], yl[1:]])
    return np.column_stack([xs, ys])


def _load_xv15_kulfan_sections(af_dir: Path | None = None):
    """Build the 5 XV-15 NACA 64-series KulfanAirfoil objects."""
    specs = [
        ("naca64-935", 0.90, 0.35, 0.3),
        ("naca64-528", 0.50, 0.28, 0.8),
        ("naca64-118", 0.10, 0.18, 0.8),
        ("naca64-1512", 0.15, 0.12, 0.8),
        ("naca64-208", 0.20, 0.08, 0.3),
    ]
    kulfans = []
    for name, cli, tc, a_m in specs:
        dat_path = (af_dir / f"{name}.dat") if af_dir is not None else None
        if dat_path is not None and dat_path.exists():
            af = asb.Airfoil(coordinates=str(dat_path))
            src = f"file:{dat_path.name}"
        else:
            coords = _naca64_coords(cl_design=cli, max_tc=tc, a_mean=a_m)
            af = asb.Airfoil(name=name, coordinates=coords)
            src = f"analytical(CLi={cli}, t/c={tc:.2f})"
        kulfans.append(af.to_kulfan_airfoil())
        print(f"    Section {name:12s}: {src}")
    return kulfans


def _load_cpp_neuralfoil_model(model_size: str = "large", use_float32: bool = False) -> fb.NeuralFoilModel:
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


def _build_xv15_geometry(section_airfoils, n_radial: int = 36) -> fb.RotorGeometry:
    """Build full-scale XV-15 metal-blade RotorGeometry (NASA TM-86833)."""
    R = 3.81
    R_hub = 0.0848 * R
    B = 3

    r_c = np.array([0.0848, 0.25, 1.00], dtype=np.float64)
    c_root_cut = (18.2 + (14.0 - 18.2) * (0.0848 / 0.25)) * 0.0254
    c_ref = 14.0 * 0.0254
    c_vals = np.array([c_root_cut, c_ref, c_ref], dtype=np.float64)

    r_tw = np.array([0.0848, 0.25, 0.50, 0.75, 1.00], dtype=np.float64)
    tw_deg = np.array([32.30, 22.10, 9.35, 0.00, -8.40], dtype=np.float64)
    sec_r_norm = np.array([0.09, 0.17, 0.51, 0.80, 1.00], dtype=np.float64)

    return fb.RotorGeometry(
        num_blades=B,
        radius=R,
        hub_radius=R_hub,
        n_radial=n_radial,
        chord_curve=fb.BSplineCurve(r_c, c_vals, 1),
        twist_curve=fb.BSplineCurve(r_tw, np.deg2rad(tw_deg), 1),
        section_r_norm=sec_r_norm,
        airfoils=section_airfoils,
    )


def _get_ablation_cases():
    """Return 7 validation/ablation cases for the refactored fast_bemt solver."""
    return [
        (
            "Full (PrandtlTipHub, Free Tr)",
            dict(tip_loss=True, tl_model=fb.TipLossModel.PrandtlTipHub, stall_delay=True, comp=True, tang=True, xtr=1.0),
            "#1f77b4", "-",
        ),
        (
            "JohnsonSissingh Tip Loss",
            dict(tip_loss=True, tl_model=fb.TipLossModel.JohnsonSissingh, stall_delay=True, comp=True, tang=True, xtr=1.0),
            "#17becf", "-",
        ),
        (
            "No Tip Loss (F=1)",
            dict(tip_loss=False, tl_model=fb.TipLossModel.NoTipLoss, stall_delay=True, comp=True, tang=True, xtr=1.0),
            "#ff7f0e", "--",
        ),
        (
            "No Stall Delay (2D Polars)",
            dict(tip_loss=True, tl_model=fb.TipLossModel.PrandtlTipHub, stall_delay=False, comp=True, tang=True, xtr=1.0),
            "#2ca02c", "-.",
        ),
        (
            "No Compressibility (M=0)",
            dict(tip_loss=True, tl_model=fb.TipLossModel.PrandtlTipHub, stall_delay=True, comp=False, tang=True, xtr=1.0),
            "#d62728", ":",
        ),
        (
            "No Tangential Induction",
            dict(tip_loss=True, tl_model=fb.TipLossModel.PrandtlTipHub, stall_delay=True, comp=True, tang=False, xtr=1.0),
            "#9467bd", "--",
        ),
        (
            "Forced Turb (xtr=0.05, CFD)",
            dict(tip_loss=True, tl_model=fb.TipLossModel.PrandtlTipHub, stall_delay=True, comp=True, tang=True, xtr=0.05),
            "#8c564b", "-",
        ),
    ]


def _build_case_solver(kulfans, nf_model: fb.NeuralFoilModel, opts: dict, n_radial: int = 36):
    sec_afs = [
        fb.Airfoil3D.from_neuralfoil(
            model=nf_model,
            upper_weights=np.asarray(kaf.upper_weights, dtype=np.float64),
            lower_weights=np.asarray(kaf.lower_weights, dtype=np.float64),
            leading_edge_weight=float(kaf.leading_edge_weight),
            te_thickness=float(kaf.TE_thickness),
            n_crit=9.0,
            xtr_upper=opts["xtr"],
            xtr_lower=opts["xtr"],
            aspect_ratio=10.7,
            enable_extrapolation=True,
            enable_compressibility=opts["comp"],
        )
        for kaf in kulfans
    ]
    geom = _build_xv15_geometry(sec_afs, n_radial=n_radial)
    cfg = fb.SolverConfig(
        n_azimuth=1,
        wake_model=fb.WakeModel.GlauertPittPeters,
        enable_tip_loss=opts["tip_loss"],
        tip_loss_model=opts["tl_model"],
        enable_stall_delay=opts["stall_delay"],
        enable_mach_correction=False,  # Handled inside NeuralFoil Airfoil3D
        enable_tangential_induction=opts["tang"],
    )
    return geom, cfg


def _sweep_axial(geom: fb.RotorGeometry, cfg: fb.SolverConfig, pitch_deg_grid: np.ndarray, M_tip: float, mu_z: float):
    solver = fb.BEMTSolver(geom, cfg)
    a_sound = 340.29
    v_tip = M_tip * a_sound
    omega = v_tip / geom.radius
    vz = mu_z * v_tip

    ct_list, cp_list, fm_list, eta_list = [], [], [], []
    for p_deg in pitch_deg_grid:
        cond = fb.OperatingCondition(
            omega=omega,
            pitch_0=np.deg2rad(float(p_deg)),
            vz=vz,
            rho=1.225,
            mu=1.7894e-5,
            a_sound=a_sound,
        )
        res = solver.solve(cond, False)
        ct_list.append(res.ct)
        cp_list.append(res.cp)
        fm_list.append(res.fm)
        eta = (res.thrust * vz / res.power) if (res.power > 1e-9 and vz > 0.0) else np.nan
        eta_list.append(eta)

    return np.array(ct_list), np.array(cp_list), np.array(fm_list), np.array(eta_list)


def _interp_pre_stall(x: np.ndarray, y: np.ndarray, x_query):
    idx_max = int(np.argmax(x))
    x_sub = x[: idx_max + 1]
    y_sub = y[: idx_max + 1]
    order = np.argsort(x_sub)
    return np.interp(x_query, x_sub[order], y_sub[order], left=np.nan, right=np.nan)


def _ideal_axial_eta(ct, mu_z: float):
    return 2.0 / (1.0 + np.sqrt(1.0 + 2.0 * ct / (mu_z ** 2)))


# =============================================================================
# 3. Hover & Cruise Validation Runners
# =============================================================================
def run_xv15_validation(
    model_size: str = "large",
    af_dir: Path | None = None,
    save_plots: bool = True,
    show_plots: bool = False,
):
    print("=" * 100)
    print("  Full-Scale XV-15 Unified Validation (Refactored fast_bemt + Native AeroSandbox-Parity NeuralFoil)")
    print("=" * 100)
    t0 = time.perf_counter()

    kulfans = _load_xv15_kulfan_sections(af_dir)
    nf_model = _load_cpp_neuralfoil_model(model_size=model_size, use_float32=False)
    cases = _get_ablation_cases()
    case_solvers = [_build_case_solver(kulfans, nf_model, opts, n_radial=36) for _, opts, _, _ in cases]

    # --- Part 1: Hover Mode (M_tip = 0.69) ---
    print("\n--- [Part 1] XV-15 Hover Mode (M_tip = 0.69) ---")
    pitch_hover = np.linspace(1.0, 17.5, 67)
    mask_mid = (XV15_CT_EXP >= 0.008) & (XV15_CT_EXP <= 0.014)

    print(
        f"  {'Case':<32s} | {'Peak FM':>8s} | {'FM@0.011':>9s} | "
        f"{'dFM_mid':>9s} | {'RMSE_FM':>8s} | {'Max CT':>7s}"
    )
    print("  " + "-" * 88)
    print(f"  {'[Exp] NASA Ames OARF':<32s} | {np.max(XV15_FM_OARF):8.4f} | {XV15_FM_OARF[7]:9.4f} | {'0.0000':>9s} | {'0.0000':>8s} | {XV15_CT_EXP[-1]:7.4f}")
    print(
        f"  {'[Ref] CAMRAD II BEMT':<32s} | {np.max(XV15_FM_CAMRAD_BEMT):8.4f} | {XV15_FM_CAMRAD_BEMT[7]:9.4f} | "
        f"{np.mean(XV15_FM_CAMRAD_BEMT[mask_mid] - XV15_FM_OARF[mask_mid]):+9.4f} | "
        f"{np.sqrt(np.mean((XV15_FM_CAMRAD_BEMT - XV15_FM_OARF)**2)):8.4f} | {XV15_CT_EXP[-1]:7.4f}"
    )
    print(
        f"  {'[Ref] CAMRAD II Free Wake':<32s} | {np.max(XV15_FM_CAMRAD_FW):8.4f} | {XV15_FM_CAMRAD_FW[7]:9.4f} | "
        f"{np.mean(XV15_FM_CAMRAD_FW[mask_mid] - XV15_FM_OARF[mask_mid]):+9.4f} | "
        f"{np.sqrt(np.mean((XV15_FM_CAMRAD_FW - XV15_FM_OARF)**2)):8.4f} | {XV15_CT_EXP[-1]:7.4f}"
    )

    hover_store = []
    for (geom, cfg), (label, _, color, ls) in zip(case_solvers, cases):
        ct, cp, fm, _ = _sweep_axial(geom, cfg, pitch_hover, M_tip=0.69, mu_z=0.0)
        fm_interp = _interp_pre_stall(ct, fm, XV15_CT_EXP)
        valid = np.isfinite(fm_interp)
        rmse_fm = float(np.sqrt(np.mean((fm_interp[valid] - XV15_FM_OARF[valid]) ** 2)))
        m_mid = valid & mask_mid
        dfm_mid = float(np.mean(fm_interp[m_mid] - XV15_FM_OARF[m_mid]))
        print(
            f"  {label:<32s} | {np.nanmax(fm):8.4f} | {fm_interp[7]:9.4f} | "
            f"{dfm_mid:+9.4f} | {rmse_fm:8.4f} | {np.max(ct):7.4f}"
        )
        hover_store.append((label, ct, cp, fm, color, ls))

    # --- Part 2: Airplane (Cruise) Mode (M_tip = 0.54, mu_z = 0.337 & 0.70) ---
    print("\n--- [Part 2] XV-15 Airplane (Cruise) Mode (M_tip = 0.54) ---")
    mu_med, mu_hi = 0.337, 0.700
    pitch_med = np.unique(np.concatenate([np.linspace(19.0, 33.0, 29), np.array([26.0, 27.0, 28.0, 28.8])]))
    pitch_hi = np.linspace(41.0, 50.0, 37)
    ct_ref_med = XV15_CRUISE_REF_CFD["ct_sigma"] * XV15_SIGMA_REF
    ct_ref_hi = 0.030 * XV15_SIGMA_REF

    print(
        f"  {'Case':<32s} | {'Peak eta(0.337)':>15s} | {'eta@CT/s=0.037':>14s} | "
        f"{'vs SU2(0.8456)':>14s} | {'eta@mu=0.70':>11s}"
    )
    print("  " + "-" * 98)
    print(f"  {'[CFD] SU2-URANS (Icke 2020)':<32s} | {'---':>15s} | {XV15_CRUISE_REF_CFD['eta']:14.4f} | {'0.0000':>14s} | {'---':>11s}")
    print(
        f"  {'[Exp] NASA CR-114363':<32s} | {'---':>15s} | {XV15_CRUISE_REF_EXP['eta']:14.4f} | "
        f"{XV15_CRUISE_REF_EXP['eta'] - XV15_CRUISE_REF_CFD['eta']:+14.4f} | {'---':>11s}"
    )
    print(
        f"  {'[Theory] Rankine-Froude Ideal':<32s} | {'---':>15s} | {float(_ideal_axial_eta(ct_ref_med, mu_med)):14.4f} | "
        f"{float(_ideal_axial_eta(ct_ref_med, mu_med)) - XV15_CRUISE_REF_CFD['eta']:+14.4f} | "
        f"{float(_ideal_axial_eta(ct_ref_hi, mu_hi)):11.4f}"
    )

    cruise_med_store = []
    for (geom, cfg), (label, _, color, ls) in zip(case_solvers, cases):
        ct_m, cp_m, _, eta_m = _sweep_axial(geom, cfg, pitch_med, M_tip=0.54, mu_z=mu_med)
        ct_h, _, _, eta_h = _sweep_axial(geom, cfg, pitch_hi, M_tip=0.54, mu_z=mu_hi)
        vm = (ct_m > 0.0005) & np.isfinite(eta_m) & (eta_m > 0.0) & (eta_m < 1.0)
        vh = (ct_h > 0.0005) & np.isfinite(eta_h) & (eta_h > 0.0) & (eta_h < 1.0)
        peak_eta = float(np.nanmax(eta_m[vm])) if np.any(vm) else np.nan
        eta_ref_m = float(_interp_pre_stall(ct_m[vm], eta_m[vm], ct_ref_med)) if np.any(vm) else np.nan
        eta_ref_h = float(_interp_pre_stall(ct_h[vh], eta_h[vh], ct_ref_hi)) if np.any(vh) else np.nan
        print(
            f"  {label:<32s} | {peak_eta:15.4f} | {eta_ref_m:14.4f} | "
            f"{eta_ref_m - XV15_CRUISE_REF_CFD['eta']:+14.4f} | {eta_ref_h:11.4f}"
        )
        cruise_med_store.append((label, ct_m, cp_m, eta_m, color, ls))

    print(f"\n=== Completed XV-15 Hover + Cruise Validation in {time.perf_counter() - t0:.2f} s ===")

    if not save_plots and not show_plots:
        return

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    ax1, ax2, ax3 = axes

    # Panel 1: Hover FM vs CT/sigma
    ax1.scatter(XV15_CT_EXP / XV15_SIGMA_REF, XV15_FM_OARF, color="k", s=34, zorder=6, label="OARF Exp (TM-86833)")
    ax1.plot(XV15_CT_EXP / XV15_SIGMA_REF, XV15_FM_CAMRAD_BEMT, "k--", lw=1.3, label="CAMRAD II BEMT")
    ax1.plot(XV15_CT_EXP / XV15_SIGMA_REF, XV15_FM_CAMRAD_FW, "k:", lw=1.3, label="CAMRAD II FW")
    for label, ct, _, fm, color, ls in hover_store:
        v = (ct >= 0.003) & (ct <= 0.017)
        ax1.plot(ct[v] / XV15_SIGMA_REF, fm[v], color=color, ls=ls, lw=1.7, label=label)
    ax1.set_xlabel(r"$C_T / \sigma$")
    ax1.set_ylabel("Figure of Merit (FM)")
    ax1.set_title(r"XV-15 Hover FM ($M_{\mathrm{tip}} = 0.69$)")
    ax1.set_ylim(0.45, 0.90)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=6.8, loc="lower right")

    # Panel 2: Hover CP vs CT
    ax2.scatter(XV15_CT_EXP * 1e3, XV15_CP_OARF * 1e3, color="k", s=34, zorder=6, label="OARF Exp")
    for label, ct, cp, _, color, ls in hover_store:
        v = (ct >= 0.003) & (ct <= 0.017)
        ax2.plot(ct[v] * 1e3, cp[v] * 1e3, color=color, ls=ls, lw=1.7, label=label)
    ax2.set_xlabel(r"$C_T \times 10^3$")
    ax2.set_ylabel(r"$C_P \times 10^3$")
    ax2.set_title(r"XV-15 Hover Power Polar ($M_{\mathrm{tip}} = 0.69$)")
    ax2.grid(True, alpha=0.3)

    # Panel 3: Cruise eta vs CT/sigma (mu_z = 0.337)
    ct_grid = np.linspace(0.0005, 0.0065, 100)
    ax3.plot(ct_grid / XV15_SIGMA_REF, _ideal_axial_eta(ct_grid, mu_med), "k:", lw=1.3, label="Rankine-Froude Ideal")
    ax3.scatter([XV15_CRUISE_REF_CFD["ct_sigma"]], [XV15_CRUISE_REF_CFD["eta"]], color="k", marker="s", s=50, zorder=6, label="SU2-URANS CFD")
    ax3.scatter([XV15_CRUISE_REF_EXP["ct_sigma"]], [XV15_CRUISE_REF_EXP["eta"]], color="k", marker="o", facecolors="none", lw=1.7, s=60, zorder=6, label="NASA CR-114363 Exp")
    for label, ct_m, _, eta_m, color, ls in cruise_med_store:
        v = (ct_m > 0.0004) & (ct_m < 0.0070) & np.isfinite(eta_m)
        ax3.plot(ct_m[v] / XV15_SIGMA_REF, eta_m[v], color=color, ls=ls, lw=1.7, label=label)
    ax3.set_xlabel(r"$C_T / \sigma$")
    ax3.set_ylabel(r"Propulsive Efficiency $\eta$")
    ax3.set_title(r"XV-15 Cruise Efficiency ($\mu_z=0.337, M_{\mathrm{tip}}=0.54$)")
    ax3.set_xlim(0.0, 0.075)
    ax3.set_ylim(0.55, 0.98)
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=6.8, loc="lower right")

    fig.suptitle("Refactored fast_bemt Validation on Full-Scale XV-15 Tiltrotor (Hover + Cruise)", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    if save_plots:
        out = Path("xv15_refactored_validation.png")
        plt.savefig(out, dpi=160)
        print(f"[Saved XV-15 validation plot to {out.resolve()}]")
    if show_plots:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full-scale XV-15 hover + cruise validation for refactored fast_bemt")
    parser.add_argument("--model-size", default="large", help="NeuralFoil model size (default: large)")
    parser.add_argument("--af-dir", default=None, help="Optional directory containing naca64-*.dat airfoil files")
    parser.add_argument("--no-plot", action="store_true", help="Disable saving validation figure")
    parser.add_argument("--show", action="store_true", help="Display validation figure interactively")
    args = parser.parse_args()
    af_path = Path(args.af_dir) if args.af_dir else None
    run_xv15_validation(
        model_size=args.model_size,
        af_dir=af_path,
        save_plots=not args.no_plot,
        show_plots=args.show,
    )
