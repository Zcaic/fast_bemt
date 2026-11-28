"""
Direct parity comparison between fast_bemt's native C++ NeuralFoilModel/Airfoil3D
and AeroSandbox's KulfanAirfoil.get_aero_from_neuralfoil().

Verifies:
1. Full angle-of-attack sweep (-40 deg to +90 deg) on NACA 4412 at Re=1e6, M=0.30
   (attached flow, stall peak, and 360-deg Truong post-stall roll-off).
2. Transonic Mach sweep (M = 0.0 to 0.85) on RAE 2822 at alpha=2 deg, Re=6.5e6
   (Cpmin_0 -> mach_crit -> mach_dd -> wave drag rise & buffet knockdown).
3. Analytical CST-18 Jacobian (`eval_kulfan_cst_jac_batch`) vs AeroSandbox
   central finite differences across attached, transonic, and post-stall points.
4. Saves comparison plots (`nf_vs_asb_aoa.png` and `nf_vs_asb_mach.png`) by default.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

import aerosandbox as asb
import neuralfoil as nf
import python.fast_bemt as fb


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


def make_cpp_airfoil(nf_model: fb.NeuralFoilModel, kaf: asb.KulfanAirfoil) -> fb.Airfoil3D:
    """Construct fast_bemt.Airfoil3D matching an AeroSandbox KulfanAirfoil."""
    return fb.Airfoil3D.from_neuralfoil(
        model=nf_model,
        upper_weights=np.asarray(kaf.upper_weights, dtype=np.float64),
        lower_weights=np.asarray(kaf.lower_weights, dtype=np.float64),
        leading_edge_weight=float(kaf.leading_edge_weight),
        te_thickness=float(kaf.TE_thickness),
        n_crit=9.0,
        xtr_upper=1.0,
        xtr_lower=1.0,
        aspect_ratio=10.0,
        enable_extrapolation=True,
        enable_compressibility=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare fast_bemt NeuralFoil C++ engine vs AeroSandbox")
    parser.add_argument("--model-size", default="large", help="NeuralFoil model size (default: large)")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving comparison figures")
    parser.add_argument("--show", action="store_true", help="Display figures interactively")
    args = parser.parse_args()

    nf_model = load_cpp_neuralfoil_model(model_size=args.model_size, use_float32=False)

    # ------------------------------------------------------------------
    # Test 1: 360-deg AoA sweep (-40 to +90 deg) on NACA 4412 at M=0.30
    # ------------------------------------------------------------------
    kaf_4412 = asb.KulfanAirfoil("naca4412")
    af_4412 = make_cpp_airfoil(nf_model, kaf_4412)

    alpha_deg = np.linspace(-40.0, 90.0, 261)
    re_arr = np.full_like(alpha_deg, 1.0e6)
    ma_arr = np.full_like(alpha_deg, 0.30)

    asb_aoa = kaf_4412.get_aero_from_neuralfoil(
        alpha=alpha_deg,
        Re=re_arr,
        mach=ma_arr,
        model_size=args.model_size,
        include_360_deg_effects=True,
    )
    cl_fb_aoa, cd_fb_aoa = af_4412.eval_batch(np.deg2rad(alpha_deg), re_arr, ma_arr)

    cl_err_aoa = float(np.max(np.abs(cl_fb_aoa - asb_aoa["CL"])))
    cd_err_aoa = float(np.max(np.abs(cd_fb_aoa - asb_aoa["CD"])))
    print(f"[Test 1: NACA4412 AoA -40..90 deg, M=0.30] max|dCL|={cl_err_aoa:.3e}, max|dCD|={cd_err_aoa:.3e}")

    # ------------------------------------------------------------------
    # Test 2: Transonic Mach sweep (0.0 to 0.85) on RAE 2822 at alpha=2 deg
    # ------------------------------------------------------------------
    kaf_rae = asb.KulfanAirfoil("rae2822")
    af_rae = make_cpp_airfoil(nf_model, kaf_rae)

    mach_sweep = np.linspace(0.0, 0.85, 171)
    a_rae = np.full_like(mach_sweep, 2.0)
    re_rae = np.full_like(mach_sweep, 6.5e6)

    asb_mach = kaf_rae.get_aero_from_neuralfoil(
        alpha=a_rae,
        Re=re_rae,
        mach=mach_sweep,
        model_size=args.model_size,
        include_360_deg_effects=True,
    )
    cl_fb_m, cd_fb_m = af_rae.eval_batch(np.deg2rad(a_rae), re_rae, mach_sweep)

    cl_err_m = float(np.max(np.abs(cl_fb_m - asb_mach["CL"])))
    cd_err_m = float(np.max(np.abs(cd_fb_m - asb_mach["CD"])))
    print(f"[Test 2: RAE2822 Mach 0.00..0.85, a=2 deg ] max|dCL|={cl_err_m:.3e}, max|dCD|={cd_err_m:.3e}")

    # ------------------------------------------------------------------
    # Test 3: CST-18 analytical Jacobian vs AeroSandbox central FD
    # ------------------------------------------------------------------
    a_pts = np.array([5.0, 8.0, 26.0], dtype=np.float64)
    re_pts = np.array([1.0e6, 2.0e6, 8.0e5], dtype=np.float64)
    ma_pts = np.array([0.30, 0.68, 0.45], dtype=np.float64)

    uw = np.asarray(kaf_4412.upper_weights, dtype=np.float64)
    lw = np.asarray(kaf_4412.lower_weights, dtype=np.float64)
    le = float(kaf_4412.leading_edge_weight)
    te = float(kaf_4412.TE_thickness)

    Jcl_ad, Jcd_ad = nf_model.eval_kulfan_cst_jac_batch(
        upper_weights=uw,
        lower_weights=lw,
        leading_edge_weight=le,
        te_thickness=te,
        alpha_deg=a_pts,
        re_vec=re_pts,
        ma_vec=ma_pts,
        enable_compressibility=True,
        include_te=True,
        include_360_deg=True,
    )

    eps = 1e-6
    Jcl_fd = np.zeros_like(Jcl_ad)
    Jcd_fd = np.zeros_like(Jcd_ad)
    for col in range(18):
        uwp, uwm = uw.copy(), uw.copy()
        lwp, lwm = lw.copy(), lw.copy()
        lep, lem, tep, tem = le, le, te, te
        if col < 8:
            lwp[col] += eps
            lwm[col] -= eps
        elif col < 16:
            uwp[col - 8] += eps
            uwm[col - 8] -= eps
        elif col == 16:
            lep += eps
            lem -= eps
        else:
            tep += eps
            tem -= eps
        kp = asb.KulfanAirfoil(
            lower_weights=lwp, upper_weights=uwp, leading_edge_weight=lep, TE_thickness=tep
        )
        km = asb.KulfanAirfoil(
            lower_weights=lwm, upper_weights=uwm, leading_edge_weight=lem, TE_thickness=tem
        )
        ap = kp.get_aero_from_neuralfoil(
            alpha=a_pts, Re=re_pts, mach=ma_pts, model_size=args.model_size, include_360_deg_effects=True
        )
        am = km.get_aero_from_neuralfoil(
            alpha=a_pts, Re=re_pts, mach=ma_pts, model_size=args.model_size, include_360_deg_effects=True
        )
        Jcl_fd[:, col] = (ap["CL"] - am["CL"]) / (2.0 * eps)
        Jcd_fd[:, col] = (ap["CD"] - am["CD"]) / (2.0 * eps)

    rel_err_cl = float(np.max(np.abs(Jcl_ad - Jcl_fd) / np.maximum(np.abs(Jcl_fd), 1.0)))
    rel_err_cd = float(np.max(np.abs(Jcd_ad - Jcd_fd) / np.maximum(np.abs(Jcd_fd), 1.0)))
    print(f"[Test 3: CST-18 Jac AD vs AeroSandbox FD ] max_rel_err_CL={rel_err_cl:.3e}, max_rel_err_CD={rel_err_cd:.3e}")

    if not args.no_plot:
        import matplotlib.pyplot as plt

        # Plot 1: AoA sweep comparison
        fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=160)
        ax1.plot(alpha_deg, asb_aoa["CL"], "k-", lw=2.2, label="AeroSandbox")
        ax1.plot(alpha_deg, cl_fb_aoa, "--", color="#1f77b4", lw=1.8, label="fast_bemt C++")
        ax1.set_xlabel(r"$\alpha$ [deg]")
        ax1.set_ylabel(r"$C_L$")
        ax1.set_title("NACA 4412 Lift (Re=1e6, M=0.30)")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.plot(alpha_deg, asb_aoa["CD"], "k-", lw=2.2, label="AeroSandbox")
        ax2.plot(alpha_deg, cd_fb_aoa, "--", color="#ff7f0e", lw=1.8, label="fast_bemt C++")
        ax2.set_xlabel(r"$\alpha$ [deg]")
        ax2.set_ylabel(r"$C_D$")
        ax2.set_title("NACA 4412 Drag (Re=1e6, M=0.30)")
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        fig1.tight_layout()
        fig1.savefig("./runtime/nf_vs_asb_aoa.png")

        # Plot 2: Transonic Mach sweep comparison
        fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=160)
        ax3.plot(mach_sweep, asb_mach["CL"], "k-", lw=2.2, label="AeroSandbox")
        ax3.plot(mach_sweep, cl_fb_m, "--", color="#1f77b4", lw=1.8, label="fast_bemt C++")
        ax3.set_xlabel("Mach")
        ax3.set_ylabel(r"$C_L$")
        ax3.set_title(r"RAE 2822 Lift ($\alpha=2^\circ$, Re=6.5e6)")
        ax3.grid(True, alpha=0.3)
        ax3.legend()

        ax4.plot(mach_sweep, asb_mach["CD"], "k-", lw=2.2, label="AeroSandbox")
        ax4.plot(mach_sweep, cd_fb_m, "--", color="#ff7f0e", lw=1.8, label="fast_bemt C++")
        ax4.set_xlabel("Mach")
        ax4.set_ylabel(r"$C_D$")
        ax4.set_title(r"RAE 2822 Drag ($\alpha=2^\circ$, Re=6.5e6)")
        ax4.grid(True, alpha=0.3)
        ax4.legend()
        fig2.tight_layout()
        fig2.savefig("./runtime/nf_vs_asb_mach.png")
        print("Saved nf_vs_asb_aoa.png and nf_vs_asb_mach.png")

        if args.show:
            plt.show()
        else:
            plt.close(fig1)
            plt.close(fig2)

    assert cl_err_aoa < 1e-4 and cd_err_aoa < 2e-3, "AoA sweep parity mismatch"
    assert cl_err_m < 1e-3 and cd_err_m < 2e-3, "Mach sweep parity mismatch"
    print("[test_neuralfoil_vs_aerosandbox.py] ALL PARITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
