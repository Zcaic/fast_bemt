"""
Four-Step Analytical-Gradient Tiltrotor/Propeller Optimization Workflow for fast_bemt.

Design problem:
  - Rotor: B = 3 blades, R = 2.1 m, R_hub = 0.1 R = 0.21 m, cubic B-spline (degree=3)
    with 4 fixed control-point stations r/R = [0.10, 0.50, 0.75, 1.00].
  - Airfoils: 6 stations at r/R = [0.10, 0.20, 0.30, 0.50, 0.75, 1.00].
      * Stations 0.10 and 0.20 are fixed (structural/installation constraint).
      * Stations 0.30, 0.50, 0.75, 1.00 are optimized via 17 Kulfan CST weights each
        (bounds: +/-20% of initial CST weights; max relative thickness >= [0.23, 0.18, 0.12, 0.08]).
  - Planform bounds:
      * Chord ctrl: r=0.10 in [0.30, 0.40] m; r=0.50, 0.75 in [0.15, 0.45] m; r=1.00 >= 0.10 m.
      * Twist ctrl: r=1.00 fixed at 0 deg; monotonic decreasing tw(0.10) >= tw(0.50) >= tw(0.75) >= 0.
  - Operating points:
      1. Hover (0 km ISA): Omega = 110 rad/s (fixed), V_z = 0, P_hover <= 480 kW.
         Objective: MAXIMIZE T_hover.
      2. Cruise (4.5 km ISA): V_z = 111.11 m/s, Omega_cruise in [55.0, 93.60] rad/s
         (enforcing Omega_cruise >= 0.5 * Omega_hover and helical M_tip <= 0.70),
         T_cruise >= 850 N, P_cruise <= 110 kW.
  - Physics: PrandtlTipHub + native C++ NeuralFoil (enable_compressibility=True,
    enable_mach_correction=False, enable_stall_delay=False, xtr=1.0).
  - Optimizer: scipy.optimize.minimize (SLSQP) with exact analytical IFT + NeuralFoil AD gradients.

Four-step progression:
  - Step 1: Planform + operating-point optimization (10 vars, fixed initial airfoils).
  - Step 2: Airfoil CST + trim optimization (68 CST + 3 trim vars, fixed Step 1 planform).
  - Step 3: Full coupled joint optimization (all 78 vars simultaneously).
  - Step 4: Post-processing summary, comparison plots, JSON dump, and 3D CAD curve export.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import BFGS, Bounds, LinearConstraint, NonlinearConstraint, minimize

import aerosandbox as asb
import neuralfoil as nf
import python.fast_bemt as fb


# =============================================================================
# 0. USER CONFIGURATION (Edit these variables directly; no CLI args needed)
# =============================================================================
# Two-fidelity NeuralFoil schedule: fast coarse model for Step 1-2, fine model for Step 3-4
MODEL_SIZE_COARSE = "large"      # NeuralFoil model for Step 1 & Step 2 (e.g. 'large', 'xlarge')
MODEL_SIZE_FINE = "xxxlarge"     # NeuralFoil model for Step 3 & Step 4 final refinement/export
OUT_DIR = "./runtime/opt_4step_output"  # Output directory for summary plots, JSON, and 3D CAD curves
VERIFY_GRAD = True               # Set True to check analytical vs central FD gradients before optimizing

# SLSQP iteration limits and convergence tolerances
MAXITER_STEP1 = 60               # Max SLSQP iterations for Step 1 (planform + trim)
MAXITER_STEP2 = 150              # Max SLSQP iterations for Step 2 (airfoil CST + trim)
MAXITER_STEP3 = 150              # Max SLSQP iterations for Step 3 (full coupled optimization)
METHOD_STEP1 = "ipopt"           # Optimizer for Step 1 ('ipopt' via fastopt, 'SLSQP', or 'trust-constr')
METHOD_STEP2 = "ipopt"           # Optimizer for Step 2 ('ipopt' via fastopt for true KKT convergence)
METHOD_STEP3 = "ipopt"           # Optimizer for Step 3 ('ipopt' via fastopt for true KKT convergence)
FTOL_STEP1 = 1e-6                # KKT convergence tolerance for Step 1 (10 vars)
FTOL_STEP2 = 1e-4                # KKT convergence tolerance for Step 2 (71 vars)
FTOL_STEP3 = 1e-4                # KKT convergence tolerance for Step 3 (78 vars)
IPOPT_PRINT_LEVEL = 5            # IPOPT verbosity (0=silent, 5=iteration table with inf_pr & inf_du)
PLATEAU_TOL_N = 1.0              # Only used if METHOD_STEP* == 'SLSQP'
PLATEAU_PATIENCE = 12            # Only used if METHOD_STEP* == 'SLSQP' 

SAVE_PLOT = True                 # Save 8-panel optimization summary PNG to OUT_DIR
SHOW_PLOT = False                # Display summary figure interactively

# Optional Step 3.5: AeroSandbox XFoil physical polar verification & locked-airfoil 10-var planform refinement
ENABLE_XFOIL_REFINE = False       # Set False to skip XFoil verification/refinement and export Step 3 directly
XFOIL_XTR = 1.0                  # XFoil transition x/c (1.0 = free transition, 0.05 = forced turbulent)
XFOIL_N_CRIT = 9.0               # XFoil e^N critical amplification factor
XFOIL_ALPHA_DEG = np.arange(-12.0, 15.0, 1.0, dtype=np.float64)  # Polar AoA grid [deg]
XFOIL_N_RE = 3                   # Number of log-spaced Re grid levels covering hover + cruise
XFOIL_N_MA = 3                   # Number of Ma grid levels covering hover + cruise
XFOIL_MAX_WORKERS = 6            # Parallel XFoil subprocess workers
XFOIL_TIMEOUT_S = 15.0           # Per-sweep XFoil timeout [s]
XFOIL_COMMAND = "./tests/afs/xfoil.exe"          # XFoil executable name on PATH or full path to xfoil.exe

# Custom 3D CAD lofting & stacking-axis parameters (used in Step 4 build_blade_cad_curves)
CAD_N_SECTIONS = None              # Number of lofted spanwise CAD sections (PCHIP-refined from 6 sections)
CAD_R_NORM_OUT = [0.1,0.2,0.3,0.4,0.5,0.625,0.75,0.85,0.95,0.99,1.0]
CAD_PITCH_AXIS_XC = 0.25         # Chordwise stacking/pitch axis location x/c in [0, 1]
CAD_AXIS_SWEEP_DEG = 0.0         # Linear main-axis sweep angle [deg] (>0 = aft sweep)
CAD_AXIS_PIVOT_R_NORM = 0.75     # Radial pivot r/R where linear axis sweep offset is zero
CAD_SWEEP_CTRL_R = np.array([0.10, 0.75, 0.82, 0.98, 1.00], dtype=np.float64)
CAD_SWEEP_CTRL_M = np.array([0.0, 0.0, 0.0, 0.0, 0.01], dtype=np.float64)      # Local sweep offset [m] (>0 = aft)
CAD_SWEEP_DEGREE = 2             # B-spline degree for local sweep curve
CAD_ANHEDRAL_CTRL_R = np.array([0.10, 0.75, 0.82, 0.99, 1.00], dtype=np.float64)
CAD_ANHEDRAL_CTRL_M = np.array([0.0, 0.0, 0.0, 0.0, -0.05], dtype=np.float64)   # Local anhedral offset [m] (<0 = down)
CAD_ANHEDRAL_DEGREE = 2          # B-spline degree for local anhedral curve
CAD_TE_ABS_MIN_M: Optional[float] = None  # Optional min absolute TE thickness [m] (e.g. 0.8e-3)
CAD_TE_ABS_MAX_M: Optional[float] = None  # Optional max absolute TE thickness [m] (e.g. 1.5e-3)
CAD_UNIT = "mm"                  # Export unit ('mm' or 'm')
CAD_N_GUIDE_PTS = 61
CAD_N_PTS_PER_SIDE = 60
CAD_SECTION_NORMAL_MODE = "anhedral_only"

AIRFOIL_SECTION_R_NORM = np.array([0.10, 0.20, 0.30, 0.50, 0.75, 1.00], dtype=np.float64)

# Local paths to the 6 initial airfoil coordinate (.dat) files.
AIRFOIL_FILES: Dict[float, str] = {
    0.10: "./tests/afs/DU-97-W-300.dat",  # Fixed hub airfoil #1 (e.g. thick root section)
    0.20: "./tests/afs/DU-97-W-300.dat",  # Fixed hub airfoil #2
    0.30: "./tests/afs/naca64-423.dat",  # Optimized airfoil #1 (min t/c >= 0.23)
    0.50: "./tests/afs/naca64-418.dat",  # Optimized airfoil #2 (min t/c >= 0.18)
    0.75: "./tests/afs/naca64-412.dat",  # Optimized airfoil #3 (min t/c >= 0.12)
    1.00: "./tests/afs/naca64-408.dat",  # Optimized airfoil #4 (min t/c >= 0.08)
}

# Indices of airfoil sections that participate in CST optimization
OPT_AIRFOIL_INDICES = [2, 3, 4, 5]  # r/R = 0.30, 0.50, 0.75, 1.00
MIN_TC_REQUIRED = {
    2: 0.23,  # r/R = 0.30
    3: 0.18,  # r/R = 0.50
    4: 0.12,  # r/R = 0.75
    5: 0.08,  # r/R = 1.00
}


# =============================================================================
# 1. ISA Atmosphere & Problem Constants
# =============================================================================
def isa_atmosphere(alt_m: float) -> Tuple[float, float, float]:
    """Return (rho [kg/m^3], mu [Pa*s], a_sound [m/s]) for troposphere ISA (alt <= 11 km)."""
    T0 = 288.15
    L = 0.0065
    g = 9.80665
    R_gas = 287.05287
    gamma = 1.4
    rho0 = 1.225

    T = T0 - L * alt_m
    rho = rho0 * (T / T0) ** (g / (R_gas * L) - 1.0)
    a_sound = float(np.sqrt(gamma * R_gas * T))
    # Sutherland's viscosity law
    mu = 1.458e-6 * (T ** 1.5) / (T + 110.4)
    return float(rho), float(mu), a_sound


@dataclass
class ProblemSpec:
    num_blades: int = 3
    radius: float = 2.1
    hub_radius: float = 0.21  # 0.1 * R
    n_radial: int = 40
    bspline_degree: int = 3
    ctrl_r_norm: Tuple[float, ...] = (0.10, 0.50, 0.75, 1.00)

    # Hover (0 km ISA)
    alt_hover_m: float = 0.0
    omega_hover: float = 110.0  # rad/s (fixed)
    p_hover_max_w: float = 480.0e3

    # Cruise (4.5 km ISA)
    alt_cruise_m: float = 4500.0
    v_cruise: float = 111.11  # m/s
    t_cruise_min_n: float = 900.0
    p_cruise_max_w: float = 108.0e3
    m_tip_cruise_max: float = 0.70

    # CST relative bound (+/- 20%)
    cst_rel_bound: float = 0.20
    cst_zero_halfwidth: float = 0.005  # Safe half-width if an initial CST weight is near 0
    min_local_thickness: float = 0.001  # Non-self-intersection floor on x in [0.05, 0.95]

    # Normalization scales for SLSQP
    t_hover_scale: float = 15000.0

    def __post_init__(self) -> None:
        self.rho_h, self.mu_h, self.a_h = isa_atmosphere(self.alt_hover_m)
        self.rho_c, self.mu_c, self.a_c = isa_atmosphere(self.alt_cruise_m)
        self.omega_cruise_min = 0.5 * self.omega_hover
        v_tip_helical_max = self.m_tip_cruise_max * self.a_c
        v_tip_rot_max = float(np.sqrt(max(v_tip_helical_max ** 2 - self.v_cruise ** 2, 1.0)))
        self.omega_cruise_max = v_tip_rot_max / self.radius


# =============================================================================
# 2. NeuralFoil Loader & Initial Airfoil Fitting
# =============================================================================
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


def load_initial_kulfan_sections() -> List[fb.KulfanCSTAirfoil]:
    """Load the 6 initial airfoil sections directly from AIRFOIL_FILES."""
    sections: List[fb.KulfanCSTAirfoil] = []
    print("--- Loading 6 Initial Airfoil Sections ---")
    for idx, r_pos in enumerate(AIRFOIL_SECTION_R_NORM):
        r_key = float(r_pos)
        fpath = Path(AIRFOIL_FILES[r_key])
        if not fpath.exists():
            raise FileNotFoundError(f"Airfoil file not found for r/R={r_pos:.2f}: {fpath.resolve()}")
        asb_af = asb.Airfoil(coordinates=str(fpath))
        src = f"file:{fpath}"
        kaf = fb.KulfanCSTAirfoil.from_aerosandbox(asb_af.to_kulfan_airfoil())
        x_chk = np.linspace(0.01, 0.99, 99)
        tc_max = float(np.max(kaf.thickness_at(x_chk)))
        role = "OPT  " if idx in OPT_AIRFOIL_INDICES else "FIXED"
        print(f"  [{role}] r/R={r_pos:4.2f} | t/c_max={tc_max:.4f} | {src}")
        sections.append(kaf)
    return sections


def make_airfoil3d_from_kulfan(
    nf_model: fb.NeuralFoilModel,
    kaf: fb.KulfanCSTAirfoil,
    aspect_ratio: float = 10.0,
) -> fb.Airfoil3D:
    """Wrap a KulfanCSTAirfoil as a native C++ NeuralFoil Airfoil3D."""
    return fb.Airfoil3D.from_neuralfoil(
        model=nf_model,
        upper_weights=np.asarray(kaf.upper_weights, dtype=np.float64),
        lower_weights=np.asarray(kaf.lower_weights, dtype=np.float64),
        leading_edge_weight=float(kaf.leading_edge_weight),
        te_thickness=float(kaf.TE_thickness),
        n_crit=9.0,
        xtr_upper=1.0,
        xtr_lower=1.0,
        aspect_ratio=aspect_ratio,
        enable_extrapolation=True,
        enable_compressibility=True,
    )


# =============================================================================
# 3. Core Evaluators & Exact Analytical Gradient Engine
# =============================================================================
class PropellerDesignEvaluator:
    """
    Stateful cached evaluator for the coupled Hover + Cruise design problem.

    Full vector layout (78 design variables):
      x[0:4]   : chord_ctrl at r/R = [0.10, 0.50, 0.75, 1.00] [m]
      x[4:7]   : twist_ctrl at r/R = [0.10, 0.50, 0.75] [rad]  (r=1.00 fixed at 0.0)
      x[7]     : pitch_0_hover [rad]
      x[8]     : pitch_0_cruise [rad]
      x[9]     : omega_cruise [rad/s]
      x[10:78] : 4 optimized airfoils x 17 CST params (include_te=False)
    """

    N_PLANFORM = 10
    N_CST_PER_SEC = 17
    N_TOTAL = 10 + len(OPT_AIRFOIL_INDICES) * 17  # 78

    def __init__(
        self,
        spec: ProblemSpec,
        nf_model: Optional[fb.NeuralFoilModel],
        base_kulfans: List[fb.KulfanCSTAirfoil],
        locked_airfoil3d_list: Optional[List[fb.Airfoil3D]] = None,
    ) -> None:
        self.spec = spec
        self.nf_model = nf_model
        self.base_kulfans = base_kulfans
        self.locked_airfoil3d_list = locked_airfoil3d_list
        self.ctrl_r = np.asarray(spec.ctrl_r_norm, dtype=np.float64)

        self.cfg = fb.SolverConfig(
            n_azimuth=1,
            wake_model=fb.WakeModel.GlauertPittPeters,
            enable_tip_loss=True,
            tip_loss_model=fb.TipLossModel.PrandtlTipHub,
            enable_vrs_correction=True,
            enable_stall_delay=False,
            enable_eggers_drag=False,
            enable_mach_correction=False,  # Handled inside NeuralFoil Airfoil3D
            enable_tangential_induction=True,
            turbine_mode=False,
        )

        # Precompute fixed hub Airfoil3D objects (stations 0.10, 0.20) when using NeuralFoil
        if locked_airfoil3d_list is None:
            self.fixed_af3d = {
                idx: make_airfoil3d_from_kulfan(nf_model, base_kulfans[idx])
                for idx in range(len(base_kulfans))
                if idx not in OPT_AIRFOIL_INDICES
            }
        else:
            self.fixed_af3d = {}

        # Precompute chordwise thickness check grid & exact linear Jacobian dt/dCST
        beta_tc = np.linspace(0.0, np.pi, 61)
        self.x_tc = 0.02 + 0.96 * 0.5 * (1.0 - np.cos(beta_tc))
        self.dt_dcst = fb.KulfanCSTAirfoil.thickness_jacobian_wrt_vector(self.x_tc, include_te=False)

        # Cache last full evaluation keyed by raw vector bytes (reuses grad cache when compute_cst_grad=False)
        self._last_x_bytes: Optional[bytes] = None
        self._last_has_cst: bool = False
        self._last_cache: Optional[dict] = None
        self.n_evals = 0

    def unpack_kulfans(self, x_full: np.ndarray) -> List[fb.KulfanCSTAirfoil]:
        kafs = list(self.base_kulfans)
        for k, sec_idx in enumerate(OPT_AIRFOIL_INDICES):
            s = self.N_PLANFORM + k * self.N_CST_PER_SEC
            vec = x_full[s : s + self.N_CST_PER_SEC]
            kafs[sec_idx] = self.base_kulfans[sec_idx].with_vector(vec, include_te=False)
        return kafs

    def build_geometry(self, x_full: np.ndarray) -> Tuple[fb.RotorGeometry, List[fb.KulfanCSTAirfoil]]:
        chord_ctrl = np.asarray(x_full[0:4], dtype=np.float64)
        twist_ctrl = np.array([x_full[4], x_full[5], x_full[6], 0.0], dtype=np.float64)
        kafs = self.unpack_kulfans(x_full)

        if self.locked_airfoil3d_list is not None:
            af_list = list(self.locked_airfoil3d_list)
        else:
            af_list = []
            for idx, kaf in enumerate(kafs):
                if idx in self.fixed_af3d:
                    af_list.append(self.fixed_af3d[idx])
                else:
                    af_list.append(make_airfoil3d_from_kulfan(self.nf_model, kaf))

        geom = fb.RotorGeometry(
            num_blades=self.spec.num_blades,
            radius=self.spec.radius,
            hub_radius=self.spec.hub_radius,
            n_radial=self.spec.n_radial,
            chord_curve=fb.BSplineCurve(self.ctrl_r, chord_ctrl, self.spec.bspline_degree),
            twist_curve=fb.BSplineCurve(self.ctrl_r, twist_ctrl, self.spec.bspline_degree),
            airfoils=af_list,
            section_r_norm=AIRFOIL_SECTION_R_NORM,
        )
        return geom, kafs

    def _assemble_cst_grad(
        self,
        res: fb.BEMTResult,
        W_span: np.ndarray,
        kafs: List[fb.KulfanCSTAirfoil],
        compute_cst: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute exact analytical (dT/dCST_opt, dP/dCST_opt) of length 4*17 = 68."""
        n_cst_total = len(OPT_AIRFOIL_INDICES) * self.N_CST_PER_SEC
        gT = np.zeros(n_cst_total, dtype=np.float64)
        gP = np.zeros(n_cst_total, dtype=np.float64)
        if not compute_cst:
            return gT, gP

        alpha_deg = np.rad2deg(np.asarray(res.alpha, dtype=np.float64)[:, 0])
        re_vec = np.asarray(res.re, dtype=np.float64)[:, 0]
        ma_vec = np.asarray(res.ma, dtype=np.float64)[:, 0]

        dT_dcl = np.asarray(res.sensitivity.dT_dcl, dtype=np.float64)[:, 0]
        dT_dcd = np.asarray(res.sensitivity.dT_dcd, dtype=np.float64)[:, 0]
        dP_dcl = np.asarray(res.sensitivity.dP_dcl, dtype=np.float64)[:, 0]
        dP_dcd = np.asarray(res.sensitivity.dP_dcd, dtype=np.float64)[:, 0]

        # Exact chain rule matching C++ Airfoil3D::interpolate_section (CST-space blending):
        # CST_elem[i] = sum_m W_span[i, m] * CST_sec[m]
        sec_uw = np.array([np.asarray(kaf.upper_weights, dtype=np.float64) for kaf in kafs], dtype=np.float64)
        sec_lw = np.array([np.asarray(kaf.lower_weights, dtype=np.float64) for kaf in kafs], dtype=np.float64)
        sec_le = np.array([float(kaf.leading_edge_weight) for kaf in kafs], dtype=np.float64)
        sec_te = np.array([float(kaf.TE_thickness) for kaf in kafs], dtype=np.float64)

        elem_uw = W_span @ sec_uw
        elem_lw = W_span @ sec_lw
        elem_le = W_span @ sec_le
        elem_te = W_span @ sec_te

        n_r = alpha_deg.size
        for i in range(n_r):
            if not any(W_span[i, sec_idx] > 1e-12 for sec_idx in OPT_AIRFOIL_INDICES):
                continue
            dcl_dcst, dcd_dcst = self.nf_model.eval_kulfan_cst_jac_batch(
                upper_weights=np.ascontiguousarray(elem_uw[i]),
                lower_weights=np.ascontiguousarray(elem_lw[i]),
                leading_edge_weight=float(elem_le[i]),
                te_thickness=float(elem_te[i]),
                alpha_deg=np.ascontiguousarray(alpha_deg[i : i + 1]),
                re_vec=np.ascontiguousarray(re_vec[i : i + 1]),
                ma_vec=np.ascontiguousarray(ma_vec[i : i + 1]),
                enable_compressibility=True,
                include_te=False,
                n_crit=9.0,
                xtr_upper=1.0,
                xtr_lower=1.0,
                include_360_deg=True,
            )
            dT_elem = dT_dcl[i] * dcl_dcst[0] + dT_dcd[i] * dcd_dcst[0]
            dP_elem = dP_dcl[i] * dcl_dcst[0] + dP_dcd[i] * dcd_dcst[0]
            for k, sec_idx in enumerate(OPT_AIRFOIL_INDICES):
                w_im = float(W_span[i, sec_idx])
                if w_im > 1e-12:
                    s = k * self.N_CST_PER_SEC
                    gT[s : s + self.N_CST_PER_SEC] += w_im * dT_elem
                    gP[s : s + self.N_CST_PER_SEC] += w_im * dP_elem
        return gT, gP

    def evaluate(self, x_full: np.ndarray, compute_cst_grad: bool = True) -> dict:
        """Evaluate hover + cruise physics and assemble exact full 78-dim gradients."""
        x_arr = np.asarray(x_full, dtype=np.float64).ravel()
        x_bytes = x_arr.tobytes()
        if (
            self._last_x_bytes == x_bytes
            and self._last_cache is not None
            and (self._last_has_cst or not compute_cst_grad)
        ):
            return self._last_cache

        self.n_evals += 1
        geom, kafs = self.build_geometry(x_arr)
        solver = fb.BEMTSolver(geom, self.cfg)

        cond_h = fb.OperatingCondition(
            omega=self.spec.omega_hover,
            pitch_0=float(x_arr[7]),
            vz=0.0,
            rho=self.spec.rho_h,
            mu=self.spec.mu_h,
            a_sound=self.spec.a_h,
        )
        cond_c = fb.OperatingCondition(
            omega=float(x_arr[9]),
            pitch_0=float(x_arr[8]),
            vz=self.spec.v_cruise,
            rho=self.spec.rho_c,
            mu=self.spec.mu_c,
            a_sound=self.spec.a_c,
        )

        res_h = solver.solve(cond_h, True)
        res_c = solver.solve(cond_c, True)

        r_norm = np.asarray(geom.r, dtype=np.float64) / self.spec.radius
        W_span = fb.build_spanwise_section_weight_matrix(AIRFOIL_SECTION_R_NORM, r_norm)

        gTh_cst, gPh_cst = self._assemble_cst_grad(res_h, W_span, kafs, compute_cst_grad)
        gTc_cst, gPc_cst = self._assemble_cst_grad(res_c, W_span, kafs, compute_cst_grad)

        # Assemble full 78-dim gradients for T_h, P_h, T_c, P_c
        grad_Th = np.zeros(self.N_TOTAL, dtype=np.float64)
        grad_Ph = np.zeros(self.N_TOTAL, dtype=np.float64)
        grad_Tc = np.zeros(self.N_TOTAL, dtype=np.float64)
        grad_Pc = np.zeros(self.N_TOTAL, dtype=np.float64)

        grad_Th[0:4] = np.asarray(res_h.sensitivity.dT_dchord_ctrl, dtype=np.float64)
        grad_Th[4:7] = np.asarray(res_h.sensitivity.dT_dtwist_ctrl, dtype=np.float64)[0:3]
        grad_Th[7] = float(res_h.sensitivity.dForces_dCond[0, 1])  # dT/dpitch_0
        grad_Th[10:] = gTh_cst

        grad_Ph[0:4] = np.asarray(res_h.sensitivity.dP_dchord_ctrl, dtype=np.float64)
        grad_Ph[4:7] = np.asarray(res_h.sensitivity.dP_dtwist_ctrl, dtype=np.float64)[0:3]
        grad_Ph[7] = float(res_h.sensitivity.dForces_dCond[2, 1])  # dP/dpitch_0
        grad_Ph[10:] = gPh_cst

        grad_Tc[0:4] = np.asarray(res_c.sensitivity.dT_dchord_ctrl, dtype=np.float64)
        grad_Tc[4:7] = np.asarray(res_c.sensitivity.dT_dtwist_ctrl, dtype=np.float64)[0:3]
        grad_Tc[8] = float(res_c.sensitivity.dForces_dCond[0, 1])  # dT/dpitch_0
        grad_Tc[9] = float(res_c.sensitivity.dForces_dCond[0, 0])  # dT/domega
        grad_Tc[10:] = gTc_cst

        grad_Pc[0:4] = np.asarray(res_c.sensitivity.dP_dchord_ctrl, dtype=np.float64)
        grad_Pc[4:7] = np.asarray(res_c.sensitivity.dP_dtwist_ctrl, dtype=np.float64)[0:3]
        grad_Pc[8] = float(res_c.sensitivity.dForces_dCond[2, 1])  # dP/dpitch_0
        grad_Pc[9] = float(res_c.sensitivity.dForces_dCond[2, 0])  # dP/domega
        grad_Pc[10:] = gPc_cst

        out = {
            "geom": geom,
            "kafs": kafs,
            "res_h": res_h,
            "res_c": res_c,
            "T_h": float(res_h.thrust),
            "P_h": float(res_h.power),
            "FM_h": float(res_h.fm),
            "T_c": float(res_c.thrust),
            "P_c": float(res_c.power),
            "eta_c": float(res_c.thrust * self.spec.v_cruise / max(res_c.power, 1e-9)),
            "grad_Th": grad_Th,
            "grad_Ph": grad_Ph,
            "grad_Tc": grad_Tc,
            "grad_Pc": grad_Pc,
        }
        self._last_x_bytes = x_bytes
        self._last_has_cst = bool(compute_cst_grad)
        self._last_cache = out
        return out

    def eval_thickness_constraints(self, x_full: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute smooth thickness constraints g(x) >= 0 and exact analytical Jacobian (8 x 78):
          - Rows 0..3: KS smooth lower-bound on max(t/c) >= MIN_TC_REQUIRED[sec_idx]
          - Rows 4..7: KS smooth lower-bound on min(t/c) >= min_local_thickness (no crossing)
        """
        kafs = self.unpack_kulfans(x_full)
        n_opt = len(OPT_AIRFOIL_INDICES)
        g = np.zeros(2 * n_opt, dtype=np.float64)
        J = np.zeros((2 * n_opt, self.N_TOTAL), dtype=np.float64)

        rho_max = 5000.0
        rho_min = 1000.0
        n_x = float(self.x_tc.size)

        for k, sec_idx in enumerate(OPT_AIRFOIL_INDICES):
            t_vec = kafs[sec_idx].thickness_at(self.x_tc)
            s = self.N_PLANFORM + k * self.N_CST_PER_SEC

            # Strict smooth lower bound on max(t): (1/rho)*log(mean(exp(rho*t))) <= max(t)
            t_max = float(np.max(t_vec))
            e_max = np.exp(rho_max * (t_vec - t_max))
            sum_e_max = float(np.sum(e_max))
            w_max = e_max / sum_e_max
            lse_max_lb = t_max + (np.log(sum_e_max) - np.log(n_x)) / rho_max
            g[k] = (lse_max_lb - MIN_TC_REQUIRED[sec_idx]) / MIN_TC_REQUIRED[sec_idx]
            J[k, s : s + self.N_CST_PER_SEC] = (w_max @ self.dt_dcst) / MIN_TC_REQUIRED[sec_idx]

            # Strict smooth lower bound on min(t): - (1/rho)*log(sum(exp(-rho*t))) <= min(t)
            t_min = float(np.min(t_vec))
            e_min = np.exp(-rho_min * (t_vec - t_min))
            sum_e_min = float(np.sum(e_min))
            w_min = e_min / sum_e_min
            lse_min_lb = t_min - np.log(sum_e_min) / rho_min
            g[n_opt + k] = (lse_min_lb - self.spec.min_local_thickness) / 0.05
            J[n_opt + k, s : s + self.N_CST_PER_SEC] = (w_min @ self.dt_dcst) / 0.05

        return g, J


# =============================================================================
# 4. SLSQP Subproblem Runner (Normalized Variables + Active Subsets)
# =============================================================================
def build_full_bounds(spec: ProblemSpec, base_kulfans: List[fb.KulfanCSTAirfoil]) -> Tuple[np.ndarray, np.ndarray]:
    """Return full 78-dim (lb, ub) vectors matching the user specification."""
    lb = np.zeros(PropellerDesignEvaluator.N_TOTAL, dtype=np.float64)
    ub = np.zeros(PropellerDesignEvaluator.N_TOTAL, dtype=np.float64)

    # Chord control points [0.10, 0.50, 0.75, 1.00]
    lb[0:4] = [0.30, 0.15, 0.15, 0.10]
    ub[0:4] = [0.40, 0.45, 0.45, 0.35]

    # Twist control points [0.10, 0.50, 0.75] (r=1.00 fixed at 0 deg)
    lb[4:7] = np.deg2rad([0.0, 0.0, 0.0])
    ub[4:7] = np.deg2rad([55.0, 45.0, 35.0])

    # Hover & cruise collective pitch [rad]
    lb[7], ub[7] = np.deg2rad(-5.0), np.deg2rad(30.0)
    lb[8], ub[8] = np.deg2rad(10.0), np.deg2rad(55.0)

    # Cruise angular velocity [rad/s]: [0.5 * Omega_hover, Omega_Mtip<=0.70]
    lb[9], ub[9] = spec.omega_cruise_min, spec.omega_cruise_max

    # 4 optimized airfoils x 17 CST params (+/- 20% of initial CST)
    for k, sec_idx in enumerate(OPT_AIRFOIL_INDICES):
        s = PropellerDesignEvaluator.N_PLANFORM + k * PropellerDesignEvaluator.N_CST_PER_SEC
        v0 = base_kulfans[sec_idx].to_vector(include_te=False)
        for j in range(PropellerDesignEvaluator.N_CST_PER_SEC):
            val = float(v0[j])
            if abs(val) < 1e-4:
                lo, hi = val - spec.cst_zero_halfwidth, val + spec.cst_zero_halfwidth
            else:
                a = val * (1.0 - spec.cst_rel_bound)
                b = val * (1.0 + spec.cst_rel_bound)
                lo, hi = min(a, b), max(a, b)
            lb[s + j] = lo
            ub[s + j] = hi
    return lb, ub


def build_initial_full_vector(spec: ProblemSpec, base_kulfans: List[fb.KulfanCSTAirfoil]) -> np.ndarray:
    """Construct a physically reasonable initial guess x0 (length 78)."""
    x0 = np.zeros(PropellerDesignEvaluator.N_TOTAL, dtype=np.float64)
    x0[0:4] = [0.35, 0.30, 0.24, 0.14]                # Initial chord [m]
    x0[4:7] = np.deg2rad([32.0, 14.0, 5.0])           # Monotonic twist [rad]
    x0[7] = np.deg2rad(10.0)                          # Hover collective [rad]
    x0[8] = np.deg2rad(34.0)                          # Cruise collective [rad]
    x0[9] = 0.85 * spec.omega_cruise_max              # Cruise omega [rad/s]
    for k, sec_idx in enumerate(OPT_AIRFOIL_INDICES):
        s = PropellerDesignEvaluator.N_PLANFORM + k * PropellerDesignEvaluator.N_CST_PER_SEC
        x0[s : s + PropellerDesignEvaluator.N_CST_PER_SEC] = base_kulfans[sec_idx].to_vector(include_te=False)
    return x0


def run_slsqp_stage(
    stage_name: str,
    evaluator: PropellerDesignEvaluator,
    x_init_full: np.ndarray,
    lb_full: np.ndarray,
    ub_full: np.ndarray,
    active_idx: List[int],
    include_twist_mono: bool,
    include_thickness: bool,
    maxiter: int = 80,
    ftol: float = 1e-6,
    method: str = "SLSQP",
) -> Tuple[np.ndarray, dict]:
    """Optimize a specified active subset of x_full using SLSQP with [0, 1] box scaling."""
    active = np.asarray(active_idx, dtype=int)
    compute_cst = bool(np.any(active >= PropellerDesignEvaluator.N_PLANFORM))

    lb_sub = lb_full[active]
    ub_sub = ub_full[active]
    span = np.maximum(ub_sub - lb_sub, 1e-12)
    z0 = np.clip((x_init_full[active] - lb_sub) / span, 0.0, 1.0)
    bounds_z = [(0.0, 1.0)] * active.size

    def _to_full(z: np.ndarray) -> np.ndarray:
        xf = x_init_full.copy()
        xf[active] = lb_sub + span * z
        return xf

    def _obj(z: np.ndarray) -> float:
        ev = evaluator.evaluate(_to_full(z), compute_cst_grad=compute_cst)
        return -ev["T_h"] / evaluator.spec.t_hover_scale

    def _obj_jac(z: np.ndarray) -> np.ndarray:
        ev = evaluator.evaluate(_to_full(z), compute_cst_grad=compute_cst)
        return (-ev["grad_Th"][active] / evaluator.spec.t_hover_scale) * span

    constraints = [
        # 1. Hover power <= 480 kW
        {
            "type": "ineq",
            "fun": lambda z: (evaluator.spec.p_hover_max_w - evaluator.evaluate(_to_full(z), compute_cst)["P_h"])
            / evaluator.spec.p_hover_max_w,
            "jac": lambda z: (-evaluator.evaluate(_to_full(z), compute_cst)["grad_Ph"][active] / evaluator.spec.p_hover_max_w)
            * span,
        },
        # 2. Cruise thrust >= 850 N
        {
            "type": "ineq",
            "fun": lambda z: (evaluator.evaluate(_to_full(z), compute_cst)["T_c"] - evaluator.spec.t_cruise_min_n)
            / evaluator.spec.t_cruise_min_n,
            "jac": lambda z: (evaluator.evaluate(_to_full(z), compute_cst)["grad_Tc"][active] / evaluator.spec.t_cruise_min_n)
            * span,
        },
        # 3. Cruise power <= 110 kW
        {
            "type": "ineq",
            "fun": lambda z: (evaluator.spec.p_cruise_max_w - evaluator.evaluate(_to_full(z), compute_cst)["P_c"])
            / evaluator.spec.p_cruise_max_w,
            "jac": lambda z: (-evaluator.evaluate(_to_full(z), compute_cst)["grad_Pc"][active] / evaluator.spec.p_cruise_max_w)
            * span,
        },
    ]

    # 4. Monotonic decreasing twist: tw[0] >= tw[1] >= tw[2]
    if include_twist_mono:
        def _twist_fun(z: np.ndarray) -> np.ndarray:
            xf = _to_full(z)
            return np.array([xf[4] - xf[5], xf[5] - xf[6]], dtype=np.float64)

        J_tw_full = np.zeros((2, PropellerDesignEvaluator.N_TOTAL), dtype=np.float64)
        J_tw_full[0, 4] = 1.0
        J_tw_full[0, 5] = -1.0
        J_tw_full[1, 5] = 1.0
        J_tw_full[1, 6] = -1.0
        J_tw_z = J_tw_full[:, active] * span[None, :]

        constraints.append({
            "type": "ineq",
            "fun": _twist_fun,
            "jac": lambda z: J_tw_z,
        })

    # 5. Airfoil max relative thickness & non-crossing constraints
    if include_thickness:
        constraints.append({
            "type": "ineq",
            "fun": lambda z: evaluator.eval_thickness_constraints(_to_full(z))[0],
            "jac": lambda z: evaluator.eval_thickness_constraints(_to_full(z))[1][:, active] * span[None, :],
        })

    t0 = time.perf_counter()
    n_eval_start = evaluator.n_evals
    if method == "ipopt":
        import fastopt as fo

        # Slightly nudge z0 off exact 0/1 bounds by 1e-6 for clean interior-point initialization
        z0_ip = np.clip(z0, 1e-6, 1.0 - 1e-6)
        opti = fo.Opti()
        z_var = opti.variable(shape=(active.size, 1), init=z0_ip, lb=0.0, ub=1.0, name="z")

        def _aero4_fun(zv: np.ndarray) -> np.ndarray:
            ev = evaluator.evaluate(_to_full(np.asarray(zv, dtype=np.float64).ravel()), compute_cst)
            return np.array([
                -ev["T_h"] / evaluator.spec.t_hover_scale,
                (evaluator.spec.p_hover_max_w - ev["P_h"]) / evaluator.spec.p_hover_max_w,
                (ev["T_c"] - evaluator.spec.t_cruise_min_n) / evaluator.spec.t_cruise_min_n,
                (evaluator.spec.p_cruise_max_w - ev["P_c"]) / evaluator.spec.p_cruise_max_w,
            ], dtype=np.float64)

        def _aero4_jac(zv: np.ndarray) -> np.ndarray:
            ev = evaluator.evaluate(_to_full(np.asarray(zv, dtype=np.float64).ravel()), compute_cst)
            return np.vstack([
                (-ev["grad_Th"][active] / evaluator.spec.t_hover_scale) * span,
                (-ev["grad_Ph"][active] / evaluator.spec.p_hover_max_w) * span,
                (ev["grad_Tc"][active] / evaluator.spec.t_cruise_min_n) * span,
                (-ev["grad_Pc"][active] / evaluator.spec.p_cruise_max_w) * span,
            ])

        aero_op = fo.CustomOp(
            forward_fn=_aero4_fun,
            shape=(4, 1),
            jacobian_fn=_aero4_jac,
            name="bemt_hover_cruise",
        )
        y_aero = aero_op(z_var)
        opti.minimize(y_aero[0])
        opti.subject_to(y_aero[1] >= 0.0)
        opti.subject_to(y_aero[2] >= 0.0)
        opti.subject_to(y_aero[3] >= 0.0)

        if include_twist_mono:
            c0_tw = _twist_fun(np.zeros(active.size, dtype=np.float64))
            opti.subject_to(J_tw_z @ z_var + c0_tw.reshape(-1, 1) >= 0.0)

        if include_thickness:
            n_tc_c = 2 * len(OPT_AIRFOIL_INDICES)
            tc_op = fo.CustomOp(
                forward_fn=lambda zv: evaluator.eval_thickness_constraints(
                    _to_full(np.asarray(zv, dtype=np.float64).ravel())
                )[0],
                shape=(n_tc_c, 1),
                jacobian_fn=lambda zv: evaluator.eval_thickness_constraints(
                    _to_full(np.asarray(zv, dtype=np.float64).ravel())
                )[1][:, active] * span[None, :],
                name="airfoil_thickness",
            )
            opti.subject_to(tc_op(z_var) >= 0.0)

        opti.solver(
            fo.solvers.ipopt.IPOPT.lbfgs(
                max_iter=maxiter,
                tol=ftol,
                acceptable_tol=ftol * 5.0,
                acceptable_constr_viol_tol=ftol * 5.0,
                acceptable_iter=15,
                limited_memory_max_history=40,
                mu_strategy="adaptive",
                print_level=IPOPT_PRINT_LEVEL,
            )
        )
        sol = opti.solve()
        dt = time.perf_counter() - t0
        x_opt = _to_full(np.asarray(sol.x, dtype=np.float64).ravel())
        ev_opt = evaluator.evaluate(x_opt, compute_cst_grad=False)
        n_it = len(sol.history)
        msg = sol._stats.get("message", sol._stats.get("status", ""))
        print(
            f"[{stage_name} | fastopt-IPOPT] success={sol.success} ({msg}) | "
            f"nit={n_it}, evals={evaluator.n_evals - n_eval_start}, time={dt:.2f}s"
        )
        print(
            f"    Hover : T={ev_opt['T_h']:8.1f} N, P={ev_opt['P_h']/1e3:6.2f} kW (<=480), FM={ev_opt['FM_h']:.4f}, "
            f"pitch_0={np.rad2deg(x_opt[7]):5.2f} deg"
        )
        m_tip_hel = np.sqrt((x_opt[9] * evaluator.spec.radius) ** 2 + evaluator.spec.v_cruise ** 2) / evaluator.spec.a_c
        print(
            f"    Cruise: T={ev_opt['T_c']:8.1f} N (>=850), P={ev_opt['P_c']/1e3:6.2f} kW (<=110), eta={ev_opt['eta_c']:.4f}, "
            f"Omega={x_opt[9]:5.2f} rad/s, M_tip_hel={m_tip_hel:.4f}, pitch_0={np.rad2deg(x_opt[8]):5.2f} deg"
        )
        return x_opt, ev_opt
    elif method == "trust-constr":
        def _aero_fun(z: np.ndarray) -> np.ndarray:
            ev = evaluator.evaluate(_to_full(z), compute_cst)
            return np.array([
                (evaluator.spec.p_hover_max_w - ev["P_h"]) / evaluator.spec.p_hover_max_w,
                (ev["T_c"] - evaluator.spec.t_cruise_min_n) / evaluator.spec.t_cruise_min_n,
                (evaluator.spec.p_cruise_max_w - ev["P_c"]) / evaluator.spec.p_cruise_max_w,
            ], dtype=np.float64)

        def _aero_jac(z: np.ndarray) -> np.ndarray:
            ev = evaluator.evaluate(_to_full(z), compute_cst)
            return np.vstack([
                (-ev["grad_Ph"][active] / evaluator.spec.p_hover_max_w) * span,
                (ev["grad_Tc"][active] / evaluator.spec.t_cruise_min_n) * span,
                (-ev["grad_Pc"][active] / evaluator.spec.p_cruise_max_w) * span,
            ])

        tc_constraints: list = [
            NonlinearConstraint(_aero_fun, np.zeros(3), np.full(3, np.inf), jac=_aero_jac, hess=BFGS()),
        ]
        if include_twist_mono:
            c0_tw = _twist_fun(np.zeros(active.size, dtype=np.float64))
            tc_constraints.append(LinearConstraint(J_tw_z, -c0_tw, np.full(2, np.inf)))
        if include_thickness:
            n_tc_c = 2 * len(OPT_AIRFOIL_INDICES)
            tc_constraints.append(
                NonlinearConstraint(
                    lambda z: evaluator.eval_thickness_constraints(_to_full(z))[0],
                    np.zeros(n_tc_c),
                    np.full(n_tc_c, np.inf),
                    jac=lambda z: evaluator.eval_thickness_constraints(_to_full(z))[1][:, active] * span[None, :],
                    hess=BFGS(),
                )
            )
        res = minimize(
            _obj,
            z0,
            method="trust-constr",
            jac=_obj_jac,
            hess=BFGS(),
            bounds=Bounds(np.zeros(active.size), np.ones(active.size), keep_feasible=True),
            constraints=tc_constraints,
            options={"maxiter": maxiter, "gtol": ftol, "xtol": ftol * 0.1, "barrier_tol": ftol, "verbose": 0},
        )
    else:
        class _PlateauReached(Exception):
            pass

        tracker = {
            "best_z": None,
            "best_T": -np.inf,
            "no_improve": 0,
            "nit": 0,
            "early_stopped": False,
        }

        def _is_feasible(xf: np.ndarray, ev: dict) -> bool:
            if (evaluator.spec.p_hover_max_w - ev["P_h"]) / evaluator.spec.p_hover_max_w < -5e-4:
                return False
            if (ev["T_c"] - evaluator.spec.t_cruise_min_n) / evaluator.spec.t_cruise_min_n < -5e-4:
                return False
            if (evaluator.spec.p_cruise_max_w - ev["P_c"]) / evaluator.spec.p_cruise_max_w < -5e-4:
                return False
            if include_twist_mono and (xf[4] - xf[5] < -1e-4 or xf[5] - xf[6] < -1e-4):
                return False
            if include_thickness:
                g_tc, _ = evaluator.eval_thickness_constraints(xf)
                if float(np.min(g_tc)) < -1e-3:
                    return False
            return True

        def _slsqp_cb(zk: np.ndarray) -> None:
            tracker["nit"] += 1
            xf = _to_full(zk)
            ev = evaluator.evaluate(xf, compute_cst_grad=False)
            if _is_feasible(xf, ev):
                if ev["T_h"] > tracker["best_T"] + PLATEAU_TOL_N:
                    tracker["best_T"] = ev["T_h"]
                    tracker["best_z"] = zk.copy()
                    tracker["no_improve"] = 0
                else:
                    if ev["T_h"] > tracker["best_T"]:
                        tracker["best_T"] = ev["T_h"]
                        tracker["best_z"] = zk.copy()
                    tracker["no_improve"] += 1
                    if tracker["no_improve"] >= PLATEAU_PATIENCE:
                        tracker["early_stopped"] = True
                        raise _PlateauReached()

        res = None
        try:
            res = minimize(
                _obj,
                z0,
                method="SLSQP",
                jac=_obj_jac,
                bounds=bounds_z,
                constraints=constraints,
                callback=_slsqp_cb,
                options={"maxiter": maxiter, "ftol": ftol, "disp": False},
            )
        except _PlateauReached:
            pass

    dt = time.perf_counter() - t0
    if method == "SLSQP" and tracker["best_z"] is not None:
        z_final = tracker["best_z"] if (tracker["early_stopped"] or res is None or not res.success) else res.x
        xf_cand = _to_full(z_final)
        ev_cand = evaluator.evaluate(xf_cand, compute_cst_grad=False)
        if not _is_feasible(xf_cand, ev_cand):
            z_final = tracker["best_z"]
        x_opt = _to_full(z_final)
        ev_opt = evaluator.evaluate(x_opt, compute_cst_grad=False)
        if tracker["early_stopped"]:
            print(
                f"[{stage_name} | SLSQP] converged=True (plateau: dT_h < {PLATEAU_TOL_N:.1f} N for {PLATEAU_PATIENCE} iters) | "
                f"nit={tracker['nit']}, evals={evaluator.n_evals - n_eval_start}, time={dt:.2f}s"
            )
        else:
            print(
                f"[{stage_name} | SLSQP] success={res.success} status={res.status} ({res.message}) | "
                f"nit={res.nit}, evals={evaluator.n_evals - n_eval_start}, time={dt:.2f}s"
            )
    else:
        x_opt = _to_full(res.x)
        ev_opt = evaluator.evaluate(x_opt, compute_cst_grad=False)
        print(
            f"[{stage_name} | {method}] success={res.success} status={res.status} ({res.message}) | "
            f"nit={res.nit}, evals={evaluator.n_evals - n_eval_start}, time={dt:.2f}s"
        )
    print(
        f"    Hover : T={ev_opt['T_h']:8.1f} N, P={ev_opt['P_h']/1e3:6.2f} kW (<=480), FM={ev_opt['FM_h']:.4f}, "
        f"pitch_0={np.rad2deg(x_opt[7]):5.2f} deg"
    )
    m_tip_hel = np.sqrt((x_opt[9] * evaluator.spec.radius) ** 2 + evaluator.spec.v_cruise ** 2) / evaluator.spec.a_c
    print(
        f"    Cruise: T={ev_opt['T_c']:8.1f} N (>=850), P={ev_opt['P_c']/1e3:6.2f} kW (<=110), eta={ev_opt['eta_c']:.4f}, "
        f"Omega={x_opt[9]:5.2f} rad/s, M_tip_hel={m_tip_hel:.4f}, pitch_0={np.rad2deg(x_opt[8]):5.2f} deg"
    )
    return x_opt, ev_opt


# =============================================================================
# 5. Optional Analytical Gradient Verification
# =============================================================================
def verify_analytical_gradients(evaluator: PropellerDesignEvaluator, x0: np.ndarray) -> None:
    """Check analytical gradients of T_h, P_h, T_c, P_c and thickness vs central FD."""
    print("\n--- Verifying Analytical Gradients vs Central Finite Differences ---")
    ev0 = evaluator.evaluate(x0, compute_cst_grad=True)
    _, J_tc = evaluator.eval_thickness_constraints(x0)

    # Sample planform, condition, and CST indices across all groups
    test_items = [
        (0, "chord[0.10]"),
        (1, "chord[0.50]"),
        (3, "chord[1.00]"),
        (4, "twist[0.10]"),
        (5, "twist[0.50]"),
        (7, "pitch_hover"),
        (8, "pitch_cruise"),
        (9, "omega_cruise"),
        (10, "CST_r0.30_lw0"),
        (18, "CST_r0.30_uw0"),
        (27, "CST_r0.50_lw0"),
        (44, "CST_r0.75_lw0"),
        (61, "CST_r1.00_lw0"),
    ]
    eps = 1e-6
    max_rel = 0.0
    print(f"  {'Variable':<16s} | {'err(T_h)':>9s} | {'err(P_h)':>9s} | {'err(T_c)':>9s} | {'err(P_c)':>9s} | {'err(tc)':>9s}")
    for idx, label in test_items:
        xp = x0.copy()
        xm = x0.copy()
        xp[idx] += eps
        xm[idx] -= eps
        evp = evaluator.evaluate(xp, compute_cst_grad=False)
        evm = evaluator.evaluate(xm, compute_cst_grad=False)

        errs = {}
        for name, g_key in [("T_h", "grad_Th"), ("P_h", "grad_Ph"), ("T_c", "grad_Tc"), ("P_c", "grad_Pc")]:
            fd = (evp[name] - evm[name]) / (2.0 * eps)
            ad = float(ev0[g_key][idx])
            rel = abs(ad - fd) / max(1.0, abs(fd))
            errs[name] = rel
            max_rel = max(max_rel, rel)

        rel_tc = 0.0
        if idx >= PropellerDesignEvaluator.N_PLANFORM:
            gp, _ = evaluator.eval_thickness_constraints(xp)
            gm, _ = evaluator.eval_thickness_constraints(xm)
            fd_tc = (gp - gm) / (2.0 * eps)
            ad_tc = J_tc[:, idx]
            rel_tc = float(np.max(np.abs(ad_tc - fd_tc) / np.maximum(1.0, np.abs(fd_tc))))
            max_rel = max(max_rel, rel_tc)

        print(
            f"  {label:<16s} | {errs['T_h']:9.2e} | {errs['P_h']:9.2e} | "
            f"{errs['T_c']:9.2e} | {errs['P_c']:9.2e} | {rel_tc:9.2e}"
        )

    print(f"  Max relative error across sampled planform/condition/CST/thickness gradients: {max_rel:.3e}")
    assert max_rel < 2e-3, f"Gradient verification failed: max_rel={max_rel}"


# =============================================================================
# 5b. Step 3.5: AeroSandbox XFoil Physical Polar Generation (Locked 6 Airfoils)
# =============================================================================
def build_xfoil_airfoil3d_tables(
    kafs: List[fb.KulfanCSTAirfoil],
    ev_ref: dict,
    nf_fallback_model: fb.NeuralFoilModel,
) -> List[fb.Airfoil3D]:
    """
    Generate shared-grid 3D (alpha, Re, Ma) Airfoil3D polar tables for all 6 locked
    airfoils using AeroSandbox's bundled XFoil executable, with seamless NeuralFoil
    backfill for any unconverged deep-stall or high-Mach points.
    """
    t0 = time.perf_counter()
    re_all = np.concatenate([
        np.asarray(ev_ref["res_h"].re, dtype=np.float64).ravel(),
        np.asarray(ev_ref["res_c"].re, dtype=np.float64).ravel(),
    ])
    ma_all = np.concatenate([
        np.asarray(ev_ref["res_h"].ma, dtype=np.float64).ravel(),
        np.asarray(ev_ref["res_c"].ma, dtype=np.float64).ravel(),
    ])
    re_min = max(5.0e4, 0.80 * float(np.min(re_all)))
    re_max = 1.20 * float(np.max(re_all))
    ma_max = min(0.72, 1.05 * float(np.max(ma_all)))

    alpha_deg = np.asarray(XFOIL_ALPHA_DEG, dtype=np.float64)
    alpha_rad = np.deg2rad(alpha_deg)
    re_grid = np.geomspace(re_min, re_max, max(2, int(XFOIL_N_RE)))
    ma_grid = np.linspace(0.0, ma_max, max(2, int(XFOIL_N_MA)))

    print("\n--- [Step 3.5] Generating AeroSandbox XFoil 3D Polars for 6 Locked Airfoils ---")
    print(
        f"  Grid: alpha=[{alpha_deg[0]:.0f}..{alpha_deg[-1]:.0f}] deg ({alpha_deg.size} pts), "
        f"Re=[{re_grid[0]:.2e}..{re_grid[-1]:.2e}] ({re_grid.size} pts), "
        f"Ma=[{ma_grid[0]:.2f}..{ma_grid[-1]:.2f}] ({ma_grid.size} pts), xtr={XFOIL_XTR:.2f}"
    )

    n_a, n_re, n_ma = alpha_deg.size, re_grid.size, ma_grid.size

    first_err: List[str] = []

    def _run_one_sweep(task):
        sec_idx, i_re, i_ma, asb_af = task
        try:
            xf = asb.XFoil(
                airfoil=asb_af,
                Re=float(re_grid[i_re]),
                mach=float(ma_grid[i_ma]),
                n_crit=float(XFOIL_N_CRIT),
                xtr_upper=float(XFOIL_XTR),
                xtr_lower=float(XFOIL_XTR),
                max_iter=100,
                timeout=float(XFOIL_TIMEOUT_S),
                xfoil_command=XFOIL_COMMAND,
                verbose=False,
            )
            res = xf.alpha(alpha_deg)
            return sec_idx, i_re, i_ma, res
        except Exception as exc:
            if not first_err:
                first_err.append(f"{type(exc).__name__}: {exc}")
            return sec_idx, i_re, i_ma, None

    asb_afs = []
    for sec_idx, kaf in enumerate(kafs):
        asb_kaf = asb.KulfanAirfoil(
            name=f"blade_sec_{sec_idx}",
            lower_weights=np.asarray(kaf.lower_weights, dtype=np.float64),
            upper_weights=np.asarray(kaf.upper_weights, dtype=np.float64),
            leading_edge_weight=float(kaf.leading_edge_weight),
            TE_thickness=float(kaf.TE_thickness),
        )
        asb_afs.append(asb_kaf.to_airfoil(n_coordinates_per_side=100))

    tasks = [
        (sec_idx, i_re, i_ma, asb_afs[sec_idx])
        for sec_idx in range(len(kafs))
        for i_re in range(n_re)
        for i_ma in range(n_ma)
    ]

    cl_tables = [np.full((n_a, n_re, n_ma), np.nan, dtype=np.float64) for _ in kafs]
    cd_tables = [np.full((n_a, n_re, n_ma), np.nan, dtype=np.float64) for _ in kafs]

    with ThreadPoolExecutor(max_workers=max(1, int(XFOIL_MAX_WORKERS))) as pool:
        for sec_idx, i_re, i_ma, res in pool.map(_run_one_sweep, tasks):
            if res is None or "alpha" not in res or len(res["alpha"]) == 0:
                continue
            a_conv = np.asarray(res["alpha"], dtype=np.float64)
            cl_conv = np.asarray(res["CL"], dtype=np.float64)
            cd_conv = np.asarray(res["CD"], dtype=np.float64)
            for av, clv, cdv in zip(a_conv, cl_conv, cd_conv):
                if not (np.isfinite(clv) and np.isfinite(cdv) and cdv > 0.0):
                    continue
                j = int(np.argmin(np.abs(alpha_deg - av)))
                if abs(alpha_deg[j] - av) < 1e-2:
                    cl_tables[sec_idx][j, i_re, i_ma] = clv
                    cd_tables[sec_idx][j, i_re, i_ma] = cdv

    if first_err:
        print(f"  [XFoil warning] First caught exception: {first_err[0]}")

    total_conv_all = int(sum(np.sum(np.isfinite(cl_t) & np.isfinite(cd_t)) for cl_t, cd_t in zip(cl_tables, cd_tables)))
    if total_conv_all == 0:
        raise RuntimeError(
            "XFoil converged 0 points across all 6 airfoils. "
            f"First error: {first_err[0] if first_err else 'unknown'}. "
            "Check XFOIL_COMMAND (ensure xfoil.exe is on PATH or set its full path) or set ENABLE_XFOIL_REFINE = False."
        )

    # Backfill any unconverged deep-stall points with NeuralFoil at the exact same xtr/n_crit
    af3d_list: List[fb.Airfoil3D] = []
    total_pts = n_a * n_re * n_ma
    for sec_idx, kaf in enumerate(kafs):
        cl_3d = cl_tables[sec_idx]
        cd_3d = cd_tables[sec_idx]
        missing = ~np.isfinite(cl_3d) | ~np.isfinite(cd_3d)
        n_miss = int(np.sum(missing))
        if n_miss > 0:
            nf_af = fb.Airfoil3D.from_neuralfoil(
                model=nf_fallback_model,
                upper_weights=np.asarray(kaf.upper_weights, dtype=np.float64),
                lower_weights=np.asarray(kaf.lower_weights, dtype=np.float64),
                leading_edge_weight=float(kaf.leading_edge_weight),
                te_thickness=float(kaf.TE_thickness),
                n_crit=float(XFOIL_N_CRIT),
                xtr_upper=float(XFOIL_XTR),
                xtr_lower=float(XFOIL_XTR),
                aspect_ratio=10.0,
                enable_extrapolation=True,
                enable_compressibility=True,
            )
            ia, ire, ima = np.where(missing)
            cl_fb, cd_fb = nf_af.eval_batch(alpha_rad[ia], re_grid[ire], ma_grid[ima])
            cl_3d[missing] = cl_fb
            cd_3d[missing] = np.maximum(cd_fb, 1e-4)
        conv_pct = 100.0 * (total_pts - n_miss) / total_pts
        print(
            f"    Section r/R={AIRFOIL_SECTION_R_NORM[sec_idx]:4.2f}: "
            f"XFoil converged {total_pts - n_miss:3d}/{total_pts} ({conv_pct:5.1f}%), "
            f"backfilled {n_miss:2d} pts"
        )
        af3d_list.append(
            fb.create_3d_airfoil(
                alpha_deg_or_rad=alpha_deg,
                re_grid=re_grid,
                ma_grid=ma_grid,
                cl_3d=cl_3d,
                cd_3d=cd_3d,
                degrees=True,
                aspect_ratio=10.0,
                enable_extrapolation=True,
            )
        )

    print(f"  [XFoil 3D polar generation completed in {time.perf_counter() - t0:.2f} s]")
    return af3d_list


# =============================================================================
# 6. Step 4: Summary Table, Plots, JSON & 3D CAD Export
# =============================================================================
def run_step4_postprocess(
    evaluator: PropellerDesignEvaluator,
    history: List[Tuple[str, np.ndarray, dict]],
    out_dir: Path,
    save_plot: bool = True,
    show_plot: bool = False,
) -> fb.BladeCADCurves:
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = evaluator.spec

    print("\n" + "=" * 108)
    print("  Step 4 Summary: Baseline -> Step 1 (Planform) -> Step 2 (Airfoil) -> Step 3 (Full Coupled)")
    print("=" * 108)
    print(
        f"  {'Stage':<20s} | {'T_hov [N]':>9s} | {'P_hov [kW]':>10s} | {'FM_hov':>6s} | "
        f"{'T_cru [N]':>9s} | {'P_cru [kW]':>10s} | {'eta_cru':>7s} | {'W_cru':>6s} | {'M_tip':>6s}"
    )
    print("  " + "-" * 104)
    for label, x_vec, ev in history:
        m_hel = np.sqrt((x_vec[9] * spec.radius) ** 2 + spec.v_cruise ** 2) / spec.a_c
        print(
            f"  {label:<20s} | {ev['T_h']:9.1f} | {ev['P_h']/1e3:10.2f} | {ev['FM_h']:6.4f} | "
            f"{ev['T_c']:9.1f} | {ev['P_c']/1e3:10.2f} | {ev['eta_c']:7.4f} | {x_vec[9]:6.2f} | {m_hel:6.4f}"
        )

    # Check final airfoil thicknesses
    _, x_final, ev_final = history[-1]
    x_chk = np.linspace(0.01, 0.99, 199)
    print("\n  Final Optimized Airfoil Max Relative Thickness (t/c):")
    tc_report = {}
    for sec_idx in OPT_AIRFOIL_INDICES:
        r_pos = float(AIRFOIL_SECTION_R_NORM[sec_idx])
        tc_val = float(np.max(ev_final["kafs"][sec_idx].thickness_at(x_chk)))
        tc_req = MIN_TC_REQUIRED[sec_idx]
        tc_report[f"r_{r_pos:.2f}"] = {"tc_max": tc_val, "tc_min_req": tc_req}
        print(f"    r/R={r_pos:4.2f}: t/c_max = {tc_val:.4f} (required >= {tc_req:.2f})")

    # Save JSON summary
    json_path = out_dir / "propeller_4step_opt_result.json"
    payload = {
        "chord_ctrl_r_norm": list(spec.ctrl_r_norm),
        "chord_ctrl_m": x_final[0:4].tolist(),
        "twist_ctrl_deg": [float(np.rad2deg(x_final[4])), float(np.rad2deg(x_final[5])), float(np.rad2deg(x_final[6])), 0.0],
        "pitch_0_hover_deg": float(np.rad2deg(x_final[7])),
        "pitch_0_cruise_deg": float(np.rad2deg(x_final[8])),
        "omega_cruise_rad_s": float(x_final[9]),
        "hover": {"T_N": ev_final["T_h"], "P_kW": ev_final["P_h"] / 1e3, "FM": ev_final["FM_h"]},
        "cruise": {"T_N": ev_final["T_c"], "P_kW": ev_final["P_c"] / 1e3, "eta": ev_final["eta_c"]},
        "airfoil_tc": tc_report,
        "airfoil_cst": {
            f"r_{AIRFOIL_SECTION_R_NORM[i]:.2f}": {
                "upper_weights": ev_final["kafs"][i].upper_weights.tolist(),
                "lower_weights": ev_final["kafs"][i].lower_weights.tolist(),
                "leading_edge_weight": float(ev_final["kafs"][i].leading_edge_weight),
                "te_thickness": float(ev_final["kafs"][i].TE_thickness),
            }
            for i in range(len(AIRFOIL_SECTION_R_NORM))
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  [Saved optimization results to {json_path.resolve()}]")

    # Build & export 3D blade CAD section and guide curves (all 6 sections: 2 fixed + 4 optimized)
    sweep_curve = (
        fb.BSplineCurve(CAD_SWEEP_CTRL_R, CAD_SWEEP_CTRL_M, CAD_SWEEP_DEGREE)
        if np.any(np.abs(CAD_SWEEP_CTRL_M) > 0.0)
        else None
    )
    anhedral_curve = (
        fb.BSplineCurve(CAD_ANHEDRAL_CTRL_R, CAD_ANHEDRAL_CTRL_M, CAD_ANHEDRAL_DEGREE)
        if np.any(np.abs(CAD_ANHEDRAL_CTRL_M) > 0.0)
        else None
    )
    cad_dir = out_dir / "cad_curves"
    cad_curves = fb.build_blade_cad_curves(
        geom=ev_final["geom"],
        section_airfoils=ev_final["kafs"],  # Full 6 sections (r/R = 0.10, 0.20 fixed + 0.30, 0.50, 0.75, 1.00 opt)
        section_r_norm=AIRFOIL_SECTION_R_NORM,
        n_sections=CAD_N_SECTIONS,
        pitch_0_rad=0.0,
        pitch_axis_xc=CAD_PITCH_AXIS_XC,
        axis_sweep_angle=float(np.deg2rad(CAD_AXIS_SWEEP_DEG)),
        axis_pivot_r=CAD_AXIS_PIVOT_R_NORM * spec.radius,
        sweep_curve=sweep_curve,
        anhedral_curve=anhedral_curve,
        te_abs_min_m=CAD_TE_ABS_MIN_M,
        te_abs_max_m=CAD_TE_ABS_MAX_M,
        unit=CAD_UNIT,
        r_norm_out=CAD_R_NORM_OUT,
        n_guide_pts=CAD_N_GUIDE_PTS,
        n_pts_per_side=CAD_N_PTS_PER_SIDE,
        section_normal_mode=CAD_SECTION_NORMAL_MODE
    )
    fb.export_blade_cad_files(cad_curves, output_dir=cad_dir, split_upper_lower=True, fmt="csv")
    print(f"  [Exported 3D blade CAD curves ({len(ev_final['kafs'])} input -> {len(cad_curves.r_norm)} lofted sections) to {cad_dir.resolve()}]")

    if not save_plot and not show_plot:
        return cad_curves

    import matplotlib.pyplot as plt

    _, x_base, ev_base = history[0]
    r_norm = np.asarray(ev_final["geom"].r, dtype=np.float64) / spec.radius

    fig, axes = plt.subplots(2, 4, figsize=(19.0, 8.6))
    ax_c, ax_t, ax_cl, ax_aoa, ax_af0, ax_af1, ax_af2, ax_af3 = axes.ravel()

    # 1. Chord distribution (with dashed B-spline control polygon)
    ax_c.plot(r_norm, np.asarray(ev_base["geom"].chord) * 1e3, "k--", lw=1.6, label="Baseline")
    ax_c.plot(r_norm, np.asarray(ev_final["geom"].chord) * 1e3, "#1f77b4", lw=2.2, label="Final Opt")
    ax_c.plot(
        spec.ctrl_r_norm,
        x_final[0:4] * 1e3,
        color="#d62728",
        ls="--",
        lw=1.3,
        marker="o",
        ms=5.5,
        zorder=5,
        label="Opt Ctrl Pts",
    )
    ax_c.set_xlabel("r/R")
    ax_c.set_ylabel("Chord [mm]")
    ax_c.set_title("Chord Distribution")
    ax_c.grid(True, alpha=0.3)
    ax_c.legend(fontsize=8)

    # 2. Twist distribution (with dashed B-spline control polygon)
    twist_ctrl_deg_final = np.array(
        [np.rad2deg(x_final[4]), np.rad2deg(x_final[5]), np.rad2deg(x_final[6]), 0.0],
        dtype=np.float64,
    )
    ax_t.plot(r_norm, np.rad2deg(ev_base["geom"].twist), "k--", lw=1.6, label="Baseline")
    ax_t.plot(r_norm, np.rad2deg(ev_final["geom"].twist), "#1f77b4", lw=2.2, label="Final Opt")
    ax_t.plot(
        spec.ctrl_r_norm,
        twist_ctrl_deg_final,
        color="#d62728",
        ls="--",
        lw=1.3,
        marker="o",
        ms=5.5,
        zorder=5,
        label="Opt Ctrl Pts",
    )
    ax_t.set_xlabel("r/R")
    ax_t.set_ylabel("Twist [deg]")
    ax_t.set_title("Twist Distribution (Tip Fixed = 0 deg)")
    ax_t.grid(True, alpha=0.3)
    ax_t.legend(fontsize=8)

    # 3. Spanwise Cl (Hover & Cruise)
    ax_cl.plot(r_norm, np.asarray(ev_base["res_h"].cl)[:, 0], "b--", lw=1.3, alpha=0.7, label="Hover Base")
    ax_cl.plot(r_norm, np.asarray(ev_final["res_h"].cl)[:, 0], "b-", lw=2.0, label="Hover Opt")
    ax_cl.plot(r_norm, np.asarray(ev_base["res_c"].cl)[:, 0], "r--", lw=1.3, alpha=0.7, label="Cruise Base")
    ax_cl.plot(r_norm, np.asarray(ev_final["res_c"].cl)[:, 0], "r-", lw=2.0, label="Cruise Opt")
    ax_cl.set_xlabel("r/R")
    ax_cl.set_ylabel("Sectional Cl")
    ax_cl.set_title("Spanwise Lift Coefficient")
    ax_cl.grid(True, alpha=0.3)
    ax_cl.legend(fontsize=8)

    # 4. Spanwise Angle of Attack (Hover & Cruise)
    ax_aoa.plot(r_norm, np.rad2deg(np.asarray(ev_base["res_h"].alpha)[:, 0]), "b--", lw=1.3, alpha=0.7, label="Hover Base")
    ax_aoa.plot(r_norm, np.rad2deg(np.asarray(ev_final["res_h"].alpha)[:, 0]), "b-", lw=2.0, label="Hover Opt")
    ax_aoa.plot(r_norm, np.rad2deg(np.asarray(ev_base["res_c"].alpha)[:, 0]), "r--", lw=1.3, alpha=0.7, label="Cruise Base")
    ax_aoa.plot(r_norm, np.rad2deg(np.asarray(ev_final["res_c"].alpha)[:, 0]), "r-", lw=2.0, label="Cruise Opt")
    ax_aoa.set_xlabel("r/R")
    ax_aoa.set_ylabel("Angle of Attack [deg]")
    ax_aoa.set_title("Spanwise Angle of Attack")
    ax_aoa.grid(True, alpha=0.3)
    ax_aoa.legend(fontsize=8)

    # 5-8. Individual Optimized vs Baseline Airfoil Shapes at r/R = 0.30, 0.50, 0.75, 1.00
    x_af = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 101)))
    af_panels = [(ax_af0, 2), (ax_af1, 3), (ax_af2, 4), (ax_af3, 5)]
    for ax_p, sec_idx in af_panels:
        r_lbl = f"r/R={AIRFOIL_SECTION_R_NORM[sec_idx]:.2f}"
        _, yu0, yl0 = ev_base["kafs"][sec_idx].surface_coordinates(x_af)
        _, yu1, yl1 = ev_final["kafs"][sec_idx].surface_coordinates(x_af)
        ax_p.plot(x_af, yu0, "k--", lw=1.3, alpha=0.70, label=f"{r_lbl} Base")
        ax_p.plot(x_af, yl0, "k--", lw=1.3, alpha=0.70)
        ax_p.plot(x_af, yu1, color="#1f77b4", lw=2.0, label=f"{r_lbl} Opt")
        ax_p.plot(x_af, yl1, color="#1f77b4", lw=2.0)
        ax_p.set_aspect("equal", adjustable="datalim")
        ax_p.set_xlabel("x/c")
        ax_p.set_ylabel("y/c")
        ax_p.set_title(f"Optimized Airfoil: {r_lbl}")
        ax_p.grid(True, alpha=0.3)
        ax_p.legend(fontsize=8)

    fig.suptitle(
        f"4-Step Propeller Optimization | Hover T: {ev_base['T_h']:.0f} -> {ev_final['T_h']:.0f} N "
        f"(FM={ev_final['FM_h']:.3f}) | Cruise eta={ev_final['eta_c']:.3f}",
        fontsize=12,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    if save_plot:
        fig_path = out_dir / "propeller_4step_opt_summary.png"
        plt.savefig(fig_path, dpi=160)
        print(f"  [Saved summary figure to {fig_path.resolve()}]")
    if show_plot:
        plt.show()
    return cad_curves


# =============================================================================
# 7. Main Entry Point
# =============================================================================
def main() -> fb.BladeCADCurves:
    spec = ProblemSpec()
    print("=" * 100)
    print("  Four-Step Propeller Optimization (fast_bemt + Native C++ NeuralFoil + SciPy SLSQP)")
    print("=" * 100)
    print(f"  NeuralFoil Schedule: Step 1-2 = '{MODEL_SIZE_COARSE}' -> Step 3-4 = '{MODEL_SIZE_FINE}'")
    print(f"  Hover  (0.0 km ISA): rho={spec.rho_h:.4f}, a={spec.a_h:.2f} m/s, Omega={spec.omega_hover:.1f} rad/s, P<=480 kW")
    print(
        f"  Cruise (4.5 km ISA): rho={spec.rho_c:.4f}, a={spec.a_c:.2f} m/s, V={spec.v_cruise:.2f} m/s, "
        f"Omega in [{spec.omega_cruise_min:.1f}, {spec.omega_cruise_max:.2f}] rad/s, T>=850 N, P<=110 kW"
    )

    base_kulfans = load_initial_kulfan_sections()
    nf_coarse = load_cpp_neuralfoil_model(model_size=MODEL_SIZE_COARSE, use_float32=False)
    eval_coarse = PropellerDesignEvaluator(spec, nf_coarse, base_kulfans)

    if MODEL_SIZE_FINE == MODEL_SIZE_COARSE:
        eval_fine = eval_coarse
    else:
        nf_fine = load_cpp_neuralfoil_model(model_size=MODEL_SIZE_FINE, use_float32=False)
        eval_fine = PropellerDesignEvaluator(spec, nf_fine, base_kulfans)

    lb_full, ub_full = build_full_bounds(spec, base_kulfans)
    x0 = build_initial_full_vector(spec, base_kulfans)

    if VERIFY_GRAD:
        verify_analytical_gradients(eval_coarse, x0)

    ev0 = eval_fine.evaluate(x0, compute_cst_grad=False)
    history = [("Baseline", x0.copy(), ev0)]
    print(
        f"\n[Baseline ({MODEL_SIZE_FINE})] Hover: T={ev0['T_h']:.1f} N, P={ev0['P_h']/1e3:.2f} kW, FM={ev0['FM_h']:.4f} | "
        f"Cruise: T={ev0['T_c']:.1f} N, P={ev0['P_c']/1e3:.2f} kW, eta={ev0['eta_c']:.4f}\n"
    )

    # Step 1: Planform (4 chord + 3 twist) + Operating Trim (2 collectives + cruise Omega) = 10 vars
    idx_step1 = list(range(0, 10))
    x1, ev1_c = run_slsqp_stage(
        f"Step 1: Planform ({MODEL_SIZE_COARSE})",
        eval_coarse, x0, lb_full, ub_full,
        active_idx=idx_step1,
        include_twist_mono=True,
        include_thickness=False,
        maxiter=MAXITER_STEP1,
        ftol=FTOL_STEP1,
        method=METHOD_STEP1,
    )
    ev1_eval = eval_fine.evaluate(x1, compute_cst_grad=False) if eval_fine is not eval_coarse else ev1_c
    history.append(("Step 1: Planform", x1.copy(), ev1_eval))

    # Step 2: Airfoil CST (4 x 17 = 68 vars) + Operating Trim (3 vars) = 71 vars, fixed Step 1 planform
    idx_step2 = [7, 8, 9] + list(range(10, PropellerDesignEvaluator.N_TOTAL))
    x2, ev2_c = run_slsqp_stage(
        f"Step 2: Airfoil CST ({MODEL_SIZE_COARSE})",
        eval_coarse, x1, lb_full, ub_full,
        active_idx=idx_step2,
        include_twist_mono=False,
        include_thickness=True,
        maxiter=MAXITER_STEP2,
        ftol=FTOL_STEP2,
        method=METHOD_STEP2,
    )
    ev2_eval = eval_fine.evaluate(x2, compute_cst_grad=False) if eval_fine is not eval_coarse else ev2_c
    history.append(("Step 2: Airfoil", x2.copy(), ev2_eval))

    # Step 3: Full Coupled Optimization (all 78 vars simultaneously) on fine model
    idx_step3 = list(range(0, PropellerDesignEvaluator.N_TOTAL))
    x3, ev3 = run_slsqp_stage(
        f"Step 3: Full Coupled ({MODEL_SIZE_FINE})",
        eval_fine, x2, lb_full, ub_full,
        active_idx=idx_step3,
        include_twist_mono=True,
        include_thickness=True,
        maxiter=MAXITER_STEP3,
        ftol=FTOL_STEP3,
        method=METHOD_STEP3,
    )
    history.append(("Step 3: Coupled", x3.copy(), ev3))

    # Optional Step 3.5: XFoil physical polar verification & locked-airfoil 10-var planform refinement
    eval_final = eval_fine
    if ENABLE_XFOIL_REFINE:
        locked_kafs = ev3["kafs"]
        xfoil_af3ds = build_xfoil_airfoil3d_tables(locked_kafs, ev3, eval_fine.nf_model)
        eval_xfoil = PropellerDesignEvaluator(
            spec,
            nf_model=None,
            base_kulfans=locked_kafs,
            locked_airfoil3d_list=xfoil_af3ds,
        )
        ev3_xf = eval_xfoil.evaluate(x3, compute_cst_grad=False)
        print(
            f"\n[Step 3 Verified on XFoil] Hover: T={ev3_xf['T_h']:.1f} N, P={ev3_xf['P_h']/1e3:.2f} kW, "
            f"FM={ev3_xf['FM_h']:.4f} | Cruise: T={ev3_xf['T_c']:.1f} N, P={ev3_xf['P_c']/1e3:.2f} kW, "
            f"eta={ev3_xf['eta_c']:.4f}\n"
        )
        history.append(("Step 3 (XFoil chk)", x3.copy(), ev3_xf))

        x4, ev4 = run_slsqp_stage(
            "Step 3.5: XFoil Planform",
            eval_xfoil, x3, lb_full, ub_full,
            active_idx=list(range(0, 10)),
            include_twist_mono=True,
            include_thickness=False,
            maxiter=MAXITER_STEP1,
            ftol=FTOL_STEP1,
            method=METHOD_STEP1,
        )
        history.append(("Step 3.5: XFoil Opt", x4.copy(), ev4))
        eval_final = eval_xfoil

    # Step 4: Post-processing, plots, JSON & 3D CAD export -> returns BladeCADCurves object
    curves = run_step4_postprocess(
        eval_final,
        history,
        out_dir=Path(OUT_DIR),
        save_plot=SAVE_PLOT,
        show_plot=SHOW_PLOT,
    )
    return curves

def export2NX_create(curves):
    import json
    from pathlib import Path

    template = """
import NXOpen
import NXOpen.Features
import json

data_file = "%(data_file)s"

with open(data_file, "r") as fin:
    data = json.load(fin)

session = NXOpen.Session.GetSession()
part = session.Parts.Work
markid = session.SetUndoMark(NXOpen.Session.MarkVisibility.Visible, "create blade")

for key,val in data.items():
    splineEX = part.Features.CreateStudioSplineBuilderEx(NXOpen.NXObject.Null)
    for i in val:
        pt = NXOpen.Point3d(i[0], i[1], i[2])
        pt = part.Points.CreatePoint(pt)
        gcons = splineEX.ConstraintManager.CreateGeometricConstraintData()
        gcons.Point = pt
        splineEX.ConstraintManager.Append(gcons)
    splineEX.Degree = min(3, max(1, len(val) - 1))
    splineEX.MatchKnotsType = NXOpen.Features.StudioSplineBuilderEx.MatchKnotsTypes.General
    spline= splineEX.Commit()
    spline.SetName(key)
    splineEX.Destroy()

session.UpdateManager.DoUpdate(markid)
"""
    data = {}
    for idx, af in enumerate(curves.sections_closed):
        data[f"af_{idx}"] = af.tolist()

    data["teup"] = curves.trailing_edge_upper.tolist()
    data["telo"] = curves.trailing_edge_lower.tolist()
    data["le"] = curves.leading_edge.tolist()
    data["stacking_axis"] = curves.stacking_axis.tolist()
    data["pitch_axis"] = curves.pitch_axis.tolist()

    data_file = Path("./runtime/opt_4step_output/data.json")
    data_file.parent.mkdir(parents=True, exist_ok=True)
    with open(data_file, "w") as fout:
        json.dump(data, fout)

    script_file=Path("./runtime/opt_4step_output/nx.py")
    script=template%{"data_file":data_file.resolve().as_posix()}
    script_file.write_text(script)


def export2NX_modify(curves):
    import json 
    from pathlib import Path

    template='''
import NXOpen
import NXOpen.Features
import json

data_file = "%(data_file)s"

with open(data_file, "r") as fin:
    data = json.load(fin)

session = NXOpen.Session.GetSession()
part = session.Parts.Work
markid = session.SetUndoMark(NXOpen.Session.MarkVisibility.Visible, "modify blade")

fe_map={}
for fe in part.Features:
    fe_map[fe.Name]=fe

for key,val in data.items():
    spline = fe_map[key]
    splineEx = part.Features.CreateStudioSplineBuilderEx(spline)
    for idx,i in enumerate(val):
        geoCon = splineEx.ConstraintManager.FindItem(idx)
        pt = geoCon.Point
        pt.SetCoordinates(NXOpen.Point3d(i[0], i[1], i[2]))

    splineEx.Evaluate()
    spline= splineEx.Commit()
    splineEx.Destroy()
    
session.UpdateManager.DoUpdate(markid)

'''
    data = {}
    for idx, af in enumerate(curves.sections_closed):
        data[f"af_{idx}"] = af.tolist()

    data["teup"] = curves.trailing_edge_upper.tolist()
    data["telo"] = curves.trailing_edge_lower.tolist()
    data["le"] = curves.leading_edge.tolist()
    data["stacking_axis"] = curves.stacking_axis.tolist()
    data["pitch_axis"] = curves.pitch_axis.tolist()

    data_file = Path("./runtime/opt_4step_output/data.json")
    data_file.parent.mkdir(parents=True, exist_ok=True)
    with open(data_file, "w") as fout:
        json.dump(data, fout)

    script_file=Path("./runtime/opt_4step_output/nx.py")
    script=template%{"data_file":data_file.resolve().as_posix()}
    script_file.write_text(script)



if __name__ == "__main__":
    curves = main()
    # export2NX_create(curves)
    export2NX_modify(curves)
    # Use `curves` (BladeCADCurves) directly below for your custom NX modeling script.
