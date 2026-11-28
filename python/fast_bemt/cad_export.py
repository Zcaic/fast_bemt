"""3D CAD blade section refinement (PCHIP), absolute TE thickness clamping, and curve export."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.interpolate import PchipInterpolator


@dataclass
class BladeCADCurves:
    """
    Exact intersecting 3D blade curves ready for Siemens NX or CATIA surfacing.

    Build pipeline:
      1. Construct the pitch = 0 blade using the 3D stacking line (axis_sweep_angle
         intersecting the X-axis at axis_pivot_r, plus optional nonlinear sweep_curve
         and anhedral_curve), with sections oriented either perpendicular to the X-axis
         ("x_axis") or normal to the 3D stacking axis ("stacking_axis").
      2. Apply rigid-body collective pitch rotation by pitch_0_rad around the X-axis
         (pitch_axis), matching NX rigid-body rotation verbatim.

    Coordinate ordering convention (standard Selig airfoil order):
      - sections_closed : TE_upper -> LE -> TE_lower  (shape: 2*n_pts_per_side - 1, 3)
      - sections_upper  : TE_upper -> LE              (shape: n_pts_per_side, 3)
      - sections_lower  : LE -> TE_lower              (shape: n_pts_per_side, 3)
    """

    r_norm: np.ndarray
    r_m: np.ndarray
    chord_m: np.ndarray
    twist_rad: np.ndarray
    te_abs_m: np.ndarray

    sections_closed: List[np.ndarray]
    sections_upper: List[np.ndarray]
    sections_lower: List[np.ndarray]

    guide_r_norm: np.ndarray
    guide_section_indices: np.ndarray
    leading_edge: np.ndarray
    trailing_edge_upper: np.ndarray
    trailing_edge_lower: np.ndarray
    stacking_axis: np.ndarray
    pitch_axis: np.ndarray             # (2, 3), pure X-axis [(0,0,0), (R,0,0)]

    section_normal_mode: str = "x_axis"
    unit: str = "mm"

    def to_dict(self, split_upper_lower: bool = True, as_list: bool = False) -> dict:
        """Return a dictionary containing all exportable curves and their 3D coordinates."""
        def _fmt(arr: np.ndarray):
            return arr.tolist() if as_list else arr

        flat_curves: dict = {}
        for k in range(self.r_norm.size):
            tag = f"section_{k + 1:02d}_r{int(round(self.r_norm[k] * 1000)):04d}"
            if split_upper_lower:
                flat_curves[f"{tag}_upper"] = _fmt(self.sections_upper[k])
                flat_curves[f"{tag}_lower"] = _fmt(self.sections_lower[k])
            else:
                flat_curves[f"{tag}_closed"] = _fmt(self.sections_closed[k])

        flat_curves["leading_edge"] = _fmt(self.leading_edge)
        flat_curves["trailing_edge_upper"] = _fmt(self.trailing_edge_upper)
        flat_curves["trailing_edge_lower"] = _fmt(self.trailing_edge_lower)
        flat_curves["stacking_axis"] = _fmt(self.stacking_axis)
        flat_curves["pitch_axis"] = _fmt(self.pitch_axis)

        return {
            "unit": self.unit,
            "section_normal_mode": self.section_normal_mode,
            "n_sections": int(self.r_norm.size),
            "n_guide_pts": int(self.guide_r_norm.size),
            "r_norm": _fmt(self.r_norm),
            "guide_r_norm": _fmt(self.guide_r_norm),
            "guide_section_indices": _fmt(self.guide_section_indices),
            "r_m": _fmt(self.r_m),
            "chord_m": _fmt(self.chord_m),
            "twist_deg": _fmt(np.rad2deg(self.twist_rad)),
            "te_abs_mm": _fmt(self.te_abs_m * 1000.0),
            "sections_upper": [_fmt(a) for a in self.sections_upper],
            "sections_lower": [_fmt(a) for a in self.sections_lower],
            "sections_closed": [_fmt(a) for a in self.sections_closed],
            "leading_edge": _fmt(self.leading_edge),
            "trailing_edge_upper": _fmt(self.trailing_edge_upper),
            "trailing_edge_lower": _fmt(self.trailing_edge_lower),
            "stacking_axis": _fmt(self.stacking_axis),
            "pitch_axis": _fmt(self.pitch_axis),
            "curves": flat_curves,
        }


def _cosine_xc(n_pts_per_side: int) -> np.ndarray:
    """Cosine-clustered chordwise distribution in [0, 1] from LE (0) to TE (1)."""
    beta = np.linspace(0.0, np.pi, int(n_pts_per_side), dtype=np.float64)
    return 0.5 * (1.0 - np.cos(beta))


def _eval_kulfan_surfaces(
    lower_w: np.ndarray,
    upper_w: np.ndarray,
    le_w: float,
    te_rel: float,
    xc: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate Kulfan CST upper and lower y/c at chordwise stations xc in [0, 1]."""
    nu = len(upper_w) - 1
    nl = len(lower_w) - 1
    cx = np.sqrt(np.clip(xc, 0.0, 1.0)) * (1.0 - xc)

    bu = np.column_stack(
        [float(math.comb(nu, k)) * (xc ** k) * ((1.0 - xc) ** (nu - k)) for k in range(nu + 1)]
    )
    bl = np.column_stack(
        [float(math.comb(nl, k)) * (xc ** k) * ((1.0 - xc) ** (nl - k)) for k in range(nl + 1)]
    )
    le_term = float(le_w) * xc * ((1.0 - xc) ** (nu + 1))
    y_up = cx * (bu @ upper_w) + le_term + 0.5 * float(te_rel) * xc
    y_lo = cx * (bl @ lower_w) + le_term - 0.5 * float(te_rel) * xc
    y_up[0] = 0.0
    y_lo[0] = 0.0
    return y_up, y_lo


def _split_and_resample_coords(coords: np.ndarray, xc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Split a closed 2D airfoil coordinate array into upper/lower surfaces resampled onto xc."""
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Airfoil coordinates must have shape (N, 2), got {pts.shape}.")
    le_idx = int(np.argmin(pts[:, 0]))
    side_a = pts[: le_idx + 1]
    side_b = pts[le_idx:]

    def _interp_side(side: np.ndarray) -> np.ndarray:
        order = np.argsort(side[:, 0])
        xs = side[order, 0]
        ys = side[order, 1]
        _, uniq_idx = np.unique(xs, return_index=True)
        xs = xs[uniq_idx]
        ys = ys[uniq_idx]
        return np.interp(xc, xs, ys)

    ya = _interp_side(side_a)
    yb = _interp_side(side_b)
    if float(np.mean(ya)) >= float(np.mean(yb)):
        y_up, y_lo = ya, yb
    else:
        y_up, y_lo = yb, ya
    y_up[0] = 0.0
    y_lo[0] = 0.0
    return y_up, y_lo


def build_refined_r_norm(
    section_r_norm: Sequence[float],
    n_sections: int = 15,
) -> np.ndarray:
    """
    Build a refined spanwise station vector of length n_sections that strictly
    includes every original control station in section_r_norm.
    """
    ctrl = np.sort(np.unique(np.asarray(section_r_norm, dtype=np.float64)))
    if ctrl.size < 2:
        raise ValueError("section_r_norm must contain at least 2 distinct stations.")
    if n_sections <= ctrl.size:
        return ctrl.copy()

    n_extra = int(n_sections) - int(ctrl.size)
    gaps = np.diff(ctrl)
    mids = 0.5 * (ctrl[:-1] + ctrl[1:])
    weights = gaps * (1.0 + 0.35 * np.exp(-((mids - ctrl[0]) / 0.15) ** 2)
                      + 0.35 * np.exp(-((ctrl[-1] - mids) / 0.18) ** 2))
    raw_counts = weights / np.sum(weights) * n_extra
    counts = np.floor(raw_counts).astype(int)
    rem = n_extra - int(np.sum(counts))
    if rem > 0:
        frac_order = np.argsort(-(raw_counts - counts))
        for idx in frac_order[:rem]:
            counts[idx] += 1

    stations = [float(ctrl[0])]
    for i, cnt in enumerate(counts):
        if cnt > 0:
            sub = np.linspace(ctrl[i], ctrl[i + 1], cnt + 2, dtype=np.float64)[1:-1]
            stations.extend(sub.tolist())
        stations.append(float(ctrl[i + 1]))
    return np.asarray(stations, dtype=np.float64)


def _eval_curve_array(curve: Any, r_norm: np.ndarray) -> np.ndarray:
    """Evaluate a fast_bemt BSplineCurve (or callable) at r_norm array; empty => zeros."""
    if curve is None:
        return np.zeros_like(r_norm, dtype=np.float64)
    if hasattr(curve, "empty") and curve.empty():
        return np.zeros_like(r_norm, dtype=np.float64)
    if hasattr(curve, "n_ctrl") and int(curve.n_ctrl) == 0:
        return np.zeros_like(r_norm, dtype=np.float64)
    if hasattr(curve, "ctrl_vals") and len(curve.ctrl_vals) == 0:
        return np.zeros_like(r_norm, dtype=np.float64)
    if hasattr(curve, "eval_batch"):
        try:
            return np.asarray(curve.eval_batch(r_norm), dtype=np.float64)
        except ValueError as exc:
            if "n_ctrl (0)" in str(exc):
                return np.zeros_like(r_norm, dtype=np.float64)
            raise
    if callable(curve):
        return np.asarray(curve(r_norm), dtype=np.float64)
    raise TypeError(f"Unsupported curve object: {type(curve)}")


def _is_kulfan_like(obj: Any) -> bool:
    return (
        hasattr(obj, "lower_weights")
        and hasattr(obj, "upper_weights")
        and hasattr(obj, "leading_edge_weight")
    )


def _rotate_points_around_x(pts: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rigid-body rotation of (..., 3) points around the X-axis by angle_rad."""
    if abs(angle_rad) < 1e-15:
        return pts.copy()
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    out = pts.copy()
    y = pts[..., 1]
    z = pts[..., 2]
    out[..., 1] = c * y - s * z
    out[..., 2] = s * y + c * z
    return out


def _eval_3d_sections_pitch0(
    geom: Any,
    section_airfoils: Sequence[Any],
    sec_rn: np.ndarray,
    rn_eval: np.ndarray,
    xc: np.ndarray,
    section_normal_mode: str,
    te_abs_min_m: Optional[float],
    te_abs_max_m: Optional[float],
    scale: float,
    pitch_axis_xc: Optional[float] = None,
    axis_sweep_angle: Optional[float] = None,
    axis_pivot_r: Optional[float] = None,
    sweep_curve: Optional[Any] = None,
    anhedral_curve: Optional[Any] = None,
):
    """Evaluate pitch = 0 3D airfoil sections (TE_up -> LE -> TE_lo) and exact edge points."""
    R = float(geom.radius)
    spin_dir = int(getattr(geom, "spin_dir", 1))
    pitch_axis_xc_v = float(getattr(geom, "pitch_axis_xc", 0.25) if pitch_axis_xc is None else pitch_axis_xc)
    axis_sweep_v = float(getattr(geom, "axis_sweep_angle", 0.0) if axis_sweep_angle is None else axis_sweep_angle)
    axis_pivot_v = float(getattr(geom, "axis_pivot_r", 0.0) if axis_pivot_r is None else axis_pivot_r)
    sw_curve = getattr(geom, "sweep_curve", None) if sweep_curve is None else sweep_curve
    an_curve = getattr(geom, "anhedral_curve", None) if anhedral_curve is None else anhedral_curve

    r_m = rn_eval * R
    chord_m = _eval_curve_array(geom.chord_curve, rn_eval)
    twist_rad = _eval_curve_array(geom.twist_curve, rn_eval)
    sweep_nl = _eval_curve_array(sw_curve, rn_eval)
    anhed_nl = _eval_curve_array(an_curve, rn_eval)

    y_sweep_tot = (r_m - axis_pivot_v) * math.tan(axis_sweep_v) + sweep_nl
    z_anhed_tot = anhed_nl

    sgn = float(spin_dir)
    n_eval = rn_eval.size
    n_pts = xc.size

    # Build 3D stacking-axis coordinates and local unit tangents for section_normal_mode="stacking_axis"
    qc_pts = np.column_stack([r_m, -sgn * y_sweep_tot, z_anhed_tot])
    axis_tangents = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float64), (n_eval, 1))
    if section_normal_mode == "stacking_axis" and n_eval >= 2:
        # Smooth numerical tangent d(qc)/dr via PchipInterpolator derivative (full 3D sweep + anhedral)
        dqc_dr = PchipInterpolator(r_m, qc_pts, axis=0).derivative()(r_m)
        norms = np.linalg.norm(dqc_dr, axis=1, keepdims=True)
        axis_tangents = dqc_dr / np.maximum(norms, 1e-12)
    elif section_normal_mode == "anhedral_only" and n_eval >= 2:
        # Pure Y-translation for sweep (chord stays parallel to Y); tilt section normal ONLY in X-Z to follow anhedral
        anhed_pts = np.column_stack([r_m, np.zeros_like(r_m), z_anhed_tot])
        dan_dr = PchipInterpolator(r_m, anhed_pts, axis=0).derivative()(r_m)
        norms = np.linalg.norm(dan_dr, axis=1, keepdims=True)
        axis_tangents = dan_dr / np.maximum(norms, 1e-12)

    all_kulfan = all(_is_kulfan_like(af) for af in section_airfoils)
    y_up_grid = np.zeros((n_eval, n_pts), dtype=np.float64)
    y_lo_grid = np.zeros((n_eval, n_pts), dtype=np.float64)

    if all_kulfan:
        lo_mat = np.vstack([np.asarray(af.lower_weights, dtype=np.float64) for af in section_airfoils])
        up_mat = np.vstack([np.asarray(af.upper_weights, dtype=np.float64) for af in section_airfoils])
        le_vec = np.array([float(af.leading_edge_weight) for af in section_airfoils], dtype=np.float64)
        te_vec = np.array([float(getattr(af, "TE_thickness", getattr(af, "te_thickness", 0.0)))
                           for af in section_airfoils], dtype=np.float64)

        lo_interp = PchipInterpolator(sec_rn, lo_mat, axis=0)(rn_eval)
        up_interp = PchipInterpolator(sec_rn, up_mat, axis=0)(rn_eval)
        le_interp = PchipInterpolator(sec_rn, le_vec)(rn_eval)
        te_interp = PchipInterpolator(sec_rn, te_vec)(rn_eval)

        for k in range(n_eval):
            y_up_grid[k], y_lo_grid[k] = _eval_kulfan_surfaces(
                lo_interp[k], up_interp[k], float(le_interp[k]), float(te_interp[k]), xc
            )
    else:
        ctrl_up = np.zeros((sec_rn.size, n_pts), dtype=np.float64)
        ctrl_lo = np.zeros((sec_rn.size, n_pts), dtype=np.float64)
        for m, af in enumerate(section_airfoils):
            coords = af.coordinates if hasattr(af, "coordinates") else af
            ctrl_up[m], ctrl_lo[m] = _split_and_resample_coords(coords, xc)
        y_up_grid = PchipInterpolator(sec_rn, ctrl_up, axis=0)(rn_eval)
        y_lo_grid = PchipInterpolator(sec_rn, ctrl_lo, axis=0)(rn_eval)
        y_up_grid[:, 0] = 0.0
        y_lo_grid[:, 0] = 0.0

    te_abs_m = np.zeros(n_eval, dtype=np.float64)
    for k in range(n_eval):
        c_loc = max(float(chord_m[k]), 1e-6)
        te_rel_raw = max(float(y_up_grid[k, -1] - y_lo_grid[k, -1]), 0.0)
        te_m_raw = te_rel_raw * c_loc
        te_m_eff = te_m_raw
        if te_abs_min_m is not None:
            te_m_eff = max(te_m_eff, float(te_abs_min_m))
        if te_abs_max_m is not None:
            te_m_eff = min(te_m_eff, float(te_abs_max_m))
        delta_te_rel = (te_m_eff - te_m_raw) / c_loc
        if abs(delta_te_rel) > 1e-15:
            y_up_grid[k] += 0.5 * delta_te_rel * xc
            y_lo_grid[k] -= 0.5 * delta_te_rel * xc
        te_abs_m[k] = float(y_up_grid[k, -1] - y_lo_grid[k, -1]) * c_loc

    sections_upper: List[np.ndarray] = []
    sections_lower: List[np.ndarray] = []
    sections_closed: List[np.ndarray] = []
    leading_edge = np.zeros((n_eval, 3), dtype=np.float64)
    trailing_edge_upper = np.zeros((n_eval, 3), dtype=np.float64)
    trailing_edge_lower = np.zeros((n_eval, 3), dtype=np.float64)
    stacking_axis = np.zeros((n_eval, 3), dtype=np.float64)

    z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for k in range(n_eval):
        ck = float(chord_m[k])
        th = float(twist_rad[k])
        qc = qc_pts[k]

        if section_normal_mode in ("stacking_axis", "anhedral_only"):
            e_span = axis_tangents[k]
            e_up0 = z_hat - float(np.dot(z_hat, e_span)) * e_span
            e_up0 /= max(float(np.linalg.norm(e_up0)), 1e-12)
            e_le0 = sgn * np.cross(e_up0, e_span)
            e_le0 /= max(float(np.linalg.norm(e_le0)), 1e-12)
        else:
            e_le0 = np.array([0.0, sgn, 0.0], dtype=np.float64)
            e_up0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        e_le = math.cos(th) * e_le0 + math.sin(th) * e_up0
        e_up = -math.sin(th) * e_le0 + math.cos(th) * e_up0

        ds_le = (pitch_axis_xc_v - xc) * ck
        pts_up_le2te = qc[None, :] + ds_le[:, None] * e_le[None, :] + (y_up_grid[k] * ck)[:, None] * e_up[None, :]
        pts_lo_le2te = qc[None, :] + ds_le[:, None] * e_le[None, :] + (y_lo_grid[k] * ck)[:, None] * e_up[None, :]

        # Standard Selig order: TE_upper -> LE -> TE_lower
        pts_up_ordered = pts_up_le2te[::-1] * scale
        pts_lo_ordered = pts_lo_le2te * scale
        pts_closed = np.vstack([pts_up_ordered, pts_lo_ordered[1:]])

        sections_upper.append(pts_up_ordered)
        sections_lower.append(pts_lo_ordered)
        sections_closed.append(pts_closed)

        trailing_edge_upper[k] = pts_up_ordered[0]
        leading_edge[k] = pts_up_ordered[-1]
        trailing_edge_lower[k] = pts_lo_ordered[-1]
        stacking_axis[k] = qc * scale

    return (
        r_m, chord_m, twist_rad, te_abs_m,
        sections_closed, sections_upper, sections_lower,
        leading_edge, trailing_edge_upper, trailing_edge_lower, stacking_axis,
    )


def build_blade_cad_curves(
    geom: Any,
    section_airfoils: Sequence[Any],
    section_r_norm: Optional[Sequence[float]] = None,
    n_sections: int = 15,
    r_norm_out: Optional[Sequence[float]] = None,
    n_guide_pts: Optional[int] = None,
    n_pts_per_side: int = 81,
    pitch_0_rad: float = 0.0,
    pitch_axis_xc: Optional[float] = None,
    axis_sweep_angle: Optional[float] = None,
    axis_pivot_r: Optional[float] = None,
    sweep_curve: Optional[Any] = None,
    anhedral_curve: Optional[Any] = None,
    section_normal_mode: str = "x_axis",
    te_abs_min_m: Optional[float] = None,
    te_abs_max_m: Optional[float] = None,
    unit: str = "mm",
    return_dict: bool = False,
    split_upper_lower: bool = True,
    as_list: bool = False,
) -> Union[BladeCADCurves, dict]:
    """
    Generate refined 3D blade section curves (ordered TE_upper -> LE -> TE_lower)
    and exact intersecting guide/axis curves for Siemens NX or CATIA surfacing.

    Workflow:
      1. Build the pitch = 0 geometry from positioning-line sweep (axis_sweep_angle
         crossing X-axis at axis_pivot_r), local sweep_curve, and anhedral_curve.
      2. Orient sections either perpendicular to the X-axis ("x_axis") or normal to
         the 3D stacking axis ("stacking_axis").
      3. Rotate the entire 3D blade rigidly around the X-axis (pitch_axis) by pitch_0_rad.
    """
    if unit not in ("mm", "m"):
        raise ValueError(f"unit must be 'mm' or 'm', got '{unit}'.")
    if section_normal_mode not in ("x_axis", "stacking_axis", "anhedral_only"):
        raise ValueError("section_normal_mode must be 'x_axis', 'stacking_axis', or 'anhedral_only'.")
    if te_abs_min_m is not None and te_abs_max_m is not None and te_abs_min_m > te_abs_max_m:
        raise ValueError("te_abs_min_m must be <= te_abs_max_m.")

    sec_rn = np.asarray(
        geom.section_r_norm if section_r_norm is None else section_r_norm,
        dtype=np.float64,
    )
    if len(section_airfoils) != sec_rn.size or sec_rn.size < 2:
        raise ValueError("section_airfoils and section_r_norm must match and have length >= 2.")

    rn_out = (
        np.asarray(r_norm_out, dtype=np.float64)
        if r_norm_out is not None
        else build_refined_r_norm(sec_rn, n_sections=n_sections)
    )

    if n_guide_pts is None or int(n_guide_pts) <= rn_out.size:
        rn_guide = rn_out.copy()
        sec_idx_in_guide = np.arange(rn_out.size, dtype=int)
    else:
        rn_guide = build_refined_r_norm(rn_out, n_sections=int(n_guide_pts))
        sec_idx_in_guide = np.array(
            [int(np.argmin(np.abs(rn_guide - rv))) for rv in rn_out],
            dtype=int,
        )

    xc = _cosine_xc(n_pts_per_side)
    scale = 1000.0 if unit == "mm" else 1.0
    R = float(geom.radius)
    sgn = float(int(getattr(geom, "spin_dir", 1)))

    # Pure X-axis mechanical pitch axis [(0,0,0), (R,0,0)]
    pitch_axis_line = np.array([[0.0, 0.0, 0.0], [R * scale, 0.0, 0.0]], dtype=np.float64)

    # Stage 1: Construct pitch = 0 3D blade geometry
    (
        r_m_g, chord_m_g, twist_rad_g, te_abs_m_g,
        sec_closed_g, sec_upper_g, sec_lower_g,
        le_g, te_up_g, te_lo_g, axis_g,
    ) = _eval_3d_sections_pitch0(
        geom, section_airfoils, sec_rn, rn_guide, xc,
        section_normal_mode, te_abs_min_m, te_abs_max_m, scale,
        pitch_axis_xc=pitch_axis_xc,
        axis_sweep_angle=axis_sweep_angle,
        axis_pivot_r=axis_pivot_r,
        sweep_curve=sweep_curve,
        anhedral_curve=anhedral_curve,
    )

    sec_closed_out = [sec_closed_g[i] for i in sec_idx_in_guide]
    sec_upper_out = [sec_upper_g[i] for i in sec_idx_in_guide]
    sec_lower_out = [sec_lower_g[i] for i in sec_idx_in_guide]

    # Stage 2: Rigid-body collective pitch rotation around the X-axis (pitch_axis)
    if abs(pitch_0_rad) > 1e-15:
        rot_angle = sgn * float(pitch_0_rad)
        sec_closed_out = [_rotate_points_around_x(a, rot_angle) for a in sec_closed_out]
        sec_upper_out = [_rotate_points_around_x(a, rot_angle) for a in sec_upper_out]
        sec_lower_out = [_rotate_points_around_x(a, rot_angle) for a in sec_lower_out]
        le_g = _rotate_points_around_x(le_g, rot_angle)
        te_up_g = _rotate_points_around_x(te_up_g, rot_angle)
        te_lo_g = _rotate_points_around_x(te_lo_g, rot_angle)
        axis_g = _rotate_points_around_x(axis_g, rot_angle)
        twist_rad_g = twist_rad_g + float(pitch_0_rad)

    result = BladeCADCurves(
        r_norm=rn_guide[sec_idx_in_guide],
        r_m=r_m_g[sec_idx_in_guide],
        chord_m=chord_m_g[sec_idx_in_guide],
        twist_rad=twist_rad_g[sec_idx_in_guide],
        te_abs_m=te_abs_m_g[sec_idx_in_guide],
        sections_closed=sec_closed_out,
        sections_upper=sec_upper_out,
        sections_lower=sec_lower_out,
        guide_r_norm=rn_guide,
        guide_section_indices=sec_idx_in_guide,
        leading_edge=le_g,
        trailing_edge_upper=te_up_g,
        trailing_edge_lower=te_lo_g,
        stacking_axis=axis_g,
        pitch_axis=pitch_axis_line,
        section_normal_mode=section_normal_mode,
        unit=unit,
    )
    return result.to_dict(split_upper_lower=split_upper_lower, as_list=as_list) if return_dict else result


def export_blade_cad_files(
    curves: BladeCADCurves,
    output_dir: Union[str, Path],
    split_upper_lower: bool = True,
    fmt: str = "csv",
) -> Path:
    """
    Export all 3D blade section curves (TE_upper -> LE -> TE_lower), leading edge,
    upper/lower trailing edges, stacking axis, and X-axis pitch_axis to NX/CATIA files.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    delim = "," if fmt == "csv" else " "
    ext = "csv" if fmt == "csv" else "dat"

    def _save(name: str, arr: np.ndarray) -> str:
        fpath = out / f"{name}.{ext}"
        np.savetxt(fpath, arr, fmt="%.8f", delimiter=delim)
        return fpath.name

    files: dict = {"sections": [], "guides": {}}
    for k in range(curves.r_norm.size):
        tag = f"section_{k + 1:02d}_r{int(round(curves.r_norm[k] * 1000)):04d}"
        if split_upper_lower:
            fu = _save(f"{tag}_upper", curves.sections_upper[k])
            fl = _save(f"{tag}_lower", curves.sections_lower[k])
            files["sections"].append({"r_norm": float(curves.r_norm[k]), "upper": fu, "lower": fl})
        else:
            fc = _save(f"{tag}_closed", curves.sections_closed[k])
            files["sections"].append({"r_norm": float(curves.r_norm[k]), "closed": fc})

    files["guides"]["leading_edge"] = _save("guide_leading_edge", curves.leading_edge)
    files["guides"]["trailing_edge_upper"] = _save("guide_trailing_edge_upper", curves.trailing_edge_upper)
    files["guides"]["trailing_edge_lower"] = _save("guide_trailing_edge_lower", curves.trailing_edge_lower)
    files["guides"]["stacking_axis"] = _save("guide_stacking_axis", curves.stacking_axis)
    files["guides"]["pitch_axis"] = _save("guide_pitch_axis", curves.pitch_axis)

    manifest = {
        "unit": curves.unit,
        "section_order": "TE_upper -> LE -> TE_lower",
        "section_normal_mode": curves.section_normal_mode,
        "n_sections": int(curves.r_norm.size),
        "n_guide_pts": int(curves.guide_r_norm.size),
        "r_norm": curves.r_norm.tolist(),
        "guide_r_norm": curves.guide_r_norm.tolist(),
        "guide_section_indices": curves.guide_section_indices.tolist(),
        "chord_m": curves.chord_m.tolist(),
        "twist_deg": np.rad2deg(curves.twist_rad).tolist(),
        "te_abs_mm": (curves.te_abs_m * 1000.0).tolist(),
        "files": files,
    }
    manifest_path = out / "blade_cad_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
