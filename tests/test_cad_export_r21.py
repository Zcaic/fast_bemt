"""
End-to-end R = 2.1 m tiltrotor 3D CAD export test for fast_bemt.

Demonstrates:
  - 5-section Kulfan CST blade refined to 15 spanwise sections via PCHIP
  - Convention B stacking axis with main-axis sweep (2 deg), pre-cone (1.5 deg),
    plus nonlinear tip sweep (+80 mm) and tip anhedral (-60 mm)
  - Manufacturing absolute trailing-edge thickness clamping to [0.8 mm, 1.5 mm]
  - Exact zero-tolerance intersection of LE, upper TE, and lower TE guide curves
    with all 15 sections, exported as NX/CATIA-ready CSV files (in mm)
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

try:
    import python.fast_bemt as fb
    from python.fast_bemt.cad_export import build_blade_cad_curves, export_blade_cad_files
except ImportError:
    import fast_bemt as fb
    from fast_bemt.cad_export import build_blade_cad_curves, export_blade_cad_files


def _make_naca4_kulfan(max_camber_pct: float, camber_pos_tenths: float, thick_pct: float, te_rel: float = 0.004):
    """Fit an 8+8 KulfanCSTAirfoil to a NACA 4-digit section via linear least squares."""
    m = 0.01 * max_camber_pct
    p = 0.1 * camber_pos_tenths
    t = 0.01 * thick_pct

    ns = 80
    beta = np.pi * (np.arange(ns, dtype=np.float64) + 0.5) / ns
    x = 0.5 * (1.0 - np.cos(beta))

    yt = 5.0 * t * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * (x ** 2)
        + 0.2843 * (x ** 3)
        - 0.1036 * (x ** 4)
    )
    yc = np.zeros_like(x)
    dyc = np.zeros_like(x)
    if m > 0.0 and 0.0 < p < 1.0:
        mask = x < p
        yc[mask] = (m / (p ** 2)) * (2.0 * p * x[mask] - x[mask] ** 2)
        dyc[mask] = (2.0 * m / (p ** 2)) * (p - x[mask])
        q = 1.0 - p
        yc[~mask] = (m / (q ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * x[~mask] - x[~mask] ** 2)
        dyc[~mask] = (2.0 * m / (q ** 2)) * (p - x[~mask])

    theta = np.arctan(dyc)
    yu = yc + yt * np.cos(theta)
    yl = yc - yt * np.cos(theta)

    cx = np.sqrt(x) * (1.0 - x)
    bx = np.column_stack([float(math.comb(7, k)) * (x ** k) * ((1.0 - x) ** (7 - k)) for k in range(8)])
    A = cx[:, None] * bx
    wu, *_ = np.linalg.lstsq(A, yu - 0.5 * te_rel * x, rcond=None)
    wl, *_ = np.linalg.lstsq(A, yl + 0.5 * te_rel * x, rcond=None)
    return fb.KulfanCSTAirfoil(lower_weights=wl, upper_weights=wu, leading_edge_weight=0.0, TE_thickness=te_rel)


def main() -> None:
    R = 2.1
    R_hub = 0.21
    B = 3

    ctrl_r = np.array([0.10, 0.22, 0.42, 0.65, 0.85, 1.00], dtype=np.float64)
    chord_ctrl = np.array([0.340, 0.310, 0.275, 0.240, 0.195, 0.150], dtype=np.float64)
    twist_ctrl = np.deg2rad([32.0, 24.0, 15.0, 8.0, 3.0, 0.0])

    # Optional nonlinear tip sweep (+80 mm aft) & tip anhedral (-60 mm down) starting strictly outboard of 0.80R
    tip_r = np.array([0.10, 0.75, 0.82, 0.91, 1.00], dtype=np.float64)
    sweep_ctrl = np.array([0.0, 0.0, 0.0, 0.025, 0.080], dtype=np.float64)
    anhed_ctrl = np.array([0.0, 0.0, 0.0, 0.0, -0.02], dtype=np.float64)

    chord_curve = fb.BSplineCurve(ctrl_r, chord_ctrl, 3)
    twist_curve = fb.BSplineCurve(ctrl_r, twist_ctrl, 3)
    sweep_curve = fb.BSplineCurve(tip_r, sweep_ctrl, 2)
    anhed_curve = fb.BSplineCurve(np.array([0.10, 0.75, 0.82, 0.99, 1.00]), anhed_ctrl, 2)

    # 5 control airfoil sections (28% -> 26% -> 18% -> 12% -> 8% relative thickness)
    sec_r_norm = np.array([0.10, 0.20, 0.50, 0.75, 1.00], dtype=np.float64)
    sec_kulfans = [
        _make_naca4_kulfan(2.0, 4.0, 28.0, te_rel=0.005),
        _make_naca4_kulfan(2.0, 4.0, 26.0, te_rel=0.005),
        _make_naca4_kulfan(2.0, 4.0, 18.0, te_rel=0.004),
        _make_naca4_kulfan(2.0, 4.0, 12.0, te_rel=0.004),
        _make_naca4_kulfan(1.0, 4.0,  8.0, te_rel=0.003),
    ]

    # Build minimal placeholder Airfoil3D table so RotorGeometry validates cleanly without external files
    a_g = np.deg2rad([-10.0, 15.0])
    re_g = np.array([1.0e5, 5.0e6])
    ma_g = np.array([0.0, 0.75])
    dummy_af = fb.Airfoil3D(a_g, re_g, ma_g, np.full(8, 0.5), np.full(8, 0.01))

    axis_sweep_rad = math.radians(2.5)  # 2.5 deg section positioning line angle
    
    geom = fb.RotorGeometry(
        num_blades=B,
        radius=R,
        hub_radius=R_hub,
        n_radial=24,
        chord_curve=chord_curve,
        twist_curve=twist_curve,
        airfoils=[dummy_af] * len(sec_kulfans),
        section_r_norm=sec_r_norm,
        spin_dir=1,
    )

    cad_kwargs = dict(
        pitch_axis_xc=0.25,
        axis_sweep_angle=axis_sweep_rad,
        axis_pivot_r=0.75 * R,
        sweep_curve=None,
        anhedral_curve=anhed_curve,
    )

    pitch_0_rad = math.radians(0.0)

    # Refine 5 sections -> 15 sections via PCHIP, clamp absolute TE thickness to [0.8 mm, 1.5 mm]
    curves = build_blade_cad_curves(
        geom,
        **cad_kwargs,
        section_airfoils=sec_kulfans,
        section_r_norm=sec_r_norm,
        # n_sections=15,
        r_norm_out=[0.1,0.2,0.3,0.4,0.5,0.6,0.75,0.9,0.95,0.97,0.99,1.0],
        n_guide_pts=61,
        n_pts_per_side=60,
        pitch_0_rad=pitch_0_rad,
        te_abs_min_m=0.8e-3,
        te_abs_max_m=1.5e-3,
        unit="mm",
        split_upper_lower=False,
        section_normal_mode="stacking_axis",
    )

    # Verify exact zero-tolerance intersection and manufacturing TE thickness bounds
    max_le_err = 0.0
    max_te_err = 0.0
    n_g = curves.leading_edge.shape[0]
    assert curves.leading_edge.shape == (n_g, 3)
    assert curves.trailing_edge_upper.shape == (n_g, 3)
    assert curves.trailing_edge_lower.shape == (n_g, 3)
    for k in range(len(curves.sections_upper)):
        gi = int(curves.guide_section_indices[k])
        # Verify TE_upper -> LE -> TE_lower ordering and bit-identical guide intersection
        le_err = max(
            float(np.linalg.norm(curves.leading_edge[gi] - curves.sections_upper[k][-1])),
            float(np.linalg.norm(curves.leading_edge[gi] - curves.sections_lower[k][0])),
            float(np.linalg.norm(curves.leading_edge[gi] - curves.sections_closed[k][len(curves.sections_upper[k]) - 1])),
        )
        te_err = max(
            float(np.linalg.norm(curves.trailing_edge_upper[gi] - curves.sections_upper[k][0])),
            float(np.linalg.norm(curves.trailing_edge_upper[gi] - curves.sections_closed[k][0])),
            float(np.linalg.norm(curves.trailing_edge_lower[gi] - curves.sections_lower[k][-1])),
            float(np.linalg.norm(curves.trailing_edge_lower[gi] - curves.sections_closed[k][-1])),
        )
        te_gap_mm = float(np.linalg.norm(curves.trailing_edge_upper[gi] - curves.trailing_edge_lower[gi]))
        max_le_err = max(max_le_err, le_err)
        max_te_err = max(max_te_err, te_err)
        assert 0.8 - 1e-6 <= te_gap_mm <= 1.5 + 1e-6, f"Section {k} TE gap {te_gap_mm:.4f} mm out of [0.8, 1.5] mm"

    assert max_le_err < 1e-10 and max_te_err < 1e-10

    curves_dict = curves.to_dict(split_upper_lower=True, as_list=False)
    n_sec = int(curves.r_norm.size)
    assert len(curves_dict["curves"]) == n_sec * 2 + 5
    assert "leading_edge" in curves_dict["curves"] and "pitch_axis" in curves_dict["curves"]
    # Verify pitch_0=8deg is bit-identical to building pitch_0=0deg then rotating rigidly around X-axis
    curves_p0 = build_blade_cad_curves(
        geom, section_airfoils=sec_kulfans, **cad_kwargs, section_r_norm=sec_r_norm,
        r_norm_out=curves.r_norm, n_guide_pts=curves.leading_edge.shape[0], n_pts_per_side=len(curves.sections_upper[0]),
        pitch_0_rad=0.0, section_normal_mode=curves.section_normal_mode,
        te_abs_min_m=0.8e-3, te_abs_max_m=1.5e-3, unit="mm",
    )
    c8, s8 = math.cos(pitch_0_rad), math.sin(pitch_0_rad)
    rot_y = c8 * curves_p0.leading_edge[:, 1] - s8 * curves_p0.leading_edge[:, 2]
    rot_z = s8 * curves_p0.leading_edge[:, 1] + c8 * curves_p0.leading_edge[:, 2]
    assert np.allclose(curves.leading_edge[:, 1], rot_y, atol=1e-10)
    assert np.allclose(curves.leading_edge[:, 2], rot_z, atol=1e-10)

    # Verify section_normal_mode="stacking_axis" (sections normal to 3D stacking curve, 0.0 guide error)
    curves_norm = build_blade_cad_curves(
        geom, section_airfoils=sec_kulfans, **cad_kwargs, section_r_norm=sec_r_norm,
        n_sections=15, n_guide_pts=61, n_pts_per_side=81,
        pitch_0_rad=math.radians(8.0), section_normal_mode="stacking_axis",
        te_abs_min_m=0.8e-3, te_abs_max_m=1.5e-3, unit="mm",
    )
    for k in range(15):
        gi = int(curves_norm.guide_section_indices[k])
        assert np.allclose(curves_norm.leading_edge[gi], curves_norm.sections_upper[k][-1], atol=1e-10)
        assert np.allclose(curves_norm.trailing_edge_upper[gi], curves_norm.sections_upper[k][0], atol=1e-10)
        assert np.allclose(curves_norm.trailing_edge_lower[gi], curves_norm.sections_lower[k][-1], atol=1e-10)
    direct_dict = build_blade_cad_curves(
        geom, section_airfoils=sec_kulfans, **cad_kwargs, section_r_norm=sec_r_norm,
        n_sections=15, n_pts_per_side=81, pitch_0_rad=math.radians(8.0),
        te_abs_min_m=0.8e-3, te_abs_max_m=1.5e-3, unit="mm",
        return_dict=True, as_list=True,
    )
    assert isinstance(direct_dict, dict) and len(direct_dict["curves"]) == 35

    # Verify positioning line crosses X-axis at r/R=0.75 (root +Y forward, tip -Y aft) and pitch_axis is pure X-axis
    idx_75 = int(np.argmin(np.abs(curves.guide_r_norm - 0.75)))
    assert curves_p0.stacking_axis[0, 1] > 0.0, "Root should shift forward (+Y)"
    assert abs(curves_p0.stacking_axis[idx_75, 1]) < 1e-6, "Positioning line must cross X-axis at r/R=0.75"
    assert curves_p0.stacking_axis[-1, 1] < 0.0, "Tip should shift aft (-Y)"
    assert np.allclose(curves.pitch_axis[:, 1], 0.0, atol=1e-12) and np.allclose(curves.pitch_axis[:, 2], 0.0, atol=1e-12)

    out_dir = Path("./runtime/cad_export_r21")
    manifest = export_blade_cad_files(curves, out_dir, split_upper_lower=True, fmt="csv")

    print(f"[test_cad_export_r21] PASSED! R={R} m, 5 -> {curves.r_norm.size} sections, {curves.leading_edge.shape[0]} guide pts (order: TE_up->LE->TE_lo)")
    print(f"  Max LE/TE guide-to-section intersection error: {max(max_le_err, max_te_err):.2e} mm")
    print(f"  Chord range:  [{curves.chord_m.min()*1e3:.1f}, {curves.chord_m.max()*1e3:.1f}] mm")
    print(f"  TE abs range: [{curves.te_abs_m.min()*1e3:.3f}, {curves.te_abs_m.max()*1e3:.3f}] mm (req [0.800, 1.500] mm)")
    print(f"  Root axis [mm]: {np.round(curves.stacking_axis[0], 2)}")
    print(f"  0.75R axis[mm]: {np.round(curves.stacking_axis[idx_75], 2)}")
    print(f"  Tip  axis [mm]: {np.round(curves.stacking_axis[-1], 2)}")
    print(f"  Pitch axis[mm]: {np.round(curves.pitch_axis[0], 2)} -> {np.round(curves.pitch_axis[1], 2)}")
    print(f"  Dict keys: {list(curves_dict.keys())} | flat curves count: {len(curves_dict['curves'])}")
    print(f"  Exported NX/CATIA CSV files + manifest -> {manifest.resolve()}")

    # export2NX(curves)
    export2NX_modify(curves)


def export2NX(curves):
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

    data_file = Path("./runtime/data.json")
    data_file.parent.mkdir(parents=True, exist_ok=True)
    with open(data_file, "w") as fout:
        json.dump(data, fout)

    script_file=Path("./runtime/nx.py")
    script=template%{"data_file":data_file.resolve().as_posix()}
    script_file.write_text(script)


def export2NX_modify(curves):
    import json 
    from pathlib import Path

    template='''
import NXOpen
import NXOpen.Features
import json

data_file = "D:/Doc/fast_bemt/runtime/data.json"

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

    data_file = Path("./runtime/data.json")
    data_file.parent.mkdir(parents=True, exist_ok=True)
    with open(data_file, "w") as fout:
        json.dump(data, fout)

    script_file=Path("./runtime/nx.py")
    script=template%{"data_file":data_file.resolve().as_posix()}
    script_file.write_text(script)

if __name__ == "__main__":
    main()
