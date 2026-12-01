"""Split the 23-DoF G1 hand mesh into forearm and palm collision meshes.

The hand body of the 23-DoF G1 (wrist pitch and yaw merged into it) carries one long mesh
from the forearm through the wrist to the fingertips. Its convex hull, which MuJoCo
collides with, bridges the wrist narrowing: the hull is 2.5 times the mesh volume and leaves
a gap of about 3 cm between the visible hand and its contact surface. Cutting the mesh at
the wrist narrowing (the smallest cross-section between the forearm and palm peaks) and
keeping both halves as separate collision meshes on the same body gives two tight hulls.
Kinematics and inertia are unchanged.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

STL_NAMES = {
    "left": "left_wrist_roll_rubber_hand.STL",
    "right": "right_wrist_roll_rubber_hand.STL",
}


def _cross_section_area(mesh: trimesh.Trimesh, x: float) -> float:
    """Signed area of the YZ cross-section at ``x`` (body frame). 0 if no intersection."""
    try:
        cross = mesh.section(
            plane_origin=[x, 0.0, 0.0],
            plane_normal=[1.0, 0.0, 0.0],
        )
        if cross is None:
            return 0.0
        # Use to_2D (new API); fall back to to_planar for older trimesh
        to_2d = getattr(cross, "to_2D", None) or cross.to_planar
        planar, _ = to_2d()
        return float(planar.area)
    except Exception:
        return 0.0


def _scan_cross_sections(
    mesh: trimesh.Trimesh, n_samples: int = 50, pad_mm: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample YZ cross-section area at ``n_samples`` X values. Returns (xs, areas)."""
    V = np.asarray(mesh.vertices)
    x_min, x_max = float(V[:, 0].min()), float(V[:, 0].max())
    pad = pad_mm / 1000.0
    xs = np.linspace(x_min + pad, x_max - pad, int(n_samples))
    areas = np.array([_cross_section_area(mesh, float(x)) for x in xs])
    return xs, areas


def _find_wrist_cut(xs: np.ndarray, areas: np.ndarray) -> float:
    """Locate the wrist narrowing: interior min between the forearm and palm peaks.

    The profile is expected to be bimodal (forearm peak near -x, palm peak near +x,
    narrowing in between). We take the argmin of the interior half (dropping 20%
    from each end to avoid capturing the thin tails near fingertips or the elbow
    clipping plane).
    """
    n = len(xs)
    pad = int(n * 0.2)
    interior_xs = xs[pad:n - pad]
    interior_areas = areas[pad:n - pad]
    if len(interior_xs) == 0:
        raise RuntimeError("not enough interior samples")
    idx = int(np.argmin(interior_areas))
    return float(interior_xs[idx])


def _print_profile(xs: np.ndarray, areas: np.ndarray, cut_x: float) -> None:
    """Print an ASCII histogram of cross-section area with a marker at cut_x."""
    amax = float(areas.max()) if areas.max() > 0 else 1.0
    print(f"  {'x (mm)':>8s}  {'area (mm^2)':>12s}  bar")
    for x, a in zip(xs, areas):
        bar_len = int(a / amax * 40)
        mark = "  <-- CUT" if abs(x - cut_x) < (xs[1] - xs[0]) / 2 else ""
        print(f"  {x * 1000:>8.1f}  {a * 1e6:>12.1f}  {'#' * bar_len}{mark}")


def _slice_mesh(mesh: trimesh.Trimesh, cut_x: float) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Cut ``mesh`` by the plane ``x = cut_x``. Returns (forearm, palm).

    Forearm = keep vertices with x <= cut_x (normal [+1,0,0] points into discard).
    Palm    = keep vertices with x >= cut_x (normal [-1,0,0] points into discard).
    ``cap=True`` adds a triangulated cap on the cut plane so each output is watertight.
    """
    # Use slice_mesh_plane (signature: plane_normal points into the KEPT side, so
    # invert the usual convention to match our intent).
    forearm = trimesh.intersections.slice_mesh_plane(
        mesh,
        plane_normal=[-1.0, 0.0, 0.0],
        plane_origin=[cut_x, 0.0, 0.0],
        cap=True,
    )
    palm = trimesh.intersections.slice_mesh_plane(
        mesh,
        plane_normal=[1.0, 0.0, 0.0],
        plane_origin=[cut_x, 0.0, 0.0],
        cap=True,
    )
    if forearm is None or palm is None:
        raise RuntimeError("slice produced None")
    return forearm, palm


def _hull_stats(mesh: trimesh.Trimesh) -> dict:
    """Return raw-mesh and convex-hull statistics."""
    if mesh is None or len(mesh.vertices) == 0:
        return {"n_verts": 0, "n_faces": 0, "raw_vol": float("nan"), "hull_vol": float("nan")}
    raw_vol = float(mesh.volume) if mesh.is_watertight else float("nan")
    hull = trimesh.convex.convex_hull(mesh) if len(mesh.vertices) >= 4 else None
    hull_vol = float(hull.volume) if hull is not None else float("nan")
    return {
        "n_verts": len(mesh.vertices),
        "n_faces": len(mesh.faces),
        "raw_vol": raw_vol,
        "hull_vol": hull_vol,
    }


def split_hand(meshdir: Path, out_dir: Path, side: str, cut_x: float | None = None) -> tuple[Path, Path]:
    """Write ``<hand>_forearm.STL`` and ``<hand>_palm.STL`` for one side into ``out_dir``."""
    stl_path = Path(meshdir) / STL_NAMES[side]
    mesh = trimesh.load(str(stl_path))
    if cut_x is None:
        xs, areas = _scan_cross_sections(mesh)
        cut_x = _find_wrist_cut(xs, areas)
    forearm, palm = _slice_mesh(mesh, cut_x)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_forearm = out_dir / f"{stl_path.stem}_forearm.STL"
    out_palm = out_dir / f"{stl_path.stem}_palm.STL"
    forearm.export(str(out_forearm))
    palm.export(str(out_palm))
    return out_forearm, out_palm
