"""Contact-library file format.

One ``.npz`` per source dataset. Per-entry arrays share the first axis E; the force-point
axis N follows ``robot.force_points``. Inactive slots hold NaN (floats), -1 (ints) and 0
(``n_contacts_merged``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np

# Per-entry fields, in file order. Float fields are stored as float32.
PER_POINT_FLOAT3 = ("p_app_link", "normal_body", "contact_pos_world", "contact_normal_world", "closest_raw_point")
PER_POINT_FLOAT = ("contact_dist", "proj_residual", "dist_to_raw_mesh")
PER_POINT_INT = ("face_idx", "mesh_id", "closest_raw_face_id")
STACKED_FIELDS = (
    "qpos_full",
    "upper_pose",
    "box_pose",
    "active_mask",
    "p_app_link",
    "normal_body",
    "contact_pos_world",
    "contact_dist",
    "face_idx",
    "mesh_id",
    "contact_normal_world",
    "proj_residual",
    "dist_to_raw_mesh",
    "closest_raw_point",
    "closest_raw_face_id",
    "n_contacts_merged",
)
FLOAT32_FIELDS = (
    "qpos_full",
    "upper_pose",
    "box_pose",
    "p_app_link",
    "normal_body",
    "contact_pos_world",
    "contact_dist",
    "contact_normal_world",
    "proj_residual",
    "dist_to_raw_mesh",
    "closest_raw_point",
)
# Keys that are not per entry.
META_FIELDS = ("force_point_names", "force_point_link_names", "format_readme", "schema_version", "robot")

SCHEMA_VERSION = {"omomo": "omomo_v1", "interx": "interx_v1"}

FORMAT_README = """\
LAC contact library
===================
E entries; each entry is one frame of a retargeted clip with at least one contact on an
upper-body force point of the robot. The force-point axis N follows force_point_names.

Used by data generation:
  active_mask        [E, N]     bool     the force point touches the object / partner
  p_app_link         [E, N, 3]  float32  contact point in the force-point link frame (m)
  normal_body        [E, N, 3]  float32  inward unit contact normal in the link frame
  upper_pose         [E, U]     float32  waist and arm joint angles (robot.upper_body_joint_names)
  qpos_full          [E, 7+J]   float32  base position, base quaternion (wxyz), joint angles

Origin:
  entry_id           [E]        int32    row index in the library of all entries
  source_clip        [E]        str      clip name (InterX: "<clip>-r1" / "<clip>-r2")
  source_frame       [E]        int32    frame index in the clip
  box_pose           [E, 7]     float32  OMOMO: object pose; InterX: partner base pose

Diagnostics:
  contact_pos_world, contact_normal_world  contact point and raw MuJoCo normal (world frame)
  contact_dist       signed contact distance (m)
  dist_to_raw_mesh, closest_raw_point, closest_raw_face_id
                     distance from the contact point (on the convex hull MuJoCo collides with)
                     to the link's mesh, the closest mesh point (link frame) and its face
  n_contacts_merged  number of contacts on the link in this frame; the deepest one is kept
  face_idx, mesh_id, proj_residual   unused (-1, -1, 0)

Selected libraries (force, couple) also carry
  mix_class          [E]        int8     0 single hand, 1 single other link, 2 one link per arm

Normals point into the robot link, i.e. along the force the object or partner exerts on it.
World point of a contact: body_xpos + R(body_xquat) @ p_app_link.
"""

WAIST_NOTE = """
Waist reference (this robot): the waist entries of upper_pose are not the retargeted waist
joint angles (those are in qpos_full) but the angles that put the torso, on an upright pelvis
with the same heading, in its retargeted orientation, clipped to the robot's waist reference
range (robot.waist_reference_from_torso).
"""

FRAMES_NOTE = """
Link frames (this robot): contacts were put into link frames with the forward kinematics of
the retargeting model, on which they were computed, and shifted into the link frames of the
data-generation model (robot.retarget_link_offsets). The two models place the waist and torso
frames differently, so with the waist bent the world point above, evaluated with the
data-generation model, differs from contact_pos_world by up to about a centimetre.
"""

HAND_REGION_NOTE = """
Hand regions (this robot): the force points of each group in robot.hand_regions play the part
of a one-link hand. Within a group only the deepest contact of a frame is kept (as within one
link), so at most one point of a group is active; its n_contacts_merged counts the contacts of
the whole group. In the selected libraries, mix_class 0 (single hand) covers an entry whose one
loaded point is any point of a group.
"""


def empty_point_arrays(n_points: int) -> Dict[str, np.ndarray]:
    """Per-frame dense arrays with every slot inactive."""
    out: Dict[str, np.ndarray] = {"active_mask": np.zeros(n_points, dtype=bool)}
    for k in PER_POINT_FLOAT3:
        out[k] = np.full((n_points, 3), np.nan, dtype=np.float64)
    for k in PER_POINT_FLOAT:
        out[k] = np.full(n_points, np.nan, dtype=np.float64)
    for k in PER_POINT_INT:
        out[k] = np.full(n_points, -1, dtype=np.int32)
    out["n_contacts_merged"] = np.zeros(n_points, dtype=np.int8)
    return out


def stack_clip(entries: Sequence[Mapping[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Stack the entries of one clip; float fields are cast to float32 here."""
    out: Dict[str, np.ndarray] = {
        "source_clip": np.array([e["source_clip"] for e in entries], dtype=object),
        "source_frame": np.array([e["source_frame"] for e in entries], dtype=np.int32),
    }
    for k in STACKED_FIELDS:
        out[k] = np.stack([e[k] for e in entries], axis=0)
    for k in FLOAT32_FIELDS:
        if out[k].dtype == np.float64:
            out[k] = out[k].astype(np.float32)
    return out


def concat_clips(
    clips: Sequence[Mapping[str, np.ndarray]],
    *,
    robot,
    source: str,
) -> Dict[str, np.ndarray]:
    """Concatenate stacked clips (in the given order) into one library."""
    clips = [c for c in clips if len(c["source_frame"])]
    out: Dict[str, np.ndarray] = {}
    if clips:
        n = sum(len(c["source_frame"]) for c in clips)
        out["entry_id"] = np.arange(n, dtype=np.int32)
        names: List[str] = [s for c in clips for s in c["source_clip"]]
        out["source_clip"] = np.array(names, dtype=f"<U{max(max(len(s) for s in names), 1)}")
        out["source_frame"] = np.concatenate([c["source_frame"] for c in clips])
        for k in STACKED_FIELDS:
            out[k] = np.concatenate([c[k] for c in clips], axis=0)
    else:
        out["entry_id"] = np.zeros(0, dtype=np.int32)
    add_meta(out, robot=robot, source=source)
    return out


def add_meta(out: Dict[str, np.ndarray], *, robot, source: str) -> None:
    fpn, fpl = robot.force_point_names, robot.force_point_links
    out["force_point_names"] = np.array(fpn, dtype=f"<U{max(len(s) for s in fpn)}")
    out["force_point_link_names"] = np.array(fpl, dtype=f"<U{max(len(s) for s in fpl)}")
    readme = FORMAT_README
    if robot.waist_reference_from_torso:
        readme += WAIST_NOTE
    if robot.contact_frames_from_retarget_model:
        readme += FRAMES_NOTE
    if robot.hand_regions:
        readme += HAND_REGION_NOTE
    out["format_readme"] = np.array(readme, dtype=str)
    out["schema_version"] = np.array(SCHEMA_VERSION[source], dtype="<U16")
    out["robot"] = np.array(robot.name, dtype="<U16")


def num_entries(lib: Mapping[str, np.ndarray]) -> int:
    return int(np.asarray(lib["entry_id"]).shape[0])


def per_entry_keys(lib: Mapping[str, np.ndarray]) -> List[str]:
    e = num_entries(lib)
    return [k for k in lib if k not in META_FIELDS and np.ndim(lib[k]) >= 1 and np.shape(lib[k])[0] == e]


def take_rows(lib: Mapping[str, np.ndarray], rows: np.ndarray) -> Dict[str, np.ndarray]:
    """Row subset of every per-entry array; metadata is copied unchanged."""
    keys = set(per_entry_keys(lib))
    return {k: (np.asarray(v)[rows] if k in keys else np.asarray(v)) for k, v in lib.items()}


def save(path: Path, lib: Mapping[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(tmp, **lib)
    tmp.replace(path)


def load(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def check_robot(lib: Mapping[str, np.ndarray], robot) -> None:
    """Raise if a library was not built for ``robot``."""
    names = tuple(str(x) for x in np.asarray(lib["force_point_names"]).tolist())
    if names != tuple(robot.force_point_names):
        raise ValueError(f"library force points {names} do not match robot {robot.name}")
    if "robot" in lib and str(np.asarray(lib["robot"])) != robot.name:
        raise ValueError(f"library was built for {str(np.asarray(lib['robot']))}, not {robot.name}")
