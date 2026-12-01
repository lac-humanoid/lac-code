"""Contact geometry: world contacts to link frames, and distances to the raw link meshes."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
import trimesh


def quat_to_mat(quat_wxyz: np.ndarray) -> np.ndarray:
    out = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(out, np.asarray(quat_wxyz, dtype=np.float64))
    return out.reshape(3, 3)


def contact_to_body_frame(
    data: mujoco.MjData,
    body_id: int,
    pos_world: np.ndarray,
    normal_world: np.ndarray,
    negate_normal: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Express a world-frame contact in the frame of ``body_id`` (forward kinematics done).

    ``normal_world`` is MuJoCo's ``contact.frame[:3]``, which points from geom1 to geom2.
    ``negate_normal`` must be True when the robot link is geom1, so that the returned normal
    points into the link (the direction of the force the other side exerts on it).
    Returns ``(p_app_link, normal_body)``.
    """
    body_xpos = np.asarray(data.xpos[body_id], dtype=np.float64).copy()
    body_xquat = np.asarray(data.xquat[body_id], dtype=np.float64).copy()
    r_bw = quat_to_mat(body_xquat)

    p_app_link = r_bw.T @ (np.asarray(pos_world, dtype=np.float64) - body_xpos)

    n_world = np.asarray(normal_world, dtype=np.float64).copy()
    if negate_normal:
        n_world = -n_world
    nrm = float(np.linalg.norm(n_world))
    if nrm > 1e-10:
        n_world = n_world / nrm
    normal_body = r_bw.T @ n_world
    nrm = float(np.linalg.norm(normal_body))
    if nrm > 1e-10:
        normal_body = normal_body / nrm
    else:
        normal_body = np.array([0.0, 0.0, 1.0])
    return p_app_link, normal_body


# Raw mesh of each body (union of its collision-enabled mesh geoms, in the body frame),
# built on first use. Key: (id(model), body_id).
_BODY_MESH_CACHE: Dict[Tuple[int, int], Optional[trimesh.Trimesh]] = {}


def _body_mesh(model: mujoco.MjModel, body_id: int) -> Optional[trimesh.Trimesh]:
    key = (id(model), body_id)
    if key in _BODY_MESH_CACHE:
        return _BODY_MESH_CACHE[key]
    verts: List[np.ndarray] = []
    faces: List[np.ndarray] = []
    offset = 0
    mesh_type = int(mujoco.mjtGeom.mjGEOM_MESH)
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) != body_id or int(model.geom_type[g]) != mesh_type:
            continue
        if int(model.geom_contype[g]) == 0 and int(model.geom_conaffinity[g]) == 0:
            continue  # visual only
        mid = int(model.geom_dataid[g])
        va, nv = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        fa, fn = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
        if nv == 0 or fn == 0:
            continue
        v_mesh = np.asarray(model.mesh_vert[va : va + nv], dtype=np.float64)
        f = np.asarray(model.mesh_face[fa : fa + fn], dtype=np.int64)
        r_mb = quat_to_mat(np.asarray(model.geom_quat[g], dtype=np.float64))
        v_body = (r_mb @ v_mesh.T).T + np.asarray(model.geom_pos[g], dtype=np.float64)
        verts.append(v_body)
        faces.append(f + offset)
        offset += v_body.shape[0]
    tri = None
    if verts:
        tri = trimesh.Trimesh(
            vertices=np.concatenate(verts, axis=0), faces=np.concatenate(faces, axis=0), process=False, validate=False
        )
    _BODY_MESH_CACHE[key] = tri
    return tri


def raw_mesh_distance(model: mujoco.MjModel, body_id: int, p_body: np.ndarray) -> Tuple[float, np.ndarray, int]:
    """Distance from a link-frame point to the link's mesh: (distance, closest point, face id).

    MuJoCo collides meshes through their convex hulls, so contact points can lie off the mesh
    surface where the mesh is concave (e.g. between the fingers). Returns (nan, nan, -1) for a
    body without a collision mesh.
    """
    tri = _body_mesh(model, body_id)
    if tri is None:
        return float("nan"), np.full(3, np.nan), -1
    closest, dist, face_id = trimesh.proximity.closest_point(tri, p_body.reshape(1, 3))
    return float(dist[0]), np.asarray(closest[0], dtype=np.float64), int(face_id[0])
