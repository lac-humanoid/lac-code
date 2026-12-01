"""Self-collision prescreen of library entries.

Data generation tracks a reference pose made of the default standing legs and the entry's
upper-body pose, and rejects solutions in which the robot penetrates itself by more than
``max_penetration``. If the reference pose itself is in self-collision, every attempt on the
entry fails, whatever the sampled force. This module finds those entries up front with one
forward-kinematics call and a geom-distance sweep per entry.

The checked geom pairs are expanded from ``robot.self_collision_groups`` the same way mink's
``CollisionAvoidanceLimit`` (mink 1.0.0, Apache-2.0) expands geom groups: all pairs between the
two sides, except geoms on the same or welded bodies, on parent and child bodies, and pairs
that fail the contype/conaffinity test.
"""

from __future__ import annotations

import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import mujoco
import numpy as np

# Base pose of the reference. Self-collision does not depend on it; it is the standing pose
# used by data generation, so that the checked configuration equals the tracked one.
REFERENCE_BASE_POS = (0.0, 0.0, 0.78)
REFERENCE_BASE_QUAT = (1.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class PrescreenParams:
    max_penetration: float = 0.02  # m; deeper self-penetration fails the entry
    search_distance: float = 1.0  # m; distance cutoff of mj_geomDistance

    @classmethod
    def from_dict(cls, d: dict) -> "PrescreenParams":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise KeyError(f"unknown prescreen parameters: {sorted(unknown)}")
        return cls(**d)


# ---- geom pairs -----------------------------------------------------------------------
def _geom_mesh_index(model: mujoco.MjModel, gid: int) -> int:
    if int(model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_MESH):
        return -1
    gmesh = getattr(model, "geom_meshid", None)
    if gmesh is not None:
        return int(gmesh[gid])
    return int(model.geom_dataid[gid])


def _best_geom_for_mesh(model: mujoco.MjModel, mesh_name: str) -> Optional[int]:
    """A geom using mesh asset ``mesh_name``, preferring collision-enabled geoms."""
    best, best_pri = None, -1
    for gid in range(model.ngeom):
        mid = _geom_mesh_index(model, gid)
        if mid < 0 or mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid) != mesh_name:
            continue
        ct, ca = int(model.geom_contype[gid]), int(model.geom_conaffinity[gid])
        pri = 2 if (ct > 0 and ca > 0) else (1 if (ct > 0 or ca > 0) else 0)
        if pri > best_pri:
            best_pri, best = pri, int(gid)
    return best


def resolve_geoms(model: mujoco.MjModel, names: Sequence[str]) -> List[int]:
    """Geom ids for a list of geom or mesh names (unnamed geoms are matched by their mesh)."""
    ids: List[int] = []
    seen: Set[int] = set()

    def add(gid: int) -> None:
        if gid not in seen:
            ids.append(gid)
            seen.add(gid)

    wanted = set(names)
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
        if not name:
            continue
        if name in wanted:
            add(i)
        else:
            for base in names:
                if name == base or name.startswith(base + "_"):
                    add(i)
                    break
    for base in names:
        gid = _best_geom_for_mesh(model, base)
        if gid is not None:
            add(gid)
    return ids


def _welded(model: mujoco.MjModel, g1: int, g2: int) -> bool:
    return model.body_weldid[model.geom_bodyid[g1]] == model.body_weldid[model.geom_bodyid[g2]]


def _parent_child(model: mujoco.MjModel, g1: int, g2: int) -> bool:
    w1 = model.body_weldid[model.geom_bodyid[g1]]
    w2 = model.body_weldid[model.geom_bodyid[g2]]
    pw1 = model.body_weldid[model.body_parentid[w1]]
    pw2 = model.body_weldid[model.body_parentid[w2]]
    return w1 == pw2 or w2 == pw1


def _filters_pass(model: mujoco.MjModel, g1: int, g2: int) -> bool:
    return bool(model.geom_contype[g1] & model.geom_conaffinity[g2]) or bool(
        model.geom_contype[g2] & model.geom_conaffinity[g1]
    )


def geom_pairs(model: mujoco.MjModel, robot) -> List[Tuple[int, int]]:
    """Checked (geom1, geom2) pairs, in the order mink 1.0.0 builds them."""
    if robot.self_collision_groups is None:
        raise ValueError(
            f"{robot.name}: self_collision_groups is not recorded yet; add the mesh names of the "
            "trunk, upper arms and hands to the robot specification"
        )
    groups = []
    for side_a, side_b in robot.self_collision_groups:
        ids_a, ids_b = resolve_geoms(model, side_a), resolve_geoms(model, side_b)
        if ids_a and ids_b:
            groups.append((list(set(ids_a)), list(set(ids_b))))
    pairs = []
    for ids_a, ids_b in groups:
        for ga, gb in itertools.product(ids_a, ids_b):
            if not _welded(model, ga, gb) and not _parent_child(model, ga, gb) and _filters_pass(model, ga, gb):
                pairs.append((min(ga, gb), max(ga, gb)))
    return list(set(pairs))


# ---- reference pose -------------------------------------------------------------------
class Prescreener:
    def __init__(self, robot, mjcf_path: str, params: PrescreenParams):
        self.robot = robot
        self.model = mujoco.MjModel.from_xml_path(mjcf_path)
        self.params = params
        self.pairs = geom_pairs(self.model, robot)
        # qpos order of the model's joints, as indices into the robot's joint order.
        names = []
        for j in range(self.model.njnt):
            if int(self.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                continue
            names.append(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j))
        self.qpos_from_policy = np.array(robot.index(names), dtype=np.int64)
        self.leg_idx = np.array(robot.index(robot.leg_joint_names), dtype=np.int64)
        self.upper_idx = np.array(robot.index(robot.upper_body_joint_names), dtype=np.int64)
        self.leg_default = np.array([robot.joint(n).default_pos for n in robot.leg_joint_names], dtype=np.float64)

    def reference_qpos(self, upper_pose: np.ndarray) -> np.ndarray:
        joints = np.zeros(self.robot.num_joints, dtype=np.float64)
        joints[self.leg_idx] = self.leg_default
        joints[self.upper_idx] = np.asarray(upper_pose, dtype=np.float64)
        q = np.zeros(int(self.model.nq), dtype=np.float64)
        q[:3] = REFERENCE_BASE_POS
        q[3:7] = REFERENCE_BASE_QUAT
        q[7:] = joints[self.qpos_from_policy]
        return q

    def check(self, q: np.ndarray) -> Tuple[bool, float, Tuple[int, int]]:
        """``(fails, distance, pair)``: the first pair deeper than allowed, else the minimum."""
        data = mujoco.MjData(self.model)
        data.qpos[:] = q
        mujoco.mj_forward(self.model, data)
        fromto = np.empty(6, dtype=np.float64)
        dmin, worst = float("inf"), (-1, -1)
        for g1, g2 in self.pairs:
            d = float(mujoco.mj_geomDistance(self.model, data, int(g1), int(g2), float(self.params.search_distance), fromto))
            if d < dmin:
                dmin, worst = d, (int(g1), int(g2))
            if d < -float(self.params.max_penetration):
                return True, d, (int(g1), int(g2))
        return False, dmin, worst


_WORKER: Optional[Prescreener] = None


def _init(robot_name: str, mjcf_path: str, params: PrescreenParams) -> None:
    global _WORKER
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    from lac_robots import get_robot

    _WORKER = Prescreener(get_robot(robot_name), mjcf_path, params)


def _run(upper: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    assert _WORKER is not None
    n = upper.shape[0]
    fail = np.zeros(n, dtype=bool)
    dist = np.zeros(n, dtype=np.float64)
    pair = np.full((n, 2), -1, dtype=np.int32)
    for i in range(n):
        f, d, p = _WORKER.check(_WORKER.reference_qpos(upper[i]))
        fail[i], dist[i], pair[i] = f, d, p
    return fail, dist, pair


def prescreen_library(
    lib: Dict[str, np.ndarray],
    *,
    robot,
    mjcf_path: str,
    params: PrescreenParams,
    workers: int = 1,
    chunk: int = 2000,
) -> Dict[str, np.ndarray]:
    """Prescreen every entry. Returns per-entry ``fail``, ``dist`` (failing pair's distance, or
    the minimum over all pairs), ``pair`` (geom ids) and ``entry_id``."""
    upper = np.asarray(lib["upper_pose"])
    n = upper.shape[0]
    pieces = [upper[i : i + chunk] for i in range(0, n, chunk)]
    if workers <= 1:
        _init(robot.name, mjcf_path, params)
        outs = list(map(_run, pieces))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(robot.name, mjcf_path, params)) as ex:
            outs = list(ex.map(_run, pieces))
    if outs:
        fail = np.concatenate([o[0] for o in outs])
        dist = np.concatenate([o[1] for o in outs])
        pair = np.concatenate([o[2] for o in outs])
    else:
        fail, dist, pair = np.zeros(0, bool), np.zeros(0), np.zeros((0, 2), np.int32)
    return {"entry_id": np.asarray(lib["entry_id"]).copy(), "fail": fail, "dist": dist, "pair": pair}
