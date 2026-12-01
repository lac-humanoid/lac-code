"""Robot tables for data generation, resolved against the MuJoCo model.

Everything that depends on the robot comes from :mod:`lac_robots`: joint names, force points,
the joints and PD gains of the passive upper-body chain, the default leg pose, the posture
weights of the waist joints, the couple rules and the self-collision groups. This module turns
those names into indices of one ``mujoco.MjModel``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence, Set, Tuple, Union

import mink
import mujoco
import numpy as np
from lac_robots import STIFFNESS_GROUPS, RobotSpec, get_robot

# MuJoCo free joint: qvel[0:3] is linear velocity in the world frame, qvel[3:6] angular velocity
# in the body frame. Base roll and pitch (DoFs 3 and 4) are frozen in the solver.
BASE_ROLL_PITCH_DOF = [3, 4]


def repo_root() -> Path:
    """Root of the lac-code repository: ``$LAC_ROOT`` if set, else located from this file."""
    env = os.environ.get("LAC_ROOT")
    return Path(env).expanduser().resolve() if env else Path(__file__).resolve().parents[2]


def default_mjcf_path(spec: RobotSpec) -> Path:
    return repo_root() / "robots" / "models" / spec.mjcf


def joint_names_in_qpos_order(model: mujoco.MjModel, n_joints: int) -> List[str]:
    """Joint names in the order they appear in ``qpos[7:7+n_joints]``."""
    root_qpos_size = 7  # 3 pos + 4 quat
    pairs = []
    for jnt_id in range(model.njnt):
        adr = int(model.jnt_qposadr[jnt_id])
        if root_qpos_size <= adr < root_qpos_size + n_joints:
            pairs.append((adr, jnt_id))
    pairs.sort(key=lambda x: x[0])
    return [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id)
        for _adr, jnt_id in pairs
    ]


# ---------------------------------------------------------------------------------------------
# Self-collision geometry
# ---------------------------------------------------------------------------------------------


def _geom_mesh_index(model: mujoco.MjModel, gid: int) -> int:
    """Mesh asset index for mesh geoms, else ``-1``."""
    if int(model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_MESH):
        return -1
    gmesh = getattr(model, "geom_meshid", None)
    if gmesh is not None:
        return int(gmesh[gid])
    return int(model.geom_dataid[gid])


def _best_geom_id_for_mesh(model: mujoco.MjModel, mesh_name: str) -> Optional[int]:
    """One geom whose mesh asset is ``mesh_name``, preferring collision-enabled geoms."""
    best_gid: Optional[int] = None
    best_pri = -1
    for gid in range(model.ngeom):
        mid = _geom_mesh_index(model, gid)
        if mid < 0:
            continue
        mn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid)
        if mn != mesh_name:
            continue
        ct = int(model.geom_contype[gid])
        ca = int(model.geom_conaffinity[gid])
        pri = 2 if (ct > 0 and ca > 0) else (1 if (ct > 0 or ca > 0) else 0)
        if pri > best_pri:
            best_pri = pri
            best_gid = int(gid)
    return best_gid


def geom_ids_for_names(model: mujoco.MjModel, candidates: Sequence[str]) -> List[int]:
    """Geom ids for mesh or geom names.

    A name matches a geom of that name (or of that name followed by ``_...``); for unnamed
    geoms, as in the Unitree models, it matches the geom that uses the mesh asset of that name.
    """
    geom_ids: List[int] = []
    seen: Set[int] = set()
    cand_set = set(candidates)

    def add(gid: int) -> None:
        if gid not in seen:
            geom_ids.append(gid)
            seen.add(gid)

    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
        if not name:
            continue
        if name in cand_set:
            add(i)
        else:
            for base in candidates:
                if name == base or name.startswith(base + "_"):
                    add(i)
                    break

    for base in candidates:
        gid = _best_geom_id_for_mesh(model, base)
        if gid is not None:
            add(gid)

    return geom_ids


def collision_geom_id_pairs(
    model: mujoco.MjModel,
    groups: Sequence[Tuple[Sequence[str], Sequence[str]]],
) -> List[Tuple[int, int]]:
    """Expand the self-collision groups of the robot into geom id pairs.

    Each group is ``(side A names, side B names)``; every geom of side A is paired with every
    geom of side B. Pairs that can never collide (same body, parent and child, welded bodies,
    incompatible contact bitmasks) are dropped by the same rules mink applies to its
    collision-avoidance limit.
    """
    pairs: List[Tuple[List[int], List[int]]] = []
    for side_a, side_b in groups:
        for name in tuple(side_a) + tuple(side_b):
            if not geom_ids_for_names(model, [name]):
                raise ValueError(f"self-collision group names {name!r}, which is neither a geom nor a mesh of the model")
        ga = geom_ids_for_names(model, side_a)
        gb = geom_ids_for_names(model, side_b)
        if ga and gb:
            pairs.append((ga, gb))
    if not pairs:
        return []
    cav = mink.CollisionAvoidanceLimit(model=model, geom_pairs=pairs)
    return list(cav.geom_id_pairs)


# ---------------------------------------------------------------------------------------------
# Robot model
# ---------------------------------------------------------------------------------------------


class RobotModel:
    """A robot specification bound to its MuJoCo model.

    Joint arrays handled by the solver are in *MuJoCo order* (the order of ``qpos[7:]``);
    datasets store joints in *policy order* (``spec.joint_names``). ``policy_index_of_mujoco``
    converts between the two.
    """

    def __init__(self, robot: Union[str, RobotSpec], mjcf_path: Optional[str] = None):
        self.spec: RobotSpec = get_robot(robot) if isinstance(robot, str) else robot
        spec = self.spec
        self.mjcf_path = str(mjcf_path) if mjcf_path else str(default_mjcf_path(spec))
        if not Path(self.mjcf_path).exists():
            raise FileNotFoundError(f"robot model not found: {self.mjcf_path}")
        self.model = mujoco.MjModel.from_xml_path(self.mjcf_path)
        model = self.model

        # ---- joints ----
        self.joint_names: List[str] = list(spec.joint_names)
        self.n_joints: int = len(self.joint_names)
        self.mujoco_joint_names: List[str] = joint_names_in_qpos_order(model, self.n_joints)
        if len(self.mujoco_joint_names) != self.n_joints or int(model.nq) != 7 + self.n_joints:
            raise ValueError(
                f"{spec.name}: the model has {int(model.nq) - 7} joint coordinates after the "
                f"floating base, the specification lists {self.n_joints} joints"
            )
        if set(self.mujoco_joint_names) != set(self.joint_names):
            raise ValueError(f"{spec.name}: joint names of the model and the specification differ")
        # For each MuJoCo joint position, its index in policy order:
        #   q_mujoco[:, i] = q_policy[:, policy_index_of_mujoco[i]]
        self.policy_index_of_mujoco = np.array(
            [self.joint_names.index(n) for n in self.mujoco_joint_names], dtype=np.int32
        )
        # Policy-order indices of the leg joints and of the upper-body joints (waist, arms).
        self.leg_index = np.array(spec.index(spec.leg_joint_names), dtype=np.int64)
        self.upper_index = np.array(spec.index(spec.upper_body_joint_names), dtype=np.int64)
        self.default_leg_pos = np.array(
            [spec.default_joint_pos[i] for i in self.leg_index], dtype=np.float64
        )
        # DoFs frozen in the solver: base roll and pitch, and the legs.
        leg_dofs = [int(model.jnt_dofadr[model.joint(n).id]) for n in spec.leg_joint_names]
        self.freeze_dof_indices: List[int] = BASE_ROLL_PITCH_DOF + leg_dofs
        # Posture cost of the waist joints: (DoF index, weight).
        self.waist_posture_dofs: List[Tuple[int, float]] = [
            (int(model.jnt_dofadr[model.joint(n).id]), float(spec.waist_posture_weight[n]))
            for n in spec.waist_joint_names
        ]

        # ---- passive chain (waist and arms) ----
        chain = list(spec.chain_joint_names)
        self.chain_dof_idx = np.array(
            [int(model.jnt_dofadr[model.joint(n).id]) for n in chain], dtype=np.int64
        )
        self.chain_qpos_idx = np.array(
            [int(model.jnt_qposadr[model.joint(n).id]) for n in chain], dtype=np.int64
        )
        self.chain_kq_inv = 1.0 / np.array(spec.chain_stiffness, dtype=np.float64)

        # ---- force points ----
        self.force_points = tuple(spec.force_points)
        self.n_points: int = len(self.force_points)
        for p in self.force_points:
            if int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, p.link)) < 0:
                raise ValueError(f"{spec.name}: force-point link {p.link!r} is not a body of the model")
        self.force_point_names: List[str] = [p.name for p in self.force_points]
        self.force_point_links: List[str] = [p.link for p in self.force_points]
        self.force_point_body_ids: List[int] = [int(model.body(p.link).id) for p in self.force_points]
        # Centre of mass of each force-point link, in the link frame.
        self.com_locals: List[np.ndarray] = [
            np.array(model.body_ipos[model.body(p.link).id], dtype=np.float64) for p in self.force_points
        ]
        self.group_names: Tuple[str, ...] = tuple(STIFFNESS_GROUPS)
        self.n_groups: int = len(self.group_names)
        self.group_index: Tuple[int, ...] = tuple(spec.force_point_group_index)
        # Force points with an angular (rotational compliance) channel.
        self.angular_enabled = np.array(spec.force_point_angular, dtype=bool)
        # Stiffness groups none of whose force points has an angular channel.
        self.linear_only_groups: List[int] = [
            g for g in range(self.n_groups)
            if not any(self.angular_enabled[j] for j in range(self.n_points) if self.group_index[j] == g)
        ]
        # Force points that may receive a pure couple, and for each force point the rotation
        # axis of the link's own joint (unit vector in the link frame, None if the body has no
        # hinge joint).
        self.couple_enabled = np.array(
            [p.name in spec.couple_slots for p in self.force_points], dtype=bool
        )
        self.couple_twist_bias_p: float = float(spec.couple_twist_bias_p)
        self.couple_bias_axes: List[Optional[np.ndarray]] = self._own_joint_axes()

        # ---- filters of the contact library ----
        lh, rh = spec.hand_slots
        torso_group = self.group_names.index("torso")
        self.hand_slots: Tuple[int, int] = (int(lh), int(rh))
        self.torso_slots: List[int] = [j for j in range(self.n_points) if self.group_index[j] == torso_group]
        self.arm_slots: List[int] = [
            j for j in range(self.n_points) if j not in (lh, rh) and j not in self.torso_slots
        ]

        # ---- self-collision ----
        if spec.self_collision_groups is None:
            self.collision_geom_id_pairs: Optional[List[Tuple[int, int]]] = None
        else:
            self.collision_geom_id_pairs = collision_geom_id_pairs(model, spec.self_collision_groups)

    def _own_joint_axes(self) -> List[Optional[np.ndarray]]:
        model = self.model
        table: List[Optional[np.ndarray]] = []
        for p in self.force_points:
            bid = int(model.body(p.link).id)
            axis: Optional[np.ndarray] = None
            if int(model.body_jntnum[bid]) >= 1:
                jadr = int(model.body_jntadr[bid])
                if int(model.jnt_type[jadr]) == int(mujoco.mjtJoint.mjJNT_HINGE):
                    ja = np.asarray(model.jnt_axis[jadr], dtype=np.float64).copy()
                    n = float(np.linalg.norm(ja))
                    if n > 1e-9:
                        axis = ja / n
            table.append(axis)
        return table

    # ---- joint order conversion ----
    def policy_to_mujoco(self, joint_pos_policy: np.ndarray) -> np.ndarray:
        """(T, n_joints) policy order -> MuJoCo order."""
        return joint_pos_policy[:, self.policy_index_of_mujoco]

    def mujoco_to_policy(self, joint_pos_mujoco: np.ndarray) -> np.ndarray:
        """(T, n_joints) MuJoCo order -> policy order."""
        reverse = np.zeros(self.n_joints, dtype=np.int32)
        for mj_idx in range(self.n_joints):
            reverse[self.policy_index_of_mujoco[mj_idx]] = mj_idx
        return joint_pos_mujoco[:, reverse]
