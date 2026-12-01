"""Checks of retargeted clips before their contacts enter a library.

They reject clips where retargeting diverged or the source motion is corrupt:

1. mean IK cost above a ceiling (retargeting did not converge);
2. non-finite values;
3. joint-angle jumps between frames: any single jump above a hard ceiling, too many jumps
   above a first threshold, or too many above a smaller second threshold (chronic jitter);
4. joints held at their limits: several joints at once in too many frames, or an elbow or
   shoulder-yaw joint at its limit in any frame (natural arm motion does not reach them);
5. OMOMO only: robot far from the object (retargeting fled the scene), source skeleton with
   a toe above the pelvis or strongly asymmetric hips in the first frame;
6. for robots with ``clip_check_reject_out_of_limits``: a joint outside the model's joint range
   (by more than ``joint_limit_tolerance``) in any frame.

A joint is "at its limit" when |q - mid| / half_range exceeds ``limit_margin``. Limits come
from the robot model; the joints exempt from the several-joints rule and the elbow and
shoulder-yaw joints come from the robot specification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

# SMPL-H joint indices used by the source-skeleton checks (52-joint layout).
SMPLH_PELVIS, SMPLH_L_HIP, SMPLH_L_TOE, SMPLH_R_HIP, SMPLH_R_TOE = 0, 1, 4, 5, 8


@dataclass(frozen=True)
class HealthThresholds:
    ik_cost_max: float = 10.0
    robot_object_dist_max: float = 3.0  # m, mean pelvis-object distance
    smpl_toe_above_pelvis: bool = True
    smpl_hip_asymmetry_max: float = 0.20  # m
    joint_jump_hard_max: float = 0.5  # rad per frame
    joint_jump: float = 0.4  # rad per frame
    joint_jump_count_max: int = 1
    joint_jump_minor: float = 0.3  # rad per frame
    joint_jump_minor_count_max: int = 5
    limit_margin: float = 0.98
    saturation_min_joints: int = 2
    saturation_frames_pct: float = 5.0
    elbow_at_limit_frames_max: int = 0
    shoulder_yaw_at_limit_frames_max: int = 0
    joint_limit_tolerance: float = 1e-3  # rad, for the out-of-range check (rule 6)

    @classmethod
    def from_dict(cls, d: dict) -> "HealthThresholds":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise KeyError(f"unknown health thresholds: {sorted(unknown)}")
        return cls(**d)


@dataclass(frozen=True)
class JointLimitTable:
    """Joint limits of the robot in qpos order, with the index sets used by the checks."""

    center: np.ndarray
    half: np.ndarray
    keep_mask: np.ndarray  # joints counted by the several-joints-at-limit rule
    elbow_idx: np.ndarray
    shoulder_yaw_idx: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    reject_out_of_limits: bool

    @classmethod
    def from_model(cls, model, robot) -> "JointLimitTable":
        import mujoco

        names, ranges = [], []
        for j in range(model.njnt):
            if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                continue
            names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j))
            ranges.append(np.asarray(model.jnt_range[j], dtype=np.float64))
        if tuple(names) != tuple(robot.joint_names):
            raise ValueError(f"model joint order {names} differs from {robot.name} joint order")
        lim = np.asarray(ranges, dtype=np.float64)
        lo, hi = lim[:, 0], lim[:, 1]
        exempt = set(robot.clip_check_limit_exempt_joints)
        return cls(
            center=(lo + hi) / 2.0,
            half=(hi - lo) / 2.0,
            keep_mask=np.array([n not in exempt for n in names], dtype=bool),
            elbow_idx=np.array(robot.index(robot.clip_check_elbow_joints), dtype=np.int64),
            shoulder_yaw_idx=np.array(robot.index(robot.clip_check_shoulder_yaw_joints), dtype=np.int64),
            lo=lo,
            hi=hi,
            reject_out_of_limits=bool(robot.clip_check_reject_out_of_limits),
        )


def check_clip(
    qpos: np.ndarray,
    n_joints: int,
    limits: JointLimitTable,
    th: HealthThresholds,
    *,
    cost: Optional[np.ndarray] = None,
    finite_check: Optional[np.ndarray] = None,
    object_xyz: Optional[np.ndarray] = None,
    human_joints: Optional[np.ndarray] = None,
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for one robot's clip.

    ``qpos`` is (T, 7 + n_joints): free base then joints, as stored by the retargeting.
    ``finite_check`` defaults to ``qpos`` (pass the full array to include an object's pose).
    """
    if cost is not None:
        cost_mean = float(np.asarray(cost).mean())
        if not np.isfinite(cost_mean):
            return False, f"IK cost mean is non-finite ({cost_mean})"
        if cost_mean > th.ik_cost_max:
            return False, f"IK cost mean {cost_mean:.2f} > {th.ik_cost_max}"

    if not np.isfinite(qpos if finite_check is None else finite_check).all():
        return False, "non-finite qpos"

    joints = qpos[:, 7 : 7 + n_joints]
    if qpos.shape[0] > 1:
        per_frame_max = np.abs(np.diff(joints, axis=0)).max(axis=1)
        hard = float(per_frame_max.max())
        if hard > th.joint_jump_hard_max:
            return False, f"joint jump {hard:.2f} rad > {th.joint_jump_hard_max} in one frame"
        n_jumps = int((per_frame_max > th.joint_jump).sum())
        if n_jumps > th.joint_jump_count_max:
            return False, f"{n_jumps} joint jumps > {th.joint_jump} rad"
        if th.joint_jump_minor < th.joint_jump:
            n_minor = int((per_frame_max > th.joint_jump_minor).sum())
            if n_minor > th.joint_jump_minor_count_max:
                return False, f"{n_minor} joint jumps > {th.joint_jump_minor} rad"

    rel = np.abs((joints - limits.center) / limits.half)
    at_limit = rel > th.limit_margin
    n_saturated = int(((at_limit & limits.keep_mask).sum(axis=1) >= th.saturation_min_joints).sum())
    pct = 100.0 * n_saturated / qpos.shape[0]
    if pct >= th.saturation_frames_pct:
        return False, f"{th.saturation_min_joints}+ joints at their limits in {pct:.1f}% of frames"
    n_elbow = int(at_limit[:, limits.elbow_idx].sum())
    if n_elbow > th.elbow_at_limit_frames_max:
        return False, f"elbow at its limit in {n_elbow} frames"
    n_sy = int(at_limit[:, limits.shoulder_yaw_idx].sum())
    if n_sy > th.shoulder_yaw_at_limit_frames_max:
        return False, f"shoulder yaw at its limit in {n_sy} frames"

    if object_xyz is not None:
        dist_mean = float(np.linalg.norm(qpos[:, 0:3] - object_xyz, axis=1).mean())
        if dist_mean > th.robot_object_dist_max:
            return False, f"mean pelvis-object distance {dist_mean:.2f} m > {th.robot_object_dist_max}"

    if human_joints is not None and human_joints.ndim == 3 and human_joints.shape[1] >= 12:
        pelvis_z = float(human_joints[0, SMPLH_PELVIS, 2])
        lt_z = float(human_joints[0, SMPLH_L_TOE, 2])
        rt_z = float(human_joints[0, SMPLH_R_TOE, 2])
        if th.smpl_toe_above_pelvis and (lt_z > pelvis_z or rt_z > pelvis_z):
            return False, "source skeleton: toe above pelvis in the first frame"
        hip_asym = abs(float(human_joints[0, SMPLH_L_HIP, 2]) - float(human_joints[0, SMPLH_R_HIP, 2]))
        if hip_asym > th.smpl_hip_asymmetry_max:
            return False, f"source skeleton: hip height asymmetry {hip_asym * 100:.1f} cm"

    if limits.reject_out_of_limits:
        outside = (np.maximum(limits.lo - joints, joints - limits.hi) > th.joint_limit_tolerance).any(axis=1)
        if outside.any():
            return False, f"joint outside its range in {int(outside.sum())} frames"

    return True, ""
