# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# ``_offset_jacobians`` is holosoma's InteractionMeshRetargeter._calc_manipulator_jacobians
# (Apache-2.0) with per-link keypoint offsets added for LAC.
"""Retargeters that track some keypoints at an offset from their body origin.

The 23-DoF G1 merges wrist pitch and yaw into one hand body whose origin sits at the wrist.
holosoma's 29-DoF mapping tracks the human wrist at the palm (the 29-DoF hand body origin,
12.55 cm further along the forearm). Tracking the 23-DoF hand origin instead would put the
robot's wrist, not its palm, on the human wrist, and in box-carrying clips the palm would
stay short of the box. The offsets come from ``robot.retarget_keypoint_offsets``; links not
listed there are tracked at their body origin, as in holosoma.
"""

from __future__ import annotations

import mujoco
import numpy as np
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter
from scipy.spatial.transform import Rotation

from .dual_retargeter import DualInteractionMeshRetargeter


def keypoint_offsets(robot) -> dict[str, np.ndarray]:
    return {k: np.array(v, dtype=float) for k, v in robot.retarget_keypoint_offsets.items()}


def _offset_jacobians(self, q, links, obj_frame=False, point_offsets=None):
    """``_calc_manipulator_jacobians`` with per-link body-frame offsets (``self.KPT_OFFSETS``).

    Same flow as holosoma's version, except that the Jacobian and position are taken at the
    offset point instead of the body origin.
    """
    J_XC_dict: dict[str, np.ndarray] = {}
    p_XC_dict: dict[str, np.ndarray] = {}

    if obj_frame:
        if self.has_dynamic_object:
            obj_quat = q[-4:]
            obj_pos = q[-7:-4]
            obj_rot = Rotation.from_quat([obj_quat[1], obj_quat[2], obj_quat[3], obj_quat[0]]).as_matrix()
            obj_rot_inv = obj_rot.T
        else:
            obj_rot = Rotation.from_quat([0, 0, 0, 1]).as_matrix()
            obj_rot_inv = obj_rot.T
            obj_pos = np.zeros(3)

    self.robot_data.qpos[:] = q.copy()
    mujoco.mj_forward(self.robot_model, self.robot_data)

    # ``links`` is a dict (human joint -> body) or a values view of body names.
    link_iter = links.items() if isinstance(links, dict) else ((name, name) for name in links)
    for name, link_name in link_iter:
        body_id = mujoco.mj_name2id(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, link_name)
        if point_offsets is not None:
            pC_B = np.asarray(point_offsets, dtype=float).reshape(3)
        else:
            pC_B = self.KPT_OFFSETS.get(link_name, np.zeros(3))
        J = self._calc_contact_jacobian_from_point(body_id, pC_B)
        R_WB = self.robot_data.xmat[body_id].reshape(3, 3)
        pos_world = self.robot_data.xpos[body_id] + R_WB @ pC_B
        if obj_frame:
            p_XC = obj_rot_inv @ (pos_world - obj_pos)
            J_XC = obj_rot_inv @ J
        else:
            p_XC = pos_world
            J_XC = J
        J_XC_dict[name] = np.array(J_XC[:, self.q_a_indices], dtype=float, copy=True)
        p_XC_dict[name] = np.array(p_XC, dtype=float, copy=True)

    P_WO = {"position": obj_pos, "rotation": obj_rot} if obj_frame else None
    return J_XC_dict, p_XC_dict, P_WO


class KeypointOffsetRetargeter(InteractionMeshRetargeter):
    """holosoma's single-robot retargeter with per-link keypoint offsets."""

    KPT_OFFSETS: dict[str, np.ndarray] = {}
    _calc_manipulator_jacobians = _offset_jacobians


class DualKeypointOffsetRetargeter(DualInteractionMeshRetargeter):
    """Two-robot retargeter with the same keypoint offsets on both robots, and a denser
    sampling of the partner robot's surface (500 points instead of 50)."""

    KPT_OFFSETS: dict[str, np.ndarray] = {}
    _calc_manipulator_jacobians = _offset_jacobians

    def __init__(self, *args, passive_surface_count: int = 500, **kwargs):
        super().__init__(*args, **kwargs)
        if passive_surface_count != getattr(self, "_passive_surface_total_count", -1):
            self._passive_surface_total_count = passive_surface_count
            self._init_passive_surface_points(total_count=passive_surface_count)

    def _compute_passive_keypoints_world(self, q_passive_full: np.ndarray) -> np.ndarray:
        """Partner keypoints in the world frame, with the same offsets as the active robot."""
        self.robot_data.qpos[self.PASSIVE_QPOS_SLICE] = q_passive_full
        mujoco.mj_forward(self.robot_model, self.robot_data)
        pfx = self.PASSIVE_PREFIX
        out = []
        for bid, bname in zip(self._passive_keypoint_body_ids, self._passive_keypoint_body_names):
            unprefixed = bname[len(pfx) :] if bname.startswith(pfx) else bname
            offset = self.KPT_OFFSETS.get(unprefixed, np.zeros(3))
            R_WB = self.robot_data.xmat[bid].reshape(3, 3)
            out.append(self.robot_data.xpos[bid] + R_WB @ offset)
        return np.stack(out)


def single_retargeter_class(robot):
    """holosoma's retargeter, or a subclass with the robot's keypoint offsets."""
    offsets = keypoint_offsets(robot)
    if not offsets:
        return InteractionMeshRetargeter
    return type(f"KeypointOffsetRetargeter_{robot.name}", (KeypointOffsetRetargeter,), {"KPT_OFFSETS": offsets})


def dual_retargeter_class(robot):
    return type(
        f"DualKeypointOffsetRetargeter_{robot.name}", (DualKeypointOffsetRetargeter,), {"KPT_OFFSETS": keypoint_offsets(robot)}
    )
