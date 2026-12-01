"""Reward terms of the LAC task.

Tracking terms follow the *compliant* targets of the dataset command
(:class:`~lac_training.mdp.commands.DatasetCommand`): the response to the external load that
the data generator solved for, not the raw user command. Several gait terms are active only
while the command asks the robot to walk (``walk_mode == 1``).

The regularization and gait terms are adapted from the decoupled loco-manipulation rewards of
FALCON (https://github.com/LeCAR-Lab/FALCON); the stand / walk label and the swing-height bounds
follow UniFP (https://unified-force.github.io/).
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_angle_axis, quat_mul

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _dataset_term(env: ManagerBasedRLEnv, command_name: str):
    return env.command_manager.get_term(command_name)


# ---------------------------------------------------------------------------
# Tracking of the compliant targets
# ---------------------------------------------------------------------------

_EMA_KEY = "_ema_base_velocity"


def _ema_base_velocity(env: ManagerBasedRLEnv, asset: RigidObject, alpha: float) -> torch.Tensor:
    """Exponential moving average of the base velocity (vx, vy, yaw rate) in the base frame. (N, 3)

    The average is stored in ``env.extras`` and advanced on EVERY call:
    ``ema = (1 - alpha) * ema + alpha * raw``. The three velocity-tracking terms each call
    this once per environment step, in the order x, y, yaw, so the average advances three
    times per step and each term reads a different stage of it. The released policies were
    trained with exactly this behavior; changing it changes the reward.
    """
    raw_lin = asset.data.root_lin_vel_b[:, :2]
    raw_yaw = asset.data.root_ang_vel_b[:, 2:3]
    raw = torch.cat([raw_lin, raw_yaw], dim=-1)

    if _EMA_KEY not in env.extras:
        env.extras[_EMA_KEY] = raw.clone()
        return env.extras[_EMA_KEY]

    ema: torch.Tensor = env.extras[_EMA_KEY]
    ema.mul_(1.0 - alpha).add_(raw, alpha=alpha)
    # restart the average for environments whose episode just ended
    dones = env.termination_manager.dones
    if dones.any():
        done_ids = dones.nonzero(as_tuple=False).flatten()
        ema[done_ids] = raw[done_ids]
    return ema


def tracking_lin_vel_x(
    env: ManagerBasedRLEnv,
    command_name: str,
    sigma: float = 0.1,
    ema_alpha: float = 0.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track the target forward velocity with the smoothed base velocity."""
    asset: RigidObject = env.scene[asset_cfg.name]
    ema = _ema_base_velocity(env, asset, ema_alpha)
    target_x = _dataset_term(env, command_name).target_vx
    return torch.exp(-torch.square(target_x - ema[:, 0]) / sigma)


def tracking_lin_vel_y(
    env: ManagerBasedRLEnv,
    command_name: str,
    sigma: float = 0.1,
    ema_alpha: float = 0.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track the target lateral velocity with the smoothed base velocity."""
    asset: RigidObject = env.scene[asset_cfg.name]
    ema = _ema_base_velocity(env, asset, ema_alpha)
    target_y = _dataset_term(env, command_name).target_vy
    return torch.exp(-torch.square(target_y - ema[:, 1]) / sigma)


def tracking_ang_vel(
    env: ManagerBasedRLEnv,
    command_name: str,
    sigma: float = 0.1,
    ema_alpha: float = 0.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track the target yaw rate with the smoothed base yaw rate."""
    asset: RigidObject = env.scene[asset_cfg.name]
    ema = _ema_base_velocity(env, asset, ema_alpha)
    target_yaw = _dataset_term(env, command_name).target_yaw
    return torch.exp(-torch.square(target_yaw - ema[:, 2]) / sigma)


def tracking_arm_joint(
    env: ManagerBasedRLEnv,
    command_name: str,
    sigma: float = 0.25,
    joint_index: int = 0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track one compliant arm joint target.

    ``joint_index`` selects the column of the compliant arm targets; ``asset_cfg`` must select
    the same joint. One term per joint keeps the joints from trading errors against each other.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    term = _dataset_term(env, command_name)
    sol_arm = term.sol_arm_joints
    target = sol_arm[:, joint_index : joint_index + 1]
    jpos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    error = torch.sum(torch.square(jpos - target), dim=1)
    return torch.exp(-error / sigma)


def tracking_waist(
    env: ManagerBasedRLEnv,
    command_name: str,
    sigma: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track the compliant waist joint targets. ``asset_cfg`` must list the waist joints in policy order."""
    asset: Articulation = env.scene[asset_cfg.name]
    term = _dataset_term(env, command_name)
    waist_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    error = torch.sum(torch.square(waist_pos - term.sol_waist_joints), dim=1)
    return torch.exp(-error / sigma)


def tracking_base_height(
    env: ManagerBasedRLEnv,
    command_name: str,
    sigma: float = 0.01,
    deadband: float = 0.02,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track the compliant base height, ignoring errors smaller than ``deadband``.

    ``exp(-max(|error| - deadband, 0)^2 / sigma)``: the reward is exactly 1 inside the
    deadband, so height errors of the size of the estimation noise carry no gradient.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    term = _dataset_term(env, command_name)
    err_raw = term.sol_height - asset.data.root_pos_w[:, 2]
    err_eff = torch.clamp(torch.abs(err_raw) - deadband, min=0.0)
    return torch.exp(-err_eff * err_eff / sigma)


# ---------------------------------------------------------------------------
# Base and torso
# ---------------------------------------------------------------------------


def penalty_lin_vel_z(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize vertical base velocity while walking."""
    asset: RigidObject = env.scene[asset_cfg.name]
    term = _dataset_term(env, command_name)
    return torch.square(asset.data.root_lin_vel_b[:, 2]) * term.walk_mode


def penalty_ang_vel_xy(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize roll and pitch rate of the base."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)


def penalty_ang_vel_xy_torso(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize roll and pitch rate of the torso link."""
    asset: RigidObject = env.scene[asset_cfg.name]
    torso_quat = asset.data.body_quat_w[:, asset_cfg.body_ids[0]]
    torso_ang_vel_w = asset.data.body_ang_vel_w[:, asset_cfg.body_ids[0]]
    torso_ang_vel_b = quat_apply_inverse(torso_quat, torso_ang_vel_w)
    return torch.sum(torch.square(torso_ang_vel_b[:, :2]), dim=1)


def penalty_orientation(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize a tilted base (horizontal part of the projected gravity)."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)


def waist_chain_quat(waist_joint_pos: torch.Tensor, waist_chain) -> torch.Tensor:
    """Orientation (w, x, y, z) of the torso link in the pelvis frame for the given waist joint
    positions (columns in the order of the robot's waist joints). ``waist_chain`` comes from
    :func:`lac_training.robot_cfg.waist_tilt_chain`. (N, 4)"""
    n = waist_joint_pos.shape[0]
    dev = waist_joint_pos.device
    q = torch.zeros(n, 4, device=dev)
    q[:, 0] = 1.0
    for column, axis, origin in waist_chain:
        q = quat_mul(q, torch.tensor(origin, dtype=q.dtype, device=dev).expand(n, 4))
        if column >= 0:
            ax = torch.tensor(axis, dtype=q.dtype, device=dev).expand(n, 3)
            q = quat_mul(q, quat_from_angle_axis(waist_joint_pos[:, column], ax))
    return q


def penalty_torso_orientation(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str | None = None,
    waist_chain=None,
) -> torch.Tensor:
    """Penalize the tilt of the torso link away from its target: the sum of |x| and |y| of the
    difference between the gravity direction in the torso frame and its target.

    Without ``waist_chain`` the target is upright (gravity straight down in the torso frame); this
    is the case for a waist that cannot tilt the torso. With it, the target is the torso
    orientation that the compliant waist targets of the dataset command ``command_name`` give on
    an upright pelvis, which is how the data generator solved them (pelvis roll and pitch fixed).
    A tilt of the pelvis then moves the torso away from its target as well, so the pelvis cannot
    be leaned to straighten the torso.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    gravity_vec = torch.tensor([0.0, 0.0, -1.0], device=env.device).expand(env.num_envs, -1)
    torso_quat = asset.data.body_quat_w[:, asset_cfg.body_ids[0]]
    projected_gravity_torso = quat_apply_inverse(torso_quat, gravity_vec)
    if waist_chain is None:
        return torch.sum(torch.abs(projected_gravity_torso[:, :2]), dim=1)
    target_quat = waist_chain_quat(_dataset_term(env, command_name).sol_waist_joints, waist_chain)
    target_gravity = quat_apply_inverse(target_quat, gravity_vec)
    return torch.sum(torch.abs(projected_gravity_torso[:, :2] - target_gravity[:, :2]), dim=1)


# ---------------------------------------------------------------------------
# Joint-level regularization (applied separately to the lower and the upper body)
# ---------------------------------------------------------------------------


def penalty_joint_torques(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize squared joint torques."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.applied_torque[:, asset_cfg.joint_ids]), dim=1)


def penalty_joint_vel(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_vel: float = 100.0,
) -> torch.Tensor:
    """Penalize squared joint velocities (clamped, so that a simulation glitch cannot blow up the reward)."""
    asset: Articulation = env.scene[asset_cfg.name]
    vel = asset.data.joint_vel[:, asset_cfg.joint_ids].clamp(-max_vel, max_vel)
    return torch.sum(torch.square(vel), dim=1)


def penalty_joint_acc(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_acc: float = 500.0,
) -> torch.Tensor:
    """Penalize squared joint accelerations (clamped, so that a simulation glitch cannot blow up the reward)."""
    asset: Articulation = env.scene[asset_cfg.name]
    acc = asset.data.joint_acc[:, asset_cfg.joint_ids].clamp(-max_acc, max_acc)
    return torch.sum(torch.square(acc), dim=1)


def penalty_action_rate(
    env: ManagerBasedRLEnv,
    action_start: int = 0,
    action_end: int | None = None,
) -> torch.Tensor:
    """Penalize the squared change of the actions ``[action_start:action_end]`` between two steps."""
    return torch.sum(
        torch.square(
            env.action_manager.action[:, action_start:action_end]
            - env.action_manager.prev_action[:, action_start:action_end]
        ),
        dim=1,
    )


def penalty_joint_pos_limits(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize joint positions beyond the soft limits."""
    asset: Articulation = env.scene[asset_cfg.name]
    pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    lo = asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 0]
    hi = asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 1]
    out = -(pos - lo).clip(max=0.0) + (pos - hi).clip(min=0.0)
    return torch.sum(out, dim=1)


def penalty_joint_vel_limits(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize joint velocities beyond the velocity limits."""
    asset: Articulation = env.scene[asset_cfg.name]
    vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    vel_limits = asset.data.joint_vel_limits[:, asset_cfg.joint_ids]
    return torch.sum((torch.abs(vel) - vel_limits).clip(min=0.0, max=1.0), dim=1)


def penalty_joint_torque_limits(
    env: ManagerBasedRLEnv,
    soft_ratio: float = 0.9,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize joint torques beyond ``soft_ratio`` of the effort limits."""
    asset: Articulation = env.scene[asset_cfg.name]
    torques = asset.data.applied_torque[:, asset_cfg.joint_ids]
    effort_limit = asset.data.joint_effort_limits[:, asset_cfg.joint_ids]
    return torch.sum((torch.abs(torques) - effort_limit * soft_ratio).clip(min=0.0), dim=1)


def penalty_hip_pos(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize hip roll and yaw away from zero."""
    asset: Articulation = env.scene[asset_cfg.name]
    hip_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(hip_pos), dim=1)


def penalty_ankle_roll(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize ankle roll away from zero."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.abs(asset.data.joint_pos[:, asset_cfg.joint_ids]), dim=1)


def penalty_negative_knee_joint(
    env: ManagerBasedRLEnv,
    threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize knee joints below ``threshold`` (nearly straight or hyper-extended legs)."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum((asset.data.joint_pos[:, asset_cfg.joint_ids] < threshold).float(), dim=1)


def energy(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize mechanical power, ``sum |joint velocity| * |joint torque|``."""
    asset: Articulation = env.scene[asset_cfg.name]
    qvel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    qfrc = asset.data.applied_torque[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)


def termination_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """1 on the step an episode ends early (not by time-out)."""
    return (env.termination_manager.terminated & ~env.termination_manager.time_outs).float()


# ---------------------------------------------------------------------------
# Feet and gait. ``asset_cfg`` / ``sensor_cfg`` select the two foot links (left, right).
# ---------------------------------------------------------------------------


def penalty_feet_slip(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_vel: float = 5.0,
    stance_scale: float = 10.0,
) -> torch.Tensor:
    """Penalize the velocity of feet that are in contact; ``stance_scale`` times stronger while standing."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: RigidObject = env.scene[asset_cfg.name]
    contact = contact_sensor.data.net_forces_w_history[:, 0, sensor_cfg.body_ids, 2] > 1.0
    feet_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :].clamp(-max_vel, max_vel)
    contact_feet_vel = feet_vel * contact.unsqueeze(-1)
    penalize = torch.sum(torch.square(contact_feet_vel), dim=(1, 2))
    term = _dataset_term(env, command_name)
    stance_mask = term.walk_mode < 1.0
    penalize[stance_mask] *= stance_scale
    return penalize


def penalty_feet_ori(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize tilted feet."""
    asset: RigidObject = env.scene[asset_cfg.name]
    gravity_vec = torch.tensor([0.0, 0.0, -1.0], device=env.device).expand(env.num_envs, -1)
    left_quat = asset.data.body_quat_w[:, asset_cfg.body_ids[0]]
    left_gravity = quat_apply_inverse(left_quat, gravity_vec)
    right_quat = asset.data.body_quat_w[:, asset_cfg.body_ids[1]]
    right_gravity = quat_apply_inverse(right_quat, gravity_vec)
    return (
        torch.sum(torch.square(left_gravity[:, :2]), dim=1) ** 0.5
        + torch.sum(torch.square(right_gravity[:, :2]), dim=1) ** 0.5
    )


def penalty_feet_height(
    env: ManagerBasedRLEnv,
    command_name: str,
    target_height: float = 0.02,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """While walking, penalize when neither foot is within 2 cm of ``target_height``."""
    asset: RigidObject = env.scene[asset_cfg.name]
    term = _dataset_term(env, command_name)
    feet_height = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
    dif = torch.abs(feet_height - target_height)
    dif = torch.min(dif, dim=1).values
    return torch.clip(dif - 0.02, min=0.0) * term.walk_mode


def feet_swing_height_min(
    env: ManagerBasedRLEnv,
    command_name: str,
    min_height: float = 0.08,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """While walking, lower bound on the height of the higher foot.

    Returns ``min(max(foot heights) - min_height, 0)``, i.e. zero or negative; use a POSITIVE
    weight. Together with :func:`penalty_feet_swing_height_max` this leaves the swing height
    free inside ``[min_height, max_height]``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    feet_height = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
    max_h = torch.max(feet_height, dim=1).values
    rew = torch.clamp(max_h - min_height, max=0.0)
    term = _dataset_term(env, command_name)
    return rew * term.walk_mode


def penalty_feet_swing_height_max(
    env: ManagerBasedRLEnv,
    command_name: str,
    max_height: float = 0.12,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """While walking, upper bound on the height of the higher foot.

    Returns ``max(max(foot heights) - max_height, 0)``, i.e. zero or positive; use a NEGATIVE weight.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    feet_height = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
    max_h = torch.max(feet_height, dim=1).values
    pen = torch.clamp(max_h - max_height, min=0.0)
    term = _dataset_term(env, command_name)
    return pen * term.walk_mode


def penalty_close_feet_xy(
    env: ManagerBasedRLEnv,
    threshold: float = 0.17,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize feet closer than ``threshold`` in the horizontal plane."""
    asset: RigidObject = env.scene[asset_cfg.name]
    left_xy = asset.data.body_pos_w[:, asset_cfg.body_ids[0], :2]
    right_xy = asset.data.body_pos_w[:, asset_cfg.body_ids[1], :2]
    distance = torch.norm(left_xy - right_xy, dim=1)
    return (distance < threshold).float()


def feet_heading_alignment(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize the heading difference between each foot and the base."""
    asset: RigidObject = env.scene[asset_cfg.name]
    forward_vec = torch.tensor([1.0, 0.0, 0.0], device=env.device).expand(env.num_envs, -1)

    left_quat = asset.data.body_quat_w[:, asset_cfg.body_ids[0]]
    forward_left = quat_apply(left_quat, forward_vec)
    heading_left = torch.atan2(forward_left[:, 1], forward_left[:, 0])

    right_quat = asset.data.body_quat_w[:, asset_cfg.body_ids[1]]
    forward_right = quat_apply(right_quat, forward_vec)
    heading_right = torch.atan2(forward_right[:, 1], forward_right[:, 0])

    root_forward = quat_apply(asset.data.root_quat_w, forward_vec)
    heading_root = torch.atan2(root_forward[:, 1], root_forward[:, 0])

    def wrap_to_pi(x: torch.Tensor) -> torch.Tensor:
        return (x + torch.pi) % (2 * torch.pi) - torch.pi

    return torch.abs(wrap_to_pi(heading_left - heading_root)) + torch.abs(
        wrap_to_pi(heading_right - heading_root)
    )


def penalty_diff_feet_air_time(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Penalize the difference between the last air times of the two feet.

    ``last_air_time`` is frozen between landings, so the penalty vanishes for a symmetric gait
    whatever its period.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    return torch.abs(last_air_time[:, 0] - last_air_time[:, 1])


def penalty_contact_mode(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Penalize a foot off the ground while standing, and double support or flight while walking."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    term = _dataset_term(env, command_name)
    contact = contact_sensor.data.net_forces_w_history[:, 0, sensor_cfg.body_ids, 2] > 1.0
    num_feet_on_ground = contact.sum(dim=1)
    res = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    is_stance = term.walk_mode < 1.0
    res[is_stance & (num_feet_on_ground < 2)] = 1.0
    res[~is_stance & ((num_feet_on_ground == 2) | (num_feet_on_ground == 0))] = 1.0
    return res


def penalty_short_stride(
    env: ManagerBasedRLEnv,
    command_name: str,
    min_period: float = 0.5,
    warmup_steps: int = 50,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """While walking, penalize stride periods shorter than ``min_period``.

    The stride period of a foot is its last air time plus its last contact time. The penalty
    is ``sum over feet of max(min_period - stride, 0)``: zero for any gait slower than the
    bound, linear below it. It is switched off during the first ``warmup_steps`` steps of an
    episode, when the contact sensor has not seen a full stride yet.
    """
    cs: ContactSensor = env.scene.sensors[sensor_cfg.name]
    last_air = cs.data.last_air_time[:, sensor_cfg.body_ids]
    last_contact = cs.data.last_contact_time[:, sensor_cfg.body_ids]
    stride = last_air + last_contact
    deficit = torch.clamp(min_period - stride, min=0.0)
    not_warmup = (env.episode_length_buf > warmup_steps).float()
    term = _dataset_term(env, command_name)
    return deficit.sum(dim=1) * term.walk_mode * not_warmup
