"""Building blocks of the whole-body inverse kinematics (mink tasks and limits, reference poses)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import mink
import mujoco
import numpy as np
from mink.constants import qpos_width
from mink.exceptions import NoSolutionFound

from .robot_model import RobotModel


@dataclass
class TaskWeights:
    """Costs of the inverse-kinematics tasks."""

    # Pelvis frame task. The pelvis anchors the base to the reference trajectory; the ratio of
    # the loaded-point weight to this weight sets how much of a commanded displacement the base
    # follows.
    pelvis_position_weight: float = 1.5
    pelvis_orientation_weight: float = 0.75
    # Posture task on all joints. The waist joints take their own weights from the robot
    # specification, so that large yaw demands are shared between waist and base.
    posture_joint_weight: float = 0.2
    # Frame task of a force point: unloaded, and at full load. The cost follows the envelope
    # of the event in between.
    unloaded_position_weight: float = 0.0
    unloaded_orientation_weight: float = 0.0
    loaded_position_weight: float = 6.0
    loaded_orientation_weight: float = 6.0

    kinetic_energy_regularization_cost: float = 0.00003
    ik_solver: str = "daqp"
    ik_damping: float = 0.1


@dataclass
class BaseLimits:
    """Hard limits on the floating base in the inverse kinematics."""

    linear_vel_limit: float = 0.6     # m/s, body-frame x and y
    linear_vel_z_limit: float = 0.5   # m/s
    angular_vel_limit: float = 0.6    # rad/s, yaw
    height_min: float = 0.56          # m
    height_max: float = 0.78          # m


class PostureTaskWithBase(mink.PostureTask):
    """Posture task over all DoFs, including the floating base (mink's own task leaves it out)."""

    def __init__(self, model: mujoco.MjModel, cost, gain=1.0, lm_damping=0.0):
        super().__init__(model, cost, gain, lm_damping)

    def compute_error(self, configuration: mink.Configuration) -> np.ndarray:
        if self.target_q is None:
            raise mink.exceptions.TargetNotSet(self.__class__.__name__)

        qvel = np.empty(configuration.nv)
        mujoco.mj_differentiatePos(
            m=configuration.model,
            qvel=qvel,
            dt=1.0,
            qpos1=self.target_q,
            qpos2=configuration.q,
        )
        return qvel

    def compute_jacobian(self, configuration: mink.Configuration) -> np.ndarray:
        return np.eye(configuration.nv)


def set_initial_state(
    configuration: mink.Configuration,
    base_pos0: np.ndarray,
    base_quat0: np.ndarray,
    joint_pos0: np.ndarray,
):
    """Set the configuration to the first frame of the reference (joints in MuJoCo order)."""
    data = configuration.data
    nq = configuration.model.nq
    nv = configuration.model.nv

    if nq < 7 + len(joint_pos0):
        raise ValueError(f"Model nq={nq} too small for provided joints={len(joint_pos0)}")

    data.qpos[:3] = base_pos0
    data.qpos[3:7] = base_quat0
    data.qpos[7 : 7 + len(joint_pos0)] = joint_pos0

    data.qvel[:] = 0.0
    if 7 + len(joint_pos0) < nq:
        data.qpos[7 + len(joint_pos0) :] = 0.0

    mujoco.mj_forward(configuration.model, data)

    return nq, nv


def make_frame_task(frame_name: str, weight_pos: float, weight_ori: float = 0.0):
    """mink frame task on a body frame."""
    return mink.FrameTask(
        frame_name=frame_name,
        frame_type="body",
        position_cost=weight_pos,
        orientation_cost=weight_ori,
        lm_damping=1.0,
    )


def compute_reference_targets(
    model: mujoco.MjModel,
    bodies: Sequence[str],
    ref_joint_pos: np.ndarray,
    ref_base_pos: np.ndarray,
    ref_base_quat: np.ndarray,
) -> Dict[str, Dict[str, np.ndarray]]:
    """World pose ``{"pos", "quat"}`` of ``bodies`` at a reference state (joints in MuJoCo order)."""
    temp_data = mujoco.MjData(model)
    temp_data.qpos[:3] = ref_base_pos
    temp_data.qpos[3:7] = ref_base_quat
    temp_data.qpos[7:7+len(ref_joint_pos)] = ref_joint_pos
    mujoco.mj_forward(model, temp_data)

    targets = {}
    for body in bodies:
        body_id = model.body(body).id
        pos = temp_data.xpos[body_id].copy()
        quat_wxyz = temp_data.xquat[body_id].copy()
        targets[body] = {"pos": pos, "quat": quat_wxyz}
    return targets


class FloatingBaseLimit(mink.Limit):
    """Linear inequalities G Δq ≤ h on the free joint: body-frame linear step, ωz, and world z.

    MuJoCo tangent layout: Δq[0:3] is world linear velocity × dt; Δq[3:6] is body angular × dt.
    Body linear velocity satisfies v_body = R^T v_world with R = SO3(base quat), matching
    ``world_lin_vel_to_body``. Constraints use closed intervals |component| ≤ limit.
    """

    def __init__(self, model: mujoco.MjModel, limits: BaseLimits):
        self.model = model
        self.limits = limits

    def compute_qp_inequalities(
        self,
        configuration: mink.Configuration,
        dt: float,
    ) -> mink.Constraint:
        qpos = configuration.data.qpos
        z = float(qpos[2])
        quat_wxyz = np.asarray(qpos[3:7], dtype=np.float64)
        nv = int(configuration.model.nv)
        RT = mink.SO3(quat_wxyz).inverse().as_matrix()

        lim_xy = float(self.limits.linear_vel_limit) * float(dt)
        lim_z = float(self.limits.linear_vel_z_limit) * float(dt)
        lim_wz = float(self.limits.angular_vel_limit) * float(dt)
        z_min = float(self.limits.height_min)
        z_max = float(self.limits.height_max)

        rows: List[np.ndarray] = []
        h_parts: List[float] = []

        for k in range(3):
            limk = lim_xy if k < 2 else lim_z
            row_p = np.zeros(nv, dtype=np.float64)
            row_p[0:3] = RT[k, :]
            rows.append(row_p)
            h_parts.append(limk)
            row_m = np.zeros(nv, dtype=np.float64)
            row_m[0:3] = -RT[k, :]
            rows.append(row_m)
            h_parts.append(limk)

        row_p = np.zeros(nv, dtype=np.float64)
        row_p[5] = 1.0
        rows.append(row_p)
        h_parts.append(lim_wz)
        row_m = np.zeros(nv, dtype=np.float64)
        row_m[5] = -1.0
        rows.append(row_m)
        h_parts.append(lim_wz)

        row_p = np.zeros(nv, dtype=np.float64)
        row_p[2] = 1.0
        rows.append(row_p)
        h_parts.append(z_max - z)
        row_m = np.zeros(nv, dtype=np.float64)
        row_m[2] = -1.0
        rows.append(row_m)
        h_parts.append(z - z_min)

        G = np.vstack(rows)
        h = np.asarray(h_parts, dtype=np.float64)
        return mink.Constraint(G=G, h=h)


def _com_world_from_link(
    link_pos: np.ndarray,
    quat_wxyz: np.ndarray,
    com_local: np.ndarray,
) -> np.ndarray:
    """World-frame CoM: link_origin + R(quat) * com_local (link frame)."""
    out = np.zeros(3, dtype=np.float64)
    mujoco.mju_rotVecQuat(out, np.asarray(com_local, dtype=np.float64), np.asarray(quat_wxyz, dtype=np.float64))
    out += np.asarray(link_pos, dtype=np.float64).reshape(3)
    return out


def _link_origin_from_com_world(
    com_world: np.ndarray,
    quat_wxyz: np.ndarray,
    com_local: np.ndarray,
) -> np.ndarray:
    """Inverse of _com_world_from_link: link origin from CoM and body orientation."""
    scratch = np.zeros(3, dtype=np.float64)
    mujoco.mju_rotVecQuat(scratch, np.asarray(com_local, dtype=np.float64), np.asarray(quat_wxyz, dtype=np.float64))
    return np.asarray(com_world, dtype=np.float64).reshape(3) - scratch


def read_com_poses(
    configuration: mink.Configuration,
    model: mujoco.MjModel,
    body_names: List[str],
    com_locals: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """World-frame CoM positions and body quaternions of the given bodies."""
    assert len(body_names) == len(com_locals)
    N = len(body_names)
    com_pos = np.zeros((N, 3), dtype=np.float64)
    quat = np.zeros((N, 4), dtype=np.float64)
    data = configuration.data
    for i, name in enumerate(body_names):
        bid = model.body(name).id
        lp = data.xpos[bid].copy()
        q = data.xquat[bid].copy()
        quat[i] = q
        com_pos[i] = _com_world_from_link(lp, q, com_locals[i])
    return com_pos, quat


def torque_external_at_com_world(
    quat_wxyz: np.ndarray,
    p_app_link: np.ndarray,
    com_local: np.ndarray,
    F_world: np.ndarray,
) -> np.ndarray:
    """Moment about the link CoM of a world-frame force applied at ``p_app_link`` (link frame).

    ``τ = r × F`` with ``r`` from CoM to application point:
    ``r_world = R(q) · (p_app_link − com_local)``.
    """
    r_local = np.asarray(p_app_link, dtype=np.float64).reshape(3) - np.asarray(com_local, dtype=np.float64).reshape(3)
    r_world = np.zeros(3, dtype=np.float64)
    mujoco.mju_rotVecQuat(r_world, r_local, np.asarray(quat_wxyz, dtype=np.float64))
    return np.cross(r_world, np.asarray(F_world, dtype=np.float64).reshape(3))


def quat_from_yaw(yaw: float) -> np.ndarray:
    """Quaternion (wxyz) from yaw only (roll=0, pitch=0)."""
    c = np.cos(yaw / 2)
    s = np.sin(yaw / 2)
    return np.array([c, 0.0, 0.0, s], dtype=np.float64)  # wxyz


def world_lin_vel_to_body(lin_vel_w: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert world-frame linear velocity to body frame using base orientation (wxyz).

    MuJoCo free-joint qvel[0:3] is linear velocity in the world frame; multiply by R^{-1}
    to express the same motion in the body frame (v_b = R^T v_w).
    """
    R = mink.SO3(np.asarray(quat_wxyz, dtype=np.float64))
    return R.inverse().apply(np.asarray(lin_vel_w, dtype=np.float64))


def world_vecs_to_base_frame(vecs_w: np.ndarray, sol_base_quat: np.ndarray) -> np.ndarray:
    """Apply ``R^T`` (pelvis/body frame) to each row of world-frame 3-vectors.

    ``vecs_w``: (n_frames, 3); ``sol_base_quat``: (n_frames, 4) wxyz.
    """
    n = int(vecs_w.shape[0])
    out = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        out[i] = world_lin_vel_to_body(vecs_w[i], sol_base_quat[i])
    return out


def integrate_planar_body_velocity_to_world(
    vx_body: np.ndarray,
    vy_body: np.ndarray,
    yaw_rate_body: np.ndarray,
    z_world: np.ndarray,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate planar body-frame velocity/yaw-rate to world base pose.

    Inputs are body-frame commands/velocities:
      - linear: (vx_body, vy_body), angular: yaw_rate_body (roll/pitch rates are assumed 0 here).
    Outputs are world-frame base pose:
      - base_pos_w, base_quat_w (yaw-only), yaw_w.
    """
    n = int(vx_body.shape[0])
    base_pos = np.zeros((n, 3), dtype=np.float64)
    base_quat = np.zeros((n, 4), dtype=np.float64)
    yaw = np.zeros(n, dtype=np.float64)
    base_pos[:, 2] = z_world
    base_quat[0] = quat_from_yaw(0.0)
    for i in range(1, n):
        yaw_prev = yaw[i - 1]
        c = float(np.cos(yaw_prev))
        s = float(np.sin(yaw_prev))
        vx_w = c * vx_body[i - 1] - s * vy_body[i - 1]
        vy_w = s * vx_body[i - 1] + c * vy_body[i - 1]
        base_pos[i, 0] = base_pos[i - 1, 0] + vx_w * dt
        base_pos[i, 1] = base_pos[i - 1, 1] + vy_w * dt
        yaw[i] = yaw_prev + yaw_rate_body[i - 1] * dt
        base_quat[i] = quat_from_yaw(yaw[i])
    return base_pos, base_quat, yaw


def build_ref_qpos(
    model: mujoco.MjModel,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    joint_pos_mujoco: np.ndarray,
) -> np.ndarray:
    """Full ``qpos`` vector for reference posture (free joint + articulated joints)."""
    q = np.zeros(int(model.nq), dtype=np.float64)
    q[:3] = np.asarray(base_pos, dtype=np.float64).reshape(3)
    q[3:7] = np.asarray(base_quat, dtype=np.float64).reshape(4)
    n = min(int(model.nq) - 7, len(np.asarray(joint_pos_mujoco).ravel()))
    q[7 : 7 + n] = np.asarray(joint_pos_mujoco, dtype=np.float64).ravel()[:n]
    return q


def build_reference_trajectory(
    robot: RobotModel,
    n_frames: int,
    dt: float,
    vx: float,
    vy: float,
    yaw_dot: float,
    height: float,
    upper_pose: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reference motion of one episode: base_pos, base_quat, joint_pos, joint_vel (policy order).

    The upper-body joints hold the pose of the contact-library entry for every frame, the legs
    hold the default standing pose. The base follows the body-frame command
    ``(vx, vy, yaw_dot)`` at the commanded ``height``.
    """
    _upper = np.asarray(upper_pose, dtype=np.float64).reshape(-1)
    if _upper.size != robot.upper_index.size:
        raise ValueError(
            f"upper_pose must have {robot.upper_index.size} elements; got {_upper.size}"
        )

    joint_pos = np.zeros((n_frames, robot.n_joints))

    # Base: integrate body-frame planar command to world trajectory; z from command height.
    vx_body = np.full(n_frames, vx, dtype=np.float64)
    vy_body = np.full(n_frames, vy, dtype=np.float64)
    yaw_rate_body = np.full(n_frames, yaw_dot, dtype=np.float64)
    z_world = np.full(n_frames, height, dtype=np.float64)
    base_pos, base_quat, _ = integrate_planar_body_velocity_to_world(
        vx_body, vy_body, yaw_rate_body, z_world, dt
    )

    leg_ref = robot.default_leg_pos.copy()

    for i in range(n_frames):
        joint_pos[i, robot.leg_index] = leg_ref
        joint_pos[i, robot.upper_index] = _upper
    # The reference posture is constant, so the reference joint velocity is zero.
    joint_vel = np.zeros((n_frames, robot.n_joints))

    return base_pos, base_quat, joint_pos, joint_vel


def create_ik_tasks(robot: RobotModel, weights: TaskWeights) -> Dict[str, mink.Task]:
    """Pelvis frame task, joint posture task and one frame task per force point.

    The force-point tasks start at the unloaded weights; the solver blends their costs with the
    envelope of the event at every frame. Keys: ``"pelvis"``, ``"posture"`` and the force-point
    names.
    """
    model = robot.model
    tasks: Dict[str, mink.Task] = {
        "pelvis": make_frame_task(
            robot.spec.pelvis_link,
            weight_pos=float(weights.pelvis_position_weight),
            weight_ori=float(weights.pelvis_orientation_weight),
        ),
    }
    w0p = float(weights.unloaded_position_weight)
    w0o = float(weights.unloaded_orientation_weight)
    for sp in robot.force_points:
        tasks[sp.name] = make_frame_task(
            sp.link,
            weight_pos=w0p,
            weight_ori=w0o,
        )
    wj = float(weights.posture_joint_weight)
    if wj > 0.0:
        cost = np.zeros(int(model.nv), dtype=np.float64)
        cost[6:] = wj
        for dof, w in robot.waist_posture_dofs:
            if w > 0.0:
                cost[dof] = w
        tasks["posture"] = PostureTaskWithBase(model, cost=cost.copy())
    return tasks


def scaled_configuration_limit(model: mujoco.MjModel, scale: float) -> "mink.ConfigurationLimit":
    """``mink.ConfigurationLimit`` with joint bounds shrunk toward mid-range.

    For each limited joint the allowed interval has width ``scale * (upper − lower)`` and is
    centred on the interval of the model.
    """
    lim = mink.ConfigurationLimit(model)
    scale = float(scale)
    if scale >= 1.0 - 1e-12:
        return lim
    for jnt in range(model.njnt):
        jnt_type = model.jnt_type[jnt]
        if jnt_type == mujoco.mjtJoint.mjJNT_FREE or not model.jnt_limited[jnt]:
            continue
        qpos_dim = qpos_width(jnt_type)
        padr = model.jnt_qposadr[jnt]
        lo = float(model.jnt_range[jnt, 0])
        hi = float(model.jnt_range[jnt, 1])
        center = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo) * scale
        lim.lower[padr : padr + qpos_dim] = center - half
        lim.upper[padr : padr + qpos_dim] = center + half
    return lim


def check_fk_consistency(
    model: mujoco.MjModel,
    configuration: mink.Configuration,
    bodies: Sequence[str],
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    joint_pos: np.ndarray,
    tol_pos: float = 1e-5,
    tol_quat: float = 1e-5,
) -> None:
    """Check that the reference poses match the body poses of ``configuration`` at the same state.

    ``configuration`` must already be at ``(base_pos, base_quat, joint_pos)``, joints in MuJoCo
    order. A mismatch means the joint order of the reference is wrong.
    """
    ref_targets = compute_reference_targets(model, bodies, joint_pos, base_pos, base_quat)
    for kp in bodies:
        T = configuration.get_transform_frame_to_world(kp, "body")
        ref_pos = ref_targets[kp]["pos"]
        ref_quat = ref_targets[kp]["quat"]
        err_pos = np.linalg.norm(T.translation() - ref_pos)
        quat_dot = np.abs(np.dot(T.rotation().wxyz, ref_quat))
        err_quat = 1.0 - min(quat_dot, 1.0)
        if err_pos > tol_pos or err_quat > tol_quat:
            raise RuntimeError(
                f"forward-kinematics mismatch for {kp}: "
                f"|pos_err|={err_pos:.2e} (tol={tol_pos}), quat_err={err_quat:.2e} (tol={tol_quat})."
            )


def load_fraction(time_profile: np.ndarray, frame_idx: int) -> float:
    """Blend factor α ∈ [0, 1] of the force-point task weights: the envelope of the event."""
    if frame_idx < 0 or frame_idx >= time_profile.shape[0]:
        return 0.0
    return float(np.clip(time_profile[frame_idx], 0.0, 1.0))


@dataclass
class IKProblem:
    """Tasks, limits and constraints of the inverse kinematics of one episode."""

    tasks: Dict[str, mink.Task]          # by name, to set targets and costs
    task_list: List[mink.BaseTask]       # as handed to the solver; costs are summed in this order
    limits: List[mink.Limit]
    constraints: List[mink.Task]


def make_ik_problem(
    robot: RobotModel,
    weights: TaskWeights,
    base_limits: BaseLimits,
    joint_range_scale: float,
    dt: float,
) -> IKProblem:
    """Pelvis, force-point and posture tasks, joint and base limits, frozen legs and base tilt."""
    tasks = create_ik_tasks(robot, weights)
    task_list = list(tasks.values())
    if weights.kinetic_energy_regularization_cost > 0:
        ke_task = mink.KineticEnergyRegularizationTask(
            cost=float(weights.kinetic_energy_regularization_cost)
        )
        ke_task.set_dt(dt)
        task_list.append(ke_task)
    return IKProblem(
        tasks=tasks,
        task_list=task_list,
        limits=[
            scaled_configuration_limit(robot.model, joint_range_scale),
            FloatingBaseLimit(robot.model, base_limits),
        ],
        constraints=[mink.DofFreezingTask(model=robot.model, dof_indices=robot.freeze_dof_indices)],
    )


def set_frame_target(task: mink.FrameTask, pos: np.ndarray, quat_wxyz: np.ndarray) -> None:
    """Set the world pose a frame task tracks."""
    task.set_target(
        mink.SE3.from_rotation_and_translation(rotation=mink.SO3(quat_wxyz), translation=pos)
    )


def solve_ik_step(
    configuration: mink.Configuration, problem: IKProblem, weights: TaskWeights, dt: float
) -> np.ndarray:
    """Velocity of one inverse-kinematics step.

    If the quadratic program is not solved, it is tried again with more damping and then with
    another solver; ``NoSolutionFound`` is raised if that fails too.
    """
    try:
        return mink.solve_ik(
            configuration, problem.task_list, dt, weights.ik_solver,
            damping=weights.ik_damping, limits=problem.limits, constraints=problem.constraints,
        )
    except NoSolutionFound:
        try:
            return mink.solve_ik(
                configuration, problem.task_list, dt, weights.ik_solver,
                damping=1.0, limits=problem.limits, constraints=problem.constraints,
            )
        except NoSolutionFound:
            return mink.solve_ik(
                configuration, problem.task_list, dt, "quadprog",
                damping=0.5, limits=problem.limits, constraints=problem.constraints,
            )
