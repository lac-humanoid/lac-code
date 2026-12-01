"""Generate one episode of compliance data from a contact-library entry.

An episode is a ten-second standing motion in which the upper body holds the pose of the entry
and external loads act on the links that are in contact in the entry. The solver computes how
the robot should move under those loads for a sampled stiffness command:

1. **Sample.** Base height, the trapezoidal envelope of the event, the linear stiffness of
   each stiffness group (left arm, right arm, torso), the force of every active force point
   (or, in couple mode, a free couple instead of a force), and the angular stiffness of each
   group.
2. **Solve frame by frame.** Every force point is a virtual admittance
   (:mod:`lac_datagen.admittance`) driven by the external force and by the virtual torque of
   the chain filter (:mod:`lac_datagen.chain_filter`). Its target pose is tracked by a
   whole-body inverse kinematics in which the pelvis and the joint posture follow the
   reference, the legs and base roll/pitch are frozen and the base may translate and yaw
   within velocity and height limits.
3. **Check feasibility.** The gates of :mod:`lac_datagen.feasibility` are evaluated on the
   solved motion. If one fails, the load of all active force points is scaled down and the
   episode is solved again; if the load falls below the training floor the attempt is given up.

Two kinds of data are produced with the same code:

* ``mode="force"``   external forces; the stored torque is their moment about the link CoM.
* ``mode="couple"``  pure couples; forces are zero and the stored torque is the couple.

The result of an accepted attempt is a dictionary of arrays, see :mod:`lac_datagen.layout`.

:func:`solve_entry` makes one attempt (one restart of Algorithm 1 of the paper): it draws the
reference (:func:`_sample_reference`) and the loads (:func:`_sample_loads`), alternates solving
all frames (:func:`_solve_frames`) and checking the result (:func:`_check_feasibility`) in
:func:`_solve_with_load_reduction`, and assembles the episode (:func:`_build_episode`). One frame
is: external wrench (:func:`_external_wrench`) and virtual torque (:func:`_virtual_torque`),
drive wrench and target poses (:func:`_admittance_step`), inverse kinematics
(:func:`lac_datagen.ik.solve_ik_step`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Tuple

import mink
import mujoco
import numpy as np
from mink.exceptions import NoSolutionFound

from .admittance import (
    AdmittanceConfig,
    BodyVelocityState,
    _ref_ang_vel_world_batch,
    compute_next_targets,
)
from .chain_filter import chain_rotations
from .feasibility import GateConfig, check_self_collision, drive_gate_failed_slots, drive_residual_means
from .force_event import (
    ForceEvent,
    ForceEventGenerator,
    ForceFieldConfig,
    TrapezoidalTimeProfile,
    make_zero_force_event,
)
from .ik import (
    BaseLimits,
    IKProblem,
    TaskWeights,
    _com_world_from_link,
    _link_origin_from_com_world,
    build_ref_qpos,
    build_reference_trajectory,
    check_fk_consistency,
    compute_reference_targets,
    load_fraction,
    make_ik_problem,
    read_com_poses,
    set_frame_target,
    set_initial_state,
    solve_ik_step,
    torque_external_at_com_world,
    world_lin_vel_to_body,
    world_vecs_to_base_frame,
)
from .layout import (
    EPISODE_FULL_LAYOUT_VERSION,
    EPISODE_LAYOUT_README,
    EPISODE_LAYOUT_VERSION,
    dataset_keys,
)
from .robot_model import RobotModel

MODES = ("force", "couple")

# Salt of the per-entry random stream of the couple. The couple of an entry does not change
# between attempts: feasibility is reached by scaling it down, not by drawing it again.
COUPLE_SEED_SALT = 0xC0FFEE


@dataclass
class ReferenceConfig:
    """Reference motion of an episode."""

    duration: float = 10.0  # s
    fps: int = 50
    # Commanded base velocity and height, sampled uniformly once per episode. The velocity
    # ranges are zero: the reference stands still and all base motion comes from yielding.
    vx_range: Tuple[float, float] = (0.0, 0.0)
    vy_range: Tuple[float, float] = (0.0, 0.0)
    yaw_rate_range: Tuple[float, float] = (0.0, 0.0)
    height_range: Tuple[float, float] = (0.56, 0.78)
    # A frame counts as loaded when the force norm exceeds this [N].
    force_zero_threshold: float = 1e-3


@dataclass
class ChainConfig:
    """Virtual torque of the chain filter and range of the angular stiffness command.

    The angular admittance is driven by ``tau_virt = kappa * dtheta_chain``, so its steady state
    is ``(kappa / k_r) * dtheta_chain``: only the ratio ``kappa / k_r`` matters. ``k_r`` is
    sampled log-uniformly in ``[k_r_min, k_r_max]`` and ``kappa`` sits at the log-centre of that
    range. ``k_r = kappa`` reproduces the passive response of the PD-controlled arm, smaller
    values command up to three times more rotation, larger values up to 3.3 times less.
    """

    kappa: float = 30.0     # N m/rad
    k_r_min: float = 10.0   # N m/rad
    k_r_max: float = 100.0  # N m/rad


@dataclass
class CoupleConfig:
    """Pure couples (``mode="couple"``).

    Which force points may receive a couple, and how often its direction is drawn near the
    loaded link's own joint axis, is part of the robot specification.
    """

    # Peak magnitude of the couple on one force point: Beta(3, 1) * mag_sample_max, at most mag_max.
    mag_sample_max: float = 5.0  # N m
    mag_max: float = 10.0        # N m
    # Summed peak couple over the active force points: upper limit, and floor below which the
    # episode is abandoned (the couple is too weak to be a useful label).
    sum_peak_limit: float = 10.0  # N m
    min_sum_peak: float = 0.5     # N m
    # A frame counts as loaded when the couple norm exceeds this.
    zero_threshold: float = 0.2   # N m
    # Half-angle of the cone around the joint axis for directions drawn near the axis.
    twist_cone_deg: float = 10.0


@dataclass
class SolverConfig:
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)
    force_field: ForceFieldConfig = field(default_factory=ForceFieldConfig)
    weights: TaskWeights = field(default_factory=TaskWeights)
    base_limits: BaseLimits = field(default_factory=BaseLimits)
    admittance: AdmittanceConfig = field(default_factory=AdmittanceConfig)
    chain: ChainConfig = field(default_factory=ChainConfig)
    couple: CoupleConfig = field(default_factory=CoupleConfig)
    gates: GateConfig = field(default_factory=GateConfig)


def _silent(*args: Any, **kwargs: Any) -> None:
    return None


@dataclass
class _Reference:
    """Reference motion of one attempt."""

    vx: float
    vy: float
    yaw_dot: float
    height: float
    base_pos: np.ndarray           # (T, 3)
    base_quat: np.ndarray          # (T, 4) wxyz
    joint_pos: np.ndarray          # (T, J) MuJoCo order
    joint_pos_policy: np.ndarray   # (T, J) policy order
    joint_vel_policy: np.ndarray   # (T, J) policy order


@dataclass
class _Loads:
    """Stiffness command and external loads sampled for one attempt."""

    active_mask: np.ndarray             # (N,) bool
    shared_tp: TrapezoidalTimeProfile   # envelope shared by all active force points
    events: List[ForceEvent]            # one per force point
    K_robot_lin_per_group: np.ndarray   # (G,)
    K_robot_ang_per_group: np.ndarray   # (G,)
    group_active_mask: np.ndarray       # (G,) bool


@dataclass
class _Solution:
    """Motion solved for the current load scale, and the wrenches recorded along it."""

    joint_pos: np.ndarray           # (T, J) MuJoCo order
    joint_vel: np.ndarray           # (T, J) MuJoCo order
    base_pos: np.ndarray            # (T, 3)
    base_quat: np.ndarray           # (T, 4) wxyz
    base_lin_vel_body: np.ndarray   # (T, 3)
    base_ang_vel_body: np.ndarray   # (T, 3)
    torque_world: np.ndarray        # (T, N, 3) stored external torque r x F + c
    tau_virt_world: np.ndarray      # (T, N, 3) virtual torque of the chain filter
    F_drive_world: np.ndarray       # (T, N, 3) spring-damper force of the admittance
    tau_drive_world: np.ndarray     # (T, N, 3) spring-damper torque of the admittance
    couple_world: np.ndarray        # (T, N, 3) free couple

    @staticmethod
    def zeros(n_frames: int, n_joints: int, n_points: int) -> "_Solution":
        T, J, N = n_frames, n_joints, n_points
        return _Solution(
            joint_pos=np.zeros((T, J), dtype=np.float64),
            joint_vel=np.zeros((T, J), dtype=np.float64),
            base_pos=np.zeros((T, 3), dtype=np.float64),
            base_quat=np.zeros((T, 4), dtype=np.float64),
            base_lin_vel_body=np.zeros((T, 3), dtype=np.float64),
            base_ang_vel_body=np.zeros((T, 3), dtype=np.float64),
            torque_world=np.zeros((T, N, 3), dtype=np.float64),
            tau_virt_world=np.zeros((T, N, 3), dtype=np.float64),
            F_drive_world=np.zeros((T, N, 3), dtype=np.float64),
            tau_drive_world=np.zeros((T, N, 3), dtype=np.float64),
            couple_world=np.zeros((T, N, 3), dtype=np.float64),
        )


@dataclass
class _FeasibilityResult:
    """Outcome of the feasibility check of one solved motion."""

    sum_peak_force: float      # N
    sum_peak_couple: float     # N m
    too_weak: bool             # load below the training floor
    drive_ok: bool
    collision_ok: bool
    collision_details: Dict[str, Any]
    over_budget: bool          # summed peak load above the limit


@dataclass
class _LinkPoses:
    """World pose of every force-point link: centre of mass and orientation."""

    com: np.ndarray    # (N, 3)
    quat: np.ndarray   # (N, 4) wxyz

    @staticmethod
    def zeros(n_points: int) -> "_LinkPoses":
        return _LinkPoses(
            com=np.zeros((n_points, 3), dtype=np.float64),
            quat=np.zeros((n_points, 4), dtype=np.float64),
        )


@dataclass
class _ReferencePose:
    """The reference at one frame."""

    qpos: np.ndarray                          # full qpos
    links: Dict[str, Dict[str, np.ndarray]]   # world pose of the pelvis and of the force-point links
    points: _LinkPoses                        # the force-point links, centre of mass and orientation


@dataclass
class _Admittance:
    """Admittance of the force points: constants of the episode, and state between frames."""

    k_p: np.ndarray                 # (N,) N/m
    k_r: np.ndarray                 # (N,) N m/rad
    mass: np.ndarray                # (N,)
    inertia: np.ndarray             # (N,)
    velocity: BodyVelocityState     # virtual velocity
    solved_prev: _LinkPoses         # solved and reference poses one frame earlier
    reference_prev: _LinkPoses


# ---------------------------------------------------------------------------------------------
# Sampling: reference, stiffness command and loads
# ---------------------------------------------------------------------------------------------


def _sample_reference(
    robot: RobotModel,
    entry: Dict[str, Any],
    ref_cfg: ReferenceConfig,
    rng: np.random.Generator,
    restart_index: int,
    n_frames: int,
    dt: float,
    log: Callable[..., None],
) -> _Reference:
    """Draw the base command (velocity, height) and build the reference motion of the entry."""
    vx = float(rng.uniform(*ref_cfg.vx_range))
    vy = float(rng.uniform(*ref_cfg.vy_range))
    yaw_dot = float(rng.uniform(*ref_cfg.yaw_rate_range))
    height = float(rng.uniform(*ref_cfg.height_range))
    log(
        f"[solve] entry id={entry['entry_id']} source={entry['source_clip']}/frame={entry['source_frame']} "
        f"restart_index={restart_index} height={height:.4f}"
    )
    base_pos, base_quat, joint_pos_policy, joint_vel_policy = build_reference_trajectory(
        robot, n_frames, dt, vx, vy, yaw_dot, height,
        upper_pose=entry["upper_pose"],
    )
    return _Reference(
        vx=vx, vy=vy, yaw_dot=yaw_dot, height=height,
        base_pos=base_pos, base_quat=base_quat, joint_pos=robot.policy_to_mujoco(joint_pos_policy),
        joint_pos_policy=joint_pos_policy, joint_vel_policy=joint_vel_policy,
    )


def _sample_force_events(
    robot: RobotModel,
    entry: Dict[str, Any],
    generator: ForceEventGenerator,
    active_mask: np.ndarray,
    shared_tp: TrapezoidalTimeProfile,
    link_quat: Dict[str, np.ndarray],
    K_robot_lin_per_group: np.ndarray,
    n_frames: int,
    dt: float,
) -> List[ForceEvent]:
    """Draw the force-field stiffness and, if the point is active, the force of every force point.

    ``link_quat`` holds the orientation of every force-point link when the event starts. The
    angular stiffness of the events is not known yet; the caller sets it.
    """
    timestamps = np.arange(n_frames) * dt
    # Contact geometry from the library entry.
    library_p_app = np.asarray(entry["p_app_link"], dtype=np.float64)  # (N, 3)
    library_n_body = np.asarray(entry["normal_body"], dtype=np.float64)  # (N, 3)
    events: List[ForceEvent] = []
    for j, sp in enumerate(robot.force_points):
        g = robot.group_index[j]
        K_env_j = float(generator.sample_env_stiffness())
        K_robot_lin_j = float(K_robot_lin_per_group[g])  # broadcast from group

        if active_mask[j]:
            ev_j = generator.build_ramp_event(
                timestamps=timestamps,
                time_profile=shared_tp,
                body_quat_at_event_start=link_quat[sp.link],
                p_app_link=library_p_app[j],
                normal_body=library_n_body[j],
                robot_stiffness=K_robot_lin_j,
                env_stiffness=K_env_j,
                robot_stiffness_angular=float("nan"),  # set by the caller
                target_link=sp.link,
            )
        else:
            ev_j = make_zero_force_event(
                n_frames, timestamps, sp.link,
                K_robot_lin_j, K_env_j, float("nan"),
                force_limit=generator.config.force_limit,
            )
        events.append(ev_j)
    return events


def _direction_in_cone(rng: np.random.Generator, axis: np.ndarray, half_angle_deg: float) -> np.ndarray:
    """Uniform direction inside a cone around ``axis``: cosφ ~ U[cos(cone), 1], azimuth uniform."""
    cos_min = float(np.cos(np.radians(half_angle_deg)))
    cz = float(rng.uniform(cos_min, 1.0))
    az = float(rng.uniform(0.0, 2.0 * np.pi))
    b1 = np.cross(axis, [0.0, 0.0, 1.0])
    if float(np.linalg.norm(b1)) < 1e-6:
        b1 = np.cross(axis, [0.0, 1.0, 0.0])
    b1 /= np.linalg.norm(b1)
    b2 = np.cross(axis, b1)
    sz = float(np.sqrt(max(0.0, 1.0 - cz * cz)))
    return cz * axis + sz * (np.cos(az) * b1 + np.sin(az) * b2)


def _sample_couple(
    rng: np.random.Generator,
    bias_axis: Optional[np.ndarray],
    bias_p: float,
    link_quat: np.ndarray,
    couple_cfg: CoupleConfig,
) -> Optional[np.ndarray]:
    """Draw the peak couple of one force point (3,), world frame; ``None`` if it has no direction.

    Direction: with probability ``bias_p`` inside a cone around ±(the rotation axis of the link's
    own joint, at the pose where the event starts), otherwise isotropic. The link's own joint is
    loaded directly by a couple along its axis, so that direction always produces a rotation.
    ``bias_axis`` is that axis in the link frame, ``None`` if the link has no joint of its own.
    """
    use_twist = bool(float(rng.uniform()) < bias_p and bias_axis is not None)
    if use_twist:
        axis_w = np.zeros(3, dtype=np.float64)
        mujoco.mju_rotVecQuat(axis_w, bias_axis, np.asarray(link_quat, dtype=np.float64).reshape(4))
        axis_w *= 1.0 if float(rng.uniform()) < 0.5 else -1.0
        direction = _direction_in_cone(rng, axis_w, couple_cfg.twist_cone_deg)
    else:
        direction = rng.normal(size=3)
    dn = float(np.linalg.norm(direction))
    if dn < 1e-12:
        return None
    direction /= dn
    cmag = min(float(rng.beta(3.0, 1.0)) * couple_cfg.mag_sample_max, couple_cfg.mag_max)
    return cmag * direction


def _replace_forces_by_couples(
    robot: RobotModel,
    entry: Dict[str, Any],
    couple_cfg: CoupleConfig,
    base_seed: int,
    active_mask: np.ndarray,
    shared_tp: TrapezoidalTimeProfile,
    link_quat: Dict[str, np.ndarray],
    events: List[ForceEvent],
) -> None:
    """Couple mode: replace the force of every active force point by a free couple, in place.

    The couple rides the same envelope. The event keeps its application point, timing and
    stiffness values, so the inverse kinematics treats the link as loaded, while the linear
    admittance target stays on the reference (F = 0). The couple is drawn from a stream keyed by
    the entry and the force point only, independent of the attempt.
    """
    time_profile = np.asarray(shared_tp.time_profile, dtype=np.float64)
    for j, sp in enumerate(robot.force_points):
        if not active_mask[j]:
            continue
        ev_j = events[j]
        ev_j.force_xyz[:] = 0.0
        ev_j.displacement_profile[:] = 0.0
        ev_j.robot_displacement_profile[:] = 0.0
        ev_j.target_displacement[:] = 0.0
        if not robot.couple_enabled[j]:
            # This force point does not take couples: it stays unloaded.
            continue
        rng = np.random.default_rng([int(base_seed), int(entry["entry_id"]), int(j), COUPLE_SEED_SALT])
        couple = _sample_couple(
            rng, robot.couple_bias_axes[j], robot.couple_twist_bias_p, link_quat[sp.link], couple_cfg
        )
        if couple is not None:
            ev_j.couple_xyz[:] = time_profile[:, None] * couple


def _sample_angular_stiffness(
    robot: RobotModel, chain_cfg: ChainConfig, rng: np.random.Generator
) -> np.ndarray:
    """Draw the angular stiffness of every group, log-uniform in [k_r_min, k_r_max]."""
    log_lo = float(np.log(max(chain_cfg.k_r_min, 1e-9)))
    log_hi = float(np.log(max(chain_cfg.k_r_max, chain_cfg.k_r_min + 1e-9)))
    K_robot_ang_per_group = np.array([
        float(np.exp(rng.uniform(log_lo, log_hi)))
        for _g in range(robot.n_groups)
    ], dtype=np.float64)
    # A group without an angular channel stores 0 ("no channel"). Its draw above is kept.
    for g in robot.linear_only_groups:
        K_robot_ang_per_group[g] = 0.0
    return K_robot_ang_per_group


def _sample_loads(
    robot: RobotModel,
    entry: Dict[str, Any],
    config: SolverConfig,
    couple_only: bool,
    generator: ForceEventGenerator,
    base_seed: int,
    ref: _Reference,
    n_frames: int,
    dt: float,
    log: Callable[..., None],
) -> _Loads:
    """Sample the event envelope, the stiffness command and the load of every force point.

    The draws are made in a fixed order from ``generator.rng``: envelope, linear stiffness of
    every group, force-field stiffness (and, if active, force) of every force point, angular
    stiffness of every group. The couples of couple mode come from their own per-entry streams.

    The robot stiffness is sampled once per group and shared by the force points of the group
    (one limb has one commanded stiffness). The stiffness of the force field and the load are
    sampled per force point. Every group and force point draws its values whether it is active
    or not, so the random stream does not depend on the contact pattern.
    """
    N = robot.n_points
    n_groups = robot.n_groups

    # Active force points come from the library entry.
    active_mask = np.asarray(entry["active_mask"], dtype=bool).copy()
    if active_mask.size != N:
        raise ValueError(
            f"library entry has {active_mask.size} force points, robot {robot.spec.name!r} has {N}"
        )

    # Envelope shared by all active force points.
    shared_tp = generator.sample_trapezoidal_time_profile(n_frames, dt)
    log(
        f"[solve] event: rest={shared_tp.rest_period:.2f}s ramp_up={shared_tp.ramp_up_duration:.2f}s "
        f"hold={shared_tp.hold_duration:.2f}s ramp_down={shared_tp.ramp_down_duration:.2f}s"
    )

    # Orientation of every force-point link when the event starts. The world-frame direction of
    # each load is fixed at this orientation for the whole event.
    start = shared_tp.event_start_idx
    link_pose = compute_reference_targets(
        robot.model, robot.force_point_links, ref.joint_pos[start], ref.base_pos[start], ref.base_quat[start]
    )
    link_quat = {link: pose["quat"] for link, pose in link_pose.items()}

    # Linear stiffness, loads, angular stiffness.
    K_robot_lin_per_group = np.array([
        generator.sample_robot_stiffness() for _ in range(n_groups)
    ], dtype=np.float64)
    events = _sample_force_events(
        robot, entry, generator, active_mask, shared_tp, link_quat, K_robot_lin_per_group, n_frames, dt
    )
    if couple_only:
        _replace_forces_by_couples(
            robot, entry, config.couple, base_seed, active_mask, shared_tp, link_quat, events
        )
    K_robot_ang_per_group = _sample_angular_stiffness(robot, config.chain, generator.rng)
    for j in range(N):
        events[j].robot_stiffness_angular = float(K_robot_ang_per_group[robot.group_index[j]])

    group_active_mask = np.zeros(n_groups, dtype=bool)
    for g in range(n_groups):
        group_active_mask[g] = any(
            robot.group_index[j] == g and active_mask[j] for j in range(N)
        )

    log(
        "[solve] K_lin [N/m]: "
        + ", ".join(f"{robot.group_names[g]}={K_robot_lin_per_group[g]:.2f}" for g in range(n_groups))
        + "; K_ang [N m/rad]: "
        + ", ".join(f"{robot.group_names[g]}={K_robot_ang_per_group[g]:.2f}" for g in range(n_groups))
        + "; active: "
        + ", ".join(sp.name for j, sp in enumerate(robot.force_points) if active_mask[j])
    )

    return _Loads(
        active_mask=active_mask,
        shared_tp=shared_tp,
        events=events,
        K_robot_lin_per_group=K_robot_lin_per_group,
        K_robot_ang_per_group=K_robot_ang_per_group,
        group_active_mask=group_active_mask,
    )


# ---------------------------------------------------------------------------------------------
# Solving the frames: admittance, chain filter, inverse kinematics
# ---------------------------------------------------------------------------------------------


def _reference_pose(robot: RobotModel, ref: _Reference, i: int) -> _ReferencePose:
    """The reference at frame ``i``."""
    bodies = [robot.spec.pelvis_link] + list(robot.force_point_links)
    links = compute_reference_targets(
        robot.model, bodies, ref.joint_pos[i], ref.base_pos[i], ref.base_quat[i]
    )
    points = _LinkPoses.zeros(robot.n_points)
    for j, sp in enumerate(robot.force_points):
        points.com[j] = _com_world_from_link(links[sp.link]["pos"], links[sp.link]["quat"], robot.com_locals[j])
        points.quat[j] = links[sp.link]["quat"]
    qpos = build_ref_qpos(robot.model, ref.base_pos[i], ref.base_quat[i], ref.joint_pos[i])
    return _ReferencePose(qpos=qpos, links=links, points=points)


def _solved_poses(robot: RobotModel, configuration: mink.Configuration) -> _LinkPoses:
    """Poses of the force-point links in the configuration solved last."""
    com, quat = read_com_poses(configuration, robot.model, robot.force_point_links, robot.com_locals)
    return _LinkPoses(com=com, quat=quat)


def _external_wrench(
    robot: RobotModel, loads: _Loads, i: int, link_quat: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """External wrench of every force point at frame ``i``, world frame: force, couple, torque.

    The torque is the moment of the force about the link CoM, plus the free couple (a free
    vector, it transfers to the CoM unchanged). Inactive force points have zeros.
    """
    N = robot.n_points
    F_ext = np.zeros((N, 3), dtype=np.float64)
    c_ext = np.zeros((N, 3), dtype=np.float64)
    tau_ext = np.zeros((N, 3), dtype=np.float64)
    for j, event in enumerate(loads.events):
        if loads.active_mask[j]:
            F_ext[j] = event.force_xyz[i]
            c_ext[j] = event.couple_xyz[i]
            tau_ext[j] = torque_external_at_com_world(
                link_quat[j], event.p_app_link, robot.com_locals[j], F_ext[j]
            ) + c_ext[j]
    return F_ext, c_ext, tau_ext


def _virtual_torque(
    robot: RobotModel,
    chain_cfg: ChainConfig,
    loads: _Loads,
    F_ext: np.ndarray,
    c_ext: np.ndarray,
    qpos_ref: np.ndarray,
    qpos_solved: np.ndarray,
    chain_scratch: mujoco.MjData,
    chain_jacp: np.ndarray,
    chain_jacr: np.ndarray,
) -> np.ndarray:
    """Virtual torque of the chain filter on every force point (N, 3), world frame.

    The load (contact points and Jacobians) is evaluated at the configuration solved at the
    previous frame, while the yield is applied at the reference configuration and measured from
    it, so the virtual torque is a displacement from the reference, like the spring error of the
    admittance. Iterated over the frames of the slowly ramping load this converges to the passive
    equilibrium of the PD-controlled chain when k_r = kappa. One call covers all active contacts.
    Force points without an angular channel are left out: their virtual torque stays zero and
    their orientation target is the reference (:func:`_admittance_step`).
    """
    tau_virt = np.zeros((robot.n_points, 3), dtype=np.float64)
    js = [j for j in range(robot.n_points) if loads.active_mask[j] and robot.angular_enabled[j]]
    if js:
        dthetas = chain_rotations(
            robot.model, chain_scratch,
            [(robot.force_point_body_ids[j], loads.events[j].p_app_link, F_ext[j], c_ext[j]) for j in js],
            qpos_ref,
            robot.chain_dof_idx, robot.chain_qpos_idx, robot.chain_kq_inv, chain_jacp,
            qpos_eval=qpos_solved,
            jacr_buf=chain_jacr,
        )
        for k, j in enumerate(js):
            tau_virt[j] = chain_cfg.kappa * dthetas[k]
    return tau_virt


def _make_admittance(
    robot: RobotModel, config: SolverConfig, loads: _Loads, solved: _LinkPoses, reference: _LinkPoses
) -> _Admittance:
    """Admittance at the start of the episode, one row per force point."""
    events, N = loads.events, robot.n_points
    # Admittance stiffness k_p [N/m] and k_r [N m/rad] per force point. The angular
    # stiffness is zeroed when the force-point tasks carry no orientation cost.
    k_p = np.array([float(events[j].robot_stiffness) for j in range(N)], dtype=np.float64)
    k_r = np.array([float(events[j].robot_stiffness_angular) for j in range(N)], dtype=np.float64)
    point_ori = (
        float(config.weights.unloaded_orientation_weight) > 0.0
        or float(config.weights.loaded_orientation_weight) > 0.0
    )
    if not point_ori:
        k_r[:] = 0.0
    return _Admittance(
        k_p=k_p,
        k_r=k_r,
        mass=np.full(N, float(config.admittance.mass), dtype=np.float64),
        inertia=np.full(N, float(config.admittance.inertia), dtype=np.float64),
        velocity=BodyVelocityState.zeros(N),
        solved_prev=solved,
        reference_prev=reference,
    )


def _admittance_step(
    robot: RobotModel,
    cfg: AdmittanceConfig,
    admittance: _Admittance,
    active_mask: np.ndarray,
    solved: _LinkPoses,
    reference: _LinkPoses,
    F_ext: np.ndarray,
    tau_virt: np.ndarray,
    dt: float,
) -> Tuple[_LinkPoses, np.ndarray, np.ndarray]:
    """One admittance step: target pose, drive force and drive torque of every force point.

    ``admittance`` carries the virtual velocity and the poses of the previous frame, and is
    updated. An inactive force point has k_p = k_r = 0 and no load, so its admittance produces no
    deviation: its target is the reference, its drive wrench zero, and its task weight is zero as
    well. A force point without an angular channel (torso) keeps the linear half only.
    """
    ref_lin_vel = (reference.com - admittance.reference_prev.com) / float(dt)
    ref_ang_vel = _ref_ang_vel_world_batch(admittance.reference_prev.quat, reference.quat, float(dt))
    solved_lin_vel = (solved.com - admittance.solved_prev.com) / float(dt)
    solved_ang_vel = _ref_ang_vel_world_batch(admittance.solved_prev.quat, solved.quat, float(dt))

    # Inactive force points: reset the virtual state and zero the stiffness.
    k_p = admittance.k_p.copy()
    k_r = admittance.k_r.copy()
    for j in range(robot.n_points):
        if not active_mask[j]:
            admittance.velocity.vel[j] = 0.0
            admittance.velocity.ang_vel[j] = 0.0
            k_p[j] = 0.0
            k_r[j] = 0.0
        elif not robot.angular_enabled[j]:
            # No angular channel: the angular half follows the inactive path
            # (k_r is already 0 for the group). The linear half stays active.
            admittance.velocity.ang_vel[j] = 0.0

    target_com, target_quat, diag = compute_next_targets(
        solved.com, solved.quat, reference.com, reference.quat,
        ref_lin_vel, ref_ang_vel, solved_lin_vel, solved_ang_vel,
        admittance.velocity, k_p, k_r, F_ext, tau_virt,
        admittance.mass, admittance.inertia, dt,
        cfg.vel_clip, cfg.ang_vel_clip,
        cfg.damping_ratio, cfg.integration_damping_lin, cfg.integration_damping_ang,
        return_diagnostics=True,
    )
    # Drive wrench and target. Inactive force points: zero drive, target = reference.
    F_drive, tau_drive = diag["F_drive"], diag["tau_drive"]
    for j in range(robot.n_points):
        if not active_mask[j]:
            F_drive[j] = 0.0
            tau_drive[j] = 0.0
            target_com[j] = reference.com[j]
            target_quat[j] = reference.quat[j]
        elif not robot.angular_enabled[j]:
            # No angular channel: the orientation target is the reference. This is
            # required: the admittance integrates the target from the solved pose, so
            # with zero k_r the link would otherwise hold wherever it drifted.
            tau_drive[j] = 0.0
            target_quat[j] = reference.quat[j]

    admittance.solved_prev = solved
    admittance.reference_prev = reference
    return _LinkPoses(com=target_com, quat=target_quat), F_drive, tau_drive


def _set_reference_targets(robot: RobotModel, tasks: Dict[str, mink.Task], ref_i: _ReferencePose) -> None:
    """The pelvis and the joint posture follow the reference."""
    pelvis = ref_i.links[robot.spec.pelvis_link]
    set_frame_target(tasks["pelvis"], pelvis["pos"], pelvis["quat"])
    if "posture" in tasks:
        tasks["posture"].set_target(ref_i.qpos)


def _set_force_point_targets(
    robot: RobotModel,
    weights: TaskWeights,
    tasks: Dict[str, mink.Task],
    events: List[ForceEvent],
    i: int,
    target: _LinkPoses,
) -> None:
    """The force points follow their admittance targets.

    The cost of a force-point task is w_unloaded + alpha * (w_loaded - w_unloaded), alpha =
    envelope of its event (zero for an inactive force point).
    """
    w0p = weights.unloaded_position_weight
    w1p = weights.loaded_position_weight
    w0o = weights.unloaded_orientation_weight
    w1o = weights.loaded_orientation_weight
    for j, sp in enumerate(robot.force_points):
        link_pos = _link_origin_from_com_world(target.com[j], target.quat[j], robot.com_locals[j])
        set_frame_target(tasks[sp.name], link_pos, target.quat[j])
        alpha_j = load_fraction(events[j].time_profile, i)
        tasks[sp.name].set_position_cost(w0p + alpha_j * (w1p - w0p))
        tasks[sp.name].set_orientation_cost(w0o + alpha_j * (w1o - w0o))


def _record_motion(sol: _Solution, i: int, qpos: np.ndarray, vel: np.ndarray, base_quat: np.ndarray) -> None:
    """Record frame ``i``; the base velocity is expressed in the base frame given by ``base_quat``."""
    n_joints = sol.joint_pos.shape[1]
    sol.joint_pos[i] = qpos[7 : 7 + n_joints]
    sol.base_pos[i] = qpos[:3]
    sol.base_quat[i] = qpos[3:7]
    sol.joint_vel[i] = vel[6 : 6 + n_joints]
    sol.base_lin_vel_body[i] = world_lin_vel_to_body(vel[0:3], base_quat)
    sol.base_ang_vel_body[i] = vel[3:6]


def _solve_first_frame(
    robot: RobotModel,
    config: SolverConfig,
    loads: _Loads,
    ref_0: _ReferencePose,
    configuration: mink.Configuration,
    ik: IKProblem,
    sol: _Solution,
    dt: float,
) -> _LinkPoses:
    """Frame 0: every task tracks the reference; no admittance, no virtual torque, no drive wrench.

    It is not a special case of the later frames. The force-point tasks track the reference poses
    of the links directly and keep their unloaded weights, the base velocity is expressed in the
    base frame before the integration step, and the external torque is taken at the pose after it.

    Returns the poses of the force-point links before the step: the "previous frame" of the finite
    differences at frame 1.
    """
    _set_reference_targets(robot, ik.tasks, ref_0)
    for sp in robot.force_points:
        set_frame_target(ik.tasks[sp.name], ref_0.links[sp.link]["pos"], ref_0.links[sp.link]["quat"])

    vel = solve_ik_step(configuration, ik, config.weights, dt)
    base_quat = configuration.data.qpos[3:7].copy()
    solved = _solved_poses(robot, configuration)
    configuration.integrate_inplace(vel, dt)
    _record_motion(sol, 0, configuration.data.qpos, vel, base_quat)

    _, sol.couple_world[0], sol.torque_world[0] = _external_wrench(
        robot, loads, 0, _solved_poses(robot, configuration).quat
    )
    return solved


def _solve_frames(
    robot: RobotModel,
    config: SolverConfig,
    ref: _Reference,
    loads: _Loads,
    configuration: mink.Configuration,
    chain_scratch: mujoco.MjData,
    chain_jacp: np.ndarray,
    chain_jacr: np.ndarray,
    n_frames: int,
    dt: float,
) -> _Solution:
    """Solve the whole episode for the loads currently stored in ``loads.events``.

    Frame 0 tracks the reference. From frame 1 on, every force point follows its admittance:
    the target of frame ``i`` is integrated from the pose solved at frame ``i - 1``, the external
    force and the virtual torque of the chain filter, and the inverse kinematics tracks it.
    """
    weights = config.weights
    sol = _Solution.zeros(n_frames, robot.n_joints, robot.n_points)

    # Start from the first frame of the reference.
    set_initial_state(configuration, ref.base_pos[0], ref.base_quat[0], ref.joint_pos[0])
    check_fk_consistency(
        robot.model, configuration, [robot.spec.pelvis_link] + list(robot.force_point_links),
        ref.base_pos[0], ref.base_quat[0], ref.joint_pos[0],
    )
    ik = make_ik_problem(robot, weights, config.base_limits, config.gates.joint_range_scale, dt)

    ref_0 = _reference_pose(robot, ref, 0)
    solved_0 = _solve_first_frame(robot, config, loads, ref_0, configuration, ik, sol, dt)
    admittance = _make_admittance(robot, config, loads, solved_0, ref_0.points)

    for i in range(1, n_frames):
        # The configuration solved at the previous frame, and the reference of this frame.
        qpos_solved = configuration.data.qpos.copy()
        solved = _solved_poses(robot, configuration)
        ref_i = _reference_pose(robot, ref, i)

        # External wrench, and the virtual torque the chain filter derives from it.
        F_ext, c_ext, tau_ext = _external_wrench(robot, loads, i, solved.quat)
        tau_virt = _virtual_torque(
            robot, config.chain, loads, F_ext, c_ext, ref_i.qpos, qpos_solved,
            chain_scratch, chain_jacp, chain_jacr,
        )

        # Admittance: drive wrench and target pose of every force point.
        target, F_drive, tau_drive = _admittance_step(
            robot, config.admittance, admittance, loads.active_mask, solved, ref_i.points, F_ext, tau_virt, dt
        )

        # Inverse kinematics: one step towards the targets.
        _set_reference_targets(robot, ik.tasks, ref_i)
        _set_force_point_targets(robot, weights, ik.tasks, loads.events, i, target)
        try:
            vel = solve_ik_step(configuration, ik, weights, dt)
        except NoSolutionFound as e:
            raise RuntimeError(
                f"inverse kinematics failed at frame {i} "
                f"(solver={weights.ik_solver}, damping={weights.ik_damping})"
            ) from e
        configuration.integrate_inplace(vel, dt)

        qpos = configuration.data.qpos.copy()
        _record_motion(sol, i, qpos, vel, qpos[3:7])
        sol.torque_world[i] = tau_ext
        sol.couple_world[i] = c_ext
        sol.tau_virt_world[i] = tau_virt
        sol.F_drive_world[i] = F_drive
        sol.tau_drive_world[i] = tau_drive

    return sol


# ---------------------------------------------------------------------------------------------
# Feasibility check and load reduction
# ---------------------------------------------------------------------------------------------


def _check_feasibility(
    robot: RobotModel, config: SolverConfig, loads: _Loads, sol: _Solution
) -> _FeasibilityResult:
    """Evaluate the feasibility gates on the solved motion.

    All of them are evaluated, also when an earlier one fails: :func:`_log_feasibility` reports
    every outcome. :func:`_solve_with_load_reduction` acts on the first one that fails.
    """
    couple_cfg, gates = config.couple, config.gates
    active_mask, events = loads.active_mask, loads.events

    # Peak load of every active force point.
    per_slot_peak_F = np.zeros(robot.n_points, dtype=np.float64)
    per_slot_peak_C = np.zeros(robot.n_points, dtype=np.float64)
    for j in range(robot.n_points):
        if not bool(active_mask[j]):
            continue
        per_slot_peak_F[j] = float(np.max(np.linalg.norm(events[j].force_xyz, axis=1)))
        per_slot_peak_C[j] = float(np.max(np.linalg.norm(events[j].couple_xyz, axis=1)))
    sum_peak_force = float(per_slot_peak_F[active_mask].sum())
    sum_peak_couple = float(per_slot_peak_C[active_mask].sum())

    # 1. Training floor. All active force points share one envelope, so the sum of the peaks
    # equals the peak of the summed load, the quantity the training curriculum bins on. An
    # episode is too weak only if both the force and the couple are below their floors.
    too_weak = bool(
        np.any(active_mask)
        and sum_peak_force < gates.min_sum_peak_force
        and sum_peak_couple < couple_cfg.min_sum_peak
    )

    # 2. Drive gate. The torque side compares the drive with the virtual torque (the input
    # of the angular admittance), not with the stored external torque.
    failed_slots = drive_gate_failed_slots(
        active_mask=active_mask,
        events=events,
        sol_F_drive_world=sol.F_drive_world,
        sol_tau_drive_world=sol.tau_drive_world,
        sol_torque_world=sol.tau_virt_world,
        ft_th=float(config.reference.force_zero_threshold),
        ct_th=couple_cfg.zero_threshold,
        th_mean_F=gates.drive_force_residual,
        th_mean_tau=gates.drive_torque_residual,
        ang_enabled=robot.angular_enabled,
    )

    # 3. Self-collision of the solved motion.
    collision_ok, collision_details = check_self_collision(
        robot.model,
        sol.base_pos,
        sol.base_quat,
        sol.joint_pos,
        robot.n_joints,
        robot.collision_geom_id_pairs,
        max_allowed_penetration_m=gates.max_penetration,
        distmax_scan=gates.collision_distmax,
    )

    # 4. Load budget.
    over_budget = bool(
        sum_peak_force > gates.sum_peak_force_limit
        or sum_peak_couple > couple_cfg.sum_peak_limit
    )
    return _FeasibilityResult(
        sum_peak_force=sum_peak_force,
        sum_peak_couple=sum_peak_couple,
        too_weak=too_weak,
        drive_ok=(len(failed_slots) == 0),
        collision_ok=collision_ok,
        collision_details=collision_details,
        over_budget=over_budget,
    )


def _log_feasibility(
    log: Callable[..., None],
    robot: RobotModel,
    config: SolverConfig,
    loads: _Loads,
    sol: _Solution,
    result: _FeasibilityResult,
    per_slot_scale: np.ndarray,
    decay_iter: int,
) -> None:
    """Report one pass over the feasibility gates: scales, peak loads, outcomes, residuals."""
    gates = config.gates
    active_mask, events = loads.active_mask, loads.events
    scales = ", ".join(
        f"{sp.name}={per_slot_scale[j]:.4g}" for j, sp in enumerate(robot.force_points) if active_mask[j]
    )
    log(
        f"[solve] iteration {decay_iter}: scale({scales}) sum_peak_force={result.sum_peak_force:.2f} N "
        f"sum_peak_couple={result.sum_peak_couple:.2f} N m weak={result.too_weak} drive_ok={result.drive_ok} "
        f"collision_ok={result.collision_ok} over_budget={result.over_budget}"
    )
    for j, sp in enumerate(robot.force_points):
        if not bool(active_mask[j]):
            continue
        n_loaded, mean_dF, mean_dtau, _, _ = drive_residual_means(
            events[j].force_xyz,
            sol.F_drive_world[:, j, :],
            sol.tau_drive_world[:, j, :],
            sol.tau_virt_world[:, j, :],
            ft_th=float(config.reference.force_zero_threshold),
            dF_th=gates.drive_force_residual,
            dtau_th=gates.drive_torque_residual,
            couple_xyz=events[j].couple_xyz,
            ct_th=config.couple.zero_threshold,
        )
        log(
            f"[solve]   {sp.name}: loaded frames={n_loaded} mean force residual={mean_dF:.3f} N "
            f"mean torque residual={mean_dtau:.3f} N m"
        )
    if not result.collision_ok:
        log(f"[solve]   collision: {result.collision_details}")


def _solve_with_load_reduction(
    robot: RobotModel,
    config: SolverConfig,
    ref: _Reference,
    loads: _Loads,
    n_frames: int,
    dt: float,
    log: Callable[..., None],
) -> Optional[Tuple[_Solution, np.ndarray, int]]:
    """Solve and check, reducing the load of all active force points until every gate passes.

    Returns the solution, the final scale of every force point and the number of iterations, or
    ``None`` if the attempt is given up. ``loads.events`` holds the scaled loads afterwards.
    """
    model = robot.model
    gates = config.gates
    active_mask, events = loads.active_mask, loads.events
    configuration = mink.Configuration(model)
    # Scratch data and buffers of the chain filter.
    chain_scratch = mujoco.MjData(model)
    chain_jacp = np.zeros((3, int(model.nv)), dtype=np.float64)
    chain_jacr = np.zeros((3, int(model.nv)), dtype=np.float64)

    # Unscaled loads. Every iteration applies the current scale to these, so repeated decays
    # do not accumulate rounding. The couple decays together with the force.
    F_backup_world = np.stack([ev.force_xyz.copy() for ev in events], axis=1)
    C_backup_world = np.stack([ev.couple_xyz.copy() for ev in events], axis=1)
    per_slot_scale = np.ones(robot.n_points, dtype=np.float64)  # current scale of each force point (1.0 = full)
    decay_iter = 0
    while True:
        decay_iter += 1
        if decay_iter > gates.max_decay_iterations:
            log(f"[solve] gave up after {gates.max_decay_iterations} decay iterations")
            return None
        # Re-apply current per-slot scale to events from unscaled backup.
        for j in range(robot.n_points):
            events[j].force_xyz[:] = F_backup_world[:, j, :] * per_slot_scale[j]
            events[j].couple_xyz[:] = C_backup_world[:, j, :] * per_slot_scale[j]

        sol = _solve_frames(
            robot, config, ref, loads, configuration, chain_scratch, chain_jacp, chain_jacr, n_frames, dt
        )
        result = _check_feasibility(robot, config, loads, sol)
        if log is not _silent:
            _log_feasibility(log, robot, config, loads, sol, result, per_slot_scale, decay_iter)

        # The first failing gate decides:
        #   1. load below the training floor    -> give up
        #   2. drive gate fails                 -> scale all active loads by gates.drive_decay
        #   3. self-collision                   -> scale by gates.collision_decay
        #   4. summed peak load over the limit  -> scale by gates.sum_decay
        #   5. accept
        # All active force points decay together. Scaling only the failing one lets the
        # others keep the redundancy they took from it, and it then fails again.
        if result.too_weak:
            return None
        if not result.drive_ok:
            per_slot_scale[active_mask] *= gates.drive_decay
        elif not result.collision_ok:
            per_slot_scale[active_mask] *= gates.collision_decay
        elif result.over_budget:
            per_slot_scale[active_mask] *= gates.sum_decay
        else:
            return sol, per_slot_scale, decay_iter


# ---------------------------------------------------------------------------------------------
# Assembling the episode, and the entry point
# ---------------------------------------------------------------------------------------------


def _build_episode(
    robot: RobotModel,
    config: SolverConfig,
    entry: Dict[str, Any],
    *,
    couple_only: bool,
    layout: str,
    filter_name: str,
    base_seed: int,
    restart_index: int,
    fps: int,
    n_frames: int,
    ref: _Reference,
    loads: _Loads,
    sol: _Solution,
    per_slot_scale: np.ndarray,
    decay_iter: int,
    force_limit: float,
) -> Dict[str, np.ndarray]:
    """Assemble the episode dictionary of an accepted attempt (see :mod:`lac_datagen.layout`)."""
    N = robot.n_points
    force_points = robot.force_points
    com_locals = robot.com_locals
    weights = config.weights
    admit_cfg = config.admittance
    chain_cfg = config.chain
    couple_cfg = config.couple
    gates = config.gates
    vx, vy, yaw_dot, height = ref.vx, ref.vy, ref.yaw_dot, ref.height
    joint_pos_policy, joint_vel_policy = ref.joint_pos_policy, ref.joint_vel_policy
    active_mask, events, shared_tp = loads.active_mask, loads.events, loads.shared_tp
    K_robot_lin_per_group = loads.K_robot_lin_per_group
    K_robot_ang_per_group = loads.K_robot_ang_per_group
    group_active_mask = loads.group_active_mask
    sol_joint_pos, sol_joint_vel = sol.joint_pos, sol.joint_vel
    sol_base_pos, sol_base_quat = sol.base_pos, sol.base_quat
    sol_base_lin_vel_body, sol_base_ang_vel_body = sol.base_lin_vel_body, sol.base_ang_vel_body
    sol_torque_world, sol_tau_virt_world = sol.torque_world, sol.tau_virt_world
    sol_F_drive_world, sol_tau_drive_world = sol.F_drive_world, sol.tau_drive_world
    sol_couple_world = sol.couple_world

    sol_base_lin_vel_xy = sol_base_lin_vel_body[:, :2].copy()
    sol_base_ang_vel_yaw = sol_base_ang_vel_body[:, 2].copy()

    sol_joint_pos_policy = robot.mujoco_to_policy(sol_joint_pos)
    sol_joint_vel_policy = robot.mujoco_to_policy(sol_joint_vel)

    # Peak force and stored torque per force point (active only).
    per_point_peak_F = np.zeros(N, dtype=np.float64)
    per_point_peak_tau = np.zeros(N, dtype=np.float64)
    for j in range(N):
        if bool(active_mask[j]):
            per_point_peak_F[j] = float(np.max(np.linalg.norm(events[j].force_xyz, axis=1)))
            per_point_peak_tau[j] = float(np.max(np.linalg.norm(sol_torque_world[:, j, :], axis=1)))

    cmd_base_lin_vel_xy = np.zeros((n_frames, 2), dtype=np.float64)
    cmd_base_lin_vel_xy[:, 0] = vx
    cmd_base_lin_vel_xy[:, 1] = vy
    cmd_base_ang_vel_yaw = np.full(n_frames, yaw_dot, dtype=np.float64)
    cmd_base_height = np.full(n_frames, height)
    sol_base_height = sol_base_pos[:, 2].copy()

    cmd_vx = cmd_base_lin_vel_xy[:, 0].copy()
    cmd_vy = cmd_base_lin_vel_xy[:, 1].copy()
    sol_vx = sol_base_lin_vel_xy[:, 0].copy()
    sol_vy = sol_base_lin_vel_xy[:, 1].copy()

    F_ext_world = np.stack([events[j].force_xyz for j in range(N)], axis=1)        # [T, N, 3]
    tau_ext_world = sol_torque_world.copy()                                         # [T, N, 3]
    F_drive_world_arr = sol_F_drive_world.copy()                                    # [T, N, 3]
    tau_drive_world_arr = sol_tau_drive_world.copy()                                # [T, N, 3]
    tau_virt_world_arr = sol_tau_virt_world.copy()                                  # [T, N, 3]
    couple_world_arr = sol_couple_world.copy()                                      # [T, N, 3]
    time_profile_arr = np.asarray(shared_tp.time_profile, dtype=np.float64)         # [T]
    robot_displacement_arr = np.stack(
        [events[j].robot_displacement_profile for j in range(N)], axis=1
    )                                                                               # [T, N, 3]
    # Base-frame views: rotate every row into the base frame of the solved motion.
    F_ext_base = np.stack(
        [world_vecs_to_base_frame(F_ext_world[:, j, :], sol_base_quat) for j in range(N)], axis=1
    )
    tau_ext_base = np.stack(
        [world_vecs_to_base_frame(tau_ext_world[:, j, :], sol_base_quat) for j in range(N)], axis=1
    )
    K_env_lin_arr = np.array([float(events[j].env_stiffness) for j in range(N)], dtype=np.float64)
    p_app_link_frame_arr = np.stack([np.asarray(events[j].p_app_link).reshape(3) for j in range(N)], axis=0)
    com_local_arr = np.stack(com_locals, axis=0)

    episode: Dict[str, np.ndarray] = {
        "layout_version": np.array(EPISODE_FULL_LAYOUT_VERSION, dtype=object),
        "format_readme": np.array(EPISODE_LAYOUT_README, dtype=object),
        # --- base trajectory ---
        "cmd_vx": cmd_vx,
        "cmd_vy": cmd_vy,
        "cmd_base_ang_vel_yaw": cmd_base_ang_vel_yaw,
        "cmd_base_height": cmd_base_height,
        "sol_vx": sol_vx,
        "sol_vy": sol_vy,
        "sol_base_ang_vel_yaw": sol_base_ang_vel_yaw,
        "sol_base_height": sol_base_height,
        "fps": np.array(fps),
        "n_frames": np.array(n_frames),
        # --- force points ---
        "force_point_names": np.array([sp.name for sp in force_points], dtype=object),
        "force_point_link_names": np.array([sp.link for sp in force_points], dtype=object),
        "force_point_com_local": com_local_arr,                      # [N, 3]
        "active_mask": active_mask.astype(bool),                     # [N]
        "force_point_group_names": np.array(robot.group_names, dtype=object),        # [G]
        "force_point_group_idx": np.array(robot.group_index, dtype=np.int32),        # [N]
        "K_robot_lin_per_group": K_robot_lin_per_group.astype(np.float64),           # [G]
        "K_robot_ang_per_group": K_robot_ang_per_group.astype(np.float64),           # [G]
        "group_active_mask": group_active_mask.astype(bool),                         # [G]
        "K_env_lin": K_env_lin_arr,                                  # [N]
        "p_app_link_frame": p_app_link_frame_arr,                    # [N, 3]
        "peak_force": per_point_peak_F,                              # [N]
        "peak_torque": per_point_peak_tau,                           # [N]
        "final_per_slot_scale": per_slot_scale.copy(),               # [N], 1.0 = no decay
        "decay_iter_used": np.array(int(decay_iter), dtype=np.int32),
        # --- per-frame loads ---
        "F_ext_world": F_ext_world,                                  # [T, N, 3]
        "tau_ext_world": tau_ext_world,                              # [T, N, 3]
        "F_ext_base": F_ext_base,                                    # [T, N, 3]
        "tau_ext_base": tau_ext_base,                                # [T, N, 3]
        "F_drive_world": F_drive_world_arr,                          # [T, N, 3]
        "tau_drive_world": tau_drive_world_arr,                      # [T, N, 3]
        "tau_virt_world": tau_virt_world_arr,                        # [T, N, 3]
        "couple_world": couple_world_arr,                            # [T, N, 3]
        "robot_displacement": robot_displacement_arr,                # [T, N, 3]
        "time_profile": time_profile_arr,                            # [T]
        "shared_rest_period": np.array(float(shared_tp.rest_period), dtype=np.float64),
        "shared_ramp_up_duration": np.array(float(shared_tp.ramp_up_duration), dtype=np.float64),
        "shared_hold_duration": np.array(float(shared_tp.hold_duration), dtype=np.float64),
        "shared_ramp_down_duration": np.array(float(shared_tp.ramp_down_duration), dtype=np.float64),
        "shared_event_start_idx": np.array(int(shared_tp.event_start_idx), dtype=np.int32),
        # --- provenance ---
        "library_entry_id": np.array(int(entry["entry_id"]), dtype=np.int32),
        "library_idx": np.array(int(entry.get("library_idx", 0)), dtype=np.int32),
        "library_source_clip": np.array(str(entry["source_clip"]), dtype=object),
        "library_source_frame": np.array(int(entry["source_frame"]), dtype=np.int32),
        "omomo_filter": np.array(str(filter_name), dtype=object),
        # --- solver settings of this episode ---
        "chain_k_r_max": np.array(float(chain_cfg.k_r_max), dtype=np.float64),
        # The load of the chain filter is evaluated at the solved configuration, and the
        # commanded rotation has no travel stop. Both keys are constants of this code.
        "chain_tau_virt_eval": np.array("solved", dtype=object),
        "min_train_sum_peak_n": np.array(float(gates.min_sum_peak_force), dtype=np.float64),
        "chain_kappa": np.array(float(chain_cfg.kappa), dtype=np.float64),
        "chain_k_r_min": np.array(float(chain_cfg.k_r_min), dtype=np.float64),
        "chain_dtheta_max": np.array(0.0, dtype=np.float64),
        "hand_with_force_position_weight": np.array(
            float(weights.loaded_position_weight), dtype=np.float64
        ),
        "hand_with_force_orientation_weight": np.array(
            float(weights.loaded_orientation_weight), dtype=np.float64
        ),
        "pelvis_position_weight": np.array(
            float(weights.pelvis_position_weight), dtype=np.float64
        ),
        "pelvis_orientation_weight": np.array(
            float(weights.pelvis_orientation_weight), dtype=np.float64
        ),
        "drive_ext_tau_threshold": np.array(
            float(gates.drive_torque_residual), dtype=np.float64
        ),
        "admit_damping_ratio": np.array(
            float(admit_cfg.damping_ratio),
            dtype=np.float64,
        ),
        # Posture weight of the first waist joint (yaw).
        "posture_waist_yaw_weight": np.array(
            float(robot.waist_posture_dofs[0][1]),
            dtype=np.float64,
        ),
        "rng_seed": np.array(int(base_seed), dtype=np.int64),
        "rng_restart_index": np.array(int(restart_index), dtype=np.int64),
        "force_event_peak_limit": np.array(float(force_limit), dtype=np.float64),
        "couple_only": np.array(int(bool(couple_only)), dtype=np.int32),
        "couple_mag_sample_max": np.array(float(couple_cfg.mag_sample_max), dtype=np.float64),
        "couple_mag_max": np.array(float(couple_cfg.mag_max), dtype=np.float64),
        "couple_sum_peak_limit": np.array(float(couple_cfg.sum_peak_limit), dtype=np.float64),
        "couple_min_train_sum_peak": np.array(float(couple_cfg.min_sum_peak), dtype=np.float64),
        "couple_twist_bias_p": np.array(float(robot.couple_twist_bias_p), dtype=np.float64),
        "couple_twist_cone_deg": np.array(float(couple_cfg.twist_cone_deg), dtype=np.float64),
    }
    # Reference and solved joint trajectories, one key per joint.
    for j, name in enumerate(robot.joint_names):
        episode[name] = joint_pos_policy[:, j].copy()
        episode[f"{name}_velocity"] = joint_vel_policy[:, j].copy()
    for j, name in enumerate(robot.joint_names):
        episode[f"sol_{name}"] = sol_joint_pos_policy[:, j].copy()
        episode[f"sol_{name}_velocity"] = sol_joint_vel_policy[:, j].copy()

    if layout == "dataset":
        episode["layout_version"] = np.array(EPISODE_LAYOUT_VERSION, dtype=object)
        episode = {k: episode[k] for k in dataset_keys(robot.joint_names) if k in episode}
    return episode


def solve_entry(
    robot: RobotModel,
    entry: Dict[str, Any],
    *,
    mode: str,
    seed: int,
    shard_id: int,
    restart_index: int,
    config: Optional[SolverConfig] = None,
    layout: str = "dataset",
    filter_name: str = "any",
    log: Optional[Callable[..., None]] = None,
) -> Optional[Dict[str, np.ndarray]]:
    """One attempt at an episode for a contact-library entry.

    All random draws of the attempt come from ``SeedSequence([seed, shard_id, restart_index])``
    (the couple of an entry additionally from ``[seed, entry_id, slot, COUPLE_SEED_SALT]``), so
    an attempt is reproducible from these numbers.

    Args:
        robot: robot specification bound to its MuJoCo model.
        entry: contact-library entry (:meth:`lac_datagen.contact_library.ContactLibrary.get`).
        mode: ``"force"`` or ``"couple"``.
        seed, shard_id, restart_index: key of the random stream of this attempt.
        config: solver settings; the defaults are those of the released policies' training data.
        layout: ``"dataset"`` for the keys stored in dataset shards, ``"full"`` to add the
            intermediate quantities (world-frame wrenches, drive wrench, virtual torque).
        filter_name: recorded in the episode.
        log: function called with progress messages, e.g. ``print``. Silent by default.

    Returns:
        The episode as a dictionary of arrays, or ``None`` if the attempt was not accepted.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if layout not in ("dataset", "full"):
        raise ValueError(f"layout must be 'dataset' or 'full', got {layout!r}")
    if robot.collision_geom_id_pairs is None:
        raise ValueError(
            f"robot {robot.spec.name!r} has no self-collision groups in its specification; "
            "add them (lac_robots, field self_collision_groups) before generating data"
        )
    config = config or SolverConfig()
    log = log or _silent
    couple_only = mode == "couple"
    fps = config.reference.fps
    dt = 1.0 / fps
    n_frames = int(round(config.reference.duration * fps))
    base_seed = int(seed)
    restart_index = int(restart_index)
    rng = np.random.default_rng(np.random.SeedSequence([base_seed, int(shard_id), restart_index]))

    # 1. Sample the reference, the stiffness command and the loads.
    ref = _sample_reference(robot, entry, config.reference, rng, restart_index, n_frames, dt, log)
    force_config = replace(config.force_field)
    force_config.seed = int(rng.integers(0, 2**31))
    generator = ForceEventGenerator(force_config)
    loads = _sample_loads(robot, entry, config, couple_only, generator, base_seed, ref, n_frames, dt, log)

    # 2. and 3. Solve frame by frame and check, reducing the load until every gate passes.
    accepted = _solve_with_load_reduction(robot, config, ref, loads, n_frames, dt, log)
    if accepted is None:
        return None
    sol, per_slot_scale, decay_iter = accepted

    return _build_episode(
        robot, config, entry,
        couple_only=couple_only, layout=layout, filter_name=filter_name,
        base_seed=base_seed, restart_index=restart_index, fps=fps, n_frames=n_frames,
        ref=ref, loads=loads, sol=sol, per_slot_scale=per_slot_scale, decay_iter=decay_iter,
        force_limit=force_config.force_limit,
    )
