"""External force events applied to the robot during one episode.

A force event is a world-frame force that ramps up, holds and ramps down along a trapezoidal
envelope. It is modelled as a virtual spring field of stiffness ``K_env`` displaced along the
contact normal, ``F = K_env * x``. Every active force point of an episode shares one envelope;
magnitude and direction are sampled per point.

A pure couple (see :mod:`lac_datagen.solver`, ``mode="couple"``) rides the same envelope and is
stored in :attr:`ForceEvent.couple_xyz`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import mujoco
import numpy as np


def _quat_rotate_vec(quat_wxyz: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate vector by quaternion (wxyz). Returns new vector."""
    out = np.empty(3)
    mujoco.mju_rotVecQuat(out, vec, quat_wxyz)
    return out


@dataclass
class ForceFieldConfig:
    """Sampling ranges of a force event.

    Force and displacement are tied by ``F = K_env * x`` (force field) and ``d = F / K_robot``
    (robot displacement under the commanded linear stiffness).
    """

    # Commanded linear stiffness of the robot K_robot [N/m], log-uniform.
    robot_stiffness_range: Tuple[float, float] = (10.0, 500.0)
    robot_stiffness_log_uniform: bool = True

    # Stiffness of the virtual force field K_env [N/m], log-uniform.
    env_stiffness_range: Tuple[float, float] = (10.0, 500.0)
    env_stiffness_log_uniform: bool = True

    # Upper bound of the peak force of one force point [N]. The displacement of the force field is
    # drawn from Beta(3, 1) on [x_min, x_max] with x_max proportional to this bound wherever the
    # force bound is the binding one, so changing it rescales the force distribution.
    force_limit: float = 70.0

    # Upper bound of the robot displacement F / K_robot [m].
    displacement_limit: float = 4.0

    # Durations [s], each sampled uniformly: rest before the event, ramp up, hold, ramp down
    # (ramp up and ramp down are drawn independently from ``ramp_duration_range``).
    rest_period_range: Tuple[float, float] = (0.5, 1.0)
    ramp_duration_range: Tuple[float, float] = (1.0, 3.0)
    hold_duration_range: Tuple[float, float] = (1.0, 3.0)

    # Seed of the event generator. Set per attempt by the solver.
    seed: Optional[int] = None


@dataclass(frozen=True)
class TrapezoidalTimeProfile:
    """Episode-shared trapezoidal envelope (rest, ramp up, hold, ramp down).

    Attributes
    ----------
    time_profile : (T,) float64 in [0, 1]
        The envelope value at each frame.
    event_start_idx : int
        Frame at which ramp_up begins (force first becomes non-zero).
    ramp_up_end_idx, hold_end_idx, event_end_idx : int
        End frame of each phase. Half-open intervals:
        rest = [0, event_start_idx); ramp_up = [event_start_idx, ramp_up_end_idx);
        hold = [ramp_up_end_idx, hold_end_idx); ramp_down = [hold_end_idx, event_end_idx).
    rest_period, ramp_up_duration, hold_duration, ramp_down_duration : float
        Sampled durations in seconds.
    """
    time_profile: np.ndarray
    event_start_idx: int
    ramp_up_end_idx: int
    hold_end_idx: int
    event_end_idx: int
    rest_period: float
    ramp_up_duration: float
    hold_duration: float
    ramp_down_duration: float


def build_trapezoidal_time_profile(
    n_frames: int,
    dt: float,
    rest_period: float,
    ramp_up_duration: float,
    hold_duration: float,
    ramp_down_duration: float,
) -> TrapezoidalTimeProfile:
    """Pure function: build trapezoidal envelope from 4 phase durations."""
    event_start_idx = max(0, min(int(rest_period / dt), n_frames - 1))
    ramp_up_frames = max(1, int(ramp_up_duration / dt))
    hold_frames = max(1, int(hold_duration / dt))
    ramp_down_frames = max(1, int(ramp_down_duration / dt))
    ramp_up_end_idx = event_start_idx + ramp_up_frames
    hold_end_idx = ramp_up_end_idx + hold_frames
    ramp_down_end_idx = hold_end_idx + ramp_down_frames
    event_end_idx = min(ramp_down_end_idx, n_frames)

    tp = np.zeros(n_frames, dtype=np.float64)
    for i in range(n_frames):
        if i < event_start_idx:
            tp[i] = 0.0
        elif i < ramp_up_end_idx:
            tp[i] = (i - event_start_idx) / ramp_up_frames
        elif i < hold_end_idx:
            tp[i] = 1.0
        elif i < ramp_down_end_idx:
            tp[i] = 1.0 - (i - hold_end_idx) / ramp_down_frames
        else:
            tp[i] = 0.0

    return TrapezoidalTimeProfile(
        time_profile=tp,
        event_start_idx=event_start_idx,
        ramp_up_end_idx=ramp_up_end_idx,
        hold_end_idx=hold_end_idx,
        event_end_idx=event_end_idx,
        rest_period=rest_period,
        ramp_up_duration=ramp_up_duration,
        hold_duration=hold_duration,
        ramp_down_duration=ramp_down_duration,
    )


@dataclass
class ForceEvent:
    """External load on one force point over an episode of T frames."""

    timestamps: np.ndarray  # (T,) time in seconds

    force_xyz: np.ndarray  # (T, 3) force in world frame [N]

    robot_stiffness: float  # K_robot [N/m], commanded linear stiffness
    env_stiffness: float  # K_env [N/m], stiffness of the force field
    force_limit: float  # [N]

    displacement_profile: np.ndarray  # (T, 3) force-field displacement = F / K_env
    robot_displacement_profile: np.ndarray  # (T, 3) robot displacement = F / K_robot

    robot_stiffness_angular: float  # commanded angular stiffness [N m/rad]

    p_app_link: np.ndarray  # (3,) application point in the link frame [m]

    # Trapezoidal envelope in [0, 1]; all zeros for an inactive force point.
    time_profile: np.ndarray  # (T,)

    target_link: str

    event_start_idx: int
    event_end_idx: int
    ramp_up_end_idx: int = 0
    hold_end_idx: int = 0

    target_displacement: np.ndarray = None  # (3,) robot displacement at the peak frame [m]

    # Free couple in world frame [N m], on the same envelope as the force. Zeros unless the
    # solver fills it (couple mode: force_xyz == 0 and couple_xyz = time_profile[:, None] * c).
    couple_xyz: np.ndarray = None  # (T, 3)


def make_zero_force_event(
    n_frames: int,
    timestamps: np.ndarray,
    target_link: str,
    robot_stiffness: float,
    env_stiffness: float,
    robot_stiffness_angular: float,
    force_limit: float,
) -> ForceEvent:
    """Placeholder for an inactive force point: zero load, stiffness values kept."""
    n = n_frames
    return ForceEvent(
        timestamps=timestamps,
        force_xyz=np.zeros((n, 3)),
        robot_stiffness=robot_stiffness,
        env_stiffness=env_stiffness,
        force_limit=force_limit,
        displacement_profile=np.zeros((n, 3)),
        robot_displacement_profile=np.zeros((n, 3)),
        robot_stiffness_angular=robot_stiffness_angular,
        p_app_link=np.zeros(3, dtype=np.float64),
        time_profile=np.zeros(n, dtype=np.float64),
        target_link=target_link,
        event_start_idx=0,
        event_end_idx=0,
        ramp_up_end_idx=0,
        hold_end_idx=0,
        target_displacement=np.zeros(3),
        couple_xyz=np.zeros((n, 3)),
    )


class ForceEventGenerator:
    """Samples force events. Owns the random generator of one attempt."""

    def __init__(self, config: ForceFieldConfig):
        self.config = config
        self.rng = (
            np.random.default_rng(config.seed) if config.seed is not None else np.random.default_rng()
        )

    def sample_robot_stiffness(self) -> float:
        """Sample the commanded linear stiffness K_robot [N/m]."""
        if self.config.robot_stiffness_log_uniform:
            log_min = np.log(self.config.robot_stiffness_range[0])
            log_max = np.log(self.config.robot_stiffness_range[1])
            return np.exp(self.rng.uniform(log_min, log_max))
        else:
            return self.rng.uniform(*self.config.robot_stiffness_range)

    def sample_env_stiffness(self) -> float:
        """Sample the force-field stiffness K_env [N/m]."""
        if self.config.env_stiffness_log_uniform:
            log_min = np.log(self.config.env_stiffness_range[0])
            log_max = np.log(self.config.env_stiffness_range[1])
            return np.exp(self.rng.uniform(log_min, log_max))
        else:
            return self.rng.uniform(*self.config.env_stiffness_range)

    def _valid_env_displacement_range(
        self,
        robot_stiffness: float,
        env_stiffness: float,
    ) -> Tuple[float, float]:
        """Valid range of the force-field displacement x.

        Force ``F = K_env * x`` and robot displacement ``d = K_env * x / K_robot`` give

        1. force limit:         ``x <= force_limit / K_env``
        2. displacement limit:  ``x <= displacement_limit * K_robot / K_env``
        """
        force_based_max = self.config.force_limit / env_stiffness
        robot_disp_based_max = self.config.displacement_limit * robot_stiffness / env_stiffness
        max_x = min(force_based_max, robot_disp_based_max)
        min_x = 0.01
        return (min_x, max_x)

    def sample_trapezoidal_time_profile(self, n_frames: int, dt: float) -> TrapezoidalTimeProfile:
        """Sample the envelope shared by all active force points of the episode."""
        return build_trapezoidal_time_profile(
            n_frames=n_frames,
            dt=dt,
            rest_period=float(self.rng.uniform(*self.config.rest_period_range)),
            ramp_up_duration=float(self.rng.uniform(*self.config.ramp_duration_range)),
            hold_duration=float(self.rng.uniform(*self.config.hold_duration_range)),
            ramp_down_duration=float(self.rng.uniform(*self.config.ramp_duration_range)),
        )

    def build_ramp_event(
        self,
        timestamps: np.ndarray,
        time_profile: TrapezoidalTimeProfile,
        body_quat_at_event_start: np.ndarray,
        p_app_link: np.ndarray,
        normal_body: np.ndarray,
        robot_stiffness: float,
        env_stiffness: float,
        robot_stiffness_angular: float,
        target_link: str,
    ) -> ForceEvent:
        """Build the force event of one active force point.

        Direction (fixed in the world frame for the whole event)::

            direction = normalize(R(body_quat_at_event_start) @ normal_body)

        Magnitude::

            x ~ Beta(3, 1) on the valid displacement range
            force_xyz[t] = time_profile[t] * K_env * x * direction

        Parameters
        ----------
        timestamps : (T,) seconds
        time_profile : envelope shared by the episode
        body_quat_at_event_start : (4,) wxyz, world orientation of the link when the event starts
        p_app_link : (3,) application point in the link frame (from the contact library)
        normal_body : (3,) unit push direction in the link frame (from the contact library)
        robot_stiffness, env_stiffness : K_robot, K_env [N/m]
        robot_stiffness_angular : commanded angular stiffness [N m/rad]; may be NaN and
            overwritten by the caller afterwards
        target_link : body name of the force point
        """
        n_frames = int(time_profile.time_profile.shape[0])
        if int(timestamps.shape[0]) != n_frames:
            raise ValueError(
                f"timestamps length {timestamps.shape[0]} != time_profile length {n_frames}"
            )

        # Direction in world frame, fixed at event start.
        normal_world = _quat_rotate_vec(
            np.asarray(body_quat_at_event_start, dtype=np.float64).reshape(4),
            np.asarray(normal_body, dtype=np.float64).reshape(3),
        )
        nnorm = float(np.linalg.norm(normal_world))
        disp_direction = (normal_world / nnorm) if nnorm > 1e-10 else np.array([0.0, 0.0, 1.0])

        # Per-slot magnitude (Beta(3, 1) bias toward larger displacements).
        x_min, x_max = self._valid_env_displacement_range(robot_stiffness, env_stiffness)
        env_disp_magnitude = float(x_min + (x_max - x_min) * self.rng.beta(3.0, 1.0))

        # Force trajectory: time_profile[t] * (env_stiffness * env_disp * disp_direction)
        target_env_displacement = env_disp_magnitude * disp_direction       # (3,)
        tp1d = np.asarray(time_profile.time_profile, dtype=np.float64)
        displacement_profile = tp1d[:, None] * target_env_displacement       # (T, 3)
        force_xyz = env_stiffness * displacement_profile                     # == tp[:, None] * peak_force_vec
        robot_displacement_profile = force_xyz / robot_stiffness

        # Robot displacement at the peak frame.
        if n_frames > 0:
            i_peak_force = int(np.argmax(np.linalg.norm(force_xyz, axis=1)))
            target_robot_displacement = robot_displacement_profile[i_peak_force].copy()
        else:
            target_robot_displacement = np.zeros(3, dtype=np.float64)

        return ForceEvent(
            timestamps=timestamps,
            force_xyz=force_xyz,
            robot_stiffness=robot_stiffness,
            env_stiffness=env_stiffness,
            force_limit=self.config.force_limit,
            displacement_profile=displacement_profile,
            robot_displacement_profile=robot_displacement_profile,
            robot_stiffness_angular=float(robot_stiffness_angular),
            p_app_link=np.asarray(p_app_link, dtype=np.float64).reshape(3).copy(),
            time_profile=tp1d,
            target_link=target_link,
            event_start_idx=int(time_profile.event_start_idx),
            event_end_idx=int(time_profile.event_end_idx),
            ramp_up_end_idx=int(time_profile.ramp_up_end_idx),
            hold_end_idx=int(time_profile.hold_end_idx),
            target_displacement=target_robot_displacement,
            couple_xyz=np.zeros((n_frames, 3)),
        )
