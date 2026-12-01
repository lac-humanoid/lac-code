"""Virtual admittance of the force points.

Each force point is a virtual rigid body with mass ``m`` and inertia ``I`` attached to its
reference pose by a spring-damper of commanded stiffness ``k_p`` (linear) and ``k_r``
(angular). One step integrates

    m a      = k_p e_x + k_d (v_ref - v_solved) + F_ext  - D v
    I alpha  = k_r e_R + k_d (w_ref - w_solved) + tau    - D w

and returns the pose the inverse kinematics should track at the next frame. ``F_ext`` is the
external force; ``tau`` is the virtual torque from the chain filter
(:mod:`lac_datagen.chain_filter`). The pose errors are measured on the solved robot, so the
spring-damper terms are the wrench the commanded impedance has to produce to hold the pose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import numpy as np


@dataclass
class AdmittanceConfig:
    """Virtual dynamics shared by all force points.

    The stiffness values are not stored here; they are sampled per episode. The derivative
    gain is ``k_d = 2 * damping_ratio * sqrt(m * k_p)`` (same form for the angular channel).
    """

    mass: float = 1.0
    inertia: float = 1.0
    # Critical damping. Lower values leave a slow oscillation of arm and base in the labels,
    # because the solved pose feeds the integrator with one frame of delay.
    damping_ratio: float = 1.0
    # Damping -D * v on the virtual velocity state (stability of the integration).
    integration_damping_lin: float = 2.0
    integration_damping_ang: float = 2.0
    # Clips on the norm of the virtual velocities.
    vel_clip: float = 10.0
    ang_vel_clip: float = 10.0


@dataclass
class BodyVelocityState:
    """Virtual linear and angular velocity of the admittance integrator, one row per force point."""
    vel: np.ndarray       # (N, 3) world-frame linear velocity
    ang_vel: np.ndarray   # (N, 3) world-frame angular velocity

    @staticmethod
    def zeros(n_bodies: int) -> "BodyVelocityState":
        return BodyVelocityState(
            vel=np.zeros((n_bodies, 3), dtype=np.float64),
            ang_vel=np.zeros((n_bodies, 3), dtype=np.float64),
        )


def _clamp_norm_rows(v: np.ndarray, max_norm: float) -> np.ndarray:
    """Clamp each row of (N, 3) to have norm <= max_norm (in-place friendly)."""
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    scale = np.where(norms > max_norm, max_norm / np.maximum(norms, 1e-12), 1.0)
    return v * scale


def _so3_log(q_wxyz: np.ndarray) -> np.ndarray:
    """Logarithmic map SO(3) -> R^3 for a single quaternion (wxyz). Returns axis*angle."""
    w = float(q_wxyz[0])
    v = np.asarray(q_wxyz[1:4], dtype=np.float64)
    sin_half = np.linalg.norm(v)
    if sin_half < 1e-10:
        return np.zeros(3, dtype=np.float64)
    half_angle = np.arctan2(sin_half, abs(w))
    if w < 0:
        half_angle = np.pi - half_angle
        v = -v
        sin_half_corrected = np.linalg.norm(v)
        if sin_half_corrected < 1e-10:
            return np.zeros(3, dtype=np.float64)
        sin_half = sin_half_corrected
    angle = 2.0 * half_angle
    axis = v / sin_half
    return axis * angle


def _quat_multiply_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2 for (wxyz) quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64)


def _quat_conjugate_wxyz(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_from_rotvec(rotvec: np.ndarray) -> np.ndarray:
    """Rotation vector (axis*angle) -> quaternion (wxyz)."""
    angle = np.linalg.norm(rotvec)
    if angle < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    axis = rotvec / angle
    half = angle / 2.0
    return np.array([np.cos(half), *(axis * np.sin(half))], dtype=np.float64)


def _orientation_error_world(ref_quat_wxyz: np.ndarray, actual_quat_wxyz: np.ndarray) -> np.ndarray:
    """SO(3) error in world frame: log(ref * actual^{-1}). Returns (3,) rotation vector."""
    q_err = _quat_multiply_wxyz(ref_quat_wxyz, _quat_conjugate_wxyz(actual_quat_wxyz))
    if q_err[0] < 0:
        q_err = -q_err
    return _so3_log(q_err)


def _ref_ang_vel_world_batch(q_prev_wxyz: np.ndarray, q_curr_wxyz: np.ndarray, dt: float) -> np.ndarray:
    """Finite-difference reference angular velocity in world frame, (N,3).

    ``ω_ref ≈ log(q_curr * q_prev^{-1}) / dt`` (rotation from prev to curr).
    """
    N = int(q_prev_wxyz.shape[0])
    out = np.zeros((N, 3), dtype=np.float64)
    _dt = float(max(dt, 1e-9))
    for j in range(N):
        q_rel = _quat_multiply_wxyz(q_curr_wxyz[j], _quat_conjugate_wxyz(q_prev_wxyz[j]))
        if q_rel[0] < 0.0:
            q_rel = -q_rel
        out[j] = _so3_log(q_rel) / _dt
    return out


def _as_per_body_float_array(x: Union[float, np.ndarray], N: int, name: str) -> np.ndarray:
    """Broadcast scalar or validate length-N vector for per-body admittance parameters."""
    arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
    if arr.size == 1:
        return np.broadcast_to(arr, (N,)).copy()
    if arr.shape[0] != N:
        raise ValueError(f"{name} must be scalar or length-{N}, got shape {arr.shape}")
    return arr.copy()


def compute_next_targets(
    actual_pos: np.ndarray,       # (N, 3)
    actual_quat: np.ndarray,      # (N, 4) wxyz
    ref_pos: np.ndarray,          # (N, 3)
    ref_quat: np.ndarray,         # (N, 4) wxyz
    ref_lin_vel: np.ndarray,      # (N, 3) world — finite difference of the reference CoM
    ref_ang_vel: np.ndarray,      # (N, 3) world — finite difference of the reference orientation
    solved_lin_vel: np.ndarray,   # (N, 3) world — finite difference of the solved CoM
    solved_ang_vel: np.ndarray,   # (N, 3) world — finite difference of the solved orientation
    bvs: BodyVelocityState,
    kp: np.ndarray,               # (N,) or scalar
    kr: np.ndarray,               # (N,) or scalar
    F_ext: np.ndarray,            # (N, 3)
    tau_ext: np.ndarray,          # (N, 3)
    mass: Union[float, np.ndarray],
    inertia: Union[float, np.ndarray],
    dt: float,
    vel_clip: float,
    ang_vel_clip: float,
    damping_ratio: float = 1.0,
    integration_damping_lin: float = 2.0,
    integration_damping_ang: float = 2.0,
    return_diagnostics: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, np.ndarray]]]:
    """One admittance step for all force points.

    The drive wrench is the spring-damper term: proportional to the pose error between the
    reference and the solved body, plus a derivative term on the difference of their rates (both
    from finite differences). The virtual velocity state ``bvs`` enters only through the
    integration damping ``-D * bvs.vel`` / ``-D * bvs.ang_vel``, which is not part of the drive
    wrench. ``bvs`` is updated in place.

    ``mass`` and ``inertia`` may be scalars or one value per body.

    Returns:
        target_pos: (N, 3) world, target position of the centre of mass of each body.
        target_quat: (N, 4) wxyz, target orientation of each body.
        diagnostics: if ``return_diagnostics``, a dict of (N, 3) arrays of this step:
            ``F_p``, ``F_d_track``, ``F_drive``, ``F_damp``, ``F_total``, ``lin_acc``, ``lin_vel_after``,
            ``tau_p``, ``tau_d_track``, ``tau_drive``, ``tau_damp``, ``tau_total``, ``ang_acc``, ``ang_vel_after``.
            Otherwise ``None``.
    """
    N = actual_pos.shape[0]
    kp_arr = np.atleast_1d(np.asarray(kp, dtype=np.float64))
    kr_arr = np.atleast_1d(np.asarray(kr, dtype=np.float64))
    if kp_arr.shape[0] == 1:
        kp_arr = np.broadcast_to(kp_arr, (N,))
    if kr_arr.shape[0] == 1:
        kr_arr = np.broadcast_to(kr_arr, (N,))

    mass_arr = _as_per_body_float_array(mass, N, "mass")
    inertia_arr = _as_per_body_float_array(inertia, N, "inertia")

    zeta = float(max(damping_ratio, 0.0))
    eps_k = 1e-12
    D_lin = float(max(integration_damping_lin, 0.0))
    D_ang = float(max(integration_damping_ang, 0.0))

    # --- linear: m a = F_drive + F_ext + F_damp;  F_drive = k_p e_x + k_d (v_ref_fd - v_solved_fd) ---
    # e_x: reference vs solved CoM; D term: reference rate minus solved rate (not bvs).
    e_lin = ref_pos - actual_pos
    F_p = kp_arr[:, None] * e_lin
    k_d_lin = 2.0 * zeta * np.sqrt(np.maximum(kp_arr * mass_arr, eps_k))
    F_d_track = k_d_lin[:, None] * (ref_lin_vel - solved_lin_vel)
    F_drive = F_p + F_d_track
    F_damp = -D_lin * bvs.vel
    F_total = F_drive + F_ext + F_damp
    acc = F_total / mass_arr[:, None]
    bvs.vel += acc * dt
    bvs.vel = _clamp_norm_rows(bvs.vel, vel_clip)
    target_pos = actual_pos + bvs.vel * dt

    # --- angular: τ_drive = k_r e_R + k_d (ω_ref_fd - ω_solved_fd); τ_damp = -D_ang * bvs.ang_vel ---
    tau_p = np.zeros((N, 3), dtype=np.float64)
    for j in range(N):
        tau_p[j] = kr_arr[j] * _orientation_error_world(ref_quat[j], actual_quat[j])
    k_d_ang = 2.0 * zeta * np.sqrt(np.maximum(kr_arr * inertia_arr, eps_k))
    tau_d_track = k_d_ang[:, None] * (ref_ang_vel - solved_ang_vel)
    tau_drive = tau_p + tau_d_track
    tau_damp = -D_ang * bvs.ang_vel
    tau_total = tau_drive + tau_ext + tau_damp
    ang_acc = tau_total / inertia_arr[:, None]
    bvs.ang_vel += ang_acc * dt
    bvs.ang_vel = _clamp_norm_rows(bvs.ang_vel, ang_vel_clip)

    target_quat = np.zeros_like(actual_quat)
    for j in range(N):
        dq = _quat_from_rotvec(bvs.ang_vel[j] * dt)
        target_quat[j] = _quat_multiply_wxyz(dq, actual_quat[j])
        nrm = np.linalg.norm(target_quat[j])
        if nrm > 1e-12:
            target_quat[j] /= nrm

    diag_out: Optional[Dict[str, np.ndarray]] = None
    if return_diagnostics:
        diag_out = {
            "F_p": F_p.copy(),
            "F_d_track": F_d_track.copy(),
            "F_drive": F_drive.copy(),
            "F_damp": F_damp.copy(),
            "F_total": F_total.copy(),
            "lin_acc": acc.copy(),
            "lin_vel_after": bvs.vel.copy(),
            "tau_p": tau_p.copy(),
            "tau_d_track": tau_d_track.copy(),
            "tau_drive": tau_drive.copy(),
            "tau_damp": tau_damp.copy(),
            "tau_total": tau_total.copy(),
            "ang_acc": ang_acc.copy(),
            "ang_vel_after": bvs.ang_vel.copy(),
        }
    return target_pos, target_quat, diag_out
