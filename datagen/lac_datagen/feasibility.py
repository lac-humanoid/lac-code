"""Feasibility gates applied to a solved episode.

An episode is accepted only if the commanded response is something the robot can produce:

* **drive gate**: at every loaded force point, the spring-damper wrench of the admittance
  (computed on the solved pose) must balance the external load on average. A large residual
  means the inverse kinematics could not follow the commanded displacement.
* **collision gate**: the solved motion must not self-penetrate deeper than a tolerance.
* **load budget**: the summed peak load of all active force points must stay within a limit.

When a gate fails the solver scales the load down and solves again; see
:func:`lac_datagen.solver.solve_entry`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np


@dataclass
class GateConfig:
    """Thresholds of the feasibility gates and of the load decay."""

    # An episode whose summed peak force over the active force points is below this floor is
    # abandoned: it is below the weakest bin of the force curriculum used in training. (Couple
    # episodes are judged on the couple floor in ``CoupleConfig`` instead.)
    min_sum_peak_force: float = 15.0  # N
    # Drive gate: mean over the loaded frames of | ||F_drive|| - ||F_ext|| | and of
    # | ||tau_drive|| - ||tau_virt|| |.
    drive_force_residual: float = 5.0   # N
    drive_torque_residual: float = 1.5  # N m
    # Summed peak force over the active force points must not exceed this.
    sum_peak_force_limit: float = 70.0  # N
    # Scale applied to the load of all active force points when a gate fails.
    drive_decay: float = 0.8
    collision_decay: float = 0.5
    sum_decay: float = 0.8
    max_decay_iterations: int = 50
    # Collision gate: largest allowed penetration, and the search radius of the distance query.
    max_penetration: float = 0.02  # m
    collision_distmax: float = 1.0  # m
    # Joint ranges used by the inverse kinematics: this fraction of each model range, centred.
    joint_range_scale: float = 0.95


def check_self_collision(
    model: mujoco.MjModel,
    sol_base_pos: np.ndarray,
    sol_base_quat: np.ndarray,
    sol_joint_pos: np.ndarray,
    n_joints: int,
    geom_id_pairs: Sequence[Tuple[int, int]],
    max_allowed_penetration_m: float,
    distmax_scan: float,
) -> Tuple[bool, Dict[str, Any]]:
    """Signed distance of every monitored geom pair at every frame of the solved motion.

    Passes if no pair penetrates deeper than ``max_allowed_penetration_m``. Stops at the first
    violation.

    Returns:
        ok: True if all frames and pairs are within tolerance (or there is no pair to check).
        details: ``min_signed_dist``, ``worst_frame``, ``worst_pair``, or the failing pair.
    """
    if not geom_id_pairs:
        return True, {
            "collision_geometry_ok": True,
            "skipped": True,
            "n_geom_pairs": 0,
        }
    data = mujoco.MjData(model)
    n_frames = int(sol_base_pos.shape[0])
    fromto = np.empty(6, dtype=np.float64)
    min_signed_dist = float("inf")
    worst_frame = -1
    worst_pair: Tuple[int, int] = (-1, -1)
    for i in range(n_frames):
        data.qpos[:3] = sol_base_pos[i]
        data.qpos[3:7] = sol_base_quat[i]
        data.qpos[7 : 7 + n_joints] = sol_joint_pos[i]
        mujoco.mj_forward(model, data)
        for g1, g2 in geom_id_pairs:
            d = float(
                mujoco.mj_geomDistance(
                    model, data, int(g1), int(g2), float(distmax_scan), fromto
                )
            )
            if d < min_signed_dist:
                min_signed_dist = d
                worst_frame = i
                worst_pair = (int(g1), int(g2))
            if d < -float(max_allowed_penetration_m):
                return False, {
                    "collision_geometry_ok": False,
                    "fail_frame": int(i),
                    "fail_pair": (int(g1), int(g2)),
                    "fail_signed_dist": d,
                    "max_allowed_penetration_m": float(max_allowed_penetration_m),
                    "min_signed_dist_global": min_signed_dist,
                    "n_geom_pairs": len(geom_id_pairs),
                }
    return True, {
        "collision_geometry_ok": True,
        "min_signed_dist": float(min_signed_dist),
        "worst_frame": int(worst_frame),
        "worst_pair": worst_pair,
        "n_geom_pairs": len(geom_id_pairs),
        "max_allowed_penetration_m": float(max_allowed_penetration_m),
    }


def drive_residual_means(
    force_xyz: np.ndarray,
    sol_F_drive: np.ndarray,
    sol_tau_drive: np.ndarray,
    tau_ext: np.ndarray,
    *,
    ft_th: float,
    dF_th: float,
    dtau_th: float,
    couple_xyz: Optional[np.ndarray] = None,
    ct_th: float = 0.0,
) -> Tuple[int, float, float, int, int]:
    """Mean residual of the drive wrench against the external load over the loaded frames.

    A frame is loaded if ``‖F‖ > ft_th`` or, when ``couple_xyz`` is given, ``‖c‖ > ct_th``. Over
    those frames this returns the mean of ``|‖F_drive‖−‖F_ext‖|`` and of ``|‖τ_drive‖−‖τ_ext‖|``,
    and the number of frames whose residual exceeds ``dF_th`` / ``dtau_th``.

    For a pure couple ``F_ext`` is zero, so the force residual is the mean drive force needed to
    hold the link on its reference position.

    Returns (n_loaded, mean_abs_dF, mean_abs_dtau, n_frames_dF_over_th, n_frames_dtau_over_th).
    """
    force_xyz = np.asarray(force_xyz, dtype=np.float64).reshape(-1, 3)
    n = int(force_xyz.shape[0])
    sol_F_drive = np.asarray(sol_F_drive, dtype=np.float64).reshape(n, 3)
    sol_tau_drive = np.asarray(sol_tau_drive, dtype=np.float64).reshape(n, 3)
    tau_ext = np.asarray(tau_ext, dtype=np.float64).reshape(n, 3)
    fn_mag = np.linalg.norm(force_xyz, axis=1)
    fd_mag = np.linalg.norm(sol_F_drive, axis=1)
    td_mag = np.linalg.norm(sol_tau_drive, axis=1)
    te_mag = np.linalg.norm(tau_ext, axis=1)
    cn_mag = None
    if couple_xyz is not None:
        cn_mag = np.linalg.norm(
            np.asarray(couple_xyz, dtype=np.float64).reshape(n, 3), axis=1
        )
    n_active = 0
    sum_dF = 0.0
    sum_dtau = 0.0
    n_over_dF = 0
    n_over_dtau = 0
    for i in range(n):
        loaded = float(fn_mag[i]) > float(ft_th)
        if not loaded and cn_mag is not None:
            loaded = float(cn_mag[i]) > float(ct_th)
        if not loaded:
            continue
        n_active += 1
        dF = abs(float(fd_mag[i] - fn_mag[i]))
        dtau = abs(float(td_mag[i] - te_mag[i]))
        sum_dF += dF
        sum_dtau += dtau
        if dF > float(dF_th):
            n_over_dF += 1
        if dtau > float(dtau_th):
            n_over_dtau += 1
    mean_dF = float(sum_dF / n_active) if n_active > 0 else 0.0
    mean_dtau = float(sum_dtau / n_active) if n_active > 0 else 0.0
    return n_active, mean_dF, mean_dtau, n_over_dF, n_over_dtau


def drive_gate_failed_slots(
    *,
    active_mask: np.ndarray,
    events: Sequence[Any],
    sol_F_drive_world: np.ndarray,   # [T, N, 3]
    sol_tau_drive_world: np.ndarray, # [T, N, 3]
    sol_torque_world: np.ndarray,    # [T, N, 3]
    ft_th: float,
    ct_th: float,
    th_mean_F: float,
    th_mean_tau: float,
    ang_enabled: Optional[np.ndarray] = None,  # [N] bool; False → skip the torque-side check
) -> List[int]:
    """Drive gate. Returns the indices of the force points that failed.

    An active force point fails if it has no loaded frame, or its mean force residual exceeds
    ``th_mean_F``, or (for a force point with an angular channel) its mean torque residual
    exceeds ``th_mean_tau``. ``sol_torque_world`` is the torque the angular admittance was
    driven with (the virtual torque of the chain filter).

    Force points without an angular channel skip the torque side: their virtual torque is zero,
    so the residual would be the damping term of the admittance alone.
    """
    thf = float(th_mean_F)
    tht = float(th_mean_tau)
    failed: List[int] = []
    for j in range(len(events)):
        if not bool(active_mask[j]):
            continue
        na, mnF, mnt, _, _ = drive_residual_means(
            events[j].force_xyz,
            sol_F_drive_world[:, j, :],
            sol_tau_drive_world[:, j, :],
            sol_torque_world[:, j, :],
            ft_th=ft_th, dF_th=thf, dtau_th=tht,
            couple_xyz=events[j].couple_xyz,
            ct_th=ct_th,
        )
        _ang_j = True if ang_enabled is None else bool(ang_enabled[j])
        if (na <= 0) or (mnF > thf) or (_ang_j and mnt > tht):
            failed.append(int(j))
    return failed
