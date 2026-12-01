"""Chain filter: the rotation an external load produces through the passive upper-body chain.

With the legs and the base held fixed, the waist and arm joints under PD control yield to an
external load like a chain of torsional springs. For contacts ``i`` with force ``F_i`` at point
``p_i`` and free couple ``c_i`` on body ``b_i``:

    tau_u   = sum_i  J_p(p_i)^T F_i + J_r(b_i)^T c_i      (chain-joint columns only)
    dq_u    = K_q^-1 tau_u                                 (K_q: PD stiffness of the chain joints)
    dtheta_i = log( R_i(q + dq_u) R_i(q)^-1 )              (exact forward kinematics)

``dtheta_i`` is the rotation of the loaded link that the robot can physically realize under
that load. The solver scales it into a virtual torque ``tau_virt = kappa * dtheta`` that drives
the angular admittance, so the commanded angular stiffness ``k_r`` modulates a realizable
rotation: at ``k_r = kappa`` the label equals the passive response of the PD-controlled arm,
below it the label is more compliant, above it stiffer.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import mujoco
import numpy as np

from .admittance import _orientation_error_world


def chain_rotations(
    model: mujoco.MjModel,
    data_scratch: mujoco.MjData,
    contacts: Sequence[Tuple],
    qpos_cur: np.ndarray,
    chain_dof_idx: np.ndarray,
    chain_qpos_idx: np.ndarray,
    chain_kq_inv: np.ndarray,
    jacp_buf: np.ndarray,
    qpos_eval: Optional[np.ndarray] = None,
    jacr_buf: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Rotations of the loaded links under external forces and free couples.

    The joint torques of all contacts are summed first (the quasi-static PD yield is linear in
    the applied torque, so superposition in joint space is exact), then one forward-kinematics
    pass gives the rotation of every loaded link. Coupling between contacts is therefore
    included: a force on the elbow rotates the hand of the same arm, and the two arms couple
    through the waist. The floating base and the legs are held fixed: the base has no joint
    stiffness, its compliance is the linear channel of the admittance.

    ``contacts`` is a sequence of ``(body_id, p_app_link (3,), F_world (3,))`` or, with a free
    couple, ``(body_id, p_app_link, F_world, c_world (3,))``. A force enters through the
    translational Jacobian of its application point (which carries the lever arm); a couple is a
    free vector and enters through the rotational Jacobian of the body. The rotational Jacobian
    is evaluated only for a nonzero couple.

    Two configurations play distinct roles:

    - ``qpos_eval`` (defaults to ``qpos_cur``) is where the load is evaluated: contact points
      and Jacobians. The solver passes the configuration solved at the previous frame, so the
      load acts on the actual state of the robot.
    - ``qpos_cur`` is the anchor: the yield ``dq_u`` is applied from it and the rotation is
      measured from it. The solver passes the reference configuration, so the result is a
      displacement from the reference, like the spring error of the admittance.

    Returns an ``(n_contacts, 3)`` array of world-frame rotation vectors, row ``i`` for the body
    of contact ``i``. Work is done on ``data_scratch``; ``jacp_buf`` and ``jacr_buf`` are
    ``(3, nv)`` buffers.
    """
    n = len(contacts)
    out = np.zeros((n, 3), dtype=np.float64)
    if n == 0:
        return out
    # ---- Pass 1 (LOAD @ qpos_eval): contact points + Jacobians → τ_u ----
    data_scratch.qpos[:] = qpos_cur if qpos_eval is None else qpos_eval
    mujoco.mj_kinematics(model, data_scratch)
    mujoco.mj_comPos(model, data_scratch)  # populate cdof for mj_jac
    tau_u = np.zeros(len(chain_dof_idx), dtype=np.float64)
    for contact in contacts:
        bid = int(contact[0])
        p_app_link, F_world = contact[1], contact[2]
        c_world = contact[3] if len(contact) > 3 else None
        has_c = c_world is not None and float(
            np.abs(np.asarray(c_world, dtype=np.float64)).max()
        ) > 0.0
        link_quat = data_scratch.xquat[bid].copy()
        # Contact point in world at the eval config: origin + R(link_quat) · p_app_link.
        p_app_world = np.zeros(3, dtype=np.float64)
        mujoco.mju_rotVecQuat(
            p_app_world, np.asarray(p_app_link, dtype=np.float64).reshape(3), link_quat
        )
        p_app_world += data_scratch.xpos[bid]
        # The rotational Jacobian is filled only when a free couple is present.
        _jacr = None
        if has_c:
            _jacr = jacr_buf if jacr_buf is not None else np.zeros((3, int(model.nv)), dtype=np.float64)
        mujoco.mj_jac(model, data_scratch, jacp_buf, _jacr, p_app_world, bid)
        tau_u += jacp_buf[:, chain_dof_idx].T @ np.asarray(F_world, dtype=np.float64).reshape(3)
        if has_c:
            tau_u += _jacr[:, chain_dof_idx].T @ np.asarray(c_world, dtype=np.float64).reshape(3)
    # ---- Pass 2 (ANCHOR @ qpos_cur): apply yield Δq, exact FK, measure Δθ from anchor ----
    data_scratch.qpos[:] = qpos_cur
    mujoco.mj_kinematics(model, data_scratch)
    q_cur = np.zeros((n, 4), dtype=np.float64)
    for i, contact in enumerate(contacts):
        q_cur[i] = data_scratch.xquat[int(contact[0])].copy()
    dq_u = chain_kq_inv * tau_u
    data_scratch.qpos[chain_qpos_idx] += dq_u
    mujoco.mj_kinematics(model, data_scratch)
    for i, contact in enumerate(contacts):
        q_pert = data_scratch.xquat[int(contact[0])].copy()
        out[i] = _orientation_error_world(q_pert, q_cur[i])  # log(q_pert · q_cur⁻¹), world
    return out


def chain_rotation(
    model: mujoco.MjModel,
    data_scratch: mujoco.MjData,
    body_id: int,
    p_app_link: np.ndarray,
    F_world: np.ndarray,
    qpos_cur: np.ndarray,
    chain_dof_idx: np.ndarray,
    chain_qpos_idx: np.ndarray,
    chain_kq_inv: np.ndarray,
    jacp_buf: np.ndarray,
    qpos_eval: Optional[np.ndarray] = None,
    c_world: Optional[np.ndarray] = None,
    jacr_buf: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Chain filter for a single contact; returns a ``(3,)`` world-frame rotation vector."""
    contact = (
        (int(body_id), p_app_link, F_world)
        if c_world is None
        else (int(body_id), p_app_link, F_world, c_world)
    )
    return chain_rotations(
        model, data_scratch,
        (contact,), qpos_cur,
        chain_dof_idx, chain_qpos_idx, chain_kq_inv, jacp_buf,
        qpos_eval=qpos_eval,
        jacr_buf=jacr_buf,
    )[0]
