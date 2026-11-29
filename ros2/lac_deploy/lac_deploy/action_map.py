"""Action -> joint target translation + SDK packing for LAC.

The policy outputs one action per joint in POLICY order (``robot.joint_names``). To turn
that into a low-level joint position command:

  1. q_target = action * robot.action_scale + robot.default_joint_pos
     (per-joint affine in POLICY order — matches
     ``JointPositionActionCfg(use_default_offset=True, preserve_order=True)``).

  2. Pack into the SDK 35-slot ``MotorCmd`` array using ``robot.sdk_index``.
     Slots with no joint behind them (``lac_deploy.robot.inactive_sdk_slots``: on the 23-DoF G1
     the waist roll/pitch and wrist pitch/yaw slots and 27..34; on the 29-DoF G1
     29..34) stay at whatever the caller initialized them to — typically 0 with kp=kd=0.

This module is **stateless** — no buffers, no torch device. Callers (inference
node) own state and devices.
"""

from __future__ import annotations

import torch


def make_scale_offset_tensors(robot, device: str | torch.device = "cuda:0"):
    """Build (scale, offset) tensors of shape (num_joints,) on the given device.

    Cached creation is the caller's responsibility — typically build once in
    the inference node ``__init__`` and reuse every step.
    """
    scale = torch.tensor(robot.action_scale, dtype=torch.float32, device=device)
    offset = torch.tensor(robot.default_joint_pos, dtype=torch.float32, device=device)
    return scale, offset


def action_to_q_target(
    action: torch.Tensor,
    scale: torch.Tensor,
    default_joint_pos: torch.Tensor,
) -> torch.Tensor:
    """q_target = action * scale + default (all in POLICY order).

    Args:
      action: (nj,) or (1, nj) raw policy output.
      scale: (nj,) per-joint scale tensor.
      default_joint_pos: (nj,) per-joint offset tensor.

    Returns:
      q_target: same shape as ``action``, in POLICY order.
    """
    assert action.shape[-1] == scale.shape[-1], f"action last-dim {action.shape[-1]} != {scale.shape[-1]}"
    return action * scale + default_joint_pos


def pack_q_target_to_sdk(q_target: torch.Tensor, sdk_index) -> dict[int, float]:
    """Return ``{sdk_slot: q_value}`` for the live SDK slots.

    Args:
      q_target: (nj,) tensor in POLICY order. CPU or GPU, will be materialized to python floats.
      sdk_index: ``robot.sdk_index`` — the SDK slot of every joint, POLICY order.

    Returns:
      Mapping from SDK slot index to scalar q. Slots without a joint are NOT in the dict —
      the caller (e.g. ``relay`` / ``inference``) is responsible for leaving those at zero
      (kp=kd=0 is set elsewhere).
    """
    assert q_target.shape == (len(sdk_index),), f"expected ({len(sdk_index)},), got {tuple(q_target.shape)}"
    q_cpu = q_target.detach().cpu()
    return {sdk: float(q_cpu[i]) for i, sdk in enumerate(sdk_index)}


def apply_q_target_to_motor_cmd(motor_cmd_array, q_target: torch.Tensor, sdk_index) -> None:
    """Mutate a 35-element ``motor_cmd`` array in place with q_target values.

    Args:
      motor_cmd_array: a ``LowCmd.motor_cmd`` field (length 35) where each
        element has a ``.q`` attribute. Mutated in place.
      q_target: (nj,) tensor in POLICY order.
      sdk_index: ``robot.sdk_index``.

    Only writes the SDK slots that have a joint; the caller is expected to have set
    kp=kd=0 on the untouched slots.
    """
    packed = pack_q_target_to_sdk(q_target, sdk_index)
    for sdk_slot, q in packed.items():
        motor_cmd_array[sdk_slot].q = q
