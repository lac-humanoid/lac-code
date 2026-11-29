"""Observation builder: ``policy`` (newest 10 frames) and ``policy_hist`` (64 frames).

The policy consumes 11 observation terms per frame. Their sizes depend on the robot
(``nj`` joints, ``nw`` waist joints, ``na`` arm joints, all from the robot specification):

  term                 size    G1 23-DoF   G1 29-DoF
  base_ang_vel           3         3           3
  projected_gravity      3         3           3
  command_lin_vel        2         2           2
  command_ang_vel        1         1           1
  command_waist         nw         1 (yaw)     3 (yaw, roll, pitch)
  command_base_height    1         1           1
  ref_upper_dof_pos     na        10          14    arm reference, robot.arm_joint_names order
  joint_pos_rel         nj        23          29    ISAAC order, relative to the default pose
  joint_vel_rel         nj        23          29    ISAAC order
  last_action           nj        23          29    POLICY order (raw policy output)
  stiffness              5         5           5    log of [K_lin_la, K_lin_ra, K_lin_to, K_ang_la, K_ang_ra]
  frame                           95         119

Two groups are emitted every step:

  * ``policy`` = newest 10 frames, term-major oldest-first (950-d / 1190-d).
  * ``policy_hist`` = dense 64-deep CONTIGUOUS window @ 50 Hz (1.28 s), the student adapter's
    input, same term-major layout (6080-d / 7616-d).

Two easy mistakes this module guards against:

  * stiffness is log-transformed for BOTH groups; a checkpoint fed raw (non-log) stiffness is
    train/deploy mismatched.
  * per-term CircularBuffer semantics: the first push after a reset fills all 64 slots.

Term-major layout of ``policy_hist`` (64 contiguous frames): term ``k`` occupies
``64 * size_k`` consecutive entries, oldest frame first; terms follow the table order.
The ``policy`` group uses the same order with the newest 10 frames.
"""

from __future__ import annotations

import torch

from .robot import num_stiffness_cmd

POLICY_HISTORY_LENGTH = 10          # actor policy group
POLICY_HIST_RAW_LEN = 64            # long-history depth
POLICY_HIST_STRIDE = 1              # contiguous, no subsample
POLICY_HIST_SEL_LEN = POLICY_HIST_RAW_LEN // POLICY_HIST_STRIDE  # = 64 (adapt_seq_len)

# Term declaration order — MUST match the training environment's policy observation groups.
TERM_ORDER: tuple[str, ...] = (
    "base_ang_vel",
    "projected_gravity",
    "command_lin_vel",
    "command_ang_vel",
    "command_waist",
    "command_base_height",
    "ref_upper_dof_pos",
    "joint_pos_rel",
    "joint_vel_rel",
    "last_action",
    "stiffness",
)


def term_dims(robot) -> dict[str, int]:
    """Per-frame size of every policy term for ``robot``."""
    nj = robot.num_joints
    dims = {
        "base_ang_vel": 3,
        "projected_gravity": 3,
        "command_lin_vel": 2,
        "command_ang_vel": 1,
        "command_waist": robot.num_waist_cmd,
        "command_base_height": 1,
        "ref_upper_dof_pos": robot.num_arm_ref,
        "joint_pos_rel": nj,
        "joint_vel_rel": nj,
        "last_action": nj,
        "stiffness": num_stiffness_cmd(),
    }
    frame = sum(dims.values())
    if frame != robot.policy_frame_dim:
        raise ValueError(
            f"{robot.name}: observation terms sum to {frame}, robot spec says {robot.policy_frame_dim}"
        )
    return dims


def frame_dims(robot) -> tuple[int, ...]:
    """Per-frame term sizes in TERM_ORDER (what ``deinterleave_history`` needs)."""
    dims = term_dims(robot)
    return tuple(dims[n] for n in TERM_ORDER)


class ObsLayout:
    """Offsets of every term in the flat ``policy`` and ``policy_hist`` vectors."""

    def __init__(self, robot, policy_history_length: int = POLICY_HISTORY_LENGTH,
                 hist_len: int = POLICY_HIST_SEL_LEN):
        self.term_dim = term_dims(robot)
        self.frame_dim = sum(self.term_dim.values())
        self.policy_history_length = int(policy_history_length)
        self.hist_len = int(hist_len)
        self.segment = self._offsets(self.policy_history_length)
        self.hist_segment = self._offsets(self.hist_len)
        self.policy_dim = self.frame_dim * self.policy_history_length
        self.hist_dim = self.frame_dim * self.hist_len

    def _offsets(self, frames: int) -> dict[str, tuple[int, int]]:
        out, off = {}, 0
        for name in TERM_ORDER:
            size = self.term_dim[name] * frames
            out[name] = (off, off + size)
            off += size
        return out

    def newest_slice(self, term_name: str) -> tuple[int, int]:
        """(start, end) in the flat policy obs holding the NEWEST frame of a term."""
        _, seg_end = self.segment[term_name]
        return (seg_end - self.term_dim[term_name], seg_end)


class ObsBuilder:
    """Single 64-deep per-term history -> (policy, policy_hist).

    ``build_and_push`` takes RAW (linear-scale) stiffness and applies ``log`` internally, so
    the inference node keeps passing the same raw stiffness command it always has.
    """

    def __init__(
        self,
        robot,
        device: str | torch.device = "cuda:0",
        default_joint_pos_isaac: torch.Tensor | None = None,  # (nj,) ISAAC order; None = robot default pose
        raw_len: int = POLICY_HIST_RAW_LEN,
        policy_history_length: int = POLICY_HISTORY_LENGTH,
        stride: int = POLICY_HIST_STRIDE,
    ):
        self.device = torch.device(device)
        self.raw_len = int(raw_len)
        self.H_policy = int(policy_history_length)
        self.stride = int(stride)
        assert self.raw_len % self.stride == 0
        self.sel_len = self.raw_len // self.stride  # 64
        self.layout = ObsLayout(robot, self.H_policy, self.sel_len)
        self.term_dim = self.layout.term_dim
        self.num_joints = robot.num_joints
        if default_joint_pos_isaac is None:
            default_joint_pos_isaac = torch.tensor(robot.default_joint_pos_isaac, dtype=torch.float32)
        self.default_joint_pos_isaac = default_joint_pos_isaac.to(self.device).reshape(self.num_joints)
        # Per-term buffer: dict[name -> (raw_len, term_dim) tensor or None until first push].
        self._buffers: dict[str, torch.Tensor | None] = {n: None for n in TERM_ORDER}

    def reset(self) -> None:
        """Clear buffers; next push fills all raw_len slots with the current value."""
        for n in self._buffers:
            self._buffers[n] = None

    def _push_term(self, name: str, value: torch.Tensor) -> None:
        expected_dim = self.term_dim[name]
        assert value.shape == (expected_dim,), \
            f"term {name} expected ({expected_dim},), got {tuple(value.shape)}"
        value = value.to(self.device)
        if self._buffers[name] is None:
            # First push: replicate current across all raw_len slots (IsaacLab CircularBuffer).
            self._buffers[name] = value.unsqueeze(0).repeat(self.raw_len, 1).contiguous()
        else:
            # Roll: drop oldest [0], append newest at the back.
            self._buffers[name] = torch.cat(
                [self._buffers[name][1:], value.unsqueeze(0)], dim=0
            ).contiguous()

    def build_and_push(
        self,
        *,
        base_ang_vel: torch.Tensor,         # (3,)
        projected_gravity: torch.Tensor,    # (3,)
        cmd_lin_vel: torch.Tensor,          # (2,)
        cmd_ang_vel_yaw: torch.Tensor,      # (1,)
        cmd_waist: torch.Tensor,            # (nw,) robot.waist_joint_names order
        cmd_base_height: torch.Tensor,      # (1,)
        ref_arm_joints: torch.Tensor,       # (na,) robot.arm_joint_names order
        dof_pos: torch.Tensor,              # (nj,) ISAAC order
        dof_vel: torch.Tensor,              # (nj,) ISAAC order
        last_action: torch.Tensor,          # (nj,) POLICY order
        stiffness: torch.Tensor,            # (5,) RAW [K_lin_la, K_lin_ra, K_lin_to, K_ang_la, K_ang_ra]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Push every term; return (policy (1, 10*frame), policy_hist (1, 64*frame))."""
        nj = self.num_joints
        joint_pos_rel = dof_pos.to(self.device).reshape(nj) - self.default_joint_pos_isaac
        joint_vel_rel = dof_vel.to(self.device).reshape(nj)
        # log-transform stiffness, matching the training-time observation term.
        stiffness_log = torch.log(stiffness.to(self.device).reshape(self.term_dim["stiffness"]).clamp_min(1e-6))

        terms = {
            "base_ang_vel": base_ang_vel.reshape(3),
            "projected_gravity": projected_gravity.reshape(3),
            "command_lin_vel": cmd_lin_vel.reshape(2),
            "command_ang_vel": cmd_ang_vel_yaw.reshape(1),
            "command_waist": cmd_waist.reshape(self.term_dim["command_waist"]),
            "command_base_height": cmd_base_height.reshape(1),
            "ref_upper_dof_pos": ref_arm_joints.reshape(self.term_dim["ref_upper_dof_pos"]),
            "joint_pos_rel": joint_pos_rel,
            "joint_vel_rel": joint_vel_rel,
            "last_action": last_action.reshape(nj),
            "stiffness": stiffness_log,
        }
        for name in TERM_ORDER:
            self._push_term(name, terms[name])

        def _emit(name, count, subsample):
            buf = self._buffers[name]
            if subsample:  # policy_hist: stride-1 {0::1} = full 64-deep buffer, newest aligned
                return buf[self.stride - 1::self.stride].reshape(-1)
            return buf[-count:].reshape(-1)  # policy: newest `count` frames, oldest-first

        # policy: newest H_policy frames, term-major oldest-first.
        policy_obs = torch.cat(
            [_emit(name, self.H_policy, subsample=False) for name in TERM_ORDER]
        ).unsqueeze(0)  # (1, 10*frame)

        # policy_hist: contiguous 64-deep window, term-major — matches the runner's stride=1
        # no-op passthrough before act_inference.
        policy_hist = torch.cat(
            [_emit(name, self.sel_len, subsample=True) for name in TERM_ORDER]
        ).unsqueeze(0)  # (1, 64*frame)

        return policy_obs, policy_hist

    # ---- Debug accessors ----

    def newest_term(self, name: str) -> torch.Tensor | None:
        buf = self._buffers[name]
        return None if buf is None else buf[-1].clone()

    def buffer_view(self, name: str) -> torch.Tensor | None:
        buf = self._buffers[name]
        return None if buf is None else buf.clone()
