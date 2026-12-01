"""Left-right mirror symmetry of observations and actions.

The robot is symmetric about its sagittal plane (the x-z plane of the base frame). Mirroring a
state swaps the left and right limbs and flips the sign of some components. PPO uses the
mirrored copy of every mini-batch as extra data for the critic, the encoder and the
adaptation module, and penalizes the actor when its output for the mirrored observation is not
the mirror of its output (see :mod:`lac_training.rl.ppo`). The environment itself is never
mirrored.

Sign rules under the mirror:

* vectors in the base frame (velocity, gravity, force): ``y`` flips;
* pseudo-vectors (angular velocity, torque / couple): ``x`` and ``z`` flip;
* joints: left and right are swapped; roll and yaw joints flip sign, pitch joints do not
  (the table comes from the robot specification, ``RobotSpec.mirror_pairs``);
* a quaternion ``(w, x, y, z)``: ``x`` and ``z`` flip.

Every transform is a permutation followed by a sign per element, built here for one
observation frame of one term and then tiled over the history and concatenated over the
terms of a group, in the term-major layout Isaac Lab uses (see :mod:`lac_training.rl.history`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

from lac_robots import RobotSpec


class SymmetryTransform(nn.Module):
    """``y[..., i] = signs[i] * x[..., perm[i]]`` on the last dimension."""

    perm: torch.Tensor
    signs: torch.Tensor

    def __init__(self, perm, signs):
        super().__init__()
        if not len(perm) == len(signs) > 0:
            raise ValueError(f"perm and signs must have the same nonzero length, got {len(perm)} and {len(signs)}")
        self.register_buffer("perm", torch.as_tensor(perm, dtype=torch.long))
        self.register_buffer("signs", torch.as_tensor(signs, dtype=torch.float32))

    def forward(self, x: torch.Tensor, sign: bool = True) -> torch.Tensor:
        """Mirror ``x``. With ``sign=False`` only the permutation is applied (for magnitudes such as a std)."""
        if sign:
            return x[..., self.perm] * self.signs
        return x[..., self.perm]

    def repeat(self, n: int) -> "SymmetryTransform":
        """The transform of ``n`` consecutive copies of the vector (history frames of one term)."""
        return SymmetryTransform.cat([self] * n)

    @staticmethod
    def cat(transforms) -> "SymmetryTransform":
        """The transform of the concatenation of the vectors the given transforms act on."""
        perm_parts: list[torch.Tensor] = []
        signs_parts: list[torch.Tensor] = []
        offset = 0
        for t in transforms:
            if not isinstance(t, SymmetryTransform):
                raise TypeError(f"expected SymmetryTransform, got {type(t)}")
            perm_parts.append(t.perm + offset)
            signs_parts.append(t.signs)
            offset += t.perm.shape[0]
        return SymmetryTransform(torch.cat(perm_parts), torch.cat(signs_parts))


# ---------------------------------------------------------------------------
# Elementary transforms
# ---------------------------------------------------------------------------


def joint_transform(joint_names: list[str], mirror_pairs: dict[str, tuple[str, float]]) -> SymmetryTransform:
    """Mirror of a vector with one entry per joint, in the order of ``joint_names``.

    ``joint_names`` must contain the mirror partner of each of its joints.
    """
    n = len(joint_names)
    perm = [0] * n
    signs = [0.0] * n
    name_to_idx = {name: i for i, name in enumerate(joint_names)}
    for i, name in enumerate(joint_names):
        if name not in mirror_pairs:
            raise KeyError(f"joint {name!r} is not in the mirror table of the robot")
        mirror_name, sign = mirror_pairs[name]
        if mirror_name not in name_to_idx:
            raise ValueError(f"the mirror partner {mirror_name!r} of joint {name!r} is not in the joint list")
        perm[i] = name_to_idx[mirror_name]
        signs[i] = sign
    return SymmetryTransform(perm, signs)


def vector_transform(pseudo: bool = False) -> SymmetryTransform:
    """Mirror of a 3-D vector (``pseudo=False``) or pseudo-vector (``pseudo=True``) in the base frame."""
    signs = [-1.0, +1.0, -1.0] if pseudo else [+1.0, -1.0, +1.0]
    return SymmetryTransform(perm=[0, 1, 2], signs=signs)


def scalar_transform(sign: float = +1.0, dim: int = 1) -> SymmetryTransform:
    """``dim`` entries that keep their place and are multiplied by ``sign``."""
    return SymmetryTransform(perm=list(range(dim)), signs=[sign] * dim)


def signs_transform(signs: list[float]) -> SymmetryTransform:
    """Entries that keep their place, each with its own sign."""
    return SymmetryTransform(perm=list(range(len(signs))), signs=list(signs))


def quat_transform() -> SymmetryTransform:
    """Mirror of a quaternion ``(w, x, y, z)``."""
    return SymmetryTransform(perm=[0, 1, 2, 3], signs=[+1.0, -1.0, +1.0, -1.0])


def force_points_transform(mirror_index: tuple[int, ...], pseudo: bool) -> SymmetryTransform:
    """Mirror of one 3-D vector per force point, flattened point by point.

    The vector of each point moves to its mirror point; forces mirror as vectors
    (``pseudo=False``), couples as pseudo-vectors (``pseudo=True``).
    """
    perm = []
    signs = []
    for slot_dst in range(len(mirror_index)):
        slot_src = mirror_index[slot_dst]
        for axis in range(3):
            perm.append(slot_src * 3 + axis)
            if pseudo:
                signs.append(-1.0 if axis != 1 else 1.0)
            else:
                signs.append(-1.0 if axis == 1 else 1.0)
    return SymmetryTransform(perm, signs)


def stiffness_transform() -> SymmetryTransform:
    """Mirror of the stiffness command: (linear left arm, right arm, torso, angular left hand, right hand)."""
    return SymmetryTransform(perm=[1, 0, 2, 4, 3], signs=[1.0] * 5)


# ---------------------------------------------------------------------------
# Observation terms
# ---------------------------------------------------------------------------


@dataclass
class SymmetryContext:
    """What the per-term builders need to know about the robot and the environment."""

    robot: RobotSpec
    sim_joint_names: list[str]
    """Joint order of the simulator (joint position / velocity observations)."""
    action_joint_names: list[str]
    """Joint order of the actions (policy order)."""


def _arm_joints(ctx: SymmetryContext) -> SymmetryTransform:
    return joint_transform(list(ctx.robot.arm_joint_names), ctx.robot.mirror_pairs)


def _waist_joints(ctx: SymmetryContext) -> SymmetryTransform:
    return signs_transform([ctx.robot.joint(n).mirror_sign for n in ctx.robot.waist_joint_names])


def _external_wrench(ctx: SymmetryContext) -> SymmetryTransform:
    mirror_index = ctx.robot.force_point_mirror_index
    return SymmetryTransform.cat(
        [force_points_transform(mirror_index, pseudo=False), force_points_transform(mirror_index, pseudo=True)]
    )


# Transform of ONE frame of each observation term, by term name.
TERM_BUILDERS: dict[str, Callable[[SymmetryContext], SymmetryTransform]] = {
    # policy / policy_hist groups
    "base_ang_vel": lambda ctx: vector_transform(pseudo=True),
    "projected_gravity": lambda ctx: vector_transform(pseudo=False),
    "command_lin_vel": lambda ctx: SymmetryTransform([0, 1], [+1.0, -1.0]),
    "command_ang_vel": lambda ctx: scalar_transform(sign=-1.0),
    "command_waist": _waist_joints,
    "command_base_height": lambda ctx: scalar_transform(sign=+1.0),
    "arm_reference": _arm_joints,
    "joint_pos": lambda ctx: joint_transform(ctx.sim_joint_names, ctx.robot.mirror_pairs),
    "joint_vel": lambda ctx: joint_transform(ctx.sim_joint_names, ctx.robot.mirror_pairs),
    "last_action": lambda ctx: joint_transform(ctx.action_joint_names, ctx.robot.mirror_pairs),
    "stiffness": lambda ctx: stiffness_transform(),
    # priv group
    "base_orientation": lambda ctx: quat_transform(),
    "base_lin_vel": lambda ctx: vector_transform(pseudo=False),
    "external_wrench": _external_wrench,
    "compliant_base_velocity": lambda ctx: SymmetryTransform(perm=[0, 1, 2], signs=[+1.0, -1.0, -1.0]),
    "compliant_height_offset": lambda ctx: scalar_transform(sign=+1.0),
    "compliant_arm_offset": _arm_joints,
    "compliant_waist_offset": _waist_joints,
    # priv_critic group
    "walk_mode": lambda ctx: scalar_transform(sign=+1.0),
}


def build_group_transform(
    term_specs: list[tuple[str, int]], history_length: int, ctx: SymmetryContext
) -> SymmetryTransform:
    """Transform of a whole observation group.

    Args:
        term_specs: ``(term name, per-frame size)`` of the terms, in declaration order.
        history_length: frames each term keeps. The group is term-major, so each term's
            transform is tiled over its frames first and the terms are concatenated after.
        ctx: robot and joint orders.
    """
    per_term: list[SymmetryTransform] = []
    for term_name, single_step_dim in term_specs:
        if term_name not in TERM_BUILDERS:
            raise KeyError(
                f"no symmetry transform defined for observation term {term_name!r}; add it to TERM_BUILDERS"
            )
        t = TERM_BUILDERS[term_name](ctx)
        if t.perm.shape[0] != single_step_dim:
            raise ValueError(
                f"symmetry transform of term {term_name!r} has {t.perm.shape[0]} entries, "
                f"the observation has {single_step_dim}"
            )
        if history_length > 1:
            t = t.repeat(history_length)
        per_term.append(t)
    return SymmetryTransform.cat(per_term)


def build_action_transform(ctx: SymmetryContext) -> SymmetryTransform:
    """Transform of the action vector."""
    return joint_transform(ctx.action_joint_names, ctx.robot.mirror_pairs)


def verify_involution(transform: SymmetryTransform, sample: torch.Tensor, name: str, atol: float = 1e-5) -> None:
    """Check that mirroring twice gives back the input and that ``perm`` is a permutation."""
    perm = transform.perm.tolist()
    n = len(perm)
    if sorted(perm) != list(range(n)):
        raise AssertionError(f"[{name}] perm is not a permutation of 0..{n - 1}")
    twice = transform(transform(sample))
    if not torch.allclose(twice, sample, atol=atol):
        max_diff = (twice - sample).abs().max().item()
        raise AssertionError(f"[{name}] mirroring twice does not give back the input (max difference {max_diff:.3e})")
