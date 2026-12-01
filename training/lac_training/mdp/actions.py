"""Joint position action with a randomized control delay.

The joint-position target that reaches the PD controller is the policy output from a few
control steps ago. The delay is an integer number of control steps drawn uniformly from
``[min_delay, max_delay]`` for each environment at every episode reset and held for the whole
episode, which models a fixed but unknown latency of the real system.

Only the PD target is delayed. Everything that faces the policy keeps seeing the undelayed
output: the action manager stores ``action`` / ``prev_action`` before this term runs, so the
previous-action observation, the action-rate rewards and the PPO rollout buffer all use the
true policy output.
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class DelayedJointPositionAction(JointPositionAction):
    """Joint position action with a per-environment, per-episode random control-step delay."""

    cfg: "DelayedJointPositionActionCfg"

    def __init__(self, cfg: "DelayedJointPositionActionCfg", env: "ManagerBasedEnv"):
        super().__init__(cfg, env)

        assert 0 <= cfg.min_delay <= cfg.max_delay, (
            f"Invalid control-delay range: min_delay={cfg.min_delay}, max_delay={cfg.max_delay}"
        )
        self._min_delay = int(cfg.min_delay)
        self._max_delay = int(cfg.max_delay)

        # Queue of raw actions: index 0 is the current one, larger indices are older.
        self._action_queue = torch.zeros(
            self.num_envs, self._max_delay + 1, self.action_dim, device=self.device
        )
        # Delay of each environment, redrawn on reset.
        self._delay_idx = torch.randint(
            self._min_delay, self._max_delay + 1, (self.num_envs,), device=self.device
        )
        self._env_arange = torch.arange(self.num_envs, device=self.device)

    def process_actions(self, actions: torch.Tensor):
        # Shift the queue by one step and store the current action at index 0.
        self._action_queue = torch.roll(self._action_queue, shifts=1, dims=1)
        self._action_queue[:, 0, :] = actions
        delayed = self._action_queue[self._env_arange, self._delay_idx]
        # The parent computes the PD target from the delayed action.
        super().process_actions(delayed)
        # Keep this term's raw-action buffer equal to the true policy output.
        self._raw_actions[:] = actions

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
            n = self.num_envs
        elif isinstance(env_ids, slice):
            n = self.num_envs
        elif torch.is_tensor(env_ids):
            n = env_ids.numel()
        else:
            n = len(env_ids)
        self._action_queue[env_ids] = 0.0
        self._delay_idx[env_ids] = torch.randint(
            self._min_delay, self._max_delay + 1, (n,), device=self.device
        )


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    """Configuration of :class:`DelayedJointPositionAction`."""

    class_type: type = DelayedJointPositionAction

    min_delay: int = 0
    """Minimum delay in control steps. 0 means no delay."""

    max_delay: int = MISSING
    """Maximum delay in control steps. 1 is 20 ms at a 50 Hz control rate."""
