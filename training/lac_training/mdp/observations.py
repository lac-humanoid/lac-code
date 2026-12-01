"""Observation terms of the LAC task.

The terms read the two command terms of the environment: the dataset command
(:class:`~lac_training.mdp.commands.DatasetCommand`), which plays back a dataset trajectory,
and the arm-reference command, which provides the reference arm pose of the same trajectory.

Naming used throughout: ``cmd_*`` / "reference" is the motion the user commands, ``sol_*`` /
"compliant" is the response to the external load that the data generator solved for. The
privileged observations carry the difference between the two, which is the part the policy
cannot read from its own observations.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def command_lin_vel(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Commanded planar base velocity (x, y) in the base frame. (N, 2)"""
    return env.command_manager.get_term(command_name).velocity_command[:, 0:2]


def command_ang_vel(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Commanded yaw rate. (N, 1)"""
    return env.command_manager.get_term(command_name).velocity_command[:, 2:3]


def command_waist(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Reference waist joint positions. (N, number of waist joints)"""
    return env.command_manager.get_term(command_name).waist_command


def command_base_height(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Commanded base height. (N, 1)"""
    return env.command_manager.get_term(command_name).height_command


def arm_reference(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Reference arm joint positions, left arm then right arm. (N, number of arm joints)"""
    return env.command_manager.get_command(command_name)


def stiffness_command(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Natural logarithm of the commanded stiffness. (N, 5)

    Layout: linear stiffness of the left arm, right arm and torso, then angular stiffness of
    the left and right hand. The torso has no angular channel.
    """
    term = env.command_manager.get_term(command_name)
    s5 = term.stiffness_per_group[:, :5]
    return torch.log(s5.clamp_min(1e-6))


def walk_mode(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Stand / walk label of the current target velocity: 0 = stand, 1 = walk. (N, 1)"""
    return env.command_manager.get_term(command_name).walk_mode.unsqueeze(-1)


def external_wrench(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """External force and couple on every force point, in the yaw-aligned base frame.

    Returns ``cat(forces, couples)``, each flattened point by point. (N, 6 * number of force points)
    """
    term = env.command_manager.get_term(command_name)
    F = term.force_per_point
    tau = term.torque_per_point
    N = F.shape[0]
    return torch.cat([F.reshape(N, -1), tau.reshape(N, -1)], dim=-1)


def compliant_base_velocity(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Base velocity the robot should add to the commanded one to yield to the load: (vx, vy, yaw rate). (N, 3)"""
    term = env.command_manager.get_term(command_name)
    return torch.stack([term.sol_vx, term.sol_vy, term.sol_yaw], dim=-1)


def compliant_height_offset(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Compliant base height minus commanded base height. (N, 1)"""
    term = env.command_manager.get_term(command_name)
    cmd_base_height = term.height_command[:, 0]
    return (term.sol_height - cmd_base_height).unsqueeze(-1)


def compliant_waist_offset(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Compliant waist joint positions minus the reference ones. (N, number of waist joints)"""
    term = env.command_manager.get_term(command_name)
    return term.sol_waist_joints - term.waist_command


def compliant_arm_offset(env: ManagerBasedRLEnv, command_name: str, arm_command_name: str) -> torch.Tensor:
    """Compliant arm joint positions minus the reference ones. (N, number of arm joints)"""
    term = env.command_manager.get_term(command_name)
    ref = env.command_manager.get_command(arm_command_name)
    sol = term.sol_arm_joints
    assert sol.shape[-1] == ref.shape[-1], (
        f"arm joint count mismatch: compliant {tuple(sol.shape)} vs reference {tuple(ref.shape)}"
    )
    return sol - ref
