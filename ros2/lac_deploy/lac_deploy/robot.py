"""Which robot the deployment nodes drive, and where its files are.

The robot is selected with the ``LAC_ROBOT`` environment variable (``g1_23dof`` by default,
or ``g1_29dof``). Joint tables, PD gains and interface sizes come from the ``lac_robots``
package (``robots/`` at the repository root); nothing robot-specific is written here.

Files, relative to the repository root (``LAC_ROOT``, default: the current directory):

  checkpoints/lac_<robot>.pt                  policy weights     (override: LAC_CHECKPOINT)
  config/policy_cfg_<robot>.yaml              network config     (override: LAC_POLICY_CFG)
  motions/lac_motion_library_<robot>.npz      upper-body poses   (override: LAC_MOTION_LIB)
"""

from __future__ import annotations

import os
import sys

DEFAULT_ROBOT = "g1_23dof"

# Length of the motor_cmd / motor_state arrays of the unitree_hg LowCmd / LowState messages.
NUM_LOWCMD_SLOTS = 35


def lac_root() -> str:
    """Repository root holding robots/, checkpoints/, config/ and motions/ (LAC_ROOT or cwd)."""
    return os.environ.get("LAC_ROOT", os.getcwd())


def robot_name() -> str:
    return os.environ.get("LAC_ROBOT", DEFAULT_ROBOT)


def _lac_robots():
    """Import ``lac_robots``; if it is not installed, use ``<LAC_ROOT>/robots``."""
    try:
        import lac_robots
    except ImportError:
        path = os.path.join(lac_root(), "robots")
        if not os.path.isfile(os.path.join(path, "lac_robots", "__init__.py")):
            raise ImportError(
                "cannot import lac_robots: install it with `pip install -e robots/` from the "
                "repository root, or run from the repository root (or set LAC_ROOT)"
            ) from None
        sys.path.insert(0, path)
        import lac_robots
    return lac_robots


def num_stiffness_cmd() -> int:
    """Size of the stiffness command (the same for every robot)."""
    return _lac_robots().NUM_STIFFNESS_CMD


def load_robot(robot=None):
    """Return the robot specification.

    ``robot`` may be a specification (returned unchanged), a robot name, or None for the robot
    selected by ``LAC_ROBOT``.
    """
    if robot is not None and not isinstance(robot, str):
        return robot
    return _lac_robots().get_robot(robot or robot_name())


def checkpoint_path(robot) -> str:
    return os.environ.get(
        "LAC_CHECKPOINT", os.path.join(lac_root(), "checkpoints", f"lac_{robot.name}.pt")
    )


def policy_cfg_path(robot) -> str:
    return os.environ.get(
        "LAC_POLICY_CFG", os.path.join(lac_root(), "config", f"policy_cfg_{robot.name}.yaml")
    )


def motion_library_path(robot) -> str:
    return os.environ.get(
        "LAC_MOTION_LIB", os.path.join(lac_root(), "motions", f"lac_motion_library_{robot.name}.npz")
    )


def inactive_sdk_slots(robot) -> list[int]:
    """LowCmd slots with no joint of this robot behind them; they are always commanded to zero."""
    active = set(robot.sdk_index)
    return [i for i in range(NUM_LOWCMD_SLOTS) if i not in active]
