"""Robot specifications shared by the LAC packages.

    from lac_robots import get_robot
    robot = get_robot("g1_29dof")
    robot.joint_names, robot.action_scale, robot.force_point_links, ...
"""

from __future__ import annotations

from .g1_23dof import G1_23DOF
from .g1_29dof import G1_29DOF
from .spec import (
    ACTION_SCALE_FACTOR,
    DAMPING_RATIO,
    JOINT_GROUPS,
    NATURAL_FREQ,
    NUM_STIFFNESS_CMD,
    STIFFNESS_GROUPS,
    ForcePoint,
    Joint,
    Motor,
    RobotSpec,
)

_ROBOTS = {spec.name: spec for spec in (G1_23DOF, G1_29DOF)}
ROBOT_NAMES = tuple(_ROBOTS)


def get_robot(name: str) -> RobotSpec:
    """Return the specification of ``name`` (one of ``ROBOT_NAMES``)."""
    try:
        return _ROBOTS[name]
    except KeyError:
        raise KeyError(f"unknown robot {name!r}; available: {', '.join(ROBOT_NAMES)}") from None


__all__ = [
    "ACTION_SCALE_FACTOR",
    "DAMPING_RATIO",
    "JOINT_GROUPS",
    "NATURAL_FREQ",
    "NUM_STIFFNESS_CMD",
    "ROBOT_NAMES",
    "STIFFNESS_GROUPS",
    "ForcePoint",
    "Joint",
    "Motor",
    "RobotSpec",
    "get_robot",
]
