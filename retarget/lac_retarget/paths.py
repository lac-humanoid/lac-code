"""Locations of holosoma and of the LAC robot models."""

from __future__ import annotations

import os
from pathlib import Path


def holosoma_dir() -> Path:
    """The ``holosoma_retargeting`` package directory (holds ``models/``, ``examples/``, ...).

    holosoma's scripts resolve model paths relative to this directory, so the drivers here
    run with it as the working directory.
    """
    import holosoma_retargeting

    return Path(holosoma_retargeting.__file__).resolve().parent


def robot_models_dir() -> Path:
    """``robots/models`` of the LAC repository."""
    if os.environ.get("LAC_ROOT"):
        d = Path(os.environ["LAC_ROOT"]) / "robots" / "models"
        if d.is_dir():
            return d
    import lac_robots

    return Path(lac_robots.__file__).resolve().parent.parent / "models"


def retarget_robot_urdf(robot) -> str:
    """URDF path (relative to ``holosoma_dir()``) holosoma uses for ``robot.retarget_type``."""
    from holosoma_retargeting.config_types.robot import RobotConfig

    return RobotConfig(robot_type=robot.retarget_type).ROBOT_URDF_FILE


def retarget_robot_xml(robot) -> str:
    """MJCF of the robot alone, relative to ``holosoma_dir()``."""
    return retarget_robot_urdf(robot).replace(".urdf", ".xml")


def scene_xml(robot, other: str, suffix: str = "") -> str:
    """Scene with the robot and ``other`` (an object, or the robot itself for two-person clips)."""
    tail = f"_{suffix}" if suffix else ""
    return retarget_robot_urdf(robot).replace(".urdf", f"_w_{other}{tail}.xml")
