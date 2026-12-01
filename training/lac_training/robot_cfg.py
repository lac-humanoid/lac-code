# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Derived from the Unitree robot configurations of Isaac Lab.

"""Isaac Lab articulation of a robot, built from its specification in ``lac_robots``, and the
pelvis-to-torso joint chain of its model (for the torso-orientation reward)."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from lac_robots import RobotSpec

from .paths import model_path


def _actuator(robot: RobotSpec, joint_names: tuple[str, ...]) -> ImplicitActuatorCfg:
    joints = [robot.joint(n) for n in joint_names]
    return ImplicitActuatorCfg(
        joint_names_expr=[j.name for j in joints],
        effort_limit_sim={j.name: j.motor.effort_limit for j in joints},
        velocity_limit_sim={j.name: j.motor.velocity_limit for j in joints},
        stiffness={j.name: j.motor.stiffness for j in joints},
        damping={j.name: j.motor.damping for j in joints},
        armature={j.name: j.motor.sim_armature for j in joints},
    )


def make_robot_cfg(robot: RobotSpec) -> ArticulationCfg:
    """Articulation loaded from the robot's URDF, with implicit PD actuators.

    Stiffness, damping, armature and limits of every joint come from the robot specification
    (the training values, not the rounded deployment gains). The joints are split into four
    actuator groups: hips and knees, ankles, waist, arms.
    """
    if robot.init_base_height is None:
        raise ValueError(f"{robot.name}: init_base_height is not recorded in the robot specification")
    ankles = set(robot.ankle_joints)
    legs = tuple(n for n in robot.leg_joint_names if n not in ankles)
    feet = tuple(n for n in robot.leg_joint_names if n in ankles)
    return ArticulationCfg(
        spawn=sim_utils.UrdfFileCfg(
            asset_path=model_path(robot.urdf),
            fix_base=False,
            activate_contact_sensors=True,
            replace_cylinders_with_capsules=True,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, robot.init_base_height),
            joint_pos={j.name: j.default_pos for j in robot.joints},
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.9,
        actuators={
            "legs": _actuator(robot, legs),
            "feet": _actuator(robot, feet),
            "waist": _actuator(robot, robot.waist_joint_names),
            "arms": _actuator(robot, robot.arm_joint_names),
        },
    )


def _quat_mul(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _quat_from_urdf_rpy(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Quaternion (w, x, y, z) of a URDF origin rotation, R = Rz(yaw) Ry(pitch) Rx(roll)."""
    qx = (math.cos(roll / 2), math.sin(roll / 2), 0.0, 0.0)
    qy = (math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0)
    qz = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    return _quat_mul(_quat_mul(qz, qy), qx)


def waist_tilt_chain(robot: RobotSpec) -> tuple[tuple[int, tuple[float, float, float], tuple[float, ...]], ...] | None:
    """The joints between the pelvis and the torso link, read from the robot's URDF.

    One entry per joint, pelvis side first: ``(column, axis, origin)`` with ``column`` the index of
    the joint in ``robot.waist_joint_names`` (-1 for a fixed joint), ``axis`` the unit rotation
    axis in the joint frame and ``origin`` the rotation (w, x, y, z) of the joint frame in its
    parent link. The torso orientation in the pelvis frame for waist joint positions ``q`` is the
    product over the entries of ``origin * rotation(axis, q[column])``.

    Returns None when no waist pose can tilt the torso on an upright pelvis (every axis vertical,
    every origin rotation a pure yaw), as for a waist with a yaw joint only.
    """
    root = ET.parse(model_path(robot.urdf)).getroot()
    joint_of_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    waist = list(robot.waist_joint_names)
    chain = []
    link = robot.torso_link
    while link != robot.pelvis_link:
        if link not in joint_of_child:
            raise ValueError(f"{robot.name}: no joint chain from {robot.pelvis_link!r} to {robot.torso_link!r} in {robot.urdf}")
        j = joint_of_child[link]
        name, jtype = j.get("name"), j.get("type")
        origin = j.find("origin")
        rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
        q_origin = _quat_from_urdf_rpy(*rpy)
        if jtype == "fixed":
            chain.append((-1, (0.0, 0.0, 1.0), q_origin))
        elif jtype in ("revolute", "continuous"):
            if name not in waist:
                raise ValueError(f"{robot.name}: joint {name!r} between pelvis and torso is not a waist joint")
            axis_el = j.find("axis")
            axis = [float(v) for v in axis_el.get("xyz").split()] if axis_el is not None else [1.0, 0.0, 0.0]
            norm = math.sqrt(sum(a * a for a in axis))
            chain.append((waist.index(name), tuple(a / norm for a in axis), q_origin))
        else:
            raise ValueError(f"{robot.name}: unsupported joint type {jtype!r} of {name!r} between pelvis and torso")
        link = j.find("parent").get("link")
    chain.reverse()

    def vertical(axis: tuple[float, float, float]) -> bool:
        return abs(axis[0]) < 1e-9 and abs(axis[1]) < 1e-9

    def pure_yaw(q: tuple[float, ...]) -> bool:
        return abs(q[1]) < 1e-12 and abs(q[2]) < 1e-12

    if all(vertical(axis) and pure_yaw(q_origin) for _, axis, q_origin in chain):
        return None
    return tuple(chain)
