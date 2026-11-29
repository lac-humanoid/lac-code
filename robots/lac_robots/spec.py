"""Robot specification for LAC: data structures, derived quantities and consistency checks.

Everything that changes with the robot model lives in one :class:`RobotSpec`. The other LAC
packages (retargeting, contact library, data generation, training, deployment) read joint
tables, actuator parameters and force-point lists from here instead of hard-coding them.

This package uses the Python standard library only, so it installs into each of the
different environments those packages run in. Values are plain floats, strings and tuples;
callers convert them to arrays of whatever type they need.

Conventions
-----------
* **Policy order** is the order of ``RobotSpec.joints``. Actions, datasets and reference
  poses use it. It is the Unitree SDK motor order with unused slots removed.
* **Isaac order** is the joint order Isaac Lab reports for the articulation. Joint position
  and velocity observations are built in this order; the previous-action observation stays in
  policy order. Both the training environment and the deployment code follow this.
* Index maps between orders are always derived from joint names. Do not hand-write index
  arrays elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

# PD gains follow a natural-frequency rule on the motor armature:
#   stiffness = armature * w^2,   damping = 2 * zeta * armature * w
NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # rad/s (10 Hz)
DAMPING_RATIO = 2.0
# One unit of policy output moves the joint target by 0.25 * effort_limit / stiffness.
ACTION_SCALE_FACTOR = 0.25

JOINT_GROUPS = ("left_leg", "right_leg", "waist", "left_arm", "right_arm")
# Stiffness is commanded per group of force points, not per point.
STIFFNESS_GROUPS = ("left_arm", "right_arm", "torso")
# Stiffness command: linear (left arm, right arm, torso) + angular (left hand, right hand).
NUM_STIFFNESS_CMD = 5

_MIRROR_GROUP = {
    "left_leg": "right_leg",
    "right_leg": "left_leg",
    "left_arm": "right_arm",
    "right_arm": "left_arm",
    "waist": "waist",
}


@dataclass(frozen=True)
class Motor:
    """Actuator of one joint: simulation parameters and deployment PD gains."""

    armature: float  # kg m^2, of a single motor
    effort_limit: float  # N m, of the joint
    velocity_limit: float  # rad/s
    deploy_kp: float  # PD stiffness commanded to the real/simulated motor at deployment
    deploy_kd: float
    count: float = 1.0  # 2.0 when two motors drive the joint in parallel

    @property
    def stiffness(self) -> float:
        """PD stiffness used in training (N m/rad)."""
        return self.count * (self.armature * NATURAL_FREQ**2)

    @property
    def damping(self) -> float:
        """PD damping used in training (N m s/rad)."""
        return self.count * (2.0 * DAMPING_RATIO * self.armature * NATURAL_FREQ)

    @property
    def sim_armature(self) -> float:
        """Armature of the joint in simulation."""
        return self.count * self.armature

    @property
    def action_scale(self) -> float:
        return ACTION_SCALE_FACTOR * self.effort_limit / self.stiffness


@dataclass(frozen=True)
class Joint:
    name: str
    group: str  # one of JOINT_GROUPS
    sdk_slot: int  # motor index in the Unitree low-level command / state arrays
    default_pos: float  # rad; action offset and zero of the joint-position observation
    motor: Motor
    mirror: str  # left/right mirror joint; the joint itself for waist joints
    mirror_sign: float  # +1 for pitch axes, -1 for roll and yaw axes


@dataclass(frozen=True)
class ForcePoint:
    """A link that can receive an external force (and, if ``angular``, a couple)."""

    name: str  # slot name used in contact libraries and datasets
    link: str  # body name in the robot model
    group: str  # one of STIFFNESS_GROUPS
    angular: bool  # whether the link has an angular (rotational compliance) channel


@dataclass(frozen=True)
class RobotSpec:
    name: str
    joints: tuple[Joint, ...]
    num_sdk_slots: int
    # Joint names in Isaac order, or None if not recorded yet. The training code asserts
    # this against the simulator when the environment is built.
    isaac_joint_names: Optional[tuple[str, ...]]
    force_points: tuple[ForcePoint, ...]
    hand_links: tuple[str, str]  # (left, right)
    foot_links: tuple[str, str]  # (left, right)
    pelvis_link: str
    torso_link: str
    # Posture-task weight of each waist joint in the data-generation solver.
    waist_posture_weight: Mapping[str, float]
    # Force points that may receive a pure couple, and the probability that the couple
    # direction is drawn near the loaded link's own joint axis (otherwise isotropic).
    couple_slots: tuple[str, ...]
    couple_twist_bias_p: float
    # Robot type name in the retargeting framework, and model files under robots/models/.
    retarget_type: str
    urdf: str
    mjcf: str
    notes: tuple[str, ...] = field(default_factory=tuple)
    # Robot type code written to ``mode_machine`` of the Unitree low-level command. The robot
    # reports its own code in the low-level state and expects the command to carry the same one.
    # None if unknown.
    sdk_mode_machine: Optional[int] = None
    # Self-collision check of a reference pose, as pairs (side A, side B) of mesh or geom
    # names in ``mjcf``: every geom of side A is checked against every geom of side B. The
    # contact-library prescreen and the data-generation collision gate use the same groups.
    # None if not recorded yet.
    self_collision_groups: Optional[tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]] = None
    # Checks of retargeted clips before contact extraction: joints allowed to sit at their
    # limits (they reach them in normal sitting and squatting), and the elbow and shoulder-yaw
    # joints, which reach their limits only when retargeting failed.
    clip_check_limit_exempt_joints: tuple[str, ...] = ()
    clip_check_elbow_joints: tuple[str, ...] = ()
    clip_check_shoulder_yaw_joints: tuple[str, ...] = ()
    # Retargeting: body-frame offset (m) of a tracked keypoint from the origin of its body,
    # for bodies whose origin is not where the human keypoint belongs.
    retarget_keypoint_offsets: Mapping[str, tuple[float, float, float]] = field(default_factory=dict)
    # Bodies of the retargeting model that are rigidly attached to a force-point link but report
    # contacts under their own name: body -> force-point link. None if not recorded yet.
    retarget_body_aliases: Optional[Mapping[str, str]] = None
    # Training environment: height of the base link above the ground at which the robot is
    # spawned in its default pose (m), and leg joints by role, used by actuator grouping and
    # by the gait-shaping reward terms. None / empty if not recorded yet.
    init_base_height: Optional[float] = None
    hip_roll_yaw_joints: tuple[str, ...] = ()
    knee_joints: tuple[str, ...] = ()
    ankle_joints: tuple[str, ...] = ()
    ankle_roll_joints: tuple[str, ...] = ()
    # Contact library: take the waist reference from the retargeted torso orientation instead of
    # the waist joint angles. Retargeting splits the torso tilt between pelvis and waist in no
    # fixed way, and data generation keeps the pelvis upright; the waist angles that put the
    # torso, on an upright pelvis with the same heading, in its retargeted orientation are used
    # instead (waist chain yaw-roll-pitch about z, x, y). They are clipped to
    # waist_reference_range (joint -> (low, high), rad; the model's joint range otherwise).
    waist_reference_from_torso: bool = False
    waist_reference_range: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    # Clip checks: also reject a retargeted clip in which a joint leaves the model's joint range
    # in any frame (the two-robot retargeter relaxes constraints when a frame is infeasible).
    clip_check_reject_out_of_limits: bool = False
    # Contact library: express each contact in its link frame with the forward kinematics of the
    # retargeting model (the robot the contacts were computed on) instead of ``mjcf``, for robots
    # whose two models place links differently along the chain. retarget_link_offsets
    # (link -> (x, y, z), m) is then added to the link-frame point: the origin of the link frame
    # of the retargeting model, expressed in the link frame of ``mjcf`` (both frames have the same
    # orientation; links not listed coincide).
    contact_frames_from_retarget_model: bool = False
    retarget_link_offsets: Mapping[str, tuple[float, float, float]] = field(default_factory=dict)
    # Contact library: groups of force points (names) that together play the part of a hand
    # that is a single link after the wrist roll joint, as on the 23-DoF G1. Within a group only
    # the deepest contact of a frame is kept, as within one link, and an entry whose one loaded
    # force point is in a group is classified as a hand contact. Each group holds one hand and
    # other points of the same arm. Empty: every force point on its own.
    hand_regions: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        _validate(self)

    # ---- joints ----------------------------------------------------------------------
    @property
    def num_joints(self) -> int:
        return len(self.joints)

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Joint names in policy order."""
        return tuple(j.name for j in self.joints)

    def joint(self, name: str) -> Joint:
        for j in self.joints:
            if j.name == name:
                return j
        raise KeyError(f"{self.name}: unknown joint {name!r}")

    def group_joint_names(self, *groups: str) -> tuple[str, ...]:
        """Joint names (policy order) belonging to the given groups."""
        for g in groups:
            if g not in JOINT_GROUPS:
                raise KeyError(f"unknown joint group {g!r}")
        return tuple(j.name for j in self.joints if j.group in groups)

    @property
    def leg_joint_names(self) -> tuple[str, ...]:
        return self.group_joint_names("left_leg", "right_leg")

    @property
    def waist_joint_names(self) -> tuple[str, ...]:
        return self.group_joint_names("waist")

    @property
    def left_arm_joint_names(self) -> tuple[str, ...]:
        return self.group_joint_names("left_arm")

    @property
    def right_arm_joint_names(self) -> tuple[str, ...]:
        return self.group_joint_names("right_arm")

    @property
    def arm_joint_names(self) -> tuple[str, ...]:
        """Left arm then right arm: the arm reference pose given to the policy."""
        return self.group_joint_names("left_arm", "right_arm")

    @property
    def upper_body_joint_names(self) -> tuple[str, ...]:
        """Waist then arms: the upper-body pose stored in contact libraries."""
        return self.group_joint_names("waist", "left_arm", "right_arm")

    # ---- per-joint tables, policy order ----------------------------------------------
    @property
    def sdk_index(self) -> tuple[int, ...]:
        return tuple(j.sdk_slot for j in self.joints)

    @property
    def default_joint_pos(self) -> tuple[float, ...]:
        return tuple(j.default_pos for j in self.joints)

    @property
    def stiffness(self) -> tuple[float, ...]:
        return tuple(j.motor.stiffness for j in self.joints)

    @property
    def damping(self) -> tuple[float, ...]:
        return tuple(j.motor.damping for j in self.joints)

    @property
    def armature(self) -> tuple[float, ...]:
        return tuple(j.motor.sim_armature for j in self.joints)

    @property
    def effort_limit(self) -> tuple[float, ...]:
        return tuple(j.motor.effort_limit for j in self.joints)

    @property
    def velocity_limit(self) -> tuple[float, ...]:
        return tuple(j.motor.velocity_limit for j in self.joints)

    @property
    def action_scale(self) -> tuple[float, ...]:
        return tuple(j.motor.action_scale for j in self.joints)

    @property
    def deploy_kp(self) -> tuple[float, ...]:
        return tuple(j.motor.deploy_kp for j in self.joints)

    @property
    def deploy_kd(self) -> tuple[float, ...]:
        return tuple(j.motor.deploy_kd for j in self.joints)

    # ---- joint orders ----------------------------------------------------------------
    def index(self, names: Sequence[str]) -> tuple[int, ...]:
        """Policy-order indices of the given joint names."""
        pos = {n: i for i, n in enumerate(self.joint_names)}
        return tuple(pos[n] for n in names)

    def _isaac(self) -> tuple[str, ...]:
        if self.isaac_joint_names is None:
            raise ValueError(
                f"{self.name}: Isaac joint order is not recorded yet; read it from the simulator "
                "(robot.joint_names) and add it to the robot module."
            )
        return self.isaac_joint_names

    @property
    def policy_to_isaac(self) -> tuple[int, ...]:
        """For each joint in policy order, its index in Isaac order."""
        pos = {n: i for i, n in enumerate(self._isaac())}
        return tuple(pos[n] for n in self.joint_names)

    @property
    def isaac_to_policy(self) -> tuple[int, ...]:
        """For each joint in Isaac order, its index in policy order."""
        return self.index(self._isaac())

    @property
    def default_joint_pos_isaac(self) -> tuple[float, ...]:
        return tuple(self.joint(n).default_pos for n in self._isaac())

    # ---- symmetry --------------------------------------------------------------------
    @property
    def mirror_pairs(self) -> dict[str, tuple[str, float]]:
        """Joint name -> (mirror joint name, sign) under left/right mirroring."""
        return {j.name: (j.mirror, j.mirror_sign) for j in self.joints}

    # ---- force points ----------------------------------------------------------------
    @property
    def force_point_names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.force_points)

    @property
    def force_point_links(self) -> tuple[str, ...]:
        return tuple(p.link for p in self.force_points)

    @property
    def force_point_group_index(self) -> tuple[int, ...]:
        return tuple(STIFFNESS_GROUPS.index(p.group) for p in self.force_points)

    @property
    def force_point_angular(self) -> tuple[bool, ...]:
        return tuple(p.angular for p in self.force_points)

    @property
    def hand_slots(self) -> tuple[int, int]:
        """Indices of the (left, right) hand force points."""
        links = self.force_point_links
        return (links.index(self.hand_links[0]), links.index(self.hand_links[1]))

    @property
    def hand_region_slots(self) -> tuple[tuple[int, ...], ...]:
        """Force-point indices of each hand region (``hand_regions``); empty if none."""
        names = self.force_point_names
        return tuple(tuple(names.index(n) for n in region) for region in self.hand_regions)

    @property
    def hand_class_slots(self) -> tuple[int, ...]:
        """Force points that count as a hand when contact-library entries are classified: the
        hand regions if the robot has them, else the two hands."""
        if self.hand_regions:
            return tuple(i for region in self.hand_region_slots for i in region)
        return tuple(self.hand_slots)

    @property
    def force_point_mirror_index(self) -> tuple[int, ...]:
        """For each force point, the index of its left/right mirror (itself for the torso).

        The mirror of a force point is the one on the link with ``left_`` and ``right_`` swapped
        in the link name.
        """
        links = self.force_point_links
        out = []
        for link in links:
            if link.startswith("left_"):
                mirror = "right_" + link[len("left_"):]
            elif link.startswith("right_"):
                mirror = "left_" + link[len("right_"):]
            else:
                mirror = link
            if mirror not in links:
                raise ValueError(f"{self.name}: force point link {link!r} has no mirror {mirror!r}")
            out.append(links.index(mirror))
        return tuple(out)

    # ---- chain filter ----------------------------------------------------------------
    @property
    def chain_joint_names(self) -> tuple[str, ...]:
        """Joints whose PD compliance shapes the passive response to a hand load."""
        return self.upper_body_joint_names

    @property
    def chain_stiffness(self) -> tuple[float, ...]:
        """Deployment PD stiffness of the chain joints (same order as chain_joint_names)."""
        return tuple(self.joint(n).motor.deploy_kp for n in self.chain_joint_names)

    # ---- policy interface ------------------------------------------------------------
    @property
    def num_arm_ref(self) -> int:
        return len(self.arm_joint_names)

    @property
    def num_waist_cmd(self) -> int:
        return len(self.waist_joint_names)

    @property
    def policy_frame_dim(self) -> int:
        """Size of one frame of the policy observation.

        Terms, in order: base angular velocity (3), projected gravity (3), commanded planar
        velocity (2), commanded yaw rate (1), waist reference (num_waist_cmd), commanded base
        height (1), arm reference (num_arm_ref), joint positions, joint velocities, previous
        action (num_joints each), stiffness command (NUM_STIFFNESS_CMD).
        """
        return 3 + 3 + 2 + 1 + self.num_waist_cmd + 1 + self.num_arm_ref + 3 * self.num_joints + NUM_STIFFNESS_CMD


def _validate(s: RobotSpec) -> None:
    def fail(msg: str) -> None:
        raise ValueError(f"robot spec {s.name!r}: {msg}")

    names = s.joint_names
    if len(set(names)) != len(names):
        fail("duplicate joint names")
    slots = s.sdk_index
    if len(set(slots)) != len(slots) or min(slots) < 0 or max(slots) >= s.num_sdk_slots:
        fail("SDK slots must be unique and within [0, num_sdk_slots)")
    if list(slots) != sorted(slots):
        fail("policy order must follow increasing SDK slots")
    by_name = {j.name: j for j in s.joints}
    for j in s.joints:
        if j.group not in JOINT_GROUPS:
            fail(f"{j.name}: unknown group {j.group!r}")
        if j.mirror not in by_name:
            fail(f"{j.name}: mirror joint {j.mirror!r} does not exist")
        m = by_name[j.mirror]
        if m.mirror != j.name or m.mirror_sign != j.mirror_sign:
            fail(f"{j.name}: mirror relation with {m.name} is not symmetric")
        if m.group != _MIRROR_GROUP[j.group]:
            fail(f"{j.name}: mirror joint {m.name} is not in the opposite group")
        if (j.group == "waist") != (j.mirror == j.name):
            fail(f"{j.name}: only waist joints mirror onto themselves")
        if j.mirror_sign not in (1.0, -1.0):
            fail(f"{j.name}: mirror_sign must be +1 or -1")
        if m.motor != j.motor:
            fail(f"{j.name}: motor differs from its mirror joint {m.name}")
        if m.default_pos != j.mirror_sign * j.default_pos:
            fail(f"{j.name}: default pose is not left/right symmetric with {m.name}")
    if len(s.left_arm_joint_names) != len(s.right_arm_joint_names):
        fail("left and right arms have different numbers of joints")
    if s.isaac_joint_names is not None and sorted(s.isaac_joint_names) != sorted(names):
        fail("isaac_joint_names is not a permutation of the joint names")

    fp_names = s.force_point_names
    if len(set(fp_names)) != len(fp_names) or len(set(s.force_point_links)) != len(fp_names):
        fail("duplicate force-point names or links")
    for p in s.force_points:
        if p.group not in STIFFNESS_GROUPS:
            fail(f"force point {p.name}: unknown group {p.group!r}")
    for link in s.hand_links:
        if link not in s.force_point_links:
            fail(f"hand link {link!r} is not a force point")
    angular = {p.name for p in s.force_points if p.angular}
    for slot in s.couple_slots:
        if slot not in angular:
            fail(f"couple slot {slot!r} is not a force point with an angular channel")
    if not 0.0 <= s.couple_twist_bias_p <= 1.0:
        fail("couple_twist_bias_p must be in [0, 1]")
    if set(s.waist_posture_weight) != set(s.waist_joint_names):
        fail("waist_posture_weight must have exactly one entry per waist joint")
    if s.sdk_mode_machine is not None and not 0 <= s.sdk_mode_machine <= 255:
        fail("sdk_mode_machine must fit in one byte")
    if s.self_collision_groups is not None:
        for side_a, side_b in s.self_collision_groups:
            if not side_a or not side_b:
                fail("self_collision_groups: each pair needs two non-empty sides")
    for attr in ("clip_check_limit_exempt_joints", "clip_check_elbow_joints", "clip_check_shoulder_yaw_joints"):
        for n in getattr(s, attr):
            if n not in by_name:
                fail(f"{attr}: unknown joint {n!r}")
    for body, offset in s.retarget_keypoint_offsets.items():
        if len(offset) != 3:
            fail(f"retarget_keypoint_offsets[{body!r}] must have three components")
    if s.retarget_body_aliases is not None:
        for body, link in s.retarget_body_aliases.items():
            if link not in s.force_point_links:
                fail(f"retarget_body_aliases: {body!r} maps to {link!r}, which is not a force-point link")
    for field_name in ("hip_roll_yaw_joints", "knee_joints", "ankle_joints", "ankle_roll_joints"):
        for n in getattr(s, field_name):
            if n not in by_name or by_name[n].group not in ("left_leg", "right_leg"):
                fail(f"{field_name}: {n!r} is not a leg joint")
    if not set(s.ankle_roll_joints) <= set(s.ankle_joints):
        fail("ankle_roll_joints must be a subset of ankle_joints")
    if s.waist_reference_from_torso and len(s.waist_joint_names) != 3:
        fail("waist_reference_from_torso needs a three-joint waist (yaw, roll, pitch)")
    for n, (lo, hi) in s.waist_reference_range.items():
        if n not in s.waist_joint_names:
            fail(f"waist_reference_range: {n!r} is not a waist joint")
        if not lo < hi:
            fail(f"waist_reference_range[{n!r}]: low must be below high")
    if s.retarget_link_offsets and not s.contact_frames_from_retarget_model:
        fail("retarget_link_offsets needs contact_frames_from_retarget_model")
    for link, offset in s.retarget_link_offsets.items():
        if link not in s.force_point_links:
            fail(f"retarget_link_offsets: {link!r} is not a force-point link")
        if len(offset) != 3:
            fail(f"retarget_link_offsets[{link!r}] must have three components")
    seen: set[str] = set()
    hand_names = {fp_names[s.force_point_links.index(link)] for link in s.hand_links if link in s.force_point_links}
    for region in s.hand_regions:
        if len(set(region)) != len(region) or seen & set(region):
            fail(f"hand_regions: {region} repeats a force point")
        seen |= set(region)
        unknown = [n for n in region if n not in fp_names]
        if unknown:
            fail(f"hand_regions: unknown force points {unknown}")
            continue
        if len(set(region) & hand_names) != 1:
            fail(f"hand_regions: {region} must contain exactly one hand")
        if len({s.force_points[fp_names.index(n)].group for n in region}) != 1:
            fail(f"hand_regions: {region} spans several arms")
    if s.hand_regions and len(s.hand_regions) != 2:
        fail("hand_regions: one group per hand")
