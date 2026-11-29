"""Unitree G1, 23 degrees of freedom (waist yaw only, 5-DoF arms, rubber hands)."""

from __future__ import annotations

from ._g1 import M5020, M5020_X2, M7520_14, M7520_22
from .spec import ForcePoint, Joint, RobotSpec

_J = Joint
_JOINTS = (
    #   name                           group       sdk  default  motor      mirror                         sign
    _J("left_hip_pitch_joint",        "left_leg",    0, -0.312, M7520_14, "right_hip_pitch_joint",       +1.0),
    _J("left_hip_roll_joint",         "left_leg",    1,  0.0,   M7520_22, "right_hip_roll_joint",        -1.0),
    _J("left_hip_yaw_joint",          "left_leg",    2,  0.0,   M7520_14, "right_hip_yaw_joint",         -1.0),
    _J("left_knee_joint",             "left_leg",    3,  0.669, M7520_22, "right_knee_joint",            +1.0),
    _J("left_ankle_pitch_joint",      "left_leg",    4, -0.363, M5020_X2, "right_ankle_pitch_joint",     +1.0),
    _J("left_ankle_roll_joint",       "left_leg",    5,  0.0,   M5020_X2, "right_ankle_roll_joint",      -1.0),
    _J("right_hip_pitch_joint",       "right_leg",   6, -0.312, M7520_14, "left_hip_pitch_joint",        +1.0),
    _J("right_hip_roll_joint",        "right_leg",   7,  0.0,   M7520_22, "left_hip_roll_joint",         -1.0),
    _J("right_hip_yaw_joint",         "right_leg",   8,  0.0,   M7520_14, "left_hip_yaw_joint",          -1.0),
    _J("right_knee_joint",            "right_leg",   9,  0.669, M7520_22, "left_knee_joint",             +1.0),
    _J("right_ankle_pitch_joint",     "right_leg",  10, -0.363, M5020_X2, "left_ankle_pitch_joint",      +1.0),
    _J("right_ankle_roll_joint",      "right_leg",  11,  0.0,   M5020_X2, "left_ankle_roll_joint",       -1.0),
    _J("waist_yaw_joint",             "waist",      12,  0.0,   M7520_14, "waist_yaw_joint",             -1.0),
    # SDK slots 13, 14 (waist roll, pitch) and 20, 21 (left wrist pitch, yaw) do not exist on this model.
    _J("left_shoulder_pitch_joint",   "left_arm",   15,  0.2,   M5020,    "right_shoulder_pitch_joint",  +1.0),
    _J("left_shoulder_roll_joint",    "left_arm",   16,  0.2,   M5020,    "right_shoulder_roll_joint",   -1.0),
    _J("left_shoulder_yaw_joint",     "left_arm",   17,  0.0,   M5020,    "right_shoulder_yaw_joint",    -1.0),
    _J("left_elbow_joint",            "left_arm",   18,  0.6,   M5020,    "right_elbow_joint",           +1.0),
    _J("left_wrist_roll_joint",       "left_arm",   19,  0.0,   M5020,    "right_wrist_roll_joint",      -1.0),
    _J("right_shoulder_pitch_joint",  "right_arm",  22,  0.2,   M5020,    "left_shoulder_pitch_joint",   +1.0),
    _J("right_shoulder_roll_joint",   "right_arm",  23, -0.2,   M5020,    "left_shoulder_roll_joint",    -1.0),
    _J("right_shoulder_yaw_joint",    "right_arm",  24,  0.0,   M5020,    "left_shoulder_yaw_joint",     -1.0),
    _J("right_elbow_joint",           "right_arm",  25,  0.6,   M5020,    "left_elbow_joint",            +1.0),
    _J("right_wrist_roll_joint",      "right_arm",  26,  0.0,   M5020,    "left_wrist_roll_joint",       -1.0),
)

# Joint order reported by Isaac Lab for this articulation (breadth-first over the kinematic tree).
_ISAAC_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
)

_P = ForcePoint
# Hands first, then from the wrist towards the shoulder, torso last.
_FORCE_POINTS = (
    #   name                link                             group        angular
    _P("l_hand",           "left_wrist_roll_rubber_hand",   "left_arm",   True),
    _P("r_hand",           "right_wrist_roll_rubber_hand",  "right_arm",  True),
    _P("l_elbow",          "left_elbow_link",               "left_arm",   True),
    _P("r_elbow",          "right_elbow_link",              "right_arm",  True),
    _P("l_shoulder_yaw",   "left_shoulder_yaw_link",        "left_arm",   True),
    _P("r_shoulder_yaw",   "right_shoulder_yaw_link",       "right_arm",  True),
    _P("l_shoulder_roll",  "left_shoulder_roll_link",       "left_arm",   True),
    _P("r_shoulder_roll",  "right_shoulder_roll_link",      "right_arm",  True),
    _P("l_shoulder_pitch", "left_shoulder_pitch_link",      "left_arm",   True),
    _P("r_shoulder_pitch", "right_shoulder_pitch_link",     "right_arm",  True),
    _P("torso",            "torso_link",                    "torso",      False),
)

G1_23DOF = RobotSpec(
    name="g1_23dof",
    joints=_JOINTS,
    num_sdk_slots=27,
    isaac_joint_names=_ISAAC_JOINT_NAMES,
    force_points=_FORCE_POINTS,
    hand_links=("left_wrist_roll_rubber_hand", "right_wrist_roll_rubber_hand"),
    foot_links=("left_ankle_roll_link", "right_ankle_roll_link"),
    pelvis_link="pelvis",
    torso_link="torso_link",
    waist_posture_weight={"waist_yaw_joint": 0.5},
    # Any arm link may receive a couple; half of the directions are drawn within 10 degrees of
    # the loaded link's own joint axis (for the hand: the forearm twist axis).
    couple_slots=tuple(p.name for p in _FORCE_POINTS if p.angular),
    couple_twist_bias_p=0.5,
    retarget_type="g1_23dof",
    urdf="g1_description/g1_23dof_rev_1_0.urdf",
    mjcf="g1_description/g1_23dof_rev_1_0.xml",
    # G1 type code of the 23-DoF variant (as in Unitree's unitree_rl_lab deployment for g1_23dof).
    sdk_mode_machine=4,
    # Mesh names in the MJCF. Order matters only for which failing pair is reported first.
    self_collision_groups=(
        # trunk x upper arms
        (
            ("head_link", "pelvis", "pelvis_contour_link", "torso_link_23dof_rev_1_0"),
            ("left_elbow_link", "right_elbow_link", "left_shoulder_yaw_link", "right_shoulder_yaw_link"),
        ),
        # hips and trunk x hands
        (
            (
                "left_hip_pitch_link", "right_hip_pitch_link", "left_hip_roll_link", "right_hip_roll_link",
                "head_link", "pelvis", "pelvis_contour_link", "torso_link_23dof_rev_1_0",
            ),
            ("left_wrist_roll_rubber_hand", "right_wrist_roll_rubber_hand"),
        ),
        # left hand x right hand
        (("left_wrist_roll_rubber_hand",), ("right_wrist_roll_rubber_hand",)),
    ),
    clip_check_limit_exempt_joints=(
        "left_ankle_roll_joint", "right_ankle_roll_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint",
        "left_knee_joint", "right_knee_joint", "left_hip_pitch_joint", "right_hip_pitch_joint",
    ),
    clip_check_elbow_joints=("left_elbow_joint", "right_elbow_joint"),
    clip_check_shoulder_yaw_joints=("left_shoulder_yaw_joint", "right_shoulder_yaw_joint"),
    # The hand link origin is at the wrist; the human wrist keypoint is tracked at the palm,
    # where the hand body of the 29-DoF model sits (12.55 cm along the forearm).
    retarget_keypoint_offsets={
        "left_wrist_roll_rubber_hand": (0.1255, 0.003, 0.0),
        "right_wrist_roll_rubber_hand": (0.1255, -0.003, 0.0),
    },
    retarget_body_aliases={},
    # Training environment.
    init_base_height=0.76,
    hip_roll_yaw_joints=(
        "left_hip_roll_joint", "left_hip_yaw_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    ),
    knee_joints=("left_knee_joint", "right_knee_joint"),
    ankle_joints=(
        "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    ),
    ankle_roll_joints=("left_ankle_roll_joint", "right_ankle_roll_joint"),
    # The released 23-DoF contact libraries take the waist yaw joint angle as it is and were
    # built without the out-of-range check; keep both off so that they are reproduced exactly.
    waist_reference_from_torso=False,
    clip_check_reject_out_of_limits=False,
)
