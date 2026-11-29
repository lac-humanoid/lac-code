"""Unitree G1, 29 degrees of freedom (3-DoF waist, 7-DoF arms, rubber hands).

Model: ``g1_29dof_rev_1_0`` with the waist roll / pitch joints unlocked.

Compared with the 23-DoF model this adds waist roll, waist pitch and, on each arm, wrist
pitch and wrist yaw. The hand is now the last link of a 3-DoF wrist whose pitch and yaw
motors are limited to 5 N m, so large loads on the hand fold the wrist.
"""

from __future__ import annotations

from ._g1 import M4010, M5020, M5020_X2, M7520_14, M7520_22
from .spec import ForcePoint, Joint, RobotSpec

_J = Joint
# Policy order = SDK motor order 0..28.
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
    _J("waist_roll_joint",            "waist",      13,  0.0,   M5020_X2, "waist_roll_joint",            -1.0),
    _J("waist_pitch_joint",           "waist",      14,  0.0,   M5020_X2, "waist_pitch_joint",           +1.0),
    _J("left_shoulder_pitch_joint",   "left_arm",   15,  0.2,   M5020,    "right_shoulder_pitch_joint",  +1.0),
    _J("left_shoulder_roll_joint",    "left_arm",   16,  0.2,   M5020,    "right_shoulder_roll_joint",   -1.0),
    _J("left_shoulder_yaw_joint",     "left_arm",   17,  0.0,   M5020,    "right_shoulder_yaw_joint",    -1.0),
    _J("left_elbow_joint",            "left_arm",   18,  0.6,   M5020,    "right_elbow_joint",           +1.0),
    _J("left_wrist_roll_joint",       "left_arm",   19,  0.0,   M5020,    "right_wrist_roll_joint",      -1.0),
    _J("left_wrist_pitch_joint",      "left_arm",   20,  0.0,   M4010,    "right_wrist_pitch_joint",     +1.0),
    _J("left_wrist_yaw_joint",        "left_arm",   21,  0.0,   M4010,    "right_wrist_yaw_joint",       -1.0),
    _J("right_shoulder_pitch_joint",  "right_arm",  22,  0.2,   M5020,    "left_shoulder_pitch_joint",   +1.0),
    _J("right_shoulder_roll_joint",   "right_arm",  23, -0.2,   M5020,    "left_shoulder_roll_joint",    -1.0),
    _J("right_shoulder_yaw_joint",    "right_arm",  24,  0.0,   M5020,    "left_shoulder_yaw_joint",     -1.0),
    _J("right_elbow_joint",           "right_arm",  25,  0.6,   M5020,    "left_elbow_joint",            +1.0),
    _J("right_wrist_roll_joint",      "right_arm",  26,  0.0,   M5020,    "left_wrist_roll_joint",       -1.0),
    _J("right_wrist_pitch_joint",     "right_arm",  27,  0.0,   M4010,    "left_wrist_pitch_joint",      +1.0),
    _J("right_wrist_yaw_joint",       "right_arm",  28,  0.0,   M4010,    "left_wrist_yaw_joint",        -1.0),
)

_P = ForcePoint
# Hands first, then from the wrist towards the shoulder, torso last.
_FORCE_POINTS = (
    #   name                link                           group        angular
    _P("l_hand",           "left_wrist_yaw_link",         "left_arm",   True),
    _P("r_hand",           "right_wrist_yaw_link",        "right_arm",  True),
    _P("l_wrist_pitch",    "left_wrist_pitch_link",       "left_arm",   True),
    _P("r_wrist_pitch",    "right_wrist_pitch_link",      "right_arm",  True),
    _P("l_wrist_roll",     "left_wrist_roll_link",        "left_arm",   True),
    _P("r_wrist_roll",     "right_wrist_roll_link",       "right_arm",  True),
    _P("l_elbow",          "left_elbow_link",             "left_arm",   True),
    _P("r_elbow",          "right_elbow_link",            "right_arm",  True),
    _P("l_shoulder_yaw",   "left_shoulder_yaw_link",      "left_arm",   True),
    _P("r_shoulder_yaw",   "right_shoulder_yaw_link",     "right_arm",  True),
    _P("l_shoulder_roll",  "left_shoulder_roll_link",     "left_arm",   True),
    _P("r_shoulder_roll",  "right_shoulder_roll_link",    "right_arm",  True),
    _P("l_shoulder_pitch", "left_shoulder_pitch_link",    "left_arm",   True),
    _P("r_shoulder_pitch", "right_shoulder_pitch_link",   "right_arm",  True),
    _P("torso",            "torso_link",                  "torso",      False),
)

# Joint order reported by Isaac Lab for this articulation (breadth-first over the kinematic tree).
_ISAAC_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
)

G1_29DOF = RobotSpec(
    name="g1_29dof",
    joints=_JOINTS,
    num_sdk_slots=29,
    isaac_joint_names=_ISAAC_JOINT_NAMES,
    force_points=_FORCE_POINTS,
    hand_links=("left_wrist_yaw_link", "right_wrist_yaw_link"),
    foot_links=("left_ankle_roll_link", "right_ankle_roll_link"),
    pelvis_link="pelvis",
    torso_link="torso_link",
    waist_posture_weight={"waist_yaw_joint": 0.5, "waist_roll_joint": 0.5, "waist_pitch_joint": 0.5},
    # Couples act on the hands only and in any direction: the wrist has three joints, and a
    # bias towards the hand link's own joint axis (wrist yaw, 5 N m) would overload it.
    couple_slots=("l_hand", "r_hand"),
    couple_twist_bias_p=0.0,
    retarget_type="g1",
    urdf="g1_description/g1_29dof_rev_1_0.urdf",
    mjcf="g1_description/g1_29dof_rev_1_0.xml",
    # G1 type code of the 29-DoF variant (as in Unitree's unitree_rl_lab deployment for g1_29dof).
    sdk_mode_machine=5,
    # The same three groups as on the 23-DoF G1. Its hand mesh covers everything after the
    # wrist roll joint; here that is the wrist roll, pitch and yaw links and the rubber hand.
    # The pelvis and rubber-hand meshes have collision enabled in the MJCF for this check.
    self_collision_groups=(
        # trunk x upper arms
        (
            ("head_link", "pelvis", "pelvis_contour_link", "torso_link"),
            ("left_elbow_link", "right_elbow_link", "left_shoulder_yaw_link", "right_shoulder_yaw_link"),
        ),
        # hips and trunk x hands
        (
            (
                "left_hip_pitch_link", "right_hip_pitch_link", "left_hip_roll_link", "right_hip_roll_link",
                "head_link", "pelvis", "pelvis_contour_link", "torso_link",
            ),
            (
                "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link", "left_rubber_hand",
                "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link", "right_rubber_hand",
            ),
        ),
        # left hand x right hand
        (
            ("left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link", "left_rubber_hand"),
            ("right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link", "right_rubber_hand"),
        ),
    ),
    # Same joints as on the 23-DoF G1. The waist roll / pitch and wrist pitch / yaw joints are
    # bounded more tightly by the retargeting than by the model, so they never reach these limits.
    clip_check_limit_exempt_joints=(
        "left_ankle_roll_joint", "right_ankle_roll_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint",
        "left_knee_joint", "right_knee_joint", "left_hip_pitch_joint", "right_hip_pitch_joint",
    ),
    clip_check_elbow_joints=("left_elbow_joint", "right_elbow_joint"),
    clip_check_shoulder_yaw_joints=("left_shoulder_yaw_joint", "right_shoulder_yaw_joint"),
    # The retargeting model tracks the wrist keypoint at its rubber_hand_link (palm), no offset.
    retarget_keypoint_offsets={},
    # Bodies of the retargeting model (holosoma's g1_29dof.xml) without a joint of their own:
    # the rubber hand with its thumb and pinky keypoint spheres under the wrist yaw link, and
    # the waist support shell under the torso. Most hand contacts are reported on them.
    retarget_body_aliases={
        "left_rubber_hand_link": "left_wrist_yaw_link",
        "left_thumb_link": "left_wrist_yaw_link",
        "left_pinky_link": "left_wrist_yaw_link",
        "right_rubber_hand_link": "right_wrist_yaw_link",
        "right_thumb_link": "right_wrist_yaw_link",
        "right_pinky_link": "right_wrist_yaw_link",
        "waist_support_link": "torso_link",
    },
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
    # The retargeting divides the torso tilt between pelvis and waist pitch arbitrarily (the
    # waist pitch sits at a limit in about half of the frames, the pelvis tilting the other way);
    # the waist reference is taken from the torso orientation instead. It is clipped to the
    # retargeting's range for waist roll (+-0.3) and for the lower end of waist pitch (-0.1); the
    # upper end of waist pitch is 0.49 instead of the joint limit 0.52, inside the middle 95% of
    # the joint range (+-0.494) that the data-generation solver may use, so that a clipped
    # reference stays reachable. Waist yaw: the model's range.
    waist_reference_from_torso=True,
    waist_reference_range={"waist_roll_joint": (-0.3, 0.3), "waist_pitch_joint": (-0.1, 0.49)},
    # Some two-robot results leave the joint ranges (wrist pitch / yaw, waist pitch, ankle roll).
    clip_check_reject_out_of_limits=True,
    # The retargeting model places the waist and torso frames differently from rev_1_0
    # (waist_roll_link 0.035 / 0.044 and torso_link 0.019 / 0 above their parents, shoulders
    # 0.23778 / 0.24778 above the torso frame), so with the waist bent the upper-body links of
    # the two models are up to 1.2 cm apart. Contacts are therefore put into link frames with
    # the retargeting model. Arm links carry the same meshes at the same place in both link
    # frames; the torso frame of the retargeting model sits 10 mm higher on the torso.
    contact_frames_from_retarget_model=True,
    retarget_link_offsets={"torso_link": (0.0, 0.0, 0.010)},
    # The 23-DoF G1's hand is one link from the wrist roll joint on; here that part is split into
    # the wrist roll, wrist pitch and hand (wrist yaw) links. Treated as one region per arm in the
    # contact library, the composition of the libraries matches the 23-DoF one; forces still act
    # on the link that was touched.
    hand_regions=(
        ("l_hand", "l_wrist_pitch", "l_wrist_roll"),
        ("r_hand", "r_wrist_pitch", "r_wrist_roll"),
    ),
)
