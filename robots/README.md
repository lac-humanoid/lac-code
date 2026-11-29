# lac_robots

Robot specifications shared by the LAC packages. Everything that changes with the robot
model is defined here once: joint tables, actuator parameters, force points, symmetry and the
sizes of the policy interface. Retargeting, contact-library construction, data generation,
training and deployment all read from this package instead of hard-coding joint names.

Supported robots: `g1_23dof`, `g1_29dof` (Unitree G1).

## Install

The package uses the Python standard library only. Install it into every environment that
runs a LAC package:

```bash
pip install -e robots/
```

## Use

```python
from lac_robots import get_robot

robot = get_robot("g1_29dof")
robot.joint_names         # policy order (= SDK motor order with unused slots removed)
robot.action_scale        # per joint, 0.25 * effort_limit / stiffness
robot.force_point_links   # links that can receive external forces
robot.policy_frame_dim    # size of one policy observation frame
```

| Group | Attributes |
|---|---|
| Joints | `joint_names`, `sdk_index`, `default_joint_pos`, `leg_joint_names`, `waist_joint_names`, `arm_joint_names`, `upper_body_joint_names` |
| Joint orders | `isaac_joint_names`, `policy_to_isaac`, `isaac_to_policy`, `default_joint_pos_isaac`, `index(names)` |
| Actuators (training) | `stiffness`, `damping`, `armature`, `effort_limit`, `velocity_limit`, `action_scale` |
| Actuators (deployment) | `deploy_kp`, `deploy_kd` |
| Force points | `force_points`, `force_point_names`, `force_point_links`, `force_point_group_index`, `force_point_angular`, `hand_slots` |
| Chain filter | `chain_joint_names`, `chain_stiffness` |
| Symmetry | `mirror_pairs` |
| Policy interface | `num_joints`, `num_arm_ref`, `num_waist_cmd`, `policy_frame_dim` |
| Other | `waist_posture_weight`, `couple_slots`, `couple_twist_bias_p`, `retarget_type`, `urdf`, `mjcf`, `sdk_mode_machine` |
| Retargeting, contact library | `retarget_keypoint_offsets`, `retarget_body_aliases`, `clip_check_limit_exempt_joints`, `clip_check_elbow_joints`, `clip_check_shoulder_yaw_joints`, `clip_check_reject_out_of_limits`, `self_collision_groups`, `waist_reference_from_torso`, `waist_reference_range`, `contact_frames_from_retarget_model`, `retarget_link_offsets`, `hand_regions`, `hand_region_slots`, `hand_class_slots` |

Two joint orders are in use. Actions, datasets and reference poses are in *policy order*.
Joint position and velocity observations are in the order Isaac Lab reports for the
articulation (*Isaac order*). Index maps between the two are derived from joint names; do
not hand-write index arrays.

Training and deployment use slightly different PD gains: training uses the exact
natural-frequency rule (`stiffness`, `damping`), deployment commands rounded values
(`deploy_kp`, `deploy_kd`). The chain filter in data generation uses the deployment values.

## Models

`models/g1_description/` holds the URDF (training) and MJCF (contact library, data
generation) files with their meshes; see the README there for their origin. The MuJoCo
deployment test uses its own model under `sim/`.

## Adding a robot

Add a module next to `g1_29dof.py` that builds a `RobotSpec`, and register it in
`__init__.py`. The specification is checked for consistency when it is created.
