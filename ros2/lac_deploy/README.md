# lac_deploy

ROS 2 package that runs a LAC policy on the Unitree G1, in the MuJoCo simulator of `sim/` or on
the robot. Installation and startup are in the [repository README](../../README.md).

| Node | Role |
|---|---|
| `inference` | 50 Hz policy: reads `lowstate`, runs the policy, publishes `/lac/low_cmd`; startup state machine and gamepad teleoperation |
| `relay` | forwards `/lac/low_cmd` to `lowcmd` at 500 Hz; emergency stop, watchdog, robot type check |
| `stiffness_control` | keyboard → `/lac/stiffness_cmd` (5 stiffness values) |

## Controls

| Input | Action |
|---|---|
| Left stick | forward / sideways velocity (±0.5 m/s) |
| Right stick, left / right | yaw rate (±0.5 rad/s) |
| LB / RB | previous / next pose of the motion library (wraps around) |
| D-pad up / down | commanded base height ±0.02 m (range 0.56–0.78 m, start 0.74 m) |
| A | advance the startup sequence |
| X | back to IDLE from any state (joints damped only: the robot goes limp) |
| R2 | emergency stop: the relay sends a zero-torque command and exits (restart it) |
| Keys `1`–`5` / `q w e r t` (`stiffness_control` terminal) | raise / lower `K_lin` left arm, right arm, torso and `K_ang` left arm, right arm (×1.25 or ÷1.25 per press; `K_lin` 10–500, `K_ang` 10–100) |
| Key `0` (`stiffness_control` terminal) | reset the stiffness to [250, 250, 250, 55, 55] (or to `LAC_STIFF_INIT`) |
| Key `h` (`stiffness_control` terminal) | help and current stiffness |
| Keys `7` / `8` / `9` (MuJoCo window) | shorten / lengthen the elastic band by 0.1 m; attach / release it |
| Double-click a body, then Ctrl + right-drag (MuJoCo window) | apply a force to it |
| Double-click a body, then Ctrl + left-drag (MuJoCo window) | apply a torque to it |

Suggested first experiment: pick a pose with an extended arm (LB/RB), drag the hand with
Ctrl + right-drag, then lower `K_lin_la` (`q` key) from 250 to about 20 and drag again.

## Safety

- **Emergency stop, Ctrl+C, watchdog.** R2, Ctrl+C on the relay, or (while forwarding) 0.2 s
  without `lowstate` or `/lac/low_cmd` end the relay with a zero-torque command (kp = kd = 0 on
  every joint). When the
  simulator stops, the relay therefore exits; restart it together with the simulator, and press X
  before closing the simulator so that the inference node starts again from IDLE.
- **Failure detection.** The inference node switches to FAILURE (joints damped only) on a fall,
  NaN values, excessive joint velocity or a large joint position error; press X to return to IDLE.
- **Robot type check.** A real G1 reports its type code in `lowstate` (4 for 23 DoF, 5 for 29 DoF).
  If it does not match `LAC_ROBOT`, the relay sends nothing to the robot, logs an error and exits.
  The simulator reports 0 and is not checked.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `LAC_ROBOT` | `g1_23dof` | robot variant: `g1_23dof` or `g1_29dof` |
| `LAC_ROOT` | current directory | repository root (`checkpoints/`, `config/`, `motions/`, `robots/`) |
| `LAC_CHECKPOINT` | `checkpoints/lac_<robot>.pt` | policy weights, e.g. your own trained policy |
| `LAC_POLICY_CFG` | `config/policy_cfg_<robot>.yaml` | network sizes of the weights |
| `LAC_MOTION_LIB` | `motions/lac_motion_library_<robot>.npz` | upper-body pose library |
| `LAC_MOTION_ENTRY` | `0` | first pose |
| `LAC_CMD_BASE_HEIGHT` | `0.74` | initial commanded pelvis height (m) |
| `LAC_STIFF_INIT` | `250,250,250,55,55` | initial stiffness of `stiffness_control` |

## Motion libraries

`motions/lac_motion_library_<robot>.npz` holds 101 static upper-body poses. Entry 0, the pose at
start-up, is a default arm pose: shoulder pitch 0.35, shoulder roll ±0.16, elbow 0.87 rad, all other
upper-body joints 0 (the pose used in the paper's comparison with other methods). The other 100 were
picked from the robot's own retargeted OMOMO frames (for 29 DoF, only frames used in training): the
poses were clustered for coverage, poses in which the standing robot collides with itself were
skipped, and the entries are ordered so that LB / RB steps between similar poses.

| Field | Shape | Content |
|---|---|---|
| `upper_pose` | (101, U) | joint angles: waist joints, then left arm, then right arm (`robot.upper_body_joint_names`; U = 11 for 23 DoF, 17 for 29 DoF) |
| `active_mask` | (101, P) | force points in contact in the source frame (`robot.force_point_names`; P = 11 / 15; none for entry 0); shown in the log |
| `name` | (101,) | short description of the pose, shown in the log |
| `omomo_clip`, `omomo_frame` | (101,) | source frame in OMOMO (empty and -1 for entry 0) |
| `upper_joint_names` | (U,) | column names of `upper_pose`; checked when the library is loaded |

## Tests

Run from the repository root:

```bash
python tests/smoke.py --robot g1_29dof    # no ROS needed: observation layout, checkpoint load, forward pass
python tests/relay_check.py --robot g1_29dof    # ROS environment, no simulator: robot type check, forwarding, final command
```

`relay_check.py` uses its own ROS domain (77, `--domain`), so a running simulator is not disturbed.
