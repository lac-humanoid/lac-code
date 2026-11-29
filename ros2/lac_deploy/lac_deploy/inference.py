"""LAC deployment inference node (Unitree G1, 23 or 29 DOF).

50 Hz policy node:
  - subscribe ``lowstate`` (DDS via unitree_hg msg)
  - parse IMU (gyro + quat) + 35-slot motor_state into per-joint tensors (POLICY order)
  - feed the observation frame (95-D for 23 DOF, 119-D for 29 DOF) through a 10-frame history
    -> policy obs (+ 64-frame policy_hist) into the student actor path
  - apply per-joint scale + default offset to get q_target (POLICY order)
  - run the 8-state safety state machine (IDLE -> NEUTRAL -> ... -> POLICY -> FAILURE)
  - publish ``/lac/low_cmd`` (LowCmd) -> consumed by ``relay`` -> ``lowcmd``

The robot is selected with ``LAC_ROBOT``; joint tables, PD gains and observation sizes come
from the robot specification (``robots/`` at the repository root).

Teleop (Xbox gamepad, injected by the simulator bridge as wireless_remote):
  - A       advance the state machine (IDLE -> NEUTRAL -> HANDOFF -> RAMP_UP)
  - X       reset to IDLE from anywhere
  - LB / RB previous / next motion-library pose (wraps around)
  - D-pad   up/down adjust commanded base height (one-shot per press)
  - Sticks  vx / vy / yaw velocity commands
Stiffness is set by the separate ``stiffness_control`` keyboard node via
``/lac/stiffness_cmd`` (5 floats, see stiffness_control.py).

Env vars (all optional):
  LAC_ROBOT           g1_23dof (default) or g1_29dof
  LAC_ROOT            repo root for checkpoints/config/motions (default: cwd)
  LAC_CHECKPOINT      policy weights (default: <root>/checkpoints/lac_<robot>.pt)
  LAC_POLICY_CFG      network config (default: <root>/config/policy_cfg_<robot>.yaml)
  LAC_MOTION_LIB      motion-library NPZ (default: <root>/motions/lac_motion_library_<robot>.npz)
  LAC_MOTION_ENTRY    starting motion entry id (default 0)
  LAC_CMD_BASE_HEIGHT initial commanded pelvis height in m (default 0.74)

Safety: R2 emergency stop is handled by ``relay`` (200 ms watchdog + damping
cmd). FAILURE state (NaN / fall / vel limit / pos error) is detected here; on
failure we output damping kp/kd until the user presses X to reset.
"""

import os

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import torch
from unitree_hg.msg import LowState, LowCmd, MotorCmd

from .crc import CRC
from .remote_controller import RemoteController, parse_remote_controller_data
from .torch_utils import quat_rotate_inverse
from .policy_loader import load_policy, make_act_fn
from .obs_builder import ObsBuilder, POLICY_HISTORY_LENGTH, POLICY_HIST_SEL_LEN
from .robot import (
    NUM_LOWCMD_SLOTS, load_robot, checkpoint_path, policy_cfg_path, motion_library_path,
)
from .action_map import make_scale_offset_tensors, action_to_q_target, apply_q_target_to_motor_cmd


crc = CRC()


# ---- PD gain schedule (IDLE -> NEUTRAL -> POLICY ramp) ----
KP_DAMPING = 0.0        # IDLE / FAILURE: 0 kp + small kd -> rag-doll
KD_DAMPING = 1.5

KP_NEUTRAL = 35.0       # NEUTRAL / HANDOFF / HOLD_HANDOFF: gentle hold
KD_NEUTRAL = 1.5

DURATION_NEUTRAL = 3.0  # IDLE -> NEUTRAL: 3 s smooth ramp to default pose
DURATION_HANDOFF = 3.0  # HOLD_NEUTRAL -> HOLD_HANDOFF: 3 s ramp to policy q
DURATION_RAMP_UP = 3.0  # HOLD_HANDOFF -> POLICY: 3 s ramp of kp/kd to the robot's deploy gains

# ---- Safety thresholds ----
SAFE_PROJECTED_GRAVITY_Z = -0.707   # cos 45 deg — robot fell over if gravity Z > this
SAFE_MAX_DOF_VEL = 40.0             # rad/s
SAFE_MEAN_JOINT_POS_ERROR = 0.5     # rad ~ 28 deg, only checked in POLICY state

# ---- Command defaults ----
# There is no cmd_stand at the deploy layer — the student actor infers stand/walk
# from the rest of the obs (IMU + joint state + ref + cmd_vel + stiffness over the
# 10-frame history). When the joystick is at rest the policy is expected to stand.
DEFAULT_CMD_BASE_HEIGHT = 0.74    # D-pad up/down adjusts +/-0.02 m at a time,
                                  # clamped to [0.56, 0.78] (training height range).
STIFFNESS_NAMES = ("K_lin_la", "K_lin_ra", "K_lin_to", "K_ang_la", "K_ang_ra")
DEFAULT_STIFFNESS_5 = [250.0, 250.0, 250.0, 55.0, 55.0]
                                  # Order: STIFFNESS_NAMES.
                                  # K_lin in-band [10, 500]; K_ang 55 == stiffness_control's
                                  # boot default, inside the trained arm-angular band [10, 100].

# ---- Joystick velocity mapping (training range [-0.5, 0.5] m/s and rad/s) ----
VEL_MAX_LIN_X = 0.5      # max forward/back from Ly
VEL_MAX_LIN_Y = 0.5      # max lateral from Lx
VEL_MAX_ANG_YAW = 0.5    # max yaw rate from Rx
VEL_DEADZONE = 0.05      # stick noise gate; below this -> 0

# ---- D-pad base height adjustment ----
# Training samples the commanded height uniformly from this range per episode.
HEIGHT_STEP = 0.02       # m per D-pad press
HEIGHT_MIN = 0.56
HEIGHT_MAX = 0.78

# ---- Motion library ----
# NPZ schema (see motions/lac_motion_library_<robot>.npz):
#   upper_pose[E, U]  : upper-body reference pose, columns = robot.upper_body_joint_names
#                       (waist joints, then left arm, then right arm; U = 11 for 23 DOF, 17 for 29 DOF)
#   active_mask[E, P] : which force points were active in the source motion,
#                       columns = robot.force_point_names (P = 11 for 23 DOF, 15 for 29 DOF)
#   name[E]           : semantic pose name (shown in the log on every switch)
#   omomo_clip[E], omomo_frame[E] : provenance in the OMOMO dataset
#   upper_joint_names[U] (optional): column names, checked against the robot when present
# Entries are ordered as a nearest-neighbour chain, so LB / RB (L1/R1) stepping
# moves between similar poses.
DEFAULT_MOTION_ENTRY = 0


class Inference(Node):
    def __init__(self, robot=None):
        super().__init__("lac_inference_node")
        self.robot = load_robot(robot)
        r = self.robot
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.get_logger().info(f"Using device: {self.device}")
        self.get_logger().info(f"Robot: {r.name} ({r.num_joints} joints)")

        # ---- Policy ----
        ckpt_path, cfg_path = checkpoint_path(r), policy_cfg_path(r)
        self.get_logger().info(f"Loading policy: {ckpt_path}")
        self.model, info = load_policy(ckpt_path, cfg_path, device=self.device, robot=r)
        self.act_fn = make_act_fn(self.model, device=self.device)
        self.get_logger().info(
            f"Policy loaded (obs={info['num_policy_obs']}, "
            f"policy_hist={info['num_policy_hist_obs']}, "
            f"seq_len={info['adapt_seq_len']}x{info['policy_frame_dim']})"
        )
        # Sanity guard: a dim mismatch means the checkpoint has a different
        # architecture — fail loud here rather than feed the normalizer garbage.
        expected_obs = POLICY_HISTORY_LENGTH * r.policy_frame_dim
        expected_hist = POLICY_HIST_SEL_LEN * r.policy_frame_dim
        if info["num_policy_obs"] != expected_obs:
            raise RuntimeError(
                f"expected policy_obs dim {expected_obs} ({POLICY_HISTORY_LENGTH}x{r.policy_frame_dim}), "
                f"got {info['num_policy_obs']} — is {ckpt_path} a {r.name} policy?"
            )
        if info["num_policy_hist_obs"] != expected_hist:
            raise RuntimeError(
                f"expected policy_hist dim {expected_hist} ({POLICY_HIST_SEL_LEN}x{r.policy_frame_dim}), "
                f"got {info['num_policy_hist_obs']} — adapt_seq_len/stride disagree with this checkpoint."
            )
        if r.sdk_mode_machine is None:
            raise RuntimeError(f"robot spec {r.name!r} has no sdk_mode_machine")

        # ---- Per-joint constants ----
        # POLICY order (robot.joint_names) — used for action -> q_target affine and SDK packing.
        self.joint_names = r.joint_names
        self.num_joints = r.num_joints
        self.sdk_index = r.sdk_index
        self.kp_full = r.deploy_kp
        self.kd_full = r.deploy_kd
        self.default_joint_pos_t = torch.tensor(r.default_joint_pos, dtype=torch.float32, device=self.device)
        self.scale_t, self.offset_t = make_scale_offset_tensors(r, device=self.device)
        # ISAAC order — used for obs construction (joint_pos_rel / joint_vel_rel match
        # IsaacLab's mdp.joint_pos_rel which iterates joints in articulation order,
        # NOT in POLICY order — the policy was trained with this layout).
        self.default_joint_pos_isaac_t = torch.tensor(
            r.default_joint_pos_isaac, dtype=torch.float32, device=self.device
        )
        # Permutation: dof_pos_isaac[k] = dof_pos[isaac_to_policy[k]]
        self.isaac_to_policy_idx = torch.tensor(r.isaac_to_policy, dtype=torch.long, device=self.device)

        # ---- ObsBuilder ----
        # Uses the ISAAC-order default for joint_pos_rel subtraction. One 64-deep per-term
        # buffer feeds BOTH the policy obs (newest 10 frames) and the policy_hist (all 64
        # contiguous tokens). stiffness (5-D) is log-transformed inside.
        self.obs_builder = ObsBuilder(r, device=self.device, default_joint_pos_isaac=self.default_joint_pos_isaac_t)
        if self.obs_builder.term_dim["stiffness"] != len(STIFFNESS_NAMES):
            raise RuntimeError("stiffness command size differs from STIFFNESS_NAMES")
        # policy_hist (1, 64*frame) cached by _prepare_observation, consumed by
        # _compute_policy_q_target.
        self._last_policy_hist: torch.Tensor | None = None

        # ---- QoS profiles ----
        qos_state = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                               history=HistoryPolicy.KEEP_LAST, depth=1)
        qos_cmd = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        self.low_state_sub = self.create_subscription(LowState, "lowstate",
                                                     self.low_state_cb, qos_profile=qos_state)
        self.control_dt = 1.0 / 50.0
        self.low_cmd_pub = self.create_publisher(LowCmd, "/lac/low_cmd", qos_profile=qos_cmd)
        self.timer = self.create_timer(self.control_dt, self.publish_low_cmd)

        # ---- Remote controller ----
        self.remote_controller = RemoteController()

        # ---- LowCmd skeleton: mode_machine = the robot's type code; kp/kd filled per state
        # on the active SDK slots; 0 on inactive.
        self.low_cmd_msg = LowCmd()
        self.low_cmd_msg.mode_pr = 0
        self.low_cmd_msg.mode_machine = r.sdk_mode_machine
        for i in range(NUM_LOWCMD_SLOTS):
            self.low_cmd_msg.motor_cmd[i] = MotorCmd(q=0.0, dq=0.0, tau=0.0,
                                                     kp=0.0, kd=0.0, mode=0, reserve=0)
        # Pre-set mode=1 on the active SDK slots so motors enter PD-ready state.
        for sdk_slot in self.sdk_index:
            self.low_cmd_msg.motor_cmd[sdk_slot].mode = 1

        # ---- Working state ----
        self.low_state: LowState | None = None
        self.dof_pos_t: torch.Tensor | None = None   # current joint pos in POLICY order
        self.dof_vel_t: torch.Tensor | None = None
        self.last_action_t = torch.zeros(self.num_joints, dtype=torch.float32, device=self.device)
        self.q_target_t = self.default_joint_pos_t.clone()

        # ---- State machine ----
        self.control_state = "IDLE"
        self.state_timer_start = 0.0
        self.q_start_transition: torch.Tensor | None = None  # for NEUTRAL / HANDOFF lerp
        self.failure_detected = False

        # ---- Command defaults ----
        self.cmd_lin_vel = torch.zeros(2, dtype=torch.float32, device=self.device)
        self.cmd_ang_vel_yaw = torch.zeros(1, dtype=torch.float32, device=self.device)
        # LAC_CMD_BASE_HEIGHT overrides the commanded pelvis height (clamped to the
        # training range); unset -> DEFAULT_CMD_BASE_HEIGHT.
        _cmd_h = float(os.environ.get("LAC_CMD_BASE_HEIGHT", DEFAULT_CMD_BASE_HEIGHT))
        _cmd_h = max(HEIGHT_MIN, min(HEIGHT_MAX, _cmd_h))
        self.cmd_base_height = torch.tensor([_cmd_h], dtype=torch.float32, device=self.device)
        if abs(_cmd_h - DEFAULT_CMD_BASE_HEIGHT) > 1e-9:
            self.get_logger().info(f"LAC_CMD_BASE_HEIGHT -> cmd_base_height = {_cmd_h:.3f} m")
        self.stiffness_5 = torch.tensor(DEFAULT_STIFFNESS_5, dtype=torch.float32, device=self.device)
        # Load the motion library and apply the starting pose — sets cmd_waist + ref_arm.
        self._load_motion_library()

        # Stiffness comes from the separate stiffness_control node (4th terminal)
        # that reads stdin and publishes Float32MultiArray on /lac/stiffness_cmd.
        from std_msgs.msg import Float32MultiArray
        self.stiffness_sub = self.create_subscription(
            Float32MultiArray, "/lac/stiffness_cmd",
            self._stiffness_cmd_cb, qos_profile=10,
        )
        # Gravity vector for projected_gravity computation
        self.gravity_vec = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=self.device)

        # ---- Joystick velocity log (throttled) ----
        self._vel_log_last_t = 0.0
        self._vel_log_interval = 0.5  # sec — print at most every 0.5 s when non-zero

        self.get_logger().info("Initialization complete")
        self.get_logger().info("Entering IDLE — ensure robot is supported, press A to NEUTRAL")

    # ============================================================== #
    # LowState callback
    # ============================================================== #

    def low_state_cb(self, msg: LowState):
        q = msg.imu_state.quaternion
        if np.isnan(q).any() or np.isinf(q).any() or np.sum(np.abs(q)) < 1e-6:
            return
        self.low_state = msg
        parsed = parse_remote_controller_data(msg.wireless_remote)
        self.remote_controller.update(parsed)

    def _stiffness_cmd_cb(self, msg):
        """ROS2 callback for /lac/stiffness_cmd (Float32MultiArray, 5 floats).
        Published by the 4th-terminal stiffness_control node. Updates self.stiffness_5.
        """
        if len(msg.data) != len(STIFFNESS_NAMES):
            self.get_logger().warning(f"[STIFF] expected {len(STIFFNESS_NAMES)} floats, got {len(msg.data)}")
            return
        new = torch.tensor(list(msg.data), dtype=torch.float32, device=self.device)
        self.stiffness_5.copy_(new)
        self.get_logger().info(
            "[STIFF] " + ", ".join(f"{n}={v:.2f}" for n, v in zip(STIFFNESS_NAMES, msg.data))
        )

    # ============================================================== #
    # Motion library
    # ============================================================== #

    def _load_motion_library(self):
        """Load the motion library into RAM and apply the starting entry.

        Env vars (read once at __init__):
          LAC_MOTION_LIB   : path to the library NPZ (default <root>/motions/...).
          LAC_MOTION_ENTRY : starting entry id (default 0).

        Entries are kept in memory so LB/RB navigation switches with zero IO.
        """
        r = self.robot
        lib_path = motion_library_path(r)
        self.get_logger().info(f"Loading motion library: {lib_path}")
        lib = np.load(lib_path, allow_pickle=True)
        upper_pose = lib["upper_pose"].astype(np.float32)
        active_mask = lib["active_mask"].astype(np.bool_)
        n_upper = len(r.upper_body_joint_names)
        n_points = len(r.force_point_names)
        if upper_pose.ndim != 2 or upper_pose.shape[1] != n_upper:
            raise ValueError(
                f"{lib_path}: upper_pose has shape {upper_pose.shape}; {r.name} needs {n_upper} columns "
                f"({', '.join(r.upper_body_joint_names)})"
            )
        if active_mask.shape != (len(upper_pose), n_points):
            raise ValueError(
                f"{lib_path}: active_mask has shape {active_mask.shape}; {r.name} needs "
                f"({len(upper_pose)}, {n_points}) ({', '.join(r.force_point_names)})"
            )
        if "upper_joint_names" in lib.files and tuple(str(n) for n in lib["upper_joint_names"]) != r.upper_body_joint_names:
            raise ValueError(f"{lib_path}: upper_joint_names do not match {r.name}")
        self._motion_lib = {
            "upper_pose":  upper_pose,     # (E, U)
            "active_mask": active_mask,    # (E, P)
            "name":        lib["name"],    # (E,) str
        }
        self._motion_n_entries = int(len(self._motion_lib["upper_pose"]))
        # Force-point names — used to pretty-print active_mask.
        self._slot_names = r.force_point_names

        entry_id = int(os.environ.get("LAC_MOTION_ENTRY", DEFAULT_MOTION_ENTRY))
        entry_id %= self._motion_n_entries

        # cmd_waist / ref_arm created here; _apply_motion_entry mutates them in place.
        self.cmd_waist = torch.zeros(r.num_waist_cmd, dtype=torch.float32, device=self.device)
        self.ref_arm = torch.zeros(r.num_arm_ref, dtype=torch.float32, device=self.device)
        self._motion_entry_id = entry_id
        self._apply_motion_entry(entry_id, log_prefix="INITIAL")

    def _apply_motion_entry(self, entry_id: int, log_prefix: str = ""):
        """Read entry's upper_pose into self.cmd_waist + self.ref_arm. Log details."""
        up = self._motion_lib["upper_pose"][entry_id]  # (U,) — [waist..., arm...]
        active = self._motion_lib["active_mask"][entry_id]
        active_slots = [self._slot_names[i] for i in range(len(self._slot_names)) if active[i]]
        nw = self.robot.num_waist_cmd
        for i in range(nw):
            self.cmd_waist[i] = float(up[i])
        for i in range(self.robot.num_arm_ref):
            self.ref_arm[i] = float(up[nw + i])
        self._motion_entry_id = entry_id
        self.get_logger().info(
            f"[MOTION] {log_prefix}\n"
            f"  entry_id  = {entry_id} / {self._motion_n_entries}\n"
            f"  name      = {self._motion_lib['name'][entry_id]}\n"
            f"  active    = {active_slots}\n"
            f"  waist     = {[round(float(v), 4) for v in self.cmd_waist]} rad "
            f"({', '.join(self.robot.waist_joint_names)})\n"
            f"  arm       = {self.ref_arm.tolist()}"
        )

    def _handle_motion_navigation(self):
        """LB (L1.latch) / RB (R1.latch) -> previous / next motion entry, with wrap."""
        if self.remote_controller.L1.latch:
            new_id = (self._motion_entry_id - 1) % self._motion_n_entries
            self._apply_motion_entry(new_id, log_prefix=f"LB pressed (prev): {self._motion_entry_id} -> {new_id}")
        elif self.remote_controller.R1.latch:
            new_id = (self._motion_entry_id + 1) % self._motion_n_entries
            self._apply_motion_entry(new_id, log_prefix=f"RB pressed (next): {self._motion_entry_id} -> {new_id}")

    # ============================================================== #
    # Joystick -> velocity commands
    # ============================================================== #

    @staticmethod
    def _deadzone(x: float, max_abs: float) -> float:
        """Apply deadzone + linear scale + clip. Stick input in [-1, 1] -> output in [-max_abs, max_abs]."""
        if abs(x) < VEL_DEADZONE:
            return 0.0
        return max(-max_abs, min(max_abs, x * max_abs))

    def _update_velocity_commands_from_joystick(self):
        """Pull vx/vy/yaw_rate from the sticks. Called every step.

        Mapping (training velocity ranges all [-0.5, 0.5]; robot frame is
        right-handed: x forward / y LEFT / z up):
           Ly (left stick Y, up positive) -> cmd_lin_vel[0] = vx        (forward/back)
          -Lx (left stick X, right positive, NEGATED) -> cmd_lin_vel[1] = vy  (vy > 0 = LEFT)
          -Rx (right stick X, right positive, NEGATED) -> yaw_rate      (right twist -> CW = neg yaw)
        """
        vx = self._deadzone(self.remote_controller.Ly, VEL_MAX_LIN_X)
        vy = self._deadzone(-self.remote_controller.Lx, VEL_MAX_LIN_Y)
        yaw = self._deadzone(-self.remote_controller.Rx, VEL_MAX_ANG_YAW)
        self.cmd_lin_vel[0] = vx
        self.cmd_lin_vel[1] = vy
        self.cmd_ang_vel_yaw[0] = yaw

        # Throttled log when any axis non-zero (only when policy is active)
        if (vx != 0.0 or vy != 0.0 or yaw != 0.0) and self.control_state in ("HANDOFF", "HOLD_HANDOFF", "RAMP_UP", "POLICY"):
            import time as _t
            now = _t.monotonic()
            if now - self._vel_log_last_t > self._vel_log_interval:
                self.get_logger().info(f"[VEL] vx={vx:+.2f}  vy={vy:+.2f}  yaw={yaw:+.2f}  (state={self.control_state})")
                self._vel_log_last_t = now

    def _update_base_height_from_dpad(self):
        """D-pad up/down adjust cmd_base_height by +/-HEIGHT_STEP per press, clamped
        to the training range [HEIGHT_MIN, HEIGHT_MAX].

        Uses .latch (one-shot per press). Holding the button = single increment;
        release and press again for more.
        """
        cur = float(self.cmd_base_height[0].item())
        new = cur
        if self.remote_controller.up.latch:
            new = min(HEIGHT_MAX, cur + HEIGHT_STEP)
        elif self.remote_controller.down.latch:
            new = max(HEIGHT_MIN, cur - HEIGHT_STEP)
        if abs(new - cur) > 1e-6:
            self.cmd_base_height[0] = new
            self.get_logger().info(f"[HEIGHT] cmd_base_height: {cur:.3f} -> {new:.3f} m  (range [{HEIGHT_MIN}, {HEIGHT_MAX}])")

    # ============================================================== #
    # SDK -> POLICY order conversion
    # ============================================================== #

    def _read_dof(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Read motor_state[35] into (dof_pos, dof_vel) tensors, both (num_joints,), POLICY order."""
        motors = self.low_state.motor_state
        # Take SDK-indexed motor q/dq into POLICY-ordered arrays.
        dof_pos = [motors[sdk_slot].q for sdk_slot in self.sdk_index]
        dof_vel = [motors[sdk_slot].dq for sdk_slot in self.sdk_index]
        return (torch.tensor(dof_pos, dtype=torch.float32, device=self.device),
                torch.tensor(dof_vel, dtype=torch.float32, device=self.device))

    # ============================================================== #
    # Observation pipeline
    # ============================================================== #

    def _prepare_observation(self) -> torch.Tensor | None:
        """Build the current policy obs vector, push to history, return (1, 10*frame).

        Returns None if a safety check flags failure (in which case
        ``self.failure_detected`` is set).
        """
        # 1. IMU
        gyro = torch.tensor(self.low_state.imu_state.gyroscope, dtype=torch.float32, device=self.device)
        quat = torch.tensor(self.low_state.imu_state.quaternion, dtype=torch.float32, device=self.device)
        quat = quat / torch.clamp(quat.norm(), min=1e-9)
        # quat_rotate_inverse expects (B, 4) and (B, 3) -> returns (B, 3)
        projected_gravity = quat_rotate_inverse(quat.unsqueeze(0), self.gravity_vec).squeeze(0)

        # 2. Joint state — read in POLICY order (used for q_target / failure check), then
        #    permute to ISAAC order for obs (matches training's mdp.joint_pos_rel which uses
        #    asset.data.joint_pos[:, slice(None)]).
        dof_pos, dof_vel = self._read_dof()
        self.dof_pos_t = dof_pos
        self.dof_vel_t = dof_vel
        dof_pos_isaac = dof_pos[self.isaac_to_policy_idx]
        dof_vel_isaac = dof_vel[self.isaac_to_policy_idx]

        # 3. Push to per-term history buffers + return the term-major flat obs
        obs, policy_hist = self.obs_builder.build_and_push(
            base_ang_vel=gyro,
            projected_gravity=projected_gravity,
            cmd_lin_vel=self.cmd_lin_vel,
            cmd_ang_vel_yaw=self.cmd_ang_vel_yaw,
            cmd_waist=self.cmd_waist,
            cmd_base_height=self.cmd_base_height,
            ref_arm_joints=self.ref_arm,
            dof_pos=dof_pos_isaac,                # ISAAC order!
            dof_vel=dof_vel_isaac,                # ISAAC order!
            last_action=self.last_action_t,       # POLICY order (raw policy output)
            stiffness=self.stiffness_5,           # RAW; obs_builder applies log internally
        )  # (1, 10*frame), (1, 64*frame)
        self._last_policy_hist = policy_hist

        # 4. Safety checks
        if torch.isnan(obs).any() or torch.isinf(obs).any():
            self._mark_failure("NaN/Inf in obs")
            return None
        if projected_gravity[2].item() > SAFE_PROJECTED_GRAVITY_Z:
            self._mark_failure("Fall detected (projected_gravity.z > -0.707)")
        _dv_abs = dof_vel.abs()
        if _dv_abs.max().item() > SAFE_MAX_DOF_VEL:
            # Diagnostic: name the top-3 offending joints + state.
            _k = min(3, self.num_joints)
            _top = torch.topk(_dv_abs, _k)
            _detail = ", ".join(
                f"{self.joint_names[i]}={dof_vel[i].item():+.1f}" for i in _top.indices.tolist()
            )
            self._mark_failure(
                f"Max DOF vel exceeded ({_dv_abs.max().item():.1f} > {SAFE_MAX_DOF_VEL}); "
                f"top{_k}: {_detail}  (state={self.control_state})"
            )
        # Mean joint pos error only meaningful in POLICY (q_target lags the motion)
        if self.control_state == "POLICY":
            err = (dof_pos - self.q_target_t).abs().mean().item()
            if err > SAFE_MEAN_JOINT_POS_ERROR:
                self._mark_failure(f"Mean joint pos error {err:.3f} > {SAFE_MEAN_JOINT_POS_ERROR}")

        return obs

    def _mark_failure(self, reason: str):
        if self.control_state != "FAILURE":
            self.get_logger().error(f"FAILURE: {reason}")
        self.failure_detected = True

    # ============================================================== #
    # Policy inference + q_target compute
    # ============================================================== #

    def _compute_policy_q_target(self, obs: torch.Tensor) -> None:
        """Run student policy, update ``self.last_action_t`` and ``self.q_target_t``."""
        with torch.inference_mode():
            action = self.act_fn(obs, self._last_policy_hist)   # (1, num_joints)
        action = action.squeeze(0)                     # (num_joints,)
        self.last_action_t = action.detach()
        self.q_target_t = action_to_q_target(action, self.scale_t, self.offset_t)

    # ============================================================== #
    # State machine
    # ============================================================== #

    def publish_low_cmd(self):
        if self.low_state is None:
            return

        # Refresh velocity commands from joystick (every step); D-pad height and
        # LB/RB motion navigation are one-shot on latch.
        self._update_velocity_commands_from_joystick()
        self._update_base_height_from_dpad()
        self._handle_motion_navigation()

        obs = self._prepare_observation()
        time_now = self.get_clock().now().nanoseconds / 1e9

        # ---- Failure trap ----
        if self.failure_detected or obs is None:
            if self.control_state != "FAILURE":
                self.get_logger().error("Switching to FAILURE — press X to reset")
            self.control_state = "FAILURE"
            self.failure_detected = False  # consume the flag; state itself is sticky
            self.low_state = None  # force re-arming on next LowState

        # ---- Inference (only in policy-controlled states) ----
        else:
            if self.control_state in ("HANDOFF", "HOLD_HANDOFF", "RAMP_UP", "POLICY"):
                self._compute_policy_q_target(obs)

        # ---- X resets to IDLE from anywhere ----
        if self.remote_controller.X.latch:
            self.get_logger().info("X pressed — resetting to IDLE")
            self.control_state = "IDLE"
            self.last_action_t.zero_()
            self.obs_builder.reset()
            self.q_target_t = self.default_joint_pos_t.clone()

        # ---- State machine: compute q_target + progress (for PD ramp) ----
        q_target = None
        progress = 0.0
        cur_dof = self.dof_pos_t if self.dof_pos_t is not None else self.default_joint_pos_t

        if self.control_state == "FAILURE":
            q_target = cur_dof
        elif self.control_state == "IDLE":
            q_target = cur_dof
            if self.remote_controller.A.latch:
                self.get_logger().info("A pressed: IDLE -> NEUTRAL")
                self.control_state = "NEUTRAL"
                self.state_timer_start = time_now
                self.q_start_transition = cur_dof.clone()
        elif self.control_state == "NEUTRAL":
            elapsed = time_now - self.state_timer_start
            progress = min(elapsed / DURATION_NEUTRAL, 1.0)
            q_target = (1.0 - progress) * self.q_start_transition + progress * self.default_joint_pos_t
            if progress >= 1.0:
                self.control_state = "HOLD_NEUTRAL"
                self.get_logger().info("NEUTRAL complete — lower robot, press A to start HANDOFF")
        elif self.control_state == "HOLD_NEUTRAL":
            q_target = self.default_joint_pos_t
            if self.remote_controller.A.latch:
                self.get_logger().info("A pressed: HOLD_NEUTRAL -> HANDOFF (policy starts)")
                self.control_state = "HANDOFF"
                self.state_timer_start = time_now
                self.q_start_transition = self.default_joint_pos_t.clone()
                # Reset obs history at policy start (matches training: episode start
                # fills the buffer with the first frame)
                self.obs_builder.reset()
        elif self.control_state == "HANDOFF":
            elapsed = time_now - self.state_timer_start
            progress = min(elapsed / DURATION_HANDOFF, 1.0)
            q_target = (1.0 - progress) * self.q_start_transition + progress * self.q_target_t
            if progress >= 1.0:
                self.control_state = "HOLD_HANDOFF"
                self.state_timer_start = time_now
                self.get_logger().info("HANDOFF complete — press A to RAMP_UP kp")
        elif self.control_state == "HOLD_HANDOFF":
            q_target = self.q_target_t
            if self.remote_controller.A.latch:
                self.get_logger().info("A pressed: HOLD_HANDOFF -> RAMP_UP")
                self.control_state = "RAMP_UP"
                self.state_timer_start = time_now
        elif self.control_state == "RAMP_UP":
            q_target = self.q_target_t
            elapsed = time_now - self.state_timer_start
            progress = min(elapsed / DURATION_RAMP_UP, 1.0)
            if progress >= 1.0:
                self.control_state = "POLICY"
                self.get_logger().info("RAMP_UP complete — POLICY has full kp/kd control")
        elif self.control_state == "POLICY":
            q_target = self.q_target_t

        self.remote_controller.reset_latches()

        # ---- Pack LowCmd (q + kp + kd per SDK slot) ----
        if q_target is None:
            return
        self._fill_motor_cmd(q_target, progress)
        self.low_cmd_msg.crc = crc.Crc(self.low_cmd_msg)
        self.low_cmd_pub.publish(self.low_cmd_msg)

    def _fill_motor_cmd(self, q_target: torch.Tensor, progress: float):
        """Write q + kp + kd for the active SDK slots based on current state.

        SOFT RAMP (real-robot-consistent handoff):
          HANDOFF / HOLD_HANDOFF : kp=KP_NEUTRAL (35), kd=KD_NEUTRAL. Policy q_target is
                                   lerped in (HANDOFF) then held (HOLD_HANDOFF) at LOW
                                   stiffness; the robot is only loosely tracking and CANNOT
                                   support itself yet, so it leans on the elastic band.
                                   ==> Do NOT release the band (key 9) during these states.
          RAMP_UP                : kp lerps KP_NEUTRAL -> the robot's full deploy kp over
                                   DURATION_RAMP_UP (kd at full deploy kd). The robot
                                   progressively takes its own weight.
          POLICY                 : full kp/kd — robot stands on its own.
                                   ==> Release the band (key 9) only here, after RAMP_UP.
        """
        # 1. q on the active slots
        apply_q_target_to_motor_cmd(self.low_cmd_msg.motor_cmd, q_target.to("cpu"), self.sdk_index)

        # 2. kp + kd based on state. Iterate over the joints in POLICY order.
        for i in range(self.num_joints):
            sdk_slot = self.sdk_index[i]
            mc = self.low_cmd_msg.motor_cmd[sdk_slot]
            kp_full = self.kp_full[i]
            kd_full = self.kd_full[i]

            if self.control_state in ("IDLE", "FAILURE"):
                mc.kp = KP_DAMPING
                mc.kd = KD_DAMPING
            elif self.control_state == "NEUTRAL":
                # IDLE -> default pose: ramp damping -> KP_NEUTRAL (gentle, no policy yet)
                mc.kp = (1.0 - progress) * KP_DAMPING + progress * KP_NEUTRAL
                mc.kd = KD_NEUTRAL
            elif self.control_state == "HOLD_NEUTRAL":
                # Hold at default pose with weak kp — no policy command yet.
                mc.kp = KP_NEUTRAL
                mc.kd = KD_NEUTRAL
            elif self.control_state in ("HANDOFF", "HOLD_HANDOFF"):
                # Soft handoff: hold LOW kp while the policy q_target is lerped in
                # (HANDOFF) and held (HOLD_HANDOFF).
                mc.kp = KP_NEUTRAL
                mc.kd = KD_NEUTRAL
            elif self.control_state == "RAMP_UP":
                # THE soft ramp: kp lerps KP_NEUTRAL -> full over DURATION_RAMP_UP (kd full).
                mc.kp = (1.0 - progress) * KP_NEUTRAL + progress * kp_full
                mc.kd = kd_full
            elif self.control_state == "POLICY":
                mc.kp = kp_full
                mc.kd = kd_full


def main(args=None):
    rclpy.init(args=args)
    node = Inference()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
