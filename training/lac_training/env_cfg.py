"""Environment configuration of the LAC training task.

One configuration serves every robot: everything that depends on the robot model (joint names,
actuators, action scale, force points, the per-joint reward terms) is filled in from the robot
specification ``lac_robots`` in :meth:`LacEnvCfg.__post_init__`.

Observation groups
------------------
``policy``       what the deployed policy observes, 10 frames of history
``policy_hist``  the same terms with 64 frames of history, input of the adaptation module
``priv``         privileged observations, input of the teacher's encoder, 5 frames
``priv_critic``  privileged observations seen by the critic only, 5 frames

Isaac Lab stores the history of a group term by term: the flat vector is
``[term 1, frames oldest..newest | term 2, frames oldest..newest | ...]``.
Joint positions and velocities are in the simulator's joint order; the previous action and the
arm reference are in policy order (see ``lac_robots``).
"""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import GaussianNoiseCfg as Gnoise
from lac_robots import RobotSpec, get_robot

from . import mdp
from .constants import ARM_REF_CMD, DATASET_CMD
from .paths import dataset_dirs
from .robot_cfg import make_robot_cfg, waist_tilt_chain

# History length of the ``policy_hist`` observation group (1.28 s at 50 Hz).
POLICY_HIST_LEN = 64

FLAT_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=5,
    num_cols=10,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 0.0),
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0),
    },
)


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=FLAT_TERRAIN_CFG,
        max_init_terrain_level=FLAT_TERRAIN_CFG.num_rows - 1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    # set from the robot specification in LacEnvCfg.__post_init__
    robot: ArticulationCfg = MISSING
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class EventCfg:
    """Domain randomization. The ``startup`` terms are drawn once per environment and kept."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.3),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    # mass added to the torso link; "asset_cfg" is added in LacEnvCfg.__post_init__
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )
    # centre of mass of the pelvis and torso links; "asset_cfg" is added in LacEnvCfg.__post_init__
    randomize_torso_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "com_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "z": (-0.02, 0.02)},
        },
    )
    randomize_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.9, 1.1),
            "damping_distribution_params": (0.9, 1.1),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    randomize_armature = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "armature_distribution_params": (0.75, 1.25),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.1, 0.1), "velocity_range": (-0.1, 0.1)},
    )


@configclass
class CommandsCfg:
    # The robot-dependent fields and the dataset directories are set in LacEnvCfg.__post_init__.
    dataset = mdp.DatasetCommandCfg(
        asset_name="robot",
        # the commands follow the dataset frame by frame; they are never resampled on a timer
        resampling_time_range=(1.0e9, 1.0e9),
        entries_per_episode=2,
        velocity_ranges=mdp.VelocityRanges(
            lin_vel_x=(-0.5, 0.5),
            lin_vel_y=(-0.5, 0.5),
            ang_vel_z=(-0.5, 0.5),
        ),
        stand_command_ratio=0.4,
        # force ladder: 11 bins of 5 N from 15 N to 70 N
        force_peak_bin_edges=tuple(float(x) for x in range(15, 71, 5)),
        force_peak_min_bin=0,
        force_peak_max_bin=0,
        # couple ladder: one wide bin for the weak couples, then 1 N m steps up to 10 N m
        # (sums above 5 N m only occur with a couple on both hands)
        couple_peak_bin_edges=(0.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0),
        couple_peak_min_bin=0,
        couple_peak_max_bin=0,
        # overridden by the train / play scripts to entries_per_episode * num_envs
        active_buffer_size=8192,
        swap_interval_steps=3200,
        swap_files_per_source=(42, 18),
        file_cache_capacity=120,
        file_cache_prewarm=False,
        stiffness_sampling_enabled=True,
        stiffness_sampling_temperature=3.0,
        location_sampling_enabled=True,
        location_sampling_alpha=0.5,
        sampling_uniform_floor=0.1,
    )
    arm_reference = mdp.ArmReferenceCommandCfg(
        main_command_name=DATASET_CMD,
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=False,
    )


@configclass
class ActionsCfg:
    # Joint position targets around the default pose, in policy order. The PD target is
    # delayed by 0 or 1 control step (0 or 20 ms), drawn per episode. Joint names and
    # per-joint scale are set in LacEnvCfg.__post_init__.
    joint_pos = mdp.DelayedJointPositionActionCfg(
        asset_name="robot",
        preserve_order=True,
        use_default_offset=True,
        min_delay=0,
        max_delay=1,
    )


@configclass
class PolicyTermsCfg(ObsGroup):
    """Terms of the deployable observation. One frame has ``robot.policy_frame_dim`` entries."""

    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Gnoise(mean=0.0, std=0.10))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Gnoise(mean=0.0, std=0.02))
    command_lin_vel = ObsTerm(func=mdp.command_lin_vel, params={"command_name": DATASET_CMD})
    command_ang_vel = ObsTerm(func=mdp.command_ang_vel, params={"command_name": DATASET_CMD})
    command_waist = ObsTerm(func=mdp.command_waist, params={"command_name": DATASET_CMD})
    command_base_height = ObsTerm(func=mdp.command_base_height, params={"command_name": DATASET_CMD})
    arm_reference = ObsTerm(func=mdp.arm_reference, params={"command_name": ARM_REF_CMD})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Gnoise(mean=0.0, std=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Gnoise(mean=0.0, std=0.3))
    last_action = ObsTerm(func=mdp.last_action)
    stiffness = ObsTerm(func=mdp.stiffness_command, params={"command_name": DATASET_CMD})


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(PolicyTermsCfg):
        def __post_init__(self):
            self.history_length = 10
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class PolicyHistCfg(PolicyTermsCfg):
        """Same terms as ``policy`` with a longer history; noise is drawn independently."""

        def __post_init__(self):
            self.history_length = POLICY_HIST_LEN
            self.enable_corruption = True
            self.concatenate_terms = True

    policy_hist: PolicyHistCfg = PolicyHistCfg()

    @configclass
    class PrivCfg(ObsGroup):
        """Privileged observations (no noise). The ``compliant_*`` terms are the part of the
        targets that is caused by the external load; the reference part is in ``policy``."""

        base_orientation = ObsTerm(func=mdp.root_quat_w)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        external_wrench = ObsTerm(func=mdp.external_wrench, params={"command_name": DATASET_CMD})
        compliant_base_velocity = ObsTerm(func=mdp.compliant_base_velocity, params={"command_name": DATASET_CMD})
        compliant_height_offset = ObsTerm(func=mdp.compliant_height_offset, params={"command_name": DATASET_CMD})
        compliant_arm_offset = ObsTerm(
            func=mdp.compliant_arm_offset,
            params={"command_name": DATASET_CMD, "arm_command_name": ARM_REF_CMD},
        )
        compliant_waist_offset = ObsTerm(func=mdp.compliant_waist_offset, params={"command_name": DATASET_CMD})

        def __post_init__(self):
            self.history_length = 5
            self.concatenate_terms = True

    priv: PrivCfg = PrivCfg()

    @configclass
    class PrivCriticCfg(ObsGroup):
        """Stand / walk label, for the critic only."""

        walk_mode = ObsTerm(func=mdp.walk_mode, params={"command_name": DATASET_CMD})

        def __post_init__(self):
            self.history_length = 5
            self.concatenate_terms = True

    priv_critic: PrivCriticCfg = PrivCriticCfg()


def arm_tracking_reward_names(robot: RobotSpec) -> list[str]:
    """Names of the per-arm-joint tracking reward terms, in policy order of the arm joints."""
    return [f"tracking_arm_joint_{i}" for i in range(robot.num_arm_ref)]


def upper_body_reward_names(robot: RobotSpec) -> list[str]:
    """Reward terms that concern the arms; the runner logs their sum separately."""
    return arm_tracking_reward_names(robot) + [
        "penalty_upper_body_torques",
        "penalty_upper_body_dof_vel",
        "penalty_upper_body_dof_acc",
        "penalty_upper_body_action_rate",
        "limits_upper_body_dof_pos",
        "limits_upper_body_dof_vel",
        "limits_upper_body_torque",
    ]


def make_rewards_cfg(robot: RobotSpec) -> dict[str, RewTerm]:
    """Reward terms, in evaluation order. The lower body is legs plus waist, the upper body the arms."""
    ds = DATASET_CMD
    lower_joints = SceneEntityCfg("robot", joint_names=list(robot.leg_joint_names + robot.waist_joint_names))
    upper_joints = SceneEntityCfg("robot", joint_names=list(robot.arm_joint_names))
    num_lower = len(robot.leg_joint_names) + len(robot.waist_joint_names)
    feet = list(robot.foot_links)

    def feet_bodies() -> SceneEntityCfg:
        return SceneEntityCfg("robot", body_names=feet)

    def feet_contacts() -> SceneEntityCfg:
        return SceneEntityCfg("contact_forces", body_names=feet)

    def torso_body() -> SceneEntityCfg:
        return SceneEntityCfg("robot", body_names=[robot.torso_link])

    r: dict[str, RewTerm] = {}

    # -- tracking of the compliant targets --
    vel_params = {"command_name": ds, "sigma": 0.05, "ema_alpha": 0.2}
    r["tracking_lin_vel_x"] = RewTerm(func=mdp.tracking_lin_vel_x, weight=3.0, params=dict(vel_params))
    r["tracking_lin_vel_y"] = RewTerm(func=mdp.tracking_lin_vel_y, weight=3.0, params=dict(vel_params))
    r["tracking_ang_vel"] = RewTerm(func=mdp.tracking_ang_vel, weight=3.0, params=dict(vel_params))
    for i, (name, joint) in enumerate(zip(arm_tracking_reward_names(robot), robot.arm_joint_names)):
        r[name] = RewTerm(
            func=mdp.tracking_arm_joint,
            weight=0.4,
            params={
                "command_name": ds,
                "sigma": 0.1,
                "joint_index": i,
                "asset_cfg": SceneEntityCfg("robot", joint_names=[joint]),
            },
        )
    r["tracking_base_height"] = RewTerm(
        func=mdp.tracking_base_height, weight=2.0, params={"command_name": ds, "sigma": 0.01, "deadband": 0.02}
    )
    r["tracking_waist"] = RewTerm(
        func=mdp.tracking_waist,
        weight=0.4,
        params={
            "command_name": ds,
            "sigma": 0.1,
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(robot.waist_joint_names), preserve_order=True),
        },
    )

    # -- gait and base --
    r["penalty_short_stride"] = RewTerm(
        func=mdp.penalty_short_stride,
        weight=-5.0,
        params={"command_name": ds, "min_period": 0.5, "sensor_cfg": feet_contacts()},
    )
    r["penalty_lin_vel_z"] = RewTerm(func=mdp.penalty_lin_vel_z, weight=-2.0, params={"command_name": ds})
    r["penalty_ang_vel_xy"] = RewTerm(func=mdp.penalty_ang_vel_xy, weight=-0.05)
    r["penalty_orientation"] = RewTerm(func=mdp.penalty_orientation, weight=-1.5)
    # Target of the torso orientation: upright, or, when the waist can tilt the torso (waist roll /
    # pitch joints), the orientation the compliant waist targets give on an upright pelvis.
    torso_ori_params = {"asset_cfg": torso_body()}
    chain = waist_tilt_chain(robot)
    if chain is not None:
        torso_ori_params.update({"command_name": ds, "waist_chain": chain})
    r["penalty_torso_orientation"] = RewTerm(func=mdp.penalty_torso_orientation, weight=-1.0, params=torso_ori_params)
    r["penalty_ang_vel_xy_torso"] = RewTerm(
        func=mdp.penalty_ang_vel_xy_torso, weight=-1.0, params={"asset_cfg": torso_body()}
    )

    # -- joint-level regularization --
    r["penalty_lower_body_torques"] = RewTerm(
        func=mdp.penalty_joint_torques, weight=-1e-5, params={"asset_cfg": lower_joints.copy()}
    )
    r["penalty_lower_body_dof_vel"] = RewTerm(
        func=mdp.penalty_joint_vel, weight=-1e-3, params={"asset_cfg": lower_joints.copy()}
    )
    r["penalty_lower_body_dof_acc"] = RewTerm(
        func=mdp.penalty_joint_acc, weight=-2.5e-7, params={"asset_cfg": lower_joints.copy()}
    )
    r["penalty_lower_body_action_rate"] = RewTerm(
        func=mdp.penalty_action_rate, weight=-0.1, params={"action_start": 0, "action_end": num_lower}
    )
    r["penalty_upper_body_torques"] = RewTerm(
        func=mdp.penalty_joint_torques, weight=-1e-5, params={"asset_cfg": upper_joints.copy()}
    )
    r["penalty_upper_body_dof_vel"] = RewTerm(
        func=mdp.penalty_joint_vel, weight=-1e-3, params={"asset_cfg": upper_joints.copy()}
    )
    r["penalty_upper_body_dof_acc"] = RewTerm(
        func=mdp.penalty_joint_acc, weight=-2.5e-7, params={"asset_cfg": upper_joints.copy()}
    )
    r["penalty_upper_body_action_rate"] = RewTerm(
        func=mdp.penalty_action_rate, weight=-0.1, params={"action_start": num_lower, "action_end": None}
    )
    r["limits_lower_body_dof_pos"] = RewTerm(
        func=mdp.penalty_joint_pos_limits, weight=-5.0, params={"asset_cfg": lower_joints.copy()}
    )
    r["limits_upper_body_dof_pos"] = RewTerm(
        func=mdp.penalty_joint_pos_limits, weight=-5.0, params={"asset_cfg": upper_joints.copy()}
    )
    r["limits_upper_body_dof_vel"] = RewTerm(
        func=mdp.penalty_joint_vel_limits, weight=-5.0, params={"asset_cfg": upper_joints.copy()}
    )
    r["limits_upper_body_torque"] = RewTerm(
        func=mdp.penalty_joint_torque_limits,
        weight=-0.1,
        params={"soft_ratio": 0.9, "asset_cfg": upper_joints.copy()},
    )

    # -- feet --
    r["penalty_feet_slip"] = RewTerm(
        func=mdp.penalty_feet_slip,
        weight=-0.2,
        params={
            "command_name": ds,
            "sensor_cfg": feet_contacts(),
            "asset_cfg": feet_bodies(),
            "stance_scale": 10.0,
        },
    )
    r["penalty_feet_ori"] = RewTerm(func=mdp.penalty_feet_ori, weight=-2.0, params={"asset_cfg": feet_bodies()})
    r["penalty_feet_height"] = RewTerm(
        func=mdp.penalty_feet_height,
        weight=-5.0,
        params={"command_name": ds, "target_height": 0.12, "asset_cfg": feet_bodies()},
    )
    # the swing height is free inside [0.08, 0.12] m
    r["feet_swing_height_min"] = RewTerm(
        func=mdp.feet_swing_height_min,
        weight=1.0,
        params={"command_name": ds, "min_height": 0.08, "asset_cfg": feet_bodies()},
    )
    r["penalty_feet_swing_height_max"] = RewTerm(
        func=mdp.penalty_feet_swing_height_max,
        weight=-15.0,
        params={"command_name": ds, "max_height": 0.12, "asset_cfg": feet_bodies()},
    )
    r["penalty_close_feet_xy"] = RewTerm(
        func=mdp.penalty_close_feet_xy, weight=-10.0, params={"threshold": 0.17, "asset_cfg": feet_bodies()}
    )
    r["feet_heading_alignment"] = RewTerm(
        func=mdp.feet_heading_alignment, weight=-0.25, params={"asset_cfg": feet_bodies()}
    )
    r["penalty_diff_feet_air_time"] = RewTerm(
        func=mdp.penalty_diff_feet_air_time, weight=-5.0, params={"sensor_cfg": feet_contacts()}
    )
    r["penalty_contact_mode"] = RewTerm(
        func=mdp.penalty_contact_mode, weight=-4.0, params={"command_name": ds, "sensor_cfg": feet_contacts()}
    )
    r["penalty_hip_pos"] = RewTerm(
        func=mdp.penalty_hip_pos,
        weight=-2.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(robot.hip_roll_yaw_joints))},
    )
    r["penalty_ankle_roll"] = RewTerm(
        func=mdp.penalty_ankle_roll,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(robot.ankle_roll_joints))},
    )
    r["penalty_negative_knee_joint"] = RewTerm(
        func=mdp.penalty_negative_knee_joint,
        weight=-1.0,
        params={"threshold": 0.1, "asset_cfg": SceneEntityCfg("robot", joint_names=list(robot.knee_joints))},
    )

    r["energy"] = RewTerm(func=mdp.energy, weight=-2e-5)
    # Survival is rewarded per step instead of penalizing termination: a large terminal
    # penalty makes giving up the best choice once a fall looks unavoidable.
    r["alive"] = RewTerm(func=mdp.is_alive, weight=5.0)
    r["termination"] = RewTerm(func=mdp.termination_penalty, weight=0.0)
    return r


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.2})
    # contact on the torso link; "sensor_cfg" is added in LacEnvCfg.__post_init__
    base_contact = DoneTerm(func=mdp.illegal_contact, params={"threshold": 5.0})


@configclass
class CurriculumCfg:
    terrain_levels = CurrTerm(func=mdp.terrain_levels, params={"command_name": DATASET_CMD})
    # "reward_arm_joints" is added in LacEnvCfg.__post_init__
    force_peak_max_bin = CurrTerm(
        func=mdp.load_peak_bins,
        params={
            "command_name": DATASET_CMD,
            "reward_lin_x": "tracking_lin_vel_x",
            "reward_lin_y": "tracking_lin_vel_y",
            "reward_ang": "tracking_ang_vel",
            "xy_reward_ratio": 0.85,
            "ang_reward_ratio": 0.7,
            "arm_reward_ratio": 0.7,
        },
    )
    couple_peak_max_bin = CurrTerm(func=mdp.couple_peak_max_bin, params={"command_name": DATASET_CMD})


@configclass
class LacEnvCfg(ManagerBasedRLEnvCfg):
    """Training environment. Subclasses select the robot."""

    robot_name: str = MISSING

    scene: SceneCfg = SceneCfg(num_envs=8192, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        robot = get_robot(self.robot_name)

        self.decimation = 4
        # two dataset trajectories of 10 s each per episode
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # -- robot --
        self.scene.robot = make_robot_cfg(robot).replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.terrain.terrain_generator.curriculum = True

        self.actions.joint_pos.joint_names = list(robot.joint_names)
        self.actions.joint_pos.scale = dict(zip(robot.joint_names, robot.action_scale))

        ds = self.commands.dataset
        ds.dataset_dirs = dataset_dirs(robot.name)
        ds.arm_joint_names = list(robot.arm_joint_names)
        ds.waist_joint_names = list(robot.waist_joint_names)
        ds.force_point_names = list(robot.force_point_names)
        ds.force_point_links = list(robot.force_point_links)
        ds.force_point_groups = list(robot.force_point_group_index)
        ds.hand_slots = list(robot.hand_slots)
        self.commands.arm_reference.num_arm_joints = robot.num_arm_ref

        self.events.add_base_mass.params["asset_cfg"] = SceneEntityCfg("robot", body_names=robot.torso_link)
        self.events.randomize_torso_com.params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names=[robot.pelvis_link, robot.torso_link]
        )
        self.terminations.base_contact.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=[robot.torso_link]
        )

        self.rewards = make_rewards_cfg(robot)
        self.curriculum.force_peak_max_bin.params["reward_arm_joints"] = arm_tracking_reward_names(robot)


@configclass
class LacPlayEnvCfg(LacEnvCfg):
    """Smaller scene for looking at a trained policy."""

    def __post_init__(self):
        super().__post_init__()
        robot = get_robot(self.robot_name)
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.dataset.debug_vis = True
        self.viewer = ViewerCfg(
            eye=(3.0, 2.5, 1.2),
            lookat=(0.0, 0.0, 0.35),
            origin_type="asset_body",
            asset_name="robot",
            body_name=robot.torso_link,
        )


@configclass
class G1_23dofEnvCfg(LacEnvCfg):
    robot_name: str = "g1_23dof"


@configclass
class G1_23dofPlayEnvCfg(LacPlayEnvCfg):
    robot_name: str = "g1_23dof"


@configclass
class G1_29dofEnvCfg(LacEnvCfg):
    robot_name: str = "g1_29dof"


@configclass
class G1_29dofPlayEnvCfg(LacPlayEnvCfg):
    robot_name: str = "g1_29dof"
