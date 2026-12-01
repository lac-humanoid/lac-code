"""Layout of the data written by lac_datagen: keys, file names and their description.

Three kinds of files exist:

* an **episode** (:func:`lac_datagen.solver.solve_entry`): a dictionary of arrays, in the
  *dataset* layout (what training needs) or the *full* layout (adds intermediate quantities);
* a **shard file** (:mod:`lac_datagen.generate`): the episodes of one shard, stacked;
* a **dataset file** (:mod:`lac_datagen.merge`): the same, regrouped over shards for training,
  next to a ``manifest.npz`` (:mod:`lac_datagen.manifest`).
"""

from __future__ import annotations

import re
from typing import List, Sequence, Tuple

EPISODE_LAYOUT_README = """
Episode layout of lac_datagen. T = n_frames, N = number of force points, G = number of
stiffness groups, vectors are (x, y, z).

Reference and solution, per frame:
  cmd_vx, cmd_vy, cmd_base_ang_vel_yaw, cmd_base_height [T]
      commanded base velocity (body frame) and height of the reference.
  sol_vx, sol_vy, sol_base_ang_vel_yaw, sol_base_height [T]
      the same quantities of the solved motion.
  <joint>, <joint>_velocity [T]          reference joint position and velocity.
  sol_<joint>, sol_<joint>_velocity [T]  solved joint position and velocity.

External load, per frame and force point:
  F_ext_base[T, N, 3], tau_ext_base[T, N, 3]
      force, and torque about the link centre of mass (moment of the force plus the free
      couple), in the base frame of the solved motion. This is the wrench to apply in simulation.
  F_ext_world, tau_ext_world [T, N, 3]     the same in the world frame.         (full layout)
  F_drive_world, tau_drive_world [T, N, 3] spring-damper wrench of the admittance. (full layout)
  tau_virt_world[T, N, 3]   virtual torque of the chain filter that drives the
                            angular admittance.                                  (full layout)
  couple_world[T, N, 3]     free couple.                                         (full layout)
  robot_displacement[T, N, 3]  F_ext_world / K_robot_lin.                        (full layout)
  time_profile[T]           envelope of the event, shared by all force points.   (full layout)

Force points:
  force_point_names[N], force_point_link_names[N]   slot names and body names.
  active_mask[N]            force points that carry a load in this episode. Inactive force
                            points have zeros in all per-frame arrays.
  force_point_group_names[G], force_point_group_idx[N]   stiffness groups.
  force_point_com_local[N, 3], p_app_link_frame[N, 3]    centre of mass and application
                            point in the link frame.                             (full layout)
  peak_force[N], peak_torque[N], final_per_slot_scale[N], decay_iter_used        (full layout)

Stiffness command:
  K_robot_lin_per_group[G]  commanded linear stiffness [N/m].
  K_robot_ang_per_group[G]  commanded angular stiffness [N m/rad]; 0 for a group without an
                            angular channel (torso).
  group_active_mask[G]      groups with at least one active force point.
  K_env_lin[N]              stiffness of the force field that generated each force [N/m].

Event timing:
  shared_rest_period, shared_ramp_up_duration, shared_hold_duration,
  shared_ramp_down_duration [s], shared_event_start_idx [frame].

Provenance:
  library_entry_id, library_idx, library_source_clip, library_source_frame, omomo_filter
      the contact-library entry and the filter the library was read with.
  rng_seed, rng_restart_index
      the attempt is reproduced by SeedSequence([rng_seed, shard_id, rng_restart_index]).
  couple_only               1 for an episode of pure couples, 0 for an episode of forces.
  remaining scalars         solver settings the episode was generated with.
""".strip()


SHARD_LAYOUT_README = """
Shard file of lac_datagen. B = batch_size = number of episodes in this file.
Every episode key is stacked along a leading axis of size B: per-frame arrays are (B, T, ...),
per-force-point arrays (B, N, ...), scalars (B,).
  ik_seed_used[B]          index of the accepted attempt of each episode.
  sequential_local_idx[B]  index of the contact-library entry of each episode.
One value per file: dataset_shard_id, num_shards, omomo_filter, library_path, library_paths,
max_seeds_per_entry. The attempt of an episode is reproduced by
SeedSequence([rng_seed, dataset_shard_id, rng_restart_index]) with
rng_restart_index = sequential_local_idx * max_seeds_per_entry + ik_seed_used.
""".strip() + "\n\n" + EPISODE_LAYOUT_README

DATASET_LAYOUT_README = """
Dataset file of lac_datagen. B = batch_size = number of episodes in this file.
Every episode key is stacked along a leading axis of size B: per-frame arrays are (B, T, ...),
per-force-point arrays (B, N, ...), scalars (B,).
  ik_seed_used[B]          index of the accepted attempt of each episode.
  sequential_local_idx[B]  index of the contact-library entry of each episode.
One value per file: num_shards, omomo_filter, library_paths (file names), max_seeds_per_entry.
The attempt of an episode is reproduced by
SeedSequence([rng_seed, sequential_local_idx % num_shards, rng_restart_index]) with
rng_restart_index = sequential_local_idx * max_seeds_per_entry + ik_seed_used.
""".strip() + "\n\n" + EPISODE_LAYOUT_README

EPISODE_LAYOUT_VERSION = "lac_episode"
EPISODE_FULL_LAYOUT_VERSION = "lac_episode_full"
SHARD_LAYOUT_VERSION = "lac_shard"
DATASET_LAYOUT_VERSION = "lac_dataset"

# Keys of an episode stored in dataset shards (the full layout has more, see
# EPISODE_LAYOUT_README).
_DATASET_KEYS: Tuple[str, ...] = (
    "layout_version",
    "format_readme",
    "cmd_vx",
    "cmd_vy",
    "cmd_base_ang_vel_yaw",
    "cmd_base_height",
    "sol_vx",
    "sol_vy",
    "sol_base_ang_vel_yaw",
    "sol_base_height",
    "fps",
    "n_frames",
    "force_point_names",
    "force_point_link_names",
    "active_mask",
    "force_point_group_names",
    "force_point_group_idx",
    "K_robot_lin_per_group",
    "K_robot_ang_per_group",
    "group_active_mask",
    "K_env_lin",
    "F_ext_base",
    "tau_ext_base",
    "shared_rest_period",
    "shared_ramp_up_duration",
    "shared_hold_duration",
    "shared_ramp_down_duration",
    "shared_event_start_idx",
    "library_entry_id",
    "library_idx",
    "library_source_clip",
    "library_source_frame",
    "omomo_filter",
    "chain_k_r_max",
    "chain_tau_virt_eval",
    "min_train_sum_peak_n",
    "chain_kappa",
    "chain_k_r_min",
    "chain_dtheta_max",
    "hand_with_force_position_weight",
    "hand_with_force_orientation_weight",
    "pelvis_position_weight",
    "pelvis_orientation_weight",
    "drive_ext_tau_threshold",
    "admit_damping_ratio",
    "posture_waist_yaw_weight",
    "rng_seed",
    "rng_restart_index",
    "force_event_peak_limit",
    "couple_only",
    "couple_mag_sample_max",
    "couple_mag_max",
    "couple_sum_peak_limit",
    "couple_min_train_sum_peak",
    "couple_twist_bias_p",
    "couple_twist_cone_deg",
)


def dataset_keys(joint_names: Sequence[str]) -> List[str]:
    """Keys of an episode in the dataset layout, in storage order."""
    keys = list(_DATASET_KEYS)
    for name in joint_names:
        keys.extend([name, f"{name}_velocity", f"sol_{name}", f"sol_{name}_velocity"])
    return keys


# Keys of a shard file that hold one value per file rather than one per episode.
FILE_LEVEL_KEYS = (
    "format_readme", "layout_version", "batch_size", "dataset_shard_id", "num_shards",
    "omomo_filter", "library_path", "library_paths", "max_seeds_per_entry",
)

MANIFEST_NAME = "manifest.npz"
SHARD_FILE_RE = re.compile(r"episodes_shard(\d+)_part(\d+)\.npz$")
ABANDONED_FILE_RE = re.compile(r"abandoned_shard(\d+)\.txt$")


def shard_file_name(shard_id: int, part_idx: int) -> str:
    return f"episodes_shard{int(shard_id):05d}_part{int(part_idx):04d}.npz"


def shard_file_glob(shard_id: int) -> str:
    """Glob pattern of all episode files of one shard."""
    return f"episodes_shard{int(shard_id):05d}_part*.npz"


def abandoned_file_name(shard_id: int) -> str:
    return f"abandoned_shard{int(shard_id):05d}.txt"


def dataset_file_name(index: int) -> str:
    return f"episodes_{int(index):05d}.npz"
