# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Derived from the RSL-RL play script of Isaac Lab.

"""Run a trained LAC policy in the training environment.

    python play.py --task LAC-G1-23dof-v0 --checkpoint <model_adapt_final.pt>              # student
    python play.py --task LAC-G1-23dof-v0 --checkpoint <model_train_final.pt> --phase train  # teacher

The environment plays dataset trajectories as in training: external forces and couples are
applied to the robot and drawn in the viewer (forces yellow, couples purple). Observation noise,
control delay and the start-up randomization stay active unless ``--clean`` is given. All bins
of the load curriculum are open.

Also loads a checkpoint exported for deployment (``checkpoints/lac_<robot>.pt``).
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Run a trained LAC policy.")
parser.add_argument("--task", type=str, default="LAC-G1-23dof-v0", help="Name of the task.")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to the checkpoint.")
parser.add_argument(
    "--phase",
    type=str,
    default="adapt",
    choices=["train", "adapt", "finetune"],
    help="train: run the teacher (uses privileged observations); adapt / finetune: run the student.",
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments.")
parser.add_argument("--seed", type=int, default=None, help="Seed of the environment.")
parser.add_argument("--clean", action="store_true", default=False, help="No observation noise and no control delay.")
parser.add_argument("--max_steps", type=int, default=None, help="Stop after this many steps.")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real time, if possible.")
parser.add_argument("--video", action="store_true", default=False, help="Record a video.")
parser.add_argument("--video_length", type=int, default=1000, help="Length of the recorded video (in steps).")
parser.add_argument("--video_dir", type=str, default="videos", help="Directory of the recorded video.")
AppLauncher.add_app_launcher_args(parser)
args_cli, _unknown_args = parser.parse_known_args()
if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + _unknown_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import lac_training  # noqa: F401, E402  (registers the tasks)
from lac_training.rl import ThreePhaseRunner, train_cfg  # noqa: E402


def main():
    env_cfg = load_cfg_from_registry(args_cli.task, "play_env_cfg_entry_point")
    env_cfg.sim.device = args_cli.device
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
    if args_cli.clean:
        env_cfg.observations.policy.enable_corruption = False
        env_cfg.observations.policy_hist.enable_corruption = False
        env_cfg.actions.joint_pos.max_delay = 0

    # Size the trajectory buffer for the small number of environments: fewer files per swap
    # event, a small file cache, and a new batch of trajectories every episode.
    n = int(env_cfg.scene.num_envs)
    dataset_cfg = env_cfg.commands.dataset
    dataset_cfg.active_buffer_size = n * int(dataset_cfg.entries_per_episode)
    n_force, n_couple = dataset_cfg.swap_files_per_source
    dataset_cfg.swap_files_per_source = (min(n_force, max(1, (3 * n) // 4)), min(n_couple, max(1, n // 4)))
    dataset_cfg.file_cache_capacity = max(16, 2 * sum(dataset_cfg.swap_files_per_source))
    dataset_cfg.swap_interval_steps = max(1, int(env_cfg.episode_length_s / (env_cfg.sim.dt * env_cfg.decimation)))
    # show the whole dataset
    dataset_cfg.force_peak_max_bin = len(dataset_cfg.force_peak_bin_edges) - 2
    dataset_cfg.couple_peak_max_bin = len(dataset_cfg.couple_peak_bin_edges) - 2

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.abspath(args_cli.video_dir),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print(f"[INFO] Recording a video to {video_kwargs['video_folder']}.")
        env = gym.wrappers.RecordVideo(env, **video_kwargs)
    env = RslRlVecEnvWrapper(env)

    runner = ThreePhaseRunner(env, train_cfg(phase=args_cli.phase), log_dir=None, device=args_cli.device)
    print(f"[INFO]: Loading model checkpoint from: {args_cli.checkpoint}", flush=True)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    dt = env.unwrapped.step_dt
    obs = env.get_observations()
    step = 0
    num_terminated = 0
    num_timed_out = 0
    while simulation_app.is_running():
        start = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, extras = env.step(actions)
        timed_out = extras["time_outs"].bool() if "time_outs" in extras else torch.zeros_like(dones, dtype=torch.bool)
        num_timed_out += int(timed_out.sum())
        num_terminated += int((dones.bool() & ~timed_out).sum())
        step += 1
        if args_cli.max_steps is not None and step >= args_cli.max_steps:
            break
        if args_cli.video and step >= args_cli.video_length:
            break
        sleep_time = dt - (time.time() - start)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    print(
        f"[INFO] {step} steps with {env.num_envs} environments: {num_terminated} episodes ended by a termination "
        f"(the robot fell), {num_timed_out} by time-out.",
        flush=True,
    )
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
