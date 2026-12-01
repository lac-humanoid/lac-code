# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Derived from the RSL-RL training script of Isaac Lab.

"""Train one phase of the LAC policy.

    python train.py --task LAC-G1-23dof-v0 --phase train --headless
    python train.py --task LAC-G1-23dof-v0 --phase adapt --resume_path <model_train_final.pt> --headless

One process runs one phase; ``run_pipeline.sh`` chains train -> adapt (-> finetune) and
handles multi-GPU launches and resuming.

``--resume_path`` behaves in two ways, decided by the phase stored in the checkpoint:

* checkpoint of an earlier phase: only the weights are loaded and the phase starts at iteration 0
  (``adapt`` needs a ``train`` checkpoint, ``finetune`` an ``adapt`` checkpoint);
* checkpoint of the same phase: the phase is resumed. Iteration, optimizers and schedules
  continue, the load curriculum starts from the bins stored in the checkpoint, and for the
  train phase the environments are desynchronized again before training continues.

Multi-GPU: launch with ``torchrun --nproc_per_node=<N> train.py ... --distributed``. Rank ``r``
uses ``cuda:(r + LAC_GPU_OFFSET)``. Do not pass ``--seed`` in that case if you want each rank to
sample different trajectories (each rank then seeds its trajectory sampler from OS entropy).
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train one phase of the LAC policy.")
parser.add_argument("--task", type=str, default="LAC-G1-23dof-v0", help="Name of the task.")
parser.add_argument(
    "--phase",
    type=str,
    default="train",
    choices=["train", "adapt", "finetune"],
    help="train: teacher; adapt: adaptation module only; finetune: student. See the module docstring.",
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments (per GPU).")
parser.add_argument("--iterations", type=int, default=None, help="Length of this phase in iterations.")
parser.add_argument("--seed", type=int, default=None, help="Seed of the environment.")
parser.add_argument("--save_interval", type=int, default=None, help="Iterations between checkpoints (default 500).")
parser.add_argument(
    "--resume_path",
    type=str,
    default=None,
    help="Checkpoint to load: of the previous phase (weights only) or of this phase (resume). "
    "Required for adapt and finetune.",
)
parser.add_argument(
    "--unlock_curriculum",
    action="store_true",
    default=False,
    help="Open all bins of the load curriculum from the start (adapt and finetune always do).",
)
parser.add_argument("--force_peak_max_bin", type=int, default=None, help="Highest force bin open at the start.")
parser.add_argument("--couple_peak_max_bin", type=int, default=None, help="Highest couple bin open at the start.")
parser.add_argument(
    "--file_cache_capacity",
    type=int,
    default=None,
    help="Trajectory files each process keeps in host memory (default 120). Changes only the memory "
    "use and how often files are read from disk, not which trajectories are drawn.",
)
parser.add_argument(
    "--no_resume_desync",
    action="store_true",
    default=False,
    help="When resuming a train phase, do not desynchronize the environments first.",
)
parser.add_argument(
    "--log_dir",
    type=str,
    default=None,
    help="Run directory. Default: logs/<task>/<time>_<phase> under the current directory.",
)
parser.add_argument("--distributed", action="store_true", default=False, help="Run training with multiple GPUs.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
AppLauncher.add_app_launcher_args(parser)
args_cli, _unknown_args = parser.parse_known_args()

if args_cli.phase in ("adapt", "finetune") and args_cli.resume_path is None:
    parser.error(f"--phase {args_cli.phase} requires --resume_path")

_local_rank = 0
if args_cli.distributed:
    _local_rank = int(os.getenv("LOCAL_RANK", "0"))
    # The device must be the one the runner and the PPO DistributedDataParallel wrappers bind to.
    args_cli.device = f"cuda:{_local_rank + int(os.getenv('LAC_GPU_OFFSET', '0'))}"
    if args_cli.seed is not None:
        args_cli.seed = args_cli.seed + _local_rank * 1000
# True in a single-process run and on rank 0. All ranks get the same --log_dir, so files that
# exist once per run are written by rank 0 only.
_is_rank0 = _local_rank == 0

if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + _unknown_args

# In a distributed run the launcher takes the GPU from LOCAL_RANK and ignores the device argument.
if args_cli.distributed:
    os.environ["LOCAL_RANK"] = args_cli.device.split(":")[1]
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
if args_cli.distributed:
    os.environ["LOCAL_RANK"] = str(_local_rank)

"""Rest everything follows."""

from datetime import datetime  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.utils.dict import print_dict  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import lac_training  # noqa: F401, E402  (registers the tasks)
from lac_robots import get_robot  # noqa: E402
from lac_training.constants import DATASET_CMD  # noqa: E402
from lac_training.env_cfg import upper_body_reward_names  # noqa: E402
from lac_training.rl import ThreePhaseRunner, read_checkpoint_meta, train_cfg  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

# default phase lengths in iterations
DEFAULT_ITERATIONS = {"train": 20000, "adapt": 10000, "finetune": 5000}


def main():
    env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
    env_cfg.sim.device = args_cli.device
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    dataset_cfg = env_cfg.commands.dataset

    cfg = train_cfg(phase=args_cli.phase)
    cfg["runner"]["max_iterations"] = (
        int(args_cli.iterations) if args_cli.iterations is not None else DEFAULT_ITERATIONS[args_cli.phase]
    )
    if args_cli.save_interval is not None:
        cfg["runner"]["save_interval"] = int(args_cli.save_interval)
    cfg["runner"]["reward_groups"] = {"upper_body": upper_body_reward_names(get_robot(env_cfg.robot_name))}

    # Environment e plays the buffer slots {e + k * num_envs}, so the buffer size follows the
    # number of environments. With several GPUs every rank has its own buffer.
    dataset_cfg.active_buffer_size = int(env_cfg.scene.num_envs) * int(dataset_cfg.entries_per_episode)
    if args_cli.file_cache_capacity is not None:
        if args_cli.file_cache_capacity < 1:
            parser.error("--file_cache_capacity must be at least 1")
        dataset_cfg.file_cache_capacity = int(args_cli.file_cache_capacity)

    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
        print(f"[INFO] Env seed set to {args_cli.seed} (rank {_local_rank})", flush=True)

    # ---- load curriculum: which bins are open at the start ----
    last_force_bin = len(dataset_cfg.force_peak_bin_edges) - 2
    last_couple_bin = len(dataset_cfg.couple_peak_bin_edges) - 2
    resume_meta = read_checkpoint_meta(args_cli.resume_path) if args_cli.resume_path is not None else None
    resuming = resume_meta is not None and resume_meta["phase"] == args_cli.phase
    if args_cli.phase in ("adapt", "finetune") or args_cli.unlock_curriculum:
        # after the train phase the policy sees the whole dataset
        dataset_cfg.force_peak_max_bin = last_force_bin
        dataset_cfg.couple_peak_max_bin = last_couple_bin
        print("[INFO] load curriculum: all force and couple bins open.", flush=True)
    elif args_cli.force_peak_max_bin is not None or args_cli.couple_peak_max_bin is not None:
        if args_cli.force_peak_max_bin is None or args_cli.couple_peak_max_bin is None:
            parser.error("--force_peak_max_bin and --couple_peak_max_bin must be given together")
        dataset_cfg.force_peak_max_bin = min(int(args_cli.force_peak_max_bin), last_force_bin)
        dataset_cfg.couple_peak_max_bin = min(int(args_cli.couple_peak_max_bin), last_couple_bin)
        print(
            f"[INFO] load curriculum: starting with force bins up to {dataset_cfg.force_peak_max_bin} and "
            f"couple bins up to {dataset_cfg.couple_peak_max_bin} open.",
            flush=True,
        )
    elif resuming and resume_meta["curriculum"] is not None:
        # resumed train phase: continue the curriculum where the checkpoint was
        dataset_cfg.force_peak_max_bin = min(int(resume_meta["curriculum"]["force_peak_max_bin"]), last_force_bin)
        dataset_cfg.couple_peak_max_bin = min(int(resume_meta["curriculum"]["couple_peak_max_bin"]), last_couple_bin)
        print(
            f"[INFO] load curriculum restored from the checkpoint: force bins up to "
            f"{dataset_cfg.force_peak_max_bin}, couple bins up to {dataset_cfg.couple_peak_max_bin} open.",
            flush=True,
        )

    if args_cli.log_dir is not None:
        log_dir = os.path.abspath(args_cli.log_dir)
    else:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{args_cli.phase}"
        log_dir = os.path.abspath(os.path.join("logs", args_cli.task, stamp))
    print(f"[INFO] Logging to: {log_dir}")

    # where the dataset command writes its rolling sampling statistics
    dataset_cfg.sampling_stats_dir = log_dir

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if args_cli.video and _is_rank0:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env)

    runner = ThreePhaseRunner(env, cfg, log_dir=log_dir, device=args_cli.device)

    if args_cli.resume_path is not None:
        print(f"[INFO]: Loading model checkpoint from: {args_cli.resume_path}")
        runner.load(args_cli.resume_path)
        if args_cli.phase == "train" and runner.resumed_same_phase and not args_cli.no_resume_desync:
            # A resumed train phase would start all environments at episode step 0 together,
            # and a trained policy rarely falls, so they would stay synchronized.
            runner.desync_envs()

    if _is_rank0:
        os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
        if args_cli.resume_path is not None:
            with open(os.path.join(log_dir, "resume_from.txt"), "w") as f:
                f.write(f"Resumed from: {os.path.abspath(args_cli.resume_path)}\n")
                f.write(f"Phase: {args_cli.phase}\n")
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "train_cfg.yaml"), cfg)

    def save_sampling_stats(name: str):
        # Sums the per-rank counters over all ranks (a collective operation), so EVERY rank
        # must call it; never call it from a rank-0-only branch.
        term = env.unwrapped.command_manager.get_term(DATASET_CMD)
        term.save_sampling_stats(os.path.join(log_dir, f"sampling_stats_{name}.npz"))

    runner.learn(num_learning_iterations=cfg["runner"]["max_iterations"])
    # final checkpoint of the phase, the input of the next phase
    if log_dir and not runner.disable_logs:
        runner.save(os.path.join(log_dir, f"model_{args_cli.phase}_final.pt"))
    save_sampling_stats(f"{args_cli.phase}_final")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
