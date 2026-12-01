# LAC training

Training code of the LAC policy: an [Isaac Lab](https://github.com/isaac-sim/IsaacLab) task
and a three-phase teacher-student PPO. It supports the Unitree G1 with 23 and with 29 degrees
of freedom; everything that depends on the robot is read from [`robots/`](../robots).

```
training/
├── lac_training/
│   ├── env_cfg.py        environment: scene, randomization, observations, rewards, curriculum
│   ├── robot_cfg.py      Isaac Lab articulation built from the robot specification
│   ├── paths.py          LAC_ROOT / LAC_DATA
│   ├── mdp/              commands (dataset playback), dataset loader, observations, rewards, ...
│   └── rl/               actor-critic, PPO, symmetry, training loop, hyper-parameters
├── scripts/
│   ├── run_pipeline.sh   train -> adapt (-> finetune), single- or multi-GPU, resumable
│   ├── train.py          one phase
│   ├── play.py           look at a trained policy
│   └── export_policy.py  write the files the deployment package loads
└── isaaclab_patches/     two small fixes to Isaac Lab v2.3.0
```

## Installation

Tested with Isaac Sim 5.1.0, Isaac Lab v2.3.0 (commit `3c6e67bb5c`), Python 3.11,
PyTorch 2.7 and `rsl-rl-lib` 3.0.1 on Ubuntu 22.04.

```bash
# 1. Isaac Sim and PyTorch (the pip installation of the Isaac Lab guide)
conda create -n lac_training --override-channels -c conda-forge python=3.11
conda activate lac_training
pip install --upgrade pip
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128

# 2. Isaac Lab v2.3.0
git clone https://github.com/isaac-sim/IsaacLab && cd IsaacLab
git checkout v2.3.0
git apply /path/to/lac-code/training/isaaclab_patches/isaaclab_v2.3.0_contact_sensor.patch
pip install "setuptools<81" tensordict==0.9.0 && pip install --no-build-isolation flatdict==4.0.1
./isaaclab.sh --install rsl_rl

# 3. this repository
cd /path/to/lac-code
pip install -e robots/ -e training/
python -c "import isaacsim"    # asks for the NVIDIA Omniverse license if it has not been accepted yet
```

Requirements and other ways to install Isaac Sim are in the
[Isaac Lab v2.3.0 guide](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/pip_installation.html).

The patch is described in [isaaclab_patches/README.md](isaaclab_patches/README.md). Isaac Lab v2.3.0
requires `flatdict` 4.0.1, which does not build with newer versions of setuptools, and `tensordict`,
whose newest version needs a newer PyTorch than Isaac Sim 5.1 and breaks multi-GPU training. Both
are therefore installed before the Isaac Lab installer runs.

## Data

Training plays back the augmentation datasets produced by [`datagen/`](../datagen): trajectories
of a reference motion with external forces (or pure couples) on the upper body, the commanded
stiffness, and the compliant response the robot should show. The datasets are not distributed;
generate them as described there.

Set `LAC_DATA` to the directory that holds them:

```
$LAC_DATA/<robot>/dataset/force/     force trajectories
$LAC_DATA/<robot>/dataset/couple/    pure-couple trajectories
```

Each of the two is either one dataset directory (trajectory files `*.npz` plus `manifest.npz`)
or a directory of several such directories; they are read in sorted order. The arrays the
loader reads are listed at the top of [`lac_training/mdp/dataset.py`](lac_training/mdp/dataset.py).
A dataset with only one of the two kinds works as well: set the other entry of
`swap_files_per_source` in `env_cfg.py` to 0.

## Training

```bash
export LAC_DATA=/path/to/data
cd training/scripts
bash run_pipeline.sh                                                           # 23-DoF policy
TASK=LAC-G1-29dof-v0 NUM_ENVS=8000 TRAIN_ITERS=21000 bash run_pipeline.sh      # 29-DoF policy
```

The pipeline runs the phases one after another, each in a fresh process:

| Phase | What is trained | Rollouts by |
|---|---|---|
| `train` | teacher actor, privileged encoder and critic with PPO; the adaptation module is regressed onto the encoder's latent | teacher |
| `adapt` | the adaptation module only | student (teacher actor fed with the adaptation module's latent) |
| `finetune` (optional, off by default) | student actor, adaptation module and critic with PPO | student |

These are the settings of the released policies. Both were trained on four GPUs with 32 GB of
memory each, without a `finetune` phase: the 23-DoF policy with 8192 environments per GPU, 20,000
`train` and 10,000 `adapt` iterations, which are the defaults; the 29-DoF policy with 8000
environments per GPU, 21,000 `train` and 10,000 `adapt` iterations. Override the defaults with
`NUM_ENVS`, `TRAIN_ITERS`, `ADAPT_ITERS`, `FINETUNE_ITERS` (see the header of `run_pipeline.sh`
for all settings). A quick functional test:

```bash
NUM_ENVS=256 TRAIN_ITERS=50 ADAPT_ITERS=20 NPROC=1 bash run_pipeline.sh
```

Results go to `training/logs/<task>/<time>_pipeline/{train,adapt}/`: TensorBoard events,
`model_<iteration>.pt` every 500 iterations, `model_<phase>_final.pt`, the configuration in
`params/`, and statistics of the trajectory sampling.

**Multiple GPUs.** With more than one GPU the pipeline launches `torchrun` with one process per
GPU; `NUM_ENVS` is per GPU. `NPROC` limits the number of GPUs and `LAC_GPU_OFFSET` selects the
first one. Gradients are averaged over the processes; each process has its own simulator and its
own trajectory buffer. No seed is passed, so that the processes sample different trajectories. On
Blackwell GPUs (RTX 50 series, RTX PRO) upgrade NCCL first, `pip install -U nvidia-nccl-cu12`: the
version that comes with PyTorch 2.7 has no code for them, and the first start fails or takes minutes.

**Memory.** Each process keeps up to `file_cache_capacity` (120) trajectory files in host memory;
change it with `FILE_CACHE` (`run_pipeline.sh`) or `--file_cache_capacity` (`train.py`). It
changes only the memory use and how often files are read from disk, not which trajectories are
drawn. A file of 500 trajectories takes about 90 MB there for the 23-DoF robot and about 130 MB
for the 29-DoF robot, so the cache needs roughly 10 GB or 15 GB in addition to the simulator. On
the GPU, the buffer of `2 * NUM_ENVS` trajectories takes about 3 GB (23-DoF) or 4 GB (29-DoF) at
8192 environments.

**GPU memory.** For the 23-DoF robot, 8192 environments per GPU need a GPU with 32 GB, 6144
environments one with 24 GB. The 29-DoF robot needs more: about 16 GB at 4096 and 23 GB at 6144
environments per GPU; 8000 need a GPU with 32 GB. With less memory, lower `NUM_ENVS`.

**Resuming.** `RESUME_BASE=<run dir> START_PHASE=<phase> bash run_pipeline.sh` continues an
interrupted run from the latest `model_<iteration>.pt` of that phase: iteration counter,
optimizers, schedules and the open curriculum bins are restored.

## Looking at a policy and exporting it

```bash
python play.py --task LAC-G1-23dof-v0 --checkpoint <run>/adapt/model_adapt_final.pt
python play.py --task LAC-G1-23dof-v0 --checkpoint <run>/train/model_train_final.pt --phase train   # teacher
python play.py --task LAC-G1-23dof-v0 --checkpoint ../../checkpoints/lac_g1_23dof.pt                # released policy
```

The viewer draws the external forces (yellow) and couples (purple), the commanded and the actual
base velocity (red and green arrows) and base height (red and green planes). When it stops
(`--max_steps`), `play.py` prints how many episodes ended with a fall and how many by time-out.
`--headless` runs it without a window, `--headless --video` records a video. On a machine without a
desktop, install `libglu1-mesa` first (without it `play.py` hangs at start-up); a video also needs a
working Vulkan driver.

```bash
python export_policy.py --checkpoint <run>/adapt/model_adapt_final.pt --robot g1_23dof
```

writes `checkpoints/lac_g1_23dof.pt` and `config/policy_cfg_g1_23dof.yaml`, the two files
[`ros2/lac_deploy`](../ros2/lac_deploy) loads. It does not need the simulator. The released files
of that robot are replaced; `--out_dir <dir>` writes elsewhere.

## How the environment works

**Commands and targets.** The command term `dataset` (`mdp/commands.py`) plays back two dataset
trajectories of 10 s per 20 s episode. From the current frame it provides the commands the
policy observes (reference waist and arm pose, base height, stiffness; the base velocity command
is sampled per trajectory), applies the trajectory's forces and couples to the robot, and
provides the compliant targets the rewards track. Shortly before the first trajectory ends the
environment switches to the second one and draws a new velocity command.

**Trajectory buffer.** Only `2 * NUM_ENVS` trajectories are on the GPU. Every 3200 steps a *swap
event* picks 42 force files and 18 couple files round robin and draws a new batch from them; a
buffer slot is replaced when the environment that owns it resets. Trajectories with a low
commanded stiffness and trajectories that load a rarely loaded link are drawn more often
(`stiffness_sampling_*`, `location_sampling_*`). The first iteration after a swap event is slow
(tens of seconds), because the files of the new batch are read from disk.

**Load curriculum.** Trajectories are sorted into bins by peak force (11 bins, 15 to 70 N) and by
peak couple (8 bins, 0.5 to 10 N m). Training starts with the lowest bin of each and opens the
next bins whenever the velocity and arm tracking rewards exceed their thresholds
(`mdp/curriculums.py`). The `adapt` and `finetune` phases use all bins.

**Observations.** One frame of the policy observation, with sizes for the 23-DoF / 29-DoF robot:

| Term | Size | Notes |
|---|---|---|
| base angular velocity | 3 | noise |
| projected gravity | 3 | noise |
| velocity command (x, y) | 2 | |
| yaw rate command | 1 | |
| waist reference | 1 / 3 | |
| base height command | 1 | |
| arm reference | 10 / 14 | policy order |
| joint positions | 23 / 29 | simulator order, relative to the default pose, noise |
| joint velocities | 23 / 29 | simulator order, noise |
| previous action | 23 / 29 | policy order |
| stiffness command | 5 | log of linear (left arm, right arm, torso) and angular (left, right hand) stiffness |
| total | 95 / 119 | |

The actor sees 10 frames, the adaptation module 64 frames. Isaac Lab stores history term by
term: `[term 1: oldest .. newest | term 2: oldest .. newest | ...]`. The two joint orders are
explained in [`robots/README.md`](../robots/README.md); deployment has to build the observation
in exactly this layout.

**Where to change things.** Rewards, observation noise, randomization, curriculum thresholds:
`lac_training/env_cfg.py`. Network sizes and PPO settings: `lac_training/rl/cfg.py`. Joint
tables, actuator parameters, force points: `robots/lac_robots/`.

## Acknowledgments

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and [RSL-RL](https://github.com/leggedrobotics/rsl_rl):
  simulation framework, environment wrapper and observation normalization.
- [GentleHumanoid](https://gentle-humanoid.axell.top)
  ([training code](https://github.com/Axellwppr/gentle-humanoid-training)): the three-phase
  teacher-student scheme and the mirror-symmetry augmentation follow its training recipe.
- [FALCON](https://github.com/LeCAR-Lab/FALCON): several regularization and gait reward terms are
  adapted from it.
- [UniFP](https://unified-force.github.io/): the stand / walk label from velocity thresholds and
  the swing-height bounds follow it.
- [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking): actuator model of the G1.
- The task layout follows Unitree's [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab)
  (Apache-2.0). `scripts/train.py`, `scripts/play.py` and `lac_training/robot_cfg.py` are derived
  from Isaac Lab files and keep the Isaac Lab copyright header (BSD-3-Clause).
