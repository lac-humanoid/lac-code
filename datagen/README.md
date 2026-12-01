# lac_datagen

Data generation for LAC. From contact libraries (see `contact_library/`) it produces the two
datasets the policy is trained on:

| Dataset | External load | Stored as |
|---|---|---|
| `force` | forces on the upper-body links that are in contact | `F_ext_base`, and their moment about the link centre of mass in `tau_ext_base` |
| `couple` | pure couples on arm links (which links take a couple is part of the robot specification) | `tau_ext_base`; `F_ext_base` is zero |

Each episode is a ten-second standing motion: the upper body holds the pose of one
contact-library entry, an external load ramps up, holds and ramps down, and the episode records
how the robot should yield to it for a sampled stiffness command (linear stiffness of the left
arm, right arm and torso; angular stiffness of the two arms). The method is in three modules:

* `admittance.py`: every loaded link is a virtual spring-damper of the commanded stiffness;
* `chain_filter.py`: the rotation an external load produces through the PD-controlled waist and
  arm joints, which makes the commanded angular response physically realizable;
* `solver.py`: whole-body inverse kinematics that tracks the admittance targets, and the
  feasibility gates that scale an infeasible load down or give the entry up. `solve_entry` is one
  attempt and `_solve_frames` the loop over its frames; they follow Algorithm 1 of the paper.

## Install

```bash
conda env create -f datagen/environment.yml
conda activate lac_datagen
pip install -e robots/ -e datagen/
python -m pytest datagen/tests        # optional
```

The robot models are read from `robots/models/`. If the package is not installed from a
checkout of this repository, set `LAC_ROOT` to the repository root.

## Quick trial

```bash
export LAC_DATA=/path/to/generated/data
LIB=$LAC_DATA/g1_23dof/contact_library

# 16 of 8000 shards, spread over the library, about 36 entries each; around ten minutes
WORKERS=16 NUM_SHARDS=8000 SHARDS=0:8000:500 \
  bash datagen/scripts/run_pipeline.sh g1_23dof force $LIB/omomo_force.npz $LIB/interx_force.npz
```

Without `SHARDS` the script generates the whole library. The numbers above are for the full library
(about 290,000 entries); with a small one, leave `NUM_SHARDS` and `SHARDS` out and limit the entries of
each process instead, e.g. `WORKERS=16 MAX_ENTRIES=3`.

The script runs the three steps below and leaves the dataset in
`$LAC_DATA/g1_23dof/dataset/force/` (episode files and `manifest.npz`) and the per-shard files
in `$LAC_DATA/g1_23dof/dataset/force_raw/`. Use `couple` and the couple libraries
(`omomo_couple.npz`, `interx_couple.npz`) for the second dataset.

Several library files form one pool; entries are numbered in the order the files are given, so
use the same order whenever you refer to the same run (resuming, `replay`).

The package works at two scales. **Batch production** (the three steps below) turns whole
libraries into datasets. **Single-sample debugging** (further down) solves one library entry
with every intermediate quantity kept, to see what the solver does.

## Batch production: the three steps

**1. Generate.** The library is traversed in order. Shard `s` of `N` handles entries
`s, s+N, s+2N, ...`, so every shard is a stride sample of the whole library and shards can be
distributed freely over processes and machines. Each entry gets up to ten attempts with
different random draws; the first accepted attempt is kept, otherwise the entry is abandoned.

The number of shards belongs to the dataset, the number of processes to the machine:

* `--total_shards N` splits the library. Choose it once (a few hundred to a few thousand is
  convenient) and keep it on every machine and in resumed runs: the random stream of an entry
  contains its shard, and `merge` refuses to mix runs with different `N`.
* `--shards` says which of the `N` shards this machine runs, and `--parallel_workers` how many
  of them run at a time, usually the number of CPU cores. The shards are queued, so a machine
  can take any number of shards with any number of cores.

The episodes do not depend on which machine or process ran a shard, nor on how many ran at a
time.

```bash
# one machine with 16 cores, the whole library in 368 shards
python -m lac_datagen.generate --robot g1_23dof --mode force \
    --library $LIB/omomo_force.npz $LIB/interx_force.npz \
    --out_dir $LAC_DATA/g1_23dof/dataset/force_raw --total_shards 368 --shards 0:368 --parallel_workers 16

# the same dataset on two machines with 16 and 20 cores: each takes half of the shards
python -m lac_datagen.generate ... --out_dir raw_a --total_shards 368 --shards 0:184   --parallel_workers 16
python -m lac_datagen.generate ... --out_dir raw_b --total_shards 368 --shards 184:368 --parallel_workers 20

# part of a library: 1000 of 11307 shards, 16 processes at a time
python -m lac_datagen.generate ... --total_shards 11307 --shards 0:10000:10 --parallel_workers 16
```

Without `--shards`, `--parallel_workers W` alone splits the library into `W` shards and runs
them all.

To generate only part of a library, split it into many shards and run some of them with
`--shards`; they are queued and run `--parallel_workers` at a time. Pick shards that are spread
out (`0:10000:10` rather than `0:1000`): neighbouring shards take neighbouring library entries,
which are neighbouring frames of the same clips.

A run can be interrupted (`SIGTERM`); finished episodes are written out. To resume, list what
is done and pass it to a new run with the same shard settings and a new output directory (a
run refuses to write into a directory that already holds output of the same shard):

```bash
python -m lac_datagen.skiplist --raw <interrupted out_dir> --out skip.json
python -m lac_datagen.generate ... --out_dir <new out_dir> --skip_file skip.json
```

**2. Check.** Reads every generated file and verifies the solver settings stored with each
episode and the structure of its load, reports the collect rate, and lists the strongest
episodes.

```bash
python -m lac_datagen.check --robot g1_23dof --mode force --dir $LAC_DATA/g1_23dof/dataset/force_raw
```

It prints a `lac_datagen.replay` command that regenerates the strongest episodes with all
intermediate quantities and inspects the virtual torque for oscillation.

**3. Merge.** Regroups the episodes of all shards into files of 500 and writes `manifest.npz`,
which the training data loader reads. Several `--raw` directories (a first run and its
resumed run, or one directory per machine) are merged into one dataset.

```bash
python -m lac_datagen.merge --raw $LAC_DATA/g1_23dof/dataset/force_raw \
    --out $LAC_DATA/g1_23dof/dataset/force
```

## Single-sample debugging

```bash
# solve library entry 62745 the way the driver would, print what the solver does, keep everything
python -m lac_datagen.replay --robot g1_23dof --mode force \
    --library $LIB/omomo_force.npz $LIB/interx_force.npz --pairs 62745 --verbose --save_dir debug
# look at it (replay prints this command with the name of the file it saved)
python -m lac_datagen.play --robot g1_23dof --file debug/episode_00062745_0.npz
```

`replay` tries attempts 0, 1, ... until one is accepted, as the driver does, and with
`--verbose` prints the sampled event and stiffness and, for every pass over the feasibility
gates, the residuals and the load reduction. The saved file is in the *full layout*: besides
what datasets store it holds the world-frame wrenches, the contact point, the impedance wrench
of the admittance and the virtual torque of the chain filter.

The same tool regenerates an episode of a dataset exactly, from its library index and attempt
index (`sequential_local_idx` and `ik_seed_used`); give it the shard count and seed of the run:

```bash
python -m lac_datagen.replay ... --num_shards 368 --pairs 22948:0,125197:2 --save_dir replay_out
```

## Looking at an episode

```bash
python -m lac_datagen.play --robot g1_23dof --file debug/episode_00062745_0.npz                     # single sample
python -m lac_datagen.play --robot g1_23dof --file $LAC_DATA/g1_23dof/dataset/force/episodes_00000.npz --index 3   # batch
```

The picture follows the figures of the paper: the original motion is a translucent blue robot,
the augmented motion (how the robot yields to the load) the solid robot, and the loads are
coloured lines on the augmented robot.

| Line | Quantity | Starts at | Length | Single sample | Batch files |
|---|---|---|---|---|---|
| green | external force | contact point | 0.018 m per N | yes | yes, drawn at the link centre of mass |
| blue | external couple | link centre of mass | 0.045 m per N m | yes | the stored torque, see below |
| red | virtual torque of the chain filter | link centre of mass | 0.015 m per N m | yes | not stored |
| yellow | impedance force of the admittance | link centre of mass | 0.018 m per N | yes | not stored |
| magenta | impedance torque of the admittance | link centre of mass | 0.015 m per N m | yes | not stored |

Shard and dataset files store only the external wrench about the link centre of mass, the way
it is applied in training, and their playback draws exactly that: the force (green) and the
stored torque (blue), both at the link centre of mass. In a force episode the stored torque is
the moment of the force about the centre of mass; in a couple episode it is the couple. The
contact point is not stored. A note in the corner of the window says so.

`--single` leaves the original motion out. The space bar pauses, and T (a shortcut of the
viewer) makes the robot transparent, which shows a line that is inside or behind a link. Both
robots are shown at the stored base height; the data holds the legs at the default standing
pose whatever that height is, so the feet are below the floor when the base is low.

## Cost

For the 23-DoF robot, on one core of a desktop CPU, an accepted `force` entry takes about 10 s and
an accepted `couple` entry about 4 s. An abandoned entry costs one to two minutes (ten attempts,
each with repeated load reductions); with abandon rates of 3 % and 0.2 % the averages are about
13 s and 4 s per entry. For the 29-DoF robot, with every core of the machine busy, the averages
were 33 to 42 s and 8 s per entry and process (abandon rates 4 % and 0.3 %). Memory is about 1 GB
per process, mostly the contact library.

The 23-DoF policy was trained on 278,258 force and 99,793 couple episodes, the 29-DoF policy on
264,854 and 99,655.

## Data layout

`python -c "import lac_datagen.layout as L; print(L.DATASET_LAYOUT_README)"` prints the
description of every key. Joint trajectories are stored one key per joint, named by the joint,
in the order of `lac_robots`.

## Reproducibility

An attempt is determined by the base seed, the shard of the entry and the attempt index, all
stored with the episode; `lac_datagen.replay` regenerates any episode on its own. The number of
shards is part of this: a dataset is reproduced only with the same `--total_shards` and seed. How
many processes or machines run the shards does not matter.

With the package versions of `environment.yml` the result is identical to the last bit across
runs, and across machines whose numerical libraries take the same code paths. NumPy and its BLAS
choose implementations by CPU features, so a CPU with AVX-512 and one without differ in the last
bits: on the same entries we measured differences of up to 1e-4 in the stored arrays, with the
same attempts accepted. To make a CPU with AVX-512 follow the code path of one without it, set

```bash
export NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL"
export OPENBLAS_CORETYPE=Haswell
```

## Settings

The defaults in `solver.py` (`SolverConfig`), `ik.py`, `admittance.py`, `feasibility.py` and
`force_event.py` are the settings the released policies' training data was generated with.
Everything that depends on the robot (joints, force points, PD gains of the passive chain,
self-collision groups, couple rules) comes from `lac_robots`. To generate data for another robot,
add its specification there and build its contact libraries; this package needs no change.
