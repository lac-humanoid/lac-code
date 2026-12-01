"""Solve single entries with everything kept: debugging, and exact regeneration.

Dataset shards store only what training needs. This tool solves chosen library entries in the
full layout, which adds the world-frame wrenches, the contact point, the impedance (drive)
wrench of the admittance and the virtual torque of the chain filter. ``lac_datagen.play`` then
shows all of them. Two uses:

**Single-sample debugging.** Solve one entry the way the generation driver would (attempts
0, 1, ... until one is accepted), print what the solver does, and look at the result::

    python -m lac_datagen.replay --robot g1_23dof --mode force --library <libraries> \
        --pairs 62745 --verbose --save_dir debug
    python -m lac_datagen.play --robot g1_23dof --file debug/episode_00062745_<attempt>.npz

**Exact regeneration of episodes of a dataset.** An attempt is determined by the base seed, the
shard of the entry and its attempt index, all stored with the episode. Give the shard count
and seed of the run, and the entries as ``<library index>:<attempt index>``
(``sequential_local_idx`` and ``ik_seed_used`` of the episode; :mod:`lac_datagen.check` prints
them for the strongest episodes)::

    python -m lac_datagen.replay --robot g1_23dof --mode force --library <libraries of the run> \
        --num_shards 368 --pairs 22948:0,157596:0,125197:2 --save_dir replay_out

For every solved episode the virtual torque is checked for a limit cycle. The virtual torque
is recomputed at each frame from the configuration solved at the previous frame; if that
feedback were unstable it would show as frame-to-frame increments that keep changing sign. A
healthy episode drifts smoothly.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .contact_library import open_library
from .robot_model import RobotModel
from .solver import MODES, SolverConfig, solve_entry

DEFAULT_MAX_SEEDS = 10
# An episode is flagged when more than this fraction of consecutive virtual-torque increments
# point in opposite directions while the increments are not negligible.
LIMIT_CYCLE_FLIP_RATE = 0.6
LIMIT_CYCLE_MIN_STEP = 0.05  # N m per frame


def make_attempt_fn(
    *,
    mode: str,
    robot: str,
    libraries: Sequence[str],
    seed: int = 0,
    max_seeds: int = DEFAULT_MAX_SEEDS,
    mjcf_path: Optional[str] = None,
    config: Optional[SolverConfig] = None,
    filter_name: str = "any",
) -> Tuple[Callable, int]:
    """Return ``attempt(k, ik_seed, shard_id, log=None)`` and the number of library entries.

    ``attempt`` replays the attempt the generation driver makes for library entry ``k`` with
    attempt index ``ik_seed`` in shard ``shard_id`` and returns the episode in the full layout,
    or ``None`` if the attempt is not accepted. ``log`` receives the progress messages of the
    solver, e.g. ``print``.
    """
    rm = RobotModel(robot, mjcf_path)
    library = open_library(rm, libraries, filter_name)

    def attempt(k: int, ik_seed: int, shard_id: int, log: Optional[Callable] = None):
        return solve_entry(
            rm,
            library.get(k),
            mode=mode,
            seed=seed,
            shard_id=shard_id,
            restart_index=k * max_seeds + ik_seed,
            config=config,
            layout="full",
            filter_name=library.filter_name,
            log=log,
        )

    return attempt, len(library)


def analyze_virtual_torque(tau: np.ndarray, active: np.ndarray) -> List[str]:
    """Per active force point: size and sign-flip rate of the frame-to-frame increments."""
    out = []
    T = tau.shape[0]
    for j in np.flatnonzero(active):
        v = np.diff(tau[:, j, :], axis=0)              # (T-1, 3) increments
        mag = np.linalg.norm(v, axis=1)
        on = mag > 1e-6                                 # frames where the virtual torque moves
        if on.sum() < 3:
            out.append(f"force point {j}: virtual torque constant (no angular channel, or tiny load)")
            continue
        vv = v[np.flatnonzero(on)]
        dots = np.einsum("ij,ij->i", vv[:-1], vv[1:])
        flip_rate = float((dots < 0).mean())
        suspect = flip_rate > LIMIT_CYCLE_FLIP_RATE and mag.max() > LIMIT_CYCLE_MIN_STEP
        out.append(
            f"force point {j}: max step {mag.max():.4f} N m/frame, mean step {mag[on].mean():.4f}, "
            f"flip rate {flip_rate:.2f}, moving frames {int(on.sum())}/{T - 1}"
            + ("  *** LIMIT CYCLE SUSPECTED ***" if suspect else "")
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", required=True)
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--library", nargs="+", required=True, help="contact libraries; for a dataset, those of the run in the same order")
    ap.add_argument("--pairs", required=True,
                    help="comma-separated <library index> (attempts are tried in order until one is accepted) "
                         "or <library index>:<attempt index> (this attempt only)")
    ap.add_argument("--num_shards", type=int, default=1, help="number of shards of the run whose episodes are regenerated")
    ap.add_argument("--seed", type=int, default=0, help="base seed")
    ap.add_argument("--max_seeds_per_entry", type=int, default=DEFAULT_MAX_SEEDS)
    ap.add_argument("--filter", default="any", dest="filter_name")
    ap.add_argument("--mjcf", default=None)
    ap.add_argument("--save_dir", default="", help="write each solved episode (full layout) to this directory")
    ap.add_argument("--verbose", action="store_true", help="print the progress of the solver: loads, gates, load reductions")
    args = ap.parse_args()

    pairs: List[Tuple[int, Optional[int]]] = []
    for item in args.pairs.split(","):
        if item.strip():
            k, _, i = item.partition(":")
            pairs.append((int(k), int(i) if i else None))
    attempt, _n = make_attempt_fn(
        mode=args.mode, robot=args.robot, libraries=args.library, seed=args.seed,
        max_seeds=args.max_seeds_per_entry, mjcf_path=args.mjcf, filter_name=args.filter_name,
    )
    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    log = print if args.verbose else None

    n_problems = 0
    for k, wanted in pairs:
        shard_id = k % int(args.num_shards)
        episode, ik_seed = None, -1
        for ik_seed in (range(int(args.max_seeds_per_entry)) if wanted is None else (wanted,)):
            episode = attempt(k, ik_seed, shard_id, log=log)
            if episode is not None:
                break
            print(f"[replay] entry {k} attempt {ik_seed}: not accepted")
        if episode is None:
            print(f"[replay] entry {k}: no accepted attempt" + ("" if wanted is None else " (check seed, shards and libraries)"))
            n_problems += 1
            continue
        active = np.asarray(episode["active_mask"]).astype(bool)
        peak_f = float(np.linalg.norm(episode["F_ext_base"], axis=-1).sum(axis=-1).max())
        peak_t = float(np.linalg.norm(episode["tau_ext_base"], axis=-1).sum(axis=-1).max())
        print(f"\n[replay] entry {k} attempt {ik_seed}: accepted, peak force {peak_f:.1f} N, peak torque {peak_t:.2f} N m")
        for line in analyze_virtual_torque(np.asarray(episode["tau_virt_world"]), active):
            print("   ", line)
            if "SUSPECTED" in line:
                n_problems += 1
        if save_dir:
            path = save_dir / f"episode_{k:08d}_{ik_seed}.npz"
            np.savez(path, **episode)
            print(f"    saved {path}")
            print(f"    look at it: python -m lac_datagen.play --robot {args.robot} --file {path}")

    print(f"\n[replay] {'no problem found' if n_problems == 0 else f'{n_problems} problem(s), see above'}")
    return 0 if n_problems == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
