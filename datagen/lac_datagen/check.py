"""Acceptance check of generated data.

Run it on the output of :mod:`lac_datagen.generate` (during or after a run) or on a merged
dataset. It reads every episode file under ``--dir`` and reports

1. **Collect rate**: accepted episodes against abandoned entries, and the number of accepted
   episodes per contact category (hand / arm / torso / dual). A rate far below the expected
   one means the solver settings, the robot model or the contact library are off.
2. **Settings**: every file must have been generated with the solver settings of this code
   and of ``--mode`` (the settings are stored with each episode), and every episode must have
   the load structure of its mode:

   * force:  summed peak force at or above the training floor;
   * couple: no force at all, peak couple of each force point within the sampling bound,
     summed peak couple between its floor and its limit.
3. **Strongest episodes**: the episodes with the largest loads, as a ready-made command for
   :mod:`lac_datagen.replay`, which regenerates them and inspects the virtual torque for
   oscillation.

The exit code is 0 if all files pass the settings check, 2 otherwise.

    python -m lac_datagen.check --robot g1_23dof --mode force --dir $LAC_DATA/g1_23dof/dataset/force_raw
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from lac_robots import STIFFNESS_GROUPS, RobotSpec, get_robot

from .merge import read_abandoned
from .solver import MODES, SolverConfig

# Collect rates of the data the 23-DoF policy was trained on, for orientation: force data 96.7 %
# (on a contact library prescreened for self-collision of the reference pose), couple data
# 99.8 %. A rate more than five points below these is reported.
EXPECTED_COLLECT_RATE = {"force": 0.96, "couple": 0.99}


def episode_category(spec: RobotSpec, active: np.ndarray) -> str:
    """hand / arm / torso / dual from the active force points."""
    slots = [j for j in range(len(spec.force_points)) if bool(active[j])]
    groups = {spec.force_points[j].group for j in slots}
    if "torso" in groups:
        return "torso"
    if {"left_arm", "right_arm"} <= groups:
        return "dual"
    if all(j in spec.hand_slots for j in slots):
        return "hand"
    return "arm"


def expected_settings(spec: RobotSpec, mode: str, config: SolverConfig) -> Dict[str, object]:
    """Stored settings and the values this code generates them with."""
    waist = [spec.waist_posture_weight[n] for n in spec.waist_joint_names]
    return {
        "chain_tau_virt_eval": "solved",
        "chain_k_r_max": config.chain.k_r_max,
        "chain_k_r_min": config.chain.k_r_min,
        "chain_kappa": config.chain.kappa,
        "chain_dtheta_max": 0.0,
        "min_train_sum_peak_n": config.gates.min_sum_peak_force,
        "hand_with_force_position_weight": config.weights.loaded_position_weight,
        "hand_with_force_orientation_weight": config.weights.loaded_orientation_weight,
        "pelvis_position_weight": config.weights.pelvis_position_weight,
        "pelvis_orientation_weight": config.weights.pelvis_orientation_weight,
        "drive_ext_tau_threshold": config.gates.drive_torque_residual,
        "admit_damping_ratio": config.admittance.damping_ratio,
        "posture_waist_yaw_weight": waist[0],
        "force_event_peak_limit": config.force_field.force_limit,
        "couple_only": 1 if mode == "couple" else 0,
        "couple_mag_sample_max": config.couple.mag_sample_max,
        "couple_mag_max": config.couple.mag_max,
        "couple_sum_peak_limit": config.couple.sum_peak_limit,
        "couple_min_train_sum_peak": config.couple.min_sum_peak,
        "couple_twist_bias_p": spec.couple_twist_bias_p,
        "couple_twist_cone_deg": config.couple.twist_cone_deg,
    }


def check_file(d, spec: RobotSpec, mode: str, config: SolverConfig) -> Tuple[List[str], np.ndarray]:
    """Problems found in one episode file, and the load of each episode (N or N m)."""
    problems: List[str] = []
    for key, want in expected_settings(spec, mode, config).items():
        if key not in d.files:
            problems.append(f"missing key {key}")
            continue
        got = np.atleast_1d(d[key])
        ok = all(str(v) == want for v in got) if isinstance(want, str) else bool(np.all(got == want))
        if not ok:
            problems.append(f"{key}={np.unique(got).tolist()} (expected {want})")
    # A group without an angular channel stores angular stiffness 0.
    for g, name in enumerate(STIFFNESS_GROUPS):
        has_ang = any(p.angular for p in spec.force_points if p.group == name)
        if not has_ang and not np.all(d["K_robot_ang_per_group"][:, g] == 0.0):
            problems.append(f"K_robot_ang_per_group of group {name} is not 0")

    active = np.asarray(d["active_mask"], dtype=bool)                   # (B, N)
    F = np.linalg.norm(d["F_ext_base"], axis=-1)                        # (B, T, N)
    if mode == "force":
        # All force points share one envelope: max over time of the sum = sum of the peaks.
        load = F.sum(axis=-1).max(axis=-1)                              # (B,)
        if load.min() < config.gates.min_sum_peak_force - 1e-9:
            problems.append(f"episode with summed peak force {load.min():.2f} N below the floor")
    else:
        peak_c = np.linalg.norm(d["tau_ext_base"], axis=-1).max(axis=1)  # (B, N)
        load = np.where(active, peak_c, 0.0).sum(axis=-1)                # (B,)
        if float(F.max()) > 1e-9:
            problems.append(f"nonzero force in a couple episode (max {float(F.max()):.3g} N)")
        if float(peak_c[active].max()) > config.couple.mag_sample_max + 1e-6:
            problems.append(f"couple of {float(peak_c[active].max()):.3f} N m above the sampling bound")
        if load.min() < config.couple.min_sum_peak - 1e-9 or load.max() > config.couple.sum_peak_limit + 1e-6:
            problems.append(f"summed peak couple outside its range: [{load.min():.3f}, {load.max():.3f}] N m")
    return problems, load


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", required=True)
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--dir", required=True, help="directory with episode files (searched recursively)")
    ap.add_argument("--top", type=int, default=20, help="number of strongest episodes to list")
    ap.add_argument("--skip_file", default="", help="skip list given to the run: none of its entries may appear")
    args = ap.parse_args()

    spec = get_robot(args.robot)
    config = SolverConfig()
    root = Path(args.dir)
    files = sorted(f for f in root.rglob("episodes_*.npz") if not f.name.endswith(".tmp.npz"))
    if not files:
        print(f"[check] no episode files under {root}")
        return 1
    abandoned: Set[int] = read_abandoned([root])

    n_collected = 0
    n_bad_files = 0
    collected: Set[int] = set()
    categories: Dict[str, int] = {}
    strongest: List[Tuple[float, int, int, str]] = []  # (load, library index, attempt, category)
    num_shards: Set[int] = set()
    for f in files:
        d = np.load(f, allow_pickle=True)
        B = int(d["batch_size"])
        n_collected += B
        num_shards.add(int(d["num_shards"]))
        problems, load = check_file(d, spec, args.mode, config)
        if problems:
            n_bad_files += 1
            print(f"[check] FAIL {f.name}: " + "; ".join(problems))
        ks = np.atleast_1d(d["sequential_local_idx"])
        collected.update(int(x) for x in ks)
        for b in range(B):
            cat = episode_category(spec, d["active_mask"][b])
            categories[cat] = categories.get(cat, 0) + 1
            strongest.append((float(load[b]), int(ks[b]), int(d["ik_seed_used"][b]), cat))

    total = n_collected + len(abandoned)
    rate = n_collected / total if total else float("nan")
    expected = EXPECTED_COLLECT_RATE[args.mode]
    print(f"\n[check] collect rate: {n_collected} accepted, {len(abandoned)} abandoned -> {rate:.1%} "
          f"(expected for {args.mode} data: about {expected:.0%})")
    if total and rate < expected - 0.05:
        print("[check] WARNING: collect rate more than five points below the expected one")
    print("[check] accepted episodes by category: "
          + ", ".join(f"{c}={n}" for c, n in sorted(categories.items())))
    if len(collected) != n_collected:
        n_bad_files += 1
        print(f"[check] FAIL: {n_collected - len(collected)} library entries appear more than once")
    if collected & abandoned:
        n_bad_files += 1
        print(f"[check] FAIL: {len(collected & abandoned)} entries both accepted and abandoned")

    if args.skip_file:
        skip = set(int(x) for x in json.load(open(args.skip_file)))
        leak = skip & (collected | abandoned)
        print(f"[check] skip list: {len(skip):,} entries, {len(leak)} of them processed"
              + ("" if not leak else "  FAIL: the skip list did not reach the run"))
        if leak:
            n_bad_files += 1

    print(f"[check] settings and load structure: {len(files) - min(n_bad_files, len(files))}/{len(files)} files pass")

    unit = "N" if args.mode == "force" else "N m"
    strongest.sort(key=lambda t: -t[0])
    top = strongest[: args.top]
    print(f"\n[check] {len(top)} strongest episodes:")
    for load, k, attempt, cat in top:
        print(f"    library index {k:8d}  attempt {attempt:2d}  load {load:6.2f} {unit}  {cat}")
    if top and len(num_shards) == 1:
        pairs = ",".join(f"{k}:{attempt}" for _load, k, attempt, _cat in top)
        print("[check] regenerate them and inspect the virtual torque with:")
        print(f"    python -m lac_datagen.replay --robot {args.robot} --mode {args.mode} --library <libraries> "
              f"--num_shards {num_shards.pop()} --pairs {pairs}")
    return 0 if n_bad_files == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
