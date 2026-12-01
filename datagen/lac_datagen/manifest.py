"""Write the manifest of a merged dataset directory.

The training data loader reads ``manifest.npz`` to know how many episodes a directory holds,
which file each episode is in, and how strong its load is (the curriculum bins episodes by
peak load):

* ``file_paths[F]``        file names, relative to the directory
* ``traj_per_file[F]``     episodes per file
* ``traj_offsets[F + 1]``  cumulative episode count
* ``episode_length``       frames per episode
* ``total_traj``           number of episodes
* ``peak_hand_force[E]``   max over time of the summed force norm over the force points [N]
* ``peak_hand_couple[E]``  max over time of the summed external-torque norm [N m]; for an
                           episode of pure couples this is the peak of the summed couple
* ``couple_only[E]``       1 for an episode of pure couples, 0 for an episode of forces

    python -m lac_datagen.manifest --dataset_dir $LAC_DATA/g1_23dof/dataset/force
"""

from __future__ import annotations

import argparse
import os
import pathlib
from typing import Dict, List

import numpy as np

from .layout import MANIFEST_NAME


def build_manifest(dataset_dir: pathlib.Path, verbose: bool = True) -> Dict[str, np.ndarray]:
    """Scan the episode files of ``dataset_dir`` and return the manifest arrays."""
    npz_files = sorted(f for f in dataset_dir.glob("*.npz") if f.name != MANIFEST_NAME)
    if not npz_files:
        raise FileNotFoundError(f"no episode files in {dataset_dir}")

    file_paths: List[str] = []
    traj_per_file: List[int] = []
    force_peaks: List[np.ndarray] = []
    couple_peaks: List[np.ndarray] = []
    couple_flags: List[np.ndarray] = []
    lengths: set = set()

    for f in npz_files:
        data = np.load(str(f), allow_pickle=True)
        B = int(data["batch_size"])
        if B == 0:
            continue
        T = int(np.asarray(data["cmd_vx"]).shape[-1])
        lengths.add(T)

        # Peak of the summed force norm, evaluated in single precision.
        F = np.asarray(data["F_ext_base"], dtype=np.float32)           # (B, T, N, 3)
        assert F.shape[0] == B and F.shape[1] == T, f"{f.name}: unexpected F_ext_base shape {F.shape}"
        force_peak = np.linalg.norm(F, axis=-1).sum(axis=-1).max(axis=1).astype(np.float32)

        # Peak of the summed external-torque norm.
        tau = np.asarray(data["tau_ext_base"], dtype=np.float64)       # (B, T, N, 3)
        couple_peak = np.linalg.norm(tau, axis=-1).sum(axis=-1).max(axis=1).astype(np.float32)

        if "couple_only" in data:
            flags = np.asarray(data["couple_only"], dtype=np.int32).reshape(B)
        else:
            flags = np.zeros(B, dtype=np.int32)

        file_paths.append(f.name)
        traj_per_file.append(B)
        force_peaks.append(force_peak)
        couple_peaks.append(couple_peak)
        couple_flags.append(flags)
        if verbose:
            print(f"  {f.name}: episodes={B} frames={T}", flush=True)

    if len(lengths) != 1:
        raise ValueError(f"{dataset_dir}: episodes of different lengths: {sorted(lengths)}")

    traj_per_file_arr = np.asarray(traj_per_file, dtype=np.int64)
    peak_hand_force = np.concatenate(force_peaks, axis=0).astype(np.float32)
    return {
        "file_paths": np.asarray(file_paths),
        "traj_per_file": traj_per_file_arr,
        "traj_offsets": np.concatenate(([0], np.cumsum(traj_per_file_arr))),
        "peak_hand_force": peak_hand_force,
        "episode_length": np.asarray(lengths.pop(), dtype=np.int64),
        "total_traj": np.asarray(int(peak_hand_force.shape[0]), dtype=np.int64),
        "peak_hand_couple": np.concatenate(couple_peaks, axis=0).astype(np.float32),
        "couple_only": np.concatenate(couple_flags, axis=0).astype(np.int32),
    }


def write_manifest(dataset_dir: pathlib.Path, verbose: bool = True) -> Dict[str, np.ndarray]:
    """Build the manifest of ``dataset_dir`` and write it next to the episode files."""
    m = build_manifest(dataset_dir, verbose=verbose)
    out_path = dataset_dir / MANIFEST_NAME
    tmp_path = str(out_path) + f".tmp.{os.getpid()}.npz"
    np.savez(tmp_path, **m)
    os.replace(tmp_path, str(out_path))
    return m


def print_summary(name: str, m: Dict[str, np.ndarray]) -> None:
    is_couple = m["couple_only"] == 1
    print(
        f"[manifest] {name}: episodes={int(m['total_traj'])} frames={int(m['episode_length'])} "
        f"files={len(m['file_paths'])} "
        f"(force episodes {int((~is_couple).sum())}, couple episodes {int(is_couple.sum())})"
    )
    for label, values, unit in (
        ("peak force", m["peak_hand_force"][~is_couple], "N"),
        ("peak couple", m["peak_hand_couple"][is_couple], "N m"),
    ):
        if values.size:
            q = np.quantile(values, [0.1, 0.5, 0.9])
            print(
                f"[manifest]   {label} [{unit}]: min={values.min():.2f} p10={q[0]:.2f} p50={q[1]:.2f} "
                f"p90={q[2]:.2f} max={values.max():.2f}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_dir", nargs="+", required=True, help="merged dataset directory (one or several)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    for d_str in args.dataset_dir:
        d = pathlib.Path(d_str).resolve()
        if not d.is_dir():
            raise NotADirectoryError(d)
        m = write_manifest(d, verbose=not args.quiet)
        print_summary(d.name, m)
        print(f"[manifest] wrote {d / MANIFEST_NAME}")


if __name__ == "__main__":
    main()
