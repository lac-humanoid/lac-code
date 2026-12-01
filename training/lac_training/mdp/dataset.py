"""Streaming loader for the force / couple augmentation datasets.

The full dataset (several hundred thousand 10 s trajectories) does not fit on a GPU, so only
an *active buffer* of trajectories lives there and it is refreshed while training runs:

* :class:`DatasetManifest` holds the per-trajectory metadata of all dataset directories and an
  LRU cache of trajectory files in host memory.
* :class:`ActiveBuffer` holds ``n`` trajectories on the GPU. A swap event (driven by the
  command term) stores a new list of trajectory ids as *pending* and marks every slot stale;
  nothing on the GPU changes at that moment. A stale slot is refreshed from the pending list
  when the environment that owns it resets, so running episodes are never disturbed and the
  buffer rolls over to the new batch within about one episode.

Dataset layout
--------------
Each dataset directory contains trajectory files (``*.npz``, a batch of trajectories each) and
a ``manifest.npz`` written by the data-generation pipeline:

=====================  ====================================================================
``file_paths``         file names, relative to the directory
``traj_per_file``      number of trajectories in each file
``peak_hand_force``    per trajectory: max over time of the summed force magnitude [N]
``peak_hand_couple``   per trajectory: max over time of the summed couple magnitude [N m]
                       (optional; zero when absent)
``couple_only``        per trajectory: 1 for a pure-couple trajectory, 0 for a force one
                       (optional; zero when absent)
``episode_length``     number of frames per trajectory
=====================  ====================================================================

Trajectory files are read through these arrays (``B`` trajectories, ``T`` frames, ``P`` force
points, joints by name):

* ``cmd_base_height``, ``sol_vx``, ``sol_vy``, ``sol_base_ang_vel_yaw``, ``sol_base_height``:
  ``(B, T)``. ``cmd_*`` is the reference (command) motion, ``sol_*`` the compliant response
  the data generator solved for.
* ``<joint>`` and ``sol_<joint>`` for every waist and arm joint: ``(B, T)``.
* ``F_ext_base``, ``tau_ext_base``: ``(B, T, P, 3)`` external force and couple on each force
  point, expressed in the yaw-aligned base frame.
* ``active_mask``: ``(B, P)`` which force points are loaded.
* ``K_robot_lin_per_group``, ``K_robot_ang_per_group``: ``(B, 3)`` commanded linear and
  angular stiffness of the three force-point groups (left arm, right arm, torso).
"""

from __future__ import annotations

import pathlib
from collections import OrderedDict
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

# Stiffness groups: left arm, right arm, torso.
NUM_STIFFNESS_GROUPS = 3

# (buffer attribute, trajectory-file key) of the per-frame scalar signals.
_SCALAR_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("cmd_height", "cmd_base_height"),
    ("sol_vx", "sol_vx"),
    ("sol_vy", "sol_vy"),
    ("sol_yaw", "sol_base_ang_vel_yaw"),
    ("sol_height", "sol_base_height"),
)


def _used_fields(arm_joint_names: List[str], waist_joint_names: List[str]) -> set[str]:
    """Trajectory-file keys the active buffer reads. Other keys are not kept in the file cache."""
    fields: set[str] = {key for _, key in _SCALAR_FIELDS}
    for n in list(waist_joint_names) + list(arm_joint_names):
        fields.add(n)
        fields.add(f"sol_{n}")
    fields.update(["F_ext_base", "tau_ext_base", "active_mask", "K_robot_lin_per_group", "K_robot_ang_per_group"])
    return fields


class _FileCache:
    """LRU cache of trajectory files in host memory, as dicts of CPU tensors.

    The tensors are deliberately not pinned: with a large cache, pinned (non-reclaimable)
    memory puts the machine under memory pressure, while the extra cost of an unpinned
    host-to-GPU copy is negligible at the rate environments reset.
    """

    def __init__(self, file_paths: List[pathlib.Path], capacity: int, fields: set[str]):
        self.file_paths = file_paths
        self.capacity = capacity
        self.fields = fields
        self._cache: OrderedDict[int, Dict[str, torch.Tensor]] = OrderedDict()

    def get(self, file_idx: int) -> Dict[str, torch.Tensor]:
        """Return the contents of a file, loading it and evicting the least recently used one if needed."""
        cached = self._cache.get(file_idx)
        if cached is not None:
            self._cache.move_to_end(file_idx)
            return cached

        data = np.load(str(self.file_paths[file_idx]), allow_pickle=True)
        loaded: Dict[str, torch.Tensor] = {}
        for k in data.files:
            if k not in self.fields:
                continue
            a = np.asarray(data[k])
            if a.dtype == object or a.ndim == 0:
                continue
            if a.dtype == np.bool_:
                t = torch.from_numpy(a)
            else:
                t = torch.from_numpy(a.astype(np.float32, copy=False))
            loaded[k] = t

        self._cache[file_idx] = loaded
        if len(self._cache) > self.capacity:
            self._cache.popitem(last=False)
        return loaded

    def prewarm_all(self) -> None:
        """Load every file. Only for datasets that fit in host memory."""
        for fi in range(len(self.file_paths)):
            self.get(fi)


class DatasetManifest:
    """Metadata of all trajectories across the dataset directories, plus the file cache.

    Trajectories get a global id in ``[0, total_traj)``, ordered by directory, then by file,
    then by position in the file.
    """

    def __init__(
        self,
        dataset_dirs: Sequence[str],
        file_paths_abs: List[pathlib.Path],
        traj_per_file: np.ndarray,
        traj_offsets: np.ndarray,
        peak_hand_force: np.ndarray,
        peak_hand_couple: np.ndarray,
        couple_only: np.ndarray,
        episode_length: int,
        fields: set[str],
        cache_capacity: int | None = None,
        prewarm: bool = False,
    ) -> None:
        self.dataset_dirs: tuple[str, ...] = tuple(str(d) for d in dataset_dirs)
        self.file_paths_abs: List[pathlib.Path] = list(file_paths_abs)
        self.traj_per_file: np.ndarray = traj_per_file
        self.traj_offsets: np.ndarray = traj_offsets
        self.peak_hand_force: np.ndarray = peak_hand_force
        self.episode_length: int = int(episode_length)
        self.total_traj: int = int(peak_hand_force.shape[0])
        self.num_files: int = len(file_paths_abs)
        self.peak_hand_couple: np.ndarray = np.asarray(peak_hand_couple, dtype=np.float32)
        self.couple_only: np.ndarray = np.asarray(couple_only, dtype=np.int32)
        assert self.peak_hand_couple.shape[0] == self.total_traj
        assert self.couple_only.shape[0] == self.total_traj

        # Index of the source file of every trajectory.
        self.file_idx_per_traj: np.ndarray = (
            np.searchsorted(self.traj_offsets, np.arange(self.total_traj), side="right") - 1
        ).astype(np.int64)

        if cache_capacity is None:
            cache_capacity = self.num_files
        self.file_cache = _FileCache(file_paths_abs, capacity=cache_capacity, fields=fields)
        if prewarm:
            print(f"[DatasetManifest] loading all {self.num_files} files into the cache...")
            self.file_cache.prewarm_all()
        else:
            print(
                f"[DatasetManifest] file cache: capacity {cache_capacity} of {self.num_files} files, "
                f"{len(fields)} fields per file"
            )

    @classmethod
    def load(
        cls,
        dataset_dirs: Sequence[str],
        fields: set[str],
        cache_capacity: int | None = None,
        prewarm: bool = False,
    ) -> "DatasetManifest":
        """Read ``manifest.npz`` of every directory and concatenate them."""
        all_files: List[pathlib.Path] = []
        all_per_file: List[np.ndarray] = []
        all_peaks: List[np.ndarray] = []
        all_couple_peaks: List[np.ndarray] = []
        all_couple_only: List[np.ndarray] = []
        episode_length: int | None = None

        for d_str in dataset_dirs:
            d = pathlib.Path(d_str).resolve()
            mf_path = d / "manifest.npz"
            if not mf_path.exists():
                raise FileNotFoundError(
                    f"No manifest.npz in {d}. Build it with the data-generation pipeline (see datagen/)."
                )
            mf = np.load(str(mf_path), allow_pickle=True)
            file_paths = [d / str(p) for p in mf["file_paths"]]
            tpf = np.asarray(mf["traj_per_file"], dtype=np.int64)
            peaks = np.asarray(mf["peak_hand_force"], dtype=np.float32)
            n_dir = int(peaks.shape[0])
            if "peak_hand_couple" in mf:
                cpeaks = np.asarray(mf["peak_hand_couple"], dtype=np.float32)
            else:
                cpeaks = np.zeros(n_dir, dtype=np.float32)
            if "couple_only" in mf:
                conly = np.asarray(mf["couple_only"], dtype=np.int32)
            else:
                conly = np.zeros(n_dir, dtype=np.int32)
            T = int(mf["episode_length"])

            if episode_length is None:
                episode_length = T
            elif episode_length != T:
                raise ValueError(f"Mixed episode_length across dirs: {episode_length} vs {T} ({d})")

            all_files.extend(file_paths)
            all_per_file.append(tpf)
            all_peaks.append(peaks)
            all_couple_peaks.append(cpeaks)
            all_couple_only.append(conly)

        if not all_files:
            raise ValueError(f"No files in manifests across {dataset_dirs}")

        traj_per_file = np.concatenate(all_per_file, axis=0)
        traj_offsets = np.concatenate(([0], np.cumsum(traj_per_file)))
        peak_hand_force = np.concatenate(all_peaks, axis=0)
        peak_hand_couple = np.concatenate(all_couple_peaks, axis=0)
        couple_only = np.concatenate(all_couple_only, axis=0)

        return cls(
            dataset_dirs=dataset_dirs,
            file_paths_abs=all_files,
            traj_per_file=traj_per_file,
            traj_offsets=traj_offsets,
            peak_hand_force=peak_hand_force,
            peak_hand_couple=peak_hand_couple,
            couple_only=couple_only,
            episode_length=int(episode_length),
            fields=fields,
            cache_capacity=cache_capacity,
            prewarm=prewarm,
        )

    def global_to_file_local(self, global_ids: np.ndarray) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        """Group global ids by source file.

        Returns ``{file_idx: (local ids in the file, positions in global_ids)}``.
        """
        file_idx = np.searchsorted(self.traj_offsets, global_ids, side="right") - 1
        local_ids = global_ids - self.traj_offsets[file_idx]
        out: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for fi in np.unique(file_idx):
            mask = file_idx == fi
            out[int(fi)] = (local_ids[mask].astype(np.int64), np.flatnonzero(mask))
        return out

    def bin_trajectories(self, values: np.ndarray, edges: Sequence[float], member_mask: np.ndarray) -> List[np.ndarray]:
        """Global ids of the member trajectories in each curriculum bin.

        Bin ``b`` holds the members with ``edges[b] <= value < edges[b + 1]`` (the last bin
        also includes its upper edge). Members below the first edge go to bin 0 and members
        above the last edge go to the last bin. Non-members appear in no bin.
        """
        values = np.asarray(values)
        nbin = len(edges) - 1
        bin_idx = np.zeros_like(values, dtype=np.int64)
        bin_idx[values < edges[0]] = 0
        bin_idx[values >= edges[-1]] = nbin - 1
        for b in range(nbin):
            lo, hi = edges[b], edges[b + 1]
            if b < nbin - 1:
                m = (values >= lo) & (values < hi)
            else:
                m = (values >= lo) & (values <= hi)
            bin_idx[m] = b
        member_mask = np.asarray(member_mask, dtype=bool)
        return [np.flatnonzero((bin_idx == b) & member_mask) for b in range(nbin)]


class ActiveBuffer:
    """``n`` trajectories on the GPU, refreshed slot by slot.

    All slots start stale and uninitialized; the owner must call :meth:`schedule_swap` and
    :meth:`load_stale_slots` before reading.
    """

    def __init__(
        self,
        manifest: DatasetManifest,
        arm_joint_names: List[str],
        waist_joint_names: List[str],
        num_force_points: int,
        device: str | torch.device,
        n: int,
    ) -> None:
        self.manifest = manifest
        self.arm_joint_names: List[str] = list(arm_joint_names)
        self.waist_joint_names: List[str] = list(waist_joint_names)
        self.num_force_points: int = int(num_force_points)
        self.device = torch.device(device)
        self.n: int = int(n)
        self.episode_length: int = manifest.episode_length

        T = self.episode_length
        N = self.n
        P = self.num_force_points
        dev = self.device

        self.cmd_height = torch.empty((N, T), dtype=torch.float32, device=dev)
        self.sol_vx = torch.empty((N, T), dtype=torch.float32, device=dev)
        self.sol_vy = torch.empty((N, T), dtype=torch.float32, device=dev)
        self.sol_yaw = torch.empty((N, T), dtype=torch.float32, device=dev)
        self.sol_height = torch.empty((N, T), dtype=torch.float32, device=dev)

        self.cmd_waist_joints = torch.empty((N, T, len(self.waist_joint_names)), dtype=torch.float32, device=dev)
        self.sol_waist_joints = torch.empty((N, T, len(self.waist_joint_names)), dtype=torch.float32, device=dev)
        self.cmd_arm_joints = torch.empty((N, T, len(self.arm_joint_names)), dtype=torch.float32, device=dev)
        self.sol_arm_joints = torch.empty((N, T, len(self.arm_joint_names)), dtype=torch.float32, device=dev)

        self.force_per_point = torch.empty((N, T, P, 3), dtype=torch.float32, device=dev)
        self.torque_per_point = torch.empty((N, T, P, 3), dtype=torch.float32, device=dev)
        self.active_mask = torch.empty((N, P), dtype=torch.bool, device=dev)
        # Linear stiffness of the three groups, then angular stiffness of the three groups.
        self.stiffness_per_group = torch.empty((N, 2 * NUM_STIFFNESS_GROUPS), dtype=torch.float32, device=dev)
        self.peak_hand_force = torch.empty((N,), dtype=torch.float32, device=dev)

        self.traj_global_ids = torch.empty((N,), dtype=torch.long, device=dev)
        self.pending_global_ids = torch.empty((N,), dtype=torch.long, device=dev)
        self.is_stale = torch.ones((N,), dtype=torch.bool, device=dev)

    def schedule_swap(self, new_global_ids: np.ndarray) -> None:
        """Stage a new batch of ``n`` trajectory ids and mark every slot stale.

        The buffer contents are not touched; each slot is refreshed later by
        :meth:`load_stale_slots`.
        """
        if new_global_ids.shape[0] != self.n:
            raise ValueError(f"schedule_swap: expected {self.n} ids, got {new_global_ids.shape[0]}")
        self.pending_global_ids.copy_(torch.from_numpy(new_global_ids.astype(np.int64, copy=False)))
        self.is_stale[:] = True

    def load_stale_slots(self, slot_ids: torch.Tensor) -> int:
        """Load the pending trajectory into each stale slot of ``slot_ids``.

        Slots are grouped by source file so that every file is read at most once per call.
        Returns the number of slots loaded.
        """
        if slot_ids.numel() == 0:
            return 0
        stale_mask = self.is_stale[slot_ids]
        active = slot_ids[stale_mask]
        if active.numel() == 0:
            return 0

        gids_t = self.pending_global_ids[active]
        active_cpu = active.cpu().numpy().astype(np.int64)
        gids_cpu = gids_t.cpu().numpy().astype(np.int64)

        groups = self.manifest.global_to_file_local(gids_cpu)
        for fi, (local_ids, positions) in groups.items():
            slot_subset = active_cpu[positions]
            self._load_batch_from_file(fi, local_ids, slot_subset)

        self.traj_global_ids[active] = gids_t
        peaks_np = self.manifest.peak_hand_force[gids_cpu]
        self.peak_hand_force[active] = torch.from_numpy(np.ascontiguousarray(peaks_np)).to(
            self.device, non_blocking=True
        )
        self.is_stale[active] = False
        return int(active.numel())

    def _load_batch_from_file(self, file_idx: int, local_ids: np.ndarray, slot_positions: np.ndarray) -> None:
        """Copy trajectories ``local_ids`` of one file into slots ``slot_positions`` (same length, same order)."""
        file_data = self.manifest.file_cache.get(file_idx)
        slots = torch.as_tensor(slot_positions, dtype=torch.long, device=self.device)
        loc = torch.as_tensor(local_ids, dtype=torch.long)

        for attr, key in _SCALAR_FIELDS:
            arr = file_data[key][loc]
            getattr(self, attr)[slots] = arr.to(self.device, non_blocking=True)

        cmd_waist = torch.stack([file_data[n][loc] for n in self.waist_joint_names], dim=-1)
        sol_waist = torch.stack([file_data[f"sol_{n}"][loc] for n in self.waist_joint_names], dim=-1)
        self.cmd_waist_joints[slots] = cmd_waist.to(self.device, non_blocking=True)
        self.sol_waist_joints[slots] = sol_waist.to(self.device, non_blocking=True)

        cmd_arm = torch.stack([file_data[n][loc] for n in self.arm_joint_names], dim=-1)
        sol_arm = torch.stack([file_data[f"sol_{n}"][loc] for n in self.arm_joint_names], dim=-1)
        self.cmd_arm_joints[slots] = cmd_arm.to(self.device, non_blocking=True)
        self.sol_arm_joints[slots] = sol_arm.to(self.device, non_blocking=True)

        self.force_per_point[slots] = file_data["F_ext_base"][loc].to(self.device, non_blocking=True)
        self.torque_per_point[slots] = file_data["tau_ext_base"][loc].to(self.device, non_blocking=True)
        self.active_mask[slots] = file_data["active_mask"][loc].to(self.device, non_blocking=True)

        K_lin = file_data["K_robot_lin_per_group"][loc]
        K_ang = file_data["K_robot_ang_per_group"][loc]
        self.stiffness_per_group[slots] = torch.cat([K_lin, K_ang], dim=-1).to(self.device, non_blocking=True)


def load_active_buffer(
    dataset_dirs: Sequence[str],
    arm_joint_names: List[str],
    waist_joint_names: List[str],
    num_force_points: int,
    device: str | torch.device,
    n: int,
    cache_capacity: int | None = None,
    prewarm: bool = False,
) -> ActiveBuffer:
    """Read the manifests of ``dataset_dirs`` and create an (empty, all-stale) active buffer."""
    manifest = DatasetManifest.load(
        dataset_dirs,
        fields=_used_fields(arm_joint_names, waist_joint_names),
        cache_capacity=cache_capacity,
        prewarm=prewarm,
    )
    return ActiveBuffer(
        manifest=manifest,
        arm_joint_names=arm_joint_names,
        waist_joint_names=waist_joint_names,
        num_force_points=num_force_points,
        device=device,
        n=n,
    )
