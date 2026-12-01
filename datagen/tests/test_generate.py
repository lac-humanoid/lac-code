"""Checks on the generation driver, on a synthetic contact library of two entries per robot.

Run with ``python -m pytest datagen/tests``.
"""

from __future__ import annotations

import numpy as np
import pytest
from lac_robots import ROBOT_NAMES

import lac_datagen.generate as generate_module
from lac_datagen.check import check_file
from lac_datagen.contact_library import open_library
from lac_datagen.generate import _child_argv, parse_args, parse_shards, run_shard
from lac_datagen.layout import MANIFEST_NAME, shard_file_name
from lac_datagen.manifest import write_manifest
from lac_datagen.merge import merge
from lac_datagen.robot_model import RobotModel
from lac_datagen.solver import SolverConfig, solve_entry


@pytest.fixture(scope="module", params=ROBOT_NAMES)
def robot(request):
    return RobotModel(request.param)


def write_library(path, robot: RobotModel, loaded_slots) -> str:
    """A contact library with one entry per item of ``loaded_slots`` (default upper-body pose)."""
    E, N = len(loaded_slots), robot.n_points
    active = np.zeros((E, N), dtype=bool)
    p_app = np.zeros((E, N, 3), dtype=np.float32)
    normal = np.zeros((E, N, 3), dtype=np.float32)
    for e, j in enumerate(loaded_slots):
        active[e, j] = True
        p_app[e, j] = robot.com_locals[j] + np.array([0.02, 0.0, 0.01])
        normal[e, j] = [0.0, 0.6 if j % 2 == 0 else -0.6, -0.8]
    upper = np.array([robot.spec.default_joint_pos[i] for i in robot.upper_index], dtype=np.float32)
    np.savez(
        path,
        active_mask=active,
        p_app_link=p_app,
        normal_body=normal,
        upper_pose=np.tile(upper, (E, 1)),
        source_clip=np.array(["synthetic"] * E),
        source_frame=np.arange(E),
        entry_id=np.arange(E),
        force_point_names=np.array(robot.force_point_names),
        force_point_link_names=np.array(robot.force_point_links),
    )
    return str(path)


@pytest.fixture(scope="module")
def hand_library(robot, tmp_path_factory):
    path = tmp_path_factory.mktemp("library") / "hands.npz"
    return open_library(robot, write_library(path, robot, robot.hand_slots))


def test_parse_shards():
    assert parse_shards("0:6:2,9,20:22") == [0, 2, 4, 9, 20, 21]
    with pytest.raises(ValueError):
        parse_shards("0:4,3")       # shard 3 twice
    with pytest.raises(ValueError):
        parse_shards("1:2:3:4")


def test_worker_command_line_has_no_shard_options():
    argv = ["--robot", "g1_23dof", "--parallel_workers", "4", "--shards=0:8", "--total_shards", "8",
            "--out_dir", "x", "--shard_offset", "2"]
    assert _child_argv(argv) == ["--robot", "g1_23dof", "--out_dir", "x"]


def test_abbreviated_options_are_rejected():
    base = ["--robot", "g1_23dof", "--mode", "force", "--library", "a.npz", "--out_dir", "x"]
    assert parse_args(base + ["--parallel_workers", "4"]).parallel_workers == 4
    with pytest.raises(SystemExit):
        # A worker started with "--parallel 4" left in its command line would start workers itself.
        parse_args(base + ["--parallel", "4"])


def test_generate_check_merge(robot, hand_library, tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "dataset"
    collected, abandoned, attempts, n_files = run_shard(
        robot=robot, library=hand_library, mode="force", out_dir=str(raw), seed=0,
        shard_id=0, num_shards=1, chunk_episodes=1, progress_every_entries=0,
    )
    assert collected + abandoned == len(hand_library) == 2
    assert collected >= 1 and n_files == collected and attempts >= 2

    # a second run must not write into the output of the first
    with pytest.raises(FileExistsError):
        run_shard(robot=robot, library=hand_library, mode="force", out_dir=str(raw), shard_id=0, num_shards=1)

    # the driver makes attempt i of entry k with restart_index = k * max_seeds + i in the shard of k
    first = np.load(raw / shard_file_name(0, 0), allow_pickle=True)
    problems, _load = check_file(first, robot.spec, "force", SolverConfig())
    assert problems == []
    k, attempt = int(first["sequential_local_idx"][0]), int(first["ik_seed_used"][0])
    assert int(first["rng_restart_index"][0]) == k * 10 + attempt
    again = solve_entry(robot, hand_library.get(k), mode="force", seed=0, shard_id=0, restart_index=k * 10 + attempt)
    assert again is not None
    for key in ("F_ext_base", "tau_ext_base", "sol_base_height", "K_robot_lin_per_group"):
        assert np.array_equal(first[key][0], again[key]), key

    counts = merge([raw], out, verbose=False)
    assert counts["episodes"] == collected and counts["abandoned"] == abandoned
    manifest = write_manifest(out, verbose=False)
    assert (out / MANIFEST_NAME).exists()
    assert int(manifest["total_traj"]) == collected
    assert np.all(manifest["couple_only"] == 0) and np.all(manifest["peak_hand_force"] >= 15.0)
    with pytest.raises(FileExistsError):
        merge([raw], out, verbose=False)


def test_finished_episodes_are_written_when_the_solver_raises(robot, hand_library, tmp_path, monkeypatch):
    def solve_first_entry_only(robot_, entry, **kwargs):
        if int(entry["entry_id"]) == 1:
            raise RuntimeError("no solution at frame 3")
        return {"n_frames": np.array(1), "marker": np.array(float(entry["entry_id"]))}

    monkeypatch.setattr(generate_module, "solve_entry", solve_first_entry_only)
    with pytest.raises(RuntimeError, match="no solution"):
        run_shard(robot=robot, library=hand_library, mode="force", out_dir=str(tmp_path), progress_every_entries=0)
    written = np.load(tmp_path / shard_file_name(0, 0), allow_pickle=True)
    assert int(written["batch_size"]) == 1 and list(written["sequential_local_idx"]) == [0]


def test_listed_entries_stay_in_their_shard(robot, hand_library, tmp_path):
    # entry 1 belongs to shard 1 of 2, so shard 0 has nothing to do
    assert run_shard(
        robot=robot, library=hand_library, mode="force", out_dir=str(tmp_path), entry_indices=[1],
        shard_id=0, num_shards=2,
    ) == (0, 0, 0, 0)
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ValueError):
        run_shard(robot=robot, library=hand_library, mode="force", out_dir=str(tmp_path), entry_indices=[2])
    with pytest.raises(ValueError):
        run_shard(robot=robot, library=hand_library, mode="force", out_dir=str(tmp_path), shard_id=2, num_shards=2)


def test_couple_run_refuses_entries_that_take_no_couple(robot, tmp_path):
    no_couple = [j for j in range(robot.n_points) if not robot.couple_enabled[j]]
    if not no_couple:
        pytest.skip("every force point of this robot takes couples")
    library = open_library(robot, write_library(tmp_path / "torso.npz", robot, [robot.hand_slots[0], no_couple[0]]))
    with pytest.raises(ValueError, match="takes no couple"):
        run_shard(robot=robot, library=library, mode="couple", out_dir=str(tmp_path / "raw"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
