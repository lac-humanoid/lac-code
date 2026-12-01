"""End-to-end checks on one synthetic episode per mode and robot.

No contact library is needed: the entry is built by hand (default upper-body pose, a contact
on the left hand).

Run with ``python -m pytest datagen/tests``.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from lac_robots import ROBOT_NAMES

import lac_datagen.solver as solver_module
from lac_datagen.generate import stack_episodes
from lac_datagen.layout import dataset_keys
from lac_datagen.play import (
    ORIGINAL_RGBA,
    add_ghost,
    add_line,
    base_trajectory,
    episode_lines,
    load_episode,
    qpos_trajectory,
    world_wrenches,
)
from lac_datagen.robot_model import RobotModel
from lac_datagen.solver import SolverConfig, solve_entry


@pytest.fixture(scope="module", params=ROBOT_NAMES)
def robot(request):
    return RobotModel(request.param)


def synthetic_entry(robot: RobotModel) -> dict:
    lh = robot.hand_slots[0]
    active = np.zeros(robot.n_points, dtype=bool)
    active[lh] = True
    p_app = np.zeros((robot.n_points, 3), dtype=np.float32)
    normal = np.zeros((robot.n_points, 3), dtype=np.float32)
    p_app[lh] = robot.com_locals[lh] + np.array([0.02, 0.0, 0.01])
    normal[lh] = [0.0, 0.6, -0.8]
    upper = np.array([robot.spec.default_joint_pos[i] for i in robot.upper_index], dtype=np.float32)
    return dict(entry_id=0, source_clip="synthetic", source_frame=0, upper_pose=upper,
                active_mask=active, p_app_link=p_app, normal_body=normal, library_idx=0)


def solve(robot, mode, capture=None):
    """First accepted attempt; ``capture`` receives the internal solution of that attempt."""
    original = solver_module._build_episode

    def spy(*args, **kwargs):
        if capture is not None:
            capture["sol"] = kwargs["sol"]
        return original(*args, **kwargs)

    solver_module._build_episode = spy
    try:
        for attempt in range(10):
            episode = solve_entry(robot, synthetic_entry(robot), mode=mode, seed=0, shard_id=0,
                                  restart_index=attempt, layout="full")
            if episode is not None:
                return episode
    finally:
        solver_module._build_episode = original
    raise AssertionError(f"no accepted attempt in mode {mode}")


@pytest.fixture(scope="module")
def force_case(robot):
    capture = {}
    return solve(robot, "force", capture), capture["sol"]


@pytest.fixture(scope="module")
def couple_episode(robot):
    return solve(robot, "couple")


def test_force_episode_structure(robot, force_case):
    ep, _sol = force_case
    cfg = SolverConfig()
    lh = robot.hand_slots[0]
    assert set(dataset_keys(robot.joint_names)) <= set(ep)
    assert int(ep["couple_only"]) == 0
    F = np.linalg.norm(ep["F_ext_base"], axis=-1)                # (T, N)
    assert F[:, [j for j in range(robot.n_points) if j != lh]].max() == 0.0
    peak = F.sum(axis=-1).max()
    assert cfg.gates.min_sum_peak_force <= peak <= cfg.gates.sum_peak_force_limit
    # the rotation into the base frame keeps norms
    assert np.allclose(np.linalg.norm(ep["F_ext_world"], axis=-1), F, atol=1e-12)
    # the stored torque is the moment of the force about the link centre of mass: orthogonal to it
    dots = np.einsum("tk,tk->t", ep["tau_ext_world"][:, lh], ep["F_ext_world"][:, lh])
    assert np.abs(dots).max() < 1e-9
    # the torso group has no angular channel
    assert ep["K_robot_ang_per_group"][list(robot.group_names).index("torso")] == 0.0
    # legs stay at the default pose
    for i in robot.leg_index:
        name = robot.joint_names[i]
        assert np.abs(ep[f"sol_{name}"] - ep[name]).max() < 1e-9


def test_couple_episode_structure(robot, couple_episode):
    ep = couple_episode
    cfg = SolverConfig()
    lh = robot.hand_slots[0]
    assert int(ep["couple_only"]) == 1
    assert np.abs(ep["F_ext_base"]).max() == 0.0
    c = np.linalg.norm(ep["tau_ext_base"], axis=-1)              # (T, N)
    assert c[:, [j for j in range(robot.n_points) if j != lh]].max() == 0.0
    assert cfg.couple.min_sum_peak <= c[:, lh].max() <= cfg.couple.mag_sample_max + 1e-9
    # the stored torque is the couple itself, on the envelope of the event
    assert np.allclose(ep["tau_ext_world"], ep["couple_world"], atol=0.0)
    direction = ep["couple_world"][:, lh] / np.maximum(np.linalg.norm(ep["couple_world"][:, lh], axis=-1, keepdims=True), 1e-12)
    loaded = ep["time_profile"] > 0
    assert np.allclose(direction[loaded], direction[loaded][0], atol=1e-9)


def test_attempt_is_reproducible(robot, force_case):
    ep, _sol = force_case
    again = solve_entry(robot, synthetic_entry(robot), mode="force", seed=int(ep["rng_seed"]), shard_id=0,
                        restart_index=int(ep["rng_restart_index"]), layout="full")
    assert again is not None
    for key in ep:
        if ep[key].dtype != object:
            assert np.array_equal(ep[key], again[key], equal_nan=True), key


def test_playback_reconstructs_the_solved_motion(robot, force_case):
    ep, sol = force_case
    pos, yaw = base_trajectory(ep, reference=False)
    assert np.abs(pos - sol.base_pos).max() < 1e-9
    quat = np.stack([np.cos(yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2)], axis=1)
    assert np.abs(quat - sol.base_quat).max() < 1e-9
    qpos = qpos_trajectory(ep, robot)
    assert np.abs(qpos[:, 7:] - sol.joint_pos).max() == 0.0
    F_world, tau_world = world_wrenches(ep, yaw)
    assert np.abs(F_world - ep["F_ext_world"]).max() < 1e-9
    assert np.abs(tau_world - ep["tau_ext_world"]).max() < 1e-9


def test_playback_reads_stacked_files(robot, force_case, tmp_path):
    ep, _sol = force_case
    episode = {k: ep[k] for k in dataset_keys(robot.joint_names)}
    stacked = stack_episodes([episode, episode])
    path = tmp_path / "episodes_shard00000_part0000.npz"
    np.savez(path, **stacked)
    one = load_episode(str(path), index=1)
    assert np.array_equal(one["F_ext_base"], ep["F_ext_base"])
    assert np.array_equal(qpos_trajectory(one, robot), qpos_trajectory(ep, robot))
    scene = mujoco.MjvScene(robot.model, maxgeom=1000)
    n0 = scene.ngeom
    add_line(scene, np.zeros(3), np.array([0.0, 0.0, 0.3]), (1.0, 0.0, 0.0, 1.0))
    assert scene.ngeom == n0 + 1
    # a line is a capsule between its two points: half-length 0.15
    assert abs(float(scene.geoms[n0].size[2]) - 0.15) < 1e-6
    # the original motion is added to the scene geom by geom, in one colour, without the floor
    data = mujoco.MjData(robot.model)
    data.qpos[:] = qpos_trajectory(ep, robot, reference=True)[0]
    mujoco.mj_kinematics(robot.model, data)
    n_ghost = add_ghost(scene, robot.model, data, mujoco.MjvOption(), mujoco.MjvPerturb(), ORIGINAL_RGBA)
    assert n_ghost > robot.n_joints and scene.ngeom == n0 + 1 + n_ghost
    assert all(np.allclose(scene.geoms[i].rgba, ORIGINAL_RGBA) for i in range(n0 + 1, scene.ngeom))


def test_playback_lines_of_the_two_layouts(robot, force_case, couple_episode):
    ep, _sol = force_case
    _pos, yaw = base_trajectory(ep, reference=False)
    # full layout (single-sample debugging): all five kinds of lines
    assert [line.style.name for line in episode_lines(ep, yaw)] == ["f_ext", "tau_ext", "tau_vir", "f_imp", "tau_imp"]
    # dataset layout (batch production): the stored wrench about the link CoM, both lines at the CoM
    stored = episode_lines({k: ep[k] for k in dataset_keys(robot.joint_names)}, yaw)
    assert [line.style.name for line in stored] == ["f_ext", "tau"]
    assert all(line.start_local is None for line in stored)
    assert np.allclose(stored[0].vectors, ep["F_ext_world"], atol=1e-9)
    assert np.allclose(stored[1].vectors, ep["tau_ext_world"], atol=1e-9)     # the moment of the force
    # a couple episode: no force, and the stored torque is the couple
    _pos, yaw = base_trajectory(couple_episode, reference=False)
    stored = episode_lines({k: couple_episode[k] for k in dataset_keys(robot.joint_names)}, yaw)
    assert np.abs(stored[0].vectors).max() == 0.0
    assert np.allclose(stored[1].vectors, couple_episode["couple_world"], atol=1e-9)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
