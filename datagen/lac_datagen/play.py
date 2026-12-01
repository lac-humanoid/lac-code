"""Play back a generated episode in the MuJoCo viewer, drawn like the figures of the paper.

Two robots are shown in place: the original motion (the reference) as a translucent blue robot
and the augmented motion (the solved one, how the robot yields to the load) as the solid robot.
The loads are coloured lines on the augmented robot, their length proportional to the magnitude:

    green    f_ext    external force, at its contact point             0.018 m per N
    blue     tau_ext  external couple, at the link centre of mass      0.045 m per N m
    red      tau_vir  virtual torque of the chain filter, at the CoM   0.015 m per N m
    yellow   f_imp    impedance force of the admittance, at the CoM    0.018 m per N
    magenta  tau_imp  impedance torque of the admittance, at the CoM   0.015 m per N m

Which lines appear depends on what the file holds:

* **Single-sample debugging**: an episode saved by ``lac_datagen.replay --save_dir`` holds all
  quantities, so all lines are drawn (green for a force, blue for a couple, and red, yellow and
  magenta in both cases).
* **Batch production**: shard files (``lac_datagen.generate``) and dataset files
  (``lac_datagen.merge``) store only the external wrench about the link centre of mass, the
  way it is applied in training. Their playback draws exactly that, both lines at the link
  centre of mass: the force (green) and the stored torque (blue). In a force episode the
  stored torque is the moment of the force about the centre of mass, in a couple episode it
  is the couple. The contact point and the other three quantities are not stored.

    python -m lac_datagen.play --robot g1_23dof --file <replay, shard or dataset file> [--index 3]

``--index`` selects the episode of a shard or dataset file. ``--single`` leaves the original
motion out. The space bar pauses; T makes the robot transparent (a viewer shortcut), which
shows the part of a line that is inside or behind a link.

Datasets store the solved base motion as body-frame velocities and height; the base pose is
integrated from them (the base keeps roll and pitch at zero). Both robots are shown at the
stored base height. The legs hold the default standing pose in the data whatever that height
is, so the feet are below the floor when the base is low.
"""

from __future__ import annotations

import argparse
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

from .robot_model import RobotModel

# The original motion: the reference robot, drawn in one translucent colour.
ORIGINAL_RGBA = np.array([0.20, 0.70, 0.95, 0.30], dtype=np.float32)
LINE_RADIUS = 0.012   # m
# Free camera at the start: target point [m], distance [m], azimuth and elevation [deg].
CAMERA = ((0.0, 0.0, 0.75), 3.0, 150.0, -12.0)


@dataclass(frozen=True)
class LineStyle:
    """Colour and scale of one kind of line."""

    name: str
    what: str
    colour: str
    rgba: Tuple[float, float, float, float]
    scale: float   # length in m per N (forces) or per N m (torques)


F_EXT = LineStyle("f_ext", "external force, at its contact point", "green", (0.15, 0.85, 0.20, 1.0), 0.018)
TAU_EXT = LineStyle("tau_ext", "external couple, at the link CoM", "blue", (0.20, 0.20, 1.00, 1.0), 0.045)
TAU_VIR = LineStyle("tau_vir", "virtual torque of the chain filter", "red", (1.00, 0.20, 0.20, 1.0), 0.015)
F_IMP = LineStyle("f_imp", "impedance force of the admittance", "yellow", (1.00, 0.82, 0.15, 1.0), 0.018)
TAU_IMP = LineStyle("tau_imp", "impedance torque of the admittance", "magenta", (0.95, 0.35, 1.00, 1.0), 0.015)
# What batch files store: the wrench about the link CoM.
F_STORED = LineStyle("f_ext", "external force, drawn at the link CoM", "green", F_EXT.rgba, F_EXT.scale)
TAU_STORED = LineStyle(
    "tau", "stored torque about the link CoM (moment of the force, or the couple)", "blue", TAU_EXT.rgba, TAU_EXT.scale
)
BATCH_NOTE = "the stored wrench at the link CoM; contact point and other lines are not stored"


@dataclass
class Line:
    """One kind of line of an episode: a vector per frame and force point, and where it starts."""

    style: LineStyle
    vectors: np.ndarray                         # (T, N, 3), world frame
    start_local: Optional[np.ndarray] = None    # (N, 3) start point in the link frame; None: the link CoM


def load_episode(path: str, index: int = 0) -> Dict[str, np.ndarray]:
    """One episode from an episode, shard or dataset file."""
    z = np.load(path, allow_pickle=True)
    if "batch_size" not in z.files:
        return {k: z[k] for k in z.files}
    B = int(z["batch_size"])
    if not 0 <= index < B:
        raise IndexError(f"--index {index} out of range: the file holds {B} episodes")
    out = {}
    for k in z.files:
        a = z[k]
        out[k] = a[index] if a.ndim >= 1 and a.shape[0] == B and k not in ("library_paths",) else a
    return out


def base_trajectory(ep: Dict[str, np.ndarray], reference: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Base position (T, 3) and yaw (T,) integrated from the stored body-frame velocities."""
    prefix = "cmd" if reference else "sol"
    vx, vy = np.asarray(ep[f"{prefix}_vx"]), np.asarray(ep[f"{prefix}_vy"])
    wz = np.asarray(ep[f"{prefix}_base_ang_vel_yaw"])
    height = np.asarray(ep[f"{prefix}_base_height"])
    dt = 1.0 / float(ep["fps"])
    T = vx.shape[0]
    pos = np.zeros((T, 3))
    yaw = np.zeros(T)
    p, a = np.zeros(2), 0.0
    for i in range(T):
        if reference:
            # the reference at frame i is the command integrated over frames 0..i-1
            pos[i, :2], yaw[i] = p, a
            p = p + dt * np.array([np.cos(a) * vx[i] - np.sin(a) * vy[i], np.sin(a) * vx[i] + np.cos(a) * vy[i]])
            a = a + dt * wz[i]
        else:
            # the solved pose of frame i already includes the step taken at frame i
            a = a + dt * wz[i]
            p = p + dt * np.array([np.cos(a) * vx[i] - np.sin(a) * vy[i], np.sin(a) * vx[i] + np.cos(a) * vy[i]])
            pos[i, :2], yaw[i] = p, a
    pos[:, 2] = height
    return pos, yaw


def joint_trajectory(ep: Dict[str, np.ndarray], robot: RobotModel, reference: bool) -> np.ndarray:
    """Joint positions (T, J) in MuJoCo order."""
    prefix = "" if reference else "sol_"
    return np.stack([np.asarray(ep[f"{prefix}{name}"]) for name in robot.mujoco_joint_names], axis=1)


def qpos_trajectory(ep: Dict[str, np.ndarray], robot: RobotModel, reference: bool = False) -> np.ndarray:
    """Full ``qpos`` of every frame, and nothing else: (T, nq)."""
    pos, yaw = base_trajectory(ep, reference)
    joints = joint_trajectory(ep, robot, reference)
    T = pos.shape[0]
    qpos = np.zeros((T, int(robot.model.nq)))
    qpos[:, :3] = pos
    qpos[:, 3] = np.cos(yaw / 2)
    qpos[:, 6] = np.sin(yaw / 2)
    qpos[:, 7:] = joints
    return qpos


def world_wrenches(ep: Dict[str, np.ndarray], yaw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """External force and torque per frame and force point, rotated from the base to the world frame."""
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]

    def rot(v: np.ndarray) -> np.ndarray:
        out = v.copy()
        out[..., 0] = c * v[..., 0] - s * v[..., 1]
        out[..., 1] = s * v[..., 0] + c * v[..., 1]
        return out

    return rot(np.asarray(ep["F_ext_base"], dtype=np.float64)), rot(np.asarray(ep["tau_ext_base"], dtype=np.float64))


def episode_lines(ep: Dict[str, np.ndarray], yaw: np.ndarray) -> List[Line]:
    """The lines an episode can show, from the quantities it holds."""
    if "F_ext_world" in ep:
        # full layout (lac_datagen.replay): everything is stored, in the world frame
        lines = [Line(F_EXT, np.asarray(ep["F_ext_world"]), start_local=np.asarray(ep["p_app_link_frame"]))]
        for style, key in ((TAU_EXT, "couple_world"), (TAU_VIR, "tau_virt_world"),
                           (F_IMP, "F_drive_world"), (TAU_IMP, "tau_drive_world")):
            if key in ep:
                lines.append(Line(style, np.asarray(ep[key])))
        return lines
    # dataset layout: the external wrench about the link CoM only, in the base frame
    F, tau = world_wrenches(ep, yaw)
    return [Line(F_STORED, F), Line(TAU_STORED, tau)]


def add_line(scene: mujoco.MjvScene, start: np.ndarray, end: np.ndarray, rgba) -> None:
    """Append a line (a capsule) from ``start`` to ``end`` to the scene, if there is room for it."""
    start, end = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
    if scene.ngeom >= scene.maxgeom or float(np.linalg.norm(end - start)) < 1e-4:
        return
    geom = scene.geoms[scene.ngeom]
    rgba = np.asarray(rgba, dtype=np.float32)
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, LINE_RADIUS, start, end)
    scene.ngeom += 1


def draw_lines(
    scene: mujoco.MjvScene, robot: RobotModel, data: mujoco.MjData, active: np.ndarray,
    lines: List[Line], frame: int,
) -> None:
    """The lines of one frame, on the robot at the pose of ``data``."""
    for line in lines:
        for j in np.flatnonzero(active):
            body = robot.force_point_body_ids[j]
            if line.start_local is not None:
                start = data.xpos[body] + data.xmat[body].reshape(3, 3) @ line.start_local[j]
            else:
                start = data.xipos[body]
            add_line(scene, start, start + line.style.scale * line.vectors[frame, j], line.style.rgba)


def legend(lines: List[Line], active: np.ndarray, single: bool) -> Tuple[str, str]:
    """Two text columns: colour, and what is drawn in it. Lines that are zero throughout are left out."""
    rows = [] if single else [("light blue robot", "original motion")]
    rows.append(("solid robot", "augmented motion"))
    for line in lines:
        if np.abs(line.vectors[:, active]).max() > 1e-9:
            rows.append((f"{line.style.colour} line", f"{line.style.name}: {line.style.what}"))
    if any(line.style is F_STORED for line in lines):
        rows.append(("batch file", BATCH_NOTE))
    return "\n".join(r[0] for r in rows), "\n".join(r[1] for r in rows)


def add_ghost(
    scene: mujoco.MjvScene, model: mujoco.MjModel, data: mujoco.MjData,
    option: mujoco.MjvOption, perturb: mujoco.MjvPerturb, rgba: np.ndarray,
) -> int:
    """Append the robot at the pose of ``data`` to the scene, in one colour. Returns the number of geoms.

    Only the geoms of moving bodies are added, not the floor.
    """
    first = scene.ngeom
    mujoco.mjv_addGeoms(model, data, option, perturb, int(mujoco.mjtCatBit.mjCAT_DYNAMIC), scene)
    for i in range(first, scene.ngeom):
        scene.geoms[i].rgba[:] = rgba
    return scene.ngeom - first


def describe(ep: Dict[str, np.ndarray]) -> List[str]:
    names = [str(n) for n in ep["force_point_names"]]
    active = np.asarray(ep["active_mask"], dtype=bool)
    groups = [str(g) for g in ep["force_point_group_names"]]
    F = np.linalg.norm(ep["F_ext_base"], axis=-1).max(axis=0)
    tau = np.linalg.norm(ep["tau_ext_base"], axis=-1).max(axis=0)
    lines = [
        f"entry {int(ep['library_entry_id'])} ({ep['library_source_clip']}, frame {int(ep['library_source_frame'])}), "
        f"{'couple' if int(ep.get('couple_only', 0)) else 'force'} episode",
        "stiffness: " + ", ".join(
            f"{g}: K_lin={float(kl):.0f} N/m K_ang={float(ka):.0f} N m/rad"
            for g, kl, ka in zip(groups, ep["K_robot_lin_per_group"], ep["K_robot_ang_per_group"])
        ),
    ]
    for j in np.flatnonzero(active):
        lines.append(f"load on {names[j]}: peak force {F[j]:.1f} N, peak torque {tau[j]:.2f} N m")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", required=True)
    ap.add_argument("--file", required=True)
    ap.add_argument("--index", type=int, default=0, help="episode within a shard or dataset file")
    ap.add_argument("--mjcf", default=None)
    ap.add_argument("--single", action="store_true", help="show the augmented motion alone, without the original motion")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed")
    ap.add_argument("--once", action="store_true", help="stop after one pass instead of looping")
    args = ap.parse_args()

    import mujoco.viewer

    robot = RobotModel(args.robot, args.mjcf)
    model = robot.model
    ep = load_episode(args.file, args.index)
    print("\n".join(describe(ep)))
    qpos = qpos_trajectory(ep, robot, reference=False)
    qpos_ref = qpos_trajectory(ep, robot, reference=True)
    _pos, yaw = base_trajectory(ep, reference=False)
    lines = episode_lines(ep, yaw)
    active = np.asarray(ep["active_mask"], dtype=bool)
    columns = legend(lines, active, args.single)
    for colour, what in zip(*(c.split("\n") for c in columns)):
        print(f"  {colour:<18s}{what}")
    dt = 1.0 / float(ep["fps"])
    n_frames = qpos.shape[0]

    paused = {"on": False}

    def on_key(key: int) -> None:
        if key == ord(" "):
            paused["on"] = not paused["on"]

    data = mujoco.MjData(model)
    ref_data = mujoco.MjData(model)
    print("space: pause / resume; T: transparent robot; close the window to stop")
    with mujoco.viewer.launch_passive(
        model, data, show_left_ui=False, show_right_ui=False, key_callback=on_key
    ) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:], viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = CAMERA
        viewer.set_texts((
            mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
            columns[0] + "\nspace / T", columns[1] + "\npause / transparent robot",
        ))
        i = 0
        while viewer.is_running():
            t0 = time.time()
            data.qpos[:] = qpos[i]
            mujoco.mj_forward(model, data)
            viewer.user_scn.ngeom = 0
            if not args.single:
                ref_data.qpos[:] = qpos_ref[i]
                mujoco.mj_kinematics(model, ref_data)
                add_ghost(viewer.user_scn, model, ref_data, viewer.opt, viewer.perturb, ORIGINAL_RGBA)
            draw_lines(viewer.user_scn, robot, data, active, lines, i)
            viewer.sync()
            time.sleep(max(0.0, dt / max(args.speed, 1e-3) - (time.time() - t0)))
            if paused["on"]:
                continue
            i += 1
            if i == n_frames:
                if args.once:
                    break
                i = 0
    # The viewer renders in a thread of its own. Wait for it to finish before the interpreter
    # shuts the window system down, or the two can collide.
    for thread in threading.enumerate():
        if thread is not threading.current_thread():
            thread.join(timeout=5.0)


if __name__ == "__main__":
    main()
