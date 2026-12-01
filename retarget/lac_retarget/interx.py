"""Retarget InterX two-person clips onto two robots.

Per clip, in ``<out>/<clip>/``:

1. unpack the two persons and convert them to SMPL-X body joints (``interx_data``);
2. retarget each person alone with holosoma (``robot_only``, ``smplx``), in parallel;
3. retarget person 1 again, now with robot 2 fixed to its result from step 2 as the
   interaction partner (``DualKeypointOffsetRetargeter``), so that robot 1 makes the contacts
   of the clip without passing through robot 2;
4. write ``dual_retarget.npz``: ``qpos`` (T, 2*(7+dof)) of both robots and, per frame, the
   contacts between them (``contact_log_cross``: contact point, normal from geom1 to geom2,
   distance, and the bodies of geom1 ("active") and geom2 ("passive"); bodies of robot 2 carry
   the prefix ``r2_``). Intermediate files are removed.

    python -m lac_retarget.interx batch --robot g1_23dof \\
        --motions_zip /path/to/motions.zip --splits /path/to/splits --smplx_dir /path/to/smplx \\
        --out $LAC_DATA/g1_23dof/retarget/interx --workers 8

``batch`` runs every clip in its own process with a time limit and skips clips that already
have ``dual_retarget.npz``; ``_manifest.jsonl`` records the outcome of each clip.
``clip --clip_id G001T000A000R000 ...`` runs a single clip.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .paths import holosoma_dir, retarget_robot_urdf, scene_xml

SINGLE_THREAD_ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
SMPLX_FOOT_NAMES = ["L_Foot", "R_Foot"]


# ---- steps 1-2: per-person retargeting -------------------------------------------------
def prepare_and_retarget_single(clip_id: str, clip_dir: Path, robot, motions_zip: Path, smplx_dir: Path) -> None:
    from .interx_data import convert_one, extract_clip, load_neutral_smplx

    p1_raw, p2_raw = extract_clip(Path(motions_zip), clip_id, clip_dir)
    for_rt = clip_dir / "for_rt"
    for_rt.mkdir(exist_ok=True)
    model = load_neutral_smplx(str(smplx_dir), num_betas=10)
    convert_one(p1_raw, for_rt / "P1.npz", model, src_fps=120, dst_fps=30)
    convert_one(p2_raw, for_rt / "P2.npz", model, src_fps=120, dst_fps=30)

    procs = []
    for person in ("P1", "P2"):
        save_dir = clip_dir / "retarget_results" / person
        save_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "holosoma_retargeting.examples.robot_retarget",
            "--task-type", "robot_only",
            "--data-format", "smplx",
            "--robot", robot.retarget_type,
            "--task-name", person,
            "--data-path", str(for_rt.resolve()),
            "--save-dir", str(save_dir.resolve()),
        ]
        procs.append(subprocess.Popen(cmd, cwd=holosoma_dir(), stdout=sys.stdout, stderr=subprocess.STDOUT))
    rcs = [p.wait() for p in procs]
    if any(rcs):
        raise RuntimeError(f"single-person retargeting failed: return codes {rcs}")


# ---- step 3: robot 1 with robot 2 as partner -------------------------------------------
def dual_task_constants(robot):
    """holosoma task constants for the two-robot scene ``<robot>_w_<robot>.xml``."""
    from holosoma_retargeting.config_types.data_type import MotionDataConfig
    from holosoma_retargeting.config_types.robot import RobotConfig
    from holosoma_retargeting.config_types.task import TaskConfig
    from holosoma_retargeting.examples.robot_retarget import create_task_constants

    constants = create_task_constants(
        robot_config=RobotConfig(robot_type=robot.retarget_type),
        motion_data_config=MotionDataConfig(data_format="smplx", robot_type=robot.retarget_type),
        task_config=TaskConfig(),
        task_type="object_interaction",
    )
    # The "object" is the second robot: the retargeter then loads <robot>_w_<robot>.xml.
    constants.OBJECT_NAME = Path(retarget_robot_urdf(robot)).stem
    constants.OBJECT_URDF_FILE = None
    constants.OBJECT_MESH_FILE = None
    constants.SCENE_XML_SUFFIX = ""
    return constants


def retarget_dual(clip_dir: Path, robot, passive_surface_count: int = 500) -> Path:
    from holosoma_retargeting.config_types.retargeter import FootLockConfig, SelfCollisionConfig
    from holosoma_retargeting.examples.robot_retarget import (
        extract_foot_sticking_sequence_velocity,
        preprocess_motion_data,
    )

    from .retargeters import dual_retargeter_class

    nq = 7 + robot.num_joints
    retargeter = dual_retargeter_class(robot)(
        task_constants=dual_task_constants(robot),
        object_urdf_path=None,
        q_a_init_idx=-7,
        activate_foot_sticking=False,
        activate_obj_non_penetration=True,
        activate_joint_limits=True,
        step_size=0.1,
        collision_detection_threshold=0.03,
        penetration_tolerance=5e-3,
        foot_sticking_tolerance=1e-3,
        foot_lock=FootLockConfig(),
        self_collision=SelfCollisionConfig(),
        visualize=False,
        debug=False,
        passive_surface_count=passive_surface_count,
    )
    active = np.load(clip_dir / "for_rt" / "P1.npz")
    human_joints = active["global_joint_positions"]
    passive_qpos = np.load(clip_dir / "retarget_results" / "P2" / "P2.npz")["qpos"][:, :nq]
    init_qpos = np.load(clip_dir / "retarget_results" / "P1" / "P1.npz")["qpos"][:, :nq]
    T = min(human_joints.shape[0], passive_qpos.shape[0], init_qpos.shape[0])
    human_joints, passive_qpos, init_qpos = human_joints[:T], passive_qpos[:T], init_qpos[:T]

    smpl_scale = retargeter.task_constants.ROBOT_HEIGHT / float(active["height"])
    human_joints = preprocess_motion_data(human_joints, retargeter, SMPLX_FOOT_NAMES, smpl_scale)
    foot_sticking = extract_foot_sticking_sequence_velocity(human_joints, retargeter.demo_joints, SMPLX_FOOT_NAMES)
    out = clip_dir / "R1_dual.npz"
    retargeter.retarget_motion(
        human_joint_motions=human_joints,
        passive_robot_qpos=passive_qpos,
        foot_sticking_sequences=foot_sticking,
        q_a_init=init_qpos[0],
        q_nominal_list=None,
        original=True,
        dest_res_path=str(out),
    )
    return out


# ---- step 4: pack both robots and their contacts ---------------------------------------
def pack(r1_npz: Path, r2_npz: Path, scene: Path, out_path: Path, nq: int) -> tuple[int, int, float]:
    import mujoco

    r1 = np.load(r1_npz, allow_pickle=True)["qpos"][:, :nq]
    r2 = np.load(r2_npz)["qpos"][:, :nq]
    T = min(r1.shape[0], r2.shape[0])
    qpos = np.zeros((T, 2 * nq), dtype=np.float32)
    qpos[:, :nq] = r1[:T]
    qpos[:, nq:] = r2[:T]

    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    geom_body = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or "" for g in range(m.ngeom)]
    geom_name = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
    log = []
    for t in range(T):
        d.qpos[: 2 * nq] = qpos[t]
        mujoco.mj_forward(m, d)
        mujoco.mj_collision(m, d)
        frame = []
        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 < 0 or g2 < 0:
                continue
            n1, n2 = geom_name[g1], geom_name[g2]
            if "ground" in n1 or "ground" in n2 or "floor" in n1 or "floor" in n2:
                continue
            b1, b2 = geom_body[g1], geom_body[g2]
            if b1.startswith("r2_") == b2.startswith("r2_"):
                continue
            frame.append({
                "dist": float(c.dist),
                "active_body_name": b1, "passive_body_name": b2,
                "active_geom_name": n1, "passive_geom_name": n2,
                "pos_world": np.asarray(c.pos, dtype=np.float64).copy(),
                "normal_world": np.asarray(c.frame[:3], dtype=np.float64).copy(),
            })
        log.append(frame)
    tmp = out_path.with_suffix(".partial.npz")
    np.savez(tmp, qpos=qpos, contact_log_cross=np.array(log, dtype=object), fps=30, robot_model_path=str(scene))
    os.rename(tmp, out_path)
    n_frames = sum(1 for fc in log if len(fc) > 0)
    total = sum(len(fc) for fc in log)
    max_pen = -float(min(c["dist"] for fc in log for c in fc)) if total > 0 else 0.0
    return n_frames, total, max_pen


def run_clip(clip_id: str, out_root: Path, robot, motions_zip: Path, smplx_dir: Path, keep: str = "none") -> Path:
    clip_dir = Path(out_root) / clip_id
    clip_dir.mkdir(parents=True, exist_ok=True)
    single_done = all((clip_dir / "retarget_results" / p / f"{p}.npz").is_file() for p in ("P1", "P2"))
    if not single_done:
        prepare_and_retarget_single(clip_id, clip_dir, robot, motions_zip, smplx_dir)
    r1 = retarget_dual(clip_dir, robot)
    out = clip_dir / "dual_retarget.npz"
    scene = holosoma_dir() / scene_xml(robot, Path(retarget_robot_urdf(robot)).stem)
    n_frames, total, max_pen = pack(r1, clip_dir / "retarget_results" / "P2" / "P2.npz", scene, out, 7 + robot.num_joints)
    print(f"[interx] {clip_id}: {n_frames} contact frames, {total} contacts, max penetration {max_pen * 100:.2f} cm")
    if keep != "all":
        for p in (clip_dir / "motions", clip_dir / "retarget_results", r1, clip_dir / "for_rt"):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.is_file():
                p.unlink()
    return out


# ---- batch -----------------------------------------------------------------------------
def load_clip_list(spec: str, splits_dir: Path | None) -> list[str]:
    if spec in {"all", "train", "val", "test"}:
        if splits_dir is None:
            raise ValueError("--splits is required for --clips all/train/val/test")
        path = Path(splits_dir) / f"{spec}.txt"
    else:
        path = Path(spec)
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def _is_done(clip_dir: Path) -> bool:
    f = clip_dir / "dual_retarget.npz"
    if not f.is_file() or f.stat().st_size == 0:
        return False
    try:
        with np.load(f, allow_pickle=True) as z:
            return all(k in z.files for k in ("qpos", "contact_log_cross", "fps", "robot_model_path"))
    except Exception:
        return False


_CFG: dict = {}


def _init(cfg: dict) -> None:
    _CFG.update(cfg)


def _worker(clip_id: str) -> dict:
    root = Path(_CFG["out"])
    t0 = time.monotonic()
    if _is_done(root / clip_id):
        return {"clip_id": clip_id, "status": "skip", "wall_s": 0.0}
    print(f"[start pid={os.getpid()}] {clip_id}", flush=True)
    log_path = root / "logs" / f"{clip_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "lac_retarget.interx", "clip",
        "--clip_id", clip_id, "--robot", _CFG["robot"], "--out", str(root),
        "--motions_zip", _CFG["motions_zip"], "--smplx_dir", _CFG["smplx_dir"], "--keep", _CFG["keep"],
    ]
    try:
        with open(log_path, "w") as logf:
            p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env={**os.environ, **SINGLE_THREAD_ENV},
                                 start_new_session=True)
            try:
                rc = p.wait(timeout=_CFG["timeout"])
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
                return {"clip_id": clip_id, "status": "timeout", "wall_s": round(time.monotonic() - t0, 2)}
        if rc != 0:
            tail = log_path.read_text()[-400:] if log_path.is_file() else ""
            return {"clip_id": clip_id, "status": f"crash:rc{rc}", "wall_s": round(time.monotonic() - t0, 2), "stderr_tail": tail}
        status = "ok" if _is_done(root / clip_id) else "crash:no_output"
        return {"clip_id": clip_id, "status": status, "wall_s": round(time.monotonic() - t0, 2)}
    except Exception as e:  # noqa: BLE001
        return {"clip_id": clip_id, "status": f"crash:{type(e).__name__}", "wall_s": round(time.monotonic() - t0, 2),
                "stderr_tail": str(e)[:400]}


def batch(args, robot) -> int:
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    clips = load_clip_list(args.clips, args.splits)
    if args.limit:
        clips = clips[: args.limit]
    cfg = dict(out=str(root), robot=robot.name, motions_zip=str(Path(args.motions_zip).resolve()),
               smplx_dir=str(Path(args.smplx_dir).resolve()), keep=args.keep, timeout=float(args.timeout))
    print(f"[batch] {len(clips)} clips, {args.workers} workers, {args.timeout:.0f} s per clip -> {root}", flush=True)
    counts: dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(cfg,)) as pool:
        futures = {pool.submit(_worker, c): c for c in clips}
        for fut in as_completed(futures):
            rec = fut.result()
            rec["ts"] = datetime.now(timezone.utc).isoformat()
            with open(root / "_manifest.jsonl", "a") as mf:
                mf.write(json.dumps(rec) + "\n")
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            if rec["status"] != "skip":
                print(f"[{sum(counts.values())}/{len(clips)}] {rec['clip_id']} {rec['status']} {rec['wall_s']:.0f} s", flush=True)
    print(f"[batch] done: {counts}")
    return 0 if all(k in ("ok", "skip") for k in counts) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("clip", "batch"):
        p = sub.add_parser(name)
        p.add_argument("--robot", default=os.environ.get("LAC_ROBOT", "g1_23dof"))
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--motions_zip", type=Path, required=True)
        p.add_argument("--smplx_dir", type=Path, required=True, help="directory with SMPLX_NEUTRAL.npz")
        p.add_argument("--keep", choices=("none", "all"), default="none", help="keep intermediate files")
        if name == "clip":
            p.add_argument("--clip_id", required=True)
        else:
            p.add_argument("--clips", default="all", help="all/train/val/test (from --splits) or a file of clip ids")
            p.add_argument("--splits", type=Path, default=None, help="InterX splits directory (all.txt, ...)")
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--timeout", type=float, default=1800.0, help="seconds per clip")
            p.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    from lac_robots import get_robot

    robot = get_robot(args.robot)
    if args.cmd == "clip":
        out, mz, sx = Path(args.out).resolve(), Path(args.motions_zip).resolve(), Path(args.smplx_dir).resolve()
        # holosoma resolves models/ relative to its package directory.
        os.chdir(holosoma_dir())
        run_clip(args.clip_id, out, robot, mz, sx, keep=args.keep)
        return 0
    return batch(args, robot)


if __name__ == "__main__":
    raise SystemExit(main())
