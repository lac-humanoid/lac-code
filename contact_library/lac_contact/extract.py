"""Extract contact entries from retargeted clips.

Two inputs are supported, both produced by ``retarget/``:

* ``omomo``: single robot with an object, ``<clip>_original.npz`` with ``qpos`` (T, 7+J+7),
  ``contact_log`` (per frame: robot-object contacts), ``cost``, ``human_joints``,
  ``contact_geom_names`` and ``object_name``.
* ``interx``: two robots, ``<clip>/dual_retarget.npz`` with ``qpos`` (T, 2*(7+J)) and
  ``contact_log_cross`` (per frame: contacts between the robots). Bodies of the second robot
  carry the prefix ``r2_``. Every contact frame gives up to two entries, one per robot.

For each frame with contacts on force-point links, the contacts are grouped by link and the
deepest one (most negative distance) is kept. Its point and normal are expressed in the link
frame of the robot model used for data generation. For robots whose retargeting model places
links differently (``robot.contact_frames_from_retarget_model``), the forward kinematics are
those of the retargeting model and the point is shifted by ``robot.retarget_link_offsets``.
"""

from __future__ import annotations

import glob
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from . import schema
from .geometry import contact_to_body_frame, quat_to_mat, raw_mesh_distance
from .health import HealthThresholds, JointLimitTable, check_clip

R2_PREFIX = "r2_"


@dataclass
class ClipResult:
    clip: str
    status: str  # "ok", "rejected", or for InterX "r1 rejected" / "r2 rejected"
    reason: str
    entries: Optional[Dict[str, np.ndarray]]  # stacked entries of the clip, or None
    n_entries: int
    n_other_contacts: int  # contacts on links that are not force points (legs, ...)


def find_clips(source: str, root: Path) -> List[Path]:
    root = Path(root)
    if source == "omomo":
        paths = glob.glob(str(root / "*_original.npz"))
    elif source == "interx":
        paths = glob.glob(str(root / "*" / "dual_retarget.npz"))
    else:
        raise ValueError(f"unknown source {source!r}")
    return [Path(p) for p in sorted(paths)]


def clip_name(source: str, path: Path) -> str:
    if source == "interx":
        return path.parent.name
    name = path.stem
    for suffix in ("_original", "_augmented"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


class _Extractor:
    """Per-process state: robot model, force-point lookup, joint limits."""

    def __init__(
        self,
        robot,
        mjcf_path: str,
        thresholds: HealthThresholds,
        apply_health: bool,
        retarget_model_path: Optional[str] = None,
    ):
        self.robot = robot
        self.model = mujoco.MjModel.from_xml_path(mjcf_path)
        self.data = mujoco.MjData(self.model)
        self.nq_robot = 7 + robot.num_joints
        if self.model.nq != self.nq_robot:
            raise ValueError(f"{mjcf_path}: nq={self.model.nq}, expected {self.nq_robot} for {robot.name}")
        self.n_points = len(robot.force_points)
        self.slot_of_link = {link: i for i, link in enumerate(robot.force_point_links)}
        if robot.retarget_body_aliases is None:
            raise ValueError(
                f"{robot.name}: retarget_body_aliases is not recorded yet; add the retargeting-model "
                "bodies attached to force-point links to the robot specification"
            )
        self.aliases = dict(robot.retarget_body_aliases)
        for link in robot.force_point_links:
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, link) < 0:
                raise ValueError(f"force-point link {link!r} is not a body of {mjcf_path}")
        self.body_id = {link: self.model.body(link).id for link in robot.force_point_links}
        # Forward kinematics for putting contacts into link frames: the data-generation model,
        # or the retargeting model the contacts were computed on.
        self.fk_model, self.fk_data, self.fk_body_id = self.model, self.data, self.body_id
        self.link_offset: Dict[str, np.ndarray] = {}
        if robot.contact_frames_from_retarget_model:
            if retarget_model_path is None:
                raise ValueError(f"{robot.name}: contacts are put into link frames with the retargeting model; pass its MJCF")
            self.fk_model = mujoco.MjModel.from_xml_path(str(retarget_model_path))
            self.fk_data = mujoco.MjData(self.fk_model)
            _check_same_joints(self.model, self.fk_model, str(retarget_model_path))
            for body in list(robot.force_point_links) + list(self.aliases):
                if mujoco.mj_name2id(self.fk_model, mujoco.mjtObj.mjOBJ_BODY, body) < 0:
                    raise ValueError(f"{body!r} is not a body of the retargeting model {retarget_model_path}")
            self.fk_body_id = {link: self.fk_model.body(link).id for link in robot.force_point_links}
            self.link_offset = {k: np.asarray(v, dtype=np.float64) for k, v in robot.retarget_link_offsets.items()}
        self.upper_idx = 7 + np.array(robot.index(robot.upper_body_joint_names), dtype=np.int64)
        # Hand regions: force points that together play the part of a one-link hand.
        self.regions = [list(r) for r in robot.hand_region_slots]
        self.limits = JointLimitTable.from_model(self.model, robot)
        self.waist = None
        if robot.waist_reference_from_torso:
            self.waist = _WaistReference(self.model, robot, self.limits)
        self.th = thresholds
        self.apply_health = apply_health

    # ---- helpers -----------------------------------------------------------------------
    def _link(self, body_name: str) -> str:
        return self.aliases.get(body_name, body_name)

    @staticmethod
    def _depth_key(item) -> float:
        d = float(item[0].get("dist", 0.0))
        return float("inf") if np.isnan(d) else d

    def _forward(self, q_robot: np.ndarray) -> None:
        self.fk_data.qpos[: self.fk_model.nq] = 0.0
        self.fk_data.qpos[: self.nq_robot] = q_robot[: self.nq_robot]
        mujoco.mj_forward(self.fk_model, self.fk_data)

    def _merge_regions(self, buckets: Dict[int, list]) -> Optional[Dict[int, int]]:
        """Within each hand region keep only the force point holding the region's deepest contact
        (on a tie the first of the region, the hand), as within one link. Returns the number of
        contacts of the whole region for each kept point, or None if nothing was merged."""
        counts = None
        for region in self.regions:
            present = [s for s in region if s in buckets]
            if len(present) < 2:
                continue
            best = min(present, key=lambda s: min(self._depth_key(item) for item in buckets[s]))
            counts = {} if counts is None else counts
            counts[best] = sum(len(buckets[s]) for s in present)
            for s in present:
                if s != best:
                    del buckets[s]
        return counts

    def _dense_entry(
        self, q_robot: np.ndarray, buckets: Dict[int, list], counts: Optional[Dict[int, int]] = None
    ) -> Dict[str, np.ndarray]:
        """FK at ``q_robot`` and fill the per-slot arrays from bucketed contacts.

        ``buckets[slot]`` is a list of ``(contact, link_name, negate_normal)``; ``counts`` overrides
        the number of merged contacts of a slot (hand regions).
        """
        self._forward(q_robot)
        e = schema.empty_point_arrays(self.n_points)
        for slot, bucket in buckets.items():
            c, link, negate = min(bucket, key=self._depth_key)
            body_id = self.body_id[link]
            p_world = np.asarray(c["pos_world"], dtype=np.float64)
            n_world = np.asarray(c.get("normal_world", [np.nan, np.nan, np.nan]), dtype=np.float64)
            p_app, n_body = contact_to_body_frame(self.fk_data, self.fk_body_id[link], p_world, n_world, negate)
            if link in self.link_offset:
                p_app = p_app + self.link_offset[link]
            e["active_mask"][slot] = True
            e["p_app_link"][slot] = p_app
            e["normal_body"][slot] = n_body
            e["contact_pos_world"][slot] = p_world
            e["contact_dist"][slot] = float(c.get("dist", np.nan))
            e["contact_normal_world"][slot] = n_world
            e["proj_residual"][slot] = 0.0
            e["n_contacts_merged"][slot] = min(counts[slot] if counts and slot in counts else len(bucket), 127)
            d_raw, p_close, face = raw_mesh_distance(self.model, body_id, p_app)
            e["dist_to_raw_mesh"][slot] = d_raw
            e["closest_raw_point"][slot] = p_close
            e["closest_raw_face_id"][slot] = face
        e["upper_pose"] = q_robot[self.upper_idx].copy()
        if self.waist is not None:
            e["upper_pose"][self.waist.pos] = self.waist(q_robot)
        e["qpos_full"] = q_robot[: self.nq_robot].copy()
        return e

    # ---- OMOMO -------------------------------------------------------------------------
    def omomo(self, path: Path) -> ClipResult:
        name = clip_name("omomo", path)
        npz = np.load(path, allow_pickle=True)
        qpos = npz["qpos"]
        nq = self.nq_robot
        if qpos.shape[1] < nq:
            raise ValueError(f"{path}: qpos width {qpos.shape[1]} < {nq}")
        has_object = qpos.shape[1] >= nq + 7
        if has_object and "contact_geom_names" in npz.files and "object_name" in npz.files:
            _check_object_after_robot(list(npz["contact_geom_names"]), str(npz["object_name"]), path)
        if self.apply_health:
            ok, reason = check_clip(
                qpos[:, :nq],
                self.robot.num_joints,
                self.limits,
                self.th,
                cost=npz["cost"] if "cost" in npz.files else None,
                finite_check=qpos,
                object_xyz=qpos[:, nq : nq + 3] if has_object else None,
                human_joints=npz["human_joints"] if "human_joints" in npz.files else None,
            )
            if not ok:
                return ClipResult(name, "rejected", reason, None, 0, 0)

        log = npz["contact_log"]
        if qpos.shape[0] != len(log):
            raise ValueError(f"{path}: qpos has {qpos.shape[0]} frames, contact_log {len(log)}")
        q_robot = qpos[:, :nq]
        box = qpos[:, nq : nq + 7] if has_object else np.zeros((qpos.shape[0], 7))
        entries, n_other = [], 0
        for t in range(qpos.shape[0]):
            contacts = list(log[t]) if log[t] is not None else []
            if not contacts:
                continue
            buckets: Dict[int, list] = defaultdict(list)
            for c in contacts:
                link = self._link(c.get("robot_body_name", ""))
                slot = self.slot_of_link.get(link)
                if slot is None:
                    n_other += 1
                    continue
                # Robot geoms come before object geoms, so the robot is geom1: negate.
                buckets[slot].append((c, link, True))
            if not buckets:
                continue
            e = self._dense_entry(q_robot[t], buckets, self._merge_regions(buckets))
            e.update(source_clip=name, source_frame=int(t), box_pose=box[t].copy())
            entries.append(e)
        stacked = schema.stack_clip(entries) if entries else None
        return ClipResult(name, "ok", "", stacked, len(entries), n_other)

    # ---- InterX ------------------------------------------------------------------------
    def interx(self, path: Path) -> ClipResult:
        name = clip_name("interx", path)
        npz = np.load(path, allow_pickle=True)
        qpos = np.asarray(npz["qpos"])
        nq = self.nq_robot
        if qpos.shape[1] < 2 * nq:
            raise ValueError(f"{path}: qpos width {qpos.shape[1]} < {2 * nq} (two robots)")
        log = np.asarray(npz["contact_log_cross"], dtype=object)
        if len(log) != qpos.shape[0]:
            raise ValueError(f"{path}: qpos has {qpos.shape[0]} frames, contact_log_cross {len(log)}")
        q1, q2 = qpos[:, :nq], qpos[:, nq : 2 * nq]

        ok1 = ok2 = True
        r1 = r2 = ""
        if self.apply_health:
            ok1, r1 = check_clip(q1, self.robot.num_joints, self.limits, self.th)
            ok2, r2 = check_clip(q2, self.robot.num_joints, self.limits, self.th)
        if not ok1 and not ok2:
            return ClipResult(name, "rejected", f"r1: {r1}; r2: {r2}", None, 0, 0)

        entries, n_other = [], 0
        for t in range(qpos.shape[0]):
            contacts = list(log[t]) if log[t] is not None else []
            if not contacts:
                continue
            b1: Dict[int, list] = defaultdict(list)
            b2: Dict[int, list] = defaultdict(list)
            for c in contacts:
                a, p = c.get("active_body_name", ""), c.get("passive_body_name", "")
                a_r2, p_r2 = a.startswith(R2_PREFIX), p.startswith(R2_PREFIX)
                if a_r2 == p_r2:
                    continue  # not between the two robots
                # The normal points from geom1 (active) to geom2 (passive): negate for the
                # robot that owns geom1.
                if a_r2:
                    r2_body, r1_body, neg1, neg2 = a[len(R2_PREFIX) :], p, False, True
                else:
                    r1_body, r2_body, neg1, neg2 = a, p[len(R2_PREFIX) :], True, False
                l1, l2 = self._link(r1_body), self._link(r2_body)
                s1, s2 = self.slot_of_link.get(l1), self.slot_of_link.get(l2)
                if s1 is None:
                    n_other += 1
                elif ok1:
                    b1[s1].append((c, l1, neg1))
                if s2 is None:
                    n_other += 1
                elif ok2:
                    b2[s2].append((c, l2, neg2))
            if ok1 and b1:
                e = self._dense_entry(q1[t], b1, self._merge_regions(b1))
                e.update(source_clip=f"{name}-r1", source_frame=int(t), box_pose=qpos[t, nq : nq + 7].copy())
                entries.append(e)
            if ok2 and b2:
                e = self._dense_entry(q2[t], b2, self._merge_regions(b2))
                e.update(source_clip=f"{name}-r2", source_frame=int(t), box_pose=qpos[t, 0:7].copy())
                entries.append(e)
        status = "ok" if ok1 and ok2 else ("r1 rejected" if not ok1 else "r2 rejected")
        reason = r1 if not ok1 else r2
        stacked = schema.stack_clip(entries) if entries else None
        return ClipResult(name, status, reason, stacked, len(entries), n_other)


def _rot(axis: str, a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == "y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class _WaistReference:
    """Waist angles that put the torso, on an upright pelvis with the same heading, in its
    retargeted orientation:  Rz(yaw') Rx(roll') Ry(pitch') = Rz(h)^T R_pelvis Rz(yaw) Rx(roll) Ry(pitch).

    The heading h is taken from the pelvis lateral axis, h = atan2(-R[0,1], R[1,1]), which does
    not flip when the pelvis pitches past 90 degrees (roll' and pitch' do not depend on h). The
    result is clipped to ``robot.waist_reference_range`` (the model's joint range otherwise).
    """

    def __init__(self, model, robot, limits: JointLimitTable):
        names = robot.waist_joint_names
        for n, axis in zip(names, ((0, 0, 1), (1, 0, 0), (0, 1, 0))):
            if not np.allclose(model.jnt_axis[model.joint(n).id], axis):
                raise ValueError(f"{robot.name}: waist joint {n} does not turn about {axis}; expected z, x, y")
        self.qidx = 7 + np.array(robot.index(names), dtype=np.int64)
        upper = list(robot.upper_body_joint_names)
        self.pos = np.array([upper.index(n) for n in names], dtype=np.int64)  # positions in upper_pose
        joint_idx = robot.index(names)
        self.lo = np.array([robot.waist_reference_range.get(n, (limits.lo[j], limits.hi[j]))[0] for n, j in zip(names, joint_idx)])
        self.hi = np.array([robot.waist_reference_range.get(n, (limits.lo[j], limits.hi[j]))[1] for n, j in zip(names, joint_idx)])

    def __call__(self, q_robot: np.ndarray) -> np.ndarray:
        r = quat_to_mat(np.asarray(q_robot[3:7], dtype=np.float64))
        yaw, roll, pitch = (float(x) for x in q_robot[self.qidx])
        h = np.arctan2(-r[0, 1], r[1, 1])
        m = _rot("z", -h) @ r @ _rot("z", yaw) @ _rot("x", roll) @ _rot("y", pitch)
        out = np.array([np.arctan2(-m[0, 1], m[1, 1]), np.arcsin(np.clip(m[2, 1], -1.0, 1.0)), np.arctan2(-m[2, 0], m[2, 2])])
        return np.clip(out, self.lo, self.hi)


def _joint_names(model: mujoco.MjModel) -> List[str]:
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(model.njnt)]


def _check_same_joints(model: mujoco.MjModel, other: mujoco.MjModel, other_path: str) -> None:
    """The retargeting model must take the same qpos as the data-generation model."""
    if other.nq != model.nq or _joint_names(other)[1:] != _joint_names(model)[1:]:
        raise ValueError(f"{other_path}: joints differ from the data-generation model (nq {other.nq} / {model.nq})")
    for m, p in ((model, "data-generation model"), (other, other_path)):
        if int(m.jnt_type[0]) != int(mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError(f"{p}: the first joint is not the free base joint")
    if not np.array_equal(model.jnt_axis[1:], other.jnt_axis[1:]):
        raise ValueError(f"{other_path}: joint axes differ from the data-generation model")


def _check_object_after_robot(geom_names: Sequence[str], object_name: str, path: Path) -> None:
    """The robot must be geom1 of every robot-object contact, i.e. all object geoms come after
    all robot geoms in the scene. Otherwise the normal sign would be wrong."""
    obj = [i for i, n in enumerate(geom_names) if object_name in (n or "")]
    other = [i for i, n in enumerate(geom_names) if object_name not in (n or "")]
    if obj and other and min(obj) < max(other):
        raise ValueError(
            f"{path}: object geoms are not all after the robot geoms in the scene; contact normals "
            "would have the wrong sign. Declare the object body last in the scene."
        )


# ---- parallel driver -------------------------------------------------------------------
_WORKER: Optional[_Extractor] = None


def _init_worker(
    robot_name: str, mjcf_path: str, th: HealthThresholds, apply_health: bool, retarget_model: Optional[str] = None
) -> None:
    global _WORKER
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    from lac_robots import get_robot

    _WORKER = _Extractor(get_robot(robot_name), mjcf_path, th, apply_health, retarget_model)


def _run_one(args: Tuple[str, str]) -> ClipResult:
    source, path = args
    assert _WORKER is not None
    return getattr(_WORKER, source)(Path(path))


def extract_source(
    source: str,
    clip_paths: Sequence[Path],
    *,
    robot,
    mjcf_path: str,
    thresholds: HealthThresholds,
    apply_health: bool = True,
    workers: int = 1,
    progress_every: int = 500,
    retarget_model: Optional[str] = None,
) -> Tuple[Dict[str, np.ndarray], List[ClipResult]]:
    """Extract all clips of one source. Entries are ordered by sorted clip path.

    ``retarget_model``: robot MJCF of the retargeting model, for robots with
    ``contact_frames_from_retarget_model``.
    """
    jobs = [(source, str(p)) for p in clip_paths]
    results: List[ClipResult] = []
    init_args = (robot.name, mjcf_path, thresholds, apply_health, None if retarget_model is None else str(retarget_model))
    if workers <= 1:
        _init_worker(*init_args)
        it = map(_run_one, jobs)
        for i, r in enumerate(it, 1):
            results.append(r)
            if i % progress_every == 0:
                print(f"[extract {source}] {i}/{len(jobs)} clips", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=init_args) as ex:
            for i, r in enumerate(ex.map(_run_one, jobs, chunksize=8), 1):
                results.append(r)
                if i % progress_every == 0:
                    print(f"[extract {source}] {i}/{len(jobs)} clips", flush=True)
    lib = schema.concat_clips([r.entries for r in results if r.entries is not None], robot=robot, source=source)
    return lib, results


def write_clip_report(path: Path, results: Sequence[ClipResult]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("clip\tstatus\tentries\tother_link_contacts\treason\n")
        for r in results:
            f.write(f"{r.clip}\t{r.status}\t{r.n_entries}\t{r.n_other_contacts}\t{r.reason}\n")
