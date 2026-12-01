"""Choose the entries of the force and couple libraries.

Entries fall into classes by which force points are in contact:

* ``single_hand``: exactly one force point, a hand (for robots with ``hand_regions``: a point of
  a hand region, e.g. the wrist links in front of the 29-DoF G1's hand);
* ``single_other``: exactly one force point, not a hand (elbow, shoulder links, torso, ...);
* ``left_right``: exactly two force points, one on each arm, torso not involved.

Other entries (three or more points, two on the same side, torso with an arm) are not used:
their forces mostly decay to a few newtons during data generation.

Each class can be thinned with a frame stride: within every run of consecutive contact
frames of a clip (whatever their class), keep the frames at positions 0, N, 2N, ... A run of
one frame is always kept. Contacts change little between neighbouring frames (30 fps), so a
stride removes near-duplicates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

CLASS_CODES = {"single_hand": 0, "single_other": 1, "left_right": 2}


@dataclass(frozen=True)
class Selection:
    """Composition of one library: class -> frame stride, and filters."""

    classes: Mapping[str, int]
    # Drop entries already chosen for these libraries (e.g. couple excludes force).
    exclude: Tuple[str, ...] = ()
    # Keep only entries whose loaded force points may all receive a couple
    # (robot.couple_slots).
    couple_slots_only: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "Selection":
        unknown = set(d) - {"classes", "exclude", "couple_slots_only"}
        if unknown:
            raise KeyError(f"unknown selection keys: {sorted(unknown)}")
        classes = dict(d["classes"])
        for name, stride in classes.items():
            if name not in CLASS_CODES:
                raise KeyError(f"unknown class {name!r}; available: {sorted(CLASS_CODES)}")
            if int(stride) < 1:
                raise ValueError(f"stride of {name} must be >= 1")
        return cls(classes=classes, exclude=tuple(d.get("exclude", ())), couple_slots_only=bool(d.get("couple_slots_only", False)))


def class_masks(active_mask: np.ndarray, robot) -> Dict[str, np.ndarray]:
    am = np.asarray(active_mask).astype(bool)
    group = np.asarray(robot.force_point_group_index)  # 0 left arm, 1 right arm, 2 torso
    hands = np.asarray(robot.hand_class_slots)
    n_act = am.sum(axis=1)
    single = n_act == 1
    slot = np.argmax(am, axis=1)
    is_hand = np.isin(slot, hands)
    n_left = (am & (group == 0)).sum(axis=1)
    n_right = (am & (group == 1)).sum(axis=1)
    n_torso = (am & (group == 2)).sum(axis=1)
    return {
        "single_hand": single & is_hand,
        "single_other": single & ~is_hand,
        "left_right": (n_act == 2) & (n_left == 1) & (n_right == 1) & (n_torso == 0),
    }


def stride_mask(source_clip: np.ndarray, source_frame: np.ndarray, stride: int) -> np.ndarray:
    """Keep every ``stride``-th frame of each run of consecutive frames of a clip."""
    n = source_clip.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    clip = source_clip.astype(str)
    frame = source_frame.astype(np.int64)
    order = np.lexsort((frame, clip))
    clip_s, frame_s = clip[order], frame[order]
    if n == 1:
        new_run = np.array([True])
    else:
        new_run = np.concatenate([[True], (clip_s[1:] != clip_s[:-1]) | (frame_s[1:] != frame_s[:-1] + 1)])
    run_id = np.cumsum(new_run) - 1
    run_start = np.where(new_run)[0]
    pos = np.arange(n) - run_start[run_id]
    keep = np.zeros(n, dtype=bool)
    keep[order[(pos % int(stride)) == 0]] = True
    return keep


def select(
    lib: Mapping[str, np.ndarray],
    robot,
    selections: Mapping[str, Selection],
    *,
    prescreen_fail: Optional[np.ndarray] = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Rows of each selected library, in ascending entry order, with their class codes.

    Libraries are built in the order of ``selections``; ``exclude`` may only name libraries
    built before. Entries failing the prescreen are dropped from every library.
    """
    n = int(np.asarray(lib["entry_id"]).shape[0])
    classes = class_masks(lib["active_mask"], robot)
    strides: Dict[int, np.ndarray] = {}
    ok = np.ones(n, dtype=bool) if prescreen_fail is None else ~np.asarray(prescreen_fail, dtype=bool)
    if robot.couple_slots:
        couple_ok_slot = np.array([p in set(robot.couple_slots) for p in robot.force_point_names])
        couple_only = ~(np.asarray(lib["active_mask"]).astype(bool) & ~couple_ok_slot).any(axis=1)
    else:
        couple_only = np.zeros(n, dtype=bool)

    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    chosen: Dict[str, np.ndarray] = {}
    for name, sel in selections.items():
        mask = np.zeros(n, dtype=bool)
        code = np.full(n, -1, dtype=np.int8)
        for cls, stride in sel.classes.items():
            stride = int(stride)
            if stride not in strides:
                strides[stride] = stride_mask(np.asarray(lib["source_clip"]), np.asarray(lib["source_frame"]), stride)
            m = classes[cls] & strides[stride]
            mask |= m
            code[m] = CLASS_CODES[cls]
        for other in sel.exclude:
            if other not in chosen:
                raise KeyError(f"library {name!r} excludes {other!r}, which is not built before it")
            mask &= ~chosen[other]
        if sel.couple_slots_only:
            mask &= couple_only
        mask &= ok
        chosen[name] = mask
        rows = np.flatnonzero(mask)
        out[name] = (rows, code[rows])
    return out


def class_counts(codes: np.ndarray) -> Dict[str, int]:
    return {cls: int((codes == c).sum()) for cls, c in CLASS_CODES.items()}
