"""Read contact libraries.

A contact library (built by the ``contact_library`` package) is an NPZ file in which every
entry is one frame of a retargeted motion with at least one contact on the upper body. With N
force points and U upper-body joints an entry gives

* ``upper_pose[U]``      upper-body joint angles (waist, left arm, right arm)
* ``active_mask[N]``     which force points are in contact
* ``p_app_link[N, 3]``   application point of each contact, in the frame of its link
* ``normal_body[N, 3]``  unit push direction of each contact, in the frame of its link

together with ``source_clip``, ``source_frame`` and ``entry_id`` for provenance. Data generation
uses one entry per episode: the upper-body pose is the reference posture and the contacts define
where external loads are applied.

Several libraries can be read as one pool; entries are then indexed in file order, and
``library_idx`` records the file an entry comes from.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, Sequence, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    from .robot_model import RobotModel

# Arrays read from a library file. Other keys of the file are ignored.
_ENTRY_KEYS = ("active_mask", "p_app_link", "normal_body", "upper_pose", "source_clip", "source_frame", "entry_id")


def make_filters(
    hand_slots: Tuple[int, int], arm_slots: Sequence[int], torso_slots: Sequence[int]
) -> Dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Entry filters by contact pattern.

    Each filter maps the ``active_mask`` array of a library, shape (E, N), to a boolean array of
    shape (E,). ``hand_slots`` are the (left, right) hand force points, ``arm_slots`` the other
    arm force points and ``torso_slots`` the torso force points.
    """
    lh, rh = hand_slots
    arm = list(arm_slots)
    torso = list(torso_slots)

    def solo(am: np.ndarray) -> np.ndarray:
        return am.sum(axis=1) == 1

    return {
        # every entry with at least one contact
        "any": lambda am: am.any(axis=1),
        # both hands in contact (other force points unconstrained)
        "hands_both": lambda am: am[:, lh] & am[:, rh],
        # exactly one contact, on a hand
        "hand_solo": lambda am: (am[:, lh] | am[:, rh]) & solo(am),
        "l_hand_solo": lambda am: am[:, lh] & solo(am),
        "r_hand_solo": lambda am: am[:, rh] & solo(am),
        # exactly one contact, on an arm link other than the hand
        "arm_solo": lambda am: am[:, arm].any(axis=1) & solo(am),
        # exactly one contact, on the torso
        "torso_solo": lambda am: am[:, torso].any(axis=1) & solo(am),
    }


class ContactLibrary:
    """One or several contact libraries, optionally filtered by contact pattern."""

    def __init__(
        self,
        library_paths: Union[str, Sequence[str]],
        filters: Dict[str, Callable[[np.ndarray], np.ndarray]],
        filter_name: str = "any",
        force_point_names: Sequence[str] = None,
        force_point_links: Sequence[str] = None,
    ):
        """
        Parameters
        ----------
        library_paths : path or sequence of paths
            Library NPZ files. All files must list the same force points.
        filters : dict
            Filters by name, from :func:`make_filters`.
        filter_name : str
            The filter to apply; entries are indexed within the filtered set.
        force_point_names, force_point_links : sequences of str, optional
            The force points of the robot. If given, every library must list exactly these.
        """
        if filter_name not in filters:
            raise ValueError(f"unknown filter {filter_name!r}; available: {', '.join(sorted(filters))}")
        if isinstance(library_paths, (str, Path)):
            paths: tuple = (str(library_paths),)
        else:
            paths = tuple(str(p) for p in library_paths)
        if len(paths) == 0:
            raise ValueError("no library file given")
        for p in paths:
            if not Path(p).exists():
                raise FileNotFoundError(f"contact library not found: {p}")

        self._library_paths = paths
        self._filter_name = filter_name

        per_lib = []
        ref_names = tuple(force_point_names) if force_point_names is not None else None
        ref_links = tuple(force_point_links) if force_point_links is not None else None
        for lib_idx, p in enumerate(paths):
            npz = np.load(p, allow_pickle=True)
            d = {key: np.asarray(npz[key]) for key in _ENTRY_KEYS}
            names = tuple(npz["force_point_names"].tolist())
            links = tuple(npz["force_point_link_names"].tolist())
            if ref_names is None:
                ref_names, ref_links = names, links
            if names != ref_names or links != ref_links:
                raise ValueError(
                    f"force points of {p} do not match:\n"
                    f"  expected names {ref_names}\n  found    names {names}\n"
                    f"  expected links {ref_links}\n  found    links {links}"
                )
            d["library_idx"] = np.full(d["active_mask"].shape[0], lib_idx, dtype=np.int32)
            per_lib.append(d)

        def cat(key: str) -> np.ndarray:
            return np.concatenate([d[key] for d in per_lib], axis=0)

        self._active_mask = cat("active_mask")    # (E, N) bool
        self._p_app_link = cat("p_app_link")      # (E, N, 3)
        self._normal_body = cat("normal_body")    # (E, N, 3)
        self._upper_pose = cat("upper_pose")      # (E, U)
        self._source_clip = cat("source_clip")    # (E,) str
        self._source_frame = cat("source_frame")  # (E,) int
        self._entry_id = cat("entry_id")          # (E,) int, unique within one file only
        self._library_idx = cat("library_idx")    # (E,) int
        self._force_point_names = ref_names
        self._force_point_links = ref_links

        passing = filters[filter_name](self._active_mask)
        self._valid_indices = np.flatnonzero(passing).astype(np.int64)
        if self._valid_indices.size == 0:
            raise RuntimeError(
                f"filter {filter_name!r} matched 0 of {self._active_mask.shape[0]} entries"
            )

    def __len__(self) -> int:
        """Number of entries after filtering."""
        return int(self._valid_indices.size)

    @property
    def library_paths(self) -> tuple:
        """Source files in concatenation order (``library_idx`` indexes this tuple)."""
        return self._library_paths

    @property
    def filter_name(self) -> str:
        return self._filter_name

    @property
    def force_point_names(self) -> tuple:
        return self._force_point_names

    @property
    def force_point_links(self) -> tuple:
        return self._force_point_links

    @property
    def num_total_entries(self) -> int:
        """Number of entries before filtering."""
        return int(self._active_mask.shape[0])

    def get(self, k: int) -> dict:
        """The ``k``-th entry of the filtered set, ``0 <= k < len(self)``."""
        if k < 0 or k >= self._valid_indices.size:
            raise IndexError(f"entry index {k} out of range [0, {self._valid_indices.size})")
        row = int(self._valid_indices[k])
        return dict(
            entry_id=int(self._entry_id[row]),
            source_clip=str(self._source_clip[row]),
            source_frame=int(self._source_frame[row]),
            upper_pose=self._upper_pose[row].copy(),
            active_mask=self._active_mask[row].copy(),
            p_app_link=self._p_app_link[row].copy(),
            normal_body=self._normal_body[row].copy(),
            library_idx=int(self._library_idx[row]),
        )


def open_library(robot: "RobotModel", libraries: Union[str, Sequence[str]], filter_name: str = "any") -> ContactLibrary:
    """Open contact libraries for ``robot`` and check that they list the robot's force points."""
    return ContactLibrary(
        libraries,
        make_filters(robot.hand_slots, robot.arm_slots, robot.torso_slots),
        filter_name=filter_name,
        force_point_names=robot.force_point_names,
        force_point_links=robot.force_point_links,
    )
