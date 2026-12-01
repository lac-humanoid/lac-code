"""Locations of the repository and of the user's datasets.

``LAC_ROOT`` is the root of the lac-code repository. It defaults to the checkout that contains
this package (which is right for an editable install, ``pip install -e training/``).

``LAC_DATA`` is the root of the data the user generates; it lives outside the repository. The
training datasets of a robot are expected under::

    $LAC_DATA/<robot>/dataset/force/      force augmentation data
    $LAC_DATA/<robot>/dataset/couple/     pure-couple augmentation data

Each of the two may be a dataset directory itself (it contains ``manifest.npz``) or hold several
dataset directories (for example one per generation run).
"""

from __future__ import annotations

import os
import pathlib


def lac_root() -> pathlib.Path:
    """Root of the lac-code repository."""
    env = os.environ.get("LAC_ROOT")
    if env:
        return pathlib.Path(env).expanduser().resolve()
    return pathlib.Path(__file__).resolve().parents[2]


def model_path(relative: str) -> str:
    """Absolute path of a robot model file given relative to ``robots/models/``."""
    path = lac_root() / "robots" / "models" / relative
    if not path.is_file():
        raise FileNotFoundError(f"robot model not found: {path} (is LAC_ROOT set to the repository root?)")
    return str(path)


def dataset_dirs(robot_name: str) -> list[str]:
    """Dataset directories of a robot: the force directories first, then the couple directories."""
    env = os.environ.get("LAC_DATA")
    if not env:
        raise RuntimeError(
            "LAC_DATA is not set. Point it to the directory that holds <robot>/dataset/force and "
            "<robot>/dataset/couple (see training/README.md)."
        )
    base = pathlib.Path(env).expanduser() / robot_name / "dataset"
    dirs: list[str] = []
    for kind in ("force", "couple"):
        root = base / kind
        if (root / "manifest.npz").is_file():
            dirs.append(str(root))
        elif root.is_dir():
            dirs.extend(str(d) for d in sorted(root.iterdir()) if (d / "manifest.npz").is_file())
    if not dirs:
        raise FileNotFoundError(f"no dataset directory with a manifest.npz found under {base}/force or {base}/couple")
    return dirs
