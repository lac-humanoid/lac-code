"""Build contact libraries from retargeted clips in one step.

    python -m lac_contact.build --robot g1_23dof \\
        --omomo  $LAC_DATA/g1_23dof/retarget/omomo \\
        --interx $LAC_DATA/g1_23dof/retarget/interx \\
        --out    $LAC_DATA/g1_23dof/contact_library

Steps (``--steps`` runs a subset and reuses the files of the others):

1. ``extract``   all entries of each source, after the clip checks
                 -> ``<source>_all.npz``, ``<source>_clips.tsv``
2. ``prescreen`` self-collision of each entry's reference pose -> ``<source>_prescreen.npz``
3. ``select``    the libraries listed in the config -> ``<source>_<library>.npz``

``build_info.json`` records the configuration, counts and package versions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tomllib
from pathlib import Path
from typing import Dict, List

import numpy as np

from . import schema
from .extract import extract_source, find_clips, write_clip_report
from .health import HealthThresholds
from .prescreen import PrescreenParams, prescreen_library
from .select import Selection, class_counts, select

SOURCES = ("omomo", "interx")
DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.toml"


def model_path(robot, kind: str = "mjcf") -> Path:
    """Path of a model file of ``robot`` under ``robots/models/``."""
    rel = getattr(robot, kind)
    roots = []
    if os.environ.get("LAC_ROOT"):
        roots.append(Path(os.environ["LAC_ROOT"]) / "robots" / "models")
    import lac_robots

    roots.append(Path(lac_robots.__file__).resolve().parent.parent / "models")
    for r in roots:
        if (r / rel).is_file():
            return r / rel
    raise FileNotFoundError(f"{rel} not found under {', '.join(str(r) for r in roots)}")


def retarget_model_path(robot) -> Path:
    """Robot MJCF of the retargeting model (holosoma's, as used by ``retarget/``)."""
    try:
        from lac_retarget.paths import holosoma_dir, retarget_robot_xml
    except ImportError as e:
        raise ImportError(
            f"{robot.name} puts contacts into link frames with the retargeting model: install retarget/ "
            "(lac_retarget) and holosoma in this environment, or pass --retarget_model"
        ) from e
    path = holosoma_dir() / retarget_robot_xml(robot)
    if not path.is_file():
        raise FileNotFoundError(f"retargeting model {path} not found; pass --retarget_model")
    return path


def _md5(path: Path) -> str:
    import hashlib

    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def load_config(path: Path) -> dict:
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    unknown = set(cfg) - {"health", "prescreen", "libraries"}
    if unknown:
        raise KeyError(f"{path}: unknown sections {sorted(unknown)}")
    return cfg


def _versions() -> Dict[str, str]:
    import mujoco
    import trimesh

    return {"python": sys.version.split()[0], "numpy": np.__version__, "mujoco": mujoco.__version__, "trimesh": trimesh.__version__}


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=os.environ.get("LAC_ROBOT", "g1_23dof"))
    ap.add_argument("--omomo", type=Path, default=None, help="directory of OMOMO retargeting results")
    ap.add_argument("--interx", type=Path, default=None, help="directory of InterX retargeting results")
    ap.add_argument("--out", type=Path, default=None, help="output directory (default $LAC_DATA/<robot>/contact_library)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--steps", default="extract,prescreen,select")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips per source (smoke test)")
    ap.add_argument("--no_health", action="store_true", help="skip the clip checks")
    ap.add_argument(
        "--retarget_model",
        type=Path,
        default=None,
        help="robot MJCF of the retargeting model, for robots that put contacts into link frames with it "
        "(default: holosoma's model for the robot)",
    )
    args = ap.parse_args(argv)

    from lac_robots import get_robot

    robot = get_robot(args.robot)
    data_root = Path(os.environ["LAC_DATA"]) / robot.name if os.environ.get("LAC_DATA") else None
    inputs = {"omomo": args.omomo, "interx": args.interx}
    if data_root is not None:
        for s in SOURCES:
            if inputs[s] is None and (data_root / "retarget" / s).is_dir():
                inputs[s] = data_root / "retarget" / s
    out = args.out or (data_root / "contact_library" if data_root is not None else None)
    if out is None:
        ap.error("--out is required when LAC_DATA is not set")
    out.mkdir(parents=True, exist_ok=True)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    for s in steps:
        if s not in ("extract", "prescreen", "select"):
            ap.error(f"unknown step {s!r}")

    cfg = load_config(args.config)
    th = HealthThresholds.from_dict(cfg.get("health", {}))
    pp = PrescreenParams.from_dict(cfg.get("prescreen", {}))
    selections = {name: Selection.from_dict(d) for name, d in cfg.get("libraries", {}).items()}
    mjcf = str(model_path(robot, "mjcf"))
    sources = [s for s in SOURCES if inputs[s] is not None or (out / f"{s}_all.npz").is_file()]
    if not sources:
        ap.error("no input: pass --omomo and/or --interx")

    info_path = out / "build_info.json"
    info = json.loads(info_path.read_text()) if info_path.is_file() else {}
    info.update(robot=robot.name, config=cfg, versions=_versions(), model=Path(mjcf).name)
    info.setdefault("sources", {})
    rt_model = None
    if robot.contact_frames_from_retarget_model and "extract" in steps:
        rt_model = args.retarget_model or retarget_model_path(robot)
        info.update(retarget_model=str(rt_model), retarget_model_md5=_md5(rt_model), model_md5=_md5(Path(mjcf)))

    for source in sources:
        t0 = time.time()
        rec = info["sources"].setdefault(source, {})
        all_path = out / f"{source}_all.npz"
        if "extract" in steps:
            if inputs[source] is None:
                raise FileNotFoundError(f"no input directory for {source}")
            clips = find_clips(source, inputs[source])
            if args.limit:
                clips = clips[: args.limit]
            if not clips:
                raise FileNotFoundError(f"no {source} clips under {inputs[source]}")
            print(f"[{source}] extracting {len(clips)} clips with {args.workers} workers", flush=True)
            lib, results = extract_source(
                source,
                clips,
                robot=robot,
                mjcf_path=mjcf,
                thresholds=th,
                apply_health=not args.no_health,
                workers=args.workers,
                retarget_model=rt_model,
            )
            schema.save(all_path, lib)
            write_clip_report(out / f"{source}_clips.tsv", results)
            status: Dict[str, int] = {}
            for r in results:
                status[r.status] = status.get(r.status, 0) + 1
            rec.update(input=str(inputs[source]), clips=len(clips), clip_status=status, entries=schema.num_entries(lib))
            print(f"[{source}] {schema.num_entries(lib):,} entries; clips {status}  ({time.time() - t0:.0f} s)", flush=True)
        lib = schema.load(all_path)
        schema.check_robot(lib, robot)

        pre_path = out / f"{source}_prescreen.npz"
        if "prescreen" in steps:
            t1 = time.time()
            pre = prescreen_library(lib, robot=robot, mjcf_path=mjcf, params=pp, workers=args.workers)
            np.savez_compressed(pre_path, **pre)
            rec.update(prescreen_fail=int(pre["fail"].sum()))
            print(f"[{source}] prescreen: {int(pre['fail'].sum()):,} of {len(pre['fail']):,} fail  ({time.time() - t1:.0f} s)", flush=True)

        if "select" in steps:
            fail = None
            if pre_path.is_file():
                with np.load(pre_path) as z:
                    if not np.array_equal(z["entry_id"], lib["entry_id"]):
                        raise ValueError(f"{pre_path} does not belong to {all_path}; rerun the prescreen step")
                    fail = z["fail"]
            else:
                print(f"[{source}] WARNING: no prescreen results, selecting without them", flush=True)
            chosen = select(lib, robot, selections, prescreen_fail=fail)
            rec["libraries"] = {}
            for name, (rows, codes) in chosen.items():
                sub = schema.take_rows(lib, rows)
                sub["mix_class"] = codes.astype(np.int8)
                schema.save(out / f"{source}_{name}.npz", sub)
                rec["libraries"][name] = {"entries": int(len(rows)), "classes": class_counts(codes)}
                print(f"[{source}] {name}: {len(rows):,} entries {class_counts(codes)}", flush=True)

    info_path.write_text(json.dumps(info, indent=2) + "\n")
    print(f"[done] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
