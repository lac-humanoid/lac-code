"""Retarget OMOMO clips (one robot carrying or moving an object).

    python -m lac_retarget.omomo --robot g1_23dof \\
        --data_dir /path/to/OMOMO_new --out $LAC_DATA/g1_23dof/retarget/omomo --workers 8

Runs holosoma's parallel object-interaction retargeting once per object, on the
convex-decomposed scenes written by ``lac_retarget.models.build``, with the robot's
keypoint offsets (``lac_retarget.retargeters``). Output: ``<out>/<clip>_original.npz`` with
``qpos``, ``cost``, ``human_joints`` and a per-frame ``contact_log`` of robot-object contacts.
Clips whose output exists are skipped, so an interrupted run can be restarted.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .models.objects import OBJECTS
from .paths import holosoma_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=os.environ.get("LAC_ROBOT", "g1_23dof"))
    ap.add_argument("--data_dir", type=Path, required=True, help="processed OMOMO clips (*.pt)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--objects", nargs="*", default=list(OBJECTS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_files", type=int, default=0, help="only the first N clips per object (smoke test)")
    ap.add_argument("--clips", nargs="*", default=None, help="only these clip names")
    ap.add_argument("--scene_suffix", default="decomp", help="scene variant ('' for the single-hull scenes)")
    ap.add_argument("--no_skip_existing", action="store_true")
    args = ap.parse_args(argv)

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    data_dir, out = args.data_dir.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # holosoma resolves models/ and demo_data/ relative to its package directory.
    os.chdir(holosoma_dir())

    import tyro
    from holosoma_retargeting.config_types.retargeting import ParallelRetargetingConfig
    from holosoma_retargeting.examples import parallel_robot_retarget as ppm
    from holosoma_retargeting.examples import robot_retarget as rrm
    from lac_robots import get_robot

    from .retargeters import single_retargeter_class

    robot = get_robot(args.robot)
    cls = single_retargeter_class(robot)
    # process_single_task (and robot_retarget's helpers) instantiate this symbol.
    ppm.InteractionMeshRetargeter = cls
    rrm.InteractionMeshRetargeter = cls
    print(f"[omomo] {robot.name}: retargeter {cls.__name__}, scene suffix {args.scene_suffix!r}")

    find_files = ppm.find_files

    def selected_files(*a, **k):
        files = find_files(*a, **k)
        if args.clips is not None:
            files = [f for f in files if Path(f).stem in set(args.clips)]
        if not args.no_skip_existing:
            files = [f for f in files if not (out / f"{Path(f).stem}_original.npz").is_file()]
        if args.max_files:
            files = files[: args.max_files]
        return files

    ppm.find_files = selected_files
    for obj in args.objects:
        cli = [
            "--robot", robot.retarget_type,
            "--task-type", "object_interaction",
            "--data-format", "smplh",
            "--data-dir", str(data_dir),
            "--save-dir", str(out),
            "--task-config.object-name", obj,
            "--max-workers", str(args.workers),
        ]
        if args.scene_suffix:
            cli += ["--task-config.scene-xml-suffix", args.scene_suffix]
        print(f"[omomo] === {obj} ===", flush=True)
        ppm.main(tyro.cli(ParallelRetargetingConfig, args=cli))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
