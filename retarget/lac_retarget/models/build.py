"""Write the models retargeting needs into holosoma's ``models/`` directory.

    python -m lac_retarget.models.build --robot g1_23dof --omomo_raw /path/to/omomo/data

* robot: for ``g1_23dof``, the hand meshes split into forearm and palm, the robot MJCF
  converted from Unitree's model, and the largebox scene used as template for objects
  (holosoma ships the 29-DoF versions);
* the two-robot scene for InterX;
* with ``--omomo_raw``: the 13 OMOMO objects (mesh, URDF, scene, convex parts, decomposed scene).

``--steps`` runs a subset (``robot,dual,objects``); ``--objects`` limits the objects.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

# CoACD's decomposition depends on the number of OpenMP threads (with several threads some
# objects get one or two parts fewer); one thread gives the same parts on every machine. The
# variable must be set before the OpenMP runtime is loaded.
os.environ["OMP_NUM_THREADS"] = "1"

from ..paths import holosoma_dir, retarget_robot_urdf, robot_models_dir, scene_xml  # noqa: E402
from . import hand_mesh, objects, robot as robot_models  # noqa: E402


def robot_model_name(robot) -> str:
    return Path(retarget_robot_urdf(robot)).stem


def build_robot(robot, hdir: Path) -> None:
    if robot.name != "g1_23dof":
        print(f"[robot] {robot.name}: holosoma's own model {retarget_robot_urdf(robot)} is used")
        return
    src_dir = robot_models_dir() / Path(robot.mjcf).parent
    g1_dir = hdir / "models" / "g1"
    meshdir = g1_dir / "meshes_g1_23dof"
    meshdir.mkdir(parents=True, exist_ok=True)
    for stl in sorted((src_dir / "meshes").glob("*.STL")):
        shutil.copy2(stl, meshdir / stl.name)
    for side in ("left", "right"):
        fore, palm = hand_mesh.split_hand(meshdir, meshdir, side)
        print(f"[robot] {fore.name}, {palm.name}")
    base = g1_dir / "g1_23dof.xml"
    # Paths in the generated files are relative (to the model file, or to its mesh directory),
    # so holosoma's directory can be moved.
    stats = robot_models.port_23dof(robot_models_dir() / robot.mjcf, base, meshdir, meshdir_attr=meshdir.name)
    print(f"[robot] {base}  {stats}")
    shutil.copy2(robot_models_dir() / robot.urdf, g1_dir / "g1_23dof.urdf")
    template = hdir / scene_xml(robot, objects.TEMPLATE_OBJECT)
    largebox = hdir / "models" / "largebox" / "largebox.obj"
    robot_models.build_w_largebox(base, template, Path(os.path.relpath(largebox, meshdir)))
    print(f"[robot] {template}")


def build_dual(robot, hdir: Path) -> None:
    name = robot_model_name(robot)
    single = hdir / retarget_robot_urdf(robot).replace(".urdf", ".xml")
    out = hdir / scene_xml(robot, name)
    robot_models.build_dual_scene(single, out, model_name=out.stem)
    print(f"[dual] {out}")


def build_objects(robot, hdir: Path, omomo_raw: Path, names, decomp: bool = True) -> None:
    seq_files = [omomo_raw / "train_diffusion_manip_seq_joints24.p", omomo_raw / "test_diffusion_manip_seq_joints24.p"]
    scales = objects.load_obj_scales(seq_files)
    models = hdir / "models"
    template_urdf = models / objects.TEMPLATE_OBJECT / f"{objects.TEMPLATE_OBJECT}.urdf"
    template_scene = hdir / scene_xml(robot, objects.TEMPLATE_OBJECT)
    for obj in names:
        mesh = models / obj / f"{obj}.obj"
        objects.write_scaled_mesh(omomo_raw / "captured_objects" / f"{obj}_cleaned_simplified.obj", mesh, scales[obj])
        scene = hdir / scene_xml(robot, obj)
        if obj != objects.TEMPLATE_OBJECT:
            objects.write_from_template(template_urdf, models / obj / f"{obj}.urdf", obj)
            objects.write_from_template(template_scene, scene, obj)
        line = f"[objects] {obj}: scale {scales[obj]:.4f}"
        if decomp:
            n = objects.decompose(mesh, models / obj / "parts")
            objects.write_decomp_scene(scene, hdir / scene_xml(robot, obj, "decomp"), obj, models / obj / "parts")
            line += f", {n} convex parts"
        print(line, flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=os.environ.get("LAC_ROBOT", "g1_23dof"))
    ap.add_argument("--omomo_raw", type=Path, default=None, help="OMOMO data directory (captured_objects/, *_joints24.p)")
    ap.add_argument("--steps", default="robot,dual,objects")
    ap.add_argument("--objects", nargs="*", default=list(objects.OBJECTS))
    ap.add_argument("--no_decomp", action="store_true", help="skip the convex decomposition")
    args = ap.parse_args(argv)

    from lac_robots import get_robot

    robot = get_robot(args.robot)
    hdir = holosoma_dir()
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    if "robot" in steps:
        build_robot(robot, hdir)
    if "dual" in steps:
        build_dual(robot, hdir)
    if "objects" in steps:
        if args.omomo_raw is None:
            ap.error("--omomo_raw is required for the objects step")
        build_objects(robot, hdir, args.omomo_raw, args.objects, decomp=not args.no_decomp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
