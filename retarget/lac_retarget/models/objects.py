"""OMOMO objects for retargeting.

For every object:

1. **Mesh.** OMOMO's ``captured_objects/<obj>_cleaned_simplified.obj`` is in capture units
   that differ per object. Multiply it by the median ``obj_scale`` of the object's sequences
   (from OMOMO's ``*_diffusion_manip_seq_joints24.p``), then subtract the vertex mean: the
   object poses of the processed OMOMO clips assume a centred mesh. Written to
   ``models/<obj>/<obj>.obj`` (this replaces holosoma's own ``largebox.obj``).
2. **URDF and scene.** From holosoma's ``largebox.urdf`` and the robot's largebox scene, by
   replacing the name ``largebox`` (not a substring of any other OMOMO object name).
3. **Convex decomposition.** MuJoCo collides meshes through their convex hulls, which fills
   the inside of chairs, tables and stands. CoACD splits each mesh into convex parts
   (``models/<obj>/parts/``, numbered by centroid) and ``<robot>_w_<obj>_decomp.xml`` uses them as
   collision geoms.
   The part geoms keep the object name in their geom names, which is how holosoma tells
   object contacts from robot contacts.

mop and vacuum have no processed clips and are skipped.
"""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import trimesh

OBJECTS = (
    "largebox", "smallbox", "plasticbox", "smalltable", "largetable", "monitor",
    "floorlamp", "tripod", "clothesstand", "suitcase", "trashcan", "whitechair",
    "woodchair",
)
TEMPLATE_OBJECT = "largebox"

# CoACD parameters (CoACD defaults with up to 64 hulls, fixed seed).
COACD_PARAMS = dict(
    threshold=0.05,
    max_convex_hull=64,
    preprocess_mode="auto",
    preprocess_resolution=50,
    resolution=2000,
    merge=True,
    seed=0,
)


def load_obj_scales(seq_files) -> dict[str, float]:
    """Median ``obj_scale`` per object over OMOMO's sequences (zero scales skipped)."""
    import joblib

    d = {}
    for p in seq_files:
        d.update(joblib.load(p))
    per_obj = defaultdict(list)
    for idx in d:
        obj = d[idx]["seq_name"].split("_")[1]
        s = float(np.asarray(d[idx]["obj_scale"]).reshape(-1)[0])
        if s > 0:
            per_obj[obj].append(s)
    return {obj: float(np.median(v)) for obj, v in per_obj.items()}


def write_scaled_mesh(src_obj: Path, dst_obj: Path, scale: float) -> None:
    mesh = trimesh.load(str(src_obj), force="mesh")
    verts = mesh.vertices * scale
    verts = verts - verts.mean(0)
    dst_obj.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(vertices=verts, faces=mesh.faces, process=False, validate=False).export(str(dst_obj))


def write_from_template(template: Path, out: Path, obj: str) -> None:
    """Copy a largebox file with every ``largebox`` replaced by ``obj``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.read_text().replace(TEMPLATE_OBJECT, obj))


def decompose(obj_mesh: Path, parts_dir: Path) -> int:
    """CoACD convex decomposition; writes ``<obj>_part_NNN.obj``. Returns the number of parts.

    Run with ``OMP_NUM_THREADS=1`` (``lac_retarget.models.build`` sets it): with several threads
    the result depends on the thread count.
    """
    import coacd

    raw = trimesh.load(str(obj_mesh), force="mesh")
    parts_dir.mkdir(parents=True, exist_ok=True)
    for p in parts_dir.glob("*.obj"):
        p.unlink()
    parts = coacd.run_coacd(coacd.Mesh(np.asarray(raw.vertices), np.asarray(raw.faces)), **COACD_PARAMS)
    meshes = []
    for p in parts:
        if isinstance(p, (list, tuple)) and len(p) == 2:
            v, f = p[0], p[1]
        else:
            v, f = p.vertices, p.indices
        meshes.append((np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int64)))
    # CoACD returns the same parts whatever the number of threads, but in an order that depends
    # on it; number them by centroid so that the scene (and its geom ids) is reproducible.
    meshes.sort(key=lambda vf: (tuple(np.round(vf[0].mean(axis=0), 9)), len(vf[0]), len(vf[1])))
    obj = obj_mesh.stem
    for i, (v, f) in enumerate(meshes, start=1):
        trimesh.Trimesh(vertices=v, faces=f, process=False, validate=False).export(str(parts_dir / f"{obj}_part_{i:03d}.obj"))
    return len(meshes)


def write_decomp_scene(scene_xml: Path, out_xml: Path, obj: str, parts_dir: Path) -> int:
    """Replace the object's single mesh geom by one geom per convex part (same attributes)."""
    parts = sorted(parts_dir.glob(f"{obj}_part_*.obj"))
    if not parts:
        raise FileNotFoundError(f"no parts in {parts_dir}")
    tree = ET.parse(scene_xml)
    root = tree.getroot()
    root.set("model", out_xml.stem)
    # Part files are written relative to the scene's mesh directory, so the tree can be moved.
    compiler = root.find("compiler")
    meshdir = Path(compiler.get("meshdir", "")) if compiler is not None else Path("")
    if not meshdir.is_absolute():
        meshdir = (out_xml.parent / meshdir).resolve()

    target_mesh = f"{obj}_mesh"
    replaced = False
    for asset in root.iter("asset"):
        for mesh in list(asset):
            if mesh.tag != "mesh" or mesh.get("name") != target_mesh:
                continue
            idx = list(asset).index(mesh)
            asset.remove(mesh)
            for i, part_path in enumerate(parts, start=1):
                m_el = ET.Element("mesh")
                m_el.set("name", f"{obj}_part_{i:03d}")
                m_el.set("file", os.path.relpath(part_path.resolve(), meshdir))
                m_el.set("scale", "1 1 1")
                asset.insert(idx + i - 1, m_el)
            replaced = True
            break
    if not replaced:
        raise ValueError(f"<mesh name='{target_mesh}'> not found in {scene_xml}")

    replaced = False
    for body in root.iter("body"):
        if body.get("name") != f"{obj}_link":
            continue
        for geom in list(body):
            if geom.tag != "geom" or geom.get("mesh") != target_mesh:
                continue
            inherited = {k: v for k, v in geom.attrib.items() if k not in ("name", "mesh", "type")}
            idx = list(body).index(geom)
            body.remove(geom)
            for i in range(len(parts)):
                name = f"{obj}_part_{i + 1:03d}"
                g_el = ET.Element("geom")
                g_el.set("name", name)
                g_el.set("type", "mesh")
                g_el.set("mesh", name)
                for k, v in inherited.items():
                    g_el.set(k, v)
                body.insert(idx + i, g_el)
            replaced = True
            break
        if replaced:
            break
    if not replaced:
        raise ValueError(f"<geom mesh='{target_mesh}'> not found in <body name='{obj}_link'> of {scene_xml}")

    ET.indent(tree, space="  ")
    header = "<!-- Generated by lac_retarget.models.objects: convex-decomposed (CoACD) collision variant. -->"
    out_xml.write_text(header + "\n" + ET.tostring(root, encoding="unicode"))
    return len(parts)
