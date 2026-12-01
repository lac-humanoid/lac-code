"""Robot models for retargeting.

The 23-DoF G1 is not part of holosoma. ``port_23dof`` converts Unitree's MJCF
(``robots/models/g1_description/g1_23dof_rev_1_0.xml``) the same way holosoma converted its
29-DoF model:

  R1. model name ``g1_23dof``;
  R2. ``meshdir`` pointing at the robot's meshes (written relative to the model file);
  R3. the named floating-base joint becomes an anonymous ``<freejoint/>`` (holosoma filters
      joints by name, and a named free joint would shift every joint-limit index by one);
  R4. all collision settings kept;
  R5. ``<actuator>``, ``<sensor>``, ``<contact>``, ``<exclude>``, ``<site>`` removed;
  R6. five named sphere bodies per foot (holosoma pins the foot by body name; four corners
      lock its orientation);
  R7. a plane named ``ground`` and a light (holosoma recognises ground geoms by name);
  R8. identical twin collision geoms on one body disabled except one (they would give
      duplicate contacts);
  R9. the hand mesh replaced, for collision, by its forearm and palm halves when the split
      meshes exist (see ``hand_mesh``); the convex hull of the whole hand bridges the wrist.

``build_w_largebox`` adds holosoma's largebox as a free body; this scene is the template for
all object scenes. ``build_dual_scene`` puts two copies of a robot in one scene for
two-person clips; the second copy's bodies and joints get the prefix ``r2_``.
"""

from __future__ import annotations

import re
from pathlib import Path
from xml.etree import ElementTree as ET


# Five foot sphere positions per foot. Indices 1-4 are exactly upstream's anonymous
# sphere positions; index 5 (toe) is new, matching holosoma's 29DOF convention.
FOOT_SPHERE_POSES = [
    ("1", "-0.05 0.025 -0.03"),
    ("2", "-0.05 -0.025 -0.03"),
    ("3", "0.12 0.03 -0.03"),
    ("4", "0.12 -0.03 -0.03"),
    ("5", "0.14 0 -0.03"),
]


def _make_sphere_body(side: str, idx: str, pos: str) -> ET.Element:
    """Construct a named foot-sphere sub-body that mirrors what holosoma's 29DOF uses.

    Two geoms per body:
      1. visual-only (contype=0, conaffinity=0, group=1) for rendering
      2. named collision geom (defaults to contype=1/conaffinity=1) so holosoma's
         collision filter and Laplacian body-name lookup can find it.
    """
    body = ET.Element("body")
    body.set("name", f"{side}_ankle_roll_sphere_{idx}_link")
    body.set("pos", pos)
    inertial = ET.SubElement(body, "inertial")
    inertial.set("pos", "0 0 0")
    inertial.set("mass", "0.001")
    inertial.set("diaginertia", "1e-7 1e-7 1e-7")
    # Visual geom (no collision)
    vis = ET.SubElement(body, "geom")
    for k, v in (
        ("type", "sphere"),
        ("size", "0.005"),
        ("rgba", "0.2 0.2 0.2 1"),
        ("contype", "0"),
        ("conaffinity", "0"),
        ("density", "0"),
        ("group", "1"),
    ):
        vis.set(k, v)
    # Collision geom (default contype=1/conaffinity=1)
    coll = ET.SubElement(body, "geom")
    coll.set("name", f"{side}_ankle_roll_sphere_{idx}_link")
    coll.set("type", "sphere")
    coll.set("size", "0.005")
    return body


def _remove_children_by_tag(root: ET.Element, tags: set) -> int:
    """Recursively remove every direct child element whose tag is in ``tags``.
    Returns number of elements removed (for reporting)."""
    removed = 0
    for parent in list(root.iter()):
        to_remove = [c for c in list(parent) if c.tag in tags]
        for c in to_remove:
            parent.remove(c)
            removed += 1
    return removed


def _deduplicate_collision_geoms(root: ET.Element) -> tuple:
    """Disable redundant duplicate collision geoms within each body.

    Upstream Unitree MJCF uses a dual-geom pattern per logical shape:
        <geom contype="1" conaffinity="1" group="1" density="0" mesh="..."/>   # visual+collision
        <geom mesh="..."/>                                                      # pure collision (default contype/ca=1)
    Both are collision-enabled and point at the same STL, generating **identical
    contact points** per frame. For torso_link (3 meshes × 2 copies = 6 geoms)
    this means per-frame duplicate contacts that pollute the library.

    Rule:
      - Same body, same ``(mesh, type, pos, quat, size)`` → collapse to 1 coll geom.
      - Prefer keeping the ``group="1"`` (visual+collision) copy (looks right in
        viewers, and already has ``density=0``).
      - For duplicates, set ``contype="0"``/``conaffinity="0"`` on the extra
        copies **without removing them** (preserves geom_id stability so any
        external code referencing geom ids doesn't break).

    Different meshes on the same body (e.g. torso = torso_core + logo + head;
    pelvis = pelvis + pelvis_contour) are **kept** — multi-contact intended.

    Returns (n_disabled, n_bodies_touched) for reporting.
    """
    n_disabled = 0
    bodies_touched = set()

    for body in root.iter("body"):
        body_name = body.get("name", "?")
        # Collect collision-enabled geoms (contype OR conaffinity != 0, including
        # MuJoCo's implicit default of 1 when attr absent).
        def is_coll(g: ET.Element) -> bool:
            ct = g.get("contype", "1")  # mujoco default
            ca = g.get("conaffinity", "1")
            return ct != "0" or ca != "0"

        groups: dict = {}  # signature -> list of (geom_element, has_group1_attr)
        for g in list(body):
            if g.tag != "geom":
                continue
            if not is_coll(g):
                continue
            sig = (
                g.get("mesh", "-"),
                g.get("type", "mesh"),
                g.get("pos", "0 0 0"),
                g.get("quat", "1 0 0 0"),
                g.get("size", ""),
            )
            groups.setdefault(sig, []).append(g)

        for sig, gs in groups.items():
            if len(gs) <= 1:
                continue
            # Prefer keeper with group="1" (the visual+collision copy).
            keep_idx = 0
            for i, g in enumerate(gs):
                if g.get("group") == "1":
                    keep_idx = i
                    break
            # Disable collision on the others.
            for i, g in enumerate(gs):
                if i == keep_idx:
                    continue
                g.set("contype", "0")
                g.set("conaffinity", "0")
                n_disabled += 1
                bodies_touched.add(body_name)

    return n_disabled, len(bodies_touched)


def _rename_floating_base_joint(root: ET.Element) -> bool:
    """Replace ``<joint name="floating_base_joint" type="free" .../>`` with
    ``<freejoint/>``. Returns True if replaced."""
    for parent in list(root.iter()):
        for i, c in enumerate(list(parent)):
            if (
                c.tag == "joint"
                and c.get("name") == "floating_base_joint"
                and c.get("type") == "free"
            ):
                fj = ET.Element("freejoint")
                parent.remove(c)
                parent.insert(i, fj)
                return True
    return False


def _split_foot_spheres(root: ET.Element) -> int:
    """For each ``*_ankle_roll_link`` body: remove upstream's 4 anonymous size=0.005
    spheres and insert 5 named sphere sub-bodies. Returns number of ankle bodies
    processed (expected: 2)."""
    count = 0
    for ankle in list(root.iter("body")):
        name = ankle.get("name", "")
        if not (name == "left_ankle_roll_link" or name == "right_ankle_roll_link"):
            continue
        side = "left" if name.startswith("left") else "right"
        # Remove any direct-child geom that looks like an anonymous sphere
        # (size="0.005" AND a pos attribute, no mesh attr).
        for g in list(ankle):
            if g.tag != "geom":
                continue
            if g.get("size") == "0.005" and g.get("pos") is not None and g.get("mesh") is None:
                ankle.remove(g)
        # Append 5 named sphere bodies
        for idx, pos in FOOT_SPHERE_POSES:
            ankle.append(_make_sphere_body(side, idx, pos))
        count += 1
    return count


def _insert_split_hand_meshes(
    root: ET.Element, meshdir: Path,
) -> tuple:
    """If ``{left,right}_wrist_roll_rubber_hand_{forearm,palm}.STL`` exist in
    ``meshdir`` (produced by ``lac_retarget.models.hand_mesh``), substitute
    them into the MJCF so that rubber_hand collision geometry becomes **two
    distinct mesh geoms per body** (like torso = core+logo+head), while the
    original single STL is kept as visual-only for rendering.

    Rationale
    ---------
    The combined ``left_wrist_roll_rubber_hand.STL`` mesh spans from the
    forearm through the wrist gap to the fingertips. Its convex hull covers
    the whole length AND the wrist narrowing, inflating to ~1010 cm^3 (2.5x
    raw mesh volume — 30 mm visible "hand float" gap in viser). Splitting at
    the wrist narrowing and keeping both halves as separate collision meshes
    on the same body produces two tighter hulls summing to ~699 cm^3 (30.8%
    shrink).

    XML transformation (per side):
      - Add ``<mesh name=..._forearm file=..._forearm.STL/>``
      - Add ``<mesh name=..._palm    file=..._palm.STL/>``
      - Convert the remaining collision geom on ``<body name=..._rubber_hand>``
        (the one with ``group="1"`` kept by dedup) to visual-only:
        ``contype="0" conaffinity="0"``. The original STL still renders.
      - Append 2 new pure-collision geoms:
        ``<geom type="mesh" mesh="..._forearm"/>`` and ``..._palm`` (defaults
        contype=1/conaffinity=1).

    Returns (n_hands_modified, n_meshes_added) for reporting; (0, 0) if no
    split STLs are found (pure R1-R8 port).
    """
    sides_present = {}
    for side in ("left", "right"):
        fore = meshdir / f"{side}_wrist_roll_rubber_hand_forearm.STL"
        palm = meshdir / f"{side}_wrist_roll_rubber_hand_palm.STL"
        if fore.exists() and palm.exists():
            sides_present[side] = (fore.name, palm.name)

    if not sides_present:
        return 0, 0

    # 1. Add new mesh assets
    asset = root.find("asset")
    if asset is None:
        return 0, 0
    existing_mesh_names = {m.get("name", "") for m in asset.findall("mesh")}
    n_added = 0
    for side, (fore_filename, palm_filename) in sides_present.items():
        for part, fname in (("forearm", fore_filename), ("palm", palm_filename)):
            mesh_name = f"{side}_wrist_roll_rubber_hand_{part}"
            if mesh_name in existing_mesh_names:
                continue
            m_el = ET.SubElement(asset, "mesh")
            m_el.set("name", mesh_name)
            m_el.set("file", fname)
            n_added += 1

    # 2. Rewire each rubber_hand body
    n_modified = 0
    for body in root.iter("body"):
        bn = body.get("name", "")
        if bn not in ("left_wrist_roll_rubber_hand", "right_wrist_roll_rubber_hand"):
            continue
        side = "left" if bn.startswith("left") else "right"
        if side not in sides_present:
            continue

        original_mesh_name = f"{side}_wrist_roll_rubber_hand"
        # Demote any geom referencing the original mesh to visual-only.
        for g in list(body):
            if g.tag != "geom":
                continue
            if g.get("mesh") == original_mesh_name:
                g.set("contype", "0")
                g.set("conaffinity", "0")
        # Append 2 new collision-only geoms (default contype=1/conaffinity=1).
        for part in ("forearm", "palm"):
            gm = ET.SubElement(body, "geom")
            gm.set("type", "mesh")
            gm.set("mesh", f"{side}_wrist_roll_rubber_hand_{part}")
        n_modified += 1

    return n_modified, n_added


def _rewrite_meshdir(root: ET.Element, meshdir: Path) -> None:
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        compiler.set("angle", "radian")
        root.insert(0, compiler)
    compiler.set("meshdir", str(meshdir))


def _add_ground_and_light(root: ET.Element) -> None:
    """Normalize worldbody: exactly one named ``ground`` plane + one light.

    MuJoCo allows multiple ``<worldbody>`` blocks; ``root.iter("worldbody")`` walks
    all of them. Upstream's ``g1_23dof_rev_1_0.xml`` has a second ``<worldbody>``
    with a ``<geom name="floor">`` plane (named ``floor``, not ``ground``). The
    holosoma retargeter's collision filter uses **substring ``"ground"``** to
    identify ground-like geoms; a plane named ``floor`` is NOT recognized, so
    robot-floor contacts would silently fall through the filter.

    Fix: in every worldbody block, rename any ``<geom>`` whose ``name`` or
    material contains ``floor`` and whose ``type`` is (or defaults to) plane
    to ``name="ground"``. If still no ``ground`` plane exists after the rename
    pass, add one. Light is added once if absent.
    """
    worldbodies = list(root.iter("worldbody"))
    if not worldbodies:
        return

    # Rename any floor planes to ground
    have_ground = False
    for wb in worldbodies:
        for g in list(wb.findall("geom")):
            gtype = g.get("type", "")
            gname = g.get("name", "")
            # Catch both explicit floor and unnamed planes
            if gtype == "plane" and "floor" in gname:
                g.set("name", "ground")
            if g.get("name") == "ground":
                have_ground = True

    # If no ground plane anywhere, add one in the first worldbody
    wb_primary = worldbodies[0]
    if not have_ground:
        ground = ET.Element("geom")
        for k, v in (
            ("name", "ground"),
            ("type", "plane"),
            ("size", "10 10 0.1"),
            ("pos", "0 0 0"),
            ("rgba", "0.5 0.5 0.5 1"),
        ):
            ground.set(k, v)
        wb_primary.insert(0, ground)

    # Ensure at least one light somewhere
    has_light = any(bool(wb.findall("light")) for wb in worldbodies)
    if not has_light:
        light = ET.Element("light")
        for k, v in (("pos", "0 0 1000"), ("castshadow", "true"), ("directional", "true")):
            light.set(k, v)
        # Insert after ground if present, else at start
        idx = 0
        for i, c in enumerate(wb_primary):
            if c.tag == "geom" and c.get("name") == "ground":
                idx = i + 1
                break
        wb_primary.insert(idx, light)


def port_23dof(
    upstream_path: Path, output_path: Path, meshdir: Path, meshdir_attr: str | None = None
) -> dict:
    """Generate ``g1_23dof.xml`` from upstream. Returns stats dict.

    ``meshdir`` is where the meshes are (used to look for the split hand meshes);
    ``meshdir_attr`` is what is written to ``<compiler meshdir>``, e.g. a path relative to the
    output file's directory (default: ``meshdir`` itself).
    """
    tree = ET.parse(upstream_path)
    root = tree.getroot()
    # R1. Rename model
    root.set("model", "g1_23dof")
    # R2. meshdir
    _rewrite_meshdir(root, meshdir_attr if meshdir_attr is not None else meshdir)
    # R3. Anonymous <freejoint/>
    fj_replaced = _rename_floating_base_joint(root)
    # R4. Keep contype/conaffinity (no-op)
    # R5. Strip actuator/sensor/contact/exclude/site
    n_stripped = _remove_children_by_tag(
        root, {"actuator", "sensor", "contact", "exclude", "site"}
    )
    # R6. Split foot spheres
    n_ankles = _split_foot_spheres(root)
    # R7. Add ground + light
    _add_ground_and_light(root)
    # R8. Deduplicate same-mesh-same-pose collision geoms within each body.
    # Upstream pattern: visual+collision (group=1) + pure collision copy → identical
    # twin contacts per frame. Keep only the group=1 copy as coll-enabled; disable
    # the extra on the twin. Distinct-mesh multi-contact (torso=3 meshes, pelvis=2)
    # is preserved intentionally.
    n_dup_disabled, n_bodies_dedup = _deduplicate_collision_geoms(root)
    # R9. Substitute split rubber_hand collision meshes if available. Runs AFTER
    # dedup so the "single remaining collision geom per rubber_hand" is the one
    # we convert to visual-only. No-op if split STLs don't exist in meshdir.
    n_hands_split, n_split_meshes_added = _insert_split_hand_meshes(root, meshdir)
    # Pretty print
    ET.indent(tree, space="  ")
    # Add a header comment
    header = (
        "<!-- Generated by lac_retarget.models.robot. "
        f"Source: {upstream_path.name}. "
        "Do not edit by hand; rerun the port script to regenerate. -->"
    )
    xml_bytes = ET.tostring(root, encoding="unicode")
    xml_bytes = header + "\n" + xml_bytes
    output_path.write_text(xml_bytes)
    return {
        "freejoint_replaced": fj_replaced,
        "blocks_stripped": n_stripped,
        "ankle_bodies_split": n_ankles,
        "duplicate_coll_disabled": n_dup_disabled,
        "bodies_deduplicated": n_bodies_dedup,
        "hands_split_into_forearm_palm": n_hands_split,
        "split_hand_meshes_added": n_split_meshes_added,
    }


def build_w_largebox(base_xml_path: Path, output_path: Path, largebox_obj: Path) -> None:
    """Build ``g1_23dof_w_largebox.xml`` by adding largebox asset + body to base XML.

    Structure matches ``g1_29dof_w_largebox.xml`` (holosoma's reference scene):
      - ``<asset>`` gets an extra ``<mesh name="largebox_mesh" file="..." scale="1 1 1"/>``
      - ``<worldbody>`` gets an extra ``<body name="largebox_link">`` sibling (free joint)
      - Scene polish (visual/headlight/statistic) copied for parity.
    """
    tree = ET.parse(base_xml_path)
    root = tree.getroot()
    root.set("model", "g1_23dof_w_largebox")

    # Add largebox mesh to <asset>
    asset = root.find("asset")
    if asset is None:
        raise RuntimeError("base XML missing <asset> block")
    lb_mesh = ET.SubElement(asset, "mesh")
    lb_mesh.set("name", "largebox_mesh")
    lb_mesh.set("file", str(largebox_obj))
    lb_mesh.set("scale", "1 1 1")

    # Add largebox body (free joint) to <worldbody>
    wb = root.find("worldbody")
    if wb is None:
        raise RuntimeError("base XML missing <worldbody> block")
    lb = ET.SubElement(wb, "body")
    lb.set("name", "largebox_link")
    ET.SubElement(lb, "freejoint")
    lb_inertial = ET.SubElement(lb, "inertial")
    lb_inertial.set("pos", "0 0 0")
    lb_inertial.set("mass", "0.1")
    lb_inertial.set("diaginertia", "0.002 0.002 0.002")
    lb_geom = ET.SubElement(lb, "geom")
    for k, v in (
        ("name", "largebox"),
        ("type", "mesh"),
        ("mesh", "largebox_mesh"),
        ("contype", "1"),
        ("conaffinity", "1"),
        ("pos", "0 0 0"),
        ("quat", "1 0 0 0"),
        ("rgba", "0.7 0.8 0.9 0.7"),
        ("friction", "0.9 0.5 0.5"),
        ("solref", "0.02 1"),
        ("solimp", "0.9 0.95 0.001"),
    ):
        lb_geom.set(k, v)

    # Scene polish (visual/statistic, copied from holosoma's 29DOF w_largebox)
    stat = ET.SubElement(root, "statistic")
    stat.set("center", "1.0 0.7 1.0")
    stat.set("extent", "0.8")
    vis = ET.SubElement(root, "visual")
    hl = ET.SubElement(vis, "headlight")
    hl.set("diffuse", "0.6 0.6 0.6")
    hl.set("ambient", "0.1 0.1 0.1")
    hl.set("specular", "0.9 0.9 0.9")
    rgba = ET.SubElement(vis, "rgba")
    rgba.set("haze", "0.15 0.25 0.35 1")
    glb = ET.SubElement(vis, "global")
    glb.set("azimuth", "-140")
    glb.set("elevation", "-20")

    ET.indent(tree, space="  ")
    xml_str = ET.tostring(root, encoding="unicode")
    header = (
        "<!-- Generated by lac_retarget.models.robot (build_w_largebox). "
        "Template for the object scenes; do not edit by hand. -->"
    )
    output_path.write_text(header + "\n" + xml_str)


def _validate_with_mujoco(xml_path: Path) -> dict:
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    n_coll = sum(
        1 for g in range(m.ngeom)
        if int(m.geom_contype[g]) or int(m.geom_conaffinity[g])
    )
    # Bodies with at least one collision geom
    from collections import defaultdict
    coll_bodies = defaultdict(int)
    for g in range(m.ngeom):
        if int(m.geom_contype[g]) or int(m.geom_conaffinity[g]):
            bid = int(m.geom_bodyid[g])
            bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            coll_bodies[bn] += 1
    return {
        "ngeom": int(m.ngeom),
        "n_coll_geoms": n_coll,
        "coll_bodies": dict(coll_bodies),
    }


# ---- two robots in one scene --------------------------------------------------------
PASSIVE_PREFIX = "r2_"


def _extract_pelvis_block(text: str) -> str:
    """The whole ``<body name="pelvis" ...> ... </body>`` block (root body)."""
    lines = text.splitlines(keepends=True)
    start = None
    for i, line in enumerate(lines):
        if '<body name="pelvis"' in line:
            start = i
            break
    if start is None:
        raise ValueError('Could not find <body name="pelvis"')
    depth = 0
    end = None
    for i in range(start, len(lines)):
        if "<body " in lines[i]:
            depth += 1
        if "</body>" in lines[i]:
            depth -= 1
            if depth == 0:
                end = i
                break
    if end is None:
        raise ValueError("Could not find matching </body> for pelvis")
    return "".join(lines[start : end + 1])


def _add_prefix(block: str, prefix: str) -> str:
    """Prefix all body/joint names. Mesh references and other attributes untouched."""
    if not prefix:
        return block

    def repl(m: re.Match) -> str:
        attr, val = m.group(1), m.group(2)
        return f'{attr}="{prefix}{val}"'

    return re.sub(r'(name|joint)="([^"]+)"', repl, block)


def _set_geom_rgba(block: str, rgba: str) -> str:
    """Set rgba for all geom lines so the passive robot is visually distinct."""
    block = re.sub(r'\brgba="[^"]*"', f'rgba="{rgba}"', block)

    def add_rgba_to_geom(m: re.Match) -> str:
        line = m.group(0)
        if "rgba=" in line:
            return line
        return line.replace("<geom ", f'<geom rgba="{rgba}" ', 1)

    return re.sub(r"<geom [^>]+>", add_rgba_to_geom, block)


def build_dual_scene(
    single_xml: Path,
    out_xml: Path,
    model_name: str,
    active_offset_y: float = 0.25,
    passive_offset_y: float = -0.25,
    passive_rgba: str = "0.4 0.6 0.9 0.55",
) -> None:
    """Scene with two copies of the robot in ``single_xml``.

    The active robot (the one being retargeted) keeps the original names, so holosoma's
    joint mapping applies unchanged; the passive robot (kinematically driven by a fixed qpos
    sequence) gets the prefix ``r2_``. The initial pelvis offsets only keep the robots apart
    when no qpos is set.
    """
    text = Path(single_xml).read_text(encoding="utf-8")
    pelvis_block = _extract_pelvis_block(text)
    active_block = _add_prefix(pelvis_block, "")
    passive_block = _add_prefix(pelvis_block, PASSIVE_PREFIX)
    passive_block = _set_geom_rgba(passive_block, passive_rgba)
    z = 0.793
    active_block = re.sub(
        r'(<body name="pelvis" pos=")[^"]*(")', rf"\g<1>0 {active_offset_y} {z}\g<2>", active_block, count=1
    )
    passive_block = re.sub(
        r'(<body name="r2_pelvis" pos=")[^"]*(")', rf"\g<1>0 {passive_offset_y} {z}\g<2>", passive_block, count=1
    )
    active_block = "\n".join("    " + line for line in active_block.splitlines())
    passive_block = "\n".join("    " + line for line in passive_block.splitlines())
    asset_match = re.search(r"<asset>(.*?)</asset>", text, re.DOTALL)
    if asset_match is None:
        raise ValueError("No <asset>...</asset> in source XML")
    asset_section = asset_match.group(0)
    compiler_match = re.search(r"<compiler\b[^>]*?/>", text)
    compiler_line = compiler_match.group(0) if compiler_match else '<compiler angle="radian"/>'
    dual = f'''<!-- Generated by lac_retarget.models.robot (build_dual_scene).
     Source: {Path(single_xml).name}.
     Active robot: unprefixed (matches holosoma's joint mapping).
     Passive robot: r2_ prefix (identified by the dual retargeter).
     Do not edit by hand. -->
<mujoco model="{model_name}">
  {compiler_line}
  {asset_section}
  <worldbody>
    <light pos="1 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
{active_block}
{passive_block}
  </worldbody>

  <statistic center="0.0 0.0 1.0" extent="2.0"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.1 0.1 0.1" specular="0.9 0.9 0.9"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="-140" elevation="-20"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="flat" rgb1="0 0 0" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
</mujoco>
'''
    Path(out_xml).write_text(dual, encoding="utf-8")
