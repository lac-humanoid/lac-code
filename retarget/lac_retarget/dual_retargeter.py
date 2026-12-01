# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Derived from holosoma's InteractionMeshRetargeter
# (holosoma_retargeting/src/interaction_mesh_retargeter.py, Apache-2.0) and modified for LAC:
# the "object" is a second robot whose motion is fixed in advance (two-person clips).
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import ModuleType

import cvxpy as cp  # type: ignore[import-not-found]
import mujoco  # type: ignore[import-not-found]
import numpy as np
import trimesh
import viser  # type: ignore[import-not-found]
import yourdfpy  # type: ignore[import-untyped]
from scipy import sparse as sp  # type: ignore[import-untyped]
from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]
from tqdm import tqdm
from viser.extras import ViserUrdf  # type: ignore[import-not-found]

from holosoma_retargeting.config_types.retargeter import FootLockConfig, SelfCollisionConfig

from holosoma_retargeting.src.mujoco_utils import _world_mesh_from_geom  # noqa: E402
from holosoma_retargeting.src.utils import (  # noqa: E402
    calculate_laplacian_coordinates,
    calculate_laplacian_matrix,
    create_interaction_mesh,
    get_adjacency_list,
    transform_points_local_to_world,
    transform_points_world_to_local,
)
from holosoma_retargeting.src.viser_utils import create_motion_control_sliders  # noqa: E402


class DualInteractionMeshRetargeter:
    """Two-robot staged dual-IK extension.

    Active robot uses unprefixed body names (matched by JOINTS_MAPPING).
    Passive robot uses ``r2_`` body-name prefix and is kinematically driven
    (its qpos slice locked to a pre-retargeted sequence each frame).

    SQP only optimises the active robot's qpos. The interaction mesh
    Laplacian uses the active robot's 15 keypoints + the passive robot's
    15 keypoints (computed each frame via FK of the locked qpos).

    Forked from ``interaction_mesh_retargeter.InteractionMeshRetargeter``.
    Per-feature changes vs the original:
      * ``__init__``: scene XML ``<robot>_w_<robot>.xml``;
        passive keypoint body ids pre-resolved.
      * ``retarget_motion`` signature: takes ``passive_robot_qpos[T, 7+dof]``
        instead of ``object_poses, object_points_local_*``.
      * Per-frame: passive keypoints recomputed from FK; passive qpos locked.
      * ``_update_jacobians_and_phis_from_q.masks_ok``: prefix-aware
        cross-robot filter (active <-> r2_, plus feet <-> ground).
      * Contact log filter: keep only cross-robot pairs (active <-> r2_).
      * ``solve_single_iteration``: ``obj_frame=False`` (Laplacian in world).
    """

    PASSIVE_PREFIX = "r2_"
    # Set in __init__ from the robot's dof: qpos slice of the passive robot and of its free joint.
    PASSIVE_QPOS_SLICE: slice
    PASSIVE_FREEJOINT_SLICE: slice

    def __init__(
        self,
        task_constants: ModuleType,
        object_urdf_path: str,
        q_a_init_idx: int = -7,
        activate_foot_sticking: bool = True,
        activate_obj_non_penetration: bool = True,
        activate_joint_limits: bool = True,
        step_size: float = 0.2,
        collision_detection_threshold: float = 0.1,
        penetration_tolerance: float = 1e-3,
        foot_sticking_tolerance: float = 1e-3,
        foot_lock: FootLockConfig | None = None,
        self_collision: SelfCollisionConfig | None = None,
        visualize: bool = False,
        debug: bool = False,
        w_nominal_tracking_init: float = 5.0,
        nominal_tracking_tau: float = 10.0,
    ):
        """This kinematic retargeter solves the diffIK problem with hard constraints in SQP style.
        During each SQP iteration, the problem is solved with the following constraints and costs:
            1. [Cost] Minimize the Laplacian deformation in the object frame.
            2. [Constraint] Enforce the non-penetration constraints w/ the ground and (if activated) the object.
            3. [Constraint] Enforce the foot sticking constraints if activated.
            4. [Constraint] Enforce the joint limits if activated.
            5. [Constraint] Enforce trust region of dq.
        The constraints are linearized and the costs are quadratic with a trust region.

        Args:
            q_a_init_idx: the index in robot's configuration where the optimization variables start. -7: starts from the
            floating base, -3: starts from the translation of the floating base, 0: starts from the actuated DOF,
            12: starts from waist, 15: starts from left shoulder
            step_size: trust region for each SQP iteration.
            collision_detection_threshold: only start to detect collision
            when the distance is smaller than this threshold.
            penetration_tolerance: tolerance for penetration when enforcing non-penetration constraints.
            foot_sticking_tolerance: tolerance for foot sticking constraints in x, y.
            foot_lock: configuration for explicit frame-range based foot locking constraints.
            nominal_tracking_tau: the time constant for the nominal tracking cost.
        """

        self.robot_model_path = task_constants.ROBOT_URDF_FILE
        self.object_model_path = object_urdf_path
        self.object_name = task_constants.OBJECT_NAME
        self.collision_detection_threshold = collision_detection_threshold
        # Per-frame contact log (cross-robot contacts).
        # Each entry is a list of dicts (one per accepted contact pair on that frame).
        # Reset at the start of each retarget_motion call so re-use of the retargeter is safe.
        self._contact_log: list = []
        self.activate_foot_sticking = activate_foot_sticking
        self.activate_obj_non_penetration = activate_obj_non_penetration
        self.activate_joint_limits = activate_joint_limits
        self.foot_links = dict(zip(task_constants.FOOT_STICKING_LINKS, task_constants.FOOT_STICKING_LINKS))
        self.penetration_tolerance = penetration_tolerance
        self.step_size = step_size
        self.visualize = visualize
        self.debug = debug
        self.demo_joints = task_constants.DEMO_JOINTS
        self.laplacian_match_links = task_constants.JOINTS_MAPPING
        self.task_constants = task_constants

        self.smplh_mapped_joint_indices = [self.demo_joints.index(name) for name in self.laplacian_match_links]

        # Setup weights and parameters
        self.laplacian_weights = 10
        self.smooth_weight = 0.2
        # Tolerance for foot sticking constraints in x, y.
        self.foot_sticking_tolerance = foot_sticking_tolerance
        self._init_foot_lock(foot_lock)
        self._self_collision_config = self_collision

        # Setup visualization if requested
        if self.visualize:
            self._setup_visualization()

        # Load Mujoco model
        if self.object_name == "ground":
            robot_xml_path = self.robot_model_path.replace(".urdf", ".xml")
        elif self.object_name == "multi_boxes":
            robot_xml_path = self.task_constants.SCENE_XML_FILE
        else:
            # Optional suffix lets a parallel pipeline (e.g. CoACD convex-decomp)
            # point at a side-by-side scene XML without conflicting with the
            # single-hull default (suffix == "" -> existing behaviour).
            suffix = getattr(self.task_constants, "SCENE_XML_SUFFIX", "")
            suffix_str = f"_{suffix}" if suffix else ""
            robot_xml_path = self.robot_model_path.replace(
                ".urdf", f"_w_{self.object_name}{suffix_str}.xml"
            )

        self.robot_model = mujoco.MjModel.from_xml_path(robot_xml_path)
        print("Loading robot model from: ", robot_xml_path)

        self.robot_data = mujoco.MjData(self.robot_model)
        self._init_self_collision(self._self_collision_config)

        if self.robot_data.qpos.shape[0] > 7 + self.task_constants.ROBOT_DOF:
            self.has_dynamic_object = True
        else:
            self.has_dynamic_object = False

        self.nq = self.robot_model.nq

        # ---- Dual-mode passive-robot setup ----
        # Pre-resolve passive robot body ids for the same JOINTS_MAPPING the
        # active robot uses (just with r2_ prefix). These are used per-frame
        # by _compute_passive_keypoints_world to feed the Laplacian as
        # "obj_pts_local" in solve_single_iteration.
        self._passive_keypoint_body_ids: list[int] = []
        self._passive_keypoint_body_names: list[str] = []
        for active_link in self.laplacian_match_links.values():
            passive_name = self.PASSIVE_PREFIX + active_link
            bid = mujoco.mj_name2id(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, passive_name)
            if bid < 0:
                raise RuntimeError(
                    f"DualInteractionMeshRetargeter: passive robot body '{passive_name}' "
                    f"not found in the two-robot scene XML (see lac_retarget.models.dual_scene)."
                )
            self._passive_keypoint_body_ids.append(int(bid))
            self._passive_keypoint_body_names.append(passive_name)
        # The passive robot's qpos follows the active robot's: [active 7+dof | passive 7+dof].
        nq_robot = 7 + int(self.task_constants.ROBOT_DOF)
        free_jnts = [j for j in range(self.robot_model.njnt)
                     if self.robot_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        assert len(free_jnts) == 2, f"Expected exactly 2 freejoints (active+passive), got {len(free_jnts)}"
        passive_freejoint_addr = int(self.robot_model.jnt_qposadr[free_jnts[1]])
        assert passive_freejoint_addr == nq_robot, (
            f"Passive freejoint at qpos addr {passive_freejoint_addr}, expected {nq_robot}. "
            "Active+passive layout assumption broken."
        )
        assert self.nq == 2 * nq_robot, (
            f"Two-robot scene has nq={self.nq}, expected {2 * nq_robot} (2 x (7 + ROBOT_DOF))."
        )
        self.nq_robot = nq_robot
        self.PASSIVE_QPOS_SLICE = slice(nq_robot, 2 * nq_robot)
        self.PASSIVE_FREEJOINT_SLICE = slice(nq_robot, nq_robot + 7)

        # ---- Surface-point sampling on passive robot links (OMOMO analog) ----
        # Mirrors load_object_data(sample_count=100) but adapted for an
        # articulated robot: per-link area-proportional sampling, stored as
        # (body_id, local_pos) so per-frame FK is one xform per point.
        # Use total_count=50 here (smaller than OMOMO's 100 because robot has
        # 23 link meshes vs OMOMO object's 1 mesh; need >50% reduction to keep
        # SQP cost manageable in dual mode).
        self._passive_surface_total_count = 50
        self._init_passive_surface_points(total_count=self._passive_surface_total_count)

        self.q_a_init_idx = q_a_init_idx
        self.q_a_indices = np.arange(7 + self.q_a_init_idx, 7 + self.task_constants.ROBOT_DOF)

        self.nq_a = len(self.q_a_indices)

        # Create complete limits with floating base (-inf, inf) and actuated joint limits
        n_floating_base = 7
        joint_names = [self.robot_model.joint(i).name for i in range(self.robot_model.njnt)]
        actuated_joints = [(i, name) for i, name in enumerate(joint_names) if name]  # Filter out None names

        large_number = 1e6
        complete_lower_limits = np.concatenate(
            [-large_number * np.ones(n_floating_base), self.robot_model.jnt_range[[i for i, _ in actuated_joints], 0]]
        )
        complete_upper_limits = np.concatenate(
            [large_number * np.ones(n_floating_base), self.robot_model.jnt_range[[i for i, _ in actuated_joints], 1]]
        )

        self.q_a_lb = complete_lower_limits[self.q_a_indices]
        self.q_a_ub = complete_upper_limits[self.q_a_indices]

        self.q_a_lb[np.array(list(self.task_constants.MANUAL_LB.keys())).astype(int)] = list(
            self.task_constants.MANUAL_LB.values()
        )
        self.q_a_ub[np.array(list(self.task_constants.MANUAL_UB.keys())).astype(int)] = list(
            self.task_constants.MANUAL_UB.values()
        )

        # Prevent too much waist twist
        self.Q_diag = np.zeros(self.nq_a) * 1e-3
        self.Q_diag[np.array(list(self.task_constants.MANUAL_COST.keys())).astype(int)] = list(
            self.task_constants.MANUAL_COST.values()
        )

        self.w_nominal_tracking_init = w_nominal_tracking_init
        self.nominal_tracking_tau = nominal_tracking_tau
        self.track_nominal_indices = task_constants.NOMINAL_TRACKING_INDICES

    def _init_foot_lock(self, foot_lock: FootLockConfig | None) -> None:
        """Initialize foot lock configuration and normalize window mappings."""
        self.foot_lock = foot_lock or FootLockConfig()
        self._foot_lock_windows: dict[str, tuple[tuple[int, int], ...]] = {"left": (), "right": ()}
        if self.foot_lock.windows is None:
            return
        for key, windows in self.foot_lock.windows.items():
            key_lower = key.lower()
            side = None
            if key_lower.startswith("l") or ("left" in key_lower):
                side = "left"
            elif key_lower.startswith("r") or ("right" in key_lower):
                side = "right"
            if side is None:
                continue

            normalized_windows: list[tuple[int, int]] = []
            for window in windows:
                if len(window) != 2:
                    raise ValueError(f"Invalid foot lock window for {key}: {window}")
                start, end = int(window[0]), int(window[1])
                if end < start:
                    raise ValueError(f"Invalid foot lock window with end < start for {key}: {window}")
                normalized_windows.append((start, end))
            self._foot_lock_windows[side] = tuple(normalized_windows)

    def _init_self_collision(self, self_collision: SelfCollisionConfig | None) -> None:
        """Initialize self-collision configuration and precompute geom pairs."""
        sc = self_collision or SelfCollisionConfig()
        self._self_collision_enabled = sc.enable and len(sc.pairs) > 0
        self._self_collision_tolerance = sc.tolerance
        self._self_collision_windows: list[tuple[int, int]] | None = sc.windows
        self._self_collision_geom_pairs: list[tuple[int, int]] = []

        self._sc_last_vis_frame = -1

        if not self._self_collision_enabled:
            return

        m = self.robot_model

        # Build body_name → [geom_ids] mapping (only geoms with collision enabled)
        body_to_geoms: dict[str, list[int]] = {}
        for g in range(m.ngeom):
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            body_id = m.geom_bodyid[g]
            body_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
            body_to_geoms.setdefault(body_name, []).append(g)

        # Build geom pairs from body name pairs
        for body_a, body_b in sc.pairs:
            geoms_a = body_to_geoms.get(body_a, [])
            geoms_b = body_to_geoms.get(body_b, [])
            if not geoms_a:
                print(f"[SelfCollision] Warning: no collision geoms found for body '{body_a}'")
            if not geoms_b:
                print(f"[SelfCollision] Warning: no collision geoms found for body '{body_b}'")
            for ga in geoms_a:
                for gb in geoms_b:
                    self._self_collision_geom_pairs.append((ga, gb))

        print(
            f"[SelfCollision] Initialized with {len(self._self_collision_geom_pairs)} geom pairs "
            f"from {len(sc.pairs)} body pairs, tolerance={sc.tolerance}m"
        )

    def _compute_passive_keypoints_world(self, q_passive_full: np.ndarray) -> np.ndarray:
        """FK the passive robot to its locked qpos and return its 15 keypoint world positions.

        Args:
            q_passive_full: (7+dof,) array - passive robot's full qpos (7 root + joints).
                            Will be written into self.robot_data.qpos[PASSIVE_QPOS_SLICE].

        Returns:
            (15, 3) array of passive robot keypoint world coordinates, in the same
            order as self.laplacian_match_links.values().
        """
        self.robot_data.qpos[self.PASSIVE_QPOS_SLICE] = q_passive_full
        mujoco.mj_forward(self.robot_model, self.robot_data)
        return np.stack([self.robot_data.xpos[bid].copy() for bid in self._passive_keypoint_body_ids])

    def _init_passive_surface_points(self, total_count: int = 50) -> None:
        """Sample surface points on each passive (r2_*) robot link's mesh, allocated
        proportional to link surface area. Mirrors OMOMO's load_object_data.

        Stores ``self._passive_surface_points`` = list of (body_id, local_pos) tuples,
        where local_pos is in the link's local frame. Per-frame FK then gives world
        positions via xpos + xmat @ local_pos.
        """
        m = self.robot_model
        # 1) For each r2_* body, find its first mesh geom and the corresponding mesh data.
        #    Multiple geoms per body possible (e.g. visual + collision); pick the first
        #    geom that has a valid mesh_dataid (mujoco mesh_dataid==-1 means non-mesh
        #    primitive like sphere/box).
        rng = np.random.default_rng(seed=42)
        per_body_areas: list[tuple[int, np.ndarray, np.ndarray]] = []  # (body_id, verts_local, faces)
        for bid in range(m.nbody):
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if not bname.startswith(self.PASSIVE_PREFIX):
                continue
            # Find a mesh-typed geom on this body (prefer collision-active geoms).
            chosen_mesh_id = -1
            for gid in range(m.ngeom):
                if int(m.geom_bodyid[gid]) != bid:
                    continue
                mesh_id = int(m.geom_dataid[gid])
                if mesh_id < 0:
                    continue
                # Prefer collision-active (contype != 0) geom; fall back to any mesh.
                if int(m.geom_contype[gid]) != 0 and chosen_mesh_id == -1:
                    chosen_mesh_id = mesh_id
                    break
                if chosen_mesh_id == -1:
                    chosen_mesh_id = mesh_id
            if chosen_mesh_id < 0:
                continue
            # Extract mesh vertices/faces for this mesh from MjModel arrays.
            vstart = int(m.mesh_vertadr[chosen_mesh_id])
            vnum = int(m.mesh_vertnum[chosen_mesh_id])
            fstart = int(m.mesh_faceadr[chosen_mesh_id])
            fnum = int(m.mesh_facenum[chosen_mesh_id])
            verts = m.mesh_vert[vstart:vstart + vnum].copy()  # (V, 3) in mesh-local frame
            faces = m.mesh_face[fstart:fstart + fnum].copy()  # (F, 3)
            per_body_areas.append((bid, verts, faces))

        if not per_body_areas:
            raise RuntimeError(f"No mesh-bearing bodies found with prefix '{self.PASSIVE_PREFIX}'")

        # 2) Compute per-body surface area, allocate counts proportionally.
        body_areas = np.array([trimesh.Trimesh(v, f, process=False).area for _, v, f in per_body_areas])
        total_area = body_areas.sum()
        # Each body gets at least 1 point if total_count >= n_bodies.
        raw_alloc = total_count * body_areas / total_area
        counts = np.maximum(1, np.round(raw_alloc)).astype(int) if total_count >= len(per_body_areas) else np.round(raw_alloc).astype(int)
        # Adjust to exactly total_count by trimming/padding the largest body.
        diff = int(total_count - counts.sum())
        if diff != 0:
            biggest = int(np.argmax(body_areas))
            counts[biggest] = max(0, counts[biggest] + diff)

        # 3) Sample per-body via trimesh.sample.sample_surface_even.
        self._passive_surface_points: list[tuple[int, np.ndarray]] = []
        for (bid, verts, faces), n in zip(per_body_areas, counts):
            if n <= 0:
                continue
            mesh = trimesh.Trimesh(verts, faces, process=False)
            try:
                pts, _ = trimesh.sample.sample_surface_even(mesh, n, seed=42)
            except Exception:
                pts, _ = trimesh.sample.sample_surface(mesh, n)
            for p in pts:
                self._passive_surface_points.append((bid, np.asarray(p, dtype=np.float64)))

        actual = len(self._passive_surface_points)
        print(f"[DualRetargeter] Passive surface points: {actual} pts across "
              f"{len(per_body_areas)} r2_* bodies (target was {total_count}).")
        # Sanity for downstream: expose count.
        self.passive_surface_count = actual

    def _compute_passive_surface_world(self, q_passive_full: np.ndarray) -> np.ndarray:
        """FK passive robot to ``q_passive_full`` and return ``(N, 3)`` world coords for
        all sampled passive-surface points. ``N == self.passive_surface_count``.
        """
        self.robot_data.qpos[self.PASSIVE_QPOS_SLICE] = q_passive_full
        mujoco.mj_forward(self.robot_model, self.robot_data)
        out = np.empty((len(self._passive_surface_points), 3), dtype=np.float64)
        for i, (bid, lp) in enumerate(self._passive_surface_points):
            xpos = self.robot_data.xpos[bid]                 # (3,) link origin in world
            xmat = self.robot_data.xmat[bid].reshape(3, 3)   # (3,3) link rotation in world
            out[i] = xpos + xmat @ lp
        return out

    def _setup_visualization(self):
        """Setup Viser visualization components."""
        self.server = viser.ViserServer()

        # 1) Ensure a world frame exists (absolute path!)
        try:
            self.server.scene.add_frame("/world", show_axes=False)
        except Exception:
            print("Starting viser")

        # Create parent frames for robot and object
        self.robot_base = self.server.scene.add_frame("/world/robot", show_axes=False)

        print("robot_model_path: ", self.robot_model_path)

        # Load robot URDF
        self.robot_urdf = yourdfpy.URDF.load(
            self.robot_model_path,
            load_meshes=True,
            build_scene_graph=True,
        )

        print("Viser using robot URDF: ", self.robot_model_path)

        # Create ViserUrdf instance for robot, attaching it to the robot_base frame
        self.viser_robot = ViserUrdf(
            self.server,
            urdf_or_path=self.robot_urdf,
            root_node_name="/world/robot",  # This links to the robot_base frame we created
        )

        # Similarly for object
        if self.object_model_path:
            self.object_base = self.server.scene.add_frame("/world/object", show_axes=False)

            self.object_urdf = yourdfpy.URDF.load(
                self.object_model_path,
                load_meshes=True,
                build_scene_graph=True,
            )

            # Create ViserUrdf instance for object, attaching it to the object_base frame
            self.viser_object = ViserUrdf(
                self.server,
                urdf_or_path=self.object_urdf,
                root_node_name="/world/object",  # This links to the object_base frame we created
            )
            print("Viser using object URDF: ", self.object_model_path)

        else:
            self.viser_object = None

        # Check the number of actuated joints and their names
        robot_joint_limits = self.viser_robot.get_actuated_joint_limits()
        print("\nRobot joints:")
        print("Number of actuated joints:", len(robot_joint_limits))
        print("Joint names:", list(robot_joint_limits.keys()))

        # Initialize robot with this configuration
        robot_initial_config = np.zeros(len(robot_joint_limits))
        self.viser_robot.update_cfg(robot_initial_config)

        # Add grid
        self.server.scene.add_grid(
            "/world/grid",
            width=8,
            height=8,
            position=(0.0, 0.0, 0.0),
        )

    def draw_mesh_from_geom(self, model, data, geom_id, geom_name, name="/mesh", color=(50, 150, 255), opacity=0.5):
        """
        Draw a single MuJoCo mesh geom (already baked to world coords) in viser.
        color is [0, 255] RGB ints; opacity is [0,1].
        """
        if not hasattr(self, "server"):
            return
        V, F = _world_mesh_from_geom(model, data, geom_id, geom_name)
        self.server.scene.add_mesh_simple(
            name,
            vertices=V.astype(np.float32),
            faces=F.astype(np.int32),
            position=(0.0, 0.0, 0.0),  # already world-frame
            color=tuple(int(c) for c in color),
            opacity=float(opacity),
        )

    def draw_mesh_pair_with_contact(
        self,
        model,
        data,
        geom_id1,
        geom_id2,
        geom1_name,
        geom2_name,
        fromto=None,
        group_name="pair",
        color1=(50, 150, 255),
        color2=(255, 120, 60),
        opacity=0.45,
        show_segment=True,
    ):
        """
        Draw two meshes and (optionally) a contact/query segment.
        Uses the existing self.draw_keypoints(...) to visualize points.
        """
        # Note: sometime geom does not have mesh, mesh_id will be -1
        if int(model.geom_dataid[geom_id1]) == -1 or int(model.geom_dataid[geom_id2]) == -1:
            return

        base = f"/{group_name}"
        # meshes
        self.draw_mesh_from_geom(model, data, geom_id1, geom1_name, name=f"{base}/mesh1", color=color1, opacity=opacity)
        self.draw_mesh_from_geom(model, data, geom_id2, geom2_name, name=f"{base}/mesh2", color=color2, opacity=opacity)

        # contact points (q: green, c: red) via your draw_keypoints
        if fromto is not None:
            q = np.asarray(fromto[:3], dtype=float)
            c = np.asarray(fromto[3:], dtype=float)

            # your existing helper (rgba expects floats 0..1)
            self.draw_keypoints(q, name=f"{group_name}_q", rgba=(0.0, 1.0, 0.0, 1.0))
            self.draw_keypoints(c, name=f"{group_name}_c", rgba=(1.0, 0.0, 0.0, 1.0))

    def retarget_motion(
        self,
        human_joint_motions,
        passive_robot_qpos,
        foot_sticking_sequences,
        q_a_init=None,
        q_nominal_list=None,
        original=True,
        dest_res_path=None,
    ):
        """Dual-IK retarget: solve for ACTIVE robot's qpos while PASSIVE
        robot is kinematically driven by ``passive_robot_qpos[T, 7+dof]``.

        Args:
            human_joint_motions: (T, num_joints, 3) SMPL-X joint positions for ACTIVE robot's tracking target.
            passive_robot_qpos: (T, 7+dof) pre-retargeted qpos for the passive robot. Each frame this is
                                written into the passive qpos slice before IK runs.
            foot_sticking_sequences: list of (left_sticking, right_sticking) per frame for the active robot.
            q_a_init: (7+dof,) initial qpos for the active robot.
            q_nominal_list: (T, 2*(7+dof)) optional nominal trajectory.
            original: see parent.
            dest_res_path: where to save the output NPZ.

        Returns:
            (retargeted_motions[T+1, 2*(7+dof)], [], [], tetrahedra)
            - retargeted_motions includes the initial q at index 0 + T converged frames.
        """
        num_frames = human_joint_motions.shape[0]
        assert passive_robot_qpos.shape == (num_frames, self.nq_robot), (
            f"Expected passive_robot_qpos shape ({num_frames}, {self.nq_robot}), got {passive_robot_qpos.shape}"
        )

        if q_nominal_list is not None:
            q_locked_list = q_nominal_list
        else:
            q_locked_list = np.zeros((num_frames, self.nq))
            q_locked_list[0, self.q_a_indices] = q_a_init

        # DUAL: lock the passive robot's full qpos instead of just an object freejoint (7 dims).
        q_locked_list[:, self.PASSIVE_QPOS_SLICE] = passive_robot_qpos

        q = np.copy(q_locked_list[0])
        retargeted_motions = [q]
        self._contact_log = []
        tetrahedra = []

        print(f"\nStarting DUAL motion retargeting for {num_frames} frames...")

        with tqdm(range(num_frames)) as pbar:
            for i in pbar:
                # Active robot's 15 SMPL-X-mapped target keypoints in WORLD frame.
                human_mapped_joints = human_joint_motions[i, self.smplh_mapped_joint_indices]

                # Passive robot's surface points (50 by default) in WORLD frame.
                # OMOMO analog: passive plays the role of "object", surface points
                # provide rich shape context for the Laplacian. Passive qpos is
                # locked, so this only needs to be FK'd ONCE per frame (not per
                # SQP iter).
                passive_surface = self._compute_passive_surface_world(
                    passive_robot_qpos[i]
                )

                # Build interaction mesh: 15 active keypoints + 50 passive surface points.
                # Strict OMOMO analog (matches load_object_data flow): no passive keypoints
                # in the mesh; passive geometry comes solely from sampled surface anchors.
                source_vertices, source_tetrahedra = create_interaction_mesh(
                    np.vstack([human_mapped_joints, passive_surface])
                )
                tetrahedra.append(source_tetrahedra)

                # Adjacency + target Laplacian (deformation reference).
                adj_list = get_adjacency_list(source_tetrahedra, len(source_vertices))
                target_laplacian = calculate_laplacian_coordinates(source_vertices, adj_list)

                # Optimization weight schedule (same as parent).
                if original:
                    w_nominal_tracking = self.w_nominal_tracking_init
                else:
                    w_nominal_tracking = self.w_nominal_tracking_init * np.exp(-i / self.nominal_tracking_tau)

                q, cost = self.iterate(
                    q_locked=q_locked_list[i],
                    q_n=q,
                    q_t_last=retargeted_motions[-1],
                    target_laplacian=target_laplacian,
                    adj_list=adj_list,
                    obj_pts_local=passive_surface,  # passive robot SURFACE points (OMOMO analog)
                    foot_sticking=foot_sticking_sequences[i],
                    w_nominal_tracking=w_nominal_tracking,
                    q_a_nominal=(q_nominal_list[i, self.q_a_indices] if q_nominal_list is not None else None),
                    init_t=i == 0,
                    n_iter=50 if i == 0 else 10,
                    frame_idx=i,
                )
                retargeted_motions.append(q)

                # === Capture per-frame CROSS-ROBOT contacts (active <-> r2_*). ===
                # Re-run collision with the converged q so we log the final contact set.
                self.robot_data.qpos[:] = q
                mujoco.mj_forward(self.robot_model, self.robot_data)
                mujoco.mj_collision(self.robot_model, self.robot_data)
                if not hasattr(self, "_geom_names") or len(self._geom_names) != self.robot_model.ngeom:
                    self._geom_names = [
                        mujoco.mj_id2name(self.robot_model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                        for g in range(self.robot_model.ngeom)
                    ]
                if not hasattr(self, "_geom_body_names"):
                    self._geom_body_names = [
                        mujoco.mj_id2name(self.robot_model, mujoco.mjtObj.mjOBJ_BODY,
                                          int(self.robot_model.geom_bodyid[g])) or ""
                        for g in range(self.robot_model.ngeom)
                    ]
                frame_contacts: list[dict] = []
                for k in range(self.robot_data.ncon):
                    c = self.robot_data.contact[k]
                    g1, g2 = int(c.geom1), int(c.geom2)
                    if g1 < 0 or g2 < 0:
                        continue
                    n1, n2 = self._geom_names[g1], self._geom_names[g2]
                    b1 = self._geom_body_names[g1]
                    b2 = self._geom_body_names[g2]
                    is_b1_passive = b1.startswith(self.PASSIVE_PREFIX)
                    is_b2_passive = b2.startswith(self.PASSIVE_PREFIX)
                    is_b1_ground = "ground" in n1 or "floor" in n1
                    is_b2_ground = "ground" in n2 or "floor" in n2
                    if is_b1_ground or is_b2_ground:
                        continue  # foot-ground contacts not in cross-robot log
                    if is_b1_passive == is_b2_passive:
                        continue  # both active or both passive => self-collision, not cross
                    # Normalize: side1 = active, side2 = passive
                    if is_b1_passive:
                        active_geom_name, passive_geom_name = n2, n1
                        active_body_name, passive_body_name = b2, b1
                    else:
                        active_geom_name, passive_geom_name = n1, n2
                        active_body_name, passive_body_name = b1, b2
                    frame_contacts.append({
                        "active_body_name": active_body_name,
                        "active_geom_name": active_geom_name,
                        "passive_body_name": passive_body_name,
                        "passive_geom_name": passive_geom_name,
                        "pos_world": np.asarray(c.pos, dtype=np.float64).copy(),
                        "normal_world": np.asarray(c.frame[:3], dtype=np.float64).copy(),
                        "dist": float(c.dist),
                    })
                self._contact_log.append(frame_contacts)

                pbar.set_postfix(cost=cost, n_cross=len(frame_contacts))

        # Save results.
        # qpos shape: (T, 2*(7+dof)) — full dual-robot qpos. contact_log_cross[t] is the cross-robot
        # narrow-phase set for frame t (variable length per frame, hence object dtype).
        contact_log_arr = np.array(self._contact_log, dtype=object)
        if not hasattr(self, "_geom_names"):
            self._geom_names = [
                mujoco.mj_id2name(self.robot_model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                for g in range(self.robot_model.ngeom)
            ]
        if dest_res_path is not None:
            np.savez(
                dest_res_path,
                qpos=np.array(retargeted_motions)[1:],
                human_joints=human_joint_motions,
                fps=30,
                cost=cost,
                contact_log_cross=contact_log_arr,
                contact_geom_names=np.array(self._geom_names, dtype=object),
                robot_model_path=str(self.robot_model_path),
                passive_qpos_locked=passive_robot_qpos,
            )
            print("Saving DUAL retarget results to path:", dest_res_path)

        return (
            np.array(retargeted_motions)[1:],
            tetrahedra,
        )

    def solve_single_iteration(
        self,
        q_locked: np.ndarray,
        q_a_n_last: np.ndarray,
        q_t_last: np.ndarray,
        target_laplacian: np.ndarray,
        adj_list: list[list[int]],
        obj_pts_local: np.ndarray,
        foot_sticking: tuple[bool, bool],
        w_nominal_tracking: float = 0.0,
        q_a_nominal: np.ndarray | None = None,
        verbose=False,
        init_t=False,
        frame_idx: int = 0,
    ):
        """The main function to solve a single iteration of the DiffIK problem.
        Args:
            q_locked: the locked robot and object configuration.
            q_a_n_last: the last optimized robot configuration at current time step.
            q_t_last: the robot and object configuration at the last time step.
            foot_sticking: a sequence of booleans indicating whether the foot [left, right] is sticking to the ground.
            smpl_joints: the (possibly scaled) SMPL joint positions to match for IK.
            q_ref: the reference robot configuration.
            smpl_joints_original: the original SMPL joint positions (used for contact matching).
            obj_original: the original object pose (used for contact matching).
            init_t: the current time step is the first time step.
            frame_idx: frame index used by explicit foot lock window constraints.
        """
        assert len(q_a_n_last) == self.nq_a

        # Lock the object pose and set the current robot slice to last accepted solution
        q = np.copy(q_locked)
        q[self.q_a_indices] = q_a_n_last

        # Compute Laplacian pieces — DUAL: world frame (no passive-body-frame transform).
        J_OC_dict, p_OC_dict, _ = self._calc_manipulator_jacobians(
            q, links=self.laplacian_match_links, obj_frame=False
        )
        robot_link_keys = list(self.laplacian_match_links.keys())
        V_r = len(robot_link_keys)
        V_o = len(obj_pts_local)
        V = V_r + V_o

        # Stack Jacobians for robot points
        J_V = np.zeros((3 * V, self.nq_a))
        for i, key in enumerate(robot_link_keys):
            J_V[3 * i : 3 * (i + 1), :] = J_OC_dict[key]

        robot_pts_local = np.array([p_OC_dict[k] for k in robot_link_keys])
        vertices = np.vstack([robot_pts_local, obj_pts_local])  # (V x 3)

        L = calculate_laplacian_matrix(vertices, adj_list)  # (V x V), EXPECT SPARSE OR SMALL
        if not sp.issparse(L):
            L = sp.csr_matrix(L)

        Kron = sp.kron(L, sp.eye(3, format="csr"), format="csr")
        J_L = Kron @ J_V

        lap0 = L @ vertices
        lap0_vec = lap0.reshape(-1)  # (3V,)
        target_lap_vec = target_laplacian.reshape(-1)  # (3V,)

        w_v = (self.laplacian_weights * np.ones(V)).astype(float)  # (V,)
        sqrt_w3 = np.sqrt(np.repeat(w_v, 3))

        # Decision variables
        dqa = cp.Variable(len(self.q_a_indices), name="dqa")
        lap_var = cp.Variable(3 * V, name="laplacian")

        # Constraints list
        constraints = []

        # Linear equality
        constraints += [cp.Constant(J_L[:, self.q_a_indices]) @ dqa - lap_var == -lap0_vec]

        # Foot constraints (sticking + foot lock window Z pinning)
        apply_foot_sticking = (self.q_a_init_idx < 12) and self.activate_foot_sticking
        apply_foot_lock = (self.q_a_init_idx < 12) and self.foot_lock.enable
        if apply_foot_sticking or apply_foot_lock:
            J_WF_dict, p_WF_dict, _ = self._calc_manipulator_jacobians(q, links=self.foot_links, obj_frame=False)

            # Foot sticking: constrain XY to stay near previous frame position
            if apply_foot_sticking:
                _, p_WF_t_last_dict, _ = self._calc_manipulator_jacobians(
                    q_t_last, links=self.foot_links, obj_frame=False
                )
                left_key = right_key = None
                for key in foot_sticking:
                    if key.lower().startswith("l"):
                        left_key = key
                    elif key.lower().startswith("r"):
                        right_key = key
                if left_key is None or right_key is None:
                    raise ValueError("foot_sticking must include one left* and one right* key")

                for key, J_WF in J_WF_dict.items():
                    apply_left = ("left" in key) and foot_sticking[left_key]
                    apply_right = ("right" in key) and foot_sticking[right_key]
                    if apply_left or apply_right:
                        p_lb = p_WF_t_last_dict[key] - p_WF_dict[key] - self.foot_sticking_tolerance
                        p_ub = p_lb + 2 * self.foot_sticking_tolerance  # symmetric window

                        Jxy = J_WF[:2, self.q_a_indices]  # (2 x nq_act)
                        constraints += [
                            Jxy @ dqa >= p_lb[:2],
                            Jxy @ dqa <= p_ub[:2],
                        ]

            # Foot lock windows: pin Z to floor within configured frame ranges
            if apply_foot_lock:
                for key, J_WF in J_WF_dict.items():
                    if not self._is_foot_locked_in_window(key, frame_idx):
                        continue

                    z_anchor = self.foot_lock.z_floor
                    z_delta = z_anchor - p_WF_dict[key][2]
                    Jz = J_WF[2, self.q_a_indices]
                    constraints += [
                        Jz @ dqa >= z_delta - self.foot_lock.tolerance,
                        Jz @ dqa <= z_delta + self.foot_lock.tolerance,
                    ]

        # Non-penetration constraints
        Js, phis = self._update_jacobians_and_phis_from_q(q)
        for key, phi in phis.items():
            Ja_n_full = Js[key]
            Ja_n = Ja_n_full[self.q_a_indices]
            rhs = -phi - self.penetration_tolerance
            constraints += [Ja_n @ dqa >= rhs]

        # Self-collision constraints
        Js_sc, phis_sc = self._compute_self_collision_constraints(frame_idx)
        for key, phi in phis_sc.items():
            Ja_n_full = Js_sc[key]
            Ja_n = Ja_n_full[self.q_a_indices]
            # Enforce: new_distance >= tolerance  =>  phi + J @ dqa >= tol
            rhs = self._self_collision_tolerance - phi
            constraints += [Ja_n @ dqa >= rhs]

        # Joint limits constraints (actuated)
        if self.activate_joint_limits:
            constraints += [
                dqa >= (self.q_a_lb - q_a_n_last),
                dqa <= (self.q_a_ub - q_a_n_last),
            ]

        # Step size constraints (Lorentz cone)
        constraints += [cp.SOC(self.step_size, dqa)]

        # Objective
        obj_terms = []

        obj_terms.append(cp.sum_squares(cp.multiply(sqrt_w3, lap_var - target_lap_vec)))

        # nominal tracking for selected indices
        if (w_nominal_tracking > 0) and (q_a_nominal is not None):
            idx = np.array(self.track_nominal_indices, dtype=int)
            if idx.size > 0:
                z = dqa[idx] - (q_a_nominal[idx] - q_a_n_last[idx])
                obj_terms.append(w_nominal_tracking * cp.sum_squares(z))

        # Q_diag cost
        Qd = np.asarray(self.Q_diag, dtype=float).reshape(-1)
        obj_terms.append(cp.sum_squares(cp.multiply(np.sqrt(Qd), dqa + q_a_n_last)))

        # Smoothness cost
        dqa_smooth = q_t_last[self.q_a_indices] - q_a_n_last
        if np.isscalar(self.smooth_weight):
            obj_terms.append(self.smooth_weight * cp.sum_squares(dqa - dqa_smooth))
        else:
            Wsmooth = np.asarray(self.smooth_weight, dtype=float)
            if Wsmooth.ndim == 1:
                obj_terms.append(cp.sum_squares(cp.multiply(np.sqrt(Wsmooth), dqa - dqa_smooth)))
            else:
                # if a full matrix was supplied, fall back to quad_form
                obj_terms.append(cp.quad_form(dqa - dqa_smooth, Wsmooth))

        problem = cp.Problem(cp.Minimize(cp.sum(obj_terms)), constraints)

        # -------- Solve with Clarabel --------
        # DUAL: tighter QP (more constraints) sometimes needs more iterations.
        # Bump max_iter and add fallback retry chain.
        solver_kwargs = {"verbose": verbose, "max_iter": 400}

        def _try_solve(prob):
            try:
                prob.solve(solver=cp.CLARABEL, **solver_kwargs)
            except Exception:
                pass  # SolverError etc.; problem.status will reflect the failure
            return prob.status

        status = _try_solve(problem)
        if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            # Retry 1: drop the trust-region SOC.
            constraints_no_soc = [c for c in constraints if not isinstance(c, cp.constraints.second_order.SOC)]
            problem = cp.Problem(cp.Minimize(cp.sum(obj_terms)), constraints_no_soc)
            status = _try_solve(problem)
        if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            # Retry 2: drop all inequality constraints (non-penetration etc.).
            constraints_relaxed = [
                c for c in constraints_no_soc
                if not isinstance(c, cp.constraints.nonpos.Inequality)
            ]
            problem = cp.Problem(cp.Minimize(cp.sum(obj_terms)), constraints_relaxed)
            status = _try_solve(problem)
        if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            # Last resort: skip this SQP iter (return previous q).
            print(f"[dual_retarget] WARN: SQP iter at frame {frame_idx} failed all retries; "
                  f"holding q_a_n_last.")
            q_star = np.copy(q)
            q_star[3:7] /= np.linalg.norm(q_star[3:7]) + 1e-12
            return q_star, float("inf")

        dqa_star = dqa.value
        cost = problem.value

        q_star = np.copy(q)
        q_star[self.q_a_indices] = dqa_star + q_a_n_last
        q_star[3:7] /= np.linalg.norm(q_star[3:7]) + 1e-12

        return q_star, cost

    def _is_foot_locked_in_window(self, foot_link_key: str, frame_idx: int) -> bool:
        """Check whether a foot link is locked by configured frame windows."""
        key_lower = foot_link_key.lower()
        side = None
        if "left" in key_lower:
            side = "left"
        elif "right" in key_lower:
            side = "right"
        if side is None:
            return False

        return any(start <= frame_idx <= end for start, end in self._foot_lock_windows.get(side, ()))

    def _compute_self_collision_constraints(self, frame_idx: int):
        """Compute Jacobians and distances for self-collision body pairs.

        Assumes ``mj_forward`` has already been called with the current q
        (done by ``_update_jacobians_and_phis_from_q`` which runs first).

        Returns:
            Js: dict mapping (geom_a, geom_b) -> relative Jacobian (1 x nq)
            phis: dict mapping (geom_a, geom_b) -> signed distance
        """
        if not self._self_collision_enabled:
            return {}, {}

        # Check frame windows
        if self._self_collision_windows is not None:
            if not any(start <= frame_idx <= end for start, end in self._self_collision_windows):
                return {}, {}

        m, d = self.robot_model, self.robot_data
        threshold = float(self.collision_detection_threshold)

        Js, phis = {}, {}
        fromto = np.zeros(6, dtype=float)

        if not hasattr(self, "_geom_names"):
            raise RuntimeError(
                "[SelfCollision] _geom_names not initialized. Please run _prefilter_pairs_with_mj_collision first."
            )

        _first_iter = self._sc_last_vis_frame != frame_idx
        if _first_iter:
            self._sc_last_vis_frame = frame_idx

        for geom_a, geom_b in self._self_collision_geom_pairs:
            fromto[:] = 0.0
            dist = mujoco.mj_geomDistance(m, d, geom_a, geom_b, threshold, fromto)
            # GJK degenerate-return safeguard: at certain configurations MuJoCo
            # 3.7.0 mj_geomDistance returns exactly 0.0 when GJK fails to converge
            # on elongated mesh geoms (observed with rubber_hand_palm). The fromto
            # endpoints are still populated with candidate closest points and
            # match |dist| in non-buggy frames, so fall back to ||fromto||.
            # Empirical sweep (14720 probes spanning -5cm penetration to +40cm
            # separation) shows the bug fires only in the SEPARATION
            # regime — never observed in penetration. So treating the fallback
            # as positive is safe; we don't carry a sign-authority dict.
            if dist == 0.0:
                seg = float(np.linalg.norm(fromto[3:] - fromto[:3]))
                if seg > 1e-4:
                    dist = seg
            if dist <= threshold:
                J_rel = self._compute_jacobian_for_contact_relative(
                    m.geom(geom_a),
                    m.geom(geom_b),
                    self._geom_names[geom_a],
                    self._geom_names[geom_b],
                    fromto,
                    dist,
                )
                key = ("self", geom_a, geom_b)
                Js[key] = J_rel
                phis[key] = float(dist)

        if _first_iter and self.visualize:
            self._draw_self_collision_geoms()

        return Js, phis

    def iterate(
        self,
        q_locked: np.ndarray,
        q_n: np.ndarray,
        q_t_last: np.ndarray,
        target_laplacian: np.ndarray,
        adj_list: list[list[int]],
        obj_pts_local: np.ndarray,
        foot_sticking: tuple[bool, bool],
        w_nominal_tracking: float = 0.0,
        q_a_nominal: np.ndarray | None = None,
        init_t: bool = False,
        n_iter: int = 10,
        frame_idx: int = 0,
    ):
        """Iterate the solver for multiple iterations."""
        last_cost = np.inf
        for _ in range(n_iter):
            q_a_n_last = q_n[self.q_a_indices]
            q_n, cost = self.solve_single_iteration(
                q_locked=q_locked,
                q_a_n_last=q_a_n_last,
                q_t_last=q_t_last,
                target_laplacian=target_laplacian,
                adj_list=adj_list,
                obj_pts_local=obj_pts_local,
                foot_sticking=foot_sticking,
                q_a_nominal=q_a_nominal,
                w_nominal_tracking=w_nominal_tracking,
                init_t=init_t,
                frame_idx=frame_idx,
            )
            if np.isclose(cost, last_cost):
                break
            last_cost = cost
        return q_n, cost

    def _draw_self_collision_geoms(self):
        """Draw collision cylinders for self-collision geom pairs in viser."""
        if not hasattr(self, "server") or not self._self_collision_enabled:
            return
        m, d = self.robot_model, self.robot_data
        seen_geoms: set[int] = set()
        colors = [(255, 80, 80), (80, 80, 255)]  # red for first body, blue for second
        for geom_a, geom_b in self._self_collision_geom_pairs:
            for idx, gid in enumerate([geom_a, geom_b]):
                if gid in seen_geoms:
                    continue
                seen_geoms.add(gid)
                gtype = int(m.geom_type[gid])
                if gtype not in (3, 5):  # 3 = capsule, 5 = cylinder
                    continue
                radius = float(m.geom_size[gid][0])
                half_len = float(m.geom_size[gid][1])
                cyl = trimesh.creation.capsule(radius=radius, height=2 * half_len, count=[16, 16])
                # World transform from MuJoCo data
                pos = d.geom_xpos[gid]
                rot_mat = d.geom_xmat[gid].reshape(3, 3)
                transform = np.eye(4)
                transform[:3, :3] = rot_mat
                transform[:3, 3] = pos
                cyl.apply_transform(transform)
                body_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gid]) or ""
                self.server.scene.add_mesh_simple(
                    f"/world/sc_geom/{body_name}_g{gid}",
                    vertices=cyl.vertices.astype(np.float32),
                    faces=cyl.faces.astype(np.int32),
                    color=colors[idx % 2],
                    opacity=0.35,
                )

    def draw_q(self, q: np.ndarray):
        """Draw a single robot configuration."""
        # Update robot joint configurations
        robot_joint_positions = q[7 : 7 + self.task_constants.ROBOT_DOF]
        self.viser_robot.update_cfg(robot_joint_positions)

        # Update robot base pose using set_transform
        robot_quat = q[3:7]  # Base orientation
        robot_pos = q[:3]  # Base position

        # Update robot base frame
        self.robot_base.position = robot_pos
        self.robot_base.wxyz = robot_quat  # Assuming quaternion is in wxyz order

        # Update object pose if it exists
        if hasattr(self, "viser_object") and self.viser_object is not None:
            if self.has_dynamic_object:
                object_quat = q[-4:]
                object_pos = q[-7:-4]
            else:
                object_quat = np.asarray([1, 0, 0, 0])
                object_pos = np.zeros(3)

            # Update object base frame
            self.object_base.position = object_pos
            self.object_base.wxyz = object_quat  # Assuming quaternion is in wxyz order

    def draw_keypoints(self, p, name="keypoint", rgba=(0, 0, 1, 1)):
        """Draw keypoints in visualization."""
        if not hasattr(self, "server"):
            return None

        # Create a sphere mesh using trimesh
        sphere = trimesh.primitives.Sphere(radius=0.02)
        vertices = sphere.vertices
        faces = sphere.faces

        color = tuple(int(c * 255) for c in rgba[:3])
        opacity = float(rgba[3])

        kpts_handle_list = []

        # Draw keypoints
        if len(p.shape) == 1:
            # Single point
            kpts_handle = self.server.scene.add_mesh_simple(
                f"/{name}",
                vertices=vertices,
                faces=faces,
                position=p,
                color=color,
                opacity=opacity,
            )
            kpts_handle_list.append(kpts_handle)
        elif len(p.shape) == 2:
            # Multiple points
            kpts_handle = self.server.scene.add_batched_meshes_simple(
                f"/{name}",
                vertices=vertices,
                faces=faces,
                batched_positions=p,
                batched_wxyzs=np.tile(np.array([1, 0, 0, 0]), (p.shape[0], 1)),
                batched_colors=color,
                opacity=opacity,
            )
            kpts_handle_list.append(kpts_handle)

        return kpts_handle_list

    def visualize_motion(
        self,
        human_joint_motions,
        obj_pts_demo,
        obj_pts,
        retargeted_motions,
        tetrahedra,
        dt=1 / 30,
        visualize_tetrahedra=False,
    ):
        for i in range(len(human_joint_motions)):
            object_pts_demo = obj_pts_demo[i]
            object_pts = obj_pts[i]
            self.draw_keypoints(human_joint_motions[i, self.smplh_mapped_joint_indices], name="human")
            self.draw_keypoints(object_pts_demo, name="object_demo", rgba=(1, 0, 0, 1))
            self.draw_keypoints(object_pts, name="object", rgba=(0, 1, 0, 1))
            self.draw_q(retargeted_motions[i])
            robot_link_positions = self._get_robot_link_positions(
                retargeted_motions[i], self.laplacian_match_links.values()
            )
            self.draw_keypoints(robot_link_positions, name="robot", rgba=(0, 1, 0, 1))
            input()
            if visualize_tetrahedra:
                self.visualize_tetrahedra(
                    np.vstack(
                        [
                            human_joint_motions[i, self.smplh_mapped_joint_indices],
                            object_pts_demo,
                        ]
                    ),
                    tetrahedra[i],
                    name="human_tetrahedra",
                )
                self.visualize_tetrahedra(
                    np.vstack([robot_link_positions, object_pts]),
                    tetrahedra[i],
                    name="robot_tetrahedra",
                    rgba=(0, 1, 1, 1),
                )
            else:
                time.sleep(dt)

    def visualize_tetrahedra(self, vertices, tetrahedra, name="tetrahedra", color=(0, 0, 0, 1)):
        # Convert color to 0-255 range
        color_255 = np.array(color[:3]) * 255

        # Prepare points and colors for all edges
        points = []
        colors = []

        for tet in tetrahedra:
            for i in range(4):
                for j in range(i + 1, 4):
                    u, v = tet[i], tet[j]
                    points.extend([vertices[u], vertices[v]])
                    colors.extend([color_255, color_255])

        # Convert to numpy arrays
        points = np.array(points)
        colors = np.array(colors)

        # Add line segments for all edges at once
        self.server.scene.add_line_segments(
            f"/{name}",
            points=points,
            colors=colors,
            line_width=0.01,
        )

    def _compute_jacobian_for_contact_relative(self, geom1, geom2, geom1_name, geom2_name, fromto, dist):
        # Get closest points from fromto buffer
        pos1 = fromto[:3]  # closest point on geom1
        pos2 = fromto[3:]  # closest point on geom2

        v = pos1 - pos2
        norm_v = np.linalg.norm(v)

        if norm_v > 1e-12:
            nhat_BA_W = np.sign(dist) * (v / norm_v)
        # Degenerate: points coincide. Heuristics fallback.
        # If one side is a plane/ground, use its known normal.
        elif "ground" in geom2_name.lower():
            nhat_BA_W = np.array([0.0, 0.0, 1.0]) * (1.0 if dist >= 0 else -1.0)
        elif "ground" in geom1_name.lower():
            nhat_BA_W = np.array([0.0, 0.0, -1.0]) * (1.0 if dist >= 0 else -1.0)
        else:
            nhat_BA_W = np.array([0.0, 0.0, 0.0])

        J_bodyA = self._calc_contact_jacobian_from_point(geom1.bodyid, pos1, input_world=True)
        J_bodyB = self._calc_contact_jacobian_from_point(geom2.bodyid, pos2, input_world=True)

        # Compute relative Jacobian
        Jc = J_bodyA - J_bodyB

        return nhat_BA_W @ Jc

    def _prefilter_pairs_with_mj_collision(self, threshold: float):
        m, d = self.robot_model, self.robot_data
        ngeom = m.ngeom

        self._geom_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(ngeom)]

        if not hasattr(self, "_saved_margins"):
            self._saved_margins = np.empty_like(m.geom_margin)
        self._saved_margins[:] = m.geom_margin

        m.geom_margin[:] = threshold

        # Run collision. This runs broad→narrow and fills d.contact.
        mujoco.mj_collision(m, d)

        # Collect unique candidate pairs that involve at least one masked geom
        candidates = set()
        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 < 0 or g2 < 0:
                continue
            candidates.add((min(g1, g2), max(g1, g2)))

        # Restore margins to keep physics untouched
        m.geom_margin[:] = self._saved_margins

        return candidates

    def _update_jacobians_and_phis_from_q(self, q: np.ndarray):
        self.robot_data.qpos[:] = q

        mujoco.mj_forward(self.robot_model, self.robot_data)  # kinematics & AABBs valid

        m, d = self.robot_model, self.robot_data
        threshold = float(self.collision_detection_threshold)

        # 1) Fast prefilter via mj_collision with temporary margins
        candidates = self._prefilter_pairs_with_mj_collision(threshold)

        Js, phis = {}, {}
        fromto = np.zeros(6, dtype=float)

        # 2) Precise distance only on candidates (early-exit at threshold)
        contype, conaff = m.geom_contype, m.geom_conaffinity

        # Look up body name for each geom (cached on first call)
        if not hasattr(self, "_geom_body_names"):
            self._geom_body_names = [
                mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
                for g in range(m.ngeom)
            ]
        body_names = self._geom_body_names

        def masks_ok(g1, g2):
            """Dual-mode prefix-aware filter:
            * keep cross-robot (active <-> r2_*) — these are the real contacts we want
            * keep feet <-> ground (foot sticking)
            * drop active <-> active and r2_* <-> r2_* (handled by self-coll path)
            * drop ground <-> ground or non-collidable
            """
            if contype[g1] == 0 and conaff[g1] == 0:
                return False
            if contype[g2] == 0 and conaff[g2] == 0:
                return False
            n1, n2 = self._geom_names[g1], self._geom_names[g2]
            b1, b2 = body_names[g1], body_names[g2]
            is_g1_passive = b1.startswith(self.PASSIVE_PREFIX)
            is_g2_passive = b2.startswith(self.PASSIVE_PREFIX)
            is_g1_ground = "ground" in n1 or "floor" in n1
            is_g2_ground = "ground" in n2 or "floor" in n2
            # Cross-robot: one passive, one active (= not passive, not ground)
            if (is_g1_passive and not is_g2_passive and not is_g2_ground) or \
               (is_g2_passive and not is_g1_passive and not is_g1_ground):
                return True
            # Feet-ground: one ground, one robot link (active or passive)
            if (is_g1_ground and not is_g2_ground) or (is_g2_ground and not is_g1_ground):
                return True
            return False

        for g1, g2 in candidates:
            # Optional: keep your own filters here (e.g., skip object-ground, only keep interaction with object/ground)
            if not masks_ok(g1, g2):
                continue

            fromto[:] = 0.0
            dist = mujoco.mj_geomDistance(m, d, g1, g2, threshold, fromto)
            # GJK degenerate-return safeguard — see _compute_self_collision_constraints
            # for the same fix and rationale (MuJoCo 3.7.0 mj_geomDistance returns
            # exactly 0 when GJK fails to converge on certain elongated meshes).
            if dist == 0.0:
                seg = float(np.linalg.norm(fromto[3:] - fromto[:3]))
                if seg > 1e-4:
                    dist = seg
            if dist <= threshold:
                J_rel = self._compute_jacobian_for_contact_relative(
                    m.geom(g1), m.geom(g2), self._geom_names[g1], self._geom_names[g2], fromto, dist
                )
                Js[(g1, g2)] = J_rel
                phis[(g1, g2)] = float(dist)

                # For debug
                # self.draw_mesh_pair_with_contact(self.robot_model, self.robot_data, g1, g2,   \
                #     self._geom_names[g1], self._geom_names[g2], fromto=fromto)

        return Js, phis

    def _world_to_body_frame(self, p_w: np.ndarray, body_idx: int) -> np.ndarray:
        """Transform point from world frame to body frame."""
        p_w = np.asarray(p_w).reshape(3)
        body_pos = self.robot_data.xpos[body_idx].reshape(3)
        body_mat = self.robot_data.xmat[body_idx].reshape(3, 3)
        return body_mat.T @ (p_w - body_pos)

    def _get_geometry_name(self, geom_id: int) -> str:
        """Get geometry name from ID."""
        return mujoco.mj_id2name(self.robot_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)

    def _build_transform_qdot_to_qvel_fast(self, use_world_omega=True):
        """
        Return T(q) (nv x nq) such that v = T(q) @ qdot.
        - Free root: qpos=[x,y,z, qw,qx,qy,qz], qvel=[vx,vy,vz, ωx,ωy,ωz]
        where ω and v are WORLD-expressed in MuJoCo.
        - 23 hinge joints: v = qdot.

        If use_world_omega=False, uses BODY-omega mapping (for debugging).
        """
        nq, nv = self.robot_model.nq, self.robot_model.nv
        T = np.zeros((nv, nq), dtype=float)

        # ---- root free joint (assumed joint 0) ----
        j0 = 0
        assert self.robot_model.jnt_type[j0] == mujoco.mjtJoint.mjJNT_FREE
        qadr = self.robot_model.jnt_qposadr[j0]  # 0
        dadr = self.robot_model.jnt_dofadr[j0]  # 0

        # Linear block: v_lin = xyz_dot
        T[dadr : dadr + 3, qadr : qadr + 3] = np.eye(3)

        # Angular block: ω_* = 2 * E_*(q) * quat_dot
        w, x, y, z = self.robot_data.qpos[qadr + 3 : qadr + 7]

        def get_e_world(qw, qx, qy, qz):
            return np.array(
                [
                    [-qx, qw, qz, -qy],
                    [-qy, -qz, qw, qx],
                    [-qz, qy, -qx, qw],
                ]
            )

        def get_e_body(qw, qx, qy, qz):
            return np.array(
                [
                    [-qx, qw, -qz, qy],
                    [-qy, qz, qw, -qx],
                    [-qz, -qy, qx, qw],
                ]
            )

        E_fn = get_e_world if use_world_omega else get_e_body

        # ---- FREE joint #1 (human/root): use model addresses, but this should be the first joint ----
        j_free1 = 0
        assert self.robot_model.jnt_type[j_free1] == mujoco.mjtJoint.mjJNT_FREE
        qadr1 = int(self.robot_model.jnt_qposadr[j_free1])  # expect 0
        dadr1 = int(self.robot_model.jnt_dofadr[j_free1])  # start of its 6 qvel dofs

        qw, qx, qy, qz = self.robot_data.qpos[qadr1 + 3 : qadr1 + 7]
        E1 = 2.0 * E_fn(qw, qx, qy, qz)
        # linear-first: v_W = rdot, ω_W = 2E(q) * quat_dot
        T[dadr1 + 0 : dadr1 + 3, qadr1 + 0 : qadr1 + 3] = np.eye(3)  # v block
        T[dadr1 + 3 : dadr1 + 6, qadr1 + 3 : qadr1 + 7] = E1  # ω block

        if self.has_dynamic_object:
            # ---- FREE joint #2 (object): assume it's the last FREE joint; fill its 6x7 block ----
            # Find it by type (safer than hardcoding tail indices)
            free_joints = [
                j for j in range(self.robot_model.njnt) if self.robot_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
            ]
            assert len(free_joints) >= 2, "Expected two FREE joints (human + object)."
            j_free2 = free_joints[1]  # second FREE joint
            qadr2 = int(self.robot_model.jnt_qposadr[j_free2])  # expect nq-7
            dadr2 = int(self.robot_model.jnt_dofadr[j_free2])  # its 6 qvel dofs (often at nv-6)

            qw, qx, qy, qz = self.robot_data.qpos[qadr2 + 3 : qadr2 + 7]
            E2 = 2.0 * E_fn(qw, qx, qy, qz)
            T[dadr2 + 0 : dadr2 + 3, qadr2 + 0 : qadr2 + 3] = np.eye(3)  # v block
            T[dadr2 + 3 : dadr2 + 6, qadr2 + 3 : qadr2 + 7] = E2  # ω block

        # ---- remaining hinge/slide joints: v = qdot ----
        for j in range(1, self.robot_model.njnt):
            jt = self.robot_model.jnt_type[j]
            if jt in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                qa = self.robot_model.jnt_qposadr[j]
                da = self.robot_model.jnt_dofadr[j]
                T[da, qa] = 1.0
            elif jt == mujoco.mjtJoint.mjJNT_BALL:
                raise NotImplementedError("BALL joint block not implemented.")

        return T

    def _calc_contact_jacobian_from_point(self, body_idx: int, p_body: np.ndarray, input_world=False):
        """
        Translational Jacobian J(q) (3 x nq) such that
        v_point_world = J(q) @ qdot.

        Fast analytic version: J_qdot = J_v @ T(q)
        """

        p_body = np.asarray(p_body, dtype=float).reshape(3)

        # 1) Make sure kinematics are current once
        mujoco.mj_forward(self.robot_model, self.robot_data)

        # 2) World point (3,1) for mj_jac
        R_WB = self.robot_data.xmat[body_idx].reshape(3, 3)
        p_WB = self.robot_data.xpos[body_idx]

        if input_world:
            p_W = p_body.astype(np.float64).reshape(3, 1)
        else:
            p_W = (p_WB + R_WB @ p_body).astype(np.float64).reshape(3, 1)

        # 3) J_v: translational Jacobian wrt generalized velocities (3 x nv)
        Jp = np.zeros((3, self.robot_model.nv), dtype=np.float64, order="C")
        Jr = np.zeros((3, self.robot_model.nv), dtype=np.float64, order="C")
        mujoco.mj_jac(self.robot_model, self.robot_data, Jp, Jr, p_W, int(body_idx))  # Jp = J_v

        T = self._build_transform_qdot_to_qvel_fast()

        return Jp @ T

    def _calc_manipulator_jacobians(
        self,
        q: np.ndarray,
        links: dict[str, str],
        obj_frame: bool = False,
        point_offsets: np.ndarray | None = None,
    ):
        """Compute position-based Jacobians using MuJoCo."""
        J_XC_dict = {}
        p_XC_dict = {}

        if obj_frame:
            if self.has_dynamic_object:
                obj_quat = q[-4:]
                obj_pos = q[-7:-4]
                obj_rot = Rotation.from_quat([obj_quat[1], obj_quat[2], obj_quat[3], obj_quat[0]]).as_matrix()
                obj_rot_inv = obj_rot.T
            else:
                obj_rot = Rotation.from_quat([0, 0, 0, 1]).as_matrix()
                obj_rot_inv = obj_rot.T
                obj_pos = np.zeros(3)

        q_mujoco = q.copy()
        self.robot_data.qpos[:] = q_mujoco

        mujoco.mj_forward(self.robot_model, self.robot_data)

        for name, link_name in links.items():
            body_id = mujoco.mj_name2id(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, link_name)

            if point_offsets is not None:
                pC_B = point_offsets
            else:
                pC_B = np.zeros(3)

            J = self._calc_contact_jacobian_from_point(body_id, pC_B)
            pos_world = self.robot_data.xpos[body_id]

            if obj_frame:
                p_XC = obj_rot_inv @ (pos_world - obj_pos)
                J_XC = obj_rot_inv @ J
            else:
                p_XC = pos_world
                J_XC = J

            # Store reduced Jacobian and position with hard copies to avoid aliasing
            J_XC_dict[name] = np.array(J_XC[:, self.q_a_indices], dtype=float, copy=True)  # FIX (copy)
            p_XC_dict[name] = np.array(p_XC, dtype=float, copy=True)

        P_WO = {"position": obj_pos, "rotation": obj_rot} if obj_frame else None

        return J_XC_dict, p_XC_dict, P_WO

    def _get_robot_link_positions(self, q, link_names):
        """Get robot link positions for given configuration using Mujoco."""
        mujoco_q = q.copy()

        # Set the configuration
        if mujoco_q.shape != self.robot_data.qpos.shape:
            self.robot_data.qpos = mujoco_q[:-7]  # Exclude object information from q
        else:
            self.robot_data.qpos = mujoco_q
        # Forward kinematics to update all positions
        mujoco.mj_forward(self.robot_model, self.robot_data)

        robot_link_positions = []

        for link_name in link_names:
            # Get body ID from name
            body_id = mujoco.mj_name2id(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, link_name)
            if body_id == -1:
                raise ValueError(f"Body {link_name} not found in Mujoco model")

            # Get position in world frame
            # xpos gives us the position of the body's center of mass in world coordinates
            pos = self.robot_data.xpos[body_id].copy()
            robot_link_positions.append(pos)

        return np.array(robot_link_positions)
