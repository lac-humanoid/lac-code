# Unitree G1 description (subset)

URDF and MJCF models of the Unitree G1 used by LAC for training (URDF) and for contact-library
construction and data generation (MJCF), with the meshes they reference.

Source: `robots/g1_description` of [unitree_ros](https://github.com/unitreerobotics/unitree_ros)
(commit `29cc27f`), © Unitree Robotics, BSD 3-Clause — see [LICENSE](LICENSE).

| File | Robot | Changes |
|---|---|---|
| `g1_23dof_rev_1_0.urdf` | `g1_23dof` | none |
| `g1_23dof_rev_1_0.xml` | `g1_23dof` | collision enabled (`contype`/`conaffinity` 0 → 1) on seven mesh geoms: pelvis (2), torso, logo and head (3), left and right hand (2). The data-generation solver uses them for self-collision checks. |
| `g1_29dof_rev_1_0.urdf` | `g1_29dof` | none |
| `g1_29dof_rev_1_0.xml` | `g1_29dof` | collision enabled (`contype`/`conaffinity` 0 → 1) on three mesh geoms: pelvis (1), left and right rubber hand (2). The other meshes in the self-collision groups (pelvis contour, torso, head, upper arms, wrist links) already have collision geoms in the original. |

`meshes/` contains only the 38 meshes referenced by these four files.
