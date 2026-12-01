# Retargeting

LAC trains on human motion retargeted to the robot: OMOMO (one person carrying or moving an
object) and Inter-X (two people interacting). Retargeting uses
[holosoma](https://github.com/amazon-far/holosoma) (interaction-mesh retargeting) with the
additions in this directory:

* `patches/holosoma.patch`: small changes to holosoma itself, against commit
  [`8ea9f68`](https://github.com/amazon-far/holosoma/commit/8ea9f683030a22e1e3a6335ec14be2065f3c8aef):
  the 23-DoF G1 as a robot type, its joint mappings for SMPL-H and SMPL-X data, a per-frame log
  of robot-object contacts in the results, scene variants (convex-decomposed objects), and a
  guard for a degenerate MuJoCo distance query.
* `lac_retarget/`: the 23-DoF robot model, object scenes, the two-robot retargeter for
  Inter-X, and batch drivers.

The results feed the contact-library construction in [`contact_library/`](../contact_library).

## Install

```bash
# in the directory that contains lac-code
git clone https://github.com/amazon-far/holosoma.git
cd holosoma && git checkout 8ea9f683030a22e1e3a6335ec14be2065f3c8aef
git apply ../lac-code/retarget/patches/holosoma.patch
cd ..

conda env create -f lac-code/retarget/environment.yml
conda activate lac_retarget
pip install -e holosoma/src/holosoma_retargeting
pip install -e lac-code/robots -e lac-code/retarget -e lac-code/contact_library
```

## Data

The datasets are not redistributed; download them from their authors under their licenses.

| Data | Where | Used files |
|---|---|---|
| OMOMO, processed by InterMimic | link in holosoma's [retargeting README](https://github.com/amazon-far/holosoma/tree/8ea9f683030a22e1e3a6335ec14be2065f3c8aef/src/holosoma_retargeting/holosoma_retargeting) ("Data Preparation / OMOMO") | `OMOMO_new/*.pt` (motion clips) |
| OMOMO, original release | [OMOMO](https://github.com/lijiaman/omomo_release) | `data/captured_objects/*.obj`, `data/train_diffusion_manip_seq_joints24.p`, `data/test_diffusion_manip_seq_joints24.p` (object meshes and their scale) |
| Inter-X | [Inter-X](https://github.com/liangxuy/Inter-X) | `motions.zip`, `splits/` |
| SMPL-X model | [SMPL-X](https://smpl-x.is.tue.mpg.de) | `SMPLX_NEUTRAL.npz` |

The processed OMOMO clips are one file (0.9 GB) on Google Drive; without a browser:

```bash
pip install gdown
gdown 141YoPOd2DlJ4jhU2cpZO5VU5GzV_lm5j -O OMOMO_new.zip && python -m zipfile -e OMOMO_new.zip .
```

## Run

The robot is chosen with `--robot` (`g1_23dof`, `g1_29dof`) or `LAC_ROBOT`. Paths below use
`$LAC_DATA`, the root of your generated data (`export LAC_DATA=/path/to/generated/data`). To try a
few clips first, name them with `--clips` in step 2 and use `--limit 10` in step 3.

**1. Models.** Writes the robot model, the two-robot scene and the 13 OMOMO objects into
holosoma's `models/` directory (object meshes scaled and centred, convex-decomposed with CoACD):

```bash
python -m lac_retarget.models.build --robot g1_23dof --omomo_raw /path/to/omomo/data
```

The convex decomposition runs single-threaded (6 to 15 minutes for the 13 objects), because
CoACD's result depends on the number of threads. For `g1_29dof`, holosoma's own 29-DoF model is
used as it is; the step writes the two-robot scene and the objects and their scenes, derived from
holosoma's `g1_29dof.xml` and `g1_29dof_w_largebox.xml`.

**2. OMOMO** (one result per clip, `<clip>_original.npz`):

```bash
python -m lac_retarget.omomo --robot g1_23dof --data_dir /path/to/OMOMO_new \
    --out $LAC_DATA/g1_23dof/retarget/omomo --workers 8
```

**3. Inter-X** (one directory per clip with `dual_retarget.npz`). Each person is retargeted
alone first; then person 1 is retargeted again with robot 2 as the interaction partner:

```bash
python -m lac_retarget.interx batch --robot g1_23dof \
    --motions_zip /path/to/motions.zip --splits /path/to/splits --smplx_dir /path/to/smplx \
    --out $LAC_DATA/g1_23dof/retarget/interx --workers 8
```

Both drivers skip clips that already have a result, so they can be restarted. Workers run
single-threaded. For the 23-DoF robot a clip takes about one minute per worker for OMOMO and 1–2
minutes for Inter-X (where the two single-person retargets of a clip run in parallel), for the
29-DoF robot about 2 and 4–7 minutes; each worker needs about 1 GB (Inter-X: 2.5 GB).

**4. Contact libraries:** see [`contact_library/`](../contact_library).

## What differs from plain holosoma

* **23-DoF G1.** `lac_retarget.models.robot` converts Unitree's 23-DoF MJCF the way holosoma
  converted its 29-DoF model (anonymous free joint, named foot spheres, a named ground plane,
  duplicate collision geoms removed). The hand mesh, which on this model spans forearm, wrist
  and palm, is split at the wrist into two collision meshes, because its convex hull would
  bridge the wrist.
* **Wrist keypoints at the palm.** On the 23-DoF G1 the hand body's origin is at the wrist; the
  human wrist is tracked 12.55 cm further along the forearm, where holosoma's 29-DoF model has
  its hand body (`robot.retarget_keypoint_offsets`; empty for the 29-DoF G1).
* **Objects.** Object meshes are convex-decomposed (CoACD) so that contacts lie on the object's
  surface rather than on its convex hull (e.g. inside a chair).
* **Two robots.** For Inter-X both persons are retargeted to robots; contacts between the
  robots are logged per frame.
