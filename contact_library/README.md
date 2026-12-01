# Contact libraries

A contact library lists frames of retargeted human motion in which an upper-body link of the
robot touches an object (OMOMO) or the other person (InterX). Data generation samples entries
from it: the entry's waist and arm pose becomes the reference pose, and its contact points and
normals become the application points and directions of the sampled forces and couples.

`lac_contact` builds the libraries from the retargeting results of [`retarget/`](../retarget)
in one step:

1. **Extract** every frame with contacts on the robot's force points
   (`robot.force_points`). When a link has several contacts in a frame, the deepest one is
   kept. Points and normals are expressed in the link frame of the data-generation model
   (`robots/models/`); normals point into the link. See below for the 29-DoF G1, whose
   retargeting model places some links differently.
2. **Check clips** before extraction and drop clips where retargeting failed or the source
   motion is corrupt: IK cost, joint-angle jumps between frames, joints held at their limits
   (several at once, or an elbow or shoulder-yaw joint at all), robot far from the object,
   implausible source skeleton (`lac_contact/health.py`). For InterX, each robot is checked
   on its own. For robots with `clip_check_reject_out_of_limits` (the 29-DoF G1), a clip in
   which a joint leaves the model's joint range in any frame is also dropped: the two-robot
   retargeter relaxes its constraints when a frame is infeasible.
3. **Prescreen** each entry for self-collision of its reference pose (default standing legs
   plus the entry's upper body). Data generation rejects solutions that penetrate the robot
   itself by more than 2 cm, so these entries could never produce data.
4. **Select** the entries of each library by class, with a frame stride
   (`lac_contact/select.py`):

   | class | contact |
   |---|---|
   | `single_hand` | one hand only (29-DoF G1: one point of a hand region, see below) |
   | `single_other` | one other link only (elbow, shoulder links, torso) |
   | `left_right` | one link on each arm, torso not involved |

   Other entries (three or more links, two on the same side, torso with an arm) are not
   used. The stride keeps every N-th frame within each run of consecutive contact frames.

The default configuration ([`configs/default.toml`](configs/default.toml)) builds

| library | classes (frame stride) | used for |
|---|---|---|
| `force` | `single_hand` (5), `single_other` (1), `left_right` (5) | force augmentation |
| `couple` | `single_hand` (1), `left_right` (1), minus the entries of `force`, only links that accept couples (`robot.couple_slots`) | couple augmentation |

## Install

`lac_contact` needs numpy, mujoco and trimesh; it runs in the retargeting environment
(the retargeting results contain object arrays written with numpy 2):

```bash
pip install -e robots/ -e contact_library/
```

For the 29-DoF G1, `lac_retarget` (`retarget/`, installed with the retargeting environment)
must also be importable: the build reads holosoma's robot model (see "Link frames" below).

## Build

```bash
python -m lac_contact.build --robot g1_23dof \
    --omomo  $LAC_DATA/g1_23dof/retarget/omomo \
    --interx $LAC_DATA/g1_23dof/retarget/interx \
    --out    $LAC_DATA/g1_23dof/contact_library \
    --workers 8
```

Either input can be left out. With `LAC_DATA` set, the inputs and the output default to the
paths above. Extraction takes 1–2.5 s per clip per worker (the full OMOMO and Inter-X sets,
3,878 and 11,388 clips, took 41 min and 2.5 h on 3 workers); the prescreen checks about a
thousand entries per second per worker. Peak memory was 4.5 GB. For the 29-DoF G1 the two
sets (3,385 and 11,388 clips) took 5 and 20 min on 8 workers including the prescreen, with a
peak of 10.7 GB. `--steps extract,prescreen,select` runs a subset and reuses the files of the
other steps, e.g. `--steps select --config my.toml` to try another composition.
`--limit 20` processes the first 20 clips of each source (smoke test).

Output, per source (`omomo`, `interx`):

| file | content |
|---|---|
| `<source>_all.npz` | all entries |
| `<source>_clips.tsv` | every clip: passed the checks or not, and why; number of entries |
| `<source>_prescreen.npz` | per entry: self-collision failure, distance, geom pair |
| `<source>_force.npz`, `<source>_couple.npz` | the selected libraries |
| `build_info.json` | configuration, counts, package versions |

The fields of a library file are described in its `format_readme` entry
(`python -c "import numpy as np; print(np.load('omomo_force.npz')['format_readme'])"`).

## Waist reference (29-DoF G1)

With a three-joint waist, retargeting divides the torso tilt between pelvis and waist in no
fixed way, while data generation keeps the pelvis upright. For robots with
`waist_reference_from_torso`, the waist entries of `upper_pose` are therefore the angles that
put the torso, on an upright pelvis with the same heading, in its retargeted orientation:
`Rz(yaw') Rx(roll') Ry(pitch') = Rz(h)^T R_pelvis Rz(yaw) Rx(roll) Ry(pitch)`, with the heading
`h` taken from the pelvis lateral axis, clipped to `robot.waist_reference_range`. `qpos_full`
keeps the retargeted joint angles.

## Link frames (29-DoF G1)

Retargeting uses holosoma's model of the 29-DoF G1; data generation uses Unitree's
`g1_29dof_rev_1_0`. The two have the same joints, but place the waist roll and pitch joints and
the torso frame at different heights, so with the waist bent their upper-body links are up to
about a centimetre apart. For robots with `contact_frames_from_retarget_model`, contacts are
therefore put into link frames with the forward kinematics of the retargeting model, on which
they were computed, and shifted by `robot.retarget_link_offsets` into the link frames of the
data-generation model (for the 29-DoF G1: the torso frame, 10 mm; the arm links coincide). The
retargeting model is found through the installed holosoma package (`retarget/`); pass
`--retarget_model <robot MJCF>` to use another file.

## Hand regions (29-DoF G1)

The 23-DoF G1's hand is one link from the wrist roll joint on; on the 29-DoF G1 that part is
the wrist roll, wrist pitch and hand (wrist yaw) links. To give both robots libraries of the
same make-up, these three force points of each arm form a hand region
(`robot.hand_regions`): within a region only the deepest contact of a frame is kept, as within
one link, and an entry whose one loaded point is in a region counts as `single_hand`. The force
still acts on the link that was touched. Couples act on the hand link only
(`robot.couple_slots`), so the couple library takes the entries whose points are hands.

## Other robots

The robot specification provides the force-point links, the joints used by the clip checks,
the self-collision geom groups (`self_collision_groups`) and the bodies of the retargeting
model attached to force-point links (`retarget_body_aliases`, e.g. a hand body below the
wrist link). The build stops with a message if one of them is not recorded for the robot.
