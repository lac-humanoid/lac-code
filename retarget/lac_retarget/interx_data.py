"""InterX data: one clip out of the motions archive, and SMPL-X body joints for retargeting.

InterX stores each clip as ``motions/<clip>/P1.npz`` and ``P2.npz`` (one per person) inside
``motions.zip``: SMPL-X axis-angle poses (body, hands, root), translation and shape, at
120 fps, Y up. ``convert_one`` runs SMPL-X forward kinematics with the neutral model (as
holosoma does for SMPL-X data), keeps the 22 body joints, downsamples to 30 fps and rotates
to Z up (a proper rotation, R_x(+90 deg): holosoma's ``transform_y_up_to_z_up`` is a
reflection and would mirror the bodies). Output: ``global_joint_positions`` (T, 22, 3) and
``height`` (T-pose vertex height), the input format of holosoma's ``robot_retarget.py``
for ``--data-format smplx``.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import smplx
import torch


def extract_clip(motions_zip: Path, clip_id: str, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p1_member = f"motions/{clip_id}/P1.npz"
    p2_member = f"motions/{clip_id}/P2.npz"
    with zipfile.ZipFile(motions_zip, "r") as zf:
        names = set(zf.namelist())
        for member in (p1_member, p2_member):
            if member not in names:
                raise FileNotFoundError(f"{member} not in {motions_zip}")
            zf.extract(member, out_dir)
    p1 = out_dir / p1_member
    p2 = out_dir / p2_member
    print(f"[unzip_clip] {clip_id}  P1={p1}  P2={p2}")
    return p1, p2


def load_neutral_smplx(model_dir: str, num_betas: int = 10) -> smplx.SMPLX:
    """Load SMPL-X NEUTRAL with use_pca=False so we can pass full 45-dim hand poses."""
    return smplx.SMPLX(
        model_path=f"{model_dir}/SMPLX_NEUTRAL.npz",
        gender="neutral",
        num_betas=num_betas,
        use_pca=False,
        flat_hand_mean=True,
        ext="npz",
    )


def compute_height_neutral(model: smplx.SMPLX, betas10: torch.Tensor) -> float:
    """T-pose vertex height = max_y - min_y. Mirrors holosoma compute_height()."""
    with torch.no_grad():
        out = model(
            global_orient=torch.zeros(1, 3),
            body_pose=torch.zeros(1, 21 * 3),
            left_hand_pose=torch.zeros(1, 15 * 3),
            right_hand_pose=torch.zeros(1, 15 * 3),
            jaw_pose=torch.zeros(1, 3),
            leye_pose=torch.zeros(1, 3),
            reye_pose=torch.zeros(1, 3),
            expression=torch.zeros(1, model.num_expression_coeffs),
            betas=betas10,
            transl=torch.zeros(1, 3),
        )
    verts = out.vertices.squeeze(0).cpu().numpy()  # (10475, 3)
    return float(verts[:, 1].max() - verts[:, 1].min())


def convert_one(
    in_npz: Path,
    out_npz: Path,
    model: smplx.SMPLX,
    src_fps: int = 120,
    dst_fps: int = 30,
    batch_size: int = 64,
) -> None:
    if src_fps % dst_fps != 0:
        raise ValueError(f"src_fps {src_fps} not divisible by dst_fps {dst_fps}")
    step = src_fps // dst_fps

    raw = np.load(in_npz)
    pose_body = raw["pose_body"][::step].reshape(-1, 21 * 3).astype(np.float32)      # (T, 63)
    pose_lhand = raw["pose_lhand"][::step].reshape(-1, 15 * 3).astype(np.float32)    # (T, 45)
    pose_rhand = raw["pose_rhand"][::step].reshape(-1, 15 * 3).astype(np.float32)    # (T, 45)
    root_orient = raw["root_orient"][::step].astype(np.float32)                      # (T, 3)
    trans = raw["trans"][::step].astype(np.float32)                                  # (T, 3)
    betas10 = raw["betas"].reshape(-1).astype(np.float32)[:10]                       # (10,)
    gender_raw = str(raw["gender"])
    T = pose_body.shape[0]

    betas_t = torch.from_numpy(betas10)[None]  # (1, 10)
    body_t = torch.from_numpy(pose_body)
    lh_t = torch.from_numpy(pose_lhand)
    rh_t = torch.from_numpy(pose_rhand)
    root_t = torch.from_numpy(root_orient)
    trans_t = torch.from_numpy(trans)

    body_joints_all = np.zeros((T, 22, 3), dtype=np.float32)

    # Mini-batch through the FK to avoid blowing GPU/CPU memory on long clips.
    with torch.no_grad():
        for s in range(0, T, batch_size):
            e = min(s + batch_size, T)
            bs = e - s
            out = model(
                global_orient=root_t[s:e],
                body_pose=body_t[s:e],
                left_hand_pose=lh_t[s:e],
                right_hand_pose=rh_t[s:e],
                # Pass face/eye joints explicitly as zeros at this batch size — the
                # model's defaults use batch_size=1 which would mismatch our bs>1.
                jaw_pose=torch.zeros(bs, 3),
                leye_pose=torch.zeros(bs, 3),
                reye_pose=torch.zeros(bs, 3),
                expression=torch.zeros(bs, model.num_expression_coeffs),
                betas=betas_t.expand(bs, -1),
                transl=trans_t[s:e],
            )
            # smplx joints[:, :22] = pelvis + 21 body joints in world frame
            body_joints_all[s:e] = out.joints[:, :22, :].cpu().numpy().astype(np.float32)

    height = compute_height_neutral(model, betas_t)

    # InterX SMPL-X is Y-up. Holosoma's smplx loader (robot_retarget.py:239-245)
    # does NOT auto-apply Y->Z (only the lafan path does). Apply a PROPER rotation
    # R_x(+90 deg) here so the robots stand upright AND face the same direction as
    # in InterX. Holosoma's utils.transform_y_up_to_z_up is (x,y,z)->(x,z,y), which
    # is a reflection (det=-1) and would flip body chirality, producing back-to-back
    # robots after IK. Use a true rotation instead:
    #   R_x(+90):  (x, y, z) -> (x, -z, y)
    body_joints_all = np.stack(
        [body_joints_all[..., 0], -body_joints_all[..., 2], body_joints_all[..., 1]],
        axis=-1,
    ).astype(np.float32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, global_joint_positions=body_joints_all, height=height)
    print(
        f"[interx_to_for_rt] {in_npz.name}  T={T}  height={height:.3f}  "
        f"gender(in)={gender_raw}->neutral  out={out_npz}"
    )
