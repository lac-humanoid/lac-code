"""LAC deploy smoke test — obs layout + ckpt load (strict) + forward fingerprint.

Run from the repo root:
    python tests/smoke.py                    # robot from LAC_ROBOT, default g1_23dof
    python tests/smoke.py --robot g1_29dof

Three checks, NO simulator / ROS needed:
  1. policy_hist layout: deinterleave_history(policy_hist, 64, dims=frame_dims(robot))
     recovers the 64 contiguous frames, newest frame == current push, and policy_hist ==
     the term-major 64-deep buffer.
  2. log-stiffness: the 5-dim stiffness segment is log(raw_stiffness), both groups.
  3. ckpt load (strict) + a default-pose forward -> finite action + magnitude fingerprint.
     Skipped if the robot's checkpoint is missing (LAC_CHECKPOINT overrides its path).
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "ros2", "lac_deploy"))
sys.path.insert(0, os.path.join(ROOT, "robots"))  # lac_robots, also when not installed

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--robot", default=None, help="g1_23dof or g1_29dof (default: LAC_ROBOT, else g1_23dof)")
args = parser.parse_args()
if args.robot:
    os.environ["LAC_ROBOT"] = args.robot
os.environ.setdefault("LAC_ROOT", ROOT)  # checkpoints/ and config/ of this repository

from lac_deploy.robot import load_robot, checkpoint_path, policy_cfg_path  # noqa: E402
from lac_deploy.obs_builder import (  # noqa: E402
    ObsBuilder, TERM_ORDER, frame_dims,
    POLICY_HISTORY_LENGTH, POLICY_HIST_RAW_LEN, POLICY_HIST_STRIDE, POLICY_HIST_SEL_LEN,
)
from lac_deploy.adapt_module import deinterleave_history  # noqa: E402

ROBOT = load_robot()
NJ = ROBOT.num_joints
DIMS = frame_dims(ROBOT)
FRAME = sum(DIMS)
H = POLICY_HISTORY_LENGTH
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
RAW, STRIDE, SEL = POLICY_HIST_RAW_LEN, POLICY_HIST_STRIDE, POLICY_HIST_SEL_LEN  # 64, 1, 64
ok = True


def check(name, cond):
    global ok
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    ok = ok and bool(cond)


print(f"robot={ROBOT.name} joints={NJ} device={DEV}  RAW={RAW} STRIDE={STRIDE} SEL={SEL} FRAME={FRAME}")
assert FRAME == ROBOT.policy_frame_dim and SEL == 64 and RAW == 64 and STRIDE == 1, \
    "obs_builder expects raw_len=64, stride=1, sel=64 and the robot's frame size"
print(f"  frame terms: {dict(zip(TERM_ORDER, DIMS))}")

# ----------------------------------------------------------------------------
# Check 1 + 2 — layout / log, using a ramped sequence (each step pushes value=t).
# ----------------------------------------------------------------------------
print("\n[1/3] obs layout (policy_hist contiguous-64 + deinterleave) + [2/3] log-stiffness")
ob = ObsBuilder(ROBOT, device=DEV, default_joint_pos_isaac=torch.zeros(NJ, device=DEV))
TD = ob.term_dim
seg = ob.layout.segment


def full(name, value):
    return torch.full((TD[name],), float(value), device=DEV)


STIFF_RAW = torch.tensor([250., 250., 250., 55., 55.], device=DEV)  # deploy default (5-dim)
T = 300
for t in range(T):
    policy_obs, policy_hist = ob.build_and_push(
        base_ang_vel=full("base_ang_vel", t),
        projected_gravity=full("projected_gravity", t),
        cmd_lin_vel=full("command_lin_vel", t),
        cmd_ang_vel_yaw=full("command_ang_vel", t),
        cmd_waist=full("command_waist", t),
        cmd_base_height=full("command_base_height", t),
        ref_arm_joints=full("ref_upper_dof_pos", t),
        dof_pos=full("joint_pos_rel", t),
        dof_vel=full("joint_vel_rel", t),
        last_action=full("last_action", t),
        stiffness=STIFF_RAW,
    )

check(f"policy_obs shape (1,{H * FRAME})", tuple(policy_obs.shape) == (1, H * FRAME))
check(f"policy_hist shape (1,{SEL * FRAME})", tuple(policy_hist.shape) == (1, SEL * FRAME))

# deinterleave the history -> [1,64,FRAME] frame-major (frame -1 = newest); the per-term
# sizes are needed, not just the frame size, because the buffer is term-major.
frames = deinterleave_history(policy_hist, SEL, dims=DIMS)
check(f"deinterleave -> (1,{SEL},{FRAME})", tuple(frames.shape) == (1, SEL, FRAME))

# newest frame: every NON-stiffness channel should be the last pushed value (t=299).
# stiffness channels are log(raw). Build the expected newest frame.
newest_expected = []
for name in TERM_ORDER:
    if name == "stiffness":
        newest_expected.append(torch.log(STIFF_RAW.clamp_min(1e-6)))
    else:
        newest_expected.append(full(name, T - 1))
newest_expected = torch.cat(newest_expected)
check("newest frame == last push (t=299, log stiff)",
      torch.allclose(frames[0, -1], newest_expected, atol=1e-5))

# contiguous structure: a ramp term (e.g. base_ang_vel) steps by 1 between consecutive
# frames over the last 64 buffer values -> [236, 237, ..., 299].
bav = frames[0, :, 0]  # base_ang_vel channel 0 across 64 frames
expected_ramp = torch.arange(T - SEL, T, device=DEV, dtype=bav.dtype)  # 236..299
check("contiguous ramp on base_ang_vel matches [236..299]",
      bav.shape[0] == SEL and torch.allclose(bav, expected_ramp, atol=1e-5))

# cross-check: with stride=1 the policy_hist IS the term-major 64-deep buffer.
full_flat = torch.cat([ob.buffer_view(n).reshape(-1) for n in TERM_ORDER]).unsqueeze(0)
check("policy_hist == term-major 64-deep buffer (stride-1 passthrough)",
      tuple(full_flat.shape) == (1, SEL * FRAME) and torch.allclose(policy_hist, full_flat, atol=0))

# every term of the newest policy frame sits where the layout says
s, e = seg["base_ang_vel"]
bav_pol = policy_obs[0, s:e].reshape(H, 3)  # newest-10, oldest-first
check("policy_obs base_ang_vel newest == 299 & len-10",
      bav_pol.shape[0] == H and abs(bav_pol[-1, 0].item() - 299.0) < 1e-4)
placed = all(
    torch.allclose(policy_obs[0, slice(*ob.layout.newest_slice(n))], full(n, T - 1), atol=1e-5)
    for n in TERM_ORDER if n != "stiffness"
)
check("policy_obs newest frame: every term at its layout offset", placed)

# log-stiffness inside the policy obs segment too (5-dim)
s, e = seg["stiffness"]
stiff_pol_newest = policy_obs[0, e - 5:e]
check("policy_obs stiffness == log(raw), 5-dim",
      torch.allclose(stiff_pol_newest, torch.log(STIFF_RAW.clamp_min(1e-6)), atol=1e-5))

# reset behavior: after reset, first push fills all 64 with the SAME value.
ob.reset()
po2, ph2 = ob.build_and_push(
    base_ang_vel=torch.full((3,), 7.0, device=DEV),
    projected_gravity=torch.zeros(3, device=DEV),
    cmd_lin_vel=torch.zeros(2, device=DEV), cmd_ang_vel_yaw=torch.zeros(1, device=DEV),
    cmd_waist=full("command_waist", 0), cmd_base_height=torch.zeros(1, device=DEV),
    ref_arm_joints=full("ref_upper_dof_pos", 0), dof_pos=torch.zeros(NJ, device=DEV),
    dof_vel=torch.zeros(NJ, device=DEV), last_action=torch.zeros(NJ, device=DEV),
    stiffness=STIFF_RAW,
)
fr2 = deinterleave_history(ph2, SEL, dims=DIMS)
check("post-reset: all 64 hist frames identical (channel base_ang_vel==7)",
      torch.allclose(fr2[0, :, 0], torch.full((SEL,), 7.0, device=DEV), atol=1e-5))

# ----------------------------------------------------------------------------
# Check 3 — load the robot's ckpt (strict) + default-pose forward.
# ----------------------------------------------------------------------------
print("\n[3/3] ckpt load (strict) + default-pose forward")
ckpt = checkpoint_path(ROBOT)
cfg = policy_cfg_path(ROBOT)
skipped = not os.path.isfile(ckpt)
if skipped:
    print(f"  [SKIP] ckpt not found ({ckpt}); layout checks above still valid.")
else:
    from lac_deploy.policy_loader import load_policy, make_act_fn
    model, info = load_policy(ckpt, cfg, device=DEV, robot=ROBOT)
    act_fn = make_act_fn(model, device=DEV)
    print(f"  loaded: obs={info['num_policy_obs']} hist={info['num_policy_hist_obs']}")
    check(f"num_policy_obs == {H * FRAME}", info["num_policy_obs"] == H * FRAME)
    check(f"num_policy_hist_obs == {SEL * FRAME}", info["num_policy_hist_obs"] == SEL * FRAME)
    check(f"policy_frame_dim == {FRAME}", info["policy_frame_dim"] == FRAME)

    # default-pose obs: zeros except projected_gravity=[0,0,-1], stiffness=default.
    ob2 = ObsBuilder(ROBOT, device=DEV, default_joint_pos_isaac=torch.zeros(NJ, device=DEV))
    pg = torch.tensor([0., 0., -1.], device=DEV)
    for _ in range(RAW):  # fill the full 64-deep window with the default frame
        pol, hist = ob2.build_and_push(
            base_ang_vel=torch.zeros(3, device=DEV), projected_gravity=pg,
            cmd_lin_vel=torch.zeros(2, device=DEV), cmd_ang_vel_yaw=torch.zeros(1, device=DEV),
            cmd_waist=full("command_waist", 0),
            cmd_base_height=torch.tensor([0.74], device=DEV),
            ref_arm_joints=full("ref_upper_dof_pos", 0), dof_pos=torch.zeros(NJ, device=DEV),
            dof_vel=torch.zeros(NJ, device=DEV), last_action=torch.zeros(NJ, device=DEV),
            stiffness=STIFF_RAW,
        )
    with torch.inference_mode():
        action = act_fn(pol, hist)
    a = action.squeeze(0)
    check(f"action shape ({NJ},)", tuple(a.shape) == (NJ,))
    check("action finite", bool(torch.isfinite(a).all()))
    print(f"  default-pose action abs_max={a.abs().max().item():.4f}  "
          f"mean={a.mean().item():+.4f}  (fingerprint)")

print("\n" + ("SOME FAILED" if not ok else "PASS, but check 3 was skipped: no checkpoint" if skipped else "ALL PASS"))
sys.exit(0 if ok else 1)
