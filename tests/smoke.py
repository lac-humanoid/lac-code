"""LAC deploy smoke test — obs layout + ckpt load (strict) + forward fingerprint.

Run from the repo root:
    python tests/smoke.py

Three checks, NO simulator / ROS needed:
  1. policy_hist layout: deinterleave_history(policy_hist, 64, dims=POLICY_FRAME_DIMS_95)
     recovers the 64 contiguous frames, newest frame == current push, and policy_hist ==
     the term-major 64-deep buffer.
  2. log-stiffness: the 5-dim stiffness segment is log(raw_stiffness), both groups.
  3. ckpt load (strict) + a default-pose forward -> finite action + magnitude fingerprint.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "ros2", "lac_deploy"))

from lac_deploy.obs_builder import (
    ObsBuilder, TERM_ORDER, TERM_DIM, SEGMENT, HIST_SEGMENT,
    POLICY_HIST_RAW_LEN, POLICY_HIST_STRIDE, POLICY_HIST_SEL_LEN, POLICY_FRAME_DIM,
)
from lac_deploy.actor_critic import POLICY_FRAME_DIMS_95
from lac_deploy.adapt_module import deinterleave_history

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
RAW, STRIDE, SEL = POLICY_HIST_RAW_LEN, POLICY_HIST_STRIDE, POLICY_HIST_SEL_LEN  # 64, 1, 64
ok = True

def check(name, cond):
    global ok
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    ok = ok and bool(cond)

print(f"device={DEV}  RAW={RAW} STRIDE={STRIDE} SEL={SEL} FRAME={POLICY_FRAME_DIM}")
assert POLICY_FRAME_DIM == 95 and SEL == 64 and RAW == 64 and STRIDE == 1, \
    "obs_builder expects raw_len=64, stride=1, sel=64, frame=95 (5-dim stiffness)"
assert POLICY_FRAME_DIMS_95 == (3, 3, 2, 1, 1, 1, 10, 23, 23, 23, 5), \
    f"POLICY_FRAME_DIMS_95 mismatch: {POLICY_FRAME_DIMS_95}"

# ----------------------------------------------------------------------------
# Check 1 + 2 — layout / log, using a ramped sequence (each step pushes value=t).
# ----------------------------------------------------------------------------
print("\n[1/3] obs layout (policy_hist contiguous-64 + deinterleave) + [2/3] log-stiffness")
default_art = torch.zeros(23, device=DEV)
ob = ObsBuilder(default_art, device=DEV)

STIFF_RAW = torch.tensor([250., 250., 250., 55., 55.], device=DEV)  # deploy default (5-dim)
T = 300
for t in range(T):
    ft = float(t)
    policy_obs, policy_hist = ob.build_and_push(
        base_ang_vel=torch.full((3,), ft, device=DEV),
        projected_gravity=torch.full((3,), ft, device=DEV),
        cmd_lin_vel=torch.full((2,), ft, device=DEV),
        cmd_ang_vel_yaw=torch.full((1,), ft, device=DEV),
        cmd_waist_yaw=torch.full((1,), ft, device=DEV),
        cmd_base_height=torch.full((1,), ft, device=DEV),
        ref_arm_joints=torch.full((10,), ft, device=DEV),
        dof_pos=torch.full((23,), ft, device=DEV),
        dof_vel=torch.full((23,), ft, device=DEV),
        last_action=torch.full((23,), ft, device=DEV),
        stiffness=STIFF_RAW,
    )

check("policy_obs shape (1,950)", tuple(policy_obs.shape) == (1, 950))
check("policy_hist shape (1,6080)", tuple(policy_hist.shape) == (1, 6080))

# deinterleave the 6080 -> [1,64,95] frame-major (frame -1 = newest); MUST pass the
# 95-dim dims tuple explicitly — the module default is the 96-dim POLICY_FRAME_DIMS.
frames = deinterleave_history(policy_hist, SEL, dims=POLICY_FRAME_DIMS_95)  # [1,64,95]
check("deinterleave -> (1,64,95)", tuple(frames.shape) == (1, SEL, 95))

# newest frame: every NON-stiffness channel should be the last pushed value (t=299).
# stiffness channels are log(raw). Build the expected newest 95-frame.
newest_expected = []
for name in TERM_ORDER:
    if name == "stiffness":
        newest_expected.append(torch.log(STIFF_RAW.clamp_min(1e-6)))
    else:
        newest_expected.append(torch.full((TERM_DIM[name],), float(T - 1), device=DEV))
newest_expected = torch.cat(newest_expected)  # (95,)
check("newest frame == last push (t=299, log stiff)",
      torch.allclose(frames[0, -1], newest_expected, atol=1e-5))

# contiguous structure: a ramp term (e.g. base_ang_vel) steps by 1 between consecutive
# frames over the last 64 buffer values -> [236, 237, ..., 299].
bav = frames[0, :, 0]  # base_ang_vel channel 0 across 64 frames
expected_ramp = torch.arange(T - SEL, T, device=DEV, dtype=bav.dtype)  # 236..299
check("contiguous ramp on base_ang_vel matches [236..299]",
      bav.shape[0] == SEL and torch.allclose(bav, expected_ramp, atol=1e-5))

# cross-check: with stride=1 the policy_hist IS the term-major 64-deep buffer.
full_flat = torch.cat([ob.buffer_view(n).reshape(-1) for n in TERM_ORDER]).unsqueeze(0)  # (1, 64*95)
check("policy_hist == term-major 64-deep buffer (stride-1 passthrough)",
      tuple(full_flat.shape) == (1, 6080) and torch.allclose(policy_hist, full_flat, atol=0))

# policy obs newest frame (last 10 frames) sanity: last term-value of base_ang_vel == 299
s, e = SEGMENT["base_ang_vel"]
bav_pol = policy_obs[0, s:e].reshape(10, 3)  # newest-10, oldest-first
check("policy_obs base_ang_vel newest == 299 & len-10",
      bav_pol.shape[0] == 10 and abs(bav_pol[-1, 0].item() - 299.0) < 1e-4)

# log-stiffness inside the policy obs segment too (5-dim)
s, e = SEGMENT["stiffness"]
stiff_pol_newest = policy_obs[0, e - 5:e]
check("policy_obs stiffness == log(raw), 5-dim",
      torch.allclose(stiff_pol_newest, torch.log(STIFF_RAW.clamp_min(1e-6)), atol=1e-5))

# reset behavior: after reset, first push fills all 64 with the SAME value.
ob.reset()
po2, ph2 = ob.build_and_push(
    base_ang_vel=torch.full((3,), 7.0, device=DEV),
    projected_gravity=torch.zeros(3, device=DEV),
    cmd_lin_vel=torch.zeros(2, device=DEV), cmd_ang_vel_yaw=torch.zeros(1, device=DEV),
    cmd_waist_yaw=torch.zeros(1, device=DEV), cmd_base_height=torch.zeros(1, device=DEV),
    ref_arm_joints=torch.zeros(10, device=DEV), dof_pos=torch.zeros(23, device=DEV),
    dof_vel=torch.zeros(23, device=DEV), last_action=torch.zeros(23, device=DEV),
    stiffness=STIFF_RAW,
)
fr2 = deinterleave_history(ph2, SEL, dims=POLICY_FRAME_DIMS_95)
check("post-reset: all 64 hist frames identical (channel base_ang_vel==7)",
      torch.allclose(fr2[0, :, 0], torch.full((SEL,), 7.0, device=DEV), atol=1e-5))

# ----------------------------------------------------------------------------
# Check 3 — load real ckpt (strict) + default-pose forward.
# ----------------------------------------------------------------------------
print("\n[3/3] ckpt load (strict) + default-pose forward")
ckpt = os.path.join(ROOT, "checkpoints", "lac_g1_23dof.pt")
cfg = os.path.join(ROOT, "config", "policy_cfg.yaml")
try:
    from lac_deploy.policy_loader import load_policy, make_act_fn
    model, info = load_policy(ckpt, cfg, device=DEV)
    act_fn = make_act_fn(model, device=DEV)
    print(f"  loaded: obs={info['num_policy_obs']} hist={info['num_policy_hist_obs']}")
    check("num_policy_obs == 950", info["num_policy_obs"] == 950)
    check("num_policy_hist_obs == 6080", info["num_policy_hist_obs"] == 6080)
    check("policy_frame_dim == 95", info["policy_frame_dim"] == 95)

    # default-pose obs: zeros except projected_gravity=[0,0,-1], stiffness=default.
    ob2 = ObsBuilder(torch.zeros(23, device=DEV), device=DEV)
    pg = torch.tensor([0., 0., -1.], device=DEV)
    for _ in range(RAW):  # fill the full 64-deep window with the default frame
        p950, p6080 = ob2.build_and_push(
            base_ang_vel=torch.zeros(3, device=DEV), projected_gravity=pg,
            cmd_lin_vel=torch.zeros(2, device=DEV), cmd_ang_vel_yaw=torch.zeros(1, device=DEV),
            cmd_waist_yaw=torch.zeros(1, device=DEV),
            cmd_base_height=torch.tensor([0.74], device=DEV),
            ref_arm_joints=torch.zeros(10, device=DEV), dof_pos=torch.zeros(23, device=DEV),
            dof_vel=torch.zeros(23, device=DEV), last_action=torch.zeros(23, device=DEV),
            stiffness=STIFF_RAW,
        )
    with torch.inference_mode():
        action = act_fn(p950, p6080)
    a = action.squeeze(0)
    check("action shape (23,)", tuple(a.shape) == (23,))
    check("action finite", bool(torch.isfinite(a).all()))
    print(f"  default-pose action abs_max={a.abs().max().item():.4f}  "
          f"mean={a.mean().item():+.4f}  (fingerprint)")
except FileNotFoundError as ex:
    print(f"  [SKIP] ckpt not found ({ex}); layout checks above still valid.")

print("\n" + ("ALL PASS" if ok else "SOME FAILED"))
sys.exit(0 if ok else 1)
