"""Export a trained checkpoint for deployment.

    python export_policy.py --checkpoint <model_adapt_final.pt> --robot g1_23dof

Writes the two files the deployment package (``ros2/lac_deploy``) loads:

* ``checkpoints/lac_<robot>.pt``: the network weights only, without optimizer states;
* ``config/policy_cfg_<robot>.yaml``: the network sizes.

Does not need the simulator. The checkpoint should come from the adapt (or finetune) phase:
the deployed policy is the student.
"""

import argparse
import os
import pathlib

import torch
import yaml

parser = argparse.ArgumentParser(description="Export a trained LAC checkpoint for deployment.")
parser.add_argument("--checkpoint", required=True, help="Checkpoint of the adapt or finetune phase.")
parser.add_argument("--robot", required=True, help="Robot name, e.g. g1_23dof.")
parser.add_argument("--out_dir", default=None, help="Repository root to write into (default: LAC_ROOT or this checkout).")
args = parser.parse_args()

root = pathlib.Path(
    args.out_dir or os.environ.get("LAC_ROOT") or pathlib.Path(__file__).resolve().parents[2]
).expanduser()

ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
phase = ckpt.get("phase")
if phase == "train":
    print("[WARN] this is a train-phase checkpoint: its student has not been trained yet.")
# the modules of the network; the deployment package loads them strictly
MODULES = (
    "encoder_priv", "adapt_module", "teacher_actor", "student_actor", "critic",
    "policy_obs_normalizer", "priv_obs_normalizer", "priv_critic_obs_normalizer", "policy_hist_normalizer",
)
state = {k: v for k, v in ckpt["actor_critic"].items() if k.split(".", 1)[0] in MODULES}


def hidden_dims(prefix: str) -> list[int]:
    """Output sizes of the linear layers of an MLP, except the last one."""
    widths = [int(v.shape[0]) for k, v in state.items() if k.startswith(prefix) and k.endswith(".weight") and v.dim() == 2]
    return widths[:-1]


frame_dim = int(state["policy_hist_normalizer._mean"].shape[-1])
num_hist = int(state["adapt_module.0.weight"].shape[1])
policy_cfg = {
    "policy": {
        "action_dim": int(state["student_actor.std"].shape[0]),
        "actor_hidden_dims": hidden_dims("student_actor.mlp."),
        "critic_hidden_dims": hidden_dims("critic."),
        "encoder_hidden_dims": hidden_dims("encoder_priv."),
        "adapt_hidden_dims": hidden_dims("adapt_module."),
        # the actor reads the policy observation concatenated with the latent
        "latent_dim": int(state["student_actor.mlp.0.weight"].shape[1] - state["policy_obs_normalizer._mean"].shape[-1]),
        "init_noise_std": 1.0,
        "obs_normalization": True,
        "adapt_type": "mlp_hist",
        "adapt_seq_len": num_hist // frame_dim,
        "policy_frame_dim": frame_dim,
        "policy_hist_raw_len": num_hist // frame_dim,
        "policy_hist_stride": 1,
        "policy_hist_orient_check": False,
    }
}

ckpt_path = root / "checkpoints" / f"lac_{args.robot}.pt"
cfg_path = root / "config" / f"policy_cfg_{args.robot}.yaml"
ckpt_path.parent.mkdir(parents=True, exist_ok=True)
cfg_path.parent.mkdir(parents=True, exist_ok=True)
torch.save({"actor_critic": state}, ckpt_path)
with open(cfg_path, "w") as f:
    yaml.safe_dump(policy_cfg, f, sort_keys=False)
print(f"wrote {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB, {len(state)} tensors, phase of the source: {phase})")
print(f"wrote {cfg_path}")
