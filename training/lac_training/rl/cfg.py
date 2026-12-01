"""Hyper-parameters of the three-phase training.

:func:`train_cfg` returns the configuration of one phase as a plain dictionary with the
sections ``policy`` (network), ``algorithm`` (PPO) and ``runner`` (rollouts, logging).
Sizes that follow from the robot and the environment (number of actions, observation sizes)
are not listed here; the runner reads them from the environment.
"""

from __future__ import annotations

PHASES = ("train", "adapt", "finetune")


def train_cfg(phase: str = "train") -> dict:
    """Configuration of ``phase``, one of ``train``, ``adapt``, ``finetune``."""
    if phase not in PHASES:
        raise ValueError(f"unknown phase {phase!r}; expected one of {PHASES}")

    cfg = {
        "phase": phase,
        "policy": {
            "actor_hidden_dims": [1024, 512, 256],
            "critic_hidden_dims": [1024, 512, 256],
            "encoder_hidden_dims": [512, 256],
            "adapt_hidden_dims": [1024, 512, 256],
            "latent_dim": 64,
            "init_noise_std": 1.0,
            "obs_normalization": True,
        },
        "algorithm": {
            "num_learning_epochs": 5,
            "num_mini_batches": 8,
            "clip_param": 0.2,
            "gamma": 0.99,
            "lam": 0.95,
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "max_grad_norm": 1.0,
            # entropy coefficient, annealed exponentially from start to end over the phase
            "entropy_coef_start": 0.005,
            "entropy_coef_end": 0.002,
            # learning rate of the actor, adapted to keep the KL divergence near desired_kl
            # once adaptive_lr_warmup_progress of the phase has passed
            "learning_rate": 5e-4,
            "desired_kl": 0.01,
            "adaptive_lr_warmup_progress": 0.02,
            # weight of the loss that pulls the encoder's latent towards the adaptation
            # module's estimate; ramped linearly from 0 over the first reg_ramp_ratio of the phase
            "reg_lambda": 0.5,
            "reg_ramp_ratio": 0.7,
            # epochs of the adaptation-module regression per iteration
            "estimator_epochs": 2,
            # mirror symmetry: data augmentation and actor consistency loss
            "symmetry_enabled": True,
            "symmetry_loss_loc_weight": 0.2,
            "symmetry_loss_std_weight": 10.0,
        },
        "runner": {
            "num_steps_per_env": 32,
            "adapt_num_steps_per_env": 32,
            "save_interval": 500,
            # default phase lengths; the train script overrides max_iterations for the phase it runs
            "max_iterations": 20000,
        },
    }
    if phase == "finetune":
        cfg["algorithm"]["learning_rate"] = 1e-4
        cfg["algorithm"]["entropy_coef_start"] = 0.002
        cfg["algorithm"]["entropy_coef_end"] = 0.0005
    return cfg
