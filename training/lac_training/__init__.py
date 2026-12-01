"""LAC training: Isaac Lab tasks and the three-phase teacher-student PPO.

Importing this package registers the gym tasks. The environment and training modules import
Isaac Lab, so they are loaded only when a task is created (after the simulator app has been
launched).
"""

import gymnasium as gym

TASKS = {
    "LAC-G1-23dof-v0": "G1_23dof",
    "LAC-G1-29dof-v0": "G1_29dof",
}

for _task_id, _prefix in TASKS.items():
    gym.register(
        id=_task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:{_prefix}EnvCfg",
            "play_env_cfg_entry_point": f"{__name__}.env_cfg:{_prefix}PlayEnvCfg",
        },
    )
