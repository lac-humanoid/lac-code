# LAC — Linear and Angular Compliance for Humanoid Whole-body Control

**Code and trained policies of LAC** for two variants of the Unitree G1, 23 DoF and 29 DoF:
motion retargeting, data generation, training, and a MuJoCo sim2sim test.

- Project page: https://lac-humanoid.github.io/ (with an in-browser demo you can try without installing anything)
- Paper: https://arxiv.org/abs/2608.25405

The 23-DoF policy is the one evaluated in the paper. The 29-DoF policy was trained with the same
pipeline and has been validated in simulation only.

To try the policies, follow [Installation](#installation) and [Running](#running-4-terminals--xbox-gamepad).
To train your own, see [Training pipeline](#training-pipeline).

If you find this repository helpful, please give us a ⭐.


## Installation

This environment runs the policies. Tested on Ubuntu 22.04 with a conda environment built by
[RoboStack](https://robostack.github.io/) (ROS 2 Humble without a system ROS install).

```bash
# 1. conda env: ROS 2 Humble via RoboStack + tools
conda create -n lac --override-channels -c conda-forge -c robostack-humble python=3.12 \
    ros-humble-desktop ros-dev-tools ros-humble-rosidl-generator-dds-idl
conda activate lac

# 2. Python dependencies
pip install mujoco==3.8.1 pygame torch numpy pyyaml

# 3. Unitree SDK (Python): used by the simulator bridge, also provides the CRC kernel
git clone https://github.com/unitreerobotics/unitree_sdk2_python
export CYCLONEDDS_HOME=$CONDA_PREFIX    # for its dependency cyclonedds, which is compiled here
pip install -e unitree_sdk2_python

# 4. Unitree ROS 2 messages (unitree_hg): build once
git clone https://github.com/unitreerobotics/unitree_ros2
cd unitree_ros2/cyclonedds_ws && colcon build && cd ../..   # see their README for details
source unitree_ros2/cyclonedds_ws/install/setup.bash

# 5. this repository
git clone https://github.com/lac-humanoid/lac-code
cd lac-code
pip install -e robots/                  # robot specifications (Python standard library only)
cd ros2 && colcon build && cd ..

# 6. check without ROS
python tests/smoke.py --robot g1_23dof    # expect ALL PASS
python tests/smoke.py --robot g1_29dof    # expect ALL PASS
```


## Training pipeline

| Step | Directory | From → to |
|---|---|---|
| 1. Retargeting | [retarget/](retarget/README.md) | human motion (OMOMO, Inter-X) → robot motion |
| 2. Contact libraries | [contact_library/](contact_library/README.md) | robot motion → upper-body poses with their contact points |
| 3. Data generation | [datagen/](datagen/README.md) | contacts → trajectories with external forces or couples and the compliant response |
| 4. Training | [training/](training/README.md) | trajectories → policy (Isaac Lab) |
| 5. Export | [training/](training/README.md#looking-at-a-policy-and-exporting-it) | training checkpoint → `checkpoints/`, `config/` |


## Running (4 terminals + Xbox gamepad)

Every terminal starts with this environment:

```bash
conda activate lac
source /path/to/unitree_ros2/cyclonedds_ws/install/setup.bash
source /path/to/lac-code/ros2/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="lo" priority="default" multicast="default"/></Interfaces></General></Domain></CycloneDDS>'
export LAC_ROBOT=g1_29dof               # or g1_23dof (default); the same in every terminal
cd /path/to/lac-code
```

Plug in an Xbox-style USB gamepad (`/dev/input/js0`) before starting the simulator.

| Terminal | Command |
|---|---|
| 1 — MuJoCo simulator | `cd sim/simulate_python && python unitree_mujoco.py` |
| 2 — policy | `ros2 run lac_deploy inference` |
| 3 — relay | `ros2 run lac_deploy relay` |
| 4 — stiffness keyboard | `ros2 run lac_deploy stiffness_control` |

Startup (gamepad; watch the log of terminal 2):

1. When the simulator starts, the robot hangs on the elastic band. Do not press `9` yet: it
   releases the band.
2. Press `A`: the robot moves to the default pose in 3 s (NEUTRAL).
3. Click the MuJoCo window and press `8` twice: the band gets 0.2 m longer and the feet reach
   the ground.
4. Press `A`: the policy takes over at low gains (HANDOFF, 3 s).
5. Press `A`: the gains rise to the deployment values in 3 s (RAMP_UP), then POLICY.
6. Press `9` to release the band. The robot now stands on its own.

Controls, safety features, options and the motion-library format:
[ros2/lac_deploy/README.md](ros2/lac_deploy/README.md).


## Real robot

- On the real robot, do not set all three linear stiffnesses (`K_lin_la`, `K_lin_ra`, `K_lin_to`)
  to the lower end of the command range; we recommend keeping their sum above 100 N/m.
- The deployment nodes have not been tested on a real 29-DoF G1.


## License

- LAC code: [MIT](LICENSE).
- Policy weights (`checkpoints/`, both robots): trained on data derived from the OMOMO and
  Inter-X datasets, so they are released for non-commercial research use only. The MIT license
  covers the code only.
- `sim/` (from [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), changes in
  [sim/README.md](sim/README.md)) and `robots/models/` (Unitree G1 description files):
  BSD 3-Clause, © Unitree Robotics.
- `retarget/` contains code derived from [holosoma](https://github.com/amazon-far/holosoma)
  ([Apache-2.0](retarget/LICENSE-holosoma)), `training/` code derived from
  [Isaac Lab](https://github.com/isaac-sim/IsaacLab) ([BSD 3-Clause](training/LICENSE-isaaclab)).
  The files concerned keep their copyright headers.


## Acknowledgments

- [Unitree Robotics](https://github.com/unitreerobotics): G1 models, `unitree_mujoco`, SDK and ROS 2 messages.
- [OMOMO](https://github.com/lijiaman/omomo_release) (Li et al., SIGGRAPH Asia 2023): the motion-library poses and part of the training data.
- [Inter-X](https://github.com/liangxuy/Inter-X) (Xu et al., CVPR 2024): most of the training data.
- Our method draws on the released code of [SoftMimic](https://github.com/Improbable-AI/softmimic),
  [GentleHumanoid](https://github.com/Axellwppr/gentle-humanoid-training) and
  [FALCON](https://github.com/LeCAR-Lab/FALCON).


## Citation

```bibtex
@misc{liu2026lac,
  title={LAC: Linear and Angular Compliance for Humanoid Whole-body Control},
  author={Yang Liu and Zhongkai Gu and Wei Zhu and Mitsuhiro Hayashibe},
  year={2026},
  eprint={2608.25405},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2608.25405}
}
```
