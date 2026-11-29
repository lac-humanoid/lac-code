# sim/ — MuJoCo simulator (vendored subset of unitree_mujoco)

This directory is a trimmed copy of Unitree's
[unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco)
(BSD 3-Clause, see [LICENSE](LICENSE)), kept to exactly what the LAC sim2sim
test needs: the Python simulate bridge and the G1 models with 23 and 29 DoF
(`g1_23dof.xml`, `g1_29dof.xml`: waist roll/pitch unlocked, rubber hands).

## Modifications vs upstream

| File | Change | Why |
|---|---|---|
| `simulate_python/unitree_mujoco.py` | Set `cone=elliptic`, `impratio=30` after model load | MuJoCo's raw pyramidal cone + impratio=1 makes a heavy standing robot's feet creep under shear; elliptic+30 matches PhysX/real static friction behavior |
| `simulate_python/unitree_sdk2py_bridge.py` | Generalized gamepad trigger handling (axis- and button-type triggers) | Broader gamepad compatibility |
| `simulate_python/config.py` | `LAC_ROBOT` selects `scene_23dof.xml` (default, `g1_23dof`) or `scene_29dof.xml` (`g1_29dof`); `DOMAIN_ID=0`, joystick on `/dev/input/js0`, elastic band enabled | LAC test defaults |
| `unitree_robots/g1/g1_23dof.xml`, `g1_29dof.xml` | The 8 foot collision spheres (radius 0.005 m, as upstream) use a `foot_collision` default class: `priority=1`, `solref="0.015 1"`, `solimp="0.015 1 0.015"`, `friction="0.8 0.02 0.01"` | The foot contact the LAC policies were tested with in MuJoCo |
| `unitree_robots/g1/meshes/` | Only the 38 meshes referenced by the two models are included | Size |

Everything else is upstream-verbatim (`g1_23dof.xml` also defines a `visual`
default class that no geom uses).

## Run

```bash
cd sim/simulate_python
python unitree_mujoco.py                       # G1 23 DoF
LAC_ROBOT=g1_29dof python unitree_mujoco.py    # G1 29 DoF
```

Use the same `LAC_ROBOT` for the simulator and the deployment nodes.

Keys in the viewer: `9` toggles the elastic support band. With a USB Xbox-style
gamepad plugged in, the bridge publishes it as the Unitree wireless remote.
Ctrl+left-drag applies torque to a body under the cursor, Ctrl+right-drag
applies force (MuJoCo native perturbation) — this is how you push the robot.
