# sim/ — MuJoCo simulator (vendored subset of unitree_mujoco)

This directory is a trimmed copy of Unitree's
[unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco)
(BSD 3-Clause, see [LICENSE](LICENSE)), kept to exactly what the LAC sim2sim
test needs: the Python simulate bridge and the G1 23-DOF model.

## Modifications vs upstream

| File | Change | Why |
|---|---|---|
| `simulate_python/unitree_mujoco.py` | Set `cone=elliptic`, `impratio=30` after model load | MuJoCo's raw pyramidal cone + impratio=1 makes a heavy standing robot's feet creep under shear; elliptic+30 matches PhysX/real static friction behavior |
| `simulate_python/unitree_sdk2py_bridge.py` | Generalized gamepad trigger handling (axis- and button-type triggers) | Broader gamepad compatibility |
| `simulate_python/config.py` | `ROBOT=g1`, `scene_23dof.xml`, `DOMAIN_ID=0`, joystick on `/dev/input/js0`, elastic band enabled | LAC test defaults |
| `unitree_robots/g1/g1_23dof.xml` | Foot collision sphere radius 0.02 -> 0.005 | Restore the fine 4-point foot contact geometry used throughout training-side validation |
| `unitree_robots/g1/meshes/` | Only the 29 meshes referenced by `g1_23dof.xml` are included | Size |

Everything else is upstream-verbatim.

## Run

```bash
cd sim/simulate_python
python unitree_mujoco.py
```

Keys in the viewer: `9` toggles the elastic support band. With a USB Xbox-style
gamepad plugged in, the bridge publishes it as the Unitree wireless remote.
Ctrl+left-drag applies torque to a body under the cursor, Ctrl+right-drag
applies force (MuJoCo native perturbation) — this is how you push the robot.
