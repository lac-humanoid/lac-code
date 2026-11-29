"""Motor types shared by the Unitree G1 variants.

Armature values and the natural-frequency gain rule follow the G1 actuator configuration
released with BeyondMimic (https://github.com/HybridRobotics/whole_body_tracking).
Effort and velocity limits are the joint limits of the Unitree G1 description.

``deploy_kp`` / ``deploy_kd`` are the rounded PD gains the deployment code commands to the
motors. They differ from the training gains in the third significant digit; both are kept
because the deployed policy and the generated datasets were produced with these exact values.
"""

from __future__ import annotations

from .spec import Motor

# Hip pitch / hip yaw / waist yaw.
M7520_14 = Motor(armature=0.010177520, effort_limit=88.0, velocity_limit=32.0, deploy_kp=40.18, deploy_kd=2.56)
# Hip roll / knee.
M7520_22 = Motor(armature=0.025101925, effort_limit=139.0, velocity_limit=20.0, deploy_kp=99.10, deploy_kd=6.31)
# Shoulder / elbow / wrist roll.
M5020 = Motor(armature=0.003609725, effort_limit=25.0, velocity_limit=37.0, deploy_kp=14.30, deploy_kd=0.907)
# Two 5020 motors in parallel: ankle pitch / ankle roll, and waist roll / waist pitch on the 29-DoF G1.
M5020_X2 = Motor(
    armature=0.003609725, effort_limit=50.0, velocity_limit=37.0, deploy_kp=28.50, deploy_kd=1.81, count=2.0
)
# Wrist pitch / wrist yaw on the 29-DoF G1. Note the 5 N m effort limit.
M4010 = Motor(armature=0.00425, effort_limit=5.0, velocity_limit=22.0, deploy_kp=16.78, deploy_kd=1.07)
