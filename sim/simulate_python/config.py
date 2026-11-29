import os

# LAC_ROBOT selects the G1 variant: g1_23dof (default) or g1_29dof. Use the same value for the
# simulator and the deployment nodes.
LAC_ROBOT = os.environ.get("LAC_ROBOT", "g1_23dof")
_SCENES = {"g1_23dof": "scene_23dof.xml", "g1_29dof": "scene_29dof.xml"}
if LAC_ROBOT not in _SCENES:
    raise ValueError(f"LAC_ROBOT={LAC_ROBOT!r}: expected one of {', '.join(_SCENES)}")

ROBOT = "g1"  # Robot name
ROBOT_SCENE = "../unitree_robots/" + ROBOT + "/" + _SCENES[LAC_ROBOT]  # Robot scene
DOMAIN_ID = 0  # Domain id
INTERFACE = "lo"  # Interface

USE_JOYSTICK = 1  # Simulate Unitree WirelessController using a gamepad
JOYSTICK_TYPE = "xbox"  # support "xbox" and "switch" gamepad layout
JOYSTICK_DEVICE = "/dev/input/js0"  # Joystick device

PRINT_SCENE_INFORMATION = True  # Print link, joint and sensors information of robot
ENABLE_ELASTIC_BAND = True  # Virtual spring band for supporting the robot (toggle with key 9)

SIMULATE_DT = 0.005  # Need to be larger than the runtime of viewer.sync()
VIEWER_DT = 0.02  # 50 fps for viewer
