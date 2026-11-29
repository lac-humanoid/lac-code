"""LAC relay test — robot type check, forwarding, and the final command on Ctrl+C.

Run from the repo root in the deployment environment (ROS 2 and the unitree_hg messages
sourced, as for running the nodes):
    python tests/relay_check.py                    # robot from LAC_ROBOT, default g1_23dof
    python tests/relay_check.py --robot g1_29dof

The relay (lac_deploy.relay, from this repository) runs in a subprocess on its own ROS domain
(--domain, default 77), so a running simulator or robot is not disturbed. This process feeds
it lowstate and /lac/low_cmd messages and listens on lowcmd. Three cases, by the robot type
code (mode_machine) in lowstate:
  1. the other G1's code   -> the relay sends nothing, logs an error and exits with status 1
  2. 0 (the simulator)     -> commands are forwarded (type code set, unused slots zeroed,
                              valid CRC); Ctrl+C -> exactly one zero-torque command, status 0
  3. the robot's own code  -> as 2
No simulator, robot or policy checkpoint is needed.
"""
import argparse
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PKG = os.path.join(ROOT, "ros2", "lac_deploy")
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(ROOT, "robots"))  # lac_robots, also when not installed

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--robot", default=None, help="g1_23dof or g1_29dof (default: LAC_ROBOT, else g1_23dof)")
parser.add_argument("--domain", type=int, default=77, help="ROS domain id for the test (default 77)")
args = parser.parse_args()
if args.robot:
    os.environ["LAC_ROBOT"] = args.robot
os.environ["ROS_DOMAIN_ID"] = str(args.domain)  # this process and the relay
os.environ.setdefault("LAC_ROOT", ROOT)

import rclpy  # noqa: E402
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy  # noqa: E402
from unitree_hg.msg import LowCmd, LowState, MotorCmd  # noqa: E402

from lac_deploy.crc import CRC  # noqa: E402
from lac_deploy.robot import NUM_LOWCMD_SLOTS, inactive_sdk_slots, load_robot  # noqa: E402
from lac_robots import ROBOT_NAMES, get_robot  # noqa: E402

ROBOT = load_robot()
CODE = ROBOT.sdk_mode_machine
OTHER = next(get_robot(n).sdk_mode_machine for n in ROBOT_NAMES if get_robot(n).sdk_mode_machine != CODE)
INACTIVE = set(inactive_sdk_slots(ROBOT))
KP = 20.0  # gain in the test's policy commands; the final command has kp = kd = 0
crc = CRC()
ok = True


def check(name, cond, detail=""):
    global ok
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    ok = ok and bool(cond)


def policy_cmd():
    msg = LowCmd()
    for i in range(NUM_LOWCMD_SLOTS):
        msg.motor_cmd[i] = MotorCmd(q=0.1, dq=0.0, tau=0.0, kp=KP, kd=1.0, mode=1, reserve=0)
    return msg


def low_state(code):
    msg = LowState()
    msg.mode_machine = code  # wireless_remote stays all zero: no button pressed
    return msg


def is_final(m):
    return all(c.kp == 0.0 and c.kd == 0.0 for c in m.motor_cmd)


def forwarded_ok(m):
    return (m.mode_machine == CODE and m.mode_pr == 0 and m.crc == crc.Crc(m)
            and all((c.kp, c.kd, c.mode) == (0.0, 0.0, 0) if i in INACTIVE else c.kp == KP
                    for i, c in enumerate(m.motor_cmd)))


def final_ok(m):
    return (m.mode_machine == CODE and m.crc == crc.Crc(m)
            and all(c.mode == (0 if i in INACTIVE else 1) for i, c in enumerate(m.motor_cmd)))


rclpy.init()
node = rclpy.create_node("lac_relay_check")
state_pub = node.create_publisher(LowState, "lowstate", QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1))
policy_pub = node.create_publisher(LowCmd, "/lac/low_cmd", QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=1))
received = []  # (receive time, message)
node.create_subscription(LowCmd, "lowcmd", lambda m: received.append((time.monotonic(), m)), QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1000))

env = dict(os.environ)
env["PYTHONPATH"] = os.pathsep.join([PKG, os.path.join(ROOT, "robots")] + [p for p in [env.get("PYTHONPATH")] if p])
RELAY = [sys.executable, "-c", "from lac_deploy.relay import main; main()"]


def spin_for(seconds, code=None, policy=False, proc=None):
    """Spin; publish lowstate (200 Hz) / policy commands (50 Hz) if asked; stop early if proc exits."""
    t_end = time.monotonic() + seconds
    next_state = next_policy = time.monotonic()
    while time.monotonic() < t_end:
        now = time.monotonic()
        if policy and now >= next_policy:
            policy_pub.publish(policy_cmd())
            next_policy += 0.02
        if code is not None and now >= next_state:
            state_pub.publish(low_state(code))
            next_state += 0.005
        rclpy.spin_once(node, timeout_sec=0.001)
        if proc is not None and proc.poll() is not None:
            return


def start_relay():
    received.clear()
    proc = subprocess.Popen(RELAY, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 20.0:
        rclpy.spin_once(node, timeout_sec=0.01)
        if (state_pub.get_subscription_count() >= 1 and policy_pub.get_subscription_count() >= 1
                and node.count_publishers("lowcmd") >= 1):
            spin_for(1.0)  # let the lowcmd subscription match before anything can be forwarded
            return proc, True
        if proc.poll() is not None:
            break
    return proc, False


def stop(proc):
    if proc.poll() is None:
        proc.kill()
    return proc.communicate()[0]


print(f"robot={ROBOT.name} type code={CODE} (other G1: {OTHER}) unused slots={sorted(INACTIVE)} domain={args.domain}")

# ---- 1. wrong robot type ----
print(f"\n[1/3] lowstate reports {OTHER} (the other G1)")
proc, up = start_relay()
check("relay started and discovered", up)
if up:
    spin_for(0.2, policy=True)                       # the relay holds a policy command first
    t_state = time.monotonic()
    spin_for(3.0, code=OTHER, policy=True, proc=proc)
    exited = proc.poll() is not None
    spin_for(0.3)
    out = stop(proc)
    check("relay exited with status 1", exited and proc.returncode == 1, f"status {proc.returncode}")
    check("error logged", "wrong robot selected" in out)
    check("nothing published on lowcmd", len(received) == 0, f"{len(received)} messages")
    if not ok:
        print(out)
else:
    print(stop(proc))

# ---- 2, 3. simulator and the robot's own code ----
for k, (code, label) in enumerate(((0, "0 (simulator)"), (CODE, f"{CODE} ({ROBOT.name})")), start=2):
    print(f"\n[{k}/3] lowstate reports {label}")
    proc, up = start_relay()
    check("relay started and discovered", up)
    if not up:
        print(stop(proc))
        continue
    spin_for(0.2, policy=True)
    spin_for(1.5, code=code, policy=True, proc=proc)
    running = proc.poll() is None
    check("relay keeps running", running)
    t_sigint = time.monotonic()
    proc.send_signal(signal.SIGINT)                   # as Ctrl+C in a terminal
    spin_for(3.0, code=code, policy=True, proc=proc)
    exited = proc.poll() is not None
    spin_for(0.3)
    out = stop(proc)
    before = [m for t, m in received if t < t_sigint]
    fwd = [m for m in before if not is_final(m)]
    finals_before = [m for m in before if is_final(m)]
    finals_after = [m for t, m in received if t >= t_sigint and is_final(m)]
    check("commands forwarded", len(fwd) > 0, f"{len(fwd)} in 1.5 s")
    check("forwarded: type code, mode_pr 0, unused slots zeroed, CRC valid", all(forwarded_ok(m) for m in fwd))
    check("no zero-torque command before Ctrl+C", not finals_before, f"{len(finals_before)}")
    check("Ctrl+C: relay exited with status 0", exited and proc.returncode == 0, f"status {proc.returncode}")
    check("Ctrl+C: exactly one zero-torque command", len(finals_after) == 1, f"{len(finals_after)}")
    check("zero-torque command: type code, motors of the robot enabled, CRC valid", all(final_ok(m) for m in finals_after))
    if "Traceback" in out or not ok:
        print(out)
    check("no traceback in the relay output", "Traceback" not in out)

node.destroy_node()
rclpy.shutdown()
print(f"\n{'ALL PASS' if ok else 'SOME CHECKS FAILED'}")
sys.exit(0 if ok else 1)
