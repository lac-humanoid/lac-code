"""Stiffness control node — keyboard -> ROS2 topic (5-D stiffness vector).

Runs in a dedicated terminal. Reads single keystrokes from stdin (cbreak mode,
no Enter needed) and publishes the resulting 5-D stiffness vector on
``/lac/stiffness_cmd`` (``Float32MultiArray``). The inference node subscribes
and updates its internal stiffness command.

The 5 channels (order fixed, matching the policy's stiffness obs term):

    channel               default   range
    K_lin_{la,ra,to}      250       (10, 500)    linear stiffness: left arm / right arm / torso
    K_ang_{la,ra}         55        (10, 100)    angular stiffness: left arm / right arm

The angular range is capped at 100 because the training data's arm angular
stiffness spans K_ang in [10, 100] — letting the operator push above 100 would
put the policy out of distribution (the log-transform in obs_builder has no
in-code clamp).

Key bindings (terminal must have focus to receive keys):
  1, 2, 3, 4, 5     raise K_lin_la / K_lin_ra / K_lin_to / K_ang_la / K_ang_ra (x 1.25)
  q, w, e, r, t     lower the same 5 dims (/ 1.25)
  0                 reset to defaults [250, 250, 250, 55, 55]
  h                 print help / current state
  Esc or Ctrl+C     quit

Env var: LAC_STIFF_INIT="K_lin_la,K_lin_ra,K_lin_to,K_ang_la,K_ang_ra" boots at
exact values (e.g. values the x1.25 grid can't land on). The step keys still
move x1.25 from there; `0` resets to THIS init (not the generic default).
"""

from __future__ import annotations

import os
import sys
import termios
import tty

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


STIFFNESS_NAMES = ["K_lin_la", "K_lin_ra", "K_lin_to", "K_ang_la", "K_ang_ra"]
STIFFNESS_DEFAULT = [250.0, 250.0, 250.0, 55.0, 55.0]
_stiff_init_env = os.environ.get("LAC_STIFF_INIT", "").strip()
if _stiff_init_env:
    _vals = [float(x) for x in _stiff_init_env.replace(";", ",").split(",") if x.strip()]
    if len(_vals) == 5:
        STIFFNESS_DEFAULT = _vals
    else:
        raise ValueError(f"LAC_STIFF_INIT must have 5 comma-separated values, got {_stiff_init_env!r}")
STIFFNESS_LIMITS = [
    (10.0, 500.0), (10.0, 500.0), (10.0, 500.0),   # linear
    (10.0, 100.0), (10.0, 100.0),                  # angular (trained band)
]
STEP_FACTOR = 1.25

RAISE_KEYS = {"1": 0, "2": 1, "3": 2, "4": 3, "5": 4}
LOWER_KEYS = {"q": 0, "w": 1, "e": 2, "r": 3, "t": 4}
RESET_KEY = "0"
HELP_KEY = "h"
TOPIC = "/lac/stiffness_cmd"


def _print_help():
    print(
        "\n=== Stiffness keys (terminal must have focus) ===\n"
        "  1 2 3 4 5     raise K_lin_la / K_lin_ra / K_lin_to / K_ang_la / K_ang_ra (x1.25)\n"
        "  q w e r t     lower the same 5 dims (/1.25)\n"
        "  0             reset to defaults [250, 250, 250, 55, 55]\n"
        "  h             print this help + current state\n"
        "  Esc / Ctrl+C  quit\n"
        "  (K_lin range (10,500); K_ang range (10,100) = the trained band)\n",
        flush=True,
    )


def _format(state):
    return ", ".join(f"{STIFFNESS_NAMES[i]}={state[i]:.2f}" for i in range(len(state)))


class StiffnessControl(Node):
    def __init__(self):
        super().__init__("lac_stiffness_control")
        self.pub = self.create_publisher(Float32MultiArray, TOPIC, 10)
        self.state = list(STIFFNESS_DEFAULT)
        # Publish initial value so subscribers don't miss the boot value.
        self._publish()

    def _publish(self):
        msg = Float32MultiArray()
        msg.data = list(self.state)
        self.pub.publish(msg)
        print(f"[STIFF] {_format(self.state)}", flush=True)

    def handle_key(self, c: str) -> bool:
        """Return True to keep running, False to exit."""
        if c == "\x1b" or c == "\x03":  # Esc or Ctrl+C
            return False
        if c == HELP_KEY:
            _print_help()
            print(f"current: {_format(self.state)}", flush=True)
            return True
        if c == RESET_KEY:
            self.state = list(STIFFNESS_DEFAULT)
            self._publish()
            return True
        if c in RAISE_KEYS:
            i = RAISE_KEYS[c]
            lo, hi = STIFFNESS_LIMITS[i]
            self.state[i] = max(lo, min(hi, self.state[i] * STEP_FACTOR))
            self._publish()
            return True
        if c in LOWER_KEYS:
            i = LOWER_KEYS[c]
            lo, hi = STIFFNESS_LIMITS[i]
            self.state[i] = max(lo, min(hi, self.state[i] / STEP_FACTOR))
            self._publish()
            return True
        # Silent ignore for other keys
        return True


def _read_single_key() -> str:
    """Read a single keystroke from stdin in cbreak mode (no Enter, no echo)."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main(args=None):
    rclpy.init(args=args)
    node = StiffnessControl()
    _print_help()
    print(f"[STIFF] publishing on {TOPIC}", flush=True)
    print(f"[STIFF] initial: {_format(node.state)}", flush=True)

    try:
        while rclpy.ok():
            # Pump ROS callbacks briefly so that publish actually goes out
            rclpy.spin_once(node, timeout_sec=0)
            c = _read_single_key()
            if not node.handle_key(c):
                break
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
