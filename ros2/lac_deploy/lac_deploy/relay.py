"""500 Hz LowCmd relay with emergency stop and watchdog.

Sits between the inference node and the robot/simulator:

  /lac/low_cmd (from inference, 50 Hz)  -->  lowcmd (to robot, relayed at 500 Hz)

Safety features:
  * R2 on the gamepad = emergency stop: the relay exits its loop and publishes
    a final command with kp=0 and kd=0 on every joint (zero torque -> rag-doll).
    Ctrl+C ends the relay the same way.
  * 200 ms watchdog on BOTH /lac/low_cmd and lowstate: if either stream stalls,
    the relay stops forwarding and sends the same final command.
  * SDK slots with no joint of the selected robot (``LAC_ROBOT``; on the 23-DoF G1
    slots 13/14/20/21 and 27+, on the 29-DoF G1 slots 29+) are zeroed on every
    forwarded command.
  * The robot type code (``mode_machine``) is set from the robot specification. A real
    robot reports its own code in lowstate (the simulator reports 0). If it differs from
    the selected robot's, the relay forwards nothing, logs an error and exits with status 1.
"""

import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from rclpy.duration import Duration
from rclpy.signals import SignalHandlerOptions

from unitree_hg.msg import LowState, LowCmd, MotorCmd

from .crc import CRC
from .remote_controller import RemoteController, parse_remote_controller_data
from .robot import NUM_LOWCMD_SLOTS, inactive_sdk_slots, load_robot


crc = CRC()

NODE_FREQUENCY_HZ = 500.0


class Relay(Node):
    def __init__(self, robot=None):
        super().__init__('lac_relay')

        self.robot = load_robot(robot)
        if self.robot.sdk_mode_machine is None:
            raise RuntimeError(f"robot spec {self.robot.name!r} has no sdk_mode_machine")
        self.mode_machine = self.robot.sdk_mode_machine
        self.inactive_slots = inactive_sdk_slots(self.robot)
        self.wrong_robot = False  # lowstate reported another robot type: forward nothing, exit
        self.forwarded = False    # at least one command was sent to the robot

        # QoS profiles
        qos_profile_low_state = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        qos_profile_policy_cmd = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=1)
        qos_profile_low_cmd = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.VOLATILE,
            lifespan=Duration(seconds=0.04),  # Two policy steps
            depth=1,
        )

        # Subscribers
        self.low_state_sub = self.create_subscription(LowState, "lowstate", self.low_state_cb, qos_profile=qos_profile_low_state)
        self.policy_cmd_sub = self.create_subscription(LowCmd, "/lac/low_cmd", self.policy_cmd_cb, qos_profile=qos_profile_policy_cmd)

        # Publishers
        self.low_cmd_pub = self.create_publisher(LowCmd, 'lowcmd', qos_profile=qos_profile_low_cmd)

        # Remote controller state
        self.remote_controller = RemoteController()
        self.emergency_stop = False

        # Working variables
        self.policy_cmd_msg = None

        self.watchdog_timeout = 0.2  # s
        self.last_policy_cmd_time = None
        self.last_low_state_time = None

        self.get_logger().info(f"Robot: {self.robot.name} (mode_machine {self.mode_machine})")
        self.get_logger().info("Initialization complete")
        self.get_logger().info("Emergency stop is R2")

    def low_state_cb(self, msg: LowState):
        # A real robot reports its type code; the simulator leaves it at 0. On a robot of
        # another type nothing is forwarded and the relay exits (see main). The check runs
        # before the watchdog timer is set, and forwarding needs that timer, so a robot that
        # reports the wrong code from the start never receives a command.
        if msg.mode_machine not in (0, self.mode_machine):
            if not self.wrong_robot:
                self.wrong_robot = True
                self.policy_cmd_msg = None
                self.get_logger().error(
                    f"Robot reports mode_machine {msg.mode_machine}, but LAC_ROBOT={self.robot.name} "
                    f"expects {self.mode_machine}: wrong robot selected. Nothing is forwarded; exiting."
                )
            return

        # Update watchdog timer
        self.last_low_state_time = self.get_clock().now()

        # Parse and update wireless remote controller state
        parsed_data = parse_remote_controller_data(msg.wireless_remote)
        self.remote_controller.update(parsed_data)

        if self.remote_controller.R2.pressed:
            self.emergency_stop = True
            self.policy_cmd_msg = None
            self.get_logger().info("Emergency stop - turning off lac_relay!")

    def policy_cmd_cb(self, msg: LowCmd):
        if self.wrong_robot:
            return

        # Update watchdog timer
        self.last_policy_cmd_time = self.get_clock().now()

        self.policy_cmd_msg = msg

        # Prepare for publishing
        self.policy_cmd_msg.mode_pr = 0  # Pitch/roll ankle mode
        self.policy_cmd_msg.mode_machine = self.mode_machine  # robot type code

        for i in self.inactive_slots:
            self.policy_cmd_msg.motor_cmd[i] = MotorCmd(q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=0.0, mode=0, reserve=0)  # Turn off non-existing joints

        # Update CRC
        self.policy_cmd_msg.crc = crc.Crc(self.policy_cmd_msg)

    def relay_low_cmd(self):
        if self.wrong_robot or self.policy_cmd_msg is None:
            return

        # Watchdog
        if self.last_policy_cmd_time is None or self.last_low_state_time is None:
            return

        time_now = self.get_clock().now()
        time_elapsed_policy_cmd = (time_now - self.last_policy_cmd_time).nanoseconds / 1e9
        time_elapsed_low_state = (time_now - self.last_low_state_time).nanoseconds / 1e9

        if time_elapsed_policy_cmd > self.watchdog_timeout or time_elapsed_low_state > self.watchdog_timeout:
            self.emergency_stop = True
            self.policy_cmd_msg = None
            self.get_logger().error(f"Watchdog - /lac/low_cmd {time_elapsed_policy_cmd} - /lowstate {time_elapsed_low_state}")
            return

        self.low_cmd_pub.publish(self.policy_cmd_msg)
        self.forwarded = True

    def publish_damping_low_cmd(self):
        damping_cmd = LowCmd()
        damping_cmd.mode_pr = 0  # Pitch/roll ankle mode
        damping_cmd.mode_machine = self.mode_machine  # robot type code

        motor_cmds = []
        for i in range(NUM_LOWCMD_SLOTS):
            motor_cmd = MotorCmd(q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=0.0, mode=1, reserve=0)
            if i in self.inactive_slots:
                motor_cmd.mode = 0
                motor_cmd.kd = 0.0
            motor_cmds.append(motor_cmd)

        damping_cmd.motor_cmd = motor_cmds.copy()
        damping_cmd.crc = crc.Crc(damping_cmd)

        self.low_cmd_pub.publish(damping_cmd)


def main(args=None):
    # No rclpy SIGINT handler: Ctrl+C raises KeyboardInterrupt while the ROS context is still
    # valid, so the final damping command below can still be published.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = Relay()

    loop_dt = 1.0 / NODE_FREQUENCY_HZ

    try:
        while rclpy.ok():
            loop_start = time.monotonic()

            rclpy.spin_once(node, timeout_sec=0)

            if node.emergency_stop or node.wrong_robot:
                break

            node.relay_low_cmd()

            elapsed = time.monotonic() - loop_start
            time.sleep(max(0, loop_dt - elapsed))
    except KeyboardInterrupt:
        pass

    # On a robot of another type that never received a command, send nothing on the way out
    # either. Otherwise (normal exit, or a type code that changed after commands were sent)
    # end with the zero-torque command.
    if not (node.wrong_robot and not node.forwarded):
        node.publish_damping_low_cmd()

    node.destroy_node()
    rclpy.shutdown()
    if node.wrong_robot:
        sys.exit(1)


if __name__ == '__main__':
    main()
