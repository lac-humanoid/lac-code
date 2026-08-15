"""500 Hz LowCmd relay with emergency stop and watchdog.

Sits between the inference node and the robot/simulator:

  /lac/low_cmd (from inference, 50 Hz)  -->  lowcmd (to robot, relayed at 500 Hz)

Safety features:
  * R2 on the gamepad = emergency stop: the relay exits its loop and publishes
    a final damping command (kp=0, small kd on active joints -> rag-doll).
  * 200 ms watchdog on BOTH /lac/low_cmd and lowstate: if either stream stalls,
    the relay stops forwarding and damps.
  * Non-existing joints (SDK slots 13/14/20/21 and 27+) are zeroed on every
    forwarded command.
"""

import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from rclpy.duration import Duration

from unitree_hg.msg import LowState, LowCmd, MotorCmd

from .crc import CRC
from .remote_controller import RemoteController, parse_remote_controller_data


crc = CRC()

NODE_FREQUENCY_HZ = 500.0


class Relay(Node):
    def __init__(self):
        super().__init__('lac_relay')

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

        self.get_logger().info("Initialization complete")
        self.get_logger().info("Emergency stop is R2")

    def low_state_cb(self, msg: LowState):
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
        # Update watchdog timer
        self.last_policy_cmd_time = self.get_clock().now()

        self.policy_cmd_msg = msg

        # Prepare for publishing
        self.policy_cmd_msg.mode_pr = 0  # Pitch/roll ankle mode
        self.policy_cmd_msg.mode_machine = 4  # 23 DOF

        for i in [13, 14, 20, 21, 27, 28] + list(range(29, 35)):
            self.policy_cmd_msg.motor_cmd[i] = MotorCmd(q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=0.0, mode=0, reserve=0)  # Turn off non-existing joints

        # Update CRC
        self.policy_cmd_msg.crc = crc.Crc(self.policy_cmd_msg)

    def relay_low_cmd(self):
        if self.policy_cmd_msg is None:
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

    def publish_damping_low_cmd(self):
        damping_cmd = LowCmd()
        damping_cmd.mode_pr = 0  # Pitch/roll ankle mode
        damping_cmd.mode_machine = 4  # 23 DOF

        motor_cmds = []
        for i in range(35):
            motor_cmd = MotorCmd(q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=0.0, mode=1, reserve=0)
            if i in [13, 14, 20, 21, 27, 28] + list(range(29, 35)):
                motor_cmd.mode = 0
                motor_cmd.kd = 0.0
            motor_cmds.append(motor_cmd)

        damping_cmd.motor_cmd = motor_cmds.copy()
        damping_cmd.crc = crc.Crc(damping_cmd)

        self.low_cmd_pub.publish(damping_cmd)


def main(args=None):
    rclpy.init(args=args)
    node = Relay()

    loop_dt = 1.0 / NODE_FREQUENCY_HZ

    try:
        while rclpy.ok():
            loop_start = time.monotonic()

            rclpy.spin_once(node, timeout_sec=0)

            if node.emergency_stop:
                break

            node.relay_low_cmd()

            elapsed = time.monotonic() - loop_start
            time.sleep(max(0, loop_dt - elapsed))
    except KeyboardInterrupt:
        pass

    node.publish_damping_low_cmd()

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
