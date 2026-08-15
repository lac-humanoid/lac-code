import struct


def parse_remote_controller_data(buffer):
    # Unpack the first 24 bytes: header (2), buttons (2), axes (4 * 5)
    _, button_state, Lx, Rx, Ry, _, Ly = struct.unpack('<2sH5f', buffer[:24])

    # Convert buttons from a 16-bit integer to individual flags
    state = {
        'R1': bool(button_state & (1 << 0)),
        'L1': bool(button_state & (1 << 1)),
        'start': bool(button_state & (1 << 2)),
        'select': bool(button_state & (1 << 3)),
        'R2': bool(button_state & (1 << 4)),
        'L2': bool(button_state & (1 << 5)),
        'F1': bool(button_state & (1 << 6)),
        'F3': bool(button_state & (1 << 7)),
        'A': bool(button_state & (1 << 8)),
        'B': bool(button_state & (1 << 9)),
        'X': bool(button_state & (1 << 10)),
        'Y': bool(button_state & (1 << 11)),
        'up': bool(button_state & (1 << 12)),
        'right': bool(button_state & (1 << 13)),
        'down': bool(button_state & (1 << 14)),
        'left': bool(button_state & (1 << 15)),
    }

    # Include analog stick data
    state.update({'Lx': Lx, 'Rx': Rx, 'Ry': Ry, 'Ly': Ly})

    return state


class Button:
    def __init__(self):
        self.pressed = False
        self.on_press = False
        self.on_release = False
        self.latch = False

    def update(self, state):
        self.on_press = state and not self.pressed
        self.on_release = not state and self.pressed
        self.pressed = state
        self.latch = self.latch or self.on_press

    def reset_latch(self):
        self.latch = False


class RemoteController:
    def __init__(self, smooth=0.03, dead_zone=0.01):
        # Axes
        self.Lx = 0.0
        self.Rx = 0.0
        self.Ry = 0.0
        self.Ly = 0.0

        # Axes smoothing
        self.smooth = smooth
        self.dead_zone = dead_zone

        # Buttons
        self.L1 = Button()
        self.L2 = Button()
        self.R1 = Button()
        self.R2 = Button()
        self.A = Button()
        self.B = Button()
        self.X = Button()
        self.Y = Button()
        self.up = Button()
        self.down = Button()
        self.left = Button()
        self.right = Button()
        self.select = Button()
        self.F1 = Button()
        self.F3 = Button()
        self.start = Button()

    def update(self, key_data):
        # Update axes
        self.Lx = self.Lx * (1 - self.smooth) + (0.0 if abs(key_data['Lx']) < self.dead_zone else key_data['Lx']) * self.smooth
        self.Rx = self.Rx * (1 - self.smooth) + (0.0 if abs(key_data['Rx']) < self.dead_zone else key_data['Rx']) * self.smooth
        self.Ry = self.Ry * (1 - self.smooth) + (0.0 if abs(key_data['Ry']) < self.dead_zone else key_data['Ry']) * self.smooth
        self.Ly = self.Ly * (1 - self.smooth) + (0.0 if abs(key_data['Ly']) < self.dead_zone else key_data['Ly']) * self.smooth

        # Update buttons
        self.L1.update(key_data['L1'])
        self.L2.update(key_data['L2'])
        self.R1.update(key_data['R1'])
        self.R2.update(key_data['R2'])
        self.A.update(key_data['A'])
        self.B.update(key_data['B'])
        self.X.update(key_data['X'])
        self.Y.update(key_data['Y'])
        self.up.update(key_data['up'])
        self.down.update(key_data['down'])
        self.left.update(key_data['left'])
        self.right.update(key_data['right'])
        self.select.update(key_data['select'])
        self.F1.update(key_data['F1'])
        self.F3.update(key_data['F3'])
        self.start.update(key_data['start'])

    def reset_latches(self):
        # Reset all button latches
        self.L1.reset_latch()
        self.L2.reset_latch()
        self.R1.reset_latch()
        self.R2.reset_latch()
        self.A.reset_latch()
        self.B.reset_latch()
        self.X.reset_latch()
        self.Y.reset_latch()
        self.up.reset_latch()
        self.down.reset_latch()
        self.left.reset_latch()
        self.right.reset_latch()
        self.select.reset_latch()
        self.F1.reset_latch()
        self.F3.reset_latch()
        self.start.reset_latch()


# Usage example
if __name__ == '__main__':
    # Example 40-byte buffer (mock data)
    mock_buffer = bytes([0xAA, 0xBB, 0x01, 0x02] + [0x00] * 36)

    # Parse the buffer
    controller = RemoteController()
    parsed_data = parse_remote_controller_data(mock_buffer)
    controller.update(parsed_data)

    # Print the parsed values
    print("Parsed Remote Controller State:")
    print(f"Lx: {controller.Lx}, Rx: {controller.Rx}, Ry: {controller.Ry}, Ly: {controller.Ly}")
    print(f"A: {controller.A.pressed}, B: {controller.B.pressed}")
