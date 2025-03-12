from inputs import get_gamepad
import math
import threading


class XboxController(object):
    MAX_TRIG_VAL = math.pow(2, 8)
    MAX_JOY_VAL = math.pow(2, 15)

    def __init__(self):
        self.LeftJoystickY = 0
        self.LeftJoystickX = 0
        self.RightJoystickY = 0
        self.RightJoystickX = 0
        self.LeftTrigger = 0
        self.RightTrigger = 0
        self.LeftBumper = 0
        self.RightBumper = 0
        self.A = 0
        self.X = 0
        self.Y = 0
        self.B = 0
        self.LeftThumb = 0
        self.RightThumb = 0
        self.Select = 0
        self.Start = 0
        self.Mode = 0
        self.LeftDPad = 0
        self.RightDPad = 0
        self.UpDPad = 0
        self.DownDPad = 0

        self.x_vel = 2.0
        self.y_vel = 2.0
        self.yaw_vel = 2.0

        self.reset_button_pressed()
        self.events = None

        self._monitor_thread = threading.Thread(
            target=self._monitor_controller, args=()
        )
        self._monitor_thread.daemon = True
        self._monitor_thread.start()
        # self._monitor_controller()

    def reset_button_pressed(self):
        self.LeftBumper_pressed, self.RightBumper_pressed = False, False
        self.A_pressed, self.X_pressed, self.Y_pressed, self.B_pressed = (
            False,
            False,
            False,
            False,
        )
        (
            self.LeftDPad_pressed,
            self.RightDPad_pressed,
            self.UpDPad_pressed,
            self.DownDPad_pressed,
        ) = (
            False,
            False,
            False,
            False,
        )
        self.Start_pressed, self.Select_pressed, self.Mode_pressed = False, False, False

    def read(self):  # return the buttons/triggers that you care about in this method
        lx = self.LeftJoystickX
        ly = self.LeftJoystickY

        rx = self.RightJoystickX
        ry = self.RightJoystickY

        x_vel_command = self.x_vel * lx
        y_vel_command = self.y_vel * ly
        yaw_vel_command = self.yaw_vel * rx
        return [
            x_vel_command,
            y_vel_command,
            yaw_vel_command,
            self.Mode_pressed,
            self.Y_pressed,
        ]

    def _monitor_controller(self):
        while True:
            events = get_gamepad()
            self.events = events

            for event in events:
                if event.code == "ABS_Y":
                    self.LeftJoystickY = (
                        event.state / XboxController.MAX_JOY_VAL
                    )  # normalize between -1 and 1
                elif event.code == "ABS_X":
                    self.LeftJoystickX = (
                        event.state / XboxController.MAX_JOY_VAL
                    )  # normalize between -1 and 1
                elif event.code == "ABS_RY":
                    self.RightJoystickY = (
                        event.state / XboxController.MAX_JOY_VAL
                    )  # normalize between -1 and 1
                elif event.code == "ABS_RX":
                    self.RightJoystickX = (
                        event.state / XboxController.MAX_JOY_VAL
                    )  # normalize between -1 and 1
                elif event.code == "ABS_Z":
                    self.LeftTrigger = (
                        event.state / XboxController.MAX_TRIG_VAL
                    )  # normalize between 0 and 1
                elif event.code == "ABS_RZ":
                    self.RightTrigger = (
                        event.state / XboxController.MAX_TRIG_VAL
                    )  # normalize between 0 and 1
                elif event.code == "BTN_TL":
                    if not self.LeftBumper:
                        self.LeftBumper_pressed = True
                    self.LeftBumper = event.state
                elif event.code == "BTN_TR":
                    if not self.RightBumper:
                        self.RightBumper_pressed = True
                    self.RightBumper = event.state
                elif event.code == "BTN_SOUTH":
                    if not self.A:
                        self.A_pressed = True
                    self.A = event.state
                elif event.code == "BTN_WEST":
                    if not self.Y:
                        self.Y_pressed = True
                    self.Y = event.state  # previously switched with X
                elif event.code == "BTN_NORTH":
                    if not self.X:
                        self.X_pressed = True
                    self.X = event.state  # previously switched with Y
                elif event.code == "BTN_EAST":
                    if not self.B:
                        self.B_pressed = True
                    self.B = event.state
                elif event.code == "BTN_THUMBL":
                    self.LeftThumb = event.state
                elif event.code == "BTN_THUMBR":
                    self.RightThumb = event.state
                elif event.code == "BTN_SELECT":
                    if not self.Select:
                        self.Select_pressed = True
                    self.Select = event.state
                elif event.code == "BTN_START":
                    if not self.Start:
                        self.Start_pressed = True
                    self.Start = event.state
                elif event.code == "BTN_MODE":
                    if not self.Mode:
                        self.Mode_pressed = True
                    self.Mode = event.state
                elif event.code == "ABS_HAT0X":
                    if not self.LeftDPad:
                        self.LeftDPad_pressed = True
                    self.LeftDPad = event.state
                elif event.code == "BTN_TRIGGER_HAPPY2":
                    if not self.RightDPad:
                        self.RightDPad_pressed = True
                    self.RightDPad = event.state
                elif event.code == "BTN_TRIGGER_HAPPY3":
                    if not self.UpDPad:
                        self.UpDPad_pressed = True
                    self.UpDPad = event.state
                elif event.code == "BTN_TRIGGER_HAPPY4":
                    if not self.DownDPad:
                        self.DownDPad_pressed = True
                    self.DownDPad = event.state
                else:
                    pass


if __name__ == "__main__":
    joy = XboxController()
    while True:
        print(joy.read())
