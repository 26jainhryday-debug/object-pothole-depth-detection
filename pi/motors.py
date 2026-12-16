"""Sends drive commands from the Raspberry Pi to the ESP32 over USB."""


class Motors:
    """Speeds are -100 to 100. Call drive() in every loop: the ESP32 stops the
    car by itself if it hears nothing for one second."""

    def __init__(self, port, baud=115200):
        import serial
        self.link = serial.Serial(port, baud, timeout=0, write_timeout=0.2)

    def drive(self, left, right):
        left, right = (max(-100, min(100, int(v))) for v in (left, right))
        self.link.write(f"M {left} {right}\n".encode())
        self.link.reset_input_buffer()      # replies are only for testing by hand

    def stop(self):
        self.drive(0, 0)

    def close(self):
        self.stop()
        self.link.flush()
        self.link.close()


class NoMotors:
    """Used with --no-motors, to test the camera part on a desk."""

    def drive(self, left, right):
        pass

    def stop(self):
        pass

    def close(self):
        pass
