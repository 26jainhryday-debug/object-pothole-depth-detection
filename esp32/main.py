# ESP32 motor controller (MicroPython).
# In Thonny, save this file on the ESP32 as main.py. It then starts by itself.
#
# Reads lines from USB:   M <left> <right>     speeds from -100 to 100
# Stops the motors if no command arrives for one second.
#
# Written for an L298N driver: both left motors on channel A, both right motors
# on channel B. Remove the ENA and ENB jumpers and wire those pins as below.
# CHANGE THE PIN NUMBERS if your wiring is different.
import sys
import time

import uselect
from machine import PWM, Pin

LEFT = (25, 26, 27)      # ENA, IN1, IN2
RIGHT = (13, 32, 33)     # ENB, IN3, IN4
TIMEOUT_MS = 1000
MIN_DUTY = 30            # percent; below this the motors hum but do not turn


class Side:
    def __init__(self, en, a, b):
        self.a, self.b = Pin(a, Pin.OUT, value=0), Pin(b, Pin.OUT, value=0)
        self.pwm = PWM(Pin(en), freq=1000, duty_u16=0)

    def set(self, speed):
        self.a.value(1 if speed > 0 else 0)
        self.b.value(1 if speed < 0 else 0)
        power = abs(speed)
        if power:
            power = MIN_DUTY + power * (100 - MIN_DUTY) // 100
        self.pwm.duty_u16(power * 65535 // 100)


def parse(line):
    """'M 40 -40' -> (40, -40). Returns None for anything else."""
    part = line.split()
    if len(part) != 3 or part[0] != "M":
        return None
    try:
        return tuple(max(-100, min(100, int(p))) for p in part[1:])
    except ValueError:
        return None


def run():
    left, right = Side(*LEFT), Side(*RIGHT)
    poll = uselect.poll()
    poll.register(sys.stdin, uselect.POLLIN)
    line, heard, moving = "", time.ticks_ms(), False
    try:
        while True:
            if poll.poll(20):
                c = sys.stdin.read(1)
                if c in "\r\n":
                    speeds = parse(line)
                    line = ""
                    if speeds:
                        left.set(speeds[0])
                        right.set(speeds[1])
                        heard, moving = time.ticks_ms(), speeds != (0, 0)
                        print("OK")
                elif len(line) < 20:
                    line += c
                else:
                    line = ""            # too long: not a command
            if moving and time.ticks_diff(time.ticks_ms(), heard) > TIMEOUT_MS:
                left.set(0)
                right.set(0)
                moving = False
                print("TIMEOUT")
    finally:
        left.set(0)
        right.set(0)


if __name__ == "__main__":
    run()
