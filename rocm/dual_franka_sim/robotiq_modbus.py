"""A Robotiq 2F-85 on a serial line, for a gripper that exists only in simulation.

RLinf's gripper driver (`rlinf.robotics.parts.end_effectors.grippers.robotiq.
RobotiqGripper`) talks Modbus RTU to the gripper over a serial device. This
module answers on a pseudo-terminal the way the gripper does, so that driver
runs unchanged: the robot configuration names the pseudo-terminal where the
real one names the USB serial adapter.

The registers are those of the Robotiq 2F-85 instruction manual (section
"Control", robot output and robot input registers):

* write (function 0x10) at 0x03E8: action request (`rACT` bit 0, `rGTO` bit 3),
  position request `rPR` (0 open ... 255 closed), speed `rSP`, force `rFR`;
* read (function 0x03 or 0x04) at 0x07D0: gripper status (`gACT`, `gGTO`,
  `gSTA`, `gOBJ`), fault, position request echo `gPR`, position `gPO`, current.

What the gripper does with a request is taken from the same manual
(2F-85 & 2F-140 Instruction Manual, 2026-03-17), and where the manual is
silent from Robotiq's support pages; each constant below names its place:

* the position it reports open and closed (`OPEN_POSITION`, `CLOSED_POSITION`);
* the force of its grip for the speed and force bytes (`grip_force_n`);
* the activation routine, during which `gSTA` is 1 (`_write_output_registers`);
* `rGTO` = 0 stops the fingers.

`gCU`, the motor current, is always reported as 0: the manual gives its unit
(10 mA) and no relation to the force.

What moves the fingers is the `GripperBody` the slave is given: the MuJoCo
gripper of the world (`robotiq_fingers.MujocoGripperBody`), or
`KinematicGripperBody` in the tests.
"""

from __future__ import annotations

import math
import os
import select
import threading
import tty
from pathlib import Path
from typing import Protocol

SLAVE_ID = 0x09
OUTPUT_REG_ADDR = 0x03E8
INPUT_REG_ADDR = 0x07D0
NUM_REGS = 3

R_ACT = 1 << 0
R_GTO = 1 << 3

# Stroke and speed range of the 2F-85 (instruction manual, specifications).
STROKE_M = 0.085
MIN_SPEED_M_S = 0.020
MAX_SPEED_M_S = 0.150
# The position `gPO` of a gripper with its original fingertips: about 3 when
# it is open and 229 when the fingertips are closed on each other, not 0 and
# 255. Robotiq, "Understanding Encoder Values on Robotiq Adaptive Grippers"
# (blog.robotiq.com/knowledge/encoder-bytes-adaptive-gripper): the activation
# assigns 0 and 255 to the mechanical stops, and open and closed then read
# "around 3 and 230"; Robotiq's support on dof.robotiq.com, discussions 682
# and 1175: the gripper opens to 2 or 3 to stay off the stop, and 229 is
# "the value for the fingers being completely closed in the parallel gripping
# mode". The states Pi0.5 was trained on agree: RLinf computes the opening as
# 0.085 m * (1 - gPO / 255), and the 99 % quantile of both gripper openings in
# the checkpoint's `norm_stats.json` is 0.0840 m, which is gPO 3.
OPEN_POSITION = 3
CLOSED_POSITION = 229
# The position the gripper reports counts as the requested one within this
# many register units.
ARRIVED_TOLERANCE = 3
# The activation routine closes and opens the fingers once ("the gripper will
# move to its maximum mechanical opening and closing position", same Robotiq
# page). Its speed is not published; this speed byte is an estimate.
ACTIVATION_SPEED = 128

# Grip force of the 2F-85 in newtons, instruction manual Fig. 4-4 ("Measured
# grip force according to speed & force setting for 60A durometer material":
# an aluminium fingertip on silicone of 60 Shore A, which is the pairing of a
# rubber fingertip and a hard dish). The chart draws one line per force
# setting with corners at the speed settings 0, 105 and 255; these are the
# heights of the corners, read off the chart's picture in the PDF by pixel,
# to 2 N. Where lines lie on each other the value is that of the line on top.
# Fig. 4-2 (steel on steel) gives 1 N less at the bytes RLinf closes with.
_FORCE_CHART_SPEEDS = (0, 105, 255)
_FORCE_CHART_N = {
    0: (25.0, 84.0, 207.0),
    1: (22.0, 84.0, 188.0),
    50: (25.0, 84.0, 201.0),
    100: (25.0, 84.0, 203.0),
    127: (25.0, 85.0, 208.0),
    128: (60.0, 86.0, 209.0),
    150: (71.0, 89.0, 211.0),
    200: (81.0, 91.0, 213.0),
    255: (95.0, 95.0, 215.0),
}


def crc16(data: bytes) -> int:
    """Modbus RTU checksum."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def speed_register_to_m_per_s(speed_register: int) -> float:
    """Speed at which the opening between the fingers changes, for a speed byte."""
    return MIN_SPEED_M_S + (MAX_SPEED_M_S - MIN_SPEED_M_S) * speed_register / 255


def speed_register_to_units_per_s(speed_register: int) -> float:
    """Finger speed in position-register units per second for a speed byte.

    The stroke of 85 mm lies between the positions the gripper reports open
    and closed.
    """
    travel = CLOSED_POSITION - OPEN_POSITION
    return travel * speed_register_to_m_per_s(speed_register) / STROKE_M


def grip_force_n(speed_register: int, force_register: int) -> float:
    """Force with which the fingers press an object, for the speed and force bytes."""

    def at_speed(corners: tuple[float, float, float]) -> float:
        speeds = _FORCE_CHART_SPEEDS
        upper = 1 if speed_register <= speeds[1] else 2
        share = (speed_register - speeds[upper - 1]) / (speeds[upper] - speeds[upper - 1])
        return corners[upper - 1] + share * (corners[upper] - corners[upper - 1])

    settings = sorted(_FORCE_CHART_N)
    above = next(s for s in settings if s >= force_register)
    below = max(s for s in settings if s <= force_register)
    low, high = at_speed(_FORCE_CHART_N[below]), at_speed(_FORCE_CHART_N[above])
    if above == below:
        return low
    return low + (high - low) * (force_register - below) / (above - below)


class GripperBody(Protocol):
    """The fingers the slave commands and reads."""

    def activate(self) -> None:
        """Run the activation routine: close and open the fingers once."""

    def is_activating(self) -> bool:
        """Whether the activation routine is still running."""

    def set_goal(self, position: int, speed: int, force: int) -> None:
        """Go to `position` (`OPEN_POSITION` ... `CLOSED_POSITION`) with the given bytes."""

    def stop(self) -> None:
        """Stay where the fingers are."""

    def position(self) -> int:
        """Measured finger position, as the gripper reports it in `gPO`."""

    def is_moving(self) -> bool:
        """Whether the fingers are still moving."""


class KinematicGripperBody:
    """Fingers without physics: they go to the goal at the commanded speed.

    `advance(seconds)` moves them; a test calls it in place of a clock.
    `blocked_at` stands for an object between the fingers.
    """

    def __init__(self) -> None:
        self._goal = OPEN_POSITION
        self._speed = 0
        self._position = float(OPEN_POSITION)
        self._moving = False
        # Goals of the activation routine that are still to be reached.
        self._routine: list[int] = []
        self.blocked_at: int | None = None

    def activate(self) -> None:
        self._routine = [CLOSED_POSITION, OPEN_POSITION]

    def is_activating(self) -> bool:
        return bool(self._routine)

    def set_goal(self, position: int, speed: int, force: int) -> None:
        self._goal = position
        self._speed = speed
        self._moving = True

    def stop(self) -> None:
        self._goal = self.position()
        self._moving = False

    def position(self) -> int:
        return int(round(self._position))

    def is_moving(self) -> bool:
        return self._moving or bool(self._routine)

    def advance(self, seconds: float) -> None:
        while self._routine and seconds > 0:
            rate = speed_register_to_units_per_s(ACTIVATION_SPEED)
            needed = abs(self._routine[0] - self._position) / rate
            if needed > seconds:
                self._position += math.copysign(rate * seconds, self._routine[0] - self._position)
                return
            self._position = float(self._routine.pop(0))
            seconds -= needed
        limit = self._goal
        if self.blocked_at is not None and self._goal > self.blocked_at:
            limit = max(self.blocked_at, self.position())
        step = speed_register_to_units_per_s(self._speed) * seconds
        if abs(limit - self._position) <= step:
            self._position = float(limit)
            self._moving = False
        else:
            self._position += step if limit > self._position else -step


class RobotiqModbusSlave:
    """Answers one gripper's Modbus RTU requests on a pseudo-terminal."""

    def __init__(self, body: GripperBody, link_path: str | Path) -> None:
        self._body = body
        self._link_path = Path(link_path)
        self._master_fd: int | None = None
        self._slave_fd: int | None = None
        self._thread: threading.Thread | None = None
        self._stop_r, self._stop_w = os.pipe()
        self._buffer = b""

        self._activated = False
        self._go_to = False
        self._requested = 0
        self._goal: tuple[int, int, int] | None = None
        self._closing = False
        self.requests_served = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> Path:
        """Open the pseudo-terminal and link it at `link_path`."""
        self._master_fd, self._slave_fd = os.openpty()
        # The driver's bytes must arrive as sent: no echo, no line discipline.
        tty.setraw(self._slave_fd)
        tty.setraw(self._master_fd)
        self._link_path.parent.mkdir(parents=True, exist_ok=True)
        if self._link_path.is_symlink() or self._link_path.exists():
            self._link_path.unlink()
        self._link_path.symlink_to(os.ttyname(self._slave_fd))
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        return self._link_path

    def stop(self) -> None:
        os.write(self._stop_w, b"x")
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        for fd in (self._master_fd, self._slave_fd, self._stop_r, self._stop_w):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if self._link_path.is_symlink():
            self._link_path.unlink()

    # ------------------------------------------------------------------
    # Serial line
    # ------------------------------------------------------------------

    def _serve(self) -> None:
        while True:
            readable, _, _ = select.select([self._master_fd, self._stop_r], [], [])
            if self._stop_r in readable:
                return
            try:
                chunk = os.read(self._master_fd, 256)
            except OSError:
                # No driver has the line open. The next open delivers bytes.
                continue
            self._buffer += chunk
            for reply in self._take_frames():
                os.write(self._master_fd, reply)

    def _take_frames(self) -> list[bytes]:
        """Cut complete requests off the buffer and return their replies."""
        replies = []
        while True:
            frame = self._next_frame()
            if frame is None:
                return replies
            reply = self.handle_frame(frame)
            if reply is not None:
                replies.append(reply)

    def _next_frame(self) -> bytes | None:
        buf = self._buffer
        while buf:
            if len(buf) < 2:
                break
            function = buf[1]
            if function in (0x03, 0x04):
                length = 8
            elif function == 0x10:
                if len(buf) < 7:
                    break
                length = 9 + buf[6]
            else:
                # Not the start of a request this gripper knows: resynchronise.
                buf = buf[1:]
                continue
            if len(buf) < length:
                break
            frame = buf[:length]
            if crc16(frame[:-2]) != int.from_bytes(frame[-2:], "little"):
                buf = buf[1:]
                continue
            self._buffer = buf[length:]
            return frame
        self._buffer = buf
        return None

    # ------------------------------------------------------------------
    # Registers
    # ------------------------------------------------------------------

    def handle_frame(self, frame: bytes) -> bytes | None:
        """Reply to one request with a valid checksum, or None when it is not ours."""
        if frame[0] != SLAVE_ID:
            return None
        function = frame[1]
        address = int.from_bytes(frame[2:4], "big")
        count = int.from_bytes(frame[4:6], "big")
        self.requests_served += 1
        if function == 0x10 and address == OUTPUT_REG_ADDR and count == NUM_REGS:
            values = [
                int.from_bytes(frame[7 + 2 * i : 9 + 2 * i], "big") for i in range(count)
            ]
            self._write_output_registers(*values)
            body = frame[:6]
        elif function in (0x03, 0x04) and address == INPUT_REG_ADDR and count == NUM_REGS:
            registers = self.input_registers()
            payload = b"".join(r.to_bytes(2, "big") for r in registers)
            body = bytes([SLAVE_ID, function, len(payload)]) + payload
        else:
            # Exception 0x02, illegal data address.
            body = bytes([SLAVE_ID, function | 0x80, 0x02])
        return body + crc16(body).to_bytes(2, "little")

    def _write_output_registers(self, reg0: int, reg1: int, reg2: int) -> None:
        action = (reg0 >> 8) & 0xFF
        activate = bool(action & R_ACT)
        if activate and not self._activated:
            # Manual, rACT: "the gripper will begin movement to complete its
            # activation feature".
            self._body.activate()
        go_to = activate and bool(action & R_GTO)
        if go_to:
            self._requested = reg1 & 0xFF
            # The fingers go as far as they can: not onto the stop when they
            # open, and not beyond each other when they close.
            position = min(max(self._requested, OPEN_POSITION), CLOSED_POSITION)
            goal = (position, (reg2 >> 8) & 0xFF, reg2 & 0xFF)
            # The registers hold a state: written again unchanged, they start
            # nothing new.
            if goal != self._goal or not self._go_to:
                self._closing = position >= self._body.position()
                self._goal = goal
                self._body.set_goal(*goal)
        elif self._go_to or (self._activated and not activate):
            # Manual, rGTO: "0x0 - Stop".
            self._goal = None
            self._body.stop()
        self._activated = activate
        self._go_to = go_to

    def input_registers(self) -> tuple[int, int, int]:
        position = max(0, min(255, self._body.position()))
        g_act = 1 if self._activated else 0
        g_gto = 1 if self._go_to else 0
        # Manual, gSTA: 0 in reset, 1 activation in progress, 3 activation completed.
        if not self._activated:
            g_sta = 0
        elif self._body.is_activating():
            g_sta = 1
        else:
            g_sta = 3
        if g_sta != 3 or self._goal is None:
            g_obj = 0
        elif abs(position - self._goal[0]) <= ARRIVED_TOLERANCE:
            g_obj = 3
        elif self._body.is_moving():
            g_obj = 0
        else:
            # Stopped before the requested position: an object is in the way.
            g_obj = 2 if self._closing else 1
        status = g_act | (g_gto << 3) | (g_sta << 4) | (g_obj << 6)
        return (status << 8, self._requested & 0xFF, (position << 8) | 0)
