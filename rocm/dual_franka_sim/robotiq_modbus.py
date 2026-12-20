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

What moves the fingers is the `GripperBody` the slave is given: the MuJoCo
gripper of the world, or `KinematicGripperBody` in the tests.
"""

from __future__ import annotations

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
# Position the gripper reports at the two ends of the stroke. Robotiq,
# "Understanding Encoder Values on Robotiq Adaptive Grippers": a 2F-85 reads
# "around 3 and 230"; the states of RPent's Pi0.5 checkpoint
# (`id_0/norm_stats.json`) have their 99 % quantile at an opening of 0.0840 m,
# which is position 3 in RLinf's driver.
OPEN_POSITION = 3
CLOSED_POSITION = 229
# The position the gripper reports counts as the requested one within this
# many register units.
ARRIVED_TOLERANCE = 3


def crc16(data: bytes) -> int:
    """Modbus RTU checksum."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def speed_register_to_units_per_s(speed_register: int) -> float:
    """Finger speed in position-register units per second for a speed byte."""
    speed_m_s = MIN_SPEED_M_S + (MAX_SPEED_M_S - MIN_SPEED_M_S) * speed_register / 255
    return (CLOSED_POSITION - OPEN_POSITION) * speed_m_s / STROKE_M


class GripperBody(Protocol):
    """The fingers the slave commands and reads."""

    def set_goal(self, position: int, speed: int, force: int) -> None:
        """Go to `position` (0 open ... 255 closed) with the given bytes."""

    def position(self) -> int:
        """Measured finger position, 0 open ... 255 closed."""

    def is_moving(self) -> bool:
        """Whether the fingers are still moving."""


class KinematicGripperBody:
    """Fingers without physics: they go to the goal at the commanded speed.

    `advance(seconds)` moves them; a test calls it in place of a clock.
    `blocked_at` stands for an object between the fingers.
    """

    def __init__(self) -> None:
        self._goal = 0
        self._speed = 0
        self._position = 0.0
        self._moving = False
        self.blocked_at: int | None = None

    def set_goal(self, position: int, speed: int, force: int) -> None:
        self._goal = position
        self._speed = speed
        self._moving = True

    def position(self) -> int:
        return int(round(self._position))

    def is_moving(self) -> bool:
        return self._moving

    def advance(self, seconds: float) -> None:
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
        self._activated = bool(action & R_ACT)
        self._go_to = bool(action & R_GTO)
        if self._activated and self._go_to:
            requested = reg1 & 0xFF
            self._closing = requested >= self._body.position()
            self._requested = requested
            self._body.set_goal(requested, (reg2 >> 8) & 0xFF, reg2 & 0xFF)

    def input_registers(self) -> tuple[int, int, int]:
        position = max(0, min(255, self._body.position()))
        g_act = 1 if self._activated else 0
        g_gto = 1 if self._go_to else 0
        g_sta = 3 if self._activated else 0
        if not (self._activated and self._go_to):
            g_obj = 0
        elif abs(position - self._requested) <= ARRIVED_TOLERANCE:
            g_obj = 3
        elif self._body.is_moving():
            g_obj = 0
        else:
            # Stopped before the requested position: an object is in the way.
            g_obj = 2 if self._closing else 1
        status = g_act | (g_gto << 3) | (g_sta << 4) | (g_obj << 6)
        return (status << 8, self._requested & 0xFF, (position << 8) | 0)
