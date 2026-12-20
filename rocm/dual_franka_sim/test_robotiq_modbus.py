"""Tests of robotiq_modbus.py with RLinf's own Robotiq driver as the client.

The driver is the one the real robot uses, unchanged: it opens the
pseudo-terminal with pymodbus and pyserial and runs its activation sequence.
The fingers are `KinematicGripperBody`; the tests move them with
`advance(seconds)` in place of a clock. While the driver connects, `connect`
moves them, because the driver waits there for the end of the gripper's
activation routine.

Run from RPent's directory::

    .venv-dual-franka/bin/python -m pytest rocm/dual_franka_sim/test_robotiq_modbus.py -v -p no:cacheprovider
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import robotiq_modbus  # noqa: E402
from rlinf.robotics.parts.end_effectors.grippers.robotiq import (  # noqa: E402
    RobotiqGripper,
)


@pytest.fixture
def line(tmp_path):
    body = robotiq_modbus.KinematicGripperBody()
    slave = robotiq_modbus.RobotiqModbusSlave(body, tmp_path / "gripper")
    port = slave.start()
    gripper = RobotiqGripper(port=str(port))
    try:
        yield body, slave, gripper
    finally:
        if gripper.is_connected:
            gripper.disconnect()
        slave.stop()


def connect(body, gripper) -> None:
    """Let the driver activate the gripper while a clock moves the fingers."""
    connected = threading.Event()

    def clock():
        # `wait` is the clock's tick: 10 ms in which the fingers move 50 ms.
        while not connected.wait(0.01):
            body.advance(0.05)

    thread = threading.Thread(target=clock, daemon=True)
    thread.start()
    try:
        gripper.connect()
    finally:
        connected.set()
        thread.join()


OPEN_M = 0.085 * (1 - robotiq_modbus.OPEN_POSITION / 255)
CLOSED_M = 0.085 * (1 - robotiq_modbus.CLOSED_POSITION / 255)
ACT = robotiq_modbus.R_ACT << 8
GO = (robotiq_modbus.R_ACT | robotiq_modbus.R_GTO) << 8


def status(slave) -> dict:
    byte = slave.input_registers()[0] >> 8
    return {
        "gGTO": (byte >> 3) & 1,
        "gSTA": (byte >> 4) & 3,
        "gOBJ": (byte >> 6) & 3,
        "gPO": slave.input_registers()[2] >> 8,
    }


def test_crc16_of_the_manual_activation_request():
    # Robotiq 2F-85 instruction manual, Modbus RTU example "clear rACT":
    # 09 10 03 E8 00 03 06 00 00 00 00 00 00 73 30.
    request = bytes.fromhex("091003E8000306000000000000")
    assert robotiq_modbus.crc16(request).to_bytes(2, "little").hex() == "7330"


def test_driver_activates_and_reads_an_open_gripper(line):
    body, slave, gripper = line
    connect(body, gripper)
    assert gripper.is_ready()
    # Open, the gripper reports position 3, which the driver reads as 84 mm.
    assert gripper.position == pytest.approx(OPEN_M)
    assert OPEN_M == pytest.approx(0.0840)
    assert slave.requests_served >= 3


def test_activation_closes_and_opens_the_fingers_and_reports_it(line):
    body, slave, gripper = line
    slave._write_output_registers(0, 0, 0)
    assert status(slave)["gSTA"] == 0  # in reset
    slave._write_output_registers(ACT, 0, 0)
    seen = []
    for _ in range(1000):
        assert status(slave)["gSTA"] == (1 if body.is_activating() else 3)
        seen.append(status(slave)["gPO"])
        body.advance(0.005)
    # The routine went to the closed end and came back, and then ended. In
    # 5 ms the fingers move 1.1 positions, so a reading can miss the end by 1.
    assert max(seen) >= robotiq_modbus.CLOSED_POSITION - 1
    assert seen[0] == seen[-1] == robotiq_modbus.OPEN_POSITION
    assert status(slave)["gSTA"] == 3  # activation completed
    # Activated a second time without a reset, the gripper does not move.
    slave._write_output_registers(ACT, 0, 0)
    assert status(slave)["gSTA"] == 3


def test_request_during_the_activation_is_carried_out_after_it(line):
    body, slave, gripper = line
    slave._write_output_registers(ACT, 0, 0)
    slave._write_output_registers(GO, 100, 0xFF00)
    body.advance(0.2)
    assert status(slave)["gSTA"] == 1
    body.advance(10.0)
    assert status(slave) == {"gGTO": 1, "gSTA": 3, "gOBJ": 3, "gPO": 100}


def test_driver_close_and_open_move_the_fingers(line):
    body, slave, gripper = line
    connect(body, gripper)

    gripper.close()
    body.advance(0.5)
    half_way = gripper.position
    assert CLOSED_M < half_way < OPEN_M
    assert slave.input_registers()[0] >> 14 == 0  # gOBJ: in motion
    body.advance(10.0)
    # The driver requests 255. Fingertips that lie on each other report 229,
    # and the gripper counts that as the requested position.
    assert slave.input_registers()[1] & 0xFF == 255  # gPR: echo of the request
    assert gripper.position == pytest.approx(CLOSED_M)
    assert slave.input_registers()[0] >> 14 == 3  # gOBJ: at the requested position

    gripper.open()
    body.advance(10.0)
    assert gripper.position == pytest.approx(OPEN_M)
    assert slave.input_registers()[0] >> 14 == 3


def test_driver_move_to_a_width(line):
    body, slave, gripper = line
    connect(body, gripper)
    gripper.move(0.040)
    body.advance(10.0)
    assert gripper.position == pytest.approx(0.040, abs=0.085 / 255)


def test_object_between_the_fingers_stops_them(line):
    body, slave, gripper = line
    connect(body, gripper)
    body.blocked_at = 120
    gripper.close()
    body.advance(10.0)
    assert gripper.position == pytest.approx(0.085 * (1 - 120 / 255))
    assert slave.input_registers()[0] >> 14 == 2  # gOBJ: object while closing


def test_speed_byte_sets_the_finger_speed():
    # Speed 0 is 20 mm/s and speed 255 is 150 mm/s over the 85 mm stroke,
    # which lies between the positions 3 and 229.
    assert robotiq_modbus.speed_register_to_units_per_s(0) == pytest.approx(226 * 20 / 85)
    assert robotiq_modbus.speed_register_to_units_per_s(255) == pytest.approx(226 * 150 / 85)


def test_grip_force_is_the_one_of_the_manual_chart():
    force = robotiq_modbus.grip_force_n
    # Corners of the lines of Fig. 4-4.
    assert force(0, 0) == 25.0 and force(255, 255) == 215.0 and force(105, 128) == 86.0
    # Between force setting 127 and 128 the force at low speed steps up.
    assert force(0, 127) == 25.0 and force(0, 128) == 60.0
    # RLinf's driver closes with speed byte 76 and force byte 130, and opens
    # with force byte 0.
    assert force(76, 130) == pytest.approx(79.3, abs=0.1)
    assert force(76, 0) == pytest.approx(67.7, abs=0.1)
    # More speed or more force never gives less grip.
    for setting in (0, 50, 128, 200, 255):
        along_speed = [force(speed, setting) for speed in range(256)]
        assert along_speed == sorted(along_speed)
    for speed in (0, 76, 105):
        along_force = [force(speed, setting) for setting in range(50, 256)]
        assert along_force == sorted(along_force)


def test_go_to_bit_cleared_stops_the_fingers(line):
    body, slave, gripper = line
    connect(body, gripper)
    gripper.close()
    body.advance(0.5)
    stopped_at = status(slave)["gPO"]
    assert robotiq_modbus.OPEN_POSITION < stopped_at < robotiq_modbus.CLOSED_POSITION
    slave._write_output_registers(ACT, 255, 0)
    body.advance(10.0)
    assert status(slave) == {"gGTO": 0, "gSTA": 3, "gOBJ": 0, "gPO": stopped_at}


def test_registers_written_again_unchanged_start_nothing(line):
    body, slave, gripper = line
    connect(body, gripper)
    goals = []
    set_goal = body.set_goal
    body.set_goal = lambda *goal: (goals.append(goal), set_goal(*goal))
    gripper.close()
    gripper.close()
    assert goals == [(robotiq_modbus.CLOSED_POSITION, 76, 130)]
    gripper.open()
    assert goals[-1] == (robotiq_modbus.OPEN_POSITION, 76, 0) and len(goals) == 2


def test_request_for_another_slave_or_register_is_not_served(line):
    body, slave, gripper = line
    other = bytes([0x01, 0x03, 0x07, 0xD0, 0x00, 0x03])
    assert slave.handle_frame(other + b"\x00\x00") is None
    wrong = bytes([0x09, 0x03, 0x00, 0x00, 0x00, 0x03])
    reply = slave.handle_frame(wrong + b"\x00\x00")
    assert reply[1] == 0x83 and reply[2] == 0x02
