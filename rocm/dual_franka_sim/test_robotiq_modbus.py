"""Tests of robotiq_modbus.py with RLinf's own Robotiq driver as the client.

The driver is the one the real robot uses, unchanged: it opens the
pseudo-terminal with pymodbus and pyserial and runs its activation sequence.
The fingers are `KinematicGripperBody`; the tests move them with
`advance(seconds)` in place of a clock.

Run from RPent's directory::

    .venv-dual-franka/bin/python -m pytest rocm/dual_franka_sim/test_robotiq_modbus.py -v -p no:cacheprovider
"""

from __future__ import annotations

import sys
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


def test_crc16_of_the_manual_activation_request():
    # Robotiq 2F-85 instruction manual, Modbus RTU example "clear rACT":
    # 09 10 03 E8 00 03 06 00 00 00 00 00 00 73 30.
    request = bytes.fromhex("091003E8000306000000000000")
    assert robotiq_modbus.crc16(request).to_bytes(2, "little").hex() == "7330"


def test_driver_activates_and_reads_an_open_gripper(line):
    body, slave, gripper = line
    gripper.connect()
    assert gripper.is_ready()
    assert gripper.position == pytest.approx(0.085)
    assert slave.requests_served >= 3


def test_driver_close_and_open_move_the_fingers(line):
    body, slave, gripper = line
    gripper.connect()

    gripper.close()
    body.advance(0.5)
    half_way = gripper.position
    assert 0.0 < half_way < 0.085
    assert slave.input_registers()[0] >> 14 == 0  # gOBJ: in motion
    body.advance(10.0)
    assert gripper.position == pytest.approx(0.0)
    assert slave.input_registers()[0] >> 14 == 3  # gOBJ: at the requested position

    gripper.open()
    body.advance(10.0)
    assert gripper.position == pytest.approx(0.085)


def test_driver_move_to_a_width(line):
    body, slave, gripper = line
    gripper.connect()
    gripper.move(0.040)
    body.advance(10.0)
    assert gripper.position == pytest.approx(0.040, abs=0.085 / 255)


def test_object_between_the_fingers_stops_them(line):
    body, slave, gripper = line
    gripper.connect()
    body.blocked_at = 120
    gripper.close()
    body.advance(10.0)
    assert gripper.position == pytest.approx(0.085 * (1 - 120 / 255))
    assert slave.input_registers()[0] >> 14 == 2  # gOBJ: object while closing


def test_speed_byte_sets_the_finger_speed():
    # Speed 0 is 20 mm/s and speed 255 is 150 mm/s; the 85 mm stroke lies
    # between the positions 3 and 229.
    assert robotiq_modbus.speed_register_to_units_per_s(0) == pytest.approx(226 * 20 / 85)
    assert robotiq_modbus.speed_register_to_units_per_s(255) == pytest.approx(226 * 150 / 85)


def test_request_for_another_slave_or_register_is_not_served(line):
    body, slave, gripper = line
    other = bytes([0x01, 0x03, 0x07, 0xD0, 0x00, 0x03])
    assert slave.handle_frame(other + b"\x00\x00") is None
    wrong = bytes([0x09, 0x03, 0x00, 0x00, 0x00, 0x03])
    reply = slave.handle_frame(wrong + b"\x00\x00")
    assert reply[1] == 0x83 and reply[2] == 0x02
