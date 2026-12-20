"""Tests of robotiq_fingers.py: the Robotiq 2F-85 model against the gripper's manual.

Each test compiles the gripper model alone, with a fixed bar between its
fingers where the test needs an object, hands its actuator and tendon to
`MujocoGripperBody`, writes the gripper's Modbus registers and reads the
result back from the compiled model: the force in the contacts of the pads,
the distance between the pads, and the registers the gripper reports.

The figures are those of the 2F-85 & 2F-140 Instruction Manual (2026-03-17)
and of the pages named in `robotiq_modbus.py`.

Run from RPent's directory::

    .venv-dual-franka/bin/python -m pytest rocm/dual_franka_sim/test_robotiq_fingers.py -v -p no:cacheprovider
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import robotiq_fingers  # noqa: E402
import robotiq_modbus  # noqa: E402
import scene  # noqa: E402

STEP_S = 0.001
GO = robotiq_modbus.R_ACT | robotiq_modbus.R_GTO
# What RLinf's driver writes: `close()` speed byte 76 and force byte 130,
# `open()` speed byte 76 and force byte 0.
RLINF_SPEED, RLINF_CLOSE_FORCE = 76, 130


class Bench:
    """The gripper model alone, its fingers driven through the Modbus registers."""

    def __init__(self, bar_mm: float | None = None) -> None:
        xml = scene.ROBOTIQ_XML.read_text()
        xml = re.sub(
            r'meshdir="([^"]*)"', lambda m: f'meshdir="{scene.ROBOTIQ_DIR / m.group(1)}"', xml
        )
        if bar_mm is not None:
            # A fixed bar between the pads, as tall as the pads' whole travel.
            bar = (
                f'<geom name="bar" type="box" pos="0 0 0.1475" '
                f'size="{bar_mm / 2000} 0.02 0.0225" friction="0.9 0.02 0.001" condim="4"/>'
            )
            xml = xml.replace("<worldbody>", "<worldbody>" + bar, 1)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.model.opt.timestep = STEP_S
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.tendon = self.model.tendon(scene.ROBOTIQ_TENDON).id
        self.body = robotiq_fingers.MujocoGripperBody(STEP_S)
        self.body.bind(
            self.model, self.data, self.model.actuator(scene.ROBOTIQ_ACTUATOR).id, self.tendon
        )
        self.slave = robotiq_modbus.RobotiqModbusSlave(self.body, "unused")
        self.time_s = 0.0
        # The gripper is activated and stands open.
        self.write(0, 0, 0, action=robotiq_modbus.R_ACT)
        self.run_until_idle()

    def step(self) -> None:
        self.body.pre_step()
        mujoco.mj_step(self.model, self.data)
        self.body.post_step()
        self.time_s += STEP_S

    def run(self, seconds: float) -> None:
        for _ in range(int(round(seconds / STEP_S))):
            self.step()

    def run_until_idle(self, limit_s: float = 8.0) -> float:
        """Step until the fingers stand; returns the simulated time that took."""
        start = self.time_s
        while self.body.is_moving():
            self.step()
            assert self.time_s - start < limit_s, "the fingers did not come to rest"
        return self.time_s - start

    def write(self, position: int, speed: int, force: int, action: int = GO) -> None:
        self.slave._write_output_registers(action << 8, position, (speed << 8) | force)

    def status(self) -> dict:
        registers = self.slave.input_registers()
        byte = registers[0] >> 8
        return {"gSTA": (byte >> 4) & 3, "gOBJ": (byte >> 6) & 3, "gPO": registers[2] >> 8}

    def opening_mm(self) -> float:
        left, right = (self.data.geom(name).xpos for name in ("left_pad1", "right_pad1"))
        thickness = 2 * self.model.geom("left_pad1").size[0]
        return 1000 * (float(np.linalg.norm(left - right)) - thickness)

    def pad_forces_n(self) -> dict:
        """Normal force of the bar on the pads of each finger."""
        forces = {"left": 0.0, "right": 0.0}
        bar = self.model.geom("bar").id
        wrench = np.zeros(6)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if bar not in (contact.geom1, contact.geom2):
                continue
            other = contact.geom2 if contact.geom1 == bar else contact.geom1
            name = self.model.geom(other).name
            if name in scene.ROBOTIQ_PADS:
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                forces[name.split("_")[0]] += wrench[0]
        return forces

    def remove_bar(self) -> None:
        bar = self.model.geom("bar").id
        self.model.geom_contype[bar] = 0
        self.model.geom_conaffinity[bar] = 0


def closed_on(bar_mm: float, speed: int, force: int) -> Bench:
    bench = Bench(bar_mm)
    bench.write(255, speed, force)
    bench.run_until_idle()
    # The contacts settle.
    bench.run(0.3)
    return bench


def test_open_and_closed_are_85_mm_apart_and_report_3_and_229():
    bench = Bench()
    assert bench.status() == {"gSTA": 3, "gOBJ": 0, "gPO": robotiq_modbus.OPEN_POSITION}
    # Manual, specifications: stroke 85 mm.
    assert bench.opening_mm() == pytest.approx(85.0, abs=0.1)

    bench.write(255, RLINF_SPEED, RLINF_CLOSE_FORCE)
    bench.run_until_idle()
    # Closed on nothing the pads lie on each other, the gripper reports 229
    # and takes that for the requested 255.
    assert bench.opening_mm() == pytest.approx(0.0, abs=0.1)
    assert bench.status() == {"gSTA": 3, "gOBJ": 3, "gPO": robotiq_modbus.CLOSED_POSITION}

    bench.write(0, RLINF_SPEED, 0)
    bench.run_until_idle()
    assert bench.opening_mm() == pytest.approx(85.0, abs=0.1)
    assert bench.status() == {"gSTA": 3, "gOBJ": 3, "gPO": robotiq_modbus.OPEN_POSITION}


@pytest.mark.parametrize("bar_mm", [2.5, 5.0, 10.0, 20.0, 40.0, 60.0])
def test_grip_force_is_the_force_of_the_manual_for_any_width(bar_mm):
    bench = closed_on(bar_mm, RLINF_SPEED, RLINF_CLOSE_FORCE)
    expected = robotiq_modbus.grip_force_n(RLINF_SPEED, RLINF_CLOSE_FORCE)
    assert expected == pytest.approx(79.3, abs=0.1)
    forces = bench.pad_forces_n()
    # Manual, specifications: the force repeats within 10 %. The model is
    # held to 3 %.
    assert forces["left"] == pytest.approx(expected, rel=0.03), forces
    assert forces["right"] == pytest.approx(expected, rel=0.03), forces
    # The fingers stand on the object, and the gripper says so.
    assert bench.opening_mm() == pytest.approx(bar_mm, abs=0.15)
    status = bench.status()
    assert status["gOBJ"] == 2  # stopped by a contact while closing
    share = 1 - bar_mm / 85.0
    travel = robotiq_modbus.CLOSED_POSITION - robotiq_modbus.OPEN_POSITION
    # The position is linear in the tendon's length, which is the angle of
    # the finger's driving link, and the opening is not quite. The manual
    # calls the relation of position and opening "quasi-linear" (4.3.4) and
    # gives no curve: at most 9 positions lie between the two, in mid-stroke.
    assert status["gPO"] == pytest.approx(robotiq_modbus.OPEN_POSITION + share * travel, abs=9)


@pytest.mark.parametrize(
    "speed, force", [(0, 0), (0, 128), (RLINF_SPEED, 0), (RLINF_SPEED, 255), (255, 130)]
)
def test_speed_and_force_bytes_set_the_grip_force(speed, force):
    bench = closed_on(20.0, speed, force)
    expected = robotiq_modbus.grip_force_n(speed, force)
    forces = bench.pad_forces_n()
    assert forces["left"] == pytest.approx(expected, rel=0.04), forces
    assert forces["right"] == pytest.approx(expected, rel=0.04), forces


def test_thin_object_is_held_without_being_detected():
    # Manual 4.4.1: "picking up a thin object may be successful without the
    # object detection status being triggered".
    bench = closed_on(1.0, RLINF_SPEED, RLINF_CLOSE_FORCE)
    assert bench.status()["gOBJ"] == 3
    assert min(bench.pad_forces_n().values()) > 20.0


@pytest.mark.parametrize("speed", [0, RLINF_SPEED, 255])
def test_speed_byte_sets_the_time_of_the_stroke(speed):
    bench = Bench()
    bench.write(255, speed, RLINF_CLOSE_FORCE)
    closing_s = bench.run_until_idle()
    bench.write(0, speed, 0)
    opening_s = bench.run_until_idle()
    # Manual, specifications: 20 to 150 mm/s over the stroke of 85 mm. On top
    # come the fingers' settling and the 0.03 s after which they count as
    # stopped.
    stroke_s = robotiq_modbus.STROKE_M / robotiq_modbus.speed_register_to_m_per_s(speed)
    assert stroke_s == pytest.approx({0: 4.25, RLINF_SPEED: 1.447, 255: 0.567}[speed], abs=0.001)
    assert stroke_s < closing_s < stroke_s + 0.1
    assert stroke_s < opening_s < stroke_s + 0.1


def test_fingers_are_self_locking():
    # Manual 5.2.1: "The Gripper is self-locking."
    bench = closed_on(20.0, RLINF_SPEED, RLINF_CLOSE_FORCE)
    length = float(bench.data.ten_length[bench.tendon])
    opening = bench.opening_mm()
    # 300 N pull each finger pad outwards: nearly four times the grip.
    for name in ("left_pad", "right_pad"):
        body = bench.model.body(name).id
        outwards = np.sign(bench.data.xpos[body][0])
        bench.data.xfrc_applied[body, 0] = outwards * 300.0
    bench.run(1.0)
    # The drive does not turn back: the tendon gives way by less than the
    # play of the screw and of its limit.
    assert length - float(bench.data.ten_length[bench.tendon]) < 2 * robotiq_fingers.LOCK_MARGIN
    # The pads move by what the links of the fingers give.
    assert bench.opening_mm() - opening < 2.0
    bench.data.xfrc_applied[:] = 0.0
    bench.run(0.5)
    assert bench.opening_mm() == pytest.approx(opening, abs=0.05)
    assert bench.pad_forces_n()["left"] == pytest.approx(79.3, rel=0.03)


def test_regrasp_closes_on_when_the_object_gives_way():
    # Manual 4.5.2: with a force byte above 0 "the gripper will attempt to
    # close until it reaches the position request".
    bench = closed_on(20.0, RLINF_SPEED, RLINF_CLOSE_FORCE)
    assert bench.status()["gOBJ"] == 2
    bench.remove_bar()
    bench.run(0.05)
    # "The gOBJ status is cleared when a finger motion is detected."
    assert bench.status()["gOBJ"] == 0
    bench.run_until_idle()
    assert bench.status() == {"gSTA": 3, "gOBJ": 3, "gPO": robotiq_modbus.CLOSED_POSITION}


def test_force_byte_0_leaves_the_fingers_where_the_object_stopped_them():
    # Manual 4.5.1: force byte 0, "Re-grasp feature is off".
    bench = closed_on(20.0, RLINF_SPEED, 0)
    stopped_at = bench.status()["gPO"]
    bench.remove_bar()
    bench.run(2.0)
    status = bench.status()
    assert status["gOBJ"] == 2
    assert status["gPO"] == pytest.approx(stopped_at, abs=1)
    assert bench.opening_mm() == pytest.approx(20.0, abs=1.0)


def test_activation_moves_the_fingers_to_both_ends():
    bench = Bench()
    bench.write(0, 0, 0, action=0)
    assert bench.status()["gSTA"] == 0
    bench.write(0, 0, 0, action=robotiq_modbus.R_ACT)
    seen = []
    while bench.status()["gSTA"] != 3:
        assert bench.status()["gSTA"] == 1
        seen.append(bench.status()["gPO"])
        bench.step()
        # RLinf's driver gives the activation 5 s.
        assert len(seen) * STEP_S < 5.0
    assert max(seen) == robotiq_modbus.CLOSED_POSITION
    assert bench.status()["gPO"] == robotiq_modbus.OPEN_POSITION
    assert bench.opening_mm() == pytest.approx(85.0, abs=0.1)


def test_gripper_has_the_mass_of_the_manual():
    # Manual 5.2.3: 921 g, centre of mass 60 mm from the mounting face on the
    # gripper's axis; Fig. 5-13: moments of inertia 4180, 5080 and 1250 kg mm2
    # with the fingers open, taken here about the origin of that frame.
    geometry = scene.robotiq_geometry()
    assert geometry.mass == pytest.approx(0.921, abs=1e-6)
    assert geometry.com == pytest.approx([0.0, 0.0, 0.060], abs=1e-6)
    com = geometry.com
    about_origin = geometry.inertia + geometry.mass * (
        np.dot(com, com) * np.eye(3) - np.outer(com, com)
    )
    assert about_origin == pytest.approx(np.diag([4180e-6, 5080e-6, 1250e-6]), abs=1e-8)
    # A body can have these moments: each is smaller than the sum of the other two.
    base = mujoco.MjModel.from_xml_string(scene._robotiq_xml()).body("base")
    assert base.mass[0] > 0.0
    moments = sorted(base.inertia)
    assert moments[0] > 0.0 and moments[2] < moments[0] + moments[1]
