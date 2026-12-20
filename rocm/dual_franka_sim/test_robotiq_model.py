"""Tests of the Robotiq 2F-85 model as scene.py builds it.

Each test compiles the gripper alone (`scene._robotiq_xml()`), with a fixed
bar between its fingers where the test needs an object, moves the actuator's
control at the speed of RLinf's speed byte and reads the result back from
the compiled model: the force in the contacts of the pads, the distance
between the pads, and the position the gripper reports.

The figures are those of the 2F-85 & 2F-140 Instruction Manual (2026-03-17)
and of the pages named in `robotiq_modbus.py`.

Run from RPent's directory::

    .venv-dual-franka/bin/python -m pytest rocm/dual_franka_sim/test_robotiq_model.py -v -p no:cacheprovider
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import robotiq_modbus  # noqa: E402
import scene  # noqa: E402

STEP_S = 0.001
# What RLinf's driver writes: speed byte 76 for `close()` and `open()`.
RLINF_SPEED = 76


class Bench:
    """The gripper model alone; its actuator's control goes to a requested position."""

    def __init__(self, bar_mm: float | None = None) -> None:
        xml = scene._robotiq_xml()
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
        self.actuator = self.model.actuator(scene.ROBOTIQ_ACTUATOR).id
        self.tendon = self.model.tendon(scene.ROBOTIQ_TENDON).id
        self.requested = 0
        self.time_s = 0.0
        # The gripper stands open.
        self.run(0.5)

    def step(self) -> None:
        # As world.py does: the control goes to the requested position at the
        # speed of the speed byte.
        step = robotiq_modbus.speed_register_to_units_per_s(RLINF_SPEED) * STEP_S
        control = self.data.ctrl[self.actuator]
        self.data.ctrl[self.actuator] = control + max(-step, min(step, self.requested - control))
        mujoco.mj_step(self.model, self.data)
        self.time_s += STEP_S

    def run(self, seconds: float) -> None:
        for _ in range(int(round(seconds / STEP_S))):
            self.step()

    def position(self) -> int:
        return scene.robotiq_position(float(self.data.ten_length[self.tendon]))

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

    def pull_pads_apart(self, force_n: float) -> None:
        for name in ("left_pad", "right_pad"):
            body = self.model.body(name).id
            self.data.xfrc_applied[body, 0] = np.sign(self.data.xpos[body][0]) * force_n


def test_drive_parameters_are_in_the_compiled_model():
    bench = Bench()
    model, actuator = bench.model, bench.actuator
    assert model.actuator_forcerange[actuator] == pytest.approx([-9.25, 9.25])
    assert model.actuator_ctrlrange[actuator] == pytest.approx([0, 255])
    per_unit = (0.8037 - 0.0212) / 226
    assert model.actuator_gainprm[actuator, 0] == pytest.approx(1000 * per_unit)
    assert model.actuator_biasprm[actuator, :3] == pytest.approx(
        [1000 * (0.0212 - 3 * per_unit), -1000, -10]
    )
    for joint in ("left_driver_joint", "right_driver_joint"):
        assert model.joint(joint).range[0] == pytest.approx(0.0212 / 0.97, abs=1e-6)


def test_open_fingers_are_85_mm_apart_and_report_3():
    # Manual, specifications: stroke 85 mm.
    bench = Bench()
    assert bench.opening_mm() == pytest.approx(85.0, abs=0.2)
    assert bench.position() == robotiq_modbus.OPEN_POSITION


def test_closed_fingers_lie_on_each_other_and_report_229():
    bench = Bench()
    bench.requested = 255
    bench.run(2.5)
    assert bench.opening_mm() == pytest.approx(0.0, abs=0.3)
    assert bench.position() == pytest.approx(robotiq_modbus.CLOSED_POSITION, abs=1)


@pytest.mark.parametrize(
    "bar_mm, force_n",
    # 79 N: manual, Fig. 4-4, for RLinf's speed byte 76 and force byte 130.
    # Above 20 mm the linkage of the model turns the one force limit of the
    # actuator into more.
    [(1.0, 79.0), (2.5, 79.0), (5.0, 79.0), (10.0, 79.0), (20.0, 79.0), (40.0, 81.4), (60.0, 87.6)],
)
def test_pads_press_with_the_grip_force_of_the_manual(bar_mm, force_n):
    bench = Bench(bar_mm)
    bench.requested = 255
    bench.run(3.0)
    forces = bench.pad_forces_n()
    assert forces["left"] == pytest.approx(force_n, rel=0.02)
    assert forces["right"] == pytest.approx(force_n, rel=0.02)
    assert bench.opening_mm() == pytest.approx(bar_mm, abs=0.3)


def test_stroke_takes_the_time_of_the_speed_byte():
    # Speed byte 76 is 20 + 130 * 76 / 255 = 58.7 mm/s: 85 mm in 1.45 s.
    bench = Bench()
    bench.requested = 255
    start = bench.time_s
    while bench.opening_mm() > 0.5:
        bench.step()
        assert bench.time_s - start < 3.0, "the fingers did not close"
    assert bench.time_s - start == pytest.approx(0.085 / 0.0587, rel=0.05)


def test_fingers_stay_closed_under_a_pull_below_the_grip_force():
    bench = Bench(10.0)
    bench.requested = 255
    bench.run(3.0)
    bench.pull_pads_apart(60.0)
    bench.run(1.0)
    assert bench.opening_mm() == pytest.approx(10.0, abs=0.3)
    assert min(bench.pad_forces_n().values()) > 10.0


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
