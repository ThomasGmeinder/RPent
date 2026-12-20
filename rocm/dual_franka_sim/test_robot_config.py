"""Tests of robot.yaml, the robot configuration of the simulated rig.

The simulated rig is driven like the real one, so its configuration is RPent's
example (robots/dual_franka/config/example.yaml) with other values only where
the example names a piece of hardware.

Run from RPent's directory::

    .venv-dual-franka/bin/python -m pytest rocm/dual_franka_sim/test_robot_config.py -v -p no:cacheprovider
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SIM = yaml.safe_load((HERE / "robot.yaml").read_text())
EXAMPLE = yaml.safe_load((REPO / "robots/dual_franka/config/example.yaml").read_text())
WORLD = tomllib.loads((HERE / "world.toml").read_text())
SIM_DIR = "/dev/shm/rpent_dual_franka_sim"

# The keys whose values name hardware.
HARDWARE = {
    ("robot", "arms", "left", "ip"),
    ("robot", "arms", "right", "ip"),
    ("robot", "arms", "left", "gripper", "connection"),
    ("robot", "arms", "right", "gripper", "connection"),
    ("cameras", "observation", "base"),
    ("cameras", "observation", "left_wrist"),
    ("cameras", "observation", "right_wrist"),
    ("cameras", "perception", "d455"),
    ("perception", "calibration"),
}


def differing_keys(a, b, path=()) -> set[tuple]:
    if path in HARDWARE:
        return {path} if a != b else set()
    if isinstance(a, dict) and isinstance(b, dict):
        out = set()
        for key in a.keys() | b.keys():
            if key not in a or key not in b:
                out.add((*path, key))
            else:
                out |= differing_keys(a[key], b[key], (*path, key))
        return out
    return {path} if a != b else set()


def test_only_the_hardware_values_differ_from_rpents_example():
    assert differing_keys(SIM, EXAMPLE) == HARDWARE


def test_arms_are_the_addresses_the_world_answers_on():
    for side in ("left", "right"):
        assert SIM["robot"]["arms"][side]["ip"] == WORLD["arms"][f"{side}_host"]


def test_grippers_are_robotiq_on_the_worlds_serial_lines():
    for side in ("left", "right"):
        gripper = SIM["robot"]["arms"][side]["gripper"]
        assert gripper == {"type": "robotiq", "connection": f"{SIM_DIR}/gripper_{side}"}


def test_cameras_are_the_worlds_cameras():
    observation = SIM["cameras"]["observation"]
    for name in ("base", "left_wrist", "right_wrist"):
        assert observation[name] == [{"serial": name, "type": "sim"}]
        assert name in {**WORLD["cameras"]["fixed"], **WORLD["cameras"]["wrist"]}
    assert SIM["cameras"]["perception"]["d455"] == {"serial": "d455", "type": "sim"}
    assert WORLD["cameras"]["fixed"]["d455"]["depth"] is True


def test_calibration_files_are_the_ones_the_world_writes():
    assert SIM["perception"]["calibration"] == {
        "base_camera": f"{SIM_DIR}/base_camera.yaml",
        "d455_camera": f"{SIM_DIR}/d455_camera.yaml",
    }


def test_world_has_the_rig_geometry_of_the_robot_config():
    left_base = SIM["perception"]["base_frames"]["T_right_base_left_base"]["matrix"]
    assert WORLD["arms"]["left_position_m"] == [row[3] for row in left_base[:3]]
    assert WORLD["arms"]["right_position_m"] == [0.0, 0.0, 0.0]
    left_q, right_q = SIM["workspace"]["joint_reset_qpos"]
    assert WORLD["arms"]["left_reset_q"] == left_q
    assert WORLD["arms"]["right_reset_q"] == right_q


def test_no_file_here_hides_a_module_of_pythons_library():
    # This directory is on PYTHONPATH of every Ray worker of the simulated rig
    # (cluster.sh). A file named like a module of Python's library, for example
    # operator.py, is then imported in that module's place, and Python fails
    # to start.
    names = {path.stem for path in HERE.glob("*.py")}
    assert names & set(sys.stdlib_module_names) == set()

