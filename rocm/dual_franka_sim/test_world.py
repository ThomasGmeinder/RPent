"""Tests of world.py with RLinf's own drivers as the clients.

world.py runs in its environment (`.venv-dual-franka-sim`) as a process; the
tests run in RPent's environment and reach it the way RPent does: the arms
with RLinf's `FrankyArm` (franky, libfranka) over the network, the grippers
with RLinf's `RobotiqGripper` over the serial line, and the cameras with the
camera type `sim` of sim_drivers.py. The cameras are rendered on the CPU.

A test that has to wait for the simulation waits for the world's own reply to
a `wait_...` command, which the world sends in the step that makes it true.

Run from RPent's directory::

    .venv-dual-franka/bin/python -m pytest rocm/dual_franka_sim/test_world.py -v -p no:cacheprovider
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

import mujoco  # noqa: E402
import renderer  # noqa: E402
import simlink  # noqa: E402
import sim_drivers  # noqa: E402
from rlinf.robotics.parts.arms.franky import FrankyArm  # noqa: E402
from rlinf.robotics.parts.cameras import Camera, CameraInfo  # noqa: E402
from rlinf.robotics.parts.end_effectors.grippers.robotiq import (  # noqa: E402
    RobotiqGripper,
)

from robots.dual_franka.rpent_env import RPentRealSenseCamera  # noqa: E402
from robots.franka.rpent_env import realsense_color_intrinsics  # noqa: E402

CONFIG = tomllib.loads((HERE / "world.toml").read_text())


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    directory = tmp_path_factory.mktemp("sim")
    proc, ready = simlink.start_world(directory, log_path=directory / "world.err")
    monkey = pytest.MonkeyPatch()
    monkey.setenv(simlink.SIM_DIR_ENV, str(directory))
    sim_drivers.register()
    try:
        yield directory, ready
    finally:
        monkey.undo()
        assert simlink.stop_world(proc) == 0, (directory / "world.err").read_text()


def wait_sim(directory: Path, seconds: float) -> None:
    now = simlink.command(directory, "status")["sim_time_s"]
    simlink.command(directory, "wait_sim_time", until_s=now + seconds)


@pytest.fixture
def arms(world):
    directory, ready = world
    connected = {}
    for side in ("left", "right"):
        arm = FrankyArm(ready["arms"][side], realtime_config="ignore")
        arm.connect()
        connected[side] = arm
    try:
        yield connected
    finally:
        for arm in connected.values():
            arm.disconnect()


def test_world_reports_the_configured_parts(world):
    directory, ready = world
    assert ready["arms"] == {
        "left": CONFIG["arms"]["left_host"],
        "right": CONFIG["arms"]["right_host"],
    }
    assert set(ready["cameras"]) == {"base", "d455", "left_wrist", "right_wrist"}
    assert ready["objects"] == [spec["name"] for spec in CONFIG["objects"]]


def test_cameras_are_rendered_on_the_cpu(world):
    directory, ready = world
    for name, camera in ready["cameras"].items():
        assert "llvmpipe" in camera["renderer"], name


def test_arms_start_at_the_reset_joints_of_the_robot_config(world, arms):
    for side, arm in arms.items():
        q = arm.get_state().arm_joint_position
        assert np.allclose(q, CONFIG["arms"][f"{side}_reset_q"], atol=0.02), side


def test_tool_point_is_the_configured_distance_from_the_flange(world, arms):
    # At the reset joints both tools point down and forward; the tool point
    # lies `tcp_offset_m` along the tool axis from the flange, so moving the
    # offset moves the reported pose. Checked against the pose the arm
    # reports: the tool axis (z of the tool frame) has a downward component.
    for side, arm in arms.items():
        pose = arm.get_state().tcp_pose
        tool_axis = Rotation.from_quat(pose[3:]).as_matrix()[:, 2]
        assert tool_axis[2] < -0.5, side
        assert 0.3 < pose[0] < 0.8 and 0.2 < pose[2] < 0.8, side


# The 1 % and 99 % quantiles of the tool frame's first two axes (x, then y) in
# the states Pi0.5 was trained on: `id_0/norm_stats.json` of the checkpoint
# RLinf/RLinf-Pi05-RealWorld-DualFranka-Clean_Desk, each arm in its own base.
TRAINED_TOOL_AXES = {
    "left": (
        [-0.731, -0.999, -0.864, -0.945, -0.612, -0.933],
        [0.596, -0.357, 0.656, -0.335, 0.576, -0.235],
    ),
    "right": (
        [-0.744, -0.999, -0.866, -0.997, -0.356, -0.839],
        [0.573, -0.338, 0.146, -0.417, 0.829, 0.239],
    ),
}


def test_arms_report_the_tool_frame_pi05_was_trained_on(world, arms):
    # RLinf hands Pi0.5 the tool frame as its first two axes and applies the
    # model's steps in that frame (rigid_body_delta.py: T_abs = T_state @
    # T_delta), so a frame turned about the tool axis turns every step.
    for side, arm in arms.items():
        rotation = Rotation.from_quat(arm.get_state().tcp_pose[3:]).as_matrix()
        axes = np.concatenate([rotation[:, 0], rotation[:, 1]])
        low, high = TRAINED_TOOL_AXES[side]
        assert np.all(axes >= low) and np.all(axes <= high), (side, axes.round(3))


def test_fingers_open_along_the_x_axis_of_the_tool_frame(world, arms):
    directory, _ = world
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    data = mujoco.MjData(model)
    _, qpos = renderer.read_state(np.memmap(directory / "state.bin", dtype=np.uint8, mode="r"))
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    openings = []
    for robot in ("robot0", "robot1"):
        left, right = (data.body(f"{robot}_2f85_{pad}_pad").xpos for pad in ("left", "right"))
        openings.append((right - left) / np.linalg.norm(right - left))
    for side, arm in arms.items():
        tool_x = Rotation.from_quat(arm.get_state().tcp_pose[3:]).as_matrix()[:, 0]
        # Both bases have the orientation of the world, so the axis compares
        # with the finger pads as MuJoCo places them.
        assert max(abs(float(opening @ tool_x)) for opening in openings) > 0.99, side


def test_driver_moves_each_arm_to_a_tcp_target(world, arms):
    directory, _ = world
    for side, arm in arms.items():
        start = arm.get_state().tcp_pose.copy()
        target = start.copy()
        target[:3] += (0.03, 0.02, 0.04)
        # The driver limits one command to 0.03 m, so the target is sent as the
        # environment sends it: once per 0.1 s of the arms' clock.
        for _ in range(30):
            arm.move_tcp_pose(target)
            wait_sim(directory, 0.1)
        reached = arm.get_state().tcp_pose
        assert np.linalg.norm(reached[:3] - target[:3]) < 0.005, side
        other = arms["right" if side == "left" else "left"]
        assert np.linalg.norm(other.get_state().arm_joint_velocity) < 0.05


def test_driver_reset_joint_returns_the_arm(world, arms):
    for side, arm in arms.items():
        reset_q = CONFIG["arms"][f"{side}_reset_q"]
        arm.reset_joint(reset_q)
        assert np.allclose(arm.get_state().arm_joint_position, reset_q, atol=0.02), side


def test_gripper_driver_closes_and_opens_the_simulated_fingers(world):
    directory, ready = world
    for side in ("left", "right"):
        gripper = RobotiqGripper(port=ready["grippers"][side])
        gripper.connect()
        try:
            assert gripper.position == pytest.approx(0.085, abs=0.003)
            gripper.close()
            simlink.command(directory, "wait_gripper_idle", side=side)
            assert gripper.position < 0.005
            gripper.open()
            simlink.command(directory, "wait_gripper_idle", side=side)
            assert gripper.position == pytest.approx(0.085, abs=0.003)
        finally:
            gripper.disconnect()


def open_camera(name: str, depth: bool):
    camera = Camera.of(
        CameraInfo(name=name, serial_number=name, camera_type="sim", enable_depth=depth)
    )
    camera.connect()
    return camera


def test_camera_driver_is_the_class_rpent_reads_intrinsics_from(world):
    camera = open_camera("left_wrist", depth=False)
    try:
        assert isinstance(camera, RPentRealSenseCamera)
        frame = camera.get_observation(timeout=8)["frame"]
        assert frame.shape == (480, 640, 3) and frame.dtype == np.uint8
        assert frame.std() > 5.0  # a picture, not one colour
        intrinsics = camera.get_color_intrinsics()
        assert intrinsics == realsense_color_intrinsics(camera)
        # 90 degrees vertical field of view over 480 rows.
        assert intrinsics["fy"] == pytest.approx(240.0)
        assert (intrinsics["ppx"], intrinsics["ppy"]) == (319.5, 239.5)
    finally:
        camera.disconnect()


def test_camera_without_depth_refuses_a_depth_request(world):
    camera = Camera.of(
        CameraInfo(name="w", serial_number="left_wrist", camera_type="sim", enable_depth=True)
    )
    with pytest.raises(ValueError, match="renders no depth"):
        camera.connect()


@pytest.mark.parametrize("name", ["base", "d455"])
def test_depth_and_calibration_locate_the_blue_plate(world, name):
    """A pixel of the plate, its depth and the calibration file give the plate's place.

    This is the chain RPent's perception uses: pixel and depth to a point in
    the camera's optical frame, and the easy_handeye transformation to
    `right_base`.
    """
    directory, ready = world
    simlink.command(directory, "reset_objects")
    simlink.command(directory, "wait_objects_at_rest")
    plate = np.array(
        simlink.command(directory, "object_poses")["objects"]["blue_plate"]["position"]
    )
    calibration = yaml.safe_load(Path(ready["cameras"][name]["calibration"]).read_text())
    assert calibration["parameters"]["eye_on_hand"] is False
    tf = calibration["transformation"]
    base_from_camera = np.eye(4)
    base_from_camera[:3, :3] = Rotation.from_quat(
        [tf["qx"], tf["qy"], tf["qz"], tf["qw"]]
    ).as_matrix()
    base_from_camera[:3, 3] = (tf["x"], tf["y"], tf["z"])

    camera = open_camera(name, depth=True)
    try:
        # Frames are produced at the camera's rate; take one rendered after the reset.
        wait_sim(directory, 0.5)
        reading = camera.get_observation(timeout=8)
        intrinsics = camera.get_color_intrinsics()
    finally:
        camera.disconnect()

    # Where the middle of the plate's eating surface is in the picture. The
    # surface is the top of the plate's bottom, 4 mm above where it stands.
    surface = plate + (0.0, 0.0, 0.004)
    point = np.linalg.inv(base_from_camera) @ np.append(surface, 1.0)
    col = int(round(intrinsics["fx"] * point[0] / point[2] + intrinsics["ppx"]))
    row = int(round(intrinsics["fy"] * point[1] / point[2] + intrinsics["ppy"]))
    assert 0 <= row < 480 and 0 <= col < 640
    blue, green, red = (float(v) for v in reading["frame"][row, col])
    assert blue > red, "the pixel at the plate's centre is not the blue plate"

    # And back: that pixel and its depth, to `right_base`.
    depth = float(reading["depth"][row, col])
    in_camera = np.array(
        [
            (col - intrinsics["ppx"]) / intrinsics["fx"] * depth,
            (row - intrinsics["ppy"]) / intrinsics["fy"] * depth,
            depth,
            1.0,
        ]
    )
    located = (base_from_camera @ in_camera)[:3]
    assert np.linalg.norm(located - surface) < 0.005
    assert surface[2] == pytest.approx(CONFIG["table"]["top_z_m"] + 0.004, abs=0.002)


def test_reset_objects_places_and_restores(world):
    directory, _ = world
    moved = simlink.command(
        directory, "reset_objects", poses={"blue_plate": [0.60, -0.10, 30.0]}
    )["objects"]["blue_plate"]
    assert moved["position"][:2] == pytest.approx([0.60, -0.10])
    simlink.command(directory, "wait_objects_at_rest")
    restored = simlink.command(directory, "reset_objects")["objects"]
    for spec in CONFIG["objects"]:
        assert restored[spec["name"]]["position"][:2] == pytest.approx(spec["pos_m"]), spec["name"]
    with pytest.raises(RuntimeError, match="no such object"):
        simlink.command(directory, "reset_objects", poses={"spoon": [0.5, 0.0, 0.0]})


def test_objects_stay_where_the_scene_puts_them(world):
    directory, _ = world
    simlink.command(directory, "reset_objects")
    wait_sim(directory, 1.0)
    simlink.command(directory, "wait_objects_at_rest")
    objects = simlink.command(directory, "object_poses")["objects"]
    table = CONFIG["table"]["top_z_m"]
    for spec in CONFIG["objects"]:
        position = objects[spec["name"]]["position"]
        assert position[:2] == pytest.approx(spec["pos_m"], abs=0.01), spec["name"]
        assert table - 0.002 < position[2] < table + 0.03, spec["name"]


# Stands for an RPent command: it disturbs the scene, asks the operator the
# way robots/dual_franka/toolkit.py does (a prompt on a terminal, the reply
# read with input()), and reports where the blue plate is after the reply.
ASKING_COMMAND = """
import json, sys
sys.path.insert(0, {here!r})
import simlink
directory = {directory!r}
simlink.command(directory, "reset_objects", poses={{"blue_plate": [0.60, -0.10, 30.0]}})
if not sys.stdin.isatty():
    sys.exit(7)
reply = input("Scene reset requested. Reply done to confirm, or abort to stop this run.")
plate = simlink.command(directory, "object_poses")["objects"]["blue_plate"]
print("RESULT " + json.dumps({{"reply": reply, "plate": plate}}))
sys.exit(3)
"""


def test_operator_restores_the_scene_before_it_replies_done(world, tmp_path):
    directory, _ = world
    log = tmp_path / "command.log"
    script = ASKING_COMMAND.format(here=str(HERE), directory=str(directory))
    run = subprocess.run(
        [
            sys.executable,
            str(HERE / "sim_operator.py"),
            "--sim-dir",
            str(directory),
            "--log",
            str(log),
            "--",
            sys.executable,
            "-c",
            script,
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    # The command's own exit status is handed on.
    assert run.returncode == 3, run.stdout + run.stderr
    result = json.loads(run.stdout.split("RESULT ", 1)[1].splitlines()[0])
    assert result["reply"] == "done"
    spec = next(s for s in CONFIG["objects"] if s["name"] == "blue_plate")
    assert result["plate"]["position"][:2] == pytest.approx(spec["pos_m"], abs=0.01)
    assert result["plate"]["speed_m_s"] < 0.01
    assert "RESULT " in log.read_text()


def test_scene_has_the_look_of_the_rig(world):
    directory, _ = world
    root = ET.parse(directory / "scene.xml").getroot()
    asset = root.find("asset")
    materials = {m.get("name"): m for m in asset.findall("material")}
    textures = {t.get("name"): t for t in asset.findall("texture")}
    assert Path(textures["table_wood"].get("file")) == HERE / CONFIG["table"]["texture"]
    table = next(g for g in root.iter("geom") if g.get("name") == "table_top")
    assert table.get("material") == "table_wood"
    accent = [float(v) for v in materials["black"].get("rgba").split()[:3]]
    assert accent == pytest.approx(CONFIG["arms"]["accent_color"])
    lights = [light.get("name") for light in root.iter("light")]
    assert lights == [f"ceiling_{i}" for i in range(len(CONFIG["lighting"]["ceiling"]))]
    meshes = {m.get("name") for m in asset.findall("mesh")}
    dishes = {s["name"] for s in CONFIG["objects"] if s["kind"] in ("plate", "bowl", "cup")}
    assert dishes <= meshes
    # What collides is not what is drawn: the collision parts are in the
    # group the cameras leave out.
    for name in dishes:
        body = next(b for b in root.iter("body") if b.get("name") == name)
        drawn = [g for g in body.findall("geom") if g.get("group") == "2"]
        assert [g.get("type") for g in drawn] == ["mesh"], name


def test_plates_are_deep_plates_with_an_upright_rim(world):
    # The plates of the demo video are deep plates. A flat plate, whose wall
    # runs straight from the foot to the rim, fails both checks.
    directory, _ = world
    root = ET.parse(directory / "scene.xml").getroot()
    for spec in (s for s in CONFIG["objects"] if s["kind"] == "plate"):
        mesh = root.find(f".//asset/mesh[@name='{spec['name']}']")
        vertices = np.array(mesh.get("vertex").split(), dtype=float).reshape(-1, 3)
        radius, z = np.hypot(vertices[:, 0], vertices[:, 1]), vertices[:, 2]
        height, rim = z.max(), radius.max()
        foot = radius[z < 1e-6].max()
        assert 0.035 <= height <= 0.050, spec["name"]
        # Halfway up, the wall has covered more than three quarters of the way
        # from the foot out to the rim.
        halfway = radius[np.abs(z - height / 2) < 0.006].max()
        assert halfway > foot + 0.75 * (rim - foot), spec["name"]


def test_arms_keep_their_1_khz_clock(world):
    directory, _ = world
    before = simlink.command(directory, "status")
    wait_sim(directory, 2.0)
    after = simlink.command(directory, "status")
    sim = after["sim_time_s"] - before["sim_time_s"]
    wall = after["wall_time_s"] - before["wall_time_s"]
    # One second of the arms' clock is one second of wall-clock time.
    assert sim / wall == pytest.approx(1.0, abs=0.02)
