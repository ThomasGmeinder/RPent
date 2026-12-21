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
import math
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

import mujoco  # noqa: E402
import renderer  # noqa: E402
import scene  # noqa: E402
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
# The Cartesian compliance RPent hands to RLinf's `FrankyArm` for this rig.
COMPLIANCE = yaml.safe_load((HERE / "robot.yaml").read_text())["robot"].get("compliance")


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


def wait_frame(directory: Path, name: str, seconds: float = 30.0) -> None:
    """Returns when camera `name` has rendered the scene as it is at this call.

    The renderer stamps each frame with the simulated time of the state it
    shows. On the CPU a wrist camera's frame takes one to two seconds.
    """
    now = simlink.command(directory, "status")["sim_time_s"]
    reader = simlink.FrameReader(directory, name)
    while reader.read()[1] < now:
        if simlink.command(directory, "status")["sim_time_s"] > now + seconds:
            pytest.fail(f"camera {name} rendered no frame in {seconds} simulated seconds")
        wait_sim(directory, 0.1)


# The point between the finger pads, along the tool axis from the flange:
# with the fingers open the pads reach from 33.5 mm before it to 4.0 mm beyond
# it (measured in the gripper model). The tests that take a dish place this
# point; the arms are commanded at their tool point, `tcp_offset_m` of
# [gripper] from the flange.
PAD_POINT_FROM_FLANGE_M = 0.155


def _along_tool_axis(pose, distance):
    moved = np.array(pose, dtype=float)
    moved[:3] += Rotation.from_quat(moved[3:]).apply([0.0, 0.0, distance])
    return moved


def pad_point(tcp_pose):
    """The pose of the point between the pads for a pose of the tool point."""
    return _along_tool_axis(tcp_pose, PAD_POINT_FROM_FLANGE_M - CONFIG["gripper"]["tcp_offset_m"])


def tool_point(pad_pose):
    """The pose of the tool point that puts the point between the pads at `pad_pose`."""
    return _along_tool_axis(pad_pose, CONFIG["gripper"]["tcp_offset_m"] - PAD_POINT_FROM_FLANGE_M)


@pytest.fixture
def arms(world):
    directory, ready = world
    connected = {}
    for side in ("left", "right"):
        arm = FrankyArm(ready["arms"][side], compliance=COMPLIANCE, realtime_config="ignore")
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
    # The pose an arm reports against the compiled scene in the world's
    # state: the tool point lies `tcp_offset_m` along the tool axis from the
    # flange, where the gripper is mounted. At the reset joints both tools
    # point down and forward.
    directory, _ = world
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    data = mujoco.MjData(model)
    _, qpos = renderer.read_state(np.memmap(directory / "state.bin", dtype=np.uint8, mode="r"))
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    for side, arm in arms.items():
        robot = {"left": "robot0", "right": "robot1"}[side]
        pose = arm.get_state().tcp_pose
        tool_axis = Rotation.from_quat(pose[3:]).as_matrix()[:, 2]
        assert tool_axis[2] < -0.5, side
        flange = data.body(f"{robot}_2f85_base").xpos - data.body(f"{robot}_fr3_link0").xpos
        assert pose[:3] - flange == pytest.approx(CONFIG["gripper"]["tcp_offset_m"] * tool_axis, abs=0.003), side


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
            # The driver reads the opening as 85 mm * (1 - position / 255). A
            # Robotiq 2F-85 reports position 3 when it is open and 229 when its
            # fingertips lie on each other (`robotiq_modbus.OPEN_POSITION`).
            open_m, closed_m = 0.085 * (1 - 3 / 255), 0.085 * (1 - 229 / 255)
            assert gripper.position == pytest.approx(open_m, abs=0.0004)
            gripper.close()
            simlink.command(directory, "wait_gripper_idle", side=side)
            assert gripper.position == pytest.approx(closed_m, abs=0.0004)
            gripper.open()
            simlink.command(directory, "wait_gripper_idle", side=side)
            assert gripper.position == pytest.approx(open_m, abs=0.0004)
        finally:
            gripper.disconnect()


def open_camera(name: str, depth: bool):
    camera = Camera.of(
        CameraInfo(name=name, serial_number=name, camera_type="sim", enable_depth=depth)
    )
    camera.connect()
    return camera


def test_camera_driver_is_the_class_rpent_reads_intrinsics_from(world):
    camera = open_camera("base", depth=False)
    try:
        assert isinstance(camera, RPentRealSenseCamera)
        frame = camera.get_observation(timeout=8)["frame"]
        assert frame.shape == (480, 640, 3) and frame.dtype == np.uint8
        assert frame.std() > 5.0  # a picture, not one colour
        intrinsics = camera.get_color_intrinsics()
        assert intrinsics == realsense_color_intrinsics(camera)
        # The camera's vertical field of view over 480 rows.
        half_field = math.radians(CONFIG["cameras"]["fixed"]["base"]["fovy_deg"]) / 2
        assert intrinsics["fy"] == pytest.approx(240.0 / math.tan(half_field))
        assert (intrinsics["ppx"], intrinsics["ppy"]) == (319.5, 239.5)
        assert "none" in intrinsics["distortion_model"]
    finally:
        camera.disconnect()


def test_base_camera_stands_at_the_place_of_the_rigs_calibration(world):
    """The calibration the world writes for `base` has the place of the rig's own.

    RPent's tests load the rig's easy_handeye file of `base_camera`; the world
    writes the same kind of file from the scene it compiled. The place is the
    rig's. The direction is an estimate (world.toml, [cameras.fixed.base]):
    the camera looks at the point of the table top that `look_at_m` names.
    """
    _, ready = world
    rig = yaml.safe_load(
        (
            HERE.parent.parent / "tests/unit_tests/robots/dual_franka/fixtures"
            "/third_to_right_base_calib_eye_on_base.yaml"
        ).read_text()
    )
    sim = yaml.safe_load(Path(ready["cameras"]["base"]["calibration"]).read_text())
    assert sim["parameters"]["robot_base_frame"] == rig["parameters"]["robot_base_frame"]
    rig, sim = rig["transformation"], sim["transformation"]
    for axis in "xyz":
        assert sim[axis] == pytest.approx(rig[axis], abs=1e-4), axis
    # Halfway between the arms.
    arms = CONFIG["arms"]
    halfway = (arms["left_position_m"][1] + arms["right_position_m"][1]) / 2
    assert sim["y"] == pytest.approx(halfway, abs=0.02)

    # The line of sight passes through `look_at_m`, a point of the table top,
    # 59 degrees below the horizontal.
    line_of_sight = Rotation.from_quat(
        [sim["qx"], sim["qy"], sim["qz"], sim["qw"]]
    ).apply([0.0, 0.0, 1.0])
    place = np.array([sim["x"], sim["y"], sim["z"]])
    look_at = np.array(CONFIG["cameras"]["fixed"]["base"]["look_at_m"])
    assert look_at[2] == pytest.approx(CONFIG["table"]["top_z_m"], abs=0.002)
    to_point = (look_at - place) / np.linalg.norm(look_at - place)
    assert math.degrees(math.acos(np.clip(line_of_sight @ to_point, -1.0, 1.0))) < 0.01
    assert math.degrees(math.asin(-line_of_sight[2])) == pytest.approx(59.0, abs=0.5)


def test_world_names_every_calibration_file_of_the_rig():
    """RPent's tests hold calibration files of the rig's cameras.

    `world.toml` names each of them: as the pose of a camera, or with the
    measurement that shows it is not the pose of the demo's picture.
    """
    fixtures = sorted((HERE.parent.parent / "tests/unit_tests/robots/dual_franka/fixtures").glob("*.yaml"))
    assert len(fixtures) >= 2
    text = (HERE / "world.toml").read_text()
    for path in fixtures:
        assert path.name in text, path.name


def test_fisheye_map_is_equidistant():
    # A ray at an angle from the axis lands at a distance from the centre
    # proportional to the angle; the width and the height each span the field.
    field, diagonal = 172.52, 200.0
    face, row, col, outside = renderer.fisheye_map(640, 480, field, diagonal)
    size = renderer.FISHEYE_FACE_PX

    for fraction in (0.25, 0.5, 0.75, 0.97):
        angle = math.radians(fraction * field / 2)
        right = int(320 + fraction * 320)  # `fraction` of the way to the right edge
        below = int(240 + fraction * 240)  # and of the way to the lower edge
        if angle < math.pi / 4:
            # The face ahead, a pinhole picture of 90 degrees.
            across = (math.tan(angle) + 1) / 2 * size
            expected = (0, size / 2, across), (0, across, size / 2)
        else:
            # The face to the right and the face below: the ray is 90 degrees
            # minus its angle before the middle of that face, on the side of
            # the face that borders the face ahead.
            across = (1 - 1 / math.tan(angle)) / 2 * size
            expected = (1, size / 2, across), (4, across, size / 2)
        for (at_row, at_col), (on_face, on_row, on_col) in zip(((240, right), (below, 320)), expected):
            assert face[at_row, at_col] == on_face, fraction
            assert row[at_row, at_col] == pytest.approx(on_row, abs=4), fraction
            assert col[at_row, at_col] == pytest.approx(on_col, abs=4), fraction
            assert not outside[at_row, at_col]
    # The lens shows 100 degrees from its axis: the picture reaches the four
    # edges of the frame, and only the corners are black (Lumos's recording:
    # the picture ends 709 px to 747 px from the middle of 1280 x 1280).
    x, y = np.meshgrid((np.arange(640) + 0.5) / 320 - 1, (np.arange(480) + 0.5) / 240 - 1)
    assert (outside == (np.hypot(x, y) > (diagonal / 2) / (field / 2))).all()
    assert not outside[240, 0] and not outside[0, 320] and not outside[240, 639] and not outside[479, 320]
    assert outside[0, 0] and outside[0, 639] and outside[479, 0] and outside[479, 639]
    # The part of the frame beyond a circle of 100 / 86.26 half-widths.
    assert outside.mean() == pytest.approx(0.0707, abs=0.002)


@pytest.mark.parametrize("name", ["left_wrist", "right_wrist"])
def test_wrist_camera_delivers_the_picture_of_the_lumos_fisheye(world, name):
    """The blue plate is where a 172.52 degree fisheye squeezed to 640 x 480 shows it.

    That is the frame RLinf's `LumosCamera` delivers on the rig. From the arms'
    reset pose the plate is more than 60 degrees off the camera's axis; a
    pinhole camera of 90 degrees does not show it at all. The picture reaches
    100 degrees from the axis, as the lens does, and shows the gripper whole.
    """
    directory, _ = world
    # The plate is put where the camera sees all of it, far from its axis,
    # clear of its own gripper.
    place = {"left_wrist": [0.52, 0.38, 0.0], "right_wrist": [0.40, -0.30, 0.0]}[name]
    simlink.command(directory, "reset_objects", poses={"blue_plate": place})
    simlink.command(directory, "wait_objects_at_rest")
    plate = simlink.command(directory, "object_poses")["objects"]["blue_plate"]["position"]
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    data = mujoco.MjData(model)
    _, qpos = renderer.read_state(np.memmap(directory / "state.bin", dtype=np.uint8, mode="r"))
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    field = CONFIG["cameras"]["wrist"][name]["fisheye_field_deg"]
    diagonal = CONFIG["cameras"]["wrist"][name]["fisheye_diagonal_field_deg"]

    def pixel(point):
        # The camera's frame: x right, y up, looking along -z.
        x, y, z = (point - data.camera(name).xpos) @ data.camera(name).xmat.reshape(3, 3)
        sideways = math.hypot(x, y)
        angle = math.atan2(sideways, -z)
        radius = angle / (math.radians(field) / 2) / sideways
        return (x * radius + 1) / 2 * 640, (1 - y * radius) / 2 * 480, math.degrees(angle)

    wait_frame(directory, name)
    camera = open_camera(name, depth=False)
    try:
        frame = camera.get_observation(timeout=8)["frame"].astype(int)
        intrinsics = camera.get_color_intrinsics()
    finally:
        camera.disconnect()
    # The picture fills the frame up to its four edges; the corners, more
    # than 100 degrees from the axis, are black.
    outside = renderer.fisheye_map(640, 480, field, diagonal)[3]
    assert not frame[outside].any()
    for strip in (frame[200:280, :6], frame[200:280, -6:], frame[:6, 280:360], frame[-6:, 280:360]):
        assert strip.any(), "the picture does not reach an edge of the frame"
    # The finger nearer the lens stands 0.04 m beside it. A renderer with
    # MuJoCo's default near plane cuts that finger open and shows the table
    # through it. The point looked at lies on the finger's outer link, 0.05 m
    # from the tool's axis on the lens's side of the line along which the
    # fingers open (x of the gripper's base), and 0.08 m further along the
    # tool's axis than the lens.
    camera_id = model.camera(name).id
    gripper = model.cam_bodyid[camera_id]
    lens = model.cam_pos[camera_id]
    on_finger = data.xpos[gripper] + data.xmat[gripper].reshape(3, 3) @ (
        math.copysign(0.05, lens[0]),
        0.0,
        lens[2] + 0.08,
    )
    col, row, angle = pixel(on_finger)
    assert 20 < angle < 33
    # The gripper is at the picture's left.
    assert col < 250 and abs(row - 240) < 40
    finger = frame[int(row) - 10 : int(row) + 11, int(col) - 10 : int(col) + 11]
    assert finger.max() < 100, "the table shows where the nearer finger is"
    blue = (frame[..., 0] > frame[..., 2] + 40) & (frame[..., 0] > 150)
    # The middle of the plate's eating surface, 4 mm above where it stands.
    col, row, angle = pixel(np.array(plate) + (0, 0, 0.004))
    assert angle > 60
    assert blue[int(row), int(col)], "the pixel at the plate's centre is not the blue plate"
    # The plate's rim is the outline of the blue area. A picture that is not
    # warped, or is warped to another field, has the outline 5 to 30 pixels off.
    inside = blue & np.roll(blue, 1, 0) & np.roll(blue, -1, 0) & np.roll(blue, 1, 1) & np.roll(blue, -1, 1)
    edge_row, edge_col = np.nonzero(blue & ~inside)
    mesh = ET.parse(directory / "scene.xml").getroot().find(".//asset/mesh[@name='blue_plate']")
    vertices = np.array(mesh.get("vertex").split(), dtype=float).reshape(-1, 3)
    radius, z = np.hypot(vertices[:, 0], vertices[:, 1]), vertices[:, 2]
    rim_r, height = radius.max(), z.max()
    # The outline is the rim where the camera looks over it, and the wall
    # below the rim on the camera's side; the wall is checked halfway up.
    wall_r = radius[np.abs(z - height / 2) < 0.006].max()
    checked = 0
    for turn in np.arange(12) * math.pi / 6:
        outward = np.array([math.cos(turn), math.sin(turn), 0.0])
        col, row, angle = pixel(np.array(plate) + rim_r * outward + (0, 0, height))
        if angle > diagonal / 2 - 1.5:
            continue  # at the black corners beyond the lens's field
        checked += 1
        wall_col, wall_row, _ = pixel(np.array(plate) + wall_r * outward + (0, 0, height / 2))
        off = min(
            np.hypot(edge_col - col, edge_row - row).min(),
            np.hypot(edge_col - wall_col, edge_row - wall_row).min(),
        )
        assert off <= 3, (name, angle)
    assert checked >= 5
    # The focal lengths are pixels per radian at the picture's centre.
    assert intrinsics["fx"] == pytest.approx(320 / (math.radians(field) / 2))
    assert intrinsics["fy"] == pytest.approx(240 / (math.radians(field) / 2))
    assert "kannala_brandt4" in intrinsics["distortion_model"]
    simlink.command(directory, "reset_objects")
    simlink.command(directory, "wait_objects_at_rest")


def _pin_hole(model, data, body, meshes, top_m=None):
    """The 6 mm hole for a dowel pin on the 50 mm circle of a flange: its place in the world.

    The hole is searched in the vertices of the body's meshes, in steps of 5
    degrees about the body's z axis; the four bolt holes of ISO 9409-1-50-4-M6
    stand at 45, 135, -135 and -45 degrees and are left out. `top_m` keeps the
    vertices within that distance of the body's highest one.
    """
    frame, origin = data.xmat[body].reshape(3, 3), data.xpos[body]
    vertices = []
    for geom in range(model.ngeom):
        mesh = model.geom_dataid[geom]
        if model.geom_bodyid[geom] != body or mesh < 0 or model.mesh(mesh).name not in meshes:
            continue
        local = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        in_world = local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        vertices.append((in_world - origin) @ frame)
    vertices = np.concatenate(vertices)
    if top_m is not None:
        vertices = vertices[vertices[:, 2] > vertices[:, 2].max() - top_m]
    found = []
    for azimuth in range(-180, 180, 5):
        if azimuth % 90 == 45:
            continue
        centre = 0.025 * np.array([math.cos(math.radians(azimuth)), math.sin(math.radians(azimuth))])
        distance = np.hypot(vertices[:, 0] - centre[0], vertices[:, 1] - centre[1])
        wall = distance[(distance > 0.001) & (distance < 0.0045)]
        if len(wall) >= 100 and np.mean(np.abs(wall - 0.003) < 0.0002) > 0.9:
            found.append(azimuth)
    assert len(found) == 1, found
    angle = math.radians(found[0])
    return found[0], origin + frame @ (0.025 * math.cos(angle), 0.025 * math.sin(angle), 0.0)


def test_gripper_is_turned_so_that_the_dowel_pin_fits(world):
    """The Robotiq's coupling sits on the flange as its dowel pin allows.

    Robotiq's manual: "Secure the gripper coupling on the robot wrist, and use
    the coupling dowel pin to align parts." The hole for that pin in the
    flange of the arm's last link and the one in the coupling are read from
    the meshes of the compiled scene; across the tool's axis they lie within
    1 mm of each other.
    """
    directory, _ = world
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for index in (0, 1):
        last_link = model.body(f"robot{index}_fr3_link7").id
        in_flange, flange_pin = _pin_hole(
            model, data, last_link, {"link7_0", "link7_1", "link7_2", "link7_3"}, top_m=0.02
        )
        in_coupling, coupling_pin = _pin_hole(
            model, data, model.body(f"robot{index}_2f85_base").id, {"2f85_base_coupling"}
        )
        # About the link's axis, and from the line along which the fingers open.
        assert (in_flange, in_coupling) == (0, 90)
        apart = (coupling_pin - flange_pin) @ data.xmat[last_link].reshape(3, 3)
        assert math.hypot(apart[0], apart[1]) < 0.001, (index, apart)


def test_wrist_cameras_sit_beside_a_finger_and_look_along_the_tool_axis(world):
    """The wrist cameras are mounted as the photos of the rig's mount show.

    Read back from the compiled scene, in the frame of each gripper's mounting
    face: the lens lies 17 degrees from the line along which the fingers open,
    on the side of the middle of the hand-guiding grip of the arm's last link,
    0.09 m from the tool's axis and 0.03 m below the mounting face; it looks
    along the tool's axis;
    and the picture's width runs along the line to the gripper, which puts the
    gripper at the picture's left (world.toml names what of this is an
    estimate).
    """
    directory, _ = world
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for index, name in enumerate(("left_wrist", "right_wrist")):
        camera = model.camera(name).id
        gripper = model.cam_bodyid[camera]
        assert model.body(gripper).name == f"robot{index}_2f85_base"
        frame = data.xmat[gripper].reshape(3, 3)
        place = (data.cam_xpos[camera] - data.xpos[gripper]) @ frame
        # Columns: the picture's right, its upper side, against the line of sight.
        axes = frame.T @ data.cam_xmat[camera].reshape(3, 3)
        pads = [
            (data.geom(f"robot{index}_2f85_{side}_pad1").xpos - data.xpos[gripper]) @ frame
            for side in ("left", "right")
        ]
        opening = (pads[1] - pads[0]) * (1, 1, 0)
        opening /= np.linalg.norm(opening)
        outwards = place * (1, 1, 0) / math.hypot(place[0], place[1])
        from_fingers = math.degrees(math.acos(abs(outwards @ opening)))
        assert from_fingers == pytest.approx(17, abs=0.5), (name, "not beside a finger")
        assert math.hypot(place[0], place[1]) == pytest.approx(0.09, abs=1e-4)
        assert place[2] == pytest.approx(0.03, abs=1e-6)
        assert -axes[:, 2] == pytest.approx((0, 0, 1), abs=1e-6), (name, "not along the tool axis")
        assert axes[:, 0] == pytest.approx(outwards, abs=1e-3), (name, "the gripper is not at the left")
        last_link = data.xmat[model.body(f"robot{index}_fr3_link7").id].reshape(3, 3)
        # The hand-guiding grip reaches from 0 to 90 degrees about the last
        # link's axis (its mesh); 45 degrees is its middle.
        grip = last_link @ (math.cos(math.pi / 4), math.sin(math.pi / 4), 0)
        # 17 degrees from the fingers' line towards the grip's middle is 28
        # degrees from that middle; on the fingers' line it is 45 degrees.
        from_grip = math.degrees(math.acos((frame @ outwards) @ grip))
        assert from_grip == pytest.approx(28, abs=1), (name, "not towards the hand-guiding grip")
        # The module and its plate are drawn where the lens is: the module
        # reaches from the gripper's body, 0.035 m from the axis, outwards.
        boxes = [
            g
            for g in range(model.ngeom)
            if model.geom_bodyid[g] == gripper
            and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
            and model.geom_contype[g] == 0
        ]
        module = min(boxes, key=lambda g: model.geom_rgba[g][:3].sum())
        centre = (data.geom_xpos[module] - data.xpos[gripper]) @ frame
        long_side = frame.T @ data.geom_xmat[module].reshape(3, 3)[:, 0]
        assert abs(long_side @ outwards) == pytest.approx(1, abs=1e-6)
        assert centre @ outwards - model.geom_size[module][0] == pytest.approx(0.035, abs=1e-4)
        assert centre[2] + model.geom_size[module][2] < place[2]


def test_fisheye_camera_has_no_depth():
    spec = {"fisheye_field_deg": 172.52, "depth": True}
    with pytest.raises(ValueError, match="renders no depth"):
        scene.camera_description(640, 480, spec)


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

    The plate stands where the scene puts it: both cameras, `base` too, have
    it in their picture there. Pi0.5 gets the picture of `base`.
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
        simlink.command(directory, "reset_objects")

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
        # An object that lies on another one starts and stays that much higher.
        above = spec.get("z_above_table_m", 0.0)
        assert table + above - 0.008 < position[2] < table + above + 0.03, spec["name"]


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
    # Where the scene has nothing, a camera sees the colour of the room's walls.
    skybox = next(t for t in asset.findall("texture") if t.get("type") == "skybox")
    room = [float(v) for v in skybox.get("rgb1").split()]
    assert room == pytest.approx(CONFIG["lighting"]["room_color"])
    meshes = {m.get("name") for m in asset.findall("mesh")}
    dishes = {s["name"] for s in CONFIG["objects"] if s["kind"] in ("plate", "bowl", "cup")}
    assert dishes <= meshes
    # What collides is not what is drawn: the collision parts are in the
    # group the cameras leave out.
    for name in dishes:
        body = next(b for b in root.iter("body") if b.get("name") == name)
        drawn = [g for g in body.findall("geom") if g.get("group") == "2"]
        assert [g.get("type") for g in drawn] == ["mesh"], name


def test_plates_have_the_round_wall_of_the_plates_in_the_video(world):
    # The plates of the demo video are deep plates with a round wall. A flat
    # plate, whose wall runs straight from the foot to the rim, fails, and so
    # does the wall the plates had before (see below).
    directory, _ = world
    root = ET.parse(directory / "scene.xml").getroot()
    for spec in (s for s in CONFIG["objects"] if s["kind"] == "plate"):
        mesh = root.find(f".//asset/mesh[@name='{spec['name']}']")
        vertices = np.array(mesh.get("vertex").split(), dtype=float).reshape(-1, 3)
        radius, z = np.hypot(vertices[:, 0], vertices[:, 1]), vertices[:, 2]
        height, rim = z.max(), radius.max()
        foot = radius[z < 1e-6].max()
        # 0.33 of the rim's radius high, as the blue plate on the table at
        # 0.9 s and the green plate in the basket at 5.5 s (0.30 for the blue
        # plate in the gripper at 5.5 s): 33 mm for a rim of 200 mm. The ring
        # of the foot is 100 px of the rim's 166.6 px at 5.5 s.
        assert height == pytest.approx(0.033, abs=0.003), spec["name"]
        assert 2 * rim == pytest.approx(0.200, abs=0.004), spec["name"]
        assert foot / rim == pytest.approx(0.60, abs=0.03), spec["name"]
        # The wall's outer surface: the mesh's points that have no other point
        # further out at their height or below it.
        points = np.unique(np.column_stack([radius, z]).round(5), axis=0)
        outer = np.array(
            [
                p
                for p in points
                if not np.any(
                    (points[:, 0] >= p[0]) & (points[:, 1] <= p[1]) & np.any(points != p, axis=1)
                )
            ]
        )
        outer = outer[np.argsort(outer[:, 1])]
        # The wall whose outline lies on the plate's in three views of the
        # demo video (the blue plate on the table at 0.9 s, the blue plate in
        # a gripper and the green plate in the basket at 5.5 s), drawn
        # through the ellipse of the rim in each and read to 1.5 px, 2 mm.
        # The wall the plates had before, read at one end of the plate in one
        # frame, is 14.3 mm, 22.6 mm and 29.7 mm inside the rim at the last
        # three depths.
        for below, inside in (
            (0.0070, 0.0020),
            (0.0115, 0.0040),
            (0.0130, 0.0053),
            (0.0182, 0.0100),
            (0.0227, 0.0155),
            (0.0265, 0.0215),
        ):
            at = np.interp(outer[-1, 1] - below, outer[:, 1], outer[:, 0])
            assert rim - at == pytest.approx(inside, abs=0.0020), (spec["name"], below)
        # The wall is thin: at the rim, no more than 3 mm from inside to outside.
        at_rim = radius[z > height - 1e-6]
        assert 0.001 < at_rim.max() - at_rim.min() <= 0.003, spec["name"]


def test_bowls_have_the_size_and_the_round_wall_of_the_bowl_in_the_video(world):
    # The bowl under the green plate in the basket, in the demo video's frame
    # at 5.5 s, with that plate's rim (179 px, 200 mm) as the scale: 115 mm
    # across where it comes out under the plate, read to 6 mm, and 50 mm
    # high, read to 4 mm. A bowl of 140 mm with a straight wall, as the
    # bowls were before, fails the width and the wall.
    directory, _ = world
    root = ET.parse(directory / "scene.xml").getroot()
    bowls = [s for s in CONFIG["objects"] if s["kind"] == "bowl"]
    assert bowls
    for spec in bowls:
        mesh = root.find(f".//asset/mesh[@name='{spec['name']}']")
        vertices = np.array(mesh.get("vertex").split(), dtype=float).reshape(-1, 3)
        radius, z = np.hypot(vertices[:, 0], vertices[:, 1]), vertices[:, 2]
        height, rim = z.max(), radius.max()
        assert 2 * rim == pytest.approx(0.115, abs=0.006), spec["name"]
        assert height == pytest.approx(0.050, abs=0.004), spec["name"]
        # The outer surface at four depths below the rim, read to 2 px,
        # 2.2 mm, on the outline drawn over the frame. A straight wall from
        # the rim to a foot of half the rim is 3.7 mm and 8.8 mm further
        # inside at the first two depths.
        points = np.unique(np.column_stack([radius, z]).round(5), axis=0)
        outer = np.array(
            [
                p
                for p in points
                if not np.any(
                    (points[:, 0] >= p[0]) & (points[:, 1] <= p[1]) & np.any(points != p, axis=1)
                )
            ]
        )
        outer = outer[np.argsort(outer[:, 1])]
        for below, inside in ((0.0086, 0.0012), (0.0236, 0.0048), (0.0374, 0.0150), (0.0460, 0.0259)):
            at = np.interp(height - below, outer[:, 1], outer[:, 0])
            assert rim - at == pytest.approx(inside, abs=0.0025), (spec["name"], below)


def test_green_plate_lies_on_the_bowl_in_the_basket(world):
    """The basket holds a bowl with the green plate on it, as in RPent's run.

    In the filmed frame of RPent's run at 5.5 s a grey-blue bowl stands in
    the basket and the green plate lies on its rim; the rig's D455 shows the
    bowl under the plate at 16 s. The plate's bottom is then one bowl's
    height, 50 mm, above the basket's floor.
    """
    directory, _ = world
    simlink.command(directory, "reset_objects")
    simlink.command(directory, "wait_objects_at_rest")
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    data = mujoco.MjData(model)
    _, qpos = renderer.read_state(np.memmap(directory / "state.bin", dtype=np.uint8, mode="r"))
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    basket, bowl, plate = (data.body(n) for n in ("basket", "blue_bowl", "green_plate"))
    inside = np.abs(bowl.xpos[:2] - basket.xpos[:2]) < _basket_half_sides(model, data)
    assert inside.all(), "the bowl does not stand in the basket"
    assert np.linalg.norm(plate.xpos[:2] - bowl.xpos[:2]) < 0.01
    assert plate.xpos[2] - bowl.xpos[2] == pytest.approx(0.050, abs=0.004)
    # The plate lies on the bowl's rim, level to 3 degrees.
    assert math.degrees(math.acos(plate.xmat.reshape(3, 3)[2, 2])) < 3.0


def test_blue_plate_lies_off_the_corner_of_the_basket_as_in_the_video(world):
    """Where the blue plate lies before the grasp, read back from the compiled scene.

    In the video of the demo (0.9 s) the plate lies off the basket's corner on
    the side of the arms and of the right arm.
    """
    directory, _ = world
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    plate, basket = (data.body(n).xpos[:2].copy() for n in ("blue_plate", "basket"))
    # 0.16 m towards the arms and 0.26 m towards the right arm, read to 0.05 m.
    assert plate - basket == pytest.approx([-0.16, -0.26], abs=0.05)
    # The plate lies beside the basket, not under it: its rim of 0.10 m ends
    # 0.05 m from the basket's corner.
    outside = np.maximum(np.abs(plate - basket) - _basket_half_sides(model, data), 0.0)
    assert 0.12 < np.linalg.norm(outside) < 0.19


def _footprint(model, data, name):
    """The corners of a box-shaped object on the table, from the boxes that collide.

    In the world, in the order (-x, -y), (-x, +y), (+x, +y), (+x, -y) of the
    object's own frame.
    """
    body = model.body(name).id
    half = np.zeros(2)
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == body and model.geom_contype[g]:
            turn = np.zeros(9)
            mujoco.mju_quat2Mat(turn, model.geom_quat[g])
            half = np.maximum(half, np.abs(model.geom_pos[g][:2]) + np.abs(turn.reshape(3, 3)[:2]) @ model.geom_size[g])
    turn = data.xmat[body].reshape(3, 3)[:2, :2]
    return np.array([data.xpos[body][:2] + turn @ (half * s) for s in ((-1, -1), (-1, 1), (1, 1), (1, -1))])


def _basket_half_sides(model, data):
    """Half the basket's extent along x and along y of the world."""
    corners = _footprint(model, data, "basket")
    return (corners.max(axis=0) - corners.min(axis=0)) / 2


def test_basket_and_cups_stand_as_in_rpents_run_of_the_video(world):
    """The basket's rim and the cups' places, read back from the compiled scene.

    Measured in the picture the rig's D455 recorded in RPent's run
    (real-world-demo01.mp4, 16 s) on the table's plane: the basket's rim gives
    the picture's two vanishing points, the rim of the plate in the basket
    (200 mm, 144 px) the scale. Corners and cups are read to 3 px, which moves
    a place by 0.03 m; the basket's height, which is not measured, moves it by
    0.02 m more.
    """
    directory, _ = world
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    basket = data.body("basket").xpos[:2].copy()
    # The long sides run across the table, away from the arms: 0.289 m along
    # x and 0.215 m along y, read to 0.03 m.
    assert 2 * _basket_half_sides(model, data) == pytest.approx([0.289, 0.215], abs=0.03)
    # Both cups stand on the basket's right arm's side, further from the arms
    # than its middle.
    for name, offset in (("pink_cup", (0.135, -0.255)), ("blue_cup", (0.224, -0.238))):
        assert data.body(name).xpos[:2] - basket == pytest.approx(offset, abs=0.05), name


def test_d455_shows_the_scene_where_the_rigs_picture_shows_it(world):
    """The rig's own picture against the compiled scene and its `d455` camera.

    Points of the picture the rig's D455 recorded in RPent's run
    (real-world-demo01.mp4, 16 s; the picture fills x 188 to 1123 and y 236 to
    937 of the frame) are read in pixels of the frame. The compiled scene's
    points are followed through the compiled camera into that frame.

    The camera has the field of a D455's colour picture at 640 x 480. Its
    place and direction are the ones with which the arms' own points, the
    table's three edges and the basket's rim lie where the picture shows
    them, with the table top 0.20 m above the arms' bases. The arms tie the
    scene to the arms: RPent's configuration places the left arm 0.69 m from
    the right arm.
    """
    directory, _ = world
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = data.camera("d455")
    at, axes = camera.xpos, camera.xmat.reshape(3, 3)
    # 386 px at 640 x 480: the D455's colour sensor of 1280 x 800 with 647 px,
    # cropped to 1067 x 800 and scaled to 640 x 480 (RealSense's help centre).
    assert model.cam_fovy[camera.id] == pytest.approx(2 * math.degrees(math.atan(240 / 386)), abs=0.3)
    focal = 240 / math.tan(math.radians(model.cam_fovy[camera.id]) / 2)
    table = CONFIG["table"]
    top = table["top_z_m"]

    def in_frame(point):
        # The camera's frame: x right, y up, looking along -z.
        x, y, z = (np.asarray(point, dtype=float) - at) @ axes
        assert z < 0, "the point is behind the camera"
        u, v = 320 - focal * x / z, 240 + focal * y / z
        return np.array([188 + u * 701 / 480, 236 + v * 701 / 480])

    def off_line(pixel, start, end):
        a, b = in_frame(start), in_frame(end)
        normal = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a)
        return abs((np.asarray(pixel) - a) @ normal)

    # The left arm: its second joint, 0.333 m above its base, read to 6 px,
    # and the middle of its column below that joint.
    left_base = data.body("robot0_fr3_link0").xpos
    assert left_base[:2] == pytest.approx([0.01, 0.69])
    assert in_frame(data.body("robot0_fr3_link1").xpos) == pytest.approx([550, 508], abs=10)
    for height in (0.05, 0.25):
        assert in_frame(left_base + (0, 0, height))[0] == pytest.approx(557, abs=8), height
    # The right arm's column stands at the picture's left edge, read to 15 px.
    assert in_frame(data.body("robot1_fr3_link0").xpos + (0, 0, 0.2))[0] == pytest.approx(226, abs=30)
    # The table's three edges in the picture, read to 3 px: the one on the
    # arms' side, the end on the left arm's side and the one away from the arms.
    (x0, x1), y1 = table["x_range_m"], table["y_range_m"][1]
    for pixel in ((368, 681), (448, 644), (528, 606), (608, 570), (668, 543), (728, 518)):
        assert off_line(pixel, (x0, 0.0, top), (x0, y1, top)) < 8, pixel
    for pixel in ((800, 535), (900, 557), (1000, 580), (1100, 602)):
        assert off_line(pixel, (x0, y1, top), (x1, y1, top)) < 8, pixel
    for pixel in ((1107, 607), (1075, 650), (1040, 700), (990, 760), (960, 810), (940, 850)):
        assert off_line(pixel, (x1, 0.3, top), (x1, y1, top)) < 8, pixel
    # The basket's rim, 0.10 m above the table: the corner on the left of the
    # picture, the far one, the one on the right and the near one. The rim is
    # the part of the picture the camera fits worst: 11 px.
    read = ((625, 615), (723, 585), (883, 642), (790, 689))
    for corner, pixel in zip(_footprint(model, data, "basket"), read):
        assert in_frame((*corner, top + 0.10)) == pytest.approx(pixel, abs=15), pixel
    # The feet of the cups.
    for name, pixel in (("pink_cup", (692.5, 809)), ("blue_cup", (768, 844))):
        assert in_frame((*data.body(name).xpos[:2], top)) == pytest.approx(pixel, abs=6), name
    # The cardboard box: its lower left corner, its lower corner nearest the
    # camera, and its upper corner over that one, 0.10 m above the table. In
    # the picture the upper corner stands 5 px beside the lower one, in the
    # scene 15 px.
    box = _footprint(model, data, "cardboard_box")
    assert in_frame((*box[0], top)) == pytest.approx((850, 598), abs=8)
    assert in_frame((*box[3], top)) == pytest.approx((972, 623), abs=8)
    assert in_frame((*box[3], top + 0.10)) == pytest.approx((977, 572), abs=12)
    # The box stands on the table.
    assert box[:, 1].max() <= y1 + 0.005


def test_cups_have_the_size_the_rigs_camera_recorded(world):
    # In the same picture the cups are 67 and 66 mm across the rim, 90 and
    # 91 mm high and 42 and 47 mm across the foot, read to 5 mm.
    directory, _ = world
    root = ET.parse(directory / "scene.xml").getroot()
    for spec in (s for s in CONFIG["objects"] if s["kind"] == "cup"):
        mesh = root.find(f".//asset/mesh[@name='{spec['name']}']")
        vertices = np.array(mesh.get("vertex").split(), dtype=float).reshape(-1, 3)
        radius, z = np.hypot(vertices[:, 0], vertices[:, 1]), vertices[:, 2]
        assert 2 * radius.max() == pytest.approx(0.0665, abs=0.005), spec["name"]
        assert z.max() == pytest.approx(0.0905, abs=0.005), spec["name"]
        assert 2 * radius[z < 1e-6].max() == pytest.approx(0.0445, abs=0.005), spec["name"]


def test_objects_weigh_what_their_kind_states(world):
    # The mass of a body is the mass of what collides; what is only seen adds
    # none. A visual mesh with MuJoCo's default density makes a plate 1.7 kg.
    directory, _ = world
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    kg = {"basket": 0.5, "cardboard_box": 0.35, "plate": 0.12, "bowl": 0.10, "cup": 0.06}
    for spec in CONFIG["objects"]:
        assert model.body(spec["name"]).mass[0] == pytest.approx(kg[spec["kind"]]), spec["name"]


def test_grippers_of_the_scene_are_the_gripper_of_the_manual(world):
    """What the world compiled, read back: mass, force limit, stop and pads."""
    directory, _ = world
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    for robot in ("robot0", "robot1"):
        base = model.body(f"{robot}_2f85_base")
        # Robotiq's manual, 5.2.3: 921 g. The housing of the wrist camera is
        # on the same body and has no mass.
        assert model.body_subtreemass[base.id] == pytest.approx(0.921, abs=1e-6), robot
        # The force limit for 79 N between the pads (manual, Fig. 4-4), and
        # the stop of the driver joints with the pads 85 mm apart.
        actuator = model.actuator(f"{robot}_2f85_fingers_actuator")
        assert actuator.forcerange == pytest.approx([-9.25, 9.25]), robot
        for finger in ("left", "right"):
            joint = model.joint(f"{robot}_2f85_{finger}_driver_joint")
            assert joint.range[0] == pytest.approx(0.0212 / 0.97, abs=1e-6), robot
        # The pads are those of the NBR fingertip of the manual's Fig. 5-7:
        # 22 mm wide and 37.5 mm long (drawn: 22 and 38).
        for finger in ("left", "right"):
            pads = [model.geom(f"{robot}_2f85_{finger}_pad{i}") for i in (1, 2)]
            assert 2000 * pads[0].size[1] == pytest.approx(22.0)
            assert 2000 * (pads[0].size[2] + pads[1].size[2]) == pytest.approx(37.5)


def test_right_arm_lifts_the_blue_plate_by_its_rim(world, arms):
    """RLinf's drivers close the Robotiq on the plate's rim and lift the plate.

    The grasp is the one Pi0.5 ended the fourth `vla_right_grasp` sample in:
    the point between the pads 23 mm above the table top, over the plate's
    wall. RLinf's
    Cartesian impedance tracker pulls with 20 N at most (1000 N/m on an error
    clipped to 20 mm), of which the plate of 0.12 kg takes 1.2 N.
    """
    directory, ready = world
    arm = arms["right"]
    grasp_from_plate = np.array([0.0185, -0.0804])
    grasp_quat = np.array([-0.6692, 0.7045, -0.0705, 0.2255])
    table = CONFIG["table"]["top_z_m"]
    simlink.command(directory, "reset_objects")
    simlink.command(directory, "wait_objects_at_rest")

    def plate():
        return np.array(simlink.command(directory, "object_poses")["objects"]["blue_plate"]["position"])

    def pads_z():
        return pad_point(arm.get_state().tcp_pose)[2]

    def go(xyz, steps):
        # Targets as RLinf's environment sends them: one per 0.1 s of the arms' clock.
        start = pad_point(arm.get_state().tcp_pose)
        turn = Slerp([0, 1], Rotation.from_quat([start[3:], grasp_quat]))
        for i in range(1, steps + 1):
            f = i / steps
            position = start[:3] + f * (np.asarray(xyz) - start[:3])
            arm.move_tcp_pose(tool_point(np.concatenate([position, turn(f).as_quat()])))
            wait_sim(directory, 0.1)

    at_rest = plate()
    grasp_xy = at_rest[:2] + grasp_from_plate
    gripper = RobotiqGripper(port=ready["grippers"]["right"])
    gripper.connect()
    try:
        go((*grasp_xy, table + 0.12), 50)
        go((*grasp_xy, table + 0.023), 25)
        assert np.linalg.norm(plate() - at_rest) < 0.002, "the open gripper moved the plate"
        gripper.close()
        simlink.command(directory, "wait_gripper_idle", side="right")
        # The closing fingers reach the table and push the arm up: 17 mm
        # against the tracker's 20 N (55 mm against the 8 N of RLinf's
        # default compliance).
        closed_z = pads_z()
        assert closed_z - (table + 0.023) < 0.030
        go((*grasp_xy, closed_z + 0.10), 20)
        wait_sim(directory, 1.0)
        assert pads_z() - closed_z > 0.09
        # The fingers hold the wall: they report 13.7 mm; closed on themselves
        # they report 8.7 mm (position 229), open 84 mm.
        assert 0.010 < gripper.position < 0.020
        # The plate's centre comes up 70 mm: it hangs 30 degrees from level.
        assert plate()[2] - at_rest[2] > 0.06, "the plate did not come up with the gripper"
        go((*grasp_xy, table + 0.06), 20)
        gripper.open()
        simlink.command(directory, "wait_gripper_idle", side="right")
        go((*grasp_xy, table + 0.12), 15)
    finally:
        gripper.disconnect()
        arm.reset_joint(CONFIG["arms"]["right_reset_q"])
        simlink.command(directory, "reset_objects")
        simlink.command(directory, "wait_objects_at_rest")


# The 1 % quantile of the right tool point's height in the states Pi0.5 was
# trained on, in the right arm's base: value 12 of `state` in
# `id_0/norm_stats.json` of the checkpoint.
TRAINED_RIGHT_TOOL_Z_Q01 = 0.336


def test_right_gripper_on_the_table_reports_the_lowest_height_pi05_was_trained_on(world, arms):
    """The lowest height the right arm can report lies at the end of the training states.

    On the rig the right gripper takes the dishes from the table, and 1 % of
    the states Pi0.5 was trained on have the right tool point below 0.336 m.
    The right arm is sent 20 mm below the table top over the free table, in
    the orientation of its reset pose, 41 degrees from straight down. RLinf's
    Cartesian impedance tracker presses with 20 N at most, so the gripper
    stops on the table top, and the arm reports 0.322 m, the flange's
    height. The rig's table top is
    read to 0.03 m. With the table top at 0.32 m the arm reports 0.44 m, and
    with the tool point between the pads 0.21 m.
    """
    directory, _ = world
    arm = arms["right"]
    table = CONFIG["table"]["top_z_m"]
    over = np.array([0.45, 0.05])

    def go(z, steps):
        # `z` is the height of the point between the pads.
        start = pad_point(arm.get_state().tcp_pose)
        for i in range(1, steps + 1):
            target = start.copy()
            target[:3] += i / steps * (np.array([*over, z]) - start[:3])
            arm.move_tcp_pose(tool_point(target))
            wait_sim(directory, 0.1)

    try:
        go(table + 0.12, 50)
        go(table - 0.02, 30)
        wait_sim(directory, 1.0)
        z = arm.get_state().tcp_pose[2]
        assert z > table, "the gripper went through the table top"
        assert TRAINED_RIGHT_TOOL_Z_Q01 - 0.030 < z <= TRAINED_RIGHT_TOOL_Z_Q01
        go(table + 0.12, 30)
    finally:
        arm.reset_joint(CONFIG["arms"]["right_reset_q"])


def test_right_arm_rises_as_fast_as_the_rig_in_the_video(world, arms):
    """The right arm follows a rise of 0.20 m/s, the lift of the demo video.

    In the video (6.4 times the rig's speed) the plate's free end rises 193 px
    in the 6 frames after the plate leaves the table (frames 47 to 53): 0.26 m
    in 1.28 s at the 1.35 mm per pixel of the plate at rest, 0.20 m/s, read
    to 5 px per frame. With RLinf's default compliance the law of franky's
    tracker holds the tool point to 0.126 m/s (1000 N/m on an error clipped
    to 8 mm, against a damping of 2 sqrt(1000) N s/m); robot.yaml sets the
    compliance of RLinf's dual-Franka rig configurations.
    """
    directory, _ = world
    arm = arms["right"]
    table = CONFIG["table"]["top_z_m"]
    over = np.array([0.45, 0.05])

    def go(z, steps):
        # `z` is the height of the point between the pads.
        start = pad_point(arm.get_state().tcp_pose)
        for i in range(1, steps + 1):
            target = start.copy()
            target[:3] += i / steps * (np.array([*over, z]) - start[:3])
            arm.move_tcp_pose(tool_point(target))
            wait_sim(directory, 0.1)

    try:
        go(table + 0.12, 50)
        go(table + 0.03, 40)
        wait_sim(directory, 1.5)
        start_z = pad_point(arm.get_state().tcp_pose)[2]
        # 13 targets of 20 mm, one per 0.1 s of the arms' clock.
        go(start_z + 0.26, 13)
        assert pad_point(arm.get_state().tcp_pose)[2] - start_z > 0.23
        go(table + 0.12, 30)
    finally:
        arm.reset_joint(CONFIG["arms"]["right_reset_q"])


def test_pads_along_the_plates_wall_lift_the_plate_level(world, arms):
    """With its pads along the plate's wall, the gripper lifts the plate level.

    The wall of the plate leans 37 degrees from upright between 7 mm and
    20 mm below its rim (the wall of the plates in three views of the demo
    video). Between pads that stand upright the plate turns until the wall
    lies along the pads: it hangs 27 degrees with the tool axis 5 degrees
    from straight down and 30 degrees with it straight down. On the rig the
    right gripper holds the lifted plate 28 degrees from level (the rig's D455
    picture in the demo video at 7.0 s, rim 139.6 px by 98.0 px: 26.6 to 29.3
    degrees over 2 px of reading and the spread of the fitted camera); how
    far its tool leans there is not shown. With the wall the plates had
    before, which leans 50 degrees, the plate hangs 9 and 4 degrees with the
    tool axis 35 and 40 degrees from straight down, and 34 degrees with it 5
    degrees from straight down.
    """
    directory, ready = world
    arm = arms["right"]
    table = CONFIG["table"]["top_z_m"]
    simlink.command(directory, "reset_objects")
    simlink.command(directory, "wait_objects_at_rest")
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    data = mujoco.MjData(model)

    def plate():
        _, qpos = renderer.read_state(np.memmap(directory / "state.bin", dtype=np.uint8, mode="r"))
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        body = data.body("blue_plate")
        return body.xpos.copy(), body.xmat.reshape(3, 3).copy()

    at_rest, _ = plate()
    # Towards the right arm's base, where the arm reaches the rim.
    radial = -at_rest[:2] / np.linalg.norm(at_rest[:2])
    radial = np.array([*radial, 0.0])
    lean = math.radians(37)
    tool_z = -(math.sin(lean) * radial + math.cos(lean) * np.array([0.0, 0.0, 1.0]))
    tool_x = math.cos(lean) * radial - math.sin(lean) * np.array([0.0, 0.0, 1.0])
    quat = Rotation.from_matrix(np.column_stack([tool_x, np.cross(tool_z, tool_x), tool_z])).as_quat()
    xy = at_rest[:2] + 0.0885 * radial[:2]

    def go(z, steps):
        # `z` is the height of the point between the pads.
        start = pad_point(arm.get_state().tcp_pose)
        turn = Slerp([0, 1], Rotation.from_quat([start[3:], quat]))
        for i in range(1, steps + 1):
            f = i / steps
            position = start[:3] + f * (np.array([*xy, z]) - start[:3])
            arm.move_tcp_pose(tool_point(np.concatenate([position, turn(f).as_quat()])))
            wait_sim(directory, 0.1)

    gripper = RobotiqGripper(port=ready["grippers"]["right"])
    gripper.connect()
    try:
        go(table + 0.12, 50)
        go(table + 0.016, 25)
        gripper.close()
        simlink.command(directory, "wait_gripper_idle", side="right")
        closed_z = pad_point(arm.get_state().tcp_pose)[2]
        go(closed_z + 0.10, 20)
        wait_sim(directory, 2.0)
        position, rotation = plate()
        assert position[2] - at_rest[2] > 0.08, "the plate did not come up with the gripper"
        # The plate hangs 5.4 degrees from level, its free end down, with the
        # tool axis 36.3 degrees from straight down (measured).
        assert math.degrees(math.acos(rotation[2, 2])) < 6.5
        go(table + 0.05, 20)
        gripper.open()
        simlink.command(directory, "wait_gripper_idle", side="right")
        go(table + 0.12, 15)
    finally:
        gripper.disconnect()
        arm.reset_joint(CONFIG["arms"]["right_reset_q"])
        simlink.command(directory, "reset_objects")
        simlink.command(directory, "wait_objects_at_rest")


def test_arms_keep_their_1_khz_clock(world):
    directory, _ = world
    before = simlink.command(directory, "status")
    wait_sim(directory, 2.0)
    after = simlink.command(directory, "status")
    sim = after["sim_time_s"] - before["sim_time_s"]
    wall = after["wall_time_s"] - before["wall_time_s"]
    # One second of the arms' clock is one second of wall-clock time.
    assert sim / wall == pytest.approx(1.0, abs=0.02)
