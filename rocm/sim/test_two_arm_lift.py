# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests of rocm/sim/two_arm_lift.py, in the simulation environment.

    .venv-dual-franka-sim/bin/python -m pytest rocm/sim/test_two_arm_lift.py \
        -p no:cacheprovider

Each test runs robosuite's ``TwoArmLift`` in MuJoCo; no GPU compute, no model.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).with_name("two_arm_lift.py")
_spec = importlib.util.spec_from_file_location("two_arm_lift", SCRIPT)
sim = importlib.util.module_from_spec(_spec)
sys.modules["two_arm_lift"] = sim
_spec.loader.exec_module(sim)

# Each seed is another place and another turn of the pot.
SEEDS = (0, 1, 2, 3, 4)


@pytest.mark.parametrize("seed", SEEDS)
def test_both_arms_lift_the_pot(seed: int) -> None:
    result = sim.run_episode(seed)
    # robosuite's own TwoArmLift._check_success(), on every step of the hold.
    assert result.success, result.failures
    assert result.stalled_phase is None
    # robosuite's own grasp check: each gripper holds its own handle.
    assert result.grasped == [True, True]
    # robosuite asks for more than 0.10 m above the table.
    assert result.pot_rise_m > 0.15
    # Lifted by both arms together, the pot stays level.
    assert result.max_tilt_deg < 5.0
    assert list(result.steps_per_phase) == list(sim.PHASES)


class _GrippersStayOpen(sim.TwoArmLiftController):
    def gripper_command(self) -> float:
        return -1.0


def test_the_pot_stays_down_when_no_gripper_closes() -> None:
    result = sim.run_episode(0, controller=_GrippersStayOpen())
    assert result.success is False
    assert result.grasped == [False, False]
    assert result.pot_rise_m < 0.01
    assert "_check_success() was false on 40 of the 40 steps" in result.failures[0]


class _HandleOutOfReach(sim.TwoArmLiftController):
    def _target(self, arm: int, obs: dict):
        position, rotation = super()._target(arm, obs)
        # Three metres above the table: no arm gets there.
        return position + np.array([0.0, 0.0, 3.0]), rotation


def test_a_phase_that_does_not_end_is_reported_as_stalled() -> None:
    result = sim.run_episode(0, controller=_HandleOutOfReach())
    assert result.success is False
    assert result.stalled_phase == "approach"
    assert result.steps == sim.PHASE_LIMIT
    assert f"did not end in {sim.PHASE_LIMIT} steps" in result.failures[0]


def test_the_same_seed_gives_the_same_episode() -> None:
    first = sim.run_episode(3)
    second = sim.run_episode(3)
    assert first == second


def test_grasp_rotation_puts_the_fingers_along_the_radial_line() -> None:
    radial = np.array([3.0, 4.0])
    rotation = sim.grasp_rotation(radial, flip=False)
    np.testing.assert_allclose(rotation[:, 0], [0.6, 0.8, 0.0])
    np.testing.assert_allclose(rotation[:, 2], [0.0, 0.0, -1.0])
    # A rotation matrix: orthonormal and right-handed.
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    flipped = sim.grasp_rotation(radial, flip=True)
    np.testing.assert_allclose(flipped[:, 0], [-0.6, -0.8, 0.0])
    assert np.linalg.det(flipped) == pytest.approx(1.0)


def test_rotation_error_is_the_turn_from_current_to_target() -> None:
    current = sim.grasp_rotation(np.array([1.0, 0.0]), flip=False)
    target = sim.grasp_rotation(np.array([0.0, 1.0]), flip=False)
    # A quarter turn about the vertical, counter-clockwise seen from above.
    np.testing.assert_allclose(
        sim.rotation_error(target, current), [0.0, 0.0, np.pi / 2], atol=1e-6
    )
    np.testing.assert_allclose(
        sim.rotation_error(current, current), [0.0, 0.0, 0.0], atol=1e-6
    )
    # Never the long way round: three quarters back is one quarter forward.
    np.testing.assert_allclose(
        sim.rotation_error(current, target), [0.0, 0.0, -np.pi / 2], atol=1e-6
    )


def test_the_fingers_of_the_model_open_along_the_x_axis_of_the_grip_site() -> None:
    # grasp_rotation() relies on this property of robosuite's Panda gripper.
    env = sim.make_env()
    try:
        env.reset()
        for robot in env.robots:
            gripper = robot.gripper["right"]
            pads = [
                np.mean(
                    [
                        env.sim.data.geom_xpos[env.sim.model.geom_name2id(name)]
                        for name in gripper.important_geoms[side]
                    ],
                    axis=0,
                )
                for side in ("left_fingerpad", "right_fingerpad")
            ]
            site = env.sim.data.site_xmat[robot.eef_site_id["right"]].reshape(3, 3)
            between = site.T @ (pads[0] - pads[1])
            assert abs(between[0]) > 0.04
            assert abs(between[1]) < 0.002
            assert abs(between[2]) < 0.002
    finally:
        env.close()


def test_the_video_holds_one_frame_per_step_and_the_run_reports_it(
    tmp_path: Path,
) -> None:
    import imageio

    video = tmp_path / "out" / "two_arm_lift.mp4"
    done = subprocess.run(
        [sys.executable, str(SCRIPT), "--seed", "0", "--video", str(video)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    report = json.loads(done.stdout[done.stdout.index("{") :])
    assert report["success"] is True
    assert report["video"] == str(video)
    # One frame before each step and one after the last.
    assert report["frames"] == report["steps"] + 1
    reader = imageio.get_reader(video)
    try:
        assert reader.count_frames() == report["frames"]
        assert reader.get_meta_data()["fps"] == sim.CONTROL_FREQ
        first = reader.get_data(0)
        last = reader.get_data(report["frames"] - 1)
    finally:
        reader.close()
    assert first.shape == (sim.FRAME_HEIGHT, sim.FRAME_WIDTH * len(sim.CAMERAS), 3)
    # The picture is a drawn scene: not one flat colour, and not noise.
    for frame in (first, last):
        assert frame[40:].std() > 10
        assert _roughness(frame[40:]) < 0.08
    # The scene moved.
    assert np.abs(first[40:].astype(int) - last[40:].astype(int)).mean() > 1


def _roughness(picture: np.ndarray) -> float:
    """Share of pixels that differ strongly from their right neighbour.

    Measured on 20 Dec 2026: 0.03 for the drawn scene, 0.3 to 0.97 for the
    noise that a damaged render context returns.
    """
    steps = np.abs(np.diff(picture.astype(int), axis=1)).sum(axis=2)
    return float((steps > 60).mean())


def test_the_pictures_stay_the_drawn_scene_after_a_reset_and_a_collection() -> None:
    # robosuite's hard reset builds a second render context, and collecting
    # the first one damages the second: make_env() must keep one context.
    import gc

    from mujoco.egl import egl_ext as EGL

    np.random.seed(0)
    env = sim.make_env(render=True)
    try:
        context = env.sim._render_context_offscreen
        env.reset()
        assert env.sim._render_context_offscreen is context
        before = {
            name: env.sim.render(camera_name=name, width=320, height=240).copy()
            for name in sim.CAMERAS
        }
        assert not np.array_equal(before["frontview"], before["agentview"])
        gc.collect()
        assert EGL.eglGetCurrentContext()
        for name in sim.CAMERAS:
            after = env.sim.render(camera_name=name, width=320, height=240)
            np.testing.assert_array_equal(after, before[name])
            assert _roughness(after) < 0.08
    finally:
        env.close()


def test_a_reset_draws_another_place_of_the_pot() -> None:
    np.random.seed(0)
    env = sim.make_env()
    try:
        first = env.reset()["pot_pos"].copy()
        second = env.reset()["pot_pos"].copy()
        assert np.linalg.norm(first - second) > 1e-4
    finally:
        env.close()


def test_the_run_exits_with_1_when_the_lift_fails(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sim, "TwoArmLiftController", _GrippersStayOpen)
    monkeypatch.setattr(sys, "argv", ["two_arm_lift.py", "--seed", "0"])
    with pytest.raises(SystemExit) as stopped:
        sim.main()
    assert stopped.value.code == 1
    assert json.loads(capsys.readouterr().out)["success"] is False
