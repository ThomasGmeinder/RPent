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

"""Two simulated Franka Panda arms lift one pot together (robosuite ``TwoArmLift``).

RPent has no simulator for ``dual_franka``; this stands in for the rig. The
task is robosuite's own: two Panda arms face each other across a table, each
grips one handle of a pot, and both lift it. The arms are driven by a scripted
controller that reads robosuite's observation (the two gripper poses and the
two handle positions) and writes robosuite's action (per arm a change of
gripper pose and a gripper command). No model and no torch are involved.

Run it in the simulation environment ``.venv-dual-franka-sim``::

    .venv-dual-franka-sim/bin/python rocm/sim/two_arm_lift.py --seed 0 \
        --video rocm/sim/out/two_arm_lift.mp4

The episode passes when robosuite's own ``TwoArmLift._check_success()`` is true
on every step of the last phase (the pot held more than 0.10 m above the
table). The result is printed as JSON; the exit status is 0 on a pass.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

# MuJoCo chooses its renderer when robosuite is imported: EGL draws without a
# display.
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import robosuite  # noqa: E402
import robosuite.utils.transform_utils as T  # noqa: E402

CONTROL_FREQ = 20  # controller steps per second of simulated time
# What one unit of action means, from robosuite's default_panda.json
# (`output_max` of the OSC_POSE controller).
POSITION_STEP = 0.05  # metres
ROTATION_STEP = 0.5  # radians

HOVER_HEIGHT = 0.10  # metres above the handle before descending
GRASP_DEPTH = 0.005  # metres below the handle's centre when gripping
LIFT_HEIGHT = 0.20  # metres; robosuite asks for more than 0.10
LIFT_SPEED = 0.10  # metres per second of simulated time
GRIP_STEPS = 20  # steps the grippers close before the lift starts
HOLD_STEPS = 40  # steps the pot is held up at the end
PHASE_LIMIT = 200  # steps after which a phase counts as stalled

PHASES = ("approach", "descend", "grip", "lift", "hold")
CAMERAS = ("frontview", "agentview")
FRAME_WIDTH = 640
FRAME_HEIGHT = 480


def make_env(render: bool = False):
    """Robosuite's ``TwoArmLift`` with two Panda arms facing each other.

    Args:
        render: Create the offscreen renderer that the video needs.

    Returns:
        The robosuite environment; its action is 14 numbers, 7 per arm.
    """
    config = robosuite.load_composite_controller_config(robot="Panda")
    # The controller then reads the six pose numbers in the world frame, so
    # that both arms are told directions in the same frame.
    config["body_parts"]["right"]["input_ref_frame"] = "world"
    return robosuite.make(
        "TwoArmLift",
        robots=["Panda", "Panda"],
        env_configuration="opposed",
        controller_configs=config,
        has_renderer=False,
        has_offscreen_renderer=render,
        use_camera_obs=False,
        control_freq=CONTROL_FREQ,
        horizon=len(PHASES) * PHASE_LIMIT,
        ignore_done=True,
        # One simulation and one render context for the life of the
        # environment. With robosuite's default (True) each reset builds new
        # ones, and when Python later collects the old render context, its
        # destructor frees its OpenGL objects while the new EGL context is
        # current: the pictures turn to noise (measured here on 20 Dec 2026
        # with robosuite 1.5.1; the cause is described in
        # https://github.com/air-embodied-brain/Zetta-Embodiment/pull/31).
        # A reset still draws a new place and turn of the pot.
        hard_reset=False,
    )


def grasp_rotation(radial_xy: np.ndarray, flip: bool) -> np.ndarray:
    """The gripper orientation that closes the fingers across a handle.

    The fingers of the Panda gripper open along the x axis of its grip site,
    and the bar of a handle runs across the line from the pot's centre to the
    handle. The fingers therefore have to lie along that line.

    Args:
        radial_xy: Direction from the pot's centre to the handle, in the
            table plane.
        flip: Point the site's x axis against that direction instead of
            along it (the two are the same grasp).

    Returns:
        Rotation matrix of the grip site in the world frame: x along the
        radial direction, z pointing down.
    """
    x = np.array([radial_xy[0], radial_xy[1], 0.0])
    x /= np.linalg.norm(x)
    if flip:
        x = -x
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, np.cross(z, x), z])


def rotation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """The rotation that turns ``current`` into ``target``.

    Args:
        target: Rotation matrix to reach.
        current: Rotation matrix now.

    Returns:
        Axis times angle in radians, in the world frame; the angle is at
        most pi.
    """
    quat = T.mat2quat(target @ current.T)
    if quat[3] < 0:
        quat = -quat
    return T.quat2axisangle(quat)


class TwoArmLiftController:
    """Scripted controller: both arms reach, grip and lift in the same phase.

    The phase is shared by the two arms, and the lift follows one height ramp
    for both, so that the pot stays level.
    """

    def __init__(self) -> None:
        self.phase = PHASES[0]
        self.phase_steps = 0
        self.steps_per_phase: dict[str, int] = {}
        self.stalled = False
        self._flip: list[bool | None] = [None, None]
        self._rotation: list[np.ndarray | None] = [None, None]
        self._grasp_position: list[np.ndarray | None] = [None, None]

    def _advance(self) -> None:
        self.steps_per_phase[self.phase] = self.phase_steps
        self.phase = PHASES[PHASES.index(self.phase) + 1]
        self.phase_steps = 0

    def _target(self, arm: int, obs: dict) -> tuple[np.ndarray, np.ndarray]:
        """Position and orientation the arm's grip site is sent to now."""
        handle = obs[f"handle{arm}_xpos"]
        if self.phase in ("approach", "descend"):
            current = T.quat2mat(obs[f"robot{arm}_eef_quat_site"])
            radial = (handle - obs["pot_pos"])[:2]
            if self._flip[arm] is None:
                # Decided once: the turn that is the shorter one at the start.
                self._flip[arm] = bool(radial @ current[:2, 0] < 0)
            self._rotation[arm] = grasp_rotation(radial, self._flip[arm])
            above = HOVER_HEIGHT if self.phase == "approach" else -GRASP_DEPTH
            return handle + np.array([0.0, 0.0, above]), self._rotation[arm]
        position = self._grasp_position[arm].copy()
        if self.phase in ("lift", "hold"):
            seconds = self.phase_steps / CONTROL_FREQ
            rise = LIFT_HEIGHT if self.phase == "hold" else LIFT_SPEED * seconds
            position[2] += min(LIFT_HEIGHT, rise)
        return position, self._rotation[arm]

    def act(self, obs: dict) -> np.ndarray:
        """One action for both arms from robosuite's observation.

        Args:
            obs: Robosuite's observation of ``TwoArmLift``.

        Returns:
            14 numbers in [-1, 1]: per arm three of position change, three
            of rotation, and the gripper (-1 open, 1 closed).
        """
        action = np.zeros(14)
        position_errors = []
        angle_errors = []
        for arm in (0, 1):
            position, rotation = self._target(arm, obs)
            move = position - obs[f"robot{arm}_eef_pos"]
            turn = rotation_error(
                rotation, T.quat2mat(obs[f"robot{arm}_eef_quat_site"])
            )
            start = 7 * arm
            action[start : start + 3] = np.clip(move / POSITION_STEP, -1.0, 1.0)
            action[start + 3 : start + 6] = np.clip(turn / ROTATION_STEP, -1.0, 1.0)
            action[start + 6] = self.gripper_command()
            position_errors.append(np.linalg.norm(move))
            angle_errors.append(np.linalg.norm(turn))

        self.phase_steps += 1
        if self.phase == "approach":
            done = max(position_errors) < 0.015 and max(angle_errors) < np.radians(4)
        elif self.phase == "descend":
            done = max(position_errors) < 0.006 and max(angle_errors) < np.radians(4)
        elif self.phase == "grip":
            done = self.phase_steps >= GRIP_STEPS
        elif self.phase == "lift":
            done = self.phase_steps >= LIFT_HEIGHT / LIFT_SPEED * CONTROL_FREQ
        else:
            done = False
        if done:
            if self.phase == "descend":
                # The grip and the lift start from where each gripper is now.
                for arm in (0, 1):
                    self._grasp_position[arm] = obs[f"robot{arm}_eef_pos"].copy()
            self._advance()
        elif self.phase != "hold" and self.phase_steps >= PHASE_LIMIT:
            self.stalled = True
        return action

    def gripper_command(self) -> float:
        """The gripper number of the action: -1 open, 1 closed."""
        return -1.0 if self.phase in ("approach", "descend") else 1.0


@dataclass
class EpisodeResult:
    """What one episode did; ``success`` is robosuite's own check."""

    seed: int
    success: bool
    steps: int
    steps_per_phase: dict[str, int]
    stalled_phase: str | None
    grasped: list[bool]
    pot_rise_m: float
    max_tilt_deg: float
    video: str | None = None
    frames: int = 0
    failures: list[str] = field(default_factory=list)


def _pot_rise(env) -> float:
    """Height of the pot's bottom above the table top, as robosuite reads it."""
    bottom = env.sim.data.site_xpos[env.pot_center_id][2] - env.pot.top_offset[2]
    return float(bottom - env.sim.data.site_xpos[env.table_top_id][2])


def _pot_tilt_deg(obs: dict) -> float:
    """Angle between the pot's upward axis and the vertical, in degrees."""
    upward = T.quat2mat(obs["pot_quat"])[:, 2]
    return float(np.degrees(np.arccos(np.clip(upward[2], -1.0, 1.0))))


def _frame(env, text: str) -> np.ndarray:
    """One video frame: the two cameras side by side, with a line of text."""
    from PIL import Image, ImageDraw

    views = [
        # MuJoCo draws the picture bottom row first.
        env.sim.render(camera_name=name, width=FRAME_WIDTH, height=FRAME_HEIGHT)[::-1]
        for name in CAMERAS
    ]
    picture = Image.fromarray(np.concatenate(views, axis=1))
    draw = ImageDraw.Draw(picture)
    draw.rectangle([0, 0, picture.width, 18], fill=(0, 0, 0))
    draw.text((6, 3), text, fill=(255, 255, 255))
    return np.asarray(picture)


def run_episode(
    seed: int,
    video: Path | None = None,
    controller: TwoArmLiftController | None = None,
) -> EpisodeResult:
    """Run one episode of the scripted lift.

    Args:
        seed: Seed of numpy's global generator, from which robosuite draws
            where the pot stands and how it is turned.
        video: Write the episode as an H.264 video to this path.
        controller: The controller to run; a new ``TwoArmLiftController``
            when not given.

    Returns:
        What the episode did.
    """
    controller = controller or TwoArmLiftController()
    np.random.seed(seed)
    env = make_env(render=video is not None)
    writer = None
    frames = 0
    try:
        obs = env.reset()
        if video is not None:
            import imageio

            video.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(
                video, fps=CONTROL_FREQ, codec="libx264", macro_block_size=None
            )
        held = []
        max_tilt = 0.0
        steps = 0
        while not controller.stalled:
            if writer is not None:
                writer.append_data(
                    _frame(
                        env,
                        f"TwoArmLift, two Panda arms, seed {seed}   "
                        f"t = {steps / CONTROL_FREQ:4.1f} s   "
                        f"phase: {controller.phase:8s}  "
                        f"pot {_pot_rise(env) * 100:5.1f} cm above the table   "
                        f"robosuite success: {bool(env._check_success())}",
                    )
                )
                frames += 1
            if controller.phase == "hold" and controller.phase_steps >= HOLD_STEPS:
                break
            phase = controller.phase
            obs, _, _, _ = env.step(controller.act(obs))
            steps += 1
            if phase in ("lift", "hold"):
                max_tilt = max(max_tilt, _pot_tilt_deg(obs))
            if phase == "hold":
                held.append(bool(env._check_success()))

        grasped = [
            bool(
                env._check_grasp(
                    gripper=env.robots[arm].gripper,
                    object_geoms=getattr(env.pot, f"handle{arm}_geoms"),
                )
            )
            for arm in (0, 1)
        ]
        failures = []
        if controller.stalled:
            failures.append(
                f"phase {controller.phase} did not end in {PHASE_LIMIT} steps"
            )
        elif not all(held):
            failures.append(
                f"robosuite's _check_success() was false on {held.count(False)} "
                f"of the {len(held)} steps of the hold phase"
            )
        steps_per_phase = dict(controller.steps_per_phase)
        steps_per_phase[controller.phase] = controller.phase_steps
        return EpisodeResult(
            seed=seed,
            success=not failures,
            steps=steps,
            steps_per_phase=steps_per_phase,
            stalled_phase=controller.phase if controller.stalled else None,
            grasped=grasped,
            pot_rise_m=round(_pot_rise(env), 4),
            max_tilt_deg=round(max_tilt, 2),
            video=str(video) if video is not None else None,
            frames=frames,
            failures=failures,
        )
    finally:
        if writer is not None:
            writer.close()
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video", type=Path, default=None)
    args = parser.parse_args()
    result = run_episode(args.seed, video=args.video)
    print(json.dumps(asdict(result), indent=2))
    raise SystemExit(0 if result.success else 1)


if __name__ == "__main__":
    main()
