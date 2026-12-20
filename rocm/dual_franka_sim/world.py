"""The simulated rig of RPent's `dual_franka` robot, as one process.

It stands where the hardware of the real rig stands, and nowhere else:

* Each arm answers on libfranka's network protocol (franky-sim), so RLinf's
  arm driver `FrankyArm`, franky and libfranka run unchanged. The robot
  configuration names a loopback address where the real one names the arm.
* Each Robotiq 2F-85 answers Modbus RTU on a pseudo-terminal
  (robotiq_modbus.py), so RLinf's `RobotiqGripper` runs unchanged. The robot
  configuration names the pseudo-terminal where the real one names the USB
  serial adapter.
* The cameras are rendered by renderer.py into shared memory, from which the
  camera driver of drivers.py reads the frames.

Run with the world's own environment (world.txt), from RPent's directory::

    .venv-dual-franka-sim/bin/python rocm/dual_franka_sim/world.py

It prints `READY` followed by one line of JSON when every part answers, and
runs until it receives SIGINT, SIGTERM or the command `shutdown`.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from franky_sim import SimulationServer
from franky_sim.base_simulator import BaseRobot, RobotParameters
from franky_sim.mujoco_simulator import (
    MUJOCO_DEFAULT_KP,
    MUJOCO_DEFAULT_KV,
    FrankaMujocoRobot,
    MujocoSimulator,
    _get_joint_addresses,
)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import robotiq_modbus  # noqa: E402
import scene  # noqa: E402

DEFAULT_CONFIG = HERE / "world.toml"
DEFAULT_SIM_DIR = Path("/dev/shm/rpent_dual_franka_sim")
SIDES = ("left", "right")
STEP_S = 0.001
# Threads of Mesa's software renderer, per camera.
RENDER_THREADS = 4
# state.bin: `seq` uint64 (odd while written), simulation time float64, qpos.
STATE_HEADER_BYTES = 16


# ----------------------------------------------------------------------
# Arm with a Robotiq gripper
# ----------------------------------------------------------------------


class MujocoGripperBody:
    """The fingers of one Robotiq gripper in the MuJoCo scene.

    The Modbus thread sets the goal and reads the position; the simulation
    thread moves the actuator's control towards the goal at the commanded
    speed and stores what it measures.
    """

    def __init__(self) -> None:
        self._goal = 0
        self._rate = robotiq_modbus.speed_register_to_units_per_s(255)
        self._ctrl = 0.0
        self._position = 0
        self._moving = False

    def set_goal(self, position: int, speed: int, force: int) -> None:
        self._rate = robotiq_modbus.speed_register_to_units_per_s(speed)
        self._goal = position
        self._moving = True

    def position(self) -> int:
        return self._position

    def is_moving(self) -> bool:
        return self._moving

    def next_ctrl(self) -> float:
        step = self._rate * STEP_S
        error = self._goal - self._ctrl
        self._ctrl += max(-step, min(step, error))
        return self._ctrl

    def measured(self, tendon_length: float, tendon_velocity: float) -> None:
        self._position = int(
            round(255 * max(0.0, min(1.0, tendon_length / scene.ROBOTIQ_TENDON_CLOSED)))
        )
        self._moving = self._ctrl != self._goal or abs(tendon_velocity) > 0.05


class RobotiqFr3(FrankaMujocoRobot):
    """franky-sim's arm, carrying a Robotiq 2F-85 where it has the Franka Hand.

    The arm is franky-sim's, unchanged. Without the Franka Hand there is no
    gripper server on the libfranka side: the Robotiq is driven over its own
    serial line, as on the real rig.
    """

    def __init__(
        self, initial_q, robot_parameters: RobotParameters, residual_friction_nm: float
    ) -> None:
        BaseRobot.__init__(
            self,
            robot_parameters=robot_parameters,
            kp=MUJOCO_DEFAULT_KP,
            kv=MUJOCO_DEFAULT_KV,
            has_gripper=False,
        )
        self._initial_q = tuple(initial_q)
        self._initial_hand_width = 0.0
        self._applied_torques = np.zeros(7)
        self._model = None
        self._data = None
        self._qpos_addrs = []
        self._dof_addrs = []
        self._finger_qpos_addrs = []
        self._finger_dof_addrs = []
        self.gripper = MujocoGripperBody()
        self._gripper_actuator = -1
        self._gripper_tendon = -1
        self._residual_friction = float(residual_friction_nm)
        self._model_friction = np.zeros(7)
        self._own_controller = False

    def _attach_to_scene(self, model, data, prefix: str) -> None:
        self._model = model
        self._data = data
        self._qpos_addrs, self._dof_addrs = _get_joint_addresses(model, prefix)
        gripper = prefix + scene.ROBOTIQ_PREFIX
        self._gripper_actuator = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, gripper + "fingers_actuator"
        )
        self._gripper_tendon = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_TENDON, gripper + "split"
        )
        if self._gripper_actuator < 0 or self._gripper_tendon < 0:
            raise ValueError(f"the scene has no Robotiq gripper named {gripper}")
        self._model_friction = model.dof_frictionloss[self._dof_addrs].copy()

    def _joint_position_control(self, target_q: np.ndarray) -> None:
        self._own_controller = True
        try:
            super()._joint_position_control(target_q)
        finally:
            self._own_controller = False

    def _joint_velocity_control(self, target_dq: np.ndarray) -> None:
        self._own_controller = True
        try:
            super()._joint_velocity_control(target_dq)
        finally:
            self._own_controller = False

    def _torque_control(self, torques: np.ndarray) -> None:
        # A torque that a controller commands over libfranka reaches the real
        # arm's links with the motor friction compensated (Franka's libfranka
        # documentation, "External Controller": tau_c = tau_d + tau_f + tau_g).
        # franky-sim adds tau_g only, and its arm model has dry joint
        # friction. So that friction acts on the arm's own joint controller,
        # which franky-sim tuned with it, and not on a commanded torque.
        self._model.dof_frictionloss[self._dof_addrs] = (
            self._model_friction if self._own_controller else self._residual_friction
        )
        super()._torque_control(torques)

    def _pre_step(self) -> None:
        if self._data is not None:
            self._data.ctrl[self._gripper_actuator] = self.gripper.next_ctrl()

    def _post_step(self) -> None:
        super()._post_step()
        self.gripper.measured(
            float(self._data.ten_length[self._gripper_tendon]),
            float(self._data.ten_velocity[self._gripper_tendon]),
        )

    def set_hand_goal(self, width: float, max_velocity: float, max_force: float) -> None:
        raise RuntimeError("this arm has no Franka Hand; the Robotiq is on its serial line")

    def _get_hand_width(self) -> float:
        return 0.0


def robot_parameters(gripper_cfg: dict, geometry: scene.RobotiqGeometry) -> RobotParameters:
    """The load and tool point the arm's controller compensates and reports."""
    yaw = math.radians(gripper_cfg["yaw_deg"])
    rot = np.array(
        [[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
    )
    inertia = rot @ geometry.inertia @ rot.T
    return RobotParameters(
        ee_mass=geometry.mass,
        ee_com=tuple(float(v) for v in rot @ geometry.com),
        ee_tcp_xyz=(0.0, 0.0, float(gripper_cfg["tcp_offset_m"])),
        ee_tcp_rpy=(0.0, 0.0, math.radians(gripper_cfg["tcp_yaw_deg"])),
        ee_inertia=tuple(float(v) for v in inertia.flatten(order="F")),
    )


class RigSimulator(MujocoSimulator):
    """franky-sim's MuJoCo simulator with the rig's grippers, table and objects."""

    def __init__(self, cfg: dict) -> None:
        super().__init__(enable_visualization=False)
        self.cfg = cfg
        self._robotiq = scene.load_robotiq()
        scene.add_robotiq_assets(self._scene, self._robotiq)
        params = robot_parameters(cfg["gripper"], scene.robotiq_geometry())
        width, height = cfg["cameras"]["width"], cfg["cameras"]["height"]
        visual = self._scene.find("visual")
        ET.SubElement(visual, "global", offwidth=str(width), offheight=str(height))

        positions = []
        for index, side in enumerate(SIDES):
            position = cfg["arms"][f"{side}_position_m"]
            positions.append(position)
            initial_q = cfg["arms"][f"{side}_reset_q"]
            super().add_robot(initial_q=initial_q, robot_parameters=params, position=tuple(position))
            # franky-sim made its own robot object for the arm it added; ours
            # takes its place, with the same arm and the Robotiq gripper.
            self._robots[-1] = RobotiqFr3(
                initial_q, params, cfg["arms"]["commanded_torque_friction_nm"]
            )
            prefix = f"robot{index}_"
            robot_body = self._worldbody[-1]
            gripper_prefix = scene.replace_hand_with_robotiq(
                self._scene,
                robot_body,
                prefix,
                self._robotiq,
                math.radians(cfg["gripper"]["yaw_deg"]),
            )
            gripper_body = next(
                b for b in robot_body.iter("body") if b.get("name") == gripper_prefix + "base"
            )
            scene.add_wrist_camera(
                gripper_body, f"{side}_wrist", cfg["cameras"]["wrist"][f"{side}_wrist"]
            )

        table = cfg["table"]
        scene.add_floor(self._worldbody, table, positions)
        scene.add_table(self._worldbody, self._scene.find("asset"), table)
        scene.set_lighting(self._scene, self._worldbody, cfg["lighting"])
        scene.set_arm_accent(self._scene.find("asset"), cfg["arms"]["accent_color"])
        self.object_names = scene.add_objects(
            self._worldbody, self._scene.find("asset"), cfg["objects"], table["top_z_m"]
        )
        for name, spec in cfg["cameras"]["fixed"].items():
            scene.add_fixed_camera(self._worldbody, name, spec)
        self._object_qpos: dict[str, slice] = {}
        self._object_dofs: dict[str, slice] = {}
        self._object_initial: dict[str, np.ndarray] = {}

    @property
    def camera_specs(self) -> dict[str, dict]:
        return {**self.cfg["cameras"]["fixed"], **self.cfg["cameras"]["wrist"]}

    def arm(self, side: str) -> RobotiqFr3:
        return self._robots[SIDES.index(side)]

    def scene_xml(self) -> str:
        return ET.tostring(self._scene, encoding="unicode")

    def _start(self) -> None:
        super()._start()
        model = self._mj_model
        for name in self.object_names:
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            qadr, dadr = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
            self._object_qpos[name] = slice(qadr, qadr + 7)
            self._object_dofs[name] = slice(dadr, dadr + 6)
            self._object_initial[name] = model.qpos0[qadr : qadr + 7].copy()
        self.reset_objects()

    def reset_objects(self, poses: dict | None = None) -> None:
        """Put every object back where world.toml has it, at rest.

        `poses` places named objects elsewhere on the table: `[x, y, yaw_deg]`
        in `right_base`, at the height world.toml gives the object.
        """
        unknown = set(poses or {}) - set(self.object_names)
        if unknown:
            raise ValueError(f"no such object: {sorted(unknown)}")
        data = self._mj_data
        for name in self.object_names:
            qpos = self._object_initial[name].copy()
            if poses and name in poses:
                x, y, yaw_deg = poses[name]
                qpos[:2] = (x, y)
                qpos[3:] = scene.yaw_quat(math.radians(yaw_deg))
            data.qpos[self._object_qpos[name]] = qpos
            data.qvel[self._object_dofs[name]] = 0.0
        mujoco.mj_forward(self._mj_model, data)

    def objects_at_rest(self, speed_m_s: float) -> bool:
        data = self._mj_data
        return all(
            np.linalg.norm(data.qvel[self._object_dofs[name]][:3]) <= speed_m_s
            for name in self.object_names
        )

    def object_poses(self) -> dict[str, dict]:
        data = self._mj_data
        poses = {}
        for name in self.object_names:
            q = data.qpos[self._object_qpos[name]]
            # MuJoCo stores w first; the pose is given x, y, z, w as in RLinf.
            poses[name] = {
                "position": [float(v) for v in q[:3]],
                "quat_xyzw": [float(q[4]), float(q[5]), float(q[6]), float(q[3])],
                "speed_m_s": float(np.linalg.norm(data.qvel[self._object_dofs[name]][:3])),
            }
        return poses


# ----------------------------------------------------------------------
# The process
# ----------------------------------------------------------------------


class StateWriter:
    """Publishes the simulation state for the renderers, in shared memory."""

    def __init__(self, path: Path, nq: int) -> None:
        size = STATE_HEADER_BYTES + 8 * nq
        with open(path, "wb") as handle:
            handle.truncate(size)
        self._map = np.memmap(path, dtype=np.uint8, mode="r+", shape=(size,))
        self._seq = self._map[:8].view("<u8")
        self._time = self._map[8:16].view("<f8")
        self._qpos = self._map[16:].view("<f8")

    def write(self, sim_time: float, qpos: np.ndarray) -> None:
        # Odd while the state is being written: a reader then reads again.
        self._seq[0] += 1
        self._time[0] = sim_time
        self._qpos[:] = qpos
        self._seq[0] += 1


class ControlSocket:
    """Takes commands as lines of JSON on a Unix socket.

    The commands are executed by the simulation thread between two steps; the
    reply is sent when the command has been executed.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        if path.exists():
            path.unlink()
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(str(path))
        self._server.listen(8)
        self.pending: queue.Queue = queue.Queue()
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        with conn, conn.makefile("rw") as stream:
            for line in stream:
                reply: queue.Queue = queue.Queue()
                try:
                    self.pending.put((json.loads(line), reply))
                    answer = reply.get()
                except Exception as exc:  # a malformed line is answered, not dropped
                    answer = {"error": f"{type(exc).__name__}: {exc}"}
                stream.write(json.dumps(answer) + "\n")
                stream.flush()

    def close(self) -> None:
        self._server.close()
        if self.path.exists():
            self.path.unlink()


def write_calibration(path: Path, camera: str, pose: np.ndarray) -> None:
    """Write a camera's pose as the easy_handeye file RPent's perception reads.

    `transformation` is the pose of the camera's colour optical frame in
    `right_base` (eye on base), as easy_handeye stores it.
    """
    rot = pose[:3, :3]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.flatten())  # w, x, y, z
    x, y, z = pose[:3, 3]
    path.write_text(
        "parameters:\n"
        "  eye_on_hand: false\n"
        "  robot_base_frame: right_base\n"
        f"  tracking_base_frame: {camera}_color_optical_frame\n"
        "transformation:\n"
        f"  x: {x:.9f}\n  y: {y:.9f}\n  z: {z:.9f}\n"
        f"  qx: {quat[1]:.9f}\n  qy: {quat[2]:.9f}\n  qz: {quat[3]:.9f}\n  qw: {quat[0]:.9f}\n"
    )


def run(cfg: dict, sim_dir: Path, render: bool, egl_device: str) -> int:
    sim_dir.mkdir(parents=True, exist_ok=True)
    # Let `sleep` wake this process within a microsecond of the time asked for
    # (prctl PR_SET_TIMERSLACK, in nanoseconds); the default is 50 microseconds.
    ctypes.CDLL("libc.so.6").prctl(29, 1000)
    sim = RigSimulator(cfg)
    hosts = [cfg["arms"][f"{side}_host"] for side in SIDES]
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    renderers: list[subprocess.Popen] = []
    slaves: list[robotiq_modbus.RobotiqModbusSlave] = []
    control = None

    with sim, SimulationServer(sim, hostname_candidates=hosts) as server:
        model, data = sim.model, sim.data
        (sim_dir / "scene.xml").write_text(sim.scene_xml())
        state = StateWriter(sim_dir / "state.bin", model.nq)
        state.write(0.0, data.qpos)
        sim.register_post_step_callback(lambda _: state.write(data.time, data.qpos))

        try:
            ports = {}
            for side in SIDES:
                slave = robotiq_modbus.RobotiqModbusSlave(
                    sim.arm(side).gripper, sim_dir / f"gripper_{side}"
                )
                ports[side] = str(slave.start())
                slaves.append(slave)

            cam_cfg = cfg["cameras"]
            cameras = {}
            for name, spec in sim.camera_specs.items():
                cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
                cameras[name] = {
                    **scene.camera_intrinsics(cam_cfg["width"], cam_cfg["height"], spec["fovy_deg"]),
                    "fps": cam_cfg["fps"],
                    "depth": bool(spec["depth"]),
                }
                if name in cfg["cameras"]["fixed"]:
                    pose = scene.optical_pose_in_world(data.cam_xpos[cam_id], data.cam_xmat[cam_id])
                    calibration = sim_dir / f"{name}_camera.yaml"
                    write_calibration(calibration, name, pose)
                    cameras[name]["calibration"] = str(calibration)
            (sim_dir / "cameras.json").write_text(json.dumps(cameras, indent=2))

            if render:
                for name in cameras:
                    renderers.append(
                        subprocess.Popen(
                            [
                                sys.executable,
                                str(HERE / "renderer.py"),
                                "--sim-dir",
                                str(sim_dir),
                                "--camera",
                                name,
                                "--egl-device",
                                egl_device,
                            ],
                            stdout=subprocess.PIPE,
                            text=True,
                            # The software renderer takes a thread per core
                            # unless told otherwise; the arms' loop needs its own.
                            env={**os.environ, "LP_NUM_THREADS": str(RENDER_THREADS)},
                        )
                    )
                for name, proc in zip(cameras, renderers):
                    # Each renderer prints one line when its first frame is written.
                    line = proc.stdout.readline()
                    if not line.startswith("READY"):
                        raise RuntimeError(f"the renderer of camera {name} did not start: {line!r}")
                    cameras[name]["renderer"] = json.loads(line[len("READY") :])["renderer"]

            control = ControlSocket(sim_dir / "control.sock")
            ready = {
                "pid": os.getpid(),
                "sim_dir": str(sim_dir),
                "arms": {side: server.robot_servers[i].hostname for i, side in enumerate(SIDES)},
                "grippers": ports,
                "cameras": cameras,
                "objects": sim.object_names,
            }
            (sim_dir / "world.json").write_text(json.dumps(ready, indent=2))
            print("READY " + json.dumps(ready), flush=True)

            steps = 0
            late_steps = 0
            started = time.monotonic()
            waiting: list = []

            def execute(command: dict):
                """The reply to a command, or the condition a `wait_...` waits for."""
                name = command.get("cmd")
                if name == "status":
                    return {
                        "sim_time_s": float(data.time),
                        "wall_time_s": time.monotonic() - started,
                        "steps": steps,
                        "late_steps": late_steps,
                    }
                if name == "object_poses":
                    return {"sim_time_s": float(data.time), "objects": sim.object_poses()}
                if name == "reset_objects":
                    sim.reset_objects(command.get("poses"))
                    return {"sim_time_s": float(data.time), "objects": sim.object_poses()}
                if name == "wait_sim_time":
                    until = float(command["until_s"])
                    return lambda: data.time >= until
                if name == "wait_gripper_idle":
                    gripper = sim.arm(command["side"]).gripper
                    return lambda: not gripper.is_moving()
                if name == "wait_objects_at_rest":
                    speed = float(command.get("speed_m_s", 0.002))
                    return lambda: sim.objects_at_rest(speed)
                if name == "shutdown":
                    stop.set()
                    return {"ok": True}
                raise ValueError(f"unknown command {name!r}")

            deadline = started
            while not stop.is_set():
                while not control.pending.empty():
                    command, reply = control.pending.get()
                    try:
                        answer = execute(command)
                    except Exception as exc:
                        answer = {"error": f"{type(exc).__name__}: {exc}"}
                    if callable(answer):
                        waiting.append((answer, reply))
                    else:
                        reply.put(answer)
                # A `wait_...` command is answered by the step that makes it true.
                for entry in list(waiting):
                    condition, reply = entry
                    if condition():
                        waiting.remove(entry)
                        reply.put({"sim_time_s": float(data.time)})
                server.run_once(realtime=False)
                steps += 1
                # The arms' clock is 1 kHz of wall-clock time, as on the real
                # rig. Each step has its own deadline, so a step that came
                # late is made up for by the next ones.
                deadline += STEP_S
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
                elif remaining < -STEP_S:
                    late_steps += 1
        finally:
            for proc in renderers:
                proc.terminate()
            for slave in slaves:
                slave.stop()
            if control is not None:
                control.close()
    return 0


def load_config(path: Path) -> dict:
    with open(path, "rb") as handle:
        cfg = tomllib.load(handle)
    texture = cfg["table"].get("texture")
    if texture:
        cfg["table"]["texture"] = str((path.parent / Path(texture).expanduser()).resolve())
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--sim-dir", type=Path, default=DEFAULT_SIM_DIR)
    parser.add_argument(
        "--no-render", action="store_true", help="start no camera renderer (arms and grippers only)"
    )
    parser.add_argument(
        "--egl-device",
        default="software",
        choices=("software", "gpu"),
        help="what renders the cameras: Mesa's software device on the CPU (default) or the GPU",
    )
    args = parser.parse_args()
    return run(load_config(args.config), args.sim_dir, not args.no_render, args.egl_device)


if __name__ == "__main__":
    sys.exit(main())
