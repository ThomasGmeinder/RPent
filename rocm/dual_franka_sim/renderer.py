"""Renders one camera of the simulated rig into shared memory.

world.py starts one of these per camera. It reads the simulation state that
world.py publishes (`state.bin`), renders the camera at the camera's frame
rate, and writes the picture to `camera_<name>.bin`, where the camera driver
of drivers.py reads it. It is a process of its own so that rendering never
holds up the 1 kHz loop that answers the arms.

By default it renders on the CPU, with Mesa's software EGL device. The GPU is
used only when it is started with `--egl-device gpu`.

Frame file: 16 bytes header (`seq` uint64, `sim_time` float64), the picture
as BGR uint8 (height x width x 3), then, for a camera with depth, the depth in
millimetres as uint16 (height x width). `seq` is odd while a frame is written.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

FRAME_HEADER_BYTES = 16
DEPTH_UNIT_M = 0.001
# Depth the camera reports nothing for, as a RealSense does beyond its range.
MAX_DEPTH_M = 10.0
# A fisheye camera is rendered as a square pinhole picture of this size and
# field of view, which `fisheye_map` warps: MuJoCo's OpenGL renderer draws no
# fisheye projection (MuJoCo 4.2.0: only its Warp renderer does).
FISHEYE_SOURCE_PX = 960
FISHEYE_SOURCE_FOVY_DEG = 150.0


def select_egl_device(kind: str) -> int:
    """Index of the EGL device to render on: Mesa's software device or the first other.

    Reads the list of devices. It creates no display and no context.
    """
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    from mujoco.egl import egl_ext
    from OpenGL.EGL.EXT.device_query import eglQueryDeviceStringEXT

    software = []
    for index, device in enumerate(egl_ext.eglQueryDevicesEXT()):
        extensions = eglQueryDeviceStringEXT(device, egl_ext.EGL_EXTENSIONS) or b""
        software.append((index, b"EGL_MESA_device_software" in extensions))
    for index, is_software in software:
        if is_software == (kind == "software"):
            return index
    raise RuntimeError(f"no EGL device of kind {kind!r} among {software}")


def frame_bytes(width: int, height: int, depth: bool) -> int:
    return FRAME_HEADER_BYTES + width * height * 3 + (width * height * 2 if depth else 0)


def read_state(state: np.ndarray) -> tuple[float, np.ndarray]:
    """One consistent simulation state: read again while it is being written."""
    seq = state[:8].view("<u8")
    while True:
        before = int(seq[0])
        sim_time = float(state[8:16].view("<f8")[0])
        qpos = state[16:].view("<f8").copy()
        if before % 2 == 0 and int(seq[0]) == before:
            return sim_time, qpos


def fisheye_map(width: int, height: int, field_deg: float) -> tuple[np.ndarray, ...]:
    """Index arrays that warp the square source render into a fisheye picture.

    The lens is equidistant: a ray at an angle from the optical axis lands at
    a distance from the picture's centre that is proportional to the angle.
    The picture's width and its height each span `field_deg`, as the frame of
    a Lumos wrist camera does after RLinf's `LumosCamera` has resized its
    square 1280 x 1280 frame to `width` x `height`. Returns, for every pixel,
    its row and its column in the source render, and whether its ray lies
    outside the source render; such a pixel is black.
    """
    x, y = np.meshgrid(
        (np.arange(width) + 0.5) / width * 2 - 1, (np.arange(height) + 0.5) / height * 2 - 1
    )
    radius = np.hypot(x, y)
    angle = radius * math.radians(field_deg) / 2
    limit = math.radians(FISHEYE_SOURCE_FOVY_DEG) / 2
    scale = np.tan(np.minimum(angle, 0.999 * limit)) / math.tan(limit) / np.maximum(radius, 1e-9)
    col = np.clip(((x * scale + 1) / 2 * FISHEYE_SOURCE_PX).astype(int), 0, FISHEYE_SOURCE_PX - 1)
    row = np.clip(((y * scale + 1) / 2 * FISHEYE_SOURCE_PX).astype(int), 0, FISHEYE_SOURCE_PX - 1)
    return row, col, angle > limit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sim-dir", type=Path, required=True)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--egl-device", default="software", choices=("software", "gpu"))
    args = parser.parse_args()

    # End with the world: the kernel signals this process when its parent dies.
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)

    os.environ["MUJOCO_GL"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(select_egl_device(args.egl_device))
    import mujoco
    from OpenGL import GL

    spec = json.loads((args.sim_dir / "cameras.json").read_text())[args.camera]
    width, height, depth = spec["width"], spec["height"], spec["depth"]
    model = mujoco.MjModel.from_xml_path(str(args.sim_dir / "scene.xml"))
    data = mujoco.MjData(model)
    state = np.memmap(args.sim_dir / "state.bin", dtype=np.uint8, mode="r")

    path = args.sim_dir / f"camera_{args.camera}.bin"
    with open(path, "wb") as handle:
        handle.truncate(frame_bytes(width, height, depth))
    frame = np.memmap(path, dtype=np.uint8, mode="r+")
    seq = frame[:8].view("<u8")
    stamp = frame[8:16].view("<f8")
    color_end = FRAME_HEADER_BYTES + width * height * 3
    color = frame[FRAME_HEADER_BYTES:color_end].reshape(height, width, 3)
    depth_mm = frame[color_end:].view("<u2").reshape(height, width) if depth else None

    fisheye = None
    if "fisheye_field_deg" in spec:
        fisheye = fisheye_map(width, height, spec["fisheye_field_deg"])
        model.vis.global_.offwidth = model.vis.global_.offheight = FISHEYE_SOURCE_PX
        renderer = mujoco.Renderer(model, FISHEYE_SOURCE_PX, FISHEYE_SOURCE_PX)
    else:
        renderer = mujoco.Renderer(model, height, width)
    renderer_name = GL.glGetString(GL.GL_RENDERER).decode()
    if args.egl_device == "software" and "llvmpipe" not in renderer_name:
        raise RuntimeError(f"asked for the software renderer, got {renderer_name!r}")

    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    period = 1.0 / spec["fps"]
    announced = False
    while running:
        started = time.monotonic()
        sim_time, qpos = read_state(state)
        data.qpos[:] = qpos
        data.time = sim_time
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, args.camera)
        rgb = renderer.render()
        if fisheye is not None:
            row, col, outside = fisheye
            rgb = rgb[row, col]
            rgb[outside] = 0
        if depth:
            renderer.enable_depth_rendering()
            metres = renderer.render()
            renderer.disable_depth_rendering()
            metres = np.where(metres > MAX_DEPTH_M, 0.0, metres)
        seq[0] += 1
        stamp[0] = sim_time
        color[:] = rgb[:, :, ::-1]
        if depth:
            depth_mm[:] = np.round(metres / DEPTH_UNIT_M).astype(np.uint16)
        seq[0] += 1
        if not announced:
            print("READY " + json.dumps({"camera": args.camera, "renderer": renderer_name}), flush=True)
            announced = True
        # A camera delivers frames at its rate; the renderer does the same.
        time.sleep(max(0.0, period - (time.monotonic() - started)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
