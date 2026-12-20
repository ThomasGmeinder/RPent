"""The client side of world.py: start it, send it commands, read its camera frames.

Needs only the standard library and numpy, so it runs in RPent's environment
(`.venv-dual-franka`) as well as in the world's.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
WORLD_PYTHON = REPO / ".venv-dual-franka-sim" / "bin" / "python"
SIM_DIR_ENV = "RPENT_DUAL_FRANKA_SIM_DIR"
DEFAULT_SIM_DIR = Path("/dev/shm/rpent_dual_franka_sim")
FRAME_HEADER_BYTES = 16
DEPTH_UNIT_M = 0.001


def sim_dir() -> Path:
    """The directory world.py publishes in: `RPENT_DUAL_FRANKA_SIM_DIR` or the default."""
    return Path(os.environ.get(SIM_DIR_ENV, DEFAULT_SIM_DIR))


def start_world(
    directory: Path, *extra_args: str, log_path: Path | None = None
) -> tuple[subprocess.Popen, dict]:
    """Start world.py and return it with what it printed after `READY`.

    Blocks on the world's own line: it returns when the world has said that
    its arms, grippers and cameras answer, or raises when the world ended
    before saying so.
    """
    log = open(log_path, "w") if log_path is not None else subprocess.DEVNULL
    proc = subprocess.Popen(
        [str(WORLD_PYTHON), str(HERE / "world.py"), "--sim-dir", str(directory), *extra_args],
        stdout=subprocess.PIPE,
        stderr=log,
        text=True,
    )
    for line in proc.stdout:
        if line.startswith("READY "):
            return proc, json.loads(line[len("READY ") :])
    raise RuntimeError(f"world.py ended with status {proc.wait()} before it was ready")


def stop_world(proc: subprocess.Popen) -> int:
    proc.terminate()
    return proc.wait()


def command(directory: Path, cmd: str, **arguments) -> dict:
    """Send one command to the world and return its reply.

    The world executes the command between two simulation steps and replies
    when it has been executed.
    """
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.connect(str(Path(directory) / "control.sock"))
        with conn.makefile("rw") as stream:
            stream.write(json.dumps({"cmd": cmd, **arguments}) + "\n")
            stream.flush()
            reply = json.loads(stream.readline())
    if "error" in reply:
        raise RuntimeError(f"world.py refused {cmd!r}: {reply['error']}")
    return reply


class FrameReader:
    """Reads the frames renderer.py writes for one camera."""

    def __init__(self, directory: Path, camera: str) -> None:
        self.spec = json.loads((Path(directory) / "cameras.json").read_text())[camera]
        width, height = self.spec["width"], self.spec["height"]
        self._map = np.memmap(Path(directory) / f"camera_{camera}.bin", dtype=np.uint8, mode="r")
        color_end = FRAME_HEADER_BYTES + width * height * 3
        self._seq = self._map[:8].view("<u8")
        self._time = self._map[8:16].view("<f8")
        self._color = self._map[FRAME_HEADER_BYTES:color_end].reshape(height, width, 3)
        self._depth = (
            self._map[color_end:].view("<u2").reshape(height, width)
            if self.spec["depth"]
            else None
        )

    def read(self) -> tuple[int, float, np.ndarray, np.ndarray | None]:
        """The latest frame: its number, its simulation time, BGR and depth (mm).

        The frame number is 0 until the renderer has written its first frame.
        """
        while True:
            before = int(self._seq[0])
            sim_time = float(self._time[0])
            color = self._color.copy()
            depth = self._depth.copy() if self._depth is not None else None
            # Odd, or changed while copying: the renderer was writing.
            if before % 2 == 0 and int(self._seq[0]) == before:
                return before // 2, sim_time, color, depth
