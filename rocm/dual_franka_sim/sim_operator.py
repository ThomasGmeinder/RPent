"""Runs an RPent command of the dual-Franka robot with the simulated rig's operator.

On the real rig a person stands at the table. Before the arms move, RPent
asks that person to restore the scene and to reply `done`
(robots/dual_franka/toolkit.py, `request_scene_reset`), and it reads the reply
from a terminal. Here the scene is the world of world.py: this program gives
RPent a terminal, and when RPent asks, it has the world put the objects back
and then replies `done`.

RPent's command runs unchanged. Example, from RPent's directory::

    .venv-dual-franka/bin/python rocm/dual_franka_sim/sim_operator.py -- \\
        .venv-dual-franka/bin/python robots/dual_franka/dual_franka_manual_call.py \\
        --primitive move_delta --params '{"arm":"left","delta_xyz":[0.01,0,0]}' \\
        --robot-config rocm/dual_franka_sim/robot.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import pty
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import simlink  # noqa: E402

# The last sentence of RPent's request for a scene reset.
RESET_PROMPT = "Reply done to confirm, or abort to stop this run."


def run(command: list[str], sim_directory: Path, log_path: Path | None, poses: dict | None) -> int:
    """Run `command` on a pseudo-terminal and answer its reset requests."""
    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(command[0], command)
    log = open(log_path, "wb") if log_path is not None else None
    seen = b""
    resets = 0
    try:
        while True:
            try:
                chunk = os.read(fd, 4096)
            except OSError:  # the command closed its terminal
                break
            if not chunk:
                break
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            if log is not None:
                log.write(chunk)
                log.flush()
            seen += chunk
            if RESET_PROMPT.encode() in seen:
                seen = b""
                # The operator's part: restore the tabletop, then confirm.
                simlink.command(sim_directory, "reset_objects", **({"poses": poses} if poses else {}))
                simlink.command(sim_directory, "wait_objects_at_rest")
                resets += 1
                note = f"\n[operator] scene restored by the world (reset {resets}); replying done\n"
                sys.stdout.write(note)
                sys.stdout.flush()
                if log is not None:
                    log.write(note.encode())
                os.write(fd, b"done\n")
            else:
                seen = seen[-len(RESET_PROMPT) :]
    finally:
        if log is not None:
            log.close()
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sim-dir", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None, help="copy of the command's output")
    parser.add_argument(
        "--poses",
        default=None,
        help='JSON of objects to place elsewhere at a reset: {"blue_plate": [x, y, yaw_deg]}',
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("give the RPent command after --")
    return run(
        command,
        args.sim_dir or simlink.sim_dir(),
        args.log,
        json.loads(args.poses) if args.poses else None,
    )


if __name__ == "__main__":
    sys.exit(main())
