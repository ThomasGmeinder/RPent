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

"""One run of rocm/sam3_reference_server.py with RPent's own SAM3 client.

Starts the server (and with it the workshop's SAM 3 worker), asks it through
``components.models.sam3.client.Sam3Client`` for each text prompt in turn,
asks once by a point (which the server must refuse), stops the server, and
prints what it measured::

    .venv-dual-franka/bin/python rocm/smoke_sam3.py --image picture.jpg \
        --prompt cube --prompt cube --prompt "green cube" --output-dir /tmp/sam3-smoke

The run passes when the first prompt is found with a mask that is not empty,
the point prompt is refused, and the server and its worker end with status 0.
It is not started (exit status 2) when the host has less available memory than
``--min-available-mib``.
The report is written to ``<output-dir>/report.json``; the picture with each
found mask drawn in to ``<output-dir>/overlay-<n>.png``.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from components.models.sam3.client import Sam3Client
from rpent.utils.rpc import RpcError, make_rpc_client, wait_for_ready

SERVER = Path(__file__).with_name("sam3_reference_server.py")

# Host memory that must be available before the worker is started. Measured on
# 20 Dec 2026 on the Radeon 8060S host: the worker held 8078 MiB at its peak
# (VmHWM; one text prompt, then another). A start into less would read the
# model files through swap and change the times this run measures.
MIN_AVAILABLE_MIB = 9216


def _available_mib() -> float:
    """``MemAvailable`` of /proc/meminfo, in MiB."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024.0
    raise RuntimeError("/proc/meminfo has no MemAvailable line")


class _Server:
    """The server process, in the form ``wait_for_ready`` asks for."""

    name = "sam3_reference_server"

    def __init__(self, process: subprocess.Popen) -> None:
        self.process = process

    def poll(self) -> int | None:
        return self.process.poll()


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _descendants(pid: int) -> list[int]:
    """The processes started by ``pid``, their children included."""
    found = []
    for task in Path(f"/proc/{pid}/task").glob("*/children"):
        for child in task.read_text().split():
            found.append(int(child))
            found.extend(_descendants(int(child)))
    return found


def _peak_resident_mib(pid: int) -> float | None:
    """The most host memory the process has held (VmHWM of /proc), in MiB."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def _overlay(picture: np.ndarray, mask: np.ndarray) -> Image.Image:
    drawn = picture.astype(np.float32)
    drawn[mask] = 0.5 * drawn[mask] + 0.5 * np.array([255.0, 0.0, 255.0])
    return Image.fromarray(drawn.astype(np.uint8))


def run(args: argparse.Namespace) -> int:
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    image_bytes = args.image.read_bytes()
    picture = np.asarray(Image.open(args.image).convert("RGB"))
    port = args.port or _free_port()
    command = [sys.executable, str(SERVER), "--port", str(port)]
    if args.workshop is not None:
        command += ["--workshop", str(args.workshop)]

    report: dict = {
        "image": str(args.image),
        "image_shape": list(picture.shape),
        "command": command,
        "requests": [],
        "available_mib_at_start": round(_available_mib(), 1),
    }
    if report["available_mib_at_start"] < args.min_available_mib:
        refusal = (
            f"not started: {report['available_mib_at_start']:.0f} MiB of host "
            f"memory are available and the run needs {args.min_available_mib:.0f} "
            "MiB (--min-available-mib)"
        )
        report["failures"] = [refusal]
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(refusal, file=sys.stderr)
        return 2
    failures: list[str] = []
    began = time.perf_counter()
    with (output / "server.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    try:
        rpc = make_rpc_client(f"http://127.0.0.1:{port}")
        wait_for_ready(rpc, timeout_s=args.ready_timeout_s, daemon=_Server(process))
        report["ready_seconds"] = round(time.perf_counter() - began, 2)
        client = Sam3Client(rpc, timeout_s=args.request_timeout_s)

        for number, prompt in enumerate(args.prompt, start=1):
            asked = time.perf_counter()
            result = client.segment(
                image_bytes, text_prompt=prompt, min_score=args.min_score
            )
            entry = {
                "prompt": prompt,
                "seconds": round(time.perf_counter() - asked, 3),
                "found": result.found,
                "score": result.score,
                "reason": result.reason,
                "mask_pixels": int(result.mask.sum()) if result.found else 0,
            }
            if result.found:
                if result.mask.shape != picture.shape[:2]:
                    failures.append(
                        f"prompt {number}: mask of shape {result.mask.shape} "
                        f"for a picture of shape {picture.shape[:2]}"
                    )
                else:
                    name = f"overlay-{number}.png"
                    _overlay(picture, result.mask).save(output / name)
                    entry["overlay"] = name
            report["requests"].append(entry)
            print(json.dumps(entry), flush=True)
        first = report["requests"][0]
        if not first["found"] or first["mask_pixels"] == 0:
            failures.append(f"the first prompt was not found: {first}")

        try:
            client.segment(
                image_bytes, point=[picture.shape[0] // 2, picture.shape[1] // 2]
            )
            failures.append("the point prompt was answered, not refused")
        except RpcError as refused:
            report["point_prompt_refusal"] = str(refused)
            if "point prompt is not available" not in str(refused):
                failures.append(
                    f"the point prompt failed with another error: {refused}"
                )

        report["peak_resident_mib"] = {
            " ".join(Path(f"/proc/{pid}/cmdline").read_text().split("\0")[:3])[
                -90:
            ]: round(peak, 1)
            for pid in [process.pid, *_descendants(process.pid)]
            if (peak := _peak_resident_mib(pid)) is not None
        }
        rpc.call("shutdown", timeout_s=30.0)
        report["server_exit_status"] = process.wait(timeout=args.ready_timeout_s)
        if report["server_exit_status"] != 0:
            failures.append(
                f"the server ended with status {report['server_exit_status']}"
            )
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()
    report["failures"] = failures
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "requests"}, indent=2))
    return 1 if failures else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-score", type=float, default=0.2)
    parser.add_argument("--port", type=int, default=None, help="default: a free port")
    parser.add_argument("--workshop", type=Path, default=None)
    parser.add_argument("--ready-timeout-s", type=float, default=300.0)
    parser.add_argument("--request-timeout-s", type=float, default=300.0)
    parser.add_argument(
        "--min-available-mib",
        type=float,
        default=MIN_AVAILABLE_MIB,
        help="refuse to start with less available host memory (default: %(default)s)",
    )
    args = parser.parse_args()
    raise SystemExit(run(args))


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
