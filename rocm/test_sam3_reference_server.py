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

"""Tests of rocm/sam3_reference_server.py with a stand-in for the workshop's SAM 3 worker.

The stand-in has the form of the real one (SO-101_SmolVLA_SAM3,
``src/so101_smolvla_sam3/sam3_worker.py``): a launcher called with the worker
file and two descriptors, a first reply with ``ready``, the requests
``start``, ``outline`` and ``close``, an ``outline`` reply per camera with
``masks`` (bool, one per thing), ``numbers``, ``scores`` and ``seconds``, and
``{"error": <traceback>}`` for a request that fails. It loads no model.

Run from RPent's directory::

    .venv-dual-franka/bin/python -m pytest rocm/test_sam3_reference_server.py -v -p no:cacheprovider
"""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from components.models.sam3.client import Sam3Client

_spec = importlib.util.spec_from_file_location(
    "sam3_reference_server", Path(__file__).with_name("sam3_reference_server.py")
)
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)

FAKE_WORKER = """
import json
import os
import sys
import traceback
from multiprocessing.connection import Connection

import numpy as np

requests = Connection(int(sys.argv[1]), writable=False)
replies = Connection(int(sys.argv[2]), readable=False)
log = open(os.environ["FAKE_WORKER_LOG"], "a")


def note(**entry):
    log.write(json.dumps(entry) + "\\n")
    log.flush()


start = os.environ.get("FAKE_WORKER_START", "ready")
if start == "dies":
    sys.exit(7)
if start == "error":
    replies.send({"error": "RuntimeError: the compiled SAM 3 model files are not built"})
    sys.exit(1)
replies.send({"ready": True, "route": "sam3-tracker-rocm", "device": "stand-in", "image_size": 504})


def outline(picture):
    if picture.ndim != 3 or picture.shape[2] != 3 or picture.dtype != np.uint8:
        raise ValueError(f"invalid picture {picture.dtype} of shape {picture.shape}")
    note(operation="outline", shape=list(picture.shape), phrase=phrase)
    if phrase == "boom":
        raise RuntimeError("the graphics driver failed")
    if phrase == "nothing":
        masks, numbers, scores = np.zeros((0, *picture.shape[:2]), dtype=bool), [], []
    else:
        # Thing 1 is what is red in the picture, thing 2 what is green.
        red = (picture[..., 0] > 200) & (picture[..., 1] < 50)
        green = (picture[..., 1] > 200) & (picture[..., 0] < 50)
        masks, numbers, scores = np.stack([red, green]), [1, 2], [0.4, 0.9]
    return {"masks": masks, "numbers": numbers, "scores": scores, "seconds": 0.25}


cameras, phrase = [], None
while True:
    try:
        request = requests.recv()
    except EOFError:
        break
    try:
        operation = request["operation"]
        if operation == "close":
            note(operation="close")
            replies.send({"closed": True})
            break
        if operation == "start":
            cameras, phrase = list(request["cameras"]), str(request["phrase"])
            note(operation="start", cameras=cameras, phrase=phrase)
            reply = {"started": True}
        elif operation == "outline":
            if not cameras:
                raise RuntimeError("no layout was started")
            reply = {camera: outline(request[camera]) for camera in cameras}
        else:
            raise ValueError(f"unknown operation {operation!r}")
    except Exception:
        reply = {"error": traceback.format_exc()}
    replies.send(reply)
"""

HEIGHT, WIDTH = 12, 16
RED = (slice(2, 5), slice(3, 7))
GREEN = (slice(6, 10), slice(8, 14))


def _picture() -> np.ndarray:
    picture = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    picture[RED] = (255, 0, 0)
    picture[GREEN] = (0, 255, 0)
    return picture


def _png(picture: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(picture).save(buffer, format="PNG")
    return buffer.getvalue()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


@pytest.fixture
def workshop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A directory with the workshop's two files, the worker a stand-in."""
    root = tmp_path / "workshop"
    launcher, worker = root / server.LAUNCHER, root / server.WORKER
    launcher.parent.mkdir(parents=True)
    worker.parent.mkdir(parents=True)
    launcher.write_text(f'#!/usr/bin/env bash\nexec "{sys.executable}" "$@"\n')
    launcher.chmod(0o755)
    worker.write_text(FAKE_WORKER)
    monkeypatch.setenv("FAKE_WORKER_LOG", str(tmp_path / "worker.log"))
    monkeypatch.delenv("FAKE_WORKER_START", raising=False)
    return root


@pytest.fixture
def facade(workshop: Path):
    instance = server.Sam3ReferenceFacade(workshop)
    yield instance
    instance.close()


def _log(workshop: Path) -> list[dict]:
    path = workshop.parent / "worker.log"
    return [json.loads(line) for line in path.read_text().splitlines()]


class _InProcessClient:
    """An RpcClient that hands the call to the facade's dispatch."""

    def __init__(self, facade: Any) -> None:
        self._facade = facade

    def call(
        self,
        method: str,
        args: tuple = (),
        kwargs: dict | None = None,
        *,
        timeout_s=None,
    ):
        return self._facade._dispatch(method, args, kwargs or {})


def test_text_prompt_returns_the_outline_with_the_highest_score(facade) -> None:
    result = facade.segment(_b64(_png(_picture())), text_prompt="cube")
    assert result["found"] is True
    assert result["score"] == pytest.approx(0.9)
    assert result["mask_shape"] == [HEIGHT, WIDTH]
    assert "box" not in result
    mask = (
        np.asarray(Image.open(io.BytesIO(base64.b64decode(result["mask_png_base64"]))))
        > 0
    )
    expected = np.zeros((HEIGHT, WIDTH), dtype=bool)
    expected[GREEN] = True
    # The green thing, so the picture reached the worker in the order red, green, blue.
    assert np.array_equal(mask, expected)


def test_rpent_client_reads_the_reply(facade) -> None:
    result = Sam3Client(_InProcessClient(facade)).segment(
        _picture(), text_prompt="cube"
    )
    assert result.found is True
    assert result.score == pytest.approx(0.9)
    assert result.box is None
    assert result.mask.dtype == bool and result.mask.shape == (HEIGHT, WIDTH)
    assert int(result.mask.sum()) == 4 * 6


def test_sam3_segment_is_the_registered_readonly_rpc(facade) -> None:
    assert "sam3.segment" in facade._rpc
    assert "sam3.segment" in facade._readonly_methods
    reply = facade._dispatch(
        "sam3.segment", (_b64(_png(_picture())),), {"text_prompt": "cube"}
    )
    assert reply["found"] is True


def test_score_below_min_score_is_not_found(facade) -> None:
    result = facade.segment(_b64(_png(_picture())), text_prompt="cube", min_score=0.95)
    assert result["found"] is False
    assert result["score"] == pytest.approx(0.9)
    assert "below min_score" in result["reason"]
    assert "mask_png_base64" not in result


def test_no_outline_is_not_found(facade) -> None:
    result = facade.segment(_b64(_png(_picture())), text_prompt="nothing")
    assert result == {"found": False, "reason": "SAM3 returned no candidate"}


def test_point_prompt_is_refused(facade, workshop: Path) -> None:
    with pytest.raises(ValueError, match="point prompt is not available"):
        facade.segment(_b64(_png(_picture())), point=[3, 4])
    # Nothing was asked of the worker.
    assert _log(workshop) == []


def test_each_request_starts_a_new_session_for_its_prompt(
    facade, workshop: Path
) -> None:
    image = _b64(_png(_picture()))
    facade.segment(image, text_prompt="cube")
    facade.segment(image, text_prompt="cube")
    facade.segment(image, text_prompt="  cup ")
    assert _log(workshop) == [
        {"operation": "start", "cameras": ["image"], "phrase": "cube"},
        {"operation": "outline", "shape": [HEIGHT, WIDTH, 3], "phrase": "cube"},
        {"operation": "start", "cameras": ["image"], "phrase": "cube"},
        {"operation": "outline", "shape": [HEIGHT, WIDTH, 3], "phrase": "cube"},
        {"operation": "start", "cameras": ["image"], "phrase": "cup"},
        {"operation": "outline", "shape": [HEIGHT, WIDTH, 3], "phrase": "cup"},
    ]


def test_a_failing_request_names_the_worker_and_the_next_one_works(facade) -> None:
    image = _b64(_png(_picture()))
    # The worker's reply is a traceback of several lines.
    with pytest.raises(
        RuntimeError, match="(?s)SAM 3 worker: .*the graphics driver failed"
    ):
        facade.segment(image, text_prompt="boom")
    assert facade.segment(image, text_prompt="cube")["found"] is True


def test_invalid_image_is_refused(facade) -> None:
    with pytest.raises(ValueError, match="invalid image data"):
        facade.segment(_b64(b"not a picture"), text_prompt="cube")


def test_close_ends_the_worker(workshop: Path) -> None:
    instance = server.Sam3ReferenceFacade(workshop)
    process = instance._worker._process
    assert process.poll() is None
    instance.close()
    assert process.returncode == 0
    assert _log(workshop)[-1] == {"operation": "close"}
    # A second close does nothing, as RpcFacade.serve closes the facade too.
    instance.close()
    with pytest.raises(RuntimeError, match="SAM 3 worker is closed"):
        instance.segment(_b64(_png(_picture())), text_prompt="cube")


def test_missing_workshop_names_the_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="run_sam3_reference.sh is missing"):
        server.Sam3ReferenceFacade(tmp_path / "no-workshop")


def test_worker_that_reports_an_error_at_start(workshop: Path, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_WORKER_START", "error")
    with pytest.raises(RuntimeError, match="compiled SAM 3 model files are not built"):
        server.Sam3ReferenceFacade(workshop)


def test_worker_that_ends_at_start(workshop: Path, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_WORKER_START", "dies")
    with pytest.raises(RuntimeError, match="SAM 3 worker exited with status 7"):
        server.Sam3ReferenceFacade(workshop)


SMOKE = Path(__file__).with_name("smoke_sam3.py")


def _smoke(workshop: Path, tmp_path: Path, *prompts: str, min_available_mib: float = 0):
    """rocm/smoke_sam3.py as its own process: the server over HTTP, RPent's client.

    The stand-in worker loads no model, so the memory gate is 0 unless a test
    sets it.
    """
    import subprocess

    picture = tmp_path / "picture.png"
    picture.write_bytes(_png(_picture()))
    output = tmp_path / "smoke"
    command = [sys.executable, str(SMOKE), "--image", str(picture)]
    for prompt in prompts:
        command += ["--prompt", prompt]
    command += ["--output-dir", str(output), "--workshop", str(workshop)]
    command += ["--min-available-mib", str(min_available_mib)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=120)
    report = json.loads((output / "report.json").read_text())
    return done, report, output


def test_smoke_run_over_http_passes_and_stops_server_and_worker(
    workshop: Path, tmp_path: Path
) -> None:
    done, report, output = _smoke(workshop, tmp_path, "cube", "cube", "nothing")
    assert done.returncode == 0, done.stdout + done.stderr
    assert report["failures"] == []
    assert [entry["found"] for entry in report["requests"]] == [True, True, False]
    assert report["requests"][0]["mask_pixels"] == 4 * 6
    assert report["requests"][0]["score"] == pytest.approx(0.9)
    assert "point prompt is not available" in report["point_prompt_refusal"]
    assert report["server_exit_status"] == 0
    assert len(report["peak_resident_mib"]) == 2  # the server and its worker
    assert Image.open(output / "overlay-1.png").size == (WIDTH, HEIGHT)
    # The server's shutdown closed the worker.
    assert _log(workshop)[-1] == {"operation": "close"}


def test_smoke_run_fails_when_the_first_prompt_is_not_found(
    workshop: Path, tmp_path: Path
) -> None:
    done, report, _ = _smoke(workshop, tmp_path, "nothing")
    assert done.returncode == 1
    assert len(report["failures"]) == 1
    assert "the first prompt was not found" in report["failures"][0]
    assert report["server_exit_status"] == 0


def test_smoke_run_is_not_started_with_too_little_host_memory(
    workshop: Path, tmp_path: Path
) -> None:
    # More than any host has: the gate must refuse before the worker starts.
    done, report, _ = _smoke(workshop, tmp_path, "cube", min_available_mib=1e12)
    assert done.returncode == 2
    assert "not started" in done.stderr
    assert "not started" in report["failures"][0]
    assert report["requests"] == []
    assert "server_exit_status" not in report
    # No worker was started: the stand-in worker writes its log file at its start.
    assert not (workshop.parent / "worker.log").exists()


def test_smoke_memory_gate_default_is_above_the_measured_peak() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("smoke_sam3", SMOKE)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    # 8078 MiB: the worker's peak of 20 Dec 2026 (VmHWM in report.json).
    assert smoke.MIN_AVAILABLE_MIB > 8078
    assert smoke._available_mib() > 0
