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

"""RPent's ``sam3.segment`` RPC, served by the SAM 3 of the workshop SO-101_SmolVLA_SAM3.

The workshop (embedded-x86-ai, ``workshops/SO-101_SmolVLA_SAM3``) runs SAM 3 as
the reference sam3-tracker-rocm: the model compiled with MIGraphX for the
integrated graphics, in the workshop's own environment ``.venv-sam3`` (ROCm
from Python packages), in a worker process of its own. This server starts that
worker exactly as the workshop's ``Sam3Outlines`` does, through the workshop's
launcher ``scripts/run_sam3_reference.sh`` with its worker
``src/so101_smolvla_sam3/sam3_worker.py``, and speaks the worker's requests
over two pipes. Nothing of the workshop is copied or changed.

Run it in RPent's environment, from RPent's directory::

    .venv-dual-franka/bin/python rocm/sam3_reference_server.py --port 8114

and attach RPent to it with ``--sam3-endpoint http://127.0.0.1:8114``.

What differs from ``components/models/sam3/server.py``:

- A text prompt is answered by the reference: every thing it finds for the
  prompt, of which the one with the highest score is returned, as before.
- A point prompt is refused. The reference is asked by a word only.
- No ``box`` is returned. The worker's reply holds outlines and scores.
- No PyTorch is loaded in this process, and no ``SAM3_CHECKPOINT_PATH`` is
  read: the worker takes the model from the workshop's settings.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
import os
import subprocess
import threading
from multiprocessing import Pipe
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from components.models.sam3.server import Sam3Facade, Sam3Result

WORKSHOP_VARIABLE = "SO101_SAM3_WORKSHOP"
DEFAULT_WORKSHOP = Path.home() / "GitHub/embedded-x86-ai/workshops/SO-101_SmolVLA_SAM3"
LAUNCHER = Path("scripts/run_sam3_reference.sh")
WORKER = Path("src/so101_smolvla_sam3/sam3_worker.py")
# The worker keeps one tracking session per camera name. RPent sends single
# pictures, so one name is enough.
CAMERA = "image"
POINT_REFUSAL = (
    "a point prompt is not available with the SAM 3 of the workshop "
    "(sam3-tracker-rocm): it is asked by a text prompt only"
)


class ReferenceWorker:
    """The workshop's SAM 3 worker process, asked over two pipes.

    Mirrors ``Sam3Outlines`` of the workshop (``sam3_outlines.py``): the same
    launcher, the same worker file, the same requests.
    """

    def __init__(self, workshop: Path) -> None:
        workshop = workshop.expanduser().resolve()
        launcher, worker = workshop / LAUNCHER, workshop / WORKER
        for path in (launcher, worker):
            if not path.is_file():
                raise FileNotFoundError(
                    f"the workshop's SAM 3 is not at {workshop}: {path} is missing "
                    f"(is its branch checked out? {WORKSHOP_VARIABLE} names another place)"
                )
        request_end, self._requests = Pipe(duplex=False)
        self._replies, reply_end = Pipe(duplex=False)
        self._process = subprocess.Popen(
            [
                str(launcher),
                str(worker),
                str(request_end.fileno()),
                str(reply_end.fileno()),
            ],
            cwd=workshop,
            env=os.environ.copy(),
            pass_fds=(request_end.fileno(), reply_end.fileno()),
        )
        # The worker holds these two ends now. With this process's copies
        # closed, a worker that ends closes the pipe, and a wait for its
        # reply ends with it.
        request_end.close()
        reply_end.close()
        self._closed = False
        try:
            hello = self._reply()
        except Exception:
            self._terminate()
            raise
        self.provenance = {key: value for key, value in hello.items() if key != "ready"}

    @property
    def pid(self) -> int:
        return self._process.pid

    def _reply(self) -> dict:
        try:
            reply = self._replies.recv()
        except EOFError:
            code = self._process.wait()
            self._closed = True
            raise RuntimeError(f"SAM 3 worker exited with status {code}") from None
        if "error" in reply:
            raise RuntimeError(f"SAM 3 worker: {reply['error']}")
        return reply

    def _ask(self, request: dict) -> dict:
        if self._closed:
            raise RuntimeError("SAM 3 worker is closed")
        try:
            self._requests.send(request)
        except BrokenPipeError:
            # The worker is gone; the reply pipe says so with its status.
            pass
        return self._reply()

    def outline(self, picture: np.ndarray, phrase: str) -> dict:
        """Everything the reference finds for ``phrase`` in one picture.

        ``picture`` is uint8 of shape (height, width, 3) in the order red,
        green, blue. Each call begins a new tracking session: RPent's
        pictures are single pictures, not the frames of one film. With the
        phrase of the call before, the worker keeps its model and only drops
        what it tracked; with another phrase it builds the model again.
        """
        self._ask({"operation": "start", "cameras": [CAMERA], "phrase": phrase})
        return self._ask({"operation": "outline", CAMERA: picture})[CAMERA]

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._ask({"operation": "close"})
            code = self._process.wait()
            if code != 0:
                raise RuntimeError(f"SAM 3 worker exited with status {code}")
        except Exception:
            self._terminate()
            raise
        finally:
            self._closed = True
            self._requests.close()
            self._replies.close()

    def _terminate(self) -> None:
        if self._process.poll() is None:
            self._process.terminate()
        self._process.wait()
        self._closed = True


class Sam3ReferenceFacade(Sam3Facade):
    """``Sam3Facade`` with the workshop's SAM 3 worker in the model's place."""

    def __init__(self, workshop: Path) -> None:
        self._workshop = Path(workshop)
        super().__init__("unused: the worker takes the model from the workshop")

    def _load(self, checkpoint: str) -> None:
        # Nothing of PyTorch in this process; the fields the base class reads.
        self._torch = None
        self._model = None
        self._processor = None
        self._device = "worker"
        self._lock = threading.Lock()
        self._image_digest: str | None = None
        self._image_state: dict[str, Any] | None = None
        self._worker = ReferenceWorker(self._workshop)

    @property
    def provenance(self) -> dict:
        return dict(self._worker.provenance)

    @property
    def worker_pid(self) -> int:
        return self._worker.pid

    def _state_for_image(self, image_bytes: bytes) -> dict[str, Any]:
        digest = hashlib.sha256(image_bytes).hexdigest()
        if digest == self._image_digest and self._image_state is not None:
            return self._image_state
        try:
            with Image.open(io.BytesIO(image_bytes)) as source:
                picture = np.ascontiguousarray(
                    np.asarray(source.convert("RGB"), dtype=np.uint8)
                )
        except Exception as exc:
            raise ValueError(f"invalid image data: {exc}") from exc
        state = {
            "original_height": int(picture.shape[0]),
            "original_width": int(picture.shape[1]),
            "picture": picture,
        }
        self._image_digest = digest
        self._image_state = state
        return state

    def _segment_text(
        self, state: dict[str, Any], prompt: str, min_score: float
    ) -> Sam3Result:
        found = self._worker.outline(state["picture"], prompt)
        return self._select_top(
            masks=np.asarray(found["masks"], dtype=bool),
            scores=np.asarray(found["scores"], dtype=np.float64),
            boxes=None,
            min_score=min_score,
        )

    def _segment_point(
        self, state: dict[str, Any], row: int, col: int, min_score: float
    ) -> Sam3Result:
        raise ValueError(POINT_REFUSAL)

    def close(self) -> None:
        self._worker.close()


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RPent sam3.segment served by the SAM 3 of the workshop SO-101_SmolVLA_SAM3"
    )
    parser.add_argument("--transport", choices=["socket", "http"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8114)
    parser.add_argument(
        "--workshop",
        type=Path,
        default=Path(os.environ.get(WORKSHOP_VARIABLE, DEFAULT_WORKSHOP)),
        help=f"the workshop's directory (default: ${WORKSHOP_VARIABLE}, else {DEFAULT_WORKSHOP})",
    )
    parser.add_argument(
        "--parent-watch",
        action="store_true",
        help="watch parent process via stdin pipe and exit when it dies",
    )
    return parser


def main() -> None:
    """Start the workshop's SAM 3 worker and serve until terminated."""
    args = _build_argparser().parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    facade = Sam3ReferenceFacade(args.workshop)
    logging.getLogger("sam3_reference_server").info(
        "SAM 3 worker %d is ready: %s", facade.worker_pid, facade.provenance
    )
    try:
        facade.serve(
            transport=args.transport,
            host=args.host,
            port=args.port,
            parent_watch=args.parent_watch,
        )
    finally:
        facade.close()


if __name__ == "__main__":
    main()
