"""Stores a Pi0.5 checkpoint in the layout RLinf loads without converting it.

RPent's Pi0.5 server loads `actor/model_state_dict/full_weights.pt` with
RLinf's `load_full_weights`. The dual-Franka clean-desk checkpoint has the
keys of OpenPI's PyTorch model (`paligemma_with_expert.*`), so RLinf reads the
file into memory and converts it there into the layout of its own model, next
to the model it has already built. On this host (31 GiB for the CPU, the rest
of the machine's memory is the GPU's) that sum does not fit: 13.6 GiB for the
model, 7.9 GiB for the file, and the converted copy on top.

This program does that conversion once, with RLinf's own functions, and
writes the result as `model.safetensors`, which RLinf loads as it is. The
server is then started with the output directory as its checkpoint::

    .venv-dual-franka/bin/python rocm/pi05_checkpoint_layout.py \\
        --checkpoint "$PI05_CHECKPOINT_PATH" --repo-id id_0 --output /mnt/models/rpent/pi05-dualfranka-clean-desk
    export PI05_CHECKPOINT_PATH=/mnt/models/rpent/pi05-dualfranka-clean-desk

It runs on the CPU. The file is read memory-mapped, so the program holds the
converted tensors and the bytes being written, not the source file.
"""

from __future__ import annotations

import argparse
import pathlib

import torch
from rlinf.models.embodiment.openpi import checkpoint
from rlinf.utils.ckpt_convertor.openpi._core import as_state_dict, save_safetensors


def convert(source: pathlib.Path, repo_id: str, output: pathlib.Path) -> pathlib.Path:
    """Write `output/model.safetensors` and link the checkpoint's norm stats."""
    weights = checkpoint.resolve_full_weights(source)
    if weights is None:
        raise FileNotFoundError(f"no full_weights.pt under {source}")
    norm_stats = source / repo_id
    if not (norm_stats / "norm_stats.json").is_file():
        raise FileNotFoundError(f"no {repo_id}/norm_stats.json under {source}")
    loaded = torch.load(str(weights), map_location="cpu", weights_only=True, mmap=True)
    # The two calls of RLinf's load_full_weights that turn the file's keys
    # into the keys of RLinf's model.
    state_dict = checkpoint._convert_official_openpi_keys(
        checkpoint._normalize_state_dict(as_state_dict(loaded)), weights
    )
    target = output / "model.safetensors"
    save_safetensors(state_dict, target)
    link = output / repo_id
    if not link.exists():
        link.symlink_to(norm_stats.resolve(), target_is_directory=True)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--repo-id", required=True, help="directory of norm_stats.json")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    print(convert(args.checkpoint, args.repo_id, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
