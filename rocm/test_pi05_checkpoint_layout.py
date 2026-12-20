"""Tests of pi05_checkpoint_layout.py on a checkpoint of a few small tensors.

Run from RPent's directory::

    .venv-dual-franka/bin/python -m pytest rocm/test_pi05_checkpoint_layout.py -v -p no:cacheprovider
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import safetensors.torch
import torch
from rlinf.models.embodiment.openpi import checkpoint

_spec = importlib.util.spec_from_file_location(
    "pi05_checkpoint_layout", Path(__file__).with_name("pi05_checkpoint_layout.py")
)
layout = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(layout)

SIGLIP = "paligemma_with_expert.paligemma.model.vision_tower.vision_model."


def openpi_pytorch_checkpoint(directory: Path) -> dict[str, torch.Tensor]:
    """A checkpoint directory as the published one is laid out, with tiny tensors."""
    generator = torch.Generator().manual_seed(0)
    layer = f"{SIGLIP}encoder.layers.0.self_attn."
    tensors = {
        f"{SIGLIP}embeddings.patch_embedding.weight": torch.randn(
            4, 3, 2, 2, generator=generator
        ).to(torch.bfloat16),
        **{
            f"{layer}{name}_proj.weight": torch.randn(4, 4, generator=generator).to(
                torch.bfloat16
            )
            for name in "qkv"
        },
        **{
            f"{layer}{name}_proj.bias": torch.randn(4, generator=generator).to(
                torch.bfloat16
            )
            for name in "qkv"
        },
        "value_head.mlp.0.weight": torch.randn(2, 4, generator=generator),
    }
    weights = directory / "actor" / "model_state_dict" / "full_weights.pt"
    weights.parent.mkdir(parents=True)
    torch.save(tensors, weights)
    (directory / "id_0").mkdir()
    (directory / "id_0" / "norm_stats.json").write_text('{"norm_stats": {}}')
    return tensors


def test_output_is_what_rlinf_builds_in_memory_from_the_pt_file(tmp_path):
    source = tmp_path / "published"
    tensors = openpi_pytorch_checkpoint(source)
    output = tmp_path / "converted"

    target = layout.convert(source, "id_0", output)

    assert target == output / "model.safetensors"
    written = safetensors.torch.load_file(str(target))
    # What RLinf's load_full_weights hands to load_state_dict for this file.
    expected = checkpoint._convert_official_openpi_keys(
        checkpoint._normalize_state_dict(dict(tensors)), "test"
    )
    assert written.keys() == expected.keys()
    for key, tensor in expected.items():
        assert written[key].dtype == tensor.dtype, key
        assert torch.equal(written[key], tensor), key
    # The keys are RLinf's own, so RLinf has nothing left to convert at load.
    assert "img.stem.weight" in written
    assert not any(key.startswith("paligemma_with_expert.") for key in written)
    assert checkpoint._convert_official_openpi_keys(written, "test") is written


def test_output_directory_is_a_checkpoint_rlinf_resolves_to_safetensors(tmp_path):
    source = tmp_path / "published"
    openpi_pytorch_checkpoint(source)
    output = tmp_path / "converted"

    layout.convert(source, "id_0", output)

    assert checkpoint.resolve_model_safetensors(output) == output / "model.safetensors"
    assert checkpoint.resolve_full_weights(output) is None
    assert (output / "id_0" / "norm_stats.json").read_text() == '{"norm_stats": {}}'


def test_missing_norm_stats_are_refused_before_anything_is_written(tmp_path):
    source = tmp_path / "published"
    openpi_pytorch_checkpoint(source)
    output = tmp_path / "converted"

    with pytest.raises(FileNotFoundError, match="id_1/norm_stats.json"):
        layout.convert(source, "id_1", output)

    assert not output.exists()
