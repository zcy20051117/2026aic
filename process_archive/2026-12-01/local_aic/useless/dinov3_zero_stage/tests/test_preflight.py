from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from ..preflight import run_preflight, sha256_file


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture_config(tmp_path: Path) -> dict:
    model_dir = tmp_path / "models"
    repo = tmp_path / "repo"
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    model_dir.mkdir()
    (repo / "dinov3" / "hub").mkdir(parents=True)
    (repo / "dinov3" / "eval" / "text").mkdir(parents=True)
    (repo / "notebooks").mkdir()
    images.mkdir()
    masks.mkdir()
    weights = {}
    for key, name in {
        "backbone": "backbone.pth",
        "dinotxt": "dinotxt.pth",
        "bpe": "bpe.txt.gz",
        "hf_backbone": "model.safetensors",
    }.items():
        path = model_dir / name
        path.write_bytes(key.encode("ascii"))
        weights[key] = {"path": str(path), "sha256": _sha(path)}
    (repo / "dinov3" / "hub" / "dinotxt.py").write_text("# fixture\n", encoding="utf-8")
    (repo / "dinov3" / "eval" / "text" / "dinotxt_model.py").write_text(
        "# fixture\n", encoding="utf-8"
    )
    (repo / "README.md").write_text("fixture\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text("[project]\nname='fixture'\n", encoding="utf-8")
    (repo / "notebooks" / "dinotxt_segmentation_inference.ipynb").write_text("{}\n", encoding="utf-8")
    val = tmp_path / "val.txt"
    val.write_text("a.png\nb.png\n", encoding="utf-8")
    for name in ("a.png", "b.png"):
        (images / name).write_bytes(b"image")
        (masks / name).write_bytes(b"mask")
    return {
        "paths": {
            "official_repo": str(repo),
            "val_list": str(val),
            "val_images": str(images),
            "val_masks": str(masks),
        },
        "weights": weights,
        "validation": {"formal_image_count": 2},
    }


def test_sha256_file_hashes_stream_content(tmp_path: Path) -> None:
    path = tmp_path / "payload.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == hashlib.sha256(b"abc").hexdigest()


def test_static_preflight_accepts_cuda_unavailable(tmp_path: Path) -> None:
    result = run_preflight(
        _fixture_config(tmp_path),
        require_cuda=False,
        cuda_probe=lambda: False,
        module_probe=lambda _name: True,
    )
    assert result["cuda_available"] is False
    assert result["fold0_images"] == 2


def test_inference_preflight_requires_cuda(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="CUDA"):
        run_preflight(
            _fixture_config(tmp_path),
            require_cuda=True,
            cuda_probe=lambda: False,
            module_probe=lambda _name: True,
        )


def test_preflight_rejects_checkpoint_hash_mismatch(tmp_path: Path) -> None:
    config = _fixture_config(tmp_path)
    config["weights"]["backbone"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="backbone SHA-256 mismatch"):
        run_preflight(
            config, require_cuda=False, cuda_probe=lambda: False, module_probe=lambda _name: True
        )


def test_preflight_verifies_declared_hf_backbone(tmp_path: Path) -> None:
    config = _fixture_config(tmp_path)
    config["weights"]["hf_backbone"]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="hf_backbone SHA-256 mismatch"):
        run_preflight(
            config, require_cuda=False, cuda_probe=lambda: False, module_probe=lambda _name: True
        )


def test_preflight_rejects_test1_path(tmp_path: Path) -> None:
    config = _fixture_config(tmp_path)
    config["paths"]["val_images"] = str(tmp_path / "test_1")
    with pytest.raises(ValueError, match="Test1"):
        run_preflight(
            config, require_cuda=False, cuda_probe=lambda: False, module_probe=lambda _name: True
        )
