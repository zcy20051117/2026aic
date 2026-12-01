from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any, Callable

import yaml


REQUIRED_REPO_FILES = (
    "README.md",
    "pyproject.toml",
    "dinov3/hub/dinotxt.py",
    "dinov3/eval/text/dinotxt_model.py",
    "notebooks/dinotxt_segmentation_inference.ipynb",
)
REQUIRED_MODULES = (
    "torch",
    "torchvision",
    "numpy",
    "yaml",
    "PIL",
    "ftfy",
    "regex",
    "pandas",
    "matplotlib",
    "tqdm",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Configuration root must be a mapping")
    for key in ("paths", "weights", "validation", "inference"):
        if not isinstance(payload.get(key), dict):
            raise ValueError(f"Configuration requires mapping: {key}")
    return payload


def _is_test1(path: Path) -> bool:
    return any(part.lower() in {"test1", "test_1"} for part in path.parts)


def _read_names(path: Path) -> list[str]:
    return [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def run_preflight(
    config: dict[str, Any],
    require_cuda: bool,
    cuda_probe: Callable[[], bool] | None = None,
    module_probe: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    paths = {key: Path(value).resolve() for key, value in config["paths"].items()}
    for key in ("official_repo", "val_list", "val_images", "val_masks"):
        if key not in paths:
            raise ValueError(f"Missing configured path: {key}")
        if _is_test1(paths[key]):
            raise ValueError(f"Test1 path is forbidden: {paths[key]}")

    verified_weights: dict[str, dict[str, Any]] = {}
    for key in ("backbone", "dinotxt", "bpe"):
        if key not in config["weights"]:
            raise ValueError(f"Missing weight declaration: {key}")
    for key, entry in config["weights"].items():
        if not isinstance(entry, dict) or "path" not in entry or "sha256" not in entry:
            raise ValueError(f"Invalid weight declaration: {key}")
        weight_path = Path(entry["path"]).resolve()
        if _is_test1(weight_path):
            raise ValueError(f"Test1 path is forbidden: {weight_path}")
        if not weight_path.is_file():
            raise FileNotFoundError(weight_path)
        expected = str(entry["sha256"]).lower()
        actual = sha256_file(weight_path)
        if actual != expected:
            raise ValueError(f"{key} SHA-256 mismatch: expected {expected}, got {actual}")
        verified_weights[key] = {
            "path": str(weight_path),
            "size": weight_path.stat().st_size,
            "sha256": actual,
        }

    repo = paths["official_repo"]
    if not repo.is_dir():
        raise FileNotFoundError(repo)
    missing_repo = [relative for relative in REQUIRED_REPO_FILES if not (repo / relative).is_file()]
    if missing_repo:
        raise FileNotFoundError(f"Official repository files missing: {missing_repo}")

    val_list = paths["val_list"]
    if not val_list.is_file():
        raise FileNotFoundError(val_list)
    names = _read_names(val_list)
    expected_count = int(config["validation"]["formal_image_count"])
    if len(names) != len(set(names)):
        raise ValueError("Duplicate filenames in Fold0 validation list")
    if len(names) != expected_count:
        raise ValueError(f"Fold0 requires {expected_count} images, got {len(names)}")
    if not paths["val_images"].is_dir() or not paths["val_masks"].is_dir():
        raise FileNotFoundError("Validation image or mask directory is missing")
    missing_inputs = [
        name
        for name in names
        if not (paths["val_images"] / name).is_file() or not (paths["val_masks"] / name).is_file()
    ]
    if missing_inputs:
        raise FileNotFoundError(
            f"Missing validation image/mask pairs: {len(missing_inputs)}; first={missing_inputs[0]}"
        )

    if module_probe is None:
        module_probe = lambda name: importlib.util.find_spec(name) is not None
    missing_modules = [name for name in REQUIRED_MODULES if not module_probe(name)]
    if missing_modules:
        raise ModuleNotFoundError(f"Missing Python modules: {missing_modules}")

    if cuda_probe is None:
        import torch

        cuda_probe = torch.cuda.is_available
    cuda_available = bool(cuda_probe())
    if require_cuda and not cuda_available:
        raise RuntimeError("CUDA is required for smoke/formal inference")

    return {
        "status": "pass",
        "cuda_available": cuda_available,
        "fold0_images": len(names),
        "official_repo": str(repo),
        "repo_commit": _repo_commit(repo),
        "weights": verified_weights,
        "missing_modules": [],
    }


def _repo_commit(repo: Path) -> str | None:
    head = repo / ".git" / "HEAD"
    if not head.is_file():
        return None
    value = head.read_text(encoding="utf-8").strip()
    if value.startswith("ref: "):
        ref = repo / ".git" / value[5:]
        return ref.read_text(encoding="utf-8").strip() if ref.is_file() else None
    return value or None


def tree_metadata_fingerprint(root: Path) -> dict[str, Any]:
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    digest = hashlib.sha256()
    count = 0
    for path in sorted((item for item in root.rglob("*") if item.is_file())):
        stat = path.stat()
        relative = path.relative_to(root).as_posix()
        digest.update(f"{relative}|{stat.st_size}|{stat.st_mtime_ns}\n".encode("utf-8"))
        count += 1
    return {"root": str(root), "file_count": count, "metadata_sha256": digest.hexdigest()}


def protected_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    paths = {key: Path(value).resolve() for key, value in config["paths"].items()}
    snapshot: dict[str, Any] = {}
    for name, entry in config["weights"].items():
        path = Path(entry["path"]).resolve()
        snapshot[name] = {"path": str(path), "size": path.stat().st_size, "sha256": sha256_file(path)}
    for key in ("val_list", "fold_assignment", "official_manifest", "baseline_metrics"):
        if key in paths:
            path = paths[key]
            snapshot[key] = {"path": str(path), "size": path.stat().st_size, "sha256": sha256_file(path)}
    for key in ("train_images", "train_masks", "split_root", "test1_root"):
        if key in paths:
            snapshot[key] = tree_metadata_fingerprint(paths[key])
    return snapshot


def write_preflight_json(result: dict[str, Any], path: Path) -> None:
    Path(path).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
