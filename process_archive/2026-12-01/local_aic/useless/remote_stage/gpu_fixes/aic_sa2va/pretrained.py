from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import torch


INDEX_NAME = "model.safetensors.index.json"


def map_hf_key_to_official(key: str) -> str | None:
    """Map auxiliary HF Sa2VA weights; Qwen weights load through its own view."""
    if key.startswith("model."):
        return None
    if key.startswith("grounding_encoder.") and key.endswith(".g_weight"):
        return key.removesuffix(".g_weight") + ".gamma"
    if key.startswith("grounding_encoder.") or key.startswith("text_hidden_fcs."):
        return key
    return None


def _link(source: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    destination.symlink_to(source.resolve())


def build_qwen_view(snapshot: str | Path, view: str | Path) -> dict[str, int]:
    """Create a zero-copy Qwen3-VL view over the immutable composite snapshot."""
    source = Path(snapshot)
    destination = Path(view)
    config_path = source / "config.json"
    index_path = source / INDEX_NAME
    if not config_path.is_file() or not index_path.is_file():
        raise FileNotFoundError("composite snapshot is missing config or safetensors index")
    destination.mkdir(parents=True, exist_ok=True)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["architectures"] = ["Qwen3VLForConditionalGeneration"]
    config["model_type"] = "qwen3_vl"
    config.pop("auto_map", None)
    config.pop("template", None)
    (destination / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    full_index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = {
        key: shard
        for key, shard in full_index["weight_map"].items()
        if key.startswith("model.")
    }
    if not weight_map:
        raise ValueError("composite checkpoint contains no Qwen model.* weights")
    qwen_shards = sorted(set(weight_map.values()))
    stale_index = destination / INDEX_NAME
    if stale_index.exists():
        stale_index.unlink()
    for stale_shard in destination.glob("model-*.safetensors"):
        if not stale_shard.is_symlink():
            raise RuntimeError(f"refusing to remove non-symlink Qwen view shard: {stale_shard}")
        stale_shard.unlink()
    for item in source.iterdir():
        if item.name in {"config.json", INDEX_NAME} or item.name in qwen_shards:
            continue
        if item.is_file() and not item.name.startswith("model-") and item.suffix != ".py":
            _link(item, destination / item.name)
    return {"qwen_weight_count": len(weight_map), "qwen_shard_count": len(qwen_shards)}


def iter_auxiliary_state_dicts(snapshot: str | Path) -> Iterator[dict[str, torch.Tensor]]:
    from safetensors import safe_open

    root = Path(snapshot)
    index = json.loads((root / INDEX_NAME).read_text(encoding="utf-8"))
    selected_by_shard: dict[str, list[tuple[str, str]]] = {}
    for hf_key, shard in index["weight_map"].items():
        official_key = map_hf_key_to_official(hf_key)
        if official_key is not None:
            selected_by_shard.setdefault(shard, []).append((hf_key, official_key))
    if not selected_by_shard:
        raise ValueError("composite checkpoint contains no Sa2VA auxiliary weights")

    for shard, keys in sorted(selected_by_shard.items()):
        state: dict[str, torch.Tensor] = {}
        with safe_open(root / shard, framework="pt", device="cpu") as handle:
            for hf_key, official_key in keys:
                state[official_key] = handle.get_tensor(hf_key)
        yield state


def load_hf_auxiliary_weights(model: torch.nn.Module, snapshot: str | Path) -> dict[str, int]:
    loaded_tensors = 0
    loaded_parameters = 0
    for state in iter_auxiliary_state_dicts(snapshot):
        incompatible = model.load_state_dict(state, strict=False)
        unexpected = [key for key in incompatible.unexpected_keys if key in state]
        if unexpected:
            raise RuntimeError(f"unexpected auxiliary checkpoint keys: {unexpected[:5]}")
        loaded_tensors += len(state)
        loaded_parameters += sum(tensor.numel() for tensor in state.values())
        del state
    return {"loaded_tensors": loaded_tensors, "loaded_parameters": loaded_parameters}
