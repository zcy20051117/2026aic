from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import HfApi


ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "ByteDance/Sa2VA-Qwen3-VL-4B-SAM3"
HF_ENDPOINT = "https://hf-mirror.com"


def build_hf_api() -> HfApi:
    return HfApi(endpoint=HF_ENDPOINT)


def main() -> None:
    info = build_hf_api().model_info(MODEL_ID)
    if info.id != MODEL_ID or not info.sha or len(info.sha) != 40:
        raise RuntimeError(f"Could not resolve immutable revision for {MODEL_ID}: {info}")
    config_path = ROOT / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["model_id"] != MODEL_ID:
        raise RuntimeError(f"Configured model is not the approved ByteDance model: {config['model_id']}")
    config["model_revision"] = info.sha
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"model_id": info.id, "revision": info.sha, "private": info.private, "gated": info.gated}))


if __name__ == "__main__":
    main()
