"""Provenance helpers for immutable LoRA V2 protocol inputs."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path

from .prompt_protocol import (
    PROMPT_CONFIG_PATH,
    PROMPT_EXECUTION_MODE,
    PROMPT_RECORDS,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prompt_protocol_manifest() -> dict:
    return {
        "prompt_config": "configs/prompt_config.yaml",
        "prompt_config_sha256": sha256_file(PROMPT_CONFIG_PATH),
        "text_prompt_execution": PROMPT_EXECUTION_MODE,
        "concept_count": len(PROMPT_RECORDS),
        "prompts": [asdict(record) for record in PROMPT_RECORDS],
    }
