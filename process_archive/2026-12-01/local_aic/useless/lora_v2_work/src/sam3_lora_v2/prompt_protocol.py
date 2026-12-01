"""Frozen one-call, eight-concept SAM3 prompt protocol."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import yaml


PROMPT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "prompt_config.yaml"
PROMPT_EXECUTION_MODE = "one_batched_call_8_concepts"


@dataclass(frozen=True)
class PromptRecord:
    internal_id: int
    official_id: int
    name: str
    prompt: str


_EXPECTED = (
    PromptRecord(0, 1, "Background", "background"),
    PromptRecord(1, 2, "Building", "building"),
    PromptRecord(2, 3, "Road", "road"),
    PromptRecord(3, 4, "Water", "water"),
    PromptRecord(4, 5, "Barren", "barren land"),
    PromptRecord(5, 6, "Vegetation", "vegetation"),
    PromptRecord(6, 7, "Agricultural", "agricultural land"),
    PromptRecord(7, 8, "Vehicle", "vehicle"),
)


def load_prompt_records(path: Path = PROMPT_CONFIG_PATH) -> tuple[PromptRecord, ...]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("configuration violates the frozen eight-concept prompt protocol")
    rows = payload.get("prompts")
    try:
        records = tuple(PromptRecord(**row) for row in rows)
    except (TypeError, KeyError):
        records = ()
    if payload.get("execution_mode") != PROMPT_EXECUTION_MODE or records != _EXPECTED:
        raise ValueError("configuration violates the frozen eight-concept prompt protocol")
    return records


PROMPT_RECORDS = load_prompt_records()
PROMPTS = tuple(record.prompt for record in PROMPT_RECORDS)
OFFICIAL_IDS = tuple(record.official_id for record in PROMPT_RECORDS)


def reshape_batched_semantic_scores(scores: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Restore flattened query maps to one eight-channel tensor per image."""
    if (
        batch_size <= 0
        or scores.ndim != 4
        or scores.shape[1] != 1
        or scores.shape[0] != batch_size * len(PROMPT_RECORDS)
    ):
        raise ValueError("semantic output must contain eight queries per image")
    return scores[:, 0].reshape(batch_size, len(PROMPT_RECORDS), *scores.shape[-2:])
