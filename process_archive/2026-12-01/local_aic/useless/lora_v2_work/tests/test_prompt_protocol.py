from pathlib import Path

import pytest
import torch
import yaml

from sam3_lora_v2.prompt_protocol import (
    PROMPT_EXECUTION_MODE,
    PROMPT_RECORDS,
    load_prompt_records,
    reshape_batched_semantic_scores,
)


EXPECTED = (
    (0, 1, "Background", "background"),
    (1, 2, "Building", "building"),
    (2, 3, "Road", "road"),
    (3, 4, "Water", "water"),
    (4, 5, "Barren", "barren land"),
    (5, 6, "Vegetation", "vegetation"),
    (6, 7, "Agricultural", "agricultural land"),
    (7, 8, "Vehicle", "vehicle"),
)


def test_prompt_config_is_one_batched_call_with_exact_eight_concepts():
    assert PROMPT_EXECUTION_MODE == "one_batched_call_8_concepts"
    assert tuple(
        (record.internal_id, record.official_id, record.name, record.prompt)
        for record in PROMPT_RECORDS
    ) == EXPECTED


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "reordered", "combined"])
def test_prompt_validator_rejects_protocol_drift(tmp_path: Path, mutation: str):
    rows = [
        {
            "internal_id": internal_id,
            "official_id": official_id,
            "name": name,
            "prompt": prompt,
        }
        for internal_id, official_id, name, prompt in EXPECTED
    ]
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[1]["internal_id"] = 0
    elif mutation == "reordered":
        rows[0], rows[1] = rows[1], rows[0]
    else:
        rows = [{
            "internal_id": 0,
            "official_id": 1,
            "name": "All",
            "prompt": ", ".join(row[3] for row in EXPECTED),
        }]
    path = tmp_path / "prompt.yaml"
    path.write_text(
        yaml.safe_dump(
            {"execution_mode": PROMPT_EXECUTION_MODE, "prompts": rows},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="frozen eight-concept prompt protocol"):
        load_prompt_records(path)


def test_semantic_scores_reshape_from_flat_queries_to_eight_channels():
    flat = torch.arange(16 * 3 * 4).reshape(16, 1, 3, 4)
    shaped = reshape_batched_semantic_scores(flat, batch_size=2)
    assert shaped.shape == (2, 8, 3, 4)
    assert torch.equal(shaped[1, 0], flat[8, 0])


@pytest.mark.parametrize(
    "scores,batch_size",
    [
        (torch.zeros(15, 1, 3, 4), 2),
        (torch.zeros(16, 2, 3, 4), 2),
        (torch.zeros(16, 1, 3), 2),
        (torch.zeros(8, 1, 3, 4), 0),
    ],
)
def test_semantic_scores_reject_invalid_shape_or_batch_size(scores, batch_size):
    with pytest.raises(ValueError, match="eight queries per image"):
        reshape_batched_semantic_scores(scores, batch_size=batch_size)
