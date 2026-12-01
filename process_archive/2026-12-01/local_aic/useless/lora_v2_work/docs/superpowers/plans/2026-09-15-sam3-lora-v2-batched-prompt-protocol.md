# SAM3 LoRA V2 Batched Prompt Protocol Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make LoRA V2 use the zero-shot-compatible `one_batched_call_8_concepts` contract from a single frozen prompt configuration file, with eight class queries and one model call per physical image batch.

**Architecture:** A small prompt-protocol module loads and validates the project-local YAML file and exposes immutable records, text prompts, IDs, execution mode, and a strict output reshape helper. The existing AIC adapter consumes those validated records, while a CPU preflight script writes prompt provenance. The SAM3 model architecture, loss, LoRA coverage, and evaluation fusion remain unchanged.

**Tech Stack:** Python 3.12, PyTorch, PyYAML, pytest, official SAM3 dataclasses.

## Global Constraints

- All new remote files stay under `/root/autodl-tmp/aic/code2/lora_v2`.
- `code2/zero`, `code2/lora_v1`, the official SAM3 source, model weights, data, and splits are read-only.
- Prompt execution is exactly `one_batched_call_8_concepts`.
- Prompt text and order are exactly: `background`, `building`, `road`, `water`, `barren land`, `vegetation`, `agricultural land`, `vehicle`.
- One combined long-form query and eight serial model calls are forbidden.
- One image retains eight binary semantic targets and one shared Ignore-validity mask.
- Only the V2 parameter-update policy may differ from LoRA V1.
- The workspace is not a Git repository, so task completion is recorded through test output, file hashes, and timestamped remote backups rather than commits.

---

### Task 1: Frozen prompt configuration and validator

**Files:**
- Create: `configs/prompt_config.yaml`
- Create: `src/sam3_lora_v2/prompt_protocol.py`
- Create: `tests/test_prompt_protocol.py`

**Interfaces:**
- Produces: `PromptRecord`, `PROMPT_CONFIG_PATH`, `PROMPT_EXECUTION_MODE`, `load_prompt_records()`, `PROMPT_RECORDS`, `PROMPTS`, `OFFICIAL_IDS`, and `reshape_batched_semantic_scores()`.
- Consumes: a YAML mapping whose `prompts` value is the exact accepted list of eight records.

- [ ] **Step 1: Write the failing configuration tests**

```python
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
    assert tuple((r.internal_id, r.official_id, r.name, r.prompt) for r in PROMPT_RECORDS) == EXPECTED


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "reordered", "combined"])
def test_prompt_validator_rejects_protocol_drift(tmp_path: Path, mutation: str):
    rows = [
        {"internal_id": i, "official_id": i + 1, "name": name, "prompt": prompt}
        for i, _, name, prompt in EXPECTED
    ]
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[1]["internal_id"] = 0
    elif mutation == "reordered":
        rows[0], rows[1] = rows[1], rows[0]
    else:
        rows = [{"internal_id": 0, "official_id": 1, "name": "All", "prompt": ", ".join(r[3] for r in EXPECTED)}]
    path = tmp_path / "prompt.yaml"
    path.write_text(yaml.safe_dump({"prompts": rows}, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen eight-concept prompt protocol"):
        load_prompt_records(path)


def test_semantic_scores_reshape_from_flat_queries_to_eight_channels():
    flat = torch.arange(16 * 3 * 4).reshape(16, 1, 3, 4)
    shaped = reshape_batched_semantic_scores(flat, batch_size=2)
    assert shaped.shape == (2, 8, 3, 4)
    assert torch.equal(shaped[1, 0], flat[8, 0])


def test_semantic_scores_reject_wrong_query_count():
    with pytest.raises(ValueError, match="eight queries per image"):
        reshape_batched_semantic_scores(torch.zeros(15, 1, 3, 4), batch_size=2)
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run remotely:

```bash
cd /root/autodl-tmp/aic/code2/lora_v2
PYTHONPATH=src /root/autodl-tmp/aic/code2/lora_v1/.venv_sam3/bin/python -m pytest tests/test_prompt_protocol.py -q
```

Expected: collection fails because `sam3_lora_v2.prompt_protocol` does not exist.

- [ ] **Step 3: Add the exact YAML configuration**

```yaml
execution_mode: one_batched_call_8_concepts
prompts:
  - {internal_id: 0, official_id: 1, name: Background, prompt: background}
  - {internal_id: 1, official_id: 2, name: Building, prompt: building}
  - {internal_id: 2, official_id: 3, name: Road, prompt: road}
  - {internal_id: 3, official_id: 4, name: Water, prompt: water}
  - {internal_id: 4, official_id: 5, name: Barren, prompt: barren land}
  - {internal_id: 5, official_id: 6, name: Vegetation, prompt: vegetation}
  - {internal_id: 6, official_id: 7, name: Agricultural, prompt: agricultural land}
  - {internal_id: 7, official_id: 8, name: Vehicle, prompt: vehicle}
```

- [ ] **Step 4: Implement the minimal strict loader and reshape helper**

```python
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml


PROMPT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/prompt_config.yaml"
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
    rows = payload.get("prompts") if isinstance(payload, dict) else None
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
    if scores.ndim != 4 or scores.shape[1] != 1 or scores.shape[0] != batch_size * 8:
        raise ValueError("semantic output must contain eight queries per image")
    return scores[:, 0].reshape(batch_size, 8, *scores.shape[-2:])
```

- [ ] **Step 5: Run the focused tests and verify GREEN**

Expected: all tests in `tests/test_prompt_protocol.py` pass.

---

### Task 2: Wire the validated protocol into the adapter

**Files:**
- Modify: `src/sam3_lora_v2/constants.py`
- Modify: `src/sam3_lora_v2/official_adapter.py`
- Modify: `tests/test_config.py`
- Create: `tests/test_official_adapter.py`

**Interfaces:**
- Consumes: `PROMPT_RECORDS`, `PROMPTS`, and `OFFICIAL_IDS` from `prompt_protocol.py`.
- Produces: one `Datapoint` containing one image and eight exact `FindQueryLoaded` records.

- [ ] **Step 1: Write the failing adapter structure test**

```python
import torch

from sam3_lora_v2.official_adapter import _datapoint
from sam3_lora_v2.prompt_protocol import PROMPT_RECORDS


def test_one_image_creates_eight_queries_for_one_batched_model_call():
    image = torch.zeros(3, 1024, 1024)
    target = torch.tensor([[1, 2], [0, 8]], dtype=torch.uint8).repeat_interleave(512, 0).repeat_interleave(512, 1)
    point, valid = _datapoint(image, target)
    assert len(point.images) == 1
    assert len(point.find_queries) == 8
    assert [query.query_text for query in point.find_queries] == [record.prompt for record in PROMPT_RECORDS]
    assert [query.image_id for query in point.find_queries] == [0] * 8
    assert [query.inference_metadata.original_category_id for query in point.find_queries] == list(range(1, 9))
    assert all(query.semantic_target.shape == (1008, 1008) for query in point.find_queries)
    assert valid.shape == (1008, 1008)
```

- [ ] **Step 2: Run the test and verify RED**

Expected: the test fails until `official_adapter.py` consumes validated prompt records rather than constructing IDs independently.

- [ ] **Step 3: Re-export validated constants and consume records**

In `constants.py`, replace the handwritten prompt/ID definitions with:

```python
from .prompt_protocol import OFFICIAL_IDS, PROMPTS
```

In `official_adapter.py`, import `PROMPT_RECORDS` and construct metadata with
`record.internal_id`, `record.official_id`, and `record.prompt`. Retain
`image_id=0`, one target per record, and the existing deterministic transforms.

- [ ] **Step 4: Strengthen the existing YAML test**

Assert that `configs/lora_v2.yaml` contains:

```yaml
protocol:
  prompt_config: configs/prompt_config.yaml
  text_prompt_execution: one_batched_call_8_concepts
```

and remove the duplicated inline prompt list from that file.

- [ ] **Step 5: Run adapter and configuration tests and verify GREEN**

Run:

```bash
PYTHONPATH=src /root/autodl-tmp/aic/code2/lora_v1/.venv_sam3/bin/python -m pytest tests/test_prompt_protocol.py tests/test_official_adapter.py tests/test_config.py -q
```

Expected: all selected tests pass.

---

### Task 3: Prompt provenance preflight

**Files:**
- Create: `src/sam3_lora_v2/provenance.py`
- Create: `scripts/prompt_protocol_preflight.py`
- Create: `tests/test_provenance.py`

**Interfaces:**
- Produces: `sha256_file(path)` and `prompt_protocol_manifest()`.
- Writes: `outputs/sam3_lora_v2/preflight/prompt_protocol.json`.

- [ ] **Step 1: Write the failing provenance test**

```python
import hashlib

from sam3_lora_v2.prompt_protocol import PROMPT_CONFIG_PATH
from sam3_lora_v2.provenance import prompt_protocol_manifest


def test_prompt_manifest_records_hash_mode_and_exact_records():
    manifest = prompt_protocol_manifest()
    expected_hash = hashlib.sha256(PROMPT_CONFIG_PATH.read_bytes()).hexdigest()
    assert manifest["prompt_config_sha256"] == expected_hash
    assert manifest["text_prompt_execution"] == "one_batched_call_8_concepts"
    assert manifest["concept_count"] == 8
    assert [row["prompt"] for row in manifest["prompts"]] == [
        "background", "building", "road", "water", "barren land",
        "vegetation", "agricultural land", "vehicle",
    ]
```

- [ ] **Step 2: Run the focused test and verify RED**

Expected: import fails because `sam3_lora_v2.provenance` does not exist.

- [ ] **Step 3: Implement manifest construction and writer**

`prompt_protocol_manifest()` serializes every frozen `PromptRecord`, the exact
execution mode, count eight, relative config path, and SHA-256. The script
writes formatted UTF-8 JSON under the existing preflight directory and prints
the same JSON.

- [ ] **Step 4: Run the focused test and preflight script**

Run:

```bash
PYTHONPATH=src /root/autodl-tmp/aic/code2/lora_v1/.venv_sam3/bin/python -m pytest tests/test_provenance.py -q
PYTHONPATH=src /root/autodl-tmp/aic/code2/lora_v1/.venv_sam3/bin/python scripts/prompt_protocol_preflight.py
```

Expected: the test passes and `prompt_protocol.json` reports eight concepts and
`one_batched_call_8_concepts`.

---

### Task 4: CPU regression gate and remote synchronization

**Files:**
- Verify all changed files from Tasks 1 through 3.
- Update: `README.md`

**Interfaces:**
- Produces: a CPU-tested remote source tree ready for the later GPU smoke gate.

- [ ] **Step 1: Document the non-ambiguous execution contract**

Add a short README section stating:

```text
One prompt configuration contains eight fixed class concepts. They are encoded
and grounded together in one batched SAM3 model call; they are neither one
concatenated text query nor eight serial image forwards.
```

- [ ] **Step 2: Upload only explicit changed files**

Use `upload_code2.py` mappings into `lora_v2/...`; pass `--backup-existing` for
every existing remote destination. Do not upload credentials or write outside
the V2 workspace.

- [ ] **Step 3: Run the complete CPU suite**

Run:

```bash
cd /root/autodl-tmp/aic/code2/lora_v2
PYTHONPATH=src /root/autodl-tmp/aic/code2/lora_v1/.venv_sam3/bin/python -m pytest tests -q
```

Expected: the entire suite passes with no failure or collection error.

- [ ] **Step 4: Verify remote file hashes and containment**

List the modified files, calculate SHA-256 values, and assert each resolved
path starts with `/root/autodl-tmp/aic/code2/lora_v2/`.

---

### Task 5: Deferred GPU smoke gate

**Files:**
- Modify only if necessary after evidence: `scripts/gradient_census_v2.py`
- Modify only if necessary after evidence: `scripts/backbone_equivalence_v2.py`
- Modify only if necessary after evidence: `scripts/cache_speed_benchmark_v2.py`

**Interfaces:**
- Consumes: the CPU-verified prompt protocol and the real SAM3 checkpoint.
- Produces: real output-shape, equivalence, gradient, and speed evidence.

- [ ] **Step 1: Ask the user to start the GPU instance**

Do this only after Tasks 1 through 4 pass.

- [ ] **Step 2: Run one real forward smoke test**

Assert that one physical image batch invokes the model once and yields eight
semantic query maps per image. Record output shapes and prompt execution mode.

- [ ] **Step 3: Re-run affected preflight gates**

Run injection equivalence, one-batch gradient census, adapter reload, online
speed benchmark, and cached speed benchmark. Do not reuse old speed results as
proof for changed code.

- [ ] **Step 4: Enforce the formal-training gate**

Do not start long training unless all functional preflights pass and the best
stable mode improves LoRA V1 train seconds per epoch by at least 20 percent.
