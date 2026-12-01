# SAM3 LoRA v2 Training-Unblock Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a gate-controlled SAM3 LoRA v2 pipeline whose seven adapter groups all participate in the approved semantic/presence objective and which can safely enter formal Fold0 training.

**Architecture:** A shared runtime constructs the official model, installs Linear/Conv/packed-QKV LoRA, freezes all base weights, applies an idempotent no-grad vision-trunk boundary, and computes the masked semantic plus decoder-presence loss. Every GPU preflight and training script uses that runtime and records a fail-closed JSON artifact.

**Tech Stack:** Python 3.12, PyTorch BF16/CUDA, official local SAM3 source, pytest, Pillow, NumPy, YAML/JSON/CSV.

## Global Constraints

- Write only below `/root/autodl-tmp/aic/code2/lora_v2`.
- Use `/root/autodl-tmp/aic/code2/models/sam3_justin331_main` and `/root/autodl-tmp/aic/code2/models/sam3-main`; do not download another model.
- Train Fold1-4 (`5597`) and validate Fold0 (`1399`) from `/root/autodl-tmp/aic/splits/v1`.
- Keep 1024 source images, deterministic 1008 input, eight fixed prompts, GT 0 Ignore, and no random augmentation.
- Vision Backbone has zero LoRA, remains frozen/eval/no-grad/detached; every non-backbone base parameter remains frozen.
- Adapter rank is 8, alpha 16, dropout 0, and scaling 2 with effective-rank clamping.
- AdamW updates adapters only with LR `1e-4`, weight decay 0, gradient clip 0.1, BF16, and inverse-square-root scheduling.
- Formal training uses 40 epochs maximum, patience 8, minimum delta `1e-4`, and official Fold0 eight-class mIoU.

---

### Task 1: Packed-QKV LoRA and training-path target selection

**Files:**
- Modify: `src/sam3_lora_v2/adapters.py`
- Modify: `src/sam3_lora_v2/model_introspection.py`
- Modify: `src/sam3_lora_v2/injection.py`
- Modify: `src/sam3_lora_v2/training.py`
- Test: `tests/test_attention_adapters.py`
- Test: `tests/test_introspection.py`
- Test: `tests/test_injection.py`

**Interfaces:**
- Produces: `AttentionLoRA`, `iter_adapter_named_parameters(model)`, and scan rows with `adapter_kind` equal to `linear`, `conv`, or `attention_qkv`.
- Consumes: live `nn.MultiheadAttention` and SAM3 custom MultiheadAttention modules exposing packed or separate Q/K/V weights.

- [ ] **Step 1: Write failing attention-adapter tests**

```python
def test_attention_lora_initial_output_matches_base_and_qkv_receive_gradients():
    base = nn.MultiheadAttention(8, 2)
    wrapped = AttentionLoRA(base)
    query = torch.randn(3, 2, 8)
    expected = copy.deepcopy(base)(query, query, query)[0]
    actual = wrapped(query, query, query)[0]
    assert torch.equal(actual, expected)
    actual.sum().backward()
    assert all(parameter.grad is not None for parameter in wrapped.adapter_parameters())

def test_detector_only_decoder_heads_are_reported_but_not_selected():
    assert is_training_path_eligible("transformer.decoder.bbox_embed.layers.2", "Transformer Decoder") is False
    assert is_training_path_eligible("transformer.decoder.layers.0.self_attn", "Transformer Decoder") is True
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `PYTHONPATH=src /root/autodl-tmp/aic/code2/lora_v1/.venv_sam3/bin/python -m pytest -q tests/test_attention_adapters.py`

Expected: collection/import failure because `AttentionLoRA` and `is_training_path_eligible` do not exist.

- [ ] **Step 3: Implement packed/separate QKV deltas without changing base attention semantics**

```python
class AttentionLoRA(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.q_adapter = LowRankWeight(base.embed_dim, base.embed_dim)
        self.k_adapter = LowRankWeight(base.kdim, base.embed_dim)
        self.v_adapter = LowRankWeight(base.vdim, base.embed_dim)

    def forward(self, query, key, value, **kwargs):
        return attention_forward_with_weight_deltas(
            self.base, query, key, value,
            self.q_adapter.delta(), self.k_adapter.delta(), self.v_adapter.delta(),
            **kwargs,
        )
```

The implementation must preserve batch-first handling, masks, dropout, bias, FA3/custom-attention options, dtype/device, and tuple return semantics. Detector-only `bbox_embed` output layers are marked `selected_for_lora=False` with `reason_if_not_selected="not connected to approved semantic/presence objective"`.

- [ ] **Step 4: Extend injection, iteration, census, and CSV schemas**

Make `_validated_targets` accept attention rows, inject each attention module once, expose every A/B parameter through `iter_adapter_named_parameters`, and reconcile attention adapter counts in the parameter census.

- [ ] **Step 5: Run all CPU tests and verify GREEN**

Run: `PYTHONPATH=src /root/autodl-tmp/aic/code2/lora_v1/.venv_sam3/bin/python -m pytest -q tests`

Expected: all tests pass with no failed test.

### Task 2: Decoder presence supervision and idempotent frozen backbone

**Files:**
- Modify: `src/sam3_lora_v2/loss.py`
- Modify: `src/sam3_lora_v2/frozen_backbone.py`
- Test: `tests/test_loss.py`
- Modify: `tests/test_frozen_backbone.py`

**Interfaces:**
- Produces: `presence_targets(target, valid)`, `select_decoder_presence_logits(out_dict, expected_count)`, and idempotent `install_no_grad_vision_trunk(model)`.

- [ ] **Step 1: Write failing presence and idempotence tests**

```python
def test_presence_uses_only_valid_positive_pixels():
    target = torch.tensor([[[1, 0], [0, 1]], [[0, 0], [0, 0]]], dtype=torch.bool)
    valid = torch.tensor([[[1, 1], [1, 0]], [[1, 1], [1, 1]]], dtype=torch.bool)
    present, supervised = presence_targets(target, valid)
    assert present.tolist() == [True, False]
    assert supervised.tolist() == [True, True]

def test_presence_loss_backpropagates_into_decoder_logits():
    presence = torch.zeros(8, requires_grad=True)
    losses = criterion({"semantic_seg": scores, "presence_logit_dec": presence}, targets)
    losses["core_loss"].backward()
    assert presence.grad is not None and torch.count_nonzero(presence.grad)

def test_install_no_grad_trunk_is_idempotent():
    first = install_no_grad_vision_trunk(model)
    forward_id = id(first.forward)
    second = install_no_grad_vision_trunk(model)
    assert second is first
    assert getattr(second, "_sam3_lora_v2_original_forward") is not None
```

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /root/autodl-tmp/aic/code2/lora_v1/.venv_sam3/bin/python -m pytest -q tests/test_loss.py tests/test_frozen_backbone.py`

Expected: missing presence helpers and non-idempotent wrapper assertion failure.

- [ ] **Step 3: Implement the approved loss bridge**

```python
present = (target & valid).flatten(1).any(1)
supervised = valid.flatten(1).any(1)
presence_logits = select_decoder_presence_logits(out_dict, len(present))
presence_loss = F.binary_cross_entropy_with_logits(
    presence_logits[supervised].float(), present[supervised].float()
) if supervised.any() else outputs.sum() * 0
```

Keep semantic focal/BCE and Dice calculations unchanged and set the default `presence_loss=True`. Assert exact query alignment and never interpret Ignore pixels as negatives.

- [ ] **Step 4: Make the no-grad trunk wrapper idempotent and eval-locked**

Store the original bound forward on the trunk, reuse one patched function, and call `trunk.eval()` whenever installation is requested after `model.train()`.

- [ ] **Step 5: Verify GREEN and run the full CPU suite**

Run: `PYTHONPATH=src /root/autodl-tmp/aic/code2/lora_v1/.venv_sam3/bin/python -m pytest -q tests`

Expected: all tests pass.

### Task 3: Shared runtime, provenance, split gates, and checkpoints

**Files:**
- Create: `src/sam3_lora_v2/runtime.py`
- Create: `src/sam3_lora_v2/provenance.py`
- Create: `src/sam3_lora_v2/checkpoints.py`
- Create: `tests/test_provenance.py`
- Create: `tests/test_checkpoints.py`
- Modify: `configs/lora_v2.yaml`

**Interfaces:**
- Produces: `build_v2_model(device)`, `load_sample(name)`, `make_criterion()`, `train_microbatch(...)`, `validate_fold0(...)`, `collect_provenance()`, `validate_splits()`, `save_adapter(...)`, and `load_adapter(...)`.

- [ ] **Step 1: Write failing deterministic hash, split, and adapter round-trip tests**

```python
def test_split_gate_rejects_overlap(tmp_path):
    (tmp_path / "train.txt").write_text("a.png\nb.png\n")
    (tmp_path / "val.txt").write_text("b.png\nc.png\n")
    with pytest.raises(RuntimeError, match="overlap"):
        validate_split_files(tmp_path / "train.txt", tmp_path / "val.txt", 2, 2)

def test_adapter_state_round_trip_restores_exact_tensors(tmp_path):
    save_adapter(path, model, metadata)
    restored = fresh_model()
    load_adapter(path, restored, expected_hashes=metadata["hashes"])
    for key, value in adapter_state(model).items():
        assert torch.equal(value, adapter_state(restored)[key])
```

- [ ] **Step 2: Verify RED, then implement minimal shared APIs**

Hash files with streaming SHA-256; validate exact counts and empty intersection; serialize adapter-only named tensors plus config, target list, hashes, metric, and epoch; reject missing/unexpected keys and hash mismatch.

- [ ] **Step 3: Add runtime construction and one shared train microbatch**

The model builder uses only local SAM3 code/checkpoint, installs training compatibility, injects from the generated map, freezes base weights, and installs the no-grad trunk. `train_microbatch` uses BF16 autocast and returns losses plus timing fields without stepping the optimizer.

- [ ] **Step 4: Verify all CPU tests**

Run: `PYTHONPATH=src /root/autodl-tmp/aic/code2/lora_v1/.venv_sam3/bin/python -m pytest -q tests`

Expected: all tests pass.

### Task 4: Regenerate module map and pass GPU correctness gates

**Files:**
- Modify: `scripts/model_map_v2.py`
- Modify: `scripts/injection_preflight_v2.py`
- Modify: `scripts/backbone_equivalence_v2.py`
- Modify: `scripts/gradient_census_v2.py`
- Create: `scripts/adapter_reload_v2.py`

**Interfaces:**
- Consumes: Task 1-3 runtime APIs.
- Produces: updated module map, coverage/census, equivalence report, gradient census, and adapter reload report.

- [ ] **Step 1: Refactor scripts to call the shared runtime and write failed statuses on exceptions**

Every status starts with `phase=starting`, ends with `phase=complete` only after gate assertions, and otherwise records `phase=failed`, exception class, and reason.

- [ ] **Step 2: Upload Task 1-4 files to the V2 directory**

Use explicit file mappings and backup every existing remote file before replacement.

- [ ] **Step 3: Run module map and injection preflight**

Run: `PYTHONPATH=src:<sam3-main> <venv-python> scripts/model_map_v2.py` followed by `scripts/injection_preflight_v2.py`.

Expected: zero Vision Backbone targets, seven non-empty active groups, packed QKV entries present, optimizer identity passed, and base trainable count zero.

- [ ] **Step 4: Run GPU equivalence, gradient census, and adapter reload**

Expected: eight-image argmax agreement 100%; all selected adapter gradients non-None; base gradients absent; no NaN/Inf; all seven groups active; restored tensors and outputs exactly match the saved adapter model within BF16 tolerance.

### Task 5: Cache assessment and real speed benchmark

**Files:**
- Create: `src/sam3_lora_v2/cache.py`
- Create: `tests/test_cache.py`
- Create: `scripts/cache_preflight_v2.py`
- Create: `scripts/speed_benchmark_v2.py`

**Interfaces:**
- Produces: schema-preserving feature serialization, fingerprint validation, cache gate result, and comparable online/cache benchmark results.

- [ ] **Step 1: Write RED tests for nested feature schema, fingerprint mismatch, and byte estimates**
- [ ] **Step 2: Implement BF16/FP16-only cache records at the trunk/neck boundary**
- [ ] **Step 3: Verify CPU cache tests and run eight-image online/reload equivalence**
- [ ] **Step 4: Benchmark batch/accumulation `(4,1)`, `(2,2)`, `(1,4)` with 5 warmup and 50 measured optimizer updates**
- [ ] **Step 5: Select the fastest stable mode and enforce at least 20% train-time improvement versus LoRA v1**

Expected output includes sec/image, sec/update, projected train/validation epoch time, VRAM, load/forward/backward/optimizer time, OOM flags, and cache break-even epochs.

### Task 6: Overfit32 and formal training entrypoint

**Files:**
- Create: `scripts/overfit32_v2.py`
- Create: `scripts/formal_train_v2.py`
- Create: `scripts/final_fold0_v2.py`
- Create: `src/sam3_lora_v2/gates.py`
- Create: `tests/test_gates.py`
- Modify: `README.md`

**Interfaces:**
- Produces: consolidated preflight manifest, resumable training, best adapter, final Fold0 metrics, and operator documentation.

- [ ] **Step 1: Write RED tests proving formal training refuses any missing/failed gate**

```python
def test_formal_gate_requires_every_named_preflight():
    statuses = {name: {"phase": "complete", "gate_passed": True} for name in REQUIRED_GATES}
    statuses["gradient_census"]["gate_passed"] = False
    with pytest.raises(RuntimeError, match="gradient_census"):
        require_formal_training_gates(statuses)
```

- [ ] **Step 2: Implement the consolidated gate and Overfit32 using a fresh model**

Overfit32 uses the fixed first 32 historical training samples, at most 20 epochs, and records finite loss plus fitting metrics. It never supplies weights to formal training.

- [ ] **Step 3: Implement formal training from a fresh model**

Use the selected physical batch/accumulation, shared microbatch path, official inverse-square-root scheduler, per-epoch full Fold0 validation, adapter-only best/last checkpoints, timing breakdown, early stopping, and resume hash checks.

- [ ] **Step 4: Implement independent final Fold0 reload evaluation**

Write per-class IoU, mIoU, pixel accuracy, confusion matrix, and per-image metrics after loading `best_adapter.pt` into a fresh base model.

- [ ] **Step 5: Run all tests, Overfit32, then start formal training only if every gate passes**

Expected: formal trainer refuses failed gates; Overfit32 passes; formal process writes `logs/train.log`, histories, checkpoints, and progress status immediately after launch.

### Task 7: Final verification and report

**Files:**
- Create: `outputs/sam3_lora_v2/README.md`
- Create: `outputs/sam3_lora_v2/comparison/pretraining_status.json`

**Interfaces:**
- Consumes: all prior gate artifacts and process state.
- Produces: a concise auditable status stating whether formal training started and its measured expected duration.

- [ ] **Step 1: Run the full CPU test suite and Python compilation**
- [ ] **Step 2: Re-read every preflight JSON and verify required fields and hashes**
- [ ] **Step 3: Confirm the GPU process, utilization, log growth, and first finite optimizer updates**
- [ ] **Step 4: Record measured v2 speedup versus v1 and the estimated first validation time**

Expected: no success claim is made without fresh command output and every required artifact remains under the V2 directory.
