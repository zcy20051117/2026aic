# Validation Autocast Cache Isolation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prevent deterministic inference-mode validation from poisoning the next epoch's autograd execution.

**Architecture:** The shared training loop owns the transition between validation and training, so it will clear PyTorch's autocast cache after every evaluator call.  A focused regression test verifies ordering without loading the real 5B-parameter model.

**Tech Stack:** Python 3.11, PyTorch 2.6, pytest

## Global Constraints

- Preserve `model.eval()` and `torch.inference_mode()` during validation.
- Preserve deterministic generation settings.
- Do not modify protected dataset, split, test, backup, or legacy code trees.
- Resume tiny-overfit from `checkpoints/tiny_overfit_v1/last.pt` after verification.

---

### Task 1: Clear autocast cache at the validation boundary

**Files:**
- Modify: `aic_sa2va/train_loop.py`
- Test: `tests/test_train_runner.py`

**Interfaces:**
- Consumes: `torch.clear_autocast_cache() -> None`
- Produces: `run_training(...)` that clears cached inference casts after evaluation

- [ ] **Step 1: Write the failing regression test**

Patch `torch.clear_autocast_cache`, execute two epochs, and assert the clear is
called once per evaluation and before the next epoch's first training forward.

```python
def test_training_clears_autocast_cache_after_each_validation(
    monkeypatch, tmp_path: Path
) -> None:
    events: list[str] = []

    class RecordingModel(FakeModel):
        def forward(self, data, mode="loss"):
            events.append(f"train:{data['epoch']}")
            return super().forward(data, mode)

    model = RecordingModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    monkeypatch.setattr(torch, "clear_autocast_cache", lambda: events.append("clear"))

    run_training(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        batches_for_epoch=lambda epoch: [{"target": torch.tensor(1.0), "epoch": epoch}],
        evaluate=lambda model, epoch: events.append(f"eval:{epoch}") or {"miou": epoch},
        output_dir=tmp_path,
        max_epochs=2,
        accumulation_steps=1,
    )

    assert events == ["train:0", "eval:1", "clear", "train:1", "eval:2", "clear"]
```

- [ ] **Step 2: Run the focused test and verify RED**

Run: `pytest -q tests/test_train_runner.py -k clears_autocast_cache`

Expected: FAIL because `run_training` does not call
`torch.clear_autocast_cache()`.

- [ ] **Step 3: Implement the minimal fix**

Insert `torch.clear_autocast_cache()` immediately after the
`torch.inference_mode()` validation context exits.

```python
model.eval()
with torch.inference_mode():
    validation = evaluate(model, epoch_index + 1)
torch.clear_autocast_cache()
```

- [ ] **Step 4: Verify GREEN and regression suite**

Run: `pytest -q tests/test_train_runner.py -k clears_autocast_cache`

Expected: one focused test passes.

Run: `pytest -q`

Expected: all project tests pass.

- [ ] **Step 5: Migrate the compatible epoch-2 checkpoint metadata**

Load `checkpoints/tiny_overfit_v1/last.pt`, require every saved metadata field
except `integration_source_sha256` to equal the current expected metadata, and
write an independent `last_autocast_fix.pt` whose integration source hash
matches the tested fix.  Do not overwrite the original checkpoint.

- [ ] **Step 6: Resume the GPU tiny-overfit gate**

Run: `python scripts/run_tiny_overfit.py --images 64 --epochs 3 --resume checkpoints/tiny_overfit_v1/last_autocast_fix.pt`

Expected: epoch 3 completes and `tiny_overfit/gate.json` reports `PASS`.

- [ ] **Step 7: Commit the verified fix**

Commit the two docs, regression test, training-loop change, and updated tiny
gate evidence with message `fix: isolate validation autocast cache`.
