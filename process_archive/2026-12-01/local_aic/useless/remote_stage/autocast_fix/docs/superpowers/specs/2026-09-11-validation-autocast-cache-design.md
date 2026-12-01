# Validation Autocast Cache Isolation Design

## Problem

Sa2VA trains under BF16 autocast and validates the same model under
`torch.inference_mode()`.  The validation forward can leave inference tensors
in PyTorch's autocast weight cache.  On the next training forward, a trainable
linear layer can reuse that cached cast and fail with `RuntimeError: Inference
tensors cannot be saved for backward`.

## Decision

Keep deterministic validation unchanged: `model.eval()`,
`torch.inference_mode()`, BF16 autocast, and deterministic generation remain
required.  Immediately after the evaluator returns, clear PyTorch's autocast
cache before training can resume.  The cache clear belongs in the shared epoch
loop so tiny-overfit and formal training receive identical protection.

## Safety and Verification

Add a CPU regression test that deliberately creates an inference tensor in the
autocast cache during evaluation and asserts the cache is cleared before the
next epoch.  Run the focused test, the complete unit suite, then resume the
existing tiny-overfit checkpoint from epoch 2 and require its machine-readable
gate to pass.

