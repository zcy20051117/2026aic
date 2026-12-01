# SAM3 LoRA v2

This is an isolated V2 staging scaffold. The protocol is frozen in
`configs/lora_v2.yaml` and `src/sam3_lora_v2/constants.py`.

Read-only sources:

- Base SAM3 source: `Justin331/sam3` (resolved from the existing official source)
- Existing read-only trees: `/root/autodl-tmp/aic/lora_v1`,
  `/root/autodl-tmp/aic/baseline_v1`, `/root/autodl-tmp/aic/models`,
  `/root/autodl-tmp/aic/zero`, `/root/autodl-tmp/aic/code`,
  `/root/autodl-tmp/aic/train`, `/root/autodl-tmp/aic/splits`, and
  `/root/autodl-tmp/aic/test_1`

No files are written to those sources.

All V2 generated outputs belong under:

`/root/autodl-tmp/aic/code2/lora_v2`

This scaffold intentionally contains no training scripts, jobs, checkpoints,
benchmarks, or caches.
