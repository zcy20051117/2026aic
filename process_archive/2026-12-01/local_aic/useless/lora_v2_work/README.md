# SAM3 LoRA v2

This is the isolated SAM3 LoRA V2 experiment. The experiment protocol is
frozen in `configs/lora_v2.yaml`; the exact text concepts and IDs are owned by
`configs/prompt_config.yaml` and validated by
`src/sam3_lora_v2/prompt_protocol.py`.

## Prompt execution contract

One prompt configuration contains eight fixed class concepts. For every
physical image batch, all eight concepts are encoded and grounded together in
one batched SAM3 model call. This means one image plus eight `FindQuery`
records and eight class score maps. It does not mean one concatenated text
query, and it does not run eight serial image forwards.

Read-only sources:

- Base SAM3 source: `Justin331/sam3` (resolved from the existing official source)
- Existing read-only trees: `/root/autodl-tmp/aic/code2/lora_v1`,
  `/root/autodl-tmp/aic/code2/baseline_v1`, `/root/autodl-tmp/aic/code2/models`,
  `/root/autodl-tmp/aic/code2/zero`, `/root/autodl-tmp/aic/code`,
  `/root/autodl-tmp/aic/train`, `/root/autodl-tmp/aic/splits`, and
  `/root/autodl-tmp/aic/test_1`

No files are written to those sources.

All V2 generated outputs belong under:

`/root/autodl-tmp/aic/code2/lora_v2`

Formal training is gated by prompt, coverage, gradient, equivalence, adapter
reload, overfit, and speed preflights.
