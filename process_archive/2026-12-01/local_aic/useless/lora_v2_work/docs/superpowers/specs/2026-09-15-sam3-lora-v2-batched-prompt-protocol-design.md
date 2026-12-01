# SAM3 LoRA V2 Batched Prompt Protocol Design

## Goal

Make the LoRA V2 prompt path explicitly match the accepted SAM3 zero-shot and
LoRA V1 semantic protocol: one image, eight fixed text concepts, and one
batched model call producing eight class score maps. Only the trainability
policy may differ between LoRA V1 and LoRA V2.

## Frozen Prompt Contract

The project owns one prompt configuration file containing exactly these eight
records in this order:

1. `background`
2. `building`
3. `road`
4. `water`
5. `barren land`
6. `vegetation`
7. `agricultural land`
8. `vehicle`

The configuration uses the same `internal_id`, `official_id`, `name`, and
`prompt` fields as
`code2/zero/outputs/sam3_zero_v1/prompt_config.yaml`. No synonym expansion,
prompt ensemble, reordered class list, or combined long-form text is allowed.

## Runtime Semantics

For each source image, the data adapter constructs one SAM3 `Datapoint` with
one image and eight `FindQueryLoaded` records. Every query maps to image zero;
its text ID identifies one of the eight concepts. The collator batches the
queries, and the training or validation loop invokes `model(...)` exactly once
for that image or physical image batch.

The vision trunk therefore processes each image once. Text encoding and
grounding process all eight concepts together. The expected semantic output is
eight binary class score maps per image, which are reshaped to `(B, 8, H, W)`
before pixel-wise argmax. A single combined text query is invalid because the
official SAM3 query path would return one binary concept map rather than eight
class maps. Eight serial model calls are also invalid because they would break
the accepted batched execution and speed protocol.

## Supervision and Evaluation

Each of the eight queries keeps its own binary semantic target. Absent classes
remain present as queries with all-zero targets. The same valid-pixel mask is
attached to all eight queries, and AIC label zero remains excluded from all
semantic and presence supervision.

Validation restores the eight continuous class maps to 1024 by 1024, applies
pixel-wise argmax, converts internal IDs 0 through 7 to official IDs 1 through
8, and excludes ground-truth ID zero from the official Fold0 metrics. This
change does not alter the loss, fusion rule, split, resolution, augmentation,
or checkpoint source.

## Source of Truth and Provenance

LoRA V2 adds a project-local `configs/prompt_config.yaml` with the frozen eight
records. Runtime constants are loaded from or checked against this file so the
configuration cannot silently diverge from code. Preflight artifacts record
the prompt file SHA-256 and the execution mode string
`one_batched_call_8_concepts`.

The remote zero-shot and LoRA V1 workspaces remain read-only. All V2 files and
artifacts stay under `/root/autodl-tmp/aic/code2/lora_v2`.

## Tests and Gates

CPU tests must prove:

- the prompt configuration contains exactly eight records with the accepted
  IDs, names, texts, and order;
- one data sample produces one image and eight retained queries;
- every query maps to the same image and retains its own binary target;
- the collated representation supports one model invocation and an
  `(B, 8, H, W)` semantic reshape;
- a combined one-query prompt, missing concept, duplicate ID, or reordered
  concept list is rejected;
- the prompt hash and execution mode are emitted into preflight provenance.

After the CPU suite passes, one GPU smoke test must verify the real SAM3 output
shape, one-call execution, gradient census, initial equivalence, and speed
benchmark. Formal training remains blocked until the existing preflight gates
pass.

## Out of Scope

This protocol correction does not add a new multi-class head, concatenate the
eight concepts into one text string, change LoRA targets, unfreeze base model
parameters, change the presence-loss decision, or start formal training.
