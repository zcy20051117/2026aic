# Pure-Background Hybrid Training Design (Scheme 3)

Date: 2026-09-11  
Status: approved direction, implementation pending review  
Scope: Sa2VA AIC Baseline V1 training robustness

## Problem

The positive-only sampler currently assumes every training mask contains at least
one foreground class in IDs 2 through 8. The full Fold1 training split contains
pure-Background images (valid pixels are class 1, with no class 2--8), so training
raises `ValueError` when one of those samples is reached. Filtering known
filenames is not robust because other splits or future data may contain the same
valid case.

## Goals

- Accept any valid training image that contains foreground classes, Background,
  or both without filename-specific exceptions.
- Preserve foreground-positive training as the primary learning objective.
- Give the model explicit supervision for pure-Background images.
- Teach foreground prompts to return an empty mask when the image contains no
  foreground target.
- Keep the formal validation and test protocol unchanged: seven foreground
  prompts (classes 2--8), probability fusion, and residual Background.
- Keep Ignore pixels (class 0) at exactly zero loss weight.

## Non-goals

- Background will not become an eighth competing prompt during formal inference.
- Mixed foreground/Background images will not receive a Background query in this
  version.
- This change does not alter the label IDs, official split files, threshold,
  metric definition, or early-stopping criterion.

## Training query policy

For every sample, inspect the transformed semantic mask dynamically.

1. If one or more foreground IDs in 2--8 are present, use the existing
   deterministic positive-class selector. The target is `semantic == class_id`.
   Background pixels remain valid negatives for that foreground query.
2. If no foreground ID is present but at least one valid Background pixel
   (`semantic == 1`) is present, use the pure-Background schedule below.
3. If the mask contains only Ignore pixels (`semantic == 0`), fail with a clear
   data-validation error. Such a sample has no trainable pixels and silently
   accepting it would produce a meaningless zero-weight step.
4. Any label outside 0--8 remains a hard data error.

This ordering makes the policy foreground-first: foreground classes 2--8 are
always selected when present; Background supervision is only a fallback for
images with no foreground class.

## Pure-Background schedule

Pure-Background samples alternate deterministically between two modes across
epochs. A stable SHA-256-derived offset from `(seed, filename)` avoids dependence
on Python hash randomization or DataLoader worker order.

- Background-positive mode: query class 1 with the training-only Background
  prompt; target is `semantic == 1`; `positive=True`.
- Foreground-absent mode: query one deterministic class from 2--8; target is an
  all-zero binary mask; `positive=False`.

The mode is selected by `(stable_offset + epoch) % 2`. The absent foreground
class cycles with `(stable_offset + epoch // 2) % 7`, so repeated epochs do not
always expose the same absent class. The policy is reproducible under resume
because dataset epoch is restored by the existing training loop.

Both modes use `valid_mask = semantic != 0`. Consequently Ignore pixels have
zero CE/Dice contribution even if the official point sampler selects their
locations.

## Prompt contract

`prompts/prompts_v1.json` will be versioned as `v1.1` and retain the existing
`classes` mapping for foreground IDs 2--8. A separate top-level
`background_training` record will hold class ID 1, name `Background`, and its
prompt. Keeping it outside `classes` prevents existing formal and zero-shot
evaluation loops from accidentally treating Background as an eighth competing
prompt.

The Background prompt will request all valid regions not belonging to the seven
foreground semantic classes and will explicitly exclude ignored/unlabelled
pixels. It is a training-only contract in this experiment.

## Target and metadata contract

The target builder will support:

- a non-empty positive target for class 1 on pure-Background samples;
- the existing positive targets for classes 2--8;
- an explicit all-zero target for absent foreground queries.

Each returned sample/official record will retain `target_class_id` and add or
propagate the `positive` flag so diagnostics can distinguish Background-positive
and foreground-absent examples. The tensors passed into the official Sa2VA loss
remain the existing binary mask plus valid mask; no loss implementation or
point-sampler fork is required.

## Evaluation contract

Formal Fold0 validation remains exactly the established Baseline V1 protocol:

- `model.eval()` and `torch.inference_mode()`;
- deterministic generation (`do_sample=False` and fixed generation config);
- prompts only for IDs 2--8;
- raw logits converted to probabilities exactly once;
- foreground predictions fused by the existing fixed heuristic;
- Background assigned as the residual valid semantic class;
- Ignore excluded from scoring;
- official eight-class mIoU and per-class IoU;
- the existing early-stopping rule remains unchanged.

The training-only Background prompt therefore cannot dominate or recalibrate the
seven-prompt formal fusion path.

## Tiny-overfit and gate behavior

The source and prompt hashes change, so all previously generated tiny-overfit and
throughput gates are stale by design. They must not be resumed or migrated into
the new policy. Existing artifacts should be archived, not deleted, and the
following gates rerun from scratch:

1. Unit tests for foreground-first selection, deterministic epoch alternation,
   Background targets, absent all-zero targets, Ignore weighting, invalid labels,
   and ignore-only masks.
2. A GPU forward/backward smoke test that explicitly covers both modes of a
   pure-Background sample and verifies finite losses plus nonzero gradients on
   the intended trainable modules.
3. The 64-image, three-epoch tiny-overfit gate.
4. The 64-image, seven-prompt validation throughput gate.
5. Formal gate verification, followed by a fresh formal run. The failed prior
   formal run has no resumable epoch checkpoint and must be archived before the
   fresh launch.

## Failure handling and observability

- Dataset errors will include the filename and observed label IDs.
- Training logs will count query modes per epoch:
  `foreground_positive`, `background_positive`, and `foreground_absent`.
- Formal evaluation logs remain seven-prompt metrics and will not mix training
  query-mode counts into semantic scores.
- Resume must reproduce the same query mode for every `(filename, epoch)` pair.

## Expected effect and risk

The change removes the crash without discarding valid images and adds explicit
negative evidence for hallucination control. The main risk is that only a small
number of pure-Background images may provide weak or unbalanced Background
supervision. Alternation and deterministic absent-class cycling limit that risk
while leaving every ordinary foreground sample and the entire formal evaluation
definition unchanged.
