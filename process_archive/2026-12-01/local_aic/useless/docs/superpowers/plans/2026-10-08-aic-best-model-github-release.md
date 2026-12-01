# AIC Best Model GitHub Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Publish the reproducible trainadd → V4 → V5 → V5 resume15 best-checkpoint pipeline to GitHub.

**Architecture:** Build D:\aic\2026aic as a new source-only repository. Retain V4 and V5 as behavior-preserving stage directories, copy only the three trainadd modules required by V4, and replace machine paths with documented variables.

**Tech Stack:** Python 3.12, PyTorch, YAML, pytest, Git, GitHub HTTPS.

## Global Constraints

- Never alter existing staging directories, datasets, weights, outputs, logs, or server files.
- Never commit data, weights, archives, logs, outputs, caches, backup files, credentials, SSH files, a real environment file, or machine paths.
- Exclude pseudo_agree_v6_staging and pseudo_full_mix_v7_staging.
- Inspect the exact staged list before each publish.

---

### Task 1: Initialize a safe standalone release repository

**Files:** Create D:\aic\2026aic\.gitignore, .env.example, LICENSE, requirements.txt, and tests\test_release_layout.py.

- [ ] Add a test that reads .gitignore and asserts rules for *.pth, ssh*.txt, .env, outputs/, logs/, and __pycache__/.
- [ ] Run python -m pytest -q tests/test_release_layout.py and confirm it fails before .gitignore exists.
- [ ] Add ignore rules for datasets, weights, outputs, logs, archives, cache, backup files, private keys, SSH files, and real environment files. Add only named placeholder variables AIC_DATA_ROOT, LOVEDA_ROOT, TRAINADD_ROOT, DINOV3_WEIGHTS, and AIC_OUTPUT_ROOT to .env.example.
- [ ] Add Apache-2.0 LICENSE and requirements.txt containing only runtime dependencies used by the copied implementation.
- [ ] Re-run the test and confirm PASS; commit with message chore: initialize safe release repository.

### Task 2: Copy the winning V4/V5 source-only pipeline

**Files:** Create v4_base from barren_clean_hard_v4_staging, v5_finetune from loveda_mix_v5_staging, data_prep\prepare_trainadd.py, data_prep\trainadd_data.py, data_prep\verify_trainadd.py, and focused tests.

- [ ] Extend the layout test to require V4 train.py and launch_formal.sh; V5 train.py, prepare_loveda_mix.py, prepare_resume15.py, and launch_resume15.sh; and data_prep\prepare_trainadd.py.
- [ ] Run that test and confirm it fails before the source copy.
- [ ] Copy V4/V5 source, configurations, scripts, docs, and tests while excluding cache, outputs, logs, generated manifests, pyc, backups, data, weights, and archives. Copy only the three named trainadd helpers and their focused tests from baseline.
- [ ] Re-run the layout test, then scan with rg for SSH filenames, private-key markers, password assignments, and token assignments; require PASS and no scan result.
- [ ] Commit with message feat: add v4 to v5 best-model training chain.

### Task 3: Make published configuration portable

**Files:** Modify V4 and V5 YAML configs plus env.sh; create scripts\check_environment.py and tests\test_portable_configs.py.

- [ ] Write a test that fails if any tracked YAML contains /root/autodl-tmp/ or D:\aic\.
- [ ] Replace external locations with AIC_DATA_ROOT, LOVEDA_ROOT, TRAINADD_ROOT, DINOV3_WEIGHTS, and AIC_OUTPUT_ROOT variable forms. Update env.sh to require each variable. Implement check_environment.py to expand variables, report all absent required paths, and make no filesystem change.
- [ ] Run the portability test and check_environment.py --help; require PASS and usage output.
- [ ] Commit with message feat: make v4 and v5 release configs portable.

### Task 4: Document reproducibility and checkpoint lineage

**Files:** Create README.md, docs\data-layout.md, docs\checkpoint-lineage.md, docs\reproduction.md, and tests\test_documentation_links.py.

- [ ] Write a failing test that extracts release-relative paths from the README and asserts each exists.
- [ ] Document excluded assets, dependency installation, preflight, public data layout, and exact stage order: trainadd preparation, V4, V5, resume15, prediction, evaluation, submission-format validation.
- [ ] Document lineage: DINOv3 pretraining → V4 best.pth → V5 → resume15 last.pth including model/optimizer/scheduler/RNG → final clean-validation-mIoU best.pth.
- [ ] Run documentation tests and require PASS; commit with message docs: describe v4 to v5 checkpoint reproduction.

### Task 5: Verify and publish

**Files:** Modify only a file proven incorrect by verification.

- [ ] Run python -m pytest -q tests and require PASS or explicitly reasoned GPU skips.
- [ ] Run Git tracked-file and content scans for forbidden extensions, SSH files, private keys, root server paths, and D:\aic\ paths; require no prohibited result.
- [ ] Run --help for check_environment.py, V5 prepare_resume15.py, and V5 prepare_loveda_mix.py; require each returns usage.
- [ ] Initialize Git, make main, stage all files, inspect git diff --cached --name-only, then commit as feat: publish reproducible AIC v4-v5 training pipeline.
- [ ] Add origin https://github.com/zcy20051117/2026aic.git and push main over HTTPS.
