"""Inspect real SAM3 vision targets and verify pre-training LoRA equivalence."""
import json
import os
from pathlib import Path

import torch
from sam3.model_builder import build_sam3_image_model
from sam3_lora_v1.constants import ALPHA, DROPOUT, RANK, TARGET_LAST_BLOCKS
from sam3_lora_v1.lora import discover_attention_targets, get_vision_blocks, inject_lora

ROOT = Path('/root/autodl-tmp/aic')
OUT = ROOT / 'code2/lora_v1/outputs/sam3_lora_v1/preflight'
CKPT = ROOT / 'code2/models/sam3_justin331_main/sam3.pt'

def main():
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    OUT.mkdir(parents=True, exist_ok=True)
    model = build_sam3_image_model(checkpoint_path=str(CKPT), load_from_HF=False, device='cpu', eval_mode=False, enable_segmentation=True, enable_inst_interactivity=False, compile=False)
    blocks = get_vision_blocks(model)
    targets = discover_attention_targets(model, TARGET_LAST_BLOCKS)
    lines = [f'vision_blocks={len(blocks)}', f'target_blocks={list(range(len(blocks)-TARGET_LAST_BLOCKS, len(blocks)))}', '']
    for target in targets:
        lines.append(f'block={target.block_index} module={target.module_name} in={target.in_features} out={target.out_features}')
    (OUT / 'model_module_map.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    first = targets[0]; block = blocks[first.block_index]; parent = block
    for part in first.module_name.split('.')[:-1]: parent = getattr(parent, part)
    base = getattr(parent, first.module_name.split('.')[-1]); x = torch.randn(2, 3, base.in_features)
    before = base(x).detach(); injected = inject_lora(model, RANK, ALPHA, DROPOUT, TARGET_LAST_BLOCKS)
    parent = blocks[first.block_index]
    for part in first.module_name.split('.')[:-1]: parent = getattr(parent, part)
    after = getattr(parent, first.module_name.split('.')[-1])(x).detach(); diff = (before-after).abs()
    target_rows = [target.__dict__ for target in injected]
    (OUT / 'lora_targets.txt').write_text('\n'.join(f"{row['block_index']} {row['module_name']} {row['in_features']}->{row['out_features']}" for row in target_rows)+'\n', encoding='utf-8')
    report = {'num_blocks': len(blocks), 'target_blocks': list(range(len(blocks)-TARGET_LAST_BLOCKS, len(blocks))), 'target_count': len(injected), 'rank': RANK, 'alpha': ALPHA, 'dropout': DROPOUT, 'equivalence_max_abs': float(diff.max()), 'equivalence_mean_abs': float(diff.mean())}
    if report['target_count'] == 0 or report['equivalence_max_abs'] > 1e-6: raise RuntimeError(json.dumps(report))
    (OUT / 'lora_injection_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))
if __name__ == '__main__': main()
