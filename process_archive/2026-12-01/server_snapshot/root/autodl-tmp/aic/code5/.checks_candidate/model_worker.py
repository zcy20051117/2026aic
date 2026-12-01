"""Persistent model process; JSON stdin/stdout, diagnostics on stderr."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from fusion_common import check_probability, encode_mask, fuse_probabilities, official_mask, sha256


def audit_normalization(raw, native, probability):
    """Log exact/near numerical ties; retain native argmax for model metrics."""
    normalized = official_mask(probability)
    ys, xs = np.nonzero(normalized != native)
    if not len(ys):
        return {'endpoint_mismatch_pixels': 0, 'rounding_tie_examples': []}
    a, b = native[ys, xs].astype(int) - 1, normalized[ys, xs].astype(int) - 1
    gaps = np.abs(probability[a, ys, xs] - probability[b, ys, xs])
    if float(gaps.max()) > 1e-5:
        raise ValueError('Normalization materially changed class ordering (probability gap > 1e-5)')
    warnings.warn(f'Normalization changed {len(ys)} argmax pixels only at numerical ties '
                  f'(max probability gap {float(gaps.max()):.3g}); original model labels retained.',
                  RuntimeWarning, stacklevel=2)
    examples=[]
    for y,x,c1,c2 in zip(ys[:8],xs[:8],a[:8],b[:8]):
        examples.append({'y':int(y),'x':int(x),'native_class':int(c1+1),
                         'normalized_class':int(c2+1),'native_score':float(raw[c1,y,x].item()),
                         'other_score':float(raw[c2,y,x].item()),
                         'tied_probability':float(probability[c1,y,x]),
                         'probability_gap':float(abs(probability[c1,y,x]-probability[c2,y,x]))})
    return {'endpoint_mismatch_pixels':int(len(ys)),'rounding_tie_examples':examples}


class Worker:
    def __init__(self, role, cfg, scratch, offload):
        self.role, self.cfg, self.scratch, self.offload = role, cfg, Path(scratch), offload
        torch.set_num_threads(4)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('A BF16 CUDA GPU is required')
        if torch.cuda.device_count() != 1:
            raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
        torch.cuda.set_device(0)
        if role == 'sam':
            self.load_sam()
        else:
            self.load_dino()
        self.model.eval().requires_grad_(False)
        if offload:
            self.model.cpu()
        torch.cuda.empty_cache()

    def load_sam(self):
        cfg = self.cfg
        root = Path(cfg['sam_project'])
        sys.path[:0] = [str(root / 'aic_e17_model_and_training_code/code'), str(root / 'sam3-main')]
        from infer_sam31_aic_test import AICUnlabeledDataset, aic_collate
        from train_sam31_aic import AICSupervisedModel, load_model_checkpoint, load_prompts, move_batch
        from sam3.model_builder import build_sam3_image_model
        torch.set_float32_matmul_precision('high')  # Same as original SAM inference.
        for name in ['sam_base', 'sam_adapter']:
            if sha256(cfg[name]) != cfg[name + '_sha256']:
                raise ValueError(f'Unexpected {name} checkpoint')
        checkpoint = torch.load(cfg['sam_adapter'], map_location='cpu', weights_only=False)
        if checkpoint.get('format') != 'aic_sam31_trainable_state_v2':
            raise ValueError('Wrong SAM adapter format')
        self.epoch = int(checkpoint['epoch'])
        options = {key: bool(checkpoint['args'].get(key, False)) for key in
                   ['use_fpn_context', 'use_deep_fpn_refiner', 'use_direct_semantic_head', 'use_highres_refiner']}
        base = build_sam3_image_model(device='cuda:0', eval_mode=True,
            checkpoint_path=cfg['sam_base'], load_from_HF=False,
            enable_segmentation=True, enable_inst_interactivity=False, compile=False)
        self.model = AICSupervisedModel(base, **options).cuda()
        expected = self.model.state_dict()
        state = checkpoint['model']
        if set(state) != set(checkpoint['state_names']):
            raise ValueError('SAM saved state_names mismatch')
        for key, value in state.items():
            if key not in expected or value.shape != expected[key].shape:
                raise ValueError(f'SAM tensor mismatch: {key}')
        if not {'output_bias', 'calibration_head.background_bias'} <= set(state):
            raise ValueError('SAM closed-set head missing')
        del checkpoint, state, expected
        load_model_checkpoint(self.model, Path(cfg['sam_adapter']))
        self.dataset_class, self.collate, self.move_batch = AICUnlabeledDataset, aic_collate, move_batch
        self.prompts = load_prompts(Path(cfg['sam_prompts']))
        if set(self.prompts) != set(range(2, 9)):
            raise ValueError('Expected fixed SAM prompts for official classes 2..8')

    def load_dino(self):
        root = Path(self.cfg['dino_project'])
        sys.path[:0] = [str(root), str(root / 'vendor/dinov3-main'), str(root / 'vendor/yolo_runtime')]
        from aic_dual_m2f.config import load_config
        from aic_dual_m2f.runtime import build_model
        from aic_dual_m2f.engine.checkpoint import load_downstream, frozen_weight_keys
        from aic_dual_m2f.models.postprocess import semantic_scores
        cfg = load_config(self.cfg['dino_config'])
        checkpoint = torch.load(self.cfg['dino_checkpoint'], map_location='cpu', weights_only=False)
        if checkpoint.get('format') != 'aic_dual_m2f_v1':
            raise ValueError('Wrong DINO checkpoint format')
        if checkpoint['epoch'] != self.cfg['dino_epoch'] or checkpoint['epoch'] != 25:
            raise ValueError('This run requires original DINO epoch 25')
        if checkpoint['config']['model'] != cfg['model'] or cfg['model']['encoder'] != 'dino':
            raise ValueError('DINO model configuration mismatch')
        for key in frozen_weight_keys(cfg):
            if sha256(cfg['model'][key]) != checkpoint['signature']['file_sha256'][key]:
                raise ValueError('Frozen DINO checkpoint hash changed')
        self.model = build_model(cfg).cuda()
        load_downstream(self.model, checkpoint['downstream'])
        self.epoch = int(checkpoint['epoch'])
        self.dino_cfg, self.semantic_scores = cfg, semantic_scores

    @torch.inference_mode()
    def predict(self, message):
        started = time.monotonic()
        path = Path(message['image'])
        if sha256(path) != message['image_sha256']:
            raise ValueError(f'Image changed after manifest creation: {path}')
        if self.offload:
            self.model.cuda()
        torch.cuda.reset_peak_memory_stats()
        if self.role == 'sam':
            sample = self.dataset_class([path], self.prompts)[0]
            batch = self.move_batch(self.collate([sample]), torch.device('cuda:0'))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits, _, _ = self.model(batch)
            logits = F.interpolate(logits.float(), size=(1024, 1024), mode='bilinear', align_corners=False)
            if logits.shape != (1, 8, 1024, 1024) or not torch.isfinite(logits).all():
                raise ValueError('Invalid SAM logits')
            native = (logits.argmax(1)[0] + 1).byte().cpu().numpy()
            probability = logits.softmax(1)[0].cpu().numpy()
            check_probability(probability)
            audit = audit_normalization(logits[0], native, probability)
            temporary = self.scratch / 'sam_probability.npy.tmp'
            with temporary.open('wb') as f:
                np.save(f, probability, allow_pickle=False)
            os.replace(temporary, self.scratch / 'sam_probability.npy')
            temporary_native = self.scratch / 'sam_native.npy.tmp'
            with temporary_native.open('wb') as f:
                np.save(f, native, allow_pickle=False)
            os.replace(temporary_native, self.scratch / 'sam_native.npy')
            result = {'native_mask_sha256': hashlib.sha256(native.tobytes()).hexdigest(),
                      **audit, 'probability_bytes': int(probability.nbytes)}
            del sample, batch, logits, probability
        else:
            with Image.open(path) as im:
                rgb = np.array(im.convert('RGB'))
            if rgb.shape != (1024, 1024, 3):
                raise ValueError('Expected 1024x1024 RGB')
            image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255.
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.dino_cfg['training']['bf16']):
                out = self.model(image)
            scores = self.semantic_scores(out['pred_logits'], out['pred_masks'],
                output_size=(1024, 1024), query_chunk=self.dino_cfg['validation']['query_chunk'])
            if not torch.isfinite(scores).all() or (scores < 0).any():
                raise ValueError('Invalid DINO semantic scores')
            native = (scores.argmax(1)[0] + 1).byte().cpu().numpy()
            total = scores.sum(1, keepdim=True)
            probability = torch.where(total > 0, scores / total.clamp_min(1e-30),
                                      torch.full_like(scores, 1. / 8))[0].cpu().numpy()
            audit = audit_normalization(scores[0], native, probability)
            sam = np.load(self.scratch / 'sam_probability.npy', allow_pickle=False)
            sam_native = np.load(self.scratch / 'sam_native.npy', allow_pickle=False)
            if hashlib.sha256(sam_native.tobytes()).hexdigest() != message['sam_mask_sha256']:
                raise ValueError('SAM probability/image correspondence mismatch')
            fused = fuse_probabilities(sam, probability, self.cfg['sam_weight'])
            mask = official_mask(fused)
            payload = encode_mask(mask)
            (self.scratch / 'fused.png').write_bytes(payload)
            result = {'native_mask_sha256': hashlib.sha256(native.tobytes()).hexdigest(),
                      **audit,
                      'fused_mask_sha256': hashlib.sha256(mask.tobytes()).hexdigest(),
                      'sam_dino_disagreement_pixels': int(np.count_nonzero(sam_native != native)),
                      'class_pixel_counts': np.bincount(mask.ravel(), minlength=9)[1:].tolist()}
            del rgb, image, out, scores, total, probability, sam, fused, mask
        torch.cuda.synchronize()
        result.update({'image': path.name, 'seconds': time.monotonic() - started,
                       'peak_allocated_gib': torch.cuda.max_memory_allocated() / 1024**3,
                       'peak_reserved_gib': torch.cuda.max_memory_reserved() / 1024**3})
        # Release cached activation buffers before the other process runs.
        if self.offload:
            self.model.cpu()
        torch.cuda.empty_cache()
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', choices=['sam', 'dino'], required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--scratch', required=True)
    parser.add_argument('--offload-idle', action='store_true')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    with contextlib.redirect_stdout(sys.stderr):
        worker = Worker(args.role, config, args.scratch, args.offload_idle)
    print(json.dumps({'ok': True, 'ready': args.role, 'epoch': worker.epoch}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request.get('op') == 'quit':
            break
        try:
            with contextlib.redirect_stdout(sys.stderr):
                result = worker.predict(request)
            print(json.dumps({'ok': True, **result}), flush=True)
        except Exception as exc:
            import traceback
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({'ok': False, 'error': str(exc)}), flush=True)
            raise SystemExit(1)


if __name__ == '__main__':
    main()
