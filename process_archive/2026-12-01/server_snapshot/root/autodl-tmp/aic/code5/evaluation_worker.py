"""Reuse the original model loaders; evaluate all three outputs in one pass."""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

from model_worker import Worker, audit_normalization
from fusion_common import fuse_probabilities, official_mask, sha256
from evaluation_metrics import complementarity, confusion


class EvaluationWorker(Worker):
    @torch.inference_mode()
    def predict(self, message):
        if self.role == 'sam':
            return super().predict(message)
        started = time.monotonic()
        path, label_path = Path(message['image']), Path(message['label'])
        if sha256(path) != message['image_sha256'] or sha256(label_path) != message['label_sha256']:
            raise ValueError('Image or label changed')
        if self.offload:self.model.cuda()
        with Image.open(path) as im:rgb = np.array(im.convert('RGB'))
        with Image.open(label_path) as im:target = np.array(im)
        if rgb.shape != (1024, 1024, 3) or target.shape != (1024, 1024):
            raise ValueError('Expected 1024x1024 image and labels')
        image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255.
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.dino_cfg['training']['bf16']):
            out = self.model(image)
        scores = self.semantic_scores(out['pred_logits'], out['pred_masks'],
            output_size=(1024, 1024), query_chunk=self.dino_cfg['validation']['query_chunk'])
        if not torch.isfinite(scores).all() or (scores < 0).any():
            raise ValueError('Invalid DINO scores')
        dino_mask = (scores.argmax(1)[0] + 1).byte().cpu().numpy()
        total = scores.sum(1, keepdim=True)
        dino_prob = torch.where(total > 0, scores / total.clamp_min(1e-30),
                               torch.full_like(scores, 1./8))[0].cpu().numpy()
        sam_prob = np.load(self.scratch / 'sam_probability.npy', allow_pickle=False)
        sam_mask = np.load(self.scratch / 'sam_native.npy', allow_pickle=False)
        if hashlib.sha256(sam_mask.tobytes()).hexdigest() != message['sam_mask_sha256']:
            raise ValueError('SAM result belongs to a different image')
        fused_mask = official_mask(fuse_probabilities(sam_prob, dino_prob, .6))
        audit = audit_normalization(scores[0], dino_mask, dino_prob)
        result = {'image': path.name,
                  'matrices': {name: confusion(target, pred).tolist() for name, pred in
                               [('sam', sam_mask), ('dino', dino_mask), ('fusion', fused_mask)]},
                  'complementarity': complementarity(target, sam_mask, dino_mask, fused_mask),
                  'dino_endpoint_mismatch_pixels': audit['endpoint_mismatch_pixels'],
                  'dino_rounding_tie_examples': audit['rounding_tie_examples'],
                  'seconds': time.monotonic() - started}
        del image, out, scores, total
        if self.offload:self.model.cpu()
        torch.cuda.empty_cache()
        return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--role',choices=['sam','dino'],required=True)
    p.add_argument('--config',required=True);p.add_argument('--scratch',required=True)
    p.add_argument('--offload-idle',action='store_true')
    args=p.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        worker=EvaluationWorker(args.role,json.loads(Path(args.config).read_text()),args.scratch,args.offload_idle)
    print(json.dumps({'ok':True,'ready':args.role,'epoch':worker.epoch}),flush=True)
    for line in sys.stdin:
        request=json.loads(line)
        if request.get('op')=='quit':break
        try:
            with contextlib.redirect_stdout(sys.stderr):result=worker.predict(request)
            print(json.dumps({'ok':True,**result}),flush=True)
        except Exception as exc:
            import traceback
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({'ok':False,'error':str(exc)}),flush=True)
            raise SystemExit(1)


if __name__=='__main__':main()
