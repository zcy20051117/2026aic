"""CPU equivalence check against the archived, original project architecture.

Uses randomly initialized parameters and one synthetic 64x64 input. It does not
load trained weights, connect to a server, or process the user's dataset.
"""
import gc
import importlib
import json
import sys
import tarfile
import tempfile
import types
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(4)
config = yaml.safe_load((ROOT / 'memorization_extension.yaml').read_text())
with tempfile.TemporaryDirectory(prefix='aic_readable_verify_') as temporary:
    folder = Path(temporary)
    with tarfile.open(ROOT / 'memorization_code_and_config.tar.gz') as archive:
        for item in archive.getmembers():
            name = item.name.removeprefix('./')
            if name.endswith('.py') and name.startswith(('aic_dual_m2f/', 'vendor/dinov3-main/dinov3/')):
                destination = (folder / name).resolve()
                if not destination.is_relative_to(folder.resolve()):
                    raise ValueError('Unexpected archive path')
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.extractfile(item).read())
    sys.path.insert(0, str(folder))
    sys.path.insert(0, str(folder / 'vendor/dinov3-main'))
    # Upstream package initializers import unrelated training/evaluation tools.
    # Give the original source files their package paths without those re-exports.
    for package in [
        'dinov3.eval', 'dinov3.eval.segmentation', 'dinov3.eval.segmentation.models',
        'dinov3.eval.segmentation.models.backbone',
        'dinov3.eval.segmentation.models.heads',
        'dinov3.eval.segmentation.models.utils',
    ]:
        namespace = types.ModuleType(package)
        namespace.__path__ = [str(folder / 'vendor/dinov3-main' / package.replace('.', '/'))]
        sys.modules[package] = namespace
    from dinov3.hub.backbones import dinov3_vitl16
    import aic_dual_m2f.models.backbone as original_backbone
    from aic_dual_m2f.runtime import build_model
    from aic_dual_m2f.models.postprocess import semantic_scores as reference_scores
    original_backbone.load_frozen_dinov3_vitl16 = lambda _: dinov3_vitl16(pretrained=False)
    print('Building original full ViT-L/16 architecture on CPU...', flush=True)
    torch.manual_seed(42)
    original = build_model(config).eval().requires_grad_(False)
    for module in original.modules():
        if module.__class__.__name__ == 'RopePositionEmbedding':
            module.shift_coords = module.jitter_coords = module.rescale_coords = None
    inputs = torch.rand(1, 3, 64, 64)
    with torch.inference_mode():
        expected = original(inputs)
    state = original.state_dict()
    del original
    gc.collect()
    # Remove original module search paths before importing the single-file version.
    sys.path.remove(str(folder))
    sys.path.remove(str(folder / 'vendor/dinov3-main'))
    import inference_single_file as standalone
    print('Building standalone full architecture; checking strict state restore...', flush=True)
    model = standalone.build_inference_model(config)
    model.load_state_dict(state, strict=True)
    state_count = len(state)
    del state
    gc.collect()
    with torch.inference_mode():
        actual = model(inputs)
        scores_a = reference_scores(expected['pred_logits'], expected['pred_masks'], output_size=(64, 64), query_chunk=20)
        scores_b = standalone.semantic_scores(actual['pred_logits'], actual['pred_masks'], output_size=(64, 64), query_chunk=20)
    errors = {}
    for key in ['pred_logits', 'pred_masks']:
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-5, atol=1e-6)
        errors[key] = (actual[key] - expected[key]).abs().max().item()
    torch.testing.assert_close(scores_a, scores_b, rtol=1e-5, atol=1e-6)
    assert torch.equal(scores_a.argmax(1), scores_b.argmax(1))
    result = {'test': 'full_architecture_CPU_equivalence_random_weights', 'input_shape': list(inputs.shape), 'strict_state_tensors': state_count, 'max_abs_error': errors, 'masks_identical': True, 'trained_checkpoint_verified': False}
    (ROOT / 'inference_readable_verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)
