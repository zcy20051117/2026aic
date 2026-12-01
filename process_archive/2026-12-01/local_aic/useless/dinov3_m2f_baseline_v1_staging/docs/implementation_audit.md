# Implementation Audit

## Exact source basis

The server copy `/root/autodl-tmp/aic/code3/models/dinov3-main` has no `.git` metadata. Its required files exactly match the local readable mirror by SHA-256. The following hashes identify the concrete implementation basis:

- `README.md`: `da4e6e2fa1f2580be9a782338dc108ae68f98b6c9d10636583f97d8a340e664d`
- `segmentation/run.py`: `27b2226c24f812faa809049ff62a8bd9e6a44f75d51efe819a431c52d9a9673b`
- `segmentation/models/__init__.py`: `3f27793f35fd2ea8009b6eb1c48e4fa3dfa50dcf97496bba74ed6e425b5f8889`
- `backbone/dinov3_adapter.py`: `20922fc0b3e7526920525d25dd7207119e7e6aee6626668f747458e9a91bf827`
- `heads/mask2former_head.py`: `b7b177f9dc1d77cf98404f60d50d288a76f8eec06ac54eceb0a99392ac8c5733`
- `heads/pixel_decoder.py`: `ecea2f7b5b0ef0078ff80fda8a1cdf0a149df744680f2301d715c4ab141f96f9`
- `heads/mask2former_transformer_decoder.py`: `c1637e3c873f823f7c2c534b77e7b7b841f0847bb0aa6eed42c04c0f2e71c7dd`
- `utils/ms_deform_attn.py`: `54be948b54bce71f881ba1347e1eeb4143f626dab1a921f134d8cd7b9792d465`

## Findings that require project-local compatibility code

1. The official segmentation runner only wires supervised training for its supported linear path; presence of M2F inference modules does not provide the AIC matcher/criterion/training engine.
2. The stock head defaults to hidden dimension 2048, 16 heads, FFN 4096, and fixed feature metadata. Baseline v1 requires 256 dimensions, 8 heads, pixel FFN 1024, transformer FFN 2048, and true strides 4/8/16/32.
3. The stock pixel decoder hard-codes three transformer feature levels while accepting four names, drops one via `[::-1][:-1]`, and contains an iteration bug over `self.in_features[0]`. It cannot be used unchanged for training.
4. The official deformable-attention forward calls a PyTorch mathematical core but its custom backward raises unless the compiled CUDA extension is available. A project-local differentiable PyTorch path will be tested; CUDA extension use remains conditional on real backward verification.
5. The official adapter freezes its backbone parameters but does not by itself guarantee the backbone stays in eval after a parent `.train()`. The project wrapper must enforce mode, optimizer exclusion, and `torch.no_grad()`.
6. The HF processor config enables resize to 224 by default. Baseline v1 bypasses that resize and applies only RGB conversion, `1/255` rescaling, and ImageNet normalization to the original `1024x1024` tensor.

All compatibility work remains inside `baseline_v1`; the official repository, model files, datasets, splits, and other experiments remain unmodified.
