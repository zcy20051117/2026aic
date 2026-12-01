"""Offline environment verification; never downloads weights or starts training."""
import argparse
import importlib
import importlib.metadata as metadata
import json
from pathlib import Path
import sys
import time

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-smoke", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--report", type=Path, default=Path("logs/environment_check.json"))
    args = parser.parse_args()
    report = {"python": sys.version, "executable": sys.executable, "versions": {}}
    for package in ("torch", "torchvision", "triton", "numpy", "sam3", "timm", "einops", "hydra-core", "torchmetrics", "setuptools"):
        report["versions"][package] = metadata.version(package)
    for module in ("sam3.model_builder", "sam3.model.sam3_image_processor", "sam3.train.trainer", "sam3.train.loss.loss_fns", "cv2", "pycocotools.mask", "scipy", "skimage", "sklearn", "tensorboard"):
        importlib.import_module(module)
        print("Import OK:", module, flush=True)
    import numpy as np
    import torch
    import torchvision
    from PIL import Image
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    assert torch.cuda.is_available(), "No available CUDA GPU"
    report["gpu"] = torch.cuda.get_device_name(0)
    report["cuda"] = torch.version.cuda
    report["bf16"] = torch.cuda.is_bf16_supported()
    assert report["bf16"]
    torch.manual_seed(20261026)
    x = torch.randn(2, 4, 32, 32, device="cuda", requires_grad=True)
    boxes = torch.tensor([[0, 1, 1, 24, 24]], dtype=torch.float32, device="cuda")
    roi = torchvision.ops.roi_align(x, boxes, output_size=(8, 8))
    roi.square().mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = torch.randn(128, 128, device="cuda") @ torch.randn(128, 128, device="cuda")
    assert result.dtype == torch.bfloat16 and torch.isfinite(result).all()
    report["cuda_bf16_and_roi_backward"] = "passed"
    print("CUDA BF16 and torchvision ROIAlign backward: OK", flush=True)
    if args.model_smoke:
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        if args.checkpoint is not None and not args.checkpoint.is_file():
            raise FileNotFoundError(args.checkpoint)
        print("Building SAM image model; checkpoint:", args.checkpoint or "NONE (random weights; runtime test only)", flush=True)
        model = build_sam3_image_model(device="cuda", checkpoint_path=str(args.checkpoint) if args.checkpoint else None, load_from_HF=False, compile=False)
        if args.checkpoint is None:
            # Official TextTransformer leaves these torch.empty Parameters for
            # checkpoint loading. Initialize only the untrained test instance.
            from sam3.model.text_encoder_ve import TextTransformer
            for module in model.modules():
                if isinstance(module, TextTransformer):
                    torch.nn.init.normal_(module.positional_embedding, std=0.01)
                    if isinstance(module.text_projection, torch.nn.Parameter):
                        torch.nn.init.normal_(module.text_projection, std=module.width ** -0.5)
            report["synthetic_test_initialization"] = "TextTransformer positional_embedding and text_projection; no source edits"
        raw_shapes = {}
        original_forward = model.forward_grounding
        def checked_forward(*values, **kwargs):
            out = original_forward(*values, **kwargs)
            for key in ("pred_logits", "pred_masks", "pred_boxes"):
                tensor = out[key]
                assert tensor.numel() > 0 and torch.isfinite(tensor).all(), key
                raw_shapes[key] = list(tensor.shape)
            return out
        model.forward_grounding = checked_forward
        processor = Sam3Processor(model, confidence_threshold=1.0 if args.checkpoint is None else 0.5)
        input_image = Image.open(args.image).convert("RGB") if args.image else Image.fromarray(np.random.default_rng(42).integers(0, 256, (1024, 1024, 3), dtype=np.uint8))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(input_image)
            state = processor.set_text_prompt(prompt="vehicle", state=state)
        torch.cuda.synchronize()
        report["model_smoke"] = {
            "status": "passed", "pretrained_weights": args.checkpoint is not None,
            "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "raw_shapes": raw_shapes, "seconds": round(time.monotonic()-start, 2),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated()/1024**2, 2),
        }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
