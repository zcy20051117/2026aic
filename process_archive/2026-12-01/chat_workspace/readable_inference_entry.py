# ============================================================================
# 推理入口：参数、模型恢复、图像读取和 PNG 输出
# ============================================================================

def build_inference_model(config):
    """Reconstruct the DINO-only architecture; full weights are loaded separately."""
    model_config = config['model']
    if model_config.get('encoder') != 'dino':
        raise ValueError('Expected model.encoder=dino in this experiment checkpoint')
    # Match the original ViT-L/16 architecture. No download or pretrained file read.
    source_weights = str(model_config.get('dino_weights', ''))
    variant = Weights.SAT493M if 'eadcf0ff' in source_weights else Weights.LVD1689M
    backbone = dinov3_vitl16(pretrained=False, weights=variant)
    adapter = TrainableDINOv3Adapter(
        backbone,
        interaction_indexes=model_config['interaction_indexes'],
        pretrain_size=model_config['adapter_pretrain_size'],
        conv_inplane=model_config['adapter_conv_inplane'],
        deform_num_heads=model_config['adapter_deform_heads'],
        drop_path_rate=model_config['adapter_drop_path'],
        block_fusion_groups=model_config.get('block_fusion_groups'),
        with_cp=False,
        convert_sync_batchnorm=True,
    )
    decoder_keys = [
        'num_classes', 'hidden_dim', 'mask_dim', 'conv_dim',
        'pixel_decoder_encoder_layers', 'pixel_decoder_attention_heads',
        'pixel_decoder_ffn_dim', 'transformer_decoder_layers',
        'transformer_decoder_attention_heads', 'transformer_decoder_ffn_dim',
        'num_queries', 'dropout', 'common_stride',
    ]
    decoder = TrainableMask2FormerHead(
        input_channels=model_config['fusion_channels'],
        **{key: model_config[key] for key in decoder_keys},
    )
    model = SingleEncoderMask2Former(
        adapter, decoder, channels=model_config['fusion_channels'], fft=model_config.get('fft')
    )
    # Match common.build: all stochastic regularization was disabled in this run.
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.p = 0.0
        if isinstance(module, nn.MultiheadAttention):
            module.dropout = 0.0
        for attribute in ('drop_prob', 'sample_drop_ratio'):
            if hasattr(module, attribute):
                setattr(module, attribute, 0.0)
        if isinstance(module, RopePositionEmbedding):
            module.shift_coords = None
            module.jitter_coords = None
            module.rescale_coords = None
    return model.eval().requires_grad_(False)


def parse_arguments():
    parser = argparse.ArgumentParser(description='DINO-only segmentation: readable single-file inference')
    parser.add_argument('--images', required=True, type=Path, help='Input image folder')
    parser.add_argument('--checkpoint', required=True, type=Path, help='Trusted full experiment best.pth')
    parser.add_argument('--output', required=True, type=Path, help='New output folder for PNG masks')
    parser.add_argument('--device', default='cuda', help='cuda, cuda:0, or cpu')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--precision', choices=['auto', 'fp32', 'fp16', 'bf16'], default='auto')
    parser.add_argument('--limit', type=int, default=None, help='Only infer this many images (e.g. 2 for a smoke check)')
    parser.add_argument('--query-chunk', type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_arguments()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError('batch-size and limit must be positive')
    files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.tif', '.tiff'} and p.is_file())
    if args.limit:
        files = files[:args.limit]
    if not files:
        raise ValueError('No input images found')
    if len({p.stem.casefold() for p in files}) != len(files):
        raise ValueError('Input filenames would produce duplicate PNG output names')
    if args.output.resolve() == args.images.resolve():
        raise ValueError('Output folder must differ from input folder')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Choose an empty output folder to preserve existing results')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; enable GPU or pass --device cpu')
    precision = args.precision
    if precision == 'auto':
        precision = 'bf16' if device.type == 'cuda' and torch.cuda.is_bf16_supported() else 'fp32'
    if device.type == 'cpu' and precision != 'fp32':
        raise ValueError('Use fp32 for CPU inference')
    torch.set_num_threads(4)
    started = time.perf_counter()
    # This checkpoint contains config and NumPy RNG state as well as tensors.
    # Only load a trusted experiment checkpoint with weights_only=False.
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if payload.get('format') != 'aic_memorization_full_v1':
        raise ValueError('Expected aic_memorization_full_v1 checkpoint with complete model state')
    config = payload['config']
    epoch = payload.get('epoch')
    query_chunk = args.query_chunk or config['evaluation']['query_chunk']
    if query_chunk < 1:
        raise ValueError('query-chunk must be positive')
    # Free optimizer buffers before allocating another full model.
    state = payload['model']
    del payload
    gc.collect()
    model = build_inference_model(config)
    model.load_state_dict(state, strict=True)
    del state
    gc.collect()
    model.to(device).eval()
    args.output.mkdir(parents=True, exist_ok=True)
    dtype = torch.bfloat16 if precision == 'bf16' else torch.float16
    with torch.inference_mode():
        for start in range(0, len(files), args.batch_size):
            batch_files = files[start:start + args.batch_size]
            images = []
            for path in batch_files:
                with Image.open(path) as image:
                    rgb = np.asarray(image.convert('RGB'), dtype=np.uint8).copy()
                if rgb.shape != (1024, 1024, 3):
                    raise ValueError(f'{path.name}: expected original 1024x1024 RGB image, got {rgb.shape}')
                images.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255))
            inputs = torch.stack(images).to(device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=precision != 'fp32'):
                result = model(inputs)
            scores = semantic_scores(result['pred_logits'], result['pred_masks'], output_size=(1024, 1024), query_chunk=query_chunk)
            masks = scores.argmax(1).cpu().numpy().astype(np.uint8) + 1
            for path, mask in zip(batch_files, masks):
                Image.fromarray(mask).save(args.output / (path.stem + '.png'))
            del result, scores, inputs
            print(f'Predicted {start + len(batch_files)}/{len(files)}', flush=True)
    report = {'checkpoint': str(args.checkpoint), 'epoch': epoch, 'count': len(files), 'seconds': time.perf_counter() - started, 'precision': precision, 'device': str(device), 'class_ids': list(range(1, 9))}
    # Keep the masks directory free of non-PNG files.
    report_path = args.output.parent / (args.output.name + '_report.json')
    if not report_path.exists():
        report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
