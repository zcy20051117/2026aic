"""Build an isolated runtime from the verified archive; preserve original files."""
from pathlib import Path
import shutil
import ast

ROOT = Path(__file__).resolve().parent
runtime = ROOT / 'runtime'
runtime.mkdir(exist_ok=True)
for path in (ROOT/'package/code').glob('*.py'):
    shutil.copy2(path, runtime/path.name)

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected one replacement, found {text.count(old)}: {old[:90]}')
    return text.replace(old, new, 1)

p = runtime/'aic_semantic_dataset.py'
s = p.read_text(encoding='utf-8')
s = replace_once(s, 'quality_manifest: Path | None = None,\n', 'quality_manifest: Path | None = None,\n        image_dir: Path | None = None,\n')
s = replace_once(s, '        self.dataset_root = dataset_root\n', '        self.dataset_root = dataset_root\n        self.image_dir = Path(image_dir) if image_dir is not None else dataset_root / "train" / "images"\n')
s = replace_once(s, '        image_dir = dataset_root / "train" / "images"\n', '        image_dir = self.image_dir\n')
s = replace_once(s, '        image_path = self.dataset_root / "train" / "images" / name\n', '        image_path = self.image_dir / name\n')
extra = '''
class AICCombinedDataset(torch.utils.data.ConcatDataset):
    """Combine original and processed labeled images without changing loss semantics."""
    def __init__(self, original, added):
        super().__init__([original, added])
        self.source_counts = {"aic": len(original), "trainadd": len(added)}

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        if index >= len(self.datasets[0]):
            return replace(sample, source="trainadd", name="trainadd:" + sample.name)
        return sample

    def rare_sample_weights(self):
        parts = []
        for dataset in self.datasets:
            weights = dataset.rare_sample_weights().to(torch.float64)
            parts.append(weights / weights.sum() * (len(dataset) / len(self)))
        return torch.cat(parts)


'''
s = replace_once(s, 'class AICPseudoLabelDataset(', extra+'class AICPseudoLabelDataset(')
p.write_text(s, encoding='utf-8', newline='\n')

p = runtime/'train_sam31_aic.py'
s = p.read_text(encoding='utf-8')
s = replace_once(s, 'PROJECT_ROOT = Path(__file__).resolve().parents[2]', 'PROJECT_ROOT = Path(__file__).resolve().parents[1]')
s = replace_once(s, 'SAM3_SOURCE = PROJECT_ROOT / "third_party" / "sam3-main"', 'SAM3_SOURCE = PROJECT_ROOT / "sam3-main"')
s = replace_once(s, '    AICSemanticDataset,\n', '    AICSemanticDataset,\n    AICCombinedDataset,\n')
s = replace_once(s, '    parser.add_argument("--grad-accum", type=int, default=4)', '''    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--val-batch-size", type=int, default=1)
    parser.add_argument("--trainadd-image-dir", type=Path, default=None)
    parser.add_argument("--trainadd-split", type=Path, default=None)
    parser.add_argument("--profile-run", action="store_true", help="Run real updates and validation without saving checkpoints")''')
s = replace_once(s, '    train_dataset = primary_train_dataset\n', '''    if (args.trainadd_image_dir is None) != (args.trainadd_split is None):
        raise ValueError("Both --trainadd-image-dir and --trainadd-split are required")
    if args.trainadd_image_dir is not None:
        if args.primary_source != "aic" or args.supplement_source != "none":
            raise ValueError("This trainadd entry point requires labeled AIC training without supplementation")
        # Validate full lists even during small profiling runs.
        from aic_semantic_dataset import read_split
        original_names = set(read_split(args.train_split))
        validation_names = set(read_split(args.val_split))
        added_names = set(read_split(args.trainadd_split))
        if original_names & validation_names or added_names & validation_names:
            raise ValueError("Training/validation names overlap")
        if not added_names <= original_names:
            raise ValueError("Trainadd names must be inside the selected training split")
        added_dataset = AICSemanticDataset(
            dataset_root=args.dataset_root, split_file=args.trainadd_split,
            prompts=prompts, training=True, max_images=args.max_images,
            augment=not args.no_augment, augmentation_profile=args.augmentation_profile,
            rare_aware_crop=args.rare_aware_crop, image_dir=args.trainadd_image_dir,
        )
        primary_train_dataset = AICCombinedDataset(primary_train_dataset, added_dataset)
    train_dataset = primary_train_dataset
''')
s = replace_once(s, '        val_view,\n        batch_size=args.batch_size,', '        val_view,\n        batch_size=args.val_batch_size,')
s = replace_once(s, '    path.parent.mkdir(parents=True, exist_ok=True)\n', '    if getattr(args, "profile_run", False):\n        return\n    path.parent.mkdir(parents=True, exist_ok=True)\n')
s = replace_once(s, '    start_time = time.time()\n', '    if device.type == "cuda":\n        torch.cuda.reset_peak_memory_stats(device)\n        torch.cuda.synchronize(device)\n    start_time = time.time()\n')
# Add real CUDA peak memory statistics to every training log record.
s = replace_once(s, '                    "elapsed_sec": time.time() - start_time,', '''                    "elapsed_sec": time.time() - start_time,
                    "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0,
                    "cuda_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else 0,''')
p.write_text(s, encoding='utf-8', newline='\n')

p = runtime/'infer_sam31_aic_test.py'
s = p.read_text(encoding='utf-8')
s = replace_once(s, 'PROJECT_ROOT = Path(__file__).resolve().parents[2]', 'PROJECT_ROOT = Path(__file__).resolve().parents[1]')
s = s.replace('PROJECT_ROOT / "third_party" / "sam3-main"', 'PROJECT_ROOT / "sam3-main"')
p.write_text(s, encoding='utf-8', newline='\n')
for path in runtime.glob('*.py'):
    ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
print(f'Prepared and syntax-checked {len(list(runtime.glob("*.py")))} runtime modules')
