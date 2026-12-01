from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def sha(path: Path) -> str:
    if not path.is_file():
        return "not available"
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def status_from_report(path: Path) -> str:
    if not path.is_file():
        return "NOT RUN"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("- Status:"):
            return line.split(":", 1)[1].strip()
    return "UNKNOWN"


def main() -> None:
    config = load_json(ROOT / "run_config.json")
    environment = load_json(ROOT / "environment_report.json")
    best = ROOT / "checkpoints" / "formal_v1" / "best.pt"
    last = ROOT / "checkpoints" / "formal_v1" / "last.pt"
    source_status = subprocess.run(
        ["git", "-C", str(ROOT / "Sa2VA"), "diff", "--stat"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    items = [
        ("Experiment", config.get("experiment")),
        ("Official model", config.get("model_id")),
        ("Model revision", config.get("model_revision")),
        ("Official source commit", config.get("sa2va_commit")),
        ("Python / PyTorch", f"{environment.get('python')} / {environment.get('pytorch')}"),
        ("GPU / peak VRAM", f"{environment.get('gpu')} / {environment.get('peak_vram_bytes')}"),
        ("Trainable parameters", "pending GPU model-construction gate"),
        ("Qwen frozen parts", "language base and visual encoder"),
        ("LoRA target modules", "all Qwen language-model Linear modules; resolved list pending GPU gate"),
        ("SAM3 trainable parts", "sam_mask_decoder only"),
        ("Ignore handling", "valid_masks preserved by collate; sampled BCE/Dice weights are exactly zero"),
        ("Background handling", "valid negative in training; residual semantic ID 1 in fusion"),
        ("Prompt sampling", "100% positive in V1; absent queries validation-only"),
        ("Zero-shot mIoU", f"{status_from_report(ROOT / 'zero_shot' / 'report.md')} (diagnostic only)"),
        ("Zero-shot per-class IoU", "pending GPU gate"),
        ("Zero-shot hallucination", "pending GPU gate"),
        ("Tiny-overfit", status_from_report(ROOT / "tiny_overfit" / "report.md")),
        ("Formal best mIoU", "not run"),
        ("Formal per-class IoU", "not run"),
        ("Formal hallucination", "not run"),
        ("Best epoch", "not run"),
        ("Full training time", "not run"),
        ("Fold0 validation time", status_from_report(ROOT / "reports" / "validation_throughput.md")),
        ("Best checkpoint", f"{best} | SHA-256 {sha(best)}"),
        ("Last checkpoint", f"{last} | SHA-256 {sha(last)}"),
        ("Official source modified", "yes, tracked by patches/sa2va_valid_mask.patch"),
        ("Modified source reason", source_status or "no live diff; apply tracked patch"),
        ("Protected trees", "no writes performed; split SHA pinned and reverified in project contract"),
    ]
    lines = ["# Sa2VA Baseline V1 Final Summary", ""]
    lines.extend(f"{index}. **{name}:** {value}" for index, (name, value) in enumerate(items, 1))
    lines.extend(
        [
            "",
            "## Commands after GPU and disk gates are cleared",
            "",
            "```bash",
            "cd /root/autodl-tmp/aic/code2/sa2va_qwen3vl4b_sam3_v1",
            "source env.sh",
            "python scripts/prepare_pretrained.py",
            "python scripts/run_zero_shot.py --count 32 --seed 42 --all-prompts",
            "python scripts/check_loss_and_gradients.py --config configs/sa2va_aic_v1.py",
            "python scripts/run_tiny_overfit.py --images 64 --epochs 3",
            "python scripts/measure_validation_throughput.py --images 64 --all-prompts",
            "bash scripts/run_formal.sh",
            "```",
        ]
    )
    output = ROOT / "reports" / "FINAL_SUMMARY.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
