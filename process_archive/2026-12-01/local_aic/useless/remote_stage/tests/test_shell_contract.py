from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_formal_launch_and_resume_scripts_are_disconnect_safe() -> None:
    launch = (ROOT / "scripts" / "run_formal.sh").read_text(encoding="utf-8")
    resume = (ROOT / "scripts" / "resume_formal.sh").read_text(encoding="utf-8")
    for source in (launch, resume):
        assert "source \"$PROJECT_ROOT/env.sh\"" in source
        assert 'cd "$PROJECT_ROOT"' in source
        assert "aic_sa2va_v1" in source
        assert "runs/formal_v1/train.log" in source
        assert "configs/formal_v1.json" in source
        assert "tmux new-session -d" in source
    assert "--archive-existing" in launch
    assert "scripts/verify_formal_gates.py" in launch
    assert "checkpoints/formal_v1/last.pt" in resume
    assert "--resume" in resume


def test_tiny_launcher_exposes_reviewed_size_and_epoch_overrides() -> None:
    source = (ROOT / "scripts" / "run_tiny_overfit.py").read_text(encoding="utf-8")
    assert 'parser.add_argument("--images", type=int, default=64)' in source
    assert 'parser.add_argument("--epochs", type=int, default=3)' in source
    assert 'ROOT / "tiny_overfit" / "gate.json"' in source
    assert "MIN_FREE_BYTES = 12 * 1024**3" in source
    assert "DISK_GATE_BLOCKED" in source


def test_formal_gate_verifier_binds_artifacts_to_current_contract() -> None:
    source = (ROOT / "scripts" / "verify_formal_gates.py").read_text(encoding="utf-8")
    assert 'tiny_gate["checkpoint_sha256"]' in source
    assert 'tiny_gate["checkpoint_metadata"]' in source
    assert 'throughput_gate["formal_metadata"]' in source
    assert 'throughput_gate["tiny_gate_sha256"]' in source
    assert "checkpoint_metadata(tiny_config)" in source
    assert "checkpoint_metadata(formal_config)" in source


def test_non_quantized_lora_path_does_not_run_kbit_preparation() -> None:
    source = (
        ROOT / "Sa2VA" / "projects" / "sa2va" / "models" / "mllm" / "qwen3vl.py"
    ).read_text(encoding="utf-8")
    assert "is_loaded_in_8bit" in source
    assert "is_loaded_in_4bit" in source
    assert "if is_kbit:" in source
    assert "AutoModel.from_pretrained" in source
    assert "composite.model" in source
