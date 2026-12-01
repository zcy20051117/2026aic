from __future__ import annotations

import json
from pathlib import Path

from aic_sa2va.checkpointing import sha256_file
from scripts.train import checkpoint_metadata, load_run_config


ROOT = Path(__file__).resolve().parents[1]


def load_gate(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"FORMAL_GATE_BLOCKED: missing {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "PASS":
        raise SystemExit(f"FORMAL_GATE_BLOCKED: {path} status is not PASS")
    return payload


def require_equal(label: str, actual: object, expected: object) -> None:
    if actual != expected:
        raise SystemExit(f"FORMAL_GATE_BLOCKED: stale or mismatched {label}")


def main() -> None:
    tiny_gate_path = ROOT / "tiny_overfit" / "gate.json"
    throughput_gate_path = ROOT / "reports" / "validation_throughput.json"
    tiny_gate = load_gate(tiny_gate_path)
    throughput_gate = load_gate(throughput_gate_path)

    tiny_config = load_run_config(ROOT / "tiny_overfit" / "runtime_config.json")
    formal_config = load_run_config(ROOT / "configs" / "formal_v1.json")
    tiny_metadata = checkpoint_metadata(tiny_config)
    formal_metadata = checkpoint_metadata(formal_config)
    checkpoint = ROOT / "checkpoints" / "tiny_overfit_v1" / "best.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"FORMAL_GATE_BLOCKED: missing {checkpoint}")

    require_equal("tiny checkpoint path", Path(tiny_gate["checkpoint"]).resolve(), checkpoint.resolve())
    require_equal("tiny checkpoint SHA", tiny_gate["checkpoint_sha256"], sha256_file(checkpoint))
    require_equal("tiny checkpoint metadata", tiny_gate["checkpoint_metadata"], tiny_metadata)
    require_equal("throughput checkpoint SHA", throughput_gate["checkpoint_sha256"], tiny_gate["checkpoint_sha256"])
    require_equal("throughput checkpoint metadata", throughput_gate["checkpoint_metadata"], tiny_metadata)
    require_equal("throughput formal metadata", throughput_gate["formal_metadata"], formal_metadata)
    require_equal("throughput tiny-gate SHA", throughput_gate["tiny_gate_sha256"], sha256_file(tiny_gate_path))
    require_equal("throughput image count", throughput_gate["images"], 64)
    require_equal("throughput prompt count", throughput_gate["prompt_count"], 64 * 7)
    print("FORMAL_GATES_PASS")


if __name__ == "__main__":
    main()
