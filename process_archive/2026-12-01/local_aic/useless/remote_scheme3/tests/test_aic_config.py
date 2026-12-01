from __future__ import annotations

from pathlib import Path

from mmengine.config import Config

from scripts.train import resolve_collate_fn


ROOT = Path(__file__).resolve().parents[1]


def test_aic_config_keeps_reviewed_recipe_and_single_dataset() -> None:
    source = (ROOT / "configs" / "sa2va_aic_v1.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "aicsa2vaofficialdataset" in lowered
    assert "aichybridbackgroundv1_1" in lowered
    assert "positiveonly" not in lowered
    assert "r=128" in source.replace(" ", "")
    assert "lora_alpha=256" in source.replace(" ", "")
    assert 'dtype="bfloat16"' in source.replace(" ", "")
    assert "accumulative_counts = 8" in source
    assert "lr=4e-5" in source.replace(" ", "")
    assert "load_checkpoint=False" in source.replace(" ", "")
    assert "model_path=HF_SNAPSHOT" in source.replace(" ", "")
    for forbidden in ("refcoco", "llava", "refvos", "videoqa", "gcgdataset", "vpdataset", "test_1"):
        assert forbidden not in lowered


def test_custom_runner_resolves_function_collate_without_calling_it() -> None:
    config = Config.fromfile(ROOT / "configs" / "sa2va_aic_v1.py")
    collate = resolve_collate_fn(config.train_dataloader.collate_fn)
    assert callable(collate)
    assert collate.__name__ == "sa2va_collect_fn"


def test_lora_does_not_duplicate_full_embedding_or_lm_head() -> None:
    config = Config.fromfile(ROOT / "configs" / "sa2va_aic_v1.py")
    assert config.model.mllm.llm_lora.get("modules_to_save") is None
