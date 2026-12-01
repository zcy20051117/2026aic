from pathlib import Path

AIC_ROOT = Path("/root/autodl-tmp/aic")
CODE_ROOT = AIC_ROOT / "code_speedtest"
TRAIN_IMAGES = AIC_ROOT / "train" / "images"
TRAIN_MASKS = AIC_ROOT / "train" / "masks"
TEST1_IMAGES = AIC_ROOT / "test_1" / "images"
SPLIT_ROOT = AIC_ROOT / "splits" / "v1"
DATA_VIEW = CODE_ROOT / "data_views" / "split_v1"
MODEL_PATH = CODE_ROOT / "models" / "yolo26l-sem.pt"
RUN_NAME = "yolo26l_sem_speedtest_v1"
TRAIN_OUTPUT = CODE_ROOT / "outputs" / "train" / RUN_NAME
VAL_OUTPUT = CODE_ROOT / "outputs" / "val" / RUN_NAME
TEST_OUTPUT = CODE_ROOT / "outputs" / "test1" / RUN_NAME


def read_names(path: Path) -> list[str]:
    names = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate filenames in {path}")
    return names
