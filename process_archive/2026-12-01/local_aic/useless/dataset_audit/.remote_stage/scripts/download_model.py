from pathlib import Path

from ultralytics import YOLO

from common.paths import MODEL_PATH


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Run the audited server-side model download first")
    model = YOLO(str(MODEL_PATH))
    assert model.task == "semantic"
    total = sum(p.numel() for p in model.model.parameters())
    print(f"task={model.task} parameters={total} path={MODEL_PATH}")


if __name__ == "__main__":
    main()
