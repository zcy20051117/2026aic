from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .labels import FOREGROUND_IDS
from .sampling import select_positive_class


def build_targets(semantic_gt: np.ndarray, class_id: int) -> tuple[np.ndarray, np.ndarray]:
    semantic = np.asarray(semantic_gt)
    if class_id not in FOREGROUND_IDS:
        raise ValueError("class_id must be a foreground ID in 2..8")
    if semantic.ndim != 2 or semantic.size == 0:
        raise ValueError("semantic mask must be a non-empty 2D array")
    if int(semantic.min()) < 0 or int(semantic.max()) > 8:
        raise ValueError("semantic mask contains IDs outside 0..8")
    binary = (semantic == class_id).astype(np.uint8, copy=False)
    valid = (semantic != 0).astype(np.bool_, copy=False)
    return binary, valid


@dataclass(frozen=True)
class AICSample:
    filename: str
    image: Image.Image
    semantic: np.ndarray
    binary_target: np.ndarray
    valid_mask: np.ndarray
    target_class_id: int
    class_name: str
    prompt: str
    positive: bool = True


class AICSemanticRefSegDataset:
    """Read frozen split entries and derive one positive query entirely in memory."""

    def __init__(
        self,
        data_root: str | Path,
        split_file: str | Path,
        prompt_file: str | Path,
        seed: int = 42,
    ) -> None:
        self.data_root = Path(data_root)
        self.split_file = Path(split_file)
        self.prompt_file = Path(prompt_file)
        self.seed = int(seed)
        self.epoch = 0
        self.filenames = tuple(line.strip() for line in self.split_file.read_text(encoding="utf-8").splitlines() if line.strip())
        if not self.filenames:
            raise ValueError(f"split has no samples: {self.split_file}")
        payload = json.loads(self.prompt_file.read_text(encoding="utf-8"))
        if payload.get("version") != "v1" or set(payload.get("classes", {})) != {str(i) for i in FOREGROUND_IDS}:
            raise ValueError("prompt file must contain exactly Baseline V1 foreground classes 2..8")
        self.prompts = payload["classes"]

    def __len__(self) -> int:
        return len(self.filenames)

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = int(epoch)

    def __getitem__(self, index: int) -> AICSample:
        filename = self.filenames[index]
        image_path = self.data_root / "images" / filename
        mask_path = self.data_root / "masks" / filename
        with Image.open(image_path) as source:
            image = source.convert("RGB").copy()
        with Image.open(mask_path) as source:
            semantic = np.asarray(source.convert("L"), dtype=np.uint8).copy()
        if semantic.shape != (image.height, image.width):
            raise ValueError(f"image/mask shape mismatch for {filename}: {(image.height, image.width)} vs {semantic.shape}")
        present = tuple(int(value) for value in np.unique(semantic) if int(value) in FOREGROUND_IDS)
        target_class_id = select_positive_class(filename, self.epoch, present, self.seed)
        binary, valid = build_targets(semantic, target_class_id)
        prompt_record = self.prompts[str(target_class_id)]
        return AICSample(
            filename=filename,
            image=image,
            semantic=semantic,
            binary_target=binary,
            valid_mask=valid,
            target_class_id=target_class_id,
            class_name=prompt_record["name"],
            prompt=prompt_record["prompt"],
        )


def _load_prompt_records(prompt_file: str | Path) -> dict[str, dict[str, str]]:
    payload = json.loads(Path(prompt_file).read_text(encoding="utf-8"))
    if payload.get("version") != "v1" or set(payload.get("classes", {})) != {
        str(i) for i in FOREGROUND_IDS
    }:
        raise ValueError("prompt file must contain exactly Baseline V1 foreground classes 2..8")
    return payload["classes"]


try:
    from projects.sa2va.datasets.base import Sa2VABaseDataset
except ModuleNotFoundError:  # Pure data tests can run without the pinned official checkout.
    Sa2VABaseDataset = object  # type: ignore[assignment,misc]


class AICSa2VAOfficialDataset(Sa2VABaseDataset):  # type: ignore[misc]
    """AIC positive-only records encoded through the official Sa2VA processors."""

    def __init__(
        self,
        data_root: str | Path,
        split_file: str | Path,
        prompt_file: str | Path,
        seed: int = 42,
        **official_kwargs: object,
    ) -> None:
        if Sa2VABaseDataset is object:
            raise RuntimeError("the pinned Sa2VA source is required for the official dataset")
        super().__init__(**official_kwargs)
        self.data_root = Path(data_root)
        self.split_file = Path(split_file)
        self.seed = int(seed)
        self.epoch = 0
        self.filenames = tuple(
            line.strip()
            for line in self.split_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        if not self.filenames:
            raise ValueError(f"split has no samples: {self.split_file}")
        self.prompts = _load_prompt_records(prompt_file)

    def real_len(self) -> int:
        return len(self.filenames)

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.prepare_data(index)
        if record is None:
            raise RuntimeError(f"failed to read frozen AIC sample at index {index}")
        return record

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = int(epoch)

    def prepare_data(self, index: int) -> dict[str, object]:
        filename = self.filenames[index]
        image_path = self.data_root / "images" / filename
        mask_path = self.data_root / "masks" / filename
        image = self._read_image(str(image_path))
        if image is None:
            return None  # type: ignore[return-value]
        with Image.open(mask_path) as source:
            semantic = np.asarray(source.convert("L"), dtype=np.uint8).copy()
        if semantic.shape != (image.height, image.width):
            raise ValueError(f"image/mask shape mismatch for {filename}")

        present = tuple(int(value) for value in np.unique(semantic) if int(value) in FOREGROUND_IDS)
        class_id = select_positive_class(filename, self.epoch, present, self.seed)
        binary, valid = build_targets(semantic, class_id)
        prompt = self.prompts[str(class_id)]["prompt"]

        image_data = self._process_single_image(image, single_image_mode=True)
        image_tokens = self._create_image_token_string(image_data["num_image_tokens"])
        conversation = [
            {"from": "human", "value": f"<image>\n{prompt}"},
            {"from": "gpt", "value": "[SEG]."},
        ]
        conversation = self._process_conversations_for_encoding(conversation, image_tokens)
        encoded = self.get_inputid_labels(conversation)

        record: dict[str, object] = {
            **image_data,
            **encoded,
            "masks": torch.from_numpy(binary).unsqueeze(0),
            "valid_masks": torch.from_numpy(valid).unsqueeze(0),
            "filename": filename,
            "target_class_id": class_id,
        }
        return record
