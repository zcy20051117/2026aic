from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .labels import FOREGROUND_IDS
from .sampling import TrainingQuery, select_training_query


def _validated_semantic_mask(semantic_gt: np.ndarray) -> np.ndarray:
    semantic = np.asarray(semantic_gt)
    if semantic.ndim != 2 or semantic.size == 0:
        raise ValueError("semantic mask must be a non-empty 2D array")
    if int(semantic.min()) < 0 or int(semantic.max()) > 8:
        raise ValueError("semantic mask contains IDs outside 0..8")
    return semantic


def build_targets(
    semantic_gt: np.ndarray,
    class_id: int,
    *,
    positive: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    semantic = _validated_semantic_mask(semantic_gt)
    if class_id not in (1, *FOREGROUND_IDS):
        raise ValueError("class_id must be a valid semantic ID in 1..8")
    if not positive and class_id == 1:
        raise ValueError("Background cannot be used as an absent query")
    binary = (
        (semantic == class_id).astype(np.uint8, copy=False)
        if positive
        else np.zeros(semantic.shape, dtype=np.uint8)
    )
    valid = (semantic != 0).astype(np.bool_, copy=False)
    return binary, valid


def select_query_for_semantic(
    filename: str,
    epoch: int,
    semantic_gt: np.ndarray,
    seed: int = 42,
) -> TrainingQuery:
    try:
        semantic = _validated_semantic_mask(semantic_gt)
        labels = {int(value) for value in np.unique(semantic)}
        present = tuple(sorted(labels.intersection(FOREGROUND_IDS)))
        return select_training_query(
            filename,
            epoch,
            present,
            has_background=1 in labels,
            seed=seed,
        )
    except ValueError as error:
        raise ValueError(f"{filename}: {error}") from error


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
    query_mode: str = "foreground_positive"


class AICSemanticRefSegDataset:
    """Read frozen split entries and derive one hybrid query entirely in memory."""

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
        self.prompts = load_prompt_records(self.prompt_file)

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
        query = select_query_for_semantic(filename, self.epoch, semantic, self.seed)
        binary, valid = build_targets(
            semantic,
            query.class_id,
            positive=query.positive,
        )
        prompt_record = self.prompts[str(query.class_id)]
        return AICSample(
            filename=filename,
            image=image,
            semantic=semantic,
            binary_target=binary,
            valid_mask=valid,
            target_class_id=query.class_id,
            class_name=str(prompt_record["name"]),
            prompt=str(prompt_record["prompt"]),
            positive=query.positive,
            query_mode=query.mode,
        )


def load_prompt_records(prompt_file: str | Path) -> dict[str, dict[str, object]]:
    payload = json.loads(Path(prompt_file).read_text(encoding="utf-8"))
    if payload.get("version") != "v1.1" or set(payload.get("classes", {})) != {
        str(i) for i in FOREGROUND_IDS
    }:
        raise ValueError("prompt file must be v1.1 with exactly foreground classes 2..8")
    background = payload.get("background_training")
    if not isinstance(background, dict) or background.get("id") != 1:
        raise ValueError("prompt file must contain training-only Background class 1")
    if background.get("name") != "Background" or not background.get("prompt"):
        raise ValueError("training-only Background prompt is incomplete")
    return {**payload["classes"], "1": background}


try:
    from projects.sa2va.datasets.base import Sa2VABaseDataset
except ModuleNotFoundError:  # Pure data tests can run without the pinned official checkout.
    Sa2VABaseDataset = object  # type: ignore[assignment,misc]


class AICSa2VAOfficialDataset(Sa2VABaseDataset):  # type: ignore[misc]
    """AIC hybrid-query records encoded through the official Sa2VA processors."""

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
        self.prompts = load_prompt_records(prompt_file)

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

        query = select_query_for_semantic(filename, self.epoch, semantic, self.seed)
        binary, valid = build_targets(
            semantic,
            query.class_id,
            positive=query.positive,
        )
        prompt = str(self.prompts[str(query.class_id)]["prompt"])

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
            "target_class_id": query.class_id,
            "positive": query.positive,
            "query_mode": query.mode,
        }
        return record
