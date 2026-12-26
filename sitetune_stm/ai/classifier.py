from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from sitetune_stm.ai.preprocessing import stm_to_rgb8
from sitetune_stm.domain.molecule import (
    Classification,
    UNKNOWN_CLASS_ID,
    UNKNOWN_CLASS_NAME,
)
from sitetune_stm.domain.values import finite_float


class MoleculeClassifier:
    """Frozen DINOv3 backbone plus a trained linear head."""

    def __init__(
        self,
        model_dir: Path | str,
        head_path: Path | str,
        *,
        device: str | None = None,
        embedding_factory: Callable[[np.ndarray], np.ndarray] | None = None,
        unknown_threshold: float = 0.5,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.head_path = Path(head_path)
        self.device = device
        self._embedding_factory = embedding_factory
        unknown_threshold = finite_float(unknown_threshold, "unknown_threshold")
        if not 0.0 <= unknown_threshold <= 1.0:
            raise ValueError("unknown_threshold must be between 0 and 1")
        self.unknown_threshold = unknown_threshold
        self._processor = None
        self._backbone = None
        self._head_data: dict | None = None

    def embed(self, crop: np.ndarray) -> np.ndarray:
        if crop.ndim != 2 or not crop.size:
            raise ValueError("DINOv3 crop must be a non-empty two-dimensional array")
        if self._embedding_factory is not None:
            result = np.asarray(self._embedding_factory(crop), dtype=np.float32)
            return result.reshape(-1)

        import torch

        self._ensure_backbone()
        inputs = self._processor(images=stm_to_rgb8(crop), return_tensors="pt",
                                 input_data_format="channels_last")
        inputs = {key: value.to(self._active_device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = self._backbone(**inputs)
        return output.pooler_output[0].detach().float().cpu().numpy()

    def predict(self, crop: np.ndarray) -> Classification:
        import torch

        embedding = self.embed(crop)
        head = self._ensure_head()
        weight = torch.as_tensor(head["weight"], dtype=torch.float32)
        bias = torch.as_tensor(head["bias"], dtype=torch.float32)
        logits = weight @ torch.from_numpy(embedding) + bias
        probabilities = torch.softmax(logits, dim=0)
        index = int(torch.argmax(probabilities))
        confidence = float(probabilities[index])
        if confidence < self.unknown_threshold:
            return Classification(
                class_id=UNKNOWN_CLASS_ID,
                class_name=UNKNOWN_CLASS_NAME,
                confidence=confidence,
                embedding=embedding,
                is_unknown=True,
            )
        return Classification(
            class_id=str(head["class_ids"][index]),
            class_name=str(head["class_names"][index]),
            confidence=confidence,
            embedding=embedding,
            is_unknown=False,
        )

    def _ensure_backbone(self) -> None:
        if self._backbone is not None:
            return
        # Equal feature dimensions do not make heads from different backbones
        # interchangeable. Historical heads without metadata used Tiny.
        if self.head_path.is_file():
            backbone_id = self._ensure_head().get("backbone_id", "dinov3-convnext-tiny")
            if backbone_id != self.model_dir.name:
                raise ValueError("The classifier and DINO backbone differ. Retrain with the current backbone.")
        if not self.model_dir.is_dir():
            raise FileNotFoundError(self.model_dir)
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self._active_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = AutoImageProcessor.from_pretrained(
            self.model_dir, local_files_only=True
        )
        self._backbone = AutoModel.from_pretrained(
            self.model_dir, local_files_only=True
        ).eval().to(self._active_device)

    def _ensure_head(self) -> dict:
        if self._head_data is None:
            if not self.head_path.is_file():
                raise FileNotFoundError(self.head_path)
            import torch

            self._head_data = torch.load(
                self.head_path, map_location="cpu", weights_only=True
            )
        return self._head_data
