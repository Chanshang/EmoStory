#!/usr/bin/env python
"""Predict eight emotion probabilities for one or more images.

输入为一张或多张图像及本地模型路径。输出每张图像的情感概率和平均概率。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


EMOTION_CLASSES = (
    "amusement",
    "awe",
    "contentment",
    "excitement",
    "anger",
    "disgust",
    "fear",
    "sadness",
)

MODULE_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = MODULE_DIR.parents[1]
DEFAULT_CHECKPOINT_PATH = MODULE_DIR / "model_6.pth"
DEFAULT_CLIP_MODEL_PATH = REPOSITORY_ROOT / "models" / "clip-vit-large-patch14"

ImageInput = Image.Image | str | Path


class EmotionClassifier(torch.nn.Module):
    """Map projected CLIP image features to emotion logits."""

    def __init__(self, input_dim: int, num_classes: int = len(EMOTION_CLASSES)) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(input_dim, num_classes)

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        return self.fc(image_features)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {device!r} was requested, but CUDA is unavailable.")
    return resolved


def _load_classifier_state(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    try:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:  # Compatibility with older PyTorch versions.
        state = torch.load(checkpoint_path, map_location="cpu")

    if not isinstance(state, dict) or not state:
        raise ValueError(f"Expected a non-empty classifier state dict: {checkpoint_path}")

    if any(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    return state


class EmoAcc:
    """Run the eight-class emotion classifier on images.

    The CLIP model produces image embeddings and the ``model_6.pth``
    maps each embedding to the eight emotion classes. For multiple images,
    ``predict_images`` returns both each image's distribution and their
    element-wise mean, matching the aggregation used by the reference metric.
    """

    def __init__(
        self,
        clip_model_path: str | Path = DEFAULT_CLIP_MODEL_PATH,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
        device: str = "auto",
    ) -> None:
        self.clip_model_path = Path(clip_model_path).expanduser().resolve()
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        self.device = _resolve_device(device)

        if not self.clip_model_path.is_dir():
            raise FileNotFoundError(f"CLIP model directory not found: {self.clip_model_path}")
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Emotion classifier checkpoint not found: {self.checkpoint_path}")

        self.processor = CLIPProcessor.from_pretrained(
            self.clip_model_path,
            local_files_only=True,
        )
        self.clip_model = CLIPModel.from_pretrained(
            self.clip_model_path,
            local_files_only=True,
        ).to(self.device)
        self.clip_model.eval()

        projection_dim = int(self.clip_model.config.projection_dim)
        self.classifier = EmotionClassifier(projection_dim)
        self.classifier.load_state_dict(_load_classifier_state(self.checkpoint_path), strict=True)
        self.classifier.to(self.device)
        self.classifier.eval()

    @staticmethod
    def _prepare_image(image: ImageInput) -> tuple[Image.Image, str | None]:
        if isinstance(image, (str, Path)):
            path = Path(image).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Image not found: {path}")
            with Image.open(path) as opened:
                return opened.convert("RGB"), str(path)

        if isinstance(image, Image.Image):
            return image.convert("RGB"), None

        raise TypeError("Each image must be a filesystem path or a PIL.Image.Image.")

    @staticmethod
    def _as_probability_dict(probabilities: torch.Tensor) -> dict[str, float]:
        values = probabilities.detach().float().cpu().tolist()
        result = {name: float(value) for name, value in zip(EMOTION_CLASSES, values, strict=True)}
        if not all(math.isfinite(value) for value in result.values()):
            raise RuntimeError("The classifier produced a non-finite probability.")
        return result

    def predict_image(self, image: ImageInput) -> dict[str, float]:
        """Return the eight-class probability distribution for one image."""
        return self.predict_images([image])["images"][0]["probabilities"]

    def predict_images(self, images: Sequence[ImageInput]) -> dict[str, object]:
        """Return per-image probabilities and their unweighted mean."""
        if isinstance(images, (str, Path, Image.Image)):
            raise TypeError("predict_images expects a sequence; use predict_image for one image.")
        if not images:
            raise ValueError("At least one image is required.")

        prepared = [self._prepare_image(image) for image in images]
        pil_images = [image for image, _ in prepared]
        sources = [source for _, source in prepared]
        model_inputs = self.processor(images=pil_images, return_tensors="pt")
        pixel_values = model_inputs["pixel_values"].to(self.device)

        with torch.inference_mode():
            image_features = self.clip_model.get_image_features(pixel_values=pixel_values)
            # Transformers 5 returns a model-output object; older releases
            # returned the projected feature tensor directly.
            if not isinstance(image_features, torch.Tensor):
                image_features = getattr(image_features, "pooler_output", None)
            if not isinstance(image_features, torch.Tensor):
                raise RuntimeError("CLIP did not return a projected image-feature tensor.")
            logits = self.classifier(image_features)
            probabilities = torch.softmax(logits, dim=-1).float().cpu()

        per_image = []
        for index, (source, probability) in enumerate(zip(sources, probabilities, strict=True)):
            record: dict[str, object] = {
                "index": index,
                "probabilities": self._as_probability_dict(probability),
            }
            if source is not None:
                record["image"] = source
            per_image.append(record)

        mean_probabilities = self._as_probability_dict(probabilities.mean(dim=0))
        return {
            "images": per_image,
            "mean_probabilities": mean_probabilities,
        }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute eight-class emotion probabilities for one or more images."
    )
    parser.add_argument(
        "--image",
        action="append",
        required=True,
        help="Image path; repeat the option to score multiple images.",
    )
    parser.add_argument(
        "--clip-model",
        type=Path,
        default=DEFAULT_CLIP_MODEL_PATH,
        help=f"Local CLIP model directory (default: {DEFAULT_CLIP_MODEL_PATH}).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help=f"Emotion classifier checkpoint (default: {DEFAULT_CHECKPOINT_PATH}).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Inference device, such as auto, cpu, cuda, or cuda:1 (default: auto).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    evaluator = EmoAcc(
        clip_model_path=args.clip_model,
        checkpoint_path=args.checkpoint,
        device=args.device,
    )
    result = evaluator.predict_images(args.image)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
