"""Feature extraction and inference for the trained shape classifier."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset import LABELS, ROOT

MODEL_DIR = ROOT / "models"
WEIGHTS = MODEL_DIR / "final.npz"
THRESHOLD = MODEL_DIR / "conf.txt"
FEATURES = ("pixels", "hog")


def features(image: Image.Image, method: str) -> np.ndarray:
    gray = image.convert("L")
    if method == "pixels":
        pixels = np.asarray(gray.resize((24, 24), Image.Resampling.LANCZOS), dtype=np.float32) / 255
        return ((pixels - pixels.mean()) / max(0.10, float(pixels.std())) / 4).ravel()
    if method != "hog":
        raise ValueError(f"Unknown feature method: {method}")

    pixels = np.asarray(gray.resize((48, 48), Image.Resampling.LANCZOS), dtype=np.float32) / 255
    gy, gx = np.gradient(pixels)
    magnitude = np.hypot(gx, gy)
    bins = (np.arctan2(gy, gx) % np.pi) * (8 / np.pi)
    lower = np.floor(bins).astype(np.intp)
    fraction = bins - lower
    y, x = np.indices(pixels.shape)
    cells = np.zeros((6, 6, 8), dtype=np.float32)
    np.add.at(cells, (y // 8, x // 8, lower % 8), magnitude * (1 - fraction))
    np.add.at(cells, (y // 8, x // 8, (lower + 1) % 8), magnitude * fraction)

    blocks = np.concatenate((cells[:-1, :-1], cells[:-1, 1:], cells[1:, :-1], cells[1:, 1:]), axis=2)
    return (blocks / np.sqrt((blocks ** 2).sum(axis=2, keepdims=True) + 0.12 ** 2)).ravel()


def softmax(scores: np.ndarray) -> np.ndarray:
    exponentials = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exponentials / exponentials.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class Classifier:
    method: str
    hidden_weights: np.ndarray
    hidden_bias: np.ndarray
    output_weights: np.ndarray
    output_bias: np.ndarray

    def probabilities(self, batch: np.ndarray) -> np.ndarray:
        hidden = np.maximum(0, batch @ self.hidden_weights + self.hidden_bias)
        return softmax(hidden @ self.output_weights + self.output_bias)

    def predict(self, image: Image.Image) -> tuple[str, float]:
        row = self.probabilities(features(image, self.method)[None, :])[0]
        index = int(row.argmax())
        return tuple(LABELS)[index], float(row[index])

    def save(self, path: Path) -> None:
        np.savez_compressed(path, labels=np.array(tuple(LABELS)), **vars(self))

    @classmethod
    def load(cls, path: Path) -> "Classifier":
        with np.load(path, allow_pickle=False) as weights:
            if tuple(weights["labels"]) != tuple(LABELS):
                raise ValueError("Model labels do not match the application")
            return cls(str(weights["method"].item()), weights["hidden_weights"], weights["hidden_bias"],
                       weights["output_weights"], weights["output_bias"])


def load_app_model() -> tuple[Classifier, float]:
    threshold = float(THRESHOLD.read_text(encoding="utf-8"))
    if not 0 < threshold <= 1:
        raise ValueError("Invalid model confidence threshold")
    return Classifier.load(WEIGHTS), threshold
