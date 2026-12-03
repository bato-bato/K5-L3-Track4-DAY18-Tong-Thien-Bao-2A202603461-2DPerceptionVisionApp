"""Count geometry tiles from a batch of images."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .dataset import DATA, LABELS, open_image
from .model import Classifier, load_app_model

SAMPLES = tuple(DATA / "images" / name for name in (
    "cream-sheet/003.jpg", "blue-felt/001.jpg", "peach-grid/002.jpg",
    "slate-table/002.jpg", "peach-grid/005.jpg", "cream-sheet/006.jpg",
))


@dataclass(frozen=True)
class Result:
    path: Path
    label: str | None = None
    confidence: float | None = None
    status: str = "unreadable"


def analyze(paths: list[Path], model: Classifier, threshold: float) -> list[Result]:
    results = []
    for path in paths:
        try:
            image = open_image(path)
        except (OSError, ValueError, Image.DecompressionBombError):
            results.append(Result(path))
            continue
        label, score = model.predict(image)
        results.append(Result(path, label, score, "counted" if score >= threshold else "review"))
    return results


def summarize(results: list[Result]) -> dict:
    counts = Counter(result.label for result in results if result.status == "counted")
    states = Counter(result.status for result in results)
    return {"total": len(results), "counted": states["counted"], "review": states["review"],
            "unreadable": states["unreadable"], "counts": {label: counts[label] for label in LABELS}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="*", help="image paths for the current batch")
    parser.add_argument("--sample", action="store_true", help="use the six bundled demonstration images")
    parser.add_argument("--cli", action="store_true", help="print the batch result as JSON")
    args = parser.parse_args()
    if args.sample and args.images:
        parser.error("choose either --sample or explicit image paths")
    paths = list(SAMPLES) if args.sample else args.images
    if args.cli and not paths:
        parser.error("--cli requires image paths or --sample")
    if args.cli:
        model, threshold = load_app_model()
        results = analyze(paths, model, threshold)
        print(json.dumps({"threshold": threshold, **summarize(results), "images": [vars(row) for row in results]},
                         indent=2, default=str))
    else:
        from .ui import launch

        launch(paths)


if __name__ == "__main__":
    main()
