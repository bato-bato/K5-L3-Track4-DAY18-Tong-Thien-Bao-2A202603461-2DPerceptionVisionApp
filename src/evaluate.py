"""Evaluate the frozen ShapeSort model on the held-out sessions."""

import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .dataset import DATA, LABELS, SIZE, open_image, read_split
from .model import THRESHOLD, WEIGHTS, load_app_model
from .train import DOCS, SELECTION, digest, load_batch, operating_metrics


def render_errors(errors: list[dict]) -> None:
    font = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    for start in range(0, len(errors), 6):
        members = errors[start:start + 6]
        sheet = Image.new("RGB", (3 * 252, 40 + math.ceil(len(members) / 3) * 174), "#eeefe7")
        draw = ImageDraw.Draw(sheet)
        draw.text((15, 12), f"ShapeSort / test errors {start + 1}-{start + len(members)} of {len(errors)}",
                  fill="#1b342d", font=font)
        for index, row in enumerate(members):
            x = (index % 3) * 252 + 14
            y = (index // 3) * 174 + 43
            sample = open_image(DATA / row["path"])
            sheet.paste(sample, (x, y))
            draw.rectangle((x, y, x + SIZE - 1, y + SIZE - 1), outline="#9c9f90")
            draw.text((x + 124, y + 7), row["status"].upper(), fill="#8c4428", font=font)
            draw.text((x + 124, y + 31), f"Top-1 {row['confidence']:.1%}", fill="#1b342d", font=small)
            draw.text((x + 124, y + 63), f"True: {row['label']}", fill="#1b342d", font=small)
            draw.text((x + 124, y + 85), f"Pred: {row['prediction']}", fill="#1b342d", font=small)
            draw.text((x, y + 116), f"{row['session']} / {Path(row['path']).stem}", fill="#1b342d", font=small)
        sheet.save(DOCS / f"test-errors-{start // 6 + 1:02d}.png")


def main() -> None:
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    for artifact, key in ((WEIGHTS, "weights_sha256"), (THRESHOLD, "threshold_sha256"),
                          (DATA / "manifest.csv", "manifest_sha256")):
        if digest(artifact) != selection[key]:
            raise ValueError(f"Artifact changed after validation selection: {artifact.name}")

    model, threshold = load_app_model()
    rows = read_split("test")
    test_batch, truth = load_batch(rows, model.method)
    probabilities = model.probabilities(test_batch)
    metrics = operating_metrics(probabilities, truth, threshold)
    labels = tuple(LABELS)
    predictions = probabilities.argmax(axis=1)
    examples = []
    for row, prediction, confidence in zip(rows, predictions, probabilities.max(axis=1)):
        examples.append(dict(row, prediction=labels[prediction], confidence=float(confidence),
                             status="accepted" if confidence >= threshold else "review"))
    errors = [row for row in examples if row["label"] != row["prediction"]]
    confusion = Counter(zip(truth, predictions))
    by_session = []
    for session in sorted({row["session"] for row in rows}):
        mask = np.array([row["session"] == session for row in rows])
        by_session.append(f"{session}: n={mask.sum()}, {operating_metrics(probabilities[mask], truth[mask], threshold)}")
    lines = [f"Test sessions: {len(by_session)}", f"Test images: {len(rows)}", f"Model: {model.method}",
             f"Checkpoint epoch: {selection['selected']['epoch']}", f"Frozen threshold: {threshold:.2f}",
             f"Weights SHA-256: {selection['weights_sha256']}",
             f"Manifest SHA-256: {selection['manifest_sha256']}",
             f"Accuracy (top-1): {metrics['accuracy']:.6f}",
             f"Accepted precision: {metrics['accepted_precision']:.6f}", f"Coverage: {metrics['coverage']:.6f}",
             f"Accepted images: {metrics['accepted']}", f"Correct accepted images: {metrics['correct_accepted']}",
             f"Review images: {len(rows) - metrics['accepted']}", f"Top-1 errors: {len(errors)}",
             f"Accepted errors: {sum(row['status'] == 'accepted' for row in errors)}", "",
             "Confusion matrix (true rows, predicted columns): " + ", ".join(labels)]
    lines += [f"{label}: " + ", ".join(str(confusion[i, j]) for j in range(len(labels)))
              for i, label in enumerate(labels)]
    lines += ["", "Per-session metrics:", *by_session]
    summary = "\n".join(lines) + "\n"
    (DOCS / "test-metrics.txt").write_text(summary, encoding="utf-8")
    with (DOCS / "test-predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=examples[0].keys())
        writer.writeheader()
        writer.writerows(examples)
    render_errors(errors)
    print(summary, end="")


if __name__ == "__main__":
    main()
