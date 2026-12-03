"""Train both classifiers and select a checkpoint and operating threshold on validation."""

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .dataset import DATA, LABELS, ROOT, open_image, read_split
from .model import FEATURES, MODEL_DIR, THRESHOLD, WEIGHTS, Classifier, features, softmax

DOCS = ROOT / "docs"
SELECTION = MODEL_DIR / "selection.json"
SEED = 24018
EPOCHS = 60
HIDDEN_SIZE = 64
BATCH_SIZE = 48
TARGET_PRECISION = 0.90
TARGET_COVERAGE = 0.70
THRESHOLDS = (0.34, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98)


def digest(path: Path) -> str:
    # Normalize text line endings so Git checkouts on Windows and Linux agree.
    contents = path.read_text(encoding="utf-8").encode("utf-8") if path.suffix in {".csv", ".txt"} else path.read_bytes()
    return hashlib.sha256(contents).hexdigest()


def load_batch(rows: list[dict[str, str]], method: str) -> tuple[np.ndarray, np.ndarray]:
    label_index = {label: index for index, label in enumerate(LABELS)}
    batch = np.stack([features(open_image(DATA / row["path"]), method) for row in rows])
    truth = np.array([label_index[row["label"]] for row in rows], dtype=np.intp)
    return batch, truth


def accuracy_loss(probabilities: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    accuracy = (probabilities.argmax(axis=1) == truth).mean()
    loss = -np.log(probabilities[np.arange(len(truth)), truth].clip(min=1e-8)).mean()
    return float(accuracy), float(loss)


def operating_metrics(probabilities: np.ndarray, truth: np.ndarray, threshold: float) -> dict:
    predictions = probabilities.argmax(axis=1)
    accept = probabilities.max(axis=1) >= threshold
    correct = predictions == truth
    accepted = int(accept.sum())
    correct_accepted = int((accept & correct).sum())
    return {"threshold": threshold, "accuracy": float(correct.mean()), "accepted": accepted,
            "correct_accepted": correct_accepted, "accepted_precision": correct_accepted / max(1, accepted),
            "coverage": accepted / len(truth)}


def train(method: str, training_rows: list[dict], validation_rows: list[dict], writer: csv.DictWriter):
    x_train, y_train = load_batch(training_rows, method)
    x_val, y_val = load_batch(validation_rows, method)
    rng = np.random.default_rng(SEED)
    width = x_train.shape[1]
    hidden_weights = rng.normal(0, np.sqrt(2 / width), (width, HIDDEN_SIZE)).astype(np.float32)
    hidden_bias = np.zeros(HIDDEN_SIZE, dtype=np.float32)
    output_weights = rng.normal(0, np.sqrt(2 / HIDDEN_SIZE), (HIDDEN_SIZE, len(LABELS))).astype(np.float32)
    output_bias = np.zeros(len(LABELS), dtype=np.float32)
    model = Classifier(method, hidden_weights, hidden_bias, output_weights, output_bias)
    best_score = (-1.0, -float("inf"))

    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(x_train))
        rate = 0.22 / (1 + 0.025 * (epoch - 1))
        for start in range(0, len(order), BATCH_SIZE):
            indices = order[start:start + BATCH_SIZE]
            batch = x_train[indices]
            hidden = np.maximum(0, batch @ hidden_weights + hidden_bias)
            output_gradient = softmax(hidden @ output_weights + output_bias)
            output_gradient[np.arange(len(indices)), y_train[indices]] -= 1
            output_gradient /= len(indices)
            hidden_gradient = (output_gradient @ output_weights.T) * (hidden > 0)
            output_weights -= rate * (hidden.T @ output_gradient)
            output_bias -= rate * output_gradient.sum(axis=0)
            hidden_weights -= rate * (batch.T @ hidden_gradient)
            hidden_bias -= rate * hidden_gradient.sum(axis=0)

        train_accuracy, train_loss = accuracy_loss(model.probabilities(x_train), y_train)
        val_probability = model.probabilities(x_val)
        val_accuracy, val_loss = accuracy_loss(val_probability, y_val)
        writer.writerow(dict(method=method, epoch=epoch, learning_rate=f"{rate:.6f}",
                             train_accuracy=f"{train_accuracy:.6f}", train_loss=f"{train_loss:.6f}",
                             val_accuracy=f"{val_accuracy:.6f}", val_loss=f"{val_loss:.6f}"))
        score = (val_accuracy, -val_loss)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_model = Classifier(method, hidden_weights.copy(), hidden_bias.copy(),
                                    output_weights.copy(), output_bias.copy())

    metrics = [operating_metrics(best_model.probabilities(x_val), y_val, threshold) for threshold in THRESHOLDS]
    return best_model, best_epoch, metrics


def selection_key(metrics: dict) -> tuple:
    precision = metrics["accepted_precision"]
    coverage = metrics["coverage"]
    meets_precision = precision >= TARGET_PRECISION
    meets_both = meets_precision and coverage >= TARGET_COVERAGE
    if meets_precision and not meets_both:
        return meets_both, meets_precision, coverage, precision, metrics["accuracy"]
    return meets_both, meets_precision, precision, coverage, metrics["accuracy"]


def main() -> None:
    start = time.perf_counter()
    DOCS.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    training_rows = read_split("train")
    validation_rows = read_split("val")
    candidates = []
    with (DOCS / "train-log.csv").open("w", encoding="utf-8", newline="") as history, \
            (DOCS / "val-thresholds.csv").open("w", encoding="utf-8", newline="") as sweep:
        train_writer = csv.DictWriter(history, fieldnames=("method", "epoch", "learning_rate", "train_accuracy",
                                                          "train_loss", "val_accuracy", "val_loss"))
        val_writer = csv.DictWriter(sweep, fieldnames=("method", "epoch", "threshold", "accuracy", "accepted",
                                                        "correct_accepted", "accepted_precision", "coverage"))
        train_writer.writeheader()
        val_writer.writeheader()
        for method in FEATURES:
            model, epoch, metrics = train(method, training_rows, validation_rows, train_writer)
            val_writer.writerows(dict(method=method, epoch=epoch, **metrics_row) for metrics_row in metrics)
            best_setting = dict(method=method, epoch=epoch, **max(metrics, key=selection_key))
            candidates.append((model, best_setting))

    model, chosen = max(candidates, key=lambda entry: selection_key(entry[1]))
    model.save(WEIGHTS)
    THRESHOLD.write_text(f"{chosen['threshold']:.2f}\n", encoding="utf-8")
    selection = {"seed": SEED, "train_samples": len(training_rows), "val_samples": len(validation_rows),
                 "target_precision": TARGET_PRECISION, "target_coverage": TARGET_COVERAGE,
                 "candidates": [setting for _, setting in candidates], "selected": chosen,
                 "weights_sha256": digest(WEIGHTS), "threshold_sha256": digest(THRESHOLD),
                 "manifest_sha256": digest(DATA / "manifest.csv"),
                 "training_seconds": round(time.perf_counter() - start, 3)}
    SELECTION.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
