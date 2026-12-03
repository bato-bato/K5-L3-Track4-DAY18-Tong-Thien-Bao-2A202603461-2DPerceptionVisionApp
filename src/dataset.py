"""Create and read the session-based ShapeSort dataset."""

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LABELS = {"circle": "Hình tròn", "square": "Hình vuông", "triangle": "Hình tam giác"}
SIZE = 112
SUPERSAMPLE = 2


@dataclass(frozen=True)
class Session:
    name: str
    split: str
    seed: int
    background: str
    inks: tuple[str, ...]
    surface: str
    lighting: int
    difficulty: float


SESSIONS = (
    Session("ivory-paper", "train", 101, "#e8dece", ("#26575a", "#973d37"), "plain", 16, 0.15),
    Session("cool-board", "train", 102, "#a4c4c9", ("#23414e", "#f6db92"), "grid", 18, 0.30),
    Session("rose-paper", "train", 103, "#e2b7b1", ("#6b3043", "#294747"), "grain", 23, 0.25),
    Session("dark-felt", "train", 104, "#3d414a", ("#f1ab6c", "#a9d4bf"), "grain", 10, 0.35),
    Session("green-board", "train", 105, "#c7d4ad", ("#415846", "#b43b47"), "grid", 20, 0.50),
    Session("brown-table", "train", 106, "#a16b49", ("#f7d6a9", "#493239"), "grain", 30, 0.60),
    Session("pewter-board", "train", 107, "#6d7984", ("#e2c696", "#233e49"), "plain", 32, 0.50),
    Session("white-board", "train", 108, "#eeeae1", ("#464a6b", "#b44050"), "grid", 27, 0.35),
    Session("amber-paper", "train", 109, "#d8ac66", ("#4e3d55", "#88563d"), "grain", 24, 0.65),
    Session("mint-felt", "train", 110, "#a4c6ab", ("#38595b", "#f3ece1"), "plain", 20, 0.60),
    Session("cream-sheet", "val", 201, "#f1d6a4", ("#633e43", "#65949a"), "plain", 31, 0.35),
    Session("blue-felt", "val", 202, "#556993", ("#f3daa9", "#333747"), "grain", 30, 0.55),
    Session("peach-grid", "val", 203, "#dbab8a", ("#76475c", "#ecccac"), "grid", 21, 0.65),
    Session("slate-table", "val", 204, "#697c79", ("#c5dabc", "#465a59"), "grain", 34, 0.75),
    Session("linen-mat", "test", 301, "#e7c9a1", ("#7b4b39", "#3d6a66"), "grain", 28, 0.45),
    Session("navy-sheet", "test", 302, "#45577b", ("#e4d4ab", "#63778f"), "plain", 24, 0.55),
    Session("sage-grid", "test", 303, "#a0b293", ("#305352", "#bcb580"), "grid", 32, 0.70),
    Session("clay-mat", "test", 304, "#a97969", ("#855f57", "#5c4554"), "grain", 38, 0.85),
)
PER_SESSION = {"train": 54, "val": 36, "test": 18}


def render_tile(label: str, session: Session, rng: np.random.Generator) -> Image.Image:
    side = SIZE * SUPERSAMPLE
    difficulty = session.difficulty
    background = Image.new("RGB", (side, side), session.background)
    draw = ImageDraw.Draw(background)
    if session.surface == "grid":
        for start in range(int(rng.integers(0, 30)), side, 34):
            draw.line((start, 0, start, side), fill="#9c9782", width=1)
            draw.line((0, start, side, start), fill="#9c9782", width=1)

    center = rng.uniform(0.41 - 0.05 * difficulty, 0.59 + 0.05 * difficulty, 2) * side
    radius = rng.uniform(0.23, 0.35) * side
    stretch = rng.uniform(0.86 - 0.14 * difficulty, 1.07, 2)
    angle = rng.uniform(0, 2 * math.pi)
    vertices = {"circle": 72, "square": 4, "triangle": 3}[label]
    points = []
    for step in range(vertices):
        direction = angle + step * 2 * math.pi / vertices
        points.append((center[0] + radius * stretch[0] * math.cos(direction),
                       center[1] + radius * stretch[1] * math.sin(direction)))

    shadow = Image.new("L", (side, side), 0)
    ImageDraw.Draw(shadow).polygon([(x + 5, y + 7) for x, y in points], fill=66)
    image = Image.composite(Image.new("RGB", background.size, "#171917"), background,
                            shadow.filter(ImageFilter.GaussianBlur(6)))
    fill = session.inks[int(rng.integers(len(session.inks)))]
    draw = ImageDraw.Draw(image)
    draw.polygon(points, fill=fill)

    # An edge covering part of a card represents a paper slip on the tabletop.
    if rng.random() < 0.5 * difficulty:
        x, y = center
        cut = rng.choice((-1, 1)) * radius * rng.uniform(0.62, 0.90)
        if rng.random() < 0.5:
            edge = x + cut
            box = (0 if cut < 0 else edge, y - radius, edge if cut < 0 else side, y + radius)
        else:
            edge = y + cut
            box = (x - radius, 0 if cut < 0 else edge, x + radius, edge if cut < 0 else side)
        image.paste(background.crop(tuple(map(int, box))), tuple(map(int, box[:2])))

    image = image.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.1, 0.9 + 4.5 * difficulty))))
    pixels = np.array(image, dtype=np.float32)
    axis = np.linspace(-1, 1, side, dtype=np.float32)
    tilt = rng.uniform(0, 2 * math.pi)
    light = axis[:, None] * math.sin(tilt) + axis[None, :] * math.cos(tilt)
    pixels += (light * rng.uniform(3, session.lighting))[:, :, None]
    if session.surface == "grain":
        pixels += (np.sin(axis * 120 + rng.uniform(0, 8)) * 2.5)[:, None, None]
    pixels += rng.normal(0, 2.5 + 10 * difficulty, (side, side, 1)).astype(np.float32)
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def generate() -> None:
    DATA.mkdir(exist_ok=True)
    with (DATA / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("path", "label", "session", "split", "seed"))
        writer.writeheader()
        for session in SESSIONS:
            folder = DATA / "images" / session.name
            folder.mkdir(parents=True, exist_ok=True)
            sequence = list(LABELS) * (PER_SESSION[session.split] // len(LABELS))
            np.random.default_rng(session.seed).shuffle(sequence)
            for index, label in enumerate(sequence, 1):
                seed = session.seed * 1000 + index
                path = folder / f"{index:03d}.jpg"
                render_tile(label, session, np.random.default_rng(seed)).save(path, quality=89)
                writer.writerow({"path": path.relative_to(DATA).as_posix(), "label": label,
                                 "session": session.name, "split": session.split, "seed": seed})
    print("; ".join(f"{split}={sum(s.split == split for s in SESSIONS) * count}"
                    for split, count in PER_SESSION.items()))


def read_split(split: str) -> list[dict[str, str]]:
    with (DATA / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["split"] == split]


def label_sheets(split: str) -> None:
    """Draw reference labels over each image for visual review."""
    rows = read_split(split)
    destination = ROOT / "docs" / "label-audit" / split
    destination.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=16)
    for name in sorted({row["session"] for row in rows}):
        members = [row for row in rows if row["session"] == name]
        sheet = Image.new("RGB", (6 * 132 + 12, 52 + math.ceil(len(members) / 6) * 140), "#edece5")
        draw = ImageDraw.Draw(sheet)
        draw.text((16, 12), f"{split.upper()} / {name} / {len(members)} images", fill="#202c2a", font=font)
        for index, row in enumerate(members):
            x, y = 10 + (index % 6) * 132, 40 + (index // 6) * 140
            with Image.open(DATA / row["path"]) as image:
                sheet.paste(image, (x, y))
            draw.text((x + 3, y + SIZE + 4), f"{Path(row['path']).stem}  {row['label']}",
                      fill="#202c2a", font=font)
        sheet.save(destination / f"{name}.jpg", quality=92)


def open_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "audit"))
    parser.add_argument("--split", choices=(*PER_SESSION,), default="test")
    arguments = parser.parse_args()
    if arguments.action == "generate":
        generate()
    else:
        label_sheets(arguments.split)
