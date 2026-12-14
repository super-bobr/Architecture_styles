"""Inventory, deduplication and reproducible train/validation/test splits."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import os

from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.model_selection import train_test_split

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def open_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def dataset_root(path):
    """Locate the level containing the style folders, even under a wrapper folder."""
    path = Path(path).resolve()
    # Preserve long Kaggle filenames on Windows without changing system settings.
    if os.name == "nt" and len(path.drive) == 2 and path.drive.endswith(":"):
        path = Path("\\\\?\\" + str(path))
    if not path.is_dir():
        raise ValueError(f"Data directory does not exist: {path}")
    class_dirs = defaultdict(set)
    for file in path.rglob("*"):
        if (file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
                and all(not part.startswith(".") and part != "__MACOSX"
                        for part in file.relative_to(path).parts)
                and file.parent != path):
            class_dirs[file.parent.parent].add(file.parent)
    candidates = [folder for folder, classes in class_dirs.items() if len(classes) >= 2]
    if not candidates:
        raise ValueError(f"Expected at least two folders with style images in {path}")
    return min(candidates, key=lambda p: (-len(class_dirs[p]), len(p.parts), str(p)))


def scan_images(root):
    hashes = defaultdict(list)
    rejected = []
    counts = Counter()
    for path in sorted(root.glob("*/*")):
        relative = path.relative_to(root)
        if (not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS
                or any(part.startswith(".") or part == "__MACOSX" for part in relative.parts)):
            continue
        label = relative.parts[0]
        counts[label] += 1
        try:
            image = open_image(path)
            digest = sha256(f"{image.width}x{image.height}:".encode())
            digest.update(image.tobytes())
        except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as error:
            rejected.append({"file": relative.as_posix(), "reason": f"unreadable: {error}"})
            continue
        hashes[digest.hexdigest()].append((relative.as_posix(), label))

    samples = []
    for group in hashes.values():
        conflict = len({label for _, label in group}) > 1
        if not conflict:
            samples.append(group[0])
        for file, _ in group if conflict else group[1:]:
            rejected.append({"file": file, "reason": "label conflict" if conflict else f"duplicate of {group[0][0]}"})
    return sorted(samples), rejected, counts


def make_splits(samples, seed):
    if len({label for _, label in samples}) < 2:
        raise ValueError("At least two styles must remain after cleaning")
    try:
        labels = [label for _, label in samples]
        train, holdout = train_test_split(samples, test_size=0.30, random_state=seed, stratify=labels)
        valid, test = train_test_split(holdout, test_size=0.50, random_state=seed,
                                       stratify=[label for _, label in holdout])
    except ValueError as error:
        raise ValueError("Every style needs sufficient unique photos for three splits") from error
    splits = {"train": train, "validation": valid, "test": test}
    for subset, rows in splits.items():
        missing = sorted(set(labels) - {label for _, label in rows})
        if missing:
            raise ValueError(f"Styles missing from {subset}: {', '.join(missing)}")
    return splits

