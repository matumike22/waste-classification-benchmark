

from pathlib import Path
import cv2
import hashlib
import pandas as pd
from sklearn.model_selection import train_test_split



DATA_DIR = Path(__file__).resolve().parents[2] / "data"

TRASHNET_DIR = DATA_DIR / "trashnet"
REALWASTE_DIR = DATA_DIR / "realwaste"

def find_duplicate_images(dataset_path):
    image_hashes = {}
    for class_dir in sorted(dataset_path.iterdir()):
        if not class_dir.is_dir():
            continue

        for image_path in class_dir.iterdir():
            if not image_path.is_file() or image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue

            # Compute a simple hash based on the image's pixel values
            img_hash = hashlib.sha256(img.tobytes()+str(img.shape).encode()+str(img.dtype).encode()).hexdigest()
            image_hashes.setdefault(img_hash, []).append(image_path)

    return {
        key: paths
        for key, paths in image_hashes.items()
        if len(paths) > 1
    }


def find_corrupt_images(dataset_path):
    corrupt_images = []
    for class_dir in sorted(dataset_path.iterdir()):
        if not class_dir.is_dir():
            continue

        for image_path in class_dir.iterdir():
            if not image_path.is_file() or image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                corrupt_images.append(str(image_path))
    return corrupt_images


def get_excluded_images(corrupted, duplicates):
    excluded = {Path(path) for path in corrupted}

    for paths in duplicates.values():
        paths = sorted(paths)
        classes = {path.parent.name for path in paths}

        if len(classes) > 1:
            excluded.update(paths)
        else:
            excluded.update(paths[1:])

    return excluded


def create_manifest(dataset_path, excluded):
    records = []

    for class_dir in sorted(dataset_path.iterdir()):
        if not class_dir.is_dir():
            continue

        for image_path in sorted(class_dir.iterdir()):
            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            if image_path in excluded:
                continue

            records.append({
                "image_path": image_path.relative_to(dataset_path).as_posix(),
                "label": class_dir.name
            })

    return pd.DataFrame(records)



# splitting the datasets 70% train, 15% validation, 15% test
def split_manifest(manifest):
    train, remaining = train_test_split(
        manifest,
        test_size=0.3,
        stratify=manifest["label"],
        random_state=42,
    )

    val, test = train_test_split(
        remaining,
        test_size=0.5,
        stratify=remaining["label"],
        random_state=42,
    )
    return train, val, test