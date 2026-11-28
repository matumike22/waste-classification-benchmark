from src.common.dataset import REALWASTE_DIR, TRASHNET_DIR, create_manifest, find_duplicate_images,get_excluded_images, find_corrupt_images, split_manifest
from pathlib import Path
import pandas as pd

MANIFEST_DIR = Path(__file__).resolve().parents[1] / "manifests"

def create_manifest_files():
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    trashnet_excluded = get_excluded_images(
        find_corrupt_images(TRASHNET_DIR),
        find_duplicate_images(TRASHNET_DIR)
    )
    trashnet_manifest = create_manifest(TRASHNET_DIR, trashnet_excluded)
    trashnet_manifest.to_csv(MANIFEST_DIR / "trashnet_manifest.csv", index=False)

    train, val, test = split_manifest(trashnet_manifest)

    trashnet_splits = pd.concat(
        [
            train.assign(split="train"),
            val.assign(split="val"),
            test.assign(split="test"),
        ],
        ignore_index=True,
    )

    trashnet_splits.to_csv(MANIFEST_DIR / "trashnet_splits.csv", index=False)
    print(trashnet_splits["split"].value_counts())

    realwaste_excluded = get_excluded_images(
        find_corrupt_images(REALWASTE_DIR),
        find_duplicate_images(REALWASTE_DIR)
    )
    realwaste_manifest = create_manifest(REALWASTE_DIR, realwaste_excluded)
    realwaste_manifest.to_csv(MANIFEST_DIR / "realwaste_manifest.csv", index=False)

    train, val, test = split_manifest(realwaste_manifest)
    realwaste_splits = pd.concat(
        [
            train.assign(split="train"),
            val.assign(split="val"),
            test.assign(split="test"),
        ],
        ignore_index=True,
    )
    realwaste_splits.to_csv(MANIFEST_DIR / "realwaste_splits.csv", index=False)
    print(realwaste_splits["split"].value_counts())


if __name__ == "__main__":
    create_manifest_files()