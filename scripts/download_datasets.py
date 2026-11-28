
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import shutil


DATA_DIR = Path(__file__).resolve().parents[1] / "data"

DATASETS = {
    "trashnet": {
        "url": "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip",
        "folder": "dataset-resized",
        "expected_images": 2527,
    },
    "realwaste": {
        "url": "https://archive.ics.uci.edu/static/public/908/realwaste.zip",
        "folder": "RealWaste",
        "expected_images": 4752,
    },
}


def count_images(directory):
    return sum(
        1 for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and not path.name.startswith(".")
    )


def download_progress(blocks, block_size, total_size):
    if total_size > 0:
        percentage = min(blocks * block_size / total_size * 100, 100)
        print(f"\rDownloading: {percentage:.1f}%", end="", flush=True)


def download_dataset(name, config):
    destination = DATA_DIR / name
    expected = config["expected_images"]

    # Skip datasets that have already been downloaded.
    if destination.exists():
        if count_images(destination) == expected:
            print(f"{name}: already downloaded.")
            return

        raise RuntimeError(
            f"{destination} exists but has an unexpected image count. "
            "Inspect or remove it before retrying."
        )

    print(f"\nDownloading {name}...")

    with TemporaryDirectory(dir=DATA_DIR) as temp:
        temp_path = Path(temp)
        zip_path = temp_path / f"{name}.zip"
        extract_path = temp_path / "extracted"

        # Download archive.
        urlretrieve(
            config["url"],
            zip_path,
            reporthook=download_progress,
        )

        # Extract archive.
        print("\nExtracting...")
        with ZipFile(zip_path, "r") as archive:
            archive.extractall(extract_path)

        # Locate the dataset folder containing class folders
        candidates = [
            path for path in extract_path.rglob(config["folder"])
            if path.is_dir() and "__MACOSX" not in path.parts
        ]

        source = next(
            (path for path in candidates
             if count_images(path) == expected),
            None,
        )

        if source is None:
            raise RuntimeError(
                f"{name}: expected dataset folder or image count not found."
            )

        # Move verified dataset into its final location
        shutil.move(str(source), str(destination))

    print(f"{name}: successfully downloaded.")
    print(f"Images: {count_images(destination)}")
    print(f"Location: {destination}")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for name, config in DATASETS.items():
        download_dataset(name, config)

    print("\nAll datasets are ready.")


if __name__ == "__main__":
    main()



