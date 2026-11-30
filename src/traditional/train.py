from pathlib import Path
from time import perf_counter
from tqdm import tqdm
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.svm import SVC
import joblib

from scripts.experiment_logging import log_experiment
from src.common.dataset import TRASHNET_DIR, REALWASTE_DIR
from src.traditional.features import (
    build_features,
    create_kMeans_clusters,
    extract_sift_descriptors,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRASHNET_SPLITS_PATH = PROJECT_ROOT / "manifests" / "trashnet_splits.csv"
REALWASTE_SPLITS_PATH= PROJECT_ROOT / "manifests" / "realwaste_splits.csv"


def train_trashnet():
    started = perf_counter()
    splits = pd.read_csv(TRASHNET_SPLITS_PATH)
    train_rows = splits.loc[splits["split"] == "train"]
    val_rows = splits.loc[splits["split"] == "val"]

    sift = cv2.SIFT_create()
    rng = np.random.default_rng(42)
    max_per_image = 300
    descriptor_batches = []

    for relative_path in tqdm( train_rows["image_path"], desc="Collecting SIFT descriptors",unit="image"):
        image_path = TRASHNET_DIR / relative_path
        descriptors = extract_sift_descriptors(image_path, sift)["descriptors"]

        if len(descriptors) == 0:
            continue

        if len(descriptors) > max_per_image:
            indices = rng.choice(
                len(descriptors), size=max_per_image, replace=False
            )
            descriptors = descriptors[indices]

        descriptor_batches.append(descriptors)

    if not descriptor_batches:
        raise ValueError("No SIFT descriptors found in the vocabulary training images.")

    

    descriptor_pool = np.vstack(descriptor_batches)
    kmeans = create_kMeans_clusters(
        descriptor_pool, cluster_count=50, random_state=42, n_init=10
    )
    print(f"Vocabulary created with {kmeans.n_clusters} visual words.")

    # Encode all training and validation images with the same vocabulary.
    X_train, y_train = build_features(train_rows, TRASHNET_DIR, kmeans)
    X_val, y_val = build_features(val_rows, TRASHNET_DIR, kmeans)

    print('no of Images in training set:', len(X_train))
    print('no of Images in validation set:', len(X_val))
    X_train_weighted = X_train.copy()
    X_val_weighted = X_val.copy()

    colour_weight = 2.0

    X_train_weighted[:, kmeans.n_clusters:] *= colour_weight
    X_val_weighted[:, kmeans.n_clusters:] *= colour_weight

    
    svm = SVC(kernel="rbf", gamma="scale", class_weight="balanced", C=100)
    svm.fit(X_train_weighted, y_train)
    val_predictions = svm.predict(X_val_weighted)

    print(f"\nRBF SVM | Colour weight=2.0 | C=100")
    print(classification_report(y_val, val_predictions, digits=4, zero_division=0))

    print(f"Total runtime: {perf_counter() - started:.1f} seconds")
    print('Encodeimage square root normalization and Added a color histogram')

    model_path = PROJECT_ROOT / "models" / "traditional" / "trashnet.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {"kmeans": kmeans, "svm": svm, "colour_weight": colour_weight},
        model_path,
    )
    print(f"Saved model to {model_path}")



def train_realWaste():
    started = perf_counter()
    splits = pd.read_csv(REALWASTE_SPLITS_PATH)
    train_rows = splits.loc[splits["split"] == "train"]
    val_rows = splits.loc[splits["split"] == "val"]

    sift = cv2.SIFT_create()
    rng = np.random.default_rng(42)
    max_per_image = 300
    descriptor_batches = []

    for relative_path in tqdm( train_rows["image_path"], desc="Collecting SIFT descriptors",unit="image"):
        image_path = REALWASTE_DIR / relative_path
        descriptors = extract_sift_descriptors(image_path, sift)["descriptors"]

        if len(descriptors) == 0:
            continue

        if len(descriptors) > max_per_image:
            indices = rng.choice(
                len(descriptors), size=max_per_image, replace=False
            )
            descriptors = descriptors[indices]

        descriptor_batches.append(descriptors)

    if not descriptor_batches:
        raise ValueError("No SIFT descriptors found in the vocabulary training images.")

    

    descriptor_pool = np.vstack(descriptor_batches)
    kmeans = create_kMeans_clusters(
        descriptor_pool, cluster_count=50, random_state=42, n_init=10
    )
    print(f"Vocabulary created with {kmeans.n_clusters} visual words.")

    # Encode all training and validation images with the same vocabulary.
    X_train, y_train = build_features(train_rows, REALWASTE_DIR, kmeans)
    X_val, y_val = build_features(val_rows, REALWASTE_DIR, kmeans)

    print('no of Images in training set:', len(X_train))
    print('no of Images in validation set:', len(X_val))
    X_train_weighted = X_train.copy()
    X_val_weighted = X_val.copy()

    colour_weight = 2.0

    X_train_weighted[:, kmeans.n_clusters:] *= colour_weight
    X_val_weighted[:, kmeans.n_clusters:] *= colour_weight

    
    svm = SVC(kernel="rbf", gamma="scale", class_weight="balanced", C=100)
    svm.fit(X_train_weighted, y_train)
    val_predictions = svm.predict(X_val_weighted)

    print(f"\nRBF SVM | Colour weight=2.0 | C=100")
    print(classification_report(y_val, val_predictions, digits=4, zero_division=0))

    print(f"Total runtime: {perf_counter() - started:.1f} seconds")
    print('Encodeimage square root normalization and Added a color histogram')

    model_path = PROJECT_ROOT / "models" / "traditional" / "realwaste.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {"kmeans": kmeans, "svm": svm, "colour_weight": colour_weight},
        model_path,
    )
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    log_experiment("traditional", "realwaste")(train_realWaste)()
