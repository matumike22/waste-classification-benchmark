from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report

from src.common.dataset import TRASHNET_DIR, REALWASTE_DIR
from src.traditional.features import build_features

from scripts.experiment_logging import log_experiment


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRASHNET_MODEL_PATH = PROJECT_ROOT / "models" / "traditional" / "trashnet.joblib"
REALWASTE_MODEL_PATH = PROJECT_ROOT / "models" / "traditional" / "realwaste.joblib"

TRASHNET_SPLITS_PATH = PROJECT_ROOT / "manifests" / "trashnet_splits.csv"
REALWASTE_SPLITS_PATH = PROJECT_ROOT / "manifests" / "realwaste_splits.csv"



def test_model(model_path, dir_path, splits_path):
    model = joblib.load(model_path)
    kmeans = model["kmeans"]

    splits = pd.read_csv(splits_path)
    test_rows = splits.loc[splits["split"] == "test"]

    X_test, y_test = build_features(test_rows, dir_path, kmeans)
    X_test[:, kmeans.n_clusters:] *= model["colour_weight"]

    predictions = model["svm"].predict(X_test)
    print(classification_report(y_test, predictions, digits=4, zero_division=0))


if __name__ == "__main__":
    # log_experiment("traditional", "trashnet-test")(test_model)(TRASHNET_MODEL_PATH,TRASHNET_DIR, TRASHNET_SPLITS_PATH )
    log_experiment("traditional", "realwaste-test")(test_model)(REALWASTE_MODEL_PATH, REALWASTE_DIR, REALWASTE_SPLITS_PATH)