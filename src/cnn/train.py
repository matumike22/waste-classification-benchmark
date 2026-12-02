from copy import deepcopy
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
import numpy as np
from torch import nn, sqrt
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm

from scripts.experiment_logging import log_experiment
from src.cnn.features import WasteCNN, WasteImageDataset, validate_one_epoch, print_training_summary, save_model
from src.common.dataset import TRASHNET_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRASHNET_SPLITS_PATH = PROJECT_ROOT / "manifests" / "trashnet_splits.csv"


def train_one_epoch(model, train_loader, criterion, optimizer):
    model.train()
    total_loss = 0.0
    total_images = 0

    for images, labels in train_loader:
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_images += batch_size

    return total_loss / total_images

def train_trashnet_cnn():
    torch.manual_seed(42)
    timer_start = perf_counter()

    batch_size = 32
    learning_rate = 0.0003
    n_epochs = 50

    splits = pd.read_csv(TRASHNET_SPLITS_PATH)
    train_rows = splits.loc[splits["split"] == "train"]

    class_names = sorted(train_rows["label"].unique())
    class_to_idx = {name: index for index, name in enumerate(class_names)}

    train_dataset = WasteImageDataset(train_rows, TRASHNET_DIR, class_to_idx, training=True)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_rows = splits.loc[splits["split"] == "val"]
    val_dataset = WasteImageDataset(val_rows, TRASHNET_DIR, class_to_idx)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = WasteCNN(num_classes=len(class_names)).to("cpu")
    class_counts = train_rows["label"].value_counts().reindex(class_names)
    power = 0.5
    class_weights = (len(train_rows) / (len(class_names) * class_counts)) ** power

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights.to_numpy(), dtype=torch.float32)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=n_epochs,eta_min=0.00003)


    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(
        f"TrashNet CNN | CPU | {trainable_params:,} params | "
        f"Adam lr={learning_rate:g} with CosineAnnealingLR | "
        f"batch={batch_size} | epochs={n_epochs}"
    )

    history = []
    class_ids = list(range(len(class_names)))
    best_macro_f1 = -1.0

    for epoch in tqdm(range(1, n_epochs + 1), desc="Training", unit="epoch"):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_accuracy, targets, predictions = validate_one_epoch(
            model, val_loader, criterion
        )
        history.append((targets, predictions))
        macro_f1 = f1_score(
            targets, predictions, labels=class_ids, average="macro", zero_division=0
        )
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        scheduler.step()

        print(
            f"Epoch {epoch:02d}/{n_epochs} | "
            f"Train loss {train_loss:.4f} | Val loss {val_loss:.4f} | "
            f"Val accuracy {val_accuracy:.2%}"
        )
    model_path = PROJECT_ROOT / "models" / "cnn" / "trashnet_best.pt"
    save_model(model_path, class_to_idx, best_epoch, best_state, best_macro_f1)
    print_training_summary(history, class_names, best_epoch)
    print(f"Training completed in : {(perf_counter() - timer_start) / 60:.2f} mins")



if __name__ == "__main__":
    log_experiment("cnn", "trashnet")(train_trashnet_cnn)()
