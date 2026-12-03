from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torch import nn
from sklearn.metrics import classification_report
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class WasteImageDataset(Dataset):
    def __init__(self, rows, dataset_dir, class_to_idx, training=False):
        self.rows = rows.reset_index(drop=True)
        self.dataset_dir = dataset_dir
        self.class_to_idx = class_to_idx
        steps = [transforms.Resize((128, 128))]

        if training:
            steps.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
            ])

        steps.append(transforms.ToTensor())
        self.transform = transforms.Compose(steps)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        image_path = self.dataset_dir / row["image_path"]

        with Image.open(image_path) as image:
            image_tensor = self.transform(image.convert("RGB"))

        label = self.class_to_idx[row["label"]]
        return image_tensor, label

class ResNetBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.layers(x))

class WasteCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            ResNetBlock(16),
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            ResNetBlock(32),

            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

           
            ResNetBlock(64),

            nn.Conv2d(64, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(2),
         
            nn.Conv2d(96, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

        )

        self.pool = nn.AdaptiveAvgPool2d((2,2))
        self.dropout = nn.Dropout(p=0.5)
        self.classifier = nn.Linear(128 * 2 * 2, num_classes)

    def forward(self, images):
        features = self.features(images)
        pooled = self.pool(features).flatten(1)
        return self.classifier(pooled)





#helpers
@torch.no_grad()
def validate_one_epoch(model, val_loader, criterion):
    model.eval()
    
    total_loss = 0.0
    total_weight = 0.0
    correct = 0
    total_images = 0
    targets, predictions = [], []

    for images, labels in val_loader:
        logits = model(images)
        batch_size = labels.size(0)
        batch_weight = (
            batch_size if criterion.weight is None
            else criterion.weight[labels].sum().item()
        )

        total_loss += criterion(logits, labels).item() * batch_weight
        total_weight += batch_weight
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total_images += batch_size
        targets.extend(labels.tolist())
        predictions.extend(logits.argmax(dim=1).tolist())

    return total_loss / total_weight, correct / total_images, targets, predictions


def print_training_summary(history, class_names, best_epoch):

    targets, predictions = history[best_epoch - 1]
    print(f"\nBest checkpoint validation report | Epoch {best_epoch} |Data Augmentation: True")
    print(classification_report(
        targets,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0,
    ))


def save_model( path, class_to_idx, best_epoch, best_state, best_macro_f1):
    checkpoint_path =path
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": best_state,
            "class_to_idx": class_to_idx,
            "epoch": best_epoch,
            "validation_macro_f1": best_macro_f1,
        },
        checkpoint_path,
    )

    print(f"Saved best model checkpoint to {checkpoint_path} | Epoch {best_epoch} | Macro F1 {best_macro_f1:.4f}")