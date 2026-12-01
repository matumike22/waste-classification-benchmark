from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torch import nn
from sklearn.metrics import classification_report
import torch



class WasteImageDataset(Dataset):
    def __init__(self, rows, dataset_dir, class_to_idx):
        self.rows = rows.reset_index(drop=True)
        self.dataset_dir = dataset_dir
        self.class_to_idx = class_to_idx
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        image_path = self.dataset_dir / row["image_path"]

        with Image.open(image_path) as image:
            image_tensor = self.transform(image.convert("RGB"))

        label = self.class_to_idx[row["label"]]
        return image_tensor, label





class WasteCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(48, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.pool = nn.AdaptiveAvgPool2d((2,2))
        self.classifier = nn.Linear(64 * 2 * 2, num_classes)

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


def print_training_summary(history, class_names):
    reports = [
        classification_report(
            targets,
            predictions,
            labels=list(range(len(class_names))),
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        for targets, predictions in history
    ]

    print(f"\nValidation classification report | Mean over {len(reports)} epochs")
    print(f"{'Class':<16} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>8}")

    for name in [*class_names, "macro avg", "weighted avg"]:
        precision = sum(r[name]["precision"] for r in reports) / len(reports)
        recall = sum(r[name]["recall"] for r in reports) / len(reports)
        f1 = sum(r[name]["f1-score"] for r in reports) / len(reports)
        support = int(reports[0][name]["support"])

        print(f"{name:<16} {precision:>10.4f} {recall:>10.4f} "
              f"{f1:>10.4f} {support:>8}")

    mean_accuracy = sum(r["accuracy"] for r in reports) / len(reports)
    print(f"\nMean validation accuracy: {mean_accuracy:.2%}")