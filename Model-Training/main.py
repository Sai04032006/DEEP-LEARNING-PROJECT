# main.py
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset
import albumentations as A
from albumentations.pytorch import ToTensorV2  # not used, ok to keep
import random
print("CUDA Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))

# ---------- ATS wrapper to let ImageFolder use albumentations ----------
class ATS:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, img):
        # img is a PIL image from ImageFolder
        image = np.array(img)                       # H x W x C, uint8
        augmented = self.transform(image=image)     # dict from albumentations
        out = augmented['image']

        # If already a torch tensor
        if isinstance(out, torch.Tensor):
            return out.float()

        # otherwise numpy -> convert to float CHW
        if isinstance(out, np.ndarray):
            if out.dtype == np.uint8:
                out = out.astype(np.float32) / 255.0
            else:
                out = out.astype(np.float32)
            if out.ndim == 2:                       # grayscale -> 3 channels
                out = np.stack([out] * 3, axis=-1)
            out = np.transpose(out, (2, 0, 1))      # CHW
            return torch.from_numpy(out).float()

        raise TypeError(f"Unexpected augmentation output type: {type(out)}")

# ---------------- Data preprocessing (single folder -> automatic split) ----------------
def preprocess(path, batch_size=8, img_size=128, train_ratio=0.8, seed=42):
    # transforms
    train_transforms = A.Compose([
        A.Resize(height=256, width=256),
        A.RandomResizedCrop(size=(img_size, img_size), scale=(0.9, 1.0)),
        A.Affine(translate_percent=(0.05, 0.05), rotate=5, scale=(0.95, 1.05), p=0.7),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
        A.CLAHE(clip_limit=2.0, p=0.5),
        A.GaussNoise(var_limit=(10, 50), p=0.5),
        A.CoarseDropout(max_holes=1, max_height=16, max_width=16, p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    val_transforms = A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    dataset_train_view = ImageFolder(root=path, transform=ATS(train_transforms))
    dataset_val_view   = ImageFolder(root=path, transform=ATS(val_transforms))
    classes = dataset_train_view.classes

    num_samples = len(dataset_train_view)
    if num_samples == 0:
        raise RuntimeError(f"No images found in {path}. Make sure class subfolders exist (e.g. {path}/cat/*.jpg).")

    g = torch.Generator()
    g.manual_seed(seed)
    indices = torch.randperm(num_samples, generator=g).tolist()
    n_train = int(train_ratio * num_samples)
    train_idx = indices[:n_train]
    val_idx   = indices[n_train:]

    train_dataset = Subset(dataset_train_view, train_idx)
    val_dataset   = Subset(dataset_val_view, val_idx)

    use_cuda = torch.cuda.is_available()
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  pin_memory=use_cuda)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, pin_memory=use_cuda)

    return train_loader, val_loader, classes


# ---------------- Model ----------------
class ConvolutionalNN(nn.Module):
    def __init__(self, num_classes, input_size=128):
        super(ConvolutionalNN, self).__init__()
        # standard 2x2 pooling to reason about sizes
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),   # 128 -> 64

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),   # 64 -> 32

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),   # 32 -> 16
        )

        feat_map_size = input_size // (2 * 2 * 2)  # three 2x2 pools => /8
        flattened = 64 * feat_map_size * feat_map_size

        self.dense_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened, 512),
            nn.ReLU(),
            nn.Dropout(p=0.3),

            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(p=0.3),

            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.dense_layers(x)
        return x

# ---------------- Training & Evaluation ----------------
def train(model, train_loader, optimizer, criterion, device, epochs=10):
    model.to(device)
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(output, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        accuracy = 100.0 * (correct / total) if total > 0 else 0.0
        print(f'Epoch [{epoch+1}/{epochs}]  Loss: {running_loss/len(train_loader):.4f}  Acc: {accuracy:.2f}%')

def evaluate(model, test_loader, criterion, device):
    model.to(device)
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            loss = criterion(output, labels)

            running_loss += loss.item()
            _, predicted = torch.max(output, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    accuracy = 100.0 * (correct / total) if total > 0 else 0.0
    print(f'Test Loss: {running_loss/len(test_loader):.4f}  Test Acc: {accuracy:.2f}%')

# ---------------- Main ----------------
def main():
    # dataset root should contain class subfolders directly:
    # ds/dolphin/*.jpg, ds/shark/*.jpg, etc.
    path = r"C:\DEEP LEARNING--2\data"           # <-- put your data here
    batch_size = 8
    epochs = 10
    lr = 1e-5
    input_size = 128
    train_ratio = 0.8
    seed = 42

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_loader, test_loader, classes = preprocess(path, batch_size=batch_size, img_size=input_size,
                                                   train_ratio=train_ratio, seed=seed)

    print("Classes:", classes)
    print("Train batches:", len(train_loader), "Val batches:", len(test_loader))

    model = ConvolutionalNN(num_classes=len(classes), input_size=input_size).to(device)
    print(model)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    print("Starting training...")
    train(model, train_loader, optimizer, criterion, device, epochs=epochs)

    print("Evaluating on validation set...")
    evaluate(model, test_loader, criterion, device)

    # optionally save
    torch.save(model.state_dict(), "cnn_model.pth")
    print("Model saved to cnn_model.pth")

if __name__ == "__main__":
    main()
