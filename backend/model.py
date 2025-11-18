# backend/model.py
import torch
import torch.nn as nn
import os

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ConvolutionalNN(nn.Module):
    def __init__(self, num_classes, input_size=128):
        super(ConvolutionalNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        feat_map_size = input_size // 8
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

def load_model(path, num_classes=None, input_size=128):
    # If user saved model.state_dict only, you must know num_classes.
    # If num_classes is None, try to infer by loading a temporary state dict and reading final layer size.
    state = torch.load(path, map_location=device)
    # try to guess num_classes:
    if num_classes is None:
        # attempt to read last Linear weight shape
        for k in state.keys():
            if "dense_layers.6.weight" in k or "dense_layers.6.weight" in k:
                out_features = state[k].shape[0]
                num_classes = out_features
                break
    if num_classes is None:
        raise ValueError("num_classes is required if it cannot be inferred from the state dict.")

    model = ConvolutionalNN(num_classes=num_classes, input_size=input_size)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model

def load_classes(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            classes = [line.strip() for line in f if line.strip()]
        return classes
    return None
