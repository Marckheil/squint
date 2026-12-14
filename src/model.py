"""SmallCNN: 3 conv blocks + linear head (decision 7, spec section 4)."""
import torch.nn as nn


def conv_block(in_ch, out_ch):
    # bias=False because BatchNorm's own shift (beta) makes a conv bias redundant.
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Input (N, 3, 48, 48) -> logits (N, 43). No softmax: CrossEntropyLoss adds it."""

    def __init__(self, num_classes=43, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),    # -> 32 x 24 x 24
            conv_block(32, 64),   # -> 64 x 12 x 12
            conv_block(64, 128),  # -> 128 x 6 x 6
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),         # -> 4608
            nn.Dropout(dropout),
            nn.Linear(128 * 6 * 6, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
