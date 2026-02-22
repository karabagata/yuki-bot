import torch
import torch.nn as nn


class ValueNetwork(nn.Module):
    """CNN value network: maps a board position to white's win probability.

    Input:  (batch, 18, 8, 8)  — 18 binary planes per the encoder spec
    Output: (batch, 1)         — win probability for white in [0, 1]
    """

    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            # 3×3 convs — receptive field covers full board by layer 3
            nn.Conv2d(18,  64,  kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64,  128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            # 1×1 bottleneck: 128 → 64 channels before the flatten
            nn.Conv2d(128, 64,  kernel_size=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )

        self.head = nn.Sequential(
            nn.Flatten(),            # (batch, 64 * 8 * 8) = (batch, 4096)
            nn.Linear(4096, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x))
