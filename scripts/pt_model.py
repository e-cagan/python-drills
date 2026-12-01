import torch
import torch.nn as nn
from pt_ds_loader import train_loader


class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),    # (N, 32, 8, 8)
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),   # (N, 64, 8, 8)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),                                            # (N, 64, 4, 4)
            nn.Flatten(),
            nn.Linear(in_features=64*4*4, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=10)
        )

    def forward(self, x: torch.Tensor):
        x_viewed = x.view(x.shape[0], 1, 8, 8)
        return self.network(x_viewed)


if __name__ == '__main__':
    images, labels = next(iter(train_loader))
    model = CustomCNN()
    out = model(images)
    print(out.shape)