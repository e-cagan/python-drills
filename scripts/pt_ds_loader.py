import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_digits


X, y = load_digits(return_X_y=True)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=0)


class CustomDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        super().__init__()
        self.images = torch.tensor(images, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img, label = self.images[idx], self.labels[idx]

        if self.transform is not None:
            img = self.transform(img)

        return img, label


train_loader = DataLoader(CustomDataset(X_train, y_train, transform=lambda x: x / 16), batch_size=32, shuffle=True)
val_loader = DataLoader(CustomDataset(X_val, y_val, transform=lambda x: x / 16), batch_size=32, shuffle=False)