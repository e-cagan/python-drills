import torch
import torch.nn as nn


def train_one_epoch(model: nn.Module, loader: torch.utils.data.DataLoader, optimizer: torch.optim.Optimizer, loss_fn, device: str):
    """Trains the pytorch model for one epoch."""
    
    model.train()
    running_loss = 0.0
    correct = 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)

        loss.backward()
        optimizer.step()

        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()

        running_loss += loss.item() * inputs.size(0)

    return running_loss / len(loader.dataset), correct / len(loader.dataset)


def validate(model: nn.Module, loader: torch.utils.data.DataLoader, loss_fn, device: str):
    """Evaluates the pytorch model."""
    
    model.eval()
    running_loss = 0.0
    correct = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss = loss_fn(outputs, targets)

            preds = outputs.argmax(dim=1)

            running_loss += loss.item() * inputs.size(0)
            correct += (preds == targets).sum().item()

    return running_loss / len(loader.dataset), correct / len(loader.dataset)