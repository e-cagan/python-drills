import os
import math
import torch
import torch.nn as nn
import torch.optim as optim

from pt_model import CustomCNN
from pt_ds_loader import train_loader, val_loader
from pt_train_eval import train_one_epoch, validate


if __name__ == '__main__':
    EPOCHS = 20
    PATIENCE = 5
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CustomCNN().to(device)
    loss_fn = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    start_epoch = 0
    best_val_acc = -math.inf
    counter = 0

    if os.path.exists('checkpoints/checkpoint.pt'):
        checkpoint = torch.load('checkpoints/checkpoint.pt', map_location=device)
        start_epoch = checkpoint['Epochs']
        model.load_state_dict(checkpoint['Model'])
        optimizer.load_state_dict(checkpoint['Optimizer'])
        best_val_acc = checkpoint['Validation Accuracy']

    for epoch in range(start_epoch, EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss, val_acc = validate(model, val_loader, loss_fn, device)

        print(f"Epoch: {epoch + 1} | Train Loss: {train_loss} | Train Accuracy: {train_acc} | Validation Loss: {val_loss} | Validation Accuracy: {val_acc}")
        
        checkpoint = {
            'Epochs': epoch + 1,
            'Model': model.state_dict(),
            'Optimizer': optimizer.state_dict(),
            "Train Loss": train_loss,
            "Train Accuracy": train_acc,
            "Validation Loss": val_loss,
            "Validation Accuracy": val_acc
        }
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            counter = 0
            torch.save(checkpoint, 'checkpoints/checkpoint.pt')
            print("Checkpoint saved to 'checkpoints/checkpoint.pt'.")
        else:
            counter += 1
            if counter >= PATIENCE:
                print("Early stopping...")
                break