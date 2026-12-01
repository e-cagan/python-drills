import torch

from pt_model import CustomCNN
from pt_ds_loader import X_val, y_val


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CustomCNN().to(device)
    checkpoint = torch.load('checkpoints/checkpoint.pt', map_location=device)

    model.load_state_dict(checkpoint['Model'])
    model.eval()

    random_idx = torch.randint(low=0, high=len(X_val), size=(1,))
    X_random = X_val[random_idx.item()]
    label = y_val[random_idx.item()]

    X = X_random / 16
    X = torch.tensor(X, dtype=torch.float32).to(device)
    X = X.unsqueeze(0)

    with torch.inference_mode():
        logits = model(X)
        probs = torch.softmax(logits, dim=1)
        values, indices = torch.topk(probs, 5)
        print(f"Values: {values} | Indices: {indices} | Real Label: {label}")