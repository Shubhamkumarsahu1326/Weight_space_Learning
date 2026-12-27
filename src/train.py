import torch
if not hasattr(torch.jit, 'script'):
    torch.jit.script = lambda fn=None, *args, **kwargs: fn if fn is not None else (lambda f: f)

import os
import torch.nn as nn
from torch_geometric.loader import DataLoader
from scipy.stats import kendalltau
from src.dataset import SmallCNNZooGraphDataset
from src.model import WeightSpaceGNN

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on: {device}")

    weights_path = 'data/mnist/weights.npy'
    metrics_path = 'data/mnist/metrics.csv'

    # final_only=True loads ~30,000 unique trained CNNs (24k train / 6k val) with zero checkpoint leakage
    train_ds = SmallCNNZooGraphDataset(weights_path, metrics_path, split='train', final_only=True)
    val_ds = SmallCNNZooGraphDataset(weights_path, metrics_path, split='val', final_only=True)
    print(f"Loaded {len(train_ds)} train models and {len(val_ds)} val models.")

    # num_workers=0 keeps RAM usage low on Windows
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)

    model = WeightSpaceGNN(hidden_dim=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()

    os.makedirs('checkpoints', exist_ok=True)
    best_tau = -1.0

    for epoch in range(1, 16):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            preds = model(batch)
            loss = criterion(preds, batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.num_graphs

        # Validation: MSE + Kendall's Tau
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                preds = model(batch)
                val_loss += criterion(preds, batch.y).item() * batch.num_graphs
                val_preds.append(preds.cpu())
                val_targets.append(batch.y.cpu())

        val_preds = torch.cat(val_preds).numpy()
        val_targets = torch.cat(val_targets).numpy()
        tau, _ = kendalltau(val_targets, val_preds)

        train_mse = total_loss / len(train_ds)
        val_mse = val_loss / len(val_ds)

        # Save checkpoint if Kendall's Tau improves
        saved_flag = ""
        if tau > best_tau:
            best_tau = tau
            torch.save(model.state_dict(), 'checkpoints/best_gnn.pt')
            saved_flag = " [Saved Best]"

        print(f"Epoch {epoch:02d} | Train MSE: {train_mse:.4f} | Val MSE: {val_mse:.4f} | Val Tau: {tau:.4f}{saved_flag}")

if __name__ == '__main__':
    train()
