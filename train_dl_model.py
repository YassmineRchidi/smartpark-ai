import os
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class OccupancyPredictorMLP(nn.Module):
    def __init__(self, input_dim=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def generate_data(n=6000):
    rng = np.random.default_rng(42)
    hour = rng.uniform(0, 24, n)
    is_weekend = rng.integers(0, 2, n)
    occ_now = rng.uniform(0.05, 0.98, n)
    event_factor = rng.uniform(0.0, 1.0, n)
    rain = rng.uniform(0.0, 1.0, n)
    rush = np.exp(-((hour - 8.5) / 2.0) ** 2) + np.exp(-((hour - 18.0) / 2.2) ** 2)
    occ_30m = np.clip(
        0.65 * occ_now + 0.22 * rush * (1 - 0.5 * is_weekend) + 0.12 * event_factor + 0.05 * rain,
        0.02,
        0.99,
    )
    X = np.column_stack([hour / 24.0, is_weekend, occ_now, event_factor, rain])
    return X, occ_30m


def train():
    os.makedirs("models", exist_ok=True)
    X, y = generate_data()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_tr_s = torch.tensor(scaler.fit_transform(X_tr), dtype=torch.float32)
    X_te_s = torch.tensor(scaler.transform(X_te), dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    y_te_t = torch.tensor(y_te, dtype=torch.float32)

    model = OccupancyPredictorMLP()
    opt = optim.Adam(model.parameters(), lr=0.005)
    loss_fn = nn.MSELoss()
    for _ in range(90):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(X_tr_s), y_tr_t)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        mae = torch.abs(model(X_te_s) - y_te_t).mean().item()
    print(f"MAE test (occupancy): {mae:.4f}")
    torch.save(model.state_dict(), "models/occupancy_mlp.pth")
    joblib.dump(scaler, "models/occ_scaler.pkl")


if __name__ == "__main__":
    train()
