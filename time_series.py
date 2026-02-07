# ===============================
# Advanced Time Series Forecasting
# with LSTM + Explainability
# ===============================

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import optuna
from captum.attr import IntegratedGradients

# -------------------------------
# 1. Dataset Generation
# -------------------------------
def generate_dataset(n_steps=1500, seed=42):
    np.random.seed(seed)
    t = np.arange(n_steps)

    trend = 0.01 * t
    seasonality = np.sin(2 * np.pi * t / 50)
    exog1 = np.random.normal(0, 1, n_steps)
    exog2 = np.random.normal(0, 0.5, n_steps)

    target = (
        trend
        + 0.8 * seasonality
        + 0.3 * exog1
        + 0.1 * exog2
        + np.random.normal(0, 0.2, n_steps)
    )

    df = pd.DataFrame({
        "target": target,
        "trend": trend,
        "seasonality": seasonality,
        "exog1": exog1,
        "exog2": exog2
    })

    return df


# -------------------------------
# 2. Preprocessing & Windowing
# -------------------------------
def create_windows(data, lookback):
    X, y = [], []
    for i in range(len(data) - lookback):
        X.append(data[i:i + lookback])
        y.append(data[i + lookback, 0])  # target
    return np.array(X), np.array(y)


def preprocess(df, lookback=30):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df.values)

    X, y = create_windows(scaled, lookback)

    n = len(X)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    return (
        X[:train_end], y[:train_end],
        X[train_end:val_end], y[train_end:val_end],
        X[val_end:], y[val_end:],
        scaler
    )


# -------------------------------
# 3. LSTM Model
# -------------------------------
class LSTMModel(nn.Module):
    def __init__(self, n_features, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out).squeeze()


# -------------------------------
# 4. Training Function
# -------------------------------
def train_model(model, X_train, y_train, X_val, y_val, lr, epochs=20):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32)
    )
    val_ds = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32)
    )

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    preds, true = [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            preds.extend(model(xb).cpu().numpy())
            true.extend(yb.numpy())

    rmse = np.sqrt(np.mean((np.array(preds) - np.array(true)) ** 2))
    return rmse


# -------------------------------
# 5. Hyperparameter Optimization
# -------------------------------
def objective(trial, X_train, y_train, X_val, y_val, n_features):
    hidden_size = trial.suggest_int("hidden_size", 32, 128)
    num_layers = trial.suggest_int("num_layers", 1, 3)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

    model = LSTMModel(n_features, hidden_size, num_layers, dropout)
    return train_model(model, X_train, y_train, X_val, y_val, lr)


# -------------------------------
# 6. Evaluation Metrics
# -------------------------------
def mase(y_true, y_pred, naive):
    return np.mean(np.abs(y_true - y_pred)) / np.mean(np.abs(y_true - naive))


def evaluate(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_test, dtype=torch.float32)).numpy()

    rmse = np.sqrt(np.mean((preds - y_test) ** 2))
    naive = X_test[:, -1, 0]
    mase_score = mase(y_test, preds, naive)

    return rmse, mase_score


# -------------------------------
# 7. Explainability (Integrated Gradients)
# -------------------------------
def explain(model, sample):
    model.eval()
    ig = IntegratedGradients(model)
    sample = torch.tensor(sample, dtype=torch.float32).unsqueeze(0)
    attributions = ig.attribute(sample)
    return attributions.squeeze().detach().numpy()


# -------------------------------
# 8. Main Execution
# -------------------------------
if __name__ == "__main__":
    df = generate_dataset()

    X_train, y_train, X_val, y_val, X_test, y_test, scaler = preprocess(df)

    study = optuna.create_study(direction="minimize")
    study.optimize(
        lambda t: objective(
            t, X_train, y_train, X_val, y_val, X_train.shape[2]
        ),
        n_trials=20
    )

    best = study.best_params

    final_model = LSTMModel(
        n_features=X_train.shape[2],
        hidden_size=best["hidden_size"],
        num_layers=best["num_layers"],
        dropout=best["dropout"]
    )

    train_model(
        final_model,
        X_train,
        y_train,
        X_val,
        y_val,
        best["lr"],
        epochs=30
    )

    rmse, mase_score = evaluate(final_model, X_test, y_test)

    print("Final Test RMSE:", rmse)
    print("Final Test MASE:", mase_score)

    attr = explain(final_model, X_test[0])
    print("Explainability attribution shape:", attr.shape)
