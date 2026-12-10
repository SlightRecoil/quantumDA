from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)

# wine dataset
data = pd.read_csv(Path(__file__).parent / "Data" / "winequality-red.csv").dropna()
X = data.drop(columns="quality")
y = data[["quality"]]

# train / validation / test split (70,20,10)
X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_tv, y_tv, test_size=0.2 / 0.9, random_state=42
)

# feature scaler
scaler = StandardScaler().fit(X_train)


# tensor prep
def prepare(features, labels):
    inputs = torch.tensor(scaler.transform(features), dtype=torch.float32)
    targets = torch.tensor(labels.to_numpy(), dtype=torch.float32)
    return inputs, targets


X_train, y_train = prepare(X_train, y_train)
X_val, y_val = prepare(X_val, y_val)
X_test, y_test = prepare(X_test, y_test)
# batch size: 32
batches = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)

# model
model = nn.Sequential(
    # hidden layer
    nn.Linear(11, 15),
    # ReLU activation function
    nn.ReLU(),
    # output layer
    nn.Linear(15, 1)
)
# MSE loss function
loss_fn = nn.MSELoss()
# Adam optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 200 training passes
for epoch in range(1, 201):
    model.train()
    for inputs, targets in batches:
        optimizer.zero_grad()
        loss = loss_fn(model(inputs), targets)
        loss.backward()
        optimizer.step()

    # training and validation metrics
    if epoch % 10 == 0:
        model.eval()
        with torch.no_grad():
            train_mse = loss_fn(model(X_train), y_train).item()
            val_mse = loss_fn(model(X_val), y_val).item()
        print(f"Epoch {epoch:3d} | train MSE {train_mse:.4f} | val MSE {val_mse:.4f}")

model.eval()
with torch.no_grad():
    # test predictions
    predictions = model(X_test)
    mse = loss_fn(predictions, y_test).item()
    mae = (predictions - y_test).abs().mean().item()

print(f"Test | MSE {mse:.4f} | MAE {mae:.4f}")

# to be done:
# save model and size
# track memory usage
# find inference cost
# all validation metrics per epoch
# all training metrics per epoch