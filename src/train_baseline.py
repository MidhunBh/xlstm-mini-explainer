import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def make_dummy_data(T=2000, seq_len=24):
    import numpy as np
    t = np.arange(T)
    x = np.sin(2*np.pi*t/50.0) + 0.3*np.random.randn(T)
    X, Y = [], []
    for i in range(T - seq_len - 1):
        X.append(x[i:i+seq_len])
        Y.append(x[i+seq_len])
    X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)
    Y = torch.tensor(Y, dtype=torch.float32).unsqueeze(-1)
    return X, Y

def train_lstm():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, Y = make_dummy_data()
    ds = TensorDataset(X, Y)
    dl = DataLoader(ds, batch_size=64, shuffle=True)

    model = nn.LSTM(input_size=1, hidden_size=64, batch_first=True).to(device)
    head = nn.Linear(64, 1).to(device)
    opt = torch.optim.Adam(list(model.parameters())+list(head.parameters()), lr=1e-3)
    loss_fn = nn.MSELoss()

    for epoch in range(3):  # quick sanity run
        total = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            out, _ = model(xb)
            pred = head(out[:, -1, :])
            loss = loss_fn(pred, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * xb.size(0)
        print(f"epoch {epoch+1}: train_mse={total/len(ds):.4f}")

if __name__ == "__main__":
    train_lstm()
