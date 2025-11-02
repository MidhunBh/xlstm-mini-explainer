import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from xlstm_mini.xlstm_mini import ToyxLSTMCell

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

class ToyxLSTMModel(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=64):
        super().__init__()
        self.cell = ToyxLSTMCell(input_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        batch, seq_len, _ = x.size()
        device = x.device
        h = torch.zeros(batch, self.cell.hidden_dim, device=device)
        c = torch.zeros(batch, self.cell.hidden_dim, device=device)
        for t in range(seq_len):
            h, c = self.cell(x[:, t, :], (h, c))
        return self.head(h)

def train_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, Y = make_dummy_data()
    ds = TensorDataset(X, Y)
    dl = DataLoader(ds, batch_size=64, shuffle=True)
    model = ToyxLSTMModel().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for epoch in range(3):
        total = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * xb.size(0)
        print(f"epoch {epoch+1}: train_mse={total/len(ds):.4f}")

if __name__ == "__main__":
    train_model()
