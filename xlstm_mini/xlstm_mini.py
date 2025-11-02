import torch
import torch.nn as nn

class ToyxLSTMCell(nn.Module):
    """
    Minimal 'xLSTM-like' cell for education.
    Adds a tiny matrix-memory influence to a vanilla LSTMCell.
    """
    def __init__(self, input_dim, hidden_dim, lambda_mem=0.98):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm_cell = nn.LSTMCell(input_dim, hidden_dim)
        self.register_buffer("M", torch.zeros(hidden_dim, hidden_dim))
        self.lambda_mem = lambda_mem
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)  # mixes memory into state

    def forward(self, x_t, state):
        h_prev, c_prev = state
        h_t, c_t = self.lstm_cell(x_t, (h_prev, c_prev))
        # EMA update of outer-product memory (buffer: no grads)
        # Batch-safe matrix memory update: average outer product over batch
        with torch.no_grad():
            outer = torch.einsum('bi,bj->ij', h_t.detach(), h_t.detach()) / h_t.size(0)
            self.M.mul_(self.lambda_mem).add_((1 - self.lambda_mem) * outer)

        # small memory influence
        m_sum = self.M.mean(dim=1)
        h_t = h_t + 0.01 * self.proj(m_sum)
        return h_t, c_t
