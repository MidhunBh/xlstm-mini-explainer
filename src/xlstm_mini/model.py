"""A minimal xLSTM-inspired recurrent module.

The goal of this module is educational: it demonstrates how the ideas from the
xLSTM paper map on top of the classic LSTM equations without depending on the
original highly-optimized implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor, nn


@dataclass
class MiniXLSTMState:
    """Container for the hidden and cell state."""

    hidden: Tensor
    cell: Tensor


class MiniXLSTMCell(nn.Module):
    """A toy xLSTM-style cell.

    The differences compared to a traditional ``nn.LSTMCell`` are:

    * we inject a trainable *context* vector into every gate, allowing the model
      to learn global information that is shared across sequence positions.
    * we expose the normalization strategy so you can experiment with layer
      normalization vs. none.

    This keeps the code readable while giving you anchors to explore core ideas
    from the original architecture.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        context_size: int = 32,
        layer_norm: bool = True,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.context_size = context_size

        self.input_linear = nn.Linear(input_size, 4 * hidden_size)
        self.hidden_linear = nn.Linear(hidden_size, 4 * hidden_size, bias=False)
        self.context = nn.Parameter(torch.randn(context_size))
        self.context_linear = nn.Linear(context_size, 4 * hidden_size, bias=False)

        if layer_norm:
            self.layer_norm = nn.LayerNorm(4 * hidden_size)
        else:
            self.layer_norm = None

    def forward(
        self,
        x: Tensor,
        state: Optional[MiniXLSTMState],
    ) -> Tuple[Tensor, MiniXLSTMState]:
        if state is None:
            batch_size = x.size(0)
            device = x.device
            hidden = torch.zeros(batch_size, self.hidden_size, device=device, dtype=x.dtype)
            cell = torch.zeros_like(hidden)
        else:
            hidden, cell = state.hidden, state.cell

        gates = self.input_linear(x) + self.hidden_linear(hidden)
        gates = gates + self.context_linear(self.context.expand(x.size(0), -1))

        if self.layer_norm is not None:
            gates = self.layer_norm(gates)

        input_gate, forget_gate, output_gate, candidate = gates.chunk(4, dim=-1)

        input_gate = torch.sigmoid(input_gate)
        forget_gate = torch.sigmoid(forget_gate)
        output_gate = torch.sigmoid(output_gate)
        candidate = torch.tanh(candidate)

        cell = forget_gate * cell + input_gate * candidate
        hidden = output_gate * torch.tanh(cell)

        return hidden, MiniXLSTMState(hidden=hidden, cell=cell)


class MiniXLSTM(nn.Module):
    """Stacked Mini-xLSTM layers with dropout."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        *,
        context_size: int = 32,
        layer_norm: bool = True,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)

        for i in range(num_layers):
            layer_input_size = input_size if i == 0 else hidden_size
            self.layers.append(
                MiniXLSTMCell(
                    layer_input_size,
                    hidden_size,
                    context_size=context_size,
                    layer_norm=layer_norm,
                )
            )

    def forward(
        self,
        x: Tensor,
        state: Optional[Tuple[MiniXLSTMState, ...]] = None,
    ) -> Tuple[Tensor, Tuple[MiniXLSTMState, ...]]:
        outputs = []
        new_states = []
        if state is None:
            state = tuple([None] * len(self.layers))  # type: ignore[assignment]

        for i, (layer, layer_state) in enumerate(zip(self.layers, state)):
            hidden, new_state = layer(x, layer_state)
            x = self.dropout(hidden)
            outputs.append(hidden)
            new_states.append(new_state)

        return outputs[-1], tuple(new_states)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Tuple[MiniXLSTMState, ...]:
        states = []
        for layer in self.layers:
            hidden = torch.zeros(batch_size, layer.hidden_size, device=device, dtype=dtype)
            cell = torch.zeros_like(hidden)
            states.append(MiniXLSTMState(hidden=hidden, cell=cell))
        return tuple(states)
