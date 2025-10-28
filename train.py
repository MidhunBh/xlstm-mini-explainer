"""Quick training loop for the mini xLSTM."""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

# Make the src/ directory importable without installing the package
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT / "src"))

from xlstm_mini import MiniXLSTM, TinyShakespeareDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the mini xLSTM on Tiny Shakespeare")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def collate(batch: Tuple[Tuple[torch.Tensor, torch.Tensor], ...]) -> Tuple[torch.Tensor, torch.Tensor]:
    xs, ys = zip(*batch)
    return torch.stack(xs), torch.stack(ys)


def main() -> None:
    args = parse_args()

    dataset = TinyShakespeareDataset(block_size=args.block_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate)

    model = MiniXLSTM(
        input_size=dataset.vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.layers,
    )
    head = nn.Linear(args.hidden_size, dataset.vocab_size)

    device = torch.device(args.device)
    model.to(device)
    head.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=args.lr)

    for epoch in range(args.epochs):
        total_loss = 0.0
        for step, (x, y) in enumerate(dataloader):
            x = nn.functional.one_hot(x, num_classes=dataset.vocab_size).float().to(device)
            y = y.to(device)

            batch_size, seq_len, _ = x.shape
            state = None
            outputs = []
            for t in range(seq_len):
                logits, state = model(x[:, t, :], state)
                outputs.append(logits)
            logits = torch.stack(outputs, dim=1)
            logits = head(logits)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

            if step % 50 == 0:
                print(f"epoch={epoch} step={step} loss={loss.item():.3f}")

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch} average loss: {avg_loss:.3f}")


if __name__ == "__main__":
    main()
