"""Utility helpers for loading tiny character datasets."""

from __future__ import annotations

import pathlib
from typing import Tuple

import requests
import torch
from torch.utils.data import Dataset

_TINY_SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def _download(url: str, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    path.write_text(response.text)


class TinyShakespeareDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    """Character-level language modeling dataset."""

    def __init__(self, root: str = "./data", block_size: int = 128) -> None:
        self.block_size = block_size
        root_path = pathlib.Path(root)
        self.file_path = root_path / "tiny_shakespeare.txt"
        if not self.file_path.exists():
            _download(_TINY_SHAKESPEARE_URL, self.file_path)

        text = self.file_path.read_text()
        self.vocab = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.data = torch.tensor([self.stoi[ch] for ch in text], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.data) - self.block_size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx : idx + self.block_size + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)
