from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler


class TokenWindowDataset(Dataset):
    """Expose token windows and reopen file-backed storage in spawned workers."""

    def __init__(self, tokens: torch.Tensor, context_length: int, *, stride: int = 1):
        if tokens.ndim != 1:
            raise ValueError("tokens must be a 1D tensor")
        if tokens.device.type != "cpu":
            raise ValueError("dataset tokens must be on CPU")
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        if stride <= 0:
            raise ValueError("stride must be positive")
        if len(tokens) <= context_length:
            raise ValueError("document must contain more tokens than context_length")
        self.tokens = tokens
        self.context_length = context_length
        self.stride = stride
        self.token_count = len(tokens)
        self.cache_path = tokens.untyped_storage().filename
        self.dtype = tokens.dtype

    def __len__(self) -> int:
        return (self.token_count - self.context_length - 1) // self.stride + 1

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        if self.cache_path is not None:
            state["tokens"] = None
        return state

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.tokens is None:
            self.tokens = torch.from_file(self.cache_path, shared=True, size=self.token_count, dtype=self.dtype)
        index *= self.stride
        stop = index + self.context_length
        return self.tokens[index:stop], self.tokens[index + 1 : stop + 1]


def make_dataloader(
    tokens: torch.Tensor,
    *,
    context_length: int,
    batch_size: int,
    num_batches: int | None = None,
    epochs: int | None = None,
    num_workers: int = 0,
    prefetch_factor: int = 2,
    pin_memory: bool = False,
) -> DataLoader:
    """Sample random windows or shuffle full passes over non-overlapping windows."""
    if (num_batches is None) == (epochs is None):
        raise ValueError("provide exactly one of num_batches or epochs")
    if batch_size <= 0 or (num_batches is not None and num_batches <= 0) or (epochs is not None and epochs <= 0):
        raise ValueError("batch_size, num_batches, and epochs must be positive")
    if num_workers < 0 or prefetch_factor <= 0:
        raise ValueError("num_workers must be non-negative and prefetch_factor must be positive")
    dataset = TokenWindowDataset(tokens, context_length, stride=context_length if epochs is not None else 1)
    if epochs is not None:
        sampler = RandomSampler(dataset, replacement=False, num_samples=len(dataset) * epochs)
    else:
        sampler = RandomSampler(dataset, replacement=True, num_samples=batch_size * num_batches)
    worker_options = {}
    if num_workers > 0:
        worker_options = {"multiprocessing_context": "spawn", "prefetch_factor": prefetch_factor}
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        **worker_options,
    )
