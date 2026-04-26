import abc

import torch


class Tokenizer(abc.ABC):
    @abc.abstractmethod
    def encode(self, input_str: str) -> torch.Tensor:
        """Convert text into token ids."""

    @abc.abstractmethod
    def decode(self, encoded_sequence: torch.Tensor) -> str:
        """Convert token ids back into text."""
