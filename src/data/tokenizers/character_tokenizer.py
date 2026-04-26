from collections.abc import Iterable

import torch

from .tokenizer import Tokenizer


class CharacterTokenizer(Tokenizer):
    def __init__(
        self,
        vocabulary: Iterable[str] | None = None,
        *,
        bos_token: str = "<bos>",
        eos_token: str = "<eos>",
        frozen: bool = False,
    ):
        self._char_to_id: dict[str, int] = {}
        self._id_to_char: list[str] = []
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.frozen = frozen

        self._add_token(self.bos_token)
        self._add_token(self.eos_token)

        if vocabulary is not None:
            self.add_characters(vocabulary)

    @property
    def bos_token_id(self) -> int:
        return self._char_to_id[self.bos_token]

    @property
    def eos_token_id(self) -> int:
        return self._char_to_id[self.eos_token]

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_char)

    @property
    def char_to_id(self) -> dict[str, int]:
        return dict(self._char_to_id)

    @property
    def id_to_char(self) -> tuple[str, ...]:
        return tuple(self._id_to_char)

    @classmethod
    def from_text(
        cls,
        text: str,
        *,
        bos_token: str = "<bos>",
        eos_token: str = "<eos>",
        frozen: bool = True,
    ) -> "CharacterTokenizer":
        return cls(text, bos_token=bos_token, eos_token=eos_token, frozen=frozen)

    def _add_token(self, token: str) -> None:
        if not token:
            raise ValueError("Tokens must be non-empty strings")
        if token not in self._char_to_id:
            self._char_to_id[token] = len(self._id_to_char)
            self._id_to_char.append(token)

    def add_characters(self, characters: Iterable[str]) -> None:
        for character in characters:
            if len(character) != 1:
                raise ValueError(
                    "CharacterEncoder vocabulary entries must be single characters"
                )
            if character in {self.bos_token, self.eos_token}:
                raise ValueError("Special tokens cannot be added as regular characters")
            if character not in self._char_to_id:
                self._char_to_id[character] = len(self._id_to_char)
                self._id_to_char.append(character)

    def encode(
        self,
        input_str: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        if not isinstance(input_str, str):
            raise TypeError("input_str must be a string")

        encoded: list[int] = []
        if add_bos:
            encoded.append(self.bos_token_id)

        for character in input_str:
            if character not in self._char_to_id:
                if self.frozen:
                    raise ValueError(
                        f"Character {character!r} is not in the vocabulary"
                    )
                self.add_characters(character)
            encoded.append(self._char_to_id[character])

        if add_eos:
            encoded.append(self.eos_token_id)
        return torch.tensor(encoded, dtype=torch.long, device=device)

    def decode(
        self,
        encoded_sequence: torch.Tensor,
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        if not isinstance(encoded_sequence, torch.Tensor):
            raise TypeError("encoded_sequence must be a torch.Tensor")
        if encoded_sequence.ndim != 1:
            raise ValueError("encoded_sequence must be a 1D tensor")
        if encoded_sequence.dtype not in {
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        }:
            raise TypeError("encoded_sequence must contain integer token ids")

        encoded_sequence = encoded_sequence.cpu()
        invalid_mask = (encoded_sequence < 0) | (encoded_sequence >= self.vocab_size)
        if torch.any(invalid_mask):
            token_id = int(encoded_sequence[invalid_mask][0].item())
            raise ValueError(f"Token id {token_id} is not in the vocabulary")

        if skip_special_tokens:
            special_tokens = torch.tensor(
                [self.bos_token_id, self.eos_token_id],
                dtype=encoded_sequence.dtype,
            )
            encoded_sequence = encoded_sequence[~torch.isin(encoded_sequence, special_tokens)]

        decoded: list[str] = []
        for token_id in encoded_sequence.tolist():
            decoded.append(self._id_to_char[token_id])
        return "".join(decoded)
