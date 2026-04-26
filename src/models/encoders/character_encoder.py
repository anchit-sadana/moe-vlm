import abc
from collections.abc import Iterable, Sequence


class Encoder(abc.ABC):
    @abc.abstractmethod
    def encode(self, input_str: str) -> Sequence[int]:
        """Convert text into token ids."""

    @abc.abstractmethod
    def decode(self, encoded_sequence: Sequence[int]) -> str:
        """Convert token ids back into text."""


class CharacterEncoder(Encoder):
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
    ) -> "CharacterEncoder":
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
                raise ValueError("CharacterEncoder vocabulary entries must be single characters")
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
    ) -> list[int]:
        if not isinstance(input_str, str):
            raise TypeError("input_str must be a string")

        encoded: list[int] = []
        if add_bos:
            encoded.append(self.bos_token_id)

        for character in input_str:
            if character not in self._char_to_id:
                if self.frozen:
                    raise ValueError(f"Character {character!r} is not in the vocabulary")
                self.add_characters(character)
            encoded.append(self._char_to_id[character])

        if add_eos:
            encoded.append(self.eos_token_id)
        return encoded

    def decode(
        self,
        encoded_sequence: Sequence[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        decoded: list[str] = []
        for token_id in encoded_sequence:
            if not isinstance(token_id, int):
                raise TypeError("encoded_sequence must contain integers")
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(f"Token id {token_id} is not in the vocabulary")
            if skip_special_tokens and token_id in {self.bos_token_id, self.eos_token_id}:
                continue
            decoded.append(self._id_to_char[token_id])
        return "".join(decoded)
