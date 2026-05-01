from __future__ import annotations

import torch
import tiktoken


GPT2_tokenizer = tiktoken.get_encoding("gpt2")


class GPT2TokenizerAdapter:
    def __init__(self):
        self._tokenizer = GPT2_tokenizer
        self.bos_token_id = self._tokenizer.eot_token
        self.eos_token_id = self._tokenizer.eot_token
        self.vocab_size = self._tokenizer.n_vocab

    def encode(
        self,
        input_str: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        encoded = self._tokenizer.encode(input_str)
        if add_bos:
            encoded.insert(0, self.bos_token_id)
        if add_eos:
            encoded.append(self.eos_token_id)
        return torch.tensor(encoded, dtype=torch.long, device=device)

    def decode(
        self,
        encoded_sequence: torch.Tensor | list[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        if isinstance(encoded_sequence, torch.Tensor):
            encoded_sequence = encoded_sequence.cpu().tolist()
        if skip_special_tokens:
            encoded_sequence = [
                token_id
                for token_id in encoded_sequence
                if token_id not in {self.bos_token_id, self.eos_token_id}
            ]
        return self._tokenizer.decode(encoded_sequence)
