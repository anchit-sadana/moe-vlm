from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as functional
import yaml

from .attention import CausalMultiHeadSelfAttention


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    context_length: int
    n_layers: int
    d_model: int
    n_heads: int
    mlp_hidden_dim: int
    dropout: float = 0.0
    bias: bool = True

    @classmethod
    def from_dict(cls, config: dict) -> GPTConfig:
        field_names = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in config.items() if key in field_names})

    @classmethod
    def from_yaml(cls, path: str | Path) -> GPTConfig:
        with Path(path).open() as config_file:
            config = yaml.safe_load(config_file)
        if isinstance(config, dict) and isinstance(config.get("model"), dict):
            config = config["model"]
        return cls.from_dict(config)


class FeedForward(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.mlp_hidden_dim, bias=config.bias),
            nn.GELU(),
            nn.Linear(config.mlp_hidden_dim, config.d_model, bias=config.bias),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DecoderBlock(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model, bias=config.bias)
        self.attn = CausalMultiHeadSelfAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            context_length=config.context_length,
            dropout=config.dropout,
            bias=config.bias,
        )
        self.ln_2 = nn.LayerNorm(config.d_model, bias=config.bias)
        self.mlp = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class DenseDecoderOnlyGPT(nn.Module):
    def __init__(self, config: GPTConfig | dict):
        super().__init__()
        if isinstance(config, dict):
            config = GPTConfig.from_dict(config)
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [DecoderBlock(config) for _ in range(config.n_layers)]
        )
        self.ln_f = nn.LayerNorm(config.d_model, bias=config.bias)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.token_embedding.weight = self.lm_head.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch_size, sequence_length]")

        batch_size, sequence_length = input_ids.shape
        if sequence_length > self.config.context_length:
            raise ValueError("sequence length exceeds model context_length")

        positions = torch.arange(sequence_length, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = functional.cross_entropy(
                logits.view(batch_size * sequence_length, self.config.vocab_size),
                targets.view(batch_size * sequence_length),
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        if temperature < 0:
            raise ValueError("temperature must be non-negative")

        for _ in range(max_new_tokens):
            input_window = input_ids[:, -self.config.context_length :]
            logits, _ = self(input_window)
            next_token_logits = logits[:, -1, :]
            if temperature == 0:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else:
                next_token_logits = next_token_logits / temperature
                probs = functional.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat((input_ids, next_token), dim=1)
            if eos_token_id is not None and torch.all(next_token == eos_token_id):
                break
        return input_ids
