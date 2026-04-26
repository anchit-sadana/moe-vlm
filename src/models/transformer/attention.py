import torch
import torch.nn as nn
import torch.nn.functional as functional


class SelfAttention(nn.Module):
    def __init__(self, d_in: int, d_out_kq: int, d_out_v: int):
        super().__init__()
        self.d_out_kq = d_out_kq
        self.W_query = nn.Parameter(torch.rand(d_in, d_out_kq))
        self.W_key = nn.Parameter(torch.rand(d_in, d_out_kq))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out_v))

    def forward(self, x):
        keys = x @ self.W_key
        queries = x @ self.W_query
        values = x @ self.W_value

        attn_scores = queries @ keys.T  # unnormalized attention weights
        attn_weights = torch.softmax(attn_scores / self.d_out_kq**0.5, dim=-1)

        context_vec = attn_weights @ values
        return context_vec


class MultiHeadAttentionWrapper(nn.Module):
    def __init__(self, d_in, d_out_kq, d_out_v, num_heads):
        super().__init__()
        self.heads = nn.ModuleList([SelfAttention(d_in, d_out_kq, d_out_v) for _ in range(num_heads)])

    def forward(self, x):
        return torch.cat([head(x) for head in self.heads], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        head_dim: int,
        context_length: int,
        dropout: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.query = nn.Linear(d_model, head_dim, bias=bias)
        self.key = nn.Linear(d_model, head_dim, bias=bias)
        self.value = nn.Linear(d_model, head_dim, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(
                torch.ones(
                    context_length,
                    context_length,
                    dtype=torch.bool,
                )
            ).view(1, context_length, context_length),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("x must have shape [batch_size, sequence_length, d_model]")

        sequence_length = x.shape[1]
        keys = self.key(x)
        queries = self.query(x)
        values = self.value(x)

        attn_scores = (queries @ keys.transpose(-2, -1)) * (self.head_dim**-0.5)
        mask = self.causal_mask[:, :sequence_length, :sequence_length]
        attn_scores = attn_scores.masked_fill(~mask, -torch.inf)
        attn_weights = functional.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        return attn_weights @ values


class MultiHeadCausalAttentionWrapper(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        context_length: int,
        dropout: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.head_dim = d_model // n_heads
        self.heads = nn.ModuleList(
            [
                CausalSelfAttention(
                    d_model=d_model,
                    head_dim=self.head_dim,
                    context_length=context_length,
                    dropout=dropout,
                    bias=bias,
                )
                for _ in range(n_heads)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([head(x) for head in self.heads], dim=-1)


class CausalMultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        context_length: int,
        dropout: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        self.heads = MultiHeadCausalAttentionWrapper(
            d_model=d_model,
            n_heads=n_heads,
            context_length=context_length,
            dropout=dropout,
            bias=bias,
        )
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.heads(x)
        return self.resid_dropout(self.out_proj(y))
