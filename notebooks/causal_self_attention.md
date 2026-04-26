# Causal Self-Attention

This note shows how to implement causal self-attention from the simple
self-attention module in `src/models/transformer/attention.py`.

The main idea is to add a mask before `softmax` so each token can only attend
to itself and earlier tokens.

## Implementation

```python
import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    def __init__(self, d_in, d_out_kq, d_out_v):
        super().__init__()

        self.d_out_kq = d_out_kq

        self.W_query = nn.Parameter(torch.rand(d_in, d_out_kq))
        self.W_key = nn.Parameter(torch.rand(d_in, d_out_kq))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out_v))

    def forward(self, x):
        keys = x @ self.W_key
        queries = x @ self.W_query
        values = x @ self.W_value

        attn_scores = queries @ keys.T

        context_length = attn_scores.shape[0]
        mask = torch.triu(
            torch.ones(context_length, context_length, device=x.device),
            diagonal=1,
        ).bool()

        attn_scores = attn_scores.masked_fill(mask, -torch.inf)

        attn_weights = torch.softmax(
            attn_scores / self.d_out_kq**0.5,
            dim=-1,
        )

        context_vec = attn_weights @ values

        return context_vec
```

## Line By Line

```python
class CausalSelfAttention(nn.Module):
```

Defines a PyTorch module for causal self-attention.

```python
def __init__(self, d_in, d_out_kq, d_out_v):
```

Creates the module.

`d_in` is the input embedding size.

`d_out_kq` is the query/key size.

`d_out_v` is the value/output size.

```python
super().__init__()
```

Initializes the parent `nn.Module`.

```python
self.d_out_kq = d_out_kq
```

Stores the query/key size so we can scale attention scores later.

```python
self.W_query = nn.Parameter(torch.rand(d_in, d_out_kq))
self.W_key = nn.Parameter(torch.rand(d_in, d_out_kq))
self.W_value = nn.Parameter(torch.rand(d_in, d_out_v))
```

Creates learnable projection matrices.

These transform each input token embedding into a query, key, and value vector.

```python
keys = x @ self.W_key
queries = x @ self.W_query
values = x @ self.W_value
```

Projects the input sequence into key, query, and value matrices.

If `x` has shape:

```text
[num_tokens, d_in]
```

then the projected tensors have these shapes:

```text
keys.shape    == [num_tokens, d_out_kq]
queries.shape == [num_tokens, d_out_kq]
values.shape  == [num_tokens, d_out_v]
```

```python
attn_scores = queries @ keys.T
```

Computes raw attention scores between every query token and every key token.

The result has shape:

```text
[num_tokens, num_tokens]
```

Each row answers: for this token, how much should it attend to every token?

```python
context_length = attn_scores.shape[0]
```

Gets the sequence length.

```python
mask = torch.triu(
    torch.ones(context_length, context_length, device=x.device),
    diagonal=1,
).bool()
```

Creates an upper-triangular boolean mask.

For a 5-token sequence, the mask looks like this:

```text
False  True  True  True  True
False False  True  True  True
False False False  True  True
False False False False  True
False False False False False
```

`True` means "hide this position."

So token 0 can only attend to token 0. Token 1 can attend to tokens 0 and 1.
Token 2 can attend to tokens 0, 1, and 2. And so on.

```python
attn_scores = attn_scores.masked_fill(mask, -torch.inf)
```

Replaces future-token scores with negative infinity.

After `softmax`, those future-token positions become zero:

```text
softmax(-inf) == 0
```

```python
attn_weights = torch.softmax(
    attn_scores / self.d_out_kq**0.5,
    dim=-1,
)
```

Scales the attention scores and normalizes them into probabilities.

The scaling prevents dot products from becoming too large when `d_out_kq`
grows.

```python
context_vec = attn_weights @ values
```

Uses the attention weights to take a weighted average of the value vectors.

Because future positions were masked, each token's context vector only uses
the current token and earlier tokens.

```python
return context_vec
```

Returns the causal attention output.

## Usage

With the tokenizer and embedding setup from `playground.ipynb`:

```python
import torch
import torch.nn as nn

from src.data.tokenizers import CharacterTokenizer


sentence = "The quick brown fox jumps over the lazy dog"
tokenizer = CharacterTokenizer.from_text(sentence)

token_ids = tokenizer.encode(sentence, add_bos=True, add_eos=True)

d_in, d_out_kq, d_out_v = 3, 2, 1

embedding = nn.Embedding(tokenizer.vocab_size, d_in)
embedded_sentence = embedding(token_ids)

causal_sa = CausalSelfAttention(d_in, d_out_kq, d_out_v)
out = causal_sa(embedded_sentence)
```

The important difference from regular self-attention is this block:

```python
mask = torch.triu(
    torch.ones(context_length, context_length, device=x.device),
    diagonal=1,
).bool()

attn_scores = attn_scores.masked_fill(mask, -torch.inf)
```

That mask is what makes the attention causal.
