import unittest

import torch
from src.models.transformer.attention import (
    CausalSelfAttention,
    MultiHeadCausalAttentionWrapper,
)


class CausalSelfAttentionTest(unittest.TestCase):
    def test_causal_attention_preserves_sequence_length(self) -> None:
        torch.manual_seed(42)
        attention = CausalSelfAttention(
            d_model=12,
            head_dim=4,
            context_length=8,
        )
        x = torch.randn(2, 5, 12)

        output = attention(x)

        self.assertEqual(output.shape, torch.Size([2, 5, 4]))
        self.assertTrue(torch.isfinite(output).all())

    def test_causal_attention_does_not_use_future_tokens(self) -> None:
        torch.manual_seed(42)
        attention = CausalSelfAttention(
            d_model=12,
            head_dim=4,
            context_length=8,
        )
        x = torch.randn(2, 5, 12)
        x_with_changed_future = x.clone()
        x_with_changed_future[:, 4] = 100.0

        output = attention(x)
        output_with_changed_future = attention(x_with_changed_future)

        torch.testing.assert_close(output[:, :4], output_with_changed_future[:, :4])
        self.assertFalse(torch.allclose(output[:, 4], output_with_changed_future[:, 4]))

    def test_causal_attention_rejects_unbatched_input(self) -> None:
        attention = CausalSelfAttention(
            d_model=12,
            head_dim=4,
            context_length=8,
        )
        x = torch.randn(5, 12)

        with self.assertRaisesRegex(ValueError, "batch_size"):
            attention(x)


class MultiHeadCausalAttentionWrapperTest(unittest.TestCase):
    def test_multi_head_causal_attention_concatenates_head_outputs(self) -> None:
        torch.manual_seed(42)
        attention = MultiHeadCausalAttentionWrapper(
            d_model=12,
            n_heads=3,
            context_length=8,
        )
        x = torch.randn(2, 5, 12)

        output = attention(x)

        self.assertEqual(output.shape, torch.Size([2, 5, 12]))
        self.assertTrue(torch.isfinite(output).all())

    def test_multi_head_causal_attention_does_not_use_future_tokens(self) -> None:
        torch.manual_seed(42)
        attention = MultiHeadCausalAttentionWrapper(
            d_model=12,
            n_heads=3,
            context_length=8,
        )
        x = torch.randn(2, 5, 12)
        x_with_changed_future = x.clone()
        x_with_changed_future[:, 4] = 100.0

        output = attention(x)
        output_with_changed_future = attention(x_with_changed_future)

        torch.testing.assert_close(output[:, :4], output_with_changed_future[:, :4])
        self.assertFalse(torch.allclose(output[:, 4], output_with_changed_future[:, 4]))

    def test_multi_head_causal_attention_rejects_invalid_head_config(self) -> None:
        with self.assertRaisesRegex(ValueError, "d_model"):
            MultiHeadCausalAttentionWrapper(
                d_model=10,
                n_heads=3,
                context_length=8,
            )


if __name__ == "__main__":
    unittest.main()
