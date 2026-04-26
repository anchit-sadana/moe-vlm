import unittest

import torch
from src.models.transformer.attention import (
    CausalSelfAttention,
    MultiHeadCausalAttentionWrapper,
)


class CausalSelfAttentionTest(unittest.TestCase):
    def test_causal_attention_preserves_sequence_length(self) -> None:
        torch.manual_seed(42)
        attention = CausalSelfAttention(d_in=3, d_out_kq=2, d_out_v=4)
        x = torch.randn(5, 3)

        output = attention(x)

        self.assertEqual(output.shape, torch.Size([5, 4]))
        self.assertTrue(torch.isfinite(output).all())

    def test_causal_attention_does_not_use_future_tokens(self) -> None:
        torch.manual_seed(42)
        attention = CausalSelfAttention(d_in=3, d_out_kq=2, d_out_v=4)
        x = torch.randn(5, 3)
        x_with_changed_future = x.clone()
        x_with_changed_future[4] = torch.tensor([100.0, -100.0, 50.0])

        output = attention(x)
        output_with_changed_future = attention(x_with_changed_future)

        torch.testing.assert_close(output[:4], output_with_changed_future[:4])
        self.assertFalse(torch.allclose(output[4], output_with_changed_future[4]))


class MultiHeadCausalAttentionWrapperTest(unittest.TestCase):
    def test_multi_head_causal_attention_concatenates_head_outputs(self) -> None:
        torch.manual_seed(42)
        attention = MultiHeadCausalAttentionWrapper(
            d_in=3,
            d_out_kq=2,
            d_out_v=4,
            num_heads=3,
        )
        x = torch.randn(5, 3)

        output = attention(x)

        self.assertEqual(output.shape, torch.Size([5, 12]))
        self.assertTrue(torch.isfinite(output).all())

    def test_multi_head_causal_attention_does_not_use_future_tokens(self) -> None:
        torch.manual_seed(42)
        attention = MultiHeadCausalAttentionWrapper(
            d_in=3,
            d_out_kq=2,
            d_out_v=4,
            num_heads=3,
        )
        x = torch.randn(5, 3)
        x_with_changed_future = x.clone()
        x_with_changed_future[4] = torch.tensor([100.0, -100.0, 50.0])

        output = attention(x)
        output_with_changed_future = attention(x_with_changed_future)

        torch.testing.assert_close(output[:4], output_with_changed_future[:4])
        self.assertFalse(torch.allclose(output[4], output_with_changed_future[4]))


if __name__ == "__main__":
    unittest.main()
