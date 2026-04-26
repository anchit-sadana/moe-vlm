import unittest

import torch
from src.models.transformer import (
    CausalMultiHeadSelfAttention,
    DenseDecoderOnlyGPT,
    GPTConfig,
)


def tiny_config_dict() -> dict:
    return {
        "vocab_size": 128,
        "context_length": 16,
        "n_layers": 2,
        "d_model": 32,
        "n_heads": 4,
        "mlp_hidden_dim": 64,
        "dropout": 0.0,
    }


class GPTConfigTest(unittest.TestCase):
    def test_config_can_be_created_from_text_tiny_style_dict(self) -> None:
        config = GPTConfig.from_dict(tiny_config_dict())

        self.assertEqual(config.vocab_size, 128)
        self.assertEqual(config.context_length, 16)
        self.assertEqual(config.n_layers, 2)
        self.assertEqual(config.d_model, 32)
        self.assertEqual(config.n_heads, 4)
        self.assertEqual(config.mlp_hidden_dim, 64)

    def test_config_can_be_created_from_text_tiny_yaml(self) -> None:
        config = GPTConfig.from_yaml("configs/text_tiny.yaml")

        self.assertEqual(config.vocab_size, 128)
        self.assertEqual(config.context_length, 128)
        self.assertEqual(config.n_layers, 4)
        self.assertEqual(config.d_model, 128)
        self.assertEqual(config.n_heads, 4)
        self.assertEqual(config.mlp_hidden_dim, 512)


class DenseDecoderOnlyGPTTest(unittest.TestCase):
    def test_model_can_be_created_from_dict_config(self) -> None:
        model = DenseDecoderOnlyGPT(tiny_config_dict())

        self.assertEqual(model.config.vocab_size, 128)
        self.assertEqual(len(model.blocks), 2)

    def test_forward_returns_logits_and_loss(self) -> None:
        torch.manual_seed(42)
        model = DenseDecoderOnlyGPT(tiny_config_dict())
        input_ids = torch.randint(0, model.config.vocab_size, (3, 8))
        targets = torch.randint(0, model.config.vocab_size, (3, 8))

        logits, loss = model(input_ids, targets)

        self.assertEqual(logits.shape, torch.Size([3, 8, model.config.vocab_size]))
        self.assertIsNotNone(loss)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))

    def test_forward_rejects_sequences_longer_than_context_length(self) -> None:
        model = DenseDecoderOnlyGPT(tiny_config_dict())
        input_ids = torch.randint(0, model.config.vocab_size, (1, 17))

        with self.assertRaisesRegex(ValueError, "context_length"):
            model(input_ids)

    def test_generate_appends_tokens(self) -> None:
        torch.manual_seed(42)
        model = DenseDecoderOnlyGPT(tiny_config_dict())
        input_ids = torch.randint(0, model.config.vocab_size, (2, 4))

        output = model.generate(input_ids, max_new_tokens=3)

        self.assertEqual(output.shape, torch.Size([2, 7]))

    def test_generate_supports_greedy_decoding(self) -> None:
        torch.manual_seed(42)
        model = DenseDecoderOnlyGPT(tiny_config_dict())
        input_ids = torch.randint(0, model.config.vocab_size, (2, 4))

        output = model.generate(input_ids, max_new_tokens=3, temperature=0.0)

        self.assertEqual(output.shape, torch.Size([2, 7]))

    def test_generate_rejects_negative_temperature(self) -> None:
        model = DenseDecoderOnlyGPT(tiny_config_dict())
        input_ids = torch.randint(0, model.config.vocab_size, (2, 4))

        with self.assertRaisesRegex(ValueError, "temperature"):
            model.generate(input_ids, max_new_tokens=3, temperature=-1.0)

    def test_generate_stops_when_eos_is_generated(self) -> None:
        model = DenseDecoderOnlyGPT(tiny_config_dict())
        input_ids = torch.randint(0, model.config.vocab_size, (2, 4))
        eos_token_id = 7

        def forward_with_eos_logits(input_ids, targets=None):
            batch_size, sequence_length = input_ids.shape
            logits = torch.zeros(batch_size, sequence_length, model.config.vocab_size)
            logits[:, :, eos_token_id] = 1.0
            return logits, None

        model.forward = forward_with_eos_logits

        output = model.generate(
            input_ids,
            max_new_tokens=3,
            temperature=0.0,
            eos_token_id=eos_token_id,
        )

        self.assertEqual(output.shape, torch.Size([2, 5]))
        torch.testing.assert_close(
            output[:, -1],
            torch.full((2,), eos_token_id, dtype=torch.long),
        )


class CausalMultiHeadSelfAttentionTest(unittest.TestCase):
    def test_attention_does_not_use_future_tokens(self) -> None:
        torch.manual_seed(42)
        config = GPTConfig.from_dict(tiny_config_dict())
        attention = CausalMultiHeadSelfAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            context_length=config.context_length,
            dropout=config.dropout,
            bias=config.bias,
        )
        x = torch.randn(2, 5, config.d_model)
        x_with_changed_future = x.clone()
        x_with_changed_future[:, 4] = 100.0

        output = attention(x)
        output_with_changed_future = attention(x_with_changed_future)

        torch.testing.assert_close(output[:, :4], output_with_changed_future[:, :4])
        self.assertFalse(torch.allclose(output[:, 4], output_with_changed_future[:, 4]))

    def test_invalid_head_config_is_rejected(self) -> None:
        bad_config = GPTConfig(
            vocab_size=128,
            context_length=16,
            n_layers=2,
            d_model=30,
            n_heads=4,
            mlp_hidden_dim=64,
        )

        with self.assertRaisesRegex(ValueError, "d_model"):
            CausalMultiHeadSelfAttention(
                d_model=bad_config.d_model,
                n_heads=bad_config.n_heads,
                context_length=bad_config.context_length,
                dropout=bad_config.dropout,
                bias=bad_config.bias,
            )


if __name__ == "__main__":
    unittest.main()
