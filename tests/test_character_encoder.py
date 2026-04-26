import unittest

import torch

from src.data.tokenizers import CharacterTokenizer


class CharacterEncoderTest(unittest.TestCase):
    def test_from_text_reserves_bos_and_eos_tokens(self) -> None:
        encoder = CharacterTokenizer.from_text("abc")

        self.assertEqual(encoder.bos_token_id, 0)
        self.assertEqual(encoder.eos_token_id, 1)
        self.assertEqual(encoder.vocab_size, 5)
        self.assertEqual(
            encoder.char_to_id,
            {"<bos>": 0, "<eos>": 1, "a": 2, "b": 3, "c": 4},
        )

    def test_encode_can_add_special_tokens(self) -> None:
        encoder = CharacterTokenizer.from_text("abc")

        torch.testing.assert_close(
            encoder.encode("cab", add_bos=True, add_eos=True),
            torch.tensor([0, 4, 2, 3, 1], dtype=torch.long),
        )

    def test_encode_returns_long_tensor(self) -> None:
        encoder = CharacterTokenizer.from_text("abc")

        encoded = encoder.encode("cab")

        self.assertIsInstance(encoded, torch.Tensor)
        self.assertEqual(encoded.dtype, torch.long)

    def test_decode_skips_special_tokens_by_default(self) -> None:
        encoder = CharacterTokenizer.from_text("abc")

        self.assertEqual(encoder.decode(torch.tensor([0, 4, 2, 3, 1])), "cab")

    def test_decode_can_keep_special_tokens(self) -> None:
        encoder = CharacterTokenizer.from_text("abc")

        self.assertEqual(
            encoder.decode(
                torch.tensor([0, 4, 2, 3, 1]), skip_special_tokens=False
            ),
            "<bos>cab<eos>",
        )

    def test_frozen_encoder_rejects_unknown_characters(self) -> None:
        encoder = CharacterTokenizer.from_text("abc")

        with self.assertRaisesRegex(ValueError, "not in the vocabulary"):
            encoder.encode("z")

    def test_unfrozen_encoder_adds_unknown_characters(self) -> None:
        encoder = CharacterTokenizer("abc", frozen=False)

        torch.testing.assert_close(
            encoder.encode("z"), torch.tensor([5], dtype=torch.long)
        )
        self.assertEqual(encoder.decode(torch.tensor([5])), "z")

    def test_decode_rejects_invalid_token_ids(self) -> None:
        encoder = CharacterTokenizer.from_text("abc")

        with self.assertRaisesRegex(ValueError, "not in the vocabulary"):
            encoder.decode(torch.tensor([encoder.vocab_size]))

    def test_decode_rejects_python_sequences(self) -> None:
        encoder = CharacterTokenizer.from_text("abc")

        with self.assertRaisesRegex(TypeError, "torch.Tensor"):
            encoder.decode([0, 4, 2, 3, 1])


if __name__ == "__main__":
    unittest.main()
