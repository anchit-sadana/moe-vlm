import unittest

from src.models.encoders.character_encoder import CharacterEncoder


class CharacterEncoderTest(unittest.TestCase):
    def test_from_text_reserves_bos_and_eos_tokens(self) -> None:
        encoder = CharacterEncoder.from_text("abc")

        self.assertEqual(encoder.bos_token_id, 0)
        self.assertEqual(encoder.eos_token_id, 1)
        self.assertEqual(encoder.vocab_size, 5)
        self.assertEqual(
            encoder.char_to_id,
            {"<bos>": 0, "<eos>": 1, "a": 2, "b": 3, "c": 4},
        )

    def test_encode_can_add_special_tokens(self) -> None:
        encoder = CharacterEncoder.from_text("abc")

        self.assertEqual(
            encoder.encode("cab", add_bos=True, add_eos=True),
            [0, 4, 2, 3, 1],
        )

    def test_decode_skips_special_tokens_by_default(self) -> None:
        encoder = CharacterEncoder.from_text("abc")

        self.assertEqual(encoder.decode([0, 4, 2, 3, 1]), "cab")

    def test_decode_can_keep_special_tokens(self) -> None:
        encoder = CharacterEncoder.from_text("abc")

        self.assertEqual(
            encoder.decode([0, 4, 2, 3, 1], skip_special_tokens=False),
            "<bos>cab<eos>",
        )

    def test_frozen_encoder_rejects_unknown_characters(self) -> None:
        encoder = CharacterEncoder.from_text("abc")

        with self.assertRaisesRegex(ValueError, "not in the vocabulary"):
            encoder.encode("z")

    def test_unfrozen_encoder_adds_unknown_characters(self) -> None:
        encoder = CharacterEncoder("abc", frozen=False)

        self.assertEqual(encoder.encode("z"), [5])
        self.assertEqual(encoder.decode([5]), "z")

    def test_decode_rejects_invalid_token_ids(self) -> None:
        encoder = CharacterEncoder.from_text("abc")

        with self.assertRaisesRegex(ValueError, "not in the vocabulary"):
            encoder.decode([encoder.vocab_size])


if __name__ == "__main__":
    unittest.main()
