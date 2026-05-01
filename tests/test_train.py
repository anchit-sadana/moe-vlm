import tempfile
import unittest
from pathlib import Path

import torch
import yaml
from click.testing import CliRunner
from src.data.tokenizers import CharacterTokenizer
from src.train import (
    main,
    make_batch,
    resolve_device,
    train_from_config,
    train_single_document,
)


class SingleDocumentTrainingTest(unittest.TestCase):
    def write_tiny_training_config(
        self,
        temp_dir: str,
        *,
        tokenizer: str | None = None,
    ) -> Path:
        temp_path = Path(temp_dir)
        document_path = temp_path / "tiny.txt"
        config_path = temp_path / "config.yaml"
        document_path.write_text(
            "The quick brown fox jumps over the lazy dog.\n" * 8
        )

        training_config = {
            "steps": 1,
            "batch_size": 2,
            "log_every": 10,
            "sample_every": 0,
            "device": "cpu",
        }
        if tokenizer is not None:
            training_config["tokenizer"] = tokenizer

        config_path.write_text(
            yaml.safe_dump(
                {
                    "document": str(document_path),
                    "model": {
                        "context_length": 8,
                        "n_layers": 1,
                        "d_model": 16,
                        "n_heads": 4,
                        "mlp_hidden_dim": 32,
                    },
                    "training": training_config,
                }
            )
        )
        return config_path

    def test_resolve_device_supports_auto_and_cpu(self) -> None:
        self.assertIn(resolve_device("auto"), {"cpu", "cuda"})
        self.assertEqual(resolve_device("cpu"), "cpu")

    def test_make_batch_returns_shifted_inputs_and_targets(self) -> None:
        torch.manual_seed(42)
        tokens = torch.arange(20)

        x, y = make_batch(
            tokens,
            batch_size=4,
            context_length=6,
            device="cpu",
        )

        self.assertEqual(x.shape, torch.Size([4, 6]))
        self.assertEqual(y.shape, torch.Size([4, 6]))
        torch.testing.assert_close(y, x + 1)

    def test_train_single_document_runs_one_step(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            document_path = Path(temp_dir) / "tiny.txt"
            document_path.write_text(
                "The quick brown fox jumps over the lazy dog.\n" * 8
            )

            model, tokenizer = train_single_document(
                document_path,
                steps=1,
                batch_size=2,
                context_length=8,
                n_layers=1,
                d_model=16,
                n_heads=4,
                mlp_hidden_dim=32,
                log_every=10,
                sample_every=0,
                device="cpu",
            )

        self.assertEqual(model.config.vocab_size, tokenizer.vocab_size)
        self.assertEqual(model.config.context_length, 8)

    def test_train_single_document_writes_tensorboard_events(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            document_path = temp_path / "tiny.txt"
            log_dir = temp_path / "runs"
            document_path.write_text(
                "The quick brown fox jumps over the lazy dog.\n" * 8
            )

            train_single_document(
                document_path,
                steps=1,
                batch_size=2,
                context_length=8,
                n_layers=1,
                d_model=16,
                n_heads=4,
                mlp_hidden_dim=32,
                log_every=1,
                sample_every=0,
                device="cpu",
                tensorboard_log_dir=log_dir,
            )

            event_files = list(log_dir.glob("events.out.tfevents.*"))

        self.assertGreater(len(event_files), 0)

    def test_click_cli_runs_training(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as temp_dir:
            document_path = Path(temp_dir) / "tiny.txt"
            config_path = Path(temp_dir) / "config.yaml"
            document_path.write_text(
                "The quick brown fox jumps over the lazy dog.\n" * 8
            )
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "document": str(document_path),
                        "model": {
                            "context_length": 8,
                            "n_layers": 1,
                            "d_model": 16,
                            "n_heads": 4,
                            "mlp_hidden_dim": 32,
                        },
                        "training": {
                            "steps": 1,
                            "batch_size": 2,
                            "log_every": 10,
                            "sample_every": 0,
                            "device": "cpu",
                        },
                    }
                )
            )

            result = runner.invoke(
                main,
                [
                    str(config_path),
                    "--device",
                    "cpu",
                ],
            )

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("device: cpu", result.output)

    def test_train_from_config_allows_step_override(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            document_path = Path(temp_dir) / "tiny.txt"
            config_path = Path(temp_dir) / "config.yaml"
            document_path.write_text(
                "The quick brown fox jumps over the lazy dog.\n" * 8
            )
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "document": str(document_path),
                        "model": {
                            "context_length": 8,
                            "n_layers": 1,
                            "d_model": 16,
                            "n_heads": 4,
                            "mlp_hidden_dim": 32,
                        },
                        "training": {
                            "steps": 100,
                            "batch_size": 2,
                            "log_every": 10,
                            "sample_every": 0,
                            "device": "cpu",
                        },
                    }
                )
            )

            model, tokenizer = train_from_config(config_path, steps=1, device="cpu")

        self.assertEqual(model.config.vocab_size, tokenizer.vocab_size)
        self.assertEqual(model.config.context_length, 8)

    def test_train_from_config_defaults_to_character_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self.write_tiny_training_config(temp_dir)

            model, tokenizer = train_from_config(config_path)

        self.assertIsInstance(tokenizer, CharacterTokenizer)
        self.assertEqual(model.config.vocab_size, tokenizer.vocab_size)
        self.assertEqual(model.config.context_length, 8)

    def test_train_from_config_runs_with_gpt_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self.write_tiny_training_config(
                temp_dir,
                tokenizer="gpt_tokenizer",
            )

            model, tokenizer = train_from_config(config_path)

        self.assertEqual(model.config.vocab_size, tokenizer.vocab_size)
        self.assertGreater(tokenizer.vocab_size, 1000)
        self.assertEqual(model.config.context_length, 8)

    def test_train_from_config_rejects_invalid_tokenizer_name(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self.write_tiny_training_config(
                temp_dir,
                tokenizer="not_a_tokenizer",
            )

            with self.assertRaises(ValueError) as raised:
                train_from_config(config_path)

        message = str(raised.exception)
        self.assertIn("not_a_tokenizer", message)
        self.assertIn("tokenizer", message.lower())


if __name__ == "__main__":
    unittest.main()
