import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from click.testing import CliRunner
from src.data.text_dataset import make_dataloader
from src.data.tokenizers import CharacterTokenizer
from src.train import (
    main,
    resolve_device,
    train_from_config,
    train_single_document,
)


class SingleDocumentTrainingTest(unittest.TestCase):
    tiny_dataset = [
        {"text": "The quick brown fox jumps over the lazy dog."},
        {"text": ""},
        {"text": "Tiny stories make small training tests useful."},
        {"text": None},
        {"text": "The model only needs enough text for a short batch."},
    ]

    def write_tiny_training_config(
        self,
        temp_dir: str,
        *,
        tokenizer: str | None = None,
        dataset: dict | None = None,
        document: bool = False,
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

        config = {
            "model": {
                "context_length": 8,
                "n_layers": 1,
                "d_model": 16,
                "n_heads": 4,
                "mlp_hidden_dim": 32,
            },
            "training": training_config,
        }
        if document:
            config["document"] = str(document_path)
        elif dataset is not None:
            config["dataset"] = dataset
        else:
            config["dataset"] = {
                "type": "huggingface",
                "name": "skeskinen/TinyStories-hf",
                "split": "train",
                "text_column": "text",
            }

        config_path.write_text(
            yaml.safe_dump(config)
        )
        return config_path

    def test_resolve_device_supports_auto_and_cpu(self) -> None:
        self.assertIn(resolve_device("auto"), {"cpu", "cuda"})
        self.assertEqual(resolve_device("cpu"), "cpu")

    def test_dataloader_returns_requested_batches_with_shifted_targets(self) -> None:
        torch.manual_seed(42)
        tokens = torch.arange(20)

        loader = make_dataloader(
            tokens,
            batch_size=4,
            context_length=6,
            num_batches=3,
        )

        batches = list(loader)
        self.assertEqual(len(batches), 3)
        for x, y in batches:
            self.assertEqual(x.shape, torch.Size([4, 6]))
            self.assertEqual(y.shape, torch.Size([4, 6]))
            torch.testing.assert_close(y, x + 1)

    def test_epoch_loader_visits_each_full_window_once(self) -> None:
        loader = make_dataloader(torch.arange(28), context_length=4, batch_size=4, epochs=1)
        batches = list(loader)
        self.assertEqual([len(x) for x, _ in batches], [4, 2])
        inputs = torch.cat([x for x, _ in batches])
        targets = torch.cat([y for _, y in batches])
        torch.testing.assert_close(targets, inputs + 1)
        torch.testing.assert_close(inputs.flatten().sort().values, torch.arange(24))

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
            config_path = Path(temp_dir) / "config.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "dataset": {
                            "type": "huggingface",
                            "name": "skeskinen/TinyStories-hf",
                            "split": "train",
                            "text_column": "text",
                        },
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

            with patch("src.train.load_dataset", return_value=self.tiny_dataset):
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

    def test_train_from_config_runs_huggingface_tinystories_one_step(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self.write_tiny_training_config(temp_dir)

            with patch("src.train.load_dataset", return_value=self.tiny_dataset) as load_dataset:
                model, tokenizer = train_from_config(config_path)

        load_dataset.assert_called_once_with("skeskinen/TinyStories-hf", split="train")
        self.assertEqual(model.config.vocab_size, tokenizer.vocab_size)
        self.assertEqual(model.config.context_length, 8)

    def test_train_from_config_defaults_dataset_split_and_text_column(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self.write_tiny_training_config(
                temp_dir,
                dataset={
                    "type": "huggingface",
                    "name": "skeskinen/TinyStories-hf",
                },
            )

            with patch("src.train.load_dataset", return_value=self.tiny_dataset) as load_dataset:
                model, tokenizer = train_from_config(config_path)

        load_dataset.assert_called_once_with("skeskinen/TinyStories-hf", split="train")
        self.assertEqual(model.config.vocab_size, tokenizer.vocab_size)

    def test_train_from_config_rejects_missing_dataset_and_document(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "model": {
                            "context_length": 8,
                        },
                        "training": {
                            "steps": 1,
                            "device": "cpu",
                        },
                    }
                )
            )

            with self.assertRaises(ValueError) as raised:
                train_from_config(config_path)

        message = str(raised.exception)
        self.assertIn("dataset", message)
        self.assertIn("document", message)

    def test_train_from_config_runs_document_config(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self.write_tiny_training_config(temp_dir, document=True)

            model, tokenizer = train_from_config(config_path)

        self.assertEqual(model.config.vocab_size, tokenizer.vocab_size)
        self.assertEqual(model.config.context_length, 8)

    def test_train_from_config_rejects_dataset_and_document_together(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self.write_tiny_training_config(temp_dir, document=True)
            config = yaml.safe_load(config_path.read_text())
            config["dataset"] = {
                "type": "huggingface",
                "name": "skeskinen/TinyStories-hf",
            }
            config_path.write_text(yaml.safe_dump(config))

            with self.assertRaises(ValueError) as raised:
                train_from_config(config_path)

        message = str(raised.exception)
        self.assertIn("dataset", message)
        self.assertIn("document", message)

    def test_train_from_config_rejects_missing_dataset_name(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self.write_tiny_training_config(
                temp_dir,
                dataset={
                    "type": "huggingface",
                },
            )

            with self.assertRaises(ValueError) as raised:
                train_from_config(config_path)

        self.assertIn("dataset.name", str(raised.exception))

    def test_train_from_config_rejects_unknown_dataset_type(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self.write_tiny_training_config(
                temp_dir,
                dataset={
                    "type": "local",
                    "name": "skeskinen/TinyStories-hf",
                },
            )

            with self.assertRaises(ValueError) as raised:
                train_from_config(config_path)

        message = str(raised.exception)
        self.assertIn("local", message)
        self.assertIn("huggingface", message)

    def test_train_from_config_rejects_missing_text_column(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self.write_tiny_training_config(
                temp_dir,
                dataset={
                    "type": "huggingface",
                    "name": "skeskinen/TinyStories-hf",
                    "text_column": "missing",
                },
            )

            with (
                patch("src.train.load_dataset", return_value=self.tiny_dataset),
                self.assertRaises(ValueError) as raised,
            ):
                train_from_config(config_path)

        message = str(raised.exception)
        self.assertIn("missing", message)
        self.assertIn("column", message)

    def test_train_from_config_rejects_empty_dataset_text(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self.write_tiny_training_config(temp_dir)

            with (
                patch("src.train.load_dataset", return_value=[{"text": ""}, {"text": None}]),
                self.assertRaises(ValueError) as raised,
            ):
                train_from_config(config_path)

        self.assertIn("no non-empty text", str(raised.exception))

    def test_train_from_config_allows_step_override(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "dataset": {
                            "type": "huggingface",
                            "name": "skeskinen/TinyStories-hf",
                            "split": "train",
                            "text_column": "text",
                        },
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

            with patch("src.train.load_dataset", return_value=self.tiny_dataset):
                model, tokenizer = train_from_config(config_path, steps=1, device="cpu")

        self.assertEqual(model.config.vocab_size, tokenizer.vocab_size)
        self.assertEqual(model.config.context_length, 8)

    def test_train_from_config_defaults_to_character_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self.write_tiny_training_config(temp_dir)

            with patch("src.train.load_dataset", return_value=self.tiny_dataset):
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

            with patch("src.train.load_dataset", return_value=self.tiny_dataset):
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

            with (
                patch("src.train.load_dataset", return_value=self.tiny_dataset),
                self.assertRaises(ValueError) as raised,
            ):
                train_from_config(config_path)

        message = str(raised.exception)
        self.assertIn("not_a_tokenizer", message)
        self.assertIn("tokenizer", message.lower())


if __name__ == "__main__":
    unittest.main()
