from __future__ import annotations

import hashlib
import json
from array import array
from dataclasses import asdict
from pathlib import Path

import click
import torch
import yaml
from datasets import load_dataset
from torch.utils.tensorboard import SummaryWriter

if __package__:
    from .data.text_dataset import make_dataloader
    from .data.tokenizers import CharacterTokenizer, GPT2TokenizerAdapter
    from .models.transformer import DenseDecoderOnlyGPT, GPTConfig
else:
    from data.text_dataset import make_dataloader
    from data.tokenizers import CharacterTokenizer, GPT2TokenizerAdapter
    from models.transformer import DenseDecoderOnlyGPT, GPTConfig


VALID_TOKENIZERS = ("character", "gpt_tokenizer")
VALID_DATASET_TYPES = ("huggingface",)


TrainingTokenizer = CharacterTokenizer | GPT2TokenizerAdapter


def select_tokenizer(name: str, text: str) -> TrainingTokenizer:
    if name == "character":
        return CharacterTokenizer.from_text(text)
    if name == "gpt_tokenizer":
        return GPT2TokenizerAdapter()
    raise ValueError(
        f"unknown tokenizer {name!r}; valid values are: {', '.join(VALID_TOKENIZERS)}"
    )


def load_config(path: str | Path) -> dict:
    with Path(path).open() as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError("config file must contain a mapping")
    return config


def load_text(path: str | Path) -> str:
    text = Path(path).read_text()
    if not text:
        raise ValueError("training document is empty")
    return text


def load_huggingface_text(dataset_config: dict) -> str:
    dataset_type = dataset_config.get("type")
    if dataset_type not in VALID_DATASET_TYPES:
        raise ValueError(
            f"unknown dataset type {dataset_type!r}; valid values are: {', '.join(VALID_DATASET_TYPES)}"
        )

    dataset_name = dataset_config.get("name")
    if not dataset_name:
        raise ValueError("dataset.name is required")

    split = dataset_config.get("split", "train")
    text_column = dataset_config.get("text_column", "text")
    dataset = load_dataset(dataset_name, split=split)

    column_names = getattr(dataset, "column_names", None)
    if column_names is not None and text_column not in column_names:
        raise ValueError(f"dataset text column {text_column!r} was not found")

    texts = []
    column_seen = column_names is not None
    for row in dataset:
        if not isinstance(row, dict):
            raise ValueError("HuggingFace dataset rows must be mappings")
        if text_column not in row:
            raise ValueError(f"dataset text column {text_column!r} was not found")
        column_seen = True
        value = row[text_column]
        if isinstance(value, str) and value:
            texts.append(value)

    if not column_seen:
        raise ValueError(f"dataset text column {text_column!r} was not found")

    text = "\n".join(texts)
    if not text:
        raise ValueError("dataset produced no non-empty text")
    return text


def resolve_device(device: str | None) -> str:
    if device is None or device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "gpu":
        device = "cuda"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA device requested, but torch.cuda.is_available() is false")
    return device


def load_huggingface_tokens(dataset_config: dict) -> tuple[torch.Tensor, GPT2TokenizerAdapter]:
    """Cache bounded tokenization batches, separating stories with end-of-text."""
    if dataset_config.get("type") not in VALID_DATASET_TYPES:
        raise ValueError("dataset.type must be huggingface")
    name = dataset_config.get("name")
    if not name:
        raise ValueError("dataset.name is required")
    split = dataset_config.get("split", "train")
    column = dataset_config.get("text_column", "text")
    tokenizer = GPT2TokenizerAdapter()
    cache_key = hashlib.sha256(json.dumps([name, split, column, "gpt2-story-eos-v2"]).encode()).hexdigest()
    cache_dir = Path("runs/tokenized")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{cache_key}.bin"
    if not cache_path.exists():
        dataset = load_dataset(name, split=split)
        if column not in dataset.column_names:
            raise ValueError(f"dataset text column {column!r} was not found")
        partial = cache_path.with_suffix(".partial")
        rows_seen = 0
        tokens_written = 0
        with partial.open("wb") as output:
            array("q", [tokenizer.bos_token_id]).tofile(output)
            for batch in dataset.iter(batch_size=512):
                texts = [value for value in batch[column] if isinstance(value, str) and value]
                encoded = tokenizer._tokenizer.encode_batch(texts, num_threads=4) if texts else []
                for ids in encoded:
                    ids.append(tokenizer.eos_token_id)
                    array("q", ids).tofile(output)
                    tokens_written += len(ids)
                rows_seen += len(batch[column])
                if rows_seen % 51200 == 0:
                    print(f"data prep: {rows_seen:,}/{len(dataset):,} stories | {tokens_written:,} tokens", flush=True)
            if not tokens_written:
                raise ValueError("dataset produced no non-empty text")
        partial.replace(cache_path)
    token_count = cache_path.stat().st_size // 8
    print(f"token cache: {cache_path} | {token_count:,} tokens", flush=True)
    return torch.from_file(str(cache_path), shared=True, size=token_count, dtype=torch.long), tokenizer


def generate_sample(
    model: DenseDecoderOnlyGPT,
    tokenizer: TrainingTokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    device: torch.device | str,
) -> str:
    model.eval()
    if prompt:
        input_ids = tokenizer.encode(prompt, device=device).unsqueeze(0)
    else:
        input_ids = torch.tensor([[tokenizer.bos_token_id]], dtype=torch.long, device=device)

    generated = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        eos_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(generated[0].cpu())


def train_single_document(
    document_path: str | Path,
    *,
    steps: int = 1000,
    batch_size: int = 16,
    learning_rate: float = 3e-4,
    context_length: int = 64,
    n_layers: int = 2,
    d_model: int = 64,
    n_heads: int = 4,
    mlp_hidden_dim: int = 256,
    dropout: float = 0.0,
    log_every: int = 100,
    sample_every: int = 500,
    sample_tokens: int = 200,
    temperature: float = 1.0,
    tokenizer: str = "character",
    prompt: str = "",
    device: str | None = None,
    tensorboard_log_dir: str | Path | None = None,
    num_workers: int = 0,
    prefetch_factor: int = 2,
) -> tuple[DenseDecoderOnlyGPT, TrainingTokenizer]:
    device = resolve_device(device)
    text = load_text(document_path)
    return train_text(
        text,
        steps=steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        context_length=context_length,
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        mlp_hidden_dim=mlp_hidden_dim,
        dropout=dropout,
        log_every=log_every,
        sample_every=sample_every,
        sample_tokens=sample_tokens,
        temperature=temperature,
        tokenizer=tokenizer,
        prompt=prompt,
        device=device,
        tensorboard_log_dir=tensorboard_log_dir,
        tensorboard_config_name="config/document",
        tensorboard_config_value=str(document_path),
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
    )


def train_text(
    text: str,
    *,
    steps: int = 1000,
    batch_size: int = 16,
    learning_rate: float = 3e-4,
    context_length: int = 64,
    n_layers: int = 2,
    d_model: int = 64,
    n_heads: int = 4,
    mlp_hidden_dim: int = 256,
    dropout: float = 0.0,
    log_every: int = 100,
    sample_every: int = 500,
    sample_tokens: int = 200,
    temperature: float = 1.0,
    tokenizer: str = "character",
    prompt: str = "",
    device: str | None = None,
    tensorboard_log_dir: str | Path | None = None,
    tensorboard_config_name: str | None = None,
    tensorboard_config_value: str | None = None,
    tokenized_data: tuple[torch.Tensor, TrainingTokenizer] | None = None,
    num_workers: int = 0,
    prefetch_factor: int = 2,
    epochs: int | None = None,
) -> tuple[DenseDecoderOnlyGPT, TrainingTokenizer]:
    device = resolve_device(device)
    if tokenized_data is None:
        tokenizer_obj = select_tokenizer(tokenizer, text)
        tokens = tokenizer_obj.encode(text, add_bos=True, add_eos=True)
    else:
        tokens, tokenizer_obj = tokenized_data

    use_cuda = torch.device(device).type == "cuda"
    loader = make_dataloader(
        tokens,
        context_length=context_length,
        batch_size=batch_size,
        num_batches=steps + 1 if epochs is None else None,
        epochs=epochs,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        pin_memory=use_cuda,
    )

    config = GPTConfig(
        vocab_size=tokenizer_obj.vocab_size,
        context_length=context_length,
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        mlp_hidden_dim=mlp_hidden_dim,
        dropout=dropout,
    )
    model = DenseDecoderOnlyGPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    print(f"device: {device}")
    print(f"tokens: {len(tokens)}")
    print(f"vocab_size: {tokenizer_obj.vocab_size}")
    print(f"config: {asdict(config)}")
    print(f"dataloader: workers={num_workers}, pin_memory={use_cuda}, prefetch_factor={loader.prefetch_factor}")
    print(f"training batches: {len(loader):,} | epochs: {epochs}")

    writer = SummaryWriter(tensorboard_log_dir) if tensorboard_log_dir else None
    if writer is not None:
        writer.add_text("config/model", yaml.safe_dump(asdict(config)), 0)
        if tensorboard_config_name is not None and tensorboard_config_value is not None:
            writer.add_text(tensorboard_config_name, tensorboard_config_value, 0)

    try:
        for step, (x, y) in enumerate(loader):
            model.train()
            x = x.to(device, non_blocking=use_cuda)
            y = y.to(device, non_blocking=use_cuda)
            _, loss = model(x, y)
            if loss is None:
                raise RuntimeError("expected training loss")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            if step % log_every == 0:
                print(f"step {step:05d} | loss {loss.item():.4f}")
                if writer is not None:
                    writer.add_scalar("train/loss", loss.item(), step)

            if sample_every > 0 and step > 0 and step % sample_every == 0:
                sample = generate_sample(
                    model,
                    tokenizer_obj,
                    prompt=prompt,
                    max_new_tokens=sample_tokens,
                    temperature=temperature,
                    device=device,
                )
                print("--- sample ---")
                print(sample)
                print("--------------")
                if writer is not None:
                    writer.add_text("samples/generated", sample, step)
    finally:
        if writer is not None:
            writer.close()

    return model, tokenizer_obj


def train_from_config(
    config_path: str | Path,
    *,
    steps: int | None = None,
    device: str | None = None,
) -> tuple[DenseDecoderOnlyGPT, TrainingTokenizer]:
    config_path = Path(config_path)
    config = load_config(config_path)
    model_config = config.get("model", {})
    training_config = config.get("training", {})
    tokenized_data = None

    dataset_config = config.get("dataset")
    document_path = config.get("document")
    if dataset_config is not None and document_path is not None:
        raise ValueError("config must define only one of dataset or document")
    if dataset_config is not None:
        if not isinstance(dataset_config, dict):
            raise ValueError("config dataset must be a mapping")
        if training_config.get("tokenizer", "character") == "gpt_tokenizer":
            tokenized_data = load_huggingface_tokens(dataset_config)
            text = ""
        else:
            text = load_huggingface_text(dataset_config)
        tensorboard_config_name = "config/dataset"
        tensorboard_config_value = yaml.safe_dump(dataset_config)
    elif document_path is not None:
        document_path = Path(document_path)
        if not document_path.is_absolute():
            document_path = config_path.parent.parent / document_path
        text = load_text(document_path)
        tensorboard_config_name = "config/document"
        tensorboard_config_value = str(document_path)
    else:
        raise ValueError("config must define a dataset or document")

    if steps is not None:
        training_config["steps"] = steps
        training_config.pop("epochs", None)
    if device is not None:
        training_config["device"] = device

    return train_text(
        text,
        steps=training_config.get("steps", 1000),
        batch_size=training_config.get("batch_size", 16),
        learning_rate=training_config.get("learning_rate", 3e-4),
        context_length=model_config.get("context_length", 64),
        n_layers=model_config.get("n_layers", 2),
        d_model=model_config.get("d_model", 64),
        n_heads=model_config.get("n_heads", 4),
        mlp_hidden_dim=model_config.get("mlp_hidden_dim", 256),
        dropout=model_config.get("dropout", 0.0),
        log_every=training_config.get("log_every", 100),
        sample_every=training_config.get("sample_every", 500),
        sample_tokens=training_config.get("sample_tokens", 200),
        temperature=training_config.get("temperature", 1.0),
        tokenizer=training_config.get("tokenizer", "character"),
        prompt=training_config.get("prompt", ""),
        device=training_config.get("device"),
        tensorboard_log_dir=training_config.get("tensorboard_log_dir"),
        tensorboard_config_name=tensorboard_config_name,
        tensorboard_config_value=tensorboard_config_value,
        tokenized_data=tokenized_data,
        num_workers=training_config.get("num_workers", 0),
        prefetch_factor=training_config.get("prefetch_factor", 2),
        epochs=training_config.get("epochs"),
    )


@click.command()
@click.argument(
    "config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option("--steps", type=int, default=None, help="Override training.steps.")
@click.option("--device", type=str, default=None)
def main(
    config: Path,
    steps: int | None,
    device: str | None,
) -> None:
    """Overfit a dense decoder-only GPT model from a YAML config."""
    try:
        train_from_config(config, steps=steps, device=device)
    except ValueError as error:
        raise click.ClickException(str(error)) from error


if __name__ == "__main__":
    main()
