from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import click
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

if __package__:
    from .data.tokenizers import CharacterTokenizer, GPT2_tokenizer
    from .models.transformer import DenseDecoderOnlyGPT, GPTConfig
else:
    from data.tokenizers import CharacterTokenizer, GPT2_tokenizer
    from models.transformer import DenseDecoderOnlyGPT, GPTConfig


VALID_TOKENIZERS = ("character", "gpt_tokenizer")


class GPT2TokenizerAdapter:
    def __init__(self):
        self._tokenizer = GPT2_tokenizer
        self.bos_token_id = self._tokenizer.eot_token
        self.eos_token_id = self._tokenizer.eot_token
        self.vocab_size = self._tokenizer.n_vocab

    def encode(
        self,
        input_str: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        encoded = self._tokenizer.encode(input_str)
        if add_bos:
            encoded.insert(0, self.bos_token_id)
        if add_eos:
            encoded.append(self.eos_token_id)
        return torch.tensor(encoded, dtype=torch.long, device=device)

    def decode(
        self,
        encoded_sequence: torch.Tensor | list[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        if isinstance(encoded_sequence, torch.Tensor):
            encoded_sequence = encoded_sequence.cpu().tolist()
        if skip_special_tokens:
            encoded_sequence = [
                token_id
                for token_id in encoded_sequence
                if token_id not in {self.bos_token_id, self.eos_token_id}
            ]
        return self._tokenizer.decode(encoded_sequence)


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


def resolve_device(device: str | None) -> str:
    if device is None or device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "gpu":
        device = "cuda"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA device requested, but torch.cuda.is_available() is false")
    return device


def make_batch(
    tokens: torch.Tensor,
    batch_size: int,
    context_length: int,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if tokens.ndim != 1:
        raise ValueError("tokens must be a 1D tensor")
    if len(tokens) <= context_length:
        raise ValueError("document must contain more tokens than context_length")

    max_start = len(tokens) - context_length - 1
    start_indices = torch.randint(0, max_start + 1, (batch_size,))
    x = torch.stack(
        [tokens[start : start + context_length] for start in start_indices]
    )
    y = torch.stack(
        [tokens[start + 1 : start + context_length + 1] for start in start_indices]
    )
    return x.to(device), y.to(device)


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
) -> tuple[DenseDecoderOnlyGPT, TrainingTokenizer]:
    device = resolve_device(device)
    text = load_text(document_path)
    tokenizer_obj = select_tokenizer(tokenizer, text)
    tokens = tokenizer_obj.encode(text, add_bos=True, add_eos=True)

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

    writer = SummaryWriter(tensorboard_log_dir) if tensorboard_log_dir else None
    if writer is not None:
        writer.add_text("config/model", yaml.safe_dump(asdict(config)), 0)
        writer.add_text("config/document", str(document_path), 0)

    try:
        for step in range(steps + 1):
            model.train()
            x, y = make_batch(tokens, batch_size, context_length, device)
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

    document_path = config.get("document")
    if document_path is None:
        raise ValueError("config must define a document path")
    document_path = Path(document_path)
    if not document_path.is_absolute():
        document_path = config_path.parent.parent / document_path

    if steps is not None:
        training_config["steps"] = steps
    if device is not None:
        training_config["device"] = device

    return train_single_document(
        document_path,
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
