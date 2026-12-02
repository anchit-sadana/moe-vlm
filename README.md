# nano-moe

A small PyTorch project for building and experimenting with language models. The current implementation trains a dense, decoder-only GPT from scratch on a local text document or a Hugging Face dataset.

The repository includes causal multi-head attention, learned token and position embeddings, transformer decoder blocks, character and GPT-2 tokenizers, and autoregressive text generation. Mixture-of-experts and vision-language components are planned; their modules and configuration files are currently placeholders.

## Setup

Use Python 3.12 or newer. From the repository root, install the dependencies with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

The project depends on PyTorch, Hugging Face Datasets, tiktoken, Click, PyYAML, and TensorBoard. CUDA training requires a compatible GPU and PyTorch installation. Check availability with:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

The first tokenizer initialization may download GPT-2 vocabulary files. Loading a Hugging Face dataset also requires network access unless the data is already cached.

## Quick start

Run a short CPU training job on the bundled document:

```bash
uv run python -m src.train configs/single_doc_tiny.yaml --device cpu --steps 2
```

Train with the full local-document configuration on CUDA:

```bash
uv run python -m src.train configs/single_doc_tiny.yaml --device cuda
```

Train on TinyStories:

```bash
uv run python -m src.train configs/text_tiny.yaml --device cuda
```

Both bundled configurations default to `device: gpu`, an alias for `cuda`. Use `--device cpu` to override that setting, or set `training.device: auto` to select CUDA when available and CPU otherwise.

`--steps` overrides the configured step count and disables epoch mode. Steps are indexed from zero: `--steps 2` performs three optimizer updates, numbered 0 through 2. Reducing steps does not reduce dataset preparation time; use the local document for a quick smoke test.

## Configuration

Training reads a YAML file with `model`, `training`, and exactly one data source: `document` or `dataset`.

This small configuration uses the bundled document and a character tokenizer:

```yaml
document: data/tiny.txt

model:
  context_length: 64
  n_layers: 2
  d_model: 64
  n_heads: 4
  mlp_hidden_dim: 256
  dropout: 0.0

training:
  tokenizer: character
  steps: 1000
  batch_size: 16
  learning_rate: 0.0003
  num_workers: 0
  prefetch_factor: 2
  log_every: 100
  sample_every: 500
  sample_tokens: 200
  temperature: 1.0
  prompt: "The "
  device: auto
  tensorboard_log_dir: runs/example
```

Save it under `configs/` and pass its path to `python -m src.train`. Relative document paths resolve from the configuration file's grandparent directory, so a config in `configs/` can refer to `data/tiny.txt`. Log and token-cache paths resolve from the working directory; run commands from the repository root.

For a Hugging Face dataset, replace `document` with:

```yaml
dataset:
  type: huggingface
  name: skeskinen/TinyStories-hf
  split: train
  text_column: text
```

`split` defaults to `train` and `text_column` defaults to `text`. Empty strings and non-string values are skipped.

| Setting | Behavior |
| --- | --- |
| `model.context_length` | Number of input tokens per training window. The corpus must contain more tokens than this. |
| `model.d_model`, `model.n_heads` | Embedding width and attention head count. The width must be divisible by the head count. |
| `training.tokenizer` | `character` builds a vocabulary from the text; `gpt_tokenizer` uses tiktoken's GPT-2 vocabulary. Training derives the model vocabulary size from the tokenizer. |
| `training.steps` | Samples random token windows with replacement for updates numbered 0 through `steps`. |
| `training.epochs` | Uses shuffled passes over full, non-overlapping input windows instead of step-based sampling. Takes precedence over YAML `steps`; omit it for step mode. |
| `training.num_workers` | DataLoader worker count. Positive values use spawned worker processes. |
| `training.prefetch_factor` | Batches prefetched per worker; applies when workers are enabled. |
| `training.sample_every` | Generates text at this interval after step zero. Set to `0` to disable samples. |
| `training.temperature` | `0` selects the most likely next token; positive values sample from the predicted distribution. |
| `training.tensorboard_log_dir` | Enables TensorBoard output when set. |

With a Hugging Face dataset and `gpt_tokenizer`, preparation tokenizes stories in batches, appends an end-of-text token after each story, and stores a memory-mapped token file in `runs/tokenized/`. Later runs reuse that file. The cache key includes the dataset name, split, text column, and tokenization format; remove the corresponding cache file to rebuild tokens if the upstream dataset changes.

The character-tokenizer dataset path joins the text in memory before tokenization. CUDA training uses pinned DataLoader memory and non-blocking batch transfers.

## Logs and generated text

Training prints the selected device, token count, model configuration, batch count, and loss. Generated samples appear in the terminal at the configured interval.

View loss, configuration, and generated samples in TensorBoard:

```bash
uv run tensorboard --logdir runs
```

The training CLI currently keeps the trained model in memory and does not save checkpoints or support resume. For Python use, `train_from_config` and `train_single_document` return `(model, tokenizer)`, and `src.train.generate_sample` generates text from them. Standalone generation and evaluation entry points are placeholders.

## Repository layout

```text
configs/
  single_doc_tiny.yaml       Local-document training
  text_tiny.yaml             TinyStories training
  text_moe.yaml              Placeholder
  vlm_dense.yaml             Placeholder
  vlm_moe.yaml               Placeholder
data/tiny.txt                Bundled training document
src/
  data/
    text_dataset.py          Token windows and DataLoader construction
    tokenizers/              Character tokenizer and GPT-2 adapter
  models/
    transformer/             Attention, GPT configuration, and dense decoder
    moe/                     Placeholder
    multimodal/              Placeholder
    vision_encoder/          Placeholder
  train.py                   YAML-driven training CLI and Python functions
  generate.py                Placeholder
  eval.py                    Placeholder
tests/                       Attention, model, tokenizer, and training tests
```

## Tests

```bash
uv run python -m pytest -q
```

If you have populated a local tiktoken cache, point tests at it to reuse the vocabulary files:

```bash
TIKTOKEN_CACHE_DIR=runs/tokenizer_cache uv run python -m pytest -q
```

Run artifacts, dataset downloads, and token caches belong under `runs/` and can grow substantially during dataset training.
