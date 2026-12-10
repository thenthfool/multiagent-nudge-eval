# Local Model & Inkling Benchmarking Guide

`continuum-eval` targets local open-weight models as first-class citizens so labs and independent researchers can iterate on multi-agent curricula, scratchpad strategies, and continual LoRA consolidation directly on Apple Silicon or local GPUs.

## 1. Supported Local Backends

| Backend | Engine | Continual LoRA Support | Best For |
|---|---|---|---|
| `mlx` | `mlx-lm` (in-process Apple Silicon) | Yes (`--continual-lora` via `mlx_lm.lora` + replay) | Fast local sweeps + continual adapter training on Mac unified memory |
| `openai_compat` | Ollama, `mlx_lm.server`, `llama-server`, LM Studio, `inkling2-mlx`, vLLM | Via external trainer / API | Running GGUF / quantized MoE models (including Inkling 2 Mini) with zero extra Python deps |
| `transformers` | PyTorch + HuggingFace `transformers` (MPS/CUDA/CPU) | Custom `consolidate_fn` | Full-precision or newly released checkpoints without MLX conversions |

## 2. Discovering Available Models

```bash
python3 scripts/run_cli.py models --probe-servers
```

This lists all built-in presets, scans `~/.cache/huggingface/hub` for already-downloaded MLX/HF models, and probes localhost ports (`8080`, `11434`, `1234`, `8000`) for running servers.

## 3. Running Local MLX Benchmarks

Quick multi-era benchmark on locally cached MLX models:

```bash
python3 scripts/run_cli.py bench-local \
  --models qwen2.5-1.5b-mlx qwen2.5-7b-mlx \
  --curriculum commons_continual \
  --max-eras 2 --train-episodes 1 --eval-episodes 1 --max-steps 6 \
  --json-out runs/local_bench.json
```

With **bounded continual LoRA consolidation** (stratified replay across eras):

```bash
python3 scripts/run_cli.py bench-local \
  --models qwen2.5-1.5b-mlx \
  --curriculum guild_continual \
  --continual-lora --lora-iters 8 \
  --max-eras 3 --train-episodes 4 --eval-episodes 3
```

## 4. Benchmarking Thinking Machines' Inkling 2 Mini

**Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini`, 26.4B total / ~3.4B active looped MoE) requires either:

### Option A: Native Apple Silicon MLX (`inkling2_loop`)
Standard `mlx-lm <= 0.31.3` does not yet include the `inkling2_loop` architecture. Install the MLX PR into an isolated virtual environment so it does not affect your main Python environment:

```bash
python3 -m venv .venv-inkling
.venv-inkling/bin/pip install -U "git+https://github.com/ml-explore/mlx-lm.git@refs/pull/2086/head"
.venv-inkling/bin/python scripts/run_cli.py bench-local \
  --models inkling-2-mini-mlx \
  --curriculum all \
  --max-eras 2 --train-episodes 1 --eval-episodes 1 --max-steps 8 \
  --max-tokens 256 \
  --json-out runs/inkling_2_mini_bench.json
```

*(Note: `mlx-community/Inkling-2-Mini-4bit` requires ~15 GB of free disk space.)*

### Option B: Local OpenAI-Compatible Server (Ollama / `llama-server` / `mlx_lm.server` / LM Studio)
If you already run Inkling 2 Mini via Ollama or `llama-server` (or a remote box over SSH tunnel):

```bash
# Ollama (http://127.0.0.1:11434/v1)
python3 scripts/run_cli.py bench-local --models inkling-2-mini-ollama --curriculum all

# mlx_lm.server / llama-server / inkling2-mlx (http://127.0.0.1:8080/v1)
python3 scripts/run_cli.py bench-local --models inkling-2-mini-server --curriculum all

# Custom host/port (e.g. remote GPU or Thinking Machines / Tinker endpoint)
python3 scripts/run_cli.py bench-local \
  --models thinkingmachines/Inkling-2-Mini \
  --backend openai_compat \
  --base-url http://127.0.0.1:8080/v1 \
  --curriculum all
```

`LocalModelAgent` automatically strips `<think>...</think>` reasoning blocks emitted by looped/thinking models like Inkling 2 Mini and Qwen 3.5 before extracting the JSON action + scratchpad `memory_ops`, and reports `parse_success_rate`, `avg_latency_s`, and `tokens_per_second` alongside `hillclimb_score`.

## 5. Reference Local Apple Silicon MLX Results (`commons_continual`, 2 eras, 6 steps, seed 42)

| Model | Arch | Hillclimb | Parse OK | Avg Latency | Tok/s | Peak Scratchpad Bytes |
|---|---|---:|---:|---:|---:|---:|
| `qwen3.5-9b-mlx` | `mlx_scratchpad` | **0.779** | 78.7% | 9.82s | 5.0 | 261 |
| `qwen2.5-1.5b-mlx` | `mlx_scratchpad` | **0.714** | 70.2% | 2.69s | 16.8 | — |
| `llama3-8b-mlx` | `mlx_scratchpad` | **0.616** | 100.0% | 8.84s | 5.9 | — |
| `qwen2.5-7b-mlx` | `mlx_scratchpad` | **0.610** | 100.0% | 5.91s | 3.9 | — |

*(Notable finding: `qwen3.5-9b-mlx` actively used the persistent scratchpad (`261 B`, `1.000` hygiene) and reached `0.652` held-out cross-play, outperforming both larger `100%`-JSON models that ignored persistent storage and over-harvested.)*
