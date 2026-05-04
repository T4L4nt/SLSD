# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

SLSD — 端侧（Apple Silicon / CUDA）文生图。用小语言模型（Qwen2.5-0.5B）将用户输入翻译为高质量 prompt，再输入轻量扩散模型（SDXS-512），在端侧实现快速文生图。

## Environment

- Conda env: `slsd` — all Python commands run via `conda run -n slsd python ...`
- Device: Apple Silicon (MPS available). On CUDA machines, use `cuda` instead of `mps`.
- HF mirror for China: `HF_ENDPOINT=https://hf-mirror.com`

## Cached models

All models are stored under `models/` in HuggingFace cache format:

| Directory | Model | Use |
|---|---|---|
| `models--akleine--sdxs-512` | SDXS-512 DreamShaper (distilled SD, 882MB) | Image generation |
| `models--mlx-community--Qwen2.5-0.5B-Instruct-4bit` | Qwen2.5-0.5B 4-bit (MLX format) | Prompt optimization |

## Key technical constraints

- **SDXS-512**: Must use `num_inference_steps=1` and `guidance_scale=0`. It uses TAESD (tiny autoencoder), not a standard VAE. The local safetensors file is a single-file checkpoint — it lacks diffusers config files, so load via `StableDiffusionPipeline.from_pretrained("IDKiro/sdxs-512-dreamshaper")` which downloads the proper pipeline structure.
- **Qwen MLX**: Load via `mlx-lm` with the local path to the snapshot directory. It's 4-bit quantized, fits in a few hundred MB of RAM.

## Planned directory structure (from README)

```
src/slm/          # Prompt optimization (Qwen2.5-0.5B via MLX)
src/sd/           # Image generation (SDXS via diffusers)
src/pipeline.py   # End-to-end glue
configs/          # Device configs (Apple Silicon / Ubuntu+CUDA)
data/             # Training/eval data
outputs/          # Generated images
```

Currently only `generate.py` (a standalone SDXS invocation script) exists at the repo root.
