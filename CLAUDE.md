# CLAUDE.md

此文件为 Claude Code (claude.ai/code) 在本仓库中工作时提供指引。

## 项目概览

SLSD — 端侧（Apple Silicon / CUDA）文生图。用小语言模型（Qwen2.5-0.5B）将用户输入翻译为高质量 prompt，再输入轻量扩散模型（SDXS-512），在端侧实现快速文生图。

## 运行环境

- Conda 环境: `slsd` — 所有 Python 命令通过 `conda run -n slsd python ...` 执行
- 设备: Apple Silicon (MPS 可用)。CUDA 机器上将 `mps` 替换为 `cuda`。
- 国内 HF 镜像: `HF_ENDPOINT=https://hf-mirror.com`

## 已缓存模型

所有模型以 HuggingFace 缓存格式存储在 `models/` 下：

| 目录 | 模型 | 用途 |
|---|---|---|
| `models--akleine--sdxs-512` | SDXS-512 DreamShaper (蒸馏 SD, 882MB) | 图像生成 |
| `models--mlx-community--Qwen2.5-0.5B-Instruct-4bit` | Qwen2.5-0.5B 4-bit (MLX 格式) | 提示词优化 |

## 关键技术约束

- **SDXS-512**: 必须使用 `num_inference_steps=1` 和 `guidance_scale=0`。它使用 TAESD（微型自编码器），而非标准 VAE。本地 safetensors 是单文件 checkpoint，缺少 diffusers 所需的 config 文件，因此需通过 `StableDiffusionPipeline.from_pretrained("IDKiro/sdxs-512-dreamshaper")` 加载，这会下载完整的 pipeline 结构。
- **Qwen MLX**: 通过 `mlx-lm` 加载，路径指向本地 snapshot 目录。4-bit 量化，仅占用几百 MB 内存。

## 目录结构

```
slsd/
├── assets/                   # README 用对比图 (纳入 git)
├── data/
│   ├── sd_prompt_pairs_200.json      # 原始 300 条训练数据
│   └── slm_train/                    # train/valid/test (JSONL)
├── models/
│   ├── models--akleine--sdxs-512/    # 图像生成 (不纳入 git)
│   ├── models--mlx-community--.../   # 提示词优化 (不纳入 git)
│   └── slm-lora/                     # LoRA adapter (纳入 git, ~12MB)
├── src/
│   ├── slm.py                # 提示词优化 (加载 LoRA adapter)
│   ├── sd.py                 # 图像生成 (SDXS via diffusers)
│   └── pipeline.py           # 端到端流程
├── scripts/
│   ├── run.py                # CLI 入口
│   ├── compare_slm.py        # 三栏对比脚本 (Raw vs original vs LoRA)
│   ├── prepare_data.py       # JSON → JSONL 数据预处理
│   └── train_slm.py          # LoRA 训练脚本
├── config.py                 # 设备/精度配置 (Apple Silicon / CUDA)
└── outputs/                  # 生成结果 (.gitignore)
```

## 常用命令

```bash
# 运行完整 pipeline（SLM 提示词优化 + SD 出图）
conda run -n slsd python scripts/run.py "一只猫坐在桌上"

# 仅图像生成（跳过 SLM）
conda run -n slsd python -c "from src.sd import generate; generate('a cat').save('out.png')"

# 三栏对比（评估 SLM 效果）
conda run -n slsd python scripts/compare_slm.py

# 数据预处理（JSON → JSONL）
conda run -n slsd python scripts/prepare_data.py

# LoRA 训练
conda run -n slsd python scripts/train_slm.py
```
