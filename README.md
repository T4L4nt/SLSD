# SLSD — On-Device Text-to-Image with SLM Prompt Optimization

端侧文生图系统：用小语言模型（Qwen2.5-0.5B）将用户口语化输入翻译为高质量 Stable Diffusion prompt，再输入轻量一步扩散模型（SDXS-512）出图。

**目标场景**：Apple Silicon Mac / CUDA 设备，离线运行，无需云端 GPU。

## 架构

```
用户口语输入 (中英混杂/碎片化)
        │
        ▼
┌────────────────────────────┐
│  SLM (Qwen2.5-0.5B + LoRA) │  ← 端侧翻译 + 风格增强
│  输出: 干净英文 SD prompt    │
└────────────┬───────────────┘
             │
             ▼
┌────────────────────────────┐
│  SDXS-512 (DreamShaper)    │  ← 一步蒸馏扩散模型
│  num_inference_steps=1     │
└────────────┬───────────────┘
             │
             ▼
         输出图像
```

### 模型

| 组件 | 模型 | 大小 | 框架 |
|---|---|---|---|
| Prompt 优化 | Qwen2.5-0.5B-Instruct 4-bit + LoRA | ~400MB (base) + ~12MB (adapter) | MLX |
| 图像生成 | SDXS-512 DreamShaper | ~882MB | diffusers (MPS/CUDA) |

## 效果对比

每列依次为：**Raw（无 SLM）** / **SLM 原始 + system prompt** / **SLM LoRA**

### 例 1："那只坐在窗边的猫 阳光很好 想要那种温暖的氛围感"

![comparison cat](assets/comparison_cat.png)

### 例 2："想画一个未来城市 cyberpunk风格 很多霓虹灯 下雨"

![comparison cyberpunk](assets/comparison_cyberpunk.png)

### 例 3："a dog, 在草地上跑, happy, 蓝天白云"

![comparison dog](assets/comparison_dog.png)

### 例 4："搞个山水画的感觉 要有雾 远处的山若隐若现 还要有松树"

![comparison landscape](assets/comparison_landscape.png)

- **Raw**：混乱输入直接喂 SDXS，图像质量受 prompt 质量严重影响
- **SLM original**：基座 Qwen 即使给了 system prompt，仍可能输出中文、幻觉 URL 或拒绝翻译
- **SLM LoRA**：微调后 100% 输出干净英文 prompt + 风格关键词，生成图像质量显著提升

## 训练流程

```
data/sd_prompt_pairs_200.json    (300 条 messy→clean 数据对)
        │
        │  scripts/prepare_data.py
        ▼
data/slm_train/
  ├── train.jsonl   (240 条)
  ├── valid.jsonl   ( 30 条)
  └── test.jsonl    ( 30 条)
        │
        │  scripts/train_slm.py  (mlx_lm.lora)
        ▼
models/slm-lora/
  └── adapters.safetensors       (LoRA 权重, ~12MB)
```

### 训练超参

| 参数 | 值 |
|---|---|
| LoRA rank | 8 |
| LoRA scale | 20.0 |
| 训练层数 | 16 (最后 16 层, ~0.6% 参数) |
| 学习率 | 2e-5 |
| 迭代数 | 300 |
| Batch size | 4 |
| Prompt masking | 开启 (仅 completion 计算 loss) |
| 峰值内存 | ~1.37 GB |

## Quick Start

```bash
# 环境
conda env create -n slsd python=3.11
conda run -n slsd pip install mlx-lm diffusers transformers pillow torch

# 下载模型（国内需设置镜像）
export HF_ENDPOINT=https://hf-mirror.com
# SDXS 模型首次运行自动从 HF 下载

# 运行 (默认使用 LoRA adapter)
conda run -n slsd python scripts/run.py "一只猫坐在窗边 阳光温暖的午后"

# 三栏对比脚本（评估用）
conda run -n slsd python scripts/compare_slm.py

# 从头训练 LoRA
conda run -n slsd python scripts/prepare_data.py   # 第1步：数据预处理
conda run -n slsd python scripts/train_slm.py      # 第2步：训练
```

## 目录结构

```
slsd/
├── assets/                   # README 用图片
├── data/
│   ├── sd_prompt_pairs_200.json      # 原始 300 条训练数据
│   ├── build_dataset_prompt.md       # 数据构造 prompt
│   └── slm_train/                    # 训练/验证/测试集 (JSONL)
├── models/
│   ├── models--akleine--sdxs-512/    # SDXS-512 (不纳入 git)
│   ├── models--mlx-community--.../   # Qwen 基座 (不纳入 git)
│   └── slm-lora/                     # LoRA adapter (纳入 git)
├── src/
│   ├── slm.py                # Prompt 优化 (加载 LoRA)
│   ├── sd.py                 # 图像生成 (SDXS)
│   └── pipeline.py           # 端到端流程
├── scripts/
│   ├── run.py                # CLI 入口
│   ├── compare_slm.py        # 三栏对比脚本
│   ├── prepare_data.py       # 数据预处理
│   └── train_slm.py          # LoRA 训练
├── config.py                 # 设备/精度配置
└── outputs/                  # 生成结果 (.gitignore)
```

## 技术要点

- **SDXS-512** 是蒸馏一步模型，必须 `num_inference_steps=1`, `guidance_scale=0`。使用 TAESD 微型自编码器
- **Qwen 2.5 0.5B** 以 MLX 4-bit 量化格式加载，LoRA 训练仅更新 ~0.6% 参数（2.93M/494M）
- LoRA 模型**不需要 system prompt**（训练时 CompletionsDataset 只含 user→assistant）
- 所有 Python 命令通过 `conda run -n slsd python` 执行
