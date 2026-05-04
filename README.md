# SLSD

端侧小语言模型优化+翻译用户输入为高质量Prompt，输入轻量扩散模型，实现端侧文生图优化。

## 目录

```
slsd/
├── models/                   # 预训练模型缓存（HF 格式）
│   ├── models--akleine--sdxs-512/        # 图像生成 (SDXS-512 DreamShaper, 882MB)
│   └── models--mlx-community--Qwen2.5-0.5B-Instruct-4bit/  # 提示词优化 (4-bit MLX)
├── src/
│   ├── slm.py                # 提示词优化 (Qwen2.5-0.5B via MLX)
│   ├── sd.py                 # 图像生成 (SDXS via diffusers)
│   └── pipeline.py           # 端到端胶水代码
├── scripts/
│   └── run.py                # CLI 入口
├── config.py                 # 设备/精度配置 (Apple Silicon / CUDA)
└── outputs/                  # 生成结果 (.gitignore)
```

## 运行

```bash
conda run -n slsd python scripts/run.py "一只猫坐在桌上"
```