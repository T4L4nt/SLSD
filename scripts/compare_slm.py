"""三栏对比：Raw vs SLM(original) vs SLM(LoRA fine-tuned)。

输出 3 列拼图：
  1. 无 SLM — 混乱输入直接喂 SDXS
  2. SLM 原始 — Qwen2.5-0.5B 原始权重（微调前）
  3. SLM LoRA — Qwen2.5-0.5B + LoRA 微调权重
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time

import torch
from diffusers import StableDiffusionPipeline
from mlx_lm import load as mlx_load, generate as mlx_generate
from PIL import Image, ImageDraw, ImageFont

from config import DEVICE, TORCH_DTYPE

# ── 字体 ──
_CJK_FONT_PATHS = [
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
]
FONT = None
FONT_SMALL = None
for fp in _CJK_FONT_PATHS:
    try:
        FONT = ImageFont.truetype(fp, 16)
        FONT_SMALL = ImageFont.truetype(fp, 13)
        break
    except (IOError, OSError):
        continue
if FONT is None:
    FONT = ImageFont.load_default()
    FONT_SMALL = FONT

# ── 路径 ──
MODEL_PATH = "models/models--mlx-community--Qwen2.5-0.5B-Instruct-4bit/snapshots/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"
ADAPTER_PATH = "models/slm-lora"
OUTPUT_DIR = Path("outputs")
COMPARISON_DIR = OUTPUT_DIR / "comparison"

MESSY_PROMPTS = [
    "那只坐在窗边的猫 阳光很好 想要那种温暖的氛围感",
    "想画一个未来城市 cyberpunk风格 很多霓虹灯 下雨",
    "a dog, 在草地上跑, happy, 蓝天白云",
    "搞个山水画的感觉 要有雾 远处的山若隐若现 还要有松树",
]

# ── SD 模型 ──
_sd_pipe: StableDiffusionPipeline | None = None


def get_sd_pipe() -> StableDiffusionPipeline:
    global _sd_pipe
    if _sd_pipe is None:
        _sd_pipe = StableDiffusionPipeline.from_pretrained(
            "IDKiro/sdxs-512-dreamshaper",
            torch_dtype=TORCH_DTYPE,
            safety_checker=None,
        )
        _sd_pipe.to(DEVICE)
    return _sd_pipe


def sd_generate(prompt: str, seed: int) -> Image.Image:
    pipe = get_sd_pipe()
    with torch.no_grad():
        return pipe(
            prompt,
            num_inference_steps=1,
            guidance_scale=0.0,
            generator=torch.Generator(device=DEVICE).manual_seed(seed),
        ).images[0]


# ── SLM ──
_slm_base = None
_slm_lora = None
_slm_tokenizer = None


def _ensure_slm():
    global _slm_base, _slm_lora, _slm_tokenizer
    if _slm_base is None:
        _slm_base, _slm_tokenizer = mlx_load(MODEL_PATH)
        _slm_lora, _ = mlx_load(MODEL_PATH, adapter_path=ADAPTER_PATH)


# Original 模型用 system prompt 引导行为（公平对比）
# LoRA 模型不加 system prompt（与训练时 CompletionsDataset 格式一致）
ORIG_SYSTEM = (
    "你是 Stable Diffusion 提示词翻译。"
    "用户用口语描述画面，你翻译成一句简短的英文 prompt，并补充风格词（highly detailed, cinematic lighting, 8k）。"
    "只输出这句 prompt。"
)


def slm_optimize(user_input: str, use_lora: bool) -> str:
    _ensure_slm()
    model = _slm_lora if use_lora else _slm_base
    if use_lora:
        chat = [{"role": "user", "content": user_input}]
    else:
        chat = [
            {"role": "system", "content": ORIG_SYSTEM},
            {"role": "user", "content": user_input},
        ]
    prompt = _slm_tokenizer.apply_chat_template(chat, add_generation_prompt=True)
    return mlx_generate(model, _slm_tokenizer, prompt=prompt, max_tokens=64)


# ── 拼图 ──
def _wrap_text(text: str, max_chars: int = 60) -> list[str]:
    lines = []
    while len(text) > max_chars:
        split = text.rfind(" ", 0, max_chars)
        if split == -1:
            split = max_chars
        lines.append(text[:split])
        text = text[split:].strip()
    lines.append(text)
    return lines


def make_triple_grid(
    raw_img: Image.Image,
    orig_img: Image.Image,
    lora_img: Image.Image,
    raw_prompt: str,
    orig_prompt: str,
    lora_prompt: str,
    idx: int,
) -> Image.Image:
    w, h = 512, 512
    gap = 16
    label_h = 150
    col1_x = gap
    col2_x = gap + w + gap
    col3_x = gap + w + gap + w + gap
    total_w = gap * 4 + w * 3

    canvas = Image.new("RGB", (total_w, gap * 2 + h + label_h), (240, 240, 240))
    draw = ImageDraw.Draw(canvas)

    # 标题
    draw.text((col1_x, 6), f"Sample {idx + 1}  -  Raw (no SLM)", fill=(180, 60, 60), font=FONT)
    draw.text((col2_x, 6), "SLM original + system prompt", fill=(180, 140, 40), font=FONT)
    draw.text((col3_x, 6), "SLM LoRA (no system prompt)", fill=(60, 130, 50), font=FONT)

    # 图片
    canvas.paste(raw_img, (col1_x, 30))
    canvas.paste(orig_img, (col2_x, 30))
    canvas.paste(lora_img, (col3_x, 30))

    # Prompt 标注
    y = 30 + h + gap
    for line in _wrap_text(f"Raw: {raw_prompt}", max_chars=85):
        draw.text((col1_x, y), line, fill=(80, 80, 80), font=FONT_SMALL)
        y += 20
    y += 2
    for line in _wrap_text(f"Orig: {orig_prompt}", max_chars=85):
        draw.text((col1_x, y), line, fill=(80, 80, 80), font=FONT_SMALL)
        y += 20
    y += 2
    for line in _wrap_text(f"LoRA: {lora_prompt}", max_chars=85):
        draw.text((col1_x, y), line, fill=(80, 80, 80), font=FONT_SMALL)
        y += 20

    return canvas


# ── Main ──
def main():
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("三栏对比：Raw  vs  SLM(original)  vs  SLM(LoRA)")
    print("=" * 60)

    # 预热模型
    t0 = time.time()
    get_sd_pipe()
    print(f"SD 模型加载: {time.time() - t0:.1f}s")
    t0 = time.time()
    _ensure_slm()
    print(f"SLM 模型加载: {time.time() - t0:.1f}s")
    print(f"  (base + LoRA adapter 两份，内存 ~600MB)")

    for idx, messy in enumerate(MESSY_PROMPTS):
        seed = idx * 100
        print(f"\n{'─' * 50}")
        print(f"[{idx + 1}/{len(MESSY_PROMPTS)}] 输入: {messy}")

        # 1. Raw
        t0 = time.time()
        raw_img = sd_generate(messy, seed=seed)
        t_raw = time.time() - t0

        # 2. SLM original
        t0 = time.time()
        orig_prompt = slm_optimize(messy, use_lora=False)
        t_orig_slm = time.time() - t0
        orig_img = sd_generate(orig_prompt, seed=seed)
        t_orig_total = time.time() - t0

        # 3. SLM LoRA
        t0 = time.time()
        lora_prompt = slm_optimize(messy, use_lora=True)
        t_lora_slm = time.time() - t0
        lora_img = sd_generate(lora_prompt, seed=seed)
        t_lora_total = time.time() - t0

        print(f"  Raw:        {t_raw:.1f}s")
        print(f"  SLM orig:   {t_orig_total:.1f}s (SLM {t_orig_slm:.1f}s) → {orig_prompt}")
        print(f"  SLM LoRA:   {t_lora_total:.1f}s (SLM {t_lora_slm:.1f}s) → {lora_prompt}")

        # 保存单张
        raw_img.save(COMPARISON_DIR / f"triple_{idx + 1}_raw.png")
        orig_img.save(COMPARISON_DIR / f"triple_{idx + 1}_orig.png")
        lora_img.save(COMPARISON_DIR / f"triple_{idx + 1}_lora.png")

        # 三栏拼图
        grid = make_triple_grid(raw_img, orig_img, lora_img, messy, orig_prompt, lora_prompt, idx)
        grid.save(COMPARISON_DIR / f"triple_{idx + 1}.png")

    # 汇总大图
    summary_images = [Image.open(COMPARISON_DIR / f"triple_{i + 1}.png") for i in range(len(MESSY_PROMPTS))]
    total_h = sum(im.height for im in summary_images)
    max_w = max(im.width for im in summary_images)
    summary = Image.new("RGB", (max_w, total_h))
    y = 0
    for im in summary_images:
        summary.paste(im, (0, y))
        y += im.height
    summary.save(OUTPUT_DIR / "slm_triple_comparison.png")

    print(f"\n{'=' * 60}")
    print(f"完成 → {COMPARISON_DIR}/triple_*.png")
    print(f"汇总 → {OUTPUT_DIR / 'slm_triple_comparison.png'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
