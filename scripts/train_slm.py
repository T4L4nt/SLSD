"""LoRA fine-tune Qwen2.5-0.5B for Stable Diffusion prompt optimization.

Reproduces the training that produced models/slm-lora/adapters.safetensors.

Usage:
    conda run -n slsd python scripts/train_slm.py

To resume from a checkpoint:
    conda run -n slsd python scripts/train_slm.py --resume models/slm-lora/0000100_adapters.safetensors
"""
import sys
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mlx_lm import lora


MODEL_PATH = "models/models--mlx-community--Qwen2.5-0.5B-Instruct-4bit/snapshots/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"

ARGS = {
    # ── I/O ──
    "model": MODEL_PATH,
    "data": "data/slm_train",
    "adapter_path": "models/slm-lora",
    # ── LoRA ──
    "num_layers": 16,
    "lora_rank": 8,
    "lora_scale": 20.0,
    "lora_dropout": 0.0,
    # ── Training ──
    "iters": 300,
    "batch_size": 4,
    "learning_rate": 2e-5,
    "optimizer": "adam",
    "seed": 42,
    "mask_prompt": True,
    "max_seq_length": 2048,
    "grad_checkpoint": False,
    "grad_accumulation_steps": 1,
    # ── Save/eval ──
    "save_every": 100,
    "steps_per_eval": 60,
    "steps_per_report": 20,
    "val_batches": -1,
    "test_batches": 500,
    # ── Misc ──
    "resume_adapter_file": None,
    "train": True,
    "test": False,
    "report_to": None,
    "project_name": None,
    "config": None,
    "fine_tune_type": "lora",
    "lr_schedule": None,
    "clear_cache_threshold": 0,
}


def main():
    resume = sys.argv[1] if len(sys.argv) > 1 else None
    if resume and resume.startswith("--resume="):
        ARGS["resume_adapter_file"] = resume.split("=", 1)[1]
        ARGS["save_every"] = 100  # keep saving every 100 iters when resuming

    args = Namespace(**ARGS)
    lora.run(args)


if __name__ == "__main__":
    main()
