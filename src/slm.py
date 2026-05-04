"""Prompt optimization via Qwen2.5-0.5B (MLX) + LoRA fine-tuned adapter."""
from mlx_lm import load, generate

MODEL_PATH = "models/models--mlx-community--Qwen2.5-0.5B-Instruct-4bit/snapshots/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"
ADAPTER_PATH = "models/slm-lora"

_model = None
_tokenizer = None


def _ensure_loaded():
    global _model, _tokenizer
    if _model is None:
        _model, _tokenizer = load(MODEL_PATH, adapter_path=ADAPTER_PATH)


def optimize(user_input: str) -> str:
    """Translate rough user input into a high-quality SD prompt (English)."""
    _ensure_loaded()
    chat = [{"role": "user", "content": user_input}]
    prompt = _tokenizer.apply_chat_template(chat, add_generation_prompt=True)
    return generate(_model, _tokenizer, prompt=prompt, max_tokens=64)
