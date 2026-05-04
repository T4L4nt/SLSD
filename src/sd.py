"""SDXS-512 image generation via diffusers."""
import torch
from diffusers import StableDiffusionPipeline

from config import DEVICE, TORCH_DTYPE

REPO = "IDKiro/sdxs-512-dreamshaper"

_pipe: StableDiffusionPipeline | None = None


def get_pipeline() -> StableDiffusionPipeline:
    global _pipe
    if _pipe is None:
        _pipe = StableDiffusionPipeline.from_pretrained(
            REPO,
            torch_dtype=TORCH_DTYPE,
            safety_checker=None,
        )
        _pipe.to(DEVICE)
    return _pipe


def generate(prompt: str, seed: int = 42) -> "Image":
    pipe = get_pipeline()
    with torch.no_grad():
        return pipe(
            prompt,
            num_inference_steps=1,
            guidance_scale=0.0,
            generator=torch.Generator(device=DEVICE).manual_seed(seed),
        ).images[0]
