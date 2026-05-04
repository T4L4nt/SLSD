"""End-to-end pipeline: SLM prompt optimization → SD image generation."""
from pathlib import Path

from src.sd import generate
from src.slm import optimize

OUTPUT_DIR = Path("outputs")


def run(user_input: str, seed: int = 42) -> Path:
    """Run the full SLSD pipeline and return the path to the generated image."""
    prompt = optimize(user_input)
    print(f"Optimized prompt: {prompt}")

    image = generate(prompt, seed=seed)

    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"output_{seed}.png"
    image.save(path)
    print(f"Saved to {path}")
    return path
