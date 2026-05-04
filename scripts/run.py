"""CLI entry point for SLSD."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse

from src.pipeline import run


def main():
    parser = argparse.ArgumentParser(description="SLSD — on-device text-to-image")
    parser.add_argument("prompt", type=str, help="Image description (any language)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.prompt, seed=args.seed)


if __name__ == "__main__":
    main()
