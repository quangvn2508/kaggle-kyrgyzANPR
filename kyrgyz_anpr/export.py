import argparse
from pathlib import Path

import torch

from .inference import load_inference_model


def export_checkpoint(checkpoint_path, output_path, device=None):
    model, _ = load_inference_model(checkpoint_path, device=device)
    target_device = device or next(model.parameters()).device
    example = torch.zeros(1, 3, 64, 288, device=target_device)
    traced = torch.jit.trace(model, example)
    traced.save(str(output_path))
    return Path(output_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Export a Kyrgyz ANPR checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    export_checkpoint(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
