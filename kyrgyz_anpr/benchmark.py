import argparse
import time
import tracemalloc
from pathlib import Path

import torch
from PIL import Image

from .inference import load_inference_model, predict_paths


def benchmark(model, image_paths, iterations=10):
    paths = [Path(path) for path in image_paths]
    images = [Image.open(path).convert("RGB") for path in paths]
    parameters = getattr(model, "parameters", lambda: iter(()))
    device = next(parameters(), torch.empty(0)).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    warmup = min(2, iterations)
    for _ in range(warmup):
        predict_paths(model, paths)

    tracemalloc.start()
    start = time.perf_counter()
    for _ in range(iterations):
        predict_paths(model, paths)
    elapsed = time.perf_counter() - start
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_gpu_memory = 0
    if device.type == "cuda":
        peak_gpu_memory = torch.cuda.max_memory_allocated(device)
    samples = len(images) * iterations
    return {
        "iterations": iterations,
        "samples": samples,
        "seconds": elapsed,
        "samples_per_second": samples / elapsed if elapsed else 0.0,
        "milliseconds_per_sample": elapsed * 1000 / samples if samples else 0.0,
        "peak_python_memory_bytes": peak_memory,
        "device": str(device),
        "peak_gpu_memory_bytes": peak_gpu_memory,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark Kyrgyz ANPR inference.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", nargs="+", required=True)
    parser.add_argument("--iterations", type=int, default=10)
    return parser.parse_args()


def main():
    import json

    args = parse_args()
    model, metadata = load_inference_model(args.checkpoint)
    result = benchmark(model, args.image, iterations=args.iterations)
    result["model_metadata"] = metadata
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
