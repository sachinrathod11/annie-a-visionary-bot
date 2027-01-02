"""Measure actual model latency on the target laptop; never infer RTX results from CPU."""
import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np

from visual_memory.encoder import ClipEncoder, load_image
from .perception import YoloDetector


def measure(function, iterations, synchronize):
    values = []
    for _ in range(iterations):
        synchronize()
        start = time.perf_counter()
        function()
        synchronize()
        values.append((time.perf_counter() - start) * 1000)
    return {"p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)), "iterations": iterations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--output", default="data/benchmark.json")
    args = parser.parse_args()
    if args.iterations < 2:
        parser.error("Use at least 2 iterations.")
    import torch
    setup = time.perf_counter()
    encoder = ClipEncoder(args.device)
    detector = YoloDetector(args.device)
    image = load_image(args.image)
    image.thumbnail((640, 480))
    encoder.image(image)
    encoder.text("a chair")
    detector.detect(image)
    cuda = encoder.device.startswith("cuda")
    synchronize = torch.cuda.synchronize if cuda else lambda: None
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    report = {
        "platform": platform.platform(), "torch": torch.__version__, "device": encoder.device,
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "load_and_warmup_s": time.perf_counter() - setup,
        "detector": measure(lambda: detector.detect(image), args.iterations, synchronize),
        "image_embedding": measure(lambda: encoder.image(image), args.iterations, synchronize),
        "query_embedding": measure(lambda: encoder.text("a chair"), args.iterations, synchronize),
        "note": "Latency on one image; excludes camera, database, LLM, network and physical stopping. Not an accuracy benchmark.",
    }
    if cuda:
        report["peak_torch_allocated_mb"] = torch.cuda.max_memory_allocated() / 1024**2
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
