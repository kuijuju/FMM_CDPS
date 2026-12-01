"""Evaluate unconditional samples from every periodic compare_fmm checkpoint.

This uses the same 'sample_linear_unconditional_v2' method and 31 sampling
steps as sample_FMM_unconditional_linear_new_analytical.py.  Statistics are
computed after the same impedance denormalization used by that script.
"""

import argparse
import re
from pathlib import Path

import torch

from DiffSeg.FMM_inversion_unconditional_v4 import (
    FMMUnet2D_old,
    FMM_ImpedanceInversion,
)


PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = PROJECT_DIR / "output/checkpoints/FMM_inversion/compare_fmm"
OUTPUT_FILE = CHECKPOINT_DIR / "compare_fmm_unconditional_1000_samples_stats.txt"
IMPEDANCE_MEAN = 8.1403867
IMPEDANCE_STD = 1.0271311


def checkpoint_epoch(path: Path) -> int:
    match = re.search(r"epoch_(\d+)", path.name)
    if match is None:
        raise ValueError(f"Cannot determine epoch from {path.name}")
    return int(match.group(1))


def write_results(results, num_samples: int, batch_size: int, sample_steps: int) -> None:
    lines = [
        "# Unconditional sampling statistics from compare_fmm periodic checkpoints",
        "# sampler=sample_linear_unconditional_v2; values denormalized as x * 1.0271311 + 8.1403867",
        f"# samples_per_checkpoint={num_samples}; batch_size={batch_size}; sample_steps={sample_steps}",
        "epoch\tcheckpoint\tmean\tstd",
    ]
    lines.extend(
        f"{epoch}\t{path.name}\t{mean:.10f}\t{std:.10f}"
        for epoch, path, mean, std in results
    )
    OUTPUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_model(device: torch.device) -> FMM_ImpedanceInversion:
    model = FMMUnet2D_old(
        dim=64,
        image_size=128,
        dim_mult=(1, 2, 4, 8),
        full_self_attn=(False, False, False, True),
    ).to(device)
    return FMM_ImpedanceInversion(model).to(device)


def sample_statistics(fmm, checkpoint: Path, device: torch.device, num_samples: int,
                      batch_size: int, sample_steps: int):
    state_dict = torch.load(checkpoint, map_location=device)
    state_dict = {
        key[7:] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    fmm.model.load_state_dict(state_dict)
    fmm.eval()

    torch.manual_seed(20260909)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(20260909)

    value_sum = torch.zeros((), dtype=torch.float64, device=device)
    value_sq_sum = torch.zeros((), dtype=torch.float64, device=device)
    value_count = 0
    with torch.no_grad():
        for first_index in range(0, num_samples, batch_size):
            current_batch_size = min(batch_size, num_samples - first_index)
            x_base = torch.randn(current_batch_size, 1, 64, 64, device=device)
            generated, _ = fmm.sample_linear_unconditional_v2(
                cond=x_base,
                x_base=x_base,
                obs=x_base,
                x_clean=x_base,
                sample_steps=sample_steps,
            )
            generated = generated.to(torch.float64).mul_(IMPEDANCE_STD).add_(IMPEDANCE_MEAN)
            value_sum += generated.sum()
            value_sq_sum += generated.square().sum()
            value_count += generated.numel()

    mean = (value_sum / value_count).item()
    variance = (value_sq_sum / value_count - mean ** 2).clamp_min(0).item()
    return mean, variance ** 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sample-steps", type=int, default=31)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate only the first N checkpoints (for a smoke test).")
    args = parser.parse_args()
    if args.num_samples <= 0 or args.batch_size <= 0 or args.sample_steps <= 1:
        raise ValueError("num-samples and batch-size must be positive; sample-steps must exceed 1")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    checkpoints = sorted(CHECKPOINT_DIR.glob("fmm_model_epoch_*.pth"), key=checkpoint_epoch)
    if args.limit is not None:
        checkpoints = checkpoints[:args.limit]
    if not checkpoints:
        raise FileNotFoundError(f"No periodic checkpoints found in {CHECKPOINT_DIR}")

    fmm = load_model(device)
    results = []
    for checkpoint in checkpoints:
        epoch = checkpoint_epoch(checkpoint)
        mean, std = sample_statistics(
            fmm, checkpoint, device, args.num_samples, args.batch_size, args.sample_steps
        )
        results.append((epoch, checkpoint, mean, std))
        write_results(results, args.num_samples, args.batch_size, args.sample_steps)
        print(f"epoch {epoch}: mean={mean:.10f}, std={std:.10f}", flush=True)


if __name__ == "__main__":
    main()
