"""Reproduce selected-trace plots for the compare-FMM epoch-1000 model."""

from pathlib import Path
import random
import sys

import numpy as np
import torch
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from DiffSeg.FMM_inversion_v4 import (
    FMMUnet2D_old,
    FMM_ImpedanceInversion,
)
from utils_sr.data_loader_test_fmm import (
    patch_loader_syn_inversion,
    test_loader_syn_inversion,
)
import utils_sr.FMM_utils_nonlinear as plotting


CHECKPOINT_PATH = PROJECT_DIR / (
    "output/checkpoints/FMM_inversion/compare_fmm/"
    "fmm_model_epoch_1000_bs_16_lr2e-4.pth"
)
ERROR_MODEL_PATH = PROJECT_DIR / (
    "data/original_fmm_compare/"
    "error_model_geometric_steps31_bs256_0910_005_v4.pt"
)
ERROR_BIAS_PATH = PROJECT_DIR / (
    "data/original_fmm_compare/"
    "error_model_geometric_steps31_bs256_bias_mean_0910_005_v4.pt"
)
INITIAL_NOISE_PATH = PROJECT_DIR / "data/noise_100_1_64_64.pt"
COVARIANCE_PATH = PROJECT_DIR / "data/compare/covariance_TI.pt"
TRAINING_MEAN_PATH = PROJECT_DIR / "data/compare/X_mean_training_data_1024.pt"
OUTPUT_DIR = PROJECT_DIR / "output/result/paper_R1_v4/test_original_fmm"

GPU_INDEX = 0
NUM_SAMPLES = 30
TIME_POINTS = 31
TRACE_INDICES = [15, 25, 35, 45, 55]
RANDOM_SEED = 123
IMPEDANCE_MEAN = 8.1403867
IMPEDANCE_STD = 1.0271311
SEISMIC_SIGMA = 2.054
OUTPUT_TAG = "15_25_35_45_55_compare_fmm_epoch1000"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_mask(device: torch.device) -> torch.Tensor:
    mask = torch.zeros((1, 1, 64, 64), device=device)
    mask[..., 32] = 1
    diagonal = torch.diag(torch.ones(64, device=device), 10)
    mask[..., :32, :64] += torch.flip(diagonal[:32, :64], [1])
    mask[mask > 1] = 1
    return mask


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to reproduce the epoch-1000 samples")

    seed_everything(RANDOM_SEED)
    device = torch.device(f"cuda:{GPU_INDEX}")
    torch.cuda.set_device(device)

    model = FMMUnet2D_old(
        dim=64,
        image_size=128,
        dim_mult=(1, 2, 4, 8),
        full_self_attn=(False, False, False, True),
    ).to(device)
    sampler = FMM_ImpedanceInversion(model).to(device)
    state_dict = torch.load(CHECKPOINT_PATH, map_location=device)
    state_dict = {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    sampler.model.load_state_dict(state_dict)
    sampler.eval()

    _, test_loader = test_loader_syn_inversion(bs=1)
    train_loader, _ = patch_loader_syn_inversion(per_val=1, bs=256)
    train_impedance = next(iter(train_loader)).to(device)
    test_impedance = next(iter(test_loader)).to(device)

    initial_noise = torch.load(INITIAL_NOISE_PATH, map_location="cpu")
    error_model = torch.load(ERROR_MODEL_PATH, map_location=device)
    error_bias = torch.load(ERROR_BIAS_PATH, map_location=device)
    training_covariance = torch.load(COVARIANCE_PATH, map_location=device)
    training_mean = torch.load(TRAINING_MEAN_PATH, map_location=device)
    mask = build_mask(device)

    predictions = []
    for sample_index in tqdm(range(NUM_SAMPLES), desc="compare-FMM epoch1000"):
        x_base = initial_noise[sample_index].unsqueeze(0).to(device)
        result = sampler.sample_linear_error_model(
            cond=x_base,
            x_base=x_base,
            obs=test_impedance,
            mask=mask,
            x_clean=train_impedance,
            sigma_table=error_model,
            bias=error_bias,
            Sigma=training_covariance,
            X_mean=training_mean,
            sample_steps=TIME_POINTS,
        )
        predictions.append(result[0].detach().cpu())

    predicted_impedance = torch.cat(predictions, dim=0)
    predicted_impedance = predicted_impedance * IMPEDANCE_STD + IMPEDANCE_MEAN
    true_impedance = test_impedance.detach().cpu() * IMPEDANCE_STD + IMPEDANCE_MEAN

    forward_model = plotting.SeismicForward(device=device, dtype=torch.float32)
    predicted_seismic = forward_model(predicted_impedance.to(device)).squeeze().cpu()
    true_seismic = forward_model(true_impedance.to(device)).squeeze().cpu()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plotting.day_str = OUTPUT_TAG
    plotting.plot_well_seismic_comparison(
        true_impedance,
        predicted_impedance,
        true_seismic,
        true_seismic,
        predicted_seismic,
        str(OUTPUT_DIR) + "/",
        well_indices=TRACE_INDICES,
        a=SEISMIC_SIGMA,
    )


if __name__ == "__main__":
    main()
