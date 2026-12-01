import numpy as np
import torch
from skimage.metrics import structural_similarity


def to_numpy(x):
    """Convert a PyTorch tensor or array-like object to NumPy."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def evaluate_posterior_ssim_logs(
    posterior_samples,
    true_impedance,
    imp_mean=None,
    imp_std=None,
    data_range=None,
    win_size=7,
    std_floor=None
):
    samples = to_numpy(posterior_samples).astype(np.float64)
    truth = to_numpy(true_impedance).astype(np.float64)

    if samples.ndim != 4 or samples.shape[1] != 1:
        raise ValueError(
            "posterior_samples must have shape (N, 1, H, W), "
            f"but got {samples.shape}"
        )

    if truth.shape != (1, 1, samples.shape[2], samples.shape[3]):
        raise ValueError(
            "true_impedance must have shape (1, 1, H, W), "
            f"but got {truth.shape}"
        )

    samples = samples[:, 0, :, :]
    truth = truth[0, 0, :, :]

    if (imp_mean is None) != (imp_std is None):
        raise ValueError(
            "imp_mean and imp_std must either both be provided or both be None."
        )

    if imp_mean is not None and imp_std is not None:
        samples = samples * float(imp_std) + float(imp_mean)
        truth = truth * float(imp_std) + float(imp_mean)

    if not np.isfinite(samples).all():
        raise ValueError("posterior_samples contain NaN or Inf values.")

    if not np.isfinite(truth).all():
        raise ValueError("true_impedance contains NaN or Inf values.")

    posterior_mean = np.mean(samples, axis=0)
    posterior_std = np.std(samples, axis=0, ddof=1)

    if data_range is None:
        value_min = min(np.min(samples), np.min(truth))
        value_max = max(np.max(samples), np.max(truth))
        data_range = value_max - value_min

    data_range = float(data_range)

    if data_range <= 0:
        raise ValueError("data_range must be positive.")

    posterior_mean_ssim = structural_similarity(
        truth,
        posterior_mean,
        data_range=data_range,
        win_size=win_size,
        K1=0.01,
        K2=0.03
    )

    sample_ssim = np.asarray([
        structural_similarity(
            truth,
            sample,
            data_range=data_range,
            win_size=win_size,
            K1=0.01,
            K2=0.03
        )
        for sample in samples
    ])
    if std_floor is None:
        std_floor = max(1e-8, 1e-4 * data_range)

    posterior_std_stable = np.maximum(
        posterior_std,
        float(std_floor)
    )

    posterior_var_stable = posterior_std_stable ** 2

    logs_map = 0.5 * (
        np.log(2.0 * np.pi * posterior_var_stable)
        + (truth - posterior_mean) ** 2 / posterior_var_stable
    )

    logs_mean = np.mean(logs_map)

    mean_log_density = -logs_mean

    results = {
        "posterior_mean_ssim": float(posterior_mean_ssim),
        "sample_ssim_mean": float(np.mean(sample_ssim)),
        "sample_ssim_std": float(np.std(sample_ssim, ddof=1)),
        "sample_ssim_min": float(np.min(sample_ssim)),
        "sample_ssim_max": float(np.max(sample_ssim)),
        "sample_ssim_values": sample_ssim,
        "logs_mean": float(logs_mean),
        "mean_log_density": float(mean_log_density),
        "logs_map": logs_map,
        "posterior_mean": posterior_mean,
        "posterior_std": posterior_std,
        "truth": truth,
        "data_range": data_range,
        "std_floor": float(std_floor)
    }

    return results
