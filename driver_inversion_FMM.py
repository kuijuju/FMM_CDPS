from pathlib import Path
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from tqdm import tqdm

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from DiffSeg.FMM_inversion_v4 import FMMUnet2D_old, FMM_ImpedanceInversion
from utils_sr.data_loader_train_fmm import patch_loader_syn_inversion


PROJECT_DIR = Path(__file__).resolve().parent


RESULT_DIR = PROJECT_DIR / "output/result/no_condition/lagrangian/v7_test_0915_lr2_corrected_validation"
CHECKPOINT_DIR = PROJECT_DIR / "output/checkpoints/FMM_inversion/fmm_model_v7_test_0915_lr2_corrected_validation"
EPOCHS = 2000
BATCH_SIZE = 16
LEARNING_RATE = 2e-4
SAMPLE_STEPS = 30
HISTOGRAM_RANGE = (-3.9, 3.9)
HISTOGRAM_BINS = 100


def distributed_sum(tensor):
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def evaluate_objective(fmm, loader, device, local_rank, global_step, description,
                       is_main_process):
    """Evaluate a dataset with frozen weights, augmentation, and RNG inputs."""
    objective_generator = torch.Generator(device=device).manual_seed(
        100000 + local_rank
    )
    training_cuda_rng_state = torch.cuda.get_rng_state(device)
    training_model_rng_state = fmm.module.rng.get_state()
    torch.cuda.manual_seed(300000 + local_rank)
    fmm.module.rng.manual_seed(400000 + local_rank)
    fmm.eval()

    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    loss_sq_sum = torch.zeros((), dtype=torch.float64, device=device)
    sample_count = torch.zeros((), dtype=torch.float64, device=device)
    try:
        with torch.no_grad():
            for impedance in tqdm(loader, disable=not is_main_process,
                                  desc=description):
                impedance = impedance.to(device, non_blocking=True)
                x_base = torch.randn(
                    impedance.shape, generator=objective_generator, device=device
                )
                loss = fmm.module.compute_loss_v2(
                    impedance, x_base, global_step
                ).to(torch.float64)
                batch_size = impedance.shape[0]
                loss_sum += loss * batch_size
                loss_sq_sum += loss.square() * batch_size
                sample_count += batch_size
    finally:
        fmm.module.rng.set_state(training_model_rng_state)
        torch.cuda.set_rng_state(training_cuda_rng_state, device)

    for tensor in (loss_sum, loss_sq_sum, sample_count):
        distributed_sum(tensor)
    mean = (loss_sum / sample_count).item()
    std = torch.sqrt((loss_sq_sum / sample_count - mean ** 2).clamp_min(0)).item()
    return mean, std


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl")
    is_main_process = local_rank == 0

    seed = 2019 + local_rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    (train_loader, train_eval_loader, val_loader, train_sampler,
     train_eval_sampler, val_sampler) = patch_loader_syn_inversion(
        per_val=0.95, bs=BATCH_SIZE, split_seed=2019,
        return_train_eval=True,
    )
    model = FMMUnet2D_old(dim=64, image_size=128, dim_mult=(1, 2, 4, 8),
        full_self_attn=(False, False, False, True),).to(device)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                find_unused_parameters=True)
    fmm = DDP(FMM_ImpedanceInversion(model).to(device),
              device_ids=[local_rank], output_device=local_rank)
    optimizer = AdamW(fmm.parameters(), lr=LEARNING_RATE,
                      betas=(0.9, 0.999), weight_decay=1e-4, eps=1e-8)

    online_train_means, online_train_stds = [], []
    train_means, train_stds = [], []
    validation_means, validation_stds = [], []
    kl_scores, mean_maes, std_maes = [], [], []
    mean_mses, std_mses, distribution_scores = [], [], []
    global_step = 0
    start_time = time.time()

    for epoch in range(EPOCHS):
        train_sampler.set_epoch(epoch)
        fmm.train()
        online_train_sum = torch.zeros((), dtype=torch.float64, device=device)
        online_train_sq_sum = torch.zeros((), dtype=torch.float64, device=device)
        online_train_count = torch.zeros((), dtype=torch.float64, device=device)
        for train_imp in tqdm(train_loader, disable=not is_main_process,
                              desc=f"Train {epoch + 1}/{EPOCHS}"):
            train_imp = train_imp.to(device, non_blocking=True)
            loss = fmm.module.train_step(optimizer, train_imp, torch.randn_like(train_imp), global_step)
            batch_size = train_imp.shape[0]
            loss_tensor = torch.as_tensor(loss, dtype=torch.float64, device=device)
            online_train_sum += loss_tensor * batch_size
            online_train_sq_sum += loss_tensor.square() * batch_size
            online_train_count += batch_size
            global_step += 1
        for tensor in (online_train_sum, online_train_sq_sum, online_train_count):
            distributed_sum(tensor)
        online_train_mean = (online_train_sum / online_train_count).item()
        online_train_std = torch.sqrt(
            (online_train_sq_sum / online_train_count - online_train_mean ** 2).clamp_min(0)
        ).item()
        online_train_means.append(online_train_mean)
        online_train_stds.append(online_train_std)

        train_eval_sampler.set_epoch(0)
        train_mean, train_std = evaluate_objective(
            fmm, train_eval_loader, device, local_rank, global_step,
            f"Train-eval {epoch + 1}/{EPOCHS}", is_main_process,
        )
        train_means.append(train_mean)
        train_stds.append(train_std)

        val_sampler.set_epoch(0)
        sample_generator = torch.Generator(device=device).manual_seed(200000 + local_rank)
        training_cuda_rng_state = torch.cuda.get_rng_state(device)
        training_model_rng_state = fmm.module.rng.get_state()
        fmm.eval()
        validation_mean, validation_std = evaluate_objective(
            fmm, val_loader, device, local_rank, global_step,
            f"Validate {epoch + 1}/{EPOCHS}", is_main_process,
        )
        sample_count = torch.zeros((), dtype=torch.float64, device=device)
        real_hist = torch.zeros(HISTOGRAM_BINS, dtype=torch.float64, device=device)
        sample_hist = torch.zeros(HISTOGRAM_BINS, dtype=torch.float64, device=device)
        sample_sum = sample_sq_sum = real_sum = real_sq_sum = None
        try:
            with torch.no_grad():
                for valid_imp in tqdm(val_loader, disable=not is_main_process,
                                      desc=f"Validate {epoch + 1}/{EPOCHS}"):
                    valid_imp = valid_imp.to(device, non_blocking=True)

                    prediction = fmm.module.sample(
                        x_base=torch.randn(
                            valid_imp.shape, generator=sample_generator, device=device
                        ),
                        sample_steps=SAMPLE_STEPS,
                    )
                    if sample_sum is None:
                        sample_sum = torch.zeros_like(prediction[0], dtype=torch.float64)
                        sample_sq_sum = torch.zeros_like(sample_sum)
                        real_sum = torch.zeros_like(sample_sum)
                        real_sq_sum = torch.zeros_like(sample_sum)
                    sample_sum += prediction.sum(dim=0, dtype=torch.float64)
                    sample_sq_sum += prediction.pow(2).sum(dim=0, dtype=torch.float64)
                    real_sum += valid_imp.sum(dim=0, dtype=torch.float64)
                    real_sq_sum += valid_imp.pow(2).sum(dim=0, dtype=torch.float64)
                    sample_count += valid_imp.shape[0]
                    low, high = HISTOGRAM_RANGE
                    real_hist += torch.histc(valid_imp.clamp(low, high), HISTOGRAM_BINS, low, high).to(torch.float64)
                    sample_hist += torch.histc(prediction.clamp(low, high), HISTOGRAM_BINS, low, high).to(torch.float64)
        finally:
            fmm.module.rng.set_state(training_model_rng_state)
            torch.cuda.set_rng_state(training_cuda_rng_state, device)

        for tensor in (sample_count, real_hist,
                       sample_hist, sample_sum, sample_sq_sum, real_sum, real_sq_sum):
            distributed_sum(tensor)
        sample_mean = sample_sum / sample_count
        real_mean = real_sum / sample_count
        sample_std = (sample_sq_sum / sample_count - sample_mean.pow(2)).clamp_min(0).sqrt()
        real_std = (real_sq_sum / sample_count - real_mean.pow(2)).clamp_min(0).sqrt()
        mean_mae = (sample_mean - real_mean).abs().mean().item()
        std_mae = (sample_std - real_std).abs().mean().item()
        mean_mse = (sample_mean - real_mean).square().mean().item()
        std_mse = (sample_std - real_std).square().mean().item()
        p_real = real_hist / real_hist.sum().clamp_min(1)
        p_sample = sample_hist / sample_hist.sum().clamp_min(1)
        kl_score = (p_real * (p_real.clamp_min(1e-12).log() - p_sample.clamp_min(1e-12).log())).sum().item()
        distribution_score = kl_score + mean_mae + std_mae

        validation_means.append(validation_mean)
        validation_stds.append(validation_std)
        kl_scores.append(kl_score)
        mean_maes.append(mean_mae)
        std_maes.append(std_mae)
        mean_mses.append(mean_mse)
        std_mses.append(std_mse)
        distribution_scores.append(distribution_score)

        if is_main_process:
            metrics = np.column_stack((
                np.arange(1, epoch + 2), online_train_means, online_train_stds,
                train_means, train_stds,
                validation_means, validation_stds, kl_scores, mean_maes,
                std_maes, mean_mses, std_mses, distribution_scores,
            ))
            np.save(os.path.join(RESULT_DIR, "training_validation_metrics.npy"), metrics)
            np.save(os.path.join(RESULT_DIR, "latest_sample_mean.npy"), sample_mean.float().cpu().numpy())
            np.save(os.path.join(RESULT_DIR, "latest_sample_std.npy"), sample_std.float().cpu().numpy())
            np.savetxt(
                os.path.join(RESULT_DIR, "training_validation_metrics.txt"), metrics,
                header="epoch online_train_objective_mean online_train_objective_std train_eval_objective_mean train_eval_objective_std validation_objective_mean validation_objective_std KL_real_to_sample sample_mean_MAE sample_std_MAE sample_mean_MSE sample_std_MSE distribution_score",
            )
            print(
                f"Epoch {epoch + 1}: online_train_obj={online_train_mean:.6f}, "
                f"train_eval_obj={train_mean:.6f}, "
                f"val_obj={validation_mean:.6f}, KL={kl_score:.6f}, "
                f"mean_MAE={mean_mae:.6f}, std_MAE={std_mae:.6f}, "
                f"mean_MSE={mean_mse:.6f}, std_MSE={std_mse:.6f}, "
                f"score={distribution_score:.6f}"
            )
            np.save(os.path.join(RESULT_DIR, "training_time.npy"),
                    np.asarray([time.time() - start_time], dtype=np.float64))
        dist.barrier()
        torch.cuda.empty_cache()

    if is_main_process:
        epochs = np.arange(1, EPOCHS + 1)
        train_losses = np.asarray(train_means, dtype=np.float64)
        online_train_losses = np.asarray(online_train_means, dtype=np.float64)
        validation_losses = np.asarray(validation_means, dtype=np.float64)
        np.save(os.path.join(RESULT_DIR, "final_train_losses.npy"), train_losses)
        np.save(os.path.join(RESULT_DIR, "final_online_train_losses.npy"), online_train_losses)
        np.save(os.path.join(RESULT_DIR, "final_validation_losses.npy"), validation_losses)
        torch.save(model.state_dict(), os.path.join(
            CHECKPOINT_DIR, f"final_model_epoch_{EPOCHS}.pth"
        ))

        figure, axis = plt.subplots(figsize=(10, 6))
        axis.plot(epochs, train_losses, label="Training loss", linewidth=1.5)
        axis.plot(epochs, validation_losses, label="Validation loss", linewidth=1.5)
        axis.set_xlabel("Epoch", fontsize=22)
        axis.set_ylabel("Loss", fontsize=22)
        axis.tick_params(axis="both", labelsize=18)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=18)
        figure.tight_layout()
        figure.savefig(os.path.join(RESULT_DIR, "training_validation_loss.png"), dpi=600)
        figure.savefig(os.path.join(RESULT_DIR, "training_validation_loss.pdf"))
        plt.close(figure)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
