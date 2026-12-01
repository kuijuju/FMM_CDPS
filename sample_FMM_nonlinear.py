from pathlib import Path
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import datetime
import time
import random
import gc
from DiffSeg.FMM_inversion_nonlinear import FMM_ImpedanceInversion, FMMUnet2D_old
from utils_sr.data_loader_test_fmm import patch_loader_syn_inversion,test_loader_syn_inversion
import ipdb
from utils_sr.metrics import evaluate_posterior_ssim_logs
from utils_sr.FMM_utils_nonlinear import (
    SeismicForward,
    plot_map_training_data,
    plot_mean_std_imp,
    plot_mean_std_seismic,
    plot_training_data,
    plot_well_seismic_comparison,
)


PROJECT_DIR = Path(__file__).resolve().parent


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(1004)

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

day = datetime.datetime.now()
day_str = day.strftime('%m_%d_%H_%M')

def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

def _to_float_list(xs):
    out = []
    for v in xs:
        if hasattr(v, "detach"):
            v = v.detach().cpu().item()
        out.append(float(v))
    return out

if __name__ == '__main__':
    dim = 32
    img_size = 128
    batch_size = 8
    time_steps = 1000
    sampling_time_steps = 1000
    mask_channels = 6
    self_condition = False
    save_uncertainty = False
    input_img_channels = 1
    input_cond_channels = 3
    stride = 64

    load_model_from = PROJECT_DIR / "output/checkpoints/fmm_model_weights_epoch_545_bs_16_lr25_08_01_14_33_0.39856284300782785.pth"
    inference_dir = PROJECT_DIR / "output/inference"
    os.makedirs(inference_dir, exist_ok=True)

    model = FMMUnet2D_old(
        dim=64,
        image_size=128,
        dim_mult=(1, 2, 4, 8),
        full_self_attn=(False, False, False, True)
    ).to(device)
    FMM = FMM_ImpedanceInversion(model).to(device)
    state_dict = torch.load(load_model_from, map_location=device)
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k.replace("module.", "") if k.startswith("module.") else k
        new_state_dict[name] = v
    FMM.model.load_state_dict(new_state_dict)
    FMM.eval()

    predict_images_all = []
    label_all = []
    TRAINING_TIME = []
    tic1 = time.time()
    valid_imp = torch.empty(1, 1, 64, 64, device=device).uniform_(0, 1)
    test_dataset,test_loader= test_loader_syn_inversion(bs=1)
    train_loader,val_loader = patch_loader_syn_inversion(per_val=1,bs=1)
    image_shp = valid_imp.shape
    steps = 31
    # noise = torch.load(PROJECT_DIR / "data/noise_100_1_64_64.pt", map_location=device)
    
    sigma_xhat0 = torch.load(PROJECT_DIR / "data/lr2_epoch545/error_model_geometric_steps31_bs256_0804_005_v4.pt", map_location=device)
    M_bias = torch.load(PROJECT_DIR / "data/lr2_epoch545/error_model_geometric_steps31_bs256_bias_mean_0804_005_v4.pt", map_location=device)
    forward_model = SeismicForward(device=device,dtype=torch.float32)
    results_list = []
    likelihood = []
    Diff_Seismic=[]
    sample_TIME = []
    ip_mean= 8.1403867
    ip_std = 1.0271311
    MSE=torch.zeros((steps-1), device='cpu', dtype=torch.float16)
    WRMSE_ALL=[];WRMSE_TRACES=[]
    for train_imp, test_imp in tqdm(zip(train_loader, test_loader)):
        tic1 = time.time()
        train_imp = train_imp.to(device)
        test_imp = test_imp.to(device)
        ip_obs = test_imp * float(ip_std) + float(ip_mean)
        seis_obs_clean = forward_model(ip_obs)  
        observation_noise = (torch.randn_like(seis_obs_clean) * 2.0)
        seis_obs = seis_obs_clean + observation_noise
        for i in tqdm(range(10)):
            x_base = torch.randn_like(train_imp).to(device)
            # x_base = noise[i,:,:,:].unsqueeze(0).to(device)
            cond = x_base.to(device)
            x,t_values,vel_norms,score_norms,score_norms_like,score_norms_like_weight,predicted_image,\
            predicted_image_uncon,WRMSE_full,WRMSE_traces,log_like,vel_update_norm_10,vel_mean_10,\
            vel_update_mean_10,weighted_now_dt,ratio,Diff_seis= FMM.sample_practice_nonlinear(cond=cond,x_base=x_base,obs = test_imp,x_clean=train_imp,seis_obs = seis_obs,sigma_table=sigma_xhat0,bias=M_bias,sample_steps=steps)
            results_list.append(x)
            Diff_Seismic.append(Diff_seis)
            likelihood.append(score_norms_like)
            WRMSE_ALL.append(WRMSE_full)
            WRMSE_TRACES.append(WRMSE_traces)
            cleanup()
        toc1 = time.time()
        sample_TIME.append(toc1 - tic1)
        print("steps,100_sample_TIME:",steps,sample_TIME)
        wrmse_array = np.array(WRMSE_ALL)
        print(wrmse_array.shape)
        mean_wrmse = np.mean(wrmse_array, axis=0)
        std_wrmse = np.std(wrmse_array, axis=0)
        print('wrmse mean + std',mean_wrmse[-1],std_wrmse[-1])
        wrmse_array_traces = np.array(WRMSE_TRACES)
        print(wrmse_array_traces.shape)
        mean_wrmse_traces = np.mean(wrmse_array_traces, axis=0)
        std_wrmse_traces = np.std(wrmse_array_traces, axis=0)
        print('wrmse_traces mean + std',mean_wrmse_traces[-1],std_wrmse_traces[-1])
        loglike_array = np.array( [ [x for x in row]for row in likelihood ])
        mean_loglike = np.mean(loglike_array, axis=0)
        std_loglike = np.std(loglike_array, axis=0)
        print('loglike mean + std',mean_loglike[-1],std_loglike[-1])
        all_results_norm = torch.cat(results_list, dim=0)
        results = evaluate_posterior_ssim_logs(
            posterior_samples=all_results_norm,
            true_impedance=test_imp,
            imp_mean=8.1403867,
            imp_std=1.0271311,
            data_range=None,
            win_size=7 )
        print( f"SSIM of posterior mean: "f"{results['posterior_mean_ssim']:.4f}")
        print( f"SSIM of posterior samples: " f"{results['sample_ssim_mean']:.4f} "f"± {results['sample_ssim_std']:.4f}" )
        print( f"LogS: {results['logs_mean']:.4f}" )
        print( f"Mean log predictive density: "f"{results['mean_log_density']:.4f}")

        save_path = f"{PROJECT_DIR}/output/result/paper_R1_v4/5conditional_nonlinear/"
        ip_pre = all_results_norm * float(ip_std) + float(ip_mean)
        ip_obs = test_imp * float(ip_std) + float(ip_mean)
        ip_pre = ip_pre.cpu().detach()
        ip_obs = ip_obs.cpu().detach()
        bad_image_mask = np.isnan(ip_pre).reshape(ip_pre.shape[0], -1).any(axis=1)
        ip_pre = ip_pre[~bad_image_mask.bool()]
        seis_pre = forward_model(ip_pre.to(device)).squeeze()
        seis_obs_clean = forward_model(ip_obs.to(device)).squeeze()
        obs_noise = seis_obs_clean + torch.randn_like(seis_obs_clean)
        plot_well_seismic_comparison(ip_obs.cpu().detach(), ip_pre.cpu().detach(),  obs_noise.cpu().detach(),seis_obs_clean.cpu().detach(), seis_pre.cpu().detach(),save_path,well_indices=[15,25,35,45,55],a=2.054)
        plot_training_data(ip_pre.cpu().detach(),save_path,data_style='ip',vvmin=4.1,vvmax=12.2,IP=True,cmap='jet')
        plot_training_data(seis_pre.cpu().detach(),save_path,data_style='seismic',vvmin=seis_obs.min(),vvmax=seis_obs.max(),IP=False,cmap='seismic')
        plot_mean_std_imp(ip_pre.cpu().detach(),ip_obs.cpu().detach(),save_path)
        plot_mean_std_seismic(seis_pre.cpu().detach(),seis_obs_clean.cpu().detach(),save_path)


