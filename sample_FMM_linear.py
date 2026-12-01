from pathlib import Path
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import datetime
import time
from DiffSeg.FMM_inversion_v4 import FMM_ImpedanceInversion, FMMUnet2D_old
from utils_sr.data_loader_test_fmm import patch_loader_syn_inversion,test_loader_syn_inversion
import ipdb
from utils_sr.FMM_utils import (
    calculate_wrmse_sampling_steps,
    plot_mean_std_with_wells_analytical,
    plot_true_section_with_wells,
    plot_true_well,
    plot_wrmse_curve,
    separate_and_plot_wells_analytical,
)


PROJECT_DIR = Path(__file__).resolve().parent


device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")

day = datetime.datetime.now()
day_str = day.strftime('%m_%d_%H_%M')

if __name__ == '__main__':
    dim = 32
    batch_size = 8
    time_steps = 1000
    sampling_time_steps = 1000

    load_model_from = PROJECT_DIR / "output/checkpoints/fmm_model_weights_epoch_545_bs_16_lr25_08_01_14_33_0.39856284300782785.pth"
    inference_dir = PROJECT_DIR / "output/inference"
    os.makedirs(inference_dir, exist_ok=True)

    model = FMMUnet2D_old(
        dim=64,
        image_size=128,
        dim_mult=(1, 2, 4, 8),
        full_self_attn=(False, False, False, True)).to(device)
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
    train_loader,val_loader = patch_loader_syn_inversion(per_val=1,bs=256)
    image_shp = valid_imp.shape
    mask = torch.zeros(image_shp)
    hd_cond_where = [32,16]
    for i in hd_cond_where:
        if i==16: mask[...,:32,:64] += torch.flip(torch.diag(torch.ones(64),10)[...,:32,:64], [1])
        else: mask[...,i] += 1
    mask[mask>1]=1
    steps = 101
    results_list = []
    TI = []
    bt_true = []
    bt_pred = []
    MSE=torch.zeros((steps-1), device='cpu', dtype=torch.float16)
    WRMSE=[]
    MSE_all=[]
    loglike_score=[]


    sigma_xhat0 = torch.load(PROJECT_DIR / "data/lr2_epoch545/error_model_geometric_steps31_bs256_0804_005_v4.pt", map_location=device)
    M_bias = torch.load(PROJECT_DIR / "data/lr2_epoch545/error_model_geometric_steps31_bs256_bias_mean_0804_005_v4.pt", map_location=device)

    noise = torch.load(PROJECT_DIR / "data/noise_100_1_64_64.pt")
    sigma_training = torch.load(PROJECT_DIR / "data/compare/covariance_TI.pt", map_location=device)
    xmean = torch.load(PROJECT_DIR / "data/compare/X_mean_training_data_1024.pt", map_location=device)
    analytical_mean = torch.load(PROJECT_DIR / "data/analytical_mean.pt", map_location=device)
    analytical_sigma = torch.load(PROJECT_DIR / "data/analytical_sigma.pt", map_location=device)
    results_all = torch.load(PROJECT_DIR / "data/lr25_epoch545/linear_100samples_30steps_pred_ip.pt", map_location=device)
    for i in tqdm(range(100)):
        for train_imp, test_imp in tqdm(zip(train_loader, test_loader)):
            train_imp = train_imp.to(device)
            test_imp = test_imp.to(device)
            x_base = noise[i,:,:,:].unsqueeze(0).to(device)
            cond = x_base.to(device)
            mask = mask.to(device)
            sigma_xhat0.to(device)
            x,t_values,vel_norms,score_norms,score_norms_like,score_norms_like_weight,predicted_image,predicted_bt,wrmse1,mse,\
            log_like,vel_update_norm_10,obs_noise,vel_mean_10,vel_update_mean_10,weighted,post_mu,post_Sigma\
            = FMM.sample_linear_error_model(cond=cond,x_base=x_base,obs = test_imp,mask=mask,x_clean=train_imp,sigma_table=sigma_xhat0,bias=M_bias,Sigma=sigma_training,X_mean=xmean,sample_steps=steps)
            results_list.append(x.detach().cpu())
            WRMSE.append(wrmse1)
            MSE_all.append(mse)
            loglike_score.append(score_norms_like)
    save_path = f"{PROJECT_DIR}/output/result/paper_R1_v4/test_original_fmm/100steps/"
    results_all = torch.cat(results_list, dim=0).detach().cpu().numpy()
    results_all = results_all * 1.0271311 + 8.1403867
    predicted_imp = results_all
    true_imp = test_imp[0,0,:,:]
    true_imp = true_imp * 1.0271311 + 8.1403867
    analytical_sigma = analytical_sigma*1.0271311
    separate_and_plot_wells_analytical(torch.tensor(predicted_imp), torch.tensor(true_imp), mask, analytical_mean, analytical_sigma, save_path)
    plot_mean_std_with_wells_analytical(results_all, analytical_mean, analytical_sigma, save_path)

    wrmse_array = np.array(WRMSE)
    loglike_array = np.array( [ [x.detach().cpu().item() for x in row]for row in loglike_score ])
    mean_wrmse = np.mean(wrmse_array, axis=0)
    std_wrmse = np.std(wrmse_array, axis=0)
    mean_loglike = np.mean(loglike_array, axis=0)
    std_loglike = np.std(loglike_array, axis=0)

    test_imp = test_imp * 1.0271311 + 8.1403867
    x = x * 1.0271311 + 8.1403867
    plot_true_well(test_imp.cpu().detach())
    plot_true_section_with_wells(test_imp.cpu().detach())

    mask_flat_bool = (mask.view(-1) > 0).cpu()
    t_values = np.append(t_values[1:],[0.999])
    t_values = torch.from_numpy(t_values).to(torch.float64)