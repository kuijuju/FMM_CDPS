from pathlib import Path
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import datetime
import time
from DiffSeg.FMM_inversion_unconditional_v4 import FMM_ImpedanceInversion, FMMUnet2D_old
from utils_sr.data_loader_test_fmm import patch_loader_syn_inversion,test_loader_syn_inversion
import ipdb
from utils_sr.FMM_utils_compare import (
    mean_and_std,
    multiple_sample_analytical_unconditional_v2,
    plot_single_trace_compare,
)
# from utils_sr.FMM_utils_nonlinear import plot_sampling_histogram_v2,plot_training_data
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
from semivariogram import semivariance_sample


PROJECT_DIR = Path(__file__).resolve().parent


device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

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
    train_loader,val_loader = patch_loader_syn_inversion(per_val=1,bs=16)
    image_shp = valid_imp.shape
    mask = torch.zeros(image_shp)
    hd_cond_where = [32,16]
    for i in hd_cond_where:
        if i==16: mask[...,:32,:64] += torch.flip(torch.diag(torch.ones(64),10)[...,:32,:64], [1])
        else: mask[...,i] += 1
    mask[mask>1]=1
    steps = 31
    results_list = []
    TI = []
    mu_list=[];sigma_list=[]
    predicted_image=[];predicted_bt=[];
    RMSE=torch.zeros((steps-1), device='cpu', dtype=torch.float16)
    sigma_xhat0 = torch.load(PROJECT_DIR / "data/lr2_epoch545/error_model_geometric_steps31_bs256_0804_005_v4.pt", map_location=device)
    M_bias = torch.load(PROJECT_DIR / "data/lr2_epoch545/error_model_geometric_steps31_bs256_bias_mean_0804_005_v4.pt", map_location=device)
    sigma_training = torch.load(PROJECT_DIR / "data/compare/covariance_TI.pt", map_location=device) 
    xmean = torch.load(PROJECT_DIR / "data/compare/X_mean_training_data_1024.pt", map_location=device)
    for train_imp, test_imp in tqdm(zip(train_loader, test_loader)):
        train_imp = train_imp.to(device)
        test_imp = test_imp.to(device)
        x_base = torch.randn_like(train_imp).to(device)
        cond = x_base.to(device)
        mask = mask.to(device)
        sigma_xhat0.to(device)
        x,t_values,vel_norms,score_norms,score_norms_like,score_norms_like_weight,pred_image_uncon,pred_bt_uncon,wrmse1,mse,\
        log_like,vel_update_norm_10,obs_noise,vel_mean_10,vel_update_mean_10,weighted,post_mu,post_Sigma\
        = FMM.sample_linear_unconditional(cond=cond,x_base=x_base,obs = test_imp,mask=mask,x_clean=train_imp,sigma_table=sigma_xhat0,bias=M_bias,Sigma=sigma_training,X_mean=xmean,sample_steps=steps)
        mu_list.append(post_mu.detach().cpu())
        sigma_list.append(post_Sigma.detach().cpu())
        predicted_image.append(pred_image_uncon)
        predicted_bt.append(pred_bt_uncon)
    save_path = f"{PROJECT_DIR}/output/result/paper_R1_v4/2unconditional_modeling/"
    bt_true,bt_pred,wrmse = multiple_sample_analytical_unconditional_v2(t_values,predicted_image,predicted_bt,sigma_training)
    pred_matrix = torch.stack(bt_pred).detach().cpu()[:, :].numpy()
    true_matrix = torch.stack(bt_true).detach().cpu()[:, :].numpy()
    def plot_unconditional_profile_map(pred_matrix,true_matrix,steps=28):
        pred_matrix_last = pred_matrix[:,steps,:].reshape(4,64,64)
        true_matrix_last = true_matrix[:,steps,:].reshape(4,64,64)
        fig, axs = plt.subplots(2, 4, figsize=(16, 10))
        v_min = min(pred_matrix_last.min(), true_matrix_last.min())
        v_max = max(pred_matrix_last.max(), true_matrix_last.max())
        for i in range(4):
            ax_top = axs[0, i]
            im_top = ax_top.imshow(pred_matrix_last[i], cmap='jet', vmin=v_min, vmax=v_max)
            ax_top.set_title(f"Sample {i+1} - Predicted $b_t$", fontsize=16)
            ax_bottom = axs[1, i]
            im_bottom = ax_bottom.imshow(true_matrix_last[i], cmap='jet', vmin=v_min, vmax=v_max)
            ax_bottom.set_title(f"Sample {i+1} - Analytical $b_t$", fontsize=16)
        fig.tight_layout()
        fig.subplots_adjust(right=0.90, top=0.88, wspace=0.15, hspace=0.2)
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.68])  
        cbar = fig.colorbar(im_bottom, cax=cbar_ax)
        cbar.set_label('Velocity', fontsize=16)
        cbar.ax.tick_params(labelsize=16)
        fig.tick_params(axis='both', labelsize=16)

        fig.suptitle("2D Spatial Velocity Profile Comparison: Predicted vs. Analytical $b_t$", 
                    fontsize=14)
        save_path = f"{PROJECT_DIR}/output/result/paper_v4_lr25/analytical/unconditional/"
        plt.savefig(save_path + 'velocity_2d_comparison_4x2_step' +str(steps)+'_of_30_'+ day_str + '.png', dpi=300, bbox_inches='tight')
        plt.savefig(save_path + 'velocity_2d_comparison_4x2_step' +str(steps)+'_of_30_'+ day_str + '.pdf', bbox_inches='tight')
        plt.close()
    plot_unconditional_profile_map(pred_matrix,true_matrix,steps=28)


 
