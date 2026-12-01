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
from utils_sr.FMM_utils_compare import (
    mean_and_std,
    multiple_sample_analytical_conditional_v2,
    plot_comprehensive_analysis,
)


PROJECT_DIR = Path(__file__).resolve().parent


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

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
    steps = 31
    results_list = []
    mu_list=[];sigma_list=[]
    predicted_image=[];predicted_bt=[];
    RMSE=torch.zeros((steps-1), device='cpu', dtype=torch.float16)
    # noise = torch.load(PROJECT_DIR / "data/noise_100_1_64_64.pt")
    noise = torch.randn(100,1,64,64)
    sigma_xhat0 = torch.load(PROJECT_DIR / "data/lr2_epoch545/error_model_geometric_steps31_bs256_0804_005_v4.pt", map_location=device)
    M_bias = torch.load(PROJECT_DIR / "data/lr2_epoch545/error_model_geometric_steps31_bs256_bias_mean_0804_005_v4.pt", map_location=device)

    sigma_training = torch.load(PROJECT_DIR / "data/compare/covariance_TI.pt", map_location=device)
    xmean = torch.load(PROJECT_DIR / "data/compare/X_mean_training_data_1024.pt", map_location=device)
    for i in tqdm(range(2)):
        for train_imp, test_imp in tqdm(zip(train_loader, test_loader)):
            train_imp = train_imp.to(device)
            test_imp = test_imp.to(device)
            x_base = noise[i,:,:,:].unsqueeze(0).to(device)
            cond = x_base.to(device)
            mask = mask.to(device)
            sigma_xhat0.to(device)
            x,t_values,vel_norms,score_norms,score_norms_like,score_norms_like_weight,pred_image,pred_bt,wrmse1,mse,\
            log_like,vel_update_norm_10,obs_noise,vel_mean_10,vel_update_mean_10,weighted,post_mu,post_Sigma\
            = FMM.sample_linear_error_model(cond=cond,x_base=x_base,obs = test_imp,mask=mask,x_clean=train_imp,sigma_table=sigma_xhat0,bias=M_bias,Sigma=sigma_training,X_mean=xmean,sample_steps=steps)
            mu_list.append(post_mu.detach().cpu())
            sigma_list.append(post_Sigma.detach().cpu())
            results_list.append(x.detach().cpu())
            predicted_image.append(pred_image)
            predicted_bt.append(pred_bt)
    ipdb.set_trace()
    t_values = np.append(t_values,[0.999])
    t_values = torch.from_numpy(t_values).to(torch.float64)
    bt_pred,bt_true,rmse = multiple_sample_analytical_conditional_v2(mask,t_values,predicted_image,predicted_bt,post_mu,post_Sigma)
    pred_matrix = torch.stack(bt_pred).detach().cpu().numpy()
    true_matrix = torch.stack(bt_true).detach().cpu().numpy()
    save_path = f"{inference_dir}/"
    plot_comprehensive_analysis(pred_matrix[:,-1,31:], true_matrix[:,-1,31:],pred_matrix[:,-1,:31],true_matrix[:,-1,:31], save_path,label1='well1',label2='well2',legend_label=True)
    rmse_matrix = np.array([
                r.detach().cpu().numpy() if isinstance(r, torch.Tensor) else np.array(r)
                for r in rmse
            ])
    mean_wrmse = np.mean(rmse_matrix, axis=0)
    std_wrmse = np.std(rmse_matrix, axis=0)
    def wrmse_mean_and_std(mean_wrmse,std_wrmse):
        steps = np.arange(1,31)
        plt.figure(figsize=(8,6))
        plt.plot(
            steps,
            mean_wrmse,
            marker='o',
            linewidth=2,
            label='Mean RMSE'
        )
        plt.fill_between(
            steps,
            mean_wrmse - std_wrmse,
            mean_wrmse + std_wrmse,
            alpha=0.3,
            label='± std'
        )
        plt.xlabel('Sampling Step', fontsize=20)
        plt.ylabel('RMSE', fontsize=20)
        plt.xlim(0.5, len(mean_wrmse) + 0.5)
        plt.ylim(bottom=0)
        plt.xticks([1, 5, 10, 15, 20, 25, 30])
        plt.tick_params(axis='both', which='major', labelsize=18)
        plt.legend(fontsize=16)
        plt.tight_layout()
        plt.savefig(f"{PROJECT_DIR}/output/result/paper_v4_lr25/analytical/linear/rmse_mean_std_withdot.png", dpi=600)
        plt.savefig(f"{PROJECT_DIR}/output/result/paper_v4_lr25/analytical/linear/rmse_mean_std_withdot.pdf")
        plt.close()
    wrmse_mean_and_std(mean_wrmse,std_wrmse)
    ipdb.set_trace()
    t_values_cut0 = t_values[1:]
    for i in ([6,8]):
        for trace_idx in ([10,20,30,32,40]):
            fig, axs = plt.subplots(2, 2, figsize=(12, 10))
            axs_flat = axs.flatten()
            for idx, j in enumerate(([10,20,30,50])):
                ax = axs_flat[idx]
                y_pred = pred_matrix[i, :,j ,trace_idx]
                y_true = true_matrix[i, :,j ,trace_idx]
                if idx == 0:
                    ax.plot(t_values_cut0.detach().cpu().numpy(), y_pred, color='gray', alpha=0.8, linewidth=2, label=r"Predicted $b_t$")
                    ax.plot(t_values_cut0.detach().cpu().numpy(), y_true, color='darkred', linestyle='--', alpha=0.8, linewidth=2, label=r"Analytical $b_t$")
                    ax.legend(fontsize=16) 
                else:
                    ax.plot(t_values_cut0.detach().cpu().numpy(), y_pred, color='gray', alpha=0.8, linewidth=2)
                    ax.plot(t_values_cut0.detach().cpu().numpy(), y_true, color='darkred', linestyle='--', alpha=0.8, linewidth=2)

                ax.set_xlabel('Time (t)', fontsize=20)
                ax.set_ylabel('b_t Value', fontsize=20)
                ax.set_title(f"pixel {idx+1} Evolution", fontsize=20)
                ax.grid(True, linestyle=':', alpha=0.6)
                ax.tick_params(axis='both', labelsize=20)
            plt.tight_layout()
            plt.savefig(f"{PROJECT_DIR}/output/result/paper_v4_lr25/analytical/linear/"
                        + 'one_pixel_bt_' + day_str + '_sample_'+ str(i)+'traces_' +str(trace_idx)+'.png', 
                        dpi=300, bbox_inches='tight')
            plt.savefig(f"{PROJECT_DIR}/output/result/paper_v4_lr25/analytical/linear/"
                        + 'one_pixel_bt_' + day_str + '_sample_'+ str(i)+ 'traces_'+str(trace_idx)+'.pdf', 
                        dpi=300, bbox_inches='tight')
            plt.close()

    ipdb.set_trace()

    mean_and_std(mask,post_mu,post_Sigma,results_list,day_str)
