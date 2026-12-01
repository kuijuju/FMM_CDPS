import numpy as np
import torch
import random
from tqdm import tqdm
import matplotlib.pyplot as plt
from utils_sr.data_loader_test_fmm import patch_loader_syn_inversion
from os.path import join as pjoin
import scipy.io as sio
import os
# from histogram import calculate_dataset_stats
def calculate_dataset_stats():
    img_dir = "/home/shendi_gjh_zl/data/Training_data_synthetic_channel/Facies/"
    imp_dir = "/home/shendi_gjh_zl/data/Training_data_synthetic_channel/Ip/"
    
    print("calculate mean and std")
    all_impedance = []
    total_samples = 3072
    
    for sample_idx in range(total_samples):
        if sample_idx % 500 == 0: 
            print(f"{sample_idx}/{total_samples}")
            
        for imp_id in range(16): 
            imp_path = os.path.join(imp_dir, f"{sample_idx}_{imp_id}.pt")
            if os.path.exists(imp_path):
                try:
                    impedance = torch.load(imp_path)
                    if impedance.dim() == 2:
                        impedance = impedance.unsqueeze(0)
                    all_impedance.append(impedance)
                except:
                    print(f"Warning: Error load {imp_path}")
                    continue
    
    if not all_impedance:
        raise ValueError("No impedance data files found!")
    
    all_impedance = torch.cat(all_impedance, dim=0)
    mean = all_impedance.mean().item()
    std = all_impedance.std().item()
    
    print(f"number: {len(all_impedance)}")
    print(f"Mean: {mean:.4f}, Std: {std:.4f}")
    print(f"data range: [{all_impedance.min().item():.4f}, {all_impedance.max().item():.4f}]")
    
    return mean, std

def calculate_semivariogram_directional(impedance_data, max_lag=None, num_lags=20):
    """
    
    Parameters:
    - impedance_data: numpy array of shape (80, 100)
    - max_lags
    - num_lags
    
    Returns:
    - lags
    - semivariance_h: Horizontal direction
    - semivariance_v: Vertical direction
    """
    H, W = impedance_data.shape
    
    if max_lag is None:
        max_lag_h = W // 2  
        max_lag_v = H // 2 
    else:
        max_lag_h = max_lag_v = max_lag
    
    lags_h = np.linspace(0, max_lag_h, num_lags + 1)
    lags_v = np.linspace(0, max_lag_v, num_lags + 1)
    lag_centers_h = (lags_h[:-1] + lags_h[1:]) / 2
    lag_centers_v = (lags_v[:-1] + lags_v[1:]) / 2
    
    semivariance_h = np.zeros(num_lags)
    semivariance_v = np.zeros(num_lags)
    counts_h = np.zeros(num_lags)
    counts_v = np.zeros(num_lags)
    
    for h in range(H):
        for lag in range(1, min(W, max_lag_h + 1)):
            lag_idx = np.digitize(lag, lags_h) - 1
            if lag_idx < num_lags:
                diffs = (impedance_data[h, :-lag] - impedance_data[h, lag:]) ** 2
                semivariance_h[lag_idx] += np.sum(diffs)
                counts_h[lag_idx] += len(diffs)
    
    for w in range(W):
        for lag in range(1, min(H, max_lag_v + 1)):
            lag_idx = np.digitize(lag, lags_v) - 1
            if lag_idx < num_lags:
                diffs = (impedance_data[:-lag, w] - impedance_data[lag:, w]) ** 2
                semivariance_v[lag_idx] += np.sum(diffs)
                counts_v[lag_idx] += len(diffs)
    
    valid_h = counts_h > 0
    valid_v = counts_v > 0
    
    semivariance_h[valid_h] = semivariance_h[valid_h] / (2 * counts_h[valid_h])
    semivariance_h[~valid_h] = np.nan
    
    semivariance_v[valid_v] = semivariance_v[valid_v] / (2 * counts_v[valid_v])
    semivariance_v[~valid_v] = np.nan
    
    return lag_centers_h, semivariance_h, lag_centers_v, semivariance_v

def calculate_average_semivariogram_60_samples(imp_mean,imp_std,num_lags=20, random_seed=42):
    """
    Parameters:
    - num_lags
    - random_seed
    """
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    train_loader, val_loader = patch_loader_syn_inversion()
    
    all_indices = list(range(len(train_loader.dataset)))
    selected_indices = random.sample(all_indices, 1000)
    print("selected_indices:",selected_indices)
    
    print(f"random choice {len(selected_indices)} ...")
    
    all_semivariance_h = []
    all_semivariance_v = []
    all_lags_h = []
    all_lags_v = []
    
    for idx in tqdm(selected_indices):
        impedance = train_loader.dataset[idx]
        
        impedance_single = impedance[0].numpy()  # shape (80, 100)
        impedance_single = impedance_single* imp_std + imp_mean
        lags_h, semivariance_h, lags_v, semivariance_v = calculate_semivariogram_directional(
            impedance_single, num_lags=num_lags
        )
        
        all_semivariance_h.append(semivariance_h)
        all_semivariance_v.append(semivariance_v)
        all_lags_h.append(lags_h)
        all_lags_v.append(lags_v)
    
    all_semivariance_h = np.array(all_semivariance_h)  # shape: (60, num_lags)
    all_semivariance_v = np.array(all_semivariance_v)  # shape: (60, num_lags)
    
    avg_semivariance_h = np.nanmean(all_semivariance_h, axis=0)
    avg_semivariance_v = np.nanmean(all_semivariance_v, axis=0)
    
    avg_lags_h = np.mean(all_lags_h, axis=0)
    avg_lags_v = np.mean(all_lags_v, axis=0)
    
    return (avg_lags_h, avg_semivariance_h, avg_lags_v, avg_semivariance_v, 
            all_semivariance_h, all_semivariance_v)

def calculate_semivariogram_for_test_data(test_impedance, num_lags=25):
    """
    Parameters:
    - test_impedance: torch Tensor of shape (16, 1, 80, 100)
    - num_lags
    """
    num_samples = test_impedance.shape[0]
    
    all_semivariance_h_test = []
    all_semivariance_v_test = []
    all_lags_h_test = []
    all_lags_v_test = []
    
    print(f"Calculate the semivariogram of the test data ({num_samples} )...")
    
    for i in tqdm(range(num_samples)):
        impedance_single = test_impedance[i, 0] 
        
        lags_h, semivariance_h, lags_v, semivariance_v = calculate_semivariogram_directional(
            impedance_single, num_lags=num_lags
        )
        
        all_semivariance_h_test.append(semivariance_h)
        all_semivariance_v_test.append(semivariance_v)
        all_lags_h_test.append(lags_h)
        all_lags_v_test.append(lags_v)
    
    all_semivariance_h_test = np.array(all_semivariance_h_test)
    all_semivariance_v_test = np.array(all_semivariance_v_test)
    
    avg_semivariance_h_test = np.nanmean(all_semivariance_h_test, axis=0)
    avg_semivariance_v_test = np.nanmean(all_semivariance_v_test, axis=0)
    
    avg_lags_h_test = np.mean(all_lags_h_test, axis=0)
    avg_lags_v_test = np.mean(all_lags_v_test, axis=0)
    
    return (avg_lags_h_test, avg_semivariance_h_test, 
            avg_lags_v_test, avg_semivariance_v_test,
            all_semivariance_h_test, all_semivariance_v_test)

def plot_comparison_semivariogram(train_results,test_results,epoch):
    """ 
    Parameters:
    - train_results:  (avg_lags_h, avg_semivariance_h, avg_lags_v, avg_semivariance_v)
    - test_results:  (avg_lags_h_test, avg_semivariance_h_test, avg_lags_v_test, avg_semivariance_v_test)
    """
    (avg_lags_h_train, avg_semivariance_h_train, 
     avg_lags_v_train, avg_semivariance_v_train) = train_results
     
    (avg_lags_h_test, avg_semivariance_h_test, 
     avg_lags_v_test, avg_semivariance_v_test) = test_results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    ax1.plot(avg_lags_h_train, avg_semivariance_h_train, 'b-o', 
             linewidth=2, markersize=5, label='Training samples', alpha=0.8)
    ax1.plot(avg_lags_h_test, avg_semivariance_h_test, 'r--s', 
             linewidth=2, markersize=5, label='Generated samples', alpha=0.8)
    ax1.set_xlabel('Lag distance $h$',fontsize=18)
    ax1.set_ylabel(r'$\gamma(h)\;[(\mathrm{km/s\cdot g/cm^3})^2]$',fontsize=18)
    # ax1.set_ylabel('Semivariance $\gamma(h)$ [$(10^6\ \mathrm{Pa\,s\,m^{-1}})^2$]',fontsize=18)
    # ax1.set_title(f'Horizontal direction',fontsize=18)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=18)
    ax1.tick_params(axis='both', labelsize=18)
    ax1.set_ylim(0.0, 1.15)

    ax2.plot(avg_lags_v_train, avg_semivariance_v_train, 'b-o', 
             linewidth=2, markersize=3, markevery=2,label='Training samples', alpha=0.8)
    ax2.plot(avg_lags_v_test, avg_semivariance_v_test, 'r--s', 
             linewidth=2, markersize=3,markevery=2, label='Generated samples', alpha=0.8)
    ax2.set_xlabel('Lag distance $h$',fontsize=18)
    ax2.set_ylabel('',fontsize=18)
    # ax2.set_title(f'Vertical direction',fontsize=18)
    ax2.grid(True, alpha=0.3)
    # ax2.legend(fontsize=18)
    ax2.set_ylim(0.0, 1.15)
    ax2.tick_params(axis='both', labelsize=18)
    plt.tight_layout()
    plt.show()
    # plt.savefig('/home/shendi_gjh_zl/diffusion/Diffusion-FMM-251112/output/result/no_condition/semivariance/sample_lagrangian/steps{i}_epoch_{epoch}.png')
    plt.savefig(f'/home/lzhou/work2/fmm_project/fmm/Diffusion-FMM-260415/output/result/paper_R1_v4*/2unconditional_modeling/semivariance_v2.pdf')
    plt.savefig(f'/home/lzhou/work2/fmm_project/fmm/Diffusion-FMM-260415/output/result/paper_R1_v4*/2unconditional_modeling/semivariance_v2.png')
    return fig

def plot_semivariogram_results(avg_lags_h, avg_semivariance_h, avg_lags_v, avg_semivariance_v):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    ax1.plot(avg_lags_h, avg_semivariance_h, 'bo-', linewidth=2, markersize=6, label='horizontal')
    ax1.set_xlabel('lags')
    ax1.set_ylabel('semivariance')
    ax1.set_title('horizontal')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    # plt.savefig('/home/shendi_gjh_zl/diffusion/Diffusion-FMM-251112/output/result/no_condition/semivariance/horizontal_train_data.png')

    ax2.plot(avg_lags_v, avg_semivariance_v, 'ro-', linewidth=2, markersize=6, label='vertical')
    ax2.set_xlabel('lags')
    ax2.set_ylabel('semivariance')
    ax2.set_title('vertical')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.show()
    plt.savefig('/home/shendi_gjh_zl/diffusion/Diffusion-FMM-251112/output/result/no_condition/semivariance/compare_train_data.png')

def variogram_nrmse(reference, generated):
    rmse = np.sqrt(
        np.mean((generated - reference) ** 2)
    )

    reference_mean = np.mean(reference)

    return rmse / reference_mean


def semivariance_sample(generated,epoch,imp_mean, imp_std):
    num_lags=25
    random_seed=42
    (avg_lags_h_train, avg_semivariance_h_train, 
     avg_lags_v_train, avg_semivariance_v_train, 
     all_semivariance_h_train, all_semivariance_v_train) = calculate_average_semivariogram_60_samples(
        imp_mean, imp_std,num_lags=num_lags, random_seed=random_seed)
    # shape (B,1,H,W)
    # generated = generated['pred_imp']
    gen_imp = generated * imp_std + imp_mean
    print(f"Shape after inverse normalization: {gen_imp.shape}")
    print(f"Range of values ​​after inverse normalization: [{gen_imp.min():.3f}, {gen_imp.max():.3f}]")
    gen_imp = gen_imp.detach().cpu().numpy()  
    (avg_lags_h_test, avg_semivariance_h_test, 
     avg_lags_v_test, avg_semivariance_v_test,
     all_semivariance_h_test, all_semivariance_v_test) = calculate_semivariogram_for_test_data(
        gen_imp, num_lags=num_lags
    )
    print(f"Min/max horizontal semivariance (reference data): [{avg_semivariance_h_train.min():.3f}, {avg_semivariance_h_train.max():.3f}]")
    print(f"Min/max horizontal semivariance (predicted data): [{avg_semivariance_h_test.min():.3f}, {avg_semivariance_h_test.max():.3f}]")
    print(f"Min/max vertical semivariance (reference data): [{avg_semivariance_v_train.min():.3f}, {avg_semivariance_v_train.max():.3f}]")
    print(f"Min/max vertical semivariance (predicted data): [{avg_semivariance_v_test.min():.3f}, {avg_semivariance_v_test.max():.3f}]")
    print(f"Horizontal semivariance contains NaNs (reference data): {np.isnan(avg_semivariance_h_train).any()}")
    print(f"Horizontal semivariance contains NaNs (predicted data): {np.isnan(avg_semivariance_h_test).any()}")

    train_results = (avg_lags_h_train, avg_semivariance_h_train, 
                    avg_lags_v_train, avg_semivariance_v_train)
    
    test_results = (avg_lags_h_test, avg_semivariance_h_test,
                   avg_lags_v_test, avg_semivariance_v_test)
    nrmse_h = variogram_nrmse(avg_semivariance_h_train,avg_semivariance_h_test)
    nrmse_v = variogram_nrmse(avg_semivariance_v_train, avg_semivariance_v_test)
    print(f"Horizontal variogram NRMSE: {nrmse_h:.4f}")
    print(f"Vertical variogram NRMSE:   {nrmse_v:.4f}")

    fig = plot_comparison_semivariogram(train_results, test_results,epoch)

if __name__ == "__main__":
    num_lags=25
    random_seed=42
    (avg_lags_h_train, avg_semivariance_h_train, 
     avg_lags_v_train, avg_semivariance_v_train, 
     all_semivariance_h_train, all_semivariance_v_train) = calculate_average_semivariogram_60_samples(
        num_lags=num_lags, random_seed=random_seed
    )
    
    imp_mean, imp_std = calculate_dataset_stats()
    # generated = sio.loadmat('/home/shendi_gjh_zl/diffusion/Diffusion-FMM-251112/output/result/data/predicted_imp_400_11_21_14_09.mat')
    generated = sio.loadmat('/home/shendi_gjh_zl/diffusion/Diffusion-FMM-251112/output/result/data/predicted_imp_steps_20.mat')

    generated = generated['pred_imp']
    gen_imp = generated * imp_std + imp_mean
    print(f"Impedance shape after denormalization: {gen_imp.shape}")
    print(f"Impedance range after denormalization: [{gen_imp.min():.3f}, {gen_imp.max():.3f}]")

    (avg_lags_h_test, avg_semivariance_h_test,
     avg_lags_v_test, avg_semivariance_v_test,
     all_semivariance_h_test, all_semivariance_v_test) = calculate_semivariogram_for_test_data(
        gen_imp, num_lags=num_lags
    )
    print(f"Min/max horizontal semivariance (reference data): [{avg_semivariance_h_train.min():.3f}, {avg_semivariance_h_train.max():.3f}]")
    print(f"Min/max horizontal semivariance (predicted data): [{avg_semivariance_h_test.min():.3f}, {avg_semivariance_h_test.max():.3f}]")
    print(f"Horizontal semivariance contains NaNs (reference data): {np.isnan(avg_semivariance_h_train).any()}")
    print(f"Horizontal semivariance contains NaNs (predicted data): {np.isnan(avg_semivariance_h_test).any()}")

    train_results = (avg_lags_h_train, avg_semivariance_h_train, 
                    avg_lags_v_train, avg_semivariance_v_train)
    
    test_results = (avg_lags_h_test, avg_semivariance_h_test,
                   avg_lags_v_test, avg_semivariance_v_test)

    fig = plot_comparison_semivariogram(train_results, test_results)
