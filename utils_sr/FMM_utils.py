from pathlib import Path
import torch
import matplotlib.pyplot as plt
import numpy as np
import datetime
from scipy import stats


PROJECT_DIR = Path(__file__).resolve().parents[1]


day = datetime.datetime.now()
day_str = day.strftime('%m_%d_%H_%M')


def compute_miu_sigma(d_obs, mask, Sigma, Sigma_d,X_mean):
    dtype = torch.float64
    device = torch.device('cpu')
    mask = mask.squeeze().to(device).to(dtype)
    Sigma = Sigma.to(device).to(dtype)
    Sigma_d = Sigma_d.to(device).to(dtype)
    d_obs = d_obs.to(device).to(dtype)
    H, W = d_obs.squeeze().shape
    D = H*W
    I = torch.eye(D, dtype=dtype)

    well_indices_2d = torch.nonzero(mask) 
    M = well_indices_2d.shape[0] 
    well_indices_1d = well_indices_2d[:, 0] * W + well_indices_2d[:, 1]

    A = torch.zeros(M, D, dtype=dtype)
    for i, idx in enumerate(well_indices_1d):
        A[i, idx] = 1.0
    d_flat = d_obs.view(-1)[well_indices_1d].unsqueeze(1)

    d_obs_well_centered = d_flat

    Sigma_d = Sigma_d[:M,:M]
    Sigma_inv = torch.linalg.inv(Sigma)
    Sigma_d_inv = torch.linalg.inv(Sigma_d)
    ATA_term = torch.matmul(torch.matmul(A.T, Sigma_d_inv), A)
    post_Sigma = torch.linalg.inv(ATA_term + Sigma_inv)
    rhs = torch.matmul(torch.matmul(A.T, Sigma_d_inv), d_obs_well_centered)
    post_mu = torch.matmul(post_Sigma, rhs).squeeze(1)
    return post_mu, post_Sigma


def plot_true_well(true_imp):

    true_data = true_imp.squeeze().numpy()

    well1_idx = 32
    well1_true = true_data[:, well1_idx]
    well1_depth = np.arange(len(well1_true))

    well2_coords = []
    for r in range(32):
        c = 64 - 1 - (r + 10)
        if 0 <= c < 64:
            well2_coords.append((r, c))

    well2_rows = [pt[0] for pt in well2_coords]
    well2_cols = [pt[1] for pt in well2_coords]
    well2_true = true_data[well2_rows, well2_cols]
    well2_depth = np.array(well2_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6,5), sharex=True)

    ax1.plot(well1_true, well1_depth, color='darkred', linewidth=2.2,alpha=0.9)
    ax1.set_title('Well 1', fontsize=20)
    ax1.set_ylabel('z (m)', fontsize=20)
    ax1.set_xlabel(r'$I_P$ ($10^6$ Pa$\cdot$s/m)', fontsize=20)
    ax1.invert_yaxis()
    ax1.tick_params(labelsize=18)

    ax2.plot(well2_true, well2_depth, color='darkred', linewidth=2.2,alpha=0.9)
    ax2.set_title('Well 2', fontsize=20)
    ax2.set_xlabel(r'$I_P$ ($10^6$ Pa$\cdot$s/m)', fontsize=20)
    ax2.invert_yaxis()
    ax2.tick_params(labelsize=18)

    xmin = true_data.min() - 0.01
    xmax = true_data.max() + 0.01
    ax1.set_xlim(xmin, xmax)
    ax2.set_xlim(xmin, xmax)
    ax1.set_ylim(63, 0)
    ax2.set_ylim(63, 0)
    ax1.set_yticks([0, 16, 32, 48, 63])
    ax2.set_yticks([0, 16, 32, 48, 63])

    plt.tight_layout()

    save_path = f"{PROJECT_DIR}/output/result/paper_R1_v4/3test_model/"

    plt.savefig(save_path + 'true_single_trace.png', dpi=600, bbox_inches='tight')
    plt.savefig(save_path + 'true_single_trace.pdf', bbox_inches='tight')

    plt.close()


def plot_mean_std_with_wells_analytical(all_results_real, mean, sigma, save_path):
    if isinstance(all_results_real, torch.Tensor):
        data = all_results_real.squeeze(1).cpu().numpy()
    else:
        data = all_results_real.squeeze(1)

    mean_section = np.mean(data, axis=0)
    std_section = np.std(data, axis=0)
    if isinstance(mean, torch.Tensor):
        analytical_mean = mean.squeeze().cpu().numpy()
    else:
        analytical_mean = np.squeeze(mean)
    if isinstance(sigma, torch.Tensor):
        analytical_std = sigma.squeeze().cpu().numpy()
    else:
        analytical_std = np.squeeze(sigma)
    print("Analytical mean shape:", analytical_mean.shape)
    print("Analytical std shape:", analytical_std.shape)
    print("Posterior mean shape:", mean_section.shape)
    print("Posterior std shape:", std_section.shape)
    assert analytical_mean.shape == (64, 64)
    assert analytical_std.shape == (64, 64)
    assert mean_section.shape == (64, 64)
    assert std_section.shape == (64, 64)
    well2_rows = []
    well2_cols = []
    for r in range(32):
        c = 64 - 1 - (r + 10)
        if 0 <= c < 64:
            well2_rows.append(r)
            well2_cols.append(c)
    mean_min = min(analytical_mean.min(), mean_section.min())
    mean_max = max(analytical_mean.max(), mean_section.max())
    std_min = min(analytical_std.min(), std_section.min())
    std_max = max(analytical_std.max(), std_section.max())
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    ax1, ax2 = axes[0]
    ax3, ax4 = axes[1]

    def draw_content(ax, img_data, title, amax=None, amin=None):
        im = ax.imshow(img_data, cmap='jet', aspect='auto', vmax=amax, vmin=amin)
        ax.set_xlabel('x (m)', fontsize=24)
        ax.set_ylabel('z (m)', fontsize=24)
        ax.tick_params(axis='both', labelsize=22)

        ax.axvline(x=32, color='magenta', linestyle='--', linewidth=3, label='Well 1')

        ax.plot(well2_cols, well2_rows, color='black', linestyle='--', linewidth=3, label='Well 2')

        cbar = fig.colorbar(im, ax=ax)
        cbar.ax.tick_params(labelsize=22)
        cbar.set_label(r'$I_P$ ($10^6$ Pa$\cdot$s/m)', fontsize=20)

        ax.legend(loc='lower left', fontsize=20)

    draw_content(ax1, analytical_mean, 'Analytical Mean', amax=mean_max, amin=mean_min)
    draw_content(ax2, analytical_std, 'Analytical Std', amax=std_max, amin=std_min)

    draw_content(ax3, mean_section, 'Posterior Mean', amax=mean_max, amin=mean_min)
    draw_content(ax4, std_section, 'Posterior Std', amax=std_max, amin=std_min)

    ax1.text(0.5, -0.18, '(a)', transform=ax1.transAxes, ha='center', va='top', fontsize=24)
    ax2.text(0.5, -0.18, '(b)', transform=ax2.transAxes, ha='center', va='top', fontsize=24)
    ax3.text(0.5, -0.18, '(c)', transform=ax3.transAxes, ha='center', va='top', fontsize=24)
    ax4.text(0.5, -0.18, '(d)', transform=ax4.transAxes, ha='center', va='top', fontsize=24)
    plt.tight_layout()
    plt.savefig(save_path + 'single_trace_analytical_mean_std' + day_str + '.png', dpi=300, bbox_inches='tight')
    plt.savefig(save_path + 'single_trace_analytical_mean_std' + day_str + '.pdf', bbox_inches='tight')
    plt.show()


def plot_true_section_with_wells(true_imp):

    if isinstance(true_imp, torch.Tensor):
        data = true_imp.squeeze().cpu().numpy()
    else:
        data = true_imp.squeeze()
    well2_rows = []
    well2_cols = []

    for r in range(32):
        c = 64 - 1 - (r + 10)
        if 0 <= c < 64:
            well2_rows.append(r)
            well2_cols.append(c)

    fig, ax = plt.subplots(1, 1, figsize=(6,5))

    im = ax.imshow(data, cmap='jet', aspect='auto', vmax=12.2, vmin=4.1)

    ax.set_xlabel('x (m)', fontsize=20)
    ax.set_ylabel('z (m)', fontsize=20)

    ax.axvline(x=32, color='magenta', linestyle='--', linewidth=3, label='Well 1')

    ax.plot(well2_cols, well2_rows, color='black', linestyle='--', linewidth=3, label='Well 2')

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r'$I_P$ ($10^6$ Pa$\cdot$s/m)', fontsize=16)
    ax.tick_params(labelsize=16)

    ax.legend(loc='lower left', fontsize=16)

    plt.tight_layout()

    save_path = f"{PROJECT_DIR}/output/result/paper_R1_v4/3test_model/"

    plt.savefig(save_path + 'true_section_with_wells.png', dpi=600, bbox_inches='tight')
    plt.savefig(save_path + 'true_section_with_wells.pdf', bbox_inches='tight')

    plt.close()


def separate_and_plot_wells_analytical(predicted_imp, true_imp, mask, mu, sigma, save_path):
    """
    predicted_imp: (Samples, 1, 64, 64)
    true_imp: (1, 1, 64, 64)
    mu: (64, 64)
    sigma: (64, 64)
    """
    mask_v = torch.zeros_like(mask)
    mask_v_30 = torch.zeros_like(mask)
    mask_v_20 = torch.zeros_like(mask)
    mask_v_10 = torch.zeros_like(mask)
    mask_s = torch.zeros_like(mask)
    mask_v[..., 32] = 1
    mask_v_30[..., 30] = 1
    mask_v_20[..., 20] = 1
    mask_v_10[..., 10] = 1
    full_diag = torch.diag(torch.ones(64), 10)
    diag_part = full_diag[:32, :64]
    mask_s[..., :32, :64] = torch.flip(diag_part, [1])

    def get_well_data(m):
        m_bool = m.squeeze().bool().cpu()
        p_well = predicted_imp.squeeze(1)[:, m_bool]
        t_well = true_imp.squeeze()[m_bool]
        mu_well = mu.squeeze()[m_bool]
        sigma_well = sigma.squeeze()[m_bool]
        return p_well, t_well, mu_well, sigma_well

    def compute_logS(p_well, t_well):
        p_np = p_well.cpu().numpy()
        t_np = t_well.cpu().numpy()
        well_length = len(t_np)
        logS_well = np.zeros(well_length)

        for i in range(well_length):
            samples = p_np[:, i]
            samples = samples[np.isfinite(samples)]
            target = t_np[i]

            try:
                if len(np.unique(samples)) <= 1:
                    prob = 1.0 if (len(samples) > 0 and np.abs(samples[0] - target) < 0.1) else 1e-10
                else:
                    kernel = stats.gaussian_kde(samples)
                    prob = kernel.evaluate([target])[0]

                logS_well[i] = -np.log(max(prob, 1e-10))

            except:
                logS_well[i] = np.nan

        return logS_well
    def compute_analytical_logS(true_imp_well, mu_well, sigma_well):
        t_np = true_imp_well.cpu().numpy()
        mu_np = mu_well.cpu().numpy()
        sigma_np = sigma_well.cpu().numpy()

        analytical_logS_well = np.zeros(len(t_np))

        for i in range(len(t_np)):
            target = t_np[i]
            analytical_mu = mu_np[i]
            analytical_sigma = sigma_np[i]

            if analytical_sigma <= 0 or not np.isfinite(analytical_sigma):
                analytical_logS_well[i] = np.nan
                continue

            prob = stats.norm.pdf(target, loc=analytical_mu, scale=analytical_sigma)
            analytical_logS_well[i] = -np.log(max(prob, 1e-10))

        final_analytical_logS = np.nanmean(analytical_logS_well)

        return analytical_logS_well, final_analytical_logS
    p1, t1, mu1, sigma1 = get_well_data(mask_v)
    p2, t2, mu2, sigma2 = get_well_data(mask_s)

    p3, t3, mu3, sigma3 = get_well_data(mask_v_10)
    p4, t4, mu4, sigma4 = get_well_data(mask_v_20)
    p5, t5, mu5, sigma5 = get_well_data(mask_v_30)

    print('depth:', len(t1), len(t2))

    fmm_mean_well1 = np.mean(p1.cpu().numpy(), axis=0)
    fmm_std_well1 = np.std(p1.cpu().numpy(), axis=0, ddof=1)
    ana_mean_well1 = mu1.cpu().numpy()
    ana_std_well1 = sigma1.cpu().numpy()
    fmm_mean_well2 = np.mean(p2.cpu().numpy(), axis=0)
    fmm_std_well2 = np.std(p2.cpu().numpy(), axis=0, ddof=1)

    ana_mean_well2 = mu2.cpu().numpy()
    ana_std_well2 = sigma2.cpu().numpy()

    fmm_mean_wells = np.concatenate([fmm_mean_well1, fmm_mean_well2])
    fmm_std_wells = np.concatenate([fmm_std_well1, fmm_std_well2])

    ana_mean_wells = np.concatenate([ana_mean_well1, ana_mean_well2])
    ana_std_wells = np.concatenate([ana_std_well1, ana_std_well2])
    print('Mean of FMM posterior mean:', np.mean(fmm_mean_wells))
    print('Mean of analytical mean:', np.mean(ana_mean_wells))

    print('Mean FMM posterior std:', np.mean(fmm_std_wells))
    print('Mean analytical std:', np.mean(ana_std_wells))
    rmse_mean = np.sqrt(np.mean((fmm_mean_wells - ana_mean_wells) ** 2))
    rmse_std = np.sqrt(np.mean((fmm_std_wells - ana_std_wells) ** 2))

    print('RMSE of posterior mean (two wells):', rmse_mean)
    print('RMSE of posterior std (two wells):', rmse_std)
    logS_well1 = compute_logS(p1, t1)
    logS_well2 = compute_logS(p2, t2)

    final_logS_well1 = np.nanmean(logS_well1)
    final_logS_well2 = np.nanmean(logS_well2)

    logS_all = np.concatenate([logS_well1, logS_well2])
    final_logS_two_wells = np.nanmean(logS_all)

    print('Mean logS of Well 1:', final_logS_well1)
    print('Mean logS of Well 2:', final_logS_well2)
    print('Mean logS of two wells:', final_logS_two_wells)
    analytical_logS1, mean_analytical_logS1 = compute_analytical_logS(t1, mu1, sigma1)
    analytical_logS2, mean_analytical_logS2 = compute_analytical_logS(t2, mu2, sigma2)
    analytical_logS_all = np.concatenate([analytical_logS1, analytical_logS2])
    mean_analytical_logS_all = np.nanmean(analytical_logS_all)
    print('Analytical logS Well 1:', mean_analytical_logS1)
    print('Analytical logS Well 2:', mean_analytical_logS2)
    print('Analytical logS two wells:', mean_analytical_logS_all)
    rmse_logS = np.sqrt(np.nanmean((logS_all - analytical_logS_all) ** 2))
    mae_logS = np.nanmean(np.abs(logS_all - analytical_logS_all))
    print('RMSE of logS:', rmse_logS)
    print('MAE of logS:', mae_logS)

    print("---Well 1 (Vertical Well) ---")
    plot_comprehensive_analysis(p1, t1, mu1, sigma1, save_path, pdf_indices=[30, 50], label='Well 1', legend_label=False)

    print("---Well 2 (Slanted Well) ---")
    plot_comprehensive_analysis(p2, t2, mu2, sigma2, save_path, pdf_indices=[10, 15], label='Well 2', legend_label=True)

    return rmse_mean, rmse_std, final_logS_two_wells


def plot_comprehensive_analysis(predicted_imp_well, true_imp_well, mu_well, sigma_well, savepath, pdf_indices=[20, 50], label='Well 1', legend_label=False):
    """
    predicted_imp_well: (Samples, 64)    true_imp_well: (64,)    mu_well: (64,)    sigma_well: (64,)
    """
    p_np = predicted_imp_well.cpu().numpy()
    t_np = true_imp_well.cpu().numpy()
    mu_np = mu_well.cpu().numpy()
    sigma_np = sigma_well.cpu().numpy()

    well_length = len(true_imp_well)
    depth = np.arange(well_length)
    logS_well = np.zeros(well_length)

    for i in range(well_length):
        samples = p_np[:, i]
        samples = samples[np.isfinite(samples)]
        target = t_np[i]

        try:
            if len(np.unique(samples)) <= 1:
                prob = 1.0 if (len(samples) > 0 and np.abs(samples[0] - target) < 0.1) else 1e-10
            else:
                kernel = stats.gaussian_kde(samples)
                prob = kernel.evaluate([target])[0]

            logS_well[i] = -np.log(max(prob, 1e-10))

        except:
            logS_well[i] = np.nan

    fig1, ax_inv = plt.subplots(figsize=(6,10))
    for i in range(p_np.shape[0]):
        ax_inv.plot(p_np[i], depth, color='gray', alpha=0.9, linewidth=2, label='Posterior Samples' if i == 0 else None)
    ax_inv.plot(mu_np - 2*sigma_np, depth, color='darkred', linestyle='--', linewidth=2.2, label=r'Analytical $\mu \pm 2\sigma$')
    ax_inv.plot(mu_np + 2*sigma_np, depth, color='darkred', linestyle='--', linewidth=2.2)
    ax_inv.plot(mu_np, depth, color='darkorange', linewidth=2, label=r'Analytical $\mu$')
    ax_inv.plot(np.mean(p_np, axis=0), depth, color='blue', label='Sampled Posterior Mean', lw=2)

    ax_inv.set_title(label, fontsize=20)
    ax_inv.set_ylabel('z (m)', fontsize=20)
    ax_inv.set_xlabel(r'$I_P$ ($10^6$ Pa$\cdot$s/m)', fontsize=20)
    ax_inv.set_ylim(63, 0)

    if legend_label == True:
        ax_inv.legend(fontsize=16)

    ax_inv.grid(True, alpha=0.3)
    ax_inv.tick_params(axis='both', labelsize=18)


    plt.savefig(savepath +'single_trace' + day_str + str(label) + '.png', dpi=600, bbox_inches='tight')
    plt.savefig(savepath +'single_trace' + day_str + str(label) + '.pdf', bbox_inches='tight')

    fig2, axes2 = plt.subplots(1, len(pdf_indices), figsize=(5 * len(pdf_indices), 4))
    if len(pdf_indices) == 1:
        axes2 = [axes2]
    for i, idx in enumerate(pdf_indices):
        ax = axes2[i]
        samples = p_np[:, idx]
        samples = samples[np.isfinite(samples)]
        target = t_np[idx]
        analytical_mu = mu_np[idx]
        analytical_sigma = sigma_np[idx]
        x_min = min(samples.min(), analytical_mu - 4 * analytical_sigma)
        x_max = max(samples.max(), analytical_mu + 4 * analytical_sigma)
        x = np.linspace(x_min-1.0, x_max+1.0, 300)
        if len(np.unique(samples)) > 1:
            k = stats.gaussian_kde(samples)
            ax.plot(x, k(x), color='blue', lw=2, label='Sampled Posterior PDF')
            ax.fill_between(x, 0, k(x), color='blue', alpha=0.1)
        if analytical_sigma > 0:
            pdf_gaussian = stats.norm.pdf(x, loc=analytical_mu, scale=analytical_sigma)
            ax.plot(x, pdf_gaussian, color='darkorange', linewidth=2, label=r'Analytical Posterior PDF')
            ax.fill_between(x, 0, pdf_gaussian, color='darkorange', alpha=0.1)
        ax.axvline(target, color='red', linestyle='--', lw=1.5, label='True Ip')
        ax.set_xlabel("Ip Value", fontsize=12)
        if i == 1:
            ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(savepath + 'KDE' + day_str + str(label) + '.png', dpi=600, bbox_inches='tight')
    plt.savefig(savepath + 'KDE' + day_str + str(label) + '.pdf', bbox_inches='tight')
    plt.show()


def calculate_wrmse_sampling_steps(pred_results, true_imp, mask, sampling_steps):
    if isinstance(pred_results, torch.Tensor):
        pred_results = pred_results.detach().cpu().numpy()

    if isinstance(true_imp, torch.Tensor):
        true_imp = true_imp.detach().cpu().numpy()

    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    if pred_results.ndim == 4:
        pred_results = pred_results.squeeze(1)

    true_imp = true_imp.squeeze()
    mask = mask.squeeze()
    wrmse_mean = []
    for step in sampling_steps:
        current_samples = pred_results[:step]
        wrmse_list = []
        for pred in current_samples:
            diff = pred - true_imp
            mse = np.sum(mask * diff**2) / np.sum(mask)
            wrmse = np.sqrt(mse)
            wrmse_list.append(wrmse)
        wrmse_mean.append(np.mean(wrmse_list))
    return np.array(wrmse_mean)

def plot_wrmse_curve(sampling_steps, wrmse_values):
    plt.figure(figsize=(7,5))
    plt.plot(sampling_steps, wrmse_values, 
             marker='o', linewidth=2, color='red')
    plt.xlabel('Sampling steps', fontsize=14)
    plt.ylabel('WRMSE', fontsize=14)
    plt.tick_params(labelsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(
        f"{PROJECT_DIR}/output/result/paper/4conditional_linear/wrmse_vs_sampling_steps.png",
        dpi=600,
        bbox_inches='tight'
    )
    plt.savefig(
        f"{PROJECT_DIR}/output/result/paper/4conditional_linear/wrmse_vs_sampling_steps.pdf",
        bbox_inches='tight'
    )
    plt.close()
