from pathlib import Path
import torch
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
import datetime
from typing import Sequence
import matplotlib as mpl


PROJECT_DIR = Path(__file__).resolve().parents[1]

day = datetime.datetime.now()
day_str = day.strftime('%m_%d_%H_%M')


def diag_els(xi: torch.Tensor, xii: torch.Tensor, eps=1e-12):
    den = (xi + xii) ** 2 + eps
    dr_dxi  = (-2.0 * xii) / den
    dr_dxii = ( 2.0 * xi ) / den
    return torch.stack([dr_dxi, dr_dxii], dim=0)


class SeismicForward(nn.Module):
    def __init__(self, device="cuda", dtype=torch.float64):
        super().__init__()
        self.device = device
        self.dtype = dtype
        frequency = 1 / (np.pi * 5)
        t = torch.arange(-20, 21, 1).to(dtype=torch.float32)
        omega = np.pi * frequency
        wavelet_np = ((1 - 2 * (omega * t) ** 2) * torch.exp(-(omega * t) ** 2)) * 100

        self.wavelet_raw = wavelet_np.view(1, 1, -1, 1).to(device=self.device, dtype=self.dtype)
        self.len_wav = self.wavelet_raw.shape[2]
        self.padding = (self.len_wav // 2, 0)

        self.seismic_conv = nn.Conv2d(1, 1, kernel_size=(self.len_wav, 1), 
                                      padding=self.padding, bias=False)
        self.seismic_conv.weight = nn.Parameter(self.wavelet_raw)
        self.seismic_conv.weight.requires_grad_(False)
    def get_conv_jacobian_matrix(self, H):
        w = self.wavelet_raw.squeeze()
        K = self.len_wav
        P = self.padding[0]
        J = torch.zeros(H, H, device=self.device, dtype=self.dtype)
        for out_idx in range(H):
            for k in range(K):
                in_idx = out_idx + k - P
                if 0 <= in_idx < H:
                    J[out_idx, in_idx] = w[k]
        return J
    def forward(self, realization: torch.Tensor):
        ip = torch.cat((realization, realization[:, :, [-1], :]), dim=2) 
        ip_d = ip[:, :, 1:, :] - ip[:, :, :-1, :]
        ip_a = ip[:, :, 1:, :] + ip[:, :, :-1, :]
        rc = ip_d / (ip_a + 1e-12)
        seismic = self.seismic_conv(rc)
        return seismic


@torch.enable_grad()
def cond_grad_nonlinear_7traces(
    denoised: torch.Tensor,
    x_hat: torch.Tensor,
    step_i: int,
    *,
    ip_obs: torch.Tensor,
    ys_obs: torch.Tensor,
    sigma_ys: torch.Tensor,
    sigma_xhat0: torch.Tensor,
    forward_model: nn.Module,
    M_bias: torch.Tensor,
    trace_indices: Sequence[int] = (0, 10, 20, 30, 40, 50, 60),
    ip_mean: float = 8140.3867,
    ip_std: float = 1027.1311,
    eps: float = 1e-12,
):
    den = denoised[:, None, :, :] if denoised.ndim == 3 else denoised
    x   = x_hat[:, None, :, :]    if x_hat.ndim == 3    else x_hat

    if not x.requires_grad:
        raise ValueError("x_hat must have requires_grad=True")

    B = den.shape[0]
    device = den.device
    dtype = torch.float32
    sigma_ys_obs = torch.sqrt(torch.mean(torch.diagonal(sigma_ys)))

    den = den.to(dtype)
    x   = x.to(dtype)
    seis_obs   = ys_obs.to(device=device, dtype=dtype)
    obs_cov = sigma_ys.to(device=device, dtype=dtype)

    H = den.shape[-2]
    W = den.shape[-1]

    ip_hat = den * float(ip_std) + float(ip_mean) + M_bias
    d_hat = forward_model(ip_hat)             
    diff_full = seis_obs - d_hat
    diff_selected = diff_full.index_select(dim=-1,index=trace_indices)

    var_ys = obs_cov              

    if B != 1:
        raise ValueError("cdps full-cov branch assumes B==1 (minibatch==1).")
    cov_ip = sigma_xhat0* (float(ip_std)**2)
    cov_ip = cov_ip.to(device=device, dtype=dtype)

    J_conv = forward_model.get_conv_jacobian_matrix(H)
    J_conv = J_conv.to(device=device, dtype=dtype )
    norm_terms = []
    for trace_id in trace_indices.tolist():
        trace = ip_hat[0, 0, :, trace_id]
        J_rc = torch.zeros((H, H), device=device, dtype=dtype)
        for i in range(H - 1):
            dr = diag_els(trace[i], trace[i+1], eps=eps)
            J_rc[i, i]     = dr[0]
            J_rc[i, i + 1] = dr[1]

        dr_last = diag_els(trace[H-1], torch.tensor(0.0, device=device, dtype=dtype), eps=eps)
        J_rc[H-1, H-1] = dr_last[0]

        J = J_conv @ J_rc   # [H,H]
        indices = torch.arange(trace_id, H * W, W, device=device)
        cov_ip_trace = cov_ip[indices][:, indices]

        cov = J @ cov_ip_trace @ J.T
        cov = cov + var_ys
        cov = 0.5 * (cov + cov.T)
        jitter = (1e-6* torch.mean(torch.diagonal(cov))).detach()
        cov = cov + jitter * torch.eye(  H, device=device,  dtype=dtype)
        cov = cov.detach()
        e = diff_full[0, 0, :, trace_id]
        chol = torch.linalg.cholesky(cov)
        inv_e = torch.cholesky_solve(e[:, None],chol).squeeze(-1)
        norm_terms.append(-0.5 * torch.dot(e, inv_e))
    norm = torch.stack(norm_terms).sum()
    cond_grads = torch.autograd.grad(outputs=norm, inputs=x, retain_graph=True)[0].detach()
    wrmse = torch.sqrt(((diff_selected / (sigma_ys_obs + eps)) ** 2).flatten(1).mean(dim=1)).detach().cpu()
    mse = (diff_selected ** 2).flatten(1).mean(dim=1).detach().cpu()
    return norm.detach(),cond_grads, wrmse,mse


def plot_well_seismic_comparison(true_imp, pred_imp,obs_noise,true_seis,pred_seis,save_path,well_indices=50, a=5.0):
    t_imp = true_imp.squeeze().numpy()
    p_imp = pred_imp.cpu().detach().numpy().reshape(-1, 64, 64)
    t_seis = true_seis.squeeze().numpy()
    p_seis = pred_seis.cpu().detach().numpy().reshape(-1, 64, 64)
    obs_noise = obs_noise.squeeze().numpy()
    depth = np.arange(t_imp.shape[0])
    num_wells = len(well_indices)

    fig, axes = plt.subplots(2, num_wells, figsize=(4*num_wells, 12), sharey=True)
    if num_wells == 1:
        axes = axes.reshape(2, 1)

    for i, well_idx in enumerate(well_indices):
        ax0 = axes[0, i]
        for j in range(p_seis.shape[0]):
            ax0.plot(p_seis[j,:, well_idx].T,depth,color='#4C78A8',alpha=0.85,  linewidth=2,label='Predicted Seismic' if j == 0 else None)
        ax0.plot(t_seis[:, well_idx] - a, depth, color='darkred', linestyle='--', linewidth=2, label='True Seismic ± σ' if i == 0 else "")
        ax0.plot(t_seis[:, well_idx] + a, depth, color='darkred', linestyle='--', linewidth=2)

        ax0.set_title(f'Trace {well_idx}', fontsize=20)
        ax0.invert_yaxis()
        if i == 0: ax0.set_ylabel('Depth (m)', fontsize=20)
        ax0.grid(alpha=0.3)
        ax0.tick_params(axis='both', labelsize=18)

        ax1 = axes[1, i]
        for j in range(p_imp.shape[0]):
            ax1.plot(p_imp[j,:, well_idx].T,depth,color='gray',alpha=0.8,  linewidth=2,label='Predicted Ip' if j == 0 else None)
        ax1.plot(t_imp[:, well_idx], depth, color='darkred',  linewidth=2, label='True Ip'if i == 0 else "")

        ax1.set_title(r'$Ip$ ($10^6$ Pa$\cdot$s/m)', fontsize=20)
        if i == 0: ax1.set_ylabel('Depth (m)', fontsize=20)
        ax1.set_xlabel('Value', fontsize=20)
        ax1.grid(alpha=0.3)
        ax1.tick_params(axis='both', labelsize=18)

    plt.tight_layout(rect=[0, 0, 1, 0.93])

    handles0, labels0 = axes[0, 0].get_legend_handles_labels()
    handles1, labels1 = axes[1, 0].get_legend_handles_labels()
    all_handles = handles0 + handles1
    all_labels = labels0 + labels1

    fig.legend(
        all_handles,
        all_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=4,
        fontsize=16,
        frameon=False,
    )
    plt.savefig(save_path + 'seismic_traces_'+day_str+'_v2.png',dpi=600,bbox_inches='tight')
    plt.savefig(save_path + 'seismic_traces_'+day_str+'_v2.pdf',bbox_inches='tight')
    plt.close()


def plot_mean_std_imp(all_results_real,ip_obs,save_path):
    """Plot the mean and standard deviation with the vertical and inclined wells."""
    if isinstance(all_results_real, torch.Tensor):
        data = all_results_real.squeeze(1).cpu().numpy()
    else:
        data = all_results_real.squeeze(1)

    mean_section = np.mean(data, axis=0)
    print('mean max min:',mean_section.max(),mean_section.min())
    std_section = np.std(data, axis=0)
    ip_obs = ip_obs.squeeze().numpy()
    amax_a = 12.2
    amin_a = 4.1
    fig, axes = plt.subplots(1, 3, figsize=(17,5))
    ax1, ax2, ax3 = axes.flatten()
    def draw_content(ax, img_data, title,cbar_label='b',amax=None,amin=None):
        im = ax.imshow(img_data, cmap='jet', aspect='auto',vmax=amax,vmin=amin)
        ax.set_xlabel('x (m)', fontsize=20)
        ax.set_ylabel('z (m)', fontsize=20)
        ax.tick_params(axis='both', labelsize=18)
        cbar = fig.colorbar(im, ax=ax)
        cbar.ax.tick_params(labelsize=16)
        if cbar_label == 'a':
            cbar.set_label(r'$I_P$ ($10^6$ Pa$\cdot$s/m)', fontsize=18)

    draw_content(ax2, mean_section, 'Posterior Mean',amax=amax_a,amin=amin_a)
    draw_content(ax3, std_section, 'Posterior Standard Deviation',cbar_label='a')
    draw_content(ax1, ip_obs, 'Reference Impedance',amax=amax_a,amin=amin_a)
    ax1.text(0.5, -0.20, '(a)', transform=ax1.transAxes, ha='center', va='top', fontsize=20)
    ax2.text(0.5, -0.20, '(b)', transform=ax2.transAxes, ha='center', va='top', fontsize=20)
    ax3.text(0.5, -0.20, '(c)', transform=ax3.transAxes, ha='center', va='top', fontsize=20)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.20)
    plt.show()
    plt.savefig(save_path+'imp_mean_std'+day_str+'_v2.png')
    plt.savefig(save_path+'imp_mean_std'+day_str+'_v2.pdf')

def plot_mean_std_seismic(all_results_real,ip_obs,save_path):
    if isinstance(all_results_real, torch.Tensor):
        data = all_results_real.squeeze(1).cpu().numpy()
    else:
        data = all_results_real.squeeze(1)

    mean_section = np.mean(data, axis=0)
    print('mean max min:',mean_section.max(),mean_section.min())
    std_section = np.std(data, axis=0)
    ip_obs = ip_obs.squeeze().numpy()
    amax_a = np.maximum(mean_section.max(),ip_obs.max())+0.2
    amin_a = np.minimum(mean_section.min(),ip_obs.min())-0.2
    fig, axes = plt.subplots(1, 3, figsize=(16,5))
    ax1, ax2, ax3 = axes.flatten()
    def draw_content(ax, img_data, title,cbar_label='b',amax=None,amin=None):
        im = ax.imshow(img_data, cmap='seismic', aspect='auto',vmax=amax,vmin=amin)
        ax.set_xlabel('x (m)', fontsize=20)
        ax.set_ylabel('z (m)', fontsize=20)
        ax.tick_params(axis='both', labelsize=18)
        cbar = fig.colorbar(im, ax=ax)
        cbar.ax.tick_params(labelsize=16)
        if cbar_label == 'a':
            cbar.set_label('Amplitude (-)', fontsize=18)

    draw_content(ax1, ip_obs, 'Reference Seismic Section', amax=amax_a, amin=amin_a)
    draw_content(ax2, mean_section, 'Posterior Mean Seismic Section', amax=amax_a, amin=amin_a)
    draw_content(ax3, std_section, 'Posterior Standard Deviation',cbar_label='a')

    ax1.text(0.5, -0.20, '(a)', transform=ax1.transAxes, ha='center', va='top', fontsize=20)
    ax2.text(0.5, -0.20, '(b)', transform=ax2.transAxes, ha='center', va='top', fontsize=20)
    ax3.text(0.5, -0.20, '(c)', transform=ax3.transAxes, ha='center', va='top', fontsize=20)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.20)
    plt.savefig(save_path+'seismic_mean_std'+day_str+'.png')
    plt.savefig(save_path+'seismic_mean_std'+day_str+'.pdf')
    plt.show()


def plot_training_data(train_dataset,save_path,data_style,vvmin,vvmax,IP=True,cmap='jet'):
    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 8),
        constrained_layout=True
    )
    import matplotlib as mpl
    norm = mpl.colors.Normalize(vmin=vvmin, vmax=vvmax)

    indices = [i * 5 for i in range(4)]

    for ax, indice in zip(axes.flat, indices):
        data = train_dataset[indice].squeeze().cpu()

        im = ax.imshow(
            data,
            cmap=cmap,
            norm=norm,
            aspect='auto'
        )

        ax.set_xlabel('x (m)', fontsize=20)
        ax.set_ylabel('z (m)', fontsize=20)

        ax.tick_params(labelsize=20)

    cbar = fig.colorbar(
        im,
        ax=axes.ravel().tolist(),
        shrink=0.95,
        pad=0.02
    )
    if IP == True:
        cbar.set_label(
            r'$I_P$ ($10^6$ Pa$\cdot$s/m)',
            fontsize=20
        )
    else:
        cbar.set_label(
            'Amplitude (-)',
            fontsize=20
        )

    cbar.ax.tick_params(labelsize=20)

    plt.savefig(
        save_path+str(data_style)+'_four_samples.pdf',
        bbox_inches='tight'
    )
    plt.savefig(
        save_path+str(data_style)+'_four_samples.png',
        dpi=600,
        bbox_inches='tight'
    )

    plt.close()

def plot_map_training_data(data, filename,save_path,vmax,vmin,Ip,cmap='jet'):
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    fig, ax = plt.subplots(
        figsize=(6, 5),
        constrained_layout=True
    )

    im = ax.imshow(
        data.numpy(),
        norm = norm,
        cmap=cmap,
        aspect='auto'
    )

    ax.set_xlabel('x (m)', fontsize=18)
    ax.set_ylabel('z (m)', fontsize=18)

    ax.tick_params(labelsize=16)

    cbar = fig.colorbar(
        im,
        ax=ax,
        shrink=0.9
    )
    if Ip ==True:
        cbar.set_label(
            r'$I_P$ ($10^6$ Pa$\cdot$s/m)',
            fontsize=16
        )
    else:
        cbar.set_label('Amplitude (-)', fontsize=16)


    cbar.ax.tick_params(labelsize=16)


    plt.savefig(
        save_path + filename + '.pdf',
        bbox_inches='tight'
    )
    plt.savefig(
        save_path + filename + '.png',
        dpi=600,
        bbox_inches='tight'
    )
    plt.close()


def plot_sampling_histogram_v2(
        train_dataset,
        sample_data,
        num_samples=300,
        bins=40):
    train_values = []
    indices = np.random.choice(
        len(train_dataset),
        min(num_samples,len(train_dataset)),
        replace=False
    )

    for i in indices:
        data = train_dataset[i]

        if isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()

        train_values.append(data.flatten())


    train_values = np.concatenate(train_values)

    if isinstance(sample_data, torch.Tensor):
        sample_values = (
            sample_data.detach()
            .cpu()
            .numpy()
            .flatten()
        )
    else:
        sample_values = sample_data.flatten()

    x_min = train_values.min()
    x_max = train_values.max()

    bin_edges = np.linspace(
        x_min,
        x_max,
        bins+1
    )

    train_hist, _ = np.histogram(
        train_values,
        bins=bin_edges,
        density=True
    )

    sample_hist, _ = np.histogram(
        sample_values,
        bins=bin_edges,
        density=True
    )
    ymax = max(
        train_hist.max(),
        sample_hist.max()
    )
    plt.figure(figsize=(10,8))


    plt.hist(
        train_values,
        bins=bin_edges,
        density=True,
        histtype='step',
        linewidth=2,
        color='black',
        label='Training data'
    )
    plt.hist(
        sample_values,
        bins=bin_edges,
        density=True,
        color='#4C72B0',
        alpha=0.5,
        edgecolor='black',
        linewidth=0.7,
        label='Sample'
    )

    plt.xlim(
        x_min,
        x_max
    )

    plt.ylim(
        0,
        ymax*1.1
    )
    plt.xlabel(
        r'$I_P$ ($10^6$ Pa$\cdot$s/m)',
        fontsize=22
    )

    plt.ylabel(
        'Density (-)',
        fontsize=22
    )

    plt.tick_params(
        labelsize=22
    )
    plt.legend(
        fontsize=22,
        frameon=False
    )
    plt.tight_layout()

    plt.savefig(
        f"{PROJECT_DIR}/output/result/paper_R1_v4/2unconditional_modeling/histogram_uncon_v2.pdf",
        bbox_inches='tight'
    )

    plt.savefig(
        f"{PROJECT_DIR}/output/result/paper_R1_v4/2unconditional_modeling/histogram_uncon_v2.png",
        dpi=600,
        bbox_inches='tight'
    )

    plt.close()
