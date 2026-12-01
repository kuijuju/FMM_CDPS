from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parents[1]

def multiple_sample_analytical_conditional_v2(mask, t_values, predicted_image, predicted_bt, post_mu, post_Sigma):
    device = torch.device('cpu')
    post_Sigma = post_Sigma.to(device).to(torch.float64)
    post_mu = post_mu.to(device).to(torch.float64).view(-1)
    I = torch.eye(4096, dtype=torch.float64, device=device)

    mask_flat_bool = (mask.view(-1) > 0).to(device)

    if isinstance(predicted_image, list):
        if isinstance(predicted_image[0], list):
            np_list = [[img.detach().cpu().numpy() for img in run] for run in predicted_image]
            predicted_image = torch.from_numpy(np.array(np_list))
        else:
            img_tensor = torch.stack(predicted_image).squeeze()
            if img_tensor.ndim == 4:
                predicted_image = img_tensor.permute(1, 0, 2, 3)
    predicted_image = predicted_image.squeeze().to(torch.float64) 

    if isinstance(predicted_bt, list):
        if isinstance(predicted_bt[0], list):
            np_bt_list = [[bt.detach().cpu().numpy() for bt in run] for run in predicted_bt]
            predicted_bt = torch.from_numpy(np.array(np_bt_list))
        else:
            bt_tensor = torch.stack(predicted_bt).squeeze()
            if bt_tensor.ndim == 4:
                predicted_bt = bt_tensor.permute(1, 0, 2, 3)
            elif bt_tensor.ndim == 3:
                predicted_bt = bt_tensor.permute(1, 0, 2)
    predicted_bt = predicted_bt.squeeze().to(torch.float64) 
    t_steps = t_values.to(device)
    num_steps = len(t_steps) - 1

    dt_values = torch.zeros(num_steps, dtype=torch.float64, device=device)
    for i in range(1, num_steps + 1):
        dt_values[i-1] = t_steps[i] - t_steps[i-1]

    all_runs_bt_true = []
    all_runs_bt_pred = []
    all_runs_wrmse = []  

    if predicted_image.ndim == 3:
        predicted_image = predicted_image.unsqueeze(0)
    if predicted_bt.ndim == 3:
        predicted_bt = predicted_bt.unsqueeze(0)

    initial_images = predicted_image[:, 0] 
    num_batches = initial_images.shape[0]
    height = 64;width=64;
    for run_idx in range(num_batches):
        print(f"\n--- Run {run_idx+1} / {num_batches} ---")

        x_t_flat = initial_images[run_idx].view(-1).to(torch.float64).to(device)
        current_run_predicted_bt = predicted_bt[run_idx]

        bt_true_list = []
        bt_pred_list = []
        run_wrmse = torch.zeros(num_steps, dtype=torch.float64, device=device)

        for i in range(num_steps):
            current_t = t_steps[i]
            dt = dt_values[i]

            term1 = current_t * post_Sigma - (1.0 - current_t) * I
            term2_inv = torch.linalg.inv((1.0 - current_t**2) * I + (current_t**2) * post_Sigma)
            M_t = torch.matmul(term1, term2_inv)

            state_deviation = x_t_flat - current_t * post_mu
            velocity_perturbation = torch.matmul(M_t, state_deviation.unsqueeze(1)).squeeze(1)
            b_t_true_flat = velocity_perturbation + post_mu

            predicted_bt_flat = current_run_predicted_bt[i].view(-1).cpu().to(torch.float64)

            bt_true_list.append(b_t_true_flat.reshape(height, width))
            bt_pred_list.append(predicted_bt_flat.reshape(height, width))

            error_well = torch.sqrt(torch.mean(((b_t_true_flat[mask_flat_bool] - predicted_bt_flat[mask_flat_bool]) ** 2)))

            run_wrmse[i] = error_well

            if i % 10 == 0 or i == num_steps - 1:
                print(f"Step {i:02d} (Time: {current_t:.4f}) | Well WRMSE: {error_well.item():.6f}")
            x_t_flat = x_t_flat + b_t_true_flat * dt
        all_runs_bt_true.append(torch.stack(bt_true_list))
        all_runs_bt_pred.append(torch.stack(bt_pred_list))
        all_runs_wrmse.append(run_wrmse)

    return all_runs_bt_pred, all_runs_bt_true, all_runs_wrmse


def multiple_sample_analytical_unconditional_v2(t_values, predicted_image, predicted_bt, post_Sigma):
    device = torch.device('cpu')
    post_Sigma = post_Sigma.to(device).to(torch.float64)
    I = torch.eye(4096, dtype=torch.float64, device=device)
    if isinstance(predicted_image, list):
        if isinstance(predicted_image[0], list):
            np_list = [[img.detach().cpu().numpy() for img in run] for run in predicted_image]
            predicted_image = torch.from_numpy(np.array(np_list))
        else:
            img_tensor = torch.stack(predicted_image).squeeze()
            if img_tensor.ndim == 4:
                predicted_image = img_tensor.permute(1, 0, 2, 3)
    predicted_image = predicted_image.squeeze().to(torch.float64)
    if isinstance(predicted_bt, list):
        if isinstance(predicted_bt[0], list):
            np_bt_list = [[bt.detach().cpu().numpy() for bt in run] for run in predicted_bt]
            predicted_bt = torch.from_numpy(np.array(np_bt_list))
        else:
            bt_tensor = torch.stack(predicted_bt).squeeze()
            if bt_tensor.ndim == 4:
                predicted_bt = bt_tensor.permute(1, 0, 2, 3)
            elif bt_tensor.ndim == 3:
                predicted_bt = bt_tensor.permute(1, 0, 2)

    predicted_bt = predicted_bt.squeeze().to(torch.float64) 

    t_steps = t_values
    num_steps = len(t_steps)-1

    dt_values = torch.zeros(num_steps, dtype=torch.float64, device=device)
    for i in range(1, num_steps+1):
        dt_values[i-1] = t_steps[i] - t_steps[i-1]

    all_runs_bt_true = []
    all_runs_bt_pred = []
    all_runs_rmse = []   
    all_runs_wrmse = []  

    if predicted_image.ndim==3:
        predicted_image = predicted_image.unsqueeze(0)
    if predicted_bt.ndim==3:
        predicted_bt = predicted_bt.unsqueeze(0)
    initial_images = predicted_image[:, 0]
    num_batches = initial_images.shape[0]
    for run_idx in range(num_batches):
        x_t_flat = initial_images[run_idx].view(-1).to(torch.float64).to(device)
        current_run_predicted_bt = predicted_bt[run_idx]
        bt_true_list = []
        bt_pred = []
        run_wrmse = torch.zeros(num_steps, dtype=torch.float64, device=device)
        for i in range(num_steps):
            current_t = t_steps[i]
            dt = dt_values[i]
            term1 = current_t * post_Sigma - (1.0 - current_t) * I
            term2_inv = torch.linalg.inv((1.0 - current_t**2) * I + (current_t**2) * post_Sigma)
            M_t = torch.matmul(term1, term2_inv)
            b_t_true_flat = torch.matmul(M_t, x_t_flat)

            bt_true_list.append(b_t_true_flat.detach().clone())
            predicted_bt_flat = current_run_predicted_bt[i].view(-1).cpu().to(torch.float64)
            bt_pred.append(predicted_bt_flat)
            step_rmse = torch.sqrt(torch.mean((b_t_true_flat - predicted_bt_flat) ** 2))
            run_wrmse[i] = step_rmse
            x_t_flat = x_t_flat + b_t_true_flat * dt
        final_b_t_true = b_t_true_flat 
        final_b_t_pred = current_run_predicted_bt[-1].view(-1).to(torch.float64).to(device)
        final_rmse = torch.sqrt(torch.mean((final_b_t_true - final_b_t_pred) ** 2))
        final_wrmse = torch.sqrt(torch.mean((final_b_t_true - final_b_t_pred) ** 2)) 
        print(f"Run {run_idx+1:02d} | Final Step ({t_steps[-1]:.4f}) | RMSE: {final_rmse.item():.6f} | WRMSE: {final_wrmse.item():.6f}")

        all_runs_bt_true.append(torch.stack(bt_true_list))
        all_runs_bt_pred.append(torch.stack(bt_pred))
        all_runs_wrmse.append(run_wrmse)
    return all_runs_bt_true, all_runs_bt_pred, all_runs_wrmse

def plot_single_trace_compare(bt_pred,bt_true,day_str):
    fig = plt.figure(figsize=(14, 12)) 
    for idx, i in enumerate([0,1,2,3]):
        plt.subplot(2, 2, idx + 1)
        plt.plot(bt_pred[i,:],np.arange(len(bt_pred[i,:])),color='gray',  alpha=0.8, linewidth=3,label=r"Predicted $b_t$",)
        plt.plot(bt_true[i,:],np.arange(len(bt_pred[i,:])), color='darkred', linestyle='--', alpha=0.8, linewidth=3,label=r"Analytical $b_t$",)
        plt.xlabel(r'$b_t$',fontsize=18)
        plt.ylabel('y (m)',fontsize=18)
        plt.title(f"sample {i}",fontsize=18)
        plt.tick_params(axis='both', labelsize=18)
        plt.legend(fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{PROJECT_DIR}/output/result/paper_v4_lr25/analytical/"
                + 'four_times_sample_bt_compare_well1_' + day_str + '_v2.png', 
                dpi=300, bbox_inches='tight')
    plt.close()

def mean_and_std(mask,post_mu,post_Sigma,results_list,day_str):
    mask_flat_bool = (mask.view(-1) > 0).cpu()
    analytical_mu = post_mu[mask_flat_bool].cpu().to(torch.float64)
    analytical_sigma = torch.diag(post_Sigma)[mask_flat_bool].cpu().to(torch.float64)
    samples_tensor = torch.stack([res.view(-1) for res in results_list]).cpu().to(torch.float64)
    samples_valid = samples_tensor[:, mask_flat_bool]
    empirical_mean = torch.mean(samples_valid, dim=0)
    empirical_std = torch.std(samples_valid, dim=0)**2
    mean_mae = torch.mean(torch.abs(empirical_mean - analytical_mu)).item()
    std_mae = torch.mean(torch.abs(empirical_std - analytical_sigma)).item()
    mean_corr = np.corrcoef(empirical_mean.numpy(), analytical_mu.numpy())[0, 1]
    std_corr = np.corrcoef(empirical_std.numpy(), analytical_sigma.numpy())[0, 1]
    print(f"Mean (MAE): {mean_mae:.6f} | {mean_corr:.4f}")
    print(f"Std (MAE): {std_mae:.6f} | {std_corr:.4f}")
    plt.figure(figsize=(8,10))
    plt.plot(analytical_mu.squeeze().detach().cpu().numpy(), np.arange(95), color='gray',  alpha=0.8, linewidth=3,label=r"Analytical $\tilde{\mu}$",)
    plt.plot(empirical_mean.detach().cpu().numpy(), np.arange(95), color='darkred', linestyle='--', alpha=0.8, linewidth=3,label="Mean value of multiple samples",)
    plt.xlabel('Mean')
    plt.ylabel('y (m)')
    plt.title("mean and $\\tilde{\mu}$ comparation")
    plt.legend()
    plt.savefig(f"{PROJECT_DIR}/output/result/error_model/compare/"+'mean_and_mu_compare'+day_str+'.png')
    plt.close()
    plt.figure(figsize=(8,10))
    plt.plot(analytical_sigma.squeeze().detach().cpu().numpy(), np.arange(95), color='gray',  alpha=0.8, linewidth=3,label=r"Analytical $\tilde{\Sigma}$",)
    plt.plot(empirical_std.detach().cpu().numpy(), np.arange(95), color='darkred', linestyle='--', alpha=0.8, linewidth=3,label="Std value of multiple samples",)
    plt.xlabel('St. dev.')
    plt.ylabel('y (m)')
    plt.title("St. dev. and $\\tilde{\Sigma}$ comparation")
    plt.legend()
    plt.savefig(f"{PROJECT_DIR}/output/result/error_model/compare/"+'std_and_sigma_compare'+day_str+'.png')
    plt.close()
    return mean_mae,mean_corr,std_mae,std_corr

def plot_comprehensive_analysis(predicted_imp_well1, true_imp_well1,predicted_imp_well2, true_imp_well2, savepath,label1='well1',label2='well2',legend_label=True):
    """
    predicted_imp_well: (Samples, 95)
    true_imp_well: (95,)
    """
    p_np1 = predicted_imp_well1
    t_np1 = true_imp_well1
    p_np2 = predicted_imp_well2
    t_np2 = true_imp_well2
    depth1 = np.arange(64)
    depth2 = np.arange(31)

    fig1, (ax_inv, ax_score) = plt.subplots(1, 2, figsize=(10, 8), sharey=True)
    t_np1 = np.mean(t_np1,axis=0)
    p_np1 = np.mean(p_np1,axis=0)
    ax_inv.plot(t_np1 , depth1, color='darkred', alpha=0.7,linestyle='--', linewidth=2, label=r'Analytical $b_t$')
    ax_inv.plot( p_np1,depth1,color='gray',alpha=0.7,  linewidth=2,label=r'Predicted $b_t$')
    ax_inv.set_title(label1, fontsize=20)
    ax_inv.set_ylabel('y (m)', fontsize=20)
    ax_inv.set_xlabel('Velocity', fontsize=20)
    ax_inv.set_ylim(63, 0)
    ax_inv.grid(True, alpha=0.3)
    ax_inv.tick_params(axis='both', labelsize=18)

    t_np2 = np.mean(t_np2,axis=0)
    p_np2 = np.mean(p_np2,axis=0)
    ax_score.plot(t_np2, depth2, color='darkred', linestyle='--',alpha=0.7, linewidth=2, label=r'Analytical $b_t$')
    ax_score.plot(p_np2,depth2,color='gray',alpha=0.7,  linewidth=2,label=r'Predicted $b_t$')
    ax_score.set_title(label2, fontsize=20)
    ax_score.set_ylabel('y (m)', fontsize=20)
    ax_score.set_xlabel('Velocity', fontsize=20)
    ax_score.set_ylim(63, 0)
    if legend_label==True:
        ax_score.legend(fontsize=16)
    ax_score.grid(True, alpha=0.3)
    ax_score.tick_params(axis='both', labelsize=18)

    plt.savefig(savepath +'Wells_mean'+day_str+'.png',dpi=600, bbox_inches='tight')
    plt.savefig(savepath+'Wells_mean'+day_str+'.pdf',bbox_inches='tight')
    plt.close()
