from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
import ipdb


PROJECT_DIR = Path(__file__).resolve().parents[1]
min_dt = 0.1      
bs = 5000  


def sample_original_fmm(
    total_iterations,
    anneal_steps,
    num_samples=1_000_000,
    seed=42,
):
    rng = np.random.default_rng(seed)

    iterations = rng.integers(
        0,
        total_iterations,
        size=num_samples,
    )

    delta = np.ones(num_samples)

    anneal_mask = iterations < anneal_steps

    delta[anneal_mask] = (
        0.05
        + 0.95
        * iterations[anneal_mask]
        / (anneal_steps - 1)
    )

    t = rng.uniform(0.0, 1.0, size=num_samples)

    perturbation = rng.uniform(
        -1.0,
        1.0,
        size=num_samples,
    ) * delta

    s = np.clip(
        t + perturbation,
        0.0,
        1.0,
    )

    return s, t

def sample_original_annealing_phase(
    num_samples=1_000_000,
    anneal_steps=7500,
    delta_min=0.05,
    delta_max=1.0,
    total_iterations=None,
    seed=42,
):
    """
    Sample the overall distribution of (s, t) during the complete
    diagonal-annealing phase with delta < 1.

    The intended original sampling rule is:
        t ~ Uniform(0, 1)
        offset ~ Uniform(-delta_k, delta_k)
        s = clip(t + offset, 0, 1)
    """

    rng = np.random.default_rng(seed)

    num_valid_anneal_iterations = anneal_steps - 1

    if total_iterations is not None:
        num_valid_anneal_iterations = min(
            num_valid_anneal_iterations,
            total_iterations,
        )

    iterations = rng.integers(
        low=0,
        high=num_valid_anneal_iterations,
        size=num_samples,
    )

    delta = (
        delta_min
        + (delta_max - delta_min)
        * iterations
        / (anneal_steps - 1)
    )

    t = rng.uniform(
        0.0,
        1.0,
        size=num_samples,
    )

    offset = rng.uniform(
        -1.0,
        1.0,
        size=num_samples,
    ) * delta

    s = np.clip(
        t + offset,
        0.0,
        1.0,
    )

    return s, t, delta
def plot_st_distribution(
    s,
    t,
    method_name,
    savepath,
    output_name,
    seed=42,
):
    time_difference = t - s

    rng = np.random.default_rng(seed)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0, 0].hist(
        s,
        bins=100,
        range=(0, 1),
        density=True,
        color="steelblue",
        alpha=0.8,
        edgecolor="none",
    )
    axes[0, 0].set_xlabel(r"$s$", fontsize=22)
    axes[0, 0].set_ylabel("Density", fontsize=22)

    axes[0, 1].hist(
        t,
        bins=100,
        range=(0, 1),
        density=True,
        color="darkorange",
        alpha=0.8,
        edgecolor="none",
    )
    axes[0, 1].set_xlabel(r"$t$", fontsize=22)
    axes[0, 1].set_ylabel("Density", fontsize=22)

    axes[1, 0].hist(
        time_difference,
        bins=100,
        range=(-1, 1),
        density=True,
        color="seagreen",
        alpha=0.8,
        edgecolor="none",
    )
    axes[1, 0].set_xlabel(r"$t-s$", fontsize=22)
    axes[1, 0].set_ylabel("Density", fontsize=22)

    scatter_num = min(20000, len(t))
    indices = rng.choice(
        len(t),
        size=scatter_num,
        replace=False,
    )

    axes[1, 1].scatter(
        t[indices],
        time_difference[indices],
        s=3,
        alpha=0.15,
        color="purple",
        edgecolors="none",
    )
    axes[1, 1].axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )
    axes[1, 1].set_xlabel(r"$t$", fontsize=22)
    axes[1, 1].set_ylabel(r"$t-s$", fontsize=22)

    axes[0, 0].set_xlim(0, 1)
    axes[0, 1].set_xlim(0, 1)
    axes[1, 0].set_xlim(-1, 1)
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_ylim(-1, 1)

    for label, ax in zip(("(a)", "(b)", "(c)", "(d)"), axes.flat):
        ax.tick_params(axis="both", labelsize=22)
        ax.grid(alpha=0.2)


    plt.tight_layout(rect=[0, 0, 1, 0.95])

    plt.savefig(savepath+output_name+'_v2.png',dpi=300,bbox_inches="tight",)
    plt.savefig(savepath+output_name+'_v2.pdf',bbox_inches="tight",)

    plt.show()

my_n_epochs = 1000
steps_per_epoch = 281
my_total_iterations = my_n_epochs * steps_per_epoch

s_original, t_original = sample_original_fmm(
    total_iterations=my_total_iterations,
    anneal_steps=7500,
    num_samples=1000000,
    seed=42,
)
s_original_early, t_original_early, delta_original = (
    sample_original_annealing_phase(
        num_samples=1_000_000,
        anneal_steps=7500,
        delta_min=0.05,
        delta_max=1.0,
        seed=42,
    )
)
plot_st_distribution(
    s=s_original,
    t=t_original,
    method_name="Original FMM time-pair sampling",
    savepath=f"{PROJECT_DIR}/output/result/no_condition/",
    output_name="original_fmm_st_distribution_publication_style",
)
plot_st_distribution(
    s=s_original_early,
    t=t_original_early,
    method_name=(
        r"Original FMM sampling during annealing "
        r"($0.05 \leq \delta < 1$)"
    ),
    savepath=f"{PROJECT_DIR}/output/result/no_condition/",
    output_name="original_fmm_annealing_phase_publication_style",
)

def sample_proposed_s_t(
    num_samples=1_000_000,
    local_half_width=0.05,
    endpoint_probability=0.5,
    seed=42,
):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    s = torch.rand(
        num_samples,
        generator=generator,
    )

    offset = (
        2.0
        * local_half_width
        * torch.rand(num_samples, generator=generator)
        - local_half_width
    )

    t_local = torch.clamp(
        s + offset,
        min=0.0,
        max=1.0,
    )

    endpoint_mask = (
        torch.rand(num_samples, generator=generator)
        < endpoint_probability
    )

    t = torch.where(
        endpoint_mask,
        torch.ones_like(t_local),
        t_local,
    )

    return s.numpy(), t.numpy()

def plot_proposed_st_distribution(
    savepath,
    num_samples=1_000_000,
    local_half_width=0.05,
    endpoint_probability=0.5,
    scatter_num=20000,
    seed=42,
    output_name="proposed_st_distribution.pdf",
):
    s, t = sample_proposed_s_t(
        num_samples=num_samples,
        local_half_width=local_half_width,
        endpoint_probability=endpoint_probability,
        seed=seed,
    )

    dt = t - s


    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
    )

    bins_st = np.linspace(0, 1, 101)
    bins_dt = np.linspace(-1, 1, 201)

    axes[0, 0].hist(
        s,
        bins=bins_st,
        density=True,
        color="steelblue",
        alpha=0.85,
        edgecolor="none",
    )
    axes[0, 0].set_xlabel(r"$s$", fontsize=22)
    axes[0, 0].set_ylabel("Density", fontsize=22)
    axes[0, 0].set_xlim(0, 1)

    axes[0, 1].hist(
        t,
        bins=bins_st,
        density=True,
        color="darkorange",
        alpha=0.85,
        edgecolor="none",
    )
    axes[0, 1].set_xlabel(r"$t$", fontsize=22)
    axes[0, 1].set_ylabel("Density", fontsize=22)
    axes[0, 1].set_xlim(0, 1)

    axes[1, 0].hist(
        dt,
        bins=bins_dt,
        density=True,
        color="seagreen",
        alpha=0.85,
        edgecolor="none",
    )
    axes[1, 0].set_xlabel(r"$t-s$", fontsize=22)
    axes[1, 0].set_ylabel("Density", fontsize=22)
    axes[1, 0].set_xlim(-1, 1)

    rng = np.random.default_rng(seed)

    scatter_num = min(scatter_num, num_samples)

    indices = rng.choice(
        num_samples,
        size=scatter_num,
        replace=False,
    )

    axes[1, 1].scatter(
        t[indices],
        dt[indices],
        s=4,
        alpha=0.15,
        color="purple",
        edgecolors="none",
        rasterized=True,
    )

    axes[1, 1].axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    axes[1, 1].set_xlabel(r"$t$", fontsize=22)
    axes[1, 1].set_ylabel(r"$t-s$", fontsize=22)
    axes[1, 1].set_xlim(-0.02, 1.03)
    axes[1, 1].set_ylim(-1, 1)
    for label, ax in zip(("(a)", "(b)", "(c)", "(d)"), axes.flat):
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=22,
            width=1.2,
        )
        ax.grid(
            linestyle="--",
            linewidth=0.6,
            alpha=0.25,
        )


    plt.tight_layout(rect=[0, 0, 1, 0.96])

    plt.savefig( savepath+output_name+'_v2.png', format="png", bbox_inches="tight", dpi=300,)
    plt.savefig( savepath+output_name+'_v2.pdf', format="pdf", bbox_inches="tight",)
    plt.show()

    print(f"Number of samples: {num_samples:,}")
    print(f"Local half-width: {local_half_width}")
    print(f"Endpoint probability: {endpoint_probability}")
    print(f"Empirical P(t = 1): {np.mean(t == 1.0):.4f}")


plot_proposed_st_distribution(
    savepath=f"{PROJECT_DIR}/output/result/no_condition/",
    num_samples=1000000,
    local_half_width=0.05,
    endpoint_probability=0.5,
    scatter_num=20000,
    seed=42,
    output_name="proposed_s_t_publication_style",
)

ipdb.set_trace()

def sample_s_t_diagonal_anneal_v2(
    batch_size: int,
    tmin: float = 0.0,
    tmax: float = 0.05,
    generator: torch.Generator = None,
):
    delta = tmax
    min_off = -delta
    max_off = delta
    if generator is None:
        t_batch = (torch.rand(batch_size) * (tmax - tmin) + tmin)
        offset = (torch.rand(batch_size) * (max_off - min_off) + min_off)
    else:
        t_batch = (torch.empty(batch_size).uniform_(tmin, tmax, generator=generator))
        offset = (torch.empty(batch_size).uniform_(min_off, max_off, generator=generator))
    s_batch = t_batch + offset
    return t_batch,s_batch

tmin =0.0
tmax = 1.0     
base_val, neighbor_val = sample_s_t_diagonal_anneal_v2(
    batch_size=bs,
    tmin=0.0,
    tmax=1.0,
)
s_diag = base_val
t_local = s_diag + (torch.rand(bs) * 0.1 - 0.05) 
t_local = torch.clamp(t_local, min=0.0, max=1.0)

mask = torch.rand(bs) < 0.5
t_diag = torch.where(mask, torch.ones_like(t_local), t_local)

dt = t_diag - s_diag


s = s_diag.numpy()
t = t_diag.numpy()
dt_val = dt.numpy()

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0, 0].hist(s, bins=100, density=True)
axes[0, 0].set_title("PDF of s")
axes[0, 0].set_xlabel("s")
axes[0, 0].set_ylabel("Density")

axes[0, 1].hist(t, bins=100, density=True)
axes[0, 1].set_title("PDF of t")
axes[0, 1].set_xlabel("t")
axes[0, 1].set_ylabel("Density")

axes[1, 0].hist(dt_val, bins=100, density=True)
axes[1, 0].set_title("PDF of t - s")
axes[1, 0].set_xlabel("t - s")
axes[1, 0].set_ylabel("Density")

axes[1, 1].scatter(t, dt_val, s=80)
axes[1, 1].set_title("Scatter: t vs (t - s)")
axes[1, 1].set_xlabel("t")
axes[1, 1].set_ylabel("t-s")


plt.tight_layout()
plt.show()
plt.savefig(f"{PROJECT_DIR}/output/result/no_condition/pdf_s_t_bs16_0707.png")
