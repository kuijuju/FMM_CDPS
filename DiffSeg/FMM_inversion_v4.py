import math
import copy
import torch
import torch.nn.functional as F
import numpy as np
from einops import rearrange
from typing import Optional
from torch import nn, einsum
from functools import partial
from collections import namedtuple
from einops.layers.torch import Rearrange
from utils_sr.FMM_utils import compute_miu_sigma

ModelPrediction = namedtuple('ModelPrediction', ['predict_noise', 'predict_x_start'])

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val

    if callable(d):
        return d()
    else:
        return d


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x


def up_sample(dim, dim_out=None):
    up_s = nn.Sequential(
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.Conv2d(dim, default(dim_out, dim), (3, 3), padding=1))
    return up_s


def down_sample(dim, dim_out=None):
    down_s = nn.Sequential(
        Rearrange('b c (h p1) (w p2) -> b (c p1 p2) h w', p1=2, p2=2),
        nn.Conv2d(dim * 4, default(dim_out, dim), (1, 1)))
    return down_s


class LayerNorm(nn.Module):
    def __init__(self, dim, bias=False):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.b = nn.Parameter(torch.zeros(1, dim, 1, 1)) if bias else None

    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        var = torch.var(x, dim=1, unbiased=False, keepdim=True)
        mean = torch.mean(x, dim=1, keepdim=True)
        return (x - mean) * (var + eps).rsqrt() * self.g + default(self.b, 0)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim_out, (3, 3), padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)

        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        x = self.act(x)
        return x


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, time_emb_dim=None, groups=8):
        super().__init__()

        self.block1 = Block(dim, dim_out, groups=groups)
        self.block2 = Block(dim_out, dim_out, groups=groups)

        self.res_conv = nn.Conv2d(dim, dim_out, (1, 1)) if dim != dim_out else nn.Identity()

        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, dim_out * 2)) if exists(time_emb_dim) else None

    def forward(self, x, time_emb=None):
        scale_shift = None
        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb)
            time_emb = rearrange(time_emb, 'b c -> b c 1 1')
            scale_shift = time_emb.chunk(2, dim=1)
        h = self.block1(x, scale_shift=scale_shift)
        h = self.block2(h)
        return h + self.res_conv(x)


def feed_forward_att(dim, mult=4):
    inner_dim = int(dim * mult)
    feed_forward_linear = nn.Sequential(LayerNorm(dim),
                                        nn.Conv2d(dim, inner_dim, (1, 1)),
                                        nn.GELU(),
                                        nn.Conv2d(inner_dim, dim, (1, 1)))
    return feed_forward_linear


class LinearAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()

        self.heads = heads
        self.scale = dim_head ** -0.5
        hidden_dim = dim_head * heads

        self.pre_norm = LayerNorm(dim)
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, (1, 1), bias=False)
        self.to_out = nn.Sequential(nn.Conv2d(hidden_dim, dim, (1, 1)), LayerNorm(dim))

    def forward(self, x):
        b, c, h, w = x.shape

        x = self.pre_norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(t, 'b (h c) x y -> b h c (x y)', h=self.heads), qkv)

        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)
        q = q * self.scale
        context = torch.einsum('b h d n, b h e n -> b h d e', k, v)

        out = torch.einsum('b h d e, b h d n -> b h e n', context, q)
        out = rearrange(out, 'b h c (x y) -> b (h c) x y', h=self.heads, x=h, y=w)

        return self.to_out(out)

class Attention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()

        self.heads = heads
        self.scale = dim_head ** -0.5
        hidden_dim = dim_head * heads

        self.pre_norm = LayerNorm(dim)
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, (1, 1), bias=False)
        self.to_out = nn.Conv2d(hidden_dim, dim, (1, 1))

    def forward(self, x):
        b, c, h, w = x.shape

        x = self.pre_norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(t, 'b (h c) x y -> b h c (x y)', h=self.heads), qkv)

        q = q * self.scale
        sim = einsum('b h d i, b h d j -> b h i j', q, k)
        attn = sim.softmax(dim=-1)
        out = einsum('b h i j, b h d j -> b h i d', attn, v)

        out = rearrange(out, 'b h (x y) d -> b (h d) x y', x=h, y=w)
        return self.to_out(out)


class MIDAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()

        self.heads = heads
        self.scale = dim_head ** -0.5
        hidden_dim = dim_head * heads

        self.pre_norm_x = LayerNorm(dim)
        self.pre_norm_c = LayerNorm(dim)

        self.to_qkv_x = nn.Conv2d(dim, hidden_dim * 3, (1, 1), bias=False)
        self.to_qkv_c = nn.Conv2d(dim, hidden_dim * 3, (1, 1), bias=False)
        self.to_out = nn.Conv2d(hidden_dim, dim, (1, 1))

    def forward(self, x, c_x):
        b, c, h, w = x.shape
        x = self.pre_norm_x(x)
        c_x = self.pre_norm_c(c_x)

        qkv_x = self.to_qkv_x(x).chunk(3, dim=1)
        qkv_c = self.to_qkv_c(c_x).chunk(3, dim=1)

        q, k, v = map(lambda t: rearrange(t, 'b (h c) x y -> b h c (x y)', h=self.heads), qkv_x)
        q_c, k_c, v_c = map(lambda t: rearrange(t, 'b (h c) x y -> b h c (x y)', h=self.heads), qkv_c)

        q_c = q_c * self.scale
        sim = einsum('b h d i, b h d j -> b h i j', q_c, k)
        attn = sim.softmax(dim=-1)
        out = einsum('b h i j, b h d j -> b h i d', attn, v)

        out = rearrange(out, 'b h (x y) d -> b (h d) x y', x=h, y=w)
        return self.to_out(out)

class MIDTransformer(nn.Module):
    def __init__(self, dim, dim_head=32, heads=4, depth=1):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Residual(MIDAttention(dim, dim_head=dim_head, heads=heads)),
                Residual(feed_forward_att(dim)),
                Residual(feed_forward_att(dim)),
                Residual(MIDAttention(dim, dim_head=dim_head, heads=heads))]))

    def forward(self, x, c):
        for attn_1, ff_linear_1, ff_linear_2, attn_2 in self.layers:
            x = attn_1(x, c)
            x1 = ff_linear_1(x)
            x2 = ff_linear_2(x)
            x = attn_2(x1, x2)
        return x

class FMMUnet2D_old(nn.Module):
    def __init__(self, 
                 dim=64, 
                 image_size=128, 
                 init_dim=None,
                 dim_mult: tuple = (1, 2, 4, 8), 
                 full_self_attn: tuple = (False, False, False, True), 
                 attn_dim_head=32,
                 attn_heads=4, 
                 mid_transformer_depth=1, 
                 resnet_block_groups=8,
                 skip_connect_condition_fmap=False):
        """Initialize the U-Net for flow-map impedance inversion."""
        super().__init__()

        self.image_size = image_size
        self.skip_connect_condition_fmap = skip_connect_condition_fmap

        self.input_img_channels = 1
        self.input_cond_channels = 1
        self.output_channels = 1

        init_dim = default(init_dim, dim)
        time_dim = dim * 4

        # Encode the start and end times separately before fusion.
        self.time_mlp_s = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        self.time_mlp_t = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )
        self.time_fusion = nn.Sequential(
            nn.Linear(time_dim * 2, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        self.init_conv = nn.Conv2d(self.input_img_channels, init_dim, 7, padding=3)
        self.cond_init_conv = nn.Conv2d(self.input_cond_channels, init_dim, 7, padding=3)

        dims = [init_dim, *map(lambda m: dim * m, dim_mult)]
        in_out = list(zip(dims[:-1], dims[1:]))

        block_klass = partial(ResnetBlock, groups=resnet_block_groups)

        attn_kwargs = dict(dim_head=attn_dim_head, heads=attn_heads)

        num_resolutions = len(in_out)
        assert len(full_self_attn) == num_resolutions

        self.downs = nn.ModuleList([])

        for ind, ((dim_in, dim_out), full_attn) in enumerate(zip(in_out, full_self_attn)):
            is_last = ind >= (num_resolutions - 1)
            attn_klass = Attention if full_attn else LinearAttention

            self.downs.append(nn.ModuleList([
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                Residual(attn_klass(dim_in, **attn_kwargs)),
                down_sample(dim_in, dim_out) if not is_last else nn.Conv2d(dim_in, dim_out, 3, padding=1)
            ]))

        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)
        self.mid_transformer = MIDTransformer(mid_dim, depth=mid_transformer_depth, **attn_kwargs)
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)

        # Initialize the conditioning encoder from a copy of the impedance encoder.
        self.ups = nn.ModuleList([])
        self.cond_downs = copy.deepcopy(self.downs)
        self.cond_mid_block1 = copy.deepcopy(self.mid_block1)

        for ind, ((dim_in, dim_out), full_attn) in enumerate(zip(reversed(in_out), reversed(full_self_attn))):
            is_last = ind == (len(in_out) - 1)
            attn_klass = Attention if full_attn else LinearAttention

            skip_connect_dim = dim_in * (2 if self.skip_connect_condition_fmap else 1)

            self.ups.append(nn.ModuleList([
                block_klass(dim_out + skip_connect_dim, dim_out, time_emb_dim=time_dim),
                block_klass(dim_out + skip_connect_dim, dim_out, time_emb_dim=time_dim),
                Residual(attn_klass(dim_out, **attn_kwargs)),
                up_sample(dim_out, dim_in) if not is_last else nn.Conv2d(dim_out, dim_in, 3, padding=1)
            ]))

        self.final_res_block = block_klass(dim * 2, dim, time_emb_dim=time_dim)
        self.final_conv = nn.Conv2d(dim, self.output_channels, 1)

    def forward(self, x, s, t, cond, x_self_cond=None):
        """Predict the flow-map velocity from impedance, conditioning data, and times s and t."""
        x = x.float()
        cond = cond.float()
        s = s.float()
        t = t.float()
        time_emb_s = self.time_mlp_s(s.squeeze(-1))  # [B, time_dim]
        time_emb_t = self.time_mlp_t(t.squeeze(-1))  # [B, time_dim]
        time_emb = torch.cat([time_emb_s, time_emb_t], dim=1)        # [B, 2*time_dim]
        time_emb = self.time_fusion(time_emb)

        x = self.init_conv(x)
        c = self.cond_init_conv(cond)
        r = x.clone()

        h = []
        skip_connect_c = self.skip_connect_condition_fmap

        for (block1, block2, attn, d_sample), (cond_block1, cond_block2, cond_attn, cond_d_sample) in zip(
            self.downs, self.cond_downs):

            x = block1(x, time_emb)
            c = cond_block1(c, time_emb)
            h.append([x, c] if skip_connect_c else [x])

            x = block2(x, time_emb)
            c = cond_block2(c, time_emb)
            x = attn(x)
            c = cond_attn(c)
            h.append([x, c] if skip_connect_c else [x])

            x = d_sample(x)
            c = cond_d_sample(c)
        x = self.mid_block1(x, time_emb)
        x = self.mid_block2(x, time_emb)

        for block1, block2, attn, up_s in self.ups:
            x = torch.cat((x, *h.pop()), dim=1)
            x = block1(x, time_emb)
            x = torch.cat((x, *h.pop()), dim=1)
            x = block2(x, time_emb)
            x = attn(x)
            x = up_s(x)
        x = torch.cat((x, r), dim=1)
        x = self.final_res_block(x, time_emb)
        x = self.final_conv(x)
        return x


def lambda_fn(t: torch.Tensor) -> torch.Tensor:
    return t

def lambda_dot(t: torch.Tensor) -> torch.Tensor:
    return torch.ones_like(t)

def sigma_fn(t: torch.Tensor, sigma_max: float):
    return sigma_max * t * (1.0 - t)

def sigma_dot_fn(t: torch.Tensor, sigma_max: float):
    return sigma_max * (1.0 - 2.0 * t)


def harddata_likelihood_error_model(
    x_t: torch.Tensor,
    x0_hat: torch.Tensor,
    obs_impedance: torch.Tensor,
    mask: torch.Tensor,
    sigma_obs: torch.Tensor,
    bias: torch.Tensor,
    method: str = "dps",
    sigma_denoiser: Optional[torch.Tensor] = None,
    ip_mean:float=8.1403867,
    ip_std: float=1.0271311,
    eps: float = 1e-12,
):
    x_t = x_t.requires_grad_(True)
    x0_hat = x0_hat.requires_grad_(True)
    if x0_hat.dim() == 3:
        x0_hat = x0_hat.unsqueeze(1)
    if obs_impedance.dim() == 3:
        obs_impedance = obs_impedance.unsqueeze(1)

    B = x0_hat.shape[0]
    dtype = torch.float32

    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0).expand(B, 1, *mask.shape)
    elif mask.dim() == 3:
        mask = mask.unsqueeze(1)
    mask = mask.to(dtype=torch.bool, device=x0_hat.device)
    res = obs_impedance - x0_hat        
    diff = res[mask] 
    diff = diff + bias[mask.squeeze()]

    Ctotal = sigma_obs.to(dtype=dtype) + sigma_denoiser.to(dtype=dtype) 
    mask_flat = mask.view(-1)
    Ctotal = Ctotal[mask_flat][:, mask_flat]

    Ctotal_inverse  = torch.inverse(Ctotal) 
    log_likelihood = -0.5 * torch.matmul(diff, torch.matmul(Ctotal_inverse,  diff))
    grads = torch.autograd.grad(log_likelihood.sum(), x_t)[0]
    return log_likelihood.detach(),grads.detach()

def geom_linspace(n, gamma):
    if n < 2:
        return np.array([0.0])

    if abs(gamma - 1.0) < 1e-9: 
        dt1 = 1.0 / (n - 1)
        return np.linspace(0, 1, n)
    else:
        dt1 = (1 - gamma) / (1 - gamma**(n-1))

    intervals = dt1 * (gamma**np.arange(n - 1))

    schedule = np.zeros(n)
    schedule[1:] = np.cumsum(intervals)
    schedule[-1] = 1.0
    return schedule

class FMM_ImpedanceInversion(nn.Module):
    """
    x0: true impedance (target)
    x_base: noise
    cond: seismic data (condition)
    """
    def __init__(self, model: nn.Module, sigma_max: float = 0.05, device='cuda',
                 diag_weight: float = 1.0, offdiag_weight: float = 1.0):
        super().__init__()
        self.model = model
        self.sigma_max = float(sigma_max)
        self.device_name = device
        self.diag_weight = float(diag_weight)
        self.offdiag_weight = float(offdiag_weight)
        self.rng = torch.Generator(device='cuda')
        self.rng.manual_seed(2019)
        self.hard_data_error = 0.2

    def stochastic_interpolant(self, x0: torch.Tensor, x_base: torch.Tensor, 
                             t: torch.Tensor, eps: Optional[torch.Tensor]=None):
        """
        x_t = (1-lambda(t)) * x_base + lambda(t) * x0 + sigma(t) * eps
        
        Args:
            x0: true impedance (B, 1, H, W) or (B, 1, L) for 1D
            x_base: low frequency model (same shape as x0)
            t: time in [0,1] (B,) or (B,1)
            eps: noise (optional)
        """
        B = x0.shape[0]
        device = x0.device
        if t.dim() == 1:
            t_b = t.view(B, *([1] * (x0.dim() - 1)))  
            t_model = t.view(B, 1)
        elif t.dim() == 2 and t.shape[1] == 1:
            t_b = t.view(B, *([1] * (x0.dim() - 1)))
            t_model = t
        else:
            raise ValueError("t must be (B,) or (B,1)")

        if eps is None:
            eps = torch.randn_like(x0)

        lam = lambda_fn(t_b)            
        lam_dot_v = lambda_dot(t_b)
        s = sigma_fn(t_b, self.sigma_max)
        s_dot_v = sigma_dot_fn(t_b, self.sigma_max)

        x_t = (1.0 - lam) * x_base + lam * x0 + s * eps

        xdot = lam_dot_v * (x0 - x_base) + s_dot_v * eps

        return x_t, xdot, eps, t_model

    def lagrangian(self, x0, x_base, s, t):
        B = x0.shape[0]
        x_s, xdot_true, eps, s_model = self.stochastic_interpolant(x0, x_base, s)
        phi_st = self.model(x_s, s.view(B,1), t.view(B,1),x_s)
        X_st = x_s + (t.view(B,1,1,1) - s.view(B,1,1,1)) * phi_st
        dt_Xts = self.model(X_st, t.view(B,1), s.view(B,1),x_s)
        X_ts = X_st + (s.view(B,1,1,1) - t.view(B,1,1,1)) * dt_Xts
        loss1 = F.mse_loss(dt_Xts, xdot_true)
        loss2 = F.mse_loss(X_ts, x_s)
        loss = loss1 + loss2
        return loss

    def sample_s_t_diagonal_anneal(self,
        batch_size: int,
        curr_iter: int,
        anneal_steps: int,
        anneal_schedule: torch.Tensor,
        tmin: float = 0.0,
        tmax: float = 0.05,
        generator: torch.Generator = None,
        device: torch.device = None,
    ):
        """Sample paired times and clamp the offset time to the interval [tmin, tmax]."""
        delta = tmax
        min_off = -delta
        max_off = delta
        if generator is None:
            t_batch = (torch.rand(batch_size, device=device) * (tmax - tmin) + tmin)
            offset = (torch.rand(batch_size, device=device) * (max_off - min_off) + min_off)
        else:
            t_batch = (torch.empty(batch_size, device=device).uniform_(tmin, tmax, generator=generator))
            offset = (torch.empty(batch_size, device=device).uniform_(min_off, max_off, generator=generator))


        s_batch = t_batch + offset
        s_batch = torch.clamp(s_batch, min=tmin, max=tmax)
        return t_batch,s_batch

    def compute_loss_v2(self, x0, x_base, steps,diag_bs=None, offdiag_bs=None):
        anneal_steps= 260000
        anneal_schedule = torch.linspace(0.05, 1, anneal_steps, device=x0.device)
        batch_size=x0.shape[0]     
        base_val, neighbor_val = self.sample_s_t_diagonal_anneal(
            batch_size=batch_size,
            curr_iter=steps,            
            anneal_steps=anneal_steps,
            anneal_schedule=anneal_schedule,
            tmin=0.0,
            tmax=1.0,
            generator = self.rng,
            device=x0.device,
        )
        # Pair the start time with a nearby target or with the endpoint at t = 1.
        s_diag = base_val
        t_local = s_diag + (torch.rand(batch_size, device=x0.device) * 0.05) 
        t_local = torch.clamp(t_local, min=0.0, max=1.0)


        mask = torch.rand(batch_size, device=x0.device, generator=self.rng) < 0.5
        t_fixed = torch.ones_like(t_local)
        t_diag = torch.where(mask, t_fixed, t_local)
        loss = self.lagrangian(x0, x_base, s_diag, t_diag)

        return loss

    def train_step(self, optimizer, x0, x_base,steps):
        self.train()
        optimizer.zero_grad()
        loss = self.compute_loss_v2(x0, x_base,steps)
        loss.backward()
        optimizer.step()
        return loss.item()

    @torch.no_grad()
    def sample(self, x_base, sample_steps: int = 100):
        self.eval()
        B = x_base.shape[0]
        device = x_base.device
        x = x_base.clone().to(device)

        dt = 1.0 / sample_steps
        for i in range(sample_steps):
            t = torch.full((B,), i * dt, device=device)
            phi = self.model(x, t.view(B,1), (t + dt).view(B,1),x)
            x = x + phi * dt
        return x


    def sample_linear_error_model(self, cond, x_base, obs,mask,x_clean,sigma_table,bias,Sigma,X_mean,sample_steps: int = 100):
        self.eval()
        B = cond.shape[0]
        device = cond.device
        t_values = []
        vel_norms = []
        score_norms = []
        wrmse1 = []
        wrmse2 = []
        vel_norms_like = []
        score_norms_like = []
        score_norms_like_weight = []
        predicted_image = []
        predicted_bt = []
        predicted_image_uncon = []
        vel_update_norm_10 = []
        vel_mean_10 = []
        vel_update_mean_10 =[]
        log_like = []
        MSE = []
        weighted = []
        x = x_base.to(device)
        dt_N = 1.0 / sample_steps
        eps = 1e-6
        eps_2 = 1e-10
        lambda0 = 0.35
        lambda_k = 2.0
        ip_std = 1.0271311
        sigma_yh = self.hard_data_error
        dim = (x_base.shape[2])** 2
        C_d = ((sigma_yh) ** 2) * torch.eye(dim)
        s_scalar_list = geom_linspace(sample_steps, 1.02)
        post_mu,post_sigma = compute_miu_sigma(obs, mask, Sigma, C_d,X_mean)
        obs_noise = obs + torch.randn_like(obs)*sigma_yh
        print('s_scalar:',s_scalar_list)
        t_scalar = 1
        t = torch.full((B,), t_scalar, device=device)
        predicted_image.extend(x)
        for i in (range(sample_steps-1)): 
            x = x.detach()
            xs = x.requires_grad_(True)
            s_scalar = s_scalar_list[i]
            s = torch.full((B,), s_scalar, device=device)
            if i ==(sample_steps-2):
                s_next_scalar = 1
                s_next = torch.full((B,), s_next_scalar, device=device)
                print('s_next:',s_scalar,s_next_scalar)
            else:
                s_next_scalar = s_scalar_list[i+1]
                s_next = torch.full((B,), s_next_scalar, device=device)
            dt = s_next.view(B,1,1,1)-s.view(B,1,1,1)
            dt_1 = t.view(B,1,1,1) -s.view(B,1,1,1)
            phi_st = self.model(xs, s.view(B,1), t.view(B,1), cond)
            x1 = xs + phi_st * dt_1
            C_error = sigma_table[i].to(device)  
            Mean_bias = bias[i].to(device)
            loglik, likelihood_score = harddata_likelihood_error_model(
                x_t = xs,
                x0_hat=x1,
                obs_impedance=obs_noise,
                mask=mask,
                sigma_obs=C_d.to(device),
                bias = Mean_bias,
                sigma_denoiser = C_error,
                ip_mean=8.1403867,
                ip_std=1.0271311,
                method="cdps")

            mask = mask.bool() 
            likelihood_score = likelihood_score.detach()
            xs_no_grad = xs.detach()
            if s_scalar > 0.002:
                with torch.no_grad():
                    b_s = self.model(xs, (s).view(B,1), s_next.view(B,1), cond)
                    s_b = s.view(B, 1, 1, 1) 
                    Sp = (s_b*b_s-xs)/(1-s_b)
                    weighted_now = ((torch.log(s_next)-s_next)-(torch.log(s)-s))
                    weighted_now_dt = weighted_now/dt
                    Sl_weight =  weighted_now_dt * likelihood_score
                    v_final = b_s +  Sl_weight
                    x_next = v_final*dt + xs_no_grad
                x = x_next.detach()
            else:
                with torch.no_grad():
                    b_s = self.model(xs, s.view(B,1), s_next.view(B,1), cond)
                    s_b = s.view(B,1,1,1)
                    weighted_now_dt = 0
                    Sl_weight = torch.zeros(likelihood_score.shape)
                    v_final = b_s
                x = v_final*dt + xs_no_grad

            res = (obs_noise - x)
            wrmse = torch.sqrt(torch.mean((res[mask] / sigma_yh)**2))
            mse = torch.sum(res[mask]**2)/torch.sum(mask)
            print('wrmse,mse:',wrmse,mse)
            t_values.append(s_scalar.item())
            wrmse1.append(wrmse.item())
            MSE.append(mse.item())
            st_norm_likelihood = torch.sqrt((likelihood_score ** 2).mean(dim=(1,2,3)))
            st_norm_weight = torch.sqrt((Sl_weight ** 2).mean(dim=(1,2,3)))
            score_norms_like.append(st_norm_likelihood)
            predicted_bt.extend(v_final)
            predicted_image.extend(x)
            log_like.append(loglik)
            weighted.append(weighted_now_dt)

        return x,t_values,vel_norms,score_norms,score_norms_like,score_norms_like_weight,predicted_image,predicted_bt,wrmse1,MSE,log_like,vel_update_norm_10,obs,vel_mean_10,vel_update_mean_10,weighted,post_mu,post_sigma
