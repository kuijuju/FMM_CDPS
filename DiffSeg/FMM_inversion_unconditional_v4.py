import math
import copy
import torch
import numpy as np
from einops import rearrange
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


    def sample_linear_unconditional(self, cond,x_base, obs,mask,x_clean,sigma_table,bias,Sigma,X_mean,sample_steps: int = 100):
        self.eval()
        B = x_base.shape[0]
        device = x_base.device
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
        predicted_bt_uncon = []
        predicted_image_uncon = []
        vel_update_norm_10 = []
        vel_mean_10 = []
        vel_update_mean_10 =[]
        log_like = []
        MSE = []
        weighted = []
        x = x_base.to(device)
        x_uncon = x_base.to(device)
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
        obs = obs + torch.randn_like(obs)*sigma_yh
        t_scalar = 1
        t = torch.full((B,), t_scalar, device=device)
        predicted_image.extend(x)
        predicted_image_uncon.extend(x_uncon)
        for i in (range(sample_steps-1)): 
            x = x.detach()
            xs = x.requires_grad_(True)
            xs_uncon = x_uncon.detach()
            s_scalar = s_scalar_list[i]
            s = torch.full((B,), s_scalar, device=device)
            if i ==(sample_steps-2):
                s_next_scalar = 1
                s_next = torch.full((B,), s_next_scalar, device=device)
            else:
                s_next_scalar = s_scalar_list[i+1]
                s_next = torch.full((B,), s_next_scalar, device=device)
            dt = s_next.view(B,1,1,1)-s.view(B,1,1,1)
            dt_1 = t.view(B,1,1,1) -s.view(B,1,1,1)

            phi_st = self.model(xs, s.view(B,1), t.view(B,1),cond)
            x1 = xs + phi_st * dt_1
            res = (obs - x1)
            mask = mask.bool() 
            xs_no_grad = xs.detach()
            if s_scalar > 0.002:
                with torch.no_grad():
                    b_s_uncon = self.model(xs_uncon, (s).view(B,1), s_next.view(B,1),cond)
                    x_uncon = xs_uncon + b_s_uncon*dt
                x_uncon = x_uncon.detach()
            else:
                b_s_uncon = self.model(xs_uncon, (s).view(B,1), s_next.view(B,1),cond)
                x_uncon = x + b_s_uncon*dt

            t_values.append(s_scalar)
            predicted_bt_uncon.extend(b_s_uncon)
            predicted_image_uncon.extend(x_uncon)
        return x_uncon,t_values,vel_norms,score_norms,score_norms_like,score_norms_like_weight,predicted_image_uncon,predicted_bt_uncon,wrmse1,MSE,log_like,vel_update_norm_10,obs,vel_mean_10,vel_update_mean_10,weighted,post_mu,post_sigma

    def sample_linear_unconditional_v2(self, cond,x_base, obs,x_clean,sample_steps: int = 100):
        self.eval()
        B = x_base.shape[0]
        device = x_base.device
        t_values = []
        predicted_image = []
        predicted_image_uncon = []
        x = x_base.to(device)
        x_uncon = x_base.to(device)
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
        obs = obs + torch.randn_like(obs)*sigma_yh

        t_scalar = 1
        t = torch.full((B,), t_scalar, device=device)
        predicted_image_uncon.extend(x_uncon)
        for i in (range(sample_steps-1)): 
            x = x.detach()
            xs = x.requires_grad_(True)
            xs_uncon = x_uncon.detach()
            s_scalar = s_scalar_list[i]
            s = torch.full((B,), s_scalar, device=device)
            if i ==(sample_steps-2):
                s_next_scalar = 1
                s_next = torch.full((B,), s_next_scalar, device=device)
            else:
                s_next_scalar = s_scalar_list[i+1]
                s_next = torch.full((B,), s_next_scalar, device=device)
            dt = s_next.view(B,1,1,1)-s.view(B,1,1,1)
            dt_1 = t.view(B,1,1,1) -s.view(B,1,1,1)

            with torch.no_grad():
                b_s_uncon = self.model(xs_uncon, (s).view(B,1), s_next.view(B,1),cond)
                x_uncon = xs_uncon + b_s_uncon*dt
            x_uncon = x_uncon.detach()
            t_values.append(s_scalar)
        return x_uncon,t_values
