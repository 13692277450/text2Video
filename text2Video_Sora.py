import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"  # 允许同一进程加载多个 Intel OpenMP runtime；这是兼容性绕行设置。

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. 简化 VAE：3D 卷积把视频压缩到潜在空间，再解码回来
# ============================================================
class VideoVAE(nn.Module):
    def __init__(self, in_ch=3, latent_ch=4):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv3d(in_ch, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv3d(16, latent_ch, 3, stride=2, padding=1),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose3d(latent_ch, 16, 4, stride=2, padding=1), nn.SiLU(),
            nn.ConvTranspose3d(16, in_ch, 4, stride=2, padding=1),
        )

    def encode(self, x):
        return self.enc(x)

    def decode(self, z):
        return self.dec(z)


# ============================================================
# 2. 时空补丁化：用 3D 卷积等价实现切块 + 线性投影
# ============================================================
class Patchify3D(nn.Module):
    def __init__(self, in_ch, patch_size, dim):
        super().__init__()
        pt, ph, pw = patch_size
        self.patch_size = patch_size
        self.proj = nn.Conv3d(
            in_ch, dim,
            kernel_size=(pt, ph, pw),
            stride=(pt, ph, pw),
        )

    def forward(self, x):
        # x: [B, C, T, H, W] -> [B, dim, T', H', W']
        x = self.proj(x)
        B, D, T, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, N, D]
        return x, (T, H, W)

    def unpatchify(self, x, grid, out_ch):
        """[B, N, D] -> [B, out_ch, T, H, W]"""
        B, N, D = x.shape
        T, H, W = grid
        pt, ph, pw = self.patch_size
        x = x.transpose(1, 2).reshape(B, D, T, H, W)
        x = F.conv_transpose3d(
            x, self.proj.weight.flip(2, 3, 4), self.proj.bias,
            stride=(pt, ph, pw),
        )
        return x


# ============================================================
# 3. 时间步嵌入
# ============================================================
class TimestepEmbedder(nn.Module):
    def __init__(self, dim, freq_dim=64):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim * 2, dim), nn.SiLU(), nn.Linear(dim, dim)
        )

    def forward(self, t):
        # t: [B], 0~1
        half = self.freq_dim
        device = t.device
        freqs = torch.exp(
            torch.arange(half, device=device) * (-math.log(10000.0) / half)
        )
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


# ============================================================
# 4. DiT Block：adaLN 调制 + 自注意力 + MLP
# ============================================================
class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

    def forward(self, x, cond):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.ada(cond).chunk(6, dim=-1)

        h = self.norm1(x) * (1 + scale_msa[:, None]) + shift_msa[:, None]
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate_msa[:, None] * h

        h = self.norm2(x) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        x = x + gate_mlp[:, None] * self.mlp(h)
        return x


# ============================================================
# 5. DiT 主体
# ============================================================
class DiT(nn.Module):
    def __init__(self, dim=64, depth=2, heads=4,
                 patch_size=(1, 2, 2), in_ch=4):
        super().__init__()
        self.patchify = Patchify3D(in_ch, patch_size, dim)
        self.t_embed = TimestepEmbedder(dim)

        # 可学习文本条件投影（教学占位，真实用 T5/CLIP）
        self.text_proj = nn.Linear(64, dim)

        self.blocks = nn.ModuleList(
            [DiTBlock(dim, heads) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 2))

        patch_vol = patch_size[0] * patch_size[1] * patch_size[2]
        self.out_ch = in_ch
        self.head = nn.Linear(dim, in_ch * patch_vol)

    def forward(self, x, t, text_emb):
        tokens, grid = self.patchify(x)              # [B, N, D]
        cond = self.t_embed(t) + self.text_proj(text_emb)  # [B, D]

        for blk in self.blocks:
            tokens = blk(tokens, cond)

        shift, scale = self.final_ada(cond).chunk(2, dim=-1)
        tokens = self.final_norm(tokens) * (1 + scale[:, None]) + shift[:, None]
        tokens = self.head(tokens)                   # [B, N, C*pt*ph*pw]
        return tokens, grid

    def predict_noise(self, x, t, text_emb):
        tokens, grid = self.forward(x, t, text_emb)
        B, N, _ = tokens.shape
        T, H, W = grid
        pt, ph, pw = self.patchify.patch_size
        tokens = tokens.reshape(B, T, H, W, self.out_ch, pt, ph, pw)
        tokens = tokens.permute(0, 4, 1, 5, 2, 6, 3, 7)
        return tokens.reshape(B, self.out_ch, T * pt, H * ph, W * pw)


# ============================================================
# 6. 扩散工具
# ============================================================
def make_beta_schedule(num_steps=1000):
    return torch.linspace(1e-4, 0.02, num_steps)


class Diffusion:
    def __init__(self, num_steps=1000):
        self.num_steps = num_steps
        betas = make_beta_schedule(num_steps)
        self.alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = self.alphas_cumprod.sqrt()
        self.sqrt_one_minus_alphas_cumprod = (1 - self.alphas_cumprod).sqrt()

    def q_sample(self, x0, t_idx, noise):
        a = self.sqrt_alphas_cumprod[t_idx].view(-1, 1, 1, 1, 1)
        b = self.sqrt_one_minus_alphas_cumprod[t_idx].view(-1, 1, 1, 1, 1)
        return a * x0 + b * noise


# ============================================================
# 7. 训练一步 / 采样
# ============================================================
def train_step(vae, dit, diffusion, video, text_emb):
    with torch.no_grad():
        z0 = vae.encode(video)
    B = z0.shape[0]
    t_idx = torch.randint(0, diffusion.num_steps, (B,))
    noise = torch.randn_like(z0)
    zt = diffusion.q_sample(z0, t_idx, noise)
    t_norm = t_idx.float() / diffusion.num_steps
    pred = dit.predict_noise(zt, t_norm, text_emb)
    return F.mse_loss(pred, noise)


@torch.no_grad()
def sample(vae, dit, diffusion, text_emb, latent_shape, steps=50):
    device = next(dit.parameters()).device
    z = torch.randn(latent_shape, device=device)
    for i in range(steps):
        t_val = 1.0 - i / steps
        t = torch.full((latent_shape[0],), t_val, device=device)
        pred = dit.predict_noise(z, t, text_emb)
        z = z - pred / steps
    return vae.decode(z)


# ============================================================
# 8. 主流程
# ============================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    B, C, T, H, W = 2, 3, 8, 16, 16

    vae = VideoVAE(in_ch=3, latent_ch=4).to(device)
    dit = DiT(dim=64, depth=2, heads=4, patch_size=(1, 2, 2), in_ch=4).to(device)
    diffusion = Diffusion(num_steps=1000)

    video = torch.randn(B, C, T, H, W, device=device)
    text_emb = torch.randn(B, 64, device=device)

    # 一步训练
    loss = train_step(vae, dit, diffusion, video, text_emb)
    print("train loss:", loss.item())

    # 反向传播（演示可训练）
    loss.backward()
    print("backward ok")

    # 采样
    with torch.no_grad():
        z0 = vae.encode(video)
        out = sample(vae, dit, diffusion, text_emb, z0.shape, steps=10)
    print("sampled video shape:", tuple(out.shape))