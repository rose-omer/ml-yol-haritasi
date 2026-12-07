import torch

def min_snr_eps_kaybi(eps, eps_hat, abar_t, gamma=5.0):
    """eps, eps_hat: (B, C, H, W); abar_t: (B,). Piksel ortalamalı min-SNR epsilon kaybı."""
    snr = abar_t / (1 - abar_t)
    carpan = torch.clamp(snr, max=gamma) / snr          # min(SNR, gamma) / SNR
    mse = ((eps - eps_hat) ** 2).mean(dim=(1, 2, 3))
    return (carpan * mse).mean()

torch.manual_seed(0)
B = 16
abar = torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64), 0)
ab = abar[torch.randint(0, 1000, (B,))]
a, s = ab.sqrt().view(B, 1, 1, 1), (1 - ab).sqrt().view(B, 1, 1, 1)
x0 = torch.rand(B, 1, 28, 28, dtype=torch.float64) * 2 - 1
eps = torch.randn_like(x0); eps_hat = eps + 0.1 * torch.randn_like(x0)
xt = a * x0 + s * eps
x0_hat = (xt - s * eps_hat) / a
snr = ab / (1 - ab)
k_x0 = (torch.clamp(snr, max=5.0) * ((x0 - x0_hat) ** 2).mean(dim=(1, 2, 3))).mean()
print(min_snr_eps_kaybi(eps, eps_hat, ab).item(), k_x0.item())   # iki sayı eşit
