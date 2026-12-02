import torch
import torch.nn as nn

D = 64
ln = nn.LayerNorm(D)                 # eps=1e-5, gamma ve beta eleman başına
rms = nn.RMSNorm(D)                  # yeni PyTorch sürümlerinde var; yoksa aşağıdaki sınıfı kullan
gn = nn.GroupNorm(num_groups=8, num_channels=64)    # C, G'ye bölünmeli
inorm = nn.InstanceNorm2d(64, affine=True)

class RMSNormEl(nn.Module):          # elle yazılmış RMSNorm
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.g = nn.Parameter(torch.ones(d))        # yalnız gamma, beta yok
    def forward(self, x):
        r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)   # 1/RMS
        return self.g * x * r

# Pre-norm blok: x + F(LN(x))
class OnNormBlok(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.f = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        return x + self.f(self.norm(x))
