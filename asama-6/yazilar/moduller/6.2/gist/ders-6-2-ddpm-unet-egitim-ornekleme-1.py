"""Ders 0009 — DDPM için U-Net, eğitim ve örnekleme.

Bölümler:
  1. Elle örnekler: sinüs zaman gömmesi, GroupNorm + FiLM, bir eğitim adımı, bir örnekleme adımı,
     EMA, veri ölçekleme.
  2. Model: şekil denetimi, parametre sayısı, bellek tahmini.
  3. Eğitim (DDPM Algoritma 1) ve iki EMA (0,9999 ve 0,999); kontrol noktalarında FID.
  4. Son modeller: FID, t'ye göre kayıp, sınıf dağılımı.
  5. 1000 adımlı örnekleme (Algoritma 2): ızgara ve ilerleme şekli.
  6. Kayıt ve yeniden yükleme (Ders 0012 ve 0014 kullanır).

Çalıştırma (GPU kuralı, asama-6/kaynaklar/ortak.md):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0009_ddpm_unet.py

Ders 0012 modeli şöyle yükler:
  import importlib.util
  spec = importlib.util.spec_from_file_location("d9", "asama-6/kod/0009_ddpm_unet.py")
  d9 = importlib.util.module_from_spec(spec); spec.loader.exec_module(d9)
  model, kayit = d9.ddpm_yukle("cuda")        # EMA ağırlıkları, eval kipinde
  beta, alfa, abar = d9.takvim(kayit["T"])    # float64; indis 0 <-> t = 1
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
VERI = KOK.parent / "veri"
AGIRLIK = CIKTI / "0009_ddpm.pt"
SINIFLANDIRICI = CIKTI / "0001_mnist_siniflandirici.pt"


# ---------------------------------------------------------------- gürültü takvimi
def takvim(T=1000, beta_1=1e-4, beta_T=0.02):
    """DDPM §4 doğrusal takvimi. Dönen tensörlerde indis 0, t = 1 adımıdır."""
    beta = torch.linspace(beta_1, beta_T, T, dtype=torch.float64)
    alfa = 1.0 - beta
    abar = torch.cumprod(alfa, dim=0)
    return beta, alfa, abar


# ---------------------------------------------------------------- model
def zaman_gommesi(t, d):
    """Sinüs zaman gömmesi: [sin(w_i t)], [cos(w_i t)], w_i = 10000^(-2i/d), i = 0..d/2-1."""
    yarim = d // 2
    w = torch.exp(-math.log(10000.0) * 2.0 * torch.arange(yarim, device=t.device) / d)
    a = t.float()[:, None] * w[None, :]                    # B x d/2
    return torch.cat([a.sin(), a.cos()], dim=1)            # B x d


class ArtikBlok(nn.Module):
    """GN -> SiLU -> conv -> FiLM(t) -> SiLU -> dropout -> conv, artı kısa yol."""
    def __init__(self, c_gir, c_cik, d_zaman, grup=8, dropout=0.0):
        super().__init__()
        self.n1 = nn.GroupNorm(grup, c_gir)
        self.c1 = nn.Conv2d(c_gir, c_cik, 3, padding=1)
        self.zaman = nn.Linear(d_zaman, 2 * c_cik)         # [s, b]: ölçek ve kaydırma
        nn.init.zeros_(self.zaman.weight)                  # başta s = 0, b = 0
        nn.init.zeros_(self.zaman.bias)
        self.n2 = nn.GroupNorm(grup, c_cik)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv2d(c_cik, c_cik, 3, padding=1)
        self.kisa = nn.Conv2d(c_gir, c_cik, 1) if c_gir != c_cik else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.zaman(F.silu(e))[:, :, None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + s) + b                       # FiLM: GN(h)(1 + s) + b
        h = self.c2(self.drop(F.silu(h)))
        return h + self.kisa(x)


class DikkatBlok(nn.Module):
    """Uzamsal konumlar üzerinde çok başlı öz-dikkat; artık bağlantılı."""
    def __init__(self, c, bas=4, grup=8):
        super().__init__()
        self.n = nn.GroupNorm(grup, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.cik = nn.Conv2d(c, c, 1)
        self.bas = bas

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.bas, C // self.bas, H * W).unbind(1)
        q, k, v = (z.transpose(-1, -2) for z in (q, k, v))           # B x bas x HW x C/bas
        h = F.scaled_dot_product_attention(q, k, v)                  # softmax(QK^T/sqrt(d)) V
        h = h.transpose(-1, -2).reshape(B, C, H, W)
        return x + self.cik(h)


class UNet(nn.Module):
    """eps_theta(x_t, t). Girdi B x 1 x 28 x 28 ve t (B,), çıktı B x 1 x 28 x 28.
    Seviyeler 28 -> 14 -> 7; dikkat yalnız 7 x 7'de. sinif_sayisi verilirse (Ders 0014)
    etiket gömmesi zaman gömmesine eklenir; etiket = sinif_sayisi 'koşulsuz' demektir."""
    def __init__(self, kanallar=(64, 128, 256), d_sin=64, d_zaman=256, blok=2,
                 dikkat_seviye=(2,), dropout=0.0, sinif_sayisi=None):
        super().__init__()
        self.d_sin = d_sin
        self.zaman_mlp = nn.Sequential(nn.Linear(d_sin, d_zaman), nn.SiLU(), nn.Linear(d_zaman, d_zaman))
        self.etiket = nn.Embedding(sinif_sayisi + 1, d_zaman) if sinif_sayisi else None
        self.giris = nn.Conv2d(1, kanallar[0], 3, padding=1)
        self.asagi = nn.ModuleList()
        atlama_c = []
        c = kanallar[0]
        for i, ck in enumerate(kanallar):                  # kodlayıcı
            for _ in range(blok):
                self.asagi.append(nn.ModuleList([
                    ArtikBlok(c, ck, d_zaman, dropout=dropout),
                    DikkatBlok(ck) if i in dikkat_seviye else nn.Identity()]))
                c = ck
                atlama_c.append(c)
            if i < len(kanallar) - 1:
                self.asagi.append(nn.Conv2d(c, c, 3, stride=2, padding=1))   # yarıya indir
        self.orta = nn.ModuleList([ArtikBlok(c, c, d_zaman, dropout=dropout), DikkatBlok(c),
                                   ArtikBlok(c, c, d_zaman, dropout=dropout)])
        self.yukari = nn.ModuleList()
        for i, ck in reversed(list(enumerate(kanallar))):  # kod çözücü
            for _ in range(blok):
                self.yukari.append(nn.ModuleList([
                    ArtikBlok(c + atlama_c.pop(), ck, d_zaman, dropout=dropout),
                    DikkatBlok(ck) if i in dikkat_seviye else nn.Identity()]))
                c = ck
            if i > 0:
                self.yukari.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                                 nn.Conv2d(c, c, 3, padding=1)))
        self.cikis = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))
        nn.init.zeros_(self.cikis[-1].weight)              # başta eps_theta = 0
        nn.init.zeros_(self.cikis[-1].bias)

    def forward(self, x, t, y=None):
        e = self.zaman_mlp(zaman_gommesi(t, self.d_sin))
        if self.etiket is not None and y is not None:
            e = e + self.etiket(y)
        h = self.giris(x)
        atlamalar = []
        for m in self.asagi:
            if isinstance(m, nn.ModuleList):
                h = m[1](m[0](h, e))
                atlamalar.append(h)
            else:
                h = m(h)
        h = self.orta[2](self.orta[1](self.orta[0](h, e)), e)
        for m in self.yukari:
            if isinstance(m, nn.ModuleList):
                h = m[1](m[0](torch.cat([h, atlamalar.pop()], dim=1), e))
            else:
                h = m(h)
        return self.cikis(h)


@torch.no_grad()
def ema_guncelle(ema, model, gamma):
    """theta_ema <- gamma * theta_ema + (1 - gamma) * theta."""
    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1.0 - gamma)
