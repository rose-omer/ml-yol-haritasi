"""Ders 0003 — Yeniden parametreleme ve VAE eğitimi.

Bölümler:
  1. Elle örnekler: iki kestirici (2 örnek), KL kapalı biçimi, Bernoulli ve Gauss olabilirliği,
     VQ düz geçirgen gradyanı.
  2. 1B oyuncak: iki kestiricinin varyansı, kapalı biçimle karşılaştırma, sabit kaydırmanın etkisi.
  3. MNIST'te evrişimli VAE: gizil boyut 2 ve 16 (beta = 1).
  4. Eğitilmiş VAE'de iki gradyan kestiricisinin varyansı.
  5. Beta taraması ve KL ısınması (gizil 16): yeniden kurma, KL, etkin boyut.
  6. Gizil uzayda doğrusal ara değerleme; şekiller; ağırlıkların kaydı (Ders 0018 kullanır).

Çalıştırma (GPU kuralı, asama-6/kaynaklar/ortak.md):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0003_vae_egitim.py

Ders 0018 modeli şöyle yükler:
  import importlib.util
  spec = importlib.util.spec_from_file_location("v3", "asama-6/kod/0003_vae_egitim.py")
  v3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v3)
  model = v3.vae_yukle(gizil=16)          # eval kipinde, CPU
"""
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
VERI = KOK.parent / "veri"
AGIRLIK = CIKTI / "0003_vae.pt"


# ---------------------------------------------------------------- model
class VAE(nn.Module):
    """Evrişimli VAE. Kodlayıcı (mu, ln sigma^2) verir; kod çözücü Bernoulli logit'i verir."""

    def __init__(self, gizil=16):
        super().__init__()
        self.gizil = gizil
        self.kodlayici = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(),     # 28 -> 14
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),    # 14 -> 7
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256), nn.ReLU(),
            nn.Linear(256, 2 * gizil),                # [mu | ln sigma^2]
        )
        self.kod_cozucu = nn.Sequential(
            nn.Linear(gizil, 256), nn.ReLU(),
            nn.Linear(256, 64 * 7 * 7), nn.ReLU(),
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),   # 7 -> 14
            nn.ConvTranspose2d(32, 1, 4, 2, 1),               # 14 -> 28, logit
        )

    def kodla(self, x):
        mu, ln_var = self.kodlayici(x).chunk(2, dim=1)
        return mu, ln_var

    def coz(self, z):
        return self.kod_cozucu(z)                     # logit; olasılık = sigmoid(logit)

    def forward(self, x):
        mu, ln_var = self.kodla(x)
        eps = torch.randn_like(mu)                    # gürültü ağın dışında
        z = mu + torch.exp(0.5 * ln_var) * eps        # yeniden parametreleme
        return self.coz(z), mu, ln_var


def kl_kosegen(mu, ln_var):
    """KL(N(mu, diag sigma^2) || N(0, I)), boyut başına. Toplam için .sum(1)."""
    return 0.5 * (mu ** 2 + ln_var.exp() - 1.0 - ln_var)


def kayip(model, x, beta=1.0):
    """Tek örnekli Monte Carlo negatif ELBO (beta ağırlıklı). Görüntü başına ortalama."""
    logit, mu, ln_var = model(x)
    yk = F.binary_cross_entropy_with_logits(logit, x, reduction="none").sum((1, 2, 3))
    kl = kl_kosegen(mu, ln_var).sum(1)
    return (yk + beta * kl).mean(), yk.mean(), kl.mean()


def vae_yukle(gizil=16, cihaz="cpu"):
    """Ders 0018 için: kaydedilmiş VAE'yi eval kipinde döndürür."""
    kayit = torch.load(AGIRLIK, map_location=cihaz, weights_only=True)
    model = VAE(gizil).to(cihaz)
    model.load_state_dict(kayit[f"gizil_{gizil}"])
    return model.eval()
