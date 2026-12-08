"""Aşama 5, Ders 0001 — Evrişim işlemi: dolgu, adım, genişletme.

Bölümler:
  1. Elle örnek: 5x5 girdi, 3x3 çekirdek, p=1, s=2 (her pencere ve her toplam)
  2. Çapraz korelasyon ile matematiksel evrişim farkı (SciPy ile)
  3. Döngülü evrişim ve im2col evrişimi; F.conv2d ile 72 (k, p, s, d) bileşiminde karşılaştırma
  4. Dolgu kipleri: zeros, reflect, replicate, circular; padding='same' ve 'valid'
  5. 1x1 evrişim ile doğrusal katmanın eşdeğerliği
  6. Parametre ve MAC sayısı (formül, nn.Conv2d, FlopCounterMode); tam bağlı katmanla karşılaştırma
  7. Evrişimi seyrek tam bağlı matris olarak kurmak (ağırlık paylaşımı)
  8. im2col bellek maliyeti ve süre
Yalnız CPU, yarım dakikadan kısa (çoğu Python döngüsü). Tohum sabit.
"""
from pathlib import Path
import time
import warnings

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import convolve2d, correlate2d
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
torch.manual_seed(0)
torch.set_num_threads(4)
warnings.filterwarnings("ignore", message="Using padding='same' with even kernel")  # Bölüm 4'te bilerek çift k
np.set_printoptions(precision=4, suppress=True, linewidth=110)

# PyTorch padding_mode adı -> np.pad kip adı
NP_KIP = {"zeros": "constant", "reflect": "reflect", "replicate": "edge", "circular": "wrap"}


def cikis_boyu(H, k, p, s, d):
    """Çıkış boyu: floor((H + 2p - d(k-1) - 1) / s) + 1  (PyTorch Conv2d belgesi; D2L denk. 6.16)."""
    return (H + 2 * p - d * (k - 1) - 1) // s + 1


def dolgula(x, p, kip="zeros"):
    """x: (N, C, H, W). Yalnız son iki eksene her yandan p dolgu ekler."""
    if p == 0:
        return x
    return np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode=NP_KIP[kip])


def conv2d_dongu(x, w, b, s=1, p=0, d=1, kip="zeros"):
    """Döngülü evrişim (çapraz korelasyon).
    x: (N, C_in, H, W), w: (C_out, C_in, k, k), b: (C_out,). Döndürür (N, C_out, H_out, W_out)."""
    N, C_in, H, W = x.shape
    C_out, _, k, _ = w.shape
    H_out, W_out = cikis_boyu(H, k, p, s, d), cikis_boyu(W, k, p, s, d)
    xp = dolgula(x, p, kip)
    y = np.zeros((N, C_out, H_out, W_out), dtype=x.dtype)
    for n in range(N):
        for o in range(C_out):
            for i in range(H_out):
                for j in range(W_out):
                    # pencere: satır i*s, i*s+d, ..., i*s+d(k-1); sütun aynı biçimde
                    pencere = xp[n, :, i * s: i * s + d * (k - 1) + 1: d,
                                       j * s: j * s + d * (k - 1) + 1: d]   # (C_in, k, k)
                    y[n, o, i, j] = np.sum(pencere * w[o]) + b[o]
    return y


def im2col(x, k, s=1, p=0, d=1, kip="zeros"):
    """x: (N, C, H, W) -> sütun matrisi (N, C*k*k, H_out*W_out).
    Satır sırası (c, u, v): ağırlığın w.reshape(C_out, -1) sırasıyla aynı."""
    N, C, H, W = x.shape
    H_out, W_out = cikis_boyu(H, k, p, s, d), cikis_boyu(W, k, p, s, d)
    xp = dolgula(x, p, kip)
    cols = np.empty((N, C, k, k, H_out, W_out), dtype=x.dtype)
    for u in range(k):
        for v in range(k):
            # (u, v) çekirdek konumunun bütün çıkış konumlarında gördüğü pikseller
            cols[:, :, u, v] = xp[:, :, u * d: u * d + s * (H_out - 1) + 1: s,
                                        v * d: v * d + s * (W_out - 1) + 1: s]
    return cols.reshape(N, C * k * k, H_out * W_out), H_out, W_out


def conv2d_im2col(x, w, b, s=1, p=0, d=1, kip="zeros"):
    """im2col + tek matris çarpımı: Y = W_mat @ cols + b."""
    C_out, _, k, _ = w.shape
    cols, H_out, W_out = im2col(x, k, s, p, d, kip)
    y = w.reshape(C_out, -1) @ cols + b[:, None]          # (N, C_out, H_out*W_out); @ batch üzerinde yayınlanır
    return y.reshape(x.shape[0], C_out, H_out, W_out)


def torch_conv(x, w, b, s, p, d):
    return F.conv2d(torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(b),
                    stride=s, padding=p, dilation=d).numpy()
