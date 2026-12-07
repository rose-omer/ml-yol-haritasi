"""Ders 0006 — Nicemleme: ölçek ve sıfır noktası.

Bölümler:
  1. Elle örnek: 4 elemanlı vektör, asimetrik ve simetrik INT8, gidiş-dönüş
  2. Gerçel sıfırın tam temsili: tamsayı z ile kesirli z, ReLU ve dolgu
  3. Yuvarlama ve kırpma hatasının ayrıştırılması (Gauss veri, simetrik INT8)
  4. Nicemleme hatasının varyansı s^2/12: varsayım tutunca ve tutmayınca
  5. [-127, 127] ile [-128, 127]: hata ve int16 ara toplamda taşma
  6. Tensör başına ve kanal başına ağırlık nicemleme (ResNet-50 ağırlıkları)
  7. Tamamen tamsayı matris çarpımı (Jacob ve diğ. (4), (7), (11)) ve float ile karşılaştırma
  8. M çarpanının sabit noktalı gösterimi ve yuvarlamalı kaydırma
  9. GPU: INT8 tensör çekirdeği (torch._int_mm) ve bellek trafiği ölçümü

Çalıştırma: 1-8. bölüm yalnız CPU kullanır; 9. bölüm GPU kullanır (GPU kuralı):
  python asama-8/kod/0006_nicemleme.py --kisim cpu
  python araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0006_nicemleme.py --kisim gpu
"""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
RN50 = KOK.parents[1] / "asama-5" / "agirlik" / "torch" / "hub" / "checkpoints" / "resnet50-0676ba61.pth"
INT32_MIN, INT32_MAX = -(2 ** 31), 2 ** 31 - 1


# ------------------------------------------------------------------ temel işlemler
def asimetrik_parametre(rmin, rmax, qmin=-128, qmax=127):
    """Ölçek s ve tamsayı sıfır noktası z. Aralık önce sıfırı kapsayacak biçimde genişler."""
    rmin, rmax = min(float(rmin), 0.0), max(float(rmax), 0.0)
    s = (rmax - rmin) / (qmax - qmin)
    z = int(np.clip(np.round(qmin - rmin / s), qmin, qmax))
    return s, z


def simetrik_parametre(amax, qmax=127):
    """Simetrik: z = 0, s = max|r| / qmax."""
    return float(amax) / qmax, 0


def nicemle(r, s, z, qmin, qmax):
    """q = clip(round(r/s) + z, qmin, qmax). s ve z yayınlanabilir (kanal başına)."""
    q = np.round(np.asarray(r, dtype=np.float64) / s) + z
    return np.clip(q, qmin, qmax).astype(np.int64)


def geri_nicemle(q, s, z):
    """r_hat = s (q - z)."""
    return s * (np.asarray(q, dtype=np.float64) - z)


def sqnr_db(x, x_hat):
    return 10.0 * math.log10(np.sum(x ** 2) / np.sum((x - x_hat) ** 2))


def kanal_basina_simetrik(W, qmax=127):
    """Çıkış kanalı (eksen 0) başına simetrik ölçek. Sıfır kanalı s=1 alır (0/0'dan kaçın)."""
    W2 = W.reshape(W.shape[0], -1)
    amax = np.abs(W2).max(axis=1)
    s = np.where(amax > 0, amax / qmax, 1.0)
    q = nicemle(W2, s[:, None], 0, -qmax, qmax)
    return geri_nicemle(q, s[:, None], 0).reshape(W.shape), s


def tensor_basina_simetrik(W, qmax=127):
    s, _ = simetrik_parametre(np.abs(W).max(), qmax)
    return geri_nicemle(nicemle(W, s, 0, -qmax, qmax), s, 0), s


# ------------------------------------------------------- gemmlowp tarzı sabit nokta
def carpani_ayir(M):
    """M = 2^-n * M0, M0 in [0.5, 1); M0 int32 olarak round(2^31 M0)."""
    assert 0.0 < M < 1.0
    m, e = math.frexp(M)              # M = m * 2^e, m in [0.5, 1)
    n = -e
    M0_int = int(round(m * 2 ** 31))
    if M0_int == 2 ** 31:             # m 1'e çok yakınsa yuvarlama taşar
        M0_int //= 2
        n -= 1
    return M0_int, n


def doyuran_yuvarlayan_ikili_yuksek_carpim(a, b):
    """SaturatingRoundingDoublingHighMul: round(a*b / 2^31), sıfırdan uzağa yuvarlar."""
    a = np.asarray(a, dtype=np.int64)
    ab = a * np.int64(b)
    nudge = np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    t = ab + nudge
    sonuc = np.where(t >= 0, t // (1 << 31), -((-t) // (1 << 31)))   # sıfıra doğru kesme (C bölmesi)
    tasma = (a == INT32_MIN) & (b == INT32_MIN)
    return np.where(tasma, INT32_MAX, sonuc).astype(np.int64)


def yuvarlayan_kaydirma(x, us):
    """RoundingDivideByPOT: round(x / 2^us), eşitlikte sıfırdan uzağa."""
    x = np.asarray(x, dtype=np.int64)
    maske = (1 << us) - 1
    kalan = x & maske
    esik = (maske >> 1) + (x < 0)
    return (x >> us) + (kalan > esik)


def yeniden_nicemle(acc, M0_int, n, z3, qmin, qmax):
    y = yuvarlayan_kaydirma(doyuran_yuvarlayan_ikili_yuksek_carpim(acc, M0_int), n)
    return np.clip(y + z3, qmin, qmax)
