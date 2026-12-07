"""Ders 0011 — SDE bakışı ve olasılık akışı ODE'si.

Bölümler:
  1. DDPM zincirinin N -> sonsuz limiti: karşılık gelen VP-SDE geçiş çekirdeği (Ders 0009 takvimi).
  2. İleri SDE'ler: Euler-Maruyama momentleri (özyineleme + Monte Carlo); VE ve VP varyansı.
  3. Fokker-Planck denklemi, ters-zaman SDE'sinin ve olasılık akışı ODE'sinin sayısal denetimi.
  4. Analitik skorlu 2B Gauss karışımı; sürekli zamanlı kayıp ve ağırlık lambda(t).
  5. Elle örnek sayıları (1B Gauss verisi).
  6. Örnekleme: ters VP-SDE (Euler-Maruyama), olasılık akışı ODE'si (Euler, Heun, RK45); adım sayısı taraması.
  7. Ara zamanlarda marjinal histogramların q_t ile karşılaştırılması.
  8. Tahmin-düzelt (predictor-corrector) örnekleyici.
  9. ODE ile tam olabilirlik (anlık değişken değişimi) ve Hutchinson iz kestirimi.
Yalnız CPU (NumPy/SciPy); skor analitiktir, ağ yoktur. Tohum sabit. Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0011_sde_olasilik_akisi.py > asama-6/kod/cikti/0011_cikti.txt
"""
import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.stats import norm, wasserstein_distance

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
T0 = time.time()
np.set_printoptions(precision=6, suppress=True)

# Ders 0009'daki doğrusal DDPM takvimi (beta_1 = 1e-4, beta_T = 0,02, T = 1000)
spec = importlib.util.spec_from_file_location("d9", KOK / "0009_ddpm_unet.py")
d9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d9)


def baslik(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)


# ---------------------------------------------------------------- VP-SDE (makale (11), (32), (33))
BMIN, BMAX = 0.1, 20.0          # beta(t) = BMIN + t (BMAX - BMIN); makale Ek C
EPS = 1e-3                      # örnekleme son zamanı (makale Ek C)


def beta(t):
    return BMIN + t * (BMAX - BMIN)


def Bint(t):
    """B(t) = integral_0^t beta(s) ds."""
    return BMIN * t + 0.5 * (BMAX - BMIN) * t ** 2


def m_(t):
    """Ortalama çarpanı exp(-B/2) = sqrt(abar)."""
    return np.exp(-0.5 * Bint(t))


def v_(t):
    """Çekirdek varyansı 1 - exp(-B)."""
    return -np.expm1(-Bint(t))


# ---------------------------------------------------------------- 2B Gauss karışımı verisi
MU = np.array([[-2.0, -2.0], [2.0, 2.0]])
W = np.array([0.3, 0.7])
S0 = 0.5                                  # bileşen standart sapması (veri)


def veri_ornek(n, r):
    k = r.choice(2, size=n, p=W)
    return MU[k] + S0 * r.standard_normal((n, 2))


def q_ornek(n, t, r):
    """Tam q_t örneği: x_t = m(t) x_0 + sqrt(v(t)) z (makale (29), VP)."""
    return m_(t) * veri_ornek(n, r) + math.sqrt(v_(t)) * r.standard_normal((n, 2))


def _bilesen(x, t):
    """Bileşen ağırlıkları (n, 2) ve q_t bileşen varyansı s2: m^2 S0^2 + v."""
    mt = m_(t)
    s2 = mt ** 2 * S0 ** 2 + v_(t)
    d2 = ((x[:, None, :] - mt * MU[None]) ** 2).sum(-1)
    lg = np.log(W)[None] - d2 / (2 * s2)
    lg -= lg.max(1, keepdims=True)
    r_ = np.exp(lg)
    r_ /= r_.sum(1, keepdims=True)
    return r_, s2, mt


def skor(x, t):
    """Analitik skor grad ln q_t(x), q_t = sum_k w_k N(m mu_k, (m^2 S0^2 + v) I)."""
    r_, s2, mt = _bilesen(x, t)
    return -(r_[:, :, None] * (x[:, None, :] - mt * MU[None])).sum(1) / s2


def ln_q(x, t):
    mt = m_(t)
    s2 = mt ** 2 * S0 ** 2 + v_(t)
    d2 = ((x[:, None, :] - mt * MU[None]) ** 2).sum(-1)
    lg = np.log(W)[None] - d2 / (2 * s2) - math.log(2 * math.pi * s2)
    mx = lg.max(1)
    return mx + np.log(np.exp(lg - mx[:, None]).sum(1))


def q_pdf(x, t):
    return np.exp(ln_q(x, t))


def marj_pdf(a, t):
    """q_t'nin birinci koordinat marjinali (1B Gauss karışımı)."""
    mt = m_(t)
    sd = math.sqrt(mt ** 2 * S0 ** 2 + v_(t))
    return sum(W[k] * norm.pdf(a, mt * MU[k, 0], sd) for k in range(2))


def ln_p_T_normal(x):
    return -0.5 * (x ** 2).sum(1) - math.log(2 * math.pi)


def olcut(x, ref, r):
    """Mod payı (x1 + x2 > 0), baskın mod içi std (merkeze göre), dilimli W1 (64 yön)."""
    pay = float(np.mean(x.sum(1) > 0))
    ust = x[x.sum(1) > 0]
    std = float(np.sqrt(((ust - ust.mean(0)) ** 2).mean())) if len(ust) > 1 else float("nan")
    w1 = 0.0
    for _ in range(64):
        u = r.standard_normal(2)
        u /= np.linalg.norm(u)
        w1 += wasserstein_distance(x @ u, ref @ u)
    return pay, std, w1 / 64
