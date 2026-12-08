"""Ders 0013 — EDM ve yüksek mertebe ODE çözücüleri.

Bölümler:
  1. Elle örnek: tek boyutlu Gauss verisi; ön koşullandırma, bir Euler ve bir Heun adımı, rho ızgarası.
  2. EDM ODE'si (makale (4)) ile Song ve ark. (13) ODE'sinin sayısal eşdeğerliği; VP ve VE akışlarının
     EDM akışına dönüşümü.
  3. Ön koşullandırma türetmesinin denetimi: c_skip, c_out, c_in, birim varyans, kayıp ağırlığı, log-normal sigma.
  4. DDIM = Euler (sigma uzayında) = DPM-Solver-1 özdeşliği.
  5. Yerel ve genel hata mertebesi (kapalı çözümlü Gauss ODE'si): Euler, Heun, DPM-Solver-2, DPM-Solver++(2S).
  6. Ana deney: analitik skorlu 2B Gauss karışımında NFE'ye göre örnek hatası (on örnekleyici/ızgara).
  7. rho taraması, stokastik "churn" (Algoritma 2).
  8. Diffusers zamanlayıcıları ile karşılaştırma (CPU; ağ yok).
  9. Şekiller ve sonuç dosyası.
Yalnız CPU (NumPy/SciPy); skor analitiktir, ağ yoktur, GPU kullanılmaz. Tohum sabit. Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0013_edm_cozuculer.py > asama-6/kod/cikti/0013_cikti.txt
Ders 0009'un doğrusal DDPM takvimi `0009_ddpm_unet.py`'den içe aktarılır.
"""
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
T0 = time.time()
np.set_printoptions(precision=6, suppress=True)

spec = importlib.util.spec_from_file_location("d9", KOK / "0009_ddpm_unet.py")
d9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d9)


def baslik(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)

# ---------------------------------------------------------------- 2B Gauss karışımı (Ders 0011 ile aynı veri)
MU = np.array([[-2.0, -2.0], [2.0, 2.0]])
W = np.array([0.3, 0.7])
S0 = 0.5
SIGMA_VERI = math.sqrt(float((W * (MU[:, 0] ** 2 + S0 ** 2)).sum() - (W * MU[:, 0]).sum() ** 2))  # 1,9
SMIN, SMAX, RHO = 0.002, 80.0, 7.0                      # EDM Tablo 1


def veri_ornek(n, r):
    k = r.choice(2, size=n, p=W)
    return MU[k] + S0 * r.standard_normal((n, 2))


def D(x, s):
    """İdeal gürültü giderici D(x; sigma) = E[y | y + sigma n = x] (makale (2)-(3)); p(x; sigma) karışımı."""
    v = S0 ** 2 + s ** 2
    lg = np.log(W)[None] - ((x[:, None, :] - MU[None]) ** 2).sum(-1) / (2 * v)
    lg -= lg.max(1, keepdims=True)
    r_ = np.exp(lg)
    r_ /= r_.sum(1, keepdims=True)
    c = S0 ** 2 / v
    return (r_[:, :, None] * (MU[None] + c * (x[:, None, :] - MU[None]))).sum(1)


def skor(x, s):
    """grad_x ln p(x; sigma) = (D - x) / sigma^2 (makale (3))."""
    return (D(x, s) - x) / s ** 2


def eps(x, s):
    """Gürültü tahmini: (x - D) / sigma; dx/dsigma = eps (EDM ODE'si, sigma(t) = t)."""
    return (x - D(x, s)) / s

# ---------------------------------------------------------------- ızgaralar
def karras(N, smin=SMIN, smax=SMAX, rho=RHO):
    """Makale (5): sigma_i = (smax^(1/rho) + i/(N-1) (smin^(1/rho) - smax^(1/rho)))^rho, i = 0..N-1."""
    i = np.arange(N)
    return (smax ** (1 / rho) + i / (N - 1) * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho


def lam_duzgun(N, smin=SMIN, smax=SMAX):
    """lambda = -ln sigma ekseninde düzgün (log-SNR düzgün)."""
    return np.exp(np.linspace(math.log(smax), math.log(smin), N))


BMIN, BMAX = 0.1, 20.0          # Song ve ark. VP-SDE (Ders 0011): beta(t) = 0,1 + 19,9 t


def Bint(t):
    return BMIN * t + 0.5 * (BMAX - BMIN) * t ** 2


def sig_vp(t):
    """EDM Tablo 1, VP: sigma(t) = sqrt(exp(B(t)) - 1)."""
    return np.sqrt(np.expm1(Bint(t)))


def t_vp(s):
    """sig_vp'nin tersi: B = ln(1 + s^2), 0,5 (BMAX-BMIN) t^2 + BMIN t - B = 0."""
    B = np.log1p(np.asarray(s, dtype=float) ** 2)
    a = 0.5 * (BMAX - BMIN)
    return (-BMIN + np.sqrt(BMIN ** 2 + 4 * a * B)) / (2 * a)


def t_duzgun(N, smin=SMIN, smax=SMAX):
    """VP zamanında düzgün: t_i doğrusal; sigma_i = sigma_vp(t_i)."""
    return sig_vp(np.linspace(float(t_vp(smax)), float(t_vp(smin)), N))

# ---------------------------------------------------------------- örnekleyiciler (sigma uzayı, x_hat = y + sigma n)
def son_adim(x, s_son):
    """sigma_N = 0'a tek adım: x = D(x; sigma_{N-1}) (Euler, makale Algoritma 1 satır 6)."""
    return D(x, s_son)


def euler(x, sg):
    """Euler: x_{i+1} = x_i + (s_{i+1} - s_i) eps_i. NFE = N. DDIM (eta = 0) ile aynıdır (bölüm 4)."""
    for i in range(len(sg) - 1):
        x = x + (sg[i + 1] - sg[i]) * eps(x, sg[i])
    return son_adim(x, sg[-1])


def heun(x, sg):
    """Heun (makale Algoritma 1, s(t) = 1, sigma(t) = t). NFE = 2N - 1."""
    for i in range(len(sg) - 1):
        h = sg[i + 1] - sg[i]
        d = eps(x, sg[i])
        xe = x + h * d
        x = x + h * 0.5 * (d + eps(xe, sg[i + 1]))
    return son_adim(x, sg[-1])


def dpm2(x, sg):
    """DPM-Solver-2 (makale Algoritma 1, r1 = 1/2) x_hat = x / alfa değişkeninde: ara nokta lambda'da ortada
    (sigma geometrik ortalama), güncelleme ara noktadaki eps ile. NFE = 2N - 1."""
    for i in range(len(sg) - 1):
        s_, t_ = sg[i], sg[i + 1]
        m = math.sqrt(s_ * t_)
        u = x + (m - s_) * eps(x, s_)
        x = x + (t_ - s_) * eps(u, m)
    return son_adim(x, sg[-1])


def dpmpp2s(x, sg):
    """DPM-Solver++(2S) (veri tahmini, r = 1/2): dx_hat/dlambda = D - x_hat, D ara noktada sabit. NFE = 2N - 1."""
    for i in range(len(sg) - 1):
        s_, t_ = sg[i], sg[i + 1]
        m = math.sqrt(s_ * t_)
        u = (m / s_) * x + (1 - m / s_) * D(x, s_)
        x = (t_ / s_) * x + (1 - t_ / s_) * D(u, m)
    return son_adim(x, sg[-1])


def euler_vp(x, sg):
    """Saf Euler: Song ve ark. (13) ODE'si VP koordinatında (x_vp = s(t) x_hat), t-düzgün ızgara. NFE = N.
    dx/dt = -beta/2 x - beta/2 grad ln p_t(x), grad ln p_t(x) = (1/s) skor(x/s; sigma)."""
    t = t_vp(sg)
    sc = np.exp(-0.5 * Bint(t))
    xv = sc[0] * x
    for i in range(len(sg) - 1):
        be = BMIN + t[i] * (BMAX - BMIN)
        g = skor(xv / sc[i], sg[i]) / sc[i]
        xv = xv + (t[i + 1] - t[i]) * (-0.5 * be * xv - 0.5 * be * g)
    return son_adim(xv / sc[-1], sg[-1])


def ornekle(ad, N, z, y0=0.0):
    """Yöntem adı ve ızgara adıyla örnekle. Başlangıç x_0 = sigma_0 z + y0 (y0: veriden örnek;
    böylece x_0 tam olarak p(x; sigma_0)'dan gelir)."""
    yon, izg = ad
    sg = {"karras": karras, "lam": lam_duzgun, "t": t_duzgun}[izg](N)
    x = sg[0] * z + y0
    f = {"euler": euler, "heun": heun, "dpm2": dpm2, "dpmpp2s": dpmpp2s, "euler_vp": euler_vp}[yon]
    return f(x, sg)


def nfe(yon, N):
    return N if yon in ("euler", "euler_vp") else 2 * N - 1


def N_den(yon, NFE):
    return NFE if yon in ("euler", "euler_vp") else (NFE + 1) // 2

# ---------------------------------------------------------------- uzaklık ölçüleri
def kesit_w1(a, b, yon):
    """Kesilmiş (sliced) Wasserstein-1: yönlere izdüşüm, sıralı örneklerin ortalama mutlak farkı."""
    pa = np.sort(a @ yon.T, axis=0)
    pb = np.sort(b @ yon.T, axis=0)
    return float(np.abs(pa - pb).mean())
