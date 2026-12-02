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


# ======================================================================
baslik("1. Elle örnek: tek boyutlu Gauss verisi y ~ N(0, 0,5^2), sigma_data = 0,5")
sd = 0.5
sg_ = 2.0
cskip = sd ** 2 / (sg_ ** 2 + sd ** 2)
cout = sg_ * sd / math.sqrt(sg_ ** 2 + sd ** 2)
cin = 1 / math.sqrt(sg_ ** 2 + sd ** 2)
cnoise = 0.25 * math.log(sg_)
lam = (sg_ ** 2 + sd ** 2) / (sg_ * sd) ** 2
print(f"sigma = {sg_}: c_skip = {cskip:.6f}, c_out = {cout:.6f}, c_in = {cin:.6f}, c_noise = {cnoise:.6f}")
print(f"lambda(sigma) = {lam:.6f}; lambda * c_out^2 = {lam * cout ** 2:.6f}")
print(f"c_skip^2 sigma^2 + (1 - c_skip)^2 sigma_data^2 = {cskip ** 2 * sg_ ** 2 + (1 - cskip) ** 2 * sd ** 2:.6f}; c_out^2 = {cout ** 2:.6f}")
r = np.random.default_rng(0)
yv = sd * r.standard_normal(2_000_000)
nv = sg_ * r.standard_normal(2_000_000)
xin = cin * (yv + nv)
ftg = (yv - cskip * (yv + nv)) / cout
print(f"Monte Carlo (2e6): Var[c_in (y+n)] = {xin.var():.4f}; Var[F_hedef] = {ftg.var():.4f}")


def D1(x, s):                       # 1B ideal gürültü giderici: N(0, sd^2) verisi için
    return sd ** 2 / (sd ** 2 + s ** 2) * x


def x_tam(x_a, s_a, s_b):           # kapalı çözüm: x ~ sqrt(sd^2 + sigma^2)
    return x_a * math.sqrt(sd ** 2 + s_b ** 2) / math.sqrt(sd ** 2 + s_a ** 2)


xa, sa, sb = 1.5, 2.0, 1.0
Da = D1(xa, sa)
da = (xa - Da) / sa
x_eu = xa + (sb - sa) * da
x_e = x_tam(xa, sa, sb)
Db = D1(x_eu, sb)
db = (x_eu - Db) / sb
x_he = xa + (sb - sa) * 0.5 * (da + db)
print(f"x_a = {xa}, sigma: {sa} -> {sb}")
print(f"D(x_a; {sa}) = {Da:.6f}; d_a = (x_a - D)/sigma = {da:.6f}")
print(f"Euler: x = {x_eu:.6f}")
print(f"D(x_euler; {sb}) = {Db:.6f}; d' = {db:.6f}")
print(f"Heun:  x = {x_he:.6f}")
print(f"tam:   x = {x_e:.6f}; Euler hatası {x_eu - x_e:+.6f}; Heun hatası {x_he - x_e:+.6f}")
ms = math.sqrt(sa * sb)
u_ = xa + (ms - sa) * (xa - D1(xa, sa)) / sa
x_d2 = xa + (sb - sa) * (u_ - D1(u_, ms)) / ms
print(f"DPM-Solver-2: sigma_ara = {ms:.6f}, u = {u_:.6f}, D(u; sigma_ara) = {D1(u_, ms):.6f}, eps(u) = {(u_ - D1(u_, ms)) / ms:.6f}")
print(f"              x = {x_d2:.6f}, hata {x_d2 - x_e:+.6f}")
u2 = (ms / sa) * xa + (1 - ms / sa) * D1(xa, sa)
x_pp = (sb / sa) * xa + (1 - sb / sa) * D1(u2, ms)
print(f"DPM-Solver++(2S): u = {u2:.6f}, D(u; sigma_ara) = {D1(u2, ms):.6f}, oran sigma_son/sigma = {sb / sa:.4f}")
print(f"              x = {x_pp:.6f}, hata {x_pp - x_e:+.6f}")
sgr = karras(6)
print("rho = 7 ızgarası, N = 6 (sigma_max = 80, sigma_min = 0,002):", np.array2string(sgr, precision=6, suppress_small=True))
print("   (son nokta sigma_N = 0 eklenir) adım oranları sigma_{i+1}/sigma_i:", np.round(sgr[1:] / sgr[:-1], 4))
print("   adım uzunlukları sigma_i - sigma_{i+1}:", np.round(sgr[:-1] - sgr[1:], 4))
lg = lam_duzgun(6)
print("lambda-düzgün ızgara N = 6:", np.array2string(lg, precision=6, suppress_small=True))
tg = t_duzgun(6)
print("t-düzgün (VP) ızgara N = 6:", np.array2string(tg, precision=6, suppress_small=True))

# ======================================================================
baslik("2. EDM ODE'si ile Song ve ark. (13): sayısal eşdeğerlik")
r = np.random.default_rng(1)
xs = 3.0 * r.standard_normal((2000, 2))
tt = 0.37
sc_ = math.exp(-0.5 * Bint(tt))
sg_t = float(sig_vp(tt))
be = BMIN + tt * (BMAX - BMIN)
xvp = sc_ * xs
song = -0.5 * be * xvp - 0.5 * be * (skor(xvp / sc_, sg_t) / sc_)          # f x - (1/2) g^2 grad ln p_t
# Algoritma 1 satır 4: d = (sigma'/sigma + s'/s) x - (sigma' s / sigma) D(x/s; sigma)
sdot_s = -0.5 * be                                    # s'/s
sigdot = 0.5 * math.exp(Bint(tt)) * be / sg_t           # sigma'(t) = d/dt sqrt(e^B - 1)
edm4 = (sigdot / sg_t + sdot_s) * xvp - (sigdot * sc_ / sg_t) * D(xvp / sc_, sg_t)
print(f"t = {tt}: s = {sc_:.6f}, sigma = {sg_t:.6f}, beta = {be:.4f}")
print(f"max |Song (13) - EDM Algoritma 1 satır 4| = {np.abs(song - edm4).max():.3e} (bileşen ölçeği {np.abs(song).max():.2f})")
print(f"g^2/2 = s^2 sigma' sigma kontrolü: {0.5 * be:.6f} vs {sc_ ** 2 * sigdot * sg_t:.6f}")

# akış eşdeğerliği: VP akışı (t'de) ile EDM akışı (sigma'da), ince çözüm
r = np.random.default_rng(2)
n_ak = 300
z = r.standard_normal((n_ak, 2))
t_a, t_b = float(t_vp(SMAX)), float(t_vp(SMIN))
x0h = SMAX * z


def f_edm(s, y):
    x = y.reshape(-1, 2)
    return eps(x, s).ravel()


sol_e = solve_ivp(f_edm, (SMAX, SMIN), x0h.ravel(), method="DOP853", rtol=1e-10, atol=1e-10)
x_edm_son = sol_e.y[:, -1].reshape(-1, 2)


def f_vp(t, y):
    x = y.reshape(-1, 2)
    s_t = math.exp(-0.5 * Bint(t))
    sg_ = float(sig_vp(t))
    b = BMIN + t * (BMAX - BMIN)
    return (-0.5 * b * x - 0.5 * b * skor(x / s_t, sg_) / s_t).ravel()


sol_v = solve_ivp(f_vp, (t_a, t_b), (math.exp(-0.5 * Bint(t_a)) * x0h).ravel(), method="DOP853", rtol=1e-10, atol=1e-10)
x_vp_son = sol_v.y[:, -1].reshape(-1, 2) / math.exp(-0.5 * Bint(t_b))
print(f"VP akışı t: {t_a:.4f} -> {t_b:.6f}; EDM akışı sigma: {SMAX} -> {SMIN}")
print(f"max |x_VP(t_min)/s - x_EDM(sigma_min)| = {np.abs(x_vp_son - x_edm_son).max():.3e}  (NFE: {sol_v.nfev} ve {sol_e.nfev})")


def f_ve(t, y):                     # VE: sigma(t) = sqrt(t), s = 1; dx/dt = -(1/2) grad ln p(x; sqrt t)
    x = y.reshape(-1, 2)
    return (-0.5 * skor(x, math.sqrt(t))).ravel()


sol_ve = solve_ivp(f_ve, (SMAX ** 2, SMIN ** 2), x0h.ravel(), method="DOP853", rtol=1e-10, atol=1e-10)
x_ve_son = sol_ve.y[:, -1].reshape(-1, 2)
print(f"VE akışı t = sigma^2: {SMAX ** 2:.0f} -> {SMIN ** 2:.6f}; max |x_VE - x_EDM| = {np.abs(x_ve_son - x_edm_son).max():.3e}")
print(f"çözüm D(x_EDM; sigma_min) ile veri ortalaması: |D - x| max = {np.abs(D(x_edm_son, SMIN) - x_edm_son).max():.3e}")
# DDPM ile bağ: abar_t -> sigma
beta_d, alfa_d, abar_d = d9.takvim(1000)
sig_ddpm = np.sqrt((1 - abar_d.numpy()) / abar_d.numpy())
print(f"DDPM (Ders 0009) takvimi: sigma_j = sqrt((1 - abar_j)/abar_j): j = 1: {sig_ddpm[0]:.6f}, j = 500: {sig_ddpm[499]:.6f}, j = 1000: {sig_ddpm[999]:.4f}")
print(f"   s_j = sqrt(abar_j) = 1/sqrt(1 + sigma_j^2): j = 1000: {math.sqrt(abar_d[999].item()):.6f} vs {1 / math.sqrt(1 + sig_ddpm[999] ** 2):.6f}")

# ======================================================================
baslik("3. Ön koşullandırma ve eğitim kaybı (bölüm 5)")
print(f"karışımın sigma_data'sı (bileşen başına std): {SIGMA_VERI:.4f}")
sig_liste = np.array([0.002, 0.02, 0.2, 1.0, 1.9, 5.0, 20.0, 80.0])
cs = SIGMA_VERI ** 2 / (sig_liste ** 2 + SIGMA_VERI ** 2)
co = sig_liste * SIGMA_VERI / np.sqrt(sig_liste ** 2 + SIGMA_VERI ** 2)
ci = 1 / np.sqrt(sig_liste ** 2 + SIGMA_VERI ** 2)
lam_s = (sig_liste ** 2 + SIGMA_VERI ** 2) / (sig_liste * SIGMA_VERI) ** 2
print("sigma        c_skip     c_out      c_in       c_noise    lambda     lambda*c_out^2")
for k, s in enumerate(sig_liste):
    print(f"{s:<12g} {cs[k]:<10.6f} {co[k]:<10.6f} {ci[k]:<10.6f} {0.25 * math.log(s):<10.6f} {lam_s[k]:<10.4g} {lam_s[k] * co[k] ** 2:.6f}")
# c_skip'in cout^2'yi en küçüklediği (makale (124)-(131)): ızgara taraması
cgrid = np.linspace(0, 1, 100001)
for s in (0.2, 1.9, 20.0):
    c2 = (1 - cgrid) ** 2 * SIGMA_VERI ** 2 + cgrid ** 2 * s ** 2
    print(f"sigma = {s}: argmin c_out^2 üzerinde c_skip = {cgrid[c2.argmin()]:.5f}; formül {SIGMA_VERI ** 2 / (s ** 2 + SIGMA_VERI ** 2):.5f}")
r = np.random.default_rng(3)
y = veri_ornek(400_000, r)
y = y - y.mean(0)                    # Var tanımı: ortalama çıkarılır
for s in (0.2, 1.9, 20.0):
    n_ = s * r.standard_normal(y.shape)
    c_s = SIGMA_VERI ** 2 / (s ** 2 + SIGMA_VERI ** 2)
    c_o = s * SIGMA_VERI / math.sqrt(s ** 2 + SIGMA_VERI ** 2)
    c_i = 1 / math.sqrt(s ** 2 + SIGMA_VERI ** 2)
    ft = (y[:, 0] - c_s * (y[:, 0] + n_[:, 0])) / c_o
    print(f"sigma = {s}: Var[c_in x] = {(c_i * (y[:, 0] + n_[:, 0])).var():.4f}; Var[F_hedef] = {ft.var():.4f}")
# log-normal p_train (Pmean = -1,2; Pstd = 1,2)
r = np.random.default_rng(4)
ln_s = -1.2 + 1.2 * r.standard_normal(1_000_000)
sg_tr = np.exp(ln_s)
print(f"p_train: medyan sigma = {np.median(sg_tr):.4f} (exp(-1,2) = {math.exp(-1.2):.4f}); P(0,05 < sigma < 5) = {((sg_tr > 0.05) & (sg_tr < 5)).mean():.4f}")
print(f"         P(sigma < 0,002) = {(sg_tr < 0.002).mean():.5f}; P(sigma > 80) = {(sg_tr > 80).mean():.6f}")
# ideal gürültü gidericinin normalleştirilmiş kaybı lambda(sigma) E||D(y+n) - y||^2 / d
print("ideal D için lambda(sigma) E||D(y+n;sigma) - y||^2 / 2 (sigma_data ile):")
r = np.random.default_rng(5)
y = veri_ornek(40_000, r)
kayip_ideal = []
for s in sig_liste:
    n_ = s * r.standard_normal(y.shape)
    e2 = ((D(y + n_, s) - y) ** 2).sum(1).mean() / 2
    l_ = (s ** 2 + SIGMA_VERI ** 2) / (s * SIGMA_VERI) ** 2
    kayip_ideal.append((float(s), float(e2), float(l_ * e2)))
    print(f"  sigma = {s:<8g} E||D - y||^2/2 = {e2:.6f}   lambda * (...) = {l_ * e2:.6f}")

# ======================================================================
baslik("4. DDIM = Euler (sigma uzayı) = DPM-Solver-1")
r = np.random.default_rng(6)
zz = r.standard_normal((5000, 2))
N4 = 12
sg4 = karras(N4)
x_e = sg4[0] * zz
x_ddim = sg4[0] * zz
x_dpm1 = sg4[0] * zz
for i in range(N4 - 1):
    s_, t_ = sg4[i], sg4[i + 1]
    x_e = x_e + (t_ - s_) * eps(x_e, s_)
    # DDIM (eta = 0), Ders 0012 (12): x_vp = alfa x_hat, alfa^2 = 1/(1+sigma^2) = abar
    a_s, a_t = 1 / math.sqrt(1 + s_ ** 2), 1 / math.sqrt(1 + t_ ** 2)
    xv = a_s * x_ddim
    x0t = D(xv / a_s, s_)                                  # tahmin edilen x_0
    ep = (xv - a_s * x0t) / math.sqrt(1 - a_s ** 2)
    x_ddim = (a_t * x0t + math.sqrt(1 - a_t ** 2) * ep) / a_t
    # DPM-Solver-1 (3.7), VP koordinatı: lambda = ln(alfa/sigma_vp) = -ln sigma
    xv = a_s * x_dpm1
    h = math.log(s_ / t_)
    sig_t_vp = t_ * a_t                                    # sigma_vp = alfa * sigma_edm
    e_hat = (xv / a_s - D(xv / a_s, s_)) / s_
    xv = (a_t / a_s) * xv - sig_t_vp * math.expm1(h) * e_hat
    x_dpm1 = xv / a_t
print(f"N = {N4}, rho = 7: max |Euler(sigma) - DDIM (12)| = {np.abs(x_e - x_ddim).max():.3e}; max |Euler - DPM-Solver-1 (3.7)| = {np.abs(x_e - x_dpm1).max():.3e}")

# ======================================================================
baslik("5. Hata mertebesi (kapalı çözümlü Gauss ODE'si, sigma_data = 0,5)")
yontem1 = {
    "Euler(=DDIM)": lambda x, s, t: x + (t - s) * (x - D1(x, s)) / s,
    "Heun": lambda x, s, t: x + (t - s) * 0.5 * ((x - D1(x, s)) / s + ((x + (t - s) * (x - D1(x, s)) / s) - D1(x + (t - s) * (x - D1(x, s)) / s, t)) / t),
}


def dpm2_1b(x, s, t):
    m = math.sqrt(s * t)
    u = x + (m - s) * (x - D1(x, s)) / s
    return x + (t - s) * (u - D1(u, m)) / m


def dpmpp_1b(x, s, t):
    m = math.sqrt(s * t)
    u = (m / s) * x + (1 - m / s) * D1(x, s)
    return (t / s) * x + (1 - t / s) * D1(u, m)


yontem1["DPM-Solver-2"] = dpm2_1b
yontem1["DPM-Solver++(2S)"] = dpmpp_1b
print("Yerel hata: sigma_a = 1, x_a = 1 (kapalı çözümde), adım h = sigma_a - sigma_b; h yarılanınca oran 2^p")
yerel = {}
for ad, f in yontem1.items():
    hs = [0.4, 0.2, 0.1, 0.05]
    er = [abs(f(1.0, 1.0, 1.0 - h) - x_tam(1.0, 1.0, 1.0 - h)) for h in hs]
    oran = [er[i] / er[i + 1] for i in range(len(er) - 1)]
    yerel[ad] = (hs, er)
    print(f"  {ad:<17} hatalar {', '.join(f'{e:.3e}' for e in er)}; oranlar {', '.join(f'{o:.3f}' for o in oran)}; p = {np.log2(oran[-1]):.3f}")
print("Genel hata: sigma_a = 4 -> 0,5 (düzgün sigma), N adım; hata tam çözüme göre")
genel = {}
Ns = [4, 8, 16, 32, 64, 128]
for ad, f in yontem1.items():
    er = []
    for N in Ns:
        sgn = np.linspace(4.0, 0.5, N + 1)
        x = 1.0
        for i in range(N):
            x = f(x, sgn[i], sgn[i + 1])
        er.append(abs(x - x_tam(1.0, 4.0, 0.5)))
    egim = np.polyfit(np.log(Ns[2:]), np.log(er[2:]), 1)[0]
    genel[ad] = er
    print(f"  {ad:<17} hatalar {', '.join(f'{e:.2e}' for e in er)}; log-log eğim {egim:.3f}")

# ======================================================================
baslik("6. Ana deney: 2B Gauss karışımı, NFE'ye göre örnek hatası")
n_ana = 20000
r = np.random.default_rng(7)
z_ana = r.standard_normal((n_ana, 2))
y0_ana = veri_ornek(n_ana, np.random.default_rng(11))      # x_0 = sigma_max z + y0 ~ p(x; sigma_max) tam olarak
ref_N = 1500
x_ref = ornekle(("heun", "karras"), ref_N, z_ana, y0_ana)
x_ref2 = ornekle(("heun", "karras"), 2 * ref_N, z_ana, y0_ana)
print(f"başvuru çözüm: Heun, rho = 7, N = {ref_N} (NFE = {2 * ref_N - 1}); N = {2 * ref_N} ile RMS farkı {np.sqrt(((x_ref - x_ref2) ** 2).sum(1).mean()):.2e}")
x_dogru = veri_ornek(n_ana, np.random.default_rng(8))
x_dogru2 = veri_ornek(n_ana, np.random.default_rng(9))
yonler = np.random.default_rng(10).standard_normal((128, 2))
yonler /= np.linalg.norm(yonler, axis=1, keepdims=True)
taban = kesit_w1(x_dogru, x_dogru2, yonler)
print(f"kesilmiş W1 tabanı (iki bağımsız gerçek örnek, n = {n_ana}): {taban:.5f}; başvuru çözüm - gerçek örnek: {kesit_w1(x_ref, x_dogru, yonler):.5f}")
print(f"veri karışımı: ortalama {np.round(x_dogru.mean(0), 3)}, bileşen std'si {np.round(x_dogru.std(0), 3)}")
yontemler = {
    "Euler VP-ODE, t-düzgün": ("euler_vp", "t"),
    "DDIM=DPM-1, t-düzgün": ("euler", "t"),
    "DDIM=DPM-1, lambda-düzgün": ("euler", "lam"),
    "Euler (EDM), rho=7": ("euler", "karras"),
    "Heun, t-düzgün": ("heun", "t"),
    "Heun, lambda-düzgün": ("heun", "lam"),
    "Heun (EDM), rho=7": ("heun", "karras"),
    "DPM-Solver-2, lambda-düzgün": ("dpm2", "lam"),
    "DPM-Solver-2, rho=7": ("dpm2", "karras"),
    "DPM-Solver++(2S), lambda-düzgün": ("dpmpp2s", "lam"),
}
NFE_LISTE = [5, 9, 13, 21, 33, 51, 101]
sonuc = {"nfe": NFE_LISTE, "rms": {}, "w1": {}, "medyan": {}}
print(f"{'yöntem':<34}" + "".join(f"NFE={k:<9}" for k in NFE_LISTE))
print("-- RMS örnek hatası: sqrt(mean ||x - x_baş||^2), aynı x_T ile")
for ad, yg in yontemler.items():
    satir, w1s, meds = [], [], []
    for k in NFE_LISTE:
        N = N_den(yg[0], k)
        x = ornekle(yg, N, z_ana, y0_ana)
        satir.append(float(np.sqrt(((x - x_ref) ** 2).sum(1).mean())))
        meds.append(float(np.median(np.sqrt(((x - x_ref) ** 2).sum(1)))))
        w1s.append(kesit_w1(x, x_dogru, yonler))
    sonuc["rms"][ad] = satir
    sonuc["w1"][ad] = w1s
    sonuc["medyan"][ad] = meds
    print(f"{ad:<34}" + "".join(f"{v:<13.4g}" for v in satir))
print("-- Medyan örnek hatası: median ||x - x_baş||")
for ad in yontemler:
    print(f"{ad:<34}" + "".join(f"{v:<13.4g}" for v in sonuc['medyan'][ad]))
print(f"-- Kesilmiş W1 (gerçek veri örneğine; taban {taban:.4f})")
for ad in yontemler:
    print(f"{ad:<34}" + "".join(f"{v:<13.4f}" for v in sonuc['w1'][ad]))

# ======================================================================
baslik("7. rho taraması ve stokastik churn")
print("Heun, sigma_min = 0,002, sigma_max = 80: RMS hata, N = 8 ve N = 18")
rho_liste = [1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
rho_sonuc = {}
for N in (8, 18):
    satir = []
    for rho in rho_liste:
        sg = karras(N, rho=rho)
        x = heun(sg[0] * z_ana + y0_ana, sg)
        satir.append(float(np.sqrt(((x - x_ref) ** 2).sum(1).mean())))
    rho_sonuc[N] = satir
    print(f"  N = {N:<3}(NFE {2 * N - 1}): " + "  ".join(f"rho={rho:g}: {v:.4g}" for rho, v in zip(rho_liste, satir)))


def heun_churn(x, sg, S_churn, S_tmin, S_tmax, S_noise, r_):
    """Makale Algoritma 2 (sigma(t) = t, s(t) = 1). Son adım sigma = 0'a Euler."""
    N = len(sg)
    sg = np.append(sg, 0.0)
    for i in range(N):
        gam = min(S_churn / N, math.sqrt(2) - 1) if S_tmin <= sg[i] <= S_tmax else 0.0
        e = S_noise * r_.standard_normal(x.shape)
        sh = sg[i] + gam * sg[i]
        xh = x + math.sqrt(sh ** 2 - sg[i] ** 2) * e
        d = (xh - D(xh, sh)) / sh
        xn = xh + (sg[i + 1] - sh) * d
        if sg[i + 1] != 0:
            d2 = (xn - D(xn, sg[i + 1])) / sg[i + 1]
            xn = xh + (sg[i + 1] - sh) * 0.5 * (d + d2)
        x = xn
    return x


churn_sonuc = {}
print("Churn: Heun rho=7, S_tmin = 0,05, S_tmax = 50, S_noise = 1, S_churn = gamma N (gamma <= sqrt(2) - 1);")
print(f"  kesilmiş W1 (3 tohum ortalaması), taban {taban:.4f}")
GAM = (0.0, 0.1, 0.2, 0.3, math.sqrt(2) - 1)
for N in (6, 10, 18):
    satir = []
    for gam in GAM:
        S = gam * N
        sg = karras(N)
        v = []
        for tohum in range(3):
            r_ = np.random.default_rng(100 + tohum)
            x = heun_churn(sg[0] * r_.standard_normal((n_ana, 2)) + y0_ana, sg, S, 0.05, 50.0, 1.0, r_)
            v.append(kesit_w1(x, x_dogru, yonler))
        satir.append(float(np.mean(v)))
    churn_sonuc[N] = satir
    print(f"  N = {N:<3}(NFE {2 * N - 1}): " + "  ".join(f"gamma={g:.3f}: {v:.4f}" for g, v in zip(GAM, satir)))

# ======================================================================
baslik("8. Diffusers zamanlayıcıları (CPU, ağ yok)")
try:
    import diffusers
    print("diffusers", diffusers.__version__)
    from diffusers import (EulerDiscreteScheduler, HeunDiscreteScheduler, DPMSolverMultistepScheduler,
                           DPMSolverSinglestepScheduler, DDIMScheduler, EDMEulerScheduler, EDMDPMSolverMultistepScheduler)
    cfg = dict(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear")
    sch = EulerDiscreteScheduler(**cfg, use_karras_sigmas=True)
    sch.set_timesteps(10)
    sg_d = sch.sigmas.numpy().astype(np.float64)
    tum = np.sqrt((1 - sch.alphas_cumprod.numpy()) / sch.alphas_cumprod.numpy())
    sg_k = karras(10, smin=float(tum[0]), smax=float(tum[-1]), rho=7.0)
    print(f"EulerDiscrete(use_karras_sigmas=True), 10 adım: sigma_min = {tum[0]:.6f}, sigma_max = {tum[-1]:.4f}")
    print("  zamanlayıcı sigma:", np.array2string(sg_d, precision=5, suppress_small=True))
    print("  makale (5)       :", np.array2string(sg_k, precision=5, suppress_small=True))
    print(f"  max bağıl fark (son 0 hariç) = {np.abs(sg_d[:-1] / sg_k - 1).max():.2e}")
    sch2 = EulerDiscreteScheduler(**cfg)
    sch2.set_timesteps(10)
    print("  Karras'sız (aralıklı) sigma:", np.array2string(sch2.sigmas.numpy().astype(np.float64), precision=4, suppress_small=True))
    e = EDMEulerScheduler(sigma_min=0.002, sigma_max=80.0, sigma_data=0.5, rho=7.0)
    e.set_timesteps(10)
    sg_e = e.sigmas.numpy().astype(np.float64)
    print(f"EDMEulerScheduler (sigma_data = 0,5, rho = 7), 10 adım: makale (5) ile max bağıl fark = {np.abs(sg_e[:-1] / karras(10) - 1).max():.2e}")
    import torch
    sig_t = torch.tensor(2.0)
    smp = torch.ones(1, 1, 1, 1)
    print(f"  c_in(2) = {e.precondition_inputs(smp, sig_t).item():.6f} (elle {1 / math.sqrt(2 ** 2 + 0.5 ** 2):.6f}); c_noise(2) = {float(e.precondition_noise(sig_t)):.6f} (elle {0.25 * math.log(2):.6f})")
    for sinif, kw in ((EulerDiscreteScheduler, {}), (HeunDiscreteScheduler, {}),
                      (DPMSolverMultistepScheduler, {"algorithm_type": "dpmsolver++", "solver_order": 2}),
                      (DPMSolverSinglestepScheduler, {"solver_order": 2}), (DDIMScheduler, {})):
        s_ = sinif(**cfg, **kw)
        s_.set_timesteps(10)
        print(f"  {sinif.__name__:<30} {str(kw):<55} zaman adımı sayısı {len(s_.timesteps)}")
except Exception as ex:
    print("diffusers denetimi çalışmadı:", type(ex).__name__, str(ex)[:200])

# ======================================================================
baslik("9. Şekiller ve sonuç dosyası")
renk = {"Euler VP-ODE, t-düzgün": "#999999", "DDIM=DPM-1, t-düzgün": "#d95f02", "DDIM=DPM-1, lambda-düzgün": "#e6ab02",
        "Euler (EDM), rho=7": "#7570b3", "Heun, t-düzgün": "#66a61e", "Heun, lambda-düzgün": "#1b9e77",
        "Heun (EDM), rho=7": "#0b6e4f", "DPM-Solver-2, lambda-düzgün": "#1f78b4", "DPM-Solver-2, rho=7": "#a6cee3",
        "DPM-Solver++(2S), lambda-düzgün": "#e7298a"}
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for ad in yontemler:
    ax[0].loglog(NFE_LISTE, sonuc["rms"][ad], "o-", color=renk[ad], label=ad, ms=4)
    ax[1].loglog(NFE_LISTE, sonuc["w1"][ad], "o-", color=renk[ad], ms=4)
ax[0].set_xlabel("NFE")
ax[0].set_ylabel("RMS örnek hatası (başvuru çözüme göre)")
ax[0].set_title("Aynı x_T, yörünge hatası")
ax[1].axhline(taban, color="k", lw=0.8, ls="--")
ax[1].set_xlabel("NFE")
ax[1].set_ylabel("kesilmiş W1 (kesikli çizgi: örnekleme tabanı)")
ax[1].set_title("Gerçek veriye dağılım uzaklığı")
ax[0].legend(fontsize=7)
for a in ax:
    a.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig(CIKTI / "0013_nfe_hata.png", dpi=130)
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for ad, (hs, er) in yerel.items():
    ax[0].loglog(hs, er, "o-", label=ad)
ax[0].set_xlabel("adım h")
ax[0].set_ylabel("yerel hata")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3, which="both")
for ad, er in genel.items():
    ax[1].loglog(Ns, er, "o-", label=ad)
ax[1].set_xlabel("adım sayısı N")
ax[1].set_ylabel("genel hata")
ax[1].grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig(CIKTI / "0013_mertebe.png", dpi=130)
plt.close()

fig, ax = plt.subplots(1, 5, figsize=(17, 3.6))
secim = [("Gerçek veri", None), ("Euler VP-ODE, t-düzgün", 9), ("DDIM=DPM-1, lambda-düzgün", 9), ("Heun (EDM), rho=7", 9), ("DPM-Solver-2, lambda-düzgün", 9)]
for a, (ad, k) in zip(ax, secim):
    if k is None:
        x = x_dogru[:3000]
    else:
        x = ornekle(yontemler[ad], N_den(yontemler[ad][0], k), z_ana[:3000], y0_ana[:3000])
    a.scatter(x[:, 0], x[:, 1], s=2, alpha=0.5)
    a.set_title(ad if k is None else f"{ad}\nNFE = {k}", fontsize=8)
    a.set_xlim(-5, 5)
    a.set_ylim(-5, 5)
    a.set_aspect("equal")
plt.tight_layout()
plt.savefig(CIKTI / "0013_ornekler.png", dpi=130)
plt.close()

sg_cizim = np.logspace(-3, 2, 300)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].semilogx(sg_cizim, SIGMA_VERI ** 2 / (sg_cizim ** 2 + SIGMA_VERI ** 2), label="c_skip")
ax[0].semilogx(sg_cizim, sg_cizim * SIGMA_VERI / np.sqrt(sg_cizim ** 2 + SIGMA_VERI ** 2), label="c_out")
ax[0].semilogx(sg_cizim, 1 / np.sqrt(sg_cizim ** 2 + SIGMA_VERI ** 2), label="c_in")
ax[0].set_ylim(0, 2.2)
ax[0].legend()
ax[0].set_xlabel("sigma")
ax[0].grid(alpha=0.3)
ln = np.log(sg_cizim)
ax[1].semilogx(sg_cizim, np.exp(-0.5 * ((ln + 1.2) / 1.2) ** 2) / (sg_cizim * 1.2 * math.sqrt(2 * math.pi)), label="p_train (log-normal)")
ax[1].set_xlabel("sigma")
ax[1].legend()
ax[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(CIKTI / "0013_onkosul.png", dpi=130)
plt.close()

sonuc["taban"] = taban
sonuc["yerel"] = {k: v for k, v in yerel.items()}
sonuc["genel"] = {"N": Ns, **genel}
sonuc["rho"] = {"liste": rho_liste, **{str(k): v for k, v in rho_sonuc.items()}}
sonuc["churn"] = {str(k): v for k, v in churn_sonuc.items()}
sonuc["karras6"] = [float(v) for v in karras(6)]
sonuc["kayip_ideal"] = kayip_ideal
sonuc["sigma_veri"] = SIGMA_VERI
(CIKTI / "0013_sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False), encoding="utf-8")
print("yazıldı: 0013_nfe_hata.png, 0013_mertebe.png, 0013_ornekler.png, 0013_onkosul.png, 0013_sonuc.json")
print(f"toplam süre: {time.time() - T0:.1f} sn")
