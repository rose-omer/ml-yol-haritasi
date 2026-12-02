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


# ====================================================================== 1. DDPM -> VP-SDE
baslik("1. DDPM zinciri ve VP-SDE geçiş çekirdeği (makale (22)-(25), (33))")
beta_d, alfa_d, abar_d = d9.takvim(1000)
beta_d, abar_d = beta_d.numpy(), abar_d.numpy()
ti = np.arange(1, 1001) / 1000
print("Ders 0009 takvimi (T = 1000) ile VP-SDE (beta_min = 0,1; beta_max = 20) karşılaştırması")
print(f"{'i':>5}{'t=i/N':>8}{'sqrt(abar_i)':>14}{'m(t)':>12}{'1-abar_i':>12}{'v(t)':>12}{'sum beta_j':>12}{'B(t)':>10}")
for i in (1, 100, 250, 500, 750, 1000):
    t = i / 1000
    print(f"{i:5d}{t:8.3f}{math.sqrt(abar_d[i-1]):14.6f}{m_(t):12.6f}{1-abar_d[i-1]:12.6f}{v_(t):12.6f}"
          f"{beta_d[:i].sum():12.5f}{Bint(t):10.5f}")
print(f"en büyük |sqrt(abar_i) - m(t_i)| = {np.abs(np.sqrt(abar_d) - m_(ti)).max():.6f}")
print(f"en büyük |(1-abar_i) - v(t_i)|   = {np.abs((1 - abar_d) - v_(ti)).max():.6f}")
print("N -> sonsuz: beta_i = barbeta_i / N, barbeta_i = 0,1 + (i-1)/(N-1) (20 - 0,1)  (makale (23))")
print(f"{'N':>8}{'maks|sqrt(abar_i)-m(t_i)|':>28}{'maks|(1-abar_i)-v(t_i)|':>26}")
for N in (100, 1000, 10000, 100000):
    bb = (BMIN + (np.arange(N)) / (N - 1) * (BMAX - BMIN)) / N
    ab = np.cumprod(1 - bb)
    tt = np.arange(1, N + 1) / N
    print(f"{N:8d}{np.abs(np.sqrt(ab) - m_(tt)).max():28.6f}{np.abs((1 - ab) - v_(tt)).max():26.6f}")

# ====================================================================== 2. ileri SDE momentleri
baslik("2. İleri SDE: Euler-Maruyama momentleri; VP varyansı korur, VE patlatır")
rng = np.random.default_rng(0)


def em_momentler(x0m, x0v, N, t_son):
    """VP-SDE'nin Euler-Maruyama özyinelemesi: ortalama ve varyans (tam, Monte Carlo yok)."""
    dt = t_son / N
    mu_, va_ = x0m, x0v
    for k in range(N):
        b = beta(k * dt)
        a = 1 - 0.5 * b * dt
        mu_, va_ = a * mu_, a * a * va_ + b * dt
    return mu_, va_


print("Veri tek nokta x0 = 2 (varyans 0). t = 0,5 için kapalı biçim: ortalama m(t) x0, varyans v(t)")
print(f"  kapalı biçim: ortalama = {m_(0.5) * 2:.6f}, varyans = {v_(0.5):.6f}")
print(f"{'N':>6}{'EM ortalama':>14}{'EM varyans':>13}{'|ort hata|':>13}{'|var hata|':>13}")
for N in (10, 20, 50, 100, 1000, 10000):
    mu_, va_ = em_momentler(2.0, 0.0, N, 0.5)
    print(f"{N:6d}{mu_:14.6f}{va_:13.6f}{abs(mu_ - m_(0.5) * 2):13.6f}{abs(va_ - v_(0.5)):13.6f}")
# Monte Carlo ile özyinelemenin kendisini doğrula (N = 1000, 400000 yol)
n = 400000
x = np.full(n, 2.0)
dt = 0.5 / 1000
for k in range(1000):
    b = beta(k * dt)
    x = x - 0.5 * b * x * dt + math.sqrt(b * dt) * rng.standard_normal(n)
mu_, va_ = em_momentler(2.0, 0.0, 1000, 0.5)
print(f"Monte Carlo (N = 1000, 400000 yol): ortalama = {x.mean():.4f} (özyineleme {mu_:.4f}); "
      f"varyans = {x.var():.4f} (özyineleme {va_:.4f})")

print("\nVP varyansı (makale (26)): Sigma(t) = 1 + exp(-B(t)) (Sigma(0) - 1)")
print(f"{'veri varyansı':>14}{'t=0,1':>10}{'t=0,5':>10}{'t=1':>10}")
for s0v in (0.0, 0.25, 1.0, 4.0):
    print(f"{s0v:14.2f}" + "".join(f"{1 + np.exp(-Bint(t)) * (s0v - 1):10.4f}" for t in (0.1, 0.5, 1.0)))
print("  Euler-Maruyama özyinelemesi (N = 1000), veri varyansı 0,25, t = 0,5: ",
      f"{em_momentler(0.0, 0.25, 1000, 0.5)[1]:.4f}")

SMIN, SMAX = 0.01, 50.0
lr = math.log(SMAX / SMIN)


def sig(t):
    return SMIN * (SMAX / SMIN) ** t


print(f"\nVE-SDE (makale (30)): sigma(t) = {SMIN} ({SMAX}/{SMIN})^t; g^2 = 2 ln({SMAX/SMIN:.0f}) sigma^2(t)")
print(f"{'t':>6}{'sigma^2(t) - sigma_min^2':>26}{'EM varyans (N=1000)':>22}{'EM varyans (N=100)':>20}")
for tt in (0.25, 0.5, 0.75, 1.0):
    out = []
    for N in (1000, 100):
        dt = tt / N
        va_ = 0.0
        for k in range(N):
            va_ += 2 * lr * sig(k * dt) ** 2 * dt
        out.append(va_)
    print(f"{tt:6.2f}{sig(tt) ** 2 - SMIN ** 2:26.4f}{out[0]:22.4f}{out[1]:20.4f}")

# ====================================================================== 3. Fokker-Planck
baslik("3. Fokker-Planck, ters-zaman SDE'si ve olasılık akışı ODE'si (2B karışımda sayısal denetim)")


def turev_alani(fn, x, h):
    """Merkezî farklarla grad ve Laplace; fn: (n,2) -> (n,). x: (n,2)."""
    g = np.zeros_like(x)
    lap = np.zeros(len(x))
    f0 = fn(x)
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        fp, fm = fn(x + e), fn(x - e)
        g[:, j] = (fp - fm) / (2 * h)
        lap += (fp - 2 * f0 + fm) / h ** 2
    return f0, g, lap


for (nokta, t) in (([0.5, -0.3], 0.4), ([2.0, 1.5], 0.1), ([-1.5, -2.5], 0.7)):
    x = np.array([nokta])
    h = 1e-3
    dtq = 1e-6
    sol = (q_pdf(x, t + dtq)[0] - q_pdf(x, t - dtq)[0]) / (2 * dtq)             # d q / d t
    q0, gq, lapq = turev_alani(lambda y: q_pdf(y, t), x, h)
    q0, gq, lapq = q0[0], gq[0], lapq[0]
    b = beta(t)
    # Fokker-Planck (makale (35)): -div(f q) + 0,5 g^2 Laplace q ; f = -0,5 b x, g^2 = b, d = 2
    div_fq = -0.5 * b * (2 * q0 + x[0] @ gq)
    fp_sag = -div_fq + 0.5 * b * lapq
    # Olasılık akışı: -div(f~ q), f~ = f - 0,5 g^2 skor  (makale (13), (37))
    def ft_q(y):
        return (-0.5 * b * y - 0.5 * b * skor(y, t)) * q_pdf(y, t)[:, None]
    div = 0.0
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        div += (ft_q(x + e)[0, j] - ft_q(x - e)[0, j]) / (2 * h)
    pf_sag = -div
    # Ters SDE'nin ileri-s yönlü FP'si (s = T - t): div((f - g^2 skor) q) + 0,5 g^2 Laplace q = - d q / d t
    def ft_rev(y):
        return (-0.5 * b * y - b * skor(y, t)) * q_pdf(y, t)[:, None]
    div_r = 0.0
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        div_r += (ft_rev(x + e)[0, j] - ft_rev(x - e)[0, j]) / (2 * h)
    ters_sag = div_r + 0.5 * b * lapq
    print(f"x = {nokta}, t = {t}: q = {q0:.6f}")
    print(f"  d q/dt (sonlu fark)                    = {sol:.6f}")
    print(f"  Fokker-Planck sağ taraf                = {fp_sag:.6f}")
    print(f"  olasılık akışı  -div(f~ q)             = {pf_sag:.6f}")
    print(f"  ters SDE: div((f - g^2 s) q) + g^2/2 Lap q = {ters_sag:.6f}   (= - d q/dt = {-sol:.6f})")

# ====================================================================== 4. skor, lambda(t)
baslik("4. Analitik skor ve sürekli zamanlı kayıp ağırlığı lambda(t)")
xs_ = np.array([[0.3, -1.2], [1.8, 2.4], [-2.0, 0.5]])
for t in (0.05, 0.5):
    sf = np.zeros_like(xs_)
    for j in range(2):
        e = np.zeros(2)
        e[j] = 1e-5
        sf[:, j] = (ln_q(xs_ + e, t) - ln_q(xs_ - e, t)) / 2e-5
    print(f"t = {t}: en büyük |analitik skor - sonlu fark| = {np.abs(skor(xs_, t) - sf).max():.2e}")
print("DSM hedefi grad ln p_0t(x_t|x_0) = -(x_t - m x_0)/v = -eps/sqrt(v);  E||hedef||^2 = d/v  (d = 2)")
print(f"{'t':>8}{'v(t)':>12}{'d/v':>12}{'MC E||hedef||^2':>18}{'lambda=v: lambda E||.||^2':>28}")
for t in (0.001, 0.01, 0.1, 0.5, 1.0):
    z = rng.standard_normal((200000, 2))
    hedef = -z / math.sqrt(v_(t))
    mc = (hedef ** 2).sum(1).mean()
    print(f"{t:8.3f}{v_(t):12.6f}{2 / v_(t):12.4f}{mc:18.4f}{v_(t) * mc:28.4f}")
print(f"lambda = 1 ile en büyük/en küçük hedef enerjisi oranı (t = 0,001 ve t = 1): {v_(1.0) / v_(0.001):.1f}")

# ====================================================================== 5. elle örnek (1B)
baslik("5. Elle örnek sayıları: 1B Gauss verisi N(1; 0,5^2), VP-SDE")
mu0, sd0 = 1.0, 0.5
t = 0.5
print(f"beta(0,5) = {beta(t):.4f};  B(0,5) = {Bint(t):.6f}")
print(f"m(0,5) = exp(-B/2) = {m_(t):.6f};  exp(-B) = {np.exp(-Bint(t)):.6f};  v(0,5) = {v_(t):.6f}")
print(f"q_t: ortalama = m mu0 = {m_(t) * mu0:.6f}; varyans = m^2 sd0^2 + v = "
      f"{m_(t) ** 2 * sd0 ** 2:.6f} + {v_(t):.6f} = {m_(t) ** 2 * sd0 ** 2 + v_(t):.6f}")
# ileri EM adımı
x, dt, z = 1.0, 0.1, 0.5
b = beta(0.5)
print(f"ileri EM adımı (t = 0,5, dt = 0,1, x = 1, z = 0,5): sürükleme = -b x/2 dt = {-0.5 * b * x * dt:.6f}; "
      f"gürültü = sqrt(b dt) z = {math.sqrt(b * dt):.6f} * 0,5 = {math.sqrt(b * dt) * z:.6f}; "
      f"x yeni = {x - 0.5 * b * x * dt + math.sqrt(b * dt) * z:.6f}")
# ters adımlar
x = 0.8
s2 = m_(t) ** 2 * sd0 ** 2 + v_(t)
sk = -(x - m_(t) * mu0) / s2
print(f"ters adım (t = 0,5, x = 0,8): q_t varyansı = {s2:.6f}; skor = -(x - m mu0)/s2 = "
      f"-({x} - {m_(t) * mu0:.6f})/{s2:.6f} = {sk:.6f}")
dt, z = 0.1, -0.4
dr = 0.5 * b * x + b * sk
print(f"  ters SDE: sürükleme = (b x/2 + b skor) dt = ({0.5 * b * x:.6f} + {b * sk:.6f}) * 0,1 = {dr * dt:.6f}; "
      f"gürültü = {math.sqrt(b * dt):.6f} * (-0,4) = {math.sqrt(b * dt) * z:.6f}; x yeni = {x + dr * dt + math.sqrt(b * dt) * z:.6f}")
drp = 0.5 * b * (x + sk)
print(f"  ODE (Euler): hız = b (x + skor)/2 = {drp:.6f}; x yeni = {x + drp * dt:.6f}")
print(f"  ODE ile SDE sürüklemesi farkı: b skor / 2 = {0.5 * b * sk:.6f} (SDE sürüklemesinin yarısı kadar fazladan skor)")

# ====================================================================== 6. örnekleme
baslik("6. Örnekleme: ters VP-SDE (Euler-Maruyama) ve olasılık akışı ODE'si")
NS = 20000
ref_r = np.random.default_rng(123)
REF = q_ornek(NS, EPS, ref_r)                      # t = EPS'te tam q örneği
print(f"v(EPS = {EPS}) = {v_(EPS):.6f} (standart sapma {math.sqrt(v_(EPS)):.4f}); karşılaştırma: q_EPS'ten tam {NS} örnek")
pay0, std0, _ = olcut(REF, REF, np.random.default_rng(1))
REF2 = q_ornek(NS, EPS, np.random.default_rng(124))
_, _, w1_taban = olcut(REF2, REF, np.random.default_rng(1))
print(f"tam örnek: mod payı = {pay0:.4f} (kuram 0,7; std. hata {math.sqrt(0.21 / NS):.4f}); baskın mod std = {std0:.4f};"
      f" iki bağımsız tam örnek arası W1 (gürültü tabanı) = {w1_taban:.4f}")


def zaman_agi(N):
    return np.linspace(1.0, EPS, N + 1)


def ters_sde(x, N, r):
    ts = zaman_agi(N)
    for k in range(N):
        t, dt = ts[k], ts[k] - ts[k + 1]
        b = beta(t)
        x = x + (0.5 * b * x + b * skor(x, t)) * dt + math.sqrt(b * dt) * r.standard_normal(x.shape)
    return x


def pf_hiz(x, t):
    """Geri zamanda ilerleyen olasılık akışı: x(t - dt) = x + hiz dt; hiz = b (x + skor)/2."""
    return 0.5 * beta(t) * (x + skor(x, t))


def pf_euler(x, N):
    ts = zaman_agi(N)
    for k in range(N):
        x = x + pf_hiz(x, ts[k]) * (ts[k] - ts[k + 1])
    return x


def pf_heun(x, N):
    ts = zaman_agi(N)
    for k in range(N):
        dt = ts[k] - ts[k + 1]
        k1 = pf_hiz(x, ts[k])
        k2 = pf_hiz(x + k1 * dt, ts[k + 1])
        x = x + 0.5 * (k1 + k2) * dt
    return x


def pf_rk45(x, t_bas, t_son, rtol=1e-6, atol=1e-8):
    n = x.shape[0]
    sayac = [0]

    def f(tau, y):                       # tau = ters zaman: t = t_bas - tau
        sayac[0] += 1
        return pf_hiz(y.reshape(n, 2), t_bas - tau).ravel()

    s = solve_ivp(f, (0.0, t_bas - t_son), x.ravel(), method="RK45", rtol=rtol, atol=atol)
    return s.y[:, -1].reshape(n, 2), sayac[0]


XT = np.random.default_rng(7).standard_normal((NS, 2))            # hepsinde aynı x_T
olc_r = np.random.default_rng(1)
SONUC = {}
print(f"\n{'yöntem':<22}{'N':>6}{'ağ çağrısı':>11}{'mod payı':>10}{'mod std':>9}{'W1':>9}")
for N in (10, 25, 50, 100, 250, 1000):
    for ad, fn, cagri in (("ters SDE (EM)", lambda x, N: ters_sde(x, N, np.random.default_rng(11)), 1),
                          ("ODE Euler", pf_euler, 1), ("ODE Heun", pf_heun, 2)):
        x = fn(XT.copy(), N)
        pay, std, w1 = olcut(x, REF, np.random.default_rng(1))
        SONUC[(ad, N)] = (pay, std, w1)
        print(f"{ad:<22}{N:6d}{cagri * N:11d}{pay:10.4f}{std:9.4f}{w1:9.4f}")
x_rk, nfe = pf_rk45(XT.copy(), 1.0, EPS)
pay, std, w1 = olcut(x_rk, REF, np.random.default_rng(1))
print(f"{'ODE RK45 (rtol 1e-6)':<22}{'-':>6}{nfe:11d}{pay:10.4f}{std:9.4f}{w1:9.4f}")
x_sde = ters_sde(XT.copy(), 1000, np.random.default_rng(11))

print("\nTohum dayanıklılığı (5 tohum; her biri 20000 örnek): ortalama ± std")
tab = {"tam örnek (taban)": [], "ODE RK45": [], "ters SDE (EM, N=1000)": []}
pays = {k: [] for k in tab}
for sd in range(5):
    xt = np.random.default_rng(500 + sd).standard_normal((NS, 2))
    cand = {"tam örnek (taban)": q_ornek(NS, EPS, np.random.default_rng(600 + sd)),
            "ODE RK45": pf_rk45(xt.copy(), 1.0, EPS)[0],
            "ters SDE (EM, N=1000)": ters_sde(xt.copy(), 1000, np.random.default_rng(700 + sd))}
    for ad, xx in cand.items():
        pay_, _, w1_ = olcut(xx, REF, np.random.default_rng(1))
        tab[ad].append(w1_)
        pays[ad].append(pay_)
for ad in tab:
    print(f"  {ad:<24} W1 = {np.mean(tab[ad]):.4f} ± {np.std(tab[ad]):.4f}   mod payı = {np.mean(pays[ad]):.4f} ± {np.std(pays[ad]):.4f}")

# aynı x_T'den ODE: aynı sonuç mu? (belirleyicilik)
a1 = pf_euler(XT[:5].copy(), 100)
a2 = pf_euler(XT[:5].copy(), 100)
print(f"belirleyicilik: aynı x_T, iki ODE çalıştırması arası en büyük fark = {np.abs(a1 - a2).max():.1e}")
b1 = ters_sde(XT[:5].copy(), 100, np.random.default_rng(1))
b2 = ters_sde(XT[:5].copy(), 100, np.random.default_rng(2))
print(f"aynı x_T, iki SDE çalıştırması (farklı gürültü) arası ortalama uzaklık = {np.linalg.norm(b1 - b2, axis=1).mean():.4f}")

# yollar (şekil için)
YOL_N = 12
ts = zaman_agi(400)
x_s = XT[:YOL_N].copy()
x_o = XT[:YOL_N].copy()
rr = np.random.default_rng(5)
yol_s, yol_o = [x_s[:, 0].copy()], [x_o[:, 0].copy()]
for k in range(400):
    t, dt = ts[k], ts[k] - ts[k + 1]
    b = beta(t)
    x_s = x_s + (0.5 * b * x_s + b * skor(x_s, t)) * dt + math.sqrt(b * dt) * rr.standard_normal(x_s.shape)
    x_o = x_o + pf_hiz(x_o, t) * dt
    yol_s.append(x_s[:, 0].copy())
    yol_o.append(x_o[:, 0].copy())
np.savez(CIKTI / "0011_yollar.npz", t=ts, sde=np.array(yol_s), ode=np.array(yol_o))

# ====================================================================== 7. ara marjinaller
baslik("7. Ara zamanlarda marjinaller: SDE ve ODE aynı q_t'yi verir (birinci koordinat histogramı)")
kutu = np.linspace(-4.5, 4.5, 37)
orta = 0.5 * (kutu[1:] + kutu[:-1])
gen = kutu[1] - kutu[0]


def tv_hist(a, t):
    """Histogram ile q_t marjinali arasında toplam değişinti uzaklığı (kutu başına olasılık)."""
    h, _ = np.histogram(a, bins=kutu)
    p_emp = h / len(a)
    mt = m_(t)
    sd = math.sqrt(mt ** 2 * S0 ** 2 + v_(t))
    p_kur = sum(W[k] * np.diff(norm.cdf(kutu, mt * MU[k, 0], sd)) for k in range(2))
    return 0.5 * np.abs(p_emp - p_kur).sum()


print(f"{'t_dur':>7}{'yöntem':>16}{'ort x1':>9}{'kuram':>8}{'std x1':>9}{'kuram':>8}{'W1':>9}{'TV(x1)':>9}")
for t_dur in (0.8, 0.5, 0.2, 0.05, EPS):
    ref_t = q_ornek(NS, t_dur, np.random.default_rng(200))
    tk = m_(t_dur) * (W @ MU[:, 0])
    vk = (m_(t_dur) ** 2) * (S0 ** 2 + (W * MU[:, 0] ** 2).sum() - (W @ MU[:, 0]) ** 2) + v_(t_dur)
    # SDE: N = 1000 adım, ızgara 1 -> t_dur
    ts_ = np.linspace(1.0, t_dur, 1001)
    x = XT.copy()
    r = np.random.default_rng(31)
    for k in range(1000):
        t, dt = ts_[k], ts_[k] - ts_[k + 1]
        b = beta(t)
        x = x + (0.5 * b * x + b * skor(x, t)) * dt + math.sqrt(b * dt) * r.standard_normal(x.shape)
    xo, _ = pf_rk45(XT.copy(), 1.0, t_dur)
    for ad, xx in (("ters SDE (EM)", x), ("ODE RK45", xo)):
        _, _, w1 = olcut(xx, ref_t, np.random.default_rng(1))
        print(f"{t_dur:7.3f}{ad:>16}{xx[:, 0].mean():9.4f}{tk:8.4f}{xx[:, 0].std():9.4f}{math.sqrt(vk):8.4f}"
              f"{w1:9.4f}{tv_hist(xx[:, 0], t_dur):9.4f}")
    print(f"{t_dur:7.3f}{'tam q_t örneği':>16}{ref_t[:, 0].mean():9.4f}{tk:8.4f}{ref_t[:, 0].std():9.4f}{math.sqrt(vk):8.4f}"
          f"{'-':>9}{tv_hist(ref_t[:, 0], t_dur):9.4f}")

# ====================================================================== 8. tahmin-düzelt
baslik("8. Tahmin-düzelt (predictor-corrector): tahmin = ters SDE (EM), düzelt = Langevin (makale Algoritma 3 ve 5)")


def pc(x, N, r, snr, M=1):
    ts = zaman_agi(N)
    for k in range(N):
        t, dt = ts[k], ts[k] - ts[k + 1]
        b = beta(t)
        x = x + (0.5 * b * x + b * skor(x, t)) * dt + math.sqrt(b * dt) * r.standard_normal(x.shape)
        tn = ts[k + 1]
        for _ in range(M):
            g = skor(x, tn)
            z = r.standard_normal(x.shape)
            eps_ = 2 * m_(tn) ** 2 * (snr * np.linalg.norm(z, axis=1).mean() / np.linalg.norm(g, axis=1).mean()) ** 2
            x = x + eps_ * g + math.sqrt(2 * eps_) * z
    return x


print("Her satır 3 bağımsız çalıştırmanın ortalaması ± std (W1: q_EPS tam örneğine; mod payı kuramı 0,7).")
print("Ağ çağrısı sayısı (NFE): tahmin 1, düzelt 1. SNR = r (makale Algoritma 5).")
print(f"{'örnekleyici':<26}{'NFE':>6}{'mod payı':>16}{'W1':>18}")


def uc_tohum(fn):
    pays, w1s = [], []
    for sd in (0, 1, 2):
        xt = np.random.default_rng(900 + sd).standard_normal((NS, 2))
        x = fn(xt, np.random.default_rng(1000 + sd))
        pay, _, w1 = olcut(x, REF, np.random.default_rng(1))
        pays.append(pay)
        w1s.append(w1)
    return np.mean(pays), np.std(pays), np.mean(w1s), np.std(w1s)


def satir(ad, nfe, fn):
    a, b_, c, d = uc_tohum(fn)
    print(f"{ad:<26}{nfe:6d}{a:9.4f} ± {b_:.4f}{c:10.4f} ± {d:.4f}")


satir("P25 (yalnız tahmin)", 25, lambda xt, r: ters_sde(xt, 25, r))
for N in (25, 50, 100):
    satir(f"P{2 * N} (yalnız tahmin)", 2 * N, lambda xt, r, N=N: ters_sde(xt, 2 * N, r))
    for snr in (0.05, 0.10, 0.16):
        satir(f"PC{N} (r = {snr:.2f})", 2 * N, lambda xt, r, N=N, snr=snr: pc(xt, N, r, snr))

# ====================================================================== 9. tam olabilirlik
baslik("9. ODE ile tam olabilirlik: ln p_eps(x) = ln p_T(x(T)) + integral div f~ dt  (makale (38)-(40))")


def f_tilde(x, t):
    return -0.5 * beta(t) * x - 0.5 * beta(t) * skor(x, t)


def div_ft(x, t, h=1e-5):
    d = np.zeros(len(x))
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        d += (f_tilde(x + e, t)[:, j] - f_tilde(x - e, t)[:, j]) / (2 * h)
    return d


TEST = np.array([[-2.0, -2.0], [2.0, 2.0], [0.0, 0.0], [3.0, 0.0], [-1.0, 1.0], [2.5, 2.2]])
n_t = len(TEST)


def sag(t, y):
    x = y[:2 * n_t].reshape(n_t, 2)
    return np.concatenate([f_tilde(x, t).ravel(), div_ft(x, t)])


s = solve_ivp(sag, (EPS, 1.0), np.concatenate([TEST.ravel(), np.zeros(n_t)]), method="RK45", rtol=1e-9, atol=1e-11)
xT = s.y[:2 * n_t, -1].reshape(n_t, 2)
ell = s.y[2 * n_t:, -1]
tam = ln_q(TEST, EPS)
ode_n = ln_p_T_normal(xT) + ell
ode_q = ln_q(xT, 1.0) + ell
print(f"RK45 değerlendirme sayısı = {s.nfev}")
print(f"{'x':>16}{'tam ln q_eps':>14}{'ODE (önsel N(0,I))':>20}{'fark':>10}{'ODE (önsel q_T)':>18}{'fark':>11}")
for i in range(n_t):
    print(f"{str(TEST[i].tolist()):>16}{tam[i]:14.6f}{ode_n[i]:20.6f}{ode_n[i] - tam[i]:10.6f}{ode_q[i]:18.6f}"
          f"{ode_q[i] - tam[i]:11.2e}")
print(f"en büyük |fark|: önsel N(0,I) = {np.abs(ode_n - tam).max():.6f}; önsel q_T = {np.abs(ode_q - tam).max():.2e}")

# Hutchinson (makale (40)): epsilon^T J epsilon, J tek bir ileri-fark JVP ile
x = np.array([[0.5, -0.3]])
t = 0.4
tam_div = div_ft(x, t)[0]
print(f"\nHutchinson iz kestirimi, x = [0,5; -0,3], t = 0,4: tam diverjans = {tam_div:.6f}")
print(f"{'K (sonda sayısı)':>18}{'ortalama':>12}{'std (2000 tekrar)':>20}")
rh = np.random.default_rng(3)
hh = 1e-5
for K in (1, 10, 100, 1000):
    est = []
    for _ in range(2000):
        e = rh.choice([-1.0, 1.0], size=(K, 2))
        jvp = (f_tilde(x + hh * e, t) - f_tilde(x - hh * e, t)) / (2 * hh)           # (K, 2): J e
        est.append(np.mean((e * jvp).sum(1)))
    print(f"{K:18d}{np.mean(est):12.6f}{np.std(est):20.6f}")

# ====================================================================== şekiller
baslik("Şekiller")
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
a_ = np.linspace(-4.5, 4.5, 400)
for i, (ad, xx) in enumerate((("tam veri q_EPS", REF), ("ters SDE (EM, N=1000)", x_sde), ("ODE (RK45)", x_rk))):
    ax[i].hist(xx[:, 0], bins=kutu, density=True, color="#8fb4d9", edgecolor="white")
    ax[i].plot(a_, marj_pdf(a_, EPS), "k-", lw=1.2, label="kuram q_EPS")
    ax[i].set_title(ad)
    ax[i].set_xlabel("x1")
    ax[i].legend()
fig.tight_layout()
fig.savefig(CIKTI / "0011_marjinal.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
Ns = [10, 25, 50, 100, 250, 1000]
for ad in ("ters SDE (EM)", "ODE Euler", "ODE Heun"):
    ax[0].loglog(Ns, [SONUC[(ad, N)][2] for N in Ns], "o-", label=ad)
ax[0].axhline(w1_taban, color="gray", ls=":", label="gürültü tabanı")
ax[0].set_xlabel("adım sayısı N")
ax[0].set_ylabel("dilimli W1")
ax[0].legend()
for ad in ("ters SDE (EM)", "ODE Euler", "ODE Heun"):
    ax[1].plot(Ns, [SONUC[(ad, N)][0] for N in Ns], "o-", label=ad)
ax[1].axhline(0.7, color="k", ls=":")
ax[1].set_xscale("log")
ax[1].set_xlabel("adım sayısı N")
ax[1].set_ylabel("mod payı (kuram 0,7)")
fig.tight_layout()
fig.savefig(CIKTI / "0011_adim_hatasi.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
y = np.load(CIKTI / "0011_yollar.npz")
for i, (ad, key) in enumerate((("ters SDE: yollar kırık", "sde"), ("olasılık akışı ODE: yollar düzgün", "ode"))):
    ax[i].plot(y["t"], y[key], lw=0.8)
    ax[i].set_title(ad)
    ax[i].set_xlabel("t (soldan sağa: 1 -> EPS)")
    ax[i].invert_xaxis()
ax[0].set_ylabel("x1")
fig.tight_layout()
fig.savefig(CIKTI / "0011_yollar.png", dpi=130)
plt.close(fig)

print("şekiller: 0011_marjinal.png, 0011_adim_hatasi.png, 0011_yollar.png")
print(f"toplam süre: {time.time() - T0:.1f} sn")
