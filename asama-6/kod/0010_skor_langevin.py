"""Ders 0010 — Skor eşleme ve Langevin dinamiği.

Bölümler:
  1. Skor ve normalleştirme sabiti: ln p'nin gradyanı Z'den bağımsızdır.
  2. Langevin dinamiği: 1B Gauss'ta ayrık adımın durağan varyansı ve Monte Carlo.
  3. Hyvärinen skor eşlemesi: açık hedef = örtük hedef + sabit (1B ve 2B doğrusal skor).
  4. Dilimli skor eşlemesi: Hutchinson izi; Jacobian izinin maliyeti (d geri geçiş / 1 ileri geçiş).
  5. Gürültü giderici skor eşleme: DSM - ESM farkı sabit; en iyi s* = grad ln q.
  6. Tweedie formülü ve gürültü-skor eşitliği (Rademacher verisinde elle, karışımda kodla).
  7. 2B Gauss karışımı (1/5 ve 4/5): Langevin ve tavlanmış Langevin, analitik skorla.
  8. Çok gürültü düzeyli skor ağı (NCSN) DSM ile eğitimi; öğrenilen skor / analitik skor.
  9. Tavlanmış Langevin ile örnekleme (öğrenilen skorla) ve şekiller.
Yalnız CPU kullanır (GPU gerekmez); tohum sabittir. Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0010_skor_langevin.py > asama-6/kod/cikti/0010_cikti.txt
"""
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, wasserstein_distance

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 0
rng = np.random.default_rng(TOHUM)
torch.manual_seed(TOHUM)
torch.set_num_threads(4)
np.set_printoptions(precision=6, suppress=True)


def baslik(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)


# ====================================================================== 1. skor ve Z
baslik("1. Skor ve normalleştirme sabiti")
mu, s2 = 1.0, 4.0                      # p(x) ~ exp(-(x-1)^2 / 8)


def ln_p_normsuz(x, c=1.0):
    """c * exp(-(x-mu)^2/(2 s2)) : normalleştirilmemiş yoğunluğun logaritması."""
    return math.log(c) - (x - mu) ** 2 / (2 * s2)


x0, h = 3.0, 1e-5
for c in (1.0, 7.0, 1e-3):
    sayisal = (ln_p_normsuz(x0 + h, c) - ln_p_normsuz(x0 - h, c)) / (2 * h)
    print(f"c = {c:>6}: ln p~ = {ln_p_normsuz(x0, c): .6f}   skor (sayısal) = {sayisal: .6f}")
print(f"analitik skor -(x - mu)/s2 = {-(x0 - mu) / s2: .6f}")

# ====================================================================== 2. Langevin 1B
baslik("2. Langevin: 1B standart Gauss, x <- (1 - eta/2) x + sqrt(eta) z")
for eta in (0.5, 0.1, 0.01):
    a = 1 - eta / 2
    v_dur = eta / (1 - a * a)
    print(f"eta = {eta:<5}: a = {a:.4f}  durağan varyans = eta/(1-a^2) = 1/(1-eta/4) = {v_dur:.6f}")
eta = 0.5
a = 1 - eta / 2
print("elle iz (eta = 0.5, x0 = 3 sabit):")
m, v = 3.0, 0.0
for n in range(1, 4):
    m, v = a * m, a * a * v + eta
    print(f"  adım {n}: ortalama = {m:.6f}  varyans = {v:.6f}")
N = 400000
for eta in (0.5, 0.1):
    x = np.full(N, 3.0)
    for _ in range(int(40 / eta)):
        x = (1 - eta / 2) * x + math.sqrt(eta) * rng.standard_normal(N)
    print(f"Monte Carlo (eta = {eta}, {int(40 / eta)} adım, N = {N}): ortalama = {x.mean(): .4f}, "
          f"varyans = {x.var():.4f}  (kuram {1 / (1 - eta / 4):.4f})")

# ====================================================================== 3. Hyvärinen
baslik("3. Hyvärinen: açık hedef = örtük hedef + sabit")
# 1B: p = N(0,1), s(x) = -a x
a_ = 0.5
x = rng.standard_normal(2_000_000)
s = -a_ * x
ds = -a_ * np.ones_like(x)
esm = 0.5 * np.mean((s - (-x)) ** 2)
ort = np.mean(ds + 0.5 * s ** 2)
sabit = 0.5 * np.mean(x ** 2)
print(f"1B, a = {a_}: ESM (açık) = {esm:.6f}  örtük = {ort:.6f}  sabit 0.5 E[(grad ln p)^2] = {sabit:.6f}")
print(f"  kuram: ESM = (1-a)^2/2 = {(1 - a_) ** 2 / 2:.6f}; örtük = -a + a^2/2 = {-a_ + a_ ** 2 / 2:.6f}")
# 2B: s(x) = -A x, p = N(0, I)
A = np.array([[2.0, 1.0], [0.0, 3.0]])
x = rng.standard_normal((2_000_000, 2))
s = -x @ A.T
iz = -np.trace(A)
ort = iz + 0.5 * np.mean(np.sum(s ** 2, axis=1))
esm = 0.5 * np.mean(np.sum((s + x) ** 2, axis=1))
print(f"2B, A = [[2,1],[0,3]]: tr(grad s) = {iz:.1f}; E||s||^2 = {np.mean(np.sum(s ** 2, axis=1)):.4f} (kuram ||A||_F^2 = 14)")
print(f"  örtük = {ort:.4f} (kuram 2)   ESM = {esm:.4f} (kuram 3)   fark = {esm - ort:.4f} (kuram 0.5 E||x||^2 = 1)")

# ====================================================================== 4. dilimli
baslik("4. Dilimli skor eşlemesi: Hutchinson izi")
print("v = (1,-1): v^T A v =", float(np.array([1, -1]) @ A @ np.array([1, -1])),
      "; v = (1,1):", float(np.array([1, 1]) @ A @ np.array([1, 1])))
tum = [np.array(v, dtype=float) for v in [(1, 1), (-1, -1), (1, -1), (-1, 1)]]
print("Rademacher v'nin dört işaretinde v^T A v:", [float(v @ A @ v) for v in tum],
      " ortalama =", float(np.mean([v @ A @ v for v in tum])), " tr A =", float(np.trace(A)))


class MLP(nn.Module):
    def __init__(self, d, gizli=256, derinlik=3):
        super().__init__()
        kat, g = [], d
        for _ in range(derinlik):
            kat += [nn.Linear(g, gizli), nn.SiLU()]
            g = gizli
        kat.append(nn.Linear(g, d))
        self.net = nn.Sequential(*kat)

    def forward(self, x):
        return self.net(x)


def tam_iz(f, x):
    """tr(grad s) tam: d geri geçiş. x: (B, d)."""
    x = x.clone().requires_grad_(True)
    y = f(x)
    iz = torch.zeros(x.shape[0])
    for i in range(x.shape[1]):
        g, = torch.autograd.grad(y[:, i].sum(), x, retain_graph=True)
        iz = iz + g[:, i]
    return iz


def dilimli_iz(f, x, v):
    """v^T (grad s) v: tek ileri kip geçişi (JVP). Rademacher v."""
    _, jv = torch.func.jvp(f, (x,), (v,))
    return (v * jv).sum(dim=1)


print("Jacobian izi: tam (d geri geçiş) ve dilimli (1 JVP); B = 64, 3 gizli katman (256)")
for d in (2, 16, 64, 256, 784):
    torch.manual_seed(1)
    f = MLP(d)
    xb = torch.randn(64, d)
    t0 = time.perf_counter()
    iz_tam = tam_iz(f, xb)
    t_tam = (time.perf_counter() - t0) * 1000
    K = 200 if d <= 64 else 50
    t0 = time.perf_counter()
    topl = torch.zeros(64)
    for _ in range(K):
        v = torch.randint(0, 2, (64, d)).float() * 2 - 1
        topl += dilimli_iz(f, xb, v)
    t_dil = (time.perf_counter() - t0) * 1000 / K
    ort_iz = topl / K
    hata = (ort_iz - iz_tam).abs().mean().item()
    print(f"  d = {d:>3}: geri geçiş sayısı {d:>3} / 1;  tam {t_tam:8.1f} ms, dilimli (tek v) {t_dil:7.2f} ms;"
          f"  |K={K} ortalama - tam| = {hata:.4f}  (|iz| ort. {iz_tam.abs().mean().item():.3f})")

# ====================================================================== 5. DSM
baslik("5. Gürültü giderici skor eşleme (DSM) ve açık skor eşleme farkı")
sg = 0.5
xt_ = 1.0
post_m = xt_ / (1 + sg ** 2)
post_v = sg ** 2 / (1 + sg ** 2)
print(f"x~ = {xt_}, sigma = {sg}: x|x~ ~ N({post_m:.4f}, {post_v:.4f});  "
      f"E[-(x~-x)/sigma^2 | x~] = {-(xt_ - post_m) / sg ** 2:.4f};  grad ln q = {-xt_ / (1 + sg ** 2):.4f}")
x = rng.standard_normal(3_000_000)
z = rng.standard_normal(3_000_000)
xt = x + sg * z
# koşullu ortalamayı x~ aralığında bin içi ortalamayla doğrula
dar = np.abs(xt - xt_) < 0.01
print(f"  Monte Carlo: x~ ≈ 1 (|x~-1|<0.01) bin içi E[-(x~-x)/sigma^2] = {np.mean(-(xt[dar] - x[dar]) / sg ** 2):.4f}  (n = {dar.sum()})")
const = 0.5 / sg ** 2 - 0.5 / (1 + sg ** 2)
print(f"sabit C = 1/(2 sigma^2) - 1/(2(1+sigma^2)) = {const:.4f}")
print("  a      DSM        ESM(q)     DSM - ESM   (s = -a x~)")
for a_ in (0.0, 0.4, 0.8, 1.2):
    s = -a_ * xt
    dsm = 0.5 * np.mean((s + (xt - x) / sg ** 2) ** 2)
    esm = 0.5 * np.mean((s + xt / (1 + sg ** 2)) ** 2)
    print(f"  {a_:<4} {dsm:10.4f} {esm:10.4f} {dsm - esm:10.4f}")
print("  kuram: DSM(a) = (a^2 + (1/sigma - a sigma)^2)/2; ESM(a) = (a - 0.8)^2 * 1.25/2")

# ====================================================================== 6. Tweedie
baslik("6. Tweedie formülü ve gürültü-skor eşitliği")
ab = 0.64
sab, s1ab = math.sqrt(ab), math.sqrt(1 - ab)
print(f"abar = {ab}: sqrt(abar) = {sab}, sqrt(1-abar) = {s1ab}")
print("Rademacher verisi x0 = ±1 (olasılık 1/2), x_t = 0.5:")
xt_ = 0.5
mk = np.array([-sab, sab])
lw = -(xt_ - mk) ** 2 / (2 * (1 - ab))
w = np.exp(lw)
print(f"  ham ağırlıklar exp(-(x_t-m_k)^2/(2(1-abar))) = {w}  toplam = {w.sum():.6f}")
w = w / w.sum()
print(f"  sonsal ağırlıklar P(x0=-1|x_t), P(x0=+1|x_t) = {w}")
ex0 = w[1] - w[0]
print(f"  E[x0|x_t] = {ex0:.6f}   tanh(sqrt(abar) x_t/(1-abar)) = {math.tanh(sab * xt_ / (1 - ab)):.6f}")
skor = float(np.sum(w * (-(xt_ - mk) / (1 - ab))))
print(f"  skor grad ln q(x_t) = sum_k w_k (-(x_t-m_k)/(1-abar)) = {skor:.6f}")
print(f"  Tweedie (x_t + (1-abar) skor)/sqrt(abar) = {(xt_ + (1 - ab) * skor) / sab:.6f}")
e_eps = (xt_ - sab * ex0) / s1ab
print(f"  E[eps|x_t] = (x_t - sqrt(abar) E[x0|x_t])/sqrt(1-abar) = {e_eps:.6f};  -E[eps|x_t]/sqrt(1-abar) = {-e_eps / s1ab:.6f}")
# sayısal skor: q(x_t) logaritmasının sonlu farkı
def ln_q(x):
    return float(np.log(np.sum(0.5 * np.exp(-(x - mk) ** 2 / (2 * (1 - ab))) / math.sqrt(2 * math.pi * (1 - ab)))))
hh = 1e-5
print(f"  sonlu fark d/dx ln q(x_t) = {(ln_q(xt_ + hh) - ln_q(xt_ - hh)) / (2 * hh):.6f}")
# Monte Carlo
N = 4_000_000
x0s = rng.choice([-1.0, 1.0], N)
ep = rng.standard_normal(N)
xts = sab * x0s + s1ab * ep
dar = np.abs(xts - xt_) < 0.005
print(f"  Monte Carlo (|x_t-0.5|<0.005, n={dar.sum()}): E[x0|x_t] = {x0s[dar].mean():.4f}, E[eps|x_t] = {ep[dar].mean():.4f}")
print("Elle örnek: N(0,1) verisi, x_t = 1: E[x0|x_t] = sqrt(abar) x_t =", sab, "; formül (1 + 0.36*(-1))/0.8 =", (1 - 0.36) / 0.8)

# ====================================================================== 7. 2B karışım
baslik("7. 2B Gauss karışımı: 1/5 N((-5,-5), I) + 4/5 N((5,5), I)")
MERKEZ = np.array([[-5.0, -5.0], [5.0, 5.0]])
AGIRLIK = np.array([0.2, 0.8])


def karisim_ornek(n, r):
    k = r.choice(2, size=n, p=AGIRLIK)
    return MERKEZ[k] + r.standard_normal((n, 2))


def analitik_skor(x, sigma):
    """q_sigma = sum_k w_k N(mu_k, (1+sigma^2) I) için grad ln q_sigma. x: (n,2)."""
    v = 1.0 + sigma ** 2
    d2 = ((x[:, None, :] - MERKEZ[None]) ** 2).sum(-1)               # (n, 2)
    lg = np.log(AGIRLIK)[None] - d2 / (2 * v)
    lg -= lg.max(1, keepdims=True)
    r = np.exp(lg)
    r /= r.sum(1, keepdims=True)
    return -(r[:, :, None] * (x[:, None, :] - MERKEZ[None])).sum(1) / v


def ln_q_2b(x, sigma):
    v = 1.0 + sigma ** 2
    d2 = ((x[:, None, :] - MERKEZ[None]) ** 2).sum(-1)
    lg = np.log(AGIRLIK)[None] - d2 / (2 * v) - np.log(2 * math.pi * v)
    m = lg.max(1)
    return m + np.log(np.exp(lg - m[:, None]).sum(1))


# analitik skoru sonlu farkla doğrula
xs_ = np.array([[0.3, -1.2], [4.0, 6.0], [-2.0, 2.5]])
sf = np.zeros_like(xs_)
for j in range(2):
    e = np.zeros(2); e[j] = 1e-5
    sf[:, j] = (ln_q_2b(xs_ + e, 1.0) - ln_q_2b(xs_ - e, 1.0)) / 2e-5
print("analitik skor - sonlu fark (sigma = 1), en büyük |fark| =", np.abs(analitik_skor(xs_, 1.0) - sf).max())
# karışım ağırlığı skordan görünmez: tepe civarında ve uçta
for p_ in ([-5.0, -5.0], [5.0, 5.0], [0.0, 0.0]):
    print(f"  skor(sigma=0) @ {p_} = {analitik_skor(np.array([p_]), 0.0)[0]}")
print("  Ağırlık değişince (0.2/0.8 -> 0.5/0.5) mod merkezindeki skor aynı kalır; yalnız ortadaki bölgede değişir.")


def langevin_np(skor_fn, x, adim, T, r):
    for _ in range(T):
        x = x + adim / 2 * skor_fn(x) + math.sqrt(adim) * r.standard_normal(x.shape)
    return x


def tavlanmis_np(skor_fn, x, sigmalar, eps, T, r, ara=False):
    kayit = []
    for sg_ in sigmalar:
        al = eps * sg_ ** 2 / sigmalar[-1] ** 2
        for _ in range(T):
            x = x + al / 2 * skor_fn(x, sg_) + math.sqrt(al) * r.standard_normal(x.shape)
        if ara:
            kayit.append(x.copy())
    return (x, kayit) if ara else x


def olcut(x, ref, r):
    """mod payı (x1+x2>0), baskın mod içi std, merkeze en yakın mesafe medyanı, dilimli W1."""
    pay = float(np.mean(x.sum(1) > 0))
    ust = x[x.sum(1) > 0]
    std = float(np.sqrt(((ust - MERKEZ[1]) ** 2).mean())) if len(ust) else float("nan")
    dmin = np.min(np.linalg.norm(x[:, None] - MERKEZ[None], axis=-1), axis=1)
    w1 = 0.0
    for _ in range(64):
        u = r.standard_normal(2); u /= np.linalg.norm(u)
        w1 += wasserstein_distance(x @ u, ref @ u)
    return pay, std, float(np.median(dmin)), w1 / 64


NS = 2000
ref = karisim_ornek(20000, np.random.default_rng(123))
print(f"referans (tam örnekleme): mod payı = {olcut(ref, ref, np.random.default_rng(5))[0]:.4f} (kuram 0.8)")

r1 = np.random.default_rng(10)
bas = r1.uniform(-8, 8, (NS, 2))
SONUC = {}
# (a) Langevin, makale ayarı: eps = 0.1, T = 1000, 1B... (2B) düzgün başlangıç
xL = langevin_np(lambda x: analitik_skor(x, 0.0), bas.copy(), 0.1, 1000, np.random.default_rng(11))
SONUC["Langevin (analitik, T=1000)"] = (xL, olcut(xL, ref, np.random.default_rng(5)))
# (b) Langevin uzun
xL2 = langevin_np(lambda x: analitik_skor(x, 0.0), bas.copy(), 0.1, 10000, np.random.default_rng(12))
SONUC["Langevin (analitik, T=10000)"] = (xL2, olcut(xL2, ref, np.random.default_rng(5)))
# (c) tavlanmış, analitik skor
L, S1, SL = 10, 10.0, 0.1
sigmalar = S1 * (SL / S1) ** (np.arange(L) / (L - 1))
EPS, T = 0.005, 100
print("\nsigma_i (geometrik, L=10):", np.round(sigmalar, 4))
print("alpha_i = eps sigma_i^2/sigma_L^2 (eps = 0.005):", np.round(EPS * sigmalar ** 2 / SL ** 2, 4))
print("oran sigma_i/sigma_{i+1} =", round(float(sigmalar[0] / sigmalar[1]), 4))
xA, ara = tavlanmis_np(analitik_skor, bas.copy(), sigmalar, EPS, T, np.random.default_rng(13), ara=True)
SONUC["Tavlanmış (analitik, 10x100)"] = (xA, olcut(xA, ref, np.random.default_rng(5)))
print("tavlanmış Langevin, analitik skor: düzey başına mod payı (kuram 0.8):")
for i, xi in enumerate(ara):
    c_ = 10.0 / math.sqrt(2 * (1 + sigmalar[i] ** 2))
    kuram_pay = AGIRLIK[1] * norm.cdf(c_) + AGIRLIK[0] * norm.cdf(-c_)
    print(f"   i = {i + 1:>2}  sigma = {sigmalar[i]:7.4f}  pay = {np.mean(xi.sum(1) > 0):.4f}  (q_sigma kuramı {kuram_pay:.4f})")
# (c2) adım sayısı ve düzey sayısı duyarlılığı (analitik skor)
print("duyarlılık (analitik skor, N = 2000): düzey sayısı L, düzey başına adım T -> mod payı")
for L2, T2 in ((10, 100), (10, 400), (20, 100), (20, 400)):
    sg2 = S1 * (SL / S1) ** (np.arange(L2) / (L2 - 1))
    x2 = tavlanmis_np(analitik_skor, bas.copy(), sg2, EPS, T2, np.random.default_rng(20 + L2 + T2))
    print(f"   L = {L2:>2}, T = {T2:>3}: mod payı = {np.mean(x2.sum(1) > 0):.4f}")
# (d) tek düzey, küçük gürültü: sigma_L ile (T=1000)
xK = langevin_np(lambda x: analitik_skor(x, SL), bas.copy(), 0.1, 1000, np.random.default_rng(14))
SONUC["Langevin, sigma=0.1 skoru"] = (xK, olcut(xK, ref, np.random.default_rng(5)))

# ====================================================================== 8. NCSN eğitimi
baslik("8. Skor ağı: gürültü giderici skor eşleme ile eğitim")


class SkorAgi(nn.Module):
    """s_theta(x, sigma) = f([x/5, ln sigma]) / sigma  (NCSN: çıktı sigma'ya bölünür)."""
    def __init__(self, gizli=256, derinlik=4):
        super().__init__()
        kat, g = [], 3
        for _ in range(derinlik):
            kat += [nn.Linear(g, gizli), nn.SiLU()]
            g = gizli
        kat.append(nn.Linear(g, 2))
        self.net = nn.Sequential(*kat)

    def forward(self, x, sigma):
        """x: (B,2), sigma: (B,) ya da skaler."""
        sigma = sigma.expand(x.shape[0]) if sigma.ndim == 0 else sigma
        girdi = torch.cat([x / 5.0, torch.log(sigma)[:, None]], dim=1)
        return self.net(girdi) / sigma[:, None]


SIG_T = torch.tensor(sigmalar, dtype=torch.float32)
ag = SkorAgi()
print(f"parametre sayısı: {sum(p.numel() for p in ag.parameters())}")
ADIM, B = 20000, 1024
opt = torch.optim.Adam(ag.parameters(), lr=1e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ADIM)
gt = torch.Generator().manual_seed(7)
kayip_dizi = np.zeros(ADIM)
t0 = time.perf_counter()
for it in range(ADIM):
    # karışım ağırlığı: P(k=1) = 0.8
    k = (torch.rand(B, generator=gt) < 0.8).long()
    x0 = torch.tensor(MERKEZ, dtype=torch.float32)[k] + torch.randn(B, 2, generator=gt)
    i = torch.randint(0, L, (B,), generator=gt)
    sg_b = SIG_T[i]
    z = torch.randn(B, 2, generator=gt)
    xt = x0 + sg_b[:, None] * z
    s = ag(xt, sg_b)
    # lambda(sigma) = sigma^2:  0.5 || sigma s + z ||^2   (NCSN (5)-(6))
    kayip = 0.5 * ((sg_b[:, None] * s + z) ** 2).sum(1).mean()
    opt.zero_grad(set_to_none=True)
    kayip.backward()
    opt.step()
    sch.step()
    kayip_dizi[it] = kayip.item()
    if (it + 1) % 4000 == 0:
        print(f"  adım {it + 1:>5}  son 500 adımın ortalama kaybı = {kayip_dizi[it - 499:it + 1].mean():.4f}")
sure = time.perf_counter() - t0
print(f"eğitim süresi: {sure:.1f} sn ({sure / ADIM * 1000:.2f} ms/adım)")
ag.eval()

# --- değerlendirme: öğrenilen skor / analitik skor
print("\nÖğrenilen skor ve analitik skor (sigma_i başına, taze örneklerle):")
print("  i   sigma   DSM(theta)  ESM(theta)  DSM-ESM  sabit    ESM(rastgele)  DSM-ESM(rastgele)  NMSE yüksek  NMSE düşük")
ag0 = SkorAgi()      # eğitilmemiş, rastgele ağ
tr = np.random.default_rng(99)
grid = tr.uniform(-8, 8, (20000, 2))
GRID_SONUC = []
for i, sg_ in enumerate(sigmalar):
    n = 200000
    x0 = karisim_ornek(n, tr)
    z = tr.standard_normal((n, 2))
    xt = x0 + sg_ * z
    xt_t = torch.tensor(xt, dtype=torch.float32)
    with torch.no_grad():
        s_th = ag(xt_t, torch.tensor(float(sg_))).numpy().astype(np.float64)
        s_0 = ag0(xt_t, torch.tensor(float(sg_))).numpy().astype(np.float64)
    s_dog = analitik_skor(xt, sg_)
    dsm = 0.5 * np.mean(np.sum((s_th + z / sg_) ** 2, axis=1))
    esm = 0.5 * np.mean(np.sum((s_th - s_dog) ** 2, axis=1))
    dsm0 = 0.5 * np.mean(np.sum((s_0 + z / sg_) ** 2, axis=1))
    esm0 = 0.5 * np.mean(np.sum((s_0 - s_dog) ** 2, axis=1))
    sabit_ = 0.5 * 2 / sg_ ** 2 - 0.5 * np.mean(np.sum(s_dog ** 2, axis=1))
    # yüksek / düşük yoğunluk bölgesi: uniform ızgara noktalarında normalleştirilmiş MSE
    lq = ln_q_2b(grid, sg_)
    dusuk = lq < np.log(1e-4 * np.exp(ln_q_2b(MERKEZ[1:2], sg_)[0]))
    yuksek = lq > np.log(0.1 * np.exp(ln_q_2b(MERKEZ[1:2], sg_)[0]))
    with torch.no_grad():
        s_gr = ag(torch.tensor(grid, dtype=torch.float32), torch.tensor(float(sg_))).numpy().astype(np.float64)
    sg_gr = analitik_skor(grid, sg_)

    def nmse(m):
        return float(np.sum((s_gr[m] - sg_gr[m]) ** 2) / np.sum(sg_gr[m] ** 2)) if m.sum() > 20 else float("nan")
    GRID_SONUC.append((nmse(yuksek), nmse(dusuk), int(yuksek.sum()), int(dusuk.sum())))
    print(f"  {i + 1:>2} {sg_:7.4f} {dsm:10.4f} {esm:10.5f} {dsm - esm:8.4f} {sabit_:8.4f} "
          f"{esm0:12.4f} {dsm0 - esm0:12.4f}   {GRID_SONUC[-1][0]:9.4f} {GRID_SONUC[-1][1]:10.4f}")
print("  (DSM - ESM sütunu sabit sütununa eşittir: ağdan bağımsız; rastgele ağda da aynı sabit.)")
print("  NMSE = sum||s_theta - s||^2 / sum||s||^2 ızgara [-8,8]^2; yüksek: q >= 0.1 tepe, düşük: q < 1e-4 tepe.")
print("  Izgara noktası sayıları (yüksek, düşük):", [(g[2], g[3]) for g in GRID_SONUC])

# ====================================================================== 9. örnekleme (öğrenilen)
baslik("9. Tavlanmış Langevin (öğrenilen skor) ve tüm yöntemlerin karşılaştırması")


def skor_agi_np(x, sigma):
    with torch.no_grad():
        return ag(torch.tensor(x, dtype=torch.float32), torch.tensor(float(sigma))).numpy().astype(np.float64)


xN, araN = tavlanmis_np(skor_agi_np, bas.copy(), sigmalar, EPS, T, np.random.default_rng(15), ara=True)
SONUC["Tavlanmış (öğrenilen, 10x100)"] = (xN, olcut(xN, ref, np.random.default_rng(5)))
print("tavlanmış Langevin, öğrenilen skor: düzey başına mod payı:")
for i, xi in enumerate(araN):
    print(f"   i = {i + 1:>2}  sigma = {sigmalar[i]:7.4f}  pay = {np.mean(xi.sum(1) > 0):.4f}")
# tek düzeyli Langevin, öğrenilen skorla sigma_L = 0.1
xNK = langevin_np(lambda x: skor_agi_np(x, SL), bas.copy(), 0.1, 1000, np.random.default_rng(16))
SONUC["Langevin (öğrenilen, sigma=0.1, T=1000)"] = (xNK, olcut(xNK, ref, np.random.default_rng(5)))
print(f"\nN = {NS} zincir, düzgün başlangıç [-8,8]^2. Mod payı kuramı 0.8, standart hata ≈ {math.sqrt(0.16 / NS):.4f}")
print(f"{'yöntem':<44}{'mod payı':>9}{'mod içi std':>12}{'medyan dmin':>12}{'dilimli W1':>11}")
print(f"{'tam örnekleme (referans, 20000)':<44}{olcut(ref, ref, np.random.default_rng(5))[0]:9.4f}"
      f"{olcut(ref, ref, np.random.default_rng(5))[1]:12.4f}{olcut(ref, ref, np.random.default_rng(5))[2]:12.4f}{0.0:11.4f}")
for ad, (xx, (pay, std, dm, w1)) in SONUC.items():
    print(f"{ad:<44}{pay:9.4f}{std:12.4f}{dm:12.4f}{w1:11.4f}")

# ====================================================================== şekiller
# Şekil 1: skor alanı, analitik ve öğrenilen
fig, eks = plt.subplots(1, 3, figsize=(15, 4.8))
gx = np.linspace(-9, 9, 19)
GX, GY = np.meshgrid(gx, gx)
P = np.stack([GX.ravel(), GY.ravel()], 1)
for ax, idx in zip(eks, (3, 6, 9)):
    sg_ = sigmalar[idx]
    dog = analitik_skor(P, sg_)
    og = skor_agi_np(P, sg_)
    lim = 12
    xx, yy = np.meshgrid(np.linspace(-lim, lim, 120), np.linspace(-lim, lim, 120))
    q = np.exp(ln_q_2b(np.stack([xx.ravel(), yy.ravel()], 1), sg_)).reshape(xx.shape)
    ax.contourf(xx, yy, q, levels=12, cmap="Oranges", alpha=0.6)
    # okları normalleştir (yön), uzunluk log ölçekli
    for v, ren, ad in ((dog, "tab:blue", "analitik"), (og, "tab:red", "öğrenilen")):
        n = np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
        L_ = np.log1p(n * max(sg_, 0.3))
        ax.quiver(P[:, 0], P[:, 1], (v / n * L_)[:, 0], (v / n * L_)[:, 1], color=ren, angles="xy",
                  scale_units="xy", scale=1.6, width=0.003, alpha=0.8, label=ad)
    ax.set_title(f"sigma_{idx + 1} = {sg_:.3f}")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
eks[0].legend(loc="upper left")
fig.suptitle("Skor alanı: analitik (mavi) ve öğrenilen (kırmızı); turuncu = q_sigma yoğunluğu; ok yönü gerçek, uzunluk log ölçekli")
fig.tight_layout()
fig.savefig(CIKTI / "0010_skor_alani.png", dpi=110)
plt.close(fig)

# Şekil 2: örnekler
fig, eks = plt.subplots(1, 4, figsize=(17, 4.4))
paneller = [("Tam örnekleme", ref[:NS]),
            ("Langevin (analitik skor, T=1000)", SONUC["Langevin (analitik, T=1000)"][0]),
            ("Tavlanmış Langevin (analitik skor)", SONUC["Tavlanmış (analitik, 10x100)"][0]),
            ("Tavlanmış Langevin (öğrenilen skor)", SONUC["Tavlanmış (öğrenilen, 10x100)"][0])]
for ax, (ad, xx) in zip(eks, paneller):
    ax.scatter(xx[:, 0], xx[:, 1], s=3, alpha=0.5)
    ax.set_xlim(-10, 10); ax.set_ylim(-10, 10); ax.set_aspect("equal")
    ax.set_title(f"{ad}\nmod payı = {np.mean(xx.sum(1) > 0):.3f} (kuram 0.8)", fontsize=9)
fig.tight_layout()
fig.savefig(CIKTI / "0010_ornekler.png", dpi=110)
plt.close(fig)

# Şekil 3: eğitim kaybı ve hata
fig, eks = plt.subplots(1, 2, figsize=(11, 4.2))
yum = np.convolve(kayip_dizi, np.ones(200) / 200, mode="valid")
eks[0].plot(yum)
eks[0].set_xlabel("adım"); eks[0].set_ylabel("DSM kaybı (lambda = sigma^2), 200 adım ortalaması")
eks[0].set_title("Eğitim kaybı: yatay taban sıfır değildir")
sy = [g[0] for g in GRID_SONUC]; sd = [g[1] for g in GRID_SONUC]
eks[1].semilogy(sigmalar, sy, "o-", label="yüksek yoğunluk")
eks[1].semilogy(sigmalar, sd, "s-", label="düşük yoğunluk")
eks[1].set_xscale("log"); eks[1].set_xlabel("sigma"); eks[1].set_ylabel("NMSE (skor hatası)")
eks[1].legend(); eks[1].set_title("Skor hatası: düşük yoğunlukta büyük")
fig.tight_layout()
fig.savefig(CIKTI / "0010_hata_sigma.png", dpi=110)
plt.close(fig)
print("\nşekiller: 0010_skor_alani.png, 0010_ornekler.png, 0010_hata_sigma.png")
