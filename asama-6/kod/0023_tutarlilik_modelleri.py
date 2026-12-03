"""Ders 0023 — Tutarlılık modelleri ve tek adımlı üretim (2B halka verisi, çözümlü öğretmen).

Bölümler:
  1. Elle örnek (1B Gauss, çözümlü öğretmen): parametreleme, CD ve CT çifti, öz-tutarlılık.
  2. Sınır koşulu: c_skip(eps) = 1, c_out(eps) = 0; EDM'nin özgün c_skip'i neden yetmez.
  3. Öğretmen (çözümlü Gauss karışımı skoru) ve damıtmasız PF-ODE örnekleyicileri (taban).
  4. Sürekli zaman: TrigFlow ve torch.func.jvp ile tutarlılık fonksiyonunun toplam türevi = 0.
  5. Tutarlılık damıtması (CD) ve tutarlılık eğitimi (CT): L2, Pseudo-Huber, N(k) takvimi; 1 ve 2 adım.
  6. LCM'nin "adım atlama" (skipping-step) hilesi: k = 1, 5, 20.
  7. MeanFlow: özdeşlik denetimi (jvp, float64) ve 2B eğitimi; 1 ve 2 adım.
  8. Özet tablo ve şekiller.
Yalnız CPU (küçük MLP'ler); tohum sabit. Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0023_tutarlilik_modelleri.py > asama-6/kod/cikti/0023_cikti.txt
Not: Ders 0022'nin betiği içe aktarılınca bütün eğitimi yeniden koşar (main koruması yok); bu yüzden
veri, ölçüt ve çözümlü öğretmen işlevleri burada aynı tanımla yeniden yazıldı (aynı tohum, aynı değerlendirme kümesi).
"""
import copy
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.func import jvp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
T0 = time.time()
torch.set_num_threads(4)
HIZ = float(os.environ.get("D23_HIZ", "1"))     # deneme için adım çarpanı; derste 1


def baslik(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)


# ---------------------------------------------------------------- veri ve ölçüt (Ders 22 ile aynı)
K, YARICAP, SD = 8, 2.0, 0.15
ACI = 2 * math.pi * torch.arange(K) / K
MERKEZ = YARICAP * torch.stack([torch.cos(ACI), torch.sin(ACI)], 1)


def veri(n, g=None):
    k = torch.randint(0, K, (n,), generator=g)
    return MERKEZ[k] + SD * torch.randn(n, 2, generator=g), k


G_EV = torch.Generator().manual_seed(123)
Z_EV = torch.randn(20000, 2, generator=G_EV)
X_EV, _ = veri(20000, G_EV)
YON = torch.randn(128, 2, generator=G_EV)
YON = YON / YON.norm(dim=1, keepdim=True)
G_VA = torch.Generator().manual_seed(321)         # τ_1 seçimi için ayrı doğrulama kümesi
Z_VA = torch.randn(10000, 2, generator=G_VA)
X_VA, _ = veri(10000, G_VA)


def sw1(a, b):
    pa, pb = (a @ YON.T).sort(0).values, (b @ YON.T).sort(0).values
    return (pa - pb).abs().mean().item()


def mod_olcut(x):
    d = torch.cdist(x, MERKEZ)
    k = d.argmin(1)
    kal = (d.min(1).values <= 3 * SD).float().mean().item()
    p = torch.bincount(k, minlength=K).float() / len(x)
    return kal, 0.5 * (p - 1.0 / K).abs().sum().item(), int((p > 0.02).sum())


def rapor(ad, x):
    kal, tv, nm = mod_olcut(x)
    return f"{ad:<40} SW1 = {sw1(x, X_EV):.4f}  kaliteli = {kal:.4f}  mod TV = {tv:.4f}  mod sayısı = {nm}"


# ---------------------------------------------------------------- zaman ayarları (makale Ek C)
TMAX, EPS, RHO, SIGD = 8.0, 0.002, 7.0, 1.5   # T, epsilon, rho (Karras), sigma_data (halka std ~ 1,42)


def karras(N):
    """t_i = (eps^(1/rho) + (i-1)/(N-1) (T^(1/rho) - eps^(1/rho)))^rho, i = 1..N (makale §4)."""
    i = torch.arange(N, dtype=torch.float32)
    return (EPS ** (1 / RHO) + i / (N - 1) * (TMAX ** (1 / RHO) - EPS ** (1 / RHO))) ** RHO


def c_skip(t, eps=EPS):
    return SIGD ** 2 / ((t - eps) ** 2 + SIGD ** 2)


def c_out(t, eps=EPS):
    return SIGD * (t - eps) / torch.sqrt(SIGD ** 2 + t ** 2)


def c_skip_edm(t):
    return SIGD ** 2 / (t ** 2 + SIGD ** 2)


# ---------------------------------------------------------------- çözümlü öğretmen
def D_ogretmen(x, t):
    """Çözümlü E[x_0 | x_t] (x_t = x_0 + t z, Karras gösterimi): Gauss karışımı sonsal ortalaması."""
    t = t.reshape(-1, 1) if t.dim() else t
    v = SD ** 2 + t ** 2
    d2 = ((x[:, None, :] - MERKEZ[None]) ** 2).sum(-1)
    tt = t.reshape(-1, 1) if t.dim() else t
    r = torch.softmax(-0.5 * d2 / (v if v.dim() == 0 else v.reshape(-1, 1)), dim=1)
    vv = v if v.dim() == 0 else v.reshape(-1, 1, 1)
    m = MERKEZ[None] + (SD ** 2 / vv) * (x[:, None, :] - MERKEZ[None])
    return (r[..., None] * m).sum(1)


def pf_hiz(x, t):
    """Deneysel PF-ODE (3): dx/dt = -t s(x, t) = (x - D(x, t)) / t."""
    t = t.expand(x.shape[0]) if t.dim() == 0 else t
    return (x - D_ogretmen(x, t)) / t[:, None]


@torch.no_grad()
def pf_euler(x, N):
    ts = karras(N).flip(0)
    for i in range(N - 1):
        x = x + (ts[i + 1] - ts[i]) * pf_hiz(x, ts[i])
    return x


@torch.no_grad()
def pf_heun(x, N):
    ts = karras(N).flip(0)
    for i in range(N - 1):
        d1 = pf_hiz(x, ts[i])
        xe = x + (ts[i + 1] - ts[i]) * d1
        d2 = pf_hiz(xe, ts[i + 1])
        x = x + (ts[i + 1] - ts[i]) * 0.5 * (d1 + d2)
    return x


# ================================================================ 1. elle örnek
baslik("1. Elle örnek (1B, veri N(1; 0,5^2), sigma_data = 0,5, eps = 0,002)")
MU1, S1, SD1 = 1.0, 0.5, 0.5
tn1, tn0 = 1.0, 0.5            # t_{n+1}, t_n
xv, zv = 1.3, 0.8               # veri noktası ve gürültü


def D1(x, t):
    return MU1 + S1 ** 2 / (S1 ** 2 + t ** 2) * (x - MU1)


def fstar(x, t, eps=EPS):
    """Tam tutarlılık fonksiyonu: x_t -> x_eps (PF-ODE yörüngesi standartlaşmış koordinatı korur)."""
    return MU1 + (x - MU1) * math.sqrt(S1 ** 2 + eps ** 2) / math.sqrt(S1 ** 2 + t ** 2)


def yorunge(x, t0, t1):
    return MU1 + (x - MU1) * math.sqrt(S1 ** 2 + t1 ** 2) / math.sqrt(S1 ** 2 + t0 ** 2)


def cs1(t):
    return SD1 ** 2 / ((t - EPS) ** 2 + SD1 ** 2)


def co1(t):
    return SD1 * (t - EPS) / math.sqrt(SD1 ** 2 + t ** 2)


print(f"c_skip(1) = {cs1(1.0):.6f}  c_out(1) = {co1(1.0):.6f}  c_skip(0,5) = {cs1(0.5):.6f}  c_out(0,5) = {co1(0.5):.6f}")
print(f"c_skip(eps) = {cs1(EPS):.6f}  c_out(eps) = {co1(EPS):.6f}")
Fh = 0.4
print(f"varsayımsal F = {Fh}: f(2,1; t=1) = c_skip*2,1 + c_out*F = {cs1(1.0) * 2.1 + co1(1.0) * Fh:.6f}")
xn1 = xv + tn1 * zv
print(f"x_(t_n+1) = x + t_(n+1) z = {xn1:.6f}")
Dn1 = D1(xn1, tn1)
print(f"öğretmen D(x_(n+1), t_(n+1)) = {Dn1:.6f}   skor s = (D - x)/t^2 = {(Dn1 - xn1) / tn1 ** 2:.6f}")
xh = xn1 + (tn0 - tn1) * (xn1 - Dn1) / tn1
print(f"Euler (6): x^_tn = x_(n+1) + (t_n - t_(n+1)) (x_(n+1) - D)/t_(n+1) = {xh:.6f}")
xt_tam = yorunge(xn1, tn1, tn0)
print(f"aynı yörüngenin t_n noktası (tam) = {xt_tam:.6f}   Euler hatası = {xh - xt_tam:.6f}")
print(f"f*(x_(n+1), t_(n+1)) = {fstar(xn1, tn1):.6f}   f*(x^_tn, t_n) = {fstar(xh, tn0):.6f}   f*(tam nokta, t_n) = {fstar(xt_tam, tn0):.6f}")
print(f"CD kaybı (L2, F = tam f*): ||f*(x_(n+1)) - f*(x^_tn)||^2 = {(fstar(xn1, tn1) - fstar(xh, tn0)) ** 2:.3e}")
xct = xv + tn0 * zv
print(f"CT çifti: x_(t_n+1) = {xn1:.6f}  x_(t_n) = x + t_n z = {xct:.6f}  f*(x_(t_n)) = {fstar(xct, tn0):.6f}")
# CT'nin skor tahmini: -(x_t - x)/t^2 koşullu beklentisi = skor (Lemma 1)
xs = 2.1
skor_tam = -(xs - MU1) / (S1 ** 2 + tn1 ** 2)
x_sonsal = MU1 + S1 ** 2 / (S1 ** 2 + tn1 ** 2) * (xs - MU1)
print(f"Lemma 1: skor(2,1; t=1) = {skor_tam:.6f}   -(x_t - E[x|x_t])/t^2 = {-(xs - x_sonsal) / tn1 ** 2:.6f}")
sn = 5
gm = torch.Generator().manual_seed(11)
xm = MU1 + S1 * torch.randn(4_000_000, generator=gm, dtype=torch.float64)
xtm = xm + tn1 * torch.randn(4_000_000, generator=gm, dtype=torch.float64)
sel = (xtm - xs).abs() < 0.01
print(f"Lemma 1, Monte Carlo ({int(sel.sum())} örnek, |x_t - 2,1| < 0,01): E[-(x_t - x)/t^2 | x_t] = {(-(xtm[sel] - xm[sel]) / tn1 ** 2).mean().item():.4f}")
print(f"N(k) takvimi (s0 = 2, s1 = 150, K = 1000): " + ", ".join(
    f"k = {k}: N = {math.ceil(math.sqrt(k / 1000 * ((150 + 1) ** 2 - 2 ** 2) + 2 ** 2) - 1) + 1}" for k in (0, 250, 500, 1000)))
print(f"mu(k) (mu0 = 0,9): " + ", ".join(
    f"k = {k}: {math.exp(2 * math.log(0.9) / (math.ceil(math.sqrt(k / 1000 * ((150 + 1) ** 2 - 2 ** 2) + 2 ** 2) - 1) + 1)):.6f}"
    for k in (0, 250, 500, 1000)))

# ================================================================ 2. sınır koşulu
baslik("2. Sınır koşulu f(x, eps) = x")
tt = torch.tensor([EPS, 0.01, 0.1, 1.0, 8.0])
print("t           :", " ".join(f"{v:10.4f}" for v in tt.tolist()))
print("c_skip (mod):", " ".join(f"{v:10.6f}" for v in c_skip(tt).tolist()))
print("c_out  (mod):", " ".join(f"{v:10.6f}" for v in c_out(tt).tolist()))
print("c_skip (EDM):", " ".join(f"{v:10.6f}" for v in c_skip_edm(tt).tolist()))
print(f"EDM c_skip(eps) = {c_skip_edm(torch.tensor(EPS)).item():.9f} (1 değil: sınır koşulu bozulur); modifiye c_skip(eps) = {c_skip(torch.tensor(EPS)).item():.9f}")


# ---------------------------------------------------------------- tutarlılık modeli
def ozellik(t, kuvvet=5):
    c = 0.25 * torch.log(t)
    fr = (2.0 ** torch.arange(kuvvet)) * math.pi
    return torch.cat([c[:, None], torch.sin(c[:, None] * fr), torch.cos(c[:, None] * fr)], 1)


class CM(nn.Module):
    """f_theta(x, t) = c_skip(t) x + c_out(t) F_theta(c_in x, t)   (makale (5), Ek C)."""

    def __init__(self, h=128, L=3):
        super().__init__()
        kat, g = [], 2 + 11
        for _ in range(L):
            kat += [nn.Linear(g, h), nn.SiLU()]
            g = h
        kat += [nn.Linear(h, 2)]
        self.F = nn.Sequential(*kat)

    def forward(self, x, t):
        t = t.expand(x.shape[0]) if t.dim() == 0 else t
        cin = 1.0 / torch.sqrt(t ** 2 + SIGD ** 2)
        Fv = self.F(torch.cat([x * cin[:, None], ozellik(t)], 1))
        return c_skip(t)[:, None] * x + c_out(t)[:, None] * Fv


torch.manual_seed(0)
cm_deneme = CM()
xk = torch.randn(5, 2) * 3
e = cm_deneme(xk, torch.full((5,), EPS))
print(f"f_theta(x, eps) - x: en büyük mutlak fark = {(e - xk).abs().max().item():.1e} (rastgele ağırlıklı ağ, 5 nokta)")
print(f"parametre sayısı: {sum(p.numel() for p in cm_deneme.parameters())}")

# ================================================================ 3. öğretmen ve taban
baslik("3. Çözümlü öğretmenle damıtmasız PF-ODE örnekleyicileri (taban)")
G_B = torch.Generator().manual_seed(124)
X_B, _ = veri(20000, G_B)
print(rapor("veri (ikinci örnek, taban)", X_B))
ZT = Z_EV * TMAX
for N in (80, 40):
    print(rapor(f"Heun, N = {N} ({2 * (N - 1)} NFE)", pf_heun(ZT.clone(), N)))
for N in (2, 3, 5, 9, 18, 40):
    print(rapor(f"Euler, {N - 1} adım ({N - 1} NFE)", pf_euler(ZT.clone(), N)))


# ================================================================ 4. sürekli zaman: TrigFlow ve jvp
baslik("4. TrigFlow ve jvp: f*'ın PF-ODE boyunca toplam türevi (float64)")
MU4, S4, SD4 = 1.0, 0.5, 0.5       # veri N(1; 0,5^2); sigma_d = 0,5
d64 = torch.float64


def m_t(t):
    return torch.cos(t) * MU4


def V_t(t):
    return torch.cos(t) ** 2 * S4 ** 2 + torch.sin(t) ** 2 * SD4 ** 2


def v_trig(x, t):
    """Marjinal TrigFlow hızı dx/dt: standartlaşmış koordinat (x - m)/sqrt(V) sabit."""
    dm = -torch.sin(t) * MU4
    dV = 2 * torch.cos(t) * (-torch.sin(t)) * S4 ** 2 + 2 * torch.sin(t) * torch.cos(t) * SD4 ** 2
    return dm + dV / (2 * V_t(t)) * (x - m_t(t))


def f_trig(x, t):
    """Tam tutarlılık fonksiyonu: t'den 0'a (x_0 = m_0 + sqrt(V_0) c, V_0 = S4^2)."""
    return MU4 + (x - m_t(t)) * S4 / torch.sqrt(V_t(t))


x4 = torch.tensor([2.1], dtype=d64)
for tv in (0.3, 0.8, 1.2):
    t4 = torch.tensor(tv, dtype=d64)
    f_deg, df = jvp(lambda x, t: f_trig(x, t), (x4, t4), (v_trig(x4, t4), torch.ones((), dtype=d64)))
    print(f"t = {tv}: f*(x_t, t) = {f_deg.item():.12f}   df*/dt (jvp, teğet (v, 1)) = {df.item():.3e}")
_, df_yanlis = jvp(lambda x, t: f_trig(x, t), (x4, torch.tensor(0.8, dtype=d64)),
                   (v_trig(x4, torch.tensor(0.8, dtype=d64)) + 0.1, torch.ones((), dtype=d64)))
print(f"kontrol: yanlış teğet (v + 0,1, 1) ile df*/dt = {df_yanlis.item():.6f} (sıfırdan farklı)")
# aynı yörüngede f* sabit mi? RK4 ile x_t yürüt
t_a = torch.tensor(1.2, dtype=d64)
x_y = torch.tensor([2.1], dtype=d64)
f_ilk = f_trig(x_y, t_a).item()
h = -0.001
tcur = 1.2
for _ in range(1200):
    tc = torch.tensor(tcur, dtype=d64)
    k1 = v_trig(x_y, tc)
    k2 = v_trig(x_y + 0.5 * h * k1, tc + 0.5 * h)
    k3 = v_trig(x_y + 0.5 * h * k2, tc + 0.5 * h)
    k4 = v_trig(x_y + h * k3, tc + h)
    x_y = x_y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    tcur += h
print(f"RK4 ile t = 1,2 -> 0: x_0 = {x_y.item():.10f}   f*(x_1,2, 1,2) = {f_ilk:.10f}   fark = {abs(x_y.item() - f_ilk):.2e}")
# TrigFlow: f(x_t,t) = cos t x_t - sin t v  ->  x_0 (v = cos t z - sin t x_0, sigma_d = 1 örneği)
x0_, z_ = torch.tensor([0.7], dtype=d64), torch.tensor([-1.1], dtype=d64)
for tv in (0.4, 1.0):
    t_ = torch.tensor(tv, dtype=d64)
    xt_ = torch.cos(t_) * x0_ + torch.sin(t_) * z_
    v_ = torch.cos(t_) * z_ - torch.sin(t_) * x0_
    print(f"TrigFlow t = {tv}: cos t x_t - sin t v = {(torch.cos(t_) * xt_ - torch.sin(t_) * v_).item():.12f}  (x_0 = {x0_.item()})")


# ================================================================ 5. CD ve CT
def mesafe(a, b, tur):
    """d(x, y): 'l2' = ||x - y||^2; 'ph' = Pseudo-Huber sqrt(||x - y||^2 + c^2) - c (c = 0,03)."""
    q = ((a - b) ** 2).sum(1)
    if tur == "l2":
        return q
    c = 0.03
    return torch.sqrt(q + c * c) - c


def N_of_k(k, Kt, s0=2, s1=150):
    return math.ceil(math.sqrt(k / Kt * ((s1 + 1) ** 2 - s0 ** 2) + s0 ** 2) - 1) + 1


def mu_of_k(k, Kt, mu0=0.9, s0=2):
    return math.exp(s0 * math.log(mu0) / N_of_k(k, Kt))


@torch.no_grad()
def cm_ornekle(f, z, taus, g):
    """Algoritma 1: x <- f(x_T, T); her tau için x <- f(x + sqrt(tau^2 - eps^2) z, tau)."""
    x = f(z * TMAX, torch.tensor(TMAX))
    for tau in taus:
        x = f(x + math.sqrt(tau ** 2 - EPS ** 2) * torch.randn(x.shape, generator=g), torch.tensor(float(tau)))
    return x


def egit(mod, adim, N=18, k_atla=1, mu=0.95, takvim=False, d="l2", lr=1e-3, tohum=0, kayit=None, bs=512):
    """mod: 'cd' (Euler öğretmenli, makale Alg. 2) ya da 'ct' (öğretmensiz, Alg. 3)."""
    torch.manual_seed(tohum)
    on = CM()
    hedef = copy.deepcopy(on)
    for p in hedef.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(on.parameters(), lr=lr)
    son = 0.0
    izlek = []
    for it in range(adim):
        for gp in opt.param_groups:
            gp["lr"] = lr * (1 - it / adim)
        Nk = N_of_k(it, adim) if takvim else N
        muk = mu_of_k(it, adim) if takvim else mu
        ts = karras(Nk)
        n = torch.randint(0, Nk - k_atla, (bs,))                  # 0-tabanlı: t_n = ts[n], t_{n+k} = ts[n+k]
        x, _ = veri(bs)
        z = torch.randn(bs, 2)
        t_hi, t_lo = ts[n + k_atla], ts[n]
        if mod == "cd":
            xhi = x + t_hi[:, None] * z
            with torch.no_grad():
                xhat = xhi + (t_lo - t_hi)[:, None] * pf_hiz(xhi, t_hi)          # Euler (6), k adım tek solver adımı
                tgt = hedef(xhat, t_lo)
        else:
            xhi = x + t_hi[:, None] * z
            with torch.no_grad():
                tgt = hedef(x + t_lo[:, None] * z, t_lo)
        kayip = mesafe(on(xhi, t_hi), tgt, d).mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
        with torch.no_grad():
            for pt, po in zip(hedef.parameters(), on.parameters()):
                pt.mul_(muk).add_(po, alpha=1 - muk)
        son = kayip.item()
        if kayit is not None and (it + 1) % kayit[0] == 0:
            xs = cm_ornekle(on, Z_VA, [], torch.Generator().manual_seed(1))
            izlek.append((it + 1, sw1(xs, X_VA)))
    return on, son, izlek


def tau_sec(f, adaylar):
    en, en_t = 1e9, None
    for tau in adaylar:
        x = cm_ornekle(f, Z_VA, [tau], torch.Generator().manual_seed(2))
        s = sw1(x, X_VA)
        if s < en:
            en, en_t = s, tau
    return en_t


def tam_rapor(ad, f, sonuc):
    x1 = cm_ornekle(f, Z_EV, [], torch.Generator().manual_seed(7))
    tau = tau_sec(f, (0.5, 1.0, 2.0, 3.0))
    x2 = cm_ornekle(f, Z_EV, [tau], torch.Generator().manual_seed(7))
    print(rapor(f"{ad}, 1 adım", x1))
    print(rapor(f"{ad}, 2 adım (tau_1 = {tau})", x2))
    sonuc[ad] = (x1, x2, sw1(x1, X_EV), sw1(x2, X_EV))
    return x1, x2


SONUC = {}
ADIM = int(6000 * HIZ)          # CD
ADIM_CT = int(9000 * HIZ)       # CT daha yavaş yakınsar

baslik("5a. Tutarlılık damıtması (CD): çözümlü öğretmen, N = 18, Euler, mu = 0,95, d = L2")
t_ = time.time()
cd_l2, kay, _ = egit("cd", ADIM, N=18, mu=0.95, d="l2")
print(f"son kayıp {kay:.3e}  ({time.time() - t_:.0f} sn)")
tam_rapor("CD (L2)", cd_l2, SONUC)

baslik("5b. CD, Pseudo-Huber uzaklığı")
t_ = time.time()
cd_ph, kay, _ = egit("cd", ADIM, N=18, mu=0.95, d="ph")
print(f"son kayıp {kay:.3e}  ({time.time() - t_:.0f} sn)")
tam_rapor("CD (Pseudo-Huber)", cd_ph, SONUC)

baslik("5c. Tutarlılık eğitimi (CT): öğretmensiz; N(k) ve mu(k) takvimi (s0 = 2, s1 = 150, mu0 = 0,9)")
t_ = time.time()
ct_l2, kay, _ = egit("ct", ADIM_CT, takvim=True, d="l2")
print(f"son kayıp {kay:.3e}  ({time.time() - t_:.0f} sn)")
tam_rapor("CT (L2, takvimli)", ct_l2, SONUC)

t_ = time.time()
ct_ph, kay, _ = egit("ct", ADIM_CT, takvim=True, d="ph")
print(f"son kayıp {kay:.3e}  ({time.time() - t_:.0f} sn)")
tam_rapor("CT (Pseudo-Huber, takvimli)", ct_ph, SONUC)

baslik("5d. CT ablasyonu: takvimsiz, N = 150 sabit (mu = exp(2 ln 0,9 / N))")
for Nsb in (150,):
    t_ = time.time()
    m_, kay, _ = egit("ct", ADIM_CT, N=Nsb, mu=math.exp(2 * math.log(0.9) / Nsb), d="l2")
    print(f"son kayıp {kay:.3e}  ({time.time() - t_:.0f} sn)")
    tam_rapor(f"CT (L2, N = {Nsb} sabit)", m_, SONUC)

baslik("5e. Öz-tutarlılık: aynı PF-ODE yörüngesinde f(x_t, t) yayılımı")
with torch.no_grad():
    xT = Z_EV[:2000] * TMAX
    ts_y = karras(40).flip(0)
    yol = [xT]
    xc = xT
    for i in range(39):
        d1 = pf_hiz(xc, ts_y[i])
        xe = xc + (ts_y[i + 1] - ts_y[i]) * d1
        d2 = pf_hiz(xe, ts_y[i + 1])
        xc = xc + (ts_y[i + 1] - ts_y[i]) * 0.5 * (d1 + d2)
        yol.append(xc)
    sec = [0, 10, 20, 30, 36]
    for ad, f in (("CD (L2)", cd_l2), ("CT (L2, takvimli)", ct_l2)):
        fv = torch.stack([f(yol[j], ts_y[j]) for j in sec])          # (5, n, 2)
        sap = (fv - fv.mean(0, keepdim=True)).norm(dim=-1).mean().item()
        ref = torch.stack([yol[j] for j in sec])
        sap_x = (ref - ref.mean(0, keepdim=True)).norm(dim=-1).mean().item()
        print(f"{ad}: yörünge boyunca f çıktısı ortalama yayılım = {sap:.4f}   (ham x_t için {sap_x:.4f})   t = " +
              ", ".join(f"{ts_y[j]:.3f}" for j in sec))

# ================================================================ 6. LCM: adım atlama
baslik("6. LCM adım atlama (skipping-step): CD, N = 100, k = 1, 5, 20; tek solver adımı t_(n+k) -> t_n")
LCM_ADIM = int(2500 * HIZ)
izler = {}
for ka in (1, 5, 20):
    t_ = time.time()
    m_, kay, iz = egit("cd", LCM_ADIM, N=100, k_atla=ka, mu=0.95, d="l2", kayit=(500, 0), tohum=1)
    izler[ka] = iz
    x1 = cm_ornekle(m_, Z_EV, [], torch.Generator().manual_seed(7))
    print(rapor(f"CD N = 100, k = {ka}, 1 adım", x1) + f"  ({time.time() - t_:.0f} sn)")
    print("  doğrulama SW1 (her 500 adım): " + ", ".join(f"{a}: {b:.4f}" for a, b in iz))
    SONUC[f"LCM k={ka}"] = (x1, None, sw1(x1, X_EV), None)

# ================================================================ 7. MeanFlow
baslik("7a. MeanFlow özdeşliği (float64): u = v - (t - r) (v d_z u + d_t u), Gauss verisiyle çözümlü")
MU7, S7 = 1.0, 0.5


def m7(t):
    return (1 - t) * MU7


def V7(t):
    return (1 - t) ** 2 * S7 ** 2 + t ** 2


def v7(z, t):
    """Marjinal hız E[eps - x | z_t] (z_t = (1-t) x + t eps, t = 1 gürültü)."""
    return (t - (1 - t) * S7 ** 2) / V7(t) * (z - m7(t)) - MU7


def z_gec(z, t, r):
    """Tam akış: z_t -> z_r (standartlaşmış koordinat sabit)."""
    return m7(r) + (z - m7(t)) * torch.sqrt(V7(r) / V7(t))


def u7(z, r, t):
    """Tam ortalama hız: u = (z_t - z_r)/(t - r)."""
    return (z - z_gec(z, t, r)) / (t - r)


z7 = torch.tensor([0.9], dtype=d64)
for (rv, tv) in ((0.0, 1.0), (0.2, 0.7), (0.5, 0.9)):
    r7, t7 = torch.tensor(rv, dtype=d64), torch.tensor(tv, dtype=d64)
    u_, du_ = jvp(u7, (z7, r7, t7), (v7(z7, t7), torch.zeros((), dtype=d64), torch.ones((), dtype=d64)))
    hedef_u = v7(z7, t7) - (t7 - r7) * du_
    # sayısal integral: (1/(t - r)) int_r^t v(z_tau, tau) dtau, z_tau tam akış
    taus = torch.linspace(rv, tv, 20001, dtype=d64)
    vs = torch.stack([v7(z_gec(z7, t7, ta), ta) for ta in taus])
    integ = torch.trapezoid(vs[:, 0], taus) / (tv - rv)
    print(f"(r, t) = ({rv}, {tv}): u* = {u_.item():.10f}  integral/(t-r) = {integ.item():.10f}  "
          f"v - (t-r) jvp = {hedef_u.item():.10f}  özdeşlik kalanı = {abs(u_.item() - hedef_u.item()):.2e}")
print(f"r = t sınırı: u(z, t, t) = v(z, t): u7 limit (r = 0,5, t = 0,5+1e-6) = {u7(z7, torch.tensor(0.5, dtype=d64), torch.tensor(0.5 + 1e-6, dtype=d64)).item():.8f}  "
      f"v = {v7(z7, torch.tensor(0.5, dtype=d64)).item():.8f}")
# çözümlü ortalama hızla tek adım: z_0 = z_1 - u(z_1, 0, 1)
z1 = torch.tensor([0.9], dtype=d64)
print(f"tek adım z_0 = z_1 - 1 * u*(z_1, 0, 1) = {(z1 - u7(z1, torch.tensor(0.0, dtype=d64), torch.tensor(1.0, dtype=d64))).item():.10f}"
      f"   tam akış z_0 = {z_gec(z1, torch.tensor(1.0, dtype=d64), torch.tensor(0.0, dtype=d64)).item():.10f}")
v1 = v7(z1, torch.tensor(1.0, dtype=d64))
print(f"anlık hız v(z_1, 1) = {v1.item():.10f}   akış eşleme tek Euler adımı z_0 = z_1 - v = {(z1 - v1).item():.10f}   (tam: 1.45)")


def fr13(t):
    fr = (2.0 ** torch.arange(6)) * math.pi
    return torch.cat([t[:, None], torch.sin(t[:, None] * fr), torch.cos(t[:, None] * fr)], 1)


class MF(nn.Module):
    """u_theta(z, r, t): ortalama hız ağı."""

    def __init__(self, h=128, L=3):
        super().__init__()
        kat, g = [], 2 + 13 + 13
        for _ in range(L):
            kat += [nn.Linear(g, h), nn.SiLU()]
            g = h
        kat += [nn.Linear(h, 2)]
        self.f = nn.Sequential(*kat)

    def forward(self, z, r, t):
        return self.f(torch.cat([z, fr13(r), fr13(t)], 1))


baslik("7b. MeanFlow eğitimi (2B halka), hedef torch.func.jvp ile; adaptif ağırlıkla ve ağırlıksız")
MF_ADIM = int(5000 * HIZ)


def mf_egit(p_agirlik, tohum=5):
    """Kayıp: w ||u - sg(u_hedef)||^2; w = 1 / (||.||^2 + 0,01)^p (p = 0: ağırlıksız)."""
    torch.manual_seed(tohum)
    net = MF()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for it in range(MF_ADIM):
        for gp in opt.param_groups:
            gp["lr"] = 1e-3 * (1 - it / MF_ADIM)
        bs = 1024
        x, _ = veri(bs)
        eps_ = torch.randn(bs, 2)
        a, b = torch.rand(bs), torch.rand(bs)
        t = torch.maximum(a, b)
        r = torch.minimum(a, b)
        esit = torch.rand(bs) < 0.25                  # %25 örnekte r = t (akış eşleme)
        r = torch.where(esit, t, r)
        zt = (1 - t)[:, None] * x + t[:, None] * eps_
        v = eps_ - x
        u, dudt = jvp(lambda z_, r_, t_in: net(z_, r_, t_in), (zt, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
        hedef_u = (v - (t - r)[:, None] * dudt).detach()
        d2 = ((u - hedef_u) ** 2).sum(1)
        w = 1.0 / (d2.detach() + 0.01) ** p_agirlik
        kayip = (w * d2).mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
        if it in (0, MF_ADIM // 2, MF_ADIM - 1):
            print(f"  p = {p_agirlik}: adım {it:5d}  ağırlıksız kayıp {d2.mean().item():.4f}  ağırlıklı kayıp {kayip.item():.4f}")
    return net


@torch.no_grad()
def mf_ornekle(net, z, N, ortalama=True):
    """z_1 = gürültü; N adımda t = 1 -> 0. ortalama=False: u(z, t, t) = v ile Euler (akış eşleme)."""
    ts = torch.linspace(1, 0, N + 1)
    for i in range(N):
        t, r = ts[i], ts[i + 1]
        tb, rb = t.expand(z.shape[0]), r.expand(z.shape[0])
        z = z - (t - r) * (net(z, rb, tb) if ortalama else net(z, tb, tb))
    return z


t_ = time.time()
mf0 = mf_egit(0.0)
print(f"[ağırlıksız {time.time() - t_:.0f} sn]")
for N in (1, 2):
    print(rapor(f"MeanFlow (p = 0), {N} adım", mf_ornekle(mf0, Z_EV.clone(), N)))
t_ = time.time()
mf = mf_egit(1.0)
print(f"[adaptif ağırlıklı {time.time() - t_:.0f} sn]")
for N in (1, 2, 4):
    xs = mf_ornekle(mf, Z_EV.clone(), N)
    print(rapor(f"MeanFlow (p = 1), {N} adım ({N} NFE)", xs))
    SONUC[f"MeanFlow {N}"] = (xs, None, sw1(xs, X_EV), None)
for N in (1, 2, 100):
    xs = mf_ornekle(mf, Z_EV.clone(), N, ortalama=False)
    print(rapor(f"aynı ağ, r = t (akış eşleme), {N} adım", xs))
    SONUC[f"FM {N}"] = (xs, None, sw1(xs, X_EV), None)

# ================================================================ 8. özet ve şekiller
baslik("8. Özet")
tab = [("öğretmen Euler, 1 adım", pf_euler(ZT.clone(), 2), 1), ("öğretmen Euler, 2 adım", pf_euler(ZT.clone(), 3), 2),
       ("öğretmen Euler, 4 adım", pf_euler(ZT.clone(), 5), 4), ("öğretmen Heun, 80 düğüm", pf_heun(ZT.clone(), 80), 158)]
print(f"{'yöntem':<36}{'NFE':>5}{'SW1':>9}{'kaliteli':>10}{'mod TV':>8}{'mod':>5}")
for ad, x, nfe in tab:
    kal, tv, nm = mod_olcut(x)
    print(f"{ad:<36}{nfe:>5}{sw1(x, X_EV):>9.4f}{kal:>10.4f}{tv:>8.4f}{nm:>5}")
for ad in ("CD (L2)", "CD (Pseudo-Huber)", "CT (L2, takvimli)", "CT (Pseudo-Huber, takvimli)", "CT (L2, N = 150 sabit)"):
    x1, x2, s1, s2 = SONUC[ad]
    for n, x in ((1, x1), (2, x2)):
        kal, tv, nm = mod_olcut(x)
        print(f"{ad + ', ' + str(n) + ' adım':<36}{n:>5}{sw1(x, X_EV):>9.4f}{kal:>10.4f}{tv:>8.4f}{nm:>5}")
for N in (1, 2):
    x = SONUC[f"MeanFlow {N}"][0]
    kal, tv, nm = mod_olcut(x)
    print(f"{'MeanFlow, ' + str(N) + ' adım':<36}{N:>5}{sw1(x, X_EV):>9.4f}{kal:>10.4f}{tv:>8.4f}{nm:>5}")

fig, ax = plt.subplots(2, 4, figsize=(15, 7.4))
panel = [("veri", X_EV), ("öğretmen Euler, 1 adım", tab[0][1]), ("öğretmen Heun, 80 düğüm", tab[3][1]),
         ("CD (L2), 1 adım", SONUC["CD (L2)"][0]), ("CT takvimli, 1 adım", SONUC["CT (L2, takvimli)"][0]),
         ("CT takvimli, 2 adım", SONUC["CT (L2, takvimli)"][1]), ("MeanFlow, 1 adım", SONUC["MeanFlow 1"][0]),
         ("MeanFlow, 2 adım", SONUC["MeanFlow 2"][0])]
for a, (ad, x) in zip(ax.ravel(), panel):
    xn = x[:4000].numpy()
    a.scatter(xn[:, 0], xn[:, 1], s=2, alpha=0.4)
    a.set_xlim(-3.5, 3.5)
    a.set_ylim(-3.5, 3.5)
    a.set_aspect("equal")
    a.set_title(f"{ad}\nSW1 = {sw1(x, X_EV):.4f}", fontsize=10)
    a.tick_params(labelsize=7)
plt.tight_layout()
plt.savefig(CIKTI / "0023_ornekler.png", dpi=110)
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
nfe = [1, 2, 4, 8, 17, 39]
ax[0].plot(nfe, [sw1(pf_euler(ZT.clone(), n + 1), X_EV) for n in nfe], "o-", label="öğretmen Euler")
ax[0].plot([1, 2], [SONUC["CD (L2)"][2], SONUC["CD (L2)"][3]], "s-", label="CD (L2)")
ax[0].plot([1, 2], [SONUC["CT (L2, takvimli)"][2], SONUC["CT (L2, takvimli)"][3]], "^-", label="CT (takvimli)")
ax[0].plot([1, 2, 4], [SONUC[f"MeanFlow {n}"][2] for n in (1, 2, 4)], "d-", label="MeanFlow")
ax[0].plot([1, 2], [SONUC["FM 1"][2], SONUC["FM 2"][2]], "x--", label="aynı ağ r = t (Euler)")
ax[0].set_xscale("log", base=2)
ax[0].set_yscale("log")
ax[0].set_xlabel("ağ çağrısı (NFE)")
ax[0].set_ylabel("SW1")
ax[0].legend(fontsize=8)
ax[0].set_title("Dağılım uzaklığı ve adım sayısı")
for ka, iz in izler.items():
    ax[1].plot([a for a, _ in iz], [b for _, b in iz], "o-", label=f"k = {ka}")
ax[1].set_yscale("log")
ax[1].set_xlabel("eğitim adımı")
ax[1].set_ylabel("doğrulama SW1 (1 adım)")
ax[1].legend()
ax[1].set_title("LCM adım atlama (N = 100)")
plt.tight_layout()
plt.savefig(CIKTI / "0023_sw1_nfe.png", dpi=110)
plt.close()
print("\nPNG: 0023_ornekler.png 0023_sw1_nfe.png")
print(f"toplam süre: {time.time() - T0:.0f} sn")
