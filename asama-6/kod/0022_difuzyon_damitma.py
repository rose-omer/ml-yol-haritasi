"""Ders 0022 — Difüzyon damıtma: ilerlemeli, DMD ve ADD (2B Gauss karışımı).

Bölümler:
  1. Elle örnek (1B Gauss verisi, çözümlü öğretmen): ilerlemeli damıtma hedefi x~ ve DMD gradyanı.
  2. Öğretmen: 8 Gauss halkası, v-tahminli MLP, kosinüs takvimi; çözümlü sonsal ortalamayla denetim.
  3. Öğretmen DDIM'i: adım sayısı ve dağılım uzaklığı (damıtmasız taban).
  4. İlerlemeli damıtma 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1; her turda dağılım uzaklığı.
  5. DMD: Denklem (2) ve (7) çözümlü denetimi; DMD / DMD+regresyon / iki zaman ölçekli / +GAN.
  6. Yönlendirme damıtması: w girdi, iki ağ çağrısı -> bir.
  7. ADD: çekişmeli + skor damıtma, 1-2-4 adım; ablasyon.
  8. Şekiller ve özet tablo.
Yalnız CPU (küçük MLP'ler); tohum sabit. Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0022_difuzyon_damitma.py > asama-6/kod/cikti/0022_cikti.txt
"""
import copy
import os
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
T0 = time.time()
torch.set_num_threads(4)
HIZ = float(os.environ.get("D22_HIZ", "1"))   # deneme için adım çarpanı; derste 1
np.set_printoptions(precision=6, suppress=True)
torch.set_printoptions(precision=6, sci_mode=False)


def baslik(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)


# ---------------------------------------------------------------- takvim ve veri
def al(t):
    """alpha_t = cos(pi t / 2) (makale §4: kosinüs takvimi, sigma^2 = 1 - alpha^2)."""
    return torch.cos(0.5 * math.pi * t)


def sg(t):
    return torch.sin(0.5 * math.pi * t)


K, YARICAP, SD = 8, 2.0, 0.15           # halka üzerinde 8 Gauss, bileşen std = 0,15
ACI = 2 * math.pi * torch.arange(K) / K
MERKEZ = YARICAP * torch.stack([torch.cos(ACI), torch.sin(ACI)], 1)     # (K, 2)


def veri(n, g=None):
    k = torch.randint(0, K, (n,), generator=g)
    return MERKEZ[k] + SD * torch.randn(n, 2, generator=g), k


def x0_cozumlu(z, t):
    """Çözümlü E[x | z_t]: bileşen ağırlığı r_k ~ N(z; alpha mu_k, (alpha^2 s^2 + sigma^2) I)."""
    a, s = al(t), sg(t)
    v = a ** 2 * SD ** 2 + s ** 2
    d2 = ((z[:, None, :] - a * MERKEZ[None]) ** 2).sum(-1)               # (n, K)
    r = torch.softmax(-0.5 * d2 / v, dim=1)
    m = MERKEZ[None] + (a * SD ** 2 / v) * (z[:, None, :] - a * MERKEZ[None])
    return (r[..., None] * m).sum(1)


# ---------------------------------------------------------------- ağ: v-tahmini (makale §4)
class Ag(nn.Module):
    def __init__(self, ek=0, h=128, L=3):
        super().__init__()
        self.ek = ek
        girdi = 2 + 13 + ek
        kat = [nn.Linear(girdi, h), nn.SiLU()]
        for _ in range(L - 1):
            kat += [nn.Linear(h, h), nn.SiLU()]
        kat += [nn.Linear(h, 2)]
        self.f = nn.Sequential(*kat)

    def forward(self, z, t, ek=None):
        t = t.expand(z.shape[0]) if t.dim() == 0 else t
        fr = (2.0 ** torch.arange(6)) * math.pi
        te = torch.cat([t[:, None], torch.sin(t[:, None] * fr), torch.cos(t[:, None] * fr)], 1)
        girdi = [z, te] + ([ek] if ek is not None else [])
        return self.f(torch.cat(girdi, 1))


def x_of_v(z, t, v):
    """x^ = alpha z - sigma v (makale Ek D)."""
    t = t.expand(z.shape[0]) if t.dim() == 0 else t
    return al(t)[:, None] * z - sg(t)[:, None] * v


def v_of_x(z, t, x):
    t = t.expand(z.shape[0]) if t.dim() == 0 else t
    return (al(t)[:, None] * z - x) / sg(t)[:, None]


def xhat(model, z, t, ek=None):
    return x_of_v(z, t, model(z, t, ek))


def ddim_adim(z, x, t, s):
    """Makale (7): z_s = alpha_s x^ + sigma_s (z_t - alpha_t x^) / sigma_t."""
    t = t.expand(z.shape[0]) if t.dim() == 0 else t
    s = s.expand(z.shape[0]) if s.dim() == 0 else s
    return al(s)[:, None] * x + (sg(s) / sg(t))[:, None] * (z - al(t)[:, None] * x)


@torch.no_grad()
def ornekle(xf, z, N):
    """N adımlı DDIM; xf(z, t) -> x^. t = 1, (N-1)/N, ..., 1/N, sonra 0."""
    ts = torch.linspace(1, 0, N + 1)
    for i in range(N):
        z = ddim_adim(z, xf(z, ts[i]), ts[i], ts[i + 1])
    return z


# ---------------------------------------------------------------- ölçütler
G_EV = torch.Generator().manual_seed(123)
Z_EV = torch.randn(20000, 2, generator=G_EV)
X_EV, _ = veri(20000, G_EV)
YON = torch.randn(128, 2, generator=G_EV)
YON = YON / YON.norm(dim=1, keepdim=True)


def sw1(a, b):
    """Dilimli Wasserstein-1: 128 sabit yönde izdüşümlerin sıralı farkı."""
    pa, pb = (a @ YON.T).sort(0).values, (b @ YON.T).sort(0).values
    return (pa - pb).abs().mean().item()


def mod_olcut(x):
    """(kaliteli oran: en yakın merkeze <= 3 SD, mod TV: en yakın merkez histogramı ile düzgün arasında)."""
    d = torch.cdist(x, MERKEZ)
    k = d.argmin(1)
    kal = (d.min(1).values <= 3 * SD).float().mean().item()
    p = torch.bincount(k, minlength=K).float() / len(x)
    return kal, 0.5 * (p - 1.0 / K).abs().sum().item(), int((p > 0.02).sum())


def rapor(ad, x):
    kal, tv, nm = mod_olcut(x)
    return f"{ad:<34} SW1 = {sw1(x, X_EV):.4f}  kaliteli = {kal:.4f}  mod TV = {tv:.4f}  mod sayısı = {nm}"


# ================================================================ 1. elle örnek
baslik("1. Elle örnek (1B, veri N(1; 0,5^2), çözümlü öğretmen)")
MU1, S1 = 1.0, 0.5


def alf(t):
    return math.cos(0.5 * math.pi * t)


def sgf(t):
    return math.sin(0.5 * math.pi * t)


def x0_1b(z, t):
    a, s = alf(t), sgf(t)
    return MU1 + a * S1 ** 2 / (a ** 2 * S1 ** 2 + s ** 2) * (z - a * MU1)


def ddim1(z, x, t, s):
    return alf(s) * x + sgf(s) / sgf(t) * (z - alf(t) * x)


t_, t1_, t2_ = 1.0, 0.75, 0.5
for ad, tt in (("t", t_), ("t'", t1_), ("t''", t2_)):
    print(f"{ad} = {tt}: alpha = {alf(tt):.6f}  sigma = {sgf(tt):.6f}")
z_t = 1.0
x_a = x0_1b(z_t, t_)
z_a = ddim1(z_t, x_a, t_, t1_)
x_b = x0_1b(z_a, t1_)
z_b = ddim1(z_a, x_b, t1_, t2_)
oran = sgf(t2_) / sgf(t_)
pay = z_b - oran * z_t
payda = alf(t2_) - oran * alf(t_)
x_t = pay / payda
print(f"z_t = {z_t}  x^(z_t) = {x_a:.6f}  z_t' = {z_a:.6f}  x^(z_t') = {x_b:.6f}  z_t'' = {z_b:.6f}")
print(f"sigma''/sigma = {oran:.6f}  pay = {pay:.6f}  payda = {payda:.6f}  x~ = {x_t:.6f}")
print(f"payda kapalı biçim sin(pi/(2N))/sigma_t (N = 2) = {math.sin(math.pi / 4) / sgf(t_):.6f}")
z_ogr = ddim1(z_t, x_t, t_, t2_)
print(f"öğrenci tek adım z~_t'' = {z_ogr:.6f}  öğretmen iki adım z_t'' = {z_b:.6f}  fark = {abs(z_ogr - z_b):.2e}")
print(f"öğretmenin t = 1'deki tahmini x^(z_t) = {x_a:.6f}; hedef x~ = {x_t:.6f} (veri ortalaması {MU1})")
v_t = (alf(t_) * z_t - x_t) / sgf(t_)
print(f"v hedefi v~ = (alpha z - x~)/sigma = {v_t:.6f}")

# DMD gradyanı, 1B Gauss: p_real = N(2, 1), G(z) = theta + s z, theta = 0, s = 1
mr, sr, th, sf = 2.0, 1.0, 0.0, 1.0
kl_turev = (th - mr) / sr ** 2
g1 = torch.Generator().manual_seed(7)
zz = torch.randn(2_000_000, generator=g1, dtype=torch.float64)
xx = th + sf * zz
skor_r, skor_f = -(xx - mr) / sr ** 2, -(xx - th) / sf ** 2
print(f"Denklem (2): KL türevi kapalı = {kl_turev:.6f}  MC -E[(s_real - s_fake) dG/dtheta] = {-(skor_r - skor_f).mean().item():.6f}")
t_d = torch.tensor(0.5, dtype=torch.float64)
a_, s_ = al(t_d).item(), sg(t_d).item()
eps_d = torch.randn(2_000_000, generator=g1, dtype=torch.float64)
x_t_d = a_ * xx + s_ * eps_d
vf, vr = a_ ** 2 * sf ** 2 + s_ ** 2, a_ ** 2 * sr ** 2 + s_ ** 2         # bulanık varyanslar
sk_f = -(x_t_d - a_ * th) / vf
sk_r = -(x_t_d - a_ * mr) / vr
kl_t = a_ ** 2 * (th - mr) / vr                                        # d/dtheta KL(N(a th, vf) || N(a mr, vr))
print(f"Denklem (7), t = 0,5, w = 1: kapalı = {kl_t:.6f}  MC E[alpha (s_fake - s_real) dG/dtheta] = {(a_ * (sk_f - sk_r)).mean().item():.6f}")

# ================================================================ 2. öğretmen
baslik("2. Öğretmen: 8 Gauss halkası, v-tahmini, kosinüs takvimi")
torch.manual_seed(0)
OGRT = Ag()
print("parametre sayısı:", sum(p.numel() for p in OGRT.parameters()))
ADIM_T = int(6000 * HIZ)
opt = torch.optim.Adam(OGRT.parameters(), lr=2e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ADIM_T, eta_min=1e-5)
for it in range(ADIM_T):
    x, _ = veri(1024)
    t = torch.rand(1024).clamp(1e-3, 1.0)
    e = torch.randn(1024, 2)
    z = al(t)[:, None] * x + sg(t)[:, None] * e
    v = al(t)[:, None] * e - sg(t)[:, None] * x
    kayip = F.mse_loss(OGRT(z, t), v)
    opt.zero_grad()
    kayip.backward()
    opt.step()
    sch.step()
    if it % 3000 == 0 or it == ADIM_T - 1:
        print(f"adım {it:5d}  v kaybı {kayip.item():.4f}")
OGRT.eval()
for p in OGRT.parameters():
    p.requires_grad_(False)
with torch.no_grad():
    zt = torch.randn(4096, 2)
    for tt in (0.2, 0.5, 0.8):
        t = torch.tensor(tt)
        zz_ = al(t) * veri(4096)[0] + sg(t) * torch.randn(4096, 2)
        ag = xhat(OGRT, zz_, t)
        ref = x0_cozumlu(zz_, t)
        print(f"t = {tt}: ||x^_ağ - E[x|z]|| ortalama = {(ag - ref).norm(dim=1).mean().item():.4f}  ||E[x|z]|| ortalama = {ref.norm(dim=1).mean().item():.4f}")
OGRT_F = lambda z, t: xhat(OGRT, z, t)

# ================================================================ 3. öğretmen DDIM'i
print(f"[öğretmen eğitimi {time.time() - T0:.0f} sn]")
baslik("3. Öğretmen DDIM'i: adım sayısına göre dağılım uzaklığı (damıtmasız)")
print(rapor("veri (ikinci örnek, taban)", veri(20000, torch.Generator().manual_seed(5))[0]))
X_REF = ornekle(OGRT_F, Z_EV, 64)
print(rapor("öğretmen, 64 adım", X_REF))
OGRT_N = {}
for N in (32, 16, 8, 4, 2, 1):
    OGRT_N[N] = ornekle(OGRT_F, Z_EV, N)
    print(rapor(f"öğretmen, {N} adım", OGRT_N[N]) + f"  ||x_N - x_64|| = {(OGRT_N[N] - X_REF).norm(dim=1).mean().item():.4f}")

# ================================================================ 4. ilerlemeli damıtma
baslik("4. İlerlemeli damıtma (Algoritma 2): 64 -> 32 -> ... -> 1")
ADIM_PD = int(2000 * HIZ)


def pd_tur(ogr, N, tohum):
    """Öğrenci = öğretmenin kopyası; 2 öğretmen DDIM adımı -> 1 öğrenci adımı hedefi (makale (43))."""
    torch.manual_seed(tohum)
    ogrenci = copy.deepcopy(ogr)
    for p in ogrenci.parameters():
        p.requires_grad_(True)
    o = torch.optim.Adam(ogrenci.parameters(), lr=1e-3)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, ADIM_PD, eta_min=1e-5)
    for it in range(ADIM_PD):
        x, _ = veri(1024)
        t = torch.randint(1, N + 1, (1024,)).float() / N              # t = i/N, i ~ Cat[1..N]
        e = torch.randn(1024, 2)
        z = al(t)[:, None] * x + sg(t)[:, None] * e
        with torch.no_grad():
            t1, t2 = t - 0.5 / N, (t - 1.0 / N).clamp(min=0)
            x1 = xhat(ogr, z, t)
            z1 = ddim_adim(z, x1, t, t1)
            x2 = xhat(ogr, z1, t1)
            z2 = ddim_adim(z1, x2, t1, t2)
            oran = (sg(t2) / sg(t))[:, None]
            xt = (z2 - oran * z) / (al(t2)[:, None] - oran * al(t)[:, None])
            vt = v_of_x(z, t, xt)
        kayip = F.mse_loss(ogrenci(z, t), vt)
        o.zero_grad()
        kayip.backward()
        o.step()
        sc.step()
    for p in ogrenci.parameters():
        p.requires_grad_(False)
    return ogrenci, kayip.item()


ogr = OGRT
PD_X, PD_SW = {}, {}
for N in (32, 16, 8, 4, 2, 1):
    t_bas = time.time()
    ogr, son_kayip = pd_tur(ogr, N, 100 + N)
    xf = (lambda m: (lambda z, t: xhat(m, z, t)))(ogr)
    PD_X[N] = ornekle(xf, Z_EV, N)
    PD_SW[N] = sw1(PD_X[N], X_EV)
    print(rapor(f"PD öğrenci, {N} adım", PD_X[N]) + f"  ||x_N - x_64|| = {(PD_X[N] - X_REF).norm(dim=1).mean().item():.4f}  son kayıp {son_kayip:.2e}  ({time.time() - t_bas:.0f} sn)")
PD_1 = ogr

# ================================================================ 5. DMD
baslik("5. DMD: dağılım eşleme damıtması")


def dmd_egit(ad, adim=int(1500 * HIZ), reg=0.0, fake_orani=1, gan=0.0, tohum=0, init="ogretmen"):
    """Generator G(z) (zamansız: t = 1 sabit girdi); gerçek skor = dondurulmuş öğretmen, sahte skor = öğrenilen x^ ağı."""
    torch.manual_seed(tohum)
    G = copy.deepcopy(OGRT) if init == "ogretmen" else Ag()
    for p in G.parameters():
        p.requires_grad_(True)
    sahte = copy.deepcopy(OGRT)
    for p in sahte.parameters():
        p.requires_grad_(True)
    og = torch.optim.Adam(G.parameters(), lr=2e-4)
    os_ = torch.optim.Adam(sahte.parameters(), lr=1e-3)
    if gan > 0:
        D = nn.Sequential(nn.Linear(2, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
        od = torch.optim.Adam(D.parameters(), lr=1e-3)
    g1 = lambda z: xhat(G, z, torch.tensor(1.0))
    if reg > 0:
        zr = torch.randn(4096, 2)
        yr = ornekle(OGRT_F, zr, 64)                                      # eşleştirilmiş veri (makale §3.3)
    for it in range(adim):
        # --- üretici güncellemesi (Eşitlik (7)-(8) + isteğe bağlı regresyon / GAN)
        z = torch.randn(512, 2)
        x = g1(z)
        t = 0.02 + 0.96 * torch.rand(512)                                # Tmin = 0,02 T, Tmax = 0,98 T
        xt = al(t)[:, None] * x + sg(t)[:, None] * torch.randn(512, 2)
        with torch.no_grad():
            mb = xhat(OGRT, xt, t)
            mf = xhat(sahte, xt, t)
            s_gercek = -(xt - al(t)[:, None] * mb) / sg(t)[:, None] ** 2             # (4)
            s_sahte = -(xt - al(t)[:, None] * mf) / sg(t)[:, None] ** 2              # (5)
            ort_hata = (mb - x).abs().mean(1, keepdim=True)                           # ||mu_base - x||_1 / (C S)
            w = sg(t)[:, None] ** 2 / al(t)[:, None] / ort_hata                       # (8)
            g = w * al(t)[:, None] * (s_sahte - s_gercek)                             # (7)
        kayip_g = (g * x).sum() / 512
        if reg > 0:
            j = torch.randint(0, 4096, (256,))
            kayip_g = kayip_g + reg * F.mse_loss(g1(zr[j]), yr[j])
        if gan > 0:
            kayip_g = kayip_g + gan * F.softplus(-D(x)).mean()
        og.zero_grad()
        kayip_g.backward()
        og.step()
        # --- sahte skor (ve ayırıcı) güncellemesi (Eşitlik (6))
        for _ in range(fake_orani):
            with torch.no_grad():
                x = g1(torch.randn(512, 2))
            t = torch.rand(512).clamp(1e-3, 1.0)
            e = torch.randn(512, 2)
            z_ = al(t)[:, None] * x + sg(t)[:, None] * e
            v_ = al(t)[:, None] * e - sg(t)[:, None] * x
            ks = F.mse_loss(sahte(z_, t), v_)
            os_.zero_grad()
            ks.backward()
            os_.step()
            if gan > 0:
                gercek, _ = veri(512)
                kd = F.softplus(-D(gercek)).mean() + F.softplus(D(x)).mean()
                od.zero_grad()
                kd.backward()
                od.step()
    with torch.no_grad():
        return g1(Z_EV)


DMD = {}
for ad, kw in (("DMD (yalnız dağılım eşleme)", {}),
               ("DMD + regresyon (lambda 0,25)", dict(reg=0.25)),
               ("DMD2-tarzı: 5 sahte güncelleme", dict(fake_orani=5)),
               ("DMD2-tarzı: 5 + GAN kaybı", dict(fake_orani=5, gan=0.05))):
    t_bas = time.time()
    DMD[ad] = dmd_egit(ad, **kw)
    print(rapor(ad, DMD[ad]) + f"  ||x - x_64|| = {(DMD[ad] - X_REF).norm(dim=1).mean().item():.4f}  ({time.time() - t_bas:.0f} sn)")

# ================================================================ 6. yönlendirme damıtması
baslik("6. Yönlendirme damıtması: w girdi, iki ağ çağrısı -> bir")
NSN = 4                                                      # sınıf sayısı: bitişik iki mod bir sınıf
SIF = NSN                                                    # boş etiket indisi
W_MAX = 4.0
P_GURULTU = 0.4                                              # etiketin %40'ı rastgele: koşul belirsiz, w'nin işi var


def bir_sicak(c, n=NSN + 1):
    return F.one_hot(c, n).float()


def sinif_of(k):
    return k // 2


torch.manual_seed(11)
KOS = Ag(ek=NSN + 1)
ADIM_Y = int(4000 * HIZ)
opt = torch.optim.Adam(KOS.parameters(), lr=2e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ADIM_Y, eta_min=1e-5)
for it in range(ADIM_Y):
    x, k = veri(1024)
    c = sinif_of(k)
    c = torch.where(torch.rand(1024) < P_GURULTU, torch.randint(0, NSN, (1024,)), c)     # gürültülü etiket
    c = torch.where(torch.rand(1024) < 0.15, torch.full_like(c, SIF), c)       # etiket düşürme (Ders 0014)
    t = torch.rand(1024).clamp(1e-3, 1.0)
    e = torch.randn(1024, 2)
    z = al(t)[:, None] * x + sg(t)[:, None] * e
    v = al(t)[:, None] * e - sg(t)[:, None] * x
    kayip = F.mse_loss(KOS(z, t, bir_sicak(c)), v)
    opt.zero_grad()
    kayip.backward()
    opt.step()
    sch.step()
KOS.eval()
for p in KOS.parameters():
    p.requires_grad_(False)
print(f"koşullu öğretmen son v kaybı {kayip.item():.4f}")


def v_yonlendirilmis(z, t, c, w):
    """v_w = v_c + w (v_c - v_u): Ders 0014'ün (1 + w) biçimi; v, x^'ın doğrusal işlevi olduğu için eşdeğer."""
    vc = KOS(z, t, bir_sicak(c))
    vu = KOS(z, t, bir_sicak(torch.full_like(c, SIF)))
    return vc + w[:, None] * (vc - vu)


def egit_yonlendirme():
    """Öğrenci: girdi (z, t, sınıf, w); hedef v_w. Ağırlıklar öğretmenden, yeni w sütunu sıfır."""
    torch.manual_seed(12)
    og = Ag(ek=NSN + 2)
    with torch.no_grad():
        for a_, b_ in zip(og.f, KOS.f):
            if isinstance(a_, nn.Linear):
                if a_ is og.f[0]:
                    a_.weight.zero_()
                    a_.weight[:, :b_.weight.shape[1]] = b_.weight
                else:
                    a_.weight.copy_(b_.weight)
                a_.bias.copy_(b_.bias)
    for p in og.parameters():
        p.requires_grad_(True)
    o = torch.optim.Adam(og.parameters(), lr=1e-3)
    n = int(4000 * HIZ)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, n, eta_min=1e-5)
    for it in range(n):
        x, k = veri(1024)
        c = torch.randint(0, NSN, (1024,))
        w = W_MAX * torch.rand(1024)
        t = torch.rand(1024).clamp(1e-3, 1.0)
        e = torch.randn(1024, 2)
        z = al(t)[:, None] * x + sg(t)[:, None] * e
        with torch.no_grad():
            hedef = v_yonlendirilmis(z, t, c, w)
        kayip = F.mse_loss(og(z, t, torch.cat([bir_sicak(c), (w / W_MAX)[:, None]], 1)), hedef)
        o.zero_grad()
        kayip.backward()
        o.step()
        sc.step()
    for p in og.parameters():
        p.requires_grad_(False)
    return og, kayip.item()


YOG, ky = egit_yonlendirme()
print(f"yönlendirme öğrencisi son kayıp {ky:.2e}")
n_y = 8000
Zy = Z_EV[:n_y]
Cy = torch.randint(0, NSN, (n_y,), generator=torch.Generator().manual_seed(21))
print("öğretmen: iki çağrı/adım (koşullu + koşulsuz); öğrenci: bir çağrı/adım. 32 adım DDIM.")
YOG_SON = []
for w in (0.0, 1.0, 3.0):
    wv = torch.full((n_y,), w)
    xo = ornekle(lambda z, t: x_of_v(z, t, v_yonlendirilmis(z, t, Cy, wv)), Zy, 32)
    xs = ornekle(lambda z, t: x_of_v(z, t, YOG(z, t, torch.cat([bir_sicak(Cy), (wv / W_MAX)[:, None]], 1))), Zy, 32)
    dk = torch.cdist(xo, MERKEZ)
    ds = torch.cdist(xs, MERKEZ)
    dogruluk = lambda d: (sinif_of(d.argmin(1)) == Cy).float().mean().item()
    YOG_SON.append((w, xo, xs))
    print(f"w = {w}: öğretmen yarıçap {xo.norm(dim=1).mean().item():.4f}  öğrenci yarıçap {xs.norm(dim=1).mean().item():.4f}  "
          f"||x_ög - x_öğr|| = {(xo - xs).norm(dim=1).mean().item():.4f}  sınıf doğruluğu {dogruluk(dk):.4f} / {dogruluk(ds):.4f}  "
          f"NFE 64 / 32")

# ================================================================ 7. ADD
baslik("7. ADD: çekişmeli difüzyon damıtması (2B oyuncak)")
TAU = torch.tensor([1.0, 0.75, 0.5, 0.25])
LAM = 1.0                  # makale §4: lambda = 2,5; bu oyuncakta 2,5 mod düşürür, aşağıdaki tarama gösterir


@torch.no_grad()
def add_ornekle(S, z, adim, tohum=77):
    g = torch.Generator().manual_seed(tohum)
    izgara = {1: [1.0], 2: [1.0, 0.5], 4: [1.0, 0.75, 0.5, 0.25]}[adim]
    x = z
    for j, tau in enumerate(izgara):
        xh = xhat(S, x, torch.tensor(tau))
        if j + 1 < len(izgara):
            s = torch.tensor(izgara[j + 1])
            x = al(s) * xh + sg(s) * torch.randn(x.shape, generator=g)         # yeniden gürültüleme
    return xh


def add_egit(adv=True, dist=True, init="ogretmen", tohum=0, adim=int(2000 * HIZ), lam=None):
    lam = LAM if lam is None else lam
    torch.manual_seed(tohum)
    S = copy.deepcopy(OGRT) if init == "ogretmen" else Ag()
    for p in S.parameters():
        p.requires_grad_(True)
    D = nn.Sequential(nn.Linear(2, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
    og = torch.optim.Adam(S.parameters(), lr=2e-4)
    od = torch.optim.Adam(D.parameters(), lr=5e-4)
    for it in range(adim):
        x0, _ = veri(512)
        s = TAU[torch.randint(0, 4, (512,))]
        e = torch.randn(512, 2)
        xs = al(s)[:, None] * x0 + sg(s)[:, None] * e
        xh = xhat(S, xs, s)
        if adv:                                            # ayırıcı: menteşe kaybı (3) + R1
            x0r = x0.clone().requires_grad_(True)
            dr = D(x0r)
            r1 = torch.autograd.grad(dr.sum(), x0r, create_graph=True)[0].pow(2).sum(1).mean()
            kd = F.relu(1 - dr).mean() + F.relu(1 + D(xh.detach())).mean() + 1e-3 * r1
            od.zero_grad()
            kd.backward()
            od.step()
        kayip = xh.sum() * 0
        if adv:                                            # üretici: -D (2)
            kayip = kayip - D(xh).mean()
        if dist:                                           # skor damıtma (4): c(t) = alpha_t, d = kare öklid
            t = 0.02 + 0.96 * torch.rand(512)
            xht = al(t)[:, None] * xh.detach() + sg(t)[:, None] * torch.randn(512, 2)
            with torch.no_grad():
                hedef = xhat(OGRT, xht, t)
            kayip = kayip + lam * (al(t) * ((xh - hedef) ** 2).sum(1)).mean()
        og.zero_grad()
        kayip.backward()
        og.step()
    for p in S.parameters():
        p.requires_grad_(False)
    return S


ADD = {}
for ad, kw in (("ADD (çekişmeli + damıtma)", {}),
               ("yalnız çekişmeli", dict(dist=False)),
               ("yalnız skor damıtma", dict(adv=False)),
               ("ADD, öğrenci rastgele ilk değer", dict(init="rastgele"))):
    t_bas = time.time()
    S = add_egit(**kw)
    ADD[ad] = {n: add_ornekle(S, Z_EV, n) for n in (1, 2, 4)}
    for n in (1, 2, 4):
        print(rapor(f"{ad}, {n} adım", ADD[ad][n]))
    print(f"  ({time.time() - t_bas:.0f} sn)")
print("lambda taraması (çekişmeli + damıtma; makale lambda = 2,5):")
for lam in (0.25, 2.5):
    S = add_egit(lam=lam)
    for n in (1, 4):
        print(rapor(f"lambda = {lam}, {n} adım", add_ornekle(S, Z_EV, n)))

# ================================================================ 8. özet ve şekiller
baslik("8. Özet tablo (SW1: küçük iyi; kaliteli: büyük iyi; ağ çağrısı = NFE)")
OZET = [("öğretmen DDIM, 64 adım", 64, X_REF), ("öğretmen DDIM, 4 adım", 4, OGRT_N[4]),
        ("öğretmen DDIM, 1 adım", 1, OGRT_N[1]), ("ilerlemeli damıtma, 4 adım", 4, PD_X[4]),
        ("ilerlemeli damıtma, 1 adım", 1, PD_X[1])]
OZET += [(ad, 1, x) for ad, x in DMD.items()]
OZET += [("ADD, 1 adım", 1, ADD["ADD (çekişmeli + damıtma)"][1]), ("ADD, 4 adım", 4, ADD["ADD (çekişmeli + damıtma)"][4])]
print(f"{'yöntem':<36}{'NFE':>5}{'SW1':>9}{'kaliteli':>10}{'mod TV':>9}{'mod':>5}")
for ad, nfe, x in OZET:
    kal, tv, nm = mod_olcut(x)
    print(f"{ad:<36}{nfe:>5}{sw1(x, X_EV):>9.4f}{kal:>10.4f}{tv:>9.4f}{nm:>5}")

nok = 3000
fig, ax = plt.subplots(2, 4, figsize=(15, 7.4))
for a_, (ad, x) in zip(ax[0], (("veri", X_EV), ("öğretmen, 4 adım", OGRT_N[4]), ("öğretmen, 1 adım", OGRT_N[1]), ("PD öğrenci, 1 adım", PD_X[1]))):
    a_.scatter(x[:nok, 0], x[:nok, 1], s=2, c="#2a6fb0")
    a_.set_title(ad)
for a_ in ax[0]:
    a_.set_xlim(-3.5, 3.5)
    a_.set_ylim(-3.5, 3.5)
    a_.set_aspect("equal")
Ns = [1, 2, 4, 8, 16, 32]
a_ = ax[1][0]
a_.loglog(Ns, [sw1(OGRT_N[n], X_EV) for n in Ns], "o-", c="#d9822b", label="öğretmen DDIM")
a_.loglog(Ns, [PD_SW[n] for n in Ns], "s-", c="#2a6fb0", label="ilerlemeli damıtma")
a_.axhline(0.0111, ls=":", c="gray", label="veri-veri tabanı")
a_.set_xlabel("adım sayısı N")
a_.set_ylabel("SW1")
a_.legend()
a_.set_title("dağılım uzaklığı")
a_ = ax[1][1]
a_.semilogx(Ns, [(OGRT_N[n] - X_REF).norm(dim=1).mean().item() for n in Ns], "o-", c="#d9822b", label="öğretmen DDIM")
a_.semilogx(Ns, [(PD_X[n] - X_REF).norm(dim=1).mean().item() for n in Ns], "s-", c="#2a6fb0", label="ilerlemeli damıtma")
a_.set_xlabel("adım sayısı N")
a_.set_ylabel("||x_N - x_64|| ortalama")
a_.legend()
a_.set_title("haritanın korunması")
for a_, n in zip(ax[1][2:], (4, 2)):
    a_.scatter(PD_X[n][:nok, 0], PD_X[n][:nok, 1], s=2, c="#2a6fb0")
    a_.set_title(f"PD öğrenci, {n} adım")
    a_.set_xlim(-3.5, 3.5)
    a_.set_ylim(-3.5, 3.5)
    a_.set_aspect("equal")
plt.tight_layout()
plt.savefig(CIKTI / "0022_ilerlemeli.png", dpi=110)
plt.close()

paneller = [(ad, x) for ad, x in DMD.items()] + [("ADD, 1 adım", ADD["ADD (çekişmeli + damıtma)"][1]),
                                                  ("ADD, 4 adım", ADD["ADD (çekişmeli + damıtma)"][4]),
                                                  ("yalnız çekişmeli, 1 adım", ADD["yalnız çekişmeli"][1]),
                                                  ("yalnız skor damıtma, 1 adım", ADD["yalnız skor damıtma"][1])]
fig, ax = plt.subplots(2, 4, figsize=(15, 7.4))
for a_, (ad, x) in zip(ax.ravel(), paneller):
    a_.scatter(x[:nok, 0], x[:nok, 1], s=2, c="#2a6fb0")
    a_.set_title(ad, fontsize=9)
    a_.set_xlim(-3.5, 3.5)
    a_.set_ylim(-3.5, 3.5)
    a_.set_aspect("equal")
plt.tight_layout()
plt.savefig(CIKTI / "0022_dmd_add.png", dpi=110)
plt.close()

fig, a_ = plt.subplots(figsize=(5.6, 4.2))
ws = [w for w, _, _ in YOG_SON]
a_.plot(ws, [xo.norm(dim=1).mean().item() for _, xo, _ in YOG_SON], "o-", c="#d9822b", label="öğretmen, 2 çağrı/adım")
a_.plot(ws, [xs.norm(dim=1).mean().item() for _, _, xs in YOG_SON], "s--", c="#2a6fb0", label="öğrenci, 1 çağrı/adım")
a_.axhline(YARICAP, ls=":", c="gray", label="veri yarıçapı")
a_.set_xlabel("w")
a_.set_ylabel("örneklerin ortalama yarıçapı")
a_.legend()
plt.tight_layout()
plt.savefig(CIKTI / "0022_yonlendirme.png", dpi=110)
plt.close()
print("\nPNG: 0022_ilerlemeli.png 0022_dmd_add.png 0022_yonlendirme.png")
print(f"toplam süre: {time.time() - T0:.0f} sn")
