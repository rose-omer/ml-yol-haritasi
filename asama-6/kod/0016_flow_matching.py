"""Ders 0016 — Flow matching türetmesi.

Zaman kuralı: t = 0 gürültü, t = 1 veri (Lipman 2210.02747; Rectified Flow 2209.03003).
Bölümler:
  1. Elle örnek: iki noktalı 1B veri, OT yolu; posterior ağırlıkları ve marjinal hız.
  2. Süreklilik denklemi: otomatik türevle kalıntı; yanlış (önsel ağırlıklı) alan kontrolü.
  3. Marjinal hızın akışı p_t'yi üretir: RK4 ile 200000 örnek, KS ölçüsü.
  4. Anlık değişken değişimi: d/dt ln p_t(psi_t(x)) = -div u_t, 1B.
  5. Hutchinson iz kestiricisi: ortalama ve varyans formülleri.
  6. Gauss koşullu hız (Teorem 3): OT, VE, VP; akış psi_t ile ODE çözümü; VP = olasılık akışı.
  7. CFM ve FM gradyanları: kuadratür ile kesin kıyas (float64).
  8. İki ay verisinde CFM eğitimi (OT yolu, sigma_min = 0,01).
  9. Euler örnekleme: adım sayısı taraması.
 10. Ara t'lerde marjinal yol: veriden kurulan p_t ve model akışı.
 11. Sürekli normalizing flow ile olabilirlik: tam iz ve Hutchinson; normalizasyon denetimi.
 12. Tam iz ve Hutchinson maliyeti (d = 2, 64, 256).
Yalnız CPU. Ders 0005'ten iki_ay ve aylara_uzaklik içe aktarılır. Tohum sabit. Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0016_flow_matching.py > asama-6/kod/cikti/0016_cikti.txt
"""
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(4)
T0 = time.time()
D = torch.float64
SQ2PI = math.sqrt(2 * math.pi)

# Ders 0005: iki ay verisi ve aylara uzaklık
spec = importlib.util.spec_from_file_location("d5", KOK / "0005_realnvp_iki_ay.py")
d5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d5)


def baslik(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)


def rk4(f, x, t0, t1, n):
    """Sabit adımlı dördüncü mertebe Runge-Kutta; f(t, x) -> dx/dt."""
    h = (t1 - t0) / n
    t = t0
    for _ in range(n):
        k1 = f(t, x)
        k2 = f(t + h / 2, x + h / 2 * k1)
        k3 = f(t + h / 2, x + h / 2 * k2)
        k4 = f(t + h, x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
    return x


# ====================================================================== 1B örnek: veri {+1, -1}, her biri 1/2
A = torch.tensor([1.0, -1.0], dtype=D)


def npdf(x, m, s):
    return torch.exp(-0.5 * ((x - m) / s) ** 2) / (s * SQ2PI)


def p_marj(t, x):
    """p_t(x) = 1/2 sum_i N(x; t a_i, (1-t)^2)  (OT yolu, sigma_min = 0)."""
    s = 1 - t
    return 0.5 * (npdf(x, t * A[0], s) + npdf(x, t * A[1], s))


def u_kos(t, x, a):
    """Koşullu hız u_t(x|a) = (a - x)/(1 - t)  (Lipman (21), sigma_min = 0)."""
    return (a - x) / (1 - t)


def u_marj(t, x):
    """Marjinal hız: koşullu hızların sonsal ortalaması = (tanh(x t/(1-t)^2) - x)/(1-t)."""
    return (torch.tanh(x * t / (1 - t) ** 2) - x) / (1 - t)


# ====================================================================== 1
baslik("1. Elle örnek: veri {+1, -1}, OT yolu (sigma_min = 0), t = 0,5, x = 0,25")
t_, x_ = 0.5, torch.tensor(0.25, dtype=D)
s_ = 1 - t_
n1, n2 = npdf(x_, t_ * 1.0, s_), npdf(x_, -t_ * 1.0, s_)
pt = 0.5 * (n1 + n2)
w1, w2 = 0.5 * n1 / pt, 0.5 * n2 / pt
c1, c2 = u_kos(t_, x_, 1.0), u_kos(t_, x_, -1.0)
print(f"sigma_t = {s_}; bileşen ortalamaları = {t_:+.1f} ve {-t_:+.1f}")
print(f"N(x; +0,5; 0,5^2) = {n1:.6f}   N(x; -0,5; 0,5^2) = {n2:.6f}")
print(f"p_t(x) = {pt:.6f}   (p_marj ile: {p_marj(t_, x_):.6f})")
print(f"sonsal ağırlıklar p(x1=+1|x) = {w1:.6f}   p(x1=-1|x) = {w2:.6f}   toplam = {w1 + w2:.6f}")
print(f"log oran = {math.log(float(w1 / w2)):.6f}  (2 x t a / sigma^2 = {2 * 0.25 * t_ / s_ ** 2:.6f})")
print(f"koşullu hızlar u(x|+1) = {c1:.6f}   u(x|-1) = {c2:.6f}")
um = w1 * c1 + w2 * c2
print(f"marjinal hız u_t(x) = {w1:.6f} * {c1:.6f} + {w2:.6f} * {c2:.6f} = {um:.6f}")
print(f"kapalı biçim (tanh(0,5) - 0,25)/0,5 = {u_marj(t_, x_):.6f}   tanh(0,5) = {math.tanh(0.5):.6f}")
print(f"önsel ağırlıklı (yanlış) ortalama 0,5 c1 + 0,5 c2 = {0.5 * c1 + 0.5 * c2:.6f}")

# ====================================================================== 2
baslik("2. Süreklilik denklemi: dp/dt + d(p u)/dx = 0 (otomatik türev)")


def kalinti(uf):
    ts, xs = torch.meshgrid(torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9], dtype=D),
                            torch.tensor([-1.2, -0.4, 0.25, 0.9, 1.5], dtype=D), indexing="ij")
    ts, xs = ts.reshape(-1).requires_grad_(True), xs.reshape(-1).requires_grad_(True)
    p = p_marj(ts, xs)
    dp_dt = torch.autograd.grad(p.sum(), ts, retain_graph=True)[0]
    akis = p * uf(ts, xs)
    dj_dx = torch.autograd.grad(akis.sum(), xs)[0]
    return (dp_dt + dj_dx).detach(), dp_dt.detach(), ts.detach(), xs.detach()


k, dpdt, ts, xs = kalinti(u_marj)
print(f"marjinal hız (sonsal ağırlıklı): en büyük |kalıntı| = {k.abs().max():.2e}   en büyük |dp/dt| = {dpdt.abs().max():.4f}")
for i in (7, 12, 17):
    print(f"  t = {ts[i]:.1f}  x = {xs[i]:+.2f}  dp/dt = {dpdt[i]:+.6f}  d(pu)/dx = {k[i] - dpdt[i]:+.6f}  toplam = {k[i]:+.1e}")
k2, _, _, _ = kalinti(lambda t, x: 0.5 * u_kos(t, x, 1.0) + 0.5 * u_kos(t, x, -1.0))
print(f"önsel ağırlıklı alan -x/(1-t): en büyük |kalıntı| = {k2.abs().max():.4f}")

# ====================================================================== 3
baslik("3. Marjinal hızın akışı p_t'yi üretir (RK4, 200000 örnek, KS ölçüsü)")
N3 = 200000
x0 = torch.randn(N3, dtype=D)


def ks(x, t):
    s = 1 - t
    xs_ = torch.sort(x).values
    cdf = 0.25 * (2 + torch.erf((xs_ - t) / (s * math.sqrt(2))) + torch.erf((xs_ + t) / (s * math.sqrt(2))))
    i = torch.arange(1, len(xs_) + 1, dtype=D)
    return max(float((i / len(xs_) - cdf).max()), float((cdf - (i - 1) / len(xs_)).max()))


print(f"KS 5% eşiği 1,36/sqrt(n) = {1.36 / math.sqrt(N3):.4f}")
for t in (0.25, 0.5, 0.9):
    xt = rk4(u_marj, x0, 0.0, t, int(round(t * 1000)))
    xw = rk4(lambda tt, x: -x / (1 - tt), x0, 0.0, t, int(round(t * 1000)))
    print(f"t = {t}: KS(marjinal alan akışı, p_t) = {ks(xt, t):.4f}   KS(önsel ağırlıklı alan akışı, p_t) = {ks(xw, t):.4f}")

# ====================================================================== 4
baslik("4. Anlık değişken değişimi: d/dt ln p_t(psi_t(x0)) = -div u_t (1B)")


def div_1b(t, x):
    x = x.detach().requires_grad_(True)
    return torch.autograd.grad(u_marj(t, x).sum(), x)[0]


x0b = torch.tensor([-1.5, -0.4, 0.7, 1.2], dtype=D)
ln_p0 = -0.5 * x0b ** 2 - math.log(SQ2PI)
for t_end in (0.5, 0.9):
    def f_aug(t, y):
        return torch.stack([u_marj(t, y[0]), -div_1b(t, y[0])])
    y = rk4(f_aug, torch.stack([x0b, ln_p0]), 0.0, t_end, 500)
    ln_dogru = torch.log(p_marj(t_end, y[0]))
    print(f"t = {t_end}: x_t = {np.round(y[0].numpy(), 4)}")
    print(f"   ln p_0 - integral div = {np.round(y[1].numpy(), 6)}")
    print(f"   ln p_t(x_t) (kapalı)  = {np.round(ln_dogru.numpy(), 6)}   en büyük fark = {(y[1] - ln_dogru).abs().max():.2e}")
tt0 = 0.5
print(f"div u_t(x) at t=0,5, x=0,25: {div_1b(tt0, torch.tensor([0.25], dtype=D))[0]:.6f}"
      f"   (kapalı: (t/(1-t)^2 sech^2(0,5) - 1)/(1-t) = {(2.0 / math.cosh(0.5) ** 2 - 1) / 0.5:.6f})")

# ====================================================================== 5
baslik("5. Hutchinson iz kestiricisi: E[z^T M z] = tr M")
g5 = torch.Generator().manual_seed(1)
M = torch.randn(5, 5, generator=g5, dtype=D)
Ssim = (M + M.T) / 2
fro2 = float((Ssim ** 2).sum())
kose2 = float((torch.diagonal(Ssim) ** 2).sum())
K5 = 2_000_000
zg = torch.randn(K5, 5, generator=g5, dtype=D)
zr = torch.randint(0, 2, (K5, 5), generator=g5).to(D) * 2 - 1
qg = torch.einsum("ki,ij,kj->k", zg, M, zg)
qr = torch.einsum("ki,ij,kj->k", zr, M, zr)
print(f"tr M = {torch.trace(M):.6f}   ||S||_F^2 = {fro2:.6f}   sum S_ii^2 = {kose2:.6f}   (S = (M + M^T)/2)")
print(f"Gauss z:      ortalama {qg.mean():.4f}   varyans {qg.var():.4f}   kuram 2||S||_F^2 = {2 * fro2:.4f}")
print(f"Rademacher z: ortalama {qr.mean():.4f}   varyans {qr.var():.4f}   kuram 2(||S||_F^2 - sum S_ii^2) = {2 * (fro2 - kose2):.4f}")
A2 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=D)           # elle örnek, tr A2 = 5
z2 = torch.tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=D)   # 4 Rademacher vektörünün hepsi
q2 = torch.einsum("ki,ij,kj->k", z2, A2, z2)
S2 = (A2 + A2.T) / 2
f2, k2_ = float((S2 ** 2).sum()), float((torch.diagonal(S2) ** 2).sum())
print(f"elle örnek A = [[1,2],[3,4]], tr A = {torch.trace(A2):.0f}: z^T A z (4 Rademacher z) = {q2.tolist()}   ortalama {q2.mean():.1f}   varyans {q2.var(unbiased=False):.1f}")
print(f"  ||S||_F^2 = {f2:.2f}   sum S_ii^2 = {k2_:.1f}   2(||S||_F^2 - sum S_ii^2) = {2 * (f2 - k2_):.1f}   Gauss kuramı 2||S||_F^2 = {2 * f2:.1f}")

# ====================================================================== 6
baslik("6. Gauss koşullu hız (Teorem 3, denklem (15)): OT, VE, VP")
SMIN_OT = 0.1
VMIN, VMAX = 0.01, 50.0          # VE: sigma(s) = VMIN (VMAX/VMIN)^s
BMIN, BMAX = 0.1, 20.0           # VP: beta(s) = BMIN + s (BMAX - BMIN)


def alfa_vp(s):
    return torch.exp(-0.5 * (BMIN * s + 0.5 * (BMAX - BMIN) * s ** 2))


def yol_ot(t, x1):
    return t * x1, 1 - (1 - SMIN_OT) * t


def yol_ve(t, x1):
    s = 1 - t
    return x1 + 0 * t, VMIN * (VMAX / VMIN) ** s


def yol_vp(t, x1):
    a = alfa_vp(1 - t)
    return a * x1, torch.sqrt(1 - a ** 2)


def u_gauss(yol, t, x, x1):
    """Denklem (15): u = sigma'/sigma (x - mu) + mu'; türevler otomatik."""
    t = torch.as_tensor(t, dtype=D)
    mu, sg = yol(t, x1)
    dsg = torch.autograd.functional.jacobian(lambda tt: yol(tt, x1)[1], t)
    dmu = torch.autograd.functional.jacobian(lambda tt: yol(tt, x1)[0], t)
    return dsg / sg * (x - mu) + dmu


g6 = torch.Generator().manual_seed(2)
x0g = torch.randn(5, 3, generator=g6, dtype=D)
x1g = torch.randn(5, 3, generator=g6, dtype=D) * 2
print(f"{'yol':>4}{'t_son':>7}{'en büyük |ODE(u) - psi_t|':>28}")
for ad, yol in (("OT", yol_ot), ("VE", yol_ve), ("VP", yol_vp)):
    mu0, sg0 = yol(torch.tensor(0.0, dtype=D), x1g)
    y0 = sg0 * x0g + mu0                          # psi_0(x0)
    y = rk4(lambda tt, x: u_gauss(yol, tt, x, x1g), y0, 0.0, 0.9, 400)
    mu9, sg9 = yol(torch.tensor(0.9, dtype=D), x1g)
    print(f"{ad:>4}{0.9:7.1f}{(y - (sg9 * x0g + mu9)).abs().max():28.2e}")
a1 = alfa_vp(torch.tensor(1.0, dtype=D))
print(f"VP: alpha(s=1) = {a1:.6f}, sigma_0 = {math.sqrt(1 - a1 ** 2):.6f}  (t = 0'da tam N(0,I) değil)")
# VP koşullu hız = olasılık akışı koşullu hızı (2011.13456 (13)), s = 1 - t
fark = 0.0
for t in (0.2, 0.5, 0.8):
    s = torch.tensor(1 - t, dtype=D)
    xr = torch.randn(5, 3, generator=g6, dtype=D)
    al = alfa_vp(s)
    skor = -(xr - al * x1g) / (1 - al ** 2)
    u_pf = 0.5 * (BMIN + (BMAX - BMIN) * s) * (xr + skor)
    fark = max(fark, float((u_pf - u_gauss(yol_vp, t, xr, x1g)).abs().max()))
print(f"VP: en büyük |u (15) - 1/2 beta (x + skor)| = {fark:.2e}")
# OT hedefi: u_t(psi_t(x0)|x1) = x1 - (1 - smin) x0  (denklem (23))
for t in (0.1, 0.5, 0.9):
    mu, sg = yol_ot(torch.tensor(t, dtype=D), x1g)
    ux = u_gauss(yol_ot, t, sg * x0g + mu, x1g)
    print(f"OT t = {t}: en büyük |u(psi_t(x0)|x1) - (x1 - {1 - SMIN_OT:.1f} x0)| = {(ux - (x1g - (1 - SMIN_OT) * x0g)).abs().max():.2e}")

# ====================================================================== 7
baslik("7. CFM ve FM gradyanları kuadratürle (veri {+1, -1}, OT, float64)")
NT, NE = 200, 120                      # Gauss-Legendre (t) ve Gauss-Hermite (eps) düğüm sayıları
gt, gw = np.polynomial.legendre.leggauss(NT)
tq = torch.tensor((gt + 1) / 2, dtype=D)
wt = torch.tensor(gw / 2, dtype=D)
ge, gwe = np.polynomial.hermite_e.hermegauss(NE)
eq = torch.tensor(ge, dtype=D)
we = torch.tensor(gwe / SQ2PI, dtype=D)
# düğümler: (t_k, a_i, eps_j); x = t a + (1-t) eps, ağırlık = w_t w_e / 2
TT = tq[:, None, None].expand(NT, 2, NE)
AA = A[None, :, None].expand(NT, 2, NE)
EE = eq[None, None, :].expand(NT, 2, NE)
XX = TT * AA + (1 - TT) * EE
WW = (wt[:, None, None] * we[None, None, :] * 0.5).expand(NT, 2, NE)


def mlp_basla(tohum, h=16):
    g = torch.Generator().manual_seed(tohum)
    return [(torch.randn(h, 2, generator=g, dtype=D) * 0.7).requires_grad_(),
            (torch.randn(h, generator=g, dtype=D) * 0.3).requires_grad_(),
            (torch.randn(h, generator=g, dtype=D) * 0.5).requires_grad_(),
            torch.zeros((), dtype=D).requires_grad_()]


def v_kucuk(p, x, t):
    z = torch.stack([x, t], -1) @ p[0].T + p[1]
    return torch.tanh(z) @ p[2] + p[3]


def kayiplar(p):
    v = v_kucuk(p, XX, TT)
    l_cfm = (WW * (v - (AA - EE)) ** 2).sum()                 # hedef u(x|a) = a - eps
    l_fm = (WW * (v - u_marj(TT, XX)) ** 2).sum()             # hedef marjinal hız
    return l_cfm, l_fm


for tohum in (0, 1):
    p = mlp_basla(tohum)
    l_cfm, l_fm = kayiplar(p)
    g_cfm = torch.autograd.grad(l_cfm, p, retain_graph=True)
    g_fm = torch.autograd.grad(l_fm, p)
    gerek = max(float((a - b).norm() / b.norm()) for a, b in zip(g_cfm, g_fm))
    gn = torch.cat([g.reshape(-1) for g in g_fm]).norm()
    print(f"tohum {tohum}: L_CFM = {l_cfm:.10f}  L_FM = {l_fm:.10f}  L_CFM - L_FM = {l_cfm - l_fm:.10f}")
    print(f"         ||grad L_FM|| = {gn:.6f}   en büyük göreli gradyan farkı = {gerek:.2e}")
e_u2 = float((WW * (AA - EE) ** 2).sum())
print(f"E||u(x|x1)||^2 = {e_u2:.6f} (kuram: a^2 + 1 = 2)   E||u_t(x)||^2 = {e_u2 - float((l_cfm - l_fm).detach()):.6f}")

# ====================================================================== 8
baslik("8. İki ay verisinde CFM eğitimi (OT yolu, sigma_min = 0,01)")
SMIN = 0.01


class HizAgi(nn.Module):
    def __init__(self, d=2, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))

    def forward(self, x, t):
        if not torch.is_tensor(t):
            t = torch.full((x.shape[0], 1), float(t))
        return self.net(torch.cat([x, t.reshape(-1, 1)], 1))


torch.manual_seed(0)
gen = torch.Generator().manual_seed(0)
model = HizAgi()
ADIM, B = 8000, 1024
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.0)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ADIM)
print(f"parametre sayısı = {sum(p.numel() for p in model.parameters())}   adım = {ADIM}   batch = {B}")
ort = 0.0
for adim in range(1, ADIM + 1):
    x1 = d5.iki_ay(B, gen=gen)
    x0 = torch.randn(B, 2, generator=gen)
    t = torch.rand(B, 1, generator=gen)
    xt = (1 - (1 - SMIN) * t) * x0 + t * x1                 # psi_t(x0), denklem (22)
    hedef = x1 - (1 - SMIN) * x0                            # denklem (23)
    kayip = ((model(xt, t) - hedef) ** 2).sum(1).mean()
    opt.zero_grad()
    kayip.backward()
    opt.step()
    sch.step()
    ort = 0.98 * ort + 0.02 * kayip.item() if adim > 1 else kayip.item()
    if adim % 1000 == 0:
        print(f"adım {adim:5d}  CFM kaybı (üstel ort.) {ort:.4f}")
print(f"eğitim süresi {time.time() - T0:.0f} sn (bölüm 1-8)")
model.eval()
for p_ in model.parameters():
    p_.requires_grad_(False)

# ====================================================================== 9
baslik("9. Euler örnekleme: adım sayısı taraması (5000 örnek, aynı başlangıç gürültüsü)")
NS = 5000
ge9 = torch.Generator().manual_seed(123)
x0s = torch.randn(NS, 2, generator=ge9)
ref = d5.iki_ay(NS, gen=ge9)
ref2 = d5.iki_ay(NS, gen=ge9)
yon = torch.randn(128, 2, generator=ge9)
yon = yon / yon.norm(dim=1, keepdim=True)


def kesit_w1(a, b):
    """Kesilmiş Wasserstein-1: 128 yönde izdüşüm, sıralı örneklerin ortalama mutlak farkı."""
    return float((torch.sort(a @ yon.T, 0).values - torch.sort(b @ yon.T, 0).values).abs().mean())


@torch.no_grad()
def euler(m, x, n):
    h = 1.0 / n
    for k in range(n):
        x = x + h * m(x, k * h)
    return x


@torch.no_grad()
def rk4_model(m, x, t1, n):
    return rk4(lambda t, z: m(z, t), x, 0.0, t1, n)


print(f"gürültü tabanı: iki bağımsız veri örneği arasında SW1 = {kesit_w1(ref, ref2):.4f}; "
      f"verinin aylara uzaklığı ortalaması = {d5.aylara_uzaklik(ref).mean():.4f}")
print(f"{'yöntem':>10}{'NFE':>6}{'SW1':>9}{'aylara uzaklık':>16}")
sonuc9 = {}
for n in (1, 2, 4, 8, 20, 100):
    xg = euler(model, x0s, n)
    sonuc9[n] = xg
    print(f"{'Euler':>10}{n:6d}{kesit_w1(xg, ref):9.4f}{d5.aylara_uzaklik(xg).mean():16.4f}")
xr = rk4_model(model, x0s, 1.0, 100)
print(f"{'RK4':>10}{400:6d}{kesit_w1(xr, ref):9.4f}{d5.aylara_uzaklik(xr).mean():16.4f}")
print(f"Euler 1 adım ile 100 adım örnekleri arasında ortalama uzaklık = {(sonuc9[1] - sonuc9[100]).norm(dim=1).mean():.4f}")
print(f"Euler 1 adım: örnek ortalaması {np.round(sonuc9[1].mean(0).numpy(), 3)}  std {np.round(sonuc9[1].std(0).numpy(), 3)}")
print(f"veri:          ortalama        {np.round(ref.mean(0).numpy(), 3)}  std {np.round(ref.std(0).numpy(), 3)}")
with torch.no_grad():
    c0 = model(x0s, 0.0) + (1 - SMIN) * x0s
print(f"t = 0: v(x,0) + 0,99 x  ortalama {np.round(c0.mean(0).numpy(), 3)}  std {np.round(c0.std(0).numpy(), 3)}  (kuram: E[x1] sabiti)")

# ====================================================================== 10
baslik("10. Ara t'lerde marjinal yol: veriden kurulan p_t ve model akışı (20000 örnek)")
ts10 = (0.0, 0.25, 0.5, 0.75, 1.0)
N10 = 20000
ge10 = torch.Generator().manual_seed(456)
x0s10 = torch.randn(N10, 2, generator=ge10)
x1t = d5.iki_ay(N10, gen=ge10)
x0t = torch.randn(N10, 2, generator=ge10)
x1t2 = d5.iki_ay(N10, gen=ge10)
x0t2 = torch.randn(N10, 2, generator=ge10)
print(f"{'t':>6}{'SW1(model, p_t)':>17}{'SW1(p_t, p_t) taban':>21}")
ust, alt = [], []
for t in ts10:
    sg = 1 - (1 - SMIN) * t
    pt_a = sg * x0t + t * x1t                      # p_t'den örnek (eğitim yolu)
    pt_b = sg * x0t2 + t * x1t2
    xm = x0s10 if t == 0.0 else rk4_model(model, x0s10, t, max(1, int(round(100 * t))))
    ust.append(pt_a)
    alt.append(xm)
    print(f"{t:6.2f}{kesit_w1(xm, pt_a):17.4f}{kesit_w1(pt_b, pt_a):21.4f}")

fig, ax = plt.subplots(2, 5, figsize=(11, 4.6), dpi=120, sharex=True, sharey=True)
for j, t in enumerate(ts10):
    for i, (veri, ad) in enumerate(((ust[j], "veriden kurulan $p_t$"), (alt[j], "model akışı"))):
        ax[i, j].scatter(veri[:1500, 0], veri[:1500, 1], s=2, alpha=0.5)
        ax[i, j].set_xlim(-3.5, 3.5)
        ax[i, j].set_ylim(-3.5, 3.5)
        ax[i, j].set_aspect("equal")
        if i == 0:
            ax[i, j].set_title(f"t = {t}".replace(".", ","), fontsize=10)
        if j == 0:
            ax[i, j].set_ylabel(ad, fontsize=9)
fig.tight_layout()
fig.savefig(CIKTI / "0016_marjinal_yol.png")
plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(11, 3.0), dpi=120, sharex=True, sharey=True)
for a_, n in zip(ax, (1, 2, 4, 20)):
    xg = sonuc9[n]
    a_.scatter(xg[:2000, 0], xg[:2000, 1], s=2, alpha=0.5)
    a_.set_title(f"Euler, {n} adım".replace(".", ","), fontsize=10)
    a_.set_xlim(-2, 3)
    a_.set_ylim(-1.5, 2)
    a_.set_aspect("equal")
fig.tight_layout()
fig.savefig(CIKTI / "0016_euler_adim.png")
plt.close(fig)

# yörüngeler ve hız alanı (t = 0,5)
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), dpi=120)
xy = x0s[:40]
zz = xy
izler = [zz]
with torch.no_grad():
    for k in range(100):
        zz = rk4(lambda t, z: model(z, t), zz, k / 100, (k + 1) / 100, 2)
        izler.append(zz)
izler = torch.stack(izler)
for i in range(40):
    ax[0].plot(izler[:, i, 0], izler[:, i, 1], lw=0.7, alpha=0.8)
ax[0].scatter(ref[:600, 0], ref[:600, 1], s=2, color="gray", alpha=0.4)
ax[0].set_title("model yörüngeleri (gri: veri)", fontsize=10)
ax[0].set_aspect("equal")
gx, gy = torch.meshgrid(torch.linspace(-2.5, 2.5, 18), torch.linspace(-2.5, 2.5, 18), indexing="xy")
gp = torch.stack([gx.reshape(-1), gy.reshape(-1)], 1)
with torch.no_grad():
    vv = model(gp, 0.5)
ax[1].quiver(gp[:, 0], gp[:, 1], vv[:, 0], vv[:, 1], color="C0", scale=40, width=0.004)
ax[1].set_title(r"hız alanı $v_\theta(x, 0{,}5)$", fontsize=10)
ax[1].set_aspect("equal")
fig.tight_layout()
fig.savefig(CIKTI / "0016_yorungeler.png")
plt.close(fig)

# 1B örnek şekli: yörüngeler ve marjinal hız
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), dpi=120)
x0y = torch.linspace(-2.5, 2.5, 21, dtype=D)
ysol = [x0y]
zz = x0y
for k in range(990):
    zz = rk4(u_marj, zz, k / 1000, (k + 1) / 1000, 1)
    ysol.append(zz)
ysol = torch.stack(ysol)
tg = torch.arange(991, dtype=D) / 1000
for i in range(21):
    ax[0].plot(tg, ysol[:, i], lw=0.8)
ax[0].set_xlabel("t")
ax[0].set_ylabel("x")
ax[0].set_title("marjinal alanın yörüngeleri (veri $\\pm 1$)", fontsize=10)
xg1 = torch.linspace(-2.5, 2.5, 400, dtype=D)
for t in (0.25, 0.5, 0.75):
    ax[1].plot(xg1, u_marj(t, xg1), label=f"t = {t}".replace(".", ","))
ax[1].axhline(0, color="gray", lw=0.5)
ax[1].set_xlabel("x")
ax[1].set_ylabel(r"$u_t(x)$")
ax[1].legend(fontsize=8)
ax[1].set_ylim(-6, 6)
fig.tight_layout()
fig.savefig(CIKTI / "0016_bir_boyut.png")
plt.close(fig)

# ====================================================================== 11
baslik("11. Sürekli normalizing flow ile olabilirlik (RK4 100 adım, t = 1 -> 0)")


def u_div(m, x, t, z=None):
    """Hız ve diverjans. z None ise tam iz (d geri geçiş); değilse Hutchinson (1 geri geçiş)."""
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        u = m(x, t)
        if z is None:
            div = sum(torch.autograd.grad(u[:, i].sum(), x, retain_graph=True)[0][:, i] for i in range(x.shape[1]))
        else:
            div = (torch.autograd.grad((u * z).sum(), x)[0] * z).sum(1)
    return u.detach(), div.detach()


def ln_p1(m, x1, n=100, z=None):
    """ln p_1(x1) = ln p_0(x_0) - integral_0^1 div u_t dt; ODE geriye (tau = 1 - t) çözülür."""
    state = (x1, torch.zeros(x1.shape[0]))

    def f(tau, s):
        u, dv = u_div(m, s[0], 1.0 - tau, z)
        return (-u, dv)

    h = 1.0 / n
    tau = 0.0
    x, c = state
    for _ in range(n):
        k1 = f(tau, (x, c))
        k2 = f(tau + h / 2, (x + h / 2 * k1[0], c + h / 2 * k1[1]))
        k3 = f(tau + h / 2, (x + h / 2 * k2[0], c + h / 2 * k2[1]))
        k4 = f(tau + h, (x + h * k3[0], c + h * k3[1]))
        x = x + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        c = c + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        tau += h
    return -0.5 * (x ** 2).sum(1) - math.log(2 * math.pi) - c


test = d5.iki_ay(2000, gen=ge9)
lp_tam = ln_p1(model, test)
print(f"test NLL (tam iz, 2000 nokta)         = {-lp_tam.mean():.4f} nat")
gz = torch.Generator().manual_seed(7)
lp_h = []
for _ in range(8):
    z = torch.randint(0, 2, test.shape, generator=gz).float() * 2 - 1
    lp_h.append(ln_p1(model, test, z=z))
lp_h = torch.stack(lp_h)
print(f"test NLL (Hutchinson, 1 prob)         = {-lp_h[0].mean():.4f} nat   (8 bağımsız koşunun ortalaması: {-lp_h.mean():.4f})")
print(f"nokta başına |tek prob - tam iz|: ortalama {(lp_h[0] - lp_tam).abs().mean():.4f}   8 prob ortalaması: {(lp_h.mean(0) - lp_tam).abs().mean():.4f}")
nn_ = 100
print(f"NFE: olabilirlik hesabı = {4 * nn_} ağ çağrısı / örnek (RK4, {nn_} adım); CFM eğitim adımı = 1 ağ çağrısı / örnek")
# normalizasyon denetimi: ızgara üzerinde integral
gxs = torch.linspace(-3.0, 3.0, 121)
gys = torch.linspace(-2.5, 2.5, 101)
gxx, gyy = torch.meshgrid(gxs, gys, indexing="xy")
gnok = torch.stack([gxx.reshape(-1), gyy.reshape(-1)], 1)
lp_g = ln_p1(model, gnok, n=50)
hucre = float((gxs[1] - gxs[0]) * (gys[1] - gys[0]))
print(f"ızgara [-3,3] x [-2,5; 2,5] üzerinde  integral p_1 dx = {torch.exp(lp_g).sum() * hucre:.4f}  (beklenen yakın 1)")
print(f"Gauss N(0, I) tabanı NLL (test) = {(0.5 * (test ** 2).sum(1) + math.log(2 * math.pi)).mean():.4f} nat")

# ====================================================================== 12
baslik("12. Tam iz ve Hutchinson maliyeti (rastgele MLP, batch 128)")
print(f"{'d':>5}{'tam iz geri geçiş':>20}{'Hutchinson geri geçiş':>24}{'tam iz ms':>12}{'Hutch. ms':>12}{'|iz| ort.':>11}{'tek prob std':>14}")
for d in (2, 64, 256):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(d + 1, 256), nn.Tanh(), nn.Linear(256, d))
    net.requires_grad_(False)

    def mm(x, t):
        return net(torch.cat([x, torch.full((x.shape[0], 1), float(t))], 1))

    xb = torch.randn(128, d)
    u_div(mm, xb, 0.5)                      # ısınma (ilk çağrı yavaş)
    t_a = time.perf_counter()
    _, dv_tam = u_div(mm, xb, 0.5)
    t_b = time.perf_counter()
    zb = torch.randint(0, 2, xb.shape).float() * 2 - 1
    _, dv_h = u_div(mm, xb, 0.5, zb)
    t_c = time.perf_counter()
    hata = []
    for _ in range(50):
        zz2 = torch.randint(0, 2, xb.shape).float() * 2 - 1
        hata.append(u_div(mm, xb, 0.5, zz2)[1])
    hata = torch.stack(hata)
    gos = float(hata.std(0).mean())
    print(f"{d:5d}{d:20d}{1:24d}{(t_b - t_a) * 1000:12.1f}{(t_c - t_b) * 1000:12.1f}{dv_tam.abs().mean():11.3f}{gos:14.3f}")
print(f"toplam süre {time.time() - T0:.0f} sn")
