"""Ders 0017 — Rectified flow ve düz yollar.

Zaman kuralı: t = 0 gürültü X0, t = 1 veri X1; X_t = t X1 + (1-t) X0 (Rectified Flow 2209.03003, (1)).
Bölümler:
  1. Elle örnek: iki doğru bir noktada kesişir; marjinal hız ve akış yörüngeleri (1B, X1 in {+1,-1}).
  2. Bir düzeltme sonrası eşleşme Z1 = işaret(Z0): maliyet 2 - 2 sqrt(2/pi) ve tek Euler adımı.
  3. Düzlük S, kesişme ölçüsü V ve özdeşlik (13) kuadratür ve benzetimle.
  4. Gauss gürültülü rectified flow = difüzyon takvimi: v/eps/x1 dönüşümü, SNR, DDIM = Euler.
  5. Zaman örneklemesi: logit-normal yoğunluğu ve ağırlık.
  6. İki ay verisi: 1-, 2-, 3-rectified flow (reflow turları), maliyet, düzlük, Euler NFE taraması.
  7. Tek adım damıtma.
  8. Logit-normal ve düzgün zaman örneklemesiyle eğitimin karşılaştırması.
  9. Şekiller.
Yalnız CPU (2B veri, küçük MLP). Ders 0005'ten iki_ay ve aylara_uzaklik içe aktarılır. Tohum sabit. Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0017_rectified_flow.py > asama-6/kod/cikti/0017_cikti.txt
"""
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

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


# >>> rk4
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
# <<< rk4


# >>> bir_boyut
def u_marj(t, x):
    """1B, X0 ~ N(0,1), X1 in {+1,-1}: v(x,t) = E[X1 - X0 | X_t = x] = (tanh(x t/(1-t)^2) - x)/(1-t)."""
    return (torch.tanh(x * t / (1 - t) ** 2) - x) / (1 - t)


def v_iki(t, x):
    """Bir düzeltmeden sonraki alan (Z1 = işaret(Z0)): v(x,t) = (işaret(x) - x)/(1-t)."""
    return (torch.sign(x) - x) / (1 - t)


def npdf(x):
    return math.exp(-0.5 * x * x) / SQ2PI
# <<< bir_boyut

# ====================================================================== 1
baslik("1. Elle örnek: iki doğru t = 0,5'te x = 0,25 noktasında kesişir")
A0, A1, B0, B1 = -0.5, 1.0, 1.5, -1.0
tt = 0.5
print(f"doğru A: x0 = {A0:+.1f}, x1 = {A1:+.1f};  doğru B: x0 = {B0:+.1f}, x1 = {B1:+.1f}")
print(f"t = 0,5 konumları: A {tt * A1 + (1 - tt) * A0:.4f}   B {tt * B1 + (1 - tt) * B0:.4f}")
print(f"hızlar X1 - X0: A {A1 - A0:+.4f}   B {B1 - B0:+.4f}")
fa, fb = npdf(A0), npdf(B0)
wa, wb = fa / (fa + fb), fb / (fa + fb)
print(f"gürültü yoğunlukları N(x0) A: {fa:.6f}   B: {fb:.6f}   oran = {fa / fb:.6f}  (e = {math.e:.6f})")
print(f"sonsal ağırlıklar A: {wa:.6f}   B: {wb:.6f}")
vm = wa * (A1 - A0) + wb * (B1 - B0)
print(f"marjinal hız v(0,25; 0,5) = {wa:.6f} * {A1 - A0:.4f} + {wb:.6f} * {B1 - B0:.4f} = {vm:.6f}")
print(f"kapalı biçim (tanh(0,5) - 0,25)/0,5 = {float(u_marj(0.5, torch.tensor(0.25, dtype=D))):.6f}")
for adi, z0 in (("A", A0), ("B", B0)):
    z0t = torch.tensor([z0], dtype=D)
    zh = float(rk4(u_marj, z0t, 0.0, 0.5, 500))
    z1 = float(rk4(u_marj, z0t, 0.0, 0.999, 2000))
    dogru = z0 + 0.5 * (A1 - A0 if adi == "A" else B1 - B0)
    print(f"akış, z0 = {z0:+.1f} (doğru {adi}): Z_0,5 = {zh:+.4f} (doğru üzerinde {dogru:+.4f});  Z_0,999 = {z1:+.4f}")

# ====================================================================== 2
baslik("2. Bir düzeltme sonrası eşleşme: Z1 = işaret(Z0), maliyet ve tek adım")
N2 = 400000
g2 = torch.Generator().manual_seed(1)
z0 = torch.randn(N2, dtype=D, generator=g2)
z1 = rk4(u_marj, z0, 0.0, 0.999, 4000)
print(f"RK4 (4000 adım) ile t = 0,999'a kadar akıtıldı, {N2} örnek")
print(f"işaret(Z_0,999) = işaret(z0) oranı = {float((torch.sign(z1) == torch.sign(z0)).double().mean()):.6f}")
print(f"en büyük | |Z_0,999| - 1 | = {float((z1.abs() - 1).abs().max()):.6f}")
zc = ((torch.sign(z1) - z0) ** 2).mean()
print(f"E(Z1 - Z0)^2 = {float(zc):.4f}   kuram 2 - 2 sqrt(2/pi) = {2 - 2 * math.sqrt(2 / math.pi):.4f}")
print(f"bağımsız eşleşme: E(X1 - X0)^2 = 1 + 1 = 2   (benzetim: {float(((torch.sign(torch.randn(N2, dtype=D, generator=g2)) - torch.randn(N2, dtype=D, generator=g2)) ** 2).mean()):.4f})")
print(f"2-rectified alan, tek Euler adımı z0 + v(z0, 0): en büyük |sonuç - işaret(z0)| = "
      f"{float((z0 + v_iki(0.0, z0) - torch.sign(z0)).abs().max()):.2e}")
print(f"örnek z0 = 0,7: Z_t = 0,7 + 0,3 t;  v_iki(0,5; Z_0,5 = 0,85) = {float(v_iki(0.5, torch.tensor(0.85, dtype=D))):.4f}  (Z1 - Z0 = 0,3000)")

# ====================================================================== 3
baslik("3. Düzlük S, kesişme ölçüsü V ve özdeşlik: E|X1-X0|^2 - E|Z1-Z0|^2 = S(Z) + V")
gh_x, gh_w = np.polynomial.hermite_e.hermegauss(200)
gh_w = torch.tensor(gh_w / gh_w.sum(), dtype=D)
gh_x = torch.tensor(gh_x, dtype=D)
gl_x, gl_w = np.polynomial.legendre.leggauss(400)
gl_t = torch.tensor(0.5 * (gl_x + 1), dtype=D)
gl_w = torch.tensor(0.5 * gl_w, dtype=D)
V = torch.zeros((), dtype=D)
M = torch.zeros((), dtype=D)
for t, w in zip(gl_t, gl_w):
    for x1 in (1.0, -1.0):
        xt = (1 - t) * gh_x + t * x1
        v = u_marj(t, xt)
        V = V + w * 0.5 * (gh_w * (x1 - gh_x - v) ** 2).sum()
        M = M + w * 0.5 * (gh_w * v ** 2).sum()
costX = 2.0
costZ = 2 - 2 * math.sqrt(2 / math.pi)
print(f"V(X0,X1) = integral E|X1 - X0 - v(X_t,t)|^2 dt = {float(V):.6f}   (kuadratür: Gauss-Hermite 200 x Gauss-Legendre 400)")
print(f"integral E v(X_t,t)^2 dt = {float(M):.6f}   S(Z) = M - E|Z1-Z0|^2 = {float(M) - costZ:.6f}")
# benzetimle S: yörünge boyunca E|v(Z_t,t) - (Z1 - Z0)|^2
NS3, K3, TE = 200000, 4000, 0.999
zs = torch.randn(NS3, dtype=D, generator=torch.Generator().manual_seed(2))
z_ilk, h3, tg, vs = zs.clone(), TE / K3, 0.0, []
x_ = zs
for k in range(K3):
    vs.append(u_marj(tg, x_))
    k1 = u_marj(tg, x_)
    k2 = u_marj(tg + h3 / 2, x_ + h3 / 2 * k1)
    k3 = u_marj(tg + h3 / 2, x_ + h3 / 2 * k2)
    k4 = u_marj(tg + h3, x_ + h3 * k3)
    x_ = x_ + h3 / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    tg += h3
vs.append(u_marj(TE, x_))
delta = x_ + (1 - TE) * vs[-1] - z_ilk                 # Z1 - Z0 (son nokta bir Euler adımıyla t = 1'e uzatıldı)
sk = torch.stack([((v - delta) ** 2).mean() for v in vs])
S_sim = float(torch.trapezoid(sk, dx=h3))
costZ_sim = float((delta ** 2).mean())
print(f"benzetim: E|Z1-Z0|^2 = {costZ_sim:.6f}   S(Z) = {S_sim:.6f}")
print(f"sol taraf  E|X1-X0|^2 - E|Z1-Z0|^2 = {costX - costZ:.6f}")
print(f"sağ taraf  S(Z) + V               = {float(M) - costZ + float(V):.6f}   (benzetimli S ile: {S_sim + float(V):.6f})")
print("2-rectified akış (Z1 = işaret(Z0)): her yörüngede v = işaret(z0) - z0 sabit => S = 0;")
print(f"  V = E|X1-X0|^2 - integral E v^2 dt = {costZ:.6f} - {costZ:.6f} = 0 (çiftin doğruları kesişmez)")

# ====================================================================== 4
baslik("4. Gauss gürültülü rectified flow = difüzyon takvimi (alpha_t = t, sigma_t = 1 - t)")
t4 = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], dtype=D)
print(f"{'t':>6}{'SNR=t^2/(1-t)^2':>18}{'lambda=ln SNR':>15}{'abar (VP eşleşen)':>19}{'(1-t)/t ağırlık':>17}")
for t in t4:
    snr = float(t ** 2 / (1 - t) ** 2)
    print(f"{float(t):6.2f}{snr:18.4f}{math.log(snr):15.4f}{float(t ** 2 / (t ** 2 + (1 - t) ** 2)):19.4f}{float((1 - t) / t):17.4f}")
g4 = torch.Generator().manual_seed(3)
x1r = torch.randn(5, dtype=D, generator=g4)
e_r = torch.randn(5, dtype=D, generator=g4)
tr = 0.3
xr = tr * x1r + (1 - tr) * e_r
vr = x1r - e_r
print(f"dönüşüm denetimi (t = 0,3): en büyük |eps - (x_t - t v)| = {float((e_r - (xr - tr * vr)).abs().max()):.2e}, "
      f"en büyük |x1 - (x_t + (1-t) v)| = {float((x1r - (xr + (1 - tr) * vr)).abs().max()):.2e}")
# 1B örnekte en iyi tahmin edicilerin dönüşümü: x1_hat, eps_hat, v_hat
xq = torch.tensor([0.25], dtype=D)
tq = 0.5
x1h = torch.tanh(xq * tq / (1 - tq) ** 2)
eh = (xq - tq * x1h) / (1 - tq)
print(f"t = 0,5, x = 0,25: x1_hat = tanh(0,5) = {float(x1h):.6f}   eps_hat = (x - t x1_hat)/(1-t) = {float(eh):.6f}   "
      f"v_hat = x1_hat - eps_hat = {float(x1h - eh):.6f}   (bölüm 1: {vm:.6f})")
print(f"eps_hat = x - t v_hat = {float(xq - tq * (x1h - eh)):.6f}   x1_hat = x + (1-t) v_hat = {float(xq + (1 - tq) * (x1h - eh)):.6f}")
# DDIM (eta = 0) VP değişkeninde = RF Euler (x = s y); tam sonsal ortalamalarla
print("DDIM (eta = 0, abar_t = t^2/(t^2+(1-t)^2)) ve rectified flow Euler: aynı zaman ızgarası, aynı gürültü, 10000 örnek")
x0d = torch.randn(10000, dtype=D, generator=torch.Generator().manual_seed(4))
print(f"{'N':>4}{'en büyük |fark|':>18}{'ortalama |son nokta|':>22}")
for n in (1, 2, 4, 8, 20):
    ts_ = [k / n for k in range(n + 1)]
    xe = x0d.clone()
    for k in range(n):
        xe = xe + (ts_[k + 1] - ts_[k]) * u_marj(ts_[k], xe)
    y = x0d.clone()
    for k in range(n):
        t, tp = ts_[k], ts_[k + 1]
        s, sp = math.sqrt(t * t + (1 - t) ** 2), math.sqrt(tp * tp + (1 - tp) ** 2)
        x = s * y
        x1h_ = torch.tanh(x * t / (1 - t) ** 2)
        eh_ = (x - t * x1h_) / (1 - t)
        ab = tp * tp / sp ** 2
        y = math.sqrt(ab) * x1h_ + math.sqrt(1 - ab) * eh_
    xd = math.sqrt(1.0) * y                 # s_1 = 1
    print(f"{n:4d}{float((xe - xd).abs().max()):18.2e}{float(xe.abs().mean()):22.6f}")

# ====================================================================== 5
baslik("5. Zaman örneklemesi: logit-normal yoğunluğu (m = 0, s = 1) ve ağırlık")
g5 = torch.Generator().manual_seed(5)
u5 = torch.randn(2000000, dtype=D, generator=g5)
t5 = torch.sigmoid(u5)


def pi_ln(t, m=0.0, s=1.0):
    lg = math.log(t / (1 - t))
    return math.exp(-((lg - m) ** 2) / (2 * s * s)) / (s * SQ2PI * t * (1 - t))


print(f"{'t':>7}{'düzgün':>9}{'logit-normal':>14}{'w=(1-t)/t':>12}{'w*pi':>9}")
for t in (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
    print(f"{t:7.2f}{1.0:9.4f}{pi_ln(t):14.4f}{(1 - t) / t:12.4f}{(1 - t) / t * pi_ln(t):9.4f}")
ort = float(((t5 > 0.25) & (t5 < 0.75)).double().mean())
uc = float(((t5 < 0.1) | (t5 > 0.9)).double().mean())
print(f"P(0,25 < t < 0,75): düzgün 0,5000   logit-normal {ort:.4f}  (kuram 2 Phi(ln 3) - 1 = {math.erf(math.log(3) / math.sqrt(2)):.4f})")
print(f"P(t < 0,1 veya t > 0,9): düzgün 0,2000   logit-normal {uc:.4f}  (kuram 2 (1 - Phi(ln 9)) = {1 - math.erf(math.log(9) / math.sqrt(2)):.4f})")

# ====================================================================== 6
baslik("6. İki ay verisi: 1-, 2-, 3-rectified flow (OT yolu, sigma_min = 0)")


# >>> hiz_agi
class HizAgi(nn.Module):
    """Ders 0016'daki hız ağının aynısı: (x, t) -> v."""

    def __init__(self, d=2, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))

    def forward(self, x, t):
        if not torch.is_tensor(t):
            t = torch.full((x.shape[0], 1), float(t))
        return self.net(torch.cat([x, t.reshape(-1, 1)], 1))
# <<< hiz_agi


# >>> egit
def egit(model, ornekle, tornekle, gen, adim=8000, B=1024, lr=2e-3):
    """Rectified flow kaybı (1): E | (x1 - x0) - v(t x1 + (1-t) x0, t) |^2. Son 500 adımın kayıp ortalamasını verir."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adim)
    son = []
    for i in range(1, adim + 1):
        x0, x1 = ornekle(B, gen)
        t = tornekle(B, gen)
        xt = t * x1 + (1 - t) * x0
        kayip = ((model(xt, t) - (x1 - x0)) ** 2).sum(1).mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
        sch.step()
        if i > adim - 500:
            son.append(kayip.item())
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return float(np.mean(son))


def bagimsiz(B, gen):
    return torch.randn(B, 2, generator=gen), d5.iki_ay(B, gen=gen)


def cift_havuzu(z0, z1):
    def ornekle(B, gen):
        i = torch.randint(0, z0.shape[0], (B,), generator=gen)
        return z0[i], z1[i]
    return ornekle


def duzgun_t(B, gen):
    return torch.rand(B, 1, generator=gen)


def logit_normal_t(B, gen):
    return torch.sigmoid(torch.randn(B, 1, generator=gen))
# <<< egit


# >>> akis
@torch.no_grad()
def akit(m, x, n=50, bitis=1.0):
    """RK4 ile dx/dt = v(x,t), t = 0'dan `bitis`e (n adım, 4n ağ çağrısı)."""
    return rk4(lambda t, z: m(z, t), x, 0.0, bitis, n)


@torch.no_grad()
def euler(m, x, n):
    h = 1.0 / n
    for k in range(n):
        x = x + h * m(x, k * h)
    return x


@torch.no_grad()
def yorunge(m, x, n=40):
    """Euler değil RK4 ile n adımda yörünge: t_k düğümlerinde (z_k, v(z_k, t_k))."""
    h = 1.0 / n
    zs, vs = [x], [m(x, 0.0)]
    for k in range(n):
        x = rk4(lambda t, z: m(z, t), x, k * h, (k + 1) * h, 1)
        zs.append(x)
        vs.append(m(x, (k + 1) * h))
    return torch.stack(zs), torch.stack(vs)


def duzluk(m, x0, n=40):
    """S(Z) = integral_0^1 E | (Z1 - Z0) - v(Z_t, t) |^2 dt, denklem (3); yamuk kuralı."""
    zs, vs = yorunge(m, x0, n)
    d = zs[-1] - zs[0]
    ik = ((vs - d) ** 2).sum(2).mean(1)
    return float(torch.trapezoid(ik, dx=1.0 / n))
# <<< akis


NS = 5000
ge = torch.Generator().manual_seed(123)
x0s = torch.randn(NS, 2, generator=ge)
ref = d5.iki_ay(NS, gen=ge)
ref2 = d5.iki_ay(NS, gen=ge)
yon = torch.randn(128, 2, generator=ge)
yon = yon / yon.norm(dim=1, keepdim=True)


def kesit_w1(a, b):
    """Ders 0016'daki kesilmiş Wasserstein-1: 128 yönde izdüşüm, sıralı örneklerin ortalama mutlak farkı."""
    return float((torch.sort(a @ yon.T, 0).values - torch.sort(b @ yon.T, 0).values).abs().mean())


print(f"gürültü tabanı: iki bağımsız veri örneği arasında SW1 = {kesit_w1(ref, ref2):.4f}; "
      f"verinin aylara uzaklığı ortalaması = {d5.aylara_uzaklik(ref).mean():.4f}")

NP = 200000
gp = torch.Generator().manual_seed(7)
z0_ = torch.randn(NP, 2, generator=gp)
z1_ = d5.iki_ay(NP, gen=gp)
c_x = float(((z1_ - z0_) ** 2).sum(1).mean())
print(f"bağımsız eşleşme (X0, X1): E|X1 - X0|^2 = {c_x:.4f}  ({NP} çift)")
n_ot = 3000
a_ = torch.randn(n_ot, 2, generator=gp)
b_ = d5.iki_ay(n_ot, gen=gp)
cm = torch.cdist(a_, b_) ** 2
ri, ci = linear_sum_assignment(cm.numpy().astype(np.float64))
c_ot = float(cm[ri, ci].mean())
print(f"en iyi atama (Macar yöntemi, {n_ot} + {n_ot} nokta): ortalama |x1 - x0|^2 = {c_ot:.4f}  (alt sınır için yaklaşık W2^2; küçük n yukarı yanlı)")

modeller, kayiplar, ciftler = {}, {}, {0: (z0_, z1_)}
adim_sure = {}
for k in (1, 2, 3):
    t_bas = time.time()
    torch.manual_seed(10 + k)
    m = HizAgi()
    gen_k = torch.Generator().manual_seed(100 + k)
    if k == 1:
        ornek, lr = bagimsiz, 2e-3
    else:
        m.load_state_dict(modeller[k - 1].state_dict())      # bir önceki akıştan başla
        for p in m.parameters():
            p.requires_grad_(True)
        ornek, lr = cift_havuzu(*ciftler[k - 1]), 1e-3
    kayiplar[k] = egit(m, ornek, duzgun_t, gen_k, lr=lr)
    modeller[k] = m
    g_ = torch.Generator().manual_seed(200 + k)
    z0n = torch.randn(NP, 2, generator=g_)
    z1n = torch.cat([akit(m, z0n[i:i + 50000], 50) for i in range(0, NP, 50000)])
    ciftler[k] = (z0n, z1n)
    adim_sure[k] = time.time() - t_bas
    print(f"{k}-rectified flow: eğitim kaybı (son 500 adım ort.) = {kayiplar[k]:.4f};  yeni çiftler Z^{k}: "
          f"E|Z1-Z0|^2 = {float(((z1n - z0n) ** 2).sum(1).mean()):.4f}  ({adim_sure[k]:.0f} sn)")

zt = akit(modeller[1], x0s[:2000], 50)
zt2 = akit(modeller[1], x0s[:2000], 200)
print(f"ODE çözücü tutarlılığı (1-rectified, 2000 nokta): RK4 50 adım ile 200 adım arası en büyük fark = {float((zt - zt2).abs().max()):.2e}")

print(f"\n{'k':>3}{'E|Z1-Z0|^2':>13}{'X maliyetine oran':>19}{'S(Z^k)':>10}{'eğitim kaybı':>14}{'S + kayıp':>11}{'maliyet düşüşü':>16}")
S = {}
for k in (1, 2, 3):
    S[k] = duzluk(modeller[k], x0s[:20000], 40)
    ck = float(((ciftler[k][1] - ciftler[k][0]) ** 2).sum(1).mean())
    cprev = float(((ciftler[k - 1][1] - ciftler[k - 1][0]) ** 2).sum(1).mean())
    print(f"{k:3d}{ck:13.4f}{ck / c_x:19.4f}{S[k]:10.4f}{kayiplar[k]:14.4f}{S[k] + kayiplar[k]:11.4f}{cprev - ck:16.4f}")
print(f"(0. satır) bağımsız eşleşme: E|X1-X0|^2 = {c_x:.4f}; en iyi atama {c_ot:.4f}")
print("Özdeşlik (13): maliyet düşüşü = S(Z^k) + V(Z^(k-1) çifti); eğitim kaybı V'nin üst sınırıdır (V + yaklaşım hatası).")
toplam = sum(S[k] + kayiplar[k] for k in (1, 2, 3))
print(f"Teorem 3.7 toplamı (k = 1..3): sum (S + kayıp) = {toplam:.4f}  <=  E|X1-X0|^2 = {c_x:.4f}?  {toplam <= c_x}")

print("\nEuler örnekleme: adım sayısı taraması (5000 örnek, aynı başlangıç gürültüsü)")
print(f"{'akış':>8}{'NFE':>6}{'SW1':>9}{'aylara uzaklık':>16}")
sonuc = {}
for k in (1, 2, 3):
    for n in (1, 2, 4, 8, 20, 100):
        xg = euler(modeller[k], x0s, n)
        sonuc[(k, n)] = xg
        print(f"{str(k) + '-RF':>8}{n:6d}{kesit_w1(xg, ref):9.4f}{d5.aylara_uzaklik(xg).mean():16.4f}")
for k in (1, 2):
    xg = sonuc[(k, 1)]
    print(f"{k}-RF, 1 Euler adımı: örnek ortalaması {np.round(xg.mean(0).numpy(), 3)}  std {np.round(xg.std(0).numpy(), 3)}")
print(f"veri:                ortalama        {np.round(ref.mean(0).numpy(), 3)}  std {np.round(ref.std(0).numpy(), 3)}")
sapma = [float((sonuc[(k, 1)] - sonuc[(k, 100)]).norm(dim=1).mean()) for k in (1, 2, 3)]
print(f"1 adım ile 100 adım örnekleri arasında ortalama uzaklık: 1-RF {sapma[0]:.4f}  2-RF {sapma[1]:.4f}  3-RF {sapma[2]:.4f}")

# t'ye göre kayıp profili (1-RF, eğitimden bağımsız çiftlerle)
gq = torch.Generator().manual_seed(8)
xq0, xq1 = bagimsiz(200000, gq)
print("\n1-rectified flow: kayıp E|v_theta - (x1 - x0)|^2, t dilimlerine göre (200000 bağımsız çift)")
print(f"{'dilim':>12}{'kayıp':>9}")
tq_ = torch.rand(200000, 1, generator=gq)
with torch.no_grad():
    lq = ((modeller[1](tq_ * xq1 + (1 - tq_) * xq0, tq_) - (xq1 - xq0)) ** 2).sum(1)
for a in range(10):
    mk = (tq_[:, 0] >= a / 10) & (tq_[:, 0] < (a + 1) / 10)
    print(f"  [{a / 10:.1f}, {(a + 1) / 10:.1f}){float(lq[mk].mean()):9.4f}")
print(f"kayıp tabanı t = 0 için Var(X1) = {float(xq1.var(0).sum()):.4f}; t = 1 için E|X0|^2 = {float((xq0 ** 2).sum(1).mean()):.4f}")

# ====================================================================== 7
baslik("7. Tek adım damıtma: z1 ~ z0 + f(z0), kayıp E|(z1 - z0) - f(z0)|^2 (denklem (1)'in t = 0 terimi)")


# >>> damit
class Damit(nn.Module):
    """Yalnız z0 alan ağ: tek adımlı model T(z0) = z0 + f(z0)."""

    def __init__(self, d=2, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))

    def forward(self, z):
        return z + self.net(z)


def damit_egit(z0, z1, gen, adim=8000, B=1024, lr=2e-3):
    f = Damit()
    opt = torch.optim.AdamW(f.parameters(), lr=lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adim)
    for i in range(adim):
        j = torch.randint(0, z0.shape[0], (B,), generator=gen)
        kayip = ((f(z0[j]) - z1[j]) ** 2).sum(1).mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
        sch.step()
    f.eval()
    return f, kayip.item()
# <<< damit


print(f"{'yöntem':>34}{'NFE':>5}{'SW1':>9}{'aylara uzaklık':>16}")
damit = {}
for k in (1, 2):
    torch.manual_seed(30 + k)
    f, son = damit_egit(*ciftler[k], torch.Generator().manual_seed(300 + k))
    damit[k] = f
    with torch.no_grad():
        xg = f(x0s)
    print(f"{'damıtılmış ' + str(k) + '-RF (z0 -> z1)':>34}{1:5d}{kesit_w1(xg, ref):9.4f}{d5.aylara_uzaklik(xg).mean():16.4f}")
    print(f"{str(k) + '-RF, 1 Euler adımı (damıtmasız)':>34}{1:5d}{kesit_w1(sonuc[(k, 1)], ref):9.4f}{d5.aylara_uzaklik(sonuc[(k, 1)]).mean():16.4f}")
    print(f"{str(k) + '-RF, 100 Euler adımı':>34}{100:5d}{kesit_w1(sonuc[(k, 100)], ref):9.4f}{d5.aylara_uzaklik(sonuc[(k, 100)]).mean():16.4f}")

# ====================================================================== 8
baslik("8. Zaman örneklemesi: düzgün ve logit-normal (m = 0, s = 1), 1-RF, aynı adım sayısı")
torch.manual_seed(11)
m_ln = HizAgi()
kay_ln = egit(m_ln, bagimsiz, logit_normal_t, torch.Generator().manual_seed(101), lr=2e-3)
print(f"logit-normal eğitim kaybı (son 500 adım) = {kay_ln:.4f}   düzgün: {kayiplar[1]:.4f}  (kayıplar farklı t dağılımında; karşılaştırılamaz)")
print(f"{'t örnekleme':>14}{'NFE':>6}{'SW1':>9}{'aylara uzaklık':>16}")
for ad, mm in (("düzgün", modeller[1]), ("logit-normal", m_ln)):
    for n in (1, 2, 4, 8, 20):
        xg = euler(mm, x0s, n)
        print(f"{ad:>14}{n:6d}{kesit_w1(xg, ref):9.4f}{d5.aylara_uzaklik(xg).mean():16.4f}")

# ====================================================================== 9
baslik("9. Şekiller")
ge9 = torch.Generator().manual_seed(9)
x0y = torch.randn(25, 2, generator=ge9)
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True, sharey=True)
for a_, k in zip(ax, (1, 2, 3)):
    zs_, _ = yorunge(modeller[k], x0y, 40)
    for j in range(25):
        a_.plot(zs_[:, j, 0], zs_[:, j, 1], lw=0.9, color="#4c78a8", alpha=0.8)
    a_.scatter(zs_[0, :, 0], zs_[0, :, 1], s=12, color="#e45756", zorder=3)
    a_.scatter(zs_[-1, :, 0], zs_[-1, :, 1], s=12, color="#54a24b", zorder=3)
    a_.set_title(f"{k}-rectified flow, S = {S[k]:.3f}")
    a_.set_aspect("equal")
ax[0].legend(handles=[plt.Line2D([], [], marker="o", ls="", color="#e45756", label="t = 0 (gürültü)"),
                      plt.Line2D([], [], marker="o", ls="", color="#54a24b", label="t = 1 (üretilen)")], loc="lower left", fontsize=8)
plt.tight_layout()
plt.savefig(CIKTI / "0017_yollar.png", dpi=110)
plt.close()

fig, ax = plt.subplots(3, 4, figsize=(13, 9), sharex=True, sharey=True)
satir = [("1-RF", lambda n: sonuc[(1, n)]), ("2-RF", lambda n: sonuc[(2, n)]),
         ("damıtılmış 2-RF", None)]
for r, (ad, f_) in enumerate(satir):
    for c, n in enumerate((1, 2, 4, 20)):
        if f_ is None:
            if n != 1:
                ax[r, c].axis("off")
                continue
            with torch.no_grad():
                xg = damit[2](x0s)
            bas = "1 adım"
        else:
            xg = f_(n)
            bas = f"{n} adım"
        ax[r, c].scatter(xg[:1500, 0], xg[:1500, 1], s=2, color="#4c78a8")
        ax[r, c].set_title(f"{ad}, {bas}\nSW1 = {kesit_w1(xg, ref):.3f}", fontsize=9)
        ax[r, c].set_aspect("equal")
plt.tight_layout()
plt.savefig(CIKTI / "0017_ornekler.png", dpi=110)
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ns = (1, 2, 4, 8, 20, 100)
for k, r_ in ((1, "#e45756"), (2, "#4c78a8"), (3, "#54a24b")):
    ax[0].plot(ns, [kesit_w1(sonuc[(k, n)], ref) for n in ns], "o-", color=r_, label=f"{k}-RF")
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlabel("Euler adım sayısı (NFE)")
ax[0].set_ylabel("SW1")
ax[0].legend()
ax[1].bar([1, 2, 3], [S[1], S[2], S[3]], color=["#e45756", "#4c78a8", "#54a24b"])
ax[1].set_xticks([1, 2, 3])
ax[1].set_xlabel("k (k-rectified flow)")
ax[1].set_ylabel("S(Z^k)")
plt.tight_layout()
plt.savefig(CIKTI / "0017_sw1_duzluk.png", dpi=110)
plt.close()
print("0017_yollar.png, 0017_ornekler.png, 0017_sw1_duzluk.png yazıldı")
print(f"toplam süre {time.time() - T0:.0f} sn")
