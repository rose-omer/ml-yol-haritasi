"""Ders 0027 — NeRF: hacimsel görüntüleme türetmesi.

Bölümler:
  1. Sabit yoğunluk: ayrık formül = analitik integral (float64); parçalı sabit yoğunlukta sıfır hata,
     değişken yoğunlukta yakınsama hızı.
  2. Elle örnek (3 örnek): alfa, geçirgenlik, ağırlık, renk, derinlik, opaklık; ön-arka ve arka-ön birleştirme.
  3. Ters CDF örneklemesi: parçalı sabit PDF'den örnekleme, kutu sıklıkları ile karşılaştırma.
  4. Konum kodlaması: çekirdek k(Δ) ve 1B spektral yanlılık deneyi.
  5. Kamera: Aşama 4 Ders 0001'in geri_izdusum işlevi (AST ile yalnız işlevler alınır) ile ışın üretimi.
  6. Sentetik sahne (çözümsel ışıma alanı) ve küçük NeRF: kodlamasız / kodlamalı / kaba-ince / yön bağımsız.
  7. Ölçütler (PSNR, SSIM; LPIPS bu makinede ağırlık olmadığı için hesaplanmadı) ve şekiller.
Çalıştırma (GPU kuralı):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0027_nerf_hacimsel.py > asama-6/kod/cikti/0027_cikti.txt
"""
import ast
import math
import sys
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
sys.stdout.reconfigure(encoding="utf-8")
CIHAZ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
np.set_printoptions(precision=6, suppress=True)
T0 = time.time()


# ---------------------------------------------------------------- Aşama 4, Ders 0001'den işlevler
def asama4_kamera():
    """0001_delikli_kamera.py dosyasından yalnız işlev tanımlarını alır (dosyanın gövdesi çalıştırılmaz)."""
    yol = KOK.parent.parent / "asama-4" / "kod" / "0001_delikli_kamera.py"
    agac = ast.parse(yol.read_text(encoding="utf-8"))
    agac.body = [n for n in agac.body if isinstance(n, ast.FunctionDef) and n.name in ("homojen", "K_kur", "geri_izdusum")]
    ad = {"np": np}
    exec(compile(agac, str(yol), "exec"), ad)
    return ad["K_kur"], ad["geri_izdusum"]


K_kur, geri_izdusum = asama4_kamera()


# ================================================================ 1. Sabit yoğunluk: ayrık = analitik
def bolum1():
    print("=== 1. Ayrık görüntüleme formülü ve analitik integral (float64) ===")
    tn, tf = 2.0, 6.0
    sig, c = 0.7, np.array([0.9, 0.4, 0.1])
    analitik = c * (1.0 - np.exp(-sig * (tf - tn)))
    print(f"(a) sabit yoğunluk σ = {sig}, [t_n, t_f] = [{tn}, {tf}], c = {c}")
    print(f"    analitik C = c (1 - exp(-σ (t_f - t_n))) = {analitik}")
    for N in (1, 2, 4, 16, 256):
        e = np.linspace(tn, tf, N + 1)
        dl = np.diff(e)
        al = 1.0 - np.exp(-sig * dl)
        Tn = np.exp(-np.concatenate([[0.0], np.cumsum(sig * dl)[:-1]]))
        C = (Tn * al)[:, None] * c
        C = C.sum(0)
        print(f"    N = {N:3d}: ayrık C = {C}, en büyük |hata| = {np.abs(C - analitik).max():.2e}")
    print("    (kutular eşit olmasa da sonuç aynı: teleskop toplamı; aşağıda düzensiz kutu)")
    e = np.sort(np.concatenate([[tn, tf], np.random.default_rng(0).uniform(tn, tf, 9)]))
    dl = np.diff(e)
    al = 1.0 - np.exp(-sig * dl)
    Tn = np.exp(-np.concatenate([[0.0], np.cumsum(sig * dl)[:-1]]))
    C = ((Tn * al)[:, None] * c).sum(0)
    print(f"    düzensiz 10 kutu: ayrık C = {C}, en büyük |hata| = {np.abs(C - analitik).max():.2e}")
    print(f"    Σ w_i = 1 - T_(N+1) = {(Tn * al).sum():.12f}; 1 - exp(-σ (t_f - t_n)) = {1 - np.exp(-sig * (tf - tn)):.12f}")

    # (b) değişken yoğunluk: σ(t) = a t, c(t) = c0 + c1 t  → analitik integral
    print("(b) değişken yoğunluk σ(t) = 0,35 t, c(t) = (0,2 + 0,1 t; 0,8 - 0,1 t; 0,5), kesin integral (200001 noktada Simpson) ile:")
    a = 0.35
    cf = lambda t: np.stack([0.2 + 0.1 * t, 0.8 - 0.1 * t, 0.5 + 0.0 * t], -1)
    # kesin: T(t) = exp(-a (t^2 - tn^2)/2) ; integral ince ızgarada Simpson
    tt = np.linspace(tn, tf, 200001)
    Tt = np.exp(-a * (tt ** 2 - tn ** 2) / 2)
    f = (Tt * a * tt)[:, None] * cf(tt)
    kesin = (f[0] + f[-1] + 4 * f[1:-1:2].sum(0) + 2 * f[2:-1:2].sum(0)) * (tt[1] - tt[0]) / 3
    print(f"    kesin C = {kesin}")
    print("    N    sol-uç (σ_i = σ(t_i), c_i = c(t_i))      orta nokta (σ_i, c_i orta noktada)")
    hs = {}
    for N in (4, 8, 16, 32, 64, 128):
        e = np.linspace(tn, tf, N + 1)
        dl = np.diff(e)
        out = []
        for ad, ts in (("sol", e[:-1]), ("orta", 0.5 * (e[:-1] + e[1:]))):
            s = a * ts
            al = 1.0 - np.exp(-s * dl)
            Tn = np.exp(-np.concatenate([[0.0], np.cumsum(s * dl)[:-1]]))
            C = ((Tn * al)[:, None] * cf(ts)).sum(0)
            out.append(np.abs(C - kesin).max())
        hs[N] = out
        print(f"    {N:3d}   {out[0]:.3e}                                {out[1]:.3e}")
    r_sol = math.log2(hs[64][0] / hs[128][0])
    r_orta = math.log2(hs[64][1] / hs[128][1])
    print(f"    yakınsama mertebesi (N = 64 -> 128): sol-uç {r_sol:.2f}, orta nokta {r_orta:.2f}")
    return hs


# ================================================================ 2. Elle örnek
def bolum2():
    print("\n=== 2. Elle örnek: üç örnek, δ_i = 0,5 ===")
    sig = np.array([0.5, 3.0, 1.0])
    dl = np.array([0.5, 0.5, 0.5])
    ts = np.array([2.0, 2.5, 3.0])
    c = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    x = sig * dl
    al = 1.0 - np.exp(-x)
    S = np.concatenate([[0.0], np.cumsum(x)])
    T = np.exp(-S[:-1])
    w = T * al
    print(f"σ δ = {x}")
    print(f"α = 1 - exp(-σ δ) = {al}")
    print(f"Σ_(j<i) σ_j δ_j = {S[:-1]}")
    print(f"T = exp(-Σ) = {T}")
    print(f"T (çarpım ∏(1-α)) = {np.concatenate([[1.0], np.cumprod(1 - al)[:-1]])}")
    print(f"w = T α = {w}")
    print(f"Σ w = {w.sum():.6f}; 1 - T_4 = {1 - np.exp(-S[-1]):.6f}; T_4 = {np.exp(-S[-1]):.6f}")
    C = (w[:, None] * c).sum(0)
    print(f"Ĉ = Σ w c = {C}")
    print(f"derinlik D = Σ w t = {(w * ts).sum():.6f}; opaklık A = Σ w = {w.sum():.6f}")
    beyaz = C + (1 - w.sum()) * np.ones(3)
    print(f"beyaz arka plan: Ĉ + (1 - A) 1 = {beyaz}")
    # ön-arka
    Cc, Tc = np.zeros(3), 1.0
    for i in range(3):
        Cc += Tc * al[i] * c[i]
        Tc *= 1 - al[i]
    print(f"ön-arka birleştirme: Ĉ = {Cc}, T = {Tc:.6f}")
    # arka-ön 'over': C_i = α_i c_i + (1-α_i) C_(i+1)
    Cb = np.zeros(3)
    for i in (2, 1, 0):
        Cb = al[i] * c[i] + (1 - al[i]) * Cb
    print(f"arka-ön 'over': Ĉ = {Cb}")
    print(f"en büyük fark = {max(np.abs(Cc - C).max(), np.abs(Cb - C).max()):.2e}")
    # δ'yı yarıya böl: 6 örnek, aynı σ tekrarlı → aynı sonuç (parçalı sabit)
    sig2 = np.repeat(sig, 2)
    dl2 = np.repeat(dl / 2, 2)
    c2 = np.repeat(c, 2, 0)
    al2 = 1 - np.exp(-sig2 * dl2)
    T2 = np.exp(-np.concatenate([[0.0], np.cumsum(sig2 * dl2)[:-1]]))
    print(f"kutuyu ikiye bölme (aynı σ, c): Ĉ = {((T2 * al2)[:, None] * c2).sum(0)} (parçalı sabit ⇒ değişmez)")
    # opak yüzey: σ -> ∞
    for s in (1.0, 10.0, 100.0):
        a = 1 - math.exp(-s * 0.5)
        print(f"σ = {s:5.1f}: α = {a:.6f}")
    return dict(al=al, T=T, w=w, C=C)


# ================================================================ 3. Ters CDF
def bolum3():
    print("\n=== 3. Ters CDF ile örnekleme (hiyerarşik örnekleme, makale §5.2, (5)) ===")
    w = np.array([0.05, 0.40, 0.10, 0.30, 0.15])
    e = np.array([2.0, 2.5, 3.0, 3.5, 4.0, 5.0])      # kutu kenarları, eşit olmayan
    p = w / w.sum()
    cdf = np.concatenate([[0.0], np.cumsum(p)])
    print(f"ŵ = {p}; CDF = {cdf}")
    u = 0.5
    i = np.searchsorted(cdf, u, side="right") - 1
    t = e[i] + (u - cdf[i]) / (cdf[i + 1] - cdf[i]) * (e[i + 1] - e[i])
    print(f"u = {u}: kutu {i + 1}, t = {e[i]} + ({u} - {cdf[i]:.2f})/{cdf[i + 1] - cdf[i]:.2f} * {e[i + 1] - e[i]} = {t:.6f}")
    rng = np.random.default_rng(0)
    M = 1_000_000
    uu = rng.uniform(size=M)
    ii = np.clip(np.searchsorted(cdf, uu, side="right") - 1, 0, len(w) - 1)
    tt = e[ii] + (uu - cdf[ii]) / (cdf[ii + 1] - cdf[ii]) * (e[ii + 1] - e[ii])
    sik = np.array([((tt >= e[k]) & (tt < e[k + 1])).mean() for k in range(len(w))])
    print(f"{M} örnekte kutu sıklığı = {sik}")
    print(f"en büyük |sıklık - ŵ| = {np.abs(sik - p).max():.2e} (Monte Carlo ≈ 1/sqrt(M) = {1 / math.sqrt(M):.1e})")
    # yoğunluk: kutu içinde düz; kutu 2 (genişlik 0,5) ve kutu 5 (genişlik 1,0)
    print(f"kutu başına yoğunluk ŵ/genişlik = {p / np.diff(e)}")
    # katmanlı u
    n = 8
    us = (np.arange(n) + rng.uniform(size=n)) / n
    ii = np.clip(np.searchsorted(cdf, us, side="right") - 1, 0, len(w) - 1)
    ts = e[ii] + (us - cdf[ii]) / (cdf[ii + 1] - cdf[ii]) * (e[ii + 1] - e[ii])
    print(f"katmanlı u (8 kutu) ile örnekler: {np.round(ts, 4)}")
    return p, e, tt


# ================================================================ 4. Konum kodlaması
def kodla(p, L):
    """γ(p) = (sin 2^0 π p, cos 2^0 π p, ..., sin 2^(L-1) π p, cos 2^(L-1) π p) (NeRF (4)); p: (..., k) -> (..., 2 L k)."""
    f = (2.0 ** torch.arange(L, device=p.device, dtype=p.dtype)) * math.pi
    a = p[..., None] * f                                   # (..., k, L)
    return torch.stack([torch.sin(a), torch.cos(a)], -1).flatten(-3)


def bolum4():
    print("\n=== 4. Konum kodlaması ===")
    print("(a) çekirdek k(p, q) = γ(p)·γ(q) = Σ_(k<L) cos(2^k π (p - q)):")
    for L in (1, 4, 10):
        ds = np.array([0.0, 0.001, 0.01, 0.1, 0.5])
        k = np.array([sum(math.cos(2 ** j * math.pi * d) for j in range(L)) for d in ds])
        print(f"    L = {L:2d}: Δ = {ds} -> k = {np.round(k, 4)}")
    # kodlama sonrası 'ikili' kod boyutu
    print(f"    boyut: γ(x) için L = 10: 2·10·3 = {2 * 10 * 3}; γ(d) için L = 4: 2·4·3 = {2 * 4 * 3}")

    print("(b) 1B spektral yanlılık: f(p) = sin(2π·1·p) + 0,5 sin(2π·8·p), p ∈ [-1, 1), 512 eğitim noktası, 3×128 ReLU, Adam 1e-3, 3000 adım")
    N = 512
    p = torch.linspace(-1, 1, N + 1, device=CIHAZ)[:-1, None]
    y = torch.sin(2 * math.pi * 1 * p) + 0.5 * torch.sin(2 * math.pi * 8 * p)
    sonuc = {}
    egri = {}
    for ad, L in (("kodlamasız", 0), ("L = 6", 6)):
        torch.manual_seed(0)
        girdi = 1 if L == 0 else 2 * L
        ag = nn.Sequential(nn.Linear(girdi, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)).to(CIHAZ)
        op = torch.optim.Adam(ag.parameters(), 1e-3)
        giris = p if L == 0 else kodla(p, L)
        e = []
        for it in range(3000):
            l = F.mse_loss(ag(giris), y)
            op.zero_grad(set_to_none=True)
            l.backward()
            op.step()
            if it % 500 == 0 or it == 2999:
                e.append((it, l.item()))
        with torch.no_grad():
            tahmin = ag(giris)[:, 0].cpu().numpy()
        Y = np.fft.rfft(y[:, 0].cpu().numpy()) / N * 2
        P = np.fft.rfft(tahmin) / N * 2
        # 2 uzunluk: f=1 -> bin 2; f=8 -> bin 16
        a1, a8 = abs(P[2]) / abs(Y[2]), abs(P[16]) / abs(Y[16])
        sonuc[ad] = (a1, a8, e[-1][1])
        egri[ad] = tahmin
        print(f"    {ad:11s}: son kayıp {e[-1][1]:.2e}; genlik oranı (tahmin/hedef) f = 1: {a1:.3f}, f = 8: {a8:.3f}")
        print(f"        kayıp (adım, değer): {[(i, f'{v:.2e}') for i, v in e]}")
    return p.cpu().numpy()[:, 0], y.cpu().numpy()[:, 0], egri


# ================================================================ 5-6. Sahne ve NeRF
IMG = 48
FOCAL = 52.0
TN, TF = 1.5, 4.5
IS_RENK = np.array([[0.2, 0.9, 0.3], [0.9, 0.7, 0.1], [0.2, 0.3, 0.9]])
MERKEZ = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.45, 0.1], [-0.5, -0.3, 0.3]])
YARICAP = torch.tensor([0.65, 0.3, 0.3])
ISIK = torch.tensor([0.5, 0.3, 0.8])
ISIK = ISIK / ISIK.norm()


def sahne(x, d):
    """Çözümsel ışıma alanı F(x, d) -> (c, σ). x: (..., 3), d: (..., 3). Üç yumuşak küre.
    Büyük küre: yüksek frekanslı üç boyutlu doku + yöne bağlı parlaklık (ışık yönüne yakın bakışta)."""
    m, r = MERKEZ.to(x.device), YARICAP.to(x.device)
    uz = (x[..., None, :] - m).norm(dim=-1)                       # (..., 3)
    s = 40.0 * torch.sigmoid((r - uz) / 0.02)                      # her küre için yoğunluk
    sigma = s.sum(-1)
    doku = 0.5 + 0.5 * torch.sin(9.0 * x[..., 0]) * torch.sin(9.0 * x[..., 1]) * torch.sin(9.0 * x[..., 2])
    c0 = torch.stack([doku, 1.0 - doku, 0.5 + 0.0 * doku], -1)
    renkler = torch.tensor(IS_RENK, dtype=x.dtype, device=x.device)
    taban = torch.cat([c0[..., None, :], renkler[None, 1:].expand(*x.shape[:-1], 2, 3)], -2)   # (..., 3, 3)
    c = (s[..., None] * taban).sum(-2) / (sigma[..., None] + 1e-8)
    parlak = torch.exp(6.0 * ((d * ISIK.to(x.device)).sum(-1) - 1.0))        # -ISIK yönüne bakan ışın
    c = c + 0.5 * parlak[..., None] * (s[..., 0:1] / (sigma[..., None] + 1e-8))
    return c.clamp(0, 1), sigma


def kamera_kur(n, tohum, alt=False):
    """Küre üzerinde n kamera: yarıçap 3, yükseklik açısı [-5°, 70°]; look-at (0,0,0). K, R, t (dünya -> kamera, OpenCV: x sağ, y aşağı, z ileri)."""
    rng = np.random.default_rng(tohum)
    K = K_kur(FOCAL, FOCAL, IMG / 2, IMG / 2)
    kam = []
    for _ in range(n):
        az = rng.uniform(0, 2 * math.pi)
        el = math.radians(rng.uniform(-5, 70))
        C = 3.0 * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        ileri = -C / np.linalg.norm(C)
        sag = np.cross(ileri, [0, 0, 1.0])
        sag /= np.linalg.norm(sag)
        asagi = np.cross(ileri, sag)
        R = np.stack([sag, asagi, ileri])
        kam.append((K, R, -R @ C))
    return kam


def isinlar(kam):
    """Her kamera için (IMG*IMG, 3) başlangıç ve birim yön: Ders 0001 geri_izdusum, piksel merkezi (i + 0,5)."""
    v, u = np.meshgrid(np.arange(IMG) + 0.5, np.arange(IMG) + 0.5, indexing="ij")
    uv = np.stack([u.ravel(), v.ravel()], -1)
    o, d = [], []
    for K, R, t in kam:
        C, dd = geri_izdusum(K, R, t, uv)
        o.append(np.tile(C, (len(uv), 1)))
        d.append(dd)
    return torch.tensor(np.stack(o), dtype=torch.float32), torch.tensor(np.stack(d), dtype=torch.float32)


def goruntule(c, sigma, ts, beyaz=True):
    """NeRF (3): ts (R, N) örnek konumları, δ_i = t_(i+1) - t_i, son δ = t_f - t_N. Dönüş: renk, ağırlık, derinlik, opaklık."""
    dl = torch.cat([ts[:, 1:] - ts[:, :-1], (TF - ts[:, -1:])], -1)
    al = 1.0 - torch.exp(-sigma * dl)
    T = torch.exp(-(torch.cumsum(sigma * dl, -1) - sigma * dl))        # üstel içinde j < i toplamı
    w = T * al
    C = (w[..., None] * c).sum(-2)
    D = (w * ts).sum(-1)
    A = w.sum(-1)
    if beyaz:
        C = C + (1.0 - A)[:, None]
    return C, w, D, A


def katmanli(R, N, g, rastgele=True):
    e = TN + (TF - TN) * torch.arange(N, device=CIHAZ, dtype=torch.float32) / N
    u = torch.rand(R, N, device=CIHAZ, generator=g) if rastgele else torch.full((R, N), 0.5, device=CIHAZ)
    return e + u * (TF - TN) / N


def ters_cdf(ts, w, Nf, g, rastgele=True):
    """Parçalı sabit PDF'den Nf örnek: kutular [t_i, t_(i+1)], son kutu t_f'ye kadar; ağırlık w_i (+1e-5)."""
    R, N = ts.shape
    kenar = torch.cat([ts, torch.full((R, 1), TF, device=ts.device)], -1)        # (R, N+1)
    p = w + 1e-5
    p = p / p.sum(-1, keepdim=True)
    cdf = torch.cat([torch.zeros(R, 1, device=ts.device), torch.cumsum(p, -1)], -1)
    u = (torch.arange(Nf, device=ts.device)[None] + (torch.rand(R, Nf, device=ts.device, generator=g) if rastgele else 0.5)) / Nf
    u = u.expand(R, Nf)
    u = u.contiguous()
    i = torch.searchsorted(cdf.contiguous(), u, right=True).clamp(1, N) - 1
    c0, c1 = cdf.gather(1, i), cdf.gather(1, i + 1)
    t0, t1 = kenar.gather(1, i), kenar.gather(1, i + 1)
    return t0 + (u - c0) / (c1 - c0).clamp_min(1e-12) * (t1 - t0)


class NeRF(nn.Module):
    """F_θ: (x, d) -> (c, σ). Makale: 8 katman × 256; burada 6 katman × 128, 3. katmanda atlama bağlantısı; σ yalnız x'e bağlı,
    renk 128 öznitelik + γ(d) -> 64 -> 3 (NeRF §3). L_x = L_d = 0: kodlamasız. yon=False: renk yönden bağımsız."""

    def __init__(self, Lx=10, Ld=4, gen=128, yon=True):
        super().__init__()
        self.Lx, self.Ld, self.yon = Lx, Ld, yon
        gx = 3 if Lx == 0 else 6 * Lx
        gd = (3 if Ld == 0 else 6 * Ld) if yon else 0
        self.k1 = nn.ModuleList([nn.Linear(gx, gen), nn.Linear(gen, gen), nn.Linear(gen, gen)])
        self.k2 = nn.ModuleList([nn.Linear(gen + gx, gen), nn.Linear(gen, gen), nn.Linear(gen, gen)])
        self.s = nn.Linear(gen, 1)
        self.oz = nn.Linear(gen, gen)
        self.r1 = nn.Linear(gen + gd, 64)
        self.r2 = nn.Linear(64, 3)

    def forward(self, x, d):
        xx = x / 1.5                                                 # [-1, 1]
        h0 = xx if self.Lx == 0 else kodla(xx, self.Lx)
        h = h0
        for l in self.k1:
            h = F.relu(l(h))
        h = torch.cat([h, h0], -1)
        for l in self.k2:
            h = F.relu(l(h))
        sigma = F.softplus(self.s(h) - 1.0)[..., 0]      # makale ReLU; ölü σ'yı önlemek için softplus(x - 1)
        z = self.oz(h)
        if self.yon:
            dd = d if self.Ld == 0 else kodla(d, self.Ld)
            z = torch.cat([z, dd], -1)
        c = torch.sigmoid(self.r2(F.relu(self.r1(z))))
        return c, sigma


def noktalar(o, d, ts):
    x = o[:, None, :] + ts[..., None] * d[:, None, :]
    return x, d[:, None, :].expand_as(x)


def isin_yap(net, o, d, ts):
    x, dd = noktalar(o, d, ts)
    c, s = net(x, dd)
    return goruntule(c, s, ts)


def hiyerarsik(ag, o, d, Nc, Nf, g, rastgele=True):
    """Kaba ağ -> ağırlık (5) -> ters CDF -> birleşik sıralı örnekler -> ince ağ."""
    ag_k, ag_i = ag
    ts_c = katmanli(len(o), Nc, g, rastgele)
    Cc, w, _, _ = isin_yap(ag_k, o, d, ts_c)
    with torch.no_grad():
        ts_f = ters_cdf(ts_c, w.detach(), Nf, g, rastgele)
        ts = torch.sort(torch.cat([ts_c, ts_f], -1), -1).values
    Cf, wf, D, A = isin_yap(ag_i, o, d, ts)
    return Cc, Cf, wf, D, A, ts


def gt_ciz(o, d, N=384):
    """Çözümsel alanın referans görüntüsü: aynı kuadratür, N = 384 düzgün örnek (orta nokta)."""
    cikti = []
    with torch.no_grad():
        for b in range(0, len(o), 4096):
            ob, db = o[b:b + 4096].to(CIHAZ), d[b:b + 4096].to(CIHAZ)
            ts = TN + (TF - TN) * (torch.arange(N, device=CIHAZ)[None].float() + 0.5) / N
            ts = ts.expand(len(ob), N).contiguous()
            x, dd = noktalar(ob, db, ts)
            c, s = sahne(x, dd)
            C, w, D, A = goruntule(c, s, ts)
            cikti.append(torch.cat([C, D[:, None], A[:, None]], -1).cpu())
    return torch.cat(cikti)


def psnr(a, b):
    mse = ((a - b) ** 2).mean().item()
    return -10 * math.log10(max(mse, 1e-12))


def ssim(a, b):
    """Tek görüntü (H, W, 3), [0, 1]; 11×11 Gauss (σ = 1,5), geçerli evrişim, c1 = 0,01², c2 = 0,03²."""
    k = torch.arange(11, dtype=torch.float32, device=a.device) - 5
    g = torch.exp(-k ** 2 / (2 * 1.5 ** 2))
    g = g / g.sum()
    W = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
    x, y = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    cv = lambda z: F.conv2d(z, W, groups=3)
    mx, my = cv(x), cv(y)
    sxx, syy, sxy = cv(x * x) - mx ** 2, cv(y * y) - my ** 2, cv(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return s.mean().item()


def egit(ad, ag, o_tr, d_tr, C_tr, adim, hiy=False, N=64, Nc=32, Nf=32, tohum=0, B=2048):
    torch.manual_seed(tohum)
    g = torch.Generator(device=CIHAZ)
    g.manual_seed(tohum)
    ps = [p for a in (ag if hiy else [ag]) for p in a.parameters()]
    op = torch.optim.Adam(ps, 5e-4, eps=1e-7)
    ust = lambda it: 5e-4 * (0.1 ** (it / adim))                    # 5e-4 -> 5e-5 (makale §5.3)
    o_tr, d_tr, C_tr = o_tr.reshape(-1, 3), d_tr.reshape(-1, 3), C_tr.reshape(-1, 3)
    egri = []
    t = time.time()
    for it in range(adim):
        for q in op.param_groups:
            q["lr"] = ust(it)
        idx = torch.randint(0, len(o_tr), (B,), device=CIHAZ, generator=g)
        o, d, C = o_tr[idx], d_tr[idx], C_tr[idx]
        if hiy:
            Cc, Cf, *_ = hiyerarsik(ag, o, d, Nc, Nf, g)
            kayip = F.mse_loss(Cc, C) + F.mse_loss(Cf, C)             # (6), toplam yerine ortalama
        else:
            Cf, *_ = isin_yap(ag, o, d, katmanli(B, N, g))
            kayip = F.mse_loss(Cf, C)
        op.zero_grad(set_to_none=True)
        kayip.backward()
        op.step()
        if it % 250 == 0 or it == adim - 1:
            egri.append((it, kayip.item()))
    return egri, time.time() - t


def test_render(ag, o_te, d_te, hiy=False, N=64, Nc=32, Nf=32):
    g = torch.Generator(device=CIHAZ)
    g.manual_seed(123)
    res = []
    with torch.no_grad():
        for v in range(len(o_te)):
            Cs, Ds, As = [], [], []
            for b in range(0, IMG * IMG, 1152):
                o, d = o_te[v, b:b + 1152].to(CIHAZ), d_te[v, b:b + 1152].to(CIHAZ)
                if hiy:
                    _, C, _, D, A, _ = hiyerarsik(ag, o, d, Nc, Nf, g, rastgele=False)
                else:
                    C, _, D, A = isin_yap(ag, o, d, katmanli(len(o), N, g, rastgele=False))
                Cs.append(C), Ds.append(D), As.append(A)
            res.append(torch.cat([torch.cat(Cs), torch.cat(Ds)[:, None], torch.cat(As)[:, None]], -1).cpu())
    return torch.stack(res)


def bolum6():
    print("\n=== 5-6. Sentetik sahne ve küçük NeRF ===")
    kam_tr, kam_te = kamera_kur(48, 1), kamera_kur(8, 2)
    o_tr, d_tr = isinlar(kam_tr)
    o_te, d_te = isinlar(kam_te)
    # kamera denetimi: pikselden ışına, ışın üzerindeki noktanın yeniden izdüşümü
    K, R, t = kam_tr[0]
    uv = np.array([[10.5, 20.5], [30.5, 5.5]])
    Cc, dd = geri_izdusum(K, R, t, uv)
    X = Cc + 2.7 * dd
    xc = (X @ R.T + t) @ K.T
    uv2 = xc[:, :2] / xc[:, 2:3]
    print(f"kamera denetimi (Ders 0001 geri_izdusum): yeniden izdüşüm hatası = {np.abs(uv2 - uv).max():.2e} piksel; |d| = {np.linalg.norm(dd, axis=1)}")
    print(f"ışın üretimi: {len(kam_tr)} eğitim + {len(kam_te)} test görünümü, {IMG}×{IMG}, f = {FOCAL}; eğitim ışını sayısı = {len(kam_tr) * IMG * IMG}")
    C_tr = gt_ciz(o_tr.reshape(-1, 3), d_tr.reshape(-1, 3))
    C_te = gt_ciz(o_te.reshape(-1, 3), d_te.reshape(-1, 3)).reshape(8, IMG * IMG, 5)
    # kuadratür yeterli mi: N = 384 ile N = 1536
    ref2 = gt_ciz(o_te[0], d_te[0], N=1536)
    print(f"referans kuadratürü: N = 384 ile N = 1536 arası en büyük |renk farkı| = {(ref2[:, :3] - C_te[0, :, :3]).abs().max():.4f}, ortalama = {(ref2[:, :3] - C_te[0, :, :3]).abs().mean():.5f}")
    print(f"opaklık A: eğitim görüntülerinde ortalama {C_tr[:, 4].mean():.3f}; renk ort. = {C_tr[:, :3].mean():.3f}")
    C_trg = C_tr[:, :3].reshape(48, -1, 3).to(CIHAZ)
    o_trg, d_trg = o_tr.to(CIHAZ), d_tr.to(CIHAZ)

    ADIM = 3000
    kosular = {}

    def bir(ad, ag, hiy=False, tohum=0, **kw):
        egri, sure = egit(ad, ag, o_trg, d_trg, C_trg, ADIM, hiy=hiy, tohum=tohum, **kw)
        for a in (ag if hiy else [ag]):
            a.eval()
        r = test_render(ag, o_te, d_te, hiy=hiy, **{k: v for k, v in kw.items() if k in ("N", "Nc", "Nf")})
        ps = [psnr(r[v, :, :3], C_te[v, :, :3]) for v in range(8)]
        ss = [ssim(r[v, :, :3].reshape(IMG, IMG, 3).to(CIHAZ), C_te[v, :, :3].reshape(IMG, IMG, 3).to(CIHAZ)) for v in range(8)]
        dep = [((r[v, :, 3] - C_te[v, :, 3]).abs().mean().item()) for v in range(8)]
        par = sum(p.numel() for a in (ag if hiy else [ag]) for p in a.parameters())
        k = kosular.setdefault(ad, dict(psnr_t=[], ssim_t=[]))
        k["psnr_t"].append(float(np.mean(ps)))
        k["ssim_t"].append(float(np.mean(ss)))
        if tohum == 0:
            k.update(egri=egri, r=r, psnr=float(np.mean(ps)), ssim=float(np.mean(ss)), sure=sure, par=par)
        print(f"  {ad:34s} tohum {tohum}: PSNR {np.mean(ps):6.2f} dB  SSIM {np.mean(ss):.4f}  |ΔD| {np.mean(dep):.4f}  son kayıp {egri[-1][1]:.5f}  parametre {par:,}  süre {sure:.0f} sn")

    print(f"{ADIM} adım, B = 2048 ışın, Adam 5e-4 -> 5e-5 (üstel), tohum 0 ve 1; test: 8 görünüm (ortalama):")
    for tohum in (0, 1):
        torch.manual_seed(tohum)
        bir("A kodlamasız (N = 64)", NeRF(0, 0).to(CIHAZ), tohum=tohum)
        torch.manual_seed(tohum)
        bir("B kodlamalı L = 10/4 (N = 64)", NeRF(10, 4).to(CIHAZ), tohum=tohum)
        torch.manual_seed(tohum)
        bir("C kodlamalı, yön yok (N = 64)", NeRF(10, 4, yon=False).to(CIHAZ), tohum=tohum)
        torch.manual_seed(tohum)
        bir("D kaba-ince (32 + 32)", [NeRF(10, 4).to(CIHAZ), NeRF(10, 4).to(CIHAZ)], hiy=True, tohum=tohum)
    print("iki tohumun ortalaması (PSNR dB; SSIM):")
    for ad, k in kosular.items():
        print(f"  {ad:34s} PSNR {np.mean(k['psnr_t']):6.2f} (tohumlar: {', '.join(f'{x:.2f}' for x in k['psnr_t'])})  SSIM {np.mean(k['ssim_t']):.4f}")
    return kosular, C_te, (o_te, d_te), kam_te


# ================================================================ Şekiller
def sekiller(hs, p, e, tt, kod, kosular, C_te, d1):
    # S1: ayrık yakınsama + ters CDF
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    Ns = list(hs)
    ax[0].loglog(Ns, [hs[n][0] for n in Ns], "o-", label="sol uç (birinci mertebe)")
    ax[0].loglog(Ns, [hs[n][1] for n in Ns], "s-", label="orta nokta (ikinci mertebe)")
    ax[0].set_xlabel("örnek sayısı N")
    ax[0].set_ylabel("en büyük |Ĉ - C|")
    ax[0].legend()
    ax[0].set_title("Değişken yoğunlukta kuadratür hatası")
    ax[1].hist(tt[:200000], bins=np.linspace(2, 5, 61), density=True, alpha=0.6, label="1 000 000 örnekten ilk 200 000")
    for k in range(len(p)):
        ax[1].hlines(p[k] / (e[k + 1] - e[k]), e[k], e[k + 1], color="C3", lw=2)
    ax[1].set_title("Ters CDF: parçalı sabit PDF (kırmızı)")
    ax[1].set_xlabel("t")
    fig.tight_layout()
    fig.savefig(CIKTI / "0027_kuadratur_ters_cdf.png", dpi=120)
    plt.close(fig)
    # S2: spektral yanlılık
    pp, y, egri = kod
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(pp, y, "k", lw=1.5, label="hedef")
    for ad, tah in egri.items():
        ax.plot(pp, tah, lw=1, label=ad)
    ax.set_xlim(-1, 0)
    ax.legend()
    ax.set_title("1B uydurma: sin(2πp) + 0,5 sin(16πp)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0027_spektral_yanlilik.png", dpi=120)
    plt.close(fig)
    # S3: test görünümü karşılaştırması
    sat = ["referans"] + list(kosular)
    fig, ax = plt.subplots(3, len(sat), figsize=(2.4 * len(sat), 7.4))
    for j, ad in enumerate(sat):
        for i, (ad2, kan) in enumerate((("renk", slice(0, 3)), ("derinlik", 3), ("opaklık", 4))):
            if ad == "referans":
                im = C_te[0, :, kan]
            else:
                im = kosular[ad]["r"][0, :, kan]
            im = im.numpy().reshape(IMG, IMG, -1) if im.ndim == 2 else im.numpy().reshape(IMG, IMG)
            if i == 0:
                ax[i, j].imshow(np.clip(im, 0, 1))
            else:
                ax[i, j].imshow(im, cmap="viridis", vmin=1.5 if i == 1 else 0, vmax=4.5 if i == 1 else 1)
            ax[i, j].axis("off")
            if i == 0:
                ax[i, j].set_title(ad.split(" (")[0], fontsize=7)
    fig.tight_layout()
    fig.savefig(CIKTI / "0027_nerf_karsilastirma.png", dpi=120)
    plt.close(fig)
    # S4: kayıp eğrileri
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for ad, k in kosular.items():
        it, l = zip(*k["egri"])
        ax.semilogy(it, l, label=ad.split(" (")[0])
    ax.set_xlabel("adım")
    ax.set_ylabel("eğitim kaybı")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(CIKTI / "0027_kayip.png", dpi=120)
    plt.close(fig)


def main():
    hs = bolum1()
    d2 = bolum2()
    p, e, tt = bolum3()
    kod = bolum4()
    kosular, C_te, _, _ = bolum6()
    sekiller(hs, p, e, tt, kod, kosular, C_te, d2)
    print("\n=== 7. Özet ===")
    for ad, k in kosular.items():
        print(f"{ad:34s} PSNR {np.mean(k['psnr_t']):.2f} dB, SSIM {np.mean(k['ssim_t']):.4f} (2 tohum ortalaması)")
    print(f"şekiller: {sorted(x.name for x in CIKTI.glob('0027_*.png'))}")
    print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB; toplam süre {time.time() - T0:.0f} sn")


if __name__ == "__main__":
    main()
