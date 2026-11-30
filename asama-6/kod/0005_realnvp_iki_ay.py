"""Ders 0005 — Normalizing flow: değişken değişimi.

İki ay verisinde RealNVP (afin bağlaşım), ters dönüşümün ve log-determinantın
torch.autograd.functional.jacobian ile sayısal doğrulanması, öğrenilen yoğunluğun çizimi.
Ek doğrulamalar: 1B ve 2B elle örnek, O(n^3) maliyet, Glow actnorm / 1x1 evrişim (LU),
squeeze, otoregresif akış (MAF) ve sürekli akışa köprü (log det exp(tA) = t tr A).

Yön kuralı (RealNVP §3.1): f: x -> z (normalleştirme yönü), g = f^{-1}: z -> x (üretim yönü).
Yalnız CPU kullanır. Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0005_realnvp_iki_ay.py
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import torch
import torch.nn as nn
from torch.autograd.functional import jacobian

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(4)
sys.stdout.reconfigure(encoding="utf-8")   # Windows: çıktı dosyaya yönlenince cp1254 "≈" yazamaz
LN2PI = math.log(2 * math.pi)


def log_normal(z):
    """Standart normalin log yoğunluğu, son eksende toplanır: -D/2 ln(2 pi) - |z|^2/2."""
    return -0.5 * (z.shape[-1] * LN2PI + (z ** 2).sum(-1))


def iki_ay(n, gurultu=0.05, gen=None):
    """İki ay verisi (scikit-learn make_moons ile aynı geometri)."""
    n1 = n // 2
    n2 = n - n1
    t1 = torch.rand(n1, generator=gen) * math.pi
    t2 = torch.rand(n2, generator=gen) * math.pi
    ust = torch.stack([torch.cos(t1), torch.sin(t1)], 1)              # üst ay
    alt = torch.stack([1 - torch.cos(t2), 0.5 - torch.sin(t2)], 1)     # alt ay
    x = torch.cat([ust, alt], 0)
    x = x + gurultu * torch.randn(x.shape, generator=gen)
    return x[torch.randperm(n, generator=gen)]


def aylara_uzaklik(x, m=2000):
    """Her noktanın iki ayın gürültüsüz eğrisine en küçük uzaklığı."""
    t = torch.linspace(0, math.pi, m, dtype=x.dtype)
    egri = torch.cat([torch.stack([torch.cos(t), torch.sin(t)], 1),
                      torch.stack([1 - torch.cos(t), 0.5 - torch.sin(t)], 1)], 0)
    return torch.cdist(x, egri).min(1).values


# ---------------------------------------------------------------- RealNVP
class AfinBaglasim(nn.Module):
    """RealNVP afin bağlaşım (Dinh ve ark. 2017, denklem 9), maske b ile.
    ileri (x -> y):  y = b*x + (1-b)*(x*exp(s(b*x)) + t(b*x)),  log|det| = sum (1-b)*s
    ters  (y -> x):  x = b*y + (1-b)*((y - t(b*y)) * exp(-s(b*y)))"""

    def __init__(self, maske, gizli=64):
        super().__init__()
        self.register_buffer("b", maske)
        d = maske.numel()
        self.ag = nn.Sequential(nn.Linear(d, gizli), nn.ReLU(),
                                nn.Linear(gizli, gizli), nn.ReLU(),
                                nn.Linear(gizli, 2 * d))
        nn.init.zeros_(self.ag[-1].weight)       # başta s = t = 0: katman birim dönüşüm
        nn.init.zeros_(self.ag[-1].bias)
        self.s_olcek = nn.Parameter(torch.ones(d))   # s = ölçek * tanh(.) (RealNVP §4.1)

    def st(self, sabit):
        s_ham, t = self.ag(sabit).chunk(2, -1)
        s = self.s_olcek * torch.tanh(s_ham)
        return s * (1 - self.b), t * (1 - self.b)    # sabit kalan boyutlarda s = t = 0

    def ileri(self, x):
        s, t = self.st(self.b * x)
        y = self.b * x + (1 - self.b) * (x * torch.exp(s) + t)
        return y, s.sum(-1)

    def ters(self, y):
        s, t = self.st(self.b * y)
        x = self.b * y + (1 - self.b) * ((y - t) * torch.exp(-s))
        return x


class RealNVP(nn.Module):
    def __init__(self, d=2, katman=8, gizli=64):
        super().__init__()
        maskeler = [torch.tensor([1.0, 0.0]) if k % 2 == 0 else torch.tensor([0.0, 1.0])
                    for k in range(katman)]
        self.katmanlar = nn.ModuleList([AfinBaglasim(m, gizli) for m in maskeler])

    def f(self, x):
        """Normalleştirme yönü x -> z; log|det df/dx| katman katkılarının toplamıdır."""
        logdet = torch.zeros(x.shape[0], dtype=x.dtype)
        for k in self.katmanlar:
            x, ld = k.ileri(x)
            logdet = logdet + ld
        return x, logdet

    def g(self, z, ara=False):
        """Üretim yönü z -> x: katmanların tersi, ters sırada."""
        adimlar = [z]
        for k in reversed(self.katmanlar):
            z = k.ters(z)
            adimlar.append(z)
        return adimlar if ara else z

    def log_p(self, x):
        z, logdet = self.f(x)
        return log_normal(z) + logdet                 # ln p_X(x) = ln p_Z(f(x)) + ln|det J_f(x)|


def baslik(m):
    print("\n=== " + m + " ===")


if __name__ == "__main__":
    # ------------------------------------------------------------ 1. 1B elle örnek
    baslik("1. 1B değişken değişimi: Z ~ N(0,1), x = g(z) = 2z + 1, f(x) = (x-1)/2")
    for x in [1.0, 3.0]:
        z = (x - 1) / 2
        pz = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
        px = pz * abs(1 / 2)
        px_dogru = math.exp(-(x - 1) ** 2 / 8) / math.sqrt(2 * math.pi * 4)   # N(1, 4) yoğunluğu
        print(f"x={x}: z={z:.4f}  p_Z(z)={pz:.6f}  |f'(x)|=0.5  p_X(x)={px:.6f}  N(1,4) yoğunluğu={px_dogru:.6f}")
    # Monte Carlo: x = g(z) örneklerinin [0.9, 1.1] aralığındaki oranı / 0.2
    zs = torch.randn(2_000_000, dtype=torch.float64)
    xs = 2 * zs + 1
    oran = ((xs > 0.9) & (xs < 1.1)).double().mean().item() / 0.2
    print(f"Monte Carlo histogram yoğunluğu x≈1: {oran:.4f}  (formül 0.199471)")

    # ------------------------------------------------------------ 2. 2B elle bağlaşım
    baslik("2. 2B afin bağlaşım elle örnek: s(x1)=0.5*x1, t(x1)=x1-1, x=(1,2)")

    def tek_baglasim(x):
        s = 0.5 * x[0]
        t = x[0] - 1
        return torch.stack([x[0], x[1] * torch.exp(s) + t])

    x0 = torch.tensor([1.0, 2.0], dtype=torch.float64)
    y0 = tek_baglasim(x0)
    J = jacobian(tek_baglasim, x0)
    s0, t0 = 0.5 * y0[0], y0[0] - 1
    x_geri = torch.stack([y0[0], (y0[1] - t0) * torch.exp(-s0)])
    lp = log_normal(y0) + 0.5
    print("y =", [round(v, 6) for v in y0.tolist()])
    print("Jacobian =", [[round(v, 6) for v in r] for r in J.tolist()])
    print(f"det J = {torch.det(J).item():.6f}   exp(s) = {math.exp(0.5):.6f}   log|det| = {torch.logdet(J).item():.6f}")
    print("ters: x =", [round(v, 6) for v in x_geri.tolist()])
    print(f"ln p_Z(y) = {log_normal(y0).item():.6f}   ln p_X(x) = {lp.item():.6f}")

    # ------------------------------------------------------------ 3. maliyet
    baslik("3. Maliyet: tam determinant O(n^3) ile üçgen köşegen O(n) (float64, CPU, 4 iş parçacığı)")
    print("   n   slogdet (ms)   köşegen toplamı (ms)   oran")
    for n in [256, 512, 1024, 2048]:
        A = torch.randn(n, n, dtype=torch.float64) / math.sqrt(n) + torch.eye(n, dtype=torch.float64)
        Lt = torch.tril(A)
        for _ in range(3):                                   # ısınma
            torch.linalg.slogdet(A)
            torch.log(torch.diagonal(Lt).abs()).sum()
        t_0 = time.perf_counter()
        for _ in range(20):
            torch.linalg.slogdet(A)
        t_tam = (time.perf_counter() - t_0) / 20 * 1e3
        t_0 = time.perf_counter()
        for _ in range(20):
            torch.log(torch.diagonal(Lt).abs()).sum()
        t_ucg = (time.perf_counter() - t_0) / 20 * 1e3
        fark = abs(torch.linalg.slogdet(Lt)[1] - torch.log(torch.diagonal(Lt).abs()).sum()).item()
        print(f"{n:5d}   {t_tam:10.3f}   {t_ucg:12.4f}   {t_tam / t_ucg:10.0f}   (üçgende iki yol farkı {fark:.1e})")

    # ------------------------------------------------------------ 4. eğitim
    baslik("4. İki ay verisinde RealNVP eğitimi (8 bağlaşım, gizli 64, Adam 1e-3, batch 512)")
    gen = torch.Generator().manual_seed(1)
    egitim = iki_ay(20000, gen=gen)
    test = iki_ay(5000, gen=gen)
    model = RealNVP()
    print("parametre sayısı:", sum(p.numel() for p in model.parameters()))
    with torch.no_grad():
        print(f"eğitim öncesi test NLL (nat): {-model.log_p(test).mean().item():.4f}"
              f"   (birim akış: N(0,I) altında NLL)")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    t_0 = time.perf_counter()
    for adim in range(1, 4001):
        idx = torch.randint(0, egitim.shape[0], (512,))
        kayip = -model.log_p(egitim[idx]).mean()          # negatif log-olabilirlik
        opt.zero_grad()
        kayip.backward()
        opt.step()
        if adim in (1, 500, 1000, 2000, 3000, 4000):
            with torch.no_grad():
                print(f"adım {adim:5d}  eğitim batch NLL {kayip.item():.4f}  test NLL {-model.log_p(test).mean().item():.4f}")
    print(f"eğitim süresi: {time.perf_counter() - t_0:.1f} s")

    # ------------------------------------------------------------ 5. ters ve log-det doğrulaması
    baslik("5. Ters dönüşüm ve log-determinant doğrulaması (float64)")
    m64 = model.double().eval()
    x64 = test.double()
    with torch.no_grad():
        z64, ld64 = m64.f(x64)
        x_geri = m64.g(z64)
        z_ornek = torch.randn(5000, 2, dtype=torch.float64)
        z_geri, _ = m64.f(m64.g(z_ornek))
    print(f"max |g(f(x)) - x| = {(x_geri - x64).abs().max().item():.2e}   (eşik 1e-10)")
    print(f"max |f(g(z)) - z| = {(z_geri - z_ornek).abs().max().item():.2e}   (eşik 1e-10)")
    farklar = []
    for i in range(200):
        xi = x64[i]
        Ji = jacobian(lambda v: m64.f(v[None])[0][0], xi)
        farklar.append(abs(torch.linalg.slogdet(Ji)[1].item() - ld64[i].item()))
    print(f"200 noktada max |slogdet(autograd Jacobian) - model log-det| = {max(farklar):.2e}   (eşik 1e-10)")
    xi = x64[0]
    J1 = jacobian(lambda v: m64.katmanlar[0].ileri(v[None])[0][0], xi)
    print("1. katmanın Jacobian'ı (maske [1,0]):", [[round(v, 4) for v in r] for r in J1.tolist()])
    print(f"   sağ üst eleman = {J1[0, 1].item():.1e} (alt üçgen)  det = {torch.det(J1).item():.6f}"
          f"  exp(s) = {torch.exp(m64.katmanlar[0].st(m64.katmanlar[0].b * xi[None])[0][0, 1]).item():.6f}")
    # bileşke: katman log-det toplamı = tam Jacobian log-det (aynı nokta)
    parca = []
    h = xi[None]
    for k in m64.katmanlar:
        Jk = jacobian(lambda v, k=k: k.ileri(v[None])[0][0], h[0])
        parca.append(torch.linalg.slogdet(Jk)[1].item())
        h, _ = k.ileri(h)
    Jtam = jacobian(lambda v: m64.f(v[None])[0][0], xi)
    print(f"katman log-det'leri: {[round(p, 4) for p in parca]}")
    print(f"toplam = {sum(parca):.6f}   tam Jacobian log-det = {torch.linalg.slogdet(Jtam)[1].item():.6f}")

    # ------------------------------------------------------------ 6. yoğunluk integrali ve topoloji
    baslik("6. Öğrenilen yoğunluk: ızgarada integral, örnekler, köprü bölgesi")
    xs_ = torch.linspace(-2.5, 3.5, 601, dtype=torch.float64)
    ys_ = torch.linspace(-2.0, 2.5, 451, dtype=torch.float64)
    XX, YY = torch.meshgrid(xs_, ys_, indexing="xy")
    izgara = torch.stack([XX.reshape(-1), YY.reshape(-1)], 1)
    with torch.no_grad():
        p_izgara = torch.exp(m64.log_p(izgara)).reshape(XX.shape)
    dA = (xs_[1] - xs_[0]) * (ys_[1] - ys_[0])
    print(f"ızgarada integral ∫p dx ≈ {(p_izgara.sum() * dA).item():.4f}   (1'e yakın olmalı; kalan kütle ızgara dışında)")
    with torch.no_grad():
        ornek = m64.g(torch.randn(20000, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(3)))
    u_model = aylara_uzaklik(ornek)
    u_veri = aylara_uzaklik(test.double())
    print(f"eğriye uzaklığı > 0.25 olan örnek oranı: model {(u_model > 0.25).double().mean().item():.4f}"
          f"   gerçek veri {(u_veri > 0.25).double().mean().item():.4f}")
    # topoloji: gizilde düz bir yol, üretim yönünde iki ayı birleştiren sürekli bir eğriye gider
    with torch.no_grad():
        uclar = torch.tensor([[0.0, 1.0], [1.0, -0.5]], dtype=torch.float64)   # üst ay tepesi, alt ay dibi
        z_uc, _ = m64.f(uclar)
        lam = torch.linspace(0, 1, 2001, dtype=torch.float64)[:, None]
        z_yol = (1 - lam) * z_uc[0] + lam * z_uc[1]
        x_yol = m64.g(z_yol)
        u_yol = aylara_uzaklik(x_yol)
        adim_x = (x_yol[1:] - x_yol[:-1]).norm(dim=1)
        adim_z = (z_yol[1:] - z_yol[:-1]).norm(dim=1)
        esneme = adim_x / adim_z
    print(f"gizil yol: z_üst = {[round(v, 3) for v in z_uc[0].tolist()]}  z_alt = {[round(v, 3) for v in z_uc[1].tolist()]}")
    print(f"yolun x'teki görüntüsünde boşlukta (uzaklık > 0.25) kalan nokta oranı: {(u_yol > 0.25).double().mean().item():.4f}")
    print(f"yol boyunca esneme |dx|/|dz|: medyan {esneme.median().item():.3f}  en büyük {esneme.max().item():.3f}")
    print(f"yol üzerindeki en küçük ln p(x): {m64.log_p(x_yol).min().item():.3f}")

    # ------------------------------------------------------------ 7. Glow: actnorm, 1x1 evrişim (LU), squeeze
    baslik("7. Glow katmanları: actnorm, tersinir 1x1 evrişim (LU), squeeze")
    c, hh, ww = 4, 3, 3
    xg = torch.randn(1, c, hh, ww, dtype=torch.float64)
    # actnorm: veriye bağlı ilklendirme (bir batch'te kanal başına ortalama 0, std 1)
    batch = 3.0 + 2.0 * torch.randn(64, c, hh, ww, dtype=torch.float64)
    ort = batch.mean((0, 2, 3))
    std = batch.std((0, 2, 3))
    s_an = 1 / std
    b_an = -ort / std
    y_batch = batch * s_an[None, :, None, None] + b_an[None, :, None, None]
    print("actnorm ilklendirme sonrası kanal ortalaması:", [round(v, 6) + 0.0 for v in y_batch.mean((0, 2, 3)).tolist()])
    print("actnorm ilklendirme sonrası kanal std'si   :", [round(v, 6) for v in y_batch.std((0, 2, 3)).tolist()])

    def actnorm(v):
        return (v.reshape(1, c, hh, ww) * s_an[None, :, None, None] + b_an[None, :, None, None]).reshape(-1)

    Ja = jacobian(actnorm, xg.reshape(-1))
    print(f"actnorm: slogdet(Jacobian 36x36) = {torch.linalg.slogdet(Ja)[1].item():.6f}"
          f"   h*w*sum ln|s| = {hh * ww * torch.log(s_an.abs()).sum().item():.6f}")
    # 1x1 evrişim: rastgele dik (ortogonal) matrisle ilklendirme (QR; det Q = ±1), sonra LU parametrelemesi W = P L (U + diag(s))
    Q, _ = torch.linalg.qr(torch.randn(c, c, dtype=torch.float64))
    print(f"rastgele dik matris: ln|det Q| = {torch.linalg.slogdet(Q)[1].item():.2e}")
    W = Q + 0.3 * torch.randn(c, c, dtype=torch.float64)       # bir SGD adımından sonraki gibi
    P_, L_, U_ = scipy.linalg.lu(W.numpy())
    P_, L_, U_ = map(torch.from_numpy, (P_, L_, U_))
    s_lu = torch.diagonal(U_)
    U_kati = torch.triu(U_, 1)
    W_yeni = P_ @ L_ @ (U_kati + torch.diag(s_lu))
    print(f"max |P L (U + diag s) - W| = {(W_yeni - W).abs().max().item():.2e}")
    print(f"ln|det W|: slogdet = {torch.linalg.slogdet(W)[1].item():.6f}   sum ln|s| = {torch.log(s_lu.abs()).sum().item():.6f}")

    def conv1x1(v):
        return torch.einsum("ij,bjhw->bihw", W, v.reshape(1, c, hh, ww)).reshape(-1)

    Jc = jacobian(conv1x1, xg.reshape(-1))
    print(f"1x1 evrişim: slogdet(Jacobian 36x36) = {torch.linalg.slogdet(Jc)[1].item():.6f}"
          f"   h*w*ln|det W| = {hh * ww * torch.linalg.slogdet(W)[1].item():.6f}")
    ters_hata = (torch.einsum("ij,bjhw->bihw", torch.linalg.inv(W), conv1x1(xg.reshape(-1)).reshape(1, c, hh, ww)) - xg).abs().max()
    print(f"1x1 evrişim ters hatası: {ters_hata.item():.2e}")

    def squeeze(v):                                 # (1, C, H, W) -> (1, 4C, H/2, W/2)
        b_, c_, h_, w_ = v.shape
        v = v.reshape(b_, c_, h_ // 2, 2, w_ // 2, 2).permute(0, 1, 3, 5, 2, 4)
        return v.reshape(b_, 4 * c_, h_ // 2, w_ // 2)

    def unsqueeze(v):
        b_, c_, h_, w_ = v.shape
        v = v.reshape(b_, c_ // 4, 2, 2, h_, w_).permute(0, 1, 4, 2, 5, 3)
        return v.reshape(b_, c_ // 4, 2 * h_, 2 * w_)

    xs4 = torch.arange(16, dtype=torch.float64).reshape(1, 1, 4, 4)
    print("squeeze 1x1x4x4 -> şekil", tuple(squeeze(xs4).shape), "  geri hata",
          (unsqueeze(squeeze(xs4)) - xs4).abs().max().item())
    Js = jacobian(lambda v: squeeze(v.reshape(1, 1, 4, 4)).reshape(-1), xs4.reshape(-1))
    print(f"squeeze Jacobian'ı permütasyon: |det| = {abs(torch.det(Js).item()):.1f}")

    # ------------------------------------------------------------ 8. otoregresif akış (MAF)
    baslik("8. Otoregresif afin akış (MAF yönü), D = 6")
    D = 6
    gizli = 32
    # MADE maskeleri: girdi derecesi 1..D, gizli derece 1..D-1, çıktı d yalnız < d derecelere bağlı
    der_g = torch.arange(1, D + 1)
    der_h = torch.arange(gizli) % (D - 1) + 1
    M1 = (der_h[:, None] >= der_g[None, :]).double()             # gizli <- girdi
    M2 = (der_g[:, None] > der_h[None, :]).double()              # çıktı <- gizli
    W1 = torch.randn(gizli, D, dtype=torch.float64) * 0.5
    W2m = torch.randn(D, gizli, dtype=torch.float64) * 0.3
    W2a = torch.randn(D, gizli, dtype=torch.float64) * 0.3
    sayac = {"n": 0}

    def kosullayici(x):
        sayac["n"] += 1
        h_ = torch.tanh(x @ (W1 * M1).T)
        return h_ @ (W2m * M2).T, h_ @ (W2a * M2).T          # mu_d(x_<d), alpha_d(x_<d)

    def maf_f(x):                                           # yoğunluk yönü: tek geçiş
        mu, al = kosullayici(x)
        return (x - mu) * torch.exp(-al), -al.sum(-1)

    def maf_g(z):                                           # örnekleme yönü: D sıralı geçiş
        x = torch.zeros_like(z)
        for d in range(D):
            mu, al = kosullayici(x)
            x = x.clone()
            x[..., d] = z[..., d] * torch.exp(al[..., d]) + mu[..., d]
        return x

    xm = torch.randn(D, dtype=torch.float64)
    sayac["n"] = 0
    zm, ldm = maf_f(xm[None])
    n_f = sayac["n"]
    sayac["n"] = 0
    xm_geri = maf_g(zm)
    n_g = sayac["n"]
    Jm = jacobian(lambda v: maf_f(v[None])[0][0], xm)
    print(f"koşullayıcı çağrısı: yoğunluk (f) {n_f}, örnekleme (g) {n_g}")
    print(f"ters hata: {(xm_geri[0] - xm).abs().max().item():.2e}")
    print(f"Jacobian'ın köşegen üstü en büyük |eleman|: {torch.triu(Jm, 1).abs().max().item():.1e}  (alt üçgen)")
    print(f"slogdet(Jacobian) = {torch.linalg.slogdet(Jm)[1].item():.6f}   -sum alpha = {ldm.item():.6f}")

    # ------------------------------------------------------------ 9. sürekli akışa köprü
    baslik("9. Sürekli akışa köprü: dx/dt = A x, K Euler adımı, ln|det| -> tr(A)")
    A = torch.tensor([[0.3, -1.0], [0.8, -0.5]], dtype=torch.float64)
    print(f"tr(A) = {torch.trace(A).item():.6f}   ln|det exp(A)| = {torch.linalg.slogdet(torch.linalg.matrix_exp(A))[1].item():.6f}")
    for K in [1, 10, 100, 1000]:
        adim = torch.eye(2, dtype=torch.float64) + A / K
        top = K * torch.linalg.slogdet(adim)[1].item()          # K adımın log-det toplamı
        print(f"K={K:5d}: K adımın log-det toplamı = {top:.6f}")

    # ------------------------------------------------------------ 10. şekiller
    m32 = model.float()
    with torch.no_grad():
        zt, _ = m32.f(test[:3000])
        orn32 = m32.g(torch.randn(3000, 2, generator=torch.Generator().manual_seed(4)))
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    ax[0].scatter(test[:3000, 0], test[:3000, 1], s=2, c="#1f77b4")
    ax[0].set_title("Test verisi (iki ay)")
    lp_izgara = torch.log(p_izgara.clamp_min(1e-12)).numpy()
    im = ax[1].imshow(lp_izgara, origin="lower", extent=[-2.5, 3.5, -2.0, 2.5],
                      vmin=-12, vmax=lp_izgara.max(), cmap="viridis", aspect="auto")
    ax[1].set_title("Öğrenilen ln p(x)")
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    ax[2].scatter(orn32[:, 0], orn32[:, 1], s=2, c="#d62728")
    ax[2].set_title("Akıştan örnek: x = g(z)")
    ax[3].scatter(zt[:, 0], zt[:, 1], s=2, c="#2ca02c")
    for r in (1, 2, 3):
        ax[3].add_patch(plt.Circle((0, 0), r, fill=False, ls="--", color="k", lw=0.8))
    ax[3].set_title("Veri gizile: z = f(x), daireler 1-2-3 std")
    ax[3].set_aspect("equal")
    for a in ax[[0, 1, 2]]:
        a.set_xlim(-2.5, 3.5)
        a.set_ylim(-2.0, 2.5)
    ax[3].set_xlim(-4, 4)
    ax[3].set_ylim(-4, 4)
    fig.tight_layout()
    fig.savefig(CIKTI / "0005_iki_ay_yogunluk.png", dpi=110)
    plt.close(fig)

    with torch.no_grad():
        zr = torch.randn(4000, 2, generator=torch.Generator().manual_seed(5))
        adimlar = m32.g(zr, ara=True)
    renk = torch.atan2(zr[:, 1], zr[:, 0]).numpy()
    secim = [0, 2, 4, 6, 8]
    fig, ax = plt.subplots(1, len(secim), figsize=(17, 3.6))
    for a, k in zip(ax, secim):
        p_ = adimlar[k]
        a.scatter(p_[:, 0], p_[:, 1], s=2, c=renk, cmap="hsv")
        a.set_title(f"{k} ters katmandan sonra" if k else "z ~ N(0, I)")
        a.set_xlim(-3.5, 3.5)
        a.set_ylim(-3.5, 3.5)
        a.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(CIKTI / "0005_katmanlar.png", dpi=110)
    plt.close(fig)
    print("\nşekiller:", "0005_iki_ay_yogunluk.png", "0005_katmanlar.png")
