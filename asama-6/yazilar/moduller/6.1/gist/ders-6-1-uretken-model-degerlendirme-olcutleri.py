"""Ders 0001 — Üretken modelleri değerlendirme ölçütleri.

Bölümler:
  1. Elle örnekler: bit/boyut, Inception Score, iki 2B Gauss arasında FID, 1B kesinlik/geri çağırma
  2. Nicemleme bozma: ayrık veride sürekli yoğunluğun sınırsız olabilirliği ve alt sınır
  3. FID fonksiyonu: sqrtm, sanal kısım, simetrik biçimle karşılaştırma, 1B W2 ve en iyi eşleşme
  4. Ortalama teriminin yanlılığı: E||m1 - m2||^2 = ||mu1 - mu2||^2 + tr S1/N1 + tr S2/N2
  5. MNIST sınıflandırıcısı (bu aşamanın öznitelik çıkarıcısı), doğruluk, kayıt
  6. MNIST FID: aynı dağılımdan iki örnek, örnek sayısıyla yanlılık
  7. Bozulmalar: FID, IS, kesinlik, geri çağırma; üç öznitelik çıkarıcı
  8. Ezberleme denetimi: eğitim kümesinde en yakın komşu

Çalıştırma (GPU, tek süreç):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py \
      asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0001_degerlendirme_olcutleri.py
"""
import math
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from scipy.linalg import sqrtm

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
VERI = KOK.parent / "veri"
CIKTI.mkdir(exist_ok=True)
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
np.set_printoptions(precision=6, suppress=True)


# ---------------------------------------------------------------- ölçütler
SQRTM_UYARI = []                               # sqrtm'in "tekil matris" uyarıları (boyut, sayı)


def fid_hesapla(mu1, S1, mu2, S2):
    """Iki Gauss arasındaki Fréchet uzaklığının karesi (FID formülü).
    Döndürür: (fid, sanal kısmın en büyük mutlak değeri)."""
    fark = mu1 - mu2
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        kok = sqrtm(S1 @ S2)                   # (S1 S2)^(1/2); simetrik değil, karmaşık çıkabilir
    if w:
        SQRTM_UYARI.append(S1.shape[0])
    if not np.isfinite(kok).all():             # tekil kovaryansta: köşegene küçük sayı ekle
        ek = 1e-6 * np.eye(S1.shape[0])
        kok = sqrtm((S1 + ek) @ (S2 + ek))
    sanal = float(np.max(np.abs(np.imag(kok)))) if np.iscomplexobj(kok) else 0.0
    kok = np.real(kok)
    fid = fark @ fark + np.trace(S1) + np.trace(S2) - 2.0 * np.trace(kok)
    return float(fid), sanal


def iz_kok_simetrik(S1, S2):
    """tr((S1 S2)^(1/2)) = tr((S1^(1/2) S2 S1^(1/2))^(1/2)): yalnız simetrik özayrışım."""
    l, Q = np.linalg.eigh(S1)
    A = (Q * np.sqrt(np.clip(l, 0, None))) @ Q.T          # S1^(1/2)
    m = np.linalg.eigvalsh(A @ S2 @ A)
    return float(np.sum(np.sqrt(np.clip(m, 0, None))))


def istatistik(Fm):
    """Öznitelik matrisinden (N x d) ortalama ve kovaryans (N-1 ile)."""
    Fm = np.asarray(Fm, dtype=np.float64)
    return Fm.mean(0), np.cov(Fm, rowvar=False)


def inception_skoru(p):
    """p: N x C sınıf olasılıkları. IS = exp(ortalama KL(p(y|x) || p(y)))."""
    p = torch.as_tensor(p, dtype=torch.float64)
    py = p.mean(0, keepdim=True)                           # p(y): örnekler üzerinden ortalama
    kl = (torch.special.xlogy(p, p) - torch.special.xlogy(p, py)).sum(1)  # 0 ln 0 = 0
    return float(kl.mean().exp()), kl


def kesinlik_geri_cagirma(gercek, uretilen, k=3):
    """Kynkäänniemi ve ark. (2019) Denklem (1)-(2). Girdi: iki öznitelik matrisi (tensör)."""
    def yaricap(Fm):
        d = torch.cdist(Fm, Fm)
        return d.kthvalue(k + 1, dim=1).values             # 1. en küçük kendisi (0); k+1. = k. komşu
    rg, ru = yaricap(gercek), yaricap(uretilen)
    d = torch.cdist(uretilen, gercek)                      # Ng x Nr
    kesinlik = (d <= rg[None, :]).any(1).double().mean().item()
    geri = (d.T <= ru[None, :]).any(1).double().mean().item()
    return kesinlik, geri


# ---------------------------------------------------------------- 1. elle örnekler
print("=== 1. Elle örnekler ===")
D = 28 * 28
lnp = -2000.0
print(f"bit/boyut: -ln p = {-lnp:.1f} nat, D = {D}, D ln 2 = {D * math.log(2):.4f} "
      f"-> bpd = {-lnp / (D * math.log(2)):.4f}")
lnp01 = 2350.0
bpd01 = -lnp01 / (D * math.log(2))
lnp256 = lnp01 - D * math.log(256)
print(f"[0,1] ölçeğinde ln p = {lnp01:.1f} -> bpd = {bpd01:.4f}; [0,256] ölçeğinde ln p = {lnp256:.4f} "
      f"-> bpd = {-lnp256 / (D * math.log(2)):.4f} (fark {(-lnp256 / (D * math.log(2))) - bpd01:.4f})")

p = np.array([[0.90, 0.05, 0.05], [0.05, 0.90, 0.05]])
is_, kl = inception_skoru(p)
print("IS örneği: p(y) =", p.mean(0), "KL =", kl.numpy().round(6), f"IS = {is_:.6f}")
is_cokme, _ = inception_skoru(np.array([[0.90, 0.05, 0.05], [0.90, 0.05, 0.05]]))
is_ideal, _ = inception_skoru(np.eye(3))
print(f"IS mod çökmesi (iki görüntü aynı sınıf) = {is_cokme:.6f}; IS ideal (3 sınıf, kesin) = {is_ideal:.6f}")

mu1, S1 = np.zeros(2), np.diag([1.0, 4.0])
mu2, S2 = np.array([1.0, 2.0]), np.diag([4.0, 1.0])
f1, s1 = fid_hesapla(mu1, S1, mu2, S2)
print(f"FID örnek A (köşegen): {f1:.6f}  (elle 7)  sanal kısım {s1:.1e}")
mu2b, S2b = np.array([1.0, 0.0]), np.array([[2.0, 1.0], [1.0, 2.0]])
f2, s2 = fid_hesapla(np.zeros(2), np.eye(2), mu2b, S2b)
print(f"FID örnek B (köşegen değil): {f2:.6f}  (elle 5 - 2*sqrt(3) = {5 - 2 * math.sqrt(3):.6f})")

gercek1 = torch.tensor([[0.0], [1.0], [2.0], [3.0]], dtype=torch.float64)
uretilen1 = torch.tensor([[0.2], [0.5], [0.8], [1.1]], dtype=torch.float64)
pr = kesinlik_geri_cagirma(gercek1, uretilen1, k=1)
print(f"1B kesinlik/geri çağırma (k=1): kesinlik = {pr[0]:.2f}, geri çağırma = {pr[1]:.2f}")

# ---------------------------------------------------------------- 2. nicemleme bozma
print("\n=== 2. Nicemleme bozma ===")
rng = np.random.default_rng(0)
P = np.array([0.1, 0.2, 0.3, 0.4])
x = rng.choice(4, size=100_000, p=P)
print(f"-H(P) = sum P ln P = {np.sum(P * np.log(P)):.4f} nat (ayrık modelin en iyi ortalama ln P'si)")


def karisim_lnp(y, merkez_kaydir, s):
    """Tamsayılara (+ kaydırma) yerleşmiş, ağırlığı P olan dar Gauss karışımının ln yoğunluğu."""
    m = np.arange(4) + merkez_kaydir
    z = (y[:, None] - m[None, :]) / s
    bilesen = np.log(P)[None, :] - 0.5 * z ** 2 - np.log(s * math.sqrt(2 * math.pi))
    return np.logaddexp.reduce(bilesen, axis=1)


for s in [0.1, 0.01, 0.001]:
    ham = karisim_lnp(x.astype(float), 0.0, s).mean()
    print(f"bozmasız: sigma = {s:<6} ortalama ln p(x) = {ham:9.4f}  (s -> 0 iken sınırsız büyür)")
u = rng.random(x.size)
y = x + u
for s in [0.3, 0.1, 0.01]:
    lp = karisim_lnp(y, 0.5, s).mean()
    # P_model(x) = integral_0^1 p(x+u) du: hücre içi olasılık (sayısal integral, 2001 nokta)
    ug = np.linspace(0, 1, 2001)
    hucre = np.array([np.trapezoid(np.exp(karisim_lnp(k + ug, 0.5, s)), ug) for k in range(4)])
    sinir = np.sum(P * np.log(hucre))
    print(f"bozmalı:  sigma = {s:<6} E ln p(x+u) = {lp:9.4f} <= sum P ln P_model = {sinir:.4f} ? {lp <= sinir + 1e-9}")
hist = np.log(P[x]).mean()
print(f"bozmalı:  basamak (histogram) yoğunluk p(y) = P(floor y): E ln p = {hist:.4f} (sınır -H(P), eşit)")

# ---------------------------------------------------------------- 3. FID fonksiyonu
print("\n=== 3. FID fonksiyonu ===")
rng = np.random.default_rng(1)
d = 64
W1, W2 = rng.normal(size=(d, d)), rng.normal(size=(d, d))
S1, S2 = W1 @ W1.T / d, W2 @ W2.T / d
mu1, mu2 = rng.normal(size=d), rng.normal(size=d)
f, sanal = fid_hesapla(mu1, S1, mu2, S2)
f_sim = (mu1 - mu2) @ (mu1 - mu2) + np.trace(S1 + S2) - 2 * iz_kok_simetrik(S1, S2)
print(f"d=64: FID (sqrtm) = {f:.10f}, FID (simetrik özayrışım) = {f_sim:.10f}, fark = {abs(f - f_sim):.1e}")
print(f"sqrtm sanal kısmı en büyük |Im| = {sanal:.1e}")
ozd = np.linalg.eigvals(S1 @ S2)
print(f"S1 S2 simetrik mi? {np.allclose(S1 @ S2, (S1 @ S2).T)}; özdeğerlerin en büyük |Im| = "
      f"{np.max(np.abs(ozd.imag)):.1e}, en küçük Re = {ozd.real.min():.4f} (>= 0)")
print(f"FID(P, P) = {fid_hesapla(mu1, S1, mu1, S1)[0]:.1e}")

# en iyi eşleşme: tr(S1^(1/2) K S2^(1/2)) en büyük değeri, ||K||_2 <= 1
l1, Q1 = np.linalg.eigh(S1)
l2, Q2 = np.linalg.eigh(S2)
A1 = (Q1 * np.sqrt(l1)) @ Q1.T
A2 = (Q2 * np.sqrt(l2)) @ Q2.T
M = A2 @ A1
U, sv, Vt = np.linalg.svd(M)
K_en_iyi = Vt.T @ U.T
en_iyi = np.trace(A1 @ K_en_iyi @ A2)
rastgele = []
for _ in range(2000):
    Kr = K_en_iyi + rng.uniform(0.001, 1.0) * rng.normal(size=(d, d)) / math.sqrt(d)  # en iyinin yakını
    Kr = Kr / max(1.0, np.linalg.norm(Kr, 2))                                         # ||K||_2 <= 1 yap
    rastgele.append(np.trace(A1 @ Kr @ A2))
print(f"tr(C) için üst sınır ||S2^(1/2) S1^(1/2)||_* = {sv.sum():.6f}; K = V U^T ile tr(C) = {en_iyi:.6f}; "
      f"tr((S1 S2)^(1/2)) = {iz_kok_simetrik(S1, S2):.6f}")
print(f"2000 rastgele daralma (||K||<=1) içinde en büyük tr(C) = {max(rastgele):.6f} < sınır ? {max(rastgele) < sv.sum()}")

# 1B: W2^2 sıralı eşleşmeyle (1B'de en iyi eşleşme sıralamadır)
n = 400_000
a = np.sort(rng.normal(1.0, 2.0, n))
b = np.sort(rng.normal(3.0, 0.5, n))
w2_ornek = np.mean((a - b) ** 2)
f1d = fid_hesapla(np.array([1.0]), np.array([[4.0]]), np.array([3.0]), np.array([[0.25]]))[0]
print(f"1B: sıralı eşleşme W2^2 = {w2_ornek:.4f}, kapalı biçim (1-3)^2 + (2-0.5)^2 = {f1d:.4f}")
bagimsiz = np.mean((a - rng.permutation(b)) ** 2)
print(f"1B: bağımsız eşleşme E(X-Y)^2 = {bagimsiz:.4f} (= 4 + 4 + 0.25 = 8.25, en iyi değil)")

# ---------------------------------------------------------------- 4. yanlılık (Gauss)
print("\n=== 4. Ortalama teriminin yanlılığı (Gauss, d=16) ===")
rng = np.random.default_rng(2)
d = 16
W = rng.normal(size=(d, d))
S = W @ W.T / d
L = np.linalg.cholesky(S)
for N in [100, 1000]:
    ort, fids = [], []
    for _ in range(500):
        X1 = rng.normal(size=(N, d)) @ L.T
        X2 = rng.normal(size=(N, d)) @ L.T
        m1, C1 = istatistik(X1)
        m2, C2 = istatistik(X2)
        ort.append(np.sum((m1 - m2) ** 2))
        fids.append(fid_hesapla(m1, C1, m2, C2)[0])
    print(f"N={N:5d}: ölçülen E||m1-m2||^2 = {np.mean(ort):.5f}, kuram 2 tr(S)/N = {2 * np.trace(S) / N:.5f}; "
          f"ortalama FID = {np.mean(fids):.5f} (gerçek değer 0)")

# ---------------------------------------------------------------- 5. MNIST sınıflandırıcısı
print("\n=== 5. MNIST sınıflandırıcısı ===")
torch.manual_seed(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
egitim = torchvision.datasets.MNIST(VERI, train=True, download=True)
test = torchvision.datasets.MNIST(VERI, train=False, download=True)
Xe = (egitim.data.float() / 255.0).unsqueeze(1)           # 60000 x 1 x 28 x 28, [0, 1]
ye = egitim.targets.clone()
Xt = (test.data.float() / 255.0).unsqueeze(1)
yt = test.targets.clone()


class Siniflandirici(nn.Module):
    """İki evrişim + iki tam bağlı katman. oznitelik(): 128 boyutlu sondan bir önceki katman."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.f1 = nn.Linear(64 * 7 * 7, 128)
        self.f2 = nn.Linear(128, 10)

    def oznitelik(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)            # 32 x 14 x 14
        x = F.max_pool2d(F.relu(self.c2(x)), 2)            # 64 x 7 x 7
        return F.relu(self.f1(x.flatten(1)))               # 128

    def forward(self, x):
        return self.f2(self.oznitelik(x))


@torch.no_grad()
def toplu(model, X, fonk, B=2000):
    model.eval()
    return torch.cat([fonk(model, X[i:i + B].to(CIHAZ)).double().cpu() for i in range(0, len(X), B)])


def oz(model, x):
    return model.oznitelik(x)


def olasilik(model, x):
    return F.softmax(model(x), dim=1)


t0 = time.time()
model = Siniflandirici().to(CIHAZ)
rastgele_model = Siniflandirici().to(CIHAZ)               # eğitilmemiş kopya (7. bölüm)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
g = torch.Generator().manual_seed(0)
for epoch in range(3):
    model.train()
    sira = torch.randperm(len(Xe), generator=g)
    for i in range(0, len(Xe), 128):
        j = sira[i:i + 128]
        kayip = F.cross_entropy(model(Xe[j].to(CIHAZ)), ye[j].to(CIHAZ))
        opt.zero_grad()
        kayip.backward()
        opt.step()
    dogruluk = (toplu(model, Xt, olasilik).argmax(1) == yt).double().mean().item()
    print(f"epoch {epoch + 1}: son batch kaybı {kayip.item():.4f}, test doğruluğu {dogruluk:.4f}")
print(f"test doğruluğu >= 0.98 ? {dogruluk >= 0.98}  (eğitim süresi {time.time() - t0:.1f} s, cihaz {CIHAZ})")

Fe = toplu(model, Xe, oz)                                  # 60000 x 128
Ft = toplu(model, Xt, oz)
mu_ref, S_ref = istatistik(Fe.numpy())
torch.save({"durum": model.state_dict(), "mu_egitim": mu_ref, "sigma_egitim": S_ref,
            "aciklama": "Ders 0001 MNIST sınıflandırıcısı; oznitelik() 128 boyut; girdi [0,1], 1x28x28"},
           CIKTI / "0001_mnist_siniflandirici.pt")
print(f"öznitelik boyutu {Fe.shape[1]}, sıfır olan öznitelik oranı {(Fe == 0).double().mean().item():.3f}; "
      f"kayıt: 0001_mnist_siniflandirici.pt")

# ---------------------------------------------------------------- 6. MNIST FID ve yanlılık
print("\n=== 6. MNIST FID: aynı dağılım ve örnek sayısı ===")
g = torch.Generator().manual_seed(1)
sira = torch.randperm(60000, generator=g)
A, B = Fe[sira[:10000]].numpy(), Fe[sira[10000:20000]].numpy()
fid_ayni, sanal = fid_hesapla(*istatistik(A), *istatistik(B))
print(f"eğitim kümesinin iki ayrık yarısı (10 bin + 10 bin): FID = {fid_ayni:.4f}  (|Im| {sanal:.1e})")
fid_test = fid_hesapla(*istatistik(Ft.numpy()), mu_ref, S_ref)[0]
print(f"test 10 bin <-> eğitim 60 bin: FID = {fid_test:.4f}")

mu30, S30 = istatistik(Fe[sira[:30000]].numpy())           # referans: 30 bin eğitim görüntüsü
havuz = Fe[sira[30000:]].numpy()                           # örnekler: kalan 30 bin (referanstan ayrık)
Ns = [250, 500, 1000, 2000, 5000, 10000, 20000]
tablo = []
rng = np.random.default_rng(3)
for N in Ns:
    vals = [fid_hesapla(*istatistik(havuz[rng.choice(len(havuz), N, replace=False)]), mu30, S30)[0]
            for _ in range(5)]
    tablo.append((N, np.mean(vals), np.std(vals)))
    print(f"N = {N:6d}: FID ort = {np.mean(vals):8.4f}  std = {np.std(vals):.4f}")
Nv = np.array([t[0] for t in tablo], float)
Fv = np.array([t[1] for t in tablo])
u = Nv >= 1000                                             # küçük N'de 1/N^2 terimleri de etkili
kats = np.linalg.lstsq(np.stack([np.ones_like(Nv[u]), 1 / Nv[u]], 1), Fv[u], rcond=None)[0]
print(f"doğrusal uydurma (N >= 1000) FID_N = a + b/N: a = {kats[0]:.4f}, b = {kats[1]:.1f}; "
      f"N=10000'de yanlılık payı b/N = {kats[1] / 1e4:.4f}")
print(f"kuram: ortalama teriminin payı tr(S)(1/N + 1/30000), tr(S) = {np.trace(S30):.2f} -> N=10000'de "
      f"{np.trace(S30) * (1 / 1e4 + 1 / 3e4):.4f}")
print(f"N=250 FID / N=10000 FID = {tablo[0][1] / tablo[5][1]:.1f}")

fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.errorbar(Nv, Fv, yerr=[t[2] for t in tablo], fmt="o", color="#1f5fbf", capsize=3,
            label="ölçülen (5 tekrar, ort. ± std)")
nn_ = np.geomspace(200, 25000, 200)
ax.plot(nn_, kats[0] + kats[1] / nn_, "--", color="#c2571a", label=f"uydurma {kats[0]:.2f} + {kats[1]:.0f}/N")
ax.axvline(10000, color="#5c6570", lw=0.8, ls=":")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("üretilen örnek sayısı N")
ax.set_ylabel("FID (aynı dağılım)")
ax.set_title("Aynı dağılımda FID örnek sayısıyla düşer")
ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0001_fid_orneksayisi.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 7. bozulmalar ve çıkarıcılar
print("\n=== 7. Bozulmalar: FID, IS, kesinlik, geri çağırma (N = 5000) ===")
N = 5000
g = torch.Generator().manual_seed(4)
gercek_idx = sira[20000:20000 + N]                         # kesinlik/geri çağırma için gerçek küme
ti = torch.randperm(10000, generator=g)[:N]
temiz = Xt[ti]
gurultu = (temiz + 0.3 * torch.randn(temiz.shape, generator=g)).clamp(0, 1)
bulanik = torchvision.transforms.functional.gaussian_blur(temiz, kernel_size=7, sigma=1.5)
yari = Xt[yt < 5][:N]                                      # yalnız 0-4 rakamları (mod düşmesi)
ezber = Xe[sira[30000:30000 + N]]                          # eğitim görüntülerinin kopyası
kumeler = {"temiz test": temiz, "gürültü 0.3": gurultu, "bulanık": bulanik,
           "yalnız 0-4": yari, "ezber kopya": ezber}

cikaricilar = {
    "eğitilmiş CNN": lambda X: toplu(model, X, oz).numpy(),
    "rastgele CNN": lambda X: toplu(rastgele_model, X, oz).numpy(),
    "piksel": lambda X: X.flatten(1).double().numpy(),
}
ref = {ad: istatistik(f(Xe[sira[20000:40000]])) for ad, f in cikaricilar.items()}   # 20 bin gerçek
Fr = torch.as_tensor(toplu(model, Xe[gercek_idx], oz)).to(CIHAZ)
sonuc = {}
print(f"{'küme':<13}{'FID':>9}{'IS':>8}{'kesinlik':>10}{'geri ç.':>9}{'FD rastgele':>13}{'FD piksel':>11}")
for ad, X in kumeler.items():
    fids = {c: fid_hesapla(*istatistik(f(X)), *ref[c]) for c, f in cikaricilar.items()}
    is_k = inception_skoru(toplu(model, X, olasilik))[0]
    kes, geri = kesinlik_geri_cagirma(Fr, torch.as_tensor(toplu(model, X, oz)).to(CIHAZ), k=3)
    sonuc[ad] = (fids, is_k, kes, geri)
    print(f"{ad:<13}{fids['eğitilmiş CNN'][0]:9.3f}{is_k:8.3f}{kes:10.3f}{geri:9.3f}"
          f"{fids['rastgele CNN'][0]:13.3f}{fids['piksel'][0]:11.3f}")
print("en büyük |Im| (sqrtm):", {c: f"{max(sonuc[a][0][c][1] for a in kumeler):.1e}" for c in cikaricilar})
for c in cikaricilar:
    sirali = sorted(kumeler, key=lambda a: sonuc[a][0][c][0])
    print(f"sıralama ({c}): " + " < ".join(sirali))
is_temiz = sonuc["temiz test"][1]
print(f"IS yalnız 0-4 / IS temiz = {sonuc['yalnız 0-4'][1] / is_temiz:.3f} (beklenen ~0.5); "
      f"IS ezber kopya >= IS temiz ? {sonuc['ezber kopya'][1] >= is_temiz} (IS kopyayı cezalandırmaz)")
kes0, ger0 = sonuc["temiz test"][2], sonuc["yalnız 0-4"][3]
print(f"yalnız 0-4: kesinlik {sonuc['yalnız 0-4'][2]:.3f} >= temiz kesinlik - 0.02 = {kes0 - 0.02:.3f} "
      f"ve geri çağırma {ger0:.3f} <= 0.6 ? {sonuc['yalnız 0-4'][2] >= kes0 - 0.02 and ger0 <= 0.6}")
print(f"piksel kovaryansında hiç değişmeyen piksel sayısı: {int((Xe.flatten(1).std(0) == 0).sum())} / 784 "
      f"(kovaryans tekil)")
print(f"sqrtm 'tekil matris' uyarısı: {len(SQRTM_UYARI)} kez, boyutlar {sorted(set(SQRTM_UYARI))}")

# ---------------------------------------------------------------- 8. ezberleme denetimi
print("\n=== 8. Ezberleme denetimi: eğitim kümesinde en yakın komşu (piksel L2) ===")
g = torch.Generator().manual_seed(5)
kopya_idx = torch.randperm(60000, generator=g)[:100]
uretim = torch.cat([Xt[ti[:4900]], Xe[kopya_idx]])          # 4900 yeni + 100 eğitim kopyası
etiket_kopya = torch.cat([torch.zeros(4900, dtype=torch.bool), torch.ones(100, dtype=torch.bool)])
Ue = uretim.flatten(1).to(CIHAZ)
Ee = Xe.flatten(1).to(CIHAZ)
d1, d2, en_yakin = [], [], []
for i in range(0, len(Ue), 500):
    dd = torch.cdist(Ue[i:i + 500], Ee)                     # 500 x 60000
    v, j = dd.topk(2, dim=1, largest=False)
    d1.append(v[:, 0].cpu()); d2.append(v[:, 1].cpu()); en_yakin.append(j[:, 0].cpu())
d1, d2, en_yakin = torch.cat(d1), torch.cat(d2), torch.cat(en_yakin)
oran = d1 / d2
isaret = oran < 1 / 3                                       # d1, ikinci komşunun üçte birinden küçük
print(f"yeni örnekler: d1 medyan {d1[~etiket_kopya].median():.3f}, en küçük {d1[~etiket_kopya].min():.3f}; "
      f"kopyalar: d1 en büyük {d1[etiket_kopya].max():.2e}")
print(f"kural d1/d2 < 1/3: yakalanan kopya {int((isaret & etiket_kopya).sum())}/100, "
      f"yanlış alarm {int((isaret & ~etiket_kopya).sum())}/4900")
f_karisik = fid_hesapla(*istatistik(toplu(model, uretim, oz).numpy()), mu_ref, S_ref)[0]
f_yeni = fid_hesapla(*istatistik(toplu(model, Xt[ti[:5000]], oz).numpy()), mu_ref, S_ref)[0]
print(f"FID (100 kopyalı küme) = {f_karisik:.3f}, FID (5000 yeni) = {f_yeni:.3f}: FID kopyayı görmez")

sec = torch.cat([torch.argsort(oran)[:4], torch.argsort(oran)[2500:2502]])
fig, axs = plt.subplots(2, 6, figsize=(7.2, 2.9))
for s, k in enumerate(sec.tolist()):
    axs[0, s].imshow(uretim[k, 0], cmap="gray")
    axs[0, s].set_title(f"d1/d2={oran[k]:.2f}", fontsize=8)
    axs[1, s].imshow(Xe[en_yakin[k], 0], cmap="gray")
    axs[1, s].set_title(f"d1={d1[k]:.2f}", fontsize=8)
for a in axs.ravel():
    a.axis("off")
axs[0, 0].text(-12, 14, "örnek", rotation=90, va="center", fontsize=9)
axs[1, 0].text(-12, 14, "en yakın\neğitim", rotation=90, va="center", fontsize=9)
fig.tight_layout()
fig.savefig(CIKTI / "0001_ezberleme.png", dpi=130)
plt.close(fig)
print("\nPNG: 0001_fid_orneksayisi.png 0001_ezberleme.png")
