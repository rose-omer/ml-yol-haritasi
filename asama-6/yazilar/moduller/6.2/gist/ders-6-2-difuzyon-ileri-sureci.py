"""Ders 0006 — Difüzyonun ileri süreci ve gürültü takvimi.

İleri süreç q(x_t | x_{t-1}) = N(sqrt(1 - beta_t) x_{t-1}, beta_t I) ve kapalı biçim
q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I) (DDPM denklem 2 ve 4).
Doğrulamalar:
  1. T = 3 elle örneği (abar, SNR, log-SNR, varyans koruma, Monte Carlo).
  2. Doğrusal ve kosinüs takvim: tablo, log-SNR, diffusers ile karşılaştırma, L_T.
  3. MNIST görüntüsüne ileri süreç (şekil).
  4. Adım adım Markov zinciri ile kapalı biçimin ortalama ve varyans karşılaştırması.
  5. Uç SNR: sıfır uç SNR düzeltmesi (diffusers ile karşılaştırma) ve görüntü ortalamasının sızması.
  6. Çözünürlük ve takvim kaydırma: lambda' = lambda - 2 ln d.
  7. Sürekli zaman: ayrık ln abar_t ile VP-SDE çekirdeğinin farkı O(1/N).

Yalnız CPU kullanır (GPU gerekmez). Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0006_ileri_surec_takvim.py
"""
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(parents=True, exist_ok=True)
VERI = KOK.parent / "veri"
torch.manual_seed(0)
torch.set_num_threads(4)
sys.stdout.reconfigure(encoding="utf-8")   # Windows: çıktı dosyaya yönlenince cp1254 sorun çıkarmasın
TD = torch.float64
T = 1000


# ------------------------------------------------------------ takvim fonksiyonları
# Bütün diziler T + 1 uzunluktadır; indis t'nin kendisidir. t = 0 veri: beta[0] = 0, abar[0] = 1.
def dogrusal_beta(T, b1=1e-4, bT=0.02):
    """DDPM §4: beta_1 = 1e-4'ten beta_T = 0.02'ye doğrusal."""
    beta = torch.zeros(T + 1, dtype=TD)
    beta[1:] = torch.linspace(b1, bT, T, dtype=TD)
    return beta


def kosinus_f(u, s=0.008):
    """Improved DDPM (17): f(u) = cos^2((u + s) / (1 + s) * pi / 2), u = t / T."""
    return math.cos((u + s) / (1 + s) * math.pi / 2) ** 2


def kosinus_beta(T, s=0.008, beta_max=0.999):
    """beta_t = 1 - abar_t / abar_{t-1} = 1 - f(t/T) / f((t-1)/T), üstten 0.999 ile kırpılır."""
    beta = torch.zeros(T + 1, dtype=TD)
    for t in range(1, T + 1):
        beta[t] = min(1 - kosinus_f(t / T, s) / kosinus_f((t - 1) / T, s), beta_max)
    return beta


def abar_hesapla(beta):
    """abar_t = prod_{s <= t} (1 - beta_s); beta[0] = 0 olduğu için abar[0] = 1."""
    return torch.cumprod(1 - beta, 0)


def log_snr(abar):
    """lambda_t = ln(abar / (1 - abar)); log1p küçük (1 - abar)'da hassastır."""
    return torch.log(abar) - torch.log1p(-abar)


def sifir_uc_snr(beta):
    """sqrt(abar)'ı kaydır ve ölçekle: sqrt(abar'_T) = 0, sqrt(abar'_1) = sqrt(abar_1)."""
    k = abar_hesapla(beta).sqrt()
    k1, kT = k[1].clone(), k[-1].clone()
    k_yeni = (k - kT) * k1 / (k1 - kT)
    k_yeni[0] = 1.0                       # t = 0 veridir; dönüşüm yalnız t >= 1 için
    ab = k_yeni ** 2
    beta_yeni = torch.zeros_like(beta)
    beta_yeni[1:] = 1 - ab[1:] / ab[:-1]  # beta_t = 1 - abar_t / abar_{t-1}
    return beta_yeni


def kaydir(abar, d):
    """Çözünürlük d kat artınca: lambda'(t) = lambda(t) - 2 ln d, abar' = sigmoid(lambda')."""
    return torch.sigmoid(log_snr(abar) - 2 * math.log(d))


def ileri_kapali(x0, t, abar, gen):
    """x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps (DDPM (4)'ün yeniden parametrelenmiş biçimi)."""
    eps = torch.randn(x0.shape, generator=gen, dtype=x0.dtype)
    return abar[t].sqrt().to(x0.dtype) * x0 + (1 - abar[t]).sqrt().to(x0.dtype) * eps


def mnist_test():
    """MNIST test kümesi, [0, 255] -> [-1, 1] (DDPM §4: veri [-1, 1]'e ölçeklenir)."""
    d = torchvision.datasets.MNIST(root=str(VERI), train=False, download=True)
    return d.data.to(TD).div(127.5).sub(1.0)          # (10000, 28, 28)


baslangic = time.time()

# ============================================================ 1. Elle örnek
print("=== 1. Elle örnek: T = 3, beta = (0.1, 0.2, 0.3), x0 = 0.8 ===")
beta3 = torch.tensor([0.0, 0.1, 0.2, 0.3], dtype=TD)
alfa3 = 1 - beta3
abar3 = torch.cumprod(alfa3, 0)
snr3 = abar3 / (1 - abar3)
print(" t   beta    alfa    abar     sqrt(abar)  1-abar   SNR       lambda")
for t in range(1, 4):
    print(f" {t}   {beta3[t]:.1f}     {alfa3[t]:.1f}     {abar3[t]:.4f}   {abar3[t].sqrt():.6f}    "
          f"{1 - abar3[t]:.4f}   {snr3[t]:.6f}  {math.log(snr3[t]):.6f}")
x0 = 0.8
v = 0.0                                                # Var[x_0 | x_0] = 0
for t in range(1, 4):
    v = alfa3[t].item() * v + beta3[t].item()          # özyineleme v_t = alfa_t v_{t-1} + beta_t
    print(f"t={t}: ortalama sqrt(abar)*x0 = {abar3[t].sqrt() * x0:.6f}   "
          f"varyans özyinelemesi = {v:.4f}   1 - abar = {1 - abar3[t]:.4f}")
eps = -0.5
x3 = abar3[3].sqrt() * x0 + (1 - abar3[3]).sqrt() * eps
print(f"eps = -0.5 ile x_3 = {abar3[3].sqrt():.6f}*0.8 + {(1 - abar3[3]).sqrt():.6f}*(-0.5) = {x3:.6f}")

g = torch.Generator().manual_seed(1)
N = 1_000_000
x = torch.full((N,), x0, dtype=TD)
for t in range(1, 4):                                  # zinciri adım adım çalıştır
    x = alfa3[t].sqrt() * x + beta3[t].sqrt() * torch.randn(N, generator=g, dtype=TD)
print(f"Monte Carlo (1e6 zincir, adım adım): ortalama {x.mean():.4f} (kapalı {abar3[3].sqrt() * x0:.4f})"
      f"  varyans {x.var():.4f} (kapalı {1 - abar3[3]:.4f})")

z = torch.randn(N, generator=g, dtype=TD)              # x_0 ~ N(0, 1): birim varyans
zve = z.clone()
for t in range(1, 4):
    z = alfa3[t].sqrt() * z + beta3[t].sqrt() * torch.randn(N, generator=g, dtype=TD)
    zve = zve + beta3[t].sqrt() * torch.randn(N, generator=g, dtype=TD)   # ölçeksiz (VE)
    print(f"x_0 ~ N(0,1), t={t}: VP varyans {z.var():.4f}   ölçeksiz (VE) varyans {zve.var():.4f}"
          f"  (kuram VE: {1 + beta3[1:t + 1].sum():.1f})")

# ============================================================ 2. Takvimler
print("\n=== 2. Doğrusal ve kosinüs takvim, T = 1000 ===")
takvim = {"doğrusal": dogrusal_beta(T), "kosinüs": kosinus_beta(T)}
abar = {ad: abar_hesapla(b) for ad, b in takvim.items()}
lam = {ad: log_snr(a) for ad, a in abar.items()}
for ad in takvim:
    b, a, l = takvim[ad], abar[ad], lam[ad]
    print(f"-- {ad}: beta_1 = {b[1]:.6f}  beta_T = {b[T]:.6f}  "
          f"0.999 ile kırpılan adım sayısı = {int((b[1:] >= 0.999 - 1e-12).sum())}")
    print("     t     beta_t      abar_t        sqrt(abar)   SNR            lambda")
    for t in (1, 100, 250, 500, 750, 900, 1000):
        print(f"  {t:5d}   {b[t]:.6f}   {a[t]:.6e}   {a[t].sqrt():.6f}     {a[t] / (1 - a[t]):.6e}   {l[t]:8.4f}")
    tek = bool((l[2:] < l[1:-1]).all())
    t_bir = int((l[1:] < 0).nonzero()[0]) + 1
    az = int((l[1:] < math.log(0.01)).sum())
    print(f"  lambda kesin azalan: {tek}   SNR < 1 olan ilk t: {t_bir}   "
          f"SNR < 0.01 (lambda < -4.61) olan adım: {az} ({az / T:.1%})")

b = takvim["doğrusal"]
yaklasik = -(b.sum() + 0.5 * (b ** 2).sum())
print(f"doğrusal ln abar_T = {torch.log(abar['doğrusal'][T]):.6f}   "
      f"-sum(beta) = {-b.sum():.6f}   -sum(beta) - sum(beta^2)/2 = {yaklasik:.6f}")
u = 500 / T
print(f"kosinüs elle: f(0.5) = {kosinus_f(u):.6f}  f(0) = {kosinus_f(0):.6f}  "
      f"abar_500 = {kosinus_f(u) / kosinus_f(0):.6f}")

from diffusers import DDPMScheduler                     # karşılaştırma için kütüphane takvimleri
for ad, isim in (("doğrusal", "linear"), ("kosinüs", "squaredcos_cap_v2")):
    sch = DDPMScheduler(num_train_timesteps=T, beta_schedule=isim)
    fb = (sch.betas.to(TD) - takvim[ad][1:]).abs().max()
    fa = (sch.alphas_cumprod.to(TD) - abar[ad][1:]).abs().max()
    print(f"diffusers '{isim}' ile en büyük fark: beta {fb:.1e}   abar {fa:.1e}  (diffusers float32)")

x0_test = mnist_test()
V0 = x0_test.var(0).mean().item()                       # piksel başına veri varyansının ortalaması
for ad in takvim:
    a_T = abar[ad][T]
    kl = 0.5 * (a_T * (x0_test ** 2 - 1) - torch.log1p(-a_T))   # KL(N(sqrt(a) x0, 1-a) || N(0,1)) / boyut
    print(f"L_T = KL(q(x_T|x_0) || N(0,I)) ({ad}, MNIST test ortalaması): "
          f"{kl.mean() / math.log(2):.2e} bit/boyut")

# ============================================================ 3. MNIST'e ileri süreç
print("\n=== 3. MNIST görüntüsüne ileri süreç ===")
print(f"MNIST test: {x0_test.shape[0]} görüntü, [-1, 1]; piksel ortalaması {x0_test.mean():.4f}, "
      f"piksel varyansı ortalaması V0 = {V0:.4f}")
goruntu = x0_test[0]
anlar = [0, 50, 100, 200, 300, 400, 500, 700, 850, 1000]
g = torch.Generator().manual_seed(2)
eps_ortak = torch.randn(goruntu.shape, generator=g, dtype=TD)   # iki takvimde aynı gürültü
fig, ax = plt.subplots(2, len(anlar), figsize=(14, 3.4))
for i, ad in enumerate(takvim):
    for j, t in enumerate(anlar):
        xt = abar[ad][t].sqrt() * goruntu + (1 - abar[ad][t]).sqrt() * eps_ortak
        ax[i, j].imshow(xt.numpy(), cmap="gray", vmin=-2.5, vmax=2.5)
        ax[i, j].set_xticks([])
        ax[i, j].set_yticks([])
        if i == 0:
            ax[i, j].set_title(f"t={t}", fontsize=9)
        ax[i, j].set_xlabel(f"√ᾱ={abar[ad][t].sqrt():.2f}", fontsize=8)
    ax[i, 0].set_ylabel(ad, fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0006_mnist_ileri.png", dpi=110)
plt.close(fig)
for t in anlar:
    print(f"t={t:4d}: sqrt(abar) doğrusal {abar['doğrusal'][t].sqrt():.4f}   "
          f"kosinüs {abar['kosinüs'][t].sqrt():.4f}")

# ============================================================ 4. Zincir ile kapalı biçim
print("\n=== 4. Adım adım Markov zinciri ile kapalı biçim (tek görüntü, 4000 zincir, float32) ===")
NZ = 4_000
ZD = torch.float32                                      # zincir float32: hız; istatistik hatası yuvarlamadan çok büyük
kontrol = (1, 10, 100, 250, 500, 750, 1000)
parlak = int(goruntu.flatten().argmax())                # x0 = +1 olan bir piksel
karanlik = 0                                            # sol üst köşe: x0 = -1
x0v = goruntu.flatten()
iz = {}
gecti = True
g = torch.Generator().manual_seed(3)
for ad in takvim:
    b, a = takvim[ad], abar[ad]
    x = x0v.to(ZD).repeat(NZ, 1)                        # (4000, 784): her satır bir zincir
    bs, bk = (1 - b).sqrt().to(ZD), b.sqrt().to(ZD)     # adım katsayıları sqrt(1 - beta_t), sqrt(beta_t)
    kayit = torch.zeros(T + 1, 4, dtype=TD)            # parlak ve karanlık pikselin ortalama, varyansı
    kayit[0] = torch.tensor([x0v[parlak], 0.0, x0v[karanlik], 0.0])
    t0 = time.time()
    print(f"-- {ad}")
    print("     t   max|ort. hatası|  max|z_ort|  max|var. hatası|  max|z_var|")
    for t in range(1, T + 1):
        x = bs[t] * x + bk[t] * torch.randn(x.shape, generator=g, dtype=ZD)
        kayit[t] = torch.stack([x[:, parlak].mean(), x[:, parlak].var(),
                                x[:, karanlik].mean(), x[:, karanlik].var()]).to(TD)
        if t in kontrol:
            m_k = a[t].sqrt() * x0v                     # kapalı biçim ortalaması
            v_k = 1 - a[t]                              # kapalı biçim varyansı
            m_o, v_o = x.to(TD).mean(0), x.to(TD).var(0)
            z_m = (m_o - m_k) / (v_k / NZ).sqrt()        # ortalamanın standart hatasıyla
            z_v = (v_o - v_k) / (v_k * math.sqrt(2 / (NZ - 1)))   # örnek varyansının std hatası
            print(f"  {t:4d}   {(m_o - m_k).abs().max():.5f}           {z_m.abs().max():.2f}"
                  f"        {(v_o - v_k).abs().max():.5f}          {z_v.abs().max():.2f}")
            gecti = gecti and z_m.abs().max() < 5 and z_v.abs().max() < 5
    iz[ad] = kayit
    print(f"  süre {time.time() - t0:.1f} s")
print(f"eşik: 784 pikselin hepsinde |z| < 5  ->  {'GEÇTİ' if gecti else 'KALDI'}")

print("veri kümesi marjinali (10000 test görüntüsü, kapalı biçimle bir örnek):")
g = torch.Generator().manual_seed(4)
for ad in takvim:
    satir = []
    for t in (0, 100, 300, 600, 1000):
        xt = ileri_kapali(x0_test, t, abar[ad], g)
        kuram = abar[ad][t] * V0 + 1 - abar[ad][t]
        satir.append(f"t={t}: {xt.var(0).mean():.4f}/{kuram:.4f}")
    print(f"  {ad}: ortalama piksel varyansı ölçülen/kuram  " + "  ".join(satir))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
tt = torch.arange(T + 1)
for ad, renk in (("doğrusal", "#1f5fbf"), ("kosinüs", "#c2571a")):
    k = iz[ad]
    ax[0].plot(tt, k[:, 0], color=renk, lw=1, label=f"{ad}: zincir, x0=+1")
    ax[0].plot(tt, k[:, 2], color=renk, lw=1, ls=":", label=f"{ad}: zincir, x0=-1")
    ax[0].plot(tt, abar[ad].sqrt(), color="k", lw=0.8, ls="--")
    ax[0].plot(tt, -abar[ad].sqrt(), color="k", lw=0.8, ls="--")
    ax[1].plot(tt, k[:, 1], color=renk, lw=1, label=f"{ad}: zincir")
    ax[1].plot(tt, 1 - abar[ad], color="k", lw=0.8, ls="--")
ax[0].set_title("Örnek ortalaması; kesikli: ±√ᾱ_t (kapalı biçim)")
ax[1].set_title("Örnek varyansı (x0=+1 pikseli); kesikli: 1-ᾱ_t")
for a_ in ax:
    a_.set_xlabel("t")
    a_.legend(fontsize=7)
fig.tight_layout()
fig.savefig(CIKTI / "0006_ortalama_varyans.png", dpi=110)
plt.close(fig)

# ============================================================ 5. Uç SNR
print("\n=== 5. Uç SNR ve sıfır uç SNR düzeltmesi ===")
from diffusers.schedulers.scheduling_ddpm import rescale_zero_terminal_snr
takvim["doğrusal, sıfır uç SNR"] = sifir_uc_snr(takvim["doğrusal"])
abar["doğrusal, sıfır uç SNR"] = abar_hesapla(takvim["doğrusal, sıfır uç SNR"])
lam["doğrusal, sıfır uç SNR"] = log_snr(abar["doğrusal, sıfır uç SNR"])
for ad in takvim:
    a = abar[ad]
    print(f"{ad:24s}: sqrt(abar_1) = {a[1].sqrt():.6f}  sqrt(abar_T) = {a[T].sqrt():.3e}  "
          f"SNR(T) = {a[T] / (1 - a[T]):.3e}  beta_T = {takvim[ad][T]:.6f}")
fd = (rescale_zero_terminal_snr(takvim["doğrusal"][1:].clone()) - takvim["doğrusal, sıfır uç SNR"][1:]).abs().max()
print(f"diffusers rescale_zero_terminal_snr ile en büyük beta farkı: {fd:.1e}")
b3z = sifir_uc_snr(beta3)
ab3z = abar_hesapla(b3z)
print("elle örnek (T=3) düzeltmesi: sqrt(abar') = "
      + ", ".join(f"{v:.6f}" for v in ab3z[1:].sqrt())
      + "   abar' = " + ", ".join(f"{v:.6f}" for v in ab3z[1:])
      + "   beta' = " + ", ".join(f"{v:.6f}" for v in b3z[1:]))

print("görüntü ortalamasının sızması: corr(mean(x_T), mean(x_0)), 10000 test görüntüsü, d kat büyütme")
s_ort = x0_test.mean((1, 2)).std().item()
print(f"görüntü ortalamalarının std'si s = {s_ort:.4f}")
g = torch.Generator().manual_seed(5)
ort0 = x0_test.mean((1, 2))
print("   d   piksel n    doğrusal ölçülen  kuram     sıfır uç SNR ölçülen")
for d in (1, 2, 4, 8):
    n = (28 * d) ** 2
    sonuc = []
    for ad in ("doğrusal", "doğrusal, sıfır uç SNR"):
        a_T = abar[ad][T].to(torch.float32)
        ortT = torch.empty(x0_test.shape[0])
        for i in range(0, x0_test.shape[0], 500):          # bellek için 500'lük parçalar
            parca = x0_test[i:i + 500].to(torch.float32)
            buyuk = parca.repeat_interleave(d, 1).repeat_interleave(d, 2)   # en yakın komşu büyütme
            xt = a_T.sqrt() * buyuk + (1 - a_T).sqrt() * torch.randn(buyuk.shape, generator=g)
            ortT[i:i + 500] = xt.mean((1, 2))
        sonuc.append(torch.corrcoef(torch.stack([ortT.to(TD), ort0]))[0, 1].item())
    a_T = abar["doğrusal"][T].item()
    kuram = math.sqrt(a_T) * s_ort / math.sqrt(a_T * s_ort ** 2 + (1 - a_T) / n)
    print(f"  {d:2d}   {n:7d}    {sonuc[0]:+.4f}           {kuram:.4f}    {sonuc[1]:+.4f}")
for n_ in (64 * 64 * 3, 256 * 256 * 3, 64 * 64 * 4):
    a_T = abar["doğrusal"][T].item()
    print(f"  n = {n_:6d}: s = 0.2 için kuramsal korelasyon "
          f"{math.sqrt(a_T) * 0.2 / math.sqrt(a_T * 0.04 + (1 - a_T) / n_):.3f}")

# ============================================================ 6. Çözünürlük ve kaydırma
print("\n=== 6. Çözünürlük ve takvim kaydırma (kosinüs, t = 500, 1000 test görüntüsü) ===")
t_s = 500
g = torch.Generator().manual_seed(6)
parca = x0_test[:1000].to(torch.float32)
a_k = abar["kosinüs"]
print(f"kosinüs t={t_s}: SNR = {a_k[t_s] / (1 - a_k[t_s]):.4f}  lambda = {lam['kosinüs'][t_s]:.4f}")
print("   d   etkin SNR (ölçülen)  kuram d^2*SNR   kaydırılmış takvimle ölçülen   kaydırılmış abar_t")
goster = {}
for d in (1, 2, 4, 8):
    buyuk = parca.repeat_interleave(d, 1).repeat_interleave(d, 2)
    for kaydirma in (False, True):
        a_t = (kaydir(a_k, d) if kaydirma else a_k)[t_s].to(torch.float32)
        xt = a_t.sqrt() * buyuk + (1 - a_t).sqrt() * torch.randn(buyuk.shape, generator=g)
        kucuk = F.avg_pool2d(xt.unsqueeze(1), d).squeeze(1)       # 28x28'e ortalama havuzlama
        artik = kucuk - a_t.sqrt() * parca                       # gürültü kısmı
        etkin = (a_t / artik.var()).item()                       # sinyal katsayısı^2 / gürültü varyansı
        if kaydirma:
            olc_k, a_kay = etkin, a_t.item()
        else:
            olc = etkin
        goster[(d, kaydirma)] = (xt[0].numpy(), kucuk[0].numpy())
    print(f"  {d:2d}   {olc:10.4f}           {d * d * a_k[t_s] / (1 - a_k[t_s]):10.4f}      "
          f"{olc_k:10.4f}                   {a_kay:.4f}")
print(f"SD3 (23) ile denetim: alfa = d = 2, t_n = 0.5 -> t_m = {2 * 0.5 / (1 + (2 - 1) * 0.5):.4f}; "
      f"lambda farkı = {2 * math.log((1 - 0.5) / 0.5) - 2 * math.log((1 - 2 / 3) / (2 / 3)):.4f} "
      f"(2 ln 2 = {2 * math.log(2):.4f})")

fig, ax = plt.subplots(3, 4, figsize=(10, 7.6))
for j, d in enumerate((1, 2, 4, 8)):
    ax[0, j].imshow(goster[(d, False)][0], cmap="gray", vmin=-2.5, vmax=2.5)
    ax[0, j].set_title(f"d={d}: {28 * d}×{28 * d}, aynı t", fontsize=9)
    ax[1, j].imshow(goster[(d, False)][1], cmap="gray")   # renk aralığı panel başına: genlik değil SNR görünsün
    ax[1, j].set_title("28×28'e ortalama havuz", fontsize=9)
    ax[2, j].imshow(goster[(d, True)][1], cmap="gray")
    ax[2, j].set_title("kaydırılmış takvim, havuz", fontsize=9)
for a_ in ax.flat:
    a_.set_xticks([])
    a_.set_yticks([])
fig.tight_layout()
fig.savefig(CIKTI / "0006_cozunurluk.png", dpi=110)
plt.close(fig)

# ============================================================ 7. Sürekli zaman
print("\n=== 7. Sürekli zaman: ayrık ln abar ile VP-SDE çekirdeği (beta_min = 0.1, beta_max = 20) ===")
bmin, bmax = 0.1, 20.0
print("      N    beta_1       beta_N      max|ln abar ayrık - sürekli|   N * fark")
for Nn in (100, 1000, 10000, 100000):
    i = torch.arange(1, Nn + 1, dtype=TD)
    beta_n = (bmin + (i - 1) / (Nn - 1) * (bmax - bmin)) / Nn        # Song ve ark. Ek C
    ln_ayrik = torch.cumsum(torch.log1p(-beta_n), 0)
    tt_ = i / Nn
    ln_surekli = -(bmin * tt_ + 0.5 * (bmax - bmin) * tt_ ** 2)       # -integral beta(s) ds
    fark = (ln_ayrik - ln_surekli).abs().max().item()
    ikinci = 0.5 * (beta_n ** 2).sum().item()                         # ln(1-b) = -b - b^2/2 - ...
    print(f"  {Nn:6d}   {beta_n[0]:.7f}   {beta_n[-1]:.6f}    {fark:.6f}                     "
          f"{Nn * fark:.3f}    (sum beta^2 / 2 = {ikinci:.6f})")
print(f"sürekli abar(1) = exp(-(0.1 + 9.95)) = {math.exp(-10.05):.4e}")

# ============================================================ şekil: takvimler
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
u = torch.arange(T + 1) / T
cizim = [("doğrusal", "#1f5fbf", "-"), ("kosinüs", "#c2571a", "-"),
         ("doğrusal, sıfır uç SNR", "#1a7f37", "--")]
for ad, renk, ls in cizim:
    ax[0].plot(u, abar[ad], color=renk, ls=ls, label=ad)
    ax[1].plot(u[1:T], lam[ad][1:T], color=renk, ls=ls, label=ad)
    ax[2].semilogy(u[1:], takvim[ad][1:], color=renk, ls=ls, label=ad)
for d, ls in ((2, ":"), (4, "-.")):
    ak = kaydir(abar["kosinüs"], d)
    ax[0].plot(u, ak, color="#7a3fb5", ls=ls, lw=1, label=f"kosinüs, kaydırma d={d}")
    ax[1].plot(u[1:T], log_snr(ak)[1:T], color="#7a3fb5", ls=ls, lw=1, label=f"kosinüs, kaydırma d={d}")
ax[0].set_title("ᾱ_t")
ax[1].set_title("log-SNR λ_t = ln(ᾱ/(1-ᾱ))")
ax[1].axhline(0, color="k", lw=0.5)
ax[2].set_title("β_t (log ölçek)")
for a_ in ax:
    a_.set_xlabel("t / T")
    a_.legend(fontsize=7)
fig.tight_layout()
fig.savefig(CIKTI / "0006_takvimler.png", dpi=110)
plt.close(fig)

print("\nşekiller: 0006_takvimler.png 0006_mnist_ileri.png 0006_ortalama_varyans.png 0006_cozunurluk.png")
print(f"toplam süre: {time.time() - baslangic:.1f} s")
