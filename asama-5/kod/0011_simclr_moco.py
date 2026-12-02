"""Ders 0011 — Kontrastif öğrenme: SimCLR ve MoCo.

Bölümler:
  1. NT-Xent sıfırdan: elle örnek (2 görüntü, 4 görünüm), döngü ve matris sürümü,
     cross_entropy ile eşitlik, gradyan formülleri autograd ile
  2. Sıcaklık ve sert negatifler: negatif ağırlıkları tau'ya göre
  3. InfoNCE alt sınırı: korelasyonlu Gauss çiftinde ln N - L <= I(X;Y) ve <= ln N
  4. Artırma: renk histogramı kestirmesi (yalnız kırpma ve kırpma + renk bozma)
  5. SimCLR: CIFAR-10'da küçük ResNet-18, kısa eğitim (GPU, AMP)
  6. MoCo: momentum kodlayıcı ve kuyruk; birim denetimleri ve kısa eğitim
  7. Değerlendirme: doğrusal yoklama, k-NN, %10 etiketle ince ayar; h ve z karşılaştırması
  8. Çöküş: yalnız pozitif çifti yaklaştıran kayıp
Çalıştırma (GPU için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-5/kod/0011_simclr_moco.py
Tohum sabit. Veri: asama-5/veri/cifar-10-batches-py.
"""
import math
import pickle
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                          # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "cifar-10-batches-py"
t_bas = time.time()
sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe karakter


def tohum(s):
    # Python, NumPy ve PyTorch (CPU + GPU) üreteçlerini aynı tohuma kur.
    np.random.seed(s)
    torch.manual_seed(s)


tohum(0)
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True          # sabit girdi boyunda en hızlı evrişim algoritmasını seç
print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, cihaz {cihaz}")


# ---------------------------------------------------------------------------
# 1. NT-Xent sıfırdan
# ---------------------------------------------------------------------------
def nt_xent_dongu(z, n, tau):
    """SimCLR denklem (1)'i döngüyle, tanımdaki gibi hesaplar.

    z: (2n, d). Sıra: [görüntü 1..n'nin 1. görünümü, görüntü 1..n'nin 2. görünümü].
    i'nin pozitifi j = (i + n) mod 2n. Payda k != i bütün terimleri toplar.
    """
    u = z / z.norm(dim=1, keepdim=True)        # l2 normalleştirme
    toplam = 0.0
    for i in range(2 * n):
        j = (i + n) % (2 * n)
        pay = torch.exp(u[i] @ u[j] / tau)
        payda = sum(torch.exp(u[i] @ u[k] / tau) for k in range(2 * n) if k != i)
        toplam = toplam - torch.log(pay / payda)   # l(i, j)
    return toplam / (2 * n)                    # bütün (i,j) ve (j,i) çiftlerinin ortalaması


def nt_xent(z, tau):
    """NT-Xent, matris biçimi: 2n x 2n benzerlik, köşegen maskeli, satır başına cross_entropy."""
    n2 = z.shape[0]
    n = n2 // 2
    u = F.normalize(z, dim=1)                  # u_i = z_i / ||z_i||
    s = u @ u.T / tau                          # s_ik = cos(z_i, z_k) / tau
    maske = torch.eye(n2, dtype=torch.bool, device=z.device)
    s = s.masked_fill(maske, float("-inf"))    # k = i terimi paydaya girmez: exp(-inf) = 0
    hedef = torch.cat([torch.arange(n, n2), torch.arange(0, n)]).to(z.device)  # i'nin pozitifi
    return F.cross_entropy(s, hedef)           # ortalama -log softmax(s_i)[j]


print("\n=== 1. NT-Xent: elle örnek ===")
# İki görüntü (A, B), her birinin iki görünümü. Sıra: [a1, b1, a2, b2].
# Açılar: a1 0°, a2 60°, b1 180°, b2 120°. Uzunluklar 1 değil: normalleştirme sınansın.
aci = torch.tensor([0.0, 180.0, 60.0, 120.0], dtype=torch.float64) * math.pi / 180
uzunluk = torch.tensor([2.0, 1.0, 0.5, 3.0], dtype=torch.float64)
z_el = torch.stack([torch.cos(aci), torch.sin(aci)], 1) * uzunluk[:, None]
tau = 0.5
u_el = F.normalize(z_el, dim=1)
print("kosinüs matrisi (sıra a1, b1, a2, b2):")
print(np.round((u_el @ u_el.T).numpy(), 4))
el = {"l(a1,a2)": 0.169846, "l(a2,a1)": 0.758624, "L": 0.464235}   # metindeki elle hesap
L_dongu = nt_xent_dongu(z_el, 2, tau)
L_matris = nt_xent(z_el, tau)
s_el = (u_el @ u_el.T / tau).masked_fill(torch.eye(4, dtype=torch.bool), float("-inf"))
satir = -F.log_softmax(s_el, dim=1)
print(f"l(a1,a2) = {satir[0, 2].item():.6f}  (elle {el['l(a1,a2)']})")
print(f"l(b1,b2) = {satir[1, 3].item():.6f}")
print(f"l(a2,a1) = {satir[2, 0].item():.6f}  (elle {el['l(a2,a1)']})")
print(f"l(b2,b1) = {satir[3, 1].item():.6f}")
print(f"L döngü = {L_dongu.item():.6f}, L matris = {L_matris.item():.6f}, elle {el['L']}")
fark_el = max(abs(satir[0, 2].item() - el["l(a1,a2)"]), abs(satir[2, 0].item() - el["l(a2,a1)"]),
              abs(L_matris.item() - el["L"]))
print(f"elle hesapla en büyük fark {fark_el:.1e} (eşik 1e-6): {'GEÇTİ' if fark_el < 1e-6 else 'KALDI'}")
print(f"|döngü - matris| = {abs(L_dongu - L_matris).item():.1e} (eşik 1e-12): "
      f"{'GEÇTİ' if abs(L_dongu - L_matris).item() < 1e-12 else 'KALDI'}")

# Gradyan 1: benzerlik matrisine göre. S'yi serbest yaprak yap (simetri bağı yok).
S = (u_el @ u_el.T).clone().requires_grad_(True)
s_t = (S / tau).masked_fill(torch.eye(4, dtype=torch.bool), float("-inf"))
hedef_el = torch.tensor([2, 3, 0, 1])
F.cross_entropy(s_t, hedef_el).backward()
p = torch.softmax(s_t.detach(), dim=1)
formul = (p - F.one_hot(hedef_el, 4).double()) / (tau * 4)   # (p_ik - 1[k=j]) / (tau * 2N)
formul.fill_diagonal_(0.0)
print("dL/ds formülü (satır a2):", np.round(formul[2].numpy() * tau * 4, 6), "x 1/(tau*2N)")
print(f"|autograd - formül| = {(S.grad - formul).abs().max().item():.1e} (eşik 1e-12)")

# Gradyan 2: tek satır kaybının birim vektör u_i'ye göre gradyanı.
u_yap = u_el.clone().requires_grad_(True)
s_y = (u_yap @ u_yap.T / tau).masked_fill(torch.eye(4, dtype=torch.bool), float("-inf"))
l_a2 = -F.log_softmax(s_y[2], dim=0)[0]        # l(a2, a1): çapa a2, pozitif a1
g_u = torch.autograd.grad(l_a2, u_yap)[0][2]   # yalnız u_a2'ye göre (u_a2 sütunda da var: bakınız metin)
p2 = torch.softmax(s_y[2].detach(), dim=0)
g_formul = (sum(p2[k] * u_el[k] for k in [0, 1, 3]) - u_el[0]) / tau
print(f"dl/du_a2 autograd {np.round(g_u.numpy(), 6)}, formül {np.round(g_formul.numpy(), 6)}")
print(f"|fark| = {(g_u - g_formul).abs().max().item():.1e}")

# Gradyan 3: normalleştirmeden geçiş, z'ye göre: (I - u u^T)/||z|| * dl/du
z_yap = z_el.clone().requires_grad_(True)
u_z = F.normalize(z_yap, dim=1)
u_sabit = u_z.detach()
s_z = torch.stack([u_z[2] @ u_sabit[k] for k in range(4)]) / tau   # çapa a2 türevlenir, diğerleri sabit
s_z = s_z.masked_fill(torch.arange(4) == 2, float("-inf"))
l_z = -F.log_softmax(s_z, dim=0)[0]
g_z = torch.autograd.grad(l_z, z_yap)[0][2]
P = torch.eye(2, dtype=torch.float64) - torch.outer(u_el[2], u_el[2])
g_z_formul = P @ g_formul / z_el[2].norm()
print(f"dl/dz_a2 autograd {np.round(g_z.numpy(), 6)}, formül {np.round(g_z_formul.numpy(), 6)}")
print(f"|fark| = {(g_z - g_z_formul).abs().max().item():.1e}; g_z . u_a2 = {(g_z @ u_el[2]).item():.1e}"
      " (radyal bileşen 0)")


# ---------------------------------------------------------------------------
# 2. Sıcaklık ve sert negatifler
# ---------------------------------------------------------------------------
print("\n=== 2. Sıcaklık: gradyanın negatiflere paylaşımı ===")
poz = 0.8
neg = torch.tensor([0.7, 0.4, 0.1, -0.2, -0.5], dtype=torch.float64)   # en sert 0.7
print("negatif kosinüsler:", neg.tolist(), " pozitif:", poz)
print(" tau   | p+     | negatif payları (p_k / sum p_neg)          | 1-p+   | en sert / en kolay")
taular = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
paylar = []
for t in taular:
    logit = torch.cat([torch.tensor([poz], dtype=torch.float64), neg]) / t
    pr = torch.softmax(logit, 0)
    pay = pr[1:] / pr[1:].sum()
    paylar.append(pay.numpy())
    print(f" {t:<5} | {pr[0].item():.4f} | {np.array2string(pay.numpy(), precision=4)} | "
          f"{1 - pr[0].item():.4f} | {(pr[1] / pr[-1]).item():.3g}")

t_ince = np.logspace(-2, 1, 200)
en_sert_pay = []
for t in t_ince:
    w = np.exp(neg.numpy() / t)
    en_sert_pay.append(w[0] / w.sum())
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].semilogx(t_ince, en_sert_pay, color="C0")
ax[0].axhline(1 / len(neg), color="gray", ls="--", lw=1)
ax[0].text(3, 1 / len(neg) + 0.03, "düzgün (1/5)", color="gray", fontsize=9)
ax[0].set_xlabel("sıcaklık τ (log)")
ax[0].set_ylabel("en sert negatifin gradyan payı")
ax[0].set_title("τ küçüldükçe gradyan en sert negatife yığılır")
genislik = 0.25
for i, t in enumerate([0.1, 0.5, 2.0]):
    ax[1].bar(np.arange(len(neg)) + (i - 1) * genislik, paylar[taular.index(t)], genislik, label=f"τ = {t}")
ax[1].set_xticks(np.arange(len(neg)), [f"{c:.1f}" for c in neg.tolist()])
ax[1].set_xlabel("negatifin kosinüs benzerliği")
ax[1].set_ylabel("gradyandaki pay")
ax[1].legend()
ax[1].set_title("negatif başına pay")
fig.tight_layout()
fig.savefig(CIKTI / "0011_sicaklik.png", dpi=130)
plt.close(fig)


# ---------------------------------------------------------------------------
# 3. InfoNCE alt sınırı
# ---------------------------------------------------------------------------
print("\n=== 3. InfoNCE: ln N - L <= I(X;Y) ve <= ln N ===")


def pmi_gauss(x, y, rho):
    # Standart iki değişkenli Gauss, korelasyon rho: ln p(x,y) - ln p(x) - ln p(y).
    return (-0.5 * math.log(1 - rho ** 2)
            - (rho ** 2 * x ** 2 - 2 * rho * x * y + rho ** 2 * y ** 2) / (2 * (1 - rho ** 2)))


ureteç = torch.Generator().manual_seed(1)
sonuc_mi = {}
I_list = [0.5, 1.0, 2.0, 4.0]
print(" I (nat) | N=2    N=16   N=128  | ln N: 0.693 2.773 4.852")
gecti_mi = True
for I in I_list:
    rho = math.sqrt(1 - math.exp(-2 * I))      # I = -0.5 ln(1 - rho^2) tersi
    satir_mi = []
    for N in [2, 16, 128]:
        tahmin = []
        for _ in range(400):
            x = torch.randn(N, generator=ureteç, dtype=torch.float64)
            y = rho * x + math.sqrt(1 - rho ** 2) * torch.randn(N, generator=ureteç, dtype=torch.float64)
            T = pmi_gauss(x[:, None], y[None, :], rho)          # T_ij = pmi(x_i, y_j); köşegen pozitif
            L = F.cross_entropy(T, torch.arange(N))             # InfoNCE kaybı
            tahmin.append(math.log(N) - L.item())
        e = float(np.mean(tahmin))
        satir_mi.append(e)
        if e > I + 0.02 or e > math.log(N) + 1e-9:
            gecti_mi = False
    sonuc_mi[I] = satir_mi
    print(f" {I:<7} | " + "  ".join(f"{v:.3f}" for v in satir_mi))
print(f"her tahmin <= I (+0.02 örnekleme payı) ve <= ln N: {'GEÇTİ' if gecti_mi else 'KALDI'}")


# ---------------------------------------------------------------------------
# Veri: CIFAR-10 doğrudan pickle'dan, bütünüyle GPU'ya
# ---------------------------------------------------------------------------
def cifar_oku(dosyalar):
    xs, ys = [], []
    for d in dosyalar:
        with open(VERI / d, "rb") as f:
            sozluk = pickle.load(f, encoding="bytes")
        xs.append(sozluk[b"data"].reshape(-1, 3, 32, 32))
        ys.append(np.array(sozluk[b"labels"]))
    return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))


x_egitim, y_egitim = cifar_oku([f"data_batch_{i}" for i in range(1, 6)])
x_test, y_test = cifar_oku(["test_batch"])
x_egitim, y_egitim = x_egitim.to(cihaz), y_egitim.to(cihaz)   # uint8, 150 MB
x_test, y_test = x_test.to(cihaz), y_test.to(cihaz)
ORT = torch.tensor([0.4914, 0.4822, 0.4465], device=cihaz).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616], device=cihaz).view(1, 3, 1, 1)
print(f"\nCIFAR-10: eğitim {tuple(x_egitim.shape)}, test {tuple(x_test.shape)}")


# ---------------------------------------------------------------------------
# GPU'da örnek başına artırma (SimCLR Ek A; CIFAR için Ek B.9: renk gücü 0.5, bulanıklık yok)
# ---------------------------------------------------------------------------
def kirp_boyutla(x, olcek=(0.08, 1.0), oran=(3 / 4, 4 / 3), cevir=True):
    """Rastgele kırp + 32x32'ye yeniden boyutla + yatay çevir; her örnek kendi parametresiyle.

    x: (B,3,32,32) float [0,1]. Alan payı a ~ U(olcek), en-boy r: log r ~ U(log oran).
    Kesir cinsinden genişlik w = sqrt(a r), yükseklik h = sqrt(a / r) (1'e kırpılır).
    affine_grid normalize koordinatta çalışır: çıkış x_o -> girdi w*x_o + cx.
    """
    B = x.shape[0]
    a = torch.empty(B, device=x.device).uniform_(*olcek)
    logr = torch.empty(B, device=x.device).uniform_(math.log(oran[0]), math.log(oran[1]))
    r = torch.exp(logr)
    w = torch.sqrt(a * r).clamp(max=1.0)
    h = torch.sqrt(a / r).clamp(max=1.0)
    cx = (torch.rand(B, device=x.device) * 2 - 1) * (1 - w)    # kutu görüntü içinde kalsın
    cy = (torch.rand(B, device=x.device) * 2 - 1) * (1 - h)
    isaret = torch.where(torch.rand(B, device=x.device) < 0.5, -1.0, 1.0) if cevir else torch.ones(B, device=x.device)
    theta = torch.zeros(B, 2, 3, device=x.device)
    theta[:, 0, 0] = w * isaret
    theta[:, 0, 2] = cx
    theta[:, 1, 1] = h
    theta[:, 1, 2] = cy
    izgara = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, izgara, mode="bilinear", padding_mode="reflection", align_corners=False)


def gri(x):
    # ITU-R 601 parlaklık ağırlıkları (torchvision rgb_to_grayscale ile aynı)
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def renk_boz(x, s=0.5, p_titre=0.8, p_gri=0.2):
    """Renk titretme (parlaklık, karşıtlık, doygunluk, ton; güç 0.8s, 0.8s, 0.8s, 0.2s), p=0.8;
    ardından gri tonlama p=0.2. Sıra sabittir (torchvision sırayı karıştırır). Ton kayması YIQ
    uzayında I-Q düzleminde döndürme ile yaklaşık yapılır (torchvision HSV kullanır)."""
    B = x.shape[0]
    d = x.device
    b, c, sa, hu = 0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s
    uygula = (torch.rand(B, 1, 1, 1, device=d) < p_titre).float()
    y = x
    f_b = torch.empty(B, 1, 1, 1, device=d).uniform_(1 - b, 1 + b)
    y = (y * f_b).clamp(0, 1)                                          # parlaklık
    f_c = torch.empty(B, 1, 1, 1, device=d).uniform_(1 - c, 1 + c)
    m = gri(y).mean(dim=(1, 2, 3), keepdim=True)
    y = ((y - m) * f_c + m).clamp(0, 1)                                # karşıtlık
    f_s = torch.empty(B, 1, 1, 1, device=d).uniform_(1 - sa, 1 + sa)
    g = gri(y)
    y = ((y - g) * f_s + g).clamp(0, 1)                                # doygunluk
    teta = torch.empty(B, device=d).uniform_(-hu, hu) * 2 * math.pi    # ton: açı
    rgb2yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=d)
    yiq2rgb = torch.linalg.inv(rgb2yiq)
    cs, sn = torch.cos(teta), torch.sin(teta)
    R = torch.zeros(B, 3, 3, device=d)
    R[:, 0, 0] = 1
    R[:, 1, 1], R[:, 1, 2], R[:, 2, 1], R[:, 2, 2] = cs, -sn, sn, cs
    M = yiq2rgb @ R @ rgb2yiq                                          # (B,3,3)
    y = torch.einsum("bij,bjhw->bihw", M, y).clamp(0, 1)
    x = uygula * y + (1 - uygula) * x
    gri_yap = (torch.rand(B, 1, 1, 1, device=d) < p_gri).float()
    return gri_yap * gri(x).expand_as(x) + (1 - gri_yap) * x


def norm(x):
    return (x - ORT) / STD


def simclr_artir(xu8, s=0.5):
    x = xu8.float() / 255
    return norm(renk_boz(kirp_boyutla(x), s=s))


# ---------------------------------------------------------------------------
# 4. Renk histogramı kestirmesi
# ---------------------------------------------------------------------------
print("\n=== 4. Artırma: renk histogramı kestirmesi (SimCLR §3.1, Şekil 6) ===")


def renk_hist(x, kutu=8):
    # x: (B,3,32,32) [0,1]. Kanal başına 8 kutulu histogram, birleştir, l1 normalize -> (B, 24)
    q = (x * kutu).long().clamp(max=kutu - 1)
    h = F.one_hot(q, kutu).float().sum(dim=(2, 3))                    # (B,3,kutu)
    h = h.flatten(1)
    return h / h.sum(1, keepdim=True)


def hist_bulma(xu8, renk):
    # İki görünüm üret; 1. görünümün histogramına en yakın 2. görünüm (l1) doğru eş mi?
    x = xu8.float() / 255
    v1 = kirp_boyutla(x)
    v2 = kirp_boyutla(x)
    if renk:
        v1, v2 = renk_boz(v1), renk_boz(v2)
    h1, h2 = renk_hist(v1), renk_hist(v2)
    uzak = torch.cdist(h1, h2, p=1)                                   # (B,B)
    return (uzak.argmin(1) == torch.arange(len(x), device=x.device)).float().mean().item()


tohum(2)
alt = x_egitim[:1000]
for ad, renk in [("yalnız kırpma", False), ("kırpma + renk bozma (s=0.5)", True)]:
    print(f"{ad:<28}: 1000 aday içinde eşi bulma doğruluğu {hist_bulma(alt, renk):.3f} (şans 0.001)")

# Şekil: görünümler
tohum(3)
ornek = x_egitim[[0, 1, 4, 7]].float() / 255
sutunlar = [("özgün", ornek)]
for k in range(3):
    sutunlar.append((f"kırpma {k + 1}", kirp_boyutla(ornek)))
for k in range(3):
    sutunlar.append((f"kırpma+renk {k + 1}", renk_boz(kirp_boyutla(ornek))))
fig, ax = plt.subplots(4, len(sutunlar), figsize=(1.45 * len(sutunlar), 6.2))
for j, (ad, v) in enumerate(sutunlar):
    for i in range(4):
        ax[i, j].imshow(v[i].permute(1, 2, 0).cpu().numpy())
        ax[i, j].axis("off")
    ax[0, j].set_title(ad, fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0011_gorunumler.png", dpi=130)
plt.close(fig)


# ---------------------------------------------------------------------------
# Model: CIFAR için ResNet-18 (SimCLR Ek B.9: ilk 7x7/2 evrişim yerine 3x3/1, en büyük havuzlama yok)
# ---------------------------------------------------------------------------
def kodlayici():
    m = torchvision.models.resnet18(num_classes=10)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Identity()                       # çıkış h: küresel ortalama havuzlamadan sonra 512 boyut
    return m


class SimCLRAg(nn.Module):
    def __init__(self, z_boyut=128):
        super().__init__()
        self.f = kodlayici()
        # izdüşüm başlığı g: z = W2 ReLU(W1 h) (SimCLR §2.1)
        self.g = nn.Sequential(nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Linear(512, z_boyut))

    def forward(self, x):
        h = self.f(x)
        return h, self.g(h)


def kosinus_lr(adim, toplam, taban, isinma):
    # doğrusal ısınma, sonra yeniden başlatmasız kosinüs sönümü
    if adim < isinma:
        return taban * (adim + 1) / isinma
    q = (adim - isinma) / max(1, toplam - isinma)
    return taban * 0.5 * (1 + math.cos(math.pi * q))


@torch.no_grad()
def oznitelik(f, x_u8, bs=1000, bas=False):
    # Artırmasız, eval kipinde öznitelik; bas=True ise başlıktan da geçir (z).
    f.eval()
    cikis = []
    for i in range(0, len(x_u8), bs):
        x = norm(x_u8[i:i + bs].float() / 255).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = f(x)
        if bas:
            o = o[1]
        elif isinstance(o, tuple):
            o = o[0]
        cikis.append(o.float())
    return torch.cat(cikis)


@torch.no_grad()
def knn(oz_e, y_e, oz_t, y_t, k=20):
    # Kosinüs benzerliğiyle en yakın k eğitim örneğinin çoğunluk oyu.
    a = F.normalize(oz_e, dim=1)
    b = F.normalize(oz_t, dim=1)
    dogru = 0
    for i in range(0, len(b), 1000):
        s = b[i:i + 1000] @ a.T
        idx = s.topk(k, dim=1).indices
        oy = F.one_hot(y_e[idx], 10).sum(1)
        dogru += (oy.argmax(1) == y_t[i:i + 1000]).sum().item()
    return dogru / len(b)


SIMCLR_EPOCH = 20
BS = 512
TAU_SIMCLR = 0.5
print(f"\n=== 5. SimCLR: ResNet-18 (CIFAR kökü), {SIMCLR_EPOCH} epoch, batch {BS}, tau {TAU_SIMCLR} ===")
tohum(0)
simclr = SimCLRAg().to(cihaz).to(memory_format=torch.channels_last)
print(f"parametre: kodlayıcı f {sum(p.numel() for p in simclr.f.parameters()) / 1e6:.2f} M, "
      f"başlık g {sum(p.numel() for p in simclr.g.parameters()) / 1e6:.2f} M")
adim_epoch = len(x_egitim) // BS               # son eksik batch atılır
toplam_adim = SIMCLR_EPOCH * adim_epoch
opt = torch.optim.SGD(simclr.parameters(), lr=0.0, momentum=0.9, weight_decay=5e-4)
taban_lr = 0.06 * BS / 256 * 4                 # 0.48
torch.cuda.reset_peak_memory_stats()
kayip_simclr, knn_simclr = [], []
adim = 0
t0 = time.time()
for ep in range(SIMCLR_EPOCH):
    simclr.train()
    sira = torch.randperm(len(x_egitim), device=cihaz)
    toplam = 0.0
    for b in range(adim_epoch):
        idx = sira[b * BS:(b + 1) * BS]
        xb = x_egitim[idx]
        x2 = torch.cat([simclr_artir(xb), simclr_artir(xb)]).contiguous(memory_format=torch.channels_last)
        for gr in opt.param_groups:
            gr["lr"] = kosinus_lr(adim, toplam_adim, taban_lr, adim_epoch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, z = simclr(x2)
        loss = nt_xent(z.float(), TAU_SIMCLR)  # kayıp float32'de: exp(s/tau) taşmasın
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        toplam += loss.item()
        adim += 1
    kayip_simclr.append(toplam / adim_epoch)
    if ep % 5 == 4 or ep == 0:
        oe = oznitelik(simclr, x_egitim[:10000])
        ot = oznitelik(simclr, x_test[:2000])
        knn_simclr.append((ep + 1, knn(oe, y_egitim[:10000], ot, y_test[:2000])))
        print(f"epoch {ep + 1:>2}: kayıp {kayip_simclr[-1]:.4f}, k-NN (10k banka, 2k test) "
              f"{knn_simclr[-1][1]:.3f}, süre {time.time() - t0:.0f} s")
sure_simclr = time.time() - t0
print(f"SimCLR süresi {sure_simclr:.0f} s, tepe GPU belleği "
      f"{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
L_son = kayip_simclr[-1]
print(f"son kayıp {L_son:.4f}; ln(2N-1) = {math.log(2 * BS - 1):.4f}; "
      f"gösterge ln(2N-1) - L = {math.log(2 * BS - 1) - L_son:.3f} nat (bkz. metin: negatifler bağımsız değil)")
print(f"kayıp azaldı mı (ilk {kayip_simclr[0]:.4f} -> son {L_son:.4f}): "
      f"{'GEÇTİ' if L_son < kayip_simclr[0] - 0.5 else 'KALDI'}")


# ---------------------------------------------------------------------------
# 6. MoCo
# ---------------------------------------------------------------------------
print("\n=== 6. MoCo: momentum kodlayıcı ve kuyruk ===")


@torch.no_grad()
def momentum_guncelle(f_k, f_q, m):
    # theta_k <- m theta_k + (1 - m) theta_q   (MoCo denklem 2). Yalnız parametreler.
    for pk, pq in zip(f_k.parameters(), f_q.parameters()):
        pk.mul_(m).add_(pq.detach(), alpha=1 - m)


# Birim denetimi 1: EMA kapalı biçimi
tohum(4)
aq = nn.Linear(3, 2).double()
ak = nn.Linear(3, 2).double()
ak.load_state_dict(aq.state_dict())            # f_k.params = f_q.params (başlangıç)
theta0 = aq.weight.detach().clone()
m_dene = 0.9
gecmis = []
for t in range(1, 6):
    with torch.no_grad():
        aq.weight.add_(torch.randn_like(aq.weight))   # sorgu kodlayıcı "eğitimle" değişir
    gecmis.append(aq.weight.detach().clone())
    momentum_guncelle(ak, aq, m_dene)
kapali = m_dene ** 5 * theta0 + sum((1 - m_dene) * m_dene ** (5 - s) * gecmis[s - 1] for s in range(1, 6))
print(f"EMA: |theta_k - kapalı biçim| = {(ak.weight - kapali).abs().max().item():.1e} (eşik 1e-12)")
print(f"etkin pencere 1/(1-m): m=0.9 -> {1 / (1 - 0.9):.0f}, m=0.99 -> {1 / (1 - 0.99):.0f}, "
      f"m=0.999 -> {1 / (1 - 0.999):.0f} adım")


class Kuyruk:
    """K anahtarlık FIFO sözlük. En eski mini-batch çıkar, yenisi girer."""
    def __init__(self, K, d, dev):
        self.k = F.normalize(torch.randn(K, d, device=dev), dim=1)   # rastgele başlangıç
        self.ptr = 0
        self.K = K

    @torch.no_grad()
    def ekle(self, anahtar):
        n = anahtar.shape[0]
        assert self.K % n == 0                 # batch K'yi böler: yazma hep bitişik
        self.k[self.ptr:self.ptr + n] = anahtar
        self.ptr = (self.ptr + n) % self.K


# Birim denetimi 2: FIFO
kq = Kuyruk(6, 1, "cpu")
for v in range(5):
    kq.ekle(torch.full((2, 1), float(v)))
print("kuyruk (K=6, 5 batch x 2 eklendi):", kq.k.flatten().tolist(), "-> en eski 0 ve 1 çıktı")


def moco_kayip(q, k, kuyruk, tau):
    # Algoritma 1: l_pos (N,1), l_neg (N,K), logit (N,1+K), hedef 0. Denklem (1).
    l_pos = (q * k).sum(1, keepdim=True)
    l_neg = q @ kuyruk.T
    logit = torch.cat([l_pos, l_neg], 1) / tau
    return F.cross_entropy(logit, torch.zeros(len(q), dtype=torch.long, device=q.device))


# Birim denetimi 3: kayıp = denklem (1)'in doğrudan yazımı
tohum(5)
q_ = F.normalize(torch.randn(3, 4, dtype=torch.float64), dim=1)
k_ = F.normalize(torch.randn(3, 4, dtype=torch.float64), dim=1)
kuy_ = F.normalize(torch.randn(5, 4, dtype=torch.float64), dim=1)
dogrudan = torch.stack([-torch.log(torch.exp(q_[i] @ k_[i] / 0.2) /
                                   (torch.exp(q_[i] @ k_[i] / 0.2) + torch.exp(kuy_ @ q_[i] / 0.2).sum()))
                        for i in range(3)]).mean()
print(f"MoCo kaybı: |cross_entropy - denklem (1)| = {(moco_kayip(q_, k_, kuy_, 0.2) - dogrudan).abs().item():.1e}")


class MoCoAg(nn.Module):
    def __init__(self, z_boyut=128):
        super().__init__()
        self.f = kodlayici()
        self.fc = nn.Linear(512, z_boyut)      # MoCo v1: GAP sonrası tek doğrusal katman, 128 boyut

    def forward(self, x):
        h = self.f(x)
        return h, self.fc(h)


def parcali_ileri(ag, x, parca=4):
    # Tek GPU'da "karıştırılmış BN" taklidi: batch'i 4 parçaya böl, her parça BN istatistiğini ayrı alır.
    return torch.cat([ag(xp)[1] for xp in x.chunk(parca)])


MOCO_EPOCH = SIMCLR_EPOCH
K_KUYRUK = 4096
M_MOM = 0.99
TAU_MOCO = 0.2
print(f"MoCo eğitimi: {MOCO_EPOCH} epoch, batch {BS}, K {K_KUYRUK}, m {M_MOM}, tau {TAU_MOCO}")
tohum(0)
moco_q = MoCoAg().to(cihaz).to(memory_format=torch.channels_last)
moco_k = MoCoAg().to(cihaz).to(memory_format=torch.channels_last)
moco_k.load_state_dict(moco_q.state_dict())
for p_ in moco_k.parameters():
    p_.requires_grad_(False)                   # anahtar kodlayıcıya gradyan gitmez
kuyruk = Kuyruk(K_KUYRUK, 128, cihaz)
opt = torch.optim.SGD(moco_q.parameters(), lr=0.0, momentum=0.9, weight_decay=5e-4)
toplam_adim = MOCO_EPOCH * adim_epoch
torch.cuda.reset_peak_memory_stats()
kayip_moco, knn_moco = [], []
adim = 0
t0 = time.time()
for ep in range(MOCO_EPOCH):
    moco_q.train()
    moco_k.train()
    sira = torch.randperm(len(x_egitim), device=cihaz)
    toplam = 0.0
    for b in range(adim_epoch):
        idx = sira[b * BS:(b + 1) * BS]
        xb = x_egitim[idx]
        xq = simclr_artir(xb).contiguous(memory_format=torch.channels_last)
        xk = simclr_artir(xb).contiguous(memory_format=torch.channels_last)
        for gr in opt.param_groups:
            gr["lr"] = kosinus_lr(adim, toplam_adim, taban_lr, adim_epoch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = parcali_ileri(moco_q, xq)
            with torch.no_grad():
                karis = torch.randperm(BS, device=cihaz)          # anahtarları karıştır
                k = parcali_ileri(moco_k, xk[karis])
                k = k[torch.argsort(karis)]                       # eski sıraya döndür
        q = F.normalize(q.float(), dim=1)
        k = F.normalize(k.float(), dim=1)
        loss = moco_kayip(q, k, kuyruk.k, TAU_MOCO)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        momentum_guncelle(moco_k, moco_q, M_MOM)
        kuyruk.ekle(k)
        toplam += loss.item()
        adim += 1
    kayip_moco.append(toplam / adim_epoch)
    if ep % 5 == 4 or ep == 0:
        oe = oznitelik(moco_k.f, x_egitim[:10000])
        ot = oznitelik(moco_k.f, x_test[:2000])
        knn_moco.append((ep + 1, knn(oe, y_egitim[:10000], ot, y_test[:2000])))
        print(f"epoch {ep + 1:>2}: kayıp {kayip_moco[-1]:.4f}, k-NN (anahtar kodlayıcı) {knn_moco[-1][1]:.3f}, "
              f"süre {time.time() - t0:.0f} s")
sure_moco = time.time() - t0
print(f"MoCo süresi {sure_moco:.0f} s, tepe GPU belleği {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
print(f"ln(1+K) = {math.log(1 + K_KUYRUK):.4f}; son kayıp {kayip_moco[-1]:.4f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(range(1, SIMCLR_EPOCH + 1), kayip_simclr, label=f"SimCLR (NT-Xent, τ={TAU_SIMCLR}, 2N-1={2 * BS - 1})")
ax[0].plot(range(1, MOCO_EPOCH + 1), kayip_moco, label=f"MoCo (InfoNCE, τ={TAU_MOCO}, 1+K={1 + K_KUYRUK})")
ax[0].set_xlabel("epoch")
ax[0].set_ylabel("eğitim kaybı")
ax[0].legend(fontsize=8)
ax[0].set_title("kontrastif kayıp")
ax[1].plot(*zip(*knn_simclr), "o-", label="SimCLR")
ax[1].plot(*zip(*knn_moco), "s-", label="MoCo (anahtar kodlayıcı)")
ax[1].set_xlabel("epoch")
ax[1].set_ylabel("k-NN doğruluğu (k=20)")
ax[1].set_title("10k banka, 2k test")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0011_egitim.png", dpi=130)
plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Değerlendirme
# ---------------------------------------------------------------------------
print("\n=== 7. Değerlendirme: doğrusal yoklama, k-NN, ince ayar ===")


def dogrusal_yoklama(oz_e, y_e, oz_t, y_t, epoch=100, bs=1024):
    # Dondurulmuş öznitelik üstünde tek doğrusal katman (lojistik regresyon). Öznitelik
    # eğitim istatistiğiyle standartlaştırılır. Adam, kosinüs öğrenme oranı.
    tohum(6)
    mu, sd = oz_e.mean(0), oz_e.std(0) + 1e-6
    a, b = (oz_e - mu) / sd, (oz_t - mu) / sd
    lin = nn.Linear(a.shape[1], 10).to(cihaz)
    o = torch.optim.Adam(lin.parameters(), lr=1e-3, weight_decay=1e-5)
    adimlar = epoch * math.ceil(len(a) / bs)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, adimlar)
    for _ in range(epoch):
        s = torch.randperm(len(a), device=cihaz)
        for i in range(0, len(a), bs):
            j = s[i:i + bs]
            l = F.cross_entropy(lin(a[j]), y_e[j])
            o.zero_grad()
            l.backward()
            o.step()
            sch.step()
    with torch.no_grad():
        return (lin(b).argmax(1) == y_t).float().mean().item()


tohum(0)
rastgele = SimCLRAg().to(cihaz).to(memory_format=torch.channels_last)   # eğitilmemiş, aynı mimari
tablo = {}
for ad, ag, bas in [("rastgele kodlayıcı (h)", rastgele, False), ("SimCLR h (512)", simclr, False),
                    ("SimCLR z = g(h) (128)", simclr, True), ("MoCo h (anahtar, 512)", moco_k.f, False)]:
    oe = oznitelik(ag, x_egitim, bas=bas)
    ot = oznitelik(ag, x_test, bas=bas)
    dy = dogrusal_yoklama(oe, y_egitim, ot, y_test)
    kn = knn(oe, y_egitim, ot, y_test)
    tablo[ad] = (dy, kn)
    print(f"{ad:<24}: doğrusal yoklama {dy:.4f}, k-NN (k=20, 50k banka) {kn:.4f}")

fark_rastgele = tablo["SimCLR h (512)"][0] - tablo["rastgele kodlayıcı (h)"][0]
print(f"SimCLR h - rastgele (doğrusal yoklama) = {fark_rastgele * 100:.1f} puan (eşik 10): "
      f"{'GEÇTİ' if fark_rastgele > 0.10 else 'KALDI'}")
fark_hz = tablo["SimCLR h (512)"][0] - tablo["SimCLR z = g(h) (128)"][0]
print(f"h - z (doğrusal yoklama) = {fark_hz * 100:.1f} puan (beklenen > 0): {'GEÇTİ' if fark_hz > 0 else 'KALDI'}")

# %10 etiket: 500 örnek/sınıf
tohum(7)
etiketli = torch.cat([torch.nonzero(y_egitim == c).flatten()[torch.randperm(5000, device=cihaz)[:500]]
                      for c in range(10)])
print(f"\n%10 etiket: {len(etiketli)} örnek (sınıf başına 500)")
oe = oznitelik(simclr, x_egitim[etiketli])
ot = oznitelik(simclr, x_test)
dy10 = dogrusal_yoklama(oe, y_egitim[etiketli], ot, y_test, epoch=200, bs=256)
print(f"SimCLR h, doğrusal yoklama (%10 etiket): {dy10:.4f}")


def ince_ayar(baslangic, epoch=30, bs=256, lr=0.05):
    # Bütün ağ eğitilir: kodlayıcı + yeni doğrusal sınıflandırıcı. Artırma: kırp (0.5-1) + çevir.
    tohum(8)
    f = kodlayici().to(cihaz).to(memory_format=torch.channels_last)
    if baslangic is not None:
        f.load_state_dict(baslangic.state_dict())
    bas = nn.Linear(512, 10).to(cihaz)
    params = list(f.parameters()) + list(bas.parameters())
    o = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
    xe, ye = x_egitim[etiketli], y_egitim[etiketli]
    adim_ep = math.ceil(len(xe) / bs)
    a = 0
    for _ in range(epoch):
        f.train()
        s = torch.randperm(len(xe), device=cihaz)
        for i in range(0, len(xe), bs):
            j = s[i:i + bs]
            x = norm(kirp_boyutla(xe[j].float() / 255, olcek=(0.5, 1.0))).contiguous(memory_format=torch.channels_last)
            for gr in o.param_groups:
                gr["lr"] = kosinus_lr(a, epoch * adim_ep, lr, adim_ep)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l = F.cross_entropy(bas(f(x)).float(), ye[j])
            o.zero_grad(set_to_none=True)
            l.backward()
            o.step()
            a += 1
    f.eval()
    dogru = 0
    with torch.no_grad():
        for i in range(0, len(x_test), 1000):
            x = norm(x_test[i:i + 1000].float() / 255).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dogru += (bas(f(x)).argmax(1) == y_test[i:i + 1000]).sum().item()
    return dogru / len(x_test)


t0 = time.time()
ia_simclr = ince_ayar(simclr.f)
ia_rastgele = ince_ayar(None)
print(f"ince ayar (%10 etiket, 30 epoch): SimCLR başlangıçlı {ia_simclr:.4f}, rastgele başlangıçlı "
      f"{ia_rastgele:.4f}, süre {time.time() - t0:.0f} s")
print(f"SimCLR ince ayar > rastgele ince ayar: {'GEÇTİ' if ia_simclr > ia_rastgele else 'KALDI'}")


# ---------------------------------------------------------------------------
# 8. Çöküş
# ---------------------------------------------------------------------------
print("\n=== 8. Çöküş: yalnız pozitif çifti yaklaştıran kayıp ===")


@torch.no_grad()
def yayilim_olc(ag):
    z = F.normalize(oznitelik(ag, x_test[:2000], bas=True), dim=1)
    std = z.std(0).mean().item()               # boyut başına standart sapmanın ortalaması
    c = z @ z.T
    ort_cos = (c.sum() - c.diagonal().sum()).item() / (len(z) * (len(z) - 1))
    return std, ort_cos


tohum(0)
cok = SimCLRAg().to(cihaz).to(memory_format=torch.channels_last)
cok.load_state_dict(simclr.state_dict())       # yayılmış (eğitilmiş) SimCLR ağından başla
s0, c0 = yayilim_olc(cok)
print(f"adım   0 (SimCLR ağırlığı): boyut başına std {s0:.4f}, farklı görüntülerin ort. kosinüsü {c0:.4f}")
o = torch.optim.SGD(cok.parameters(), lr=0.05, momentum=0.9)
for a in range(1, 301):
    cok.train()
    idx = torch.randint(0, len(x_egitim), (BS,), device=cihaz)
    xb = x_egitim[idx]
    x2 = torch.cat([simclr_artir(xb), simclr_artir(xb)]).contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, z = cok(x2)
    z = F.normalize(z.float(), dim=1)
    loss = -(z[:BS] * z[BS:]).sum(1).mean()    # yalnız hizalama: -cos(z_i, z_j); negatif terimi yok
    o.zero_grad(set_to_none=True)
    loss.backward()
    o.step()
    if a in (25, 100, 300):
        s1, c1 = yayilim_olc(cok)
        print(f"adım {a:>3} (yalnız hizalama): boyut başına std {s1:.4f}, ort. kosinüs {c1:.4f}, "
              f"kayıp {loss.item():.4f}")
print(f"düzgün dağılım referansı 1/sqrt(128) = {1 / math.sqrt(128):.4f}")
print(f"çöküş: 300 adımda std < 0.01 ve ort. kosinüs > 0.9: {'GEÇTİ' if s1 < 0.01 and c1 > 0.9 else 'KALDI'}")

print(f"\ntoplam süre {time.time() - t_bas:.0f} s")
