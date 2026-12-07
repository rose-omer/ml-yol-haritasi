"""Ders 0013 — Öz-damıtma: DINO, DINOv2, DINOv3.

Bölümler:
  1. Elle örnekler: DINO kaybı (K=3), merkez güncellemesi, H = h + KL,
     Sinkhorn-Knopp (3 örnek, 2 prototip), KoLeo (3 nokta), Gram kaybı (2 yama)
  2. DINO kaybı sıfırdan (çoklu kırpım, merkezleme, sıcaklık): döngülü tanımla
     karşılaştırma, analitik gradyan, durdurulmuş gradyan; iBOT kaybı,
     Sinkhorn-Knopp ve Gram kaybının döndürmeye değişmezliği
  3. CIFAR-10'da kısa DINO eğitimi: merkezleme ve keskinleştirmenin çöküşe etkisi
  4. DINO ViT-S/16 ve denetimli ViT-S/16: son katman CLS dikkat haritaları
  5. DINOv2 ve DINOv3 dondurulmuş yama öznitelikleri: benzerlik haritası,
     PCA renklendirme, CLS-yama kosinüsü, yüksek çözünürlüklü Gram
  6. Doğrusal yoklama: CIFAR-10 sınıflandırma (CLS) ve mozaik bölütleme (yama)
GPU, gpu_calistir.py ile çalıştırılır. Tohum sabit. Ağırlıklar asama-5/agirlik altına iner.
"""
import copy
import sys
import math
import os
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
KOK = Path(__file__).resolve().parents[2]                 # ml-yol-haritasi
os.environ.setdefault("TORCH_HOME", str(KOK / "asama-5/agirlik/torch"))
os.environ.setdefault("HF_HOME", str(KOK / "asama-5/agirlik/hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cv2
import matplotlib
matplotlib.use("Agg")                                     # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.ops import roi_align

t_bas = time.time()
CIKTI = KOK / "asama-5/kod/cikti"
CIKTI.mkdir(exist_ok=True)
GORUNTU = KOK / "asama-4/veri/opencv"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def tohum(s=0):
    torch.manual_seed(s)
    np.random.seed(s)


def baslik(s):
    print(f"\n=== {s} ===")


def v(t, n=4):                                            # tensörü kısa yaz
    return "(" + ", ".join(f"{x:.{n}f}" for x in t.flatten().tolist()) + ")"


print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, timm {timm.__version__}, "
      f"GPU: {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'yok'}")
tohum(0)

# ---------------------------------------------------------------------------
# Ortak kayıp fonksiyonları (Bölüm 2'de denetlenir, Bölüm 3'te kullanılır)
# ---------------------------------------------------------------------------


class DINOKaybi(nn.Module):
    """DINO denklem (3): öğretmen yalnız küresel kırpımları, öğrenci hepsini görür."""

    def __init__(self, K, tau_s=0.1, m=0.9, merkez=True):
        super().__init__()
        self.tau_s, self.m, self.merkez = tau_s, m, merkez
        self.register_buffer("c", torch.zeros(1, K))      # merkez c (denklem 4)

    def forward(self, s_cikti, t_cikti, tau_t, n_kuresel=2):
        # s_cikti: (V*B, K) öğrenci çıkışı; önce 2 küresel, sonra yerel kırpımlar
        # t_cikti: (2*B, K) öğretmen çıkışı; yalnız küresel kırpımlar
        B = t_cikti.shape[0] // n_kuresel
        V = s_cikti.shape[0] // B
        s_log = F.log_softmax(s_cikti / self.tau_s, dim=-1).chunk(V)
        t = t_cikti.detach()                              # durdurulmuş gradyan
        Pt = F.softmax((t - self.c) / tau_t, dim=-1).chunk(n_kuresel)  # merkezle + keskinleştir
        toplam, n = 0.0, 0
        for i, pt in enumerate(Pt):
            for j, ls in enumerate(s_log):
                if j == i:                                # aynı görünüm çifti atlanır (x' != x)
                    continue
                toplam = toplam + (-(pt * ls).sum(-1)).mean()
                n += 1
        if self.merkez:
            self.merkezi_guncelle(t)
        return toplam / n

    @torch.no_grad()
    def merkezi_guncelle(self, t):
        self.c.mul_(self.m).add_((1 - self.m) * t.mean(0, keepdim=True))


def ibot_kaybi(s_yama, t_yama, maske, tau_s, tau_t, c):
    """iBOT: yalnız öğrencide maskeli yamalarda öğretmen dağılımı ile çapraz entropi."""
    pt = F.softmax((t_yama.detach() - c) / tau_t, dim=-1)
    ls = F.log_softmax(s_yama / tau_s, dim=-1)
    k = -(pt * ls).sum(-1)                                # (B, P)
    m = maske.float()
    return ((k * m).sum(-1) / m.sum(-1).clamp(min=1)).mean()


@torch.no_grad()
def sinkhorn_knopp(skor, tau, n_yineleme=3, iz=None):
    """DINOv2 açık kodundaki biçim: Q (K x B); prototip satırı 1/K, örnek sütunu 1/B."""
    Q = torch.exp(skor / tau).t()                         # (K, B)
    K, B = Q.shape
    Q = Q / Q.sum()
    for _ in range(n_yineleme):
        Q = Q / Q.sum(dim=1, keepdim=True) / K            # her prototipin toplam payı 1/K
        Q = Q / Q.sum(dim=0, keepdim=True) / B            # her örneğin toplamı 1/B
        if iz is not None:
            iz.append((Q * B).t().clone())
    return (Q * B).t()                                    # (B, K), her satır toplamı 1


def koleo(x, eps=1e-8):
    """KoLeo: -(1/n) sum_i ln(min_{j != i} ||x_i - x_j||), x önce L2-normalize."""
    x = F.normalize(x, dim=-1)
    d = torch.cdist(x, x)
    d = d + torch.diag(torch.full((len(x),), float("inf"), dtype=x.dtype, device=x.device))
    return -torch.log(d.min(dim=1).values + eps).mean()


def gram_kaybi(Xs, Xg):
    """DINOv3 denklem (2): || Xs Xs^T - Xg Xg^T ||_F^2, satırlar L2-normalize."""
    Xs, Xg = F.normalize(Xs, dim=-1), F.normalize(Xg, dim=-1)
    return ((Xs @ Xs.T - Xg @ Xg.T) ** 2).sum()


# ---------------------------------------------------------------------------
baslik("1. Elle örnekler (float64)")
d64 = torch.float64
gt = torch.tensor([1.0, 0.5, 0.0], dtype=d64)            # öğretmen çıkışı g_t(x)
c = torch.tensor([0.5, 0.0, 0.0], dtype=d64)             # merkez
gs = torch.tensor([0.5, 0.0, 0.5], dtype=d64, requires_grad=True)  # öğrenci çıkışı
tau_t, tau_s = 0.25, 0.5
z = (gt - c) / tau_t
Pt = F.softmax(z, dim=0)
Ps = F.softmax(gs / tau_s, dim=0)
H = -(Pt * Ps.log()).sum()
H.backward()
h = -(Pt * Pt.log()).sum()
KL = (Pt * (Pt.log() - Ps.log())).sum()
print(f"(g_t - c)/tau_t = {v(z)}   P_t = {v(Pt)}")
print(f"g_s/tau_s = {v(gs.detach() / tau_s)}   P_s = {v(Ps.detach())}")
print(f"H(P_t, P_s) = {H.item():.4f}   h(P_t) = {h.item():.4f}   KL(P_t||P_s) = {KL.item():.4f}   h + KL = {(h + KL).item():.4f}")
print(f"analitik gradyan (P_s - P_t)/tau_s = {v((Ps - Pt).detach() / tau_s)}   autograd = {v(gs.grad)}")
for tt in [1.0, 0.25, 0.04]:
    p = F.softmax((gt - c) / tt, dim=0)
    print(f"merkezli, tau_t = {tt:<4}: P_t = {v(p)}  entropi {-(p * p.clamp_min(1e-300).log()).sum().item():.4f}")
p = F.softmax(gt / tau_t, dim=0)
print(f"merkezsiz, tau_t = 0.25: P_t = {v(p)}  entropi {-(p * p.log()).sum().item():.4f}   (ln 3 = {math.log(3):.4f})")
T = torch.tensor([[1.0, 0.5, 0.0], [0.0, 1.5, 0.5]], dtype=d64)
c_yeni = 0.9 * c + 0.1 * T.mean(0)
print(f"merkez güncellemesi m = 0.9: batch ortalaması {v(T.mean(0))} -> c = {v(c_yeni)}")

M = torch.tensor([[4.0, 1.0], [3.0, 1.0], [1.0, 2.0]], dtype=d64)  # exp(skor/tau), tau = 1
iz = []
P_sk = sinkhorn_knopp(M.log(), 1.0, 3, iz)
print(f"softmax (satır normalleştirme): {v(M / M.sum(1, keepdim=True))}  prototip payları {v((M / M.sum(1, keepdim=True)).mean(0))}")
for i, P in enumerate(iz, 1):
    print(f"SK yineleme {i}: P = {v(P)}  prototip payları {v(P.mean(0))}  satır toplamları {v(P.sum(1), 2)}")

for ad, aci in [("0, 90, 180 derece", [0, 90, 180]), ("0, 45, 180 derece", [0, 45, 180])]:
    a = torch.tensor(aci, dtype=d64) * math.pi / 180
    X = torch.stack([a.cos(), a.sin()], 1)
    dd = torch.cdist(X, X) + torch.diag(torch.full((3,), float("inf"), dtype=d64))
    print(f"KoLeo {ad}: en yakın uzaklıklar {v(dd.min(1).values)}  L_koleo = {koleo(X).item():.4f}")

Xs = torch.tensor([[1.0, 0.0], [0.6, 0.8]], dtype=d64)
Xg = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=d64)
R = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=d64)   # 90 derece döndürme
print(f"Gram: Xs Xs^T = {v(Xs @ Xs.T)}  Xg Xg^T = {v(Xg @ Xg.T)}  L_Gram = {gram_kaybi(Xs, Xg).item():.4f}")
print(f"Gram: Xs R ile L_Gram(Xs R, Xg) = {gram_kaybi(Xs @ R, Xg).item():.4f}  L_Gram(Xs R, Xs) = {gram_kaybi(Xs @ R, Xs).item():.4f}  ||Xs R - Xs||_F = {(Xs @ R - Xs).norm().item():.4f}")

# ---------------------------------------------------------------------------
baslik("2. DINO kaybı sıfırdan ve denetimler")
tohum(0)
B, K, V = 8, 64, 6                                        # 2 küresel + 4 yerel kırpım
s_cikti = torch.randn(V * B, K, dtype=d64, requires_grad=True)
t_cikti = torch.randn(2 * B, K, dtype=d64, requires_grad=True)
kayip_fn = DINOKaybi(K, tau_s=0.1, m=0.9).double()
kayip_fn.c.copy_(0.3 * torch.randn(1, K, dtype=d64))
c0 = kayip_fn.c.clone()
L = kayip_fn(s_cikti, t_cikti, tau_t=0.04)
L.backward()
# döngülü tanım: denklem (3), her örnek ve her (x, x') çifti ayrı
toplam, n_cift = 0.0, 0
for b in range(B):
    for i in range(2):
        pt = F.softmax((t_cikti[i * B + b].detach() - c0[0]) / 0.04, 0)
        for j in range(V):
            if j == i:
                continue
            toplam += -(pt * F.log_softmax(s_cikti[j * B + b].detach() / 0.1, 0)).sum().item()
            n_cift += 1
L_dongu = toplam / n_cift
print(f"çift sayısı 2*(V-1) = {n_cift // B}; vektörel {L.item():.10f}  döngülü {L_dongu:.10f}  fark {abs(L.item() - L_dongu):.1e}")
# analitik gradyan: dL/dg_s(x') = sum_{i != j} (P_s - P_t,i) / (tau_s * n_cift)
Ps_all = F.softmax(s_cikti.detach() / 0.1, -1).view(V, B, K)
Pt_all = F.softmax((t_cikti.detach() - c0) / 0.04, -1).view(2, B, K)
g = torch.zeros(V, B, K, dtype=d64)
for j in range(V):
    for i in range(2):
        if i != j:
            g[j] += (Ps_all[j] - Pt_all[i]) / (0.1 * 2 * (V - 1) * B)
print(f"analitik gradyan ile autograd max fark: {(g.view(V * B, K) - s_cikti.grad).abs().max().item():.1e}")
print(f"öğretmen çıkışının gradyanı: {t_cikti.grad}  (durdurulmuş gradyan)")
print(f"merkez: güncelleme sonrası c - (0.9 c0 + 0.1 ort(t)) max fark "
      f"{(kayip_fn.c - (0.9 * c0 + 0.1 * t_cikti.detach().mean(0, keepdim=True))).abs().max().item():.1e}")

P_ = 10
s_y = torch.randn(B, P_, K, dtype=d64)
t_y = torch.randn(B, P_, K, dtype=d64)
maske = torch.rand(B, P_) < 0.4
Li = ibot_kaybi(s_y, t_y, maske, 0.1, 0.04, c0)
top = []
for b in range(B):
    terimler = [-(F.softmax((t_y[b, p] - c0[0]) / 0.04, 0) * F.log_softmax(s_y[b, p] / 0.1, 0)).sum().item()
                for p in range(P_) if maske[b, p]]
    top.append(sum(terimler) / max(len(terimler), 1))
print(f"iBOT kaybı: vektörel {Li.item():.10f}  döngülü {sum(top) / B:.10f}  maskeli yama oranı {maske.float().mean().item():.3f}")

tohum(0)
skor = torch.randn(256, 512) * 0.2 + torch.linspace(0, 0.5, 512)  # bazı prototipler sistematik yüksek
for n_it in [0, 1, 3]:
    if n_it == 0:
        P = F.softmax(skor / 0.05, -1)
        ad = "softmax"
    else:
        P = sinkhorn_knopp(skor, 0.05, n_it)
        ad = f"SK {n_it} yineleme"
    pay = P.mean(0) * 512
    print(f"{ad:<14}: satır toplamı sapması {(P.sum(1) - 1).abs().max().item():.1e}; "
          f"prototip payı x K: en küçük {pay.min().item():.3f}, en büyük {pay.max().item():.3f}")

tohum(0)
X = torch.randn(196, 384, dtype=d64)
Q, _ = torch.linalg.qr(torch.randn(384, 384, dtype=d64))
print(f"Gram değişmezliği (P=196, d=384): ||XQ - X||_F = {(X @ Q - X).norm().item():.2f}, "
      f"L_Gram(XQ, X) = {gram_kaybi(X @ Q, X).item():.1e}")
Xk = F.normalize(torch.randn(64, 32, dtype=d64), dim=-1)
Xk.requires_grad_(True)
lk = koleo(Xk)
lk.backward()
dd = torch.cdist(Xk.detach(), Xk.detach()) + torch.diag(torch.full((64,), float("inf"), dtype=d64))
i = dd.min(1).values.argmin().item()
j = dd[i].argmin().item()
adim = Xk.detach() - 0.01 * Xk.grad
print(f"KoLeo: en yakın çift ({i}, {j}) uzaklık {dd[i, j].item():.4f}; -0.01*gradyan adımından sonra "
      f"{(F.normalize(adim[i], dim=0) - F.normalize(adim[j], dim=0)).norm().item():.4f}")

# ---------------------------------------------------------------------------
baslik("3. CIFAR-10'da kısa DINO eğitimi: çöküş deneyi")
egitim = torchvision.datasets.CIFAR10(root=str(KOK / "asama-5/veri"), train=True, download=False)
test = torchvision.datasets.CIFAR10(root=str(KOK / "asama-5/veri"), train=False, download=False)
g_np = np.random.default_rng(0)
i_egt = g_np.choice(50000, 10000, replace=False)
i_tst = g_np.choice(10000, 2000, replace=False)
Xtr = torch.tensor(egitim.data[i_egt]).permute(0, 3, 1, 2).float().div(255).to(dev)
ytr = torch.tensor(np.array(egitim.targets)[i_egt]).to(dev)
Xte = torch.tensor(test.data[i_tst]).permute(0, 3, 1, 2).float().div(255).to(dev)
yte = torch.tensor(np.array(test.targets)[i_tst]).to(dev)
C_ORT = torch.tensor([0.4914, 0.4822, 0.4465], device=dev).view(1, 3, 1, 1)
C_STD = torch.tensor([0.2470, 0.2435, 0.2616], device=dev).view(1, 3, 1, 1)


def kirp(x, boy, olcek):
    """Rastgele boyutlu kırpım + yatay çevirme + renk bozma + gri; hepsi örnek başına."""
    n = x.shape[0]
    s = torch.empty(n, device=dev).uniform_(*olcek)                     # alan oranı
    r = torch.exp(torch.empty(n, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3)))
    w = (32 * torch.sqrt(s * r)).clamp(max=32)
    hh = (32 * torch.sqrt(s / r)).clamp(max=32)
    x0 = torch.rand(n, device=dev) * (32 - w)
    y0 = torch.rand(n, device=dev) * (32 - hh)
    kutu = torch.stack([torch.arange(n, device=dev).float(), x0, y0, x0 + w, y0 + hh], 1)
    y = roi_align(x, kutu, output_size=boy, spatial_scale=1.0, sampling_ratio=2, aligned=True)
    cev = torch.rand(n, 1, 1, 1, device=dev) < 0.5
    y = torch.where(cev, y.flip(-1), y)
    renk = torch.rand(n, 1, 1, 1, device=dev) < 0.8
    par = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.6, 1.4)
    kar = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.6, 1.4)
    doy = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.6, 1.4)
    gri = (0.299 * y[:, :1] + 0.587 * y[:, 1:2] + 0.114 * y[:, 2:])
    z = y * par
    z = (z - z.mean((1, 2, 3), keepdim=True)) * kar + z.mean((1, 2, 3), keepdim=True)
    gz = 0.299 * z[:, :1] + 0.587 * z[:, 1:2] + 0.114 * z[:, 2:]
    z = (z - gz) * doy + gz
    y = torch.where(renk, z.clamp(0, 1), y)
    y = torch.where(torch.rand(n, 1, 1, 1, device=dev) < 0.2, gri.expand_as(y), y)
    return (y - C_ORT) / C_STD


class Omurga(nn.Module):
    """Küçük CNN; GroupNorm: batch'e bağlı normalizasyon yok, çöküşü yalnız merkezleme ve keskinleştirme önler."""

    def __init__(self):
        super().__init__()
        def blok(a, b, s):
            return [nn.Conv2d(a, b, 3, s, 1, bias=False), nn.GroupNorm(8, b), nn.GELU()]
        self.net = nn.Sequential(*blok(3, 64, 1), *blok(64, 128, 2), *blok(128, 128, 1),
                                 *blok(128, 256, 2), *blok(256, 256, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x)


class Bas(nn.Module):
    """İzdüşüm başı: 3 katmanlı MLP, d = 64 darboğaz, L2 normalize, ağırlığı normalize doğrusal katman (K)."""

    def __init__(self, D=256, K=1024):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(D, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 64))
        self.son = nn.Parameter(torch.randn(K, 64) * 0.02)

    def forward(self, f):
        z = F.normalize(self.mlp(f), dim=-1)
        return z @ F.normalize(self.son, dim=-1).T          # her logit bir kosinüs: [-1, 1]


class DinoAg(nn.Module):
    def __init__(self, K=1024):
        super().__init__()
        self.f, self.h = Omurga(), Bas(256, K)

    def forward(self, x):
        return self.h(self.f(x))


@torch.no_grad()
def ozellik_cnn(f, X, n=1000):
    f.eval()
    return torch.cat([f((X[i:i + n] - C_ORT) / C_STD).float() for i in range(0, len(X), n)])


@torch.no_grad()
def knn(ftr, ytr_, fte, yte_, k=20, T=0.07):
    """DINO'nun k-NN değerlendirmesi: kosinüs benzerliği, exp(s/T) ağırlıklı oy."""
    ftr, fte = F.normalize(ftr, dim=1), F.normalize(fte, dim=1)
    s, i = (fte @ ftr.T).topk(k, dim=1)
    oy = torch.zeros(len(fte), 10, device=fte.device).scatter_add_(1, ytr_[i], (s / T).exp())
    return (oy.argmax(1) == yte_).float().mean().item()


K_CIK, BATCH, EPOCH, N_YEREL = 1024, 256, 30, 4
ADIM = len(Xtr) // BATCH


def dino_egit(merkez, tau_t_fn):
    tohum(0)
    ogr = DinoAg(K_CIK).to(dev)
    ogrt = copy.deepcopy(ogr)
    ogrt.requires_grad_(False)
    kf = DINOKaybi(K_CIK, tau_s=0.1, m=0.9, merkez=merkez).to(dev)
    opt = torch.optim.AdamW(ogr.parameters(), lr=1e-3, weight_decay=0.04)
    top = EPOCH * ADIM
    gecmis = []
    for ep in range(EPOCH):
        perm = torch.randperm(len(Xtr), device=dev)
        top_h = top_kl = top_bas = top_L = 0.0
        ogr.train()
        for j in range(ADIM):
            k = ep * ADIM + j
            lr = 1e-3 * min(1.0, (k + 1) / (0.1 * top)) * 0.5 * (1 + math.cos(math.pi * k / top))
            for gp in opt.param_groups:
                gp["lr"] = lr
            beta = 1 - (1 - 0.99) * (math.cos(math.pi * k / top) + 1) / 2   # 0.99 -> 1, kosinüs
            tau_t = tau_t_fn(k / top)
            xb = Xtr[perm[j * BATCH:(j + 1) * BATCH]]
            kur = torch.cat([kirp(xb, 32, (0.4, 1.0)) for _ in range(2)])
            yer = torch.cat([kirp(xb, 16, (0.1, 0.4)) for _ in range(N_YEREL)])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = torch.cat([ogr(kur), ogr(yer)]).float()
                with torch.no_grad():
                    t = ogrt(kur).float()
            with torch.no_grad():                         # ölçüler: merkez güncellenmeden önce
                pt = F.softmax((t[:BATCH] - kf.c) / tau_t, -1)
                lps = F.log_softmax(s[BATCH:2 * BATCH] / 0.1, -1)
                top_h += torch.special.entr(pt).sum(-1).mean().item()
                top_kl += (torch.special.xlogy(pt, pt) - pt * lps).sum(-1).mean().item()
                top_bas += pt.mean(0).max().item()
            L = kf(s, t, tau_t)
            opt.zero_grad(set_to_none=True)
            L.backward()
            nn.utils.clip_grad_norm_(ogr.parameters(), 3.0)
            opt.step()
            top_L += L.item()
            with torch.no_grad():                         # öğretmen = öğrencinin EMA'sı
                for po, pg in zip(ogrt.parameters(), ogr.parameters()):
                    po.mul_(beta).add_(pg.detach(), alpha=1 - beta)
        gecmis.append((top_h / ADIM, top_kl / ADIM, top_bas / ADIM, top_L / ADIM))
    return ogr, ogrt, gecmis


tohum(0)
f_rast = Omurga().to(dev)
knn_rast = knn(ozellik_cnn(f_rast, Xtr), ytr, ozellik_cnn(f_rast, Xte), yte)
print(f"veri: 10000 eğitim, 2000 test; batch {BATCH}, {EPOCH} epoch ({EPOCH * ADIM} adım), "
      f"2 küresel 32x32 + {N_YEREL} yerel 16x16 kırpım, K = {K_CIK}, tau_s = 0.1")
print(f"rastgele ilklendirilmiş omurga k-NN (k=20): {knn_rast:.3f}")
VARYANT = {
    "merkezleme + keskinleştirme": (True, lambda u: 0.04 + 0.03 * min(1.0, u / 0.3)),
    "yalnız keskinleştirme":       (False, lambda u: 0.04 + 0.03 * min(1.0, u / 0.3)),
    "yalnız merkezleme":           (True, lambda u: 0.1),
}
SONUC3 = {}
for ad, (mz, fn) in VARYANT.items():
    t0 = time.time()
    ogr, ogrt, gec = dino_egit(mz, fn)
    a_t = knn(ozellik_cnn(ogrt.f, Xtr), ytr, ozellik_cnn(ogrt.f, Xte), yte)
    a_s = knn(ozellik_cnn(ogr.f, Xtr), ytr, ozellik_cnn(ogr.f, Xte), yte)
    SONUC3[ad] = (gec, ogrt)
    print(f"[{ad}] süre {time.time() - t0:.0f} s; k-NN öğretmen {a_t:.3f}, öğrenci {a_s:.3f}")
    for ep in [0, 4, 9, 19, EPOCH - 1]:
        hh, kl, bs, LL = gec[ep]
        print(f"   epoch {ep + 1:>2}: kayıp {LL:.3f}  h(P_t) {hh:.3f}  KL {kl:.3f}  max_k ort(P_t) {bs:.3f}")
print(f"ln K = {math.log(K_CIK):.3f}; düzgün dağılımda max_k ort(P_t) = 1/K = {1 / K_CIK:.4f}")

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for ad, (gec, _) in SONUC3.items():
    e = np.arange(1, EPOCH + 1)
    ax[0].plot(e, [g[0] for g in gec], label=ad)
    ax[1].plot(e, [g[1] for g in gec], label=ad)
    ax[2].plot(e, [g[2] for g in gec], label=ad)
ax[0].axhline(math.log(K_CIK), ls="--", c="gray", lw=0.8)
ax[0].text(22, math.log(K_CIK) + 0.12, "ln K", color="gray", fontsize=8)
ax[0].set_title("öğretmen entropisi h(P_t)")
ax[1].set_title("KL(P_t || P_s)")
ax[2].set_title("en baskın boyutun payı max_k ort(P_t)")
ax[2].set_yscale("log")
for a in ax:
    a.set_xlabel("epoch")
ax[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0013_cokus.png", dpi=110)
plt.close(fig)
TOY_OGRT = SONUC3["merkezleme + keskinleştirme"][1]
del SONUC3
torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
baslik("4. DINO dikkat haritaları: CLS sorgusu, son katman")
MODELLER = {
    "denetimli ViT-S/16": "vit_small_patch16_224.augreg_in21k_ft_in1k",
    "DINO ViT-S/16": "vit_small_patch16_224.dino",
    "DINOv2 ViT-S/14": "vit_small_patch14_dinov2.lvd142m",
    "DINOv2 ViT-S/14 reg4": "vit_small_patch14_reg4_dinov2.lvd142m",
    "DINOv3 ViT-S/16": "vit_small_patch16_dinov3.lvd1689m",
}


def model_yukle(ad):
    m = timm.create_model(MODELLER[ad], pretrained=True, num_classes=0, dynamic_img_size=True).to(dev).eval()
    m.requires_grad_(False)
    ort = torch.tensor(m.pretrained_cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(m.pretrained_cfg["std"], device=dev).view(1, 3, 1, 1)
    return m, ort, std


def goruntu(ad, boy):
    im = cv2.cvtColor(cv2.imread(str(GORUNTU / ad)), cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (boy, boy), interpolation=cv2.INTER_AREA)
    return im, torch.tensor(im).permute(2, 0, 1).float().div(255).unsqueeze(0).to(dev)


def kutle_maskesi(a, oran=0.6):
    """Dikkat kütlesinin en az %60'ını tutan en küçük yama kümesi (DINO Şekil 4)."""
    s, i = a.sort(descending=True)
    tut = (s.cumsum(0) - s) < oran                        # bu yama eklenmeden önce kütle < oran
    m = torch.zeros_like(a, dtype=torch.bool)
    m[i[tut]] = True
    return m


RESIMLER = ["fruits.jpg", "messi5.jpg", "baboon.jpg", "building.jpg"]
DIKKAT = {}
for ad in ["DINO ViT-S/16", "denetimli ViT-S/16"]:
    m, ort, std = model_yukle(ad)
    son = m.blocks[-1].attn
    son.fused_attn = False
    kayit = {}
    kanca = son.attn_drop.register_forward_hook(lambda mod, i, o: kayit.__setitem__("A", o))
    for r in RESIMLER:
        im, x = goruntu(r, 448)
        with torch.no_grad():
            m.forward_features((x - ort) / std)
        A = kayit["A"][0, :, 0, 1:].float()               # (6 baş, 784): CLS satırı, yalnız yamalar
        A = A / A.sum(-1, keepdim=True)                   # CLS'nin kendine giden payı atıldı
        maskeler = [kutle_maskesi(A[hd]) for hd in range(A.shape[0])]
        alan = np.mean([mk.float().mean().item() for mk in maskeler])
        ent = (torch.special.entr(A).sum(-1) / math.log(A.shape[1])).mean().item()
        kutle = np.mean([A[hd][maskeler[hd]].sum().item() for hd in range(A.shape[0])])
        DIKKAT[(ad, r)] = (im, A.view(-1, 28, 28).cpu().numpy())
        print(f"{ad:<19} {r:<13} %60 kütle maskesi: alan payı (baş ort.) {alan:.3f}, tutulan kütle {kutle:.3f}; "
              f"normalize entropi {ent:.3f}")
    kanca.remove()
    del m
fig, ax = plt.subplots(4, 7, figsize=(14, 8.4))
for r_i, (r, ad) in enumerate([(r, a) for r in ["fruits.jpg", "messi5.jpg"] for a in ["DINO ViT-S/16", "denetimli ViT-S/16"]]):
    im, A = DIKKAT[(ad, r)]
    ax[r_i, 0].imshow(im)
    ax[r_i, 0].set_ylabel(ad, fontsize=9)
    for hd in range(6):
        ax[r_i, hd + 1].imshow(A[hd], cmap="inferno")
        if r_i == 0:
            ax[r_i, hd + 1].set_title(f"baş {hd + 1}", fontsize=9)
    for a in ax[r_i]:
        a.set_xticks([])
        a.set_yticks([])
fig.suptitle("Son katman, CLS sorgusunun yamalara dikkati (448x448, 28x28 yama)", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0013_dino_dikkat.png", dpi=100)
plt.close(fig)

# ---------------------------------------------------------------------------
baslik("5. Dondurulmuş yama öznitelikleri: benzerlik, PCA, CLS-yama kosinüsü, Gram")


@torch.no_grad()
def ozellik_vit(m, ort, std, x):
    o = m.forward_features((x - ort) / std).float()
    return o[:, 0], o[:, m.num_prefix_tokens:]           # CLS, yamalar (kayıtlar atıldı)


def komsu_fazlasi(Y, g):
    """4-komşu kosinüs ortalaması - bütün çiftlerin kosinüs ortalaması (yerellik)."""
    Yn = F.normalize(Y, dim=-1).view(g, g, -1)
    kom = torch.cat([(Yn[1:] * Yn[:-1]).sum(-1).flatten(), (Yn[:, 1:] * Yn[:, :-1]).sum(-1).flatten()]).mean()
    Yf = Yn.view(g * g, -1)
    hep = (Yf @ Yf.T).mean()
    return kom.item(), hep.item()


# timm DINOv2 yeniden paketlemesi ile resmî Hugging Face facebook/dinov2-small aynı ağırlık mı? (konum gömmesi yerel ızgarada)
from transformers import AutoModel
m_tm, ort_tm, std_tm = model_yukle("DINOv2 ViT-S/14")
m_hf = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval()
for boy_hf in [518, 224]:                                 # 518 = eğitim ızgarası (37x37); 224 = ara değerleme gerekir
    _, x_hf = goruntu("fruits.jpg", boy_hf)
    with torch.no_grad():
        a_tm = m_tm.forward_features((x_hf - ort_tm) / std_tm).float()
        a_hf = m_hf(pixel_values=(x_hf - ort_tm) / std_tm).last_hidden_state.float()
    cos_hf = F.cosine_similarity(a_tm[0, 1:], a_hf[0, 1:], dim=-1)
    print(f"timm ve HF facebook/dinov2-small, girdi {boy_hf}x{boy_hf}: en büyük mutlak fark {(a_tm - a_hf).abs().max().item():.2e}; "
          f"yama başına en küçük kosinüs {cos_hf.min().item():.4f}")
del m_tm, m_hf
torch.cuda.empty_cache()

REF = {"fruits.jpg": [(0.62, 0.35), (0.78, 0.82)], "messi5.jpg": [(0.44, 0.45), (0.91, 0.66)]}
BENZ, PCA_SON = {}, {}
for ad in MODELLER:
    m, ort, std = model_yukle(ad)
    yama = m.patch_embed.patch_size[0]
    boy = 32 * yama                                       # her modelde 32x32 yama ızgarası
    satir = []
    kayit_n = {}
    kanca_n = m.blocks[-1].register_forward_hook(lambda mod, i, o: kayit_n.__setitem__("o", o))  # son LayerNorm öncesi
    for r in RESIMLER:
        im, x = goruntu(r, boy)
        cls, Y = ozellik_vit(m, ort, std, x)
        Y = Y[0]
        cos_cls = F.cosine_similarity(cls, Y, dim=-1).mean().item()
        kom, hep = komsu_fazlasi(Y, 32)
        nr = kayit_n["o"][0, m.num_prefix_tokens:].float().norm(dim=-1)   # son LayerNorm öncesi yama normları (Darcet ve ark.)
        satir.append((cos_cls, kom, hep, (nr.max() / nr.median()).item(), (nr > 2 * nr.median()).sum().item()))
        if r in REF:
            Yn = F.normalize(Y, dim=-1)
            for (py, px) in REF[r]:
                k = int(py * 32) * 32 + int(px * 32)
                BENZ[(ad, r, (py, px))] = (im, (Yn @ Yn[k]).view(32, 32).cpu().numpy())
        # PCA (DINOv2 Şekil 1 ve 9): 1. bileşen ön plan, kalanlarda 3 bileşen -> RGB
        Yc = Y - Y.mean(0)
        _, _, Vt = torch.linalg.svd(Yc, full_matrices=False)
        p1 = (Yc @ Vt[0]).view(32, 32)
        kenar = torch.cat([p1[0], p1[-1], p1[:, 0], p1[:, -1]])
        if (kenar > 0).float().mean() > 0.5:              # işaret belirsiz: kenarın çoğu arka plan sayılır
            p1 = -p1
        on = (p1 > 0).flatten()
        Yo = Y[on] - Y[on].mean(0)
        _, _, V2 = torch.linalg.svd(Yo, full_matrices=False)
        rgb = torch.zeros(32 * 32, 3, device=dev)
        P3 = Yo @ V2[:3].T
        P3 = (P3 - P3.min(0).values) / (P3.max(0).values - P3.min(0).values)
        rgb[on] = P3
        PCA_SON[(ad, r)] = (im, rgb.view(32, 32, 3).cpu().numpy(), on.float().mean().item())
    cc = np.mean([s[0] for s in satir])
    kf_ = np.mean([s[1] - s[2] for s in satir])
    kanca_n.remove()
    nr_oran = np.mean([s_[3] for s_ in satir])
    nr_say = [int(s_[4]) for s_ in satir]
    on_pay = " ".join(f"{PCA_SON[(ad, r)][2]:.2f}" for r in RESIMLER)
    print(f"{ad:<21} girdi {boy}x{boy}: ort. cos(CLS, yama) {cc:.3f}; komşu fazlası {kf_:.3f}; "
          f"ön plan payı (4 görüntü) {on_pay}")
    print(f"{'':<21} yama normu: en büyük / medyan (4 görüntü ort.) {nr_oran:.2f}; medyanın 2 katını aşan yama sayısı {nr_say}")
    if ad in ["DINOv2 ViT-S/14 reg4", "DINOv3 ViT-S/16"]:
        # DINOv3 §4.3: Gram öğretmeni 2x çözünürlükte çalışır, öznitelik haritası 2x küçültülür (bikübik)
        for r in ["fruits.jpg", "messi5.jpg"]:
            _, x1 = goruntu(r, boy)
            _, x2 = goruntu(r, 2 * boy)
            _, Y1 = ozellik_vit(m, ort, std, x1)
            _, Y2 = ozellik_vit(m, ort, std, x2)
            Y2k = F.interpolate(Y2[0].T.reshape(1, -1, 64, 64), size=(32, 32), mode="bicubic",
                                align_corners=False)[0].reshape(Y2.shape[-1], -1).T
            Lg = gram_kaybi(Y1[0], Y2k).item() / (32 * 32) ** 2
            kom1, hep1 = komsu_fazlasi(Y1[0], 32)
            kom2, hep2 = komsu_fazlasi(Y2k, 32)
            print(f"   {r:<12} Gram: L_Gram / P^2 (normal ile 2x+küçültme) {Lg:.4f}; komşu fazlası "
                  f"normal {kom1 - hep1:.3f}, 2x+küçültme {kom2 - hep2:.3f}")
            if r == "fruits.jpg" and ad == "DINOv3 ViT-S/16":
                Yn = F.normalize(Y2k, dim=-1)
                k = int(0.62 * 32) * 32 + int(0.35 * 32)
                BENZ[("DINOv3 2x+küçültme", r, (0.62, 0.35))] = (None, (Yn @ Yn[k]).view(32, 32).cpu().numpy())
    del m
    torch.cuda.empty_cache()

sutun = list(MODELLER) + ["DINOv3 2x+küçültme"]
satirlar = [("fruits.jpg", (0.62, 0.35)), ("fruits.jpg", (0.78, 0.82)), ("messi5.jpg", (0.44, 0.45)),
            ("messi5.jpg", (0.91, 0.66))]
fig, ax = plt.subplots(4, 7, figsize=(15, 8.8))
for ri, (r, (py, px)) in enumerate(satirlar):
    im = BENZ[("DINO ViT-S/16", r, (py, px))][0]
    ax[ri, 0].imshow(im)
    ax[ri, 0].plot(px * im.shape[1], py * im.shape[0], "c+", ms=14, mew=2.5)
    for ci, ad in enumerate(sutun):
        anahtar = (ad, r, (py, px))
        if anahtar in BENZ:
            ax[ri, ci + 1].imshow(BENZ[anahtar][1], cmap="viridis", vmin=-0.2, vmax=1)
            ax[ri, ci + 1].plot(px * 32 - 0.5, py * 32 - 0.5, "r+", ms=10, mew=2)
        else:
            ax[ri, ci + 1].axis("off")
        if ri == 0:
            ax[ri, ci + 1].set_title(ad, fontsize=8)
    for a in ax[ri]:
        a.set_xticks([])
        a.set_yticks([])
fig.suptitle("Referans yamanın (+) bütün yamalarla kosinüs benzerliği, 32x32 ızgara", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0013_benzerlik.png", dpi=95)
plt.close(fig)

pca_mod = ["DINO ViT-S/16", "DINOv2 ViT-S/14 reg4", "DINOv3 ViT-S/16", "denetimli ViT-S/16"]
fig, ax = plt.subplots(5, 4, figsize=(10, 12.5))
for ci, r in enumerate(RESIMLER):
    ax[0, ci].imshow(PCA_SON[(pca_mod[0], r)][0])
    ax[0, ci].set_title(r, fontsize=9)
    for ri, ad in enumerate(pca_mod, 1):
        ax[ri, ci].imshow(PCA_SON[(ad, r)][1], interpolation="nearest")
        if ci == 0:
            ax[ri, ci].set_ylabel(ad, fontsize=9)
for a in ax.flat:
    a.set_xticks([])
    a.set_yticks([])
fig.suptitle("PCA renklendirme: 1. bileşen > 0 ön plan; ön planda 3 bileşen -> RGB", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0013_pca.png", dpi=90)
plt.close(fig)

# ---------------------------------------------------------------------------
baslik("6. Doğrusal yoklama: CIFAR-10 sınıflandırma ve mozaik bölütleme")
g_np = np.random.default_rng(1)
i_y_egt = g_np.choice(50000, 5000, replace=False)
i_y_tst = g_np.choice(10000, 2000, replace=False)
Ytr_img = torch.tensor(egitim.data[i_y_egt]).permute(0, 3, 1, 2)
Yte_img = torch.tensor(test.data[i_y_tst]).permute(0, 3, 1, 2)
y_y_tr = torch.tensor(np.array(egitim.targets)[i_y_egt]).to(dev)
y_y_te = torch.tensor(np.array(test.targets)[i_y_tst]).to(dev)
# mozaik: 4 CIFAR görüntüsü 2x2, her biri 112x112 -> 224x224; yama etiketi = çeyreğin sınıfı
N_MOZ_EGT, N_MOZ_TST = 2000, 500
i_m_egt = g_np.choice(50000, 4 * N_MOZ_EGT, replace=False)
i_m_tst = g_np.choice(10000, 4 * N_MOZ_TST, replace=False)


def mozaik(veri, hedef, idx):
    x = torch.tensor(veri[idx]).permute(0, 3, 1, 2).view(-1, 4, 3, 32, 32)
    y = torch.tensor(np.array(hedef)[idx]).view(-1, 4)
    return x, y


Mtr_img, Mtr_y = mozaik(egitim.data, egitim.targets, i_m_egt)
Mte_img, Mte_y = mozaik(test.data, test.targets, i_m_tst)


def buyut(x8, boy):                                       # uint8 (n,3,32,32) -> [0,1] (n,3,boy,boy)
    return F.interpolate(x8.to(dev).float().div(255), size=(boy, boy), mode="bicubic",
                         align_corners=False).clamp(0, 1)


@torch.no_grad()
def cls_ozellik(m, ort, std, X8, n=250):
    a, b = [], []
    for i in range(0, len(X8), n):
        cls, Y = ozellik_vit(m, ort, std, buyut(X8[i:i + n], 224))
        a.append(cls)
        b.append(torch.cat([cls, Y.mean(1)], 1))
    return torch.cat(a), torch.cat(b)


@torch.no_grad()
def mozaik_ozellik(m, ort, std, M8, n=100):
    out = []
    for i in range(0, len(M8), n):
        q = M8[i:i + n]
        k = q.shape[0]
        parca = buyut(q.reshape(-1, 3, 32, 32), 112).view(k, 4, 3, 112, 112)
        ust = torch.cat([parca[:, 0], parca[:, 1]], dim=3)
        alt = torch.cat([parca[:, 2], parca[:, 3]], dim=3)
        _, Y = ozellik_vit(m, ort, std, torch.cat([ust, alt], dim=2))
        out.append(Y.half())
    return torch.cat(out)                                 # (n, g*g, D)


def mozaik_etiket(y4, g):
    h = g // 2
    ust = torch.cat([y4[:, 0, None, None].expand(-1, h, h), y4[:, 1, None, None].expand(-1, h, h)], 2)
    alt = torch.cat([y4[:, 2, None, None].expand(-1, h, h), y4[:, 3, None, None].expand(-1, h, h)], 2)
    return torch.cat([ust, alt], 1).reshape(len(y4), g * g).to(dev)


def dogrusal_yoklama(Xa, ya, Xb, yb, adim=500, lr=1e-2, wd=1e-3, batch=None, epoch=None):
    tohum(0)
    mu, sd = Xa.float().mean(0), Xa.float().std(0) + 1e-6
    lin = nn.Linear(Xa.shape[1], 10).to(dev)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    if batch is None:
        Xn = (Xa.float() - mu) / sd
        for _ in range(adim):
            L = F.cross_entropy(lin(Xn), ya)
            opt.zero_grad()
            L.backward()
            opt.step()
    else:
        for _ in range(epoch):
            perm = torch.randperm(len(Xa), device=dev)
            for i in range(0, len(Xa), batch):
                q = perm[i:i + batch]
                L = F.cross_entropy(lin((Xa[q].float() - mu) / sd), ya[q])
                opt.zero_grad()
                L.backward()
                opt.step()
    with torch.no_grad():
        tah = torch.cat([lin((Xb[i:i + 65536].float() - mu) / sd).argmax(1) for i in range(0, len(Xb), 65536)])
    return tah


def miou(tah, y):
    iou = []
    for c_ in range(10):
        a, b = tah == c_, y == c_
        iou.append((a & b).sum().item() / max((a | b).sum().item(), 1))
    return float(np.mean(iou))


TABLO = []
f_toy_tr = ozellik_cnn(TOY_OGRT.f, Ytr_img.to(dev).float().div(255))
f_toy_te = ozellik_cnn(TOY_OGRT.f, Yte_img.to(dev).float().div(255))
tah = dogrusal_yoklama(f_toy_tr, y_y_tr, f_toy_te, y_y_te)
TABLO.append(("küçük DINO CNN (Bölüm 3)", (tah == y_y_te).float().mean().item(), float("nan"),
              knn(f_toy_tr, y_y_tr, f_toy_te, y_y_te), float("nan"), float("nan")))
for ad in MODELLER:
    t0 = time.time()
    m, ort, std = model_yukle(ad)
    ctr, btr = cls_ozellik(m, ort, std, Ytr_img)
    cte, bte = cls_ozellik(m, ort, std, Yte_img)
    a_cls = (dogrusal_yoklama(ctr, y_y_tr, cte, y_y_te) == y_y_te).float().mean().item()
    a_bir = (dogrusal_yoklama(btr, y_y_tr, bte, y_y_te) == y_y_te).float().mean().item()
    a_knn = knn(ctr, y_y_tr, cte, y_y_te)
    Ztr = mozaik_ozellik(m, ort, std, Mtr_img)
    Zte = mozaik_ozellik(m, ort, std, Mte_img)
    g = int(round(Ztr.shape[1] ** 0.5))
    Ltr, Lte = mozaik_etiket(Mtr_y, g), mozaik_etiket(Mte_y, g)
    tah = dogrusal_yoklama(Ztr.reshape(-1, Ztr.shape[-1]), Ltr.flatten(), Zte.reshape(-1, Zte.shape[-1]),
                           Lte.flatten(), batch=4096, epoch=5, lr=3e-3)
    TABLO.append((ad, a_cls, a_bir, a_knn, (tah == Lte.flatten()).float().mean().item(), miou(tah, Lte.flatten())))
    print(f"{ad:<21} yama ızgarası {g}x{g}; süre {time.time() - t0:.0f} s")
    del m, Ztr, Zte
    torch.cuda.empty_cache()
print(f"\n{'model':<26}{'CLS doğ.':>9}{'CLS+ort.':>9}{'k-NN':>7}{'mozaik yama doğ.':>18}{'mozaik mIoU':>13}")
for ad, a, b, k_, pa, mi in TABLO:
    print(f"{ad:<26}{a:>9.3f}{b:>9.3f}{k_:>7.3f}{pa:>18.3f}{mi:>13.3f}")
print("şans düzeyi: doğruluk 0.100")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
adlar = [t[0] for t in TABLO[1:]]
yy = np.arange(len(adlar))
ax[0].barh(yy - 0.2, [t[1] for t in TABLO[1:]], 0.4, label="CLS doğrusal")
ax[0].barh(yy + 0.2, [t[3] for t in TABLO[1:]], 0.4, label="CLS k-NN")
ax[0].set_title("CIFAR-10 (5000 eğitim, 2000 test), dondurulmuş")
ax[1].barh(yy, [t[5] for t in TABLO[1:]], 0.5, color="C2")
ax[1].set_title("mozaik bölütleme, yama başına doğrusal: mIoU")
for a in ax:
    a.set_yticks(yy)
    a.set_yticklabels(adlar, fontsize=8)
    a.set_xlim(0, 1)
    a.invert_yaxis()
ax[0].legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(CIKTI / "0013_yoklama.png", dpi=110)
plt.close(fig)

if dev.type == "cuda":
    print(f"\ntepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
print(f"toplam süre {time.time() - t_bas:.0f} s")
