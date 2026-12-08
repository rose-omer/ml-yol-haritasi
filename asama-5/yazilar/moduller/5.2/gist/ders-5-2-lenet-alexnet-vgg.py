"""Ders 0004 — LeNet, AlexNet ve VGG.

Bölümler:
  1. Elle örnek: top-k hata, yerel yanıt normalizasyonu (LRN), 3x3 yığını parametresi
  2. LeNet-5 sıfırdan: şekil ve parametre tablosu, torchinfo ile karşılaştırma;
     1998 özgün sürümünün parametre sayımı (seyrek C3 tablosu)
  3. AlexNet (iki GPU biçimi: gruplu evrişim + LRN) sıfırdan: şekil, parametre,
     224/227 girdi tutarsızlığı, torchvision AlexNet ile fark
  4. Alıcı alan: iki ve üç 3x3 = bir 5x5 ve bir 7x7 (girdi gradyanıyla ölçüm)
  5. VGG sıfırdan (yapılandırma listesinden): VGG-11/16 ve BN'li sürümler
     torchvision ile; VGG-16 katman tablosu, tam bağlı pay, GAP başlığı kazancı (PNG)
  6. CIFAR-10 küçük VGG-11: torchinfo tablosu; 10 bin örnekte BN'li ve BN'siz
     kısa eğitim, üç öğrenme oranı (GPU, AMP) (PNG)
  7. Derinlik bozulması: BN'li düz ağlar 20 / 32 / 56 katman, eğitim hatası (PNG)
GPU bölümü gpu_calistir.py sarmalayıcısıyla çalıştırılır. Tohum sabit.
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                          # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchinfo
import torchvision
from torchinfo import summary

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri"
torch.manual_seed(0)
np.set_printoptions(precision=4, suppress=True)
import sys
sys.stdout.reconfigure(encoding="utf-8")
print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, torchinfo {torchinfo.__version__}")


def cikis_boyu(H, k, s=1, p=0):
    """Ders 0001 formülü (genişletme 1): floor((H + 2p - k) / s) + 1."""
    return (H + 2 * p - k) // s + 1


def param_say(model):
    return sum(p.numel() for p in model.parameters())


def sekil_tablosu(model, x):
    """Her yaprak modülün çıkış şeklini ve parametre sayısını kancayla (hook) topla."""
    satirlar, kancalar = [], []
    for ad, m in model.named_modules():
        if len(list(m.children())) == 0:                  # yalnız yaprak modüller
            def kanca(mod, girdi, cikti, ad=ad):
                satirlar.append((ad, type(mod).__name__, tuple(cikti.shape),
                                 sum(p.numel() for p in mod.parameters())))
            kancalar.append(m.register_forward_hook(kanca))
    with torch.no_grad():
        model(x)
    for k in kancalar:
        k.remove()
    return satirlar


def torchinfo_tablosu(model, girdi_boyu):
    """torchinfo'nun yaprak katman satırları: (sınıf, çıkış şekli, parametre)."""
    s = summary(model, input_size=girdi_boyu, verbose=0, device="cpu")
    satir = [(l.class_name, tuple(l.output_size), l.num_params)
             for l in s.summary_list if l.is_leaf_layer]
    return satir, s


# ===================================================================== 1
print("\n=== 1. Elle örnek ===")
# 1a. top-k hata: 3 örnek, 5 sınıf
skor = torch.tensor([[2.0, 1.0, 0.5, 0.1, -1.0],
                     [0.3, 2.2, 1.9, 0.0, 0.4],
                     [1.5, 0.2, 0.1, 1.7, 1.6]])
y = torch.tensor([0, 2, 1])


def topk_hata(skor, y, k):
    """Gerçek etiket en yüksek k skor arasında DEĞİLSE hata: ortalama 1[y not in topk]."""
    enust = skor.topk(k, dim=1).indices                   # (N, k)
    dogru = (enust == y[:, None]).any(dim=1)
    return 1.0 - dogru.float().mean().item()


for k in (1, 2, 3, 4):
    print(f"top-{k} hata = {topk_hata(skor, y, k):.4f}")
sira = (skor > skor.gather(1, y[:, None])).sum(1) + 1    # gerçek sınıfın sırası (1 = en üst)
print("gerçek sınıfın sırası:", sira.tolist())

# 1b. LRN: bir piksel, 5 kanal. Makale formülü: b_i = a_i / (k + alpha * sum_j a_j^2)^beta
a = torch.tensor([1.0, 2.0, 3.0, 0.0, 2.0])


def lrn_makale(a, n, k, alpha, beta):
    """AlexNet §3.3: toplam i-n/2 ile i+n/2 arasındaki komşu kanallar üzerinde (n tek)."""
    N, b = a.shape[0], torch.empty_like(a)
    for i in range(N):
        j0, j1 = max(0, i - n // 2), min(N - 1, i + n // 2)
        b[i] = a[i] / (k + alpha * (a[j0:j1 + 1] ** 2).sum()) ** beta
    return b


b_el = lrn_makale(a, n=3, k=1.0, alpha=0.1, beta=1.0)
print("LRN elle (n=3, k=1, alpha=0.1, beta=1):", b_el.numpy())
# PyTorch LocalResponseNorm alpha'yı n'ye böler: alpha_torch = n * alpha_makale
lrn_t = nn.LocalResponseNorm(size=3, alpha=3 * 0.1, beta=1.0, k=1.0)
b_t = lrn_t(a.view(1, 5, 1, 1)).view(-1)
print(f"PyTorch LRN (alpha=n*0.1) en büyük fark = {(b_t - b_el).abs().max().item():.2e}  (eşik 1e-6)")
b_yanlis = nn.LocalResponseNorm(size=3, alpha=0.1, beta=1.0, k=1.0)(a.view(1, 5, 1, 1)).view(-1)
print(f"PyTorch LRN (alpha=0.1, n'ye bölünmüş) en büyük fark = {(b_yanlis - b_el).abs().max().item():.4f}")
# AlexNet değerleri, rastgele 96 kanal
ar = torch.randn(2, 96, 7, 7, dtype=torch.float64)
ref = torch.stack([torch.stack([torch.stack([
    lrn_makale(ar[n, :, i, j], 5, 2.0, 1e-4, 0.75) for j in range(7)], -1)
    for i in range(7)], -2) for n in range(2)])
alx = nn.LocalResponseNorm(5, alpha=5 * 1e-4, beta=0.75, k=2.0)(ar)
print(f"AlexNet LRN (n=5,k=2,alpha=1e-4,beta=0.75) PyTorch fark = {(alx - ref).abs().max().item():.2e}")

# 1c. C = 2 kanal için yığın parametreleri
C = 2
for ad, katmanlar in [("bir 5x5", [5]), ("iki 3x3", [3, 3]), ("bir 7x7", [7]), ("üç 3x3", [3, 3, 3])]:
    m = nn.Sequential(*[nn.Conv2d(C, C, k, padding=k // 2) for k in katmanlar])
    print(f"C=2, {ad}: {param_say(m)} parametre")

# ===================================================================== 2
print("\n=== 2. LeNet-5 ===")


class LeNet5(nn.Module):
    """LeNet-5'in bugünkü yaygın biçimi: 32x32 girdi, tanh, ortalama havuzlama,
    tam bağlı C3, C5 5x5 evrişim (çıkışı 1x1), F6 84, çıkış 10 (RBF yerine doğrusal)."""
    def __init__(self, sinif=10):
        super().__init__()
        self.c1 = nn.Conv2d(1, 6, 5)          # 32 -> 28
        self.s2 = nn.AvgPool2d(2)             # 28 -> 14
        self.c3 = nn.Conv2d(6, 16, 5)         # 14 -> 10
        self.s4 = nn.AvgPool2d(2)             # 10 -> 5
        self.c5 = nn.Conv2d(16, 120, 5)       # 5 -> 1
        self.f6 = nn.Linear(120, 84)
        self.cikis = nn.Linear(84, sinif)

    def forward(self, x):
        x = self.s2(torch.tanh(self.c1(x)))
        x = self.s4(torch.tanh(self.c3(x)))
        x = torch.tanh(self.c5(x)).flatten(1)  # (N, 120, 1, 1) -> (N, 120)
        x = torch.tanh(self.f6(x))
        return self.cikis(x)


lenet = LeNet5()
x = torch.randn(1, 1, 32, 32)
el = sekil_tablosu(lenet, x)
ti, s_lenet = torchinfo_tablosu(lenet, (1, 1, 32, 32))
print(f"{'katman':8s} {'tür':10s} {'çıkış (kanca)':18s} {'param':>7s} | torchinfo çıkış, param")
for (ad, tur, sek, p), (tur2, sek2, p2) in zip(el, ti):
    print(f"{ad:8s} {tur:10s} {str(sek):18s} {p:7d} | {sek2}, {p2}")
print("kanca ve torchinfo tabloları aynı:", [(t, s, p) for _, t, s, p in el] == ti)
print(f"toplam parametre: kendi {param_say(lenet)}, torchinfo {s_lenet.total_params}")
print(f"torchinfo çarpma-toplama (MAC, sapma dahil): {s_lenet.total_mult_adds}")
# Elle şekil zinciri
H = 32
for ad, k, s in [("C1", 5, 1), ("S2", 2, 2), ("C3", 5, 1), ("S4", 2, 2), ("C5", 5, 1)]:
    H2 = cikis_boyu(H, k, s)
    print(f"  {ad}: floor(({H} - {k})/{s}) + 1 = {H2}")
    H = H2

# Özgün 1998 LeNet-5: C3 seyrek bağlantı tablosu (LeCun ve ark. 1998, Tablo I)
tablo = [[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 0], [5, 0, 1],
         [0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 0], [4, 5, 0, 1], [5, 0, 1, 2],
         [0, 1, 3, 4], [1, 2, 4, 5], [0, 2, 3, 5],
         [0, 1, 2, 3, 4, 5]]
c3_ozgun = sum(len(t) * 25 + 1 for t in tablo)
ozgun = {"C1": 6 * 25 + 6, "S2": 6 * 2, "C3": c3_ozgun, "S4": 16 * 2,
         "C5": 120 * (16 * 25 + 1), "F6": 84 * (120 + 1), "RBF çıkış": 10 * 84}
for ad, p in ozgun.items():
    print(f"  özgün {ad:10s}: {p}")
print(f"özgün LeNet-5 toplam eğitilebilir parametre: {sum(ozgun.values())}")
print(f"fark (modern - özgün) = {param_say(lenet) - sum(ozgun.values())}"
      f"  = C3 {6 * 16 * 25 + 16 - c3_ozgun} - S2/S4 {12 + 32} + çıkış sapması 10")

# ===================================================================== 3
print("\n=== 3. AlexNet (iki GPU biçimi) ===")


class AlexNet2012(nn.Module):
    """Krizhevsky ve ark. 2012, Şekil 2. İki GPU'ya bölme groups=2 ile modellenir:
    conv2, conv4, conv5 yalnız aynı GPU'daki yarım kanalları görür; conv3 ve FC'ler iki yarıyı da görür."""
    def __init__(self, sinif=1000):
        super().__init__()
        lrn = lambda: nn.LocalResponseNorm(5, alpha=5 * 1e-4, beta=0.75, k=2.0)
        self.ozellik = nn.Sequential(
            nn.Conv2d(3, 96, 11, stride=4), nn.ReLU(), lrn(), nn.MaxPool2d(3, 2),
            nn.Conv2d(96, 256, 5, padding=2, groups=2), nn.ReLU(), lrn(), nn.MaxPool2d(3, 2),
            nn.Conv2d(256, 384, 3, padding=1), nn.ReLU(),
            nn.Conv2d(384, 384, 3, padding=1, groups=2), nn.ReLU(),
            nn.Conv2d(384, 256, 3, padding=1, groups=2), nn.ReLU(), nn.MaxPool2d(3, 2))
        self.sinifla = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(256 * 6 * 6, 4096), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(4096, 4096), nn.ReLU(),
            nn.Linear(4096, sinif))

    def forward(self, x):
        return self.sinifla(self.ozellik(x).flatten(1))


alex = AlexNet2012()
for ad, m in alex.named_modules():
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        print(f"  {ad:12s} {str(tuple(m.weight.shape)):22s} param {sum(p.numel() for p in m.parameters()):>10,d}")
print(f"AlexNet (2012, iki GPU) toplam parametre: {param_say(alex):,d}")
conv_p = sum(p.numel() for p in alex.ozellik.parameters())
print(f"  evrişim payı {conv_p:,d} ({100 * conv_p / param_say(alex):.1f}%), "
      f"tam bağlı payı {param_say(alex) - conv_p:,d} ({100 * (1 - conv_p / param_say(alex)):.1f}%)")
for H0 in (224, 227):
    H1 = cikis_boyu(H0, 11, 4)
    print(f"  girdi {H0}: conv1 çıkışı floor(({H0}-11)/4)+1 = {H1}"
          f"  (tam bölünme: {(H0 - 11) % 4 == 0})")
el = sekil_tablosu(alex.eval(), torch.randn(1, 3, 227, 227))
print("  227 girdide şekiller:", [s for _, t, s, _ in el if t in ("Conv2d", "MaxPool2d")])
_, s_alex = torchinfo_tablosu(alex, (1, 3, 227, 227))
print(f"  torchinfo: param {s_alex.total_params:,d}, MAC {s_alex.total_mult_adds / 1e6:.1f} M")
tv_alex = torchvision.models.alexnet(weights=None)
print(f"torchvision AlexNet (tek GPU, 64-192-384-256-256 kanal, LRN yok): {param_say(tv_alex):,d}")
# Gruplu evrişim = iki yarının ayrı evrişimi (iki GPU)
g = alex.ozellik[4]
xg = torch.randn(1, 96, 27, 27)
y_grup = g(xg)
y_iki = torch.cat([F.conv2d(xg[:, :48], g.weight[:128], g.bias[:128], padding=2),
                   F.conv2d(xg[:, 48:], g.weight[128:], g.bias[128:], padding=2)], 1)
print(f"  conv2 groups=2 ile iki ayrı GPU yarısı farkı: {(y_grup - y_iki).abs().max().item():.2e}")
print(f"  conv2 tam bağlı olsaydı: {256 * 96 * 25 + 256:,d} parametre (gruplu: {param_say(g):,d})")

# ===================================================================== 4
print("\n=== 4. Alıcı alan: 3x3 yığını ===")


def alici_alan_olc(katmanlar, H=21):
    """Çıkışın orta pikselinin girdi gradyanı sıfırdan farklı olan bölgenin boyu."""
    torch.manual_seed(0)
    m = nn.Sequential(*[nn.Conv2d(1, 1, k, padding=k // 2, bias=False) for k in katmanlar]).double()
    for c in m:
        nn.init.constant_(c.weight, 1.0)              # pozitif ağırlık: sıfırlanma olmaz
    x = torch.zeros(1, 1, H, H, dtype=torch.float64, requires_grad=True)
    m(x)[0, 0, H // 2, H // 2].backward()
    nz = (x.grad[0, 0] != 0)
    return int(nz.any(1).sum()), int(nz.any(0).sum())


def alici_alan_formul(katmanlar):
    r = 1
    for k in katmanlar:                               # adım 1: r_l = r_{l-1} + (k_l - 1)
        r += k - 1
    return r


for katmanlar in ([3], [3, 3], [5], [3, 3, 3], [7]):
    print(f"  {katmanlar}: ölçülen {alici_alan_olc(katmanlar)}, formül {alici_alan_formul(katmanlar)}")
# İki doğrusal 3x3 (ReLU yok, sapma yok) = tek 5x5; birleşik çekirdek w[t] = sum_{u+v=t} w2[v] w1[u]
torch.manual_seed(0)
Ci, Cm, Co = 3, 4, 2
w1 = torch.randn(Cm, Ci, 3, 3, dtype=torch.float64)
w2 = torch.randn(Co, Cm, 3, 3, dtype=torch.float64)
w5 = torch.zeros(Co, Ci, 5, 5, dtype=torch.float64)
for u1 in range(3):
    for v1 in range(3):
        for u2 in range(3):
            for v2 in range(3):
                w5[:, :, u1 + u2, v1 + v2] += w2[:, :, u2, v2] @ w1[:, :, u1, v1]   # (Co,Cm)@(Cm,Ci)
xk = torch.randn(1, Ci, 12, 12, dtype=torch.float64)
iki = F.conv2d(F.conv2d(xk, w1), w2)                   # dolgusuz: 12 -> 10 -> 8
tek = F.conv2d(xk, w5)                                 # dolgusuz: 12 -> 8
print(f"  iki doğrusal 3x3 = tek 5x5 (dolgusuz) en büyük fark: {(iki - tek).abs().max().item():.2e}")
iki_p = F.conv2d(F.conv2d(xk, w1, padding=1), w2, padding=1)
tek_p = F.conv2d(xk, w5, padding=2)
fark = (iki_p - tek_p).abs()[0].amax(0)
print(f"  dolgu 1+1 ile 2: iç 10x10 fark {fark[1:-1, 1:-1].max().item():.2e}, kenar halkası fark {fark.max().item():.3f}")
for C in (64, 256, 512):
    print(f"  C={C}: iki 3x3 {2 * 9 * C * C:,d} / bir 5x5 {25 * C * C:,d} = {18 / 25:.2f};"
          f" üç 3x3 {27 * C * C:,d} / bir 7x7 {49 * C * C:,d} = {27 / 49:.4f}")

# ===================================================================== 5
print("\n=== 5. VGG ===")
YAPI = {
    "vgg11": [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "vgg13": [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "vgg16": [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"],
    "vgg19": [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M",
              512, 512, 512, 512, "M", 512, 512, 512, 512, "M"],
}


def vgg_govde(yapi, bn=False, c_in=3):
    """Yapılandırma listesinden VGG gövdesi: sayı = 3x3 evrişim (dolgu 1), "M" = 2x2 en büyük havuzlama."""
    katman = []
    for v in yapi:
        if v == "M":
            katman.append(nn.MaxPool2d(2, 2))
        else:
            katman.append(nn.Conv2d(c_in, v, 3, padding=1))
            if bn:
                katman.append(nn.BatchNorm2d(v))
            katman.append(nn.ReLU(inplace=True))
            c_in = v
    return nn.Sequential(*katman)


class VGG(nn.Module):
    """ImageNet VGG: gövde + 7x7 uyarlamalı havuzlama + 25088-4096-4096-1000 başlık.
    gap=True: başlık küresel ortalama havuzlama + tek doğrusal katman (512 -> sınıf)."""
    def __init__(self, yapi, bn=False, sinif=1000, gap=False):
        super().__init__()
        self.features = vgg_govde(yapi, bn)
        if gap:
            self.avgpool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Sequential(nn.Linear(512, sinif))
        else:
            self.avgpool = nn.AdaptiveAvgPool2d(7)
            self.classifier = nn.Sequential(
                nn.Linear(512 * 7 * 7, 4096), nn.ReLU(True), nn.Dropout(0.5),
                nn.Linear(4096, 4096), nn.ReLU(True), nn.Dropout(0.5),
                nn.Linear(4096, sinif))

    def forward(self, x):
        return self.classifier(self.avgpool(self.features(x)).flatten(1))


for ad in ("vgg11", "vgg13", "vgg16", "vgg19"):
    for bn in (False, True):
        biz = VGG(YAPI[ad], bn)
        tv = getattr(torchvision.models, ad + ("_bn" if bn else ""))(weights=None)
        ayni_sekil = [tuple(p.shape) for p in biz.parameters()] == [tuple(p.shape) for p in tv.parameters()]
        print(f"  {ad + ('_bn' if bn else ''):9s} kendi {param_say(biz):>12,d}  torchvision {param_say(tv):>12,d}"
              f"  eşit {param_say(biz) == param_say(tv)}  tensör şekilleri aynı {ayni_sekil}")

v16 = VGG(YAPI["vgg16"])
print("VGG-16 katman katman (224x224 girdi):")
H, satirlar = 224, []
for ad, m in v16.features.named_children():
    if isinstance(m, nn.Conv2d):
        p = sum(q.numel() for q in m.parameters())
        satirlar.append((f"conv {m.in_channels}->{m.out_channels}", H, p))
        print(f"  {ad:3s} conv3x3 {m.in_channels:3d}->{m.out_channels:3d}  {H:3d}x{H:<3d}"
              f"  9*{m.in_channels}*{m.out_channels}+{m.out_channels} = {p:>10,d}")
    elif isinstance(m, nn.MaxPool2d):
        H //= 2
for i, m in enumerate([l for l in v16.classifier if isinstance(l, nn.Linear)]):
    p = sum(q.numel() for q in m.parameters())
    satirlar.append((f"fc{6 + i}", 1, p))
    print(f"  fc{6 + i} {m.in_features}->{m.out_features}  {m.in_features}*{m.out_features}+{m.out_features} = {p:>12,d}")
conv16 = sum(q.numel() for q in v16.features.parameters())
fc16 = sum(q.numel() for q in v16.classifier.parameters())
print(f"VGG-16 evrişim {conv16:,d}, tam bağlı {fc16:,d}, toplam {conv16 + fc16:,d}")
print(f"  tam bağlı payı = {100 * fc16 / (conv16 + fc16):.2f}%; yalnız fc6 payı = "
      f"{100 * satirlar[13][2] / (conv16 + fc16):.2f}%")
_, s16 = torchinfo_tablosu(v16, (1, 3, 224, 224))
print(f"  torchinfo VGG-16: param {s16.total_params:,d}, MAC {s16.total_mult_adds / 1e9:.2f} G")
fc_mac = sum(l.macs for l in s16.summary_list if l.class_name == "Linear")
print(f"  tam bağlı MAC payı: {100 * fc_mac / s16.total_mult_adds:.2f}%")
v16gap = VGG(YAPI["vgg16"], gap=True)
print(f"VGG-16 + GAP başlığı: {param_say(v16gap):,d} parametre; "
      f"kazanç {param_say(v16) - param_say(v16gap):,d} ({100 * (1 - param_say(v16gap) / param_say(v16)):.2f}% azalma)")
for H0 in (224, 320):                                 # GAP başlığı her girdi boyunu kabul eder
    with torch.no_grad():
        print(f"  GAP başlıklı VGG-16, girdi {H0}: çıkış {tuple(v16gap(torch.randn(1, 3, H0, H0)).shape)}")

# Şekil: VGG-16 katman başına parametre (log ölçek)
fig, ax = plt.subplots(figsize=(8, 3.6))
renk = ["#1f5fbf" if s[0].startswith("conv") else "#c2571a" for s in satirlar]
ax.bar(range(len(satirlar)), [s[2] for s in satirlar], color=renk)
ax.set_yscale("log")
ax.set_xticks(range(len(satirlar)))
ax.set_xticklabels([f"c{i + 1}" for i in range(13)] + ["fc6", "fc7", "fc8"], fontsize=8)
ax.set_ylabel("parametre (log)")
ax.set_title("VGG-16: katman başına parametre (mavi evrişim, turuncu tam bağlı)")
for i, s in enumerate(satirlar):
    if s[0].startswith("fc"):
        ax.text(i, s[2] * 1.15, f"{s[2] / 1e6:.1f}M", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0004_vgg16_parametre.png", dpi=130)
plt.close(fig)

# ===================================================================== 6
print("\n=== 6. CIFAR-10: küçük VGG-11, BN'li ve BN'siz ===")
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


class VGGCifar(nn.Module):
    """VGG-11 gövdesi 32x32 girdide: 5 havuzlama -> 1x1x512; başlık tek doğrusal katman."""
    def __init__(self, bn, sinif=10):
        super().__init__()
        self.features = vgg_govde(YAPI["vgg11"], bn)
        self.classifier = nn.Linear(512, sinif)
        for m in self.modules():                       # torchvision VGG ilklendirmesi
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


vc = VGGCifar(bn=False)
el = sekil_tablosu(vc, torch.randn(1, 3, 32, 32))
ti, s_vc = torchinfo_tablosu(vc, (1, 3, 32, 32))
print(f"{'katman':14s} {'tür':10s} {'çıkış':16s} {'param':>9s}")
for ad, tur, sek, p in el:
    if tur != "ReLU":
        print(f"{ad:14s} {tur:10s} {str(sek):16s} {p:9,d}")
print("kanca ve torchinfo tabloları aynı:", [(t, s, p) for _, t, s, p in el] == ti)
print(f"VGG-11 (CIFAR) parametre: BN'siz {param_say(vc):,d}, BN'li {param_say(VGGCifar(True)):,d},"
      f" torchinfo {s_vc.total_params:,d}; MAC {s_vc.total_mult_adds / 1e6:.1f} M")

egitim = torchvision.datasets.CIFAR10(root=str(VERI), train=True, download=True)
test = torchvision.datasets.CIFAR10(root=str(VERI), train=False, download=True)
g = torch.Generator().manual_seed(0)
idx = torch.randperm(len(egitim), generator=g)[:10000]   # sabit 10 bin örnek
ort = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def tensore(veri, secim=None):
    x = torch.from_numpy(veri.data).permute(0, 3, 1, 2).float() / 255
    yy = torch.tensor(veri.targets)
    if secim is not None:
        x, yy = x[secim], yy[secim]
    return ((x - ort) / std).to(dev), yy.to(dev)


Xtr, Ytr = tensore(egitim, idx)
Xte, Yte = tensore(test)
print(f"eğitim alt kümesi {tuple(Xtr.shape)}, test {tuple(Xte.shape)}; "
      f"sınıf sayıları {torch.bincount(Ytr).tolist()}")


def artir(x, gen):
    """GPU'da veri artırma: 4 piksel dolgu + rastgele 32x32 kırpma, yarı olasılıkla yatay çevirme."""
    N = x.shape[0]
    xp = F.pad(x, (4, 4, 4, 4))
    dx = torch.randint(0, 9, (N,), device=dev, generator=gen)
    dy = torch.randint(0, 9, (N,), device=dev, generator=gen)
    ar = torch.arange(32, device=dev)
    sat = (dy[:, None] + ar)[:, :, None]               # (N, 32, 1) satır indisleri
    sut = (dx[:, None] + ar)[:, None, :]               # (N, 1, 32) sütun indisleri
    n = torch.arange(N, device=dev)[:, None, None]
    out = xp[n, :, sat, sut].permute(0, 3, 1, 2)       # gelişmiş indeksleme: (N, 32, 32, C) -> (N, C, 32, 32)
    cevir = torch.rand(N, device=dev, generator=gen) < 0.5
    out[cevir] = out[cevir].flip(3)
    return out


@torch.no_grad()
def degerlendir(model, X, Y, bs=1000):
    model.eval()
    kayip, h1, h5 = 0.0, 0, 0
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            z = model(X[i:i + bs])
        z = z.float()
        kayip += F.cross_entropy(z, Y[i:i + bs], reduction="sum").item()
        top5 = z.topk(5, 1).indices
        h1 += (top5[:, 0] != Y[i:i + bs]).sum().item()
        h5 += (~(top5 == Y[i:i + bs, None]).any(1)).sum().item()
    return kayip / len(X), h1 / len(X), h5 / len(X)


def egit(model, epoch=10, lr=0.05, bs=128, wd=5e-4, tohum=0):
    torch.manual_seed(tohum)
    gen = torch.Generator(device=dev).manual_seed(tohum)
    model = model.to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    adim = epoch * ((len(Xtr) + bs - 1) // bs)
    cizelge = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=adim,
                                                  pct_start=0.15, anneal_strategy="cos")
    olcek = torch.amp.GradScaler("cuda")
    gecmis = []
    t0 = time.time()
    for ep in range(epoch):
        model.train()
        sira = torch.randperm(len(Xtr), device=dev, generator=gen)
        top, say = 0.0, 0
        for i in range(0, len(Xtr), bs):
            j = sira[i:i + bs]
            xb, yb = artir(Xtr[j], gen), Ytr[j]
            with torch.autocast("cuda", dtype=torch.float16):
                kayip = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward()
            olcek.step(opt)
            olcek.update()
            cizelge.step()
            top += kayip.item() * len(j)
            say += len(j)
        tr = degerlendir(model, Xtr, Ytr)
        te = degerlendir(model, Xte, Yte)
        gecmis.append((top / say, tr[1], te[1], te[2]))
    torch.cuda.synchronize()
    return gecmis, time.time() - t0


torch.cuda.reset_peak_memory_stats()
sonuc = {}
for bn in (False, True):
    for lr in (0.01, 0.05, 0.2):
        torch.manual_seed(0)
        gecmis, sure = egit(VGGCifar(bn), lr=lr)
        sonuc[(bn, lr)] = gecmis
        print(f"BN={'var' if bn else 'yok'} lr={lr}: süre {sure:.1f} s")
        for ep, (k, e1, t1, t5) in enumerate(gecmis):
            if ep in (0, 1, 2, 4, 9):
                print(f"   epoch {ep + 1:2d}: eğitim kaybı {k:.4f}  eğitim top-1 hata {e1:.4f}"
                      f"  test top-1 hata {t1:.4f}  test top-5 hata {t5:.4f}")
print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB (eşik 6 GB)")
ilk = {k: v[0][0] for k, v in sonuc.items()}
print("1. epoch eğitim kaybı:", {f"BN={'var' if k[0] else 'yok'},lr={k[1]}": round(v, 4) for k, v in ilk.items()})
print(f"ln(10) = {np.log(10):.4f} (rastgele tahmin kaybı)")

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
renk_lr = {0.01: "#1f5fbf", 0.05: "#1a7f37", 0.2: "#c2571a"}          # renk: öğrenme oranı; çizgi: BN
for k, v in sonuc.items():
    et = f"BN {'var' if k[0] else 'yok'}, lr {k[1]}"
    ep = np.arange(1, len(v) + 1)
    axs[0].plot(ep, [a[0] for a in v], color=renk_lr[k[1]], marker="o", ms=3, label=et,
                ls="-" if k[0] else "--")
    axs[1].plot(ep, [a[2] for a in v], color=renk_lr[k[1]], marker="o", ms=3, label=et,
                ls="-" if k[0] else "--")
axs[0].set_title("eğitim kaybı (epoch ortalaması)")
axs[1].set_title("test top-1 hata")
for a in axs:
    a.set_xlabel("epoch")
    a.grid(alpha=.3)
axs[0].axhline(np.log(10), color="gray", lw=.8, ls=":")
axs[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0004_bn_egitim.png", dpi=130)
plt.close(fig)

# ===================================================================== 7
print("\n=== 7. Derinlik bozulması: BN'li düz ağlar ===")


class DuzAg(nn.Module):
    """He ve ark. 2016 CIFAR düz ağı: 3x3 kök (16), üç aşama x 2n evrişim (16, 32, 64),
    aşama başında adım 2, GAP, FC. Katman sayısı 6n + 2. Artık bağlantı YOK."""
    def __init__(self, n, sinif=10):
        super().__init__()
        katman, c_in = [nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(True)], 16
        for asama, c in enumerate((16, 32, 64)):
            for i in range(2 * n):
                s = 2 if (asama > 0 and i == 0) else 1
                katman += [nn.Conv2d(c_in, c, 3, stride=s, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True)]
                c_in = c
        self.govde = nn.Sequential(*katman)
        self.fc = nn.Linear(64, sinif)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.fc(self.govde(x).mean((2, 3)))


derin = {}
for n in (3, 5, 9):
    model = DuzAg(n)
    katman_say = sum(isinstance(m, (nn.Conv2d, nn.Linear)) for m in model.modules())
    gecmis, sure = egit(model, epoch=10, lr=0.05)
    derin[katman_say] = gecmis
    print(f"düz-{katman_say}: param {param_say(model):,d}, süre {sure:.1f} s, "
          f"son eğitim top-1 hata {gecmis[-1][1]:.4f}, son test top-1 hata {gecmis[-1][2]:.4f}")
    print("   eğitim hatası epoch'a göre:", [round(a[1], 3) for a in gecmis])
print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB (eşik 6 GB)")
fig, ax = plt.subplots(figsize=(6, 3.8))
for (M, v), r in zip(derin.items(), ("#1f5fbf", "#c2571a", "#1a7f37")):
    ax.plot(np.arange(1, len(v) + 1), [a[1] for a in v], color=r, marker="o", ms=3, label=f"düz-{M} eğitim")
    ax.plot(np.arange(1, len(v) + 1), [a[2] for a in v], color=r, ls="--", lw=1, label=f"düz-{M} test")
ax.set_xlabel("epoch")
ax.set_ylabel("top-1 hata")
ax.set_title("BN'li düz ağlar: derinlik arttıkça eğitim hatası")
ax.grid(alpha=.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0004_derinlik_bozulmasi.png", dpi=130)
plt.close(fig)
print("PNG: 0004_vgg16_parametre.png, 0004_bn_egitim.png, 0004_derinlik_bozulmasi.png")
