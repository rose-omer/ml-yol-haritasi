"""Ders 0007 — ConvNeXt: CNN'i yeniden tasarlamak.

Bölümler:
  1. Kanal ekseninde LayerNorm: elle örnek; channels_first, channels_last ve timm karşılaştırması
  2. ConvNeXt bloğu sıfırdan: parametre formülü 8C^2 + 58C ve layer scale etkisi
  3. ConvNeXt-T sıfırdan: parametre dökümü, timm/torchvision ile sayı ve çıktı karşılaştırması
  4. Yol haritası: ResNet-50'den ConvNeXt-T'ye her adımın GFLOP değeri (makale Tablo 10 ile)
  5. ConvNeXt V2 GRN: elle örnek, timm GlobalResponseNorm ile karşılaştırma, V2 parametre farkı
  6. Stokastik derinlik (drop path): beklenen değer ve timm oranları
  7. GPU: gecikme (batch 1, 224x224, medyan) ve tepe bellek; channels_last etkisi
GPU bölümü gpu_calistir.py ile çalışır. Tohum sabit. Toplam süre birkaç dakika.
"""
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                         # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from timm.layers.grn import GlobalResponseNorm
from torch.utils.flop_counter import FlopCounterMode

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False)


def say(model):
    """Modeldeki öğrenilen parametre sayısı."""
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# 1. Kanal ekseninde LayerNorm
# ---------------------------------------------------------------------------
class LayerNormKanalOnce(nn.Module):
    """channels_first (N, C, H, W) tensörde her (n, h, w) konumunu C kanal üzerinden normalleştirir."""
    def __init__(self, C, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(C))     # gamma
        self.bias = nn.Parameter(torch.zeros(C))      # beta
        self.eps = eps

    def forward(self, x):
        mu = x.mean(dim=1, keepdim=True)                        # (N,1,H,W): kanal ortalaması
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)         # yanlı varyans (1/C), LayerNorm gibi
        x = (x - mu) / torch.sqrt(var + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


def ln_channels_last(x, ln):
    """(N,C,H,W) -> (N,H,W,C), son eksende nn.LayerNorm(C), geri (N,C,H,W)."""
    return ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


print("=== 1. Kanal ekseninde LayerNorm ===")
x = torch.tensor([[1., 2.], [2., 4.], [3., 9.]]).reshape(1, 3, 1, 2)   # C=3, H=1, W=2
lnf = LayerNormKanalOnce(3)
lnl = nn.LayerNorm(3, eps=1e-6)
ln_timm = timm.layers.LayerNorm2d(3, eps=1e-6)
print("A pikseli (1,2,3) ve B pikseli (2,4,9)")
print("channels_first :", lnf(x)[0, :, 0, :].T.detach())
print("channels_last  :", ln_channels_last(x, lnl)[0, :, 0, :].T.detach())
print("timm LayerNorm2d:", ln_timm(x)[0, :, 0, :].T.detach())
gn = nn.GroupNorm(1, 3, eps=1e-6)                                       # C, H, W birlikte
print("GroupNorm(1, C) :", gn(x)[0, :, 0, :].T.detach(), "<- farklı: 6 sayının ortak ortalaması")

x = torch.randn(8, 96, 56, 56) * 3 + 1
lnf, lnl, ln_timm = LayerNormKanalOnce(96), nn.LayerNorm(96, eps=1e-6), timm.layers.LayerNorm2d(96)
with torch.no_grad():                                                   # aynı gamma ve beta
    g, b = torch.randn(96), torch.randn(96)
    for m in (lnf, lnl, ln_timm):
        m.weight.copy_(g)
        m.bias.copy_(b)
    y1, y2, y3 = lnf(x), ln_channels_last(x, lnl), ln_timm(x)
fark12 = (y1 - y2).abs().max().item()
fark13 = (y1 - y3).abs().max().item()
print(f"rastgele (8,96,56,56): max|first - last| = {fark12:.2e}, max|first - timm| = {fark13:.2e}"
      f"  eşik 1e-5 -> {'GEÇTİ' if max(fark12, fark13) < 1e-5 else 'KALDI'}")
mu_kanal = y2.permute(0, 2, 3, 1).sub(b).div(g).mean(-1).abs().max().item()
print(f"normalleştirilmiş değerin konum başına kanal ortalaması (en büyük |.|) = {mu_kanal:.2e}")
y4n = F.layer_norm(x, x.shape[1:])
print(f"(C,H,W) üzerinden LayerNorm ile fark (gamma=1, beta=0 karşılaştırma): "
      f"{(y4n - LayerNormKanalOnce(96)(x)).abs().max().item():.3f}  <- farklı işlem")


# ---------------------------------------------------------------------------
# 2. ConvNeXt bloğu
# ---------------------------------------------------------------------------
def drop_path(x, p, egitim):
    """Stokastik derinlik: örnek başına dalı p olasılıkla sıfırla, kalanı 1/(1-p) ile ölçekle."""
    if p == 0.0 or not egitim:
        return x
    q = 1.0 - p                                                         # tutma olasılığı
    maske = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(q)
    return x * maske / q


class Mlp(nn.Module):
    """1x1 evrişim ikilisi; channels_last tensörde Linear olarak yazılır."""
    def __init__(self, C, grn=False):
        super().__init__()
        self.fc1 = nn.Linear(C, 4 * C)                                  # genişlet: C -> 4C
        self.act = nn.GELU()                                            # blokta tek aktivasyon
        self.grn = GRN(4 * C) if grn else None                          # V2: GRN, GELU'dan sonra
        self.fc2 = nn.Linear(4 * C, C)                                  # daralt: 4C -> C

    def forward(self, x):
        x = self.act(self.fc1(x))
        if self.grn is not None:
            x = self.grn(x)
        return self.fc2(x)


class ConvNeXtBlok(nn.Module):
    """dw7x7 -> LN -> 1x1 (4C) -> GELU -> 1x1 (C) -> layer scale -> drop path -> + girdi."""
    def __init__(self, C, ls_init=1e-6, dp=0.0, grn=False):
        super().__init__()
        self.conv_dw = nn.Conv2d(C, C, kernel_size=7, padding=3, groups=C)   # derinlik ayrık 7x7
        self.norm = nn.LayerNorm(C, eps=1e-6)                                 # kanal ekseninde
        self.mlp = Mlp(C, grn)
        self.gamma = nn.Parameter(ls_init * torch.ones(C)) if ls_init else None
        self.dp = dp

    def forward(self, x):                       # x: (N, C, H, W)
        r = x
        x = self.conv_dw(x)
        x = x.permute(0, 2, 3, 1)               # (N, H, W, C): LN ve Linear son eksende çalışır
        x = self.mlp(self.norm(x))
        if self.gamma is not None:
            x = self.gamma * x                  # kanal başına ölçek, başta 1e-6
        x = x.permute(0, 3, 1, 2)
        return r + drop_path(x, self.dp, self.training)


print("\n=== 2. ConvNeXt bloğu ===")
for C in (96, 192, 384, 768):
    blok = ConvNeXtBlok(C)
    print(f"C={C:4d}: ölçülen={say(blok):9d}  formül 8C^2+58C={8 * C * C + 58 * C:9d}")
blok = ConvNeXtBlok(96).eval()
x = torch.randn(2, 96, 56, 56)
with torch.no_grad():
    y = blok(x)
    blok.gamma.fill_(1.0)
    y1 = blok(x)
print(f"layer scale 1e-6: ||blok(x)-x|| / ||x|| = {((y - x).norm() / x.norm()).item():.2e}")
print(f"layer scale 1   : ||blok(x)-x|| / ||x|| = {((y1 - x).norm() / x.norm()).item():.2e}")


# ---------------------------------------------------------------------------
# 3. ConvNeXt-T sıfırdan
# ---------------------------------------------------------------------------
class LN2d(nn.LayerNorm):
    """(N,C,H,W) tensörde kanal ekseninde LayerNorm (permute + nn.LayerNorm)."""
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Asama(nn.Module):
    def __init__(self, c_once, C, derinlik, dps, grn=False):
        super().__init__()
        if c_once == C:
            self.downsample = nn.Identity()                             # ilk aşama: kök zaten seyreltti
        else:                                                           # ayrı seyreltme katmanı
            self.downsample = nn.Sequential(LN2d(c_once, eps=1e-6),
                                            nn.Conv2d(c_once, C, kernel_size=2, stride=2))
        ls = None if grn else 1e-6                                      # V2 layer scale kullanmaz
        self.blocks = nn.Sequential(*[ConvNeXtBlok(C, ls, dps[i], grn) for i in range(derinlik)])

    def forward(self, x):
        return self.blocks(self.downsample(x))


class Head(nn.Module):
    def __init__(self, C, sinif):
        super().__init__()
        self.norm = nn.LayerNorm(C, eps=1e-6)                           # havuzlamadan sonra LN
        self.fc = nn.Linear(C, sinif)

    def forward(self, x):
        return self.fc(self.norm(x.mean(dim=(2, 3))))                   # küresel ortalama havuzlama


class ConvNeXt(nn.Module):
    def __init__(self, derinlikler=(3, 3, 9, 3), kanallar=(96, 192, 384, 768),
                 sinif=1000, dp_orani=0.0, grn=False):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, kanallar[0], kernel_size=4, stride=4),   # patchify
                                  LN2d(kanallar[0], eps=1e-6))
        toplam = sum(derinlikler)
        dps = [dp_orani * i / (toplam - 1) for i in range(toplam)]       # doğrusal artan drop path
        self.stages = nn.Sequential()
        c_once, k = kanallar[0], 0
        for d, C in zip(derinlikler, kanallar):
            self.stages.append(Asama(c_once, C, d, dps[k:k + d], grn))
            c_once, k = C, k + d
        self.head = Head(kanallar[-1], sinif)

    def forward(self, x):
        return self.head(self.stages(self.stem(x)))


print("\n=== 3. ConvNeXt-T sıfırdan ===")
benim = ConvNeXt()
torch.manual_seed(0)
t_model = timm.create_model("convnext_tiny", pretrained=False)
tv_model = torchvision.models.convnext_tiny()
kok = say(benim.stem)
inis = sum(say(s.downsample) for s in benim.stages)
bloklar = sum(say(s.blocks) for s in benim.stages)
bas = say(benim.head)
print(f"kök={kok}  bloklar={bloklar}  seyreltme={inis}  baş={bas}")
print(f"toplam: benim={say(benim)}  timm={say(t_model)}  torchvision={say(tv_model)}"
      f"  -> {'EŞİT' if say(benim) == say(t_model) == say(tv_model) else 'FARKLI'}")
eksik = benim.load_state_dict(t_model.state_dict(), strict=True)   # adlar birebir aynı
benim.eval()
t_model.eval()
x = torch.randn(2, 3, 224, 224)
with torch.no_grad():
    fark = (benim(x) - t_model(x)).abs().max().item()
print(f"timm ağırlıkları yüklendi ({eksik}); çıktı farkı max = {fark:.2e}"
      f"  eşik 1e-4 -> {'GEÇTİ' if fark < 1e-4 else 'KALDI'}")
with torch.no_grad():
    h = benim.stem(x)
    print("öznitelik haritaları:", tuple(h.shape), end="")
    for s in benim.stages:
        h = s(h)
        print(" ->", tuple(h.shape), end="")
    print()


# ---------------------------------------------------------------------------
# 4. Yol haritası: her adımın FLOP değeri
# ---------------------------------------------------------------------------
def cv(ci, co, k, s=1, g=1):
    return nn.Conv2d(ci, co, k, s, k // 2, groups=g, bias=False)


class YolBlok(nn.Module):
    """Yol haritasının ara blokları. tur: 'darbogaz' (ResNet), 'ters' (Şekil 3b), 'yukari' (Şekil 3c)."""
    def __init__(self, ci, C, s, tur, k, dw):
        super().__init__()
        if tur == "darbogaz":                        # 1x1 C -> kxk (gruplu) -> 1x1 4C
            self.cikis = 4 * C
            self.f = nn.Sequential(cv(ci, C, 1), cv(C, C, k, s, C if dw else 1), cv(C, 4 * C, 1))
        elif tur == "ters":                          # 1x1 C -> 4C, dw kxk 4C, 1x1 4C -> C
            self.cikis = C
            self.f = nn.Sequential(cv(ci, 4 * C, 1), cv(4 * C, 4 * C, k, s, 4 * C), cv(4 * C, C, 1))
        else:                                        # dw kxk önce (az kanal), sonra 1x1'ler
            self.cikis = C
            self.f = nn.Sequential(cv(ci, ci, k, s, ci), cv(ci, 4 * C, 1), cv(4 * C, C, 1))
        gerek = ci != self.cikis or s != 1
        self.kisa = cv(ci, self.cikis, 1, s) if gerek else nn.Identity()   # 1x1 adımlı kısayol

    def forward(self, x):
        return self.f(x) + self.kisa(x)


def yol_ag(derinlik, kok, w, tur, k=3, dw=False, kok_cikis=64):
    L = [nn.Conv2d(3, kok_cikis, 7, 2, 3, bias=False), nn.MaxPool2d(3, 2, 1)] if kok == "resnet" \
        else [nn.Conv2d(3, kok_cikis, 4, 4)]
    ci = kok_cikis
    for i, d in enumerate(derinlik):
        for j in range(d):
            b = YolBlok(ci, w * 2 ** i, 2 if (j == 0 and i > 0) else 1, tur, k, dw)
            L.append(b)
            ci = b.cikis
    L += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(ci, 1000)]
    return nn.Sequential(*L)


def gmac(model):
    """Çarpma-toplama (MAC) sayısı, milyar. FlopCounterMode 2*MAC sayar."""
    model.eval()
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(torch.randn(1, 3, 224, 224))
    return fc.get_total_flops() / 2e9


R = (3, 3, 9, 3)
adimlar = [   # (ad, model, makale doğruluk %, makale GFLOPs)  — makale Tablo 10
    ("ResNet-50 (geliştirilmiş reçete)", torchvision.models.resnet50(), 78.82, 4.09),
    ("aşama oranı 3:3:9:3", yol_ag(R, "resnet", 64, "darbogaz"), 79.36, 4.53),
    ("patchify kök", yol_ag(R, "patch", 64, "darbogaz"), 79.51, 4.42),
    ("derinlik ayrık evrişim", yol_ag(R, "patch", 64, "darbogaz", dw=True), 78.28, 2.35),
    ("genişlik 64 -> 96", yol_ag(R, "patch", 96, "darbogaz", dw=True, kok_cikis=96), 80.50, 5.27),
    ("ters darboğaz", yol_ag(R, "patch", 96, "ters", kok_cikis=96), 80.64, 4.64),
    ("dw evrişimi yukarı taşı", yol_ag(R, "patch", 96, "yukari", kok_cikis=96), 79.92, 4.07),
    ("çekirdek 5", yol_ag(R, "patch", 96, "yukari", 5, kok_cikis=96), 80.35, 4.10),
    ("çekirdek 7", yol_ag(R, "patch", 96, "yukari", 7, kok_cikis=96), 80.57, 4.15),
    ("çekirdek 9", yol_ag(R, "patch", 96, "yukari", 9, kok_cikis=96), 80.57, 4.21),
    ("çekirdek 11", yol_ag(R, "patch", 96, "yukari", 11, kok_cikis=96), 80.47, 4.29),
    ("ayrı seyreltme (ConvNeXt-T)", ConvNeXt(), 81.97, 4.49),
]
print("\n=== 4. Yol haritası: GMAC (224x224, batch 1) ===")
print(f"{'adım':34s} {'ölçülen':>8s} {'makale':>7s} {'fark':>6s} {'param (M)':>9s}")
olcum = []
for ad, m, acc, g_m in adimlar:
    g = gmac(m)
    olcum.append(g)
    print(f"{ad:34s} {g:8.3f} {g_m:7.2f} {g - g_m:+6.2f} {say(m) / 1e6:9.2f}")
print(f"timm convnext_tiny: {gmac(t_model):.3f} GMAC; makale Tablo 1: 4.5G")
print("Not: GELU, LN/BN değişimleri FLOP değiştirmez; tablodaki ReLU->GELU, az aktivasyon,"
      " az norm adımları 'çekirdek 7' ile aynı yapıdadır.")

fig, ax1 = plt.subplots(figsize=(9, 4.6))
x_ek = range(len(adimlar))
ax1.bar(x_ek, [a[2] for a in adimlar], color="#4c78a8", alpha=0.8, label="makale doğruluğu (%)")
ax1.set_ylim(77.5, 82.5)
ax1.set_ylabel("ImageNet-1K top-1 (%) — Tablo 10")
ax1.set_xticks(list(x_ek))
ax1.set_xticklabels([a[0] for a in adimlar], rotation=55, ha="right", fontsize=8)
ax2 = ax1.twinx()
ax2.plot(list(x_ek), olcum, "o-", color="#e45756", label="ölçülen GMAC (bu kod)")
ax2.plot(list(x_ek), [a[3] for a in adimlar], "x", color="black", label="makale GFLOPs")
ax2.set_ylim(0, 7)
ax2.set_ylabel("GMAC")
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper left", ncol=3, fontsize=8)
ax1.set_title("ResNet-50'den ConvNeXt-T'ye: doğruluk (makale) ve hesap (ölçüm)")
fig.tight_layout()
fig.savefig(CIKTI / "0007_yol_haritasi.png", dpi=130)
plt.close(fig)


# ---------------------------------------------------------------------------
# 5. ConvNeXt V2: küresel yanıt normalizasyonu (GRN)
# ---------------------------------------------------------------------------
class GRN(nn.Module):
    """Girdi (N, H, W, C). G_i = ||X_i||_2 (uzay üzerinden), N_i = G_i / (ort_j G_j + eps),
    çıktı = gamma * (X_i * N_i) + beta + X_i."""
    def __init__(self, C, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(C))                     # gamma (timm adı: weight)
        self.bias = nn.Parameter(torch.zeros(C))                       # beta (timm adı: bias)
        self.eps = eps

    def forward(self, x):
        G = torch.sqrt((x * x).sum(dim=(1, 2), keepdim=True))          # (N,1,1,C)
        Nx = G / (G.mean(dim=-1, keepdim=True) + self.eps)              # kanallar arası bölücü
        return self.weight * (x * Nx) + self.bias + x


print("\n=== 5. ConvNeXt V2: GRN ===")
x = torch.tensor([[3., 0.], [4., 1.], [0., 1.], [0., 1.]]).reshape(1, 2, 2, 2)  # (N,H,W,C=2)
grn = GRN(2)
with torch.no_grad():
    grn.weight.fill_(1.0)
    G = torch.sqrt((x * x).sum(dim=(1, 2)))
    print("kanal 0 değerleri:", x[0, ..., 0].flatten().tolist(), " kanal 1:", x[0, ..., 1].flatten().tolist())
    print("G (L2 normlar):", G.flatten().tolist())
    print("N = G / ort(G):", (G / G.mean()).flatten().tolist())
    print("çıktı kanal 0:", grn(x)[0, ..., 0].flatten().tolist())
    print("çıktı kanal 1:", grn(x)[0, ..., 1].flatten().tolist())
x = torch.randn(4, 14, 14, 384)
benim_grn, t_grn = GRN(384), GlobalResponseNorm(384, eps=1e-6, channels_last=True)
with torch.no_grad():
    w, b = torch.randn(384), torch.randn(384)
    benim_grn.weight.copy_(w)
    benim_grn.bias.copy_(b)
    t_grn.weight.copy_(w)
    t_grn.bias.copy_(b)
    fark = (benim_grn(x) - t_grn(x)).abs().max().item()
    birim = (GRN(384)(x) - x).abs().max().item()
print(f"timm GlobalResponseNorm ile fark max = {fark:.2e}  eşik 1e-5 -> {'GEÇTİ' if fark < 1e-5 else 'KALDI'}")
print(f"gamma=beta=0 iken GRN(x) - x = {birim:.1e}  (başta birim dönüşüm)")
v2 = ConvNeXt(grn=True)
t_v2 = timm.create_model("convnextv2_tiny", pretrained=False)
sumC = sum(d * c for d, c in zip((3, 3, 9, 3), (96, 192, 384, 768)))
print(f"V2-T param: benim={say(v2)}  timm={say(t_v2)}  V1 + 7*sum(C)={say(benim) + 7 * sumC}")
v2.load_state_dict(t_v2.state_dict(), strict=True)
v2.eval()
t_v2.eval()
with torch.no_grad():
    for p in t_v2.parameters():                                        # GRN'yi sıfırdan farklı yap
        if p.ndim == 1:
            p.add_(0.1 * torch.randn_like(p))
    v2.load_state_dict(t_v2.state_dict(), strict=True)
    x = torch.randn(2, 3, 224, 224)
    fark = (v2(x) - t_v2(x)).abs().max().item()
print(f"V2-T çıktı farkı (timm ağırlıklarıyla) max = {fark:.2e}  eşik 1e-4 -> {'GEÇTİ' if fark < 1e-4 else 'KALDI'}")


# ---------------------------------------------------------------------------
# 6. Stokastik derinlik
# ---------------------------------------------------------------------------
print("\n=== 6. Stokastik derinlik ===")
torch.manual_seed(0)
f = torch.ones(200000, 1)
cikis = drop_path(f, 0.2, egitim=True)
print(f"p=0.2: sıfırlanan oran={(cikis == 0).float().mean().item():.4f}  ortalama={cikis.mean().item():.4f}"
      f"  (beklenen 0.2 ve 1.0)")
t_dp = timm.create_model("convnext_tiny", drop_path_rate=0.1)
oranlar = [round(b.drop_path.drop_prob, 4) if hasattr(b.drop_path, "drop_prob") else 0.0
           for s in t_dp.stages for b in s.blocks]
benim_dp = ConvNeXt(dp_orani=0.1)
benim_oran = [round(b.dp, 4) for s in benim_dp.stages for b in s.blocks]
print("timm  :", oranlar)
print("benim :", benim_oran, "->", "AYNI" if oranlar == benim_oran else "FARKLI")


# ---------------------------------------------------------------------------
# 7. GPU: gecikme ve bellek
# ---------------------------------------------------------------------------
print("\n=== 7. GPU: gecikme (batch 1, 224x224) ve tepe bellek ===")
if not torch.cuda.is_available():
    print("CUDA yok; bölüm atlandı.")
else:
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    print("GPU:", torch.cuda.get_device_name(0))

    def gecikme_ms(model, x, tekrar=100, isinma=20):
        sureler = []
        with torch.no_grad():
            for i in range(isinma + tekrar):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                model(x)
                torch.cuda.synchronize()
                if i >= isinma:
                    sureler.append((time.perf_counter() - t0) * 1000)
        return statistics.median(sureler)

    sonuclar = {}
    for ad, yap in [("ResNet-50", torchvision.models.resnet50), ("ConvNeXt-T", ConvNeXt)]:
        for bicim in ("contiguous", "channels_last"):
            torch.manual_seed(0)
            m = yap().to(dev).eval()
            x = torch.randn(1, 3, 224, 224, device=dev)
            if bicim == "channels_last":
                m = m.to(memory_format=torch.channels_last)
                x = x.to(memory_format=torch.channels_last)
            fp32 = gecikme_ms(m, x)
            with torch.autocast("cuda", dtype=torch.float16):
                amp = gecikme_ms(m, x)
            sonuclar[(ad, bicim)] = (fp32, amp)
            print(f"{ad:10s} {bicim:13s}: fp32 medyan={fp32:6.2f} ms   AMP fp16 medyan={amp:6.2f} ms")
            del m, x
            torch.cuda.empty_cache()

    for ad, yap in [("ResNet-50", torchvision.models.resnet50), ("ConvNeXt-T", ConvNeXt)]:
        torch.manual_seed(0)                                            # batch 64: verim (görüntü/s)
        m = yap().to(dev).to(memory_format=torch.channels_last).eval()
        x = torch.randn(64, 3, 224, 224, device=dev).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            ms = gecikme_ms(m, x, tekrar=50, isinma=10)
        print(f"{ad:10s} batch 64, channels_last, AMP: medyan={ms:6.2f} ms  verim={64000 / ms:7.0f} görüntü/s")
        del m, x
        torch.cuda.empty_cache()

    for ad, yap in [("ResNet-50", torchvision.models.resnet50), ("ConvNeXt-T", ConvNeXt)]:
        torch.manual_seed(0)
        m = yap().to(dev).to(memory_format=torch.channels_last).train()
        opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=0.05)
        x = torch.randn(32, 3, 224, 224, device=dev).to(memory_format=torch.channels_last)
        y = torch.randint(0, 1000, (32,), device=dev)
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.float16):
                kayip = F.cross_entropy(m(x), y)
            kayip.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        tepe = torch.cuda.max_memory_allocated() / 2**30
        print(f"{ad:10s} eğitim adımı (batch 32, AMP, AdamW): tepe bellek = {tepe:.2f} GB")
        del m, opt, x, y
        torch.cuda.empty_cache()

    fig, ax = plt.subplots(figsize=(7, 3.8))
    etiketler = [f"{a}\n{b}" for a, b in sonuclar]
    xs = range(len(sonuclar))
    ax.bar([i - 0.2 for i in xs], [v[0] for v in sonuclar.values()], 0.4, label="fp32", color="#4c78a8")
    ax.bar([i + 0.2 for i in xs], [v[1] for v in sonuclar.values()], 0.4, label="AMP fp16", color="#f58518")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(etiketler, fontsize=8)
    ax.set_ylabel("medyan gecikme (ms), batch 1")
    ax.set_title(f"Gecikme: {torch.cuda.get_device_name(0)}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0007_gecikme.png", dpi=130)
    plt.close(fig)
print("\nPNG: cikti/0007_yol_haritasi.png, cikti/0007_gecikme.png")
