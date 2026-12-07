"""Ders 0005 — ResNet ailesi: ResNet, ResNet-D, ResNeXt.

Bölümler:
  1. Sıfırdan ResNet (temel blok, darboğaz blok, A/B/C kısayolu, ResNet-D, ResNeXt, Wide ResNet)
     ve torchvision / timm ile parametre, çıktı ve aşama şekli karşılaştırması
  2. ResNet-18'in elle sayılan parametreleri (aşama aşama)
  3. MAC sayımı: kanca ile analitik sayım, FlopCounterMode ile karşılaştırma; v1 / v1.5 / D farkı
  4. Kısayol seçenekleri A, B, C: ResNet-34 parametre sayısı
  5. Blok maliyeti: temel blok, darboğaz blok, ResNeXt şablonu (Tablo 2) ve üç biçimin eşitliği
  6. Sıfır gamma: blok başta özdeşlik olur; aktivasyon büyüklüğü blok blok
  7. Çok ölçekli öznitelik çıkışı (C2-C5) ve torchvision ile eşitlik
  8. Aynı mimari, farklı reçete: torchvision ağırlık kartındaki doğruluk (indirme yok)
  9. GPU: CIFAR-10 alt kümesinde düz-18/34, ResNet-18/34 ve sıfır gammalı ResNet-18 kısa eğitimi
Çalıştırma (GPU bölümü için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-5/kod/0005_resnet_ailesi.py
Tohum sabit. Toplam süre birkaç dakika.
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                          # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.flop_counter import FlopCounterMode
from torchvision.models.feature_extraction import create_feature_extractor

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri"
torch.manual_seed(0)                           # tohum sabit
torch.set_num_threads(8)


# ---------------------------------------------------------------------------
# 1. Sıfırdan ResNet
# ---------------------------------------------------------------------------
def conv3x3(cin, cout, stride=1, groups=1):
    # 3x3 evrişim; dolgu 1 olduğu için adım 1'de uzamsal boyut korunur. Sapma yok: ardından BN gelir.
    return nn.Conv2d(cin, cout, 3, stride, 1, groups=groups, bias=False)


def conv1x1(cin, cout, stride=1):
    # 1x1 evrişim: her konumda kanal karıştırma (doğrusal katman).
    return nn.Conv2d(cin, cout, 1, stride, 0, bias=False)


class KisayolA(nn.Module):
    """Makalenin A seçeneği: parametresiz kısayol. Adım 2 ile seyreltir, yeni kanalları sıfırla doldurur."""
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.cin, self.cout, self.stride = cin, cout, stride

    def forward(self, x):
        if self.stride > 1:
            x = x[:, :, ::self.stride, ::self.stride]          # her ikinci satır ve sütun
        return F.pad(x, (0, 0, 0, 0, 0, self.cout - self.cin))  # kanal ekseninde sona sıfır ekle


def kisayol_kur(cin, cout, stride, secenek, avg_down):
    """Bloğun kısayolu. None = özdeşlik.
    secenek 'A': boyut değişirse KisayolA; 'B': boyut değişirse 1x1 izdüşüm; 'C': her blokta izdüşüm.
    avg_down (ResNet-D): adım 2'li izdüşümden önce 2x2 ortalama havuzlama, 1x1 evrişimin adımı 1."""
    boyut_degisir = stride != 1 or cin != cout
    if secenek == "A":
        return KisayolA(cin, cout, stride) if boyut_degisir else None
    if secenek == "B" and not boyut_degisir:
        return None
    if avg_down:                       # timm düzeni: [havuz ya da Identity, 1x1, BN]
        havuz = (nn.AvgPool2d(stride, stride, ceil_mode=True, count_include_pad=False)
                 if stride > 1 else nn.Identity())
        return nn.Sequential(havuz, conv1x1(cin, cout), nn.BatchNorm2d(cout))
    return nn.Sequential(conv1x1(cin, cout, stride), nn.BatchNorm2d(cout))


class TemelBlok(nn.Module):
    """ResNet-18/34 bloğu: 3x3 -> BN -> ReLU -> 3x3 -> BN, sonra kısayolla topla ve ReLU."""
    genisleme = 1

    def __init__(self, cin, planes, stride, downsample, duz=False, **_):
        super().__init__()
        self.conv1, self.bn1 = conv3x3(cin, planes, stride), nn.BatchNorm2d(planes)
        self.conv2, self.bn2 = conv3x3(planes, planes), nn.BatchNorm2d(planes)
        self.downsample, self.duz = downsample, duz

    @property
    def son_bn(self):                                            # sıfır gamma bu BN'e uygulanır
        return self.bn2

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.duz:                                             # düz ağ: kısayol yok
            return F.relu(out)
        kimlik = x if self.downsample is None else self.downsample(x)
        return F.relu(out + kimlik)                              # toplamadan SONRA ReLU (Denklem 1)


class DarbogazBlok(nn.Module):
    """ResNet-50/101/152 bloğu: 1x1 (daralt) -> 3x3 -> 1x1 (genişlet, x4).
    stride_1x1=True: adım ilk 1x1'de (makale, 'v1'); False: adım 3x3'te (torchvision, 'ResNet-B').
    groups>1: ResNeXt (3x3 gruplu). base_width: grup başına kanal (ResNeXt d, Wide ResNet 128)."""
    genisleme = 4

    def __init__(self, cin, planes, stride, downsample, duz=False, groups=1, base_width=64,
                 stride_1x1=False):
        super().__init__()
        w = int(planes * (base_width / 64.0)) * groups           # darboğaz genişliği (torchvision formülü)
        s1, s3 = (stride, 1) if stride_1x1 else (1, stride)
        self.conv1, self.bn1 = conv1x1(cin, w, s1), nn.BatchNorm2d(w)
        self.conv2, self.bn2 = conv3x3(w, w, s3, groups), nn.BatchNorm2d(w)
        self.conv3, self.bn3 = conv1x1(w, planes * 4), nn.BatchNorm2d(planes * 4)
        self.downsample, self.duz = downsample, duz

    @property
    def son_bn(self):
        return self.bn3

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.duz:
            return F.relu(out)
        kimlik = x if self.downsample is None else self.downsample(x)
        return F.relu(out + kimlik)


class ResNet(nn.Module):
    def __init__(self, blok, katmanlar, siniflar=1000, groups=1, width_per_group=64, secenek="B",
                 stride_1x1=False, derin_kok=False, avg_down=False, duz=False, sifir_gamma=False,
                 cifar_kok=False):
        super().__init__()
        # --- kök (stem): 224 -> 56, kanal 3 -> 64
        if cifar_kok:                       # 32x32 girdi için: tek 3x3, adım 1, havuzlama yok
            self.conv1, self.maxpool = conv3x3(3, 64), nn.Identity()
        elif derin_kok:                     # ResNet-C: üç 3x3 (32, 32, 64), ilki adım 2
            self.conv1 = nn.Sequential(conv3x3(3, 32, 2), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                                       conv3x3(32, 32), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                                       conv3x3(32, 64))
            self.maxpool = nn.MaxPool2d(3, 2, 1)
        else:                               # özgün kök: 7x7, 64, adım 2 + 3x3 en büyük havuzlama, adım 2
            self.conv1, self.maxpool = nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.MaxPool2d(3, 2, 1)
        self.bn1 = nn.BatchNorm2d(64)
        self.cin = 64
        ayar = dict(duz=duz, groups=groups, base_width=width_per_group, stride_1x1=stride_1x1)
        # --- dört aşama: planes 64, 128, 256, 512; ilk aşama adım 1, diğerleri adım 2
        self.layer1 = self._asama(blok, 64, katmanlar[0], 1, secenek, avg_down, ayar)
        self.layer2 = self._asama(blok, 128, katmanlar[1], 2, secenek, avg_down, ayar)
        self.layer3 = self._asama(blok, 256, katmanlar[2], 2, secenek, avg_down, ayar)
        self.layer4 = self._asama(blok, 512, katmanlar[3], 2, secenek, avg_down, ayar)
        self.fc = nn.Linear(512 * blok.genisleme, siniflar)
        # --- ilklendirme: Kaiming (fan_out), BN gamma=1 beta=0; istenirse blok sonu gamma=0
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        if sifir_gamma:
            for m in self.modules():
                if isinstance(m, (TemelBlok, DarbogazBlok)):
                    nn.init.zeros_(m.son_bn.weight)

    def _asama(self, blok, planes, n, stride, secenek, avg_down, ayar):
        cout = planes * blok.genisleme
        bloklar = []
        for i in range(n):
            s = stride if i == 0 else 1                          # yalnız aşamanın ilk bloğu seyreltir
            ds = None if ayar["duz"] else kisayol_kur(self.cin, cout, s, secenek, avg_down)
            bloklar.append(blok(self.cin, planes, s, ds, **ayar))
            self.cin = cout
        return nn.Sequential(*bloklar)

    def ozellikler(self, x):
        """Çok ölçekli çıkış: C2..C5 (adım 4, 8, 16, 32)."""
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return {"C2": c2, "C3": c3, "C4": c4, "C5": c5}

    def forward(self, x):
        c5 = self.ozellikler(x)["C5"]
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(c5, 1), 1))   # küresel ortalama havuzlama


def say(m):
    return sum(p.numel() for p in m.parameters())


TB, DB = TemelBlok, DarbogazBlok
MODELLER = {   # ad: (bizim kurucu, başvuru kurucu)
    "resnet18": (lambda: ResNet(TB, [2, 2, 2, 2]), torchvision.models.resnet18),
    "resnet34": (lambda: ResNet(TB, [3, 4, 6, 3]), torchvision.models.resnet34),
    "resnet50": (lambda: ResNet(DB, [3, 4, 6, 3]), torchvision.models.resnet50),
    "resnet101": (lambda: ResNet(DB, [3, 4, 23, 3]), torchvision.models.resnet101),
    "resnext50_32x4d": (lambda: ResNet(DB, [3, 4, 6, 3], groups=32, width_per_group=4),
                        torchvision.models.resnext50_32x4d),
    "wide_resnet50_2": (lambda: ResNet(DB, [3, 4, 6, 3], width_per_group=128),
                        torchvision.models.wide_resnet50_2),
    "resnet50d (timm)": (lambda: ResNet(DB, [3, 4, 6, 3], derin_kok=True, avg_down=True),
                         lambda: timm.create_model("resnet50d", pretrained=False)),
}

print("=== 1. Sıfırdan ResNet ailesi ve başvuru kitaplığı (224x224, eval kipi) ===")
x224 = torch.randn(2, 3, 224, 224)
for ad, (biz_f, ref_f) in MODELLER.items():
    biz, ref = biz_f().eval(), ref_f().eval()
    sonuc = biz.load_state_dict(ref.state_dict(), strict=True)   # aynı adlar, aynı şekiller
    with torch.no_grad():
        fark = (biz(x224) - ref(x224)).abs().max().item()
    print(f"{ad:18s} param biz={say(biz):>11,d}  başvuru={say(ref):>11,d}  "
          f"eşit={say(biz) == say(ref)}  strict yükleme={str(sonuc)=='<All keys matched successfully>'}  "
          f"çıktı farkı={fark:.1e}")

print("\nResNet-50 aşama çıkış şekilleri (girdi 1x3x224x224):")
r50 = MODELLER["resnet50"][0]().eval()
with torch.no_grad():
    x = torch.randn(1, 3, 224, 224)
    kok = r50.conv1(x)
    print("  conv1 (7x7, s2)      ", tuple(kok.shape))
    kok = r50.maxpool(F.relu(r50.bn1(kok)))
    print("  maxpool (3x3, s2)    ", tuple(kok.shape))
    for ad, t in r50.ozellikler(x).items():
        print(f"  {ad} (adım {224 // t.shape[-1]:2d})        ", tuple(t.shape))
    print("  fc                   ", tuple(r50(x).shape))

# ---------------------------------------------------------------------------
# 2. ResNet-18 parametreleri aşama aşama (elle hesapla karşılaştır)
# ---------------------------------------------------------------------------
print("\n=== 2. ResNet-18 parametreleri aşama aşama ===")
r18 = MODELLER["resnet18"][0]()
parcalar = {"conv1+bn1": say(r18.conv1) + say(r18.bn1), "layer1": say(r18.layer1),
            "layer2": say(r18.layer2), "layer3": say(r18.layer3), "layer4": say(r18.layer4),
            "fc": say(r18.fc)}
for k, v in parcalar.items():
    print(f"  {k:10s} {v:>10,d}")
print(f"  {'toplam':10s} {sum(parcalar.values()):>10,d}")
print("  layer2 ilk blok:", say(r18.layer2[0]), " ikinci blok:", say(r18.layer2[1]),
      " izdüşüm (1x1+BN):", say(r18.layer2[0].downsample))


# ---------------------------------------------------------------------------
# 3. MAC sayımı
# ---------------------------------------------------------------------------
def mac_kanca(model, girdi):
    """Her Conv2d ve Linear için MAC = H_out W_out k_h k_w (C_in/g) C_out ; Linear: in*out."""
    toplam = [0]

    def kanca(m, inp, out):
        if isinstance(m, nn.Conv2d):
            kh, kw = m.kernel_size
            toplam[0] += out.shape[2] * out.shape[3] * kh * kw * (m.in_channels // m.groups) * m.out_channels
        elif isinstance(m, nn.Linear):
            toplam[0] += m.in_features * m.out_features
    tutamaklar = [m.register_forward_hook(kanca) for m in model.modules()
                  if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model(girdi)
    for t in tutamaklar:
        t.remove()
    return toplam[0]


def mac_flopcounter(model, girdi):
    sayac = FlopCounterMode(display=False)
    with sayac, torch.no_grad():
        model(girdi)
    return sayac.get_total_flops() // 2          # FlopCounterMode bir MAC'i 2 FLOP sayar


print("\n=== 3. MAC (çarpma-toplama) sayısı, 1x3x224x224 ===")
x1 = torch.randn(1, 3, 224, 224)
mac_modeller = {
    "ResNet-18": MODELLER["resnet18"][0],
    "ResNet-34": MODELLER["resnet34"][0],
    "ResNet-50 v1 (adım 1x1'de)": lambda: ResNet(DB, [3, 4, 6, 3], stride_1x1=True),
    "ResNet-50 (adım 3x3'te, B)": MODELLER["resnet50"][0],
    "ResNet-50-D (B+C+D)": MODELLER["resnet50d (timm)"][0],
    "ResNet-101": MODELLER["resnet101"][0],
    "ResNeXt-50 32x4d": MODELLER["resnext50_32x4d"][0],
    "Wide ResNet-50-2": MODELLER["wide_resnet50_2"][0],
}
mac_tablo = {}
for ad, f in mac_modeller.items():
    m = f().eval()
    a, b = mac_kanca(m, x1), mac_flopcounter(m, x1)
    mac_tablo[ad] = (say(m), a)
    print(f"{ad:28s} param={say(m) / 1e6:6.2f} M  MAC(kanca)={a / 1e9:6.3f} G  "
          f"MAC(FlopCounter)={b / 1e9:6.3f} G  eşit={a == b}")
fark = mac_tablo["ResNet-50 (adım 3x3'te, B)"][1] - mac_tablo["ResNet-50 v1 (adım 1x1'de)"][1]
print(f"v1 -> B farkı: {fark:,d} MAC  (üç aşama x 77,070,336 = {3 * 77070336:,d})")
fark_d = mac_tablo["ResNet-50-D (B+C+D)"][1] - mac_tablo["ResNet-50 (adım 3x3'te, B)"][1]
print(f"B -> D farkı: {fark_d:,d} MAC  (derin kök 357,654,528 - 7x7 kök 118,013,952 = {357654528 - 118013952:,d})")

# ---------------------------------------------------------------------------
# 4. Kısayol seçenekleri A, B, C (ResNet-34)
# ---------------------------------------------------------------------------
print("\n=== 4. ResNet-34 kısayol seçenekleri ===")
duz34 = ResNet(TB, [3, 4, 6, 3], duz=True)
for s in "ABC":
    m = ResNet(TB, [3, 4, 6, 3], secenek=s)
    izdusum = sum(1 for mm in m.modules() if isinstance(mm, nn.Sequential) and
                  any(isinstance(c, nn.Conv2d) and c.kernel_size == (1, 1) for c in mm))
    with torch.no_grad():
        cikis = m.eval()(torch.randn(1, 3, 224, 224)).shape
    print(f"Seçenek {s}: param={say(m):>11,d}  düz-34'e göre ek={say(m) - say(duz34):>9,d}  "
          f"izdüşüm sayısı={izdusum:2d}  çıktı={tuple(cikis)}")
print(f"Düz-34   : param={say(duz34):>11,d}")

# ---------------------------------------------------------------------------
# 5. Blok maliyeti ve ResNeXt şablonu
# ---------------------------------------------------------------------------
print("\n=== 5. Blok maliyeti (56x56 harita, yalnız evrişim ağırlıkları) ===")
temel = TemelBlok(64, 64, 1, None)
darb = DarbogazBlok(256, 64, 1, None)
for ad, b in [("temel blok 64-64", temel), ("darboğaz 256-64-256", darb)]:
    w = sum(m.weight.numel() for m in b.modules() if isinstance(m, nn.Conv2d))
    print(f"{ad:22s} evrişim param={w:>7,d}  MAC={w * 56 * 56 / 1e6:7.2f} M")

print("\nResNeXt şablonu, conv2 aşaması (Tablo 2): C*(256d + 9d^2 + 256d)")
for C, d in [(1, 64), (2, 40), (4, 24), (8, 14), (32, 4)]:
    formul = C * (256 * d + 9 * d * d + d * 256)
    blok = DarbogazBlok(256, 64, 1, None, groups=C, base_width=d)
    w = sum(m.weight.numel() for m in blok.modules() if isinstance(m, nn.Conv2d))
    print(f"  C={C:2d} d={d:2d}  gruplu 3x3 genişliği={C * d:3d}  formül={formul:>6,d}  "
          f"modül={w:>6,d}  FLOP(x56x56)={formul * 3136 / 1e9:.3f} G")

# Şekil 3: (a) C ayrı yolun toplamı ile (c) gruplu evrişim aynı fonksiyon (BN ve ReLU hariç doğrusal kısım + ReLU)
print("\nResNeXt biçim (a) = biçim (c) denetimi (C=32, d=4, 256 kanal, 14x14):")
torch.manual_seed(1)
C, d = 32, 4
xa = torch.randn(2, 256, 14, 14)
c1 = nn.Conv2d(256, C * d, 1, bias=False)
c2 = nn.Conv2d(C * d, C * d, 3, 1, 1, groups=C, bias=False)
c3 = nn.Conv2d(C * d, 256, 1, bias=False)
with torch.no_grad():
    y_c = c3(F.relu(c2(F.relu(c1(xa)))))                       # biçim (c)
    y_a = torch.zeros_like(y_c)
    for i in range(C):                                          # biçim (a): T_i(x) yollarının toplamı
        sl = slice(i * d, (i + 1) * d)
        h = F.relu(F.conv2d(xa, c1.weight[sl]))                 # 256 -> d (yolun 1x1'i)
        h = F.relu(F.conv2d(h, c2.weight[sl], padding=1))       # d -> d (yolun 3x3'ü)
        y_a += F.conv2d(h, c3.weight[:, sl])                    # d -> 256 (yolun 1x1'i), topla
print(f"  max |y_a - y_c| = {(y_a - y_c).abs().max().item():.2e}   (ölçek: max|y| = {y_c.abs().max().item():.2f})")

# ---------------------------------------------------------------------------
# 6. Sıfır gamma
# ---------------------------------------------------------------------------
print("\n=== 6. Sıfır gamma (ResNet-50, eğitim kipi, batch 8, 224x224) ===")


def blok_std(model, x):
    stdler, kimlik_farki = [], []

    def kanca(m, inp, out):
        stdler.append(out.float().std().item())
        if m.downsample is None:                               # boyut değişmeyen blok
            kimlik_farki.append((out - inp[0]).abs().max().item())
    tut = [m.register_forward_hook(kanca) for m in model.modules() if isinstance(m, (TB, DB))]
    with torch.no_grad():
        model(x)
    for t in tut:
        t.remove()
    return stdler, kimlik_farki


torch.manual_seed(0)
x8 = torch.randn(8, 3, 224, 224)
torch.manual_seed(0)
m_bir = ResNet(DB, [3, 4, 6, 3]).train()
torch.manual_seed(0)
m_sifir = ResNet(DB, [3, 4, 6, 3], sifir_gamma=True).train()
std_bir, _ = blok_std(m_bir, x8)
std_sifir, kf = blok_std(m_sifir, x8)
print("  blok:            ", " ".join(f"{i + 1:5d}" for i in range(16)))
print("  std (gamma=1):   ", " ".join(f"{s:5.2f}" for s in std_bir))
print("  std (sıfır gamma)", " ".join(f"{s:5.2f}" for s in std_sifir))
print(f"  sıfır gamma: boyut değişmeyen {len(kf)} blokta max |blok(x) - x| = {max(kf):.1e}")
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(range(1, 17), std_bir, "o-", label="γ = 1 (varsayılan)")
ax.plot(range(1, 17), std_sifir, "s-", label="blok sonu γ = 0")
for s in (3.5, 7.5, 13.5):
    ax.axvline(s, color="gray", lw=0.8, ls=":")
ax.set_xlabel("blok (ResNet-50, 16 darboğaz blok; noktalı çizgi = aşama sınırı)")
ax.set_ylabel("blok çıkışının std'si")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0005_sifir_gamma.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------------------
# 7. Çok ölçekli öznitelik çıkışı
# ---------------------------------------------------------------------------
print("\n=== 7. Çok ölçekli öznitelik çıkışı (omurga) ===")
tv50 = torchvision.models.resnet50().eval()
biz50 = MODELLER["resnet50"][0]().eval()
biz50.load_state_dict(tv50.state_dict())
cikarici = create_feature_extractor(tv50, return_nodes={"layer1": "C2", "layer2": "C3",
                                                        "layer3": "C4", "layer4": "C5"})
for boy in (224, 512):
    xx = torch.randn(1, 3, boy, boy)
    with torch.no_grad():
        a, b = biz50.ozellikler(xx), cikarici(xx)
    satir = "  ".join(f"{k}:{tuple(a[k].shape[1:])} s={boy // a[k].shape[-1]}" for k in a)
    fark = max((a[k] - b[k]).abs().max().item() for k in a)
    print(f"  girdi {boy}: {satir}  fark={fark:.1e}")

# ---------------------------------------------------------------------------
# 8. Aynı mimari, farklı reçete (torchvision ağırlık kartı; ağırlık indirilmez)
# ---------------------------------------------------------------------------
print("\n=== 8. Aynı mimari, farklı reçete (torchvision ağırlık kartı) ===")
from torchvision.models import ResNet50_Weights, ResNet18_Weights   # noqa: E402
for w in (ResNet18_Weights.IMAGENET1K_V1, ResNet50_Weights.IMAGENET1K_V1, ResNet50_Weights.IMAGENET1K_V2):
    print(f"  {str(w):34s} top-1={w.meta['_metrics']['ImageNet-1K']['acc@1']:.3f}  "
          f"param={w.meta['num_params']:,d}")

# ---------------------------------------------------------------------------
# 9. GPU: CIFAR-10 alt kümesinde kısa eğitim
# ---------------------------------------------------------------------------
print("\n=== 9. CIFAR-10 alt kümesi: düz ağ ve artık ağ ===")
cihaz = "cuda"
egitim = torchvision.datasets.CIFAR10(root=str(VERI), train=True, download=False)
test = torchvision.datasets.CIFAR10(root=str(VERI), train=False, download=False)
g = torch.Generator().manual_seed(0)
secim = torch.randperm(len(egitim.data), generator=g)[:10000]          # 10 bin eğitim örneği
ORT = torch.tensor([0.4914, 0.4822, 0.4465], device=cihaz).view(1, 3, 1, 1)
SS = torch.tensor([0.2470, 0.2435, 0.2616], device=cihaz).view(1, 3, 1, 1)


def tensore(veri, etiket):
    x = torch.tensor(veri, device=cihaz).permute(0, 3, 1, 2).float().div(255)
    return (x - ORT) / SS, torch.tensor(etiket, device=cihaz)


Xtr, Ytr = tensore(egitim.data[secim.numpy()], np.array(egitim.targets)[secim.numpy()])
Xte, Yte = tensore(test.data, test.targets)
print(f"eğitim {tuple(Xtr.shape)}  test {tuple(Xte.shape)}  sınıf sayıları (eğitim): "
      f"{torch.bincount(Ytr).tolist()}")


def artir(x, gen):
    """GPU'da veri artırma: 4 piksel sıfır dolgu + rastgele 32x32 kırpma + yatay çevirme."""
    B = x.shape[0]
    xp = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (B,), device=cihaz, generator=gen)
    j = torch.randint(0, 9, (B,), device=cihaz, generator=gen)
    ar = torch.arange(32, device=cihaz)
    sat = (i[:, None] + ar)[:, None, :, None]                  # (B,1,32,1)
    sut = (j[:, None] + ar)[:, None, None, :]                  # (B,1,1,32)
    x = xp[torch.arange(B, device=cihaz)[:, None, None, None],
           torch.arange(3, device=cihaz)[None, :, None, None], sat, sut]
    cevir = torch.rand(B, device=cihaz, generator=gen) < 0.5
    return torch.where(cevir[:, None, None, None], x.flip(3), x)


def degerlendir(model):
    model.eval()
    dogru = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for k in range(0, len(Xte), 1000):
            dogru += (model(Xte[k:k + 1000]).argmax(1) == Yte[k:k + 1000]).sum().item()
    return dogru / len(Xte)


def egit(ad, model, epoch=10, batch=128, lr=0.1):
    torch.manual_seed(0)
    gen = torch.Generator(device=cihaz).manual_seed(0)
    model = model.to(cihaz).to(memory_format=torch.channels_last)
    karar = [p for p in model.parameters() if p.ndim >= 2]
    karar_yok = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.SGD([{"params": karar, "weight_decay": 5e-4},
                           {"params": karar_yok, "weight_decay": 0.0}], lr=lr, momentum=0.9)
    adim_sayisi = epoch * (len(Xtr) // batch)
    isinma = len(Xtr) // batch                                    # 1 epoch doğrusal warmup
    cizelge = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / isinma if t < isinma else
        0.5 * (1 + np.cos(np.pi * (t - isinma) / (adim_sayisi - isinma))))
    olcek = torch.amp.GradScaler()
    gecmis = {"kayip": [], "egitim_hata": [], "test_hata": []}
    torch.cuda.synchronize()
    bas = time.time()
    for ep in range(epoch):
        model.train()
        sira = torch.randperm(len(Xtr), device=cihaz, generator=gen)
        top_kayip, top_yanlis, n = 0.0, 0, 0
        for k in range(0, len(Xtr) - batch + 1, batch):         # son eksik batch atılır
            idx = sira[k:k + batch]
            xb = artir(Xtr[idx], gen).contiguous(memory_format=torch.channels_last)
            yb = Ytr[idx]
            with torch.autocast("cuda", dtype=torch.float16):
                cikis = model(xb)
                kayip = F.cross_entropy(cikis, yb)
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward()
            olcek.step(opt)
            olcek.update()
            cizelge.step()
            top_kayip += kayip.item() * batch
            top_yanlis += (cikis.argmax(1) != yb).sum().item()
            n += batch
        gecmis["kayip"].append(top_kayip / n)
        gecmis["egitim_hata"].append(top_yanlis / n)
        gecmis["test_hata"].append(1 - degerlendir(model))
    torch.cuda.synchronize()
    sure = time.time() - bas
    print(f"{ad:22s} param={say(model):>10,d}  son eğitim kaybı={gecmis['kayip'][-1]:.4f}  "
          f"eğitim hatası={100 * gecmis['egitim_hata'][-1]:5.2f}%  test doğruluğu="
          f"{100 * (1 - gecmis['test_hata'][-1]):5.2f}%  süre={sure:5.1f} s")
    print(f"{'':22s} epoch kaybı: " + " ".join(f"{v:.3f}" for v in gecmis["kayip"]))
    return gecmis


torch.cuda.reset_peak_memory_stats()
deneyler = {
    "düz-18": lambda: ResNet(TB, [2, 2, 2, 2], siniflar=10, cifar_kok=True, duz=True),
    "düz-34": lambda: ResNet(TB, [3, 4, 6, 3], siniflar=10, cifar_kok=True, duz=True),
    "ResNet-18": lambda: ResNet(TB, [2, 2, 2, 2], siniflar=10, cifar_kok=True),
    "ResNet-34": lambda: ResNet(TB, [3, 4, 6, 3], siniflar=10, cifar_kok=True),
    "ResNet-18 + sıfır γ": lambda: ResNet(TB, [2, 2, 2, 2], siniflar=10, cifar_kok=True, sifir_gamma=True),
}
sonuclar = {}
for ad, f in deneyler.items():
    torch.manual_seed(0)
    sonuclar[ad] = egit(ad, f())
print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
stiller = {"düz-18": ("C1", "--"), "düz-34": ("C3", "--"), "ResNet-18": ("C1", "-"),
           "ResNet-34": ("C3", "-"), "ResNet-18 + sıfır γ": ("C2", ":")}
ep = np.arange(1, 11)
for ad, g_ in sonuclar.items():
    renk, cizgi = stiller[ad]
    axs[0].plot(ep, g_["kayip"], color=renk, ls=cizgi, label=ad)
    axs[1].plot(ep, 100 * np.array(g_["test_hata"]), color=renk, ls=cizgi, label=ad)
axs[0].set_ylabel("eğitim kaybı (epoch ortalaması)")
axs[1].set_ylabel("test hatası (%)")
for a in axs:
    a.set_xlabel("epoch")
    a.grid(alpha=0.3)
axs[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0005_duz_artik_egitim.png", dpi=130)
plt.close(fig)
print("PNG: 0005_sifir_gamma.png, 0005_duz_artik_egitim.png")
