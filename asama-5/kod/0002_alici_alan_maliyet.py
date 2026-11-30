"""Ders 0002 — Alıcı alan, havuzlama ve derinlik ayrık evrişim.

Bölümler:
  1. Alıcı alan hesaplayıcı (katman listesi alır) ve girdi gradyanıyla doğrulama
  2. Etkin alıcı alan: girdi gradyanı, Gauss genişliği sqrt(2n/3)
  3. Havuzlama: elle örnek, adımlı işlem = adım 1 + seyreltme
  4. Öteleme eşdeğişirliği ve değişmezliği; örtüşme ve bulanıklaştırma
  5. Standart, gruplu ve derinlik ayrık evrişim: parametre, MAC, CPU süresi
  6. Kanal karıştırma: gruplu iki katmanda hangi girdi kanalı hangi çıkışa ulaşır
Yalnız CPU, bir dakikadan kısa (makine yüküne bağlı). Tohum sabit.
"""
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                         # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
torch.manual_seed(0)                          # tohum sabit
torch.set_num_threads(4)                      # süre ölçümü için sabit iş parçacığı sayısı


# ---------------------------------------------------------------------------
# 1. Alıcı alan hesaplayıcı
# ---------------------------------------------------------------------------
def alici_alan(katmanlar):
    """katmanlar: [(ad, tur, k, s, p, d)] listesi; tur 'conv', 'max' ya da 'avg'.
    Her katmandan sonra (r, j, a, bosluk) döndürür:
      r: alıcı alan boyu (girdi pikseli), j: atlama (iki komşu birimin girdi uzaklığı),
      a: 0 indisli birimin alıcı alanının ilk girdi pikseli (dolgu yüzünden negatif olabilir),
      bosluk: r_{l-1} < d_l j_{l-1} ise okunan birimlerin alanları birbirine değmez (delik kalır)."""
    r, j, a = 1, 1, 0                         # girdi katmanı: r0 = 1, j0 = 1, a0 = 0
    bosluk = False
    tablo = []
    for ad, tur, k, s, p, d in katmanlar:
        bosluk = bosluk or (k > 1 and r < d * j)   # bir kez delik açılırsa üst katmanlara taşınabilir
        r = r + (k - 1) * d * j               # r_l = r_{l-1} + (k_l - 1) d_l j_{l-1}
        a = a - p * j                         # a_l = a_{l-1} - p_l j_{l-1}
        j = j * s                             # j_l = j_{l-1} s_l  (en son güncellenir)
        tablo.append((ad, k, s, p, d, r, j, a, bosluk))
    return tablo


def cikis_boyu(n, k, s, p, d):
    """PyTorch Conv2d belgesindeki formül: floor((n + 2p - d(k-1) - 1)/s) + 1."""
    return (n + 2 * p - d * (k - 1) - 1) // s + 1


def ag_kur(katmanlar):
    """Tek kanallı, sapmasız, ağırlıkları pozitif ağ. Pozitif ağırlıkta gradyanlar birbirini
    götürmez; böylece gradyanı sıfır olmayan pikseller tam olarak alıcı alanı verir."""
    moduller = []
    for _, tur, k, s, p, d in katmanlar:
        if tur == "conv":
            m = nn.Conv2d(1, 1, k, stride=s, padding=p, dilation=d, bias=False)
            nn.init.uniform_(m.weight, 0.5, 1.5)
        else:                                 # gradyan denetiminde havuzlama = ortalama
            m = nn.AvgPool2d(k, stride=s, padding=p)
        moduller.append(m)
    return nn.Sequential(*moduller).double()


def gradyanla_alici_alan(katmanlar, n):
    """n x n girdi; son katmanın ortadaki biriminin girdi gradyanından satır aralığını ölç."""
    ag = ag_kur(katmanlar)
    x = torch.zeros(1, 1, n, n, dtype=torch.float64, requires_grad=True)
    y = ag(x)
    i = y.shape[-1] // 2                      # ortadaki birim (kenara değmesin)
    y[0, 0, i, i].backward()
    satir = (x.grad[0, 0].abs().sum(dim=1) > 0).nonzero().flatten().tolist()
    delik = sorted(set(range(satir[0], satir[-1] + 1)) - set(satir))   # aralıktaki etkisiz satırlar
    return i, y.shape[-1], satir[0], satir[-1], delik


print("=== 1. Alıcı alan hesaplayıcı ve gradyanla doğrulama ===")
ornekler = {
    "Elle örnek": [("conv1", "conv", 3, 1, 1, 1), ("conv2", "conv", 3, 2, 1, 1),
                   ("havuz", "avg", 2, 2, 0, 1), ("conv3", "conv", 3, 1, 2, 2)],
    "UDL Problem 10.11": [("H1", "conv", 5, 2, 2, 1), ("H2", "conv", 3, 1, 1, 1),
                          ("H3", "conv", 5, 1, 4, 2)],
    "D2L, adımlar (1,1,1)": [(f"c{i}", "conv", 3, 1, 1, 1) for i in range(1, 4)],
    "D2L, adımlar (2,2,1)": [("c1", "conv", 3, 2, 1, 1), ("c2", "conv", 3, 2, 1, 1),
                             ("c3", "conv", 3, 1, 1, 1)],
}
for baslik, katmanlar in ornekler.items():
    print(f"-- {baslik}")
    print("  katman  k  s  p  d |   r   j    a  delik?")
    for ad, k, s, p, d, r, j, a, bos in alici_alan(katmanlar):
        print(f"  {ad:6s} {k:2d} {s:2d} {p:2d} {d:2d} | {r:3d} {j:3d} {a:4d}  {'evet' if bos else 'hayır'}")
    n = 32 if baslik == "Elle örnek" else 64
    i, boy, ilk, son, delik = gradyanla_alici_alan(katmanlar, n)
    _, _, _, _, _, r, j, a, _ = alici_alan(katmanlar)[-1]
    bek_ilk, bek_son = a + i * j, a + i * j + r - 1
    print(f"  girdi {n}x{n}, çıkış {boy}x{boy}, birim i={i}: gradyan satırları [{ilk}, {son}], "
          f"formül [{bek_ilk}, {bek_son}], boy {son - ilk + 1} -> "
          f"{'TUTTU' if (ilk, son) == (bek_ilk, bek_son) else 'TUTMADI'}; aralıkta etkisiz satırlar {delik}")
print("Elle örnek çıkış boyları:", [cikis_boyu(32, 3, 1, 1, 1), cikis_boyu(32, 3, 2, 1, 1),
                                    cikis_boyu(16, 2, 2, 0, 1), cikis_boyu(8, 3, 1, 2, 2)])

# ResNet-18 ana yolu: kök (7x7 adım 2, 3x3 havuz adım 2) + 4 aşama x 2 temel blok x 2 conv 3x3
resnet18 = [("conv1", "conv", 7, 2, 3, 1), ("maxpool", "max", 3, 2, 1, 1)]
for asama in range(1, 5):
    for b in range(4):
        s = 2 if (asama > 1 and b == 0) else 1
        resnet18.append((f"l{asama}.{b}", "conv", 3, s, 1, 1))
rn = alici_alan(resnet18)
print("ResNet-18 aşama sonları (r, j):", [(t[0], t[5], t[6]) for t in rn if t[0].endswith(".3")])

# torchvision ResNet-18 ile gradyan denetimi: ReLU -> özdeşlik, maxpool -> avgpool, ağırlık |w|
import torchvision
model = torchvision.models.resnet18(weights=None).double().eval()
for mod in model.modules():
    if isinstance(mod, nn.Conv2d):
        mod.weight.data.abs_()
model.relu = nn.Identity()
for blok in [b for katman in (model.layer1, model.layer2, model.layer3, model.layer4) for b in katman]:
    blok.relu = nn.Identity()
model.maxpool = nn.AvgPool2d(3, 2, 1)
govde = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool,
                      model.layer1, model.layer2, model.layer3, model.layer4)
x = torch.zeros(1, 3, 768, 768, dtype=torch.float64, requires_grad=True)
y = govde(x)
i = y.shape[-1] // 2
y[0, :, i, i].sum().backward()
satir = (x.grad[0].abs().sum(dim=(0, 2)) > 0).nonzero().flatten()
_, _, _, _, _, r, j, a, _ = rn[-1]
print(f"torchvision ResNet-18, girdi 768x768, layer4 çıkışı {y.shape[-1]}x{y.shape[-1]}, birim i={i}: "
      f"gradyan [{int(satir.min())}, {int(satir.max())}] (boy {int(satir.max() - satir.min()) + 1}), "
      f"formül [{a + i * j}, {a + i * j + r - 1}] (boy {r})")


# ---------------------------------------------------------------------------
# 2. Etkin alıcı alan
# ---------------------------------------------------------------------------
print("\n=== 2. Etkin alıcı alan ===")


def dogrusal_tekduze_erf(n_katman):
    """n katman 3x3, ağırlıklar 1/9, doğrusal. Ortadaki çıkışın girdi gradyanı."""
    boy = 2 * n_katman + 9
    x = torch.zeros(1, 1, boy, boy, dtype=torch.float64, requires_grad=True)
    w = torch.full((1, 1, 3, 3), 1 / 9, dtype=torch.float64)
    h = x
    for _ in range(n_katman):
        h = F.conv2d(h, w, padding=1)
    c = boy // 2
    h[0, 0, c, c].backward()
    return x.grad[0, 0]


def std_1b(g):
    """2B gradyan haritasını satırlara topla, olasılık dağılımı gibi standart sapmasını al."""
    p = g.sum(dim=1)
    p = p / p.sum()
    m = torch.arange(len(p), dtype=torch.float64)
    mu = (p * m).sum()
    return float(((p * (m - mu) ** 2).sum()).sqrt())


g2 = dogrusal_tekduze_erf(2)
p2 = g2.sum(dim=1) / g2.sum()
print("n=2, satır profili x9:", (9 * p2[p2 > 0]).round().int().tolist(),
      f"| varyans {std_1b(g2) ** 2:.6f} (2n/3 = {4 / 3:.6f})")
derinlikler = [5, 10, 20, 40]
olculen = []
for n_k in derinlikler:
    g = dogrusal_tekduze_erf(n_k)
    sd = std_1b(g)
    olculen.append(sd)
    p = g.sum(dim=1) / g.sum()
    c = len(p) // 2
    yari = int(math.ceil(2 * sd))             # merkezden +-2 std
    kutle = float(p[c - yari:c + yari + 1].sum())
    print(f"n={n_k:2d}: kuramsal alıcı alan {2 * n_k + 1:3d} piksel | ölçülen std {sd:.6f}, "
          f"sqrt(2n/3) = {math.sqrt(2 * n_k / 3):.6f} | merkezdeki {2 * yari + 1} piksel "
          f"(+-2 std) kütlenin {kutle:.4f}'i | std / (kuramsal yarı genişlik) = {sd / n_k:.3f}")


def relu_ag_erf(n_katman, kanal=8, boy=64, tekrar=16):
    """Kaiming ilklendirmeli, ReLU'lu rastgele ağ; |gradyan| ortalaması (Luo vd. 2016 yöntemi)."""
    toplam = torch.zeros(boy, boy, dtype=torch.float64)
    for t in range(tekrar):
        torch.manual_seed(100 + t)
        katmanlar = [nn.Conv2d(1, kanal, 3, padding=1)]
        for _ in range(n_katman - 1):
            katmanlar += [nn.ReLU(), nn.Conv2d(kanal, kanal, 3, padding=1)]
        ag = nn.Sequential(*katmanlar).double()
        for m in ag.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        x = torch.randn(1, 1, boy, boy, dtype=torch.float64, requires_grad=True)
        y = ag(x)
        y[0, :, boy // 2, boy // 2].sum().backward()
        toplam += x.grad[0, 0].abs()
    return toplam / tekrar


g_relu = relu_ag_erf(10)
sd_relu = std_1b(g_relu)
c = 32
icerde = float(g_relu[c - 10:c + 11, c - 10:c + 11].sum() / g_relu.sum())
merkez = float(g_relu[c - 3:c + 4, c - 3:c + 4].sum() / g_relu.sum())
disari = int((g_relu.abs() > 0).sum() - g_relu[c - 10:c + 11, c - 10:c + 11].gt(0).sum())
print(f"ReLU ağı, 10 katman 3x3 (kuramsal alıcı alan 21x21): ölçülen std {sd_relu:.3f} | "
      f"21x21 kare içinde kütle {icerde:.4f} (dışarıda sıfır olmayan piksel: {disari}) | "
      f"merkezdeki 7x7 (alanın %{100 * 49 / 441:.1f}'i) kütlenin {merkez:.4f}'i")

g20 = dogrusal_tekduze_erf(20)
fig, eksen = plt.subplots(1, 3, figsize=(13, 4))
eksen[0].imshow(g20.numpy(), cmap="viridis")
eksen[0].set_title("Doğrusal, 20 katman 3x3, ağırlık 1/9\nkuramsal alıcı alan 41x41")
eksen[1].imshow(g_relu.numpy(), cmap="viridis")
eksen[1].add_patch(plt.Rectangle((c - 10.5, c - 10.5), 21, 21, fill=False, ec="w", ls="--"))
eksen[1].set_title("ReLU ağı, 10 katman, 16 deneme ortalaması\nkesikli kare: kuramsal 21x21")
n_s = np.arange(1, 41)
eksen[2].plot(n_s, n_s, "--", label="kuramsal yarı genişlik n")
eksen[2].plot(n_s, np.sqrt(2 * n_s / 3), label="sqrt(2n/3) (kuram, std)")
eksen[2].plot(derinlikler, olculen, "o", label="ölçülen std (gradyan)")
eksen[2].set_xlabel("katman sayısı n")
eksen[2].set_ylabel("piksel")
eksen[2].legend()
eksen[2].set_title("Kuramsal alan doğrusal, etkin alan karekök büyür")
for e in eksen[:2]:
    e.set_xticks([])
    e.set_yticks([])
fig.tight_layout()
fig.savefig(CIKTI / "0002_etkin_alici_alan.png", dpi=110)
plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Havuzlama
# ---------------------------------------------------------------------------
print("\n=== 3. Havuzlama ===")
X = torch.tensor([[1., 3, 2, 0], [4, 2, 1, 5], [0, 1, 3, 2], [2, 6, 1, 1]]).view(1, 1, 4, 4)
print("en büyük havuzlama 2x2 adım 2:", F.max_pool2d(X, 2).view(2, 2).tolist())
print("ortalama havuzlama 2x2 adım 2:", F.avg_pool2d(X, 2).view(2, 2).tolist())
print("küresel ortalama havuzlama  :", F.adaptive_avg_pool2d(X, 1).item())

x = torch.randn(2, 4, 17, 17, dtype=torch.float64)
w = torch.randn(6, 4, 3, 3, dtype=torch.float64)
fark1 = (F.conv2d(x, w, stride=2, padding=1) - F.conv2d(x, w, padding=1)[..., ::2, ::2]).abs().max()
fark2 = (F.max_pool2d(x, 3, 2, 1) - F.max_pool2d(x, 3, 1, 1)[..., ::2, ::2]).abs().max()
w_ort = torch.full((4, 1, 2, 2), 0.25, dtype=torch.float64)
fark3 = (F.avg_pool2d(x, 2) - F.conv2d(x, w_ort, stride=2, groups=4)).abs().max()
print(f"adım 2'li evrişim = adım 1 + [::2] seyreltme, en büyük fark: {float(fark1):.1e}")
print(f"adım 2'li en büyük havuzlama = adım 1 + seyreltme, en büyük fark: {float(fark2):.1e}")
print(f"ortalama havuzlama = sabit 1/4 ağırlıklı derinlik evrişimi, en büyük fark: {float(fark3):.1e}")
conv_s2 = nn.Conv2d(64, 64, 3, stride=2, padding=1)
print(f"64 kanalda parametre: adım 2'li 3x3 evrişim {sum(p.numel() for p in conv_s2.parameters())}, "
      f"havuzlama 0")


# ---------------------------------------------------------------------------
# 4. Eşdeğişirlik, değişmezlik ve örtüşme
# ---------------------------------------------------------------------------
print("\n=== 4. Öteleme eşdeğişirliği, değişmezliği ve örtüşme ===")


def kaydir(t, tau):
    """Dairesel öteleme T_tau: (T x)[i] = x[i - tau], iki eksende."""
    return torch.roll(t, shifts=(tau, tau), dims=(-2, -1))


def dairesel_conv(t, w, stride=1, groups=1):
    k = w.shape[-1]
    return F.conv2d(F.pad(t, (k // 2,) * 4, mode="circular"), w, stride=stride, groups=groups)


torch.manual_seed(1)
x = torch.randn(8, 3, 32, 32, dtype=torch.float64)
w1 = torch.randn(16, 3, 3, 3, dtype=torch.float64)
w2 = torch.randn(16, 16, 3, 3, dtype=torch.float64)


def E(t):                                     # adım 1: evrişim, ReLU, evrişim
    return dairesel_conv(F.relu(dairesel_conv(t, w1)), w2)


def goreli(a, b):
    return float((a - b).norm() / b.norm())


print(f"adım 1'li ağ, tau=1: ||E(Tx) - T E(x)|| / ||E(x)|| = {goreli(E(kaydir(x, 1)), kaydir(E(x), 1)):.1e}")
G = lambda t: t.mean(dim=(-2, -1))            # küresel ortalama havuzlama
print(f"adım 1'li ağ + küresel ortalama, tau=1: değişmezlik hatası {goreli(G(E(kaydir(x, 1))), G(E(x))):.1e}")


def E2(t):                                    # adım 2'li ağ (ilk evrişim adım 2)
    return dairesel_conv(F.relu(dairesel_conv(t, w1, stride=2)), w2)


print(f"adım 2'li ağ, tau=2: ||E2(T2 x) - T1 E2(x)|| / ||E2(x)|| = "
      f"{goreli(E2(kaydir(x, 2)), kaydir(E2(x), 1)):.1e}")
print(f"adım 2'li ağ, tau=1: ||E2(T1 x) - E2(x)|| / ||E2(x)|| = {goreli(E2(kaydir(x, 1)), E2(x)):.3f}")
print(f"adım 2'li ağ + küresel ortalama: tau=2 hatası {goreli(G(E2(kaydir(x, 2))), G(E2(x))):.1e}, "
      f"tau=1 hatası {goreli(G(E2(kaydir(x, 1))), G(E2(x))):.4f}")

a = torch.tensor([1., 0.] * 8)
print("alternatif sinyal 1,0,1,0,...  [::2] seyreltme:", a[::2].tolist())
print("bir piksel kaydırılmış sinyal  [::2] seyreltme:", torch.roll(a, 1)[::2].tolist())
bulanik = lambda s: (torch.roll(s, 1) + 2 * s + torch.roll(s, -1)) / 4   # [1,2,1]/4, dairesel
print("önce [1,2,1]/4 bulanıklaştır, sonra seyrelt:", bulanik(a)[::2].tolist(),
      "| kaydırılmış:", bulanik(torch.roll(a, 1))[::2].tolist())

b1 = torch.tensor([1., 2, 1], dtype=torch.float64)
B = (b1[:, None] * b1[None, :] / 16).expand(16, 1, 3, 3).contiguous()   # 2B bulanıklaştırma, kanal başına


def havuz_max(t):                             # en büyük havuzlama 2x2, adım 2 (dairesel dolgu gerekmez)
    return F.max_pool2d(t, 2, 2)


def havuz_maxblur(t):                         # Zhang (2019) MaxBlurPool: max adım 1 -> bulanık -> seyrelt
    m = F.max_pool2d(F.pad(t, (0, 1, 0, 1), mode="circular"), 2, 1)
    return dairesel_conv(m, B, groups=16)[..., ::2, ::2]


def havuz_ort(t):
    return F.avg_pool2d(t, 2, 2)


def seyrelt(t):                               # adım 2'li 1x1 evrişimin uzamsal kısmı: yalnız [::2]
    return t[..., ::2, ::2]


def bulanik_seyrelt(t):
    return dairesel_conv(t, B, groups=16)[..., ::2, ::2]


w3 = torch.randn(16, 16, 3, 3, dtype=torch.float64)
duyarlilik = {}
for ad, h in [("seyreltme [::2]", seyrelt), ("en büyük havuz 2x2", havuz_max),
              ("ortalama havuz 2x2", havuz_ort), ("bulanık + seyreltme", bulanik_seyrelt),
              ("MaxBlurPool", havuz_maxblur)]:
    f = lambda t: G(F.relu(dairesel_conv(h(F.relu(dairesel_conv(t, w1))), w3)))
    d1 = goreli(f(kaydir(x, 1)), f(x))
    d2 = goreli(f(kaydir(x, 2)), f(x))
    duyarlilik[ad] = d1
    print(f"{ad:20s}: 1 piksel kaydırmada çıktı değişimi {d1:.4f} | 2 piksel kaydırmada {d2:.1e}")

fig, eksen = plt.subplots(1, 2, figsize=(11, 3.6))
eksen[0].stem(np.arange(16), a.numpy(), basefmt=" ", label="x: 1,0,1,0,...")
eksen[0].plot(np.arange(0, 16, 2), a[::2].numpy(), "s", ms=9, mfc="none", label="x[::2] (hep 1)")
eksen[0].plot(np.arange(0, 16, 2), torch.roll(a, 1)[::2].numpy() - 0.05, "x", ms=9,
              label="(T1 x)[::2] (hep 0)")
eksen[0].plot(np.arange(0, 16, 2), bulanik(a)[::2].numpy(), "D", ms=6,
              label="bulanık sonra seyrelt (hep 0,5)")
eksen[0].set_ylim(-0.2, 1.9)
eksen[0].legend(fontsize=8, loc="upper center", ncol=2)
eksen[0].set_title("Örtüşme: 1 piksel kayma çıktıyı 1'den 0'a çevirir")
adlar = list(duyarlilik)
eksen[1].barh(adlar, [duyarlilik[k] for k in adlar], color="#1f5fbf")
eksen[1].set_xlabel("1 piksel kaydırmada göreli çıktı değişimi (küresel ortalama sonrası)")
eksen[1].invert_yaxis()
eksen[1].set_title("Bulanıklaştırma kayma duyarlılığını düşürür")
fig.tight_layout()
fig.savefig(CIKTI / "0002_kayma_duyarliligi.png", dpi=110)
plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Standart, gruplu ve derinlik ayrık evrişim: parametre, MAC, CPU süresi
# ---------------------------------------------------------------------------
print("\n=== 5. Parametre, MAC ve CPU süresi (C_in = C_out = 128, 56x56, k = 3, batch 8, float32) ===")
C, H, k, Bt = 128, 56, 3, 8
with torch.inference_mode():                  # elle örnek: C_in=32, C_out=64, k=3, 10x10 çıkış
    xe = torch.randn(1, 32, 10, 10)
    for ad, m in [("standart", nn.Conv2d(32, 64, 3, padding=1, bias=False)),
                  ("gruplu g=4", nn.Conv2d(32, 64, 3, padding=1, groups=4, bias=False)),
                  ("derinlik", nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False)),
                  ("noktasal", nn.Conv2d(32, 64, 1, bias=False))]:
        with FlopCounterMode(display=False) as sayac:
            m(xe)
        print(f"elle örnek {ad:10s}: parametre {sum(p.numel() for p in m.parameters()):6d}, "
              f"MAC {sayac.get_total_flops() // 2:8d}")


class DerinlikAyrik(nn.Module):
    def __init__(self, c_in, c_out, k):
        super().__init__()
        self.derinlik = nn.Conv2d(c_in, c_in, k, padding=k // 2, groups=c_in, bias=False)
        self.noktasal = nn.Conv2d(c_in, c_out, 1, bias=False)

    def forward(self, t):
        return self.noktasal(self.derinlik(t))


turler = [("standart (g=1)", nn.Conv2d(C, C, k, padding=1, bias=False), C * C * k * k),
          ("gruplu g=2", nn.Conv2d(C, C, k, padding=1, groups=2, bias=False), C * C * k * k // 2),
          ("gruplu g=8", nn.Conv2d(C, C, k, padding=1, groups=8, bias=False), C * C * k * k // 8),
          ("gruplu g=32", nn.Conv2d(C, C, k, padding=1, groups=32, bias=False), C * C * k * k // 32),
          ("yalnız derinlik (g=128)", nn.Conv2d(C, C, k, padding=1, groups=C, bias=False), C * k * k),
          ("yalnız noktasal 1x1", nn.Conv2d(C, C, 1, bias=False), C * C),
          ("derinlik ayrık", DerinlikAyrik(C, C, k), C * k * k + C * C)]
x = torch.randn(Bt, C, H, H)
sonuc = []
print(f"{'tür':24s} {'parametre':>9s} {'MAC formül':>12s} {'MAC sayaç':>12s} {'MAC oranı':>9s} "
      f"{'ortanca ms':>10s} {'en kısa ms':>10s} {'süre oranı':>10s} {'MAC/bayt':>8s}")
with torch.inference_mode():
    for ad, m, param_formul in turler:
        param = sum(p.numel() for p in m.parameters())
        mac_formul = Bt * H * H * param_formul        # her çıkış konumunda her ağırlık bir kez çarpılır
        with FlopCounterMode(display=False) as sayac:
            y = m(x)
        mac_sayac = sayac.get_total_flops() // 2        # 1 MAC = 2 FLOP
        for _ in range(10):                             # ısınma
            m(x)
        sureler = []
        for _ in range(50):
            t0 = time.perf_counter()
            m(x)
            sureler.append(time.perf_counter() - t0)
        ms = 1000 * float(np.median(sureler))          # ortanca: tipik süre
        ms_min = 1000 * float(np.min(sureler))         # en kısa: gürültüsü en az olan
        ara_bayt = 0 if ad != "derinlik ayrık" else 2 * x.numel() * 4   # ara tensör: yaz + oku
        bayt = 4 * (x.numel() + y.numel() + param) + ara_bayt           # en az bellek trafiği
        sonuc.append((ad, param, mac_formul, mac_sayac, ms, mac_sayac / bayt, ms_min))
        assert param == param_formul and mac_formul == mac_sayac
for ad, param, mac_f, mac_s, ms, yogunluk, ms_min in sonuc:
    print(f"{ad:24s} {param:9d} {mac_f:12d} {mac_s:12d} {mac_s / sonuc[0][3]:9.4f} {ms:10.2f} "
          f"{ms_min:10.2f} {ms_min / sonuc[0][6]:10.3f} {yogunluk:8.1f}")
oran = sonuc[-1][3] / sonuc[0][3]
print(f"derinlik ayrık MAC oranı {oran:.6f}, formül 1/C_out + 1/k^2 = {1 / C + 1 / k ** 2:.6f}")
print(f"MAC kazancı {1 / oran:.2f} kat, süre kazancı (en kısa süreyle) {sonuc[0][6] / sonuc[-1][6]:.2f} kat")
print(f"yalnız derinlik: MAC oranı {sonuc[4][3] / sonuc[0][3]:.4f}, süre oranı (en kısa) {sonuc[4][6] / sonuc[0][6]:.3f}")

fig, e = plt.subplots(figsize=(9, 4))
yer = np.arange(len(sonuc))
e.bar(yer - 0.2, [s[3] / sonuc[0][3] for s in sonuc], 0.4, label="MAC oranı", color="#1f5fbf")
e.bar(yer + 0.2, [s[6] / sonuc[0][6] for s in sonuc], 0.4, label="CPU süre oranı (en kısa)", color="#c2571a")
e.set_yscale("log")
e.set_xticks(yer)
e.set_xticklabels([s[0] for s in sonuc], rotation=20, ha="right", fontsize=8)
e.set_ylabel("standart evrişime oran (log)")
e.set_title("MAC ne kadar düşerse düşsün, süre aynı oranda düşmez")
e.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0002_mac_sure.png", dpi=110)
plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Kanal karıştırma
# ---------------------------------------------------------------------------
print("\n=== 6. Kanal karıştırma (C = 16, g = 4, iki gruplu 1x1 evrişim) ===")


def kanal_karistir(t, g):
    """(B, C, H, W) -> (B, g, C/g, H, W) -> eksen 1 ile 2'yi değiştir -> (B, C, H, W)."""
    b, c, h, w_ = t.shape
    return t.view(b, g, c // g, h, w_).transpose(1, 2).reshape(b, c, h, w_)


print("karıştırma sırası (16 kanal, g=4):", kanal_karistir(torch.arange(16.).view(1, 16, 1, 1), 4).flatten().int().tolist())
g1 = nn.Conv2d(16, 16, 1, groups=4, bias=False)
g2 = nn.Conv2d(16, 16, 1, groups=4, bias=False)
for m in (g1, g2):
    nn.init.uniform_(m.weight, 0.5, 1.5)
for karistir in (False, True):
    ulasan = []
    for o in range(16):
        x = torch.zeros(1, 16, 1, 1, requires_grad=True)
        h = g1(x)
        if karistir:
            h = kanal_karistir(h, 4)
        g2(h)[0, o].sum().backward()
        ulasan.append(int((x.grad.flatten() != 0).sum()))
    print(f"karıştırma {'var' if karistir else 'yok'}: her çıkış kanalına ulaşan girdi kanalı sayısı "
          f"{sorted(set(ulasan))}; çıkış 0 için girdi kanalları ->",
          end=" ")
    x = torch.zeros(1, 16, 1, 1, requires_grad=True)
    h = g1(x)
    h = kanal_karistir(h, 4) if karistir else h
    g2(h)[0, 0].sum().backward()
    print((x.grad.flatten() != 0).nonzero().flatten().tolist())
print("\nPNG dosyaları:", sorted(p.name for p in CIKTI.glob("0002_*.png")))
