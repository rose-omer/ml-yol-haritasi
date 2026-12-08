"""Ders 0006 — MobileNet ve EfficientNet: verimli CNN'ler.

Bölümler:
  1. Elle örnek sayıları: ters artık blok MAC ve parametre, SE, h-swish, bileşik ölçekleme
  2. ReLU'nun düşük boyutta bilgi kaybı: sarmal deneyi ve "çöken nokta" olasılığı (1+m)/2^m
  3. Ters artık blok, SE bloğu ve MBConv sıfırdan; torchvision bloklarıyla sayısal karşılaştırma
  4. ResNet-50, MobileNetV3-Large, EfficientNet-B0: parametre, MAC, MAC dağılımı;
     EfficientNet-B0..B3 ile bileşik ölçeklemenin MAC denetimi
  5. Gecikme: CPU ve GPU, ısınma, torch.cuda.synchronize, tekrar, ortanca
  6. GPU'da aritmetik yoğunluk: standart, derinlik (depthwise) ve 1x1 evrişim
  7. Fused-MBConv ile MBConv: erken ve geç aşamada MAC ve GPU süresi
GPU bölümleri araclar/gpu_calistir.py ile çalıştırılır. Ağırlıklar rastgele (indirme yok):
parametre, MAC ve gecikme ağırlığın değerine bağlı değildir. Tohum sabit.
"""
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                          # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.flop_counter import FlopCounterMode
from torchvision.ops import SqueezeExcitation

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
torch.manual_seed(0)                           # tohum sabit
torch.set_num_threads(4)                       # CPU süresi için sabit iş parçacığı sayısı
GPU = torch.cuda.is_available()
print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, "
      f"GPU: {torch.cuda.get_device_name(0) if GPU else 'yok'}")


def mac_say(model, x):
    """FlopCounterMode evrişim ve matris çarpımı FLOP'unu sayar; 1 MAC = 2 FLOP."""
    with FlopCounterMode(display=False) as sayac, torch.inference_mode():
        model(x)
    return sayac.get_total_flops() // 2


def param_say(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# 1. Elle örnek sayıları
# ---------------------------------------------------------------------------
print("\n=== 1. Elle örnek ===")
# 1a. Ters artık blok: h = w = 56, d' = 24, t = 6, k = 3
h, d1, t, k = 56, 24, 6, 3
for s, d2 in [(1, 24), (2, 32)]:
    ic = d1 * t                                # genişletilmiş kanal sayısı (144)
    ho = h // s                                # derinlik evrişimi ve izdüşüm bu boyda çalışır
    m_gen = h * h * d1 * ic                    # 1x1 genişletme: h*w*d'*(t d')
    m_der = ho * ho * ic * k * k               # kxk derinlik: (h/s)(w/s)*(t d')*k^2
    m_izd = ho * ho * ic * d2                  # 1x1 izdüşüm: (h/s)(w/s)*(t d')*d''
    makale = h * h * d1 * t * (d1 + k * k + d2)  # makale formülü h w d' t (d' + k^2 + d'')
    blok = nn.Sequential(nn.Conv2d(d1, ic, 1, bias=False), nn.Conv2d(ic, ic, k, s, 1, groups=ic, bias=False),
                         nn.Conv2d(ic, d2, 1, bias=False))
    sayac = mac_say(blok, torch.zeros(1, d1, h, h))
    print(f"s={s}, d''={d2}: genişletme {m_gen}, derinlik {m_der}, izdüşüm {m_izd}, toplam {m_gen + m_der + m_izd}, "
          f"sayaç {sayac}, makale formülü {makale}, ağırlık {param_say(blok)}")
print(f"standart 3x3, 24->24, 56x56: MAC {h * h * 24 * 24 * 9}; standart 3x3, 144->144: MAC {h * h * 144 * 144 * 9}")
print(f"blok / geniş standart = {25740288 / (h * h * 144 * 144 * 9):.5f}")

# 1b. SE: 2 kanal, 2x2 uzam; gizli boy 1
X = torch.tensor([[[[1., 2.], [3., 6.]], [[0., -2.], [2., 4.]]]])
z = X.mean(dim=(2, 3))                         # sıkıştır: küresel ortalama havuzlama
W1, b1 = torch.tensor([[0.5, -1.0]]), torch.zeros(1)
W2, b2 = torch.tensor([[2.0], [-2.0]]), torch.zeros(2)
u = torch.relu(z @ W1.T + b1)                  # azaltma katmanı + ReLU
a = u @ W2.T + b2                             # genişletme katmanı (kapı öncesi)
for ad, kapi in [("sigmoid", torch.sigmoid), ("h-sigmoid", nn.functional.hardsigmoid)]:
    g = kapi(a)
    print(f"SE ({ad}): z={z.tolist()}, u={u.tolist()}, a={a.tolist()}, kapı={[round(v, 6) for v in g[0].tolist()]}, "
          f"çıkış kanal1={(X[0, 0] * g[0, 0]).flatten().tolist()}, kanal2={[round(v, 6) for v in (X[0, 1] * g[0, 1]).flatten().tolist()]}")

# 1c. h-swish ve swish
xs = torch.tensor([-4., -3., -1., 0., 1., 3., 4.])
print("x       :", xs.tolist())
print("swish   :", [round(v, 6) for v in (xs * torch.sigmoid(xs)).tolist()])
print("h-swish :", [round(v, 6) for v in (xs * torch.clamp(xs + 3, 0, 6) / 6).tolist()])
print("nn.Hardswish eşit mi:", torch.equal(nn.functional.hardswish(xs), xs * torch.clamp(xs + 3, 0, 6) / 6))
izgara = torch.linspace(-6, 6, 120001, dtype=torch.float64)
fark = (izgara * torch.sigmoid(izgara) - nn.functional.hardswish(izgara)).abs()
print(f"[-6, 6] aralığında en büyük |swish - h-swish| = {fark.max():.6f}, x = {izgara[fark.argmax()]:.4f}")

# 1d. Bileşik ölçekleme
al, be, ga = 1.2, 1.1, 1.15
c = al * be ** 2 * ga ** 2
print(f"alpha*beta^2*gamma^2 = {c:.5f}")
for phi in [1, 2, 3]:
    print(f"phi={phi}: d={al ** phi:.4f}, w={be ** phi:.4f}, r={ga ** phi:.4f}, FLOP çarpanı {c ** phi:.4f} (2^phi={2 ** phi})")

# ---------------------------------------------------------------------------
# 2. ReLU'nun düşük boyutta bilgi kaybı (MobileNetV2 Şekil 1 ve Ek A)
# ---------------------------------------------------------------------------
print("\n=== 2. ReLU ile bilgi kaybı: sarmal R^2 -> R^m -> ReLU -> geri ===")
rng = np.random.default_rng(0)
ts = np.linspace(0.5, 4 * np.pi, 400)
sarmal = np.stack([ts * np.cos(ts), ts * np.sin(ts)], 1) / (4 * np.pi)   # 400 x 2, n = 2
boylar = [2, 3, 5, 15, 30]
fig, eks = plt.subplots(1, 6, figsize=(16, 2.9))
eks[0].scatter(sarmal[:, 0], sarmal[:, 1], c=ts, s=4, cmap="viridis")
eks[0].set_title("girdi (n=2)")
for e_, m in zip(eks[1:], boylar):
    T = rng.standard_normal((m, 2))            # rastgele gömme matrisi B (m x n)
    Y = np.maximum(sarmal @ T.T, 0)            # ReLU(Bx)
    geri = Y @ np.linalg.pinv(T).T             # makaledeki gibi T^{-1} (sözde ters) ile geri izdüşüm
    e_.scatter(geri[:, 0], geri[:, 1], c=ts, s=4, cmap="viridis")
    e_.set_title(f"m={m}")                     # T+ geri izdüşümü bükülmeyi de hata sayar; kayıp ölçüsü aşağıdaki tablo
for e_ in eks:
    e_.set_xticks([]); e_.set_yticks([]); e_.set_aspect("equal")
fig.tight_layout()
fig.savefig(CIKTI / "0006_relu_sarmal.png", dpi=110)
plt.close(fig)

# Önerme 2 koşulu: en az n pozitif koordinat (ve o satırların rütbesi n) -> ReLU(Bx) tersinir.
# Gauss B için (Bx)_i bağımsız ve simetrik: P(çöker) = sum_{j<n} C(m, j) / 2^m. n = 2 için (1 + m)/2^m.
print("   m | çöken oran (deney, 2000 B) | kuram (1+m)/2^m | tam geri kurulan oran (deney)")
for m in boylar:
    coken, kurulan = 0, 0
    for _ in range(2000):
        B = rng.standard_normal((m, 2))
        Z = sarmal @ B.T
        poz = Z > 0
        az = poz.sum(1) < 2                    # 2'den az pozitif koordinat: bilgi kaybı
        coken += az.sum()
        # Önerme 2'nin ispatındaki çözüm: pozitif koordinatların sistemi B_T x = y_T
        for i in np.flatnonzero(~az)[:5]:      # her B için ilk 5 uygun noktada çöz
            xg = np.linalg.lstsq(B[poz[i]], np.maximum(Z[i], 0)[poz[i]], rcond=None)[0]
            kurulan += np.allclose(xg, sarmal[i], atol=1e-10)
    print(f"  {m:2d} | {coken / (2000 * len(sarmal)):.6f}                   | {(1 + m) / 2 ** m:.6f}        | "
          f"{kurulan}/{2000 * 5}")

# ---------------------------------------------------------------------------
# 3. Bloklar sıfırdan
# ---------------------------------------------------------------------------
print("\n=== 3. Ters artık blok, SE ve MBConv sıfırdan; torchvision ile karşılaştırma ===")


class SikistirUyar(nn.Module):
    """SE: s = kapı(W2 akt(W1 z + b1) + b2), z_c = kanal c'nin uzamsal ortalaması; çıkış X_c * s_c."""

    def __init__(self, c, c_ara, akt=nn.ReLU, kapi=nn.Sigmoid):
        super().__init__()
        self.azalt = nn.Linear(c, c_ara)       # W1: c -> c_ara
        self.genislet = nn.Linear(c_ara, c)    # W2: c_ara -> c
        self.akt, self.kapi = akt(), kapi()

    def forward(self, x):
        z = x.mean(dim=(2, 3))                 # sıkıştır: (B, C, H, W) -> (B, C)
        s = self.kapi(self.genislet(self.akt(self.azalt(z))))  # uyar: (B, C), her biri (0, 1)
        return x * s[:, :, None, None]         # kanal başına ölçekle (broadcast)


def kna(c_in, c_out, k, s, gruplar, akt, eps=1e-5):
    """Evrişim + BatchNorm (+ aktivasyon). Evrişimde sapma yok: BN'nin beta'sı onun işini görür."""
    katmanlar = [nn.Conv2d(c_in, c_out, k, s, k // 2, groups=gruplar, bias=False), nn.BatchNorm2d(c_out, eps=eps)]
    if akt is not None:
        katmanlar.append(akt())
    return nn.Sequential(*katmanlar)


class TersArtik(nn.Module):
    """MobileNetV2 Tablo 1: 1x1 genişlet (akt) -> kxk derinlik (akt) -> [SE] -> 1x1 izdüşüm (DOĞRUSAL).
    Kısayol yalnız s = 1 ve c_in = c_out iken. se_ara > 0 ise SE eklenir (MobileNetV3 / MBConv)."""

    def __init__(self, c_in, c_out, c_gen, k=3, s=1, akt=nn.ReLU6, se_ara=0, se_akt=nn.ReLU, se_kapi=nn.Sigmoid,
                 eps=1e-5):
        super().__init__()
        katmanlar = []
        if c_gen != c_in:                      # t = 1 ise genişletme katmanı yok
            katmanlar.append(kna(c_in, c_gen, 1, 1, 1, akt, eps))
        katmanlar.append(kna(c_gen, c_gen, k, s, c_gen, akt, eps))   # gruplar = kanal sayısı: derinlik evrişimi
        if se_ara:
            katmanlar.append(SikistirUyar(c_gen, se_ara, se_akt, se_kapi))  # SE geniş temsilde
        katmanlar.append(kna(c_gen, c_out, 1, 1, 1, None, eps))       # doğrusal darboğaz: aktivasyon yok
        self.govde = nn.Sequential(*katmanlar)
        self.kisayol = s == 1 and c_in == c_out

    def forward(self, x):
        y = self.govde(x)
        return x + y if self.kisayol else y


def agirlik_kopyala(benim, onun):
    """İki modülün state_dict'i aynı sıradadır; SE'de torchvision 1x1 Conv kullanır, biz Linear:
    (C', C, 1, 1) şekli (C', C) yapılır."""
    hedef = benim.state_dict()
    for (ad, v), (_, w) in zip(hedef.items(), onun.state_dict().items()):
        assert v.numel() == w.numel(), (ad, v.shape, w.shape)
        hedef[ad] = w.reshape(v.shape).clone()
    benim.load_state_dict(hedef)


def rastgele_bn(model):
    """BN istatistiklerini 0/1'den uzaklaştır; karşılaştırma her terimi sınasın."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.copy_(torch.randn(m.num_features, generator=g) * 0.1)
                m.running_var.copy_(torch.rand(m.num_features, generator=g) + 0.5)
                m.weight.copy_(torch.rand(m.num_features, generator=g) + 0.5)
                m.bias.copy_(torch.randn(m.num_features, generator=g) * 0.1)


mv2 = torchvision.models.mobilenet_v2()
mv3 = torchvision.models.mobilenet_v3_large()
eb0 = torchvision.models.efficientnet_b0()
for m in (mv2, mv3, eb0):
    rastgele_bn(m)
    m.eval()
hs, hsig = nn.Hardswish, nn.Hardsigmoid
karsilastir = [
    ("MobileNetV2 features[3] (24->24, t=6, s=1)", mv2.features[3], TersArtik(24, 24, 144, 3, 1), 56),
    ("MobileNetV2 features[4] (24->32, t=6, s=2)", mv2.features[4], TersArtik(24, 32, 144, 3, 2), 56),
    ("MobileNetV3 features[5] (40->40, exp 120, k5, SE, ReLU)", mv3.features[5],
     TersArtik(40, 40, 120, 5, 1, nn.ReLU, se_ara=32, se_kapi=hsig, eps=1e-3), 28),
    ("MobileNetV3 features[13] (112->160, exp 672, k5, s2, SE, h-swish)", mv3.features[13],
     TersArtik(112, 160, 672, 5, 2, hs, se_ara=168, se_kapi=hsig, eps=1e-3), 14),
    ("EfficientNet-B0 features[2][1] MBConv6 (24->24, k3, SE, SiLU)", eb0.features[2][1],
     TersArtik(24, 24, 144, 3, 1, nn.SiLU, se_ara=6, se_akt=nn.SiLU), 56),
    ("EfficientNet-B0 features[1][0] MBConv1 (32->16, k3, SE)", eb0.features[1][0],
     TersArtik(32, 16, 32, 3, 1, nn.SiLU, se_ara=8, se_akt=nn.SiLU), 112),
]
x_g = torch.Generator().manual_seed(2)
for ad, onun, benim, boy in karsilastir:
    agirlik_kopyala(benim, onun)
    benim.eval()
    c_in = benim.govde[0][0].in_channels
    x = torch.randn(2, c_in, boy, boy, generator=x_g)
    with torch.inference_mode():
        fark = (benim(x) - onun(x)).abs().max().item()
    print(f"{ad}: parametre benim {param_say(benim)} / torchvision {param_say(onun)}, "
          f"en büyük fark {fark:.2e} -> {'TUTTU' if fark < 1e-5 and param_say(benim) == param_say(onun) else 'TUTMADI'}")

se_b = SikistirUyar(144, 36)
se_t = SqueezeExcitation(144, 36)
agirlik_kopyala(se_b, se_t)
x = torch.randn(2, 144, 14, 14, generator=x_g)
with torch.inference_mode():
    print(f"SE (144, 36) ops.SqueezeExcitation ile: parametre {param_say(se_b)} (formül 2*144*36+36+144 = "
          f"{2 * 144 * 36 + 36 + 144}), en büyük fark {(se_b(x) - se_t(x)).abs().max():.2e}")
    s = torch.sigmoid(se_b.genislet(torch.relu(se_b.azalt(x.mean(dim=(2, 3))))))
    print(f"kapı aralığı [{s.min():.4f}, {s.max():.4f}]; SE MAC 2*144*36 = {2 * 144 * 36}, "
          f"14x14 derinlik 3x3 MAC = {14 * 14 * 144 * 9}")

# ---------------------------------------------------------------------------
# 4. Model tablosu: parametre, MAC, MAC dağılımı
# ---------------------------------------------------------------------------
print("\n=== 4. Parametre ve MAC (224x224, batch 1) ===")


def mac_dagilimi(model, x):
    """Her Conv2d/Linear için MAC = çıkış eleman sayısı * (C_in/g * k_h * k_w). Türlere ayır;
    ayrıca evrişim çıkışlarının toplam eleman sayısı (aktivasyon trafiği vekili) ve katman sayısı."""
    tur = {"standart kxk": 0, "1x1": 0, "derinlik": 0, "tam bağlı": 0}
    akt = [0, 0]

    def kanca(m, girdi, cikti):
        mac = cikti.numel() * m.weight[0].numel()   # her çıkış elemanı bir çekirdek dilimini okur
        if isinstance(m, nn.Linear):
            tur["tam bağlı"] += mac
            return
        akt[0] += cikti.numel()
        akt[1] += 1
        if m.groups == m.in_channels and m.groups > 1:
            tur["derinlik"] += mac
        elif m.kernel_size == (1, 1):
            tur["1x1"] += mac
        else:
            tur["standart kxk"] += mac

    kancalar = [m.register_forward_hook(kanca) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.inference_mode():
        model(x)
    for kc in kancalar:
        kc.remove()
    return tur, akt[0], akt[1]


modeller = {"ResNet-50": torchvision.models.resnet50(), "MobileNetV3-Large": mv3, "EfficientNet-B0": eb0}
makale = {"ResNet-50": "26M, 4.1B (EfficientNet Tablo 2)", "MobileNetV3-Large": "5.4M, 219M (V3 Tablo 3)",
          "EfficientNet-B0": "5.3M, 0.39B (EfficientNet Tablo 2)"}
x224 = torch.randn(1, 3, 224, 224)
tablo = {}
for ad, m in modeller.items():
    m.eval()
    p, mac = param_say(m), mac_say(m, x224)
    tur, akt, katman = mac_dagilimi(m, x224)
    toplam = sum(tur.values())
    tablo[ad] = {"param": p, "mac": mac}
    print(f"{ad:18s} parametre {p:10,d}  MAC {mac:13,d}  (makale: {makale[ad]})  kanca toplamı {toplam:13,d}")
    print("   MAC payı: " + ", ".join(f"{k} %{100 * v / toplam:.1f}" for k, v in tur.items())
          + f" | evrişim katmanı {katman}, evrişim çıkış elemanı {akt:,d}, MAC/çıkış elemanı {toplam / akt:.0f}")

print("-- EfficientNet B0..B3: bileşik ölçekleme denetimi (torchvision çarpanları, makale çözünürlüğü)")
from torchvision.models.efficientnet import EfficientNet, _efficientnet_conf


def blok_sayisi(model):
    return sum(len(asama) for asama in model.features[1:-1])   # kök ve son 1x1 hariç MBConv blokları


ebler = [("b0", torchvision.models.efficientnet_b0, 1.0, 1.0, 224), ("b1", torchvision.models.efficientnet_b1, 1.0, 1.1, 240),
         ("b2", torchvision.models.efficientnet_b2, 1.1, 1.2, 260), ("b3", torchvision.models.efficientnet_b3, 1.2, 1.4, 300)]
mac0 = None
for ad, f, w, d, r in ebler:
    m = f().eval()
    mac = mac_say(m, torch.zeros(1, 3, r, r))
    mac0 = mac0 or mac
    tur, _, _ = mac_dagilimi(m, torch.zeros(1, 3, r, r))
    print(f"{ad}: w={w}, d={d}, r={r}: parametre {param_say(m):10,d}, MAC {mac:13,d}, B0'a oran {mac / mac0:.3f}, "
          f"d*w^2*(r/224)^2 = {d * w * w * (r / 224) ** 2:.3f}, blok {blok_sayisi(m)} (etkin d {blok_sayisi(m) / 16:.3f}), "
          f"derinlik payı %{100 * tur['derinlik'] / sum(tur.values()):.1f}")
print("-- Denklem (3) birebir: d = 1.2^phi, w = 1.1^phi, r = round(224 * 1.15^phi)")
for phi in [0, 1, 2, 3]:
    ayar, son_kanal = _efficientnet_conf("efficientnet_b0", width_mult=1.1 ** phi, depth_mult=1.2 ** phi)
    m = EfficientNet(ayar, dropout=0.2, last_channel=son_kanal).eval()
    r = round(224 * 1.15 ** phi)
    mac = mac_say(m, torch.zeros(1, 3, r, r))
    mac_phi0 = mac if phi == 0 else mac_phi0
    print(f"phi={phi}: r={r}, blok {blok_sayisi(m)}, parametre {param_say(m):10,d}, MAC {mac:13,d}, "
          f"oran {mac / mac_phi0:.3f}, kuram 1.92027^phi = {1.92027 ** phi:.3f}, 2^phi = {2 ** phi}")

# ---------------------------------------------------------------------------
# 5. Gecikme ölçümü
# ---------------------------------------------------------------------------
print("\n=== 5. Gecikme (batch 1, 224x224; ortanca) ===")


def gecikme(model, x, isinma, tekrar):
    """Her tekrarda: senkronize et, saati başlat, ileri geçiş, senkronize et, saati durdur.
    CUDA çekirdekleri eşzamansızdır; synchronize olmadan saat yalnız kuyruğa ekleme süresini ölçer."""
    cuda = x.is_cuda
    sureler = []
    with torch.inference_mode():
        for _ in range(isinma):                # ısınma: cuDNN algoritma seçimi, önbellek, bellek ayırıcı
            model(x)
        if cuda:
            torch.cuda.synchronize()
        for _ in range(tekrar):
            t0 = time.perf_counter()
            model(x)
            if cuda:
                torch.cuda.synchronize()
            sureler.append(time.perf_counter() - t0)
    s = np.array(sureler) * 1e3
    return float(np.median(s)), float(np.percentile(s, 10)), float(np.percentile(s, 90))


torch.backends.cudnn.benchmark = True          # sabit girdi şekli: en hızlı cuDNN algoritmasını seç
for ad, m in modeller.items():
    ort, p10, p90 = gecikme(m, x224, 10, 50)
    tablo[ad]["cpu"] = ort
    print(f"CPU (4 iş parçacığı) {ad:18s}: ortanca {ort:7.2f} ms  [p10 {p10:.2f}, p90 {p90:.2f}]  50 tekrar")
if GPU:
    for ad, m in modeller.items():
        mg = m.cuda()
        xg = x224.cuda()
        ort, p10, p90 = gecikme(mg, xg, 30, 100)
        tablo[ad]["gpu1"] = ort
        print(f"GPU batch 1 fp32     {ad:18s}: ortanca {ort:7.2f} ms  [p10 {p10:.2f}, p90 {p90:.2f}]  100 tekrar")
    for ad, m in modeller.items():
        mg = m.cuda().to(memory_format=torch.channels_last)
        xg = torch.randn(64, 3, 224, 224, device="cuda").to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            ort, p10, p90 = gecikme(mg, xg, 10, 50)
        tablo[ad]["gpu64"] = ort
        print(f"GPU batch 64 fp16 CL {ad:18s}: ortanca {ort:7.2f} ms -> {64 / ort * 1e3:7.0f} görüntü/s  50 tekrar")
    print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")

    # Yanlış ölçüm: synchronize yok
    m = modeller["ResNet-50"].float().to(memory_format=torch.contiguous_format)
    xg = torch.randn(64, 3, 224, 224, device="cuda")
    with torch.inference_mode():
        for _ in range(5):
            m(xg)
        torch.cuda.synchronize()
        t0 = time.perf_counter(); m(xg); t1 = time.perf_counter()
        torch.cuda.synchronize(); t2 = time.perf_counter()
    print(f"ResNet-50 batch 64 fp32 tek çağrı: synchronize olmadan {1e3 * (t1 - t0):.2f} ms, "
          f"synchronize ile {1e3 * (t2 - t0):.2f} ms")

    fig, eks = plt.subplots(1, 4, figsize=(15, 3.4))
    adlar = list(tablo)
    renk = ["#1f5fbf", "#c2571a", "#2e8b57"]
    for e_, (anahtar, baslik) in zip(eks, [("mac", "MAC (milyar)"), ("cpu", "CPU batch 1 (ms)"),
                                           ("gpu1", "GPU batch 1 fp32 (ms)"), ("gpu64", "GPU batch 64 fp16 (ms)")]):
        deger = [tablo[a][anahtar] / (1e9 if anahtar == "mac" else 1) for a in adlar]
        e_.bar(range(3), deger, color=renk)
        e_.set_xticks(range(3), ["ResNet-50", "MNv3-L", "EffNet-B0"])
        e_.set_title(baslik)
        for i, v in enumerate(deger):
            e_.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(CIKTI / "0006_mac_gecikme.png", dpi=110)
    plt.close(fig)

# ---------------------------------------------------------------------------
# 6. GPU'da aritmetik yoğunluk
# ---------------------------------------------------------------------------
if GPU:
    print("\n=== 6. Aritmetik yoğunluk (GPU, fp32, x: 32x128x56x56) ===")
    Bt, C, H = 32, 128, 56
    x = torch.randn(Bt, C, H, H, device="cuda")
    katmanlar = [("standart 3x3", nn.Conv2d(C, C, 3, padding=1, bias=False)),
                 ("1x1", nn.Conv2d(C, C, 1, bias=False)),
                 ("derinlik 3x3", nn.Conv2d(C, C, 3, padding=1, groups=C, bias=False))]
    yog = []
    for ad, m in katmanlar:
        m = m.cuda()
        mac = Bt * H * H * m.weight[0].numel() * C
        bayt = 4 * (2 * x.numel() + m.weight.numel())     # en az trafik: girdi oku + çıkış yaz + ağırlık
        ort, _, _ = gecikme(m, x, 20, 100)
        yog.append((ad, mac, bayt, ort))
        print(f"{ad:13s}: MAC {mac:13,d}, en az bayt {bayt:11,d}, FLOP/bayt {2 * mac / bayt:7.1f}, "
              f"süre {ort:7.3f} ms, {2 * mac / ort / 1e9:7.2f} TFLOP/s, {bayt / ort / 1e6:7.1f} GB/s")
    print(f"derinlik / standart: MAC oranı {yog[2][1] / yog[0][1]:.4f}, süre oranı {yog[2][3] / yog[0][3]:.4f}")

# ---------------------------------------------------------------------------
# 7. Fused-MBConv ile MBConv
# ---------------------------------------------------------------------------
if GPU:
    print("\n=== 7. Fused-MBConv ile MBConv (GPU, fp16 autocast, channels_last, SE yok) ===")

    def mbconv(c, t, k=3):
        return nn.Sequential(kna(c, c * t, 1, 1, 1, nn.SiLU), kna(c * t, c * t, k, 1, c * t, nn.SiLU),
                             kna(c * t, c, 1, 1, 1, None))

    def fused(c, t, k=3):
        return nn.Sequential(kna(c, c * t, k, 1, 1, nn.SiLU), kna(c * t, c, 1, 1, 1, None))

    # geç aşamada iş küçüktür; gürültüyü azaltmak için batch 256 ve üç tur x 200 tekrarın ortancası
    for asama, c, t, boy, bt in [("erken: 48 kanal, 112x112, batch 32", 48, 4, 112, 32),
                                 ("geç: 160 kanal, 14x14, batch 256", 160, 6, 14, 256)]:
        x = torch.randn(bt, c, boy, boy, device="cuda").to(memory_format=torch.channels_last)
        sonuc = []
        for ad, f in [("MBConv", mbconv), ("Fused-MBConv", fused)]:
            m = f(c, t).cuda().eval().to(memory_format=torch.channels_last)
            mac = mac_say(m, x)
            with torch.autocast("cuda", dtype=torch.float16):
                ort = float(np.median([gecikme(m, x, 20, 200)[0] for _ in range(3)]))
            sonuc.append((ad, param_say(m), mac, ort))
        for ad, p, mac, ort in sonuc:
            print(f"{asama:34s} {ad:12s}: parametre {p:8,d}, MAC {mac:14,d}, süre {ort:7.3f} ms, "
                  f"{2 * mac / ort / 1e9:6.2f} TFLOP/s")
        print(f"   Fused / MBConv: MAC {sonuc[1][2] / sonuc[0][2]:.2f} kat, süre {sonuc[1][3] / sonuc[0][3]:.2f} kat")
