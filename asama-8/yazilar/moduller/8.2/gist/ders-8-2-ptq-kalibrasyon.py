"""Ders 0007 — Eğitim sonrası nicemleme (PTQ) ve kalibrasyon.

Bölümler:
  1. Elle örnekler: aykırı değer ve ölçek, BN katlama, kanal başına ölçek, KL algoritması
  2. Veri ve model: CIFAR-10, ResNet-18 (CIFAR gövdesi), kısa eğitim
  3. BatchNorm katlama: kendi fonksiyonumuz, torch karşılığı, bütün modelde çıktı farkı
  4. Nicemleme benzetimi (Q/DQ): torch.fake_quantize_* ile denetim; yalnız ağırlık nicemleme
  5. Füzyon: aktivasyonu ReLU'dan önce ya da sonra nicemlemek
  6. Kalibrasyon: min-max, yüzdelik, KL (entropi), MSE; simetrik/asimetrik; statik/dinamik
  7. Aykırı değerli kalibrasyon kümesi
  8. Kalibrasyon kümesi: boyut, temsil gücü, video karelerinden seçim
  9. Katman başına duyarlılık ve kısmi nicemleme (hassas katman FP16'da)
 10. PT2E akışı: torch.export + prepare_pt2e + convert_pt2e (torchao.quantization.pt2e)

Çalıştırma (GPU kuralı):
  python araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0007_ptq_kalibrasyon.py
"""
import copy
import os
import pickle
import sys
import time
import types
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

warnings.filterwarnings("ignore")
KOK = Path(__file__).resolve().parents[2]                       # ml-yol-haritasi
CIKTI = Path(__file__).resolve().parent / "cikti"
VERI = KOK / "asama-5" / "veri" / "cifar-10-batches-py"
AGIRLIK = KOK / "asama-8" / ".denetim" / "0007_resnet18_cifar10.pt"
CIHAZ = "cuda"
torch.backends.cudnn.allow_tf32 = False                          # FP32 başvuru gerçekten FP32 olsun
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
np.set_printoptions(precision=5, suppress=True, linewidth=110)


def gecti(kosul):
    return "GEÇTİ" if kosul else "KALDI"


# =============================================================== 1. elle örnekler
print("=== 1. Elle örnekler ===")


def nicemle_asim(x, lo, hi, bit):
    """Asimetrik (afin) nicemle + geri nicemle. Ders 0006: s=(hi-lo)/(2^b-1), z=round(-lo/s)."""
    L = 2 ** bit - 1
    s = (hi - lo) / L
    z = np.clip(np.round(-lo / s), 0, L)
    q = np.clip(np.round(x / s) + z, 0, L)
    return s * (q - z), q


# 1a. Aykırı değer ölçeği büyütür (3 bit, işaretsiz, z = 0)
x = np.array([0.2, 0.6, 0.9, 1.4, 2.0, 2.6, 3.1, 14.0])
for T in (14.0, 7.0, 3.5):
    xh, q = nicemle_asim(x, 0.0, T, 3)
    e2 = (x - xh) ** 2
    print(f"1a T={T:4.1f} s={T / 7:.4f} q={q.astype(int).tolist()} x^={xh.round(4).tolist()}")
    print(f"     iç değer hata^2 toplamı={e2[:7].sum():.4f} ort={e2[:7].mean():.6f} "
          f"aykırı hata^2={e2[7]:.4f} tüm ort={e2.mean():.4f} iç değerin kullandığı düzey={len(set(q[:7]))}")
print(f"1a s^2/12: T=14 -> {(2.0 ** 2) / 12:.4f}, T=3.5 -> {(0.5 ** 2) / 12:.6f}")

# 1b. BN katlama: iki çıkış kanallı tek nokta "evrişim"
W = np.array([[0.3, -1.0], [0.3, -1.0]])
b = np.array([0.2, 0.0])
gam, bet, mu, var = np.array([2.0, 0.06]), np.array([0.1, 0.0]), np.array([0.4, 0.0]), np.array([0.25, 0.25])
sig = np.sqrt(var)                                              # örnekte eps = 0 alınır
Wk = gam[:, None] * W / sig[:, None]
bk = bet + gam * (b - mu) / sig
xg = np.array([1.0, 0.5])
y_bn = gam * ((W @ xg + b) - mu) / sig + bet
y_k = Wk @ xg + bk
print(f"1b W'={Wk.tolist()} b'={bk.tolist()} BN çıktısı={y_bn.tolist()} katlanmış={y_k.tolist()} "
      f"fark={np.abs(y_bn - y_k).max():.1e} {gecti(np.abs(y_bn - y_k).max() < 1e-12)}")

# 1c. Tensör başına ve kanal başına simetrik INT8 ölçek
s_t = np.abs(Wk).max() / 127
for ad, s in (("tensör başına", np.full(2, s_t)), ("kanal başına", np.abs(Wk).max(1) / 127)):
    q = np.clip(np.round(Wk / s[:, None]), -127, 127)
    wh = q * s[:, None]
    print(f"1c {ad:13s} s={s.round(7).tolist()} kanal-2 q={q[1].astype(int).tolist()} "
          f"x^={wh[1].round(7).tolist()} göreli hata={((wh[1] - Wk[1]) / Wk[1]).round(4).tolist()}")


# 1d. KL (entropi) kalibrasyonu: 8 kutu, 2 nicem düzeyi
def kl_aday(hist, i, nq):
    """i kutuluk aday eşik için D_KL(P || Q). Q, ilk i kutunun nq parçaya birleştirilip geri açılmasıdır."""
    P = hist[:i].astype(float).copy()
    P[i - 1] += hist[i:].sum()                                  # eşik dışı kütle son kutuya
    nz = P > 0
    m = i // nq
    parca = np.minimum(np.arange(i) // m, nq - 1)               # kalan kutular son parçaya
    toplam = np.bincount(parca, weights=hist[:i], minlength=nq)
    say = np.bincount(parca, weights=nz, minlength=nq)
    Q = np.where(nz, toplam[parca] / np.maximum(say[parca], 1), 0.0)
    if np.any(nz & (Q == 0)):
        return np.inf, P, Q
    p, q = P / P.sum(), Q / Q.sum()
    return float(np.sum(p[nz] * np.log(p[nz] / q[nz]))), P, Q


h8 = np.array([8, 6, 4, 2, 1, 0, 0, 1])
for i in range(2, 9):
    k, P, Q = kl_aday(h8, i, 2)
    print(f"1d i={i} P={P.astype(int).tolist()} Q={Q.round(4).tolist()} KL={k:.5f}")
print(f"1d en iyi i = {min(range(2, 9), key=lambda i: kl_aday(h8, i, 2)[0])} -> eşik = 4 kutu genişliği")

# 1e. ReLU çıktısı [0, 6]: asimetrik (uint8) ve simetrik (int8) adım
print(f"1e asimetrik s=6/255={6 / 255:.5f}  simetrik s=6/127={6 / 127:.5f}  "
      f"varyans oranı={(6 / 127) ** 2 / (6 / 255) ** 2:.3f}")


# =============================================================== 2. veri ve model
print("\n=== 2. Veri ve model ===")
print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, GPU {torch.cuda.get_device_name()}")


def yukle(dosyalar):
    X, Y = [], []
    for d in dosyalar:
        with open(VERI / d, "rb") as f:
            s = pickle.load(f, encoding="bytes")
        X.append(s[b"data"].reshape(-1, 3, 32, 32))
        Y += s[b"labels"]
    return torch.tensor(np.concatenate(X)), torch.tensor(Y)


Xtr8, Ytr = yukle([f"data_batch_{i}" for i in range(1, 6)])
Xte8, Yte = yukle(["test_batch"])
Xtr8, Ytr, Xte8, Yte = Xtr8.to(CIHAZ), Ytr.to(CIHAZ), Xte8.to(CIHAZ), Yte.to(CIHAZ)
ORT = torch.tensor([0.4914, 0.4822, 0.4465], device=CIHAZ).view(1, 3, 1, 1)
SS = torch.tensor([0.2470, 0.2435, 0.2616], device=CIHAZ).view(1, 3, 1, 1)


def norm(x8):
    return (x8.float() / 255 - ORT) / SS


Xte = norm(Xte8)
print(f"eğitim {tuple(Xtr8.shape)}  test {tuple(Xte.shape)}")


def resnet18_cifar():
    m = torchvision.models.resnet18(num_classes=10)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)            # 32x32 için 3x3, adım 1
    m.maxpool = nn.Identity()
    return m


def artir(x, gen):
    """4 piksel dolgu + rastgele 32x32 kırpma + yatay çevirme (GPU'da)."""
    B = x.shape[0]
    xp = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (B,), device=CIHAZ, generator=gen)
    j = torch.randint(0, 9, (B,), device=CIHAZ, generator=gen)
    ar = torch.arange(32, device=CIHAZ)
    sat = (i[:, None] + ar)[:, None, :, None]
    sut = (j[:, None] + ar)[:, None, None, :]
    x = xp[torch.arange(B, device=CIHAZ)[:, None, None, None],
           torch.arange(3, device=CIHAZ)[None, :, None, None], sat, sut]
    cevir = torch.rand(B, device=CIHAZ, generator=gen) < 0.5
    return torch.where(cevir[:, None, None, None], x.flip(3), x)


@torch.no_grad()
def cikti_al(model, X=None, bs=1000):
    X = Xte if X is None else X
    model.eval()
    return torch.cat([model(X[k:k + bs]) for k in range(0, len(X), bs)])


def dogruluk(logit, Y=None):
    Y = Yte if Y is None else Y
    return 100.0 * (logit.argmax(1) == Y).float().mean().item()


def egit(epoch=15, bs=256, lr=0.1):
    torch.manual_seed(0)
    gen = torch.Generator(device=CIHAZ).manual_seed(0)
    model = resnet18_cifar().to(CIHAZ).to(memory_format=torch.channels_last)
    karar = [p for p in model.parameters() if p.ndim >= 2]
    diger = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.SGD([{"params": karar, "weight_decay": 5e-4},
                           {"params": diger, "weight_decay": 0.0}], lr=lr, momentum=0.9, nesterov=True)
    adim = len(Xtr8) // bs
    toplam = epoch * adim
    cizelge = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=toplam, pct_start=0.15)
    bas = time.time()
    for ep in range(epoch):
        model.train()
        sira = torch.randperm(len(Xtr8), device=CIHAZ, generator=gen)
        tk = 0.0
        for k in range(adim):
            idx = sira[k * bs:(k + 1) * bs]
            xb = artir(norm(Xtr8[idx]), gen).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                kayip = F.cross_entropy(model(xb), Ytr[idx])
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
            cizelge.step()
            tk += kayip.item()
        if ep % 5 == 4 or ep == epoch - 1:
            print(f"  epoch {ep + 1:2d} kayıp={tk / adim:.4f} test doğruluğu={dogruluk(cikti_al(model)):.2f}% "
                  f"süre={time.time() - bas:.0f} s")
    return model.to(memory_format=torch.contiguous_format)


if AGIRLIK.exists() and "--egit" not in sys.argv:
    model = resnet18_cifar().to(CIHAZ)
    model.load_state_dict(torch.load(AGIRLIK, map_location=CIHAZ))
    print(f"ağırlık yüklendi: {AGIRLIK.name}")
else:
    model = egit()
    AGIRLIK.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), AGIRLIK)
model.eval()
Z32 = cikti_al(model)
ACC32 = dogruluk(Z32)
print(f"FP32 test doğruluğu: {ACC32:.2f}%  (10 000 görüntü; standart hata ~{np.sqrt(ACC32 * (100 - ACC32) / 1e4):.2f} puan)")


def sqnr(z, z0=None):
    z0 = Z32 if z0 is None else z0
    return 10 * torch.log10((z0 ** 2).sum() / ((z0 - z) ** 2).sum()).item()


# =============================================================== 3. BN katlama
print("\n=== 3. BatchNorm katlama ===")


def bn_katla(conv, bn):
    """W' = gamma W / sigma, b' = beta + gamma (b - mu) / sigma; sigma = sqrt(var + eps)."""
    sigma = torch.sqrt(bn.running_var + bn.eps)
    k = bn.weight / sigma                                       # kanal başına çarpan gamma/sigma
    yeni = copy.deepcopy(conv)
    yeni.weight = nn.Parameter(conv.weight.detach() * k.view(-1, 1, 1, 1))
    b0 = conv.bias.detach() if conv.bias is not None else torch.zeros_like(bn.running_mean)
    yeni.bias = nn.Parameter(bn.bias.detach() + k * (b0 - bn.running_mean))
    return yeni


def modeli_katla(m):
    m = copy.deepcopy(m).eval()
    m.conv1, m.bn1 = bn_katla(m.conv1, m.bn1), nn.Identity()
    for kat in (m.layer1, m.layer2, m.layer3, m.layer4):
        for blok in kat:
            blok.conv1, blok.bn1 = bn_katla(blok.conv1, blok.bn1), nn.Identity()
            blok.conv2, blok.bn2 = bn_katla(blok.conv2, blok.bn2), nn.Identity()
            if blok.downsample is not None:
                blok.downsample = nn.Sequential(bn_katla(blok.downsample[0], blok.downsample[1]))
    return m


from torch.nn.utils.fusion import fuse_conv_bn_eval  # noqa: E402

c_bizim = bn_katla(model.layer2[0].conv1, model.layer2[0].bn1)
c_torch = fuse_conv_bn_eval(copy.deepcopy(model.layer2[0].conv1), copy.deepcopy(model.layer2[0].bn1))
fw = (c_bizim.weight - c_torch.weight).abs().max().item()
fb = (c_bizim.bias - c_torch.bias).abs().max().item()
print(f"layer2.0.conv1: bizim ve fuse_conv_bn_eval farkı W {fw:.1e}, b {fb:.1e} (eşik 1e-6) {gecti(max(fw, fb) < 1e-6)}")
katli = modeli_katla(model)
Zk = cikti_al(katli)
fark = (Zk - Z32).abs().max().item()
n_bn = sum(isinstance(t, nn.BatchNorm2d) for t in model.modules())
print(f"katlanmış model: BN sayısı {n_bn} -> {sum(isinstance(t, nn.BatchNorm2d) for t in katli.modules())}, "
      f"logit en büyük farkı {fark:.2e} (eşik 1e-3) {gecti(fark < 1e-3)}, doğruluk {dogruluk(Zk):.2f}%")
oran = []
for ad, t in katli.named_modules():
    if isinstance(t, nn.Conv2d):
        a = t.weight.detach().abs().amax((1, 2, 3))
        oran.append((ad, (a.max() / a.min()).item()))
oran.sort(key=lambda r: -r[1])
print("katlanmış ağırlıkta kanal absmax oranı (en büyük / en küçük), en yüksek 3: "
      + ", ".join(f"{a} {o:.1f}" for a, o in oran[:3]))
a_once = model.layer1[0].conv1.weight.detach().abs().amax((1, 2, 3))
a_sonra = katli.layer1[0].conv1.weight.detach().abs().amax((1, 2, 3))
print(f"layer1.0.conv1 kanal absmax oranı: katlamadan önce {(a_once.max() / a_once.min()).item():.1f}, "
      f"sonra {(a_sonra.max() / a_sonra.min()).item():.1f}")


# =============================================================== 4. benzetim ve yalnız ağırlık
print("\n=== 4. Nicemleme benzetimi ve yalnız ağırlık nicemleme ===")


def fq_agirlik(W, bit, kanal_basina):
    """Simetrik ağırlık: q in [-(2^(b-1)-1), 2^(b-1)-1], s = max|W| / qmax (kanal başına ya da tek)."""
    qmax = 2 ** (bit - 1) - 1
    if kanal_basina:
        s = W.abs().amax(dim=tuple(range(1, W.ndim)), keepdim=True) / qmax
    else:
        s = W.abs().max() / qmax
    return torch.clamp(torch.round(W / s), -qmax, qmax) * s, s


def fq_aktivasyon(x, p):
    """Afin nicemle-geri nicemle: x^ = s (clamp(round(x/s) + z, qmin, qmax) - z)."""
    return (torch.clamp(torch.round(x / p["s"]) + p["z"], p["qmin"], p["qmax"]) - p["z"]) * p["s"]


# torch karşılıklarıyla denetim
Wt = katli.layer3[1].conv2.weight.detach()
Wb, s_k = fq_agirlik(Wt, 8, True)
Wr = torch.fake_quantize_per_channel_affine(Wt, s_k.flatten(), torch.zeros(Wt.shape[0], dtype=torch.int32,
                                            device=CIHAZ), 0, -127, 127)
xa = torch.relu(torch.randn(4096, device=CIHAZ)) * 3
pa = {"s": 6.0 / 255, "z": 0.0, "qmin": 0, "qmax": 255}
xr = torch.fake_quantize_per_tensor_affine(xa, 6.0 / 255, 0, 0, 255)
d1 = (Wb - Wr).abs().max().item()
d2 = (fq_aktivasyon(xa, pa) - xr).abs().max().item()
print(f"fq_agirlik - fake_quantize_per_channel_affine en büyük fark {d1:.1e}; "
      f"fq_aktivasyon - fake_quantize_per_tensor_affine {d2:.1e} (eşik: s'nin %1'i) "
      f"{gecti(d1 < 0.01 * s_k.min().item() and d2 < 0.01 * 6 / 255)}")


class Benzetim:
    """Katlanmış modelde Conv/Linear girdilerine Q/DQ koyar (Wu ve ark. 2020 §4: hesap katmanının girdileri)."""

    def __init__(self, m):
        self.m = m
        self.kat = [(a, t) for a, t in m.named_modules() if isinstance(t, (nn.Conv2d, nn.Linear))]
        self.ad = [a for a, _ in self.kat]
        self.W0 = {a: t.weight.detach().clone() for a, t in self.kat}
        self.kip, self.aq, self.fp16, self.ist = "kapali", {}, set(), {}
        for a, t in self.kat:
            t.register_forward_pre_hook(self._kanca(a))

    def _kanca(self, a):
        def f(_, args):
            x = args[0]
            if self.kip == "minmax":
                d = self.ist.setdefault(a, {"amax": 0.0, "min": 0.0, "max": 0.0})
                d["amax"] = max(d["amax"], x.abs().max().item())
                d["min"], d["max"] = min(d["min"], x.min().item()), max(d["max"], x.max().item())
            elif self.kip == "hist":
                d = self.ist[a]
                h = torch.histc(x.abs().float(), bins=2048, min=0.0, max=d["amax"]).double().cpu().numpy()
                d["hist"] = d.get("hist", 0) + h
            elif self.kip == "nicemle":
                if a in self.fp16:
                    return (x.half().float(),)
                p = self.aq.get(a)
                if p is None:
                    return None
                if p == "dinamik":                              # görüntü başına çalışma anında min-max
                    lo = torch.clamp(x.amin(dim=tuple(range(1, x.ndim)), keepdim=True), max=0)
                    hi = torch.clamp(x.amax(dim=tuple(range(1, x.ndim)), keepdim=True), min=1e-8)
                    s = (hi - lo) / 255
                    return (fq_aktivasyon(x, {"s": s, "z": torch.round(-lo / s), "qmin": 0, "qmax": 255}),)
                return (fq_aktivasyon(x, p),)
            return None
        return f

    def agirlik(self, bit=None, kanal_basina=True, katmanlar=None):
        for a, t in self.kat:
            W0 = self.W0[a]
            if a in self.fp16:
                t.weight.data = W0.half().float()
            elif bit is None or (katmanlar is not None and a not in katmanlar):
                t.weight.data = W0.clone()
            else:
                t.weight.data = fq_agirlik(W0, bit, kanal_basina)[0]

    @torch.no_grad()
    def kalibre(self, Xc, bs=256):
        self.ist = {}
        for kip in ("minmax", "hist"):
            self.kip = kip
            for k in range(0, len(Xc), bs):
                self.m(Xc[k:k + bs])
        self.kip = "kapali"

    def calistir(self, X=None):
        self.kip = "nicemle"
        z = cikti_al(self.m, X)
        self.kip = "kapali"
        return z


def esik(d, yontem, bit, simetrik=False):
    """|x| histogramından kırpma eşiği T. nq: [0, T] aralığına düşen nicem düzeyi sayısı."""
    h, amax = d["hist"], d["amax"]
    w = amax / len(h)
    isaretli = d["min"] < 0
    nq = 2 ** (bit - 1) if (isaretli or simetrik) else 2 ** bit
    if yontem == "minmax":
        return amax
    if yontem.startswith("p"):                                  # yüzdelik, örn. p99.99
        cdf = np.cumsum(h) / h.sum()
        k = int(np.searchsorted(cdf, float(yontem[1:]) / 100))
        return (k + 1) * w
    if yontem in ("kl", "kl0"):
        if yontem == "kl0":                                     # sıfır tepesi düzeltmesi: h_0 := h_1
            h = h.copy()
            h[0] = h[1]
        kl = [kl_aday(h, i, nq)[0] for i in range(nq, len(h) + 1)]
        return (nq + int(np.argmin(kl))) * w
    if yontem == "mse":                                         # kutu merkezleriyle beklenen kare hata
        c = (np.arange(len(h)) + 0.5) * w
        T = np.arange(1, len(h) + 1)[:, None] * w
        s = T / (nq - 1)
        hata = ((c[None, :] - np.clip(np.round(c[None, :] / s), 0, nq - 1) * s) ** 2 * h[None, :]).sum(1)
        return float(T[int(np.argmin(hata)), 0])
    raise ValueError(yontem)


def akt_param(d, T, bit, simetrik=False):
    if simetrik:
        qm = 2 ** (bit - 1) - 1
        return {"s": T / qm, "z": 0.0, "qmin": -qm, "qmax": qm}
    lo, hi = max(d["min"], -T), min(d["max"], T)
    lo = min(lo, 0.0)                                           # gerçel 0 aralıkta kalsın
    L = 2 ** bit - 1
    s = max(hi - lo, 1e-8) / L
    z = float(np.clip(np.round(-lo / s), 0, L))
    return {"s": s, "z": z, "qmin": 0, "qmax": L}


def aktivasyon_kur(B, yontem, bit, simetrik=False, katmanlar=None):
    B.aq = {}
    for a in B.ad:
        if katmanlar is not None and a not in katmanlar:
            continue
        if yontem == "dinamik":
            B.aq[a] = "dinamik"
            continue
        d = B.ist[a]
        B.aq[a] = akt_param(d, esik(d, yontem, bit, simetrik), bit, simetrik)


B = Benzetim(copy.deepcopy(katli))
print(f"nicemlenen katman sayısı: {len(B.ad)} (evrişim + fc); ilk: {B.ad[0]}, son: {B.ad[-1]}")
print(f"{'yalnız ağırlık':24s} {'doğruluk':>9s} {'logit SQNR (dB)':>16s}")
for bit in (8, 4):
    for kb in (False, True):
        B.agirlik(bit, kb)
        z = B.calistir()
        print(f"W{bit} {'kanal başına' if kb else 'tensör başına':20s} {dogruluk(z):8.2f}% {sqnr(z):15.2f}")
B.agirlik(None)

# =============================================================== 5. füzyon ve ReLU
print("\n=== 5. Füzyon: nicemleyiciyi ReLU'dan önce mi sonra mı koymalı? ===")
with torch.no_grad():
    yakala = {}
    # clone(): torchvision bloğundaki ReLU yerinde (inplace) çalışır ve tensörü değiştirir
    hk = katli.layer2[0].conv1.register_forward_hook(lambda m, i, o: yakala.__setitem__("o", o.clone()))
    katli(Xte[:256])
    hk.remove()
on = yakala["o"]                                                # Conv+BN (katlı) çıktısı, ReLU öncesi
sonra = torch.relu(on)
for ad, t, lo in (("ReLU öncesi (işaretli)", on, on.min().item()), ("ReLU sonrası (füzyon)", sonra, 0.0)):
    hi = t.max().item()
    s = (hi - lo) / 255
    p = {"s": s, "z": round(-lo / s), "qmin": 0, "qmax": 255}
    xh = torch.relu(fq_aktivasyon(t, p))                         # her iki durumda da sonuç ReLU'dan geçer
    print(f"{ad:24s} aralık [{lo:7.3f}, {hi:6.3f}] s={s:.5f}  ReLU sonrası SQNR={10 * torch.log10((sonra ** 2).sum() / ((sonra - xh) ** 2).sum()).item():6.2f} dB")

# =============================================================== 6. kalibrasyon yöntemleri
print("\n=== 6. Kalibrasyon yöntemleri (512 eğitim görüntüsü) ===")
g = torch.Generator(device="cpu").manual_seed(1)
kal_idx = torch.randperm(len(Xtr8), generator=g)[:512].to(CIHAZ)
Xkal = norm(Xtr8[kal_idx])
t0 = time.time()
B.kalibre(Xkal)
print(f"histogram toplama: {time.time() - t0:.2f} s; 2048 kutu, |x| üzerinde")
YONT = ["minmax", "p99.9", "p99.99", "p99.999", "kl", "kl0", "mse"]
ornek = "layer3.0.conv2"
d = B.ist[ornek]
for bit in (8,):
    t0 = time.time()
    es = {y: esik(d, y, bit) for y in YONT}
    print(f"{ornek} girdisi: amax={d['amax']:.3f}, eşikler: " + ", ".join(f"{y}={v:.3f}" for y, v in es.items())
          + f"  (süre {time.time() - t0:.2f} s)")
    for y in ("kl", "kl0"):
        print(f"  {y}: ölçek oranı min-max / {y} = {es['minmax'] / es[y]:.2f}; eşik kutusu i = "
              f"{int(round(es[y] / (d['amax'] / 2048)))}; eşiğin dışında kalan değer oranı = "
              f"{d['hist'][int(round(es[y] / (d['amax'] / 2048))):].sum() / d['hist'].sum() * 100:.4f}%")
    print(f"  sıfır kutusundaki kütle h_0/toplam = {d['hist'][0] / d['hist'].sum():.4f}; "
          f"h_1/toplam = {d['hist'][1] / d['hist'].sum():.5f}")
    sifir = [B.ist[a]["hist"][0] / B.ist[a]["hist"].sum() for a in B.ad]
    print(f"  21 katmanda sıfır kutusu payı: en az {min(sifir):.3f} ({B.ad[int(np.argmin(sifir))]}), "
          f"en çok {max(sifir):.3f} ({B.ad[int(np.argmax(sifir))]})")

SONUC = {}
print(f"{'aktivasyon':22s} " + " ".join(f"{'W8A' + str(b):>16s}" for b in (8, 6, 4)))
B.agirlik(8, True)
for sim in (False, True):
    for y in YONT + (["dinamik"] if not sim else []):
        satir = []
        for bit in (8, 6, 4):
            if y == "dinamik" and bit != 8:
                satir.append(f"{'-':>16s}")
                continue
            aktivasyon_kur(B, y, bit, sim)
            z = B.calistir()
            SONUC[(y, sim, bit)] = (dogruluk(z), sqnr(z))
            satir.append(f"{dogruluk(z):6.2f}% {sqnr(z):6.2f}dB")
        print(f"{y + (' sim' if sim else ' asim'):22s} " + " ".join(satir))
for y in ("minmax", "kl", "kl0", "mse"):
    a8 = SONUC[(y, False, 8)][0]
    print(f"W8A8 {y:6s} asimetrik doğruluk kaybı {ACC32 - a8:5.2f} puan (eşik 1 puan) {gecti(ACC32 - a8 < 1)}")

# Şekil 1: histogram ve eşikler; KL ve MSE eğrisi
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
h = d["hist"]
w = d["amax"] / len(h)
ax[0].bar(np.arange(len(h)) * w, h, width=w, color="#4c72b0", lw=0)
ax[0].set_yscale("log")
renk = {"minmax": "k", "p99.99": "#dd8452", "kl": "#c44e52", "kl0": "#8172b3", "mse": "#55a868"}
for y, r in renk.items():
    ax[0].axvline(es[y], color=r, ls="--", lw=1.4, label=f"{y}: {es[y]:.2f}")
ax[0].set_xlabel("|x| (layer3.0.conv2 girdisi)")
ax[0].set_ylabel("sayım (log)")
ax[0].legend()
ax[0].set_title("Aktivasyon histogramı ve eşikler (A8)")
nq = 256
kl = np.array([kl_aday(h, i, nq)[0] for i in range(nq, len(h) + 1)])
h0 = h.copy()
h0[0] = h0[1]
kl0 = np.array([kl_aday(h0, i, nq)[0] for i in range(nq, len(h) + 1)])
Tx = np.arange(nq, len(h) + 1) * w
c = (np.arange(len(h)) + 0.5) * w
ms = []
for T in Tx:
    s = T / (nq - 1)
    ms.append(((c - np.clip(np.round(c / s), 0, nq - 1) * s) ** 2 * h).sum() / h.sum())
ax[1].plot(Tx, kl, color="#c44e52", label="KL (ham)")
ax[1].plot(Tx, kl0, color="#8172b3", label="KL (h0 := h1)")
ax[1].legend(loc="upper center")
ax[1].set_xlabel("aday eşik T")
ax[1].set_ylabel("KL", color="#c44e52")
ax2 = ax[1].twinx()
ax2.plot(Tx, ms, color="#55a868", label="MSE")
ax2.set_ylabel("ortalama kare hata", color="#55a868")
ax2.set_yscale("log")
ax[1].axvline(es["kl"], color="#c44e52", ls="--", lw=1)
ax[1].axvline(es["kl0"], color="#8172b3", ls="--", lw=1)
ax[1].axvline(es["mse"], color="#55a868", ls=":", lw=1)
ax[1].set_title("Aday eşiğe göre KL ve MSE")
fig.tight_layout()
fig.savefig(CIKTI / "0007_histogram_esikler.png", dpi=130)
plt.close(fig)

# =============================================================== 7. aykırı değerli kalibrasyon
print("\n=== 7. Kalibrasyon kümesinde tek bozuk kare ===")
bozuk = (Xtr8[kal_idx[:1]].float() - ORT) / SS                  # /255 unutulmuş ön işleme
Xkal_b = torch.cat([Xkal, bozuk])
print(f"bozuk karenin girdi aralığı [{bozuk.min().item():.1f}, {bozuk.max().item():.1f}], "
      f"normal kalibrasyon [{Xkal.min().item():.2f}, {Xkal.max().item():.2f}]")
B2 = Benzetim(copy.deepcopy(katli))
B2.kalibre(Xkal_b)
B2.agirlik(8, True)
print(f"{'yöntem':10s} {'temiz A8':>9s} {'bozuk A8':>9s} {'temiz A6':>9s} {'bozuk A6':>9s}  {ornek} eşik temiz -> bozuk")
for y in ("minmax", "p99.99", "p99.999", "kl", "kl0", "mse"):
    sat = []
    for bit in (8, 6):
        aktivasyon_kur(B2, y, bit)
        sat.append((SONUC[(y, False, bit)][0], dogruluk(B2.calistir())))
    print(f"{y:10s} {sat[0][0]:8.2f}% {sat[0][1]:8.2f}% {sat[1][0]:8.2f}% {sat[1][1]:8.2f}%  "
          f"{esik(B.ist[ornek], y, 8):.3f} -> {esik(B2.ist[ornek], y, 8):.3f}")
del B2

# =============================================================== 8. kalibrasyon kümesi
print("\n=== 8. Kalibrasyon kümesi: boyut, temsil gücü, video kareleri ===")


def kume_dene(Xc, yontemler=("minmax", "p99.99", "kl0"), bitler=(8, 4)):
    Bk = Benzetim(copy.deepcopy(katli))
    Bk.kalibre(Xc)
    Bk.agirlik(8, True)
    r = {}
    for y in yontemler:
        for bit in bitler:
            aktivasyon_kur(Bk, y, bit)
            r[(y, bit)] = dogruluk(Bk.calistir())
    return r


boyut_sonuc = {}
print(f"{'boyut':>6s} " + " ".join(f"{y + ' A' + str(b):>14s}" for y in ("minmax", "p99.99", "kl0") for b in (8, 4))
      + "   (3 tohum: ortalama ± std)")
for n in (8, 32, 128, 512, 2048):
    tum = []
    for tohum in range(3):
        gg = torch.Generator(device="cpu").manual_seed(100 + tohum)
        ix = torch.randperm(len(Xtr8), generator=gg)[:n].to(CIHAZ)
        tum.append(kume_dene(norm(Xtr8[ix])))
    anah = [(y, b) for y in ("minmax", "p99.99", "kl0") for b in (8, 4)]
    boyut_sonuc[n] = {k: (np.mean([t[k] for t in tum]), np.std([t[k] for t in tum])) for k in anah}
    print(f"{n:6d} " + " ".join(f"{boyut_sonuc[n][k][0]:7.2f}±{boyut_sonuc[n][k][1]:4.2f}" for k in anah))

# temsil gücü: tek sınıf ve video benzetimi
sinif0 = torch.nonzero(Ytr == 0).flatten()[:256]               # yalnız "uçak"
gv = torch.Generator(device=CIHAZ).manual_seed(7)
taban = torch.randperm(len(Xtr8), device=CIHAZ, generator=gv)[:64]   # 64 sahne (klip)
kareler = []
for t in range(64):                                             # klip başına 64 kare: kayma + parlaklık
    xs = torch.roll(Xtr8[taban].float(), shifts=(t // 16, t // 8), dims=(2, 3))
    kareler.append((xs * (0.9 + 0.2 * np.sin(2 * np.pi * t / 64))).clamp(0, 255))
video = torch.stack(kareler, 1).reshape(-1, 3, 32, 32)          # sıra: klip 0 kare 0..63, klip 1 ...
vnorm = lambda v: (v / 255 - ORT) / SS                          # noqa: E731
secim = {
    "rastgele 256 (eğitim)": norm(Xtr8[kal_idx[:256]]),
    "tek sınıf 256 (uçak)": norm(Xtr8[sinif0]),
    "video ardışık 256 kare": vnorm(video[:256]),
    "video adımlı 256 kare": vnorm(video[::16]),
}
print(f"{'kalibrasyon kümesi':26s} {'sahne':>5s} " + " ".join(f"{y + ' A' + str(b):>11s}" for y in ("minmax", "kl0") for b in (8, 4)))
for ad, Xc in secim.items():
    sahne = {"rastgele 256 (eğitim)": 256, "tek sınıf 256 (uçak)": 256,
             "video ardışık 256 kare": 4, "video adımlı 256 kare": 64}[ad]
    r = kume_dene(Xc, ("minmax", "kl0"))
    print(f"{ad:26s} {sahne:5d} " + " ".join(f"{r[(y, b)]:10.2f}%" for y in ("minmax", "kl0") for b in (8, 4)))

# =============================================================== 9. duyarlılık
print("\n=== 9. Katman başına duyarlılık (yalnız o katman nicemli, kl0, asimetrik) ===")
duy = []
for a in B.ad:
    B.fp16 = set()
    sat = [a]
    for bit in (8, 4):
        B.agirlik(bit, True, katmanlar={a})
        aktivasyon_kur(B, "kl0", bit, katmanlar={a})
        z = B.calistir()
        sat += [dogruluk(z), sqnr(z)]
    duy.append(sat)
print(f"{'katman':24s} {'W8A8 doğr.':>10s} {'SQNR':>7s} {'W4A4 doğr.':>10s} {'SQNR':>7s}")
for a, d8, s8, d4, s4 in duy:
    print(f"{a:24s} {d8:9.2f}% {s8:7.2f} {d4:9.2f}% {s4:7.2f}")
sira = sorted(duy, key=lambda r: r[4])                          # W4A4 SQNR'ı en düşük = en hassas
print("en hassas 5 katman (W4A4 logit SQNR'a göre): " + ", ".join(r[0] for r in sira[:5]))

print("\nKısmi nicemleme: bütün model W4A4 (kanal başına ağırlık, kl0), en hassas k katman FP16")
kismi = []
for k in range(0, 8):
    B.fp16 = {r[0] for r in sira[:k]}
    B.agirlik(4, True)
    aktivasyon_kur(B, "kl0", 4)
    z = B.calistir()
    kismi.append((k, dogruluk(z), sqnr(z)))
    print(f"  k={k} FP16 katman: {', '.join(r[0] for r in sira[:k]) or '-':60s} doğruluk {dogruluk(z):6.2f}%  SQNR {sqnr(z):6.2f} dB")
B.fp16 = set()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [2.2, 1]})
xs = np.arange(len(duy))
ax[0].bar(xs - 0.2, [r[2] for r in duy], 0.4, label="W8A8", color="#4c72b0")
ax[0].bar(xs + 0.2, [r[4] for r in duy], 0.4, label="W4A4", color="#c44e52")
ax[0].set_xticks(xs, [r[0].replace("layer", "L").replace(".downsample.0", ".ds") for r in duy], rotation=70, fontsize=8)
ax[0].set_ylabel("logit SQNR (dB), yalnız bu katman nicemli")
ax[0].legend()
ax[0].set_title("Katman başına duyarlılık (düşük SQNR = hassas)")
ax[1].plot([k for k, _, _ in kismi], [a for _, a, _ in kismi], "o-", color="#c44e52", label="W4A4 + k katman FP16")
ax[1].axhline(ACC32, color="k", ls="--", lw=1, label=f"FP32 {ACC32:.2f}%")
ax[1].set_xlabel("FP16'da bırakılan en hassas katman sayısı k")
ax[1].set_ylabel("test doğruluğu (%)")
ax[1].legend()
ax[1].set_title("Kısmi nicemleme")
fig.tight_layout()
fig.savefig(CIKTI / "0007_duyarlilik.png", dpi=130)
plt.close(fig)

# =============================================================== 10. PT2E
print("\n=== 10. PT2E akışı (torch.export + torchao.quantization.pt2e) ===")
import logging  # noqa: E402
logging.disable(logging.WARNING)                                # torchao içe aktarımındaki uyarı satırlarını sustur
import torchao  # noqa: E402
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e  # noqa: E402
from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import (  # noqa: E402
    X86InductorQuantizer, get_default_x86_inductor_quantization_config)
from torchao.quantization.pt2e import MinMaxObserver  # noqa: E402
from torchao.quantization.pt2e.quantizer import QuantizationSpec  # noqa: E402

print(f"torchao {torchao.__version__}; torch.ao.quantization.quantize_pt2e var mı: "
      f"{hasattr(torch.ao.quantization, 'quantize_pt2e')}")
n_pt = 2000                                                     # CPU'da değerlendirme: ilk 2000 test görüntüsü
Xte_c, Yte_c = Xte[:n_pt].cpu(), Yte[:n_pt].cpu()


def blok_ileri(self, x):
    """BasicBlock.forward ile aynı hesap; tek ReLU modülü yerine iki ayrı modül."""
    o = self.relu1(self.bn1(self.conv1(x)))
    o = self.bn2(self.conv2(o))
    k = x if self.downsample is None else self.downsample(x)
    return self.relu2(o + k)


m_cpu = copy.deepcopy(model).cpu().eval()
for kat in (m_cpu.layer1, m_cpu.layer2, m_cpu.layer3, m_cpu.layer4):
    for blok in kat:                                            # X86 nicemleyicisi Conv+Add+ReLU örüntüsünü
        blok.relu1, blok.relu2 = nn.ReLU(), nn.ReLU()           # modül kaynağına göre arar; paylaşılan ReLU
        blok.forward = types.MethodType(blok_ileri, blok)       # iki çıkışlı bölüm verir ve hata atar
with torch.no_grad():
    Z32_c = m_cpu(Xte_c)


def pt2e_calistir(ayar, ad):
    t0 = time.time()
    ep = torch.export.export(copy.deepcopy(m_cpu), (Xte_c[:4],),                  # yığın boyutu dinamik
                             dynamic_shapes=({0: torch.export.Dim("b", min=2, max=4096)},)).module()
    nq = X86InductorQuantizer().set_global(ayar)
    hazir = prepare_pt2e(ep, nq)                                # gözlemciler eklenir, BN katlanır
    with torch.no_grad():
        for k in range(0, 512, 128):
            hazir(Xkal[k:k + 128].cpu())                        # kalibrasyon: 512 görüntü
    son = convert_pt2e(hazir)                                    # gözlemci -> quantize/dequantize düğümü
    with torch.no_grad():
        z = torch.cat([son(Xte_c[k:k + 500]) for k in range(0, n_pt, 500)])
    say = {}
    for n in son.graph.nodes:
        if n.op == "call_function":
            k = str(n.target).split(".")[-2] if "." in str(n.target) else str(n.target)
            if any(t in k for t in ("quantize", "conv", "linear", "batch_norm", "choose_qparams")):
                say[k] = say.get(k, 0) + 1
    print(f"{ad:30s} doğruluk {dogruluk(z, Yte_c):6.2f}% (FP32 {dogruluk(Z32_c, Yte_c):.2f}%), "
          f"logit SQNR {sqnr(z, Z32_c):6.2f} dB, süre {time.time() - t0:5.1f} s")
    print(f"{'':30s} düğümler: {dict(sorted(say.items()))}")
    return son


pt2e_calistir(get_default_x86_inductor_quantization_config(), "statik (HistogramObserver)")
var = get_default_x86_inductor_quantization_config()
mm = QuantizationSpec(dtype=torch.uint8, quant_min=0, quant_max=255, qscheme=torch.per_tensor_affine,
                      is_dynamic=False, observer_or_fake_quant_ctr=MinMaxObserver.with_args(eps=2 ** -12))
var_mm = type(var)(mm, mm, var.weight, var.bias, var.is_qat)
pt2e_calistir(var_mm, "statik (MinMaxObserver)")
pt2e_calistir(get_default_x86_inductor_quantization_config(is_dynamic=True), "dinamik (PlaceholderObserver)")
# Bizim benzetimimizin aynı 2000 görüntüdeki karşılığı
B.agirlik(8, True)
for y in ("minmax", "mse", "kl0"):
    aktivasyon_kur(B, y, 8)
    zb = B.calistir(Xte[:n_pt])
    print(f"{'bizim benzetim W8A8 ' + y:30s} doğruluk {dogruluk(zb, Yte[:n_pt]):6.2f}%, "
          f"logit SQNR {sqnr(zb, Z32[:n_pt]):6.2f} dB")
print(f"\ntepe GPU belleği: {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB")
