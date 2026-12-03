"""Ders 0030 — Üretimde izleme, veri kayması ve veri merkezli YZ.

CIFAR-10 üzerinde BatchNorm'lu küçük bir CNN eğitilir; "üretim" akışı test kümesinden, kayma ise
piksel uzayında enjekte edilerek (parlaklık, bulanıklık, gece, lens lekesi, görüş açısı) üretilir.
Ağ portu açılmaz, MLflow/Grafana sunucusu çalışmaz. GPU: yalnız eğitim ve çıkarım (gpu_calistir.py).

Bölümler (çıktıda numaralı):
  1  referans model (CIFAR-10, BatchNorm'lu CNN)
  2  elle örnekler: PSI, KS, MMD, güvenli öğrenme (confident learning); kodla doğrulama
  3  Prometheus ölçüm türleri: sayaç, gösterge, histogram; histogram_quantile elle
  4  kayma tablosu: doğruluk ve vekil metrikler (PSI, KS, MMD) birlikte
  5  etiket kayması ve kavram kayması: girdi izlemenin kör noktası
  6  pencere boyutu ve eşik: boş (kayma yok) pencerelerde yanlış alarm
  7  alarm zamanı: kayma enjekte et, gecikmeyi ölç
  8  çoklu test: 64 gömme boyutunda yanlış alarm oranı
  9  Evidently ile kayma raporu
  10 müdahale: BatchNorm yeniden hesaplama, sözde etiket, etiketleme bütçesi
  11 cleanlab ile etiket hatası adayları
  12 yeniden eğitim tetiği: alarm ile gerçek gerileme

Çalıştırma:
  python araclar\\gpu_calistir.py asama-8\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-8\\kod\\0030_izleme_kayma.py > asama-8\\kod\\cikti\\0030_cikti.txt
"""
import copy
import math
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
CIFAR = KOD.parents[1] / "asama-5" / "veri" / "cifar-10-batches-py"
DEV = "cuda"
TOHUM = 30
SINIFLAR = ["ucak", "otomobil", "kus", "kedi", "geyik", "kopek", "kurbaga", "at", "gemi", "kamyon"]
T0 = time.time()
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def bas(no, baslik):
    print(f"\n=== {no}  {baslik} ===")


# ------------------------------------------------------------------ veri ve model
def cifar_yukle():
    xs, ys = [], []
    for i in range(1, 6):
        with open(CIFAR / f"data_batch_{i}", "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs.append(d[b"data"])
        ys += d[b"labels"]
    with open(CIFAR / "test_batch", "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = np.concatenate(xs).reshape(-1, 3, 32, 32)
    xt = d[b"data"].reshape(-1, 3, 32, 32)
    return x, np.array(ys), xt, np.array(d[b"labels"])


def gpu(a):
    return torch.from_numpy(a).to(DEV)


class Ag(nn.Module):
    """BatchNorm'lu küçük CNN. Girdi [0,1] piksel; normalizasyon modelin içinde."""

    def __init__(self):
        super().__init__()

        def blok(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.gov = nn.Sequential(blok(3, 48), blok(48, 48), nn.MaxPool2d(2), blok(48, 96), blok(96, 96),
                                 nn.MaxPool2d(2), blok(96, 192), blok(192, 192), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.gom = nn.Sequential(nn.Linear(192, 64), nn.ReLU())
        self.cik = nn.Linear(64, 10)
        self.register_buffer("ort", torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1))

    def forward(self, x, gom=False):
        z = self.gom(self.gov((x - self.ort) / self.std))
        l = self.cik(z)
        return (l, z) if gom else l


def artir(xb):
    """Ters çevirme (örnek başına) + tek rastgele kaydırma (parti başına)."""
    ters = torch.rand(len(xb), device=xb.device) < 0.5
    xb = torch.where(ters.view(-1, 1, 1, 1), xb.flip(3), xb)
    dy, dx = np.random.randint(-3, 4, 2)
    return torch.roll(xb, shifts=(int(dy), int(dx)), dims=(2, 3))


def egit(x, y, ep, tohum, lr=3e-3, bs=256):
    torch.manual_seed(tohum)
    np.random.seed(tohum)
    m = Ag().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=5e-4)
    n = len(x)
    adim = math.ceil(n / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=ep * adim)
    for _ in range(ep):
        m.train()
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                kayip = F.cross_entropy(m(artir(x[idx])), y[idx])
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
            sch.step()
    return m.eval()


def ince_ayar(model, x, y, ep, tohum, lr=1e-4, bs=128):
    """Mevcut modeli, BatchNorm istatistikleri dondurulmuş (eval kipi), küçük adımlarla yeniden eğitir."""
    torch.manual_seed(tohum)
    np.random.seed(tohum)
    m = copy.deepcopy(model)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(ep):
        m.eval()  # BatchNorm çalışan istatistikleri dondurulur (küçük ve yanlı alt kümeyle bozulmasın)
        perm = torch.randperm(len(x), device=DEV)
        for i in range(0, len(x), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            kayip = F.cross_entropy(m(artir(x[idx])), y[idx])
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
    return m.eval()


@torch.no_grad()
def cikar(model, x, bs=1000):
    model.eval()
    L, Z = [], []
    for i in range(0, len(x), bs):
        l, z = model(x[i:i + bs], True)
        L.append(l.double().cpu())
        Z.append(z.double().cpu())
    return torch.cat(L).numpy(), torch.cat(Z).numpy()


def softmax64(l):
    l = l - l.max(1, keepdims=True)
    e = np.exp(l)
    return e / e.sum(1, keepdims=True)


def dogruluk(model, x, y):
    l, _ = cikar(model, x)
    return float((l.argmax(1) == y.cpu().numpy()).mean())


def bn_yenile(model, x, bs=256):
    """BatchNorm çalışan istatistiklerini hedef veride (etiketsiz) yeniden hesaplar; ağırlıklara dokunmaz."""
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.reset_running_stats()
            mod.momentum = None  # birikimli ortalama
    m.train()
    with torch.no_grad():
        for i in range(0, len(x), bs):
            m(x[i:i + bs])
    return m.eval()


# ------------------------------------------------------------------ kayma enjeksiyonu (piksel uzayı, [0,1])
def parlaklik(x, f):
    return (x * f).clamp(0, 1)


def gauss_cek(sigma):
    r = int(math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    return (k / k.sum()), r


def bulaniklik(x, sigma):
    if sigma <= 0:
        return x
    k, r = gauss_cek(sigma)
    k = k.to(x.device)
    yatay = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    return F.conv2d(F.pad(yatay, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)


def gece(x, tohum=7):
    g = torch.Generator(device=x.device)
    g.manual_seed(tohum)
    gurultu = torch.randn(x.shape, device=x.device, generator=g) * 0.03
    return ((x ** 1.5) * 0.5 + gurultu).clamp(0, 1)


def leke(x):
    """Lens kirlenmesi: (cy,cx) = (20,12) çevresinde Gauss maskeli sis ve bulanıklık."""
    yy, xx = torch.meshgrid(torch.arange(32, device=x.device), torch.arange(32, device=x.device), indexing="ij")
    a = torch.exp(-((yy - 20.0) ** 2 + (xx - 12.0) ** 2) / (2 * 6.0 ** 2)).view(1, 1, 32, 32)
    b = 0.5 * bulaniklik(x, 2.0) + 0.5 * 0.55
    return (1 - 0.8 * a) * x + 0.8 * a * b


def gorus(x, s):
    """Görüş açısı: ortadan s oranında kırp ve 32x32'ye büyüt (kamera yakınlaştı)."""
    c = int(round(32 * s))
    o = (32 - c) // 2
    return F.interpolate(x[:, :, o:o + c, o:o + c], size=32, mode="bilinear", align_corners=False)


KAYMALAR = [
    ("temiz", lambda x: x),
    ("parlaklik 0.8", lambda x: parlaklik(x, 0.8)),
    ("parlaklik 0.6", lambda x: parlaklik(x, 0.6)),
    ("parlaklik 0.4", lambda x: parlaklik(x, 0.4)),
    ("parlaklik 0.2", lambda x: parlaklik(x, 0.2)),
    ("bulaniklik s=0.5", lambda x: bulaniklik(x, 0.5)),
    ("bulaniklik s=1.0", lambda x: bulaniklik(x, 1.0)),
    ("bulaniklik s=1.5", lambda x: bulaniklik(x, 1.5)),
    ("bulaniklik s=2.0", lambda x: bulaniklik(x, 2.0)),
    ("gece", gece),
    ("leke", leke),
    ("gorus 0.85", lambda x: gorus(x, 0.85)),
    ("gorus 0.70", lambda x: gorus(x, 0.70)),
]


def keskinlik(x):
    """log10 Laplace varyansı (gri düzey): bulanıklığın görüntü düzeyi göstergesi."""
    g = x.mean(1, keepdim=True)
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]], device=x.device).view(1, 1, 3, 3)
    v = F.conv2d(g, k).flatten(1).var(1)
    return torch.log10(v + 1e-8).double().cpu().numpy()


def ozellik(model, x):
    l, z = cikar(model, x)
    p = softmax64(l)
    return dict(z=z, p=p, conf=p.max(1), tah=p.argmax(1),
                ent=-(p * np.log(p + 1e-12)).sum(1),
                par=x.mean((1, 2, 3)).double().cpu().numpy(), kes=keskinlik(x))


# ------------------------------------------------------------------ ölçütler
def psi_oranlar(e, a, eps=1e-4):
    e = np.clip(np.asarray(e, float), eps, None)
    a = np.clip(np.asarray(a, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_kur(ref, J=10):
    """Referansın J-nicelik kutularıyla PSI hesaplayan işlev döndürür."""
    kenar = np.unique(np.quantile(ref, np.linspace(0, 1, J + 1)[1:-1]))
    nk = len(kenar) + 1
    e = np.bincount(np.searchsorted(kenar, ref, side="right"), minlength=nk) / len(ref)

    def f(prod):
        a = np.bincount(np.searchsorted(kenar, prod, side="right"), minlength=nk) / len(prod)
        return psi_oranlar(e, a)
    return f


def ks_kur(ref):
    r = np.sort(ref)
    n = len(r)

    def f(x):
        x = np.sort(x)
        m = len(x)
        z = np.concatenate([r, x])
        D = float(np.abs(np.searchsorted(r, z, "right") / n - np.searchsorted(x, z, "right") / m).max())
        ne = n * m / (n + m)
        return D, float(stats.kstwobign.sf(D * math.sqrt(ne)))
    return f


def rbf_K(A, B, h):
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
    return np.exp(-np.maximum(d2, 0) / h)


def mmd2_K(K, m):
    """Yansız MMD^2; K birleşik çekirdek matrisi, ilk m satır X, kalanı Y."""
    n = K.shape[0] - m
    Kxx, Kyy, Kxy = K[:m, :m], K[m:, m:], K[:m, m:]
    return ((Kxx.sum() - np.trace(Kxx)) / (m * (m - 1)) + (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1))
            - 2 * Kxy.mean())


def mmd_test(X, Y, h, perm=200, tohum=0):
    Z = np.concatenate([X, Y])
    K = rbf_K(Z, Z, h)
    m = len(X)
    gozlenen = mmd2_K(K, m)
    rng = np.random.default_rng(tohum)
    say = 0
    for _ in range(perm):
        p = rng.permutation(len(Z))
        say += mmd2_K(K[np.ix_(p, p)], m) >= gozlenen
    return float(gozlenen), (say + 1) / (perm + 1)


def orta_h(Z, tohum=0):
    """Ortanca sezgisi: h = ortanca(||x-y||^2), referans örnek çiftlerinden."""
    d2 = (Z ** 2).sum(1)[:, None] + (Z ** 2).sum(1)[None] - 2 * Z @ Z.T
    iu = np.triu_indices(len(Z), 1)
    return float(np.median(np.maximum(d2[iu], 0)))


# ------------------------------------------------------------------ güvenli öğrenme (elle)
def esikler(y, p):
    return np.array([p[y == j, j].mean() for j in range(p.shape[1])])


def guvenli_ortak(y, p, t):
    """Güvenli ortak dağılım (calibrate=False) ve aday maskesi."""
    C = np.zeros((p.shape[1], p.shape[1]), int)
    aday = np.zeros(len(y), bool)
    for i in range(len(y)):
        uygun = np.where(p[i] >= t)[0]
        if len(uygun) == 0:
            continue
        j = uygun[np.argmax(p[i, uygun])]
        C[y[i], j] += 1
        aday[i] = j != y[i]
    return C, aday


def hist_kuantil(kume, q):
    """Prometheus histogram_quantile: kume = [(le, birikimli sayı), ...], son le = inf. Kova içinde doğrusal."""
    rank = q * kume[-1][1]
    onc_le, onc_c = 0.0, 0.0
    for le, c in kume:
        if c >= rank:
            if math.isinf(le):
                return onc_le
            return onc_le + (le - onc_le) * (rank - onc_c) / (c - onc_c)
        onc_le, onc_c = le, c
    return float("nan")


def kapat(fig, ad):
    fig.tight_layout()
    fig.savefig(CIKTI / ad, dpi=130)
    plt.close(fig)


# ================================================================== 1  model
x_tr_np, y_tr_np, x_te_np, y_te_np = cifar_yukle()
x_all = gpu(x_tr_np).float() / 255
y_all = gpu(y_tr_np).long()
x_te = gpu(x_te_np).float() / 255
y_te = gpu(y_te_np).long()
x_tr, y_tr = x_all[:45000], y_all[:45000]          # eğitim
x_ref, y_ref = x_all[45000:], y_all[45000:]        # referans penceresi: eğitimde görülmeyen 5000
x_A, y_A = x_te[:5000], y_te[:5000]                # üretim havuzu A (akış)
x_B, y_B = x_te[5000:], y_te[5000:]                # havuz B (kalibrasyon ve müdahale)
yA, yB, yR = y_A.cpu().numpy(), y_B.cpu().numpy(), y_ref.cpu().numpy()

bas(1, "referans model: CIFAR-10, BatchNorm'lu CNN (45000 eğitim, 5000 referans, 2x5000 üretim havuzu)")
print(f"python {sys.version.split()[0]}, numpy {np.__version__}, torch {torch.__version__}, "
      f"GPU {torch.cuda.get_device_name(0)}, tohum {TOHUM}")
t = time.time()
model = egit(x_tr, y_tr, ep=12, tohum=TOHUM)
print(f"eğitim 12 epoch, {time.time() - t:.0f} sn")
FR = ozellik(model, x_ref)
FA = {ad: ozellik(model, fn(x_A)) for ad, fn in KAYMALAR}
acc_ref = float((FR["tah"] == yR).mean())
acc_A = {ad: float((FA[ad]["tah"] == yA).mean()) for ad, _ in KAYMALAR}
print(f"doğruluk: referans (5000) {acc_ref:.4f}; havuz A temiz (5000) {acc_A['temiz']:.4f}")
print(f"referans güven: ortalama {FR['conf'].mean():.4f}, ortanca {np.median(FR['conf']):.4f}, "
      f"en küçük {FR['conf'].min():.4f}; tam 1.0 olan: {(FR['conf'] >= 1.0).sum()}")

psi_conf, ks_conf = psi_kur(FR["conf"]), ks_kur(FR["conf"])
psi_par, psi_kes = psi_kur(FR["par"]), psi_kur(FR["kes"])

# ================================================================== 2  elle örnekler
bas(2, "elle örnekler ve kodla doğrulama")
# PSI
e3, a3 = [0.5, 0.3, 0.2], [0.3, 0.3, 0.4]
terim = [(a - e) * math.log(a / e) for e, a in zip(e3, a3)]
kl = lambda p, q: sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))
print("PSI: e = [0.5, 0.3, 0.2], a = [0.3, 0.3, 0.4]")
print("  terimler (a-e)ln(a/e): " + ", ".join(f"{t:.5f}" for t in terim) + f" -> toplam {sum(terim):.5f}; kod {psi_oranlar(e3, a3):.5f}")
print(f"  KL(a||e) + KL(e||a) = {kl(a3, e3):.5f} + {kl(e3, a3):.5f} = {kl(a3, e3) + kl(e3, a3):.5f}")
# KS
xs = np.array([1.2, 2.1, 3.3, 4.0, 5.6])
ys = np.array([2.5, 3.8, 4.5, 5.0, 6.1])
D, p = ks_kur(xs)(ys)
r = stats.ks_2samp(xs, ys, method="asymp")
ex = stats.ks_2samp(xs, ys, method="exact")
lam = math.sqrt(2.5) * D
seri = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
print("KS: x = [1.2, 2.1, 3.3, 4.0, 5.6], y = [2.5, 3.8, 4.5, 5.0, 6.1]")
print(f"  D = {D:.4f}; ne = 2.5; lambda = {lam:.5f}; seri 2*sum = {seri:.5f}")
print(f"  kod (asimptotik) D = {r.statistic:.4f}, p = {r.pvalue:.5f}; benim işlev p = {p:.5f}; kesin p = {ex.pvalue:.5f}")
# MMD
X1, Y1 = np.array([[0.0], [1.0]]), np.array([[2.0], [3.0]])
K1 = rbf_K(np.concatenate([X1, Y1]), np.concatenate([X1, Y1]), h=2.0)
print("MMD: x = [0, 1], y = [2, 3], k(a,b) = exp(-(a-b)^2/2)  (h = 2)")
print(f"  k(0,1) = {K1[0, 1]:.5f}; k(2,3) = {K1[2, 3]:.5f}; çapraz: k(0,2) = {K1[0, 2]:.5f}, k(0,3) = {K1[0, 3]:.5f}, "
      f"k(1,2) = {K1[1, 2]:.5f}, k(1,3) = {K1[1, 3]:.5f}")
print(f"  MMD^2_u = {K1[0, 1]:.5f} + {K1[2, 3]:.5f} - 2*{K1[:2, 2:].mean():.5f} = "
      f"{K1[0, 1] + K1[2, 3] - 2 * K1[:2, 2:].mean():.5f}; kod {mmd2_K(K1, 2):.5f}")
# güvenli öğrenme
y6 = np.array([0, 0, 0, 1, 1, 1])
p1 = np.array([0.1, 0.2, 0.8, 0.9, 0.7, 0.3])
P6 = np.stack([1 - p1, p1], 1)
t6 = esikler(y6, P6)
C6, aday6 = guvenli_ortak(y6, P6, t6)
from cleanlab.count import compute_confident_joint  # noqa: E402
Ccl6 = compute_confident_joint(y6, P6, calibrate=False)
print("güvenli öğrenme: y = [0,0,0,1,1,1], p(sınıf 1) = [0.1,0.2,0.8,0.9,0.7,0.3]")
print(f"  eşikler t0 = {t6[0]:.4f}, t1 = {t6[1]:.4f}; güvenli ortak C = {C6.tolist()}; cleanlab = {Ccl6.tolist()}; "
      f"aday örnekler = {np.where(aday6)[0].tolist()}")

# histogram_quantile elle örneği
hk = [(0.001, 40.0), (0.002, 90.0), (0.005, 99.0), (float("inf"), 100.0)]
print("histogram_quantile: kovalar le = 1, 2, 5 ms, +Inf; birikimli sayılar 40, 90, 99, 100")
print(f"  q = 0.95: rank = 95; kova (2, 5] ms; önceki birikimli 90, kova sayısı 9 -> 2 + 3*(95-90)/9 = {2 + 3 * 5 / 9:.4f} ms; "
      f"kod {hist_kuantil(hk, 0.95) * 1000:.4f} ms")

# ================================================================== 3  Prometheus
bas(3, "Prometheus ölçüm türleri (süreç içi, port açılmaz; Grafana çalıştırılmadı)")
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest  # noqa: E402
reg = CollectorRegistry()
c_kare = Counter("kare", "Islenen kare sayisi", ["kamera"], registry=reg)
c_hata = Counter("hata", "Hata sayisi", ["kamera"], registry=reg)
g_bellek = Gauge("gpu_bellek_mb", "GPU bellek (MB)", registry=reg)
g_psi = Gauge("guven_psi", "Guven PSI (son pencere)", registry=reg)
SOVA = [0.0005, 0.001, 0.0015, 0.002, 0.003, 0.005, 0.01, 0.05]
h_gec = Histogram("cikarim_sure_sn", "Cikarim suresi (sn)", buckets=SOVA, registry=reg)
x1 = x_A[:1]
with torch.no_grad():
    for _ in range(50):
        model(x1)
    torch.cuda.synchronize()
    sureler = []
    for _ in range(500):
        t = time.perf_counter()
        model(x1)
        torch.cuda.synchronize()
        d = time.perf_counter() - t
        sureler.append(d)
        h_gec.observe(d)
        c_kare.labels("cam01").inc()
sureler = np.array(sureler)
g_bellek.set(torch.cuda.memory_allocated() / 2 ** 20)
g_psi.set(psi_conf(FA["parlaklik 0.6"]["conf"][:1000]))
met = generate_latest(reg).decode()
for s in met.splitlines():
    if s.startswith(("kare_total{", "gpu_bellek_mb ", "guven_psi ", "cikarim_sure_sn_bucket", "cikarim_sure_sn_count",
                     "cikarim_sure_sn_sum")):
        print("  " + s)
kume = [(float(s.split('le="')[1].split('"')[0].replace("+Inf", "inf")), float(s.split()[-1]))
        for s in met.splitlines() if s.startswith("cikarim_sure_sn_bucket")]
q = hist_kuantil(kume, 0.95)
print(f"  histogram_quantile(0.95) (kovalardan, doğrusal) = {q * 1000:.4f} ms")
print(f"  gerçek p95 (np.percentile, 500 ölçüm): {np.percentile(sureler, 95) * 1000:.4f} ms; "
      f"ortanca {np.median(sureler) * 1000:.4f} ms; en büyük {sureler.max() * 1000:.4f} ms")

# ================================================================== 4  kayma tablosu
bas(4, "kayma türü ve şiddeti: doğruluk (etiketli, yalnız deneyde) ve vekil metrikler (etiketsiz); pencere 1000")
W1 = 1000
h_med = orta_h(FR["z"][:1000])
print(f"MMD: gömme 64 boyut; referans 1000 örnek; h = ortanca ||x-y||^2 = {h_med:.3f}; permütasyon 200")
print(f"{'kayma':18s} {'doğ(5000)':>9s} {'güven':>7s} {'PSIgüv':>7s} {'KSD':>6s} {'PSIpar':>7s} {'PSIkes':>7s} "
      f"{'MMD2':>8s} {'p(MMD)':>7s}")
TAB = {}
for i, (ad, _) in enumerate(KAYMALAR):
    f = FA[ad]
    pg, (D, pk) = psi_conf(f["conf"][:W1]), ks_conf(f["conf"][:W1])
    mm, pm = mmd_test(FR["z"][:1000], f["z"][:W1], h_med, perm=200, tohum=i)
    TAB[ad] = dict(acc=acc_A[ad], psi=pg, D=D, mmd=mm, pm=pm, par=psi_par(f['par'][:W1]), kes=psi_kes(f['kes'][:W1]))
    print(f"{ad:18s} {acc_A[ad]:9.4f} {f['conf'][:W1].mean():7.4f} {pg:7.3f} {D:6.3f} "
          f"{psi_par(f['par'][:W1]):7.3f} {psi_kes(f['kes'][:W1]):7.3f} {mm:8.4f} {pm:7.4f}")
ad_liste = [a for a, _ in KAYMALAR if a != "temiz"]
dus = np.array([acc_A["temiz"] - TAB[a]["acc"] for a in ad_liste])
for ad_ol, anahtar in [("PSI(güven)", "psi"), ("KS D(güven)", "D"), ("MMD^2(gömme)", "mmd")]:
    v = np.array([TAB[a][anahtar] for a in ad_liste])
    rho = stats.spearmanr(v, dus)
    print(f"Spearman(doğruluk düşüşü, {ad_ol}) = {rho.statistic:.3f} (p = {rho.pvalue:.4f}, n = {len(v)} kayma)")

# şekil 1
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for ad, renk in [("temiz", "#2a7"), ("parlaklik 0.4", "#d70"), ("bulaniklik s=2.0", "#36c")]:
    ax[0].hist(FA[ad]["conf"], bins=np.linspace(0.1, 1.0, 46), alpha=0.55, label=ad, color=renk, density=True)
ax[0].set_xlabel("güven (en büyük softmax)")
ax[0].set_ylabel("yoğunluk")
ax[0].legend(fontsize=8)
ax[0].set_title("Güven dağılımı", fontsize=10)
for a in ad_liste:
    ax[1].scatter(TAB[a]["psi"], acc_A["temiz"] - TAB[a]["acc"], color="#36c", s=18)
    ax[1].annotate(a, (TAB[a]["psi"], acc_A["temiz"] - TAB[a]["acc"]), fontsize=6, xytext=(3, 2), textcoords="offset points")
ax[1].axvline(0.1, color="gray", ls=":")
ax[1].axvline(0.25, color="gray", ls="--")
ax[1].set_xlabel("PSI (güven)")
ax[1].set_ylabel("doğruluk düşüşü")
ax[1].set_title("Vekil metrik ve gerçek düşüş", fontsize=10)
kapat(fig, "0030_kayma_olcutleri.png")

# ================================================================== 5  etiket ve kavram kayması
bas(5, "etiket kayması ve kavram kayması (pencere 1000, havuz A)")
rng = np.random.default_rng(TOHUM)
sinif_idx = [np.where(yA == c)[0] for c in range(10)]
oran = np.full(10, 0.6 / 9)
oran[3] = 0.4
sayi = rng.multinomial(W1, oran)
idx_ls = np.concatenate([rng.choice(sinif_idx[c], sayi[c], replace=True) for c in range(10)])
idx_t = np.random.default_rng(TOHUM + 1).choice(5000, W1, replace=False)
ref_oran = np.bincount(FR["tah"], minlength=10) / len(FR["tah"])


def satir(ad, idx, etiket):
    f = FA["temiz"]
    tah = f["tah"][idx]
    sayim = np.bincount(tah, minlength=10)
    tv = 0.5 * np.abs(sayim / len(idx) - ref_oran).sum()
    ki = stats.chisquare(sayim, ref_oran * len(idx))
    print(f"{ad:30s} doğ {float((tah == etiket).mean()):.4f}  PSIgüv {psi_conf(f['conf'][idx]):.3f}  "
          f"PSIpar {psi_par(f['par'][idx]):.3f}  TV(tahmin sınıfı) {tv:.3f}  ki-kare p {ki.pvalue:.2e}")


satir("temiz pencere", idx_t, yA[idx_t])
satir("etiket kayması (kedi %40)", idx_ls, yA[idx_ls])
yk = yA.copy()
yk[yA == 3], yk[yA == 5] = 5, 3
satir("kavram kayması (kedi<->köpek)", idx_t, yk[idx_t])
print("  kavram kayması aynı girdiler, değişen etiket kuralı: girdi ve çıktı dağılımı temiz pencereyle aynıdır")

# ================================================================== 6  boş pencere: pencere boyutu ve eşik
bas(6, "kayma yokken yanlış alarm: pencere boyutu W; referans n = 5000; 1000 deneme; güven özelliği")
J = 10
print(f"beklenen E[PSI] ~ (J-1)(1/n + 1/W), J = {J} kutu")
print(f"{'W':>5s} {'E[PSI] kuram':>12s} {'ölçülen ort':>11s} {'P(PSI>0.1)':>10s} {'P(PSI>0.25)':>11s} "
      f"{'P(KS p<0.05)':>12s} {'P(KS p<0.01)':>12s} {'q99(PSI)':>9s}")
rng = np.random.default_rng(TOHUM + 2)
NULL_Q99, NULL_ORT = {}, {}
for W in [50, 100, 200, 500, 1000, 2000]:
    pa, pk_ = [], []
    for _ in range(1000):
        w = FA["temiz"]["conf"][rng.choice(5000, W, replace=False)]
        pa.append(psi_conf(w))
        pk_.append(ks_conf(w)[1])
    pa, pk_ = np.array(pa), np.array(pk_)
    # kalibrasyon: havuz B'nin temiz pencereleri (sevkiyat öncesi temiz üretim)
    FB_conf = ozellik(model, x_B)["conf"] if W == 50 else FB_conf
    pb = np.array([psi_conf(FB_conf[rng.choice(5000, W, replace=False)]) for _ in range(1000)])
    NULL_Q99[W] = float(np.quantile(pb, 0.99))
    NULL_ORT[W] = float(pa.mean())
    print(f"{W:5d} {(J - 1) * (1 / 5000 + 1 / W):12.4f} {pa.mean():11.4f} {(pa > 0.1).mean():10.3f} {(pa > 0.25).mean():11.3f} "
          f"{(pk_ < 0.05).mean():12.3f} {(pk_ < 0.01).mean():12.3f} {NULL_Q99[W]:9.4f}")
print("q99(PSI) sütunu: havuz B temiz pencerelerinden (1000 pencere), referans kutuları aynı")

# ================================================================== 7  alarm zamanı
bas(7, "alarm zamanı: 20 temiz pencere, sonra kayma (adım); 200 deneme; kuralları karşılaştır")
SEC = ["parlaklik 0.6", "bulaniklik s=1.0"]
TUR = 20
DENEME = 200
KURAL = ["PSI>0.25", "PSI>q99(W)", "PSI>q99(W), 2 ardışık", "KS p<0.001"]
SONUC = {}
print("gecikme: kayan ilk pencere = 1; kare = pencere sayısı x W (kare/pencere)")
print(f"{'kayma':18s} {'W':>5s} {'kural':24s} {'yanlış alarm P':>14s} {'yakalama P':>10s} {'ort gecikme (pencere)':>21s} {'ort gecikme (kare)':>18s}")
for sec in SEC:
    for W in [50, 100, 200, 500]:
        rng = np.random.default_rng(TOHUM + 3 + W)
        al = {k: [] for k in KURAL}
        for _ in range(DENEME):
            psi_d, ks_d = [], []
            for t_ in range(2 * TUR):
                kaynak = FA["temiz"]["conf"] if t_ < TUR else FA[sec]["conf"]
                w = kaynak[rng.choice(5000, W, replace=False)]
                psi_d.append(psi_conf(w))
                ks_d.append(ks_conf(w)[1])
            psi_d, ks_d = np.array(psi_d), np.array(ks_d)
            a1 = psi_d > 0.25
            a2 = psi_d > NULL_Q99[W]
            a3 = a2 & np.concatenate([[False], a2[:-1]])
            a4 = ks_d < 0.001
            for k, a in zip(KURAL, [a1, a2, a3, a4]):
                fa = bool(a[:TUR].any())
                if a[TUR:].any():
                    gec = int(np.argmax(a[TUR:])) + 1
                else:
                    gec = None
                al[k].append((fa, gec))
        for k in KURAL:
            fa = np.mean([x[0] for x in al[k]])
            gl = [x[1] for x in al[k] if x[1] is not None]
            yak = len(gl) / DENEME
            og = np.mean(gl) if gl else float("nan")
            SONUC[(sec, W, k)] = (fa, yak, og)
            print(f"{sec:18s} {W:5d} {k:24s} {fa:14.3f} {yak:10.3f} {og:21.2f} {og * W:18.1f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for a, sec in zip(ax, SEC):
    for k, renk in zip(KURAL, ["#d70", "#36c", "#2a7", "#a3a"]):
        a.plot([50, 100, 200, 500], [SONUC[(sec, W, k)][2] * W for W in [50, 100, 200, 500]], "o-", color=renk, label=k)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("pencere boyutu W (kare)")
    a.set_title(sec, fontsize=10)
ax[0].set_ylabel("ortalama alarm gecikmesi (kare)")
ax[0].legend(fontsize=7)
kapat(fig, "0030_alarm_gecikme.png")

# ================================================================== 8  çoklu test
bas(8, "çoklu test: 64 gömme boyutunda KS; pencere 500; 300 deneme")
ref_z = FR["z"]
ks_boyut = [ks_kur(ref_z[:, d]) for d in range(64)]


def tum_p(z):
    return np.array([ks_boyut[d](z[:, d])[1] for d in range(64)])


def bh_red(p, q=0.05):
    s = np.sort(p)
    k = np.arange(1, len(p) + 1)
    ok = np.where(s <= q * k / len(p))[0]
    return len(ok) > 0


rng = np.random.default_rng(TOHUM + 4)
print(f"kuram (bağımsız): 1-(1-0.05)^64 = {1 - 0.95 ** 64:.4f}; Bonferroni 0.05/64 = {0.05 / 64:.6f} -> 1-(1-0.05/64)^64 = {1 - (1 - 0.05 / 64) ** 64:.4f}")
print(f"{'durum':18s} {'en az 1 boyut p<0.05':>20s} {'Bonferroni':>10s} {'Benjamini-Hochberg':>18s} {'ort. alarm boyut sayısı (0.05)':>30s}")
for ad in ["temiz", "parlaklik 0.8", "parlaklik 0.6", "bulaniklik s=1.0"]:
    r1 = r2 = r3 = 0
    ort_b = []
    for _ in range(300):
        pz = tum_p(FA[ad]["z"][rng.choice(5000, 500, replace=False)])
        r1 += bool((pz < 0.05).any())
        r2 += bool((pz < 0.05 / 64).any())
        r3 += bh_red(pz)
        ort_b.append((pz < 0.05).sum())
    print(f"{ad:18s} {r1 / 300:20.3f} {r2 / 300:10.3f} {r3 / 300:18.3f} {np.mean(ort_b):30.1f}")

# ================================================================== 9  Evidently
bas(9, "Evidently ile kayma raporu (pencere 1000, referans 1000)")
import pandas.core.dtypes.common as _c  # noqa: E402
if not hasattr(_c, "infer_dtype_from_object"):
    # Uyum yaması: Evidently 0.7.23 import'u pandas 3.1.2'de bu adı arar; veri kayması önayarı kullanmaz.
    _c.infer_dtype_from_object = lambda d: np.dtype(d).type
import evidently  # noqa: E402
from evidently import Dataset, Report  # noqa: E402
from evidently.presets import DataDriftPreset  # noqa: E402
print(f"evidently {evidently.__version__}, pandas {pd.__version__} (uyum yaması: infer_dtype_from_object)")
SUT = ["par", "kes", "conf", "ent"]


def df(f, n=1000, bas_=0):
    return pd.DataFrame({k: f[k][bas_:bas_ + n] for k in SUT})


df_ref = df(FR)
for ad in ["temiz", "parlaklik 0.6", "bulaniklik s=1.0"]:
    prod = df(FA[ad])
    rap = Report([DataDriftPreset()]).run(Dataset.from_pandas(prod), Dataset.from_pandas(df_ref))
    d = rap.dict()
    sayim = [m for m in d["metrics"] if m["metric_name"].startswith("DriftedColumnsCount")][0]["value"]
    satirlar = []
    for m in d["metrics"]:
        if m["metric_name"].startswith("ValueDrift"):
            kol = m["config"]["column"]
            ben = stats.ks_2samp(df_ref[kol], prod[kol]).pvalue
            satirlar.append(f"{kol}: p {m['value']:.2e} (scipy {ben:.2e}, {m['config']['method']})")
    print(f"{ad:18s} kayan sütun {sayim['count']:.0f}/4 (pay {sayim['share']:.2f}); " + "; ".join(satirlar))

# ================================================================== 10  müdahale
bas(10, "müdahale: hedef = 'gece' kayması; havuz B: 2500 uyarlama (etiketsiz), 2500 sınama")
xt_ad, xt_te = gece(x_B[:2500]), gece(x_B[2500:])
yt_ad, yt_te = y_B[:2500], y_B[2500:]
temiz_te = x_B[2500:]
a_kaynak = dogruluk(model, xt_te, yt_te)
print(f"{'yöntem':46s} {'hedef doğruluk':>14s} {'temiz doğruluk':>14s}")
print(f"{'a) kaynak model (uyarlama yok)':46s} {a_kaynak:14.4f} {dogruluk(model, temiz_te, yt_te):14.4f}")
m_bn = bn_yenile(model, xt_ad)
a_bn = dogruluk(m_bn, xt_te, yt_te)
print(f"{'b) BatchNorm istatistiği hedefte yeniden':46s} {a_bn:14.4f} {dogruluk(m_bn, temiz_te, yt_te):14.4f}")
lg, _ = cikar(m_bn, xt_ad)
pb_ = softmax64(lg)
conf_b, tah_b = pb_.max(1), pb_.argmax(1)
sec_ = conf_b >= 0.9
sozde_dog = float((tah_b[sec_] == yt_ad.cpu().numpy()[sec_]).mean())
print(f"   sözde etiket: güven>=0.9 olan {sec_.sum()}/2500 örnek; bu örneklerde sözde etiket doğruluğu {sozde_dog:.4f} (ölçüm için gerçek etiket)")
idx_s = torch.from_numpy(np.where(sec_)[0]).to(DEV)
m_so = ince_ayar(m_bn, xt_ad[idx_s], torch.from_numpy(tah_b[sec_]).to(DEV), ep=3, tohum=TOHUM)
print(f"{'c) b + sözde etiketle öz-eğitim (3 epoch)':46s} {dogruluk(m_so, xt_te, yt_te):14.4f} {dogruluk(m_so, temiz_te, yt_te):14.4f}")
# etiketleme bütçesi: 250 örnek
lg_a, _ = cikar(model, xt_ad)
pa_ = softmax64(lg_a)
sirali = np.sort(pa_, 1)
marj = sirali[:, -1] - sirali[:, -2]
BUT = 250
sec_marj = np.argsort(marj)[:BUT]
sec_rast = np.random.default_rng(TOHUM + 5).choice(2500, BUT, replace=False)
for ad, ix in [("d) b + 250 etiket, en küçük marj (belirsiz)", sec_marj), ("e) b + 250 etiket, rastgele", sec_rast)]:
    ixt = torch.from_numpy(ix).to(DEV)
    m_e = ince_ayar(m_bn, xt_ad[ixt], yt_ad[ixt], ep=10, tohum=TOHUM)
    print(f"{ad:46s} {dogruluk(m_e, xt_te, yt_te):14.4f} {dogruluk(m_e, temiz_te, yt_te):14.4f}")
yt_np = yt_ad.cpu().numpy()
print(f"   seçilen 250 örnekte kaynak model doğruluğu: marj seçimi {float((pa_.argmax(1)[sec_marj] == yt_np[sec_marj]).mean()):.3f}, "
      f"rastgele {float((pa_.argmax(1)[sec_rast] == yt_np[sec_rast]).mean()):.3f}")
m_or = ince_ayar(m_bn, xt_ad, yt_ad, ep=5, tohum=TOHUM)
print(f"{'f) b + 2500 etiket (üst sınır)':46s} {dogruluk(m_or, xt_te, yt_te):14.4f} {dogruluk(m_or, temiz_te, yt_te):14.4f}")
print("   sınama kümesi 2500: standart hata ~ 0.008-0.010; 0.02'den küçük farklar tek çalıştırmada kanıt sayılmaz")

# ================================================================== 11  cleanlab
bas(11, "cleanlab: etiket hatası adayları (eğitim alt kümesi 20000, yüzde 8 etiket gürültüsü, 4 katlı çapraz doğrulama, katta 15 epoch)")
from cleanlab.filter import find_label_issues  # noqa: E402
from cleanlab.rank import get_label_quality_scores  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
import cleanlab  # noqa: E402
NS = 20000
xs_, ys_clean = x_tr[:NS], y_tr[:NS].cpu().numpy()
rng = np.random.default_rng(TOHUM + 6)
bozuk = rng.choice(NS, int(0.08 * NS), replace=False)
ys_noisy = ys_clean.copy()
ys_noisy[bozuk] = (ys_clean[bozuk] + rng.integers(1, 10, len(bozuk))) % 10
gercek_bozuk = np.zeros(NS, bool)
gercek_bozuk[bozuk] = True
print(f"cleanlab {cleanlab.__version__}; bozulan etiket {gercek_bozuk.sum()} / {NS}")
oof = np.zeros((NS, 10))
for k, (tr_i, va_i) in enumerate(StratifiedKFold(4, shuffle=True, random_state=TOHUM).split(np.zeros(NS), ys_noisy)):
    mk = egit(xs_[torch.from_numpy(tr_i).to(DEV)], torch.from_numpy(ys_noisy[tr_i]).to(DEV), ep=15, tohum=TOHUM + k)
    lg, _ = cikar(mk, xs_[torch.from_numpy(va_i).to(DEV)])
    oof[va_i] = softmax64(lg)
print(f"katlar dışı (out-of-fold) doğruluk: gürültülü etikete göre {float((oof.argmax(1) == ys_noisy).mean()):.4f}; "
      f"temiz etikete göre {float((oof.argmax(1) == ys_clean).mean()):.4f}")
t_ = esikler(ys_noisy, oof)
C_ben, aday_ben = guvenli_ortak(ys_noisy, oof, t_)
C_cl = compute_confident_joint(ys_noisy, oof, calibrate=False)
aday_cl = find_label_issues(ys_noisy, oof, filter_by="confident_learning")
print(f"benim güvenli ortak == cleanlab (calibrate=False): {bool((C_ben == C_cl).all())}; köşegen dışı toplam {int(C_ben.sum() - np.trace(C_ben))}")
print(f"aday sayısı: benim {int(aday_ben.sum())}, cleanlab confident_learning {int(aday_cl.sum())}; kesişim {int((aday_ben & aday_cl).sum())}")


def kh(ad, aday):
    tp = int((aday & gercek_bozuk).sum())
    print(f"  {ad:34s} aday {int(aday.sum()):5d}  kesinlik {tp / max(aday.sum(), 1):.3f}  anma {tp / gercek_bozuk.sum():.3f}")


kh("benim güvenli öğrenme", aday_ben)
kh("cleanlab confident_learning", aday_cl)
kh("argmax != etiket (taban çizgisi)", oof.argmax(1) != ys_noisy)
skor = get_label_quality_scores(ys_noisy, oof)
K = int(gercek_bozuk.sum())
en_kotu = np.zeros(NS, bool)
en_kotu[np.argsort(skor)[:K]] = True
kh(f"cleanlab kalite skoru, en kötü {K}", en_kotu)
# temizleme etkisi
bir = lambda ix: (xs_[torch.from_numpy(ix).to(DEV)], torch.from_numpy(ys_noisy[ix]).to(DEV))
tum = np.arange(NS)
sonuc = {}
for ad, ix, yy in [("gürültülü 20000", tum, ys_noisy),
                   ("cleanlab adayları atıldı", np.where(~aday_cl)[0], ys_noisy),
                   (f"en kötü {K} skor atıldı", np.where(~en_kotu)[0], ys_noisy),
                   ("temiz etiket (üst sınır)", tum, ys_clean)]:
    mm = egit(xs_[torch.from_numpy(ix).to(DEV)], torch.from_numpy(yy[ix]).to(DEV), ep=12, tohum=TOHUM + 10)
    sonuc[ad] = dogruluk(mm, x_ref, y_ref)
    print(f"  eğitim: {ad:26s} ({len(ix):5d} örnek) -> referans doğruluğu {sonuc[ad]:.4f}")

# ================================================================== 12  yeniden eğitim tetiği
bas(12, "alarm ile gerçek gerileme (doğruluk düşüşü >= 0.03); 12 kayma, pencere 1000")
dusus = {a: acc_A["temiz"] - acc_A[a] for a in ad_liste}
gerile = {a: dusus[a] >= 0.03 for a in ad_liste}
KURALLAR = [("A: PSI(güven) > 0.25", lambda a: TAB[a]["psi"] > 0.25),
            ("B: PSI(parlaklık) > 0.25", lambda a: TAB[a]["par"] > 0.25),
            ("C: A veya B", lambda a: TAB[a]["psi"] > 0.25 or TAB[a]["par"] > 0.25),
            ("D: MMD permütasyon p < 0.01", lambda a: TAB[a]["pm"] < 0.01)]
print(f"gerçek gerileme (düşüş >= 0.03) olan kayma: {sum(gerile.values())}/{len(ad_liste)}")
print(f"{'kural':32s} {'alarm+gerileme':>14s} {'alarm, gerileme yok':>19s} {'alarm yok, gerileme':>19s} {'ikisi de yok':>12s}")
for ad_k, kf in KURALLAR:
    al = {a: bool(kf(a)) for a in ad_liste}
    tp = sum(al[a] and gerile[a] for a in ad_liste)
    fp = sum(al[a] and not gerile[a] for a in ad_liste)
    fn = sum((not al[a]) and gerile[a] for a in ad_liste)
    tn = sum((not al[a]) and (not gerile[a]) for a in ad_liste)
    print(f"{ad_k:32s} {tp:14d} {fp:19d} {fn:19d} {tn:12d}")
    for a in ad_liste:
        if al[a] != gerile[a]:
            print(f"    uyumsuz: {a:18s} PSIgüv {TAB[a]['psi']:.3f}  PSIpar {TAB[a]['par']:.3f}  MMD p {TAB[a]['pm']:.4f}  doğruluk düşüşü {dusus[a]:+.4f}")

print(f"\ntoplam süre {time.time() - T0:.0f} sn")
