"""Ders 0017 — Sınıf dengesizliği ve uzun kuyruklu veri.

Bölümler:
  1. Elle örnekler (float64, CPU): etkin örnek sayısı ve sınıf dengeli ağırlık, dengeli hata ve
     logit ayarlama (iki Gauss), odak kaybının kolay negatifleri bastırması, tekrar faktörü örneklemesi
  2. CIFAR-10-LT: dengesizlik oranı 100 olan uzun kuyruklu alt küme; dengeli doğrulama kümesi
  3. Eğitim: ResNet-32, yedi yöntem (CE, sınıf dengeli kayıp, odak kaybı, logit ayarlamalı kayıp,
     sınıf dengeli / karekök / ilerlemeli örnekleme)
  4. Eğitim sonrası: logit ayarlama (çıkarımda), cRT (sınıflandırıcıyı yeniden dengeleme)
  5. Baş / orta / kuyruk doğruluk tablosu, makro F1, sınıf başına AP, kuyruk AP'si
  6. Son katman ağırlık normu ve sapma: sınıf sıklığıyla ilişki
  7. Sınıf başına karar eşiği doğrulama kümesinde
Çalıştırma (GPU için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -u asama-5/kod/0017_uzun_kuyruk.py
Tohum sabit. Veri: asama-5/veri/cifar-10-batches-py.
"""
import math
import os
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
from scipy.stats import norm, spearmanr
from sklearn.metrics import average_precision_score, f1_score

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "cifar-10-batches-py"
EPOCH = int(os.environ.get("D0017_EPOCH", "25"))   # her yöntemin epoch sayısı
t_bas = time.time()
sys.stdout.reconfigure(encoding="utf-8")       # Windows konsolunda Türkçe karakter
np.set_printoptions(precision=4, suppress=True)


def tohum(s):
    # NumPy ve PyTorch (CPU + GPU) üreteçlerini aynı tohuma kur.
    np.random.seed(s)
    torch.manual_seed(s)


tohum(0)
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True          # sabit girdi boyunda en hızlı evrişim algoritması
print(f"torch {torch.__version__}, cihaz {cihaz}, epoch {EPOCH}")


def gecti(k):
    return "GEÇTİ" if k else "KALDI"


# ---------------------------------------------------------------------------
# 1. Elle örnekler
# ---------------------------------------------------------------------------
print("\n=== 1a. Etkin örnek sayısı (CB §3.2, denklem (1)-(5)) ===")


def etkin_sayi(n, beta):
    """E_n = (1 - beta^n) / (1 - beta); beta = 0 için 1."""
    n = np.asarray(n, dtype=np.float64)
    return (1.0 - beta ** n) / (1.0 - beta)


def cb_agirlik(n_sinif, beta):
    """alpha_c ∝ 1 / E_{n_c}; toplamı C olacak biçimde normalize (CB §4)."""
    a = 1.0 / etkin_sayi(n_sinif, beta)
    return a * len(n_sinif) / a.sum()


# Özyineleme E_n = 1 + beta E_{n-1} (denklem (1)) ile kapalı biçim (denklem (2)) aynı mı?
en_fark = 0.0
for beta in (0.9, 0.99, 0.999, 0.9999):
    E = 1.0                                     # E_1 = 1
    for n in range(2, 5001):
        E = 1.0 + beta * E                      # p = E_{n-1}/N ile beklenen hacim
        en_fark = max(en_fark, abs(E - etkin_sayi(n, beta)) / E)
print(f"özyineleme ile kapalı biçim, en büyük göreli fark: {en_fark:.2e}  (eşik 1e-12: {gecti(en_fark < 1e-12)})")
print(f"beta = 0: E_5000 = {etkin_sayi(5000, 0.0):.6f} (beklenen 1)")
b1 = 1 - 1e-9
print(f"beta = 1 - 1e-9: E_5000 = {etkin_sayi(5000, b1):.4f} (beklenen -> 5000; göreli fark "
      f"{abs(etkin_sayi(5000, b1) - 5000) / 5000:.2e})")
n_el = np.array([1000, 100, 10])
for beta in (0.99, 0.999):
    E = etkin_sayi(n_el, beta)
    print(f"beta = {beta}: beta^n = {[f'{v:.6g}' for v in beta ** n_el.astype(float)]}, "
          f"E_n = {[f'{v:.4f}' for v in E]}, N = 1/(1-beta) = {1 / (1 - beta):.0f}")
    print(f"   1/E_n = {[f'{v:.6f}' for v in 1 / E]}, normalize ağırlık (toplam 3) = "
          f"{[f'{v:.5f}' for v in cb_agirlik(n_el, beta)]}")
ters = (1 / n_el) * 3 / (1 / n_el).sum()
print(f"ters sıklık ağırlığı (toplam 3) = {[f'{v:.5f}' for v in ters]}")

print("\n=== 1b. Dengeli hata ve logit ayarlama: iki Gauss sınıfı ===")
# Sınıf 0 ~ N(0,1), sınıf 1 ~ N(2,1); önseller pi = (0.9, 0.1). Kural: x > t ise sınıf 1.
pi0, pi1, m1 = 0.9, 0.1, 2.0


def hatalar(t):
    e0 = 1 - norm.cdf(t)                        # sınıf 0'ın yanlış sınıflanma oranı
    e1 = norm.cdf(t - m1)                       # sınıf 1'in yanlış sınıflanma oranı
    return e0, e1


t_bayes = 1.0 + math.log(pi0 / pi1) / m1       # pi0 N(x;0) = pi1 N(x;2) çözümü
t_dengeli = m1 / 2                             # N(x;0) = N(x;2) çözümü
for ad, t in (("argmax p(y|x) (Bayes)", t_bayes), ("argmax p(x|y) (dengeli)", t_dengeli)):
    e0, e1 = hatalar(t)
    print(f"{ad:<26} t = {t:.6f}: e0 = {e0:.6f}, e1 = {e1:.6f}, "
          f"standart hata = {pi0 * e0 + pi1 * e1:.6f}, dengeli hata = {(e0 + e1) / 2:.6f}")
izgara = np.linspace(-1, 4, 50001)
e0g, e1g = hatalar(izgara)
t_min_ber = izgara[np.argmin((e0g + e1g) / 2)]
t_min_err = izgara[np.argmin(pi0 * e0g + pi1 * e1g)]
print(f"ızgarada dengeli hatayı en küçükleyen t = {t_min_ber:.4f}, standart hatayı en küçükleyen t = {t_min_err:.4f}")
# logit ayarlama: s_y(x) = ln p(y|x) - tau ln pi_y. İki sınıfta sınır: ln(p1/p0) = tau ln(pi1/pi0)
# ln(p1/p0) = ln(pi1/pi0) + 2x - 2  =>  x = 1 + (1 - tau) ln(pi0/pi1) / 2
taular = np.round(np.arange(0, 2.01, 0.25), 2)
ber_tau = []
for tau in taular:
    t = 1 + (1 - tau) * math.log(pi0 / pi1) / m1
    e0, e1 = hatalar(t)
    ber_tau.append((e0 + e1) / 2)
print("tau:          " + "  ".join(f"{t:5.2f}" for t in taular))
print("dengeli hata: " + "  ".join(f"{b:.3f}" for b in ber_tau))
tau_en = taular[int(np.argmin(ber_tau))]
print(f"dengeli hatayı en küçükleyen tau = {tau_en} (beklenen 1): "
      f"{gecti(abs(tau_en - 1) < 1e-9 and abs(t_min_ber - 1) < 1e-3)}")

print("\n=== 1c. Logit ayarlama, üç sınıf, tek örnek ===")
pi3 = np.array([0.7, 0.2, 0.1])
p3 = np.array([0.5, 0.3, 0.2])
for tau in (0.0, 0.5, 1.0):
    s = np.log(p3) - tau * np.log(pi3)
    print(f"tau = {tau}: ln p - tau ln pi = {s}, karar = sınıf {int(np.argmax(s))}")

print("\n=== 1d. Odak kaybı: 1000 kolay negatif + 1 zor pozitif ===")
for g in (0.0, 2.0):
    kolay = 1000 * (1 - 0.99) ** g * (-math.log(0.99))
    zor = (1 - 0.1) ** g * (-math.log(0.1))
    print(f"gamma = {g}: kolay toplam = {kolay:.6f}, zor = {zor:.6f}, kolayın payı = {kolay / (kolay + zor):.4%}")
print(f"(1-p_t)^2: p_t = 0.9 -> {(1 - 0.9) ** 2:.4f}; p_t = 0.968 -> {(1 - 0.968) ** 2:.6f}; p_t = 0.5 -> {(0.5) ** 2:.2f}")

print("\n=== 1e. Tekrar faktörü örneklemesi (RFS) ===")
t_rfs = 0.1                                     # küçük örnek için; LVIS t = 0.001 kullanır
f_c = {"A": 0.8, "B": 0.05, "C": 0.01}
r_c = {c: max(1.0, math.sqrt(t_rfs / f)) for c, f in f_c.items()}
print("r_c =", {c: round(r, 5) for c, r in r_c.items()})
goruntuler = [["A"]] * 75 + [["A", "B"]] * 4 + [["B"]] * 1 + [["A", "C"]] * 1 + [[]] * 19   # 19 boş görüntü
r_i = np.array([max([1.0] + [r_c[c] for c in g]) for g in goruntuler])   # r_i = max_{c in i} r_c
deger, sayi = np.unique(np.round(r_i, 5), return_counts=True)
print("100 görüntü: r_i değerleri ve sayıları:", [(float(d), int(k)) for d, k in zip(deger, sayi)])
rng = np.random.default_rng(0)
tekrar = np.floor(r_i)[None] + (rng.random((20000, len(r_i))) < (r_i - np.floor(r_i))[None])  # olasılıksal yuvarlama
ort_tekrar = tekrar.mean(0)
fark = np.max(np.abs(ort_tekrar - r_i) / r_i)
print(f"20000 epoch'ta ortalama tekrar ile r_i en büyük göreli fark: {fark:.4f} (eşik 0.01: {gecti(fark < 0.01)})")
epoch_boy = r_i.sum()
for c in "ABC":
    once = sum(c in g for g in goruntuler) / len(goruntuler)
    sonra = sum(r for g, r in zip(goruntuler, r_i) if c in g) / epoch_boy
    print(f"sınıf {c}: f_c = {once:.3f} -> RFS sonrası görüntü payı = {sonra:.4f}")
print(f"beklenen epoch boyu = {epoch_boy:.4f} görüntü (100'den)")


# ---------------------------------------------------------------------------
# 2. CIFAR-10-LT
# ---------------------------------------------------------------------------
def cifar_oku(dosyalar):
    xs, ys = [], []
    for d in dosyalar:
        with open(VERI / d, "rb") as f:
            sozluk = pickle.load(f, encoding="bytes")
        xs.append(sozluk[b"data"].reshape(-1, 3, 32, 32))
        ys.append(np.array(sozluk[b"labels"]))
    return np.concatenate(xs), np.concatenate(ys)


print("\n=== 2. CIFAR-10-LT (dengesizlik oranı 100) ===")
x_tum, y_tum = cifar_oku([f"data_batch_{i}" for i in range(1, 6)])
x_test_np, y_test_np = cifar_oku(["test_batch"])
C = 10
ORAN = 100
n_c = np.array([int(5000 * (1 / ORAN) ** (c / (C - 1))) for c in range(C)])   # n_c = n_max mu^c
rng = np.random.default_rng(0)
lt_idx, val_idx, test_idx = [], [], []
for c in range(C):
    idx = rng.permutation(np.where(y_tum == c)[0])
    lt_idx.append(idx[:n_c[c]])                 # uzun kuyruklu eğitim kümesi (sınıf 0: 5000'in hepsi)
    idx_t = rng.permutation(np.where(y_test_np == c)[0])
    val_idx.append(idx_t[:100])                 # CIFAR test kümesinden dengeli doğrulama: 100 / sınıf
    test_idx.append(idx_t[100:])                # kalan 900 / sınıf test
lt_idx, val_idx, test_idx = (np.concatenate(a) for a in (lt_idx, val_idx, test_idx))
assert len(np.intersect1d(val_idx, test_idx)) == 0
SINIF = ["uçak", "otomobil", "kuş", "kedi", "geyik", "köpek", "kurbağa", "at", "gemi", "kamyon"]
print("n_c =", n_c.tolist())
print(f"toplam {n_c.sum()}, en çok / en az = {n_c.max()} / {n_c.min()} = {n_c.max() / n_c.min():.1f} "
      f"(eşik 100: {gecti(n_c.max() / n_c.min() == 100)})")
pi = n_c / n_c.sum()
print("pi_c =", np.round(pi, 4).tolist())
BAS, ORTA, KUYRUK = [0, 1, 2], [3, 4, 5, 6], [7, 8, 9]
print(f"gruplar: baş {BAS} (n >= {n_c[2]}), orta {ORTA} ({n_c[6]}-{n_c[3]}), kuyruk {KUYRUK} (n <= {n_c[7]})")
print(f"baş grubunun eğitim payı {pi[BAS].sum():.3f}, kuyruğun {pi[KUYRUK].sum():.3f}")
print(f"doğrulama {len(val_idx)} (100 / sınıf), test {len(test_idx)} (900 / sınıf); ikisi CIFAR test kümesinden, ayrık")
for q in (1.0, 0.5, 0.0):
    p_q = n_c ** q / (n_c ** q).sum()           # p_c ∝ n_c^q
    tekrar_q = n_c.sum() * p_q / n_c            # epoch başına (N çekiliş) bir örneğin beklenen tekrarı
    print(f"q = {q}: p_c(baş, kuyruk) = ({p_q[0]:.4f}, {p_q[9]:.4f}), örnek başına tekrar "
          f"(baş, kuyruk) = ({tekrar_q[0]:.3f}, {tekrar_q[9]:.3f})")


def gpu(x, y):
    return torch.from_numpy(x).to(cihaz), torch.from_numpy(y).long().to(cihaz)


x_lt, y_lt = gpu(x_tum[lt_idx], y_tum[lt_idx])
x_val, y_val = gpu(x_test_np[val_idx], y_test_np[val_idx])
x_test, y_test = gpu(x_test_np[test_idx], y_test_np[test_idx])
ORT = torch.tensor([0.4914, 0.4822, 0.4465], device=cihaz).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616], device=cihaz).view(1, 3, 1, 1)
N = len(y_lt)


def hazirla(xb, artir):
    """uint8 -> normalize float; artir=True ise 4 piksel dolgulu rastgele kırp + yatay çevir."""
    x = xb.float() / 255.0
    if artir:
        B = x.shape[0]
        xp = F.pad(x, (4, 4, 4, 4))             # sıfır dolgu: 40x40
        oy = torch.randint(0, 9, (B,), device=x.device)
        ox = torch.randint(0, 9, (B,), device=x.device)
        ar = torch.arange(32, device=x.device)
        iy = (oy[:, None] + ar)[:, :, None]     # (B,32,1)
        ix = (ox[:, None] + ar)[:, None, :]     # (B,1,32)
        x = xp[torch.arange(B, device=x.device)[:, None, None], :, iy, ix].permute(0, 3, 1, 2)
        cev = torch.rand(B, 1, 1, 1, device=x.device) < 0.5
        x = torch.where(cev, x.flip(3), x)
    return ((x - ORT) / STD).contiguous(memory_format=torch.channels_last)


# ---------------------------------------------------------------------------
# 3. Model ve eğitim
# ---------------------------------------------------------------------------
class Blok(nn.Module):
    """CIFAR ResNet temel bloğu; kanal artınca 1x1 izdüşüm kısayolu."""

    def __init__(self, gir, cik, adim):
        super().__init__()
        self.c1 = nn.Conv2d(gir, cik, 3, adim, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cik)
        self.c2 = nn.Conv2d(cik, cik, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cik)
        self.kisa = nn.Sequential()
        if adim != 1 or gir != cik:
            self.kisa = nn.Sequential(nn.Conv2d(gir, cik, 1, adim, bias=False), nn.BatchNorm2d(cik))

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(h)) + self.kisa(x))


class ResNet32(nn.Module):
    """3 aşama x 5 blok, 16-32-64 kanal (CB makalesinin CIFAR deneylerindeki ResNet-32 düzeni)."""

    def __init__(self, C=10):
        super().__init__()
        self.kok = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
        katman, gir = [], 16
        for cik, adim in ((16, 1), (32, 2), (64, 2)):
            for b in range(5):
                katman.append(Blok(gir, cik, adim if b == 0 else 1))
                gir = cik
        self.govde = nn.Sequential(*katman)
        self.fc = nn.Linear(64, C)

    def oznitelik(self, x):
        return self.govde(self.kok(x)).mean(dim=(2, 3))   # küresel ortalama havuzlama: (B, 64)

    def forward(self, x):
        return self.fc(self.oznitelik(x))


LN_PI = torch.log(torch.tensor(pi, dtype=torch.float32, device=cihaz))


def kayip_hesapla(yontem, z, y):
    z = z.float()                               # kayıp float32'de
    if yontem in ("ce", "ornek_q0", "ornek_q05", "ornek_ilerlemeli"):
        return F.cross_entropy(z, y)
    if yontem == "cb":                          # CB denklem (8): ağırlıklı softmax CE
        w = CB_W[y]
        return (w * F.cross_entropy(z, y, reduction="none")).sum() / len(y)
    if yontem == "odak":                        # çok sınıflı odak kaybı, gamma = 2, alpha yok
        logp = F.log_softmax(z, dim=1).gather(1, y[:, None]).squeeze(1)
        return (-(1 - logp.exp()) ** 2 * logp).mean()
    if yontem == "la_kayip":                    # eğitimde logit ayarlama: f_y + tau ln pi_y, tau = 1
        return F.cross_entropy(z + LN_PI, y)
    raise ValueError(yontem)


CB_BETA = 0.9999
CB_W = torch.tensor(cb_agirlik(n_c, CB_BETA), dtype=torch.float32, device=cihaz)
n_t = torch.tensor(n_c, dtype=torch.float32, device=cihaz)


def epoch_indisleri(yontem, ep, gen):
    """Bir epoch'ta N örnek indisi. Örnekleme yöntemlerinde sınıf olasılığı p_c ∝ n_c^q (PML1 10.97)."""
    if not yontem.startswith("ornek"):
        return torch.randperm(N, generator=gen, device=cihaz)          # örnek dengeli: her örnek 1 kez
    if yontem == "ornek_q0":
        p_sinif = torch.ones(C, device=cihaz) / C
    elif yontem == "ornek_q05":
        p_sinif = n_t.sqrt() / n_t.sqrt().sum()
    else:                                       # ilerlemeli: (1 - t/T) p^IB + (t/T) p^CB
        a = ep / max(EPOCH - 1, 1)                # t/T: 0 (ilk epoch) ... 1 (son epoch)
        p_sinif = (1 - a) * n_t / n_t.sum() + a * torch.ones(C, device=cihaz) / C
    w_ornek = (p_sinif / n_t)[y_lt]             # örnek ağırlığı: p_c / n_c
    return torch.multinomial(w_ornek, N, replacement=True, generator=gen)


@torch.no_grad()
def logit_al(model, x, bs=1000):
    model.eval()
    cikis = []
    for i in range(0, len(x), bs):
        with torch.autocast(cihaz, dtype=torch.bfloat16, enabled=cihaz == "cuda"):
            cikis.append(model(hazirla(x[i:i + bs], False)).float())
    return torch.cat(cikis)


def egit(yontem, bs=256, lr=0.2, wd=5e-4):
    tohum(0)
    model = ResNet32(C).to(cihaz).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
    adim_ep = math.ceil(N / bs)
    toplam = EPOCH * adim_ep
    isinma = 2 * adim_ep
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / isinma if s < isinma else 0.5 * (1 + math.cos(math.pi * (s - isinma) / (toplam - isinma))))
    gen = torch.Generator(device=cihaz)
    gen.manual_seed(0)
    t0 = time.time()
    kuyruk_cekilis = 0
    for ep in range(EPOCH):
        model.train()
        idx = epoch_indisleri(yontem, ep, gen)
        kuyruk_cekilis += int((y_lt[idx] >= 7).sum())
        for i in range(0, N, bs):
            b = idx[i:i + bs]
            x = hazirla(x_lt[b], True)
            with torch.autocast(cihaz, dtype=torch.bfloat16, enabled=cihaz == "cuda"):
                z = model(x)
            loss = kayip_hesapla(yontem, z, y_lt[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            plan.step()
    sure = time.time() - t0
    return model, sure, kuyruk_cekilis / (EPOCH * N)


def olc(z, y):
    """Logitlerden: genel doğruluk, baş/orta/kuyruk doğruluğu, sınıf başına doğruluk."""
    tah = z.argmax(1)
    sinif_dog = torch.stack([(tah[y == c] == c).float().mean() for c in range(C)]).cpu().numpy()
    return sinif_dog


YONTEMLER = [("ce", "CE (düz çapraz entropi)"), ("cb", f"sınıf dengeli kayıp (beta={CB_BETA})"),
             ("odak", "odak kaybı (gamma=2)"), ("la_kayip", "logit ayarlamalı kayıp (tau=1)"),
             ("ornek_q0", "sınıf dengeli örnekleme (q=0)"), ("ornek_q05", "karekök örnekleme (q=0.5)"),
             ("ornek_ilerlemeli", "ilerlemeli örnekleme")]
print(f"\n=== 3. Eğitim: ResNet-32, {EPOCH} epoch, batch 256, SGD 0.2 kosinüs, bf16 ===")
modeller, sonuc = {}, {}
for kod, ad in YONTEMLER:
    if cihaz == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model, sure, kuyruk_payi = egit(kod)
    modeller[kod] = model
    z_test = logit_al(model, x_test)
    sonuc[kod] = dict(ad=ad, z_test=z_test, z_val=logit_al(model, x_val), z_lt=logit_al(model, x_lt))
    dog = olc(z_test, y_test).mean()
    tepe = torch.cuda.max_memory_allocated() / 2**30 if cihaz == "cuda" else 0.0
    print(f"{ad:<38} süre {sure:5.1f} s, tepe bellek {tepe:.2f} GiB, "
          f"çekilişlerde kuyruk payı {kuyruk_payi:.3f}, test doğruluğu {dog:.4f}")
print(f"sınıf dengeli kayıp ağırlıkları (toplam {CB_W.sum().item():.1f}): {' '.join(f'{v:.4f}' for v in CB_W.tolist())}")
print(f"q=0 örneklemede bir kuyruk örneğinin (n=50) epoch başına beklenen tekrarı: N/(C n) = {N / (C * 50):.2f}")

# ---------------------------------------------------------------------------
# 4. Eğitim sonrası düzeltmeler: çıkarımda logit ayarlama ve cRT
# ---------------------------------------------------------------------------
print("\n=== 4. Eğitim sonrası: logit ayarlama (çıkarımda) ve cRT ===")
z_ce_test, z_ce_val = sonuc["ce"]["z_test"], sonuc["ce"]["z_val"]
taular = [round(0.1 * k, 1) for k in range(0, 21)]
val_dog = [olc(z_ce_val - t * LN_PI, y_val).mean() for t in taular]
tau_val = taular[int(np.argmax(val_dog))]
print("tau:            " + " ".join(f"{t:4.1f}" for t in taular[::2]))
print("doğrulama doğr: " + " ".join(f"{v:.3f}"[1:] if v < 1 else "1.00" for v in val_dog[::2]))
print(f"doğrulamada seçilen tau = {tau_val}")
for t, kod in ((1.0, "la_sonra_1"), (tau_val, "la_sonra_val")):
    sonuc[kod] = dict(ad=f"CE + çıkarımda logit ayarlama (tau={t})", z_test=z_ce_test - t * LN_PI,
                      z_val=z_ce_val - t * LN_PI, z_lt=sonuc["ce"]["z_lt"] - t * LN_PI)


@torch.no_grad()
def oznitelik_al(model, x, bs=1000):
    model.eval()
    return torch.cat([model.oznitelik(hazirla(x[i:i + bs], False)).float() for i in range(0, len(x), bs)])


def crt(model, epoch=30, bs=128):
    """cRT: gövde dondurulur; yeni doğrusal katman sınıf dengeli örneklemeyle eğitilir (Kang ve ark. 2020)."""
    tohum(0)
    h_lt, h_val, h_test = (oznitelik_al(model, x) for x in (x_lt, x_val, x_test))
    fc = nn.Linear(64, C).to(cihaz)
    opt = torch.optim.SGD(fc.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epoch * math.ceil(N / bs))
    gen = torch.Generator(device=cihaz)
    gen.manual_seed(1)
    w_ornek = (1.0 / n_t)[y_lt]                  # p_c = 1/C
    for _ in range(epoch):
        idx = torch.multinomial(w_ornek, N, replacement=True, generator=gen)
        for i in range(0, N, bs):
            b = idx[i:i + bs]
            loss = F.cross_entropy(fc(h_lt[b]), y_lt[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            plan.step()
    with torch.no_grad():
        return fc, fc(h_test), fc(h_val), fc(h_lt)


fc_crt, zt, zv, zl = crt(modeller["ce"])
sonuc["crt"] = dict(ad="cRT (CE gövdesi + dengeli sınıflandırıcı)", z_test=zt, z_val=zv, z_lt=zl)

# ---------------------------------------------------------------------------
# 5. Tablo
# ---------------------------------------------------------------------------
print("\n=== 5. Baş / orta / kuyruk doğruluğu (dengeli test, 900 / sınıf) ===")
y_np = y_test.cpu().numpy()
y_lt_np = y_lt.cpu().numpy()
SIRA = ["ce", "cb", "odak", "la_kayip", "la_sonra_1", "la_sonra_val", "crt", "ornek_q0", "ornek_q05", "ornek_ilerlemeli"]
print(f"{'yöntem':<44}{'genel':>7}{'baş':>7}{'orta':>7}{'kuyruk':>7}{'makroF1':>8}{'mAP':>7}{'kuyrAP':>7}{'eğt-kuy':>8}")
for kod in SIRA:
    r = sonuc[kod]
    sd = olc(r["z_test"], y_test)
    olas = torch.softmax(r["z_test"], 1).cpu().numpy()
    ap = np.array([average_precision_score(y_np == c, olas[:, c]) for c in range(C)])
    mf1 = f1_score(y_np, olas.argmax(1), average="macro")
    egt = olc(r["z_lt"], y_lt)                 # eğitim kümesinde (artırmasız) sınıf başına doğruluk
    r.update(sinif=sd, ap=ap, mf1=mf1, egt=egt)
    print(f"{r['ad']:<44}{sd.mean():7.4f}{sd[BAS].mean():7.4f}{sd[ORTA].mean():7.4f}{sd[KUYRUK].mean():7.4f}"
          f"{mf1:8.4f}{ap.mean():7.4f}{ap[KUYRUK].mean():7.4f}{egt[KUYRUK].mean():8.4f}")
ce, la = sonuc["ce"], sonuc["la_sonra_1"]
print(f"CE: baş - kuyruk farkı = {ce['sinif'][BAS].mean() - ce['sinif'][KUYRUK].mean():.4f} (eşik > 0.30: "
      f"{gecti(ce['sinif'][BAS].mean() - ce['sinif'][KUYRUK].mean() > 0.30)})")
for kod in ("la_kayip", "la_sonra_1", "crt", "cb"):
    d_k = sonuc[kod]["sinif"][KUYRUK].mean() - ce["sinif"][KUYRUK].mean()
    d_g = sonuc[kod]["sinif"].mean() - ce["sinif"].mean()
    print(f"{sonuc[kod]['ad']:<44} kuyruk {d_k:+.4f}, genel {d_g:+.4f} "
          f"(eşik: kuyruk >= +0.10 ve genel > 0: {gecti(d_k >= 0.10 and d_g > 0)})")
q0 = sonuc["ornek_q0"]
print(f"q=0 örnekleme: kuyruk eğitim doğruluğu {q0['egt'][KUYRUK].mean():.4f}, test {q0['sinif'][KUYRUK].mean():.4f}, "
      f"fark {q0['egt'][KUYRUK].mean() - q0['sinif'][KUYRUK].mean():.4f}; "
      f"CE'de fark {ce['egt'][KUYRUK].mean() - ce['sinif'][KUYRUK].mean():.4f}")
print("sınıf başına test doğruluğu:")
print(f"{'':<12}" + "".join(f"{s:>9}" for s in SINIF))
for kod in ("ce", "cb", "odak", "la_kayip", "la_sonra_1", "crt", "ornek_q0"):
    print(f"{kod:<12}" + "".join(f"{v:9.3f}" for v in sonuc[kod]["sinif"]))
print("sınıf başına AP (CE):  " + " ".join(f"{v:.3f}" for v in ce["ap"]))
print("sınıf başına AP (LA):  " + " ".join(f"{v:.3f}" for v in la["ap"]))

# ---------------------------------------------------------------------------
# 6. Son katman ağırlık normu ve sapma
# ---------------------------------------------------------------------------
print("\n=== 6. Son katman: ||w_c|| ve b_c sınıf sıklığıyla ===")
normlar = {}
for kod, fc in (("ce", modeller["ce"].fc), ("la_kayip", modeller["la_kayip"].fc),
                ("ornek_q0", modeller["ornek_q0"].fc), ("crt", fc_crt)):
    w = fc.weight.detach().float().norm(dim=1).cpu().numpy()
    normlar[kod] = w
    rho = spearmanr(n_c, w)[0]
    print(f"{kod:<10} ||w_c|| = {' '.join(f'{v:.3f}' for v in w)}  baş/kuyruk = {w[BAS].mean() / w[KUYRUK].mean():.3f}, "
          f"Spearman(n_c, ||w_c||) = {rho:+.3f}")
rho_ce = spearmanr(n_c, normlar["ce"])[0]
print(f"CE'de Spearman > 0.8: {gecti(rho_ce > 0.8)}")
b = modeller["ce"].fc.bias.detach().float().cpu().numpy()
egim_b = np.polyfit(np.log(pi), b, 1)[0]
ort_logit = ce["z_test"].mean(0).cpu().numpy()
ort_logit = ort_logit - ort_logit.mean()
egim_z = np.polyfit(np.log(pi), ort_logit, 1)[0]
print(f"CE sapması b_c: {' '.join(f'{v:.3f}' for v in b)}; b_c'nin ln pi_c'ye eğimi {egim_b:.3f}")
print(f"CE dengeli testte ortalama logit (merkezli): {' '.join(f'{v:.3f}' for v in ort_logit)}; ln pi_c'ye eğimi {egim_z:.3f}")
z_la = sonuc["la_kayip"]["z_test"].mean(0).cpu().numpy()
z_la = z_la - z_la.mean()
print(f"LA kaybı ile ortalama logit (merkezli): {' '.join(f'{v:.3f}' for v in z_la)}; eğim {np.polyfit(np.log(pi), z_la, 1)[0]:.3f}")

# ---------------------------------------------------------------------------
# 7. Sınıf başına karar eşiği (bire karşı hepsi), doğrulama kümesinde
# ---------------------------------------------------------------------------
print("\n=== 7. Sınıf başına eşik: CE olasılıkları, bire karşı hepsi F1 ===")
p_val = torch.softmax(z_ce_val, 1).cpu().numpy()
p_test = torch.softmax(z_ce_test, 1).cpu().numpy()
yv = y_val.cpu().numpy()
aday = np.linspace(0.01, 0.99, 99)
esik = np.zeros(C)
f1_05, f1_ayar = np.zeros(C), np.zeros(C)
for c in range(C):
    f1s = [f1_score(yv == c, p_val[:, c] >= t, zero_division=0) for t in aday]
    esik[c] = aday[int(np.argmax(f1s))]
    f1_05[c] = f1_score(y_np == c, p_test[:, c] >= 0.5, zero_division=0)
    f1_ayar[c] = f1_score(y_np == c, p_test[:, c] >= esik[c], zero_division=0)
print("seçilen eşik t_c:   " + " ".join(f"{t:.2f}" for t in esik))
print("test F1, t = 0.5:   " + " ".join(f"{v:.3f}" for v in f1_05))
print("test F1, t = t_c:   " + " ".join(f"{v:.3f}" for v in f1_ayar))
print(f"makro F1 (bire karşı hepsi): t = 0.5 -> {f1_05.mean():.4f}, t = t_c -> {f1_ayar.mean():.4f}; "
      f"kuyruk F1: {f1_05[KUYRUK].mean():.4f} -> {f1_ayar[KUYRUK].mean():.4f} "
      f"(eşik: makro F1 artar: {gecti(f1_ayar.mean() > f1_05.mean())})")
# Doğrulama kümesi küçükse eşik gürültülü: kuyrukta 10 doğrulama örneğiyle aynı seçim
rng = np.random.default_rng(0)
secim10 = []
for tekrar in range(200):
    alt = np.concatenate([rng.choice(np.where(yv == c)[0], 10, replace=False) for c in range(C)])
    f1s = [f1_score(yv[alt] == 9, p_val[alt, 9] >= t, zero_division=0) for t in aday]
    secim10.append(aday[int(np.argmax(f1s))])
print(f"sınıf 9 (kamyon) eşiği, sınıf başına 10 doğrulama örneğiyle 200 tekrar: ortalama {np.mean(secim10):.3f}, "
      f"std {np.std(secim10):.3f} (100 örnekle seçilen {esik[9]:.2f})")

# ---------------------------------------------------------------------------
# Şekiller
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
renk = ["#1f5fbf"] * 3 + ["#7a3fb5"] * 4 + ["#c2571a"] * 3
ax[0].bar(range(C), n_c, color=renk)
ax[0].set_yscale("log")
ax[0].set_xticks(range(C), SINIF, rotation=45, ha="right")
ax[0].set_ylabel("eğitim örneği (log)")
ax[0].set_title("CIFAR-10-LT, oran 100: baş (mavi), orta (mor), kuyruk (turuncu)")
for kod, st in (("ce", "o-"), ("cb", "s-"), ("odak", "^-"), ("la_kayip", "D-"), ("la_sonra_1", "v--"), ("crt", "x--")):
    ax[1].plot(range(C), sonuc[kod]["sinif"], st, label=sonuc[kod]["ad"], ms=4)
ax[1].set_xticks(range(C), SINIF, rotation=45, ha="right")
ax[1].set_ylabel("test doğruluğu")
ax[1].set_ylim(0, 1)
ax[1].legend(fontsize=7)
ax[1].set_title("sınıf başına test doğruluğu")
fig.tight_layout()
fig.savefig(CIKTI / "0017_sinif_dogruluk.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for kod, st in (("ce", "o-"), ("la_kayip", "D-"), ("ornek_q0", "s-"), ("crt", "x--")):
    ax[0].plot(n_c, normlar[kod], st, label=kod)
ax[0].set_xscale("log")
ax[0].set_xlabel("n_c (log)")
ax[0].set_ylabel("||w_c||")
ax[0].legend()
ax[0].set_title("son katman ağırlık normu")
ax[1].plot(np.log(pi), ort_logit, "o", label="CE: ortalama logit (merkezli)")
ax[1].plot(np.log(pi), z_la, "D", label="LA kaybı: ortalama logit (merkezli)")
xx = np.array([np.log(pi).min(), np.log(pi).max()])
ax[1].plot(xx, xx - np.log(pi).mean(), "k:", label="eğim 1 (ln pi_c)")
ax[1].set_xlabel("ln pi_c")
ax[1].set_ylabel("dengeli testte ortalama logit")
ax[1].legend(fontsize=8)
ax[1].set_title("logit kayması")
fig.tight_layout()
fig.savefig(CIKTI / "0017_agirlik_logit.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
nn_ = np.logspace(0, 4, 400)
for beta in (0.0, 0.9, 0.99, 0.999, 0.9999):
    ax[0].plot(nn_, etkin_sayi(nn_, beta) if beta > 0 else np.ones_like(nn_), label=f"beta={beta}")
    ax[1].plot(nn_, (1 - beta) / (1 - beta ** nn_) if beta > 0 else np.ones_like(nn_), label=f"beta={beta}")
ax[0].plot(nn_, nn_, "k:", label="E_n = n")
for a in ax:
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("n (sınıftaki örnek)")
    a.legend(fontsize=8)
ax[0].set_ylabel("E_n")
ax[0].set_title("etkin örnek sayısı")
ax[1].set_ylabel("(1 - beta) / (1 - beta^n)")
ax[1].set_title("sınıf dengeli ağırlık terimi (CB Şekil 3)")
fig.tight_layout()
fig.savefig(CIKTI / "0017_etkin_sayi.png", dpi=120)
plt.close(fig)
print("\nşekiller: 0017_sinif_dogruluk.png, 0017_agirlik_logit.png, 0017_etkin_sayi.png")
print(f"toplam süre {time.time() - t_bas:.0f} s")
