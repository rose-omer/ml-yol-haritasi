"""Ders 0036 - Poz tahmini: ViTPose ve RTMPose.

Bölümler:
  1. Gauss ısı haritası hedefi, argmax nicemleme hatası, alt piksel kod çözme (çeyrek kaydırma, log-parabol, DARK), sigma seçimi
  2. SimCC: koordinatı eksen başına sınıflandırma; yumuşak etiket, sıcaklık, nicemleme hatası, çıktı boyutu
  3. Oyuncak karşılaştırma: ısı haritası, koordinat regresyonu ve SimCC başlıkları (aynı gövde)
  4. OKS ve anahtar nokta AP'si sıfırdan; pycocotools ile karşılaştırma (sentetik veri)
  5. ViTPose (HF): UDP kırpma, ısı haritası, kendi kod çözmemiz = HF; yapı, parametre, FLOP; ölçülen sigma
  6. RTMPose (ONNX): SimCC çıktısı, kendi kod çözmemiz = rtmlib; parametre
  7. COCO val2017 kişileri: ViTPose ile RTMPose uyumu (OKS); yatay çevirme: sol-sağ değişimi
  8. Kendi videosu (vtest.avi): kare başına gecikme, iz bazlı titreşim, One Euro, düşme kuralı
  9. Şekiller

Çalıştırma (GPU): python araclar/gpu_calistir.py <python> asama-5/kod/0036_poz_tahmini.py > asama-5/kod/cikti/0036_cikti.txt
"""
import math
import sys
import time
import warnings
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch.utils.flop_counter import FlopCounterMode

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
KOD = Path(__file__).resolve().parent
KOK = KOD.parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()
torch.manual_seed(0)
np.random.seed(0)

COCO_AD = ["burun", "sol göz", "sağ göz", "sol kulak", "sağ kulak", "sol omuz", "sağ omuz", "sol dirsek",
           "sağ dirsek", "sol bilek", "sağ bilek", "sol kalça", "sağ kalça", "sol diz", "sağ diz",
           "sol ayak bileği", "sağ ayak bileği"]
# yatay çevirmede yer değiştiren çiftler (COCO sırası)
FLIP_CIFT = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
FLIP_IDX = list(range(17))
for _a, _b in FLIP_CIFT:
    FLIP_IDX[_a], FLIP_IDX[_b] = _b, _a
KEMIK = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8, 10),
         (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]


def baslik(s):
    print(f"\n=== {s} ===")


def medyan_ms(f, tekrar=15, isinma=3, gpu=False):
    for _ in range(isinma):
        f()
    ts = []
    for _ in range(tekrar):
        if gpu:
            torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        if gpu:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts))


# ------------------------------------------------------------------ 1. ısı haritası
def gauss_hedef(mu, h, w, sigma, yuvarla=False):
    """mu=(x, y) ısı haritası koordinatında (ondalık olabilir); (h, w) Gauss hedef."""
    mu = np.round(mu) if yuvarla else np.asarray(mu, dtype=np.float64)
    ys, xs = np.mgrid[0:h, 0:w]
    return np.exp(-((xs - mu[0]) ** 2 + (ys - mu[1]) ** 2) / (2 * sigma ** 2))


def argmax_coz(hm):
    y, x = np.unravel_index(int(hm.argmax()), hm.shape)
    return float(x), float(y)


def ceyrek_coz(hm):
    """Argmax + komşu farkının işaretine doğru çeyrek piksel (klasik sezgisel düzeltme)."""
    x, y = argmax_coz(hm)
    xi, yi = int(x), int(y)
    h, w = hm.shape
    if 0 < xi < w - 1:
        x += 0.25 * np.sign(hm[yi, xi + 1] - hm[yi, xi - 1])
    if 0 < yi < h - 1:
        y += 0.25 * np.sign(hm[yi + 1, xi] - hm[yi - 1, xi])
    return x, y


def log_parabol_1d(a, b, c):
    """Tepe b, komşular a (sol) ve c (sağ); ln h parabolünün tepe kayması (Gauss için tam)."""
    la, lb, lc = np.log(max(a, 1e-3)), np.log(max(b, 1e-3)), np.log(max(c, 1e-3))
    pay = la - lc
    payda = 2 * (la - 2 * lb + lc)
    return pay / payda if payda != 0 else 0.0


def log_parabol_coz(hm):
    x, y = argmax_coz(hm)
    xi, yi = int(x), int(y)
    h, w = hm.shape
    if 0 < xi < w - 1:
        x += log_parabol_1d(hm[yi, xi - 1], hm[yi, xi], hm[yi, xi + 1])
    if 0 < yi < h - 1:
        y += log_parabol_1d(hm[yi - 1, xi], hm[yi, xi], hm[yi + 1, xi])
    return x, y


def dark_coz(hm, bulaniklastir=False, sigma_b=0.8, yaricap=5, zirve=None):
    """ln h için 2B Taylor açılımı: d = -H^-1 g. HF ViTPose son işlemiyle aynı adımlar (bulanıklaştırma isteğe bağlı)."""
    if zirve is None:
        zirve = argmax_coz(hm)
    h = gaussian_filter(hm, sigma=sigma_b, radius=(yaricap, yaricap), axes=(0, 1)) if bulaniklastir else hm
    lg = np.log(np.clip(h, 0.001, 50))
    lg = np.pad(lg, 1, mode="edge")
    x, y = int(zirve[0]), int(zirve[1])
    xp, yp = x + 1, y + 1
    ix1, ix_ = lg[yp, xp + 1], lg[yp, xp - 1]
    iy1, iy_ = lg[yp + 1, xp], lg[yp - 1, xp]
    i0 = lg[yp, xp]
    g = np.array([0.5 * (ix1 - ix_), 0.5 * (iy1 - iy_)])
    dxx = ix1 - 2 * i0 + ix_
    dyy = iy1 - 2 * i0 + iy_
    dxy = 0.5 * (lg[yp + 1, xp + 1] - ix1 - iy1 + 2 * i0 - ix_ - iy_ + lg[yp - 1, xp - 1])
    H = np.array([[dxx, dxy], [dxy, dyy]]) + np.finfo(np.float32).eps * np.eye(2)
    d = -np.linalg.inv(H) @ g
    return float(zirve[0] + d[0]), float(zirve[1] + d[1])


def bolum1():
    baslik("1. Isı haritası hedefi, nicemleme ve alt piksel kod çözme")
    # elle örnek (1B): sigma 1, mu 3.3, x = 2, 3, 4
    mu, s = 3.3, 1.0
    h = [math.exp(-(x - mu) ** 2 / (2 * s * s)) for x in (2, 3, 4)]
    print("elle örnek 1B: h(2), h(3), h(4) =", [round(v, 4) for v in h])
    ln = [math.log(v) for v in h]
    print("  ln h =", [round(v, 4) for v in ln])
    print("  çeyrek kaydırma: 3 + 0.25 =", 3 + 0.25 * np.sign(h[2] - h[0]))
    pay, payda = ln[0] - ln[2], 2 * (ln[0] - 2 * ln[1] + ln[2])
    print(f"  log-parabol: pay {pay:.4f}, payda {payda:.4f}, kayma {pay / payda:.4f} -> {3 + pay / payda:.4f} (gerçek 3.3)")
    print("  ln h ikinci farkı:", round(ln[0] - 2 * ln[1] + ln[2], 4), "= -1/sigma^2 =", -1 / s ** 2)

    # 1) gürültüsüz: nicemleme ve alt piksel
    rng = np.random.default_rng(1)
    H, W, sg = 64, 48, 2.0
    n = 2000
    mus = np.stack([rng.uniform(4, W - 5, n), rng.uniform(4, H - 5, n)], 1)
    yontem = {"argmax": argmax_coz, "çeyrek": ceyrek_coz, "log-parabol": log_parabol_coz,
              "DARK (2B Taylor)": dark_coz}
    print(f"\ngürültüsüz Gauss hedef (sigma {sg}, ısı haritası {H}x{W}), {n} rastgele ondalık merkez; RMS hata (ısı haritası pikseli):")
    for ad, f in yontem.items():
        e = []
        for m in mus:
            x, y = f(gauss_hedef(m, H, W, sg))
            e.append((x - m[0]) ** 2 + (y - m[1]) ** 2)
        print(f"  {ad:18s} 2B RMS {math.sqrt(np.mean(e)):.4f}")
    print(f"  kuram (argmax): sqrt(2/12) = {math.sqrt(2 / 12):.4f}; eksen başına 1/sqrt(12) = {1 / math.sqrt(12):.4f}")
    print(f"  giriş pikseli (kırpma 192 genişlik, 48 sütun, adım ~4.06): argmax eksen başına {1 / math.sqrt(12) * 191 / 47:.3f} px")

    # 2) yuvarlak merkezli hedef (model bunu mükemmel öğrense bile)
    e = []
    for m in mus[:500]:
        x, y = dark_coz(gauss_hedef(m, H, W, sg, yuvarla=True))
        e.append((x - m[0]) ** 2 + (y - m[1]) ** 2)
    print(f"yuvarlanmış merkezli hedefi mükemmel öğrenen model + DARK: 2B RMS {math.sqrt(np.mean(e)):.4f} (yuvarlama hatası kalır)")

    # 3) gürültü ve sigma taraması
    print("\ngürültülü ısı haritası (N(0, 0.05) piksel gürültüsü, bulanıklaştırmasız log-parabol / DARK ve bulanık DARK), 1000 deneme:")
    print("  sigma   argmax  çeyrek  log-par  DARK   DARK+bulanık  soft-5x5")
    rs = np.random.default_rng(2)
    for sg in (0.7, 1.0, 1.5, 2.0, 3.0, 4.0):
        hata = {k: [] for k in ("argmax", "çeyrek", "logp", "dark", "darkb", "soft")}
        for _ in range(1000):
            m = np.array([rs.uniform(8, W - 9), rs.uniform(8, H - 9)])
            hm = gauss_hedef(m, H, W, sg) + rs.normal(0, 0.05, (H, W))
            hm = np.maximum(hm, 0)
            xa, ya = argmax_coz(hm)
            xi, yi = int(xa), int(ya)
            pen = hm[yi - 2:yi + 3, xi - 2:xi + 3]
            gy, gx = np.mgrid[-2:3, -2:3]
            soft = (xi + (pen * gx).sum() / pen.sum(), yi + (pen * gy).sum() / pen.sum())
            for k, (x, y) in (("argmax", (xa, ya)), ("çeyrek", ceyrek_coz(hm)), ("logp", log_parabol_coz(hm)),
                              ("dark", dark_coz(hm)), ("darkb", dark_coz(hm, True)), ("soft", soft)):
                hata[k].append((x - m[0]) ** 2 + (y - m[1]) ** 2)
        r = {k: math.sqrt(np.mean(v)) for k, v in hata.items()}
        print(f"  {sg:4.1f}   {r['argmax']:.3f}   {r['çeyrek']:.3f}   {r['logp']:.3f}   {r['dark']:.3f}   {r['darkb']:.3f}        {r['soft']:.3f}")

    # 4) UDP ve klasik koordinat eşlemesi farkı
    W_in, Wm = 192, 48
    x_hm = np.arange(Wm)
    klasik = 4.0 * x_hm
    udp = x_hm * (W_in - 1) / (Wm - 1)
    print(f"\nklasik (x_giriş = 4 x_ısı) ile UDP (x_giriş = x_ısı (W-1)/(Wm-1)) arasındaki fark: en çok {np.abs(klasik - udp).max():.2f} px (sağ kenarda); adım {(W_in - 1) / (Wm - 1):.4f}")


# ------------------------------------------------------------------ 2. SimCC
def simcc_etiket(mu_px, n_bin, k, sigma, tau=0.1, yumusat=True):
    """mu_px: giriş pikseli; kutu = mu_px * k. Gauss phi (en çok 1), sonra sıcaklıklı softmax (RTMPose denk. 3-5)."""
    r = np.arange(n_bin)
    phi = np.exp(-((mu_px * k) - r) ** 2 / (2 * sigma ** 2))
    if not yumusat:
        return phi
    e = np.exp(phi / tau - (phi / tau).max())
    return e / e.sum()


def bolum2():
    baslik("2. SimCC: koordinatı sınıflandırma olarak kurmak")
    # elle örnek: 8 kutu, k=1, mu=3.4, sigma=1
    n, mu, s = 8, 3.4, 1.0
    phi = simcc_etiket(mu, n, 1, s, yumusat=False)
    y1 = simcc_etiket(mu, n, 1, s, tau=1.0)
    y01 = simcc_etiket(mu, n, 1, s, tau=0.1)
    print("elle örnek: 8 kutu, mu=3.4, sigma=1 (k=1)")
    print("  phi            ", np.round(phi, 4).tolist())
    print("  softmax tau=1  ", np.round(y1, 4).tolist())
    print("  softmax tau=0.1", np.round(y01, 4).tolist(), " toplam", round(float(y01.sum()), 4))
    print("  argmax kutusu:", int(y01.argmax()), "(gerçek 3.4 -> kutu 3)")

    # etkin sigma: tepe yakınında phi/tau ~ (1/tau)(1 - d^2/(2 sigma^2)) -> sigma_etkin = sigma sqrt(tau)
    sig = 4.899
    r = np.arange(-30, 31)
    for tau in (1.0, 0.1):
        y = np.exp(np.exp(-r ** 2 / (2 * sig ** 2)) / tau)
        y /= y.sum()
        # log y 2. türevi tepe civarı: -1/sigma_etkin^2
        l = np.log(y)
        s2 = -1 / (l[30 + 1] - 2 * l[30] + l[30 - 1])
        print(f"  sigma={sig}, tau={tau}: tepe yakını ölçülen sigma_etkin {math.sqrt(s2):.3f}; kuram sigma*sqrt(tau) = {sig * math.sqrt(tau):.3f}")

    # RTMPose değerleri
    for ad, W_s in (("x (192 px, k=2)", 384), ("y (256 px, k=2)", 512)):
        print(f"RTMPose sigma = sqrt(W_S/16): {ad}: W_S={W_s} -> {math.sqrt(W_s / 16):.4f}")

    # nicemleme hatası: k = 1, 2, 3
    rng = np.random.default_rng(3)
    mus = rng.uniform(10, 180, 20000)
    print("\nSimCC nicemleme: eksen başına RMS hata (giriş pikseli), mükemmel etiketten argmax ile:")
    for k in (1, 2, 3, 4):
        e = []
        for m in mus[:4000]:
            y = simcc_etiket(m, 192 * k, k, math.sqrt(192 * k / 16))
            e.append((y.argmax() / k - m) ** 2)
        print(f"  k={k}: RMS {math.sqrt(np.mean(e)):.4f}; kuram 1/(k sqrt(12)) = {1 / (k * math.sqrt(12)):.4f}")
    print(f"  ısı haritası (adım 4.06 px) için: {4.0638 / math.sqrt(12):.4f}")

    # çıktı boyutu
    K = 17
    print("\nçıktı boyutu (256x192 giriş, 17 anahtar nokta):")
    print(f"  ısı haritası 64x48: {K * 64 * 48} değer; SimCC k=2: {K * (384 + 512)} değer (oran {K * 64 * 48 / (K * 896):.2f})")
    print("  yükseltilmiş ısı haritası 256x192 (aynı nicemleme ~1 px): ", K * 256 * 192, "değer;  SimCC k=2:", K * 896)

    # KL kaybı ve gradyan: elle
    logit = torch.tensor([0.5, 1.0, 2.0, 1.5, 0.2, 0.0, -0.5, -1.0])
    hedef = torch.tensor(y01, dtype=torch.float32)
    lp = F.log_softmax(logit / 0.1, dim=0)
    kl = F.kl_div(lp, hedef, reduction="sum").item()
    kl_el = float((hedef * (hedef.clamp_min(1e-12).log() - lp)).sum())
    print(f"KL(etiket || softmax(logit/tau)) torch {kl:.6f}, elle {kl_el:.6f}")


# ------------------------------------------------------------------ 3. oyuncak karşılaştırma
class Govde(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(),
                               nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU())

    def forward(self, x):
        return self.f(x)


class IsiBasi(nn.Module):
    def __init__(self):
        super().__init__()
        self.g, self.h = Govde(), nn.Conv2d(32, 1, 1)

    def forward(self, x):
        return self.h(self.g(x))[:, 0]


class RegBasi(nn.Module):
    def __init__(self):
        super().__init__()
        self.g = Govde()
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(32 * 256, 256), nn.ReLU(), nn.Linear(256, 2))

    def forward(self, x):
        return self.fc(self.g(x))


class SimccBasi(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.g = Govde()
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(32 * 256, 256), nn.ReLU())
        self.cx, self.cy = nn.Linear(256, 64 * k), nn.Linear(256, 64 * k)

    def forward(self, x):
        z = self.fc(self.g(x))
        return self.cx(z), self.cy(z)


def blob_veri(n, gen, dev):
    mu = torch.rand(n, 2, generator=gen, device=dev) * 40 + 12     # [12, 52)
    ys, xs = torch.meshgrid(torch.arange(64., device=dev), torch.arange(64., device=dev), indexing="ij")
    img = torch.exp(-((xs - mu[:, 0, None, None]) ** 2 + (ys - mu[:, 1, None, None]) ** 2) / (2 * 3.0 ** 2))
    img = img + 0.1 * torch.randn(img.shape, generator=gen, device=dev)
    return img[:, None], mu


def simcc_hedef_t(mu, k, tau=0.1):
    n_bin = 64 * k
    sg = math.sqrt(n_bin / 16)
    r = torch.arange(n_bin, device=mu.device)[None]
    phi = torch.exp(-((mu[:, None] * k + 0.5 * (k - 1)) - r) ** 2 / (2 * sg ** 2))
    return F.softmax(phi / tau, dim=1)


def bolum3():
    baslik("3. Oyuncak karşılaştırma: ısı haritası, regresyon, SimCC (aynı gövde)")
    k = 2
    gen = torch.Generator(device=DEV).manual_seed(0)
    gt = torch.Generator(device=DEV).manual_seed(123)
    xt, mut = blob_veri(4000, gt, DEV)
    ys, xs = torch.meshgrid(torch.arange(16., device=DEV), torch.arange(16., device=DEV), indexing="ij")
    sonuc = {}
    adimlar = 1500

    def egit(model, kayip_fn):
        model = model.to(DEV)
        opt = torch.optim.Adam(model.parameters(), 2e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adimlar)
        for _ in range(adimlar):
            x, mu = blob_veri(128, gen, DEV)
            loss = kayip_fn(model, x, mu)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        return model.eval()

    # ısı haritası: merkez, piksel merkezi gösterimiyle (hm = (mu + 0.5)/4 - 0.5), sigma 1.5 ısı pikseli
    def hm_kayip(m, x, mu):
        c = (mu + 0.5) / 4 - 0.5
        t = torch.exp(-((xs - c[:, 0, None, None]) ** 2 + (ys - c[:, 1, None, None]) ** 2) / (2 * 1.5 ** 2))
        return F.mse_loss(m(x), t)

    m_hm = egit(IsiBasi(), hm_kayip)
    with torch.no_grad():
        hm = m_hm(xt).cpu().numpy()
    e_arg, e_dark = [], []
    for i in range(len(hm)):
        for f, e in ((argmax_coz, e_arg), (dark_coz, e_dark)):
            x, y = f(hm[i])
            p = np.array([(x + 0.5) * 4 - 0.5, (y + 0.5) * 4 - 0.5])
            e.append(((p - mut[i].cpu().numpy()) ** 2).sum())
    sonuc["ısı haritası + argmax"] = math.sqrt(np.mean(e_arg))
    sonuc["ısı haritası + DARK"] = math.sqrt(np.mean(e_dark))
    p_hm = sum(p.numel() for p in m_hm.parameters())

    m_reg = egit(RegBasi(), lambda m, x, mu: F.l1_loss(m(x), mu / 64))
    with torch.no_grad():
        pr = m_reg(xt) * 64
    sonuc["koordinat regresyonu (L1)"] = float(((pr - mut) ** 2).sum(1).mean().sqrt())
    p_reg = sum(p.numel() for p in m_reg.parameters())

    def sc_kayip(m, x, mu):
        px, py = m(x)
        tx, ty = simcc_hedef_t(mu[:, 0], k), simcc_hedef_t(mu[:, 1], k)
        return F.kl_div(F.log_softmax(px / 0.1, 1), tx, reduction="batchmean") + \
            F.kl_div(F.log_softmax(py / 0.1, 1), ty, reduction="batchmean")

    m_sc = egit(SimccBasi(k), sc_kayip)
    with torch.no_grad():
        px, py = m_sc(xt)
    bx = (px.argmax(1).float() - 0.5 * (k - 1)) / k
    by = (py.argmax(1).float() - 0.5 * (k - 1)) / k
    sonuc[f"SimCC (k={k}) + argmax"] = float(((torch.stack([bx, by], 1) - mut) ** 2).sum(1).mean().sqrt())
    p_sc = sum(p.numel() for p in m_sc.parameters())
    print(f"{adimlar} adım, parti 128, Adam 2e-3 kosinüs; test 4000 görüntü (64x64, Gauss benek sigma 3, gürültü 0.1)")
    print("yöntem                       RMS hata (px)   parametre")
    for (ad, v), p in zip(sonuc.items(), (p_hm, p_hm, p_reg, p_sc)):
        print(f"  {ad:28s} {v:.3f}        {p}")
    print(f"  tek nicemleme tabanı (adım 4 argmax): {4 / math.sqrt(12) * math.sqrt(2):.3f} (2B)")
    return sonuc


# ------------------------------------------------------------------ 4. OKS ve AP
def sigmalar():
    from pycocotools.cocoeval import COCOeval
    return np.array(COCOeval(iouType="keypoints").params.kpt_oks_sigmas)


def oks(gt, dt, alan, sg):
    """gt, dt: (17, 3) (x, y, v); alan: s^2; sg: COCO sigma dizisi (k_i = 2 sigma_i)."""
    k = 2 * sg
    vis = gt[:, 2] > 0
    if vis.sum() == 0:
        return 0.0
    d2 = ((gt[:, :2] - dt[:, :2]) ** 2).sum(1)
    e = d2 / (2 * (alan + np.spacing(1)) * k ** 2)
    return float(np.exp(-e[vis]).mean())


def ap_hesapla(gts, dts, sg, esikler=None):
    """gts: {resim: [(kpt(17,3), alan)]}; dts: {resim: [(kpt(17,3), skor)]}. pycocotools kuralı: skora göre
    sıra, açgözlü eşleme, 101 noktalı kesinlik zarfı. Dönüş: (AP, AP50, AP75)."""
    if esikler is None:
        esikler = np.linspace(0.5, 0.95, 10)
    toplam_gt = sum(len(v) for v in gts.values())
    aps = []
    for t in esikler:
        skorlar, tp = [], []
        for r in sorted(set(dts) | set(gts)):
            d = sorted(dts.get(r, []), key=lambda z: -z[1])[:20]
            g = gts.get(r, [])
            if not d:
                continue
            ious = np.array([[oks(gk, dk, ga, sg) for gk, ga in g] for dk, _ in d]).reshape(len(d), len(g))
            alinmis = np.zeros(len(g), bool)
            for di in range(len(d)):
                esik = min(t, 1 - 1e-10)
                m = -1
                for gi in range(len(g)):
                    if alinmis[gi]:
                        continue
                    if ious[di, gi] < esik:
                        continue
                    esik = ious[di, gi]
                    m = gi
                if m >= 0:
                    alinmis[m] = True
                skorlar.append(d[di][1])
                tp.append(m >= 0)
        sira = np.argsort(-np.array(skorlar), kind="mergesort")
        tp = np.array(tp)[sira]
        ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
        rc = ctp / toplam_gt
        pr = ctp / (ctp + cfp + np.spacing(1))
        pr = pr.tolist()
        for i in range(len(pr) - 1, 0, -1):
            if pr[i] > pr[i - 1]:
                pr[i - 1] = pr[i]
        inds = np.searchsorted(rc, np.linspace(0, 1, 101), side="left")
        q = np.zeros(101)
        for ri, pi in enumerate(inds):
            if pi < len(pr):
                q[ri] = pr[pi]
        aps.append(q.mean())
    aps = np.array(aps)
    return float(aps.mean()), float(aps[0]), float(aps[5])


SABLON = np.array([[0, .06], [.03, .04], [-.03, .04], [.06, .06], [-.06, .06], [.12, .20], [-.12, .20], [.16, .36],
                   [-.16, .36], [.17, .50], [-.17, .50], [.07, .52], [-.07, .52], [.08, .74], [-.08, .74],
                   [.08, .96], [-.08, .96]])


def bolum4():
    baslik("4. OKS ve anahtar nokta AP'si sıfırdan")
    sg = sigmalar()
    print("COCO sigma_i (pycocotools):", np.round(sg, 3).tolist())
    print("k_i = 2 sigma_i:", np.round(2 * sg, 3).tolist())
    # elle örnek
    alan = 10000.0
    print("\nelle örnek: s^2 = 10000 (s = 100), üç görünür nokta, hepsinde d = 6 px")
    topl = []
    for ad, i in (("burun", 0), ("sol bilek", 9), ("sol kalça", 11)):
        k = 2 * sg[i]
        e = 36 / (2 * alan * k * k)
        topl.append(math.exp(-e))
        print(f"  {ad:10s} sigma {sg[i]:.3f} k {k:.3f}  2 s^2 k^2 = {2 * alan * k * k:.2f}  d^2/(2 s^2 k^2) = {e:.5f}  exp(-.) = {topl[-1]:.4f}")
    print(f"  OKS = ortalama = {np.mean(topl):.4f}")
    gt = np.zeros((17, 3))
    dt = np.zeros((17, 3))
    for i in (0, 9, 11):
        gt[i] = (50, 50, 2)
        dt[i] = (56, 50, 1)
    print(f"  kodla oks(): {oks(gt, dt, alan, sg):.4f}")
    # gizli (v=0) nokta sayılmaz
    gt2 = gt.copy()
    gt2[9, 2] = 0
    print(f"  sol bilek v=0 olunca: {oks(gt2, dt, alan, sg):.4f} = ({topl[0]:.4f}+{topl[2]:.4f})/2 = {(topl[0] + topl[2]) / 2:.4f}")
    print("  aynı 6 px hata nokta türüne göre farklı puan alır; ölçek s*k (piksel), s=100 için:", np.round(100 * 2 * sg, 1).tolist())

    # sentetik veri, pycocotools ile karşılaştırma
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    rng = np.random.default_rng(7)
    resim_say, kimlik = 60, 1
    imgs, anns, gts, dts, dt_list = [], [], {}, {}, []
    for r in range(1, resim_say + 1):
        imgs.append({"id": r, "width": 640, "height": 480})
        gts[r], dts[r] = [], []
        for _ in range(rng.integers(1, 5)):
            Hp = rng.uniform(60, 300)
            x0, y0 = rng.uniform(20, 300), rng.uniform(20, 150)
            kp = np.zeros((17, 3))
            kp[:, :2] = SABLON * Hp + [x0 + 0.2 * Hp, y0]
            kp[:, 2] = 2
            kp[rng.random(17) < 0.1, 2] = 0
            alan_i = 0.5 * 0.4 * Hp * Hp
            anns.append({"id": kimlik, "image_id": r, "category_id": 1, "keypoints": kp.flatten().tolist(),
                         "num_keypoints": int((kp[:, 2] > 0).sum()), "area": alan_i, "iscrowd": 0,
                         "bbox": [x0, y0, 0.4 * Hp, Hp]})
            kimlik += 1
            gts[r].append((kp, alan_i))
            if rng.random() < 0.85:               # %15 kaçırma
                sn = rng.choice([0.01, 0.02, 0.04, 0.08]) * Hp
                dk = kp.copy()
                dk[:, :2] += rng.normal(0, sn, (17, 2))
                dk[:, 2] = 1
                skor = float(np.clip(0.95 - 4 * sn / Hp + rng.normal(0, 0.05), 0.05, 0.99))
                dts[r].append((dk, skor))
                dt_list.append({"image_id": r, "category_id": 1, "keypoints": dk.flatten().tolist(), "score": skor})
        if rng.random() < 0.5:                   # yanlış pozitif
            dk = np.zeros((17, 3))
            dk[:, :2] = SABLON * 150 + rng.uniform(0, 300, 2)
            dk[:, 2] = 1
            skor = float(rng.uniform(0.05, 0.6))
            dts[r].append((dk, skor))
            dt_list.append({"image_id": r, "category_id": 1, "keypoints": dk.flatten().tolist(), "score": skor})
    ds = {"images": imgs, "annotations": anns, "categories": [{"id": 1, "name": "person", "keypoints": COCO_AD,
                                                                  "skeleton": []}]}
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = ds
        cg.createIndex()
        cd = cg.loadRes(dt_list)
        ev = COCOeval(cg, cd, "keypoints")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    ap, ap50, ap75 = ap_hesapla(gts, dts, sg)
    print(f"\nsentetik veri: {resim_say} resim, {len(anns)} gerçek kişi, {len(dt_list)} tespit")
    print(f"  pycocotools  AP {ev.stats[0]:.6f}  AP50 {ev.stats[1]:.6f}  AP75 {ev.stats[2]:.6f}")
    print(f"  bizim kodumuz AP {ap:.6f}  AP50 {ap50:.6f}  AP75 {ap75:.6f}")
    print(f"  en büyük fark {max(abs(ev.stats[0] - ap), abs(ev.stats[1] - ap50), abs(ev.stats[2] - ap75)):.2e}")
    # OKS ile hata ölçeği ilişkisi
    print("  gürültü / boy oranına göre ortalama OKS (kişi yüksekliği H, hata ~ N(0, (r H)^2) her koordinat):")
    for rr in (0.005, 0.01, 0.02, 0.04, 0.08):
        o = []
        for kp, a in [g for v in gts.values() for g in v][:120]:
            Hp = math.sqrt(a / 0.2)
            dk = kp.copy()
            dk[:, :2] += rng.normal(0, rr * Hp, (17, 2))
            o.append(oks(kp, dk, a, sg))
        print(f"    r={rr:.3f}: OKS {np.mean(o):.3f}")


# ------------------------------------------------------------------ 5. ViTPose
def kutu_cs(kutu_xywh, w=192, h=256, dolgu=1.25):
    """COCO biçimli kutu -> merkez, ölçek (piksel; en-boy oranı w/h'ye sabitlenir, dolgu çarpılır)."""
    x, y, bw, bh = kutu_xywh[:4]
    c = np.array([x + bw / 2, y + bh / 2], np.float64)
    oran = w / h
    if bw > oran * bh:
        bh = bw / oran
    else:
        bw = bh * oran
    return c, np.array([bw, bh]) * dolgu


def udp_kirp(img, c, s, w=192, h=256, donme=0.0):
    """UDP kırpma: kutunun iki ucu çıktı piksellerinin (0 ve w-1) ve (0 ve h-1) uçlarına gider."""
    sx, sy = (w - 1) / s[0], (h - 1) / s[1]
    t = math.radians(donme)
    M = np.array([[math.cos(t) * sx, -math.sin(t) * sx, sx * (-c[0] * math.cos(t) + c[1] * math.sin(t) + 0.5 * s[0])],
                  [math.sin(t) * sy, math.cos(t) * sy, sy * (-c[0] * math.sin(t) - c[1] * math.cos(t) + 0.5 * s[1])]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR)


def isi_to_resim(p, c, s, hm_w, hm_h):
    """ısı haritası koordinatı -> özgün resim koordinatı (UDP: ölçek s/(Wm-1))."""
    q = np.array(p, np.float64).copy()
    q[..., 0] = q[..., 0] * s[0] / (hm_w - 1) + c[0] - s[0] / 2
    q[..., 1] = q[..., 1] * s[1] / (hm_h - 1) + c[1] - s[1] / 2
    return q


ORT_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
ORT_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def vit_isi(model, crops_rgb):
    """crops_rgb: (B, 256, 192, 3) uint8 -> ısı haritaları (B, 17, 64, 48) numpy float32."""
    x = torch.from_numpy(np.ascontiguousarray(crops_rgb)).permute(0, 3, 1, 2).float() / 255
    x = ((x - ORT_MEAN) / ORT_STD).to(next(model.parameters()).device)
    with torch.no_grad():
        return model(pixel_values=x).heatmaps.float().cpu().numpy()


def isi_coz(hm, yontem="dark", bulanik=True):
    """hm: (B, K, H, W) -> koordinatlar (B, K, 2) ısı koordinatında ve skor (B, K)."""
    B, K = hm.shape[:2]
    p = np.zeros((B, K, 2))
    sk = np.zeros((B, K))
    for b in range(B):
        for k in range(K):
            a = argmax_coz(hm[b, k])
            sk[b, k] = hm[b, k].max()
            p[b, k] = dark_coz(hm[b, k], bulanik, zirve=a) if yontem == "dark" else a
    return p, sk


def vit_poz(model, resimler_rgb, kutular, yontem="dark", donmeler=None, flip=False, flip_degis=True, hm_don=False):
    """Her (resim, kutu) çifti için 17x2 anahtar nokta (özgün resim koordinatı), skor, ısı haritası."""
    crops, cs = [], []
    for i, (im, kt) in enumerate(zip(resimler_rgb, kutular)):
        c, s = kutu_cs(kt)
        cs.append((c, s))
        cr = udp_kirp(im, c, s)
        crops.append(cr[:, ::-1] if flip else cr)
    hm = vit_isi(model, np.stack(crops))
    if flip:
        hm = hm[..., ::-1]
        if flip_degis:
            hm = hm[:, FLIP_IDX]
        hm = np.ascontiguousarray(hm)
    p, sk = isi_coz(hm, yontem)
    out = np.stack([isi_to_resim(p[i], cs[i][0], cs[i][1], 48, 64) for i in range(len(crops))])
    return (out, sk, hm, cs) if hm_don else (out, sk)


def vit_flop_formul(n, D, M):
    return M * (24 * n * D * D + 4 * n * n * D)


def bolum5(model):
    baslik("5. ViTPose (HF usyd-community/vitpose-base-simple)")
    from transformers import VitPoseImageProcessor
    parametre = sum(p.numel() for p in model.parameters())
    bb = sum(p.numel() for p in model.backbone.parameters())
    bas = sum(p.numel() for p in model.head.parameters())
    print(f"parametre: toplam {parametre:,}; gövde (ViT-B) {bb:,}; basit çözücü {bas:,} (= 768*17*9 + 17 = {768 * 17 * 9 + 17:,})")
    print(f"klasik çözücü (2 x Deconv 4x4 256 + 1x1) parametresi: {768 * 256 * 16 + 256 + 256 * 256 * 16 + 256 + 2 * 2 * 256 + 256 * 17 + 17:,} (BN dahil, kuramsal)")
    n_tok = (256 // 16) * (192 // 16)
    print(f"jeton sayısı: {n_tok} (16x12); ısı haritası 64x48 (basit çözücü: x4 bilineer)")
    x = torch.randn(1, 3, 256, 192, device=DEV)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            model(pixel_values=x)
    olc = fc.get_total_flops()
    bloklar = vit_flop_formul(n_tok, 768, 12)
    yama = 2 * n_tok * (3 * 16 * 16) * 768
    cozucu = 2 * 64 * 48 * 768 * 17 * 9
    print(f"FLOP (2 x MAC): ölçülen {olc / 1e9:.2f} G; formül bloklar {bloklar / 1e9:.2f} + yama gömme {yama / 1e9:.3f} + çözücü {cozucu / 1e9:.3f} = {(bloklar + yama + cozucu) / 1e9:.2f} G")
    print(f"  MAC (yarısı): {olc / 2e9:.2f} G; karesel terim payı {4 * n_tok ** 2 * 768 / (24 * n_tok * 768 ** 2 + 4 * n_tok ** 2 * 768):.4f}")
    print("ölçeklenme (formül, 256x192, n=192, yalnız bloklar + 12 D^2 parametre/blok):")
    for ad, D, M in (("ViT-B", 768, 12), ("ViT-L", 1024, 24), ("ViT-H", 1280, 32)):
        print(f"  {ad}: D={D}, {M} blok; parametre ~ {M * 12 * D * D / 1e6:.0f} M; FLOP {vit_flop_formul(n_tok, D, M) / 1e9:.1f} G")
    print("  makale Tablo 2 (COCO val, algılayıcı kutularıyla; §4.1): ViTPose-B klasik 75.8 / basit 75.5; -L 78.3 / 78.2; -H 79.1 / 78.9 AP")

    # kendi UDP kırpmamız ve kod çözmemiz = HF
    from pycocotools.coco import COCO
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(KOK / "veri/coco/annotations/instances_val2017.json"))
    anns = coco.loadAnns(coco.getAnnIds(catIds=[1], iscrowd=False))
    var = {x.name for x in (KOK / "veri/coco/val2017").iterdir()}
    anns = [a for a in anns if a["area"] >= 96 ** 2 and coco.loadImgs(a["image_id"])[0]["file_name"] in var]
    anns.sort(key=lambda a: a["id"])
    print(f"\nCOCO val2017 (diskteki 500 resim): iscrowd=0 ve alan >= 96^2 olan kişi sayısı {len(anns)}")
    sec = anns[:200]
    proc = VitPoseImageProcessor.from_pretrained("usyd-community/vitpose-base-simple")
    # HF karşılaştırması: ilk 16 kişi
    fark_px, fark_oran, fark_xy, fark_hm, fark_sk = [], [], [], [], []
    for a in sec[:16]:
        info = coco.loadImgs(a["image_id"])[0]
        im = cv2.cvtColor(cv2.imread(str(KOK / "veri/coco/val2017" / info["file_name"])), cv2.COLOR_BGR2RGB)
        kutu = a["bbox"]
        girdi = proc(images=im, boxes=[[kutu]], return_tensors="pt")
        c, s = kutu_cs(kutu)
        cr = udp_kirp(im, c, s)
        bizim = ((torch.from_numpy(cr).permute(2, 0, 1).float() / 255 - ORT_MEAN[0]) / ORT_STD[0])
        dfp = (bizim - girdi.pixel_values[0]).abs()
        fark_px.append(float(dfp.mean()))
        fark_oran.append(float((dfp > 0.5).float().mean()))
        with torch.no_grad():
            hm_hf = model(pixel_values=girdi.pixel_values.to(DEV)).heatmaps.float().cpu().numpy()
        hf_kp = proc.post_process_pose_estimation(type("O", (), {"heatmaps": torch.from_numpy(hm_hf)})(), boxes=[[kutu]])[0][0]["keypoints"].numpy()
        # aynı ısı haritası, kendi kod çözmemiz
        p, _ = isi_coz(hm_hf, "dark", True)
        bizim_kp = isi_to_resim(p[0], c, s, 48, 64)
        fark_xy.append(float(np.abs(bizim_kp - hf_kp).max()))
        # tüm hat (kendi kırpma + kendi kod çözme)
        kp, _ = vit_poz(model, [im], [kutu])
        fark_hm.append(np.linalg.norm(kp[0] - hf_kp, axis=-1))
        fark_sk.append(hm_hf[0].reshape(17, -1).max(1))
    print(f"kendi UDP kırpmamız ile HF işlemcisi (16 kişi): normalleşmiş piksel farkı ortalama {np.mean(fark_px):.4f}; farkı 0.5'ten büyük piksel oranı {np.mean(fark_oran):.4f} (kenar piksellerinde scipy ve cv2 enterpolasyonu)")
    print(f"aynı ısı haritası, kendi DARK kod çözmemiz ile HF: en çok {max(fark_xy):.2e} px")
    fh, fs = np.concatenate(fark_hm), np.concatenate(fark_sk)
    print(f"kendi kırpma + kendi kod çözme ile HF tüm hat, {len(fh)} nokta: medyan fark {np.median(fh):.3f} px; farkı 0.5 px altında olanlar {np.mean(fh < 0.5):.3f}; tepe > 0.5 olan noktalarda en çok {fh[fs > 0.5].max():.3f} px; tepe <= 0.5 olanlarda en çok {fh[fs <= 0.5].max():.1f} px (zayıf tepe: iki tepe arasında argmax atlaması)")

    # kod çözme yöntemi etkisi: argmax kaymaları
    resimler, kutular = [], []
    for a in sec[:48]:
        info = coco.loadImgs(a["image_id"])[0]
        resimler.append(cv2.cvtColor(cv2.imread(str(KOK / "veri/coco/val2017" / info["file_name"])), cv2.COLOR_BGR2RGB))
        kutular.append(a["bbox"])
    kp_d, sk_d, hm_d, cs_d = vit_poz(model, resimler, kutular, "dark", hm_don=True)
    kp_a, _ = vit_poz(model, resimler, kutular, "argmax")
    fark = np.linalg.norm(kp_d - kp_a, axis=-1)
    olcek = np.array([c[1][1] / 63 for c in cs_d])     # ısı pikseli -> resim pikseli (dikey)
    print(f"\n48 kişi: DARK ile argmax arasındaki fark: ortalama {fark.mean():.3f} px, en çok {fark.max():.3f} px; ısı pikseli ~ {olcek.mean():.2f} resim pikseli")
    # sigma ölçümü: tepe yakınında ln h ikinci farkı = -1/sigma^2
    sig_olc = []
    for b in range(hm_d.shape[0]):
        for k in range(17):
            h = hm_d[b, k]
            if h.max() < 0.6:
                continue
            y, x = np.unravel_index(int(h.argmax()), h.shape)
            if 1 <= x < 47 and 1 <= y < 63 and min(h[y, x - 1], h[y, x + 1], h[y - 1, x], h[y + 1, x]) > 0.05:
                for a, bb2, cc in ((h[y, x - 1], h[y, x], h[y, x + 1]), (h[y - 1, x], h[y, x], h[y + 1, x])):
                    d2 = np.log(a) - 2 * np.log(bb2) + np.log(cc)
                    if d2 < 0:
                        sig_olc.append(math.sqrt(-1 / d2))
    print(f"ViTPose ısı haritasında ölçülen sigma (tepe >0.6, ln h ikinci farkı): medyan {np.median(sig_olc):.3f}, {len(sig_olc)} ölçüm; eğitim hedefi mmpose varsayılanı 2 (ısı pikseli)")
    print(f"  tepe değeri: medyan {np.median(sk_d):.3f}, %10-%90 aralığı {np.percentile(sk_d, 10):.3f}-{np.percentile(sk_d, 90):.3f}")
    return coco, anns


# ------------------------------------------------------------------ 6. RTMPose
class RTM:
    """rtmlib ONNX oturumu; kırpma ve kod çözme kendi kodumuzla."""

    def __init__(self):
        from rtmlib import RTMPose
        from rtmlib.tools.file import download_checkpoint
        url = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
               "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip")
        self.yol = download_checkpoint(url)
        self.m = RTMPose(self.yol, model_input_size=(192, 256), backend="onnxruntime", device="cpu")

    def isle(self, im_bgr, kutu_xyxy):
        img, c, s = self.m.preprocess(im_bgr, kutu_xyxy)
        return self.m.inference(img), c, s

    def kod_coz(self, cikti, c, s, k=2.0):
        sx, sy = cikti
        x = sx[0].argmax(-1) / k
        y = sy[0].argmax(-1) / k
        skor = 0.5 * (sx[0].max(-1) + sy[0].max(-1))
        kp = np.stack([x, y], -1) / np.array([192, 256]) * s + c - s / 2
        return kp, skor

    def poz(self, im_bgr, kutular_xyxy):
        kps, sks = [], []
        for kt in kutular_xyxy:
            cikti, c, s = self.isle(im_bgr, kt)
            kp, sk = self.kod_coz(cikti, c, s)
            kps.append(kp)
            sks.append(sk)
        return np.array(kps), np.array(sks)


def bolum6(rtm):
    baslik("6. RTMPose-m (ONNX, rtmlib 0.0.16, CPU)")
    import onnx
    m = onnx.load(rtm.yol)
    toplam = sum(int(np.prod(i.dims)) for i in m.graph.initializer)
    ag = {i.name: tuple(i.dims) for i in m.graph.initializer}
    kafa = [(n, s) for n, s in ag.items() if len(s) == 2 and s in ((48, 256), (256, 1152), (512, 256), (256, 384), (256, 512))]
    print(f"parametre (ONNX başlangıç değerleri): {toplam:,} (makale Şekil 3: 13.59 M)")
    print("  başlık ağırlıkları:", [s for _, s in kafa])
    print(f"  SimCC sınıflandırıcıları: x 256*384 = {256 * 384:,}, y 256*512 = {256 * 512:,} ağırlık (toplam {256 * 384 + 256 * 512:,}); makalede 17 x (512+384) çıktı")
    print(f"  GAU öncesi tam bağlı katman: 48 -> 256 (6x8 = 48 konum, 17 anahtar nokta kanalı)")


# ------------------------------------------------------------------ 7. COCO üstünde uyum ve çevirme
def bolum7(model, rtm, coco, anns):
    baslik("7. COCO val2017 kişilerinde ViTPose ile RTMPose uyumu; yatay çevirme")
    sg = sigmalar()
    sec = anns[:160]
    resimler, kutular, alanlar = [], [], []
    onbellek = {}
    for a in sec:
        info = coco.loadImgs(a["image_id"])[0]
        if info["file_name"] not in onbellek:
            onbellek[info["file_name"]] = cv2.imread(str(KOK / "veri/coco/val2017" / info["file_name"]))
        resimler.append(onbellek[info["file_name"]])
        kutular.append(a["bbox"])
        alanlar.append(a["area"])
    rgb = [cv2.cvtColor(r, cv2.COLOR_BGR2RGB) for r in resimler]
    kp_v = []
    for i in range(0, len(sec), 16):
        kp, _ = vit_poz(model, rgb[i:i + 16], kutular[i:i + 16])
        kp_v.extend(kp)
    kp_v = np.array(kp_v)
    kp_r = []
    sk_r = []
    for im, kt in zip(resimler, kutular):
        k, s = rtm.poz(im, [[kt[0], kt[1], kt[0] + kt[2], kt[1] + kt[3]]])
        kp_r.append(k[0])
        sk_r.append(s[0])
    kp_r, sk_r = np.array(kp_r), np.array(sk_r)
    o = []
    for i in range(len(sec)):
        g = np.concatenate([kp_v[i], np.full((17, 1), 2.0)], 1)
        d = np.concatenate([kp_r[i], np.ones((17, 1))], 1)
        o.append(oks(g, d, alanlar[i], sg))
    o = np.array(o)
    print(f"{len(sec)} kişi (GT kutu, alan >= 96^2); OKS(ViTPose-B, RTMPose-m), s^2 = COCO alanı, 17 nokta görünür sayıldı")
    print(f"  ortalama OKS {o.mean():.4f}; medyan {np.median(o):.4f}; OKS>=0.5: {(o >= 0.5).mean():.3f}; >=0.75: {(o >= 0.75).mean():.3f}; >=0.9: {(o >= 0.9).mean():.3f}")
    d = np.linalg.norm(kp_v - kp_r, axis=-1) / np.sqrt(np.array(alanlar))[:, None]
    k_i = 2 * sg
    print("  anahtar nokta başına medyan fark / sqrt(alan) ve bunun k_i'ye oranı (OKS'te payda 2 s^2 k^2):")
    for j in range(17):
        print(f"    {COCO_AD[j]:16s} {np.median(d[:, j]):.4f}   /k = {np.median(d[:, j]) / k_i[j]:.3f}")
    print(f"  ViTPose-B skoru (tepe) ile RTMPose SimCC skoru arasında Spearman: ", end="")
    from scipy.stats import spearmanr
    # ViTPose skorları
    sk_v = []
    for i in range(0, len(sec), 16):
        _, s = vit_poz(model, rgb[i:i + 16], kutular[i:i + 16])
        sk_v.extend(s)
    sk_v = np.array(sk_v)
    print(f"{spearmanr(sk_v.flatten(), sk_r.flatten())[0]:.3f}")

    # yatay çevirme: sol-sağ değişimi
    for ad, deg in (("doğru (ısı haritası çevir + sol-sağ değiştir)", True), ("yanlış (yalnız çevir, kanalları değiştirme)", False)):
        ks = []
        for i in range(0, len(sec), 16):
            kp, _ = vit_poz(model, rgb[i:i + 16], kutular[i:i + 16], flip=True, flip_degis=deg)
            ks.extend(kp)
        ks = np.array(ks)
        oo = []
        for i in range(len(sec)):
            g = np.concatenate([kp_v[i], np.full((17, 1), 2.0)], 1)
            dd = np.concatenate([ks[i], np.ones((17, 1))], 1)
            oo.append(oks(g, dd, alanlar[i], sg))
        print(f"  çevrilmiş girdi, {ad}: OKS(özgün, çevrilmiş) ortalama {np.mean(oo):.4f}, >=0.9 oranı {(np.array(oo) >= 0.9).mean():.3f}")
    # bayrak testi: ısı haritası ortalaması
    ortalama_fark = []
    for i in range(0, 48, 16):
        kp0, sk0, hm0, cs0 = vit_poz(model, rgb[i:i + 16], kutular[i:i + 16], hm_don=True)
        kp1, sk1, hm1, _ = vit_poz(model, rgb[i:i + 16], kutular[i:i + 16], flip=True, hm_don=True)
        ort = 0.5 * (hm0 + hm1)
        p, _ = isi_coz(ort, "dark", True)
        kp2 = np.stack([isi_to_resim(p[b], cs0[b][0], cs0[b][1], 48, 64) for b in range(len(p))])
        ortalama_fark.append(np.linalg.norm(kp2 - kp0, axis=-1).mean())
    print(f"  çevirme testi (iki ısı haritasının ortalaması): kod çözülmüş noktalar özgüne göre ortalama {np.mean(ortalama_fark):.3f} px kayar")
    print("  sol-sağ çifti indeksleri (COCO):", FLIP_CIFT)
    # gerçek sol-sağ çiftleri: şablon (x ekseni) ile test
    s_ = SABLON.copy()
    ayna = s_.copy()
    ayna[:, 0] *= -1
    print("  şablon ayna görüntüsü, kanallar değişmeden: en büyük fark", round(float(np.abs(ayna - s_).max()), 3),
          "; değişimle: ", round(float(np.abs(ayna[FLIP_IDX] - s_).max()), 3))
    return kp_v, kp_r, alanlar


# ------------------------------------------------------------------ 8. video
class BirEuro:
    """One Euro süzgeci (Casiez ve ark. 2012): hıza göre değişen kesim frekansı. Te örnekleme aralığı (sn)."""

    def __init__(self, fc_min=1.0, beta=0.01, fc_d=1.0, Te=0.1):
        self.fc_min, self.beta, self.fc_d, self.Te = fc_min, beta, fc_d, Te
        self.x = None
        self.dx = 0.0

    @staticmethod
    def alfa(fc, Te):
        tau = 1 / (2 * math.pi * fc)
        return 1 / (1 + tau / Te)

    def __call__(self, v):
        if self.x is None:
            self.x = np.array(v, np.float64)
            self.dx = np.zeros_like(self.x)
            return self.x.copy()
        d = (np.array(v) - self.x) / self.Te
        a_d = self.alfa(self.fc_d, self.Te)
        self.dx = a_d * d + (1 - a_d) * self.dx
        fc = self.fc_min + self.beta * np.abs(self.dx)
        a = 1 / (1 + (1 / (2 * math.pi * fc)) / self.Te)
        self.x = a * np.array(v) + (1 - a) * self.x
        return self.x.copy()


def ema_suz(seri, a):
    o = np.zeros_like(seri)
    o[0] = seri[0]
    for t in range(1, len(seri)):
        o[t] = a * seri[t] + (1 - a) * o[t - 1]
    return o


def bir_euro_suz(seri, fc_min, beta, Te=0.1):
    f = BirEuro(fc_min, beta, 1.0, Te)
    return np.array([f(v) for v in seri])


def titresim(seri):
    """ikinci fark büyüklüğü ortalaması (px): ||x_{t+1} - 2 x_t + x_{t-1}||."""
    return float(np.linalg.norm(seri[2:] - 2 * seri[1:-1] + seri[:-2], axis=-1).mean())


def sentetik_yol(rs, n=600, Te=1 / 30, gurultu=1.5):
    t = np.arange(n) * Te
    gercek = 100 + 30 * t + 15 * np.sin(2 * math.pi * 1.0 * t)          # yürüyüş + kol salınımı (1 Hz)
    gercek = gercek + 60 * (1 / (1 + np.exp(-(t - 10) * 8)))            # t=10 sn'de ani 60 px sıçrama (düşme gibi)
    return gercek, gercek + rs.normal(0, gurultu, n)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def govde_acisi(kp):
    """gövde (omuz ortası - kalça ortası) ile dikey arasındaki açı, derece."""
    om = 0.5 * (kp[5] + kp[6])
    ka = 0.5 * (kp[11] + kp[12])
    v = om - ka
    return math.degrees(math.atan2(abs(v[0]), abs(v[1]) + 1e-9))


def bolum8(model, rtm):
    baslik("8. Kendi videosu: gecikme, titreşim, yumuşatma, düşme kuralı")
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    det_p = AutoImageProcessor.from_pretrained("PekingU/rtdetr_r18vd")
    det = AutoModelForObjectDetection.from_pretrained("PekingU/rtdetr_r18vd").to(DEV).eval()
    vid = cv2.VideoCapture(str(KOK.parent / "asama-4/veri/opencv/vtest.avi"))
    fps = vid.get(cv2.CAP_PROP_FPS)
    N = 300
    kareler = []
    for _ in range(N):
        ok, f = vid.read()
        if not ok:
            break
        kareler.append(f)
    print(f"vtest.avi: {len(kareler)} kare, {fps:.0f} fps, {kareler[0].shape[1]}x{kareler[0].shape[0]}")

    def tespit(f):
        im = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        g = det_p(images=im, return_tensors="pt").to(DEV)
        with torch.no_grad():
            o = det(**g)
        r = det_p.post_process_object_detection(o, threshold=0.6, target_sizes=torch.tensor([im.shape[:2]]))[0]
        kk = r["boxes"][r["labels"] == 0].cpu().numpy()
        return [b for b in kk if (b[3] - b[1]) >= 60]

    # gecikme: tek kare, tek kişi
    f0 = kareler[100]
    k0 = tespit(f0)
    print(f"örnek kare 100: {len(k0)} kişi")
    ms_det = medyan_ms(lambda: tespit(f0), gpu=True)
    kb = k0[0]
    xywh = [kb[0], kb[1], kb[2] - kb[0], kb[3] - kb[1]]
    rgb0 = cv2.cvtColor(f0, cv2.COLOR_BGR2RGB)
    ms_vg = medyan_ms(lambda: vit_poz(model, [rgb0], [xywh]), gpu=True)
    ms_rc = medyan_ms(lambda: rtm.poz(f0, [list(kb)]))
    # ViTPose CPU
    mc = model.to("cpu")
    torch.set_num_threads(8)
    ms_vc = medyan_ms(lambda: vit_poz(mc, [rgb0], [xywh]), tekrar=8, isinma=2)
    model.to(DEV)
    # toplu: 6 kişi
    k6 = (k0 * 6)[:6]
    x6 = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in k6]
    ms_v6 = medyan_ms(lambda: vit_poz(model, [rgb0] * 6, x6), gpu=True)
    ms_r6 = medyan_ms(lambda: rtm.poz(f0, [list(b) for b in k6]), tekrar=8)
    print("tek kişi, bir kare (kırpma + ağ + kod çözme + koordinat dönüşümü), medyan:")
    print(f"  RT-DETR r18 (GPU) tespit              {ms_det:7.1f} ms")
    print(f"  ViTPose-B  GPU (fp32)                 {ms_vg:7.1f} ms")
    print(f"  ViTPose-B  CPU (8 iş parçacığı)       {ms_vc:7.1f} ms")
    print(f"  RTMPose-m  CPU (onnxruntime)          {ms_rc:7.1f} ms")
    print(f"6 kişi, bir kare: ViTPose-B GPU parti {ms_v6:.1f} ms; RTMPose-m CPU döngü {ms_r6:.1f} ms")
    print(f"ViTPose-B CPU / RTMPose-m CPU = {ms_vc / ms_rc:.1f}; (makale: RTMPose-m 90+ FPS i7-11700 CPU, 430+ FPS GTX 1660 Ti)")

    ort_kisi = 5.33
    print("atlamalı tespit (RTMPose §3.5): her K karede tespit, aradaki karelerde kutu önceki pozdan; kare başına ms = tespit/K + 5.33 kişi x poz")
    for K in (1, 3, 5, 10):
        print(f"  K={K:2d}: ViTPose GPU {ms_det / K + ms_v6 * ort_kisi / 6:.1f} ms; RTMPose CPU {ms_det / K + ms_r6 * ort_kisi / 6:.1f} ms")
    # tüm videoda poz ve iz
    izler = {}
    sonraki = [0]
    son_kutu = {}
    kare_poz = []
    t_toplam = {"det": 0.0, "vit": 0.0, "rtm": 0.0}
    for fi, f in enumerate(kareler):
        t = time.perf_counter()
        kut = tespit(f)
        t_toplam["det"] += time.perf_counter() - t
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        if not kut:
            kare_poz.append(None)
            continue
        xy = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in kut]
        t = time.perf_counter()
        kv, sv = vit_poz(model, [rgb] * len(kut), xy)
        torch.cuda.synchronize()
        t_toplam["vit"] += time.perf_counter() - t
        t = time.perf_counter()
        kr, sr = rtm.poz(f, [list(b) for b in kut])
        t_toplam["rtm"] += time.perf_counter() - t
        kare_poz.append((kut, kv, sv, kr, sr))
        # iz eşleme (açgözlü IoU)
        kullan = set()
        for bi, b in enumerate(kut):
            en, ek = 0.3, None
            for kid, (kb2, fson) in son_kutu.items():
                if kid in kullan or fi - fson > 2:
                    continue
                v = iou(b, kb2)
                if v > en:
                    en, ek = v, kid
            if ek is None:
                ek = sonraki[0]
                sonraki[0] += 1
            kullan.add(ek)
            son_kutu[ek] = (b, fi)
            izler.setdefault(ek, []).append((fi, kv[bi], sv[bi], kr[bi], sr[bi], b))
    n_kare = sum(1 for k in kare_poz if k is not None)
    n_kisi = sum(len(k[0]) for k in kare_poz if k is not None)
    print(f"\n{len(kareler)} karede {n_kisi} kişi tespiti (kare başına ortalama {n_kisi / len(kareler):.2f}); toplam süre (kişi sayısına bağlı):")
    for ad, v in t_toplam.items():
        print(f"  {ad}: kare başına ortalama {1000 * v / len(kareler):.1f} ms")
    uzun = {k: v for k, v in izler.items() if len(v) >= 30 and all(v[i + 1][0] - v[i][0] == 1 for i in range(len(v) - 1))}
    print(f"{len(izler)} iz; kesintisiz 30+ karelik iz sayısı {len(uzun)}")

    # titreşim
    def iz_dizi(v, k):
        return np.array([x[k] for x in v])   # (T, 17, 2)

    jv, jr, jvs, jrs, fark, sapma = [], [], [], [], [], []
    ornek = None
    for kid, v in uzun.items():
        kv_ = iz_dizi(v, 1)
        kr_ = iz_dizi(v, 3)
        for j in range(17):
            jv.append(titresim(kv_[:, j]))
            jr.append(titresim(kr_[:, j]))
            fark.append(np.linalg.norm(kv_[:, j] - kr_[:, j], axis=-1).mean())
            sv_ = bir_euro_suz(kv_[:, j], 1.0, 0.05, 1 / fps)
            jvs.append(titresim(sv_))
            sapma.append(np.linalg.norm(sv_ - kv_[:, j], axis=-1).mean())
            jrs.append(titresim(bir_euro_suz(kr_[:, j], 1.0, 0.05, 1 / fps)))
        if ornek is None:
            ornek = (kid, kv_, kr_)
    print(f"titreşim = ortalama ||x_(t+1) - 2 x_t + x_(t-1)|| (px), {len(uzun)} iz x 17 nokta (gerçek hareket de içerir):")
    print(f"  ViTPose-B  ham {np.mean(jv):.3f}  One Euro(1.0, 0.05) sonrası {np.mean(jvs):.3f}")
    print(f"  RTMPose-m  ham {np.mean(jr):.3f}  One Euro(1.0, 0.05) sonrası {np.mean(jrs):.3f}")
    print(f"  One Euro süzgecinin ViTPose ham noktasından ortalama sapması {np.mean(sapma):.2f} px")
    print(f"  iki modelin aynı noktada ortalama uzaklığı {np.mean(fark):.2f} px (kişi yüksekliği ~ {np.mean([b[3] - b[1] for v in uzun.values() for *_, b in v]):.0f} px)")

    # sentetik: doğru yol ile süzgeç karşılaştırması
    print("\nsentetik yol (yürüyüş 30 px/sn + 1 Hz kol salınımı 15 px + t=10 sn'de 60 px sıçrama; gürültü sigma 1.5 px; 30 fps):")
    TE = 1 / 30
    rs = np.random.default_rng(5)
    ger, olc_ = sentetik_yol(rs)
    ger2, olc2 = sentetik_yol(np.random.default_rng(6))
    t = np.arange(len(ger)) * TE

    def rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    def gecikme(sz, gercek):
        """sıçramadan sonra süzülmüş sinyalin, gerçek sinyalin sıçrama öncesine +40 px düzeyine ulaştığı andan farkı (sn)."""
        i0 = int(round(10 / TE))
        hedef = gercek[i0 - 1] + 40
        tg = next(j for j in range(i0, len(gercek)) if gercek[j] >= hedef)
        for j in range(i0, len(sz)):
            if sz[j] >= hedef:
                return (j - tg) * TE
        return float("nan")

    def satir(ad, sz, gercek):
        gec = gecikme(sz, gercek)
        # RMSE sıçrama dışı bölgede
        m = (t < 9) | (t > 12)
        print(f"  {ad:26s} RMSE {rmse(sz[m], gercek[m]):.3f}   sıçrama gecikmesi {gec:.2f} sn   titreşim {titresim(sz[:, None]):.3f}")

    satir("gerçek yol (alt sınır)", ger, ger)
    satir("ham ölçüm", olc_, ger)
    for a in (0.5, 0.3, 0.15):
        satir(f"EMA alfa={a}", ema_suz(olc_, a), ger)
    en_iyi = None
    print("  One Euro ızgara (fc_min, beta), ilk yolda RMSE (sıçrama dışı):")
    m = (t < 9) | (t > 12)
    for fcm in (0.3, 1.0, 3.0, 10.0):
        satir_ = []
        for beta in (0.0, 0.01, 0.05, 0.2, 1.0):
            r = rmse(bir_euro_suz(olc_, fcm, beta, TE)[m], ger[m])
            satir_.append(r)
            if en_iyi is None or r < en_iyi[0]:
                en_iyi = (r, fcm, beta)
        print(f"    fc_min {fcm:3.1f}: " + "  ".join(f"beta {b}: {r:.3f}" for b, r in zip((0.0, 0.01, 0.05, 0.2, 1.0), satir_)))
    print(f"  en iyi: fc_min {en_iyi[1]}, beta {en_iyi[2]}  (ilk yolda); ikinci yolda (başka tohum):")
    satir("ham ölçüm (2. yol)", olc2, ger2)
    satir(f"One Euro {en_iyi[1]}, {en_iyi[2]} (2. yol)", bir_euro_suz(olc2, en_iyi[1], en_iyi[2], TE), ger2)
    satir("One Euro 1.0, 0.05 (2. yol)", bir_euro_suz(olc2, 1.0, 0.05, TE), ger2)
    satir("EMA alfa=0.3 (2. yol)", ema_suz(olc2, 0.3), ger2)

    # düşme kuralı
    print("\ndüşme kuralı: gövde açısı > 60 derece en az 5 ardışık kare (10 fps: 0.5 sn) ve gövde açısı bir önceki saniyede < 30 dereceydi")
    ac_dik, ac_yat = [], []
    kare_ornek = None
    rot_say = 0
    for fi in range(0, len(kareler), 3):
        kp = kare_poz[fi]
        if kp is None:
            continue
        kut, kv, sv, kr, sr = kp
        for bi in range(len(kut)):
            if sv[bi][[5, 6, 11, 12]].min() > 0.3:
                ac_dik.append(govde_acisi(kv[bi]))
        # kareyi 90 derece saat yönünde döndür; kutuları dönüştür
        f = kareler[fi]
        rot = cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE)
        Hh = f.shape[0]
        kut_r = [[Hh - b[3], b[0], Hh - b[1], b[2]] for b in kut]
        xy = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in kut_r]
        kvr, svr = vit_poz(model, [cv2.cvtColor(rot, cv2.COLOR_BGR2RGB)] * len(kut), xy)
        for bi in range(len(kut)):
            if svr[bi][[5, 6, 11, 12]].min() > 0.3:
                ac_yat.append(govde_acisi(kvr[bi]))
        rot_say += 1
    ac_dik, ac_yat = np.array(ac_dik), np.array(ac_yat)
    print(f"  doğal kareler: {len(ac_dik)} kişi-kare, gövde açısı medyan {np.median(ac_dik):.1f}; > 60 derece oranı {(ac_dik > 60).mean():.3f}")
    print(f"  90 derece döndürülmüş kareler (yatay duruş benzetimi): {len(ac_yat)} kişi-kare, medyan {np.median(ac_yat):.1f}; > 60 derece oranı {(ac_yat > 60).mean():.3f}")
    print("  (gerçek düşme videosu yok: döndürme yalnız kuralın yatay duruşu yakaladığını gösterir, düşmenin doğru tespitini değil)")
    # olay kuralı: kare serisi üstünde
    def olay(acilar, esik=60, ardisik=5, once=30, once_n=10):
        for t in range(ardisik - 1, len(acilar)):
            if (acilar[t - ardisik + 1:t + 1] > esik).all():
                gecmis = acilar[max(0, t - ardisik + 1 - once_n):t - ardisik + 1]
                if len(gecmis) and gecmis.min() < once:
                    return t
        return None

    dik = np.full(60, 8.0) + np.random.default_rng(0).normal(0, 3, 60)
    ser = np.concatenate([dik, np.linspace(8, 80, 6), np.full(20, 80.0)])
    print(f"  sentetik açı dizisi (60 kare dik, 6 karede yatay, 20 yatay): olay karesi {olay(ser)} (düşme başlangıcı 60-66)")
    return kareler, kare_poz, uzun, izler, ornek, (ms_det, ms_vg, ms_vc, ms_rc), (ger, olc_, bir_euro_suz(olc_, en_iyi[1], en_iyi[2], TE), ema_suz(olc_, 0.3))


# ------------------------------------------------------------------ 9. şekiller
def iskelet_ciz(f, kp, renk, sk=None, esik=0.3):
    for a, b in KEMIK:
        if sk is None or (sk[a] > esik and sk[b] > esik):
            cv2.line(f, tuple(int(v) for v in kp[a]), tuple(int(v) for v in kp[b]), renk, 2, cv2.LINE_AA)
    for i, p in enumerate(kp):
        if sk is None or sk[i] > esik:
            cv2.circle(f, (int(p[0]), int(p[1])), 3, (255, 255, 255), -1, cv2.LINE_AA)


def sekiller(kareler, kare_poz, ms, sentetik, ornek):
    baslik("9. Şekiller")
    # Şekil: ısı haritası ve SimCC
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    mu = np.array([20.3, 31.6])
    hm = gauss_hedef(mu, 64, 48, 2.0)
    ax[0].imshow(hm[22:42, 10:30], cmap="viridis", extent=(9.5, 29.5, 41.5, 21.5))
    ax[0].plot(*mu, "r+", ms=14, label="gerçek (20.3; 31.6)")
    ax[0].plot(*argmax_coz(hm), "wx", ms=10, label="argmax (20; 32)")
    ax[0].plot(*dark_coz(hm), "m.", ms=8, label="DARK")
    ax[0].set_title("Gauss hedef (sigma 2), 64x48 ısı haritası kesiti")
    ax[0].legend(fontsize=8)
    rng = np.random.default_rng(1)
    e_a, e_d = [], []
    for _ in range(1500):
        m = np.array([rng.uniform(4, 43), rng.uniform(4, 59)])
        h = gauss_hedef(m, 64, 48, 2.0)
        e_a.append(np.linalg.norm(np.array(argmax_coz(h)) - m))
        e_d.append(np.linalg.norm(np.array(dark_coz(h)) - m))
    ax[1].hist(e_a, 40, alpha=.7, label=f"argmax (RMS {math.sqrt(np.mean(np.square(e_a))):.3f})")
    ax[1].hist(np.maximum(e_d, 1e-8), 40, alpha=.7, color="C1", label="DARK (gürültüsüz hata < 1e-6)")
    ax[1].set_xlabel("2B hata (ısı pikseli)")
    ax[1].legend(fontsize=8)
    ax[1].set_title("nicemleme hatası")
    r = np.arange(384)
    mu_px = 70.3
    for tau, c in ((None, "C0"), (1.0, "C1"), (0.1, "C2")):
        if tau is None:
            y = simcc_etiket(mu_px, 384, 2, math.sqrt(384 / 16), yumusat=False)
            ax[2].plot(r[120:160] / 2, y[120:160], c, label="Gauss phi (sigma 4.9 kutu)")
        else:
            y = simcc_etiket(mu_px, 384, 2, math.sqrt(384 / 16), tau=tau)
            ax[2].plot(r[120:160] / 2, y[120:160] / y.max(), c, label=f"softmax(phi/tau), tau={tau} (tepeye bölünmüş)")
    ax[2].axvline(mu_px, color="r", lw=.8)
    ax[2].set_xlabel("giriş pikseli x")
    ax[2].legend(fontsize=8)
    ax[2].set_title("SimCC yumuşak etiketi (k=2)")
    ax[2].set_xlim(60, 80)
    fig.tight_layout()
    fig.savefig(CIKTI / "0036_isi_haritasi.png", dpi=110)
    plt.close(fig)

    # Şekil: iskelet karşılaştırması
    fi = next(i for i in (100, 140, 180, 60) if kare_poz[i] is not None and len(kare_poz[i][0]) >= 1)
    kut, kv, sv, kr, sr = kare_poz[fi]
    kb = np.array(kut)
    x0, y0 = max(int(kb[:, 0].min()) - 25, 0), max(int(kb[:, 1].min()) - 25, 0)
    x1, y1 = min(int(kb[:, 2].max()) + 25, kareler[fi].shape[1]), min(int(kb[:, 3].max()) + 25, kareler[fi].shape[0])
    sc = 4
    kes = cv2.resize(kareler[fi][y0:y1, x0:x1], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    fa, fb = kes.copy(), kes.copy()
    ofs = np.array([x0, y0])
    for bi in range(len(kut)):
        iskelet_ciz(fa, (kv[bi] - ofs) * sc, (0, 160, 255), sv[bi], 0.3)
        iskelet_ciz(fb, (kr[bi] - ofs) * sc, (80, 200, 60), sr[bi], 0.3)
    cv2.putText(fa, "ViTPose-B", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 160, 255), 2)
    cv2.putText(fb, "RTMPose-m", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 200, 60), 2)
    cv2.imwrite(str(CIKTI / "0036_iskelet.png"), np.concatenate([fa, fb], 1))

    # Şekil: gecikme ve titreşim
    ger, olc_, oe, ema = sentetik
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ad = ["tespit\n(GPU)", "ViTPose-B\nGPU", "ViTPose-B\nCPU", "RTMPose-m\nCPU"]
    ax[0].bar(ad, ms, color=["gray", "C1", "C1", "C2"])
    ax[0].set_yscale("log")
    ax[0].set_ylabel("ms (tek kişi, medyan)")
    for i, v in enumerate(ms):
        ax[0].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    ax[0].set_title("kişi başına gecikme")
    t = np.arange(len(ger)) * 0.1
    ax[1].plot(t, olc_, ".", ms=3, color="gray", label="gürültülü ölçüm")
    ax[1].plot(t, ger, "k", lw=1, label="gerçek")
    ax[1].plot(t, ema, "C1", label="EMA 0.3")
    ax[1].plot(t, oe, "C2", label="One Euro")
    ax[1].set_xlim(8, 14)
    ax[1].set_ylim(120, 230)
    ax[1].legend(fontsize=8)
    ax[1].set_title("sıçramada süzgeç gecikmesi (sentetik)")
    ax[1].set_xlabel("sn")
    kid, kv_, kr_ = ornek
    j = 10
    tt = np.arange(len(kv_)) / 10
    ax[2].plot(tt, kv_[:, j, 0], label="ViTPose-B", color="C1")
    ax[2].plot(tt, kr_[:, j, 0], label="RTMPose-m", color="C2")
    ax[2].plot(tt, bir_euro_suz(kv_[:, j], 1.0, 0.05)[:, 0], "k--", lw=1, label="ViTPose + One Euro")
    ax[2].set_title(f"vtest.avi, iz {kid}, sağ bilek x")
    ax[2].set_xlabel("sn")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0036_gecikme_titresim.png", dpi=110)
    plt.close(fig)
    print("yazıldı: 0036_isi_haritasi.png, 0036_iskelet.png, 0036_gecikme_titresim.png")


def main():
    print("Ders 0036 - Poz tahmini: ViTPose ve RTMPose")
    import onnxruntime
    import transformers
    import rtmlib
    print(f"torch {torch.__version__}, transformers {transformers.__version__}, onnxruntime {onnxruntime.__version__}, rtmlib {rtmlib.__version__ if hasattr(rtmlib, '__version__') else '0.0.16'}, cv2 {cv2.__version__}")
    print(f"cihaz {DEV}: {torch.cuda.get_device_name(0) if DEV == 'cuda' else 'cpu'}; ağırlıklar: usyd-community/vitpose-base-simple, RTMPose-m body7 256x192 ONNX")
    bolum1()
    bolum2()
    bolum3()
    bolum4()
    from transformers import VitPoseForPoseEstimation
    model = VitPoseForPoseEstimation.from_pretrained("usyd-community/vitpose-base-simple").to(DEV).eval()
    coco, anns = bolum5(model)
    rtm = RTM()
    bolum6(rtm)
    bolum7(model, rtm, coco, anns)
    kareler, kare_poz, uzun, izler, ornek, ms, sent = bolum8(model, rtm)
    sekiller(kareler, kare_poz, ms, sent, ornek)
    if DEV == "cuda":
        print(f"\ntepe GPU belleği {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print(f"toplam süre {time.time() - T0:.0f} sn")


if __name__ == "__main__":
    main()
