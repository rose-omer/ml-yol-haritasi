"""Ders 0029 — RAFT: öğrenilmiş optik akış.

Bölümler:
  1. Elle örnek: 4 x 4 korelasyon hacmi, 2 düzeyli piramit, r = 1 bakma (NumPy)
  2. NumPy korelasyon + piramit + bakma, torchvision CorrBlock ile karşılaştırma;
     havuzlamanın doğrusallığı (öznitelik havuzlama = korelasyon havuzlama); bellek hesabı
  3. ConvGRU: elle skaler örnek; NumPy ConvGRU ile torchvision ConvGRU karşılaştırması
  4. Dışbükey yukarı örnekleme: elle örnek; NumPy ile torchvision upsample_flow;
     hareket sınırında ikili doğrusal ile dışbükey birleşim
  5. Üstel ağırlıklı dizi kaybı: elle örnek ve ağırlıklar
  6. raft_small: parametre sayısı, ağırlık bilgisi, gerçek özniteliklerle korelasyon haritası
  7. TUM fr1_xyz: derinlik + yer gerçeği pozundan geometrik akış; RAFT ve Farnebäck EPE
     (kare aralığı taraması, dokusuz bölge, örtülme)
  8. Bilinen öteleme + dönme ile sentetik çift: büyük harekette RAFT ve Farnebäck
  9. Yineleme sayısı: EPE, ms ve güncelleme büyüklüğü; Farnebäck ms; CPU ms

Bu derste kamera videosu yerine TUM RGB-D fr1_xyz kareleri kullanılır.
GPU betiği: araclar/gpu_calistir.py ile çalıştırılır. Süreler bu makineye özgüdür.
"""
import math
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
from torchvision.models.optical_flow.raft import ConvGRU, CorrBlock
from torchvision.models.optical_flow._utils import upsample_flow
from torchvision.utils import flow_to_image

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
TUM = KOK.parent / "veri" / "tum" / "rgbd_dataset_freiburg1_xyz"
TUM_ADRES = "https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download (fr1/xyz)"

np.set_printoptions(precision=6, suppress=True, linewidth=110)
torch.manual_seed(0)
RNG = np.random.default_rng(0)
cv2.setRNGSeed(0)
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"

K_TUM = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])
D_TUM = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])
DERINLIK_OLCEK = 5000.0                    # TUM: 16 bit değer / 5000 = metre


def gecti(kosul):
    return "GEÇTİ" if kosul else "KALDI"


# ---------------------------------------------------------------------------
# 1-2. Korelasyon hacmi, piramit ve bakma (NumPy)
# ---------------------------------------------------------------------------
def korelasyon_hacmi(g1, g2, olcekle=False):
    """RAFT (1): C[i,j,k,l] = sum_h g1[i,j,h] g2[k,l,h]. g: (H, W, D)."""
    C = np.einsum("ijh,klh->ijkl", g1, g2)
    if olcekle:                            # torchvision / resmî kod: 1/sqrt(D)
        C = C / math.sqrt(g1.shape[2])
    return C


def piramit(C, L):
    """Son iki boyutu 2 x 2 ortalama havuzla; L düzey (C^1 = C)."""
    duzeyler = [C]
    for _ in range(L - 1):
        H, W, h, w = C.shape
        h2, w2 = h // 2, w // 2            # avg_pool2d gibi: tek kalan satır/sütun atılır
        C = C[:, :, :2 * h2, :2 * w2].reshape(H, W, h2, 2, w2, 2).mean(axis=(3, 5))
        duzeyler.append(C)
    return duzeyler


def bilineer(harita, x, y):
    """grid_sample(align_corners=True, padding='zeros') ile aynı: dışarıdaki komşu 0."""
    h, w = harita.shape
    x0, y0 = math.floor(x), math.floor(y)
    ax, ay = x - x0, y - y0
    toplam = 0.0
    for yy, wy in ((y0, 1 - ay), (y0 + 1, ay)):
        for xx, wx in ((x0, 1 - ax), (x0 + 1, ax)):
            if 0 <= xx < w and 0 <= yy < h:
                toplam += wy * wx * harita[yy, xx]
    return toplam


def bak(duzeyler, i, j, x, y, r):
    """Piksel (i, j) için x' = (x, y) çevresinde (2r+1)^2'lik kare ızgara, her düzeyde.
    Sıra torchvision ile aynı: dış döngü x kayması, iç döngü y kayması."""
    cikti = []
    for k, Ck in enumerate(duzeyler):
        cx, cy = x / 2 ** k, y / 2 ** k   # düzey k'da koordinat 2^k'ya bölünür
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                cikti.append(bilineer(Ck[i, j], cx + dx, cy + dy))
    return np.array(cikti)


def bolum_1_2():
    print("=== 1. Elle örnek: 4 x 4 korelasyon, 2 düzey, r = 1 ===")
    A = np.array([[1, 0, 2, 1], [0, 3, 1, 0], [2, 1, 0, 1], [1, 0, 1, 2]], float)
    B = np.array([[0, 1, 0, 1], [1, 0, 2, 1], [0, 2, 1, 0], [1, 1, 0, 0]], float)
    g2 = np.stack([A, B], axis=2)                       # (4, 4, 2): I2 öznitelikleri
    g1 = RNG.normal(size=(4, 4, 2))                     # I1 öznitelikleri (rastgele)
    g1[1, 1] = (1.0, 2.0)                               # incelenen piksel p = (satır 1, sütun 1)
    C = korelasyon_hacmi(g1, g2)
    print("g1(p) = (1, 2);  C[p] = A + 2B =\n", C[1, 1])
    duz = piramit(C, 2)
    print("C^2[p] (2 x 2 ortalama) =\n", duz[1][1, 1])
    x, y = 1.0 + 0.5, 1.0 + 1.0                         # akış f = (0.5, 1.0) -> x' = (1.5, 2.0)
    deger = bak(duz, 1, 1, x, y, 1)
    print(f"x' = ({x}, {y}); düzey 1 örnek noktaları x in {{0.5, 1.5, 2.5}}, y in {{1, 2, 3}}")
    print("düzey 1 bakma (dış x, iç y) =", deger[:9])
    print(f"düzey 2: x'/2 = ({x / 2}, {y / 2}); bakma =", deger[9:])
    # torchvision CorrBlock ile aynı mı? (resmî kod 1/sqrt(D) ile ölçekler)
    cb = CorrBlock(num_levels=2, radius=1)
    t1 = torch.from_numpy(g1).permute(2, 0, 1)[None].float()
    t2 = torch.from_numpy(g2).permute(2, 0, 1)[None].float()
    cb.build_pyramid(t1, t2)
    koord = torch.stack(torch.meshgrid(torch.arange(4.), torch.arange(4.), indexing="ij")[::-1])[None]
    koord[0, 0, 1, 1] += 0.5
    koord[0, 1, 1, 1] += 1.0
    tv = cb.index_pyramid(koord)[0, :, 1, 1].numpy()
    fark = np.abs(tv - deger / math.sqrt(2)).max()
    print(f"torchvision CorrBlock (x sqrt(D)) = {tv * math.sqrt(2)}")
    print(f"NumPy / sqrt(D) ile fark {fark:.2e} (eşik 1e-6): {gecti(fark < 1e-6)}")

    print("\n=== 2. Rastgele 16 x 16, D = 8, L = 4, r = 3: NumPy ile CorrBlock ===")
    H = W = 16
    D = 8
    g1 = RNG.normal(size=(H, W, D)).astype(np.float32)
    g2 = RNG.normal(size=(H, W, D)).astype(np.float32)
    akis = RNG.uniform(-5, 5, size=(H, W, 2)).astype(np.float32)
    C = korelasyon_hacmi(g1.astype(float), g2.astype(float), olcekle=True)
    duz = piramit(C, 4)
    print("düzey boyutları (son iki boyut):", [d.shape[2:] for d in duz])
    np_ozn = np.zeros((4 * 49, H, W))
    for i in range(H):
        for j in range(W):
            np_ozn[:, i, j] = bak(duz, i, j, j + akis[i, j, 0], i + akis[i, j, 1], 3)
    cb = CorrBlock(num_levels=4, radius=3)
    cb.build_pyramid(torch.from_numpy(g1).permute(2, 0, 1)[None], torch.from_numpy(g2).permute(2, 0, 1)[None])
    koord = torch.stack(torch.meshgrid(torch.arange(float(H)), torch.arange(float(W)), indexing="ij")[::-1])[None]
    koord = koord + torch.from_numpy(akis).permute(2, 0, 1)[None]
    tv = cb.index_pyramid(koord)[0].numpy()
    fark = np.abs(tv - np_ozn).max()
    print(f"bakma çıktısı {tv.shape} = L (2r+1)^2 = 4 x 49 = {4 * 49} kanal")
    print(f"NumPy ile torchvision en büyük fark {fark:.2e} (eşik 1e-4): {gecti(fark < 1e-4)}")
    # Doğrusallık: düzey m korelasyonu = g1 ile 2^m x 2^m havuzlanmış g2'nin iç çarpımı
    m = 2
    g2_havuz = g2.reshape(H // 4, 4, W // 4, 4, D).mean(axis=(1, 3))
    C_m = korelasyon_hacmi(g1.astype(float), g2_havuz.astype(float), olcekle=True)
    fark = np.abs(C_m - duz[m]).max()
    print(f"düzey {m + 1}: <g1, havuz(g2)> ile havuz(C) farkı {fark:.2e} (eşik 1e-6): {gecti(fark < 1e-6)}")

    print("\n-- bellek: float32, 1/8 çözünürlük, 4 düzeyli piramit")
    for ad, (h, w) in (("TUM 480 x 640", (480, 640)), ("Sintel 436 x 1024 (440 x 1024'e dolgu)", (440, 1024)),
                       ("1080p 1088 x 1920", (1088, 1920))):
        hh, ww = h // 8, w // 8
        N = hh * ww
        pir = sum((hh // 2 ** k) * (ww // 2 ** k) for k in range(4))
        print(f"   {ad:40s}: N = {N:6d} piksel, C^1 = {N * N * 4 / 1e6:8.1f} MB, piramit = {N * pir * 4 / 1e6:8.1f} MB"
              f" (oran {pir / N:.3f})")


# ---------------------------------------------------------------------------
# 3. ConvGRU
# ---------------------------------------------------------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def conv2d_np(x, w, b):
    """x: (Cin, H, W), w: (Cout, Cin, k, k), sıfır dolgu, adım 1 (çapraz ilinti, PyTorch gibi)."""
    cout, cin, k, _ = w.shape
    p = k // 2
    xp = np.pad(x, ((0, 0), (p, p), (p, p)))
    H, W = x.shape[1:]
    y = np.zeros((cout, H, W))
    for a in range(k):
        for c in range(k):
            y += np.einsum("oi,ihw->ohw", w[:, :, a, c], xp[:, a:a + H, c:c + W])
    return y + b[:, None, None]


def convgru_np(h, x, Wz, bz, Wr, br, Wq, bq):
    """RAFT (3)-(6)."""
    hx = np.concatenate([h, x], axis=0)
    z = sigmoid(conv2d_np(hx, Wz, bz))                                  # (3) güncelleme kapısı
    r = sigmoid(conv2d_np(hx, Wr, br))                                  # (4) sıfırlama kapısı
    q = np.tanh(conv2d_np(np.concatenate([r * h, x], axis=0), Wq, bq))  # (5) aday durum
    return (1 - z) * h + z * q, z, r, q                                 # (6)


def bolum_3():
    print("\n=== 3. ConvGRU ===")
    h0, x0 = 0.5, 1.0
    wz, wr, wq = (1.0, -0.5), (0.5, 1.0), (1.0, 2.0)                    # (h katsayısı, x katsayısı), sapma 0
    z = sigmoid(wz[0] * h0 + wz[1] * x0)
    r = sigmoid(wr[0] * h0 + wr[1] * x0)
    q = math.tanh(wq[0] * r * h0 + wq[1] * x0)
    h1 = (1 - z) * h0 + z * q
    print(f"skaler: z = {z:.6f}, r = {r:.6f}, r h = {r * h0:.6f}, q = {q:.6f}, h_t = {h1:.6f}")
    # NumPy ile torchvision ConvGRU (3 x 3, gizli 4, girdi 3)
    gru = ConvGRU(input_size=3, hidden_size=4, kernel_size=3, padding=1).double()
    h = torch.randn(1, 4, 6, 7, dtype=torch.float64)
    x = torch.randn(1, 3, 6, 7, dtype=torch.float64)
    with torch.no_grad():
        tv = gru(h, x)[0].numpy()
    p = {n: v.detach().numpy() for n, v in gru.named_parameters()}
    np_h, *_ = convgru_np(h[0].numpy(), x[0].numpy(), p["convz.weight"], p["convz.bias"],
                          p["convr.weight"], p["convr.bias"], p["convq.weight"], p["convq.bias"])
    fark = np.abs(np_h - tv).max()
    print(f"NumPy (3)-(6) ile torchvision ConvGRU farkı {fark:.2e} (eşik 1e-10): {gecti(fark < 1e-10)}")
    # Sınırlılık: |h_{t-1}| <= 1 ise |h_t| <= 1 (dışbükey birleşim)
    hh = torch.tanh(torch.randn(1, 4, 6, 7, dtype=torch.float64))
    with torch.no_grad():
        for _ in range(100):
            hh = gru(hh, 10 * torch.randn(1, 3, 6, 7, dtype=torch.float64))
    print(f"100 adım, büyük rastgele girdi: max |h| = {hh.abs().max().item():.6f} (<= 1): "
          f"{gecti(hh.abs().max().item() <= 1)}")


# ---------------------------------------------------------------------------
# 4. Dışbükey yukarı örnekleme
# ---------------------------------------------------------------------------
def disbukey_np(akis, maske, s=8):
    """akis: (2, h, w) 1/8 ölçekte; maske: (9, s, s, h, w) logit. Çıktı (2, s h, s w)."""
    _, h, w = akis.shape
    a = np.exp(maske - maske.max(axis=0, keepdims=True))
    a = a / a.sum(axis=0, keepdims=True)                 # 9 komşu üstünde softmax
    fp = np.pad(s * akis, ((0, 0), (1, 1), (1, 1)))     # akış s ile çarpılır (piksel birimi)
    cikti = np.zeros((2, s * h, s * w))
    for i in range(h):
        for j in range(w):
            komsu = fp[:, i:i + 3, j:j + 3].reshape(2, 9)  # 3 x 3 komşu, satır sırası
            for a_ in range(s):
                for b_ in range(s):
                    cikti[:, s * i + a_, s * j + b_] = komsu @ a[:, a_, b_, i, j]
    return cikti


def bolum_4():
    print("\n=== 4. Dışbükey yukarı örnekleme ===")
    komsu = np.array([[1, 1, 2], [1, 2, 2], [2, 2, 3]], float)        # x akışı, 1/8 ölçek
    logit = np.array([[0, 0, 0], [0, 2, 1], [0, 1, 1]], float)
    a = np.exp(logit) / np.exp(logit).sum()
    print("ağırlıklar (softmax) =\n", a)
    print(f"toplam = {a.sum():.6f}; sum a f = {(a * komsu).sum():.6f}; x 8 = {8 * (a * komsu).sum():.6f} piksel")
    # NumPy ile torchvision upsample_flow
    h, w = 3, 4
    akis = RNG.normal(size=(2, h, w))
    maske = RNG.normal(size=(9, 8, 8, h, w)) * 2
    np_up = disbukey_np(akis, maske)
    tv_up = upsample_flow(torch.from_numpy(akis)[None], torch.from_numpy(maske.reshape(1, 9 * 64, h, w)))[0].numpy()
    fark = np.abs(np_up - tv_up).max()
    print(f"NumPy ile torchvision upsample_flow farkı {fark:.2e} (eşik 1e-10): {gecti(fark < 1e-10)}")
    # Dışbükeylik: çıktı 3 x 3 komşuluğun en küçüğü ile en büyüğü arasında
    fp = np.pad(8 * akis, ((0, 0), (1, 1), (1, 1)), mode="edge")
    ihlal = 0
    for i in range(h):
        for j in range(w):
            blok = np_up[:, 8 * i:8 * i + 8, 8 * j:8 * j + 8]
            km = 8 * akis[:, max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]
            alt = np.minimum(km.min(axis=(1, 2)), 0)[:, None, None]       # sınırda dolgu 0
            ust = np.maximum(km.max(axis=(1, 2)), 0)[:, None, None]
            ihlal += int(((blok < alt - 1e-9) | (blok > ust + 1e-9)).sum())
    print(f"komşuluk aralığı dışına çıkan değer sayısı: {ihlal} (= 0): {gecti(ihlal == 0)}")
    # Hareket sınırı: ince çözünürlükte sol yarı 0, sağ yarı 10 piksel; sınır 1/8 hücrenin ortasından geçer
    h, w = 6, 6
    sinir = 8 * 3 + 4                                     # ince sütun 28: 3. kaba hücrenin ortası
    gercek = np.zeros((2, 8 * h, 8 * w))
    gercek[0, :, sinir:] = 10.0
    kaba = gercek[:, 4::8, 4::8] / 8                      # hücre merkezinden örnekle, 1/8 birim
    bil = 8 * F.interpolate(torch.from_numpy(kaba)[None], size=(8 * h, 8 * w), mode="bilinear",
                            align_corners=True)[0].numpy()
    maske = np.full((9, 8, 8, h, w), -30.0)              # kâhin maske: doğru taraftaki komşu
    for i in range(h):
        for j in range(w):
            for a_ in range(8):
                for b_ in range(8):
                    ic = 8 * j + b_                         # ince sütun
                    hedef = 10.0 if ic >= sinir else 0.0
                    for n, (di, dj) in enumerate([(u, v) for u in (-1, 0, 1) for v in (-1, 0, 1)]):
                        ii, jj = i + di, j + dj
                        if 0 <= ii < h and 0 <= jj < w and abs(8 * kaba[0, ii, jj] - hedef) < 1e-9:
                            maske[n, a_, b_, i, j] = 0.0
    dis = disbukey_np(kaba, maske)
    hata_b = np.abs(bil[0] - gercek[0])
    hata_d = np.abs(dis[0] - gercek[0])
    print(f"sınırda (sol 0, sağ 10 px): > 1 px hatalı piksel  ikili doğrusal {int((hata_b > 1).sum())}"
          f"  dışbükey (kâhin maske) {int((hata_d > 1).sum())}  (toplam {hata_b.size})")
    print(f"ortalama mutlak hata: ikili doğrusal {hata_b.mean():.4f}, dışbükey {hata_d.mean():.2e}")
    print(f"dışbükey birleşim sınırı ikili doğrusaldan keskin çiziyor mu: {gecti(hata_d.mean() < 0.1 * hata_b.mean())}")


# ---------------------------------------------------------------------------
# 5. Dizi kaybı
# ---------------------------------------------------------------------------
def dizi_kaybi(tahminler, gt, gamma=0.8):
    """RAFT (7): sum_i gamma^(T-i) ||f_gt - f_i||_1 (burada tek piksel)."""
    T = len(tahminler)
    return sum(gamma ** (T - i) * np.abs(gt - f).sum() for i, f in enumerate(tahminler, start=1))


def bolum_5():
    print("\n=== 5. Üstel ağırlıklı dizi kaybı ===")
    gt = np.array([4.0, -2.0])
    tahmin = [np.array([1.0, 0.0]), np.array([3.0, -1.0]), np.array([4.0, -2.5])]
    for i, f in enumerate(tahmin, 1):
        print(f"   i = {i}: ağırlık 0.8^{3 - i} = {0.8 ** (3 - i):.2f}, ||f_gt - f_i||_1 = {np.abs(gt - f).sum():.1f},"
              f" EPE = {np.linalg.norm(gt - f):.6f}")
    kayip = dizi_kaybi(tahmin, gt)
    print(f"kayıp = {kayip:.6f} (elle 5.3): {gecti(abs(kayip - 5.3) < 1e-12)}")
    agirlik = 0.8 ** (12 - np.arange(1, 13))
    print(f"T = 12 ağırlıklar: {np.round(agirlik, 4)}; toplam {agirlik.sum():.6f} = (1 - 0.8^12)/0.2 = "
          f"{(1 - 0.8 ** 12) / 0.2:.6f}; son yinelemenin payı {agirlik[-1] / agirlik.sum():.4f}")


# ---------------------------------------------------------------------------
# 6-9. raft_small ve TUM
# ---------------------------------------------------------------------------
def tum_listeleri():
    def oku(ad):
        return [s.split() for s in (TUM / ad).read_text().splitlines() if not s.startswith("#")]
    rgb = oku("rgb.txt")
    der = oku("depth.txt")
    gt = np.array([[float(v) for v in s] for s in oku("groundtruth.txt")])
    return rgb, der, gt


def quat_R(qx, qy, qz, qw):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def poz(gt, ts):
    """Zaman damgasında kamera -> dünya (R, t); iki yer gerçeği satırı arasında doğrusal ara değer."""
    k = int(np.searchsorted(gt[:, 0], ts))
    a, b = gt[k - 1], gt[k]
    s = (ts - a[0]) / (b[0] - a[0])
    t = (1 - s) * a[1:4] + s * b[1:4]
    q = (1 - s) * a[4:8] + s * b[4:8]                    # kısa aralık: doğrusal + normalleştirme
    q = q / np.linalg.norm(q)
    return quat_R(*q), t


def geometrik_akis(rgb, der, gt, iA, iB):
    """Derinlik (A) + iki poz -> seyrek gerçek akış. Dönüş: pA (n, 2), akış (n, 2), örtülü (n,)."""
    tA, tB = float(rgb[iA][0]), float(rgb[iB][0])
    dts = np.array([float(s[0]) for s in der])
    jA = int(np.argmin(np.abs(dts - tA)))
    jB = int(np.argmin(np.abs(dts - tB)))
    zA = cv2.imread(str(TUM / der[jA][1]), cv2.IMREAD_UNCHANGED).astype(float) / DERINLIK_OLCEK
    zB = cv2.imread(str(TUM / der[jB][1]), cv2.IMREAD_UNCHANGED).astype(float) / DERINLIK_OLCEK
    v, u = np.nonzero(zA > 0)
    z = zA[v, u]
    piks = np.stack([u, v], axis=1).astype(np.float64)
    nrm = cv2.undistortPoints(piks[:, None], K_TUM, D_TUM)[:, 0]          # bozulmasız normalleştirilmiş
    X = np.concatenate([nrm * z[:, None], z[:, None]], axis=1)          # derinlik anındaki kamera
    R_d, t_d = poz(gt, float(der[jA][0]))
    Xw = X @ R_d.T + t_d                                                 # dünya
    def izdus(ts):
        R, t = poz(gt, ts)
        Xc = (Xw - t) @ R                                                # R^T (Xw - t)
        p = cv2.projectPoints(Xc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K_TUM, D_TUM)[0][:, 0]
        return p, Xc[:, 2]
    pA, _ = izdus(tA)
    pB, zBtah = izdus(tB)
    H, W = zA.shape
    ic = (pA[:, 0] >= 0) & (pA[:, 0] <= W - 1) & (pA[:, 1] >= 0) & (pA[:, 1] <= H - 1) & \
         (pB[:, 0] >= 0) & (pB[:, 0] <= W - 1) & (pB[:, 1] >= 0) & (pB[:, 1] <= H - 1)
    pA, pB, zBtah = pA[ic], pB[ic], zBtah[ic]
    zBol = zB[np.round(pB[:, 1]).astype(int), np.round(pB[:, 0]).astype(int)]
    gecerli = zBol > 0
    ortulu = gecerli & (zBol < zBtah * 0.95)                             # önünde başka yüzey var
    gorunur = gecerli & ~ortulu
    zaman = (abs(tA - float(der[jA][0])), abs(tB - float(der[jB][0])))
    return pA[gecerli], (pB - pA)[gecerli], ortulu[gecerli], gorunur.sum(), zaman


def ornekle(akis, p):
    """Yoğun akıştan (H, W, 2) p (n, 2) noktalarında ikili doğrusal örnek (NumPy)."""
    H, W = akis.shape[:2]
    x = np.clip(p[:, 0], 0, W - 1 - 1e-9)
    y = np.clip(p[:, 1], 0, H - 1 - 1e-9)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return ((1 - fy) * ((1 - fx) * akis[y0, x0] + fx * akis[y0, x0 + 1])
            + fy * ((1 - fx) * akis[y0 + 1, x0] + fx * akis[y0 + 1, x0 + 1]))


def epe(tah, gercek):
    return np.linalg.norm(tah - gercek, axis=1)


def farneback(a_bgr, b_bgr):
    ga = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 4, 15, 3, 5, 1.1, 0)   # Ders 21 ayarı


def tensore(bgr, cihaz):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return ((t - 0.5) / 0.5)[None].to(cihaz)              # [0, 1] -> [-1, 1] (OpticalFlow dönüşümü)


@torch.no_grad()
def raft_akis(model, a_bgr, b_bgr, T=12, hepsi=False):
    cihaz = next(model.parameters()).device
    tah = model(tensore(a_bgr, cihaz), tensore(b_bgr, cihaz), num_flow_updates=T)
    if hepsi:
        return [f[0].permute(1, 2, 0).float().cpu().numpy() for f in tah]
    return tah[-1][0].permute(1, 2, 0).float().cpu().numpy()


def olc(fn, isinma=5, tekrar=20, cuda=True):
    for _ in range(isinma):
        fn()
    if cuda:
        torch.cuda.synchronize()
    sureler = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        sureler.append((time.perf_counter() - t0) * 1000)
    return float(np.median(sureler))


def bolum_6(model, rgb, der, gt):
    print("\n=== 6. raft_small: yapı ve gerçek özniteliklerle korelasyon ===")
    n_par = sum(p.numel() for p in model.parameters())
    print(f"parametre sayısı: {n_par:,} (RAFT §4.4 / Şekil 7: RAFT-S 1.0M)")
    for w in (Raft_Small_Weights.C_T_V1, Raft_Small_Weights.C_T_V2):
        print(f"   {w.name}: Sintel-train EPE clean {w.meta['_metrics']['Sintel-Train-Cleanpass']['epe']},"
              f" final {w.meta['_metrics']['Sintel-Train-Finalpass']['epe']}; KITTI-train F1-epe"
              f" {w.meta['_metrics']['Kitti-Train']['per_image_epe']}, F1-all {w.meta['_metrics']['Kitti-Train']['fl_all']}")
    cb = model.corr_block
    gru = model.update_block.recurrent_block
    print(f"korelasyon: L = {cb.num_levels} düzey, r = {cb.radius}, bakma kanalı {cb.out_channels} = 4 x (2 x 3 + 1)^2")
    print(f"ConvGRU gizli boyut {gru.hidden_size}, çekirdek {tuple(gru.convgru1.convz.kernel_size)};"
          f" yukarı örnekleme maskesi: {'var' if model.mask_predictor is not None else 'yok (ikili doğrusal)'}")
    iA, iB = 200, 210
    a = cv2.imread(str(TUM / rgb[iA][1]))
    b = cv2.imread(str(TUM / rgb[iB][1]))
    cihaz = next(model.parameters()).device
    with torch.no_grad():
        f = model.feature_encoder(torch.cat([tensore(a, cihaz), tensore(b, cihaz)], 0)).float()
    D = f.shape[1]
    print(f"öznitelik haritası: {tuple(f.shape[1:])} (D = {D}, 480/8 = 60, 640/8 = 80)")
    if CIHAZ == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        once = torch.cuda.memory_allocated()
        cb2 = CorrBlock(num_levels=4, radius=3)
        cb2.build_pyramid(f[:1], f[1:])
        torch.cuda.synchronize()
        olcum = sum(c.numel() * c.element_size() for c in cb2.corr_pyramid)
        print(f"korelasyon piramidi GPU'da: tensör boyutu {olcum / 1e6:.1f} MB "
              f"(beklenen 4800 x 6370 x 4 B = {4800 * 6370 * 4 / 1e6:.1f} MB); "
              f"tepe artış {(torch.cuda.max_memory_allocated() - once) / 1e6:.1f} MB")
        del cb2
    # Bir pikselin korelasyon haritası (gerçek öznitelik)
    pA, akis_gt, _, _, _ = geometrik_akis(rgb, der, gt, iA, iB)
    hedef = np.array([320.0, 240.0])
    k = int(np.argmin(np.linalg.norm(pA - hedef, axis=1)))
    p, fg = pA[k], akis_gt[k]
    i8, j8 = int(round(p[1] / 8)), int(round(p[0] / 8))
    g1 = f[0, :, i8, j8]
    C = torch.einsum("c,chw->hw", g1, f[1]) / math.sqrt(D)
    C = C.cpu().numpy()
    am = np.unravel_index(np.argmax(C), C.shape)
    print(f"piksel (x, y) = ({p[0]:.1f}, {p[1]:.1f}) -> 1/8 ızgara (satır {i8}, sütun {j8}); "
          f"gerçek eş /8 = ({(p[0] + fg[0]) / 8:.2f}, {(p[1] + fg[1]) / 8:.2f})")
    print(f"C^1 en büyüğü (sütun, satır) = ({am[1]}, {am[0]}); değer {C.max():.3f}, ortanca {np.median(C):.3f}")
    yakin = abs(am[1] - (p[0] + fg[0]) / 8) <= 1.5 and abs(am[0] - (p[1] + fg[1]) / 8) <= 1.5
    print(f"tepe gerçek eşin 1.5 hücre içinde mi: {gecti(yakin)}")
    duz = [C]
    for _ in range(3):
        c = duz[-1]
        h2, w2 = c.shape[0] // 2, c.shape[1] // 2
        duz.append(c[:2 * h2, :2 * w2].reshape(h2, 2, w2, 2).mean(axis=(1, 3)))
    fig, eks = plt.subplots(1, 5, figsize=(17, 3.4))
    eks[0].imshow(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))
    eks[0].plot(p[0], p[1], "r+", ms=14, mew=2)
    eks[0].set_title(f"I1, piksel ({p[0]:.0f}, {p[1]:.0f})")
    xe, ye = (p[0] + fg[0]) / 8, (p[1] + fg[1]) / 8
    for kk in range(4):
        e = eks[kk + 1]
        e.imshow(duz[kk], cmap="viridis")
        cx, cy = xe / 2 ** kk, ye / 2 ** kk
        e.add_patch(plt.Rectangle((cx - 3 - 0.5, cy - 3 - 0.5), 7, 7, fill=False, ec="r", lw=1.5))
        e.plot(cx, cy, "r.", ms=6)
        e.set_title(f"C^{kk + 1}: {duz[kk].shape[1]} x {duz[kk].shape[0]}, r = 3")
    for e in eks:
        e.set_xticks([])
        e.set_yticks([])
    fig.suptitle("raft_small öznitelikleriyle tek pikselin korelasyon piramidi (TUM kare 200 -> 210); "
                 "kırmızı kare: gerçek eş çevresinde 7 x 7 bakma penceresi")
    fig.tight_layout()
    fig.savefig(CIKTI / "0029_korelasyon.png", dpi=110)
    plt.close(fig)


def dokusuz_maske(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    m = cv2.GaussianBlur(np.sqrt(gx ** 2 + gy ** 2), (0, 0), 3)
    return m < 10.0                                       # yumuşatılmış gradyan < 10: dokusuz


def bolum_7(model, rgb, der, gt):
    print("\n=== 7. TUM fr1_xyz: geometrik akışa göre EPE (RAFT 12 yineleme, Farnebäck) ===")
    baslar = (100, 300, 500)
    sonuc = {}
    for aralik in (1, 4, 8, 16):
        e_r, e_f, buy, n_t, n_o, e_ro, e_fo = [], [], [], 0, 0, [], []
        for iA in baslar:
            iB = iA + aralik
            a = cv2.imread(str(TUM / rgb[iA][1]))
            b = cv2.imread(str(TUM / rgb[iB][1]))
            pA, fg, ort, _, zaman = geometrik_akis(rgb, der, gt, iA, iB)
            fr = raft_akis(model, a, b)
            ff = farneback(a, b)
            er = epe(ornekle(fr, pA), fg)
            ef = epe(ornekle(ff, pA), fg)
            e_r.append(er[~ort])
            e_f.append(ef[~ort])
            e_ro.append(er[ort])
            e_fo.append(ef[ort])
            buy.append(np.linalg.norm(fg, axis=1))
            n_t += len(pA)
            n_o += int(ort.sum())
        e_r, e_f, buy = np.concatenate(e_r), np.concatenate(e_f), np.concatenate(buy)
        e_ro, e_fo = np.concatenate(e_ro), np.concatenate(e_fo)
        sonuc[aralik] = (e_r.mean(), e_f.mean())
        print(f"aralık {aralik:2d} kare: akış büyüklüğü ortanca {np.median(buy):5.1f} px, en büyük %95 {np.percentile(buy, 95):5.1f} px"
              f" | EPE RAFT {e_r.mean():6.3f} (ortanca {np.median(e_r):.3f}), Farnebäck {e_f.mean():6.3f}"
              f" (ortanca {np.median(e_f):.3f}) | >3 px oranı {np.mean(e_r > 3):.3f} / {np.mean(e_f > 3):.3f}"
              f" | örtülü {n_o}/{n_t}")
        if n_o >= 200:
            print(f"          örtülü noktalarda EPE: RAFT {e_ro.mean():.3f}, Farnebäck {e_fo.mean():.3f}")
    print(f"derinlik-renk zaman farkı (son çift): {zaman[0] * 1000:.1f} ms, {zaman[1] * 1000:.1f} ms")
    kosul = all(r < f for r, f in sonuc.values())
    print(f"her aralıkta RAFT EPE < Farnebäck EPE: {gecti(kosul)}")
    oran = sonuc[16][1] / sonuc[16][0]
    print(f"16 kare aralıkta Farnebäck / RAFT EPE oranı {oran:.2f} (> 2): {gecti(oran > 2)}")

    # Dokusuz bölge: 8 kare aralık, başlangıç 300
    iA, iB = 300, 308
    a = cv2.imread(str(TUM / rgb[iA][1]))
    b = cv2.imread(str(TUM / rgb[iB][1]))
    pA, fg, ort, _, _ = geometrik_akis(rgb, der, gt, iA, iB)
    fr = raft_akis(model, a, b)
    ff = farneback(a, b)
    er = epe(ornekle(fr, pA), fg)
    ef = epe(ornekle(ff, pA), fg)
    dm = dokusuz_maske(a)[np.round(pA[:, 1]).astype(int), np.round(pA[:, 0]).astype(int)] & ~ort
    dk = ~dokusuz_maske(a)[np.round(pA[:, 1]).astype(int), np.round(pA[:, 0]).astype(int)] & ~ort
    print(f"-- dokusuz bölge (kare 300 -> 308; yumuşatılmış gradyan < 10): {dm.sum()} nokta, dokulu {dk.sum()} nokta")
    print(f"   EPE dokusuz: RAFT {er[dm].mean():.3f}, Farnebäck {ef[dm].mean():.3f} | "
          f"dokulu: RAFT {er[dk].mean():.3f}, Farnebäck {ef[dk].mean():.3f}")
    print(f"   Farnebäck dokusuzda dokuluya göre kötüleşiyor mu (oran {ef[dm].mean() / ef[dk].mean():.2f} > 1): "
          f"{gecti(ef[dm].mean() > ef[dk].mean())}")

    # Görsel: aralık 16, başlangıç 300
    iA, iB = 300, 316
    a = cv2.imread(str(TUM / rgb[iA][1]))
    b = cv2.imread(str(TUM / rgb[iB][1]))
    pA, fg, ort, _, _ = geometrik_akis(rgb, der, gt, iA, iB)
    fr = raft_akis(model, a, b)
    ff = farneback(a, b)
    H, W = a.shape[:2]
    gt_yogun = np.zeros((H, W, 2), np.float32)
    var = np.zeros((H, W), bool)
    ii, jj = np.round(pA[:, 1]).astype(int), np.round(pA[:, 0]).astype(int)
    gt_yogun[ii, jj] = fg
    var[ii, jj] = True
    mx = max(np.percentile(np.linalg.norm(fg, axis=1), 99), 1.0)
    def renk(akis):
        t = torch.from_numpy(np.clip(akis / mx, -1, 1)).permute(2, 0, 1).float()
        return flow_to_image(t).permute(1, 2, 0).numpy()
    g_img = renk(gt_yogun)
    g_img[~var] = 0
    hr = np.full((H, W), np.nan)
    hf = np.full((H, W), np.nan)
    hr[ii, jj] = epe(ornekle(fr, pA), fg)
    hf[ii, jj] = epe(ornekle(ff, pA), fg)
    fig, eks = plt.subplots(2, 3, figsize=(15, 8.6))
    eks[0, 0].imshow(cv2.cvtColor(a, cv2.COLOR_BGR2RGB)); eks[0, 0].set_title(f"I1 (kare {iA})")
    eks[0, 1].imshow(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)); eks[0, 1].set_title(f"I2 (kare {iB})")
    eks[0, 2].imshow(g_img); eks[0, 2].set_title("geometrik akış (derinlik + poz; siyah: yok)")
    eks[1, 0].imshow(renk(fr)); eks[1, 0].set_title(f"RAFT-small, 12 yineleme: EPE {np.nanmean(hr):.2f} px")
    eks[1, 1].imshow(renk(ff)); eks[1, 1].set_title(f"Farnebäck: EPE {np.nanmean(hf):.2f} px")
    im = eks[1, 2].imshow(np.nan_to_num(hf, nan=0) - np.nan_to_num(hr, nan=0), cmap="RdBu_r", vmin=-10, vmax=10)
    eks[1, 2].set_title("EPE farkı: Farnebäck − RAFT (kırmızı: RAFT iyi)")
    fig.colorbar(im, ax=eks[1, 2], fraction=0.035)
    for e in eks.ravel():
        e.set_xticks([]); e.set_yticks([])
    fig.tight_layout()
    fig.savefig(CIKTI / "0029_akis_karsilastirma.png", dpi=100)
    plt.close(fig)


def bolum_8(model, rgb):
    print("\n=== 8. Sentetik büyük hareket: bilinen öteleme + 2° dönme (TUM kare 300) ===")
    a = cv2.imread(str(TUM / rgb[300][1]))
    H, W = a.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    sonuc = []
    for kayma in (2, 8, 16, 32, 48, 64):
        M = cv2.getRotationMatrix2D((W / 2, H / 2), 2.0, 1.0)
        M[:, 2] += (kayma * 0.8, kayma * 0.6)              # büyüklük = kayma piksel
        b = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        xb = M[0, 0] * xx + M[0, 1] * yy + M[0, 2]
        yb = M[1, 0] * xx + M[1, 1] * yy + M[1, 2]
        gercek = np.stack([xb - xx, yb - yy], axis=2)
        gecerli = (xb >= 0) & (xb <= W - 1) & (yb >= 0) & (yb <= H - 1)
        fr = raft_akis(model, a, b)
        ff = farneback(a, b)
        er = np.linalg.norm(fr - gercek, axis=2)[gecerli].mean()
        ef = np.linalg.norm(ff - gercek, axis=2)[gecerli].mean()
        sonuc.append((kayma, er, ef))
        print(f"öteleme {kayma:2d} px (+2° dönme): EPE RAFT {er:7.3f} | Farnebäck {ef:7.3f}")
    print(f"48 px'te RAFT EPE < 1 px: {gecti(sonuc[4][1] < 1.0)};  Farnebäck EPE > 5 px: {gecti(sonuc[4][2] > 5.0)}")
    return sonuc


def bolum_9(model, model_cpu, rgb, der, gt, sentetik):
    print("\n=== 9. Yineleme sayısı: doğruluk ve süre (480 x 640) ===")
    iA, iB = 300, 308
    a = cv2.imread(str(TUM / rgb[iA][1]))
    b = cv2.imread(str(TUM / rgb[iB][1]))
    pA, fg, ort, _, _ = geometrik_akis(rgb, der, gt, iA, iB)
    tahminler = raft_akis(model, a, b, T=32, hepsi=True)
    epe_T = [epe(ornekle(f, pA), fg)[~ort].mean() for f in tahminler]
    adim = [np.linalg.norm(tahminler[0], axis=2).mean()] + \
           [np.linalg.norm(tahminler[k] - tahminler[k - 1], axis=2).mean() for k in range(1, 32)]
    # sentetik 48 px çift
    H, W = a.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), 2.0, 1.0)
    M[:, 2] += (48 * 0.8, 48 * 0.6)
    bs = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    gs = np.stack([M[0, 0] * xx + M[0, 1] * yy + M[0, 2] - xx, M[1, 0] * xx + M[1, 1] * yy + M[1, 2] - yy], axis=2)
    gv = (gs[..., 0] + xx >= 0) & (gs[..., 0] + xx <= W - 1) & (gs[..., 1] + yy >= 0) & (gs[..., 1] + yy <= H - 1)
    tah_s = raft_akis(model, a, bs, T=32, hepsi=True)
    epe_s = [np.linalg.norm(f - gs, axis=2)[gv].mean() for f in tah_s]
    ta, tb = tensore(a, CIHAZ), tensore(b, CIHAZ)
    sure = {}
    for T in (1, 2, 4, 8, 12, 20, 32):
        with torch.no_grad():
            sure[T] = olc(lambda: model(ta, tb, num_flow_updates=T), cuda=CIHAZ == "cuda")
        print(f"T = {T:2d}: {sure[T]:6.2f} ms | EPE TUM (8 kare) {epe_T[T - 1]:.3f} | EPE sentetik 48 px {epe_s[T - 1]:7.3f}"
              f" | ortalama |Δf_T| {adim[T - 1]:.4f} px")
    egim = (sure[32] - sure[12]) / 20
    print(f"yineleme başına ek süre (12 -> 32) ≈ {egim:.2f} ms; sabit kısım (T = 1) {sure[1]:.2f} ms")
    print(f"|Δf| T = 1 -> 12 -> 32: {adim[0]:.3f} -> {adim[11]:.4f} -> {adim[31]:.5f}; "
          f"azalıyor (32 < 12 < 1): {gecti(adim[31] < adim[11] < adim[0])}")
    print(f"EPE T = 32, sentetik: {epe_s[31]:.3f}; T = 1: {epe_s[0]:.3f}; 12 yineleme 1'den iyi: {gecti(epe_s[11] < epe_s[0])}")
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    t_far = olc(lambda: cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 4, 15, 3, 5, 1.1, 0), isinma=3, tekrar=20,
                cuda=False)
    print(f"Farnebäck (CPU, OpenCV {cv2.__version__}, {cv2.getNumThreads()} iş parçacığı): {t_far:.2f} ms")
    tac, tbc = tensore(a, "cpu"), tensore(b, "cpu")
    with torch.no_grad():
        t_cpu = olc(lambda: model_cpu(tac, tbc, num_flow_updates=12), isinma=2, tekrar=5, cuda=False)
    print(f"RAFT-small CPU (torch {torch.get_num_threads()} iş parçacığı), T = 12: {t_cpu:.1f} ms")
    print(f"RAFT-small GPU, T = 12: {sure[12]:.2f} ms")

    fig, eks = plt.subplots(1, 3, figsize=(16, 4.2))
    Ts = list(range(1, 33))
    eks[0].plot(Ts, epe_T, "o-", ms=3, label="TUM 8 kare (geometrik akış)")
    eks[0].plot(Ts, epe_s, "s-", ms=3, label="sentetik 48 px + 2°")
    eks[0].set_yscale("log"); eks[0].set_xlabel("yineleme T"); eks[0].set_ylabel("EPE (px)")
    eks[0].set_title("Doğruluk ve yineleme"); eks[0].legend(); eks[0].grid(alpha=0.3)
    eks[1].plot(list(sure), list(sure.values()), "o-")
    eks[1].set_xlabel("yineleme T"); eks[1].set_ylabel("ms (GPU, medyan)")
    eks[1].axhline(t_far, color="C3", ls="--", label=f"Farnebäck CPU {t_far:.1f} ms")
    eks[1].set_title("Süre ve yineleme"); eks[1].legend(); eks[1].grid(alpha=0.3)
    kay = [s[0] for s in sentetik]
    eks[2].plot(kay, [s[1] for s in sentetik], "o-", label="RAFT-small")
    eks[2].plot(kay, [s[2] for s in sentetik], "s-", label="Farnebäck")
    eks[2].set_yscale("log"); eks[2].set_xlabel("öteleme (px) + 2° dönme"); eks[2].set_ylabel("EPE (px)")
    eks[2].set_title("Büyük hareket"); eks[2].legend(); eks[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0029_yineleme.png", dpi=110)
    plt.close(fig)


def main():
    print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, cihaz {CIHAZ}"
          f"{' (' + torch.cuda.get_device_name(0) + ')' if CIHAZ == 'cuda' else ''}, OpenCV {cv2.__version__},"
          f" NumPy {np.__version__}")
    bolum_1_2()
    bolum_3()
    bolum_4()
    bolum_5()
    if not (TUM / "rgb.txt").exists():
        print(f"Eksik: {TUM}  ->  {TUM_ADRES}")
        sys.exit(1)
    rgb, der, gt = tum_listeleri()
    model = raft_small(weights=Raft_Small_Weights.C_T_V1, progress=False).eval().to(CIHAZ)
    model_cpu = raft_small(weights=Raft_Small_Weights.C_T_V1, progress=False).eval()
    if CIHAZ == "cuda":
        torch.cuda.reset_peak_memory_stats()
    bolum_6(model, rgb, der, gt)
    bolum_7(model, rgb, der, gt)
    sentetik = bolum_8(model, rgb)
    bolum_9(model, model_cpu, rgb, der, gt, sentetik)
    if CIHAZ == "cuda":
        print(f"\nGPU tepe bellek: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"toplam süre: {time.perf_counter() - t0:.1f} s")
