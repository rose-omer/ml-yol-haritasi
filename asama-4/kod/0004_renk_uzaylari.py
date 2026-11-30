"""Ders 0004 — Renk uzayları ve video kare biçimleri.

Bölümler:
  1. Elle örnek: tek piksel BGR (50, 100, 200) -> HSV, XYZ, Lab, YCbCr (601/709, tam/sınırlı)
  2. Doğrusal RGB -> XYZ matrisini ana renk kromatikliklerinden kurmak (SZ (2.108) ile karşılaştırma)
  3. BGR -> HSV: NumPy ile, 2^24 rengin hepsinde cv2.cvtColor ile karşılaştırma
  4. BGR -> Lab: NumPy ile (sRGB doğrusallaştırma + XYZ + f), 2^24 renkte karşılaştırma
  5. BGR -> YCrCb (JPEG tam aralık): 2^24 renkte karşılaştırma
  6. NV12 ve I420: bellek hesabı, satır adımı, NumPy ile NV12 -> BGR, cv2 ile karşılaştırma,
     OpenCV'nin kullandığı katsayıların deneyle bulunması, 601/709 karışıklığının bedeli
  7. RGB ile eğitilmiş sınıflayıcıya BGR girdi
  8. Lab ve Delta E: aynı RGB uzaklığı, farklı algısal fark
  9. HSV ile renk eşikleme (fruits.jpg) ve kırmızının ton sarması
 10. JPEG kalite -> boyut ve PSNR tablosu; 4:2:0 ve 4:4:4; örnek kesitler
 11. Video kodekleri: vtest.avi ile H.264 (Media Foundation) ve MPEG-4 Part 2; hareketli kesit
 12. Sıkıştırmanın doğruluğa etkisi ve JPEG artırması (rakamlar ve ince doku)
Kamera yok: OpenCV örnek görüntüleri kullanılır (asama-4/veri/opencv/). Yalnız CPU. Tohum sabit.
"""
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

KOK = Path(__file__).resolve().parent
VERI = KOK.parent / "veri" / "opencv"
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
cv2.setRNGSeed(0)


def oku(ad):
    """Örnek görüntüyü oku; yoksa indirme adresini yazdır."""
    yol = VERI / ad
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{ad}")
    return cv2.imread(str(yol), cv2.IMREAD_COLOR)


def baslik(s):
    print(f"\n=== {s} ===")


# ---------------------------------------------------------------- dönüşüm fonksiyonları
# SZ (2.108): doğrusal BT.709 (sRGB) ana renkleri -> XYZ, D65 beyaz.
M_XYZ = np.array([[0.412453, 0.357580, 0.180423],
                  [0.212671, 0.715160, 0.072169],
                  [0.019334, 0.119193, 0.950227]])
BEYAZ = M_XYZ.sum(axis=1)                  # (Xn, Yn, Zn) = M @ (1,1,1)


def srgb_dogrusal(c):
    """sRGB kodlu [0,1] değer -> doğrusal ışık (sRGB tanımının tersi)."""
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def bgr_hsv(bgr):
    """uint8 BGR -> OpenCV 8 bit HSV (H in [0,180), S, V in [0,255]); float64 formül + yuvarlama."""
    x = bgr.astype(np.float64)
    b, g, r = x[..., 0], x[..., 1], x[..., 2]
    v = x.max(axis=-1)
    mn = x.min(axis=-1)
    d = v - mn                                         # kroma (renk uzaklığı)
    s = np.where(v > 0, d / np.where(v > 0, v, 1), 0.0)
    dd = np.where(d > 0, d, 1)                         # sıfıra bölmeyi önle
    h = np.where(v == r, 60 * (g - b) / dd,
        np.where(v == g, 120 + 60 * (b - r) / dd, 240 + 60 * (r - g) / dd))
    h = np.where(d > 0, h, 0.0)                        # gri: ton tanımsız, OpenCV 0 yazar
    h = np.where(h < 0, h + 360, h)
    H = np.round(h / 2) % 180                          # 8 bit: derece / 2
    return np.stack([H, np.round(255 * s), v], axis=-1).astype(np.uint8)


def f_lab(t):
    """SZ (2.106): küp kökün sonlu eğimli yaklaşımı, delta = 6/29."""
    d = 6 / 29
    return np.where(t > d ** 3, np.cbrt(t), t / (3 * d * d) + 4 / 29)


def bgr_lab_float(bgr_u8):
    """uint8 BGR -> (L*, a*, b*) float64: sRGB doğrusallaştır, (2.108), beyaza böl, (2.105)-(2.107)."""
    rgb = bgr_u8[..., ::-1].astype(np.float64) / 255
    lin = srgb_dogrusal(rgb)
    xyz = lin @ M_XYZ.T
    fx, fy, fz = (f_lab(xyz[..., i] / BEYAZ[i]) for i in range(3))
    L = 116 * fy - 16                                  # CIE tanımı: -16 terimi var
    return np.stack([L, 500 * (fx - fy), 200 * (fy - fz)], axis=-1)


def lab_u8(lab):
    """OpenCV 8 bit Lab kodlaması: L*255/100, a+128, b+128."""
    o = np.stack([lab[..., 0] * 255 / 100, lab[..., 1] + 128, lab[..., 2] + 128], axis=-1)
    return np.clip(np.round(o), 0, 255).astype(np.uint8)


def katsayilar(std):
    """BT.601 ya da BT.709 için (Kr, Kg, Kb)."""
    kr, kb = {"601": (0.299, 0.114), "709": (0.2126, 0.0722)}[std]
    return kr, 1 - kr - kb, kb


def rgb_ycbcr(rgb, std="601", aralik="tam"):
    """[0,255] R'G'B' (float) -> Y'CbCr (float). tam: JPEG (2.115); sinirli: Y 16-235, C 16-240."""
    kr, kg, kb = katsayilar(std)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = kr * r + kg * g + kb * b                       # [0,255]
    cb = (b - y) / (2 * (1 - kb))                      # [-127.5, 127.5]
    cr = (r - y) / (2 * (1 - kr))
    if aralik == "tam":
        return np.stack([y, cb + 128, cr + 128], axis=-1)
    return np.stack([16 + y * 219 / 255, 128 + cb * 224 / 255, 128 + cr * 224 / 255], axis=-1)


def ycbcr_rgb(ycc, std="601", aralik="sinirli"):
    """Y'CbCr (float) -> [0,255] R'G'B' (float), rgb_ycbcr'nin tam tersi."""
    kr, kg, kb = katsayilar(std)
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 128, ycc[..., 2] - 128
    if aralik == "sinirli":
        y, cb, cr = (y - 16) * 255 / 219, cb * 255 / 224, cr * 255 / 224
    r = y + 2 * (1 - kr) * cr
    b = y + 2 * (1 - kb) * cb
    g = (y - kr * r - kb * b) / kg                     # Y = Kr R + Kg G + Kb B'den G'yi çöz
    return np.stack([r, g, b], axis=-1)


def bgr_nv12(bgr, std="601", adim=None):
    """uint8 BGR (H, W çift) -> NV12 bayt tamponu (sınırlı aralık, 2x2 kroma ortalaması).
    adim: satır adımı (stride) bayt; None ise W. Dolgu baytları 0xCD ile doldurulur (çöp)."""
    H, W = bgr.shape[:2]
    adim = adim or W
    ycc = rgb_ycbcr(bgr[..., ::-1].astype(np.float64), std, "sinirli")
    Y = np.clip(np.round(ycc[..., 0]), 0, 255).astype(np.uint8)
    C = ycc[..., 1:].reshape(H // 2, 2, W // 2, 2, 2).mean(axis=(1, 3))   # 2x2 blok ortalaması
    C = np.clip(np.round(C), 0, 255).astype(np.uint8)                       # (H/2, W/2, 2): Cb, Cr
    tampon = np.full(adim * H * 3 // 2, 0xCD, np.uint8)
    yd = tampon[: adim * H].reshape(H, adim)
    yd[:, :W] = Y
    uv = tampon[adim * H:].reshape(H // 2, adim)
    uv[:, :W] = C.reshape(H // 2, W)                   # U0 V0 U1 V1 ... (iç içe)
    return tampon


def nv12_bgr(tampon, H, W, adim=None, std="601", Ha=None):
    """NV12 bayt tamponu -> uint8 BGR. Adım adım: düzlemleri ayır, kromayı büyüt, matrisi uygula.
    Ha: hizalı yükseklik (ör. 1080 yerine 1088); UV düzlemi adim * Ha baytında başlar."""
    adim, Ha = adim or W, Ha or H
    Y = tampon[: adim * H].reshape(H, adim)[:, :W].astype(np.float64)         # 1. Y düzlemi
    u0 = adim * Ha
    uv = tampon[u0: u0 + adim * H // 2].reshape(H // 2, adim)[:, :W]          # 2. UV düzlemi
    U = uv[:, 0::2].astype(np.float64)                                         # 3. çift sütun Cb
    V = uv[:, 1::2].astype(np.float64)                                         #    tek sütun Cr
    U = U.repeat(2, axis=0).repeat(2, axis=1)                                  # 4. en yakın komşu büyütme
    V = V.repeat(2, axis=0).repeat(2, axis=1)
    rgb = ycbcr_rgb(np.stack([Y, U, V], axis=-1), std, "sinirli")             # 5. ters matris
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)[..., ::-1]         # 6. kırp, yuvarla, BGR


def tum_renkler(r):
    """R = r sabit; G ve B'nin 256x256 bütün değerleri, BGR uint8 görüntü olarak."""
    g, b = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    return np.stack([b, g, np.full_like(g, r)], axis=-1).astype(np.uint8)


def psnr(a, b):
    """SZ (2.119): 10 log10(255^2 / MSE)."""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)


def jpeg(img, q, ornekleme=None):
    """imencode + imdecode; (çözülmüş görüntü, bayt sayısı)."""
    p = [cv2.IMWRITE_JPEG_QUALITY, q]
    if ornekleme is not None:
        p += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, ornekleme]
    ok, buf = cv2.imencode(".jpg", img, p)
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED), buf.size


# ===================================================================== 1. Elle örnek
baslik("1. Elle örnek: BGR = (50, 100, 200)")
px = np.array([[[50, 100, 200]]], np.uint8)
print("HSV  NumPy:", bgr_hsv(px)[0, 0], " cv2:", cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0, 0])
print("HSV  float cv2 (H derece, S, V):", cv2.cvtColor(px.astype(np.float32) / 255, cv2.COLOR_BGR2HSV)[0, 0])
lin = srgb_dogrusal(px[0, 0, ::-1] / 255)
print("doğrusal RGB:", lin)
xyz = M_XYZ @ lin
print("XYZ:", xyz, " beyaz (Xn,Yn,Zn):", BEYAZ)
t = xyz / BEYAZ
print("X/Xn, Y/Yn, Z/Zn:", t, " f:", f_lab(t))
lab = bgr_lab_float(px)[0, 0]
print("Lab float NumPy:", lab, " cv2 float32:", cv2.cvtColor(px.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)[0, 0])
print("Lab 8 bit NumPy:", lab_u8(lab), " cv2:", cv2.cvtColor(px, cv2.COLOR_BGR2Lab)[0, 0])
rgb = px[0, 0, ::-1].astype(np.float64)
for std in ("601", "709"):
    for ar in ("tam", "sinirli"):
        print(f"Y'CbCr {std} {ar:8s}:", rgb_ycbcr(rgb, std, ar))
print("cv2 YCrCb (Y, Cr, Cb sırası!):", cv2.cvtColor(px, cv2.COLOR_BGR2YCrCb)[0, 0])
k709 = rgb_ycbcr(rgb, "709", "sinirli")
yanlis = ycbcr_rgb(k709, "601", "sinirli")
print("709 ile kodla, 601 ile çöz -> RGB:", yanlis, " (doğrusu", rgb, ")")

# ===================================================================== 2. XYZ matrisi
baslik("2. Doğrusal RGB -> XYZ matrisini kromatikliklerden kurmak")
xy = {"R": (0.64, 0.33), "G": (0.30, 0.60), "B": (0.15, 0.06), "W": (0.3127, 0.3290)}  # BT.709 / D65


def xyY_XYZ(x, y, Y=1.0):
    """(x, y) kromatikliği ve Y parlaklığından XYZ: X = xY/y, Z = (1-x-y)Y/y (SZ (2.104)'ün tersi)."""
    return np.array([x * Y / y, Y, (1 - x - y) * Y / y])


P = np.stack([xyY_XYZ(*xy[k]) for k in "RGB"], axis=1)  # sütunlar: Y=1 ölçekli ana renkler
Wt = xyY_XYZ(*xy["W"])                                    # beyazın XYZ'si (Y = 1)
S = np.linalg.solve(P, Wt)                                # P @ S = W  -> ölçek katsayıları
M = P * S                                                 # her sütunu kendi ölçeğiyle çarp
print("ölçekler S:", S)
print("kurulan M:\n", M)
fM = np.abs(M - M_XYZ).max()
print(f"SZ (2.108) ile en büyük fark: {fM:.2e}  EŞİK < 1e-3 ->", "GEÇTİ" if fM < 1e-3 else "KALDI")
print("satır toplamları (beyaz):", M.sum(axis=1), " ikinci satır = BT.709 luma:", M[1])

# ===================================================================== 3. HSV
baslik("3. BGR -> HSV: 2^24 renkte NumPy ve cv2.cvtColor")
t0 = time.perf_counter()
fark = np.zeros(3, np.int64)
esit = 0
dagilim = np.zeros(3, np.int64)   # H farkı 0, 1, >1
for r in range(256):
    im = tum_renkler(r)
    a = bgr_hsv(im).astype(np.int32)
    b = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.int32)
    dH = np.abs(a[..., 0] - b[..., 0])
    dH = np.minimum(dH, 180 - dH)                  # ton çemberdir: 179 ile 0 komşu
    d = np.stack([dH, np.abs(a[..., 1] - b[..., 1]), np.abs(a[..., 2] - b[..., 2])], axis=-1)
    fark = np.maximum(fark, d.reshape(-1, 3).max(axis=0))
    esit += int((d.max(axis=-1) == 0).sum())
    dagilim += np.bincount(np.minimum(dH.ravel(), 2), minlength=3)
print(f"en büyük fark (H, S, V): {fark}  birebir aynı: {esit / 2**24:.6f}  süre {time.perf_counter() - t0:.1f} s")
print("H farkı 0 / 1 / >1 olan renk sayısı:", dagilim)
print("EŞİK: H, S, V farkı <= 1 ->", "GEÇTİ" if fark.max() <= 1 else "KALDI")

# ===================================================================== 4. Lab
baslik("4. BGR -> Lab: 2^24 renkte NumPy ve cv2.cvtColor")
t0 = time.perf_counter()
fark8 = np.zeros(3, np.int64)
say8 = np.zeros(4, np.int64)                         # en büyük kanal farkı 0 / 1 / 2 / 3+
farkf = farkl = 0.0
for r in range(256):
    im = tum_renkler(r)
    lab = bgr_lab_float(im)
    a = lab_u8(lab).astype(np.int32)
    b = cv2.cvtColor(im, cv2.COLOR_BGR2Lab).astype(np.int32)
    d = np.abs(a - b)
    fark8 = np.maximum(fark8, d.reshape(-1, 3).max(axis=0))
    say8 += np.bincount(np.minimum(d.max(axis=-1).ravel(), 3), minlength=4)
    if r % 17 == 0:                                  # float32 yollarını 16 dilimde dene
        bf = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)            # cv2 gamayı kendisi açar
        lin = srgb_dogrusal(im / 255).astype(np.float32)                              # gamayı biz açarız
        bl = cv2.cvtColor(lin, cv2.COLOR_LBGR2Lab)                                    # "L" = doğrusal girdi
        farkf = max(farkf, float(np.abs(lab - bf).max()))
        farkl = max(farkl, float(np.abs(lab - bl).max()))
print(f"8 bit en büyük fark (L, a, b): {fark8}  süre {time.perf_counter() - t0:.1f} s")
print(f"8 bit renk sayısı, en büyük kanal farkı 0 / 1 / 2 / 3+: {say8}")
print(f"float32 COLOR_BGR2Lab  en büyük fark: {farkf:.4f}  (cv2'nin sRGB gama tablosu yaklaşık)")
print(f"float32 COLOR_LBGR2Lab en büyük fark: {farkl:.4f}  (gamayı NumPy açınca)")
gri = np.array([[[0, 0, 0], [255, 255, 255], [128, 128, 128]]], np.uint8)
print("siyah/beyaz/gri Lab float:", bgr_lab_float(gri)[0])
print("cv2 COLOR_BGR2XYZ (50,100,200):", cv2.cvtColor(px.astype(np.float32) / 255, cv2.COLOR_BGR2XYZ)[0, 0],
      " M @ (gamalı RGB):", M_XYZ @ (px[0, 0, ::-1] / 255), " M @ (doğrusal RGB):", M_XYZ @ srgb_dogrusal(px[0, 0, ::-1] / 255))
print("EŞİK: 8 bit fark <= 3 ve LBGR2Lab farkı < 0.05 ->", "GEÇTİ" if fark8.max() <= 3 and farkl < 0.05 else "KALDI")

# ===================================================================== 5. YCrCb
baslik("5. BGR -> YCrCb (JPEG tam aralık, SZ (2.115)): 2^24 renk")
fark = np.zeros(3, np.int64)
for r in range(256):
    im = tum_renkler(r)
    ycc = rgb_ycbcr(im[..., ::-1].astype(np.float64), "601", "tam")
    a = np.clip(np.round(ycc[..., [0, 2, 1]]), 0, 255).astype(np.int32)    # OpenCV sırası Y, Cr, Cb
    b = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb).astype(np.int32)
    fark = np.maximum(fark, np.abs(a - b).reshape(-1, 3).max(axis=0))
print("en büyük fark (Y, Cr, Cb):", fark, " EŞİK <= 1 ->", "GEÇTİ" if fark.max() <= 1 else "KALDI")

# ===================================================================== 6. NV12 / I420
baslik("6a. 1920x1080 kare için bellek (bayt)")
W, H = 1920, 1080
for ad, bpp in [("4:4:4", 3.0), ("4:2:2", 2.0), ("4:2:0", 1.5)]:
    print(f"{ad}: {int(W * H * bpp):>10,d}  ({bpp} bayt/piksel)")
adim, Hh = 2048, 1088                         # örnek: 256'ya hizalı adım, 16'ya hizalı yükseklik
print(f"NV12 adım={adim}, yükseklik hizası {Hh}: tampon {adim * Hh * 3 // 2:,d}; "
      f"UV düzlemi {adim * Hh:,d}. baytta başlar (sıkı düzende {W * H:,d})")

baslik("6b. OpenCV'nin NV12 -> BGR katsayıları (deneyle)")
rng = np.random.default_rng(0)
satir, cikis = [], []
for _ in range(4000):
    y, u, v = rng.integers(0, 256, 3)
    nv = np.zeros((3, 2), np.uint8)                # 2x2 kare: Y düzlemi 2 satır, UV 1 satır
    nv[:2] = y
    nv[2] = (u, v)
    o = cv2.cvtColor(nv, cv2.COLOR_YUV2BGR_NV12)[0, 0].astype(np.float64)
    if (o > 0).all() and (o < 255).all():          # kırpılan örnekleri at
        satir.append([y - 16, u - 128, v - 128, 1.0])
        cikis.append(o[::-1])                      # R, G, B
A, B = np.array(satir), np.array(cikis)
kat, *_ = np.linalg.lstsq(A, B, rcond=None)
print(f"{len(A)} örnek; satırlar (Y-16, U-128, V-128, sabit), sütunlar R, G, B:\n", kat)
for std in ("601", "709"):
    kr, kg, kb = katsayilar(std)
    s = 255 / 224
    beklenen = np.array([[255 / 219] * 3,
                         [0, -2 * kb * (1 - kb) / kg * s, 2 * (1 - kb) * s],
                         [2 * (1 - kr) * s, -2 * kr * (1 - kr) / kg * s, 0]])
    fk = np.abs(kat[:3] - beklenen).max()
    print(f"BT.{std} sınırlı aralık formülü, en büyük fark: {fk:.4f}" + (f"  EŞİK < 0.01 -> {'GEÇTİ' if fk < 0.01 else 'KALDI'}" if std == "601" else ""))

baslik("6c. NV12 -> BGR: NumPy ve cv2 (fruits.jpg, adım 576)")
img = oku("fruits.jpg")                            # 480x512; bu derste kamera karesi yerine örnek görüntü
H, W = img.shape[:2]
ADIM = 576                                         # 512 + 64 bayt dolgu
tam = bgr_nv12(img, "601", ADIM)
print("tampon boyu:", tam.size, "=", ADIM, "x", H, "x 1.5")
bizim = nv12_bgr(tam, H, W, ADIM)
sik = np.vstack([tam[: ADIM * H].reshape(H, ADIM)[:, :W],
                 tam[ADIM * H:].reshape(H // 2, ADIM)[:, :W]])   # cv2 için dolguyu at
ocv = cv2.cvtColor(np.ascontiguousarray(sik), cv2.COLOR_YUV2BGR_NV12)
d = np.abs(bizim.astype(int) - ocv.astype(int))
print(f"NumPy - cv2: en büyük fark {d.max()}, farklı kanal oranı {np.mean(d > 0):.4f}")
print(f"PSNR(orijinal, NumPy) = {psnr(img, bizim):.2f} dB; PSNR(orijinal, cv2) = {psnr(img, ocv):.2f} dB")
hatali = cv2.cvtColor(tam[: W * H * 3 // 2].reshape(H * 3 // 2, W), cv2.COLOR_YUV2BGR_NV12)
print(f"adımı yok sayan okuma: PSNR = {psnr(img, hatali):.2f} dB")
i420 = cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420)   # Y | U (W/2 x H/2) | V
Ypl = i420[:H]
Upl = i420[H:H + H // 4].reshape(H // 2, W // 2)
Vpl = i420[H + H // 4:].reshape(H // 2, W // 2)
nv_ocv = np.vstack([Ypl, np.stack([Upl, Vpl], axis=-1).reshape(H // 2, W)])   # I420 -> NV12
geri = cv2.cvtColor(nv_ocv, cv2.COLOR_YUV2BGR_NV12)
print(f"cv2 I420 kodla -> NV12'ye diz -> cv2 çöz: PSNR = {psnr(img, geri):.2f} dB;"
      f" I420 yolu ile fark {np.abs(geri.astype(int) - cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420).astype(int)).max()}")
ycc_f = rgb_ycbcr(img[..., ::-1].astype(np.float64), "601", "sinirli")[..., 1]   # tam çözünürlük Cb
print(f"cv2 I420 U düzlemi ile ortalama |fark|: sol üst örnek {np.abs(Upl - ycc_f[0::2, 0::2]).mean():.3f}, "
      f"2x2 ortalama {np.abs(Upl - ycc_f.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3))).mean():.3f}")
print("EŞİK: NumPy-cv2 farkı <= 1 ->", "GEÇTİ" if d.max() <= 1 else "KALDI")

baslik("6d. 709 ile kodlanmış kareyi 601 ile çözmek")
t709 = bgr_nv12(img, "709")
yanlis = cv2.cvtColor(t709.reshape(H * 3 // 2, W), cv2.COLOR_YUV2BGR_NV12)
dogru = nv12_bgr(t709, H, W, std="709")
dE = np.linalg.norm(bgr_lab_float(yanlis) - bgr_lab_float(dogru), axis=-1)
print(f"PSNR(doğru çözüm, yanlış çözüm) = {psnr(dogru, yanlis):.2f} dB; "
      f"Delta E76 ortalama {dE.mean():.2f}, %95 {np.percentile(dE, 95):.2f}, en büyük {dE.max():.2f}")

# ===================================================================== 7. BGR/RGB
baslik("7. RGB ile eğitilmiş renk sınıflayıcısına BGR girdi")
rng = np.random.default_rng(1)
tonlar = {"kırmızı": 0, "sarı": 30, "yeşil": 60, "mavi": 120}       # 8 bit OpenCV tonu (derece/2)


def ornek_uret(n):
    X, y = [], []
    for k, h in enumerate(tonlar.values()):
        hsv = np.stack([(h + rng.normal(0, 4, n)) % 180, rng.uniform(120, 255, n), rng.uniform(100, 255, n)], -1)
        rgb = cv2.cvtColor(hsv.astype(np.uint8)[None], cv2.COLOR_HSV2RGB)[0]
        X.append(rgb)
        y += [k] * n
    return np.vstack(X).astype(np.float64) / 255, np.array(y)


Xtr, ytr = ornek_uret(500)
Xte, yte = ornek_uret(500)
clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
dogru_rgb = (clf.predict(Xte) == yte).mean()
tahmin_bgr = clf.predict(Xte[:, ::-1])
print(f"RGB test doğruluğu: {dogru_rgb:.3f}   BGR (kanal ters) test doğruluğu: {(tahmin_bgr == yte).mean():.3f}")
adlar = list(tonlar)
for k, ad in enumerate(adlar):
    say = np.bincount(tahmin_bgr[yte == k], minlength=4)
    print(f"  gerçek {ad:8s} -> BGR ile tahmin: " + ", ".join(f"{adlar[j]} {say[j]}" for j in range(4)))

# ===================================================================== 8. Delta E
baslik("8. Aynı RGB uzaklığı (20 birim), farklı Delta E76")
ciftler = [((20, 20, 20), (20, 40, 20)), ((200, 200, 200), (200, 220, 200)),
           ((200, 30, 30), (220, 30, 30)), ((30, 30, 200), (30, 30, 220)), ((30, 200, 30), (30, 220, 30))]
for p1, p2 in ciftler:
    a = bgr_lab_float(np.array([[p1[::-1], p2[::-1]]], np.uint8))[0]   # (R,G,B) -> BGR dizisi
    print(f"RGB {p1} -> {p2}: Lab1 {np.round(a[0], 2)}, Lab2 {np.round(a[1], 2)}, Delta E76 = {np.linalg.norm(a[0] - a[1]):.2f}")

# ===================================================================== 9. HSV eşikleme
baslik("9. HSV eşikleme: fruits.jpg ve kırmızının ton sarması")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
araliklar = {"portakal": [(8, 20)], "limon+muz": [(21, 30)], "misket+kivi": [(31, 60)], "mor lahana": [(130, 179)]}
maskeler = {}
for ad, ar in araliklar.items():
    m = np.zeros((H, W), np.uint8)
    for lo, hi in ar:
        m |= cv2.inRange(hsv, (lo, 80, 30), (hi, 255, 255))
    maskeler[ad] = m
    print(f"{ad:12s} H {ar}, S>=80, V>=30: {int((m > 0).sum()):6d} piksel ({(m > 0).mean() * 100:.1f}%)")
rng = np.random.default_rng(2)
kirmizi = np.clip(np.stack([rng.normal(20, 8, 10000), rng.normal(20, 8, 10000), rng.normal(200, 10, 10000)], -1), 0, 255)
hk = cv2.cvtColor(kirmizi.astype(np.uint8)[None], cv2.COLOR_BGR2HSV)[0, :, 0]
tek = ((hk >= 0) & (hk <= 10)).mean()
cift = (((hk >= 0) & (hk <= 10)) | (hk >= 170)).mean()
print(f"gürültülü kırmızı yama: H<=10 aralığı {tek:.3f}, H<=10 veya H>=170 {cift:.3f}")

fig, ax = plt.subplots(1, 5, figsize=(15, 3.4))
ax[0].imshow(img[..., ::-1]); ax[0].set_title("fruits.jpg (BGR->RGB)")
for i, (ad, m) in enumerate(maskeler.items(), start=1):
    ax[i].imshow(m, cmap="gray"); ax[i].set_title(f"{ad}: H {araliklar[ad][0]}")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0004_hsv_esikleme.png", dpi=110); plt.close()

# ===================================================================== 10. JPEG
baslik("10a. JPEG kalite -> boyut ve PSNR (cv2.imencode, varsayılan 4:2:0)")
tablo = {}
for ad in ("baboon.jpg", "fruits.jpg"):
    g = oku(ad)
    print(f"{ad} {g.shape[1]}x{g.shape[0]}")
    print(" kalite   bayt   bit/piksel  PSNR(dB)")
    for q in (5, 10, 20, 30, 50, 70, 90, 95):
        dec, n = jpeg(g, q)
        tablo[(ad, q)] = (n, psnr(g, dec))
        print(f"  {q:3d}  {n:7d}   {8 * n / (g.shape[0] * g.shape[1]):6.3f}    {psnr(g, dec):6.2f}")

baslik("10b. Aynı kalitede 4:4:4 ve 4:2:0 (fruits.jpg)")
for q in (50, 90):
    for ad, sf in (("4:2:0", cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420), ("4:4:4", cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444)):
        dec, n = jpeg(img, q, sf)
        print(f"kalite {q} {ad}: {n:6d} bayt, PSNR {psnr(img, dec):.2f} dB")
ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.float64)
k = ycc[:, :, 1:].reshape(H // 2, 2, W // 2, 2, 2).mean(axis=(1, 3)).repeat(2, 0).repeat(2, 1)
alt = np.concatenate([ycc[:, :, :1], k], axis=-1)
alt = cv2.cvtColor(np.clip(np.round(alt), 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)
yalniz = cv2.cvtColor(np.clip(np.round(ycc), 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)
print(f"yalnız 4:2:0 alt örnekleme (sıkıştırma yok): PSNR {psnr(img, alt):.2f} dB; "
      f"yalnız YCrCb gidiş-dönüş yuvarlaması: {psnr(img, yalniz):.2f} dB")

g = oku("baboon.jpg")
y0, x0, s = 300, 180, 96                            # burun-yanak sınırından bir kesit
fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
for a, q in zip(ax, (None, 30, 10, 5)):
    if q is None:
        dec, baslik_ = g, "kaynak"
    else:
        dec, n = jpeg(g, q)
        baslik_ = f"q={q}: {8 * n / g[..., 0].size:.2f} bpp, {psnr(g, dec):.1f} dB"
    a.imshow(dec[y0:y0 + s, x0:x0 + s, ::-1], interpolation="nearest")
    a.set_title(baslik_, fontsize=10); a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0004_jpeg_kalite.png", dpi=110); plt.close()

# ===================================================================== 11. Video
baslik("11. Video kodekleri: vtest.avi, ilk 60 kare")
yol = VERI / "vtest.avi"
cap = cv2.VideoCapture(str(yol))
kareler = []
while len(kareler) < 60:
    ok, f = cap.read()
    if not ok:
        break
    kareler.append(f)
kaynak = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode()
cap.release()
h_, w_ = kareler[0].shape[:2]
print(f"{len(kareler)} kare, {w_}x{h_}; kaynak kodeği {kaynak}")
tmp = CIKTI / "_gecici"
tmp.mkdir(exist_ok=True)
video = {}                                   # kodek adı -> (çözülen kareler, PSNR listesi)
for ad, api, fcc in (("H.264 (Media Foundation)", cv2.CAP_MSMF, "H264"), ("MPEG-4 Part 2 (FFmpeg)", cv2.CAP_FFMPEG, "mp4v")):
    dosya = tmp / f"v_{fcc}.mp4"
    vw = cv2.VideoWriter(str(dosya), api, cv2.VideoWriter_fourcc(*fcc), 10, (w_, h_))
    if not vw.isOpened():
        print(f"{ad}: bu makinede yazıcı açılamadı, atlandı")
        continue
    for f in kareler:
        vw.write(f)
    vw.release()
    c = cv2.VideoCapture(str(dosya))
    ps, cozulen = [], []
    for f in kareler:
        ok, gg = c.read()
        if not ok:
            break
        ps.append(psnr(f, gg))
        cozulen.append(gg)
    c.release()
    n = dosya.stat().st_size
    print(f"{ad}: {n:,d} bayt, {8 * n / (len(kareler) * w_ * h_):.3f} bit/piksel, "
          f"PSNR ortalama {np.mean(ps):.2f} dB, en düşük {np.min(ps):.2f} dB (kare {int(np.argmin(ps))})")
    video[ad] = (cozulen, ps)
    dosya.unlink()
tmp.rmdir()

# Şekil 7: H.264'ün en düşük PSNR'li karesinde en çok hareket eden 96x96 kesit
if video:
    ad0 = next(iter(video))
    k = int(np.argmin(video[ad0][1]))
    hareket = np.abs(kareler[k].astype(np.int16) - kareler[max(k - 1, 0)].astype(np.int16)).sum(axis=2)
    s = 96
    toplam = cv2.boxFilter(hareket.astype(np.float64), -1, (s, s), normalize=False)[s // 2: h_ - s // 2, s // 2: w_ - s // 2]
    y0, x0 = np.unravel_index(np.argmax(toplam), toplam.shape)
    print(f"Şekil 7: kare {k}, kesit y={y0}-{y0 + s}, x={x0}-{x0 + s} (önceki kareden en çok değişen bölge)")
    paneller = [("kaynak", kareler[k])] + [(a, v[0][k]) for a, v in video.items()]
    fig, ax = plt.subplots(1, len(paneller) + 1, figsize=(3.3 * (len(paneller) + 1), 3.6))
    for a, (bas, f) in zip(ax, paneller):
        kes = f[y0:y0 + s, x0:x0 + s]
        if bas != "kaynak":
            bas = f"{bas.split(' (')[0]}: {psnr(kareler[k][y0:y0 + s, x0:x0 + s], kes):.1f} dB"
        a.imshow(kes[..., ::-1], interpolation="nearest"); a.set_title(bas, fontsize=10); a.axis("off")
    fark = np.abs(kareler[k][y0:y0 + s, x0:x0 + s].astype(np.int16) - video[ad0][0][k][y0:y0 + s, x0:x0 + s]).max(axis=2)
    ax[-1].imshow(fark, cmap="magma", vmin=0, vmax=20, interpolation="nearest")
    ax[-1].set_title("|kaynak - H.264| (0-20)", fontsize=10); ax[-1].axis("off")
    plt.tight_layout(); plt.savefig(CIKTI / "0004_video_artefakt.png", dpi=110); plt.close()

# ===================================================================== 12. Doğruluk ve artırma
baslik("12. JPEG kalitesine göre doğruluk ve JPEG artırması")


def jpeg_gri(x, q):
    """Gri uint8 görüntüyü q kalitesiyle JPEG'e yazıp geri oku."""
    return cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(q)])[1], cv2.IMREAD_GRAYSCALE)


def artir(xs, rng):
    """JPEG artırması: her örneğe rastgele kalite q ~ U{2..95} uygula."""
    return np.stack([jpeg_gri(x, rng.integers(2, 96)) for x in xs])


def deney(ad, Xtr, ytr, Xte, yte, ozellik, rng):
    """Temiz ve artırmalı (1 temiz + 1 JPEG kopya) eğitim; test kalitesine göre doğruluk."""
    m_temiz = SVC().fit(ozellik(Xtr), ytr)
    m_art = SVC().fit(ozellik(np.concatenate([Xtr, artir(Xtr, rng)])), np.concatenate([ytr, ytr]))
    print(f"{ad}: eğitim {len(Xtr)}, test {len(Xte)}")
    print("  test kalitesi  PSNR(dB)  temiz-eğitim  artırmalı-eğitim")
    sonuc = []
    for q in (None, 50, 20, 10, 5, 2):
        Xt = Xte if q is None else np.stack([jpeg_gri(x, q) for x in Xte])
        p = np.mean([psnr(a, b) for a, b in zip(Xte, Xt)]) if q else float("inf")
        a1 = (m_temiz.predict(ozellik(Xt)) == yte).mean()
        a2 = (m_art.predict(ozellik(Xt)) == yte).mean()
        sonuc.append((q, a1, a2))
        print(f"  {'kaynak' if q is None else q:>8}     {p:6.2f}     {a1:.3f}         {a2:.3f}")
    return sonuc


# (a) Rakamlar: sklearn digits, 16x16'ya büyütülmüş; şekil kaba, yüksek frekansa az bağlı.
rng = np.random.default_rng(0)
dg = load_digits()
X16 = np.stack([cv2.resize((x / 16 * 255).astype(np.uint8), (16, 16), interpolation=cv2.INTER_LINEAR) for x in dg.images])
sira = rng.permutation(len(X16))
tr, te = sira[:1200], sira[1200:]
piksel = lambda xs: xs.reshape(len(xs), -1) / 255.0
s_rakam = deney("(a) rakamlar 16x16, SVC(piksel)", X16[tr], dg.target[tr], X16[te], dg.target[te], piksel, rng)

# (b) İnce doku: 32x32 sinüs ızgarası; sınıf = uzaysal frekans (0,18-0,24 ya da 0,26-0,32 devir/piksel).
N = 32
yy, xx = np.mgrid[0:N, 0:N]


def izgara_uret(n):
    X, y = [], []
    for i in range(n):
        c = i % 2
        f = rng.uniform(0.18, 0.24) if c == 0 else rng.uniform(0.26, 0.32)
        th, ph, A = rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi), rng.uniform(15, 40)
        im = 128 + A * np.cos(2 * np.pi * f * (xx * np.cos(th) + yy * np.sin(th)) + ph) + rng.normal(0, 8, (N, N))
        X.append(np.clip(im, 0, 255).astype(np.uint8))
        y.append(c)
    return np.stack(X), np.array(y)


def genlik(xs):
    """Özellik: log(1 + |FFT|), yani genlik spektrumu (Ders 0007); faz ve konumdan bağımsız."""
    F = np.abs(np.fft.fft2(xs.astype(np.float64) - 128, axes=(1, 2)))
    return np.log1p(F.reshape(len(xs), -1))


Xtr, ytr = izgara_uret(1500)
Xte, yte = izgara_uret(1000)
s_doku = deney("(b) ince doku 32x32, SVC(genlik spektrumu)", Xtr, ytr, Xte, yte, genlik, rng)

fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
qs = [2, 5, 10, 20, 50]
for sonuc, ad, st in ((s_rakam, "rakamlar", "o"), (s_doku, "ince doku", "s")):
    d = {q: (a1, a2) for q, a1, a2 in sonuc}
    ax[0].plot(qs, [d[q][0] for q in qs], st + "-", label=f"{ad}: temiz eğitim")
    ax[0].plot(qs, [d[q][1] for q in qs], st + "--", label=f"{ad}: JPEG artırmalı")
ax[0].axhline(0.5, c="gray", lw=1, ls=":", label="doku: şans düzeyi")
ax[0].set_xscale("log"); ax[0].set_xticks(qs, [str(q) for q in qs]); ax[0].minorticks_off()
ax[0].set_xlabel("test JPEG kalitesi (log eksen)"); ax[0].set_ylabel("doğruluk")
ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ornek = Xte[1]
ax[1].imshow(np.hstack([ornek] + [jpeg_gri(ornek, q) for q in (20, 10, 5)]), cmap="gray", interpolation="nearest")
ax[1].set_title("doku örneği: kaynak | q=20 | q=10 | q=5", fontsize=10); ax[1].axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0004_jpeg_dogruluk.png", dpi=110); plt.close()
print("PNG: 0004_hsv_esikleme.png, 0004_jpeg_kalite.png, 0004_video_artefakt.png, 0004_jpeg_dogruluk.png")
