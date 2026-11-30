"""Ders 0008 — OpenCV ile verimli uygulama.

Bölümler:
  1. Bellek eşlemesi: HWC, uint8, adım (stride), C-bitişik; görünüm, kopya, ROI
  2. dst= ile çıktı tamponunu yeniden kullanma; bellek ayırma maliyeti
  3. Elle örnek: gama LUT, 5 dokunuşlu Gauss, eşik, doygun toplama
  4. Veri türü: uint8 ve float32; doygun aritmetik ve NumPy taşması
  5. Aynı hat (gama + Gauss + eşik): Python döngüsü, NumPy, OpenCV, UMat; kare başına ms
  6. İş parçacığı: cv2.setNumThreads ölçeklemesi ve GIL'in bırakılması
  7. Kare bütçesi: 25 FPS = 40 ms; çözünürlük düşürme ve ROI
  8. T-API ve cv2.cuda: yükleme/indirme maliyeti, CUDA'sız pip paketi
  9. Ölçüm yöntemi: ısınma, tekrar, medyan, p95
 10. VideoCapture: dosyadan kare okuma ve tampon gecikmesi benzetimi
Bu derste kamera karesi yerine OpenCV örnek videosu (vtest.avi) kullanılır.
Süreler bu makineye özgüdür; başka işler aynı anda çalışırken alınmış olabilir.
Yalnız CPU hesap; UMat bölümü OpenCL aygıtını kullanır (bu makinede GPU sürücüsü).
"""
import math
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "opencv"
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=4, suppress=True)

GAMA = 2.2                                 # SZ (3.7): g = f^(1/gamma)
KSIZE, SIGMA = 5, 1.0                      # Gauss çekirdeği
ESIK = 127                                 # cv2: dst = 255 eğer src > 127
VARSAYILAN_IP = cv2.getNumThreads()        # başlangıçtaki iş parçacığı sayısı


def baslik(s):
    print(f"\n=== {s} ===")


# ---------------------------------------------------------------- ölçüm aracı
def olc(f, isinma=5, tekrar=30):
    """f()'yi isinma kez boşa çalıştır, sonra tekrar kez ölç. ms cinsinden dizi döner."""
    for _ in range(isinma):
        f()
    t = np.empty(tekrar)
    for i in range(tekrar):
        t0 = time.perf_counter_ns()
        f()
        t[i] = (time.perf_counter_ns() - t0) / 1e6
    return t


def ozet(t):
    """Medyan ve p95 (np.percentile, doğrusal ara değerleme)."""
    return float(np.median(t)), float(np.percentile(t, 95))


# ---------------------------------------------------------------- hattın parçaları
def gama_lut(gama=GAMA):
    """256 girişli tablo: LUT[v] = round(255 * (v/255)^(1/gama))."""
    v = np.arange(256, dtype=np.float64) / 255.0
    return np.clip(np.rint(255.0 * v ** (1.0 / gama)), 0, 255).astype(np.uint8)


LUT = gama_lut()
K1 = cv2.getGaussianKernel(KSIZE, SIGMA).ravel()       # 5 dokunuş, toplamı 1
K2 = np.outer(K1, K1)                                  # SZ (3.20): K = v h^T


def yansit101(i, n):
    """BORDER_REFLECT_101: -1 -> 1, -2 -> 2, n -> n-2, n+1 -> n-3."""
    if i < 0:
        return -i
    if i >= n:
        return 2 * n - 2 - i
    return i


def hat_dongu(gri):
    """Piksel döngüsü: her piksel için gama, 5x5 Gauss, eşik. Yalnız küçük kırpıntıda."""
    h, w = gri.shape
    gam = np.empty((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            gam[y, x] = LUT[gri[y, x]]
    out = np.empty((h, w), np.uint8)
    r = KSIZE // 2
    for y in range(h):
        for x in range(w):
            s = 0.0
            for dy in range(-r, r + 1):
                yy = yansit101(y + dy, h)
                for dx in range(-r, r + 1):
                    s += K2[dy + r, dx + r] * gam[yy, yansit101(x + dx, w)]
            g = int(round(s))
            out[y, x] = 255 if g > ESIK else 0
    return out


def hat_numpy(gri):
    """Vektörleştirilmiş: LUT dizinleme, ayrılabilir Gauss (iki 1B geçiş), karşılaştırma."""
    gam = LUT[gri]                                       # dizinleme = tablo okuma
    p = np.pad(gam, KSIZE // 2, mode="reflect").astype(np.float32)   # reflect = REFLECT_101
    h, w = gri.shape
    yatay = np.zeros((h + KSIZE - 1, w), np.float32)
    for j in range(KSIZE):                               # 5 kaydırılmış dilim
        yatay += K1[j] * p[:, j:j + w]
    dikey = np.zeros((h, w), np.float32)
    for i in range(KSIZE):
        dikey += K1[i] * yatay[i:i + h, :]
    g = np.rint(dikey)
    return np.where(g > ESIK, 255, 0).astype(np.uint8)


def hat_numpy_ara(gri):
    """hat_numpy'nin eşikten önceki Gauss çıktısı (uint8), karşılaştırma için."""
    gam = LUT[gri]
    p = np.pad(gam, KSIZE // 2, mode="reflect").astype(np.float32)
    h, w = gri.shape
    yatay = np.zeros((h + KSIZE - 1, w), np.float32)
    for j in range(KSIZE):
        yatay += K1[j] * p[:, j:j + w]
    dikey = np.zeros((h, w), np.float32)
    for i in range(KSIZE):
        dikey += K1[i] * yatay[i:i + h, :]
    return np.clip(np.rint(dikey), 0, 255).astype(np.uint8)


class HatOpenCV:
    """OpenCV sürümü; ara ve çıktı tamponları bir kez ayrılır, her karede dst= ile yeniden kullanılır."""

    def __init__(self, shape):
        self.gam = np.empty(shape, np.uint8)
        self.bul = np.empty(shape, np.uint8)
        self.out = np.empty(shape, np.uint8)

    def __call__(self, gri):
        cv2.LUT(gri, LUT, dst=self.gam)
        cv2.GaussianBlur(self.gam, (KSIZE, KSIZE), SIGMA, dst=self.bul)
        cv2.threshold(self.bul, ESIK, 255, cv2.THRESH_BINARY, dst=self.out)
        return self.out


def hat_opencv_yeni(gri):
    """Aynı OpenCV hattı, ama her çağrıda yeni çıktı dizisi ayrılır."""
    gam = cv2.LUT(gri, LUT)
    bul = cv2.GaussianBlur(gam, (KSIZE, KSIZE), SIGMA)
    return cv2.threshold(bul, ESIK, 255, cv2.THRESH_BINARY)[1]


def hat_umat(u):
    """T-API: girdi UMat ise her çağrı OpenCL çekirdeğiyle çalışabilir; çıktı UMat."""
    gam = cv2.LUT(u, LUT)
    bul = cv2.GaussianBlur(gam, (KSIZE, KSIZE), SIGMA)
    return cv2.threshold(bul, ESIK, 255, cv2.THRESH_BINARY)[1]


# ---------------------------------------------------------------- veri
def video_yolu():
    yol = VERI / "vtest.avi"
    if not yol.exists():
        print("vtest.avi yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi")
        raise SystemExit(1)
    return yol


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, OpenCV {cv2.__version__}")
    print(f"CPU mantıksal çekirdek: {os.cpu_count()}, cv2.getNumThreads(): {VARSAYILAN_IP}")

    # ============================================================ 1
    baslik("1. Bellek eşlemesi: HWC, adım, görünüm ve kopya")
    img = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)   # 4 satır, 6 sütun, 3 kanal
    print("img shape", img.shape, "dtype", img.dtype, "strides", img.strides,
          "C-bitişik", img.flags["C_CONTIGUOUS"])
    y, x, c = 2, 3, 1
    adres = y * img.strides[0] + x * img.strides[1] + c * img.strides[2]
    print(f"(y={y}, x={x}, c={c}) bayt konumu = {y}*18 + {x}*3 + {c}*1 = {adres};"
          f" düz dizide değer {img.ravel()[adres]}, img[y,x,c] = {img[y, x, c]}")
    roi = img[1:3, 2:5]
    kayma = roi.__array_interface__["data"][0] - img.__array_interface__["data"][0]
    print("roi = img[1:3, 2:5]: shape", roi.shape, "strides", roi.strides,
          "C-bitişik", roi.flags["C_CONTIGUOUS"], "ortak bellek", np.shares_memory(roi, img),
          "başlangıç kayması", kayma, "bayt")
    kop = img[1:3, 2:5].copy()
    print("roi.copy(): strides", kop.strides, "C-bitişik", kop.flags["C_CONTIGUOUS"],
          "ortak bellek", np.shares_memory(kop, img))
    cv2.rectangle(roi, (0, 0), (2, 1), (255, 255, 255), -1)        # ROI'ye yerinde çizim
    print("ROI'ye cv2.rectangle sonrası img[1,2] =", img[1, 2], "(asıl dizi değişti)")
    for ad, dizi in [("img[..., 0] (tek kanal)", img[..., 0]), ("img[:, ::2] (sütun atlama)", img[:, ::2]),
                     ("img.transpose(1,0,2)", img.transpose(1, 0, 2))]:
        try:
            cv2.rectangle(dizi, (0, 0), (1, 1), 0, -1)
            print(f"  çıktı olarak {ad}: kabul edildi")
        except cv2.error as e:
            satir = [s for s in str(e).splitlines() if "Layout" in s][0].strip(" >-")
            print(f"  çıktı olarak {ad}: HATA -> {satir}; strides {dizi.strides}")
    girdi = img[:, ::2]
    sonuc = cv2.GaussianBlur(girdi, (3, 3), 1.0)
    print("girdi olarak img[:, ::2] (strides", girdi.strides, "): kabul edildi, OpenCV önce kopyalar;"
          " sonuç strides", sonuc.strides)
    bgr = cv2.imread(str(VERI / "baboon.jpg"))
    print("cv2.imread baboon.jpg: shape", bgr.shape, "dtype", bgr.dtype, "strides", bgr.strides,
          "-> HWC, BGR sırası")
    rgb_gorunum = bgr[..., ::-1]
    print("bgr[..., ::-1] strides", rgb_gorunum.strides, "C-bitişik", rgb_gorunum.flags["C_CONTIGUOUS"],
          "; np.ascontiguousarray sonrası", np.ascontiguousarray(rgb_gorunum).strides)

    # ============================================================ veri: video karesi
    cap = cv2.VideoCapture(str(video_yolu()))
    ok, kare = cap.read()
    cap.release()
    gri_vga = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)                         # 576x768
    gri = cv2.resize(gri_vga, (1920, 1080), interpolation=cv2.INTER_LINEAR)  # 1080p sahte IP kamera
    print(f"\nvtest.avi ilk kare {kare.shape} -> gri 1080p {gri.shape}, {gri.nbytes / 1e6:.3f} MB;"
          f" BGR 1080p {1920 * 1080 * 3 / 1e6:.3f} MB")

    # ============================================================ 2
    baslik("2. dst= ile çıktı tamponunu yeniden kullanma")
    out = np.empty_like(gri)
    r = cv2.GaussianBlur(gri, (5, 5), 1.0, dst=out)
    print("doğru tür ve boyutta dst: dönen nesne dst ile aynı mı?", r is out)
    yanlis = np.empty((1080, 1920), np.float32)
    r2 = cv2.GaussianBlur(gri, (5, 5), 1.0, dst=yanlis)
    print("float32 dst verildi: dönen nesne aynı mı?", r2 is yanlis, "dönen dtype", r2.dtype,
          "-> OpenCV sessizce yeni dizi ayırdı")
    a = gri
    b = gri[::-1].copy()
    tampon = np.empty_like(a)
    for ad, f in [("cv2.add(a, b)            yeni dizi", lambda: cv2.add(a, b)),
                  ("cv2.add(a, b, dst=tampon) yeniden", lambda: cv2.add(a, b, dst=tampon)),
                  ("np.empty(1080x1920) + ilk yazma", lambda: np.empty((1080, 1920), np.uint8).fill(0)),
                  ("tampon.fill(0) (sayfalar hazır)", lambda: tampon.fill(0))]:
        m, p = ozet(olc(f, isinma=10, tekrar=200))
        print(f"  {ad:38s} medyan {m:.4f} ms  p95 {p:.4f} ms")
    buyuk = 1920 * 1080 * 3 * 4                                      # float32 BGR 1080p, 24.9 MB
    m1, p1 = ozet(olc(lambda: np.empty(buyuk, np.uint8).fill(0), isinma=3, tekrar=30))
    tb = np.empty(buyuk, np.uint8)
    m2, p2 = ozet(olc(lambda: tb.fill(0), isinma=3, tekrar=30))
    print(f"  24.9 MB: yeni ayır + yaz medyan {m1:.3f} ms, hazır tampona yaz medyan {m2:.3f} ms,"
          f" oran {m1 / m2:.2f}")

    # ============================================================ 3
    baslik("3. Elle örnek")
    v = 64
    ara = v / 255
    print(f"gama: v={v}, v/255={ara:.5f}, ln={math.log(ara):.5f}, /2.2={math.log(ara) / GAMA:.6f},"
          f" exp={math.exp(math.log(ara) / GAMA):.5f}, *255={255 * math.exp(math.log(ara) / GAMA):.3f},"
          f" LUT[64]={LUT[64]}, cv2.LUT={cv2.LUT(np.array([[64]], np.uint8), LUT)[0, 0]}")
    print("LUT[0, 16, 64, 128, 192, 255] =", LUT[[0, 16, 64, 128, 192, 255]])
    print("Gauss çekirdeği k =", K1, "toplam", K1.sum())
    sat = np.array([10, 50, 90, 200, 220], np.float64)
    terim = K1 * sat
    print("satır", sat, "terimler", terim, "toplam", terim.sum())
    yama = np.tile(np.array([10, 50, 90, 200, 220], np.uint8), (5, 1))   # 5x5, satırlar aynı
    print("5x5 yama (her satır aynı) merkez, cv2.GaussianBlur uint8:",
          cv2.GaussianBlur(yama, (5, 5), 1.0)[2, 2],
          " float32:", cv2.GaussianBlur(yama.astype(np.float32), (5, 5), 1.0)[2, 2])
    t = np.array([[126, 127, 128]], np.uint8)
    print("cv2.threshold([126,127,128], 127, 255, BINARY) =", cv2.threshold(t, 127, 255, cv2.THRESH_BINARY)[1])
    print("uint8: 250 + 10 NumPy =", (np.array([250], np.uint8) + np.array([10], np.uint8))[0],
          ", cv2.add =", cv2.add(np.array([[250]], np.uint8), np.array([[10]], np.uint8))[0, 0])
    print("uint8: 10 - 20 NumPy =", (np.array([10], np.uint8) - np.array([20], np.uint8))[0],
          ", cv2.subtract =", cv2.subtract(np.array([[10]], np.uint8), np.array([[20]], np.uint8))[0, 0])
    print("uint8: 100 * 3 NumPy =", (np.array([100], np.uint8) * np.uint8(3))[0],
          ", cv2.multiply =", cv2.multiply(np.array([[100]], np.uint8), np.array([[3]], np.uint8))[0, 0])
    print("cv2.multiply(7, 0.5) yuvarlama:", cv2.multiply(np.array([[7, 5, 3]], np.uint8), 0.5).ravel(),
          "(7*0.5=3.5, 5*0.5=2.5, 3*0.5=1.5)")
    uc = np.full((1, 1, 3), 100, np.uint8)
    print("3 kanal + skaler: cv2.add(uc, 10) =", cv2.add(uc, 10).ravel(),
          " cv2.add(uc, (10,0,0,0)) =", cv2.add(uc, (10, 0, 0, 0)).ravel())
    zaman = np.array([4.1, 4.0, 4.3, 4.2, 9.8, 4.1, 4.0, 4.4, 4.2, 4.1])
    s = np.sort(zaman)
    print("10 ölçüm (ms):", zaman, "sıralı:", s)
    h95 = (len(s) - 1) * 0.95
    print(f"ortalama {zaman.mean():.3f}, medyan {np.median(zaman):.3f}, h=(n-1)*0.95={h95:.2f},"
          f" p95 = s[8] + 0.55*(s[9]-s[8]) = {s[8] + 0.55 * (s[9] - s[8]):.3f},"
          f" np.percentile = {np.percentile(zaman, 95):.3f}")

    # ============================================================ 4
    baslik("4. Veri türü: uint8 ve float32")
    grif = gri.astype(np.float32) / 255.0
    print(f"bellek: uint8 {gri.nbytes / 1e6:.3f} MB, float32 {grif.nbytes / 1e6:.3f} MB, float64"
          f" {gri.nbytes * 8 / 1e6:.3f} MB")
    for ad, src in [("uint8  ", gri), ("float32", grif), ("float64", grif.astype(np.float64))]:
        m, p = ozet(olc(lambda s=src: cv2.GaussianBlur(s, (5, 5), 1.0), isinma=10, tekrar=100))
        print(f"  GaussianBlur 5x5 {ad}: medyan {m:.3f} ms, p95 {p:.3f} ms")
    try:
        cv2.LUT(grif, LUT)
    except cv2.error as e:
        print("cv2.LUT(float32 girdi) HATA:", str(e).splitlines()[0][-90:])
    us = lambda: np.clip(np.rint(255.0 * (gri / 255.0) ** (1.0 / GAMA)), 0, 255).astype(np.uint8)
    m_us, p_us = ozet(olc(us, isinma=3, tekrar=30))
    m_lut, p_lut = ozet(olc(lambda: cv2.LUT(gri, LUT), isinma=10, tekrar=100))
    print(f"gama 1080p: doğrudan üs (np.rint(255*(g/255)**(1/2.2))) medyan {m_us:.2f} ms (p95 {p_us:.2f}),"
          f" cv2.LUT medyan {m_lut:.3f} ms (p95 {p_lut:.3f}), oran {m_us / m_lut:.0f},"
          f" en büyük fark {int(np.max(np.abs(us().astype(int) - cv2.LUT(gri, LUT).astype(int))))} DN")
    x8 = gri.astype(np.int32)
    toplam_np = (gri + gri[::-1])                           # uint8, mod 256
    toplam_cv = cv2.add(gri, gri[::-1].copy())              # doygun
    gercek = np.clip(x8 + x8[::-1], 0, 255)
    print(f"1080p kare + ters kare: NumPy yanlış piksel oranı {np.mean(toplam_np != gercek):.4f},"
          f" cv2.add yanlış piksel {int(np.sum(toplam_cv != gercek))}")
    ortalama_np = ((gri + gri[::-1]) // 2)
    ortalama_dogru = ((x8 + x8[::-1]) // 2).astype(np.uint8)
    print(f"(a+b)//2 uint8: en büyük hata {int(np.max(np.abs(ortalama_np.astype(int) - ortalama_dogru)))} DN;"
          f" cv2.addWeighted(a,0.5,b,0.5,0) en büyük hata"
          f" {np.max(np.abs(cv2.addWeighted(gri, 0.5, gri[::-1].copy(), 0.5, 0).astype(int) - (x8 + x8[::-1]) / 2)):.1f} DN")

    # ============================================================ 5
    baslik("5. Aynı hat: Python döngüsü, NumPy, OpenCV, UMat")
    kirp = np.ascontiguousarray(gri[500:596, 900:1028])       # 96x128
    t_d = olc(lambda: hat_dongu(kirp), isinma=1, tekrar=20)
    m_d = float(np.median(t_d))
    piksel_basi = m_d / kirp.size
    print(f"Python döngüsü {kirp.shape} kırpıntı: medyan {m_d:.1f} ms ({piksel_basi * 1e3:.2f} µs/piksel);"
          f" 1080p kestirimi {piksel_basi * gri.size / 1000:.1f} s/kare")
    ref_cv = HatOpenCV(kirp.shape)(kirp).copy()
    d_out = hat_dongu(kirp)
    n_out = hat_numpy(kirp)
    print("kırpıntıda eşik çıktısı farklı piksel: döngü-OpenCV", int(np.sum(d_out != ref_cv)),
          ", NumPy-OpenCV", int(np.sum(n_out != ref_cv)), ", döngü-NumPy", int(np.sum(d_out != n_out)))
    bul_np = hat_numpy_ara(gri)
    bul_cv = cv2.GaussianBlur(cv2.LUT(gri, LUT), (5, 5), 1.0)
    fark = np.abs(bul_np.astype(int) - bul_cv.astype(int))
    print(f"1080p Gauss ara çıktı NumPy(float32) - OpenCV(uint8 sabit nokta): en büyük {fark.max()} DN,"
          f" farklı piksel oranı {np.mean(fark > 0):.4f}")
    n_full = hat_numpy(gri)
    hcv = HatOpenCV(gri.shape)
    c_full = hcv(gri).copy()
    print(f"1080p eşik çıktısı NumPy-OpenCV farklı piksel {int(np.sum(n_full != c_full))}"
          f" / {gri.size} (yalnız Gauss değeri 127/128 sınırında)")

    sonuclar = {}
    sonuclar["Python döngüsü (kestirim)"] = (piksel_basi * gri.size, float(np.percentile(t_d, 95)) / kirp.size * gri.size)
    sonuclar["NumPy"] = ozet(olc(lambda: hat_numpy(gri), isinma=3, tekrar=30))
    sonuclar["OpenCV (yeni dizi)"] = ozet(olc(lambda: hat_opencv_yeni(gri), isinma=5, tekrar=100))
    sonuclar["OpenCV (dst=)"] = ozet(olc(lambda: hcv(gri), isinma=5, tekrar=100))

    print("OpenCL var mı:", cv2.ocl.haveOpenCL(), "kullanılıyor mu:", cv2.ocl.useOpenCL())
    aygit = cv2.ocl.Device.getDefault()
    print("OpenCL aygıtı:", aygit.name(), "| tür", "GPU" if aygit.type() == 4 else aygit.type(),
          "| hesap birimi", aygit.maxComputeUnits())
    u_gri = cv2.UMat(gri)
    t0 = time.perf_counter_ns()
    ilk = hat_umat(u_gri).get()
    print(f"UMat ilk çağrı (OpenCL çekirdek derleme/önbellek dahil): {(time.perf_counter_ns() - t0) / 1e6:.1f} ms")
    print("UMat sonucu OpenCV ile farklı piksel:", int(np.sum(ilk != c_full)))

    def umat_tam():                                         # yükle + hesapla + indir
        return hat_umat(cv2.UMat(gri)).get()

    def umat_yerinde():                                     # veri aygıtta; yalnız hesap
        r = hat_umat(u_gri)
        cv2.ocl.finish()                                    # OpenCL eşzamansız: bitmesini bekle
        return r

    sonuclar["UMat (yükle+hesapla+indir)"] = ozet(olc(umat_tam, isinma=10, tekrar=100))
    sonuclar["UMat (veri aygıtta)"] = ozet(olc(umat_yerinde, isinma=10, tekrar=100))
    cv2.ocl.setUseOpenCL(False)
    sonuclar["UMat (OpenCL kapalı)"] = ozet(olc(umat_tam, isinma=5, tekrar=100))
    cv2.ocl.setUseOpenCL(True)

    print(f"\nKare başına süre, 1080p gri ({gri.shape[1]}x{gri.shape[0]}), cv2 iş parçacığı {cv2.getNumThreads()}:")
    ref = sonuclar["OpenCV (dst=)"][0]
    print(f"  {'sürüm':30s} {'medyan ms':>12s} {'p95 ms':>12s} {'OpenCV(dst=)ye oran':>20s}")
    for ad, (m, p) in sonuclar.items():
        print(f"  {ad:30s} {m:12.3f} {p:12.3f} {m / ref:20.1f}")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    adlar = list(sonuclar)
    med = [sonuclar[k][0] for k in adlar]
    ax.barh(adlar[::-1], med[::-1], color="#3b6ea8")
    ax.set_xscale("log")
    ax.axvline(40, color="#c0392b", ls="--", lw=1)
    ax.text(40 * 1.1, 0.0, "40 ms (25 FPS)", color="#c0392b", va="bottom", fontsize=8)
    for i, m in enumerate(med[::-1]):
        x_et = 40 * 1.1 if 40 / 4 < m < 40 else m * 1.15          # etiket kesikli çizgiye binmesin
        ax.text(x_et, i, f"{m:.3g} ms", va="center", fontsize=8)
    ax.set_xlabel("kare başına medyan süre (ms, log)")
    ax.set_title("Gama + Gauss 5x5 + eşik, 1080p gri kare")
    ax.set_xlim(0.05, max(med) * 20)
    fig.tight_layout()
    fig.savefig(CIKTI / "0008_sure_tablosu.png", dpi=120)
    plt.close(fig)

    fig, axs = plt.subplots(1, 4, figsize=(12, 2.6))
    for a_, (ad, im) in zip(axs, [("girdi (gri)", gri), ("gama LUT", cv2.LUT(gri, LUT)),
                                  ("Gauss 5x5", bul_cv), ("eşik > 127", c_full)]):
        a_.imshow(im[300:780, 700:1340], cmap="gray", vmin=0, vmax=255)
        a_.set_title(ad, fontsize=9)
        a_.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0008_hat_adimlari.png", dpi=110)
    plt.close(fig)

    # ============================================================ 6
    baslik("6. İş parçacığı: setNumThreads ve GIL")
    agir = lambda: cv2.bilateralFilter(gri, 9, 50, 5)       # piksel başına ~80 komşu, paralel döngü
    ip_listesi = [1, 2, 4, 8, 16]
    ip_sure = []
    for n in ip_listesi:
        cv2.setNumThreads(n)
        m, p = ozet(olc(agir, isinma=5, tekrar=40))
        ip_sure.append(m)
        print(f"  setNumThreads({n:2d}): bilateralFilter d=9 1080p medyan {m:.3f} ms, p95 {p:.3f} ms,"
              f" hızlanma {ip_sure[0] / m:.2f}")
    cv2.setNumThreads(1)                                     # GIL deneyi: OpenCV'nin kendi paraleli kapalı
    kareler = [gri.copy() for _ in range(16)]
    is_cv = lambda k: cv2.GaussianBlur(k, (0, 0), 3.0)

    def is_py(_):
        s = 0
        for i in range(300_000):
            s += i * i
        return s

    gil = {}
    for ad, f in [("OpenCV GaussianBlur", is_cv), ("saf Python döngüsü", is_py)]:
        t_sira = np.median(olc(lambda: [f(k) for k in kareler], isinma=1, tekrar=20))
        with ThreadPoolExecutor(max_workers=4) as hav:
            t_paralel = np.median(olc(lambda: list(hav.map(f, kareler)), isinma=1, tekrar=20))
        gil[ad] = (t_sira, t_paralel)
        print(f"  16 iş, {ad:20s}: sıralı {t_sira:8.1f} ms, 4 Python iş parçacığı {t_paralel:8.1f} ms,"
              f" hızlanma {t_sira / t_paralel:.2f}")
    cv2.setNumThreads(-1)
    print("setNumThreads(-1) sonrası getNumThreads():", cv2.getNumThreads())

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    axs[0].plot(ip_listesi, [ip_sure[0] / s for s in ip_sure], "o-", label="ölçülen")
    axs[0].plot(ip_listesi, ip_listesi, "--", color="gray", label="doğrusal (ideal)")
    axs[0].set_xscale("log", base=2)
    axs[0].set_xlabel("cv2.setNumThreads(n)")
    axs[0].set_ylabel("hızlanma")
    axs[0].set_title("bilateralFilter d=9, 1080p")
    axs[0].legend(fontsize=8)
    ad2 = list(gil)
    xs = np.arange(len(ad2))
    axs[1].bar(xs - 0.18, [gil[k][0] for k in ad2], 0.36, label="sıralı")
    axs[1].bar(xs + 0.18, [gil[k][1] for k in ad2], 0.36, label="4 iş parçacığı")
    axs[1].set_xticks(xs, ad2)
    axs[1].set_ylabel("16 iş, toplam ms")
    axs[1].set_title("GIL: OpenCV bırakır, saf Python bırakmaz")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0008_is_parcacigi.png", dpi=110)
    plt.close(fig)

    # ============================================================ 7
    baslik("7. Kare bütçesi: 25 FPS = 40 ms")
    print("bütçe = 1000 / 25 =", 1000 / 25, "ms")
    hcv_cache = {}
    for (w, h) in [(1920, 1080), (1280, 720), (960, 540), (640, 360)]:
        kucuk = cv2.resize(gri, (w, h), interpolation=cv2.INTER_AREA)
        m_r, _ = ozet(olc(lambda: cv2.resize(gri, (w, h), interpolation=cv2.INTER_AREA), tekrar=40)) if w != 1920 else (0.0, 0.0)
        hcv_cache[w] = HatOpenCV(kucuk.shape)
        m_np, p_np = ozet(olc(lambda: hat_numpy(kucuk), isinma=2, tekrar=20))
        m_cv, p_cv = ozet(olc(lambda: hcv_cache[w](kucuk), tekrar=60))
        print(f"  {w}x{h}: piksel oranı {w * h / gri.size:.4f}, küçültme {m_r:.3f} ms,"
              f" NumPy {m_np:.2f} ms (p95 {p_np:.2f}), OpenCV {m_cv:.3f} ms (p95 {p_cv:.3f})")
    roi_v = gri[540:1080, 480:1440]                          # alt orta yarı: 960x540 görünüm
    print("ROI görünüm C-bitişik:", roi_v.flags["C_CONTIGUOUS"], "ortak bellek:", np.shares_memory(roi_v, gri))
    h_roi = HatOpenCV(roi_v.shape)
    m_roi, p_roi = ozet(olc(lambda: h_roi(roi_v), tekrar=60))
    m_roin, _ = ozet(olc(lambda: hat_numpy(roi_v), isinma=2, tekrar=20))
    print(f"  ROI 960x540 (kopyasız): OpenCV {m_roi:.3f} ms (p95 {p_roi:.3f}), NumPy {m_roin:.2f} ms")
    s_ = 0.5
    print(f"  ölçek s={s_}: O(N) işlem s^2={s_ ** 2}; sabit fiziksel bulanıklıkta ayrılmaz çekirdek s^4={s_ ** 4},"
          f" ayrılabilir s^3={s_ ** 3}")

    # ============================================================ 8
    baslik("8. T-API aktarımı ve cv2.cuda")
    bgr1080 = cv2.resize(kare, (1920, 1080))
    for ad, dizi in [("gri 1080p", gri), ("BGR 1080p", bgr1080)]:
        def yukle_indir(d=dizi):
            u = cv2.UMat(d)
            u2 = cv2.add(u, 0)                               # aygıtta en ucuz işlem: aktarımı zorlar
            return u2.get()
        m, p = ozet(olc(yukle_indir, isinma=10, tekrar=100))
        print(f"  UMat yükle + add(0) + indir, {ad} ({dizi.nbytes / 1e6:.2f} MB):"
              f" medyan {m:.3f} ms, p95 {p:.3f} ms, ~{2 * dizi.nbytes / 1e6 / m:.2f} GB/s (iki yön)")
    u_res = cv2.UMat(gri)
    cv2.add(u_res, 0)
    cv2.ocl.finish()
    for ad, f in [("yalnız yükleme cv2.UMat(gri) + finish", lambda: (cv2.UMat(gri), cv2.ocl.finish())),
                  ("yalnız indirme u.get()", lambda: u_res.get()),
                  ("aygıtta add(0) + finish", lambda: (cv2.add(u_res, 0), cv2.ocl.finish())),
                  ("boş finish (kuyruk boş)", lambda: cv2.ocl.finish())]:
        m, p = ozet(olc(f, isinma=10, tekrar=100))
        print(f"  {ad:40s} medyan {m:.4f} ms, p95 {p:.4f} ms")
    print("cv2.cuda modülü var mı:", hasattr(cv2, "cuda"),
          "| getCudaEnabledDeviceCount():", cv2.cuda.getCudaEnabledDeviceCount())
    try:
        g = cv2.cuda.GpuMat()
        g.upload(gri)
    except cv2.error as e:
        print("GpuMat.upload HATA:", [s for s in str(e).splitlines() if "CUDA" in s][0].split("error: ")[-1])

    # ============================================================ 9
    baslik("9. Ölçüm yöntemi: ısınma, tekrar, medyan, p95")
    cv2.setNumThreads(-1)
    soguk = cv2.UMat(gri_vga[::-1].copy())
    t0 = time.perf_counter_ns()
    cv2.GaussianBlur(soguk, (7, 7), 2.0).get()               # bu çekirdek boyu ilk kez: derleme
    print(f"ilk UMat GaussianBlur 7x7 (yeni çekirdek): {(time.perf_counter_ns() - t0) / 1e6:.2f} ms")
    t = olc(lambda: cv2.GaussianBlur(soguk, (7, 7), 2.0).get(), isinma=0, tekrar=50)
    print("ısınmasız 50 ölçüm: ilk 3", np.round(t[:3], 3), f"| ortalama {t.mean():.3f}, medyan {np.median(t):.3f},"
          f" p95 {np.percentile(t, 95):.3f}, en büyük {t.max():.3f} ms")
    uzun = olc(lambda: hcv(gri), isinma=20, tekrar=1000)
    srt = np.sort(uzun)
    n = len(srt)
    # medyan için ~%95 güven aralığı: binom(n, 1/2) ile sıra istatistikleri
    j = int(np.floor(n / 2 - 1.96 * math.sqrt(n) / 2))
    k = int(np.ceil(n / 2 + 1.96 * math.sqrt(n) / 2))
    print(f"OpenCV hattı 1000 ölçüm: ortalama {uzun.mean():.4f}, medyan {np.median(uzun):.4f},"
          f" p95 {np.percentile(uzun, 95):.4f}, p99 {np.percentile(uzun, 99):.4f}, en büyük {uzun.max():.4f} ms")
    print(f"medyan %95 güven aralığı: sıra {j}..{k} (1 tabanlı) -> [{srt[j - 1]:.4f}, {srt[k - 1]:.4f}] ms")
    tick = cv2.getTickCount()
    hcv(gri)
    print(f"cv2.getTickCount ile tek ölçüm: {(cv2.getTickCount() - tick) / cv2.getTickFrequency() * 1e3:.4f} ms,"
          f" getTickFrequency = {cv2.getTickFrequency():.0f} Hz")

    # ============================================================ 10
    baslik("10. VideoCapture ve tampon gecikmesi")
    cap = cv2.VideoCapture(str(video_yolu()))
    print("arka uç:", cap.getBackendName(), "| FPS:", cap.get(cv2.CAP_PROP_FPS),
          "| kare sayısı:", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
          "| boy:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    print("CAP_PROP_BUFFERSIZE=1 kabul edildi mi (dosya arka ucu):", cap.set(cv2.CAP_PROP_BUFFERSIZE, 1))
    okuma = []
    kare_tampon = None
    for _ in range(200):
        t0 = time.perf_counter_ns()
        ok, kare_tampon = cap.read(kare_tampon)              # var olan diziye çöz (dst= gibi)
        okuma.append((time.perf_counter_ns() - t0) / 1e6)
    okuma = np.array(okuma)
    print(f"200 kare read(): medyan {np.median(okuma):.3f} ms, p95 {np.percentile(okuma, 95):.3f} ms;"
          f" kare {kare_tampon.shape}")
    grab = olc(cap.grab, isinma=0, tekrar=100)
    print(f"grab() (çöz, BGR'ye çevirme yok) medyan {np.median(grab):.3f} ms")
    cap.release()

    def benzet(B, P, T=40.0, sure=20_000.0, en_yeni=False):
        """Ayrık olay benzetimi. Kamera her T ms'de kare üretir; sürücü tamponu B kare tutar,
        doluyken yeni kare atılır. Tüketici tampondan en eskiyi (ya da en yeniyi) alır, P ms işler.
        Döner: alınan karelerin gecikmesi (işleme başlangıcı - çekim anı)."""
        tampon, gec, t, sonraki = [], [], 0.0, 0.0
        k = 0
        while t < sure:
            while k * T <= t:                              # t anına kadar gelen kareler
                if len(tampon) < B:
                    tampon.append(k * T)
                k += 1
            if not tampon:                                  # boşsa bir sonraki kareyi bekle
                t = k * T
                continue
            if en_yeni:
                cekim = tampon[-1]
                tampon.clear()
            else:
                cekim = tampon.pop(0)
            gec.append(t - cekim)
            t += P
        return np.array(gec)

    print("Benzetim: T=40 ms (25 FPS), işleme P ms, tampon B kare; kararlı durum (son yarı) gecikmesi")
    tablo = []
    for B in [1, 4, 16]:
        for P in [30.0, 60.0]:
            gg = benzet(B, P)
            son = gg[len(gg) // 2:]
            tablo.append((B, P, son))
            kuram = f"kuram [B*P-T, B*P) = [{B * P - 40:.0f}, {B * P:.0f})" if P > 40 else "kuram: P<T, tampon boş, 0"
            print(f"  B={B:2d}, P={P:4.0f}: medyan {np.median(son):7.1f} ms, en küçük {son.min():7.1f},"
                  f" en büyük {son.max():7.1f} ms; {kuram}")
    for P in [60.0]:
        gg = benzet(16, P, en_yeni=True)
        son = gg[len(gg) // 2:]
        print(f"  B=16, P={P:.0f}, en yeni kare alınır (tampon boşaltılır): medyan {np.median(son):.1f} ms,"
              f" en büyük {son.max():.1f} ms")

    fig, ax = plt.subplots(figsize=(8, 3.4))
    for B, P in [(1, 60.0), (4, 60.0), (16, 60.0)]:
        gg = benzet(B, P)
        ax.plot(np.arange(len(gg)) * P / 1000, gg, label=f"FIFO, B={B}, P={P:.0f} ms")
    gg = benzet(16, 60.0, en_yeni=True)
    ax.plot(np.arange(len(gg)) * 60 / 1000, gg, label="en yeni kare, B=16, P=60 ms", ls="--")
    ax.set_xlabel("zaman (s)")
    ax.set_ylabel("kare gecikmesi (ms)")
    ax.set_title("İşleme 40 ms'den yavaşken sürücü tamponu gecikmesi")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0008_tampon_gecikmesi.png", dpi=110)
    plt.close(fig)
    print("\nPNG: 0008_sure_tablosu.png, 0008_hat_adimlari.png, 0008_is_parcacigi.png, 0008_tampon_gecikmesi.png")


if __name__ == "__main__":
    main()
