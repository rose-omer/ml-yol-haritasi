# Ders 28: zaman ölçüm yardımcısı ve bellek biçimi adımları (yalnız NumPy; küçük boyut)
import time
import numpy as np

def zaman_olc(fn, isinma=3, tekrar=10, sync=None):
    """fn()'i isinma kez çalıştırıp at, sonra tekrar kez ölç; (ortalama, sapma, medyan) milisaniye döndür.
    sync: GPU'da her ölçümün başında ve sonunda çağrılacak işlev (ör. torch.cuda.synchronize)."""
    for _ in range(isinma):          # ısınma: ilk çağrı derleme, önbellek, bellek ayırma yükü taşır
        fn()
    if sync: sync()                  # ısınma işleri bitsin
    sureler = []
    for _ in range(tekrar):
        if sync: sync()              # önceki işin bitmesini bekle
        t0 = time.perf_counter()
        fn()
        if sync: sync()              # bu işin bitmesini bekle; yoksa yalnız "başlatma" süresi ölçülür
        sureler.append((time.perf_counter() - t0) * 1000.0)
    s = np.array(sureler)
    return float(s.mean()), float(s.std(ddof=1)), float(np.median(s))

a = np.random.default_rng(0).normal(size=(256, 256)).astype(np.float32)
b = np.random.default_rng(1).normal(size=(256, 256)).astype(np.float32)
ort, sap, med = zaman_olc(lambda: a @ b, isinma=3, tekrar=10)
print(f"256x256 matmul: ortalama {ort:.3f} ms, sapma {sap:.3f} ms, medyan {med:.3f} ms (sayılar makineye göre değişir)")

# --- Bellek biçimi: NCHW ve NHWC (channels_last) adımları, eleman cinsinden ---
N, C, H, W = 2, 3, 4, 5
nchw = np.zeros((N, C, H, W), dtype=np.float32)
print("\nNCHW şekil", nchw.shape, "adım (eleman):", tuple(s // 4 for s in nchw.strides))
# channels_last: bellekte (N,H,W,C) sıralı tut, mantıksal şekli (N,C,H,W) göster
nhwc_bellek = np.zeros((N, H, W, C), dtype=np.float32)
cl = nhwc_bellek.transpose(0, 3, 1, 2)         # görünüm: kopya yok, yalnız adımlar değişir
print("channels_last şekil", cl.shape, "adım (eleman):", tuple(s // 4 for s in cl.strides))
print("aynı mantıksal şekil, farklı bellek sırası; sürekli mi? NCHW:", nchw.flags["C_CONTIGUOUS"],
      "| channels_last:", cl.flags["C_CONTIGUOUS"])

# (n=1, c=2, h=3, w=1) elemanının düz bellek adresi iki düzende
n, c, h, w = 1, 2, 3, 1
adres_nchw = n * (C * H * W) + c * (H * W) + h * W + w
adres_cl = n * (H * W * C) + h * (W * C) + w * C + c
print("eleman (1,2,3,1): NCHW adresi", adres_nchw, "| channels_last adresi", adres_cl)
