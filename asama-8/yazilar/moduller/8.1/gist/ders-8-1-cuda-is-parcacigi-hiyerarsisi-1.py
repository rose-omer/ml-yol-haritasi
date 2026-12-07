"""Ders 0002 — CUDA iş parçacığı hiyerarşisi.

Bölümler:
  1. Cihaz özellikleri (cudaGetDeviceProperties karşılığı)
  2. Elle örnek: n = 10, blok = 4 -> 3 blok; her iş parçacığının indisi
  3. Vektör toplama: RawKernel, tavan bölme, sınır denetimi, NumPy ile karşılaştırma
  4. Sınır denetimi olmadan: dolgu bölgesine taşan yazma sayısı
  5. Izgara adımlı döngü: sabit, küçük ızgara ile aynı sonuç
  6. 2B parlaklık/kontrast çekirdeği: dim3 blok (16, 16), NumPy ile birebir karşılaştırma
  7. Blok içi __syncthreads(): paylaşımlı bellekte blok toplamı
  8. Warp ayrışması: aynı iş, üç dallanma deseni, süre oranı
  9. Eşzamansız başlatma ve hata denetimi
 10. Blok boyutu taraması ve doluluk: elle hesap ile sürücü API'si
Çalıştırma: araclar/gpu_calistir.py ile (tek GPU süreci). Tohum sabit. Birkaç saniye sürer.
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import cupy as cp
from cupy_backends.cuda.api import driver

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit


def tavan_bol(a, b):
    """ceil(a / b), yalnız tamsayı işlemiyle: (a + b - 1) // b."""
    return (a + b - 1) // b


def sure_ms(fn, tekrar=20, isinma=3):
    """GPU süresini CUDA olaylarıyla ölçer; ortanca değeri (ms) döndürür."""
    for _ in range(isinma):
        fn()
    cp.cuda.Device().synchronize()
    sureler = []
    for _ in range(tekrar):
        bas, son = cp.cuda.Event(), cp.cuda.Event()
        bas.record()
        fn()
        son.record()
        son.synchronize()
        sureler.append(cp.cuda.get_elapsed_time(bas, son))
    return float(np.median(sureler))


# ---------------------------------------------------------------- çekirdekler
KAYNAK = r'''
extern "C" {

// __device__: yalnız GPU'dan çağrılır; ana makine onu başlatamaz.
__device__ int kuresel_indis_1b() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

// Her iş parçacığı kendi kimliğini yazar (elle örneği doğrulamak için).
__global__ void kimlik_yaz(int* blok, int* is, int* kuresel, int n) {
    int i = kuresel_indis_1b();
    if (i < n) {                       // sınır denetimi
        blok[i] = blockIdx.x;
        is[i] = threadIdx.x;
        kuresel[i] = i;
    }
}

// Vektör toplama: c = a + b. Sınır denetimli.
__global__ void vektor_topla(const float* a, const float* b, float* c, int n) {
    int i = kuresel_indis_1b();
    if (i < n) c[i] = a[i] + b[i];
}

// Aynı çekirdek, sınır denetimi YOK (yalnız Bölüm 4'te, dolgulu tamponda).
__global__ void vektor_topla_denetimsiz(const float* a, const float* b, float* c, int n) {
    int i = kuresel_indis_1b();
    c[i] = a[i] + b[i];
}

// Izgara adımlı döngü: her iş parçacığı i, i + T, i + 2T, ... elemanlarını işler.
__global__ void vektor_topla_adimli(const float* a, const float* b, float* c, int n) {
    int T = blockDim.x * gridDim.x;    // ızgaradaki toplam iş parçacığı
    for (int i = kuresel_indis_1b(); i < n; i += T) c[i] = a[i] + b[i];
}

// 2B parlaklık/kontrast: y = clamp(rint(alfa * x + beta), 0, 255). x: sütun, y: satır.
__global__ void parlaklik(const unsigned char* girdi, unsigned char* cikti,
                          int genislik, int yukseklik, float alfa, float beta) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < genislik && y < yukseklik) {
        int i = y * genislik + x;      // satır öncelikli düz indis
        float v = alfa * (float)girdi[i] + beta;
        v = fminf(fmaxf(rintf(v), 0.0f), 255.0f);
        cikti[i] = (unsigned char)v;
    }
}

// Blok toplamı: paylaşımlı bellekte ağaç indirgeme; her adım arasında __syncthreads().
__global__ void blok_toplam(const float* a, float* blok_sonuc, int n) {
    extern __shared__ float s[];       // boyutu başlatmada verilir (blockDim.x * 4 bayt)
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    s[t] = (i < n) ? a[i] : 0.0f;      // sınır dışı iş parçacığı 0 katar
    __syncthreads();                   // bütün s[] dolmadan kimse okumasın
    for (int adim = blockDim.x / 2; adim > 0; adim >>= 1) {
        if (t < adim) s[t] += s[t + adim];
        __syncthreads();               // bu turun yazmaları bitmeden sonraki tur başlamasın
    }
    if (t == 0) blok_sonuc[blockIdx.x] = s[0];
}

// Warp ayrışması: desen 0 -> dal yok; 1 -> çift/tek iş parçacığı (warp içi ayrışma);
// 2 -> çift/tek warp (warp içinde herkes aynı dal).
__global__ void dallan(float* out, int n, int desen, int tur) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = (float)(i & 1023) * 1e-3f;
    int yol = 0;
    if (desen == 1) yol = threadIdx.x & 1;
    if (desen == 2) yol = (threadIdx.x >> 5) & 1;
    if (yol == 0) { for (int k = 0; k < tur; ++k) x = x * 0.9999f + 0.5f; }
    else          { for (int k = 0; k < tur; ++k) x = x * 1.0001f - 0.5f; }
    out[i] = x;
}

}
'''
mod = cp.RawModule(code=KAYNAK)            # NVRTC ile derlenir; nvcc ve MSVC gerekmez
k_kimlik = mod.get_function("kimlik_yaz")
k_topla = mod.get_function("vektor_topla")
k_topla_d = mod.get_function("vektor_topla_denetimsiz")
k_adimli = mod.get_function("vektor_topla_adimli")
k_parlak = mod.get_function("parlaklik")
k_toplam = mod.get_function("blok_toplam")
k_dallan = mod.get_function("dallan")
# FMA birleştirmesi kapalı sürüm (Bölüm 6 için)
mod_nofma = cp.RawModule(code=KAYNAK, options=("--fmad=false",))
k_parlak_nofma = mod_nofma.get_function("parlaklik")

# ---------------------------------------------------------------- 1
print("=== 1. Cihaz özellikleri ===")
p = cp.cuda.runtime.getDeviceProperties(0)
print("ad:", p["name"].decode(), "| hesap yeteneği:", f"{p['major']}.{p['minor']}",
      "| SM sayısı:", p["multiProcessorCount"])
for ad in ["warpSize", "maxThreadsPerBlock", "maxThreadsDim", "maxGridSize",
           "maxThreadsPerMultiProcessor", "maxBlocksPerMultiProcessor",
           "regsPerMultiprocessor", "sharedMemPerMultiprocessor", "sharedMemPerBlock",
           "sharedMemPerBlockOptin", "reservedSharedMemPerBlock"]:
    print(f"  {ad}: {p[ad]}")
SM = p["multiProcessorCount"]
print("SM başına en çok warp:", p["maxThreadsPerMultiProcessor"] // p["warpSize"],
      "| GPU'da aynı anda yerleşik en çok iş parçacığı:", SM * p["maxThreadsPerMultiProcessor"])

# ---------------------------------------------------------------- 2
print("\n=== 2. Elle örnek: n = 10, blockDim = 4 ===")
n, B = 10, 4
G = tavan_bol(n, B)
print("blok sayısı = ceil(10/4) =", G, "| başlatılan iş parçacığı =", G * B,
      "| boşta kalan =", G * B - n)
blok = cp.full(n, -1, cp.int32); isp = cp.full(n, -1, cp.int32); kur = cp.full(n, -1, cp.int32)
k_kimlik((G,), (B,), (blok, isp, kur, np.int32(n)))
print("blockIdx.x :", blok.get())
print("threadIdx.x:", isp.get())
print("i          :", kur.get())

# ---------------------------------------------------------------- 3
print("\n=== 3. Vektör toplama (sınır denetimli) ===")
n = 1_000_003                               # 256'nın katı değil
a_h = rng.standard_normal(n).astype(np.float32)
b_h = rng.standard_normal(n).astype(np.float32)
a = cp.asarray(a_h); b = cp.asarray(b_h)    # cudaMalloc + cudaMemcpy(HostToDevice)
c = cp.empty_like(a)                         # cudaMalloc
B = 256
G = tavan_bol(n, B)
print("n =", n, "| blok =", B, "| ızgara =", G, "| fazla iş parçacığı =", G * B - n)
k_topla((G,), (B,), (a, b, c, np.int32(n)))
c_h = c.get()                                # cudaMemcpy(DeviceToHost); örtük eşzamanlama
print("NumPy ile en büyük mutlak fark:", np.abs(c_h - (a_h + b_h)).max())
print("birebir eşit mi:", np.array_equal(c_h, a_h + b_h))

# ---------------------------------------------------------------- 4
print("\n=== 4. Sınır denetimi olmadan ===")
DOLGU = G * B - n                            # taşacak iş parçacığı sayısı
NOBET = np.float32(-12345.0)                 # nöbetçi değer
a_d = cp.zeros(n + DOLGU, cp.float32); a_d[:n] = a
b_d = cp.zeros(n + DOLGU, cp.float32); b_d[:n] = b
c_d = cp.full(n + DOLGU, NOBET, cp.float32)  # dolgu bölgesi nöbetçiyle dolu
k_topla_d((G,), (B,), (a_d, b_d, c_d, np.int32(n)))
degisen = int((c_d[n:] != NOBET).sum())
print(f"dolgu bölgesi {DOLGU} eleman; çekirdeğin yazdığı: {degisen}")
c_d2 = cp.full(n + DOLGU, NOBET, cp.float32)
k_topla((G,), (B,), (a_d, b_d, c_d2, np.int32(n)))
print("sınır denetimli sürümde dolguya yazılan:", int((c_d2[n:] != NOBET).sum()))
del a_d, b_d, c_d, c_d2

# ---------------------------------------------------------------- 5
print("\n=== 5. Izgara adımlı döngü ===")
G_kucuk = 4 * SM                             # SM başına 4 blok
c2 = cp.empty_like(a)
k_adimli((G_kucuk,), (B,), (a, b, c2, np.int32(n)))
toplam_is = G_kucuk * B
print("ızgara =", G_kucuk, "blok x", B, "=", toplam_is, "iş parçacığı;",
      "iş parçacığı başına eleman ~", round(n / toplam_is, 2))
print("tek geçişli sürümle birebir eşit mi:", bool(cp.array_equal(c, c2)))
c3 = cp.empty_like(a)
k_adimli((1,), (32,), (a, b, c3, np.int32(n)))   # uç durum: tek warp
print("1 blok x 32 iş parçacığı ile de eşit mi:", bool(cp.array_equal(c, c3)))

# ---------------------------------------------------------------- 6
print("\n=== 6. 2B parlaklık çekirdeği ===")
H, W = 1080, 1920
img_h = rng.integers(0, 256, size=(H, W), dtype=np.uint8)
alfa, beta = np.float32(1.3), np.float32(-20.0)
img = cp.asarray(img_h)
out = cp.empty_like(img)
blok2 = (16, 16)                             # (x, y): 256 iş parçacığı
izgara2 = (tavan_bol(W, 16), tavan_bol(H, 16))
print("blok =", blok2, "| ızgara =", izgara2, "| toplam iş parçacığı =",
      izgara2[0] * izgara2[1] * 256, "| piksel =", H * W)
ref = np.clip(np.rint(alfa * img_h.astype(np.float32) + beta), 0, 255).astype(np.uint8)
k_parlak(izgara2, blok2, (img, out, np.int32(W), np.int32(H), alfa, beta))
fark = out.get() != ref
print("FMA açık (varsayılan): farklı piksel =", int(fark.sum()))
print("  farkın çıktığı girdi değerleri:", np.unique(img_h[fark]).tolist())
# elle örnekteki girdiler: 256 değerin hepsi tek satırlık bir "görüntü"
tum = cp.arange(256, dtype=cp.uint8)
o_fma = cp.empty_like(tum); o_nofma = cp.empty_like(tum)
k_parlak((1, 1), (256, 1), (tum, o_fma, np.int32(256), np.int32(1), alfa, beta))
k_parlak_nofma((1, 1), (256, 1), (tum, o_nofma, np.int32(256), np.int32(1), alfa, beta))
ref256 = np.clip(np.rint(alfa * np.arange(256, dtype=np.float32) + beta), 0, 255).astype(np.uint8)
for xv in [10, 25, 35, 100, 200, 250]:
    print(f"  girdi {xv:3d}: float32 alfa*x = {float(alfa * np.float32(xv)):.7f}  NumPy={ref256[xv]}"
          f"  FMA açık={int(o_fma[xv])}  FMA kapalı={int(o_nofma[xv])}")
k_parlak_nofma(izgara2, blok2, (img, out, np.int32(W), np.int32(H), alfa, beta))
print("FMA kapalı (--fmad=false): farklı piksel =", int((out.get() != ref).sum()))
# elle örnekteki üç piksel
for xp, yp in [(0, 0), (17, 1), (1919, 1079)]:
    i = yp * W + xp
    print(f"  piksel (x={xp}, y={yp}): blockIdx=({xp // 16},{yp // 16}) threadIdx=({xp % 16},{yp % 16})"
          f" i={i}  girdi={img_h[yp, xp]} çıktı={int(out[yp, xp])}")

# ---------------------------------------------------------------- 7
print("\n=== 7. __syncthreads() ile blok toplamı ===")
B = 256
G = tavan_bol(n, B)
bs = cp.empty(G, cp.float32)
k_toplam((G,), (B,), (a, bs, np.int32(n)), shared_mem=B * 4)
pad = np.zeros(G * B, np.float64); pad[:n] = a_h
ref_bs = pad.reshape(G, B).sum(axis=1)
print("blok sayısı:", G, "| float64 referansa en büyük mutlak fark:",
      f"{np.abs(bs.get() - ref_bs).max():.3e}")
print("blok toplamlarının toplamı:", f"{float(bs.sum()):.4f}", "| float64:", f"{a_h.astype(np.float64).sum():.4f}")

# ---------------------------------------------------------------- 8
print("\n=== 8. Warp ayrışması ===")
nd, tur = 1 << 22, 4096
od = cp.empty(nd, cp.float32)
Gd = tavan_bol(nd, 256)
sureler = {}
for desen, ad in [(0, "dal yok"), (2, "warp başına dal"), (1, "warp içi ayrışma")]:
    sureler[desen] = sure_ms(lambda: k_dallan((Gd,), (256,), (od, np.int32(nd), np.int32(desen), np.int32(tur))), tekrar=10)
    print(f"desen {desen} ({ad}): {sureler[desen]:.3f} ms")
print("warp içi ayrışma / dal yok oranı:", round(sureler[1] / sureler[0], 2))
print("warp başına dal / dal yok oranı:", round(sureler[2] / sureler[0], 2))

# ---------------------------------------------------------------- 9
print("\n=== 9. Eşzamansız başlatma ve hata denetimi ===")
cp.cuda.Device().synchronize()
t0 = time.perf_counter()
k_dallan((Gd,), (256,), (od, np.int32(nd), np.int32(1), np.int32(4 * tur)))
t1 = time.perf_counter()
cp.cuda.Device().synchronize()               # cudaDeviceSynchronize
t2 = time.perf_counter()
print(f"başlatma çağrısının dönüş süresi: {(t1 - t0) * 1e3:.3f} ms")
print(f"eşzamanlamaya kadar geçen süre : {(t2 - t0) * 1e3:.3f} ms")
try:
    k_topla((1,), (2048,), (a, b, c, np.int32(n)))   # blok sınırı 1024
    cp.cuda.Device().synchronize()
    print("hata yok (beklenmiyordu)")
except Exception as e:
    print("blok = 2048 ile başlatma:", type(e).__name__, "-", str(e).splitlines()[0])
k_topla((G,), (256,), (a, b, c, np.int32(n)))
cp.cuda.Device().synchronize()
print("sonraki doğru başlatma çalıştı mı:", bool(cp.array_equal(c, cp.asarray(a_h + b_h))))

# ---------------------------------------------------------------- 10
print("\n=== 10. Blok boyutu ve doluluk ===")
print("vektor_topla yazmaç/iş parçacığı:", k_topla.num_regs,
      "| blok_toplam yazmaç:", k_toplam.num_regs, "| dallan yazmaç:", k_dallan.num_regs)


def doluluk_elle(B, yazmac, smem_blok):
    """Basitleştirilmiş doluluk: yazmaç ve paylaşımlı bellek ayırma tanecikleri yok sayılır."""
    warp_blok = tavan_bol(B, 32)
    s_is = p["maxThreadsPerMultiProcessor"] // (warp_blok * 32)
    s_blok = p["maxBlocksPerMultiProcessor"]
    s_reg = p["regsPerMultiprocessor"] // (yazmac * warp_blok * 32) if yazmac else 10**9
    s_smem = (p["sharedMemPerMultiprocessor"] // (smem_blok + p["reservedSharedMemPerBlock"])
              if smem_blok else 10**9)
    blok_sm = min(s_is, s_blok, s_reg, s_smem)
    return blok_sm, blok_sm * warp_blok / (p["maxThreadsPerMultiProcessor"] // 32)


n_t = 1 << 24
at = cp.asarray(rng.standard_normal(n_t).astype(np.float32))
bt = cp.asarray(rng.standard_normal(n_t).astype(np.float32))
ct = cp.empty_like(at)
boyutlar = [32, 64, 128, 256, 512, 1024]
ms_list = []
print(" blok | blok/SM elle | blok/SM API | doluluk | süre (ms) | GB/s")
for B in boyutlar:
    Gt = tavan_bol(n_t, B)
    ms = sure_ms(lambda: k_topla((Gt,), (B,), (at, bt, ct, np.int32(n_t))))
    ms_list.append(ms)
    bsm, dol = doluluk_elle(B, k_topla.num_regs, 0)
    api = driver.occupancyMaxActiveBlocksPerMultiprocessor(k_topla.kernel.ptr, B, 0)
    gbs = 3 * 4 * n_t / (ms * 1e-3) / 1e9
    print(f" {B:4d} | {bsm:12d} | {api:11d} | {dol:7.2f} | {ms:9.4f} | {gbs:6.1f}")
print("paylaşımlı bellek sınırlı durum: blok_toplam, B = 256, dinamik paylaşımlı bellek 40960 bayt")
bsm, dol = doluluk_elle(256, k_toplam.num_regs, 40960)
api = driver.occupancyMaxActiveBlocksPerMultiprocessor(k_toplam.kernel.ptr, 256, 40960)
print(f"  elle: {bsm} blok/SM, doluluk {dol:.3f} | API: {api} blok/SM")
onerilen = driver.occupancyMaxPotentialBlockSize(k_topla.kernel.ptr, 0, 0)
print("occupancyMaxPotentialBlockSize (vektor_topla):", onerilen)

# PNG 1: blok boyutu taraması
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=120)
gbs_list = [3 * 4 * n_t / (m * 1e-3) / 1e9 for m in ms_list]
ax.plot(boyutlar, gbs_list, "o-")
ax.set_xscale("log", base=2)
ax.set_xticks(boyutlar, [str(x) for x in boyutlar])
ax.set_xlabel("blok boyutu (iş parçacığı)")
ax.set_ylabel("etkin bant genişliği (GB/s)")
ax.set_ylim(0, max(gbs_list) * 1.1)               # eksen sıfırdan başlar
ax.set_title(f"vektör toplama, n = 2^24, {p['name'].decode()}")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0002_blok_boyutu.png")

# PNG 2: 2B ızgarada blockIdx haritası (küçük görüntü: 40 x 24, blok 16 x 16)
Wk, Hk = 40, 24
gx, gy = tavan_bol(Wk, 16), tavan_bol(Hk, 16)
harita = np.full((gy * 16, gx * 16), np.nan)
for by in range(gy):
    for bx in range(gx):
        harita[by * 16:(by + 1) * 16, bx * 16:(bx + 1) * 16] = by * gx + bx
maske = np.zeros_like(harita, dtype=bool); maske[:Hk, :Wk] = True
fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=120)
ax.imshow(np.where(maske, harita, np.nan), cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
ax.imshow(np.where(~maske, 1.0, np.nan), cmap="Greys", vmin=0, vmax=2, alpha=0.6, interpolation="nearest")
for by in range(gy):
    for bx in range(gx):
        cx = (bx * 16 + min((bx + 1) * 16, Wk)) / 2 - 0.5   # bloğun görüntü içindeki kısmının ortası
        cy = (by * 16 + min((by + 1) * 16, Hk)) / 2 - 0.5
        ax.text(cx, cy, f"({bx},{by})", ha="center", va="center", fontsize=9)
ax.axvline(Wk - 0.5, color="k", lw=1.5); ax.axhline(Hk - 0.5, color="k", lw=1.5)
ax.set_title(f"40 x 24 görüntü, blok 16 x 16, ızgara {gx} x {gy}; gri: sınır dışı iş parçacığı")
ax.set_xlabel("x (sütun)"); ax.set_ylabel("y (satır)")
fig.tight_layout()
fig.savefig(CIKTI / "0002_izgara_haritasi.png")
dis = gx * gy * 256 - Wk * Hk
print(f"\nharita: ızgara {gx} x {gy}, iş parçacığı {gx * gy * 256}, piksel {Wk * Hk}, sınır dışı {dis}")
print("PNG yazıldı:", "0002_blok_boyutu.png, 0002_izgara_haritasi.png")
print("tepe GPU belleği (CuPy havuzu, MB):", round(cp.get_default_memory_pool().total_bytes() / 2**20, 1))
