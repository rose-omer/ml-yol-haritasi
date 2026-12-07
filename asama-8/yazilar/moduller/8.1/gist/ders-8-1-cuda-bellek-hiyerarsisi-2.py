"""Ders 0003 — CUDA bellek hiyerarşisi ve birleştirilmiş erişim.

Bölümler:
  1. Cihaz özellikleri ve kuramsal bant genişliği (Best Practices Guide 9.2.1)
  2. Elle örnek: warp başına 32 baytlık sektör sayısı (adım, kayma); banka çatışması derecesi
  3. Gecikme merdiveni: yazmaç (bağımlı FMA), paylaşımlı bellek, L1, L2, DRAM (işaretçi kovalama)
  4. Kopya bant genişliği: L2'ye sığan ve sığmayan çalışma kümesi
  5. Adımlı (strided) okuma: etkin GB/s, sektör modeli ile karşılaştırma
  6. Transpoz: saf, karo (dolgusuz), karo (+1 dolgu); kopya üst sınırı
  7. Matris çarpımı: saf ve karo (16, 32); küresel okuma sayacı; cupy.matmul ile doğrulama
  8. Sabit bellek ve salt okunur önbellek: 65 katsayılı 1B evrişim; dağınık sabit okuma
  9. ncu yerine: her çekirdek için beklenen istek başına sektör tablosu
Çalıştırma: araclar/gpu_calistir.py ile (tek GPU süreci). Tohum sabit. Yaklaşık 2 dakika.
"""
import shutil
from pathlib import Path

import torch  # noqa: F401  # cuBLAS DLL'lerini yükler; cupy.matmul onları kullanır
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import cupy as cp
from cupy_backends.cuda.api import driver

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
ESIK_HATA = 1e-4                           # float32 doğrulama eşiği (göreli)
TUR = 5                                    # ölçüm turu (bkz. kararli_ms)


def tavan_bol(a, b):
    """ceil(a / b), yalnız tamsayı işlemiyle."""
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


def kararli_ms(fn, tekrar=10):
    """TUR turun ortancalarından en küçüğü: GPU canlı uygulamayla paylaşıldığı için."""
    return min(sure_ms(fn, tekrar=tekrar) for _ in range(TUR))


def goreli(a, b):
    """max |a-b| / max |b|."""
    return float(cp.abs(a - b).max() / cp.abs(b).max())


# ---------------------------------------------------------------- çekirdekler
KAYNAK = r'''
#ifndef KARO
#define KARO 32
#endif
#ifndef DOLGU
#define DOLGU 0
#endif
#define SATIR 8                               // transpozda blok: KARO x SATIR iş parçacığı
#ifdef SAYAC_AC
#define OKU_SAY() atomicAdd(sayac, 1ULL)      // her küresel okumayı say
#else
#define OKU_SAY()
#endif

extern "C" {

// ---------- 3. Gecikme: tek iş parçacığı bağımlı okuma zinciri ----------
__global__ void kovala(const int* sonraki, int isinma, int adim, long long* sure, int* batak) {
    int j = 0;
    for (int k = 0; k < isinma; ++k) j = sonraki[j];   // önbelleği ısıt
    long long t0 = clock64();
    for (int k = 0; k < adim; ++k) j = sonraki[j];     // her okuma bir öncekine bağlı
    long long t1 = clock64();
    sure[0] = t1 - t0;
    batak[0] = j;                                      // derleyici döngüyü silmesin
}

__global__ void kovala_paylasimli(const int* sonraki, int n, int adim, long long* sure, int* batak) {
    __shared__ int s[4096];
    for (int k = threadIdx.x; k < n; k += blockDim.x) s[k] = sonraki[k];
    __syncthreads();
    if (threadIdx.x == 0) {
        int j = 0;
        long long t0 = clock64();
        for (int k = 0; k < adim; ++k) j = s[j];
        long long t1 = clock64();
        sure[0] = t1 - t0;
        batak[0] = j;
    }
}

__global__ void fma_zinciri(float a, float b, int adim, long long* sure, float* batak) {
    float x = threadIdx.x;
    long long t0 = clock64();
    #pragma unroll 16
    for (int k = 0; k < adim; ++k) x = fmaf(x, a, b);  // her FMA bir öncekini bekler
    long long t1 = clock64();
    sure[0] = t1 - t0;
    batak[0] = x;
}

// ---------- 4-5. Kopya ve adımlı okuma ----------
__global__ void adimli_kopya(const float* girdi, float* cikti, int n, int adim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) cikti[i] = girdi[(size_t)i * adim];
}

__global__ void kaymali_kopya(const float* girdi, float* cikti, int n, int kayma) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) cikti[i] = girdi[i + kayma];
}

// ---------- 6. Transpoz (n, KARO'nun katı) ----------
__global__ void kopya_karo(const float* a, float* b, int n) {   // üst sınır: aynı desen, transpoz yok
    int x = blockIdx.x * KARO + threadIdx.x;
    int y = blockIdx.y * KARO + threadIdx.y;
    for (int j = 0; j < KARO; j += SATIR)
        b[(y + j) * n + x] = a[(y + j) * n + x];
}

__global__ void transpoz_saf(const float* a, float* b, int n) {
    int x = blockIdx.x * KARO + threadIdx.x;
    int y = blockIdx.y * KARO + threadIdx.y;
    for (int j = 0; j < KARO; j += SATIR)
        b[x * n + (y + j)] = a[(y + j) * n + x];      // okuma ardışık, yazma n adımlı
}

__global__ void transpoz_karo(const float* a, float* b, int n) {
    __shared__ float karo[KARO][KARO + DOLGU];
    int x = blockIdx.x * KARO + threadIdx.x;
    int y = blockIdx.y * KARO + threadIdx.y;
    for (int j = 0; j < KARO; j += SATIR)
        karo[threadIdx.y + j][threadIdx.x] = a[(y + j) * n + x];   // ardışık oku, satıra yaz
    __syncthreads();
    x = blockIdx.y * KARO + threadIdx.x;              // hedef karo: blok indisleri yer değiştirir
    y = blockIdx.x * KARO + threadIdx.y;
    for (int j = 0; j < KARO; j += SATIR)
        b[(y + j) * n + x] = karo[threadIdx.x][threadIdx.y + j];   // sütundan oku, ardışık yaz
}

// ---------- 7. Matris çarpımı C = A B (n x n, satır öncelikli) ----------
__global__ void matmul_saf(const float* A, const float* B, float* C, int n,
                           unsigned long long* sayac) {
    int sat = blockIdx.y * blockDim.y + threadIdx.y;
    int sut = blockIdx.x * blockDim.x + threadIdx.x;
    if (sat < n && sut < n) {
        float t = 0.f;
        for (int k = 0; k < n; ++k) {
            t += A[sat * n + k] * B[k * n + sut];
            OKU_SAY(); OKU_SAY();
        }
        C[sat * n + sut] = t;
    }
}

__global__ void matmul_karo(const float* A, const float* B, float* C, int n,
                            unsigned long long* sayac) {
    __shared__ float As[KARO][KARO];
    __shared__ float Bs[KARO][KARO];
    int tx = threadIdx.x, ty = threadIdx.y;
    int sat = blockIdx.y * KARO + ty;
    int sut = blockIdx.x * KARO + tx;
    float t = 0.f;
    for (int p = 0; p < (n + KARO - 1) / KARO; ++p) {
        int ka = p * KARO + tx;                       // A karosunun sütunu
        int kb = p * KARO + ty;                       // B karosunun satırı
        As[ty][tx] = (sat < n && ka < n) ? A[sat * n + ka] : 0.f;
        Bs[ty][tx] = (kb < n && sut < n) ? B[kb * n + sut] : 0.f;
        OKU_SAY(); OKU_SAY();
        __syncthreads();                              // 1: karo dolmadan kimse okumasın
        for (int k = 0; k < KARO; ++k) t += As[ty][k] * Bs[k][tx];
        __syncthreads();                              // 2: herkes bitirmeden karo ezilmesin
    }
    if (sat < n && sut < n) C[sat * n + sut] = t;
}

// ---------- 8. Sabit bellek ve salt okunur önbellek ----------
__constant__ float k_sabit[65];

__global__ void evrisim_sabit(const float* x, float* y, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) {
        float t = 0.f;
        for (int j = 0; j < 65; ++j) t += k_sabit[j] * x[i + j];   // warp aynı j'yi okur
        y[i] = t;
    }
}

__global__ void evrisim_kuresel(const float* x, const float* k, float* y, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) {
        float t = 0.f;
        for (int j = 0; j < 65; ++j) t += k[j] * x[i + j];
        y[i] = t;
    }
}

__global__ void evrisim_saltoku(const float* __restrict__ x, const float* __restrict__ k,
                                float* __restrict__ y, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) {
        float t = 0.f;
        for (int j = 0; j < 65; ++j) t += __ldg(&k[j]) * __ldg(&x[i + j]);
        y[i] = t;
    }
}

__global__ void sabit_okuma(float* y, int n, int dagin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float t = 0.f;
        for (int j = 0; j < 256; ++j) {
            int idx = dagin ? ((threadIdx.x + j) & 63) : (j & 63);   // dagin=1: warp'ta 32 farklı adres
            t += k_sabit[idx];
        }
        y[i] = t;
    }
}

__global__ void kuresel_okuma(const float* k, float* y, int n, int dagin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float t = 0.f;
        for (int j = 0; j < 256; ++j) {
            int idx = dagin ? ((threadIdx.x + j) & 63) : (j & 63);
            t += k[idx];
        }
        y[i] = t;
    }
}

}  // extern "C"
'''


def modul(*secenekler):
    return cp.RawModule(code=KAYNAK, options=tuple(secenekler))


M32 = modul("-DKARO=32")
M32_DOLGU = modul("-DKARO=32", "-DDOLGU=1")
M16 = modul("-DKARO=16")
M32_SAY = modul("-DKARO=32", "-DSAYAC_AC")
M16_SAY = modul("-DKARO=16", "-DSAYAC_AC")

# ================================================================ 1. Cihaz
print("=== 1. Cihaz özellikleri ===")
oz = cp.cuda.runtime.getDeviceProperties(0)
saat_ghz = oz["clockRate"] / 1e6                   # kHz -> GHz
bellek_saat_ghz = oz["memoryClockRate"] / 1e6
veri_yolu = oz["memoryBusWidth"]
B_TEPE = bellek_saat_ghz * 1e9 * (veri_yolu / 8) * 2 / 1e9   # Best Practices 9.2.1
print("ad:", oz["name"].decode(), "| hesaplama yeteneği:", f"{oz['major']}.{oz['minor']}",
      "| SM:", oz["multiProcessorCount"])
print(f"SM saati (en çok): {saat_ghz:.3f} GHz | bellek saati: {bellek_saat_ghz:.3f} GHz | veri yolu: {veri_yolu} bit")
print(f"kuramsal bant genişliği = {bellek_saat_ghz:.3f}e9 * {veri_yolu // 8} B * 2 = {B_TEPE:.2f} GB/s")
print(f"L2: {oz['l2CacheSize'] / 2**20:.0f} MiB | SM başına paylaşımlı: {oz['sharedMemPerMultiprocessor'] // 1024} KiB"
      f" | blok başına (varsayılan/en çok): {oz['sharedMemPerBlock'] // 1024}/{oz['sharedMemPerBlockOptin'] // 1024} KiB")
print(f"SM başına yazmaç: {oz['regsPerMultiprocessor']} (x 4 B = {oz['regsPerMultiprocessor'] * 4 // 1024} KiB)"
      f" | sabit bellek: {oz['totalConstMem'] // 1024} KiB | warp: {oz['warpSize']}")
pay_tepe = 32 * 4 * oz["multiProcessorCount"] * saat_ghz   # GB/s: 32 banka x 4 B x SM x saat
print(f"paylaşımlı bellek kuramsal üst sınır: 32 banka * 4 B * {oz['multiProcessorCount']} SM * {saat_ghz:.3f} GHz"
      f" = {pay_tepe / 1000:.1f} TB/s")


# ================================================================ 2. Elle örnek
def sektor_sayisi(adresler, sektor=32):
    """Bir warp isteğinin dokunduğu farklı 32 B sektör sayısı."""
    return len({a // sektor for a in adresler})


def banka_derecesi(kelime_indisleri):
    """Paylaşımlı bellek isteğinde en kalabalık bankadaki FARKLI kelime sayısı (yayın sayılmaz)."""
    bankalar = {}
    for w in kelime_indisleri:
        bankalar.setdefault(w % 32, set()).add(w)
    return max(len(s) for s in bankalar.values())


print("\n=== 2. Elle örnek: warp başına sektör (float32, 32 iş parçacığı) ===")
print("adım | bayt aralığı | sektör | kullanılan bayt / taşınan bayt")
for s in [1, 2, 4, 8, 16, 32]:
    adres = [4 * s * t for t in range(32)]
    k = sektor_sayisi(adres)
    print(f"{s:4d} | {adres[-1] + 4:12d} | {k:6d} | {128 / (32 * k):.4f}")
adres = [4 * (t + 1) for t in range(32)]
print("kayma 1 (hizasız):", sektor_sayisi(adres), "sektör, verim", f"{128 / (32 * sektor_sayisi(adres)):.4f}")
print("banka derecesi, karo[32][32] sütun okuma :", banka_derecesi([t * 32 + 0 for t in range(32)]))
print("banka derecesi, karo[32][33] sütun okuma :", banka_derecesi([t * 33 + 0 for t in range(32)]))
print("banka derecesi, karo[32][32] satır okuma :", banka_derecesi([0 * 32 + t for t in range(32)]))
print("banka derecesi, aynı kelime (yayın)      :", banka_derecesi([5] * 32))


# ================================================================ 3. Gecikme
print("\n=== 3. Gecikme merdiveni (tek iş parçacığı, clock64) ===")
sure_d = cp.zeros(1, cp.int64)
batak_i = cp.zeros(1, cp.int32)
batak_f = cp.zeros(1, cp.float32)

M32.get_function("fma_zinciri")((1,), (1,), (np.float32(0.999), np.float32(0.001), np.int32(100000),
                                             sure_d, batak_f))
M32.get_function("fma_zinciri")((1,), (1,), (np.float32(0.999), np.float32(0.001), np.int32(100000),
                                             sure_d, batak_f))
fma_dongu = int(sure_d.get()[0]) / 100000
print(f"yazmaç (bağımlı FMA): {fma_dongu:.2f} döngü/işlem")

n_pay = 4096
zincir = np.empty(n_pay, np.int32)
sira = rng.permutation(n_pay)
zincir[sira] = np.roll(sira, -1)                    # tek döngülü rastgele permütasyon
pay_adim = 100000
M32.get_function("kovala_paylasimli")((1,), (256,), (cp.asarray(zincir), np.int32(n_pay),
                                                     np.int32(pay_adim), sure_d, batak_i))
pay_dongu = int(sure_d.get()[0]) / pay_adim
print(f"paylaşımlı bellek: {pay_dongu:.1f} döngü/okuma")

SATIR_B = 128                                       # her düğüm ayrı 128 B satırda
boyutlar = [8 << 10, 16 << 10, 32 << 10, 64 << 10, 128 << 10, 256 << 10, 1 << 20, 4 << 20, 8 << 20,
            16 << 20, 32 << 20, 48 << 20, 64 << 20, 128 << 20, 256 << 20, 512 << 20]
gecikme = []
kovala = M32.get_function("kovala")
for W in boyutlar:
    dugum = W // SATIR_B
    sira = rng.permutation(dugum)
    zincir = np.zeros(W // 4, np.int32)
    zincir[sira * 32] = np.roll(sira, -1) * 32      # düğüm d -> sonraki düğüm (int indisi)
    z = cp.asarray(zincir)
    adim = 20000
    isinma = min(2 * dugum, 300000)
    olc = []
    for _ in range(TUR):                            # canlı yük yalnız gecikmeyi artırır: en küçüğü al
        kovala((1,), (1,), (z, np.int32(isinma), np.int32(adim), sure_d, batak_i))
        olc.append(int(sure_d.get()[0]) / adim)
    d = min(olc)
    gecikme.append(d)
    print(f"çalışma kümesi {W / 1024:9.0f} KiB: {d:7.1f} döngü = {d / saat_ghz:6.1f} ns")
    del z
cp.get_default_memory_pool().free_all_blocks()

fig, ax = plt.subplots(figsize=(7, 4))
ax.semilogx([w / 1024 for w in boyutlar], gecikme, "o-", label="küresel okuma (kovalama)")
ax.axhline(pay_dongu, ls="--", c="C2", label=f"paylaşımlı bellek ({pay_dongu:.0f} döngü)")
ax.axhline(fma_dongu, ls=":", c="C3", label=f"yazmaç / bağımlı FMA ({fma_dongu:.0f} döngü)")
ax.axvline(oz["l2CacheSize"] / 1024, c="gray", lw=0.8)
ax.text(oz["l2CacheSize"] / 1024 * 1.08, max(gecikme) * 0.5, "L2 = 48 MiB", color="gray")
ax.set_xlabel("çalışma kümesi (KiB, log)")
ax.set_ylabel("okuma başına döngü")
ax.set_title("RTX 5070 Ti: bağımlı okuma gecikmesi")
ax.legend(loc="upper left", fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0003_gecikme.png", dpi=120)
plt.close(fig)


# ================================================================ 4. Kopya bant genişliği
print("\n=== 4. Kopya bant genişliği (okuma + yazma baytı / süre) ===")
adimli = M32.get_function("adimli_kopya")
BLOK = 256
for mib in [8, 16, 32, 64, 256, 1024]:
    n = mib * 2**20 // 8                            # okunan + yazılan = mib MiB
    a = cp.ones(n, cp.float32)
    b = cp.empty(n, cp.float32)
    tekrar = 50 if mib <= 64 else 5

    def is_():
        for _ in range(tekrar):
            adimli((tavan_bol(n, BLOK),), (BLOK,), (a, b, np.int32(n), np.int32(1)))
    t = kararli_ms(is_) / tekrar
    gbs = 8 * n / (t * 1e-3) / 1e9
    print(f"toplam {mib:5d} MiB: {t * 1e3:8.1f} µs, {gbs:7.1f} GB/s, tepe oranı {gbs / B_TEPE:.3f}")
    del a, b
cp.get_default_memory_pool().free_all_blocks()


# ================================================================ 5. Adımlı okuma
print("\n=== 5. Adımlı okuma: cikti[i] = girdi[i * adim], n = 2^24 ===")
n = 1 << 24
adimlar = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
girdi = cp.asarray(rng.standard_normal(n * 32, dtype=np.float32))
cikti = cp.empty(n, cp.float32)
olculen, model = [], []
for s in adimlar:                                  # önce doğruluk
    adimli((tavan_bol(n, BLOK),), (BLOK,), (girdi, cikti, np.int32(n), np.int32(s)))
    assert bool(cp.all(cikti == girdi[::s][:n]))
turlar = {s: [] for s in adimlar}
for _ in range(TUR):                               # turlar iç içe: canlı yükün patlaması tek adımı bozmasın
    for s in adimlar:
        turlar[s].append(sure_ms(lambda: adimli((tavan_bol(n, BLOK),), (BLOK,),
                                                (girdi, cikti, np.int32(n), np.int32(s))), tekrar=10))
t1 = min(turlar[1])                                # adım 1: modelin taban hızı
for s in adimlar:
    t = min(turlar[s])
    etkin = 8 * n / (t * 1e-3) / 1e9               # yararlı bayt: 4 oku + 4 yaz
    tasinan = n * min(4 * s, 32) + 4 * n            # sektör modeli: okunan sektör baytı + yazılan
    m = 8 * n / (t1 * 1e-3 * tasinan / (8 * n)) / 1e9   # model: süre taşınan baytla orantılı, adım 1'e göre
    olculen.append(etkin)
    model.append(m)
    print(f"adım {s:2d}: {t * 1e3:7.1f} µs, etkin {etkin:6.1f} GB/s, model {m:6.1f} GB/s, oran {etkin / m:.2f}")
kaymali = M32.get_function("kaymali_kopya")
for kay in [0, 1, 8]:
    t = kararli_ms(lambda: kaymali((tavan_bol(n, BLOK),), (BLOK,), (girdi, cikti, np.int32(n), np.int32(kay))))
    print(f"kayma {kay}: {8 * n / (t * 1e-3) / 1e9:6.1f} GB/s")
del girdi, cikti
cp.get_default_memory_pool().free_all_blocks()

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(adimlar, olculen, "o-", label="ölçülen etkin GB/s")
ax.plot(adimlar, model, "s--", label="sektör modeli")
ax.set_xlabel("adım (eleman)")
ax.set_ylabel("etkin bant genişliği (GB/s)")
ax.set_title("Adımlı okuma: n = 2^24 float32")
ax.set_xticks(adimlar)
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0003_adimli.png", dpi=120)
plt.close(fig)


# ================================================================ 6. Transpoz
print("\n=== 6. Transpoz, n = 8192 (her matris 256 MiB) ===")
N = 8192
A = cp.asarray(rng.standard_normal((N, N), dtype=np.float32))
B = cp.empty_like(A)
beklenen = cp.ascontiguousarray(A.T)
izgara, blok = (N // 32, N // 32), (32, 8)
tablo = []
for ad, mod, fn in [("kopya (üst sınır)", M32, "kopya_karo"), ("saf", M32, "transpoz_saf"),
                    ("karo, dolgusuz", M32, "transpoz_karo"), ("karo, +1 dolgu", M32_DOLGU, "transpoz_karo")]:
    k = mod.get_function(fn)
    B.fill(0)
    k(izgara, blok, (A, B, np.int32(N)))
    dogru = bool(cp.array_equal(B, A if fn == "kopya_karo" else beklenen))
    t = kararli_ms(lambda: k(izgara, blok, (A, B, np.int32(N))))
    gbs = 2 * N * N * 4 / (t * 1e-3) / 1e9
    tablo.append((ad, t, gbs))
    print(f"{ad:18s}: {t:6.3f} ms, {gbs:6.1f} GB/s, tepe oranı {gbs / B_TEPE:.3f}, doğru: {dogru}")
del A, B, beklenen
cp.get_default_memory_pool().free_all_blocks()


# ================================================================ 7. Matris çarpımı
print("\n=== 7. Matris çarpımı ===")
n_k = 64                                            # sayaç için küçük boyut
Ak = cp.asarray(rng.standard_normal((n_k, n_k), dtype=np.float32))
Bk = cp.asarray(rng.standard_normal((n_k, n_k), dtype=np.float32))
Ck = cp.empty_like(Ak)
sayac = cp.zeros(1, cp.uint64)
for ad, mod, fn, T in [("saf", M32_SAY, "matmul_saf", 1), ("karo 16", M16_SAY, "matmul_karo", 16),
                       ("karo 32", M32_SAY, "matmul_karo", 32)]:
    sayac.fill(0)
    b = 16 if T == 1 else T
    mod.get_function(fn)((tavan_bol(n_k, b), tavan_bol(n_k, b)), (b, b), (Ak, Bk, Ck, np.int32(n_k), sayac))
    beklenen_say = 2 * n_k**3 // T
    print(f"{ad:8s}: sayılan küresel okuma {int(sayac.get()[0]):7d}, formül 2n^3/T = {beklenen_say:7d}")

N = 2048
A = cp.asarray(rng.standard_normal((N, N), dtype=np.float32))
Bm = cp.asarray(rng.standard_normal((N, N), dtype=np.float32))
C = cp.empty_like(A)
ref = cp.matmul(A, Bm)
bos = cp.zeros(1, cp.uint64)
print(f"n = {N}; GFLOP/s = 2n^3 / süre; istenen okuma = 2n^3/T * 4 B")
for ad, mod, fn, T in [("saf", M32, "matmul_saf", 1), ("karo 16", M16, "matmul_karo", 16),
                       ("karo 32", M32, "matmul_karo", 32)]:
    k = mod.get_function(fn)
    b = 16 if T == 1 else T
    arg = ((tavan_bol(N, b), tavan_bol(N, b)), (b, b), (A, Bm, C, np.int32(N), bos))
    k(*arg)
    hata = goreli(C, ref)
    t = kararli_ms(lambda: k(*arg))
    istek = 2 * N**3 / T * 4
    print(f"{ad:8s}: {t:7.3f} ms, {2 * N**3 / (t * 1e-3) / 1e9:8.1f} GFLOP/s, istenen okuma {istek / 2**30:6.2f} GiB"
          f" ({istek / (t * 1e-3) / 1e9:7.1f} GB/s), göreli hata {hata:.1e} < {ESIK_HATA}: {hata < ESIK_HATA}")
    bsm = driver.occupancyMaxActiveBlocksPerMultiprocessor(k.kernel.ptr, b * b, 0)
    print(f"          yazmaç/iş parçacığı {k.num_regs}, paylaşımlı {k.shared_size_bytes} B/blok,"
          f" SM başına blok {bsm}, doluluk {bsm * b * b}/{oz['maxThreadsPerMultiProcessor']}"
          f" = {bsm * b * b / oz['maxThreadsPerMultiProcessor']:.3f}")
t = kararli_ms(lambda: cp.matmul(A, Bm))
print(f"cupy.matmul: {t:7.3f} ms, {2 * N**3 / (t * 1e-3) / 1e9:8.1f} GFLOP/s")
del A, Bm, C, ref
cp.get_default_memory_pool().free_all_blocks()


# ================================================================ 8. Sabit bellek
print("\n=== 8. Sabit bellek ve salt okunur önbellek ===")
n = 1 << 24
m = n - 64
x = cp.asarray(rng.standard_normal(n, dtype=np.float32))
kat = rng.standard_normal(65).astype(np.float32)
kat_d = cp.asarray(kat)
y = cp.empty(m, cp.float32)
sabit_ptr = M32.get_global("k_sabit")              # __constant__ dizinin adresi
cp.ndarray((65,), cp.float32, sabit_ptr).set(kat)  # cudaMemcpyToSymbol karşılığı
ref = cp.zeros(m, cp.float32)
for j in range(65):
    ref += kat_d[j] * x[j:j + m]
izg = (tavan_bol(m, BLOK),)
for ad, fn, arg in [("sabit (__constant__)", "evrisim_sabit", (x, y, np.int32(m))),
                    ("küresel işaretçi", "evrisim_kuresel", (x, kat_d, y, np.int32(m))),
                    ("salt okunur (__ldg)", "evrisim_saltoku", (x, kat_d, y, np.int32(m)))]:
    k = M32.get_function(fn)
    y.fill(0)
    k(izg, (BLOK,), arg)
    hata = goreli(y, ref)
    t = kararli_ms(lambda: k(izg, (BLOK,), arg))
    print(f"evrişim, {ad:22s}: {t:6.3f} ms, göreli hata {hata:.1e} < {ESIK_HATA}: {hata < ESIK_HATA}")
yy = cp.empty(n, cp.float32)
for dagin in [0, 1]:
    ks = M32.get_function("sabit_okuma")
    kk = M32.get_function("kuresel_okuma")
    ts = kararli_ms(lambda: ks((tavan_bol(n, BLOK),), (BLOK,), (yy, np.int32(n), np.int32(dagin))))
    tk = kararli_ms(lambda: kk((tavan_bol(n, BLOK),), (BLOK,), (kat_d, yy, np.int32(n), np.int32(dagin))))
    print(f"tablo okuma, warp'ta {'32 farklı adres' if dagin else 'tek adres     '}: sabit {ts:6.3f} ms,"
          f" küresel {tk:6.3f} ms")
del x, y, yy, ref
cp.get_default_memory_pool().free_all_blocks()


# ================================================================ 9. ncu yerine
print("\n=== 9. Beklenen istek başına sektör (ncu: l1tex__t_sectors / l1tex__t_requests) ===")
print("ncu bu makinede:", shutil.which("ncu"))
satirlar = [
    ("adımlı kopya s=1, okuma", [4 * t for t in range(32)]),
    ("adımlı kopya s=32, okuma", [4 * 32 * t for t in range(32)]),
    ("transpoz saf, okuma", [4 * t for t in range(32)]),
    ("transpoz saf, yazma (n=8192)", [4 * 8192 * t for t in range(32)]),
    ("transpoz karo, yazma", [4 * t for t in range(32)]),
]
for ad, adres in satirlar:
    print(f"{ad:30s}: {sektor_sayisi(adres):2d} sektör/istek")
print("\nPNG:", "0003_gecikme.png", "0003_adimli.png")
