"""Ders 0004 — Akışlar, eşzamansız kopya ve CUDA Graphs.

Bölümler:
  1. Cihaz bilgisi: kopya motoru sayısı (asyncEngineCount), eşzamanlı çekirdek desteği
  2. Varsayılan akışın eşzamanlayıcı davranışı (CuPy, bekleme çekirdeği)
  3. Olay ile akışlar arası bağımlılık: bekleme yokken yarış, varken doğru sonuç
  4. Elle örnek: 4 parça, h = 2, k = 3, d = 2 ms için hat süresi formülü
  5. Parça parça kopya + hesap örtüşmesi: tek akış, 2, 3 ve 8 akış, derinlik önce ve genişlik önce sırası, sayfalı bellek
  6. PyTorch akış API'si: wait_stream ve record_stream
  7. Video hattı (4K kare): çift tampon ile ön işleme ve çıkarımın örtüşmesi
  8. Çekirdek başlatma yükü: 2000 küçük çekirdek, eager ve CUDA Graph
  9. Küçük CNN'i CUDA Graph ile yakala: batch 1, 8, 32 gecikme
 10. Sabit adres koşulu
 11. torch.compile ile CUDA Graphs (backend="cudagraphs", mode="reduce-overhead")
 12. Yakalama sırasında yasak işlem (.item()); en sonda, çünkü bağlamı bozar
GPU gerekir. Çalıştırma: araclar/gpu_calistir.py ile. Tohum sabit. Birkaç dakikadan kısa.
"""
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import torch                               # CUDA DLL'leri önce torch'tan gelsin
import torch.nn as nn
import torch.nn.functional as F
import cupy as cp

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
torch.manual_seed(0)                       # tohum sabit
cihaz = torch.device("cuda")


def ms_olc(fn, tekrar=5):
    """fn'i tekrar kez çalıştırır; her seferin süresini CUDA olaylarıyla (ms) ölçer, medyanı döndürür."""
    sureler = []
    for _ in range(tekrar):
        bas = torch.cuda.Event(enable_timing=True)
        bit = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        bas.record()
        fn()
        bit.record()
        torch.cuda.synchronize()
        sureler.append(bas.elapsed_time(bit))
    return statistics.median(sureler)


# ---------------------------------------------------------------- 1
print("=== 1. Cihaz bilgisi ===")
p = cp.cuda.runtime.getDeviceProperties(0)
print("GPU:", torch.cuda.get_device_name(0), "| hesap yeteneği", f"{p['major']}.{p['minor']}",
      "| SM:", p["multiProcessorCount"])
print("asyncEngineCount (kopya motoru):", p["asyncEngineCount"], "| concurrentKernels:", p["concurrentKernels"],
      "| L2:", p["l2CacheSize"] // 2**20, "MiB")
print("torch", torch.__version__, "| CuPy", cp.__version__)

# ---------------------------------------------------------------- 2
print("\n=== 2. Varsayılan akış eşzamanlar (CuPy, iki 20 ms'lik bekleme çekirdeği) ===")
kaynak = r"""
extern "C" __global__ void bekle(long long dongu, int* bayrak, int deger) {
    long long bas = clock64();                     // SM saat sayacı
    while (clock64() - bas < dongu) { }           // dongu kadar saat vuruşu bekle
    if (threadIdx.x == 0 && blockIdx.x == 0) bayrak[0] = deger;   // sonra bayrağa yaz
}
extern "C" __global__ void kopyala(const int* x, int* y) { y[0] = x[0]; }
extern "C" __global__ void bos() { }
"""
modul = cp.RawModule(code=kaynak)
k_bekle = modul.get_function("bekle")
k_kopyala = modul.get_function("kopyala")
k_bos = modul.get_function("bos")
bayrak = cp.zeros(1, dtype=cp.int32)
cop = cp.zeros(1, dtype=cp.int32)

# ayar: 1 ms kaç saat vuruşu? (10^7 vuruşluk çekirdeği ölç)
k_bekle((1,), (32,), (cp.int64(10_000_000), cop, cp.int32(0)))
cp.cuda.Device().synchronize()
t0 = time.perf_counter()
k_bekle((1,), (32,), (cp.int64(10_000_000), cop, cp.int32(0)))
cp.cuda.Device().synchronize()
vurus_ms = 10_000_000 / ((time.perf_counter() - t0) * 1e3)
D20 = cp.int64(int(20 * vurus_ms))                 # yaklaşık 20 ms
print(f"ölçülen saat: {vurus_ms / 1e3:.0f} MHz")


def iki_akis(bloklu, arada_varsayilan):
    sA = cp.cuda.Stream(non_blocking=not bloklu)
    sB = cp.cuda.Stream(non_blocking=not bloklu)
    cp.cuda.Device().synchronize()
    t = time.perf_counter()
    k_bekle((1,), (32,), (D20, cop, cp.int32(0)), stream=sA)
    if arada_varsayilan:
        k_bos((1,), (1,), (), stream=cp.cuda.Stream.null)   # eski (legacy) varsayılan akış
    k_bekle((1,), (32,), (D20, cop, cp.int32(0)), stream=sB)
    cp.cuda.Device().synchronize()
    return (time.perf_counter() - t) * 1e3


iki_akis(True, False)                               # ısınma
for bloklu, arada in [(True, False), (True, True), (False, True)]:
    ad = "bloklu " if bloklu else "bloksuz"
    print(f"akışlar {ad} | arada varsayılan akışta boş çekirdek: {str(arada):5s} -> "
          f"{iki_akis(bloklu, arada):5.1f} ms")
# torch.cuda.Stream() bloklu mu? Aynı deneyi PyTorch akışlarıyla yap (CuPy ExternalStream ile sar)
tA, tB = torch.cuda.Stream(), torch.cuda.Stream()
sA, sB = cp.cuda.ExternalStream(tA.cuda_stream), cp.cuda.ExternalStream(tB.cuda_stream)
cp.cuda.Device().synchronize()
t = time.perf_counter()
k_bekle((1,), (32,), (D20, cop, cp.int32(0)), stream=sA)
k_bos((1,), (1,), (), stream=cp.cuda.Stream.null)
k_bekle((1,), (32,), (D20, cop, cp.int32(0)), stream=sB)
cp.cuda.Device().synchronize()
print(f"torch.cuda.Stream ikilisi | arada varsayılan akışta boş çekirdek: True  -> "
      f"{(time.perf_counter() - t) * 1e3:5.1f} ms")

# ---------------------------------------------------------------- 3
print("\n=== 3. Olay ile bağımlılık (cudaStreamWaitEvent) ===")
for bekle_olay in [False, True]:
    sA = cp.cuda.Stream(non_blocking=True)
    sB = cp.cuda.Stream(non_blocking=True)
    x = cp.zeros(1, dtype=cp.int32)
    y = cp.full(1, -1, dtype=cp.int32)
    cp.cuda.Device().synchronize()
    k_bekle((1,), (32,), (D20, x, cp.int32(42)), stream=sA)   # üretici: 20 ms sonra x = 42
    olay = cp.cuda.Event()
    olay.record(sA)
    if bekle_olay:
        sB.wait_event(olay)                                    # tüketici akışı olayı bekler
    k_kopyala((1,), (1,), (x, y), stream=sB)                   # tüketici: y = x
    cp.cuda.Device().synchronize()
    print(f"wait_event: {str(bekle_olay):5s} -> y = {int(y[0]):2d} (beklenen 42)")

# ---------------------------------------------------------------- 4
print("\n=== 4. Elle örnek: hat süresi formülü ===")


def hat_suresi(h, k, d, n):
    """2 kopya motoru (H2D ve D2H ayrı): n parça, parça başına h, k, d ms. Kesin formül."""
    return h + k + d + (n - 1) * max(h, k, d)


def alt_sinir_1motor(h, k, d, n):
    """1 kopya motoru: H2D ve D2H aynı motoru paylaşır. Kaynak yükünden alt sınır."""
    return max(n * (h + d), h + n * k + d)


def greedy_1motor(h, k, d, n):
    """1 motor için açgözlü çizelge: motor boşalınca hazır olan en eski kopyayı yapar (önce H2D)."""
    motor = sm = 0.0
    h_bit, k_bit = [None] * n, [None] * n
    yapilan_h = yapilan_d = 0
    while yapilan_d < n:
        # hesap: H2D'si bitmiş, sırası gelen parçaları SM'e ver
        for i in range(n):
            if h_bit[i] is not None and k_bit[i] is None and (i == 0 or k_bit[i - 1] is not None):
                sm = max(sm, h_bit[i]) + k
                k_bit[i] = sm
        hazir_d = yapilan_d < yapilan_h and k_bit[yapilan_d] is not None and k_bit[yapilan_d] <= motor
        if yapilan_h < n and not hazir_d:
            motor += h
            h_bit[yapilan_h] = motor
            yapilan_h += 1
        else:
            motor = max(motor, k_bit[yapilan_d]) + d
            yapilan_d += 1
    return motor


def genislik_1motor(h, k, d, n):
    """1 motor, kopyalar verildiği sırayla (FIFO): önce H1..Hn, sonra D1..Dn. Ders, Bölüm 6."""
    return max(n * (h + d), h + n * k + d, h + k + n * d, n * h + k + d)


h, k, d, n = 2.0, 3.0, 2.0, 4
print("seri (tek akış):", n * (h + k + d), "ms")
print("hat, 2 kopya motoru (formül):", hat_suresi(h, k, d, n), "ms")
print("hat, 1 kopya motoru: alt sınır", alt_sinir_1motor(h, k, d, n), "ms | açgözlü çizelge",
      greedy_1motor(h, k, d, n), "ms | genişlik önce", genislik_1motor(h, k, d, n), "ms")

# ---------------------------------------------------------------- 5
print("\n=== 5. Kopya + hesap örtüşmesi (64 Mi float32 = 256 MiB) ===")
N, PARCA, TUR = 64 * 2**20, 8, 24          # TUR: hesap çekirdeğinde sin_ tekrarı
xh_sabit = torch.randn(N).pin_memory()     # sayfa kilitli (pinned) kaynak
yh_sabit = torch.empty(N).pin_memory()
xh_sayfali = xh_sabit.clone()              # sayfalı (pageable) kopya
yh_sayfali = torch.empty(N)
xg = torch.empty(N, device=cihaz)
yg = torch.empty(N, device=cihaz)


def hesap(a, b):
    """b = sin^TUR(a): bellek sınırlı, yerinde çalışan TUR çekirdek."""
    torch.sin(a, out=b)
    for _ in range(TUR - 1):
        b.sin_()


M = N // PARCA                              # parça boyu: 8 Mi eleman = 32 MiB
tH = ms_olc(lambda: xg.copy_(xh_sabit, non_blocking=True))
tK = ms_olc(lambda: hesap(xg, yg))
tD = ms_olc(lambda: yh_sabit.copy_(yg, non_blocking=True))
print(f"tüm dizi : H2D {tH:.2f} ms ({4 * N / tH / 1e6:.1f} GB/s) | hesap {tK:.2f} ms | "
      f"D2H {tD:.2f} ms ({4 * N / tD / 1e6:.1f} GB/s)")
# tek parçanın süreleri (h, k, d): 32 MiB'lik parça L2'ye sığar, hesap parçada daha hızlıdır
h = ms_olc(lambda: xg[:M].copy_(xh_sabit[:M], non_blocking=True))
k = ms_olc(lambda: hesap(xg[:M], yg[:M]))
d = ms_olc(lambda: yh_sabit[:M].copy_(yg[:M], non_blocking=True))
print(f"tek parça: h = {h:.3f} ms | k = {k:.3f} ms | d = {d:.3f} ms  (8k = {8 * k:.2f} ms < hesap {tK:.2f} ms)")

zaman = {}                                  # Şekil için olay zamanları


def hat(xh, yh, duzen, sira="derinlik", kaydet=None):
    """PARCA parçalık kopya-hesap-kopya hattı.
    duzen="tek"  : her şey tek akışta (seri).
    duzen="iki"  : iki akış: kopya akışı (H2D ve D2H), hesap akışı; olaylarla bağlı.
    duzen="parca": her parça kendi akışında (8 akış).
    duzen="asama": üç akış: H2D akışı, hesap akışı, D2H akışı; olaylarla bağlı.
    sira="derinlik": parça parça verilir (H1 K1 D1 H2 ...).
    sira="genislik": aşama aşama verilir (H1..H8, K1..K8, D1..D8)."""
    if duzen == "tek":
        tek = torch.cuda.Stream()
        akis = lambda i, j: tek                                      # noqa: E731
    elif duzen == "iki":
        akislar = [torch.cuda.Stream() for _ in range(2)]
        akis = lambda i, j: akislar[j % 2]                           # noqa: E731  (H2D, D2H -> 0; hesap -> 1)
    elif duzen == "parca":
        akislar = [torch.cuda.Stream() for _ in range(PARCA)]
        akis = lambda i, j: akislar[i]                               # noqa: E731
    else:
        akislar = [torch.cuda.Stream() for _ in range(3)]
        akis = lambda i, j: akislar[j]                               # noqa: E731
    ana = torch.cuda.current_stream()
    bas = torch.cuda.Event(enable_timing=True)
    bit = torch.cuda.Event(enable_timing=True)
    # e[i] = [H başı, H sonu, K başı, K sonu, D başı, D sonu]
    e = [[torch.cuda.Event(enable_timing=True) for _ in range(6)] for _ in range(PARCA)]
    sl = [slice(i * M, (i + 1) * M) for i in range(PARCA)]
    kullanilan = set()
    torch.cuda.synchronize()
    bas.record()

    def asama(i, j):                        # parça i'nin aşama j'sini verir
        s = akis(i, j)
        if s not in kullanilan:
            s.wait_stream(ana)              # akış başlangıç olayından sonra başlasın
            kullanilan.add(s)
        with torch.cuda.stream(s):
            if j > 0:
                s.wait_event(e[i][2 * j - 1])  # önceki aşamanın bitiş olayını bekle (aynı akışta etkisiz)
            e[i][2 * j].record()
            if j == 0:
                xg[sl[i]].copy_(xh[sl[i]], non_blocking=True)    # H2D
            elif j == 1:
                hesap(xg[sl[i]], yg[sl[i]])                      # hesap
            else:
                yh[sl[i]].copy_(yg[sl[i]], non_blocking=True)    # D2H
            e[i][2 * j + 1].record()

    sirali = ([(i, j) for i in range(PARCA) for j in range(3)] if sira == "derinlik"
              else [(i, j) for j in range(3) for i in range(PARCA)])
    for i, j in sirali:
        asama(i, j)
    for s in kullanilan:
        ana.wait_stream(s)                  # ana akış hepsini beklesin
    bit.record()
    torch.cuda.synchronize()
    if kaydet is not None:
        zaman[kaydet] = (duzen, [[bas.elapsed_time(x) for x in e[i]] for i in range(PARCA)])
    return bas.elapsed_time(bit)


def medyan(fn, tekrar=7):
    fn()                                    # ısınma
    return statistics.median(fn() for _ in range(tekrar))


deneyler = [("1 akış (seri)", xh_sabit, yh_sabit, "tek", "derinlik"),
            ("2 akış, derinlik önce", xh_sabit, yh_sabit, "iki", "derinlik"),
            ("2 akış, genişlik önce", xh_sabit, yh_sabit, "iki", "genislik"),
            ("8 akış, derinlik önce", xh_sabit, yh_sabit, "parca", "derinlik"),
            ("8 akış, genişlik önce", xh_sabit, yh_sabit, "parca", "genislik"),
            ("3 akış, derinlik önce", xh_sabit, yh_sabit, "asama", "derinlik"),
            ("3 akış, genişlik önce", xh_sabit, yh_sabit, "asama", "genislik"),
            ("3 akış, genişlik, sayfalı", xh_sayfali, yh_sayfali, "asama", "genislik")]
sonuc = {}
for ad, xh, yh, duzen, sira in deneyler:
    sonuc[ad] = medyan(lambda: hat(xh, yh, duzen, sira))
    print(f"{ad:26s}: {sonuc[ad]:6.2f} ms")
sekil_ad = ["1 akış (seri)", "3 akış, derinlik önce", "3 akış, genişlik önce"]
for ad, xh, yh, duzen, sira in [dn for dn in deneyler if dn[0] in sekil_ad]:
    hat(xh, yh, duzen, sira)                # ısınma
    hat(xh, yh, duzen, sira, kaydet=ad)
dogru = torch.sin(xh_sabit[:4096].to(cihaz))
for _ in range(TUR - 1):
    dogru = dogru.sin()
print("sonuç doğru mu (ilk 4096 eleman, en büyük fark):",
      f"{(yh_sabit[:4096] - dogru.cpu()).abs().max().item():.1e}")
print(f"model (h, k, d ölçülen; bu GPU'da motor = {p['asyncEngineCount']}): seri 8(h+k+d) = {PARCA * (h + k + d):.2f} ms | "
      f"1 motor alt sınır {alt_sinir_1motor(h, k, d, PARCA):.2f} ms | 2 motor formülü {hat_suresi(h, k, d, PARCA):.2f} ms")
print(f"1 motor, genişlik önce formülü: {genislik_1motor(h, k, d, PARCA):.2f} ms | "
      f"1 motor, derinlik önce (FIFO): n(h+k+d) = {PARCA * (h + k + d):.2f} ms")
print(f"hızlanma seri / 3 akış genişlik önce: {sonuc['1 akış (seri)'] / sonuc['3 akış, genişlik önce']:.2f} | "
      f"seri / 2 akış genişlik önce: {sonuc['1 akış (seri)'] / sonuc['2 akış, genişlik önce']:.2f}")
formul_B = genislik_1motor(h, k, d, PARCA)
print(f"ölçülen / Önerme B formülü: 2 akış {sonuc['2 akış, genişlik önce'] / formul_B:.2f} | "
      f"3 akış {sonuc['3 akış, genişlik önce'] / formul_B:.2f}")
# eşik: aynı akışlarda yalnız verme sırası değişir (Önerme A ve B); oran > 1.1 olmalı
for n_akis in [2, 3]:
    oran = sonuc[f"{n_akis} akış, derinlik önce"] / sonuc[f"{n_akis} akış, genişlik önce"]
    print(f"{n_akis} akış, derinlik önce / genişlik önce: {oran:.2f}  (eşik > 1.1: {'GEÇTİ' if oran > 1.1 else 'KALDI'})")

# zaman çizelgesi şekli: her satır bir donanım işi (H2D, hesap, D2H)
fig, eksenler = plt.subplots(3, 1, figsize=(9, 5.6), sharex=True)
renk = ["#4C72B0", "#DD8452", "#55A868"]
asama_ad = ["H2D", "hesap", "D2H"]
for ax, (ad, (duzen, olay)) in zip(eksenler, zaman.items()):
    for i, t in enumerate(olay):
        for j in range(3):
            satir = 0 if duzen == "tek" else j
            ax.barh(satir, t[2 * j + 1] - t[2 * j], left=t[2 * j], color=renk[j], edgecolor="white",
                    height=0.8, label=asama_ad[j] if i == 0 else None)
            if duzen != "tek" and t[2 * j + 1] - t[2 * j] > 0.45:
                ax.text((t[2 * j] + t[2 * j + 1]) / 2, satir, str(i + 1), ha="center", va="center", fontsize=7)
    ax.set_yticks([0] if duzen == "tek" else [0, 1, 2])
    ax.set_yticklabels(["akış"] if duzen == "tek" else ["H2D akışı", "hesap akışı", "D2H akışı"], fontsize=8)
    ax.set_title(f"{ad}: toplam {max(t[5] for t in olay):.1f} ms", fontsize=10)
    ax.invert_yaxis()
tutamak, etiket = eksenler[0].get_legend_handles_labels()
fig.legend(tutamak, etiket, loc="upper center", fontsize=8, ncol=3, frameon=False)   # gösterge eksen dışında
eksenler[-1].set_xlabel("zaman (ms, başlangıç olayından); çubuk = olaylar arası süre (bekleme dahil)")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(CIKTI / "0004_zaman_cizelgesi.png", dpi=120)
plt.close(fig)
del xh_sabit, yh_sabit, xh_sayfali, yh_sayfali, xg, yg
torch.cuda.empty_cache()

# ---------------------------------------------------------------- 6
print("\n=== 6. PyTorch: wait_stream ve record_stream ===")
yan = torch.cuda.Stream()
A = torch.empty(4096, 4096, device=cihaz).normal_(generator=torch.Generator(cihaz).manual_seed(0))
beklenen = A.sum().item()
yan.wait_stream(torch.cuda.current_stream())   # A'nın üretimi bitmeden yan akış başlamasın
with torch.cuda.stream(yan):
    toplam = A.sum()
A.record_stream(yan)                           # A serbest kalınca bellek, yan akışın işi bitene dek tutulur
del A
torch.cuda.current_stream().wait_stream(yan)
print(f"yan akıştaki toplam: {toplam.item():.4f} | varsayılan akıştaki: {beklenen:.4f}")

# ---------------------------------------------------------------- 7
print("\n=== 7. Video hattı: çift tampon (16 kare, 2160x3840x3 uint8, model girişi 384x640) ===")


def kucuk_cnn(kanallar=(32, 32, 64, 64, 128, 128)):
    katman, c = [], 3
    for cikis in kanallar:
        katman += [nn.Conv2d(c, cikis, 3, stride=2 if cikis != c else 1, padding=1, bias=False),
                   nn.BatchNorm2d(cikis), nn.ReLU(inplace=True)]
        c = cikis
    katman += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 10)]
    return nn.Sequential(*katman).to(cihaz).eval()


model = kucuk_cnn((64, 64, 128, 128, 256, 256))       # video hattı için daha geniş CNN
KARE, YUK, GEN = 16, 2160, 3840                       # 4K kare: 24,9 MB
kareler = [torch.randint(0, 256, (YUK, GEN, 3), dtype=torch.uint8).pin_memory() for _ in range(KARE)]
cpu_ms = {}                                           # CPU'nun işleri verme süresi
ort = torch.tensor([0.485, 0.456, 0.406], device=cihaz).view(1, 3, 1, 1)
ss = torch.tensor([0.229, 0.224, 0.225], device=cihaz).view(1, 3, 1, 1)


def on_isle(ham_gpu):
    x = ham_gpu.permute(2, 0, 1).unsqueeze(0).float().div_(255)            # HWC uint8 -> NCHW float
    x = F.interpolate(x, size=(384, 640), mode="bilinear", align_corners=False)
    return (x - ort) / ss


@torch.no_grad()
def seri_hat():
    t = time.perf_counter()
    cikislar = []
    for kare in kareler:                                  # her şey varsayılan akışta, sırayla
        ham = kare.to(cihaz, non_blocking=True)
        cikislar.append(model(on_isle(ham)))
    cpu_ms["seri"] = (time.perf_counter() - t) * 1e3
    torch.cuda.synchronize()
    return torch.cat(cikislar)


@torch.no_grad()
def cift_tampon():
    t = time.perf_counter()
    on_akis, cik_akis = torch.cuda.Stream(), torch.cuda.Stream()
    ham = [torch.empty(YUK, GEN, 3, dtype=torch.uint8, device=cihaz) for _ in range(2)]
    hazir = [torch.empty(1, 3, 384, 640, device=cihaz) for _ in range(2)]
    ev_hazir = [torch.cuda.Event() for _ in range(2)]     # tampon j dolu
    ev_bos = [torch.cuda.Event() for _ in range(2)]       # tampon j tüketildi
    for e in ev_bos:
        e.record(cik_akis)
    on_akis.wait_stream(torch.cuda.current_stream())
    cik_akis.wait_stream(torch.cuda.current_stream())
    cikislar = []
    for i, kare in enumerate(kareler):
        j = i % 2
        with torch.cuda.stream(on_akis):
            on_akis.wait_event(ev_bos[j])                 # tampon j boşalmadan üzerine yazma
            ham[j].copy_(kare, non_blocking=True)
            hazir[j].copy_(on_isle(ham[j]))
            ev_hazir[j].record(on_akis)
        with torch.cuda.stream(cik_akis):
            cik_akis.wait_event(ev_hazir[j])              # tampon j dolmadan okuma
            cikislar.append(model(hazir[j]))
            ev_bos[j].record(cik_akis)
    torch.cuda.current_stream().wait_stream(cik_akis)
    cpu_ms["cift"] = (time.perf_counter() - t) * 1e3
    torch.cuda.synchronize()
    return torch.cat(cikislar)


a, b = seri_hat(), cift_tampon()                         # ısınma + doğruluk
print(f"iki hattın çıktısı arasındaki en büyük fark: {(a - b).abs().max().item():.1e}")
t_seri = statistics.median(ms_olc(seri_hat, 1) for _ in range(5))
t_cift = statistics.median(ms_olc(cift_tampon, 1) for _ in range(5))
ham0 = kareler[0].to(cihaz)
with torch.no_grad():
    hazir0 = on_isle(ham0)
    c_ = ms_olc(lambda: ham0.copy_(kareler[0], non_blocking=True), 9)
    p_ = ms_olc(lambda: on_isle(ham0), 9)
    m_ = ms_olc(lambda: model(hazir0), 9)
print(f"kare başına GPU süresi: kopya c = {c_:.3f} ms | ön işleme p = {p_:.3f} ms | model m = {m_:.3f} ms")
print(f"formül: seri N(c+p+m) = {KARE * (c_ + p_ + m_):.1f} ms | hat (c+p)+m+(N-1)max(c+p, m) = "
      f"{c_ + p_ + m_ + (KARE - 1) * max(c_ + p_, m_):.1f} ms | yalnız kopya gizlenirse N(p+m)+c = {KARE * (p_ + m_) + c_:.1f} ms")
print(f"seri: {t_seri:.1f} ms ({KARE / t_seri * 1e3:.0f} kare/s) | çift tampon: {t_cift:.1f} ms "
      f"({KARE / t_cift * 1e3:.0f} kare/s) | hızlanma {t_seri / t_cift:.2f}")
print(f"CPU'nun işleri verme süresi: seri {cpu_ms['seri']:.1f} ms | çift tampon {cpu_ms['cift']:.1f} ms")
del kareler, ham0, hazir0
torch.cuda.empty_cache()

# ---------------------------------------------------------------- 8
print("\n=== 8. Başlatma yükü: 2000 küçük çekirdek (x.add_(1), tek eleman) ===")
x = torch.zeros(1, device=cihaz)
ADET = 2000
for _ in range(100):
    x.add_(1)
torch.cuda.synchronize()
x.zero_()
bas, bit = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
torch.cuda.synchronize()
t0 = time.perf_counter()
bas.record()
for _ in range(ADET):
    x.add_(1)
t_cpu = (time.perf_counter() - t0) * 1e3
bit.record()
torch.cuda.synchronize()
t_gpu = bas.elapsed_time(bit)
print(f"eager: CPU'nun 2000 çağrıyı vermesi {t_cpu:.2f} ms ({t_cpu / ADET * 1e3:.2f} us/çekirdek) | "
      f"GPU süresi {t_gpu:.2f} ms ({t_gpu / ADET * 1e3:.2f} us/çekirdek) | x = {x.item():.0f}")

g = torch.cuda.CUDAGraph()
yan = torch.cuda.Stream()
yan.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(yan):                 # ısınma yan akışta (PyTorch belgesi)
    for _ in range(3):
        x.add_(1)
torch.cuda.current_stream().wait_stream(yan)
with torch.cuda.graph(g):                    # yakalama: çekirdekler çalışmaz, kaydedilir
    for _ in range(ADET):
        x.add_(1)
torch.cuda.synchronize()
x.zero_()
g.replay()                                   # ısınma
torch.cuda.synchronize()
x.zero_()
torch.cuda.synchronize()
t0 = time.perf_counter()
bas.record()
g.replay()
t_cpu_g = (time.perf_counter() - t0) * 1e3
bit.record()
torch.cuda.synchronize()
t_gpu_g = bas.elapsed_time(bit)
print(f"graf : CPU'nun replay çağrısı {t_cpu_g:.3f} ms | GPU süresi {t_gpu_g:.2f} ms "
      f"({t_gpu_g / ADET * 1e3:.2f} us/çekirdek) | x = {x.item():.0f}")
print(f"hızlanma (GPU süresi, eager / graf): {t_gpu / t_gpu_g:.1f}")
del g

# ---------------------------------------------------------------- 9
print("\n=== 9. Küçük CNN, 224x224, eager ve CUDA Graph gecikmesi (200 ölçüm medyanı) ===")


def gecikme(fn, tekrar=200):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    s = []
    for _ in range(tekrar):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()             # istek başına gecikme: sonuç hazır olana kadar
        s.append((time.perf_counter() - t) * 1e3)
    return statistics.median(s)


def graf_yakala(model, statik_giris):
    yan = torch.cuda.Stream()
    yan.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(yan), torch.no_grad():
        for _ in range(3):
            model(statik_giris)
    torch.cuda.current_stream().wait_stream(yan)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        statik_cikis = model(statik_giris)
    return g, statik_cikis


torch.backends.cudnn.benchmark = False
model = kucuk_cnn()                          # küçük CNN (32-128 kanal)
tablo = {}
for B in [1, 8, 32]:
    girdi = torch.randn(B, 3, 224, 224, device=cihaz)
    statik_giris = girdi.clone()
    g, statik_cikis = graf_yakala(model, statik_giris)
    with torch.no_grad():
        beklenen = model(girdi)
    yeni = torch.randn(B, 3, 224, 224, device=cihaz)
    statik_giris.copy_(yeni)                 # yeni veri sabit adrese kopyalanır
    g.replay()
    with torch.no_grad():
        fark = (statik_cikis - model(yeni)).abs().max().item()

    def eager():
        with torch.no_grad():
            model(girdi)

    def graf():
        statik_giris.copy_(girdi)
        g.replay()

    te, tg = gecikme(eager), gecikme(graf)
    tablo[B] = (te, tg)
    print(f"B={B:2d}: eager {te:.3f} ms | graf {tg:.3f} ms | hızlanma {te / tg:.2f} | "
          f"graf-eager çıktı farkı {fark:.1e}")
    del g, statik_cikis, statik_giris
print(f"batch 1 hızlanması: {tablo[1][0] / tablo[1][1]:.2f}  (eşik > 1.5: "
      f"{'GEÇTİ' if tablo[1][0] / tablo[1][1] > 1.5 else 'KALDI'})")

fig, ax = plt.subplots(figsize=(6.5, 3.4))
xs = range(len(tablo))
ax.bar([i - 0.2 for i in xs], [v[0] for v in tablo.values()], 0.4, label="eager", color="#4C72B0")
ax.bar([i + 0.2 for i in xs], [v[1] for v in tablo.values()], 0.4, label="CUDA Graph", color="#DD8452")
for i, (te, tg) in enumerate(tablo.values()):
    ax.text(i + 0.2, tg, f"{te / tg:.2f}x", ha="center", va="bottom", fontsize=9)
ax.set_xticks(list(xs))
ax.set_xticklabels([f"batch {B}" for B in tablo])
ax.set_ylabel("gecikme (ms, medyan)")
ax.set_title("Küçük CNN, 224x224, RTX 5070 Ti", fontsize=10)
ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0004_cuda_graph_gecikme.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------- 10
print("\n=== 10. Sabit adres koşulu ===")
statik_giris = torch.randn(1, 3, 224, 224, device=cihaz)
g, statik_cikis = graf_yakala(model, statik_giris)
yeni = torch.randn(1, 3, 224, 224, device=cihaz)
with torch.no_grad():
    hedef = model(yeni)
statik_giris = yeni                          # YANLIŞ: ad yeni tensöre bağlanır, grafın adresi değişmez
g.replay()
print("ad yeniden bağlanınca doğru mu:", torch.allclose(statik_cikis, hedef, atol=1e-5))
g2_giris = torch.randn(1, 3, 224, 224, device=cihaz)
g2, g2_cikis = graf_yakala(model, g2_giris)
g2_giris.copy_(yeni)                         # DOĞRU: veri sabit adrese kopyalanır
g2.replay()
print("copy_ ile doğru mu:              ", torch.allclose(g2_cikis, hedef, atol=1e-5))
del g, g2

# ---------------------------------------------------------------- 11
print("\n=== 11. torch.compile ve CUDA Graphs ===")
girdi = torch.randn(1, 3, 224, 224, device=cihaz)
try:
    derli = torch.compile(model, backend="cudagraphs")
    with torch.no_grad():
        t = time.perf_counter()
        derli(girdi)
        torch.cuda.synchronize()
        print(f"backend='cudagraphs' ilk çağrı {(time.perf_counter() - t) * 1e3:.0f} ms")

        def derlenmis():
            derli(girdi)
        print(f"backend='cudagraphs' batch 1 gecikme {gecikme(derlenmis):.3f} ms "
              f"(eager {tablo[1][0]:.3f}, elle graf {tablo[1][1]:.3f})")
except Exception as e:                       # noqa: BLE001 — iletiyi göstermek için
    print("backend='cudagraphs' hata:", type(e).__name__, str(e).splitlines()[0][:90])
try:
    torch._dynamo.reset()
    derli = torch.compile(model, mode="reduce-overhead")
    with torch.no_grad():
        derli(girdi)
    print("mode='reduce-overhead' çalıştı")
except Exception as e:                       # noqa: BLE001
    print("mode='reduce-overhead' hata:", type(e).__name__)
print("\nPNG:", "0004_zaman_cizelgesi.png", "0004_cuda_graph_gecikme.png")
print("tepe GPU belleği:", f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

# ---------------------------------------------------------------- 12
# En sona konur: yakalamadaki hata CUDA bağlamını bozar, sonraki CUDA çağrıları da hata verir.
print("\n=== 12. Yakalama sırasında yasak işlem (.item()) ===")
g3 = torch.cuda.CUDAGraph()
z = torch.ones(1, device=cihaz)
try:
    with torch.cuda.graph(g3):
        z.add_(1)
        if z.item() > 0:                     # CPU-GPU eşzamanlaması: yakalamada yasak
            z.mul_(2)
except Exception as e:                       # noqa: BLE001
    print("yakalamada .item():", type(e).__name__, "-", str(e).splitlines()[0][:90])
try:
    print("sonraki CUDA çağrısı:", torch.ones(2, device=cihaz).sum().item())
except Exception as e:                       # noqa: BLE001
    print("sonraki CUDA çağrısı da hata verdi:", type(e).__name__, "-", str(e).splitlines()[0][:70])
