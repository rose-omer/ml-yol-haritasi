"""Ders 0001 — GPU mimarisi ve roofline modeli.

Bölümler:
  1. Veri sayfası: tepe FLOP/s, bant genişliği, kırılma noktaları
  2. Bu makinedeki GPU: nvidia-smi ve torch.cuda.get_device_properties
  3. Doluluk (occupancy): elle hesap ve sürücünün occupancy API'si
  4. Aritmetik yoğunluk: matris çarpımı, toplama, evrişim, softmax
  5. Ölçüm: eleman bazlı toplama ve matris çarpımı (FP32, FP16), roofline denetimi
  6. Boyut 8'in katı mı: FP16 matris çarpımında 4096 ile komşuları
  7. Şekiller: roofline ve toplamanın bant genişliği eğrisi

Çalıştırma (GPU kuralı):
  py -3.12 araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0001_roofline.py
"""
import os
import subprocess
import sys

# CuPy, NVRTC için CUDA başlık dosyalarını arar. Araç seti yok; pip paketi
# nvidia/cu13 başlıkları getirir. CUDA_PATH oraya yönlendirilir.
os.environ.setdefault(
    "CUDA_PATH", os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "cu13"))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(0)
np.random.seed(0)
CIKTI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cikti")
os.makedirs(CIKTI, exist_ok=True)

# ---------------------------------------------------------------- 1
# NVIDIA RTX Blackwell GPU Architecture, Tablo 5 (RTX 5070 Ti sütunu).
# "Peak rates are based on GPU Boost Clock." Seyrek değil (dense) değerler.
VS = {
    "sm": 70,
    "cuda_cekirdek_sm": 128,
    "tensor_cekirdek_sm": 4,
    "boost_mhz": 2452,
    "bellek_gbps_pin": 28,          # Memory Clock (Data Rate), Gbps
    "bellek_bit": 256,              # Memory Interface
    "fp32": 43.9e12,                # Peak FP32 TFLOPS (non-Tensor)
    "fp16_tc_fp32acc": 87.9e12,     # Peak FP16 Tensor, FP32 accumulate
    "fp16_tc_fp16acc": 175.8e12,    # Peak FP16 Tensor, FP16 accumulate
    "bf16_tc_fp32acc": 87.9e12,
    "tf32_tc": 43.9e12,
    "fp8_tc_fp32acc": 175.8e12,
    "int8_tc": 351.5e12,            # TOPS
    "bant": 896e9,                  # Memory Bandwidth, GB/sec
}


def bolum1():
    print("=== 1. Veri sayfası ===")
    cekirdek = VS["sm"] * VS["cuda_cekirdek_sm"]
    p32 = cekirdek * 2 * VS["boost_mhz"] * 1e6           # FMA = 2 FLOP
    b = VS["bellek_gbps_pin"] * 1e9 * VS["bellek_bit"] / 8
    print(f"CUDA çekirdeği          : {VS['sm']} x {VS['cuda_cekirdek_sm']} = {cekirdek}")
    print(f"FP32 tepe (hesap)       : {cekirdek} x 2 x {VS['boost_mhz']} MHz = {p32/1e12:.3f} TFLOP/s"
          f"  (veri sayfası {VS['fp32']/1e12:.1f})")
    print(f"Bant genişliği (hesap)  : {VS['bellek_gbps_pin']} Gbps x {VS['bellek_bit']} bit / 8"
          f" = {b/1e9:.1f} GB/s  (veri sayfası {VS['bant']/1e9:.0f})")
    for ad in ("fp32", "tf32_tc", "fp16_tc_fp32acc", "fp16_tc_fp16acc", "int8_tc"):
        print(f"kırılma noktası {ad:16s}: {VS[ad]/1e12:6.1f} T / {VS['bant']/1e9:.0f} G"
              f" = {VS[ad]/VS['bant']:7.2f} FLOP/bayt")
    # Tensör çekirdeği başına saat başına FP16 FMA (FP32 biriktirme)
    fma = VS["fp16_tc_fp32acc"] / 2 / (VS["sm"] * VS["tensor_cekirdek_sm"] * VS["boost_mhz"] * 1e6)
    print(f"tensör çekirdeği başına saat başına FP16 FMA (FP32 birikim): {fma:.1f}")
    print()


# ---------------------------------------------------------------- 2
def bolum2():
    print("=== 2. Bu makinedeki GPU ===")
    alanlar = ("name,driver_version,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,"
               "power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used,memory.total")
    r = subprocess.run(["nvidia-smi", f"--query-gpu={alanlar}", "--format=csv"],
                       capture_output=True, text=True)
    print(r.stdout.strip())
    p = torch.cuda.get_device_properties(0)
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}")
    print(f"ad={p.name}  hesap yeteneği={p.major}.{p.minor}  SM={p.multi_processor_count}")
    print(f"warp boyu={p.warp_size}  SM başına en çok iş parçacığı={p.max_threads_per_multi_processor}"
          f"  -> en çok warp={p.max_threads_per_multi_processor // p.warp_size}")
    print(f"SM başına yazmaç={p.regs_per_multiprocessor}  "
          f"SM başına paylaşımlı bellek={p.shared_memory_per_multiprocessor // 1024} KB  "
          f"blok başına (opt-in)={p.shared_memory_per_block_optin // 1024} KB")
    print(f"L2={p.L2_cache_size / 2**20:.0f} MB  bellek yolu={p.memory_bus_width} bit")
    print()
    return p


# ---------------------------------------------------------------- 3
SINIR = {"warp_sm": 48, "blok_sm": 24, "yazmac_sm": 65536, "pb_sm_kb": 100}  # CC 12.x


def doluluk(blok_ip, yazmac_ip, pb_kb, ayrilmis_kb=0.0):
    """SM başına blok sayısını dört sınırdan hesaplar; (bloklar, doluluk, sınırlar)."""
    warp_blok = -(-blok_ip // 32)                      # tavan bölme
    s = {
        "warp": SINIR["warp_sm"] // warp_blok,
        "blok": SINIR["blok_sm"],
        "yazmac": SINIR["yazmac_sm"] // (yazmac_ip * blok_ip) if yazmac_ip else 10**9,
        "paylasimli": int(SINIR["pb_sm_kb"] // (pb_kb + ayrilmis_kb)) if pb_kb + ayrilmis_kb > 0 else 10**9,
    }
    n = min(s.values())
    return n, n * warp_blok / SINIR["warp_sm"], s


def bolum3():
    print("=== 3. Doluluk ===")
    for blok, yaz, pb in ((256, 32, 0), (256, 64, 0), (256, 64, 32), (128, 128, 0), (1024, 32, 0)):
        n, d, s = doluluk(blok, yaz, pb)
        print(f"blok={blok:4d} yazmaç={yaz:3d} paylaşımlı={pb:2d} KB -> sınırlar {s} -> "
              f"{n} blok, doluluk {d:.4f}")
    # Sürücüye sor: dinamik paylaşımlı bellekli küçük bir çekirdek.
    try:
        import cupy as cp
        kod = r'''
extern "C" __global__ void kopya(const float* x, float* y, int n) {
    extern __shared__ float tampon[];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) tampon[threadIdx.x] = x[i];
    __syncthreads();
    if (i < n) y[i] = 2.0f * tampon[threadIdx.x];
}'''
        f = cp.RawKernel(kod, "kopya")
        f.compile()
        yaz = f.num_regs
        print(f"CuPy {cp.__version__}; çekirdeğin yazmaç sayısı (NVRTC): {yaz}")
        print("blok  pb_KB  sürücü  formül(ayrılmış 0)  formül(ayrılmış 1 KB)")
        esit0 = esit1 = toplam = 0
        for blok in (128, 256, 512, 1024):
            for pb in (0, 8, 16, 20, 24, 32, 40, 48):
                sur = cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
                    f.kernel.ptr, blok, pb * 1024)
                f0 = doluluk(blok, yaz, pb, 0.0)[0]
                f1 = doluluk(blok, yaz, pb, 1.0)[0]
                esit0 += sur == f0
                esit1 += sur == f1
                toplam += 1
                print(f"{blok:4d}  {pb:5d}  {sur:6d}  {f0:18d}  {f1:21d}")
        print(f"eşleşme: ayrılmış 0 -> {esit0}/{toplam}, ayrılmış 1 KB -> {esit1}/{toplam}")
    except Exception as e:                                # CuPy derleyemezse
        print("CuPy occupancy denetimi çalışmadı:", repr(e)[:200])
    print()


# ---------------------------------------------------------------- 4
def ay_matmul(m, n, k, s):
    flop = 2 * m * n * k
    bayt = (m * k + k * n + m * n) * s
    return flop, bayt, flop / bayt


def ay_toplama(n, s):
    return n, 3 * n * s, 1 / (3 * s)


def ay_evrisim(nb, cg, cc, h, w, k, s, grup=1):
    """Adım 1, dolgu k//2 (çıktı h x w). Doğrudan evrişim FLOP'u ve en az trafik."""
    flop = 2 * nb * cc * h * w * (cg // grup) * k * k
    bayt = (nb * cg * h * w + cc * (cg // grup) * k * k + nb * cc * h * w) * s
    return flop, bayt, flop / bayt


def ay_softmax(satir, sutun, s, flop_eleman=5):
    flop = flop_eleman * satir * sutun
    bayt = 2 * satir * sutun * s
    return flop, bayt, flop / bayt


def bolum4():
    print("=== 4. Aritmetik yoğunluk (elle örnekler) ===")
    for n in (64, 256, 1024, 4096):
        f, b, i = ay_matmul(n, n, n, 2)
        print(f"matmul FP16 n={n:5d}: FLOP={f:,} bayt={b:,} I={i:.3f}")
    f, b, i = ay_matmul(4096, 4096, 4096, 4)
    print(f"matmul FP32 n= 4096: FLOP={f:,} bayt={b:,} I={i:.3f}")
    f, b, i = ay_matmul(1, 4096, 4096, 2)
    print(f"matris-vektör FP16 (m=1, n=k=4096): I={i:.4f}")
    f, b, i = ay_toplama(2**26, 4)
    print(f"toplama FP32 n=2^26: FLOP={f:,} bayt={b:,} I={i:.5f}")
    f, b, i = ay_evrisim(1, 64, 64, 56, 56, 3, 2)
    print(f"evrişim 3x3 FP16 1x64x56x56 -> 64: FLOP={f:,} bayt={b:,} I={i:.3f}")
    f, b, i = ay_evrisim(1, 64, 64, 56, 56, 3, 2, grup=64)
    print(f"derinlemesine 3x3 FP16 1x64x56x56: FLOP={f:,} bayt={b:,} I={i:.4f}")
    f, b, i = ay_softmax(4096, 4096, 4)
    print(f"softmax FP32 4096x4096 (5 FLOP/eleman): I={i:.4f}")
    print("roofline tahmini (FP16 tensör tavanı 87.9 T, 896 GB/s):")
    for ad, (f, b, i) in {"matmul n=64": ay_matmul(64, 64, 64, 2),
                          "matmul n=4096": ay_matmul(4096, 4096, 4096, 2),
                          "toplama 2^26 FP32": ay_toplama(2**26, 4)}.items():
        p = min(VS["fp16_tc_fp32acc"], i * VS["bant"])
        t = max(f / VS["fp16_tc_fp32acc"], b / VS["bant"])
        print(f"  {ad:18s}: P={p/1e12:9.4f} TFLOP/s  t={t*1e3:.4f} ms")
    print()


# ---------------------------------------------------------------- 5
def zamanla(fn, tekrar=20, ic=None, isinma=3):
    """Medyan süre (s). Her ölçüm ic kez çalıştırılır; olaylar GPU zamanını verir."""
    for _ in range(isinma):
        fn()
    torch.cuda.synchronize()
    if ic is None:                                       # ~2 ms'lik iç döngü seç
        bas, bit = torch.cuda.Event(True), torch.cuda.Event(True)
        bas.record(); fn(); bit.record(); torch.cuda.synchronize()
        ic = max(1, min(1000, int(2.0 / max(bas.elapsed_time(bit), 1e-3))))
    sure = []
    for _ in range(tekrar):
        bas, bit = torch.cuda.Event(True), torch.cuda.Event(True)
        bas.record()
        for _ in range(ic):
            fn()
        bit.record()
        torch.cuda.synchronize()
        sure.append(bas.elapsed_time(bit) / 1e3 / ic)
    return float(np.median(sure))


def bolum5():
    print("=== 5. Ölçüm ===")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    noktalar = []          # (etiket, tür, I, P, çalışma kümesi bayt)

    print("toplama FP32: n, MB, süre_us, GB/s, GFLOP/s")
    for us in range(12, 28, 1):
        n = 2 ** us
        a = torch.randn(n, device="cuda"); b = torch.randn(n, device="cuda")
        c = torch.empty_like(a)
        t = zamanla(lambda: torch.add(a, b, out=c))
        f, by, i = ay_toplama(n, 4)
        print(f"  2^{us:2d} {by/2**20:9.2f} {t*1e6:10.2f} {by/t/1e9:8.1f} {f/t/1e9:8.2f}")
        noktalar.append((f"toplama 2^{us}", "toplama", i, f / t, by))
        del a, b, c

    for tur, dt, s in (("matmul FP32", torch.float32, 4), ("matmul FP16", torch.float16, 2)):
        print(f"{tur}: n, I, süre_ms, TFLOP/s")
        for n in (64, 128, 256, 512, 1024, 2048, 4096, 8192):
            A = torch.randn(n, n, device="cuda", dtype=dt)
            B = torch.randn(n, n, device="cuda", dtype=dt)
            C = torch.empty(n, n, device="cuda", dtype=dt)
            t = zamanla(lambda: torch.matmul(A, B, out=C), tekrar=10)
            f, by, i = ay_matmul(n, n, n, s)
            print(f"  {n:5d} {i:9.2f} {t*1e3:10.4f} {f/t/1e12:8.2f}")
            noktalar.append((f"{tur} {n}", tur, i, f / t, by))
            del A, B, C

    # Yük altında saat: 4096 FP16 matmul kuyruğu dolu iken nvidia-smi oku.
    A = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    B = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    for _ in range(1500):                                # ~2 s iş kuyruğa girer
        A @ B
    yuk = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    torch.cuda.synchronize()
    sm_mhz = float(yuk.split(",")[0])
    print(f"yük altında (SM MHz, güç W, sıcaklık C): {yuk}")
    print(f"bu saatte FP16 tensör tepe: 87.9 x {sm_mhz:.0f} / {VS['boost_mhz']} = "
          f"{87.9 * sm_mhz / VS['boost_mhz']:.1f} TFLOP/s")
    del A, B

    # Ek noktalar: evrişim (FP16, channels_last) ve softmax (FP32)
    x = torch.randn(32, 64, 56, 56, device="cuda", dtype=torch.float16).to(memory_format=torch.channels_last)
    for ad, grup in (("evrişim 3x3", 1), ("derinlemesine 3x3", 64)):
        conv = torch.nn.Conv2d(64, 64, 3, padding=1, groups=grup, bias=False).cuda().half()
        conv = conv.to(memory_format=torch.channels_last)
        with torch.no_grad():
            t = zamanla(lambda: conv(x))
        f, by, i = ay_evrisim(32, 64, 64, 56, 56, 3, 2, grup)
        print(f"{ad} FP16 32x64x56x56: I={i:.3f} süre={t*1e3:.4f} ms {f/t/1e12:.3f} TFLOP/s {by/t/1e9:.1f} GB/s")
        noktalar.append((ad, "evrişim", i, f / t, by))
    s_x = torch.randn(4096, 4096, device="cuda")
    t = zamanla(lambda: torch.softmax(s_x, dim=1))
    f, by, i = ay_softmax(4096, 4096, 4)
    print(f"softmax FP32 4096x4096: I={i:.3f} süre={t*1e3:.4f} ms {f/t/1e9:.1f} GFLOP/s {by/t/1e9:.1f} GB/s")
    noktalar.append(("softmax", "softmax", i, f / t, by))
    del x, s_x

    # Denetim: çalışma kümesi L2'nin iki katından büyük noktalar roofline altında mı?
    saat = float(subprocess.run(["nvidia-smi", "--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True).stdout.strip())
    k = saat / VS["boost_mhz"]
    print(f"saat katsayısı: en yüksek SM saati {saat:.0f} MHz / boost {VS['boost_mhz']} = {k:.3f}")
    L2 = 48 * 2**20
    en_kotu = 0.0
    for et, tur, i, p, by in noktalar:
        tavan = VS["fp16_tc_fp32acc"] if tur in ("matmul FP16", "evrişim") else VS["fp32"]
        cati = min(tavan * k, i * VS["bant"])
        if by > 2 * L2:
            en_kotu = max(en_kotu, p / cati)
    print(f"DRAM noktalarında en büyük P/çatı oranı: {en_kotu:.3f} (eşik 1.05) -> "
          f"{'GEÇTİ' if en_kotu <= 1.05 else 'KALDI'}")
    sozluk = {et: (i, p, by) for et, tur, i, p, by in noktalar}
    bw = sozluk["toplama 2^27"][1] * 12 / VS["bant"]
    m16 = sozluk["matmul FP16 4096"][1] / VS["fp16_tc_fp32acc"]
    m32 = sozluk["matmul FP32 4096"][1] / VS["fp32"]
    print(f"toplama 2^27 bant oranı: {bw:.3f} (eşik >= 0.60) -> {'GEÇTİ' if bw >= 0.6 else 'KALDI'}")
    print(f"matmul FP16 4096 / 87.9 T: {m16:.3f} (eşik >= 0.50) -> {'GEÇTİ' if m16 >= 0.5 else 'KALDI'}")
    print(f"matmul FP32 4096 / 43.9 T: {m32:.3f} (eşik >= 0.50) -> {'GEÇTİ' if m32 >= 0.5 else 'KALDI'}")
    print()
    return noktalar, k


# ---------------------------------------------------------------- 6
def bolum6():
    print("=== 6. Boyut 8'in katı mı (FP16 matmul) ===")
    sonuc = {}
    for n in (4088, 4095, 4096, 4097, 4104):
        A = torch.randn(n, n, device="cuda", dtype=torch.float16)
        B = torch.randn(n, n, device="cuda", dtype=torch.float16)
        t = zamanla(lambda: A @ B, tekrar=10)
        sonuc[n] = 2 * n**3 / t / 1e12
        print(f"  n={n}: n%8={n % 8}  {t*1e3:.4f} ms  {sonuc[n]:.2f} TFLOP/s")
        del A, B
    kat_degil = max(sonuc[4095], sonuc[4097])
    komsu = min(sonuc[4088], sonuc[4104])
    print(f"8'in katı olmayanların en iyisi / 4096       : {kat_degil / sonuc[4096]:.3f}")
    print(f"8'in katı olmayanların en iyisi / 4088-4104 en kötüsü: {kat_degil / komsu:.3f}"
          f" (eşik < 0.90) -> {'GEÇTİ' if kat_degil / komsu < 0.9 else 'KALDI'}")
    print()


# ---------------------------------------------------------------- 7
def bolum7(noktalar, k):
    I = np.logspace(-2, 4, 400)
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=120)
    ax.loglog(I, np.minimum(VS["fp16_tc_fp32acc"], I * VS["bant"]) / 1e12, "C0-",
              label="FP16 tensör çatısı (87,9 T)")
    ax.loglog(I, np.minimum(VS["fp32"], I * VS["bant"]) / 1e12, "C1-",
              label="FP32 çatısı (43,9 T)")
    ax.loglog(I, I * VS["bant"] / 1e12, "k:", lw=0.8)
    for ridge, ad, hiza in ((VS["fp32"] / VS["bant"], "49,0", "right"),
                            (VS["fp16_tc_fp32acc"] / VS["bant"], "98,1", "left")):
        ax.axvline(ridge, color="gray", lw=0.6, ls="--")
        ax.text(ridge * (0.93 if hiza == "right" else 1.07), 2e-3, f"I*={ad}",
                fontsize=8, color="gray", ha=hiza)
    stil = {"toplama": ("C2", "o"), "matmul FP32": ("C1", "s"), "matmul FP16": ("C0", "^"),
            "evrişim": ("C3", "D"), "softmax": ("C4", "v")}
    goruldu = set()
    for et, tur, i, p, by in noktalar:
        renk, isaret = stil[tur]
        dolu = by > 2 * 48 * 2**20
        ax.loglog(i, p / 1e12, isaret, color=renk, mfc=renk if dolu else "none", ms=6,
                  label=tur if tur not in goruldu else None)
        goruldu.add(tur)
    ax.set_xlabel("aritmetik yoğunluk I (FLOP/bayt)")
    ax.set_ylabel("başarım P (TFLOP/s)")
    ax.set_title("RTX 5070 Ti roofline (veri sayfası) ve ölçülen noktalar")
    ax.set_xlim(1e-2, 1e4); ax.set_ylim(1e-3, 300)
    ax.grid(True, which="both", lw=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(CIKTI, "0001_roofline.png"))
    plt.close(fig)

    top = [(by, p * 12) for et, tur, i, p, by in noktalar if tur == "toplama"]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=120)
    ax.semilogx([b / 2**20 for b, _ in top], [g / 1e9 for _, g in top], "C2o-", label="ölçülen")
    ax.axhline(VS["bant"] / 1e9, color="k", ls="--", lw=0.8, label="veri sayfası 896 GB/s")
    ax.axvline(48, color="gray", ls=":", lw=0.8)
    ax.text(50, 50, "L2 = 48 MB", fontsize=8, color="gray")
    ax.set_xlabel("çalışma kümesi 3·n·4 bayt (MB)")
    ax.set_ylabel("etkin bant genişliği (GB/s)")
    ax.set_title("Eleman bazlı toplama c = a + b (FP32)")
    ax.grid(True, which="both", lw=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(CIKTI, "0001_toplama_bant.png"))
    plt.close(fig)
    print("=== 7. Şekiller ===")
    print("kaydedildi: cikti/0001_roofline.png, cikti/0001_toplama_bant.png")
    print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    bolum1()
    bolum2()
    bolum3()
    bolum4()
    noktalar, k = bolum5()
    bolum6()
    bolum7(noktalar, k)
