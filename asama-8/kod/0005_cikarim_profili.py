"""Ders 0005 — Çıkarım profili: Nsight Systems ve PyTorch profiler.

Bölümler:
  1. Yüzdelik yardımcısı: elle örnek, np.percentile ile karşılaştırma, p99 için örnek sayısı
  2. Little yasası: kuyruk benzetimi, L = lambda * W denetimi
  3. Donanım ve sürüm raporu (nvidia-smi: saat, sıcaklık, güç)
  4. ResNet-50 uçtan uca hat: kod çözme, ön işleme, kopya, çıkarım, son işleme (NVTX ile)
     ısınma eğrisi, aşama dökümü, p50/p95/p99, batch ile gecikme ve verim, sürekli yükte saat
  5. NVTX yükü ve nsys penceresi (--nsys kipi: cudaProfilerStart/Stop arası 20 adım)
  6. PyTorch profiler: schedule, record_function, işlem tablosu, Chrome izi, bellek,
     izden zaman çizelgesi (boşluk, eşzamanlama, küçük çekirdek yığını)
  7. Profilcinin yükü: gecikme, süreç belleği, iz boyutu ve pencere uzunluğu
  8. Darboğaz sınıflandırma ve ilk müdahale (CPU ön işleme -> GPU ön işleme)

Çalıştırma (GPU kuralı):
  python araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0005_cikarim_profili.py
nsys ile (bu makinede nsys yok; çalıştırılmadı):
  nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop \
      -o 0005_resnet50 --stats=true python 0005_cikarim_profili.py --nsys
"""
import argparse
import contextlib
import json
import math
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
import torch.nn.functional as F
import torchvision
from torch.profiler import ProfilerActivity, profile, record_function, schedule
from torchvision.io import decode_jpeg, encode_jpeg

CIKTI = Path(__file__).resolve().parent / "cikti"
CIHAZ = "cuda"
ORT = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)   # ImageNet ortalaması
SS = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)    # ImageNet standart sapması


# ---------------------------------------------------------------- ölçüm yardımcısı
def yuzdelik(x, q):
    """Doğrusal aradeğerli yüzdelik (NumPy 'linear' yöntemi). q: 0..100."""
    s = sorted(x)
    n = len(s)
    h = (n - 1) * q / 100.0          # 0 tabanlı sıra konumu
    i = math.floor(h)
    f = h - i                         # kesir kısmı: iki komşu arasında ağırlık
    if i + 1 >= n:
        return float(s[-1])
    return float(s[i] + f * (s[i + 1] - s[i]))


def ozet(ms):
    """Gecikme listesinden rapor satırı (ms)."""
    a = np.asarray(ms, dtype=float)
    return {"n": len(a), "ort": a.mean(), "std": a.std(ddof=1), "p50": yuzdelik(a, 50),
            "p95": yuzdelik(a, 95), "p99": yuzdelik(a, 99), "max": a.max()}


def ozet_yaz(ad, o):
    print(f"{ad:<26s} n={o['n']:4d} ort={o['ort']:7.3f} std={o['std']:6.3f} "
          f"p50={o['p50']:7.3f} p95={o['p95']:7.3f} p99={o['p99']:7.3f} max={o['max']:7.3f}")


def olc(fn, isinma, tekrar):
    """Her çağrının duvar saati süresi (ms). fn GPU işini kendisi bitirmeli (.cpu() ya da sync)."""
    for _ in range(isinma):
        fn()
    torch.cuda.synchronize()
    sureler = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        fn()
        sureler.append((time.perf_counter() - t0) * 1e3)
    return sureler


def smi():
    """nvidia-smi'den saat, sıcaklık, güç, bellek."""
    alan = "clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used,utilization.gpu"
    c = subprocess.run(["nvidia-smi", f"--query-gpu={alan}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip().split(", ")
    return dict(zip(["sm_mhz", "mem_mhz", "sic_c", "guc_w", "bellek_mib", "kullanim"], c))


# ---------------------------------------------------------------- hat aşamaları
def bolge(ad, etiket):
    """etiket: 'nvtx' (yalnız NVTX), 'ikisi' (NVTX + record_function), 'yok'."""
    if etiket == "yok":
        return contextlib.nullcontext()
    if etiket == "nvtx":
        return torch.cuda.nvtx.range(ad)
    yigin = contextlib.ExitStack()
    yigin.enter_context(torch.cuda.nvtx.range(ad))
    yigin.enter_context(record_function(ad))
    return yigin


def on_isle_cpu(img):
    """uint8 CHW -> float 1x3x224x224, CPU'da."""
    x = img.unsqueeze(0).float().div_(255)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    return (x - ORT) / SS


def on_isle_gpu(img_gpu, ort_g, ss_g):
    x = img_gpu.unsqueeze(0).float().div_(255)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    return (x - ort_g) / ss_g


def son_isle_iyi(logit):
    p = logit.softmax(1)
    deger, sinif = p.topk(5, dim=1)
    return deger.cpu(), sinif.cpu()            # .cpu(): eşzamanlama noktası


def son_isle_kotu(logit):
    """Aynı sonucu sınıf sınıf hesaplar: yüzlerce küçük çekirdek."""
    p = []
    m = logit.max(dim=1, keepdim=True).values
    for k in range(0, 1000, 5):                # 200 dilim; her dilimde 2 küçük çekirdek
        p.append((logit[:, k:k + 5] - m).exp())
    e = torch.cat(p, dim=1)
    e = e / e.sum(dim=1, keepdim=True)
    deger, sinif = e.topk(5, dim=1)
    return deger.cpu(), sinif.cpu()


class Hat:
    def __init__(self, model, jpegler):
        self.model = model
        self.jpegler = jpegler
        self.i = 0
        self.ort_g = ORT.to(CIHAZ)
        self.ss_g = SS.to(CIHAZ)

    def adim(self, etiket="nvtx", ayrinti=False, gpu_on=False, kotu_son=False):
        """Bir isteği baştan sona işler. ayrinti=True: her aşamadan sonra sync + saat (ms)."""
        z = {}
        jpeg = self.jpegler[self.i % len(self.jpegler)]
        self.i += 1

        def damga(ad, t0):
            if ayrinti:
                torch.cuda.synchronize()
                z[ad] = (time.perf_counter() - t0) * 1e3
            return time.perf_counter()

        t = time.perf_counter()
        with torch.inference_mode():
            with bolge("kod_cozme", etiket):
                img = decode_jpeg(jpeg)                       # CPU, uint8 3xHxW
            t = damga("kod_cozme", t)
            if gpu_on:
                with bolge("kopya", etiket):
                    g = img.to(CIHAZ)                         # uint8 tam kare
                t = damga("kopya", t)
                with bolge("on_isleme", etiket):
                    x = on_isle_gpu(g, self.ort_g, self.ss_g)
                t = damga("on_isleme", t)
            else:
                with bolge("on_isleme", etiket):
                    x = on_isle_cpu(img)
                t = damga("on_isleme", t)
                with bolge("kopya", etiket):
                    x = x.to(CIHAZ)                           # float 1x3x224x224
                t = damga("kopya", t)
            with bolge("cikarim", etiket):
                logit = self.model(x)
            t = damga("cikarim", t)
            with bolge("son_isleme", etiket):
                sonuc = son_isle_kotu(logit) if kotu_son else son_isle_iyi(logit)
            damga("son_isleme", t)
        return z, sonuc


def jpeg_uret(adet, h=720, w=1280, tohum=0):
    """Video karesine benzeyen yumuşak desen + gürültü; JPEG kalite 90."""
    g = torch.Generator().manual_seed(tohum)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    cikti = []
    for k in range(adet):
        faz = 6.28 * k / adet
        kanal = [torch.sin(8 * xx + faz + c) * torch.cos(5 * yy - c) for c in range(3)]
        img = (torch.stack(kanal) * 0.5 + 0.5) * 200 + torch.rand(3, h, w, generator=g) * 55
        cikti.append(encode_jpeg(img.clamp(0, 255).to(torch.uint8), quality=90))
    return cikti


# ---------------------------------------------------------------- 1. yüzdelik
def bolum1():
    print("=== 1. Yüzdelik yardımcısı ===")
    ornek = [10, 11, 10, 12, 11, 10, 13, 11, 10, 48]          # elle örnekteki 10 istek (ms)
    print("sıralı:", sorted(ornek))
    print(f"ortalama={np.mean(ornek):.2f}")
    for q in (50, 90, 95, 99):
        print(f"p{q}: kendi={yuzdelik(ornek, q):.4f}  np.percentile={np.percentile(ornek, q):.4f}")
    rng = np.random.default_rng(0)
    en_buyuk = 0.0
    for _ in range(200):
        x = rng.lognormal(2.0, 0.5, size=rng.integers(2, 500))
        for q in (1, 50, 95, 99, 99.9):
            en_buyuk = max(en_buyuk, abs(yuzdelik(x, q) - np.percentile(x, q)))
    print(f"200 rastgele örnekte en büyük |kendi - numpy| = {en_buyuk:.2e}  (eşik 1e-9) ->",
          "GEÇTİ" if en_buyuk < 1e-9 else "KALDI")
    # p99 tahmininin dağılımı: n küçükse kuyrukta çok az örnek var
    gercek = math.exp(2.0 + 0.5 * 2.3263479)                  # lognormal p99 = exp(mu + sigma*z_0.99)
    for n in (100, 1000, 10000):
        tah = [yuzdelik(rng.lognormal(2.0, 0.5, size=n), 99) for _ in range(300)]
        print(f"n={n:5d}: p99 tahmini ort={np.mean(tah):6.3f} std={np.std(tah):5.3f} "
              f"(gerçek {gercek:.3f}); kuyruktaki örnek = {n * 0.01:.0f} +- {math.sqrt(n * 0.99 * 0.01):.3f}")


# ---------------------------------------------------------------- 2. Little
def bolum2():
    print("\n=== 2. Little yasası ===")
    # elle örnek (Şekil 2): dört istek, gözlem penceresi [0, 9] s
    ag = np.array([0.5, 1.5, 2.0, 6.0])
    dg = np.array([3.0, 4.5, 5.0, 8.0])
    tt = np.linspace(0, 9, 900001)
    Nt = ((tt[:, None] >= ag) & (tt[:, None] < dg)).sum(1)
    print(f"elle örnek: W={dg - ag}, toplam W={np.sum(dg - ag):.2f}, alan (sayısal)={np.trapezoid(Nt, tt):.4f}, "
          f"L={np.trapezoid(Nt, tt) / 9:.4f}, lambda*W_ort={4 / 9 * np.mean(dg - ag):.4f}")
    print("tek sunuculu FIFO kuyruk benzetimi:")
    rng = np.random.default_rng(0)
    n = 20000
    lam_gelis = 150.0                                          # istek/s
    gelis = np.cumsum(rng.exponential(1 / lam_gelis, n))      # Poisson gelişler
    hizmet = 0.005 + rng.exponential(0.001, n)                # 5 ms sabit + üstel 1 ms (ort. 6 ms)
    bitis = np.empty(n)
    serbest = 0.0
    for i in range(n):                                         # FIFO: sunucu boşalınca başla
        bas = max(gelis[i], serbest)
        bitis[i] = bas + hizmet[i]
        serbest = bitis[i]
    W = bitis - gelis
    T = bitis[-1]                                              # [0, T]: başta ve sonda sistem boş
    # N(t) alanı: olayları sırala, her aralıkta N sabit
    olay = np.concatenate([np.stack([gelis, np.ones(n)], 1), np.stack([bitis, -np.ones(n)], 1)])
    olay = olay[np.lexsort((olay[:, 1], olay[:, 0]))]
    N = np.cumsum(olay[:, 1])
    alan = np.sum(N[:-1] * np.diff(olay[:, 0])) + N[-1] * (T - olay[-1, 0])
    L = alan / T
    lam = n / T
    print(f"T={T:.3f} s, lambda=n/T={lam:.3f} istek/s, W_ort={W.mean() * 1e3:.4f} ms")
    print(f"L (zaman ortalaması) = {L:.6f};  lambda*W = {lam * W.mean():.6f};  "
          f"göreli fark = {abs(L - lam * W.mean()) / L:.2e} (eşik 1e-9) ->",
          "GEÇTİ" if abs(L - lam * W.mean()) / L < 1e-9 else "KALDI")
    print(f"doluluk rho = lambda*E[S] = {lam * hizmet.mean():.3f}; W p50={yuzdelik(W, 50) * 1e3:.2f} "
          f"p99={yuzdelik(W, 99) * 1e3:.2f} ms (hizmet ort. {hizmet.mean() * 1e3:.2f} ms)")


# ---------------------------------------------------------------- 3. rapor
def bolum3():
    print("\n=== 3. Donanım ve sürüm ===")
    p = torch.cuda.get_device_properties(0)
    surucu = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                            capture_output=True, text=True).stdout.strip()
    print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GiB, SM sayısı {p.multi_processor_count}, "
          f"hesap yeteneği {p.major}.{p.minor}, sürücü {surucu}")
    print(f"CPU: {platform.processor()}, mantıksal çekirdek {os.cpu_count()}, "
          f"torch iş parçacığı {torch.get_num_threads()}")
    print(f"İS: {platform.system()} {platform.release()}; Python {platform.python_version()}; "
          f"torch {torch.__version__}; torchvision {torchvision.__version__}; "
          f"CUDA (torch) {torch.version.cuda}; cuDNN {torch.backends.cudnn.version()}")
    print("nvidia-smi (başta):", smi())


# ---------------------------------------------------------------- 4. uçtan uca hat
def bolum4(model, hat):
    print("\n=== 4. ResNet-50 uçtan uca hat (batch 1, FP32, 1280x720 JPEG) ===")
    sonuc = {}
    # 4.0 CPU iş parçacığı sayısı: makine başka işlerle doluyken aşırı abonelik
    img = decode_jpeg(hat.jpegler[0])
    varsayilan = torch.get_num_threads()
    for n_is in (varsayilan, 1):
        torch.set_num_threads(n_is)
        s = olc(lambda: on_isle_cpu(img), isinma=5, tekrar=40)
        print(f"CPU ön işleme, {n_is} iş parçacığı: p50={yuzdelik(s, 50):.3f} ms p95={yuzdelik(s, 95):.3f} ms")
    print(f"makine yükü: CPU %{psutil.cpu_percent(interval=1.0):.0f}, süreç sayısı {len(psutil.pids())}; "
          "bundan sonra torch iş parçacığı = 1")
    # 4a. ısınma: taze modelin ilk 30 çağrısı (yalnız çıkarım, girdi GPU'da)
    x = torch.randn(1, 3, 224, 224, device=CIHAZ)
    ilk = []
    with torch.inference_mode():
        for _ in range(30):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            ilk.append((time.perf_counter() - t0) * 1e3)
    print("ilk 5 çağrı (ms):", " ".join(f"{v:.2f}" for v in ilk[:5]),
          f"| 21-30. çağrıların medyanı {np.median(ilk[20:]):.2f} ms")
    sonuc["ilk"] = ilk

    # 4b. aşama dökümü: her aşamadan sonra sync (ölçüm için; hattı yavaşlatır)
    for _ in range(20):
        hat.adim(ayrinti=True)
    asama = {k: [] for k in ("kod_cozme", "on_isleme", "kopya", "cikarim", "son_isleme")}
    for _ in range(300):
        z, _s = hat.adim(ayrinti=True)
        for k, v in z.items():
            asama[k].append(v)
    print("aşama dökümü (her aşamadan sonra synchronize; ms):")
    for k, v in asama.items():
        ozet_yaz("  " + k, ozet(v))
    toplam_medyan = sum(np.median(v) for v in asama.values())
    sonuc["asama"] = asama

    # 4c. uçtan uca: ara sync yok
    e2e = olc(lambda: hat.adim(), isinma=20, tekrar=1000)
    o = ozet(e2e)
    ozet_yaz("uçtan uca (ara sync yok)", o)
    print(f"aşama medyanları toplamı {toplam_medyan:.3f} ms; uçtan uca p50 {o['p50']:.3f} ms; "
          f"oran {toplam_medyan / o['p50']:.3f}")
    print(f"ortalama p50'den %{100 * (o['ort'] / o['p50'] - 1):.1f} büyük; p99/p50 = {o['p99'] / o['p50']:.2f}")
    sonuc["e2e"] = e2e

    # 4d. batch: gecikme ve verim (yalnız çıkarım)
    # X: pencerede biten görüntü / pencere süresi (çağrılar arası boşluk dahil); W: her çağrının kendi süresi.
    # X*W_ort = B * (GPU çağrısının pencere içindeki payı): B'ye eşitliği tanım değil, ölçüm sonucudur.
    print("batch taraması (yalnız çıkarım, girdi GPU'da; 20 ısınma, 100 tekrar):")
    batch = []
    with torch.inference_mode():
        for B in (1, 4, 16, 32):
            xb = torch.randn(B, 3, 224, 224, device=CIHAZ)
            for _ in range(20):
                model(xb)
            torch.cuda.synchronize()
            s = []
            p0 = time.perf_counter()
            for _ in range(100):
                t0 = time.perf_counter()
                model(xb)
                torch.cuda.synchronize()
                s.append((time.perf_counter() - t0) * 1e3)
            pencere = time.perf_counter() - p0
            ob = ozet(s)
            verim = B / (ob["p50"] / 1e3)
            X = 100 * B / pencere
            batch.append((B, ob["p50"], ob["p99"], verim))
            print(f"  B={B:2d}: p50={ob['p50']:7.3f} ms p99={ob['p99']:7.3f} ms verim B/p50={verim:7.1f} görüntü/s | "
                  f"pencere X={X:7.1f}/s W_ort={ob['ort']:6.3f} ms X*W_ort={X * ob['ort'] / 1e3:6.3f} (B={B})")
    print(f"tepe GPU belleği (şimdiye dek): {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    sonuc["batch"] = batch

    # 4e. sürekli yük: 12 s batch 32, her saniye saat ve sıcaklık
    print("sürekli yük (B=32, 12 s; her satır 1 s):")
    xb = torch.randn(32, 3, 224, 224, device=CIHAZ)
    with torch.inference_mode():
        for s in range(12):
            t0 = time.perf_counter()
            adet = 0
            while time.perf_counter() - t0 < 1.0:
                model(xb)
                adet += 1
                if adet % 8 == 0:
                    torch.cuda.synchronize()
            torch.cuda.synchronize()
            gecen = time.perf_counter() - t0
            d = smi()
            if s in (0, 1, 2, 5, 8, 11):
                print(f"  s={s:2d}: {adet * 32 / gecen:7.1f} görüntü/s | SM {d['sm_mhz']} MHz, "
                      f"{d['sic_c']} C, {d['guc_w']} W, kullanım %{d['kullanim']}")
    return sonuc


# ---------------------------------------------------------------- 5. NVTX ve nsys
def bolum5(hat):
    print("\n=== 5. NVTX yükü (GPU ön işlemeli hat; etiketsiz ve NVTX'li istekler sırayla) ===")
    tur = {"yok": [], "nvtx": []}
    for _ in range(10):
        hat.adim(etiket="nvtx", gpu_on=True)
    for _ in range(400):                                        # ABAB: yavaş kaymalar iki tarafa eşit düşer
        for et in ("yok", "nvtx"):
            t0 = time.perf_counter()
            hat.adim(etiket=et, gpu_on=True)
            tur[et].append((time.perf_counter() - t0) * 1e3)
    p_yok, p_nvtx = yuzdelik(tur["yok"], 50), yuzdelik(tur["nvtx"], 50)
    print(f"p50 etiketsiz {p_yok:.3f} ms, NVTX ile {p_nvtx:.3f} ms, fark %{100 * (p_nvtx / p_yok - 1):+.2f}")
    # tek bir NVTX push/pop çiftinin süresi
    t0 = time.perf_counter()
    for _ in range(100000):
        torch.cuda.nvtx.range_push("x")
        torch.cuda.nvtx.range_pop()
    print(f"bir range_push+range_pop (araç bağlı değil): {(time.perf_counter() - t0) * 1e6 / 100000:.3f} us")


def nsys_kipi(hat):
    """nsys --capture-range=cudaProfilerApi ile kullanılır: yalnız start/stop arası kaydedilir."""
    for _ in range(30):
        hat.adim()                                              # ısınma pencere dışında
    torch.cuda.synchronize()
    torch.cuda.profiler.start()                                 # cudaProfilerStart
    for i in range(20):
        with torch.cuda.nvtx.range(f"istek_{i}"):
            hat.adim()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()                                  # cudaProfilerStop
    print("nsys kipi: 20 istek cudaProfilerStart/Stop arasında işlendi.")


# ---------------------------------------------------------------- 6. PyTorch profiler
def iz_profili(hat, aktif, kotu_son=False, yigin=False, bellek=True, gpu_on=False):
    """schedule(wait=1, warmup=2, active=aktif). Döner: prof, iz yolu, aktif adım süreleri."""
    yol = Path(tempfile.gettempdir()) / f"0005_iz_{aktif}_{int(kotu_son)}_{int(yigin)}.json"
    sureler = []

    def hazir(p):
        p.export_chrome_trace(str(yol))

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 schedule=schedule(wait=1, warmup=2, active=aktif, repeat=1),
                 on_trace_ready=hazir, record_shapes=True, profile_memory=bellek,
                 with_stack=yigin) as prof:
        for adim_no in range(1 + 2 + aktif):
            t0 = time.perf_counter()
            hat.adim(etiket="ikisi", kotu_son=kotu_son, gpu_on=gpu_on)
            if adim_no >= 3:
                sureler.append((time.perf_counter() - t0) * 1e3)
            prof.step()
    return prof, yol, sureler


def iz_oku(yol):
    with open(yol, encoding="utf-8") as f:
        ev = json.load(f)["traceEvents"]
    return [e for e in ev if e.get("ph") == "X"]


def birlesim(araliklar):
    """Aralıkların birleşiminin toplam uzunluğu."""
    toplam, son = 0.0, -1e30
    for a, b in sorted(araliklar):
        if b <= son:
            continue
        toplam += b - max(a, son)
        son = b
    return toplam


def bolum6(hat):
    print("\n=== 6. PyTorch profiler (wait=1, warmup=2, active=5; kötü son işleme ile) ===")
    sch = schedule(wait=1, warmup=2, active=5, repeat=1)
    print("schedule eylemleri:", [sch(i).name for i in range(9)])
    prof, yol, _ = iz_profili(hat, aktif=5, kotu_son=True)
    ka = prof.key_averages()
    print(ka.table(sort_by="cuda_time_total", row_limit=12, max_name_column_width=34))
    print("bellek tablosu (self_cuda_memory_usage, ilk 6):")
    print(ka.table(sort_by="self_cuda_memory_usage", row_limit=6, max_name_column_width=34))

    ev = iz_oku(yol)
    kat = {}
    for e in ev:
        kat[e.get("cat", "?")] = kat.get(e.get("cat", "?"), 0) + 1
    print("iz olay sayıları:", dict(sorted(kat.items())))
    print(f"iz dosyası: {os.path.getsize(yol) / 2**20:.2f} MiB")

    # son ProfilerStep penceresini al
    adimlar = sorted([e for e in ev if e["name"].startswith("ProfilerStep#")], key=lambda e: e["ts"])
    a = adimlar[-1]
    t0, t1 = a["ts"], a["ts"] + a["dur"]
    icinde = lambda e: e["ts"] >= t0 and e["ts"] < t1
    cekirdek = [e for e in ev if e.get("cat") == "kernel" and icinde(e)]
    kopya = [e for e in ev if e.get("cat") in ("gpu_memcpy", "gpu_memset") and icinde(e)]
    api = [e for e in ev if e.get("cat") in ("cuda_runtime", "cuda_driver") and icinde(e)]
    bolgeler = [e for e in ev if e.get("cat") == "user_annotation" and icinde(e)
                and not e["name"].startswith("ProfilerStep")]
    gpu_mesgul = birlesim([(e["ts"], e["ts"] + e["dur"]) for e in cekirdek + kopya])
    kucuk = [e for e in cekirdek if e["dur"] < 5.0]
    print(f"son adım: {a['dur'] / 1e3:.3f} ms; çekirdek {len(cekirdek)} (5 us altı {len(kucuk)}), "
          f"kopya {len(kopya)}, CUDA API çağrısı {len(api)}")
    print(f"GPU meşgul {gpu_mesgul / 1e3:.3f} ms -> GPU doluluk oranı %{100 * gpu_mesgul / a['dur']:.1f}")
    for b in sorted(bolgeler, key=lambda e: e["ts"]):
        print(f"  bölge {b['name']:<11s} CPU {b['dur'] / 1e3:7.3f} ms")
    senk = [e for e in api if "Synchronize" in e["name"] or e["name"].startswith("cudaMemcpy")]
    for e in sorted(senk, key=lambda e: -e["dur"])[:3]:
        print(f"  eşzamanlama adayı: {e['name']} {e['dur'] / 1e3:.3f} ms")
    # en uzun GPU boşluğu
    gpu = sorted([(e["ts"], e["ts"] + e["dur"]) for e in cekirdek + kopya])
    bosluk = [(gpu[0][0] - t0, t0, gpu[0][0])]
    son = gpu[0][1]
    for s, b in gpu[1:]:
        if s > son:
            bosluk.append((s - son, son, s))
        son = max(son, b)
    bosluk.sort(reverse=True)
    print(f"  en uzun GPU boşluğu {bosluk[0][0] / 1e3:.3f} ms (adım başından {(bosluk[0][1] - t0) / 1e3:.3f} ms sonra)")
    ciz_zaman(t0, t1, bolgeler, api, cekirdek, kopya, bosluk[0])

    # küçük çekirdek yığını: kötü ve iyi son işleme
    logit = torch.randn(1, 1000, device=CIHAZ)
    with torch.inference_mode():
        d1, s1 = son_isle_iyi(logit)
        d2, s2 = son_isle_kotu(logit)
        print(f"son işleme eşdeğerliği: sınıflar aynı={torch.equal(s1, s2)}, "
              f"en büyük olasılık farkı={(d1 - d2).abs().max().item():.2e} (eşik 1e-6) ->",
              "GEÇTİ" if torch.equal(s1, s2) and (d1 - d2).abs().max().item() < 1e-6 else "KALDI")
        i = ozet(olc(lambda: son_isle_iyi(logit), 20, 300))
        k = ozet(olc(lambda: son_isle_kotu(logit), 20, 300))
    print(f"son işleme p50: vektörel {i['p50']:.3f} ms, sınıf sınıf {k['p50']:.3f} ms "
          f"({k['p50'] / i['p50']:.1f} kat)")
    os.remove(yol)


def ciz_zaman(t0, t1, bolgeler, api, cekirdek, kopya, bosluk):
    fig, (ax, az) = plt.subplots(2, 1, figsize=(11, 6.4), gridspec_kw={"height_ratios": [3.6, 2.2]})
    satir = {"CPU: NVTX/record_function": 3, "CPU: CUDA API": 2, "GPU: çekirdek": 1, "GPU: kopya": 0}
    renk = {"kod_cozme": "#7a3fb5", "on_isleme": "#c2571a", "kopya": "#b3261e",
            "cikarim": "#1f5fbf", "son_isleme": "#1a7f37"}
    for b in bolgeler:
        ax.broken_barh([((b["ts"] - t0) / 1e3, b["dur"] / 1e3)], (3 - 0.35, 0.7),
                       color=renk.get(b["name"], "gray"), alpha=0.85)
        dar = b["dur"] / (t1 - t0) < 0.08
        ax.text((b["ts"] - t0 + b["dur"] / 2) / 1e3, 3.5 if dar else 3, b["name"], ha="center",
                va="center", fontsize=7, color="black" if dar else "white")
    for e in api:
        senk = "Synchronize" in e["name"] or e["name"].startswith("cudaMemcpy")
        ax.broken_barh([((e["ts"] - t0) / 1e3, max(e["dur"], 2) / 1e3)], (2 - 0.3, 0.6),
                       color="#b3261e" if senk else "#5c6570")
    for e in cekirdek:
        ax.broken_barh([((e["ts"] - t0) / 1e3, max(e["dur"], 2) / 1e3)], (1 - 0.3, 0.6), color="#1f5fbf")
    for e in kopya:
        ax.broken_barh([((e["ts"] - t0) / 1e3, max(e["dur"], 2) / 1e3)], (0 - 0.3, 0.6), color="#b3261e")
    ax.axvspan((bosluk[1] - t0) / 1e3, (bosluk[2] - t0) / 1e3, color="#8a5a00", alpha=0.12)
    ax.text((bosluk[1] + bosluk[2] - 2 * t0) / 2e3, 1.55, f"GPU boşluğu {bosluk[0] / 1e3:.1f} ms",
            ha="center", fontsize=8, color="#8a5a00")
    ax.set_yticks(list(satir.values()))
    ax.set_yticklabels(list(satir.keys()), fontsize=8)
    ax.set_xlim(0, (t1 - t0) / 1e3)
    ax.set_ylim(-0.6, 3.8)
    ax.set_xlabel("adım başından süre (ms)")
    ax.set_title("PyTorch profiler izinden zaman çizelgesi (tek istek, kötü son işleme; çubuklar en az 2 us)",
                 fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    # alt panel: son_isleme ortasından 0,5 ms, gerçek süreyle (en az genişlik yok)
    son = [b for b in bolgeler if b["name"] == "son_isleme"][0]
    z0 = son["ts"] + son["dur"] / 3
    z1 = z0 + 500.0
    zk = [e for e in cekirdek if e["ts"] < z1 and e["ts"] + e["dur"] > z0]
    za = [e for e in api if e["ts"] < z1 and e["ts"] + e["dur"] > z0]
    for e in za:
        az.broken_barh([((e["ts"] - z0) / 1e3, e["dur"] / 1e3)], (1 - 0.3, 0.6), color="#5c6570")
    for e in zk:
        az.broken_barh([((e["ts"] - z0) / 1e3, e["dur"] / 1e3)], (0 - 0.3, 0.6), color="#1f5fbf")
    mesgul = birlesim([(max(e["ts"], z0), min(e["ts"] + e["dur"], z1)) for e in zk])
    ax.axvspan((z0 - t0) / 1e3, (z1 - t0) / 1e3, ymin=0, ymax=1, fill=False, ec="black", lw=1)
    az.set_yticks([1, 0])
    az.set_yticklabels(["CPU: CUDA API", "GPU: çekirdek"], fontsize=8)
    az.set_xlim(0, 0.5)
    az.set_ylim(-0.6, 1.6)
    az.set_xlabel(f"yakınlaştırma: son_isleme içinden 0,5 ms (adım başından {(z0 - t0) / 1e3:.2f} ms sonra), gerçek süre")
    az.set_title(f"Yakınlaştırma: bu dilimde {len(zk)} çekirdek, GPU meşgul %{100 * mesgul / (z1 - z0):.0f}",
                 fontsize=10)
    az.grid(axis="x", alpha=0.3)
    print(f"  Şekil 5 yakınlaştırma: {len(zk)} çekirdek, GPU meşgul %{100 * mesgul / (z1 - z0):.1f} (0,5 ms dilim)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0005_zaman_cizelgesi.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 7. profilci yükü
def bolum7(hat):
    print("\n=== 7. Profilcinin yükü (GPU ön işlemeli hat) ===")
    surec = psutil.Process()
    satirlar = []
    for aktif, yigin, bellek in ((5, False, True), (20, False, False), (20, False, True),
                                 (20, True, True), (80, False, True)):
        taban = yuzdelik(olc(lambda: hat.adim(gpu_on=True), 10, 100), 50)   # her yapılandırmanın hemen öncesi
        torch.cuda.reset_peak_memory_stats()
        rss0 = surec.memory_info().rss
        prof, yol, sure = iz_profili(hat, aktif, yigin=yigin, bellek=bellek, gpu_on=True)
        rss1 = surec.memory_info().rss
        boyut = os.path.getsize(yol) / 2**20
        olay = len(iz_oku(yol))
        satirlar.append((aktif, yigin, bellek, taban, yuzdelik(sure, 50), (rss1 - rss0) / 2**20, boyut,
                         olay, torch.cuda.max_memory_allocated() / 2**20))
        del prof
        os.remove(yol)
    print("aktif  yığın  bellek  taban p50  profilli p50  yük%   RSS artışı(MiB)  iz(MiB)    olay  tepe GPU(MiB)")
    for a, y, b, t, p, r, sz, o, g in satirlar:
        print(f"{a:5d}  {str(y):5s}  {str(b):6s}  {t:9.3f}  {p:12.3f}  {100 * (p / t - 1):+5.0f}  "
              f"{r:15.1f}  {sz:7.2f}  {o:6d}  {g:12.0f}")
    a5, a80 = satirlar[0], satirlar[4]
    print(f"iz boyutu adım başına: active=5 -> {a5[6] / 5:.3f} MiB, active=80 -> {a80[6] / 80:.3f} MiB")


# ---------------------------------------------------------------- 8. darboğaz
SINIF = {"kod_cozme": "veri yükleme", "on_isleme": "CPU ön işleme", "kopya": "aktarım",
         "cikarim": "GPU hesabı", "son_isleme": "GPU hesabı"}
MUDAHALE = {"veri yükleme": "kod çözmeyi GPU'ya (nvJPEG/NVDEC) ya da ayrı iş parçacığına al; önden oku",
            "CPU ön işleme": "ön işlemeyi GPU'ya taşı; uint8 kopyala, GPU'da yeniden boyutla",
            "aktarım": "pinned bellek + non_blocking; uint8 gönder; kopyayı hesapla örtüştür",
            "GPU hesabı": "FP16/INT8, batch, TensorRT, CUDA Graphs; küçük çekirdekleri kaynaştır"}


def siniflandir(asama_ms, gpu_on=False):
    pay = {}
    for k, v in asama_ms.items():
        sinif = "GPU hesabı" if (gpu_on and k == "on_isleme") else SINIF[k]   # GPU'da çalışan ön işleme
        pay[sinif] = pay.get(sinif, 0.0) + v
    toplam = sum(pay.values())
    bas = max(pay, key=pay.get)
    return {k: v / toplam for k, v in pay.items()}, bas


def bolum8(hat):
    print("\n=== 8. Darboğaz sınıflandırma ve ilk müdahale ===")
    for ad, gpu_on in (("CPU ön işleme", False), ("GPU ön işleme", True)):
        for _ in range(20):
            hat.adim(ayrinti=True, gpu_on=gpu_on)
        top = {}
        for _ in range(200):
            z, _s = hat.adim(ayrinti=True, gpu_on=gpu_on)
            for k, v in z.items():
                top.setdefault(k, []).append(v)
        med = {k: float(np.median(v)) for k, v in top.items()}
        pay, bas = siniflandir(med, gpu_on)
        print(f"[{ad}] aşama medyanları (ms): " + ", ".join(f"{k}={v:.3f}" for k, v in med.items()))
        print("   paylar: " + ", ".join(f"{k} %{100 * v:.1f}" for k, v in pay.items()))
        print(f"   baskın: {bas} -> ilk müdahale: {MUDAHALE[bas]}")
    ta, tb = [], []
    for _ in range(500):                                        # ABAB: iki yol sırayla
        for liste, g in ((ta, False), (tb, True)):
            t0 = time.perf_counter()
            hat.adim(gpu_on=g)
            liste.append((time.perf_counter() - t0) * 1e3)
    a, b = ozet(ta), ozet(tb)
    ozet_yaz("uçtan uca CPU ön işleme", a)
    ozet_yaz("uçtan uca GPU ön işleme", b)
    # iki yolun girdisi aynı mı? (aynı JPEG, iki ön işleme)
    img = decode_jpeg(hat.jpegler[0])
    with torch.inference_mode():
        xc = on_isle_cpu(img).to(CIHAZ)
        xg = on_isle_gpu(img.to(CIHAZ), hat.ort_g, hat.ss_g)
    fark = (xc - xg).abs().max().item()
    print(f"CPU ve GPU ön işleme en büyük fark = {fark:.2e} (eşik 1e-3) ->", "GEÇTİ" if fark < 1e-3 else "KALDI")
    print(f"p50 hızlanma {a['p50'] / b['p50']:.2f} kat; p99 {a['p99']:.3f} -> {b['p99']:.3f} ms")
    return a, b


def ciz_olcum(s4):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].plot(range(1, 31), s4["ilk"], "o-", ms=3, color="#1f5fbf")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("çağrı sırası")
    ax[0].set_ylabel("gecikme (ms, log)")
    ax[0].set_title("Isınma: taze ResNet-50, B=1", fontsize=10)
    ax[0].grid(alpha=0.3)
    e = np.asarray(s4["e2e"])
    ax[1].hist(e, bins=80, color="#9aa4af")
    o = ozet(e)
    for ad, d, r in (("p50", o["p50"], "#1a7f37"), ("ort", o["ort"], "#7a3fb5"),
                     ("p95", o["p95"], "#c2571a"), ("p99", o["p99"], "#b3261e")):
        ax[1].axvline(d, color=r, lw=1.5, label=f"{ad} {d:.2f}")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("uçtan uca gecikme (ms)")
    ax[1].set_title("1000 istek, uçtan uca", fontsize=10)
    ax[1].legend(fontsize=8)
    ax[2].plot([b[1] for b in s4["batch"]], [b[3] for b in s4["batch"]], "o-", color="#c2571a")
    for b in s4["batch"]:
        ax[2].annotate(f"B={b[0]}", (b[1], b[3]), textcoords="offset points", xytext=(5, -10), fontsize=8)
    ax[2].set_xlabel("p50 gecikme (ms)")
    ax[2].set_ylabel("verim (görüntü/s)")
    ax[2].set_title("Batch: gecikme ve verim", fontsize=10)
    ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0005_olcum.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsys", action="store_true", help="yalnız nsys penceresini çalıştır")
    arg = ap.parse_args()
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    CIKTI.mkdir(exist_ok=True)
    model = torchvision.models.resnet50(weights=None).eval().to(CIHAZ)   # ağırlık değeri süreyi değiştirmez
    hat = Hat(model, jpeg_uret(16))
    if arg.nsys:
        nsys_kipi(hat)
        return
    bolum1()
    bolum2()
    bolum3()
    s4 = bolum4(model, hat)
    ciz_olcum(s4)
    bolum5(hat)
    bolum6(hat)
    tepe = torch.cuda.max_memory_allocated()            # bolum7 tepe sayacını sıfırlar; önce sakla
    bolum7(hat)
    bolum8(hat)
    tepe = max(tepe, torch.cuda.max_memory_allocated())
    print("\nnvidia-smi (sonda):", smi())
    print(f"tepe GPU belleği (bütün betik): {tepe / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
