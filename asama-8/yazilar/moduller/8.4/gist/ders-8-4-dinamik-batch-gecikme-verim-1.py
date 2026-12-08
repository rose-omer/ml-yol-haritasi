"""Ders 0020 — Toplu çıkarım ve dinamik batch.

Bölümler:
  1. Elle örnek: t(B) = t0 + c B tablosu, M/M/1 sayıları, dinamik batch olay izi (elle hesaplananla aynı).
  2. YOLO11n: ONNX Runtime CUDA ile ölçülen t(B); doğru uydurma (tüm B ve B >= 8); verim ve doyma.
  3. M/M/1: Lindley özyinelemesiyle benzetim ile W = 1/(mu - lambda) karşılaştırması.
  4. Varış süreci: Poisson ile N kameranın düzenli karelerinin toplamı (aynı kullanım oranı).
  5. Dinamik batch benzetimcisi: bekleme penceresi taraması (p50, p95, verim, ortalama batch); tercih edilen boyutlar.
  6. p95 bütçesi altında en büyük varış hızı (ikili arama) ve yapılandırma seçimi.
  7. Canlı asyncio planlayıcısı (gerçek GPU) ile benzetimcinin aynı varışlarda karşılaştırması.
  8. Değişken boyutlu girdi: dolgu (padding) maliyeti; hesap ve ölçüm.
  9. Şekiller (0020_tb_verim.png, 0020_p95_tarama.png, 0020_mm1.png).

Triton sunucusu bu makinede yok (Docker yok): planlayıcı sıfırdan yazıldı; config.pbtxt yalnız metindir.
GPU: çalıştırma araclar/gpu_calistir.py ile. Tohum sabit. Geçici dosyalar asama-8/.denetim/0020_*.
Çalıştırma:
  asama-8/.venv-gpu/Scripts/python.exe -X utf8 araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe -X utf8 asama-8/kod/0020_dinamik_batch.py > asama-8/kod/cikti/0020_cikti.txt
"""
import asyncio
import contextlib
import io
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
torch.manual_seed(0)
rng = np.random.default_rng(0)

KOD = Path(__file__).resolve().parent
KOK = KOD.parent
CIKTI = KOD / "cikti"
GECICI = KOK / ".denetim"
GECICI.mkdir(exist_ok=True)
CIKTI.mkdir(exist_ok=True)
YOLO_AG = KOK.parent / "asama-5/agirlik/ultralytics/yolo11n.pt"
ONNX = GECICI / "0020_yolo11n.onnx"
BUTCE_MS = 30.0          # p95 gecikme bütçesi (ms)
BMAX = 32


# ------------------------------------------------------------------ yardımcılar
def sessiz(f, *a, **k):
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon), contextlib.redirect_stderr(tampon):
        return f(*a, **k)


def pct(x, q):
    return float(np.percentile(x, q))


def simule(arr, bmax, gecikme, tfn, tercih=()):
    """Triton dinamik batch kuralının olay güdümlü benzetimi.

    arr: sıralı varış zamanları (s). gecikme: en eski isteğin kuyrukta bekleyebileceği süre (s).
    tfn(k): k'lı batch'in hesap süresi (s). tercih: tercih edilen batch boyutları (boş: yok).
    Sunucu serbest ve kuyruk dolu ise: batch bmax'a ya da bir tercih boyutuna ulaşınca hemen,
    yoksa en eski istek 'gecikme' kadar beklediğinde gider.
    Döner: (her isteğin uçtan uca gecikmesi, batch boyutları, bitiş zamanı).
    """
    n = len(arr)
    bitis = np.empty(n)
    boyut = []
    bas = 0
    serbest = 0.0
    tercih = sorted(tercih)
    while bas < n:
        t0 = max(serbest, arr[bas])
        son = arr[bas] + gecikme
        hedefler = [bmax] + [p for p in tercih if p < bmax]
        t_dolu = min((arr[bas + h - 1] if bas + h - 1 < n else np.inf) for h in hedefler)
        s = max(t0, min(t_dolu, son))
        gelen = np.searchsorted(arr, s, side="right") - bas
        k = min(bmax, gelen)
        if tercih:
            uygun = [p for p in tercih if p <= k]
            if uygun:
                k = max(uygun)
        d = s + tfn(k)
        bitis[bas:bas + k] = d
        boyut.append(k)
        bas += k
        serbest = d
    return bitis - arr, np.array(boyut), bitis[-1]


def poisson(lam, n):
    return np.cumsum(rng.exponential(1 / lam, n))


# ------------------------------------------------------------------ 1. elle örnek
print("=== 1. Elle örnek ===")
t0e, ce = 2.0, 0.5
print(f"t(B) = {t0e} + {ce} B  (ms)   doyma verimi 1/c = {1000 / ce:.0f} istek/s   B_yarı = t0/c = {t0e / ce:.0f}")
print(" B   t(B) ms   verim istek/s   doyma oranı   istek başına ms")
for B in (1, 2, 4, 8, 16, 32):
    t = t0e + ce * B
    v = 1000 * B / t
    print(f"{B:2d}   {t:6.2f}   {v:13.1f}   {v / (1000 / ce):11.3f}   {t / B:15.3f}")
mu = 100.0
print("\nM/M/1, mu = 100 istek/s:")
for lam in (50, 80, 90, 95, 99):
    print(f"  lambda={lam:3d}  rho={lam / mu:.2f}  W = 1/(mu-lambda) = {1000 / (mu - lam):7.1f} ms   Wq = rho/(mu-lambda) = {1000 * lam / mu / (mu - lam):7.1f} ms")

arr_e = np.array([0, 1, 2, 2.5, 7, 8, 20]) / 1000
gec_e, _, _ = simule(arr_e, 4, 0.003, lambda k: (2.0 + 0.5 * k) / 1000)
_, bs_e, _ = simule(arr_e, 4, 0.003, lambda k: (2.0 + 0.5 * k) / 1000)
print("\nDinamik batch izi: varış ms = [0, 1, 2, 2.5, 7, 8, 20], bmax=4, D=3 ms, t(B)=2+0,5B ms")
print("  batch boyutları:", bs_e.tolist(), "  gecikmeler ms:", [round(float(1000 * g), 2) for g in gec_e])
print("  elle: [4, 2, 1] ve [6.5, 5.5, 4.5, 4.0, 6.0, 5.0, 5.5]")

# ------------------------------------------------------------------ 2. t(B) ölçümü
print("\n=== 2. YOLO11n t(B): ONNX Runtime CUDA ===")
print("ort", ort.__version__, "| torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))
if not ONNX.exists():
    from ultralytics import YOLO
    yolo = YOLO(str(YOLO_AG)).model.float().eval()
    yolo.fuse(verbose=False)
    for p_ in yolo.parameters():
        p_.requires_grad_(False)
    yolo.model[-1].dynamic = True

    class Sarmal(nn.Module):
        def __init__(self, a):
            super().__init__()
            self.a = a

        def forward(self, x):
            o = self.a(x)
            return o[0] if isinstance(o, (tuple, list)) else o

    sar = Sarmal(yolo).eval()
    sessiz(torch.onnx.export, sar, (torch.randn(2, 3, 640, 640),), str(ONNX), dynamo=False, opset_version=17,
           input_names=["goruntu"], output_names=["cikti"],
           dynamic_axes={"goruntu": {0: "batch", 2: "h", 3: "w"}, "cikti": {0: "batch"}})
onnx.checker.check_model(str(ONNX))
print(f"ONNX: {ONNX.name}, {os.path.getsize(ONNX) / 2**20:.1f} MiB")
sess = ort.InferenceSession(str(ONNX), providers=[("CUDAExecutionProvider", {
    "gpu_mem_limit": 4 * 2**30, "cudnn_conv_algo_search": "HEURISTIC"})])
print("sağlayıcı:", sess.get_providers()[0])
GIRDI = torch.randn(BMAX, 3, 640, 640, device="cuda")
GIRDI_K = torch.randn(BMAX, 3, 320, 320, device="cuda")
ADI = sess.get_inputs()[0].name
CADI = sess.get_outputs()[0].name


def calistir(x):
    io_ = sess.io_binding()
    io_.bind_input(ADI, "cuda", 0, np.float32, tuple(x.shape), x.data_ptr())
    io_.bind_output(CADI, "cuda", 0)
    sess.run_with_iobinding(io_)


def olc(B, kaynak=GIRDI, n=100):
    x = kaynak[:B].contiguous()
    for _ in range(5):
        calistir(x)
    s = []
    for _ in range(n):
        a = time.perf_counter()
        calistir(x)
        s.append(time.perf_counter() - a)
    return np.array(s)


BLER = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
tmed = {}
print(" B   medyan ms   p95 ms   verim istek/s   istek başına ms")
for B in BLER:
    s = olc(B)
    tmed[B] = float(np.median(s))
    print(f"{B:2d}   {1000 * tmed[B]:9.3f}   {1000 * pct(s, 95):6.3f}   {B / tmed[B]:13.1f}   {1000 * tmed[B] / B:15.3f}")
Bs = np.array(BLER, float)
Ts = np.array([tmed[b] for b in BLER])


def uydur(maske):
    A = np.stack([np.ones(maske.sum()), Bs[maske]], 1)
    (a, b), *_ = np.linalg.lstsq(A, Ts[maske], rcond=None)
    tah = a + b * Bs[maske]
    r2 = 1 - ((Ts[maske] - tah) ** 2).sum() / ((Ts[maske] - Ts[maske].mean()) ** 2).sum()
    return a, b, r2


for ad, m in (("tüm B", Bs >= 1), ("B >= 8", Bs >= 8)):
    a, b, r2 = uydur(m)
    print(f"uydurma ({ad}): t0 = {1000 * a:.3f} ms, c = {1000 * b:.4f} ms/istek, R^2 = {r2:.5f}, "
          f"doyma verimi 1/c = {1 / b:.0f} istek/s, B_yarı = t0/c = {a / b:.1f}")
T0, C = uydur(Bs >= 8)[:2]
v1 = 1 / tmed[1]
vmax = BMAX / tmed[BMAX]
print(f"B=1 verimi {v1:.0f} istek/s; B=32 verimi {vmax:.0f} istek/s; oran {vmax / v1:.2f}")
print(f"B=1: istek başına GPU süresi {1000 * tmed[1]:.3f} ms; B=32: {1000 * tmed[32] / 32:.3f} ms")


def tfn(k):
    return float(np.interp(k, Bs, Ts))


# ------------------------------------------------------------------ 3. M/M/1
print("\n=== 3. M/M/1: benzetim ve W = 1/(mu - lambda) ===")
MU = 100.0
NM = 1_000_000
rhos = [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]
mm1 = []
print(" rho    W kuram ms   W benzetim ms   Wq kuram ms   Wq benzetim ms   L=lam*W kuram   fark %   p95 kuram ms   p95 benzetim ms")
for rho in rhos:
    lam = rho * MU
    A = rng.exponential(1 / lam, NM)
    S = rng.exponential(1 / MU, NM)
    bek = np.empty(NM)
    w = 0.0
    for i in range(NM):                       # Lindley: W_{n+1} = max(0, W_n + S_n - A_{n+1})
        bek[i] = w
        w = w + S[i] - A[i]
        if w < 0:
            w = 0.0
    at = NM // 10
    wq = bek[at:].mean()
    soj = bek[at:] + S[at:]
    wb = soj.mean()
    kw = 1000 / (MU - lam)
    kq = 1000 * rho / (MU - lam)
    mm1.append((rho, kw, 1000 * wb))
    print(f"{rho:4.2f}   {kw:10.2f}   {1000 * wb:13.2f}   {kq:11.2f}   {1000 * wq:14.2f}   {lam * kw / 1000:13.3f}   {100 * (1000 * wb - kw) / kw:+6.1f}   "
          f"{np.log(20) * kw:12.2f}   {1000 * pct(soj, 95):15.2f}")

# ------------------------------------------------------------------ 4. varış süreci
print("\n=== 4. Varış süreci: Poisson ve N kamera (kullanım oranı 0,8, B=1, sabit hizmet süresi) ===")
t1 = tmed[1]
lam4 = 0.8 / t1
NA = 20_000
DENEME = 30
print(f"hizmet süresi t(1) = {1000 * t1:.3f} ms, lambda = {lam4:.0f} istek/s (rho = 0,80); her satır {DENEME} bağımsız kamera fazı çekilişinin ortalaması (± standart sapma)")
print("  süreç          değişim katsayısı   ortalama bekleme ms (± sd)   p95 gecikme ms (± sd)")


def kamera_varis(N):
    fps = lam4 / N
    faz = rng.uniform(0, 1 / fps, N)
    adet = NA // N + 1
    z = (faz[:, None] + np.arange(adet)[None, :] / fps).ravel()
    z.sort()
    return z[:NA]


for ad, uret in [("Poisson", lambda N: poisson(lam4, NA))] + [(f"{N:2d} kamera", (lambda N_: (lambda _: kamera_varis(N_)))(N)) for N in (1, 2, 4, 16, 64)]:
    cv, bk, p95 = [], [], []
    for _ in range(DENEME):
        a = uret(None)
        g, _, _ = simule(a, 1, 0.0, lambda k: t1)
        ara = np.diff(a)
        cv.append(ara.std() / ara.mean())
        bk.append(1000 * (g.mean() - t1))
        p95.append(1000 * pct(g, 95))
    print(f"  {ad:12s}   {np.mean(cv):17.3f}   {np.mean(bk):12.3f} ± {np.std(bk):6.3f}        {np.mean(p95):12.3f} ± {np.std(p95):6.3f}")

# ------------------------------------------------------------------ 5. dinamik batch taraması
print("\n=== 5. Dinamik batch benzetimi: bekleme penceresi taraması ===")
mu1 = 1 / tmed[1]
muB = BMAX / tmed[BMAX]
print(f"t(1) tabanlı hizmet hızı mu1 = {mu1:.0f} istek/s; B=32 doyma hızı = {muB:.0f} istek/s")
NS = 60_000
LAMS = [0.5 * mu1, 1.5 * mu1, 3.0 * mu1, 5.0 * mu1]
DLER = [0.0, 0.5e-3, 1e-3, 2e-3, 4e-3, 8e-3]
tarama = {}
for lam in LAMS:
    a = poisson(lam, NS)
    print(f"\nlambda = {lam:.0f} istek/s (= {lam / mu1:.1f} x mu1), Poisson, bmax = {BMAX}")
    print("  D ms    p50 ms    p95 ms    verim istek/s   ort. batch   en büyük batch")
    for D in DLER:
        g, bs_, bit = simule(a, BMAX, D, tfn)
        ver = NS / (bit - a[0])
        tarama[(lam, D)] = (pct(g, 50), pct(g, 95), ver, bs_.mean())
        print(f"  {1000 * D:4.1f}   {1000 * pct(g, 50):8.2f}  {1000 * pct(g, 95):8.2f}  {ver:13.1f}   {bs_.mean():10.2f}   {bs_.max():14d}")
print("\nD = 0 için sabit nokta: B_{n+1} = max(1, lambda t(B_n)); t ölçülen eğriden; çözümlü formül B* = lambda t0 / (1 - lambda c) (B >= 8 uydurması):")
for lam in LAMS:
    ortb = tarama[(lam, 0.0)][3]
    bn = 1.0
    for _ in range(200):
        bn = min(float(BMAX), max(1.0, lam * tfn(bn)))
    cozum = f"{lam * T0 / (1 - lam * C):6.2f}" if lam * C < 1 else " yok  "
    print(f"  lambda = {lam:4.0f}: sayısal sabit nokta {bn:6.2f}   çözümlü B* {cozum}   benzetimde ortalama batch {ortb:6.2f}")
g1, bs1, bit1 = simule(poisson(mu1 * 0.5, NS), 1, 0.0, tfn)
print(f"\nbatch kapalı (bmax=1) lambda = 0,5 x mu1: p50 {1000 * pct(g1, 50):.2f} ms, p95 {1000 * pct(g1, 95):.2f} ms")

print("\nTercih edilen boyutlar (lambda = 5 x mu1, D = 4 ms, bmax = 32):")
a = poisson(5.0 * mu1, NS)
for ad, tr in (("yok", ()), ("{8}", (8,)), ("{4, 16}", (4, 16)), ("{16}", (16,))):
    g, bs_, bit = simule(a, BMAX, 4e-3, tfn, tercih=tr)
    print(f"  tercih {ad:8s}  p50 {1000 * pct(g, 50):7.2f} ms  p95 {1000 * pct(g, 95):7.2f} ms  ort. batch {bs_.mean():5.2f}  verim {NS / (bit - a[0]):8.1f}")

# ------------------------------------------------------------------ 6. p95 bütçesi
print(f"\n=== 6. p95 <= {BUTCE_MS:.0f} ms bütçesinde en büyük varış hızı ===")
NB = 40_000
tohum_a = rng.exponential(1.0, NB)      # birim hızlı aralıklar: lambda ile ölçeklenir (aynı rastgelelik)


def p95_lam(lam, bmax, D):
    a = np.cumsum(tohum_a / lam)
    g, _, _ = simule(a, bmax, D, tfn)
    return pct(g, 95)


def en_buyuk_lam(bmax, D):
    lo, hi = 1.0, 3 * muB
    if p95_lam(lo, bmax, D) > BUTCE_MS / 1000:
        return 0.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if p95_lam(mid, bmax, D) <= BUTCE_MS / 1000:
            lo = mid
        else:
            hi = mid
    return lo


print("  bmax   D ms   en büyük lambda (istek/s)   o hızda p95 ms")
sonuc6 = {}
for bmax in (1, 4, 8, 16, 32):
    for D in (0.0, 2e-3, 5e-3, 10e-3):
        if bmax == 1 and D > 0:
            continue
        L = en_buyuk_lam(bmax, D)
        sonuc6[(bmax, D)] = L
        print(f"  {bmax:4d}   {1000 * D:4.1f}   {L:24.1f}   {1000 * p95_lam(max(L, 1.0), bmax, D):13.2f}")
(eb, ed), el = max(sonuc6.items(), key=lambda kv: kv[1])
print(f"en iyi: bmax = {eb}, D = {1000 * ed:.1f} ms, lambda = {el:.0f} istek/s; batch kapalı: {sonuc6[(1, 0.0)]:.0f} istek/s; oran {el / sonuc6[(1, 0.0)]:.2f}")

# ------------------------------------------------------------------ 7. canlı asyncio planlayıcı
print("\n=== 7. Canlı asyncio planlayıcısı (gerçek GPU) ve benzetim: aynı varışlar ===")
sl = []
for _ in range(50):
    a = time.perf_counter()
    asyncio.run(asyncio.sleep(0.001))
    sl.append(time.perf_counter() - a)
print(f"asyncio.sleep(1 ms) gerçek süre: medyan {1000 * np.median(sl):.2f} ms, en büyük {1000 * max(sl):.2f} ms (Windows zamanlayıcı çözünürlüğü; bu yüzden planlayıcı döngüsü sleep(0) ile yoklar)")


def calistir_olcu(x):
    a = time.perf_counter()
    calistir(x)
    return time.perf_counter() - a


async def canli(varis, bmax, D):
    kuyruk = asyncio.Queue()
    gec = []
    boyut = []
    olcum = []
    bitti = asyncio.Event()
    yur = asyncio.get_running_loop()
    ilk = time.perf_counter() + 0.05

    async def uretici():
        i = 0
        n = len(varis)
        while i < n:
            simdi = time.perf_counter() - ilk
            while i < n and varis[i] <= simdi:
                kuyruk.put_nowait(ilk + varis[i])          # zamanlanmış varış: ölçüm eksik saymaz
                i += 1
            await asyncio.sleep(0)
        bitti.set()

    async def isci():
        ek = []
        yapilan = 0
        while yapilan < len(varis):
            while not kuyruk.empty():
                ek.append(kuyruk.get_nowait())
            if not ek:
                await asyncio.sleep(0)
                continue
            while True:
                while not kuyruk.empty():
                    ek.append(kuyruk.get_nowait())
                if len(ek) >= bmax or time.perf_counter() >= ek[0] + D:
                    break
                await asyncio.sleep(0)
            k = min(len(ek), bmax)
            grup = ek[:k]
            del ek[:k]
            ta_ = time.perf_counter()
            ic = await yur.run_in_executor(None, calistir_olcu, GIRDI[:k])
            t = time.perf_counter()
            olcum.append((k, ic, t - ta_))
            gec.extend(t - z for z in grup)
            boyut.append(k)
            yapilan += k

    await asyncio.gather(uretici(), isci())
    return np.array(gec), np.array(boyut), np.array(olcum)


sys.setswitchinterval(1e-4)           # yoklayan döngü GIL'i 5 ms tutmasın; iş parçacığı dönüşünü geciktirmesin
for k_ in range(1, BMAX + 1):         # her batch boyutunu ısıt: ilk çağrı yeni şekil için plan ve bellek kurar
    for _ in range(3):
        calistir(GIRDI[:k_])
print("  lambda x mu1  bmax  D ms |  canlı p50  p95  ort. batch | ölçülen batch süresi / t(k) | benzetim p50  p95  ort. batch | kalibre benzetim p50  p95")
canli_sonuc = []
NC = 3000
for kat, bmax, D in [(0.5, 1, 0.0), (1.5, 32, 0.0), (1.5, 32, 2e-3), (3.0, 32, 2e-3), (3.0, 32, 8e-3), (5.0, 32, 0.0)]:
    lam = kat * mu1
    var = np.cumsum(rng.exponential(1 / lam, NC))
    gc, bc, ol = asyncio.run(canli(var, bmax, D))
    gs, bsim, _ = simule(var, bmax, D, tfn)
    r_ic = ol[:, 1].sum() / sum(tfn(k) for k in ol[:, 0])       # iş parçacığı içi süre / t(k)
    r_dis = ol[:, 2].sum() / sum(tfn(k) for k in ol[:, 0])      # await süresi / t(k)
    gk, bk_, _ = simule(var, bmax, D, lambda k: r_dis * tfn(k))
    canli_sonuc.append((kat, bmax, D, pct(gc, 50), pct(gc, 95), pct(gs, 50), pct(gs, 95)))
    print(f"  {kat:10.1f}  {bmax:4d}  {1000 * D:3.0f} | {1000 * pct(gc, 50):9.2f}  {1000 * pct(gc, 95):6.2f}  {bc.mean():6.2f} | "
          f"iç {r_ic:5.2f}, dış {r_dis:5.2f} | {1000 * pct(gs, 50):10.2f}  {1000 * pct(gs, 95):6.2f}  {bsim.mean():6.2f} | {1000 * pct(gk, 50):15.2f}  {1000 * pct(gk, 95):6.2f}")

# ------------------------------------------------------------------ 8. dolgu
print("\n=== 8. Değişken boyutlu girdi: dolgu maliyeti ===")
boylar = np.array([(320, 320), (480, 480), (640, 640)])
olas = np.array([0.5, 0.25, 0.25])
BATCH = 8
kayip_rastgele, kayip_sirali = [], []
for _ in range(2000):
    idx = rng.choice(3, size=64, p=olas)
    alan = np.array([boylar[i, 0] * boylar[i, 1] for i in idx], float)
    for sira, kay in ((False, kayip_rastgele), (True, kayip_sirali)):
        a_ = np.sort(alan) if sira else alan
        tam = 0.0
        yararli = 0.0
        for j in range(0, 64, BATCH):
            g = a_[j:j + BATCH]
            tam += g.max() * len(g)
            yararli += g.sum()
        kay.append(1 - yararli / tam)
print(f"boyut karışımı: 320x320 %50, 480x480 %25, 640x640 %25; batch = {BATCH}; her denemede 64 istek, 2000 deneme")
print(f"beklenen dolgu israfı (alan oranı): geliş sırasında {100 * np.mean(kayip_rastgele):.1f}%, boyuta göre gruplanınca {100 * np.mean(kayip_sirali):.1f}%")
print("ölçüm (8 istek: 4 adet 320x320 + 4 adet 640x640):")
ta = [olc(8, GIRDI), olc(4, GIRDI_K), olc(4, GIRDI)]
t_dolgu = float(np.median(ta[0]))
t_grup = float(np.median(ta[1]) + np.median(ta[2]))
print(f"  hepsi 640x640'a doldurulup tek batch (B=8): {1000 * t_dolgu:.3f} ms")
print(f"  boyuta göre iki batch (4 x 320 + 4 x 640):  {1000 * t_grup:.3f} ms  (4x320: {1000 * np.median(ta[1]):.3f}, 4x640: {1000 * np.median(ta[2]):.3f})")
for Bq in (8, 32):
    t640, t320 = float(np.median(olc(Bq, GIRDI))), float(np.median(olc(Bq, GIRDI_K)))
    print(f"  B={Bq:2d}: t(640x640) = {1000 * t640:.3f} ms, t(320x320) = {1000 * t320:.3f} ms, oran {t640 / t320:.2f}  (alan oranı 4,00)")
t32a = float(np.median(olc(32, GIRDI)))
t16a, t16b = float(np.median(olc(16, GIRDI))), float(np.median(olc(16, GIRDI_K)))
print(f"  32 istek (16 x 320 + 16 x 640): hepsi 640'a doldurulur, tek batch {1000 * t32a:.3f} ms; iki kovaya ayrılır {1000 * (t16a + t16b):.3f} ms (16x640: {1000 * t16a:.3f}, 16x320: {1000 * t16b:.3f})")
print(f"  hesap israfı kuramı: dolguda 4x320 parçası 4 kat fazla alan taşır; 8x640x640 = 3 276 800 piksel, yararlı = 4x640x640 + 4x320x320 = 2 048 000 piksel, israf %{100 * (1 - 2048000 / 3276800):.1f}")

# ------------------------------------------------------------------ 9. şekiller
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(Bs, 1000 * Ts, "o-", label="ölçülen t(B)")
ax[0].plot(Bs, 1000 * (T0 + C * Bs), "--", label="doğru uydurma (B ≥ 8)")
ax[0].set_xlabel("batch boyutu B")
ax[0].set_ylabel("t(B) (ms)")
ax[0].legend()
ax[0].grid(alpha=.3)
ax[1].plot(Bs, Bs / Ts, "o-", color="tab:green")
ax[1].axhline(1 / C, ls=":", color="gray", label="1/c")
ax[1].set_xlabel("batch boyutu B")
ax[1].set_ylabel("verim (istek/s)")
ax[1].legend()
ax[1].grid(alpha=.3)
fig.suptitle("YOLO11n, ONNX Runtime CUDA, 640x640: t(B) ve verim")
fig.tight_layout()
fig.savefig(CIKTI / "0020_tb_verim.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for lam in LAMS:
    ax[0].plot([1000 * D for D in DLER], [1000 * tarama[(lam, D)][1] for D in DLER], "o-", label=f"λ = {lam / mu1:.1f} μ1")
ax[0].set_yscale("log")
ax[0].set_xlabel("bekleme penceresi D (ms)")
ax[0].set_ylabel("p95 gecikme (ms)")
ax[0].legend()
ax[0].grid(alpha=.3, which="both")
for lam in LAMS:
    ax[1].plot([1000 * D for D in DLER], [tarama[(lam, D)][2] for D in DLER], "o-", label=f"λ = {lam / mu1:.1f} μ1")
ax[1].set_xlabel("bekleme penceresi D (ms)")
ax[1].set_ylabel("verim (istek/s)")
ax[1].legend()
ax[1].grid(alpha=.3)
fig.suptitle("Dinamik batch benzetimi (bmax = 32, Poisson varış)")
fig.tight_layout()
fig.savefig(CIKTI / "0020_p95_tarama.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
rr = np.linspace(0.05, 0.97, 200)
ax.plot(rr, 1000 / (MU * (1 - rr)), label="W = 1/(μ-λ)")
ax.plot([m[0] for m in mm1], [m[2] for m in mm1], "o", label="benzetim")
ax.set_yscale("log")
ax.set_xlabel("kullanım oranı ρ")
ax.set_ylabel("ortalama gecikme (ms), μ = 100/s")
ax.legend()
ax.grid(alpha=.3, which="both")
fig.tight_layout()
fig.savefig(CIKTI / "0020_mm1.png", dpi=130)
plt.close(fig)
print("\nPNG: 0020_tb_verim.png 0020_p95_tarama.png 0020_mm1.png")
sb, st = torch.cuda.mem_get_info()
print(f"GPU kullanılan (bütün süreçler, bitişte): {(st - sb) / 2**20:.0f} MiB; torch tepe: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
