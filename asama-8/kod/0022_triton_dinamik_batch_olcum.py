"""Ders 0022 — Proje: Triton'da dinamik batch ölçümü.

Triton sunucusu ve perf_analyzer bu makinede yok (Docker yok). Betik:
  1. Elle örnek: kapalı döngüde batch kapalı/açık, D = 0 ve D > 0 (t(B) = 2 + 0,5 B ms).
  2. Ders 0020 ve 0021 kodunu İÇE AKTARIR (ast ile yalnız işlevleri alır; betikler çalıştırılmaz):
       0021: simule_kapali, canli_kapali, ozet, calistir, yeni_oturum, pct, CONFIG_ORT, PERF_KOMUT
       0020: simule (açık döngü; kapalı döngüyle özdeşlik denetimi), poisson
  3. t(B): 1 örnek ve 2 örnek (aynı anda çalışan) ONNX Runtime CUDA oturumu.
  4. Deney planı: 8 yapılandırma = {batch kapalı} x {1, 2 örnek} + {açık, D = 0, 2, 8 ms} x {1, 2 örnek};
     her biri için eşzamanlılık C = 1..64 taraması (perf_analyzer'ın kapalı döngü kipi). config.pbtxt ve
     perf_analyzer komutları yalnız metindir (ÇALIŞTIRILMADI).
  5. Canlı ölçüm (asyncio planlayıcısı + gerçek GPU): p50, p95, p99, istek/s, ortalama batch,
     kuyruk/toplam süre oranı, GPU kullanımı (NVML, tüm cihaz) ve hesap doluluğu.
  6. CSV (perf_analyzer -f sütun adlarıyla) ve geri okuma denetimi.
  7. Benzetim karşılaştırması: Ders 0020 kuralı, (a) yalnız ölçülen t(B) ile, (b) canlı koşudan kalibre t(B) ile.
  8. p95 <= 50 ms bütçesinde en iyi yapılandırma ve tekrarlanabilirlik (3 tekrar) ve aynı kuralın iki adla 5 koşusu (gürültü).
  9. Şekiller: 0022_tarama.png, 0022_batch_boyutu.png, 0022_benzetim.png.
Çalıştırma (cwd = ml-yol-haritasi):
  asama-8/.venv-gpu/Scripts/python.exe -X utf8 araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe -X utf8 asama-8/kod/0022_triton_dinamik_batch_olcum.py > asama-8/kod/cikti/0022_cikti.txt
"""
import ast
import asyncio
import csv
import gc
import io
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import warnings
from collections import deque
from heapq import heappop, heappush
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import pynvml
    pynvml.nvmlInit()
    NVML = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    NVML = None

warnings.filterwarnings("ignore")
torch.manual_seed(0)
np.random.seed(0)

KOD = Path(__file__).resolve().parent
KOK = KOD.parent                                        # asama-8
CIKTI = KOD / "cikti"
GECICI = KOK / ".denetim" / "0022_yap"
DEPO = GECICI / "model_repo"
ONNX_KAYNAK = KOK / ".denetim" / "0020_yolo11n.onnx"    # Ders 0020 dışa aktarması
(DEPO / "yolo11n" / "1").mkdir(parents=True, exist_ok=True)
CIKTI.mkdir(exist_ok=True)
if not (DEPO / "yolo11n/1/model.onnx").exists():
    shutil.copy(ONNX_KAYNAK, DEPO / "yolo11n/1/model.onnx")
YAZ = print
BMAX = 16
BUTCE_MS = 50.0
CS = [1, 2, 4, 8, 16, 32, 64]
BLER = [1, 2, 3, 4, 6, 8, 12, 16]
SURE, ATLA = 2.6, 0.6                                   # saniye: koşu süresi, ısınma payı


# ------------------------------------------------------------------ önceki derslerin kodunu içe aktar
def ice_aktar(yol, adlar, ns):
    """Betiği çalıştırmadan yalnız adı verilen işlev ve sabitleri alır (üst düzey FunctionDef/Assign)."""
    agac = ast.parse(Path(yol).read_text(encoding="utf-8"))
    secilen = []
    for n in agac.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in adlar:
            secilen.append(n)
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in adlar for t in n.targets):
            secilen.append(n)
    bulunan = {n.name if hasattr(n, "name") else n.targets[0].id for n in secilen}
    eksik = set(adlar) - bulunan
    assert not eksik, f"{yol}: bulunamadı {eksik}"
    exec(compile(ast.Module(secilen, []), str(yol), "exec"), ns)


# model tensör adları (0021 de ONNX grafiğinden okur)
import onnx
_m = onnx.load(str(DEPO / "yolo11n/1/model.onnx"))
ADI, CADI = _m.graph.input[0].name, _m.graph.output[0].name
GIRDI = torch.randn(BMAX, 3, 640, 640, device="cuda")
NS = dict(np=np, asyncio=asyncio, time=time, deque=deque, ort=ort, DEPO=DEPO, GIRDI=GIRDI, ADI=ADI, CADI=CADI,
          BMAX=BMAX, YAZ=lambda *a, **k: None)
ice_aktar(KOD / "0021_triton_model_sunumu.py",
          ["pct", "simule_kapali", "calistir", "yeni_oturum", "canli_kapali", "ozet", "CONFIG_ORT", "PERF_KOMUT"], NS)
NS["SESS"] = NS["yeni_oturum"]()
ice_aktar(KOD / "0020_dinamik_batch.py", ["pct", "simule", "poisson"], NS)
pct, simule_kapali, calistir, yeni_oturum = NS["pct"], NS["simule_kapali"], NS["calistir"], NS["yeni_oturum"]
canli_kapali, SESS, simule_acik = NS["canli_kapali"], NS["SESS"], NS["simule"]
NS["rng"] = np.random.default_rng(0)
sys.setswitchinterval(1e-4)


# ------------------------------------------------------------------ yeni benzetimci: n örnek, kapalı döngü
def simule_kapali_n(C, bmax, D, tfn, n_ornek, parti=6000):
    """Ders 0020 kuralı, kapalı döngü, n örnek: boşalan örnek kuyruk >= bmax ise hemen, değilse en eski
    istek D bekleyince bir batch alır. Tamamlanan istek aynı anda yeni istek olarak kuyruğa girer.
    Döner: (gecikme dizisi, batch boyutları, son bitiş)."""
    q = deque([0.0] * C)
    bos = list(range(n_ornek))
    olay = []
    t, son, nb = 0.0, 0.0, 0
    gec, boyut = [], []
    while nb < parti:
        while bos and q and (len(q) >= bmax or t >= q[0] + D):
            k = min(bmax, len(q))
            j = bos.pop(0)
            grup = [q.popleft() for _ in range(k)]
            heappush(olay, (t + tfn(k), j, grup))
            boyut.append(k)
            nb += 1
        aday = []
        if olay:
            aday.append(olay[0][0])
        if bos and q:
            aday.append(q[0] + D)
        t = min(aday)
        while olay and olay[0][0] <= t:
            d, j, grup = heappop(olay)
            gec.extend(d - a for a in grup)
            q.extend([d] * len(grup))
            bos.append(j)
            son = d
    return np.array(gec), np.array(boyut), son


# ------------------------------------------------------------------ 1. elle örnek
YAZ("=== 1. Elle örnek: kapalı döngü, t(B) = 2 + 0,5 B ms, B_max = 4 ===")
te = lambda k: (2.0 + 0.5 * k) / 1000
YAZ(" C   batch    D ms   örnek   batch boyutu   gecikme ms   istek/s   kuyruk/toplam   C/istek-s (Little) ms")
for C, bm, D, n_ in [(8, 1, 0.0, 1), (8, 4, 0.0, 1), (3, 4, 0.0, 1), (3, 4, 2.0, 1), (8, 1, 0.0, 2), (8, 4, 0.0, 2)]:
    g, b, f = simule_kapali_n(C, bm, D / 1000, te, n_, parti=2000)
    X = len(g) / f
    ort_g = float(g.mean())
    kuy = 1 - te(b[-1]) / ort_g                      # tek boyutlu batch: toplam = kuyruk + hesap
    YAZ(f"{C:2d}   {'açık ' if bm > 1 else 'kapalı'}   {D:4.1f}   {n_:5d}   {b[-1]:12d}   {1000 * ort_g:10.2f}   {X:7.1f}   {kuy:13.3f}   {1000 * C / X:21.2f}")
YAZ("elle: C=8 kapalı: t=2,5 ms, X=400, R=C/X=20 ms, kuyruk 1-1/8=0,875; C=8 açık (batch 4): t=4 ms, X=1000, R=8 ms, kuyruk 1-4/8=0,5;")
YAZ("      C=3 D=0: batch 3, t=3,5 ms, X=857,1; C=3 D=2: döngü 2+3,5=5,5 ms, X=545,5, kuyruk 2/5,5=0,364;")
YAZ("      2 örnek, C=8 kapalı: X=2/2,5 ms=800, R=10 ms, kuyruk 1-2/8=0,75; 2 örnek, C=8, B_max=4: X=2x4/4 ms=2000, R=4 ms, kuyruk 0 (C = n B_max)")
g1, b1, f1 = simule_kapali(6, 4, 0.002, te, 3000)
g2, b2, f2 = simule_kapali_n(6, 4, 0.002, te, 1, 3000)
YAZ(f"özdeşlik: simule_kapali (0021) ve simule_kapali_n (n=1): p95 {1000 * pct(g1, 95):.3f} / {1000 * pct(g2, 95):.3f} ms, istek/s {len(g1) / f1:.2f} / {len(g2) / f2:.2f}")
ac = simule_acik(np.arange(1, 2001) * 0.01, 1, 0.0, lambda k: 0.004)
YAZ(f"içe aktarılan 0020 simule (açık döngü, sınama): her 10 ms'de bir varış, hizmet 4 ms -> gecikme {1000 * pct(ac[0], 50):.2f} ms (beklenen 4,00)")

# ------------------------------------------------------------------ 2. ortam
YAZ("\n=== 2. Ortam ===")
if NVML:
    surucu = pynvml.nvmlSystemGetDriverVersion()
    surucu = surucu.decode() if isinstance(surucu, bytes) else surucu
    ad_gpu = pynvml.nvmlDeviceGetName(NVML)
    ad_gpu = ad_gpu.decode() if isinstance(ad_gpu, bytes) else ad_gpu
else:
    surucu, ad_gpu = "?", torch.cuda.get_device_name(0)
YAZ(f"GPU {ad_gpu} | sürücü {surucu} | Python {platform.python_version()} | torch {torch.__version__} | onnx {onnx.__version__} | "
    f"onnxruntime {ort.__version__} | {platform.system()} {platform.release()} | sağlayıcı {SESS.get_providers()[0]}")
YAZ(f"Triton: yok (Docker yok); perf_analyzer: {'var' if shutil.which('perf_analyzer') else 'yok'}; model: YOLO11n FP32 640x640 ONNX, B_max = {BMAX}")


class GpuOrnek(threading.Thread):
    """NVML ile tüm cihazın kullanımını ve belleğini 0,1 s aralıkla örnekler."""

    def __init__(self):
        super().__init__(daemon=True)
        self.dur = False
        self.kayit = []

    def run(self):
        while not self.dur:
            if NVML:
                u = pynvml.nvmlDeviceGetUtilizationRates(NVML).gpu
                m = pynvml.nvmlDeviceGetMemoryInfo(NVML).used
                self.kayit.append((time.perf_counter(), u, m))
            time.sleep(0.1)

    def ortalama(self, a, b):
        s = [u for t, u, m in self.kayit if a <= t <= b]
        return float(np.mean(s)) if s else float("nan")


ornekci = GpuOrnek()
ornekci.start()
time.sleep(3.0)
taban = [(u, m) for t, u, m in ornekci.kayit]
YAZ(f"taban (bizim yük yok, 3 s): GPU kullanımı ortalama {np.mean([u for u, m in taban]):.1f} %, en küçük {min(u for u, m in taban)} %, "
    f"en büyük {max(u for u, m in taban)} %; kullanılan bellek {np.mean([m for u, m in taban]) / 2**30:.2f} GiB (canlı uygulama dahil)")
TABAN_BELLEK = max(m for u, m in taban)

# ------------------------------------------------------------------ 3. t(B): 1 ve 2 örnek
YAZ("\n=== 3. t(B): ONNX Runtime CUDA, 1 örnek ve 2 örnek aynı anda ===")
for k_ in range(1, BMAX + 1):
    for _ in range(2):
        calistir(SESS, GIRDI[:k_])
SESS2 = yeni_oturum()
for k_ in range(1, BMAX + 1):
    for _ in range(2):
        calistir(SESS2, GIRDI[:k_])


def t_olc(B, n_ornek, sure=0.7):
    oturum = [SESS, SESS2][:n_ornek]
    x = GIRDI[:B].contiguous()
    sonuc = [[] for _ in oturum]
    bitis = time.perf_counter() + sure

    def is_(j):
        while time.perf_counter() < bitis:
            a = time.perf_counter()
            calistir(oturum[j], x)
            sonuc[j].append(time.perf_counter() - a)

    ipler = [threading.Thread(target=is_, args=(j,)) for j in range(n_ornek)]
    for p in ipler:
        p.start()
    for p in ipler:
        p.join()
    return np.concatenate([np.array(s[3:]) for s in sonuc])


T1 = {B: float(np.median(t_olc(B, 1))) for B in BLER}
T2 = {B: float(np.median(t_olc(B, 2))) for B in BLER}
YAZ(" B   t1 medyan ms   t1 istek/s   t2 (iki örnek aynı anda) ms   iki örnek toplam istek/s   t2/t1")
for B in BLER:
    YAZ(f"{B:2d}   {1000 * T1[B]:12.3f}   {B / T1[B]:10.1f}   {1000 * T2[B]:27.3f}   {2 * B / T2[B]:24.1f}   {T2[B] / T1[B]:5.2f}")
Bs = np.array(BLER, float)


def tfn_ham(ni):
    Ts = np.array([(T1 if ni == 1 else T2)[b] for b in BLER])
    return lambda k: float(np.interp(k, Bs, Ts))


# ------------------------------------------------------------------ 4. deney planı ve config.pbtxt (yalnız metin)
YAZ("\n=== 4. Deney planı ===")
YAPI = []                                               # (ad, bmax, D s, örnek)
for ni in (1, 2):
    YAPI.append((f"kapalı/{ni}ö", 1, 0.0, ni))
for D in (0.0, 2e-3, 8e-3):
    for ni in (1, 2):
        YAPI.append((f"açık D={1000 * D:g}/{ni}ö", BMAX, D, ni))
YAZ("yapılandırma           dynamic_batching   max_queue_delay_microseconds   instance_group count")
for ad, bm, D, ni in YAPI:
    YAZ(f"{ad:20s}  {'yok' if bm == 1 else 'var':16s}   {'-' if bm == 1 else int(D * 1e6):28}   {ni:3d}")


def config_pbtxt(dinamik, D_us, ornek):
    """0021'deki yolo11n config.pbtxt metninden türetir (örnek sayısı, dinamik batch bloğu)."""
    c = re.sub(r"count: \d+", f"count: {ornek}", NS["CONFIG_ORT"])
    c = re.sub(r"dynamic_batching \{[^}]*\}\n",
               f"dynamic_batching {{ max_queue_delay_microseconds: {D_us} }}\n" if dinamik else "", c)
    return c


YAZ("\nconfig.pbtxt (yalnız metin; Triton ÇALIŞTIRILMADI) — açık, D = 2 ms, 2 örnek:")
YAZ(config_pbtxt(True, 2000, 2).rstrip())
YAZ("config.pbtxt — kapalı, 1 örnek: dynamic_batching bloğu yok; farkı:",
    "dynamic_batching" in config_pbtxt(False, 0, 1) and "VAR (hata)" or "blok yok (doğru)")
PA_TEK = ("perf_analyzer -m yolo11n -u localhost:8100 -i http --shape goruntu:3,640,640 "
          "--concurrency-range {C}:{C} --measurement-interval 5000 --percentile=95 -f {csv}")
YAZ("sunucu (ÇALIŞTIRILMADI): tritonserver --model-repository=/modeller --http-port=8100 --grpc-port=8101 --metrics-port=8102")
YAZ("istemci (ÇALIŞTIRILMADI, C başına bir çağrı):", PA_TEK.format(C="<C>", csv="tarama_<C>.csv"))
PA_SUTUN = ["Concurrency", "Inferences/Second", "Server Queue", "Server Compute Infer", "p50 latency", "p95 latency", "p99 latency"]


def perf_analyzer_tarama(cs, csv_yol, model_url="localhost:8100"):
    """Gerçek perf_analyzer ile C taraması; her C için -f CSV'sini okuyup tek dosyada birleştirir.
    Bu makinede perf_analyzer yok: çağrılırsa FileNotFoundError yerine açık ileti verir."""
    if shutil.which("perf_analyzer") is None:
        YAZ("perf_analyzer bulunamadı: ÇALIŞTIRILMADI")
        return None
    satir = []
    for C in cs:
        gecici = Path(csv_yol).with_name(f"{Path(csv_yol).stem}_{C}.csv")
        komut = PA_TEK.format(C=C, csv=gecici).replace("localhost:8100", model_url).split()
        subprocess.run(komut, check=True, capture_output=True)
        satir.extend(pa_csv_oku(gecici.read_text(encoding="utf-8")))
    return satir


def pa_csv_oku(metin):
    """perf_analyzer -f CSV'sini sözlük listesine çevirir (sütun adları Triton belgesindeki adlardır)."""
    return [{k: float(v) for k, v in s.items() if v not in ("", None)} for s in csv.DictReader(io.StringIO(metin))]


perf_analyzer_tarama(CS, GECICI / "pa.csv")

# ------------------------------------------------------------------ 5. canlı tarama
YAZ(f"\n=== 5. Canlı tarama: kapalı döngü, C = {CS[0]}..{CS[-1]}, B_max = {BMAX}, koşu {SURE} s (ısınma {ATLA} s atılır) ===")
YAZ("her nokta tek koşu; GPU kullanımı NVML'den, tüm cihaz (canlı uygulama dahil); hesap doluluğu = batch hesap sürelerinin toplamı / pencere / örnek sayısı")
SATIR = []                                              # her nokta için sözlük
KAYIT = {}                                              # (ad, C) -> canlı kayıt dizisi


def nokta(ad, bm, D, ni, C, sure=SURE):
    t_a = time.perf_counter()
    k, pen = asyncio.run(canli_kapali(C, bm, D, ni, sure, ATLA))
    w0 = float(k[:, 0].min())
    gec = k[:, 2] - k[:, 0]
    bsiz, idx = np.unique(k[:, 1], return_index=True)
    bk = k[idx]
    kuy = k[:, 1] - k[:, 0]
    return dict(ad=ad, bmax=bm, D=D, ni=ni, C=C, n=len(k), p50=1000 * pct(gec, 50), p95=1000 * pct(gec, 95),
                p99=1000 * pct(gec, 99), ort=1000 * float(gec.mean()), X=len(k) / pen, batch=len(k) / len(bsiz),
                kuyruk_ms=1000 * float(kuy.mean()), hesap_ms=1000 * float(k[:, 4].mean()),
                kuyruk_oran=float(kuy.mean() / gec.mean()), gpu=ornekci.ortalama(w0, w0 + pen),
                doluluk=float(bk[:, 4].sum() / pen / ni), pencere=pen), k


for ad, bm, D, ni in YAPI:
    for C in CS:
        s, k = nokta(ad, bm, D, ni, C)
        SATIR.append(s)
        KAYIT[(ad, C)] = k
        gc.collect()
    print(f"  {ad} tamam", file=sys.stderr)
bellek_tepe = max(m for t, u, m in ornekci.kayit)
YAZ(f"tarama bitti; tepe cihaz belleği {bellek_tepe / 2**30:.2f} GiB (taban en çok {TABAN_BELLEK / 2**30:.2f} GiB; fark {(bellek_tepe - TABAN_BELLEK) / 2**30:.2f} GiB)")

# ------------------------------------------------------------------ 6. benzetim: ham ve kalibre
cal = {1: {}, 2: {}}
for s in SATIR:
    k = KAYIT[(s["ad"], s["C"])]
    bsiz, idx = np.unique(k[:, 1], return_index=True)
    for kk, ic in zip(k[idx, 3], k[idx, 4]):
        cal[s["ni"]].setdefault(int(kk), []).append(ic)
cal_t = {ni: {kk: float(np.median(v)) for kk, v in cal[ni].items()} for ni in (1, 2)}


def tfn_kal(ni):
    ks = np.array(sorted(cal_t[ni]), float)
    ts = np.array([cal_t[ni][int(x)] for x in ks])
    return lambda k: float(np.interp(k, ks, ts))


YAZ("\nkalibre t(B): canlı koşulardaki batch hesap süresi medyanı (ms), batch boyutu başına")
for ni in (1, 2):
    YAZ(f"  {ni} örnek: " + "  ".join(f"{kk}:{1000 * cal_t[ni][kk]:.2f}" for kk in sorted(cal_t[ni])))
for s in SATIR:
    for ad_, tf in (("ham", tfn_ham(s["ni"])), ("kal", tfn_kal(s["ni"]))):
        g, b, f = simule_kapali_n(s["C"], s["bmax"], s["D"], tf, s["ni"], 5000)
        s[f"sim_{ad_}_p95"] = 1000 * pct(g, 95)
        s[f"sim_{ad_}_X"] = len(g) / f
        s[f"sim_{ad_}_batch"] = float(np.mean(b))

# ------------------------------------------------------------------ 7. tablolar
YAZ("\n=== 6. Sonuç tabloları ===")
for ad, bm, D, ni in YAPI:
    YAZ(f"\n-- {ad}: batch {'kapalı' if bm == 1 else 'açık'}, max_queue_delay {int(D * 1e6)} us, {ni} örnek")
    YAZ("   C |   p50 ms   p95 ms   p99 ms | istek/s  C/X ms  ort.batch  kuyruk ms  hesap ms  kuyruk/toplam  GPU %  hesap dol. | benz.ham p95  istek/s | benz.kal p95  istek/s")
    for s in [x for x in SATIR if x["ad"] == ad]:
        YAZ(f"{s['C']:4d} | {s['p50']:8.2f} {s['p95']:8.2f} {s['p99']:8.2f} | {s['X']:7.1f}  {1000 * s['C'] / s['X']:6.2f}  {s['batch']:9.2f}  {s['kuyruk_ms']:9.2f}  {s['hesap_ms']:8.2f}  {s['kuyruk_oran']:13.3f}  {s['gpu']:5.1f}  {s['doluluk']:10.3f} | "
            f"{s['sim_ham_p95']:12.2f} {s['sim_ham_X']:8.1f} | {s['sim_kal_p95']:12.2f} {s['sim_kal_X']:8.1f}")

# ------------------------------------------------------------------ 8. CSV ve geri okuma
YAZ("\n=== 7. CSV (perf_analyzer -f sütun adları + yapılandırma ve benzetim sütunları) ===")
csv_yol = CIKTI / "0022_tarama.csv"
alanlar = ["yapilandirma", "dinamik_batch", "max_queue_delay_us", "ornek_sayisi", *PA_SUTUN, "ort_batch", "kuyruk_toplam_orani",
           "gpu_kullanimi_pct", "hesap_doluluk", "sim_ham_p95_us", "sim_ham_ips", "sim_kal_p95_us", "sim_kal_ips"]
with open(csv_yol, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=alanlar)
    w.writeheader()
    for s in SATIR:
        w.writerow({"yapilandirma": s["ad"], "dinamik_batch": int(s["bmax"] > 1), "max_queue_delay_us": int(s["D"] * 1e6),
                    "ornek_sayisi": s["ni"], "Concurrency": s["C"], "Inferences/Second": round(s["X"], 2),
                    "Server Queue": round(1000 * s["kuyruk_ms"]), "Server Compute Infer": round(1000 * s["hesap_ms"]),
                    "p50 latency": round(1000 * s["p50"]), "p95 latency": round(1000 * s["p95"]), "p99 latency": round(1000 * s["p99"]),
                    "ort_batch": round(s["batch"], 3), "kuyruk_toplam_orani": round(s["kuyruk_oran"], 4),
                    "gpu_kullanimi_pct": round(s["gpu"], 1), "hesap_doluluk": round(s["doluluk"], 4),
                    "sim_ham_p95_us": round(1000 * s["sim_ham_p95"]), "sim_ham_ips": round(s["sim_ham_X"], 2),
                    "sim_kal_p95_us": round(1000 * s["sim_kal_p95"]), "sim_kal_ips": round(s["sim_kal_X"], 2)})
geri = [dict(r) for r in csv.DictReader(open(csv_yol, encoding="utf-8"))]
pa_geri = pa_csv_oku("Concurrency,Inferences/Second,p95 latency\n" + "\n".join(f"{r['Concurrency']},{r['Inferences/Second']},{r['p95 latency']}" for r in geri))
uyum = all(abs(float(g["p95 latency"]) - 1000 * s["p95"]) <= 1 for g, s in zip(geri, SATIR))
YAZ(f"{csv_yol.name}: {len(geri)} satır, {len(alanlar)} sütun; pa_csv_oku ile geri okuma: {len(pa_geri)} satır, p95 değerleri ölçümle uyuşuyor: {uyum}")

# ------------------------------------------------------------------ 9. benzetim karşılaştırması
YAZ("\n=== 8. Ölçüm ile Ders 0020 benzetimcisi ===")
YAZ("bağıl hata = (benzetim - ölçüm) / ölçüm; medyan mutlak bağıl hata, % (n = nokta sayısı)")
YAZ("grup                         n   ham p95   ham istek/s   kalibre p95   kalibre istek/s")
for ad_g, sec in (("1 örnek, tüm C", lambda s: s["ni"] == 1), ("1 örnek, C < 32", lambda s: s["ni"] == 1 and s["C"] < 32),
                  ("1 örnek, C >= 32", lambda s: s["ni"] == 1 and s["C"] >= 32), ("2 örnek, tüm C", lambda s: s["ni"] == 2),
                  ("2 örnek, C < 32", lambda s: s["ni"] == 2 and s["C"] < 32), ("2 örnek, C >= 32", lambda s: s["ni"] == 2 and s["C"] >= 32)):
    S = [s for s in SATIR if sec(s)]
    h = lambda a, b: 100 * float(np.median([abs(x[a] - x[b]) / x[b] for x in S]))
    YAZ(f"{ad_g:26s} {len(S):3d}   {h('sim_ham_p95', 'p95'):7.1f}   {h('sim_ham_X', 'X'):11.1f}   {h('sim_kal_p95', 'p95'):11.1f}   {h('sim_kal_X', 'X'):15.1f}")
for s in SATIR:
    s["hata_ham_X"] = (s["sim_ham_X"] - s["X"]) / s["X"]
ort_h = {ni: 100 * np.mean([s["hata_ham_X"] for s in SATIR if s["ni"] == ni]) for ni in (1, 2)}
YAZ(f"ham benzetimin istek/s işaretli ortalama hatası: 1 örnek {ort_h[1]:+.1f} %, 2 örnek {ort_h[2]:+.1f} % (artı = benzetim iyimser)")

# ------------------------------------------------------------------ 10. karar
YAZ(f"\n=== 9. Karar: p95 <= {BUTCE_MS:.0f} ms bütçesinde en yüksek istek/s ===")
uygun = [s for s in SATIR if s["p95"] <= BUTCE_MS]
sirali = sorted(uygun, key=lambda s: -s["X"])
YAZ(f"bütçeyi sağlayan nokta: {len(uygun)} / {len(SATIR)}")
YAZ("yapılandırma           bütçe altında en yüksek istek/s   o noktada C   p95 ms   ort.batch   bütçe dışı ilk C")
for ad, bm, D, ni in YAPI:
    S = [s for s in SATIR if s["ad"] == ad]
    ok = [s for s in S if s["p95"] <= BUTCE_MS]
    dis = [s["C"] for s in S if s["p95"] > BUTCE_MS]
    if ok:
        b = max(ok, key=lambda s: s["X"])
        YAZ(f"{ad:20s}  {b['X']:30.1f}   {b['C']:11d}   {b['p95']:6.2f}   {b['batch']:9.2f}   {(dis[0] if dis else '-')!s:>14}")
    else:
        YAZ(f"{ad:20s}  {'yok':>30}")
YAZ("\nilk 5 nokta (istek/s'ye göre):")
for s in sirali[:5]:
    YAZ(f"  {s['ad']:20s} C={s['C']:2d}  p95 {s['p95']:6.2f} ms  istek/s {s['X']:7.1f}  ort.batch {s['batch']:5.2f}  kuyruk/toplam {s['kuyruk_oran']:.3f}")
ilk2 = []
for s in sirali:
    if s["ad"] not in [x["ad"] for x in ilk2]:
        ilk2.append(s)
    if len(ilk2) == 2:
        break
YAZ("\ntekrarlanabilirlik: en iyi iki yapılandırmanın noktası 3 kez daha ölçülür (ortalama ± örnek standart sapması, n-1)")
yap = {y[0]: y for y in YAPI}
tekrar_sonuc = []
for s0 in ilk2:
    ad, bm, D, ni = yap[s0["ad"]]
    P95, XX = [s0["p95"]], [s0["X"]]
    for _ in range(3):
        s, _k = nokta(ad, bm, D, ni, s0["C"])
        P95.append(s["p95"])
        XX.append(s["X"])
    tekrar_sonuc.append((ad, s0["C"], P95, XX))
    YAZ(f"  {ad:20s} C={s0['C']:2d}  p95 ort {np.mean(P95):6.2f} ± {np.std(P95, ddof=1):5.2f} ms (en büyük {max(P95):6.2f})  istek/s ort {np.mean(XX):7.1f} ± {np.std(XX, ddof=1):5.1f}  [4 koşu: {', '.join(f'{x:.0f}' for x in XX)}]")
if len(tekrar_sonuc) == 2:
    (a1, c1, p1, x1), (a2, c2, p2, x2) = tekrar_sonuc
    se = np.hypot(np.std(x1, ddof=1) / 2, np.std(x2, ddof=1) / 2)
    YAZ(f"  istek/s farkı {np.mean(x1) - np.mean(x2):.1f}; farkın standart hatası {se:.1f}; z = {(np.mean(x1) - np.mean(x2)) / se:.2f} (n = 4: z < 2 ise fark güvenilir sayılmaz)")
guvenli = [t for t in tekrar_sonuc if max(t[2]) <= BUTCE_MS]
if guvenli:
    sec_ = max(guvenli, key=lambda t: np.mean(t[3]))
    YAZ(f"KARAR (kural: bütçeyi 4 koşuda sağlayan, istek/s ortalaması en yüksek): {sec_[0]}, C = {sec_[1]}: p95 en kötü koşuda {max(sec_[2]):.2f} ms; ortalama {np.mean(sec_[3]):.0f} istek/s")
    base = max([s for s in SATIR if s["ad"] == "kapalı/1ö" and s["p95"] <= BUTCE_MS], key=lambda s: s["X"], default=None)
    if base:
        YAZ(f"  karşılaştırma: batch kapalı, 1 örnek, bütçe altında en iyi tek koşu {base['X']:.0f} istek/s (C={base['C']}); oran x{np.mean(sec_[3]) / base['X']:.2f}")
else:
    YAZ("KARAR: bütçeyi 4 koşuda da sağlayan yapılandırma yok (en iyi iki nokta tekrarda aştı)")

# ------------------------------------------------------------------ 10b. gürültü: aynı kural, C = 1
YAZ("\n=== 10. Gürültü: aynı kural iki adla (C = 1: batch kapalı = açık D=0, çünkü kuyrukta hep 1 istek var), 5 koşu ===")
for ad, bm in (("batch kapalı (B_max=1)", 1), ("batch açık D=0 (B_max=16)", BMAX)):
    xs, ps = [], []
    for _ in range(5):
        s, _k = nokta(ad, bm, 0.0, 1, 1)
        xs.append(s["X"])
        ps.append(s["p95"])
    YAZ(f"  {ad:26s} istek/s: {', '.join(f'{x:.0f}' for x in xs)}  ort {np.mean(xs):.1f} ± {np.std(xs, ddof=1):.1f}   p95 ms: {', '.join(f'{p:.1f}' for p in ps)}")
# ------------------------------------------------------------------ 11. şekiller
renk = {"kapalı": "#555555", "açık D=0": "#1f77b4", "açık D=2": "#2ca02c", "açık D=8": "#d62728"}


def stil(ad):
    ni = int(ad.split("/")[1][0])
    r = [v for k, v in renk.items() if ad.startswith(k)][0]
    return r, "-" if ni == 1 else "--", "o" if ni == 1 else "s"


fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for ad, *_ in YAPI:
    S = [s for s in SATIR if s["ad"] == ad]
    r, ls, mk = stil(ad)
    ax[0].plot([s["C"] for s in S], [s["p95"] for s in S], ls, color=r, marker=mk, ms=4, label=ad)
    ax[1].plot([s["C"] for s in S], [s["X"] for s in S], ls, color=r, marker=mk, ms=4, label=ad)
ax[0].axhline(BUTCE_MS, color="k", lw=0.8, ls=":")
ax[0].text(1.05, BUTCE_MS * 1.05, "bütçe 50 ms", fontsize=8)
for a_, yl in zip(ax, ("p95 gecikme (ms)", "istek/s")):
    a_.set_xscale("log", base=2)
    a_.set_xticks(CS)
    a_.set_xticklabels(CS)
    a_.set_xlabel("istemci eşzamanlılığı C")
    a_.set_ylabel(yl)
    a_.grid(alpha=0.3)
ax[0].set_yscale("log")
ax[1].legend(fontsize=7, ncol=2)
fig.suptitle("Canlı ölçüm: eşzamanlılık taraması (kapalı döngü, YOLO11n, B_max=16)")
fig.tight_layout()
fig.savefig(CIKTI / "0022_tarama.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for ad, *_ in YAPI:
    S = sorted([s for s in SATIR if s["ad"] == ad], key=lambda s: s["C"])
    r, ls, mk = stil(ad)
    ax[0].plot([s["batch"] for s in S], [s["p95"] for s in S], ls, color=r, marker=mk, ms=4, label=ad)
    ax[1].plot([s["batch"] for s in S], [s["X"] for s in S], ls, color=r, marker=mk, ms=4, label=ad)
ax[0].axhline(BUTCE_MS, color="k", lw=0.8, ls=":")
ax[0].set_yscale("log")
for a_, yl in zip(ax, ("p95 gecikme (ms)", "istek/s")):
    a_.set_xlabel("ölçülen ortalama batch boyutu (istek / çalıştırma)")
    a_.set_ylabel(yl)
    a_.grid(alpha=0.3)
ax[1].legend(fontsize=7, ncol=2)
fig.suptitle("Batch boyutuna göre p95 gecikme ve istek/s (her nokta bir C)")
fig.tight_layout()
fig.savefig(CIKTI / "0022_batch_boyutu.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
for i, (a_, (anah, ad_)) in enumerate(zip(ax, (("p95", "p95 gecikme (ms)"), ("X", "istek/s")))):
    for ni, mk in ((1, "o"), (2, "s")):
        S = [s for s in SATIR if s["ni"] == ni]
        sk = "sim_ham_p95" if anah == "p95" else "sim_ham_X"
        kk = "sim_kal_p95" if anah == "p95" else "sim_kal_X"
        a_.scatter([s[anah] for s in S], [s[sk] for s in S], marker=mk, s=18, facecolors="none", edgecolors="#d62728",
                   label=f"ham t(B), {ni} örnek")
        a_.scatter([s[anah] for s in S], [s[kk] for s in S], marker=mk, s=14, color="#1f77b4", label=f"kalibre t(B), {ni} örnek")
    tum = [s[anah] for s in SATIR] + [s["sim_ham_" + ("p95" if anah == "p95" else "X")] for s in SATIR]
    lo, hi = min(tum) * 0.8, max(tum) * 1.2
    a_.plot([lo, hi], [lo, hi], "k:", lw=0.8)
    a_.set_xscale("log")
    a_.set_yscale("log")
    a_.set_xlabel("ölçüm: " + ad_)
    a_.set_ylabel("benzetim: " + ad_)
    a_.grid(alpha=0.3)
ax[0].legend(fontsize=7)
fig.suptitle("Ders 0020 benzetimcisi ve canlı ölçüm (köşegen = tam uyum)")
fig.tight_layout()
fig.savefig(CIKTI / "0022_benzetim.png", dpi=130)
plt.close(fig)
YAZ("\nşekiller: 0022_tarama.png, 0022_batch_boyutu.png, 0022_benzetim.png; CSV: 0022_tarama.csv")
ornekci.dur = True
