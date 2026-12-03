"""Ders 0026: Proje, dört akışı DeepStream ile işlemek (bu makinede DeepStream, GStreamer, Jetson, nsys YOK).

Bu betik DeepStream'i çalıştırmaz. Yaptığı (hat mantığının Python karşılığı; kaynak: yerel dosya, kamera saati 30 kare/s):
  hazirla: video, FP16 ve INT8 (ModelOpt Q/DQ) TensorRT motoru (batch 1..4).             [GPU]
  olc    : A elle örnek (kapasite, yük, kayıp, izleyici)      [CPU]
           B INT8/FP16 uyumu; C motor tek başına hızı          [GPU]
           D canlı hız (30 kare/s) kaynaklı çok akışlı hat: akış sayısı 4/8/16, motor, aralık, tek/üç aşamalı
             -> toplam ve akış başına FPS, GPU/NVDEC %, bellek, gecikme, kare kaybı, aşama doluluğu
           E gecikme ayrıştırması; F model tahmini ve ölçüm; G darboğaz tablosu; H Amdahl denetimi
           nvidia-smi izleme kaydı: cikti/0026_izleme.csv
  profil : torch.profiler ile batch başına GPU çekirdek tablosu (nsys yerine).             [GPU]
  sekil  : PNG                                                                             [CPU]
  metinler: yapılandırma, nsys ve nvidia-smi dmon komutları yazdırılır: BU MAKİNEDE ÇALIŞTIRILMADI.

Önceki ders kodu içe aktarılır: 0025 (Motor, onisle, çözümleyici, meta sınıfları, video), 0023 (NV12 -> RGB).

Çalıştırma (cwd = ml-yol-haritasi):
  PY=asama-8/.venv-gpu/Scripts/python.exe ; GC="$PY araclar/gpu_calistir.py $PY -X utf8 -u asama-8/kod/0026_dort_akis_proje.py"
  $GC --asama hazirla  > asama-8/kod/cikti/0026_cikti.txt
  $GC --asama olc     >> asama-8/kod/cikti/0026_cikti.txt
  $GC --asama profil  >> asama-8/kod/cikti/0026_cikti.txt
  $PY -X utf8 asama-8/kod/0026_dort_akis_proje.py --asama sekil >> asama-8/kod/cikti/0026_cikti.txt
Geçici dosyalar yalnız asama-8/kod/cikti/tmp0026/ altında.
"""
import argparse
import collections
import importlib
import json
import math
import os
import queue
import shutil
import statistics as st
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("YOLO_VERBOSE", "False")
KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))
sys.path.insert(0, str(KOK.parent / ".denetim" / "0015_paketler"))     # ModelOpt (0015'teki gibi)
CIKTI = KOK / "cikti"
TMP = CIKTI / "tmp0026"
TMP.mkdir(parents=True, exist_ok=True)
ESKI = CIKTI / "tmp0025"

import av
import torch

torch.manual_seed(26)
np.random.seed(26)
m25 = importlib.import_module("0025_deepstream_hatti")      # Motor, onisle, cozumle, meta_yap, KareMeta, BatchMeta...
VIDEO, ONNX16, ONNX32 = TMP / "akis.mp4", TMP / "yolo11n.onnx", TMP / "yolo11n_f32.onnx"
ONNXQ = TMP / "yolo11n_int8_qdq.onnx"
PLAN16, PLAN8 = TMP / "yolo11n_fp16_b1-4.plan", TMP / "yolo11n_int8_b1-4.plan"
m25.TMP, m25.VIDEO, m25.ONNX, m25.PLAN = TMP, VIDEO, ONNX16, PLAN16
SONUC = TMP / "sonuc.json"
H, W, FPS, NET, R = m25.H, m25.W, m25.FPS, m25.NET, m25.R
BATCH = 4
ISINMA, SURE, ARTIK = 2.0, 10.0, 1.0          # ısınma, ölçüm penceresi, pencere sonrası boşaltma (s)
QMAX = 16                                      # kaynak -> batch kuyruğu uzunluğu (kare)
TIMEOUT_MS = 40                                # batched-push-timeout karşılığı


def baslik(t):
    print(f"=== {t} ===")


# ------------------------------------------------------------------ hazırlık
def hazirla_dosyalar():
    for ad in ("akis.mp4", "yolo11n.onnx", "yolo11n_fp16_b1-4.plan"):
        if not (TMP / ad).exists() and (ESKI / ad).exists():
            shutil.copy(ESKI / ad, TMP / ad)
    m25.video_yaz()
    m25.onnx_uret()
    trt, sn, kat = m25.motor_derle()
    return trt, sn, kat


def onnx_f32():
    if ONNX32.exists():
        return
    from ultralytics import YOLO
    pt = TMP / "yolo11n_f32.pt"
    shutil.copy(m25.YOLO_PT, pt)
    m25.sessiz(lambda: YOLO(str(pt)).export(format="onnx", half=False, dynamic=True, device=0, simplify=False,
                                             imgsz=NET, opset=17))


def kalib_verisi():
    """Hattın gerçek ön işleminden (NV12 -> RGB -> ölçek -> asimetrik dolgu) 100 farklı kare."""
    kareler = m25.kareler_oku(300)[::3]
    cikis = []
    for i in range(0, len(kareler), 10):
        nv = torch.from_numpy(np.stack(kareler[i:i + 10])).cuda()
        cikis.append(m25.onisle(nv).float().cpu().numpy())
    return np.concatenate(cikis)


def int8_nicemle():
    if ONNXQ.exists():
        return 0.0
    import modelopt.onnx.quantization as q
    cal = kalib_verisi()
    t = time.perf_counter()
    m25.sessiz(q.quantize, str(ONNX32), quantize_mode="int8", calibration_data={"images": cal},
               calibration_method="max", calibration_eps=["cpu"], output_path=str(ONNXQ),
               high_precision_dtype="fp16", log_level="ERROR")
    return time.perf_counter() - t


def motor_derle_onnx(trt, onnx_yolu, plan_yolu):
    if plan_yolu.exists():
        return 0.0
    L = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    if not pr.parse_from_file(str(onnx_yolu)):
        raise RuntimeError([pr.get_error(i).desc() for i in range(pr.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    p = b.create_optimization_profile()
    p.set_shape(net.get_input(0).name, (1, 3, NET, NET), (BATCH, 3, NET, NET), (BATCH, 3, NET, NET))
    cfg.add_optimization_profile(p)
    t = time.perf_counter()
    plan = b.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError("derleme başarısız")
    plan_yolu.write_bytes(bytes(plan))
    return time.perf_counter() - t


def motor_ac(trt, plan):
    m25.PLAN = plan
    return m25.Motor(trt)


def asama_hazirla():
    print(f"torch {torch.__version__}, PyAV {av.__version__}, GPU {torch.cuda.get_device_name(0)}")
    t0 = time.perf_counter()
    trt, sn16, kat = hazirla_dosyalar()
    print(f"TensorRT {trt.__version__}; video {VIDEO.stat().st_size / 1e6:.1f} MB (300 kare, 1080p, H.264, 30 kare/s)")
    print(f"FP16: ONNX {ONNX16.stat().st_size / 1e6:.1f} MB; plan {PLAN16.stat().st_size / 1e6:.1f} MB; "
          + (f"derleme {sn16:.0f} s, {kat} katman" if kat else "plan önbellekten (Ders 0025'ten kopya)"))
    onnx_f32()
    sq = int8_nicemle()
    import onnx
    m = onnx.load(str(ONNXQ))
    ops = collections.Counter(n.op_type for n in m.graph.node)
    print(f"INT8: ModelOpt Q/DQ (yöntem max, 100 kare kalibrasyon, kalan katmanlar FP16); ONNX {ONNXQ.stat().st_size / 1e6:.1f} MB; "
          f"QuantizeLinear {ops['QuantizeLinear']}, DequantizeLinear {ops['DequantizeLinear']}, Conv {ops['Conv']}"
          + (f"; nicemleme {sq:.0f} s" if sq else "; önbellekten"))
    sn8 = motor_derle_onnx(trt, ONNXQ, PLAN8)
    print(f"INT8 plan {PLAN8.stat().st_size / 1e6:.1f} MB; " + (f"derleme {sn8:.0f} s" if sn8 else "önbellekten"))
    print(f"[hazırlık {time.perf_counter() - t0:.0f} sn]")


# ------------------------------------------------------------------ izleme (nvidia-smi sorgusu; Linux'ta dmon)
class Izle:
    """nvidia-smi --query-gpu ... -lms 500: GPU %, NVDEC %, bellek MB, güç W. Ham örnekler CSV'ye yazılır.
    Linux eşdeğeri (burada çalıştırılmadı): nvidia-smi dmon -s um -d 1 -o T   (sütunlar: sm, mem, enc, dec, fb)."""
    SUTUN = "utilization.gpu,utilization.decoder,memory.used,power.draw"

    def __init__(self):
        self.ornek = []
        self.p = subprocess.Popen(["nvidia-smi", f"--query-gpu={self.SUTUN}", "--format=csv,noheader,nounits", "-lms", "500"],
                                  stdout=subprocess.PIPE, text=True)
        self.th = threading.Thread(target=self.oku, daemon=True)
        self.th.start()

    def oku(self):
        for satir in self.p.stdout:
            try:
                v = [float(x) for x in satir.split(",")]
            except ValueError:
                continue
            self.ornek.append((time.perf_counter(), *v))

    def pencere(self, a, b):
        s = [o for o in self.ornek if a <= o[0] <= b]
        if not s:
            return dict(n=0, gpu=float("nan"), dec=float("nan"), bellek=float("nan"), guc=float("nan"))
        return dict(n=len(s), gpu=st.mean(o[1] for o in s), dec=st.mean(o[2] for o in s),
                    bellek=max(o[3] for o in s), guc=st.mean(o[4] for o in s))

    def kapat(self):
        self.p.terminate()


# ------------------------------------------------------------------ basit IoU izleyici (nvtracker'ın YERİNE; NvDCF değil)
def iou_matris(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    ic = iw * ih
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return ic / (aa[:, None] + ab[None, :] - ic)


class IzleyiciIoU:
    """Her kare: tahmin (kutu += hız). Çıkarım karesinde: açgözlü IoU eşleştirme (aynı sınıf, IoU >= esik)."""

    def __init__(self, esik=0.3, en_cok_kayip=5):
        self.esik, self.en_cok = esik, en_cok_kayip
        self.iz, self.sonraki = [], 0

    def guncelle(self, kutu=None, sinif=None):
        for t in self.iz:
            t["kutu"] = t["kutu"] + t["hiz"]
            t["gecen"] += 1
        if kutu is None:
            return len(self.iz)
        kutu = np.asarray(kutu, float).reshape(-1, 4)
        esles_t, esles_d = set(), set()
        if self.iz and len(kutu):
            m = iou_matris([t["kutu"] for t in self.iz], kutu)
            for idx in np.dstack(np.unravel_index(np.argsort(-m, axis=None), m.shape))[0]:
                i, j = int(idx[0]), int(idx[1])
                if m[i, j] < self.esik:
                    break
                if i in esles_t or j in esles_d or self.iz[i]["sinif"] != sinif[j]:
                    continue
                t = self.iz[i]
                t["hiz"] = (kutu[j] - t["son"]) / t["gecen"]
                t["kutu"], t["son"], t["gecen"], t["kayip"] = kutu[j].copy(), kutu[j].copy(), 0, 0
                esles_t.add(i)
                esles_d.add(j)
        for i, t in enumerate(self.iz):
            if i not in esles_t:
                t["kayip"] += 1
        self.iz = [t for t in self.iz if t["kayip"] <= self.en_cok]
        for j in range(len(kutu)):
            if j not in esles_d:
                self.iz.append(dict(id=self.sonraki, kutu=kutu[j].copy(), son=kutu[j].copy(), hiz=np.zeros(4),
                                    gecen=0, kayip=0, sinif=sinif[j]))
                self.sonraki += 1
        return len(self.iz)


# ------------------------------------------------------------------ canlı hızlı kaynak
def canli_kaynak(no, kuyruk, dur, acik, dec_busy, t_bas):
    """Kamera saati: paket k, t_bas + k/FPS anında 'gelir'. Kod çözme (NVDEC, h264_cuvid) o andan sonra başlar.
    Kuyruk doluysa kare atılır (canlı kaynak beklemez)."""
    c = av.open(str(VIDEO))
    s = c.streams.video[0]
    cc = av.codec.CodecContext.create("h264_cuvid", "r")
    cc.extradata = s.codec_context.extradata
    c.seek(int(((no * 2.5) % 10.0) / s.time_base), stream=s)
    bekleyen = collections.deque()
    k = n_pk = 0
    while not dur.is_set():
        for pk in c.demux(s):
            if dur.is_set():
                break
            if pk.size == 0:
                continue
            due = t_bas + n_pk / FPS
            n_pk += 1
            kalan = due - time.perf_counter()
            if kalan > 0:
                time.sleep(kalan)
            bekleyen.append(due)
            a = time.perf_counter()
            kareler = [fr.to_ndarray(format="nv12") for fr in cc.decode(pk)]
            if acik[0]:
                dec_busy[no] += time.perf_counter() - a
            for arr in kareler:
                d = bekleyen.popleft()
                try:
                    kuyruk.put_nowait((no, k, d, time.perf_counter(), arr))
                except queue.Full:
                    pass
                k += 1
        c.seek(0, stream=s)
    c.close()


class Hat:
    """kaynaklar -> kuyruk -> [toplama + ön işlem] -> [TensorRT] -> [çözümleyici + meta + izleyici] -> çıktı.
    asamali=False: üç iş tek iş parçacığında ardışık; True: üç iş parçacığı, aralarında kuyruk (GStreamer queue gibi)."""

    def __init__(self, motor, etiket, n, aralik, asamali):
        self.motor, self.etiket, self.n, self.k, self.asamali = motor, etiket, n, aralik, asamali

    # --- aşama işleri
    def topla(self, kuyruk):
        try:
            parti = [kuyruk.get(timeout=0.2)]
        except queue.Empty:
            return None
        son = time.perf_counter() + TIMEOUT_MS / 1000
        while len(parti) < BATCH:
            kalan = son - time.perf_counter()
            if kalan <= 0:
                break
            try:
                parti.append(kuyruk.get(timeout=kalan))
            except queue.Empty:
                break
        return parti

    def ekle(self, ad, t):
        if self.acik[0]:
            self.acc[ad] += t

    def is_on(self, parti, nb):
        t_hazir = time.perf_counter()
        inf = (nb % (self.k + 1)) == 0
        x = None
        if inf:
            nv = torch.from_numpy(np.stack([p[4] for p in parti])).cuda(non_blocking=True)
            x = m25.onisle(nv)
            torch.cuda.synchronize()
        self.ekle("on", time.perf_counter() - t_hazir)
        return parti, x, inf, t_hazir

    def is_trt(self, x):
        t = time.perf_counter()
        y = self.motor.cikarim(x) if x is not None else None
        self.ekle("trt", time.perf_counter() - t)
        return y

    def is_son(self, parti, y, inf, t_hazir):
        a = time.perf_counter()
        kms = []
        for j, p in enumerate(parti):
            if inf:
                kms.append(m25.meta_yap(p[0], p[1], m25.cozumle(y[j]), self.etiket))
            else:
                kms.append(m25.KareMeta(p[0], p[1], cikarim_yapildi=False))
        b = time.perf_counter()
        for p, km in zip(parti, kms):
            if inf:
                kutu = [[o.left, o.top, o.left + o.width, o.top + o.height] for o in km.nesneler]
                self.izleyici[p[0]].guncelle(kutu, [o.class_id for o in km.nesneler])
            else:
                self.izleyici[p[0]].guncelle()
        c = time.perf_counter()
        self.ekle("par", b - a)
        self.ekle("trk", c - b)
        for p in parti:
            self.kayit.append((p[0], p[2], p[3], t_hazir, c))
        if self.acik[0]:
            self.acc["nb"] += 1
            self.acc["b"] += len(parti)
            self.acc["inf"] += int(inf)

    # --- iş parçacığı gövdeleri
    def seri(self, kuyruk, dur):
        nb = 0
        while not dur.is_set():
            parti = self.topla(kuyruk)
            if parti is None:
                continue
            parti, x, inf, th = self.is_on(parti, nb)
            nb += 1
            y = self.is_trt(x)
            self.is_son(parti, y, inf, th)

    def al(self, q, dur):
        while not dur.is_set():
            try:
                return q.get(timeout=0.2)
            except queue.Empty:
                pass
        return None

    def ver(self, q, x, dur):
        while not dur.is_set():
            try:
                q.put(x, timeout=0.2)
                return
            except queue.Full:
                pass

    def a1(self, kuyruk, q1, dur):
        nb = 0
        while not dur.is_set():
            parti = self.topla(kuyruk)
            if parti is None:
                continue
            self.ver(q1, self.is_on(parti, nb), dur)
            nb += 1

    def a2(self, q1, q2, dur):
        while True:
            it = self.al(q1, dur)
            if it is None:
                return
            parti, x, inf, th = it
            self.ver(q2, (parti, self.is_trt(x), inf, th), dur)

    def a3(self, q2, dur):
        while True:
            it = self.al(q2, dur)
            if it is None:
                return
            self.is_son(*it)

    def kos(self, izle):
        n = self.n
        kuyruk, dur = queue.Queue(maxsize=QMAX), threading.Event()
        self.acik = [False]
        self.acc = collections.defaultdict(float)
        self.kayit = []
        self.izleyici = [IzleyiciIoU() for _ in range(n)]
        dec_busy = [0.0] * n
        faz = np.random.default_rng(26).random(n) / FPS            # kameralar eşzamanlı değil
        xw = torch.zeros(BATCH, 3, NET, NET, device="cuda", dtype=self.motor.tip)
        for _ in range(5):
            self.motor.cikarim(xw)
        torch.cuda.reset_peak_memory_stats()
        t_bas = time.perf_counter() + 0.5
        kaynaklar = [threading.Thread(target=canli_kaynak, args=(i, kuyruk, dur, self.acik, dec_busy, t_bas + faz[i]), daemon=True)
                     for i in range(n)]
        if self.asamali:
            q1, q2 = queue.Queue(maxsize=2), queue.Queue(maxsize=2)
            isler = [threading.Thread(target=self.a1, args=(kuyruk, q1, dur), daemon=True),
                     threading.Thread(target=self.a2, args=(q1, q2, dur), daemon=True),
                     threading.Thread(target=self.a3, args=(q2, dur), daemon=True)]
        else:
            isler = [threading.Thread(target=self.seri, args=(kuyruk, dur), daemon=True)]
        for t in kaynaklar + isler:
            t.start()
        w0, w1 = t_bas + ISINMA, t_bas + ISINMA + SURE
        time.sleep(max(0, w0 - time.perf_counter()))
        self.acik[0] = True
        time.sleep(max(0, w1 - time.perf_counter()))
        self.acik[0] = False
        iz = izle.pencere(w0, w1)
        time.sleep(ARTIK)
        dur.set()
        for t in kaynaklar + isler:
            t.join(timeout=8)
        kayit_son = list(self.kayit)
        return self.ozet(kayit_son, dec_busy, w0, w1, iz, t_bas, faz)

    def ozet(self, kayit, dec_busy, w0, w1, iz, t_bas, faz):
        n = self.n
        beklenen = []
        for i in range(n):
            t0 = t_bas + faz[i]
            beklenen.append(math.ceil((w1 - t0) * FPS - 1e-9) - math.ceil((w0 - t0) * FPS - 1e-9))
        ic = [r for r in kayit if w0 <= r[1] < w1]
        sayi = [sum(1 for r in ic if r[0] == i) for i in range(n)]
        lat = np.array([(r[4] - r[1]) * 1000 for r in ic])
        d_dec = np.array([(r[2] - r[1]) * 1000 for r in ic])
        d_bek = np.array([(r[3] - r[2]) * 1000 for r in ic])
        d_isl = np.array([(r[4] - r[3]) * 1000 for r in ic])
        a = self.acc
        nb = max(a["nb"], 1)
        return dict(
            n=n, motor=self.motor_adi,
            aralik=self.k, asamali=self.asamali,
            toplam=len(ic) / SURE, akis=[s / SURE for s in sayi], beklenen=sum(beklenen), islenen=len(ic),
            kayip=1 - len(ic) / sum(beklenen),
            p50=float(np.percentile(lat, 50)), p95=float(np.percentile(lat, 95)),
            p50_dec=float(np.percentile(d_dec, 50)), p50_bek=float(np.percentile(d_bek, 50)), p50_isl=float(np.percentile(d_isl, 50)),
            gpu=iz["gpu"], dec=iz["dec"], bellek=iz["bellek"], guc=iz["guc"], izle_n=iz["n"],
            torch_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
            ana_dol={k: a[k] / SURE for k in ("on", "trt", "par", "trk")},
            batch_ms={k: 1000 * a[k] / nb for k in ("on", "trt", "par", "trk")},
            ort_batch=a["b"] / nb, inf_orani=a["inf"] / nb, nb=int(a["nb"]),
            dec_dol=[d / SURE for d in dec_busy],
        )


# ------------------------------------------------------------------ bölümler
def bolumA():
    baslik("A. Elle örnek: kapasite, yük ve kayıp; IoU izleyici")
    N, f, B, Tb = 8, 30, 4, 22.7e-3
    lam = N * f
    C = B / Tb
    rho = lam / C
    kayip = max(0.0, 1 - 1 / rho)
    print(f"Talep λ = N·f = {N}·{f} = {lam} kare/s; batch B = {B}; batch süresi T_b = {Tb * 1000:.1f} ms (Ders 0025, E: k = 0)")
    print(f"Kapasite C = B/T_b = {B}/{Tb:.4f} = {C:.1f} kare/s; yük ρ = λ/C = {rho:.3f}; kayıp = 1 - 1/ρ = {kayip:.3f}")
    print(f"Çıkış = min(λ, C) = {min(lam, C):.1f} kare/s; akış başına {min(lam, C) / N:.2f} kare/s; dolu kuyrukta bekleme = Q_max/C = {QMAX}/{C:.1f} = {1000 * QMAX / C:.1f} ms")
    print("Birim denetimi: T_b = 22,7 ms ve B = 4 -> kare başına hizmet süresi 5,675 ms; 240 kare/s · 5,675 ms = 1,362 (ρ ile aynı)")
    iz = IzleyiciIoU()
    a0, a1 = [100, 100, 200, 200], [110, 100, 210, 200]
    iz.guncelle([a0], [0])
    iz.guncelle([a1], [0])
    t = iz.iz[0]
    print(f"İzleyici, kare 0: kutu {a0}; kare 1: {a1} -> hız = (son - önceki)/aralık = {t['hiz'].tolist()}")
    iz.guncelle()
    print(f"  kare 2 (çıkarım yok, aralık = 1): tahmin kutusu {t['kutu'].tolist()}")
    yeni = [131, 100, 231, 200]
    tahmin = (t["kutu"] + t["hiz"]).tolist()
    m = iou_matris([tahmin], [yeni])[0, 0]
    iz.guncelle([yeni], [0])
    print(f"  kare 3 (çıkarım): tahmin {tahmin}; ölçüm {yeni}; kesişim genişliği 99 x 100 = 9900; birleşim 20000 - 9900 = 10100; "
          f"IoU = {m:.4f} (>= 0,3: eşleşir); yeni hız = (131 - 110)/2 = {t['hiz'][0]:.2f}; iz sayısı {len(iz.iz)}, kimlik {t['id']}")
    return rho


def int8_uyum(m16, m8, etiket):
    baslik("B. INT8 ve FP16 çıktı uyumu (FP16 başvuru); C. motor tek başına")
    kareler = m25.kareler_oku(300)[::5]                               # 60 kare
    esles = n16 = n8 = 0
    dc = []
    for i in range(0, len(kareler), 4):
        nv = torch.from_numpy(np.stack(kareler[i:i + 4])).cuda()
        x = m25.onisle(nv)
        y16, y8 = m16.cikarim(x).clone(), m8.cikarim(x).clone()
        for j in range(x.shape[0]):
            d16, d8 = m25.cozumle(y16[j]).tolist(), m25.cozumle(y8[j]).tolist()
            n16 += len(d16)
            n8 += len(d8)
            if d16 and d8:
                m = iou_matris([d[:4] for d in d16], [d[:4] for d in d8])
                kul16, kul8 = set(), set()
                for idx in np.dstack(np.unravel_index(np.argsort(-m, axis=None), m.shape))[0]:
                    a, b = int(idx[0]), int(idx[1])
                    if m[a, b] < 0.5:
                        break
                    if a in kul16 or b in kul8 or d16[a][5] != d8[b][5]:
                        continue
                    kul16.add(a)
                    kul8.add(b)
                    dc.append(abs(d16[a][4] - d8[b][4]))
                esles += len(kul16)
    print(f"{len(kareler)} kare (her 5. kare; 100 görüntünün tamamı kalibrasyonda da vardı: genelleme kanıtı DEĞİL)")
    print(f"FP16 {n16} nesne, INT8 {n8} nesne; eşleşen (aynı sınıf, IoU >= 0,5) {esles}; "
          f"eşleşen / FP16 = {esles / n16:.3f}; eşleşen / INT8 = {esles / n8:.3f}; eşleşenlerde ort. |Δ güven| = {np.mean(dc):.4f}")
    res = {}
    for ad, mo in (("FP16", m16), ("INT8", m8)):
        for b in (1, 4):
            xx, yy = mo.hazirla(b)

            def kos():
                mo.ctx.execute_async_v3(mo.akis.cuda_stream)
            for _ in range(20):
                kos()
            mo.akis.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(mo.akis)
            for _ in range(200):
                kos()
            e1.record(mo.akis)
            mo.akis.synchronize()
            ms = e0.elapsed_time(e1) / 200
            res[(ad, b)] = ms
            print(f"yalnız TensorRT {ad}, girdi {mo.tip}, batch {b}: {ms:.3f} ms/batch ({1000 * b / ms:.0f} kare/s)")
    return res


def yaz_satir(r):
    ak = r["akis"]
    ad = f"{r['n']:2d} {r['motor']:>4s} {r['aralik']} {'3a' if r['asamali'] else '1a'}"
    print(f"{ad}  {r['toplam']:6.1f}  {min(ak):5.1f}/{max(ak):5.1f}  {r['gpu']:4.0f} {r['dec']:4.0f}  {r['bellek'] - r['base_mem']:6.0f} {r['torch_mb']:5.0f}  "
          f"{r['p50']:6.0f}/{r['p95']:<6.0f} {100 * r['kayip']:5.1f}  {100 * sum(r['ana_dol'].values()):5.0f} {100 * st.mean(r['dec_dol']):4.1f}  "
          f"{r['ort_batch']:4.2f} {r['batch_ms']['on']:5.1f} {r['batch_ms']['trt']:5.1f} {r['batch_ms']['par']:5.1f} {r['batch_ms']['trk']:5.2f}")


def bolumD(motorlar, etiket, izle):
    baslik("D. Canlı hızlı (30 kare/s) kaynaklı çok akışlı hat")
    print(f"Kaynak: yerel dosya, kamera saati {FPS} kare/s, akış başına NVDEC (h264_cuvid) iş parçacığı, 16 akışta 4 video x 4 farklı faz; "
          f"batch {BATCH}, batched-push-timeout {TIMEOUT_MS} ms, kaynak kuyruğu {QMAX} kare (dolunca yeni kare atılır); izleyici: basit IoU.")
    print(f"Ölçüm: {ISINMA:.0f} s ısınma + {SURE:.0f} s pencere; 1a = tek iş parçacığı (ardışık), 3a = üç aşamalı (kuyruklu).")
    # taban çizgisi: bizim işimiz yokken GPU
    t0 = time.perf_counter()
    time.sleep(4.0)
    tb = izle.pencere(t0, time.perf_counter())
    print(f"Taban (hat çalışmıyor, başka süreçler açık): GPU %{tb['gpu']:.0f}, NVDEC %{tb['dec']:.0f}, bellek {tb['bellek']:.0f} MB, güç {tb['guc']:.0f} W ({tb['n']} örnek)")
    kos = [(4, "fp16", 0, False), (4, "fp16", 1, False), (4, "int8", 0, False), (4, "int8", 1, False),
           (8, "fp16", 0, False), (8, "fp16", 1, False), (8, "int8", 1, False),
           (16, "fp16", 0, False), (16, "fp16", 1, False), (16, "int8", 1, False),
           (8, "fp16", 0, True), (16, "fp16", 1, True), (16, "int8", 1, True)]
    print("n motor k mod  topFPS  akış min/maks  GPU% DEC%  bellekΔMB torchMB  gecikme p50/p95 ms  kayıp%  ana%  dec%  ort.B  ms/batch: ön  TRT  çöz  takip")
    sonuc = []
    for n, mo, k, asamali in kos:
        h = Hat(motorlar[mo], etiket, n, k, asamali)
        h.motor_adi = mo
        r = h.kos(izle)
        r["base_mem"], r["base_gpu"] = tb["bellek"], tb["gpu"]
        r["motor"] = mo
        sonuc.append(r)
        yaz_satir(r)
    SONUC.write_text(json.dumps(dict(taban=tb, kosular=sonuc)), encoding="utf-8")
    print("Not: 'ana%' ana (aşama) iş parçacıklarının toplam doluluğudur; 3a'da toplam 100'ü aşabilir. 'dec%' kod çözme iş parçacıklarının ortalama doluluğu.")
    print("Not: GPU% nvidia-smi'nin tüm GPU'yu gösteren değeridir; taban çizgisi başka süreçlerden gelir (yukarıda). Bellek Δ = tepe memory.used - taban (±1 GB oynar).")
    return sonuc, tb


def bul(sonuc, n, mo, k, asamali=False):
    for r in sonuc:
        if (r["n"], r["motor"], r["aralik"], r["asamali"]) == (n, mo, k, asamali):
            return r


def bolumE(sonuc):
    baslik("E. Gecikme ayrıştırması (medyan, ms): kod çözme + yayın | kuyruk + batch bekleme | işlem")
    for n, mo, k, a in [(4, "fp16", 0, False), (4, "fp16", 1, False), (4, "int8", 1, False), (8, "fp16", 0, False), (16, "fp16", 0, False), (16, "fp16", 1, True)]:
        r = bul(sonuc, n, mo, k, a)
        print(f"n={n:2d} {mo} k={k} {'3a' if a else '1a'}: {r['p50_dec']:5.1f} + {r['p50_bek']:5.1f} + {r['p50_isl']:5.1f} (medyan toplamı ~ {r['p50_dec'] + r['p50_bek'] + r['p50_isl']:5.1f}); "
              f"uçtan uca p50 {r['p50']:.0f}, p95 {r['p95']:.0f}")
    print("Dolu kuyruk: Little yasası ile bekleme ~ Q_max / çıkış hızı (Q_max = %d kare); ölçülen 'kuyruk + batch bekleme' medyanı ile karşılaştırma:" % QMAX)
    for r in sonuc:
        if not r["asamali"] and r["n"] >= 8 and r["kayip"] > 0.05:
            print(f"  n={r['n']:2d} {r['motor']} k={r['aralik']}: Q_max/çıkış = {QMAX}/{r['toplam']:.1f} = {1000 * QMAX / r['toplam']:6.1f} ms; ölçülen {r['p50_bek']:6.1f} ms")
    print("Gecikme tanımı: çıktı zamanı - kamera saatindeki kare zamanı (paketin 'geldiği' an). Ekrana basılı saat yöntemi bu makinede uygulanmadı (kaynak dosya).")


def bolumF(sonuc):
    baslik("F. Model: N = 4 aşama süreleri ile N = 8 ve 16 için yük ve kayıp tahmini (ölçümden bağımsız)")
    print("ρ = λ·T_b/B_ort; kayıp tahmini = max(0, 1 - 1/ρ); 3a kapasite tahmini = B/max(aşama süresi) (GIL ve GPU çekişmesi yok sayılır)")
    print("motor k   n   λ     T_b(N=4) ms   ρ     tahmin kayıp%  ölçülen kayıp%   | 3a tahmin kare/s  3a ölçülen kare/s")
    for mo, k in [("fp16", 0), ("fp16", 1), ("int8", 1)]:
        r4 = bul(sonuc, 4, mo, k)
        tb = sum(r4["batch_ms"].values())
        stage_max = max(r4["batch_ms"]["on"], r4["batch_ms"]["trt"], r4["batch_ms"]["par"] + r4["batch_ms"]["trk"])
        for n in (8, 16):
            r = bul(sonuc, n, mo, k)
            if r is None:
                continue
            lam = n * FPS
            rho = lam * tb / 1000 / r4["ort_batch"]
            tah = max(0.0, 1 - 1 / rho)
            ra = bul(sonuc, n, mo, k, True)
            s3 = ""
            if ra is not None:
                kap = 1000 * r4["ort_batch"] / stage_max
                s3 = f"| {min(lam, kap):9.1f} {ra['toplam']:19.1f}"
            print(f"{mo:>4s} {k}  {n:2d}  {lam:4d}  {tb:9.2f}   {rho:5.2f}  {100 * tah:9.1f}  {100 * r['kayip']:13.1f}   {s3}")
    r = bul(sonuc, 4, "fp16", 0)
    print(f"N = 4, FP16, k = 0: ana iş parçacığı doluluğu {100 * sum(r['ana_dol'].values()):.0f} % ; ρ = {4 * FPS * sum(r['batch_ms'].values()) / 1000 / r['ort_batch']:.3f} (tahmin) - doluluk ile aynı olmalı")
    print("Koşu içi tutarlılık (doymuş koşularda): C = B_ort/T_b aynı koşunun kendi aşama sürelerinden; ölçülen çıkışla karşılaştır")
    print("n  motor k   λ    T_b(koşu) ms   C=B/T_b   ölçülen çıkış   kayıp tahmini%  ölçülen kayıp%")
    for r in sonuc:
        if r["asamali"] or r["n"] < 8 or r["kayip"] < 0.01:
            continue
        tb = sum(r["batch_ms"].values())
        C = 1000 * r["ort_batch"] / tb
        lam = r["n"] * FPS
        print(f"{r['n']:2d} {r['motor']:>4s} {r['aralik']} {lam:5d}  {tb:9.2f}   {C:8.1f}   {r['toplam']:11.1f}     {100 * max(0, 1 - C / lam):9.1f}    {100 * r['kayip']:11.1f}")
    xs = np.array([r["n"] for r in sonuc if not r["asamali"]], float)
    ys = np.array([r["bellek"] - r["base_mem"] for r in sonuc if not r["asamali"]], float)
    egim, kesim = np.polyfit(xs, ys, 1)
    sapma = float(np.std(ys - (kesim + egim * xs)))
    print(f"GPU belleği (nvidia-smi, taban çıkarılmış) ~ a + b·N: a = {kesim:.0f} MB, b = {egim:.0f} MB/akış (10 tek iş parçacıklı koşu; artık std {sapma:.0f} MB); "
          f"torch ayırması (motor + tamponlar) tüm koşularda {min(r['torch_mb'] for r in sonuc):.0f}-{max(r['torch_mb'] for r in sonuc):.0f} MB")


def bolumG(sonuc):
    baslik("G. Darboğaz: aşama doluluğu (%) ve NVDEC; N = 4, 8, 16 (tek iş parçacığı, FP16)")
    print("n  k  λ     ön işlem  TensorRT  çözümleyici  izleyici | kod çözme (ort/maks iş parçacığı)  NVDEC%(nvidia-smi)  ima edilen NVDEC kapasitesi kare/s  darboğaz")
    for k in (0, 1):
        for n in (4, 8, 16):
            r = bul(sonuc, n, "fp16", k)
            d = r["ana_dol"]
            ad = {"on": "ön işlem", "trt": "TensorRT", "par": "çözümleyici", "trk": "izleyici"}
            en = max(d, key=d.get)
            ana = sum(d.values())
            dd = r["dec_dol"]
            nvdec_kap = n * FPS / (max(r["dec"], 0.5) / 100)
            kar = f"ana iş parçacığı doymuş ({ad[en]} en büyük pay)" if ana > 0.95 else "doymuş aşama yok"
            print(f"{n:2d} {k}  {n * FPS:3d}  {100 * d['on']:7.1f} {100 * d['trt']:9.1f} {100 * d['par']:11.1f} {100 * d['trk']:9.1f}   | {100 * st.mean(dd):5.1f}/{100 * max(dd):5.1f}"
                  f"                      {r['dec']:5.0f}                 {nvdec_kap:8.0f}      {kar}")
    print("İma edilen NVDEC kapasitesi = kod çözülen kare/s (30·N: atılan kareler de çözülür) / (NVDEC % / 100); doğrusal bir ilişki varsayar. Ders 0025'in 1020,7 kare/s tavanı ana belleğe kopya ve iş parçacığı sınırlıdır, NVDEC kapasitesi değildir.")


def bolumH(sonuc, ms):
    baslik("H. FP16 -> INT8 kazancı: Amdahl denetimi (N = 4, k = 0) ve ölçüm gürültüsü")
    a, b = bul(sonuc, 4, "fp16", 0), bul(sonuc, 4, "int8", 0)
    ta, tb = sum(a["batch_ms"].values()), sum(b["batch_ms"].values())
    f = a["batch_ms"]["trt"] / ta
    s = a["batch_ms"]["trt"] / b["batch_ms"]["trt"]
    print(f"Hat içinde TensorRT payı f = {a['batch_ms']['trt']:.2f}/{ta:.2f} = {f:.3f}; hat içi TensorRT hızlanması s = {a['batch_ms']['trt']:.2f}/{b['batch_ms']['trt']:.2f} = {s:.2f}")
    print(f"Amdahl: 1/((1 - f) + f/s) = {1 / ((1 - f) + f / s):.3f}; ölçülen T_b oranı = {ta:.2f}/{tb:.2f} = {ta / tb:.3f}; "
          f"yalnız motor (batch 4, ayrı ölçüm): {ms[('FP16', 4)]:.3f}/{ms[('INT8', 4)]:.3f} = {ms[('FP16', 4)] / ms[('INT8', 4)]:.2f}")
    print("Değişmeyen aşamaların çıkarım batch'i başına süresi (ms): her iki motorda aynı kod koşar, fark gürültüdür (ya da çıktıya bağlı çözümleyici yükü)")
    print("n motor k    ön işlem   çözümleyici   TensorRT")
    farklar = []
    for r in sonuc:
        if r["asamali"] or r["n"] != 4:
            continue
        o = r["inf_orani"]
        print(f"{r['n']:1d} {r['motor']:>4s} {r['aralik']}    {r['batch_ms']['on'] / o:7.2f}   {r['batch_ms']['par'] / o:10.2f}   {r['batch_ms']['trt'] / o:8.2f}")
    on = [r["batch_ms"]["on"] / r["inf_orani"] for r in sonuc if not r["asamali"] and r["n"] == 4]
    print(f"Ön işlem (aynı kod, aynı iş) 4 koşuda en küçük {min(on):.2f}, en büyük {max(on):.2f} ms: yayılım %{100 * (max(on) / min(on) - 1):.0f}")
    print(f"Toplam FPS (30 kare/s kaynakta tavan 120): FP16 {a['toplam']:.1f}, INT8 {b['toplam']:.1f} (doymamış hatta FPS motora bağlı değildir; kazanç boş zamandadır)")


def metinler():
    baslik("I. Yapılandırma ve komutlar (DeepStream, GStreamer, nsys, Jetson BU MAKİNEDE ÇALIŞTIRILMADI)")
    print("""--- config_infer_yolo11n_int8.txt (fark: FP16 dosyasından; çalıştırılmadı) ---
network-mode=1
int8-calib-file=yolo11n_calib.table
model-engine-file=yolo11n.onnx_b4_gpu0_int8.engine
interval=1
--- deepstream_app_config.txt (dört RTSP; çalıştırılmadı) ---
[source0]
enable=1
type=4
uri=rtsp://KAMERA1/akis
num-sources=1
latency=200
rtsp-reconnect-interval-sec=5
[streammux]
batch-size=4
batched-push-timeout=33333
width=1920
height=1080
live-source=1
nvbuf-memory-type=0
--- nsys (çalıştırılmadı; Linux/Jetson) ---
nsys profile -t cuda,nvtx,osrt -s none --cuda-memory-usage=true -d 30 -o dort_akis deepstream-app -c deepstream_app_config.txt
nsys stats --report cuda_gpu_kern_sum,nvtx_pushpop_sum dort_akis.nsys-rep
--- nvidia-smi dmon (çalıştırılmadı; Linux) ---
nvidia-smi dmon -s um -d 1 -o T -f dmon_dort_akis.log
--- Jetson (çalıştırılmadı) ---
sudo tegrastats --interval 1000 --logfile tegrastats.log""")


def asama_olc():
    t_basla = time.perf_counter()
    izle = Izle()
    time.sleep(1.0)
    print(f"torch {torch.__version__}, PyAV {av.__version__}, GPU {torch.cuda.get_device_name(0)}, sürücü "
          + subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
          + f", Python {sys.version.split()[0]}")
    import tensorrt as trt
    print(f"TensorRT {trt.__version__}; DeepStream/GStreamer/Jetson/nsys yok; kaynaklar yerel dosya (RTSP değil)")
    from ultralytics import YOLO
    adlar = YOLO(str(m25.YOLO_PT)).names
    etiket = [adlar[i] for i in range(len(adlar))]
    bolumA()
    m16, m8 = motor_ac(trt, PLAN16), motor_ac(trt, PLAN8)
    ms = int8_uyum(m16, m8, etiket)
    sonuc, tb = bolumD({"fp16": m16, "int8": m8}, etiket, izle)
    bolumE(sonuc)
    bolumF(sonuc)
    bolumG(sonuc)
    bolumH(sonuc, ms)
    metinler()
    izle.kapat()
    with open(CIKTI / "0026_izleme.csv", "w", encoding="utf-8") as f:
        f.write("zaman_s,gpu_yuzde,nvdec_yuzde,bellek_mb,guc_w\n")
        t0 = izle.ornek[0][0]
        for o in izle.ornek:
            f.write(f"{o[0] - t0:.2f},{o[1]:.0f},{o[2]:.0f},{o[3]:.0f},{o[4]:.1f}\n")
    print(f"İzleme kaydı: cikti/0026_izleme.csv ({len(izle.ornek)} örnek, 0,5 s aralık)")
    print(f"[toplam {time.perf_counter() - t_basla:.0f} sn; tepe GPU belleği (torch) {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB]")


def asama_profil():
    from torch.profiler import ProfilerActivity, profile, record_function
    import tensorrt as trt
    baslik("J. torch.profiler: batch 4, FP16 motor (nsys yerine; nsys bu makinede yok)")
    m16 = motor_ac(trt, PLAN16)
    kareler = m25.kareler_oku(8)
    nv = torch.from_numpy(np.stack(kareler[:4])).cuda()
    from ultralytics import YOLO
    adlar = YOLO(str(m25.YOLO_PT)).names
    etiket = [adlar[i] for i in range(len(adlar))]

    def adim():
        with record_function("on_isleme"):
            x = m25.onisle(nv)
            torch.cuda.synchronize()
        with record_function("tensorrt"):
            y = m16.cikarim(x)
        with record_function("cozumleyici"):
            for j in range(4):
                m25.meta_yap(0, 0, m25.cozumle(y[j]), etiket)
    for _ in range(10):
        adim()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        adim()
    duvar = (time.perf_counter() - t) / 20 * 1000
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for _ in range(20):
            adim()
        torch.cuda.synchronize()
    ka = p.key_averages()
    print(f"Adım başına duvar süresi (profilsiz) {duvar:.2f} ms")
    etk = ("on_isleme", "tensorrt", "cozumleyici")
    for ad in etk:
        for a in ka:
            if a.key == ad and a.cpu_time_total > 0:
                print(f"  etiket {ad:12s}: CPU süresi {a.cpu_time_total / 20 / 1000:6.2f} ms/adım (iç içe çağrılar dahil)")
    gpu = [a for a in ka if a.key not in etk and not a.key.startswith(("aten::", "cuda", "cu")) and a.device_time_total > 0]
    gpu.sort(key=lambda a: -a.device_time_total)
    top = sum(a.device_time_total for a in gpu) / 20 / 1000
    print(f"GPU'da çalışan çekirdek ve kopya türü {len(gpu)} (aten:: işlemleri çift sayılmasın diye çıkarıldı); toplam GPU süresi {top:.2f} ms/adım (duvar süresinin %{100 * top / duvar:.0f}'i)")
    for a in gpu[:8]:
        print(f"  {a.device_time_total / 20 / 1000:6.3f} ms/adım  x{a.count // 20:<4d} {a.key[:70]}")


def asama_sekil():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = json.loads(SONUC.read_text(encoding="utf-8"))
    ks = d["kosular"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for mo, k, c in [("fp16", 0, "tab:blue"), ("fp16", 1, "tab:orange"), ("int8", 1, "tab:green")]:
        xs = [r for r in ks if r["motor"] == mo and r["aralik"] == k and not r["asamali"]]
        ax[0].plot([r["n"] for r in xs], [r["toplam"] for r in xs], "o-", color=c, label=f"{mo} k={k}")
        ax[1].plot([r["n"] for r in xs], [100 * r["kayip"] for r in xs], "o-", color=c, label=f"{mo} k={k}")
    ax[0].plot([4, 8, 16], [120, 240, 480], "k--", label="talep 30·N")
    ax[0].set_xlabel("akış sayısı N")
    ax[0].set_ylabel("toplam kare/s")
    ax[1].set_xlabel("akış sayısı N")
    ax[1].set_ylabel("kare kaybı %")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0026_olcekleme.png", dpi=110)
    print("PNG yazıldı: cikti/0026_olcekleme.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--asama", required=True, choices=["hazirla", "olc", "profil", "sekil"])
    a = ap.parse_args()
    {"hazirla": asama_hazirla, "olc": asama_olc, "profil": asama_profil, "sekil": asama_sekil}[a.asama]()
