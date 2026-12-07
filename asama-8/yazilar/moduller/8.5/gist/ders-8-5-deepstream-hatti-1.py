"""Ders 0025: DeepStream ile çok akışlı analitik.

DeepStream, GStreamer, Jetson bu makinede YOK. Bu betik DeepStream'i çalıştırmaz. Yaptığı:
  1. 4 test videosu (coco128 görüntülerinden, 1080p H.264), yolo11n ONNX (FP16, dinamik batch) ve TensorRT motoru.
  2. Özel çözümleyici (custom parser) mantığı Python'da: YOLO11 çıktısı (84 x 8400) -> kutu; elle örnek;
     Ultralytics NMS'i ile aynı tensör üzerinde karşılaştırma.
  3. NVMM'nin tasarruf ettiği kopyaların bayt ve süre bütçesi (ölçülen H2D hızı).
  4. nvstreammux batch oluşumu: kapalı formül ile Monte Carlo karşılaştırması.
  5. Gerçek ölçüm: 4 akış (NVDEC kod çözme, iş parçacıkları) -> batch oluşturucu -> GPU ön işlem ->
     TensorRT -> çözümleyici -> meta veri hiyerarşisi (batch/kare/nesne) -> sınıf sayımı;
     batch 1 ve 4, nvinfer aralığı 0/1/3.
  6. Meta veriden ileti yükü (nvmsgconv benzeri JSON; şema DeepStream'inki DEĞİL).
  7. Yapılandırma dosyaları (nvinfer, deepstream-app) üretilir ve tutarlılık denetimi yapılır;
     gst-launch / pyservicemaker metinleri yazdırılır: BU MAKİNEDE ÇALIŞTIRILMADI.

Çalıştırma (cwd = ml-yol-haritasi):
  asama-8\\.venv-gpu\\Scripts\\python.exe araclar\\gpu_calistir.py asama-8\\.venv-gpu\\Scripts\\python.exe -X utf8 -u asama-8\\kod\\0025_deepstream_hatti.py > asama-8\\kod\\cikti\\0025_cikti.txt
Geçici dosyalar yalnız asama-8/kod/cikti/tmp0025/ altında.
"""
import collections
import configparser
import contextlib
import importlib
import io
import json
import math
import os
import queue
import statistics as st
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from fractions import Fraction

import numpy as np

os.environ.setdefault("YOLO_VERBOSE", "False")
KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))
CIKTI = KOK / "cikti"
TMP = CIKTI / "tmp0025"
TMP.mkdir(parents=True, exist_ok=True)
COCO = KOK.parent.parent / "asama-5" / "veri" / "coco128" / "images"
YOLO_PT = KOK.parent.parent / "asama-5" / "agirlik" / "ultralytics" / "yolo11n.pt"

import av
import cv2
import psutil
import torch
import torch.nn.functional as F
import torchvision

torch.manual_seed(25)
np.random.seed(25)
m23 = importlib.import_module("0023_rtsp_ffmpeg")  # nv12_rgb_gpu, cuda_sure
nv12_rgb_gpu, cuda_sure = m23.nv12_rgb_gpu, m23.cuda_sure

H, W, FPS = 1080, 1920, 30
NET = 640
R = NET / W                      # ölçek 1/3
NH = round(H * R)                # 360
NS_KAYNAK = 4
EN_YUKSEK_BATCH = 4
EZ, ESIK_PUAN, ESIK_IOU = 0.0, 0.25, 0.7
VIDEO = TMP / "akis.mp4"
ONNX = TMP / "yolo11n.onnx"
PLAN = TMP / "yolo11n_fp16_b1-4.plan"


def sessiz(f, *a, **k):
    t = io.StringIO()
    with contextlib.redirect_stdout(t), contextlib.redirect_stderr(t):
        return f(*a, **k)


# ------------------------------------------------------------------ 1. hazırlık
def video_yaz(n_goruntu=100, tut=3):
    """coco128'den ilk n_goruntu görüntü, yüksekliği 1080'e sığacak şekilde, ortalanır; her biri `tut` kare."""
    if VIDEO.exists():
        return
    yollar = sorted(COCO.rglob("*.jpg"))[:n_goruntu]
    k = av.open(str(VIDEO), "w")
    s = k.add_stream("libx264", rate=FPS)
    s.width, s.height, s.pix_fmt = W, H, "yuv420p"
    s.options = {"crf": "23", "preset": "veryfast", "x264-params": "keyint=30:min-keyint=30:scenecut=0:bframes=0"}
    i = 0
    for y in yollar:
        im = cv2.cvtColor(cv2.imread(str(y)), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        r = min(W / w, H / h)
        im = cv2.resize(im, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)
        tuval = np.zeros((H, W, 3), np.uint8)
        y0, x0 = (H - im.shape[0]) // 2, (W - im.shape[1]) // 2
        tuval[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
        for _ in range(tut):
            fr = av.VideoFrame.from_ndarray(tuval, format="rgb24")
            fr.pts, fr.time_base = i, Fraction(1, FPS)
            for pk in s.encode(fr):
                k.mux(pk)
            i += 1
    for pk in s.encode():
        k.mux(pk)
    k.close()


def onnx_uret():
    if ONNX.exists():
        return
    import shutil
    from ultralytics import YOLO
    pt = TMP / "yolo11n.pt"
    shutil.copy(YOLO_PT, pt)
    sessiz(lambda: YOLO(str(pt)).export(format="onnx", half=True, dynamic=True, device=0, simplify=False,
                                         imgsz=NET, opset=17))


def motor_derle():
    import tensorrt as trt
    if PLAN.exists():
        return trt, 0.0, None
    L = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    if not pr.parse_from_file(str(ONNX)):
        raise RuntimeError([pr.get_error(i).desc() for i in range(pr.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    ad = net.get_input(0).name
    p = b.create_optimization_profile()
    p.set_shape(ad, (1, 3, NET, NET), (EN_YUKSEK_BATCH, 3, NET, NET), (EN_YUKSEK_BATCH, 3, NET, NET))
    cfg.add_optimization_profile(p)
    t = time.perf_counter()
    plan = b.build_serialized_network(net, cfg)
    sure = time.perf_counter() - t
    PLAN.write_bytes(bytes(plan))
    return trt, sure, net.num_layers


class Motor:
    def __init__(self, trt):
        self.trt = trt
        self.rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.eng = self.rt.deserialize_cuda_engine(PLAN.read_bytes())
        self.ctx = self.eng.create_execution_context()
        self.girdi, self.cikti = self.eng.get_tensor_name(0), self.eng.get_tensor_name(1)
        self.tip = {trt.float32: torch.float32, trt.float16: torch.float16}[self.eng.get_tensor_dtype(self.girdi)]
        self.akis = torch.cuda.Stream()
        self.tamp = {}

    def hazirla(self, b):
        if b not in self.tamp:
            self.ctx.set_input_shape(self.girdi, (b, 3, NET, NET))
            cs = tuple(self.ctx.get_tensor_shape(self.cikti))
            x = torch.empty((b, 3, NET, NET), device="cuda", dtype=self.tip)
            y = torch.empty(cs, device="cuda", dtype=self.tip)
            self.tamp[b] = (x, y)
        x, y = self.tamp[b]
        self.ctx.set_input_shape(self.girdi, (b, 3, NET, NET))
        self.ctx.set_tensor_address(self.girdi, x.data_ptr())
        self.ctx.set_tensor_address(self.cikti, y.data_ptr())
        return x, y

    def cikarim(self, x_gpu):
        b = x_gpu.shape[0]
        x, y = self.hazirla(b)
        x.copy_(x_gpu)
        self.akis.wait_stream(torch.cuda.current_stream())
        assert self.ctx.execute_async_v3(self.akis.cuda_stream)
        self.akis.synchronize()
        return y


# ------------------------------------------------------------------ 2. meta veri ve özel çözümleyici
@dataclass
class NesneMeta:                 # NvDsObjectMeta'nın küçük karşılığı
    class_id: int
    label: str
    conf: float
    left: float
    top: float
    width: float
    height: float


@dataclass
class KareMeta:                  # NvDsFrameMeta
    source_id: int
    frame_num: int
    cikarim_yapildi: bool = True
    nesneler: list = field(default_factory=list)


@dataclass
class BatchMeta:                 # NvDsBatchMeta
    kareler: list = field(default_factory=list)


def cozumle(cikti, puan_esigi=ESIK_PUAN, iou_esigi=ESIK_IOU):
    """Özel çözümleyici: (84, 8400) -> ağ girdisi piksellerinde (x1,y1,x2,y2,conf,cls).
    Gerçek DeepStream'de bu iş bir C++ `NvDsInferParseYolo11` fonksiyonudur; NMS'i (cluster-mode=2) nvinfer yapar."""
    o = cikti.float().cpu()                       # (84, 8400)
    kutu, skor = o[:4], o[4:]
    conf, cls = skor.max(0)
    m = conf > puan_esigi
    cx, cy, w, h = kutu[:, m]
    xyxy = torch.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), 1)
    conf, cls = conf[m], cls[m]
    keep = torchvision.ops.batched_nms(xyxy, conf, cls, iou_esigi)
    return torch.cat((xyxy[keep], conf[keep, None], cls[keep, None].float()), 1)


def meta_yap(src, no, ag_kutulari, etiket):
    """Ağ piksellerinden kaynak (1920x1080) piksellerine: asimetrik dolgu (sağ/alt), ölçek R; ofset yok."""
    km = KareMeta(src, no)
    for x1, y1, x2, y2, c, k in ag_kutulari.tolist():
        km.nesneler.append(NesneMeta(int(k), etiket[int(k)], c, x1 / R, y1 / R, (x2 - x1) / R, (y2 - y1) / R))
    return km


def sinif_sayim(batch_meta):
    """batch -> kare -> nesne gezintisi: (kaynak, sınıf adı) başına sayım."""
    s = collections.Counter()
    for km in batch_meta.kareler:
        for n in km.nesneler:
            s[(km.source_id, n.label)] += 1
    return s


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


# ------------------------------------------------------------------ GPU ön işlem (nvinfer: ölçek + asimetrik dolgu + 1/255)
def onisle(nv12_batch):
    """nv12_batch: (B,1620,1920) uint8 cuda -> (B,3,640,640) half; kaynak ölçeklenir (640x360), alt dolgu 114/255."""
    cikis = torch.full((nv12_batch.shape[0], 3, NET, NET), 114 / 255.0, device="cuda")
    for k in range(nv12_batch.shape[0]):
        rgb = nv12_rgb_gpu(nv12_batch[k], H, W) / 255.0
        cikis[k, :, :NH, :] = F.interpolate(rgb[None], size=(NH, NET), mode="bilinear", align_corners=False)[0]
    return cikis.half()


# ------------------------------------------------------------------ bölüm A: elle örnek
def bolumA(etiket):
    print("=== A. Özel çözümleyici: elle örnek ve ölçek geri dönüşümü ===")
    print(f"Çapa sayısı: {80 * 80} + {40 * 40} + {20 * 20} = {80 * 80 + 40 * 40 + 20 * 20}; çıktı (4+80) x 8400")
    print(f"Ölçek r = min(640/1920, 640/1080) = {R:.6f}; ölçeklenmiş boyut {round(W * R)} x {NH}; alt dolgu {NET - NH} piksel (asimetrik)")
    o = torch.zeros(84, 8400)
    # çapa 100: sınıf 0 (person) 0,80; çapa 101: ona çok yakın kutu, sınıf 0, 0,60 (NMS elenir);
    # çapa 102: aynı kutu, sınıf 2 (car) 0,55 (sınıf farklı: elenmez); çapa 103: puan 0,20 (eşik altı)
    for i, (cx, cy, w, h, k, p) in enumerate([(320, 200, 100, 80, 0, 0.80), (330, 205, 100, 80, 0, 0.60),
                                               (320, 200, 100, 80, 2, 0.55), (50, 50, 20, 20, 5, 0.20)]):
        o[:4, 100 + i] = torch.tensor([cx, cy, w, h], dtype=torch.float32)
        o[4 + k, 100 + i] = p
    a, b = (270, 160, 370, 240), (280, 165, 380, 245)
    print(f"A kutusu {a}, B kutusu {b}: kesişim {(370 - 280) * (240 - 165)} alan toplamı 16000 birleşim {16000 - (370 - 280) * (240 - 165)}; IoU = {iou(a, b):.4f}")
    s = cozumle(o)
    print(f"Çözümleyici çıktısı: {len(s)} kutu (4 çapadan: eşik altı 1, NMS ile elenen 1)")
    km = meta_yap(0, 0, s, etiket)
    for n in km.nesneler:
        print(f"  {n.label:7s} conf {n.conf:.2f}  ağ kutusu -> kaynak: left {n.left:.0f} top {n.top:.0f} width {n.width:.0f} height {n.height:.0f}")
    bm = BatchMeta([km])
    print("sinif_sayim:", {f"{k[1]}": v for k, v in sinif_sayim(bm).items()})


# ------------------------------------------------------------------ bölüm B: çözümleyici doğrulama
def kareler_oku(n, atla=0):
    c = av.open(str(VIDEO))
    out = []
    for i, fr in enumerate(c.decode(video=0)):
        if i < atla:
            continue
        out.append(fr.to_ndarray(format="nv12"))
        if len(out) >= n:
            break
    c.close()
    return out


def bolumB(motor, etiket, model_adlari):
    print("=== B. Çözümleyici doğrulaması (aynı TensorRT çıktısı üzerinde) ===")
    from ultralytics.utils.nms import non_max_suppression
    kar = kareler_oku(8, atla=12)
    topl, eslesen, maxfark = 0, 0, 0.0
    for yarim in (kar[:4], kar[4:]):
        y = motor.cikarim(onisle(torch.from_numpy(np.stack(yarim)).cuda()))
        ref = non_max_suppression(y.float(), conf_thres=ESIK_PUAN, iou_thres=ESIK_IOU, max_det=300)
        for i in range(y.shape[0]):
            s_ = cozumle(y[i])
            r = ref[i].float().cpu()
            topl += len(r)
            if len(s_) == len(r):
                s_ = s_[s_[:, 4].argsort(descending=True)]
                r = r[r[:, 4].argsort(descending=True)]
                eslesen += len(r)
                maxfark = max(maxfark, float((s_ - r).abs().max())) if len(r) else maxfark
    print(f"8 kare: Ultralytics NMS {topl} kutu; çözümleyici ile kare başına sayısı aynı olan karelerde eşleşen kutu {eslesen}; "
          f"en büyük mutlak fark {maxfark:.4f} (piksel/puan)")
    # ayrıca: tam Ultralytics tahmini (simetrik dolgu, kendi ön işlemi) ile nesne sayısı
    from ultralytics import YOLO
    mdl = YOLO(str(YOLO_PT))
    sa, sb = 0, 0
    for fr in kareler_oku(30, atla=0)[::3]:
        rgb = cv2.cvtColor(fr, cv2.COLOR_YUV2BGR_NV12)
        sa += len(sessiz(lambda: mdl.predict(rgb, imgsz=640, conf=ESIK_PUAN, iou=ESIK_IOU, verbose=False, device=0))[0].boxes)
        nvx = torch.from_numpy(fr[None]).cuda()
        sb += len(cozumle(motor.cikarim(onisle(nvx))[0]))
    print(f"10 kare: Ultralytics predict (kendi ön işlemi, simetrik dolgu, FP16 PyTorch) {sa} nesne; TensorRT + çözümleyici (asimetrik dolgu) {sb} nesne")


# ------------------------------------------------------------------ bölüm C: kopya bütçesi (NVMM)
def bolumC():
    print("=== C. NVMM ve GPU'da kalan kare: kopya bütçesi ===")
    b_nv12 = H * W * 3 // 2
    b_rgb8 = H * W * 3
    b_rgbf = H * W * 3 * 4
    b_ag = NET * NET * 3 * 2
    print(f"1080p kare: NV12 {b_nv12:,} B; RGB uint8 {b_rgb8:,} B; RGB float32 {b_rgbf:,} B; ağ girdisi FP16 640x640x3 {b_ag:,} B".replace(",", " "))
    x = torch.empty(b_nv12, dtype=torch.uint8)
    xp = x.pin_memory()
    g = torch.empty(b_nv12, dtype=torch.uint8, device="cuda")
    ms_p = cuda_sure(lambda: g.copy_(x), n=200)
    ms_pin = cuda_sure(lambda: g.copy_(xp, non_blocking=True), n=200)
    ms_d = cuda_sure(lambda: xp.copy_(g, non_blocking=True), n=200)
    print(f"NV12 kare ana bellek -> GPU: sayfalanabilir {ms_p:.3f} ms ({b_nv12 / ms_p / 1e6:.1f} GB/s); sabitlenmiş {ms_pin:.3f} ms ({b_nv12 / ms_pin / 1e6:.1f} GB/s); GPU -> ana bellek {ms_d:.3f} ms")
    for n in (4, 16):
        top = n * FPS
        print(f"{n:2d} akış x {FPS} FPS = {top} kare/s: NV12 kopyası {top * b_nv12 / 1e9:.2f} GB/s (sabitlenmiş: yük %{100 * top * ms_pin / 1000:.1f} kopya süresi); "
              f"ana bellekte RGB float32 yolu {top * b_rgbf / 1e9:.2f} GB/s")
    print("NVMM'de (DeepStream) kod çözücü çıktısı zaten GPU/cihaz belleğindedir: yukarıdaki H2D kopyası yoktur. Bu makinede NVMM çalıştırılmadı; yalnız kopya maliyeti ölçüldü.")


# ------------------------------------------------------------------ bölüm D: nvstreammux batch oluşumu
def bolumD():
    print("=== D. nvstreammux batch oluşumu: kapalı formül ve Monte Carlo ===")
    N, T = NS_KAYNAK, 1000.0 / FPS
    rng = np.random.default_rng(25)
    M = 400000
    print(f"N = {N} akış, T = {T:.2f} ms; ilk buffer t=0, diğer N-1 akışın sonraki karesi U(0,T); batch dolunca ya da τ dolunca itilir")
    print(f"{'τ ms':>6s} {'beklenen boyut (formül/MC)':>28s} {'kare başı bekleme ms (formül/MC)':>34s}")
    for tau in (5, 10, 20, T, 40):
        u = rng.uniform(0, T, (M, N - 1))
        dahil = u <= tau
        boyut = 1 + dahil.sum(1)
        itme = np.where(dahil.all(1), u.max(1), tau)
        bekle = (itme[:, None] - u) * dahil
        bekle_top = itme + bekle.sum(1)
        mc_bekle = bekle_top.sum() / boyut.sum()
        p = min(tau / T, 1.0)
        f_boyut = 1 + (N - 1) * p
        te = min(tau, T)
        f_bekle = te * (1 + (N - 1) * p - p ** (N - 1) - (N - 1) * p / 2) / f_boyut
        print(f"{tau:6.1f} {f_boyut:12.3f} / {boyut.mean():<12.3f} {f_bekle:14.2f} / {mc_bekle:<12.2f}")


# ------------------------------------------------------------------ bölüm E: çok akışlı hat
def akis_is(no, kuyruk, dur, sayac):
    c = av.open(str(VIDEO))
    s = c.streams.video[0]
    cc = av.codec.CodecContext.create("h264_cuvid", "r")
    cc.extradata = s.codec_context.extradata
    ofset = int(no * 2.5 / s.time_base)
    c.seek(ofset, stream=s)
    k = 0
    while not dur.is_set():
        for pk in c.demux(s):
            if dur.is_set():
                break
            if pk.size == 0:
                continue
            for fr in cc.decode(pk):
                a = fr.to_ndarray(format="nv12")
                kuyruk.put((no, k, time.perf_counter(), a))
                k += 1
        c.seek(0, stream=s)
    c.close()


def kod_cozme_tavani(sure=4.0, n_akis=NS_KAYNAK):
    kuyruk = queue.Queue(maxsize=64)
    dur = threading.Event()
    ths = [threading.Thread(target=akis_is, args=(i, kuyruk, dur, None), daemon=True) for i in range(n_akis)]
    for t in ths:
        t.start()
    t0, n = time.perf_counter(), 0
    while time.perf_counter() - t0 < sure:
        try:
            kuyruk.get(timeout=1)
            n += 1
        except queue.Empty:
            pass
    gecen = time.perf_counter() - t0
    dur.set()
    for t in ths:
        t.join(timeout=5)
    return n / gecen


def hat_kos(motor, etiket, batch, aralik, timeout_ms, sure=8.0, n_akis=NS_KAYNAK):
    kuyruk = queue.Queue(maxsize=16)
    dur = threading.Event()
    ths = [threading.Thread(target=akis_is, args=(i, kuyruk, dur, None), daemon=True) for i in range(n_akis)]
    # ısınma
    xw = torch.zeros(batch, 3, NET, NET, device="cuda", dtype=motor.tip)
    for _ in range(5):
        motor.cikarim(xw)
    torch.cuda.reset_peak_memory_stats()
    for t in ths:
        t.start()
    t0 = time.perf_counter()
    sayi = [0] * n_akis
    gecik, boy, ms_on, ms_trt, ms_par = [], [], [], [], []
    nbatch, ninf, nesne = 0, 0, collections.Counter()
    ilk_meta = None
    while time.perf_counter() - t0 < sure:
        try:
            parti = [kuyruk.get(timeout=1)]
        except queue.Empty:
            continue
        son = time.perf_counter() + timeout_ms / 1000
        while len(parti) < batch:
            kalan = son - time.perf_counter()
            if kalan <= 0:
                break
            try:
                parti.append(kuyruk.get(timeout=kalan))
            except queue.Empty:
                break
        boy.append(len(parti))
        cikarim_var = (nbatch % (aralik + 1)) == 0
        nbatch += 1
        bm = BatchMeta()
        if cikarim_var:
            ninf += 1
            a = time.perf_counter()
            nv = torch.from_numpy(np.stack([p[3] for p in parti])).cuda(non_blocking=True)
            x = onisle(nv)
            torch.cuda.synchronize()
            b = time.perf_counter()
            y = motor.cikarim(x)
            c = time.perf_counter()
            for j, p in enumerate(parti):
                bm.kareler.append(meta_yap(p[0], p[1], cozumle(y[j]), etiket))
            d = time.perf_counter()
            ms_on.append((b - a) * 1000)
            ms_trt.append((c - b) * 1000)
            ms_par.append((d - c) * 1000)
            nesne.update(sinif_sayim(bm))
            if ilk_meta is None:
                ilk_meta = bm
        else:
            for p in parti:
                bm.kareler.append(KareMeta(p[0], p[1], cikarim_yapildi=False))
        tt = time.perf_counter()
        for p in parti:
            sayi[p[0]] += 1
            gecik.append((tt - p[2]) * 1000)
    gecen = time.perf_counter() - t0
    dur.set()
    for t in ths:
        t.join(timeout=5)
    while not kuyruk.empty():
        kuyruk.get_nowait()
    top = sum(sayi)
    return dict(toplam=top / gecen, akis=[s / gecen for s in sayi], p50=np.percentile(gecik, 50),
                p95=np.percentile(gecik, 95), boy=float(np.mean(boy)), inf_orani=ninf / nbatch,
                ms_on=st.mean(ms_on), ms_trt=st.mean(ms_trt), ms_par=st.mean(ms_par),
                mb=torch.cuda.max_memory_allocated() / 2 ** 20, ilk_meta=ilk_meta,
                nesne_kare=sum(nesne.values()) / max(1, (top * ninf / nbatch)))


def bolumE(motor, etiket):
    print("=== E. Dört akış -> batch oluşturucu -> ön işlem -> TensorRT -> çözümleyici -> meta veri ===")
    print("Kaynak: yerel dosya (canlı değil), 4 NVDEC (h264_cuvid) iş parçacığı, akış başına 2,5 s farklı başlangıç. DeepStream çalıştırılmadı.")
    # TensorRT tek başına
    for b in (1, 4):
        x = torch.zeros(b, 3, NET, NET, device="cuda", dtype=motor.tip)
        xx, yy = motor.hazirla(b)

        def kos():
            motor.ctx.execute_async_v3(motor.akis.cuda_stream)
        for _ in range(20):
            kos()
        motor.akis.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(motor.akis)
        for _ in range(200):
            kos()
        e1.record(motor.akis)
        motor.akis.synchronize()
        ms = e0.elapsed_time(e1) / 200
        print(f"yalnız TensorRT FP16 motoru, batch {b}: {ms:.3f} ms/batch ({1000 * b / ms:.0f} kare/s)")
    tavan = kod_cozme_tavani()
    print(f"yalnız kod çözme (4 NVDEC iş parçacığı, NV12 -> ana bellek): {tavan:.1f} kare/s toplam")
    print(f"{'batch':>5s} {'aralık':>6s} {'toplam FPS':>10s} {'akış başına FPS':>24s} {'gecikme p50/p95':>16s} {'ort.batch':>9s} {'çıkarım oranı':>13s} {'ön/TRT/çözüm ms':>17s} {'tepe MB':>8s}")
    sonuc = {}
    for batch, aralik in [(1, 0), (4, 0), (4, 1), (4, 3)]:
        r = hat_kos(motor, etiket, batch, aralik, timeout_ms=40)
        sonuc[(batch, aralik)] = r
        print(f"{batch:5d} {aralik:6d} {r['toplam']:10.1f} {' '.join(f'{a:5.1f}' for a in r['akis']):>24s} "
              f"{r['p50']:7.0f}/{r['p95']:<7.0f} {r['boy']:9.2f} {r['inf_orani']:13.2f} "
              f"{r['ms_on']:5.1f}/{r['ms_trt']:4.1f}/{r['ms_par']:4.1f} {r['mb']:8.0f}")
    print("Not: akış başına FPS dosya kaynağında kod çözme/ön işlem hızını gösterir, kamera hızını (30) değil.")
    # aralık modeli
    r0 = sonuc[(4, 0)]
    print("Aralık modeli: t_batch = t_ön + (t_TRT + t_çözüm)/(k+1); tahmin FPS = ort.batch / t_batch (kod çözme tavanı ve kuyruk beklemesi yok sayılır)")
    for k in (0, 1, 3):
        tb = r0["ms_on"] + (r0["ms_trt"] + r0["ms_par"]) / (k + 1)
        tah = 1000 * r0["boy"] / tb
        o = sonuc[(4, k)]["toplam"]
        print(f"  k = {k}: t_batch {tb:5.1f} ms -> tahmin {tah:6.1f} kare/s; ölçülen {o:6.1f} kare/s; kod çözme tavanı {tavan:.1f}")
    return sonuc


# ------------------------------------------------------------------ bölüm F: sınıf sayımı (tek akış)
def bolumF(motor, etiket):
    print("=== F. Tek akış: nesne meta verisinden sınıf başına sayım ===")
    c = av.open(str(VIDEO))
    sayim = collections.Counter()
    kare_nesne, parti, no, nk = [], [], 0, 0
    ilk = None
    for fr in c.decode(video=0):
        parti.append((no, fr.to_ndarray(format="nv12")))
        no += 1
        if len(parti) == 4:
            nv = torch.from_numpy(np.stack([p[1] for p in parti])).cuda()
            y = motor.cikarim(onisle(nv))
            bm = BatchMeta([meta_yap(0, p[0], cozumle(y[j]), etiket) for j, p in enumerate(parti)])
            sayim.update(sinif_sayim(bm))
            kare_nesne += [len(k.nesneler) for k in bm.kareler]
            if ilk is None:
                ilk = bm
            parti = []
    c.close()
    toplam = sum(sayim.values())
    print(f"{no} kare okundu, {len(kare_nesne)} kare işlendi (batch 4), toplam {toplam} nesne; kare başına ort. {np.mean(kare_nesne):.2f}, en çok {max(kare_nesne)}")
    print("en sık 6 sınıf: " + ", ".join(f"{k[1]} {v}" for k, v in sayim.most_common(6)))
    km = ilk.kareler[0]
    print(f"Meta hiyerarşisi (batch 0, kare 0): BatchMeta -> {len(ilk.kareler)} KareMeta -> kare 0: {len(km.nesneler)} NesneMeta")
    for n in km.nesneler[:3]:
        print(f"    {n.label} conf {n.conf:.2f} left {n.left:.0f} top {n.top:.0f} width {n.width:.0f} height {n.height:.0f}")
    # ileti yükü (nvmsgconv benzeri, şema DeepStream'in değil)
    yuk = json.dumps({"sensorId": "akis-0", "frame": km.frame_num,
                      "objects": [{"class": n.label, "conf": round(n.conf, 2),
                                   "bbox": [round(n.left), round(n.top), round(n.width), round(n.height)]} for n in km.nesneler]},
                     separators=(",", ":"))
    ozet = json.dumps({"sensorId": "akis-0", "frame": km.frame_num,
                       "counts": dict(collections.Counter(n.label for n in km.nesneler))}, separators=(",", ":"))
    print(f"İleti yükü, kare 0: tam nesne listesi {len(yuk.encode())} B; yalnız sınıf sayımı {len(ozet.encode())} B; örnek: {ozet[:110]}")
    print(f"4 akış x 30 FPS: tam liste {len(yuk.encode()) * 120 / 1e3:.1f} kB/s, yalnız sayım {len(ozet.encode()) * 120 / 1e3:.1f} kB/s (bu kareye göre)")
    return sayim


# ------------------------------------------------------------------ bölüm G: yapılandırma dosyaları
NVINFER_CFG = """[property]
gpu-id=0
net-scale-factor=0.0039215686274509803
model-color-format=0
onnx-file=yolo11n.onnx
model-engine-file=yolo11n.onnx_b4_gpu0_fp16.engine
labelfile-path=labels.txt
batch-size=4
network-mode=2
num-detected-classes=80
interval=0
gie-unique-id=1
process-mode=1
network-type=0
cluster-mode=2
maintain-aspect-ratio=1
symmetric-padding=0
parse-bbox-func-name=NvDsInferParseYolo11
custom-lib-path=./libnvdsinfer_yolo11.so

[class-attrs-all]
pre-cluster-threshold=0.25
nms-iou-threshold=0.7
topk=300
"""

APP_CFG = """[application]
enable-perf-measurement=1
perf-measurement-interval-sec=5

[source0]
enable=1
type=4
uri=rtsp://KAMERA/akis
num-sources=1
latency=200

[streammux]
gpu-id=0
batch-size=1
batched-push-timeout=40000
width=1920
height=1080
live-source=1

[primary-gie]
enable=1
gie-unique-id=1
config-file=config_infer_yolo11n.txt

[tracker]
enable=0

[osd]
enable=1
border-width=2
text-size=14

[tiled-display]
enable=0

[sink0]
enable=1
type=1
sync=0

[message-converter]
enable=1
msg-conv-payload-type=1
msg-conv-config=msgconv_config.txt

[message-consumer0]
enable=0
"""

GST_LAUNCH = ('gst-launch-1.0 nvstreammux name=mux batch-size=4 width=1920 height=1080 batched-push-timeout=40000 live-source=1 '
              '! nvinfer config-file-path=config_infer_yolo11n.txt batch-size=4 interval=0 '
              '! nvmultistreamtiler rows=2 columns=2 width=1280 height=720 ! nvvideoconvert ! nvdsosd ! nveglglessink sync=0 '
              'nvurisrcbin uri=rtsp://K1/akis ! mux.sink_0 nvurisrcbin uri=rtsp://K2/akis ! mux.sink_1 '
              'nvurisrcbin uri=rtsp://K3/akis ! mux.sink_2 nvurisrcbin uri=rtsp://K4/akis ! mux.sink_3')

PSM = '''from pyservicemaker import Pipeline, Probe, BufferOperator
import sys

class KareSayaci(BufferOperator):
    def __init__(self):
        super().__init__()
        self.kare = 0
    def handle_buffer(self, buffer):
        self.kare += 1
        return True            # batch'i geçir (yalnız doğrulanmış çağrı kalıbı: handle_buffer)

hat = Pipeline("dort-akis")
for i, uri in enumerate(sys.argv[1:5]):
    hat.add("nvurisrcbin", f"src{i}", {"uri": uri})
hat.add("nvstreammux", "mux", {"batch-size": 4, "width": 1920, "height": 1080, "batched-push-timeout": 40000})
hat.add("nvinferbin", "infer", {"config-file-path": "config_infer_yolo11n.txt"})
hat.add("nvosdbin", "osd").add("fakesink", "sink", {"sync": 0})
for i in range(4):
    hat.link((f"src{i}", "mux"), ("", "sink_%u"))
hat.link("mux", "infer", "osd", "sink")
hat.attach("infer", Probe("sayac", KareSayaci()))
hat.start().wait()'''

CPP = '''extern "C" bool NvDsInferParseYolo11(
    std::vector<NvDsInferLayerInfo> const &layers, NvDsInferNetworkInfo const &net,
    NvDsInferParseDetectionParams const &params, std::vector<NvDsInferParseObjectInfo> &objs)
{
    const float *o = (const float *)layers[0].buffer;      // (84, 8400), kanal öncelikli
    const int N = 8400, NC = 80;
    for (int i = 0; i < N; ++i) {
        int cls = 0; float p = o[4 * N + i];
        for (int c = 1; c < NC; ++c) { float q = o[(4 + c) * N + i]; if (q > p) { p = q; cls = c; } }
        if (p < 0.25f) continue;
        float cx = o[i], cy = o[N + i], w = o[2 * N + i], h = o[3 * N + i];
        NvDsInferParseObjectInfo b;
        b.classId = cls; b.detectionConfidence = p;
        b.left = cx - w / 2; b.top = cy - h / 2; b.width = w; b.height = h;
        objs.push_back(b);
    }
    return true;
}
CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseYolo11);'''


def bolumG(motor, etiket):
    print("=== G. Yapılandırma dosyaları: tutarlılık denetimi ve metinler (DeepStream bu makinede ÇALIŞTIRILMADI) ===")
    (TMP / "config_infer_yolo11n.txt").write_text(NVINFER_CFG)
    (TMP / "deepstream_app_config.txt").write_text(APP_CFG)
    ci = configparser.ConfigParser(strict=False)
    ci.read_string(NVINFER_CFG)
    ca = configparser.ConfigParser(strict=False)
    ca.read_string(APP_CFG)
    p = ci["property"]
    eng = motor.eng
    prof_max = tuple(eng.get_tensor_profile_shape(motor.girdi, 0)[2])
    ok = []
    ok.append(("nvinfer batch-size <= motor profil üst sınırı", int(p["batch-size"]) <= prof_max[0], f"{p['batch-size']} <= {prof_max[0]}"))
    ok.append(("sınıf sayısı = çıktı kanalı - 4", int(p["num-detected-classes"]) == len(etiket), f"{p['num-detected-classes']} = {len(etiket)}"))
    ok.append(("dolgu: maintain-aspect-ratio=1, symmetric-padding=0 (ön işlemle aynı)", p["maintain-aspect-ratio"] == "1" and p["symmetric-padding"] == "0", "asimetrik (sağ/alt)"))
    ok.append(("network-mode=2 (FP16) ve motor girdisi FP16", p["network-mode"] == "2" and motor.tip == torch.float16, str(motor.tip)))
    ok.append(("çözümleyici eşiği = pre-cluster-threshold", float(ci["class-attrs-all"]["pre-cluster-threshold"]) == ESIK_PUAN, "0,25"))
    ok.append(("NMS IoU eşiği = çözümleyici denetimindeki", float(ci["class-attrs-all"]["nms-iou-threshold"]) == ESIK_IOU, "0,7"))
    ok.append(("streammux timeout 40000 µs = 40 ms (ölçümdeki)", int(ca["streammux"]["batched-push-timeout"]) == 40000, "40000 µs"))
    for ad, d, ek in ok:
        print(f"  [{'TAMAM' if d else 'HATA '}] {ad}: {ek}")
    print("--- config_infer_yolo11n.txt (bu makinede çalıştırılmadı) ---")
    print(NVINFER_CFG.rstrip())
    print("--- deepstream_app_config.txt (bu makinede çalıştırılmadı; batch-size=1: tek akış. Dört akışta batch-size=4 ve [source0] num-sources) ---")
    print(APP_CFG.rstrip())
    print("--- gst-launch-1.0 (bu makinede çalıştırılmadı) ---")
    print(GST_LAUNCH)
    print("--- pyservicemaker (bu makinede çalıştırılmadı) ---")
    print(PSM)
    print("--- özel çözümleyici, C++ (derlenmedi, çalıştırılmadı) ---")
    print(CPP)


def main():
    t0 = time.perf_counter()
    print(f"torch {torch.__version__}, PyAV {av.__version__}, GPU {torch.cuda.get_device_name(0)}")
    video_yaz()
    onnx_uret()
    trt, derle_sn, kat = motor_derle()
    print(f"TensorRT {trt.__version__}; video {VIDEO.stat().st_size / 1e6:.1f} MB (300 kare, 1080p, H.264); ONNX {ONNX.stat().st_size / 1e6:.1f} MB; "
          f"plan {PLAN.stat().st_size / 1e6:.1f} MB" + (f"; derleme {derle_sn:.0f} s, {kat} katman" if kat else "; plan önbellekten"))
    from ultralytics import YOLO
    adlar = YOLO(str(YOLO_PT)).names
    etiket = [adlar[i] for i in range(len(adlar))]
    motor = Motor(trt)
    eng = motor.eng
    print(f"Motor: girdi {motor.girdi} {tuple(eng.get_tensor_shape(motor.girdi))}, çıktı {motor.cikti} {tuple(eng.get_tensor_shape(motor.cikti))}, "
          f"tür {motor.tip}, profil (min/opt/max) {[tuple(s) for s in eng.get_tensor_profile_shape(motor.girdi, 0)]}")
    import traceback
    for ad, f, a in [("A", bolumA, (etiket,)), ("B", bolumB, (motor, etiket, adlar)), ("C", bolumC, ()), ("D", bolumD, ()),
                     ("E", bolumE, (motor, etiket)), ("F", bolumF, (motor, etiket)), ("G", bolumG, (motor, etiket))]:
        try:
            f(*a)
        except Exception:
            print(f"!!! bölüm {ad} hata verdi:\n" + traceback.format_exc())
    print(f"[toplam {time.perf_counter() - t0:.0f} sn; tepe GPU belleği (torch) {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB]")


if __name__ == "__main__":
    main()
