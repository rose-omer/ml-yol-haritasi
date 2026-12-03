"""Ders 0024: GStreamer ile video hattı.

GStreamer bu makinede YOK. Bu betik GStreamer'ı çalıştırmaz; iki şey yapar:
  (a) GStreamer'ın kavramlarını (öğe, ped, yetenek, durum, veri yolu, queue, appsink, ped prob'u)
      küçük bir Python modeliyle kurar; model davranışı belgedeki tanıma göre yazılmıştır;
  (b) bu modelin üstünde, gerçek PyAV H.264 kod çözmesiyle ve (isteğe bağlı) gerçek YOLO11n
      çıkarımıyla, queue/appsink ayarlarına göre kare kaybını ve gecikmeyi ÖLÇER.
gst-launch-1.0 / Gst Python komutları metin olarak yazdırılır: bu makinede çalıştırılmadı.

Çalıştırma (GPU kuralıyla):
  araclar\\gpu_calistir.py asama-8\\.venv-gpu\\Scripts\\python.exe -X utf8 -u asama-8\\kod\\0024_gstreamer_hatti.py
Geçici dosyalar yalnız asama-8/kod/cikti/tmp0024/ altına yazılır.

Bölümler:
  1. Yetenek (caps) kesişimi ve gst-launch dizgisini bağlama modeli.
  2. Durum geçişleri ve veri yolu (bus) iletileri.
  3. Queue sınırları: varsayılan sınırlar 1080p NV12 karede kaç kareye denk gelir.
  4. Sabit tüketici (50 ms) ile 8 ayar: kayıp, PTS boşlukları, gecikme; ayrık-zaman modeli ile karşılaştırma.
  5. Gerçek hat: kod çözme + GPU'da NV12->RGB + YOLO11n.
"""
import collections
import importlib
import os
import math
import statistics as st
import sys
import threading
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("YOLO_VERBOSE", "False")
KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))
CIKTI = KOK / "cikti"
TMP = CIKTI / "tmp0024"
TMP.mkdir(parents=True, exist_ok=True)

import av
import torch
import torch.nn.functional as F

m23 = importlib.import_module("0023_rtsp_ffmpeg")  # kare_uret, taban_goruntu, nv12_rgb_gpu, yolo_modeli

H, W, FPS = 1080, 1920, 30
T = 1.0 / FPS
NS = 10 ** 9
VIDEO = TMP / "h264_1080p.mp4"
N_VIDEO = 200


# ------------------------------------------------------------------ 1. caps ve gst-launch modeli
class Caps:
    """Yetenek: ortam türü + alan -> değer kümesi. Boş alan = o alanda kısıt yok."""

    def __init__(self, tur, **alanlar):
        self.media = tur
        self.alan = {k: frozenset(v if isinstance(v, (set, frozenset, list, tuple)) else [v])
                     for k, v in alanlar.items()}

    def kesisim(self, o):
        if "ANY" in (self.media, o.media):
            return o if self.media == "ANY" else self
        if self.media != o.media:
            return None
        alan = {}
        for k in set(self.alan) | set(o.alan):
            if k in self.alan and k in o.alan:
                ortak = self.alan[k] & o.alan[k]
                if not ortak:
                    return None
                alan[k] = ortak
            else:
                alan[k] = self.alan.get(k) or o.alan[k]
        return Caps(self.media, **alan)

    def __str__(self):
        if self.media == "ANY":
            return "ANY"
        a = ",".join(f"{k}={'{' + ','.join(sorted(v)) + '}' if len(v) > 1 else next(iter(v))}"
                     for k, v in sorted(self.alan.items()))
        return self.media + ("," + a if a else "")


RAW = ["I420", "NV12", "BGR", "RGB", "BGRx"]
# Öğretici özet: gerçek şablonlar gst-inspect-1.0 ile okunur (bu makinede çalıştırılmadı).
KAYIT = {
    "rtspsrc": (None, Caps("application/x-rtp", media="video"), {"latency": 2000, "protocols": "tcp+udp-mcast+udp"}),
    "rtph264depay": (Caps("application/x-rtp", media="video", **{"encoding-name": "H264"}),
                     Caps("video/x-h264", **{"stream-format": ["avc", "byte-stream"], "alignment": "au"}), {}),
    "h264parse": (Caps("video/x-h264"),
                  Caps("video/x-h264", **{"stream-format": ["avc", "avc3", "byte-stream"], "alignment": ["au", "nal"]}), {}),
    "avdec_h264": (Caps("video/x-h264", **{"stream-format": ["avc", "byte-stream"], "alignment": "au"}),
                   Caps("video/x-raw", format=["I420", "NV12"]), {}),
    "nvh264dec": (Caps("video/x-h264", **{"stream-format": ["avc", "byte-stream"], "alignment": "au"}),
                  Caps("video/x-raw", format=["NV12"]), {}),
    "videoconvert": (Caps("video/x-raw", format=RAW), Caps("video/x-raw", format=RAW), {}),
    "queue": (Caps("ANY"), Caps("ANY"), {"max-size-buffers": 200, "max-size-bytes": 10485760,
                                          "max-size-time": 1000000000, "leaky": "no"}),
    "appsink": (Caps("ANY"), None, {"max-buffers": 0, "drop": False, "sync": True, "emit-signals": False}),
}


def launch_baglama(aciklama):
    """gst-launch tarzı dizgiyi böler, ardışık öğeleri yetenek kesişimiyle bağlar. (parse_launch modeli)"""
    parcalar = [p.strip() for p in aciklama.split("!")]
    onceki, onceki_ad, filtre, sonuc = None, None, None, []
    for p in parcalar:
        ilk = p.split()[0]
        if "/" in ilk.split(",")[0]:
            media, *alanlar = ilk.split(",")
            d = {a.split("=")[0]: a.split("=")[1] for a in alanlar}
            filtre = Caps(media, **d)
            continue
        if ilk not in KAYIT:
            return sonuc + [f"HATA: no element \"{ilk}\""]
        sink, src, _ = KAYIT[ilk]
        if onceki is not None:
            if sink is None:
                return sonuc + [f"HATA: {ilk} kaynak öğedir, girişi yok"]
            hat = onceki
            if filtre is not None:
                hat = hat.kesisim(filtre) if hat else None
            k = hat.kesisim(sink) if hat else None
            if k is None:
                sol = f"[{onceki}] ∩ filtre [{filtre}]" if filtre is not None and onceki.kesisim(filtre) is None                     else f"[{hat}] ∩ [{sink}]"
                return sonuc + [f"HATA: {onceki_ad} -> {ilk}: not-negotiated: {sol} = boş"]
            sonuc.append(f"{onceki_ad} -> {ilk}: {k}")
        onceki, onceki_ad, filtre = src, ilk, None
    return sonuc


def bolum1():
    print("=== 1. Yetenek (caps) kesişimi ve bağlama (model; gerçek GStreamer çalıştırılmadı) ===")
    hatlar = [
        "rtspsrc ! rtph264depay ! h264parse ! avdec_h264 ! videoconvert ! video/x-raw,format=BGR ! appsink",
        "rtspsrc ! rtph264depay ! h264parse ! nvh264dec ! videoconvert ! appsink",
        "rtspsrc ! rtph264depay ! videoconvert ! appsink",
        "rtspsrc ! rtph264depay ! h264parse ! avdec_h264 ! video/x-raw,format=BGR ! appsink",
    ]
    for h in hatlar:
        print("$ gst-launch-1.0 " + h)
        for s in launch_baglama(h):
            print("   " + s)
    print("Not: rtspsrc ped'leri 'sometimes' ped'dir (oturum kurulunca doğar); gst-launch ve parse_launch "
          "bunu kendisi bağlar, elle kurulan hatta 'pad-added' sinyali gerekir.")


# ------------------------------------------------------------------ 2. durum ve veri yolu
DURUMLAR = ["NULL", "READY", "PAUSED", "PLAYING"]


class Bus:
    def __init__(self):
        self.iletiler = collections.deque()

    def post(self, tur, kaynak, **veri):
        self.iletiler.append((tur, kaynak, veri))

    def pop_filtered(self, turler):
        while self.iletiler:
            m = self.iletiler.popleft()
            if m[0] in turler:
                return m
        return None


class Hat:
    """Pipeline: durum her seferinde BİR basamak ilerler; her basamakta STATE_CHANGED iletisi."""

    def __init__(self, ad, ogeler, canli=True, hatali=False):
        self.ad, self.ogeler, self.canli, self.hatali = ad, ogeler, canli, hatali
        self.durum, self.bus = "NULL", Bus()

    def set_state(self, hedef):
        i, j = DURUMLAR.index(self.durum), DURUMLAR.index(hedef)
        adim = 1 if j > i else -1
        sonuc = "SUCCESS"
        while i != j:
            yeni = DURUMLAR[i + adim]
            if adim == 1 and yeni == "PAUSED" and self.hatali:
                self.bus.post("ERROR", self.ogeler[-1], mesaj="not-negotiated (streaming stopped, reason not-negotiated)")
                return "FAILURE"
            if adim == 1 and yeni == "PAUSED" and self.canli:
                sonuc = "NO_PREROLL"  # canlı kaynak PAUSED'da veri üretmez: ön yükleme olmaz
            self.bus.post("STATE_CHANGED", self.ad, eski=self.durum, yeni=yeni,
                          bekleyen=DURUMLAR[j] if yeni != hedef else "VOID_PENDING")
            self.durum, i = yeni, i + adim
        return sonuc


def bolum2():
    print("=== 2. Durum geçişleri ve veri yolu iletileri (model) ===")
    h = Hat("pipeline0", ["rtspsrc0", "appsink0"])
    print("set_state(PLAYING) ->", h.set_state("PLAYING"))
    h.bus.post("EOS", "rtspsrc0")
    while True:
        m = h.bus.pop_filtered({"STATE_CHANGED", "EOS", "ERROR"})
        if m is None:
            break
        v = m[2]
        print(f"  {m[0]:14s} {m[1]:10s} " + (f"{v['eski']} -> {v['yeni']} (bekleyen: {v['bekleyen']})" if v else ""))
    print("set_state(NULL) ->", h.set_state("NULL"), "| son durum:", h.durum)
    kotu = Hat("pipeline1", ["rtspsrc0", "videoconvert0"], hatali=True)
    print("hatalı hat: set_state(PLAYING) ->", kotu.set_state("PLAYING"), "| durum:", kotu.durum)
    m = kotu.bus.pop_filtered({"ERROR"})
    print("  veri yolu:", m[0], m[1], m[2]["mesaj"])


# ------------------------------------------------------------------ 3. queue sınırları
def bolum3():
    print("=== 3. queue varsayılan sınırları: hangisi önce dolar ===")
    kare_nv12 = H * W * 3 // 2
    kare_bgr = H * W * 3
    kb_hevc = 8.5 * 1024
    sinir_bayt, sinir_adet, sinir_sn = 10485760, 200, 1.0
    print(f"{'akış':32s} {'kare bayt':>10s} {'bayt sınırı':>12s} {'adet':>5s} {'1 sn':>5s} {'önce dolan':>12s}")
    for ad, b in [("1080p NV12 (kod çözücü çıkışı)", kare_nv12), ("1080p BGR (videoconvert sonrası)", kare_bgr),
                  ("H.264 sıkıştırılmış (≈8,5 KB)", kb_hevc)]:
        by = math.ceil(sinir_bayt / b)  # model kuralı: seviye >= sınır ise dolu
        sn = int(FPS * sinir_sn)
        en = min((by, "bayt"), (sinir_adet, "adet"), (sn, "süre"))
        print(f"{ad:32s} {b:10.0f} {by:12d} {sinir_adet:5d} {sn:5d} {en[0]:7d} ({en[1]})")
    print("Model kuralı: queue seviye >= sınır olunca dolu sayılır; bu kuralın gerçek kaynak kodla tam örtüştüğü "
          "bu makinede doğrulanmadı.")


# ------------------------------------------------------------------ 4. öğeler, pedler, prob'lar
class Tampon:
    __slots__ = ("idx", "pts", "cap", "nbayt", "veri", "t_sunum")

    def __init__(self, idx, cap, nbayt, veri):
        self.idx, self.pts, self.cap, self.nbayt, self.veri, self.t_sunum = idx, int(idx * NS / FPS), cap, nbayt, veri, 0.0


class Ped:
    def __init__(self, ad, sahip):
        self.ad, self.sahip, self.es, self.problar = ad, sahip, None, []

    def add_probe(self, fn):
        self.problar.append(fn)

    def push(self, buf):
        return self.es.alin(buf)

    def alin(self, buf):
        for p in self.problar:
            p(buf)
        return self.sahip.chain(buf)


def bagla(a, b):
    a.src.es, b.sink.es = b.sink, a.src


class Durdur:
    def __init__(self):
        self.ev = threading.Event()
        self.terk = 0
        self.kilit = threading.Lock()

    def terket(self):
        with self.kilit:
            self.terk += 1


class CanliKaynak:
    """rtspsrc+depay+parse+decode+videoconvert yerine: PyAV H.264 kod çözme, 30 FPS gerçek zaman hızıyla.
    Yakalama anı = zamanlama anı (kamera damgası modeli). Push, aşağı akış doluysa bloke eder."""

    def __init__(self, dur, sure, dosya=VIDEO):
        self.src, self.dur, self.sure, self.dosya = Ped("src", self), dur, sure, dosya
        self.sayac_teklif, self.kod_ms = 0, []
        self.th = threading.Thread(target=self.calis, daemon=True)

    def calis(self):
        c = av.open(str(self.dosya))
        s = c.streams.video[0]
        s.codec_context.thread_count = 2
        t0 = time.perf_counter()
        i = 0
        for pk in c.demux(s):
            if self.dur.ev.is_set():
                break
            if pk.size == 0:
                continue
            a = time.perf_counter()
            for fr in s.codec_context.decode(pk):
                veri = fr.to_ndarray(format="nv12")
                self.kod_ms.append(1000 * (time.perf_counter() - a))
                hedef = t0 + i * T
                bekle = hedef - time.perf_counter()
                if bekle > 0:
                    time.sleep(bekle)
                if hedef - t0 >= self.sure or self.dur.ev.is_set():
                    c.close()
                    return
                b = Tampon(i, hedef, veri.nbytes, veri)
                self.sayac_teklif += 1
                self.src.push(b)
                i += 1
                a = time.perf_counter()
        c.close()

    def chain(self, buf):
        pass


class Queue:
    """queue öğesi: iş parçacığı sınırı. leaky: 0 yok, 1 upstream (yeni kare atılır), 2 downstream (en eski atılır)."""

    def __init__(self, dur, buffers=200, bayt=10485760, sure_ns=NS, leaky=0):
        self.sink, self.src = Ped("sink", self), Ped("src", self)
        self.dur, self.mb, self.mbyte, self.msure, self.leaky = dur, buffers, bayt, sure_ns, leaky
        self.dq, self.cv, self.bayt, self.atilan, self.en_cok = collections.deque(), threading.Condition(), 0, 0, 0
        self.th = threading.Thread(target=self.calis, daemon=True)

    def dolu(self):
        sure = len(self.dq) * NS // FPS
        return ((self.mb > 0 and len(self.dq) >= self.mb) or (self.mbyte > 0 and self.bayt >= self.mbyte)
                or (self.msure > 0 and sure >= self.msure))

    def chain(self, buf):
        with self.cv:
            while self.dolu():
                if self.leaky == 1:
                    self.atilan += 1
                    return
                if self.leaky == 2:
                    eski = self.dq.popleft()
                    self.bayt -= eski.nbayt
                    self.atilan += 1
                    continue
                if self.dur.ev.is_set():
                    self.dur.terket()
                    return
                self.cv.wait(0.05)
            self.dq.append(buf)
            self.bayt += buf.nbayt
            self.en_cok = max(self.en_cok, len(self.dq))
            self.cv.notify()

    def calis(self):
        while True:
            with self.cv:
                while not self.dq:
                    if self.dur.ev.is_set():
                        return
                    self.cv.wait(0.05)
                b = self.dq.popleft()
                self.bayt -= b.nbayt
                self.cv.notify_all()
            if self.dur.ev.is_set():
                self.dur.terket()
                continue
            self.src.push(b)

    def seviye(self):
        return len(self.dq)


class AppSinkCb:
    """appsink + new-sample geri çağrısı: geri çağrı akış iş parçacığında koşar; bitene dek hat ilerlemez."""

    def __init__(self, dur, tuketici_s, yas):
        self.sink, self.dur, self.s, self.yas = Ped("sink", self), dur, tuketici_s, yas
        self.islenen = 0

    def chain(self, buf):
        if self.dur.ev.is_set():
            self.dur.terket()
            return
        self.s(buf)
        self.yas.append((buf.cap, time.perf_counter() - buf.cap, buf.idx))
        self.islenen += 1


class AppSinkCek:
    """appsink, pull-sample biçimi: uygulama iş parçacığı kareyi çeker. max-buffers=0: sınırsız."""

    def __init__(self, dur, tuketici_s, yas, max_buffers=0, drop=False):
        self.sink, self.dur, self.s, self.yas = Ped("sink", self), dur, tuketici_s, yas
        self.mb, self.drop = max_buffers, drop
        self.dq, self.cv, self.atilan, self.islenen = collections.deque(), threading.Condition(), 0, 0
        self.th = threading.Thread(target=self.calis, daemon=True)

    def chain(self, buf):
        with self.cv:
            while self.mb > 0 and len(self.dq) >= self.mb:
                if self.drop:
                    self.dq.popleft()
                    self.atilan += 1
                    break
                if self.dur.ev.is_set():
                    self.dur.terket()
                    return
                self.cv.wait(0.05)
            self.dq.append(buf)
            self.cv.notify()

    def calis(self):
        while True:
            with self.cv:
                while not self.dq:
                    if self.dur.ev.is_set():
                        return
                    self.cv.wait(0.05)
                if self.dur.ev.is_set():
                    return
                b = self.dq.popleft()
                self.cv.notify_all()
            self.s(b)
            self.yas.append((b.cap, time.perf_counter() - b.cap, b.idx))
            self.islenen += 1

    def seviye(self):
        return len(self.dq)


def pts_bosluk(idxler):
    """PTS'ten kare kaybı: ardışık alınan karelerin PTS farkı / kare süresi - 1."""
    bos, onceki = [], -1
    for i in idxler:
        g = i - onceki - 1
        if g > 0:
            bos.append(g)
        onceki = i
    return bos


def kos(ad, q_ayar, sink_ayar, s_ms, sure=6.0):
    """q_ayar: None ya da dict(buffers, bayt, sure_ns, leaky). sink_ayar: ('cb',) ya da ('cek', max_buffers, drop)."""
    dur, yas = Durdur(), []
    tuket = (lambda b: time.sleep(s_ms / 1000))
    src = CanliKaynak(dur, sure)
    q = Queue(dur, **q_ayar) if q_ayar is not None else None
    sink = AppSinkCb(dur, tuket, yas) if sink_ayar[0] == "cb" else AppSinkCek(dur, tuket, yas, sink_ayar[1], sink_ayar[2])
    zincir = [x for x in (src, q, sink) if x is not None]
    for a, b in zip(zincir, zincir[1:]):
        bagla(a, b)
    alinan, bekleme = [], []
    # ped prob'u: sink pedine her kare girişinde PTS ve zaman damgası
    sink.sink.add_probe(lambda b: (alinan.append(b.idx), bekleme.append(1000 * (time.perf_counter() - b.cap))))
    h = Hat("p", [type(x).__name__ for x in zincir])
    h.set_state("PLAYING")
    for x in zincir[1:]:
        if hasattr(x, "th"):
            x.th.start()
    src.th.start()
    time.sleep(sure)
    dur.ev.set()
    for x in zincir:
        if hasattr(x, "th") and x.th.is_alive():
            x.th.join(timeout=2)
    if q is not None and q.th.is_alive():
        q.th.join(timeout=2)
    h.set_state("NULL")
    teklif = src.sayac_teklif
    atilan = (q.atilan if q else 0) + (sink.atilan if isinstance(sink, AppSinkCek) else 0)
    kalan = (q.seviye() if q else 0) + (sink.seviye() if isinstance(sink, AppSinkCek) else 0) + dur.terk
    islenen = sink.islenen
    kayit = dict(ad=ad, teklif=teklif, alinan=len(alinan), islenen=islenen, atilan=atilan, kalan=kalan,
                 denk=(teklif == islenen + atilan + kalan), bos=pts_bosluk(alinan), son_bos=teklif - 1 - (alinan[-1] if alinan else -1), yas=yas,
                 bekleme=bekleme, kod_ms=src.kod_ms, q_en_cok=q.en_cok if q else 0)
    return kayit


# ------------------------------------------------------------------ ayrık-zaman modeli
def model(s, K, leaky, sure=6.0, dt=0.0001, cek=False):
    """T aralıkla gelen kareler; tek tüketici s saniyede bir kare işler.
    K: queue (cek=False) ya da appsink max-buffers (cek=True) kapasitesi. leaky 0/1/2.
    Dönen: işlenen, atılan, p50 yaş (s), p95 yaş (s)."""
    q = collections.deque()
    t, n_gelen, mesgul, bitis, yaslar, atilan = 0.0, 0, False, 0.0, [], 0
    sonraki = 0.0
    bekleyen = None
    while t < sure:
        if mesgul and t >= bitis:
            yaslar.append(t - cap)
            mesgul = False
        if not mesgul and q:
            cap = q.popleft()
            mesgul, bitis = True, t + s
        if bekleyen is None and t >= sonraki and n_gelen * T < sure:
            bekleyen = n_gelen * T
            n_gelen += 1
        if bekleyen is not None:
            if len(q) < K:
                q.append(bekleyen)
                bekleyen = None
                sonraki = n_gelen * T
            elif leaky == 1:
                atilan += 1
                bekleyen = None
                sonraki = n_gelen * T
            elif leaky == 2:
                q.popleft()
                atilan += 1
                q.append(bekleyen)
                bekleyen = None
                sonraki = n_gelen * T
        t += dt
    if not yaslar:
        return 0, atilan, float("nan"), float("nan")
    return len(yaslar), atilan, float(np.percentile(yaslar, 50)), float(np.percentile(yaslar, 95))


def video_hazirla():
    if VIDEO.exists():
        return
    taban = m23.taban_goruntu()
    k = av.open(str(VIDEO), "w")
    s = k.add_stream("libx264", rate=FPS)
    s.width, s.height, s.pix_fmt = W, H, "yuv420p"
    s.options = {"crf": "26", "preset": "veryfast",
                 "x264-params": f"keyint=30:min-keyint=30:scenecut=0:bframes=0"}
    for i in range(N_VIDEO):
        fr = av.VideoFrame.from_ndarray(m23.kare_uret(taban, i), format="rgb24")
        for p in s.encode(fr):
            k.mux(p)
    for p in s.encode():
        k.mux(p)
    k.close()


AYARLAR = [
    # ad, queue ayarı, appsink ayarı
    ("1 queue varsayılan, geri çağrı", dict(), ("cb",)),
    ("2 queue 200 adet (bayt/süre sınırı yok)", dict(buffers=200, bayt=0, sure_ns=0), ("cb",)),
    ("3 queue 4, leaky=no", dict(buffers=4, bayt=0, sure_ns=0), ("cb",)),
    ("4 queue 4, leaky=upstream", dict(buffers=4, bayt=0, sure_ns=0, leaky=1), ("cb",)),
    ("5 queue 4, leaky=downstream", dict(buffers=4, bayt=0, sure_ns=0, leaky=2), ("cb",)),
    ("6 queue 1, leaky=downstream", dict(buffers=1, bayt=0, sure_ns=0, leaky=2), ("cb",)),
    ("7 queue yok, appsink max=1 drop=true", None, ("cek", 1, True)),
    ("8 queue yok, appsink max=0 (sınırsız)", None, ("cek", 0, False)),
]
# ayrık-zaman modeli karşılığı: (K, leaky); sonsuz için büyük K
MODEL_K = {0: (4, 0), 1: (200, 0), 2: (4, 0), 3: (4, 1), 4: (4, 2), 5: (1, 2), 6: (1, 2), 7: (10 ** 6, 0)}


def bolum4(s_ms=50, sure=6.0):
    print(f"=== 4. Tüketici {s_ms} ms/kare (20 FPS), kaynak 30 FPS, {sure:.0f} sn; gerçek PyAV H.264 kod çözme (1080p, NV12) ===")
    print("Kaynak: PyAV; kamera damgası = zamanlama anı. Tüketici: time.sleep ile benzetilmiş ağır model.")
    print("Not: 1. ayarda queue'nun varsayılan bayt sınırı (10 MiB) 1080p NV12'de devreye girer (3. bölüm).")
    sonuc = []
    for i, (ad, qa, sa) in enumerate(AYARLAR):
        r = kos(ad, qa, sa, s_ms, sure)
        sonuc.append(r)
    print(f"{'ayar':40s} {'teklif':>6s} {'işlenen':>7s} {'atılan':>6s} {'kalan':>5s} {'denk':>5s} {'kayıp%':>7s} "
          f"{'PTS boşluk adet/en uzun/Σ+son':>31s} {'yaş p50/p95 ms':>15s} {'sink girişi p50 ms':>19s}")
    for r in sonuc:
        yas = [y[1] * 1000 for y in r["yas"]]
        kay = 100 * (r["teklif"] - r["islenen"]) / r["teklif"]
        bos = r["bos"]
        print(f"{r['ad']:40s} {r['teklif']:6d} {r['islenen']:7d} {r['atilan']:6d} {r['kalan']:5d} "
              f"{'evet' if r['denk'] else 'HAYIR':>5s} {kay:7.1f} {f"{len(bos)}/{max(bos) if bos else 0}/{sum(bos)}+{r['son_bos']}":>31s} "
              f"{np.percentile(yas, 50):7.0f}/{np.percentile(yas, 95):<7.0f} {np.percentile(r['bekleme'], 50):19.0f}")
    print(f"kod çözme (kare başına, kod çözme + NV12 dizi): ortalama {np.mean(sonuc[4]['kod_ms']):.1f} ms")
    print()
    print("Ayrık-zaman modeli (aynı T=33,3 ms, s=50 ms; dt=0,1 ms) ile ölçüm karşılaştırması: yaş p50 ms")
    print(f"{'ayar':40s} {'ölçüm':>7s} {'model':>7s} {'fark ms':>8s}  {'işlenen ölçüm/model':>20s}")
    modeller = []
    for i, r in enumerate(sonuc):
        K, lk = MODEL_K[i]
        isl, atl, p50, p95 = model(s_ms / 1000, K, lk, sure)
        ol = np.percentile([y[1] * 1000 for y in r["yas"]], 50)
        modeller.append((isl, atl, p50 * 1000))
        print(f"{r['ad']:40s} {ol:7.0f} {p50 * 1000:7.0f} {ol - p50 * 1000:8.0f}  {r['islenen']:>9d}/{isl:<9d}")
    print("Kapalı formüller (T = 33,3 ms, s = 50 ms): leaky=downstream  (K - 1/2)T + s; "
          "leaky=upstream  (K + 1)s - T/2 (ortalama).")
    for K in (1, 4):
        print(f"  K={K}: downstream {(K - 0.5) * T * 1000 + 50:6.1f} ms; upstream {(K + 1) * 50 - T * 500:6.1f} ms")
    return sonuc, modeller


# ------------------------------------------------------------------ 5. gerçek hat
def bolum5(sure=6.0):
    print("=== 5. Gerçek hat: PyAV kod çözme -> queue -> GPU'da NV12->RGB -> YOLO11n FP16 (batch 1, 640x640) ===")
    modelnn = m23.yolo_modeli()
    x = torch.zeros(1, 3, 640, 640, device="cuda", dtype=torch.half)
    with torch.no_grad():
        for _ in range(10):
            modelnn(x)
    torch.cuda.synchronize()
    cikarim_ms = []

    def tuket(b):
        a = time.perf_counter()
        nv = torch.from_numpy(b.veri).cuda(non_blocking=True)
        rgb = m23.nv12_rgb_gpu(nv, H, W) / 255.0
        xx = F.interpolate(rgb[None], size=(640, 640), mode="bilinear", align_corners=False).half()
        with torch.no_grad():
            modelnn(xx)
        torch.cuda.synchronize()
        cikarim_ms.append(1000 * (time.perf_counter() - a))

    print(f"{'ayar':34s} {'teklif':>6s} {'işlenen':>7s} {'atılan':>6s} {'PTS boşluk':>10s} {'yaş p50/p95 ms':>15s} {'iş ms/kare':>11s}")
    for ad, qa in [("queue varsayılan (leaky=no)", dict()),
                   ("queue 2, leaky=downstream", dict(buffers=2, bayt=0, sure_ns=0, leaky=2))]:
        cikarim_ms.clear()
        dur, yas = Durdur(), []
        src = CanliKaynak(dur, sure)
        q = Queue(dur, **qa)
        sink = AppSinkCb(dur, tuket, yas)
        bagla(src, q)
        bagla(q, sink)
        alinan = []
        sink.sink.add_probe(lambda b: alinan.append(b.idx))
        q.th.start()
        src.th.start()
        time.sleep(sure)
        dur.ev.set()
        q.th.join(timeout=2)
        src.th.join(timeout=2)
        y = [a[1] * 1000 for a in yas]
        bos = pts_bosluk(alinan)
        print(f"{ad:34s} {src.sayac_teklif:6d} {sink.islenen:7d} {q.atilan:6d} {len(bos):10d} "
              f"{np.percentile(y, 50):7.0f}/{np.percentile(y, 95):<7.0f} {np.mean(cikarim_ms):11.1f}")
    print(f"tepe GPU belleği (torch): {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB")


GST_ORNEKLERI = r"""
--- Aşağıdakiler bu makinede ÇALIŞTIRILMADI (GStreamer yok) ---
# 1) Öğe özelliklerini oku
gst-inspect-1.0 rtspsrc | findstr /i "latency drop-on-latency protocols"
gst-inspect-1.0 queue
gst-inspect-1.0 appsink
# 2) RTSP -> BGR kare, en yeni kareyi tut (masaüstü NVIDIA)
gst-launch-1.0 -v rtspsrc location=rtsp://KAMERA/akis latency=200 protocols=tcp ! rtph264depay ! h264parse ! nvh264dec ! queue max-size-buffers=2 leaky=downstream ! videoconvert ! video/x-raw,format=BGR ! appsink name=sink drop=true max-buffers=1 sync=false
# 3) Jetson
gst-launch-1.0 rtspsrc location=rtsp://KAMERA/akis latency=200 ! rtph264depay ! h264parse ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false
# 4) Hata ayıklama (PowerShell)
$env:GST_DEBUG = "3,rtspsrc:5"; gst-launch-1.0 ...
"""

PY_GST = r'''
import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst
import numpy as np
Gst.init(None)
hat = Gst.parse_launch("rtspsrc location=... latency=200 ! ... ! videoconvert ! video/x-raw,format=BGR ! appsink name=sink drop=true max-buffers=1 sync=false emit-signals=false")
sink = hat.get_by_name("sink")
sayac = {"gelen": 0, "son_pts": None, "bosluk": 0}
def prob(ped, bilgi):
    buf = bilgi.get_buffer()
    if sayac["son_pts"] is not None and buf.pts - sayac["son_pts"] > 1.5 * Gst.SECOND // 30:
        sayac["bosluk"] += round((buf.pts - sayac["son_pts"]) / (Gst.SECOND / 30)) - 1
    sayac["son_pts"] = buf.pts; sayac["gelen"] += 1
    return Gst.PadProbeReturn.OK
sink.get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, prob)
hat.set_state(Gst.State.PLAYING)
while True:
    ornek = sink.emit("try-pull-sample", 1 * Gst.SECOND)
    if ornek is None: continue
    buf, caps = ornek.get_buffer(), ornek.get_caps().get_structure(0)
    ok, m = buf.map(Gst.MapFlags.READ)
    kare = np.frombuffer(m.data, np.uint8).reshape(caps.get_value("height"), caps.get_value("width"), 3).copy()
    buf.unmap(m)
'''


# ------------------------------------------------------------------ şekil
def sekil(sonuc, modeller):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for r in sonuc:
        if r["yas"]:
            ax[0].plot([y[0] - r["yas"][0][0] + 0 for y in r["yas"]], [y[1] * 1000 for y in r["yas"]], label=r["ad"][:22], lw=1.1)
    ax[0].set_xlabel("yakalama anı (s)")
    ax[0].set_ylabel("işlenen karenin yaşı (ms)")
    ax[0].legend(fontsize=6)
    ax[0].set_title("Üretici 30 FPS, tüketici 20 FPS")
    ad = [r["ad"].split(",")[0][:18] for r in sonuc]
    kayip = [100 * (r["teklif"] - r["islenen"]) / r["teklif"] for r in sonuc]
    ax[1].barh(range(len(ad)), kayip)
    ax[1].set_yticks(range(len(ad)))
    ax[1].set_yticklabels(ad, fontsize=6)
    ax[1].set_xlabel("işlenmeyen kare oranı (%)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0024_kuyruk_ayarlari.png", dpi=130)


def main():
    np.random.seed(24)
    torch.manual_seed(24)
    print(f"av {av.__version__}, torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}; GStreamer: yok")
    video_hazirla()
    bolum1()
    bolum2()
    bolum3()
    sonuc, modeller = bolum4()
    sekil(sonuc, modeller)
    bolum5()
    print(GST_ORNEKLERI)
    print(PY_GST)


if __name__ == "__main__":
    main()
