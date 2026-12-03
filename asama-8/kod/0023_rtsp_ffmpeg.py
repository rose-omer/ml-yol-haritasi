"""Ders 0023: RTSP, FFmpeg ve donanım kod çözme (NVDEC).

Çalıştırma (GPU kuralıyla):
  araclar\\gpu_calistir.py asama-8\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-8\\kod\\0023_rtsp_ffmpeg.py
Geçici dosyalar yalnız asama-8/kod/cikti/tmp0023/ altına yazılır.

Bölümler:
  1. Sentetik 1080p video: H.264 (B yok / B=2, GOP 30 ve 120) ve H.265; boyut ve PSNR.
  2. Kare türleri, DTS/PTS sırası, kod çözücü gecikmesi.
  3. RTSP döngü içi (loopback): ffmpeg iticisi + PyAV dinleyicisi, TCP ve UDP.
  4. Paket kaybı: kayıp paketten sonra bozulma ve anahtar kareyle toparlanma.
  5. PTS'ten kare kaybı hesabı.
  6. Kod çözme hızı ve CPU: ffmpeg -benchmark (yazılım, NVDEC, sıfır kopya).
  7. NV12 -> RGB: CPU swscale ile GPU, aktarım maliyeti.
  8. Tampon birikmesi: FIFO ile en yeni kare.
  9. Çok akışlı kuyruklu hat ve batch'li çıkarım (YOLO11n).
"""
import os
import socket
import statistics as st
import subprocess
import sys
import threading
import time
import queue
from fractions import Fraction
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent
TMP = KOK / "cikti" / "tmp0023"
CIKTI = KOK / "cikti"
TMP.mkdir(parents=True, exist_ok=True)

import av
import cv2
import imageio_ffmpeg
import psutil
import torch
import torch.nn.functional as F

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
H, W, FPS, N_KARE = 1080, 1920, 30, 240
YOLO_PT = KOK.parent.parent / "asama-5" / "agirlik" / "ultralytics" / "yolo11n.pt"


# ---------------------------------------------------------------- 1. video
def taban_goruntu():
    rng = np.random.default_rng(23)
    dusuk = rng.integers(0, 256, (36, 64, 3), dtype=np.uint8)
    return cv2.resize(dusuk, (W, H), interpolation=cv2.INTER_CUBIC)


def kare_uret(taban, i):
    """i. kare: taban görüntü kayar, parlaklık gürültüsü ve hareketli kare eklenir."""
    img = np.roll(taban, (2 * i, 4 * i), axis=(0, 1)).astype(np.int16)
    gur = np.random.default_rng(1000 + i).integers(-3, 4, (H, W, 1), dtype=np.int16)
    img = np.clip(img + gur, 0, 255).astype(np.uint8)
    y0, x0 = 100 + (3 * i) % 800, 200 + (5 * i) % 1500
    img[y0:y0 + 120, x0:x0 + 160] = 255
    return img


VIDEOLAR = {
    # ad: (codec, GOP, B kare sayısı, crf)
    "h264_b0_g30": ("libx264", 30, 0, 23),
    "h264_b2_g30": ("libx264", 30, 2, 23),
    "h264_b0_g120": ("libx264", 120, 0, 23),
    "hevc_b2_g30": ("libx265", 30, 2, 28),
}


def video_yaz():
    taban = taban_goruntu()
    kaplar, akimlar, sure = {}, {}, {}
    for ad, (codec, gop, b, crf) in VIDEOLAR.items():
        k = av.open(str(TMP / f"{ad}.mp4"), "w")
        s = k.add_stream(codec, rate=FPS)
        s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        if codec == "libx264":
            p = f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes={b}"
            s.options = {"crf": str(crf), "preset": "veryfast", "x264-params": p}
        else:
            p = f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes={b}:log-level=error"
            s.options = {"crf": str(crf), "preset": "veryfast", "x265-params": p}
        kaplar[ad], akimlar[ad], sure[ad] = k, s, 0.0
    for i in range(N_KARE):
        fr = av.VideoFrame.from_ndarray(kare_uret(taban, i), format="rgb24")
        fr.pts, fr.time_base = i, Fraction(1, FPS)
        for ad in VIDEOLAR:
            t0 = time.perf_counter()
            for pk in akimlar[ad].encode(fr):
                kaplar[ad].mux(pk)
            sure[ad] += time.perf_counter() - t0
    for ad in VIDEOLAR:
        t0 = time.perf_counter()
        for pk in akimlar[ad].encode():
            kaplar[ad].mux(pk)
        sure[ad] += time.perf_counter() - t0
        kaplar[ad].close()
    return taban, sure


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def luma_yari(fr):
    """Karenin parlaklık düzlemini yarı ölçekte döndürür (bellek için)."""
    y = fr.to_ndarray(format="gray")
    return cv2.resize(y, (W // 2, H // 2), interpolation=cv2.INTER_AREA)


def bolum1(taban, sure):
    print("=== 1. Sentetik 1080p video, 240 kare, 30 FPS ===")
    print(f"{'video':14s} {'boyut_KB':>9s} {'Mb/s':>6s} {'KB/kare':>8s} {'kodlama_ms/kare':>16s} {'PSNR_dB':>8s}")
    ornek = list(range(5, N_KARE, 24))
    orijinal = {i: cv2.cvtColor(kare_uret(taban, i), cv2.COLOR_RGB2GRAY) for i in ornek}
    for ad in VIDEOLAR:
        yol = TMP / f"{ad}.mp4"
        kb = yol.stat().st_size / 1024
        mbps = yol.stat().st_size * 8 / (N_KARE / FPS) / 1e6
        c = av.open(str(yol))
        ps = []
        for fr in c.decode(video=0):
            i = int(round(fr.pts * fr.time_base * FPS))
            if i in orijinal:
                ps.append(psnr(luma_yari_tam(fr), orijinal[i]))
        c.close()
        print(f"{ad:14s} {kb:9.0f} {mbps:6.2f} {kb / N_KARE:8.1f} {1000 * sure[ad] / N_KARE:16.1f} {st.mean(ps):8.2f}")
    print("PSNR: 10 örnek karede, tam çözünürlükte parlaklık (Y) düzleminde, özgün kareye göre.")


def luma_yari_tam(fr):
    return fr.to_ndarray(format="gray")


# ---------------------------------------------------------------- 2. kare türleri
TUR = {1: "I", 2: "P", 3: "B"}


def bolum2():
    print("=== 2. Kare türleri, DTS/PTS ve kod çözücü gecikmesi (tek iş parçacığı) ===")
    for ad in ("h264_b0_g30", "h264_b2_g30"):
        c = av.open(str(TMP / f"{ad}.mp4"))
        s = c.streams.video[0]
        s.codec_context.thread_count = 1
        tb = float(s.time_base)
        paketler, kareler, ilk_cikis = [], [], None
        n_paket = 0
        for pk in c.demux(s):
            if pk.size:
                n_paket += 1
                paketler.append((pk.dts * tb * FPS, pk.pts * tb * FPS, pk.size, pk.is_keyframe))
            for fr in pk.decode():
                if ilk_cikis is None:
                    ilk_cikis = n_paket
                kareler.append((fr.pts * tb * FPS, TUR[int(fr.pict_type)], pk.pts))
        c.close()
        tur = {}
        pts_boyut = {round(p[1]): p[2] for p in paketler}
        for pi, t, _ in kareler:
            tur.setdefault(t, []).append(pts_boyut[round(pi)])
        print(f"-- {ad}: ilk kare {ilk_cikis}. paketten sonra çıktı; "
              f"ilk paketin pts-dts farkı {paketler[0][1] - paketler[0][0]:.1f} kare")
        print("   sıra  dts  pts  bayt  anahtar   (paket = kod çözme sırası)")
        for k, (d, p, b, an) in enumerate(paketler[:8]):
            print(f"   {k:4d} {d:4.0f} {p:4.0f} {b:6d}  {'I' if an else '-'}")
        print("   gösterim sırası, ilk 8 kare: " +
              " ".join(f"{round(pi)}{t}" for pi, t, _ in sorted(kareler[:8])))
        for t in sorted(tur):
            print(f"   {t}: {len(tur[t]):3d} kare, ortalama {st.mean(tur[t]) / 1024:7.1f} KB")



def paket_boyutlari(yol):
    c = av.open(str(yol))
    s = c.streams.video[0]
    I, P = [], []
    for pk in c.demux(s):
        if pk.size:
            (I if pk.is_keyframe else P).append(pk.size)
    c.close()
    return I, P


def bolum2b():
    print("=== 2b. GOP uzunluğu: bit hızı modeli ve RTP paket kaybı modeli (B kare yok) ===")
    I, P = paket_boyutlari(TMP / "h264_b0_g30.mp4")
    si, sp = st.mean(I), st.mean(P)
    print(f"g30: {len(I)} I kare ortalama {si / 1024:.1f} KB, {len(P)} P kare ortalama {sp / 1024:.1f} KB, oran {si / sp:.1f}")
    for g, ad in ((30, "h264_b0_g30"), (120, "h264_b0_g120")):
        tahmin = (si + (g - 1) * sp) / g * FPS * 8 / 1e6
        olculen = (TMP / f"{ad}.mp4").stat().st_size * 8 / (N_KARE / FPS) / 1e6
        print(f"G={g:3d}: model (S_I+(G-1)S_P)/G*fps = {tahmin:.2f} Mb/s, ölçülen {olculen:.2f} Mb/s")
    for mbps in (10, 100):
        print(f"I karenin iletim süresi {mbps} Mb/s bağlantıda: {si * 8 / (mbps * 1e6) * 1000:.1f} ms "
              f"(P kare: {sp * 8 / (mbps * 1e6) * 1000:.2f} ms)")
    ni, np_ = -(-int(si) // 1400), -(-int(sp) // 1400)
    print(f"RTP paketi 1400 bayt: I kare {ni} paket, P kare {np_} paket")
    print(f"{'G':>4s} {'kayıp oranı':>12s} {'bozuk kare %':>13s}")
    for g in (30, 120):
        for rho in (0.001, 0.01):
            temiz = [(1 - rho) ** (ni + j * np_) for j in range(g)]
            print(f"{g:4d} {rho:12.3f} {100 * (1 - np.mean(temiz)):13.1f}")


# ---------------------------------------------------------------- 3. RTSP
def port_bos(port):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def rtsp_dene(video, aktarim, port, saniye=5):
    """ffmpeg iticisi (-re) -> loopback RTSP -> PyAV dinleyicisi. Paket ve kare varış zamanlarını döndürür."""
    assert port >= 8100 and port_bos(port), f"port {port} uygun değil"
    url = f"rtsp://127.0.0.1:{port}/canli"
    it = {}

    def iti():
        time.sleep(1.0)
        it["p"] = subprocess.Popen(
            [FFMPEG, "-hide_banner", "-loglevel", "error", "-re", "-t", str(saniye), "-i", str(TMP / f"{video}.mp4"),
             "-c", "copy", "-f", "rtsp", "-rtsp_transport", aktarim, url],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    th = threading.Thread(target=iti, daemon=True)
    th.start()
    c = av.open(url, options={"rtsp_flags": "listen", "rtsp_transport": aktarim, "listen_timeout": "15"}, timeout=20)
    s = c.streams.video[0]
    s.codec_context.thread_count = 1
    kay = []
    try:
        for pk in c.demux(s):
            t = time.perf_counter()
            if pk.size == 0:
                continue
            for fr in pk.decode():
                kay.append((time.perf_counter(), fr.pts))
            _ = t
    except Exception as e:  # akış kapanırken bağlantı kesilir
        kay.append(("son", type(e).__name__))
    info = (s.codec_context.name, float(s.average_rate), s.time_base)
    try:
        c.close()
    except Exception:
        pass
    th.join()
    if "p" in it:
        try:
            it["p"].wait(timeout=10)
        except Exception:
            it["p"].kill()
    return kay, info


def bolum3():
    print("=== 3. RTSP döngü içi (127.0.0.1, port 8101+), ffmpeg -re itici, PyAV dinleyici ===")
    sonuc = {}
    for ad, video, aktarim, port in [("tcp_b0", "h264_b0_g30", "tcp", 8101), ("tcp_b2", "h264_b2_g30", "tcp", 8102),
                                      ("udp_b2", "h264_b2_g30", "udp", 8103)]:
        try:
            kay, info = rtsp_dene(video, aktarim, port)
        except Exception as e:
            print(f"{ad}: çalışmadı ({type(e).__name__}: {e})")
            continue
        son = [k for k in kay if k[0] == "son"]
        kare = [k for k in kay if k[0] != "son"]
        t = np.array([k[0] for k in kare])
        pts = [k[1] for k in kare]
        tb_ok = [p for p in pts if p is not None]
        dt = np.diff(t) * 1000
        ok = [(i, p) for i, p in enumerate(pts) if p is not None]
        adim = np.diff([p for _, p in ok])
        sapma = (t - t[0]) * 1000 - np.arange(len(t)) * 1000.0 / FPS
        sonuc[ad] = (len(kare), dt)
        print(f"{ad}: kodek {info[0]}, {len(kare)} kare alındı, PTS yok {len(pts) - len(ok)} kare, "
              f"PTS adımı {sorted(set(adim.tolist()))} (90 kHz), varış aralığı ortalama {dt.mean():.1f} ms, "
              f"std {dt.std():.1f} ms, en büyük {dt.max():.1f} ms; ideal 30 FPS çizelgesinden sapma ort {sapma.mean():.1f} ms, "
              f"en küçük {sapma.min():.1f} ms, en büyük {sapma.max():.1f} ms" + (f"; akış sonu: {son[0][1]}" if son else ""))
    print("Beklenen: 5 s x 30 FPS = 150 kare. ffmpeg -re ilk 0,5 s kadar veriyi hızlı yollar (başlangıç patlaması): ortalama aralık 33,3 ms altında kalır.")


# ---------------------------------------------------------------- 4. paket kaybı
def coz_luma(yol, atla=()):
    c = av.open(str(yol))
    s = c.streams.video[0]
    s.codec_context.thread_count = 1
    tb = float(s.time_base)
    cikti = {}
    for k, pk in enumerate(c.demux(s)):
        if k in atla:
            continue
        for fr in pk.decode():
            cikti[int(round(fr.pts * tb * FPS))] = luma_yari(fr)
    c.close()
    return cikti


def tur_listesi(yol):
    c = av.open(str(yol))
    s = c.streams.video[0]
    tb = float(s.time_base)
    t = {}
    for fr in c.decode(s):
        t[int(round(fr.pts * tb * FPS))] = TUR[int(fr.pict_type)]
    c.close()
    return t


def kayip_say(temiz, bozuk, esik=35.0):
    """Kayıp paketten sonra gelen kareleri temiz kodla karşılaştırır: eksik kare, PSNR < eşik kare."""
    eksik = [i for i in temiz if i not in bozuk]
    kotu = [i for i in sorted(bozuk) if psnr(temiz[i], bozuk[i]) < esik]
    return eksik, kotu


def bolum4():
    print("=== 4. Paket kaybı: kayıp paket ve anahtar kareyle toparlanma ===")
    sonuclar = {}
    yol0 = TMP / "h264_b0_g30.mp4"
    temiz0 = coz_luma(yol0)
    # 40. paket P karesi (GOP 30-59), 60. paket I karesi
    for ad, yol, temiz, at in [("g30,  P kaybı (paket 40)", yol0, temiz0, 40),
                               ("g30,  I kaybı (paket 60)", yol0, temiz0, 60),
                               ("g120, P kaybı (paket 40)", TMP / "h264_b0_g120.mp4", None, 40)]:
        if temiz is None:
            temiz = coz_luma(yol)
        bozuk = coz_luma(yol, atla={at})
        eksik, kotu = kayip_say(temiz, bozuk)
        sonuclar[ad] = (temiz, bozuk, at)
        ilk, son = (kotu[0], kotu[-1]) if kotu else (-1, -1)
        print(f"{ad}: eksik kare {len(eksik)}, PSNR<35 dB kare {len(kotu)} (kare {ilk}..{son})")
    temiz, bozuk, at = sonuclar["g30,  P kaybı (paket 40)"]
    print("PSNR (dB), g30 P kaybı: " + " ".join(
        f"{i}:{psnr(temiz[i], bozuk[i]):.1f}" for i in (38, 39, 41, 42, 45, 50, 58, 59, 60, 61)))
    # B kaybı: B=2 videoda B türü bir paketi at
    yol2 = TMP / "h264_b2_g30.mp4"
    tur = tur_listesi(yol2)
    temiz2 = coz_luma(yol2)
    c = av.open(str(yol2))
    s = c.streams.video[0]
    tb = float(s.time_base)
    pk_b = None
    for k, pk in enumerate(c.demux(s)):
        if pk.size and k > 40 and tur.get(int(round(pk.pts * tb * FPS))) == "B":
            pk_b = k
            break
    c.close()
    bozuk2 = coz_luma(yol2, atla={pk_b})
    eksik2, kotu2 = kayip_say(temiz2, bozuk2)
    print(f"g30, B=2, B kaybı (paket {pk_b}): eksik kare {len(eksik2)}, PSNR<35 dB kare {len(kotu2)}")
    return sonuclar


# ---------------------------------------------------------------- 5. PTS'ten kayıp
def pts_bosluk(pts_idx, adim=1):
    """Kare indeks dizisinden (PTS / kare süresi) kayıp kare sayısı ve boşluk yerleri."""
    kayip, yerler = 0, []
    for a, b in zip(pts_idx[:-1], pts_idx[1:]):
        k = int(round((b - a) / adim)) - 1
        if k > 0:
            kayip += k
            yerler.append((a, k))
    return kayip, yerler


def bolum5():
    print("=== 5. PTS boşluğundan kare kaybı ===")
    yol = TMP / "h264_b0_g30.mp4"
    rng = np.random.default_rng(23)
    atilan = sorted(rng.choice(np.arange(10, N_KARE - 10), size=12, replace=False).tolist())
    # tüm paketler P ya da I; I paketini atmadan P paketlerini at
    atilan = [a for a in atilan if a % 30 != 0]
    c = av.open(str(yol))
    s = c.streams.video[0]
    tb = float(s.time_base)
    alinan = []
    for k, pk in enumerate(c.demux(s)):
        if pk.size == 0 or k in atilan:
            continue
        alinan.append(int(round(pk.pts * tb * FPS)))
    c.close()
    kayip, yerler = pts_bosluk(alinan)
    print(f"atılan paket {len(atilan)}, PTS boşluğundan bulunan kayıp {kayip}, boşluk sayısı {len(yerler)}")
    print("doğru:", "evet" if kayip == len(atilan) else "hayır", "| atılanlar:", atilan)
    ardisik = [i for i in (50, 51) if i not in atilan]
    alinan2 = [i for i in range(N_KARE) if i not in (80, 81, 82)]
    k2, y2 = pts_bosluk(alinan2)
    print(f"ardışık 3 kare atılırsa: kayıp {k2}, tek boşluk {y2}")
    # gecikme bütçesi: ölçülen kod çözme + varsayılan kalemler
    return atilan


# ---------------------------------------------------------------- 6. kod çözme hızı
def ffmpeg_olc(girdi, onceki, tekrar):
    """ffmpeg -benchmark: (kare, rtime, utime+stime)."""
    kom = [FFMPEG, "-hide_banner", "-benchmark", "-stats", *onceki, "-stream_loop", str(tekrar - 1), "-i", str(girdi),
           "-f", "null", "-"]
    p = subprocess.run(kom, capture_output=True, text=True, encoding="utf-8", errors="replace")
    t = p.stderr
    import re
    kare = [int(m) for m in re.findall(r"frame=\s*(\d+)", t)]
    m = re.search(r"bench: utime=([\d.]+)s stime=([\d.]+)s rtime=([\d.]+)s", t)
    if not kare or not m:
        return None
    return kare[-1], float(m.group(3)), float(m.group(1)) + float(m.group(2))


def bolum6():
    print("=== 6. Kod çözme hızı ve CPU (ffmpeg -benchmark, 1080p, -f null) ===")
    print("Hız: 1 ve 8 tur kod çözmenin farkından (başlatma maliyeti elenir). CPU% = (utime+stime)/rtime, tek çekirdek = %100.")
    print(f"{'yöntem':44s} {'FPS':>7s} {'CPU%':>6s}")
    yollar = {"h264": TMP / "h264_b2_g30.mp4", "hevc": TMP / "hevc_b2_g30.mp4"}
    yontem = [
        ("h264 yazılım, 1 iş parçacığı", "h264", ["-threads", "1"]),
        ("h264 yazılım, otomatik iş parçacığı", "h264", []),
        ("h264 -hwaccel cuda (CPU'ya iner)", "h264", ["-hwaccel", "cuda"]),
        ("h264 -hwaccel cuda + çıktı cuda (sıfır kopya)", "h264", ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]),
        ("h264 -c:v h264_cuvid", "h264", ["-c:v", "h264_cuvid"]),
        ("hevc yazılım, otomatik iş parçacığı", "hevc", []),
        ("hevc -hwaccel cuda + çıktı cuda (sıfır kopya)", "hevc", ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]),
    ]
    sonuc = {}
    for ad, kodek, opt in yontem:
        a = ffmpeg_olc(yollar[kodek], opt, 1)
        b = ffmpeg_olc(yollar[kodek], opt, 8)
        if not a or not b:
            print(f"{ad:44s} çalışmadı")
            continue
        fps = (b[0] - a[0]) / (b[1] - a[1])
        cpu = 100 * (b[2] - a[2]) / (b[1] - a[1])
        sonuc[ad] = (fps, cpu)
        print(f"{ad:44s} {fps:7.0f} {cpu:6.0f}")
    print(f"Mantıksal çekirdek: {psutil.cpu_count()}; ffmpeg {Path(FFMPEG).name}")
    return sonuc


# ---------------------------------------------------------------- 7. NV12 -> RGB
def nv12_rgb_gpu(t, h, w):
    """t: (h*3/2, w) uint8 NV12, cuda. BT.601 sınırlı aralık, kroma en yakın komşu. Döner: (3,h,w) float 0..255."""
    y = t[:h].float()
    uv = t[h:].reshape(h // 2, w // 2, 2).float()
    u = uv[..., 0].repeat_interleave(2, 0).repeat_interleave(2, 1) - 128.0
    v = uv[..., 1].repeat_interleave(2, 0).repeat_interleave(2, 1) - 128.0
    yy = (y - 16.0) * 1.164384
    r = yy + 1.596027 * v
    g = yy - 0.391762 * u - 0.812968 * v
    b = yy + 2.017232 * u
    return torch.stack((r, g, b)).clamp_(0, 255)


def cuda_sure(fn, n=100, isin=10):
    for _ in range(isin):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


def bolum7():
    print("=== 7. NV12 -> RGB: CPU swscale ile GPU, aktarım maliyeti ===")
    yol = TMP / "h264_b0_g30.mp4"
    c = av.open(str(yol))
    kareler = []
    for fr in c.decode(video=0):
        kareler.append(fr)
        if len(kareler) == 8:
            break
    fr = kareler[-1]
    nv = fr.to_ndarray(format="nv12")
    rgb_cpu = fr.to_ndarray(format="rgb24")
    print(f"NV12 dizisi {nv.shape} {nv.nbytes / 1e6:.2f} MB; RGB24 {rgb_cpu.nbytes / 1e6:.2f} MB; "
          f"float32 RGB {H * W * 12 / 1e6:.2f} MB")
    tn = torch.from_numpy(nv).cuda()
    rgb_gpu = nv12_rgb_gpu(tn, H, W).permute(1, 2, 0).round().byte().cpu().numpy()
    fark = np.abs(rgb_gpu.astype(np.int16) - rgb_cpu.astype(np.int16))
    print(f"GPU dönüşümü ile swscale farkı: ortalama {fark.mean():.3f}, en büyük {fark.max()}, "
          f"farkı >2 olan piksel oranı {100 * (fark > 2).mean():.2f} %")
    # süreler
    t0 = time.perf_counter()
    for k in range(64):
        kareler[k % len(kareler)].to_ndarray(format="rgb24")
    cpu_ms = (time.perf_counter() - t0) / 64 * 1000
    bellek = torch.empty(nv.shape, dtype=torch.uint8).pin_memory()
    bellek.copy_(torch.from_numpy(nv))
    sayfa = torch.from_numpy(nv)
    rgbp = torch.empty((H, W, 3), dtype=torch.uint8).pin_memory()
    h2d_pinned = cuda_sure(lambda: tn.copy_(bellek, non_blocking=True))
    h2d_page = cuda_sure(lambda: tn.copy_(sayfa))
    gpu_donusum = cuda_sure(lambda: nv12_rgb_gpu(tn, H, W))
    rgb_t = nv12_rgb_gpu(tn, H, W).permute(1, 2, 0).contiguous().byte()
    d2h_rgb = cuda_sure(lambda: rgbp.copy_(rgb_t, non_blocking=True))
    d2h_nv12 = cuda_sure(lambda: bellek.copy_(tn, non_blocking=True))
    print(f"CPU swscale NV12->RGB24 (PyAV to_ndarray, 8 kare döngüsü): {cpu_ms:.2f} ms")
    print(f"NV12 CPU->GPU, sabitlenmemiş bellek:  {h2d_page:.3f} ms ({nv.nbytes / h2d_page / 1e6:.1f} GB/s)")
    print(f"NV12 CPU->GPU, sabitlenmiş bellek:    {h2d_pinned:.3f} ms ({nv.nbytes / h2d_pinned / 1e6:.1f} GB/s)")
    print(f"NV12 GPU->CPU, sabitlenmiş bellek:    {d2h_nv12:.3f} ms")
    print(f"RGB24 GPU->CPU, sabitlenmiş bellek:   {d2h_rgb:.3f} ms ({rgb_cpu.nbytes / d2h_rgb / 1e6:.1f} GB/s)")
    print(f"GPU'da NV12->RGB (torch, float32):    {gpu_donusum:.3f} ms")
    bayt = H * W * 1.5
    print(f"Bant genişliği gereksinimi, 1080p NV12 x 30 FPS x 16 akış: {bayt * 30 * 16 / 1e9:.2f} GB/s")
    return None


# ---------------------------------------------------------------- 8. tampon birikmesi
def tampon_benzetimi(uretici_fps=30, tuketici_ms=50, sure=6.0, mod="fifo"):
    """Üretici 30 FPS kare basar; tüketici her kareye tuketici_ms harcar. Tüketimdeki kare yaşı (ms) döner."""
    q = queue.Queue() if mod == "fifo" else queue.Queue(maxsize=1)
    dur = threading.Event()

    def uret():
        t0 = time.perf_counter()
        i = 0
        while not dur.is_set():
            hedef = t0 + i / uretici_fps
            time.sleep(max(0.0, hedef - time.perf_counter()))
            kare = (i, time.perf_counter())
            if mod == "fifo":
                q.put(kare)
            else:
                try:
                    q.put_nowait(kare)
                except queue.Full:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                    q.put_nowait(kare)
            i += 1

    th = threading.Thread(target=uret, daemon=True)
    th.start()
    t0 = time.perf_counter()
    yas, atlanan_son, islenen = [], 0, 0
    while time.perf_counter() - t0 < sure:
        try:
            i, t = q.get(timeout=1)
        except queue.Empty:
            continue
        yas.append((time.perf_counter() - t0, (time.perf_counter() - t) * 1000, i))
        time.sleep(tuketici_ms / 1000)
        islenen += 1
    dur.set()
    th.join()
    return yas


def bolum8():
    print("=== 8. Tampon birikmesi: üretici 30 FPS, tüketici 50 ms/kare (20 FPS) ===")
    sonuc = {}
    for mod in ("fifo", "son"):
        yas = tampon_benzetimi(mod=mod)
        sonuc[mod] = yas
        a = np.array([y[1] for y in yas])
        t = np.array([y[0] for y in yas])
        satir = " ".join(f"{t_:.1f}s:{a[np.argmin(np.abs(t - t_))]:.0f}" for t_ in (0.5, 2, 4, 5.5))
        atlanan = yas[-1][2] + 1 - len(yas)
        print(f"{'FIFO (sınırsız kuyruk)' if mod == 'fifo' else 'yalnız en yeni kare':24s} kare yaşı ms [{satir}] "
              f"işlenen {len(yas)}, ilk-son kare no farkı {yas[-1][2] - yas[0][2] + 1}")
    return sonuc


# ---------------------------------------------------------------- 9. çok akış, batch
def yolo_modeli():
    from ultralytics import YOLO
    m = YOLO(str(YOLO_PT)).model.cuda().half().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def akis_is(yol, kod, kuyruk, dur, no):
    c = av.open(str(yol))
    s = c.streams.video[0]
    if kod == "cuvid":
        cc = av.codec.CodecContext.create("h264_cuvid", "r")
        cc.extradata = s.codec_context.extradata
    else:
        cc = s.codec_context
        cc.thread_count = 2
    while not dur.is_set():
        c.seek(0)
        for pk in c.demux(s):
            if dur.is_set():
                break
            if pk.size == 0:
                continue
            for fr in cc.decode(pk):
                kuyruk.put((no, time.perf_counter(), fr.to_ndarray(format="nv12")))
    c.close()


def coklu_akis(model, kod, batch, n_akis=4, sure=8.0):
    yol = TMP / "h264_b0_g30.mp4"
    kuyruk = queue.Queue(maxsize=32)
    dur = threading.Event()
    ths = [threading.Thread(target=akis_is, args=(yol, kod, kuyruk, dur, i), daemon=True) for i in range(n_akis)]
    proc = psutil.Process()
    torch.cuda.reset_peak_memory_stats()
    # ısınma (kod çözme iş parçacıkları ısınmadan sonra başlar)
    x = torch.zeros(batch, 3, 640, 640, device="cuda", dtype=torch.half)
    with torch.no_grad():
        for _ in range(5):
            model(x)
    torch.cuda.synchronize()
    for t in ths:
        t.start()
    cpu0, t0 = sum(proc.cpu_times()[:2]), time.perf_counter()
    sayi = [0] * n_akis
    gecikme, kuyruk_en = [], 0
    while time.perf_counter() - t0 < sure:
        parti = []
        try:
            parti.append(kuyruk.get(timeout=1))
        except queue.Empty:
            continue
        while len(parti) < batch:
            try:
                parti.append(kuyruk.get(timeout=0.03))
            except queue.Empty:
                break
        kuyruk_en = max(kuyruk_en, kuyruk.qsize())
        nv = torch.from_numpy(np.stack([p[2] for p in parti])).cuda(non_blocking=True)
        imgs = []
        for k in range(nv.shape[0]):
            rgb = nv12_rgb_gpu(nv[k], H, W) / 255.0
            imgs.append(F.interpolate(rgb[None], size=(640, 640), mode="bilinear", align_corners=False))
        x = torch.cat(imgs).half()
        with torch.no_grad():
            model(x)
        torch.cuda.synchronize()
        tt = time.perf_counter()
        for p in parti:
            sayi[p[0]] += 1
            gecikme.append((tt - p[1]) * 1000)
    gecen = time.perf_counter() - t0
    cpu = 100 * (sum(proc.cpu_times()[:2]) - cpu0) / gecen
    dur.set()
    for t in ths:
        t.join(timeout=5)
    while not kuyruk.empty():
        kuyruk.get_nowait()
    toplam = sum(sayi)
    return toplam / gecen, [s / gecen for s in sayi], np.percentile(gecikme, 50), np.percentile(gecikme, 95), \
        cpu, torch.cuda.max_memory_allocated() / 2 ** 20, kuyruk_en


def bolum9():
    print("=== 9. Dört akış -> kuyruk -> batch'li YOLO11n (FP16, 640x640, NMS yok) ===")
    print("Akış kaynağı: yerel dosya, kod çözme en hızlı gidişle. Ağırlık: yolo11n.pt. Ön işlem: GPU'da NV12->RGB + yeniden boyutlama.")
    m = yolo_modeli()
    nv = torch.zeros(1620, 1920, dtype=torch.uint8, device="cuda")
    on = cuda_sure(lambda: F.interpolate(nv12_rgb_gpu(nv, H, W)[None] / 255.0, size=(640, 640), mode="bilinear"), n=50)
    for b in (1, 4):
        xb = torch.zeros(b, 3, 640, 640, device="cuda", dtype=torch.half)
        with torch.no_grad():
            ms = cuda_sure(lambda: m(xb), n=50)
        print(f"yalnız model, batch {b}: {ms:.2f} ms ({1000 * b / ms:.0f} kare/s); ön işlem (NV12->RGB + boyutlama) kare başına {on:.2f} ms")
    print(f"{'kod çözme':10s} {'batch':>5s} {'toplam FPS':>11s} {'akış başına FPS':>28s} {'gecikme p50/p95 ms':>20s} "
          f"{'CPU%':>6s} {'tepe GPU MB':>11s} {'kuyruk':>6s}")
    sonuc = {}
    for kod, batch in [("yazılım", 1), ("yazılım", 4), ("cuvid", 1), ("cuvid", 4)]:
        try:
            top, ak, p50, p95, cpu, mb, kq = coklu_akis(m, "cuvid" if kod == "cuvid" else "sw", batch)
        except Exception as e:
            print(f"{kod:10s} {batch:5d} çalışmadı ({type(e).__name__}: {e})")
            continue
        sonuc[(kod, batch)] = top
        print(f"{kod:10s} {batch:5d} {top:11.1f} {' '.join(f'{a:6.1f}' for a in ak):>28s} "
              f"{p50:9.0f}/{p95:<9.0f} {cpu:6.0f} {mb:11.0f} {kq:6d}")
    return sonuc



# ---------------------------------------------------------------- 10. OpenCV VideoCapture
class SonKareOkuyucu:
    """Arka planda sürekli okur, yalnız en yeni kareyi tutar; kopunca üstel bekleyişle yeniden bağlanır.

    RTSP için yol örneği: rtsp://kamera/akis; seçenekler OPENCV_FFMPEG_CAPTURE_OPTIONS ortam değişkeniyle
    açılıştan önce verilir (örn. "rtsp_transport;tcp|timeout;5000000", zaman aşımı mikrosaniye).
    """

    def __init__(self, yol, secenek="rtsp_transport;tcp|timeout;5000000"):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = secenek
        self.yol, self.son, self.dur = str(yol), None, threading.Event()
        self.baglanti, self.kopma, self.okunan = 0, 0, 0
        self.th = threading.Thread(target=self._calis, daemon=True)
        self.th.start()

    def _calis(self):
        bekle = 0.25
        while not self.dur.is_set():
            cap = cv2.VideoCapture(self.yol, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap.release()
                time.sleep(bekle)
                bekle = min(bekle * 2, 5.0)
                continue
            self.baglanti += 1
            bekle = 0.25
            while not self.dur.is_set():
                ok, kare = cap.read()
                if not ok:
                    self.kopma += 1
                    break
                self.okunan += 1
                self.son = (self.okunan, time.perf_counter(), kare)
            cap.release()

    def kapat(self):
        self.dur.set()
        self.th.join(timeout=10)


def bolum10():
    print("=== 10. OpenCV VideoCapture ile en yeni kare okuyucusu ve yeniden bağlanma (yerel dosya) ===")
    print("Not: döngü içi RTSP ile OpenCV bağlantısı bu makinede kurulamadı (dinleyici kipi yanıt vermedi); "
          "OpenCV'nin RTSP tampon davranışı ölçülmedi. Aşağıdaki sınama dosya kaynağıyla yapılır.")
    yol = TMP / "h264_b0_g30.mp4"
    ok_ = SonKareOkuyucu(yol, "threads;1")
    t0, gor, yas = time.perf_counter(), [], []
    while time.perf_counter() - t0 < 4.0:
        time.sleep(0.05)
        if ok_.son is not None:
            no, t, _ = ok_.son
            gor.append(no)
            yas.append((time.perf_counter() - t) * 1000)
    ok_.kapat()
    gor = np.array(gor)
    print(f"4 s'de okuyucu {ok_.okunan} kare çözdü ({ok_.okunan / 4:.0f} kare/s), dosya sonunda {ok_.kopma} kopma, "
          f"{ok_.baglanti} bağlantı; tüketici 20 Hz yoklayınca {len(set(gor.tolist()))} ayrı kare gördü; "
          f"görülen karenin yaşı ortalama {np.mean(yas):.0f} ms, en büyük {np.max(yas):.0f} ms")


# ---------------------------------------------------------------- şekiller
def sekiller(kayip, tampon):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for ad, (temiz, bozuk, at) in kayip.items():
        ks = sorted(bozuk)
        ax[0].plot(ks, [psnr(temiz[i], bozuk[i]) for i in ks], label=ad, lw=1.2)
    ax[0].set_xlim(30, 140)
    ax[0].set_ylim(10, 100)
    ax[0].set_xlabel("kare no")
    ax[0].set_ylabel("PSNR (dB), temiz kod çözmeye göre")
    ax[0].legend(fontsize=7)
    ax[0].set_title("Kayıp paketten sonra bozulma")
    for mod, ad in (("fifo", "FIFO"), ("son", "en yeni kare")):
        yas = tampon[mod]
        ax[1].plot([y[0] for y in yas], [y[1] for y in yas], label=ad)
    ax[1].set_xlabel("zaman (s)")
    ax[1].set_ylabel("tüketilen karenin yaşı (ms)")
    ax[1].legend()
    ax[1].set_title("Üretici 30 FPS, tüketici 20 FPS")
    fig.tight_layout()
    fig.savefig(CIKTI / "0023_kayip_ve_tampon.png", dpi=130)


def main():
    if "--opencv" in sys.argv:
        bolum10()
        return
    if "--bolum2" in sys.argv:
        bolum2()
        return
    np.random.seed(23)
    torch.manual_seed(23)
    print(f"av {av.__version__}, OpenCV {cv2.__version__}, torch {torch.__version__}, torchvision "
          f"{__import__('torchvision').__version__}, GPU {torch.cuda.get_device_name(0)}")
    print(f"ffmpeg ikilisi: {Path(FFMPEG).name}; PyAV kütüphaneleri: libavcodec {av.library_versions['libavcodec'][0]}."
          f"{av.library_versions['libavcodec'][1]}")
    T0 = time.perf_counter()

    def zaman(ad):
        print(f"[{ad} bitti, toplam {time.perf_counter() - T0:.0f} sn]", flush=True)

    taban, sure = video_yaz()
    zaman("video")
    bolum1(taban, sure)
    bolum2()
    bolum2b()
    zaman("1-2")
    bolum3()
    zaman("3")
    kayip = bolum4()
    bolum5()
    zaman("4-5")
    bolum6()
    zaman("6")
    bolum7()
    tampon = bolum8()
    zaman("7-8")
    bolum9()
    zaman("9")
    sekiller(kayip, tampon)
    print(f"tepe GPU belleği (torch): {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB")


if __name__ == "__main__":
    main()
