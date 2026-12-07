"""Ders 0027: Jetson: güç modu, bellek ve sıcaklık (Jetson cihazı bu makinede YOK).

Bu betik Jetson'da çalıştırılmadı. Yaptığı:
  A  elle örnek sayıları (termal RC modeli, FPS/W, bellek, DLA'ya geri düşme)           [CPU]
  B  tegrastats biçiminde SENTETİK örnek günlük üretir (termal RC + DVFS benzetimi; parametreler
     varsayımdır, Jetson'dan alınmadı), tegrastats ayrıştırıcısıyla CSV'ye çevirir, kısma başlangıcını
     günlükten bulur, çözümsel t* ile karşılaştırır                                       [CPU]
  C  iki güç modu x üç model boyutu tarama tablosu (örnek günlükten) ve FPS/W kararı     [CPU]
  D  BU makinedeki gerçek RTX 5070 Ti üzerinde ölçüm: YOLO11 n/s/m FP16 batch 8; FPS, nvidia-smi gücü,
     sıcaklığı, saati, tepe bellek; 1080p NV12 batch'inin ana bellekten GPU'ya kopya maliyeti    [GPU]
  E  TensorRT: num_DLA_cores ve can_run_on_DLA sonucu (bu makinede DLA yok)               [CPU]
  F  Jetson'da çalıştırılacak komutlar ve gerçek tarama işlevi (çalıştırılmadı); PNG

Çalıştırma (cwd = ml-yol-haritasi):
  PY=asama-8/.venv-gpu/Scripts/python.exe
  $PY araclar/gpu_calistir.py $PY -X utf8 -u asama-8/kod/0027_jetson_tegrastats_tarama.py > asama-8/kod/cikti/0027_cikti.txt
Geçici dosyalar yalnız asama-8/kod/cikti/tmp0027/ altında.
"""
import csv
import math
import os
import re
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
CIKTI = KOK / "cikti"
TMP = CIKTI / "tmp0027"
TMP.mkdir(parents=True, exist_ok=True)
SEED = 27
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- varsayım parametreleri (Jetson'dan ALINMADI)
PSTAT, PDYN = 3.0, 22.0        # W: durağan güç; tam saatte tam etkinlikte dinamik güç
TA, RTH, TAU = 30.0, 3.0, 60.0  # C ortam; C/W ısıl direnç (zayıf pasif soğutma); s zaman sabiti
CAP = TAU / RTH                 # J/C ısıl sığa
TTHR, TREL = 85.0, 83.0         # C kısma eşiği ve bırakma eşiği (örnek)
GPU_MHZ = 918                   # örnek en yüksek GPU saati
MODLAR = {"MAXN": 1.0, "15W": ((15.0 - PSTAT) / PDYN) ** (1 / 3)}   # saat çarpanı s_max; 15 W: en ağır modelde 15 W
MODELLER = {"n": dict(a=0.6, fps0=410.0, map=0.395),   # a: etkinlik; fps0: s=1'de FPS (varsayım);
            "s": dict(a=0.8, fps0=230.0, map=0.470),   # map: ÖRNEK doğruluk, ölçülmedi
            "m": dict(a=1.0, fps0=105.0, map=0.515)}
SURE = 300


def guc(s, a):
    return PSTAT + a * PDYN * s ** 3


def tsonsuz(P):
    return TA + P * RTH


def s_surdur(a):
    """T_sonsuz = TTHR olan saat çarpanı."""
    p_izin = (TTHR - TA) / RTH
    return ((p_izin - PSTAT) / (a * PDYN)) ** (1 / 3)


# ================================================================= A: elle örnek
def bolum_a():
    print("=== A: elle örnek (ara sayılar) ===")
    print(f"varsayım: P_stat={PSTAT} W, P_dyn={PDYN} W, T_a={TA} C, R_th={RTH} C/W, tau={TAU} s -> C={CAP:.1f} J/C, "
          f"T_esik={TTHR} C")
    a, f0 = MODELLER["m"]["a"], MODELLER["m"]["fps0"]
    print("-- 1) güç ve kararlı sıcaklık: model m, MAXN (s=1)")
    P = guc(1.0, a)
    Tinf = tsonsuz(P)
    T0 = tsonsuz(PSTAT)
    print(f"P = {PSTAT} + {a}*{PDYN}*1^3 = {P:.2f} W;  T_inf = {TA} + {P:.2f}*{RTH} = {Tinf:.2f} C;  "
          f"T_0 (boşta) = {TA} + {PSTAT}*{RTH} = {T0:.2f} C")
    print("-- 2) kısmaya kadar süre")
    tstar = TAU * math.log((Tinf - T0) / (Tinf - TTHR))
    print(f"t* = tau*ln((T_inf-T_0)/(T_inf-T_esik)) = {TAU}*ln(({Tinf:.2f}-{T0:.2f})/({Tinf:.2f}-{TTHR})) = "
          f"{TAU}*ln({(Tinf - T0) / (Tinf - TTHR):.4f}) = {tstar:.2f} s")
    print("-- 3) sürdürülebilir saat ve FPS")
    p_izin = (TTHR - TA) / RTH
    ss = s_surdur(a)
    print(f"P_izin = (T_esik-T_a)/R_th = ({TTHR}-{TA})/{RTH} = {p_izin:.2f} W;  "
          f"s_s = ((P_izin-P_stat)/(a*P_dyn))^(1/3) = (({p_izin:.2f}-{PSTAT})/{a * PDYN:.1f})^(1/3) = {ss:.4f}")
    print(f"FPS_s = {f0}*{ss:.4f} = {f0 * ss:.2f};  düşüş = {100 * (1 - ss):.1f}%;  FPS/W = {f0 * ss:.2f}/{p_izin:.2f} = "
          f"{f0 * ss / p_izin:.3f}")
    print("-- 4) FPS/W saatle: FPS ~ s, P - P_stat ~ s^3 (P_stat küçükse FPS/W ~ 1/s^2)")
    for s in (1.0, MODLAR["15W"], 0.6):
        P = guc(s, a)
        print(f"s={s:.4f}: P={P:.2f} W, FPS={f0 * s:.1f}, FPS/W={f0 * s / P:.3f}")
    print("-- 5) DLA geri düşme (varsayımsal sayılar): GPU'da tüm ağ 9,0 ms; DLA'da %80 katman 14,0 ms, kalan %20 GPU'da 1,8 ms, "
          "2 geçişte 0,4 ms")
    tg, td, tgk, tx = 9.0, 14.0, 1.8, 0.4
    gec = td + tgk + 2 * tx
    print(f"gecikme = {td}+{tgk}+2*{tx} = {gec:.1f} ms (GPU'ya göre {gec / tg:.2f} kat); işlem hızı (boru hattı) = "
          f"min(1/{td}, 1/({tgk}+{2 * tx})) = {1000 / max(td, tgk + 2 * tx):.1f} kare/s DLA, GPU yükü {tgk + 2 * tx:.1f} ms/kare "
          f"(tam ağ {tg} ms/kare)")
    print("   GPU serbest kalan zaman: " f"{tg - (tgk + 2 * tx):.1f} ms/kare -> başka işe verilir")
    print("-- 6) kareyi kopyalamak: 1080p NV12 = 1920*1080*1.5 =", 1920 * 1080 * 3 // 2, "bayt =",
          f"{1920 * 1080 * 1.5 / 2 ** 20:.3f} MiB; 4K NV12 = {3840 * 2160 * 1.5 / 2 ** 20:.3f} MiB")
    print(f"   16 akış x 30 kare/s x {1920 * 1080 * 1.5 / 2 ** 20:.3f} MiB = "
          f"{16 * 30 * 1920 * 1080 * 1.5 / 2 ** 30:.3f} GiB/s kopya (ayrık GPU'da PCIe'den geçer; Jetson'da sıfır kopya)")


# ================================================================= B: örnek günlük + ayrıştırıcı
def benzet(mod, model, sure=SURE):
    """Termal RC + kısma benzetimi. Döner: satırlar, fps listesi, kısma başlangıcı (benzetimden)."""
    smax, md = MODLAR[mod], MODELLER[model]
    T = tsonsuz(PSTAT)
    kisma, ilk = False, None
    satirlar, fps = [], []
    ram_taban = 3900 + {"n": 0, "s": 90, "m": 310}[model]
    for t in range(sure):
        if not kisma and T >= TTHR:
            kisma = True
            ilk = t
        elif kisma and T < TREL:
            kisma = False
        s = min(smax, s_surdur(md["a"])) if kisma else smax
        P = guc(s, md["a"])
        T = T + (P - (T - TA) / RTH) / CAP
        Pn = P * (1 + rng.normal(0, 0.01))
        Tn = T + rng.normal(0, 0.15)
        f = md["fps0"] * s * (1 + rng.normal(0, 0.01))
        mhz = int(round(GPU_MHZ * s))
        cpu = " ".join(f"{int(rng.integers(25, 45))}%@1344" for _ in range(8))
        gpuu = min(99, int(rng.normal(97, 1.0)))
        zaman = time.strftime("%m-%d-%Y %H:%M:%S", time.gmtime(1796292000 + t))
        pcpu = 1.2 + 0.4 * rng.random()
        satirlar.append(
            f"{zaman} RAM {ram_taban + int(rng.integers(0, 6))}/15656MB (lfb 6x4MB) SWAP 0/7828MB (cached 0MB) "
            f"CPU [{cpu}] EMC_FREQ 31%@3199 GR3D_FREQ {gpuu}%@[{mhz}] VIC_FREQ 115 APE 200 "
            f"CPU@{Tn - 4:.1f}C SOC2@{Tn - 8:.0f}C SOC0@{Tn - 7:.1f}C gpu@{Tn - 2:.1f}C tj@{Tn:.1f}C SOC1@{Tn - 8:.0f}C "
            f"VDD_IN {int(Pn * 1000)}mW/{int(Pn * 1000)}mW VDD_CPU_CV {int(pcpu * 1000)}mW/{int(pcpu * 1000)}mW "
            f"VDD_SOC {int(1100 + 80 * rng.random())}mW/1150mW")
        fps.append(f)
    return satirlar, fps, ilk


RE_ZAMAN = re.compile(r"^(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)")
RE_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
RE_GR3D = re.compile(r"GR3D_FREQ (\d+)%(?:@\[?(\d+)\]?)?")
RE_TJ = re.compile(r"\btj@(-?[\d.]+)C")
RE_GPU = re.compile(r"\bgpu@(-?[\d.]+)C", re.I)
RE_VDDIN = re.compile(r"\bVDD_IN (\d+)mW/(\d+)mW")


def tegrastats_ayristir(satirlar):
    """tegrastats satırlarını sözlüklere çevirir. Eksik alan -> nan (JetPack sürümüne göre alanlar değişir)."""
    nan = float("nan")
    cikti = []
    for i, s in enumerate(satirlar):
        def al(rx, g=1, d=nan):
            m = rx.search(s)
            return float(m.group(g)) if m and m.group(g) is not None else d
        cikti.append(dict(t=i, ram_kul=al(RE_RAM, 1), ram_top=al(RE_RAM, 2), gr3d_yuzde=al(RE_GR3D, 1),
                          gr3d_mhz=al(RE_GR3D, 2), gpu_c=al(RE_GPU), tj_c=al(RE_TJ), vdd_in_w=al(RE_VDDIN, 1) / 1000))
    return cikti


def kisma_baslangici(satir_dict, esik=0.03):
    """Günlükten: GPU saati ilk örneğin esik oranı kadar altına inen ilk saniye (kısma ya da mod değişimi)."""
    f0 = st.median(r["gr3d_mhz"] for r in satir_dict[:5])
    for r in satir_dict:
        if r["gr3d_mhz"] < f0 * (1 - esik):
            return r["t"]
    return None


def bolum_b_c():
    print("\n=== B: SENTETİK örnek günlük (Jetson'dan alınmadı) ve tegrastats ayrıştırıcı ===")
    tum, sonuc = [], []
    for mod in MODLAR:
        for model in MODELLER:
            sat, fps, ilk_sim = benzet(mod, model)
            tum.append((mod, model, sat))
            d = tegrastats_ayristir(sat)
            ilk_gunluk = kisma_baslangici(d)
            md = MODELLER[model]
            Pk = guc(MODLAR[mod], md["a"])
            Tinf = tsonsuz(Pk)
            T0 = tsonsuz(PSTAT)
            t_coz = TAU * math.log((Tinf - T0) / (Tinf - TTHR)) if Tinf > TTHR else None
            son = slice(-60, None)
            sonuc.append(dict(mod=mod, model=model, fps_ilk=st.mean(fps[:20]), fps_son=st.mean(fps[son]),
                              w_son=st.mean(r["vdd_in_w"] for r in d[son]), tj_maks=max(r["tj_c"] for r in d),
                              mhz_son=st.mean(r["gr3d_mhz"] for r in d[son]), ilk_gunluk=ilk_gunluk,
                              ilk_sim=ilk_sim, t_coz=t_coz, map=md["map"], fps_seri=fps, tj_seri=[r["tj_c"] for r in d]))
    log = CIKTI / "0027_ornek_tegrastats.log"
    log.write_text("\n".join(s for _, _, sat in tum for s in sat) + "\n", encoding="utf-8")
    print(f"günlük: {log.name}, {sum(len(s) for _, _, s in tum)} satır (6 koşu x {SURE} s, 1 s aralık)")
    print("örnek satır (MAXN, m, 1. saniye):")
    print("  " + tum[2][2][0])
    print("örnek satır (MAXN, m, 200. saniye):")
    print("  " + tum[2][2][200])
    # CSV
    csvy = CIKTI / "0027_tegrastats.csv"
    alan = ["mod", "model", "t", "ram_kul", "ram_top", "gr3d_yuzde", "gr3d_mhz", "gpu_c", "tj_c", "vdd_in_w"]
    with open(csvy, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=alan)
        w.writeheader()
        n = 0
        for mod, model, sat in tum:
            for r in tegrastats_ayristir(sat):
                w.writerow(dict(mod=mod, model=model, **r))
                n += 1
    print(f"CSV: {csvy.name}, {n} satır; ilk satır ayrıştırma sonucu:")
    r0 = tegrastats_ayristir(tum[2][2][:1])[0]
    print("  " + ", ".join(f"{k}={v}" for k, v in r0.items()))
    # eksik alan sınaması
    r1 = tegrastats_ayristir(["RAM 100/200MB GR3D_FREQ 0%"])[0]
    print("eksik alanlı satır (GR3D_FREQ 0%, sıcaklık yok): gr3d_mhz=", r1["gr3d_mhz"], " tj_c=", r1["tj_c"], "(nan beklenir)")
    print("\nKısma başlangıcı: günlükten (GPU saati %3 düştüğü ilk saniye), benzetimden ve çözümsel t*")
    print("mod   model  T_inf(C)  t*_cozumsel(s)  ilk_gunluk(s)  ilk_benzetim(s)")
    for r in sonuc:
        Tinf = tsonsuz(guc(MODLAR[r["mod"]], MODELLER[r["model"]]["a"]))
        tc = f"{r['t_coz']:.1f}" if r["t_coz"] else "-"
        print(f"{r['mod']:<5} {r['model']:<5} {Tinf:8.1f}  {tc:>14}  {str(r['ilk_gunluk']):>13}  {str(r['ilk_sim']):>14}")
    print("\n=== C: tarama tablosu (sentetik günlükten; son 60 s ortalaması = kararlı durum) ===")
    print("mod   model  s_max   FPS_ilk  FPS_kararli  dusus%  W_kararli  FPS/W   tj_maks(C)  GPU_MHz_son  mAP(ornek)")
    for r in sonuc:
        dus = 100 * (1 - r["fps_son"] / r["fps_ilk"])
        print(f"{r['mod']:<5} {r['model']:<5}  {MODLAR[r['mod']]:.3f}  {r['fps_ilk']:7.1f}  {r['fps_son']:11.1f}  {dus:6.1f}  "
              f"{r['w_son']:9.2f}  {r['fps_son'] / r['w_son']:6.2f}  {r['tj_maks']:10.1f}  {r['mhz_son']:11.0f}  {r['map']:.3f}")
    # karar
    hedef_fps, harita = 100.0, 0.45
    print(f"\nKarar kuralı: kararlı FPS >= {hedef_fps:.0f} ve mAP >= {harita}; en büyük FPS/W kazanır")
    aday = [r for r in sonuc if r["fps_son"] >= hedef_fps and r["map"] >= harita]
    for r in sonuc:
        durum = "geçer" if r in aday else "elenir (" + ("FPS" if r["fps_son"] < hedef_fps else "mAP") + ")"
        print(f"  {r['mod']:<5} {r['model']:<2} FPS/W={r['fps_son'] / r['w_son']:6.2f}  {durum}")
    en = max(aday, key=lambda r: r["fps_son"] / r["w_son"])
    print(f"seçim: model {en['model']}, mod {en['mod']} (FPS/W {en['fps_son'] / en['w_son']:.2f}, kararlı FPS {en['fps_son']:.1f})")
    # ilk-FPS tuzağı: mAP tabanı 0,50 iken yalnız model m geçer
    print("Tuzak sınaması: mAP >= 0.50 ve FPS >= 100")
    for ad_, anahtar in (("ilk 20 s FPS", "fps_ilk"), ("kararlı FPS", "fps_son")):
        gecen = [f"{r['mod']}/{r['model']} ({r[anahtar]:.1f})" for r in sonuc if r["map"] >= 0.50 and r[anahtar] >= hedef_fps]
        print(f"  {ad_}: geçen = {gecen if gecen else 'hiçbiri'}")
    return sonuc


# ================================================================= D: bu makinedeki GPU ölçümü
class Izle:
    def __init__(self):
        self.satir, self.dur = [], False
        self.p = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=power.draw,temperature.gpu,clocks.sm,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits", "-lms", "500"], stdout=subprocess.PIPE, text=True)
        self.th = threading.Thread(target=self._oku, daemon=True)
        self.th.start()

    def _oku(self):
        for s in self.p.stdout:
            try:
                v = [float(x) for x in s.strip().split(",")]
                self.satir.append((time.time(), *v))
            except ValueError:
                pass

    def pencere(self, t0, t1):
        return [r[1:] for r in self.satir if t0 <= r[0] <= t1]

    def kapat(self):
        self.p.terminate()


def bolum_d():
    import torch
    from ultralytics import YOLO
    torch.manual_seed(SEED)
    print("\n=== D: bu makinede GERÇEK ölçüm (RTX 5070 Ti; GPU canlı uygulamayla paylaşımlı) ===")
    print(f"torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}")
    izle = Izle()
    time.sleep(3)
    bos = izle.pencere(time.time() - 3, time.time())
    bos_w = st.mean(r[0] for r in bos)
    print(f"boşta (ölçüm başı, 3 s): {bos_w:.1f} W, {st.mean(r[1] for r in bos):.0f} C, SM {st.mean(r[2] for r in bos):.0f} MHz, "
          f"GPU %{st.mean(r[3] for r in bos):.0f}, bellek {st.mean(r[4] for r in bos):.0f} MiB (canlı uygulama dahil)")
    B, SZ, SURE_OLC, TEKRAR = 8, 640, 12.0, 2
    x = torch.randn(B, 3, SZ, SZ, device="cuda").half()
    sonuc = []
    for ad in ("n", "s", "m"):
        net = YOLO(f"yolo11{ad}.yaml").model.eval().half().cuda()
        npar = sum(p.numel() for p in net.parameters())
        agir_mib = sum(p.numel() * p.element_size() for p in net.parameters()) / 2 ** 20
        torch.cuda.reset_peak_memory_stats()
        satir = dict(model=ad, parametre_m=npar / 1e6, agirlik_mib=agir_mib, tekrar=[])
        with torch.inference_mode():
            for _ in range(15):
                net(x)
            torch.cuda.synchronize()
            satir["tepe_mib_b8"] = torch.cuda.max_memory_allocated() / 2 ** 20
            torch.cuda.reset_peak_memory_stats()
            net(x[:1])
            torch.cuda.synchronize()
            satir["tepe_mib_b1"] = torch.cuda.max_memory_allocated() / 2 ** 20
            for _ in range(TEKRAR):
                t0 = time.time()
                n = 0
                while time.time() - t0 < SURE_OLC:
                    for _ in range(10):
                        net(x)
                    torch.cuda.synchronize()
                    n += 10
                t1 = time.time()
                pen = izle.pencere(t0 + 1, t1)
                satir["tekrar"].append(dict(fps=n * B / (t1 - t0), w=st.mean(r[0] for r in pen), c=max(r[1] for r in pen),
                                            mhz=st.mean(r[2] for r in pen), util=st.mean(r[3] for r in pen)))
        del net
        torch.cuda.empty_cache()
        sonuc.append(satir)
    print(f"YOLO11 (rastgele ağırlık, hız ağırlıktan bağımsız) FP16, batch {B}, {SZ}x{SZ}, her biri {TEKRAR} x {SURE_OLC:.0f} s")
    print("model  param(M)  agirlik(MiB)  tepe_b1(MiB)  tepe_b8(MiB)  FPS(t1,t2)        W(t1,t2)      FPS/W (ham)  C_maks  SM(MHz)")
    for r in sonuc:
        a, b = r["tekrar"]
        fps = st.mean((a["fps"], b["fps"]))
        w = st.mean((a["w"], b["w"]))
        r["fps"], r["w"], r["c"] = fps, w, max(a["c"], b["c"])
        print(f"{r['model']:<5} {r['parametre_m']:8.2f}  {r['agirlik_mib']:11.1f}  {r['tepe_mib_b1']:12.1f}  {r['tepe_mib_b8']:12.1f}  "
              f"{a['fps']:7.1f},{b['fps']:7.1f}  {a['w']:6.1f},{b['w']:6.1f}  {fps / w:11.2f}  {r['c']:6.0f}  {a['mhz']:.0f}")
    print(f"not: ham W boşta tabanı ({bos_w:.1f} W) ve canlı uygulamanın yükünü içerir; net W = ham - boşta:")
    for r in sonuc:
        net_w = r["w"] - bos_w
        print(f"  model {r['model']}: net {net_w:.1f} W, net FPS/W {r['fps'] / net_w:.2f}" if net_w > 5 else
              f"  model {r['model']}: net {net_w:.1f} W (gürültü sınırında, FPS/W hesaplanmadı)")
    # kopya maliyeti
    print("\n-- Kopya maliyeti: 8 x 1080p NV12 kare (ana bellek -> GPU), 50 tekrar")
    nbayt = 8 * 1920 * 1080 * 3 // 2
    host = torch.empty(nbayt, dtype=torch.uint8)
    pin = torch.empty(nbayt, dtype=torch.uint8).pin_memory()
    dev = torch.empty(nbayt, dtype=torch.uint8, device="cuda")
    olc = {}
    for ad, h in (("sayfalanabilir", host), ("sabitlenmis (pinned)", pin)):
        for _ in range(5):
            dev.copy_(h)
        torch.cuda.synchronize()
        sure = []
        for _ in range(50):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            dev.copy_(h)
            e1.record()
            torch.cuda.synchronize()
            sure.append(e0.elapsed_time(e1))
        med = st.median(sure)
        olc[ad] = med
        print(f"{ad}: medyan {med:.3f} ms ({nbayt / 2 ** 20:.1f} MiB), {nbayt / med / 1e6:.1f} GB/s")
    kare_ms = olc["sabitlenmis (pinned)"] / 8
    print(f"kare başına kopya (pinned) {kare_ms:.3f} ms; 16 akış x 30 kare/s = 480 kare/s -> {480 * kare_ms / 10:.1f}% kopya zamanı "
          f"(Jetson birleşik bellekte bu kopya yok)")
    izle.kapat()
    return sonuc, bos_w, olc


# ================================================================= bellek bütçesi (elle formül, ölçülen model belleğiyle)
def bolum_bellek(gpu):
    print("\n=== Bellek bütçesi: N_max = floor((M_top - M_os - M_ctx - M_model) / m_akis) ===")
    ref = {r["model"]: r for r in gpu}
    nv12 = lambda w, h: w * h * 3 // 2 / 2 ** 20
    tens = 3 * 640 * 640 * 2 / 2 ** 20
    print(f"1080p NV12 yüzeyi {nv12(1920, 1080):.3f} MiB, 4K NV12 yüzeyi {nv12(3840, 2160):.3f} MiB, FP16 giriş tensörü {tens:.3f} MiB")
    print("m_akis = havuz x NV12 + 2 x tensör + 10 (meta, izleyici; varsayım) MiB; havuz = 16 yüzey; M_ctx = 300 MiB (varsayım)")
    print("kart            M_top   M_os   model  m_akis(MiB)  N_max")
    for kart, top, os_ in (("Orin Nano 8 GB", 7620, 2500), ("Orin NX 16 GB", 15656, 1800)):
        for ad, w, h in (("1080p", 1920, 1080), ("4K", 3840, 2160)):
            m_akis = 16 * nv12(w, h) + 2 * tens + 10
            mm = ref["m"]["tepe_mib_b8"]
            nmax = math.floor((top - os_ - 300 - mm) / m_akis)
            print(f"{kart:<15} {top:5d}  {os_:5d}  m b8={mm:6.0f}  {m_akis:9.1f} ({ad})  {nmax}")


# ================================================================= E: DLA denetimi
def bolum_e():
    import tensorrt as trt
    print("\n=== E: TensorRT DLA denetimi (bu makinede) ===")
    L = trt.Logger(trt.Logger.ERROR)
    b = trt.Builder(L)
    print(f"TensorRT {trt.__version__}; builder.num_DLA_cores = {b.num_DLA_cores}")
    onnx = CIKTI / "tmp0026" / "yolo11n_f32.onnx"
    if not onnx.exists():
        print("yolo11n_f32.onnx yok: katman denetimi atlandı")
        return
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    ok = pr.parse_from_file(str(onnx))
    c = b.create_builder_config()
    kabul = sum(1 for i in range(net.num_layers) if c.can_run_on_DLA(net.get_layer(i)))
    print(f"yolo11n ONNX ayrıştırıldı: {ok}, {net.num_layers} katman; can_run_on_DLA True: {kabul}")
    print("yorum: DLA çekirdeği 0 olduğu için False sayısı DLA desteği hakkında bilgi VERMEZ; denetim Jetson'da yapılmalıdır")


# ================================================================= F: Jetson komutları ve gerçek tarama işlevi
JETSON_KOMUTLARI = """\
sudo nvpmodel -q                       # geçerli güç modu adı ve numarası
sudo nvpmodel -q --verbose             # tüm parametreler
sudo nvpmodel -m 0                     # mod 0 (çoğu kartta MAXN); bazı modlar yeniden başlatma ister
sudo jetson_clocks                     # saatleri azami değerde sabitler (DVFS kapanır; kısma yine çalışır)
sudo jetson_clocks --show              # geçerli saat ve sıcaklık durumu
sudo jetson_clocks --store ; sudo jetson_clocks --restore   # eski saatleri sakla / geri yükle
sudo tegrastats --interval 1000 --logfile tegra.log         # 1 s aralıkla günlük
trtexec --onnx=model.onnx --useDLACore=0 --fp16 --allowGPUFallback --saveEngine=model_dla.plan
trtexec --loadEngine=model_dla.plan --useDLACore=0 --duration=60   # DLA'da hız
# Python API: config.default_device_type = trt.DeviceType.DLA ; config.DLA_core = 0
#             config.set_flag(trt.BuilderFlag.GPU_FALLBACK)"""


def jetson_tarama(modlar=((0, "MAXN"), (1, "15W")), modeller=("n", "s", "m"), sure=300):
    """Jetson'da çalışır (çalıştırılmadı): her (mod, model) için nvpmodel, jetson_clocks, tegrastats ve ölçüm betiği."""
    if shutil.which("tegrastats") is None:
        return None
    sonuc = []
    for no, ad in modlar:
        subprocess.run(["sudo", "nvpmodel", "-m", str(no)], check=True)
        subprocess.run(["sudo", "jetson_clocks"], check=True)
        for m in modeller:
            log = TMP / f"tegra_{ad}_{m}.log"
            ts = subprocess.Popen(["tegrastats", "--interval", "1000", "--logfile", str(log)])
            try:
                fps = olc_fps(m, sure)          # kullanıcının ölçüm işlevi (örn. trtexec ya da hat)
            finally:
                ts.terminate()
            d = tegrastats_ayristir(log.read_text().splitlines())
            sonuc.append((ad, m, fps, st.mean(r["vdd_in_w"] for r in d[-60:]), max(r["tj_c"] for r in d)))
    return sonuc


def olc_fps(model, sure):
    raise NotImplementedError("Jetson'da trtexec ya da DeepStream hattı çağrılır")


# ================================================================= şekiller
def sekiller(sonuc, gpu):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    t = np.arange(SURE)
    for r in sonuc:
        if r["model"] != "m" and not (r["model"] == "s" and r["mod"] == "MAXN"):
            continue
        ax[0].plot(t, r["tj_seri"], label=f"{r['mod']} / model {r['model']}")
        ax[1].plot(t, r["fps_seri"], label=f"{r['mod']} / model {r['model']}")
    ax[0].axhline(TTHR, color="k", ls="--", lw=1)
    ax[0].text(5, TTHR + 1, "kısma eşiği (örnek)", fontsize=8)
    for a, y in zip(ax, ("tj (C)", "FPS")):
        a.set_xlabel("zaman (s)")
        a.set_ylabel(y)
        a.legend(fontsize=8)
        a.grid(alpha=.3)
    fig.suptitle("Sentetik günlük (benzetim, Jetson'dan alınmadı): sıcaklık ve FPS", fontsize=10)
    fig.tight_layout()
    fig.savefig(CIKTI / "0027_termal_kisma.png", dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ad = [r["model"] for r in gpu]
    ax[0].bar(ad, [r["fps"] for r in gpu])
    ax[0].set_ylabel("FPS (RTX 5070 Ti, FP16, batch 8)")
    ax[1].bar(ad, [r["w"] for r in gpu], color="tab:orange")
    ax[1].set_ylabel("ham güç (W, nvidia-smi)")
    for a in ax:
        a.set_xlabel("YOLO11 boyutu")
        a.grid(alpha=.3, axis="y")
    fig.suptitle("Gerçek ölçüm: model boyutu, hız ve güç", fontsize=10)
    fig.tight_layout()
    fig.savefig(CIKTI / "0027_fps_guc.png", dpi=110)
    plt.close(fig)
    print("\nPNG: cikti/0027_termal_kisma.png, cikti/0027_fps_guc.png")


def main():
    t0 = time.time()
    print(f"Python {sys.version.split()[0]}, numpy {np.__version__}, tohum {SEED}")
    bolum_a()
    sonuc = bolum_b_c()
    gpu, bos_w, olc = bolum_d()
    bolum_bellek(gpu)
    bolum_e()
    print("\n=== F: Jetson komutları (bu makinede ÇALIŞTIRILMADI) ===")
    print(JETSON_KOMUTLARI)
    print("\njetson_tarama():", "tegrastats yok -> çalıştırılmadı; yukarıdaki örnek günlük kullanıldı"
          if jetson_tarama() is None else "çalıştı")
    sekiller(sonuc, gpu)
    print(f"toplam süre {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
