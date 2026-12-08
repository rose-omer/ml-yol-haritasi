"""Ders 0031 — ML sistem tasarımı: 200 kameralı tesis analitiği için kapasite hesabı.

Girdi: kamera sayısı, kamera FPS, analiz FPS, çözünürlük, bit hızı, SLO, model gecikmesi (ölçülür),
batch verimi (ölçülür), kod çözme hızı (Ders 0023 çıktısından okunur), hedef kullanım.
Çıktı: gereken GPU ve NVDEC kapasitesi, yedek, GPU-saat/ay, benzetilmiş p95 ve geç kare oranı.

Önceki derslerden içe aktarılanlar:
  - 0020_dinamik_batch.py: simule() (dinamik batch olay güdümlü benzetimi). Dosyanın başında
    ana kod koştuğu için fonksiyon ast ile ayıklanıp yüklenir (dosyayı çalıştırmaz).
  - 0023_cikti.txt: NVDEC kod çözme hızı (2750 FPS) ve GPU ön işlem maliyeti (0,40 ms/kare).

Ölçülen: YOLO11n ve YOLO11m (FP16, 640x640) batch gecikmesi, NMS gecikmesi. Varsayım olanlar
(derste açıkça etiketlidir): SLO değerleri, bit hızı, kod çözme düşürme çarpanı, hedef kullanım,
GPU arıza olasılığı, GPU-saat fiyatı. Ağ portu açılmaz; MLflow, DVC kullanılmaz.

Bölümler (çıktıda numaralı):
  1  elle örnek (kaba hesap, kapasite, kullanılabilirlik, gölge ve kanarya) ve kodla doğrulama
  2  YOLO11n/m: batch başına model ve NMS gecikmesi (GPU)
  3  kapasite tablosu: analiz FPS ve kod çözme çarpanına göre GPU sayısı
  4  seçilen tasarım: kaba hesap, GPU, NVDEC, yedek, maliyet, ağ
  5  benzetim: normal, GPU kaybı, model gerilemesi (SLO ve geç kare oranı)
  6  gölge ve kanarya sayıları
  7  yapılandırma borcu: doğrulanan yapılandırma ve fark çıktısı
  8  tasarım özeti

Çalıştırma:
  python araclar\\gpu_calistir.py asama-8\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-8\\kod\\0031_ml_sistem_tasarimi.py > asama-8\\kod\\cikti\\0031_cikti.txt
"""
import ast
import dataclasses
import math
import platform
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SEED = 31
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)

KOD = Path(__file__).resolve().parent
KOK = KOD.parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
YOLO_PT = KOK.parent / "asama-5/agirlik/ultralytics/yolo11n.pt"
RESIM = Path(sys.prefix) / "Lib/site-packages/ultralytics/assets/bus.jpg"


# ------------------------------------------------------------------ önceki derslerden içe aktarma
def fonksiyon_yukle(yol, ad):
    """Bir betikteki tek fonksiyonu çalıştırmadan yükler (betik ana kodu içe aktarmada koşar)."""
    agac = ast.parse(Path(yol).read_text(encoding="utf-8"))
    for d in agac.body:
        if isinstance(d, ast.FunctionDef) and d.name == ad:
            ad_alani = {"np": np}
            exec(compile(ast.Module([d], []), str(yol), "exec"), ad_alani)
            return ad_alani[ad]
    raise KeyError(ad)


simule = fonksiyon_yukle(KOD / "0020_dinamik_batch.py", "simule")


def ders23_olcumleri():
    """Ders 0023 çıktısından NVDEC hızı (FPS) ve GPU ön işlem maliyeti (ms/kare) okunur."""
    metin = (CIKTI / "0023_cikti.txt").read_text(encoding="utf-8", errors="replace")
    nvdec = int(re.search(r"sıfır kopya\)\s+(\d+)\s+\d+", metin).group(1))
    on_isl = float(re.search(r"kare başına ([\d.]+) ms", metin).group(1))
    return nvdec, on_isl


NVDEC_FPS_OLCUM, ON_ISLEM_MS = ders23_olcumleri()


# ------------------------------------------------------------------ yapılandırma (doğrulanan)
@dataclass(frozen=True)
class Yapilandirma:
    """Tasarım girdileri. Doğrulama kuralı Sculley ve diğ. (2015) §6 ilkesidir:
    'temel gerçekleri otomatik doğrula' ve 'iki yapılandırmanın farkı kolay görülsün'."""
    ad: str = "plan"
    kamera: int = 200
    kamera_fps: int = 25            # kamera akış hızı (kod çözme her kareyi çözer)
    analiz_fps: int = 5             # modele giren kare hızı (kamera başına)
    genislik: int = 1920
    yukseklik: int = 1080
    bit_hizi_mbps: float = 4.0      # varsayım: kamera başına H.264 bit hızı
    model: str = "yolo11n"
    nvdec_fps_gpu: int = NVDEC_FPS_OLCUM  # Ders 0023 ölçümü (1080p, 2 Mb/s sentetik, üst sınır)
    nvdec_carpan: float = 0.5       # varsayım: gerçek bit hızında hızın payı
    hedef_kullanim: float = 0.7     # varsayım: sürekli yükte GPU kullanım tavanı
    bekleme_ms: float = 20.0        # dinamik batch en çok bekleme
    slo_p95_ms: float = 200.0       # SLO: kuyruk + çıkarım gecikmesi p95
    gec_kare_ms: float = 500.0      # bu süreyi aşan kare "kayıp" sayılır
    slo_kayip: float = 0.01         # SLO: kayıp kare oranı
    slo_kullanilabilirlik: float = 0.999
    yedek_gpu: int = 1              # N+1
    gpu_ariza: float = 0.01         # varsayım: bir GPU'nun herhangi bir an kapalı olma olasılığı
    gpu_saat_fiyat: float = 1.0     # varsayım: 'birim fiyat' / GPU-saat (kendi fiyatını yaz)

    def __post_init__(self):
        assert self.kamera > 0 and self.kamera_fps >= self.analiz_fps > 0, "FPS sırası"
        assert 0 < self.hedef_kullanim <= 0.9, "hedef kullanım (0, 0,9]"
        assert 0 < self.nvdec_carpan <= 1.0, "NVDEC çarpanı (0, 1]"
        assert self.model in ("yolo11n", "yolo11m"), "bilinmeyen model"
        assert self.slo_p95_ms < self.gec_kare_ms, "SLO p95 geç-kare eşiğinden küçük olmalı"
        assert 0 <= self.gpu_ariza < 0.5 and self.yedek_gpu >= 0


def fark(a, b):
    """İki yapılandırmanın farkı (Sculley §6: farkı görmek kolay olmalı)."""
    return {f.name: (getattr(a, f.name), getattr(b, f.name))
            for f in dataclasses.fields(Yapilandirma) if getattr(a, f.name) != getattr(b, f.name)}


# ------------------------------------------------------------------ hesap çekirdeği
def kaba_hesap(g):
    """Kamera sayısı x FPS x çözünürlük ile kod çözme, çıkarım ve bant genişliği."""
    cozme_fps = g.kamera * g.kamera_fps
    cikarim_fps = g.kamera * g.analiz_fps
    nv12_bayt = g.genislik * g.yukseklik * 3 // 2
    return {
        "kod_cozme_fps": cozme_fps,
        # varsayım (ölçülmedi): NVDEC iş süresi piksel sayısıyla orantılı -> 1080p eşdeğeri FPS
        "kod_cozme_esdeger_fps": cozme_fps * g.genislik * g.yukseklik / (1920 * 1080),
        "cikarim_fps": cikarim_fps,
        "ag_mbps": g.kamera * g.bit_hizi_mbps,
        "ag_tb_gun": g.kamera * g.bit_hizi_mbps * 1e6 / 8 * 86400 / 1e12,
        "nv12_gb_s": cozme_fps * nv12_bayt / 1e9,
        "model_girisi_gb_s": cikarim_fps * 640 * 640 * 3 / 1e9,
    }


def batch_sec(tb, g):
    """SLO bütçesine sığan en büyük batch: p95(b) + bekleme <= SLO. Yoksa None."""
    uygun = [b for b in sorted(tb) if tb[b]["p95"] + g.bekleme_ms <= g.slo_p95_ms]
    return max(uygun) if uygun else None


def kapasite(g, tb):
    """Gereken GPU: çıkarım ve kod çözme sınırlarından büyüğü, üstüne yedek."""
    k = kaba_hesap(g)
    b = batch_sec(tb, g)
    verim = 1000.0 * b / tb[b]["med"]                     # kare/s, doyma
    kullanilabilir = verim * g.hedef_kullanim
    gpu_cikarim = math.ceil(k["cikarim_fps"] / kullanilabilir)
    nvdec_gpu_fps = g.nvdec_fps_gpu * g.nvdec_carpan
    nvdec_oran = k["kod_cozme_esdeger_fps"] / nvdec_gpu_fps       # NVDEC kapasitesi, GPU eşdeğeri
    gpu_nvdec = math.ceil(nvdec_oran)
    gerekli = max(gpu_cikarim, gpu_nvdec)
    toplam = gerekli + g.yedek_gpu
    return {"batch": b, "verim": verim, "kullanilabilir": kullanilabilir,
            "gpu_cikarim": gpu_cikarim, "nvdec_oran": nvdec_oran, "gpu_nvdec": gpu_nvdec,
            "gerekli": gerekli, "toplam": toplam,
            "sinir": "kod çözme" if gpu_nvdec >= gpu_cikarim else "çıkarım",
            "gpu_saat_ay": toplam * 730.0,
            "maliyet_ay": toplam * 730.0 * g.gpu_saat_fiyat}


def kullanilabilirlik(n_gerekli, yedek, u):
    """n+yedek GPU'dan en az n tanesi çalışıyorsa hat ayakta: P = sum_{k<=yedek} C(N,k) u^k (1-u)^(N-k)."""
    N = n_gerekli + yedek
    return sum(math.comb(N, k) * u ** k * (1 - u) ** (N - k) for k in range(yedek + 1))


# ------------------------------------------------------------------ ölçüm: model gecikmesi
def hazirla_resim(b):
    """bus.jpg 640x640'a letterbox ile yerleştirilir, b kez yinelenir (FP16, GPU)."""
    import cv2
    im = cv2.imread(str(RESIM))[:, :, ::-1]
    h, w = im.shape[:2]
    r = 640 / max(h, w)
    nh, nw = round(h * r), round(w * r)
    im = cv2.resize(im, (nw, nh))
    tuval = np.full((640, 640, 3), 114, np.uint8)
    y0 = (640 - nh) // 2
    tuval[y0:y0 + nh, :nw] = im
    x = torch.from_numpy(tuval).permute(2, 0, 1).float().div(255)
    return x.unsqueeze(0).repeat(b, 1, 1, 1).cuda().half()


def yukle(ad):
    from ultralytics import YOLO
    m = YOLO(str(YOLO_PT) if ad == "yolo11n" else f"{ad}.yaml").model
    m = m.cuda().half().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def sure_ms(fn, tekrar=30, isin=6):
    for _ in range(isin):
        fn()
    torch.cuda.synchronize()
    olc = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        olc.append((time.perf_counter() - t0) * 1000)
    return np.array(olc)


def nms_toplu(y, guven=0.25, iou=0.45):
    """Tüm batch için tek batched_nms çağrısı. y: (b, 4+C, N) xywh + sınıf skorları. Kutu sayısı döner."""
    import torchvision
    y = y.float()
    b, _, _ = y.shape
    kutu = y[:, :4].transpose(1, 2)
    skor, sinif = y[:, 4:].max(1)
    m = skor > guven
    resim_no = torch.arange(b, device=y.device)[:, None].expand_as(skor)[m]
    kutu, skor, sinif = kutu[m], skor[m], sinif[m]
    xyxy = torch.cat([kutu[:, :2] - kutu[:, 2:] / 2, kutu[:, :2] + kutu[:, 2:] / 2], 1)
    tut = torchvision.ops.batched_nms(xyxy, skor, resim_no * 1000 + sinif, iou)
    return int(tut.numel())


def graf_calistirici(m, x):
    """Ders 0004: ileri geçişi CUDA Graph olarak yakalar; yeniden oynatma fırlatma yükünü kaldırır."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            m(x)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cikti = m(x)
    cikti = cikti[0] if isinstance(cikti, (list, tuple)) else cikti
    return g.replay, cikti


def olc_model(ad, batchler):
    m = yukle(ad)
    sonuc = {}
    for b in batchler:
        try:
            x = hazirla_resim(b)
            with torch.inference_mode():
                eager = sure_ms(lambda: m(x), tekrar=40)
                oynat, y = graf_calistirici(m, x)
                graf = sure_ms(oynat, tekrar=40)
                nms = sure_ms(lambda: nms_toplu(y), tekrar=40) if ad == "yolo11n" else None
                kutu = nms_toplu(y) if ad == "yolo11n" else None
            sonuc[b] = {"eager": eager, "graf": graf, "nms": nms, "kutu": kutu}
        except torch.OutOfMemoryError:
            print(f"  batch {b}: bellek yetmedi, atlandı")
            break
    del m
    torch.cuda.empty_cache()
    return sonuc



def toplam_tablo(ham, nms_ms_b):
    """Toplam t(b) = CUDA Graph model + NMS + b x ön işlem. Her batch için örnek dizisi, medyan ve p95."""
    tb = {}
    for b, d in ham.items():
        nms = nms_ms_b[b]
        ornek = d["graf"] + nms + b * ON_ISLEM_MS
        tb[b] = {"med": float(np.median(ornek)), "p95": float(np.percentile(ornek, 95)),
                 "ornek": ornek, "graf_med": float(np.median(d["graf"])),
                 "eager_med": float(np.median(d["eager"])), "kutu": d["kutu"],
                 "nms_med": float(np.median(nms))}
    return tb


# ------------------------------------------------------------------ benzetim
def kamera_varis(g, sure_s, sahip):
    """Seçilen kameraların varış zamanları: periyot 1/analiz_fps, rastgele faz, 5 ms titreşim."""
    dizi = []
    for _ in sahip:
        faz = rng.uniform(0, 1 / g.analiz_fps)
        t = faz + np.arange(0, sure_s, 1 / g.analiz_fps)
        dizi.append(t + rng.normal(0, 0.005, len(t)))
    return np.sort(np.concatenate(dizi).clip(min=0))


def servis_fonksiyonu(tb, carpan=1.0):
    bs = sorted(tb)
    med = [tb[b]["med"] for b in bs]
    oran = np.concatenate([tb[b]["ornek"] / tb[b]["med"] for b in bs])

    def f(k):
        return np.interp(k, bs, med) / 1000.0 * carpan * rng.choice(oran)
    return f


def benzet(g, tb, gpu_sayisi, bmax, carpan=1.0, sure_s=60.0):
    """Kameralar GPU'lara bölünür (kamera i -> GPU i mod G). Her GPU tek sunucu: 0020'nin simule()'i."""
    gec = []
    for gi in range(gpu_sayisi):
        sahip = [i for i in range(g.kamera) if i % gpu_sayisi == gi]
        arr = kamera_varis(g, sure_s, sahip)
        l, boyut, _ = simule(arr, bmax, g.bekleme_ms / 1000.0, servis_fonksiyonu(tb, carpan))
        gec.append(l * 1000)
    gec = np.concatenate(gec)
    return {"p50": float(np.percentile(gec, 50)), "p95": float(np.percentile(gec, 95)),
            "p99": float(np.percentile(gec, 99)),
            "gec_oran": float(np.mean(gec > g.gec_kare_ms)), "kare": len(gec), "gec": gec}


# ================================================================== 1. elle örnek
print("=== 1. Elle örnek: kaba hesap, kapasite, kullanılabilirlik, gölge ve kanarya ===")
print(f"python {platform.python_version()}, numpy {np.__version__}, torch {torch.__version__}, "
      f"GPU {torch.cuda.get_device_name(0)}, tohum {SEED}")
print(f"içe aktarılan (Ders 0023 çıktısı): NVDEC {NVDEC_FPS_OLCUM} FPS (1080p H.264, 2 Mb/s, sıfır kopya), "
      f"GPU ön işlem {ON_ISLEM_MS:.2f} ms/kare")

el = Yapilandirma(ad="elle", kamera=100, kamera_fps=20, analiz_fps=4, nvdec_fps_gpu=2000,
                  nvdec_carpan=0.5, hedef_kullanim=0.7)
ek = kaba_hesap(el)
print(f"elle girdi: {el.kamera} kamera, {el.kamera_fps} FPS, analiz {el.analiz_fps} FPS, NVDEC {el.nvdec_fps_gpu} FPS x {el.nvdec_carpan}")
print(f"  kod çözme = {el.kamera} x {el.kamera_fps} = {ek['kod_cozme_fps']} FPS | çıkarım = {el.kamera} x {el.analiz_fps} = {ek['cikarim_fps']} FPS")
print(f"  NV12 kare = {el.genislik} x {el.yukseklik} x 3/2 = {el.genislik * el.yukseklik * 3 // 2} bayt | "
      f"VRAM'e yazılan = {ek['nv12_gb_s']:.3f} GB/s")
print(f"  ağ = {el.kamera} x {el.bit_hizi_mbps} = {ek['ag_mbps']:.0f} Mb/s | model girişi = {ek['model_girisi_gb_s']:.3f} GB/s")
tb_e = {16: {"med": 8.0, "p95": 10.0}}                      # elle örnek için varsayılan tablo (ölçüm değil)
ke = kapasite(el, tb_e)
print(f"  batch 16, t=8,0 ms -> verim = 1000 x 16 / 8,0 = {ke['verim']:.0f} kare/s; kullanılabilir = {ke['verim']:.0f} x {el.hedef_kullanim} = {ke['kullanilabilir']:.0f}")
print(f"  GPU(çıkarım) = ceil({ek['cikarim_fps']} / {ke['kullanilabilir']:.0f}) = {ke['gpu_cikarim']} | "
      f"NVDEC oranı = {ek['kod_cozme_fps']} / {el.nvdec_fps_gpu * el.nvdec_carpan:.0f} = {ke['nvdec_oran']:.3f} -> {ke['gpu_nvdec']}")
print(f"  gerekli = max({ke['gpu_cikarim']}, {ke['gpu_nvdec']}) = {ke['gerekli']} | yedek {el.yedek_gpu} | toplam = {ke['toplam']} | sınır: {ke['sinir']}")
for n_, r_, u_ in ((2, 0, 0.01), (2, 1, 0.01)):
    N_ = n_ + r_
    terimler = [math.comb(N_, k) * u_ ** k * (1 - u_) ** (N_ - k) for k in range(r_ + 1)]
    print(f"  kullanılabilirlik n={n_}, yedek={r_}, u={u_}: terimler {[round(t, 6) for t in terimler]} -> {sum(terimler):.6f} "
          f"| kod: {kullanilabilirlik(n_, r_, u_):.6f}")
print("  aylık kapalı süre: (1 - 0,999) x 730 x 60 = %.1f dk" % ((1 - 0.999) * 730 * 60))
hizmet_ms = 8.0
print(f"  M/M/1 p95 bekleme+hizmet = ln 20 / (mu - lambda) = {math.log(20):.5f} x t_h / (1 - rho); t_h = {hizmet_ms} ms")
for rho_ in (0.5, 0.7, 0.9):
    print(f"    rho {rho_}: {math.log(20):.5f} x {hizmet_ms} / {1 - rho_:.1f} = {math.log(20) * hizmet_ms / (1 - rho_):.1f} ms")
rng_l = np.random.default_rng(SEED)
print("  Lindley benzetimi (M/M/1, 400000 istek): p95 = beklemeyle birlikte hizmet süresi")
for rho_ in (0.5, 0.7, 0.9):
    hz = rng_l.exponential(hizmet_ms, 400000)
    ara = rng_l.exponential(hizmet_ms / rho_, 400000)
    w_ = np.zeros(400000)
    for i_ in range(1, 400000):
        w_[i_] = max(0.0, w_[i_ - 1] + hz[i_ - 1] - ara[i_])
    print(f"    rho {rho_}: benzetim p95 = {np.percentile(w_ + hz, 95):.1f} ms")
# gölge: ek yük oranı; kanarya: etiket sayısı ve süre
f_golge = 0.25
print(f"  gölge: kameraların %{f_golge * 100:.0f}'inin kareleri yeni modele de gider -> çıkarım yükü x{1 + f_golge:.2f}")
z, p_, d_ = 1.645, 0.85, 0.05
n_et = z * z * p_ * (1 - p_) / d_ ** 2
print(f"  kanarya: n = z^2 p(1-p)/d^2 = {z * z:.3f} x {p_ * (1 - p_):.4f} / {d_ ** 2:.4f} = {n_et:.1f} -> {math.ceil(n_et)} etiket")

# ================================================================== 2. model gecikmesi (GPU)
print("\n=== 2. YOLO11n ve YOLO11m: batch başına gecikme (FP16, 640x640, tek GPU akışı) ===")
BATCHLER = [1, 2, 4, 8, 16, 32]
serbest0 = torch.cuda.mem_get_info()[0] / 2 ** 30
print(f"GPU boş bellek (başlangıç): {serbest0:.1f} GiB; canlı uygulama GPU'yu aynı anda kullanır -> gürültü payı var")
t0 = time.time()
ham = {ad: olc_model(ad, BATCHLER) for ad in ("yolo11n", "yolo11m")}
nms_b = {b: ham["yolo11n"][b]["nms"] for b in ham["yolo11n"]}
TB = {}
for ad in ham:
    ham_ad = {b: d for b, d in ham[ad].items() if b in nms_b}
    TB[ad] = toplam_tablo(ham_ad, nms_b)
tepe = torch.cuda.max_memory_allocated() / 2 ** 20
print(f"ölçüm süresi {time.time() - t0:.0f} sn; tepe torch belleği {tepe:.0f} MiB; 40 tekrar, 6 ısınma")
print(f"yolo11n NMS sonrası kutu sayısı (bus.jpg, batch içinde b kez): {[(b, d['kutu']) for b, d in TB['yolo11n'].items()]}")
for ad in TB:
    print(f"{ad}: t(b) = CUDA Graph model + NMS + b x {ON_ISLEM_MS:.2f} ms ön işlem (ms)")
    print("  batch  eager_med  graf_med  nms_med  toplam_med  toplam_p95  kare/s(med)")
    for b, d in TB[ad].items():
        print(f"  {b:5d}  {d['eager_med']:9.2f}  {d['graf_med']:8.2f}  {d['nms_med']:7.2f}  {d['med']:10.2f}  {d['p95']:10.2f}  {1000 * b / d['med']:11.0f}")
print("Not: m modelinde NMS süresi n modelinden alındı (m ağırlıksız yapılandırmadan kuruldu; çıktısı anlamsız olduğundan NMS ölçülmedi). "
      "Gecikme ağırlık değerlerine bağlı değildir.")

# ================================================================== 3. kapasite tablosu
print("\n=== 3. Kapasite tablosu: 200 kamera, 25 FPS; SLO p95 <= 200 ms, bekleme 20 ms, kullanım tavanı 0,7 ===")
print("NVDEC hızı: 0023 ölçümü x çarpan; 720p satırında hız piksel sayısıyla ters orantılı varsayıldı (ölçülmedi).")
print("model     çözünürlük  NVDEC çarp.  analiz FPS  batch  verim kare/s  GPU çıkarım  NVDEC oranı  GPU kod çözme  gerekli  sınır")
satirlar = []
SECENEK = ((1920, 1080, 1.0), (1920, 1080, 0.5), (1280, 720, 0.5))
for ad in ("yolo11n", "yolo11m"):
    for afps in (1, 5, 10, 25):
        for (w_, h_, cp) in SECENEK:
            gg = Yapilandirma(model=ad, analiz_fps=afps, nvdec_carpan=cp, genislik=w_, yukseklik=h_)
            kk = kapasite(gg, TB[ad])
            satirlar.append((ad, afps, (w_, h_, cp), kk))
            print(f"{ad:8s}  {w_}x{h_:<5d}  {cp:11.2f}  {afps:10d}  {kk['batch']:5d}  {kk['verim']:12.0f}  {kk['gpu_cikarim']:11d}  "
                  f"{kk['nvdec_oran']:11.2f}  {kk['gpu_nvdec']:13d}  {kk['gerekli']:7d}  {kk['sinir']}")

# ================================================================== 4. seçilen tasarım
print("\n=== 4. Seçilen tasarım: yolo11n, analiz 5 FPS, NVDEC çarpanı 0,5, N+1 ===")
PLAN = Yapilandirma(ad="plan")
k = kaba_hesap(PLAN)
c = kapasite(PLAN, TB[PLAN.model])
print(f"kod çözme {k['kod_cozme_fps']} FPS | çıkarım {k['cikarim_fps']} FPS | ağ girişi {k['ag_mbps']:.0f} Mb/s ({k['ag_tb_gun']:.2f} TB/gün)")
print(f"NV12 VRAM yazımı {k['nv12_gb_s']:.2f} GB/s (CPU'ya inerse PCIe'den iki geçiş; Ders 0023 sıfır kopya) | model girişi {k['model_girisi_gb_s']:.2f} GB/s")
print(f"seçilen batch {c['batch']} (p95 {TB[PLAN.model][c['batch']]['p95']:.1f} ms + bekleme {PLAN.bekleme_ms:.0f} ms <= {PLAN.slo_p95_ms:.0f} ms); "
      f"doyma verimi {c['verim']:.0f} kare/s; kullanılabilir {c['kullanilabilir']:.0f} kare/s")
print(f"GPU çıkarım {c['gpu_cikarim']} | NVDEC oranı {c['nvdec_oran']:.2f} -> {c['gpu_nvdec']} | gerekli {c['gerekli']} | "
      f"yedek {PLAN.yedek_gpu} | toplam {c['toplam']} | sınır: {c['sinir']}")
print(f"GPU-saat/ay = {c['toplam']} x 730 = {c['gpu_saat_ay']:.0f}; maliyet = {c['maliyet_ay']:.0f} birim "
      f"(fiyat {PLAN.gpu_saat_fiyat} birim/GPU-saat, varsayım); kamera başına {c['maliyet_ay'] / PLAN.kamera:.2f} birim/ay")
for r in (0, 1, 2):
    print(f"kullanılabilirlik n={c['gerekli']}, yedek={r}, u={PLAN.gpu_ariza}: {kullanilabilirlik(c['gerekli'], r, PLAN.gpu_ariza):.6f}")
hedef_ok = [r for r in (0, 1, 2) if kullanilabilirlik(c['gerekli'], r, PLAN.gpu_ariza) >= PLAN.slo_kullanilabilirlik]
print(f"hedef {PLAN.slo_kullanilabilirlik}: ilk yeterli yedek sayısı = {hedef_ok[0] if hedef_ok else 'yok (yedek>2)'}")
# kenar ve merkez
olay_kb, olay_dk = 50.0, 1.0
kenar_mbps = PLAN.kamera * olay_kb * 8 / 1000 / (olay_dk * 60)
print(f"iş bölümü: tüm video merkeze: {k['ag_mbps']:.0f} Mb/s sürekli | yalnız olay (1 olay/kamera/dk, {olay_kb:.0f} KB kesit, varsayım): {kenar_mbps:.2f} Mb/s")
print(f"  oran = {k['ag_mbps'] / kenar_mbps:.0f}x")

# ================================================================== 5. benzetim
print("\n=== 5. Benzetim (60 sn, kameralar GPU'lara bölünür; dinamik batch: Ders 0020 simule()) ===")
print("senaryo                                    GPU  batch  kare     p50 ms   p95 ms   p99 ms   geç kare (>500 ms)  SLO")
bmax = c["batch"]
G = c["toplam"]
sen = [("plan (N+yedek)", G, 1.0, bmax), ("bir GPU arızalı (yedek devrede)", G - 1, 1.0, bmax),
       ("yedeksiz: yalnız gerekli GPU", c["gerekli"], 1.0, bmax)]
sonuc5 = {}
for ad, gs, cr, bm in sen:
    r5 = benzet(PLAN, TB[PLAN.model], gs, bm, cr)
    ok = r5["p95"] <= PLAN.slo_p95_ms and r5["gec_oran"] <= PLAN.slo_kayip
    sonuc5[ad] = r5
    print(f"{ad:42s}  {gs:3d}  {bm:5d}  {r5['kare']:5d}  {r5['p50']:7.1f}  {r5['p95']:7.1f}  {r5['p99']:7.1f}  "
          f"{100 * r5['gec_oran']:17.2f} %  {'geçti' if ok else 'KALDI'}")
print("model gerilemesi taraması: çıkarım gecikmesi x f; tek GPU, kamera payı = ceil(200 / toplam GPU)")
print("  f      p50 ms   p95 ms   p99 ms   geç kare   SLO     GPU yükü")
for cr in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
    kam1 = math.ceil(PLAN.kamera / G)
    g1 = dataclasses.replace(PLAN, kamera=kam1)
    r5 = benzet(g1, TB[PLAN.model], 1, bmax, cr, sure_s=30.0)
    ok = r5["p95"] <= PLAN.slo_p95_ms and r5["gec_oran"] <= PLAN.slo_kayip
    bs_ = sorted(TB[PLAN.model])
    t_b = np.interp(bmax, bs_, [TB[PLAN.model][b_]["med"] for b_ in bs_])
    yuk = kam1 * PLAN.analiz_fps * t_b / bmax * cr / 1000
    print(f"  {cr:4.1f}  {r5['p50']:7.1f}  {r5['p95']:7.1f}  {r5['p99']:7.1f}  {100 * r5['gec_oran']:7.2f} %  {'geçti' if ok else 'KALDI':6s}  {yuk:.2f} ({kam1} kamera)")
# çıkarımı sınırlayan bir koşul: m modeli, her kareyi analiz (25 FPS), az GPU
print("çıkarımın sınır olduğu karşı örnek: yolo11m, analiz 25 FPS (her kare), NVDEC çarpanı 1,0")
gm = Yapilandirma(ad="m25", model="yolo11m", analiz_fps=25, nvdec_carpan=1.0)
cm = kapasite(gm, TB["yolo11m"])
print(f"  batch {cm['batch']}, verim {cm['verim']:.0f} kare/s, GPU çıkarım {cm['gpu_cikarim']}, GPU kod çözme {cm['gpu_nvdec']}, sınır: {cm['sinir']}")
for gs in (cm["gpu_cikarim"] - 1, cm["gpu_cikarim"]):
    if gs < 1:
        continue
    r5 = benzet(gm, TB["yolo11m"], gs, cm["batch"], 1.0, sure_s=20.0)
    print(f"  GPU {gs}: p95 {r5['p95']:.1f} ms, geç kare {100 * r5['gec_oran']:.2f} % ({r5['kare']} kare)")
print("Not: benzetim kuyruğu sınırsızdır; aşırı yükte geç kareler atılsaydı gecikme ve yük daha az büyürdü (geç kare oranı üst sınırdır).")

# ================================================================== 6. gölge ve kanarya
print("\n=== 6. Gölge ve kanarya sayıları (hesap) ===")
golge_cikarim = k["cikarim_fps"] * (1 + f_golge)
golge_gpu = math.ceil(golge_cikarim / c["kullanilabilir"])
print(f"gölge: kameraların %{f_golge * 100:.0f}'i -> çıkarım {k['cikarim_fps']} -> {golge_cikarim:.0f} kare/s; "
      f"GPU çıkarım {c['gpu_cikarim']} -> {golge_gpu}; kod çözme değişmez (aynı kare iki modele gider)")
kan_kamera = 10
kan_fps = kan_kamera * PLAN.analiz_fps
ornek_orani = 1 / 100
for delta in (0.05, 0.02):
    n_l = math.ceil(z * z * p_ * (1 - p_) / delta ** 2)
    sure_dk = n_l / ornek_orani / kan_fps / 60
    print(f"kanarya: {kan_kamera} kamera x {PLAN.analiz_fps} FPS = {kan_fps} kare/s; düşüş {delta}: {n_l} etiket; "
          f"1/{round(1 / ornek_orani)} örnekleme (varsayım) -> {sure_dk:.1f} dk")

# ================================================================== 7. yapılandırma borcu
print("\n=== 7. Yapılandırma borcu: doğrulama ve fark ===")
for ad_, kwargs in (("analiz_fps > kamera_fps", dict(analiz_fps=30)), ("hedef_kullanim = 0,95", dict(hedef_kullanim=0.95)),
                    ("slo_p95 >= geç kare", dict(slo_p95_ms=600.0)), ("bilinmeyen model", dict(model="yolo11x"))):
    try:
        Yapilandirma(**kwargs)
        print(f"  {ad_}: KABUL (beklenmedik)")
    except AssertionError as e:
        print(f"  {ad_}: reddedildi ({e})")
alt = dataclasses.replace(PLAN, ad="alt_akis", genislik=1280, yukseklik=720)
print("  fark(plan, alt_akis):", fark(PLAN, alt))
ca = kapasite(alt, TB[alt.model])
print(f"  alt_akis (720p; doğruluk etkisi ölçülmedi): batch {ca['batch']}, GPU çıkarım {ca['gpu_cikarim']}, GPU kod çözme {ca['gpu_nvdec']}, toplam {ca['toplam']}, "
      f"GPU-saat/ay {ca['gpu_saat_ay']:.0f}")

# ================================================================== grafikler
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for ad, renk in (("yolo11n", "#1f5fbf"), ("yolo11m", "#c2571a")):
    bs = sorted(TB[ad])
    ax[0].plot(bs, [TB[ad][b]["med"] for b in bs], "o-", color=renk, label=f"{ad} medyan")
    ax[0].plot(bs, [TB[ad][b]["p95"] for b in bs], "--", color=renk, alpha=0.6, label=f"{ad} p95")
    ax[1].plot(bs, [1000 * b / TB[ad][b]["med"] for b in bs], "o-", color=renk, label=ad)
ax[0].axhline(PLAN.slo_p95_ms - PLAN.bekleme_ms, color="gray", ls=":", label="SLO - bekleme")
ax[0].set_xscale("log", base=2); ax[0].set_yscale("log"); ax[0].set_xlabel("batch b"); ax[0].set_ylabel("t(b) ms")
ax[0].set_title("Toplam gecikme: model + NMS + ön işlem"); ax[0].legend(fontsize=7)
ax[1].set_xscale("log", base=2); ax[1].set_xlabel("batch b"); ax[1].set_ylabel("kare/s (doyma)")
ax[1].set_title("Batch verimi"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(CIKTI / "0031_batch_verim.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
afp = [1, 5, 10, 25]
for ad, ls in (("yolo11n", "-"), ("yolo11m", "--")):
    for sec, renk in zip(SECENEK, ("#1a7f37", "#c2571a", "#7a3fb5")):
        ys = [kk["gerekli"] for (a_, af_, s_, kk) in satirlar if a_ == ad and s_ == sec]
        ax[0].plot(afp, ys, ls, marker="o", color=renk, label=f"{ad}, {sec[0]}x{sec[1]}, NVDEC x{sec[2]}")
ax[0].set_xlabel("analiz FPS (kamera başına)"); ax[0].set_ylabel("gerekli GPU (yedeksiz)")
ax[0].set_xscale("log"); ax[0].set_title("Kapasite: kod çözme ya da çıkarım sınırı"); ax[0].legend(fontsize=6)
for ad, r5 in sonuc5.items():
    ax[1].hist(np.clip(r5["gec"], 0, 400), bins=60, histtype="step", label=ad.split(":")[0][:28], density=True)
ax[1].axvline(PLAN.slo_p95_ms, color="gray", ls=":")
ax[1].set_xlabel("kare gecikmesi ms (400'e kırpıldı)"); ax[1].set_ylabel("yoğunluk"); ax[1].set_title("Benzetim: gecikme dağılımı")
ax[1].legend(fontsize=6)
plt.tight_layout(); plt.savefig(CIKTI / "0031_kapasite_benzetim.png", dpi=130); plt.close()

# ================================================================== 8. tasarım özeti
print("\n=== 8. Tasarım özeti ===")
pl = sonuc5["plan (N+yedek)"]
print(f"tesis: {PLAN.kamera} IP kamera, {PLAN.kamera_fps} FPS, {PLAN.genislik}x{PLAN.yukseklik}; analiz {PLAN.analiz_fps} FPS; model {PLAN.model} FP16")
print(f"SLO (hedef, varsayım): p95 <= {PLAN.slo_p95_ms:.0f} ms; kare kaybı <= %{PLAN.slo_kayip * 100:.0f}; kullanılabilirlik >= {PLAN.slo_kullanilabilirlik}")
print(f"ölçülen (benzetim, plan): p95 {pl['p95']:.1f} ms; geç kare %{100 * pl['gec_oran']:.2f}")
print(f"donanım: {c['toplam']} GPU ({c['gerekli']} gerekli + {PLAN.yedek_gpu} yedek); sınır: {c['sinir']}; GPU-saat/ay {c['gpu_saat_ay']:.0f}")
print(f"ağ: merkeze yalnız olay {kenar_mbps:.2f} Mb/s (tüm video {k['ag_mbps']:.0f} Mb/s olurdu)")
print("grafikler: kod/cikti/0031_batch_verim.png, kod/cikti/0031_kapasite_benzetim.png")
