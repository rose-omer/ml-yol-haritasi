"""Ders 0019 — Proje: YOLO'yu TensorRT ile FP16 ve INT8 derlemek.

Aşamalar (--asama):
  elle   : CPU. IoU, AP (101 nokta), mAP@0.5:0.95, yüzdelik gecikme, boyut tahmini: elle hesap + pycocotools ile doğrulama
  uret   : CPU. ONNX dışa aktarma (YOLO11n, dinamik batch, NMS dışarıda), FP16 (ModelOpt AutoCast),
           kalibrasyon kümeleri (rastgele / parlak / karma), duyarlılık analizi, INT8 modeller (ModelOpt PTQ)
  derle  : GPU. TensorRT 11 planları (Python API; trtexec bu makinede yok). --modeller a,b,c
  olc    : GPU. mAP (500 val + 125 sentetik yağmur), gecikme p50/p95, verim, bellek, plan boyutu -> CSV
  teshis : GPU. plan içi katman dağılımı (motor denetçisi): Reformat/Cast sayıları
  tablo  : CPU. CSV'den sonuç tablosu ve şekiller
TensorRT 11'de FP16/INT8 oluşturucu bayrağı yoktur; ağ güçlü tiplidir: FP16 = FP16 ağırlık/Cast'li ONNX,
INT8 = ONNX'te QuantizeLinear/DequantizeLinear (Q/DQ). Q/DQ'yu NVIDIA Model Optimizer (ModelOpt) ekler.

Ders 0006 işlevleri (SQNR, simetrik parametre) içe aktarılır. Önceki derslerdeki desen aynen izlenir:
YOLO sarmalayıcı + dinamik çapa (Ders 0012), ModelOpt AutoCast/nicemleme ve güçlü tipli derleme (Ders 0015).

Çalıştırma (cwd = asama-8):
  PY=.venv-gpu/Scripts/python.exe; GC="python ../araclar/gpu_calistir.py $PY -X utf8 kod/0019_yolo_tensorrt_proje.py"
  $PY -X utf8 kod/0019_yolo_tensorrt_proje.py --asama elle   > kod/cikti/0019_cikti.txt
  $PY -X utf8 kod/0019_yolo_tensorrt_proje.py --asama uret  >> kod/cikti/0019_cikti.txt
  $GC --asama derle --modeller fp32,fp16,int8_karma,int8_hassas >> ... ; $GC --asama derle --modeller int8_rastgele,int8_parlak,int8_max >> ...
  $GC --asama olc >> ... ; $PY -X utf8 kod/0019_yolo_tensorrt_proje.py --asama tablo >> ...
"""
import argparse
import collections
import contextlib
import csv
import io
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--asama", choices=["elle", "uret", "derle", "olc", "teshis", "tablo"], required=True)
ap.add_argument("--modeller", default="")
ARG = ap.parse_args()

KOD = Path(__file__).resolve().parent
KOK = KOD.parent                                    # asama-8
CIKTI = KOD / "cikti"
GECICI = KOK / ".denetim"
GECICI.mkdir(exist_ok=True)
CIKTI.mkdir(exist_ok=True)
sys.path.insert(0, str(GECICI / "0015_paketler"))   # ModelOpt (Ders 0015'te kuruldu)
sys.path.insert(0, str(KOD))
YOLO_AG = KOK.parent / "asama-5/agirlik/ultralytics/yolo11n.pt"
COCO_DIR = KOK.parent / "asama-5/veri/coco"
HAVUZ = KOK.parent / "asama-5/veri/coco128/images"
SONUC = GECICI / "0019_sonuc.json"
CSV_YOLU = CIKTI / "0019_sonuc.csv"
GIRDI, CIKTI_AD, BOY = "girdi", "cikti", 640
TOHUM = 0
N_KAL = 64                                          # kalibrasyon kümesi büyüklüğü
MODELLER = ["fp32", "fp16", "int8_karma", "int8_hassas", "int8_genis", "int8_rastgele", "int8_parlak", "int8_max"]
BATCHLER = {"fp32": (1, 8), "fp16": (1, 8), "int8_karma": (1, 8), "int8_hassas": (1, 8), "int8_genis": (1, 8),
            "int8_rastgele": (8,), "int8_parlak": (8,), "int8_max": (8,)}
ACIKLAMA = {"fp32": "FP32", "fp16": "FP16 (AutoCast)", "int8_karma": "INT8 entropi, karma küme",
            "int8_hassas": "INT8 karma, en hassas 3 grup FP16",
            "int8_genis": "INT8 karma, en hassas 8 grup FP16", "int8_rastgele": "INT8 entropi, rastgele küme",
            "int8_parlak": "INT8 entropi, yalnız parlak küme", "int8_max": "INT8 max, karma küme"}


def g(ad):
    return str(GECICI / f"0019_{ad}")


def kaydet(anahtar, deger):
    d = json.loads(SONUC.read_text()) if SONUC.exists() else {}
    d[anahtar] = deger
    SONUC.write_text(json.dumps(d))


def oku():
    return json.loads(SONUC.read_text()) if SONUC.exists() else {}


def baslik(n, metin):
    print(f"\n=== {n}. {metin} ===")


def sessiz(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return f(*a, **k)


# ====================================================================== veri
def letterbox(bgr, boy=BOY):
    """Oran korunur, 114 gri ile ortalanıp doldurulur. Döner: RGB uint8 (boy, boy, 3), r, (padx, pady)."""
    import cv2
    h, w = bgr.shape[:2]
    r = min(boy / h, boy / w)
    nh, nw = round(h * r), round(w * r)
    im = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    py, px = (boy - nh) / 2, (boy - nw) / 2
    t, b, l, rr = round(py - 0.1), round(py + 0.1), round(px - 0.1), round(px + 0.1)
    im = cv2.copyMakeBorder(im, t, b, l, rr, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return np.ascontiguousarray(im[:, :, ::-1]), r, (l, t)


def yukle(yollar):
    import cv2
    X, meta, lum = [], [], []
    for y in yollar:
        im = cv2.imread(str(y))
        lum.append(float(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).mean() / 255))
        x, r, pad = letterbox(im)
        X.append(x)
        meta.append((r, pad, im.shape[1], im.shape[0]))
    return np.stack(X), meta, np.array(lum)


def yagmur(x_rgb, rng):
    """SENTETİK yağmur: eğik ince çizgiler + hafif bulanıklık + hafif kararma. Gerçek kamera verisi değildir."""
    import cv2
    h, w = x_rgb.shape[:2]
    kat = np.zeros((h, w), np.float32)
    for _ in range(900):
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        uz = int(rng.integers(12, 30))
        cv2.line(kat, (x0, y0), (x0 + int(uz * 0.2), y0 + uz), 1.0, 1)
    kat = cv2.GaussianBlur(kat, (0, 0), 0.8)
    a = np.clip(kat * 0.6, 0, 1)[:, :, None]
    out = x_rgb.astype(np.float32) * 0.85 * (1 - a) + 215.0 * a
    return np.clip(out, 0, 255).astype(np.uint8)


def norm(u8):
    return (u8.astype(np.float32) / 255.0).transpose(0, 3, 1, 2).copy()      # NCHW, RGB, [0, 1]


def veri():
    """val: 500 görüntü; karanlık çeyrek (en düşük 125 parlaklık); yağmur: 125 görüntü (sentetik). Havuz: coco128."""
    rng = np.random.default_rng(TOHUM)
    vy = sorted((COCO_DIR / "val2017").glob("*.jpg"))
    X, meta, lum = yukle(vy)
    ids = [int(p.stem) for p in vy]
    karanlik = np.argsort(lum)[:125]
    yg_idx = np.sort(rng.choice(len(vy), 125, replace=False))
    Xy = np.stack([yagmur(X[i], np.random.default_rng(TOHUM + 1 + int(i))) for i in yg_idx])
    Xh, mh, lh = yukle(sorted(HAVUZ.glob("*/*.jpg")))
    return dict(X=X, meta=meta, lum=lum, ids=ids, karanlik=karanlik, yg_idx=yg_idx, Xy=Xy, Xh=Xh, lh=lh)


def kalibrasyon_kumeleri(V):
    """Üç küme (her biri N_KAL görüntü): rastgele; yalnız parlak; karma = %50 gündüz + %25 gece + %25 yağmur.
    Duyarlılık sınaması için havuzdan 16 görüntü ayrılır; hiçbir kümede yer almaz."""
    rng = np.random.default_rng(TOHUM)
    n = len(V["Xh"])
    sira = rng.permutation(n)
    tut, havuz = sira[:16], sira[16:]
    lh = V["lh"]
    havuz_s = havuz[np.argsort(lh[havuz])]                  # parlaklığa göre artan
    rast = rng.choice(havuz, N_KAL, replace=False)
    parlak = havuz_s[-N_KAL:]
    gunduz = rng.choice(havuz_s[len(havuz_s) // 2:], N_KAL // 2, replace=False)
    gece = havuz_s[: N_KAL // 4]
    ygm = rng.choice(havuz_s[len(havuz_s) // 2:], N_KAL // 4, replace=False)
    Xk = np.concatenate([V["Xh"][gunduz], V["Xh"][gece],
                         np.stack([yagmur(V["Xh"][i], np.random.default_rng(TOHUM + 500 + int(i))) for i in ygm])])
    return dict(rastgele=V["Xh"][rast], parlak=V["Xh"][parlak], karma=Xk), V["Xh"][tut], dict(
        lum_rast=float(lh[rast].mean()), lum_parlak=float(lh[parlak].mean()),
        lum_karma=float(np.mean(list(lh[gunduz]) + list(lh[gece]) + [lh[i] * 0.85 for i in ygm])))


# ====================================================================== elle
def ap_elle(sk, tp, n_gt):
    """sk: azalan skorlu tespitler için doğru/yanlış (tp: 1/0). 101 noktalı AP (COCO tanımı)."""
    tpc = np.cumsum(tp)
    fpc = np.cumsum(1 - np.array(tp))
    rc = tpc / n_gt
    pr = tpc / (tpc + fpc)
    for i in range(len(pr) - 2, -1, -1):                    # sağdan sola en büyük: tek yönlü azalan zarf
        pr[i] = max(pr[i], pr[i + 1])
    r101 = np.linspace(0, 1, 101)
    ap_ = 0.0
    for r_ in r101:
        k = np.searchsorted(rc, r_, side="left")
        ap_ += pr[k] if k < len(pr) else 0.0
    return ap_ / 101, rc, pr


def iou_xywh(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(a[0], b[0])), max(0, min(ay2, by2) - max(a[1], b[1]))
    i = iw * ih
    return i, a[2] * a[3] + b[2] * b[3] - i, i / (a[2] * a[3] + b[2] * b[3] - i)


def elle():
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    baslik("E1", "IoU ve eşik: iki GT kutusu, dört tespit (xywh, piksel)")
    gt = [[10, 10, 40, 40], [60, 60, 30, 30]]
    det = [(0.95, [30, 30, 40, 40]), (0.90, [12, 12, 40, 40]), (0.80, [58, 62, 30, 30]), (0.60, [14, 8, 36, 44])]
    iouler = []
    for k, (s, b) in enumerate(det):
        best = max(range(2), key=lambda j: iou_xywh(b, gt[j])[2])
        i, u, v = iou_xywh(b, gt[best])
        iouler.append((best, v))
        print(f"d{k + 1} skor {s:.2f} kutu {b}: en iyi GT{best + 1}  kesişim {i:.0f}  birleşim {u:.0f}  IoU = {v:.4f}")
    baslik("E2", "AP (101 nokta) ve mAP@0.5:0.95: elle ve pycocotools")
    esikler = np.round(np.arange(0.5, 0.95 + 1e-9, 0.05), 2)
    aps = []
    for t in esikler:
        kullanildi, tp = set(), []
        for k, (s, b) in enumerate(det):
            j, v = iouler[k]
            ok = v >= t and j not in kullanildi
            if ok:
                kullanildi.add(j)
            tp.append(int(ok))
        a, rc, pr = ap_elle([s for s, _ in det], tp, len(gt))
        aps.append(a)
        if t in (0.5, 0.75):
            print(f"IoU eşiği {t:.2f}: tp = {tp}  yineleme(recall) = {np.round(rc, 4).tolist()}  kesinlik(zarf) = {np.round(pr, 4).tolist()}  AP = {a:.5f}")
    print("10 eşik için AP:", [round(float(a), 4) for a in aps], " mAP@0.5:0.95 =", round(float(np.mean(aps)), 5))
    ds = dict(images=[dict(id=1, width=100, height=100)], categories=[dict(id=1, name="x")],
              annotations=[dict(id=i + 1, image_id=1, category_id=1, bbox=b, area=b[2] * b[3], iscrowd=0) for i, b in enumerate(gt)])
    cg = COCO()
    cg.dataset = ds
    sessiz(cg.createIndex)
    res = [dict(image_id=1, category_id=1, bbox=b, score=s) for s, b in det]
    cd = sessiz(cg.loadRes, res)
    ev = COCOeval(cg, cd, "bbox")
    sessiz(ev.evaluate)
    sessiz(ev.accumulate)
    sessiz(ev.summarize)
    print(f"pycocotools: AP@[.5:.95] = {ev.stats[0]:.5f}  AP@.5 = {ev.stats[1]:.5f}  AP@.75 = {ev.stats[2]:.5f}")
    print("elle ile pycocotools aynı:", bool(abs(ev.stats[0] - np.mean(aps)) < 1e-9 and abs(ev.stats[1] - aps[0]) < 1e-9))
    baslik("E3", "Yüzdelik gecikme: 12 ölçüm (ms), doğrusal aradeğerleme")
    t = np.array([2.31, 2.28, 2.35, 2.30, 2.27, 2.33, 2.29, 2.74, 2.32, 2.30, 3.90, 2.31])
    ts = np.sort(t)
    n = len(ts)
    for p in (50, 95):
        pos = p / 100 * (n - 1)
        lo = int(np.floor(pos))
        v = ts[lo] + (pos - lo) * (ts[min(lo + 1, n - 1)] - ts[lo])
        print(f"p{p}: konum = {p / 100:.2f} x ({n} - 1) = {pos:.2f}  ts[{lo}] = {ts[lo]:.2f}  ts[{lo + 1}] = {ts[min(lo + 1, n - 1)]:.2f}  -> {v:.4f}  np.percentile = {np.percentile(t, p):.4f}")
    print(f"ortalama = {t.mean():.4f}  (uç değer 3,90 ortalamayı çeker; p50 çekmez)")
    p50 = float(np.percentile(t, 50))
    print(f"verim FPS = B x 1000 / t: B=1: {1000 / p50:.1f}  B=8 (t aynı varsayımıyla): {8000 / p50:.1f}")
    baslik("E4", "INT8 hata modeli: SQNR = 10 log10(12) + 20 log10(127) - 20 log10(amax/sigma) (Ders 0006 işlevleri)")
    import ders_0006 as d6
    rng = np.random.default_rng(TOHUM)
    taban = 10 * np.log10(12) + 20 * np.log10(127)
    print(f"sabit terim 10 log10(12) + 20 log10(127) = {10 * np.log10(12):.3f} + {20 * np.log10(127):.3f} = {taban:.3f} dB")
    for ad, x in (("N(0,1), 1 milyon örnek", rng.standard_normal(1_000_000)),
                  ("N(0,1) + 20 sigma'lık 10 uç değer", np.concatenate([rng.standard_normal(1_000_000), np.full(10, 20.0)]))):
        amax = float(np.abs(x).max())
        sc, z = d6.simetrik_parametre(amax)
        xh = d6.geri_nicemle(d6.nicemle(x, sc, z, -127, 127), sc, z)
        oran = amax / float(x.std())
        print(f"{ad:36s} amax = {amax:6.3f}  sigma = {x.std():.4f}  amax/sigma = {oran:6.2f}  ölçülen SQNR = {d6.sqnr_db(x, xh):6.2f} dB  formül = {taban - 20 * np.log10(oran):6.2f} dB")
    baslik("E5", "Plan boyutu tahmini: parametre sayısı x bayt (YOLO11n)")
    import onnx
    m = onnx.load(g("f32.onnx")) if Path(g("f32.onnx")).exists() else None
    if m is None:
        print("(ONNX henüz yok: önce --asama uret)")
        return
    from onnx import numpy_helper
    toplam = sum(int(np.prod(i.dims)) for i in m.graph.initializer if i.data_type == 1)
    print(f"FP32 ağırlık sayısı = {toplam:,}  FP32 = {toplam * 4 / 2**20:.2f} MiB  FP16 = {toplam * 2 / 2**20:.2f} MiB  INT8 (1 bayt) = {toplam / 2**20:.2f} MiB")


# ====================================================================== uret
def ondurum():
    import torch
    import torch.nn as nn
    from ultralytics import YOLO
    yolo = YOLO(str(YOLO_AG)).model.float().eval()
    yolo.fuse(verbose=False)
    for p in yolo.parameters():
        p.requires_grad_(False)
    yolo.model[-1].dynamic = True                   # çapaları her çağrıda yeniden kur (batch sabitlenmesin)

    class Sarmal(nn.Module):
        def __init__(self, a):
            super().__init__()
            self.a = a

        def forward(self, x):
            o = self.a(x)
            return o[0] if isinstance(o, (tuple, list)) else o
    return Sarmal(yolo).eval()


def grup_adi(dugum, agirlik_adi):
    if dugum.op_type == "MatMul":
        return "matmul"
    m = re.search(r"model\.(\d+)\.(.*)", agirlik_adi)
    n = int(m.group(1))
    if n == 23:
        return "23.kutu" if ".cv2." in agirlik_adi else ("23.sinif" if ".cv3." in agirlik_adi else "23.dfl")
    return f"{n:02d}"


def gruplar(onnx_yolu):
    import onnx
    m = onnx.load(onnx_yolu)
    d = collections.defaultdict(list)
    for n in m.graph.node:
        if n.op_type == "Conv":
            d[grup_adi(n, n.input[1])].append("^" + re.escape(n.name) + "$")     # ModelOpt adı düzenli ifade sayar: tam eşleşme
        elif n.op_type == "MatMul":
            d["matmul"].append("^" + re.escape(n.name) + "$")
    return dict(sorted(d.items()))


def sqnr_db(x, xh):
    from ders_0006 import sqnr_db as f
    return f(x, xh)


def uret():
    import onnx
    import onnxruntime as ort
    import torch
    import modelopt.onnx.quantization as mq
    from modelopt.onnx.autocast import convert_to_mixed_precision
    baslik("U1", "Ortam")
    import tensorrt as trt
    import modelopt
    print(f"TensorRT {trt.__version__}  ModelOpt {modelopt.__version__}  onnx {onnx.__version__}  onnxruntime {ort.__version__}  torch {torch.__version__}")
    print(f"BuilderFlag içinde FP16/INT8 var mı: {{'FP16': {hasattr(trt.BuilderFlag, 'FP16')}, 'INT8': {hasattr(trt.BuilderFlag, 'INT8')}}}")
    baslik("U2", "ONNX dışa aktarma: YOLO11n, girdi (batch, 3, 640, 640), batch 1-8 dinamik, NMS grafın dışında")
    ys = ondurum()
    t0 = time.perf_counter()
    if not Path(g("f32.onnx")).exists():
        p = sessiz(torch.onnx.export, ys, (torch.randn(2, 3, BOY, BOY),), dynamo=True, input_names=[GIRDI],
                   output_names=[CIKTI_AD], dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=8)}})
        p.save(g("f32.onnx"), external_data=False)
    m = onnx.load(g("f32.onnx"))
    onnx.checker.check_model(g("f32.onnx"))
    ops = collections.Counter(n.op_type for n in m.graph.node)
    print(f"düğüm {len(m.graph.node)}  opset {[o.version for o in m.opset_import]}  dosya {Path(g('f32.onnx')).stat().st_size / 2**20:.2f} MiB  süre {time.perf_counter() - t0:.1f} sn")
    print("op dağılımı:", dict(ops.most_common(8)))
    print("çıktı şekli:", [(d.dim_param or d.dim_value) for d in m.graph.output[0].type.tensor_type.shape.dim], "= (batch, 4 kutu + 80 sınıf, 8400 çapa)")
    V = veri()
    sess = ort.InferenceSession(g("f32.onnx"), providers=["CPUExecutionProvider"])
    x = norm(V["X"][:2])
    with torch.no_grad():
        ref = ys(torch.from_numpy(x)).numpy()
    o = sess.run(None, {GIRDI: x})[0]
    print(f"ORT CPU - PyTorch: max|fark| = {np.abs(ref - o).max():.2e}  (batch 2, gerçek görüntü)")
    baslik("U3", "FP16: ModelOpt AutoCast (FP32 girdi/çıktı korunur)")
    if not Path(g("fp16.onnx")).exists():
        m16 = sessiz(convert_to_mixed_precision, g("f32.onnx"), low_precision_type="fp16", keep_io_types=True)
        onnx.save(m16, g("fp16.onnx"))
    m16 = onnx.load(g("fp16.onnx"))
    print(f"fp16: {len(m16.graph.node)} düğüm {dict(collections.Counter(n.op_type for n in m16.graph.node).most_common(6))}  dosya {Path(g('fp16.onnx')).stat().st_size / 2**20:.2f} MiB")
    baslik("U4", "Kalibrasyon kümeleri (coco128 havuzu, val ile ayrık; 16 görüntü duyarlılık sınaması için ayrıldı)")
    K, tut, lum = kalibrasyon_kumeleri(V)
    print(f"val: {len(V['X'])} görüntü  karanlık çeyrek {len(V['karanlik'])}  sentetik yağmur {len(V['yg_idx'])}  | havuz {len(V['Xh'])}")
    print(f"val parlaklık ort. (gri/255): tümü {V['lum'].mean():.3f}  karanlık çeyrek {V['lum'][V['karanlik']].mean():.3f}")
    print(f"küme parlaklıkları: rastgele {lum['lum_rast']:.3f}  parlak {lum['lum_parlak']:.3f}  karma {lum['lum_karma']:.3f}  (her küme {N_KAL} görüntü)")
    baslik("U5", "Duyarlılık analizi: her grup tek başına INT8, gerisi FP32 (max kalibrasyon, 16 görüntü; SQNR 16 ayrılmış görüntüde)")
    G = gruplar(g("f32.onnx"))
    xt = norm(tut)
    ref = np.concatenate([sess.run(None, {GIRDI: xt[i:i + 1]})[0] for i in range(len(xt))])
    xk = norm(K["rastgele"][:16])
    sens = {}
    for ad, dugumler in G.items():
        yol = g(f"sens_{ad}.onnx")
        if not Path(yol).exists():
            sessiz(mq.quantize, g("f32.onnx"), quantize_mode="int8", calibration_data={GIRDI: xk}, calibration_method="max",
                   calibration_eps=["cpu"], nodes_to_quantize=dugumler, output_path=yol, log_level="ERROR", high_precision_dtype="fp32")
        s = ort.InferenceSession(yol, providers=["CPUExecutionProvider"])
        y = np.concatenate([s.run(None, {GIRDI: xt[i:i + 1]})[0] for i in range(len(xt))])
        sens[ad] = dict(n=len(dugumler), kutu=float(sqnr_db(ref[:, :4], y[:, :4])), sinif=float(sqnr_db(ref[:, 4:], y[:, 4:])))
        Path(yol).unlink()
    kaydet("duyarlilik", sens)
    sira = sorted(sens, key=lambda a: min(sens[a]["kutu"], sens[a]["sinif"]))
    for ad in sira:
        print(f"grup {ad:9s} düğüm {sens[ad]['n']:2d}  SQNR kutu {sens[ad]['kutu']:6.2f} dB  sınıf {sens[ad]['sinif']:6.2f} dB")
    hassas = sira[:3]
    print("en hassas 3 grup (min SQNR):", hassas)
    kaydet("hassas", hassas)
    genis = sira[:8]
    print("en hassas 8 grup:", genis)
    baslik("U6", "ModelOpt PTQ: INT8 modeller (Q/DQ), kalibrasyon CPU'da")
    cal = {k: {GIRDI: norm(v)} for k, v in K.items()}
    plan = [("int8_karma", "karma", "entropy", None), ("int8_rastgele", "rastgele", "entropy", None),
            ("int8_parlak", "parlak", "entropy", None), ("int8_max", "karma", "max", None),
            ("int8_hassas", "karma", "entropy", sum((G[a] for a in hassas), [])),
            ("int8_genis", "karma", "entropy", sum((G[a] for a in genis), []))]
    for ad, kume, yontem, haric in plan:
        yol = g(ad + ".onnx")
        t0 = time.perf_counter()
        onbellek = Path(yol).exists()
        if not onbellek:
            sessiz(mq.quantize, g("f32.onnx"), quantize_mode="int8", calibration_data=cal[kume], calibration_method=yontem,
                   calibration_eps=["cpu"], nodes_to_exclude=haric, output_path=yol, log_level="ERROR")
        mm = onnx.load(yol)
        c = collections.Counter(n.op_type for n in mm.graph.node)
        print(f"{ad:14s} yöntem {yontem:7s} küme {kume:8s} Q {c['QuantizeLinear']:3d} DQ {c['DequantizeLinear']:3d} Conv {c['Conv']}  "
              f"dışlanan düğüm {len(haric or [])}  " + ("önbellekte (ilk üretim yeniden yapılmadı)" if onbellek else f"süre {time.perf_counter() - t0:5.1f} sn") + f"  dosya {Path(yol).stat().st_size / 2**20:.2f} MiB")
    baslik("U7", "Etkinleştirme ölçekleri: kümeye göre (aynı grafik, aynı Q düğümü)")

    def olcekler(yol):
        mm = onnx.load(yol)
        ini = {i.name: onnx.numpy_helper.to_array(i) for i in mm.graph.initializer}
        d = {}
        for n in mm.graph.node:
            if n.op_type == "QuantizeLinear" and n.input[1] in ini and not n.input[0].endswith("weight") and ini[n.input[1]].size == 1:
                d[n.name] = float(ini[n.input[1]].ravel()[0])
        return d
    sk, sr, sp = olcekler(g("int8_karma.onnx")), olcekler(g("int8_rastgele.onnx")), olcekler(g("int8_parlak.onnx"))
    ortak = [k for k in sk if k in sr and k in sp and sk[k] > 0]
    r_p = np.array([sp[k] / sk[k] for k in ortak])
    r_r = np.array([sr[k] / sk[k] for k in ortak])
    print(f"ortak etkinleştirme Q düğümü: {len(ortak)}")
    print(f"ölçek oranı parlak/karma: medyan {np.median(r_p):.3f}  min {r_p.min():.3f}  max {r_p.max():.3f}  (<1: parlak küme daha dar aralık görür)")
    print(f"ölçek oranı rastgele/karma: medyan {np.median(r_r):.3f}  min {r_r.min():.3f}  max {r_r.max():.3f}")
    kaydet("olcek_orani", dict(parlak_medyan=float(np.median(r_p)), rastgele_medyan=float(np.median(r_r))))


# ====================================================================== TensorRT
def trt_yukle():
    global trt
    import tensorrt as trt


def gunluk():
    class G(trt.ILogger):
        def __init__(self):
            trt.ILogger.__init__(self)
            self.kayit = []

        def log(self, severity, msg):
            self.kayit.append((int(severity), msg))
    return G()


ZAMANLAMA = GECICI / "0019_zamanlama.cache"


def onnx_yolu(ad):
    return g("f32.onnx") if ad == "fp32" else g(ad + ".onnx")


def plan_yolu(ad, B):
    return g(f"{ad}_b{B}.plan")


def derle_motor(yol, plan, B):
    """trtexec --onnx=... --shapes=girdi:BxHxW eşdeğeri: min=opt=max=B, güçlü tipli ağ, 2 GiB çalışma alanı."""
    L = gunluk()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    if not pr.parse_from_file(str(yol)):
        raise RuntimeError([pr.get_error(i).desc() for i in range(pr.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    p = b.create_optimization_profile()
    sh = (B, 3, BOY, BOY)
    p.set_shape(GIRDI, sh, sh, sh)
    cfg.add_optimization_profile(p)
    tc = cfg.create_timing_cache(ZAMANLAMA.read_bytes() if ZAMANLAMA.exists() else b"")
    cfg.set_timing_cache(tc, False)
    t = time.perf_counter()
    pl = b.build_serialized_network(net, cfg)
    sn = time.perf_counter() - t
    if pl is None:
        raise RuntimeError("derleme başarısız: " + " | ".join(m for s, m in L.kayit if s <= 1)[:300])
    ZAMANLAMA.write_bytes(bytes(tc.serialize()))
    Path(plan).write_bytes(bytes(pl))
    return sn, pl.nbytes, net.num_layers


def derle():
    trt_yukle()
    adlar = [a for a in ARG.modeller.split(",") if a] or MODELLER
    baslik("D1", "Derleme: güçlü tipli ağ, sabit batch (min=opt=max), 2 GiB çalışma alanı, zamanlama önbelleği paylaşılır")
    d = oku().get("derle", {})
    for ad in adlar:
        for B in BATCHLER[ad]:
            sn, boyut, kat = derle_motor(onnx_yolu(ad), plan_yolu(ad, B), B)
            d[f"{ad}_b{B}"] = dict(sure=sn, plan=boyut, katman=kat)
            print(f"{ad:14s} B={B}  ağ {kat:3d} katman  derleme {sn:6.1f} sn  plan {boyut / 2**20:6.2f} MiB   ({ACIKLAMA[ad]})")
    kaydet("derle", d)


class Motor:
    def __init__(self, yol):
        import torch
        self.torch = torch
        self.L = gunluk()
        self.rt = trt.Runtime(self.L)
        torch.cuda.synchronize()
        bos0 = torch.cuda.mem_get_info()[0]
        self.eng = self.rt.deserialize_cuda_engine(Path(yol).read_bytes())
        self.ctx = self.eng.create_execution_context()
        torch.cuda.synchronize()
        self.bellek_mib = (bos0 - torch.cuda.mem_get_info()[0]) / 2**20
        self.etkin_mib = self.eng.device_memory_size_v2 / 2**20
        self.akis = torch.cuda.Stream()
        tip = {trt.float32: torch.float32, trt.float16: torch.float16}
        self.tg, self.tc = tip[self.eng.get_tensor_dtype(GIRDI)], tip[self.eng.get_tensor_dtype(CIKTI_AD)]
        B = self.eng.get_tensor_shape(GIRDI)[0]
        self.B = B
        self.x = torch.zeros((B, 3, BOY, BOY), device="cuda", dtype=self.tg)
        self.y = torch.empty(tuple(self.eng.get_tensor_shape(CIKTI_AD)), device="cuda", dtype=self.tc)
        self.ctx.set_tensor_address(GIRDI, self.x.data_ptr())
        self.ctx.set_tensor_address(CIKTI_AD, self.y.data_ptr())

    def kos(self):
        assert self.ctx.execute_async_v3(self.akis.cuda_stream)

    def cikarim(self, x_gpu):
        self.x.copy_(x_gpu)
        self.akis.wait_stream(self.torch.cuda.current_stream())
        self.kos()
        self.akis.synchronize()
        return self.y.float().clone()

    def sureler(self, tekrar=150, isinma=30, tur=3):
        torch = self.torch
        out = []
        for _ in range(tur):
            for i in range(isinma + tekrar):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(self.akis)
                self.kos()
                e1.record(self.akis)
                self.akis.synchronize()
                if i >= isinma:
                    out.append(e0.elapsed_time(e1))
        return np.array(out)


def sonlandir(cikti, esik=0.001, iou=0.7, maks=300, ham=30000):
    """Tek görüntü, (84, 8400): çok etiketli NMS (her (kutu, sınıf) çifti aday), torchvision batched_nms."""
    import torch
    import torchvision
    kutu, skor = cikti[:4].T, cikti[4:]
    si, ki = torch.nonzero(skor > esik, as_tuple=True)
    s = skor[si, ki]
    if len(s) > ham:
        top = s.topk(ham).indices
        si, ki, s = si[top], ki[top], s[top]
    b = kutu[ki]
    xyxy = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
    tut = torchvision.ops.batched_nms(xyxy, s, si, iou)[:maks]
    return xyxy[tut], s[tut], si[tut]


def tespitler(motor, X, meta, ids, torch_):
    """X: uint8 (N, 640, 640, 3). Döner: COCO sonuç listesi. Batch'e tamamlanır (son parti sıfırla doldurulur)."""
    torch = torch_
    cat = KATEGORI
    res = []
    B = motor.B
    for i in range(0, len(X), B):
        xb = norm(X[i:i + B])
        n = len(xb)
        if n < B:
            xb = np.concatenate([xb, np.zeros((B - n, 3, BOY, BOY), np.float32)])
        y = motor.cikarim(torch.from_numpy(xb).cuda())
        for j in range(n):
            kb, sk, sn = sonlandir(y[j])
            r, (px, py), w, h = meta[i + j]
            kb = kb.cpu().numpy()
            kb[:, [0, 2]] = ((kb[:, [0, 2]] - px) / r).clip(0, w)
            kb[:, [1, 3]] = ((kb[:, [1, 3]] - py) / r).clip(0, h)
            for q in range(len(kb)):
                res.append(dict(image_id=ids[i + j], category_id=cat[int(sn[q])],
                                bbox=[float(kb[q, 0]), float(kb[q, 1]), float(kb[q, 2] - kb[q, 0]), float(kb[q, 3] - kb[q, 1])],
                                score=float(sk[q])))
    return res


def coco_map(gt, res, img_ids):
    from pycocotools.cocoeval import COCOeval
    if not res:
        return 0.0, 0.0
    cd = sessiz(gt.loadRes, res)
    ev = COCOeval(gt, cd, "bbox")
    ev.params.imgIds = list(img_ids)
    sessiz(ev.evaluate)
    sessiz(ev.accumulate)
    sessiz(ev.summarize)
    return float(ev.stats[0]), float(ev.stats[1])


KATEGORI = None


def olc():
    global KATEGORI
    import torch
    from pycocotools.coco import COCO
    trt_yukle()
    torch.manual_seed(TOHUM)
    gt = sessiz(COCO, str(COCO_DIR / "annotations/instances_val2017.json"))
    KATEGORI = sorted(gt.getCatIds())
    V = veri()
    ids = V["ids"]
    ids_kar = [ids[i] for i in V["karanlik"]]
    ids_yg = [ids[i] for i in V["yg_idx"]]
    baslik("O1", "Donanım ve sürüm")
    print(f"GPU {torch.cuda.get_device_name(0)}  torch {torch.__version__}  TensorRT {trt.__version__}  sürücü: nvidia-smi 621.14")
    print(f"değerlendirme: {len(ids)} val2017 görüntüsü | karanlık çeyrek {len(ids_kar)} | sentetik yağmur {len(ids_yg)} (aynı görüntüler yağmurlu) | eşik 0,001, NMS IoU 0,7, en çok 300")
    S = {}
    baslik("O2", "mAP (batch 8 planı) ve gecikme: p50/p95 (3 tur x 150 çalıştırma, CUDA olayları, yalnız GPU süresi)")
    for ad in MODELLER:
        S[ad] = {}
        m8 = Motor(plan_yolu(ad, 8))
        res_n = tespitler(m8, V["X"], V["meta"], ids, torch)
        res_y = tespitler(m8, V["Xy"], [V["meta"][i] for i in V["yg_idx"]], ids_yg, torch)
        m_all = coco_map(gt, res_n, ids)
        m_kar = coco_map(gt, res_n, ids_kar)
        m_yg_temiz = coco_map(gt, res_n, ids_yg)
        m_yg = coco_map(gt, res_y, ids_yg)
        S[ad].update(map5095=m_all[0], map50=m_all[1], map_kar=m_kar[0], map_yg_temiz=m_yg_temiz[0], map_yg=m_yg[0])
        for B in BATCHLER[ad]:
            mo = m8 if B == 8 else Motor(plan_yolu(ad, B))
            t = mo.sureler()
            p50, p95 = float(np.percentile(t, 50)), float(np.percentile(t, 95))
            S[ad][f"b{B}"] = dict(p50=p50, p95=p95, fps=B * 1000 / p50, bellek=mo.bellek_mib, etkin=mo.etkin_mib,
                                  plan=Path(plan_yolu(ad, B)).stat().st_size / 2**20)
            print(f"{ad:14s} B={B}  p50 {p50:7.3f} ms  p95 {p95:7.3f} ms  verim {B * 1000 / p50:8.1f} FPS  bağlam belleği {mo.bellek_mib:6.0f} MiB  "
                  f"etkinleştirme {mo.etkin_mib:6.1f} MiB  plan {S[ad][f'b{B}']['plan']:6.2f} MiB")
        print(f"{'':14s} mAP@.5:.95 {m_all[0]:.4f}  mAP@.5 {m_all[1]:.4f}  karanlık {m_kar[0]:.4f}  yağmurlu görüntüler: temiz {m_yg_temiz[0]:.4f} -> yağmur {m_yg[0]:.4f}")
        if ad == "fp16":
            S["nms"] = nms_suresi(m8, V["X"][:8], torch)
        del m8
        torch.cuda.empty_cache()
    kaydet("olc", S)
    csv_yaz(S)
    baslik("O3", "NMS süresi (GPU, torchvision batched_nms, FP16 çıktısında, görüntü başına)")
    n = S["nms"]
    print(f"NMS p50 {n['p50']:.3f} ms  p95 {n['p95']:.3f} ms  (yaklaşık ham aday sayısı ortalaması {n['aday']:.0f})")


def nms_suresi(motor, X8, torch):
    xb = torch.from_numpy(norm(X8)).cuda()
    y = motor.cikarim(xb)
    ts, ad = [], []
    for _ in range(3):
        for j in range(len(y)):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            sonlandir(y[j])
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    ad = [(y[j, 4:] > 0.001).sum().item() for j in range(len(y))]
    return dict(p50=float(np.percentile(ts, 50)), p95=float(np.percentile(ts, 95)), aday=float(np.mean(ad)))


def csv_yaz(S):
    d = oku().get("derle", {})
    with open(CSV_YOLU, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "batch", "p50_ms", "p95_ms", "fps", "baglam_bellek_mib", "etkinlestirme_mib", "plan_mib", "derleme_sn",
                    "map5095", "map50", "map5095_karanlik", "map5095_yagmur_temiz", "map5095_yagmur"])
        for ad in MODELLER:
            for B in BATCHLER[ad]:
                b = S[ad][f"b{B}"]
                w.writerow([ad, B, f"{b['p50']:.4f}", f"{b['p95']:.4f}", f"{b['fps']:.1f}", f"{b['bellek']:.0f}", f"{b['etkin']:.1f}",
                            f"{b['plan']:.2f}", f"{d[f'{ad}_b{B}']['sure']:.1f}", f"{S[ad]['map5095']:.4f}", f"{S[ad]['map50']:.4f}",
                            f"{S[ad]['map_kar']:.4f}", f"{S[ad]['map_yg_temiz']:.4f}", f"{S[ad]['map_yg']:.4f}"])
    print(f"CSV yazıldı: {CSV_YOLU.name}")


def teshis():
    """Plan içindeki katmanlar: derlemeden sonra kalan katman sayısı ve Reformat/Cast/nicemleme katmanı sayısı."""
    trt_yukle()
    baslik("S1", "Plan içi katman dağılımı (IEngineInspector, batch 8 planı)")
    for ad in ["fp32", "fp16", "int8_karma", "int8_genis"]:
        rt = trt.Runtime(gunluk())
        eng = rt.deserialize_cuda_engine(Path(plan_yolu(ad, 8)).read_bytes())
        bilgi = json.loads(eng.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
        ad_l = [(l["Name"] if isinstance(l, dict) else str(l)) for l in bilgi["Layers"]]
        kok = collections.Counter()
        for n in ad_l:
            kok["Reformat" if "eformat" in n else "Cast" if "Cast" in n else "Q/DQ" if ("Quantize" in n or "Dequantize" in n) else "diğer"] += 1
        print(f"{ad:11s} motor katmanı {len(ad_l):4d}  {dict(kok)}")
        del eng


# ====================================================================== tablo
def tablo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(CSV_YOLU, encoding="utf-8") as f:
        satir = list(csv.DictReader(f))
    baslik("T1", "Sonuç tablosu (RTX 5070 Ti, TensorRT 11.5, batch 1 ve 8; mAP 500 val2017 görüntüsü)")
    print("model           B   p50 ms   p95 ms      FPS  bellek MiB  plan MiB  mAP@.5:.95  mAP@.5  karanlık  yağmur")
    ref = {s["model"]: s for s in satir if s["batch"] == "8"}
    for s in satir:
        print(f"{s['model']:14s} {s['batch']:>2s} {float(s['p50_ms']):8.3f} {float(s['p95_ms']):8.3f} {float(s['fps']):8.1f} {float(s['baglam_bellek_mib']):10.0f} "
              f"{float(s['plan_mib']):9.2f} {float(s['map5095']):11.4f} {float(s['map50']):7.4f} {float(s['map5095_karanlik']):9.4f} {float(s['map5095_yagmur']):7.4f}")
    b = {(s["model"], s["batch"]): s for s in satir}
    baslik("T2", "FP32'ye göre kayıp ve hız")
    for ad in ["fp16", "int8_karma", "int8_hassas", "int8_genis", "int8_rastgele", "int8_parlak", "int8_max"]:
        d5 = (float(ref[ad]["map5095"]) - float(ref["fp32"]["map5095"])) * 100
        d50 = (float(ref[ad]["map50"]) - float(ref["fp32"]["map50"])) * 100
        dk = (float(ref[ad]["map5095_karanlik"]) - float(ref["fp32"]["map5095_karanlik"])) * 100
        dy = (float(ref[ad]["map5095_yagmur"]) - float(ref["fp32"]["map5095_yagmur"])) * 100
        h = {B: float(b[("fp32", B)]["p50_ms"]) / float(b[(ad, B)]["p50_ms"]) for B in ("1", "8") if (ad, B) in b}
        print(f"{ad:14s} mAP@.5:.95 {d5:+6.2f} puan  mAP@.5 {d50:+6.2f}  karanlık {dk:+6.2f}  yağmur {dy:+6.2f}  hızlanma(p50): " +
              "  ".join(f"B={k}: {v:.2f}x" for k, v in h.items()))
    S = oku()
    baslik("T3", "Plan boyutu: öngörü ile ölçü")
    import onnx
    m = onnx.load(g("f32.onnx"))
    toplam = sum(int(np.prod(i.dims)) for i in m.graph.initializer if i.data_type == 1)
    for ad, bayt in (("fp32", 4), ("fp16", 2), ("int8_karma", 1)):
        pl = float(b[(ad, "8")]["plan_mib"])
        print(f"{ad:11s} öngörü (ağırlık x {bayt} bayt) {toplam * bayt / 2**20:6.2f} MiB  ölçülen plan {pl:6.2f} MiB  fark {pl - toplam * bayt / 2**20:+6.2f} MiB")
    # şekil 1: gecikme/mAP; şekil 2: duyarlılık
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    renk = {"fp32": "#555555", "fp16": "#1f77b4", "int8_karma": "#d62728", "int8_hassas": "#2ca02c", "int8_genis": "#ff7f0e"}
    for ad, c in renk.items():
        ax[0].scatter(float(b[(ad, "8")]["p50_ms"]) / 8, float(ref[ad]["map5095"]) * 100, s=80, color=c, label=ad)
    ax[0].set_xlabel("görüntü başına GPU süresi, batch 8 (ms)")
    ax[0].set_ylabel("mAP@0,5:0,95 (%)")
    ax[0].set_title("Hız ve doğruluk")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    sens = S["duyarlilik"]
    ad_s = sorted(sens, key=lambda a: min(sens[a]["kutu"], sens[a]["sinif"]))
    ax[1].barh(range(len(ad_s)), [min(sens[a]["kutu"], sens[a]["sinif"]) for a in ad_s], color="#d62728")
    ax[1].set_yticks(range(len(ad_s)))
    ax[1].set_yticklabels(ad_s, fontsize=7)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("SQNR (dB), yalnız o grup INT8")
    ax[1].set_title("Grup duyarlılığı (düşük = hassas)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0019_sonuc.png", dpi=130)
    print("şekil: 0019_sonuc.png")


if __name__ == "__main__":
    # ders_0006: Ders 0006 işlevlerini adlandırılmış modül olarak içe aktar
    import importlib.util
    sp = importlib.util.spec_from_file_location("ders_0006", KOD / "0006_nicemleme.py")
    mod = importlib.util.module_from_spec(sp)
    sys.argv_yedek = sys.argv
    sys.argv = [sys.argv[0]]
    try:
        sp.loader.exec_module(mod)
    finally:
        sys.argv = sys.argv_yedek
    sys.modules["ders_0006"] = mod
    dict(elle=elle, uret=uret, derle=derle, olc=olc, teshis=teshis, tablo=tablo)[ARG.asama]()
