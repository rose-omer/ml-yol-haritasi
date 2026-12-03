"""Ders 0017 — OpenVINO ve NNCF: YOLO11n'i IR'ye çevir, INT8'e nicele, gecikme ve verim ölç.

Aşamalar (--asama):
  elle    : INT8 nicemleme, sabit nokta çarpanı, ön işleme ve letterbox için elle örneğin sayıları (CPU)
  donustur: ONNX -> IR (ovc ve openvino.convert_model), IR dosyaları, sayısal karşılaştırma, bf16 tuzağı
  ppp     : PrePostProcessor ile ön işlemeyi modele gömme; uçtan uca süre
  nicemle : nncf.quantize (PERFORMANCE/MIXED, ignored_scope); mAP, SQNR, boyut, gecikme
  denetim : nncf.quantize_with_accuracy_control (F1 ölçütüyle)
  olc     : LATENCY ve THROUGHPUT modları: gecikme (p50/p95), akış taraması, AsyncInferQueue, benchmark_app
  cihaz   : kurulu cihazlar, AUTO, GPU.N denemeleri (GPU: gpu_calistir.py ile)
  trt     : aynı ONNX'i TensorRT (Python API) ile FP32 ve FP16 derle, batch 1 ölç (GPU)
  sekil   : PNG şekilleri

Veri: kalibrasyon = COCO128 (asama-5/veri/coco128); doğrulama = COCO val2017'nin 500 görüntüsü
(asama-5/veri/coco). Görüntü 0-99: doğruluk denetimi; 100-499: nihai mAP (kalibrasyonla ve denetimle ayrık).

Çalıştırma (cwd = asama-8):
  PY=.venv-gpu/Scripts/python.exe
  $PY -X utf8 kod/0017_openvino_nncf.py --asama elle > kod/cikti/0017_cikti.txt
  $PY -X utf8 kod/0017_openvino_nncf.py --asama donustur >> kod/cikti/0017_cikti.txt
  ... (ppp, nicemle, denetim, olc)
  python ../araclar/gpu_calistir.py $PY -X utf8 kod/0017_openvino_nncf.py --asama cihaz >> kod/cikti/0017_cikti.txt
  python ../araclar/gpu_calistir.py $PY -X utf8 kod/0017_openvino_nncf.py --asama trt >> kod/cikti/0017_cikti.txt
"""
import argparse
import contextlib
import glob
import hashlib
import io
import json
import math
import os
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
warnings.filterwarnings("ignore")
import numpy as np

KOD = Path(__file__).resolve().parent
KOK = KOD.parent                                   # asama-8
TMP = KOD / "cikti" / "tmp0017"
CIKTI = KOD / "cikti"
SONUC = TMP / "sonuc.json"
PT = KOK.parent / "asama-5" / "agirlik" / "ultralytics" / "yolo11n.pt"
COCO128 = KOK.parent / "asama-5" / "veri" / "coco128" / "images" / "train2017"
VAL = KOK.parent / "asama-5" / "veri" / "coco" / "val2017"
ANN = KOK.parent / "asama-5" / "veri" / "coco" / "annotations" / "instances_val2017.json"
ONNX = TMP / "yolo11n.onnx"
IR32 = TMP / "ir_fp32" / "yolo11n.xml"
IR8 = TMP / "ir_int8" / "yolo11n.xml"
S = 640
SEED = 0


def sonuc_oku():
    return json.loads(SONUC.read_text(encoding="utf-8")) if SONUC.exists() else {}


def sonuc_yaz(**kv):
    d = sonuc_oku()
    d.update(kv)
    SONUC.write_text(json.dumps(d, indent=1), encoding="utf-8")


def mb(yol):
    return os.path.getsize(yol) / 2**20


def sessiz(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return f(*a, **k)


# ---------------------------------------------------------------- görüntü, ön ve son işleme
def letterbox(bgr):
    """BGR görüntüyü 640x640'a yerleştirir (oran korunur, gri 114 dolgu). Döner: (görüntü, r, sol, üst)."""
    import cv2
    h, w = bgr.shape[:2]
    r = min(S / h, S / w)
    nw, nh = round(w * r), round(h * r)
    im = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else bgr
    dw, dh = (S - nw) / 2, (S - nh) / 2
    ust, alt = round(dh - 0.1), round(dh + 0.1)
    sol, sag = round(dw - 0.1), round(dw + 0.1)
    im = cv2.copyMakeBorder(im, ust, alt, sol, sag, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return im, r, sol, ust


def onisle(lb):
    """letterbox'lı BGR uint8 (640,640,3) -> RGB float32 NCHW [0,1]."""
    return np.ascontiguousarray(lb[..., ::-1].transpose(2, 0, 1)[None]).astype(np.float32) / 255.0


def goruntu_yukle(dizin, adlar):
    import cv2
    liste = []
    for a in adlar:
        im = cv2.imread(str(a))
        lb, r, sol, ust = letterbox(im)
        liste.append(dict(lb=lb, r=r, sol=sol, ust=ust, h=im.shape[0], w=im.shape[1], ad=Path(a).name))
    return liste


def val_listesi(n=500):
    return sorted(VAL.glob("*.jpg"))[:n]


def coz(cikti, v, esik=0.001, en_cok=300):
    """YOLO ham çıktısı (1,84,8400) -> kutu (xyxy, özgün piksel), skor, sınıf. Çoklu etiket + NMS(0,7)."""
    import torch
    import torchvision
    p = cikti[0].T
    sk = p[:, 4:]
    i, c = np.nonzero(sk > esik)
    s = sk[i, c]
    if len(s) > 3000:
        k = np.argpartition(-s, 3000)[:3000]
        i, c, s = i[k], c[k], s[k]
    b = p[i, :4]
    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    if len(s) == 0:
        return xyxy, s, c
    keep = torchvision.ops.batched_nms(torch.from_numpy(xyxy), torch.from_numpy(s), torch.from_numpy(c), 0.7)[:en_cok].numpy()
    xyxy, s, c = xyxy[keep], s[keep], c[keep]
    xyxy[:, [0, 2]] = ((xyxy[:, [0, 2]] - v["sol"]) / v["r"]).clip(0, v["w"])
    xyxy[:, [1, 3]] = ((xyxy[:, [1, 3]] - v["ust"]) / v["r"]).clip(0, v["h"])
    return xyxy, s, c


_GT = {}


def gt_yukle():
    if "gt" not in _GT:
        from pycocotools.coco import COCO
        with contextlib.redirect_stdout(io.StringIO()):
            _GT["gt"] = COCO(str(ANN))
        _GT["kat"] = sorted(_GT["gt"].getCatIds())
    return _GT["gt"], _GT["kat"]


def coco_map(tahminci, gor, ad_no):
    """tahminci(lb_dict) -> ham çıktı. Döner: (mAP@0,5:0,95, mAP@0,5). ad_no: görüntü numaraları listesi."""
    from pycocotools.cocoeval import COCOeval
    gt, kat = gt_yukle()
    sonuc = []
    for v in gor:
        xyxy, s, c = coz(tahminci(v), v)
        iid = int(Path(v["ad"]).stem)
        for bb, ss, cc in zip(xyxy, s, c):
            sonuc.append(dict(image_id=iid, category_id=kat[int(cc)], score=float(ss),
                              bbox=[float(bb[0]), float(bb[1]), float(bb[2] - bb[0]), float(bb[3] - bb[1])]))
    if not sonuc:
        return 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(sonuc)
        e = COCOeval(gt, dt, "bbox")
        e.params.imgIds = [int(Path(v["ad"]).stem) for v in gor]
        e.evaluate(); e.accumulate(); e.summarize()
    return float(e.stats[0]), float(e.stats[1])


def f1_say(tahminci, gor, esik=0.25):
    """Görüntü başına (tp, fp, fn): skor >= esik, IoU >= 0,5, aynı sınıf, skora göre açgözlü eşleme."""
    gt, kat = gt_yukle()
    ters = {k: i for i, k in enumerate(kat)}
    tp = fp = fn = 0
    for v in gor:
        iid = int(Path(v["ad"]).stem)
        an = [a for a in gt.loadAnns(gt.getAnnIds(imgIds=iid, iscrowd=False))]
        gb = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in an]).reshape(-1, 4)
        gc = np.array([ters[a["category_id"]] for a in an])
        xyxy, s, c = coz(tahminci(v), v, esik=esik)
        kul = np.zeros(len(gb), bool)
        t = 0
        for bb, ss, cc in sorted(zip(xyxy, s, c), key=lambda z: -z[1]):
            if len(gb) == 0:
                break
            ix1 = np.maximum(bb[0], gb[:, 0]); iy1 = np.maximum(bb[1], gb[:, 1])
            ix2 = np.minimum(bb[2], gb[:, 2]); iy2 = np.minimum(bb[3], gb[:, 3])
            ic = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
            alan = (bb[2] - bb[0]) * (bb[3] - bb[1]) + (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1]) - ic
            iou = ic / np.maximum(alan, 1e-9)
            iou[(gc != cc) | kul] = 0
            j = int(np.argmax(iou))
            if iou[j] >= 0.5:
                kul[j] = True
                t += 1
        tp += t
        fp += len(s) - t
        fn += len(gb) - t
    return tp, fp, fn


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0


def ov_tahminci(cm):
    req = cm.create_infer_request()

    def f(v):
        req.infer({0: onisle(v["lb"])})
        return req.get_output_tensor(0).data.copy()
    return f


def sqnr(x, xh):
    return 10 * math.log10(float((x.astype(np.float64) ** 2).sum()) / max(float(((x - xh).astype(np.float64) ** 2).sum()), 1e-30))


def p50_p95(lst):
    a = np.sort(np.array(lst))
    return float(np.percentile(a, 50)), float(np.percentile(a, 95))


F32 = {"INFERENCE_PRECISION_HINT": "f32"}


# ---------------------------------------------------------------- elle
def asama_elle():
    print("=== E1: afin nicemleme, etkinleştirme aralığı [-0,28; 5,95], uint8 (q: 0..255) ===")
    a, b = -0.28, 5.95
    s = (b - a) / 255
    z = 0 - a / s
    print(f"E1 ölçek s = (b-a)/255 = {(b - a):.2f}/255 = {s:.6f}")
    print(f"E1 sıfır noktası z = qmin - a/s = {z:.4f} -> z = {round(z)}")
    for x in (1.0, 0.0, -0.28, 5.95):
        q = min(max(round(x / s) + round(z), 0), 255)
        xh = s * (q - round(z))
        print(f"E1 x={x:+.2f}: x/s={x / s:.4f}, q=round(x/s)+z={q}, x_hat={xh:.5f}, hata={abs(x - xh):.5f} (s/2={s / 2:.5f})")
    print("=== E2: tamsayı nokta çarpımı (Jacob ve ark. Denk. 4, 7, 8) ===")
    w = np.array([0.30, -0.12, 0.05]); x = np.array([1.0, -0.4, 3.0])
    sw = np.abs(w).max() / 127
    qw = np.clip(np.round(w / sw), -127, 127).astype(int)
    xmin, xmax = -0.5, 3.0
    sx = (xmax - xmin) / 255
    zx = round(0 - xmin / sx)
    qx = np.clip(np.round(x / sx) + zx, 0, 255).astype(int)
    print(f"E2 s_w = 0,30/127 = {sw:.6f}; q_w = {qw.tolist()}   (z_w = 0, simetrik)")
    print(f"E2 s_x = (3 - (-0,5))/255 = {sx:.6f}; z_x = {zx}; q_x = {qx.tolist()}")
    acc = int(((qx - zx) * qw).sum())
    acc7 = int(-zx * qw.sum() + (qx * qw).sum())
    print(f"E2 Denk.(4): sum (q_x - z_x) q_w = {acc}; Denk.(7) açılımı: sum q_x q_w - z_x sum q_w = {int((qx * qw).sum())} - {zx}*{int(qw.sum())} = {acc7}")
    ref = float((w * x).sum())
    cikis = sx * sw * acc
    print(f"E2 kayan nokta w.x = {ref:.5f}; tamsayı sonuç s_x s_w acc = {cikis:.5f}; fark = {abs(ref - cikis):.5f}")
    sy = 0.01
    M = sx * sw / sy
    n = 0
    M0 = M
    while M0 < 0.5:
        M0 *= 2; n += 1
    print(f"E2 çıktı ölçeği s_y = {sy}; M = s_x s_w / s_y = {M:.6f} = 2^-{n} * {M0:.6f}; sabit nokta tamsayısı round(2^31 M0) = {round(2 ** 31 * M0)}")
    print("=== E3: ön işleme (PrePostProcessor) tek piksel ===")
    bgr = np.array([10, 128, 250], np.uint8)
    rgb = bgr[::-1]
    print(f"E3 BGR u8 = {bgr.tolist()} -> RGB = {rgb.tolist()} -> /255 = {np.round(rgb / 255, 5).tolist()}")
    print("=== E4: letterbox sayıları (görüntü 500x375, w x h) ===")
    h, w_ = 375, 500
    r = min(S / h, S / w_)
    nw, nh = round(w_ * r), round(h * r)
    dh = (S - nh) / 2
    print(f"E4 r = min(640/375, 640/500) = {r:.4f}; yeni boyut {nw}x{nh}; dikey dolgu toplam {S - nh}, üst = round({dh - 0.1:.1f}) = {round(dh - 0.1)}, alt = round({dh + 0.1:.1f}) = {round(dh + 0.1)}")
    print(f"E4 geri dönüş: kutu x1=320 (letterbox) -> (320 - sol)/r = {(320 - 0) / r:.2f} piksel; y1=240 -> (240 - {round(dh - 0.1)})/r = {(240 - round(dh - 0.1)) / r:.2f}")
    print("=== E5: Little yasası: L = lambda W ===")
    for ist, gec in ((1, 12.0), (4, 30.0), (8, 52.0)):
        print(f"E5 eşzamanlı istek N={ist}, istek başına gecikme W={gec} ms -> verim lambda = N/W = {ist / gec * 1000:.1f} istek/sn")
    print("=== E6: model büyüklüğü ===")
    par = 2616248
    print(f"E6 yolo11n parametre = {par}; FP32 ağırlık = {par * 4 / 2 ** 20:.2f} MiB; INT8 ağırlık = {par / 2 ** 20:.2f} MiB; oran = 4")


# ---------------------------------------------------------------- donustur
def asama_donustur():
    import onnx
    import onnxruntime as ort
    import openvino as ov
    import torch
    from ultralytics import YOLO
    TMP.mkdir(parents=True, exist_ok=True)
    if not (TMP / "yolo11n.pt").exists():
        (TMP / "yolo11n.pt").write_bytes(PT.read_bytes())
    ym = YOLO(str(TMP / "yolo11n.pt"))
    if not ONNX.exists():
        sessiz(ym.export, format="onnx", imgsz=S, batch=1, dynamic=False, simplify=False, opset=17, device="cpu")
    o = onnx.load(str(ONNX))
    from collections import Counter
    giris = [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in o.graph.input]
    cikis = [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in o.graph.output]
    print(f"H1 ONNX: {ONNX.name}, {mb(ONNX):.2f} MiB, opset {o.opset_import[0].version}, girdi {giris}, çıktı {cikis}")
    print(f"H1 ONNX düğüm sayısı {len(o.graph.node)}; en sık: {Counter(n.op_type for n in o.graph.node).most_common(5)}")

    m = ov.convert_model(str(ONNX))
    print(f"H2 ov.convert_model: girdi {m.inputs[0].partial_shape} {m.inputs[0].element_type}, çıktı {m.outputs[0].partial_shape}; düğüm {len(m.get_ops())}")
    print(f"H2 OV op türleri (ilk 6): {Counter(op.get_type_name() for op in m.get_ops()).most_common(6)}")
    IR32.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(m, str(IR32), compress_to_fp16=False)
    d16 = TMP / "ir_fp16"
    d16.mkdir(exist_ok=True)
    ov.save_model(m, str(d16 / "yolo11n.xml"), compress_to_fp16=True)
    ovc_dir = TMP / "ir_ovc"
    ovc_dir.mkdir(exist_ok=True)
    ovc = KOK / ".venv-gpu" / "Scripts" / "ovc.exe"
    r = subprocess.run([str(ovc), str(ONNX), "--output_model", str(ovc_dir / "yolo11n.xml"), "--compress_to_fp16", "False"],
                       capture_output=True, text=True)
    print(f"H3 ovc çıkış kodu {r.returncode}; iletinin son satırı: {(r.stdout.strip().splitlines() or [''])[-1][:110]}")
    h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]
    print(f"H3 yolo11n.bin SHA-256 (ilk 12): convert_model {h(IR32.with_suffix('.bin'))}; ovc {h(ovc_dir / 'yolo11n.bin')}")
    for ad, p in (("FP32 IR", IR32), ("FP16 IR", d16 / "yolo11n.xml")):
        print(f"H4 {ad}: xml {mb(p) * 1024:.1f} KiB, bin {mb(p.with_suffix('.bin')):.2f} MiB")
    # PyTorch'tan doğrudan
    try:
        net = ym.model.eval().float()

        class Sar(torch.nn.Module):
            def __init__(self, a):
                super().__init__()
                self.a = a

            def forward(self, x):
                y = self.a(x)
                return y[0] if isinstance(y, (list, tuple)) else y
        ornek = torch.zeros(1, 3, S, S)
        try:                                            # ısınma çağrısı olmadan iz sürme tutarsız graf bulur
            sessiz(ov.convert_model, Sar(net), example_input=ornek)
            print("H5 ısınmasız dönüşüm: başarılı")
        except RuntimeError as e:
            print(f"H5 ısınmasız dönüşüm hata verdi: {str(e).splitlines()[0][:60]} ({[l.strip() for l in str(e).splitlines() if 'differed' in l][:1]})")
        with torch.no_grad():
            net(ornek)                                  # Detect başlığı çıpa tablosunu ilk çağrıda önbelleğe alır
        mt = sessiz(ov.convert_model, Sar(net), example_input=ornek)
        print(f"H5 ov.convert_model(torch.nn.Module, example_input): çıktı {mt.outputs[0].partial_shape}, düğüm {len(mt.get_ops())}")
    except Exception as e:
        mt = None
        print(f"H5 PyTorch'tan doğrudan dönüşüm hata verdi: {type(e).__name__}: {str(e).splitlines()[0][:90]}")

    # sayısal karşılaştırma: bir val görüntüsü
    gor = goruntu_yukle(VAL, val_listesi(1))[0]
    x = onisle(gor["lb"])
    with torch.no_grad():
        yt = net(torch.from_numpy(x))
        yt = (yt[0] if isinstance(yt, (list, tuple)) else yt).numpy()
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    yo = sess.run(None, {"images": x})[0]
    core = ov.Core()
    cm32 = core.compile_model(m, "CPU", F32)
    y32 = cm32(x)[0]
    cmd = core.compile_model(m, "CPU")
    ydef = cmd(x)[0]
    print(f"H6 CPU varsayılan INFERENCE_PRECISION_HINT = {cmd.get_property('INFERENCE_PRECISION_HINT')}; f32 istenen = {cm32.get_property('INFERENCE_PRECISION_HINT')}")
    print(f"H6 PyTorch ile ONNX Runtime CPU: maks |fark| = {np.abs(yt - yo).max():.2e}, SQNR = {sqnr(yt, yo):.1f} dB")
    print(f"H6 PyTorch ile OpenVINO (f32): maks |fark| = {np.abs(yt - y32).max():.2e}, SQNR = {sqnr(yt, y32):.1f} dB")
    print(f"H6 PyTorch ile OpenVINO (varsayılan ipucu): maks |fark| = {np.abs(yt - ydef).max():.2e}, SQNR = {sqnr(yt, ydef):.1f} dB")
    if mt is not None:
        ymt = core.compile_model(mt, "CPU", F32)(x)[0]
        print(f"H6 PyTorch'tan dönüştürülen IR (f32) ile PyTorch: maks |fark| = {np.abs(yt - ymt).max():.2e}")
    # varsayılan ipucu: sınıf skorlarında kutu kararı
    k32 = (y32[0, 4:] > 0.25).sum(); kd = (ydef[0, 4:] > 0.25).sum(); kt = (yt[0, 4:] > 0.25).sum()
    print(f"H6 skor > 0,25 olan (çıpa, sınıf) sayısı: PyTorch {kt}, OV f32 {k32}, OV varsayılan {kd}")
    # mAP: 100-499
    gor_v = goruntu_yukle(VAL, val_listesi(500))
    sonuc_yaz(val_n=len(gor_v))
    t = time.perf_counter()
    mp32 = coco_map(ov_tahminci(cm32), gor_v[100:], None)
    sn = time.perf_counter() - t
    mpd = coco_map(ov_tahminci(cmd), gor_v[100:], None)
    print(f"H7 mAP@0,5:0,95 (val görüntü 100-499, 400 adet): OV FP32 (f32 ipucu) {mp32[0]:.4f}, mAP@0,5 {mp32[1]:.4f}; ölçüm {sn:.1f} sn")
    print(f"H7 mAP@0,5:0,95: OV FP32 (varsayılan ipucu = bf16) {mpd[0]:.4f}, mAP@0,5 {mpd[1]:.4f}")
    sonuc_yaz(map_fp32=mp32, map_fp32_varsayilan=mpd)


# ---------------------------------------------------------------- ppp
def asama_ppp():
    import openvino as ov
    from openvino import Layout, Type
    from openvino.preprocess import ColorFormat, PrePostProcessor
    core = ov.Core()
    m = core.read_model(str(IR32))
    ppp = PrePostProcessor(core.read_model(str(IR32)))        # build() modeli yerinde değiştirir: ayrı kopya
    ppp.input().tensor().set_element_type(Type.u8).set_layout(Layout("NHWC")).set_color_format(ColorFormat.BGR)
    ppp.input().model().set_layout(Layout("NCHW"))
    ppp.input().preprocess().convert_element_type(Type.f32).convert_color(ColorFormat.RGB).scale(255.0)
    mp = ppp.build()
    print(f"P1 PrePostProcessor sonrası girdi: {mp.inputs[0].partial_shape} {mp.inputs[0].element_type}; ilk girdi adı {mp.inputs[0].get_any_name()}")
    ov.save_model(mp, str(TMP / "ir_fp32_ppp" / "yolo11n.xml"), compress_to_fp16=False)
    gor = goruntu_yukle(VAL, val_listesi(30))
    cm_a = core.compile_model(m, "CPU", {**F32, "PERFORMANCE_HINT": "LATENCY"})
    cm_b = core.compile_model(mp, "CPU", {**F32, "PERFORMANCE_HINT": "LATENCY"})
    ra, rb = cm_a.create_infer_request(), cm_b.create_infer_request()
    mx = 0.0
    for v in gor[:10]:
        ya = ra.infer({0: onisle(v["lb"])})[0]
        yb = rb.infer({0: v["lb"][None]})[0]
        mx = max(mx, float(np.abs(ya - yb).max()))
    print(f"P2 elle ön işleme ile gömülü ön işleme: 10 görüntüde maks |çıktı farkı| = {mx:.2e}")
    # süre: ön işleme + çıkarım
    ta, tb, pa = [], [], []
    lb = gor[0]["lb"]
    for tur in range(3):
        for _ in range(100):
            t0 = time.perf_counter(); x = onisle(lb); t1 = time.perf_counter(); ra.infer({0: x}); t2 = time.perf_counter()
            pa.append((t1 - t0) * 1e3); ta.append((t2 - t0) * 1e3)
            t0 = time.perf_counter(); rb.infer({0: lb[None]}); t1 = time.perf_counter()
            tb.append((t1 - t0) * 1e3)
    a50, a95 = p50_p95(ta); b50, b95 = p50_p95(tb)
    print(f"P3 numpy ön işleme (RGB, NCHW, f32, /255) tek başına: p50 {p50_p95(pa)[0]:.2f} ms")
    print(f"P3 uçtan uca (ön işleme + çıkarım), elle: p50 {a50:.2f} ms, p95 {a95:.2f} ms")
    print(f"P3 uçtan uca, PrePostProcessor gömülü: p50 {b50:.2f} ms, p95 {b95:.2f} ms")
    print(f"P3 girdi baytı: elle f32 NCHW {1 * 3 * S * S * 4 / 2 ** 20:.2f} MiB; gömülü u8 NHWC {1 * 3 * S * S / 2 ** 20:.2f} MiB")
    sonuc_yaz(ppp=dict(elle_p50=a50, gomulu_p50=b50, onisle_p50=p50_p95(pa)[0]))


# ---------------------------------------------------------------- nicemle
def kalibrasyon_dizisi():
    adlar = sorted(COCO128.glob("*.jpg"))[:128]
    return [onisle(v["lb"]) for v in goruntu_yukle(COCO128, adlar)]


def bas_ignored():
    import nncf
    return nncf.IgnoredScope(patterns=[r"/model\.23/dfl/.*", r"/model\.23/(Add|Add_1|Add_2|Sub|Sub_1|Div|Div_1|Mul_1|Mul_2)"])


def varyant_ayar(ad):
    import nncf
    P, M = nncf.QuantizationPreset.PERFORMANCE, nncf.QuantizationPreset.MIXED
    return {"A": dict(preset=P), "B": dict(preset=M), "C": dict(preset=M, ignored_scope=bas_ignored()),
            "D": dict(preset=P, ignored_scope=bas_ignored())}[ad]


def asama_nicemle(varyantlar):
    import nncf
    import openvino as ov
    core = ov.Core()
    m = core.read_model(str(IR32))
    cal = kalibrasyon_dizisi()
    ds = nncf.Dataset(cal)
    gor_v = goruntu_yukle(VAL, val_listesi(500))
    cm32 = core.compile_model(m, "CPU", F32)
    x_s = [onisle(v["lb"]) for v in gor_v[:20]]
    y32_s = [cm32(x)[0] for x in x_s]
    print(f"N1 kalibrasyon: COCO128'den {len(cal)} görüntü; öğe şekli {cal[0].shape} {cal[0].dtype}")
    sonuc = sonuc_oku().get("nicemle", {})
    for ad in varyantlar:
        ayar = varyant_ayar(ad)
        t = time.perf_counter()
        qm = sessiz(nncf.quantize, m, ds, subset_size=len(cal), **ayar)
        sn = time.perf_counter() - t
        d = TMP / f"ir_int8_{ad}"
        ov.save_model(qm, str(d / "yolo11n.xml"), compress_to_fp16=False)
        from collections import Counter
        sayac = Counter(op.get_type_name() for op in qm.get_ops())
        cm = core.compile_model(qm, "CPU", {**F32, "PERFORMANCE_HINT": "LATENCY"})
        mp = coco_map(ov_tahminci(cm), gor_v[100:], None)
        yq = [cm(x)[0] for x in x_s]
        sq_kutu = sqnr(np.concatenate([y[0, :4] for y in y32_s]), np.concatenate([y[0, :4] for y in yq]))
        sq_sinif = sqnr(np.concatenate([y[0, 4:] for y in y32_s]), np.concatenate([y[0, 4:] for y in yq]))
        req = cm.create_infer_request(); x0 = x_s[0]
        tl = []
        for i in range(80):
            t0 = time.perf_counter(); req.infer({0: x0}); tl.append((time.perf_counter() - t0) * 1e3)
        lat = statistics.median(tl[20:])
        ad_ayar = f"{ayar['preset'].value}{' + ignored_scope' if 'ignored_scope' in ayar else ''}"
        print(f"N2 varyant {ad} ({ad_ayar}): nicemleme {sn:.1f} sn; FakeQuantize {sayac.get('FakeQuantize', 0)}; bin {mb(d / 'yolo11n.bin'):.2f} MiB; "
              f"mAP@0,5:0,95 {mp[0]:.4f}, mAP@0,5 {mp[1]:.4f}; SQNR kutu {sq_kutu:.1f} dB, sınıf {sq_sinif:.1f} dB; gecikme p50 {lat:.2f} ms")
        sonuc[ad] = dict(sn=sn, fq=sayac.get("FakeQuantize", 0), bin_mib=mb(d / "yolo11n.bin"), map=mp[0], map50=mp[1],
                         sqnr_kutu=sq_kutu, sqnr_sinif=sq_sinif, lat=lat, ad=ad_ayar)
        sonuc_yaz(nicemle=sonuc)
    mp32 = sonuc_oku()["map_fp32"]
    print(f"N3 FP32 taban: mAP@0,5:0,95 {mp32[0]:.4f}; mAP@0,5 {mp32[1]:.4f}; bin {mb(IR32.with_suffix('.bin')):.2f} MiB")
    en = max(sonuc, key=lambda k: sonuc[k]["map"])
    print(f"N3 en yüksek mAP: varyant {en} ({sonuc[en]['map']:.4f}); düşüş {mp32[0] - sonuc[en]['map']:+.4f}")
    src = TMP / f"ir_int8_{en}"
    IR8.parent.mkdir(exist_ok=True)
    for f in src.iterdir():
        (IR8.parent / f.name).write_bytes(f.read_bytes())
    sonuc_yaz(secilen=en)


# ---------------------------------------------------------------- denetim
def asama_denetim():
    import nncf
    import openvino as ov
    core = ov.Core()
    m = core.read_model(str(IR32))
    cal = nncf.Dataset(kalibrasyon_dizisi())
    gor_v = goruntu_yukle(VAL, val_listesi(500))
    dogr = gor_v[:100]
    sec = list(range(0, 100, 2))                       # denetim görüntüleri: 50 adet
    cm32 = core.compile_model(m, "CPU", F32)
    tp, fp, fn = f1_say(ov_tahminci(cm32), [dogr[i] for i in sec])
    f1_fp32 = f1(tp, fp, fn)
    print(f"D1 FP32 F1 (skor>=0,25, IoU>=0,5; denetim kümesi {len(sec)} görüntü): tp={tp}, fp={fp}, fn={fn}, F1={f1_fp32:.4f}")

    def dogrulama(model, ogeler):
        tah = ov_tahminci(model)
        tp = fp = fn = 0
        for i in ogeler:
            a, b, c = f1_say(tah, [dogr[i]])
            tp += a; fp += b; fn += c
        return f1(tp, fp, fn), None

    val = nncf.Dataset(sec)
    t = time.perf_counter()
    ad = nncf.AdvancedAccuracyRestorerParameters(max_num_iterations=8, ranking_subset_size=10)
    qa = sessiz(nncf.quantize_with_accuracy_control, m, cal, val, dogrulama, max_drop=0.01, drop_type=nncf.DropType.ABSOLUTE,
                preset=nncf.QuantizationPreset.PERFORMANCE, subset_size=128, advanced_accuracy_restorer_parameters=ad)
    sn = time.perf_counter() - t
    from collections import Counter
    sayac = Counter(op.get_type_name() for op in qa.get_ops())
    d = TMP / "ir_int8_denetim"
    ov.save_model(qa, str(d / "yolo11n.xml"), compress_to_fp16=False)
    cmq = core.compile_model(qa, "CPU", F32)
    tp, fp, fn = f1_say(ov_tahminci(cmq), [dogr[i] for i in sec])
    fq_d = f1(tp, fp, fn)
    # düz PTQ (aynı preset) ile karşılaştır
    qd = sessiz(nncf.quantize, m, cal, preset=nncf.QuantizationPreset.PERFORMANCE, subset_size=128)
    sayac_d = Counter(op.get_type_name() for op in qd.get_ops())
    cmd = core.compile_model(qd, "CPU", F32)
    tp, fp, fn = f1_say(ov_tahminci(cmd), [dogr[i] for i in sec])
    f1_duz = f1(tp, fp, fn)
    print(f"D2 düz PTQ (PERFORMANCE): FakeQuantize {sayac_d.get('FakeQuantize', 0)}, F1 {f1_duz:.4f}, düşüş {f1_fp32 - f1_duz:+.4f}")
    print(f"D2 doğruluk denetimli (max_drop=0,01, mutlak): {sn:.1f} sn; FakeQuantize {sayac.get('FakeQuantize', 0)}, F1 {fq_d:.4f}, düşüş {f1_fp32 - fq_d:+.4f}")
    gv = gor_v[100:]
    mp_d = coco_map(ov_tahminci(cmd), gv, None)
    mp_a = coco_map(ov_tahminci(cmq), gv, None)
    print(f"D3 nihai mAP@0,5:0,95 (görüntü 100-499): düz PTQ {mp_d[0]:.4f}; denetimli {mp_a[0]:.4f}")
    print(f"D3 bin boyutu: düz {mb(TMP / 'ir_int8_A' / 'yolo11n.bin') if (TMP / 'ir_int8_A').exists() else float('nan'):.2f} MiB; denetimli {mb(d / 'yolo11n.bin'):.2f} MiB")
    sonuc_yaz(denetim=dict(f1_fp32=f1_fp32, f1_duz=f1_duz, f1_den=fq_d, fq_duz=sayac_d.get("FakeQuantize", 0),
                           fq_den=sayac.get("FakeQuantize", 0), sn=sn, map_duz=mp_d[0], map_den=mp_a[0]))
    print(f"D4 kaldırılan API: hasattr(nncf, 'create_compressed_model') = {hasattr(nncf, 'create_compressed_model')}; "
          f"hasattr(nncf.torch, 'create_compressed_model') = {hasattr(__import__('nncf.torch', fromlist=['x']), 'create_compressed_model')}; "
          f"hasattr(nncf.torch, 'wrap_model') = {hasattr(__import__('nncf.torch', fromlist=['x']), 'wrap_model')}")


# ---------------------------------------------------------------- olc
def benchmark_app(xml, mod, sn=10):
    ba = KOK / ".venv-gpu" / "Scripts" / "benchmark_app.exe"
    api = "sync" if mod == "latency" else "async"
    r = subprocess.run([str(ba), "-m", str(xml), "-d", "CPU", "-hint", mod, "-api", api, "-t", str(sn), "-infer_precision", "f32", "-shape", "[1,3,640,640]"],
                       capture_output=True, text=True)
    out = r.stdout + r.stderr
    veri = {}
    for satir in out.splitlines():
        s = satir.split("]")[-1].strip()
        for anahtar in ("Median:", "Average:", "Min:", "Max:", "Throughput:"):
            if s.startswith(anahtar) and anahtar not in veri:
                veri[anahtar] = s
    return veri


def asama_olc():
    import openvino as ov
    core = ov.Core()
    gor = goruntu_yukle(VAL, val_listesi(1))
    x = onisle(gor[0]["lb"])
    kay = {}
    modeller = {"FP32": IR32, "INT8": IR8}
    print(f"B0 CPU: {core.get_property('CPU', 'FULL_DEVICE_NAME').strip()}; mantıksal çekirdek {os.cpu_count()}; yetenekler {core.get_property('CPU', 'OPTIMIZATION_CAPABILITIES')}")
    # LATENCY, eşzamanlı, batch 1
    cms = {k: core.compile_model(core.read_model(str(p)), "CPU", {**F32, "PERFORMANCE_HINT": "LATENCY"}) for k, p in modeller.items()}
    for k, cm in cms.items():
        print(f"B1 {k} LATENCY: NUM_STREAMS={cm.get_property('NUM_STREAMS')}, INFERENCE_NUM_THREADS={cm.get_property('INFERENCE_NUM_THREADS')}, "
              f"OPTIMAL_NUMBER_OF_INFER_REQUESTS={cm.get_property('OPTIMAL_NUMBER_OF_INFER_REQUESTS')}")
    reqs = {k: cm.create_infer_request() for k, cm in cms.items()}
    sure = {k: [] for k in cms}
    for k, r in reqs.items():
        for _ in range(40):
            r.infer({0: x})
    for tur in range(3):                                # turları serpiştir: yük dalgalanmasını dağıt
        for k, r in reqs.items():
            for _ in range(100):
                t0 = time.perf_counter(); r.infer({0: x}); sure[k].append((time.perf_counter() - t0) * 1e3)
    for k in cms:
        p50, p95 = p50_p95(sure[k])
        kay[f"lat_{k}"] = dict(p50=p50, p95=p95, min=min(sure[k]), ort=statistics.mean(sure[k]))
        print(f"B2 {k} gecikme (batch 1, 300 çağrı): p50 {p50:.2f} ms, p95 {p95:.2f} ms, en küçük {min(sure[k]):.2f} ms; "
              f"p50'den FPS {1000 / p50:.1f}")
    print(f"B2 INT8/FP32 p50 oranı = {kay['lat_FP32']['p50'] / kay['lat_INT8']['p50']:.2f}x")
    # THROUGHPUT: ipucu
    for k, p in modeller.items():
        mt = core.read_model(str(p))
        cm = core.compile_model(mt, "CPU", {**F32, "PERFORMANCE_HINT": "THROUGHPUT"})
        ns, opt, thr = cm.get_property("NUM_STREAMS"), cm.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS"), cm.get_property("INFERENCE_NUM_THREADS")
        fps, lat_ort = verim(cm, x, opt, 600)
        kay[f"thr_{k}"] = dict(streams=int(ns), opt=int(opt), fps=fps, lat=lat_ort)
        print(f"B3 {k} THROUGHPUT ipucu: NUM_STREAMS={ns}, OPTIMAL_NUMBER_OF_INFER_REQUESTS={opt}, INFERENCE_NUM_THREADS={thr}: {fps:.1f} FPS; istek başına gecikme ort. {lat_ort:.1f} ms; Little: N/W = {opt / lat_ort * 1000:.1f}")
    # akış taraması
    tarama = {"FP32": {}, "INT8": {}}
    for k, p in modeller.items():
        mt = core.read_model(str(p))
        for n in (1, 2, 4, 8, 16):
            cm = core.compile_model(mt, "CPU", {**F32, "NUM_STREAMS": n})
            en = max(verim(cm, x, n, 300)[0] for _ in range(2))
            tarama[k][n] = en
        print(f"B4 {k} NUM_STREAMS taraması (iş sayısı = akış sayısı, 300 kare, iki denemenin iyisi): "
              + ", ".join(f"{n} akış {v:.1f} FPS" for n, v in tarama[k].items()))
    kay["tarama"] = tarama
    # benchmark_app çapraz denetim
    for k, p in modeller.items():
        for mod in ("latency", "throughput"):
            v = benchmark_app(p, mod, 8)
            print(f"B5 benchmark_app {k} {mod}: " + "; ".join(f"{a} {b}" for a, b in v.items() if a in ("Median:", "Throughput:")))
            kay[f"ba_{k}_{mod}"] = v
    sonuc_yaz(olc=kay)


def verim(cm, x, is_sayisi, kare):
    import openvino as ov
    q = ov.AsyncInferQueue(cm, is_sayisi)
    lat = []

    def cb(req, t0):
        lat.append((time.perf_counter() - t0) * 1e3)
    q.set_callback(cb)
    for _ in range(is_sayisi * 2):
        q.start_async({0: x}, time.perf_counter())
    q.wait_all()
    lat.clear()
    t = time.perf_counter()
    for _ in range(kare):
        q.start_async({0: x}, time.perf_counter())
    q.wait_all()
    sn = time.perf_counter() - t
    return kare / sn, statistics.mean(lat)


# ---------------------------------------------------------------- cihaz
def asama_cihaz():
    import openvino as ov
    core = ov.Core()
    print(f"C1 OpenVINO {ov.__version__.split('-')[0]}; available_devices = {core.available_devices}")
    for d in core.available_devices:
        print(f"C1 {d}: {core.get_property(d, 'FULL_DEVICE_NAME').strip()}; TYPE {core.get_property(d, 'DEVICE_TYPE')}")
    print(f"C1 'NPU' available_devices içinde mi: {'NPU' in core.available_devices}")
    m = core.read_model(str(IR32))
    cm = core.compile_model(m, "AUTO", {"PERFORMANCE_HINT": "LATENCY"})
    print(f"C2 AUTO (ipucu LATENCY): EXECUTION_DEVICES = {cm.get_property('EXECUTION_DEVICES')}")
    cm2 = core.compile_model(m, "AUTO:CPU", {"PERFORMANCE_HINT": "LATENCY"})
    print(f"C2 AUTO:CPU: EXECUTION_DEVICES = {cm2.get_property('EXECUTION_DEVICES')}")
    for d in [x for x in core.available_devices if x.startswith("GPU")]:
        r = subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__)), "--asama", "cihaz1", "--cihaz", d],
                           capture_output=True, text=True, timeout=240)
        son = [s for s in r.stdout.splitlines() if s.startswith("C3")]
        print("\n".join(son) if son else f"C3 {d}: çıktı yok; çıkış kodu {r.returncode}; {r.stderr.strip()[-120:]}")


def asama_cihaz1(dev):
    import openvino as ov
    core = ov.Core()
    m = core.read_model(str(IR32))
    gor = goruntu_yukle(VAL, val_listesi(1))
    x = onisle(gor[0]["lb"])
    try:
        t = time.perf_counter()
        cm = core.compile_model(m, dev, {"PERFORMANCE_HINT": "LATENCY"})
        derle = time.perf_counter() - t
        req = cm.create_infer_request()
        y = req.infer({0: x})[0]
        yref = core.compile_model(m, "CPU", F32)(x)[0]
        tl = []
        for i in range(60):
            t0 = time.perf_counter(); req.infer({0: x}); tl.append((time.perf_counter() - t0) * 1e3)
        print(f"C3 {dev}: derleme {derle:.1f} sn; gecikme p50 {statistics.median(tl[10:]):.2f} ms; CPU f32 ile SQNR {sqnr(yref, y):.1f} dB; "
              f"INFERENCE_PRECISION_HINT {cm.get_property('INFERENCE_PRECISION_HINT')}")
    except Exception as e:
        print(f"C3 {dev}: derleme/çalıştırma hatası: {type(e).__name__}: {str(e).strip().splitlines()[0][:110]}")


# ---------------------------------------------------------------- trt
def asama_trt():
    import tensorrt as trt
    import torch

    class G(trt.ILogger):
        def __init__(self):
            trt.ILogger.__init__(self)

        def log(self, sev, msg):
            pass
    L = G()
    gor = goruntu_yukle(VAL, val_listesi(1))
    x = torch.from_numpy(onisle(gor[0]["lb"]))
    print(f"T1 TensorRT {trt.__version__}; GPU {torch.cuda.get_device_name(0)}; trtexec yok, Python API kullanıldı")
    kay = {}
    # TensorRT 11'de BuilderFlag.FP16 yok: FP16 için ONNX'in kendisi FP16 üretilir (ultralytics half=True, GPU gerekir)
    d16 = TMP / "onnx_fp16"
    d16.mkdir(exist_ok=True)
    if not (d16 / "yolo11n.onnx").exists():
        (d16 / "yolo11n.pt").write_bytes((TMP / "yolo11n.pt").read_bytes())
        from ultralytics import YOLO
        sessiz(YOLO(str(d16 / "yolo11n.pt")).export, format="onnx", imgsz=S, batch=1, half=True, dynamic=False, simplify=False, opset=17, device=0)
    print(f"T1 FP16 ONNX: {mb(d16 / 'yolo11n.onnx'):.2f} MiB (FP32 ONNX {mb(ONNX):.2f} MiB)")
    for ad, yol, tip in (("FP32", ONNX, torch.float32), ("FP16", d16 / "yolo11n.onnx", torch.float16)):
        b = trt.Builder(L)
        net = b.create_network(0)
        pr = trt.OnnxParser(net, L)
        assert pr.parse_from_file(str(yol)), [pr.get_error(i).desc() for i in range(pr.num_errors)]
        cfg = b.create_builder_config()
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
        if ad == "FP32":
            cfg.clear_flag(trt.BuilderFlag.TF32)
        t = time.perf_counter()
        plan = b.build_serialized_network(net, cfg)
        derle = time.perf_counter() - t
        eng = trt.Runtime(L).deserialize_cuda_engine(plan)
        ctx = eng.create_execution_context()
        xg = x.to(tip).cuda(); y = torch.empty((1, 84, 8400), device="cuda", dtype=tip)
        ctx.set_tensor_address("images", xg.data_ptr()); ctx.set_tensor_address("output0", y.data_ptr())
        ak = torch.cuda.Stream()
        sure = []
        for i in range(120):
            t0 = time.perf_counter()
            with torch.cuda.stream(ak):
                xg.copy_(x.to(tip), non_blocking=True)
                ctx.execute_async_v3(ak.cuda_stream)
                yc = y.cpu()
            ak.synchronize()
            if i >= 20:
                sure.append((time.perf_counter() - t0) * 1e3)
        p50, p95 = p50_p95(sure)
        kay[ad] = dict(p50=p50, p95=p95, derle=derle, plan_mib=plan.nbytes / 2 ** 20)
        print(f"T2 TensorRT {ad}: derleme {derle:.1f} sn; plan {plan.nbytes / 2 ** 20:.2f} MiB; uçtan uca (girdi kopyası + çalıştır + çıktı kopyası, batch 1) p50 {p50:.2f} ms, p95 {p95:.2f} ms")
        np.save(TMP / f"trt_{ad}.npy", yc.float().numpy())
    import openvino as ov
    ycpu = ov.Core().compile_model(ov.Core().read_model(str(IR32)), "CPU", F32)(x.numpy())[0]
    for ad in kay:
        yt = np.load(TMP / f"trt_{ad}.npy")
        print(f"T3 TensorRT {ad} ile OpenVINO CPU FP32 çıktı SQNR = {sqnr(ycpu, yt):.1f} dB")
    sonuc_yaz(trt=kay)


# ---------------------------------------------------------------- sekil
def asama_sekil():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = sonuc_oku()
    o = r["olc"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, c in (("FP32", "#2b6cb0"), ("INT8", "#c05621")):
        n = list(o["tarama"][k].keys())
        ax[0].plot([int(i) for i in n], list(o["tarama"][k].values()), "o-", color=c, label=k)
    ax[0].set_xscale("log", base=2); ax[0].set_xlabel("NUM_STREAMS (= eşzamanlı istek)"); ax[0].set_ylabel("FPS (batch 1)")
    ax[0].set_title("Akış taraması (CPU)"); ax[0].legend(); ax[0].grid(alpha=.3)
    adlar = ["FP32 LATENCY p50", "INT8 LATENCY p50", "FP32 THROUGHPUT\nistek gecikmesi", "INT8 THROUGHPUT\nistek gecikmesi"]
    deg = [o["lat_FP32"]["p50"], o["lat_INT8"]["p50"], o["thr_FP32"]["lat"], o["thr_INT8"]["lat"]]
    ax[1].bar(adlar, deg, color=["#2b6cb0", "#c05621", "#63b3ed", "#ed8936"])
    ax[1].set_ylabel("ms"); ax[1].set_title("Bir isteğin gecikmesi")
    ax[1].tick_params(axis="x", labelsize=7)
    plt.tight_layout(); plt.savefig(CIKTI / "0017_akis_taramasi.png", dpi=110); plt.close()
    n = r["nicemle"]; m32 = r["map_fp32"][0]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.scatter([n[k]["lat"] for k in n], [n[k]["map"] for k in n], color="#c05621")
    for k in n:
        ax.annotate(f"{k}", (n[k]["lat"], n[k]["map"]), textcoords="offset points", xytext=(5, 4))
    ax.scatter([o["lat_FP32"]["p50"]], [m32], color="#2b6cb0"); ax.annotate("FP32", (o["lat_FP32"]["p50"], m32), textcoords="offset points", xytext=(5, 4))
    ax.set_xlabel("gecikme p50 (ms)"); ax.set_ylabel("mAP@0,5:0,95"); ax.set_title("Doğruluk ve gecikme: INT8 varyantları")
    ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(CIKTI / "0017_dogruluk_gecikme.png", dpi=110); plt.close()
    print("S1 şekiller yazıldı: 0017_akis_taramasi.png, 0017_dogruluk_gecikme.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asama", required=True)
    ap.add_argument("--cihaz", default="GPU.0")
    ap.add_argument("--varyant", default="A,B,C,D")
    a = ap.parse_args()
    np.random.seed(SEED)
    {"elle": asama_elle, "donustur": asama_donustur, "ppp": asama_ppp, "denetim": asama_denetim, "olc": asama_olc,
     "cihaz": asama_cihaz, "trt": asama_trt, "sekil": asama_sekil}.get(a.asama, lambda: None)() if a.asama not in ("nicemle", "cihaz1") else (
        asama_nicemle(a.varyant.split(",")) if a.asama == "nicemle" else asama_cihaz1(a.cihaz))


if __name__ == "__main__":
    main()
