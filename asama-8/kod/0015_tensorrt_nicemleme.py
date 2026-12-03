"""Ders 0015 — TensorRT'de hassasiyet ve INT8/FP8 kalibrasyonu.

Aşamalar (--asama):
  elle   : Q/DQ tamsayı hattı, INT8 ve FP8 ölçek kuralı, artık toplama, max/entropi/MSE eşiği (CPU)
  uret   : TensorRT 11 API denetimi, veri, ONNX (FP32, FP16 AutoCast), ModelOpt ile Q/DQ ekleme,
           Q/DQ yerleşimi ve kalibrasyon ölçekleri (CPU; GPU kullanmaz)
  derle  : her model için TensorRT planı (GPU)   [gpu1 = derle + olc]
  olc    : top-1, FP32 ile uyum, gecikme, verim, bellek (GPU)
  katman : Polygraphy ile blok çıktılarında FP32'ye göre SQNR (GPU)
  karma  : hassas blokları FP16'da bırakan karma model: nicemle, derle, ölç (GPU)
  sekil  : şekiller (CPU)

TensorRT 11'de INT8/FP8/FP16 oluşturucu bayrağı ve IInt8Calibrator yoktur; ağ güçlü tiplidir ve
nicemleme açıktır: ONNX grafındaki QuantizeLinear/DequantizeLinear (Q/DQ) düğümleri. Q/DQ'yu
NVIDIA Model Optimizer (ModelOpt) ekler. `trtexec` bu makinede yok; Python API kullanılır.

ModelOpt ve Polygraphy ortak ortama kurulmaz (onnxruntime-gpu'yu düşürür): `pip install --no-deps
--target asama-8/.denetim/0015_paketler nvidia-modelopt polygraphy onnxconverter-common onnxslim lief
cppimport pulp pybind11`; betik bu klasörü sys.path'e ekler.

Veri: Imagenette 2 (160 piksel sürümü, fast.ai) val 3925 görüntü; ResNet-50 ImageNet ağırlığı; 10
Imagenette sınıfı ImageNet-1k sınıflarına eşlenir. Kalibrasyon: train bölümünden 256 görüntü. Tohum 0.

Çalıştırma (cwd = asama-8):
  PY=.venv-gpu/Scripts/python.exe; GC="python ../araclar/gpu_calistir.py $PY -X utf8 kod/0015_tensorrt_nicemleme.py"
  $PY -X utf8 kod/0015_tensorrt_nicemleme.py --asama elle  > kod/cikti/0015_cikti.txt
  $PY -X utf8 kod/0015_tensorrt_nicemleme.py --asama uret >> kod/cikti/0015_cikti.txt
  $GC --asama derle >> kod/cikti/0015_cikti.txt ; $GC --asama olc >> ... ; $GC --asama katman >> ...
  $GC --asama karma >> ... ; $PY -X utf8 kod/0015_tensorrt_nicemleme.py --asama sekil
"""
import argparse
import collections
import contextlib
import importlib
import io
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--asama", choices=["elle", "uret", "derle", "olc", "katman", "karma", "sekil", "gpu1", "gpu2"], required=True)
ARG = ap.parse_args()

KOD = Path(__file__).resolve().parent
KOK = KOD.parent                                    # asama-8
CIKTI = KOD / "cikti"
GECICI = KOK / ".denetim"
GECICI.mkdir(exist_ok=True)
CIKTI.mkdir(exist_ok=True)
sys.path.insert(0, str(GECICI / "0015_paketler"))   # ModelOpt, Polygraphy
sys.path.insert(0, str(KOD))
VERI = GECICI / "0015_veri" / "imagenette2-160"
RESNET_AG = Path.home() / ".cache/torch/hub/checkpoints/resnet50-0676ba61.pth"
SONUC = GECICI / "0015_sonuc.json"
GIRDI, CIKTI_AD = "girdi", "logit"
PROFIL = (1, 8, 32)
# Imagenette sınıfları (klasör sırası) -> ImageNet-1k indeksi
IMAGENETTE = ["n01440764", "n02102040", "n02979186", "n03000684", "n03028079",
              "n03394916", "n03417042", "n03425413", "n03445777", "n03888257"]
IMAGENET_IDX = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]
MODELLER = ["fp32", "fp16", "int8_ent", "int8_max", "fp8_max", "fp8_448", "int8_ent_n16", "int8_koru", "int8_hassas"]
ACIKLAMA = {
    "fp32": "FP32 (TF32 açık)", "fp16": "FP16 (AutoCast)", "int8_ent": "INT8 entropi, 256 görüntü",
    "int8_max": "INT8 max, 256 görüntü", "fp8_max": "FP8 E4M3 max, ModelOpt ölçeği (amax/36)",
    "fp8_448": "FP8 E4M3 max, ölçek amax/448",
    "int8_ent_n16": "INT8 entropi, 16 görüntü", "int8_koru": "INT8 entropi, stem FP16",
    "int8_hassas": "INT8 entropi, hassas 2 blok FP16",
}


def g(ad):
    return str(GECICI / f"0015_{ad}")


def kaydet(anahtar, deger):
    d = json.loads(SONUC.read_text()) if SONUC.exists() else {}
    d[anahtar] = deger
    SONUC.write_text(json.dumps(d))


def oku():
    return json.loads(SONUC.read_text()) if SONUC.exists() else {}


ONEK = ""


def baslik(n, metin):
    print(f"\n=== {ONEK}{n}. {metin} ===")


def sessiz(f, *a, **k):
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon), contextlib.redirect_stderr(tampon):
        return f(*a, **k)


def sqnr_db(x, xh):
    """SQNR = 10 log10(||x||^2 / ||x - xh||^2) (kaynak notu, Dikkat)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    xh = np.asarray(xh, dtype=np.float64).ravel()
    hata = np.sum((x - xh) ** 2)
    return float("inf") if hata == 0 else 10.0 * math.log10(np.sum(x ** 2) / hata)


# ================================================================ elle
def elle():
    d9 = importlib.import_module("0009_fp8_int8_dogruluk")        # Ders 0009: fp_yuvarla, E4M3 ...

    baslik(1, "Q/DQ ve tamsayı hattı: tek çıktılı 1x1 evrişim (elle örnek)")
    x = np.array([0.62, -1.30, 2.06])
    w = np.array([0.50, -0.26, 0.10])
    amax_x, amax_w, amax_y = 2.54, 0.508, 1.27
    sx, sw, sy = amax_x / 127, amax_w / 127, amax_y / 127
    qx = np.clip(np.round(x / sx), -127, 127).astype(np.int32)
    qw = np.clip(np.round(w / sw), -127, 127).astype(np.int32)
    y32 = float(w @ x)
    xh, wh = qx * sx, qw * sw                                     # DQ
    y_dq = float(wh @ xh)                                         # DQ -> kayan nokta evrişim
    qy_dq = int(np.clip(np.round(y_dq / sy), -127, 127))          # Q
    acc = int(qx @ qw)                                            # int32 birikim
    M = sx * sw / sy
    qy_int = int(np.clip(np.round(acc * M), -127, 127))           # yeniden ölçekleme
    print(f"s_x={sx:.6f} s_w={sw:.6f} s_y={sy:.6f}   x={x.tolist()} w={w.tolist()}")
    print(f"q_x={qx.tolist()} q_w={qw.tolist()}   x^={xh.round(5).tolist()} w^={wh.round(5).tolist()}")
    print(f"FP32 y = {y32:.5f}   DQ-evrişim y = {y_dq:.5f}   Q(y) = {qy_dq}   Q(y)*s_y = {qy_dq * sy:.5f}")
    print(f"int32 birikim = {acc}   M = s_x s_w / s_y = {M:.6f}   acc*M = {acc * M:.4f}   q_y = {qy_int}")
    print(f"iki yol aynı tamsayıyı verir: {qy_dq == qy_int}   nicemleme hatası |y - s_y q_y| = {abs(y32 - qy_int * sy):.5f}")

    baslik(2, "Ölçek kuralı: INT8 amax/127, FP8 E4M3 amax/448 (aynı vektör)")
    v = np.array([0.03, -0.11, 0.27, 0.64, -1.05, 1.90])
    amax = float(np.abs(v).max())
    int8 = d9.int_nicemle(v, 8, amax)
    fp8 = d9.fp8_olcekli(v, d9.E4M3, amax)
    print(f"amax = {amax}   s_int8 = {amax / 127:.6f}   s_fp8 = {amax / 448:.6f}")
    print(f"INT8 x^ = {np.round(int8, 5).tolist()}   |hata| = {np.round(np.abs(v - int8), 5).tolist()}")
    print(f"FP8  x^ = {np.round(fp8, 5).tolist()}   |hata| = {np.round(np.abs(v - fp8), 5).tolist()}")
    print(f"SQNR: INT8 {sqnr_db(v, int8):.2f} dB   FP8 E4M3 {sqnr_db(v, fp8):.2f} dB")

    baslik(3, "Artık toplama: iki girdinin ölçeği farklıysa ham tamsayılar toplanamaz")
    s1, s2 = 0.02, 0.05
    a, b = 1.0, 1.0
    q1, q2 = round(a / s1), round(b / s2)
    print(f"a = b = 1.0   s1 = {s1}  q1 = {q1}   s2 = {s2}  q2 = {q2}")
    print(f"ham toplam q1+q2 = {q1 + q2}  -> s1*(q1+q2) = {s1 * (q1 + q2):.2f}  (doğru toplam 2.00)")
    print(f"DQ sonra topla: s1*q1 + s2*q2 = {s1 * q1 + s2 * q2:.2f}")

    baslik(4, "Kalibrasyon eşiği: max, entropi (KL), MSE (sentetik log-normal aktivasyon, 1 milyon örnek)")
    rng = np.random.default_rng(0)
    t = rng.lognormal(0.0, 0.8, 1_000_000)                        # pozitif, ağır kuyruklu (ReLU çıktısı gibi)
    amax = float(t.max())

    def nic(T):
        s = T / 127
        return np.clip(np.round(t / s), 0, 127) * s
    T_mse = min(np.linspace(1, amax, 400), key=lambda T: float(np.mean((t - nic(T)) ** 2)))
    nb = 2048
    hist, kenar = np.histogram(t, bins=nb, range=(0, amax))

    def kl(i, nq=128):
        P = hist[:i].astype(float).copy()
        P[i - 1] += hist[i:].sum()
        nz = P > 0
        parca = np.minimum(np.arange(i) * nq // i, nq - 1)
        top = np.bincount(parca, weights=hist[:i], minlength=nq)
        say = np.bincount(parca, weights=hist[:i] > 0, minlength=nq)
        Q = np.where(hist[:i] > 0, top[parca] / np.maximum(say[parca], 1), 0.0)
        p, q = P / P.sum(), Q / max(Q.sum(), 1e-12)
        ok = nz & (q > 0)
        return float(np.sum(p[ok] * np.log(p[ok] / q[ok])))
    i_ent = min(range(128, nb + 1, 8), key=kl)
    T_ent = float(kenar[i_ent])
    for ad, T in (("max", amax), ("entropi", T_ent), ("MSE", float(T_mse))):
        print(f"{ad:8s} eşik T = {T:7.3f}  ölçek s = {T / 127:.5f}  SQNR = {sqnr_db(t, nic(T)):6.2f} dB  "
              f"kırpılan oran = {np.mean(t > T) * 100:.4f} %")


# ================================================================ ortak (torch/onnx gerektirenler)
def resnet50():
    import torch
    import torchvision
    rn = torchvision.models.resnet50()
    rn.load_state_dict(torch.load(RESNET_AG, map_location="cpu"))
    return rn.eval()


def goruntu_oku(yollar):
    from PIL import Image
    cikis = np.empty((len(yollar), 3, 224, 224), np.uint8)
    for i, p in enumerate(yollar):
        im = Image.open(p).convert("RGB")
        w, h = im.size
        k = 224 / min(w, h)
        im = im.resize((max(224, round(w * k)), max(224, round(h * k))), Image.BILINEAR)
        w, h = im.size
        l, u = (w - 224) // 2, (h - 224) // 2
        cikis[i] = np.asarray(im.crop((l, u, l + 224, u + 224))).transpose(2, 0, 1)
    return cikis


def veri_yukle():
    """(val_x uint8, val_y ImageNet indeksi, cal_x uint8) — ilk çağrıda önbelleğe yazar."""
    f = {k: GECICI / f"0015_{k}.npy" for k in ("val_x", "val_y", "cal_x")}
    if not all(p.exists() for p in f.values()):
        vy, vx = [], []
        for k, sinif in enumerate(IMAGENETTE):
            yol = sorted((VERI / "val" / sinif).glob("*.JPEG"))
            vx += yol
            vy += [IMAGENET_IDX[k]] * len(yol)
        ty = sorted(p for s in IMAGENETTE for p in (VERI / "train" / s).glob("*.JPEG"))
        rng = np.random.default_rng(0)
        cal = [ty[i] for i in rng.permutation(len(ty))[:256]]
        np.save(f["val_x"], goruntu_oku(vx))
        np.save(f["val_y"], np.array(vy))
        np.save(f["cal_x"], goruntu_oku(cal))
    return np.load(f["val_x"]), np.load(f["val_y"]), np.load(f["cal_x"])


ORT_ = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
SS_ = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


def normla(u8):
    return ((u8.astype(np.float32) / 255 - ORT_) / SS_).astype(np.float32)


def onnx_fp32():
    yol = g("r50_f32.onnx")
    if not Path(yol).exists():
        import torch
        b = torch.export.Dim("batch", min=1, max=64)
        p = sessiz(torch.onnx.export, resnet50(), (torch.randn(1, 3, 224, 224),), dynamo=True,
                   input_names=[GIRDI], output_names=[CIKTI_AD], dynamic_shapes={"x": {0: b}})
        p.save(yol, external_data=False)
    return yol


def onnx_fp16():
    yol = g("fp16.onnx")
    if not Path(yol).exists():
        import onnx
        from modelopt.onnx.autocast import convert_to_mixed_precision
        m = sessiz(convert_to_mixed_precision, onnx_fp32(), low_precision_type="fp16", keep_io_types=True)
        onnx.save(m, yol)
    return yol


def blok_dugumleri(yol):
    """{'stem': [conv adı], 'layer1.0': [...], ..., 'fc': [gemm adı]} — ağırlık adından."""
    import onnx
    m = onnx.load(yol)
    d = collections.defaultdict(list)
    for n in m.graph.node:
        if n.op_type == "Conv":
            w = n.input[1]
            b = re.match(r"(layer\d\.\d+)\.", w)
            d[b.group(1) if b else "stem"].append(n.name)
        elif n.op_type == "Gemm":
            d["fc"].append(n.name)
    return dict(d)


def blok_cikislari(yol):
    """Artık toplamdan sonraki Relu çıktıları (16 blok) + stem çıkışı (max_pool2d)."""
    import onnx
    m = onnx.load(yol)
    uretici = {o: n for n in m.graph.node for o in n.output}
    ad = [n.output[0] for n in m.graph.node
          if n.op_type == "Relu" and uretici.get(n.input[0]) is not None and uretici[n.input[0]].op_type == "Add"]
    return ["max_pool2d"] + ad


def nicemle(ad, mod, yontem, n_cal, haric=None):
    """ModelOpt ile Q/DQ ekler (açık nicemleme). Kalibrasyon CPU'da koşar."""
    yol = g(ad + ".onnx")
    if Path(yol).exists():
        return yol, 0.0
    import modelopt.onnx.quantization as q
    _, _, cal = veri_yukle()
    t = time.perf_counter()
    sessiz(q.quantize, onnx_fp32(), quantize_mode=mod, calibration_data={GIRDI: normla(cal[:n_cal])},
           calibration_method=yontem, calibration_eps=["cpu"], output_path=yol,
           nodes_to_exclude=haric, log_level="ERROR")
    return yol, time.perf_counter() - t


def fp8_448(kaynak="fp8_max"):
    """ModelOpt'un FP8 ölçeği amax/36'dır (INT8 ölçeği x 448/127). Ölçeği amax/448'e çeker: x 127^2/448^2."""
    yol = g("fp8_448.onnx")
    if not Path(yol).exists():
        import onnx
        from onnx import numpy_helper
        m = onnx.load(g(kaynak + ".onnx"))
        adlar = {n.input[1] for n in m.graph.node if n.op_type in ("QuantizeLinear", "DequantizeLinear")}
        for i, ini in enumerate(m.graph.initializer):
            if ini.name in adlar:
                a = numpy_helper.to_array(ini)
                m.graph.initializer[i].CopyFrom(numpy_helper.from_array(np.maximum(a * (127 ** 2 / 448 ** 2), 6e-8).astype(a.dtype), ini.name))
        onnx.save(m, yol)
    return yol


def qdq_say(yol):
    import onnx
    from onnx import numpy_helper
    m = onnx.load(yol)
    init = {i.name for i in m.graph.initializer}
    sayi = collections.Counter()
    for n in m.graph.node:
        if n.op_type == "QuantizeLinear":
            sayi["Q ağırlık" if n.input[0] in init else "Q etkinleştirme"] += 1
        elif n.op_type == "DequantizeLinear":
            sayi["DQ"] += 1
    return sayi


def etkinlestirme_olcekleri(yol):
    """{Q girdisi tensör adı: ölçek} — yalnız etkinleştirme Q düğümleri."""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(yol)
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    for n in m.graph.node:
        if n.op_type == "Constant":
            init[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
    return {n.input[0]: float(init[n.input[1]]) for n in m.graph.node
            if n.op_type == "QuantizeLinear" and n.input[0] not in init}


def uret():
    import onnx
    import onnxruntime as ort
    import tensorrt as trt
    import torch
    import logging
    import modelopt
    import polygraphy
    logging.disable(logging.WARNING)                                # ModelOpt günlüğü stdout'a yazar

    baslik(1, "Ortam ve TensorRT 11 API denetimi")
    print(f"TensorRT {trt.__version__}  ModelOpt {modelopt.__version__}  Polygraphy {polygraphy.__version__}  "
          f"onnx {onnx.__version__}  onnxruntime {ort.__version__}  torch {torch.__version__}")
    bf = {k: hasattr(trt.BuilderFlag, k) for k in ("FP16", "INT8", "FP8", "OBEY_PRECISION_CONSTRAINTS", "TF32")}
    print(f"BuilderFlag içinde var mı: {bf}")
    print(f"trt.IInt8Calibrator var mı: {hasattr(trt, 'IInt8Calibrator')}   "
          f"IInt8EntropyCalibrator2: {hasattr(trt, 'IInt8EntropyCalibrator2')}   "
          f"IBuilderConfig.int8_calibrator: {hasattr(trt.IBuilderConfig, 'int8_calibrator')}   "
          f"ILayer.precision: {hasattr(trt.ILayer, 'precision')}")
    print(f"NetworkDefinitionCreationFlag: {[k for k in dir(trt.NetworkDefinitionCreationFlag) if k.isupper()]}")

    baslik(2, "Veri: Imagenette val ve kalibrasyon kümesi")
    vx, vy, cx = veri_yukle()
    print(f"val {vx.shape} uint8 ({vx.nbytes / 2 ** 20:.0f} MiB)  sınıf başına {np.bincount(np.searchsorted(IMAGENET_IDX, vy)).tolist()}")
    print(f"kalibrasyon (train, tohum 0) {cx.shape}; ImageNet indeksleri {IMAGENET_IDX}")

    baslik(3, "ONNX üretimi: FP32 (dynamo) ve FP16 (ModelOpt AutoCast, FP32 girdi/çıktı)")
    y32, y16 = onnx_fp32(), onnx_fp16()
    for ad, yol in (("fp32", y32), ("fp16", y16)):
        m = onnx.load(yol)
        ops = collections.Counter(n.op_type for n in m.graph.node)
        print(f"{ad}: {len(m.graph.node)} düğüm {dict(ops)}  dosya {Path(yol).stat().st_size / 2 ** 20:.1f} MiB  "
              f"opset {m.opset_import[0].version}")

    baslik(4, "ModelOpt ile açık nicemleme (kalibrasyon CPU'da)")
    bd = blok_dugumleri(y32)
    print(f"blok -> evrişim sayısı: {len(bd)} anahtar; stem {bd['stem']}, fc {bd['fc']}")
    surel = {}
    for ad, mod, yon, n in (("int8_ent", "int8", "entropy", 256), ("int8_max", "int8", "max", 256),
                            ("fp8_max", "fp8", "max", 256), ("int8_ent_n16", "int8", "entropy", 16),
                            ("int8_koru", "int8", "entropy", 256)):
        haric = [f"^{n}$" for n in bd["stem"] + bd["fc"]] if ad == "int8_koru" else None
        yol, sn = nicemle(ad, mod, yon, n, haric)
        sn = sn or oku().get("nicemle_sure", {}).get(ad, 0.0)          # önbellekteki modelin ilk süresi
        c = qdq_say(yol)
        m = onnx.load(yol)
        ops = collections.Counter(x.op_type for x in m.graph.node)
        print(f"{ad:13s} mod={mod} yöntem={yon:7s} görüntü={n:3d}  nicemleme {sn:5.1f} sn  Q/DQ {dict(c)}  "
              f"Conv {ops['Conv']} Gemm {ops['Gemm']}  dosya {Path(yol).stat().st_size / 2 ** 20:.1f} MiB")
        surel[ad] = sn
    kaydet("nicemle_sure", surel)
    y448 = fp8_448()
    print(f"fp8_448       fp8_max ölçekleri x (127/448)^2 ile çarpıldı (ONNX yeniden yazıldı, kalibrasyon yok)  "
          f"dosya {Path(y448).stat().st_size / 2 ** 20:.1f} MiB")

    baslik(5, "Q/DQ yerleşimi: INT8 modelde ilk bottleneck bloğu (ağırlık Q/DQ hariç)")
    m = onnx.load(g("int8_ent.onnx"))
    init = {i.name for i in m.graph.initializer}
    ns = [n for n in m.graph.node if "weight_" not in n.name]
    for n in ns[:24]:
        print(f"{n.op_type:16s} {n.name:28s} girdi={n.input[0]:30s} -> {n.output[0]}")
    uretici = {o: n.op_type for n in m.graph.node for o in n.output}
    tuket = collections.Counter()
    for n in m.graph.node:
        for i in n.input:
            if uretici.get(i) == "DequantizeLinear":
                tuket[n.op_type] += 1
    print(f"DQ çıktısını tüketen işlemler (ağırlık DQ dahil): {dict(tuket)}")
    ek = collections.Counter(tuple(uretici.get(i, "?") for i in n.input) for n in m.graph.node if n.op_type == "Add")
    print(f"Add girdilerinin üreticileri: {dict(ek)}")
    gemm = [n for n in m.graph.node if n.op_type == "Gemm"][0]
    print(f"Gemm (fc) girdi üreticileri: {[uretici.get(i, 'ağırlık') for i in gemm.input]}")

    baslik(6, "Kalibrasyon ölçekleri: max = ölçülen tepe; entropi eşiği tepeden ne kadar küçük")
    tens = {}
    for ad in ("int8_max", "int8_ent", "int8_ent_n16", "fp8_max"):
        tens[ad] = etkinlestirme_olcekleri(g(ad + ".onnx"))
    adlar = [a for a in tens["int8_max"] if a != "girdi_cast_to_fp16"]
    m32 = onnx.load(y32)
    var = {o for n in m32.graph.node for o in n.output}
    adlar = [a for a in adlar if a in var]
    mm = onnx.load(y32)
    for a in adlar:
        mm.graph.output.append(onnx.helper.make_tensor_value_info(a, onnx.TensorProto.FLOAT, None))
    oturum = ort.InferenceSession(mm.SerializeToString(), providers=["CPUExecutionProvider"])
    amax = {a: 0.0 for a in adlar}
    cal = normla(cx)
    for i in range(0, 256, 32):
        for a, r in zip(["logit"] + adlar, oturum.run(None, {GIRDI: cal[i:i + 32]})):
            if a != "logit":
                amax[a] = max(amax[a], float(np.abs(r).max()))
    kaydet("amax", amax)
    print(f"karşılaştırılan etkinleştirme tensörü sayısı: {len(adlar)}  (ölçülen tepe: 256 kalibrasyon görüntüsü, FP32, CPU)")
    for ad, kat in (("int8_max", 127), ("int8_ent", 127), ("int8_ent_n16", 127), ("fp8_max", 448)):
        ortak = [a for a in adlar if a in tens[ad]]                 # FP8'de stem evrişimi nicemlenmez
        r = np.array([kat * tens[ad][a] / amax[a] for a in ortak])
        print(f"{ad:13s} T/tepe = kat*ölçek/amax:  medyan {np.median(r):.4f}  en küçük {r.min():.4f}  "
              f"en büyük {r.max():.4f}  T<0.9*tepe olan tensör: {int((r < 0.9).sum())}/{len(r)}")
    r = np.array([127 * tens["int8_ent"][a] / amax[a] for a in adlar])
    sira = np.argsort(r)[:3]
    print("entropi: en çok kırpılan 3 tensör: " + "; ".join(f"{adlar[i]} T/tepe={r[i]:.3f} (tepe {amax[adlar[i]]:.2f})" for i in sira))
    a16 = etkinlestirme_olcekleri(g("int8_ent_n16.onnx"))
    ae = tens["int8_ent"]
    print(f"entropi: 256 ve 16 görüntüyle ölçeği farklı çıkan tensör: {sum(ae[k] != a16[k] for k in ae)}/{len(ae)}")
    kaydet("oran_ent", r.tolist())
    kaydet("oran_max", [127 * tens["int8_max"][a] / amax[a] for a in adlar])
    print(f"\nGPU belleği kullanılmadı: {not torch.cuda.is_initialized()}")


# ================================================================ TensorRT ortak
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


ZAMANLAMA = GECICI / "0015_zamanlama.cache"


def derle_motor(onnx_yolu, plan_yolu):
    L = gunluk()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    if not pr.parse_from_file(str(onnx_yolu)):
        raise RuntimeError([pr.get_error(i).desc() for i in range(pr.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    p = b.create_optimization_profile()
    p.set_shape(GIRDI, (PROFIL[0], 3, 224, 224), (PROFIL[1], 3, 224, 224), (PROFIL[2], 3, 224, 224))
    cfg.add_optimization_profile(p)
    tc = cfg.create_timing_cache(ZAMANLAMA.read_bytes() if ZAMANLAMA.exists() else b"")
    cfg.set_timing_cache(tc, False)
    t = time.perf_counter()
    plan = b.build_serialized_network(net, cfg)
    sn = time.perf_counter() - t
    if plan is None:
        raise RuntimeError("derleme başarısız: " + " | ".join(m for s, m in L.kayit if s <= 1)[:300])
    ZAMANLAMA.write_bytes(bytes(tc.serialize()))
    Path(plan_yolu).write_bytes(bytes(plan))
    return sn, plan.nbytes, net.num_layers


def onnx_yolu(ad):
    return g("r50_f32.onnx") if ad == "fp32" else g(ad + ".onnx")


def derle(adlar=None, no=1):
    trt_yukle()
    baslik(no, "Derleme: her model güçlü tipli ağ olarak, aynı profil (1, 8, 32), 2 GiB çalışma alanı")
    sonuc = {}
    for ad in (adlar or MODELLER):
        if not Path(onnx_yolu(ad)).exists():
            print(f"{ad:13s} ONNX yok, atlandı")
            continue
        eski = oku().get("derle", {}).get(ad)
        if eski and Path(g(ad + ".plan")).exists():
            sn, boyut, kat = eski["sure"], eski["plan"], eski["katman"]       # plan önbellekte: ilk derleme değerleri
        else:
            sn, boyut, kat = derle_motor(onnx_yolu(ad), g(ad + ".plan"))
        sonuc[ad] = dict(sure=sn, plan=boyut, katman=kat)
        print(f"{ad:13s} ağ {kat:3d} katman  derleme {sn:6.1f} sn  plan {boyut / 2 ** 20:6.1f} MiB   ({ACIKLAMA[ad]})")
    d = oku().get("derle", {})
    d.update(sonuc)
    kaydet("derle", d)
    print("\n(plan zaten diskteyse derleme atlanır ve ilk derlemenin süresi yazılır)")


class Motor:
    def __init__(self, plan_yolu):
        import torch
        self.torch = torch
        self.L = gunluk()
        self.rt = trt.Runtime(self.L)
        bos0 = torch.cuda.mem_get_info()[0]
        self.eng = self.rt.deserialize_cuda_engine(Path(plan_yolu).read_bytes())
        self.ctx = self.eng.create_execution_context()
        self.bellek_mib = (bos0 - torch.cuda.mem_get_info()[0]) / 2 ** 20
        self.akis = torch.cuda.Stream()
        tip = {trt.float32: torch.float32, trt.float16: torch.float16}
        self.tip_girdi = tip[self.eng.get_tensor_dtype(GIRDI)]
        self.tip_cikti = tip[self.eng.get_tensor_dtype(CIKTI_AD)]

    def hazirla(self, batch):
        torch = self.torch
        assert self.ctx.set_input_shape(GIRDI, (batch, 3, 224, 224))
        self.x = torch.empty((batch, 3, 224, 224), device="cuda", dtype=self.tip_girdi)
        self.y = torch.empty(tuple(self.ctx.get_tensor_shape(CIKTI_AD)), device="cuda", dtype=self.tip_cikti)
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

    def gpu_suresi(self, tekrar=40, isinma=20, tur=5):
        """Paylaşılan GPU'da gürültüye karşı: 5 turun medyanlarının en küçüğü."""
        return min(self._tur(tekrar, isinma) for _ in range(tur))

    def _tur(self, tekrar, isinma):
        torch = self.torch
        sure = []
        for i in range(isinma + tekrar):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(self.akis)
            self.kos()
            e1.record(self.akis)
            self.akis.synchronize()
            if i >= isinma:
                sure.append(e0.elapsed_time(e1))
        return statistics.median(sure)


def torch_fp32_logit(vx):
    import torch
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    m = resnet50().cuda()
    ort_, ss_ = torch.tensor(ORT_).cuda(), torch.tensor(SS_).cuda()
    cikis = []
    with torch.no_grad():
        for i in range(0, len(vx), 64):
            x = torch.from_numpy(vx[i:i + 64]).cuda().float() / 255
            cikis.append(m((x - ort_) / ss_).cpu())
    return torch.cat(cikis).numpy()


def olc():
    import torch
    trt_yukle()
    vx, vy, _ = veri_yukle()
    ort_, ss_ = torch.tensor(ORT_).cuda(), torch.tensor(SS_).cuda()
    baslik(1, "FP32 başvuru (PyTorch, TF32 kapalı) ve etiket tabanı")
    ref = torch_fp32_logit(vx)
    np.save(g("ref_logit.npy"), ref)
    ref_arg = ref.argmax(1)
    eslem = np.array(IMAGENET_IDX)
    def ilk1(lg):
        return float((lg.argmax(1) == vy).mean() * 100)
    def ilk1_10(lg):
        return float((eslem[lg[:, eslem].argmax(1)] == vy).mean() * 100)
    print(f"görüntü {len(vx)}   PyTorch FP32 top-1 (1000 sınıf) {ilk1(ref):.2f} %   top-1 (10 sınıf) {ilk1_10(ref):.2f} %")
    se = math.sqrt(ilk1(ref) / 100 * (1 - ilk1(ref) / 100) / len(vx)) * 100
    print(f"iki terimli standart hata ~ {se:.2f} yüzde puan (n = {len(vx)})")

    baslik(2, "Motorlar: doğruluk, FP32 ile uyum, gecikme, verim, bellek")
    print(f"{'model':13s} {'top1/1000':>9s} {'top1/10':>8s} {'uyum%':>7s} {'FP32+/-':>9s} {'SQNR dB':>8s} "
          f"{'plan MiB':>8s} {'bağlam MiB':>10s} {'b1 ms':>7s} {'b8 ms':>7s} {'b32 ms':>7s} {'img/s b32':>9s}")
    tablo, motorlar = {}, {}
    for ad in MODELLER:
        if not Path(g(ad + ".plan")).exists():
            continue
        mo = Motor(g(ad + ".plan"))
        mo.hazirla(32)
        lg = []
        for i in range(0, len(vx), 32):
            xb = torch.from_numpy(vx[i:i + 32]).cuda().float() / 255
            xb = (xb - ort_) / ss_
            if len(xb) < 32:
                mo.hazirla(len(xb))
            lg.append(mo.cikarim(xb.to(mo.tip_girdi)).cpu())
        lg = torch.cat(lg).numpy()
        dogru_ref = ref_arg == vy
        dogru_m = lg.argmax(1) == vy
        kaybet = int((dogru_ref & ~dogru_m).sum())
        kazan = int((~dogru_ref & dogru_m).sum())
        tablo[ad] = dict(top1=ilk1(lg), top1_10=ilk1_10(lg), uyum=float((lg.argmax(1) == ref_arg).mean() * 100),
                         sqnr=sqnr_db(ref, lg), kaybet=kaybet, kazan=kazan, plan=Path(g(ad + ".plan")).stat().st_size / 2 ** 20,
                         baglam=mo.bellek_mib, etk_bellek=mo.eng.device_memory_size_v2 / 2 ** 20)
        ins = mo.eng.create_engine_inspector()
        ad_l = json.loads(ins.get_engine_information(trt.LayerInformationFormat.JSON))["Layers"]
        ad_l = [x if isinstance(x, str) else x.get("Name", "") for x in ad_l]
        tablo[ad]["motor_katman"] = len(ad_l)
        tablo[ad]["yeniden_bicim"] = sum("reformat" in x.lower() or "cast" in x.lower() for x in ad_l)
        motorlar[ad] = mo
    # Gecikme: paylaşılan GPU'da gürültü var. Modeller turlara serpiştirilir; model başına 7 turun en küçük medyanı.
    ms = {ad: {b: float("inf") for b in PROFIL} for ad in motorlar}
    for tur in range(7):
        for b in PROFIL:
            for ad, mo in motorlar.items():
                mo.hazirla(b)
                mo.x.normal_()
                ms[ad][b] = min(ms[ad][b], mo._tur(30, 15))
    for ad, t in tablo.items():
        t.update(b1=ms[ad][1], b8=ms[ad][8], b32=ms[ad][32], verim=32 / ms[ad][32] * 1e3)
        print(f"{ad:13s} {t['top1']:9.2f} {t['top1_10']:8.2f} {t['uyum']:7.2f} {'-' + str(t['kaybet']) + '/+' + str(t['kazan']):>9s} "
              f"{t['sqnr']:8.2f} {t['plan']:8.1f} {t['baglam']:10.0f} {t['b1']:7.3f} {t['b8']:7.3f} {t['b32']:7.3f} {t['verim']:9.0f}")
    kaydet("olc", tablo)
    baslik(3, "Motor katmanları (engine inspector): toplam ve yeniden biçimleme/Cast katmanı")
    for ad, v in tablo.items():
        print(f"{ad:13s} motor katmanı {v['motor_katman']:3d}   adında reformat ya da cast geçen {v['yeniden_bicim']:3d}   "
              f"etkinleştirme belleği (max profil) {v['etk_bellek']:6.1f} MiB")
    print("\n'FP32+/-': PyTorch FP32'nin doğru, motorun yanlış bildiği (-) ve tersi (+) görüntü sayısı.")
    print("'bağlam MiB': plan yüklenip yürütme bağlamı açılınca GPU boş belleğinin düşüşü (etkinleştirme dahil).")
    print(f"tepe GPU belleği (torch ayırıcısı): {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB")


# ================================================================ Polygraphy: katman katman
PG_VERI = GECICI / "0015_pg_veri.py"


def pg_calistir(model, cikislar, kayit, trt_mi):
    """polygraphy run: trt_mi ise TensorRT, değilse ONNX Runtime (CPU). Çıktılar JSON'a yazılır."""
    sh = f"{GIRDI}:[8,3,224,224]"
    kom = [sys.executable, "-X", "utf8", "-c", "import sys; from polygraphy.tools import main; main()", "run", str(model),
           "--data-loader-script", str(PG_VERI), "--save-outputs", str(kayit)]
    if trt_mi:
        kom += ["--trt", "--trt-outputs", *cikislar, "--trt-min-shapes", f"{GIRDI}:[1,3,224,224]",
                "--trt-opt-shapes", sh, "--trt-max-shapes", f"{GIRDI}:[32,3,224,224]",
                "--save-timing-cache", str(GECICI / "0015_pg.cache")]
        if (GECICI / "0015_pg.cache").exists():
            kom += ["--load-timing-cache", str(GECICI / "0015_pg.cache")]
    else:
        kom += ["--onnxrt", "--onnx-outputs", *cikislar]
    t = time.perf_counter()
    env = dict(os.environ, PYTHONPATH=str(GECICI / "0015_paketler"))
    r = subprocess.run(kom, capture_output=True, text=True, encoding="utf-8", env=env)
    return r.returncode, time.perf_counter() - t, (r.stdout + r.stderr)


def katman():
    def _rr():
        from polygraphy.comparator import RunResults
        return RunResults
    RunResults = sessiz(_rr)
    vx, vy, _ = veri_yukle()
    rng = np.random.default_rng(1)
    idx = np.sort(rng.choice(len(vx), 8, replace=False))
    np.save(GECICI / "0015_pg_girdi.npy", normla(vx[idx]))
    PG_VERI.write_text("import numpy as np\n\n\ndef load_data():\n    yield {'%s': np.load(r'%s')}\n"
                       % (GIRDI, GECICI / "0015_pg_girdi.npy"), encoding="utf-8")
    cik = blok_cikislari(onnx_fp32())
    baslik(1, "Polygraphy ile FP32 başvuru: ONNX Runtime, 17 blok çıkışı işaretli, 8 gerçek görüntü")
    rc, sn, log = pg_calistir(onnx_fp32(), cik, g("pg_ref.json"), False)
    print(f"çıkış kodu {rc}  süre {sn:.1f} sn  işaretlenen tensör {len(cik)}: {cik[:4]} ... {cik[-1]}")
    assert rc == 0, log[-600:]
    ref = sessiz(RunResults.load, g("pg_ref.json"))[0][1][0]
    baslik(2, "TensorRT motorları: aynı tensörler motor çıktısı olarak işaretli; blok başına SQNR (dB)")
    sonuc = {}
    for ad in ("fp16", "int8_ent", "int8_max", "fp8_max"):
        rc, sn, log = pg_calistir(onnx_yolu(ad), cik, g(f"pg_{ad}.json"), True)
        Path(g(f"pg_{ad}.log")).write_text(log, encoding="utf-8")
        if rc != 0 or not Path(g(f"pg_{ad}.json")).exists():
            print(f"{ad}: HATA kod {rc}: {log[-700:]}")
            continue
        r = sessiz(RunResults.load, g(f"pg_{ad}.json"))[0][1][0]
        s = [sqnr_db(ref[c], np.asarray(r[c], np.float32)) for c in cik]
        sonuc[ad] = s
        print(f"{ad:10s} derleme+koşu {sn:5.1f} sn  SQNR: " + " ".join(f"{v:5.1f}" for v in s))
    kaydet("katman", dict(cikislar=cik, sqnr=sonuc))
    baslik(3, "Hata kaynağı: bloktan bloğa SQNR düşüşü (INT8 entropi); en büyük iki düşüş")
    s = sonuc["int8_ent"]
    dus = [(s[i - 1] - s[i], cik[i], i) for i in range(1, len(s))]
    for d, c, i in sorted(dus, reverse=True)[:5]:
        print(f"blok çıkışı {c:9s} (sıra {i:2d}): SQNR {s[i - 1]:.2f} -> {s[i]:.2f} dB  düşüş {d:.2f} dB")
    kaydet("dusus", [(float(d), c, int(i)) for d, c, i in dus])


# ================================================================ karma: hassas blokları FP16'da bırak
def blok_adi_sirasi():
    """blok çıkışı sırası (1..16) -> 'layerX.Y' adı."""
    ad = []
    for k, n in zip((3, 4, 6, 3), (1, 2, 3, 4)):
        ad += [f"layer{n}.{j}" for j in range(k)]
    return ad


def karma():
    import torch
    trt_yukle()
    d = oku()
    dus = sorted(d["dusus"], reverse=True)
    secilen = [blok_adi_sirasi()[i - 1] for _, _, i in dus[:2]]
    baslik(1, "Hassas blokları seç: SQNR düşüşü en büyük iki bloğun evrişimleri FP16'da kalsın")
    print(f"seçilen bloklar: {secilen}")
    bd = blok_dugumleri(onnx_fp32())
    haric = [f"^{n}$" for b in secilen for n in bd[b]]
    print(f"FP16'da bırakılan evrişim düğümü sayısı: {len(haric)} / 53")
    yol, sn = nicemle("int8_hassas", "int8", "entropy", 256, haric)
    print(f"nicemleme {sn:.1f} sn  Q/DQ {dict(qdq_say(yol))}")
    derle(["int8_hassas"], no=2)
    kaydet("hassas_bloklar", secilen)
    baslik(3, "Hassas model: blok çıkışlarında SQNR (dB), FP32'ye göre (aynı 8 görüntü)")
    from polygraphy.comparator import RunResults
    cik = blok_cikislari(onnx_fp32())
    rc, sn, log = pg_calistir(onnx_yolu("int8_hassas"), cik, g("pg_int8_hassas.json"), True)
    assert rc == 0, log[-600:]
    ref = sessiz(RunResults.load, g("pg_ref.json"))[0][1][0]
    r = sessiz(RunResults.load, g("pg_int8_hassas.json"))[0][1][0]
    s = [sqnr_db(ref[c], np.asarray(r[c], np.float32)) for c in cik]
    print(f"int8_hassas derleme+koşu {sn:5.1f} sn  SQNR: " + " ".join(f"{v:5.1f}" for v in s))
    k = d["katman"]
    print(f"int8_ent    (karşılaştırma)           SQNR: " + " ".join(f"{v:5.1f}" for v in k["sqnr"]["int8_ent"]))
    k["sqnr"]["int8_hassas"] = s
    kaydet("katman", k)


# ================================================================ şekiller
def sekil():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = oku()
    kat = d["katman"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for ad, s in kat["sqnr"].items():
        ax.plot(range(len(s)), s, marker="o", ms=3, label=ACIKLAMA[ad])
    ax.set_xlabel("blok çıkışı (0: stem, 1-16: artık bloklar)")
    ax.set_ylabel("SQNR (dB), FP32'ye göre")
    ax.grid(alpha=.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(CIKTI / "0015_blok_sqnr.png", dpi=130)
    plt.close(fig)
    t = d["olc"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for ad, v in t.items():
        ax.scatter(v["b32"], v["top1"], s=40)
        ax.annotate(ad, (v["b32"], v["top1"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("GPU süresi, batch 32 (ms)")
    ax.set_ylabel("top-1, Imagenette val, 1000 sınıf (%)")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0015_dogruluk_gecikme.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.hist([d["oran_max"], d["oran_ent"]], bins=np.linspace(0, 1.05, 22), label=["max", "entropi"])
    ax.set_xlabel("T / ölçülen tepe (INT8, tensör başına)")
    ax.set_ylabel("tensör sayısı")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0015_esik_orani.png", dpi=130)
    plt.close(fig)
    print("şekiller yazıldı")


def calistir(ad, f):
    global ONEK
    ONEK = {"elle": "E", "uret": "U", "derle": "D", "olc": "O", "katman": "K", "karma": "M"}.get(ad, "")
    f()


if __name__ == "__main__":
    ISLER = {"elle": [elle], "uret": [uret], "derle": [derle], "olc": [olc], "katman": [katman], "karma": [karma],
             "sekil": [sekil], "gpu1": [derle, olc], "gpu2": [katman, karma]}
    for f in ISLER[ARG.asama]:
        calistir(f.__name__, f)
