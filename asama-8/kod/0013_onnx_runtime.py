"""Ders 0013 — ONNX Runtime ve yürütme sağlayıcıları.

Aşamalar (--asama):
  cpu : 1. elle örnek: grafik eniyileme düzeyleri (küçük model)
        2. elle örnek: nicemleme parametreleri (s, z) ve QuantizeLinear
        3. ResNet-50: eniyileme düzeyleri, eniyilenmiş modeli diske yazma
        4. iş parçacığı ayarları (intra_op, inter_op, execution_mode)
        5. quantize_dynamic / quantize_static (QDQ ve QOperator), kalibrasyon okuyucusu, CIFAR-10 doğruluğu
  gpu : 6. sağlayıcılar ve düğüm ataması (profil günlüğünden)
        7. desteklenmeyen düğümün CPU'ya düşmesi, operatör desteği ölçümü
        8. IOBinding'li ve IOBinding'siz gecikme
        9. CPU / CUDA / TensorRT karşılaştırması ve TensorRT motor önbelleği; şekiller

Veri: CIFAR-10 (asama-5/veri/cifar-10-batches-py); ResNet-18 ağırlığı Ders 0007'den
(.denetim/0007_resnet18_cifar10.pt); ResNet-50 ImageNet ağırlığı torch önbelleğinden. Tohum sabit.
Geçici dosyalar asama-8/.denetim/0013_*.

Çalıştırma (cwd = asama-8):
  .venv-gpu/Scripts/python.exe -X utf8 kod/0013_onnx_runtime.py --asama cpu  > kod/cikti/0013_cikti.txt
  python ../araclar/gpu_calistir.py .venv-gpu/Scripts/python.exe -X utf8 kod/0013_onnx_runtime.py --asama gpu >> kod/cikti/0013_cikti.txt
"""
import argparse
import collections
import contextlib
import io
import json
import os
import pickle
import shutil
import statistics
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision

import onnx
import onnxruntime as ort
from onnx import TensorProto, checker, helper, numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quant_pre_process, quantize_dynamic, quantize_static)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--asama", choices=["cpu", "nic", "gpu", "gpu2", "ek", "sekil"], required=True)
ARG = ap.parse_args()
torch.manual_seed(0)
np.random.seed(0)

KOD = Path(__file__).resolve().parent
KOK = KOD.parent                                   # asama-8
CIKTI = KOD / "cikti"
GECICI = KOK / ".denetim"
GECICI.mkdir(exist_ok=True)
CIKTI.mkdir(exist_ok=True)
CIFAR = KOK.parent / "asama-5" / "veri" / "cifar-10-batches-py"
RESNET_AG = Path.home() / ".cache/torch/hub/checkpoints/resnet50-0676ba61.pth"
R18_AG = GECICI / "0007_resnet18_cifar10.pt"
SONUC = GECICI / "0013_sonuc.json"
CPU = ["CPUExecutionProvider"]
F32, I64 = TensorProto.FLOAT, TensorProto.INT64


def g(ad):
    return str(GECICI / f"0013_{ad}")


def kaydet_sonuc(anahtar, deger):
    d = json.loads(SONUC.read_text()) if SONUC.exists() else {}
    d[anahtar] = deger
    SONUC.write_text(json.dumps(d))


def oku_sonuc():
    return json.loads(SONUC.read_text())


def sessiz(f, *a, **k):
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon), contextlib.redirect_stderr(tampon):
        return f(*a, **k)


def medyan_ms(f, tekrar=20, isinma=3):
    for _ in range(isinma):
        f()
    t = []
    for _ in range(tekrar):
        b = time.perf_counter()
        f()
        t.append((time.perf_counter() - b) * 1000)
    return statistics.median(t)


def op_say(model):
    return collections.Counter(n.op_type for n in model.graph.node)


def oturum_ac(yol, duzey=None, saglayici=CPU, **secenek):
    so = ort.SessionOptions()
    if duzey is not None:
        so.graph_optimization_level = duzey
    for k, v in secenek.items():
        setattr(so, k, v)
    return ort.InferenceSession(str(yol), so, providers=saglayici)


def resnet50_aktar():
    """ResNet-50 (ImageNet ağırlığı) -> dinamik batch'li ONNX (Ders 0012 yolu)."""
    yol = g("resnet50.onnx")
    rn = torchvision.models.resnet50()
    rn.load_state_dict(torch.load(RESNET_AG, map_location="cpu"))
    rn.eval()
    batch = torch.export.Dim("batch", min=1, max=64)
    p = sessiz(torch.onnx.export, rn, (torch.randn(1, 3, 224, 224),), dynamo=True, input_names=["girdi"],
               output_names=["logit"], dynamic_shapes={"x": {0: batch}})
    p.save(yol, external_data=False)
    return yol


def stderr_yakala(f):
    """C düzeyindeki stderr (fd 2) çıktısını yakala: ORT'nin EP hata iletileri oraya yazılır."""
    import sys
    import tempfile
    sys.stderr.flush()
    kayit = os.dup(2)
    with tempfile.TemporaryFile() as tmp:
        os.dup2(tmp.fileno(), 2)
        try:
            sonuc = f()
        finally:
            os.dup2(kayit, 2)
            os.close(kayit)
        tmp.seek(0)
        metin = tmp.read().decode("utf-8", "replace")
    return sonuc, metin


def profilden_atama(yol, saglayici, feeds, secenek=None):
    """Profil günlüğünden her düğümün hangi sağlayıcıda koştuğunu oku: {sağlayıcı: sayı}, {(op, sağlayıcı): sayı}."""
    so = ort.SessionOptions()
    so.enable_profiling = True
    so.profile_file_prefix = g("profil")
    s = ort.InferenceSession(str(yol), so, providers=saglayici, provider_options=secenek)
    s.run(None, feeds)
    s.run(None, feeds)
    f = s.end_profiling()
    olay = json.load(open(f))
    os.remove(f)
    dugum = [e for e in olay if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
    # iki koşu: ikinci koşu = son yarı
    dugum = dugum[len(dugum) // 2:]
    sag = collections.Counter(e["args"].get("provider") for e in dugum)
    opsag = collections.Counter((e["args"].get("op_name"), e["args"].get("provider")) for e in dugum)
    return s, sag, opsag


def ciz():
    """Kayıtlı sonuçlardan (0013_sonuc.json) üç şekli çiz."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9})
    d = oku_sonuc()
    sonuc9, tablo8 = d["saglayici"], d["iobinding"]
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for a, ad in zip(ax, ("1", "32")):
        adlar = ["CPU\n(numpy)", "CUDA\nrun(numpy)", "CUDA\nIOBinding", "TensorRT API\n(FP32, GPU'da)"]
        v = [sonuc9[f"cpu_{ad}"], sonuc9[f"cuda_{ad}"], tablo8[ad]["iob"], sonuc9[f"trt_{ad}"]]
        a.bar(range(4), v, color=["#888", "#4c78a8", "#f28e2b", "#59a14f"])
        for i_, y in enumerate(v):
            a.text(i_, y, f"{y:.1f}", ha="center", va="bottom")
        a.set_xticks(range(4))
        a.set_xticklabels(adlar, fontsize=7)
        a.set_yscale("log")
        a.set_title(f"ResNet-50, batch {ad}")
        a.set_ylabel("gecikme (ms, medyan)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0013_saglayici_gecikme.png", dpi=130)
    fig, a = plt.subplots(figsize=(5.2, 3.2))
    ks = list(tablo8)
    w = 0.38
    a.bar([i - w / 2 for i in range(len(ks))], [tablo8[k]["run"] for k in ks], w, label="run(numpy)", color="#4c78a8")
    a.bar([i + w / 2 for i in range(len(ks))], [tablo8[k]["iob"] for k in ks], w, label="IOBinding (GPU)", color="#f28e2b")
    a.set_xticks(range(len(ks)))
    a.set_xticklabels([f"batch {k}" for k in ks])
    a.set_ylabel("gecikme (ms, medyan)")
    a.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0013_iobinding.png", dpi=130)
    nic = d["nicemleme"]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    adlar = list(nic)
    ax[0].bar(range(len(adlar)), [nic[k]["dogruluk"] for k in adlar], color="#4c78a8")
    ax[0].set_ylim(min(nic[k]["dogruluk"] for k in adlar) - 0.5, max(nic[k]["dogruluk"] for k in adlar) + 0.5)
    ax[0].set_title("CIFAR-10 doğruluğu (%); dinamik: ilk 1000 örnek", fontsize=8)
    ax[1].bar(range(len(adlar)), [nic[k]["b64"] for k in adlar], color="#e15759")
    ax[1].set_yscale("log")
    ax[1].set_title("CPU gecikme, batch 64 (ms, log)", fontsize=8)
    for a in ax:
        a.set_xticks(range(len(adlar)))
        a.set_xticklabels(adlar, rotation=60, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(CIKTI / "0013_nicemleme.png", dpi=130)


# ================================================================ CPU AŞAMASI
if ARG.asama in ("cpu", "nic"):
    if ARG.asama == "cpu":
        print("=== 1. Elle örnek: grafik eniyileme düzeyleri (küçük model) ===")
        W = np.array([[1, 0, 2], [0, 1, 1], [1, 1, 0], [0, 2, 1]], dtype=np.float32)      # (4, 3)
        b = np.array([0.5, -1, 0], dtype=np.float32)
        c1, c2 = np.float32(2), np.float32(3)
        x = np.array([[1, 2, 3, 4], [-1, 0, 1, -2]], dtype=np.float32)
        # elle: h = relu(x@W + b) * (c1*c2)
        h_on = x @ W + b
        y_el = np.maximum(h_on, 0) * (c1 * c2)
        print("elle: x@W+b =", h_on.tolist(), " relu*(2*3) =", y_el.tolist())
        dug = [
            helper.make_node("Identity", ["x"], ["xi"], name="kimlik"),
            helper.make_node("MatMul", ["xi", "W"], ["m"], name="matmul"),
            helper.make_node("Add", ["m", "b"], ["a"], name="ekle"),
            helper.make_node("Relu", ["a"], ["r"], name="relu"),
            helper.make_node("Mul", ["c1", "c2"], ["c"], name="sabit_carp"),
            helper.make_node("Mul", ["r", "c"], ["y"], name="olcekle"),
        ]
        gr = helper.make_graph(dug, "kucuk", [helper.make_tensor_value_info("x", F32, ["N", 4])],
                               [helper.make_tensor_value_info("y", F32, ["N", 3])],
                               initializer=[numpy_helper.from_array(W, "W"), numpy_helper.from_array(b, "b"),
                                            numpy_helper.from_array(np.array(c1), "c1"),
                                            numpy_helper.from_array(np.array(c2), "c2")])
        kucuk = helper.make_model(gr, opset_imports=[helper.make_opsetid("", 17)])
        kucuk.ir_version = 9
        checker.check_model(kucuk)
        onnx.save(kucuk, g("kucuk.onnx"))
        print(f"orijinal: {len(kucuk.graph.node)} düğüm {[n.op_type for n in kucuk.graph.node]}")
        DUZEY = [("ORT_DISABLE_ALL", ort.GraphOptimizationLevel.ORT_DISABLE_ALL),
                 ("ORT_ENABLE_BASIC", ort.GraphOptimizationLevel.ORT_ENABLE_BASIC),
                 ("ORT_ENABLE_EXTENDED", ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED),
                 ("ORT_ENABLE_LAYOUT", ort.GraphOptimizationLevel.ORT_ENABLE_LAYOUT),
                 ("ORT_ENABLE_ALL", ort.GraphOptimizationLevel.ORT_ENABLE_ALL)]
        for ad, d in DUZEY:
            yol = g(f"kucuk_{ad}.onnx")
            s = oturum_ac(g("kucuk.onnx"), d, optimized_model_filepath=yol)
            m = onnx.load(yol)
            ym = s.run(None, {"x": x})[0]
            print(f"{ad:20s}: {len(m.graph.node)} düğüm {[n.op_type for n in m.graph.node]}  initializer={len(m.graph.initializer)}"
                  f"  elle hesapla eşit={np.array_equal(ym, y_el)}")

        print("\n=== 2. Elle örnek: nicemleme parametreleri ===")
        lo, hi = -1.0, 3.0
        s_u8 = (hi - lo) / 255
        z_u8 = int(round(0 - lo / s_u8))
        s_s8 = max(abs(lo), abs(hi)) / 127
        print(f"aralık [{lo}, {hi}]: uint8 asimetrik s=(hi-lo)/255={s_u8:.6f} z=round(-lo/s)={z_u8}")
        print(f"                    int8 simetrik  s=max|x|/127={s_s8:.6f} z=0")
        xs = np.array([-1.0, 0.0, 0.5, 2.9, 3.0], dtype=np.float32)
        q_u8 = np.clip(np.round(xs / s_u8) + z_u8, 0, 255)
        xh_u8 = s_u8 * (q_u8 - z_u8)
        y4 = lambda v: [float(f"{u:.4f}") for u in v]
        print("x      =", y4(xs))
        print("q(u8)  =", q_u8.astype(int).tolist(), " x^ =", y4(xh_u8),
              " max|x-x^| =", f"{np.abs(xs - xh_u8).max():.6f}", f"(s/2={s_u8 / 2:.6f})")
        q_s8 = np.clip(np.round(xs / s_s8), -128, 127)
        xh_s8 = s_s8 * q_s8
        print("q(s8)  =", q_s8.astype(int).tolist(), " x^ =", y4(xh_s8),
              " max|x-x^| =", f"{np.abs(xs - xh_s8).max():.6f}", f"(s/2={s_s8 / 2:.6f})")
        # ONNX Runtime'ın QuantizeLinear/DequantizeLinear'ı ile doğrula
        ql = helper.make_graph(
            [helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"]), helper.make_node("DequantizeLinear", ["q", "s", "z"], ["xh"])],
            "qdq", [helper.make_tensor_value_info("x", F32, [5])],
            [helper.make_tensor_value_info("q", TensorProto.UINT8, [5]), helper.make_tensor_value_info("xh", F32, [5])],
            initializer=[numpy_helper.from_array(np.float32(s_u8), "s"), numpy_helper.from_array(np.uint8(z_u8), "z")])
        qm = helper.make_model(ql, opset_imports=[helper.make_opsetid("", 19)])
        qm.ir_version = 9
        checker.check_model(qm)
        onnx.save(qm, g("ql.onnx"))
        qo, xo = oturum_ac(g("ql.onnx")).run(None, {"x": xs})
        print("ORT q(u8) =", qo.astype(int).tolist(), " x^ =", y4(xo),
              " elle ile eşit:", bool(np.array_equal(qo, q_u8.astype(np.uint8)) and np.allclose(xo, xh_u8, atol=1e-6)))
        # yuvarlama: ONNX en yakın çifte yuvarlar
        yar = np.array([0.5, 1.5, 2.5, 3.5, -0.5], dtype=np.float32)          # s=1, z=0: x/s tam yarım
        ql2 = helper.make_graph([helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"])], "q2",
                                [helper.make_tensor_value_info("x", F32, [5])],
                                [helper.make_tensor_value_info("q", TensorProto.INT8, [5])],
                                initializer=[numpy_helper.from_array(np.float32(1.0), "s"),
                                             numpy_helper.from_array(np.int8(0), "z")])
        q2 = helper.make_model(ql2, opset_imports=[helper.make_opsetid("", 19)])
        q2.ir_version = 9
        onnx.save(q2, g("ql2.onnx"))
        print("yuvarlama x/s =", yar.tolist(), "-> ORT q =", oturum_ac(g("ql2.onnx")).run(None, {"x": yar})[0].tolist(),
              "| floor(x+0,5) =", np.floor(yar + 0.5).astype(int).tolist(), "| np.round =", np.round(yar).astype(int).tolist())

        print("\n=== 3. ResNet-50: eniyileme düzeyleri ===")
        yol50 = resnet50_aktar()
        rn_x1 = np.random.default_rng(0).standard_normal((1, 3, 224, 224)).astype(np.float32)
        ref = oturum_ac(yol50, ort.GraphOptimizationLevel.ORT_DISABLE_ALL, intra_op_num_threads=4).run(None, {"girdi": rn_x1})[0]
        print(f"model: {os.path.getsize(yol50) / 2**20:.1f} MiB, ONNX Runtime {ort.__version__}")
        tablo3 = {}
        for ad, d in DUZEY:
            yol = g(f"resnet50_{ad}.onnx")
            olus = []
            for _ in range(3):
                b0 = time.perf_counter()
                s = oturum_ac(yol50, d, intra_op_num_threads=4, optimized_model_filepath=yol)
                olus.append(time.perf_counter() - b0)
            m = onnx.load(yol)
            ops = op_say(m)
            s = oturum_ac(yol50, d, intra_op_num_threads=4)
            gec = medyan_ms(lambda: s.run(None, {"girdi": rn_x1}), tekrar=15)
            fark = float(np.abs(s.run(None, {"girdi": rn_x1})[0] - ref).max())
            tablo3[ad] = {"dugum": len(m.graph.node), "gecikme": gec, "olusturma": statistics.median(olus)}
            ilk = ", ".join(f"{k}={v}" for k, v in ops.most_common(5))
            print(f"{ad:20s}: düğüm={len(m.graph.node):3d}  oturum kurma={statistics.median(olus):.2f} sn  "
                  f"batch=1 medyan={gec:6.1f} ms  max|fark|={fark:.1e}  dosya={os.path.getsize(yol) / 2**20:.1f} MiB  [{ilk}]")
        kaydet_sonuc("duzey", tablo3)
        # eniyilenmiş dosyayı eniyilemesiz yükle: iş bir kez yapılır
        yol_ent = g("resnet50_ORT_ENABLE_EXTENDED.onnx")
        b0 = time.perf_counter()
        s_on = oturum_ac(yol_ent, ort.GraphOptimizationLevel.ORT_DISABLE_ALL, intra_op_num_threads=4)
        t_on = time.perf_counter() - b0
        b0 = time.perf_counter()
        s_ham = oturum_ac(yol50, ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED, intra_op_num_threads=4)
        t_ham = time.perf_counter() - b0
        print(f"EXTENDED çıktısı DISABLE_ALL ile yüklenince: kurma {t_on:.2f} sn (ham model EXTENDED ile {t_ham:.2f} sn); "
              f"çıktı eşit={bool(np.allclose(s_on.run(None, {'girdi': rn_x1})[0], ref, atol=1e-4))}")

        print("\n=== 4. İş parçacığı ayarları (ResNet-50, CPU, batch 4) ===")
        rn_x4 = np.random.default_rng(1).standard_normal((4, 3, 224, 224)).astype(np.float32)
        print(f"mantıksal çekirdek sayısı: {os.cpu_count()}")
        tablo4 = {}
        for intra in (1, 2, 4, 8):
            s = oturum_ac(yol50, intra_op_num_threads=intra, inter_op_num_threads=1,
                          execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL)
            t = medyan_ms(lambda: s.run(None, {"girdi": rn_x4}), tekrar=7, isinma=2)
            tablo4[f"intra{intra}"] = t
            print(f"intra_op={intra} inter_op=1 SEQUENTIAL: medyan {t:7.1f} ms  (örnek başına {t / 4:6.1f} ms)")
        for inter in (2, 4):
            s = oturum_ac(yol50, intra_op_num_threads=4, inter_op_num_threads=inter,
                          execution_mode=ort.ExecutionMode.ORT_PARALLEL)
            t = medyan_ms(lambda: s.run(None, {"girdi": rn_x4}), tekrar=7, isinma=2)
            tablo4[f"par{inter}"] = t
            print(f"intra_op=4 inter_op={inter} PARALLEL  : medyan {t:7.1f} ms  (örnek başına {t / 4:6.1f} ms)")
        kaydet_sonuc("is_parcacigi", tablo4)
    if ARG.asama == "nic":
        print("\n=== 5. ONNX Runtime ile nicemleme: ResNet-18, CIFAR-10 ===")

        def cifar_yukle(dosyalar):
            X, Y = [], []
            for d in dosyalar:
                with open(CIFAR / d, "rb") as f:
                    s = pickle.load(f, encoding="bytes")
                X.append(s[b"data"].reshape(-1, 3, 32, 32))
                Y += s[b"labels"]
            return np.concatenate(X), np.array(Y)

        Xtr, Ytr = cifar_yukle([f"data_batch_{i}" for i in range(1, 6)])
        Xte, Yte = cifar_yukle(["test_batch"])
        ORT_ORT = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32).reshape(1, 3, 1, 1)
        ORT_SS = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32).reshape(1, 3, 1, 1)

        def norm(x8):
            return ((x8.astype(np.float32) / 255 - ORT_ORT) / ORT_SS).astype(np.float32)

        r18 = torchvision.models.resnet18(num_classes=10)
        r18.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        r18.maxpool = nn.Identity()
        r18.load_state_dict(torch.load(R18_AG, map_location="cpu"))
        r18.eval()
        sessiz(torch.onnx.export, r18, (torch.randn(1, 3, 32, 32),), g("r18.onnx"), dynamo=False, input_names=["girdi"],
               output_names=["logit"], dynamic_axes={"girdi": {0: "batch"}, "logit": {0: "batch"}}, opset_version=17)
        sessiz(quant_pre_process, g("r18.onnx"), g("r18_on.onnx"))
        Xt = norm(Xte)
        print(f"test {Xt.shape}, kalibrasyon: eğitim kümesinden 200 örnek (tohum 0), 10'ar örneklik 20 küme")

        def tum_logit(yol, n=None):
            s = oturum_ac(yol, intra_op_num_threads=4)
            n = len(Xt) if n is None else n
            return np.concatenate([s.run(None, {"girdi": Xt[k:min(k + 500, n)]})[0] for k in range(0, n, 500)]), s

        def dogruluk(lg):
            return 100.0 * float((lg.argmax(1) == Yte[:len(lg)]).mean())

        class CifarOkuyucu(CalibrationDataReader):
            """get_next: {girdi_adı: dizi} sözlüğü, veri bitince None; rewind: başa sar."""

            def __init__(self, n=200, bs=10):
                idx = np.random.default_rng(0).choice(len(Xtr), n, replace=False)
                self.kumeler = [norm(Xtr[idx[i:i + bs]]) for i in range(0, n, bs)]
                self.it = iter(self.kumeler)

            def get_next(self):
                k = next(self.it, None)
                return None if k is None else {"girdi": k}

            def rewind(self):
                self.it = iter(self.kumeler)

        lg0, s0 = tum_logit(g("r18_on.onnx"))
        ac0 = dogruluk(lg0)
        print(f"FP32: doğruluk %{ac0:.2f}  dosya {os.path.getsize(g('r18_on.onnx')) / 2**20:.2f} MiB")
        sonuc5 = {"fp32": {"dogruluk": ac0}}
        xb1, xb64 = Xt[:1], Xt[:64]
        t1 = medyan_ms(lambda: s0.run(None, {"girdi": xb1}), tekrar=30)
        t64 = medyan_ms(lambda: s0.run(None, {"girdi": xb64}), tekrar=15)
        sonuc5["fp32"].update(b1=t1, b64=t64)
        print(f"      CPU gecikme: batch 1 {t1:.2f} ms, batch 64 {t64:.1f} ms")
        YONTEM = [("MinMax", CalibrationMethod.MinMax), ("Entropy", CalibrationMethod.Entropy),
                  ("Percentile", CalibrationMethod.Percentile)]
        print("--- quantize_static (per_channel=True, ağırlık int8) ---")
        for fmt, akt in ((QuantFormat.QDQ, QuantType.QInt8), (QuantFormat.QDQ, QuantType.QUInt8),
                         (QuantFormat.QOperator, QuantType.QUInt8)):
            for yad, y in YONTEM:
                if (fmt == QuantFormat.QOperator or akt == QuantType.QUInt8) and yad != "MinMax":
                    continue
                yol = g(f"r18_{fmt.name}_{akt.name}_{yad}.onnx")
                b0 = time.perf_counter()
                sessiz(quantize_static, g("r18_on.onnx"), yol, CifarOkuyucu(), quant_format=fmt, per_channel=True,
                       activation_type=akt, weight_type=QuantType.QInt8, calibrate_method=y)
                dt = time.perf_counter() - b0
                lg, s = tum_logit(yol)
                ops = op_say(onnx.load(yol))
                ilk = ", ".join(f"{k}={v}" for k, v in ops.most_common(4))
                fark = np.abs(lg - lg0).mean()
                ayni = 100.0 * float((lg.argmax(1) == lg0.argmax(1)).mean())
                tb1 = medyan_ms(lambda: s.run(None, {"girdi": xb1}), tekrar=30)
                tb64 = medyan_ms(lambda: s.run(None, {"girdi": xb64}), tekrar=15)
                sonuc5[f"{fmt.name}_{akt.name}_{yad}"] = {"dogruluk": dogruluk(lg), "b1": tb1, "b64": tb64}
                print(f"{fmt.name:9s} act={akt.name:6s} {yad:10s}: doğruluk %{dogruluk(lg):.2f}  argmax FP32 ile aynı %{ayni:.2f}  "
                      f"ort|Δlogit|={fark:.3f}  kalibrasyon+yazma {dt:.1f} sn  dosya {os.path.getsize(yol) / 2**20:.2f} MiB")
                print(f"{'':35s}batch 1 {tb1:.2f} ms  batch 64 {tb64:.1f} ms  [{ilk}]")
        print("--- quantize_dynamic ---")
        yol = g("r18_dinamik.onnx")
        sessiz(quantize_dynamic, g("r18_on.onnx"), yol, weight_type=QuantType.QInt8)
        N_D = 1000          # ConvInteger CPU'da çok yavaş: değerlendirmeyi ilk 1000 test örneğiyle sınırla
        lg, s = tum_logit(yol, N_D)
        ops = op_say(onnx.load(yol))
        tb1 = medyan_ms(lambda: s.run(None, {"girdi": xb1}), tekrar=30)
        tb64 = medyan_ms(lambda: s.run(None, {"girdi": xb64}), tekrar=5, isinma=1)
        sonuc5["dinamik"] = {"dogruluk": dogruluk(lg), "b1": tb1, "b64": tb64}
        print(f"dinamik (yalnız ilk {N_D} test örneği): doğruluk %{dogruluk(lg):.2f}  aynı örneklerde FP32 %{dogruluk(lg0[:N_D]):.2f}  "
              f"argmax FP32 ile aynı %{100.0 * float((lg.argmax(1) == lg0[:N_D].argmax(1)).mean()):.2f}  "
              f"ort|Δlogit|={np.abs(lg - lg0[:N_D]).mean():.3f}  dosya {os.path.getsize(yol) / 2**20:.2f} MiB")
        print(f"         batch 1 {tb1:.2f} ms  batch 64 {tb64:.1f} ms  [{', '.join(f'{k}={v}' for k, v in ops.most_common(5))}]")
        # QDQ modelinden ilk etkinleştirme nicemleyicisinin s ve z değerlerini oku
        m = onnx.load(g("r18_QDQ_QInt8_MinMax.onnx"))
        init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
        ql = [n for n in m.graph.node if n.op_type == "QuantizeLinear"][0]
        print(f"QDQ ilk QuantizeLinear: girdi={ql.input[0]!r} s={float(init[ql.input[1]]):.6f} z={int(init[ql.input[2]])} "
              f"tür={init[ql.input[2]].dtype}")
        kal = np.concatenate(CifarOkuyucu().kumeler)
        lo_k, hi_k = float(kal.min()), float(kal.max())
        s_el = (hi_k - lo_k) / 255
        z_el = int(round(-128 - lo_k / s_el))
        print(f"elle: kalibrasyon girdisi min={lo_k:.4f} max={hi_k:.4f} -> s=(max-min)/255={s_el:.6f}  z=round(-128-min/s)={z_el}")
        kaydet_sonuc("nicemleme", sonuc5)

# ================================================================ EK AŞAMA (tamsayı çarpım elle doğrulaması)
elif ARG.asama == "ek":
    print("=== 10. Elle örnek: tamsayı çarpım ve sabit noktalı çarpan M ===")
    x = np.array([[1.0, 2.0]], dtype=np.float32)
    w = np.array([[0.5], [0.25]], dtype=np.float32)
    b_ = 0.1
    s_x, s_w, s_y = 0.02, 0.005, 0.01
    qx = np.round(x / s_x).astype(np.int8)
    qw = np.round(w / s_w).astype(np.int8)
    acc = int((qx.astype(np.int32) @ qw.astype(np.int32))[0, 0])
    M = s_x * s_w / s_y
    print(f"gerçek: y = x@w = {float((x @ w)[0, 0]):.4f}, bias ile {float((x @ w)[0, 0]) + b_:.4f}")
    print(f"q_x={qx.ravel().tolist()} (s_x={s_x}), q_w={qw.ravel().tolist()} (s_w={s_w}), int32 birikim = {acc}")
    print(f"M = s_x*s_w/s_y = {M:.6f}  ->  q_y = round(M*birikim) = {int(round(M * acc))}  ->  y^ = {int(round(M * acc)) * s_y:.4f}")
    qb = int(round(b_ / (s_x * s_w)))
    acc_b = acc + qb
    print(f"bias int32: q_b = round(b/(s_x*s_w)) = {qb}; birikim+bias = {acc_b}  ->  q_y = {int(round(M * acc_b))}  ->  y^ = {int(round(M * acc_b)) * s_y:.4f}")
    n = 0
    M0 = M
    while M0 < 0.5:
        M0 *= 2
        n += 1
    M0i = int(round(M0 * 2**31))
    y1 = (acc_b * M0i + 2**30) >> 31
    y2 = (y1 + (1 << (n - 1))) >> n
    print(f"M = 2^-n * M0: n={n}, M0={M0:.4f}, M0 int32 = {M0i} (>= 2^30: {M0i >= 2**30}); "
          f"sabit nokta: (birikim*M0i + 2^30)>>31 = {y1}, sonra {n} bit kaydırma (yuvarlamalı) = {y2}")
    qm = helper.make_model(helper.make_graph(
        [helper.make_node("QLinearMatMul", ["a", "sa", "za", "b", "sb", "zb", "sy", "zy"], ["y"])], "qmm",
        [helper.make_tensor_value_info("a", TensorProto.INT8, [1, 2])], [helper.make_tensor_value_info("y", TensorProto.INT8, [1, 1])],
        initializer=[numpy_helper.from_array(np.float32(s_x), "sa"), numpy_helper.from_array(np.int8(0), "za"),
                     numpy_helper.from_array(qw, "b"), numpy_helper.from_array(np.float32(s_w), "sb"),
                     numpy_helper.from_array(np.int8(0), "zb"), numpy_helper.from_array(np.float32(s_y), "sy"),
                     numpy_helper.from_array(np.int8(0), "zy")]), opset_imports=[helper.make_opsetid("", 17)])
    qm.ir_version = 9
    checker.check_model(qm)
    onnx.save(qm, g("qlinearmatmul.onnx"))
    qy = oturum_ac(g("qlinearmatmul.onnx")).run(None, {"a": qx})[0]
    print(f"ORT QLinearMatMul (bias'sız): q_y = {int(qy[0, 0])}  (elle: {int(round(M * acc))})")

# ================================================================ GPU AŞAMASI
elif ARG.asama == "gpu":
    CUDA = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    yol50 = resnet50_aktar()
    rng = np.random.default_rng(0)
    X1 = rng.standard_normal((1, 3, 224, 224)).astype(np.float32)
    X8 = rng.standard_normal((8, 3, 224, 224)).astype(np.float32)
    X32 = rng.standard_normal((32, 3, 224, 224)).astype(np.float32)

    print("=== 6. Sağlayıcılar ve düğüm ataması ===")
    print(f"onnxruntime {ort.__version__}, cihaz={ort.get_device()}, torch {torch.__version__}")
    print("kurulu sağlayıcılar:", ort.get_available_providers())
    try:
        s = ort.InferenceSession(yol50, providers=["OpenVINOExecutionProvider", "CPUExecutionProvider"])
        print("OpenVINOExecutionProvider istendi; oturumun sağlayıcıları:", s.get_providers())
    except Exception as e:
        print("OpenVINOExecutionProvider istendi ->", type(e).__name__, str(e)[:160])
    b0 = time.perf_counter()
    s = ort.InferenceSession(yol50, providers=CUDA)
    t_kur = time.perf_counter() - b0
    ilk = []
    for _ in range(3):
        b0 = time.perf_counter()
        s.run(None, {"girdi": X1})
        ilk.append((time.perf_counter() - b0) * 1000)
    t_sabit = medyan_ms(lambda: s.run(None, {"girdi": X1}), tekrar=30)
    print(f"yaşam döngüsü (CUDA, ResNet-50, batch 1): oturum kurma {t_kur * 1000:.0f} ms | ilk üç koşu "
          f"{ilk[0]:.1f}, {ilk[1]:.1f}, {ilk[2]:.1f} ms | kararlı medyan {t_sabit:.2f} ms")
    po = s.get_provider_options()["CUDAExecutionProvider"]
    print("CUDA sağlayıcı seçeneklerinden:", {k: po.get(k) for k in ("device_id", "arena_extend_strategy", "cudnn_conv_algo_search",
                                                                     "gpu_mem_limit", "use_tf32", "do_copy_in_default_stream")})
    for ara in ("EXHAUSTIVE", "HEURISTIC", "DEFAULT"):
        b0 = time.perf_counter()
        sa = ort.InferenceSession(yol50, providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": ara}), "CPUExecutionProvider"])
        sa.run(None, {"girdi": X1})
        t_ilk = time.perf_counter() - b0
        print(f"cudnn_conv_algo_search={ara:10s}: kurma + ilk koşu {t_ilk * 1000:7.0f} ms | kararlı batch 1 "
              f"{medyan_ms(lambda: sa.run(None, {'girdi': X1}), tekrar=30):.2f} ms")
        del sa
    s, sag, opsag = profilden_atama(yol50, CUDA, {"girdi": X1})
    print("oturum sağlayıcıları:", s.get_providers())
    print("ResNet-50, CUDA önce, CPU sonra; profil günlüğünden düğüm ataması:", dict(sag))
    for (op, p), n in sorted(opsag.items(), key=lambda kv: -kv[1]):
        print(f"   {op:18s} {p:24s} {n}")

    print("\n=== 7. Desteklenmeyen düğümün CPU'ya düşmesi ===")
    vi = helper.make_tensor_value_info

    def tek_dugum(ad, dugum, girdiler, cikis, feeds):
        m = helper.make_model(helper.make_graph([dugum], "g", girdiler, [cikis]), opset_imports=[helper.make_opsetid("", 17)])
        m.ir_version = 9
        yol = g(f"op_{ad}.onnx")
        onnx.save(m, yol)
        _, _, o = profilden_atama(yol, CUDA, feeds)
        return sorted({p.replace("ExecutionProvider", "") for (_, p) in o})

    x4 = np.arange(1, 5, dtype=np.float32)
    TEST = {
        "Relu": (helper.make_node("Relu", ["x"], ["y"]), [vi("x", F32, [4])], vi("y", F32, [4]), {"x": x4}),
        "Round": (helper.make_node("Round", ["x"], ["y"]), [vi("x", F32, [4])], vi("y", F32, [4]), {"x": x4}),
        "Mod": (helper.make_node("Mod", ["x", "x"], ["y"], fmod=1), [vi("x", F32, [4])], vi("y", F32, [4]), {"x": x4}),
        "Einsum": (helper.make_node("Einsum", ["x", "x"], ["y"], equation="i,i->"), [vi("x", F32, [4])], vi("y", F32, []), {"x": x4}),
        "NonZero": (helper.make_node("NonZero", ["x"], ["y"]), [vi("x", F32, [4])], vi("y", I64, [1, None]), {"x": x4}),
        "Unique": (helper.make_node("Unique", ["x"], ["y"]), [vi("x", F32, [4])], vi("y", F32, [None]), {"x": x4}),
        "Det": (helper.make_node("Det", ["x"], ["y"]), [vi("x", F32, [2, 2])], vi("y", F32, []), {"x": np.eye(2, dtype=np.float32)}),
        "Bernoulli": (helper.make_node("Bernoulli", ["x"], ["y"]), [vi("x", F32, [4])], vi("y", F32, [4]), {"x": np.full(4, 0.5, dtype=np.float32)}),
    }
    kapsam = {}
    for ad, (d, gi, ci, fe) in TEST.items():
        try:
            kapsam[ad] = tek_dugum(ad, d, gi, ci, fe)
        except Exception as e:
            kapsam[ad] = ["HATA " + str(e)[:60]]
        print(f"tek düğümlü model {ad:10s} -> koşan sağlayıcı: {kapsam[ad]}")
    dusen = [k for k, v in kapsam.items() if v == ["CPU"]]
    print("CUDA kernel'i olmayıp CPU'ya düşen:", dusen)
    if dusen:
        # Relu -> (CPU'ya düşen op) -> Relu zinciri
        ad = dusen[0]
        d, gi, ci, fe = TEST[ad]
        if ad in ("Unique", "NonZero"):
            n1 = helper.make_node("Relu", ["x"], ["xr"], name="relu_once")
            n2 = helper.make_node(d.op_type, ["xr"], ["u"], name="cpu_dugumu")
            n3 = helper.make_node("Cast", ["u"], ["uf"], to=F32, name="cast") if ad == "NonZero" else None
            sonra = helper.make_node("Relu", ["uf" if n3 else "u"], ["y"], name="relu_sonra")
            dugumler = [n1, n2] + ([n3] if n3 else []) + [sonra]
            zm = helper.make_model(helper.make_graph(dugumler, "zincir", [vi("x", F32, [8])], [vi("y", F32, [None])]),
                                   opset_imports=[helper.make_opsetid("", 17)])
            zm.ir_version = 9
            onnx.save(zm, g("zincir.onnx"))
            fe = {"x": np.array([3, -1, 3, 2, 0, 2, 5, -4], dtype=np.float32)}
            s, sag, opsag = profilden_atama(g("zincir.onnx"), CUDA, fe)
            print(f"zincir Relu -> {ad} -> Relu: ağ girdisi {fe['x'].tolist()} -> çıktı {s.run(None, fe)[0].tolist()}")
            for (op, p), n in sorted(opsag.items()):
                print(f"   {op:22s} {p}")

    print("\n=== 8. IOBinding ===")
    s = ort.InferenceSession(yol50, providers=CUDA)
    tablo8 = {}
    for ad, X in (("1", X1), ("8", X8), ("32", X32)):
        N = X.shape[0]
        gir_bayt = X.nbytes
        yaz = s.run(None, {"girdi": X})[0]
        t_np = medyan_ms(lambda: s.run(None, {"girdi": X}), tekrar=30)
        xg = ort.OrtValue.ortvalue_from_numpy(X, "cuda", 0)
        io_ = s.io_binding()
        io_.bind_ortvalue_input("girdi", xg)
        io_.bind_output("logit", "cuda", 0)

        def kos():
            s.run_with_iobinding(io_)
            io_.synchronize_outputs()
        t_io = medyan_ms(kos, tekrar=30)
        esit = bool(np.array_equal(io_.copy_outputs_to_cpu()[0], yaz))
        t_h2d = medyan_ms(lambda: ort.OrtValue.ortvalue_from_numpy(X, "cuda", 0), tekrar=30)
        cik = io_.get_outputs()[0]
        t_d2h = medyan_ms(lambda: cik.numpy(), tekrar=30)
        bw = gir_bayt / (t_h2d / 1000) / 1e9
        tablo8[ad] = {"run": t_np, "iob": t_io, "h2d": t_h2d, "d2h": t_d2h}
        print(f"batch {N:2d}: girdi {gir_bayt / 2**20:6.2f} MiB | run(numpy) {t_np:7.2f} ms | IOBinding(GPU girdi+çıktı) {t_io:7.2f} ms | "
              f"fark {t_np - t_io:6.2f} ms | ölçülen H2D {t_h2d:5.2f} ms ({bw:4.1f} GB/s) + D2H {t_d2h:5.2f} ms | "
              f"çıktı birebir eşit={esit}")
    kaydet_sonuc("iobinding", tablo8)

    print("\n=== 9. CPU, CUDA, TensorRT karşılaştırması ve motor önbelleği ===")
    ref = {}
    sonuc9 = {}
    s_cpu = oturum_ac(yol50, saglayici=CPU, intra_op_num_threads=8)
    for ad, X, tek in (("1", X1, 8), ("32", X32, 3)):
        ref[ad] = s_cpu.run(None, {"girdi": X})[0]
        sonuc9[f"cpu_{ad}"] = medyan_ms(lambda: s_cpu.run(None, {"girdi": X}), tekrar=tek, isinma=1)
    print(f"CPU (intra_op=8, FP32): batch 1 {sonuc9['cpu_1']:.1f} ms, batch 32 {sonuc9['cpu_32']:.1f} ms")
    s_cu = ort.InferenceSession(yol50, providers=CUDA)
    for ad, X in (("1", X1), ("32", X32)):
        t = medyan_ms(lambda: s_cu.run(None, {"girdi": X}), tekrar=30)
        fark = float(np.abs(s_cu.run(None, {"girdi": X})[0] - ref[ad]).max())
        sonuc9[f"cuda_{ad}"] = t
        print(f"CUDA (FP32): batch {ad:>2s} {t:7.2f} ms  max|fark| CPU'ya göre {fark:.1e}  argmax eşit="
              f"{bool((s_cu.run(None, {'girdi': X})[0].argmax(1) == ref[ad].argmax(1)).all())}")
    # ---- TensorRT sağlayıcısı: bu makinede yüklenemiyor (ORT'nin TRT sağlayıcısı nvinfer_10.dll ister, kurulu TensorRT 11.5)
    secenek = {"trt_engine_cache_enable": True, "trt_engine_cache_path": str(GECICI / "0013_trt_onbellek"),
               "trt_profile_min_shapes": "girdi:1x3x224x224", "trt_profile_opt_shapes": "girdi:8x3x224x224",
               "trt_profile_max_shapes": "girdi:32x3x224x224"}
    s_trt, _ = stderr_yakala(lambda: ort.InferenceSession(
        yol50, providers=[("TensorrtExecutionProvider", secenek), "CUDAExecutionProvider", "CPUExecutionProvider"]))
    print("TensorRT sağlayıcısı istendi; oturumun gerçek sağlayıcıları:", s_trt.get_providers())
    # ---- aynı iş TensorRT 11 Python API ile (ayrıntı Ders 0014): FP32 ONNX -> güçlü tipli ağ -> FP32 motor
    import tensorrt as trt
    print(f"TensorRT Python API {trt.__version__}")
    gunluk = trt.Logger(trt.Logger.ERROR)
    plan_yol = GECICI / "0013_resnet50.plan"
    b0 = time.perf_counter()
    yapici = trt.Builder(gunluk)
    ag = yapici.create_network()
    ayr = trt.OnnxParser(ag, gunluk)
    if not ayr.parse_from_file(str(yol50)):
        raise SystemExit("; ".join(str(ayr.get_error(i)) for i in range(ayr.num_errors)))
    cfg = yapici.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    prof = yapici.create_optimization_profile()
    prof.set_shape("girdi", (1, 3, 224, 224), (8, 3, 224, 224), (32, 3, 224, 224))
    cfg.add_optimization_profile(prof)
    plan = yapici.build_serialized_network(ag, cfg)
    t_derle = time.perf_counter() - b0
    plan_yol.write_bytes(bytes(plan))
    print(f"güçlü tipli ağ={bool(ag.get_flag(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))}  katman={ag.num_layers}  "
          f"derleme {t_derle:.1f} sn  plan dosyası {plan_yol.stat().st_size / 2**20:.1f} MiB")
    calisma = trt.Runtime(gunluk)
    b0 = time.perf_counter()
    motor = calisma.deserialize_cuda_engine(plan_yol.read_bytes())
    t_yukle = time.perf_counter() - b0
    print(f"aynı planı diskten yükleme (TRT sağlayıcısındaki 'motor önbelleği'nin yaptığı iş) {t_yukle:.2f} sn -> derlemeden {t_derle / t_yukle:.0f} kat hızlı")
    ctx = motor.create_execution_context()
    cikis_t = {}

    def trt_kos(X):
        N = X.shape[0]
        xg = torch.from_numpy(X).cuda()
        yg = torch.empty((N, 1000), device="cuda", dtype=torch.float32)
        ctx.set_input_shape("girdi", tuple(X.shape))
        ctx.set_tensor_address("girdi", xg.data_ptr())
        ctx.set_tensor_address("logit", yg.data_ptr())
        return xg, yg

    def trt_olc(X, tekrar=30):
        xg, yg = trt_kos(X)
        akis = torch.cuda.current_stream().cuda_stream

        def f():
            ctx.execute_async_v3(akis)
            torch.cuda.synchronize()
        t = medyan_ms(f, tekrar=tekrar)
        return t, yg.cpu().numpy()
    for ad, X in (("1", X1), ("32", X32)):
        t, yt = trt_olc(X)
        fark = float(np.abs(yt - ref[ad]).max())
        sonuc9[f"trt_{ad}"] = t
        print(f"TensorRT API (FP32 ağ, GPU'da girdi/çıktı): batch {ad:>2s} {t:7.2f} ms  max|fark| CPU'ya göre {fark:.1e}  "
              f"argmax eşit={bool((yt.argmax(1) == ref[ad].argmax(1)).all())}")
    sonuc9["trt_derle"] = t_derle
    sonuc9["trt_yukle"] = t_yukle
    kaydet_sonuc("saglayici", sonuc9)

    ciz()
    print("\nşekiller: 0013_saglayici_gecikme.png, 0013_iobinding.png, 0013_nicemleme.png")

elif ARG.asama == "gpu2":
    print("=== 11. CPU'ya düşmeyi yasaklama; TensorRT sağlayıcısı yükleme hatası ===")
    import glob
    import re
    yol50 = resnet50_aktar()
    zincir = g("zincir.onnx")
    s = ort.InferenceSession(zincir, ort.SessionOptions(), providers=["CUDAExecutionProvider"])
    print("Relu -> Unique -> Relu, providers=['CUDAExecutionProvider'] (CPU listede yok): oturum sağlayıcıları", s.get_providers())
    so = ort.SessionOptions()
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    try:
        ort.InferenceSession(zincir, so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        print("  CPU listede + bayrak: oturum açıldı")
    except Exception as e:
        print("  CPU listede açıkça var + session.disable_cpu_ep_fallback=1 ->", type(e).__name__, ":", str(e).replace("\n", " ")[:300])
    so = ort.SessionOptions()
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    try:
        ort.InferenceSession(zincir, so, providers=["CUDAExecutionProvider"])
        print("  + session.disable_cpu_ep_fallback=1: oturum açıldı")
    except Exception as e:
        print("  + session.disable_cpu_ep_fallback=1 ->", type(e).__name__, ":", str(e).replace("\n", " ")[:300])
    so = ort.SessionOptions()
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    try:
        s = ort.InferenceSession(yol50, so, providers=["CUDAExecutionProvider"])
        print("ResNet-50 + aynı bayrak: oturum açıldı, sağlayıcılar", s.get_providers())
    except Exception as e:
        print("ResNet-50 + aynı bayrak ->", type(e).__name__, ":", str(e).replace("\n", " ")[:300])
    s_trt, hata = stderr_yakala(lambda: ort.InferenceSession(
        yol50, providers=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]))
    print("TensorRT sağlayıcısı istendi; oturumun gerçek sağlayıcıları:", s_trt.get_providers())
    hata = hata.replace(chr(0), "")        # ORT stderr'e UTF-16 yazar
    mm = re.search(r'"([^"]*onnxruntime_providers_tensorrt[.]dll)" which depends on "([^"]+)" which is missing', hata)
    print("ORT iletisi (stderr):", f"{os.path.basename(mm.group(1))} bağımlılık olarak {mm.group(2)} istiyor, bulunamadı" if mm else "(beklenen ileti yok)")
    print("kurulu TensorRT DLL'i:", sorted(os.path.basename(p) for p in glob.glob(str(KOK / ".venv-gpu/Lib/site-packages/tensorrt_libs/nvinfer_[0-9]*.dll"))))

elif ARG.asama == "sekil":
    ciz()
    print("şekiller yazıldı")
