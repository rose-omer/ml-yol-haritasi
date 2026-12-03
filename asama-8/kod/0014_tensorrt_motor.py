"""Ders 0014 — TensorRT motoru: derleme ve katman füzyonu.

Aşamalar (--asama):
  elle  : Conv+BN katlama (elle örnek ve ResNet-50 conv1+bn1 doğrulaması), canlı küme alt sınırı (CPU)
  derle : ONNX dışa aktarma (BN'li, BN'siz, FP16), ayrıştırıcı hatası, derleme (FP32 soğuk/sıcak
          zamanlama önbelleği, BN'li FP32, FP16), çalışma alanı denemesi; planları .denetim'e yazar
  olc   : motor yükleme, katman bilgisi ve füzyon sayımı, PyTorch ile sayısal karşılaştırma,
          gecikme / GPU hesap süresi / verim, katman profili, dinamik şekil sınırı
  sekil : şekiller (.denetim/0014_sonuc.json'dan)

TensorRT 11'de FP16/INT8 oluşturucu bayrağı yok; ağ güçlü tiplidir. FP16 motor, FP16 ONNX'ten gelir.
`trtexec` bu makinede yok; Python API eşdeğeri kullanılır (Bölüm "olc").

Veri: CIFAR-10 test görüntüleri (asama-5/veri), 224x224'e büyütülmüş; ResNet-50 ImageNet ağırlığı torch
önbelleğinden. Tohum sabit. Geçici dosyalar asama-8/.denetim/0014_*.

Çalıştırma (cwd = asama-8):
  .venv-gpu/Scripts/python.exe -X utf8 kod/0014_tensorrt_motor.py --asama elle  > kod/cikti/0014_cikti.txt
  python ../araclar/gpu_calistir.py .venv-gpu/Scripts/python.exe -X utf8 kod/0014_tensorrt_motor.py --asama derle >> kod/cikti/0014_cikti.txt
  python ../araclar/gpu_calistir.py .venv-gpu/Scripts/python.exe -X utf8 kod/0014_tensorrt_motor.py --asama olc   >> kod/cikti/0014_cikti.txt
  .venv-gpu/Scripts/python.exe -X utf8 kod/0014_tensorrt_motor.py --asama sekil
"""
import argparse
import collections
import contextlib
import copy
import io
import json
import pickle
import re
import statistics
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision

import onnx
from onnx import TensorProto, helper

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--asama", choices=["elle", "derle", "olc", "sekil"], required=True)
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
SONUC = GECICI / "0014_sonuc.json"
GIRDI, CIKTI_AD = "girdi", "logit"
PROFIL = (1, 8, 32)                                # min, opt, max batch


def g(ad):
    return str(GECICI / f"0014_{ad}")


def kaydet(anahtar, deger):
    d = json.loads(SONUC.read_text()) if SONUC.exists() else {}
    d[anahtar] = deger
    SONUC.write_text(json.dumps(d))


def oku():
    return json.loads(SONUC.read_text())


def sessiz(f, *a, **k):
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon), contextlib.redirect_stderr(tampon):
        return f(*a, **k)


def resnet50():
    rn = torchvision.models.resnet50()
    rn.load_state_dict(torch.load(RESNET_AG, map_location="cpu"))
    return rn.eval()


def katla(w, b, gam, bet, mu, var, eps):
    """Conv+BN katlama: w' = w*gam/sqrt(var+eps), b' = bet + (b-mu)*gam/sqrt(var+eps)."""
    s = gam / np.sqrt(var + eps)
    return w * s.reshape(-1, *([1] * (w.ndim - 1))), bet + (b - mu) * s


def onnx_uret(ad):
    """ad: r50_f32 (dynamo, BN katlı), r50_bn (TorchScript, BN ayrı), r50_f16 (dynamo, FP16)."""
    yol = g(ad + ".onnx")
    if Path(yol).exists():
        return yol
    batch = torch.export.Dim("batch", min=1, max=64)
    if ad == "r50_bn":
        sessiz(torch.onnx.export, resnet50(), (torch.randn(1, 3, 224, 224),), yol, dynamo=False,
               training=torch.onnx.TrainingMode.PRESERVE, do_constant_folding=False, input_names=[GIRDI],
               output_names=[CIKTI_AD], dynamic_axes={GIRDI: {0: "batch"}, CIKTI_AD: {0: "batch"}},
               opset_version=17)
        return yol
    m, dev, dt = (resnet50(), "cpu", torch.float32) if ad == "r50_f32" else (resnet50().half().cuda(), "cuda", torch.float16)
    p = sessiz(torch.onnx.export, m, (torch.randn(1, 3, 224, 224, device=dev, dtype=dt),), dynamo=True,
               input_names=[GIRDI], output_names=[CIKTI_AD], dynamic_shapes={"x": {0: batch}})
    p.save(yol, external_data=False)
    return yol


# ---------------------------------------------------------------- elle
if ARG.asama == "elle":
    print("=== 1. Conv+BatchNorm katlama: elle örnek ===")
    # 1x1 evrişim, 2 girdi kanalı, 1 çıktı kanalı; BN eps=0,04 (elle hesap için; ResNet'te 1e-5)
    w = np.array([[2.0, -1.0]]); b = np.array([2.0])
    gam, bet, mu, var, eps = np.array([1.5]), np.array([0.2]), np.array([1.0]), np.array([3.96]), 0.04
    x = np.array([3.0, 4.0])
    y_conv = float(w[0] @ x + b[0])
    s = float(gam[0] / np.sqrt(var[0] + eps))
    y_bn = (y_conv - mu[0]) * s + bet[0]
    w2, b2 = katla(w, b, gam, bet, mu, var, eps)
    y_kat = float(w2[0] @ x + b2[0])
    print(f"x={x.tolist()}  w={w[0].tolist()}  b={b[0]}")
    print(f"evrişim y = {y_conv}   s = gam/sqrt(var+eps) = {s}   BN(y) = (y-mu)*s+bet = {y_bn:.4f}")
    print(f"katlanmış w' = {w2[0].tolist()}  b' = {b2[0]:.4f}   y' = {y_kat:.4f}   ReLU(y') = {max(y_kat, 0):.4f}")
    print(f"eşit: {abs(y_bn - y_kat) < 1e-12}")

    print("\n=== 2. ResNet-50 conv1+bn1 katlama doğrulaması (FP64) ===")
    rn = resnet50().double()
    conv, bn = rn.conv1, rn.bn1
    xx = torch.randn(2, 3, 224, 224, dtype=torch.float64)
    with torch.no_grad():
        ref = bn(conv(xx))
        w2, b2 = katla(conv.weight.numpy(), np.zeros(64), bn.weight.detach().numpy(), bn.bias.detach().numpy(),
                       bn.running_mean.numpy(), bn.running_var.numpy(), bn.eps)
        kat = nn.functional.conv2d(xx, torch.from_numpy(w2), torch.from_numpy(b2), stride=2, padding=3)
    print(f"max|BN(conv(x)) - conv'(x)| = {(ref - kat).abs().max().item():.3e}   (FP64, eps={bn.eps})")
    print(f"conv1 çıktısı {tuple(ref.shape[1:])}: FP32 ara tensör {64 * 112 * 112 * 4} bayt/örnek; "
          f"katlanmazsa BN için {2 * 64 * 112 * 112 * 4} bayt trafik")

    print("\n=== 3. Ara tensör belleği: hepsi ayrı mı, ömre göre yeniden kullanım mı ===")
    for ad in ("r50_bn", "r50_f32"):
        yol = onnx_uret(ad)
        m = onnx.shape_inference.infer_shapes(onnx.load(yol))
        bsz = {}
        uretilen = {t for n in m.graph.node for t in n.output}
        for vi in list(m.graph.value_info) + list(m.graph.output):
            if vi.name not in uretilen:
                continue
            d = [x.dim_value if x.dim_value else 1 for x in vi.type.tensor_type.shape.dim]
            bsz[vi.name] = int(np.prod(d)) * 4
        B = 32
        toplam = sum(bsz.values()) * B
        # ömür: tensör, üretildiği düğümden son tüketildiği düğüme kadar canlı
        dugumler = list(m.graph.node)
        son = {}
        for i, n in enumerate(dugumler):
            for t in n.input:
                son[t] = i
        canli, tepe = {}, 0
        for i, n in enumerate(dugumler):
            for t in n.output:
                canli[t] = bsz.get(t, 0) * B
            tepe = max(tepe, sum(canli.values()))
            for t in list(canli):
                if son.get(t, -1) <= i:
                    del canli[t]
        print(f"{ad}: {len(m.graph.node)} düğüm, ara tensör {len(bsz)} adet; hepsi ayrı ({B} örnek): {toplam / 2**20:.1f} MiB; "
              f"tepe canlı küme: {tepe / 2**20:.1f} MiB  (oran {toplam / tepe:.1f}x)")
        kaydet(f"canli_{ad}", {"toplam": toplam, "tepe": tepe, "tensor": len(bsz)})

# ---------------------------------------------------------------- derle / olc / sekil: sonraki bölümler


# ---------------------------------------------------------------- TensorRT ortak yardımcılar
def trt_yukle():
    global trt
    import tensorrt as trt


class Gunluk:
    """TensorRT günlükçüsü: iletileri saklar (derleme sırasında füzyon iletilerini okumak için)."""

    @staticmethod
    def olustur(esik=None):
        class G(trt.ILogger):
            def __init__(self):
                trt.ILogger.__init__(self)
                self.kayit = []

            def log(self, severity, msg):
                self.kayit.append((int(severity), msg))
        return G()


def egitim_verisi(n):
    with open(CIFAR / "test_batch", "rb") as f:
        s = pickle.load(f, encoding="bytes")
    x = torch.from_numpy(s[b"data"][:n].reshape(-1, 3, 32, 32)).float() / 255
    x = torch.nn.functional.interpolate(x, size=224, mode="bilinear", align_corners=False)
    ort = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    ss = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return ((x - ort) / ss).contiguous()


def derle(yol, onbellek=b"", calisma=2 << 30, profil=PROFIL, tf32=True, girdi=GIRDI, bicim=(3, 224, 224)):
    """ONNX -> serileştirilmiş plan. Döner: (plan baytı, saniye, zamanlama önbelleği baytı, günlük, ayrıştırma düğüm sayısı)."""
    L = Gunluk.olustur()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    if not pr.parse_from_file(yol):
        raise RuntimeError([pr.get_error(i).desc() for i in range(pr.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, calisma)
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if not tf32:
        cfg.clear_flag(trt.BuilderFlag.TF32)
    p = b.create_optimization_profile()
    p.set_shape(girdi, (profil[0], *bicim), (profil[1], *bicim), (profil[2], *bicim))
    cfg.add_optimization_profile(p)
    tc = cfg.create_timing_cache(onbellek)
    cfg.set_timing_cache(tc, False)
    t = time.perf_counter()
    plan = b.build_serialized_network(net, cfg)
    sure = time.perf_counter() - t
    if plan is None:
        raise RuntimeError("derleme başarısız: " + " | ".join(m for s, m in L.kayit if s <= 1)[:300])
    return bytes(plan), sure, bytes(tc.serialize()), L, net.num_layers


TORCH_TIP = {}


class Motor:
    """Planı yükler; tek profil, tek akış; girdi/çıktı tamponları torch CUDA tensörüdür."""

    def __init__(self, plan, girdi=GIRDI, cikti=CIKTI_AD):
        self.L = Gunluk.olustur()
        self.rt = trt.Runtime(self.L)
        t = time.perf_counter()
        self.eng = self.rt.deserialize_cuda_engine(plan)
        self.yukleme_sn = time.perf_counter() - t
        self.ctx = self.eng.create_execution_context()
        self.girdi, self.cikti = girdi, cikti
        self.akis = torch.cuda.Stream()
        self.tip = {trt.float32: torch.float32, trt.float16: torch.float16}[self.eng.get_tensor_dtype(girdi)]

    def hazirla(self, batch, bicim=(3, 224, 224)):
        self.ctx.set_input_shape(self.girdi, (batch, *bicim))
        cs = tuple(self.ctx.get_tensor_shape(self.cikti))
        self.x = torch.empty((batch, *bicim), device="cuda", dtype=self.tip)
        self.y = torch.empty(cs, device="cuda", dtype=self.tip)
        self.ctx.set_tensor_address(self.girdi, self.x.data_ptr())
        self.ctx.set_tensor_address(self.cikti, self.y.data_ptr())

    def kos(self):
        """Yalnız kuyruğa atar (girdi self.x içinde, GPU'da)."""
        ok = self.ctx.execute_async_v3(self.akis.cuda_stream)
        assert ok, "execute_async_v3 başarısız"

    def cikarim(self, x_gpu):
        self.x.copy_(x_gpu)
        self.akis.wait_stream(torch.cuda.current_stream())
        self.kos()
        self.akis.synchronize()
        return self.y.float().clone()


def gpu_suresi(motor, tekrar=100, isinma=20):
    """GPU hesap süresi (ms): yalnız çekirdekler, CUDA olayları arasında; medyan."""
    sure = []
    for i in range(isinma + tekrar):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(motor.akis)
        motor.kos()
        e1.record(motor.akis)
        motor.akis.synchronize()
        if i >= isinma:
            sure.append(e0.elapsed_time(e1))
    return statistics.median(sure)


def uctan_uca(motor, x_ana, tekrar=100, isinma=20):
    """Gecikme (ms): ana bellekten girdi kopyası + kuyruğa atma + çıktı kopyası + eşzamanlama; medyan."""
    sure = []
    x_pin = x_ana.to(motor.tip).pin_memory()
    y_pin = torch.empty(motor.y.shape, dtype=motor.tip).pin_memory()
    for i in range(isinma + tekrar):
        t = time.perf_counter()
        with torch.cuda.stream(motor.akis):
            motor.x.copy_(x_pin, non_blocking=True)
            motor.kos()
            y_pin.copy_(motor.y, non_blocking=True)
        motor.akis.synchronize()
        if i >= isinma:
            sure.append((time.perf_counter() - t) * 1e3)
    return statistics.median(sure)


def surekli_verim(motor, tekrar=200):
    """Verim (görüntü/sn): kuyruğa art arda at, sonunda bir kez eşzamanla."""
    for _ in range(20):
        motor.kos()
    motor.akis.synchronize()
    t = time.perf_counter()
    for _ in range(tekrar):
        motor.kos()
    motor.akis.synchronize()
    sn = time.perf_counter() - t
    return motor.x.shape[0] * tekrar / sn, sn / tekrar * 1e3


def torch_sure(model, x, tekrar=100, isinma=20):
    sure = []
    with torch.no_grad():
        for i in range(isinma + tekrar):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            model(x)
            e1.record()
            torch.cuda.synchronize()
            if i >= isinma:
                sure.append(e0.elapsed_time(e1))
    return statistics.median(sure)


def ad_op(segment):
    """'/layer1/layer1.0/conv1/Conv_3' -> 'Conv'; 'node_Conv_5' -> 'Conv'."""
    son = segment.strip().split("/")[-1]
    son = re.sub(r"_\d+$", "", son)
    for op in ("BatchNormalization", "Conv", "Relu", "Add", "MaxPool", "GlobalAveragePool", "ReduceMean",
               "Flatten", "Reshape", "Gemm", "Identity"):
        if op in son:
            return op
    return son


def gunluk_ozeti(L):
    """Derleme günlüğünden (VERBOSE iletiler dahil) füzyon geçişleri ve bellek sayıları."""
    metin = "\n".join(m for _, m in L.kayit)
    ilk = lambda r: (re.search(r, metin) or [None, None])[1]
    gecis = collections.Counter(re.findall(r"Running: (\w+Fusion|\w+Transform)", metin))
    return {"orijinal": ilk(r"Original: (\d+) layers"), "myelin_sonrasi": ilk(r"After Myelin optimization: (\d+) layers"),
            "aktivasyon": ilk(r"Total Activation Memory: (\d+)"), "agirlik": ilk(r"Total Weights Memory: (\d+)"),
            "motor_sn": ilk(r"Engine generation completed in ([\d.]+) seconds"), "gecis": dict(gecis),
            "derleyici": "Compiler backend is used during engine build." in metin}


def katman_ozeti(eng):
    """Motor katman bilgisi (JSON): katman listesi ve füzyon sayımı."""
    ins = eng.create_engine_inspector()
    bilgi = json.loads(ins.get_engine_information(trt.LayerInformationFormat.JSON))
    katman = bilgi["Layers"]
    adlar = [k["Name"] if isinstance(k, dict) else k for k in katman]
    tip = collections.Counter((k.get("LayerType") or k.get("ParameterType") or "?") if isinstance(k, dict) else "?"
                              for k in katman)
    yeniden = [a for a in adlar if a.startswith("Reformatting")]
    asil = [a for a in adlar if not a.startswith("Reformatting")]
    desen = collections.Counter(tuple(ad_op(s) for s in a.split(" + ")) for a in asil)
    return adlar, asil, yeniden, tip, desen, katman


# ---------------------------------------------------------------- derle
if ARG.asama == "derle":
    trt_yukle()
    print("=== 4. Ortam ve ağ kipi ===")
    print(f"TensorRT {trt.__version__}  torch {torch.__version__}  GPU {torch.cuda.get_device_name(0)}  "
          f"hesap yeteneği {torch.cuda.get_device_capability(0)}")
    bayrak = [n for n in dir(trt.BuilderFlag) if n.isupper()]
    print("BuilderFlag içinde FP16/INT8/FP8/OBEY_PRECISION_CONSTRAINTS var mı:",
          {k: (k in bayrak) for k in ("FP16", "INT8", "FP8", "OBEY_PRECISION_CONSTRAINTS", "TF32")})
    print("NetworkDefinitionCreationFlag:", [n for n in dir(trt.NetworkDefinitionCreationFlag) if n.isupper()])
    b0 = trt.Builder(trt.Logger(trt.Logger.WARNING))
    n0 = b0.create_network(0)
    print(f"create_network(0): flags={n0.flags}  STRONGLY_TYPED açık mı: "
          f"{n0.get_flag(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)}")
    c0 = b0.create_builder_config()
    print(f"varsayılan çalışma alanı sınırı: {c0.get_memory_pool_limit(trt.MemoryPoolType.WORKSPACE) / 2**30:.2f} GiB  "
          f"optimizasyon düzeyi: {c0.builder_optimization_level}")
    print(f"BuilderFlag.TF32 varsayılan olarak açık mı: {c0.get_flag(trt.BuilderFlag.TF32)}")
    del c0, n0, b0

    print("\n=== 5. ONNX ayrıştırıcı: desteklenmeyen düğümü okumak ===")
    kotu = helper.make_model(helper.make_graph(
        [helper.make_node("Relu", ["x"], ["r"], name="relu1"),
         helper.make_node("BenimOp", ["r"], ["y"], name="ozel1", domain="ozel")],
        "kotu", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 4])]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ozel", 1)])
    kotu.ir_version = 9
    Lk = Gunluk.olustur()
    bk = trt.Builder(Lk)
    nk = bk.create_network(0)
    prk = trt.OnnxParser(nk, Lk)
    ok = prk.parse(kotu.SerializeToString())
    print(f"parse sonucu: {ok}  hata sayısı: {prk.num_errors}")
    for i in range(prk.num_errors):
        e = prk.get_error(i)
        print(f"  hata {i}: kod={e.code()}  düğüm={e.node()} ({e.node_name()}, {e.node_operator()})  ileti={e.desc()}")

    print("\n=== 6. Çalışma alanı sınırı: ResNet-50 layer1 (3 bloklu), batch 1-8-32 profili ===")
    yol_l1 = g("layer1.onnx")
    rn = resnet50()
    l1 = rn.layer1.eval()
    sessiz(torch.onnx.export, l1, (torch.randn(1, 64, 56, 56),), yol_l1, dynamo=False, input_names=[GIRDI],
           output_names=[CIKTI_AD], dynamic_axes={GIRDI: {0: "batch"}, CIKTI_AD: {0: "batch"}}, opset_version=17)
    sonuc_ws = {}
    for ad, ws in (("2 GiB", 2 << 30), ("256 MiB", 256 << 20), ("64 MiB", 64 << 20), ("16 MiB", 16 << 20), ("1 MiB", 1 << 20)):
        try:
            plan, sn, _, L, _ = derle(yol_l1, calisma=ws, bicim=(64, 56, 56))
            m = Motor(plan)
            m.hazirla(32, (64, 56, 56))
            ms = gpu_suresi(m, tekrar=50, isinma=10)
            n_k = m.eng.num_layers
            print(f"çalışma alanı {ad:>6}: derleme {sn:5.1f} sn  plan {len(plan) / 2**20:5.2f} MiB  katman {n_k}  "
                  f"batch 32 GPU süresi {ms:.3f} ms")
            sonuc_ws[ad] = {"sn": sn, "plan": len(plan), "ms": ms, "katman": n_k}
            del m
        except Exception as e:
            print(f"çalışma alanı {ad:>6}: HATA {str(e)[:200]}")
            sonuc_ws[ad] = {"hata": str(e)[:200]}
    kaydet("calisma_alani", sonuc_ws)

    print("\n=== 7. ResNet-50 derlemesi: zamanlama önbelleği, BN'li ve FP16 ===")
    kes = {}
    for ad, onnx_ad, onb in (("f32_soguk", "r50_f32", b""), ("f32_sicak", "r50_f32", "f32_soguk"),
                             ("bn_sicak", "r50_bn", "f32_soguk"), ("f16_soguk", "r50_f16", b""), ("f32_tf32yok", "r50_f32", "f32_soguk")):
        yol = onnx_uret(onnx_ad)
        onb_bayt = onb if isinstance(onb, bytes) else (GECICI / f"0014_{onb}.cache").read_bytes()
        plan, sn, cache, L, n_ag = derle(yol, onbellek=onb_bayt, tf32=(ad != "f32_tf32yok"))
        (GECICI / f"0014_{ad}.plan").write_bytes(plan)
        (GECICI / f"0014_{ad}.cache").write_bytes(cache)
        uyari = collections.Counter(s for s, _ in L.kayit)
        n_onnx = len(onnx.load(yol).graph.node)
        print(f"{ad:10s} ONNX {onnx_ad}: {n_onnx} düğüm -> ağ {n_ag} katman; derleme {sn:6.1f} sn; plan {len(plan) / 2**20:6.1f} MiB; "
              f"önbellek {len(cache) / 2**10:6.1f} KiB; günlük iletisi (ciddiyet:adet) {dict(sorted(uyari.items()))}")
        go = gunluk_ozeti(L)
        print(f"           günlük: orijinal {go['orijinal']} katman -> Myelin sonrası {go['myelin_sonrasi']}; geçişler {go['gecis']}; "
              f"etkinleştirme belleği {int(go['aktivasyon']) / 2**20:.1f} MiB; ağırlık {int(go['agirlik']) / 2**20:.1f} MiB; "
              f"derleyici arka ucu {go['derleyici']}")
        kes[ad] = {"gunluk": go, "sn": sn, "plan": len(plan), "cache": len(cache), "onnx_dugum": n_onnx, "ag_katman": n_ag}
        if ad == "bn_sicak":
            (GECICI / "0014_bn_gunluk.txt").write_text("\n".join(f"{s}|{m}" for s, m in L.kayit), encoding="utf-8")
    kaydet("derleme", kes)
    print(f"soğuk/sıcak oran (FP32): {kes['f32_soguk']['sn'] / kes['f32_sicak']['sn']:.2f}")


# ---------------------------------------------------------------- olc
if ARG.asama == "olc":
    trt_yukle()
    import torch.nn.functional as F
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    ad_plan = {"f32": "f32_soguk", "bn": "bn_sicak", "f16": "f16_soguk", "f32n": "f32_tf32yok"}
    mot = {k: Motor((GECICI / f"0014_{v}.plan").read_bytes()) for k, v in ad_plan.items()}
    der = oku()["derleme"]
    onnx_dugum = {"f32": der["f32_soguk"]["onnx_dugum"], "bn": der["bn_sicak"]["onnx_dugum"],
                  "f16": der["f16_soguk"]["onnx_dugum"], "f32n": der["f32_tf32yok"]["onnx_dugum"]}
    sonuc = {}

    print("=== 8. Motor özeti (trtexec yerine Python API) ===")
    for k, m in mot.items():
        e = m.eng
        mn, op, mx = e.get_tensor_profile_shape(GIRDI, 0)
        print(f"{k:4s} plan {(GECICI / f'0014_{ad_plan[k]}.plan').stat().st_size / 2**20:6.1f} MiB  yükleme {m.yukleme_sn * 1e3:6.1f} ms  "
              f"girdi tipi {e.get_tensor_dtype(GIRDI)}  profil min/opt/max {tuple(mn)}/{tuple(op)}/{tuple(mx)}  "
              f"ONNX düğüm {onnx_dugum[k]} -> motor katmanı {e.num_layers}  "
              f"etkinleştirme belleği (max profil) {e.device_memory_size_v2 / 2**20:.1f} MiB  "
              f"donanım uyumluluğu {e.hardware_compatibility_level}")
        sonuc[f"ozet_{k}"] = {"onnx": onnx_dugum[k], "katman": e.num_layers, "bellek": e.device_memory_size_v2}
    canli = oku()
    print(f"karşılaştırma (batch 32, FP32): ara tensörlerin hepsi ayrı {canli['canli_r50_f32']['toplam'] / 2**20:.1f} MiB, "
          f"tepe canlı küme {canli['canli_r50_f32']['tepe'] / 2**20:.1f} MiB, motor f32 "
          f"{mot['f32'].eng.device_memory_size_v2 / 2**20:.1f} MiB")

    print("\n=== 9. Katman bilgisi ve füzyon (engine inspector, DETAILED) ===")
    ozet = {}
    for k in ("bn", "f32", "f16"):
        adlar, asil, yeniden, tip, desen, ham = katman_ozeti(mot[k].eng)
        n_cikarilan = sum(len(a.split(" + ")) for a in asil)
        print(f"[{k}] motor katmanı {len(adlar)} (yeniden biçimleme {len(yeniden)}); ONNX düğüm {onnx_dugum[k]}; "
              f"füzyonlu katman (ad içinde ' + ') {sum(1 for a in asil if ' + ' in a)}; "
              f"katman adlarında geçen ONNX düğümü {n_cikarilan}")
        print(f"     katman türleri: {dict(tip.most_common())}")
        for d, n in desen.most_common(6):
            print(f"     {n:3d} x {' + '.join(d)}")
        ozet[k] = {"katman": len(adlar), "yeniden": len(yeniden), "desen": {" + ".join(d): n for d, n in desen.most_common(8)},
                   "tip": dict(tip.most_common())}
        if k == "bn":
            print("     ilk 6 katman adı:", [a[:70] for a in adlar[:6]])
        if k == "f32":
            print("     ilk 6 katman adı:", [a[:70] for a in adlar[:6]])
            op = collections.Counter(n.op_type for n in onnx.load(g("r50_f32.onnx")).graph.node)
            print(f"     ONNX işlem türleri: {dict(op)}  -> Conv+MaxPool+ReduceMean+Gemm dışında kalan "
                  f"{sum(v for t, v in op.items() if t in ('Relu', 'Add', 'Reshape'))} düğümün adı hiçbir katmanda geçmez")
    sonuc["fuzyon"] = ozet

    print("\n=== 10. Sayısal karşılaştırma: PyTorch FP32 (TF32 kapalı, GPU) ile ===")
    X = egitim_verisi(64)
    rn32 = resnet50().cuda()
    rn16 = copy.deepcopy(rn32).half()
    with torch.no_grad():
        ref = torch.cat([rn32(X[i:i + 32].cuda()) for i in range(0, 64, 32)]).float()
        p16 = torch.cat([rn16(X[i:i + 32].cuda().half()) for i in range(0, 64, 32)]).float()
    sayi = {}

    def karsilastir(ad, y):
        fark = (y - ref).abs()
        top1 = (y.argmax(1) == ref.argmax(1)).float().mean().item() * 100
        top5 = np.mean([set(a) == set(b) for a, b in zip(y.topk(5).indices.tolist(), ref.topk(5).indices.tolist())]) * 100
        print(f"{ad:28s} max|Δlogit| {fark.max().item():.2e}  ort|Δlogit| {fark.mean().item():.2e}  "
              f"top-1 aynı %{top1:.1f}  top-5 kümesi aynı %{top5:.1f}  (logit aralığı {ref.min().item():.1f}..{ref.max().item():.1f})")
        sayi[ad] = {"maks": fark.max().item(), "ort": fark.mean().item(), "top1": top1}

    for k in ("f32", "f32n", "bn", "f16"):
        m = mot[k]
        m.hazirla(32)
        y = torch.cat([m.cikarim(X[i:i + 32].cuda()) for i in range(0, 64, 32)])
        karsilastir(f"TensorRT {k}", y)
        if k == "f32":
            y32 = y
        if k == "bn":
            print(f"{'TensorRT bn - TensorRT f32':28s} max|Δlogit| {(y - y32).abs().max().item():.2e}")
    karsilastir("PyTorch FP16", p16)
    kaydet_sayi = sayi
    sonuc["sayisal"] = sayi

    print("\n=== 11. Gecikme, GPU hesap süresi, verim (medyan; 100 koşu, 20 ısınma) ===")
    print(f"{'':16s}{'batch':>6}{'GPU ms':>10}{'uçtan uca ms':>14}{'sürekli ms':>12}{'görüntü/sn':>12}")
    olc = {}
    for b in (1, 32):
        for k in ("f32", "f32n", "bn", "f16"):
            m = mot[k]
            m.hazirla(b)
            m.x.copy_(X[:b].cuda().to(m.tip))
            g_ms = gpu_suresi(m)
            u_ms = uctan_uca(m, X[:b])
            fps, s_ms = surekli_verim(m)
            print(f"TensorRT {k:7s}{b:6d}{g_ms:10.3f}{u_ms:14.3f}{s_ms:12.3f}{fps:12.0f}")
            olc[f"trt_{k}_{b}"] = {"gpu": g_ms, "uctan": u_ms, "surekli": s_ms, "fps": fps}
        for ad, mod, tip in (("torch fp32", rn32, torch.float32), ("torch fp16", rn16, torch.float16)):
            xb = X[:b].cuda().to(tip)
            ms = torch_sure(mod, xb)
            print(f"{ad:16s}{b:6d}{ms:10.3f}{'-':>14}{'-':>12}{b / ms * 1e3:12.0f}")
            olc[f"{ad.replace(' ', '_')}_{b}"] = {"gpu": ms, "fps": b / ms * 1e3}
    torch.backends.cudnn.allow_tf32 = True
    xb = X[:32].cuda()
    ms = torch_sure(rn32, xb)
    print(f"{'torch fp32 TF32':16s}{32:6d}{ms:10.3f}{'-':>14}{'-':>12}{32 / ms * 1e3:12.0f}")
    olc["torch_tf32_32"] = {"gpu": ms}
    sonuc["olcum"] = olc

    print("\n=== 12. Katman profili: IProfiler (batch 32, FP32 motor) ===")

    class Prof(trt.IProfiler):
        def __init__(self):
            trt.IProfiler.__init__(self)
            self.t = collections.OrderedDict()
            self.n = collections.Counter()

        def report_layer_time(self, layer_name, ms):
            self.t[layer_name] = self.t.get(layer_name, 0.0) + ms
            self.n[layer_name] += 1

    m = mot["f32"]
    m.hazirla(32)
    m.x.copy_(X[:32].cuda())
    for _ in range(10):
        m.kos()
    m.akis.synchronize()
    pr = Prof()
    m.ctx.profiler = pr
    N = 50
    for _ in range(N):
        m.kos()
    m.akis.synchronize()
    m.ctx.profiler = None
    ort = {a: t / N for a, t in pr.t.items()}
    toplam = sum(ort.values())
    gpu_ms = olc["trt_f32_32"]["gpu"]
    print(f"profilli koşuda katman sayısı {len(ort)}; katman süreleri toplamı {toplam:.3f} ms; profilsiz GPU süresi {gpu_ms:.3f} ms")
    en = sorted(ort.items(), key=lambda x: -x[1])[:5]
    for a, t in en:
        print(f"  {t:6.3f} ms  %{100 * t / toplam:4.1f}  {a[:120]}")
    cv = sum(t for a, t in ort.items() if "Conv" in a)
    print(f"adında Conv geçen katmanların payı: %{100 * cv / toplam:.1f}; diğer: %{100 * (1 - cv / toplam):.1f}")
    sonuc["profil"] = {"toplam": toplam, "gpu": gpu_ms, "conv_pay": cv / toplam, "en": [(a, t) for a, t in en]}

    print("\n=== 13. Dinamik şekil: profil sınırı ===")
    m = mot["f32"]
    for b in (32, 33, 64):
        n_once = len(m.L.kayit)
        try:
            ok = m.ctx.set_input_shape(GIRDI, (b, 3, 224, 224))
        except Exception as e:
            ok = f"istisna {type(e).__name__}: {str(e)[:100]}"
        ileti = [mm.strip().replace("\n", " ")[:180] for s, mm in m.L.kayit[n_once:] if s <= 1]
        print(f"set_input_shape batch {b}: sonuç {ok}  motor günlüğü: {ileti[:1]}")

    print("\n=== 14. Bellek ===")
    print(f"torch tepe ayrılan bellek (bu süreç, torch tamponları): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    kaydet("olc", sonuc)

# ---------------------------------------------------------------- sekil
if ARG.asama == "sekil":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    d = oku()
    o = d["olc"]
    # Şekil: füzyon (düğüm -> katman) ve gecikme
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ad = ["BN'li\nONNX", "BN'siz\nONNX", "FP16\nONNX"]
    onx = [o["ozet_bn"]["onnx"], o["ozet_f32"]["onnx"], o["ozet_f16"]["onnx"]]
    kat = [o["ozet_bn"]["katman"], o["ozet_f32"]["katman"], o["ozet_f16"]["katman"]]
    x = np.arange(3)
    ax[0].bar(x - 0.2, onx, 0.4, label="ONNX düğümü", color="#9aa5b1")
    ax[0].bar(x + 0.2, kat, 0.4, label="motor katmanı", color="#1f77b4")
    for i in range(3):
        ax[0].text(x[i] - 0.2, onx[i] + 2, str(onx[i]), ha="center", fontsize=8)
        ax[0].text(x[i] + 0.2, kat[i] + 2, str(kat[i]), ha="center", fontsize=8)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(ad, fontsize=8)
    ax[0].set_title("ResNet-50: derleme öncesi ve sonrası katman sayısı", fontsize=9)
    ax[0].legend(fontsize=8)
    etk = ["torch fp32", "torch fp16", "TRT fp32", "TRT fp16"]
    for j, b in enumerate((1, 32)):
        v = [o_[f"{a}_{b}"]["gpu"] for a, o_ in (("torch_fp32", o["olcum"]), ("torch_fp16", o["olcum"]),
                                                  ("trt_f32", o["olcum"]), ("trt_f16", o["olcum"]))]
        ax[1].bar(np.arange(4) + (j - 0.5) * 0.4, v, 0.4, label=f"batch {b}", color=["#e0a030", "#2ca02c"][j])
        for i, vv in enumerate(v):
            ax[1].text(i + (j - 0.5) * 0.4, vv * 1.05, f"{vv:.2f}", ha="center", fontsize=7)
    ax[1].set_yscale("log")
    ax[1].set_xticks(np.arange(4))
    ax[1].set_xticklabels(etk, fontsize=8)
    ax[1].set_ylabel("GPU hesap süresi (ms, log)", fontsize=8)
    ax[1].set_title("GPU hesap süresi (medyan)", fontsize=9)
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(CIKTI / "0014_fuzyon_gecikme.png", dpi=130)
    plt.close()

    # Şekil: derleme süresi (soğuk/sıcak) ve çalışma alanı
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    dr = d["derleme"]
    ad2 = ["FP32\nsoğuk", "FP32\nsıcak önbellek", "BN'li FP32\nsıcak önbellek", "FP16\nsoğuk"]
    v = [dr[k]["sn"] for k in ("f32_soguk", "f32_sicak", "bn_sicak", "f16_soguk")]
    ax[0].bar(range(4), v, color=["#d62728", "#2ca02c", "#2ca02c", "#d62728"])
    for i, vv in enumerate(v):
        ax[0].text(i, vv + 0.5, f"{vv:.1f}", ha="center", fontsize=8)
    ax[0].set_xticks(range(4))
    ax[0].set_xticklabels(ad2, fontsize=7)
    ax[0].set_ylabel("derleme süresi (sn)", fontsize=8)
    ax[0].set_title("Zamanlama önbelleği ile derleme süresi", fontsize=9)
    w = d["calisma_alani"]
    ks = [k for k in ("2 GiB", "256 MiB", "64 MiB", "16 MiB", "1 MiB") if "ms" in w.get(k, {})]
    ax[1].bar(range(len(ks)), [w[k]["ms"] for k in ks], color="#1f77b4")
    for i, k in enumerate(ks):
        ax[1].text(i, w[k]["ms"] * 1.01, f"{w[k]['ms']:.3f}", ha="center", fontsize=8)
    ax[1].set_xticks(range(len(ks)))
    ax[1].set_xticklabels(ks, fontsize=8)
    ax[1].set_ylabel("layer1, batch 32, GPU süresi (ms)", fontsize=8)
    ax[1].set_title("Çalışma alanı sınırı ve seçilen taktikler", fontsize=9)
    plt.tight_layout()
    plt.savefig(CIKTI / "0014_derleme_calisma_alani.png", dpi=130)
    plt.close()
    print("şekiller: 0014_fuzyon_gecikme.png, 0014_derleme_calisma_alani.png")
