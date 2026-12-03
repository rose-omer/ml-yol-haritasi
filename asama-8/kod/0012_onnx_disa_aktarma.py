"""Ders 0012 — ONNX dışa aktarma ve hesap grafı.

Bölümler:
  1. Elle örnek: 2-2-1 ağı elle ModelProto olarak kur; checker, şekil çıkarımı, ONNX Runtime; elle hesapla.
  2. Operatör sürümlemesi: Softmax-11 ile Softmax-13 aynı girdide farklı sonuç verir.
  3. Dışa aktarmada kırılma: veri bağımlı denetim akışı, desteklenmeyen operatör, .item() ile sessiz sabitleme.
  4. Sabit katlama: optimize=False ve optimize=True düğüm sayısı.
  5. ResNet-50: dynamo ve eski TorchScript yolu, dinamik batch, checker, şekil çıkarımı, PyTorch karşılaştırması.
  6. Harici veri ve 2 GiB sınırı.
  7. YOLO11n: dinamik batch dışa aktarma, NMS'i graphsurgeon ile grafiğe ekleme, torchvision ile karşılaştırma.
  8. graphsurgeon: ResNet-50 çıkışına Softmax ekle; küçük ağdan Relu düğümünü sil.
  9. Şekiller (0012_op_dagilimi.png, 0012_batch_gecikme.png).

Yalnız CPU (dışa aktarma + ONNX Runtime CPU). Tohum sabit. Geçici dosyalar asama-8/.denetim/0012_*.
Çalıştırma: asama-8/.venv-gpu/Scripts/python.exe -X utf8 asama-8/kod/0012_onnx_disa_aktarma.py > cikti/0012_cikti.txt 2> .denetim/0012_stderr.txt
"""
import collections
import contextlib
import glob
import io
import os
import statistics
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision

import onnx
import onnx_graphsurgeon as gs
import onnxruntime as ort
from onnx import TensorProto, checker, helper, numpy_helper, shape_inference

warnings.filterwarnings("ignore")
torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(4)

KOD = Path(__file__).resolve().parent
KOK = KOD.parent                                   # asama-8
CIKTI = KOD / "cikti"
GECICI = KOK / ".denetim"
GECICI.mkdir(exist_ok=True)
CIKTI.mkdir(exist_ok=True)
RESNET_AG = Path.home() / ".cache/torch/hub/checkpoints/resnet50-0676ba61.pth"
YOLO_AG = KOK.parent / "asama-5/agirlik/ultralytics/yolo11n.pt"
COCO = KOK.parent / "asama-5/veri/coco128/images"
CPU = ["CPUExecutionProvider"]


def g(ad):
    return str(GECICI / f"0012_{ad}")


def sessiz(f, *a, **k):
    """torch.onnx.export'un ilerleme satırlarını yut."""
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon), contextlib.redirect_stderr(tampon):
        return f(*a, **k)


def ilk_satir(e, n=170):
    s = str(e)
    i = s.find("Exception summary")
    if i >= 0:
        s = s[i + len("Exception summary"):]
    s = " ".join(l.strip() for l in s.split("\n") if l.strip() and "⬆" not in l)
    return f"{type(e).__name__}: {s[:n]}"


def oturum(yol):
    return ort.InferenceSession(str(yol), providers=CPU)


def op_say(model):
    return collections.Counter(n.op_type for n in model.graph.node)


# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek: 2-2-1 ağı elle ModelProto ===")
W1 = np.array([[1, -1], [0.5, 2]], dtype=np.float32)      # (girdi 2, gizli 2): h = x @ W1 + b1
b1 = np.array([0, -1], dtype=np.float32)
W2 = np.array([[2], [-1]], dtype=np.float32)
b2 = np.array([0.5], dtype=np.float32)
X = np.array([[1, 2], [3, 1]], dtype=np.float32)

# elle: x=[1,2] -> h_on=[1*1+2*0.5+0, 1*(-1)+2*2-1]; torch Linear düzeniyle ayni sonuc icin W1 devrik yazilmadi
h_on = X @ W1 + b1
h = np.maximum(h_on, 0)
y_el = h @ W2 + b2
print("h_on =", h_on.tolist(), " relu =", h.tolist(), " y =", y_el.ravel().tolist())

girdi = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 2])
cikis = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 1])
dugumler = [
    helper.make_node("MatMul", ["x", "W1"], ["m1"], name="matmul1"),
    helper.make_node("Add", ["m1", "b1"], ["h_on"], name="add1"),
    helper.make_node("Relu", ["h_on"], ["h"], name="relu1"),
    helper.make_node("MatMul", ["h", "W2"], ["m2"], name="matmul2"),
    helper.make_node("Add", ["m2", "b2"], ["y"], name="add2"),
]
graf = helper.make_graph(
    dugumler, "kucuk_ag", [girdi], [cikis],
    initializer=[numpy_helper.from_array(W1, "W1"), numpy_helper.from_array(b1, "b1"),
                 numpy_helper.from_array(W2, "W2"), numpy_helper.from_array(b2, "b2")])
elle = helper.make_model(graf, opset_imports=[helper.make_opsetid("", 17)], producer_name="ders0012")
elle.ir_version = 9
checker.check_model(elle)
print("checker: tamam")
print(f"ModelProto: ir_version={elle.ir_version}, opset={[(o.domain or 'ai.onnx', o.version) for o in elle.opset_import]}, "
      f"üretici={elle.producer_name!r}")
print(f"GraphProto: düğüm={len(elle.graph.node)}, initializer={len(elle.graph.initializer)}, "
      f"girdi={[i.name for i in elle.graph.input]}, çıktı={[o.name for o in elle.graph.output]}, "
      f"value_info(önce)={len(elle.graph.value_info)}")
cikarim = shape_inference.infer_shapes(elle, strict_mode=True)
print("value_info(şekil çıkarımı sonrası):")
for vi in cikarim.graph.value_info:
    d = [(x.dim_param or x.dim_value) for x in vi.type.tensor_type.shape.dim]
    print(f"  {vi.name}: {TensorProto.DataType.Name(vi.type.tensor_type.elem_type)} {d}")
elle_yol = g("kucuk_elle.onnx")
onnx.save(elle, elle_yol)
s1 = oturum(elle_yol)
y_ort = s1.run(None, {"x": X})[0]
print("ORT çıktısı:", y_ort.ravel().tolist(), "| elle hesap:", y_el.ravel().tolist(),
      "| eşit:", bool(np.array_equal(y_ort, y_el)))

# aynı ağ torch.nn ile -> dynamo ile dışa aktar
lin = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1))
with torch.no_grad():
    lin[0].weight.copy_(torch.from_numpy(W1.T)); lin[0].bias.copy_(torch.from_numpy(b1))
    lin[2].weight.copy_(torch.from_numpy(W2.T)); lin[2].bias.copy_(torch.from_numpy(b2))
lin.eval()
p_kucuk = sessiz(torch.onnx.export, lin, (torch.from_numpy(X),), dynamo=True, input_names=["x"], output_names=["y"])
mk = p_kucuk.model_proto
print("dynamo ile aynı ağ: opset", [o.version for o in mk.opset_import], "düğümler:",
      [n.op_type for n in mk.graph.node], "initializer:", [(i.name, list(i.dims)) for i in mk.graph.initializer])
p_kucuk.save(g("kucuk_dynamo.onnx"), external_data=False)
y_dyn = oturum(g("kucuk_dynamo.onnx")).run(None, {"x": X})[0]
print("dynamo modeli ORT:", y_dyn.ravel().tolist(), "| elle hesap ile eşit:", bool(np.allclose(y_dyn, y_el)))

# yanlış model: tanımsız girdi -> checker; tür uyuşmazlığı -> sıkı şekil çıkarımı
kotu = helper.make_model(helper.make_graph(
    [helper.make_node("Add", ["x", "z"], ["y"])], "kotu", [girdi], [cikis]),
    opset_imports=[helper.make_opsetid("", 17)])
try:
    checker.check_model(kotu)
except Exception as e:
    print("checker (tanımsız girdi):", type(e).__name__, "|", str(e).replace("\n", " ")[:150])
tur = helper.make_model(helper.make_graph(
    [helper.make_node("Relu", ["x"], ["y"])], "tur", [girdi],
    [helper.make_tensor_value_info("y", TensorProto.INT64, ["N", 2])]),
    opset_imports=[helper.make_opsetid("", 17)])
try:
    shape_inference.infer_shapes(tur, strict_mode=True)
except Exception as e:
    print("şekil çıkarımı (bildirilen çıktı int64, çıkarılan float):", type(e).__name__, "|", str(e).replace("\n", " ")[:170])

# ---------------------------------------------------------------- 2
print("\n=== 2. Operatör sürümlemesi ===")
print("onnx", onnx.__version__, "| bu sürümün en yüksek ai.onnx opset'i:", onnx.defs.onnx_opset_version(),
      "| IR sürümü:", onnx.IR_VERSION)
for op in ["Softmax", "Conv", "BatchNormalization", "Resize", "NonMaxSuppression", "Gemm"]:
    sv = sorted({onnx.defs.get_schema(op, v).since_version for v in range(1, onnx.defs.onnx_opset_version() + 1)
                 if onnx.defs.has(op, max_inclusive_version=v)})
    print(f"{op}: tanım sürümleri (since_version) = {sv}")
for v in (11, 13):
    sc = onnx.defs.get_schema("Softmax", v)
    print(f"Softmax opset {v}: since_version={sc.since_version}, axis varsayılanı={sc.attributes['axis'].default_value.i}")
xs = np.array([[[1, 2, 3], [1, 2, 3]]], dtype=np.float32)
sonuc = {}
for v in (11, 13):
    m = helper.make_model(helper.make_graph(
        [helper.make_node("Softmax", ["a"], ["b"])], "sm",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 2, 3])],
        [helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 2, 3])]),
        opset_imports=[helper.make_opsetid("", v)])
    m.ir_version = 9
    yol = g(f"softmax{v}.onnx")
    onnx.save(m, yol)
    sonuc[v] = oturum(yol).run(None, {"a": xs})[0]
    print(f"opset {v}: satır 0 = {np.round(sonuc[v][0, 0].astype(np.float64), 4).tolist()}, satır 1 = {np.round(sonuc[v][0, 1].astype(np.float64), 4).tolist()}, "
          f"toplam = {sonuc[v].sum():.4f}")
sd = torch.softmax(torch.from_numpy(xs), dim=-1).numpy()
print("PyTorch softmax(dim=-1) ile eşit: opset 11:", bool(np.allclose(sonuc[11], sd)), "| opset 13:", bool(np.allclose(sonuc[13], sd)))
sifir = np.zeros((1, 2, 3), dtype=np.float32)
print("sıfır girdi, opset 11 ilk eleman:", round(float(oturum(g("softmax11.onnx")).run(None, {"a": sifir})[0][0, 0, 0]), 6),
      "(1/6 =", round(1 / 6, 6), ") | opset 13:", round(float(oturum(g("softmax13.onnx")).run(None, {"a": sifir})[0][0, 0, 0]), 6), "(1/3 =", round(1 / 3, 6), ")")

# ---------------------------------------------------------------- 3
print("\n=== 3. Dışa aktarmada kırılan durumlar ===")


class DalModul(nn.Module):
    def forward(self, x):
        if x.sum() > 0:
            return x * 2
        return x - 1


class CondModul(nn.Module):
    def forward(self, x):
        return torch.cond(x.sum() > 0, lambda x: x * 2, lambda x: x - 1, (x,))


class EigModul(nn.Module):
    def forward(self, x):
        return torch.linalg.eigvalsh(x @ x.T)


class ItemModul(nn.Module):
    def forward(self, x):
        return x * x.max().item()


xp = torch.tensor([[1.0, 2.0]])
xn = torch.tensor([[-1.0, -2.0]])
try:
    sessiz(torch.onnx.export, DalModul().eval(), (xp,), dynamo=True)
    print("(a) if x.sum() > 0, dynamo: dışa aktarıldı")
except Exception as e:
    print("(a) if x.sum() > 0, dynamo ->", ilk_satir(e))
sessiz(torch.onnx.export, DalModul().eval(), (xp,), g("dal_eski.onnx"), dynamo=False, input_names=["x"], output_names=["y"])
se = oturum(g("dal_eski.onnx"))
print("    eski yol (iz sürme) sessizce aktardı. Düğümler:", [n.op_type for n in onnx.load(g("dal_eski.onnx")).graph.node],
      "| x=[-1,-2]: ORT", se.run(None, {"x": xn.numpy()})[0].tolist(), "PyTorch", DalModul()(xn).tolist())
p_cond = sessiz(torch.onnx.export, CondModul().eval(), (xp,), dynamo=True, input_names=["x"], output_names=["y"])
p_cond.save(g("cond.onnx"), external_data=False)
sc_ = oturum(g("cond.onnx"))
print("    torch.cond ile: düğümler", [n.op_type for n in p_cond.model_proto.graph.node],
      "| x=[1,2]:", sc_.run(None, {"x": xp.numpy()})[0].tolist(), "x=[-1,-2]:", sc_.run(None, {"x": xn.numpy()})[0].tolist(),
      "PyTorch:", CondModul()(xp).tolist(), CondModul()(xn).tolist())
try:
    sessiz(torch.onnx.export, EigModul().eval(), (torch.randn(3, 3),), dynamo=True)
    print("(b) torch.linalg.eigvalsh: dışa aktarıldı")
except Exception as e:
    print("(b) torch.linalg.eigvalsh ->", ilk_satir(e, 120))
xi = torch.tensor([[1.0, 2.0, 3.0]])
yi = torch.tensor([[1.0, 2.0, 5.0]])
for dyn in (True, False):
    sessiz(torch.onnx.export, ItemModul().eval(), (xi,), g(f"item{int(dyn)}.onnx"), dynamo=dyn, input_names=["x"], output_names=["y"])
    ri = oturum(g(f"item{int(dyn)}.onnx")).run(None, {"x": yi.numpy()})[0]
    print(f"(c) x * x.max().item(), dynamo={dyn}: yeni girdi [1,2,5] için ORT {ri.tolist()} | PyTorch {ItemModul()(yi).tolist()}")

# ---------------------------------------------------------------- 4
print("\n=== 4. Sabit katlama ===")


class SabitModul(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("a", torch.tensor([[1.0, 2.0]]))
        self.register_buffer("b", torch.tensor([[3.0, 4.0]]))

    def forward(self, x):
        return x * (self.a * self.b + 0.5)


xs4 = torch.tensor([[1.0, 1.0], [2.0, 3.0]])
for opt in (False, True):
    p = sessiz(torch.onnx.export, SabitModul().eval(), (xs4,), dynamo=True, optimize=opt, input_names=["x"], output_names=["y"])
    mm = p.model_proto
    p.save(g(f"sabit{int(opt)}.onnx"), external_data=False)
    r = oturum(g(f"sabit{int(opt)}.onnx")).run(None, {"x": xs4.numpy()})[0]
    print(f"optimize={opt}: düğümler={[n.op_type for n in mm.graph.node]}, initializer={[(i.name, numpy_helper.to_array(i).ravel().tolist()) for i in mm.graph.initializer]}, "
          f"sonuç={r.tolist()}")
print("elle: a*b+0,5 = [3,8]+0,5 = [3,5; 8,5]; x=[2,3] -> [7,0; 25,5]")

# ---------------------------------------------------------------- 5
print("\n=== 5. ResNet-50: iki dışa aktarma yolu, dinamik batch ===")
rn = torchvision.models.resnet50()
rn.load_state_dict(torch.load(RESNET_AG, map_location="cpu"))
rn.eval()
nparam = sum(p.numel() for p in rn.parameters())
print(f"ResNet-50: {nparam:,} parametre (FP32 {nparam * 4 / 2**20:.1f} MiB)")
gir = torch.randn(1, 3, 224, 224)
batch = torch.export.Dim("batch", min=1, max=64)
t0 = time.perf_counter()
p_rn = sessiz(torch.onnx.export, rn, (gir,), dynamo=True, input_names=["girdi"], output_names=["logit"],
              dynamic_shapes={"x": {0: batch}})
t_dyn = time.perf_counter() - t0
p_rn.save(g("resnet50_dynamo.onnx"), external_data=False)
t0 = time.perf_counter()
sessiz(torch.onnx.export, rn, (gir,), g("resnet50_eski.onnx"), dynamo=False, input_names=["girdi"], output_names=["logit"],
       dynamic_axes={"girdi": {0: "batch"}, "logit": {0: "batch"}}, opset_version=17)
t_eski = time.perf_counter() - t0
print(f"dışa aktarma süresi: dynamo {t_dyn:.1f} sn, eski yol {t_eski:.1f} sn (tek ölçüm)")

modeller = {}
for ad in ("dynamo", "eski"):
    yol = g(f"resnet50_{ad}.onnx")
    m = onnx.load(yol)
    checker.check_model(yol)
    modeller[ad] = m
    sayim = op_say(m)
    gi = m.graph.input[0]
    sekil = [(d.dim_param or d.dim_value) for d in gi.type.tensor_type.shape.dim]
    print(f"[{ad}] checker tamam | dosya {os.path.getsize(yol) / 2**20:.1f} MiB | opset {[o.version for o in m.opset_import]} | "
          f"ir_version {m.ir_version} | üretici {m.producer_name} {m.producer_version} | düğüm {len(m.graph.node)} | "
          f"initializer {len(m.graph.initializer)} | girdi {gi.name} {sekil}")
    print(f"[{ad}] op dağılımı: {dict(sayim.most_common())}")
    ci = shape_inference.infer_shapes(m, strict_mode=True)
    print(f"[{ad}] şekil çıkarımı: value_info {len(m.graph.value_info)} -> {len(ci.graph.value_info)}; "
          f"çıktı şekli {[(d.dim_param or d.dim_value) for d in ci.graph.output[0].type.tensor_type.shape.dim]}")
    vi_sekil = {v.name: [(d.dim_param or d.dim_value) for d in v.type.tensor_type.shape.dim] for v in ci.graph.value_info}
    for tip in ("Conv", "MaxPool"):
        n0 = [n for n in m.graph.node if n.op_type == tip][0]
        print(f"[{ad}] ilk {tip} çıktı şekli: {vi_sekil.get(n0.output[0])}")
    nbn = sum(n.op_type == "BatchNormalization" for n in m.graph.node)
    print(f"[{ad}] BatchNormalization düğümü: {nbn}")

with torch.no_grad():
    for ad in ("dynamo", "eski"):
        s = oturum(g(f"resnet50_{ad}.onnx"))
        for B in (1, 3, 8):
            xb = torch.randn(B, 3, 224, 224)
            yt = rn(xb).numpy()
            yo = s.run(None, {"girdi": xb.numpy()})[0]
            mutlak = float(np.abs(yt - yo).max())
            goreli = float((np.abs(yt - yo) / (np.abs(yt) + 1e-6)).max())
            maxl = float(np.abs(yt).max())
            print(f"[{ad}] batch={B}: çıktı {yo.shape} | max|fark|={mutlak:.2e} | max göreli={goreli:.2e} | max|logit|={maxl:.2f} | "
                  f"allclose(rtol=1e-3, atol=1e-4)={bool(np.allclose(yt, yo, rtol=1e-3, atol=1e-4))} | argmax eşit={bool((yt.argmax(1) == yo.argmax(1)).all())}")
# dinamik batch dışındaki boyutu değiştirince
try:
    oturum(g("resnet50_dynamo.onnx")).run(None, {"girdi": np.zeros((1, 3, 256, 256), dtype=np.float32)})
    print("256x256 girdi: çalıştı")
except Exception as e:
    print("256x256 girdi (yalnız batch dinamik) ->", type(e).__name__, "|", str(e).replace("\n", " ")[:170])

# gecikme (CPU, tek ölçüm dizisi)
s = oturum(g("resnet50_dynamo.onnx"))
gecikme = {}
for B in (1, 4, 8):
    xb = np.random.randn(B, 3, 224, 224).astype(np.float32)
    s.run(None, {"girdi": xb})
    ts = []
    for _ in range(5):
        t0 = time.perf_counter(); s.run(None, {"girdi": xb}); ts.append((time.perf_counter() - t0) * 1000)
    gecikme[B] = statistics.median(ts)
    print(f"ORT CPU batch={B}: medyan {gecikme[B]:.1f} ms | örnek başına {gecikme[B] / B:.1f} ms (5 ölçüm, 4 iş parçacığı)")

# ---------------------------------------------------------------- 6
print("\n=== 6. Harici veri ve 2 GiB sınırı ===")
m = onnx.load(g("resnet50_dynamo.onnx"))
dis_yol = g("resnet50_dis.onnx")
for f in glob.glob(g("resnet50_dis*")):
    os.remove(f)
onnx.save_model(m, dis_yol, save_as_external_data=True, all_tensors_to_one_file=True,
                location="0012_resnet50_dis.data", size_threshold=1024)
print(f".onnx dosyası: {os.path.getsize(dis_yol) / 1024:.1f} KiB | .data dosyası: {os.path.getsize(g('resnet50_dis.data')) / 2**20:.1f} MiB")
checker.check_model(dis_yol)
yd = oturum(dis_yol).run(None, {"girdi": np.ones((1, 3, 224, 224), dtype=np.float32)})[0]
yi_ = oturum(g("resnet50_dynamo.onnx")).run(None, {"girdi": np.ones((1, 3, 224, 224), dtype=np.float32)})[0]
print("harici veriyle ORT çıktısı gömülü sürümle birebir:", bool(np.array_equal(yd, yi_)))
print(f"protobuf iletisi sınırı 2 GiB = {2**31:,} bayt; ResNet-50 FP32 ağırlığı = {nparam * 4:,} bayt "
      f"(sınırın %{nparam * 4 / 2**31 * 100:.1f}'i); 7 milyar parametre FP16 = {7e9 * 2:,.0f} bayt = {7e9 * 2 / 2**31:.1f} kat")

# ---------------------------------------------------------------- 7
print("\n=== 7. YOLO11n: dinamik batch ve NMS kararı ===")
from ultralytics import YOLO

yolo = YOLO(str(YOLO_AG)).model.float().eval()
yolo.fuse(verbose=False)
for p_ in yolo.parameters():
    p_.requires_grad_(False)
# Detect başlığı çapaları "self.shape != shape" ile önbelleğe alır: bu karşılaştırma batch'i sabitler.
# dynamic=True her çağrıda çapaları yeniden kurar (Ultralytics'in kendi dynamic dışa aktarımı da bunu yapar).
yolo.model[-1].dynamic = True


class YoloSarmal(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.a = a

    def forward(self, x):
        o = self.a(x)
        return o[0] if isinstance(o, (tuple, list)) else o


ys = YoloSarmal(yolo).eval()
gy = torch.randn(2, 3, 640, 640)                    # örnek batch 2: batch=1 örneği 0/1 özelleşmesine yol açabilir
yt = ys(gy)
print("PyTorch çıktısı:", tuple(yt.shape), "= (batch, 4 kutu + 80 sınıf, 8400 çapa)")
t0 = time.perf_counter()
p_y = sessiz(torch.onnx.export, ys, (gy,), dynamo=True, input_names=["goruntu"], output_names=["cikti"],
             dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=16)}})
p_y.save(g("yolo11n.onnx"), external_data=False)
checker.check_model(g("yolo11n.onnx"))
my = onnx.load(g("yolo11n.onnx"))
print(f"YOLO11n ONNX: {time.perf_counter() - t0:.1f} sn | dosya {os.path.getsize(g('yolo11n.onnx')) / 2**20:.1f} MiB | "
      f"düğüm {len(my.graph.node)} | opset {[o.version for o in my.opset_import]}")
print("op dağılımı:", dict(op_say(my).most_common()))
print("çıktı şekli:", [(d.dim_param or d.dim_value) for d in my.graph.output[0].type.tensor_type.shape.dim])
sy = oturum(g("yolo11n.onnx"))
for B in (1, 2):
    xb = torch.randn(B, 3, 640, 640)
    a = ys(xb).detach().numpy()
    b = sy.run(None, {"goruntu": xb.numpy()})[0]
    print(f"batch={B}: {b.shape} | max|fark|={np.abs(a - b).max():.2e} | max|değer|={np.abs(a).max():.1f}")

# gerçek görüntü
from PIL import Image
resim = sorted(COCO.glob("*/*.jpg"))[0]
im = Image.open(resim).convert("RGB").resize((640, 640))
xg = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float().div(255).unsqueeze(0)
with torch.no_grad():
    ref = ys(xg)
ort_out = sy.run(None, {"goruntu": xg.numpy()})[0]
print(f"görüntü {resim.name}: ORT-PyTorch max|fark| = {np.abs(ref.numpy() - ort_out).max():.2e}")

ESIK, IOU, KPS = 0.25, 0.45, 100
kb = torch.tensor([[0., 0., 2., 2.], [1., 1., 3., 3.], [0., 0., 2., 1.]])
print("elle NMS örneği: IoU matrisi (satır 0):", torchvision.ops.box_iou(kb, kb)[0].tolist(),
      "| nms(skor [0,9; 0,8; 0,7], eşik 0,45) tutar:", torchvision.ops.nms(kb, torch.tensor([0.9, 0.8, 0.7]), 0.45).tolist())
# NMS dışarıda: torchvision, çok etiketli (her (kutu, sınıf) çifti aday)
kutu = ref[0, :4].T                                           # (N, 4) xywh
skor = ref[0, 4:]                                             # (80, N)
xyxy = torch.cat([kutu[:, :2] - kutu[:, 2:] / 2, kutu[:, :2] + kutu[:, 2:] / 2], 1)
sinif_i, kutu_i = torch.nonzero(skor > ESIK, as_tuple=True)
tut = torchvision.ops.batched_nms(xyxy[kutu_i], skor[sinif_i, kutu_i], sinif_i, IOU)
tv_set = {(int(sinif_i[k]), int(kutu_i[k])) for k in tut}
print(f"aday (kutu, sınıf) çifti (skor>{ESIK}): {len(sinif_i)} | torchvision batched_nms sonrası: {len(tv_set)}")

# NMS grafikte: graphsurgeon ile Slice + Transpose + NonMaxSuppression ekle
gy_graf = gs.import_onnx(my)
cik = gy_graf.outputs[0]
kes = lambda ad, bas, son: gs.Node(op="Slice", name=ad, inputs=[cik,
        gs.Constant(ad + "_bas", np.array([bas], dtype=np.int64)), gs.Constant(ad + "_son", np.array([son], dtype=np.int64)),
        gs.Constant(ad + "_eks", np.array([1], dtype=np.int64))], outputs=[gs.Variable(ad + "_cikti", dtype=np.float32)])
n_kutu, n_skor = kes("kutu_kes", 0, 4), kes("skor_kes", 4, 84)
n_tr = gs.Node(op="Transpose", name="kutu_devrik", attrs={"perm": [0, 2, 1]}, inputs=[n_kutu.outputs[0]],
               outputs=[gs.Variable("kutular", dtype=np.float32)])
secilen = gs.Variable("secilen", dtype=np.int64, shape=["secilen_sayi", 3])
n_nms = gs.Node(op="NonMaxSuppression", name="nms", attrs={"center_point_box": 1},
                inputs=[n_tr.outputs[0], n_skor.outputs[0],
                        gs.Constant("kps", np.array([KPS], dtype=np.int64)),
                        gs.Constant("iou", np.array([IOU], dtype=np.float32)),
                        gs.Constant("esik", np.array([ESIK], dtype=np.float32))],
                outputs=[secilen])
gy_graf.nodes += [n_kutu, n_skor, n_tr, n_nms]
gy_graf.outputs = [cik, secilen]
gy_graf.cleanup().toposort()
mn = gs.export_onnx(gy_graf)
onnx.save(mn, g("yolo11n_nms.onnx"))
checker.check_model(g("yolo11n_nms.onnx"))
print("NMS'li graf: düğüm", len(my.graph.node), "->", len(mn.graph.node), "| çıktılar:", [o.name for o in mn.graph.output])
sn = oturum(g("yolo11n_nms.onnx"))
_, sec = sn.run(None, {"goruntu": xg.numpy()})
ort_set = {(int(r[1]), int(r[2])) for r in sec}
print(f"graf içi NMS: seçilen {sec.shape} (batch, sınıf, kutu) | torchvision ile küme eşit: {ort_set == tv_set} "
      f"| yalnız ORT'de {len(ort_set - tv_set)}, yalnız torchvision'da {len(tv_set - ort_set)}")
for ad_, xx in (("yalnız rastgele gürültü", torch.randn(1, 3, 640, 640)), ("gerçek görüntü", xg), ("gerçek görüntü + gürültü", torch.cat([xg, torch.randn(1, 3, 640, 640)]))):
    sec_ = sn.run(None, {"goruntu": xx.numpy()})[1]
    print(f"veri bağımlı çıktı boyutu: {ad_}: seçilen {sec_.shape}, batch sütunu sayımı {dict(collections.Counter(sec_[:, 0].tolist()))}")
nms_sinif = collections.Counter(c for c, _ in tv_set)
print("görüntüde bulunan sınıflar (indeks: adet):", dict(sorted(nms_sinif.items())))

# ---------------------------------------------------------------- 8
print("\n=== 8. graphsurgeon: çıkışı değiştir, düğümü sil ===")
gr = gs.import_onnx(onnx.load(g("resnet50_dynamo.onnx")))
logit = gr.outputs[0]
print("önce: çıktılar", [(o.name, o.shape) for o in gr.outputs], "| son düğüm:", logit.inputs[0].op, logit.inputs[0].name)
prob = gs.Variable("olasilik", dtype=np.float32, shape=["batch", 1000])
gr.nodes.append(gs.Node(op="Softmax", name="son_softmax", attrs={"axis": -1}, inputs=[logit], outputs=[prob]))
gr.outputs = [logit, prob]
gr.cleanup().toposort()
mr = gs.export_onnx(gr)
onnx.save(mr, g("resnet50_softmax.onnx"))
checker.check_model(g("resnet50_softmax.onnx"))
ss = oturum(g("resnet50_softmax.onnx"))
xb = torch.randn(4, 3, 224, 224)
lo, pr = ss.run(None, {"girdi": xb.numpy()})
with torch.no_grad():
    pt = torch.softmax(rn(xb), dim=-1).numpy()
print(f"sonra: çıktılar {[o.name for o in mr.graph.output]} | düğüm {len(modeller['dynamo'].graph.node)} -> {len(mr.graph.node)}")
print(f"olasılık toplamı (satır) min/max: {pr.sum(1).min():.6f} / {pr.sum(1).max():.6f} | PyTorch softmax ile max|fark| = {np.abs(pr - pt).max():.2e} "
      f"| argmax eşit: {bool((pr.argmax(1) == pt.argmax(1)).all())}")

# küçük ağdan Relu sil: düğümü atla
ks = gs.import_onnx(onnx.load(elle_yol))
relu = [n for n in ks.nodes if n.op == "Relu"][0]
girdi_t, cikti_t = relu.inputs[0], relu.outputs[0]
for n in ks.nodes:                                   # Relu çıktısını tüketenler artık Relu girdisini tüketsin
    n.inputs = [girdi_t if t is cikti_t else t for t in n.inputs]
relu.outputs.clear()
ks.cleanup().toposort()
mk2 = gs.export_onnx(ks)
checker.check_model(mk2)
onnx.save(mk2, g("kucuk_relusiz.onnx"))
yr = oturum(g("kucuk_relusiz.onnx")).run(None, {"x": X})[0]
dogrusal = (X @ W1 + b1) @ W2 + b2
print("Relu silindi: düğümler", [n.op_type for n in mk2.graph.node], "| ORT:", yr.ravel().tolist(),
      "| elle (Relu'suz):", dogrusal.ravel().tolist())

# ---------------------------------------------------------------- 9
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9})
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=120)
for a, ad, bas in zip(ax, ("dynamo", "eski"), ("dynamo (opset 20)", "eski TorchScript yolu (opset 17)")):
    c = op_say(modeller[ad]).most_common()
    a.barh([k for k, _ in c][::-1], [v for _, v in c][::-1], color="#3b6fb6" if ad == "dynamo" else "#d9822b")
    a.set_title(f"ResNet-50, {bas}\nİki yolun düğüm sayıları: {len(modeller[ad].graph.node)}", fontsize=9)
    a.set_xlabel("düğüm sayısı")
    for i, (k, v) in enumerate(c[::-1]):
        a.text(v, i, f" {v}", va="center", fontsize=8)
    a.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0012_op_dagilimi.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.6, 3.4), dpi=120)
bs = list(gecikme)
ax.bar([str(b) for b in bs], [gecikme[b] for b in bs], color="#3b6fb6", label="toplam gecikme")
ax2 = ax.twinx()
ax2.plot([str(b) for b in bs], [gecikme[b] / b for b in bs], "o-", color="#d9822b", label="örnek başına")
ax.set_xlabel("batch (aynı ONNX dosyası, dinamik eksen)")
ax.set_ylabel("ms (medyan)")
ax2.set_ylabel("ms / örnek")
ax.set_title("ResNet-50, ONNX Runtime CPU", fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0012_batch_gecikme.png")
plt.close(fig)
print("\nşekiller yazıldı: 0012_op_dagilimi.png, 0012_batch_gecikme.png")
