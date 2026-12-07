"""Ders 0021 — Triton Inference Server ile model sunumu.

Triton sunucusu bu makinede yok (Docker yok). Bu betik:
  1. Elle örnek: kapalı döngü (eşzamanlılık C) için dinamik batch sayıları.
  2. Model deposu kurar (ONNX Runtime modeli, TensorRT planı, Python arka uçlu ön/son işleme, topluluk),
     config.pbtxt dosyalarını okuyup ONNX/TensorRT ile tutarlılığını denetler (küçük pbtxt çözücü).
  3. t(B): ONNX Runtime CUDA ve TensorRT planı, aynı YOLO11n.
  4. Örnek grubu (instance_group): 1 ve 2 ONNX Runtime oturumu aynı GPU'da eşzamanlı.
  5. Topluluk DAG'ı (ön işleme -> YOLO -> son işleme) süreç içinde çalıştırılır; aşama süreleri.
  6. İstemci yükü: JSON ile ikili gönderim boyutu ve süresi; gRPC istemci metni (çalıştırılmadı).
  7. perf_analyzer eşdeğeri: kapalı döngü eşzamanlılık taraması, canlı (GPU) ve benzetim; Prometheus sayaçları.
  8. LitServe kuralı (kaynak koddan) ile Triton kuralının açık döngüde benzetimle karşılaştırması.
  9. Şekiller.
Triton ve LitServe sunucusu çalıştırılmadı; çalıştırılmayan her şey çıktıda öyle işaretlidir.
Çalıştırma (cwd = ml-yol-haritasi):
  asama-8/.venv-gpu/Scripts/python.exe -X utf8 araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe -X utf8 asama-8/kod/0021_triton_model_sunumu.py > asama-8/kod/cikti/0021_cikti.txt
"""
import asyncio
import inspect
import json
import re
import shutil
import sys
import threading
import time
import warnings
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
torch.manual_seed(0)
rng = np.random.default_rng(0)

KOD = Path(__file__).resolve().parent
KOK = KOD.parent                                   # asama-8
CIKTI = KOD / "cikti"
GECICI = KOK / ".denetim" / "0021_yap"
DEPO = GECICI / "model_repo"
ONNX_KAYNAK = KOK / ".denetim" / "0020_yolo11n.onnx"      # Ders 0020 dışa aktarması (B, H, W dinamik)
RESIM = KOK / ".venv-gpu/Lib/site-packages/ultralytics/assets/bus.jpg"
GECICI.mkdir(parents=True, exist_ok=True)
CIKTI.mkdir(exist_ok=True)
BMAX = 16
YAZ = print


def pct(x, q):
    return float(np.percentile(x, q))


# ------------------------------------------------------------------ pbtxt çözücü (protobuf metin biçiminin alt kümesi)
def pbtxt_oku(metin):
    """config.pbtxt -> {alan: [değer, ...]}; her alan liste; iç ileti sözlüktür; sıralı sayılar sayıya çevrilir."""
    tok = re.findall(r'"[^"]*"|-?\d+(?:\.\d+)?|[A-Za-z_][A-Za-z_0-9]*|[{}\[\]:,]', re.sub(r"#.*", "", metin))
    konum = [0]

    def deger():
        t = tok[konum[0]]
        if t == "{":
            konum[0] += 1
            m = mesaj("}")
            konum[0] += 1
            return [m]
        if t == "[":
            konum[0] += 1
            cikis = []
            while tok[konum[0]] != "]":
                if tok[konum[0]] == ",":
                    konum[0] += 1
                    continue
                cikis.extend(deger())
            konum[0] += 1
            return cikis
        konum[0] += 1
        if t.startswith('"'):
            return [t[1:-1]]
        if re.fullmatch(r"-?\d+", t):
            return [int(t)]
        return [t]

    def mesaj(bitis):
        d = {}
        while konum[0] < len(tok) and tok[konum[0]] != bitis:
            ad = tok[konum[0]]
            konum[0] += 1
            if tok[konum[0]] == ":":
                konum[0] += 1
            d.setdefault(ad, []).extend(deger())
        return d

    return mesaj(None)


def ilk(d, ad, varsayilan=None):
    return d[ad][0] if ad in d else varsayilan


# ------------------------------------------------------------------ yapılandırma ve ön/son işleme metinleri
CONFIG_ORT = """name: "yolo11n"
backend: "onnxruntime"
max_batch_size: 16
input [ { name: "goruntu"  data_type: TYPE_FP32  dims: [ 3, 640, 640 ] } ]
output [ { name: "cikti"   data_type: TYPE_FP32  dims: [ 84, 8400 ] } ]
instance_group [ { count: 2  kind: KIND_GPU  gpus: [ 0 ] } ]
dynamic_batching { max_queue_delay_microseconds: 2000 }
"""
CONFIG_TRT = """name: "yolo11n_trt"
platform: "tensorrt_plan"
max_batch_size: 16
input [ { name: "goruntu"  data_type: TYPE_FP32  dims: [ 3, 640, 640 ] } ]
output [ { name: "cikti"   data_type: TYPE_FP32  dims: [ 84, 8400 ] } ]
instance_group [ { count: 1  kind: KIND_GPU } ]
dynamic_batching { max_queue_delay_microseconds: 2000 }
"""
CONFIG_ON = """name: "yolo_on"
backend: "python"
max_batch_size: 8
input [ { name: "HAM_JPEG"  data_type: TYPE_UINT8  dims: [ -1 ] } ]
output [
  { name: "GORUNTU_ON"  data_type: TYPE_FP32  dims: [ 3, 640, 640 ] },
  { name: "OLCEK_PAD"   data_type: TYPE_FP32  dims: [ 4 ] }
]
instance_group [ { count: 2  kind: KIND_CPU } ]
"""
CONFIG_SON = """name: "yolo_son"
backend: "python"
max_batch_size: 8
input [
  { name: "CIKTI_HAM"  data_type: TYPE_FP32  dims: [ 84, 8400 ] },
  { name: "OLCEK_PAD"  data_type: TYPE_FP32  dims: [ 4 ] }
]
output [ { name: "TESPIT"  data_type: TYPE_FP32  dims: [ -1, 6 ] } ]
instance_group [ { count: 2  kind: KIND_CPU } ]
"""
CONFIG_HAT = """name: "yolo_hat"
platform: "ensemble"
max_batch_size: 8
input [ { name: "JPEG"  data_type: TYPE_UINT8  dims: [ -1 ] } ]
output [ { name: "TESPIT"  data_type: TYPE_FP32  dims: [ -1, 6 ] } ]
ensemble_scheduling {
  step [
    { model_name: "yolo_on"  model_version: -1
      input_map  { key: "HAM_JPEG"   value: "JPEG" }
      output_map { key: "GORUNTU_ON" value: "goruntu_tensor" }
      output_map { key: "OLCEK_PAD"  value: "olcek_pad" } },
    { model_name: "yolo11n"  model_version: -1
      input_map  { key: "goruntu"    value: "goruntu_tensor" }
      output_map { key: "cikti"      value: "cikti_ham" } },
    { model_name: "yolo_son"  model_version: -1
      input_map  { key: "CIKTI_HAM"  value: "cikti_ham" }
      input_map  { key: "OLCEK_PAD"  value: "olcek_pad" }
      output_map { key: "TESPIT"     value: "TESPIT" } }
  ]
}
"""


def letterbox(img, boy=640):
    """BGR görüntü -> (1x3xboy x boy FP32 RGB 0-1, [oran, pad_x, pad_y, 0]); kenar rengi 114."""
    h, w = img.shape[:2]
    oran = boy / max(h, w)
    nh, nw = round(h * oran), round(w * oran)
    kucuk = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    tuval = np.full((boy, boy, 3), 114, np.uint8)
    py, px = (boy - nh) // 2, (boy - nw) // 2
    tuval[py:py + nh, px:px + nw] = kucuk
    x = tuval[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(x), np.array([oran, px, py, 0], np.float32)


def sonisleme(cikti, olcek_pad, guven=0.25, iou=0.45):
    """(84, 8400) ham çıktı -> (n, 6) [x1, y1, x2, y2, skor, sınıf] özgün görüntü koordinatlarında."""
    kutu = cikti[:4].T
    skor = cikti[4:].max(0)
    sinif = cikti[4:].argmax(0)
    ok = skor > guven
    kutu, skor, sinif = kutu[ok], skor[ok], sinif[ok]
    xy = np.stack([kutu[:, 0] - kutu[:, 2] / 2, kutu[:, 1] - kutu[:, 3] / 2, kutu[:, 2], kutu[:, 3]], 1)
    sec = cv2.dnn.NMSBoxes(xy.tolist(), skor.tolist(), guven, iou)
    sec = np.array(sec, int).reshape(-1)
    oran, px, py = olcek_pad[:3]
    x1 = (xy[sec, 0] - px) / oran
    y1 = (xy[sec, 1] - py) / oran
    x2 = (xy[sec, 0] + xy[sec, 2] - px) / oran
    y2 = (xy[sec, 1] + xy[sec, 3] - py) / oran
    return np.stack([x1, y1, x2, y2, skor[sec], sinif[sec]], 1).astype(np.float32)


MODEL_PY_ON = '''import json
import cv2
import numpy as np
import triton_python_backend_utils as pb_utils

''' + inspect.getsource(letterbox) + '''

class TritonPythonModel:
    def initialize(self, args):
        self.cfg = json.loads(args["model_config"])

    def execute(self, requests):
        yanitlar = []
        for istek in requests:
            jpeg = pb_utils.get_input_tensor_by_name(istek, "HAM_JPEG").as_numpy()   # (n, bayt)
            xs, ops = zip(*[letterbox(cv2.imdecode(j.astype(np.uint8), cv2.IMREAD_COLOR)) for j in jpeg])
            yanitlar.append(pb_utils.InferenceResponse(output_tensors=[
                pb_utils.Tensor("GORUNTU_ON", np.stack(xs)),
                pb_utils.Tensor("OLCEK_PAD", np.stack(ops))]))
        return yanitlar

    def finalize(self):
        pass
'''

MODEL_PY_BLS = '''import numpy as np
import triton_python_backend_utils as pb_utils

class TritonPythonModel:
    def execute(self, requests):
        yanitlar = []
        for istek in requests:
            x = pb_utils.get_input_tensor_by_name(istek, "GORUNTU_ON")
            alt = pb_utils.InferenceRequest(model_name="yolo11n", requested_output_names=["cikti"], inputs=[
                pb_utils.Tensor("goruntu", x.as_numpy())])
            yanit = alt.exec()                                   # iş mantığı betiği: koşula göre başka model çağrılabilir
            if yanit.has_error():
                raise pb_utils.TritonModelException(yanit.error().message())
            cikti = pb_utils.get_output_tensor_by_name(yanit, "cikti")
            yanitlar.append(pb_utils.InferenceResponse(output_tensors=[pb_utils.Tensor("cikti", cikti.as_numpy())]))
        return yanitlar
'''

ISTEMCI_GRPC = '''import numpy as np
import tritonclient.grpc as grpcclient

istemci = grpcclient.InferenceServerClient(url="localhost:8101")           # sunucu --grpc-port 8101 ile açılmış olmalı
x = np.zeros((1, 3, 640, 640), np.float32)
girdi = grpcclient.InferInput("goruntu", list(x.shape), "FP32")
girdi.set_data_from_numpy(x)
sonuc = istemci.infer("yolo11n", [girdi], outputs=[grpcclient.InferRequestedOutput("cikti")])
print(sonuc.as_numpy("cikti").shape)
'''

LITSERVE_METIN = '''import litserve as ls
import numpy as np
import onnxruntime as ort

class YoloAPI(ls.LitAPI):
    def setup(self, device):
        self.sess = ort.InferenceSession("yolo11n.onnx", providers=["CUDAExecutionProvider"])

    def decode_request(self, request):
        return np.asarray(request["goruntu"], np.float32)               # (3, 640, 640)

    def batch(self, inputs):
        return np.stack(inputs)

    def predict(self, x):
        return self.sess.run(None, {"goruntu": x})[0]

    def unbatch(self, output):
        return list(output)

    def encode_response(self, output):
        return {"cikti_sekil": list(output.shape)}

sunucu = ls.LitServer(YoloAPI(max_batch_size=16, batch_timeout=0.002), accelerator="cuda", workers_per_device=2)
sunucu.run(port=8103)
'''

PERF_KOMUT = ("perf_analyzer -m yolo11n -u localhost:8100 -i http --shape goruntu:3,640,640 "
              "--concurrency-range 1:64:2 --percentile=95 -f yolo11n_tarama.csv")
DOCKER_KOMUT = ("docker run --gpus all -p 8100:8000 -p 8101:8001 -p 8102:8002 -v MODEL_DEPO:/models "
                "nvcr.io/nvidia/tritonserver:SURUM-py3 tritonserver --model-repository=/models")


# ------------------------------------------------------------------ 1. elle örnek: kapalı döngü
def simule_kapali(C, bmax, D, tfn, parti=4000):
    """Kapalı döngü, tek örnek: C istemci, her biri yanıtı alınca hemen yeni istek yollar.
    Sunucu boşalınca kuyruk bmax'tan azsa en eski istek D kadar bekletilir (başka varış olamaz:
    bütün istemciler kuyrukta ya da yeni biten batch'te). Döner: (gecikme dizisi, batch boyutları, bitiş)."""
    q = deque([0.0] * C)
    f = 0.0
    gec, boyut = [], []
    for _ in range(parti):
        s = f if len(q) >= bmax else max(f, q[0] + D)
        k = min(bmax, len(q))
        d = s + tfn(k)
        gec.extend(d - q.popleft() for _ in range(k))
        q.extend([d] * k)
        boyut.append(k)
        f = d
    return np.array(gec), np.array(boyut), f


YAZ("=== 1. Elle örnek: kapalı döngü, t(B) = 2 + 0,5 B ms, B_max = 16 ===")
te = lambda k: (2.0 + 0.5 * k) / 1000
YAZ(" C    D ms   batch   gecikme ms   verim istek/s   C/verim (Little) ms")
for C, D in [(4, 0.0), (4, 2.0), (16, 0.0), (32, 0.0), (32, 2.0)]:
    g, b, f = simule_kapali(C, 16, D / 1000, te)
    X = len(g) / f
    YAZ(f"{C:2d}   {D:4.1f}   {b[-1]:5d}   {1000 * g[-1]:10.2f}   {X:13.1f}   {1000 * C / X:19.2f}")
YAZ("elle: C=4, D=0: batch 4, t=4 ms, verim 1000; D=2: döngü 6 ms, verim 666,7; C=32: batch 16, t=10 ms, verim 1600, gecikme C/X = 20 ms")

# ------------------------------------------------------------------ 2. model deposu
YAZ("\n=== 2. Model deposu ve config.pbtxt denetimi ===")
if DEPO.exists():
    shutil.rmtree(DEPO)
for ad, cfg in [("yolo11n", CONFIG_ORT), ("yolo11n_trt", CONFIG_TRT), ("yolo_on", CONFIG_ON),
                ("yolo_son", CONFIG_SON), ("yolo_hat", CONFIG_HAT)]:
    (DEPO / ad / "1").mkdir(parents=True)
    (DEPO / ad / "config.pbtxt").write_text(cfg, encoding="utf-8")
shutil.copy(ONNX_KAYNAK, DEPO / "yolo11n/1/model.onnx")
(DEPO / "yolo_on/1/model.py").write_text(MODEL_PY_ON, encoding="utf-8")
(DEPO / "yolo_son/1/model.py").write_text("# sonisleme() işlevi betikte: kod/0021_triton_model_sunumu.py\n", encoding="utf-8")
(DEPO / "yolo11n/bls_ornek_model.py.txt").write_text(MODEL_PY_BLS, encoding="utf-8")
for ad, metin in [("MODEL_PY_ON", MODEL_PY_ON), ("MODEL_PY_BLS", MODEL_PY_BLS), ("ISTEMCI_GRPC", ISTEMCI_GRPC),
                  ("LITSERVE_METIN", LITSERVE_METIN)]:
    compile(metin, ad, "exec")                     # yalnız sözdizimi; içe aktarma ve çalıştırma yok
YAZ("model_py_on, model_py_bls, istemci_grpc, litserve_metin: sözdizimi geçerli (derlendi; ÇALIŞTIRILMADI)")
YAZ("depo düzeni:")
for p in sorted(DEPO.rglob("*")):
    if p.is_file() or p.name == "1":
        YAZ("  " + str(p.relative_to(DEPO)).replace("\\", "/") + ("/" if p.is_dir() else f"  ({p.stat().st_size} bayt)"))

TIP = {"TYPE_FP32": 1, "TYPE_UINT8": 2}                       # onnx TensorProto kodları
m = onnx.load(str(DEPO / "yolo11n/1/model.onnx"))
g_in, g_out = m.graph.input[0], m.graph.output[0]


def onnx_sekil(vi):
    return [d.dim_value if d.dim_value else (d.dim_param or "?") for d in vi.type.tensor_type.shape.dim]


YAZ(f"ONNX girdi {g_in.name} {onnx_sekil(g_in)} tip {g_in.type.tensor_type.elem_type}; çıktı {g_out.name} {onnx_sekil(g_out)}")
cfg = pbtxt_oku(CONFIG_ORT)
mb = ilk(cfg, "max_batch_size")
gi, go = cfg["input"][0], cfg["output"][0]
tam_girdi = [-1] + gi["dims"] if mb > 0 else gi["dims"]
YAZ(f"config: max_batch_size={mb}, girdi {ilk(gi, 'name')} dims={gi['dims']} -> tam şekil {tam_girdi}")
hatalar = []
if ilk(gi, "name") != g_in.name or ilk(go, "name") != g_out.name:
    hatalar.append("ad uyuşmuyor")
if TIP[ilk(gi, "data_type")] != g_in.type.tensor_type.elem_type:
    hatalar.append("girdi veri tipi uyuşmuyor")
og = onnx_sekil(g_in)
if len(og) != len(tam_girdi) or any(isinstance(o, int) and o != c for o, c in zip(og, tam_girdi) if c != -1):
    hatalar.append(f"girdi şekli uyuşmuyor {og} / {tam_girdi}")
if mb > 0 and isinstance(og[0], int):
    hatalar.append("max_batch_size > 0 ama ONNX batch ekseni sabit")
YAZ("config.pbtxt - ONNX tutarlılığı:", "TAMAM" if not hatalar else hatalar)
ig = cfg["instance_group"][0]
dyn = cfg["dynamic_batching"][0]
YAZ(f"örnek grubu: count={ilk(ig, 'count')} kind={ilk(ig, 'kind')}; dynamic_batching: max_queue_delay_microseconds={ilk(dyn, 'max_queue_delay_microseconds')} "
    f"-> D = {ilk(dyn, 'max_queue_delay_microseconds') / 1000:.1f} ms; preferred_batch_size yok")
bozuk = CONFIG_ORT.replace("dims: [ 3, 640, 640 ]", "dims: [ 1, 3, 640, 640 ]", 1)
og2 = pbtxt_oku(bozuk)["input"][0]["dims"]
YAZ(f"sınama: dims'e batch ekseni de yazılırsa tam şekil {[-1] + og2}, ONNX {og}: uyuşmaz (betiğin denetimi yakalar; Triton'un tepkisi denenmedi)")

# ------------------------------------------------------------------ ONNX Runtime ve TensorRT yardımcıları
GIRDI = torch.randn(32, 3, 640, 640, device="cuda")
ADI, CADI = g_in.name, g_out.name


def yeni_oturum():
    return ort.InferenceSession(str(DEPO / "yolo11n/1/model.onnx"), providers=[("CUDAExecutionProvider", {
        "gpu_mem_limit": 2 * 2**30, "cudnn_conv_algo_search": "HEURISTIC"})])


def calistir(sess, x):
    io_ = sess.io_binding()
    io_.bind_input(ADI, "cuda", 0, np.float32, tuple(x.shape), x.data_ptr())
    io_.bind_output(CADI, "cuda", 0)
    sess.run_with_iobinding(io_)


def olc(fn, B, n=60):
    for _ in range(5):
        fn(B)
    s = []
    for _ in range(n):
        a = time.perf_counter()
        fn(B)
        s.append(time.perf_counter() - a)
    return np.array(s)


SESS = yeni_oturum()
for k_ in range(1, BMAX + 1):                       # her batch boyutunu ısıt
    for _ in range(2):
        calistir(SESS, GIRDI[:k_])

# ------------------------------------------------------------------ 3. t(B): ONNX Runtime ve TensorRT
YAZ("\n=== 3. t(B): ONNX Runtime CUDA ve TensorRT planı (YOLO11n, 640x640, FP32) ===")
YAZ("ort", ort.__version__, "| torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))
BLER = [1, 2, 4, 8, 12, 16]
t_ort = {B: olc(lambda b: calistir(SESS, GIRDI[:b].contiguous()), B) for B in BLER}
t_trt, trt_not = {}, ""
try:
    import tensorrt as trt

    class G(trt.ILogger):
        def __init__(self):
            trt.ILogger.__init__(self)

        def log(self, severity, msg):
            pass

    L = G()
    bld = trt.Builder(L)
    net = bld.create_network(0)
    pr = trt.OnnxParser(net, L)
    assert pr.parse_from_file(str(DEPO / "yolo11n/1/model.onnx")), [pr.get_error(i).desc() for i in range(pr.num_errors)]
    c = bld.create_builder_config()
    c.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    p = bld.create_optimization_profile()
    p.set_shape(ADI, (1, 3, 640, 640), (8, 3, 640, 640), (BMAX, 3, 640, 640))
    c.add_optimization_profile(p)
    a = time.perf_counter()
    plan = bld.build_serialized_network(net, c)
    sure_derle = time.perf_counter() - a
    (DEPO / "yolo11n_trt/1/model.plan").write_bytes(bytes(plan))
    eng = trt.Runtime(L).deserialize_cuda_engine(bytes(plan))
    ctx = eng.create_execution_context()
    akis = torch.cuda.Stream()
    ad_in = [eng.get_tensor_name(i) for i in range(eng.num_io_tensors) if eng.get_tensor_mode(eng.get_tensor_name(i)) == trt.TensorIOMode.INPUT][0]
    ad_out = [eng.get_tensor_name(i) for i in range(eng.num_io_tensors) if eng.get_tensor_mode(eng.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT][0]
    pmin, popt, pmax = eng.get_tensor_profile_shape(ad_in, 0)
    YAZ(f"TensorRT {trt.__version__}: plan {len(bytes(plan)) / 2**20:.1f} MiB, derleme {sure_derle:.0f} s, girdi {ad_in}, çıktı {ad_out}, profil min/opt/max = {tuple(pmin)} / {tuple(popt)} / {tuple(pmax)}")
    Y = {B: torch.empty((B, 84, 8400), device="cuda") for B in BLER}

    def trt_calistir(B):
        ctx.set_input_shape(ad_in, (B, 3, 640, 640))
        ctx.set_tensor_address(ad_in, GIRDI.data_ptr())
        ctx.set_tensor_address(ad_out, Y[B].data_ptr())
        assert ctx.execute_async_v3(akis.cuda_stream)
        akis.synchronize()

    t_trt = {B: olc(trt_calistir, B) for B in BLER}
    # config.pbtxt - plan tutarlılığı
    cfg_t = pbtxt_oku(CONFIG_TRT)
    ok_t = (ilk(cfg_t["input"][0], "name") == ad_in and ilk(cfg_t["output"][0], "name") == ad_out
            and ilk(cfg_t, "max_batch_size") <= pmax[0] and ilk(cfg_t, "platform") == "tensorrt_plan")
    YAZ("config.pbtxt (tensorrt_plan) - plan tutarlılığı (ad, max_batch_size <= profil üst sınırı):", "TAMAM" if ok_t else "UYUŞMUYOR")
except Exception as e:
    trt_not = f"{type(e).__name__}: {str(e)[:200]}"
    YAZ("TensorRT adımı başarısız:", trt_not)
YAZ(" B   ORT medyan ms   ORT p95 ms   ORT verim   TRT medyan ms   TRT p95 ms   TRT verim   TRT/ORT süre")
for B in BLER:
    o = t_ort[B]
    if t_trt:
        r = t_trt[B]
        YAZ(f"{B:2d}   {1000 * np.median(o):12.3f}   {1000 * pct(o, 95):10.3f}   {B / np.median(o):9.1f}   "
            f"{1000 * np.median(r):13.3f}   {1000 * pct(r, 95):10.3f}   {B / np.median(r):9.1f}   {np.median(r) / np.median(o):12.2f}")
    else:
        YAZ(f"{B:2d}   {1000 * np.median(o):12.3f}   {1000 * pct(o, 95):10.3f}   {B / np.median(o):9.1f}")
Bs = np.array(BLER, float)
Ts = np.array([np.median(t_ort[b]) for b in BLER])


def tfn(k):
    return float(np.interp(k, Bs, Ts))


# ------------------------------------------------------------------ 4. örnek grubu
YAZ("\n=== 4. Örnek grubu: aynı GPU'da 1 ve 2 ONNX Runtime oturumu (Triton instance_group count) ===")


def esz_verim(B, n_ornek, sure=2.0):
    oturum = [yeni_oturum() for _ in range(n_ornek)]
    x = GIRDI[:B].contiguous()
    for s in oturum:
        for _ in range(5):
            calistir(s, x)
    sayac = [0] * n_ornek
    dur = threading.Event()

    def is_(j):
        while not dur.is_set():
            calistir(oturum[j], x)
            sayac[j] += 1

    ipler = [threading.Thread(target=is_, args=(j,)) for j in range(n_ornek)]
    a = time.perf_counter()
    for t in ipler:
        t.start()
    time.sleep(sure)
    dur.set()
    for t in ipler:
        t.join()
    gecen = time.perf_counter() - a
    return sum(sayac) * B / gecen, [1000 * gecen / max(s, 1) for s in sayac]


YAZ(" B   1 örnek istek/s   2 örnek istek/s   oran   2 örnekte örnek başına batch süresi ms")
inst_sonuc = {}
for B in (1, 4, 8, 16):
    v1, _ = esz_verim(B, 1)
    v2, ms2 = esz_verim(B, 2)
    inst_sonuc[B] = (v1, v2)
    YAZ(f"{B:2d}   {v1:15.1f}   {v2:16.1f}   {v2 / v1:4.2f}   {ms2[0]:.2f} ve {ms2[1]:.2f}")

# ------------------------------------------------------------------ 5. topluluk DAG'ı (süreç içi)
YAZ("\n=== 5. Topluluk (ensemble): DAG denetimi ve süreç içi çalıştırma ===")
hat = pbtxt_oku(CONFIG_HAT)
adimlar = hat["ensemble_scheduling"][0]["step"]
modeller = {ad: pbtxt_oku((DEPO / ad / "config.pbtxt").read_text(encoding="utf-8")) for ad in ("yolo_on", "yolo11n", "yolo_son")}
hat_girdi = {ilk(g, "name") for g in hat["input"]}
hat_cikti = {ilk(g, "name") for g in hat["output"]}
hatalar2 = []
for a_ in adimlar:
    cfg_m = modeller[ilk(a_, "model_name")]
    m_in = {ilk(g, "name") for g in cfg_m["input"]}
    m_out = {ilk(g, "name") for g in cfg_m["output"]}
    if {ilk(i, "key") for i in a_.get("input_map", [])} != m_in:
        hatalar2.append(f"{ilk(a_, 'model_name')}: girdi anahtarları model girdileriyle uyuşmuyor")
    if not {ilk(i, "key") for i in a_.get("output_map", [])} <= m_out:
        hatalar2.append(f"{ilk(a_, 'model_name')}: çıktı anahtarı modelde yok")
hazir = set(hat_girdi)
sira, kalan = [], list(adimlar)
while kalan:
    uygun = [a_ for a_ in kalan if {ilk(i, "value") for i in a_["input_map"]} <= hazir]
    if not uygun:
        hatalar2.append("döngü ya da bağlanmamış tensör")
        break
    for a_ in uygun:
        sira.append(ilk(a_, "model_name"))
        hazir |= {ilk(i, "value") for i in a_["output_map"]}
        kalan.remove(a_)
if not hat_cikti <= hazir:
    hatalar2.append("topluluk çıktısı üretilmiyor")
YAZ("topluluk adımları, topolojik sıra:", " -> ".join(sira), "| denetim:", "TAMAM" if not hatalar2 else hatalar2)

jpeg = np.frombuffer(RESIM.read_bytes(), np.uint8)
SESS2 = SESS


def f_on(d):
    x, op = letterbox(cv2.imdecode(d["HAM_JPEG"], cv2.IMREAD_COLOR))
    return {"GORUNTU_ON": x[None], "OLCEK_PAD": op}


def f_yolo(d):
    x = torch.from_numpy(d["goruntu"]).cuda()
    return {"cikti": ort_cikti(SESS2, x)}


def ort_cikti(sess, x):
    return sess.run([CADI], {ADI: x.cpu().numpy()})[0]


def f_son(d):
    return {"TESPIT": sonisleme(d["CIKTI_HAM"][0], d["OLCEK_PAD"])}


KAYIT = {"yolo_on": f_on, "yolo11n": f_yolo, "yolo_son": f_son}


def hat_calistir(jpeg_bayt, sure=None):
    tens = {"JPEG": jpeg_bayt}
    for ad in sira:
        a_ = next(s for s in adimlar if ilk(s, "model_name") == ad)
        girdi = {ilk(i, "key"): tens[ilk(i, "value")] for i in a_["input_map"]}
        t = time.perf_counter()
        cikis = KAYIT[ad](girdi)
        if sure is not None:
            sure[ad] = sure.get(ad, []) + [time.perf_counter() - t]
        for i in a_["output_map"]:
            tens[ilk(i, "value")] = cikis[ilk(i, "key")]
    return tens["TESPIT"]


for _ in range(3):
    hat_calistir(jpeg)
sureler = {}
for _ in range(30):
    det = hat_calistir(jpeg, sureler)
x_dogrudan, op = letterbox(cv2.imdecode(jpeg, cv2.IMREAD_COLOR))
ham = ort_cikti(SESS, torch.from_numpy(x_dogrudan[None]).cuda())
det2 = sonisleme(ham[0], op)
YAZ(f"bus.jpg: topluluk çıktısı {det.shape}, doğrudan çağrı {det2.shape}, aynı mı: {np.array_equal(det, det2)}")
sinif_say = {int(c): int((det[:, 5] == c).sum()) for c in np.unique(det[:, 5])}
YAZ(f"algılanan sınıf kimlikleri ve sayıları (COCO: 0 kişi, 5 otobüs): {sinif_say}; en yüksek skor {det[:, 4].max():.3f}")
for ad in sira:
    YAZ(f"  aşama {ad:9s}: medyan {1000 * np.median(sureler[ad]):7.3f} ms   p95 {1000 * pct(sureler[ad], 95):7.3f} ms")
tum = np.sum([sureler[a_] for a_ in sira], 0)
YAZ(f"  toplam (aşamalar toplamı): medyan {1000 * np.median(tum):.3f} ms, p95 {1000 * pct(tum, 95):.3f} ms; ön + son işleme payı {100 * (1 - np.median(sureler['yolo11n']) / np.median(tum)):.1f} %")
YAZ("not: ölçüm süreç içi, B=1; Triton'da her aşama arasında tensör aktarımı ve zamanlayıcı ek süre koyar (ölçülmedi).")

# ------------------------------------------------------------------ 6. istemci yükü
YAZ("\n=== 6. İstemci: yük boyutu ve kopya maliyeti (B=1, 3x640x640 FP32) ===")
x1 = GIRDI[:1].cpu().numpy()
bayt = x1.nbytes
YAZ(f"ikili yük: {bayt} bayt = 3 x 640 x 640 x 4 = {3 * 640 * 640 * 4}")
ts, js = [], []
for _ in range(3):
    a = time.perf_counter()
    s = json.dumps(x1.tolist())
    ts.append(time.perf_counter() - a)
YAZ(f"JSON metni: {len(s)} bayt ({len(s) / bayt:.2f} kat); json.dumps(tolist) medyan {1000 * np.median(ts):.1f} ms")
tb, tk = [], []
for _ in range(50):
    a = time.perf_counter()
    b_ = x1.tobytes()
    tb.append(time.perf_counter() - a)
    a = time.perf_counter()
    y_ = np.copy(x1)
    tk.append(time.perf_counter() - a)
YAZ(f"ikili: tobytes medyan {1000 * np.median(tb):.3f} ms; bellekte kopya (np.copy) medyan {1000 * np.median(tk):.3f} ms")
YAZ(f"istemci tarafı JSON/ikili süre oranı: {np.median(ts) / np.median(tb):.0f}")
YAZ("gRPC istemcisi (tritonclient.grpc) ve sunucu başlatma komutu metin olarak derste; Triton ve tritonclient bu makinede yok: ÇALIŞTIRILMADI.")

# ------------------------------------------------------------------ 7. kapalı döngü tarama
YAZ("\n=== 7. Eşzamanlılık taraması (perf_analyzer eşdeğeri): kapalı döngü, B_max = 16 ===")
YAZ("perf_analyzer komutu (ÇALIŞTIRILMADI):", PERF_KOMUT)
sys.setswitchinterval(1e-4)


async def canli_kapali(C, bmax, D, n_ornek, sure=2.0, atla=0.4):
    oturum = [SESS] + [yeni_oturum() for _ in range(n_ornek - 1)]
    for s in oturum[1:]:
        for k_ in (1, 4, 8, 16):
            calistir(s, GIRDI[:k_])
    yur = asyncio.get_running_loop()
    bekleyen = []
    kayit = []                                     # (gelis, batch_basi, bitis, k, hesap)
    bas = time.perf_counter()
    bitis = bas + sure
    aktif = [C]

    async def istemci():
        while time.perf_counter() < bitis:
            f = yur.create_future()
            bekleyen.append((time.perf_counter(), f))
            await f
        aktif[0] -= 1

    def hesapla(s, k):
        a = time.perf_counter()
        calistir(s, GIRDI[:k])
        return time.perf_counter() - a

    async def isci(j):
        while True:
            while True:
                n = len(bekleyen)
                if aktif[0] == 0 and n == 0:
                    return
                if n >= bmax or (n > 0 and time.perf_counter() >= bekleyen[0][0] + D):
                    break
                await asyncio.sleep(0)
            grup = bekleyen[:bmax]
            del bekleyen[:bmax]
            ta = time.perf_counter()
            ic = await yur.run_in_executor(None, hesapla, oturum[j], len(grup))
            tb_ = time.perf_counter()
            for t_g, f in grup:
                kayit.append((t_g, ta, tb_, len(grup), ic))
                f.set_result(None)

    await asyncio.gather(*[istemci() for _ in range(C)], *[isci(j) for j in range(n_ornek)])
    k = np.array(kayit)
    k = k[k[:, 0] >= bas + atla]
    pencere = bitis - (bas + atla)
    return k, pencere


def ozet(k, pencere):
    gec = k[:, 2] - k[:, 0]
    return dict(p50=1000 * pct(gec, 50), p95=1000 * pct(gec, 95), verim=len(k) / pencere,
                ort_batch=float(np.mean(k[:, 3])), kuyruk=float(np.mean(k[:, 1] - k[:, 0])),
                hesap=float(np.mean(k[:, 4])), n=len(k), batch_say=len(set(k[:, 1])))


CS = [1, 2, 4, 8, 16, 32, 64]
AYAR = [("Triton kuralı, D=0, 1 örnek", 0.0, 1), ("Triton kuralı, D=2 ms, 1 örnek", 2e-3, 1), ("Triton kuralı, D=0, 2 örnek", 0.0, 2)]
canli = {}
sim = {}
ornek_k = None
YAZ("                              C |  canlı p50  p95 ms  istek/s  ort.batch  kuyruk/toplam |  benzetim p50  p95 ms  istek/s  ort.batch")
for ad, D, ni in AYAR:
    YAZ(f"-- {ad}")
    for C in CS:
        k, pen = asyncio.run(canli_kapali(C, BMAX, D, ni))
        o = ozet(k, pen)
        canli[(ad, C)] = o
        if ni == 1:
            gs, bs, f = simule_kapali(C, BMAX, D, tfn, 6000)
            sim[(ad, C)] = dict(p50=1000 * pct(gs, 50), p95=1000 * pct(gs, 95), verim=len(gs) / f, ort_batch=float(np.mean(bs)))
            s_ = sim[(ad, C)]
            ss = f"{s_['p50']:13.2f}  {s_['p95']:6.2f}  {s_['verim']:7.1f}  {s_['ort_batch']:9.2f}"
        else:
            ss = "      (benzetim yalnız 1 örnek)"
        YAZ(f"{'':28s}{C:3d} | {o['p50']:10.2f}  {o['p95']:6.2f}  {o['verim']:7.1f}  {o['ort_batch']:9.2f}  {o['kuyruk'] / (o['kuyruk'] + o['hesap']):13.3f} | {ss}")
        if ni == 1 and D == 2e-3 and C == 8:
            ornek_k = (k, pen)

k, pen = ornek_k
YAZ("\nPrometheus metin biçimi, canlı koşunun (D=2 ms, C=8) sayaçlarından üretildi; adlar Triton belgesindeki adlardır, değerler bu betiğin sayaçlarıdır (Triton ÇALIŞTIRILMADI):")
YAZ(f'nv_inference_count{{model="yolo11n",version="1"}} {len(k)}')
YAZ(f'nv_inference_exec_count{{model="yolo11n",version="1"}} {len(set(k[:, 1]))}')
YAZ(f'nv_inference_queue_duration_us{{model="yolo11n",version="1"}} {int(1e6 * np.sum(k[:, 1] - k[:, 0]))}')
YAZ(f'nv_inference_compute_infer_duration_us{{model="yolo11n",version="1"}} {int(1e6 * np.sum(k[:, 4]))}')
YAZ(f"türetilen: istek başına kuyruk {1000 * np.mean(k[:, 1] - k[:, 0]):.2f} ms, hesap {1000 * np.mean(k[:, 4]):.2f} ms; ortalama batch = inference_count / exec_count = {len(k) / len(set(k[:, 1])):.2f}")

# ------------------------------------------------------------------ 8. LitServe kuralı ve Triton kuralı (açık döngü, benzetim)
YAZ("\n=== 8. Bekleme kuralı: Triton ve LitServe 0.2.19 (açık döngü, Poisson, benzetim) ===")
YAZ("LitServe 0.2.19 paketi indirildi, kaynak okundu (litserve/loops/base.py, collate_requests); sunucu ÇALIŞTIRILMADI (zmq yok, yerel sunucu açılmadı).")
YAZ("kural farkı: Triton, bekleme süresini EN ESKİ İSTEĞİN varışından sayar; LitServe, toplama döngüsüne GİRİŞTEN sayar ve süre dolana dek (ya da batch dolana dek) toplar.")


def simule_acik(arr, bmax, D, tfn, kural):
    n = len(arr)
    bitis = np.empty(n)
    bas, f = 0, 0.0
    while bas < n:
        a0 = arr[bas]
        dolu = arr[bas + bmax - 1] if bas + bmax - 1 < n else np.inf
        if kural == "triton":
            s = max(f, a0) if D == 0 else max(f, min(dolu, a0 + D))
            s = max(s, a0)
        else:                                          # litserve: pencere f'de açılır, D'lik dilimlerle ilerler
            if D == 0:
                s = max(f, a0)
            else:
                kapan = f + D * max(1, int(np.ceil((a0 - f) / D - 1e-12)))
                s = max(f, min(dolu, kapan))
        k = min(bmax, np.searchsorted(arr, s, side="right") - bas)
        d = s + tfn(k)
        bitis[bas:bas + k] = d
        bas += k
        f = d
    return bitis - arr


t1 = tfn(1)
YAZ(f"t(1) = {1000 * t1:.2f} ms; lambda = kat x 1/t(1); D = 2 ms; B_max = 16; 40000 istek")
YAZ("kat   kural      p50 ms   p95 ms   ortalama ms")
acik = {}
for kat in (0.1, 0.3, 0.6, 1.2):
    arr = np.cumsum(rng.exponential(t1 / kat, 40000))
    for kural, D in (("triton", 0.0), ("triton", 2e-3), ("litserve", 2e-3)):
        gg = 1000 * simule_acik(arr, BMAX, D, tfn, kural)
        acik[(kat, kural, D)] = (pct(gg, 50), pct(gg, 95), gg.mean())
        YAZ(f"{kat:3.1f}   {kural:8s} D={1000 * D:.0f}  {pct(gg, 50):7.2f}  {pct(gg, 95):7.2f}  {gg.mean():10.2f}")
YAZ("not: yalnız benzetim; iki kuralın canlı ölçümü yok (LitServe sunucusu çalıştırılmadı).")

# ------------------------------------------------------------------ 9. şekiller
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for (ad, D, ni), ren in zip(AYAR, ("C0", "C1", "C2")):
    ax[0].plot(CS, [canli[(ad, C)]["p95"] for C in CS], "o-", color=ren, label=ad)
    ax[1].plot(CS, [canli[(ad, C)]["verim"] for C in CS], "o-", color=ren, label=ad)
    if ni == 1:
        ax[0].plot(CS, [sim[(ad, C)]["p95"] for C in CS], "--", color=ren, alpha=.6)
        ax[1].plot(CS, [sim[(ad, C)]["verim"] for C in CS], "--", color=ren, alpha=.6)
for a in ax[:2]:
    a.set_xscale("log", base=2)
    a.set_xlabel("eşzamanlılık C")
    a.grid(alpha=.3)
ax[0].set_yscale("log")
ax[0].set_ylabel("p95 gecikme (ms)")
ax[1].set_ylabel("verim (istek/s)")
ax[0].set_title("çizgi: canlı, kesikli: benzetim")
ax[0].legend(fontsize=7)
ax[2].plot(BLER, [1000 * np.median(t_ort[b]) for b in BLER], "o-", label="ONNX Runtime CUDA")
if t_trt:
    ax[2].plot(BLER, [1000 * np.median(t_trt[b]) for b in BLER], "s-", label="TensorRT planı")
ax[2].set_xlabel("batch B")
ax[2].set_ylabel("medyan t(B) (ms)")
ax[2].grid(alpha=.3)
ax[2].legend()
fig.tight_layout()
fig.savefig(CIKTI / "0021_es_zamanli.png", dpi=110)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
bb = list(inst_sonuc)
x = np.arange(len(bb))
ax[0].bar(x - .2, [inst_sonuc[b][0] for b in bb], .4, label="1 örnek")
ax[0].bar(x + .2, [inst_sonuc[b][1] for b in bb], .4, label="2 örnek")
ax[0].set_xticks(x, [f"B={b}" for b in bb])
ax[0].set_ylabel("istek/s")
ax[0].legend()
ax[0].set_title("örnek grubu")
adlar = [a_ for a_ in sira]
ax[1].bar(adlar, [1000 * np.median(sureler[a_]) for a_ in adlar])
ax[1].set_ylabel("medyan süre (ms)")
ax[1].set_title("topluluk aşamaları (B=1)")
fig.tight_layout()
fig.savefig(CIKTI / "0021_ornek_grubu.png", dpi=110)
plt.close(fig)
YAZ("\nPNG: 0021_es_zamanli.png 0021_ornek_grubu.png")
YAZ(f"GPU bellek: torch tepe {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (ORT ve TensorRT kendi havuzlarını ayrıca kullanır)")
