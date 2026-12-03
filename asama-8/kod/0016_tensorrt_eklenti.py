"""Ders 0016 — TensorRT eklentisi yazmak: anchor-free kutu çözme (Python eklentisi + CuPy çekirdeği).

Aşamalar (--asama):
  elle  : tek bir çıpanın çözümü, seviye kaydırmaları, çalışma alanı ve grid sayısı (CPU)
  kayit : kurulu TensorRT'nin eklenti arayüzü, hazır eklenti kayıt defteri (EfficientNMS) (CPU)
  gpu1  : IPluginV3 (elle) ve tensorrt.plugin (QDP) eklentileri; ONNX özel düğüm; motor derleme;
          PyTorch ile sayısal karşılaştırma; serileştirme; gecikme (GPU)
  yukle : serileştirilmiş motoru YENİ süreçte yükle (GPU); creator kayıtlı / kayıtsız
  sekil : şekiller (CPU)

`trtexec` ve `nvcc` bu makinede yok. Çekirdekler CuPy RawModule (NVRTC) ile derlenir; eklenti Python'da
yazılır: elle IPluginV3 (IPluginV3OneCore/OneBuild/OneRuntime + IPluginCreatorV3One) ve tensorrt.plugin (QDP).
Plana eklentinin KODU girmez; yalnız adı, alan adı, sürümü ve get_fields_to_serialize alanları girer.
Planı yükleyen süreç aynı creator'ı kayıt defterine eklemelidir (Bölüm Y).

Çalıştırma (cwd = asama-8):
  PY=.venv-gpu/Scripts/python.exe
  $PY -X utf8 kod/0016_tensorrt_eklenti.py --asama elle  > kod/cikti/0016_cikti.txt
  $PY -X utf8 kod/0016_tensorrt_eklenti.py --asama kayit >> kod/cikti/0016_cikti.txt
  python ../araclar/gpu_calistir.py $PY -X utf8 kod/0016_tensorrt_eklenti.py --asama gpu1  >> kod/cikti/0016_cikti.txt
  python ../araclar/gpu_calistir.py $PY -X utf8 kod/0016_tensorrt_eklenti.py --asama yukle >> kod/cikti/0016_cikti.txt
  $PY -X utf8 kod/0016_tensorrt_eklenti.py --asama sekil
"""
import argparse
import contextlib
import io
import json
import os
import statistics
import sys
import time
import warnings
from pathlib import Path
from typing import Tuple

import numpy as np

KOD = Path(__file__).resolve().parent
KOK = KOD.parent                                   # asama-8
CIKTI = KOD / "cikti"
GECICI = KOK / ".denetim"
GECICI.mkdir(exist_ok=True)
CIKTI.mkdir(exist_ok=True)
os.environ.setdefault("CUDA_PATH", str(KOK / ".venv-gpu/Lib/site-packages/nvidia/cu13"))
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--asama", choices=["elle", "kayit", "gpu1", "yukle", "sekil"], required=True)
ARG = ap.parse_args()
SONUC = GECICI / "0016_sonuc.json"

IMG = 640                                          # girdi çözünürlüğü
STRIDES = [8, 16, 32]                              # üç seviye
NC = 80                                            # sınıf sayısı
GRID = [IMG // s for s in STRIDES]                 # 80, 40, 20
N = sum(g * g for g in GRID)                       # 6400 + 1600 + 400 = 8400
PROFIL = (1, 4, 8)                                 # min, opt, max batch
NS, OP_AD = "iyex", "IyexBoxDecode"                # eklenti alan adı ve operatör adı


def baslik(no, metin):
    print(f"\n=== {no}. {metin} ===")


def kaydet(anahtar, deger):
    d = json.loads(SONUC.read_text()) if SONUC.exists() else {}
    d[anahtar] = deger
    SONUC.write_text(json.dumps(d))


def oku():
    return json.loads(SONUC.read_text())


# ----------------------------------------------------------------------------------------------
# Çıpa tablosu ve PyTorch/NumPy karşılığı (referans). Çekirdek bu hesabı birebir yapar.
# ----------------------------------------------------------------------------------------------
def cipa_tablosu(img=IMG, strides=STRIDES):
    """(N,3): çıpa merkezi gx+0,5, gy+0,5 (ızgara birimi) ve adım. Sıra: seviye seviye, her seviyede satır satır."""
    satir = []
    for s in strides:
        g = img // s
        for gy in range(g):
            for gx in range(g):
                satir.append((gx + 0.5, gy + 0.5, float(s)))
    return np.array(satir, dtype=np.float32)


def ref_coz(dist, cls, tab):
    """PyTorch referansı. dist (B,N,4) = l,t,r,b (ızgara birimi); cls (B,N,C) logit; tab (N,3)."""
    import torch
    a = tab[:, :2].unsqueeze(0)
    s = tab[:, 2:3].unsqueeze(0)
    x1y1 = (a - dist[..., :2]) * s
    x2y2 = (a + dist[..., 2:]) * s
    kutu = torch.cat([x1y1, x2y2], dim=-1)
    m, k = cls.max(dim=-1)
    return kutu, torch.sigmoid(m), k.to(torch.int32)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ----------------------------------------------------------------------------------------------
# Bölüm E: elle örnek (CPU)
# ----------------------------------------------------------------------------------------------
def elle():
    baslik("E1", "seviye kaydırmaları ve çıpa sayısı")
    ofs = np.cumsum([0] + [g * g for g in GRID])
    print(f"img={IMG} adımlar={STRIDES} ızgaralar={GRID} çıpa/seviye={[g * g for g in GRID]} N={N}")
    print(f"seviye başlangıç kaydırmaları={ofs.tolist()}")
    tab = cipa_tablosu()
    print(f"çıpa tablosu şekli={tab.shape} bayt={tab.nbytes} (çalışma alanı: N*3*4 = {N * 3 * 4})")
    print(f"tablo[0]={tab[0].tolist()}  tablo[6400]={tab[6400].tolist()}  tablo[8399]={tab[8399].tolist()}")

    baslik("E2", "tek çıpanın çözümü (seviye 1, adım 16)")
    i = 6400 + 43
    j = i - 6400
    g = GRID[1]
    gy, gx = divmod(j, g)
    ax, ay, s = gx + 0.5, gy + 0.5, 16.0
    print(f"i={i} yerel j={j} ızgara={g} gy={gy} gx={gx}  çıpa=({ax}, {ay}) adım={s}")
    assert np.allclose(tab[i], [ax, ay, s])
    d = np.array([1.2, 0.8, 2.0, 1.6], dtype=np.float32)
    x1, y1 = (ax - d[0]) * s, (ay - d[1]) * s
    x2, y2 = (ax + d[2]) * s, (ay + d[3]) * s
    print(f"l,t,r,b={[round(float(v), 1) for v in d]}  x1=({ax}-{d[0]:.1f})*16={x1:.1f}  y1=({ay}-{d[1]:.1f})*16={y1:.1f}  "
          f"x2=({ax}+{d[2]:.1f})*16={x2:.1f}  y2=({ay}+{d[3]:.1f})*16={y2:.1f}")
    c = np.array([-1.3, 2.2, 0.4], dtype=np.float32)
    k = int(np.argmax(c))
    print(f"sınıf logitleri={[round(float(v), 1) for v in c]}  en büyük={c.max():.1f} (sınıf {k})  sigmoid={sigmoid(c.max()):.5f}  "
          f"(sigmoid tekdüze: sigmoid(max) = max(sigmoid) = {sigmoid(c).max():.5f})")
    import torch
    kutu, skor, kimlik = ref_coz(torch.tensor(d).view(1, 1, 4), torch.tensor(c).view(1, 1, 3),
                                 torch.tensor([[ax, ay, s]]))
    print(f"PyTorch karşılığı: kutu={[round(v, 2) for v in kutu.flatten().tolist()]} skor={skor.item():.5f} sınıf={kimlik.item()}")

    baslik("E3", "ızgara ve blok sayıları, bellek")
    for b in (1, 4, 8):
        toplam = b * N
        blok = -(-toplam // 256)
        print(f"batch={b}: iş parçacığı={toplam} blok(256)={blok}  girdi bayt: dist={toplam * 4 * 4} cls={toplam * NC * 4}  "
              f"çıktı bayt: kutu={toplam * 16} skor={toplam * 4} kimlik={toplam * 4}")
    print(f"çıktı/girdi bayt oranı (batch 1): {(N * 16 + N * 4 + N * 4) / (N * 16 + N * NC * 4):.4f}")
    baslik("E4", "füzyon kazancı: ham bellek trafiği (batch 8)")
    b = 8
    okuma_cls = b * N * NC * 4
    yazma_ara = b * N * 4          # ReduceMax çıktısı ve ArgMax (int64 = 8 bayt) ayrı
    print(f"ayrı işlemler: cls en az iki kez okunur (ReduceMax ve ArgMax): {2 * okuma_cls / 1e6:.2f} MB; "
          f"eklenti: bir kez: {okuma_cls / 1e6:.2f} MB; ArgMax int64 çıktısı {b * N * 8 / 1e6:.3f} MB yerine int32 {b * N * 4 / 1e6:.3f} MB")
    baslik("E5", "bellek bant genişliği alt sınırı (RTX 5070 Ti: 896 GB/s, Ders 0001)")
    for b in (1, 8):
        bayt = b * N * (4 * 4 + NC * 4) + b * N * (4 * 4 + 4 + 4)       # okunan + yazılan
        t_us = bayt / 896e9 * 1e6
        print(f"batch {b}: toplam bayt={bayt} ({bayt / 1e6:.3f} MB)  alt sınır süre = bayt/896e9 = {t_us:.2f} us")

    baslik("E6", "alıştırma sayıları: img=320, adımlar 8/16/32; ve dört seviyeli 640")
    g2 = [320 // s for s in STRIDES]
    n2 = sum(g * g for g in g2)
    print(f"img=320: ızgaralar={g2} N={n2} çalışma alanı={n2 * 3 * 4} bayt  kaydırmalar={np.cumsum([0] + [g * g for g in g2]).tolist()}")
    t2 = cipa_tablosu(320)
    i2 = 1650
    ax2, ay2, s2 = t2[i2].tolist()
    d2 = np.array([1.0, 2.0, 3.0, 1.0], dtype=np.float32)
    print(f"i={i2}: çıpa=({ax2}, {ay2}) adım={s2}  kutu=({(ax2 - d2[0]) * s2}, {(ay2 - d2[1]) * s2}, {(ax2 + d2[2]) * s2}, {(ay2 + d2[3]) * s2})")
    n4 = sum((640 // s) ** 2 for s in (4, 8, 16, 32))
    print(f"img=640, adımlar 4/8/16/32: N={n4} çalışma alanı={n4 * 3 * 4} bayt")


if ARG.asama == "elle":
    elle()
    sys.exit(0)


# ----------------------------------------------------------------------------------------------
# Bölüm K: kayıt defteri ve arayüz (CPU)
# ----------------------------------------------------------------------------------------------
def kayit():
    import tensorrt as trt
    L = trt.Logger(trt.Logger.ERROR)
    baslik("K1", "kurulu TensorRT'nin IPluginV3 arayüzü")
    print(f"tensorrt {trt.__version__}")
    for ad in ("IPluginV3OneCore", "IPluginV3OneBuild", "IPluginV3OneRuntime", "IPluginCreatorV3One"):
        uye = [m for m in dir(getattr(trt, ad)) if not m.startswith("_") and m not in ("api_language", "interface_info")]
        print(f"{ad}: {uye}")
    print("PluginCapabilityType:", {k: int(v) for k, v in trt.PluginCapabilityType.__members__.items()})
    print("Quick* (tensorrt.plugin'in kullandığı):", sorted(n for n in dir(trt) if n.startswith("IPluginV3Quick")))
    baslik("K2", "hazır eklenti kayıt defteri: EfficientNMS")
    trt.init_libnvinfer_plugins(L, "")
    reg = trt.get_plugin_registry()
    liste = reg.all_creators
    surum = {}
    for c in liste:
        surum[type(c).__name__] = surum.get(type(c).__name__, 0) + 1
    print(f"kayıtlı creator sayısı={len(liste)}  türlere göre={surum}")
    nms = sorted({(c.name, c.plugin_version) for c in liste if "NMS" in c.name})
    print("NMS ailesi:", nms)
    c = reg.get_creator("EfficientNMS_TRT", "1", "")
    print("EfficientNMS_TRT alanları:", [(f.name, f.type.name) for f in c.field_names])
    print(f"özel eklentimiz ({NS}::{OP_AD}) kayıt defterinde, kayıttan önce: {reg.get_creator(OP_AD, '1', NS) is not None}")


if ARG.asama == "kayit":
    kayit()
    sys.exit(0)


# ----------------------------------------------------------------------------------------------
# Buradan sonrası GPU, TensorRT ve CuPy ister
# ----------------------------------------------------------------------------------------------
def sekil():
    """Şekiller: gecikme (çubuk) ve motor katman sayısı. Girdi: .denetim/0016_sonuc.json (gpu1 yazar)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = oku()
    adlar = {"torch": "PyTorch (eager)", "std": "TensorRT standart op", "v3": "TensorRT eklenti (V3)",
             "qdp": "TensorRT eklenti (QDP)", "cekirdek": "yalnız çekirdekler (CuPy)"}
    renk = {"torch": "#8c8c8c", "std": "#4c78a8", "v3": "#e45756", "qdp": "#f58518", "cekirdek": "#54a24b"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, bt in zip(ax, ("1", "8")):
        v = d["gecikme"][bt]
        k = list(adlar)
        a.bar(range(len(k)), [v[x] for x in k], color=[renk[x] for x in k])
        for i, x in enumerate(k):
            a.text(i, v[x], f"{v[x]:.3f}".replace(".", ","), ha="center", va="bottom", fontsize=8)
        a.set_xticks(range(len(k)))
        a.set_xticklabels([adlar[x].replace(" ", chr(10), 1) for x in k], fontsize=7)
        a.set_title(f"batch {bt}: tek çağrı süresi (ms)", fontsize=10)
        a.set_ylim(0, max(v.values()) * 1.18)
    fig.tight_layout()
    fig.savefig(CIKTI / "0016_gecikme.png", dpi=130)
    plt.close(fig)
    fig, a = plt.subplots(figsize=(5.2, 3.2))
    k = ["std", "v3", "qdp"]
    a.bar(range(3), [d["katman"][x] for x in k], color=[renk[x] for x in k])
    for i, x in enumerate(k):
        a.text(i, d["katman"][x], str(d["katman"][x]), ha="center", va="bottom", fontsize=9)
    a.set_xticks(range(3))
    a.set_xticklabels([adlar[x].replace(" ", chr(10), 1) for x in k], fontsize=8)
    a.set_title("derlenmiş motordaki katman sayısı", fontsize=10)
    fig.tight_layout()
    fig.savefig(CIKTI / "0016_katman.png", dpi=130)
    plt.close(fig)
    print("şekiller yazıldı: 0016_gecikme.png, 0016_katman.png")


if ARG.asama == "sekil":
    sekil()
    sys.exit(0)

import torch
import cupy as cp
import numpy.typing as npt
import tensorrt as trt
import tensorrt.plugin as trtp
import onnx
from onnx import TensorProto, helper

CEKIRDEK = r"""
extern "C" __global__ void cipa_tablosu(float* tab, const int* meta, int nlev, int n_toplam)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_toplam) return;
    int ofs = 0, l = 0;
    for (; l < nlev; ++l) {                       // i hangi seviyede?
        int cnt = meta[2 * l] * meta[2 * l];
        if (i < ofs + cnt) break;
        ofs += cnt;
    }
    int g = meta[2 * l], adim = meta[2 * l + 1];
    int j = i - ofs, gy = j / g, gx = j - gy * g;
    tab[3 * i]     = gx + 0.5f;
    tab[3 * i + 1] = gy + 0.5f;
    tab[3 * i + 2] = (float)adim;
}

extern "C" __global__ void kutu_coz(const float* dist, const float* cls, const float* tab,
                                    float* kutu, float* skor, int* kimlik, int n, int nc, int toplam)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;      // idx = b * n + i
    if (idx >= toplam) return;
    int i = idx % n;
    float ax = tab[3 * i], ay = tab[3 * i + 1], s = tab[3 * i + 2];
    const float* d = dist + 4 * (long long)idx;
    kutu[4 * (long long)idx]     = (ax - d[0]) * s;
    kutu[4 * (long long)idx + 1] = (ay - d[1]) * s;
    kutu[4 * (long long)idx + 2] = (ax + d[2]) * s;
    kutu[4 * (long long)idx + 3] = (ay + d[3]) * s;
    const float* c = cls + (long long)idx * nc;
    float m = c[0];
    int k = 0;
    for (int j = 1; j < nc; ++j) if (c[j] > m) { m = c[j]; k = j; }
    skor[idx] = 1.0f / (1.0f + expf(-m));                  // sigmoid tekdüze: sigmoid(max) = max(sigmoid)
    kimlik[idx] = k;
}
"""
MOD = cp.RawModule(code=CEKIRDEK)
K_TAB = MOD.get_function("cipa_tablosu")
K_COZ = MOD.get_function("kutu_coz")


def ptr(p):
    return np.intp(p)


def meta_dizisi(img, strides):
    return cp.asarray(np.array([[img // s, s] for s in strides], dtype=np.int32).ravel())


def cekirdekleri_calistir(dist_p, cls_p, kutu_p, skor_p, kimlik_p, tab_p, batch, n, nc, meta, nlev):
    """İki çekirdek: (1) çıpa tablosu (çalışma alanına), (2) kutu çözme. Geçerli CuPy akışında çalışır."""
    K_TAB(((n + 255) // 256,), (256,), (ptr(tab_p), ptr(meta.data.ptr), np.int32(nlev), np.int32(n)))
    top = batch * n
    K_COZ(((top + 255) // 256,), (256,),
          (ptr(dist_p), ptr(cls_p), ptr(tab_p), ptr(kutu_p), ptr(skor_p), ptr(kimlik_p),
           np.int32(n), np.int32(nc), np.int32(top)))


# ---------------------------------------------------------------- IPluginV3 (elle, C++ arayüzünün Python karşılığı)
V3_IZ = {"cagri": 0}


class KutuCoz(trt.IPluginV3, trt.IPluginV3OneCore, trt.IPluginV3OneBuild, trt.IPluginV3OneRuntime):
    def __init__(self, img=IMG, strides=None):
        for sinif in (trt.IPluginV3, trt.IPluginV3OneCore, trt.IPluginV3OneBuild, trt.IPluginV3OneRuntime):
            sinif.__init__(self)
        self.plugin_namespace, self.plugin_name, self.plugin_version = NS, OP_AD, "1"
        self.num_outputs = 3
        self.img, self.strides = int(img), [int(s) for s in (strides or STRIDES)]
        self.meta = None

    # --- CORE
    def get_capability_interface(self, tur):
        return self                                      # üç yetenek tek nesnede

    def clone(self):
        yeni = KutuCoz(self.img, self.strides)
        return yeni

    # --- BUILD
    def get_output_data_types(self, input_types):
        return [trt.float32, trt.float32, trt.int32]

    def get_output_shapes(self, inputs, shape_inputs, eb):
        d = inputs[0]                                    # DimsExprs (B, N, 4): simgesel, B dinamik olabilir
        kutu, skor, kimlik = trt.DimsExprs(3), trt.DimsExprs(2), trt.DimsExprs(2)
        kutu[0], kutu[1], kutu[2] = d[0], d[1], eb.constant(4)
        skor[0], skor[1] = d[0], d[1]
        kimlik[0], kimlik[1] = d[0], d[1]
        return [kutu, skor, kimlik]

    def supports_format_combination(self, pos, in_out, num_inputs):
        desc = in_out[pos].desc
        if desc.format != trt.TensorFormat.LINEAR:
            return False
        beklenen = [trt.float32, trt.float32, trt.float32, trt.float32, trt.int32]
        return desc.type == beklenen[pos]

    def configure_plugin(self, inp, out):
        n = inp[0].desc.dims[1]
        toplam = sum(g * g for g in (self.img // s for s in self.strides))
        assert n == toplam, f"girdi N={n}, eklentinin alanlarından N={toplam}"

    def get_workspace_size(self, inp, out):
        return int(inp[0].desc.dims[1]) * 3 * 4          # çıpa tablosu: N * 3 * float32

    def get_valid_tactics(self):
        return []                                        # tek taktik (varsayılan)

    def get_fields_to_serialize(self):
        return trt.PluginFieldCollection([
            trt.PluginField("img_size", np.array([self.img], dtype=np.int32), trt.PluginFieldType.INT32),
            trt.PluginField("strides", np.array(self.strides, dtype=np.int32), trt.PluginFieldType.INT32)])

    # --- RUNTIME
    def attach_to_context(self, ctx):
        return self.clone()                              # her yürütme bağlamına ayrı nesne

    def on_shape_change(self, inp, out):
        pass

    def set_tactic(self, taktik):
        pass

    def enqueue(self, input_desc, output_desc, inputs, outputs, workspace, stream):
        b, n = int(input_desc[0].dims[0]), int(input_desc[0].dims[1])
        nc = int(input_desc[1].dims[2])
        if self.meta is None:
            self.meta = meta_dizisi(self.img, self.strides)
        V3_IZ["cagri"] += 1
        with cp.cuda.ExternalStream(stream):
            cekirdekleri_calistir(inputs[0], inputs[1], outputs[0], outputs[1], outputs[2], workspace,
                                  b, n, nc, self.meta, len(self.strides))


class KutuCozCreator(trt.IPluginCreatorV3One):
    def __init__(self):
        trt.IPluginCreatorV3One.__init__(self)
        self.name, self.plugin_namespace, self.plugin_version = OP_AD, NS, "1"
        self.field_names = trt.PluginFieldCollection([
            trt.PluginField("img_size", np.array([], dtype=np.int32), trt.PluginFieldType.INT32),
            trt.PluginField("strides", np.array([], dtype=np.int32), trt.PluginFieldType.INT32)])

    def create_plugin(self, name, field_collection, phase):
        a = {f.name: f.data for f in field_collection}
        return KutuCoz(int(a["img_size"][0]), a["strides"].tolist())


CREATOR = KutuCozCreator()                                # Python nesnesi canlı kalmalı (yoksa kayıt boşa düşer)


def v3_kaydet():
    trt.get_plugin_registry().register_creator(CREATOR, NS)


# ---------------------------------------------------------------- tensorrt.plugin (QDP): aynı işlem, çok daha kısa
QDP_AD = OP_AD + "Q"
QDP_IZ = {"cagri": 0, "meta": None, "tab": {}}


@trtp.register(f"{NS}::{QDP_AD}")
def qdp_tanim(dist: trtp.TensorDesc, cls: trtp.TensorDesc, img_size: int,
              strides: npt.NDArray[np.int32]) -> Tuple[trtp.TensorDesc, trtp.TensorDesc, trtp.TensorDesc]:
    kutu = trtp.from_shape_expr((dist.shape_expr[0], dist.shape_expr[1], 4), dtype=trt.float32)
    skor = trtp.from_shape_expr((dist.shape_expr[0], dist.shape_expr[1]), dtype=trt.float32)
    kimlik = trtp.from_shape_expr((dist.shape_expr[0], dist.shape_expr[1]), dtype=trt.int32)
    return kutu, skor, kimlik


@trtp.impl(f"{NS}::{QDP_AD}")
def qdp_calistir(dist: trtp.Tensor, cls: trtp.Tensor, img_size: int, strides: npt.NDArray[np.int32],
                 outputs: Tuple[trtp.Tensor], stream: int) -> None:
    b, n, nc = int(dist.shape[0]), int(dist.shape[1]), int(cls.shape[2])
    QDP_IZ["cagri"] += 1
    if QDP_IZ["meta"] is None:
        QDP_IZ["meta"] = meta_dizisi(int(img_size), [int(s) for s in strides])
    if n not in QDP_IZ["tab"]:
        QDP_IZ["tab"][n] = cp.empty(n * 3, dtype=cp.float32)      # QDP'de çalışma alanı isteği yok: tabloyu kendimiz tutarız
    tab = QDP_IZ["tab"][n]
    with cp.cuda.ExternalStream(stream):
        cekirdekleri_calistir(dist.data_ptr, cls.data_ptr, outputs[0].data_ptr, outputs[1].data_ptr,
                              outputs[2].data_ptr, tab.data.ptr, b, n, nc, QDP_IZ["meta"], len(strides))


# ----------------------------------------------------------------------------------------------
# ONNX grafları: özel düğüm (eklenti) ve aynı işlemin standart operatörlerle yazılışı (taban çizgisi)
# ----------------------------------------------------------------------------------------------
def girdi_cikti_bilgisi():
    gi = [helper.make_tensor_value_info("dist", TensorProto.FLOAT, ["B", N, 4]),
          helper.make_tensor_value_info("cls", TensorProto.FLOAT, ["B", N, NC])]
    co = [helper.make_tensor_value_info("kutu", TensorProto.FLOAT, ["B", N, 4]),
          helper.make_tensor_value_info("skor", TensorProto.FLOAT, ["B", N]),
          helper.make_tensor_value_info("kimlik", TensorProto.INT32, ["B", N])]
    return gi, co


def onnx_ozel(yol, op_ad):
    """Tek düğümlü graf: op_type=op_ad, domain=trt.plugins; alan adı ve sürüm düğüm özniteliğidir."""
    gi, co = girdi_cikti_bilgisi()
    dugum = helper.make_node(op_ad, ["dist", "cls"], ["kutu", "skor", "kimlik"], name=op_ad.lower(),
                             domain="trt.plugins", plugin_namespace=NS, plugin_version="1",
                             img_size=IMG, strides=STRIDES)
    g = helper.make_graph([dugum], "ozel_dugum", gi, co)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("trt.plugins", 1)])
    m.ir_version = 9
    onnx.save(m, str(yol))
    return m


def onnx_standart(yol):
    """Aynı çözümün standart ONNX operatörleriyle yazılışı (eklentisiz taban çizgisi)."""
    tab = cipa_tablosu()
    gi, co = girdi_cikti_bilgisi()
    init = [helper.make_tensor("anc", TensorProto.FLOAT, [N, 2], tab[:, :2].ravel().tolist()),
            helper.make_tensor("adim", TensorProto.FLOAT, [N, 1], tab[:, 2].tolist())]
    D = helper.make_node
    dugumler = [
        D("Split", ["dist"], ["lt", "rb"], axis=-1, split=[2, 2], name="bol"),
        D("Sub", ["anc", "lt"], ["a1"], name="cikar"),
        D("Mul", ["a1", "adim"], ["xy1"], name="carp1"),
        D("Add", ["anc", "rb"], ["a2"], name="topla"),
        D("Mul", ["a2", "adim"], ["xy2"], name="carp2"),
        D("Concat", ["xy1", "xy2"], ["kutu"], axis=-1, name="birlestir"),
        D("ReduceMax", ["cls"], ["mx"], axes=[-1], keepdims=0, name="en_buyuk"),
        D("Sigmoid", ["mx"], ["skor"], name="sigmoid"),
        D("ArgMax", ["cls"], ["am"], axis=-1, keepdims=0, name="argmax"),
        D("Cast", ["am"], ["kimlik"], to=TensorProto.INT32, name="tur"),
    ]
    g = helper.make_graph(dugumler, "standart", gi, co, initializer=init)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.save(m, str(yol))
    return m


# ----------------------------------------------------------------------------------------------
# Derleme ve çalıştırma
# ----------------------------------------------------------------------------------------------
class Gunluk(trt.ILogger):
    def __init__(self):
        trt.ILogger.__init__(self)
        self.kayit = []

    def log(self, severity, msg):
        self.kayit.append((int(severity), msg))


def derle(onnx_yolu):
    """ONNX -> plan. Döner: (plan baytı, ağ katman sayısı, derleme süresi sn, günlük)."""
    L = Gunluk()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    if not pr.parse_from_file(str(onnx_yolu)):
        raise RuntimeError([pr.get_error(i).desc() for i in range(pr.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    p = b.create_optimization_profile()
    p.set_shape("dist", (PROFIL[0], N, 4), (PROFIL[1], N, 4), (PROFIL[2], N, 4))
    p.set_shape("cls", (PROFIL[0], N, NC), (PROFIL[1], N, NC), (PROFIL[2], N, NC))
    cfg.add_optimization_profile(p)
    t = time.perf_counter()
    plan = b.build_serialized_network(net, cfg)
    sure = time.perf_counter() - t
    if plan is None:
        raise RuntimeError("derleme başarısız: " + " | ".join(m for s, m in L.kayit if s <= 1)[:400])
    return bytes(plan), net.num_layers, sure, L


class Motor:
    def __init__(self, plan, ad):
        self.ad = ad
        self.L = Gunluk()
        self.rt = trt.Runtime(self.L)
        self.eng = self.rt.deserialize_cuda_engine(plan)
        assert self.eng is not None, [m for s, m in self.L.kayit if s <= 1]
        self.ctx = self.eng.create_execution_context()
        self.akis = torch.cuda.Stream()

    def hazirla(self, dist, cls):
        b = dist.shape[0]
        ok = self.ctx.set_input_shape("dist", tuple(dist.shape)) and self.ctx.set_input_shape("cls", tuple(cls.shape))
        assert ok, f"set_input_shape batch {b} reddedildi"
        self.dist, self.cls = dist, cls
        self.kutu = torch.empty((b, N, 4), device="cuda", dtype=torch.float32)
        self.skor = torch.empty((b, N), device="cuda", dtype=torch.float32)
        self.kimlik = torch.empty((b, N), device="cuda", dtype=torch.int32)
        for ad, t in (("dist", dist), ("cls", cls), ("kutu", self.kutu), ("skor", self.skor), ("kimlik", self.kimlik)):
            self.ctx.set_tensor_address(ad, t.data_ptr())

    def kos(self):
        assert self.ctx.execute_async_v3(self.akis.cuda_stream), "execute_async_v3 başarısız"


def girdiler(batch, tohum=0):
    g = torch.Generator().manual_seed(tohum)
    dist = (torch.rand(batch, N, 4, generator=g) * 6.0 + 0.1).cuda()
    cls = (torch.randn(batch, N, NC, generator=g) * 2.5).cuda()
    return dist, cls


def karsilastir(m, dist, cls, tab):
    m.hazirla(dist, cls)
    with torch.cuda.stream(m.akis):
        m.kos()
    m.akis.synchronize()
    k, s, c = ref_coz(dist, cls, tab)
    return (float((m.kutu - k).abs().max()), float((m.skor - s).abs().max()), int((m.kimlik != c).sum()))




# ----------------------------------------------------------------------------------------------
# Bölüm G (gpu1): kayıt, ONNX düğümü, derleme, doğrulama, serileştirme, ölçüm
# ----------------------------------------------------------------------------------------------
def sure_olc(fn, tekrar=200, isinma=20):
    for _ in range(isinma):
        fn()
    ts = []
    for _ in range(tekrar):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


def motor_bilgisi(plan):
    L = Gunluk()
    eng = trt.Runtime(L).deserialize_cuda_engine(plan)
    bilgi = json.loads(eng.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    return len(bilgi["Layers"]), int(eng.device_memory_size_v2), [l if isinstance(l, str) else l.get("Name", "?")
                                                               for l in bilgi["Layers"]]


def gpu1():
    tab = torch.tensor(cipa_tablosu()).cuda()
    cekirdekleri_calistir_isinma()

    baslik("G1", "özel düğüm: creator kayıtsızken ONNX ayrıştırma, sonra kayıt")
    onnx_ozel(GECICI / "0016_v3.onnx", OP_AD)
    m = onnx.load(str(GECICI / "0016_v3.onnx"))
    d = m.graph.node[0]
    print(f"düğüm: op_type={d.op_type} domain={d.domain!r}  öznitelikler="
          f"{[(a.name, helper.get_attribute_value(a) if a.type != 7 else list(a.ints)) for a in d.attribute]}")
    print(f"opset: {[(o.domain, o.version) for o in m.opset_import]}")
    L = Gunluk()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    ok = pr.parse_from_file(str(GECICI / "0016_v3.onnx"))
    print(f"creator KAYITSIZ: ayrıştırma ok={ok}  hata={[pr.get_error(i).desc()[:140] for i in range(pr.num_errors)][:1]}")
    v3_kaydet()
    creator = trt.get_plugin_registry().get_creator(OP_AD, "1", NS)
    print(f"kayıttan sonra: get_creator('{OP_AD}', '1', '{NS}') -> {type(creator).__name__}  "
          f"alanlar={[(f.name, f.type.name) for f in creator.field_names]}")
    L = Gunluk()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    ok = pr.parse_from_file(str(GECICI / "0016_v3.onnx"))
    ly = net.get_layer(0)
    print(f"creator KAYITLI: ayrıştırma ok={ok}  ağ katman sayısı={net.num_layers}  katman türü={ly.type.name}  "
          f"çıktı sayısı={ly.num_outputs}  çıktı şekilleri={[tuple(ly.get_output(i).shape) for i in range(ly.num_outputs)]}")

    baslik("G2", "derleme: eklentili (V3 ve QDP) ve eklentisiz (standart operatörler)")
    onnx_ozel(GECICI / "0016_qdp.onnx", QDP_AD)
    onnx_standart(GECICI / "0016_std.onnx")
    plan, motorlar = {}, {}
    for ad, yol in (("v3", "0016_v3.onnx"), ("qdp", "0016_qdp.onnx"), ("std", "0016_std.onnx")):
        V3_IZ["cagri"], QDP_IZ["cagri"] = 0, 0
        p, kat, sure, L = derle(GECICI / yol)
        (GECICI / f"0016_{ad}.plan").write_bytes(p)
        plan[ad] = p
        nk, dev, _ = motor_bilgisi(p)
        motorlar[ad] = Motor(p, ad)
        print(f"{ad:4s}: plan={len(p) / 1024:8.1f} KiB  ağ katmanı={kat:3d}  motor katmanı={nk:3d}  "
              f"yürütme belleği={dev / 1024:8.1f} KiB  derleme çağrısında eklenti çağrısı: v3={V3_IZ['cagri']} qdp={QDP_IZ['cagri']}")
    print(f"V3 get_workspace_size(N={N}) = {N * 3 * 4} bayt (yürütme belleğine dahil: V3 yürütme belleği - QDP yürütme belleği "
          f"= {(motor_bilgisi(plan['v3'])[1] - motor_bilgisi(plan['qdp'])[1])} bayt)")
    for ad in ("v3", "qdp", "std"):
        print(f"{ad} motor katman adları: {motor_bilgisi(plan[ad])[2]}")
    kaydet("katman", {a: motor_bilgisi(plan[a])[0] for a in plan})

    baslik("G3", "sayısal doğrulama: PyTorch karşılığına göre (rastgele girdi, tohum 0)")
    print(f"{'motor':5s} {'batch':>5s} {'çıktı şekli (kutu)':>20s} {'max|kutu-ref|':>14s} {'max|skor-ref|':>14s} {'kimlik farklı':>14s}")
    sayi = {}
    for ad, mt in motorlar.items():
        for bt in (1, 4, 8):
            dd, cc = girdiler(bt)
            e1, e2, e3 = karsilastir(mt, dd, cc, tab)
            print(f"{ad:5s} {bt:5d} {str(tuple(mt.kutu.shape)):>20s} {e1:14.3e} {e2:14.3e} {e3:14d}")
            sayi[f"{ad}_{bt}"] = [e1, e2, e3]
    kaydet("sayisal", sayi)
    mt = motorlar["v3"]
    dd, cc = girdiler(9)
    ok = mt.ctx.set_input_shape("dist", tuple(dd.shape))
    print(f"batch 9 (profil üst sınırı {PROFIL[2]}): set_input_shape sonucu={ok}")
    # eklenti çıktısı ile standart motor çıktısı arasındaki fark
    dd, cc = girdiler(8)
    cikti = {}
    for ad in ("v3", "std"):
        karsilastir(motorlar[ad], dd, cc, tab)
        cikti[ad] = (motorlar[ad].kutu.clone(), motorlar[ad].skor.clone(), motorlar[ad].kimlik.clone())
    print(f"v3 ile std motor farkı (batch 8): kutu {float((cikti['v3'][0] - cikti['std'][0]).abs().max()):.3e}  "
          f"skor {float((cikti['v3'][1] - cikti['std'][1]).abs().max()):.3e}  kimlik {int((cikti['v3'][2] != cikti['std'][2]).sum())}")

    baslik("G4", "serileştirme: planda ne saklanır")
    for ad in ("v3", "qdp"):
        p = plan[ad]
        print(f"{ad}: plan {len(p)} bayt; 'IyexBoxDecode' geçiyor mu={b'IyexBoxDecode' in p}; "
              f"'cekirdekleri_calistir' (Python kodu) geçiyor mu={b'cekirdekleri_calistir' in p}; "
              f"'kutu_coz' (çekirdek adı) geçiyor mu={b'kutu_coz' in p}; 'img_size' alanı geçiyor mu={b'img_size' in p}")
    f = KutuCoz().get_fields_to_serialize()
    print("get_fields_to_serialize:", [(x.name, x.type.name, x.data.tolist()) for x in f])

    baslik("G5", "gecikme (tek çağrı, eşzamanlı; 9 tur serpiştirilmiş, her turun medyanı, en küçüğü)")
    sonuc = {}
    for bt in (1, 8):
        dd, cc = girdiler(bt)
        for mt in motorlar.values():
            mt.hazirla(dd, cc)

        def torch_fn():
            ref_coz(dd, cc, tab)
            torch.cuda.synchronize()

        def motor_fn(mt):
            def f():
                with torch.cuda.stream(mt.akis):
                    mt.kos()
                mt.akis.synchronize()
            return f

        def cekirdek_fn():
            kutu = torch.empty((bt, N, 4), device="cuda")
            skor = torch.empty((bt, N), device="cuda")
            kimlik = torch.empty((bt, N), device="cuda", dtype=torch.int32)
            meta = meta_dizisi(IMG, STRIDES)
            tb = torch.empty((N, 3), device="cuda")
            def f():
                cekirdekleri_calistir(dd.data_ptr(), cc.data_ptr(), kutu.data_ptr(), skor.data_ptr(), kimlik.data_ptr(),
                                      tb.data_ptr(), bt, N, NC, meta, 3)
                cp.cuda.Stream.null.synchronize()
            return f

        yarislar = {"torch": torch_fn, "std": motor_fn(motorlar["std"]), "v3": motor_fn(motorlar["v3"]),
                    "qdp": motor_fn(motorlar["qdp"]), "cekirdek": cekirdek_fn()}
        tur = {k: [] for k in yarislar}
        for _ in range(9):
            for k, f in yarislar.items():
                tur[k].append(sure_olc(f, tekrar=100, isinma=10))
        sonuc[bt] = {k: min(v) for k, v in tur.items()}
        print(f"batch {bt}: " + "  ".join(f"{k}={min(v):.3f}" for k, v in tur.items()) + " ms (tur medyanlarının en küçüğü)")
        print(f"         " + "  ".join(f"{k}={max(v):.3f}" for k, v in tur.items()) + " ms (tur medyanlarının en büyüğü)")
    kaydet("gecikme", {str(k): v for k, v in sonuc.items()})
    print(f"eklenti çağrı sayacı (V3 / QDP, tüm koşular): {V3_IZ['cagri']} / {QDP_IZ['cagri']}")
    tepe = torch.cuda.max_memory_allocated() / 2 ** 20
    print(f"torch tepe ayrılan bellek: {tepe:.1f} MiB")


def cekirdekleri_calistir_isinma():
    """NVRTC derlemesi ilk çağrıda olur; derleme süresini ölçümden ayır."""
    d, c = girdiler(1)
    kutu = torch.empty((1, N, 4), device="cuda")
    skor = torch.empty((1, N), device="cuda")
    kimlik = torch.empty((1, N), device="cuda", dtype=torch.int32)
    tb = torch.empty((N, 3), device="cuda")
    cekirdekleri_calistir(d.data_ptr(), c.data_ptr(), kutu.data_ptr(), skor.data_ptr(), kimlik.data_ptr(),
                          tb.data_ptr(), 1, N, NC, meta_dizisi(IMG, STRIDES), 3)
    torch.cuda.synchronize()


# ----------------------------------------------------------------------------------------------
# Bölüm Y (yukle): serileştirilmiş planı yeni süreçte yükle
# ----------------------------------------------------------------------------------------------
def yukle():
    tab = torch.tensor(cipa_tablosu()).cuda()
    baslik("Y1", "yeni süreç: V3 planı, creator kayıtsız")
    plan_v3 = (GECICI / "0016_v3.plan").read_bytes()
    L = Gunluk()
    eng = trt.Runtime(L).deserialize_cuda_engine(plan_v3)
    hata = [m for s, m in L.kayit if s <= 1]
    print(f"deserialize_cuda_engine -> {'None' if eng is None else 'motor'};  ilk hata iletisi: {hata[0][:170] if hata else '-'}")
    if eng is not None:
        L.kayit.clear()
        ctx = eng.create_execution_context()
        hata = [m for s, m in L.kayit if s <= 1]
        print(f"create_execution_context -> {'None' if ctx is None else 'bağlam'};  ilk hata iletisi: {hata[0][:200] if hata else '-'}")
    baslik("Y2", "creator kaydı sonrası")
    v3_kaydet()
    for ad in ("v3", "qdp"):
        plan = (GECICI / f"0016_{ad}.plan").read_bytes()
        mt = Motor(plan, ad)
        for bt in (1, 8):
            dd, cc = girdiler(bt)
            e1, e2, e3 = karsilastir(mt, dd, cc, tab)
            print(f"{ad}: yüklenen plan, batch {bt}: max|kutu-ref|={e1:.3e} max|skor-ref|={e2:.3e} kimlik farklı={e3}")
    print(f"süreç kimliği: {os.getpid()} (derleyen süreçten farklı); eklenti çağrıları V3={V3_IZ['cagri']} QDP={QDP_IZ['cagri']}")


if ARG.asama == "gpu1":
    gpu1()
elif ARG.asama == "yukle":
    yukle()
