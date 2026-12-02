"""Ders 0020 - Gerçek zamanlı DETR'ler: RT-DETR'den RF-DETR'e.

Bölümler:
  1. FDR: ağırlık işlevi W(n) (D-FINE denklem (4)) sıfırdan, HF ile karşılaştırma; N=8 elle örnek,
     kenar kod çözme (2), kalıntı logit (3), FGL ağırlıkları (5), DDF ağırlıkları (6)
  2. D-FINE-nano: katman katman kod çözmeyi sıfırdan yeniden kur, HF ile karşılaştır; dağılımın
     keskinleşmesi, katman başına AP, NMS'in etkisi
  3. RT-DETR-R18: hibrit kodlayıcı dikkat maliyeti (AIFI ve çok ölçekli), sorgu seçimi ölçümü,
     katman başına AP (eğitimsiz hız ayarı)
  4. Gecikme: NMS dahil / hariç (YOLO11n, YOLO26n, RT-DETR, D-FINE), FP32 ve FP16
  5. RF-DETR düğmeleri: çözünürlük x sorgu x katman ızgarası (yeniden eğitimsiz), Pareto cephesi
Çalıştırma (GPU): python araclar/gpu_calistir.py <python> asama-5/kod/0020_gercek_zamanli_detr.py
"""
import importlib
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.ops import batched_nms, box_iou

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
KOK = KOD.parent
VERI = KOK / "veri" / "coco"
sys.path.insert(0, str(KOD))
sys.stdout.reconfigure(encoding="utf-8")
t_bas = time.time()
torch.manual_seed(0)
rng = np.random.default_rng(0)
import os
cihaz = os.environ.get("CIHAZ", "cuda")
HIZLI = os.environ.get("HIZLI") == "1"


def sync():
    if cihaz == "cuda":
        torch.cuda.synchronize()
d14 = importlib.import_module("0014_tespit_degerlendirme")   # pycoco: pycocotools sarmalayıcısı


def baslik(s):
    print(f"\n=== {s} ===")


# ================================================================== 1. FDR matematiği
def W_makale(N, a=0.5, c=0.25):
    """D-FINE denklem (4): N+1 adayın (n = 0..N) kenar kayması ağırlıkları."""
    w = np.zeros(N + 1)
    w[0], w[N] = -2 * a, 2 * a
    for n in range(1, N):
        if n < N / 2:
            w[n] = c - c * (a / c + 1) ** ((N - 2 * n) / (N - 2))
        else:
            w[n] = -c + c * (a / c + 1) ** ((-N + 2 * n) / (N - 2))
    return w


def kenar_kod_coz(ref, P, W):
    """Denklem (2). ref: (...,4) cx,cy,w,h. P: (...,4,N+1) olasılık, kenar sırası (sol, üst, sağ, alt).
    d = d0 + {W,H,W,H} * sum_n W(n) P(n); d0 = yarı boyut. Dönüş: xyxy."""
    kayma = (P * torch.as_tensor(W, dtype=P.dtype, device=P.device)).sum(-1)       # (...,4)
    cx, cy, w, h = ref.unbind(-1)
    sol = cx - (0.5 * w + w * kayma[..., 0])
    ust = cy - (0.5 * h + h * kayma[..., 1])
    sag = cx + (0.5 * w + w * kayma[..., 2])
    alt = cy + (0.5 * h + h * kayma[..., 3])
    return torch.stack([sol, ust, sag, alt], -1)


baslik("1. FDR: ağırlık işlevi W(n) ve elle örnek")
from transformers.models.d_fine.modeling_d_fine import weighting_function
W32 = W_makale(32)
W_hf = weighting_function(32, torch.tensor([0.5]), torch.tensor([4.0])).numpy() / 4.0
print(f"W(n), N=32, a=0.5, c=0.25: sıfırdan ve HF weighting_function/reg_scale en büyük fark = {np.abs(W32 - W_hf).max():.2e}")
print("W(0), W(1), W(8), W(15), W(16), W(17), W(24), W(31), W(32) = " +
      ", ".join(f"{W32[i]:.4f}" for i in (0, 1, 8, 15, 16, 17, 24, 31, 32)))
adim = np.diff(W32)
print(f"komşu aday aralığı: merkez (n=15->16) {adim[15]:.4f}, kenar (n=1->2) {adim[1]:.4f}, "
      f"n=0->1 {adim[0]:.4f}; W(1)..W(N-1) aralığı (±a) düzgün bölünseydi 2a/(N-2) = {1.0 / 30:.4f}")
print(f"kenar/merkez aralık oranı: {adim[1] / adim[15]:.1f}; merkez adımı düzgün adımdan {1.0 / 30 / adim[15]:.2f} kat ince")

N8 = 8
W8 = W_makale(N8)
print("\nelle örnek N=8: n = " + " ".join(f"{n:7d}" for n in range(N8 + 1)))
print("               W(n) = " + " ".join(f"{x:7.4f}" for x in W8))
for n in (2, 3):
    print(f"  W({n}) = c - c*(a/c+1)^((N-2n)/(N-2)) = 0.25 - 0.25*3^({N8 - 2 * n}/6) = {0.25 - 0.25 * 3 ** ((N8 - 2 * n) / 6):.4f}")

# kenar kod çözme: ilk kutu, 4 kenar dağılımı
ref = torch.tensor([100.0, 80.0, 40.0, 60.0], dtype=torch.float64)      # cx, cy, w, h (piksel)
logit0 = torch.zeros(4, N8 + 1, dtype=torch.float64)
logit0[0] = torch.tensor([0, 0, 0, 1.0, 2.0, 3.0, 2.0, 1.0, 0])             # sol: merkez çevresi
logit0[1] = torch.tensor([0, 0, 0, 0, 1.0, 2.0, 3.0, 1.0, 0])              # üst: biraz dışa (pozitif kayma)
logit0[2] = torch.tensor([0, 0, 0, 0, 3.0, 2.0, 1.0, 0, 0])                # sağ: biraz içe
logit0[3] = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 0.0])                    # alt: düz (belirsiz)
P0 = torch.softmax(logit0, -1)
print("\nkatman 1 dağılımları P(n) (sol, üst, sağ, alt):")
for i, ad in enumerate(("sol", "üst", "sağ", "alt")):
    print(f"  {ad}: " + " ".join(f"{x:.4f}" for x in P0[i].tolist()))
kayma0 = (P0 * torch.as_tensor(W8)).sum(-1)
print("kayma sum_n W(n)P(n) = " + ", ".join(f"{x:.4f}" for x in kayma0.tolist()))
kutu0 = kenar_kod_coz(ref, P0, W8)
print(f"başlangıç kutusu xyxy = {[round(float(v), 2) for v in (ref[0] - ref[2] / 2, ref[1] - ref[3] / 2, ref[0] + ref[2] / 2, ref[1] + ref[3] / 2)]}")
print(f"katman 1 kutu xyxy    = {[round(v, 3) for v in kutu0.tolist()]}")
# katman 2: kalıntı logit (3)
dlog = torch.zeros(4, N8 + 1, dtype=torch.float64)
dlog[0, 4:7] = torch.tensor([1.0, 1.5, 0.0])
dlog[1, 5:8] = torch.tensor([1.0, 1.5, 0.0])
dlog[2, 3:6] = torch.tensor([0.0, 1.0, 1.5])
logit1 = logit0 + dlog
P1 = torch.softmax(logit1, -1)
kutu1 = kenar_kod_coz(ref, P1, W8)
print("katman 2: logit_2 = logit_1 + dlogit (denklem (3))")
for i, ad in enumerate(("sol", "üst", "sağ", "alt")):
    print(f"  {ad}: P2 = " + " ".join(f"{x:.4f}" for x in P1[i].tolist()) +
          f"   kayma {(P1[i] * torch.as_tensor(W8)).sum():.4f}   en büyük olasılık {P0[i].max():.4f} -> {P1[i].max():.4f}")
print(f"katman 2 kutu xyxy    = {[round(v, 3) for v in kutu1.tolist()]}")

# FGL ağırlıkları (5)
phi = 0.17
nsol = int(np.searchsorted(W8, phi) - 1)
nsag = nsol + 1
w_sol = abs(phi - W8[nsag]) / abs(W8[nsol] - W8[nsag])
w_sag = abs(phi - W8[nsol]) / abs(W8[nsol] - W8[nsag])
print(f"\nFGL: hedef kayma phi = {phi}; komşu adaylar n<-={nsol} (W={W8[nsol]:.4f}), n->={nsag} (W={W8[nsag]:.4f})")
print(f"  w_sol = |phi - W(n->)| / |W(n<-) - W(n->)| = {w_sol:.4f}, w_sag = {w_sag:.4f}; toplam {w_sol + w_sag:.4f}")
print(f"  w_sol*W(n<-) + w_sag*W(n->) = {w_sol * W8[nsol] + w_sag * W8[nsag]:.4f} (phi'ye eşit olmalı)")
iou_k = 0.8
for ad, P in (("katman 1", P0[0]), ("katman 2", P1[0])):
    ce = w_sol * -math.log(P[nsol]) + w_sag * -math.log(P[nsag])
    print(f"  sol kenar, {ad}: CE terimi = {ce:.4f}; IoU ağırlıklı = {iou_k * ce:.4f}")

# DDF ağırlıkları (6)
Km, Ku = 3, 5
alfa = 0.8 * math.sqrt(Km) / (math.sqrt(Km) + math.sqrt(Ku))
beta = 0.2 * math.sqrt(Ku) / (math.sqrt(Km) + math.sqrt(Ku))
print(f"\nDDF (6): Km={Km}, Ku={Ku}: eşleşen için alfa = IoU*sqrt(Km)/(sqrt(Km)+sqrt(Ku)) = 0.8*{math.sqrt(Km):.4f}/{math.sqrt(Km) + math.sqrt(Ku):.4f} = {alfa:.4f}")
print(f"  eşleşmeyen için beta = Conf*sqrt(Ku)/(sqrt(Km)+sqrt(Ku)) = 0.2*{math.sqrt(Ku):.4f}/{math.sqrt(Km) + math.sqrt(Ku):.4f} = {beta:.4f}")
T = 5.0
pt = torch.softmax(logit1[0] / T, -1)     # öğretmen: son katman
ps = torch.softmax(logit0[0] / T, -1)     # öğrenci: sığ katman
kl = (pt * (pt.log() - ps.log())).sum().item()
print(f"  KL(öğretmen || öğrenci), T={T:g}, sol kenar: {kl:.5f}; T^2 ile çarpılmış {T * T * kl:.5f}")

# ================================================================== modeller ve veri
from transformers import AutoImageProcessor, DFineForObjectDetection, RTDetrForObjectDetection
baslik("Veri ve modeller")
gt = json.load(open(VERI / "annotations" / "instances_val2017.json", encoding="utf-8"))
img_bilgi = sorted(gt["images"], key=lambda r: r["id"])
adlar_coco = {c["name"]: c["id"] for c in gt["categories"]}
N_DEG = 12 if HIZLI else 500
NS = min(100, N_DEG)
ids500 = [r["id"] for r in img_bilgi[:N_DEG]]
bilgi = {r["id"]: r for r in img_bilgi}
print(f"COCO val2017 ilk {N_DEG} görüntü (kimliğe göre sıralı); değerlendirme: pycocotools (Ders 0014 pycoco)")

rt = RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r18vd").to(cihaz).eval()
df = DFineForObjectDetection.from_pretrained("ustc-community/dfine-nano-coco").to(cihaz).eval()
for ad, m in (("RT-DETR-R18", rt), ("D-FINE-nano", df)):
    print(f"{ad}: {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M parametre, {m.config.decoder_layers} çözücü katman, {m.config.num_queries} sorgu")
sinif_kimlik = [c["id"] for c in sorted(gt["categories"], key=lambda c: c["id"])]
assert len(sinif_kimlik) == 80
ad_ayni = sum(rt.config.id2label[i] == df.config.id2label[i] for i in range(80))
ad_gt = sum(rt.config.id2label[i] == c["name"] for i, c in enumerate(sorted(gt["categories"], key=lambda c: c["id"])))
print(f"sınıf eşlemesi: HF sınıf i -> sıralı COCO kimliği i; iki modelin adları aynı: {ad_ayni}/80; COCO adıyla birebir aynı: {ad_gt}/80 (fark: darknet adları, ör. motorbike)")
sinif_kimlik = torch.tensor(sinif_kimlik)
print(f"RT-DETR anchor_image_size = {rt.config.anchor_image_size}")
rt.config.anchor_image_size = None
proc = AutoImageProcessor.from_pretrained("PekingU/rtdetr_r18vd")
print(f"işlemci: boyut {proc.size}, normalleştirme {proc.do_normalize}")

_onbellek = {}


def yukle(i, res):
    """uint8 (3,res,res) tensör; PIL çift doğrusal yeniden boyutlama."""
    k = (i, res)
    if k not in _onbellek:
        im = Image.open(VERI / "val2017" / bilgi[i]["file_name"]).convert("RGB").resize((res, res), Image.BILINEAR)
        _onbellek[k] = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)
    return _onbellek[k]


im0 = Image.open(VERI / "val2017" / bilgi[ids500[0]]["file_name"]).convert("RGB")
ref_t = proc(images=im0, return_tensors="pt")["pixel_values"][0]
fark = (ref_t - yukle(ids500[0], 640).float() / 255).abs()
print(f"kendi ön işlemimiz ile HF işlemcisi: en büyük fark {fark.max():.4f}, ortalama {fark.mean():.5f}")


@torch.inference_mode()
def tahmin_katmanlar(model, tur, ids, res=640, bs=25, num_queries=None):
    """Dönüş: logit (n, L, Q, 80), kutu cxcywh (n, L, Q, 4); L = çözücü katman sayısı; CPU."""
    if num_queries is not None:
        model.config.num_queries = num_queries
    if tur == "df":
        model.model.decoder.training = True          # yalnız çözücünün bayrağı: her katman çıktısını saklar
    L, B = [], []
    for s in range(0, len(ids), bs):
        x = torch.stack([yukle(i, res) for i in ids[s:s + bs]]).to(cihaz).float() / 255
        o = model(pixel_values=x)
        if tur == "df":
            L.append(o.intermediate_logits[:, 1:].float().cpu())
            B.append(o.intermediate_reference_points[:, 1:].float().cpu())
        else:
            L.append(o.intermediate_logits.float().cpu())
            B.append(o.intermediate_reference_points.float().cpu())
    if tur == "df":
        model.model.decoder.training = False
    return torch.cat(L), torch.cat(B)


def coco_tespit(logit, kutu, ids, nms=None, k=300):
    """logit (n,Q,80), kutu (n,Q,4) cxcywh normalize. Dönüş: COCO tespit listesi."""
    out = []
    n, Q, C = logit.shape
    for j, i in enumerate(ids):
        sk = logit[j].sigmoid().flatten()
        s, idx = sk.topk(min(k, sk.numel()))
        q, c = idx // C, idx % C
        b = kutu[j][q]
        W, H = bilgi[i]["width"], bilgi[i]["height"]
        xyxy = torch.stack([(b[:, 0] - b[:, 2] / 2) * W, (b[:, 1] - b[:, 3] / 2) * H,
                            (b[:, 0] + b[:, 2] / 2) * W, (b[:, 1] + b[:, 3] / 2) * H], -1)
        if nms is not None:
            kp = batched_nms(xyxy, s, c, nms)
            xyxy, s, c = xyxy[kp], s[kp], c[kp]
        for bb, ss, cc in zip(xyxy.tolist(), s.tolist(), c.tolist()):
            out.append({"image_id": i, "category_id": int(sinif_kimlik[cc]), "score": ss,
                        "bbox": [bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1]]})
    return out


def ap_hesapla(logit, kutu, ids, nms=None):
    e = d14.pycoco(gt, coco_tespit(logit, kutu, ids, nms), img_ids=ids)
    return e.stats[0] * 100, e.stats[1] * 100, e.stats[3] * 100


# ================================================================== 2. D-FINE katman katman
baslik("2. D-FINE-nano: FDR katman katman")
t0 = time.time()
lg_df, bx_df = tahmin_katmanlar(df, "df", ids500)
print(f"çıkarım {time.time() - t0:.1f} sn; çıktı biçimi: logit {tuple(lg_df.shape)}, kutu {tuple(bx_df.shape)}")
# HF'nin kendi son çıktısı ile aynı mı (hile yok mu)? Aynı 25 görüntü, aynı yığın boyu; sorgu sırası
# yakın skorlarda sayısal gürültüyle değişebilir: sıralı skorları ve AP'yi karşılaştır.
with torch.inference_mode():
    x = torch.stack([yukle(i, 640) for i in ids500[:25]]).to(cihaz).float() / 255
    o = df(pixel_values=x)
ss_n = o.logits.float().cpu().sigmoid().flatten(1).sort(1, descending=True).values[:, :300]
ss_h = lg_df[:25, -1].sigmoid().flatten(1).sort(1, descending=True).values[:, :300]
print(f"hile (çözücü bayrağı) ile son katman = normal çıkarım? aynı 25 görüntüde ilk 300 sıralı skor farkı {(ss_n - ss_h).abs().max():.2e}; "
      f"elementwise logit farkı {(o.logits.float().cpu() - lg_df[:25, -1]).abs().max():.2e} (sorgu sırası yakın skorlarda değişebilir)")
_n = [coco_tespit(o.logits.float().cpu()[:25], o.pred_boxes.float().cpu()[:25], ids500[:25]), coco_tespit(lg_df[:25, -1], bx_df[:25, -1], ids500[:25])]
_ap = [d14.pycoco(gt, d, img_ids=ids500[:25]).stats[0] * 100 for d in _n]
print(f"aynı 25 görüntüde AP: normal çıkarım {_ap[0]:.3f}, hile {_ap[1]:.3f}")

# kenar kod çözmeyi sıfırdan yeniden kur (denklem (2), (3), (4))
with torch.inference_mode():
    df.model.decoder.training = True
    o = df(pixel_values=x)
    df.model.decoder.training = False
ref0 = o.intermediate_reference_points[:, 0].double()          # ilk kutu (geleneksel başlık + ön başlık)
mx = 0.0
for l in range(1, o.intermediate_predicted_corners.shape[1] + 1):
    kor = o.intermediate_predicted_corners[:, l - 1].double()
    P = torch.softmax(kor.reshape(*kor.shape[:2], 4, 33), -1)
    b = kenar_kod_coz(ref0, P, W32)
    hf = o.intermediate_reference_points[:, l].double()
    hf_xyxy = torch.stack([hf[..., 0] - hf[..., 2] / 2, hf[..., 1] - hf[..., 3] / 2, hf[..., 0] + hf[..., 2] / 2, hf[..., 1] + hf[..., 3] / 2], -1)
    fk = (b - hf_xyxy).abs().max().item()
    mx = max(mx, fk)
    print(f"  katman {l}: kendi kenar kod çözmemiz ile HF kutusu en büyük fark {fk:.2e}")
print(f"kalıntı logit (3): katman 2 logit'i = HF'nin katman 2 çıktısı; kenar kod çözme farkı {mx:.1e} (float64 kod çözme, float32 ağ çıktısı)")

# dağılımın keskinleşmesi ve kutunun oturması (güvenli son tahminler: skor > 0,5)
with torch.inference_mode():
    df.model.decoder.training = True
    xs = torch.stack([yukle(i, 640) for i in ids500[:NS]]).to(cihaz).float() / 255
    ent = {1: [], 2: [], 3: []}; mxp = {1: [], 2: [], 3: []}; iou_l = {0: [], 1: [], 2: []}
    for s in range(0, NS, 25):
        o = df(pixel_values=xs[s:s + 25])
        sc = o.intermediate_logits[:, -1].sigmoid().max(-1).values
        guv = sc > 0.5
        son = o.intermediate_reference_points[:, -1]
        for l in range(1, 4):
            kor = o.intermediate_predicted_corners[:, l - 1]
            P = torch.softmax(kor.reshape(*kor.shape[:2], 4, 33).float(), -1)
            e = -(P * (P + 1e-12).log()).sum(-1)
            ent[l].append(e[guv].flatten().cpu()); mxp[l].append(P.max(-1).values[guv].flatten().cpu())
        def xyxy(b): return torch.stack([b[..., 0] - b[..., 2] / 2, b[..., 1] - b[..., 3] / 2, b[..., 0] + b[..., 2] / 2, b[..., 1] + b[..., 3] / 2], -1)
        for l in range(0, 3):
            a = xyxy(o.intermediate_reference_points[:, l])[guv]; b = xyxy(son)[guv]
            iou_l[l].append(box_iou(a, b).diag().cpu() if a.shape[0] < 4000 else torch.zeros(0))
    df.model.decoder.training = False
n_guv = sum(len(t) for t in iou_l[0])
print(f"{NS} görüntüde son katmanda skoru > 0.5 olan {n_guv} tahmin:")
for l in (1, 2, 3):
    print(f"  katman {l}: kenar dağılımının entropisi ortalama {torch.cat(ent[l]).mean():.3f} nat (düzgün dağılım: ln 33 = {math.log(33):.3f}), "
          f"en büyük olasılık ortalama {torch.cat(mxp[l]).mean():.3f}")
for l, ad in ((0, "ilk kutu"), (1, "katman 1"), (2, "katman 2")):
    v = torch.cat(iou_l[l])
    print(f"  {ad} kutusu ile son kutunun IoU'su: ortalama {v.mean():.4f}, %5 alt dilim {v.quantile(0.05):.4f}")

ap_df = []
for l in range(3):
    ap_df.append(ap_hesapla(lg_df[:, l], bx_df[:, l], ids500))
    print(f"D-FINE-nano, çözücü katman {l + 1}/3 çıktısı ({N_DEG} görüntü): AP {ap_df[-1][0]:.2f}, AP50 {ap_df[-1][1]:.2f}, AP_küçük {ap_df[-1][2]:.2f}")
ap_df_nms = ap_hesapla(lg_df[:, -1], bx_df[:, -1], ids500, nms=0.7)
print(f"D-FINE-nano son katman + NMS (IoU 0.7, sınıf bazlı): AP {ap_df_nms[0]:.2f} (NMS'siz {ap_df[-1][0]:.2f}; fark {ap_df_nms[0] - ap_df[-1][0]:+.2f})")

# ================================================================== 3. RT-DETR
baslik("3. RT-DETR-R18: hibrit kodlayıcı, sorgu seçimi, katman başına AP")
kayit = {}
def kanca(ad):
    def f(m, a, o):
        kayit[ad] = o
    return f
h1 = rt.model.encoder.register_forward_hook(kanca("kodlayici"))
with torch.inference_mode():
    xx = torch.stack([yukle(i, 640) for i in ids500[:2]]).to(cihaz).float() / 255
    ort = rt(pixel_values=xx)
h1.remove()
fm = kayit["kodlayici"].last_hidden_state if hasattr(kayit["kodlayici"], "last_hidden_state") else kayit["kodlayici"][0]
sekil = [tuple(t.shape[-2:]) for t in fm]
print(f"kodlayıcı çıktısı (S3, S4, S5): {[tuple(t.shape) for t in fm]}")
tok = [h * w for h, w in sekil]
print(f"belirteç sayıları: S3 {tok[0]}, S4 {tok[1]}, S5 {tok[2]}; toplam {sum(tok)}")
print(f"dikkat matrisi girdisi: çok ölçekli öz-dikkat {sum(tok)}^2 = {sum(tok) ** 2:,}; AIFI (yalnız S5) {tok[2]}^2 = {tok[2] ** 2:,}; oran {sum(tok) ** 2 / tok[2] ** 2:.0f}".replace(",", "."))
print(f"yalnız S4 (ölçek içi) {tok[1]}^2 = {tok[1] ** 2:,}; S3 {tok[0]}^2 = {tok[0] ** 2:,}".replace(",", "."))
print(f"AIFI yalnız S5'te: belirteç oranı S5/toplam = {tok[2] / sum(tok):.4f}")


@torch.inference_mode()
def dikkat_sure(n_tok, d=256, bas=8, tekrar=50):
    m = nn.TransformerEncoderLayer(d, bas, 1024, dropout=0.0, batch_first=True).to(cihaz).eval()
    x = torch.randn(1, n_tok, d, device=cihaz)
    for _ in range(10): m(x)
    sync(); ts = []
    for _ in range(tekrar):
        t = time.perf_counter(); m(x); sync(); ts.append(time.perf_counter() - t)
    return float(np.median(ts)) * 1000


s_aifi = dikkat_sure(tok[2]); s_cok = dikkat_sure(sum(tok))
print(f"tek dönüştürücü kodlayıcı katmanı (d=256, 8 baş, FFN 1024, GPU, FP32, batch 1): AIFI {tok[2]} belirteç {s_aifi:.2f} ms; "
      f"üç ölçek birlikte {sum(tok)} belirteç {s_cok:.2f} ms; oran {s_cok / s_aifi:.1f}")

# sorgu seçimi ölçümü: kodlayıcı üst-K özelliğinin skoru ile kutu kalitesi (IoU)
def gt_kutular(i):
    W, H = bilgi[i]["width"], bilgi[i]["height"]
    rows = [a for a in gt["annotations"] if a["image_id"] == i and not a["iscrowd"]]
    return rows, W, H
ann_by = {}
for a in gt["annotations"]:
    if not a["iscrowd"]:
        ann_by.setdefault(a["image_id"], []).append(a)
kimlik_sinif = {int(k): j for j, k in enumerate(sinif_kimlik.tolist())}
sk_all, iou_all, sk_dec, iou_dec = [], [], [], []
with torch.inference_mode():
    for s in range(0, NS, 25):
        ids = ids500[s:s + 25]
        x = torch.stack([yukle(i, 640) for i in ids]).to(cihaz).float() / 255
        o = rt(pixel_values=x)
        for j, i in enumerate(ids):
            W, H = bilgi[i]["width"], bilgi[i]["height"]
            gtb = [(kimlik_sinif[a["category_id"]], a["bbox"]) for a in ann_by.get(i, [])]
            if not gtb: continue
            gb = torch.tensor([[b[0] / W, b[1] / H, (b[0] + b[2]) / W, (b[1] + b[3]) / H] for _, b in gtb])
            gc = torch.tensor([c for c, _ in gtb])
            for (lg, bx, ls_s, ls_i) in ((o.enc_topk_logits[j].float().cpu(), o.enc_topk_bboxes[j].float().cpu(), sk_all, iou_all),
                                         (o.logits[j].float().cpu(), o.pred_boxes[j].float().cpu(), sk_dec, iou_dec)):
                sc, cl = lg.sigmoid().max(-1)
                bb = torch.stack([bx[:, 0] - bx[:, 2] / 2, bx[:, 1] - bx[:, 3] / 2, bx[:, 0] + bx[:, 2] / 2, bx[:, 1] + bx[:, 3] / 2], -1)
                iu = box_iou(bb, gb)
                iu = torch.where(cl[:, None] == gc[None], iu, torch.zeros_like(iu)).max(1).values   # aynı sınıftan en iyi IoU
                ls_s.append(sc); ls_i.append(iu)
sk_all, iou_all, sk_dec, iou_dec = map(torch.cat, (sk_all, iou_all, sk_dec, iou_dec))
def spearman(a, b):
    ra = a.argsort().argsort().float(); rb = b.argsort().argsort().float()
    return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1])
for ad, sc, iu in (("kodlayıcı üst-300 (seçilen sorgular)", sk_all, iou_all), ("çözücü son katman", sk_dec, iou_dec)):
    guv = sc > 0.5
    print(f"{ad}: {len(sc)} sorgu; skor>0.5 oranı {guv.float().mean() * 100:.2f}%; skor>0.5 ve IoU>0.5 oranı {(guv & (iu > 0.5)).float().mean() * 100:.2f}%; "
          f"skor>0.5 içinde IoU>0.5 payı {(iu[guv] > 0.5).float().mean() * 100:.1f}%; Spearman(skor, IoU) = {spearman(sc, iu):.3f}")

lg_rt, bx_rt = tahmin_katmanlar(rt, "rt", ids500)
ap_rt = []
for l in range(3):
    ap_rt.append(ap_hesapla(lg_rt[:, l], bx_rt[:, l], ids500))
    print(f"RT-DETR-R18, çözücü katman {l + 1}/3 çıktısı ({N_DEG} görüntü): AP {ap_rt[-1][0]:.2f}, AP50 {ap_rt[-1][1]:.2f}, AP_küçük {ap_rt[-1][2]:.2f}")
ap_rt_nms = ap_hesapla(lg_rt[:, -1], bx_rt[:, -1], ids500, nms=0.7)
print(f"RT-DETR-R18 son katman + NMS (IoU 0.7, sınıf bazlı): AP {ap_rt_nms[0]:.2f} (NMS'siz {ap_rt[-1][0]:.2f}; fark {ap_rt_nms[0] - ap_rt[-1][0]:+.2f})")

# ================================================================== 4. Gecikme
baslik("4. Gecikme: NMS dahil ve hariç (batch 1, 640x640, RTX 5070 Ti)")


def gpu_sessiz(bekle=30):
    """Başka süreç GPU'yu kullanıyorsa gecikme ölçümü bozulur: kullanım < %15 olana dek bekle (en çok `bekle` sn)."""
    import subprocess
    if cihaz != "cuda":
        return
    t = time.time()
    while True:
        u = int(subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True).stdout.strip().splitlines()[0])
        if u < 15 or time.time() - t > bekle:
            print(f"GPU kullanımı (ölçüm öncesi, nvidia-smi): %{u}; {time.time() - t:.0f} sn beklendi")
            return
        time.sleep(5)


gpu_sessiz()
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression


x32 = (yukle(ids500[3], 640).float() / 255)[None].to(cihaz)
y11 = YOLO(str(KOK / "agirlik" / "ultralytics" / "yolo11n.pt")).model.to(cihaz).eval()
y26 = YOLO(str(KOK / "agirlik" / "ultralytics" / "yolo26n.pt")).model.to(cihaz).eval()
y26.model[-1].end2end = True
print(f"parametre (M): YOLO11n {sum(p.numel() for p in y11.parameters()) / 1e6:.2f}, YOLO26n {sum(p.numel() for p in y26.parameters()) / 1e6:.2f}")


def detr_sonisle(o):
    sk = o.logits.float().sigmoid().flatten(1)
    s, idx = sk.topk(300, dim=1)
    return s, idx


def detr_nms(o):
    s, idx = detr_sonisle(o)
    b = o.pred_boxes.float()
    q = idx // 80; c = idx % 80
    bb = torch.gather(b, 1, q[..., None].expand(-1, -1, 4))[0]
    xyxy = torch.stack([bb[:, 0] - bb[:, 2] / 2, bb[:, 1] - bb[:, 3] / 2, bb[:, 0] + bb[:, 2] / 2, bb[:, 1] + bb[:, 3] / 2], -1) * 640
    return batched_nms(xyxy, s[0], c[0], 0.7)


def olc_coklu(fns, rounds=15, per=8):
    """Paylaşımlı GPU'da çekişmeye dayanıklı ölçüm: yapılandırmalar tur tur dönüşümlü ölçülür; her biri için
    zamana yayılmış rounds*per örnek toplanır. Dönüş: ad -> (en küçük, ortanca, p90) ms."""
    if HIZLI:
        rounds, per = 2, 2
    ts = {k: [] for k in fns}
    with torch.inference_mode():
        for f in fns.values():
            for _ in range(3 if not HIZLI else 1): f()
        sync()
        for _ in range(rounds):
            for k, f in fns.items():
                for _ in range(per):
                    t = time.perf_counter(); f(); sync(); ts[k].append((time.perf_counter() - t) * 1000)
    return {k: (float(np.min(v)), float(np.median(v)), float(np.percentile(v, 90))) for k, v in ts.items()}


gec = {}
for dtype in ((torch.float32,) if cihaz == "cpu" else (torch.float32, torch.float16)):
    ad = "FP32" if dtype == torch.float32 else "FP16"
    xin = x32.to(dtype)
    for m in (y11, y26, rt, df): m.to(dtype)
    fns = {("YOLO11n", "model"): lambda: y11(xin), ("YOLO26n (NMS'siz uç)", "model"): lambda: y26(xin)}
    for isim, mm in (("RT-DETR-R18", rt), ("D-FINE-nano", df)):
        fns[(isim, "model")] = lambda mm=mm: mm(pixel_values=xin)
        fns[(isim, "model+topk")] = lambda mm=mm: detr_sonisle(mm(pixel_values=xin))
        fns[(isim, "model+topk+NMS")] = lambda mm=mm: detr_nms(mm(pixel_values=xin))
    for (isim, asama), v in olc_coklu(fns).items():
        gec[(isim, ad, asama)] = v
    for m in (y11, y26, rt, df): m.to(torch.float32)

# YOLO11n: NMS maliyeti, gerçek görüntülerde, aday sayısına göre
raw_list = []
with torch.inference_mode():
    for i in ids500[:min(30, N_DEG)]:
        xi = (yukle(i, 640).float() / 255)[None].to(cihaz)
        raw_list.append(y11(xi)[0].float())
for conf in (0.001, 0.25):
    ts, ns, tmin = [], [], []
    with torch.inference_mode():
        for raw in raw_list:
            for _ in range(3): non_max_suppression(raw.clone(), conf, 0.7, max_det=300)
            tt = []
            for _ in range(5):
                sync(); t = time.perf_counter()
                r = non_max_suppression(raw.clone(), conf, 0.7, max_det=300)
                sync(); tt.append((time.perf_counter() - t) * 1000)
            ts.append(np.median(tt)); tmin.append(np.min(tt)); ns.append(int((raw[0, 4:].max(0).values > conf).sum()))
    gec[("YOLO11n", "FP32", f"NMS conf={conf}")] = (float(np.min(tmin)), float(np.median(ts)), float(np.percentile(ts, 90)))
    print(f"YOLO11n NMS (IoU 0.7), güven eşiği {conf}: ortanca aday sayısı {int(np.median(ns))}/8400, NMS süresi en küçük {np.min(tmin):.2f}, ortanca {np.median(ts):.2f} ms (p90 {np.percentile(ts, 90):.2f})")

print("\nmodel | duyarlılık | aşama | en küçük ms | ortanca ms | p90 ms   (GPU paylaşımlı: en küçük değer çekişmesiz duruma en yakın tahmindir)")
for (a, b, c), (m0, m50, p90) in gec.items():
    print(f"{a} | {b} | {c} | {m0:.2f} | {m50:.2f} | {p90:.2f}")
for dt in (("FP32",) if cihaz == "cpu" else ("FP32", "FP16")):
    t_y = gec[("YOLO11n", dt, "model")][0]
    print(f"{dt} (en küçük ms): YOLO11n model + NMS(conf 0.001) = {t_y + gec[('YOLO11n', 'FP32', 'NMS conf=0.001')][0]:.2f} ms (yalnız model {t_y:.2f}); "
          f"RT-DETR-R18 model+topk = {gec[('RT-DETR-R18', dt, 'model+topk')][0]:.2f} ms; D-FINE-nano model+topk = {gec[('D-FINE-nano', dt, 'model+topk')][0]:.2f} ms")

# ================================================================== 5. RF-DETR düğmeleri
baslik("5. Eğitimsiz düğmeler: çözünürlük x sorgu x çözücü katmanı (RT-DETR-R18 üzerinde), Pareto cephesi")
gpu_sessiz(20)
print("RF-DETR (makale Ek A): 11 çözünürlük x 7 yama boyu x 7 çözücü katmanı x 3 pencere x 4 sorgu = "
      f"{11 * 7 * 7 * 3 * 4} yapılandırma; bizim ızgara 3 x 3 x 3 = 27 (yalnız çıkarım düğmeleri; yama ve pencere RT-DETR'de yok)")
RES = (384, 512, 640)
SORGU = (100, 200, 300)
ids200 = ids500[:8] if HIZLI else ids500[:200]
nok = []
for res in RES:
    for q in SORGU:
        lg, bx = tahmin_katmanlar(rt, "rt", ids200, res=res, num_queries=q)
        for l in range(3):
            ap = ap_hesapla(lg[:, l], bx[:, l], ids200)[0]
            nok.append({"res": res, "q": q, "k": l + 1, "ap": ap})
rt.config.num_queries = 300


def ayar_calistir(res, q, k, xin):
    orig = rt.model.decoder.layers
    rt.model.decoder.layers = nn.ModuleList(list(orig)[:k])
    rt.config.num_queries = q
    try:
        rt(pixel_values=xin)
    finally:
        rt.model.decoder.layers = orig
        rt.config.num_queries = 300


_girdi = {r: torch.zeros(1, 3, r, r, device=cihaz) for r in RES}
_gec = olc_coklu({(n_["res"], n_["q"], n_["k"]): (lambda n_=n_: ayar_calistir(n_["res"], n_["q"], n_["k"], _girdi[n_["res"]])) for n_ in nok},
                 rounds=12, per=4)
for n_ in nok:
    n_["ms"] = _gec[(n_["res"], n_["q"], n_["k"])][0]
def pareto(noktalar):
    sirali = sorted(noktalar, key=lambda p: (p["ms"], -p["ap"]))
    on, en = [], -1.0
    for p in sirali:
        if p["ap"] > en:
            on.append(p); en = p["ap"]
    return on
pc = pareto(nok)
print(f"200 görüntü, AP ve gecikme (FP32, batch 1); 27 yapılandırmadan Pareto cephesi {len(pc)} nokta:")
for p in pc:
    print(f"  çözünürlük {p['res']}, sorgu {p['q']}, katman {p['k']}: AP {p['ap']:.2f}, gecikme(en küçük) {p['ms']:.2f} ms")
tam = [p for p in nok if p["res"] == 640 and p["q"] == 300 and p["k"] == 3][0]
print(f"tam yapılandırma (640, 300, 3): AP {tam['ap']:.2f}, {tam['ms']:.2f} ms")
hizli = [p for p in pc if p["ms"] < tam["ms"] * 0.8]
if hizli:
    b = max(hizli, key=lambda p: p["ap"])
    print(f"gecikmeyi %20 azaltan en iyi nokta: ({b['res']}, {b['q']}, {b['k']}): AP {b['ap']:.2f} ({b['ap'] - tam['ap']:+.2f}), {b['ms']:.2f} ms")
dom = sum(1 for p in nok if p not in pc)
print(f"cepheye girmeyen (baskın) nokta sayısı: {dom} / 27")
# düğmelerin ayrı ayrı etkisi (diğerleri tam)
for ad, sec in (("çözünürlük", lambda p: p["q"] == 300 and p["k"] == 3), ("sorgu", lambda p: p["res"] == 640 and p["k"] == 3),
                ("katman", lambda p: p["res"] == 640 and p["q"] == 300)):
    print(f"yalnız {ad} düğmesi: " + "; ".join(
        f"{({'çözünürlük': p['res'], 'sorgu': p['q'], 'katman': p['k']}[ad])}: AP {p['ap']:.2f}, {p['ms']:.2f} ms" for p in nok if sec(p)))

# belirteç ve dikkat aritmetiği (RF-DETR düğmeleri: çözünürlük r, yama p, pencere sayısı w)
print("\nViT belirteç sayısı T = (r/p)^2; tam dikkat T^2; w pencereli dikkat T^2/w (T, w'ye bölünür):")
for r, p, w in ((384, 16, 1), (384, 16, 4), (640, 16, 1), (640, 16, 4), (640, 8, 4), (960, 16, 4)):
    T = (r // p) ** 2
    g = f"{T * T // w:,}".replace(",", ".")
    print(f"  r={r}, p={p}, w={w}: T={T}, dikkat girdisi T^2/w = {g}")

# ================================================================== Şekil
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
n = np.arange(33)
ax[0].plot(n, W32, "o-", ms=3, label="W(n) (a=0,5, c=0,25)")
ax[0].plot(n, np.linspace(-1, 1, 33), "--", color="gray", label="düzgün aralık")
ax[0].set_xlabel("aday n"); ax[0].set_ylabel("kenar kayması W(n) (kutu boyutu birimi)"); ax[0].legend(); ax[0].set_title("FDR ağırlık işlevi")
ms_ = [gec[("YOLO11n", "FP32", "model")][0], gec[("YOLO11n", "FP32", "model")][0] + gec[("YOLO11n", "FP32", "NMS conf=0.001")][0],
       gec[("YOLO11n", "FP32", "model")][0] + gec[("YOLO11n", "FP32", "NMS conf=0.25")][0], gec[("YOLO26n (NMS'siz uç)", "FP32", "model")][0],
       gec[("RT-DETR-R18", "FP32", "model+topk")][0], gec[("D-FINE-nano", "FP32", "model+topk")][0]]
et = ["YOLO11n\nmodel", "YOLO11n\n+NMS 0,001", "YOLO11n\n+NMS 0,25", "YOLO26n\nuçtan uca", "RT-DETR\nR18", "D-FINE\nnano"]
ax[1].bar(range(6), ms_, color=["#888", "#c55", "#c88", "#58a", "#5a5", "#5a8"])
ax[1].set_xticks(range(6)); ax[1].set_xticklabels(et, fontsize=7); ax[1].set_ylabel("ortanca gecikme (ms), FP32"); ax[1].set_title("NMS dahil / hariç")
ax[2].scatter([p["ms"] for p in nok], [p["ap"] for p in nok], c="lightgray", edgecolors="gray", label="27 yapılandırma")
ax[2].plot([p["ms"] for p in pc], [p["ap"] for p in pc], "o-", color="C3", label="Pareto cephesi")
ax[2].set_xlabel("gecikme (ms)"); ax[2].set_ylabel("AP (200 görüntü)"); ax[2].legend(); ax[2].set_title("Eğitimsiz düğmeler: RT-DETR-R18")
fig.tight_layout(); fig.savefig(CIKTI / "0020_fdr_pareto.png", dpi=110)
print(f"\nşekil: {CIKTI / '0020_fdr_pareto.png'}")
print(f"Toplam süre: {time.time() - t_bas:.1f} sn")
