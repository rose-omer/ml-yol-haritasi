"""Ders 0019 - DETR: küme tahmini ile tespit.

Bölümler:
  1. 2B sinüs konum kodlaması: sıfırdan, elle örnek, HF DetrSinePositionEmbedding ile karşılaştırma
  2. GIoU sıfırdan (elle örnek, torchvision ile karşılaştırma)
  3. Eşleme maliyeti + Macar kaybı (Ders 0018 macar_n3 ile): elle örnek, permütasyon değişmezliği
  4. Önceden eğitilmiş DETR (facebook/detr-resnet-50): sorgu tahminleri, yardımcı kayıplar, NMS gereksizliği,
     HF kaybıyla karşılaştırma, katmanlar arası eşleme kararlılığı, bire-bir / bire-çok sayımı
  5. Deforme dikkat: elle örnek, grid_sample ile doğrulama, karmaşıklık sayıları
  6. Gürültülü sorgular (denoising) için gösterim
Çalıştırma (GPU): python araclar/gpu_calistir.py <python> asama-5/kod/0019_detr_kume_tahmini.py
"""
import ast
import os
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
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torchvision.ops import batched_nms, box_convert, generalized_box_iou, box_iou

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOD.parent / "veri" / "coco"
sys.stdout.reconfigure(encoding="utf-8")
t_bas = time.time()
torch.manual_seed(0)
rng = np.random.default_rng(0)
cihaz = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- Ders 0018 işlevlerini içe aktar
# 0018 betiği modül düzeyinde kod çalıştırır; yalnız işlev tanımlarını alıyoruz.
def ders18_islevleri(adlar):
    kaynak = (KOD / "0018_macar_atama.py").read_text(encoding="utf-8")
    agac = ast.parse(kaynak)
    secili = [n for n in agac.body if isinstance(n, ast.FunctionDef) and n.name in adlar]
    mod = ast.Module(body=secili, type_ignores=[])
    ad = {"np": np}
    exec(compile(mod, "0018_macar_atama.py", "exec"), ad)
    return [ad[a] for a in adlar]


macar_n3, = ders18_islevleri(["macar_n3"])


def eslestir(C):
    """Maliyet matrisi (sorgu x gerçek nesne). Dönüş: sorgu -> nesne (eşlenmeyen -1), Ders 0018 macar_n3."""
    es, _, _, _ = macar_n3(C)
    return es


# ================================================================ 1. 2B sinüs konum kodlaması
print("=== 1. 2B sinüs konum kodlaması ===")


def sinus_konum(H, W, nf, temperature=10000.0, scale=2 * math.pi, eps=1e-6):
    """Çıktı (2*nf, H, W): önce y kanalları, sonra x kanalları (DETR §A.4, normalize=True)."""
    y = np.arange(1, H + 1, dtype=np.float64)[:, None] * np.ones((1, W))
    x = np.ones((H, 1)) * np.arange(1, W + 1, dtype=np.float64)[None, :]
    y = y / (H + eps) * scale
    x = x / (W + eps) * scale
    i = np.arange(nf)
    dim_t = temperature ** (2 * (i // 2) / nf)

    def kodla(e):
        a = e[:, :, None] / dim_t
        out = np.empty_like(a)
        out[:, :, 0::2] = np.sin(a[:, :, 0::2])
        out[:, :, 1::2] = np.cos(a[:, :, 1::2])
        return out

    pos = np.concatenate([kodla(y), kodla(x)], axis=2)
    return pos.transpose(2, 0, 1)


P_k = sinus_konum(2, 3, 4)
print("küçük örnek: H=2, W=3, d=8 (her eksen için 4 kanal)")
print("dim_t = 10000^(2*(i//2)/4) =", np.round(10000.0 ** (2 * (np.arange(4) // 2) / 4), 4).tolist())
print("konum (satır 0, sütun 0) 8 kanal:", np.round(P_k[:, 0, 0], 4).tolist())
print("konum (satır 1, sütun 2) 8 kanal:", np.round(P_k[:, 1, 2], 4).tolist())
from transformers.models.detr.modeling_detr import DetrSinePositionEmbedding
hf_pe = DetrSinePositionEmbedding(num_position_features=128, temperature=10000, normalize=True)
hata_pe = 0.0
for (H, W) in [(25, 34), (50, 67), (13, 20)]:
    a = sinus_konum(H, W, 128)
    b = hf_pe(torch.Size([1, 256, H, W]), "cpu", torch.float64)[0].numpy()
    hata_pe = max(hata_pe, float(np.abs(a - b).max()))
print(f"HF DetrSinePositionEmbedding ile en büyük mutlak fark (3 boyut, d=256): {hata_pe:.2e}")
# komşu konumların benzerliği (iç çarpım) mesafeyle azalır
P = sinus_konum(25, 34, 128).reshape(256, -1)
Pn = P / np.linalg.norm(P, axis=0, keepdims=True)
merkez = 12 * 34 + 17
print("d=256, 25x34 ızgara, merkez konumla kosinüs benzerliği: kendisi %.3f, 1 sütun yan %.3f, 5 sütun yan %.3f, "
      "köşe (0,0) %.3f" % (Pn[:, merkez] @ Pn[:, merkez], Pn[:, merkez] @ Pn[:, merkez + 1],
                           Pn[:, merkez] @ Pn[:, merkez + 5], Pn[:, merkez] @ Pn[:, 0]))


# ================================================================ 2. GIoU sıfırdan
print("\n=== 2. GIoU ===")


def cxcywh_xyxy(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def giou_cift(a, b):
    """a (N,4), b (M,4) xyxy -> (iou, giou) (N,M). Sıfırdan."""
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    kes = wh[..., 0] * wh[..., 1]
    birlesim = aa[:, None] + ab[None, :] - kes
    iou = kes / birlesim
    lt2 = torch.min(a[:, None, :2], b[None, :, :2])
    rb2 = torch.max(a[:, None, 2:], b[None, :, 2:])
    wh2 = (rb2 - lt2).clamp(min=0)
    kapsa = wh2[..., 0] * wh2[..., 1]
    return iou, iou - (kapsa - birlesim) / kapsa


b1 = torch.tensor([[0.5, 0.5, 0.4, 0.4]], dtype=torch.float64)
b2 = torch.tensor([[0.6, 0.6, 0.4, 0.4]], dtype=torch.float64)
iou_, giou_ = giou_cift(cxcywh_xyxy(b1), cxcywh_xyxy(b2))
print("örnek A: b = (0,5; 0,5; 0,4; 0,4), b^ = (0,6; 0,6; 0,4; 0,4)")
print("  xyxy:", [round(v, 4) for v in cxcywh_xyxy(b1)[0].tolist()], [round(v, 4) for v in cxcywh_xyxy(b2)[0].tolist()])
print(f"  kesişim 0,09; birleşim 0,23; IoU = {iou_.item():.4f}; sarmalayan kutu alanı 0,25; GIoU = {giou_.item():.4f}")
print(f"  L1 = {(b1 - b2).abs().sum().item():.4f}; L_iou = 1 - GIoU = {1 - giou_.item():.4f}")
for d in [0.5, 0.7, 1.0]:
    bd = torch.tensor([[0.5 + d, 0.5, 0.2, 0.2]], dtype=torch.float64)
    ba = torch.tensor([[0.5, 0.5, 0.2, 0.2]], dtype=torch.float64)
    i2, g2 = giou_cift(cxcywh_xyxy(ba), cxcywh_xyxy(bd))
    print(f"  ayrık kutular, merkez uzaklığı {d:.1f}: IoU = {i2.item():.4f}, GIoU = {g2.item():+.4f}")
A = torch.rand(1000, 4, dtype=torch.float64) * 0.5 + 0.1
Bm = torch.rand(1000, 4, dtype=torch.float64) * 0.5 + 0.1
A[:, 2:] *= 0.6
Bm[:, 2:] *= 0.6
_, g_benim = giou_cift(cxcywh_xyxy(A), cxcywh_xyxy(Bm))
g_tv = generalized_box_iou(cxcywh_xyxy(A), cxcywh_xyxy(Bm))
print(f"torchvision generalized_box_iou ile en büyük fark (1000x1000 çift): {(g_benim - g_tv).abs().max().item():.2e}")


# ================================================================ 3. Eşleme maliyeti ve Macar kaybı
print("\n=== 3. Eşleme maliyeti ve Macar kaybı (elle örnek) ===")
L_SINIF, L_L1, L_GIOU, EOS = 1.0, 5.0, 2.0, 0.1


def maliyet_matrisi(olasilik, kutu, gt_sinif, gt_kutu):
    """olasilik (N, K+1), kutu (N,4) cxcywh; gt_sinif (M,), gt_kutu (M,4). Dönüş (N, M) ve bileşenleri."""
    c_sinif = -olasilik[:, gt_sinif]
    c_l1 = torch.cdist(kutu, gt_kutu, p=1)
    _, g = giou_cift(cxcywh_xyxy(kutu), cxcywh_xyxy(gt_kutu))
    c_giou = -g
    return L_SINIF * c_sinif + L_L1 * c_l1 + L_GIOU * c_giou, c_sinif, c_l1, c_giou


def macar_kaybi(logit, kutu, gt_sinif, gt_kutu, es=None):
    """logit (N, K+1) son sütun = ∅; kutu (N,4). DETR (2): ayrıntılı sözlük döndürür (nesne sayısına bölünmüş)."""
    N, K1 = logit.shape
    M = len(gt_sinif)
    olas = logit.softmax(-1)
    C, _, _, _ = maliyet_matrisi(olas, kutu, gt_sinif, gt_kutu)
    if es is None:
        es = eslestir(C.double().cpu().numpy())
    hedef = torch.full((N,), K1 - 1, dtype=torch.long, device=logit.device)
    eslenen_q = [q for q in range(N) if es[q] >= 0]
    eslenen_g = [int(es[q]) for q in eslenen_q]
    hedef[eslenen_q] = gt_sinif[eslenen_g]
    w = torch.ones(N, dtype=logit.dtype, device=logit.device)
    w[hedef == K1 - 1] = EOS
    nll = F.cross_entropy(logit, hedef, reduction="none")
    ce_toplam = (w * nll).sum()
    l1 = (kutu[eslenen_q] - gt_kutu[eslenen_g]).abs().sum()
    _, gg = giou_cift(cxcywh_xyxy(kutu[eslenen_q]), cxcywh_xyxy(gt_kutu[eslenen_g]))
    giou_k = (1 - torch.diagonal(gg)).sum()
    return {"es": es, "ce_toplam": ce_toplam, "w_toplam": w.sum(), "l1": l1, "giou": giou_k, "M": M,
            "ce": ce_toplam / M, "l1_n": l1 / M, "giou_n": giou_k / M,
            "toplam": (L_SINIF * ce_toplam + L_L1 * l1 + L_GIOU * giou_k) / M}


# elle örnek: 4 sorgu, 3 sınıf (A=0, B=1, C=2) + ∅ (=3), 2 gerçek nesne
p_el = torch.tensor([[0.70, 0.10, 0.10, 0.10],
                     [0.60, 0.10, 0.05, 0.25],
                     [0.05, 0.80, 0.05, 0.10],
                     [0.10, 0.10, 0.10, 0.70]], dtype=torch.float64)
k_el = torch.tensor([[0.30, 0.40, 0.20, 0.30],
                     [0.32, 0.42, 0.30, 0.30],
                     [0.70, 0.60, 0.30, 0.40],
                     [0.50, 0.50, 0.50, 0.50]], dtype=torch.float64)
gs_el = torch.tensor([0, 1])
gk_el = torch.tensor([[0.31, 0.41, 0.22, 0.30],
                      [0.68, 0.60, 0.30, 0.40]], dtype=torch.float64)
C_el, c1, c2, c3 = maliyet_matrisi(p_el, k_el, gs_el, gk_el)
np.set_printoptions(precision=4, suppress=True, linewidth=120)
print("olasılık (N=4 sorgu; sütunlar A, B, C, ∅):\n", p_el.numpy())
print("gerçek nesneler: g0 = (sınıf A, kutu 0,31 0,41 0,22 0,30), g1 = (sınıf B, kutu 0,68 0,60 0,30 0,40)")
print("-p(c_j) (4x2):\n", c1.numpy())
print("L1 (4x2):\n", c2.numpy())
print("-GIoU (4x2):\n", c3.numpy())
print("C = 1*(-p) + 5*L1 + 2*(-GIoU):\n", C_el.numpy())
es_el = eslestir(C_el.numpy())
print("Macar (macar_n3) sorgu -> nesne:", {q: int(j) for q, j in enumerate(es_el) if j >= 0},
      "toplam maliyet", round(float(sum(C_el[q, j] for q, j in enumerate(es_el) if j >= 0)), 4))
r, c = linear_sum_assignment(C_el.numpy())
print("scipy aynı toplam:", round(float(C_el.numpy()[r, c].sum()), 4), "| eşleme", {int(a): int(b) for a, b in zip(r, c)})
# kaba kuvvet: 4 sorgudan 2'sini sıralı seç
import itertools
sirali = []
for q0, q1 in itertools.permutations(range(4), 2):
    sirali.append((round(float(C_el[q0, 0] + C_el[q1, 1]), 4), q0, q1))
sirali.sort()
print("12 olası (g0 -> sorgu, g1 -> sorgu) çifti, en küçük 4:", sirali[:4])
# ∅ dolgusu: sabit sütun eşlemeyi değiştirmez
for sabit in [0.0, 7.0]:
    Cpad = np.hstack([C_el.numpy(), np.full((4, 2), sabit)])
    es_pad = eslestir(Cpad)
    print(f"∅ sütunları sabit {sabit}: gerçek nesne eşlemesi aynı: "
          f"{[int(es_pad[q]) if es_pad[q] in (0, 1) else -1 for q in range(4)] == [int(j) for j in es_el]}")
# 1 - GIoU ile -GIoU aynı eşleme
C_alt = C_el + L_GIOU * 1.0
print("L_iou = 1 - GIoU kullanımı (her girdiye +2): aynı eşleme:", list(eslestir(C_alt.numpy())) == list(es_el))

lg_el = torch.log(p_el)
s = macar_kaybi(lg_el, k_el, gs_el, gk_el, es=es_el)
print("Macar kaybı (2), paydası nesne sayısı M = 2:")
print(f"  ce toplamı (∅ ağırlığı 0,1) = {s['ce_toplam'].item():.4f}; Σ ağırlık = {s['w_toplam'].item():.1f}")
print(f"  L1 toplamı = {s['l1'].item():.4f}; (1 - GIoU) toplamı = {s['giou'].item():.4f}")
print(f"  L_ce/M = {s['ce'].item():.4f}; L_L1/M = {s['l1_n'].item():.4f}; L_iou/M = {s['giou_n'].item():.4f}")
print(f"  toplam = (1*ce + 5*L1 + 2*Liou)/M = {s['toplam'].item():.4f}")
ag = torch.ones(4, dtype=torch.float64)
ag[3] = 0.1
ag[[q for q in range(4) if es_el[q] < 0]] = 0.1
hedef_el = torch.full((4,), 3)
for q in range(4):
    if es_el[q] >= 0:
        hedef_el[q] = gs_el[int(es_el[q])]
ce_pt_ort = F.cross_entropy(lg_el, hedef_el, weight=torch.tensor([1, 1, 1, EOS], dtype=torch.float64))
print(f"  PyTorch cross_entropy(weight=..., reduction='mean') = {ce_pt_ort.item():.4f} "
      f"(= ce toplamı / Σ ağırlık = {(s['ce_toplam'] / s['w_toplam']).item():.4f}); M'ye bölünen {s['ce'].item():.4f}")
# permütasyon değişmezliği
sapma = 0.0
for _ in range(200):
    pm = torch.randperm(4)
    s2 = macar_kaybi(lg_el[pm], k_el[pm], gs_el, gk_el)
    sapma = max(sapma, abs(s2["toplam"].item() - s["toplam"].item()))
print(f"sorgu sırası 200 kez karıştırıldı: toplam kayıpta en büyük sapma {sapma:.2e}")
# "nesne yok" ağırlığı: yarım yol deneyi, N=100 sorguda 7 nesne
print("\n∅ ağırlığı gerekçesi (N = 100 sorgu, 7 nesne, ∅ terimi tahmin başına -log 0,7):")
for w in [1.0, 0.1]:
    print(f"  ∅ ağırlığı {w}: ∅ toplamı {93 * w * -math.log(0.7):.2f}; nesne toplamı {7 * -math.log(0.7):.2f}; "
          f"∅ payı {93 * w / (93 * w + 7) * 100:.1f} %")


# ================================================================ 4. Önceden eğitilmiş DETR
print("\n=== 4. Önceden eğitilmiş DETR (facebook/detr-resnet-50) ===")
from transformers import DetrForObjectDetection
from transformers import DetrConfig
cfg0 = DetrConfig.from_pretrained("facebook/detr-resnet-50")
cfg0.use_pretrained_backbone = False       # omurga ağırlıkları kontrol noktasında zaten var
cfg0.auxiliary_loss = False                # True olursa HF çıkarımda akışı değiştirir (aşağıda ölçülür)
model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50", config=cfg0).to(cihaz).eval()
cfg = model.config
n_param = sum(p.numel() for p in model.parameters())
print(f"parametre sayısı {n_param / 1e6:.1f} M; sorgu sayısı {cfg.num_queries}; d_model {cfg.d_model}; "
      f"kodlayıcı {cfg.encoder_layers}, çözücü {cfg.decoder_layers} katman; baş {cfg.decoder_attention_heads}; "
      f"sınıf sayısı {len(cfg.id2label)}")
print(f"HF maliyet ağırlıkları: sınıf {cfg.class_cost}, kutu(L1) {cfg.bbox_cost}, giou {cfg.giou_cost}; "
      f"∅ katsayısı {cfg.eos_coefficient}")
K1 = cfg.num_labels + 1
ort = torch.tensor([0.485, 0.456, 0.406], device=cihaz)[:, None, None]
std = torch.tensor([0.229, 0.224, 0.225], device=cihaz)[:, None, None]
ann = json.load(open(VERI / "annotations" / "instances_val2017.json", encoding="utf-8"))
img_bilgi = {i["id"]: i for i in ann["images"]}
gt_by = {}
for a in ann["annotations"]:
    if a["iscrowd"] == 0 and a["bbox"][2] > 1 and a["bbox"][3] > 1:
        gt_by.setdefault(a["image_id"], []).append(a)
kimlikler = sorted(k for k in gt_by if len(gt_by[k]) >= 1)[:int(os.environ.get("DETR_N", "100"))]
print(f"görüntü sayısı: {len(kimlikler)} (COCO val2017, ilk 100 görüntü, kimliğe göre sıralı)")


def hazirla(kimlik):
    bilgi = img_bilgi[kimlik]
    im = Image.open(VERI / "val2017" / bilgi["file_name"]).convert("RGB")
    W0, H0 = im.size
    kisa, uzun = min(W0, H0), max(W0, H0)
    s = min(800 / kisa, 1333 / uzun)
    nw, nh = int(round(W0 * s)), int(round(H0 * s))
    im = im.resize((nw, nh), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float().to(cihaz) / 255.0
    x = ((x - ort) / std)[None]
    gts = gt_by[kimlik]
    sinif = torch.tensor([a["category_id"] for a in gts], dtype=torch.long)
    kutu = torch.tensor([[(a["bbox"][0] + a["bbox"][2] / 2) / W0, (a["bbox"][1] + a["bbox"][3] / 2) / H0,
                          a["bbox"][2] / W0, a["bbox"][3] / H0] for a in gts], dtype=torch.float32)
    return x, sinif, kutu, (W0, H0)


L = cfg.decoder_layers
istat = {"guvenli": np.zeros(L), "nms_silinen": np.zeros(L), "nms_goruntu": np.zeros(L),
         "kayip": np.zeros(L), "ce": np.zeros(L), "l1": np.zeros(L), "giou": np.zeros(L), "es_ayni": np.zeros(L - 1),
         "es_say": np.zeros(L - 1), "bos_olmayan": np.zeros(L)}
sorgu_merkez = [[] for _ in range(cfg.num_queries)]
sorgu_boyut = [[] for _ in range(cfg.num_queries)]
hf_fark = {"toplam": 0.0, "l1": 0.0, "giou": 0.0, "ce_toplam_ort": 0.0, "ce_M": 0.0}
bire_cok = {"gt": 0, "bire_bir": 0, "bire_cok_toplam": 0, "carpisan_sorgu": 0}
ozel_ilk = None
bf_say = 0
macar_sure = 0.0
GUVEN = 0.7
NMS_IOU = 0.7
TOPK = 3
bir_foto_pe_hata = None
ara = []
for ly in model.model.decoder.layers:
    ly.register_forward_hook(lambda mod, inp, out: ara.append(out[0] if isinstance(out, tuple) else out))
son_katman_sapma = 0.0
with torch.no_grad():
    for n_img, kimlik in enumerate(kimlikler):
        x, gs, gk, (W0, H0) = hazirla(kimlik)
        ara.clear()
        cikis = model(pixel_values=x)
        if n_img == 0:
            cfg.auxiliary_loss = True
            o2 = model(pixel_values=x)
            cfg.auxiliary_loss = False
            aux_sapma = (o2.logits - cikis.logits).abs().max().item()
            aux_boxsapma = (o2.pred_boxes - cikis.pred_boxes).abs().max().item()
            ara.clear()
            cikis = model(pixel_values=x)
        # katman katman tahminler: her çözücü katmanının çıktısı ortak layer-norm ve ortak başlıklardan geçer
        katman = []
        for h_ in ara:
            hn = model.model.decoder.layernorm(h_)
            katman.append((model.class_labels_classifier(hn)[0], model.bbox_predictor(hn).sigmoid()[0]))
        sapma_son = max((katman[-1][0] - cikis.logits[0]).abs().max().item(), (katman[-1][1] - cikis.pred_boxes[0]).abs().max().item())
        son_katman_sapma = max(son_katman_sapma, sapma_son)
        # HF kayıp işlevi (resmî eşleme + kayıp), aynı katman çıktılarıyla
        etiket = [{"class_labels": gs.to(cihaz), "boxes": gk.to(cihaz)}]
        cfg.auxiliary_loss = True
        hf_toplam, ld, _ = model.loss_function(cikis.logits, etiket, cihaz, cikis.pred_boxes, cfg,
                                               torch.stack([k[0][None] for k in katman]),
                                               torch.stack([k[1][None] for k in katman]))
        cfg.auxiliary_loss = False
        assert len(katman) == L
        gs_d, gk_d = gs.to(cihaz), gk.to(cihaz)
        onceki_es = None
        for l, (lg, bx) in enumerate(katman):
            olas = lg.softmax(-1)
            skor, sn = olas[:, :-1].max(-1)
            guvenli = skor > GUVEN
            istat["guvenli"][l] += int(guvenli.sum())
            bos_degil = olas[:, -1] < 0.5
            istat["bos_olmayan"][l] += int(bos_degil.sum())
            if guvenli.any():
                kutu_xyxy = cxcywh_xyxy(bx[guvenli])
                tut = batched_nms(kutu_xyxy.float(), skor[guvenli], sn[guvenli], NMS_IOU)
                sil = int(guvenli.sum()) - len(tut)
                istat["nms_silinen"][l] += sil
                istat["nms_goruntu"][l] += int(sil > 0)
            t0 = time.time()
            d = macar_kaybi(lg.double(), bx.double(), gs_d, gk_d.double())
            macar_sure += time.time() - t0
            istat["kayip"][l] += d["toplam"].item()
            istat["ce"][l] += d["ce"].item()
            istat["l1"][l] += d["l1_n"].item()
            istat["giou"][l] += d["giou_n"].item()
            es_l = d["es"]
            # nesne -> sorgu
            nes = {int(es_l[q]): q for q in range(len(es_l)) if es_l[q] >= 0}
            if onceki_es is not None:
                istat["es_say"][l - 1] += len(nes)
                istat["es_ayni"][l - 1] += sum(1 for j, q in nes.items() if onceki_es.get(j) == q)
            onceki_es = nes
        # HF kaybıyla karşılaştırma (son katman + toplam)
        son = macar_kaybi(cikis.logits[0].double(), cikis.pred_boxes[0].double(), gs_d, gk_d.double())
        hf_fark["l1"] = max(hf_fark["l1"], abs(ld["loss_bbox"].item() - son["l1_n"].item()))
        hf_fark["giou"] = max(hf_fark["giou"], abs(ld["loss_giou"].item() - son["giou_n"].item()))
        hf_fark["ce_toplam_ort"] = max(hf_fark["ce_toplam_ort"],
                                        abs(ld["loss_ce"].item() - (son["ce_toplam"] / son["w_toplam"]).item()))
        hf_fark["ce_M"] = max(hf_fark["ce_M"], abs(ld["loss_ce"].item() - son["ce"].item()))
        toplam_benim = 0.0
        for (lg, bx) in katman:
            dd = macar_kaybi(lg.double(), bx.double(), gs_d, gk_d.double())
            toplam_benim += (L_SINIF * (dd["ce_toplam"] / dd["w_toplam"]) + L_L1 * dd["l1_n"] + L_GIOU * dd["giou_n"]).item()
        hf_fark["toplam"] = max(hf_fark["toplam"], abs(hf_toplam.item() - toplam_benim))
        # son katman: sorgu başına merkez ve boyut
        olas = cikis.logits[0].softmax(-1)
        skor, sn = olas[:, :-1].max(-1)
        for q in range(cfg.num_queries):
            if skor[q] > GUVEN:
                b = cikis.pred_boxes[0, q].cpu().numpy()
                sorgu_merkez[q].append((float(b[0]), float(b[1])))
                sorgu_boyut[q].append((float(b[2]), float(b[3])))
        # bire-bir ve bire-çok sayımı (son katman, çıktı maliyet matrisi)
        Cm, _, _, _ = maliyet_matrisi(olas.double(), cikis.pred_boxes[0].double(), gs_d, gk_d.double())
        Cn = Cm.cpu().numpy()
        # gerçek nesne sınıfı modelin etiket uzayında (COCO kimliği) olmalı: HF logit indeksi = COCO kimliği
        M_gt = Cn.shape[1]
        bire_cok["gt"] += M_gt
        es_bb = eslestir(Cn)
        bire_cok["bire_bir"] += int((es_bb >= 0).sum())
        topk_sorgu = np.argsort(Cn, axis=0)[:TOPK]               # her nesne için en ucuz TOPK sorgu
        bire_cok["bire_cok_toplam"] += topk_sorgu.size
        sayac = np.bincount(topk_sorgu.ravel(), minlength=Cn.shape[0])
        bire_cok["carpisan_sorgu"] += int((sayac > 1).sum())
        # HF model ayrıca aktif tutmak için konum kodlaması karşılaştırması (ilk görüntüde)
        if n_img == 0:
            feat = model.model.backbone(x, torch.ones((1, x.shape[2], x.shape[3]), device=cihaz, dtype=torch.long))
            fm, mask = feat[-1]
            Hf, Wf = fm.shape[-2:]
            ilk_ozellik = (x.shape[2], x.shape[3], Hf, Wf, fm.shape[1])
            pe_hf = hf_pe(torch.Size([1, 256, Hf, Wf]), cihaz, torch.float32, mask.to(torch.long))[0].cpu().numpy()
            pe_ben = sinus_konum(Hf, Wf, 128)
            bir_foto_pe_hata = float(np.abs(pe_hf - pe_ben).max())
            ozel_ilk = (kimlik, gs.tolist(), katman[-1])
print(f"ilk görüntü: giriş {ilk_ozellik[0]}x{ilk_ozellik[1]}, C5 öznitelik haritası {ilk_ozellik[4]} kanal x "
      f"{ilk_ozellik[2]}x{ilk_ozellik[3]} = {ilk_ozellik[2] * ilk_ozellik[3]} belirteç")
print(f"  bu boyutta benim konum kodlamam ile HF farkı (float32): {bir_foto_pe_hata:.2e}")
nimg = len(kimlikler)
print(f"HF config.auxiliary_loss=True ile ilk görüntüde son çıktı farkı: logit {aux_sapma:.3f}, kutu {aux_boxsapma:.3f} (False ile karşılaştırma)")
print(f"kanca ile alınan 6. katman çıktısı ile modelin son çıktısı arasında en büyük fark: {son_katman_sapma:.2e}")
print(f"\nHF kaybı ile benim kaybım (100 görüntü, en büyük mutlak fark):")
print(f"  L1 (son katman, nesne sayısına bölünmüş): {hf_fark['l1']:.2e}")
print(f"  GIoU (son katman): {hf_fark['giou']:.2e}")
print(f"  sınıf kaybı, Σ ağırlığa bölünen (ağırlıklı ortalama): {hf_fark['ce_toplam_ort']:.2e}; "
      f"M'ye bölünen: {hf_fark['ce_M']:.2e}")
print(f"  6 katmanın toplam ağırlıklı kaybı (1, 5, 2; ce ağırlıklı ortalama): {hf_fark['toplam']:.2e}")
print(f"\nKatman katman (görüntü başına ortalama; güven eşiği {GUVEN}, NMS IoU {NMS_IOU}, sınıf bazlı):")
print("katman | güvenli tahmin | NMS'nin sildiği | NMS silen görüntü | ∅ olmayan sorgu | Macar kaybı (toplam) | ce | L1 | GIoU kaybı")
for l in range(L):
    print(f"  {l + 1}    |    {istat['guvenli'][l] / nimg:6.2f}      |    {istat['nms_silinen'][l] / nimg:6.2f}     |"
          f"       {int(istat['nms_goruntu'][l]):3d}        |     {istat['bos_olmayan'][l] / nimg:6.2f}      |"
          f"      {istat['kayip'][l] / nimg:6.3f}       | {istat['ce'][l] / nimg:5.3f} | {istat['l1'][l] / nimg:5.3f} | {istat['giou'][l] / nimg:5.3f}")
gt_ort = np.mean([len(gt_by[k]) for k in kimlikler])
print(f"görüntü başına ortalama gerçek nesne sayısı: {gt_ort:.2f}")
print("\nArdışık katmanlar arasında aynı gerçek nesnenin aynı sorguya eşlenme oranı:")
for l in range(L - 1):
    print(f"  katman {l + 1} -> {l + 2}: {istat['es_ayni'][l] / istat['es_say'][l] * 100:5.1f} %")
print(f"\nBire-bir (Macar) ve bire-çok (nesne başına en ucuz {TOPK} sorgu) sayımı, son katman, {nimg} görüntü:")
print(f"  gerçek nesne {bire_cok['gt']}; bire-bir pozitif {bire_cok['bire_bir']}; bire-çok pozitif {bire_cok['bire_cok_toplam']}; "
      f"birden çok nesne tarafından seçilen sorgu {bire_cok['carpisan_sorgu']}")
print(f"Macar eşlemesi (macar_n3, 100 sorgu x M nesne, 6 katman x 100 görüntü): ortalama {macar_sure / (nimg * L) * 1000:.2f} ms")
# sorgu uzmanlaşması
sayilar = np.array([len(v) for v in sorgu_merkez])
print(f"\nSon katmanda güvenli (> {GUVEN}) tahmin veren sorgu sayısı: {int((sayilar > 0).sum())} / {cfg.num_queries}; "
      f"toplam güvenli tahmin {int(sayilar.sum())}")
en = np.argsort(-sayilar)[:5]
for q in en:
    m = np.array(sorgu_merkez[q])
    bb = np.array(sorgu_boyut[q])
    print(f"  sorgu {int(q):3d}: {int(sayilar[q]):3d} tahmin, ortalama merkez ({m[:, 0].mean():.2f}; {m[:, 1].mean():.2f}), "
          f"merkez std ({m[:, 0].std():.2f}; {m[:, 1].std():.2f}), ortalama kutu alanı {np.mean(bb[:, 0] * bb[:, 1]):.3f}")

# ---- şekil 1: sorgu uzmanlaşması + NMS silmesi
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
renk = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
for k, q in enumerate(en):
    m = np.array(sorgu_merkez[q])
    ax[0].scatter(m[:, 0], 1 - m[:, 1], s=14, color=renk[k], label=f"sorgu {int(q)}", alpha=0.8)
ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1); ax[0].set_aspect("equal")
ax[0].set_title("Son katman: 5 sorgunun güvenli kutu merkezleri\n(100 görüntü, normalize koordinat)")
ax[0].legend(fontsize=7, loc="lower right"); ax[0].set_xlabel("x"); ax[0].set_ylabel("1 - y")
ax[1].bar(np.arange(1, L + 1), istat["nms_silinen"] / nimg, color="#1f77b4")
ax[1].set_xlabel("çözücü katmanı"); ax[1].set_ylabel("NMS'nin sildiği kutu / görüntü")
ax[1].set_title(f"NMS (IoU {NMS_IOU}) kaç güvenli kutuyu siliyor?")
ax[2].plot(np.arange(1, L + 1), istat["kayip"] / nimg, "o-", color="#d62728", label="toplam (1, 5, 2)")
ax[2].plot(np.arange(1, L + 1), istat["giou"] / nimg, "s--", color="#2ca02c", label="GIoU kaybı")
ax[2].plot(np.arange(1, L + 1), istat["ce"] / nimg, "^--", color="#9467bd", label="sınıf kaybı")
ax[2].set_xlabel("çözücü katmanı"); ax[2].set_title("Katman başına Macar kaybı (nesne başına)")
ax[2].legend(fontsize=8)
plt.tight_layout()
plt.savefig(CIKTI / "0019_sorgu_nms_kayip.png", dpi=110)
plt.close()

# ---- sorgu: bir görüntüde 100 sorgunun çıktısı
kimlik0, gs0, (lg0, bx0) = ozel_ilk
olas0 = lg0.softmax(-1)
print(f"\nÖrnek görüntü (COCO kimliği {kimlik0}), gerçek nesne sınıfları: "
      f"{[cfg.id2label[c] for c in gs0]}")
skor0, sn0 = olas0[:, :-1].max(-1)
sirala = torch.argsort(-skor0)[:8]
print("en yüksek skorlu 8 sorgu (sorgu no, sınıf, skor, p(∅), kutu cx cy w h):")
for q in sirala.tolist():
    b = bx0[q].cpu().numpy()
    print(f"  q{q:3d}  {cfg.id2label[int(sn0[q])]:<14s} {skor0[q].item():.3f}  p(∅)={olas0[q, -1].item():.3f}  "
          f"({b[0]:.3f} {b[1]:.3f} {b[2]:.3f} {b[3]:.3f})")
print(f"  p(∅) > 0,5 olan sorgu: {int((olas0[:, -1] > 0.5).sum())} / 100; skor > {GUVEN} olan: {int((skor0 > GUVEN).sum())}")


# ================================================================ 5. Deforme dikkat
print("\n=== 5. Deforme dikkat ===")


def bilineer(x, px, py):
    """x (H, W); (px = sütun, py = satır) tamsayı indeksi piksel merkezidir. Sınır dışı 0."""
    H, W = x.shape
    x0, y0 = math.floor(px), math.floor(py)
    v = 0.0
    for yy in (y0, y0 + 1):
        for xx in (x0, x0 + 1):
            if 0 <= xx < W and 0 <= yy < H:
                v += max(0, 1 - abs(px - xx)) * max(0, 1 - abs(py - yy)) * x[yy, xx]
    return v


xm = np.arange(16, dtype=float).reshape(4, 4)
print("özellik haritası x (4x4, tek kanal):\n", xm)
pq = (1.0, 1.0)
dp = [(0.5, 0.0), (0.0, 1.5)]
logit = np.array([math.log(3), 0.0])
A_w = np.exp(logit) / np.exp(logit).sum()
ornekler = [bilineer(xm, pq[0] + d[0], pq[1] + d[1]) for d in dp]
print(f"p_q = (x=1,0; y=1,0); K = 2 nokta: Δp_1 = (0,5; 0), Δp_2 = (0; 1,5); logit = (ln 3, 0) -> A = {A_w.round(4).tolist()}")
print(f"örnekler x(p_q + Δp_k) = {[round(float(o), 4) for o in ornekler]}; çıktı Σ A_k x(.) = {float(sum(a * o for a, o in zip(A_w, ornekler))):.4f}")
# grid_sample ile doğrulama (align_corners=True: -1..1 köşe piksel merkezleri)
xt = torch.tensor(xm, dtype=torch.float64)[None, None]
nokta = torch.tensor([[pq[0] + d[0], pq[1] + d[1]] for d in dp], dtype=torch.float64)
ızgara = torch.stack([2 * nokta[:, 0] / 3 - 1, 2 * nokta[:, 1] / 3 - 1], -1)[None, None]
gs_ = F.grid_sample(xt, ızgara, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0, 0]
print("grid_sample (align_corners=True) örnekleri:", [round(float(v), 4) for v in gs_],
      "| çıktı", round(float((torch.tensor(A_w) * gs_).sum()), 4))
# rastgele doğrulama
en_fark = 0.0
for _ in range(500):
    xr = rng.standard_normal((7, 9))
    px_, py_ = rng.uniform(-1.5, 9.5), rng.uniform(-1.5, 7.5)
    g = torch.tensor([[[[2 * px_ / 8 - 1, 2 * py_ / 6 - 1]]]], dtype=torch.float64)
    v2 = F.grid_sample(torch.tensor(xr)[None, None], g, align_corners=True, padding_mode="zeros").item()
    en_fark = max(en_fark, abs(bilineer(xr, px_, py_) - v2))
print(f"bilineer örnekleme: sıfırdan ile grid_sample en büyük fark (500 rastgele nokta, sınır dışı dahil): {en_fark:.2e}")

# çok başlı, çok ölçekli, tam MSDeformAttn (Eq. 3) yardımcı kontrol: rastgele ağırlıklarla
Mb, Kn, Lk, C = 8, 4, 3, 32
hw = [(16, 24), (8, 12), (4, 6)]
feats = [torch.randn(1, C, h, w, dtype=torch.float64) for h, w in hw]
Wv = torch.randn(C, C, dtype=torch.float64) / math.sqrt(C)
Wout = torch.randn(C, C, dtype=torch.float64) / math.sqrt(C)
zq = torch.randn(C, dtype=torch.float64)
off = torch.randn(Mb, Lk, Kn, 2, dtype=torch.float64)
lgt = torch.randn(Mb, Lk * Kn, dtype=torch.float64)
ap = lgt.softmax(-1).reshape(Mb, Lk, Kn)
ref = torch.tensor([0.4, 0.6], dtype=torch.float64)              # normalize (x, y)
Ch = C // Mb


def msda_dongu():
    cikti = torch.zeros(C, dtype=torch.float64)
    for m in range(Mb):
        ic = torch.zeros(Ch, dtype=torch.float64)
        for l, (h, w) in enumerate(hw):
            v = (feats[l][0].permute(1, 2, 0) @ Wv.T).permute(2, 0, 1)[m * Ch:(m + 1) * Ch]   # (Ch,h,w)
            for k in range(Kn):
                # normalize referans -> l. düzeyin piksel indeksi (hizalı köşe: piksel merkezi i + 0,5)
                px = ref[0] * w - 0.5 + off[m, l, k, 0]
                py = ref[1] * h - 0.5 + off[m, l, k, 1]
                for c in range(Ch):
                    ic[c] += ap[m, l, k] * bilineer(v[c].numpy(), float(px), float(py))
        cikti += torch.cat([torch.zeros(m * Ch), ic, torch.zeros(C - (m + 1) * Ch)]).double() @ Wout.T
    return cikti


def msda_gridsample():
    cikti = torch.zeros(C, dtype=torch.float64)
    for m in range(Mb):
        ic = torch.zeros(Ch, dtype=torch.float64)
        for l, (h, w) in enumerate(hw):
            v = (feats[l][0].permute(1, 2, 0) @ Wv.T).permute(2, 0, 1)[m * Ch:(m + 1) * Ch][None]
            px = (ref[0] * w - 0.5 + off[m, l, :, 0] + 0.5) / w * 2 - 1       # align_corners=False
            py = (ref[1] * h - 0.5 + off[m, l, :, 1] + 0.5) / h * 2 - 1
            g = torch.stack([px, py], -1)[None, None]
            s = F.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False)[0, :, 0, :]   # (Ch,K)
            ic += (s * ap[m, l][None]).sum(-1)
        cikti += torch.cat([torch.zeros(m * Ch), ic, torch.zeros(C - (m + 1) * Ch)]).double() @ Wout.T
    return cikti


a_, b_ = msda_dongu(), msda_gridsample()
print(f"MSDeformAttn (M={Mb}, L={Lk}, K={Kn}, C={C}): döngülü sıfırdan ile grid_sample sürümü, en büyük fark {(a_ - b_).abs().max().item():.2e}")
# karmaşıklık
print("\nKarmaşıklık (800x1216 giriş; katsayı C = 256, tek sorgu başına işlem sayısı bu boyuttadır):")
print("adım | H x W   | belirteç HW | kodlayıcı öz-dikkat HW^2 | deforme (HW*M*K, M=8, K=4)")
for s_, (Hh, Ww) in [(32, (25, 38)), (16, (50, 76)), (8, (100, 152))]:
    HW = Hh * Ww
    print(f" {s_:3d} | {Hh:3d}x{Ww:<4d} | {HW:9d} | {HW * HW:22,d} | {HW * 8 * 4:12,d}".replace(",", "."))
HW32, HW16 = 25 * 38, 50 * 76
print(f"DC5 (adım 32 -> 16): belirteç {HW16 / HW32:.1f}x, dikkat matrisi {(HW16 / HW32) ** 2:.1f}x (makale: 16x)")
print("DETR-DC5 / DETR-R50 FLOPs oranı (makale Tablo 1): 187/86 = %.2f" % (187 / 86))
print("başlangıçta dikkat ağırlığı ≈ 1/N_k: N_k = %d için %.5f; deforme dikkatte K = 4 için %.2f" % (HW32, 1 / HW32, 1 / 4))


# ================================================================ 6. Gürültülü sorgular
print("\n=== 6. Gürültülü sorgular (denoising) ===")
rg = np.random.default_rng(0)
LAM = 0.4


def gurultu_kutu(b, lam, rg):
    """cxcywh: merkez kaydırma ±lam*(w/2, h/2); boyut çarpanı 1 ± lam (DN-DETR gösterimi; ölçek bu derste seçilmiştir)."""
    cx, cy, w, h = b
    cx2 = cx + rg.uniform(-lam, lam) * w / 2
    cy2 = cy + rg.uniform(-lam, lam) * h / 2
    w2 = w * (1 + rg.uniform(-lam, lam))
    h2 = h * (1 + rg.uniform(-lam, lam))
    return np.array([cx2, cy2, w2, h2])


tum_gt = np.array([[(a["bbox"][0] + a["bbox"][2] / 2) / img_bilgi[k]["width"], (a["bbox"][1] + a["bbox"][3] / 2) / img_bilgi[k]["height"],
                    a["bbox"][2] / img_bilgi[k]["width"], a["bbox"][3] / img_bilgi[k]["height"]]
                   for k in kimlikler for a in gt_by[k]])
for lam in [0.2, 0.4, 0.8]:
    ious = []
    for b in tum_gt:
        nb = gurultu_kutu(b, lam, rg)
        i_, _ = giou_cift(cxcywh_xyxy(torch.tensor(b)[None]), cxcywh_xyxy(torch.tensor(nb)[None]))
        ious.append(i_.item())
    ious = np.array(ious)
    print(f"gürültü ölçeği λ = {lam}: {len(ious)} gerçek kutu; gürültülü kutunun IoU'su ortalama {ious.mean():.3f}, "
          f"ortanca {np.median(ious):.3f}, IoU < 0,5 olan oran {(ious < 0.5).mean() * 100:.1f} %")
print("gürültülü sorgu i, gerçek nesne i'den türetilir: hedef atama bilinir (özdeşlik); Macar eşlemesi gerekmez.")
print(f"\nToplam süre: {time.time() - t_bas:.1f} sn")
