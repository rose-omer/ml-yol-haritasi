"""Ders 0026 — Mask2Former: maske sınıflandırma ile bölütleme.

Bölümler:
  1. Model (facebook/mask2former-swin-tiny-coco-panoptic): parametre dağılımı; maske = sorgu gömmesi · piksel gömmesi
  2. Maskeli dikkat: elle örnek (Eş. 2-3), boş maske kuralı, gerçek modelin dikkat maskesiyle karşılaştırma,
     katman başına ön plan oranı ve maskenin yakınsaması
  3. Maske eşleme maliyeti sıfırdan (BCE + Dice + sınıf), elle örnek, HF eşleştiricisiyle karşılaştırma, nokta sayısı etkisi
  4. Nokta örnekleme: bellek, rastgele ve belirsizlik tabanlı noktalar, kayıp tahmin hatası
  5. Çıkarım kuralları (anlamsal, örnek, panoptik): elle örnek; COCO val2017 ilk 300 görüntüde Ders 0025 PQ'su ve
     pycocotools maske AP'si; HF işlemcisiyle ve Mask R-CNN (Ders 0025) ile karşılaştırma; maske kapatma denemesi
  6. Hız: bileşen başına milisaniye, Mask R-CNN ile karşılaştırma

Çalıştırma (GPU için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0026_mask2former.py > asama-5/kod/cikti/0026_cikti.txt
Tohum sabit. Ders 0025 (PQ) içe aktarılır, yeniden yazılmaz.
"""
import contextlib
import copy
import importlib.util
import io
import json
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
KOD = Path(__file__).resolve().parent
KOK = KOD.parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK / "veri"
CIHAZ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_GOR = 300
SEED = 0
MODEL = "facebook/mask2former-swin-tiny-coco-panoptic"
ARKA = 200          # Ders 0025'in tek "arka plan" doku sınıfı
NTHING = 80         # modelin ilk 80 sınıfı şeydir, kalan 53 sınıf dokudur


def bolum(ad):
    print(f"\n=== {ad} ===")


def yukle(ad, yol):
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


M25 = yukle("m0025", KOD / "0025_ornek_panoptik.py")


# ---------------------------------------------------------------------------------------------
# Bölüm 2: maskeli dikkat
# ---------------------------------------------------------------------------------------------
def maskeli_dikkat(Q, K, V, ileri, olcek=None, duzelt=True):
    """Eş. (2)-(3). Q (N,C); K, V (L,C); ileri (N,L) bool: True = anahtar sorguya görünür (ön plan).
    Dönen: (çıktı (N,C), dikkat ağırlıkları (N,L)). Artık yol (+X) çağıranda eklenir.
    duzelt: tamamı maskeli satır (ön plan boş) için maske kaldırılır (resmî uygulama)."""
    C = Q.shape[-1]
    olcek = C ** -0.5 if olcek is None else olcek
    if duzelt:
        ileri = ileri | (~ileri.any(-1, keepdim=True))
    M = torch.where(ileri, 0.0, float("-inf")).to(Q.dtype)
    w = torch.softmax(M + olcek * Q @ K.T, dim=-1)
    return w @ V, w


def dikkat_maskesi(mask_logit, boy):
    """Önceki katmanın maske logitinden (N,h,w) bir sonraki katmanın anahtar çözünürlüğü için (N,Hl*Wl) ön plan maskesi:
    boyuta çift doğrusal yeniden örnekle, sigmoid, 0,5 ile eşikle."""
    m = F.interpolate(mask_logit[None].float(), size=boy, mode="bilinear", align_corners=False)[0]
    return (m.sigmoid().flatten(1) >= 0.5)


# ---------------------------------------------------------------------------------------------
# Bölüm 3: eşleme maliyeti
# ---------------------------------------------------------------------------------------------
def cift_bce(x, y):
    """x (N,P) logit, y (M,P) hedef [0,1]. Çıktı (N,M): P noktada ortalama ikili çapraz entropi (matris çarpımıyla)."""
    P = x.shape[1]
    poz, neg = F.softplus(-x), F.softplus(x)        # BCE(x,1), BCE(x,0)
    return (poz @ y.T + neg @ (1 - y).T) / P


def cift_dice(x, y):
    """x (N,P) logit, y (M,P). Dice maliyeti 1 - (2 sum(p g) + 1) / (sum p + sum g + 1), çıktı (N,M)."""
    p = x.sigmoid()
    return 1 - (2 * p @ y.T + 1) / (p.sum(1)[:, None] + y.sum(1)[None, :] + 1)


def nokta_ornekle(m, xy):
    """m (R,H,W) ya da (R,1,H,W); xy (R,K,2) [0,1] normalleştirilmiş (x,y). Çift doğrusal örnekleme (R,K)."""
    if m.dim() == 3:
        m = m[:, None]
    return F.grid_sample(m.float(), (2 * xy - 1)[:, :, None, :], align_corners=False)[:, 0, :, 0]


def esleme_maliyeti(sinif_logit, mask_logit, gt_sinif, gt_mask, nokta_xy, w=(2.0, 5.0, 5.0)):
    """sinif_logit (N,K+1); mask_logit (N,H,W); gt_sinif (M,) ; gt_mask (M,H,W) [0,1]; nokta_xy (1,K,2).
    Maliyet = w_cls * (-p[sınıf]) + w_ce * BCE + w_dice * Dice. Aynı K nokta tüm tahmin ve GT maskeleri için (makale §3.3)."""
    p = sinif_logit.softmax(-1)
    c_sinif = -p[:, gt_sinif]
    xp = nokta_ornekle(mask_logit, nokta_xy.expand(mask_logit.shape[0], -1, -1))
    yp = nokta_ornekle(gt_mask, nokta_xy.expand(gt_mask.shape[0], -1, -1))
    return w[0] * c_sinif + w[1] * cift_bce(xp, yp) + w[2] * cift_dice(xp, yp)


# ---------------------------------------------------------------------------------------------
# Bölüm 4: belirsizlik tabanlı nokta örnekleme
# ---------------------------------------------------------------------------------------------
def belirsizlik_noktalari(logit, K, oversample=3.0, onem=0.75):
    """logit (R,H,W). K*oversample rastgele nokta; belirsizlik = -|logit|; en belirsiz onem*K tanesi + (1-onem)*K rastgele."""
    R = logit.shape[0]
    n_ust = int(K * oversample)
    xy = torch.rand(R, n_ust, 2, device=logit.device)
    belirsiz = -nokta_ornekle(logit, xy).abs()
    k_onem = int(onem * K)
    idx = belirsiz.topk(k_onem, dim=1)[1]
    sec = torch.gather(xy, 1, idx[:, :, None].expand(-1, -1, 2))
    if K - k_onem > 0:
        sec = torch.cat([sec, torch.rand(R, K - k_onem, 2, device=logit.device)], 1)
    return sec


def kayip_bce(x, y):
    return (F.softplus(x) - y * x).mean(-1)


def kayip_dice(x, y):
    p = x.sigmoid()
    return 1 - (2 * (p * y).sum(-1) + 1) / (p.sum(-1) + y.sum(-1) + 1)


# ---------------------------------------------------------------------------------------------
# Bölüm 5: çıkarım kuralları
# ---------------------------------------------------------------------------------------------
def anlamsal_kural(sinif_logit, mask_logit):
    """Anlamsal: s(c,p) = sum_q p_q(c) sigma(m_q(p)); sınıf = argmax_c. Dönen (K,H,W) skor."""
    return torch.einsum("qc,qhw->chw", sinif_logit.softmax(-1)[:, :-1], mask_logit.sigmoid())


def panoptik_kural(sinif_logit, mask_logit, nthing=NTHING, esik=0.8, ortusme=0.8):
    """Panoptik (MaskFormer/Mask2Former sonrası işleme, resmî uygulamadaki gibi).
    1) skor = max_c p_q(c), etiket = argmax; 'nesne yok' ya da skor <= esik olan sorgular atılır.
    2) Her piksel, skorla ağırlıklı maskenin en büyük olduğu sorguya verilir: argmax_q s_q sigma(m_q(p)).
    3) Sorgunun payına düşen alan / özgün alan (sigma >= 0,5) < ortusme ise sorgu atılır.
    4) Aynı doku sınıfının sorguları tek segmentte birleşir. Dönen: seg (H,W) int32 (0 = boş), liste (id, sınıf, şey?, skor)."""
    p = sinif_logit.softmax(-1)
    skor, et = p.max(-1)
    tut = (et != sinif_logit.shape[-1] - 1) & (skor > esik)
    H, W = mask_logit.shape[-2:]
    seg = torch.zeros((H, W), dtype=torch.int32, device=mask_logit.device)
    bilgi = []
    if int(tut.sum()) == 0:
        return seg, bilgi
    m = mask_logit[tut].sigmoid()
    s, e = skor[tut], et[tut]
    atama = (s[:, None, None] * m).argmax(0)
    sid, doku_bellek = 0, {}
    for k in range(m.shape[0]):
        alan = int((atama == k).sum())
        ozgun = int((m[k] >= 0.5).sum())
        if alan == 0 or ozgun == 0 or alan / ozgun < ortusme:
            continue
        sinif = int(e[k])
        sey = sinif < nthing
        if not sey and sinif in doku_bellek:
            seg[atama == k] = doku_bellek[sinif]
            continue
        sid += 1
        seg[atama == k] = sid
        bilgi.append((sid, sinif, sey, float(s[k])))
        if not sey:
            doku_bellek[sinif] = sid
    return seg, bilgi


def ornek_kural(sinif_logit, mask_logit, nthing=NTHING, ust=100):
    """Örnek: skor = p_q(c) * (mask>0 piksellerinde ortalama sigma); (sorgu, sınıf) çiftleri arasından en iyi 'ust' (yalnız şeyler)."""
    sk = sinif_logit.softmax(-1)[:, :nthing]
    v, idx = sk.flatten().topk(min(ust, sk.numel()))
    q, c = idx // nthing, idx % nthing
    ml = mask_logit[q]
    ikili = ml > 0
    mskor = (ml.sigmoid() * ikili).sum((1, 2)) / (ikili.sum((1, 2)) + 1e-6)
    return v * mskor, c, ikili


def pan_025(seg, bilgi, coco_id, H, W):
    """Panoptik çıktıyı Ders 0025 pq_istat biçimine çevir: şey segmentleri kendi kimliğiyle, doku ve boş pikseller tek 'arka plan'."""
    s = seg.cpu().numpy().astype(np.int32)
    s[s < 0] = 0
    kat = {}
    arka = (s == 0)
    for sid, sinif, sey, _ in bilgi:
        if sey:
            kat[sid] = coco_id[sinif]
        else:
            arka |= (s == sid)
    s[arka] = 500
    kat[500] = ARKA
    return s, kat


# ---------------------------------------------------------------------------------------------
def renk(i):
    r = np.random.default_rng(i * 7919 + 13)
    return r.integers(40, 235, 3)


def main():
    t_bas = time.time()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    from pycocotools import mask as mu
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from transformers import Mask2FormerForUniversalSegmentation
    from transformers.models.mask2former import modeling_mask2former as HFM
    from transformers import Mask2FormerImageProcessor

    # ---------- veri
    gt_tum = json.loads((VERI / "coco/annotations/instances_val2017.json").read_text())
    mevcut = sorted(int(p.stem) for p in (VERI / "coco/val2017").glob("*.jpg"))
    IMG = mevcut[:N_GOR]
    imk = set(IMG)
    gt = {"images": [i for i in gt_tum["images"] if i["id"] in imk],
          "annotations": [a for a in gt_tum["annotations"] if a["image_id"] in imk],
          "categories": gt_tum["categories"]}
    del gt_tum
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = copy.deepcopy(gt)
        cg.createIndex()
    by_img = defaultdict(list)
    for a in gt["annotations"]:
        by_img[a["image_id"]].append(a)
    boyut = {i["id"]: (i["height"], i["width"]) for i in gt["images"]}
    coco_ids = sorted(c["id"] for c in gt["categories"])          # 80 şey sınıfı, artan kimlik
    cats = {c: 1 for c in coco_ids}
    cats[ARKA] = 0
    print(f"görüntü {len(IMG)}, açıklama {len(gt['annotations'])}, kalabalık {sum(a['iscrowd'] for a in gt['annotations'])}")

    model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL).to(CIHAZ).eval()
    cfg = model.config
    adlar = [cfg.id2label[i] for i in range(len(cfg.id2label))]
    ad_coco = {c["id"]: c["name"] for c in gt["categories"]}
    uyus = sum(adlar[i] == ad_coco[coco_ids[i]] for i in range(NTHING))
    print(f"model sınıfı {len(adlar)} (ilk {NTHING} şey, {len(adlar) - NTHING} doku); ilk {NTHING} ad COCO örnek sınıflarıyla eşleşti: {uyus}/{NTHING}")
    ORT = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def oku(i, kisa=800, uzun=1333):
        return Image.open(VERI / f"coco/val2017/{i:012d}.jpg").convert("RGB")

    # ---------- hook: maske tahmincisi (her çağrıda (maske logiti, dikkat maskesi)); sorgu gömmesi
    mp = model.model.transformer_module.decoder.mask_predictor
    durum = {"yakala": None, "kapat": False, "emb": None}

    def kanca(m, a, o):
        if durum["yakala"] is not None:
            durum["yakala"].append((o[0].detach(), o[1].detach()))
        if durum["kapat"]:
            return (o[0], torch.zeros_like(o[1]))

    def kanca_emb(m, a, o):
        if durum["emb"] is not None:
            durum["emb"].append(o.detach())

    mp.register_forward_hook(kanca)
    mp.mask_embedder.register_forward_hook(kanca_emb)

    def hazirla(i, kisa=800, uzun=1333):
        """Görüntüyü oku, kısa kenarı 'kisa' (uzun kenar en çok 'uzun') olacak biçimde yeniden boyutla, normalleştir, 32'nin katına doldur."""
        im = oku(i)
        W0, H0 = im.size
        s = min(kisa / min(H0, W0), uzun / max(H0, W0))
        h, w = int(round(H0 * s)), int(round(W0 * s))
        x = torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1)
        x = F.interpolate(x[None], size=(h, w), mode="bilinear", align_corners=False, antialias=True)[0]
        x = (x - torch.tensor(ORT)[:, None, None]) / torch.tensor(STD)[:, None, None]
        Hp, Wp = (h + 31) // 32 * 32, (w + 31) // 32 * 32
        px = torch.zeros(1, 3, Hp, Wp)
        px[0, :, :h, :w] = x
        pm = torch.zeros(1, Hp, Wp, dtype=torch.long)
        pm[0, :h, :w] = 1
        return px.to(CIHAZ), pm.to(CIHAZ), (H0, W0), (h, w)

    @torch.no_grad()
    def model_ileri(girdi):
        px, pm, (H0, W0), (h, w) = girdi
        out = model(pixel_values=px, pixel_mask=pm)
        hv, wv = (h + 3) // 4, (w + 3) // 4
        return out.class_queries_logits[0], out.masks_queries_logits[0, :, :hv, :wv], (H0, W0), (hv, wv), tuple(px.shape[-2:]), out

    def cikar(i, kisa=800, uzun=1333):
        """Dönen: sinif_logit (N,134), maske logiti (N,hv,wv) geçerli bölge, (H0,W0), (hv,wv), (Hp,Wp), ham çıktı."""
        return model_ileri(hazirla(i, kisa, uzun))

    def yukselt(ml, H0, W0):
        return F.interpolate(ml[None], size=(H0, W0), mode="bilinear", align_corners=False)[0]

    # =========================================================================================
    bolum("1. Model: parametre dağılımı ve maske = sorgu gömmesi · piksel gömmesi")
    def sayi(m):
        return sum(p.numel() for p in m.parameters())
    plm = model.model.pixel_level_module
    n_enc, n_pix = sayi(plm.encoder), sayi(plm.decoder)
    n_tr = sayi(model.model.transformer_module)
    n_cls = sayi(model.class_predictor)
    n_tum = sayi(model)
    print(f"parametre: gövde (Swin-T) {n_enc:,}; piksel çözücü {n_pix:,}; dönüştürücü çözücü {n_tr:,}; sınıf başlığı {n_cls:,}; toplam {n_tum:,}")
    print(f"toplamın payı: gövde {n_enc / n_tum:.3f}, piksel çözücü {n_pix / n_tum:.3f}, dönüştürücü çözücü {n_tr / n_tum:.3f}")
    print(f"sorgu sayısı {cfg.num_queries}, gizli boyut {cfg.hidden_dim}, dönüştürücü katmanı {cfg.decoder_layers - 1} (+ ilk tahmin), kafa {cfg.num_attention_heads}")
    durum["yakala"], durum["emb"] = [], []
    i0 = IMG[0]
    sl, ml, (H0, W0), (hv, wv), (Hp, Wp), out = cikar(i0)
    yak = durum["yakala"]; emb = durum["emb"]
    durum["yakala"], durum["emb"] = None, None
    pe = out.pixel_decoder_last_hidden_state                     # (1,C,Hp/4,Wp/4) piksel gömmeleri
    nokta = torch.einsum("bqc,bchw->bqhw", emb[-1], pe)
    fark = (nokta - out.masks_queries_logits).abs().max().item()
    print(f"görüntü {i0}: girdi {Hp}x{Wp} (dolgulu), piksel gömmesi {tuple(pe.shape[1:])}, sorgu gömmesi {tuple(emb[-1].shape[1:])}")
    print(f"maske logiti = einsum(sorgu gömmesi, piksel gömmesi): modelin masks_queries_logits'i ile en büyük fark {fark:.2e}")
    print(f"maske tahmincisi {len(yak)} kez çağrıldı (M0 + {len(yak) - 1} katman); sonuncu = nihai maske: fark {(yak[-1][0] - out.masks_queries_logits).abs().max().item():.2e}")

    # =========================================================================================
    bolum("2. Maskeli dikkat: elle örnek, gerçek modelle doğrulama, katman istatistikleri")
    Q = torch.tensor([[1., 0.], [0., 1.]])
    K = torch.tensor([[2., 0.], [1., 1.], [0., 2.], [1., 0.], [0., 1.], [-1., 1.]])
    V = torch.tensor([[0., 1.], [1., 1.], [2., 1.], [3., 1.], [4., 1.], [5., 1.]])
    ileri = torch.tensor([[1, 1, 0, 1, 0, 0], [0, 1, 1, 1, 0, 0]], dtype=torch.bool)
    print("Q =", Q.tolist(), " K^T satırları:", K.T.tolist(), " V ilk sütun = konum 0..5, ikinci sütun = 1")
    print("QK^T (ölçeksiz):"); print(Q @ K.T)
    tam = torch.softmax(Q @ K.T, -1)
    print("tam çapraz dikkat ağırlıkları:"); print(tam.numpy().round(4))
    print("tam dikkatin ön plana verdiği ağırlık toplamı:", [round(float((tam[n] * ileri[n]).sum()), 4) for n in range(2)])
    cikis, w = maskeli_dikkat(Q, K, V, ileri, olcek=1.0)
    print("maskeli ağırlıklar (Eş. 2, ölçeksiz):"); print(w.numpy().round(4))
    print("maskeli çıktı (ağırlık x V):"); print(cikis.numpy().round(4))
    elle = torch.zeros(2, 6)
    for n in range(2):
        idx = ileri[n].nonzero()[:, 0]
        e = torch.exp((Q @ K.T)[n, idx])
        elle[n, idx] = e / e.sum()
    print(f"yalnız ön plan alt kümesinde softmax ile fark: {(elle - w).abs().max().item():.2e}")
    cikis_o, w_o = maskeli_dikkat(Q, K, V, ileri)
    print(f"1/sqrt(C) ölçekli (gerçek uygulama) ağırlıklar, sorgu 0: {w_o[0].numpy().round(4).tolist()}")
    bos = torch.zeros(2, 6, dtype=torch.bool)
    ham, _ = maskeli_dikkat(Q, K, V, bos, duzelt=False)
    dz, wd = maskeli_dikkat(Q, K, V, bos)
    print(f"boş ön plan, düzeltmesiz çıktı: {ham.flatten().tolist()}  (NaN: tüm satır -inf)")
    print(f"boş ön plan, düzeltmeli: ağırlıklar tam çapraz dikkate döner, fark {(wd - torch.softmax(0.7071067811865476 * Q @ K.T, -1)).abs().max().item():.2e}")
    # zamansal uzantı: anahtarlar düzleşir; T karelik klip için aynı fonksiyon
    T, hh, ww = 3, 2, 2
    Kt = torch.randn(T * hh * ww, 2); Vt = torch.randn(T * hh * ww, 2); Mt = torch.rand(2, T * hh * ww) > 0.4
    ct, _ = maskeli_dikkat(Q, Kt, Vt, Mt)
    print(f"video: {T} kare x {hh}x{ww} konum = {T * hh * ww} anahtar; aynı işlev çalışır, çıktı {tuple(ct.shape)}")

    # gerçek model: dikkat maskesi kurulumu ve katman başına istatistik
    print(f"\nölçek düzeyleri (girdi {Hp}x{Wp}): " + ", ".join(f"1/{s}: {Hp // s}x{Wp // s} = {Hp // s * (Wp // s)} anahtar" for s in (32, 16, 8)))
    ses = [(Hp // 32, Wp // 32), (Hp // 16, Wp // 16), (Hp // 8, Wp // 8)]
    uyum, toplam_el = 0, 0
    for s, (ml_s, am_s) in enumerate(yak[:-1]):
        boy = ses[s % 3]                         # M_s, katman s için düzey s mod 3 (M0 -> 1/32)
        benim = dikkat_maskesi(ml_s[0], boy)
        gercek = ~am_s[0]                        # kafa 0: True = maskeli
        uyum += int((benim == gercek).sum()); toplam_el += benim.numel()
    print(f"dikkat maskesi kurulumu: 9 katman x {cfg.num_queries} sorgu, {toplam_el} elemanın {uyum} tanesi modelin maskesiyle aynı ({uyum / toplam_el:.6f})")

    # katman başına istatistik (ilk 24 görüntü)
    n_ist = 24
    ist_on = np.zeros(10); ist_bos = np.zeros(10); ist_iou = np.zeros(10); n_iou = np.zeros(10)
    n_guv, n_bos_guv = 0, 0
    en_degisen = (2.0, None, None)                   # (IoU(M0, nihai), görüntü, sorgu): şekil için en çok değişen güvenli sorgu
    for i in IMG[:n_ist]:
        durum["yakala"] = []
        sl, ml, (H0, W0), (hv, wv), (Hp, Wp), out = cikar(i)
        yak = durum["yakala"]; durum["yakala"] = None
        ses = [(Hp // 32, Wp // 32), (Hp // 16, Wp // 16), (Hp // 8, Wp // 8)]
        p = sl.softmax(-1)
        guvenli = (p.argmax(-1) != p.shape[-1] - 1) & (p.max(-1).values > 0.5)
        son = yak[-1][0][0][:, :hv, :wv] > 0
        n_guv += int(guvenli.sum()); n_bos_guv += int((guvenli & ~son.flatten(1).any(1)).sum())
        guvenli = guvenli & son.flatten(1).any(1)                  # IoU yalnız nihai maskesi boş olmayan güvenli sorgularda
        for s in range(10):
            boy = ses[s % 3]
            if s < 9:
                dm = dikkat_maskesi(yak[s][0][0], boy)
                ist_on[s] += dm.float().mean().item()
                ist_bos[s] += (~dm.any(-1)).float().mean().item()
            ara = yak[s][0][0][:, :hv, :wv] > 0
            if guvenli.any():
                kes = (ara & son)[guvenli].sum((1, 2)).float()
                bir = (ara | son)[guvenli].sum((1, 2)).float().clamp(min=1)
                ist_iou[s] += (kes / bir).mean().item(); n_iou[s] += 1
                if s == 0:                      # şekil adayı: şey sınıfı, nihai maske görüntünün >%5'i, M_0 boş değil ve nihaiden belirgin farklı
                    iou0 = (kes / bir)
                    alan = son[guvenli].float().mean((1, 2))
                    sey = p.argmax(-1)[guvenli] < NTHING
                    aday = (iou0 > 0.05) & (iou0 < 0.6) & (alan > 0.05) & sey
                    if aday.any():
                        j0 = int(torch.where(aday, iou0, torch.full_like(iou0, 9.0)).argmin())
                        if iou0[j0].item() < en_degisen[0]:
                            en_degisen = (iou0[j0].item(), i, int(guvenli.nonzero()[j0, 0]))
    print(f"\nkatman başına (ilk {n_ist} görüntü, 100 sorgu): M_s sonraki katmanın anahtar çözünürlüğünde")
    print("  s  anahtar düzeyi  ön plan oranı  boş sorgu oranı  IoU(M_s, nihai maske) [güvenli sorgular]")
    for s in range(10):
        d = f"1/{(32, 16, 8)[s % 3]}" if s < 9 else "   -"
        on = f"{ist_on[s] / n_ist:13.4f}" if s < 9 else "            -"
        bo = f"{ist_bos[s] / n_ist:16.4f}" if s < 9 else "               -"
        print(f"  {s}  {d:>13}  {on}  {bo}  {ist_iou[s] / max(n_iou[s], 1):.4f}")
    print(f"güvenli sorgu (sınıf skoru > 0,5, nesne yok değil) {n_guv}; bunların {n_bos_guv} tanesinin nihai maskesi boş (IoU dışında bırakıldı)")
    stat_katman = (ist_on / n_ist, ist_iou / np.maximum(n_iou, 1))

    # şekil: katman başına maske; en çok değişen güvenli sorgu (M0'ın nihai maskeye IoU'su en düşük olan)
    i_f, q_en = en_degisen[1], en_degisen[2]
    print(f"şekil için seçilen sorgu: görüntü {i_f}, sorgu {q_en}, IoU(M_0, nihai) {en_degisen[0]:.4f}")
    durum["yakala"] = []
    sl, ml, (H0, W0), (hv, wv), (Hp, Wp), out = cikar(i_f)
    yak = durum["yakala"]; durum["yakala"] = None
    p = sl.softmax(-1)
    fig, ax = plt.subplots(2, 6, figsize=(15, 5.4))
    im = np.asarray(oku(i_f).resize((wv, hv)))
    son_m = yak[-1][0][0, q_en, :hv, :wv] > 0
    ax[0, 0].imshow(im); ax[0, 0].set_title(f"{i_f}, sorgu {q_en}: {adlar[int(p[q_en].argmax())]}", fontsize=8)
    for s in range(10):
        a = ax.flat[s + 1]
        mk = (yak[s][0][0, q_en, :hv, :wv] > 0)
        a.imshow(im); a.imshow(np.ma.masked_where(~mk.cpu().numpy(), np.ones(mk.shape)), alpha=0.6, cmap="autumn_r", vmin=0, vmax=1)
        iou_s = ((mk & son_m).sum() / (mk | son_m).sum().clamp(min=1)).item()
        a.set_title(f"M{s}: IoU(nihai) {iou_s:.2f}", fontsize=9)
    ax.flat[11].plot(range(9), stat_katman[0][:9], "o-", label="ön plan oranı")
    ax.flat[11].plot(range(10), stat_katman[1], "s-", label="IoU(M_s, nihai)")
    ax.flat[11].set_xlabel("s"); ax.flat[11].legend(fontsize=8); ax.flat[11].set_ylim(0, 1)
    for a in ax.flat[:11]:
        a.axis("off")
    plt.tight_layout(); plt.savefig(CIKTI / "0026_dikkat_maskesi_katman.png", dpi=100); plt.close()

    # =========================================================================================
    bolum("3. Maske eşleme maliyeti: elle örnek ve HF eşleştiricisiyle doğrulama")
    xl = torch.tensor([[3., 2., -2., -3.], [-3., -2., 2., 3.], [0., 0., 0., 0.]])        # 3 sorgunun 4 noktadaki logitleri
    gy = torch.tensor([[1., 1., 0., 0.], [0., 0., 1., 1.]])                              # 2 gerçek maske
    cl = torch.log(torch.tensor([[0.8, 0.1, 0.1], [0.1, 0.7, 0.2], [0.3, 0.3, 0.4]]))     # softmax(cl) = verilen olasılıklar
    gs = torch.tensor([0, 1])
    pr = cl.softmax(-1)
    c_s = -pr[:, gs]
    c_b = cift_bce(xl, gy); c_d = cift_dice(xl, gy)
    print("sigma(logit):"); print(xl.sigmoid().numpy().round(4))
    print("sınıf maliyeti -p[sınıf]:"); print(c_s.numpy().round(4))
    print("BCE maliyeti (4 noktada ortalama):"); print(c_b.numpy().round(4))
    print("Dice maliyeti:"); print(c_d.numpy().round(4))
    C = 2.0 * c_s + 5.0 * c_b + 5.0 * c_d
    print("toplam maliyet 2*sınıf + 5*BCE + 5*Dice:"); print(C.numpy().round(4))
    r, c = linear_sum_assignment(C.numpy())
    print(f"Macar eşleme: sorgu {r.tolist()} -> gerçek {c.tolist()}; toplam maliyet {C[r, c].sum().item():.4f}; eşleşmeyen sorgu: {sorted(set(range(3)) - set(r.tolist()))}")
    # döngüyle doğrulama
    dongu = torch.zeros(3, 2)
    for a_ in range(3):
        for b_ in range(2):
            ce = 0.0
            for k_ in range(4):
                s_ = float(xl[a_, k_].sigmoid())
                ce += -(gy[b_, k_] * np.log(s_) + (1 - gy[b_, k_]) * np.log(1 - s_))
            ds = 1 - (2 * float((xl[a_].sigmoid() * gy[b_]).sum()) + 1) / (float(xl[a_].sigmoid().sum()) + float(gy[b_].sum()) + 1)
            dongu[a_, b_] = 2.0 * c_s[a_, b_] + 5.0 * ce / 4 + 5.0 * ds
    print(f"döngüyle hesap ile matris biçimi farkı: {(dongu - C).abs().max().item():.2e}")
    # HF pair-wise işlevleriyle aynı
    f1 = (HFM.pair_wise_sigmoid_cross_entropy_loss(xl, gy) - c_b).abs().max().item()
    f2 = (HFM.pair_wise_dice_loss(xl, gy) - c_d).abs().max().item()
    print(f"HF pair_wise_sigmoid_cross_entropy_loss ile fark {f1:.2e}; pair_wise_dice_loss ile fark {f2:.2e}")
    # permütasyon değişmezliği
    perm = torch.tensor([2, 0, 1])
    r2, c2 = linear_sum_assignment(C[perm].numpy())
    print(f"sorguları {perm.tolist()} sırasıyla karıştır: eşleşen sorgular (eski numara) {[int(perm[x]) for x in r2]} -> gerçek {c2.tolist()}")
    # toplam kayıp (eşleşen çiftler için BCE+Dice, sınıf: 'nesne yok' ağırlığı 0,1)
    rr, cc = torch.tensor(r), torch.tensor(c)
    ce_m = kayip_bce(xl[rr], gy[cc]); di_m = kayip_dice(xl[rr], gy[cc])
    hedef = torch.full((3,), 2, dtype=torch.long); hedef[rr] = gs[cc]
    w_s = torch.tensor([1., 1., 0.1])
    L_cls = F.cross_entropy(cl, hedef, weight=w_s)
    print(f"eşleşen çiftlerde BCE {ce_m.tolist()}, Dice {di_m.tolist()}; sınıf kaybı (nesne yok ağırlığı 0,1) {L_cls.item():.4f}")
    toplam_kayip = 2.0 * L_cls + 5.0 * ce_m.mean() + 5.0 * di_m.mean()
    print(f"toplam kayıp 2*L_cls + 5*L_ce + 5*L_dice = {toplam_kayip.item():.4f}")

    # gerçek görüntülerde HF eşleştiricisi ile karşılaştırma ve nokta sayısı etkisi
    eslestirici = HFM.Mask2FormerHungarianMatcher(cost_class=2.0, cost_mask=5.0, cost_dice=5.0, num_points=12544)
    n_es = 40
    ayni_hf, ayni_k = 0, {196: 0, 1024: 0, 12544: 0}
    toplam_es = 0
    es_say = 0
    for i in IMG[:n_es]:
        liste = [a for a in by_img[i] if not a["iscrowd"]]
        if not liste:
            continue
        sl, ml, (H0, W0), (hv, wv), (Hp, Wp), out = cikar(i)
        g = torch.from_numpy(np.stack([cg.annToMask(a) for a in liste])).float().to(CIHAZ)
        g = F.interpolate(g[None], size=(hv, wv), mode="bilinear", align_corners=False)[0]
        gs_ = torch.tensor([coco_ids.index(a["category_id"]) for a in liste], device=CIHAZ)
        torch.manual_seed(100 + i)
        hf = eslestirici(ml[None], sl[None], [g], [gs_])[0]
        torch.manual_seed(100 + i)
        xy = torch.rand(1, 12544, 2, device=CIHAZ)
        Cb = esleme_maliyeti(sl, ml, gs_, g, xy).cpu().numpy()
        rb, cb = linear_sum_assignment(Cb)
        hf_d = dict(zip(hf[0].tolist(), hf[1].tolist()))
        ayni_hf += int(hf_d == dict(zip(rb.tolist(), cb.tolist())))
        es_say += 1
        # tam piksel (hv*wv) ile kıyas
        gy_ = torch.stack(torch.meshgrid(torch.linspace(0, 1, hv + 1, device=CIHAZ)[:-1] + 0.5 / hv,
                                         torch.linspace(0, 1, wv + 1, device=CIHAZ)[:-1] + 0.5 / wv, indexing="ij"), -1)
        tam_xy = torch.stack([gy_[..., 1], gy_[..., 0]], -1).reshape(1, -1, 2)
        rt, ct = linear_sum_assignment(esleme_maliyeti(sl, ml, gs_, g, tam_xy).cpu().numpy())
        tam_d = dict(zip(rt.tolist(), ct.tolist()))
        for k_ in ayni_k:
            torch.manual_seed(200 + i)
            xyk = torch.rand(1, k_, 2, device=CIHAZ)
            rk, ck = linear_sum_assignment(esleme_maliyeti(sl, ml, gs_, g, xyk).cpu().numpy())
            ayni_k[k_] += sum(int(tam_d.get(a_) == b_) for a_, b_ in zip(rk.tolist(), ck.tolist()))
        toplam_es += len(liste)
    print(f"\ngerçek model çıktısı, {es_say} görüntü, GT şey maskesi toplam {toplam_es}:")
    print(f"  kendi eşleştirmemiz ile HF Mask2FormerHungarianMatcher (aynı tohum, K=12544) aynı atama: {ayni_hf}/{es_say} görüntü")
    for k_, v in ayni_k.items():
        print(f"  K={k_:5d} nokta: tam piksel ({hv * wv} civarı) maliyetinin ataması ile aynı çift {v}/{toplam_es} ({v / toplam_es:.4f})")

    # =========================================================================================
    bolum("4. Nokta örnekleme: bellek ve kayıp tahmini")
    K_ = 12544
    N_, S_ = cfg.num_queries, 10
    tam_b = S_ * N_ * hv * wv * 4
    nok_b = S_ * N_ * K_ * 4
    print(f"örnek görüntü: maske çözünürlüğü {hv}x{wv} = {hv * wv} piksel; yalnız maske logit tensörleri: tam {tam_b / 2**20:.1f} MiB, K={K_} nokta {nok_b / 2**20:.1f} MiB ({tam_b / nok_b:.2f} kat)")
    print(f"  (makale: nokta kaybı eğitim belleğini görüntü başına 18 GB'tan 6 GB'a indirir, yaklaşık 3 kat; burada yalnız logit tensörü sayılır)")
    # HF ile aynı noktalar
    ornek_logit = ml[:6]
    torch.manual_seed(7)
    nk_hf = HFM.Mask2FormerLoss.sample_points_using_uncertainty(None, ornek_logit[:, None], lambda l: -(l.abs()), 2000, 3.0, 0.75)
    torch.manual_seed(7)
    nk_ben = belirsizlik_noktalari(ornek_logit, 2000)
    print(f"belirsizlik tabanlı noktalar, HF ile aynı tohum: en büyük koordinat farkı {(nk_hf - nk_ben).abs().max().item():.2e}")
    el = torch.tensor([-4.0, -0.2, 0.1, 3.0, -1.5, 0.3])
    u_el = -el.abs()
    t_el = u_el.topk(2)
    print(f"elle örnek: logit {el.tolist()}, belirsizlik -|z| {u_el.tolist()}; en belirsiz 2 nokta indisi {sorted(t_el.indices.tolist())}")
    sm_a = nokta_ornekle(ornek_logit, nk_ben)
    sm_b = HFM.sample_point(ornek_logit[:, None], nk_ben, align_corners=False)[:, 0]
    print(f"nokta_ornekle ile HF sample_point farkı {(sm_a - sm_b).abs().max().item():.2e}")

    kos = [(12544, "rastgele"), (12544, "belirsizlik"), (1024, "rastgele"), (1024, "belirsizlik")]
    hata = {k: {"bce": [], "dice": [], "yanlis": []} for k in kos}
    n_cift = 0
    cizim = None
    for i in IMG[:60]:
        liste = [a for a in by_img[i] if not a["iscrowd"]]
        if not liste:
            continue
        sl, ml, (H0, W0), (hv, wv), (Hp, Wp), out = cikar(i)
        g = torch.from_numpy(np.stack([cg.annToMask(a) for a in liste])).float().to(CIHAZ)
        g = F.interpolate(g[None], size=(hv, wv), mode="bilinear", align_corners=False)[0]
        gs_ = torch.tensor([coco_ids.index(a["category_id"]) for a in liste], device=CIHAZ)
        torch.manual_seed(i)
        xy = torch.rand(1, 12544, 2, device=CIHAZ)
        rb, cb = linear_sum_assignment(esleme_maliyeti(sl, ml, gs_, g, xy).cpu().numpy())
        x_eş, y_eş = ml[torch.tensor(rb, device=CIHAZ)], g[torch.tensor(cb, device=CIHAZ)]
        bce_t = kayip_bce(x_eş.flatten(1), y_eş.flatten(1)); dice_t = kayip_dice(x_eş.flatten(1), y_eş.flatten(1))
        tahmin_yanlis = ((x_eş > 0) != (y_eş > 0.5)).float().mean((1, 2))
        n_cift += len(rb)
        for (k_, tur) in kos:
            torch.manual_seed(1000 + i)
            xyk = torch.rand(len(rb), k_, 2, device=CIHAZ) if tur == "rastgele" else belirsizlik_noktalari(x_eş, k_)
            px, py = nokta_ornekle(x_eş, xyk), nokta_ornekle(y_eş, xyk)
            hata[(k_, tur)]["bce"].append((kayip_bce(px, py) - bce_t).cpu())
            hata[(k_, tur)]["dice"].append((kayip_dice(px, py) - dice_t).cpu())
            hata[(k_, tur)]["yanlis"].append((((px > 0) != (py > 0.5)).float().mean(-1) / tahmin_yanlis.clamp(min=1e-6)).cpu())
        if cizim is None and len(rb) >= 1:
            cizim = (x_eş[0].cpu(), y_eş[0].cpu(), torch.rand(1500, 2),
                     belirsizlik_noktalari(x_eş[:1], 500).cpu()[0])
    print(f"60 görüntüde eşleşen {n_cift} (tahmin, GT) çifti; tam ızgara kaybına göre tahmin hatası (işaretli ortalama ± mutlak ortalama):")
    print("  K      tür          BCE ort. sapma  BCE |hata|  Dice ort. sapma  Dice |hata|  yanlış piksel payı / tam oran")
    for (k_, tur) in kos:
        b = torch.cat(hata[(k_, tur)]["bce"]); d = torch.cat(hata[(k_, tur)]["dice"]); y = torch.cat(hata[(k_, tur)]["yanlis"])
        print(f"  {k_:5d}  {tur:11s}  {b.mean().item():+14.4f}  {b.abs().mean().item():10.4f}  {d.mean().item():+15.4f}  {d.abs().mean().item():11.4f}  {y.mean().item():10.2f}")
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    xl_, yl_, rs, bs = cizim
    ax[0].imshow(yl_, cmap="gray"); ax[0].contour((xl_ > 0).numpy(), levels=[0.5], colors="r", linewidths=1)
    ax[0].scatter(rs[:, 0].numpy() * yl_.shape[1], rs[:, 1].numpy() * yl_.shape[0], s=1, c="c")
    ax[0].set_title("rastgele 1500 nokta (GT gri, tahmin sınırı kırmızı)", fontsize=9)
    ax[1].imshow(yl_, cmap="gray"); ax[1].contour((xl_ > 0).numpy(), levels=[0.5], colors="r", linewidths=1)
    ax[1].scatter(bs[:, 0].numpy() * yl_.shape[1], bs[:, 1].numpy() * yl_.shape[0], s=1, c="c")
    ax[1].set_title("belirsizlik tabanlı 500 nokta (%75 en belirsiz)", fontsize=9)
    adl = [f"{k}\n{t[:5]}" for k, t in kos]
    ax[2].bar(range(4), [torch.cat(hata[k]["dice"]).abs().mean().item() for k in kos], color=["#888", "#c33", "#888", "#c33"])
    ax[2].set_xticks(range(4)); ax[2].set_xticklabels(adl, fontsize=8); ax[2].set_title("Dice kaybı |tahmin hatası|", fontsize=9)
    for a in ax[:2]:
        a.axis("off")
    plt.tight_layout(); plt.savefig(CIKTI / "0026_nokta_ornekleme.png", dpi=100); plt.close()

    # =========================================================================================
    bolum("5. Çıkarım kuralları: elle örnek, PQ (Ders 0025) ve maske AP'si")
    # 6 pikselli örnek: iki kişi, bir çim, tekrarlayan kişi, nesne yok, düşük skorlu sorgu
    sg = torch.logit(torch.tensor([
        [.9, .9, .3, .1, .1, .1],      # q0 kişi A
        [.1, .1, .1, .2, .9, .9],      # q1 kişi B
        [.2, .2, .9, .9, .3, .2],      # q2 çim
        [.85, .85, .2, .1, .1, .1],    # q3 q0'ın yinelemesi (daha düşük skor)
        [.5, .5, .5, .5, .5, .5],      # q4 nesne yok
        [.1, .1, .1, .1, .6, .6]])).reshape(6, 1, 6)
    sp = torch.tensor([[.90, .05, .05], [.85, .05, .10], [.05, .82, .13], [.81, .09, .10], [.04, .04, .92], [.60, .30, .10]])
    scl = torch.log(sp)
    print("sınıf olasılıkları (kişi, çim, nesne yok):"); print(sp.numpy())
    sem = anlamsal_kural(scl, sg)
    print("anlamsal skor s(c,p) = sum_q p_q(c) sigma(m_q(p)); satır: kişi, çim:"); print(sem.reshape(2, 6).numpy().round(4))
    print("anlamsal sınıf haritası (0 kişi, 1 çim):", sem.argmax(0).flatten().tolist())
    seg, bilgi = panoptik_kural(scl, sg, nthing=1, esik=0.8, ortusme=0.8)
    skorlu = (sp.max(-1).values[:, None, None] * sg.sigmoid())
    print("skorla ağırlıklı maske s_q sigma(m_q):"); print(skorlu.reshape(6, 6).numpy().round(4))
    print("her piksel için argmax_q:", skorlu.argmax(0).flatten().tolist())
    print("panoptik segment haritası:", seg.flatten().tolist(), "| segmentler (id, sınıf, şey, skor):", [(a, b, c_, round(d, 2)) for a, b, c_, d in bilgi])
    sk_o, cl_o, ik_o = ornek_kural(scl, sg, nthing=1, ust=4)
    print("örnek kuralı (şey sınıfı yalnız kişi): skor =", [round(x, 4) for x in sk_o.tolist()], "sorgu (sıra) ->", ik_o.flatten(1).int().tolist())

    # --- GT (Ders 0025 ile aynı tanım) ve çıkarım
    gt_pan, gt_kat_l = [], []
    for i in IMG:
        h, w = boyut[i]
        pan = np.zeros((h, w), np.int32)
        kat = {}
        liste = sorted([a for a in by_img[i] if not a["iscrowd"]], key=lambda a: -a["area"])
        for n, a in enumerate(liste, 1):
            pan[cg.annToMask(a).astype(bool)] = n
            kat[n] = a["category_id"]
        kal = np.zeros((h, w), bool)
        for a in by_img[i]:
            if a["iscrowd"]:
                kal |= cg.annToMask(a).astype(bool)
        pan[kal] = 0
        pan[(pan == 0) & ~kal] = 500
        kat[500] = ARKA
        for n in list(kat):
            if not (pan == n).any():
                del kat[n]
        gt_pan.append(pan.astype(np.int16)); gt_kat_l.append(kat)

    surumler = ["ben_0.8", "ben_0.5", "ben_0.9", "hf_0.8", "kapali_0.8"]
    ST = {k: {} for k in surumler}
    sonuc_ap, uyum_sem, uyum_hf = [], [], []
    ornek_goruntu = None
    t_dongu = time.time()
    for n, i in enumerate(IMG):
        sl, ml, (H0, W0), (hv, wv), (Hp, Wp), out = cikar(i)
        mu_ = yukselt(ml, H0, W0)
        for ad, esik in (("ben_0.8", 0.8), ("ben_0.5", 0.5), ("ben_0.9", 0.9)):
            seg, bilgi = panoptik_kural(sl, mu_, esik=esik)
            pp, pk = pan_025(seg, bilgi, coco_ids, H0, W0)
            M25.pq_istat(gt_pan[n], gt_kat_l[n], pp, pk, ST[ad])
            if ad == "ben_0.8":
                seg_ben, bilgi_ben = seg.clone(), bilgi
        # HF işlemcisi (aynı eşik 0,8), geçerli bölge kırpılmış çıktıyla
        ham = SimpleNamespace(class_queries_logits=sl[None], masks_queries_logits=ml[None])
        hfp = ISLEMCI.post_process_panoptic_segmentation(ham, threshold=0.8, label_ids_to_fuse=set(range(NTHING, 133)),
                                                         target_sizes=[(H0, W0)])[0]
        bilgi_hf = [(d["id"], d["label_id"], d["label_id"] < NTHING, d["score"]) for d in hfp["segments_info"]]
        pp, pk = pan_025(hfp["segmentation"].to(torch.int32), bilgi_hf, coco_ids, H0, W0)
        M25.pq_istat(gt_pan[n], gt_kat_l[n], pp, pk, ST["hf_0.8"])
        # sınıf haritası uyumu (benimki ve HF): şey sınıfı piksel etiketi
        def sinif_haritasi(seg_, bilgi_):
            s_ = seg_.cpu().numpy().astype(np.int64)
            tab = np.full(max(int(s_.max()), 0) + 2, -1)
            for sid, sinif, _, _ in bilgi_:
                tab[sid] = sinif
            return tab[np.where(s_ > 0, s_, 0)] * (s_ > 0) + (-1) * (s_ <= 0)
        a_, b_ = sinif_haritasi(seg_ben, bilgi_ben), sinif_haritasi(hfp["segmentation"], bilgi_hf)
        uyum_hf.append(float((a_ == b_).mean()))
        # anlamsal ile panoptik sınıf haritası uyumu (panoptik tarafından doldurulan pikseller)
        sem_s = anlamsal_kural(sl, mu_).argmax(0).cpu().numpy()
        dolu = a_ >= 0
        uyum_sem.append(float((sem_s[dolu] == a_[dolu]).mean()) if dolu.any() else 1.0)
        # maske kapatma denemesi
        durum["kapat"] = True
        sl2, ml2, *_ = cikar(i)
        durum["kapat"] = False
        seg2, bilgi2 = panoptik_kural(sl2, yukselt(ml2, H0, W0), esik=0.8)
        pp, pk = pan_025(seg2, bilgi2, coco_ids, H0, W0)
        M25.pq_istat(gt_pan[n], gt_kat_l[n], pp, pk, ST["kapali_0.8"])
        # örnek kuralı -> pycocotools
        sk_i, cl_i, ik_i = ornek_kural(sl, mu_)
        ik_np = ik_i.cpu().numpy()
        for j in range(ik_np.shape[0]):
            if not ik_np[j].any():
                continue
            rle = mu.encode(np.asfortranarray(ik_np[j].astype(np.uint8)))
            rle["counts"] = rle["counts"].decode()
            sonuc_ap.append({"image_id": i, "category_id": coco_ids[int(cl_i[j])], "segmentation": rle, "score": float(sk_i[j])})
        if ornek_goruntu is None and 3 <= sum(a["category_id"] == 1 and not a["iscrowd"] for a in by_img[i]) <= 8:
            ornek_goruntu = (i, mu_.clone(), sl.clone())
    print(f"\n{N_GOR} görüntü, panoptik + hf + kapalı + örnek kuralı birlikte: {time.time() - t_dongu:.0f} sn")
    for ad in surumler:
        for fad, f in (("hepsi", None), ("şeyler", 1), ("doku", 0)):
            o = M25.pq_ozet(ST[ad], cats, f)
            print(f"  {ad:11s} {fad:7s}: PQ {o[0]:.4f}  SQ {o[1]:.4f}  RQ {o[2]:.4f}  (sınıf {o[3]})")
    for ad in ("ben_0.8", "hf_0.8"):
        tp = sum(v[1] for k, v in ST[ad].items() if k != ARKA); fp = sum(v[2] for k, v in ST[ad].items() if k != ARKA)
        fn = sum(v[3] for k, v in ST[ad].items() if k != ARKA)
        print(f"  {ad:11s} şeyler toplamı: TP {tp}, FP {fp}, FN {fn}; arka plan TP {ST[ad][ARKA][1]}, FP {ST[ad][ARKA][2]}, FN {ST[ad][ARKA][3]}")
    print(f"sınıf haritası uyumu: kendi kuralımız ile HF işlemcisi piksel başına ortalama {np.mean(uyum_hf):.4f}; anlamsal kural ile panoptik (dolu pikseller) {np.mean(uyum_sem):.4f}")
    with contextlib.redirect_stdout(io.StringIO()) as tamp:
        cd = cg.loadRes(sonuc_ap)
        E = COCOeval(cg, cd, "segm")
        E.params.imgIds = IMG
        E.evaluate(); E.accumulate(); E.summarize()
    s_ = E.stats
    print(f"maske AP (pycocotools, {len(sonuc_ap)} tespit): AP {s_[0]:.4f}  AP50 {s_[1]:.4f}  AP75 {s_[2]:.4f}  APs {s_[3]:.4f}  APm {s_[4]:.4f}  APl {s_[5]:.4f}")

    # şekil: üç kural
    i_o, mu_o, sl_o = ornek_goruntu
    im_o = np.asarray(oku(i_o))
    H0, W0 = im_o.shape[:2]
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.2))
    ax[0].imshow(im_o); ax[0].set_title(f"görüntü {i_o}", fontsize=9)
    sem_o = anlamsal_kural(sl_o, mu_o).argmax(0).cpu().numpy()
    rs_ = np.zeros((H0, W0, 3), np.uint8)
    for c_ in np.unique(sem_o):
        rs_[sem_o == c_] = renk(int(c_))
    ax[1].imshow(rs_); ax[1].set_title("anlamsal: argmax_c sum_q p_q(c) sigma(m_q)", fontsize=9)
    sk_i, cl_i, ik_i = ornek_kural(sl_o, mu_o)
    ins = np.zeros((H0, W0, 3), np.uint8); ns = 0
    for j in range(len(sk_i)):
        if sk_i[j] >= 0.5 and ik_i[j].any():
            ins[ik_i[j].cpu().numpy()] = renk(j + 50); ns += 1
    ax[2].imshow(ins); ax[2].set_title(f"örnek: skor >= 0,5 olan {ns} maske", fontsize=9)
    seg, bilgi = panoptik_kural(sl_o, mu_o)
    sp_ = seg.cpu().numpy()
    pn = np.zeros((H0, W0, 3), np.uint8)
    for sid, sinif, sey, _ in bilgi:
        pn[sp_ == sid] = renk(sid + 1000 * (0 if sey else 1))
    ax[3].imshow(pn); ax[3].set_title(f"panoptik: {len(bilgi)} segment ({sum(b[2] for b in bilgi)} şey)", fontsize=9)
    for a in ax:
        a.axis("off")
    plt.tight_layout(); plt.savefig(CIKTI / "0026_cikis_kurallari.png", dpi=100); plt.close()

    # =========================================================================================
    bolum("6. Hız: bileşen başına süre ve Mask R-CNN ile karşılaştırma")
    zaman = defaultdict(float)
    sayac = defaultdict(int)

    def sar(modul, ad):
        def on(m, a):
            torch.cuda.synchronize(); zaman["_t"] = time.perf_counter()
        def son(m, a, o):
            torch.cuda.synchronize(); zaman[ad] += time.perf_counter() - zaman["_t"]; sayac[ad] += 1
        modul.register_forward_pre_hook(on); modul.register_forward_hook(son)
    sar(plm.encoder, "gövde"); sar(plm.decoder, "piksel çözücü"); sar(model.model.transformer_module, "dönüştürücü çözücü")
    torch.cuda.reset_peak_memory_stats()
    for i in IMG[:5]:
        cikar(i)                                                  # ısınma
    for k in list(zaman):
        zaman[k] = 0.0
    for k in list(sayac):
        sayac[k] = 0
    n_t = 30
    ms = lambda x: 1000 * x / n_t
    girdiler = {k: [hazirla(i, k, 1333 if k == 800 else int(k * 5 / 3)) for i in IMG[:n_t]] for k in (800, 512, 384)}
    sonuc_hiz = {}
    t_son = 0.0
    for k in (800, 512, 384):
        for g in girdiler[k][:3]:
            model_ileri(g)
        for kk in list(zaman):
            zaman[kk] = 0.0
        t = 0.0
        for g in girdiler[k]:
            torch.cuda.synchronize(); t0 = time.perf_counter()
            sl, ml, (H0, W0), (hv, wv), (Hp, Wp), out = model_ileri(g)
            torch.cuda.synchronize(); t1 = time.perf_counter()
            seg, bilgi = panoptik_kural(sl, yukselt(ml, H0, W0))
            torch.cuda.synchronize(); t2 = time.perf_counter()
            t += t1 - t0; t_son += (t2 - t1) if k == 800 else 0.0
            sonuc_hiz.setdefault(f"son{k}", 0.0); sonuc_hiz[f"son{k}"] += t2 - t1
        sonuc_hiz[f"m2f{k}"] = ms(t); sonuc_hiz[f"son{k}"] = ms(sonuc_hiz[f"son{k}"])
        bil = sum(zaman[kk] for kk in ("gövde", "piksel çözücü", "dönüştürücü çözücü"))
        print(f"Mask2Former Swin-T, GPU, tek görüntü, ilk {n_t} görüntü, kısa kenar {k} (görüntü okuma hariç): model {ms(t):.1f} ms; panoptik sonrası işleme {sonuc_hiz[f'son{k}']:.1f} ms; toplam {ms(t) + sonuc_hiz[f'son{k}']:.1f} ms ({1000 / (ms(t) + sonuc_hiz[f'son{k}']):.1f} görüntü/sn)")
        print(f"  bileşenler (ms): gövde {ms(zaman['gövde']):.1f}, piksel çözücü {ms(zaman['piksel çözücü']):.1f}, dönüştürücü çözücü {ms(zaman['dönüştürücü çözücü']):.1f}; kalan (sınıf ve maske başlıkları) {ms(t) - ms(bil):.1f}")
        if k == 800:
            zaman800 = {kk: ms(zaman[kk]) for kk in ("gövde", "piksel çözücü", "dönüştürücü çözücü")}
    print(f"  tepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    t_son = sonuc_hiz["son800"] / 1000 * n_t
    try:
        import torchvision.models.detection as tvd
        mr = tvd.maskrcnn_resnet50_fpn(weights=tvd.MaskRCNN_ResNet50_FPN_Weights.COCO_V1).to(CIHAZ).eval()
        t = 0.0
        xs = [torch.from_numpy(np.asarray(oku(i), np.float32) / 255).permute(2, 0, 1).to(CIHAZ) for i in IMG[:n_t]]
        with torch.no_grad():
            for x in xs[:3]:
                mr([x])
            for x in xs:
                torch.cuda.synchronize(); t0 = time.perf_counter()
                mr([x])
                torch.cuda.synchronize(); t += time.perf_counter() - t0
        print(f"Mask R-CNN R50-FPN (torchvision, kendi yeniden boyutlama ve maske yapıştırması dahil), aynı görüntüler, kısa kenar 800: {ms(t):.1f} ms ({1000 / ms(t):.1f} görüntü/sn); parametre {sayi(mr):,}")
        sonuc_hiz["mrcnn"] = ms(t)
    except Exception as e:
        print("Mask R-CNN zamanlaması çalıştırılamadı:", type(e).__name__)
    ad_ = ["Mask2Former\n800", "Mask2Former\n512", "Mask2Former\n384"] + (["Mask R-CNN\n800"] if "mrcnn" in sonuc_hiz else [])
    dg_ = [sonuc_hiz["m2f800"] + sonuc_hiz["son800"], sonuc_hiz["m2f512"] + sonuc_hiz["son512"], sonuc_hiz["m2f384"] + sonuc_hiz["son384"]] + ([sonuc_hiz["mrcnn"]] if "mrcnn" in sonuc_hiz else [])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].bar(range(len(dg_)), dg_, color=["#36c", "#69d", "#9bf", "#c63"][:len(dg_)])
    ax[0].set_xticks(range(len(dg_))); ax[0].set_xticklabels(ad_, fontsize=8); ax[0].set_ylabel("ms / görüntü")
    ax[1].bar(["gövde", "piksel\nçözücü", "dönüştürücü\nçözücü", "sonrası\nişleme"],
              [zaman800["gövde"], zaman800["piksel çözücü"], zaman800["dönüştürücü çözücü"], sonuc_hiz["son800"]], color="#36c")
    ax[1].set_ylabel("ms (kısa kenar 800)")
    plt.tight_layout(); plt.savefig(CIKTI / "0026_hiz.png", dpi=100); plt.close()
    print(f"\ntoplam süre {time.time() - t_bas:.0f} s; tepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


ISLEMCI = None
if __name__ == "__main__":
    from transformers import Mask2FormerImageProcessor
    ISLEMCI = Mask2FormerImageProcessor.from_pretrained(MODEL)
    main()
