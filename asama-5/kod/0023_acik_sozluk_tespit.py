"""Ders 0023 — Açık sözlüklü tespit: Grounding DINO, OWLv2, YOLO-World.

Bölümler:
  1. Elle örnek (NumPy): bölge-metin logitleri (OWL sigmoid, YOLO-World afin), Eş. (1) dil güdümlü sorgu
     seçimi, alt cümle dikkat maskesi (HF işleviyle karşılaştırma)
  2. OWLv2: sınıf başlığı ve kutu başlığı sıfırdan, HF çıktısıyla karşılaştırma
  3. Grounding DINO: Eş. (1) gerçek modelde (enc_outputs_class üstünde), belirteç sayısı ve 256 sınırı
  4. YOLO-World: çevrimdışı sözlük, BN + L2 + metin matrisinin tek 1x1 evrişime katlanması (yeniden parametrelendirme)
  5. COCO val2017 alt kümesi (500 görüntü), 80 sınıf, üç model, aynı sınıf listesi: mAP (Ders 0014 değerlendiricisi),
     pycocotools ile çapraz kontrol, kare başına gecikme ve bellek
  6. İstem etkisi: ad / şablon / eş anlamlı / sözlük büyüklüğü (OWLv2 ve YOLO-World); Grounding DINO'da isteme sınıf
     sayısı (1 x 80 ile 4 x 20); NMS gerekli mi
  7. Eşik kalibrasyonu: skor eşiğine göre duyarlılık, anma, F1
  8. Kendi kareler (asama-4/veri/opencv): COCO dışı sözcüklerle nitel sonuç
Ders 0014'ün `coco_degerlendir`, `pycoco`, `letterbox`, `adaylar`, `sonislem` işlevleri içe aktarılır.
Çalıştırma (GPU için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0023_acik_sozluk_tespit.py
Tohum sabit. Veri: asama-5/veri/coco (500 görüntü), asama-4/veri/opencv.
"""
import importlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import transformers
import ultralytics
from PIL import Image

warnings.filterwarnings("ignore")
os.environ["YOLO_AUTOINSTALL"] = "False"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
transformers.logging.set_verbosity_error()

KOD = Path(__file__).resolve().parent
KOK = KOD.parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK / "veri" / "coco"
OPENCV = KOK.parent / "asama-4" / "veri" / "opencv"
sys.path.insert(0, str(KOD))
sys.stdout.reconfigure(encoding="utf-8")
d14 = importlib.import_module("0014_tespit_degerlendirme")

cihaz = "cuda"
torch.manual_seed(0)
torch.backends.cudnn.allow_tf32 = False          # gerçek fp32: yeniden parametrelendirme farkı yuvarlama düzeyinde kalsın
torch.backends.cuda.matmul.allow_tf32 = False
np.random.seed(0)
GD_ADI = "IDEA-Research/grounding-dino-tiny"
OWL_ADI = "google/owlv2-base-patch16-ensemble"
CLIP_ADI = "openai/clip-vit-base-patch32"
YW_YOLU = KOK / "agirlik" / "ultralytics" / "yolov8s-worldv2.pt"
OZEL = [101, 102, 1012, 1029]                    # Grounding DINO ayraç belirteçleri: [CLS] [SEP] . ?


def baslik(s):
    print(f"\n{'=' * 100}\n{s}\n{'=' * 100}", flush=True)


def ms_olc(fn, n=30, isin=3):
    """GPU işlevinin ortanca süresi (ms): cuda olaylarıyla."""
    for _ in range(isin):
        fn()
    t = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        t.append(a.elapsed_time(b))
    return float(np.median(t))


# ============================================================================ 1. elle örnek
def blok_maskesi(ids):
    """Alt cümle dikkat maskesi: iki belirteç yalnız aynı ayraç bloğundaysa birbirine bakar (kendine her zaman).
    Blok = bir ayraçtan sonraki belirteçler ve onları kapatan ayraç. [CLS] ve son [SEP] tek başına kalır."""
    n = len(ids)
    blok = np.zeros(n, int)
    b = 0
    for i, t in enumerate(ids):
        blok[i] = b
        if t in OZEL:
            b += 1
    m = blok[:, None] == blok[None, :]
    m[0, :] = False; m[:, 0] = False; m[n - 1, :] = False; m[:, n - 1] = False
    m |= np.eye(n, dtype=bool)
    return m


def bolum1(tok):
    baslik("1. Elle örnek: bölge-metin logitleri, Eş. (1) sorgu seçimi, alt cümle maskesi")
    np.set_printoptions(precision=4, suppress=True, linewidth=120)
    e = np.array([[3, 4], [12, 5], [-4, 3]], float)           # üç bölge gömmesi (ham)
    w = np.array([[4, 3], [0, 5], [-3, -4]], float)           # üç metin gömmesi (ham): köpek, kedi, bisiklet
    en, wn = e / np.linalg.norm(e, axis=1, keepdims=True), w / np.linalg.norm(w, axis=1, keepdims=True)
    cos = en @ wn.T
    print("bölge normları", np.linalg.norm(e, axis=1), " metin normları", np.linalg.norm(w, axis=1))
    print("kosinüs matrisi (satır: bölge, sütun: metin) =\n", cos)
    b, tau = -0.7, 10.0
    l_owl = (cos + b) * tau
    print(f"OWL tarzı: logit = (cos + {b}) * {tau:g} =\n", l_owl, "\nsigmoid =\n", 1 / (1 + np.exp(-l_owl)))
    alfa, beta = 10.0, -8.0
    l_yw = alfa * cos + beta
    print(f"YOLO-World Eş. (1): s = {alfa:g} * cos + ({beta:g}) =\n", l_yw, "\nsigmoid =\n", 1 / (1 + np.exp(-l_yw)))
    sm = np.exp(cos * 10) / np.exp(cos * 10).sum(1, keepdims=True)
    print("karşılaştırma: aynı cos*10 ile softmax (satır toplamı 1, 'hiçbiri' seçeneği yok) =\n", sm)

    XI = np.array([[1, 0], [0, 1], [2, 1], [-1, 2], [1, -1]], float)    # N_I = 5 görüntü belirteci
    XT = np.array([[1, 1], [-1, 0], [0, -2]], float)                    # N_T = 3 metin belirteci
    S = XI @ XT.T
    mx = S.max(-1)
    top = np.argsort(-mx, kind="stable")[:2]
    print("Eş. (1): X_I X_T^T =\n", S, "\nMax(-1) =", mx, " Top_2 indisleri (1 tabanlı) =", top + 1)
    t = torch.from_numpy(S)
    print("torch.topk ile aynı mı:", sorted(torch.topk(t.max(-1).values, 2).indices.tolist()) == sorted(top.tolist()))

    metin = "cat . traffic light . dog ."
    ids = tok(metin)["input_ids"]
    belirt = tok.convert_ids_to_tokens(ids)
    m = blok_maskesi(ids)
    from transformers.models.grounding_dino.modeling_grounding_dino import generate_masks_with_special_tokens_and_transfer_map as hf_maske
    hm, pos = hf_maske(torch.tensor([ids]), torch.tensor(OZEL))
    print(f"\nalt cümle maskesi: '{metin}' -> belirteçler {belirt}")
    print(m.astype(int))
    print("kendi maskem HF işleviyle aynı:", bool((torch.from_numpy(m) == hm[0].cpu()).all()), " konum kimlikleri (HF):", pos[0].tolist())
    print("kısıtsız dikkatte bakılan çift", len(ids) ** 2, " maskeli:", int(m.sum()))

    # yeniden parametrelendirme oyuncağı: önce BN'li karşıtlık başlığı, sonra tek 1x1 evrişim
    W = np.array([[1, 2], [3, -1]], float); bk = np.array([0.5, -0.5])           # son 1x1 evrişim: 2 -> 2 kanal
    gam, var, bet, mu = np.array([4, 3.]), np.array([4, 9.]), np.array([0.5, -1.]), np.array([1, 2.])   # BN (var = σ² + ε)
    wt, al, bi = np.array([[0.6, 0.8]]), 2.0, -1.0                                # tek metin gömmesi (birim norm), α, β
    z = np.array([1, 2.])
    g = gam / np.sqrt(var)
    e_ = W @ z + bk
    bn = g * (e_ - mu) + bet
    s_dogrudan = al * (wt @ bn) + bi
    A = al * (wt * g) @ W
    c = al * (wt @ (g * (bk - mu) + bet)) + bi
    print("\nyeniden parametrelendirme oyuncağı: z =", z, " e = Wz + b =", e_, " g = γ/√(σ²+ε) =", g)
    print("BN(e) = g(e - μ) + β =", bn, " s (doğrudan) =", s_dogrudan)
    print("katlanmış A = α·w·diag(g)·W =", A, " c = α·w·(g(b - μ) + β) + β_başlık =", c, " s (katlanmış) =", A @ z + c)


# ============================================================================ 2. OWLv2 başlıkları
def owl_yukle():
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    p = Owlv2Processor.from_pretrained(OWL_ADI)
    m = Owlv2ForObjectDetection.from_pretrained(OWL_ADI).to(cihaz).eval()
    return p, m


@torch.no_grad()
def owl_metin(p, m, adlar):
    t = p.tokenizer(adlar, padding="max_length", max_length=16, truncation=True, return_tensors="pt").to(cihaz)
    q = m.owlv2.get_text_features(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
    q = q if torch.is_tensor(q) else q.pooler_output
    return q


def owl_sinif_basligi(m, ozn, q):
    """Sıfırdan: logit = (cos(Wx, q) + kayma(x)) * (elu(ölçek(x)) + 1)."""
    h = m.class_head
    c = h.dense0(ozn)
    c = c / (torch.linalg.norm(c, dim=-1, keepdim=True) + 1e-6)
    q = q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-6)
    cos = c @ q.T
    kayma = h.logit_shift(ozn)
    olcek = F.elu(h.logit_scale(ozn)) + 1
    return (cos + kayma) * olcek, kayma, olcek


def owl_kutu_basligi(m, ozn, ng=60):
    """Sıfırdan: kutu = sigmoid(MLP(x) + b), b: ızgara koordinatının ve yama boyutunun ters sigmoidi.
    HF kodunda koordinat (j + 1) / ng: yamanın sağ-alt köşesi (özgün OWL-ViT uygulamasından devralınmış)."""
    d = m.box_head(ozn)
    eps = 1e-4
    ax = (torch.arange(ng, device=ozn.device) + 1.0) / ng
    cy, cx = torch.meshgrid(ax, ax, indexing="ij")
    merkez = torch.stack([cx, cy], -1).reshape(-1, 2).clamp(0, 1)
    boyut = torch.full_like(merkez, 1.0 / ng)
    inv = lambda x: torch.log(x + eps) - torch.log1p(-x + eps)
    bias = torch.cat([inv(merkez), inv(boyut)], -1)
    return torch.sigmoid(d + bias)


@torch.no_grad()
def owl_goruntu(p, m, im):
    x = p.image_processor(im, return_tensors="pt")["pixel_values"].to(cihaz)
    fm = m.image_embedder(pixel_values=x)[0]
    ozn = fm.reshape(1, -1, fm.shape[-1])
    return x, fm, ozn


def bolum2(adlar, im_yol):
    baslik("2. OWLv2: sınıf ve kutu başlığı sıfırdan, HF çıktısıyla karşılaştırma")
    p, m = owl_yukle()
    print(f"OWLv2 base/16: parametre {sum(x.numel() for x in m.parameters()) / 1e6:.1f} M; görüntü kulesi "
          f"{sum(x.numel() for x in m.owlv2.vision_model.parameters()) / 1e6:.1f} M; metin kulesi "
          f"{sum(x.numel() for x in m.owlv2.text_model.parameters()) / 1e6:.1f} M; sınıf başlığı "
          f"{sum(x.numel() for x in m.class_head.parameters()) / 1e6:.2f} M; kutu başlığı "
          f"{sum(x.numel() for x in m.box_head.parameters()) / 1e6:.2f} M")
    im = Image.open(im_yol).convert("RGB")
    ids = p.tokenizer(adlar, padding="max_length", max_length=16, truncation=True, return_tensors="pt").to(cihaz)
    with torch.no_grad():
        x = p.image_processor(im, return_tensors="pt")["pixel_values"].to(cihaz)
        hf = m(input_ids=ids["input_ids"], attention_mask=ids["attention_mask"], pixel_values=x)
        _, fm, ozn = owl_goruntu(p, m, im)
        q = owl_metin(p, m, adlar)
        logit, kayma, olcek = owl_sinif_basligi(m, ozn[0], q)
        kutu = owl_kutu_basligi(m, ozn[0])
    print(f"görüntü {im.size[0]}x{im.size[1]} -> kare doldurma -> {tuple(x.shape[-2:])}; yama 16x16 -> {fm.shape[1]}x{fm.shape[2]} = "
          f"{fm.shape[1] * fm.shape[2]} belirteç = {fm.shape[1] * fm.shape[2]} kutu")
    print("logit  (3600 x 80): kendi - HF en büyük mutlak fark", f"{(logit - hf.logits[0]).abs().max().item():.2e}",
          " (logit aralığı", f"{hf.logits.min().item():.1f} .. {hf.logits.max().item():.1f})")
    print("kutu   (3600 x 4)  : kendi - HF en büyük mutlak fark", f"{(kutu - hf.pred_boxes[0]).abs().max().item():.2e}")
    print(f"kayma(x): ortalama {kayma.mean().item():.3f}, std {kayma.std().item():.3f}; ölçek(x) = elu + 1: ortalama {olcek.mean().item():.3f}, "
          f"std {olcek.std().item():.3f}, en küçük {olcek.min().item():.3f} (her belirteç kendi kayma ve ölçeğini öğrenir)")
    sk = torch.sigmoid(logit)
    print(f"sigmoid skor: 80 sınıf için en büyük {sk.max().item():.3f}; skor > 0,1 olan (belirteç, sınıf) çifti {(sk > 0.1).sum().item()} / {sk.numel()}")
    nes = torch.sigmoid(hf.objectness_logits[0])
    print(f"nesnelik (objectness) skoru: ortalama {nes.mean().item():.3f}; > 0,5 olan belirteç {(nes > 0.5).sum().item()} / {nes.numel()}")
    del p, m
    torch.cuda.empty_cache()


# ============================================================================ 3. Grounding DINO
def gd_yukle():
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    p = AutoProcessor.from_pretrained(GD_ADI)
    m = AutoModelForZeroShotObjectDetection.from_pretrained(GD_ADI).to(cihaz).eval()
    return p, m


def gd_istem(adlar):
    return " . ".join(adlar) + " ."


def gd_siniflar(ids, n):
    """Belirteç konumlarını sınıfa böl: ayraçlar arasındaki her blok bir sınıf adı."""
    bloklar, cur = [], []
    for i, t in enumerate(ids):
        if t in OZEL:
            if cur:
                bloklar.append(cur)
            cur = []
        else:
            cur.append(i)
    assert len(bloklar) == n, (len(bloklar), n)
    return bloklar


def bolum3(adlar, im_yol):
    baslik("3. Grounding DINO: Eş. (1) gerçek modelde, belirteç sayısı, 256 sınırı")
    p, m = gd_yukle()
    print(f"Grounding DINO tiny: parametre {sum(x.numel() for x in m.parameters()) / 1e6:.1f} M; sorgu sayısı N_q = {m.config.num_queries}; "
          f"en çok metin belirteci {m.config.max_text_len}; kodlayıcı {m.config.encoder_layers} kat, çözücü {m.config.decoder_layers} kat; d = {m.config.d_model}")
    im = Image.open(im_yol).convert("RGB")
    istem = gd_istem(adlar)
    inp = p(images=im, text=istem, return_tensors="pt").to(cihaz)
    ids = inp["input_ids"][0].tolist()
    print(f"80 sınıf bir istemde: {len(ids)} belirteç (sınır 256); sınıf başına ortalama {(len(ids) - 2) / len(adlar):.2f} belirteç")
    print(f"256 sınırına göre tek istemde en çok yaklaşık {int(254 / ((len(ids) - 2) / len(adlar)))} sınıf sığar")
    mk = blok_maskesi(ids)
    from transformers.models.grounding_dino.modeling_grounding_dino import generate_masks_with_special_tokens_and_transfer_map as hf_maske
    hm, _ = hf_maske(torch.tensor([ids]), torch.tensor(OZEL))
    print(f"alt cümle maskesi, 80 sınıflı istem: bakılan çift {int(mk.sum())} / {len(ids) ** 2} (yüzde {100 * mk.sum() / len(ids) ** 2:.1f}); HF işleviyle aynı: {bool((torch.from_numpy(mk) == hm[0].cpu()).all())}")
    ek = [a for a in EK_AD if a not in adlar][:80]
    uzun = p.tokenizer(gd_istem(list(adlar) + ek))["input_ids"]
    blok_u = gd_siniflar(uzun, len(adlar) + len(ek))
    gorulen = sum(1 for b in blok_u if b[-1] < m.config.max_text_len)
    try:
        with torch.no_grad():
            ou = m(**p(images=im, text=gd_istem(list(adlar) + ek), return_tensors="pt").to(cihaz))
        durum = f"model çalıştı, logit boyutu {tuple(ou.logits.shape)}"
    except RuntimeError as h:
        durum = f"model RuntimeError verdi: {str(h)[:90]}"
    print(f"160 sınıflı istem: {len(uzun)} belirteç; {durum}; 256. belirtece kadar tam sığan sınıf {gorulen} / {len(blok_u)}")
    with torch.no_grad():
        o = m(**inp)
    NI, NT = o.enc_outputs_class.shape[1], len(ids)
    print(f"görüntü {im.size[0]}x{im.size[1]} -> {tuple(inp['pixel_values'].shape[-2:])}; N_I = {NI} görüntü belirteci, N_T = {NT} metin belirteci; "
          f"X_I X_T^T boyutu {NI} x {NT} = {NI * NT:,} nokta çarpımı".replace(",", "."))
    S = o.enc_outputs_class[0][:, :NT]
    mx = S.max(-1).values
    sec = torch.topk(mx, m.config.num_queries).indices
    kfark = (o.encoder_pred_boxes[0] - o.enc_outputs_coord_logits[0][sec].sigmoid()).abs().max().item()
    print(f"Eş. (1): Top_900(Max(-1)(X_I X_T^T)) ile benim seçtiğim 900 belirtecin kutuları, modelin seçtiği sorgu kutularıyla aynı sırada aynı mı: en büyük fark {kfark:.1e}")
    print(f"seçilen 900 belirtecin en küçük en-büyük-logiti {mx[sec].min().item():.4f}; seçilmeyenlerin en büyüğü "
          f"{mx[torch.ones_like(mx, dtype=torch.bool).index_fill_(0, sec, False)].max().item():.4f}")
    del p, m
    torch.cuda.empty_cache()


# ============================================================================ 4. YOLO-World
def clip_yukle():
    from transformers import CLIPModel, CLIPTokenizer
    return CLIPTokenizer.from_pretrained(CLIP_ADI), CLIPModel.from_pretrained(CLIP_ADI).to(cihaz).eval()


@torch.no_grad()
def clip_metin(tk, cm, adlar):
    """Ultralytics'in CLIP ViT-B/32 metin kodlayıcısı ile aynı ağırlık: birim normlu 512 boyutlu gömme."""
    t = tk(adlar, padding=True, truncation=True, max_length=77, return_tensors="pt").to(cihaz)
    f = cm.get_text_features(**t)
    f = f if torch.is_tensor(f) else f.pooler_output
    return F.normalize(f.float(), dim=-1)[None]          # (1, C, 512)


def yw_yukle():
    from ultralytics import YOLOWorld
    return YOLOWorld(str(YW_YOLU)).model.to(cihaz).float().eval()


def yw_sozluk(wm, feats):
    wm.txt_feats = feats
    wm.model[-1].nc = feats.shape[1]


def bolum4(adlar, im_yol):
    baslik("4. YOLO-World: çevrimdışı sözlük ve yeniden parametrelendirme")
    wm = yw_yukle()
    tk, cm = clip_yukle()
    bas = wm.model[-1]
    print(f"YOLOv8s-worldv2: parametre {sum(x.numel() for x in wm.parameters()) / 1e6:.2f} M (CLIP metin kulesi hariç); ultralytics {ultralytics.__version__}; "
          f"kafa {type(bas).__name__}, karşıtlık başlığı {type(bas.cv4[0]).__name__}")
    print("öğrenilmiş α = exp(logit_scale) ve β = bias, her ölçek için:",
          [(round(float(h.logit_scale.exp()), 4), round(float(h.bias), 4)) for h in bas.cv4])
    adl = adlar
    ms = ms_olc(lambda: clip_metin(tk, cm, adl), n=10)
    feats = clip_metin(tk, cm, adl)
    print(f"CLIP metin kodlayıcı: 80 ad -> {tuple(feats.shape)} gömme, {ms:.1f} ms (bir kez; kare başına değil). Satır normları {feats.norm(dim=-1).min().item():.4f}..{feats.norm(dim=-1).max().item():.4f}")
    yw_sozluk(wm, feats)
    im = np.asarray(Image.open(im_yol).convert("RGB"))[:, :, ::-1].copy()
    lb, r, sol, ust = d14.letterbox(im)
    x = torch.from_numpy(lb[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255)[None].to(cihaz)
    girdi, cikti = {}, {}
    kancalar = []
    for i in range(3):
        son = bas.cv3[i][-1]
        kancalar.append(son.register_forward_hook(lambda mod, a, o, i=i: girdi.__setitem__(i, a[0].detach())))
        kancalar.append(bas.cv4[i].register_forward_hook(lambda mod, a, o, i=i: cikti.__setitem__(i, o.detach())))
    with torch.no_grad():
        y = wm(x)
    for k in kancalar:
        k.remove()
    print(f"çıktı {tuple(y[0].shape)} = 4 kutu (DFL öncesi çözülmüş) + {feats.shape[1]} sınıf x 8400 çapa")
    for i in range(3):
        son, bn, h = bas.cv3[i][-1], bas.cv4[i].norm, bas.cv4[i]
        g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        W = son.weight[:, :, 0, 0]                                   # (512, c3)
        A = h.logit_scale.exp() * (feats[0] @ (g[:, None] * W))     # (C, c3)
        c = h.logit_scale.exp() * (feats[0] @ (g * (son.bias - bn.running_mean) + bn.bias)) + h.bias
        yeni = F.conv2d(girdi[i], A[:, :, None, None], c)
        ref = cikti[i]
        print(f"ölçek P{i + 3}: cv3 son 1x1 evrişim {tuple(W.shape)} + BN + metin ({feats.shape[1]}x512) -> tek 1x1 evrişim {tuple(A.shape)}; "
              f"en büyük mutlak fark {(yeni - ref).abs().max().item():.2e} (logit aralığı {ref.min().item():.1f}..{ref.max().item():.1f})")
    onc = W.numel() + 512 + 4 * 512 + 2 + feats.numel()
    sonra = A.numel() + c.numel()
    print(f"karşıtlık yolu parametresi (bir ölçek): önce {onc} (son 1x1 evrişim + BN + α, β + 80x512 gömme), sonra {sonra}; "
          f"çapa başına çarpma-toplama: önce {W.numel() + feats.shape[1] * 512}, sonra {A.numel()}")
    print(f"sözlük değişince yeniden hesaplanacak olan: A = α·W̃·diag(g)·W matrisi, {tuple(A.shape)}; ağın geri kalanı aynı kalır")
    del wm, tk, cm
    torch.cuda.empty_cache()


# ============================================================================ 5-7. COCO
def veri_hazirla():
    gt = json.load(open(VERI / "annotations" / "instances_val2017.json", encoding="utf-8"))
    dosyalar = {p.name for p in (VERI / "val2017").iterdir()}
    imgs = sorted([r for r in gt["images"] if r["file_name"] in dosyalar], key=lambda r: r["id"])[:int(os.environ.get("N_IMG", 500))]
    kats = sorted(gt["categories"], key=lambda c: c["id"])
    return gt, imgs, [c["id"] for c in kats], [c["name"] for c in kats]


def sec_ve_donustur(img_id, kat_ids, k, s, c, max_det=100, nms=None):
    """k (n,4) xyxy piksel, s (n,), c (n,) sınıf indisi -> COCO tespit sözlükleri. nms: sınıf bazlı IoU eşiği ya da None."""
    if nms is not None and len(s):
        tut = torchvision.ops.batched_nms(k, s, c, nms)[:max_det]
    else:
        tut = s.argsort(descending=True)[:max_det]
    k, s, c = k[tut].cpu().double(), s[tut].cpu().double(), c[tut].cpu()
    xywh = d14.xyxy_xywh(k).tolist()
    return [{"image_id": img_id, "category_id": int(kat_ids[int(ci)]), "bbox": [float(v) for v in b], "score": float(si)}
            for b, si, ci in zip(xywh, s.tolist(), c.tolist())]


def cxcywh_piksel(b, w, h):
    k = d14.cxcywh_xyxy(b)
    k[:, [0, 2]] = (k[:, [0, 2]] * w).clamp(0, w)
    k[:, [1, 3]] = (k[:, [1, 3]] * h).clamp(0, h)
    return k


EK_AD = ("lamp pillow curtain shelf bottle cap jacket helmet glove sock shoe hat belt scarf wallet backpack umbrella "
         "clock mirror window door fence bridge tower roof wall floor ceiling stairs sign poster painting flag candle "
         "basket bucket barrel box crate jar pot pan plate bowl cup mug tray tablecloth napkin towel blanket carpet "
         "curb pole wire cable antenna balloon kite rope chain lock key coin ticket map book newspaper magazine pen "
         "pencil notebook folder envelope calendar camera speaker headphones microphone printer monitor charger plug "
         "switch bulb battery hammer screwdriver wrench ladder bench stool shelf drawer cabinet fridge oven stove sink "
         "tap faucet bathtub toilet shower tile brick stone rock sand grass tree bush flower leaf branch cloud sky "
         "mountain river lake road sidewalk crosswalk tunnel").split()
EK_AD = list(dict.fromkeys(EK_AD))
ES_ANLAMLI = {"tv": "television", "couch": "sofa", "dining table": "table", "potted plant": "houseplant",
              "cell phone": "mobile phone", "sports ball": "ball", "hair drier": "hair dryer", "remote": "remote control"}


def istem_kumeleri(adlar):
    es = [ES_ANLAMLI.get(a, a) for a in adlar]
    ek = [a for a in EK_AD if a not in adlar]           # COCO adıyla çakışanlar çıkarılır
    return {"ad": list(adlar), "şablon": [f"a photo of a {a}" for a in adlar], "eş anlamlı": es,
            f"ad + {len(ek)} ek ad": list(adlar) + ek}


def calistir_owl(imgs, kat_ids, adlar, kumeler):
    """Her görüntüde görüntü kulesi bir kez; her istem kümesi için sınıf başlığı. Döner: {küme: tespitler}, ek sonuçlar."""
    p, m = owl_yukle()
    q = {k: owl_metin(p, m, v) for k, v in kumeler.items()}
    sonuc = {k: [] for k in kumeler}
    sonuc["ad, NMS yok"] = []
    t0 = time.time()
    for n, r in enumerate(imgs):
        im = Image.open(VERI / "val2017" / r["file_name"]).convert("RGB")
        w, h = im.size
        with torch.no_grad():
            _, fm, ozn = owl_goruntu(p, m, im)
            ozn = ozn[0]
            kutu = owl_kutu_basligi(m, ozn)
            k = cxcywh_piksel(kutu, 1.0, 1.0) * max(w, h)          # kare doldurma sağ/alt: ölçek uzun kenar
            k[:, [0, 2]] = k[:, [0, 2]].clamp(0, w); k[:, [1, 3]] = k[:, [1, 3]].clamp(0, h)
            for ad, qq in q.items():
                lg, _, _ = owl_sinif_basligi(m, ozn, qq)
                sk_tum = torch.sigmoid(lg)
                # sözlükte ek ad varsa onlar da yarışır (ilk 80 sütun COCO sınıfı); tespit adayı için en iyi 3000 çift
                s, ix = sk_tum.flatten().topk(3000)
                ib, ic = ix // sk_tum.shape[1], ix % sk_tum.shape[1]
                ok = ic < len(adlar)
                sonuc[ad] += sec_ve_donustur(r["id"], kat_ids, k[ib[ok]], s[ok], ic[ok], nms=0.5)
                if ad == "ad":
                    sonuc["ad, NMS yok"] += sec_ve_donustur(r["id"], kat_ids, k[ib[ok]], s[ok], ic[ok], nms=None)
    print(f"OWLv2: {len(imgs)} görüntü, {time.time() - t0:.0f} sn", flush=True)
    return sonuc, (p, m, q)


def owl_gecikme(imgs, adlar):
    p, m = owl_yukle()
    q = owl_metin(p, m, adlar)
    xs = [owl_goruntu(p, m, Image.open(VERI / "val2017" / r["file_name"]).convert("RGB"))[0] for r in imgs[:30]]
    it = iter(range(10 ** 9))

    def tam():
        x = xs[next(it) % len(xs)]
        with torch.no_grad():
            fm = m.image_embedder(pixel_values=x)[0]
            ozn = fm.reshape(1, -1, fm.shape[-1])[0]
            owl_sinif_basligi(m, ozn, q)
            owl_kutu_basligi(m, ozn)
    torch.cuda.reset_peak_memory_stats()
    ms = ms_olc(tam)
    bel = torch.cuda.max_memory_allocated() / 2 ** 30
    ms_m = ms_olc(lambda: owl_metin(p, m, adlar), n=10)
    del p, m
    torch.cuda.empty_cache()
    return ms, bel, ms_m


def calistir_gd(imgs, kat_ids, adlar, parca=80):
    """parca: bir istemdeki sınıf sayısı (80: tek istem). Skor = sınıfın belirteçleri üzerinde en büyük sigmoid."""
    p, m = gd_yukle()
    sonuc = []
    t0 = time.time()
    gruplar = [list(range(i, min(i + parca, len(adlar)))) for i in range(0, len(adlar), parca)]
    for r in imgs:
        im = Image.open(VERI / "val2017" / r["file_name"]).convert("RGB")
        w, h = im.size
        K, S, C = [], [], []
        for g in gruplar:
            inp = p(images=im, text=gd_istem([adlar[i] for i in g]), return_tensors="pt").to(cihaz)
            blok = gd_siniflar(inp["input_ids"][0].tolist(), len(g))
            with torch.no_grad():
                o = m(**inp)
            pr = o.logits[0].sigmoid()                                   # (900, 256)
            sk = torch.stack([pr[:, b].max(1).values for b in blok], 1)  # (900, |g|)
            kut = cxcywh_piksel(o.pred_boxes[0], w, h)
            s, ix = sk.flatten().topk(100)
            ib, ic = ix // sk.shape[1], ix % sk.shape[1]
            K.append(kut[ib]); S.append(s); C.append(torch.tensor([g[j] for j in ic.tolist()], device=cihaz))
        sonuc += sec_ve_donustur(r["id"], kat_ids, torch.cat(K), torch.cat(S), torch.cat(C), nms=None)
    print(f"Grounding DINO (istem başına {parca} sınıf): {len(imgs)} görüntü, {time.time() - t0:.0f} sn", flush=True)
    del p, m
    torch.cuda.empty_cache()
    return sonuc


def gd_gecikme(imgs, adlar):
    p, m = gd_yukle()
    girdiler = {}
    for ad, a in (("80 sınıf", adlar), ("20 sınıf", adlar[:20])):
        girdiler[ad] = [p(images=Image.open(VERI / "val2017" / r["file_name"]).convert("RGB"), text=gd_istem(a), return_tensors="pt").to(cihaz)
                        for r in imgs[:20]]
    sonuc = {}
    for ad, gi in girdiler.items():
        it = iter(range(10 ** 9))

        def tam():
            with torch.no_grad():
                m(**gi[next(it) % len(gi)])
        torch.cuda.reset_peak_memory_stats()
        ms = ms_olc(tam, n=20)
        sonuc[ad] = (ms, torch.cuda.max_memory_allocated() / 2 ** 30)
    del p, m
    torch.cuda.empty_cache()
    return sonuc


def calistir_yw(imgs, kat_ids, adlar, kumeler, tk, cm):
    wm = yw_yukle()
    feats = {k: clip_metin(tk, cm, v) for k, v in kumeler.items()}
    sonuc = {k: [] for k in kumeler}
    sonuc["ad, NMS yok"] = []
    t0 = time.time()
    for r in imgs:
        bgr = np.asarray(Image.open(VERI / "val2017" / r["file_name"]).convert("RGB"))[:, :, ::-1].copy()
        lb, ol, sol, ust = d14.letterbox(bgr)
        x = torch.from_numpy(lb[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255)[None].to(cihaz)
        a_ = dict(r=ol, sol=sol, ust=ust, h=bgr.shape[0], w=bgr.shape[1])
        for ad, f in feats.items():
            yw_sozluk(wm, f)
            with torch.no_grad():
                ham = wm(x)[0][0]
            k, s, c = d14.adaylar(ham)
            ok = c < len(adlar)
            k, s, c = d14.geri_olcekle(k[ok], a_).to(cihaz), s[ok], c[ok]
            sonuc[ad] += sec_ve_donustur(r["id"], kat_ids, k, s, c, nms=0.7)
            if ad == "ad":
                sonuc["ad, NMS yok"] += sec_ve_donustur(r["id"], kat_ids, k, s, c, nms=None)
    print(f"YOLO-World: {len(imgs)} görüntü, {time.time() - t0:.0f} sn", flush=True)
    del wm
    torch.cuda.empty_cache()
    return sonuc


def yw_gecikme(imgs, adlar, tk, cm):
    wm = yw_yukle()
    yw_sozluk(wm, clip_metin(tk, cm, adlar))
    xs = []
    for r in imgs[:30]:
        bgr = np.asarray(Image.open(VERI / "val2017" / r["file_name"]).convert("RGB"))[:, :, ::-1].copy()
        lb = d14.letterbox(bgr)[0]
        xs.append(torch.from_numpy(lb[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255)[None].to(cihaz))
    it = iter(range(10 ** 9))

    def tam():
        with torch.no_grad():
            wm(xs[next(it) % len(xs)])
    torch.cuda.reset_peak_memory_stats()
    ms = ms_olc(tam, n=50)
    bel = torch.cuda.max_memory_allocated() / 2 ** 30
    del wm
    torch.cuda.empty_cache()
    return ms, bel


def eslesme_bayraklari(gt, dets, ids):
    """Sınıf bazlı IoU 0,5 eşlemesi, skor sırasıyla açgözlü (iscrowd GT dışarıda). Döner: skorlar, tp bayrağı, GT sayısı.
    Açgözlü eşleme skor sırasıyla yürüdüğünden, skor >= eşik olan tespitlerin eşlemesi bütün tespitlerin eşlemesinin
    önekidir: eşik taramasında yeniden eşleme gerekmez."""
    from collections import defaultdict
    g, d = defaultdict(list), defaultdict(list)
    kume = set(ids)
    for a in gt["annotations"]:
        if a["image_id"] in kume and not a["iscrowd"]:
            g[a["image_id"], a["category_id"]].append(a["bbox"])
    for t in dets:
        d[t["image_id"], t["category_id"]].append(t)
    skor, tp = [], []
    for anahtar, lst in d.items():
        lst = sorted(lst, key=lambda t: -t["score"])
        gb = np.array(g.get(anahtar, []), float).reshape(-1, 4)
        skor += [t["score"] for t in lst]
        if len(gb) == 0:
            tp += [False] * len(lst)
            continue
        iou = d14.coco_bbox_iou(np.array([t["bbox"] for t in lst], float), gb, np.zeros(len(gb), bool))
        dolu = np.zeros(len(gb), bool)
        for i in range(len(lst)):
            v = np.where(dolu, -1, iou[i])
            j = v.argmax()
            ok = v[j] >= 0.5
            if ok:
                dolu[j] = True
            tp.append(bool(ok))
    return np.array(skor), np.array(tp), sum(len(v) for v in g.values())


def pr_f1(bayrak, esik):
    skor, tp, ngt = bayrak
    m = skor >= esik
    n, k = int(m.sum()), int(tp[m].sum())
    P, R = k / max(n, 1), k / ngt
    return P, R, (2 * P * R / (P + R) if P + R else 0.0), n


def bolum5_7():
    baslik("5. COCO val2017 alt kümesi: üç model, aynı 80 sınıf listesi")
    gt, imgs, kat_ids, adlar = veri_hazirla()
    ids = [r["id"] for r in imgs]
    print(f"{len(imgs)} görüntü, {len(adlar)} sınıf, GT kutusu {sum(a['image_id'] in set(ids) for a in gt['annotations'])}")
    kumeler = istem_kumeleri(adlar)
    print("ek ad sayısı", len(kumeler[list(kumeler)[-1]]) - len(adlar), "; eş anlamlı değişen sınıflar:", ES_ANLAMLI)
    tk, cm = clip_yukle()

    owl, _ = calistir_owl(imgs, kat_ids, adlar, kumeler)
    yw = calistir_yw(imgs, kat_ids, adlar, kumeler, tk, cm)
    gd = calistir_gd(imgs, kat_ids, adlar, parca=80)
    gd_ilk100 = [t for t in gd if t["image_id"] in set(ids[:50])]
    gd20 = calistir_gd(imgs[:50], kat_ids, adlar, parca=20)

    ana = {"Grounding DINO-T": gd, "OWLv2 B/16": owl["ad"], "YOLO-World-S v2": yw["ad"]}
    print("\nDers 0014 değerlendiricisi (coco_degerlendir) ile, 500 görüntü; kapalı küme başvurusu: Ders 0014 YOLO11n (COCO'da eğitilmiş) mAP 0.4287")
    print(f"{'model':<18}{'mAP':>8}{'AP50':>8}{'AP75':>8}{'APs':>8}{'APm':>8}{'APl':>8}{'AR100':>8}{'tespit':>9}")
    sonuc = {}
    for ad, dets in ana.items():
        s = d14.coco_degerlendir(gt, dets, img_ids=ids)["stats"]
        sonuc[ad] = s
        print(f"{ad:<18}{s[0]:8.4f}{s[1]:8.4f}{s[2]:8.4f}{s[3]:8.4f}{s[4]:8.4f}{s[5]:8.4f}{s[8]:8.4f}{len(dets):9d}")
    ev = {}

    def E(anahtar, dets, img_ids=ids):
        """pycocotools değerlendiricisi, bir kez hesaplanıp saklanır."""
        if anahtar not in ev:
            ev[anahtar] = d14.pycoco(gt, dets, img_ids=img_ids)
        return ev[anahtar]
    fark = max(float(np.abs(sonuc[ad] - E(ad, dets).stats).max()) for ad, dets in ana.items())
    print(f"pycocotools çapraz kontrol: 3 model x 12 istatistiğin en büyük mutlak farkı {fark:.1e}")

    baslik("5b. Gecikme ve bellek (fp32, toplu iş 1, ön işleme hariç, GPU olayları, 30 kare ortancası)")
    ms_y, bel_y = yw_gecikme(imgs, adlar, tk, cm)
    ms_o, bel_o, ms_om = owl_gecikme(imgs, adlar)
    gl = gd_gecikme(imgs, adlar)
    print(f"{'model':<34}{'ms/kare':>9}{'kare/sn':>9}{'tepe bellek GB':>16}")
    satir = {"YOLO-World-S v2 (sözlük çevrimdışı)": (ms_y, bel_y), "OWLv2 B/16 (metin önbellekte)": (ms_o, bel_o),
             "Grounding DINO-T, 80 sınıf (1 istem)": gl["80 sınıf"], "Grounding DINO-T, 20 sınıf (1 istem)": gl["20 sınıf"]}
    for ad, (ms, bel) in satir.items():
        print(f"{ad:<34}{ms:9.1f}{1000 / ms:9.1f}{bel:16.2f}")
    print(f"Grounding DINO 80 sınıfı 4 x 20 isteme bölünce kare başına {4 * gl['20 sınıf'][0]:.1f} ms; OWLv2 metin kodlama (80 ad, bir kez) {ms_om:.1f} ms")
    lat = {"Grounding DINO-T": gl["80 sınıf"][0], "OWLv2 B/16": ms_o, "YOLO-World-S v2": ms_y}

    baslik("6. İstem etkisi (pycocotools, 500 görüntü)")
    print(f"{'istem kümesi':<22}{'OWLv2 mAP':>11}{'YOLO-World mAP':>16}")
    ist = {}
    for ad in kumeler:
        a, b = E("owl " + ad, owl[ad]).stats[0], E("yw " + ad, yw[ad]).stats[0]
        ist[ad] = (a, b)
        print(f"{ad:<22}{a:11.4f}{b:16.4f}")
    # sınıf başına: eş anlamlı değişimi
    print("\neş anlamlı değişiminin sınıf AP'sine etkisi (AP50:95; önce -> sonra)")
    e_ad, e_es, y_ad, y_es = E("owl ad", None), E("owl eş anlamlı", None), E("yw ad", None), E("yw eş anlamlı", None)

    def sinif_ap(e, ci):
        pr = e.eval["precision"][:, :, ci, 0, 2]
        return float(pr[pr > -1].mean()) if (pr > -1).any() else float("nan")
    print(f"{'sınıf':<14}{'yeni ad':<16}{'OWLv2':>16}{'YOLO-World':>18}")
    for a, y in ES_ANLAMLI.items():
        ci = adlar.index(a)
        print(f"{a:<14}{y:<16}{sinif_ap(e_ad, ci):7.3f}->{sinif_ap(e_es, ci):6.3f}{sinif_ap(y_ad, ci):9.3f}->{sinif_ap(y_es, ci):6.3f}")
    print("\nNMS gerekli mi (500 görüntü, tespit/görüntü sınırı 100)")
    nm = {}
    for ad, dd in (("OWLv2 B/16", (owl["ad"], owl["ad, NMS yok"])), ("YOLO-World-S v2", (yw["ad"], yw["ad, NMS yok"]))):
        on = "owl" if ad.startswith("OWL") else "yw"
        nm[ad] = (E(on + " ad", None).stats[0], E(on + " ad, NMS yok", dd[1]).stats[0])
        print(f"{ad:<18} NMS ile {nm[ad][0]:.4f}   NMS'siz {nm[ad][1]:.4f}")
    print(f"Grounding DINO-T   NMS'siz {sonuc['Grounding DINO-T'][0]:.4f} (DETR ailesi: kümeyle eşleşme, NMS uygulanmadı; Ders 0018)")
    print("\nGrounding DINO'da istem başına sınıf sayısı (ilk 50 görüntü)")
    i100 = ids[:50]
    a1, a2 = E("gd 1x80", gd_ilk100, i100).stats[0], E("gd 4x20", gd20, i100).stats[0]
    print(f"1 x 80 sınıf (tek istem): mAP {a1:.4f};  4 x 20 sınıf (dört istem, 4 kat kare maliyeti): mAP {a2:.4f}")

    baslik("7. Eşik kalibrasyonu: skor eşiğine göre duyarlılık / anma / F1 (IoU 0,5, sınıf bazlı, 500 görüntü)")
    esikler = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    f1, bay = {}, {}
    for ad, dets in ana.items():
        bay[ad] = eslesme_bayraklari(gt, dets, ids)
        f1[ad] = [pr_f1(bay[ad], e) for e in esikler]
    print(f"{'eşik':<6}" + "".join(f"{ad:>34}" for ad in ana))
    print(f"{'':<6}" + "".join(f"{'P / R / F1 (tespit)':>34}" for _ in ana))
    for i, e in enumerate(esikler):
        print(f"{e:<6.2f}" + "".join(f"{f1[ad][i][0]:8.3f} /{f1[ad][i][1]:6.3f} /{f1[ad][i][2]:6.3f} ({f1[ad][i][3]:6d})" for ad in ana))
    en_iyi = {}
    for ad, dets in ana.items():
        kaba = np.linspace(0.02, 0.9, 45)
        v = [pr_f1(bay[ad], e)[2] for e in kaba]
        en_iyi[ad] = (float(kaba[int(np.argmax(v))]), float(max(v)))
        print(f"{ad}: en iyi F1 {en_iyi[ad][1]:.3f}, eşik {en_iyi[ad][0]:.2f} (0,02 ile 0,90 arası 45 noktalı ızgara)")
    print("sonuç: bir model için seçilen eşik ötekine taşınmaz; skor ölçekleri farklıdır")

    # şekiller
    renk = {"Grounding DINO-T": "#1b6ca8", "OWLv2 B/16": "#c2410c", "YOLO-World-S v2": "#15803d"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for ad in ana:
        ax[0].scatter(lat[ad], sonuc[ad][0], s=90, color=renk[ad], label=ad)
    ax[0].set_xscale("log"); ax[0].set_xticks([10, 20, 50, 100, 200]); ax[0].set_xticklabels(["10", "20", "50", "100", "200"])
    ax[0].minorticks_off(); ax[0].set_xlabel("kare başına ms (log)"); ax[0].set_ylabel("COCO mAP (500 görüntü)")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3); ax[0].set_title("Doğruluk - gecikme, 80 sınıf, sıfır atış")
    for i, ad in enumerate(ana):
        ax[1].bar(i, sonuc[ad][1], color=renk[ad], alpha=.4, width=.8); ax[1].bar(i, sonuc[ad][0], color=renk[ad], width=.45)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["G-DINO-T", "OWLv2", "YOLO-W-S"]); ax[1].set_title("AP50 (açık, geniş) ve mAP (koyu, dar)")
    ax[1].grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(CIKTI / "0023_map_gecikme.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for ad in ana:
        ax[0].plot(esikler, [x[2] for x in f1[ad]], "o-", color=renk[ad], label=ad)
    ax[0].set_xlabel("skor eşiği"); ax[0].set_ylabel("F1 (IoU 0,5)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[0].set_title("Eşik duyarlılığı")
    for ad in ana:
        ax[1].plot([x[1] for x in f1[ad]], [x[0] for x in f1[ad]], "o-", color=renk[ad], label=ad)
    ax[1].set_xlabel("anma"); ax[1].set_ylabel("duyarlılık"); ax[1].grid(alpha=.3); ax[1].set_title("Eşiğin izlediği P-R yolu")
    fig.tight_layout(); fig.savefig(CIKTI / "0023_esik_f1.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ks = list(kumeler)
    xx = np.arange(len(ks))
    ax.bar(xx - .2, [ist[k][0] for k in ks], .4, color=renk["OWLv2 B/16"], label="OWLv2")
    ax.bar(xx + .2, [ist[k][1] for k in ks], .4, color=renk["YOLO-World-S v2"], label="YOLO-World")
    ax.set_xticks(xx); ax.set_xticklabels(ks, fontsize=8); ax.set_ylabel("COCO mAP"); ax.legend(); ax.grid(alpha=.3, axis="y")
    ax.set_title("İstem kümesinin mAP'e etkisi")
    fig.tight_layout(); fig.savefig(CIKTI / "0023_istem_etkisi.png", dpi=130); plt.close(fig)
    del tk, cm
    torch.cuda.empty_cache()
    return en_iyi


# ============================================================================ 8. kendi kareler
def bolum8(en_iyi):
    baslik("8. Kendi kareler (asama-4/veri/opencv): COCO dışı sözcüklerle, her modelin en iyi F1 eşiğiyle")
    isler = [("fruits.jpg", ["kiwi", "lemon", "lime", "banana", "orange", "red cabbage"]),
             ("messi5.jpg", ["soccer ball", "player", "goalkeeper", "referee"])]
    tk, cm = clip_yukle()
    gp, gm = gd_yukle()
    op, om = owl_yukle()
    wm = yw_yukle()
    renk = ["#e11d48", "#2563eb", "#16a34a", "#d97706", "#7c3aed", "#0891b2"]
    fig, ax = plt.subplots(len(isler), 3, figsize=(13, 4.3 * len(isler)))
    for r, (dosya, kelimeler) in enumerate(isler):
        im = Image.open(OPENCV / dosya).convert("RGB")
        w, h = im.size
        sonuc = {}
        with torch.no_grad():
            inp = gp(images=im, text=gd_istem(kelimeler), return_tensors="pt").to(cihaz)
            blok = gd_siniflar(inp["input_ids"][0].tolist(), len(kelimeler))
            o = gm(**inp)
            pr = o.logits[0].sigmoid()
            sk = torch.stack([pr[:, b].max(1).values for b in blok], 1)
            kut = cxcywh_piksel(o.pred_boxes[0], w, h)
            sonuc["Grounding DINO-T"] = (kut, sk)
            _, _, ozn = owl_goruntu(op, om, im)
            lg, _, _ = owl_sinif_basligi(om, ozn[0], owl_metin(op, om, kelimeler))
            k = cxcywh_piksel(owl_kutu_basligi(om, ozn[0]), 1.0, 1.0) * max(w, h)
            k[:, [0, 2]] = k[:, [0, 2]].clamp(0, w); k[:, [1, 3]] = k[:, [1, 3]].clamp(0, h)
            sonuc["OWLv2 B/16"] = (k, torch.sigmoid(lg))
            yw_sozluk(wm, clip_metin(tk, cm, kelimeler))
            bgr = np.asarray(im)[:, :, ::-1].copy()
            lb, ol, sol, ust = d14.letterbox(bgr)
            x = torch.from_numpy(lb[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255)[None].to(cihaz)
            k, s, c = d14.adaylar(wm(x)[0][0], guven=0.01)
            k = d14.geri_olcekle(k, dict(r=ol, sol=sol, ust=ust, h=h, w=w)).to(cihaz)
            sonuc["YOLO-World-S v2"] = (k, s.to(cihaz), c.to(cihaz))
        print(f"\n{dosya} ({w}x{h}), sözcükler {kelimeler}")
        for j, (ad, v) in enumerate(sonuc.items()):
            if len(v) == 2:
                kk, sc = v
                s, ix = sc.flatten().topk(300)
                ib, ic = ix // sc.shape[1], ix % sc.shape[1]
                kk, s, c = kk[ib], s, ic
            else:
                kk, s, c = v
            e = en_iyi[ad][0]
            m_ = s >= e
            kk, s, c = kk[m_], s[m_], c[m_]
            tut = torchvision.ops.batched_nms(kk, s, c, 0.5)[:20]
            kk, s, c = kk[tut].cpu(), s[tut].cpu(), c[tut].cpu()
            say = {kelimeler[i]: int((c == i).sum()) for i in range(len(kelimeler))}
            print(f"  {ad:<18} eşik {e:.2f}: {len(s)} kutu; sınıf başına {say}; en yüksek skor {float(s.max()) if len(s) else 0:.3f}")
            a_ = ax[r, j]
            a_.imshow(im); a_.axis("off"); a_.set_title(f"{ad} (eşik {e:.2f}, {len(s)} kutu)", fontsize=9)
            for b, sc_, ci in zip(kk.tolist(), s.tolist(), c.tolist()):
                a_.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=renk[ci % 6], lw=2))
                a_.text(b[0] + 2, b[1] + 12, f"{kelimeler[ci]} {sc_:.2f}", color="white", fontsize=7,
                        bbox=dict(fc=renk[ci % 6], ec="none", pad=1, alpha=.85))
    fig.tight_layout(); fig.savefig(CIKTI / "0023_nitel.png", dpi=110); plt.close(fig)


T0 = time.time()


def main():
    print(f"torch {torch.__version__}, transformers {transformers.__version__}, ultralytics {ultralytics.__version__}, cihaz {cihaz} "
          f"({torch.cuda.get_device_name(0)})")
    _, imgs, kat_ids, adlar = veri_hazirla()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GD_ADI)
    bolum1(tok)
    im_yol = VERI / "val2017" / imgs[0]["file_name"]
    bolum2(adlar, im_yol)
    bolum3(adlar, im_yol)
    bolum4(adlar, im_yol)
    en_iyi = bolum5_7()
    bolum8(en_iyi)
    print(f"\ntepe GPU belleği (bu süreç) {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB; toplam süre {time.time() - T0:.0f} sn")


if __name__ == "__main__":
    main()
