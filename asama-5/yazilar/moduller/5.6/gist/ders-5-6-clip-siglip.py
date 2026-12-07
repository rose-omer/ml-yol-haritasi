"""Ders 0022 — CLIP ve SigLIP: metin-görüntü hizalama.

Bölümler:
  1. Kayıplar sıfırdan: 3x3 elle örnek; CLIP simetrik softmax kaybı (makale Şekil 3) ve
     SigLIP sigmoid kaybı (Algorithm 1); döngü, matris, autograd gradyanı
  2. SigLIP sapma ilklendirmesi: N=1024 rastgele birim vektörde b=0 ve b=-10
  3. Önceden eğitilmiş CLIP ViT-B/32 ve SigLIP 2 ViT-B/16: ağırlık yükleme, sıcaklık ve sapma,
     kendi kaybımızın HF kaybıyla denetimi, GPU ön işleme denetimi
  4. Sıfır atışlı sınıflandırıcı: sınıf adlarından metin gömmesi tablosu (CIFAR-10 test, 10 000 görüntü)
     istem şablonu, tek tek şablonlar, istem topluluğu (gömme uzayında ortalama)
  5. COCO nesne kırpıkları: sınıf adı eş anlamlılığı (tv / television, couch / sofa)
  6. Doğrusal yoklama (aynı gömmeler) ve sıfır atışlı ile az örnekli karşılaştırma
  7. Dağılım kayması (gri, 16x16 çözünürlük, ikisi): sıfır atışlı ve doğrusal yoklama düşüşü
  8. Açık küme: softmax ve sigmoid skorun bilinmeyen sınıfı ayırması (AUROC)
Çalıştırma (GPU için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-5/kod/0022_clip_siglip.py
Tohum sabit. Veri: asama-5/veri/cifar-10-batches-py ve asama-5/veri/coco.
"""
import json
import pickle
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
import transformers
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoProcessor, AutoTokenizer

warnings.filterwarnings("ignore")
KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri"
t_bas = time.time()
sys.stdout.reconfigure(encoding="utf-8")
transformers.logging.set_verbosity_error()

np.random.seed(0)
torch.manual_seed(0)
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
print(f"torch {torch.__version__}, transformers {transformers.__version__}, cihaz {cihaz}")


# ---------------------------------------------------------------------------
# 1. Kayıplar sıfırdan
# ---------------------------------------------------------------------------
def clip_kaybi_dongu(cos, olcek):
    """CLIP Şekil 3: logits = cos * exp(t); loss = (loss_i + loss_t) / 2. Döngüyle, tanımdaki gibi."""
    n = cos.shape[0]
    z = cos * olcek
    kay_satir = 0.0                       # görüntü i, n metin arasında: -ln softmax(z[i, :])[i]
    for i in range(n):
        kay_satir += -(z[i, i] - np.log(np.exp(z[i, :]).sum()))
    kay_sutun = 0.0                       # metin j, n görüntü arasında: -ln softmax(z[:, j])[j]
    for j in range(n):
        kay_sutun += -(z[j, j] - np.log(np.exp(z[:, j]).sum()))
    return kay_satir / n, kay_sutun / n, (kay_satir / n + kay_sutun / n) / 2


def clip_kaybi(cos, olcek):
    z = cos * olcek
    et = torch.arange(z.shape[0], device=z.device)
    return (F.cross_entropy(z, et) + F.cross_entropy(z.T, et)) / 2


def siglip_kaybi_dongu(cos, t, b):
    """SigLIP Bölüm 3.2: -1/|B| sum_i sum_j ln sigmoid(z_ij (t cos_ij + b)); z = +1 köşegende, -1 dışında."""
    n = cos.shape[0]
    toplam, ayrinti = 0.0, np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            z = 1.0 if i == j else -1.0
            l = z * (t * cos[i, j] + b)
            ayrinti[i, j] = np.log1p(np.exp(-l))          # -ln sigmoid(l)
            toplam += ayrinti[i, j]
    return toplam / n, ayrinti


def siglip_kaybi(cos, t, b):
    """Algorithm 1: l = -sum(log_sigmoid(labels * logits)) / n."""
    n = cos.shape[0]
    etiket = 2 * torch.eye(n, device=cos.device, dtype=cos.dtype) - 1
    return -F.logsigmoid(etiket * (cos * t + b)).sum() / n


print("\n=== 1. Kayıplar sıfırdan: 3x3 elle örnek ===")
cos3 = np.array([[0.8, 0.2, 0.1],
                 [0.3, 0.6, 0.2],
                 [0.0, 0.1, 0.5]])
olcek = 5.0
z3 = cos3 * olcek
print("logits = cos * 5 =\n", np.round(z3, 3))
e = np.exp(z3)
print("exp(logits) =\n", np.round(e, 3))
print("satır toplamları (görüntü başına):", np.round(e.sum(1), 3))
print("sütun toplamları (metin başına)   :", np.round(e.sum(0), 3))
p_satir = np.diag(e) / e.sum(1)
p_sutun = np.diag(e) / e.sum(0)
print("köşegen olasılığı, satır softmax :", np.round(p_satir, 4))
print("köşegen olasılığı, sütun softmax :", np.round(p_sutun, 4))
print("-ln p satır:", np.round(-np.log(p_satir), 4), "  -ln p sütun:", np.round(-np.log(p_sutun), 4))
ks, kt, k_cl = clip_kaybi_dongu(cos3, olcek)
print(f"loss_satir = {ks:.4f}, loss_sutun = {kt:.4f}, CLIP kaybı = {k_cl:.4f}")
c3 = torch.tensor(cos3, dtype=torch.float64, requires_grad=True)
k_t = clip_kaybi(c3, olcek)
print(f"torch cross_entropy ile CLIP kaybı = {k_t.item():.4f}  (fark {abs(k_t.item() - k_cl):.1e})")
# gradyan: dL/dz = (P_satir - I + P_sutun - I) / (2n)
z_t = torch.tensor(z3, dtype=torch.float64, requires_grad=True)
et3 = torch.arange(3)
((F.cross_entropy(z_t, et3) + F.cross_entropy(z_t.T, et3)) / 2).backward()
P_sat = e / e.sum(1, keepdims=True)
P_sut = e / e.sum(0, keepdims=True)
g_el = (P_sat - np.eye(3) + P_sut - np.eye(3)) / (2 * 3)
print("dL/dz autograd =\n", np.round(z_t.grad.numpy(), 4))
print(f"dL/dz formül (P_satir + P_sutun - 2I)/(2n) ile fark: {np.abs(z_t.grad.numpy() - g_el).max():.1e}")

t_s, b_s = 5.0, -2.0
print(f"\nSigLIP: t = {t_s}, b = {b_s}")
zs = cos3 * t_s + b_s
print("logits = t cos + b =\n", np.round(zs, 3))
k_sg, ayr = siglip_kaybi_dongu(cos3, t_s, b_s)
print("her çiftin kaybı -ln sigmoid(z logit) =\n", np.round(ayr, 4))
print(f"köşegen (pozitif) toplamı = {np.trace(ayr):.4f}, köşegen dışı (negatif) toplamı = {ayr.sum() - np.trace(ayr):.4f}")
print(f"SigLIP kaybı = toplam / n = {k_sg:.4f}")
k_sg_t = siglip_kaybi(c3, t_s, b_s)
print(f"Algorithm 1 (logsigmoid) ile = {k_sg_t.item():.4f}  (fark {abs(k_sg_t.item() - k_sg):.1e})")
zl = torch.tensor(zs, dtype=torch.float64, requires_grad=True)
etk = 2 * torch.eye(3, dtype=torch.float64) - 1
(-F.logsigmoid(etk * zl).sum() / 3).backward()
sig = 1 / (1 + np.exp(-zs))
g_sg = (sig - np.eye(3)) / 3
print("dL/dlogit autograd =\n", np.round(zl.grad.numpy(), 4))
print(f"dL/dlogit formül (sigmoid(l) - y)/n ile fark: {np.abs(zl.grad.numpy() - g_sg).max():.1e}")
# t ve b gradyanı
tt = torch.tensor(t_s, dtype=torch.float64, requires_grad=True)
bb = torch.tensor(b_s, dtype=torch.float64, requires_grad=True)
siglip_kaybi(torch.tensor(cos3), tt, bb).backward()
print(f"dL/db = {bb.grad.item():.4f} (formül: sum(g)  = {g_sg.sum():.4f}),  dL/dt = {tt.grad.item():.4f}"
      f" (formül: sum(g * cos) = {(g_sg * cos3).sum():.4f})")

# ---------------------------------------------------------------------------
# 2. SigLIP sapma ilklendirmesi
# ---------------------------------------------------------------------------
print("\n=== 2. SigLIP sapma ilklendirmesi (N=1024, d=512, rastgele birim vektörler) ===")
g = torch.Generator().manual_seed(0)
N, D = 1024, 512
xi = F.normalize(torch.randn(N, D, generator=g, dtype=torch.float64), dim=1)
yj = F.normalize(torch.randn(N, D, generator=g, dtype=torch.float64), dim=1)
cos_r = xi @ yj.T
print(f"rastgele çiftlerde cos: ort {cos_r.mean().item():+.4f}, std {cos_r.std().item():.4f}  (1/sqrt(d) = {D ** -0.5:.4f})")
for bad in (0.0, -10.0):
    tt = torch.tensor(10.0, dtype=torch.float64)           # t = exp(log 10) = 10
    bb = torch.tensor(bad, dtype=torch.float64, requires_grad=True)
    L = siglip_kaybi(cos_r, tt, bb)
    L.backward()
    etk = 2 * torch.eye(N, dtype=torch.float64) - 1
    lg = cos_r * tt + bb.detach()
    poz = -F.logsigmoid(etk * lg).diag().sum() / N
    neg = L.detach() - poz
    print(f"b = {bad:+5.1f}: kayıp {L.item():8.3f} = pozitif {poz.item():7.3f} + negatif {neg.item():8.3f};  dL/db = {bb.grad.item():+9.3f}")
# karşılaştırma: softmax kaybı ilk değeri ln N
print(f"softmax (CLIP) ilk kayıp ~ ln N = {np.log(N):.3f}  (olcek=1 iken logitler ~0)")

# ---------------------------------------------------------------------------
# 3. Önceden eğitilmiş modeller
# ---------------------------------------------------------------------------
print("\n=== 3. Önceden eğitilmiş modeller ===")
AD = {"CLIP": "openai/clip-vit-base-patch32", "SigLIP 2": "google/siglip2-base-patch16-224"}
model, tok, isl = {}, {}, {}
for k, ad in AD.items():
    model[k] = AutoModel.from_pretrained(ad).to(cihaz).eval()
    tok[k] = AutoTokenizer.from_pretrained(ad)
    isl[k] = AutoProcessor.from_pretrained(ad)
    npar = sum(p.numel() for p in model[k].parameters()) / 1e6
    gor = sum(p.numel() for p in model[k].vision_model.parameters()) / 1e6
    met = sum(p.numel() for p in model[k].text_model.parameters()) / 1e6
    gom = model[k].text_model.embeddings.token_embedding.weight
    print(f"{k:9s} {ad}: toplam {npar:.1f} M (görüntü kulesi {gor:.1f} M, metin kulesi {met:.1f} M; bunun {gom.numel() / 1e6:.1f} M'i sözcük gömme tablosu {tuple(gom.shape)})")
sc_clip = model["CLIP"].logit_scale.exp().item()
t_sg = model["SigLIP 2"].logit_scale.exp().item()
b_sg = model["SigLIP 2"].logit_bias.item()
print(f"CLIP: exp(t) = {sc_clip:.3f}  (tau = {1 / sc_clip:.4f}; makale: üst sınır 100)")
print(f"SigLIP 2: exp(t') = {t_sg:.3f}, b = {b_sg:.3f}")
ort = {k: tuple(isl[k].image_processor.image_mean) for k in AD}
std = {k: tuple(isl[k].image_processor.image_std) for k in AD}
boyut = {k: model[k].config.vision_config.image_size for k in AD}
print("görüntü boyutu:", boyut, "| ort:", {k: tuple(round(x, 4) for x in v) for k, v in ort.items()})
print("görüntü kulesi genişliği:", {k: model[k].config.vision_config.hidden_size for k in AD})


def _t(o):
    """Yeni transformers sürümlerinde get_*_features nesne döndürebilir."""
    return o if torch.is_tensor(o) else o.pooler_output


@torch.no_grad()
def metin_oz(k, metinler, bs=256, kip="dogru"):
    """kip (yalnız SigLIP 2): "dogru" = küçük harf + 64'e doldurma; "uzun" = en uzun metne doldurma; "buyuk" = harfleri olduğu gibi bırak."""
    cik = []
    for i in range(0, len(metinler), bs):
        parca = metinler[i:i + bs]
        if k == "SigLIP 2":      # SigLIP 2: küçük harf ve 64 belirteçe doldurma kullanılır (yanlış kip Bölüm 4'te ölçülür)
            if kip != "buyuk":
                parca = [m.lower() for m in parca]
            giris = tok[k](parca, padding=("longest" if kip == "uzun" else "max_length"), max_length=64, truncation=True, return_tensors="pt")
        else:
            giris = tok[k](parca, padding=True, truncation=True, return_tensors="pt")
        cik.append(_t(model[k].get_text_features(**giris.to(cihaz))).float())
    return F.normalize(torch.cat(cik), dim=-1)


@torch.no_grad()
def goruntu_oz(k, pix, bs=250):
    cik = []
    for i in range(0, len(pix), bs):
        cik.append(_t(model[k].get_image_features(pixel_values=pix[i:i + bs].to(cihaz))).float())
    return F.normalize(torch.cat(cik), dim=-1)


# ---- CIFAR-10 ----
SINIF = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def cifar_oku(dosyalar):
    xs, ys = [], []
    for d in dosyalar:
        with open(VERI / "cifar-10-batches-py" / d, "rb") as f:
            s = pickle.load(f, encoding="bytes")
        xs.append(s[b"data"].reshape(-1, 3, 32, 32))
        ys.append(np.array(s[b"labels"]))
    return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))


x_tr, y_tr = cifar_oku([f"data_batch_{i}" for i in range(1, 6)])
x_te, y_te = cifar_oku(["test_batch"])
y_te_np, y_tr_np = y_te.numpy(), y_tr.numpy()
MOD = {"CLIP": "bicubic", "SigLIP 2": "bilinear"}


def on_isle(k, x_u8, kayma=None):
    """uint8 (N,3,32,32) -> modelin girdisi. kayma: None, "gri", "dusuk" (16x16) ya da "ikisi"."""
    x = x_u8.to(cihaz).float() / 255
    if kayma in ("gri", "ikisi"):
        x = x.mean(1, keepdim=True).expand(-1, 3, -1, -1)
    if kayma in ("dusuk", "ikisi"):
        x = F.interpolate(F.avg_pool2d(x, 2), size=32, mode="bilinear", align_corners=False)
    x = F.interpolate(x, size=boyut[k], mode=MOD[k], align_corners=False).clamp(0, 1)
    m = torch.tensor(ort[k], device=cihaz).view(1, 3, 1, 1)
    s = torch.tensor(std[k], device=cihaz).view(1, 3, 1, 1)
    return (x - m) / s


def cifar_oz(k, x_u8, kayma=None, bs=250):
    cik = []
    for i in range(0, len(x_u8), bs):
        cik.append(goruntu_oz(k, on_isle(k, x_u8[i:i + bs], kayma)))
    return torch.cat(cik)


# GPU ön işlemenin HF işlemcisiyle denetimi
for k in AD:
    pil = [Image.fromarray(x_te[i].permute(1, 2, 0).numpy()) for i in range(8)]
    a = goruntu_oz(k, isl[k](images=pil, return_tensors="pt")["pixel_values"])
    b_ = cifar_oz(k, x_te[:8])
    print(f"{k}: GPU ön işleme ile HF işlemcisi gömme kosinüsü, en küçük = {(a * b_).sum(1).min().item():.4f}")

# kendi kaybımız ile HF kaybı: 8 farklı sınıf, istem "a photo of a {sinif}."
idx8 = [int(np.where(y_te_np == c)[0][0]) for c in range(8)]
met8 = [f"a photo of a {SINIF[c]}." for c in range(8)]
with torch.no_grad():
    for k in AD:
        zi = cifar_oz(k, x_te[idx8])
        zt = metin_oz(k, met8)
        cs = zi @ zt.T
        try:
            if k == "CLIP":
                benim = clip_kaybi(cs.double(), sc_clip).item()
                pix = on_isle(k, x_te[idx8])
                giris = tok[k](met8, padding=True, return_tensors="pt").to(cihaz)
                hf = model[k](input_ids=giris["input_ids"], attention_mask=giris["attention_mask"], pixel_values=pix, return_loss=True).loss.item()
            else:
                benim = siglip_kaybi(cs.double(), t_sg, b_sg).item()
                pix = on_isle(k, x_te[idx8])
                giris = tok[k]([m.lower() for m in met8], padding="max_length", max_length=64, return_tensors="pt").to(cihaz)
                hf = model[k](input_ids=giris["input_ids"], pixel_values=pix, return_loss=True).loss.item()
            print(f"{k}: kendi kaybımız {benim:.5f}, HF kaybı {hf:.5f}, fark {abs(benim - hf):.1e}")
        except Exception as ex:
            print(f"{k}: HF kaybı denetlenemedi ({type(ex).__name__}); kendi kaybımız {benim:.5f}")

# ---------------------------------------------------------------------------
# 4. Sıfır atışlı sınıflandırıcı: sınıf adlarından metin gömmesi tablosu
# ---------------------------------------------------------------------------
print("\n=== 4. Sıfır atışlı sınıflandırıcı (CIFAR-10 test, 10 000 görüntü) ===")
SABLON = ["a photo of a {}.", "a photo of the {}.", "a cropped photo of a {}.", "a close-up photo of a {}.",
          "a blurry photo of a {}.", "a low resolution photo of a {}.", "a photo of a big {}.", "a photo of a small {}."]


def sinif_tablosu(k, adlar, sablonlar, kip="dogru"):
    """W[c] = normalize(mean_s normalize(E_t(sablon_s.format(ad_c)))). Şekil: (C, d)."""
    cik = []
    for ad in adlar:
        e = metin_oz(k, [s.format(ad) for s in sablonlar], kip=kip)
        cik.append(F.normalize(e.mean(0), dim=-1))
    return torch.stack(cik)


t0 = time.time()
Z_te = {k: cifar_oz(k, x_te) for k in AD}
print(f"görüntü gömmeleri: {({k: tuple(v.shape) for k, v in Z_te.items()})}, süre {time.time() - t0:.1f} sn")
yt = torch.tensor(y_te_np, device=cihaz)


def dogru_vektor(Z, W, y):
    return ((Z @ W.T).argmax(1) == y).cpu().numpy().astype(float)


def boot_se(d, n=2000, seed=0):
    r = np.random.default_rng(seed)
    return np.std([d[r.integers(0, len(d), len(d))].mean() for _ in range(n)])


def boot_fark(a, b, n=2000, seed=0):
    r = np.random.default_rng(seed)
    fk = []
    for _ in range(n):
        i = r.integers(0, len(a), len(a))
        fk.append(a[i].mean() - b[i].mean())
    return np.percentile(fk, [2.5, 97.5])


sonuc4 = {}
W_bare, W_tek, W_ens = {}, {}, {}
for k in AD:
    W_bare[k] = sinif_tablosu(k, SINIF, ["{}"])
    W_tek[k] = sinif_tablosu(k, SINIF, ["a photo of a {}."])
    W_ens[k] = sinif_tablosu(k, SINIF, SABLON)
    tek = [dogru_vektor(Z_te[k], sinif_tablosu(k, SINIF, [s]), yt) for s in SABLON]
    d_bare, d_tek, d_ens = (dogru_vektor(Z_te[k], W, yt) for W in (W_bare[k], W_tek[k], W_ens[k]))
    sonuc4[k] = dict(bare=d_bare, tek=d_tek, ens=d_ens, sablonlar=[d.mean() for d in tek])
    print(f"\n{k}: metin tablosu W şekli {tuple(W_ens[k].shape)} (sınıf, gömme)")
    print(f"  yalnız sınıf adı        : {100 * d_bare.mean():.2f} % (± {100 * boot_se(d_bare):.2f})")
    print(f"  'a photo of a {{}}.'      : {100 * d_tek.mean():.2f} % (± {100 * boot_se(d_tek):.2f})")
    print(f"  8 şablon topluluğu      : {100 * d_ens.mean():.2f} % (± {100 * boot_se(d_ens):.2f})")
    print("  tek tek 8 şablon        : " + ", ".join(f"{100 * d.mean():.2f}" for d in tek))
    ort_s, std_s = np.mean([d.mean() for d in tek]), np.std([d.mean() for d in tek])
    print(f"  8 şablonun ortalaması {100 * ort_s:.2f} %, std {100 * std_s:.2f}, en iyi {100 * max(d.mean() for d in tek):.2f}, en kötü {100 * min(d.mean() for d in tek):.2f}")
    lo, hi = boot_fark(d_tek, d_bare)
    print(f"  şablon - yalnız ad farkı: {100 * (d_tek.mean() - d_bare.mean()):+.2f} puan, eşli bootstrap %95 [{100 * lo:+.2f}, {100 * hi:+.2f}]")
    lo, hi = boot_fark(d_ens, d_tek)
    print(f"  topluluk - tek şablon   : {100 * (d_ens.mean() - d_tek.mean()):+.2f} puan, eşli bootstrap %95 [{100 * lo:+.2f}, {100 * hi:+.2f}]")

# SigLIP 2 metin ön işleme hatası: doldurma ve harf büyüklüğü (SigLIP 2 belirteçleyicisi harfi küçültmez)
for kip, ad in (("dogru", "küçük harf + 64'e doldurma (doğru)"), ("uzun", "küçük harf + en uzun metne doldurma")):
    d = dogru_vektor(Z_te["SigLIP 2"], sinif_tablosu("SigLIP 2", SINIF, SABLON, kip=kip), yt)
    print(f"SigLIP 2 metin ön işleme: {ad:42s} {100 * d.mean():.2f} %")
d = dogru_vektor(Z_te["SigLIP 2"], sinif_tablosu("SigLIP 2", [a.upper() for a in SINIF], [s.upper() for s in SABLON], kip="buyuk"), yt)
print(f"SigLIP 2 metin ön işleme: {'bütün metin BÜYÜK HARF, 64 doldurma':42s} {100 * d.mean():.2f} %")

# sıfır atışlı sınıflandırıcı = L2 normlu, sapmasız, sıcaklıklı çok sınıflı lojistik regresyon
k = "CLIP"
lg = Z_te[k][:3] @ W_ens[k].T * sc_clip
pr = lg.softmax(1)
print(f"\nCLIP ilk 3 test görüntüsü: gerçek {[SINIF[i] for i in y_te_np[:3]]}, tahmin {[SINIF[i] for i in pr.argmax(1).tolist()]}")
print("  softmax olasılığı (en yüksek):", [round(x, 4) for x in pr.max(1).values.tolist()])
k = "SigLIP 2"
ps = torch.sigmoid(Z_te[k][:3] @ W_ens[k].T * t_sg + b_sg)
print(f"SigLIP 2 aynı 3 görüntü: tahmin {[SINIF[i] for i in ps.argmax(1).tolist()]}")
print("  sigmoid olasılıkları (10 sınıf, görüntü başına toplam 1 değil):")
for i in range(3):
    print("   ", [round(x, 3) for x in ps[i].tolist()], f"toplam {ps[i].sum().item():.3f}")

# ---------------------------------------------------------------------------
# 5. COCO nesne kırpıkları: sınıf adı eş anlamlılığı
# ---------------------------------------------------------------------------
print("\n=== 5. COCO val2017 nesne kırpıkları (kendi görüntülerimiz) ===")
dj = json.load(open(VERI / "coco" / "annotations" / "instances_val2017.json"))
var = {int(f.stem) for f in (VERI / "coco" / "val2017").glob("*.jpg")}
kat = {c["id"]: c["name"] for c in dj["categories"]}
imgs = {i["id"]: i for i in dj["images"]}
kirp_say = {}
adaylar = []
for a in sorted(dj["annotations"], key=lambda a: a["id"]):
    x0, y0, w, h = a["bbox"]
    if a["image_id"] in var and not a["iscrowd"] and w >= 48 and h >= 48:
        adaylar.append(a)
        kirp_say[kat[a["category_id"]]] = kirp_say.get(kat[a["category_id"]], 0) + 1
secili = sorted([c for c, n in kirp_say.items() if n >= 10])
rng = np.random.default_rng(0)
kirp, etiket = [], []
sayac = {}
for a in adaylar:
    ad = kat[a["category_id"]]
    if ad not in secili or sayac.get(ad, 0) >= 40:
        continue
    sayac[ad] = sayac.get(ad, 0) + 1
    im = Image.open(VERI / "coco" / "val2017" / imgs[a["image_id"]]["file_name"]).convert("RGB")
    x0, y0, w, h = a["bbox"]
    kirp.append(im.crop((int(x0), int(y0), int(x0 + w), int(y0 + h))))
    etiket.append(secili.index(ad))
etiket = np.array(etiket)
print(f"{len(kirp)} kırpık, {len(secili)} sınıf (her biri en az 10 kırpık, en çok 40): {secili}")
YENI_AD = {"tv": "television", "couch": "sofa", "cell phone": "mobile phone", "remote": "remote control",
           "mouse": "computer mouse", "orange": "orange fruit", "sports ball": "ball", "hair drier": "hair dryer",
           "dining table": "dining table", "potted plant": "potted plant"}
yeni_ad = [YENI_AD.get(c, c) for c in secili]
degisen = [(c, y) for c, y in zip(secili, yeni_ad) if c != y]
print("yeniden adlandırılanlar:", degisen)
ytc = torch.tensor(etiket, device=cihaz)
for k in AD:
    Zc = torch.cat([goruntu_oz(k, isl[k](images=kirp[i:i + 100], return_tensors="pt")["pixel_values"]) for i in range(0, len(kirp), 100)])
    d1 = dogru_vektor(Zc, sinif_tablosu(k, secili, ["{}"]), ytc)
    d2 = dogru_vektor(Zc, sinif_tablosu(k, secili, ["a photo of a {}."]), ytc)
    d3 = dogru_vektor(Zc, sinif_tablosu(k, secili, SABLON), ytc)
    d4 = dogru_vektor(Zc, sinif_tablosu(k, yeni_ad, SABLON), ytc)
    print(f"{k:9s} yalnız ad {100 * d1.mean():.2f} | tek şablon {100 * d2.mean():.2f} | topluluk {100 * d3.mean():.2f} | topluluk + yeni adlar {100 * d4.mean():.2f}"
          f"  (n = {len(d1)}, SE ≈ {100 * boot_se(d4):.2f})")
    if k == "CLIP":
        for c, y in degisen:
            ii = etiket == secili.index(c)
            print(f"   {c:12s} n={ii.sum():3d}  eski ad {100 * d3[ii].mean():5.1f} %  yeni ad {100 * d4[ii].mean():5.1f} %")

# ---------------------------------------------------------------------------
# 6. Doğrusal yoklama (aynı gömmeler) ve az örnekli karşılaştırma
# ---------------------------------------------------------------------------
print("\n=== 6. Doğrusal yoklama: CIFAR-10, aynı L2 normlu gömmeler ===")
rg = np.random.default_rng(0)
havuz, val = [], []
for c in range(10):
    ic = rg.permutation(np.where(y_tr_np == c)[0])
    havuz.append(ic[:500])
    val.append(ic[500:600])
havuz, val = np.concatenate(havuz), np.concatenate(val)       # 5000 eğitim havuzu, 1000 doğrulama
Z_havuz = {k: cifar_oz(k, x_tr[havuz]).cpu().numpy() for k in AD}
Z_val = {k: cifar_oz(k, x_tr[val]).cpu().numpy() for k in AD}
y_havuz, y_val = y_tr_np[havuz], y_tr_np[val]
Zte_np = {k: Z_te[k].cpu().numpy() for k in AD}
CGRID = [1, 10, 100, 1000]


def yokla(k, Zx, yx, Zte_k=None):
    """C'yi doğrulama kümesinde seçer; (test doğruluğu, C, model) döndürür."""
    en = (-1, None, None)
    for C in CGRID:
        m = LogisticRegression(C=C, max_iter=1000).fit(Zx, yx)
        a = m.score(Z_val[k], y_val)
        if a > en[0] + 1e-9:
            en = (a, C, m)
    return en[2].score(Zte_np[k] if Zte_k is None else Zte_k, y_te_np), en[1], en[2]


KS = [1, 2, 4, 8, 16, 64, 500]
yoklama = {k: {} for k in AD}
t0 = time.time()
print(f"{'k/sınıf':>8s} | " + " | ".join(f"{k:^24s}" for k in AD))
for kk in KS:
    sat = []
    for k in AD:
        accs, Cs = [], []
        for d in range(3 if kk <= 16 else 1):
            r = np.random.default_rng(100 + d)
            sec = np.concatenate([r.permutation(np.where(y_havuz == c)[0])[:kk] for c in range(10)])
            a, C, _ = yokla(k, Z_havuz[k][sec], y_havuz[sec])
            accs.append(a)
            Cs.append(C)
        yoklama[k][kk] = (np.mean(accs), np.std(accs))
        sat.append(f"{100 * np.mean(accs):6.2f} (± {100 * np.std(accs):4.2f}) C={Cs[0]:<5d}")
    print(f"{kk:8d} | " + " | ".join(f"{s:^24s}" for s in sat))
sifir = {k: sonuc4[k]["ens"].mean() for k in AD}
print("sıfır atışlı (8 şablon topluluğu): " + ", ".join(f"{k} {100 * v:.2f} %" for k, v in sifir.items()))
for k in AD:
    kes = next((kk for kk in KS if yoklama[k][kk][0] > sifir[k]), None)
    print(f"{k}: doğrusal yoklama sıfır atışlıyı ilk geçtiği sınıf başına örnek sayısı = {kes}")
print(f"(yoklama süresi {time.time() - t0:.0f} sn)")

# ---------------------------------------------------------------------------
# 7. Dağılım kayması: gri tonlama, 16x16 çözünürlük, ikisi birlikte
# ---------------------------------------------------------------------------
print("\n=== 7. Dağılım kayması (sentetik; makaledeki doğal kayma değil). Yoklama eğitimi: 5000 temiz görüntü ===")
kayma_tablo = {}
for k in AD:
    _, C, mdl = yokla(k, Z_havuz[k], y_havuz)
    sz_t = dogru_vektor(Z_te[k], W_ens[k], yt).mean()
    dy_t = mdl.score(Zte_np[k], y_te_np)
    print(f"{k} (yoklama C={C}): temiz sıfır atışlı {100 * sz_t:.2f} %, temiz doğrusal yoklama {100 * dy_t:.2f} %")
    for kay, ad in (("gri", "gri tonlama"), ("dusuk", "16x16 çözünürlük"), ("ikisi", "gri + 16x16")):
        Zk = cifar_oz(k, x_te, kayma=kay)
        sz_k = dogru_vektor(Zk, W_ens[k], yt).mean()
        dy_k = mdl.score(Zk.cpu().numpy(), y_te_np)
        kayma_tablo[(k, kay)] = (sz_t, sz_k, dy_t, dy_k)
        print(f"   {ad:17s} sıfır atışlı {100 * sz_k:.2f} % (düşüş {100 * (sz_t - sz_k):.2f} puan) | "
              f"doğrusal yoklama {100 * dy_k:.2f} % (düşüş {100 * (dy_t - dy_k):.2f} puan)")

# ---------------------------------------------------------------------------
# 8. Açık küme: bilinmeyen sınıf
# ---------------------------------------------------------------------------
print("\n=== 8. Açık küme: etiket kümesi 7 sınıf (airplane..frog); bilinmeyen: horse, ship, truck ===")
bilinen = np.where(y_te_np < 7)[0]
bilinmeyen = np.where(y_te_np >= 7)[0]
skor = {}
for k in AD:
    W7 = sinif_tablosu(k, SINIF[:7], SABLON)
    cs = Z_te[k] @ W7.T
    if k == "CLIP":
        olas = (cs * sc_clip).softmax(1).max(1).values
        isim = "en büyük softmax olasılığı"
    else:
        olas = torch.sigmoid(cs * t_sg + b_sg).max(1).values
        isim = "en büyük sigmoid olasılığı"
    kos = cs.max(1).values
    olas, kos = olas.cpu().numpy(), kos.cpu().numpy()
    etk = np.r_[np.ones(len(bilinen)), np.zeros(len(bilinmeyen))]
    ix = np.r_[bilinen, bilinmeyen]
    skor[k] = (olas, kos)
    acc7 = (cs[torch.tensor(bilinen, device=cihaz)].argmax(1).cpu().numpy() == y_te_np[bilinen]).mean()
    print(f"{k:9s} bilinen 7 sınıf doğruluğu {100 * acc7:.2f} %; {isim}: bilinen ort {olas[bilinen].mean():.3f}, bilinmeyen ort {olas[bilinmeyen].mean():.3f}; "
          f"AUROC {roc_auc_score(etk, olas[ix]):.4f} (olasılık), {roc_auc_score(etk, kos[ix]):.4f} (en büyük kosinüs)")

# ---------------------------------------------------------------------------
# Şekiller
# ---------------------------------------------------------------------------
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
REN = {"CLIP": "#1f77b4", "SigLIP 2": "#d95f02"}

fig, ax = plt.subplots(figsize=(7, 4))
for k in AD:
    m = [100 * yoklama[k][kk][0] for kk in KS]
    s = [100 * yoklama[k][kk][1] for kk in KS]
    ax.errorbar(KS, m, yerr=s, marker="o", color=REN[k], label=f"{k} doğrusal yoklama", capsize=3)
    ax.axhline(100 * sifir[k], color=REN[k], ls="--", label=f"{k} sıfır atışlı ({100 * sifir[k]:.1f} %)")
ax.set_xscale("log")
ax.set_xlabel("sınıf başına eğitim örneği k")
ax.set_ylabel("CIFAR-10 test doğruluğu (%)")
ax.set_title("Sıfır atışlı ve az örnekli doğrusal yoklama")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(CIKTI / "0022_az_atis_dogrusal.png", dpi=130)
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
for ax, k in zip(axs, AD):
    v = [100 * x for x in sonuc4[k]["sablonlar"]]
    ax.bar(range(8), v, color=REN[k], alpha=0.8)
    ax.axhline(100 * sonuc4[k]["bare"].mean(), color="gray", ls=":", label="yalnız sınıf adı")
    ax.axhline(100 * sonuc4[k]["ens"].mean(), color="black", ls="--", label="8 şablon topluluğu")
    ax.set_xticks(range(8))
    ax.set_xticklabels([f"Ş{i + 1}" for i in range(8)])
    ax.set_ylim(min(min(v), 100 * sonuc4[k]["bare"].mean()) - 3, max(max(v), 100 * sonuc4[k]["ens"].mean()) + 2)
    ax.set_title(f"{k}: tek şablonlar")
    ax.set_ylabel("CIFAR-10 test doğruluğu (%)")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0022_istem_sablonlari.png", dpi=130)
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, k in zip(axs, AD):
    olas, _ = skor[k]
    bins = np.linspace(0, 1, 26)
    ax.hist(olas[bilinen], bins=bins, alpha=0.6, color="#2ca02c", label="bilinen sınıflar", density=True)
    ax.hist(olas[bilinmeyen], bins=bins, alpha=0.6, color="#d62728", label="bilinmeyen sınıflar", density=True)
    ax.set_title(f"{k}: " + ("en büyük softmax olasılığı" if k == "CLIP" else "en büyük sigmoid olasılığı"))
    ax.set_xlabel("skor")
    ax.set_ylabel("yoğunluk")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0022_acik_kume.png", dpi=130)
plt.close(fig)
print("\nPNG:", "0022_az_atis_dogrusal.png, 0022_istem_sablonlari.png, 0022_acik_kume.png")
print(f"toplam süre {time.time() - t_bas:.0f} sn, tepe GPU belleği {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
