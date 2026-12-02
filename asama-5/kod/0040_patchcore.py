"""Ders 0040 — Anomali tespiti: PatchCore (sıfırdan) ve anomalib ile karşılaştırma.

Bölümler (çıktıdaki == başlıkları):
  0. Elle örnekler: yerel komşuluk ortalaması (Denk. 1-3), açgözlü çekirdek küme (Denk. 5), skor + yeniden ağırlık (Denk. 6-7)
  1. Veri: MVTec AD bottle (209 eğitim, 83 test), 256 yeniden boyut + 224 merkez kırpma
  2. Öznitelik: WideResNet-50 (timm, dondurulmuş), blok 2-3-4; yama özniteliği; hafıza bankası
  3. Çekirdek küme: Denk. 5 hedefi (kapsama yarıçapı), rastgele izdüşüm (JL), rastgele alt örnekleme ile karşılaştırma
  4. Skor, harita, metrikler: görüntü AUROC, piksel AUROC, PRO, F1-optimal eşik; yeniden ağırlık açık/kapalı
  5. Ablasyonlar: katman, komşuluk p, çekirdek oranı x 3 tohum (çekirdek küme / rastgele)
  6. Eşik seçimi: dışarıda bırakılan normallerle; ışık ve kayma duyarlılığı
  7. PaDiM (sıfırdan) ile karşılaştırma
  8. anomalib PatchCore ile karşılaştırma
  9. Şekiller

Çalıştırma (GPU kilidi ve bellek kapısıyla):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 \
      asama-5/kod/0040_patchcore.py > asama-5/kod/cikti/0040_cikti.txt

Veri: asama-5/veri/mvtec_0040/bottle (resmî düzen: train/good, test/<tür>, ground_truth/<tür>/NNN_mask.png).
Tohum sabit. Ağırlık: timm wide_resnet50_2.tv_in1k (ImageNet).
"""
import math
import os
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from sklearn.metrics import precision_recall_curve, roc_auc_score

sys.stdout.reconfigure(line_buffering=True)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "mvtec_0040" / "bottle"
cihaz = "cuda"
T0 = time.time()
torch.backends.cuda.matmul.allow_tf32 = False


def tohum(s):
    np.random.seed(s)
    torch.manual_seed(s)


def baslik(s):
    print(f"\n=== {s} ===", flush=True)


def zaman():
    torch.cuda.synchronize()
    return time.time()


# ============================================================================ ÇEKİRDEK FONKSİYONLAR
def yerel_ortalama(f, p):
    """Denk. 1-3: f (N,C,h,w) -> her konumda p x p komşuluğun ortalaması (adım 1, aynı çözünürlük).
    Kenarlarda sıfır dolgu ve bölen p*p (torch varsayılanı)."""
    if p == 1:
        return f
    return F.avg_pool2d(f, kernel_size=p, stride=1, padding=p // 2)


def yama_ozniteligi(feats, katmanlar, p=3, d=1024, bs=16):
    """feats: {ad: (N,C,h,w)}. Her katman: komşuluk ortalaması; sonra ilk (en yüksek çözünürlüklü) katmanın
    boyutuna çift doğrusal büyütme; kanalda birleştirme; d verilmişse kanal ekseninde uyarlamalı ortalama ile d'ye indirme.
    Görüntü gruplarıyla işler (bellek). Dönüş: (N,h,w,D)."""
    h, w = feats[katmanlar[0]].shape[-2:]
    N = feats[katmanlar[0]].shape[0]
    out = None
    for s in range(0, N, bs):
        parca = []
        for k in katmanlar:
            g = yerel_ortalama(feats[k][s:s + bs], p)
            if g.shape[-2:] != (h, w):
                g = F.interpolate(g, size=(h, w), mode="bilinear", align_corners=False)
            parca.append(g)
        z = torch.cat(parca, 1).permute(0, 2, 3, 1)       # (b,h,w,sum C)
        if d is not None and z.shape[-1] != d:
            z = F.adaptive_avg_pool1d(z.reshape(-1, 1, z.shape[-1]), d).reshape(-1, h, w, d)
        if out is None:
            out = torch.empty(N, h, w, z.shape[-1], device=z.device)
        out[s:s + bs] = z
    return out


def kare_uzakliklari(Z, z):
    """Z (n,d), z (d,) -> n karesel uzaklık."""
    return ((Z - z) ** 2).sum(1)


def acgozlu_cekirdek(M, l, proj=128, seed=0):
    """Algoritma 1: açgözlü minimaks çekirdek küme (Denk. 5'in açgözlü yaklaşıklığı), rastgele izdüşümlü.
    M (n,D) GPU. proj=None: izdüşümsüz. Dönüş: seçilen indeksler (l,)"""
    g = torch.Generator().manual_seed(seed)
    if proj is not None and proj < M.shape[1]:
        P = (torch.randn(M.shape[1], proj, generator=g) / math.sqrt(proj)).to(M.device)
        Z = M @ P
    else:
        Z = M
    n = len(Z)
    ilk = int(torch.randint(n, (1,), generator=g))
    sec = torch.empty(l, dtype=torch.long, device=M.device)
    sec[0] = ilk
    z2 = (Z ** 2).sum(1)
    mind = (z2 - 2 * Z @ Z[ilk] + z2[ilk]).clamp_min_(0)
    for i in range(1, l):
        j = torch.argmax(mind)
        sec[i] = j
        mind = torch.minimum(mind, (z2 - 2 * Z @ Z[j] + z2[j]).clamp_min_(0))
    return sec


def kapsama_yaricapi(M, S, chunk=8192):
    """Denk. 5 hedefi: max_{m in M} min_{n in S} ||m-n||_2 (tam uzayda)."""
    r = 0.0
    for s in range(0, len(M), chunk):
        r = max(r, float(torch.cdist(M[s:s + chunk], S).min(1).values.max()))
    return r


def en_yakin_komsu(Q, M, chunk=1024):
    """Q (n,D), M (m,D) -> en yakın uzaklık (n,), indeks (n,)"""
    ds, ix = [], []
    for s in range(0, len(Q), chunk):
        d = torch.cdist(Q[s:s + chunk], M)
        v, i = d.min(1)
        ds.append(v); ix.append(i)
    return torch.cat(ds), torch.cat(ix)


def goruntu_skoru(Q, s_yama, ix, M, b=9, yeniden=True):
    """Q (N,hw,D) test yamaları, s_yama (N,hw) en yakın komşu uzaklığı, ix (N,hw) en yakın bankadaki indeks.
    Denk. 6: s* = max yama uzaklığı. Denk. 7: ağırlık w = 1 - exp(s*) / sum_{m in Nb(m*)} exp(||m_test* - m||)."""
    N = Q.shape[0]
    smax, jmax = s_yama.max(1)
    if not yeniden:
        return smax
    out = torch.empty(N, device=Q.device)
    for n in range(N):
        mt = Q[n, jmax[n]]
        mstar = M[ix[n, jmax[n]]]
        nb = torch.cdist(mstar[None], M)[0].topk(b, largest=False).indices        # m*'ın kendisi dahil b en yakın
        dj = torch.cdist(mt[None], M[nb])[0].double()
        w = 1.0 - 1.0 / torch.exp(dj - smax[n].double()).sum()                    # exp(s*)/sum exp(d_j), kararlı biçim
        out[n] = (w * smax[n].double()).float()
    return out


def harita_olustur(s_yama, h, w, boy, sigma=4.0):
    """(N,hw) -> (N,boy,boy): çift doğrusal büyütme + Gauss yumuşatma (sigma=4)."""
    m = s_yama.reshape(-1, 1, h, w)
    m = F.interpolate(m, size=(boy, boy), mode="bilinear", align_corners=False)
    ks = int(8 * sigma + 1) | 1
    ax = torch.arange(ks, device=m.device, dtype=torch.float32) - ks // 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    m = F.pad(m, (ks // 2,) * 4, mode="reflect")
    m = F.conv2d(m, g.view(1, 1, 1, ks))
    m = F.conv2d(m, g.view(1, 1, ks, 1))
    return m[:, 0]


# ---------------------------------------------------------------------------- metrikler
def auroc_gpu(skor, poz):
    """Sıralama toplamı (Mann-Whitney) ile AUROC; bağsız varsayım (kayan nokta skorlarında)."""
    skor = skor.reshape(-1).double(); poz = poz.reshape(-1)
    sira = torch.empty(len(skor), dtype=torch.float64, device=skor.device)
    o = torch.argsort(skor)
    sira[o] = torch.arange(1, len(skor) + 1, dtype=torch.float64, device=skor.device)
    P = int(poz.sum()); Nn = len(skor) - P
    return float((sira[poz].sum() - P * (P + 1) / 2) / (P * Nn))


def pro_skoru(harita, maske, fpr_max=0.3, n=1000):
    """PRO (Bergmann ve ark.): bölge başına örtüşme oranının, YP oranı 0..fpr_max aralığında eğri altı alanı (fpr_max'a bölünmüş).
    Bağlantılı bileşenler: 8 komşuluk. Eşikler: normal piksel skorlarının kuantilleri (YP oranı tam ızgarada)."""
    H = harita.cpu().numpy(); Mk = maske.cpu().numpy()
    neg = np.sort(H[~Mk]); M = len(neg)
    fprs = np.linspace(0, fpr_max, n + 1)
    t = neg[np.clip(np.ceil((1 - fprs) * M).astype(int) - 1, 0, M - 1)]
    oran = []
    for i in range(len(H)):
        if not Mk[i].any():
            continue
        lab, k = ndimage.label(Mk[i], structure=np.ones((3, 3)))
        for r in range(1, k + 1):
            v = np.sort(H[i][lab == r])
            oran.append(1 - np.searchsorted(v, t, side="right") / len(v))
    pro = np.mean(oran, 0)
    return float(np.trapezoid(pro, fprs) / fpr_max), len(oran)


def f1_en_iyi(skor, y):
    """Görüntü düzeyi: F1 en büyük eşik; o eşikteki yanlış sınıflama sayısı (YP+YN). y: 1 = anomali."""
    p, r, t = precision_recall_curve(y, skor)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    i = int(np.argmax(f1))
    tahmin = skor >= t[i]
    return float(f1[i]), float(t[i]), int((tahmin != y.astype(bool)).sum())


# ---------------------------------------------------------------------------- veri
def liste(boy_dizin):
    return sorted(p for p in boy_dizin.glob("*.png"))


def goruntu_oku(yol, boy):
    return np.asarray(Image.open(yol).convert("RGB").resize((boy, boy), Image.BILINEAR))


def maske_oku(yol, boy):
    return np.asarray(Image.open(yol).convert("L").resize((boy, boy), Image.NEAREST)) > 0


def kirp(a, k):
    """Merkez kırpma: a (...,H,W)"""
    H = a.shape[-2]
    o = (H - k) // 2
    return a[..., o:o + k, o:o + k]


ORT = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def veri_yukle(boy=256, kirpma=224):
    egit = [goruntu_oku(p, boy) for p in liste(VERI / "train" / "good")]
    test, y, maske, tur, ad = [], [], [], [], []
    for t in ("broken_large", "broken_small", "contamination", "good"):
        for p in liste(VERI / "test" / t):
            test.append(goruntu_oku(p, boy))
            y.append(0 if t == "good" else 1)
            tur.append(t); ad.append(f"{t}/{p.name}")
            maske.append(np.zeros((boy, boy), bool) if t == "good" else maske_oku(VERI / "ground_truth" / t / (p.stem + "_mask.png"), boy))
    def tens(a):
        x = torch.from_numpy(np.stack(a)).permute(0, 3, 1, 2).float() / 255
        return x
    Xe, Xt = tens(egit), tens(test)
    Mk = torch.from_numpy(np.stack(maske))
    if kirpma:
        Xe, Xt, Mk = kirp(Xe, kirpma), kirp(Xt, kirpma), kirp(Mk, kirpma)
    return Xe, Xt, np.array(y), Mk, np.array(tur), ad


def normalle(X):
    return (X - ORT) / STD


# ---------------------------------------------------------------------------- omurga
import timm
omurga = timm.create_model("wide_resnet50_2.tv_in1k", pretrained=True, features_only=True, out_indices=(2, 3, 4)).to(cihaz).eval()
for q in omurga.parameters():
    q.requires_grad_(False)
KATMAN = {"l2": 0, "l3": 1, "l4": 2}


@torch.no_grad()
def oznitelik_cikar(X, bs=16):
    """X (N,3,H,W) [0,1] -> {'l2','l3','l4'}: (N,C,h,w) GPU"""
    out = {k: [] for k in KATMAN}
    for s in range(0, len(X), bs):
        fs = omurga(normalle(X[s:s + bs]).to(cihaz))
        for k, i in KATMAN.items():
            out[k].append(fs[i])
    return {k: torch.cat(v) for k, v in out.items()}


# ============================================================================ 0. ELLE ÖRNEKLER
baslik("0. Elle örnekler (oyuncak sayılar)")
print("--- 0a. Yerel komşuluk ortalaması (Denk. 1-3), p=3, tek kanal, 5x5 öznitelik haritası")
fm = torch.tensor([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [3, 4, 5, 9, 7], [4, 5, 6, 7, 8], [5, 6, 7, 8, 9]], dtype=torch.float32)[None, None]
blok = fm[0, 0, 1:4, 1:4]
print("merkez (2,2) komşuluğu (satır 1-3, sütun 1-3):", blok.int().tolist(), "toplam", int(blok.sum()), "ortalama 48/9 =", round(float(blok.mean()), 4))
ort = yerel_ortalama(fm, 3)[0, 0]
print("avg_pool2d (p=3) merkez:", round(float(ort[2, 2]), 4))
print("köşe (0,0): komşuluk [[1,2],[2,3]] toplam 8; bölen 9 (sıfır dolgu) ->", round(float(ort[0, 0]), 4), "; bölen 4 olsaydı ->", 8 / 4)
print("--- 0b. Açgözlü çekirdek küme, 2B, 6 nokta, l=3 (Denk. 5 hedefi: kapsama yarıçapı)")
Pn = torch.tensor([[0, 0], [1, 0], [0, 1], [4, 0], [4, 1], [9, 5]], dtype=torch.float32)
ad_ = "ABCDEF"
sec = [0]
mind = torch.cdist(Pn, Pn[[0]])[:, 0]
print("başlangıç A=(0,0); min uzaklıklar:", [f"{ad_[i]}:{float(mind[i]):.4f}" for i in range(6)])
for adim in range(2):
    j = int(mind.argmax()); sec.append(j)
    mind = torch.minimum(mind, torch.cdist(Pn, Pn[[j]])[:, 0])
    print(f"adım {adim + 1}: en uzak -> {ad_[j]}; güncel min uzaklıklar:", [f"{ad_[i]}:{float(mind[i]):.4f}" for i in range(6)], f"| yarıçap {float(mind.max()):.4f}")
print("açgözlü seçim:", [ad_[i] for i in sec], f"yarıçap {float(mind.max()):.4f}")
import itertools
en_iyi = min(itertools.combinations(range(6), 3), key=lambda c: float(torch.cdist(Pn, Pn[list(c)]).min(1).values.max()))
r_opt = float(torch.cdist(Pn, Pn[list(en_iyi)]).min(1).values.max())
print("--- l=2 için (açgözlü: A, F)")
mind2 = torch.minimum(torch.cdist(Pn, Pn[[0]])[:, 0], torch.cdist(Pn, Pn[[5]])[:, 0])
en_iyi2 = min(itertools.combinations(range(6), 2), key=lambda c: float(torch.cdist(Pn, Pn[list(c)]).min(1).values.max()))
r_opt2 = float(torch.cdist(Pn, Pn[list(en_iyi2)]).min(1).values.max())
print(f"  açgözlü {{A, F}} yarıçap {float(mind2.max()):.4f}; kaba kuvvet en iyi {[ad_[i] for i in en_iyi2]} yarıçap {r_opt2:.4f}; oran {float(mind2.max()) / r_opt2:.4f} (sınır: 2)")
print("l=3: kaba kuvvet en iyi 3'lü:", [ad_[i] for i in en_iyi], f"yarıçap {r_opt:.4f}; açgözlü/en iyi = {float(mind.max()) / r_opt:.4f} (sınır: 2)")
print("--- 0c. Skor ve yeniden ağırlık (Denk. 6-7), b=3: banka 6 nokta (üstteki), test yamaları 3 nokta")
Tt = torch.tensor([[0.5, 0.5], [4.0, 3.0], [8.0, 5.0]])
d = torch.cdist(Tt, Pn)
print("test-banka uzaklık matrisi (satır: test yaması; sütun A..F):")
for i in range(3):
    print("  ", [round(float(x), 4) for x in d[i]])
s_y, ix_y = d.min(1)
print("yama skorları s (en yakın komşu uzaklığı):", [round(float(x), 4) for x in s_y], "; en yakın:", [ad_[int(i)] for i in ix_y])
jm = int(s_y.argmax()); sstar = float(s_y[jm]); mstar = int(ix_y[jm])
print(f"s* = max = {sstar:.4f} (test yaması {jm + 1}); m* = {ad_[mstar]}")
nb = torch.cdist(Pn[[mstar]], Pn)[0].topk(3, largest=False).indices
print("m*'a en yakın 3 (kendisi dahil):", [ad_[int(i)] for i in nb])
dj = torch.cdist(Tt[[jm]], Pn[nb])[0]
print("test yaması - komşu uzaklıkları:", [round(float(x), 4) for x in dj], "exp:", [round(float(math.exp(x)), 4) for x in dj])
payda = float(torch.exp(dj).sum())
w = 1 - math.exp(sstar) / payda
print(f"w = 1 - exp(s*)/toplam = 1 - {math.exp(sstar):.4f}/{payda:.4f} = {w:.4f}; s = w s* = {w * sstar:.4f}")

# ============================================================================ 1. VERİ
baslik("1. Veri: MVTec AD bottle")
Xe, Xt, y, MK, tur, adlar = veri_yukle(256, 224)
print(f"eğitim (yalnız normal): {len(Xe)}; test: {len(Xt)} = " + ", ".join(f"{t} {int((tur == t).sum())}" for t in ("good", "broken_large", "broken_small", "contamination")))
print(f"görüntü {tuple(Xe.shape[1:])}; anomali pikseli oranı (test, tüm pikseller): {float(MK.float().mean()):.5f}; anomalili görüntülerde: {float(MK[y == 1].float().mean()):.5f}")
print("anomali bileşeni sayısı (8 komşuluk):", sum(ndimage.label(MK[i].numpy(), structure=np.ones((3, 3)))[1] for i in range(len(MK)) if y[i] == 1))

# ============================================================================ 2. ÖZNİTELİK
baslik("2. Öznitelik: WideResNet-50 (timm wide_resnet50_2.tv_in1k), blok 2-3-4")
tohum(0)
t = zaman()
FE = oznitelik_cikar(Xe); FT = oznitelik_cikar(Xt)
t_omurga = (zaman() - t) / (len(Xe) + len(Xt)) * 1000
for k in FE:
    print(f"  {k}: eğitim {tuple(FE[k].shape)}  -> yama ızgarası {FE[k].shape[-2]}x{FE[k].shape[-1]}, kanal {FE[k].shape[1]}")
Xb = Xt[:1]
oznitelik_cikar(Xb); t = zaman()
for _ in range(20):
    oznitelik_cikar(Xb)
t_omurga1 = (zaman() - t) / 20 * 1000
print(f"omurga ileri geçiş: {t_omurga:.1f} ms/görüntü (toplu 16), {t_omurga1:.1f} ms/görüntü (tek tek)")


def banka_kur(FE_, kat, p=3, d=1024):
    z = yama_ozniteligi(FE_, kat, p, d)
    return z


H0, W0 = FE["l2"].shape[-2:]
Zb = banka_kur(FE, ["l2", "l3"], 3, 1024)     # (209,28,28,1024)
Zq = banka_kur(FT, ["l2", "l3"], 3, 1024)     # (83,28,28,1024)
M_tam = Zb.reshape(-1, Zb.shape[-1])
Q = Zq.reshape(len(Zq), -1, Zq.shape[-1])
print(f"yama özniteliği: {tuple(Zb.shape)}  -> tam banka M: {tuple(M_tam.shape)} = {M_tam.numel() * 4 / 2**20:.0f} MiB (float32)")
print(f"  (209 görüntü x {H0 * W0} yama = {209 * H0 * W0}; boyut: l2 512 + l3 1024 = 1536 -> d=1024)")

pozitif_piksel = MK.to(cihaz)
Y = torch.from_numpy(y).to(cihaz).bool()


def degerlendir(M, Q_, h, w, boy=224, yeniden=True, b=9, maske=pozitif_piksel, pro=False):
    """M banka; Q_ (83,hw,D). Dönüş sözlüğü."""
    t0 = zaman()
    s_y, ix = en_yakin_komsu(Q_.reshape(-1, Q_.shape[-1]), M)
    s_y = s_y.reshape(Q_.shape[0], -1); ix = ix.reshape(Q_.shape[0], -1)
    sg = goruntu_skoru(Q_, s_y, ix, M, b=b, yeniden=yeniden)
    sure = (zaman() - t0) / Q_.shape[0] * 1000
    hr = harita_olustur(s_y, h, w, boy)
    r = dict(img=roc_auc_score(y, sg.cpu().numpy()), pix=auroc_gpu(hr, maske), sure=sure, skor=sg.cpu().numpy(), harita=hr, s_yama=s_y)
    if pro:
        r["pro"], r["nbolge"] = pro_skoru(hr, maske)
    return r


# ============================================================================ 3. ÇEKİRDEK KÜME
baslik("3. Çekirdek küme: Denk. 5 hedefi, rastgele izdüşüm, rastgele alt örnekleme")
n = len(M_tam)
l1 = int(round(n * 0.01))
print(f"n = {n}; %1 -> l = {l1}")
sonuc3 = {}
for ad_, proj in (("izdüşümsüz (d*=1024)", None), ("d*=128", 128), ("d*=16", 16)):
    tohum(0); t = zaman()
    S = acgozlu_cekirdek(M_tam, l1, proj, seed=0)
    sure = zaman() - t
    r = kapsama_yaricapi(M_tam, M_tam[S])
    sonuc3[ad_] = (sure, r)
    print(f"  açgözlü, {ad_:22s}: seçim {sure:6.2f} s, kapsama yarıçapı (tam uzayda) {r:.4f}")
g = torch.Generator().manual_seed(0)
rr = [kapsama_yaricapi(M_tam, M_tam[torch.randperm(n, generator=g)[:l1].to(cihaz)]) for _ in range(3)]
print(f"  rastgele, aynı l          : kapsama yarıçapı {np.mean(rr):.4f} (3 deneme: " + ", ".join(f"{x:.4f}" for x in rr) + ")")
kok_yar = kapsama_yaricapi(M_tam, M_tam[:1])
print(f"  (kıyas: tek nokta (ilk yama) ile kapsama yarıçapı {kok_yar:.4f})")
# ortalama en yakın uzaklık: banka noktasının çekirdek kümeye ortalama uzaklığı
S128 = acgozlu_cekirdek(M_tam, l1, 128, seed=0)
dm = torch.cat([torch.cdist(M_tam[s:s + 8192], M_tam[S128]).min(1).values for s in range(0, n, 8192)])
Sr = torch.randperm(n, generator=torch.Generator().manual_seed(0))[:l1].to(cihaz)
dr = torch.cat([torch.cdist(M_tam[s:s + 8192], M_tam[Sr]).min(1).values for s in range(0, n, 8192)])
print(f"  banka noktasının çekirdeğe uzaklığı: açgözlü(d*=128) ort {float(dm.mean()):.4f}, maks {float(dm.max()):.4f}; rastgele ort {float(dr.mean()):.4f}, maks {float(dr.max()):.4f}")

# ============================================================================ 4. ANA YAPILANDIRMA
baslik("4. Ana yapılandırma: blok 2+3, p=3, d=1024, çekirdek %10 (d*=128), b=9")
tohum(0)
t = zaman(); S10 = acgozlu_cekirdek(M_tam, int(round(n * 0.10)), 128, seed=0); t_sec10 = zaman() - t
M10 = M_tam[S10]
ana = degerlendir(M10, Q, H0, W0, pro=True)
print(f"banka {len(M10)} yama ({M10.numel() * 4 / 2**20:.0f} MiB), seçim süresi {t_sec10:.2f} s")
print(f"görüntü AUROC {ana['img']:.4f} | piksel AUROC {ana['pix']:.4f} | PRO(YP<=0,3) {ana['pro']:.4f} ({ana['nbolge']} bölge) | skorlama {ana['sure']:.2f} ms/görüntü (omurga hariç)")
f1, esik, yanlis = f1_en_iyi(ana["skor"], y)
print(f"F1-optimal eşik (test üzerinde, iyimser): eşik {esik:.4f}, F1 {f1:.4f}, yanlış sınıflama {yanlis}/{len(y)}")
sg = ana["skor"]
print("tür başına görüntü skoru ort ± std:")
for tt in ("good", "broken_large", "broken_small", "contamination"):
    print(f"   {tt:14s} {sg[tur == tt].mean():.4f} ± {sg[tur == tt].std():.4f}  (en küçük {sg[tur == tt].min():.4f}, en büyük {sg[tur == tt].max():.4f})")
# sklearn ile doğrulama (piksel AUROC)
t = time.time()
pix_sk = roc_auc_score(MK.numpy().reshape(-1), ana["harita"].cpu().numpy().reshape(-1))
print(f"doğrulama: piksel AUROC sklearn {pix_sk:.6f} vs GPU sıralama {ana['pix']:.6f} (fark {abs(pix_sk - ana['pix']):.2e}); {time.time() - t:.1f} s")
# yeniden ağırlık açık/kapalı
kapali = degerlendir(M10, Q, H0, W0, yeniden=False)
print(f"yeniden ağırlık KAPALI: görüntü AUROC {kapali['img']:.4f}; yanlış sınıflama {f1_en_iyi(kapali['skor'], y)[2]}; açık: {ana['img']:.4f}; {yanlis}")
# Denk. 7'nin ağırlık aralığı (en büyük yamalar)
w_ort = (ana["skor"] / kapali["skor"])
print(f"ağırlık w = s/s*: en küçük {w_ort.min():.4f}, ortalama {w_ort.mean():.4f}, en büyük {w_ort.max():.4f}; [1-1/b, 1) = [{1 - 1 / 9:.4f}, 1)")

# ============================================================================ 5. ABLASYONLAR
baslik("5. Ablasyonlar (çekirdek %10, d*=128, tohum 0; AUROC görüntü / piksel)")
print("--- 5a. Katman seçimi (p=3)")
sonuc5a = {}
for ad_, kat in (("blok 2", ["l2"]), ("blok 3", ["l3"]), ("blok 4 (son)", ["l4"]), ("blok 2+3", ["l2", "l3"]), ("blok 3+4", ["l3", "l4"])):
    z1 = banka_kur(FE, kat, 3, 1024); z2 = banka_kur(FT, kat, 3, 1024)
    h, w = z1.shape[1:3]
    Mf = z1.reshape(-1, z1.shape[-1]); Qf = z2.reshape(len(z2), -1, z2.shape[-1])
    Mc = Mf[acgozlu_cekirdek(Mf, int(round(len(Mf) * 0.10)), 128, seed=0)]
    r = degerlendir(Mc, Qf, h, w)
    sonuc5a[ad_] = r
    print(f"  {ad_:14s} ızgara {h:2d}x{w:2d}, D={Mf.shape[1]}, banka {len(Mc):6d}: görüntü {r['img']:.4f} piksel {r['pix']:.4f}")
    del z1, z2, Mf, Qf, Mc
torch.cuda.empty_cache()
print("--- 5b. Komşuluk boyu p (blok 2+3)")
for p in (1, 3, 5):
    z1 = banka_kur(FE, ["l2", "l3"], p, 1024); z2 = banka_kur(FT, ["l2", "l3"], p, 1024)
    Mf = z1.reshape(-1, 1024); Qf = z2.reshape(len(z2), -1, 1024)
    Mc = Mf[acgozlu_cekirdek(Mf, int(round(len(Mf) * 0.10)), 128, seed=0)]
    r = degerlendir(Mc, Qf, H0, W0)
    print(f"  p={p}: görüntü {r['img']:.4f} piksel {r['pix']:.4f}")
    del z1, z2, Mf, Qf, Mc
torch.cuda.empty_cache()
print("--- 5c. Çekirdek oranı: çekirdek küme ve rastgele alt örnekleme, 3 tohum (ort ± std)")
ORANLAR = [1.0, 0.25, 0.10, 0.01, 0.001]
tablo5c = {}
print("oran | banka | yöntem | görüntü AUROC | piksel AUROC | skorlama ms/görüntü | seçim s (ort) | bellek MiB")
for oran in ORANLAR:
    for yontem in ("çekirdek", "rastgele"):
        if oran == 1.0 and yontem == "rastgele":
            continue
        imgs, pixs, sur, sel = [], [], [], []
        for sd in ((0,) if oran == 1.0 else (0, 1, 2)):
            tohum(sd); tt = zaman()
            l = int(round(n * oran))
            if oran == 1.0:
                Mc = M_tam
            elif yontem == "çekirdek":
                Mc = M_tam[acgozlu_cekirdek(M_tam, l, 128, seed=sd)]
            else:
                Mc = M_tam[torch.randperm(n, generator=torch.Generator().manual_seed(sd))[:l].to(cihaz)]
            sel.append(zaman() - tt)
            r = degerlendir(Mc, Q, H0, W0)
            imgs.append(r["img"]); pixs.append(r["pix"]); sur.append(r["sure"])
        tablo5c[(oran, yontem)] = (np.mean(imgs), np.std(imgs), np.mean(pixs), np.std(pixs))
        yn = "tam" if oran == 1.0 else yontem
        print(f"{oran * 100:5.1f}% | {len(Mc):6d} | {yn:8s} | {np.mean(imgs):.4f} ± {np.std(imgs):.4f} | {np.mean(pixs):.4f} ± {np.std(pixs):.4f} | {np.mean(sur):7.2f} | {np.mean(sel):6.2f} | {len(Mc) * 1024 * 4 / 2**20:7.1f}")

# ============================================================================ 4b. PRO ve F1 tablosu
baslik("4b. Ana ayarlar: PRO, F1-optimal eşik, yanlış sınıflama (tohum 0)")
print("ayar | görüntü AUROC | piksel AUROC | PRO | F1 | yanlış/83")
satir = {}
for ad_, oran, yontem in (("tam banka", 1.0, "çekirdek"), ("çekirdek %10", 0.10, "çekirdek"), ("çekirdek %1", 0.01, "çekirdek"), ("rastgele %1", 0.01, "rastgele")):
    l = int(round(n * oran))
    if oran == 1.0:
        Mc = M_tam
    elif yontem == "çekirdek":
        Mc = M_tam[acgozlu_cekirdek(M_tam, l, 128, seed=0)]
    else:
        Mc = M_tam[torch.randperm(n, generator=torch.Generator().manual_seed(0))[:l].to(cihaz)]
    r = degerlendir(Mc, Q, H0, W0, pro=True)
    f1_, _, yan = f1_en_iyi(r["skor"], y)
    satir[ad_] = r
    print(f"{ad_:13s} | {r['img']:.4f} | {r['pix']:.4f} | {r['pro']:.4f} | {f1_:.4f} | {yan}")

# ============================================================================ 6. EŞİK, IŞIK, KAYMA
baslik("6. Eşik seçimi ve duyarlılık")
print("--- 6a. Eşik: 20 eğitim görüntüsü doğrulama normali olarak ayrılır; banka kalan 189'dan (çekirdek %10)")
rng = np.random.default_rng(0)
perm = rng.permutation(len(Xe)); dogr = np.sort(perm[:20]); egt = np.sort(perm[20:])
Zb2 = Zb[torch.from_numpy(egt).to(cihaz)]
M2 = Zb2.reshape(-1, 1024)
Mc2 = M2[acgozlu_cekirdek(M2, int(round(len(M2) * 0.10)), 128, seed=0)]
def skorla_goruntu(Zq_):
    Qq = Zq_.reshape(len(Zq_), -1, Zq_.shape[-1])
    s_y, ix = en_yakin_komsu(Qq.reshape(-1, Qq.shape[-1]), Mc2)
    s_y = s_y.reshape(len(Qq), -1); ix = ix.reshape(len(Qq), -1)
    return goruntu_skoru(Qq, s_y, ix, Mc2).cpu().numpy()
s_dogr = skorla_goruntu(Zb[torch.from_numpy(dogr).to(cihaz)])
s_test = skorla_goruntu(Zq)
for ad_, e_ in (("doğrulama normallerinin en büyüğü", s_dogr.max()), ("ortalama + 3 std", s_dogr.mean() + 3 * s_dogr.std(ddof=1))):
    tahmin = s_test >= e_
    yp = int((tahmin & (y == 0)).sum()); yn_ = int((~tahmin & (y == 1)).sum())
    print(f"  eşik = {ad_:34s} {e_:.4f}: test yanlış alarm {yp}/20, kaçan anomali {yn_}/63")
print(f"  doğrulama skorları: ort {s_dogr.mean():.4f}, std {s_dogr.std(ddof=1):.4f}, en küçük {s_dogr.min():.4f}, en büyük {s_dogr.max():.4f}; test normal ort {s_test[y == 0].mean():.4f}, test anomali ort {s_test[y == 1].mean():.4f}")
print("--- 6b. Işık ve kayma duyarlılığı: 20 normal test görüntüsü; banka: 209 görüntüden çekirdek %10; eşik: bölüm 4'ün F1-optimal eşiği")
Xg = Xt[torch.from_numpy(np.where(y == 0)[0])]
esik_ana = f1_en_iyi(ana["skor"], y)[1]
def skor_ana(X_):
    Zq_ = banka_kur(oznitelik_cikar(X_), ["l2", "l3"], 3, 1024)
    Qq = Zq_.reshape(len(Zq_), -1, 1024)
    s_y, ix = en_yakin_komsu(Qq.reshape(-1, 1024), M10)
    return goruntu_skoru(Qq, s_y.reshape(len(Qq), -1), ix.reshape(len(Qq), -1), M10).cpu().numpy()
print(f"  F1-optimal eşik {esik_ana:.4f}")
for ad_, f in (("özgün", lambda x: x), ("parlaklık x0,7", lambda x: (x * 0.7).clamp(0, 1)), ("parlaklık x1,3", lambda x: (x * 1.3).clamp(0, 1)),
               ("kontrast x0,7 (ortalamaya doğru)", lambda x: ((x - x.mean((1, 2, 3), keepdim=True)) * 0.7 + x.mean((1, 2, 3), keepdim=True)).clamp(0, 1)),
               ("kayma 8 px sağa", lambda x: torch.roll(x, 8, dims=3)), ("kayma 16 px sağa", lambda x: torch.roll(x, 16, dims=3))):
    s_ = skor_ana(f(Xg))
    print(f"  {ad_.replace(',', '.'):34s}: skor ort {s_.mean():.4f} (en büyük {s_.max():.4f}); eşik üstü (yanlış alarm) {int((s_ >= esik_ana).sum())}/20")

# ============================================================================ 7. PaDiM
baslik("7. PaDiM (sıfırdan): konum başına Gauss + Mahalanobis; blok 2+3, 100 rastgele kanal")
tohum(0)
def padim_oznitelik(FE_):
    z = yama_ozniteligi(FE_, ["l2", "l3"], 1, None)       # (N,h,w,1536), komşuluk ortalaması yok
    return z
Zp = padim_oznitelik(FE); Zpq = padim_oznitelik(FT)
kan = torch.from_numpy(np.random.default_rng(0).choice(Zp.shape[-1], 100, replace=False)).to(cihaz)
Zp = Zp[..., kan].reshape(len(Zp), -1, 100); Zpq = Zpq[..., kan].reshape(len(Zpq), -1, 100)    # (N,hw,100)
mu = Zp.mean(0)                                               # (hw,100)
xc = (Zp - mu).permute(1, 0, 2)                               # (hw,N,100)
cov = xc.transpose(1, 2) @ xc / (len(Zp) - 1) + 0.01 * torch.eye(100, device=cihaz)
icov = torch.linalg.inv(cov)
dq = (Zpq - mu).permute(1, 0, 2)                              # (hw,83,100)
maha = torch.sqrt(torch.einsum("pnd,pde,pne->pn", dq, icov, dq).clamp_min(0)).T   # (83,hw)
hr = harita_olustur(maha, H0, W0, 224)
sg_p = maha.max(1).values.cpu().numpy()
pad = dict(img=roc_auc_score(y, sg_p), pix=auroc_gpu(hr, pozitif_piksel))
pad["pro"], _ = pro_skoru(hr, pozitif_piksel)
print(f"PaDiM (kendi): görüntü AUROC {pad['img']:.4f} | piksel AUROC {pad['pix']:.4f} | PRO {pad['pro']:.4f} | yanlış sınıflama {f1_en_iyi(sg_p, y)[2]}/83")
print(f"  model belleği: ortalama {mu.numel() * 4 / 2**20:.2f} MiB + ters kovaryans {icov.numel() * 4 / 2**20:.2f} MiB (konum sayısıyla, eğitim sayısından bağımsız)")
del Zp, Zpq, xc, cov, icov, dq
torch.cuda.empty_cache()

# ============================================================================ 8. anomalib karşılaştırması
print(f"  (bölüm 7 sonu tepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB)")
del FE, FT, Zb, Zq, Q, M_tam, M10, M2, Mc2, Zb2
torch.cuda.empty_cache()
baslik("8. 256x256 (kırpmasız), d=1536 (indirgemesiz) ile kendi PatchCore; anomalib PatchCore")
tohum(0)
Xe2, Xt2, y2, MK2, _, _ = veri_yukle(256, None)
FE2 = oznitelik_cikar(Xe2); FT2 = oznitelik_cikar(Xt2)
Zb3 = yama_ozniteligi(FE2, ["l2", "l3"], 3, None); Zq3 = yama_ozniteligi(FT2, ["l2", "l3"], 3, None)
h3, w3 = Zb3.shape[1:3]
M3 = Zb3.reshape(-1, Zb3.shape[-1]); Q3 = Zq3.reshape(len(Zq3), -1, Zq3.shape[-1])
del FE2, FT2, Xe2
torch.cuda.empty_cache()
M3c = M3[acgozlu_cekirdek(M3, int(len(M3) * 0.10), 128, seed=0)]
r3 = degerlendir(M3c, Q3, h3, w3, boy=256, maske=MK2.to(cihaz))
print(f"kendi PatchCore (256, kırpma yok, ızgara {h3}x{w3}, D={M3.shape[1]}, banka {len(M3c)} / {len(M3)}, çekirdek %10): görüntü AUROC {r3['img']:.4f} | piksel AUROC {r3['pix']:.4f}")
del M3, M3c, Zb3, Zq3, Q3
torch.cuda.empty_cache()
anomalib_sonuc = None
try:
    import logging, warnings
    warnings.filterwarnings("ignore")
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
    import anomalib
    from lightning.pytorch import seed_everything
    from anomalib.data import MVTecAD
    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    seed_everything(0, verbose=False)
    dm = MVTecAD(root=VERI.parent, category="bottle", train_batch_size=16, eval_batch_size=16, num_workers=0)
    mdl = Patchcore(backbone="wide_resnet50_2", layers=("layer2", "layer3"), pre_trained=True, coreset_sampling_ratio=0.1, num_neighbors=9)
    eng = Engine(default_root_dir=str(CIKTI / "0040_anomalib"), accelerator="gpu", devices=1, logger=False, enable_progress_bar=False, enable_model_summary=False)
    tt = time.time(); eng.fit(model=mdl, datamodule=dm); t_fit = time.time() - tt
    tt = time.time(); res = eng.test(model=mdl, datamodule=dm, verbose=False); t_test = time.time() - tt
    anomalib_sonuc = res[0]
    print(f"anomalib {anomalib.__version__} Patchcore(wide_resnet50_2, layer2+layer3, çekirdek %10, b=9): bellek bankası {tuple(mdl.model.memory_bank.shape)}")
    print("  " + ", ".join(f"{k} {v:.4f}" for k, v in anomalib_sonuc.items()))
    print(f"  eğitim (Lightning dahil) {t_fit:.1f} s; test turu {t_test:.1f} s")
except Exception as e:                                                      # noqa
    print("anomalib çalıştırılamadı:", type(e).__name__, str(e)[:300])

# ============================================================================ 9. ŞEKİLLER
baslik("9. Şekiller")
# Şekil A: anomali haritaları
r10 = satir["çekirdek %10"]
secim = [int(np.where(tur == t)[0][2]) for t in ("broken_large", "broken_small", "contamination", "good")]
fig, ax = plt.subplots(4, 4, figsize=(11, 11))
vmax = float(r10["harita"].max())
for i, k in enumerate(secim):
    img = kirp(Xt[k], 224).permute(1, 2, 0).numpy()
    ax[i, 0].imshow(img); ax[i, 0].set_title(f"{tur[k]}  s={r10['skor'][k]:.2f}", fontsize=9)
    ax[i, 1].imshow(MK[k].numpy(), cmap="gray"); ax[i, 1].set_title("gerçek maske", fontsize=9)
    ax[i, 2].imshow(r10["harita"][k].cpu().numpy(), cmap="jet", vmin=0, vmax=vmax); ax[i, 2].set_title("anomali haritası", fontsize=9)
    ax[i, 3].imshow(img); ax[i, 3].imshow(r10["harita"][k].cpu().numpy(), cmap="jet", alpha=0.45, vmin=0, vmax=vmax); ax[i, 3].set_title("üst üste", fontsize=9)
for a in ax.ravel():
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0040_anomali_haritalari.png", dpi=110); plt.close()
# Şekil B: çekirdek oranı
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for j, (ad_, idx) in enumerate((("görüntü AUROC", 0), ("piksel AUROC", 2))):
    for yontem, c in (("çekirdek", "tab:blue"), ("rastgele", "tab:red")):
        xs = [o * 100 for o in ORANLAR if o < 1.0]
        ys = [tablo5c[(o, yontem)][idx] for o in ORANLAR if o < 1.0]
        es = [tablo5c[(o, yontem)][idx + 1] for o in ORANLAR if o < 1.0]
        ax[j].errorbar(xs, ys, yerr=es, marker="o", color=c, label=yontem, capsize=3)
    ax[j].axhline(tablo5c[(1.0, "çekirdek")][idx], color="gray", ls="--", label="tam banka")
    ax[j].set_xscale("log"); ax[j].set_xlabel("banka oranı (%)"); ax[j].set_title(ad_); ax[j].grid(alpha=0.3); ax[j].legend(fontsize=8)
plt.tight_layout(); plt.savefig(CIKTI / "0040_cekirdek_orani.png", dpi=110); plt.close()
# Şekil C: 2B oyuncak çekirdek küme ve rastgele
rs = np.random.default_rng(1)
pts = np.vstack([rs.normal([0, 0], 1.0, (1500, 2)), rs.normal([7, 3], 0.5, (300, 2)), rs.normal([-4, 6], 0.3, (60, 2))]).astype(np.float32)
P_ = torch.from_numpy(pts).to(cihaz)
Sg = acgozlu_cekirdek(P_, 30, None, seed=0).cpu().numpy()
Sr_ = rs.choice(len(pts), 30, replace=False)
rg = kapsama_yaricapi(P_, P_[torch.from_numpy(Sg).to(cihaz)]); rr_ = kapsama_yaricapi(P_, P_[torch.from_numpy(Sr_).to(cihaz)])
kume = np.r_[np.zeros(1500), np.ones(300), 2 * np.ones(60)]
print(f"2B oyuncak (1500 + 300 + 60 nokta, l=30): kapsama yarıçapı açgözlü {rg:.4f}, rastgele {rr_:.4f}; kümelere düşen seçim sayısı açgözlü {[int((kume[Sg] == c).sum()) for c in range(3)]}, rastgele {[int((kume[Sr_] == c).sum()) for c in range(3)]}")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
for a, S, ad_, r_ in ((ax[0], Sg, "açgözlü çekirdek", rg), (ax[1], Sr_, "rastgele", rr_)):
    a.scatter(pts[:, 0], pts[:, 1], s=3, c="lightsteelblue"); a.scatter(pts[S, 0], pts[S, 1], s=22, c="crimson")
    a.set_title(f"{ad_} (l=30), kapsama yarıçapı {r_:.2f}", fontsize=10); a.set_aspect("equal")
plt.tight_layout(); plt.savefig(CIKTI / "0040_oyuncak_cekirdek.png", dpi=110); plt.close()
print("PNG: 0040_anomali_haritalari.png, 0040_cekirdek_orani.png, 0040_oyuncak_cekirdek.png")
print(f"tepe GPU belleği (torch ayrılan): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB; toplam süre {time.time() - T0:.0f} s")
