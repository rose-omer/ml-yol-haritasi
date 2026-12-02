"""Ders 0041 - Proje: anomalib ile PatchCore (MVTec AD bottle).

Tek komutla çalışan tarama betiği. Bölümler (çıktıdaki == başlıkları):
  0. Elle örnekler: AUROC sıralama toplamı, doğrulamada eşik seçimi + testte tek ölçüm, piksel F1, banka belleği
  1. Veri: 209 normal eğitim; 83 test -> doğrulama (25) / test (58) bölünmesi (sabit tohum)
  2. Öznitelik: WideResNet-50 blok 2+3, p=3, D=1536 (indirgemesiz), 256x256
  3. Eğitim kare sayısı taraması: n = 10, 25, 50, 100, 200 (kendi PatchCore, çekirdek %10, 3 altküme tohumu)
  4. Çekirdek oranı taraması (n=200): bellek, seçim süresi, çıkarım süresi
  5. anomalib PatchCore: aynı altkümeler, aynı doğrulama/test bölünmesi, aynı ölçüt kodu
  6. Yanlış alarm incelemesi: ışık ve gölge; ışık/gölge artırımlı banka
  7. Şekiller

Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 \
      asama-5/kod/0041_anomalib_proje.py > asama-5/kod/cikti/0041_cikti.txt

Kendi PatchCore işlevleri Ders 0040 dosyasından (0040_patchcore.py) içe alınır: dosya modül düzeyinde
deney çalıştırdığı için yalnız izinli işlev tanımları ayrıştırılıp yürütülür (yeniden yazma yok).
Veri: asama-5/veri/mvtec_0040/bottle. Tohum sabit.
"""
import ast
import math
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from sklearn.metrics import precision_recall_curve, roc_auc_score

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "mvtec_0040" / "bottle"
GECICI = KOK / "_0041_veri"
cihaz = "cuda"
T0 = time.time()
torch.backends.cuda.matmul.allow_tf32 = False


# ---------------------------------------------------------------------------- Ders 0040 işlevlerini içe al
def ders40_yukle():
    izin = {"yerel_ortalama", "yama_ozniteligi", "acgozlu_cekirdek", "kapsama_yaricapi", "en_yakin_komsu",
            "goruntu_skoru", "harita_olustur", "auroc_gpu", "liste", "goruntu_oku", "maske_oku", "kirp", "normalle"}
    ortak = {"ORT", "STD"}
    kaynak = (KOK / "0040_patchcore.py").read_text(encoding="utf-8")
    ns = {"math": math, "torch": torch, "F": F, "np": np, "Image": Image, "ndimage": ndimage, "Path": Path,
          "precision_recall_curve": precision_recall_curve}
    for dugum in ast.parse(kaynak).body:
        ad = dugum.name if isinstance(dugum, ast.FunctionDef) else (
            dugum.targets[0].id if isinstance(dugum, ast.Assign) and isinstance(dugum.targets[0], ast.Name) else None)
        if ad in izin or ad in ortak:
            exec(compile(ast.Module([dugum], []), "0040_patchcore.py", "exec"), ns)
    return ns


D40 = ders40_yukle()
yama_ozniteligi = D40["yama_ozniteligi"]
acgozlu_cekirdek = D40["acgozlu_cekirdek"]
en_yakin_komsu = D40["en_yakin_komsu"]
goruntu_skoru = D40["goruntu_skoru"]
harita_olustur = D40["harita_olustur"]
auroc_gpu = D40["auroc_gpu"]
liste, goruntu_oku, maske_oku = D40["liste"], D40["goruntu_oku"], D40["maske_oku"]
normalle = D40["normalle"]


def tohum(s):
    np.random.seed(s)
    torch.manual_seed(s)


def baslik(s):
    print(f"\n=== {s} ===", flush=True)


def zaman():
    torch.cuda.synchronize()
    return time.time()


# ---------------------------------------------------------------------------- bu derse özgü ölçüt işlevleri
def f1_skor(y, tahmin):
    tp = int(((tahmin == 1) & (y == 1)).sum()); fp = int(((tahmin == 1) & (y == 0)).sum()); fn = int(((tahmin == 0) & (y == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1), tp, fp, fn


def esik_f1(skor, y):
    """Görüntü eşiği (doğrulamada): ardışık farklı skorların orta noktaları aday; F1 en büyük aday kümesinin ortancası.
    Tahmin: skor >= eşik -> anomali. Dönüş: (eşik, doğrulama F1)."""
    u = np.unique(skor)
    aday = np.r_[u[0] - 1e-6, (u[:-1] + u[1:]) / 2, u[-1] + 1e-6]
    f = np.array([f1_skor(y, (skor >= a).astype(int))[0] for a in aday])
    en = np.flatnonzero(f >= f.max() - 1e-12)
    return float(aday[en[len(en) // 2]]), float(f.max())


def piksel_esik(H, Mk, kutu=4096):
    """Piksel eşiği: 4096 kutulu histogramla her adayda TP, FP, FN; F1 = 2TP/(2TP+FP+FN). Dönüş (eşik, F1)."""
    hi = float(H.max())
    poz = torch.histc(H[Mk].float(), bins=kutu, min=0, max=hi)
    neg = torch.histc(H[~Mk].float(), bins=kutu, min=0, max=hi)
    tp = poz.flip(0).cumsum(0).flip(0).double(); fp = neg.flip(0).cumsum(0).flip(0).double()
    fn = poz.sum().double() - tp
    f1 = 2 * tp / (2 * tp + fp + fn).clamp_min(1)
    i = int(f1.argmax())
    return hi * i / kutu, float(f1[i])


# ============================================================================ 0. ELLE ÖRNEKLER
baslik("0. Elle örnekler (oyuncak sayılar)")
print("--- 0a. AUROC = sıralama toplamından: normal 4, anomali 3 görüntü")
nor = [0.6, 0.7, 0.8, 0.9]; ano = [0.85, 1.2, 1.5]
tum = sorted([(v, "N") for v in nor] + [(v, "A") for v in ano])
print("sıralı skorlar (sıra: skor, sınıf):", [(i + 1, v, c) for i, (v, c) in enumerate(tum)])
R = sum(i + 1 for i, (v, c) in enumerate(tum) if c == "A")
U = R - len(ano) * (len(ano) + 1) // 2
cift = sum(1 for a in ano for n_ in nor if a > n_)
print(f"anomali sıra toplamı R = {R}; U = R - 3*4/2 = {U}; çift sayımı (anomali > normal) = {cift} / 12; AUROC = {U}/12 = {U / 12:.4f}; sklearn {roc_auc_score([0] * 4 + [1] * 3, nor + ano):.4f}")
print("--- 0b. Eşik doğrulamada seçilir, testte tek ölçüm")
vn = [0.60, 0.70, 0.75, 0.95]; va = [0.85, 1.10, 1.30, 1.60]
vs = np.array(vn + va); vy = np.array([0] * 4 + [1] * 4)
u = np.unique(vs)
aday = np.r_[u[0] - 1e-6, (u[:-1] + u[1:]) / 2, u[-1] + 1e-6]
print("doğrulama skorları:", vs.tolist(), "etiket:", vy.tolist())
for a in aday:
    f, tp, fp, fn = f1_skor(vy, (vs >= a).astype(int))
    print(f"  eşik {a:.4f}: TP {tp} FP {fp} FN {fn} F1 = 2*{tp}/(2*{tp}+{fp}+{fn}) = {f:.4f}")
esik0, fv0 = esik_f1(vs, vy)
print(f"seçilen eşik (en büyük F1 kümesinin ortancası) = {esik0:.4f}, doğrulama F1 = {fv0:.4f}")
ts = np.array([0.65, 0.72, 0.98, 0.80, 0.90, 1.20, 1.50, 0.78]); ty = np.array([0, 0, 0, 0, 1, 1, 1, 1])
f, tp, fp, fn = f1_skor(ty, (ts >= esik0).astype(int))
print(f"test (tek ölçüm): TP {tp} FP {fp} FN {fn}; F1 = 2*{tp}/(2*{tp}+{fp}+{fn}) = {f:.4f}")
print("--- 0c. Piksel F1: 3x3 harita, eşik 0.5")
Hh = np.array([[0.1, 0.2, 0.6], [0.1, 0.7, 0.9], [0.3, 0.8, 0.4]]); Gg = np.array([[0, 0, 0], [0, 1, 1], [0, 1, 0]])
pr = (Hh >= 0.5).astype(int)
f, tp, fp, fn = f1_skor(Gg.ravel(), pr.ravel())
print(f"tahmin maskesi {pr.tolist()}; gerçek {Gg.tolist()}; TP {tp} FP {fp} FN {fn}; F1 = 2*{tp}/(2*{tp}+{fp}+{fn}) = {f:.4f}")
print("--- 0d. Banka belleği: n görüntü x 32x32 yama x D=1536 x 4 bayt x oran")
for n_, r_ in ((50, 1.0), (50, 0.1), (200, 1.0), (200, 0.1)):
    sat = int(n_ * 1024 * r_)
    print(f"  n={n_}, oran {r_}: {n_ * 1024} yama -> {sat} satır x 1536 x 4 B = {sat * 1536 * 4 / 2**20:.1f} MiB")

# ============================================================================ 1. VERİ
baslik("1. Veri: MVTec AD bottle; doğrulama / test bölünmesi")
BOY = 256
egit_yol = liste(VERI / "train" / "good")
test_yol, y, tur, ad = [], [], [], []
maske_l = []
for t in ("broken_large", "broken_small", "contamination", "good"):
    for p in liste(VERI / "test" / t):
        test_yol.append(p); y.append(0 if t == "good" else 1); tur.append(t); ad.append(f"{t}/{p.name}")
        maske_l.append(np.zeros((BOY, BOY), bool) if t == "good" else maske_oku(VERI / "ground_truth" / t / (p.stem + "_mask.png"), BOY))
y = np.array(y); tur = np.array(tur)
MK = torch.from_numpy(np.stack(maske_l)).to(cihaz)


def tens(a):
    return torch.from_numpy(np.stack(a)).permute(0, 3, 1, 2).float() / 255


Xe = tens([goruntu_oku(p, BOY) for p in egit_yol])
Xt = tens([goruntu_oku(p, BOY) for p in test_yol])
rs = np.random.RandomState(0)
V, T = [], []
for t in ("broken_large", "broken_small", "contamination", "good"):
    ix = rs.permutation(np.flatnonzero(tur == t))
    k = int(round(0.3 * len(ix)))
    V += list(ix[:k]); T += list(ix[k:])
V = np.array(sorted(V)); T = np.array(sorted(T))
print(f"eğitim (yalnız normal): {len(Xe)}; test dosyası: {len(Xt)} = " + ", ".join(f"{t} {int((tur == t).sum())}" for t in ("good", "broken_large", "broken_small", "contamination")))
print(f"doğrulama {len(V)} (normal {int((y[V] == 0).sum())}, anomali {int((y[V] == 1).sum())}); test {len(T)} (normal {int((y[T] == 0).sum())}, anomali {int((y[T] == 1).sum())}); kesişim {len(set(V) & set(T))}")
print(f"görüntü {tuple(Xe.shape[1:])}; anomali piksel oranı: doğrulama {float(MK[V].float().mean()):.5f}, test {float(MK[T].float().mean()):.5f}")
Vt = torch.from_numpy(V).to(cihaz); Tt = torch.from_numpy(T).to(cihaz)

# ============================================================================ 2. ÖZNİTELİK
baslik("2. Öznitelik: WideResNet-50 (timm wide_resnet50_2.tv_in1k), blok 2+3, p=3, D=1536")
import timm
omurga = timm.create_model("wide_resnet50_2.tv_in1k", pretrained=True, features_only=True, out_indices=(2, 3)).to(cihaz).eval()
for q in omurga.parameters():
    q.requires_grad_(False)


@torch.no_grad()
def oznitelik(X, bs=16, model=None):
    """X (N,3,H,W) [0,1] -> yama özniteliği (N,h,w,1536) GPU (komşuluk p=3, indirgeme yok)."""
    model = model or omurga
    cikti = {"l2": [], "l3": []}
    for s in range(0, len(X), bs):
        f2, f3 = model(normalle(X[s:s + bs]).to(cihaz))
        cikti["l2"].append(f2); cikti["l3"].append(f3)
    return yama_ozniteligi({k: torch.cat(v) for k, v in cikti.items()}, ["l2", "l3"], 3, None)


tohum(0)
t = zaman()
ZE = oznitelik(Xe); ZT = oznitelik(Xt)
t_omurga = (zaman() - t) / (len(Xe) + len(Xt)) * 1000
x1 = Xt[:1]
oznitelik(x1); t = zaman()
for _ in range(20):
    oznitelik(x1)
t_omurga1 = (zaman() - t) / 20 * 1000
H0, W0, D = ZE.shape[1:]
print(f"eğitim özniteliği {tuple(ZE.shape)}, test {tuple(ZT.shape)}; yama ızgarası {H0}x{W0} = {H0 * W0} yama/görüntü, D = {D}")
print(f"omurga + yama öznitelik: {t_omurga:.1f} ms/görüntü (toplu 16), {t_omurga1:.1f} ms/görüntü (tek tek)")
QT = ZT.reshape(len(ZT), -1, D)
PERM = {s: np.random.RandomState(100 + s).permutation(len(ZE)) for s in range(3)}


def banka_al(idx, oran, tohum_=0, ozn=ZE):
    """İndekslerden tam banka; oran<1 ise açgözlü çekirdek küme. Dönüş (M, seçim süresi s, tam banka satırı)."""
    M = ozn[torch.as_tensor(idx, device=cihaz)].reshape(-1, D)
    n_tam = len(M)
    if oran >= 1.0:
        return M, 0.0, n_tam
    t = zaman()
    sec = acgozlu_cekirdek(M, int(n_tam * oran), 128, seed=tohum_)
    Mc = M[sec]
    return Mc, zaman() - t, n_tam


def skorla(M, Q=QT):
    """Q (83,hw,D) -> görüntü skoru (83,), harita (83,256,256), yama skoru (83,hw), ms/görüntü."""
    t0 = zaman()
    s_y, ix = en_yakin_komsu(Q.reshape(-1, D), M)
    s_y = s_y.reshape(len(Q), -1); ix = ix.reshape(len(Q), -1)
    sg = goruntu_skoru(Q, s_y, ix, M, b=9, yeniden=True)
    ms = (zaman() - t0) / len(Q) * 1000
    return sg, harita_olustur(s_y, H0, W0, BOY), s_y, ms


def olc(sg, H, Vx=V, Tx=T):
    """Eşikler doğrulamada seçilir; test bölümünde tek ölçüm. Dönüş sözlüğü."""
    s = sg.detach().cpu().numpy() if torch.is_tensor(sg) else sg
    ei, _ = esik_f1(s[Vx], y[Vx])
    f1i, tp, fp, fn = f1_skor(y[Tx], (s[Tx] >= ei).astype(int))
    auc_i = float(roc_auc_score(y[Tx], s[Tx]))
    vt = torch.from_numpy(Vx).to(cihaz); tt_ = torch.from_numpy(Tx).to(cihaz)
    ep, _ = piksel_esik(H[vt], MK[vt])
    Ht, Mt = H[tt_], MK[tt_]
    tp_ = int(((Ht >= ep) & Mt).sum()); fp_ = int(((Ht >= ep) & ~Mt).sum()); fn_ = int(((Ht < ep) & Mt).sum())
    f1p = 2 * tp_ / max(2 * tp_ + fp_ + fn_, 1)
    _, f1p_orak = piksel_esik(Ht, Mt)
    return dict(auc_i=auc_i, f1_i=f1i, ya=fp, ka=fn, auc_p=auroc_gpu(Ht, Mt), f1_p=f1p, f1_p_orak=f1p_orak, esik_i=ei, esik_p=ep)


# ============================================================================ 3. EĞİTİM SAYISI TARAMASI
baslik("3. Eğitim kare sayısı taraması (kendi PatchCore, çekirdek %10, 3 altküme tohumu; doğrulamada eşik, testte tek ölçüm)")
NLER = [10, 25, 50, 100, 200]
SONUC = {}
sure_n = {}
for n in NLER:
    for s in range(3):
        idx = PERM[s][:n]
        M, ts_, ntam = banka_al(idx, 0.1, tohum_=s)
        sg, H, s_y, ms = skorla(M)
        r = olc(sg, H)
        r.update(banka=len(M), mib=len(M) * D * 4 / 2**20, secim=ts_, ms=ms)
        SONUC[(n, s)] = r
        if s == 0:
            SONUC[(n, "sg")] = sg.cpu().numpy(); SONUC[(n, "H")] = H.cpu()
        del M, H
    rr = [SONUC[(n, s)] for s in range(3)]
    ort = lambda k: float(np.mean([a[k] for a in rr]))
    print(f"n={n:3d} banka {rr[0]['banka']:6d} ({rr[0]['mib']:6.1f} MiB), seçim {ort('secim'):5.1f} s, skorlama {ort('ms'):5.2f} ms/görüntü | görüntü AUROC {ort('auc_i'):.4f} F1 {ort('f1_i'):.4f} (YA {ort('ya'):.1f}/14, KA {ort('ka'):.1f}/44) | piksel AUROC {ort('auc_p'):.4f} F1 {ort('f1_p'):.4f} (test-en-iyi {ort('f1_p_orak'):.4f})", flush=True)
print("--- tablo: ort ± std (3 altküme tohumu); görüntü: test 58 (14 normal, 44 anomali); eşikler doğrulamada")
print("n   | görüntü AUROC   | görüntü F1      | YA/14 | KA/44 | piksel AUROC    | piksel F1       | piksel F1 (test-en-iyi)")
for n in NLER:
    rr = [SONUC[(n, s)] for s in range(3)]
    f = lambda k: f"{np.mean([a[k] for a in rr]):.4f} ± {np.std([a[k] for a in rr]):.4f}"
    print(f"{n:3d} | {f('auc_i')} | {f('f1_i')} | {np.mean([a['ya'] for a in rr]):5.1f} | {np.mean([a['ka'] for a in rr]):5.1f} | {f('auc_p')} | {f('f1_p')} | {f('f1_p_orak')}")
print("--- süre ve bellek tablosu (çekirdek %10)")
print("n   | tam banka | çekirdek banka | MiB    | seçim s (ort) | skorlama ms/görüntü | uçtan uca ms/görüntü (omurga tek + skorlama)")
for n in NLER:
    rr = [SONUC[(n, s)] for s in range(3)]
    print(f"{n:3d} | {n * H0 * W0:9d} | {rr[0]['banka']:14d} | {rr[0]['mib']:6.1f} | {np.mean([a['secim'] for a in rr]):13.2f} | {np.mean([a['ms'] for a in rr]):19.2f} | {t_omurga1 + np.mean([a['ms'] for a in rr]):.2f}")

print("--- monotonluk denetimi: tam banka, iç içe altkümeler (tohum 0); yama skoru n arttıkça azalmalı")
onceki = None
for n in NLER:
    M, _, _ = banka_al(PERM[0][:n], 1.0)
    sg, H, s_y, ms = skorla(M)
    nor_ = torch.from_numpy(T[y[T] == 0]).to(cihaz)
    ano_ = torch.from_numpy(T[y[T] == 1]).to(cihaz)
    es = harita_olustur(s_y, H0, W0, BOY)
    pozm = MK[ano_]
    yorum = ""
    if onceki is not None:
        ihlal = float((s_y - onceki).max())
        yorum = f"; önceki n'e göre en büyük artış {ihlal:.2e} (<= 0 beklenir; sayısal gürültü ~1e-3)"
    print(f"  n={n:3d}: normal test yamalarında ort skor {float(s_y[torch.from_numpy(T[y[T] == 0]).to(cihaz)].mean()):.4f}; normal görüntü skoru ort {float(sg[nor_].mean()):.4f}; anomali görüntü skoru ort {float(sg[ano_].mean()):.4f}; anomali pikselinde harita ort {float(H[ano_][pozm].mean()):.4f}; normal pikselinde {float(H[ano_][~pozm].mean()):.4f}{yorum}")
    onceki = s_y
    del M

# ============================================================================ 4. ÇEKİRDEK ORANI
baslik("4. Çekirdek oranı taraması (n=200; 2 tohum; doğrulamada eşik, testte tek ölçüm)")
ORANLAR = [1.0, 0.25, 0.1, 0.01, 0.001]
ORANSONUC = {}
print("oran   | banka  | MiB    | seçim s | skorlama ms/görüntü | görüntü AUROC | görüntü F1 | piksel AUROC | piksel F1")
for o in ORANLAR:
    rr = []
    for s in range(2):
        M, ts_, ntam = banka_al(PERM[s][:200], o, tohum_=s)
        sg, H, s_y, ms = skorla(M)
        r = olc(sg, H); r.update(banka=len(M), mib=len(M) * D * 4 / 2**20, secim=ts_, ms=ms)
        rr.append(r); del M, H
    ORANSONUC[o] = rr
    m = lambda k: float(np.mean([a[k] for a in rr]))
    print(f"{o * 100:5.1f}% | {rr[0]['banka']:6d} | {rr[0]['mib']:6.1f} | {m('secim'):7.2f} | {m('ms'):19.2f} | {m('auc_i'):.4f}        | {m('f1_i'):.4f}     | {m('auc_p'):.4f}       | {m('f1_p'):.4f}", flush=True)
print(f"tepe GPU belleği (torch ayrılan) şimdiye dek: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

# ============================================================================ 5. anomalib
baslik("5. anomalib PatchCore: aynı altkümeler (tohum 0), aynı doğrulama/test bölünmesi, aynı ölçüt kodu")
ANOM = {}
try:
    import logging
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
    import anomalib
    from lightning.pytorch import seed_everything
    from anomalib.data import MVTecAD
    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    def baglan(kaynak, hedef):
        hedef.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(kaynak, hedef)
        except OSError:
            shutil.copy2(kaynak, hedef)

    print(f"anomalib {anomalib.__version__}; Patchcore(wide_resnet50_2, layer2+layer3, çekirdek %10, b=9); post_processor ve evaluator kapalı (ham skor)")
    for n in NLER:
        kok = GECICI / f"n{n}"
        if kok.exists():
            shutil.rmtree(kok)
        b = kok / "bottle"
        for i in PERM[0][:n]:
            baglan(egit_yol[i], b / "train" / "good" / egit_yol[i].name)
        for p in test_yol:
            baglan(p, b / "test" / p.parent.name / p.name)
            if p.parent.name != "good":
                m = VERI / "ground_truth" / p.parent.name / (p.stem + "_mask.png")
                baglan(m, b / "ground_truth" / p.parent.name / m.name)
        seed_everything(0, verbose=False)
        dm = MVTecAD(root=kok, category="bottle", train_batch_size=16, eval_batch_size=16, num_workers=0)
        mdl = Patchcore(backbone="wide_resnet50_2", layers=("layer2", "layer3"), pre_trained=True, coreset_sampling_ratio=0.1,
                        num_neighbors=9, post_processor=False, evaluator=False, visualizer=False)
        eng = Engine(default_root_dir=str(GECICI / "kayit"), accelerator="gpu", devices=1, logger=False,
                     enable_progress_bar=False, enable_model_summary=False)
        tt = time.time(); eng.fit(model=mdl, datamodule=dm); t_fit = time.time() - tt
        dm.setup("test")
        tt = time.time(); out = eng.predict(model=mdl, dataloaders=dm.test_dataloader()); t_pred = time.time() - tt
        sg = np.zeros(len(test_yol), np.float32); Hh = torch.zeros(len(test_yol), BOY, BOY)
        say = 0
        anahtar = {a: i for i, a in enumerate(ad)}
        for bt in out:
            for j, yol in enumerate(bt.image_path):
                k = anahtar[f"{Path(yol).parent.name}/{Path(yol).name}"]
                sg[k] = float(bt.pred_score[j]); Hh[k] = bt.anomaly_map[j].reshape(BOY, BOY).float().cpu(); say += 1
        assert say == len(test_yol), say
        r = olc(sg, Hh.to(cihaz))
        mb = tuple(mdl.model.memory_bank.shape)
        r.update(banka=mb[0], mib=mb[0] * mb[1] * 4 / 2**20, fit=t_fit, ms=t_pred / len(test_yol) * 1000)
        ANOM[n] = r
        ANOM[(n, "H")] = Hh; ANOM[(n, "sg")] = sg
        print(f"  n={n:3d}: banka {mb}, {r['mib']:.1f} MiB, eğitim (Lightning dahil) {t_fit:.1f} s, çıkarım (veri yükleme dahil) {r['ms']:.1f} ms/görüntü | görüntü AUROC {r['auc_i']:.4f} F1 {r['f1_i']:.4f} (YA {r['ya']}/14, KA {r['ka']}/44) | piksel AUROC {r['auc_p']:.4f} F1 {r['f1_p']:.4f} (test-en-iyi {r['f1_p_orak']:.4f})", flush=True)
        del eng, mdl, dm, out
        torch.cuda.empty_cache()
        shutil.rmtree(kok, ignore_errors=True)
    print("--- kendi PatchCore (tohum 0, aynı altküme) ve anomalib yan yana")
    print("n   | kendi görüntü AUROC | anomalib | kendi piksel AUROC | anomalib | kendi piksel F1 | anomalib | kendi banka | anomalib banka")
    for n in NLER:
        k, a = SONUC[(n, 0)], ANOM[n]
        print(f"{n:3d} | {k['auc_i']:.4f}              | {a['auc_i']:.4f}   | {k['auc_p']:.4f}             | {a['auc_p']:.4f}   | {k['f1_p']:.4f}          | {a['f1_p']:.4f}   | {k['banka']:6d}      | {a['banka']:6d}")
except Exception as e:                                                      # noqa
    import traceback
    traceback.print_exc(limit=3, file=sys.stdout)
    print("anomalib çalıştırılamadı:", type(e).__name__, str(e)[:300])
shutil.rmtree(GECICI, ignore_errors=True)

# ---------------------------------------------------------------------------- 5b. eşik tanısı ve omurga ağırlığı
baslik("5b. Eşik tanısı (n=50, tohum 0) ve omurga ağırlığı farkı")


def tani(ad_, s):
    ei, fv = esik_f1(s[V], y[V])
    vn_, va_ = s[V][y[V] == 0], s[V][y[V] == 1]
    tn_, ta_ = s[T][y[T] == 0], s[T][y[T] == 1]
    kacan = [(ad[i], float(s[i])) for i in T if y[i] == 1 and s[i] < ei]
    print(f"{ad_}: doğrulama normal en büyük {vn_.max():.3f}, doğrulama anomali en küçük {va_.min():.3f}, eşik {ei:.3f} (doğrulama F1 {fv:.4f}); test normal en büyük {tn_.max():.3f}, test anomali en küçük {ta_.min():.3f}")
    print("   eşiğin altında kalan test anomalileri:", ", ".join(f"{a} {b_:.3f}" for a, b_ in kacan) if kacan else "yok")


tani("kendi PatchCore (tv_in1k)", SONUC[(50, "sg")])
if ANOM:
    tani("anomalib (racm_in1k)   ", ANOM[(50, "sg")])
omurga2 = timm.create_model("wide_resnet50_2.racm_in1k", pretrained=True, features_only=True, out_indices=(2, 3)).to(cihaz).eval()
for q in omurga2.parameters():
    q.requires_grad_(False)
print("anomalib, timm varsayılan etiketiyle wide_resnet50_2 kurar: wide_resnet50_2.racm_in1k; kendi kod: wide_resnet50_2.tv_in1k")
ZE2 = oznitelik(Xe[torch.as_tensor(PERM[0][:50])], model=omurga2); ZT2 = oznitelik(Xt, model=omurga2).reshape(len(Xt), -1, D)
M2_ = ZE2.reshape(-1, D); M2 = M2_[acgozlu_cekirdek(M2_, int(len(M2_) * 0.1), 128, seed=0)]
sg2, H2, _, _ = skorla(M2, ZT2)
r2 = olc(sg2, H2)
print(f"kendi PatchCore, racm_in1k, n=50: görüntü AUROC {r2['auc_i']:.4f} F1 {r2['f1_i']:.4f} (YA {r2['ya']}/14, KA {r2['ka']}/44) | piksel AUROC {r2['auc_p']:.4f} F1 {r2['f1_p']:.4f} (test-en-iyi {r2['f1_p_orak']:.4f})")
if ANOM:
    a50 = ANOM[50]
    print(f"anomalib n=50                   : görüntü AUROC {a50['auc_i']:.4f} F1 {a50['f1_i']:.4f} (YA {a50['ya']}/14, KA {a50['ka']}/44) | piksel AUROC {a50['auc_p']:.4f} F1 {a50['f1_p']:.4f} (test-en-iyi {a50['f1_p_orak']:.4f})")
tani("kendi PatchCore (racm_in1k)", sg2.cpu().numpy())
del omurga2, ZE2, ZT2, M2_, M2, H2
torch.cuda.empty_cache()

# ============================================================================ 6. YANLIŞ ALARM
baslik("6. Yanlış alarm incelemesi: ışık ve gölge (20 normal test dosyası; eşik doğrulamada seçilmiş)")
normal_ix = np.flatnonzero(y == 0)


def parlaklik(X, f):
    return (X * f).clamp(0, 1)


def golge_yari(X, aci, kayma, gucu=0.55, yumusak=8.0):
    """Yarı düzlem gölgesi: yumuşak kenarlı (sigmoid), taraf: konum·(cos,sin) < kayma."""
    yy, xx = torch.meshgrid(torch.arange(BOY, dtype=torch.float32), torch.arange(BOY, dtype=torch.float32), indexing="ij")
    c = (xx - BOY / 2) * math.cos(aci) + (yy - BOY / 2) * math.sin(aci)
    m = torch.sigmoid((kayma - c) / yumusak)
    return (X * (1 - m * (1 - gucu))).clamp(0, 1)


def golge_elips(X, cx, cy, a, b, gucu=0.55, yumusak=6.0):
    """Eliptik gölge (test): merkez (cx,cy), yarı eksen a, b."""
    yy, xx = torch.meshgrid(torch.arange(BOY, dtype=torch.float32), torch.arange(BOY, dtype=torch.float32), indexing="ij")
    r = torch.sqrt(((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2)
    m = torch.sigmoid((1 - r) * min(a, b) / yumusak)
    return (X * (1 - m * (1 - gucu))).clamp(0, 1)


XN = Xt[normal_ix]
BOZ = {
    "özgün": XN,
    "parlaklık x0.7": parlaklik(XN, 0.7),
    "parlaklık x1.3": parlaklik(XN, 1.3),
    "yarı düzlem gölge (0.55)": golge_yari(XN, 0.6, 20.0),
    "eliptik gölge (0.55)": golge_elips(XN, 128, 150, 70, 45),
    "yarı düzlem gölge (0.40, başka açı)": golge_yari(XN, 2.2, -30.0, gucu=0.40),
}
BOZ_Z = {k: oznitelik(v).reshape(len(v), -1, D) for k, v in BOZ.items()}


def artirim(X, s):
    """Eğitim artırımı: x0.7, x1.3 ve rastgele yarı düzlem gölgesi (açı rastgele, kayma -60..60, güç 0.55). Testteki yarı düzlem gölgeleri aynı aile; parametreleri çekilenlerden biri değil."""
    g = np.random.RandomState(500 + s)
    gol = torch.stack([golge_yari(X[i:i + 1], float(g.uniform(0, 2 * math.pi)), float(g.uniform(-60, 60)))[0] for i in range(len(X))])
    return torch.cat([X, parlaklik(X, 0.7), parlaklik(X, 1.3), gol])


def alarm_tablosu(ad_, M, sg_nominal, H_nominal):
    """Normal 20 dosya üzerinde, nominal doğrulama eşiğiyle yanlış alarm oranı."""
    s = sg_nominal.cpu().numpy()
    ei, _ = esik_f1(s[V], y[V])
    sat = [ad_.ljust(34)]
    for k, Zq in BOZ_Z.items():
        sk, _, _, _ = skorla(M, Zq)
        alarm = int((sk.cpu().numpy() >= ei).sum())
        sat.append(f"{k}: {alarm}/20 (ort {float(sk.mean()):.3f})")
    print(f"{ad_}  eşik {ei:.4f}")
    print("   " + " | ".join(sat[1:]))
    return ei


GOLGE_HARITA = {}
for n, s in ((10, 0), (50, 0), (200, 0)):
    M, _, _ = banka_al(PERM[s][:n], 0.1, tohum_=s)
    sg, H, _, _ = skorla(M)
    alarm_tablosu(f"düz banka n={n}", M, sg, H)
    if n == 50:
        sk, Hs, _, _ = skorla(M, BOZ_Z["yarı düzlem gölge (0.55)"])
        GOLGE_HARITA["düz"] = (Hs.cpu(), sk.cpu())
    del M
# artırımlı banka: n=50 + 3 artırım = 200 görüntülük özniteliğe karşılık
idx50 = PERM[0][:50]
ZA = oznitelik(artirim(Xe[torch.as_tensor(idx50)], 0))
Ma_ = ZA.reshape(-1, D)
sec = acgozlu_cekirdek(Ma_, int(len(Ma_) * 0.1), 128, seed=0)
Ma = Ma_[sec]
sga, Ha, _, msa = skorla(Ma)
ra = olc(sga, Ha)
alarm_tablosu("ışık/gölge artırımlı banka (n=50 x 4)", Ma, sga, Ha)
print(f"  artırımlı banka: {len(Ma)} satır ({len(Ma) * D * 4 / 2**20:.1f} MiB); nominal test: görüntü AUROC {ra['auc_i']:.4f} F1 {ra['f1_i']:.4f} (YA {ra['ya']}/14, KA {ra['ka']}/44), piksel AUROC {ra['auc_p']:.4f} F1 {ra['f1_p']:.4f}")
r50 = SONUC[(50, 0)]
print(f"  karşılaştırma düz n=50: görüntü AUROC {r50['auc_i']:.4f} F1 {r50['f1_i']:.4f} (YA {r50['ya']}/14, KA {r50['ka']}/44), piksel AUROC {r50['auc_p']:.4f} F1 {r50['f1_p']:.4f}")
sk, Hs, _, _ = skorla(Ma, BOZ_Z["yarı düzlem gölge (0.55)"])
GOLGE_HARITA["artırımlı"] = (Hs.cpu(), sk.cpu())
del Ma, Ma_, ZA
print("--- gerçek test setinde yanlış alarm veren normal dosyalar (n=10, tohum 0; eşik doğrulamada)")
sg10 = SONUC[(10, "sg")]
e10 = SONUC[(10, 0)]["esik_i"]
fa = [(ad[i], float(sg10[i])) for i in T if y[i] == 0 and sg10[i] >= e10]
print(f"  eşik {e10:.4f}: " + (", ".join(f"{a} skor {s_:.3f}" for a, s_ in fa) if fa else "yok"))
print(f"  test normallerinin skor aralığı: en küçük {min(sg10[i] for i in T if y[i] == 0):.3f}, en büyük {max(sg10[i] for i in T if y[i] == 0):.3f}; test anomalilerinin en küçüğü {min(sg10[i] for i in T if y[i] == 1):.3f}")

# ============================================================================ 7. ŞEKİLLER
baslik("7. Şekiller")
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for j, (ad_, k) in enumerate((("görüntü AUROC", "auc_i"), ("piksel AUROC", "auc_p"), ("piksel F1 (doğrulama eşiği)", "f1_p"))):
    ort = [np.mean([SONUC[(n, s)][k] for s in range(3)]) for n in NLER]
    std = [np.std([SONUC[(n, s)][k] for s in range(3)]) for n in NLER]
    ax[j].errorbar(NLER, ort, yerr=std, marker="o", capsize=3, color="tab:blue", label="kendi PatchCore (3 tohum)")
    if ANOM:
        ax[j].plot(NLER, [ANOM[n][k] for n in NLER], marker="s", color="tab:red", ls="--", label="anomalib")
    ax[j].set_xscale("log"); ax[j].set_xticks(NLER); ax[j].set_xticklabels(NLER)
    ax[j].set_xlabel("eğitim kare sayısı n"); ax[j].set_title(ad_); ax[j].grid(alpha=0.3); ax[j].legend(fontsize=8)
plt.tight_layout(); plt.savefig(CIKTI / "0041_egitim_sayisi.png", dpi=110); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
xs = [o * 100 for o in ORANLAR]
ax[0].plot(xs, [ORANSONUC[o][0]["mib"] for o in ORANLAR], marker="o", color="tab:green"); ax[0].set_yscale("log"); ax[0].set_title("banka belleği (MiB)")
ax[1].plot(xs, [np.mean([a["ms"] for a in ORANSONUC[o]]) for o in ORANLAR], marker="o", color="tab:orange"); ax[1].set_yscale("log"); ax[1].set_title("skorlama süresi (ms/görüntü)")
ax[2].plot(xs, [np.mean([a["auc_p"] for a in ORANSONUC[o]]) for o in ORANLAR], marker="o", label="piksel AUROC")
ax[2].plot(xs, [np.mean([a["f1_p"] for a in ORANSONUC[o]]) for o in ORANLAR], marker="s", label="piksel F1"); ax[2].legend(fontsize=8); ax[2].set_title("doğruluk")
for a in ax:
    a.set_xscale("log"); a.set_xlabel("çekirdek oranı (%), n=200"); a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(CIKTI / "0041_cekirdek_bellek_sure.png", dpi=110); plt.close()

secim = [int(np.where((tur == "broken_small") & np.isin(np.arange(len(y)), T))[0][0]), int(np.where((tur == "contamination") & np.isin(np.arange(len(y)), T))[0][0])]
fig, ax = plt.subplots(3, 4, figsize=(12, 9))
vmax = max(float(SONUC[(200, "H")][k].max()) for k in secim)
for i, k in enumerate(secim):
    img = Xt[k].permute(1, 2, 0).numpy()
    ax[i, 0].imshow(img); ax[i, 0].set_title(f"{tur[k]}", fontsize=9)
    ax[i, 1].imshow(MK[k].cpu().numpy(), cmap="gray"); ax[i, 1].set_title("gerçek maske", fontsize=9)
    for j, n in ((2, 10), (3, 200)):
        ax[i, j].imshow(img); ax[i, j].imshow(SONUC[(n, "H")][k].numpy(), cmap="jet", alpha=0.5, vmin=0, vmax=vmax)
        ax[i, j].set_title(f"n={n}, skor {SONUC[(n, 'sg')][k]:.2f}", fontsize=9)
gx = 0
img = BOZ["yarı düzlem gölge (0.55)"][gx].permute(1, 2, 0).numpy()
ax[2, 0].imshow(img); ax[2, 0].set_title("normal + yarı düzlem gölge", fontsize=9)
ax[2, 1].imshow(BOZ["özgün"][gx].permute(1, 2, 0).numpy()); ax[2, 1].set_title("özgün normal", fontsize=9)
for j, (anahtar, bas) in ((2, ("düz", "düz banka n=50")), (3, ("artırımlı", "artırımlı banka"))):
    ax[2, j].imshow(img); ax[2, j].imshow(GOLGE_HARITA[anahtar][0][gx].numpy(), cmap="jet", alpha=0.5, vmin=0, vmax=vmax)
    ax[2, j].set_title(f"{bas}, skor {float(GOLGE_HARITA[anahtar][1][gx]):.2f}", fontsize=9)
for a in ax.ravel():
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0041_haritalar.png", dpi=100); plt.close()
print("PNG: 0041_egitim_sayisi.png, 0041_cekirdek_bellek_sure.png, 0041_haritalar.png")
print(f"tepe GPU belleği (torch ayrılan): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB; toplam süre {time.time() - T0:.0f} s")
