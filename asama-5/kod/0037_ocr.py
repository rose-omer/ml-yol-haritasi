"""Ders 0037 - OCR: metin tespiti ve tanıma.

Bölümler:
  1. DBNet: türevlenebilir ikilileştirme, türev doğrulaması; küçültme/genişletme ofseti (denklem 6, 10)
  2. CTC ileri-geri algoritması sıfırdan (log uzayı); kaba kuvvet ve torch.nn.CTCLoss ile karşılaştırma; gradyan
  3. CTC kod çözme: açgözlü, ışın araması; kaba kuvvetle karşılaştırma
  4. Düzenleme uzaklığı, CER ve WER; Türkçe büyük-küçük harf ve Unicode tuzakları
  5. PP-OCR sözlüğü ve Türkçe harf denetimi (RapidOCR, PP-OCRv4 ONNX)
  6. Kendi CRNN + CTC tanıyıcımız (sentetik Türkçe satırlar), RapidOCR ile CER karşılaştırması
  7. Yön sınıflandırıcısının etkisi (180 derece dönmüş satırlar)
  8. Plaka senaryosu: kareler arası oylama
  9. Şekiller

Çalıştırma (GPU): python araclar/gpu_calistir.py <python> asama-5/kod/0037_ocr.py > asama-5/kod/cikti/0037_cikti.txt
"""
import itertools
import math
import sys
import time
import unicodedata
import warnings
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()
FONT_D = Path("C:/Windows/Fonts")
NEG = -1e30


def baslik(s):
    print(f"\n=== {s} ===")


def sure(s):
    print(f"[{s}: {time.time() - T0:.1f} sn]")


# ---------------------------------------------------------------- 1. DBNet
def db_ikili(P, T, k=50.0):
    """Denklem (2): yaklaşık ikili harita 1 / (1 + exp(-k (P - T)))."""
    return 1.0 / (1.0 + np.exp(-k * (P - T)))


def db_turev(x, k=50.0):
    """Denklem (4): dl+/dx = -k f(x) exp(-kx) ve dl-/dx = k f(x); f(x) = sigmoid(kx)."""
    f = 1.0 / (1.0 + np.exp(-k * x))
    return -k * f * np.exp(-k * x), k * f


def poligon_ofset(pts, d, olcek=1000):
    """Vatti kırpma (pyclipper) ile çokgeni d kadar kaydır (d < 0: küçült)."""
    import pyclipper
    po = pyclipper.PyclipperOffset()
    po.AddPath([(int(round(x * olcek)), int(round(y * olcek))) for x, y in pts],
               pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    out = po.Execute(d * olcek)
    return [[(x / olcek, y / olcek) for x, y in p] for p in out]


def alan_cevre(pts):
    from shapely.geometry import Polygon
    p = Polygon(pts)
    return p.area, p.length


def bolum1():
    baslik("1. DBNet: türevlenebilir ikilileştirme")
    print("x = P - T; k = 50 (makale); f = sigmoid(kx); dl+/dx = -k(1-f); dl-/dx = k f")
    print("   x      f(k=1)  f(k=50)   dl+/dx(k=1) dl+/dx(k=50)  dl-/dx(k=1) dl-/dx(k=50)")
    for x in (-0.3, -0.1, -0.02, 0.0, 0.02, 0.1, 0.3):
        f1 = 1 / (1 + math.exp(-x)); f50 = 1 / (1 + math.exp(-50 * x))
        a1, b1 = db_turev(np.array(x), 1.0); a50, b50 = db_turev(np.array(x), 50.0)
        print(f"{x:6.2f}  {f1:8.4f} {f50:8.4f}   {a1:11.4f} {a50:12.4f}  {b1:11.4f} {b50:12.4f}")
    # autograd ile türev doğrulaması
    x = torch.linspace(-0.5, 0.5, 101, dtype=torch.float64, requires_grad=True)
    k = 50.0
    lp = -torch.log(torch.sigmoid(k * x)); lp.sum().backward(); g_p = x.grad.clone(); x.grad = None
    ln = -torch.log(1 - torch.sigmoid(k * x)); ln.sum().backward(); g_n = x.grad.clone()
    a, b = db_turev(x.detach().numpy(), k)
    print(f"autograd ile fark: dl+ {np.abs(a - g_p.numpy()).max():.2e}, dl- {np.abs(b - g_n.numpy()).max():.2e}")
    # yanlış tahmin bölgesinde büyütme: x<0 için l+ gradyanı ~ -k
    print(f"yanlış bölgede (x=-0.1) |dl+/dx| = {abs(db_turev(np.array(-0.1), 50.0)[0]):.3f} (k=1: "
          f"{abs(db_turev(np.array(-0.1), 1.0)[0]):.3f}); doğru bölgede (x=+0.1) {abs(db_turev(np.array(0.1), 50.0)[0]):.5f}")
    # sert eşik ve DB: 1B kesit, iki yakın metin (P iki tepe, T sınırda yüksek)
    xs = np.linspace(0, 1, 11)
    P = np.array([0.1, 0.8, 0.9, 0.7, 0.55, 0.6, 0.55, 0.8, 0.9, 0.7, 0.1])
    T = np.array([0.5, 0.3, 0.3, 0.35, 0.6, 0.65, 0.6, 0.3, 0.3, 0.35, 0.5])
    B = (P >= T).astype(int); Bd = db_ikili(P, T)
    print("1B kesit, P >= T (uyarlanır eşik)  :", "".join(map(str, B)), "(iki metin ayrı)")
    print("1B kesit, DB > 0.5                 :", "".join(str(int(v > 0.5)) for v in Bd), "| DB değerleri:", np.round(Bd, 3).tolist())
    print("1B kesit, sabit eşik P >= 0.5      :", "".join(str(int(v >= 0.5)) for v in P), "(iki metin birleşir)")
    # çokgen: yay şeklinde (kavisli) metin bandı
    ang = np.deg2rad(np.linspace(200, 340, 15))
    dis = [(150 + 120 * np.cos(a), 150 + 120 * np.sin(a)) for a in ang]
    ic = [(150 + 90 * np.cos(a), 150 + 90 * np.sin(a)) for a in ang[::-1]]
    G = dis + ic
    A, L = alan_cevre(G)
    r, rp = 0.4, 1.5
    D = A * (1 - r ** 2) / L
    Gs = poligon_ofset(G, -D)[0]
    A2, L2 = alan_cevre(Gs)
    Dp = A2 * rp / L2
    Gu = poligon_ofset(Gs, Dp)[0]
    from shapely.geometry import Polygon
    A3 = Polygon(Gu).area
    iou = Polygon(G).intersection(Polygon(Gu)).area / Polygon(G).union(Polygon(Gu)).area
    print(f"kavisli bant: A = {A:.1f}, L = {L:.1f}, D = A(1-r^2)/L = {D:.3f} (r = {r})")
    print(f"küçültülmüş: A' = {A2:.1f}, L' = {L2:.1f}, D' = A' r'/L' = {Dp:.3f} (r' = {rp})")
    print(f"genişletilmiş: A'' = {A3:.1f}; özgün çokgenle IoU = {iou:.4f}")
    en = max(((r2, Polygon(G).intersection(Polygon(poligon_ofset(Gs, A2 * r2 / L2)[0])).area
               / Polygon(G).union(Polygon(poligon_ofset(Gs, A2 * r2 / L2)[0])).area) for r2 in np.arange(1.0, 6.01, 0.25)),
             key=lambda kv: kv[1])
    print(f"bu çokgende IoU'yu en büyük yapan r' = {en[0]:.2f} (IoU {en[1]:.4f}); r' makalede ampirik sabit, küçültmenin tersi değil")
    Ar, Lr = 8000.0, 480.0
    Dr = Ar * (1 - r ** 2) / Lr
    Gr = [(0, 0), (200, 0), (200, 40), (0, 40)]
    Gsr = poligon_ofset(Gr, -Dr)[0]
    Asr, Lsr = alan_cevre(Gsr)
    Dpr = Asr * rp / Lsr
    Aur = Polygon(poligon_ofset(Gsr, Dpr)[0]).area
    print(f"dikdörtgen 200x40: A = {Ar:.0f}, L = {Lr:.0f}, D = {Dr:.3f}; küçülmüş A' = {Asr:.1f}, L' = {Lsr:.1f} "
          f"(A - L D + 4 D^2 = {Ar - Lr * Dr + 4 * Dr ** 2:.1f})")
    print(f"  D' = {Dpr:.3f}; genişletilmiş alan {Aur:.1f} (A' + L' D' + pi D'^2 = {Asr + Lsr * Dpr + math.pi * Dpr ** 2:.1f}); "
          f"özgün alana oran {Aur / Ar:.4f}")
    return dict(G=G, Gs=Gs, Gu=Gu)


# ---------------------------------------------------------------- 2. CTC
def uzat(etiket):
    """l -> l' : boş, l1, boş, l2, ..., boş (boş = 0)."""
    out = [0]
    for c in etiket:
        out += [int(c), 0]
    return out


def lse(a, axis=None):
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze() if axis is not None \
        else float(m.squeeze() + np.log(np.sum(np.exp(a - m))))


def ctc_ileri(logp, etiket):
    """alpha_t(s) log uzayında; logp (T, C) log-olasılık; blank = 0. Dönüş: logalpha (T, S), log p(l|y)."""
    T = logp.shape[0]
    lp = uzat(etiket)
    S = len(lp)
    la = np.full((T, S), NEG)
    la[0, 0] = logp[0, lp[0]]
    if S > 1:
        la[0, 1] = logp[0, lp[1]]
    for t in range(1, T):
        for s in range(S):
            a = la[t - 1, s]
            if s >= 1:
                a = np.logaddexp(a, la[t - 1, s - 1])
            if s >= 2 and lp[s] != 0 and lp[s] != lp[s - 2]:
                a = np.logaddexp(a, la[t - 1, s - 2])
            la[t, s] = a + logp[t, lp[s]]
    toplam = la[T - 1, S - 1] if S == 1 else np.logaddexp(la[T - 1, S - 1], la[T - 1, S - 2])
    return la, float(toplam)


def ctc_geri(logp, etiket):
    """beta_t(s): t anındaki yayımı içeren geri değişken (Graves 2006 gösterimi)."""
    T = logp.shape[0]
    lp = uzat(etiket)
    S = len(lp)
    lb = np.full((T, S), NEG)
    lb[T - 1, S - 1] = logp[T - 1, lp[S - 1]]
    if S > 1:
        lb[T - 1, S - 2] = logp[T - 1, lp[S - 2]]
    for t in range(T - 2, -1, -1):
        for s in range(S):
            b = lb[t + 1, s]
            if s + 1 < S:
                b = np.logaddexp(b, lb[t + 1, s + 1])
            if s + 2 < S and lp[s] != 0 and lp[s] != lp[s + 2]:
                b = np.logaddexp(b, lb[t + 1, s + 2])
            lb[t, s] = b + logp[t, lp[s]]
    return lb


def ctc_kayip_grad(logits, etiket):
    """-log p(l|x) ve logits üzerinden gradyan: y - (1 / (p y)) sum_{s: l'_s = k} alpha beta."""
    logits = np.asarray(logits, dtype=np.float64)
    logp = logits - np.array([lse(r) for r in logits])[:, None]
    la, lpl = ctc_ileri(logp, etiket)
    lb = ctc_geri(logp, etiket)
    lp = uzat(etiket)
    T, C = logp.shape
    g = np.exp(logp).copy()
    for k in range(C):
        idx = [s for s, c in enumerate(lp) if c == k]
        if idx:
            sl = np.array([lse(la[t, idx] + lb[t, idx]) for t in range(T)])
            g[:, k] -= np.exp(sl - lpl - logp[:, k])
    return -lpl, g


def yol_birlestir(yol):
    """B: önce tekrarları sil, sonra boşları sil."""
    cikti, onceki = [], None
    for c in yol:
        if c != onceki and c != 0:
            cikti.append(c)
        onceki = c
    return tuple(cikti)


def kaba_kuvvet(logp, etiket):
    """Denklem (1): B(pi) = l olan bütün yolların olasılık toplamı; C^T yol."""
    T, C = logp.shape
    top, sayi = 0.0, 0
    for yol in itertools.product(range(C), repeat=T):
        if yol_birlestir(yol) == tuple(etiket):
            sayi += 1
            top += math.exp(sum(logp[t, c] for t, c in enumerate(yol)))
    return math.log(top), sayi


def bolum2():
    baslik("2. CTC ileri-geri algoritması")
    rng = np.random.default_rng(37)
    # elle örnek: l = "ab" (sınıf 1 = a, 2 = b), T = 3
    Y = np.array([[0.2, 0.6, 0.2], [0.3, 0.4, 0.3], [0.1, 0.3, 0.6]])
    la, lpl = ctc_ileri(np.log(Y), [1, 2])
    print("elle örnek: etiket 'ab', l' = [-, a, -, b, -], T = 3")
    print("alpha_t(s) (olasılık uzayı), satır t, sütun s:")
    print(np.round(np.exp(la), 4))
    print(f"p(l|y) = alpha_3(5) + alpha_3(4) = {math.exp(lpl):.4f}; kaba kuvvet: "
          f"{math.exp(kaba_kuvvet(np.log(Y), [1, 2])[0]):.4f} ({kaba_kuvvet(np.log(Y), [1, 2])[1]} yol)")
    # kaba kuvvet ile karşılaştırma
    for T, C, et in [(5, 3, [1, 2]), (5, 3, [1, 1]), (6, 3, [2, 1, 2]), (4, 4, [3, 1, 3])]:
        lg = rng.normal(size=(T, C))
        lp_ = lg - np.array([lse(r) for r in lg])[:, None]
        _, ileri = ctc_ileri(lp_, et)
        kk, sayi = kaba_kuvvet(lp_, et)
        print(f"T={T} C={C} l={et}: ileri {ileri:.10f}  kaba kuvvet {kk:.10f}  yol sayısı {sayi}  fark {abs(ileri - kk):.1e}")
    # torch.nn.CTCLoss ile karşılaştırma (float64), tekrarlı etiket dahil
    en_fark_k, en_fark_g, n = 0.0, 0.0, 0
    for T, C, et in [(12, 6, [1, 2, 3]), (12, 6, [1, 1, 2, 3, 3]), (20, 30, list(range(1, 11))),
                     (9, 4, [2, 2, 2]), (15, 8, [5]), (7, 5, [1, 2, 1, 2])]:
        lg = rng.normal(size=(T, C)) * 2.0
        kay, g = ctc_kayip_grad(lg, et)
        x = torch.tensor(lg, dtype=torch.float64, requires_grad=True)
        lpt = F.log_softmax(x, dim=1).unsqueeze(1)
        kt = F.ctc_loss(lpt, torch.tensor([et]), torch.tensor([T]), torch.tensor([len(et)]),
                        blank=0, reduction="sum")
        kt.backward()
        en_fark_k = max(en_fark_k, abs(kt.item() - kay))
        en_fark_g = max(en_fark_g, np.abs(x.grad.numpy() - g).max())
        n += 1
    print(f"torch.nn.CTCLoss ile {n} durum: en büyük kayıp farkı {en_fark_k:.2e}, en büyük gradyan farkı {en_fark_g:.2e}")
    # sığmayan durum: T < |l| + tekrar sayısı
    lg = rng.normal(size=(4, 5))
    lpn = lg - np.array([lse(r) for r in lg])[:, None]
    print(f"T=4 (etiket [1,1,2] için en az gereken), log p = {ctc_ileri(lpn, [1, 1, 2])[1]:.4f}: tek yol 1 0 1 2")
    lg = rng.normal(size=(3, 5))
    lpn = lg - np.array([lse(r) for r in lg])[:, None]
    print(f"T=3, etiket [1,1,2] (en az 4 gerekir): log p = {ctc_ileri(lpn, [1, 1, 2])[1]:.3e} (yaklaşık -inf); "
          f"torch (sıfır sonsuzluk kapalı): {F.ctc_loss(torch.tensor(lpn).unsqueeze(1), torch.tensor([[1, 1, 2]]), torch.tensor([3]), torch.tensor([3]), reduction='sum').item()}")


# ---------------------------------------------------------------- 3. kod çözme
def acgozlu(logp):
    """Her t için argmax, sonra B."""
    return yol_birlestir(np.argmax(logp, axis=1).tolist())


def isin_arama(logp, genislik=10):
    """Önek ışın araması (log uzayı): her önek için (boşla biten, boşsuz biten) log olasılıkları."""
    T, C = logp.shape
    huzme = {(): (0.0, NEG)}
    for t in range(T):
        yeni = {}

        def ekle(pre, pb, pnb):
            ob, onb = yeni.get(pre, (NEG, NEG))
            yeni[pre] = (np.logaddexp(ob, pb), np.logaddexp(onb, pnb))

        for pre, (pb, pnb) in huzme.items():
            top = np.logaddexp(pb, pnb)
            ekle(pre, top + logp[t, 0], NEG)                      # boş: önek değişmez
            if pre:
                ekle(pre, NEG, pnb + logp[t, pre[-1]])            # son harf tekrarı: önek değişmez
            for c in range(1, C):
                p = logp[t, c]
                if pre and pre[-1] == c:
                    ekle(pre + (c,), NEG, pb + p)                 # tekrar ancak boştan sonra yeni harf
                else:
                    ekle(pre + (c,), NEG, top + p)
        huzme = dict(sorted(yeni.items(), key=lambda kv: -np.logaddexp(*kv[1]))[:genislik])
    en = max(huzme.items(), key=lambda kv: np.logaddexp(*kv[1]))
    return en[0], float(np.logaddexp(*en[1]))


def en_iyi_etiket_kaba(logp):
    """Her etiket dizisinin toplam olasılığı (C^T yol); gerçek en iyi etiket."""
    T, C = logp.shape
    d = {}
    for yol in itertools.product(range(C), repeat=T):
        l = yol_birlestir(yol)
        d[l] = d.get(l, 0.0) + math.exp(sum(logp[t, c] for t, c in enumerate(yol)))
    return max(d.items(), key=lambda kv: kv[1])


def bolum3():
    baslik("3. CTC kod çözme: açgözlü ve ışın araması")
    y = np.log(np.array([[0.6, 0.4], [0.6, 0.4]]))
    print("T=2, {boş, a}: y_t = (0.6, 0.4)")
    print(f"açgözlü: {acgozlu(y)} (yol olasılığı 0.36); p('') = 0.36; p('a') = 0.16 + 0.24 + 0.24 = 0.64")
    print(f"ışın araması (genişlik 4): {isin_arama(y, 4)[0]}, p = {math.exp(isin_arama(y, 4)[1]):.2f}")
    rng = np.random.default_rng(5)
    n, ag_yanlis, ik_yanlis, ik1_yanlis = 300, 0, 0, 0
    for _ in range(n):
        lg = rng.normal(size=(7, 4)) * 0.8
        lp_ = lg - np.array([lse(r) for r in lg])[:, None]
        en, _p = en_iyi_etiket_kaba(lp_)
        ag_yanlis += acgozlu(lp_) != en
        ik_yanlis += isin_arama(lp_, 16)[0] != en
        ik1_yanlis += isin_arama(lp_, 1)[0] != en
    print(f"rastgele T=7, C=4, {n} deneme: gerçek en iyi etiketten ayrılan: açgözlü {ag_yanlis}, "
          f"ışın(genişlik 16) {ik_yanlis}, ışın(genişlik 1) {ik1_yanlis}")


# ---------------------------------------------------------------- 4. CER / WER
def duzenleme(a, b):
    """Levenshtein uzaklığı (ikame, silme, ekleme maliyeti 1); a, b dizgi ya da liste."""
    D = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int64)
    D[:, 0] = np.arange(len(a) + 1)
    D[0, :] = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return int(D[-1, -1])


def cer(ref, hip):
    return duzenleme(ref, hip) / max(len(ref), 1)


def wer(ref, hip):
    r, h = ref.split(), hip.split()
    return duzenleme(r, h) / max(len(r), 1)


def tr_kucuk(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def tr_buyuk(s):
    return s.replace("i", "İ").replace("ı", "I").upper()


def bolum4():
    baslik("4. Düzenleme uzaklığı, CER, WER; Türkçe tuzakları")

    @lru_cache(None)
    def ozyinelemeli(a, b):
        if not a:
            return len(b)
        if not b:
            return len(a)
        return min(ozyinelemeli(a[1:], b) + 1, ozyinelemeli(a, b[1:]) + 1,
                   ozyinelemeli(a[1:], b[1:]) + (a[0] != b[0]))

    rng = np.random.default_rng(1)
    harf = "abcçdğıiöşü"
    uyum = 0
    for _ in range(300):
        a = "".join(rng.choice(list(harf), rng.integers(0, 9)))
        b = "".join(rng.choice(list(harf), rng.integers(0, 9)))
        uyum += duzenleme(a, b) == ozyinelemeli(a, b)
    print(f"özyinelemeli tanımla uyum: {uyum}/300; kitten -> sitting = {duzenleme('kitten', 'sitting')}")
    ref = "kapıyı açık bırakma"
    for hip in ["kapiyi acik birakma", "kapıyı açık bırakma", "kapıyı açık", "kapıyı açık bırakma lütfen tekrar tekrar"]:
        print(f"CER {cer(ref, hip):.4f}  WER {wer(ref, hip):.4f}  | {hip}")
    print("Büyük-küçük harf:")
    for s in ["ISPARTA", "İSTANBUL", "ışık", "iğne"]:
        print(f"  {s}: lower() = {s.lower()!r} ({len(s.lower())} kod noktası), tr_kucuk = {tr_kucuk(s)!r}; "
              f"upper() = {s.upper()!r}, tr_buyuk = {tr_buyuk(s)!r}")
    ref = tr_kucuk("IŞIK İSTANBUL")
    naif = "IŞIK İSTANBUL".lower()
    print(f"  CER(tr_kucuk, lower) = {cer(ref, naif):.4f} ({duzenleme(ref, naif)} işlem / {len(ref)}); "
          f"CER(lower, tr_kucuk) ters yönde: {cer(naif, ref):.4f}")
    s = "çağrı şüphe"
    nfc, nfd = unicodedata.normalize("NFC", s), unicodedata.normalize("NFD", s)
    print(f"  NFC uzunluk {len(nfc)}, NFD uzunluk {len(nfd)}; görünüşte aynı: CER(NFC, NFD) = {cer(nfc, nfd):.4f}; "
          f"normalize sonrası {cer(nfc, unicodedata.normalize('NFC', nfd)):.4f}")
    print(f"  katla (ç ğ ı ö ş ü -> c g i o s u): {fold('çağrı şüphe İSTANBUL')!r}; "
          f"CER(özgün, katlanmış) = {cer('çağrı şüphe', fold('çağrı şüphe')):.4f}")


def fold(s):
    """Türkçe harfleri ASCII karşılığına katlar (sözlükte olmayan harflerin en iyi durumu)."""
    tablo = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return s.translate(tablo)


# ---------------------------------------------------------------- 5. PP-OCR sözlüğü
TR_HARF = "çğıİöşüÇĞÖŞÜ"
SOZ_A = ("çocuk güneş ağaç şişe ışık öğrenci bütün yağmur çiçek sürü gözlük kuş dağ ölçü sığır "
         "ağız yıldız söz küçük büyük çalışma düşünce şehir köprü ömür önce sonra kapı pencere "
         "masa sandalye kitap defter kalem yazı okul öğretmen bahçe deniz göl nehir orman yol "
         "araba otobüs tren uçak gemi hava sıcak soğuk güzel çirkin hızlı yavaş çabuk geç erken "
         "akşam sabah gece gündüz hafta ay yıl saat dakika çay kahve süt ekmek peynir zeytin "
         "yumurta balık et sebze meyve elma armut üzüm kiraz şeker tuz biber çorba pilav").split()
SOZ_B = ("kırmızı yeşil mavi sarı turuncu mor beyaz siyah gri pembe yağış rüzgâr fırtına kar buz "
         "çarşı pazar mağaza bakkal kasap fırın eczane hastane doktor hemşire öğle ikindi bayram "
         "bilgisayar telefon ekran klavye fare yazıcı çözüm sağlık güvenlik uğur çağrı ışın öğüt "
         "şoför yolcu bilet peron durak köy kasaba ilçe iğne çuval düğme şapka çorap gömlek").split()


def render(metin, font_yol, boyut, h=32, w=320, ters=False, rng=None, parlaklik=True):
    """Gri tonlu (h, w) satır görüntüsü; metin soldan 4 piksel içeride, dikey ortalı."""
    rng = rng or np.random.default_rng(0)
    font = ImageFont.truetype(str(font_yol), boyut)
    asc, desc = font.getmetrics()
    arka = int(rng.integers(190, 256)) if parlaklik else 255
    on = int(rng.integers(0, 70)) if parlaklik else 0
    im = Image.new("L", (w, h), arka)
    d = ImageDraw.Draw(im)
    y0 = (h - (asc + desc)) // 2 + int(rng.integers(-1, 2))
    d.text((4 + int(rng.integers(0, 4)), y0), metin, font=font, fill=on)
    if ters:
        im = im.rotate(180)
    return im


FONT_EGITIM = ["arial.ttf", "arialbd.ttf", "calibri.ttf", "times.ttf", "segoeui.ttf", "georgia.ttf",
               "trebuc.ttf", "cambriab.ttf", "ariali.ttf"]
FONT_TEST_GORULMEMIS = ["tahoma.ttf", "verdana.ttf"]
ALFABE = [""] + list(" 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz") + list(TR_HARF.replace("İ", "") + "İ")
A2I = {c: i for i, c in enumerate(ALFABE) if c}
C_SAYI = len(ALFABE)


def bozulma(im, rng, guc):
    """Bulanıklık, gürültü, küçük dönme ile kamera bozulması (guc 0..1)."""
    if guc > 0:
        im = im.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0, 1.3 * guc))))
        a = np.asarray(im, dtype=np.float32) + rng.normal(0, 22 * guc, size=(im.size[1], im.size[0]))
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return im


def plaka_metni(rng):
    il = int(rng.integers(1, 82))
    harf = "".join(rng.choice(list("ABCDEFGHJKLMNPRSTUVYZ"), int(rng.integers(1, 4))))
    say = "".join(rng.choice(list("0123456789"), int(rng.integers(2, 5))))
    return f"{il:02d} {harf} {say}"


def metin_uret(rng, sozluk):
    r = rng.random()
    if r < 0.6:
        s = " ".join(rng.choice(sozluk, int(rng.integers(1, 4))))
        m = rng.random()
        s = tr_buyuk(s) if m < 0.25 else (s.capitalize() if m < 0.5 else s)
    elif r < 0.85:
        s = "".join(rng.choice(list(A2I), int(rng.integers(3, 16)))).strip() or "a"
    else:
        s = plaka_metni(rng)
    return s[:20]


def veri_uret(n, sozluk, fontlar, tohum, guc=0.5, w=320):
    rng = np.random.default_rng(tohum)
    X = np.zeros((n, 32, w), dtype=np.uint8)
    Y = []
    for i in range(n):
        s = metin_uret(rng, sozluk)
        f = FONT_D / fontlar[int(rng.integers(len(fontlar)))]
        im = render(s, f, int(rng.integers(21, 26)), w=w, rng=rng)
        X[i] = np.asarray(bozulma(im, rng, float(rng.uniform(0, guc))))
        Y.append(s)
    return X, Y


class CRNN(nn.Module):
    """CNN (yükseklik 32 -> 1) + çift yönlü LSTM + doğrusal; T = W / 4 (CRNN, Şekil 1)."""

    def __init__(self, c, gizli=128):
        super().__init__()

        def blok(i, o):
            return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

        self.cnn = nn.Sequential(*blok(1, 64), nn.MaxPool2d(2, 2), *blok(64, 128), nn.MaxPool2d(2, 2),
                                 *blok(128, 256), *blok(256, 256), nn.MaxPool2d((2, 1), (2, 1)),
                                 *blok(256, 256), nn.MaxPool2d((4, 1), (4, 1)))
        self.rnn = nn.LSTM(256, gizli, num_layers=2, bidirectional=True, batch_first=True)
        self.cikis = nn.Linear(2 * gizli, c)

    def forward(self, x):
        f = self.cnn(x).squeeze(2).transpose(1, 2)        # (B, T, 256)
        f, _ = self.rnn(f)
        return self.cikis(f)                               # (B, T, C) logit


def cozuldu(idx):
    return "".join(ALFABE[i] for i in idx)


def tahmin(model, X, batch=256):
    """(N, T, C) log-olasılık (numpy)."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = torch.tensor(X[i:i + batch], dtype=torch.float32, device=DEV).unsqueeze(1) / 255.0
            out.append(F.log_softmax(model((x - 0.5) / 0.5).float(), dim=2).cpu().numpy())
    return np.concatenate(out)


def egit(adim=3500, tohum=37):
    torch.manual_seed(tohum)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    Xtr, Ytr = veri_uret(24000, SOZ_A, FONT_EGITIM, tohum, guc=1.0)
    model = CRNN(C_SAYI).to(DEV)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"CRNN parametre: {n_par:,}; eğitim {len(Xtr)} satır, yazı tipleri: {len(FONT_EGITIM)}; T = {320 // 4}; sınıf sayısı {C_SAYI}")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=adim, pct_start=0.15)
    rng = np.random.default_rng(tohum)
    Xg = torch.tensor(Xtr, device=DEV)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    for adim_i in range(adim):
        model.train()
        idx = rng.integers(0, len(Xtr), 64)
        x = Xg[idx].float().unsqueeze(1) / 255.0
        x = x + torch.randn_like(x) * 0.03 * float(rng.random())
        hedef = [[A2I[c] for c in Ytr[i]] for i in idx]
        flat = torch.tensor([c for h in hedef for c in h], dtype=torch.long)
        uz = torch.tensor([len(h) for h in hedef], dtype=torch.long)
        lg = model((x - 0.5) / 0.5)
        lp = F.log_softmax(lg, dim=2).transpose(0, 1).cpu()      # CPU'da CTC: belirlenimci geri geçiş
        kayip = ctc(lp, flat, torch.full((64,), lg.shape[1], dtype=torch.long), uz)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sch.step()
        if adim_i % 500 == 0 or adim_i == adim - 1:
            print(f"  adım {adim_i:4d}  CTC kayıp {kayip.item():.4f}")
    return model


def test_cizgileri(fontlar, tohum, n=60, guc=0.2):
    """Görülmemiş sözcüklerle (SOZ_B) test satırları: küçük, Başlık ya da BÜYÜK harf."""
    rng = np.random.default_rng(tohum)
    X, Y = [], []
    for i in range(n):
        s = " ".join(rng.choice(SOZ_B, int(rng.integers(1, 3))))
        m = i % 3
        s = tr_buyuk(s) if m == 0 else (s.capitalize() if m == 1 else s)
        s = s[:20]
        f = FONT_D / fontlar[i % len(fontlar)]
        im = bozulma(render(s, f, 24, rng=rng), rng, guc)
        X.append(np.asarray(im)); Y.append(s)
    return np.stack(X), Y


def rapid_oku(motor, im_gri, cls=True):
    """RapidOCR: 2x büyütme + 24 piksel beyaz kenar; satırları soldan sağa birleştir."""
    im = Image.fromarray(im_gri).resize((im_gri.shape[1] * 2, im_gri.shape[0] * 2), Image.BICUBIC)
    zemin = Image.new("L", (im.size[0] + 48, im.size[1] + 48), 255)
    zemin.paste(im, (24, 24))
    arr = np.asarray(zemin.convert("RGB"))[:, :, ::-1]
    sonuc, sure_ = motor(arr, use_cls=cls)
    if not sonuc:
        return "", sure_
    parca = sorted(sonuc, key=lambda r: min(p[0] for p in r[0]))
    return " ".join(" ".join(r[1] for r in parca).split()), sure_


def bolum5():
    baslik("5. PP-OCR sözlüğü ve Türkçe harf denetimi")
    import onnxruntime as ort
    import rapidocr_onnxruntime as ro
    yol = Path(ro.__file__).parent / "models"
    oturum = ort.InferenceSession(str(yol / "ch_PP-OCRv4_rec_infer.onnx"))
    sozluk = oturum.get_modelmeta().custom_metadata_map["character"].split("\n")
    print(f"rapidocr-onnxruntime {ro.__file__ and __import__('importlib.metadata', fromlist=['version']).version('rapidocr-onnxruntime')}; "
          f"modeller: {sorted(p.name for p in yol.glob('*.onnx'))}")
    cikis = oturum.get_outputs()[0].shape
    print(f"tanıyıcı çıktı şekli: {cikis} -> sözlük {len(sozluk)} simge + boş + boşluk = {cikis[-1]}")
    var = {c: (c in sozluk) for c in TR_HARF + "ıİ"}
    print("Türkçe harf sözlükte mi:", " ".join(f"{c}:{'var' if v else 'YOK'}" for c, v in sorted(var.items())))
    print(f"ASCII Latin harf (A-Z a-z) sözlükte: {sum(c in sozluk for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')}/52")
    return oturum, sozluk


def cer_ortalama(ref, hip):
    """Toplam düzenleme / toplam referans uzunluğu (mikro ortalama)."""
    return sum(duzenleme(r, h) for r, h in zip(ref, hip)) / sum(len(r) for r in ref)


def bolum6_7(model):
    from rapidocr_onnxruntime import RapidOCR
    baslik("6. Kendi CRNN + CTC tanıyıcımız ve RapidOCR (PP-OCRv4): CER")
    motor = RapidOCR()
    sonuc = {}
    for ad, fontlar in [("görülmemiş yazı tipi (tahoma, verdana)", FONT_TEST_GORULMEMIS),
                        ("görülen yazı tipi (arial, calibri, times)", ["arial.ttf", "calibri.ttf", "times.ttf"])]:
        X, Y = test_cizgileri(fontlar, 1234 if "görülmemiş" in ad else 4321)
        lp = tahmin(model, X)
        ag = ["".join(ALFABE[i] for i in acgozlu(l)) for l in lp]
        ik = ["".join(ALFABE[i] for i in isin_arama(l, 8)[0]) for l in lp]
        rp, sur = [], 0.0
        for im in X:
            m, s_ = rapid_oku(motor, im)
            rp.append(m); sur += sum(s_) if s_ else 0.0
        kat = [fold(r) for r in Y]
        print(f"[{ad}] {len(Y)} satır, {sum(map(len, Y))} karakter")
        print(f"  CRNN açgözlü   CER {cer_ortalama(Y, ag):.4f}  satır doğruluğu {np.mean([a == b for a, b in zip(Y, ag)]):.3f}")
        print(f"  CRNN ışın(8)   CER {cer_ortalama(Y, ik):.4f}  satır doğruluğu {np.mean([a == b for a, b in zip(Y, ik)]):.3f}")
        print(f"  RapidOCR       CER {cer_ortalama(Y, rp):.4f}  satır doğruluğu {np.mean([a == b for a, b in zip(Y, rp)]):.3f}")
        print(f"  RapidOCR, ASCII'ye katlanmış referansla CER {cer_ortalama(kat, rp):.4f} (sözlük tavanı)")
        harf_sayi = {c: sum(r.count(c) for r in Y) for c in "çğıİöşüÇĞÖŞÜ"}
        tr_toplam = sum(harf_sayi.values())
        print(f"  referansta Türkçe harf (ç ğ ı İ ö ş ü ve büyükleri): {tr_toplam} adet")
        print(f"  WER: CRNN {np.mean([wer(a, b) for a, b in zip(Y, ag)]):.4f}  RapidOCR {np.mean([wer(a, b) for a, b in zip(Y, rp)]):.4f}")
        sonuc[ad] = (Y, ag, rp)
    Y, ag, rp = sonuc["görülmemiş yazı tipi (tahoma, verdana)"]
    print("örnek satırlar (referans | CRNN | RapidOCR):")
    for i in (0, 1, 2, 4, 7, 10):
        print(f"  {Y[i]!r} | {ag[i]!r} | {rp[i]!r}")
    # tür bazlı hata: sözlükte olmayan Türkçe harfler RapidOCR'da neye dönüşüyor
    donus = {}
    for r, h in zip(Y, rp):
        if len(r) == len(h):
            for a, b in zip(r, h):
                if a in TR_HARF and a != b:
                    donus[(a, b)] = donus.get((a, b), 0) + 1
    print("RapidOCR eşit uzunlukta satırlarda Türkçe harf dönüşümleri (en sık):",
          sorted(donus.items(), key=lambda kv: -kv[1])[:8])
    # 7. yön sınıflandırıcısı
    baslik("7. Yön sınıflandırıcısı (180 derece dönmüş, tek kelimelik satırlar)")
    rng = np.random.default_rng(99)
    X, Y = [], []
    for i in range(30):
        s = str(rng.choice(SOZ_B))   # tek kelime: 180 derece dönmüş satırda okuma sırası da ters döner
        X.append(np.asarray(render(s, FONT_D / "tahoma.ttf", 24, rng=rng, ters=True))); Y.append(s)
    for cls in (True, False):
        hip = [rapid_oku(motor, im, cls=cls)[0] for im in X]
        print(f"  dönmüş satırlar, sınıflandırıcı {'açık ' if cls else 'kapalı'}: CER {cer_ortalama(Y, hip):.4f}  "
              f"ASCII-katlı CER {cer_ortalama([fold(y) for y in Y], hip):.4f}")
    return motor, sonuc


# ---------------------------------------------------------------- 8. plaka
def etiket_logp(lp, s):
    """log p(s | y) = -CTC kayıp (torch)."""
    hedef = torch.tensor([[A2I[c] for c in s]])
    return -F.ctc_loss(torch.tensor(lp).unsqueeze(1), hedef, torch.tensor([lp.shape[0]]),
                       torch.tensor([len(s)]), blank=0, reduction="sum", zero_infinity=False).item()


def oy_olasilik(lp, kareler):
    """Aday dizgiler: karelerin açgözlü okumaları; skor: sum_f log p(aday | kare f) (CTC ileri)."""
    oku = ["".join(ALFABE[i] for i in acgozlu(lp[f])) for f in kareler]
    aday = list(dict.fromkeys(oku))
    skor = [sum(etiket_logp(lp[f], a) if a else -1e9 for f in kareler) for a in aday]
    return aday[int(np.argmax(skor))]


def oy_cogunluk(lp, kareler):
    oku = ["".join(ALFABE[i] for i in acgozlu(lp[f])) for f in kareler]
    sayac = {}
    for o in oku:
        sayac[o] = sayac.get(o, 0) + 1
    return max(sayac.items(), key=lambda kv: (kv[1], -oku.index(kv[0])))[0]


def bolum8(model):
    baslik("8. Plaka senaryosu: kareler arası oylama")
    rng = np.random.default_rng(2024)
    n_plaka, n_kare, guc = 150, 5, 0.8
    veri = []
    for _ in range(n_plaka):
        s = plaka_metni(rng)
        f = FONT_D / ["arial.ttf", "calibri.ttf", "tahoma.ttf"][int(rng.integers(3))]
        base = render(s, f, 24, rng=rng)
        kareler = np.stack([np.asarray(bozulma(base.rotate(float(rng.uniform(-2, 2)), fillcolor=255), rng, guc))
                            for _ in range(n_kare)])
        veri.append((s, tahmin(model, kareler)))
    ref = [s for s, _ in veri]
    tek = [("".join(ALFABE[i] for i in acgozlu(l)), s) for s, lp in veri for l in lp]
    print(f"{n_plaka} plaka x {n_kare} kare; bozulma gücü {guc}; kare başına rastgele ±2 derece dönme")
    print(f"  tek kare ({len(tek)} okuma)  satır doğruluğu {np.mean([o == s for o, s in tek]):.3f}  "
          f"CER {cer_ortalama([s for _, s in tek], [o for o, _ in tek]):.4f}")
    for ad, fn in (("çoğunluk oyu", oy_cogunluk), ("olasılık oyu", oy_olasilik)):
        hip = [fn(lp, range(n_kare)) for _, lp in veri]
        print(f"  {ad} ({n_kare} kare)  satır doğruluğu {np.mean([a == b for a, b in zip(ref, hip)]):.3f}  "
              f"CER {cer_ortalama(ref, hip):.4f}")
    for k in (1, 2, 3, 5):
        hip = [oy_olasilik(lp, range(k)) for _, lp in veri]
        print(f"  olasılık oyu, ilk {k} kare: satır doğruluğu {np.mean([a == b for a, b in zip(ref, hip)]):.3f}")


# ---------------------------------------------------------------- 9. şekiller
def sekiller(poly, model):
    baslik("9. Şekiller")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.linspace(-0.4, 0.4, 400)
    for k, r in ((1, "tab:blue"), (50, "tab:red")):
        ax[0].plot(x, 1 / (1 + np.exp(-k * x)), color=r, label=f"k={k}")
    ax[0].plot(x, (x >= 0).astype(float), "k--", lw=1, label="sert eşik")
    ax[0].set_xlabel("x = P - T"); ax[0].set_ylabel("ikili harita"); ax[0].legend(); ax[0].set_title("DB: ikilileştirme")
    for k, r in ((1, "tab:blue"), (50, "tab:red")):
        a, b = db_turev(x, k)
        ax[1].plot(x, a, color=r, label=f"dl+/dx, k={k}")
        ax[1].plot(x, b, color=r, ls="--", label=f"dl-/dx, k={k}")
    ax[1].set_xlabel("x = P - T"); ax[1].legend(fontsize=7); ax[1].set_title("DB: kayıp türevi")
    for nm, c, st in (("G", "k", "-"), ("Gs", "tab:blue", "-"), ("Gu", "tab:green", "--")):
        p = np.array(poly[nm] + [poly[nm][0]])
        ax[2].plot(p[:, 0], p[:, 1], color=c, ls=st, label={"G": "özgün", "Gs": "küçültülmüş (r=0,4)", "Gu": "genişletilmiş (r'=1,5)"}[nm])
    ax[2].set_aspect("equal"); ax[2].invert_yaxis(); ax[2].legend(fontsize=7); ax[2].set_title("kavisli metin çokgeni")
    fig.tight_layout(); fig.savefig(CIKTI / "0037_db.png", dpi=110); plt.close(fig)
    # CTC: alpha ızgarası ve çıktı çerçeveleri
    rng = np.random.default_rng(3)
    Xs, Ys = test_cizgileri(FONT_TEST_GORULMEMIS, 1234, n=6)
    lp = tahmin(model, Xs[:1])[0]
    fig, ax = plt.subplots(2, 1, figsize=(13, 5.2), gridspec_kw={"height_ratios": [1, 2]})
    ax[0].imshow(Xs[0], cmap="gray", aspect="auto"); ax[0].set_title(f"girdi: {Ys[0]!r}"); ax[0].axis("off")
    p = np.exp(lp)
    gec = [i for i in range(C_SAYI) if p[:, i].max() > 0.05]
    for i in gec:
        ax[1].plot(p[:, i], label="boş" if i == 0 else ALFABE[i])
    ax[1].set_xlabel("çerçeve t (4 piksel)"); ax[1].set_ylabel("olasılık"); ax[1].legend(ncol=12, fontsize=7)
    ax[1].set_title(f"CTC çıktısı: açgözlü = {cozuldu(acgozlu(lp))!r}")
    fig.tight_layout(); fig.savefig(CIKTI / "0037_ctc_cikti.png", dpi=110); plt.close(fig)
    print("kaydedildi: 0037_db.png, 0037_ctc_cikti.png")


def main():
    print(f"torch {torch.__version__}, cihaz {DEV}, tohum 37")
    poly = bolum1()
    bolum2()
    bolum3()
    bolum4()
    bolum5()
    sure("bölüm 1-5")
    baslik("6a. CRNN eğitimi")
    model = egit()
    sure("eğitim")
    bolum6_7(model)
    bolum8(model)
    sekiller(poly, model)
    sure("toplam")
    if DEV == "cuda":
        print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
