"""Ders 0008 — LightGBM ve CatBoost (lightgbm_catboost).

Bölümler:
  1. Elle örnek: 8 nokta; kesin bölme, 2/3/4/8 kutulu histogram bölmesi; histogram çıkarma
  2. Histogram ve kesin bölme: kutu sayısına göre kazanç kaybı ve süre (NumPy); LightGBM max_bin
  3. Histogram çıkarma hilesi: kardeş = ebeveyn - çocuk; taranan satır sayısı
  4. Yaprak bazlı ve seviye bazlı büyütme (aynı yaprak bütçesi); num_leaves ile aşırı öğrenme
  5. GOSS: (1-a)/b ağırlığı; kazanç tahmininin yanlılığı ve hatası; LightGBM goss
  6. EFB: çatışma çizgesi, açgözlü gruplama, kaydırmalı birleştirme; histogramların geri elde edilmesi
  7. Hedef istatistiği: açgözlü, birini dışarıda bırak, ayrık, sıralı; eğitim-test farkı; CatBoost
  8. Tahmin kayması: CB Teorem 1 benzetimi; aynı veri, bağımsız veri, sıralı boosting
  9. Simetrik ağaç: CatBoost JSON dökümünden tahmini yeniden kurma; bit indeksli çıkarım
 10. Üç kütüphane: yoğun sayısal ve yüksek kardinaliteli kategorik veride karşılaştırma
Kodda B adlı değişken kutu sayısıdır (derste Q). Yalnız CPU, tek iş parçacığı, tohum sabit,
yaklaşık üç dakika. Grafikler PNG (kod/cikti/0008_*.png).
"""
import heapq
import itertools
import json
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy import sparse
from sklearn.datasets import make_friedman1
from sklearn.metrics import log_loss, roc_auc_score

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
BASLA = time.perf_counter()
IS_PARCACIGI = 1                           # tek iş parçacığı: süreler başka yükten az etkilenir
LGB_ORTAK = dict(deterministic=True, force_row_wise=True, num_threads=IS_PARCACIGI,
                 seed=0, verbose=-1)


def sure(f, tekrar=3):
    """f()'yi tekrar kez çalıştır; en kısa süreyi (sn) ve son sonucu döndür."""
    en_iyi, sonuc = np.inf, None
    for _ in range(tekrar):
        t = time.perf_counter()
        sonuc = f()
        en_iyi = min(en_iyi, time.perf_counter() - t)
    return en_iyi, sonuc


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---------------------------------------------------------------- kutulama ve bölme puanı
def kutu_sinirlari(x, B):
    """Eşit frekanslı kutu sınırları (en çok B kutu).

    Farklı değer sayısı B'yi geçmezse her komşu değer çiftinin orta noktası sınırdır
    (kesin bölmeyle aynı adaylar). Geçerse sıralı veride k*n/B (k = 1..B-1) sırasından
    sonra kesilir; sınır iki komşu değerin orta noktasıdır. Eşit değerlerin arası kesilmez.
    """
    xs = np.sort(x)
    u = np.unique(xs)
    if len(u) <= B:
        return (u[:-1] + u[1:]) / 2
    kes = (np.arange(1, B) * len(xs)) // B
    kes = kes[kes > 0]
    farkli = xs[kes - 1] < xs[kes]
    return np.unique((xs[kes - 1][farkli] + xs[kes][farkli]) / 2)


def kutula(X, B, sinirlar=None):
    """Her sütunu kutu numarasına çevir. Kutu k: sinir[k-1] < x <= sinir[k]."""
    if sinirlar is None:
        sinirlar = [kutu_sinirlari(X[:, j], B) for j in range(X.shape[1])]
    Xb = np.column_stack([np.searchsorted(s, X[:, j], side="left")
                          for j, s in enumerate(sinirlar)]).astype(np.int64)
    return Xb, sinirlar


def puan(GL, HL, G, H, lam=0.0):
    """Bölme puanı G_L^2/(H_L+lam) + G_R^2/(H_R+lam) - G^2/(H+lam).

    XGB (7) kazancının ½ ve gamma olmadan hâli. h = 1, lam = 0 iken SSE düşüşüdür.
    """
    GR, HR = G - GL, H - HL
    return GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - G ** 2 / (H + lam)


def kesin_bolme(x, g, h, lam=0.0, min_yaprak=1):
    """Kesin açgözlü bölme (XGB Algoritma 1): sırala, önek toplamı, her farklı değer arası."""
    s = np.argsort(x, kind="stable")
    xs, gs, hs = x[s], g[s], h[s]
    GL, HL = np.cumsum(gs)[:-1], np.cumsum(hs)[:-1]
    nL = np.arange(1, len(x))
    gecerli = (xs[:-1] < xs[1:]) & (nL >= min_yaprak) & (len(x) - nL >= min_yaprak)
    p = np.where(gecerli, puan(GL, HL, gs.sum(), hs.sum(), lam), -np.inf)
    k = int(np.argmax(p))
    return p[k], (xs[k] + xs[k + 1]) / 2


def histogram(xb, g, h, B):
    """Bir öznitelik için kutu başına (sum g, sum h, sayı)."""
    return (np.bincount(xb, weights=g, minlength=B), np.bincount(xb, weights=h, minlength=B),
            np.bincount(xb, minlength=B))


def hist_bolme(Gb, Hb, nb, lam=0.0, min_yaprak=1):
    """Histogram üzerinde en iyi sınır (LGBM Algoritma 1): 'kutu <= k' sola gider."""
    GL, HL, nL = np.cumsum(Gb)[:-1], np.cumsum(Hb)[:-1], np.cumsum(nb)[:-1]
    n = nb.sum()
    gecerli = (nL >= min_yaprak) & (n - nL >= min_yaprak)
    p = np.full(len(GL), -np.inf)
    p[gecerli] = puan(GL[gecerli], HL[gecerli], Gb.sum(), Hb.sum(), lam)
    k = int(np.argmax(p))
    return p[k], k


# ---------------------------------------------------------------- histogramlı ağaç
class HistAgac:
    """Histogramlı regresyon ağacı (Ders 0004 ve 0006'daki ağacın aynısı; bölme araması
    histogram üzerinde). Arayüz: fit(Xb, g, h) / apply / predict.

    buyume="yaprak": her adımda kazancı en büyük yaprağı böl (leaf-wise), max_yaprak'a kadar.
    buyume="seviye": derinlik derinlik, o seviyedeki her yaprağı böl (level-wise).
    Çocuk histogramı: küçük çocuk doğrudan taranır, büyük çocuk = ebeveyn - küçük (cikarma).
    Yaprak değeri Newton adımı -G/(H + lam); kare kayıpta artık ortalaması.
    """

    def __init__(self, B, max_yaprak=31, buyume="yaprak", max_derinlik=None,
                 min_yaprak=20, lam=0.0, cikarma=True, denetle=False):
        self.B, self.max_yaprak, self.buyume = B, max_yaprak, buyume
        self.max_derinlik = max_derinlik if max_derinlik is not None else 10 ** 6
        self.min_yaprak, self.lam, self.cikarma, self.denetle = min_yaprak, lam, cikarma, denetle
        self.taranan = 0                   # doğrudan taranan satır sayısı (histogram kurma maliyeti)
        self.cikarma_hata = 0.0            # denetle=True: çıkarma ile doğrudan histogram farkı

    def _hist(self, idx):
        """(d, B) boyutlu G, H, n histogramları; tek bincount ile."""
        d, B = self.Xb.shape[1], self.B
        kod = (self.Xb[idx] + np.arange(d) * B).ravel()
        G = np.bincount(kod, weights=np.repeat(self.g[idx], d), minlength=d * B).reshape(d, B)
        H = np.bincount(kod, weights=np.repeat(self.h[idx], d), minlength=d * B).reshape(d, B)
        n = np.bincount(kod, minlength=d * B).reshape(d, B)
        self.taranan += len(idx)
        return G, H, n

    def _en_iyi(self, hist):
        G, H, n = hist
        GL, HL, nL = np.cumsum(G, 1)[:, :-1], np.cumsum(H, 1)[:, :-1], np.cumsum(n, 1)[:, :-1]
        Gt, Ht, nt = G[0].sum(), H[0].sum(), n[0].sum()
        gecerli = (nL >= self.min_yaprak) & (nt - nL >= self.min_yaprak)
        p = np.full(GL.shape, -np.inf)
        p[gecerli] = puan(GL[gecerli], HL[gecerli], Gt, Ht, self.lam)
        j, k = np.unravel_index(int(np.argmax(p)), p.shape)
        return p[j, k], int(j), int(k)

    def _dugum(self, idx, derinlik, hist):
        no = len(self.ozn)
        self.ozn.append(-1); self.esik.append(-1); self.sol.append(-1); self.sag.append(-1)
        self.deger.append(-self.g[idx].sum() / (self.h[idx].sum() + self.lam))
        self.derin.append(derinlik)
        bilgi = {"no": no, "idx": idx, "derinlik": derinlik, "hist": hist}
        bilgi["puan"], bilgi["j"], bilgi["k"] = self._en_iyi(hist)
        return bilgi

    def _bol(self, d):
        """Düğümü böl; iki çocuk düğümü döndür."""
        idx, j, k = d["idx"], d["j"], d["k"]
        sol_mu = self.Xb[idx, j] <= k
        iL, iR = idx[sol_mu], idx[~sol_mu]
        kucuk, buyuk = (iL, iR) if len(iL) <= len(iR) else (iR, iL)
        hk = self._hist(kucuk)
        if self.cikarma:
            hb = tuple(a - b for a, b in zip(d["hist"], hk))      # kardeş = ebeveyn - çocuk
            if self.denetle:
                taranan = self.taranan
                hd = self._hist(buyuk)
                self.taranan = taranan                            # denetim maliyeti sayılmaz
                self.cikarma_hata = max(self.cikarma_hata,
                                        max(np.abs(a - b).max() for a, b in zip(hb, hd)))
        else:
            hb = self._hist(buyuk)
        hL, hR = (hk, hb) if len(iL) <= len(iR) else (hb, hk)
        cL = self._dugum(iL, d["derinlik"] + 1, hL)
        cR = self._dugum(iR, d["derinlik"] + 1, hR)
        no = d["no"]
        self.ozn[no], self.esik[no], self.sol[no], self.sag[no] = j, k, cL["no"], cR["no"]
        self.kazanc_toplam += d["puan"]
        return cL, cR

    def fit(self, Xb, g, h):
        self.Xb, self.g, self.h = Xb, g, h
        self.ozn, self.esik, self.sol, self.sag, self.deger, self.derin = [], [], [], [], [], []
        self.kazanc_toplam = 0.0
        idx = np.arange(len(g))
        kok = self._dugum(idx, 0, self._hist(idx))
        yaprak_sayisi = 1
        if self.buyume == "yaprak":
            yigin = [(-kok["puan"], kok["no"], kok)]
            while yigin and yaprak_sayisi < self.max_yaprak:
                p, _, d = heapq.heappop(yigin)
                if -p <= 0 or d["derinlik"] >= self.max_derinlik:
                    continue
                for c in self._bol(d):
                    heapq.heappush(yigin, (-c["puan"], c["no"], c))
                yaprak_sayisi += 1
        else:
            seviye = [kok]
            while seviye and seviye[0]["derinlik"] < self.max_derinlik:
                sonraki = []
                for d in seviye:
                    if d["puan"] > 0 and yaprak_sayisi < self.max_yaprak:
                        sonraki.extend(self._bol(d))
                        yaprak_sayisi += 1
                seviye = sonraki
        self.yaprak_sayisi = yaprak_sayisi
        self.ozn, self.esik = np.array(self.ozn), np.array(self.esik)
        self.sol, self.sag, self.deger = np.array(self.sol), np.array(self.sag), np.array(self.deger)
        del self.Xb, self.g, self.h
        return self

    def apply(self, Xb):
        dugum = np.zeros(len(Xb), dtype=np.int64)
        while True:
            ic = self.ozn[dugum] >= 0
            if not ic.any():
                return dugum
            d = dugum[ic]
            sola = Xb[np.flatnonzero(ic), self.ozn[d]] <= self.esik[d]
            dugum[ic] = np.where(sola, self.sol[d], self.sag[d])

    def predict(self, Xb):
        return self.deger[self.apply(Xb)]

    def derinlik(self):
        return int(max(self.derin))


def hist_boost(Xb, y, Xb_test, y_test, M, eta, **agac):
    """Kare kayıplı gradient boosting (Ders 0006): g = F - y, h = 1, F0 = ortalama."""
    F, Ft = np.full(len(y), y.mean()), np.full(len(y_test), y.mean())
    h = np.ones(len(y))
    for _ in range(M):
        t = HistAgac(**agac).fit(Xb, F - y, h)
        F += eta * t.predict(Xb)
        Ft += eta * t.predict(Xb_test)
    return rmse(F, y), rmse(Ft, y_test)


# ======================================================================== 1. Elle örnek
print("=== 1. Elle örnek: 8 nokta, g = (-3, -2, -3, 2, 1, 2, 1, 2), h = 1, lambda = 0 ===")
x_el = np.arange(1, 9, dtype=float)
g_el = np.array([-3, -2, -3, 2, 1, 2, 1, 2], dtype=float)
h_el = np.ones(8)
GL = np.cumsum(g_el)[:-1]
nL = np.arange(1, 8)
p_el = puan(GL, nL.astype(float), g_el.sum(), 8.0)
for k in range(7):
    print(f"  sınır {k + 1.5:.1f}: G_L = {GL[k]:+.0f}, n_L = {nL[k]}, puan = {p_el[k]:.4f}")
pk, ek = kesin_bolme(x_el, g_el, h_el)
print(f"kesin bölme: eşik = {ek}, puan = {pk:.4f}")
for B in (2, 3, 4, 8):
    s = kutu_sinirlari(x_el, B)
    xb = np.searchsorted(s, x_el, side="left")
    ph, kh = hist_bolme(*histogram(xb, g_el, h_el, len(s) + 1))
    print(f"  Q = {B}: sınırlar = {s}, en iyi eşik = {s[kh]}, puan = {ph:.4f}, "
          f"kayıp = {pk - ph:.4f} ({(pk - ph) / pk:.1%})")
x2_el = np.array([0, 1, 1, 0, 1, 0, 0, 1])              # ikinci öznitelik: çocuğu belirler
xb4 = np.searchsorted(kutu_sinirlari(x_el, 4), x_el, side="left")
Gp = np.bincount(xb4, weights=g_el, minlength=4)
GLc = np.bincount(xb4[x2_el == 0], weights=g_el[x2_el == 0], minlength=4)
GRd = np.bincount(xb4[x2_el == 1], weights=g_el[x2_el == 1], minlength=4)
print(f"histogram çıkarma (Q = 4): ebeveyn G = {Gp}, sol çocuk G = {GLc}, "
      f"ebeveyn - sol = {Gp - GLc}, sağ (doğrudan) = {GRd}")

# ======================================================================== 2. Histogram ve kesin
print("\n=== 2. Histogram ve kesin bölme: make_friedman1, N = 50000, d = 10 ===")
X2, y2 = make_friedman1(n_samples=50_000, n_features=10, noise=1.0, random_state=0)
g2 = y2.mean() - y2                                      # F0 = ortalama, g = F0 - y
h2 = np.ones_like(g2)
kesin = [kesin_bolme(X2[:, j], g2, h2) for j in range(10)]
j_kesin = int(np.argmax([k[0] for k in kesin]))
p_kesin = kesin[j_kesin][0]
t_kesin, _ = sure(lambda: [kesin_bolme(X2[:, j], g2, h2) for j in range(10)])
print(f"kesin: öznitelik {j_kesin}, eşik {kesin[j_kesin][1]:.5f}, puan {p_kesin:.3f}, "
      f"süre {1000 * t_kesin:.1f} ms (10 öznitelik, sıralama dahil)")
B_list = [2, 4, 8, 16, 32, 64, 128, 255]
kayip_B, sure_B = [], []
for B in B_list:
    Xb2, _ = kutula(X2, B)
    hist = [hist_bolme(*histogram(Xb2[:, j], g2, h2, B)) for j in range(10)]
    ph = [p for p, _ in hist]
    j_h = int(np.argmax(ph))
    assert all(ph[j] <= kesin[j][0] + 1e-9 for j in range(10))      # aday alt kümesi: <= kesin
    t_h, _ = sure(lambda: [histogram(Xb2[:, j], g2, h2, B) for j in range(10)])
    kayip_B.append((p_kesin - ph[j_h]) / p_kesin)
    sure_B.append(t_h)
    print(f"  Q = {B:3d}: öznitelik {j_h}, puan {ph[j_h]:.3f}, göreli kayıp {kayip_B[-1]:.2e}, "
          f"histogram süresi {1000 * t_h:.1f} ms")
print(f"eşik: Q = 255'te göreli kayıp < 1e-3 -> {'geçti' if kayip_B[-1] < 1e-3 else 'KALDI'}")
print("her B'de histogram puanı <= kesin puan (assert): geçti")

Xtr2, Xte2, ytr2, yte2 = X2[:40_000], X2[40_000:], y2[:40_000], y2[40_000:]
lgb_bin = []
for mb in (4, 16, 63, 255, 1023):
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, max_bin=mb,
                          **LGB_ORTAK)
    t, _ = sure(lambda: m.fit(Xtr2, ytr2), tekrar=1)
    lgb_bin.append((mb, rmse(m.predict(Xte2), yte2), t))
    print(f"  LightGBM max_bin = {mb:4d}: test RMSE = {lgb_bin[-1][1]:.4f}, eğitim {t:.2f} sn")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].loglog(B_list, kayip_B, "o-", color="C0")
ax[0].set_xlabel("kutu sayısı Q")
ax[0].set_ylabel("kök bölmede göreli kazanç kaybı")
ax[0].set_title("Histogram bölmesi ve kesin bölme")
ax[0].grid(alpha=.3, which="both")
mb_, r_, t_ = zip(*lgb_bin)
ax[1].semilogx(mb_, r_, "o-", color="C1", label="test RMSE")
ax[1].set_xlabel("LightGBM max_bin")
ax[1].set_ylabel("test RMSE")
ax2 = ax[1].twinx()
ax2.semilogx(mb_, t_, "s--", color="C2", label="eğitim süresi (sn)")
ax2.set_ylabel("eğitim süresi (sn)")
ax[1].set_title("max_bin: doğruluk ve süre")
ax[1].legend(loc="center right"); ax2.legend(loc="upper right")
fig.tight_layout()
fig.savefig(CIKTI / "0008_kutu_sayisi.png", dpi=130)
plt.close(fig)

# ======================================================================== 3. Histogram çıkarma
print("\n=== 3. Histogram çıkarma: aynı veri, Q = 64, seviye bazlı, derinlik 6 ===")
Xb64, _ = kutula(X2, 64)
a_c = HistAgac(64, max_yaprak=64, buyume="seviye", max_derinlik=6, cikarma=True,
               denetle=True).fit(Xb64, g2, h2)
a_d = HistAgac(64, max_yaprak=64, buyume="seviye", max_derinlik=6, cikarma=False).fit(Xb64, g2, h2)
print(f"yaprak sayısı {a_c.yaprak_sayisi}; iki ağaç aynı tahmin: "
      f"{np.array_equal(a_c.predict(Xb64), a_d.predict(Xb64))}")
print(f"kardeş = ebeveyn - çocuk ile doğrudan histogram arasındaki en büyük fark: {a_c.cikarma_hata:.2e}")
print(f"taranan satır: çıkarmasız {a_d.taranan}, çıkarmalı {a_c.taranan}, "
      f"oran {a_c.taranan / a_d.taranan:.3f}")
t_c, _ = sure(lambda: HistAgac(64, max_yaprak=64, buyume="seviye", max_derinlik=6).fit(Xb64, g2, h2))
t_d, _ = sure(lambda: HistAgac(64, max_yaprak=64, buyume="seviye", max_derinlik=6,
                               cikarma=False).fit(Xb64, g2, h2))
print(f"ağaç kurma süresi: çıkarmasız {1000 * t_d:.0f} ms, çıkarmalı {1000 * t_c:.0f} ms")

# ======================================================================== 4. Yaprak / seviye
print("\n=== 4. Yaprak bazlı ve seviye bazlı büyütme (aynı yaprak bütçesi) ===")
X4, y4 = make_friedman1(n_samples=12_000, n_features=10, noise=1.0, random_state=1)
Xtr4, Xte4, ytr4, yte4 = X4[:2000], X4[2000:], y4[:2000], y4[2000:]
Xb4tr, sin4 = kutula(Xtr4, 64)
Xb4te, _ = kutula(Xte4, 64, sin4)
g4 = ytr4.mean() - ytr4
for D in (2, 3, 4, 5):
    L = 2 ** D
    sv = HistAgac(64, max_yaprak=L, buyume="seviye", max_derinlik=D, min_yaprak=5).fit(
        Xb4tr, g4, np.ones(2000))
    yp = HistAgac(64, max_yaprak=L, buyume="yaprak", min_yaprak=5).fit(Xb4tr, g4, np.ones(2000))
    print(f"  {L:2d} yaprak: SSE düşüşü seviye = {sv.kazanc_toplam:9.1f} (derinlik {sv.derinlik()}), "
          f"yaprak = {yp.kazanc_toplam:9.1f} (derinlik {yp.derinlik()})")
print("tek ağaçta yaprak bazlı SSE düşüşü >= seviye bazlı: her bütçede denetlendi")
print("boosting, M = 100, eta = 0.1, min_yaprak = 5:")
for D in (3, 5):
    L = 2 ** D
    r_sv = hist_boost(Xb4tr, ytr4, Xb4te, yte4, 100, 0.1, B=64, max_yaprak=L, buyume="seviye",
                      max_derinlik=D, min_yaprak=5)
    r_yp = hist_boost(Xb4tr, ytr4, Xb4te, yte4, 100, 0.1, B=64, max_yaprak=L, buyume="yaprak",
                      min_yaprak=5)
    print(f"  {L:2d} yaprak: seviye eğitim/test RMSE = {r_sv[0]:.4f} / {r_sv[1]:.4f}; "
          f"yaprak = {r_yp[0]:.4f} / {r_yp[1]:.4f}")


def lgb_derinlik(model):
    """LightGBM dökümünden en derin yaprağın derinliği (bütün ağaçlarda)."""
    def git(d, k):
        return k if "leaf_index" in d else max(git(d["left_child"], k + 1), git(d["right_child"], k + 1))
    return max(git(t["tree_structure"], 0) for t in model.booster_.dump_model()["tree_info"])


print("LightGBM num_leaves (N_eğitim = 2000, min_child_samples = 5, 300 ağaç, eta = 0.1):")
nl_list = [4, 8, 16, 32, 64, 128, 256, 512]
nl_sonuc = []
for nl in nl_list:
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.1, num_leaves=nl, min_child_samples=5,
                          **LGB_ORTAK).fit(Xtr4, ytr4)
    nl_sonuc.append((rmse(m.predict(Xtr4), ytr4), rmse(m.predict(Xte4), yte4), lgb_derinlik(m)))
    print(f"  num_leaves = {nl:3d}: eğitim RMSE = {nl_sonuc[-1][0]:.4f}, test RMSE = "
          f"{nl_sonuc[-1][1]:.4f}, en derin yaprak = {nl_sonuc[-1][2]}")
i_en = int(np.argmin([s[1] for s in nl_sonuc]))
print(f"en iyi test RMSE: num_leaves = {nl_list[i_en]}; 512'de test RMSE {nl_sonuc[-1][1]:.4f} "
      f"(en iyiden {nl_sonuc[-1][1] - nl_sonuc[i_en][1]:+.4f})")

fig, ax = plt.subplots(figsize=(6.2, 3.8))
ax.semilogx(nl_list, [s[0] for s in nl_sonuc], "o-", label="eğitim RMSE", base=2)
ax.semilogx(nl_list, [s[1] for s in nl_sonuc], "s-", label="test RMSE", base=2)
ax.axhline(1.0, color="gray", ls=":", label="gürültü std = 1")
ax.set_xlabel("num_leaves")
ax.set_ylabel("RMSE")
ax.set_title("Yaprak bazlı büyütme: num_leaves ile aşırı öğrenme")
ax.legend(); ax.grid(alpha=.3)
fig.tight_layout()
fig.savefig(CIKTI / "0008_num_leaves.png", dpi=130)
plt.close(fig)

# ======================================================================== 5. GOSS
print("\n=== 5. GOSS: a = 0.2, b = 0.1, (1 - a)/b = 8 ===")
g_ornek = np.array([5, -4, .5, -.3, .2, .4, -.6, .1, -.2, .3])
a_e, b_e = 0.2, 0.2
ust = np.argsort(-np.abs(g_ornek))[:2]
kalan = np.setdiff1d(np.arange(10), ust)
gercek = g_ornek[kalan].sum()
tahmin = [(1 - a_e) / b_e * g_ornek[list(B_)].sum() for B_ in itertools.combinations(kalan, 2)]
print(f"elle örnek (a = b = 0.2, ağırlık 4): A = {g_ornek[ust]}, sum_Ac g = {gercek:.4f}; 28 olası B üzerinde "
      f"((1-a)/b) sum_B g ortalaması = {np.mean(tahmin):.4f}; tahmin aralığı "
      f"[{min(tahmin):.2f}, {max(tahmin):.2f}]")

# Gradyanlar: 10 boosting adımından sonra (heterojen |g|)
X5, y5 = make_friedman1(n_samples=20_000, n_features=10, noise=1.0, random_state=2)
y5 = y5 + 4.0 * np.random.default_rng(2).standard_t(2, size=len(y5)) * (X5[:, 9] > 0.8)
Xb5, _ = kutula(X5, 64)
F5 = np.full(len(y5), y5.mean())
for _ in range(10):
    F5 += 0.1 * HistAgac(64, max_yaprak=15).fit(Xb5, F5 - y5, np.ones(len(y5))).predict(Xb5)
g5 = F5 - y5
n5 = len(g5)


def varyans_kazanci(xb, g, w, n, B):
    """LGBM Tanım 3.1 / (1): (1/n) [ (sum_l w g)^2 / n_l + (sum_r w g)^2 / n_r ], her sınır için.

    n_l, n_r: ağırlıklı sayım (w = 1 ise gerçek sayım). Boş taraf -> -inf.
    """
    Gb = np.bincount(xb, weights=w * g, minlength=B)
    nb = np.bincount(xb, weights=w, minlength=B)
    GL, nL = np.cumsum(Gb)[:-1], np.cumsum(nb)[:-1]
    GR, nR = Gb.sum() - GL, nb.sum() - nL
    ok = (nL > 0) & (nR > 0)
    V = np.full(len(GL), -np.inf)
    V[ok] = (GL[ok] ** 2 / nL[ok] + GR[ok] ** 2 / nR[ok]) / n
    return V


V_tum = [varyans_kazanci(Xb5[:, j], g5, np.ones(n5), n5, 64) for j in range(10)]
j5 = int(np.argmax([v.max() for v in V_tum]))
d5 = int(np.argmax(V_tum[j5]))
V_ger = V_tum[j5][d5]
print(f"tam veri: en iyi öznitelik {j5}, kutu sınırı {d5}, V = {V_ger:.4f}; "
      f"|g| en büyük %20'nin |g| toplamındaki payı = "
      f"{np.sort(np.abs(g5))[::-1][:n5 // 5].sum() / np.abs(g5).sum():.3f}")

a5, b5, R5 = 0.2, 0.1, 1000
rng5 = np.random.default_rng(5)
sira = np.argsort(-np.abs(g5), kind="stable")
A_idx, Ac_idx = sira[:int(a5 * n5)], sira[int(a5 * n5):]
sonuc5 = {"GOSS (1-a)/b": [], "GOSS ağırlıksız": [], "rastgele %30": []}
dogru_secim = {k: 0 for k in sonuc5}
pisman = {k: [] for k in sonuc5}
for _ in range(R5):
    B_idx = rng5.choice(Ac_idx, size=int(b5 * n5), replace=False)
    R_idx = rng5.choice(n5, size=int((a5 + b5) * n5), replace=False)
    secim = {
        "GOSS (1-a)/b": (np.r_[A_idx, B_idx],
                         np.r_[np.ones(len(A_idx)), np.full(len(B_idx), (1 - a5) / b5)]),
        "GOSS ağırlıksız": (np.r_[A_idx, B_idx], np.ones(len(A_idx) + len(B_idx))),
        "rastgele %30": (R_idx, np.full(len(R_idx), 1 / (a5 + b5))),
    }
    for ad, (idx, w) in secim.items():
        V_t = [varyans_kazanci(Xb5[idx, j], g5[idx], w, w.sum(), 64) for j in range(10)]
        sonuc5[ad].append(V_t[j5][d5])
        jj = int(np.argmax([v.max() for v in V_t]))
        dd = int(np.argmax(V_t[jj]))
        dogru_secim[ad] += (jj == j5) and (dd == d5)
        pisman[ad].append((V_ger - V_tum[jj][dd]) / V_ger)
for ad, v in sonuc5.items():
    v = np.array(v)
    print(f"  {ad:16s}: göreli yanlılık = {(v.mean() - V_ger) / V_ger:+.4f}, göreli RMSE = "
          f"{np.sqrt(np.mean((v - V_ger) ** 2)) / V_ger:.4f}, aynı bölmeyi seçme = "
          f"{dogru_secim[ad] / R5:.3f}, ortalama göreli pişmanlık = {np.mean(pisman[ad]):.2e}")
rm_goss = np.sqrt(np.mean((np.array(sonuc5["GOSS (1-a)/b"]) - V_ger) ** 2))
rm_rast = np.sqrt(np.mean((np.array(sonuc5["rastgele %30"]) - V_ger) ** 2))
print(f"GOSS RMSE / rastgele RMSE = {rm_goss / rm_rast:.3f} (< 1: GOSS daha doğru)")

fig, ax = plt.subplots(figsize=(6.6, 3.8))
for ad, renk in zip(sonuc5, ("C0", "C3", "C2")):
    ax.hist((np.array(sonuc5[ad]) - V_ger) / V_ger, bins=50, alpha=.55, color=renk, label=ad)
ax.axvline(0, color="k", lw=1)
ax.set_xlabel("(Ṽ - V) / V  (en iyi bölmede)")
ax.set_ylabel("tekrar sayısı")
ax.set_title(f"GOSS kazanç tahmini, {R5} tekrar, örneklem %30")
ax.legend(); fig.tight_layout()
fig.savefig(CIKTI / "0008_goss.png", dpi=130)
plt.close(fig)

X5b, y5b = make_friedman1(n_samples=120_000, n_features=10, noise=1.0, random_state=3)
for ad, ek in (("gbdt (tam veri)", {}),
               ("goss a=0.2 b=0.1", dict(data_sample_strategy="goss", top_rate=0.2, other_rate=0.1)),
               ("bagging %30", dict(subsample=0.3, subsample_freq=1))):
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, **ek, **LGB_ORTAK)
    t, _ = sure(lambda: m.fit(X5b[:100_000], y5b[:100_000]), tekrar=1)
    print(f"  LightGBM {ad:17s}: test RMSE = {rmse(m.predict(X5b[100_000:]), y5b[100_000:]):.4f}, "
          f"eğitim {t:.2f} sn")

# ======================================================================== 6. EFB
print("\n=== 6. EFB: 4 kategorik değişken (10, 8, 6, 12 düzey) -> 36 tek-sıcak sütun ===")
rng6 = np.random.default_rng(6)
N6, duzey = 2000, (10, 8, 6, 12)
sutunlar, kaynak = [], []
for v, q in enumerate(duzey):
    c = rng6.integers(0, q, N6)
    for k in range(q):
        sutunlar.append((c == k).astype(float)); kaynak.append(v)
X6 = np.column_stack(sutunlar)
karis = rng6.permutation(X6.shape[1])                     # sütun sırası karışık
X6, kaynak = X6[:, karis], np.array(kaynak)[karis]
nadir = (rng6.random((N6, 3)) < 0.01).astype(float)       # 3 nadir sütun: %1 sıfır dışı
X6 = np.column_stack([X6, nadir]); kaynak = np.r_[kaynak, [4, 5, 6]]
nz = (X6 != 0).astype(np.int64)
catisma = nz.T @ nz                                        # çatışma: ikisinin de sıfır dışı olduğu satır
np.fill_diagonal(catisma, 0)


def acgozlu_gruplama(catisma, K):
    """LGBM Algoritma 3: dereceye göre azalan sırada; çatışma <= K ise ilk uygun gruba koy."""
    derece = (catisma > 0).sum(1)
    sira_ = np.argsort(-derece, kind="stable")
    gruplar, grup_catisma = [], []
    for i in sira_:
        for b, grup in enumerate(gruplar):
            cnt = catisma[i, grup].sum()
            if cnt + grup_catisma[b] <= K:
                grup.append(int(i)); grup_catisma[b] += cnt
                break
        else:
            gruplar.append([int(i)]); grup_catisma.append(0)
    return gruplar, grup_catisma


def birlestir(Xkutu, grup, kutu_sayisi):
    """LGBM Algoritma 4: kaydırma (offset) ile tek sütun. Sıfır dışı kutu + binRanges[j]."""
    aralik = np.r_[0, np.cumsum([kutu_sayisi[f] for f in grup])]
    yeni = np.zeros(len(Xkutu), dtype=np.int64)
    for j, f in enumerate(grup):
        sifirdan_farkli = Xkutu[:, f] != 0
        yeni[sifirdan_farkli] = Xkutu[sifirdan_farkli, f] + aralik[j]
    return yeni, aralik


# Elle örnek: 4 sütun, 6 satır; f1, f2, f3 birbirini dışlar, f4 f1 ve f2 ile birer kez çatışır
F_el = np.array([[1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 0, 1], [0, 0, 1, 0, 1, 0], [1, 1, 0, 0, 0, 0]]).T
nz_el = (F_el != 0).astype(np.int64)
cat_el = nz_el.T @ nz_el
np.fill_diagonal(cat_el, 0)
gr_el, _ = acgozlu_gruplama(cat_el, 0)
print(f"elle örnek: çatışma matrisi satırları {cat_el.tolist()}, derece {(cat_el > 0).sum(1)}")
for grup in gr_el:
    yeni, aralik = birlestir(F_el, grup, np.full(4, 2))
    print(f"  demet {[f + 1 for f in grup]}: binRanges = {aralik.tolist()}, yeni sütun = {yeni.tolist()}")

Xk6 = (X6 != 0).astype(np.int64)                          # 0/1 sütun: kutu 0 = sıfır, kutu 1 = sıfır dışı
kutu_sayisi = np.full(X6.shape[1], 2)
g6 = rng6.normal(size=N6)
for K in (0, 20):
    gruplar, gc = acgozlu_gruplama(catisma, K)
    hata, bozulan = 0.0, 0
    for grup in gruplar:
        yeni, aralik = birlestir(Xk6, grup, kutu_sayisi)
        Gb = np.bincount(yeni, weights=g6, minlength=aralik[-1])
        for j, f in enumerate(grup):                       # özgün histogramı demetten geri al
            G1 = Gb[aralik[j] + 1]                         # sıfır dışı kutu
            G0 = g6.sum() - G1
            dogrudan = np.bincount(Xk6[:, f], weights=g6, minlength=2)
            hata = max(hata, abs(G0 - dogrudan[0]), abs(G1 - dogrudan[1]))
        bozulan += int((nz[:, grup].sum(1) > 1).sum())
    print(f"  K = {K:2d}: {X6.shape[1]} sütun -> {len(gruplar)} demet; demet çatışmaları {[int(v) for v in gc]}; "
          f"çakışan satır {bozulan}; histogram geri alma hatası {hata:.2e}")
    if K == 0:
        print("     demetler (özgün değişken no):",
              [sorted(set(kaynak[g].tolist())) for g in gruplar])

N6b, q6b = 100_000, 100
rng6b = np.random.default_rng(61)
kat = rng6b.integers(0, q6b, (N6b, 4))
etki = rng6b.normal(size=(4, q6b))
y6b = etki[np.arange(4), kat].sum(1) + rng6b.normal(size=N6b)
satir = np.repeat(np.arange(N6b), 4)
sut = (kat + np.arange(4) * q6b).ravel()
X6b = sparse.csr_matrix((np.ones(4 * N6b), (satir, sut)), shape=(N6b, 4 * q6b))
tahmin6 = {}
for ad, eb in (("enable_bundle=True", True), ("enable_bundle=False", False)):
    m = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.1, num_leaves=31, enable_bundle=eb,
                          **LGB_ORTAK)
    t, _ = sure(lambda: m.fit(X6b[:80_000], y6b[:80_000]), tekrar=1)
    tahmin6[ad] = m.predict(X6b[80_000:])
    print(f"  LightGBM {ad:20s}: 400 seyrek sütun, eğitim {t:.2f} sn, "
          f"test RMSE {rmse(tahmin6[ad], y6b[80_000:]):.4f}")
print(f"  iki modelin test tahmin farkı (en büyük): "
      f"{np.abs(tahmin6['enable_bundle=True'] - tahmin6['enable_bundle=False']).max():.2e}")

# ======================================================================== 7. Hedef istatistiği
print("\n=== 7. Hedef istatistiği (TS), a = 1, p = eğitim ortalaması ===")
c_el = np.array([0, 1, 0, 0, 1, 0])                       # kategori: A = 0, B = 1
y_el = np.array([1, 0, 0, 1, 1, 1], dtype=float)
perm_el = np.array([2, 0, 5, 1, 3, 4])                    # sigma: önce 3. örnek, sonra 1., ...


def ts_acgozlu(c, y, a, p, c_hedef=None):
    """CB (4): kategorinin bütün eğitim örneklerinden (kendisi dahil) ortalama."""
    K = max(c.max(), -1 if c_hedef is None else c_hedef.max()) + 1
    top = np.bincount(c, weights=y, minlength=K)
    say = np.bincount(c, minlength=K)
    ch = c if c_hedef is None else c_hedef
    return (top[ch] + a * p) / (say[ch] + a)


def ts_loo(c, y, a, p):
    """Birini dışarıda bırak: D_k = D \\ {x_k}."""
    K = c.max() + 1
    top = np.bincount(c, weights=y, minlength=K)
    say = np.bincount(c, minlength=K)
    return (top[c] - y + a * p) / (say[c] - 1 + a)


def ts_sirali(c, y, a, p, perm):
    """CB (5), D_k = {x_j : sigma(j) < sigma(k)}: permütasyonda önce gelen aynı kategorili örnekler.

    perm[r] = r. sırada gelen örneğin numarası.
    """
    cp, yp = c[perm], y[perm]
    s = pd.Series(yp)
    onceki_top = s.groupby(cp).cumsum().to_numpy() - yp   # kendisi hariç önceki toplam
    onceki_say = s.groupby(cp).cumcount().to_numpy()
    out = np.empty(len(c))
    out[perm] = (onceki_top + a * p) / (onceki_say + a)
    return out


p_el = y_el.mean()
print(f"elle örnek: c = {c_el}, y = {y_el}, p = {p_el:.4f}, sigma sırası = {perm_el + 1}")
print(f"  açgözlü : {ts_acgozlu(c_el, y_el, 1, p_el)}")
print(f"  LOO     : {ts_loo(c_el, y_el, 1, p_el)}")
print(f"  sıralı  : {ts_sirali(c_el, y_el, 1, p_el, perm_el)}")

# Uç örnek (CB §3.2): bütün kategoriler tek, P(y=1|kategori) = 0.5
rng7 = np.random.default_rng(7)
n_u = 10_000
y_u = rng7.integers(0, 2, n_u).astype(float)
y_u_test = rng7.integers(0, 2, n_u).astype(float)
c_u = np.arange(n_u)
p_u = y_u.mean()
t_u = (0.5 + p_u) / 2                                     # t = (0.5 + a p)/(1 + a), a = 1
tr_ac = ts_acgozlu(c_u, y_u, 1, p_u)
te_ac = np.full(n_u, p_u)                                 # test kategorileri eğitimde yok -> p
print(f"uç örnek, açgözlü TS, eşik t = {t_u:.4f}: eğitim doğruluğu "
      f"{np.mean((tr_ac > t_u) == y_u):.4f}, test doğruluğu {np.mean((te_ac > t_u) == y_u_test):.4f}")
tr_si = ts_sirali(c_u, y_u, 1, p_u, rng7.permutation(n_u))
print(f"uç örnek, sıralı TS: eğitimde farklı değer sayısı {len(np.unique(tr_si))}, "
      f"eğitim doğruluğu (aynı eşik) {np.mean((tr_si > t_u) == y_u):.4f}")
c_sabit = np.zeros(n_u, dtype=np.int64)
loo_s = ts_loo(c_sabit, y_u, 1, p_u)
n_art = y_u.sum()
t_loo = (n_art - 0.5 + p_u) / (n_u - 1 + 1)
print(f"sabit kategori, LOO TS, eşik t = {t_loo:.6f}: eğitim doğruluğu "
      f"{np.mean((loo_s < t_loo) == y_u):.4f} (y = 1 olanın TS'si daha küçük)")

# Yüksek kardinaliteli yapay veri
K7, N7 = 3000, 15_000
u7 = rng7.normal(0, 0.7, K7)


def veri7(n, rng):
    c = rng.integers(0, K7, n)
    x = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-0.5 + x + u7[c])))).astype(float)
    return c, x, y


c_tr, x_tr, y_tr = veri7(N7, rng7)
c_te, x_te, y_te = veri7(N7, rng7)
p7 = y_tr.mean()
print(f"veri: r = {K7} kategori, N_eğitim = N_test = {N7} (kategori başına ~{N7 / K7:.0f}); "
      f"p = {p7:.4f}; testte eğitimde görülmeyen kategori oranı "
      f"{np.mean(~np.isin(c_te, c_tr)):.4f}")
kodlar = {
    "açgözlü (4)": (ts_acgozlu(c_tr, y_tr, 1, p7), ts_acgozlu(c_tr, y_tr, 1, p7, c_te), None),
    "LOO": (ts_loo(c_tr, y_tr, 1, p7), ts_acgozlu(c_tr, y_tr, 1, p7, c_te), None),
    "ayrık (holdout)": None,
    "sıralı (5)": (ts_sirali(c_tr, y_tr, 1, p7, rng7.permutation(N7)),
                   ts_acgozlu(c_tr, y_tr, 1, p7, c_te), None),
}
yarim = N7 // 2
p_h = y_tr[:yarim].mean()
kodlar["ayrık (holdout)"] = (ts_acgozlu(c_tr[:yarim], y_tr[:yarim], 1, p_h, c_tr[yarim:]),
                             ts_acgozlu(c_tr[:yarim], y_tr[:yarim], 1, p_h, c_te),
                             slice(yarim, None))
ts_sonuc = []
print(f"  {'kodlama':16s} {'eğt AUC':>8s} {'test AUC':>8s} {'fark':>7s} {'eğt LL':>7s} "
      f"{'test LL':>7s} {'E[TS|y=1]-E[TS|y=0] eğt/test':>30s}")
for ad, (ts_tr, ts_te, dilim) in kodlar.items():
    dl = dilim if dilim is not None else slice(None)
    Xa = np.column_stack([x_tr[dl], ts_tr])
    ya = y_tr[dl]
    Xt = np.column_stack([x_te, ts_te])
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, **LGB_ORTAK).fit(Xa, ya)
    pa, pt = m.predict_proba(Xa)[:, 1], m.predict_proba(Xt)[:, 1]
    r = (roc_auc_score(ya, pa), roc_auc_score(y_te, pt), log_loss(ya, pa), log_loss(y_te, pt))
    kay_tr = ts_tr[ya == 1].mean() - ts_tr[ya == 0].mean()
    kay_te = ts_te[y_te == 1].mean() - ts_te[y_te == 0].mean()
    ts_sonuc.append((ad, r))
    print(f"  {ad:16s} {r[0]:8.4f} {r[1]:8.4f} {r[0] - r[1]:+7.4f} {r[2]:7.4f} {r[3]:7.4f} "
          f"{kay_tr:14.4f} / {kay_te:.4f}")
df_tr = pd.DataFrame({"x": x_tr, "c": c_tr})
df_te = pd.DataFrame({"x": x_te, "c": c_te})
for mod in ("Plain", "Ordered"):
    m = CatBoostClassifier(iterations=200, learning_rate=0.05, depth=6, boosting_type=mod,
                           random_seed=0, verbose=0, thread_count=IS_PARCACIGI, cat_features=["c"])
    m.fit(df_tr, y_tr)
    pa, pt = m.predict_proba(df_tr)[:, 1], m.predict_proba(df_te)[:, 1]
    r = (roc_auc_score(y_tr, pa), roc_auc_score(y_te, pt), log_loss(y_tr, pa), log_loss(y_te, pt))
    ts_sonuc.append((f"CatBoost {mod}", r))
    print(f"  {'CatBoost ' + mod:16s} {r[0]:8.4f} {r[1]:8.4f} {r[0] - r[1]:+7.4f} {r[2]:7.4f} {r[3]:7.4f}")
m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, **LGB_ORTAK).fit(
    np.column_stack([x_tr]), y_tr)
r_x = roc_auc_score(y_te, m.predict_proba(np.column_stack([x_te]))[:, 1])
print(f"  yalnız x (kategori yok): test AUC = {r_x:.4f}")
fark_ac = ts_sonuc[0][1][0] - ts_sonuc[0][1][1]
fark_si = ts_sonuc[3][1][0] - ts_sonuc[3][1][1]
print(f"eğitim-test AUC farkı: açgözlü {fark_ac:.4f}, sıralı {fark_si:.4f}; "
      f"sıralı farkı açgözlünün yarısından küçük: {'geçti' if fark_si < fark_ac / 2 else 'KALDI'}")

fig, ax = plt.subplots(figsize=(7.4, 3.8))
adlar = [s[0] for s in ts_sonuc]
xpos = np.arange(len(adlar))
ax.bar(xpos - 0.2, [s[1][0] for s in ts_sonuc], 0.4, label="eğitim AUC")
ax.bar(xpos + 0.2, [s[1][1] for s in ts_sonuc], 0.4, label="test AUC")
ax.axhline(r_x, color="gray", ls=":", label="yalnız x (test)")
ax.set_xticks(xpos); ax.set_xticklabels(adlar, rotation=20, ha="right", fontsize=8)
ax.set_ylim(0.5, 1.0); ax.set_ylabel("AUC")
ax.set_title("Kategorik kodlama: eğitim ve test AUC")
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(CIKTI / "0008_hedef_istatistigi.png", dpi=130)
plt.close(fig)

# ======================================================================== 8. Tahmin kayması
print("\n=== 8. Tahmin kayması (CB Teorem 1): x1, x2 ~ Ber(1/2), y = c1 x1 + c2 x2, c1 = 2, c2 = 1 ===")
c1, c2 = 2.0, 1.0


def kutuk(x, r, n):
    """x in {0,1} üzerinde grup ortalaması (boş grup -> 0). Çıktı (m0, m1), her biri (R,)."""
    n1 = x.sum(1); n0 = n - n1
    s1 = (x * r).sum(1); s0 = r.sum(1) - s1
    m1 = np.where(n1 > 0, s1 / np.maximum(n1, 1), 0.0)
    m0 = np.where(n0 > 0, s0 / np.maximum(n0, 1), 0.0)
    return m0, m1


def sec(m, x):
    return np.where(x == 1, m[1][:, None], m[0][:, None])


def kutuk_maskeli(x, r, m):
    """Yalnız m = True olan örneklerle grup ortalaması (boş grup -> 0)."""
    n1 = (x * m).sum(1); n0 = m.sum(1) - n1
    s1 = (x * m * r).sum(1); s0 = (m * r).sum(1) - s1
    return (np.where(n0 > 0, s0 / np.maximum(n0, 1), 0.0),
            np.where(n1 > 0, s1 / np.maximum(n1, 1), 0.0))


def kayma(n, R, kip, rng):
    """E F(x) - f*(x) (2x2) ve artığın x2 eğimi E[r | x2=1] - E[r | x2=0] (havuzlanmış)."""
    X1 = rng.integers(0, 2, (R, n)); X2 = rng.integers(0, 2, (R, n))
    y = c1 * X1 + c2 * X2
    h1 = kutuk(X1, y, n)                                 # h1: x1 üzerinde kütük, alpha = 1
    m = np.ones_like(X1, dtype=bool)                     # h2'ye giren örnekler
    if kip == "aynı veri":
        r, Xr = y - sec(h1, X1), X2
    elif kip == "bağımsız veri":                         # Z: h1'i görmemiş yeni örnekler (test gibi)
        Z1 = rng.integers(0, 2, (R, n)); Z2 = rng.integers(0, 2, (R, n))
        r, Xr = c1 * Z1 + c2 * Z2 - sec(h1, Z1), Z2
    else:                                                # sıralı (CB Algoritma 1, sigma = kimlik)
        S1 = np.cumsum(X1 * y, 1) - X1 * y; N1 = np.cumsum(X1, 1) - X1
        S0 = np.cumsum((1 - X1) * y, 1) - (1 - X1) * y; N0 = np.cumsum(1 - X1, 1) - (1 - X1)
        gecmis = np.where(X1 == 1, N1, N0) > 0           # aynı x1'li önceki örnek var mı
        onceki = np.where(X1 == 1, S1 / np.maximum(N1, 1), S0 / np.maximum(N0, 1))
        onceki = np.where(gecmis, onceki, 0.0)           # M_{i-1}(x_i); geçmiş boşsa M = 0
        r, Xr = y - onceki, X2
        if kip == "sıralı, boş geçmiş atılır":
            m = gecmis
    h2 = kutuk_maskeli(Xr, r, m)
    mm = m if kip != "sıralı" else gecmis                # artık eğimi: geçmişi olan örnekler
    egim_r = r[(Xr == 1) & mm].mean() - r[(Xr == 0) & mm].mean()
    EF = np.array([[np.mean(h1[s] + h2[t]) for t in (0, 1)] for s in (0, 1)])
    fstar = np.array([[c1 * s + c2 * t for t in (0, 1)] for s in (0, 1)])
    return EF - fstar, egim_r


rng8 = np.random.default_rng(8)
R8 = 200_000
for n in (8, 16, 32):
    for kip in ("aynı veri", "bağımsız veri", "sıralı", "sıralı, boş geçmiş atılır"):
        sapma, egim_r = kayma(n, R8, kip, rng8)
        egim = (sapma[:, 1] - sapma[:, 0]).mean()        # x2 eğimindeki sapma
        print(f"  n = {n:2d}, {kip:25s}: artık eğimi = {egim_r:.4f}; E F - f* = "
              f"[[{sapma[0, 0]:+.4f} {sapma[0, 1]:+.4f}] [{sapma[1, 0]:+.4f} {sapma[1, 1]:+.4f}]], "
              f"x2 eğim sapması = {egim:+.4f}, ortalama kayma = {sapma.mean():+.4f}")
    print(f"     teori: artık eğimi test c2 = {c2:.4f}, aynı veri c2(1 - 2/n) = {c2 * (1 - 2 / n):.4f}; "
          f"aynı veride x2 eğim sapması -c2/(n-1) = {-c2 / (n - 1):+.4f}")
print("standart hata (R = 200000) yaklaşık 0.001")

# ======================================================================== 9. Simetrik ağaç
print("\n=== 9. Simetrik (oblivious) ağaç: CatBoost döküm ve bit indeksli çıkarım ===")
X9, y9 = make_friedman1(n_samples=20_000, n_features=10, noise=1.0, random_state=9)
cb9 = CatBoostRegressor(iterations=100, depth=6, learning_rate=0.1, random_seed=0, verbose=0,
                        thread_count=IS_PARCACIGI).fit(X9[:10_000], y9[:10_000])
print(f"yaprak sayıları (ilk 5 ağaç): {cb9.get_tree_leaf_counts()[:5]}; hepsi 2^6 = 64: "
      f"{bool(np.all(cb9.get_tree_leaf_counts() == 64))}")
with tempfile.TemporaryDirectory() as td:
    yol = Path(td) / "cb.json"
    cb9.save_model(str(yol), format="json")
    dok = json.loads(yol.read_text())
agaclar = dok["oblivious_trees"]
olcek, sapma9 = dok["scale_and_bias"][0], dok["scale_and_bias"][1][0]
ozn9 = np.array([[s["float_feature_index"] for s in t["splits"]] for t in agaclar])   # (T, D)
sinir9 = np.array([[s["border"] for s in t["splits"]] for t in agaclar])
yaprak9 = np.array([t["leaf_values"] for t in agaclar])                              # (T, 2^D)
print(f"ilk ağaç: öznitelikler {ozn9[0]}, sınırlar {np.round(sinir9[0], 4)}")


def simetrik_tahmin(X):
    """indeks = sum_k [x_{f_k} > s_k] 2^k; tahmin = ölçek * sum_t yaprak_t[indeks_t] + sapma."""
    X32 = X.astype(np.float32).astype(np.float64)        # CatBoost öznitelikleri float32 karşılaştırır
    bit = X32[:, ozn9] > sinir9                          # (N, T, D)
    indeks = (bit * (1 << np.arange(ozn9.shape[1]))).sum(2)
    return olcek * yaprak9[np.arange(len(agaclar)), indeks].sum(1) + sapma9


x_el9 = np.array([0.4, 0.0, 0.0, 0.2])                  # elle örnek: x0 = 0.4, x3 = 0.2
bit_el = np.array([x_el9[3] > 0.5, x_el9[0] > 0.3])      # 1. bölme (x3 > 0.5), 2. bölme (x0 > 0.3)
ind_el = int((bit_el * np.array([1, 2])).sum())
print(f"elle örnek: bitler {bit_el.astype(int)}, indeks {ind_el}, yaprak değeri "
      f"{[-1.0, 0.5, 2.0, 3.0][ind_el]}")
Xt9 = X9[10_000:]
t_biz, p_biz = sure(lambda: simetrik_tahmin(Xt9))
t_cb, p_cb = sure(lambda: cb9.predict(Xt9))
print(f"bit indeksli tahmin ile cb.predict en büyük farkı: {np.abs(p_biz - p_cb).max():.2e} "
      f"(eşik 1e-6: {'geçti' if np.abs(p_biz - p_cb).max() < 1e-6 else 'KALDI'})")
print(f"10000 örnek, 100 ağaç: NumPy bit indeksi {1000 * t_biz:.1f} ms, CatBoost predict "
      f"{1000 * t_cb:.1f} ms; test RMSE {rmse(p_cb, y9[10_000:]):.4f}")

# ======================================================================== 10. Üç kütüphane
print("\n=== 10. XGBoost, LightGBM, CatBoost: 500 ağaç, eta = 0.05, derinlik 6 / 63 yaprak ===")
X10, y10 = make_friedman1(n_samples=25_000, n_features=10, noise=1.0, random_state=10)
Xa10, Xt10, ya10, yt10 = X10[:20_000], X10[20_000:], y10[:20_000], y10[20_000:]
modeller = {
    "XGBoost hist": xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6,
                                     tree_method="hist", n_jobs=IS_PARCACIGI, random_state=0),
    "LightGBM": lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=63, **LGB_ORTAK),
    "CatBoost": CatBoostRegressor(iterations=500, learning_rate=0.05, depth=6, random_seed=0,
                                  verbose=0, thread_count=IS_PARCACIGI),
}
print("(A) yoğun sayısal, make_friedman1, N_eğitim = 20000:")
for ad, m in modeller.items():
    t, _ = sure(lambda: m.fit(Xa10, ya10), tekrar=1)
    print(f"  {ad:13s}: test RMSE = {rmse(m.predict(Xt10), yt10):.4f}, eğitim {t:.2f} sn")
print(f"(B) yüksek kardinaliteli kategorik (Bölüm 7 verisi, r = {K7}):")
dfk_tr = pd.DataFrame({"x": x_tr, "c": pd.Categorical(c_tr, categories=np.arange(K7))})
dfk_te = pd.DataFrame({"x": x_te, "c": pd.Categorical(c_te, categories=np.arange(K7))})
kat_modeller = {
    "XGBoost sayı kodu": (xgb.XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6,
                                            tree_method="hist", n_jobs=IS_PARCACIGI, random_state=0),
                          pd.DataFrame({"x": x_tr, "c": c_tr}), pd.DataFrame({"x": x_te, "c": c_te})),
    "XGBoost kategorik": (xgb.XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6,
                                            tree_method="hist", enable_categorical=True,
                                            n_jobs=IS_PARCACIGI, random_state=0), dfk_tr, dfk_te),
    "LightGBM kategorik": (lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63,
                                              **LGB_ORTAK), dfk_tr, dfk_te),
    "CatBoost": (CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6, random_seed=0,
                                    verbose=0, thread_count=IS_PARCACIGI, cat_features=["c"]),
                 df_tr, df_te),
}
for ad, (m, a_, t_) in kat_modeller.items():
    t, _ = sure(lambda: m.fit(a_, y_tr), tekrar=1)
    pa, pt = m.predict_proba(a_)[:, 1], m.predict_proba(t_)[:, 1]
    print(f"  {ad:18s}: eğitim AUC = {roc_auc_score(y_tr, pa):.4f}, test AUC = "
          f"{roc_auc_score(y_te, pt):.4f}, test log-kayıp = {log_loss(y_te, pt):.4f}, eğitim {t:.2f} sn")

print("\nPNG: 0008_kutu_sayisi.png 0008_num_leaves.png 0008_goss.png 0008_hedef_istatistigi.png")
print(f"süre: {time.perf_counter() - BASLA:.1f} sn")
