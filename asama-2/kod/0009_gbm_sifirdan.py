"""Ders 0009 — Proje: gradient boosting'i sıfırdan yazmak (gbm_sifirdan).

Bölümler:
  1. Elle örnek: 6 nokta, tek öznitelik; F0, artık, kök bölme tablosu (lambda = 0 ve 1),
     yaprak ağırlığı, F1, SSE; sklearn ve xgboost ile tek aşama
  2. Veri: make_friedman1 (N = 2000, 10 öznitelik, gürültü 1); eğitim / doğrulama / test
  3. Ölçülecek çıktı 1: tahmin farkı tablosu (lambda = 0) — sklearn GradientBoostingRegressor
  4. Farkın kaynakları ve giderilmesi: (a) float32 girdi, (b) friedman_mse ölçütü,
     (c) eşit kazançta öznitelik seçimi (sklearn'ün rastgele sırası taklit edilir), (d) toplama sırası
  5. lambda > 0: xgboost (tree_method="exact") ile karşılaştırma; ilk ağacın dökümü
  6. Ölçülecek çıktı 2: aşamaya göre eğitim ve test RMSE (iki uygulama üst üste), PNG
  7. Ölçülecek çıktı 3: öğrenme oranı {0,3; 0,1; 0,03} için en iyi aşama sayısı
  8. Ölçülecek çıktı 4: eğitim süresi ve cProfile çıktısı (darboğaz: bölme araması)
Tablolar Markdown, grafik PNG (kod/cikti/0009_*.png). Yalnız CPU, tohum sabit, yaklaşık 2 dakika.

Ağaç, Ders 0004'teki RegresyonAgaci'nın aynısıdır (önek toplamlı bölme araması, orta nokta eşiği,
düğüm numarası önce-sol). Ekler: lambda (yaprak w = S/(n + lambda), kazanç
S_L^2/(n_L + lambda) + S_R^2/(n_R + lambda) - S^2/(n + lambda); lambda = 0 iken Ders 0004 ağacı),
kazanç <= 0 ise bölmeme, ve isteğe bağlı sklearn öznitelik sırası (yalnız eşitlikleri aynı çözmek için).
Arayüz: GBM(M, eta, max_derinlik, lam).fit(X, y).predict(X)
"""
import cProfile
import pstats
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb
from sklearn.datasets import make_friedman1
from sklearn.ensemble import GradientBoostingRegressor

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
BASLA = time.perf_counter()
ESIK_OZ = 1e-7                             # sklearn FEATURE_THRESHOLD: daha yakın iki değer "eşit" sayılır
EPS = np.finfo(float).eps                  # sklearn EPSILON: düğüm varyansı bunun altındaysa yaprak
SK_DIZI = True                             # sklearn sırasında örnek dizisi düzenini de taklit et (Bölüm 4d)


# ---------------------------------------------------------------- sklearn'ün öznitelik ziyaret sırası
class SklearnSirasi:
    """sklearn BestSplitter'ın öznitelik sırası: xorshift rand_r + Fisher-Yates (_splitter.pyx).

    Yalnız eşit kazançta hangi özniteliğin seçileceğini sklearn ile aynı yapmak için gerekir.
    Her ağaç için tohum = RandomState(random_state).randint(0, 2^31 - 1) (Splitter.init).
    oz: Fisher-Yates'in yerinde karıştırdığı dizi; düğümler arasında korunur (sklearn gibi).
    """

    def __init__(self, tohum, d):
        self.s = int(tohum)
        self.oz = list(range(d))
        self.sabit = [0] * d

    def rand_int(self, a, b):
        s = self.s or 1                                        # DEFAULT_SEED = 1
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        self.s = s
        return a + (s % 2 ** 31) % (b - a)


# ---------------------------------------------------------------- regresyon ağacı (Ders 0004 + lambda)
class RegresyonAgaci:
    """Kare kayıplı CART ağacı; hedef = sözde artık r, h_i = 1 (Ders 0004'teki ağacın aynısı + lambda).

    G = -sum r, H = n. XGB (5): w = -G/(H + lambda) = S/(n + lambda).
    XGB (7), gamma = 0, 1/2 çarpanı olmadan: S_L^2/(n_L+lam) + S_R^2/(n_R+lam) - S^2/(n+lam).
    sira=None: öznitelikler 0, 1, 2, ... sırasıyla denenir; eşitlikte küçük indeks kazanır.
    sira=SklearnSirasi(...): sklearn'ün rastgele sırası; eşitlikte sklearn'ün seçtiği kazanır.
    """

    def __init__(self, max_derinlik=3, min_yaprak=1, lam=0.0, sira=None, tol=0.0):
        self.max_derinlik, self.min_yaprak, self.lam, self.sira = max_derinlik, min_yaprak, lam, sira
        self.tol = tol                                         # göreli eşitlik payı (xgboost karşılaştırması)

    def fit(self, X, r):
        self.oz, self.esik, self.sol, self.sag, self.deger, self.n, self.kazanc = [], [], [], [], [], [], []
        self._buyut(X, r, np.arange(len(r)), 0, 0)
        self.oz, self.sol, self.sag, self.n = (np.array(a, dtype=int) for a in
                                               (self.oz, self.sol, self.sag, self.n))
        self.esik, self.deger, self.kazanc = (np.array(a, dtype=float) for a in
                                              (self.esik, self.deger, self.kazanc))
        return self

    def _oznitelik_dene(self, X, r, idx, j, ST):
        """Tek öznitelikte en iyi eşik. Döndürür: None (sabit öznitelik) ya da (P, j, eşik).

        P = S_L^2/(n_L+lam) + S_R^2/(n_R+lam): sabit S^2/(n+lam) çıkarılmamış kazanç (sklearn "proxy").
        ST düğümde bir kez hesaplanır; aynı bölmeyi veren iki öznitelik bit düzeyinde eşit P alır.
        """
        n, lam = len(idx), self.lam
        sira = idx[np.argsort(X[idx, j], kind="stable")]       # O(n ln n): pahalı adım
        self._son_sira = sira                                  # sklearn örnek dizisini yerinde sıralar
        xs = X[sira, j]
        if xs[-1] <= xs[0] + ESIK_OZ:                          # sabit öznitelik
            return None
        nL = np.arange(1, n)                                   # sol çocuk boyu 1..n-1
        SL = np.cumsum(r[sira])[:-1]                           # önek toplamı: sol çocuğun artık toplamı
        P = SL ** 2 / (nL + lam) + (ST - SL) ** 2 / (n - nL + lam)
        gecerli = (xs[1:] > xs[:-1] + ESIK_OZ) & (nL >= self.min_yaprak) & (n - nL >= self.min_yaprak)
        if not gecerli.any():
            return (-np.inf, j, np.nan)
        P = np.where(gecerli, P, -np.inf)
        k = int(np.argmax(P))                                  # öznitelik içinde eşitlikte ilk konum
        return (P[k], j, xs[k] / 2.0 + xs[k + 1] / 2.0)       # eşik: iki komşu değerin orta noktası

    def _en_iyi_bolme(self, X, r, idx, n_bilinen):
        """Döndürür: ((P, öznitelik, eşik) ya da None, çocuklara geçen sabit öznitelik sayısı)."""
        ST = self._toplam(r[idx])
        en_iyi = None
        if self.sira is None:                                  # basit sıra: 0, 1, 2, ...
            for j in range(X.shape[1]):
                b = self._oznitelik_dene(X, r, idx, j, ST)
                if b is not None and (en_iyi is None or b[0] > en_iyi[0] * (1 + self.tol)):   # kesin büyük
                    en_iyi = b
            return en_iyi, 0
        # sklearn node_split_best döngüsünün kopyası (sabit öznitelik kaydı dahil)
        s, d = self.sira, X.shape[1]
        oz = s.oz
        f_i, n_ziy, n_bul, n_cek, n_top = d, 0, 0, 0, n_bilinen
        while f_i > n_top and (n_ziy < d or n_ziy <= n_bul + n_cek):
            n_ziy += 1
            f_j = s.rand_int(n_cek, f_i - n_bul)
            if f_j < n_bilinen:                                # atadan bilinen sabit öznitelik
                oz[n_cek], oz[f_j] = oz[f_j], oz[n_cek]
                n_cek += 1
                continue
            f_j += n_bul
            b = self._oznitelik_dene(X, r, idx, oz[f_j], ST)
            if b is None:                                      # bu düğümde sabit bulundu
                oz[f_j], oz[n_top] = oz[n_top], oz[f_j]
                n_bul += 1
                n_top += 1
                continue
            f_i -= 1
            oz[f_i], oz[f_j] = oz[f_j], oz[f_i]
            if en_iyi is None or b[0] > en_iyi[0]:
                en_iyi = b
        oz[:n_bilinen] = s.sabit[:n_bilinen]
        s.sabit[n_bilinen:n_bilinen + n_bul] = oz[n_bilinen:n_bilinen + n_bul]
        return en_iyi, n_top

    def _toplam(self, v):
        """Basit sırada np.sum; sklearn sırasında örnek dizisi sırasıyla soldan sağa toplam."""
        return v.sum() if self.sira is None or not SK_DIZI else np.cumsum(v)[-1]

    def _bol(self, X, idx, j, s):
        """Çocukların örnek dizisi. sklearn sırasında partition_samples_final'ın takas döngüsü."""
        if self.sira is None or not SK_DIZI:
            sol_mu = X[idx, j] <= s
            return idx[sol_mu], idx[~sol_mu]
        a = list(self._son_sira)                               # son sıralanan özniteliğin düzeni
        bas, son = 0, len(a)
        while bas < son:
            if X[a[bas], j] <= s:
                bas += 1
            else:
                son -= 1
                a[bas], a[son] = a[son], a[bas]
        a = np.array(a)
        return a[:bas], a[bas:]

    def _buyut(self, X, r, idx, derinlik, n_bilinen):
        t = len(self.oz)
        rt = r[idx]
        n = len(idx)
        for liste, v in ((self.oz, -1), (self.esik, np.nan), (self.sol, -1), (self.sag, -1),
                         (self.deger, self._toplam(rt) / (n + self.lam)), (self.n, n), (self.kazanc, 0.0)):
            liste.append(v)
        # Durma: derinlik, en az örnek, saf düğüm (sklearn: varyans <= EPSILON)
        if derinlik >= self.max_derinlik or n < max(2, 2 * self.min_yaprak) or rt.var() <= EPS:
            return t
        b, n_sabit = self._en_iyi_bolme(X, r, idx, n_bilinen)
        if b is None or b[0] == -np.inf:
            return t
        P, j, s = b
        kaz = P - self._toplam(rt) ** 2 / (n + self.lam)               # kazanç (1/2'siz XGB (7), gamma = 0)
        if kaz <= 0.0:                                         # XGB: bölme yalnız kazanç > gamma = 0 ise
            return t
        sol_idx, sag_idx = self._bol(X, idx, j, s)
        self.oz[t], self.esik[t], self.kazanc[t] = j, s, kaz
        self.sol[t] = self._buyut(X, r, sol_idx, derinlik + 1, n_sabit)
        self.sag[t] = self._buyut(X, r, sag_idx, derinlik + 1, n_sabit)
        return t

    def apply(self, X):
        t = np.zeros(len(X), dtype=int)
        while True:
            ic = self.oz[t] >= 0
            if not ic.any():
                return t
            ti = t[ic]
            t[ic] = np.where(X[ic, self.oz[ti]] <= self.esik[ti], self.sol[ti], self.sag[ti])

    def predict(self, X):
        return self.deger[self.apply(X)]


# ---------------------------------------------------------------- kare kayıplı gradient boosting
class GBM:
    """ESL Algoritma 10.3, kare kayıp, büzülme (10.41). Alt örnekleme yok (subsample = 1)."""

    def __init__(self, M=100, eta=0.1, max_derinlik=3, lam=0.0, min_yaprak=1, sk_tohum=None, tol=0.0):
        self.M, self.eta, self.max_derinlik, self.lam, self.min_yaprak = M, eta, max_derinlik, lam, min_yaprak
        self.sk_tohum = sk_tohum                               # verilirse sklearn'ün öznitelik sırası
        self.tol = tol                                         # > 0: göreli farkı tol'dan küçük kazanç = eşit

    def fit(self, X, y, izle=()):
        """izle: [(X, y), ...] — her aşamadan sonra RMSE kaydedilir (öğrenme eğrisi)."""
        self.F0 = y.mean()                                     # 1. F0 = argmin sum (y - c)^2 / 2
        F = np.full(len(y), self.F0)
        Fi = [np.full(len(yy), self.F0) for _, yy in izle]
        self.agaclar, self.egitim_rmse = [], []
        self.izle_rmse = [[] for _ in izle]
        rs = None if self.sk_tohum is None else np.random.RandomState(self.sk_tohum)
        for m in range(self.M):
            r = y - F                                          # 2(a) sözde artık = -dl/dF, l = (y-F)^2/2
            sira = None if rs is None else SklearnSirasi(rs.randint(0, 2 ** 31 - 1), X.shape[1])
            agac = RegresyonAgaci(self.max_derinlik, self.min_yaprak, self.lam, sira, self.tol).fit(X, r)  # 2(b,c)
            F = F + self.eta * agac.predict(X)                 # 2(d) büzülmeli güncelleme
            self.agaclar.append(agac)
            self.egitim_rmse.append(np.sqrt(np.mean((y - F) ** 2)))
            for k, (XX, yy) in enumerate(izle):
                Fi[k] = Fi[k] + self.eta * agac.predict(XX)
                self.izle_rmse[k].append(np.sqrt(np.mean((yy - Fi[k]) ** 2)))
        return self

    def predict(self, X, M=None):
        F = np.full(len(X), self.F0)
        for agac in self.agaclar[:M]:
            F = F + self.eta * agac.predict(X)
        return F


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def f32(X):
    """sklearn ve xgboost X'i float32'ye çevirir; bizim ağacımız aynı sayıları görsün."""
    return np.asarray(X, dtype=np.float32).astype(np.float64)


def sk_gbr(M, eta, derinlik=3, tohum=0, **kw):
    return GradientBoostingRegressor(n_estimators=M, learning_rate=eta, max_depth=derinlik,
                                     subsample=1.0, random_state=tohum, **kw)


def xgb_reg(M, eta, lam, F0, derinlik=3):
    return xgb.XGBRegressor(n_estimators=M, learning_rate=eta, max_depth=derinlik, reg_lambda=lam,
                            reg_alpha=0.0, gamma=0.0, min_child_weight=1.0, subsample=1.0,
                            colsample_bytree=1.0, tree_method="exact", base_score=F0,
                            objective="reg:squarederror", n_jobs=1, random_state=0)


def md_tablo(baslik, satirlar):
    print("| " + " | ".join(baslik) + " |")
    print("|" + "---|" * len(baslik))
    for s in satirlar:
        print("| " + " | ".join(str(v) for v in s) + " |")


# ===================================================================== 1. Elle örnek
print("=== 1. Elle örnek: x = 1..6, y = (1, 3, 2, 6, 7, 5), kütük (derinlik 1) ===")
x6 = np.arange(1.0, 7.0).reshape(-1, 1)
y6 = np.array([1.0, 3.0, 2.0, 6.0, 7.0, 5.0])
F0 = y6.mean()
r0 = y6 - F0
print(f"F0 = ortalama = {F0:.6f}; r = y - F0 = {r0}; SSE0 = sum r^2 = {np.sum(r0 ** 2):.6f}")
for lam in (0.0, 1.0):
    print(f"lambda = {lam}: eşik | n_L | S_L | S_R | kazanç = S_L^2/(n_L+lam) + S_R^2/(n_R+lam) - S^2/(n+lam)")
    S = r0.sum()
    for k in range(1, 6):
        SL, SR = r0[:k].sum(), r0[k:].sum()
        print(f"  {k + 0.5:.1f} | {k} | {SL: .1f} | {SR: .1f} | "
              f"{SL ** 2 / (k + lam) + SR ** 2 / (6 - k + lam) - S ** 2 / (6 + lam):.6f}")
    kok = RegresyonAgaci(max_derinlik=1, lam=lam).fit(x6, r0)
    print(f"  ağacın eşiği = {kok.esik[0]:.1f}, kazanç = {kok.kazanc[0]:.6f}, "
          f"yaprak w = ({kok.deger[1]:.6f}, {kok.deger[2]:.6f})")
    for eta in (1.0, 0.5):
        F1 = F0 + eta * kok.predict(x6)
        print(f"  eta = {eta}: F1 = {F1}  SSE1 = {np.sum((y6 - F1) ** 2):.6f}")
sk1 = sk_gbr(1, 0.5, derinlik=1).fit(x6, y6)
xg1 = xgb_reg(1, 0.5, 1.0, F0, derinlik=1).fit(x6, y6)
print("sklearn (lambda = 0, eta = 0.5) F1 =", sk1.predict(x6))
print("xgboost (lambda = 1, eta = 0.5) F1 =", xg1.predict(x6).astype(float))
print("2. aşama (lambda = 0, eta = 0.5): r1 =", y6 - GBM(1, 0.5, 1).fit(x6, y6).predict(x6),
      " F2 =", GBM(2, 0.5, 1).fit(x6, y6).predict(x6))

# ===================================================================== 2. Veri
print("\n=== 2. Veri: make_friedman1(N=2000, d=10, noise=1.0, random_state=0) ===")
X, y = make_friedman1(n_samples=2000, n_features=10, noise=1.0, random_state=0)
sira = np.random.default_rng(0).permutation(len(y))
egt, dog, tst = sira[:1200], sira[1200:1600], sira[1600:]
Xe, ye, Xd, yd, Xt, yt = X[egt], y[egt], X[dog], y[dog], X[tst], y[tst]
Xe32, Xd32, Xt32 = f32(Xe), f32(Xd), f32(Xt)
print(f"eğitim {len(ye)}, doğrulama {len(yd)}, test {len(yt)}; y ortalama {ye.mean():.4f}, "
      f"y std {ye.std():.4f}; gürültü std 1 => en iyi beklenen RMSE ~ 1")

# ===================================================================== 3. Çıktı 1
M, ETA, DER = 500, 0.1, 3
print(f"\n=== 3. Çıktı 1: tahmin farkı (M = {M}, eta = {ETA}, derinlik = {DER}, subsample = 1, lambda = 0) ===")


def yapi_ayni(a, e):
    """Bizim ağaç ile sklearn ağacı: aynı düğüm sırası, öznitelik ve eşik."""
    f = np.where(e.tree_.feature < 0, -1, e.tree_.feature)
    return len(f) == len(a.oz) and np.array_equal(a.oz, f) and \
        np.array_equal(a.esik[a.oz >= 0], e.tree_.threshold[f >= 0])


sk = sk_gbr(M, ETA, DER).fit(Xe, ye)                           # random_state = 0
p_sk = sk.predict(Xt)
biz_basit = GBM(M, ETA, DER).fit(Xe32, ye)                     # öznitelik sırası 0, 1, 2, ...
biz = GBM(M, ETA, DER, sk_tohum=0).fit(Xe32, ye, izle=[(Xt32, yt)])   # sklearn'ün sırası
satir = []
for ad, g in (("sıfırdan, basit sıra", biz_basit), ("sıfırdan, sklearn sırası", biz)):
    p = g.predict(Xt32)
    ayni = sum(yapi_ayni(a, e) for a, e in zip(g.agaclar, sk.estimators_[:, 0]))
    satir.append([ad, f"{np.max(np.abs(p - p_sk)):.3e}", f"{np.mean(np.abs(p - p_sk)):.3e}",
                  f"{np.max(np.abs(g.predict(Xe32) - sk.predict(Xe))):.3e}", f"{ayni}/{M}", f"{rmse(yt, p):.6f}"])
satir.append(["sklearn GradientBoostingRegressor", "—", "—", "—", "—", f"{rmse(yt, p_sk):.6f}"])
md_tablo(["uygulama", "en büyük mutlak fark (test)", "ortalama mutlak fark (test)",
          "en büyük mutlak fark (eğitim)", "yapısı aynı ağaç", "test RMSE"], satir)
fark_sk = np.max(np.abs(biz.predict(Xt32) - p_sk))
print(f"eşik 1e-10 (sklearn sırası): {'geçti' if fark_sk <= 1e-10 else 'KALDI'}")

# ===================================================================== 4. Farkın kaynakları
print("\n=== 4. Farkın kaynakları ve giderilmesi ===")
# 4a. float32: sklearn X'i float32'ye çevirir
biz64 = GBM(M, ETA, DER, sk_tohum=0).fit(Xe, ye)
farkli_es = sum(not np.array_equal(a.esik, b.esik, equal_nan=True) for a, b in zip(biz64.agaclar, biz.agaclar))
print(f"4a. float64 X ile (float32'ye çevirmeden): en büyük test farkı = "
      f"{np.max(np.abs(biz64.predict(Xt) - p_sk)):.3e}; eşikleri farklı ağaç = {farkli_es}/{M}; "
      f"en büyük eşik farkı = {max(np.nanmax(np.abs(a.esik - b.esik)) for a, b in zip(biz64.agaclar, biz.agaclar)):.2e}")
# 4b. friedman_mse: Friedman (2001) iyileşmesi = n_L n_R / n (ort_L - ort_R)^2 = SSE düşüşü
r = ye - ye.mean()
rs = r[np.argsort(Xe32[:, 0], kind="stable")]
n = len(rs)
nL = np.arange(1, n)
SL = np.cumsum(rs)[:-1]
SR = rs.sum() - SL
sse_dusus = SL ** 2 / nL + SR ** 2 / (n - nL) - rs.sum() ** 2 / n
friedman = nL * (n - nL) / n * (SL / nL - SR / (n - nL)) ** 2
print(f"4b. kökte öznitelik 0, {n - 1} eşik: en büyük |friedman - SSE düşüşü| / SSE0 = "
      f"{np.max(np.abs(friedman - sse_dusus)) / np.sum(rs ** 2):.3e}; argmax aynı: "
      f"{int(np.argmax(friedman)) == int(np.argmax(sse_dusus))}")
with warnings.catch_warnings(record=True) as uy:
    warnings.simplefilter("always")
    sk_fr = sk_gbr(M, ETA, DER, criterion="friedman_mse").fit(Xe, ye)
print(f"    criterion='friedman_mse' (1.9.1): uyarı = {uy[0].category.__name__ if uy else 'yok'}; "
      f"tahmin farkı varsayılana göre = {np.max(np.abs(sk_fr.predict(Xt) - p_sk)):.3e}")
# 4c. eşit kazanç: basit sırada ilk ayrılan ağaç ve düğüm
m = next(i for i, (a, e) in enumerate(zip(biz_basit.agaclar, sk.estimators_[:, 0])) if not yapi_ayni(a, e))
a, e = biz_basit.agaclar[m], sk.estimators_[m, 0]
t = next(i for i in range(len(a.oz)) if a.oz[i] != max(e.tree_.feature[i], -1))
idx = e.decision_path(Xe32).tocsc()[:, t].nonzero()[0]        # bu düğüme düşen eğitim örnekleri
r = ye - biz_basit.predict(Xe32, m)                            # m. ağacın hedefi: sözde artık
print(f"4c. basit sırada ilk ayrılan ağaç m = {m + 1}, düğüm {t}, düğümdeki örnek sayısı = {len(idx)}")
print(f"    bizim seçim: x{a.oz[t]} | sklearn seçimi: x{e.tree_.feature[t]}")
agac_t = RegresyonAgaci(1)
ST = r[idx].sum()
satir = []
for j in range(Xe32.shape[1]):
    P, _, esik = agac_t._oznitelik_dene(Xe32, r, idx, j, ST)
    sol = idx[Xe32[idx, j] <= esik]
    satir.append([f"x{j}", f"{P - ST ** 2 / len(idx):.12f}", len(sol), (str(sorted(sol.tolist())) if len(idx) <= 10 else "—")])
md_tablo(["öznitelik", "en iyi kazanç", "n_L", "sol çocuktaki örnekler"], satir)
ayri = sum(not yapi_ayni(a, e) for a, e in zip(biz_basit.agaclar, sk.estimators_[:, 0]))
print(f"    basit sırada yapısı farklı ağaç: {ayri}/{M}")
satir = []
for tohum in (0, 1, 2):
    skT = sk_gbr(M, ETA, DER, tohum=tohum).fit(Xe, ye)
    bT = GBM(M, ETA, DER, sk_tohum=tohum).fit(Xe32, ye)
    satir.append([tohum, f"{np.max(np.abs(biz_basit.predict(Xt32) - skT.predict(Xt))):.3e}",
                  f"{np.max(np.abs(bT.predict(Xt32) - skT.predict(Xt))):.3e}",
                  f"{rmse(yt, skT.predict(Xt)):.6f}"])
md_tablo(["random_state", "fark: basit sıra", "fark: sklearn sırası (aynı tohum)", "sklearn test RMSE"], satir)
# 4d. toplama sırası: sklearn sırasıyla ama düğüm toplamı np.sum ve bölmede özgün dizi düzeni
SK_DIZI = False
b_d = GBM(M, ETA, DER, sk_tohum=0).fit(Xe32, ye)
SK_DIZI = True
ayri = sum(not yapi_ayni(a, e) for a, e in zip(b_d.agaclar, sk.estimators_[:, 0]))
print(f"4d. sklearn sırası, ama toplam np.sum ve özgün dizi düzeni: yapısı farklı ağaç {ayri}/{M}, "
      f"en büyük test farkı {np.max(np.abs(b_d.predict(Xt32) - p_sk)):.3e}")

# ===================================================================== 5. lambda > 0: xgboost
print("\n=== 5. XGBoost biçimli yaprak ağırlığı: lambda ile xgboost (exact) karşılaştırması ===")
satir = []
for lam in (0.0, 1.0, 10.0):
    xg = xgb_reg(M, ETA, lam, float(ye.mean())).fit(Xe, ye)
    px = xg.predict(Xt).astype(float)
    b0 = GBM(M, ETA, DER, lam=lam).fit(Xe32, ye)
    bt = GBM(M, ETA, DER, lam=lam, tol=1e-9).fit(Xe32, ye)
    pb = bt.predict(Xt32)
    satir.append([lam, f"{np.max(np.abs(b0.predict(Xt32) - px)):.2e}", f"{np.max(np.abs(pb - px)):.2e}",
                  f"{rmse(yt, pb):.6f}", f"{rmse(yt, px):.6f}",
                  f"{np.mean([np.mean(np.abs(a.deger[a.oz < 0])) for a in bt.agaclar]):.4f}",
                  f"{np.mean([np.sum(a.oz < 0) for a in bt.agaclar]):.2f}"])
    if lam == 1.0:
        bl1, xg1, fark_xg = bt, xg, np.max(np.abs(pb - px))
md_tablo(["lambda", "en büyük fark (tol = 0)", "en büyük fark (tol = 1e-9)", "test RMSE sıfırdan",
          "test RMSE xgboost", "ortalama |w|", "ortalama yaprak sayısı"], satir)
print(f"eşik 1e-4 (xgboost tahmini float32), lambda = 1, tol = 1e-9: {'geçti' if fark_xg < 1e-4 else 'KALDI'}")
dokum = xg1.get_booster().get_dump(with_stats=True)[0].splitlines()
a0 = bl1.agaclar[0]
print("xgboost ilk ağaç dökümü (lambda = 1), kök ve ilk yaprak:")
print("   ", dokum[0].strip())
yaprak_satir = next(s for s in dokum if "leaf=" in s)
print("   ", yaprak_satir.strip())
ilk_yaprak = np.flatnonzero(a0.oz < 0)[0]
print(f"bizim kök: x{a0.oz[0]} <= {a0.esik[0]:.6f}, kazanç (1/2'siz) = {a0.kazanc[0]:.4f}, n = {a0.n[0]}")
print(f"bizim ilk yaprak: w = {a0.deger[ilk_yaprak]:.6f}, eta * w = {ETA * a0.deger[ilk_yaprak]:.6f}, "
      f"n = {a0.n[ilk_yaprak]}")

# ===================================================================== 6. Çıktı 2: öğrenme eğrisi
print("\n=== 6. Çıktı 2: aşamaya göre eğitim ve test RMSE ===")
sk_egt = np.array([rmse(ye, p) for p in sk.staged_predict(Xe)])
sk_tst = np.array([rmse(yt, p) for p in sk.staged_predict(Xt)])
biz_egt, biz_tst = np.array(biz.egitim_rmse), np.array(biz.izle_rmse[0])
print(f"eğri farkı (en büyük): eğitim {np.max(np.abs(biz_egt - sk_egt)):.2e}, test {np.max(np.abs(biz_tst - sk_tst)):.2e}")
md_tablo(["aşama", "eğitim sıfırdan", "eğitim sklearn", "test sıfırdan", "test sklearn"],
         [[m, f"{biz_egt[m - 1]:.4f}", f"{sk_egt[m - 1]:.4f}", f"{biz_tst[m - 1]:.4f}", f"{sk_tst[m - 1]:.4f}"]
          for m in (1, 10, 50, 100, 200, 300, 500)])
fig, ax = plt.subplots(figsize=(7.5, 4.2))
asama = np.arange(1, M + 1)
ax.plot(asama, biz_egt, color="#1f5fbf", lw=3.2, label="eğitim, sıfırdan")
ax.plot(asama, sk_egt, color="#9cc0f0", lw=1.2, ls="--", label="eğitim, sklearn")
ax.plot(asama, biz_tst, color="#c2571a", lw=3.2, label="test, sıfırdan")
ax.plot(asama, sk_tst, color="#f5d0a0", lw=1.2, ls="--", label="test, sklearn")
ax.axhline(1.0, color="gray", lw=0.8, ls=":")
ax.text(1.1, 1.03, "gürültü std = 1", ha="left", va="bottom", fontsize=8, color="gray")
ax.set_xscale("log")
ax.set_xlabel("aşama sayısı m (log ölçek)")
ax.set_ylabel("RMSE")
ax.set_title(f"Friedman 1: kare kayıplı GB, η = {ETA}, derinlik {DER}")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0009_ogrenme_egrisi.png", dpi=130)
plt.close(fig)

# ===================================================================== 7. Çıktı 3: öğrenme oranı
print("\n=== 7. Çıktı 3: öğrenme oranına göre en iyi aşama (doğrulama RMSE ile seçilir) ===")
satir, egriler = [], {}
for eta, Mmax in ((0.3, 1000), (0.1, 1500), (0.03, 3000)):
    g = GBM(Mmax, eta, DER, sk_tohum=0).fit(Xe32, ye, izle=[(Xd32, yd), (Xt32, yt)])
    dv, ts = np.array(g.izle_rmse[0]), np.array(g.izle_rmse[1])
    m_iyi = int(np.argmin(dv)) + 1
    s = sk_gbr(Mmax, eta, DER).fit(Xe, ye)
    sdv = np.array([rmse(yd, p) for p in s.staged_predict(Xd)])
    egriler[eta] = dv
    satir.append([eta, Mmax, m_iyi, f"{dv[m_iyi - 1]:.4f}", f"{ts[m_iyi - 1]:.4f}", f"{ts[-1]:.4f}",
                  int(np.argmin(sdv)) + 1, f"{eta * m_iyi:.1f}"])
md_tablo(["eta", "M_max", "en iyi m (doğrulama)", "doğrulama RMSE", "test RMSE (en iyi m)",
          "test RMSE (M_max)", "sklearn en iyi m", "eta * m"], satir)
fig, ax = plt.subplots(figsize=(7.5, 4.0))
for (eta, dv), renk in zip(egriler.items(), ("#c2571a", "#1f5fbf", "#1a7f37")):
    ax.plot(np.arange(1, len(dv) + 1), dv, color=renk, lw=1.8, label=f"η = {eta}")
    m_iyi = int(np.argmin(dv)) + 1
    ax.plot(m_iyi, dv[m_iyi - 1], "o", color=renk)
ax.set_xscale("log")
ax.set_ylim(1.3, 3.0)
ax.set_xlabel("aşama sayısı m (log ölçek)")
ax.set_ylabel("doğrulama RMSE")
ax.set_title("Büzülme ve ağaç sayısı ödünleşimi (nokta: en iyi m)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0009_ogrenme_orani.png", dpi=130)
plt.close(fig)

# ===================================================================== 8. Çıktı 4: süre ve profil
print(f"\n=== 8. Çıktı 4: eğitim süresi (M = {M}, 3 tekrarın en küçüğü) ve profil ===")


def sure(f):
    t = []
    for _ in range(3):
        b = time.perf_counter()
        f()
        t.append(time.perf_counter() - b)
    return min(t)


t_biz = sure(lambda: GBM(M, ETA, DER).fit(Xe32, ye))
t_bizs = sure(lambda: GBM(M, ETA, DER, sk_tohum=0).fit(Xe32, ye))
t_sk = sure(lambda: sk_gbr(M, ETA, DER).fit(Xe, ye))
t_xg = sure(lambda: xgb_reg(M, ETA, 0.0, float(ye.mean())).fit(Xe, ye))
md_tablo(["uygulama", "süre (sn)", "sıfırdan (basit) / bu"], [
    ["sıfırdan, basit sıra (NumPy)", f"{t_biz:.3f}", "1.0"],
    ["sıfırdan, sklearn sırası", f"{t_bizs:.3f}", f"{t_biz / t_bizs:.1f}"],
    ["sklearn GradientBoostingRegressor", f"{t_sk:.3f}", f"{t_biz / t_sk:.1f}"],
    ["xgboost exact, n_jobs=1", f"{t_xg:.3f}", f"{t_biz / t_xg:.1f}"],
])
pr = cProfile.Profile()
pr.enable()
GBM(M, ETA, DER).fit(Xe32, ye)
pr.disable()
st = pstats.Stats(pr)
toplam = st.total_tt
satir = []
for (dosya, _, ad), (cc, nc, tt, ct, _) in sorted(st.stats.items(), key=lambda kv: -kv[1][2])[:6]:
    etiket = ad if dosya == "~" else f"{Path(dosya).name}:{ad}"
    satir.append([etiket, nc, f"{tt:.3f}", f"{ct:.3f}"])
md_tablo(["fonksiyon", "çağrı", "kendi süresi (sn)", "toplam süre (sn)"], satir)
kum = {ad: ct for (d, _, ad), (_, _, _, ct, _) in st.stats.items() if d.endswith("0009_gbm_sifirdan.py")}
print(f"profil toplamı = {toplam:.3f} sn; _en_iyi_bolme (bölme araması) = {kum['_en_iyi_bolme']:.3f} sn "
      f"= %{100 * kum['_en_iyi_bolme'] / toplam:.1f}")
print(f"predict (ağaçta gezinme) = {kum['predict']:.3f} sn = %{100 * kum['predict'] / toplam:.1f}")

print("\nPNG:", "0009_ogrenme_egrisi.png", "0009_ogrenme_orani.png")
print(f"süre: {time.perf_counter() - BASLA:.1f} sn")
