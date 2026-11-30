"""Ders 0006 — Gradient boosting: fonksiyon uzayında gradyan inişi (gradient_boosting).

Bölümler:
  1. Elle örnek: 6 noktalı ikili veri; F0 = log-odds, sözde artık, kök (stump) bölmesi,
     Newton yaprak değeri, tam doğru araması; sklearn GradientBoostingClassifier ile tek aşama
  2. AdaBoost.M1 = üstel kayıplı ileri aşamalı model: ağırlıklar, alpha = 2*beta, karar aynı
  3. Sözde artıklar (kare, mutlak, Huber, log) sonlu farkla; F0'ın kaybı en aza indirmesi
  4. Log-kayıplı gradient boosting sıfırdan (Ders 0004 ağacının aynısı) ve sklearn ile olasılık farkı;
     kare, mutlak ve Huber kayıplı regresyonda sklearn GradientBoostingRegressor ile tahmin farkı
  5. Büzülme: öğrenme oranı eta ile ağaç sayısı ödünleşimi; eğitim ve doğrulama kaybı; erken durdurma
  6. Stokastik gradient boosting (satır alt örnekleme)
  7. Bagging ve boosting: benzetimle yanlılık^2 ve varyans
Yalnız CPU, tohum sabit. Grafikler PNG (kod/cikti/0006_*.png).
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, special, stats
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
BASLA = time.perf_counter()
ESIK_X = 1e-7                              # sklearn FEATURE_THRESHOLD: bu farktan küçük değerler "eşit"


# ---------------------------------------------------------------- Ders 0004'teki ağacın aynısı
class RegresyonAgaci:
    """Kare hatalı CART regresyon ağacı (Ders 0004'teki ağacın aynısı; arayüz fit/predict).

    Bölme araması: düğümdeki örnekler her öznitelikte sıralanır; önek toplamlarıyla
    her eşik için SSE düşüşü S_L^2/n_L + S_R^2/n_R - S^2/n tek geçişte hesaplanır.
    Eşik, iki komşu değerin orta noktasıdır (sklearn gibi). apply(X): yaprak numarası.
    """

    def __init__(self, max_derinlik=3, min_yaprak=1):
        self.max_derinlik, self.min_yaprak = max_derinlik, min_yaprak

    def fit(self, X, y):
        self.ozellik, self.esik, self.sol, self.sag, self.deger = [], [], [], [], []
        self._buyut(X, y, np.arange(len(y)), 0)
        self.ozellik = np.array(self.ozellik)
        self.esik = np.array(self.esik)
        self.sol, self.sag = np.array(self.sol), np.array(self.sag)
        self.deger = np.array(self.deger, dtype=float)
        return self

    def _yeni_dugum(self, deger):
        for liste, v in ((self.ozellik, -1), (self.esik, 0.0), (self.sol, -1), (self.sag, -1),
                         (self.deger, deger)):
            liste.append(v)
        return len(self.deger) - 1

    def _en_iyi_bolme(self, X, y, idx):
        n = len(idx)
        S = y[idx].sum()
        en_iyi = (0.0, -1, 0.0, None)                          # (kazanç, öznitelik, eşik, sol indeksler)
        nl = np.arange(1, n)                                    # sol çocuktaki örnek sayısı
        for j in range(X.shape[1]):
            sira = idx[np.argsort(X[idx, j], kind="stable")]
            xs, ys = X[sira, j], y[sira]
            SL = np.cumsum(ys)[:-1]                             # önek toplamı: sol çocuğun toplamı
            kazanc = SL ** 2 / nl + (S - SL) ** 2 / (n - nl) - S ** 2 / n
            gecerli = (xs[1:] > xs[:-1] + ESIK_X) & (nl >= self.min_yaprak) & (n - nl >= self.min_yaprak)
            if not gecerli.any():
                continue
            kazanc = np.where(gecerli, kazanc, -np.inf)
            k = int(np.argmax(kazanc))
            if kazanc[k] > en_iyi[0] + 1e-12 or en_iyi[1] < 0:
                en_iyi = (kazanc[k], j, xs[k] / 2.0 + xs[k + 1] / 2.0, sira[:k + 1])
        return en_iyi

    def _buyut(self, X, y, idx, derinlik):
        dugum = self._yeni_dugum(y[idx].mean())                 # yaprak değeri: ortalama
        if derinlik >= self.max_derinlik or len(idx) < 2 or y[idx].var() <= np.finfo(float).eps:
            return dugum
        kazanc, j, t, sol_idx = self._en_iyi_bolme(X, y, idx)
        if j < 0:
            return dugum
        sag_idx = np.setdiff1d(idx, sol_idx)
        self.ozellik[dugum], self.esik[dugum] = j, t
        self.sol[dugum] = self._buyut(X, y, np.sort(sol_idx), derinlik + 1)
        self.sag[dugum] = self._buyut(X, y, sag_idx, derinlik + 1)
        return dugum

    def apply(self, X):
        dugum = np.zeros(len(X), dtype=int)
        while True:
            ic = self.ozellik[dugum] >= 0                      # iç düğümdeki örnekler
            if not ic.any():
                return dugum
            d = dugum[ic]
            git_sol = X[ic, self.ozellik[d]] <= self.esik[d]
            dugum[ic] = np.where(git_sol, self.sol[d], self.sag[d])

    def predict(self, X):
        return self.deger[self.apply(X)]


# ---------------------------------------------------------------- kayıplar, sözde artıklar, F0
def sigmoid(F):
    return special.expit(F)


def alt_yuzdelik(a, q):
    """sklearn _weighted_percentile(a, 1, 100q) ile aynı: kümülatif ağırlığın q*n'e ulaştığı ilk değer."""
    s = np.sort(a)
    k = np.searchsorted(np.arange(1, len(s) + 1, dtype=float), q * len(s))
    return s[min(k, len(s) - 1)]


def kayip(tur, y, F, delta=None):
    """Örnek başına kayıp l(y, F). Kare ve Huber sklearn gibi 1/2 çarpanlı."""
    u = y - F
    if tur == "kare":
        return 0.5 * u ** 2
    if tur == "mutlak":
        return np.abs(u)
    if tur == "huber":
        return np.where(np.abs(u) <= delta, 0.5 * u ** 2, delta * (np.abs(u) - 0.5 * delta))
    if tur == "log":                                           # y in {0,1}, F = log-odds
        return np.logaddexp(0.0, F) - y * F
    raise ValueError(tur)


def sozde_artik(tur, y, F, delta=None):
    """r = -dl/dF (ESL Tablo 10.2; log-kayıpta y - p)."""
    u = y - F
    if tur == "kare":
        return u
    if tur == "mutlak":
        return np.sign(u)
    if tur == "huber":
        return np.where(np.abs(u) <= delta, u, delta * np.sign(u))
    if tur == "log":
        return y - sigmoid(F)
    raise ValueError(tur)


def baslangic(tur, y):
    """F0 = argmin_gamma sum l(y_i, gamma): ortalama, medyan (sklearn: alt medyan), log-odds."""
    if tur == "kare":
        return y.mean()
    if tur in ("mutlak", "huber"):                             # Huber'de sklearn de medyanı kullanır
        return alt_yuzdelik(y, 0.5)
    if tur == "log":
        return np.log(y.mean() / (1 - y.mean()))
    raise ValueError(tur)


def yaprak_degeri(tur, y, F, r, delta=None):
    """Yaprakta doğru araması: gamma = argmin sum l(y_i, F_i + gamma) (tam ya da yaklaşık)."""
    if tur == "kare":
        return r.mean()                                        # tam çözüm: artık ortalaması
    if tur == "mutlak":
        return alt_yuzdelik(y - F, 0.5)                        # tam çözüm: artık medyanı
    if tur == "huber":                                         # Friedman (2001) tek adım yaklaşımı
        u = y - F
        med = alt_yuzdelik(u, 0.5)
        fark = u - med
        return med + np.mean(np.sign(fark) * np.minimum(delta, np.abs(fark)))
    if tur == "log":                                           # Newton adımı sum r / sum p(1-p)
        p = y - r
        pay, payda = r.sum(), np.sum(p * (1 - p))
        return 0.0 if abs(payda) < 1e-150 else pay / payda
    raise ValueError(tur)


class GradientBoosting:
    """ESL Algoritma 10.3 + büzülme (10.41) + satır alt örnekleme (stokastik GB)."""

    def __init__(self, kayip="log", M=100, eta=0.1, max_derinlik=3, min_yaprak=1, alt_orn=1.0,
                 huber_alfa=0.9, tohum=0):
        self.tur, self.M, self.eta, self.max_derinlik = kayip, M, eta, max_derinlik
        self.min_yaprak = min_yaprak
        self.alt_orn, self.huber_alfa, self.tohum = alt_orn, huber_alfa, tohum

    def fit(self, X, y, X_val=None, y_val=None):
        rng = np.random.default_rng(self.tohum)
        N = len(y)
        self.F0 = baslangic(self.tur, y)
        F = np.full(N, self.F0)                                # eğitim kümesinde F_{m-1}(x_i)
        Fv = None if X_val is None else np.full(len(y_val), self.F0)
        self.agaclar, self.egitim_kaybi, self.dogrulama_kaybi = [], [], []
        for m in range(self.M):
            delta = None
            if self.tur == "huber":                            # delta_m = alfa-kuantili |y - F|
                delta = alt_yuzdelik(np.abs(y - F), self.huber_alfa)
            r = sozde_artik(self.tur, y, F, delta)             # 2(a) sözde artık
            if self.alt_orn < 1.0:                             # stokastik GB: yerine koymadan alt örnek
                sec = np.sort(rng.choice(N, int(self.alt_orn * N), replace=False))
            else:
                sec = np.arange(N)
            agac = RegresyonAgaci(self.max_derinlik, self.min_yaprak).fit(X[sec], r[sec])    # 2(b) ağacı r'ye uydur
            yaprak = agac.apply(X[sec])
            for j in np.unique(yaprak):                        # 2(c) her yaprakta doğru araması
                b = sec[yaprak == j]
                agac.deger[j] = yaprak_degeri(self.tur, y[b], F[b], r[b], delta)
            F = F + self.eta * agac.predict(X)                 # 2(d) büzülmeli güncelleme (10.41)
            self.agaclar.append(agac)
            self.egitim_kaybi.append(kayip(self.tur, y, F, delta).mean())
            if Fv is not None:
                Fv = Fv + self.eta * agac.predict(X_val)
                self.dogrulama_kaybi.append(kayip(self.tur, y_val, Fv).mean())
        return self

    def karar(self, X, M=None):
        F = np.full(len(X), self.F0)
        for agac in self.agaclar[:M]:
            F = F + self.eta * agac.predict(X)
        return F

    def olasilik(self, X, M=None):
        return sigmoid(self.karar(X, M))


def esl_10_2(N, rng, gurultu=0.0):
    """ESL (10.2): X ~ N(0, I_10), y = 1 eğer sum x_j^2 > chi2_10(0.5); isteğe bağlı etiket gürültüsü.
    X float32'ye yuvarlanır: sklearn ağaçları X'i float32 kullanır; eşikler aynı çıksın."""
    X = rng.normal(size=(N, 10)).astype(np.float32).astype(np.float64)
    y = (np.sum(X ** 2, axis=1) > stats.chi2.ppf(0.5, 10)).astype(float)
    cevir = rng.random(N) < gurultu
    y[cevir] = 1 - y[cevir]
    return X, y


# ===================================================================== 1. Elle örnek
print("=== 1. Elle örnek: x = 1..6, y = (0, 1, 0, 1, 1, 1), log-kayıp ===")
x6 = np.arange(1.0, 7.0).reshape(-1, 1)
y6 = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 1.0])
F0 = baslangic("log", y6)
p0 = sigmoid(np.full(6, F0))
r0 = sozde_artik("log", y6, np.full(6, F0))
print(f"ortalama y = {y6.mean():.6f}  F0 = ln(ybar/(1-ybar)) = {F0:.6f}  p0 = {p0[0]:.6f}")
print("sözde artık r = y - p0 =", r0)
print(f"başlangıç ortalama log-kayıp = {kayip('log', y6, np.full(6, F0)).mean():.6f}")
print("eşik  n_L  S_L        S_R        SSE düşüşü")
S = r0.sum()
for k in range(1, 6):
    SL, SR = r0[:k].sum(), r0[k:].sum()
    print(f"{k + 0.5:.1f}   {k}   {SL: .6f}  {SR: .6f}  {SL**2/k + SR**2/(6-k) - S**2/6:.6f}")
kok = RegresyonAgaci(max_derinlik=1).fit(x6, r0)
print(f"ağacın seçtiği eşik = {kok.esik[0]:.1f}; yaprak ortalamaları (ağaç değeri) =",
      kok.deger[kok.sol[0]], kok.deger[kok.sag[0]])
for ad, maske in (("sol (x<=3,5)", x6[:, 0] <= 3.5), ("sağ (x>3,5)", x6[:, 0] > 3.5)):
    r_, p_ = r0[maske], p0[maske]
    newton = r_.sum() / np.sum(p_ * (1 - p_))
    print(f"  {ad}: sum r = {r_.sum(): .6f}  sum p(1-p) = {np.sum(p_ * (1 - p_)):.6f}  Newton gamma = {newton: .6f}")
# tam doğru araması: sol yaprakta kapalı biçim, sağda sonsuz
yL = y6[:3]
tam_sol = np.log(yL.mean() / (1 - yL.mean())) - F0
sonuc = optimize.minimize_scalar(lambda g: kayip("log", yL, F0 + g).sum(), bounds=(-10, 10), method="bounded")
print(f"  sol yaprak tam doğru araması: kapalı biçim {tam_sol:.6f}, sayısal {sonuc.x:.6f}")
for g in (1.5, 5.0, 10.0):
    print(f"  sağ yaprak (hep y=1), gamma = {g:4.1f}: yaprak kaybı toplamı = {kayip('log', y6[3:], F0 + g).sum():.6f}")
for eta in (1.0, 0.1):
    F1 = F0 + eta * np.where(x6[:, 0] <= 3.5, -1.5, 1.5)
    print(f"eta = {eta}: F1 sol = {F1[0]:.6f} p = {sigmoid(F1[0]):.6f} | F1 sağ = {F1[5]:.6f} "
          f"p = {sigmoid(F1[5]):.6f} | ortalama log-kayıp = {kayip('log', y6, F1).mean():.6f}")
sk1 = GradientBoostingClassifier(n_estimators=1, learning_rate=1.0, max_depth=1, random_state=0).fit(x6, y6)
benim1 = GradientBoosting("log", M=1, eta=1.0, max_derinlik=1).fit(x6, y6)
print("sklearn p =", sk1.predict_proba(x6)[:, 1])
print(f"benim p ile en büyük fark = {np.max(np.abs(sk1.predict_proba(x6)[:, 1] - benim1.olasilik(x6))):.2e}")

# ===================================================================== 2. AdaBoost
print("\n=== 2. AdaBoost.M1 ile üstel kayıplı ileri aşamalı model (ESL 10.9-10.15) ===")
rng = np.random.default_rng(1)
Xa, ya01 = esl_10_2(300, rng)
ya = 2 * ya01 - 1                                              # y in {-1, +1}


def kutuk_agirlikli(X, y, w):
    """Ağırlıklı sınıflandırma hatasını en aza indiren kütük (stump): G(x) = s * sign(x_j - t)."""
    en_iyi = (np.inf, 0, 0.0, 1)
    for j in range(X.shape[1]):
        sira = np.argsort(X[:, j])
        xs, ys, ws = X[sira, j], y[sira], w[sira]
        # solu -1, sağı +1 tahmin edersek hata: sol taraftaki +1'ler + sağ taraftaki -1'ler
        sol_arti = np.concatenate([[0], np.cumsum(ws * (ys > 0))])
        sag_eksi = np.concatenate([np.cumsum((ws * (ys < 0))[::-1])[::-1], [0]])
        hata = sol_arti + sag_eksi                             # k = soldaki örnek sayısı (0..N)
        for s, h in ((1, hata), (-1, w.sum() - hata)):
            k = int(np.argmin(h))
            if h[k] < en_iyi[0] - 1e-15:
                t = -np.inf if k == 0 else (xs[k - 1] + xs[k]) / 2 if k < len(xs) else np.inf
                en_iyi = (h[k], j, t, s)
    _, j, t, s = en_iyi
    return lambda Z: s * np.where(Z[:, j] > t, 1.0, -1.0)


M_ada = 50
w = np.full(len(ya), 1 / len(ya))                              # AdaBoost.M1 ağırlıkları
f = np.zeros(len(ya))                                          # ileri aşamalı modelin f_{m-1}
alfalar, betalar, w_fark, exp_kayip = [], [], [], []
f_ada = np.zeros(len(ya))
for m in range(M_ada):
    # ileri aşamalı model: w_i^(m) = exp(-y_i f_{m-1}(x_i)), (10.9)
    w_fsam = np.exp(-ya * f)
    w_fark.append(np.max(np.abs(w / w.sum() - w_fsam / w_fsam.sum())))
    G = kutuk_agirlikli(Xa, ya, w)
    g = G(Xa)
    err = np.sum(w * (g != ya)) / w.sum()                      # Algoritma 10.1, 2(b)
    alfa = np.log((1 - err) / err)                             # 2(c)
    w = w * np.exp(alfa * (g != ya))                           # 2(d)
    beta = 0.5 * np.log((1 - err) / err)                       # (10.12)
    sayisal = optimize.minimize_scalar(lambda b: np.sum(w_fsam * np.exp(-b * ya * g)),
                                       bounds=(0, 10), method="bounded").x
    if m < 3:
        print(f"m = {m + 1}: err = {err:.6f}  alfa = {alfa:.6f}  beta = {beta:.6f}  "
              f"2*beta = {2 * beta:.6f}  sayısal argmin beta = {sayisal:.6f}")
    f = f + beta * g                                           # f_m = f_{m-1} + beta G
    f_ada = f_ada + alfa * g
    alfalar.append(alfa)
    betalar.append(beta)
    exp_kayip.append(np.mean(np.exp(-ya * f)))
print(f"normalize ağırlık farkı (AdaBoost - ileri aşamalı), {M_ada} aşamada en büyük = {max(w_fark):.2e}")
print(f"en büyük |alfa - 2 beta| = {np.max(np.abs(np.array(alfalar) - 2 * np.array(betalar))):.2e}")
print(f"sign(sum alfa G) = sign(f_M) her noktada: {np.all(np.sign(f_ada) == np.sign(f))}")
print(f"üstel kayıp tekdüze azalıyor: {np.all(np.diff(exp_kayip) < 0)}  "
      f"(m=1: {exp_kayip[0]:.4f}, m={M_ada}: {exp_kayip[-1]:.4f}); eğitim hatası = {np.mean(np.sign(f) != ya):.4f}")

# ===================================================================== 3. Sözde artıklar ve F0
print("\n=== 3. Sözde artık = -dl/dF (sonlu farkla) ve F0 ===")
rng = np.random.default_rng(2)
yr = rng.normal(size=201) * 2                                 # tek sayı: medyan tek bir değer
Fr = rng.normal(size=201)
yb = (rng.random(201) < 0.3).astype(float)
h = 1e-6
for tur, yy in (("kare", yr), ("mutlak", yr), ("huber", yr), ("log", yb)):
    delta = 1.0
    FF = Fr.copy()
    if tur in ("mutlak", "huber"):                             # kırılma noktalarından uzak dur
        u = yy - FF
        FF[np.abs(u) < 1e-3] += 0.01
        FF[np.abs(np.abs(u) - delta) < 1e-3] += 0.01
    sayisal = -(kayip(tur, yy, FF + h, delta) - kayip(tur, yy, FF - h, delta)) / (2 * h)
    print(f"{tur:7s}: max |r_analitik - r_sayısal| = {np.max(np.abs(sozde_artik(tur, yy, FF, delta) - sayisal)):.2e}")
for tur, yy, formul in (("kare", yr, yr.mean()), ("mutlak", yr, np.median(yr)),
                        ("log", yb, np.log(yb.mean() / (1 - yb.mean())))):
    s_ = optimize.minimize_scalar(lambda g: kayip(tur, yy, np.full(len(yy), g)).sum(),
                                  bounds=(-10, 10), method="bounded", options={"xatol": 1e-10})
    print(f"F0 {tur:7s}: formül = {formul: .6f}  sayısal argmin = {s_.x: .6f}")
d_h = alt_yuzdelik(np.abs(yr - np.median(yr)), 0.9)
s_ = optimize.minimize_scalar(lambda g: kayip("huber", yr, np.full(len(yr), g), d_h).sum(),
                              bounds=(-10, 10), method="bounded", options={"xatol": 1e-10})
print(f"F0 huber  : medyan = {np.median(yr): .6f}  gerçek argmin (delta = {d_h:.4f}) = {s_.x: .6f}")

# ===================================================================== 4. sklearn ile karşılaştırma
print("\n=== 4. Log-kayıplı gradient boosting: sıfırdan ve sklearn ===")
rng = np.random.default_rng(0)
Xtr, ytr = esl_10_2(2000, rng, gurultu=0.1)
Xva, yva = esl_10_2(2000, rng, gurultu=0.1)
Xte, yte = esl_10_2(5000, rng, gurultu=0.1)
print(f"eğitim {len(ytr)}, doğrulama {len(yva)}, test {len(yte)}; pozitif oranı {ytr.mean():.4f}")
t0 = time.perf_counter()
# min_yaprak = 5: 2 örnekli düğümde her öznitelik aynı kazancı verir; sklearn eşitlikte
# öznitelik sırasını rastgele karıştırır, biz ilkini alırız. Bu eşitlikleri önlemek için.
benim = GradientBoosting("log", M=100, eta=0.1, max_derinlik=3, min_yaprak=5).fit(Xtr, ytr)
t_benim = time.perf_counter() - t0
t0 = time.perf_counter()
sk = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_leaf=5,
                                random_state=0).fit(Xtr, ytr)
t_sk = time.perf_counter() - t0
print(f"F0: benim {benim.F0:.10f}  sklearn {sk.init_.class_prior_[1]:.6f} -> log-odds "
      f"{np.log(sk.init_.class_prior_[1] / sk.init_.class_prior_[0]):.10f}")
fark_p = np.max(np.abs(benim.olasilik(Xte) - sk.predict_proba(Xte)[:, 1]))
fark_kayip = np.max(np.abs(2 * np.array(benim.egitim_kaybi) - sk.train_score_))   # train_score_ = 2 x log-kayıp
print(f"test olasılıkları en büyük fark = {fark_p:.2e}  (eşik 1e-8: {'GEÇTİ' if fark_p < 1e-8 else 'KALDI'})")
print(f"sklearn train_score_[0] = {sk.train_score_[0]:.6f}, benim ilk aşama log-kaybı = {benim.egitim_kaybi[0]:.6f}")
print(f"aşama aşama 2 x eğitim kaybı ile train_score_ en büyük farkı = {fark_kayip:.2e}")
print(f"süre: benim {t_benim:.2f} sn, sklearn {t_sk:.2f} sn")
ilk = benim.agaclar[0]
print("ilk ağaç: kök özniteliği", ilk.ozellik[0], "eşik", f"{ilk.esik[0]:.6f}",
      "| sklearn:", sk.estimators_[0, 0].tree_.feature[0], f"{sk.estimators_[0, 0].tree_.threshold[0]:.6f}")
print(f"test log-kayıp {kayip('log', yte, benim.karar(Xte)).mean():.6f}, "
      f"test hata oranı {np.mean((benim.olasilik(Xte) > 0.5) != yte):.4f}")

print("Regresyon (Friedman benzeri veri, M=50, eta=0.1, derinlik 3):")
rng = np.random.default_rng(3)
Xr = rng.random((501, 5)).astype(np.float32).astype(np.float64)
yreg = 10 * np.sin(np.pi * Xr[:, 0] * Xr[:, 1]) + 20 * (Xr[:, 2] - 0.5) ** 2 + 10 * Xr[:, 3] + 5 * Xr[:, 4] \
    + rng.standard_t(2, size=501)                              # ağır kuyruklu gürültü (t, 2 sd)
for tur, sk_ad in (("kare", "squared_error"), ("mutlak", "absolute_error"), ("huber", "huber")):
    b = GradientBoosting(tur, M=50, eta=0.1, max_derinlik=3, min_yaprak=5).fit(Xr, yreg)
    s = GradientBoostingRegressor(loss=sk_ad, n_estimators=50, learning_rate=0.1, max_depth=3,
                                  min_samples_leaf=5, alpha=0.9, random_state=0).fit(Xr, yreg)
    print(f"  {tur:7s}: F0 benim {b.F0: .6f} sklearn {float(np.ravel(s.init_.constant_)[0]): .6f} | "
          f"en büyük tahmin farkı = {np.max(np.abs(b.karar(Xr) - s.predict(Xr))):.2e}")
    if tur == "mutlak":
        # Hedef sign(u) yalnız -1, 0, +1 alır: birçok bölme aynı kazancı verir, ağaçlar eşitlikte ayrılabilir.
        # Yaprak hesabını yapıdan bağımsız denetle: sklearn'ün kendi ağacında her yaprak = artık medyanı mı?
        onceki = np.full(len(yreg), float(np.ravel(s.init_.constant_)[0]))
        en_buyuk = 0.0
        for m, sonraki in enumerate(s.staged_predict(Xr)):
            agac = s.estimators_[m, 0].tree_
            yaprak = s.estimators_[m, 0].apply(Xr)
            for j in np.unique(yaprak):
                medyan = alt_yuzdelik(yreg[yaprak == j] - onceki[yaprak == j], 0.5)
                en_buyuk = max(en_buyuk, abs(medyan - agac.value[j, 0, 0]))
            onceki = sonraki
        print(f"           sklearn ağaçlarında yaprak değeri - artık medyanı, 50 aşamada en büyük = {en_buyuk:.2e}")

# ===================================================================== 5. Büzülme ve erken durdurma
print("\n=== 5. Öğrenme oranı eta ile ağaç sayısı ödünleşimi (derinlik 3, en az 5 örnekli yaprak, M = 800) ===")
M_buyuk = 800
egriler = {}
print("eta    M*(doğrulama)  en küçük doğr. kaybı  M*'da test kaybı  M*'da test hatası  M=800 eğitim kaybı  M=800 doğr. kaybı")
for eta in (1.0, 0.3, 0.1, 0.03):
    gb = GradientBoosting("log", M=M_buyuk, eta=eta, max_derinlik=3, min_yaprak=5).fit(Xtr, ytr, Xva, yva)
    dk = np.array(gb.dogrulama_kaybi)
    Ms = int(np.argmin(dk)) + 1
    Ft = gb.karar(Xte, Ms)
    egriler[eta] = (np.array(gb.egitim_kaybi), dk, Ms)
    print(f"{eta:<5}  {Ms:6d}         {dk.min():.6f}              {kayip('log', yte, Ft).mean():.6f}"
          f"          {np.mean((Ft > 0) != yte):.4f}             {gb.egitim_kaybi[-1]:.6f}            {dk[-1]:.6f}")
    if eta == 0.1:
        gb01 = gb


def erken_durdur(dk, sabir):
    """Doğrulama kaybı 'sabir' aşama boyunca iyileşmezse dur; en iyi aşamayı döndür."""
    en_iyi, en_iyi_m = np.inf, 0
    for m, v in enumerate(dk, start=1):
        if v < en_iyi:
            en_iyi, en_iyi_m = v, m
        elif m - en_iyi_m >= sabir:
            return m, en_iyi_m
    return len(dk), en_iyi_m


for eta in (1.0, 0.1):
    dur, sec = erken_durdur(egriler[eta][1], sabir=50)
    print(f"erken durdurma (eta = {eta}, sabır 50): {dur}. aşamada durdu, seçilen M = {sec}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for eta, renk in zip((1.0, 0.3, 0.1, 0.03), ("C3", "C1", "C0", "C2")):
    egt, dk, Ms = egriler[eta]
    m = np.arange(1, M_buyuk + 1)
    ax[0].plot(m, egt, color=renk, label=f"η = {eta}")
    ax[1].plot(m, dk, color=renk, label=f"η = {eta} (M* = {Ms})")
    ax[1].plot(Ms, dk[Ms - 1], "o", color=renk, ms=5)
for a, bas in zip(ax, ("Eğitim log-kaybı", "Doğrulama log-kaybı")):
    a.set_xscale("log")
    a.set_xlabel("aşama sayısı M (log ölçek)")
    a.set_title(bas)
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
ax[0].set_ylabel("ortalama log-kayıp")
ax[0].set_ylim(0, 0.72)
fig.tight_layout()
fig.savefig(CIKTI / "0006_kayip_egrisi.png", dpi=130)
plt.close(fig)

# ===================================================================== 6. Stokastik GB
print("\n=== 6. Stokastik gradient boosting (eta = 0.1, derinlik 3, M = 800) ===")
print("alt örnek oranı  tohum  M*   en küçük doğr. kaybı  M*'da test kaybı  süre (sn)")
stok = {}
for s_oran in (1.0, 0.5):
    for tohum in ((0,) if s_oran == 1.0 else (0, 1, 2)):
        t0 = time.perf_counter()
        if s_oran == 1.0:
            gb, sure = gb01, None
        else:
            gb = GradientBoosting("log", M=M_buyuk, eta=0.1, max_derinlik=3, min_yaprak=5, alt_orn=s_oran,
                                  tohum=tohum).fit(Xtr, ytr, Xva, yva)
            sure = time.perf_counter() - t0
        dk = np.array(gb.dogrulama_kaybi)
        Ms = int(np.argmin(dk)) + 1
        stok[(s_oran, tohum)] = dk
        print(f"{s_oran:<15}  {tohum:5d}  {Ms:4d}  {dk.min():.6f}              "
              f"{kayip('log', yte, gb.karar(Xte, Ms)).mean():.6f}          {'—' if sure is None else f'{sure:.1f}'}")

# ===================================================================== 7. Bagging ve boosting
print("\n=== 7. Bagging ve boosting: yanlılık^2 ve varyans (1 boyutlu regresyon, 100 tekrar) ===")
rng = np.random.default_rng(7)
xg = np.linspace(0, 1, 200).reshape(-1, 1)
f_gercek = lambda x: np.sin(2 * np.pi * x[:, 0]) + 2 * x[:, 0]        # noqa: E731
R, Nb, T, sigma = 100, 100, 30, 0.5


def bagging(X, y, derinlik, T, rng):
    tahmin = np.zeros(len(xg))
    for _ in range(T):
        b = rng.integers(0, len(y), len(y))                   # bootstrap: yerine koyarak
        tahmin += RegresyonAgaci(derinlik).fit(X[b], y[b]).predict(xg)
    return tahmin / T


yontemler = {
    "tek kütük (derinlik 1)": lambda X, y, r: RegresyonAgaci(1).fit(X, y).predict(xg),
    "bagging, 30 kütük": lambda X, y, r: bagging(X, y, 1, T, r),
    "boosting, 100 kütük (eta 0.1)": lambda X, y, r: GradientBoosting("kare", M=100, eta=0.1,
                                                                      max_derinlik=1).fit(X, y).karar(xg),
    "tek derin ağaç": lambda X, y, r: RegresyonAgaci(30).fit(X, y).predict(xg),
    "bagging, 30 derin ağaç": lambda X, y, r: bagging(X, y, 30, T, r),
    "boosting, 100 derin ağaç (eta 0.1)": lambda X, y, r: GradientBoosting("kare", M=100, eta=0.1,
                                                                           max_derinlik=30).fit(X, y).karar(xg),
}
tahminler = {ad: np.zeros((R, len(xg))) for ad in yontemler}
for t in range(R):
    X_ = rng.random((Nb, 1))
    y_ = f_gercek(X_) + sigma * rng.normal(size=Nb)
    for ad, yontem in yontemler.items():
        tahminler[ad][t] = yontem(X_, y_, rng)
print("yöntem                               yanlılık^2   varyans    toplam (gürültü 0.25 hariç)")
bv = {}
for ad, P in tahminler.items():
    yan2 = np.mean((P.mean(axis=0) - f_gercek(xg)) ** 2)
    var = np.mean(P.var(axis=0))
    bv[ad] = (yan2, var)
    print(f"{ad:35s}  {yan2:.5f}      {var:.5f}    {yan2 + var:.5f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
adlar = list(bv)
kisa = ["kütük", "bagging\nkütük", "boosting\nkütük", "derin\nağaç", "bagging\nderin", "boosting\nderin"]
ax[0].bar(np.arange(6) - 0.2, [bv[a][0] for a in adlar], 0.4, label="yanlılık²", color="C0")
ax[0].bar(np.arange(6) + 0.2, [bv[a][1] for a in adlar], 0.4, label="varyans", color="C1")
ax[0].set_xticks(np.arange(6), kisa, fontsize=8)
ax[0].set_ylabel("ortalama (x ızgarası üzerinde)")
ax[0].set_title("100 tekrarda yanlılık² ve varyans")
ax[0].legend(fontsize=8)
ax[0].grid(axis="y", alpha=0.3)
for ad, renk in (("tek kütük (derinlik 1)", "C7"), ("boosting, 100 kütük (eta 0.1)", "C0"),
                 ("bagging, 30 derin ağaç", "C1")):
    ax[1].plot(xg[:, 0], tahminler[ad].mean(axis=0), color=renk, label=ad)
ax[1].plot(xg[:, 0], f_gercek(xg), "k--", lw=1, label="gerçek f(x)")
ax[1].set_title("Tekrarların ortalama tahmini")
ax[1].set_xlabel("x")
ax[1].legend(fontsize=7)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0006_yanlilik_varyans.png", dpi=130)
plt.close(fig)

print("\nPNG:", "0006_kayip_egrisi.png", "0006_yanlilik_varyans.png")
print(f"süre: {time.perf_counter() - BASLA:.1f} sn")
