"""Ders 0005 — Bagging ve rastgele orman (bagging_rastgele_orman).

Bölümler:
  1. Elle örnek: 5 noktalı veri, 3 bootstrap kümesi, 3 karar kütüğü, bagging ve OOB tahmini
  2. Bootstrap: (1 - 1/N)^N formülü, benzetim ve e^-1 sınırı
  3. Topluluk varyansı rho*s2 + (1 - rho)*s2/T: eşit ilişkili Gauss benzetimi; bootstrap ortalaması
  4. Regresyon ağacı (Ders 0004'teki CART araması yeniden yazıldı; m ve rastgele_esik eklendi): sklearn DecisionTreeRegressor ile tahmin farkı
  5. Bagging, rastgele orman ve ExtraTrees sıfırdan: ağaç sayısına göre test ve OOB hatası
  6. m'nin etkisi: ağaçlar arası korelasyon rho(x), tek ağaç varyansı, topluluk varyansı, yanlılık
  7. Öznitelik önemi: MDI'nın yüksek kardinaliteye yanlılığı, permütasyon öneminin ilişkili öznitelikte bölünmesi
  8. Rastgele orman olasılıklarının uçlardan içeri sıkışması
Yalnız CPU, tohum sabit, yaklaşık bir dakika. Grafikler PNG (kod/cikti/0005_*.png).
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import (ExtraTreesRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeRegressor

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
BASLA = time.perf_counter()


# ---------------------------------------------------------------- ortak araçlar
def f32(a):
    """Değerleri float32'ye yuvarlayıp float64 döndürür. sklearn ağaçları X'i float32'de tutar;
    aynı sayılarla çalışınca eşikler ve karşılaştırmalar birebir aynı olur."""
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def friedman1_mu(X):
    """make_friedman1'in gürültüsüz hedefi mu(x) (yalnız ilk 5 öznitelik etkili)."""
    return (10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2
            + 10 * X[:, 3] + 5 * X[:, 4])


def friedman1(n, rng, gurultu=1.0, p=10):
    """X ~ U[0,1]^p, y = mu(x) + N(0, gurultu^2). sklearn make_friedman1 ile aynı model."""
    X = f32(rng.uniform(size=(n, p)))
    return X, friedman1_mu(X) + gurultu * rng.normal(size=n)


def mse(a, b):
    return float(np.mean((a - b) ** 2))


# ---------------------------------------------------------------- regresyon ağacı (Ders 0004)
class RegresyonAgaci:
    """CART regresyon ağacı: kare hata, ikili bölme, önek toplamlı bölme araması.

    m: her bölmede bakılan öznitelik sayısı (None = hepsi; rastgele orman için m < p).
    rastgele_esik: True ise her aday öznitelikte eşik [min, max) aralığından rastgele çekilir (ExtraTrees).
    Düğümler dizilerde tutulur: oz (öznitelik), esik, sol, sag (-1 = yaprak), deger (yaprak ortalaması).
    """

    def __init__(self, maks_derinlik=None, min_yaprak=1, m=None, rastgele_esik=False, rng=None):
        self.maks_derinlik = np.inf if maks_derinlik is None else maks_derinlik
        self.min_yaprak = min_yaprak
        self.m = m
        self.rastgele_esik = rastgele_esik
        self.rng = rng if rng is not None else np.random.default_rng(0)

    # -- tek öznitelikte en iyi bölme
    def _cart_bolme(self, x, y, S, temel):
        n = len(y)
        sira = np.argsort(x, kind="stable")                # O(n ln n) sıralama
        xs, ys = x[sira], y[sira]
        SL = np.cumsum(ys)[:-1]                            # önek toplamı: sol kümede k = 1..n-1 örnek
        k = np.arange(1, n)
        kazanc = SL ** 2 / k + (S - SL) ** 2 / (n - k) - temel   # SSE düşüşü (ESL 9.13)
        gecerli = (xs[1:] > xs[:-1]) & (k >= self.min_yaprak) & (n - k >= self.min_yaprak)
        if not gecerli.any():
            return -np.inf, None
        kazanc = np.where(gecerli, kazanc, -np.inf)
        i = int(np.argmax(kazanc))                         # eşitlikte ilk konum
        esik = (xs[i] + xs[i + 1]) / 2                     # komşu iki değerin orta noktası
        if esik == xs[i + 1]:                              # yuvarlamada sağ değere eşitse sola çek
            esik = xs[i]
        return kazanc[i], esik

    def _rastgele_bolme(self, x, y, S, temel):
        lo, hi = x.min(), x.max()
        esik = self.rng.uniform(lo, hi)                    # ExtraTrees: eşik sıralamasız, rastgele
        if esik == hi:
            esik = lo
        sol = x <= esik
        nL = int(sol.sum())
        n = len(y)
        if nL < self.min_yaprak or n - nL < self.min_yaprak:
            return -np.inf, None
        SL = y[sol].sum()
        return SL ** 2 / nL + (S - SL) ** 2 / (n - nL) - temel, esik

    def _en_iyi_bolme(self, X, y):
        n, p = X.shape
        S = y.sum()
        temel = S * S / n
        sira = np.arange(p) if self.m is None or self.m >= p else self.rng.permutation(p)
        hedef = p if self.m is None else min(self.m, p)
        en_iyi = (-np.inf, None, None)                     # (kazanç, öznitelik, eşik)
        bakilan = 0
        for j in sira:
            x = X[:, j]
            if x.max() == x.min():                         # düğümde sabit öznitelik: sayılmaz
                continue
            bolme = self._rastgele_bolme if self.rastgele_esik else self._cart_bolme
            kazanc, esik = bolme(x, y, S, temel)
            bakilan += 1
            if kazanc > en_iyi[0]:
                en_iyi = (kazanc, j, esik)
            if bakilan >= hedef and en_iyi[1] is not None:  # m öznitelik bakıldı ve geçerli bölme var
                break
        return en_iyi

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.p = X.shape[1]
        self.oz, self.esik, self.sol, self.sag, self.deger = [], [], [], [], []
        self.onem = np.zeros(self.p)                       # MDI: öznitelik başına SSE düşüşü toplamı
        self.N = len(y)

        def dugum_ekle(deger):
            for liste, v in ((self.oz, -1), (self.esik, 0.0), (self.sol, -1), (self.sag, -1),
                             (self.deger, deger)):
                liste.append(v)
            return len(self.deger) - 1

        kok = dugum_ekle(y.mean())
        yigin = [(kok, np.arange(len(y)), 0)]              # (düğüm, örnek indisleri, derinlik)
        while yigin:
            d, idx, derinlik = yigin.pop()
            yd = y[idx]
            if (derinlik >= self.maks_derinlik or len(idx) < 2 * self.min_yaprak
                    or yd.max() == yd.min()):              # durma ölçütleri
                continue
            kazanc, j, esik = self._en_iyi_bolme(X[idx], yd)
            if j is None:
                continue
            sola = X[idx, j] <= esik
            iL, iR = idx[sola], idx[~sola]
            self.oz[d], self.esik[d] = j, esik
            self.onem[j] += kazanc
            self.sol[d] = dugum_ekle(y[iL].mean())
            self.sag[d] = dugum_ekle(y[iR].mean())
            yigin.append((self.sag[d], iR, derinlik + 1))
            yigin.append((self.sol[d], iL, derinlik + 1))
        for ad in ("oz", "esik", "sol", "sag", "deger"):
            setattr(self, ad, np.array(getattr(self, ad)))
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        dugum = np.zeros(len(X), dtype=int)
        while True:
            ic = self.sol[dugum] >= 0                      # henüz yaprağa inmemiş noktalar
            if not ic.any():
                return self.deger[dugum]
            d = dugum[ic]
            sola = X[ic, self.oz[d]] <= self.esik[d]
            dugum[ic] = np.where(sola, self.sol[d], self.sag[d])


# ---------------------------------------------------------------- topluluk
class Orman:
    """Bagging / rastgele orman / ExtraTrees. Ağaçların ortalamasını alır (ESL 8.51, 15.2).

    m = p ve bootstrap = True  -> bagging
    m < p ve bootstrap = True  -> rastgele orman (ESL Algoritma 15.1)
    rastgele_esik = True ve bootstrap = False -> ExtraTrees (sklearn varsayılanı)
    """

    def __init__(self, T=100, m=None, min_yaprak=5, bootstrap=True, rastgele_esik=False,
                 maks_derinlik=None, tohum=0):
        self.T, self.m, self.min_yaprak = T, m, min_yaprak
        self.bootstrap, self.rastgele_esik, self.maks_derinlik = bootstrap, rastgele_esik, maks_derinlik
        self.rng = np.random.default_rng(tohum)

    def fit(self, X, y):
        N = len(y)
        self.agaclar, self.torbada = [], []
        for _ in range(self.T):
            idx = self.rng.integers(0, N, N) if self.bootstrap else np.arange(N)  # N çekiliş, iadeli
            agac = RegresyonAgaci(self.maks_derinlik, self.min_yaprak, self.m,
                                  self.rastgele_esik, self.rng).fit(X[idx], y[idx])
            self.agaclar.append(agac)
            self.torbada.append(np.bincount(idx, minlength=N) > 0)
        return self

    def agac_tahminleri(self, X):
        return np.array([a.predict(X) for a in self.agaclar])   # T x n

    def predict(self, X):
        return self.agac_tahminleri(X).mean(axis=0)

    def oob_egrisi(self, X, y):
        """Her T için OOB MSE: i noktası yalnız onu görmeyen ağaçların ortalamasıyla tahmin edilir."""
        top = np.zeros(len(y))
        say = np.zeros(len(y))
        egri = []
        for agac, torba in zip(self.agaclar, self.torbada):
            dis = ~torba
            top[dis] += agac.predict(X[dis])
            say[dis] += 1
            var = say > 0                                  # en az bir OOB ağacı olan noktalar
            egri.append(mse(top[var] / say[var], y[var]))
        return np.array(egri), var.mean()

    def mdi(self):
        """Ortalama safsızlık düşüşü: her ağaçta toplam 1'e ölçekle, ağaçlarda ortala, yine ölçekle."""
        o = np.array([a.onem / a.onem.sum() for a in self.agaclar]).mean(axis=0)
        return o / o.sum()


def permutasyon_onemi(model, X, y, rng, tekrar=5):
    """Sütun j karıştırılınca test MSE'sinin artışı (tekrarların ortalaması)."""
    temel = mse(model.predict(X), y)
    sonuc = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        for _ in range(tekrar):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            sonuc[j] += (mse(model.predict(Xp), y) - temel) / tekrar
    return sonuc


# ===================================================================== 1. Elle örnek
print("=== 1. Elle örnek: x = (1, 2, 4, 5, 9), y = (1, 2, 6, 7, 9), karar kütükleri ===")
xe = np.array([1.0, 2.0, 4.0, 5.0, 9.0])
ye = np.array([1.0, 2.0, 6.0, 7.0, 9.0])
torbalar = [np.array([1, 2, 2, 4, 5]), np.array([1, 3, 3, 4, 4]), np.array([2, 3, 5, 5, 5])]  # 1 tabanlı
tahmin_e = []
for b, t in enumerate(torbalar, 1):
    i0 = t - 1
    xb, yb = xe[i0], ye[i0]
    S, n = yb.sum(), len(yb)
    print(f"Z*{b}: indis {t.tolist()}  x {xb.tolist()}  y {yb.tolist()}  S = {S:g}, S^2/n = {S * S / n:.4f}")
    for esik in np.unique((np.unique(xb)[:-1] + np.unique(xb)[1:]) / 2):
        sol = xb <= esik
        SL, nL = yb[sol].sum(), sol.sum()
        kaz = SL ** 2 / nL + (S - SL) ** 2 / (n - nL) - S * S / n
        print(f"   eşik {esik:4.1f}: sol S={SL:g} n={nL}  sağ S={S - SL:g} n={n - nL}  kazanç {kaz:.4f}")
    kutuk = RegresyonAgaci(maks_derinlik=1).fit(xb[:, None], yb)
    oob = sorted(set(range(1, 6)) - set(t.tolist()))
    p = kutuk.predict(xe[:, None])
    tahmin_e.append(p)
    print(f"   kütük: x <= {kutuk.esik[0]:g} ? {kutuk.deger[1]:.4f} : {kutuk.deger[2]:.4f}"
          f"   OOB noktalar {oob}   5 noktada tahmin {p}")
tahmin_e = np.array(tahmin_e)
print("bagging tahmini (3 kütüğün ortalaması):", tahmin_e.mean(axis=0))
oob_tahmin = []
for i in range(5):
    gormeyen = [b for b, t in enumerate(torbalar) if (i + 1) not in t]
    oob_tahmin.append(tahmin_e[gormeyen, i].mean())
    print(f"  nokta {i + 1}: onu görmeyen kütükler {[g + 1 for g in gormeyen]} -> OOB tahmin {oob_tahmin[-1]:.4f}"
          f"  (y = {ye[i]:g}, kare hata {(oob_tahmin[-1] - ye[i]) ** 2:.4f})")
print(f"OOB MSE = {mse(np.array(oob_tahmin), ye):.4f}   eğitim MSE (bagging) = {mse(tahmin_e.mean(0), ye):.4f}")
print(f"tek kütük (bütün veri): ", end="")
tam = RegresyonAgaci(maks_derinlik=1).fit(xe[:, None], ye)
print(f"x <= {tam.esik[0]:g} ? {tam.deger[1]:.4f} : {tam.deger[2]:.4f}")
print(f"(1 - 1/5)^5 = {0.8 ** 5:.5f}   e^-1 = {np.exp(-1):.5f}")
print(f"varyans örneği: s2 = 4, rho = 0.3, T = 10 -> {0.3 * 4 + 0.7 * 4 / 10:.4f};  T -> sonsuz: {0.3 * 4:.4f}")

# ===================================================================== 2. Bootstrap olasılığı
print("\n=== 2. Bir örneğin bootstrap kümesine girmeme olasılığı ===")
rng = np.random.default_rng(0)
en_buyuk = 0.0
for N in (2, 5, 10, 100, 1000, 10000):
    formul = (1 - 1 / N) ** N
    tekrar = 2_000_000 // N                                 # toplam 2 milyon çekiliş
    cek = rng.integers(0, N, size=(tekrar, N)) + N * np.arange(tekrar)[:, None]  # satır başına kaydır
    sayac = np.bincount(cek.ravel(), minlength=tekrar * N)  # her (tekrar, örnek) kaç kez seçildi
    oran = np.mean(sayac == 0)                              # hiç seçilmeyenlerin oranı
    en_buyuk = max(en_buyuk, abs(oran - formul))
    print(f"N={N:6d}: formül (1-1/N)^N = {formul:.5f}  benzetim = {oran:.5f}  fark = {oran - formul:+.5f}")
print(f"e^-1 = {np.exp(-1):.5f}; en büyük |benzetim - formül| = {en_buyuk:.5f} < 0.005 ? {en_buyuk < 0.005}")

# ===================================================================== 3. Topluluk varyansı
print("\n=== 3. Ortalamanın varyansı: rho*s2 + (1-rho)*s2/T ===")
s2, rho, R = 4.0, 0.3, 200_000
en_buyuk = 0.0
for T in (1, 2, 5, 10, 50, 200):
    z0 = rng.normal(size=(R, 1))
    zt = rng.normal(size=(R, T))
    Xt = np.sqrt(s2) * (np.sqrt(rho) * z0 + np.sqrt(1 - rho) * zt)   # Var = s2, Corr = rho
    olc = Xt.mean(axis=1).var()
    formul = rho * s2 + (1 - rho) * s2 / T
    en_buyuk = max(en_buyuk, abs(olc / formul - 1))
    print(f"T={T:4d}: ölçülen Var = {olc:.4f}  formül = {formul:.4f}")
print(f"en büyük göreli fark {en_buyuk:.4f} < 0.02 ? {en_buyuk < 0.02}   (T -> sonsuz sınırı rho*s2 = {rho * s2})")
# bootstrap ortalaması (ESL Alıştırma 15.4): doğrusal istatistikte bagging bir şey değiştirmez
n0 = 20
xs0 = rng.normal(size=n0)
boot = xs0[rng.integers(0, n0, size=(200_000, n0))].mean(axis=1)
print(f"bagged ortalama (B=200000) = {boot.mean():.5f}  örnek ortalaması = {xs0.mean():.5f}")
ciftler = np.array([[xs0[rng.integers(0, n0, n0)].mean() for _ in range(2)]
                    for xs0 in rng.normal(size=(20_000, n0))])
print(f"iki bootstrap ortalaması arası korelasyon = {np.corrcoef(ciftler.T)[0, 1]:.4f}"
      f"  kuram n/(2n-1) = {n0 / (2 * n0 - 1):.4f}")

# ===================================================================== 4. Ağaç denetimi
print("\n=== 4. Regresyon ağacı (Ders 0004) ve sklearn DecisionTreeRegressor ===")
Xa, ya = friedman1(400, rng)
Xa_t, ya_t = friedman1(2000, rng)
en_buyuk = 0.0
for derinlik, yaprak in ((1, 1), (3, 1), (6, 5), (None, 5), (None, 10)):
    ben = RegresyonAgaci(derinlik, yaprak).fit(Xa, ya)
    sk = DecisionTreeRegressor(max_depth=derinlik, min_samples_leaf=yaprak, random_state=0).fit(Xa, ya)
    fark = np.max(np.abs(ben.predict(Xa_t) - sk.predict(Xa_t)))
    en_buyuk = max(en_buyuk, fark)
    print(f"derinlik={str(derinlik):4s} min_yaprak={yaprak}: yaprak {int((ben.sol < 0).sum()):3d} / sklearn "
          f"{sk.get_n_leaves():3d}  en büyük tahmin farkı {fark:.1e}  test MSE {mse(ben.predict(Xa_t), ya_t):.4f}")
print(f"en büyük fark {en_buyuk:.1e} < 1e-10 ? {en_buyuk < 1e-10}")
# min_yaprak=1: 2-3 örnekli düğümde birçok öznitelik aynı kazancı verir (eşitlik); sklearn eşitlikte
# öznitelik sırasını rastgele karıştırır, biz ilkini alırız. Eğitim tahmini aynı, test tahmini farklı olur.
ben = RegresyonAgaci(None, 1).fit(Xa, ya)
sk = DecisionTreeRegressor(min_samples_leaf=1, random_state=0).fit(Xa, ya)
print(f"min_yaprak=1 (tam derin): eğitim tahmin farkı {np.max(np.abs(ben.predict(Xa) - sk.predict(Xa))):.1e}, "
      f"test tahmin farkı {np.max(np.abs(ben.predict(Xa_t) - sk.predict(Xa_t))):.1e} (eşit kazançta farklı seçim)")

# ===================================================================== 5. Ağaç sayısı, test ve OOB
print("\n=== 5. Ağaç sayısına göre test ve OOB hatası (friedman1, N=400, test 2000, min_yaprak=1) ===")
T5 = 300
p = Xa.shape[1]
tek = RegresyonAgaci(min_yaprak=1).fit(Xa, ya)
mse_tek = mse(tek.predict(Xa_t), ya_t)
print(f"tek ağaç (bütün veri) test MSE = {mse_tek:.4f}   gürültü varyansı (Bayes hatası) = 1.0")
modeller = {"bagging m=10": Orman(T5, m=p, min_yaprak=1, tohum=1),
            "orman m=3": Orman(T5, m=3, min_yaprak=1, tohum=2),
            "ExtraTrees m=10": Orman(T5, m=p, min_yaprak=1, bootstrap=False, rastgele_esik=True, tohum=3)}
egriler = {}
for ad, model in modeller.items():
    t0 = time.perf_counter()
    model.fit(Xa, ya)
    P = model.agac_tahminleri(Xa_t)
    test = np.array([mse(P[:t].mean(0), ya_t) for t in range(1, T5 + 1)])
    oob = model.oob_egrisi(Xa, ya)[0] if model.bootstrap else None
    egriler[ad] = (test, oob)
    sat = "  ".join(f"T={t}: {test[t - 1]:.3f}" for t in (1, 10, 50, 100, 300))
    print(f"{ad:16s} test  {sat}   ({time.perf_counter() - t0:.1f} sn)")
    if oob is not None:
        print(f"{'':16s} OOB   " + "  ".join(f"T={t}: {oob[t - 1]:.3f}" for t in (1, 10, 50, 100, 300)))
        print(f"{'':16s} |OOB - test| / test (T=300) = {abs(oob[-1] - test[-1]) / test[-1]:.3f} < 0.15 ? "
              f"{abs(oob[-1] - test[-1]) / test[-1] < 0.15}")
    print(f"{'':16s} T=300'de test MSE / en küçük test MSE = {test[-1] / test.min():.4f} (aşırı öğrenme yok: < 1.05 ? "
          f"{test[-1] / test.min() < 1.05})")
sk_rf = RandomForestRegressor(300, max_features=3, oob_score=True, random_state=0).fit(Xa, ya)
sk_et = ExtraTreesRegressor(300, max_features=1.0, random_state=0).fit(Xa, ya)
sk_bag = RandomForestRegressor(300, max_features=1.0, random_state=0).fit(Xa, ya)
for ad, skm in (("bagging m=10", sk_bag), ("orman m=3", sk_rf), ("ExtraTrees m=10", sk_et)):
    s = mse(skm.predict(Xa_t), ya_t)
    b = egriler[ad][0][-1]
    print(f"sklearn {ad:16s} test MSE {s:.4f}  sıfırdan {b:.4f}  göreli fark {abs(b - s) / s:.3f} < 0.05 ? "
          f"{abs(b - s) / s < 0.05}")
print(f"sklearn orman oob_prediction_ MSE = {mse(sk_rf.oob_prediction_, ya):.4f}")
for yaprak in (1, 5, 20, 50):
    s = RandomForestRegressor(300, max_features=3, min_samples_leaf=yaprak, random_state=0).fit(Xa, ya)
    print(f"sklearn orman m=3, min_samples_leaf={yaprak:2d}: test MSE {mse(s.predict(Xa_t), ya_t):.4f}")

fig, ax = plt.subplots(figsize=(7.2, 4.2))
renk = {"bagging m=10": "C0", "orman m=3": "C1", "ExtraTrees m=10": "C2"}
for ad, (test, oob) in egriler.items():
    ax.plot(np.arange(1, T5 + 1), test, color=renk[ad], lw=1.6, label=f"{ad}: test")
    if oob is not None:
        ax.plot(np.arange(1, T5 + 1), oob, color=renk[ad], lw=1.2, ls="--", label=f"{ad}: OOB")
ax.axhline(mse_tek, color="gray", lw=1, ls=":", label="tek ağaç: test")
ax.axhline(1.0, color="k", lw=0.8, ls="-.", label="gürültü varyansı")
ax.set_xscale("log")
ax.set_ylim(0, 14)
ax.set_xlabel("ağaç sayısı T (log)")
ax.set_ylabel("MSE")
ax.set_title("Ağaç sayısı arttıkça hata düşer ve düzleşir")
ax.legend(fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(CIKTI / "0005_agac_sayisi.png", dpi=130)
plt.close(fig)

# ===================================================================== 6. m'nin etkisi
print("\n=== 6. m'nin etkisi: R=50 eğitim kümesi (N=200), her birinde T=10 ağaç, 200 test noktası ===")
R6, T6, N6 = 50, 10, 200
Xg = f32(np.random.default_rng(7).uniform(size=(200, p)))   # sabit test noktaları x
mu_g = friedman1_mu(Xg)
ayarlar = [("m=1", dict(m=1)), ("m=2", dict(m=2)), ("m=3", dict(m=3)), ("m=5", dict(m=5)),
           ("m=10 (bagging)", dict(m=p)), ("ExtraTrees", dict(m=p, bootstrap=False, rastgele_esik=True))]
P6 = {ad: np.zeros((R6, T6, len(Xg))) for ad, _ in ayarlar}
P_tek = np.zeros((R6, len(Xg)))
rng6 = np.random.default_rng(11)
t0 = time.perf_counter()
for r in range(R6):
    Xr, yr = friedman1(N6, rng6)                            # yeni eğitim kümesi Z
    P_tek[r] = RegresyonAgaci(min_yaprak=5).fit(Xr, yr).predict(Xg)
    for k, (ad, ay) in enumerate(ayarlar):
        P6[ad][r] = Orman(T6, min_yaprak=5, tohum=1000 * r + k, **ay).fit(Xr, yr).agac_tahminleri(Xg)
print(f"({R6 * (T6 * len(ayarlar) + 1)} ağaç, {time.perf_counter() - t0:.1f} sn)")
print("ayar             rho(x)  s2(x)  Var(top.)  formül  rho*s2  yanlılık^2  MSE(top.)   [x'ler üzerinde ortalama]")
tablo6 = {}
en_buyuk = 0.0
for ad, _ in ayarlar:
    P = P6[ad]                                              # R x T x n
    s2x = P.reshape(-1, P.shape[2]).var(axis=0, ddof=1)     # tek ağacın toplam varyansı (Z ve Theta)
    # rho(x): aynı Z'den farklı iki ağaç; bütün (s, t) çiftlerinde Z'ler üzerinden korelasyon
    rhos = [np.mean([np.corrcoef(P[:, s_, i], P[:, t_, i])[0, 1] for i in range(P.shape[2])])
            for s_ in range(T6) for t_ in range(s_ + 1, T6)]
    rho_x = float(np.mean(rhos))
    topluluk = P.mean(axis=1)                               # R x n: T ağaçlı topluluk
    var_top = topluluk.var(axis=0, ddof=1).mean()
    formul = rho_x * s2x.mean() + (1 - rho_x) * s2x.mean() / T6
    yan2 = np.mean((mu_g - topluluk.mean(axis=0)) ** 2)
    mse_top = np.mean((topluluk - mu_g) ** 2)
    en_buyuk = max(en_buyuk, abs(var_top / formul - 1))
    tablo6[ad] = (rho_x, s2x.mean(), var_top, yan2, rho_x * s2x.mean())
    print(f"{ad:15s}  {rho_x:.3f}  {s2x.mean():6.3f}  {var_top:7.3f}  {formul:7.3f}  {rho_x * s2x.mean():6.3f}"
          f"  {yan2:8.3f}  {mse_top:8.3f}")
var_tek = P_tek.var(axis=0, ddof=1).mean()
yan2_tek = np.mean((mu_g - P_tek.mean(axis=0)) ** 2)
print(f"tek ağaç (bootstrap yok, m=10): Var = {var_tek:.3f}  yanlılık^2 = {yan2_tek:.3f}  "
      f"MSE = {np.mean((P_tek - mu_g) ** 2):.3f}")
print(f"en büyük |Var(topluluk) / formül - 1| = {en_buyuk:.3f} < 0.10 ? {en_buyuk < 0.10}")
r_list = [tablo6[a][0] for a, _ in ayarlar[:5]]
print("m arttıkça rho artıyor mu (m=1,2,3,5,10)?", all(np.diff(r_list) > 0), np.round(r_list, 3))

fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8))
ms = [1, 2, 3, 5, 10]
ax[0].plot(ms, r_list, "o-", color="C0", label="RF / bagging")
ax[0].plot([10], [tablo6["ExtraTrees"][0]], "s", color="C2", label="ExtraTrees (m=10)")
ax[0].set_xlabel("m (bölme başına aday öznitelik)")
ax[0].set_ylabel("ρ(x) ortalaması")
ax[0].set_title("Ağaçlar arası korelasyon")
ax[0].set_ylim(0, 1)
ax[0].legend(fontsize=8)
ax[1].plot(ms, [tablo6[a][1] for a, _ in ayarlar[:5]], "o-", color="C3", label="σ²(x): tek ağaç varyansı")
ax[1].plot(ms, [tablo6[a][2] for a, _ in ayarlar[:5]], "o-", color="C0", label="topluluk varyansı (T=10)")
ax[1].plot(ms, [tablo6[a][4] for a, _ in ayarlar[:5]], "o--", color="C4", label="ρσ²: T → ∞ sınırı")
ax[1].plot(ms, [tablo6[a][3] for a, _ in ayarlar[:5]], "o-", color="C1", label="topluluk yanlılığı²")
ax[1].axhline(var_tek, color="C3", ls=":", lw=1, label="tek ağaç, bütün veri: varyans")
ax[1].axhline(yan2_tek, color="C1", ls=":", lw=1, label="tek ağaç, bütün veri: yanlılık²")
ax[1].set_xlabel("m")
ax[1].set_title("Varyans ve yanlılık²")
ax[1].set_ylim(0, 19)
ax[1].legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(CIKTI / "0005_korelasyon_m.png", dpi=130)
plt.close(fig)

# ===================================================================== 7. Öznitelik önemi
print("\n=== 7. Öznitelik önemi: MDI ve permütasyon ===")
rng7 = np.random.default_rng(21)
N7 = 500


def onem_verisi(n, kopya=False):
    x1 = rng7.uniform(size=n)
    x2 = rng7.uniform(size=n)
    ikili = rng7.integers(0, 2, n).astype(float)           # gürültü, 2 farklı değer
    surekli = rng7.uniform(size=n)                          # gürültü, n farklı değer
    y = 4 * x1 + 2 * x2 + rng7.normal(size=n)
    sut = [x1, x2, ikili, surekli]
    if kopya:
        sut.insert(1, x1 + 0.02 * rng7.normal(size=n))      # x1'in neredeyse aynısı
    return f32(np.column_stack(sut)), y


Xi, yi = onem_verisi(N7)
Xi_t, yi_t = onem_verisi(2000)
adlar = ["x1 (sinyal)", "x2 (sinyal)", "ikili gürültü", "sürekli gürültü"]
orm = Orman(60, m=2, min_yaprak=1, tohum=5).fit(Xi, yi)
mdi = orm.mdi()
pi = permutasyon_onemi(orm, Xi_t, yi_t, rng7)
skr = RandomForestRegressor(200, max_features=2, random_state=0).fit(Xi, yi)
skpi = permutation_importance(skr, Xi_t, yi_t, n_repeats=5, random_state=0,
                              scoring="neg_mean_squared_error").importances_mean
print("öznitelik         MDI(sıfırdan)  MDI(sklearn)  perm.(sıfırdan, ΔMSE)  perm.(sklearn)")
for j, ad in enumerate(adlar):
    print(f"{ad:16s}  {mdi[j]:12.4f}  {skr.feature_importances_[j]:12.4f}  {pi[j]:20.4f}  {skpi[j]:14.4f}")
print(f"MDI: sürekli gürültü / ikili gürültü = {mdi[3] / mdi[2]:.1f} kat (> 3 ? {mdi[3] / mdi[2] > 3})")
print(f"permütasyon: iki gürültünün önemi |ΔMSE| < 0.05 ? {bool(np.all(np.abs(pi[2:]) < 0.05))}")
Xk, yk = onem_verisi(N7, kopya=True)
Xk_t, yk_t = onem_verisi(2000, kopya=True)
ormk = Orman(60, m=2, min_yaprak=1, tohum=6).fit(Xk, yk)
pik = permutasyon_onemi(ormk, Xk_t, yk_t, rng7)
mdik = ormk.mdi()
print(f"x1'in kopyası eklenince (corr = {np.corrcoef(Xk[:, 0], Xk[:, 1])[0, 1]:.4f}):")
for j, ad in enumerate(["x1 (sinyal)", "x1 kopya", "x2 (sinyal)", "ikili gürültü", "sürekli gürültü"]):
    print(f"   {ad:16s} MDI {mdik[j]:.4f}  permütasyon ΔMSE {pik[j]:.4f}")
print(f"x1 permütasyon önemi: tek başına {pi[0]:.3f} -> kopyayla {pik[0]:.3f} (x1 + kopya = {pik[0] + pik[1]:.3f});"
      f"  x2: {pi[1]:.3f} -> {pik[2]:.3f}")
print(f"kopya x1'in önemini yarıdan çok düşürdü mü? {pik[0] < 0.5 * pi[0]}")

# ===================================================================== 8. Olasılık sıkışması
print("\n=== 8. Rastgele orman olasılıkları uçlardan içeri sıkışır ===")
rng8 = np.random.default_rng(31)


def olasilik_verisi(n):
    X = f32(rng8.uniform(size=(n, 5)))
    p_d = 1 / (1 + np.exp(-12 * (X[:, 0] + X[:, 1] - 1)))  # gerçek P(y=1|x)
    return X, (rng8.uniform(size=n) < p_d).astype(float), p_d


Xo, yo, _ = olasilik_verisi(1000)
Xo_t, yo_t, po_t = olasilik_verisi(4000)
t0 = time.perf_counter()
orm8 = Orman(100, m=2, min_yaprak=1, tohum=8).fit(Xo, yo)   # 0/1 hedefte kare hata = Gini (ölçek farkıyla)
p_rf = orm8.predict(Xo_t)
p_ag = RegresyonAgaci(min_yaprak=1).fit(Xo, yo).predict(Xo_t)
p_sk = RandomForestClassifier(100, max_features=2, random_state=0).fit(Xo, yo).predict_proba(Xo_t)[:, 1]
print(f"({time.perf_counter() - t0:.1f} sn)")
uc_dusuk, uc_yuksek = po_t < 0.02, po_t > 0.98
print(f"gerçek p < 0.02 olan {uc_dusuk.sum()} nokta: ortalama gerçek p {po_t[uc_dusuk].mean():.4f} | "
      f"orman {p_rf[uc_dusuk].mean():.4f}  sklearn {p_sk[uc_dusuk].mean():.4f}  tek ağaç {p_ag[uc_dusuk].mean():.4f}")
print(f"gerçek p > 0.98 olan {uc_yuksek.sum()} nokta: ortalama gerçek p {po_t[uc_yuksek].mean():.4f} | "
      f"orman {p_rf[uc_yuksek].mean():.4f}  sklearn {p_sk[uc_yuksek].mean():.4f}  tek ağaç {p_ag[uc_yuksek].mean():.4f}")
for ad, pp in (("gerçek p", po_t), ("orman", p_rf), ("sklearn orman", p_sk), ("tek ağaç", p_ag)):
    print(f"{ad:14s}: p < 0.02 oranı {np.mean(pp < 0.02):.3f}   p > 0.98 oranı {np.mean(pp > 0.98):.3f}")
kutu = np.linspace(0, 1, 11)
kb = np.clip(np.digitize(p_rf, kutu) - 1, 0, 9)
print("orman tahmin kutusu -> kutudaki gerçek p ortalaması:")
for k in range(10):
    s = kb == k
    if s.sum() > 0:
        print(f"   [{kutu[k]:.1f}, {kutu[k + 1]:.1f}): {s.sum():4d} nokta, tahmin ort. {p_rf[s].mean():.3f}, "
              f"gerçek p ort. {po_t[s].mean():.3f}")
print(f"sıkışma: uçta orman ortalaması gerçek p'den içeride mi? "
      f"{p_rf[uc_dusuk].mean() > po_t[uc_dusuk].mean() and p_rf[uc_yuksek].mean() < po_t[uc_yuksek].mean()}")

fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8))
sira = np.argsort(po_t)
pencere = 200
kayan = lambda v: np.convolve(v[sira], np.ones(pencere) / pencere, mode="valid")
ax[0].plot(kayan(po_t), kayan(p_rf), color="C0", label="rastgele orman")
ax[0].plot(kayan(po_t), kayan(p_ag), color="C3", lw=1, label="tek ağaç")
ax[0].plot([0, 1], [0, 1], "k--", lw=0.8, label="kusursuz")
ax[0].set_xlabel("gerçek P(y=1|x) (kayan ortalama)")
ax[0].set_ylabel("tahmin (kayan ortalama)")
ax[0].set_title("Uçlarda orman içeride kalır")
ax[0].legend(fontsize=8)
ax[1].hist(po_t, bins=20, range=(0, 1), histtype="step", color="k", label="gerçek p")
ax[1].hist(p_rf, bins=20, range=(0, 1), histtype="step", color="C0", lw=1.6, label="orman")
ax[1].set_xlabel("olasılık")
ax[1].set_ylabel("nokta sayısı")
ax[1].set_title("Tahmin dağılımı")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0005_olasilik_sikisma.png", dpi=130)
plt.close(fig)

print("\nPNG:", "0005_agac_sayisi.png", "0005_korelasyon_m.png", "0005_olasilik_sikisma.png")
print(f"süre: {time.perf_counter() - BASLA:.1f} sn")
