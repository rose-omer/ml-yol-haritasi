"""Ders 0004 — Karar ağaçları: CART (karar_agaci_cart).

Bölümler:
  1. Elle örnek: 6 noktalı regresyon; önek toplamlarıyla bölme tablosu, derinlik-2 ağaç,
     en zayıf bağ budaması ve sklearn budama yolu (alpha_sklearn = alpha / N)
  2. Safsızlık ölçütleri: ESL (400, 400) örneği; konkavlık örneği (yanlış sınıflandırma düşüşü 0);
     Gini düşüşü = 2 w (1 - w) (pL - pR)^2; 0/1 hedefte regresyon ağacı = Gini ağacı
  3. Önek toplamlı bölme araması ile saf O(N^2) aramanın karşılaştırması (aynı bölme, süre)
  4. Sıfırdan regresyon ağacı ile sklearn DecisionTreeRegressor: aynı derinlikte tahmin farkı
  5. Maliyet-karmaşıklık budaması: en zayıf bağ dizisi = sklearn yolu; dinamik programlama denetimi;
     doğrulama hatasıyla alt ağaç seçimi
  6. XOR: kazanç eşiğiyle erken durmanın kısa görüşlülüğü
  7. Kategorik öznitelik: 2^(k-1) - 1 bölmenin kaba araması = ortalamaya göre sıralama hilesi
  8. Eksik değer: vekil bölme (surrogate split), çoğunluk yönü ve sklearn'ün öğrenilen yönü
  9. Yüksek varyans: bootstrap örneklerinde kök bölmesinin değişmesi; derinliğe göre varyans
 10. Eksene paralel sınır: dönük sınırda derinlik ihtiyacı; 45 derece döndürülmüş öznitelikle karşılaştırma
 11. Monoton dönüşüm ve ölçeklemeye değişmezlik
Yalnız CPU, tohum sabit, birkaç saniye. Grafikler PNG (kod/cikti/0004_*.png).

Arayüz (Ders 0005 ve 0006 bu ağacı kullanır):
  agac = RegresyonAgaci(max_derinlik=3, min_yaprak=1).fit(X, y);  agac.predict(X)
"""
import itertools
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_friedman1
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
BASLA = time.perf_counter()
ESIK_OZ = 1e-7                             # sklearn FEATURE_THRESHOLD: daha yakın iki değer "eşit" sayılır


# ---------------------------------------------------------------- bölme araması
def bolme_ara(x, y, min_yaprak=1):
    """Tek öznitelikte en iyi bölme: sırala + önek toplamı, O(N ln N).

    Kazanç = SSE(düğüm) - SSE(sol) - SSE(sağ) = S_L^2/N_L + S_R^2/N_R - S^2/N.
    Döndürür: (kazanç, eşik) ya da geçerli bölme yoksa None.
    """
    sira = np.argsort(x, kind="stable")    # O(N ln N): tek pahalı adım
    xs, ys = x[sira], y[sira]
    N = len(ys)
    S = np.cumsum(ys)                      # S[k-1] = ilk k örneğin toplamı (önek toplamı)
    nL = np.arange(1, N)                   # sol çocuk boyu: 1, ..., N-1
    nR = N - nL
    SL = S[:-1]
    SR = S[-1] - SL                        # sağ toplam: hepsi - sol
    kazanc = SL ** 2 / nL + SR ** 2 / nR - S[-1] ** 2 / N
    gecerli = (xs[1:] > xs[:-1] + ESIK_OZ) & (nL >= min_yaprak) & (nR >= min_yaprak)
    if not gecerli.any():
        return None
    kazanc = np.where(gecerli, kazanc, -np.inf)
    k = int(np.argmax(kazanc))             # eşitlikte ilk konum (sklearn de ilk "daha büyük"ü tutar)
    return kazanc[k], xs[k] / 2.0 + xs[k + 1] / 2.0   # eşik: iki komşu değerin orta noktası


def bolme_ara_saf(x, y, min_yaprak=1):
    """Aynı arama, önek toplamı olmadan: her eşikte SSE baştan hesaplanır, O(N^2)."""
    sira = np.argsort(x, kind="stable")
    xs, ys = x[sira], y[sira]
    N = len(ys)
    en_iyi, esik = -np.inf, None
    sse0 = np.sum((ys - ys.mean()) ** 2)
    for k in range(1, N):
        if xs[k] <= xs[k - 1] + ESIK_OZ or k < min_yaprak or N - k < min_yaprak:
            continue
        sol, sag = ys[:k], ys[k:]
        kaz = sse0 - np.sum((sol - sol.mean()) ** 2) - np.sum((sag - sag.mean()) ** 2)
        if kaz > en_iyi:
            en_iyi, esik = kaz, xs[k - 1] / 2.0 + xs[k] / 2.0
    return (en_iyi, esik) if esik is not None else None


# ---------------------------------------------------------------- regresyon ağacı
class RegresyonAgaci:
    """CART regresyon ağacı: MSE düşüşüyle açgözlü özyinelemeli büyütme.

    Düğümler dizilerde tutulur; numara sırası önce-sol derinlik öncelikli (sklearn ile aynı).
    oz[t] = -1 ise t yapraktır. deger[t] = düğüm ortalaması (her düğümde saklanır; budamada gerekir).
    """

    def __init__(self, max_derinlik=None, min_yaprak=1):
        self.max_derinlik = max_derinlik
        self.min_yaprak = min_yaprak

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.oz, self.esik, self.sol, self.sag = [], [], [], []
        self.deger, self.n, self.sse, self.kazanc = [], [], [], []
        self._buyut(X, y, np.arange(len(y)), 0)
        for ad in ("oz", "sol", "sag", "n"):
            setattr(self, ad, np.array(getattr(self, ad), dtype=int))
        for ad in ("esik", "deger", "sse", "kazanc"):
            setattr(self, ad, np.array(getattr(self, ad), dtype=float))
        return self

    def _buyut(self, X, y, idx, derinlik):
        t = len(self.oz)                    # yeni düğümün numarası
        yt = y[idx]
        ort = yt.mean()
        sse = float(np.sum((yt - ort) ** 2))
        for ad, d in (("oz", -1), ("esik", np.nan), ("sol", -1), ("sag", -1),
                      ("deger", ort), ("n", len(idx)), ("sse", sse), ("kazanc", 0.0)):
            getattr(self, ad).append(d)
        # Durma ölçütleri: derinlik, yaprak başına en az örnek, saf düğüm
        if (self.max_derinlik is not None and derinlik >= self.max_derinlik) \
                or len(idx) < 2 * self.min_yaprak or sse / len(idx) <= np.finfo(float).eps:
            return t
        en_iyi = None
        for j in range(X.shape[1]):         # her öznitelikte en iyi eşik
            b = bolme_ara(X[idx, j], yt, self.min_yaprak)
            if b is not None and (en_iyi is None or b[0] > en_iyi[0]):
                en_iyi = (b[0], j, b[1])
        if en_iyi is None:                  # hiçbir öznitelikte geçerli bölme yok
            return t
        kaz, j, s = en_iyi
        sol_mu = X[idx, j] <= s
        self.oz[t], self.esik[t], self.kazanc[t] = j, s, kaz
        self.sol[t] = self._buyut(X, y, idx[sol_mu], derinlik + 1)
        self.sag[t] = self._buyut(X, y, idx[~sol_mu], derinlik + 1)
        return t

    def yaprak(self, X, yaprak_mi=None):
        """Her satırın düştüğü düğüm. yaprak_mi verilirse budanmış ağaç gibi orada durur."""
        X = np.asarray(X, dtype=float)
        if yaprak_mi is None:
            yaprak_mi = self.oz == -1
        t = np.zeros(len(X), dtype=int)
        while True:
            ic = ~yaprak_mi[t]
            if not ic.any():
                return t
            ti = t[ic]
            git_sol = X[ic, self.oz[ti]] <= self.esik[ti]
            t[ic] = np.where(git_sol, self.sol[ti], self.sag[ti])

    def predict(self, X, yaprak_mi=None):
        return self.deger[self.yaprak(X, yaprak_mi)]

    def yaprak_sayisi(self):
        return int(np.sum(self.oz == -1))


# ---------------------------------------------------------------- en zayıf bağ budaması
def en_zayif_bag(agac):
    """Maliyet-karmaşıklık budama dizisi (Breiman; ESL §9.2.2). R(t) = SSE(t).

    Her adımda g(t) = (R(t) - R(T_t)) / (|T_t| - 1) en küçük olan iç düğüm budanır
    (eşitlikte en küçük numara; sklearn ile aynı kural). Döndürür: alfa, R(T), |T|, yaprak maskeleri.
    """
    m = len(agac.oz)
    ebeveyn = np.full(m, -1)
    for t in range(m):
        if agac.oz[t] != -1:
            ebeveyn[agac.sol[t]] = t
            ebeveyn[agac.sag[t]] = t
    yaprak_mi = agac.oz == -1
    agacta = np.ones(m, dtype=bool)        # düğüm budanmış dalın altında değil
    R = agac.sse
    R_dal = np.where(yaprak_mi, R, 0.0)    # R(T_t): t'nin altındaki yaprakların SSE toplamı
    n_yap = np.where(yaprak_mi, 1, 0)      # |T_t|
    for t in np.flatnonzero(yaprak_mi):
        a = ebeveyn[t]
        while a != -1:
            R_dal[a] += R[t]
            n_yap[a] += 1
            a = ebeveyn[a]
    alfa, RT, boy, maske = [0.0], [R_dal[0]], [n_yap[0]], [yaprak_mi.copy()]
    while not yaprak_mi[0]:
        aday = agacta & ~yaprak_mi
        g = np.full(m, np.inf)
        g[aday] = (R[aday] - R_dal[aday]) / (n_yap[aday] - 1)
        t = int(np.argmin(g))              # en zayıf bağ
        yigin = [agac.sol[t], agac.sag[t]]  # t'nin altını ağaçtan çıkar
        while yigin:
            u = yigin.pop()
            if u == -1 or not agacta[u]:
                continue
            agacta[u] = False
            yigin += [agac.sol[u], agac.sag[u]]
        yaprak_mi[t] = True
        fark_R, fark_n = R[t] - R_dal[t], n_yap[t] - 1
        R_dal[t], n_yap[t] = R[t], 1
        a = ebeveyn[t]
        while a != -1:
            R_dal[a] += fark_R
            n_yap[a] -= fark_n
            a = ebeveyn[a]
        alfa.append(g[t]); RT.append(R_dal[0]); boy.append(n_yap[0])
        maske.append(yaprak_mi & agacta)
    return np.array(alfa), np.array(RT), np.array(boy), maske


def dp_en_iyi(agac, alfa):
    """min_T C_alfa(T) dinamik programlamayla: best(t) = min(R(t) + alfa, best(sol) + best(sağ))."""
    def best(t):
        yap = agac.sse[t] + alfa
        if agac.oz[t] == -1:
            return yap
        return min(yap, best(agac.sol[t]) + best(agac.sag[t]))
    return best(0)


def sklearn_kazanc_denetimi(sk, X, y, min_yaprak=1):
    """sklearn ağacının her iç düğümünde seçilen bölme, bizim aramamızın en büyük kazancına eşit mi?

    Döndürür: (iç düğüm sayısı, seçimi bizimkinden farklı düğüm sayısı = eşit kazanç durumu,
               en büyük göreli kazanç açığı |kazanç_sk - kazanç_biz| / sum(y^2) (düğümde)).
    Payda sum(y^2): önek formülü bu büyüklükteki terimlerin farkıdır; yuvarlama hatası eps * sum(y^2).
    """
    yol = sk.decision_path(X).tocsc()       # yol[i, t] = 1: örnek i düğüm t'den geçer
    ag = sk.tree_
    ic, farkli, acik = 0, 0, 0.0
    for t in range(ag.node_count):
        if ag.children_left[t] == -1:
            continue
        ic += 1
        idx = yol[:, t].nonzero()[0]
        yt = y[idx]
        sol = X[idx, ag.feature[t]] <= ag.threshold[t]
        sse = lambda v: np.sum((v - v.mean()) ** 2)
        kaz_sk = sse(yt) - sse(yt[sol]) - sse(yt[~sol])
        adaylar = [(b[0], j, b[1]) for j in range(X.shape[1])
                   if (b := bolme_ara(X[idx, j], yt, min_yaprak)) is not None]
        kaz_biz, j_biz, s_biz = max(adaylar, key=lambda a: a[0])   # eşitlikte ilk öznitelik
        if j_biz != ag.feature[t] or s_biz != ag.threshold[t]:
            farkli += 1
        acik = max(acik, abs(kaz_sk - kaz_biz) / np.sum(yt ** 2))
    return ic, farkli, acik


def ayir(X, y, n_egitim, rng):
    sira = rng.permutation(len(y))
    return X[sira[:n_egitim]], y[sira[:n_egitim]], X[sira[n_egitim:]], y[sira[n_egitim:]]


def f32(X):
    """sklearn ağaçları X'i float32'ye çevirir; karşılaştırmada iki taraf aynı sayıları görsün."""
    return np.asarray(X, dtype=np.float32).astype(np.float64)


# ================================================================ 1. Elle örnek
print("=" * 70)
print("1. Elle örnek: x = 1..6, y = (1, 3, 2, 9, 10, 5)")
x = np.arange(1, 7, dtype=float)
y = np.array([1, 3, 2, 9, 10, 5], dtype=float)
S, Q = np.cumsum(y), np.cumsum(y ** 2)
print(f"S (önek toplamı) = {S}")
print(f"Q (önek kare toplamı) = {Q}")
print(f"SSE(kök) = Q6 - S6^2/6 = {Q[-1]} - {S[-1]**2/6:.4f} = {Q[-1] - S[-1]**2/6:.4f}")
print(" k  eşik  S_L  N_L  SSE_L   S_R  N_R  SSE_R   toplam  kazanç")
for k in range(1, 6):
    SL, SR = S[k - 1], S[-1] - S[k - 1]
    QL, QR = Q[k - 1], Q[-1] - Q[k - 1]
    sseL, sseR = QL - SL ** 2 / k, QR - SR ** 2 / (6 - k)
    kaz = SL ** 2 / k + SR ** 2 / (6 - k) - S[-1] ** 2 / 6
    print(f" {k}  {k + 0.5:4.1f} {SL:4.0f} {k:4d} {sseL:6.2f} {SR:5.0f} {6 - k:4d} {sseR:6.2f}"
          f" {sseL + sseR:8.2f} {kaz:7.2f}")
print("bolme_ara:", bolme_ara(x, y))
el = RegresyonAgaci(max_derinlik=2).fit(x[:, None], y)
print("derinlik-2 ağaç düğümleri (no, öznitelik, eşik, n, ortalama, SSE):")
for t in range(len(el.oz)):
    print(f"  t{t}: oz={el.oz[t]:2d} eşik={el.esik[t]:4.1f} n={el.n[t]} ort={el.deger[t]:.4f} "
          f"SSE={el.sse[t]:.4f}")
alfa, RT, boy, _ = en_zayif_bag(el)
print("en zayıf bağ dizisi: alfa =", alfa, " R(T) =", RT, " |T| =", boy)
sk = DecisionTreeRegressor(max_depth=2, random_state=0)
yol = sk.cost_complexity_pruning_path(x[:, None], y)
print("sklearn ccp_alphas =", yol.ccp_alphas, " impurities =", yol.impurities)
print("alfa / N =", alfa / 6, " R(T) / N =", RT / 6)
for a in (1.0, 5.0, 20.0, 60.0):
    print(f"  alfa = {a:4.1f}: DP en küçük C_alfa = {dp_en_iyi(el, a):.2f}")

# ================================================================ 2. Safsızlık ölçütleri
print("=" * 70)
print("2. Safsızlık ölçütleri (doğal log)")


def gini(p):
    return 2 * p * (1 - p)


def entropi(p):
    p = np.clip(p, 1e-300, 1)
    q = np.clip(1 - p, 1e-300, 1)
    return -(p * np.log(p) + q * np.log(q)) * (p > 0) * (p < 1)


def yanlis(p):
    return np.minimum(p, 1 - p)


def bolme_safsizlik(sayilar, I):
    """sayilar: [(sınıf0, sınıf1), ...] çocuklar. Ağırlıklı ortalama safsızlık."""
    N = sum(a + b for a, b in sayilar)
    return sum((a + b) / N * I(b / (a + b)) for a, b in sayilar)


for ad, ebeveyn_s, bolmeler in [
        ("ESL (400,400)", (400, 400), {"A": [(300, 100), (100, 300)], "B": [(200, 400), (200, 0)]}),
        ("konkavlık (80,20)", (80, 20), {"C": [(40, 0), (40, 20)]})]:
    print(f"-- {ad}")
    for I, iad in ((yanlis, "yanlış sınıf."), (gini, "Gini"), (entropi, "entropi")):
        e = bolme_safsizlik([ebeveyn_s], I)
        satir = f"  {iad:14s} ebeveyn {e:.4f}"
        for b, cocuk in bolmeler.items():
            c = bolme_safsizlik(cocuk, I)
            satir += f" | bölme {b}: {c:.4f} (düşüş {e - c:.4f})"
        print(satir)
w, pL, pR = 0.4, 0.0, 1 / 3
print(f"Gini düşüşü formülü 2 w (1-w) (pL-pR)^2 = {2 * w * (1 - w) * (pL - pR) ** 2:.4f}")

# 0/1 hedefte MSE ağacı = Gini ağacı (ikili sınıf)
rng = np.random.default_rng(0)
Xg = f32(rng.uniform(size=(600, 4)))
yg = (Xg[:, 0] + 0.5 * Xg[:, 1] + 0.3 * rng.normal(size=600) > 0.8).astype(float)
# (a) Kökte her öznitelikteki her aday bölmede: N * (Gini düşüşü) = 2 * (SSE düşüşü)
en_fark = 0.0
for j in range(Xg.shape[1]):
    xs_, ys_ = Xg[np.argsort(Xg[:, j]), j], yg[np.argsort(Xg[:, j])]
    for k in range(1, len(yg)):
        sol, sag = ys_[:k], ys_[k:]
        nG = len(yg) * gini(yg.mean()) - len(sol) * gini(sol.mean()) - len(sag) * gini(sag.mean())
        dS = np.sum((yg - yg.mean()) ** 2) - np.sum((sol - sol.mean()) ** 2) - np.sum((sag - sag.mean()) ** 2)
        en_fark = max(en_fark, abs(nG - 2 * dS))
print(f"kökte 4 x 599 aday bölme: maks |N·ΔGini - 2·ΔSSE| = {en_fark:.2e} (eşik 1e-9)")
# (b) Ağaçlar: 0/1 hedefe MSE ağacı ile DecisionTreeClassifier(gini)
for d in (3, 4, 5):
    biz = RegresyonAgaci(max_derinlik=d).fit(Xg, yg)
    skc = DecisionTreeClassifier(criterion="gini", max_depth=d, random_state=0).fit(Xg, yg)
    fark = np.max(np.abs(biz.predict(Xg) - skc.predict_proba(Xg)[:, 1]))
    ic, farkli, acik = sklearn_kazanc_denetimi(skc, Xg, yg)
    print(f"  derinlik {d}: olasılık farkı {fark:.2e}; iç düğüm {ic}, seçimi farklı düğüm {farkli}, "
          f"kazanç açığı en çok {acik:.1e} (eşik 1e-12)")

# ================================================================ 3. Önek toplamı vs saf arama
print("=" * 70)
print("3. Tek öznitelikte bölme araması: önek toplamı O(N ln N) vs saf O(N^2)")


def sure_olc(f, *arg, tekrar=5):
    """En kısa süre (ms) ve sonuç: tekrarların en hızlısı gürültüyü azaltır."""
    en_kisa = np.inf
    for _ in range(tekrar):
        t0 = time.perf_counter()
        sonuc = f(*arg)
        en_kisa = min(en_kisa, time.perf_counter() - t0)
    return 1e3 * en_kisa, sonuc


print("     N   aynı bölme   önek (ms)  oran    saf (ms)  oran   (oran: bir önceki N'ye göre süre katı)")
onceki = None
for N in (2000, 4000, 8000, 16000, 32000, 64000):
    xx = rng.uniform(size=N)
    yy = np.sin(6 * xx) + 0.3 * rng.normal(size=N)
    t1, b1 = sure_olc(bolme_ara, xx, yy)
    t2, b2 = sure_olc(bolme_ara_saf, xx, yy, tekrar=1)
    ayni = b1[1] == b2[1] and abs(b1[0] - b2[0]) < 1e-8 * abs(b2[0])
    o1, o2 = (t1 / onceki[0], t2 / onceki[1]) if onceki else (np.nan, np.nan)
    print(f"  {N:5d}   {str(ayni):10s} {t1:9.3f} {o1:5.1f} {t2:10.1f} {o2:5.1f}")
    onceki = (t1, t2)

# ================================================================ 4. Sıfırdan ağaç vs sklearn
print("=" * 70)
print("4. Sıfırdan regresyon ağacı vs sklearn DecisionTreeRegressor (make_friedman1)")
Xf, yf = make_friedman1(n_samples=3000, n_features=10, noise=1.0, random_state=0)
Xf = f32(Xf)
Xe, ye, Xt, yt = ayir(Xf, yf, 800, np.random.default_rng(1))
print(f"eğitim {len(ye)}, test {len(yt)}, öznitelik {Xf.shape[1]}")
print(" der. min_y  yaprak biz/sk  |fark| eğitim  |fark| test  eşit-kazanç düğüm  kazanç açığı  test MSE")
fark_essiz, acik_en = 0.0, 0.0
for min_yap in (1, 5):
    for d in (1, 2, 3, 4, 6, 8, 10, 12):
        biz = RegresyonAgaci(max_derinlik=d, min_yaprak=min_yap).fit(Xe, ye)
        skr = DecisionTreeRegressor(max_depth=d, min_samples_leaf=min_yap, random_state=0).fit(Xe, ye)
        f_e = np.max(np.abs(biz.predict(Xe) - skr.predict(Xe)))
        f_t = np.max(np.abs(biz.predict(Xt) - skr.predict(Xt)))
        ic, farkli, acik = sklearn_kazanc_denetimi(skr, Xe, ye, min_yap)
        acik_en = max(acik_en, acik)
        if farkli == 0:                     # eşitlik yoksa iki ağaç birebir aynı olmalı
            fark_essiz = max(fark_essiz, f_e, f_t)
        mse = np.mean((biz.predict(Xt) - yt) ** 2)
        print(f"  {d:3d} {min_yap:4d}   {biz.yaprak_sayisi():5d}/{skr.get_n_leaves():<5d}"
              f"  {f_e:12.2e}  {f_t:11.2e}   {farkli:4d} / {ic:<4d}     {acik:10.1e}  {min(mse, 99):8.4f}")
print(f"eşitliksiz ağaçlarda en büyük tahmin farkı: {fark_essiz:.2e} (eşik 1e-10) -> "
      f"{'GEÇTİ' if fark_essiz < 1e-10 else 'KALDI'}")
print(f"bütün sklearn düğümlerinde en büyük göreli kazanç açığı: {acik_en:.1e} (eşik 1e-12) -> "
      f"{'GEÇTİ' if acik_en < 1e-12 else 'KALDI'}")

# ================================================================ 5. Budama
print("=" * 70)
print("5. Maliyet-karmaşıklık budaması (en zayıf bağ)")
Xb, yb, Xkalan, ykalan = ayir(Xf, yf, 600, np.random.default_rng(2))
Xd, yd, Xs, ys_ = Xkalan[:300], ykalan[:300], Xkalan[300:], ykalan[300:]
T0 = RegresyonAgaci(min_yaprak=5).fit(Xb, yb)
alfa, RT, boy, maske = en_zayif_bag(T0)
skT0 = DecisionTreeRegressor(min_samples_leaf=5, random_state=0)
skyol = skT0.cost_complexity_pruning_path(Xb, yb)
Nb = len(yb)
print(f"T0: {T0.yaprak_sayisi()} yaprak, dizide {len(alfa)} alt ağaç; sklearn yolunda {len(skyol.ccp_alphas)}")
fa = np.max(np.abs(alfa / Nb - skyol.ccp_alphas))
fr = np.max(np.abs(RT / Nb - skyol.impurities))
print(f"maks |alfa/N - ccp_alpha| = {fa:.2e}, maks |R(T)/N - impurity| = {fr:.2e} (eşik 1e-9)")
# DP denetimi: her alfa için dizideki alt ağaç C_alfa'nın en küçüğünü verir
izgara = np.concatenate([alfa[1:] * (1 + 1e-9), (alfa[1:] + np.r_[alfa[2:], 2 * alfa[-1]]) / 2])
fark_dp = 0.0
for a in izgara:
    k = np.searchsorted(alfa, a, side="right") - 1   # alfa_k <= a olan son alt ağaç
    fark_dp = max(fark_dp, abs((RT[k] + a * boy[k]) - dp_en_iyi(T0, a)))
print(f"{len(izgara)} alfa değerinde |C_alfa(dizideki) - DP en küçüğü| en çok {fark_dp:.2e} (eşik 1e-8)")
mse_e = [np.mean((T0.predict(Xb, m) - yb) ** 2) for m in maske]
mse_d = [np.mean((T0.predict(Xd, m) - yd) ** 2) for m in maske]
mse_s = [np.mean((T0.predict(Xs, m) - ys_) ** 2) for m in maske]
k_en = int(np.argmin(mse_d))
print(f"doğrulamayla seçilen: |T| = {boy[k_en]}, alfa = {alfa[k_en]:.3f} (ccp_alpha = {alfa[k_en] / Nb:.5f})")
print(f"  eğitim MSE {mse_e[k_en]:.4f}, doğrulama MSE {mse_d[k_en]:.4f}, test MSE {mse_s[k_en]:.4f}")
print(f"T0 (budanmamış, {boy[0]} yaprak): eğitim MSE {mse_e[0]:.4f}, test MSE {mse_s[0]:.4f}")
sk_b = DecisionTreeRegressor(min_samples_leaf=5, random_state=0,
                             ccp_alpha=alfa[k_en] / Nb * (1 + 1e-9)).fit(Xb, yb)
print(f"sklearn ccp_alpha ile: {sk_b.get_n_leaves()} yaprak, tahmin farkı "
      f"{np.max(np.abs(sk_b.predict(Xs) - T0.predict(Xs, maske[k_en]))):.2e}")

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.semilogx(boy, mse_e, "o-", ms=3, label="eğitim")
ax.semilogx(boy, mse_d, "s-", ms=3, label="doğrulama")
ax.semilogx(boy, mse_s, "^-", ms=3, label="test")
ax.axvline(boy[k_en], color="gray", ls="--", lw=1, label=f"seçilen |T| = {boy[k_en]}")
ax.set_xlabel("yaprak sayısı |T| (log ölçek)")
ax.set_ylabel("MSE")
ax.set_title("En zayıf bağ dizisi boyunca hata (make_friedman1)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0004_budama.png", dpi=130)
plt.close(fig)

# ================================================================ 6. XOR
print("=" * 70)
print("6. XOR: kökte kazanç yok, derinlik 3'te tam ayrım")
iz = (np.arange(20) + 0.5) / 20             # 20 x 20 düzenli ızgara: her sütunda 10 tane 1
Xx = np.array([(a, b) for a in iz for b in iz])
yx = ((Xx[:, 0] > 0.5) ^ (Xx[:, 1] > 0.5)).astype(float)
sse = lambda v: np.sum((v - v.mean()) ** 2)
print(f"  SSE(kök) = {sse(yx):.2f}")
for j in range(2):
    kaz = [sse(yx) - sse(yx[Xx[:, j] <= s]) - sse(yx[Xx[:, j] > s]) for s in (iz[:-1] + 0.025)]
    print(f"  öznitelik {j}: 19 eşiğin kökteki kazançları en çok {max(np.abs(kaz)):.1e}")
print(" derinlik  yaprak  eğitim doğruluğu   (eşik yok)")
for d in (1, 2, 3, 4, 5, 6):
    a = RegresyonAgaci(max_derinlik=d).fit(Xx, yx)
    print(f"  {d:6d}  {a.yaprak_sayisi():6d}   {np.mean((a.predict(Xx) > 0.5) == yx):.3f}")
m = DecisionTreeRegressor(min_impurity_decrease=0.01, random_state=0).fit(Xx, yx)
print(f"  sklearn min_impurity_decrease=0.01: {m.get_n_leaves()} yaprak, "
      f"doğruluk {np.mean((m.predict(Xx) > 0.5) == yx):.3f}")

# ================================================================ 7. Kategorik öznitelik
print("=" * 70)
print("7. Kategorik öznitelik: kaba arama (2^(k-1) - 1 bölme) vs ortalamaya göre sıralama")


def kat_maliyet(sol, n, s, q, olcut):
    """sol: kategori maskesi. n, s, q: kategori başına sayı, y toplamı, y^2 toplamı."""
    toplam = 0.0
    for m in (sol, ~sol):
        nn, ss, qq = n[m].sum(), s[m].sum(), q[m].sum()
        p = ss / nn
        if olcut == "gini":
            toplam += nn * 2 * p * (1 - p)
        elif olcut == "entropi":
            toplam += nn * float(entropi(np.array(p)))
        else:                               # kare hata: SSE
            toplam += qq - ss ** 2 / nn
    return toplam


for olcut, k, ikili in (("gini", 6, True), ("entropi", 6, True), ("kare", 8, False)):
    rng = np.random.default_rng(4)
    eslesme, deneme = 0, 200
    for _ in range(deneme):
        n = rng.integers(5, 60, size=k).astype(float)
        if ikili:
            pk = rng.uniform(size=k)
            s = rng.binomial(n.astype(int), pk).astype(float)
            q = s.copy()                    # y^2 = y (0/1)
        else:
            mu = rng.normal(size=k)
            yk = [mu[c] + rng.normal(size=int(n[c])) for c in range(k)]
            s = np.array([v.sum() for v in yk])
            q = np.array([(v ** 2).sum() for v in yk])
        kaba = []
        for r in range(1, 2 ** (k - 1)):    # kategori k-1 her zaman sağda: her bölme bir kez
            sol = np.array([(r >> c) & 1 for c in range(k)], dtype=bool)
            kaba.append(kat_maliyet(sol, n, s, q, olcut))
        sira = np.argsort(s / n)            # ortalamaya (ikili hedefte 1 oranına) göre sırala
        sirali = []
        for c in range(1, k):
            sol = np.zeros(k, dtype=bool)
            sol[sira[:c]] = True
            sirali.append(kat_maliyet(sol, n, s, q, olcut))
        eslesme += abs(min(kaba) - min(sirali)) <= 1e-9 * abs(min(kaba))
    print(f"  {olcut:8s} k={k}: {len(kaba)} kaba bölme (2^(k-1)-1 = {2 ** (k - 1) - 1}), "
          f"{len(sirali)} sıralı bölme; aynı en iyi değer {eslesme}/{deneme}")

# ================================================================ 8. Vekil bölme
print("=" * 70)
print("8. Eksik değer: vekil bölme")


def vekil_ara(x, sol_mu):
    """x üzerinde, birincil bölmenin sol/sağ kararını en iyi taklit eden eşik ve yön."""
    sira = np.argsort(x, kind="stable")
    xs, L = x[sira], sol_mu[sira].astype(float)
    N = len(L)
    k = np.arange(1, N)
    solda_L = np.cumsum(L)[:-1]             # ilk k örnekte birincil "sol" sayısı
    sagda_R = (N - k) - (L.sum() - solda_L)  # kalanlarda birincil "sağ" sayısı
    uyum = (solda_L + sagda_R) / N           # "x <= s ise sola" kuralının uyumu
    uyum = np.where(xs[1:] > xs[:-1], uyum, -np.inf)
    i_d = int(np.argmax(uyum))
    i_t = int(np.argmax(np.where(np.isfinite(uyum), 1 - uyum, -np.inf)))   # ters yön: "x > s ise sola"
    if uyum[i_d] >= 1 - uyum[i_t]:
        return uyum[i_d], (xs[i_d] + xs[i_d + 1]) / 2, "<="
    return 1 - uyum[i_t], (xs[i_t] + xs[i_t + 1]) / 2, ">"


def veri_vekil(N, rng):
    z = rng.normal(size=(N, 3))
    X = np.column_stack([z[:, 0], 0.8 * z[:, 0] + 0.6 * z[:, 1], z[:, 2]])   # corr(x0, x1) = 0.8
    y = ((X[:, 0] > 0.3) ^ (rng.uniform(size=N) < 0.05)).astype(float)       # %5 etiket gürültüsü
    return X, y


rng = np.random.default_rng(5)
Xv, yv = veri_vekil(2000, rng)
kaz, s0 = bolme_ara(Xv[:, 0], yv)
sol0 = Xv[:, 0] <= s0
print(f"birincil bölme: x0 <= {s0:.4f}; sol oranı {sol0.mean():.3f}")
vekiller = []
for j in (1, 2):
    u, s, yon = vekil_ara(Xv[:, j], sol0)
    vekiller.append((u, j, s, yon))
    print(f"  aday vekil x{j}: uyum {u:.4f}, kural 'x{j} {yon} {s:.4f} ise sola'")
cogunluk = max(sol0.mean(), 1 - sol0.mean())
print(f"  çoğunluk kuralı (hepsini büyük çocuğa gönder) uyumu: {cogunluk:.4f}")
u, j, s, yon = max(vekiller)
# Test: x0 eksik; satırı vekil ya da çoğunlukla yönlendir; kütük (stump) yaprak değerleriyle sınıflandır
Xtv, ytv = veri_vekil(5000, rng)
gercek_sol = Xtv[:, 0] <= s0
vekil_sol = Xtv[:, j] <= s if yon == "<=" else Xtv[:, j] > s
cog_sol = np.full(len(ytv), sol0.mean() >= 0.5)
deger_sol, deger_sag = yv[sol0].mean() > 0.5, yv[~sol0].mean() > 0.5
for ad, yonlendir in (("x0 gözlenmiş (üst sınır)", gercek_sol), ("vekil x1", vekil_sol),
                      ("çoğunluk yönü", cog_sol)):
    tahmin = np.where(yonlendir, deger_sol, deger_sag)
    print(f"  {ad:26s}: doğru yön {np.mean(yonlendir == gercek_sol):.4f}, "
          f"test doğruluğu {np.mean(tahmin == ytv):.4f}")
# sklearn: eksik değer için vekil yok; eğitimde NaN görürse yönü kazanca göre öğrenir
Xnan = Xv.copy()
Xnan[rng.uniform(size=len(yv)) < 0.3, 0] = np.nan
skv = DecisionTreeClassifier(max_depth=1, random_state=0).fit(Xnan, yv)
Xtnan = Xtv.copy()
Xtnan[:, 0] = np.nan
print(f"  sklearn (eğitimde %30 NaN, testte x0 hep NaN): kök özniteliği x{skv.tree_.feature[0]}, "
      f"NaN sola mı = {bool(skv.tree_.missing_go_to_left[0])}, test doğruluğu "
      f"{np.mean(skv.predict(Xtnan) == ytv):.4f}")

# ================================================================ 9. Yüksek varyans
print("=" * 70)
print("9. Yüksek varyans: bootstrap örneklerinde ağaç yapısı")
rng = np.random.default_rng(6)
Xh = rng.uniform(size=(300, 2))
yh = ((Xh[:, 1] > 0.3 + 0.4 * Xh[:, 0]) ^ (rng.uniform(size=300) < 0.1)).astype(float)
g1, g2 = np.meshgrid(np.linspace(0, 1, 120), np.linspace(0, 1, 120))
izg = np.column_stack([g1.ravel(), g2.ravel()])
kokler, agaclar = [], []
for b in range(30):
    i = rng.integers(0, 300, size=300)      # bootstrap: yerine koyarak 300 çekim
    a = RegresyonAgaci(max_derinlik=4).fit(Xh[i], yh[i])
    agaclar.append(a)
    kokler.append((int(a.oz[0]), round(float(a.esik[0]), 3)))
print("ilk 10 bootstrap ağacının kökü (öznitelik, eşik):", kokler[:10])
print(f"30 ağaçta kök özniteliği x0: {sum(k[0] == 0 for k in kokler)}, x1: {sum(k[0] == 1 for k in kokler)};"
      f" kök eşiği aralığı [{min(k[1] for k in kokler):.3f}, {max(k[1] for k in kokler):.3f}]")
print(" derinlik  ortalama tahmin varyansı (ızgara, 30 bootstrap)")
for d in (1, 2, 3, 4, 6, 8, 12):
    P = np.array([RegresyonAgaci(max_derinlik=d).fit(Xh[i], yh[i]).predict(izg)
                  for i in (rng.integers(0, 300, size=300) for _ in range(30))])
    print(f"  {d:6d}   {P.var(axis=0).mean():.4f}")

fig, ax = plt.subplots(1, 2, figsize=(8.4, 4.0))
for k, a in enumerate(agaclar[:2]):
    ax[k].contourf(g1, g2, a.predict(izg).reshape(g1.shape), levels=[-0.01, 0.5, 1.01],
                   colors=["#dbe6f6", "#f8dcc8"])
    ax[k].plot([0, 1], [0.3, 0.7], "k--", lw=1, label="gerçek sınır")
    ax[k].scatter(Xh[:, 0], Xh[:, 1], c=yh, cmap="coolwarm", s=8, edgecolor="none")
    ax[k].set_title(f"bootstrap {k + 1}: kök x{a.oz[0]} ≤ {a.esik[0]:.3f}")
    ax[k].set_xlabel("x0")
    ax[k].set_ylabel("x1")
    ax[k].legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0004_varyans.png", dpi=130)
plt.close(fig)

# ================================================================ 10. Eksene paralel sınır
print("=" * 70)
print("10. Dönük sınır y = 1[x1 > x0]: özgün öznitelik vs 45 derece döndürülmüş öznitelik")
rng = np.random.default_rng(7)
Xr = rng.uniform(-1, 1, size=(2000, 2))
yr = (Xr[:, 1] > Xr[:, 0]).astype(float)
Xrt = rng.uniform(-1, 1, size=(5000, 2))
yrt = (Xrt[:, 1] > Xrt[:, 0]).astype(float)
R45 = np.array([[1, -1], [1, 1]]) / np.sqrt(2)   # u = (x0 + x1)/√2, v = (x1 - x0)/√2


def dondur(X):
    return X @ R45.T


print(" derinlik  yaprak(özgün)  doğruluk(özgün)  yaprak(dönük)  doğruluk(dönük)")
for d in (1, 2, 4, 6, 8, 10):
    a1 = RegresyonAgaci(max_derinlik=d).fit(Xr, yr)
    a2 = RegresyonAgaci(max_derinlik=d).fit(dondur(Xr), yr)
    acc1 = np.mean((a1.predict(Xrt) > 0.5) == yrt)
    acc2 = np.mean((a2.predict(dondur(Xrt)) > 0.5) == yrt)
    print(f"  {d:6d}   {a1.yaprak_sayisi():10d}   {acc1:14.4f}   {a2.yaprak_sayisi():11d}   {acc2:14.4f}")

fig, ax = plt.subplots(1, 2, figsize=(8.4, 4.0))
h1, h2 = np.meshgrid(np.linspace(-1, 1, 300), np.linspace(-1, 1, 300))
izr = np.column_stack([h1.ravel(), h2.ravel()])
for k, (ad, a, donus) in enumerate((("özgün, derinlik 4", RegresyonAgaci(max_derinlik=4).fit(Xr, yr), False),
                                     ("döndürülmüş, derinlik 1",
                                      RegresyonAgaci(max_derinlik=1).fit(dondur(Xr), yr), True))):
    z = a.predict(dondur(izr) if donus else izr).reshape(h1.shape)
    ax[k].contourf(h1, h2, z, levels=[-0.01, 0.5, 1.01], colors=["#dbe6f6", "#f8dcc8"])
    ax[k].plot([-1, 1], [-1, 1], "k--", lw=1, label="gerçek sınır x1 = x0")
    ax[k].set_title(f"{ad}: {a.yaprak_sayisi()} yaprak")
    ax[k].set_xlabel("x0")
    ax[k].set_ylabel("x1")
    ax[k].set_aspect("equal")
    ax[k].legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0004_eksen_paralel.png", dpi=130)
plt.close(fig)

# ================================================================ 11. Değişmezlik
print("=" * 70)
print("11. Monoton dönüşüme ve ölçeklemeye değişmezlik (derinlik 6, make_friedman1)")
a0 = RegresyonAgaci(max_derinlik=6).fit(Xe, ye)
for ad, f in (("100 x - 7 (doğrusal ölçekleme)", lambda X: 100 * X - 7),
              ("exp(3 x) (doğrusal olmayan monoton)", lambda X: np.exp(3 * X)),
              ("x^3 (doğrusal olmayan monoton)", lambda X: X ** 3)):
    a1 = RegresyonAgaci(max_derinlik=6).fit(f(Xe), ye)
    ayni_yaprak = np.array_equal(a0.yaprak(Xe), a1.yaprak(f(Xe)))
    f_e = np.max(np.abs(a0.predict(Xe) - a1.predict(f(Xe))))
    farkli_t = int(np.sum(a0.predict(Xt) != a1.predict(f(Xt))))
    print(f"  {ad:36s}: eğitim yaprakları aynı = {ayni_yaprak}, eğitim farkı {f_e:.1e}, "
          f"test tahmini farklı {farkli_t}/{len(yt)}")

print("\nPNG:", "0004_budama.png", "0004_varyans.png", "0004_eksen_paralel.png")
print(f"süre: {time.perf_counter() - BASLA:.1f} sn")
