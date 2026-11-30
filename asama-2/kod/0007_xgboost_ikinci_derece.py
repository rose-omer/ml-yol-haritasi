"""Ders 0007 — XGBoost: ikinci dereceden amaç ve bölme (xgboost_ikinci_derece).

Bölümler:
  1. Elle örnek: x = 1..6, y = (0, 1, 0, 1, 1, 1), log-kayıp, p0 = 0,5; g, h, kazanç tablosu,
     w*, amaç değeri; xgboost (tree_method="exact") dökümüyle karşılaştırma; min_child_weight ve gamma
  2. Log-kayıp: g = p - y, h = p(1-p) sonlu farkla; ikinci dereceden açılımın hatası;
     amacın ağırlıklı kare kayıp yazımı (h ağırlık, -g/h etiket)
  3. Sıfırdan XGBoost (Ders 0006 iskeleti + ikinci dereceden kazanç ve yaprak ağırlığı) ile
     xgboost exact: ilk ağacın bölmeleri, kazanç, cover, yaprak; bütün ağaçlar; tahmin farkı
  4. Gamma: büyütmeden sonra alttan budama (XOR); kare kayıpta h = 1 ve cover = örnek sayısı
  5. Seyrekliğe duyarlı bölme: eksik değer için öğrenilen varsayılan yön; xgboost ile karşılaştırma
  6. Yaklaşık bölme: h ağırlıklı kuantil adayları; global ve yerel öneri; ağırlıksız adaylar
  7. Sütun bloğu: bir kez sıralama + seviye seviye doğrusal tarama; aynı ağaç, süre;
     dağınık bellek erişimi; xgboost iş parçacığı sayısı
  8. Satır ve sütun alt örnekleme (xgboost): doğrulama log-kaybı
Yalnız CPU, tohum sabit. Grafikler PNG (kod/cikti/0007_*.png).
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb
from scipy import stats
from sklearn.metrics import roc_auc_score

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
BASLA = time.perf_counter()
RT_EPS = 1e-6                              # xgboost kRtEps: kazanç bundan büyükse bölünür
F32 = np.float32


# ---------------------------------------------------------------- log-kayıp, g ve h
def sigmoid(F):
    """xgboost gibi float32: 1 / (1 + exp(-F))."""
    F = np.asarray(F, dtype=F32)
    return F32(1) / (F32(1) + np.exp(-F))


def log_kayip(y, F):
    """Örnek başına l(y, F) = ln(1 + e^F) - y F (F: log-odds, Ders 0003)."""
    F = np.asarray(F, dtype=float)
    return np.logaddexp(0.0, F) - y * F


def gradyan_hessian(y, F):
    """g = dl/dF = p - y, h = d2l/dF2 = p(1 - p); xgboost gibi float32 ve h >= 1e-16."""
    p = sigmoid(F)
    g = p - y.astype(F32)
    h = np.maximum(p * (F32(1) - p), F32(1e-16))
    return g.astype(float), h.astype(float)


# ---------------------------------------------------------------- XGBoost ağacı (Ders 0006 iskeleti)
class XGBAgaci:
    """Ders 0004/0006'daki ağacın aynısı; y yerine (g, h) alır.

    Ders 0006'dan farklar (yalnız bunlar):
      - bölme puanı: G_L^2/(H_L+lam) + G_R^2/(H_R+lam) - G^2/(H+lam)   (XGB (7), 1/2 çarpansız)
      - yaprak değeri: w* = -G/(H+lam)                                (XGB (5))
      - min_child_weight: her çocukta sum h >= mcw
      - eksik değer (NaN): Algoritma 3, varsayılan yön öğrenilir
      - gamma: büyütmeden sonra alttan budama (kazanç < gamma ise iki yaprağı birleştir)
      - adaylar: None ise kesin açgözlü (Algoritma 1); "global"/"yerel" ise yaklaşık (Algoritma 2)
    Bölme kuralı xgboost gibi: x < eşik ise sol. Eşik float32 orta nokta.
    """

    def __init__(self, max_derinlik=3, lam=1.0, gamma=0.0, mcw=1.0, adaylar=None, eps=0.3,
                 agirlikli=True, eksik_var=None):
        self.max_derinlik, self.lam, self.gamma, self.mcw = max_derinlik, lam, gamma, mcw
        self.adaylar, self.eps, self.agirlikli = adaylar, eps, agirlikli
        self.eksik_var = eksik_var         # öznitelik başına: eğitim sütununda NaN var mı

    # --- düğüm istatistikleri
    def _puan(self, G, H):
        return G * G / (H + self.lam)

    def _agirlik(self, G, H):
        return 0.0 if H < self.mcw or H <= 0 else -G / (H + self.lam)

    def fit(self, X, g, h):
        X = np.asarray(X, dtype=F32)
        if self.eksik_var is None:
            self.eksik_var = np.isnan(X).any(axis=0)
        alanlar = ("oz", "esik", "sol", "sag", "vsol", "kazanc", "G", "H", "w")
        for ad in alanlar:
            setattr(self, ad, [])
        self.global_aday = None
        if self.adaylar == "global":       # ağaç başına bir kez öner (XGB §3.2)
            self.global_aday = [kuantil_aday(X[:, j], h, self.eps, self.agirlikli) for j in range(X.shape[1])]
        self._buyut(X, g, h, np.arange(len(g)), 0)
        for ad in alanlar:
            setattr(self, ad, np.array(getattr(self, ad)))
        self._buda()
        return self

    def _yeni(self, G, H):
        for ad, v in (("oz", -1), ("esik", F32(0)), ("sol", -1), ("sag", -1), ("vsol", True),
                      ("kazanc", 0.0), ("G", G), ("H", H), ("w", self._agirlik(G, H))):
            getattr(self, ad).append(v)
        return len(self.oz) - 1

    def _oznitelik_bolme(self, x, g, h, G, H, j):
        """Tek öznitelikte en iyi (kazanç, eşik, varsayılan sol mu). Algoritma 1 ve 3."""
        var = ~np.isnan(x)
        sira = np.argsort(x[var], kind="stable")
        xs, gs, hs = x[var][sira], g[var][sira], h[var][sira]
        n = len(xs)
        kok = self._puan(G, H)
        en_iyi = (-np.inf, F32(0), True)
        if n == 0:
            return en_iyi
        if self.adaylar is None:           # kesin: her farklı komşu çifti arası
            kL = np.flatnonzero(xs[1:] != xs[:-1]) + 1          # solda kL örnek
            esik = (xs[kL - 1] + xs[kL]) * F32(0.5)
        else:                              # yaklaşık: yalnız önerilen eşikler (x < s solda)
            s = self.global_aday[j] if self.adaylar == "global" else kuantil_aday(xs, hs, self.eps, self.agirlikli)
            kL = np.searchsorted(xs, s, side="left")
            tut = (kL > 0) & (kL < n)
            kL, esik = kL[tut], s[tut]
        cG, cH = np.concatenate([[0.0], np.cumsum(gs)]), np.concatenate([[0.0], np.cumsum(hs)])
        Gm, Hm = G - cG[-1], H - cH[-1]    # eksik değerli örneklerin toplamı
        uc = self.eksik_var[j] and self.adaylar is None
        yonler = []
        if self.eksik_var[j]:              # ileri tarama (küçükten büyüğe): eksikler sağa
            GL, HL, es = cG[kL], cH[kL], esik
            if uc:                         # uç aday: var olanların hepsi solda, eksikler sağda
                GL, HL = np.append(GL, cG[-1]), np.append(HL, cH[-1])
                es = np.append(es, F32(xs[-1] + (np.abs(xs[-1]) + F32(RT_EPS))))
            yonler.append((False, GL, HL, es))
        # geri tarama (büyükten küçüğe): eksikler sola; sol = küçük değerler + eksikler
        GL, HL, es = (cG[kL] + Gm)[::-1], (cH[kL] + Hm)[::-1], esik[::-1]
        if uc:                             # uç aday: var olanların hepsi sağda, eksikler solda
            GL, HL = np.append(GL, Gm), np.append(HL, Hm)
            es = np.append(es, F32(xs[0] - (np.abs(xs[0]) + F32(RT_EPS))))
        yonler.append((True, GL, HL, es))
        for vsol, GL, HL, es in yonler:    # diziler xgboost'un değerlendirme sırasında
            if len(GL) == 0:
                continue
            GR, HR = G - GL, H - HL
            gecerli = (HL >= self.mcw) & (HR >= self.mcw)
            kaz = np.where(gecerli, self._puan(GL, HL) + self._puan(GR, HR) - kok, -np.inf)
            k = int(np.argmax(kaz))        # eşitlikte ilk değerlendirilen kalır
            if kaz[k] > en_iyi[0]:         # yalnız kesin iyileşme yönü değiştirir
                en_iyi = (float(kaz[k]), F32(es[k]), vsol)
        return en_iyi

    def _buyut(self, X, g, h, idx, derinlik):
        G, H = g[idx].sum(), h[idx].sum()
        dugum = self._yeni(G, H)
        if derinlik >= self.max_derinlik:
            return dugum
        en_iyi = (-np.inf, -1, F32(0), True)
        for j in range(X.shape[1]):
            kaz, esik, vsol = self._oznitelik_bolme(X[idx, j], g[idx], h[idx], G, H, j)
            if kaz > en_iyi[0]:            # eşitlikte küçük numaralı öznitelik kalır
                en_iyi = (kaz, j, esik, vsol)
        kaz, j, esik, vsol = en_iyi
        if j < 0 or not kaz > RT_EPS:      # xgboost: kazanç > kRtEps değilse yaprak
            return dugum
        x = X[idx, j]
        sol_mu = np.where(np.isnan(x), vsol, x < esik)
        self.oz[dugum], self.esik[dugum], self.vsol[dugum], self.kazanc[dugum] = j, esik, vsol, kaz
        self.sol[dugum] = self._buyut(X, g, h, idx[sol_mu], derinlik + 1)
        self.sag[dugum] = self._buyut(X, g, h, idx[~sol_mu], derinlik + 1)
        return dugum

    def _buda(self):
        """Alttan budama: iki çocuğu yaprak ve kazancı < gamma olan düğüm yaprak olur; tekrar et."""
        degisti = True
        while degisti:
            degisti = False
            for t in range(len(self.oz)):
                if self.oz[t] < 0:
                    continue
                if self.oz[self.sol[t]] < 0 and self.oz[self.sag[t]] < 0 and self.kazanc[t] < self.gamma:
                    self.oz[t], self.sol[t], self.sag[t] = -1, -1, -1
                    degisti = True

    def apply(self, X):
        X = np.asarray(X, dtype=F32)
        dugum = np.zeros(len(X), dtype=int)
        while True:
            ic = self.oz[dugum] >= 0
            if not ic.any():
                return dugum
            d = dugum[ic]
            x = X[ic, self.oz[d]]
            git_sol = np.where(np.isnan(x), self.vsol[d], x < self.esik[d])
            dugum[ic] = np.where(git_sol, self.sol[d], self.sag[d])

    def predict(self, X):
        return self.w[self.apply(X)]

    def yaprak_sayisi(self):
        return int(np.sum(self.oz < 0) - np.sum(self._kopuk()))

    def _kopuk(self):
        """Budamayla ağaçtan kopan düğümler (kökten ulaşılamayan)."""
        ulasilir = np.zeros(len(self.oz), dtype=bool)
        yigin = [0]
        while yigin:
            t = yigin.pop()
            ulasilir[t] = True
            if self.oz[t] >= 0:
                yigin += [self.sol[t], self.sag[t]]
        return ~ulasilir


def kuantil_aday(x, h, eps, agirlikli=True):
    """h ağırlıklı kuantil adayları (XGB (8)-(9)).

    r(z) = sum_{x<z} h / sum h  (8). Adaylar en küçük değerden başlar, en büyük değerde biter;
    ardışık iki adayın sıra farkı eps'ten küçüktür (9): her adımda r(s_son) + eps'i aşmayan
    en uzak değer seçilir. Eskiz (sketch) veri yapısı yerine tam sıralama kullanılır; eskiz
    sıraları kendi yaklaşıklık hatasıyla verir; bu hata (9)'daki eps'ten ayrıdır. Bölme kuralı: x < s ise sol.
    """
    var = ~np.isnan(x)
    x, w = x[var], (h[var] if agirlikli else np.ones(var.sum()))
    if len(x) == 0:
        return np.array([], dtype=F32)
    sira = np.argsort(x, kind="stable")
    xs, ws = x[sira], w[sira]
    u, ilk = np.unique(xs, return_index=True)               # farklı değerler, ilk konumları
    r = np.concatenate([[0.0], np.cumsum(ws)])[ilk] / ws.sum()   # r(u_i) = sum_{x<u_i} h / sum h
    sec, i = [0], 0
    while i < len(u) - 1:
        j = int(np.searchsorted(r, r[i] + eps, side="left")) - 1  # r(u_j) < r(u_i) + eps olan en büyük j
        i = max(j, i + 1)                  # tek değerin ağırlığı eps'i aşsa da ilerle
        sec.append(i)
    return u[sec].astype(F32)


class XGBoost:
    """İkinci dereceden boosting (XGB §2.2): her adımda g, h; ağaç; F += eta * w."""

    def __init__(self, M=10, eta=0.3, base_score=0.5, alt_orn=1.0, tohum=0, **agac_ayar):
        self.M, self.eta, self.F0 = M, eta, np.log(base_score / (1 - base_score))
        self.alt_orn, self.tohum, self.agac_ayar = alt_orn, tohum, agac_ayar

    def fit(self, X, y, X_test=None, y_test=None):
        rng = np.random.default_rng(self.tohum)
        X = np.asarray(X, dtype=F32)
        eksik_var = np.isnan(X).any(axis=0)
        F = np.full(len(y), self.F0, dtype=F32)                 # xgboost gibi float32 marj
        Ft = None if X_test is None else np.full(len(X_test), self.F0, dtype=F32)
        self.agaclar, self.egitim_kaybi, self.test_auc = [], [], []
        for _ in range(self.M):
            g, h = gradyan_hessian(y, F)                         # XGB (3): g_i, h_i
            sec = np.arange(len(y))
            if self.alt_orn < 1.0:
                sec = np.sort(rng.choice(len(y), int(self.alt_orn * len(y)), replace=False))
            agac = XGBAgaci(eksik_var=eksik_var, **self.agac_ayar).fit(X[sec], g[sec], h[sec])
            agac.w = (F32(self.eta) * agac.w.astype(F32)).astype(F32)   # döküm "leaf" = eta * w*
            F = (F + agac.predict(X)).astype(F32)
            self.agaclar.append(agac)
            self.egitim_kaybi.append(log_kayip(y, F).mean())
            if Ft is not None:
                Ft = (Ft + agac.predict(X_test)).astype(F32)
                self.test_auc.append(roc_auc_score(y_test, Ft))
        return self

    def karar(self, X):
        F = np.full(len(X), self.F0, dtype=F32)
        for a in self.agaclar:
            F = (F + a.predict(X)).astype(F32)
        return F


# ---------------------------------------------------------------- xgboost dökümü
def xgb_egit(X, y, M, **ayar):
    p = dict(objective="binary:logistic", tree_method="exact", base_score=0.5, eta=0.3,
             max_depth=3, reg_lambda=1.0, gamma=0.0, min_child_weight=1.0, nthread=1, seed=0)
    p.update(ayar)
    return xgb.train(p, xgb.DMatrix(X, label=y, missing=np.nan), M)


def dokum(booster):
    return [json.loads(t) for t in booster.get_dump(with_stats=True, dump_format="json")]


def karsilastir(agac, d, t=0, sonuc=None):
    """Benim ağacım (düğüm t) ile xgboost JSON düğümü d'yi yinelemeli karşılaştır.

    sonuc: düğüm sayısı, yapı farkı, en büyük |kazanç|, |cover|, |yaprak| farkı (göreli kazanç).
    """
    if sonuc is None:
        sonuc = dict(dugum=0, yapi=0, kazanc=0.0, cover=0.0, yaprak=0.0, esik=0.0)
    sonuc["dugum"] += 1
    sonuc["cover"] = max(sonuc["cover"], abs(agac.H[t] - d["cover"]))
    if "leaf" in d or agac.oz[t] < 0:
        if not ("leaf" in d and agac.oz[t] < 0):
            sonuc["yapi"] += 1
            return sonuc
        sonuc["yaprak"] = max(sonuc["yaprak"], abs(float(agac.w[t]) - d["leaf"]))
        return sonuc
    j = int(d["split"][1:])
    vsol = d["missing"] == d["yes"]
    if j != agac.oz[t] or vsol != bool(agac.vsol[t]):
        sonuc["yapi"] += 1
        return sonuc
    sonuc["esik"] = max(sonuc["esik"], abs(float(agac.esik[t]) - d["split_condition"]))
    sonuc["kazanc"] = max(sonuc["kazanc"], abs(agac.kazanc[t] - d["gain"]) / max(1.0, abs(d["gain"])))
    cocuk = {c["nodeid"]: c for c in d["children"]}
    karsilastir(agac, cocuk[d["yes"]], agac.sol[t], sonuc)
    karsilastir(agac, cocuk[d["no"]], agac.sag[t], sonuc)
    return sonuc


def esl_10_2(N, rng, gurultu=0.0):
    """ESL (10.2): X ~ N(0, I_10), y = 1 eğer sum x_j^2 > chi2_10(0.5) (Ders 0006'daki üreteç)."""
    X = rng.normal(size=(N, 10)).astype(F32)
    y = (np.sum(X.astype(float) ** 2, axis=1) > stats.chi2.ppf(0.5, 10)).astype(float)
    cevir = rng.random(N) < gurultu
    y[cevir] = 1 - y[cevir]
    return X, y


# ===================================================================== 1. Elle örnek
print("=== 1. Elle örnek: x = 1..6, y = (0, 1, 0, 1, 1, 1), log-kayıp, base_score = 0.5 ===")
x6 = np.arange(1.0, 7.0, dtype=F32).reshape(-1, 1)
y6 = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 1.0])
lam = 1.0
g6, h6 = gradyan_hessian(y6, np.zeros(6))
G, H = g6.sum(), h6.sum()
print("g = p - y =", g6, " h = p(1-p) =", h6)
print(f"G = {G:.6f}  H = {H:.6f}  G^2/(H+lam) = {G**2/(H+lam):.6f}  tek yaprak w* = {-G/(H+lam):.6f}")
print("eşik   G_L     H_L    G_R     H_R    G_L^2/(H_L+l)  G_R^2/(H_R+l)  kazanç(1/2 yok)  XGB (7) (1/2 var)")
for k in range(1, 6):
    GL, HL = g6[:k].sum(), h6[:k].sum()
    GR, HR = G - GL, H - HL
    kaz = GL**2 / (HL + lam) + GR**2 / (HR + lam) - G**2 / (H + lam)
    print(f"{k + 0.5:.1f}  {GL: .4f}  {HL:.4f}  {GR: .4f}  {HR:.4f}   {GL**2/(HL+lam):.6f}       "
          f"{GR**2/(HR+lam):.6f}       {kaz: .6f}        {0.5*kaz: .6f}")
GL, HL = g6[:3].sum(), h6[:3].sum()
GR, HR = G - GL, H - HL
wL, wR = -GL / (HL + lam), -GR / (HR + lam)
amac0 = -0.5 * G**2 / (H + lam)
amac1 = -0.5 * (GL**2 / (HL + lam) + GR**2 / (HR + lam))
print(f"en iyi eşik 3.5: w_L* = {wL:.6f}  w_R* = {wR:.6f}")
print(f"XGB (6) amaç: tek yaprak {amac0:.6f}, bölünmüş {amac1:.6f}, fark {amac0 - amac1:.6f} = kazanç/2")
el = XGBAgaci(max_derinlik=1, lam=1.0, mcw=0.0).fit(x6, g6, h6)
print(f"XGBAgaci: eşik {el.esik[0]}, kazanç {el.kazanc[0]:.6f}, yapraklar {el.w[el.sol[0]]:.6f} {el.w[el.sag[0]]:.6f}")
for mcw, gam in ((0.0, 0.0), (1.0, 0.0), (0.75, 0.0), (0.0, 0.9), (0.0, 1.1)):
    b = xgb_egit(x6, y6, 1, max_depth=1, min_child_weight=mcw, gamma=gam)
    print(f"xgboost mcw={mcw:<4} gamma={gam:<3}: {b.get_dump(with_stats=True)[0].strip().replace(chr(10), ' | ').replace(chr(9), '')}")
print(f"eta * w*: sol {0.3 * wL:.7f}  sağ {0.3 * wR:.7f}  tek yaprak {0.3 * (-G / (H + lam)):.7f}")
# ikinci dereceden yaklaşım ile gerçek kayıp düşüşü (eta = 1)
for ad, w_ in (("tek yaprak", np.full(6, -G / (H + lam))), ("bölünmüş", np.where(x6[:, 0] < 3.5, wL, wR))):
    gercek = log_kayip(y6, w_).sum() + 0.5 * lam * np.sum(np.unique(w_) ** 2) - log_kayip(y6, np.zeros(6)).sum()
    yaklasik = np.sum(g6 * w_ + 0.5 * h6 * w_**2) + 0.5 * lam * np.sum(np.unique(w_) ** 2)
    print(f"  {ad:10s}: ikinci dereceden amaç değişimi {yaklasik: .6f}, gerçek değişim {gercek: .6f}")

# ===================================================================== 2. g, h ve ağırlıklı kare kayıp
print("\n=== 2. Log-kayıpta g = p - y, h = p(1-p); ağırlıklı kare kayıp yazımı ===")
rng = np.random.default_rng(2)
yb = (rng.random(200) < 0.4).astype(float)
Fb = rng.normal(scale=2.0, size=200)
e = 1e-4
g_say = (log_kayip(yb, Fb + e) - log_kayip(yb, Fb - e)) / (2 * e)
h_say = (log_kayip(yb, Fb + e) - 2 * log_kayip(yb, Fb) + log_kayip(yb, Fb - e)) / e**2
p = 1 / (1 + np.exp(-Fb))
print(f"max |g - sonlu fark| = {np.max(np.abs(p - yb - g_say)):.2e}  max |h - sonlu fark| = {np.max(np.abs(p*(1-p) - h_say)):.2e}")
print(f"h aralığı [{(p*(1-p)).min():.6f}, {(p*(1-p)).max():.6f}] (üst sınır 1/4)")
f = rng.normal(scale=0.5, size=200)
gg, hh = p - yb, p * (1 - p)
sol_taraf = np.sum(gg * f + 0.5 * hh * f**2)
sag_taraf = np.sum(0.5 * hh * (f - (-gg / hh)) ** 2) - np.sum(gg**2 / (2 * hh))
print(f"sum[g f + h f^2/2] = {sol_taraf:.10f}; sum h/2 (f - (-g/h))^2 - sum g^2/(2h) = {sag_taraf:.10f}")
for d in (0.1, 0.5, 1.0, 2.0):
    gercek = np.sum(log_kayip(yb, Fb + d) - log_kayip(yb, Fb))
    yaklasik = np.sum(gg * d + 0.5 * hh * d**2)
    print(f"  her F'ye f = {d}: gerçek değişim {gercek: .6f}, ikinci dereceden {yaklasik: .6f}, fark {gercek - yaklasik: .2e}")

# ===================================================================== 3. Sıfırdan ve xgboost exact
print("\n=== 3. Sıfırdan XGBoost ile xgboost tree_method='exact' ===")
rng = np.random.default_rng(0)
Xtr, ytr = esl_10_2(2000, rng, gurultu=0.1)
Xte, yte = esl_10_2(5000, rng, gurultu=0.1)
for ayar in (dict(max_derinlik=4, lam=1.0, gamma=0.0, mcw=1.0),
             dict(max_derinlik=5, lam=5.0, gamma=2.0, mcw=3.0)):
    t0 = time.perf_counter()
    benim = XGBoost(M=20, eta=0.3, **ayar).fit(Xtr, ytr)
    t_benim = time.perf_counter() - t0
    bst = xgb_egit(Xtr, ytr, 20, max_depth=ayar["max_derinlik"], reg_lambda=ayar["lam"],
                   gamma=ayar["gamma"], min_child_weight=ayar["mcw"])
    agaclar = dokum(bst)
    print(f"ayar {ayar}: benim süre {t_benim:.2f} sn")
    s0 = karsilastir(benim.agaclar[0], agaclar[0])
    print(f"  ilk ağaç: {s0['dugum']} düğüm, yapı farkı {s0['yapi']}, max |eşik farkı| {s0['esik']:.1e}, "
          f"max göreli |kazanç farkı| {s0['kazanc']:.1e}, max |cover farkı| {s0['cover']:.1e}, max |yaprak farkı| {s0['yaprak']:.1e}")
    if ayar["lam"] == 1.0:
        a0, d0 = benim.agaclar[0], agaclar[0]
        print(f"  kök: benim f{a0.oz[0]} < {a0.esik[0]:.6f} kazanç {a0.kazanc[0]:.6f} cover {a0.H[0]:.4f} | "
              f"xgboost {d0['split']} < {d0['split_condition']:.6f} kazanç {d0['gain']:.6f} cover {d0['cover']:.4f}")
        yap = sorted([t for t in range(len(a0.oz)) if a0.oz[t] < 0], key=lambda t: -a0.H[t])[:2]
        for t in yap:
            print(f"  yaprak {t}: G = {a0.G[t]: .6f} H = {a0.H[t]:.6f} w* = {-a0.G[t]/(a0.H[t]+1):.6f} "
                  f"eta*w* = {a0.w[t]: .7f}")
    yapi_toplam = sum(karsilastir(a, d)["yapi"] for a, d in zip(benim.agaclar, agaclar))
    dugum_toplam = sum(karsilastir(a, d)["dugum"] for a, d in zip(benim.agaclar, agaclar))
    fark = np.max(np.abs(benim.karar(Xte) - bst.predict(xgb.DMatrix(Xte), output_margin=True)))
    print(f"  20 ağaç: {dugum_toplam} düğüm, yapı farkı {yapi_toplam}; test marjı max farkı {fark:.2e} "
          f"(eşik 1e-5: {'GEÇTİ' if fark < 1e-5 and yapi_toplam == 0 else 'KALDI'})")

# ===================================================================== 4. Gamma budaması ve kare kayıp
print("\n=== 4. Gamma: büyüt, sonra alttan buda (XOR); kare kayıpta cover = örnek sayısı ===")
rng = np.random.default_rng(4)
Xx = rng.random((400, 2)).astype(F32)
yx = ((Xx[:, 0] > 0.5) ^ (Xx[:, 1] > 0.5)).astype(float)
gx, hx = gradyan_hessian(yx, np.zeros(400))
for gam in (0.0, 5.0, 200.0):
    a = XGBAgaci(max_derinlik=2, lam=1.0, gamma=gam, mcw=1.0).fit(Xx, gx, hx)
    b = dokum(xgb_egit(Xx, yx, 1, max_depth=2, gamma=gam))[0]
    k = karsilastir(a, b)
    print(f"gamma = {gam:5.1f}: kök kazancı {a.kazanc[0]:.4f}, çocuk kazançları "
          f"{a.kazanc[a.sol[0]] if a.sol[0] >= 0 else float('nan'):.4f} {a.kazanc[a.sag[0]] if a.sag[0] >= 0 else float('nan'):.4f}; "
          f"yaprak sayısı {a.yaprak_sayisi()}; xgboost ile yapı farkı {k['yapi']}")
on_kesme = XGBAgaci(max_derinlik=2, lam=1.0, gamma=0.0, mcw=1.0).fit(Xx, gx, hx)
print(f"ön kesme (kazanç < 5 ise bölme) kökte durur: kök kazancı {on_kesme.kazanc[0]:.4f} < 5")
# kare kayıp: g = F - y, h = 1; min_child_weight = en az örnek sayısı
Xr = rng.random((300, 3)).astype(F32)
yr = 3 * Xr[:, 0] + np.sin(6 * Xr[:, 1]) + 0.3 * rng.normal(size=300)
br = xgb.train(dict(objective="reg:squarederror", tree_method="exact", base_score=0.0, eta=1.0, max_depth=3,
                    reg_lambda=0.0, min_child_weight=40, nthread=1), xgb.DMatrix(Xr, label=yr), 1)
dr = dokum(br)[0]
gr, hr = -yr, np.ones(300)
ar = XGBAgaci(max_derinlik=3, lam=0.0, mcw=40).fit(Xr, gr, hr)
kr = karsilastir(ar, dr)
yapraklar = [t for t in range(len(ar.oz)) if ar.oz[t] < 0 and not ar._kopuk()[t]]
print(f"kare kayıp, lam=0, mcw=40: yapı farkı {kr['yapi']}, max |yaprak farkı| {kr['yaprak']:.1e}; "
      f"yaprak örnek sayıları {[int(ar.H[t]) for t in yapraklar]} (hepsi >= 40)")
t = yapraklar[0]
idx = ar.apply(Xr) == t
print(f"  yaprak {t}: w* = -G/H = {ar.w[t]:.6f}, artık ortalaması mean(y) = {yr[idx].mean():.6f}")

# ===================================================================== 5. Eksik değer
print("\n=== 5. Seyrekliğe duyarlı bölme: öğrenilen varsayılan yön ===")
rng = np.random.default_rng(5)
Xm, ym = esl_10_2(2000, rng, gurultu=0.1)
Xm_te, ym_te = esl_10_2(5000, rng, gurultu=0.1)
for X_ in (Xm, Xm_te):
    for j in range(5):                     # x0..x4'ün %20'si eksik; eksiklik y ile ilişkili (|x| büyükse)
        eksik = (rng.random(len(X_)) < 0.1) | ((np.abs(X_[:, j]) > 1.5) & (rng.random(len(X_)) < 0.5))
        X_[eksik, j] = np.nan
print(f"eksik oranı (x0..x4): {np.isnan(Xm[:, :5]).mean():.3f}")
benim_m = XGBoost(M=20, eta=0.3, max_derinlik=4, lam=1.0, mcw=1.0).fit(Xm, ym)
bst_m = xgb_egit(Xm, ym, 20, max_depth=4)
agaclar_m = dokum(bst_m)
yapi = sum(karsilastir(a, d)["yapi"] for a, d in zip(benim_m.agaclar, agaclar_m))
fark = np.max(np.abs(benim_m.karar(Xm_te) - bst_m.predict(xgb.DMatrix(Xm_te, missing=np.nan), output_margin=True)))
a0 = benim_m.agaclar[0]
ic = [t for t in range(len(a0.oz)) if a0.oz[t] >= 0]
print("ilk ağacın iç düğümleri (öznitelik, eşik, eksik nereye):",
      [(f"f{a0.oz[t]}", round(float(a0.esik[t]), 4), "sol" if a0.vsol[t] else "sağ") for t in ic])
print(f"20 ağaçta yapı ve yön farkı {yapi}; test marjı max farkı {fark:.2e} "
      f"(eşik 1e-5: {'GEÇTİ' if fark < 1e-5 and yapi == 0 else 'KALDI'})")
# kökte bir öznitelik için iki yön: eksikler sağda / solda
g0, h0 = gradyan_hessian(ym, np.zeros(len(ym)))
x0 = Xm[:, 0]
mis = np.isnan(x0)
print(f"x0 eksik örneklerde y ortalaması {ym[mis].mean():.4f}, var olanlarda {ym[~mis].mean():.4f}")
k0 = XGBAgaci(max_derinlik=1, eksik_var=np.isnan(Xm).any(axis=0))
k0.lam, k0.mcw = 1.0, 1.0
for j in (0, 5):
    sonuc = k0._oznitelik_bolme(Xm[:, j], g0, h0, g0.sum(), h0.sum(), j)
    print(f"  kök, f{j}: en iyi kazanç {sonuc[0]:.4f}, eşik {sonuc[1]:.4f}, eksikler {'sola' if sonuc[2] else 'sağa'}")

# ===================================================================== 6. Yaklaşık bölme
print("\n=== 6. Yaklaşık bölme: h ağırlıklı kuantil adayları, global ve yerel öneri ===")
rng = np.random.default_rng(6)
Xa, ya = esl_10_2(4000, rng, gurultu=0.05)
Xa_te, ya_te = esl_10_2(5000, rng, gurultu=0.05)
yontemler = {
    "kesin açgözlü": dict(adaylar=None),
    "global eps=0.3": dict(adaylar="global", eps=0.3),
    "yerel eps=0.3": dict(adaylar="yerel", eps=0.3),
    "global eps=0.05": dict(adaylar="global", eps=0.05),
    "global eps=0.3, ağırlıksız": dict(adaylar="global", eps=0.3, agirlikli=False),
    "yerel eps=0.3, ağırlıksız": dict(adaylar="yerel", eps=0.3, agirlikli=False),
}
egriler = {}
print("yöntem                        eğitim log-kaybı  test AUC   süre (sn)")
for ad, ayar in yontemler.items():
    t0 = time.perf_counter()
    m = XGBoost(M=60, eta=0.3, max_derinlik=5, lam=1.0, mcw=1.0, **ayar).fit(Xa, ya, Xa_te, ya_te)
    egriler[ad] = np.array(m.test_auc)
    print(f"{ad:28s}  {m.egitim_kaybi[-1]:.6f}          {m.test_auc[-1]:.6f}   {time.perf_counter() - t0:.1f}")
# ağırlıklı ve ağırlıksız adayların kök kazancı (h'nin çok değiştiği geç bir adımda)
m30 = XGBoost(M=30, eta=0.3, max_derinlik=5, lam=1.0, mcw=1.0).fit(Xa, ya)
g30, h30 = gradyan_hessian(ya, m30.karar(Xa))
print(f"30. adımdan sonra h: min {h30.min():.2e}, medyan {np.median(h30):.4f}, max {h30.max():.4f}")
kesin = XGBAgaci(max_derinlik=1, mcw=1.0).fit(Xa, g30, h30).kazanc[0]
print(f"kökte en iyi kazanç: kesin {kesin:.4f}")
for eps in (0.3, 0.1):
    kw = XGBAgaci(max_derinlik=1, mcw=1.0, adaylar="global", eps=eps).fit(Xa, g30, h30).kazanc[0]
    ku = XGBAgaci(max_derinlik=1, mcw=1.0, adaylar="global", eps=eps, agirlikli=False).fit(Xa, g30, h30).kazanc[0]
    print(f"  eps = {eps}: h ağırlıklı adaylar {kw:.4f} (kesinin %{100*kw/kesin:.1f}'i), "
          f"ağırlıksız adaylar {ku:.4f} (%{100*ku/kesin:.1f})")
print("öznitelik başına en iyi kazancın kesine oranı, 10 öznitelik ortalaması (30. adım, kök):")
kk = XGBAgaci(max_derinlik=1, mcw=1.0)
kk.eksik_var = np.zeros(10, dtype=bool)
kesin_j = np.array([kk._oznitelik_bolme(Xa[:, j], g30, h30, g30.sum(), h30.sum(), j)[0] for j in range(10)])
for eps in (0.3, 0.1, 0.05):
    oran = {}
    for agirlikli in (True, False):
        kk.adaylar, kk.eps, kk.agirlikli = "global", eps, agirlikli
        kk.global_aday = [kuantil_aday(Xa[:, j], h30, eps, agirlikli) for j in range(10)]
        oran[agirlikli] = np.mean([kk._oznitelik_bolme(Xa[:, j], g30, h30, g30.sum(), h30.sum(), j)[0] / kesin_j[j]
                                   for j in range(10)])
    print(f"  eps = {eps:<4}: h ağırlıklı {oran[True]:.4f}, ağırlıksız {oran[False]:.4f}")
x_ornek = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=F32)
h_ornek = np.array([0.01, 0.01, 0.01, 0.01, 0.25, 0.25, 0.25, 0.25])
print("elle aday örneği: x = 1..8, h =", h_ornek, "eps = 0.3 ->",
      kuantil_aday(x_ornek, h_ornek, 0.3), "| ağırlıksız ->", kuantil_aday(x_ornek, h_ornek, 0.3, False))
for ad, a_ in (("h ağırlıklı", kuantil_aday(x_ornek, h_ornek, 0.3)), ("ağırlıksız", kuantil_aday(x_ornek, h_ornek, 0.3, False))):
    print(f"  {ad}: r(s) =", np.round([h_ornek[x_ornek < s_].sum() / h_ornek.sum() for s_ in a_], 4))
print("global aday sayısı (öznitelik başına, kökte):",
      {eps: len(kuantil_aday(Xa[:, 0], h30, eps)) for eps in (0.3, 0.1, 0.05)})

fig, ax = plt.subplots(figsize=(7.5, 4.2))
stil = {"kesin açgözlü": ("k", "-"), "global eps=0.3": ("C0", "--"), "yerel eps=0.3": ("C1", "-"),
        "global eps=0.05": ("C2", "-."), "global eps=0.3, ağırlıksız": ("C0", ":"),
        "yerel eps=0.3, ağırlıksız": ("C1", ":")}
for ad, auc in egriler.items():
    ax.plot(np.arange(1, len(auc) + 1), auc, color=stil[ad][0], ls=stil[ad][1], label=ad)
ax.set_xlabel("ağaç sayısı")
ax.set_ylabel("test AUC")
ax.set_title("Kesin ve yaklaşık bölme (ESL 10.2 verisi, N = 4000)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0007_yaklasik_bolme.png", dpi=130)
plt.close(fig)

# ===================================================================== 7. Sütun bloğu, önbellek, paralellik
print("\n=== 7. Sütun bloğu: bir kez sırala, seviye seviye doğrusal tara ===")


def blok_agac(X, g, h, sirali, max_derinlik, lam=1.0, mcw=1.0):
    """Yoğun veri, kesin açgözlü, seviye seviye (xgboost colmaker gibi).

    sirali[j]: X[:, j]'nin argsort'u, eğitimden önce BİR KEZ hesaplanır (sütun bloğu, XGB §4.1).
    Her seviyede her öznitelik için: blok sırasını düğüme göre kararlı grupla (int16 -> taban
    sıralaması, O(N)); grup içinde önek toplamı; bütün düğümlerin adayları tek geçişte.
    Döndürür: her örneğin son yaprağındaki eta'sız w*.
    """
    N, d = X.shape
    dugum = np.zeros(N, dtype=np.int16)    # seviyedeki düğüm numarası; -1: yaprakta durdu
    w = np.zeros(N)
    for derinlik in range(max_derinlik + 1):
        n_d = int(dugum.max()) + 1
        aktif = dugum >= 0
        Gd = np.bincount(dugum[aktif], g[aktif], n_d)
        Hd = np.bincount(dugum[aktif], h[aktif], n_d)
        en_iyi = np.full(n_d, -np.inf)
        oz, esik = np.full(n_d, -1), np.zeros(n_d, dtype=F32)
        if derinlik < max_derinlik:
            for j in range(d):
                o = sirali[j][aktif[sirali[j]]]            # bloktaki sıra, durmuş örnekler atılır
                nd = dugum[o]
                o = o[np.argsort(nd, kind="stable")]       # düğüme göre grupla, x sırası korunur
                nd, xs = dugum[o], X[o, j]
                cg, ch = np.cumsum(g[o]), np.cumsum(h[o])
                bas = np.searchsorted(nd, np.arange(n_d))  # her grubun başlangıcı
                onceki_g = np.where(bas > 0, cg[bas - 1], 0.0)[nd]
                onceki_h = np.where(bas > 0, ch[bas - 1], 0.0)[nd]
                GL, HL = cg - onceki_g, ch - onceki_h       # grup içi önek toplamı (solda: o ve öncesi)
                GR, HR = Gd[nd] - GL, Hd[nd] - HL
                aday = np.r_[(nd[1:] == nd[:-1]) & (xs[1:] != xs[:-1]), False]
                aday &= (HL >= mcw) & (HR >= mcw)
                kaz = np.where(aday, GL**2/(HL+lam) + GR**2/(HR+lam) - Gd[nd]**2/(Hd[nd]+lam), -np.inf)
                for t in range(n_d):               # grup başına en iyi (eşitlikte en büyük eşik)
                    a, b = bas[t], (bas[t + 1] if t + 1 < n_d else len(nd))
                    if b - a < 2:
                        continue
                    k = b - 1 - int(np.argmax(kaz[a:b][::-1]))
                    if kaz[k] > en_iyi[t]:
                        en_iyi[t], oz[t] = kaz[k], j
                        esik[t] = (xs[k] + xs[k + 1]) * F32(0.5)
        bol = en_iyi > RT_EPS
        dur = aktif & ~bol[np.maximum(dugum, 0)]
        w[dur] = np.where(Hd[dugum[dur]] < mcw, 0.0, -Gd[dugum[dur]] / (Hd[dugum[dur]] + lam))
        yeni = np.full(n_d, -1, dtype=np.int16)
        yeni[bol] = 2 * np.arange(bol.sum())
        devam = aktif & ~dur
        t_ = dugum[devam]
        sag = ~(X[devam, oz[t_]] < esik[t_])
        dugum_yeni = np.full(N, -1, dtype=np.int16)
        dugum_yeni[devam] = yeni[t_] + sag
        dugum = dugum_yeni
        if not devam.any():
            break
    return w


rng = np.random.default_rng(7)
Xb_, yb_ = esl_10_2(40000, rng, gurultu=0.1)
gb_, hb_ = gradyan_hessian(yb_, np.zeros(len(yb_)))
t0 = time.perf_counter()
sirali = [np.argsort(Xb_[:, j], kind="stable") for j in range(Xb_.shape[1])]
t_sirala = time.perf_counter() - t0
sureler_blok, sureler_dugum = [], []
for tekrar in range(3):
    t0 = time.perf_counter()
    wb = blok_agac(Xb_, gb_, hb_, sirali, max_derinlik=6)
    sureler_blok.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    ad_ = XGBAgaci(max_derinlik=6, lam=1.0, mcw=1.0).fit(Xb_, gb_, hb_)
    sureler_dugum.append(time.perf_counter() - t0)
wd = ad_.predict(Xb_)
print(f"N = {len(yb_)}, 10 öznitelik, derinlik 6, {ad_.yaprak_sayisi()} yaprak")
print(f"bir kez sıralama: {t_sirala:.3f} sn (ağaçlar arasında yeniden kullanılır)")
print(f"düğüm başına argsort (XGBAgaci): {min(sureler_dugum):.3f} sn; blok + seviye taraması: {min(sureler_blok):.3f} sn")
print(f"iki yolun yaprak değerleri max farkı: {np.max(np.abs(wb - wd)):.1e} (aynı ağaç)")
# dağınık erişim: g'yi sıralı x düzeninde okumak (dolaylı indeks) ve bitişik okumak
Nb = 4_000_000
gbuyuk = rng.random(Nb)
perm = rng.permutation(Nb)
ardisik = np.arange(Nb)


def en_hizli(f, tekrar=5):
    s = np.inf
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        s = min(s, time.perf_counter() - t0)
    return s


t_bit = en_hizli(lambda: np.cumsum(gbuyuk[ardisik]))
t_dag = en_hizli(lambda: np.cumsum(gbuyuk[perm]))
print(f"N = {Nb}: g[bitişik indeks] + cumsum {1e3*t_bit:.1f} ms; g[rastgele indeks] + cumsum {1e3*t_dag:.1f} ms "
      f"(oran {t_dag/t_bit:.1f})")
Xp, yp = esl_10_2(50000, np.random.default_rng(8), gurultu=0.1)
dp = xgb.DMatrix(Xp, label=yp)
print("xgboost exact, N = 50000, 10 öznitelik, derinlik 6, 5 ağaç (3 denemenin en kısası):")
t1 = None
for nt in (1, 2, 4):
    p = dict(objective="binary:logistic", tree_method="exact", base_score=0.5, max_depth=6, nthread=nt, seed=0)
    s = np.inf
    for _ in range(3):
        t0 = time.perf_counter()
        bp = xgb.train(p, dp, 5)
        s = min(s, time.perf_counter() - t0)
    t1 = s if t1 is None else t1
    if nt == 1:
        tahmin1 = bp.predict(dp, output_margin=True)
    ayni = np.max(np.abs(bp.predict(dp, output_margin=True) - tahmin1))
    print(f"  nthread = {nt}: {s:.2f} sn (hızlanma {t1/s:.2f}); tahmin farkı nthread=1'e göre {ayni:.1e}")

# ===================================================================== 8. Satır ve sütun alt örnekleme
print("\n=== 8. Satır ve sütun alt örnekleme (xgboost, eta = 0.1, derinlik 6, 400 ağaç) ===")
rng = np.random.default_rng(9)
Xs_tr, ys_tr = esl_10_2(2000, rng, gurultu=0.15)
Xs_va, ys_va = esl_10_2(5000, rng, gurultu=0.15)
Xg = rng.normal(size=(7000, 20)).astype(F32)                   # 20 gürültü özniteliği ekle
Xs_tr = np.hstack([Xs_tr, Xg[:2000]])
Xs_va = np.hstack([Xs_va, Xg[2000:]])
dtr, dva = xgb.DMatrix(Xs_tr, label=ys_tr), xgb.DMatrix(Xs_va, label=ys_va)
ayarlar = {"alt örnekleme yok": {}, "subsample=0.5": dict(subsample=0.5),
           "colsample_bytree=0.5": dict(colsample_bytree=0.5), "colsample_bylevel=0.5": dict(colsample_bylevel=0.5),
           "subsample=0.5 + colsample_bytree=0.5": dict(subsample=0.5, colsample_bytree=0.5)}
egri_alt = {}
print("ayar                                   en iyi aşama  en küçük doğr. log-kaybı  400. aşamada  süre (sn)")
for ad, ek in ayarlar.items():
    p = dict(objective="binary:logistic", tree_method="exact", base_score=0.5, eta=0.1, max_depth=6,
             nthread=1, seed=0, eval_metric="logloss")
    p.update(ek)
    kayit = {}
    t0 = time.perf_counter()
    xgb.train(p, dtr, 400, evals=[(dva, "dogr")], evals_result=kayit, verbose_eval=False)
    s = time.perf_counter() - t0
    v = np.array(kayit["dogr"]["logloss"])
    egri_alt[ad] = v
    print(f"{ad:38s}  {int(np.argmin(v)) + 1:5d}         {v.min():.5f}                  {v[-1]:.5f}      {s:.2f}")
try:
    xgb.train(dict(objective="binary:logistic", tree_method="exact", colsample_bynode=0.5, nthread=1), dtr, 1)
except xgb.core.XGBoostError as hata:
    print("colsample_bynode + exact:", str(hata).split(": ")[-1].strip())
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for ad, v in egri_alt.items():
    ax.plot(np.arange(1, len(v) + 1), v, label=ad)
ax.set_xlabel("ağaç sayısı")
ax.set_ylabel("doğrulama log-kaybı")
ax.set_ylim(0.5, 0.66)
ax.set_title("Satır ve sütun alt örnekleme (10 bilgili + 20 gürültü özniteliği)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0007_alt_ornekleme.png", dpi=130)
plt.close(fig)

# ----- Şekil: ikinci dereceden yaklaşım ve lambda (elle örneğin sağ yaprağı)
wler = np.linspace(-1, 4, 300)
yR = y6[3:]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for lam_, renk in ((0.0, "C0"), (1.0, "C1")):
    gercek = np.array([log_kayip(yR, np.full(3, w_)).sum() - log_kayip(yR, np.zeros(3)).sum() + 0.5 * lam_ * w_**2
                       for w_ in wler])
    yaklasik = GR * wler + 0.5 * (HR + lam_) * wler**2
    ax[0].plot(wler, gercek, color=renk, label=f"gerçek, λ = {lam_:g}")
    ax[0].plot(wler, yaklasik, color=renk, ls="--", label=f"ikinci dereceden, λ = {lam_:g}")
    ax[0].plot(-GR / (HR + lam_), -0.5 * GR**2 / (HR + lam_), "o", color=renk)
ax[0].set_xlabel("yaprak ağırlığı w")
ax[0].set_ylabel("amaç değişimi")
ax[0].set_ylim(-2.2, 1.0)
ax[0].set_title("Sağ yaprak (x = 4, 5, 6; y = 1): G = -1,5, H = 0,75")
ax[0].legend(fontsize=7)
ax[0].grid(alpha=0.3)
lamlar = np.linspace(0, 10, 200)
ax[1].plot(lamlar, -GR / (HR + lamlar), label=r"$w^*_R = -G_R/(H_R+\lambda)$")
ax[1].plot(lamlar, -GL / (HL + lamlar), label=r"$w^*_L = -G_L/(H_L+\lambda)$")
ax[1].plot(lamlar, GL**2/(HL+lamlar) + GR**2/(HR+lamlar) - G**2/(H+lamlar), label="kazanç (½'siz)")
ax[1].axhline(0, color="k", lw=0.6)
ax[1].set_xlabel("λ")
ax[1].set_title("λ yaprak ağırlığını ve kazancı küçültür")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0007_taylor_lambda.png", dpi=130)
plt.close(fig)

print("\nPNG:", "0007_taylor_lambda.png", "0007_yaklasik_bolme.png", "0007_alt_ornekleme.png")
print(f"süre: {time.perf_counter() - BASLA:.1f} sn")
