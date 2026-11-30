"""Ders 0011 — RANSAC ve sağlam kestirim.

Bölümler:
  1. Elle örnek: tek aykırı değerle en küçük kareler, etki formülü, iki noktadan doğru,
     RANSAC ve MSAC puanı, yineleme sayısı, ki-kare eşiği, üç noktadan çember, Huber ve Cauchy ağırlığı
  2. Yineleme sayısı N = ln(1-p)/ln(1-w^s): SZ Tablo 6.2 denetimi ve deneyle denetim
     (yerine koyarak ve koymadan örnekleme)
  3. Doğru için RANSAC (NumPy): sabit N, uyarlamalı N, son en küçük kareler, MSAC, LO-RANSAC
  4. Eşik ve gürültü sigma: ki-kare eşiği, iç değer yakalama oranı, MAD ile sigma kestirimi
  5. Çember için RANSAC: üç nokta, dejenere örnek, Kasa iyileştirmesi
  6. Aykırı değer oranına göre başarı olasılığı: kuram ve deney (grafik)
  7. PROSAC: kaliteye göre sıralı örnekleme, ilk temiz örneğe kadar yineleme
  8. M-tahminciler: Huber ve Cauchy IRLS, scipy least_squares ile denetim, RANSAC ile karşılaştırma
  9. Homografide OpenCV: RANSAC, USAC_DEFAULT, USAC_PROSAC, USAC_MAGSAC; sentetik veride eşik taraması
     ve box / box_in_scene örnek görüntüleri (kamera karesi yerine)
Yalnız CPU, yaklaşık 30-40 saniye. Tohum sabit.
"""
import time
from math import comb
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats

KOK = Path(__file__).resolve().parent
VERI = KOK.parent / "veri" / "opencv"
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)


def baslik(metin):
    print(f"\n=== {metin} ===")


# ---------------------------------------------------------------------------
# Ortak yardımcılar
# ---------------------------------------------------------------------------
def yineleme_sayisi(p, w, s):
    """N = ln(1-p) / ln(1-w^s), yukarı yuvarlanır (SZ (6.30))."""
    if w >= 1.0:
        return 1
    if w <= 0.0:
        return np.inf
    return int(np.ceil(np.log(1 - p) / np.log(1 - w**s)))


def dogru_iki_nokta(P):
    """İki noktadan normal biçimde doğru: n·x = c, |n| = 1. Noktalar çakışıksa None (dejenere)."""
    d = P[1] - P[0]
    uz = np.hypot(d[0], d[1])
    if uz < 1e-9:
        return None
    n = np.array([-d[1], d[0]]) / uz        # yön vektörünü 90 derece döndür: normal
    return n, float(n @ P[0])


def dogru_tls(P):
    """Dik uzaklık karelerini en küçükleyen doğru: c = n·ortalama, n = saçılım matrisinin en küçük özvektörü."""
    m = P.mean(axis=0)
    Z = P - m
    ozdeger, ozvektor = np.linalg.eigh(Z.T @ Z)   # artan sırada özdeğer
    n = ozvektor[:, 0]
    return n, float(n @ m)


def dogru_artik(model, X):
    n, c = model
    return X @ n - c                         # işaretli dik uzaklık


def cember_uc_nokta(P, R_en_cok=1e4):
    """Üç noktadan çember. Doğrusal 2x2 sistem; det küçükse ya da yarıçap aşırı büyükse None."""
    A = 2.0 * np.array([P[1] - P[0], P[2] - P[0]])
    b = np.array([P[1] @ P[1] - P[0] @ P[0], P[2] @ P[2] - P[0] @ P[0]])
    olcek = np.abs(A).max() ** 2 + 1e-12
    if abs(np.linalg.det(A)) < 1e-9 * olcek:
        return None
    merkez = np.linalg.solve(A, b)
    R = float(np.linalg.norm(P[0] - merkez))
    if R > R_en_cok:
        return None
    return merkez, R


def cember_kasa(P):
    """Kasa cebirsel uydurması: x^2 + y^2 + D x + E y + F = 0 doğrusal en küçük kareler."""
    A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
    b = -(P[:, 0] ** 2 + P[:, 1] ** 2)
    D, E, F = np.linalg.lstsq(A, b, rcond=None)[0]
    merkez = np.array([-D / 2, -E / 2])
    return merkez, float(np.sqrt(merkez @ merkez - F))


def cember_artik(model, X):
    merkez, R = model
    return np.linalg.norm(X - merkez, axis=1) - R


def ransac(X, uydur, artik, s, esik, rng, p=0.99, N_sabit=None, N_en_cok=100_000,
           kayip="ransac", ls_uydur=None, lo=False, kayit=False):
    """Genel RANSAC / MSAC / LO-RANSAC döngüsü.

    N_sabit verilirse yineleme sayısı sabittir; verilmezse uyarlamalıdır (her yeni en iyi modelde
    w_hat = iç değer oranı ile N yeniden hesaplanır). Dejenere örnek de bir yineleme sayılır.
    Dönüş: model, iç değer maskesi, yineleme sayısı, dejenere örnek sayısı, N geçmişi.
    """
    n = len(X)
    t2 = esik**2

    def puan(r):                                   # küçük puan iyidir
        if kayip == "ransac":
            return -np.count_nonzero(r**2 <= t2)   # iç değer sayısının eksisi
        return np.minimum(r**2, t2).sum()          # MSAC: kesik kare kayıp

    en_iyi, en_iyi_puan = None, np.inf
    N = N_sabit if N_sabit is not None else N_en_cok
    k, dejenere, gecmis = 0, 0, []
    while k < N:
        k += 1
        idx = rng.choice(n, s, replace=False)      # en küçük örnek: s farklı nokta
        model = uydur(X[idx])
        if model is None:
            dejenere += 1
            continue
        r = artik(model, X)
        q = puan(r)
        if q < en_iyi_puan:
            if lo:                                 # yerel iyileştirme: iç değerlerle yinelenen LS
                for _ in range(5):
                    ic = r**2 <= t2
                    if ic.sum() <= s:
                        break
                    yeni = ls_uydur(X[ic])
                    r_yeni = artik(yeni, X)
                    q_yeni = puan(r_yeni)
                    if q_yeni >= q:
                        break
                    model, r, q = yeni, r_yeni, q_yeni
            en_iyi, en_iyi_puan = model, q
            w_hat = np.count_nonzero(r**2 <= t2) / n
            if N_sabit is None:
                N = min(N_en_cok, yineleme_sayisi(p, w_hat, s))
            if kayit:
                gecmis.append((k, round(float(w_hat), 4), int(N)))
    ic = artik(en_iyi, X) ** 2 <= t2
    return en_iyi, ic, k, dejenere, gecmis


def dogru_verisi(rng, n, eps, sigma=1.0, a=0.5, b=20.0, kutu=100.0):
    """y = a x + b doğrusu üzerinde izotrop gürültülü iç değerler + kutuda düzgün aykırı değerler."""
    n_ic = int(round(n * (1 - eps)))
    x = rng.uniform(0, kutu, n_ic)
    ic = np.column_stack([x, a * x + b]) + rng.normal(0, sigma, (n_ic, 2))
    dis = rng.uniform(0, kutu, (n - n_ic, 2))
    X = np.vstack([ic, dis])
    etiket = np.r_[np.ones(n_ic, bool), np.zeros(n - n_ic, bool)]
    return X, etiket


def aci_farki(model, a):
    """Model doğrusunun gerçek eğimli doğruyla açı farkı (derece)."""
    n = model[0]
    yon = np.array([n[1], -n[0]])
    gercek = np.array([1.0, a]) / np.hypot(1.0, a)
    return np.degrees(np.arccos(min(1.0, abs(yon @ gercek))))


# ---------------------------------------------------------------------------
# 1. Elle örnek
# ---------------------------------------------------------------------------
baslik("1. Elle örnek")
x = np.arange(6.0)
y = np.array([1.0, 3.0, 5.0, 7.0, 9.0, 1.0])            # son nokta aykırı: doğrusu 11 olmalı
X1 = np.column_stack([x, np.ones(6)])
a_ls, b_ls = np.linalg.lstsq(X1, y, rcond=None)[0]
xo, Sxx = x.mean(), ((x - x.mean()) ** 2).sum()
Sxy = ((x - xo) * y).sum()
print(f"x ortalama {xo:.4f}, y ortalama {y.mean():.4f}, Sxx {Sxx:.4f}, Sxy {Sxy:.4f}")
print(f"LS (6 nokta): a = {a_ls:.4f}, b = {b_ls:.4f}   (gerçek a = 2, b = 1)")
Delta = 1.0 - 11.0
da = (x[5] - xo) * Delta / Sxx
db = Delta / 6 - xo * da
print(f"etki formülü: Delta = {Delta:.0f}, da = {da:.4f}, db = {db:.4f} -> a = {2 + da:.4f}, b = {1 + db:.4f}")
for D in (-10, -100, -1000):
    print(f"  Delta = {D:6d}: a = {2 + (x[5] - xo) * D / Sxx:9.4f}")

P = np.column_stack([x, y])
n_, c_ = dogru_iki_nokta(P[[1, 4]])
r_ = dogru_artik((n_, c_), P)
print(f"(1,3) ve (4,9): n = {n_}, c = {c_:.4f}; dik uzaklıklar {r_}")
t = 1.0
print(f"t = {t}: iç değer sayısı {np.count_nonzero(np.abs(r_) <= t)}")
m2 = dogru_iki_nokta(P[[0, 5]])
r2 = dogru_artik(m2, P)
print(f"(0,1) ve (5,1): n = {m2[0]}, c = {m2[1]:.4f}; dik uzaklıklar {r2}; iç değer {np.count_nonzero(np.abs(r2) <= t)}")
# MSAC: aynı sayıda iç değer, farklı kalite
for ad, bb in (("A: y = 2x + 1", 1.0), ("B: y = 2x + 1.8", 1.8)):
    nB = np.array([-2.0, 1.0]) / np.sqrt(5.0)
    rB = P @ nB - bb / np.sqrt(5.0)
    print(f"{ad}: dik uzaklık {rB}, iç değer {np.count_nonzero(rB**2 <= t * t)}, "
          f"MSAC = {np.minimum(rB**2, t * t).sum():.4f}")
for s in (2, 3, 4, 8):
    kesin = np.log(1 - 0.99) / np.log(1 - 0.5**s)
    yaklasik = -np.log(1 - 0.99) / 0.5**s
    print(f"p=0.99, w=0.5, s={s}: ln(1-p)/ln(1-w^s) = {kesin:.4f} -> N = {yineleme_sayisi(0.99, 0.5, s)}; "
          f"yaklaşık -ln(1-p)/w^s = {yaklasik:.2f}")
for w in (0.3, 0.45):
    print(f"uyarlamalı: w_hat = {w}: N = {yineleme_sayisi(0.99, w, 2)}")
print(f"ki-kare 0.95 eşiği: m=1 -> {stats.chi2.ppf(0.95, 1):.4f}, m=2 -> {stats.chi2.ppf(0.95, 2):.4f}, "
      f"2 ln 20 = {2 * np.log(20):.4f}; sqrt: {np.sqrt(stats.chi2.ppf(0.95, 1)):.4f}, {np.sqrt(stats.chi2.ppf(0.95, 2)):.4f}")
Pc = np.array([[7.0, 1.0], [2.0, 6.0], [-3.0, 1.0]])
A_c = 2.0 * np.array([Pc[1] - Pc[0], Pc[2] - Pc[0]])
print(f"çember: A = {A_c.tolist()}, det(A) = {np.linalg.det(A_c):.1f}, model = {cember_uc_nokta(Pc)}")
print(f"doğrusal üç nokta (0,0),(1,1),(2,2): {cember_uc_nokta(np.array([[0.0, 0], [1, 1], [2, 2]]))}")
k_h, c_c = 1.345, 2.385
for r in (0.5, 4.0, 10.0):
    print(f"r = {r:4.1f}: Huber w = {min(1.0, k_h / r):.4f}, Cauchy w = {1 / (1 + (r / c_c) ** 2):.4f}")


def irls(Xm, yv, agirlik, theta0, yineleme=50, kayit=False):
    """theta = (X^T W X)^-1 X^T W y; ağırlık artıktan hesaplanır, W sabitken ağırlıklı LS çözülür."""
    theta = theta0.copy()
    for j in range(yineleme):
        r = yv - Xm @ theta
        wv = agirlik(r)
        Xw = Xm * wv[:, None]
        yeni = np.linalg.solve(Xm.T @ Xw, Xw.T @ yv)
        if kayit and j < 3:
            print(f"  IRLS adım {j + 1}: ağırlık {wv}, theta = {yeni}")
        if np.abs(yeni - theta).max() < 1e-10:
            theta = yeni
            break
        theta = yeni
    return theta, j + 1


def huber_w(k):
    return lambda r: np.minimum(1.0, k / np.maximum(np.abs(r), 1e-12))


def cauchy_w(c):
    return lambda r: 1.0 / (1.0 + (r / c) ** 2)


theta0 = np.array([a_ls, b_ls])
print("Cauchy (c = 1) IRLS, LS'den başlar:")
th_c, it_c = irls(X1, y, cauchy_w(1.0), theta0, kayit=True)
print(f"  yakınsama: {it_c} adım, a = {th_c[0]:.4f}, b = {th_c[1]:.4f}")
th_h, it_h = irls(X1, y, huber_w(1.0), theta0)
print(f"Huber (k = 1) IRLS: {it_h} adım, a = {th_h[0]:.4f}, b = {th_h[1]:.4f}")

# ---------------------------------------------------------------------------
# 2. Yineleme sayısı: tablo ve deney
# ---------------------------------------------------------------------------
baslik("2. Yineleme sayısı N = ln(1-p)/ln(1-w^s)")
print("SZ Tablo 6.2 (p = 0.99): k=3 p=0.5 S=35; k=6 p=0.6 S=97; k=6 p=0.5 S=293")
for s, w in ((3, 0.5), (6, 0.6), (6, 0.5)):
    print(f"  s={s}, w={w}: N = {yineleme_sayisi(0.99, w, s)}")
print("Gerekli N (p = 0.99):")
print("   eps  " + "".join(f"  s={s:<5d}" for s in (2, 3, 4, 5, 7, 8)))
for eps in (0.1, 0.3, 0.5, 0.7, 0.8):
    print(f"  {eps:4.1f}  " + "".join(f"  {yineleme_sayisi(0.99, 1 - eps, s):<7d}" for s in (2, 3, 4, 5, 7, 8)))

rng = np.random.default_rng(0)
R = 20_000                                     # bağımsız RANSAC koşusu sayısı
n_nokta = 100
print(f"Deney: {R} koşu, her koşuda N örnek; n = {n_nokta} nokta. Başarı = en az bir örnekte bütün noktalar iç değer.")
print("  s   w    N    kuram 1-(1-w^s)^N   yerine koyarak   koymadan (hipergeometrik)  koymadan kuramı")
for s, w in ((2, 0.5), (3, 0.5), (4, 0.5), (8, 0.5), (2, 0.3), (4, 0.7)):
    N = yineleme_sayisi(0.99, w, s)
    kuram = 1 - (1 - w**s) ** N
    n_ic = int(w * n_nokta)
    # yerine koyarak: bir örnekteki iç değer sayısı Binom(s, w)
    ic_b = rng.binomial(s, w, size=(R, N))
    bas_b = (ic_b == s).any(axis=1).mean()
    # yerine koymadan: iç değer sayısı hipergeometrik (n_ic iyi, n - n_ic kötü, s çekiliş)
    ic_h = rng.hypergeometric(n_ic, n_nokta - n_ic, s, size=(R, N))
    bas_h = (ic_h == s).any(axis=1).mean()
    q_h = comb(n_ic, s) / comb(n_nokta, s)
    kuram_h = 1 - (1 - q_h) ** N
    print(f"  {s}  {w:.1f} {N:5d}   {kuram:.4f}              {bas_b:.4f}           {bas_h:.4f}                     {kuram_h:.4f}")

# ---------------------------------------------------------------------------
# 3. Doğru için RANSAC
# ---------------------------------------------------------------------------
baslik("3. Doğru için RANSAC (NumPy)")
rng = np.random.default_rng(1)
a_g, b_g, sig = 0.5, 20.0, 1.0
Xd, etiket = dogru_verisi(rng, 300, 0.6, sigma=sig, a=a_g, b=b_g)
esik = 1.96 * sig
print(f"veri: 300 nokta, aykırı oranı 0.6, sigma = {sig}, eşik t = 1.96 sigma = {esik:.2f}")
N_kuram = yineleme_sayisi(0.99, 0.4, 2)
print(f"gerçek w = 0.4 ile N = {N_kuram}")
model, ic, k, dej, gecmis = ransac(Xd, dogru_iki_nokta, dogru_artik, 2, esik, rng, kayit=True)
print(f"uyarlamalı RANSAC: {k} yineleme, dejenere {dej}; N geçmişi (yineleme, w_hat, N): {gecmis}")
print(f"  en iyi modelin iç değeri {ic.sum()}, gerçek iç değerlerden yakalanan {np.count_nonzero(ic & etiket)} / {etiket.sum()}, "
      f"aykırıdan iç değer sayılan {np.count_nonzero(ic & ~etiket)}")
print(f"  açı hatası: en küçük örnek modeli {aci_farki(model, a_g):.4f} derece")
model_ls = dogru_tls(Xd[ic])
ic2 = np.abs(dogru_artik(model_ls, Xd)) <= esik
print(f"  son LS (iç değerlerle TLS): açı hatası {aci_farki(model_ls, a_g):.4f} derece, iç değer {ic2.sum()}")
model_tum = dogru_tls(Xd)
print(f"  karşılaştırma: bütün noktalarla TLS açı hatası {aci_farki(model_tum, a_g):.2f} derece")
X_ols = np.column_stack([Xd[:, 0], np.ones(len(Xd))])
print(f"  karşılaştırma: bütün noktalarla OLS a = {np.linalg.lstsq(X_ols, Xd[:, 1], rcond=None)[0]}")

# uyarlamalı yinelemenin ortalaması ve başarı (500 koşu)
kos = 500
yin, bas = [], 0
for _ in range(kos):
    Xd_, et_ = dogru_verisi(rng, 300, 0.6, sigma=sig, a=a_g, b=b_g)
    m_, ic_, k_, _, _ = ransac(Xd_, dogru_iki_nokta, dogru_artik, 2, esik, rng)
    yin.append(k_)
    bas += aci_farki(dogru_tls(Xd_[ic_]), a_g) < 1.0
print(f"uyarlamalı, {kos} koşu: yineleme ortalama {np.mean(yin):.1f}, medyan {np.median(yin):.0f}, "
      f"en çok {np.max(yin)}; kuram N = {N_kuram}; son LS sonrası açı hatası < 1 derece oranı {bas / kos:.3f}")

# RANSAC, MSAC, LO-RANSAC karşılaştırması: sabit N ile
print(f"Karşılaştırma ({kos} koşu, eps = 0.6, sigma = 1, sabit N = {N_kuram}, son LS'den ÖNCEKİ model):")
print("  yöntem          açı hatası medyan  p90      iç değer ort.  gerçek iç değer ort.  açı hatası > 10 derece olan koşu")
sonuc = {}
for ad, kw in (("RANSAC", dict(kayip="ransac")), ("MSAC", dict(kayip="msac")),
               ("LO-RANSAC", dict(kayip="ransac", lo=True, ls_uydur=dogru_tls)),
               ("LO-MSAC", dict(kayip="msac", lo=True, ls_uydur=dogru_tls))):
    rng_k = np.random.default_rng(7)             # her yöntem aynı veri ve aynı örneklerle
    hatalar, ic_say, ger_say = [], [], []
    for _ in range(kos):
        Xd_, et_ = dogru_verisi(rng_k, 300, 0.6, sigma=sig, a=a_g, b=b_g)
        m_, ic_, _, _, _ = ransac(Xd_, dogru_iki_nokta, dogru_artik, 2, esik, rng_k, N_sabit=N_kuram, **kw)
        hatalar.append(aci_farki(m_, a_g))
        ic_say.append(ic_.sum())
        ger_say.append(np.count_nonzero(np.abs(Xd_[et_] @ np.array([-a_g, 1]) / np.hypot(1, a_g)
                                                - b_g / np.hypot(1, a_g)) <= esik))
    hatalar = np.array(hatalar)
    sonuc[ad] = hatalar
    print(f"  {ad:<14s}  {np.median(hatalar):8.4f}          {np.percentile(hatalar, 90):7.4f}  {np.mean(ic_say):8.1f}       "
          f"{np.mean(ger_say):8.1f}              {np.count_nonzero(hatalar > 10)}")

# ---------------------------------------------------------------------------
# 4. Eşik ve sigma
# ---------------------------------------------------------------------------
baslik("4. Eşik ve gürültü sigma")
rng = np.random.default_rng(2)
sig = 1.5
n_ic = 100_000
xs = rng.uniform(0, 100, n_ic)
Pn = np.column_stack([xs, a_g * xs + b_g]) + rng.normal(0, sig, (n_ic, 2))
n_g = np.array([-a_g, 1.0]) / np.hypot(1, a_g)
r_d = Pn @ n_g - b_g / np.hypot(1, a_g)
print(f"izotrop 2B gürültü sigma = {sig}: dik uzaklık std ölçülen {r_d.std():.4f} (kuram {sig})")
for m, ad in ((1, "doğruya uzaklık"), (2, "2B nokta hatası")):
    t_m = np.sqrt(stats.chi2.ppf(0.95, m)) * sig
    if m == 1:
        oran = np.mean(np.abs(r_d) <= t_m)
    else:
        e2 = rng.normal(0, sig, (n_ic, 2))
        oran = np.mean(np.linalg.norm(e2, axis=1) <= t_m)
    print(f"  m = {m} ({ad}): t = sqrt({stats.chi2.ppf(0.95, m):.4f}) sigma = {t_m:.4f}; yakalanan iç değer oranı {oran:.4f}")
for kat in (1.0, 2.0, 3.0):
    print(f"  m = 1, t = {kat:.0f} sigma: yakalanan {np.mean(np.abs(r_d) <= kat * sig):.4f} "
          f"(kuram {2 * stats.norm.cdf(kat) - 1:.4f})")
# MAD ile sigma kestirimi
for eps in (0.0, 0.3, 0.5):
    n_dis = int(eps / (1 - eps) * 2000) if eps > 0 else 0
    r_ic = r_d[:2000]
    r_dis = rng.uniform(-50, 50, n_dis)
    r_tum = np.r_[r_ic, r_dis]
    mad = np.median(np.abs(r_tum))
    print(f"  MAD (gerçek modelin artıkları, eps = {eps}): 1.4826 MAD = {1.4826 * mad:.4f}  (gerçek sigma {sig})")

# ---------------------------------------------------------------------------
# 5. Çember için RANSAC
# ---------------------------------------------------------------------------
baslik("5. Çember için RANSAC")
rng = np.random.default_rng(3)
merkez_g, R_g, sig_c = np.array([60.0, 50.0]), 30.0, 1.0
aci = rng.uniform(0, 1.5 * np.pi, 120)                  # 270 derecelik yay
C_ic = merkez_g + R_g * np.column_stack([np.cos(aci), np.sin(aci)]) + rng.normal(0, sig_c, (120, 2))
xl = rng.uniform(0, 100, 50)                             # yapılı aykırı: bir doğru parçası
C_dog = np.column_stack([xl, 0.2 * xl + 5]) + rng.normal(0, 0.3, (50, 2))
C_dis = rng.uniform(0, 100, (80, 2))
Xc = np.vstack([C_ic, C_dog, C_dis])
et_c = np.r_[np.ones(120, bool), np.zeros(130, bool)]
esik_c = 1.96 * sig_c
print(f"veri: 120 iç değer (270 derece yay), 50 nokta bir doğruda, 80 düzgün aykırı; w = {120 / 250:.2f}; eşik {esik_c:.2f}")
print(f"gerçek w ile N (s = 3) = {yineleme_sayisi(0.99, 0.48, 3)}")
model_c, ic_c, k_c, dej_c, gecmis_c = ransac(Xc, cember_uc_nokta, cember_artik, 3, esik_c, rng, kayit=True)
print(f"uyarlamalı RANSAC: {k_c} yineleme, dejenere örnek {dej_c}; N geçmişi {gecmis_c}")
print(f"  örnek modeli: merkez {model_c[0]}, R = {model_c[1]:.4f}")
model_k = cember_kasa(Xc[ic_c])
print(f"  Kasa (iç değerlerle): merkez {model_k[0]}, R = {model_k[1]:.4f}; gerçek merkez {merkez_g}, R = {R_g}")
print(f"  iç değer {ic_c.sum()}, gerçekten yakalanan {np.count_nonzero(ic_c & et_c)}, aykırıdan {np.count_nonzero(ic_c & ~et_c)}")
print(f"  bütün noktalarla Kasa: merkez {cember_kasa(Xc)[0]}, R = {cember_kasa(Xc)[1]:.2f}")
# Dejenere örnek oranı: yalnız doğru parçasından üç nokta seçilirse
dej_say = 0
for _ in range(2000):
    if cember_uc_nokta(C_dog[rng.choice(50, 3, replace=False)], R_en_cok=1e3) is None:
        dej_say += 1
print(f"doğru parçasından 2000 üçlü: R > 1000 ya da det ~ 0 olan (dejenere) {dej_say}")
radyal = cember_artik((merkez_g, R_g), C_ic)
print(f"radyal artık std {radyal.std():.4f} (sigma = {sig_c}); |r| <= 1.96 sigma oranı {np.mean(np.abs(radyal) <= esik_c):.4f}")

# ---------------------------------------------------------------------------
# 6. Başarı olasılığı grafiği
# ---------------------------------------------------------------------------
baslik("6. Aykırı değer oranına göre başarı olasılığı")
rng = np.random.default_rng(4)
N_sabit = 50
eps_kuram = np.linspace(0, 0.95, 200)
eps_deney = np.arange(0.1, 0.95, 0.1)
fig, eks = plt.subplots(1, 2, figsize=(11, 4.2))
renk = {2: "C0", 3: "C1", 4: "C2", 8: "C3"}
print(f"N = {N_sabit} örnek, n = 200 nokta (koymadan), 4000 koşu")
for s in (2, 3, 4, 8):
    eks[0].plot(eps_kuram, 1 - (1 - (1 - eps_kuram) ** s) ** N_sabit, color=renk[s], label=f"s = {s} (kuram)")
    den = []
    for e in eps_deney:
        n_ic = int(round(200 * (1 - e)))
        h = rng.hypergeometric(n_ic, 200 - n_ic, s, size=(4000, N_sabit))
        den.append((h == s).any(axis=1).mean())
    eks[0].plot(eps_deney, den, "o", color=renk[s], ms=4)
    print(f"  s = {s}: " + ", ".join(f"eps {e:.1f}: {d:.3f} (kuram {1 - (1 - (1 - e) ** s) ** N_sabit:.3f})"
                                     for e, d in zip(eps_deney[::2], den[::2])))
    eks[1].semilogy(eps_kuram[:-10], [yineleme_sayisi(0.99, 1 - e, s) for e in eps_kuram[:-10]],
                    color=renk[s], label=f"s = {s}")
eks[0].set_xlabel("aykırı değer oranı ε = 1 − w")
eks[0].set_ylabel("başarı olasılığı")
eks[0].set_title(f"N = {N_sabit} örnekte en az bir temiz örnek")
eks[0].legend(fontsize=8)
eks[0].grid(alpha=0.3)
eks[1].set_xlabel("aykırı değer oranı ε")
eks[1].set_ylabel("gerekli N (p = 0,99)")
eks[1].set_title("N = ln(1−p) / ln(1−w^s)")
eks[1].legend(fontsize=8)
eks[1].grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(CIKTI / "0011_basari_olasiligi.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------------------
# 7. PROSAC
# ---------------------------------------------------------------------------
baslik("7. PROSAC: kaliteye göre sıralı örnekleme")


def prosac_ornekleri(N, s, T_N, rng):
    """Chum-Matas 2005 büyüme çizelgesi: sıralı listenin ilk n öğesinden örnek üretir (üreteç)."""
    n = s
    T_n = T_N
    for i in range(s):
        T_n *= (n - i) / (N - i)                  # T_s = T_N C(s,s)/C(N,s)
    T_n_ust = 1                                   # T'_n: tam sayı çizelge
    t = 0
    while True:
        t += 1
        if t == T_n_ust and n < N:
            T_yeni = T_n * (n + 1) / (n + 1 - s)  # T_{n+1} = T_n (n+1)/(n+1-s)
            T_n_ust += int(np.ceil(T_yeni - T_n))
            T_n = T_yeni
            n += 1
        if T_n_ust < t:
            yield rng.choice(n, s, replace=False)
        else:                                     # n'inci öğe zorunlu, kalan s-1 öğe ilk n-1'den
            yield np.r_[rng.choice(n - 1, s - 1, replace=False), n - 1]


rng = np.random.default_rng(5)
N_es, w_es, s_p = 500, 0.2, 4
print(f"{N_es} eşleşme, iç değer oranı {w_es}, s = {s_p} (homografi). Kalite: iç değerde N(1, 0.5), aykırıda N(0, 0.5)")
print(f"tekdüze örneklemede ilk temiz örneğe beklenen yineleme 1/w^s = {1 / w_es**s_p:.0f}")
ilk_u, ilk_p = [], []
for kos_i in range(300):
    ic_m = np.zeros(N_es, bool)
    ic_m[: int(w_es * N_es)] = True
    kalite = np.where(ic_m, rng.normal(1, 0.5, N_es), rng.normal(0, 0.5, N_es))
    sira = np.argsort(-kalite)
    ic_sira = ic_m[sira]                          # kaliteye göre sıralı listede iç değer mi
    if kos_i == 0:
        print(f"  ilk koşu: sıralı listenin ilk 20 / 50 / 100 öğesinde iç değer oranı "
              f"{ic_sira[:20].mean():.2f} / {ic_sira[:50].mean():.2f} / {ic_sira[:100].mean():.2f}")
    for j in range(1, 100_000):
        if ic_m[rng.choice(N_es, s_p, replace=False)].all():
            ilk_u.append(j)
            break
    for j, idx in enumerate(prosac_ornekleri(N_es, s_p, 200_000, rng), start=1):
        if ic_sira[idx].all():
            ilk_p.append(j)
            break
print(f"  ilk temiz örneğe kadar yineleme (300 koşu): tekdüze medyan {np.median(ilk_u):.0f}, ortalama {np.mean(ilk_u):.1f}; "
      f"PROSAC medyan {np.median(ilk_p):.0f}, ortalama {np.mean(ilk_p):.1f}")
# kalite bilgisi işe yaramazsa: rastgele sıra
ilk_r = []
for kos_i in range(300):
    ic_r = rng.permutation(np.r_[np.ones(int(w_es * N_es), bool), np.zeros(N_es - int(w_es * N_es), bool)])
    for j, idx in enumerate(prosac_ornekleri(N_es, s_p, 200_000, rng), start=1):
        if ic_r[idx].all():
            ilk_r.append(j)
            break
print(f"  kalite rastgele (bilgisiz sıra): PROSAC medyan {np.median(ilk_r):.0f}, ortalama {np.mean(ilk_r):.1f}")
# çizelgenin ilk adımları (küçük örnek)
T = [1.0]
for n in range(2, 6):
    T.append(T[-1] * (n + 1) / (n + 1 - 2))
print(f"  çizelge oranı s = 2: T3/T2 = {3 / 1:.3f}, T4/T3 = {4 / 2:.3f}, T5/T4 = {5 / 3:.3f}")

# ---------------------------------------------------------------------------
# 8. M-tahminciler
# ---------------------------------------------------------------------------
baslik("8. M-tahminciler: Huber ve Cauchy IRLS")
rng = np.random.default_rng(6)
sig_m = 0.5
k_h, c_c = 1.345 * sig_m, 2.385 * sig_m


def m_verisi(rng, senaryo):
    n = 100
    x = rng.uniform(0, 10, n)
    yv = 2.0 * x + 1.0 + rng.normal(0, sig_m, n)
    if senaryo == "A":                            # %20 dağınık, y yönünde kaba hata
        j = rng.choice(n, 20, replace=False)
        yv[j] = rng.uniform(-20, 40, 20)
    elif senaryo == "B":                          # %20 kaldıraç: x uzakta, y yanlış
        j = rng.choice(n, 20, replace=False)
        x[j] = rng.uniform(18, 20, 20)
        yv[j] = rng.normal(0, 1, 20)
    elif senaryo == "C":                          # %45 ikinci bir doğru
        j = rng.choice(n, 45, replace=False)
        yv[j] = -1.0 * x[j] + 25 + rng.normal(0, sig_m, 45)
    return x, yv


def dogru_dikey_iki(P):
    if abs(P[1, 0] - P[0, 0]) < 1e-9:
        return None
    a = (P[1, 1] - P[0, 1]) / (P[1, 0] - P[0, 0])
    return np.array([a, P[0, 1] - a * P[0, 0]])


def dikey_artik(theta, P):
    return P[:, 1] - (theta[0] * P[:, 0] + theta[1])


# IRLS ile scipy least_squares denetimi
x_m, y_m = m_verisi(rng, "A")
Xm = np.column_stack([x_m, np.ones_like(x_m)])
th0 = np.linalg.lstsq(Xm, y_m, rcond=None)[0]
for ad, wf, kayip_ad, olcek in (("Huber", huber_w(k_h), "huber", k_h), ("Cauchy", cauchy_w(c_c), "cauchy", c_c)):
    th_i, adim = irls(Xm, y_m, wf, th0, yineleme=200)
    sp = optimize.least_squares(lambda th: y_m - Xm @ th, th0, loss=kayip_ad, f_scale=olcek,
                                xtol=1e-14, ftol=1e-14, gtol=1e-14).x
    print(f"{ad}: IRLS ({adim} adım) {th_i}, scipy least_squares(loss='{kayip_ad}') {sp}, "
          f"en büyük fark {np.abs(th_i - sp).max():.2e}")

print("Eğim / kesişim (gerçek 2, 1); 200 koşunun medyan |eğim hatası|:")
print("  senaryo                 LS       Huber    Cauchy(LS'den)  Cauchy(RANSAC'tan)  RANSAC+LS")
for sen, ad in (("A", "A: %20 dağınık"), ("B", "B: %20 kaldıraç"), ("C", "C: %45 ikinci doğru")):
    hata = {k: [] for k in ("LS", "Huber", "CauchyLS", "CauchyR", "RANSAC")}
    for _ in range(200):
        x_m, y_m = m_verisi(rng, sen)
        Xm = np.column_stack([x_m, np.ones_like(x_m)])
        Pm = np.column_stack([x_m, y_m])
        th_ls = np.linalg.lstsq(Xm, y_m, rcond=None)[0]
        th_h, _ = irls(Xm, y_m, huber_w(k_h), th_ls)
        th_cl, _ = irls(Xm, y_m, cauchy_w(c_c), th_ls)
        m_r, ic_r, _, _, _ = ransac(Pm, dogru_dikey_iki, dikey_artik, 2, 1.96 * sig_m, rng)
        th_r = np.linalg.lstsq(Xm[ic_r], y_m[ic_r], rcond=None)[0]
        th_cr, _ = irls(Xm, y_m, cauchy_w(c_c), th_r)
        for kk, th in (("LS", th_ls), ("Huber", th_h), ("CauchyLS", th_cl), ("CauchyR", th_cr), ("RANSAC", th_r)):
            hata[kk].append(abs(th[0] - 2.0))
    print(f"  {ad:<22s}" + "".join(f"  {np.median(v):7.4f}" for v in hata.values()))

# kayıp, etki ve ağırlık fonksiyonları grafiği
r = np.linspace(-6, 6, 601)
t_m = 2.0
fonk = {
    "LS": (r**2 / 2, r, np.ones_like(r)),
    "Huber k=1,345": (np.where(np.abs(r) <= 1.345, r**2 / 2, 1.345 * np.abs(r) - 1.345**2 / 2),
                      np.clip(r, -1.345, 1.345), np.minimum(1, 1.345 / np.maximum(np.abs(r), 1e-12))),
    "Cauchy c=2,385": (2.385**2 / 2 * np.log1p((r / 2.385) ** 2), r / (1 + (r / 2.385) ** 2), 1 / (1 + (r / 2.385) ** 2)),
    "MSAC t=2": (np.minimum(r**2, t_m**2) / 2, np.where(np.abs(r) <= t_m, r, 0), (np.abs(r) <= t_m).astype(float)),
}
fig, eks = plt.subplots(1, 3, figsize=(12, 3.6))
for (ad, (rho, psi, wv)), c in zip(fonk.items(), ("C7", "C0", "C1", "C3")):
    eks[0].plot(r, rho, color=c, label=ad)
    eks[1].plot(r, psi, color=c, label=ad)
    eks[2].plot(r, wv, color=c, label=ad)
eks[0].set_ylim(0, 8)
for e, b in zip(eks, ("kayıp ρ(r)", "etki ψ(r) = ρ'(r)", "ağırlık w(r) = ψ(r)/r")):
    e.set_title(b)
    e.set_xlabel("artık r (σ birimi)")
    e.grid(alpha=0.3)
eks[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0011_m_tahminci.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------------------
# 9. Homografide OpenCV yöntemleri
# ---------------------------------------------------------------------------
baslik("9. OpenCV: RANSAC, USAC_DEFAULT, USAC_PROSAC, USAC_MAGSAC")
yontemler = {"RANSAC": cv2.RANSAC, "USAC_DEFAULT": cv2.USAC_DEFAULT,
             "USAC_PROSAC": cv2.USAC_PROSAC, "USAC_MAGSAC": cv2.USAC_MAGSAC}


def kose_hatasi(H, H_g, w=640, h=480):
    k = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64).reshape(-1, 1, 2)
    return np.linalg.norm(cv2.perspectiveTransform(k, H) - cv2.perspectiveTransform(k, H_g), axis=2).max()


rng = np.random.default_rng(8)
H_g = np.array([[0.9, 0.05, 30.0], [-0.04, 0.95, 20.0], [1e-4, -5e-5, 1.0]])
n_h, eps_h, sig_h = 400, 0.5, 1.0
src = rng.uniform([0, 0], [640, 480], (n_h, 2))
dst = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H_g).reshape(-1, 2)
n_ic_h = int(n_h * (1 - eps_h))
dst[:n_ic_h] += rng.normal(0, sig_h, (n_ic_h, 2))
dst[n_ic_h:] = rng.uniform([0, 0], [640, 480], (n_h - n_ic_h, 2))
kalite = np.r_[rng.normal(1, 0.5, n_ic_h), rng.normal(0, 0.5, n_h - n_ic_h)]
sira = np.argsort(-kalite)                       # PROSAC için kaliteye göre sıralı
src_s, dst_s = src[sira].astype(np.float32), dst[sira].astype(np.float32)
print(f"sentetik: {n_h} eşleşme, aykırı oranı {eps_h}, sigma {sig_h} px; ölçüt: 640x480 köşelerinde en büyük hata (px)")
esikler = [0.5, 1, 2, 3, 5, 8, 12, 20]
print("  eşik(px) " + "".join(f"{e:>8}" for e in esikler))
tarama = {}
for ad, bay in yontemler.items():
    satir_h, satir_i = [], []
    for e in esikler:
        cv2.setRNGSeed(0)
        H, mask = cv2.findHomography(src_s, dst_s, bay, e, maxIters=10000, confidence=0.999)
        satir_h.append(kose_hatasi(H, H_g) if H is not None else np.nan)
        satir_i.append(int(mask.sum()) if mask is not None else 0)
    tarama[ad] = (satir_h, satir_i)
    print(f"  {ad:<13s}" + "".join(f"{v:8.2f}" for v in satir_h) + "   köşe hatası")
    print(f"  {'':<13s}" + "".join(f"{v:8d}" for v in satir_i) + "   iç değer")
print(f"  gerçek iç değer sayısı {n_ic_h}; 1.96 sigma ve 2.45 sigma eşikleri {1.96 * sig_h:.2f}, {2.45 * sig_h:.2f} px")

# box / box_in_scene
yol1, yol2 = VERI / "box.png", VERI / "box_in_scene.png"
for yol in (yol1, yol2):
    if not yol.exists():
        print(f"{yol.name} yok; indir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{yol.name}")
        raise SystemExit
g1 = cv2.imread(str(yol1), cv2.IMREAD_GRAYSCALE)
g2 = cv2.imread(str(yol2), cv2.IMREAD_GRAYSCALE)
sift = cv2.SIFT_create()
k1, d1 = sift.detectAndCompute(g1, None)
k2, d2 = sift.detectAndCompute(g2, None)
eslesme = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
iyi = [(m.queryIdx, m.trainIdx, m.distance / n.distance) for m, n in eslesme if m.distance < 0.8 * n.distance]
iyi.sort(key=lambda t: t[2])                     # oran küçük = kalite yüksek (PROSAC sırası)
p1 = np.float32([k1[i].pt for i, _, _ in iyi])
p2 = np.float32([k2[j].pt for _, j, _ in iyi])
print(f"box.png {g1.shape[::-1]}, box_in_scene.png {g2.shape[::-1]}; SIFT {len(k1)} / {len(k2)} nokta; "
      f"oran testi 0.8 sonrası {len(iyi)} eşleşme")
print("  yöntem          eşik  iç değer  süre medyan (ms)")
H_ref = {}
for ad, bay in yontemler.items():
    for e in (3.0,):
        sureler = []
        for tekrar in range(23):
            cv2.setRNGSeed(0)
            t0 = time.perf_counter()
            H, mask = cv2.findHomography(p1, p2, bay, e)
            sureler.append((time.perf_counter() - t0) * 1000)
        H_ref[ad] = H
        print(f"  {ad:<14s}  {e:4.1f}  {int(mask.sum()):6d}    {np.median(sureler[3:]):8.3f}")
h1, w1 = g1.shape
kose = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2)
print("  eşik taraması (iç değer sayısı ve kutu köşelerinin RANSAC eşik 3 modeline göre en büyük kayması, px):")
print("  eşik(px)      " + "".join(f"{e:>8}" for e in esikler))
kutu_tarama = {}
for ad in ("RANSAC", "USAC_MAGSAC"):
    ics, kay = [], []
    for e in esikler:
        cv2.setRNGSeed(0)
        H, mask = cv2.findHomography(p1, p2, yontemler[ad], e)
        ics.append(int(mask.sum()))
        kay.append(np.linalg.norm(cv2.perspectiveTransform(kose, H) - cv2.perspectiveTransform(kose, H_ref["RANSAC"]),
                                  axis=2).max())
    kutu_tarama[ad] = (ics, kay)
    print(f"  {ad:<13s}" + "".join(f"{v:8d}" for v in ics) + "   iç değer")
    print(f"  {'':<13s}" + "".join(f"{v:8.2f}" for v in kay) + "   köşe kayması")

# Şekil: doğru, çember, kutu eşleşmeleri ve eşik taraması
fig, eks = plt.subplots(2, 2, figsize=(11, 8.6))
e = eks[0, 0]
e.plot(Xd[~ic, 0], Xd[~ic, 1], ".", color="0.6", ms=4, label="aykırı (RANSAC'a göre)")
e.plot(Xd[ic, 0], Xd[ic, 1], ".", color="C2", ms=4, label="iç değer")
xx = np.array([0, 100])
nl, cl = model_tum
e.plot(xx, (cl - nl[0] * xx) / nl[1], "C3--", label="bütün noktalarla TLS")
nl, cl = model_ls
e.plot(xx, (cl - nl[0] * xx) / nl[1], "C0-", label="RANSAC + son LS")
e.set_title("Doğru: %60 aykırı, σ = 1")
e.legend(fontsize=8)
e.set_aspect("equal")
e = eks[0, 1]
e.plot(Xc[~ic_c, 0], Xc[~ic_c, 1], ".", color="0.6", ms=4, label="aykırı")
e.plot(Xc[ic_c, 0], Xc[ic_c, 1], ".", color="C2", ms=4, label="iç değer")
tt = np.linspace(0, 2 * np.pi, 300)
mk, Rk = cember_kasa(Xc)
e.plot(mk[0] + Rk * np.cos(tt), mk[1] + Rk * np.sin(tt), "C3--", label="bütün noktalarla Kasa")
mk, Rk = model_k
e.plot(mk[0] + Rk * np.cos(tt), mk[1] + Rk * np.sin(tt), "C0-", label="RANSAC + Kasa")
e.set_title("Çember: yay + doğru parçası + düzgün aykırı")
e.legend(fontsize=8, loc="upper right")
e.set_aspect("equal")
e = eks[1, 0]
H, mask = cv2.findHomography(p1, p2, cv2.USAC_MAGSAC, 3.0)
sol =cv2.cvtColor(np.pad(g1, ((0, max(0, g2.shape[0] - h1)), (0, 0))), cv2.COLOR_GRAY2RGB)
tuval = np.hstack([sol, cv2.cvtColor(g2, cv2.COLOR_GRAY2RGB)])
e.imshow(tuval)
m_ = mask.ravel().astype(bool)
for (a1, a2), ok in zip(zip(p1, p2), m_):
    e.plot([a1[0], a2[0] + w1], [a1[1], a2[1]], "-", color="C2" if ok else "C3", lw=0.6, alpha=0.8 if ok else 0.5)
kose_s = cv2.perspectiveTransform(kose, H).reshape(-1, 2)
kose_s = np.vstack([kose_s, kose_s[:1]])
e.plot(kose_s[:, 0] + w1, kose_s[:, 1], "C0-", lw=2)
e.set_title(f"box → box_in_scene: USAC_MAGSAC iç değer {m_.sum()} / {len(m_)}")
e.axis("off")
e = eks[1, 1]
for ad, c in zip(yontemler, ("C3", "C1", "C4", "C0")):
    e.semilogy(esikler, np.maximum(tarama[ad][0], 1e-2), "o-", color=c, label=ad)
e.set_xlabel("eşik (px)")
e.set_ylabel("köşe hatası (px)")
e.set_title("Sentetik homografi: %50 aykırı, σ = 1 px")
e.legend(fontsize=8)
e.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(CIKTI / "0011_dogru_cember_homografi.png", dpi=110)
plt.close(fig)
print("\nPNG: 0011_basari_olasiligi.png, 0011_m_tahminci.png, 0011_dogru_cember_homografi.png")
