"""Ders 0018 — Atama problemi ve Macar algoritması.

Bölümler:
  1. Kaba kuvvet: n! büyümesi ve süre
  2. Açgözlü eşlemenin karşı örneği (4x4)
  3. Elle örnek: Macar algoritması (kapsama çizgileriyle), adım adım
  4. Doğrusal programlama: LP tam sayılı mı; dual değişkenler ve tamamlayıcı gevşeklik
  5. O(n^3) potansiyel sürümü; rastgele matrislerde scipy, kaba kuvvet ve klasik sürümle karşılaştırma
  6. Dikdörtgen matris (dolgu) ve yasaklama (gating): büyük sabit M
  7. Kullanım yeri: SORT (1 - IoU maliyeti) ve DETR eşleme maliyeti (permütasyon değişmezliği)
  8. Ölçek: işlem sayısı ve süre, n^3 ile karşılaştırma; açgözlü / en iyi oranı
Çalıştırma (CPU yeter; GPU kullanılmaz):
  asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0018_macar_atama.py > asama-5/kod/cikti/0018_cikti.txt
Tohum sabit. Dış veri yok.
"""
import itertools
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                          # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment, linprog

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOL = 1e-9
sys.stdout.reconfigure(encoding="utf-8")       # Windows konsolunda Türkçe karakter

# 4x4 elle örnek: açgözlü çözüm en iyi değil, tek matris güncellemesi gerekir, en iyi çözüm iki tane (eşitlik)
ORNEK = np.array([[8, 3, 3, 6],
                  [6, 7, 8, 3],
                  [9, 1, 1, 9],
                  [9, 3, 2, 3]])


# ---------------------------------------------------------------- yardımcılar
def toplam(C, es):
    """Atama es (satır -> sütun) için toplam maliyet."""
    return float(sum(C[i, j] for i, j in enumerate(es) if j >= 0))


def kaba_kuvvet(C):
    """Bütün n! permütasyonu dener; (en iyi maliyet, en iyi permütasyon sayısı)."""
    n = len(C)
    en_iyi, say = math.inf, 0
    for p in itertools.permutations(range(n)):
        t = 0.0
        for i in range(n):
            t += C[i, p[i]]
        if t < en_iyi - TOL:
            en_iyi, say = t, 1
        elif abs(t - en_iyi) <= TOL:
            say += 1
    return en_iyi, say


def acgozlu(C):
    """Her adımda kalan en küçük girdiyi seç, satırı ve sütunu sil."""
    A = np.array(C, float)
    n = len(A)
    es = -np.ones(n, int)
    for _ in range(n):
        i, j = np.unravel_index(np.argmin(A), A.shape)
        es[i] = j
        A[i, :] = np.inf
        A[:, j] = np.inf
    return es


# ---------------------------------------------------------------- klasik Macar (Kuhn-Munkres)
def maks_eslesme(Z):
    """Sıfır çizgesinde (Z[i, j] doğruysa kenar) en büyük eşleme; Kuhn'un artan yolları.
    Dönüş: es_satir (satır -> sütun, -1 yok), es_sutun (sütun -> satır)."""
    n = len(Z)
    es_satir = -np.ones(n, int)
    es_sutun = -np.ones(n, int)

    def dene(i, gorulen):
        for j in range(n):
            if Z[i, j] and not gorulen[j]:
                gorulen[j] = True
                if es_sutun[j] < 0 or dene(es_sutun[j], gorulen):
                    es_sutun[j] = i
                    es_satir[i] = j
                    return True
        return False

    for i in range(n):
        dene(i, np.zeros(n, bool))
    return es_satir, es_sutun


def konig_kapsama(Z, es_satir, es_sutun):
    """Koenig yapısı: eşlenmemiş satırlardan, sıfır kenarıyla sütuna, eşleme kenarıyla satıra
    geçerek ulaşılan düğümler. Kapsama = ulaşılmayan satırlar + ulaşılan sütunlar."""
    n = len(Z)
    satir_g = es_satir < 0
    sutun_g = np.zeros(n, bool)
    kuyruk = list(np.flatnonzero(satir_g))
    while kuyruk:
        i = kuyruk.pop()
        for j in np.flatnonzero(Z[i]):
            if not sutun_g[j]:
                sutun_g[j] = True
                k = es_sutun[j]
                if k >= 0 and not satir_g[k]:
                    satir_g[k] = True
                    kuyruk.append(k)
    return ~satir_g, sutun_g                    # kapsanan satırlar, kapsanan sütunlar


def macar_klasik(C, ayrinti=False):
    """Kare maliyet matrisi için Macar algoritması, satır-sütun indirgeme ve kapsama çizgileriyle.
    Dönüş: es (satır -> sütun), u, v (dual potansiyeller), güncelleme sayısı."""
    C = np.array(C, float)
    n = len(C)
    A = C.copy()
    u = A.min(axis=1)
    A -= u[:, None]
    if ayrinti:
        print("satır indirgeme sonrası (satır en küçükleri:", u.astype(int).tolist(), ")")
        print(A.astype(int))
    v = A.min(axis=0)
    A -= v[None, :]
    if ayrinti:
        print("sütun indirgeme sonrası (sütun en küçükleri:", v.astype(int).tolist(), ")")
        print(A.astype(int))
    guncelleme = 0
    while True:
        Z = np.abs(A) < TOL
        es_s, es_c = maks_eslesme(Z)
        boyut = int((es_s >= 0).sum())
        sat_k, sut_k = konig_kapsama(Z, es_s, es_c)
        cizgi = int(sat_k.sum() + sut_k.sum())
        assert cizgi == boyut, "Koenig: en az çizgi = en büyük eşleme"
        if ayrinti:
            print(f"sıfır sayısı {int(Z.sum())}, en büyük eşleme {boyut}, en az çizgi {cizgi}"
                  f" (satır {np.flatnonzero(sat_k).tolist()}, sütun {np.flatnonzero(sut_k).tolist()})")
        if boyut == n:
            break
        d = A[np.ix_(~sat_k, ~sut_k)].min()
        A[~sat_k, :] -= d
        A[:, sut_k] += d
        u[~sat_k] += d
        v[sut_k] -= d
        guncelleme += 1
        if ayrinti:
            print(f"güncelleme {guncelleme}: kapsanmayanların en küçüğü d = {d:g}; "
                  f"dual hedef {u.sum() + v.sum():g}")
            print(A.astype(int))
    return es_s, u, v, guncelleme


# ---------------------------------------------------------------- O(n^3) potansiyel sürümü
def macar_n3(C):
    """n <= m için dikdörtgen atama (en kısa artan yol, potansiyellerle). n > m ise devrik alınır.
    Dönüş: es (satır -> sütun), u, v, işlem sayısı (sütun taramaları)."""
    C = np.asarray(C, float)
    devrik = C.shape[0] > C.shape[1]
    if devrik:
        C = C.T
    n, m = C.shape
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, int)                    # p[j]: j. sütuna eşli satır (1 tabanlı), 0 = yok
    yol = np.zeros(m + 1, int)
    islem = 0
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        kul = np.zeros(m + 1, bool)
        while True:
            kul[j0] = True
            i0 = p[j0]
            cur = C[i0 - 1, :] - u[i0] - v[1:]  # indirgenmiş maliyetler
            serbest = ~kul[1:]
            iyi = serbest & (cur < minv[1:])
            minv[1:][iyi] = cur[iyi]
            yol[1:][iyi] = j0
            aday = np.where(serbest, minv[1:], np.inf)
            j1 = int(np.argmin(aday)) + 1
            d = aday[j1 - 1]
            u[p[kul]] += d
            v[kul] -= d
            minv[~kul] -= d
            islem += m
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = yol[j0]
            p[j0] = p[j1]
            j0 = j1
    es = -np.ones(n, int)
    for j in range(1, m + 1):
        if p[j]:
            es[p[j] - 1] = j - 1
    if devrik:
        ters = -np.ones(m, int)
        for i, j in enumerate(es):
            ters[j] = i
        return ters, v[1:], u[1:], islem
    return es, u[1:], v[1:], islem


def kare_dolgu(C, deger=0.0):
    """n x m (n < m) matrisi, değeri sabit sahte satırlarla m x m yapar."""
    n, m = C.shape
    return np.vstack([C, np.full((m - n, m), deger)])


def yasakla(C, esik, M):
    """Maliyeti eşikten büyük girdileri büyük sabit M ile değiştirir."""
    B = np.array(C, float)
    B[B > esik] = M
    return B


def iou(a, b):
    """Kutular (x1, y1, x2, y2)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    k = ix * iy
    return k / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k)


t_bas = time.time()
rng = np.random.default_rng(0)

# ================================================================ 1. kaba kuvvet
print("=== 1. Kaba kuvvet ===")
for n in (4, 8, 10, 12, 20):
    print(f"n = {n:2d}: n! = {math.factorial(n):,}".replace(",", "."))
for n in (7, 8, 9):
    C = rng.integers(1, 100, (n, n))
    t0 = time.perf_counter()
    kk, _ = kaba_kuvvet(C)
    t1 = time.perf_counter()
    r, c = linear_sum_assignment(C)
    t2 = time.perf_counter()
    print(f"n = {n}: kaba kuvvet {t1 - t0:8.3f} sn, maliyet {kk:.0f}; scipy {1000 * (t2 - t1):.3f} ms, "
          f"maliyet {C[r, c].sum():.0f}")

# ================================================================ 2. açgözlü karşı örnek
print("\n=== 2. Açgözlü eşleme karşı örneği ===")
print("maliyet matrisi:")
print(ORNEK)
kk, say = kaba_kuvvet(ORNEK)
r, c = linear_sum_assignment(ORNEK)
es_a = acgozlu(ORNEK)
print(f"24 permütasyon; en küçük maliyet {kk:.0f}, bu maliyetli permütasyon sayısı {say}")
print("en iyi atama (satır -> sütun):", c.tolist(), "maliyet", int(ORNEK[r, c].sum()))
print("açgözlü atama (satır -> sütun):", es_a.tolist(), "maliyet", int(toplam(ORNEK, es_a)))
perm_t = sorted(sum(ORNEK[i, p[i]] for i in range(4)) for p in itertools.permutations(range(4)))
print("24 permütasyonun maliyetleri (sıralı):", [int(x) for x in perm_t])

# ================================================================ 3. elle örnek
print("\n=== 3. Macar algoritması, 4x4 ===")
es, u, v, g = macar_klasik(ORNEK, ayrinti=True)
print("son sıfır çizgesinde mükemmel eşleme (satır -> sütun):", es.tolist())
print("maliyet", int(toplam(ORNEK, es)), "| u =", u.astype(int).tolist(), "v =", v.astype(int).tolist(),
      "| toplam u + v =", int(u.sum() + v.sum()), "| güncelleme sayısı", g)
IND = ORNEK - u[:, None] - v[None, :]
print("indirgenmiş maliyet c_ij - u_i - v_j (son):")
print(IND.astype(int))
print("en küçüğü", IND.min(), "(>= 0: dual uygun); eşlenen girdilerin toplamı", int(sum(IND[i, es[i]] for i in range(4))))

# ================================================================ 4. LP ve dual
print("\n=== 4. Doğrusal programlama biçimi ===")


def lp_atama(C):
    n = len(C)
    A = np.zeros((2 * n, n * n))
    for i in range(n):
        A[i, i * n:(i + 1) * n] = 1            # satır i: toplam 1
    for j in range(n):
        A[n + j, j::n] = 1                     # sütun j: toplam 1
    return linprog(np.asarray(C, float).ravel(), A_eq=A, b_eq=np.ones(2 * n), bounds=(0, None), method="highs-ds")


sonuc = lp_atama(ORNEK)
X = sonuc.x.reshape(4, 4)
print("LP en iyi değeri", round(sonuc.fun, 6), "| x (0/1 mi?):")
print(np.round(X, 6) + 0.0)
tam_say = 0
for _ in range(200):
    n = int(rng.integers(3, 9))
    C = rng.integers(1, 50, (n, n))
    x = lp_atama(C).x
    tam_say += bool(np.all(np.minimum(np.abs(x), np.abs(x - 1)) < 1e-7))
print(f"200 rastgele matriste (n=3..8) LP köşe çözümü tam sayılı: {tam_say}/200")
# dual LP: max sum u + sum v, u_i + v_j <= c_ij, u v serbest
n = 4
A_ub = np.zeros((n * n, 2 * n))
for i in range(n):
    for j in range(n):
        A_ub[i * n + j, i] = 1
        A_ub[i * n + j, n + j] = 1
dual = linprog(-np.ones(2 * n), A_ub=A_ub, b_ub=ORNEK.ravel().astype(float), bounds=(None, None), method="highs")
print("dual LP en iyi değeri", round(-dual.fun, 6), "(birincil LP:", round(sonuc.fun, 6), ")")
# tamamlayıcı gevşeklik, rastgele matrislerde potansiyel sürümünden
en_kotu_t, en_kotu_dual, en_kotu_uygun = 0.0, 0.0, 0.0
for _ in range(300):
    n = int(rng.integers(2, 15))
    C = rng.random((n, n)) * 10
    es, u, v, _ = macar_n3(C)
    ind = C - u[:, None] - v[None, :]
    en_kotu_uygun = max(en_kotu_uygun, float(-ind.min()))                 # uygunluk ihlali (ideal 0)
    en_kotu_t = max(en_kotu_t, max(abs(ind[i, es[i]]) for i in range(n)))  # eşlenen girdilerde sıfır
    en_kotu_dual = max(en_kotu_dual, abs(u.sum() + v.sum() - toplam(C, es)))
print(f"300 rastgele matriste: en büyük dual ihlali {en_kotu_uygun:.1e}, eşlenen girdide |c - u - v| en çok "
      f"{en_kotu_t:.1e}, |sum u + sum v - maliyet| en çok {en_kotu_dual:.1e}")

# ================================================================ 5. karşılaştırma
print("\n=== 5. Rastgele matrislerde karşılaştırma ===")
sayac = {"scipy_n3": 0, "scipy_klasik": 0}
fark_n3 = fark_kl = 0.0
n_ort_guncelleme = []
toplam_test = 0
for tur in range(600):
    n = int(rng.integers(2, 25))
    if tur % 2:
        C = rng.integers(0, 100, (n, n)).astype(float)
    else:
        C = rng.random((n, n)) * 100
    r, c = linear_sum_assignment(C)
    ref = C[r, c].sum()
    es3, _, _, _ = macar_n3(C)
    esk, _, _, g = macar_klasik(C)
    n_ort_guncelleme.append(g)
    assert sorted(es3.tolist()) == list(range(n)) and sorted(esk.tolist()) == list(range(n))
    fark_n3 = max(fark_n3, abs(toplam(C, es3) - ref))
    fark_kl = max(fark_kl, abs(toplam(C, esk) - ref))
    toplam_test += 1
    sayac["scipy_n3"] += abs(toplam(C, es3) - ref) < 1e-7
    sayac["scipy_klasik"] += abs(toplam(C, esk) - ref) < 1e-7
print(f"{toplam_test} rastgele kare matris (n = 2..24, yarısı tam sayı, yarısı gerçel):")
print(f"  potansiyel sürümü = scipy: {sayac['scipy_n3']}/{toplam_test}, en büyük fark {fark_n3:.1e}")
print(f"  klasik sürüm      = scipy: {sayac['scipy_klasik']}/{toplam_test}, en büyük fark {fark_kl:.1e}")
print(f"  klasik sürümde matris güncellemesi: ortalama {np.mean(n_ort_guncelleme):.2f}, en çok {max(n_ort_guncelleme)}")
kb_say = 0
for _ in range(200):
    n = int(rng.integers(2, 8))
    C = rng.integers(0, 30, (n, n)).astype(float)
    es3, _, _, _ = macar_n3(C)
    kb_say += abs(toplam(C, es3) - kaba_kuvvet(C)[0]) < 1e-9
print(f"  kaba kuvvetle (n = 2..7) aynı maliyet: {kb_say}/200")

# ================================================================ 6. dolgu ve yasaklama
print("\n=== 6. Dikdörtgen matris ve yasaklama ===")
okt = 0
for _ in range(200):
    n = int(rng.integers(1, 9))
    m = n + int(rng.integers(1, 6))
    C = rng.integers(0, 100, (n, m)).astype(float)
    r, c = linear_sum_assignment(C)
    ref = C[r, c].sum()
    D = kare_dolgu(C, 0.0)
    esd, _, _, _ = macar_klasik(D)
    kd = sum(C[i, esd[i]] for i in range(n))     # ilk n satır gerçek
    es3, _, _, _ = macar_n3(C)
    okt += abs(kd - ref) < 1e-7 and abs(toplam(C, es3) - ref) < 1e-7
print(f"200 dikdörtgen matriste (n < m) dolgulu klasik ve doğrudan potansiyel sürümü scipy ile aynı: {okt}/200")
C_ters = rng.integers(0, 100, (6, 3)).astype(float)
es_t, _, _, _ = macar_n3(C_ters)
r, c = linear_sum_assignment(C_ters)
print("6x3 matris (satır > sütun): atanan satır sayısı", int((es_t >= 0).sum()),
      "| maliyet", toplam(C_ters, es_t), "| scipy", C_ters[r, c].sum())

print("\nyasaklama: 3x3, eşik 0,7 (üstü yasak, özgün maliyet 0,9)")
# P = (0,0)+(1,1)+(2,2 yasak): 1,2 + M. Q = (0,1)+iki yasak: 0,1 + 2M. P < Q <=> M > 1,1
YM = np.array([[0.6, 0.1, 0.9],
               [0.9, 0.6, 0.9],
               [0.9, 0.9, 0.9]])
r0_, c0_ = linear_sum_assignment(YM)
print(f"  yasaklamadan (özgün maliyetle) çözüm: tutulan eşleşme "
      f"{[(int(i), int(j)) for i, j in zip(r0_, c0_) if YM[i, j] <= 0.7]}, toplam {YM[r0_, c0_].sum():.1f}")
for M in (1.0, 1.2, 10.0, 1e6):
    B = yasakla(YM, 0.7, M)
    r, c = linear_sum_assignment(B)
    kal = [(int(i), int(j)) for i, j in zip(r, c) if YM[i, j] <= 0.7]
    print(f"  M = {M:>9g}: B toplamı {B[r, c].sum():12.4f}, tutulan eşleşme {kal}, "
          f"gerçek maliyet {sum(YM[i, j] for i, j in kal):.1f}")
inf_m = np.where(YM > 0.7, np.inf, YM)
try:
    linear_sum_assignment(inf_m)
    print("  np.inf ile: çözüm bulundu")
except ValueError as e:
    print("  np.inf ile scipy hatası:", e)

# ================================================================ 7. SORT ve DETR
print("\n=== 7. SORT maliyeti ve DETR eşleme maliyeti ===")
izler = [(100, 100, 160, 200), (300, 120, 350, 220), (500, 90, 580, 210), (50, 300, 110, 380)]
tespit = [(105, 98, 166, 205), (296, 128, 347, 226), (700, 100, 760, 200)]
M_iou = np.array([[iou(t, d) for d in tespit] for t in izler])
print("IoU (4 iz x 3 tespit):")
print(np.round(M_iou, 3))
maliyet = 1 - M_iou
IOU_MIN = 0.3
r, c = linear_sum_assignment(maliyet)
print("atama (iz -> tespit):", list(zip(r.tolist(), c.tolist())))
tut = [(int(i), int(j)) for i, j in zip(r, c) if M_iou[i, j] >= IOU_MIN]
print(f"IoU >= {IOU_MIN} olanlar tutulur:", tut,
      "| toplam maliyet", round(sum(maliyet[i, j] for i, j in tut), 4))
es_my, _, _, _ = macar_n3(maliyet)
print("potansiyel sürümü aynı atama:", [(i, int(j)) for i, j in enumerate(es_my) if j >= 0] == list(zip(r.tolist(), c.tolist())))

# DETR: 6 sorgu, 3 gerçek nesne; maliyet = -p(c) + lambda_L1 * L1 (GIoU Ders 0019'da)
N_SORGU, N_GT = 6, 3
p_sinif = rng.dirichlet(np.ones(5), size=N_SORGU)            # sorgu x sınıf olasılığı
kutu_t = rng.random((N_SORGU, 4)) * 0.5 + 0.25
kutu_g = rng.random((N_GT, 4)) * 0.5 + 0.25
sinif_g = np.array([0, 3, 3])
L1 = np.abs(kutu_t[:, None, :] - kutu_g[None, :, :]).sum(-1)
DM = -p_sinif[:, sinif_g] + 5.0 * L1                         # (sorgu, gerçek), lambda_L1 = 5
r, c = linear_sum_assignment(DM)
es_d, _, _, _ = macar_n3(DM)
print(f"\nDETR örneği: {N_SORGU} sorgu x {N_GT} gerçek nesne, eşleme maliyeti matrisi {DM.shape}")
print("sorgu -> gerçek nesne (scipy):", {int(i): int(j) for i, j in zip(r, c)}, "toplam", round(DM[r, c].sum(), 6))
print("potansiyel sürümü            :", {i: int(j) for i, j in enumerate(es_d) if j >= 0}, "toplam",
      round(toplam(DM, es_d), 6), "(satırlar sorgudur: macar_n3 devriği alır)")
perm_ok = 0
for _ in range(200):
    pm = rng.permutation(N_SORGU)
    r2, c2 = linear_sum_assignment(DM[pm])
    perm_ok += abs(DM[pm][r2, c2].sum() - DM[r, c].sum()) < 1e-12
print(f"sorguların sırası karıştırılınca toplam maliyet aynı: {perm_ok}/200 (permütasyon değişmezliği)")

# ================================================================ 8. ölçek ve açgözlü oranı
print("\n=== 8. Ölçek ===")
boylar = [25, 50, 100, 200, 400]
isl, sure = [], []
for n in boylar:
    ort_i, ort_s = [], []
    for _ in range(3):
        C = rng.random((n, n))
        t0 = time.perf_counter()
        _, _, _, k = macar_n3(C)
        ort_s.append(time.perf_counter() - t0)
        ort_i.append(k)
    isl.append(np.mean(ort_i))
    sure.append(np.mean(ort_s))
    print(f"n = {n:3d}: sütun taraması {isl[-1]:12.0f}, süre {sure[-1]:7.3f} sn, işlem/n^3 = {isl[-1] / n ** 3:.3f}")
egim_i = np.polyfit(np.log(boylar), np.log(isl), 1)[0]
egim_s = np.polyfit(np.log(boylar), np.log(sure), 1)[0]
print(f"log-log eğim: işlem sayısı {egim_i:.2f}, süre {egim_s:.2f} (rastgele maliyette; en kötü durum 3)")

# zor yapı: C_ij = i*j (sıralı); işlem sayısı n^3'e yaklaşır mı
for n in boylar[:4]:
    C = np.outer(np.arange(n), np.arange(n)).astype(float)
    _, _, _, k = macar_n3(C)
    print(f"n = {n:3d}: C_ij = i*j için sütun taraması {k:10d}, işlem/n^3 = {k / n ** 3:.3f}")

oran = []
bos = 0
for _ in range(2000):
    C = rng.random((8, 8))
    r, c = linear_sum_assignment(C)
    opt = C[r, c].sum()
    ag = toplam(C, acgozlu(C))
    oran.append(ag / opt)
    bos += ag > opt + 1e-12
oran = np.array(oran)
print(f"\n2000 rastgele 8x8 (U[0,1]) matris: açgözlü en iyi değil {bos}/2000; "
      f"maliyet oranı ortalama {oran.mean():.3f}, en büyük {oran.max():.3f}")

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
ax[0].hist(oran, bins=40, color="#d95f02")
ax[0].axvline(1.0, color="k", lw=1)
ax[0].set_xlabel("açgözlü maliyet / en iyi maliyet")
ax[0].set_ylabel("matris sayısı (8x8, U[0,1], 2000)")
ax[1].loglog(boylar, isl, "o-", label="sütun taraması (ölçülen)")
ax[1].loglog(boylar, [isl[0] * (n / boylar[0]) ** 3 for n in boylar], "k--", lw=1, label="n^3 (referans)")
ax[1].loglog(boylar, [isl[0] * (n / boylar[0]) ** 2 for n in boylar], "k:", lw=1, label="n^2 (referans)")
ax[1].set_xlabel("n")
ax[1].set_ylabel("sütun taraması")
ax[1].legend()
fig.tight_layout()
fig.savefig(CIKTI / "0018_macar_sonuc.png", dpi=130)
print("\nşekil: 0018_macar_sonuc.png")
print(f"toplam süre {time.time() - t_bas:.0f} s")
