"""Ders 0004: kayan nokta, koşul sayısı ve en küçük kareler.

Çalıştırma: asama-1/.venv/Scripts/python.exe kod/0004_kosul_en_kucuk_kareler.py
Yalnız CPU; birkaç saniye sürer. Grafikler kod/cikti/ altına PNG olarak yazılır.
"""
from decimal import Decimal, getcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_triangular

np.set_printoptions(precision=6, suppress=False)
rng = np.random.default_rng(0)
CIKTI = Path(__file__).parent / "cikti"
CIKTI.mkdir(exist_ok=True)


def baslik(metin):
    print(f"\n=== {metin} ===")


# 1. Makine epsilonu ve birim yuvarlama
baslik("1. Makine epsilonu ve birim yuvarlama")
for tip in (np.float32, np.float64):
    eps = np.finfo(tip).eps          # 1 ile sonraki sayı arası
    u = eps / 2                      # birim yuvarlama
    bir = tip(1)
    print(f"{tip.__name__}: eps={eps:.6e}  u={u:.6e}  "
          f"1+u==1: {bir + tip(u) == bir}  1+eps>1: {bir + tip(eps) > bir}")

# Rastgele çarpım ve toplamlarda |delta| <= u mu? float32 işlemi, float64 ile "tam" sonuç.
a = rng.uniform(-1, 1, 100_000).astype(np.float32)
b = rng.uniform(-1, 1, 100_000).astype(np.float32)
u32 = np.finfo(np.float32).eps / 2
for ad, f32, f64 in (("çarpma", a * b, a.astype(np.float64) * b.astype(np.float64)),
                     ("toplama", a + b, a.astype(np.float64) + b.astype(np.float64))):
    maske = f64 != 0
    delta = np.abs(f32[maske].astype(np.float64) / f64[maske] - 1)
    print(f"{ad}: en büyük |delta| = {delta.max():.4e}  (u = {u32:.4e})  |delta|<=u: {delta.max() <= u32}")


# 2. Yıkıcı iptal: tek ve iki geçişli varyans
baslik("2a. Elle örnek: 4 anlamlı basamakla varyans")
getcontext().prec = 4
x = [Decimal(1000), Decimal(1001), Decimal(1002)]
n = Decimal(3)
ort = (x[0] + x[1] + x[2]) / n
kare_ort = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) / n
tek = kare_ort - ort * ort
iki = ((x[0] - ort) ** 2 + (x[1] - ort) ** 2 + (x[2] - ort) ** 2) / n
print(f"ortalama={ort}  ort(x^2)={kare_ort}  ortalama^2={ort * ort}")
print(f"tek geçiş={tek}  iki geçiş={iki}  (gerçek 0.6667)")
getcontext().prec = 28

baslik("2b. float32'de tek ve iki geçişli varyans (N=100000, std=1)")


def varyans_tek(x):
    n = x.dtype.type(len(x))
    return np.sum(x * x) / n - (np.sum(x) / n) ** 2


def varyans_iki(x):
    n = x.dtype.type(len(x))
    m = np.sum(x) / n
    d = x - m
    return np.sum(d * d) / n


for kaydirma in (0.0, 1e2, 1e3, 1e4):
    x32 = (kaydirma + rng.standard_normal(100_000)).astype(np.float32)
    ref = varyans_iki(x32.astype(np.float64))      # aynı veri, float64'te
    v1, v2 = varyans_tek(x32), varyans_iki(x32)
    kosul = (2 * kaydirma ** 2 + ref) / ref        # (a+b)/|a-b| ile a=ort(x^2), b=ort^2
    print(f"kaydırma={kaydirma:8.0f}  gerçek={ref:.6f}  tek={float(v1):12.6f} "
          f"(göreli hata {abs(v1 - ref) / ref:.1e})  iki={float(v2):.6f} "
          f"(göreli hata {abs(v2 - ref) / ref:.1e})  koşul~{kosul:.1e}")


# 3. Toplama sırası ve Kahan
baslik("3a. Elle örnek: 4 basamakla 1000 + 0.4 + 0.4 + 0.4")
getcontext().prec = 4
s = Decimal(1000)
for _ in range(3):
    s = s + Decimal("0.4")
print("düz toplam:", s)
s, c = Decimal(1000), Decimal(0)
for xi in [Decimal("0.4")] * 3:
    y = xi - c
    t = s + y
    c = (t - s) - y
    s = t
    print(f"  Kahan adımı: y={y}  t={t}  c={c}  s={s}")
print("Kahan toplamı:", s, " (gerçek 1001.2)")
getcontext().prec = 28


def duz_toplam(x):
    s = x.dtype.type(0)
    for xi in x:
        s = s + xi
    return s


def kahan_toplam(x):
    s = x.dtype.type(0)   # toplam
    c = x.dtype.type(0)   # telafi: önceki adımda kaybolan parça (eksi işaretli)
    for xi in x:
        y = xi - c        # kaybolanı geri ekle
        t = s + y         # büyük + küçük: y'nin alt bitleri burada kaybolur
        c = (t - s) - y   # (t - s) eklenebilen kısım; eksi y kaybolan kısım
        s = t
    return s


baslik("3b. float32'de 10^6 sayının toplamı")
x = rng.uniform(0, 1, 1_000_000).astype(np.float32)
tam = float(np.sum(x.astype(np.float64)))           # float64 başvuru (hata ~1e-16)
mutlak_toplam = float(np.sum(np.abs(x.astype(np.float64))))
for ad, deger in (("düz (sırayla)", duz_toplam(x)),
                  ("küçükten büyüğe", duz_toplam(np.sort(x))),
                  ("büyükten küçüğe", duz_toplam(np.sort(x)[::-1])),
                  ("np.sum (ikili)", np.sum(x)),
                  ("Kahan", kahan_toplam(x))):
    print(f"{ad:16s}: {float(deger):.4f}  göreli hata {abs(float(deger) - tam) / tam:.2e}")
print(f"başvuru (float64): {tam:.4f}")
print(f"düz sınır (n-1)u*sum|x|/|sum x| = {(len(x) - 1) * u32 * mutlak_toplam / tam:.2e}   "
      f"Kahan sınırı ~2u = {2 * u32:.2e}")

x01 = np.full(1_000_000, np.float32(0.1))
tam01 = 1_000_000 * float(np.float32(0.1))
print(f"10^6 kez float32(0.1): düz={float(duz_toplam(x01)):.4f}  Kahan={float(kahan_toplam(x01)):.4f}  "
      f"gerçek={tam01:.4f}")

# Kötü koşullu toplam: Kahan kurtaramaz
y = np.array([1.0, 1e8, 1.0, -1e8], dtype=np.float32)
print(f"kötü koşullu [1, 1e8, 1, -1e8]: düz={float(duz_toplam(y))}  Kahan={float(kahan_toplam(y))}  "
      f"gerçek=2.0  koşul sayısı={np.sum(np.abs(y.astype(np.float64))) / 2:.1e}")


# 4. Ax = b duyarlılığı: elle örnek
baslik("4. Elle örnek: 2x2 kötü koşullu sistem")
A = np.array([[1.0, 1.0], [1.0, 1.0001]])
b = np.array([2.0, 2.0001])
db = np.array([0.0, 0.0001])
x0 = np.linalg.solve(A, b)
x1 = np.linalg.solve(A, b + db)
sv = np.linalg.svd(A, compute_uv=False)
kappa = sv[0] / sv[-1]
gx = np.linalg.norm(x1 - x0) / np.linalg.norm(x0)
gb = np.linalg.norm(db) / np.linalg.norm(b)
print("x =", x0, " x' =", x1)
print(f"sigma = {sv}  kappa = {kappa:.1f}  np.linalg.cond = {np.linalg.cond(A):.1f}")
print(f"||dx||/||x|| = {gx:.6f}   ||db||/||b|| = {gb:.6e}   büyütme = {gx / gb:.1f}")
print(f"sınır kappa*||db||/||b|| = {kappa * gb:.6f}   sınır tutuyor: {gx <= kappa * gb}")


# 5. İleri ve geri hata: Hilbert matrisi
baslik("5. İleri ve geri hata (Hilbert matrisi, np.linalg.solve)")
u64 = np.finfo(np.float64).eps / 2
for n in (6, 10, 12):
    H = 1.0 / (np.arange(1, n + 1)[:, None] + np.arange(1, n + 1)[None, :] - 1)
    x_dogru = np.ones(n)
    bh = H @ x_dogru
    xh = np.linalg.solve(H, bh)
    ileri = np.linalg.norm(xh - x_dogru) / np.linalg.norm(x_dogru)
    geri = np.linalg.norm(bh - H @ xh) / (np.linalg.norm(H, 2) * np.linalg.norm(xh))
    k = np.linalg.cond(H)
    print(f"n={n:2d}  kappa={k:.1e}  geri hata={geri:.1e}  ileri hata={ileri:.1e}  "
          f"kappa*geri={k * geri:.1e}")


# 6. En küçük kareler: elle örnek (3x2)
baslik("6. Elle örnek: 3x2 en küçük kareler")
A = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
b = np.array([1.0, 2.0, 2.0])
AtA, Atb = A.T @ A, A.T @ b
x_ne = np.linalg.solve(AtA, Atb)
r = b - A @ x_ne
print("A^T A =\n", AtA, "\nA^T b =", Atb)
print("x (normal denklem) =", x_ne, "  (7/6, 1/2) =", np.array([7 / 6, 1 / 2]))
print("artık r =", r, "  A^T r =", A.T @ r)
Q, R = np.linalg.qr(A)
print("np.linalg.qr R =\n", R, "\n(işaret LAPACK'e bağlı; elle R = [[1.732051, 1.732051], [0, 1.414214]])")
print("x (QR) =", solve_triangular(R, Q.T @ b))
s = np.linalg.svd(A, compute_uv=False)
print(f"sigma(A) = {s}  kappa(A) = {s[0] / s[1]:.4f}  kappa(A^T A) = {np.linalg.cond(AtA):.4f}  "
      f"kappa(A)^2 = {(s[0] / s[1]) ** 2:.4f}")
lam_r = 1.0
k_ridge = np.linalg.cond(AtA + lam_r * np.eye(2))
print(f"ridge lam_r=1: cond(A^T A + I) = {k_ridge:.4f}  formül (s1^2+1)/(s2^2+1) = "
      f"{(s[0] ** 2 + lam_r) / (s[1] ** 2 + lam_r):.4f}")

baslik("6b. Läuchli örneği: A^T A kurulurken bilgi kaybı")
e = 1e-8
L = np.array([[1.0, 1.0], [e, 0.0], [0.0, e]])
print("float64'te A^T A =\n", L.T @ L)
print(f"kappa(A) = {np.linalg.cond(L):.3e}   A^T A tekil mi: rank = {np.linalg.matrix_rank(L.T @ L)}")
print("lstsq çözümü (b = A [1,1]):", np.linalg.lstsq(L, L @ np.ones(2), rcond=None)[0])


# 7. Vandermonde deneyi: normal denklem, QR ve lstsq
def vandermonde(m, n):
    t = np.linspace(0, 1, m)
    return np.vander(t, n, increasing=True)


def cgs(A):
    m, n = A.shape
    Q = np.zeros((m, n))
    for j in range(n):
        v = A[:, j] - Q[:, :j] @ (Q[:, :j].T @ A[:, j])   # bütün izdüşümler özgün sütundan
        Q[:, j] = v / np.linalg.norm(v)
    return Q


def mgs(A):
    m, n = A.shape
    Q = np.zeros((m, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            v -= (Q[:, i] @ v) * Q[:, i]                    # izdüşüm güncel v'den
        Q[:, j] = v / np.linalg.norm(v)
    return Q


baslik("7. Vandermonde: göreli çözüm hatası (m=100, x_dogru = birler, artık 0)")
satirlar = []
for n in range(2, 16):
    V = vandermonde(100, n)
    xd = np.ones(n)
    bv = V @ xd
    k = np.linalg.cond(V)
    x_ne = np.linalg.solve(V.T @ V, V.T @ bv)
    Qv, Rv = np.linalg.qr(V)
    x_qr = solve_triangular(Rv, Qv.T @ bv)
    x_ls = np.linalg.lstsq(V, bv, rcond=None)[0]
    hata = [np.linalg.norm(z - xd) / np.linalg.norm(xd) for z in (x_ne, x_qr, x_ls)]
    kayip = [np.linalg.norm(np.eye(n) - Qx.T @ Qx, 2) for Qx in (cgs(V), mgs(V), Qv)]
    satirlar.append((n, k, *hata, *kayip))
    print(f"n={n:2d} kappa={k:.1e}  normal={hata[0]:.1e}  QR={hata[1]:.1e}  lstsq={hata[2]:.1e}")

baslik("8. Diklik kaybı ||I - Q^T Q||_2")
for n, k, *_, c1, c2, c3 in satirlar:
    print(f"n={n:2d} kappa={k:.1e}  CGS={c1:.1e}  MGS={c2:.1e}  Householder={c3:.1e}  "
          f"u*kappa={u64 * k:.1e}  u*kappa^2={u64 * k * k:.1e}")

S = np.array(satirlar)
oran_qr = np.max(S[:, 3] / (u64 * S[:, 1]))
oran_ls = np.max(S[:, 4] / (u64 * S[:, 1]))
oran_ne = S[:, 2] / (u64 * S[:, 1] ** 2)
print(f"en büyük QR hata / (u*kappa) = {oran_qr:.1f}   lstsq hata / (u*kappa) = {oran_ls:.1f}")
print(f"normal denklem hata / (u*kappa^2), n<=11: en küçük {oran_ne[:10].min():.2f}  en büyük {oran_ne[:10].max():.2f}")
print(f"MGS kayıp / (u*kappa) en büyük = {np.max(S[:, 6] / (u64 * S[:, 1])):.2f}   "
      f"CGS kayıp / (u*kappa^2), n<=10: en büyük {np.max(S[:9, 5] / (u64 * S[:9, 1] ** 2)):.2f}")
S[:, 2:5] = np.maximum(S[:, 2:5], 1e-17)   # tam 0 çıkan hata log eksende 1e-17 olarak çizilir
fig, ax = plt.subplots(figsize=(7, 4.4), dpi=120)
ax.loglog(S[:, 1], S[:, 2], "o-", label="normal denklem")
ax.loglog(S[:, 1], S[:, 3], "s-", label="QR (np.linalg.qr)")
ax.loglog(S[:, 1], S[:, 4], "^-", label="np.linalg.lstsq (SVD)")
ax.loglog(S[:, 1], u64 * S[:, 1], "k--", lw=1, label="u·κ")
ax.loglog(S[:, 1], u64 * S[:, 1] ** 2, "k:", lw=1, label="u·κ²")
ax.set_ylim(1e-17, 1e3)
ax.set_xlabel("κ(A)")
ax.set_ylabel("göreli çözüm hatası")
ax.set_title("Vandermonde en küçük kareler (m=100, n=2…15)")
ax.legend(fontsize=8)
ax.grid(True, which="major", alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0004_vandermonde_hata.png")

fig, ax = plt.subplots(figsize=(7, 4.4), dpi=120)
ax.loglog(S[:, 1], S[:, 5], "o-", label="klasik GS (CGS)")
ax.loglog(S[:, 1], S[:, 6], "s-", label="değiştirilmiş GS (MGS)")
ax.loglog(S[:, 1], S[:, 7], "^-", label="Householder (np.linalg.qr)")
ax.loglog(S[:, 1], u64 * S[:, 1], "k--", lw=1, label="u·κ")
ax.loglog(S[:, 1], u64 * S[:, 1] ** 2, "k:", lw=1, label="u·κ²")
ax.set_ylim(1e-17, 1e3)
ax.set_xlabel("κ(A)")
ax.set_ylabel("‖I − QᵀQ‖₂")
ax.set_title("Diklik kaybı (aynı Vandermonde matrisleri)")
ax.legend(fontsize=8)
ax.grid(True, which="major", alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0004_gram_schmidt.png")
print("grafikler:", CIKTI / "0004_vandermonde_hata.png", ",", CIKTI / "0004_gram_schmidt.png")


# 9. SVD ile çözüm, kesik SVD ve ridge (gürültülü veri)
baslik("9. Gürültülü Vandermonde (n=12): tam SVD, kesik SVD, ridge")
V = vandermonde(100, 12)
xd = rng.standard_normal(12)
bv = V @ xd + 1e-4 * rng.standard_normal(100)
U, s, Vt = np.linalg.svd(V, full_matrices=False)
c = U.T @ bv
x_tam = Vt.T @ (c / s)
print("sigma uçları:", s[[0, 1, -2, -1]], f" kappa={s[0] / s[-1]:.2e}")
print(f"x_dogru: ||x||={np.linalg.norm(xd):.3e}")
print(f"tam SVD: ||x||={np.linalg.norm(x_tam):.3e}  artık={np.linalg.norm(V @ x_tam - bv):.3e}  "
      f"lstsq farkı={np.linalg.norm(x_tam - np.linalg.lstsq(V, bv, rcond=None)[0]) / np.linalg.norm(x_tam):.1e}")
for k in (10, 8, 6):
    xk = Vt[:k].T @ (c[:k] / s[:k])
    print(f"kesik SVD k={k:2d}: ||x||={np.linalg.norm(xk):.3e}  artık={np.linalg.norm(V @ xk - bv):.3e}  "
          f"tahmin farkı ||V(x-x_dogru)||={np.linalg.norm(V @ (xk - xd)):.3e}")
for lam_r in (1e-8, 1e-6, 1e-4):
    x_r = np.linalg.solve(V.T @ V + lam_r * np.eye(12), V.T @ bv)
    x_f = Vt.T @ (s / (s ** 2 + lam_r) * c)       # filtre biçimi
    k_say = np.linalg.cond(V.T @ V + lam_r * np.eye(12))
    k_for = (s[0] ** 2 + lam_r) / (s[-1] ** 2 + lam_r)
    print(f"ridge lam_r={lam_r:.0e}: ||x||={np.linalg.norm(x_r):.3e}  artık={np.linalg.norm(V @ x_r - bv):.3e}  "
          f"kappa sayısal={k_say:.4e} formül={k_for:.4e} göreli fark={abs(k_say - k_for) / k_for:.1e}  "
          f"filtre farkı={np.linalg.norm(x_r - x_f) / np.linalg.norm(x_f):.1e}  "
          f"kappa farkı < 1e-6: {abs(k_say - k_for) / k_for < 1e-6}")
print(f"kappa(V)^2 = {(s[0] / s[-1]) ** 2:.4e}")


# 10. Eksik belirli sistemde sıfırdan GD -> en küçük normlu çözüm
baslik("10. Eksik belirli sistem (5x20): sıfırdan gradyan inişi")
A = rng.standard_normal((5, 20))
b = rng.standard_normal(5)
x_plus = np.linalg.pinv(A) @ b
smax = np.linalg.svd(A, compute_uv=False)
eta = 1.0 / smax[0] ** 2
P_sat = np.linalg.pinv(A) @ A                        # satır uzayına izdüşüm
for ad, x in (("x0 = 0", np.zeros(20)), ("x0 rastgele", rng.standard_normal(20))):
    x_bas = x.copy()
    en_buyuk_dis = 0.0
    for t in range(5000):
        x = x - eta * A.T @ (A @ x - b)
        if ad == "x0 = 0":
            en_buyuk_dis = max(en_buyuk_dis, np.linalg.norm(x - P_sat @ x))
    g = np.linalg.norm(x - x_plus) / np.linalg.norm(x_plus)
    print(f"{ad}: ||Ax-b||={np.linalg.norm(A @ x - b):.1e}  ||x||={np.linalg.norm(x):.6f}  "
          f"||A+b||={np.linalg.norm(x_plus):.6f}  A+b'ye göreli fark={g:.1e}  < 1e-6: {g < 1e-6}")
    if ad == "x0 = 0":
        print(f"   yinelemelerin satır uzayı dışındaki en büyük parçası: {en_buyuk_dis:.1e}")
    else:
        beklenen = x_plus + (np.eye(20) - P_sat) @ x_bas
        print(f"   kuram A+b + (I-P)x0 ile göreli fark: "
              f"{np.linalg.norm(x - beklenen) / np.linalg.norm(beklenen):.1e}")
print(f"sigma = {smax}  eta = 1/sigma_max^2 = {eta:.4f}  "
      f"en yavaş çarpan 1 - eta*sigma_min^2 = {1 - eta * smax[-1] ** 2:.4f}")
