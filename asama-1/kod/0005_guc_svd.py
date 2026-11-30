"""Ders 0005 — Proje: güç yinelemesiyle SVD ve sıkıştırma (guc_svd).

Bölümler:
  1. Elle örnek: 3x2 matriste güç yinelemesi, deflasyon, ikinci bileşen
  2. Görüntü: Matplotlib'in yerel örnek fotoğrafı, gri ton, [0, 1] ölçek
  3. Güç yinelemesiyle ilk 100 bileşen; np.linalg.svd ile karşılaştırma (çıktı 3)
  4. Yakınsama hızı: vektör hatası rho^t, tekil değer hatası rho^(2t)
  5. Durma ölçütü ve adım sayısının sigma_(j+1)/sigma_j oranına bağlılığı
  6. Deflasyonda hata birikimi (gevşek ve sıkı tolerans)
  7. Yeniden dikleştirme: deflasyonsuz yöntemde gereklilik
  8. Göreli Frobenius hatası ve Eckart-Young eğrisi (çıktı 1)
  9. Sıkıştırma oranı ve PSNR tablosu, gri ve renkli (çıktı 2)
 10. Çalışma süresi ve k ile büyümesi (çıktı 4)
Grafikler PNG, tablolar Markdown (cikti/0005_tablo.md). Yalnız CPU, tohum sabit.
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=5, suppress=True)
TOHUM = 0
TOL = 1e-10                                # durma eşiği: ||v_t - v_(t-1)|| < TOL
K_MAX = 100
K_LISTE = [5, 10, 20, 50, 100]


def guc_tekil(A, rng, tol=TOL, max_adim=20000, V_dik=None, her_adim=True, izle=None):
    """A^T A üzerinde güç yinelemesi. Döndürür: sigma, u, v, adım sayısı.

    V_dik: verilirse v bu sütunlara dik tutulur (dik birim sütunlar).
    her_adim: True ise dikleştirme her adımda, False ise yalnız başlangıçta yapılır.
    izle: liste verilirse her adımdaki v buraya eklenir.
    """
    v = rng.standard_normal(A.shape[1])    # rastgele başlangıç: c_1 != 0 olasılığı 1
    if V_dik is not None:
        v -= V_dik @ (V_dik.T @ v)         # önceki v'lerin bileşenini sil
    v /= np.linalg.norm(v)
    for t in range(1, max_adim + 1):
        w = A.T @ (A @ v)                  # A^T A v; A^T A matrisi hiç kurulmaz
        if V_dik is not None and her_adim:
            w -= V_dik @ (V_dik.T @ w)     # yeniden dikleştirme
        w /= np.linalg.norm(w)
        degisim = np.linalg.norm(w - v)    # A^T A pozitif yarı tanımlı: işaret dönmez
        v = w
        if izle is not None:
            izle.append(v)
        if degisim < tol:
            break
    Av = A @ v
    sigma = np.linalg.norm(Av)             # sigma = ||A v||
    return sigma, Av / sigma, v, t         # u = A v / sigma


def guc_svd(A, k, tol=TOL, deflasyon=True, dikles=None, tohum=TOHUM):
    """İlk k tekil üçlü. dikles: None, 'baslangic' ya da 'her_adim'.
    Döndürür: U (m x k), s (k), V (n x k), adım sayıları, birikimli süreler (s)."""
    rng = np.random.default_rng(tohum)
    m, n = A.shape
    Aj = A.copy()                          # deflasyon kopya üzerinde; A değişmez
    U, s, V = np.zeros((m, k)), np.zeros(k), np.zeros((n, k))
    adimlar, sureler = [], []
    t0 = time.perf_counter()
    for j in range(k):
        V_dik = V[:, :j] if (dikles and j > 0) else None
        sj, u, v, t = guc_tekil(Aj, rng, tol, V_dik=V_dik, her_adim=(dikles == "her_adim"))
        U[:, j], s[j], V[:, j] = u, sj, v
        adimlar.append(t)
        if deflasyon:
            Aj -= sj * np.outer(u, v)      # A <- A - sigma u v^T
        sureler.append(time.perf_counter() - t0)
    return U, s, V, np.array(adimlar), np.array(sureler)


def isaret_hizala(X, Y):
    """X'in her sütununu, Y'nin aynı sütunuyla iç çarpımı pozitif olacak biçimde -1 ile çarp."""
    isaret = np.sign(np.sum(X * Y, axis=0))
    isaret[isaret == 0] = 1
    return X * isaret


def aci_derece(X, Y):
    """Sütun sütun açı (derece), işaret belirsizliği giderilmiş: arccos(|x^T y|)."""
    c = np.abs(np.sum(X * Y, axis=0)) / (np.linalg.norm(X, axis=0) * np.linalg.norm(Y, axis=0))
    return np.degrees(np.arccos(np.clip(c, 0.0, 1.0)))


def aci_kucuk(X, Y):
    """Küçük açılar için doğru ölçüm (radyan): ||x - y|| işaret hizalandıktan sonra.
    arccos(1 - e) yuvarlama yüzünden 1e-8 rad altını çözemez."""
    Xh = isaret_hizala(X, Y)
    d = np.linalg.norm(Xh - Y, axis=0)
    return 2 * np.arcsin(np.clip(d / 2, 0.0, 1.0))


def dik_kaybi(Q):
    """max |Q^T Q - I|: sütunların diklikten sapması."""
    return np.max(np.abs(Q.T @ Q - np.eye(Q.shape[1])))


def yeniden_kur(U, s, V, k):
    """Rütbe-k yaklaşımı: sum_(i<=k) sigma_i u_i v_i^T."""
    return (U[:, :k] * s[:k]) @ V[:, :k].T


def psnr(gercek, yaklasik, tepe=1.0):
    """PSNR = 10 log10(tepe^2 / MSE); görüntü [0, 1] ölçeğinde, tepe 1."""
    mse = np.mean((gercek - yaklasik) ** 2)
    return 10 * np.log10(tepe ** 2 / mse)


def oran(k, m, n):
    """Sıkıştırma oranı: saklanan sayı k(m+n+1), ham sayı mn."""
    return k * (m + n + 1) / (m * n)


# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek: A (3x2), v0 = (1, 0) ===")
A = np.array([[2.0, 0.0],
              [1.0, 1.0],
              [0.0, 2.0]])
G = A.T @ A
print("A^T A =\n", G)
e1 = np.array([1.0, 1.0]) / np.sqrt(2)      # özdeğer 6
e2 = np.array([1.0, -1.0]) / np.sqrt(2)     # özdeğer 4
v = np.array([1.0, 0.0])
onceki = None
for t in range(0, 6):
    tan_t = abs(v @ e2) / abs(v @ e1)
    lam_hat = v @ G @ v                      # Rayleigh bölümü (||v|| = 1)
    hata = 6.0 - lam_hat
    oran_txt = "" if onceki is None else f"  hata oranı={hata / onceki:.5f}"
    print(f"t={t}: v=({v[0]:.5f}, {v[1]:.5f})  tan(theta)={tan_t:.5f} (2/3)^t={(2/3)**t:.5f}"
          f"  lambda_hat={lam_hat:.5f}  6-lambda_hat={hata:.5f}{oran_txt}")
    onceki = hata
    w = G @ v
    v = w / np.linalg.norm(w)
v1 = e1                                       # yakınsanan vektör (tam değer)
s1 = np.linalg.norm(A @ v1)
u1 = A @ v1 / s1
print("sigma1 = ||A v1|| =", round(s1, 6), " sqrt(6) =", round(np.sqrt(6), 6))
print("u1 =", u1, " (1,1,1)/sqrt(3) =", np.ones(3) / np.sqrt(3))
A2 = A - s1 * np.outer(u1, v1)
print("A2 = A - sigma1 u1 v1^T =\n", A2)
print("A2 v1 =", A2 @ v1, "(deflasyon v1'i siler)")
print("A2^T A2 =\n", A2.T @ A2)
s2, u2, v2, t2 = guc_tekil(A2, np.random.default_rng(TOHUM))
print(f"ikinci bileşen: sigma2={s2:.6f} (beklenen 2), adım={t2}")
print("v2 =", v2, " u2 =", u2)
print("np.linalg.svd tekil değerleri:", np.linalg.svd(A, compute_uv=False))

# ---------------------------------------------------------------- 2
print("\n=== 2. Görüntü ===")
yol = Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg"
renkli = np.asarray(Image.open(yol), dtype=np.float64) / 255.0   # (m, n, 3), [0, 1]
gri = renkli @ np.array([0.299, 0.587, 0.114])                    # ITU-R 601 parlaklık
m, n = gri.shape
print("dosya:", yol.name, " renkli:", renkli.shape, " gri:", gri.shape,
      " aralık:", round(gri.min(), 4), round(gri.max(), 4))

# ---------------------------------------------------------------- 3
print("\n=== 3. Güç yinelemesi ile ilk 100 bileşen ve np.linalg.svd (çıktı 3) ===")
Ur, sr, Vtr = np.linalg.svd(gri, full_matrices=False)
Vr = Vtr.T
U, s, V, adimlar, sureler = guc_svd(gri, K_MAX)
fark_s = np.abs(s - sr[:K_MAX]) / sr[:K_MAX]
aci_u, aci_v = aci_kucuk(U, Ur[:, :K_MAX]), aci_kucuk(V, Vr[:, :K_MAX])
print("ilk 5 sigma (güç)  :", s[:5])
print("ilk 5 sigma (svd)  :", sr[:5])
print(f"sigma_100/sigma_1 = {s[99] / s[0]:.4e}  sqrt(u) = {np.sqrt(np.finfo(float).eps / 2):.4e}"
      f"  -> {'güvenli' if s[99] / s[0] > np.sqrt(np.finfo(float).eps / 2) else 'GÜVENSİZ'}")
print(f"max göreli sigma farkı (k<=100): {fark_s.max():.3e}  eşik 1e-10 -> {'GEÇTİ' if fark_s.max() < 1e-10 else 'KALDI'}")
print(f"max açı v (rad): {aci_v.max():.3e}   max açı u (rad): {aci_u.max():.3e}"
      f"   eşik 1e-6 -> {'GEÇTİ' if max(aci_u.max(), aci_v.max()) < 1e-6 else 'KALDI'}")
j_kotu = int(np.argmax(aci_v))
print(f"en büyük açı bileşeni j={j_kotu + 1}: (sigma_j/sigma_(j-1))^2 = {(sr[j_kotu] / sr[j_kotu - 1])**2:.5f}"
      f"  (sigma_(j+1)/sigma_j)^2 = {(sr[j_kotu + 1] / sr[j_kotu])**2:.5f}"
      f"  açı v_(j-1) = {aci_v[j_kotu - 1]:.2e}")
for j in [0, 1, 9, 49, 99]:
    print(f"  j={j + 1:3d}: sigma={s[j]:.6f}  göreli fark={fark_s[j]:.1e}  açı v={aci_v[j]:.1e}  açı u={aci_u[j]:.1e}")
ham_uv = np.sum(U[:, :3] * Ur[:, :3], axis=0)
print("işaret hizalamadan önce u_j^T u_j(svd), j=1..3:", np.round(ham_uv, 6))
print(f"diklik: max|V^T V - I| = {dik_kaybi(V):.2e}  max|U^T U - I| = {dik_kaybi(U):.2e}")

# ---------------------------------------------------------------- 4
print("\n=== 4. Yakınsama hızı: vektör ve tekil değer hatası ===")
for j in [0, 1]:                               # j=0: ilk bileşen; j=1: ikinci (deflasyondan sonra)
    Aj = gri - yeniden_kur(Ur, sr, Vr, j)      # tam deflasyon (referans vektörlerle)
    rho = (sr[j + 1] / sr[j]) ** 2
    iz = []
    guc_tekil(Aj, np.random.default_rng(TOHUM), izle=iz)
    iz = np.array(iz)
    aci = np.array([aci_kucuk(x[:, None], Vr[:, j:j + 1])[0] for x in iz])
    sig_hata = np.array([abs(np.linalg.norm(Aj @ x) - sr[j]) / sr[j] for x in iz])
    print(f"bileşen {j + 1}: rho=(sigma{j + 2}/sigma{j + 1})^2={rho:.5f}  rho^2={rho**2:.5f}  toplam adım={len(iz)}")
    adimlar_goster = [1, 2, 3, 4, 5, 6] if j == 0 else [25, 50, 75, 100, 125, 150]
    for t in adimlar_goster:
        print(f"  t={t:3d}: açı={aci[t - 1]:.3e}  sigma göreli hata={sig_hata[t - 1]:.3e}")
    a, b = (2, 5) if j == 0 else (50, 100)
    print(f"  adım başına küçülme (t={a}..{b}): açı {(aci[b - 1] / aci[a - 1]) ** (1 / (b - a)):.5f}"
          f"  sigma hatası {(sig_hata[b - 1] / sig_hata[a - 1]) ** (1 / (b - a)):.5f}")

# ---------------------------------------------------------------- 5
print("\n=== 5. Durma ölçütü: adım sayısı ve sigma_(j+1)/sigma_j ===")
rho_j = (sr[1:K_MAX + 1] / sr[:K_MAX]) ** 2
tahmin = np.log(TOL / (1 - rho_j)) / np.log(rho_j)        # theta_0 = 1 varsayımıyla
print(" j   sigma_(j+1)/sigma_j   rho      ölçülen adım   tahmin ln(tol/(1-rho))/ln(rho)")
for j in [1, 2, 5, 10, 20, 50, 100]:
    print(f"{j:3d}   {sr[j] / sr[j - 1]:.5f}             {rho_j[j - 1]:.5f}  {adimlar[j - 1]:6d}"
          f"         {tahmin[j - 1]:8.1f}")
jm = int(np.argmax(adimlar))
print(f"en çok adım: j={jm + 1}, {adimlar[jm]} adım, rho={rho_j[jm]:.5f}")
print(f"korelasyon(log ölçülen, log tahmin) = {np.corrcoef(np.log(adimlar), np.log(tahmin))[0, 1]:.4f}")
print(f"toplam adım (100 bileşen): {adimlar.sum()}")

fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.scatter(rho_j, adimlar, s=14, label="ölçülen (100 bileşen)")
r_ek = np.linspace(rho_j.min() * 0.9, 0.9999, 400)
ax.plot(r_ek, np.log(TOL / (1 - r_ek)) / np.log(r_ek), color="C1",
        label=r"tahmin $\ln(\mathrm{tol}/(1-\rho))\,/\,\ln\rho$")
ax.set_xlabel(r"$\rho = (\sigma_{j+1}/\sigma_j)^2$")
ax.set_ylabel("adım sayısı")
ax.set_yscale("log")
ax.legend()
ax.set_title("Durma eşiği 1e-10 için adım sayısı")
fig.tight_layout()
fig.savefig(CIKTI / "0005_adim_oran.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------- 6
print("\n=== 6. Deflasyonda hata birikimi (k=50) ===")
k6 = 50
for tol in [1e-4, 1e-10]:
    U6, s6, V6, a6, _ = guc_svd(gri, k6, tol=tol)
    f6 = np.abs(s6 - sr[:k6]) / sr[:k6]
    print(f"tol={tol:.0e}: toplam adım={a6.sum()}")
    print("  j          :", "  ".join(f"{j:8d}" for j in [1, 2, 5, 10, 20, 30, 40, 50]))
    print("  sigma hata :", "  ".join(f"{f6[j - 1]:.2e}" for j in [1, 2, 5, 10, 20, 30, 40, 50]))
    print(f"  max|V^T V - I|={dik_kaybi(V6):.2e}  max|U^T U - I|={dik_kaybi(U6):.2e}"
          f"  max açı v={aci_kucuk(V6, Vr[:, :k6]).max():.2e} rad")
    if tol == 1e-4:
        f6_isaretli = (s6 - sr[:k6]) / sr[:k6]
# kendi yakınsama hatası: aynı tol, aynı başlangıç vektörleri, referans v'lerle tam deflasyon
rng6 = np.random.default_rng(TOHUM)          # guc_svd ile aynı sırada çekilir
kendi6 = np.zeros(k6)
for j in range(k6):
    Aj = gri - yeniden_kur(Ur, sr, Vr, j)
    kendi6[j] = (guc_tekil(Aj, rng6, tol=1e-4)[0] - sr[j]) / sr[j]
J6 = [1, 2, 5, 10, 20, 30, 40, 50]
print("tol=1e-04 ayrışım, işaretli göreli hata (sigma~ - sigma)/sigma:")
print("  j          :", "  ".join(f"{j:9d}" for j in J6))
print("  ölçülen    :", "  ".join(f"{f6_isaretli[j - 1]:+.2e}" for j in J6))
print("  kendi      :", "  ".join(f"{kendi6[j - 1]:+.2e}" for j in J6), " (tam deflasyon)")
print("  birikim    :", "  ".join(f"{f6_isaretli[j - 1] - kendi6[j - 1]:+.2e}" for j in J6), " (ölçülen - kendi)")
# iki bileşenli formül: sigma2'nin karesinin göreli hatası (sigma1^2/sigma2^2 - 1) sin^2(theta)
theta = 1e-3
v_bozuk = np.cos(theta) * Vr[:, 0] + np.sin(theta) * Vr[:, 1]
A2b = gri @ (np.eye(n) - np.outer(v_bozuk, v_bozuk))       # A(I - v v^T) = A - (A v) v^T
s2b = np.linalg.svd(A2b, compute_uv=False)[0]
s1b = np.linalg.norm(gri @ v_bozuk)
print(f"theta=1e-3 ile bozuk v1: sigma2^2 göreli hata ölçülen={(s2b**2 - sr[1]**2) / sr[1]**2:.4e}"
      f"  formül={(sr[0]**2 / sr[1]**2 - 1) * np.sin(theta)**2:.4e}")
u1b = gri @ v_bozuk / s1b                  # deflasyonda kullanılan u1
_, _, Vt2b = np.linalg.svd(A2b)            # A2'nin en büyük sağ tekil vektörü (tam güç yakınsaması)
u2b = A2b @ Vt2b[0] / s2b
print(f"  |u1^T u2| ölçülen={abs(u1b @ u2b):.4e}"
      f"  formül sin*cos*(s1^2-s2^2)/(s1~ s2~)={np.sin(theta) * np.cos(theta) * (sr[0]**2 - sr[1]**2) / (s1b * s2b):.4e}")

# ---------------------------------------------------------------- 7
print("\n=== 7. Yeniden dikleştirme (k=10) ===")
k7 = 10
yollar = [("deflasyon, dikleştirme yok", True, None),
          ("deflasyon + her adım dikleştirme", True, "her_adim"),
          ("deflasyonsuz, yalnız başlangıçta dik", False, "baslangic"),
          ("deflasyonsuz, her adım dikleştirme", False, "her_adim")]
for ad, defl, dk in yollar:
    U7, s7, V7, a7, z7 = guc_svd(gri, k7, deflasyon=defl, dikles=dk)
    f7 = np.abs(s7 - sr[:k7]) / sr[:k7]
    print(f"{ad:38s}: max sigma hata={f7.max():.2e}  max açı v={aci_kucuk(V7, Vr[:, :k7]).max():.2e} rad"
          f"  max|V^T V-I|={dik_kaybi(V7):.2e}  adım={a7.sum()}  süre={z7[-1]:.3f} s")
    if dk == "baslangic":
        print("   bulunan sigma'lar:", " ".join(f"{x:.3f}" for x in s7))
        print("   gerçek          :", " ".join(f"{x:.3f}" for x in sr[:k7]))
eps64 = np.finfo(float).eps / 2
print(f"tahmin: v1 bileşeni u={eps64:.2e}'den 1'e (sigma1/sigma2)^2={(sr[0] / sr[1])**2:.2f} kat/adım ile"
      f" {np.log(1 / eps64) / (2 * np.log(sr[0] / sr[1])):.1f} adımda büyür")

# ---------------------------------------------------------------- 8
print("\n=== 8. Göreli Frobenius hatası ve Eckart-Young (çıktı 1) ===")
normF = np.linalg.norm(gri)
k_ekseni = np.arange(1, K_MAX + 1)
olculen = np.array([np.linalg.norm(gri - yeniden_kur(U, s, V, k)) / normF for k in k_ekseni])
kuram = np.array([np.sqrt(np.sum(sr[k:] ** 2)) / normF for k in k_ekseni])
kendi = np.sqrt(np.clip(1 - np.cumsum(s ** 2) / normF ** 2, 0, None))   # yalnız ilk k sigma ile
print(f"||A||_F = {normF:.6f}   sqrt(sum sigma^2) = {np.sqrt(np.sum(sr**2)):.6f}")
print(f"max |ölçülen - kuram| = {np.abs(olculen - kuram).max():.2e}  eşik 1e-8 -> "
      f"{'GEÇTİ' if np.abs(olculen - kuram).max() < 1e-8 else 'KALDI'}")
print(f"max |ölçülen - sqrt(1 - sum_(i<=k) sigma_i^2/||A||_F^2)| = {np.abs(olculen - kendi).max():.2e}")
for k in K_LISTE:
    print(f"  k={k:3d}: ölçülen={olculen[k - 1]:.6f}  kuram={kuram[k - 1]:.6f}")

fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.plot(k_ekseni, kuram, color="C1", lw=2,
        label=r"Eckart-Young: $\sqrt{\sum_{i>k}\sigma_i^2}\,/\,\Vert A\Vert_F$")
ax.plot(k_ekseni, olculen, "o", ms=3, color="C0",
        label=r"ölçülen $\Vert A - A_k\Vert_F\,/\,\Vert A\Vert_F$ (güç yinelemesi)")
ax.set_xlabel("k")
ax.set_ylabel("göreli Frobenius hatası")
ax.set_yscale("log")
ax.legend()
ax.set_title("Gri görüntü, 600×512")
fig.tight_layout()
fig.savefig(CIKTI / "0005_frobenius.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------- 9
print("\n=== 9. Sıkıştırma oranı ve PSNR (çıktı 2) ===")
kanallar = []
t0 = time.perf_counter()
for c in range(3):                             # kanal başına SVD
    kanallar.append(guc_svd(renkli[:, :, c], K_MAX)[:3])
sure_renkli = time.perf_counter() - t0
print(f"renkli: 3 kanal x 100 bileşen, süre {sure_renkli:.2f} s")
satirlar = []
for k in K_LISTE:
    gri_k = yeniden_kur(U, s, V, k)
    renkli_k = np.stack([yeniden_kur(*kanallar[c], k) for c in range(3)], axis=2)
    p_gri = psnr(gri, gri_k)
    p_formul = 10 * np.log10(m * n / np.sum(sr[k:] ** 2))
    p_renkli = psnr(renkli, renkli_k)
    p_kirp = psnr(renkli, np.clip(renkli_k, 0, 1))
    satirlar.append((k, oran(k, m, n), p_gri, p_formul, p_renkli, p_kirp))
basliklar = "| k | saklanan sayı k(m+n+1) | oran k(m+n+1)/(mn) | PSNR gri (dB) | PSNR gri formül (dB) | PSNR renkli (dB) | PSNR renkli, [0,1]'e kırpılmış (dB) |"
cizgi = "|---|---|---|---|---|---|---|"
tablo2 = [basliklar, cizgi] + [
    f"| {k} | {k * (m + n + 1)} | {r:.4f} | {pg:.2f} | {pf:.2f} | {pr:.2f} | {pk:.2f} |"
    for k, r, pg, pf, pr, pk in satirlar]
print("\n".join(tablo2))
print(f"başa baş noktası: k < mn/(m+n+1) = {m * n / (m + n + 1):.1f}")

fig, eks = plt.subplots(1, 5, figsize=(12, 3.2))
eks[0].imshow(gri, cmap="gray", vmin=0, vmax=1)
eks[0].set_title("özgün")
for e, k in zip(eks[1:], [5, 20, 50, 100]):
    e.imshow(np.clip(yeniden_kur(U, s, V, k), 0, 1), cmap="gray", vmin=0, vmax=1)
    e.set_title(f"k={k}, {psnr(gri, yeniden_kur(U, s, V, k)):.1f} dB")
for e in eks:
    e.axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0005_gri.png", dpi=100)
plt.close(fig)

fig, eks = plt.subplots(1, 4, figsize=(10, 3.2))
eks[0].imshow(renkli)
eks[0].set_title("özgün")
for e, k in zip(eks[1:], [5, 20, 50]):
    rk = np.stack([yeniden_kur(*kanallar[c], k) for c in range(3)], axis=2)
    e.imshow(np.clip(rk, 0, 1))
    e.set_title(f"k={k}, {psnr(renkli, rk):.1f} dB")
for e in eks:
    e.axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0005_renkli.png", dpi=100)
plt.close(fig)

# ---------------------------------------------------------------- 10
print("\n=== 10. Çalışma süresi (çıktı 4) ===")
olcum = []
for _ in range(5):
    t0 = time.perf_counter()
    np.linalg.svd(gri, full_matrices=False)
    olcum.append(time.perf_counter() - t0)
t_svd = float(np.median(olcum))
_, _, _, adim10, sure10 = guc_svd(gri, K_MAX)            # süreyi ayrı bir çalıştırmayla ölç
tablo4 = ["| k | güç yinelemesi, birikimli (s) | toplam adım | np.linalg.svd, ince (s) | oran |",
          "|---|---|---|---|---|"]
for k in K_LISTE:
    tablo4.append(f"| {k} | {sure10[k - 1]:.3f} | {adim10[:k].sum()} | {t_svd:.3f} | {sure10[k - 1] / t_svd:.1f} |")
print("\n".join(tablo4))
print(f"adım başına ortalama süre: {sure10[-1] / adim10.sum() * 1e6:.1f} mikrosaniye")

(CIKTI / "0005_tablo.md").write_text(
    "# Ders 0005 sonuçları\n\nGörüntü: grace_hopper.jpg (Matplotlib örnek verisi), "
    f"{m}x{n}, [0, 1] ölçek.\n\n## Sıkıştırma oranı ve PSNR\n\n" + "\n".join(tablo2)
    + "\n\n## Çalışma süresi\n\n" + "\n".join(tablo4) + "\n", encoding="utf-8")
print("\nyazıldı: 0005_adim_oran.png, 0005_frobenius.png, 0005_gri.png, 0005_renkli.png, 0005_tablo.md")
