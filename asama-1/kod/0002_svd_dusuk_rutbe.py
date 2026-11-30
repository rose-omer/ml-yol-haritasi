"""Ders 0002 — Özayrışım, SVD ve düşük rütbe yaklaşımı.

Bölümler:
  1. Elle örnek: S = A^T A özayrışımı, A'nın SVD'si, rütbe-1 yaklaşım, sözde ters
  2. Spektral teorem ve pozitif yarı tanımlılık (rastgele matrisle)
  3. Rayleigh bölümü: en büyük değer lambda_max
  4. Güç yinelemesi: özvektör hatası |l2/l1|^t, özdeğer hatası |l2/l1|^(2t)
  5. SVD'yi A^T A özayrışımından kurmak
  6. Eckart-Young-Mirsky: kesik SVD hatası formülle
  7. Sözde ters ve en küçük normlu çözüm (np.linalg.lstsq ile)
  8. Düşük rütbe parametreleme: Delta W = B A
Yalnız CPU, birkaç saniye. Tohum sabit.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=6, suppress=True)


def goreli(a, b):
    """Göreli hata ||a - b|| / ||b|| (Frobenius ya da vektör 2-normu)."""
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def isaret_hizala(X, Y):
    """X'in her sütununu, Y'nin aynı sütunuyla iç çarpımı pozitif olacak biçimde -1 ile çarp."""
    s = np.sign(np.sum(X * Y, axis=0))
    s[s == 0] = 1
    return X * s


def svd_ata(A):
    """SVD'yi A^T A özayrışımından kurar (ders, Bölüm 5). Döndürür: U (m x m), s (r), V (n x n)."""
    m, n = A.shape
    lam, V = np.linalg.eigh(A.T @ A)          # artan sırada özdeğerler
    sira = np.argsort(lam)[::-1]              # büyükten küçüğe diz
    lam, V = lam[sira], V[:, sira]
    lam = np.clip(lam, 0.0, None)             # yuvarlama ile çıkan -1e-16'yı sıfırla
    r = int(np.sum(lam > lam[0] * max(m, n) * np.finfo(float).eps))   # sayısal rütbe
    s = np.sqrt(lam[:r])                      # sigma_i = sqrt(lambda_i)
    Ur = A @ V[:, :r] / s                     # u_i = A v_i / sigma_i (her sütun ayrı bölünür)
    # U'yu R^m'nin dik birim tabanına tamamla: [Ur, rastgele] matrisine QR uygula
    Q, _ = np.linalg.qr(np.hstack([Ur, rng.normal(size=(m, m - r))]))
    U = np.hstack([Ur, Q[:, r:]])             # Q'nun son m-r sütunu Ur'ye diktir
    return U, s, V


def guc_yinelemesi(S, x0, adim):
    """x_{t+1} = S x_t / ||S x_t||. Her adımda x_t ve Rayleigh bölümünü kaydeder."""
    x = x0 / np.linalg.norm(x0)
    xs, rs = [x], [x @ S @ x]
    for _ in range(adim):
        y = S @ x
        x = y / np.linalg.norm(y)
        xs.append(x)
        rs.append(x @ S @ x)                  # ||x|| = 1 olduğundan payda 1
    return np.array(xs), np.array(rs)


# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek ===")
A = np.array([[1.0, 1.0],
              [0.0, 1.0],
              [1.0, 0.0]])
S = A.T @ A
print("S = A^T A =\n", S)
lam, P = np.linalg.eigh(S)
print("eigh özdeğerleri (artan):", lam)
print("özvektörler (sütun):\n", P)

U, s, Vt = np.linalg.svd(A)                   # tam SVD; Vt = V^T
print("tekil değerler:", s, " beklenen:", np.sqrt([3.0, 1.0]))
U_el = np.column_stack([np.array([2, 1, 1]) / np.sqrt(6),
                        np.array([0, -1, 1]) / np.sqrt(2),
                        np.array([1, -1, -1]) / np.sqrt(3)])
V_el = np.column_stack([np.array([1, 1]) / np.sqrt(2),
                        np.array([1, -1]) / np.sqrt(2)])
print("U farkı (işaret hizalı):", np.abs(isaret_hizala(U, U_el) - U_el).max())
print("V farkı (işaret hizalı):", np.abs(isaret_hizala(Vt.T, V_el) - V_el).max())
A1 = s[0] * np.outer(U[:, 0], Vt[0])
print("A_1 =\n", A1)
print("||A - A_1||_F =", np.linalg.norm(A - A1), " ||A - A_1||_2 =", np.linalg.norm(A - A1, 2))
print("A^+ =\n", np.linalg.pinv(A))
M = A.T                                       # 2 x 3, eksik belirli sistem M x = b
b = np.array([1.0, 2.0])
x_min = np.linalg.pinv(M) @ b
print("M x = b için en küçük normlu x =", x_min, " ||x||^2 =", x_min @ x_min)
for t in [1.0, -0.5]:
    x_t = x_min + t * np.array([1.0, -1.0, -1.0])
    print(f"  t={t:+.1f}: x={x_t}  M x={M @ x_t}  ||x||^2={x_t @ x_t:.4f}  (2+3t^2={2 + 3 * t * t:.4f})")

# ---------------------------------------------------------------- 2
print("\n=== 2. Spektral teorem ve pozitif yarı tanımlılık ===")
G = rng.normal(size=(6, 6))
Ssim = (G + G.T) / 2                          # rastgele simetrik matris
lam, P = np.linalg.eigh(Ssim)
print("özdeğerler:", lam)
print("||P^T P - I||_max =", np.abs(P.T @ P - np.eye(6)).max())
print("göreli hata ||S - P D P^T|| / ||S|| =", goreli(P @ np.diag(lam) @ P.T, Ssim))
X = rng.normal(size=(5, 8))                   # N=5 < D=8: X^T X rütbesi en çok 5
ev = np.linalg.eigvalsh(X.T @ X)
print("X^T X özdeğerleri:", ev)
print("en küçük özdeğer >= -1e-12 ?", ev.min() >= -1e-12, " | 1e-10'dan büyük özdeğer sayısı (rütbe):", int(np.sum(ev > 1e-10)))

# ---------------------------------------------------------------- 3
print("\n=== 3. Rayleigh bölümü ===")
xs = rng.normal(size=(100000, 6))
R = np.einsum("ij,jk,ik->i", xs, Ssim, xs) / np.einsum("ij,ij->i", xs, xs)
print(f"100000 rastgele x: max R = {R.max():.6f}  min R = {R.min():.6f}")
print(f"lambda_max = {lam[-1]:.6f}  lambda_min = {lam[0]:.6f}")
p1 = P[:, -1]
print(f"R(p1) - lambda_max = {p1 @ Ssim @ p1 - lam[-1]:.2e}")

# ---------------------------------------------------------------- 4
print("\n=== 4. Güç yinelemesi ===")
# elle örnek: S = [[2,1],[1,2]], x0 = (1,0)
xs2, rs2 = guc_yinelemesi(A.T @ A, np.array([1.0, 0.0]), 3)
for t in range(4):
    print(f"t={t}: x={xs2[t]}  R={rs2[t]:.6f}  3-R={3 - rs2[t]:.6f}  2/(9^t+1)={2 / (9 ** t + 1):.6f}")

n = 50
Q, _ = np.linalg.qr(rng.normal(size=(n, n)))   # rastgele dik matris
oz = np.concatenate([[10.0, 8.0], rng.uniform(-6, 6, size=n - 2)])   # |l2/l1| = 0.8
Sb = Q @ np.diag(oz) @ Q.T
x0 = rng.normal(size=n)
T = 120
xs4, rs4 = guc_yinelemesi(Sb, x0, T)
lam_np, P_np = np.linalg.eigh(Sb)
p1 = P_np[:, -1]                               # en büyük özdeğerin özvektörü
cos_ = xs4 @ p1                                            # her adımda x_t . p1
sin_aci = np.linalg.norm(xs4 - np.outer(cos_, p1), axis=1) # sin(açı) = ||x - (x.p1) p1||; 1-cos^2 yolu 1e-8'de takılır
oz_hata = np.abs(rs4 - lam_np[-1])                         # özdeğer hatası
t_ = np.arange(T + 1)
bolge = (t_ >= 10) & (t_ <= 60)               # yuvarlama tabanına inmeden önce eğim ölç
egim_v = np.exp(np.polyfit(t_[bolge], np.log(sin_aci[bolge]), 1)[0])
egim_l = np.exp(np.polyfit(t_[bolge], np.log(oz_hata[bolge]), 1)[0])
print(f"lambda_1 (eigh) = {lam_np[-1]:.12f}, lambda_2 = {lam_np[-2]:.6f}, oran = {lam_np[-2] / lam_np[-1]:.4f}")
print(f"ölçülen adım başına küçülme: vektör {egim_v:.4f} (kuram 0.8), özdeğer {egim_l:.4f} (kuram 0.64)")
for t in [10, 30, 60, 120]:
    print(f"t={t:3d}: sin(açı)={sin_aci[t]:.3e}  |R-lambda_1|={oz_hata[t]:.3e}")
print(f"t=120: özdeğer göreli hata {oz_hata[T] / lam_np[-1]:.2e} < 1e-10 ? {oz_hata[T] / lam_np[-1] < 1e-10}")
print(f"t=120: özvektör sin(açı) {sin_aci[T]:.2e} < 1e-6 ? {sin_aci[T] < 1e-6}")

fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=120)
pozitif = lambda h: np.where(h > 0, h, np.nan)            # tam 0 olan noktayı log eksende çizme
ax.semilogy(t_, pozitif(sin_aci), label="özvektör hatası sin(açı)")
ax.semilogy(t_, pozitif(oz_hata), label="özdeğer hatası |R - λ1|")
ax.semilogy(t_, sin_aci[10] * 0.8 ** (t_ - 10), "--", lw=1, color="gray", label=r"$0{,}8^t$ eğimi")
ax.semilogy(t_, oz_hata[10] * 0.64 ** (t_ - 10), ":", lw=1.2, color="gray", label=r"$0{,}64^t$ eğimi")
ax.set_xlabel("adım t")
ax.set_ylabel("hata (log)")
ax.set_ylim(1e-17, 1e2)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0002_guc_yinelemesi.png")
plt.close(fig)

# ---------------------------------------------------------------- 5
print("\n=== 5. SVD'yi A^T A'dan kurmak ===")
A5 = rng.normal(size=(6, 4))
U5, s5, V5 = svd_ata(A5)
Sig = np.zeros((6, 4))
Sig[:4, :4] = np.diag(s5)
print("kendi sigma:", s5)
print("numpy sigma:", np.linalg.svd(A5, compute_uv=False))
print("sigma göreli hata:", goreli(s5, np.linalg.svd(A5, compute_uv=False)))
print("||U^T U - I||_max =", np.abs(U5.T @ U5 - np.eye(6)).max(), " ||V^T V - I||_max =", np.abs(V5.T @ V5 - np.eye(4)).max())
print("göreli hata ||A - U Sigma V^T|| / ||A|| =", goreli(U5 @ Sig @ V5.T, A5))
# rütbesi düşük örnek: 5 x 4, rütbe 2
A5b = rng.normal(size=(5, 2)) @ rng.normal(size=(2, 4))
U5b, s5b, V5b = svd_ata(A5b)
print("rütbe-2 örnek: bulunan r =", len(s5b), " ||A v_3||, ||A v_4|| =", np.linalg.norm(A5b @ V5b[:, 2]), np.linalg.norm(A5b @ V5b[:, 3]))
print("||A^T u_3..u_5||_max =", np.abs(A5b.T @ U5b[:, 2:]).max())

# ---------------------------------------------------------------- 6
print("\n=== 6. Eckart-Young-Mirsky ===")
m6, n6 = 200, 100
Ua, _ = np.linalg.qr(rng.normal(size=(m6, n6)))
Va, _ = np.linalg.qr(rng.normal(size=(n6, n6)))
sig = 10.0 * 0.9 ** np.arange(n6)              # azalan tekil değerler
A6 = Ua @ np.diag(sig) @ Va.T
U6, s6, Vt6 = np.linalg.svd(A6, full_matrices=False)   # ince SVD
print("şekiller (ince SVD):", U6.shape, s6.shape, Vt6.shape)
en_kotu = 0.0
for k in [1, 5, 10, 20, 50]:
    Ak = U6[:, :k] @ np.diag(s6[:k]) @ Vt6[:k]          # kesik SVD
    h2 = np.linalg.norm(A6 - Ak, 2)
    hF = np.linalg.norm(A6 - Ak, "fro")
    f2, fF = s6[k], np.sqrt(np.sum(s6[k:] ** 2))
    g = max(abs(h2 - f2) / f2, abs(hF - fF) / fF)
    en_kotu = max(en_kotu, g)
    print(f"k={k:2d}: ||A-A_k||_2={h2:.8f} sigma_(k+1)={f2:.8f} | ||A-A_k||_F={hF:.8f} formül={fF:.8f} | göreli fark={g:.1e}")
print(f"en büyük göreli fark {en_kotu:.1e} < 1e-10 ? {en_kotu < 1e-10}")
# rakip rütbe-10 matrisler: rastgele B = (rastgele m x 10)(rastgele 10 x n) ile A'ya en yakın iz düşüm
k = 10
Ak = U6[:, :k] @ np.diag(s6[:k]) @ Vt6[:k]
best = np.linalg.norm(A6 - Ak, "fro")
rakip = []
for _ in range(200):
    Qr, _ = np.linalg.qr(rng.normal(size=(m6, k)))      # rastgele k boyutlu sütun uzayı
    B = Qr @ (Qr.T @ A6)                                 # o uzayda A'ya en yakın matris (rütbe <= k)
    rakip.append(np.linalg.norm(A6 - B, "fro"))
Qr, _ = np.linalg.qr(U6[:, :k] + 0.01 * rng.normal(size=(m6, k)))   # en iyiye çok yakın bir uzay
yakin = np.linalg.norm(A6 - Qr @ (Qr.T @ A6), "fro")
print(f"k=10: kesik SVD hatası {best:.6f} | 200 rastgele rütbe-10 rakibin en iyisi {min(rakip):.6f} | U_k'ya yakın rakip {yakin:.6f}")

fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=120)
kk = np.arange(0, n6)
hata_F = np.array([np.sqrt(np.sum(s6[k:] ** 2)) for k in kk])
ax.semilogy(kk + 1, s6, "o", ms=2.5, label=r"$\sigma_i$ (i = 1..100)")
ax.semilogy(kk, hata_F, label=r"Frobenius hata $\sqrt{\sum_{i>k}\sigma_i^2}$")
ax.semilogy(kk[:-1], s6[1:], "--", label=r"spektral hata $\sigma_{k+1}$")
ax.set_xlabel("i  ya da  k")
ax.set_ylabel("değer (log)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0002_eckart_young.png")
plt.close(fig)

# ---------------------------------------------------------------- 7
print("\n=== 7. Sözde ters ve en küçük normlu çözüm ===")
A7 = rng.normal(size=(5, 3)) @ rng.normal(size=(3, 8))   # 5 x 8, rütbe 3
b7 = rng.normal(size=5)                                    # b genelde A7'nin sütun uzayında değil
U7, s7, Vt7 = np.linalg.svd(A7)                            # tam SVD
r7 = int(np.sum(s7 > s7[0] * max(A7.shape) * np.finfo(float).eps))
print("tekil değerler:", s7, " sayısal rütbe:", r7)
Sp = np.zeros((8, 5))
Sp[:r7, :r7] = np.diag(1 / s7[:r7])                        # Sigma^+: sıfır olmayanları ters çevir, devrik şekil
A7p = Vt7.T @ Sp @ U7.T                                    # A^+ = V Sigma^+ U^T
x_svd = A7p @ b7
x_pinv = np.linalg.pinv(A7) @ b7
x_lst = np.linalg.lstsq(A7, b7, rcond=None)[0]
print(f"göreli fark: kendi A^+ b - lstsq {goreli(x_svd, x_lst):.1e}, pinv - lstsq {goreli(x_pinv, x_lst):.1e}  (< 1e-10 ? {max(goreli(x_svd, x_lst), goreli(x_pinv, x_lst)) < 1e-10})")
z = Vt7[r7:].T @ rng.normal(size=8 - r7)                   # sıfır uzayından bir vektör
x_baska = x_lst + z
print(f"kalıntı ||Ax-b||: en küçük normlu {np.linalg.norm(A7 @ x_lst - b7):.10f}, başka çözüm {np.linalg.norm(A7 @ x_baska - b7):.10f}")
print(f"norm ||x||: en küçük normlu {np.linalg.norm(x_lst):.6f}, başka çözüm {np.linalg.norm(x_baska):.6f}")
print(f"x satır uzayında mı? sıfır uzayı bileşeni ||V_0^T x|| = {np.linalg.norm(Vt7[r7:] @ x_lst):.1e}")
c = U7.T @ b7
print(f"kalan kalıntı^2 = sum_(i>r) c_i^2 = {np.sum(c[r7:] ** 2):.10f}  ölçülen = {np.linalg.norm(A7 @ x_lst - b7) ** 2:.10f}")
p = [np.abs(A7 @ A7p @ A7 - A7).max(), np.abs(A7p @ A7 @ A7p - A7p).max(),
     np.abs(A7 @ A7p - (A7 @ A7p).T).max(), np.abs(A7p @ A7 - (A7p @ A7).T).max()]
print("Penrose koşulları I-IV en büyük sapma:", ["%.1e" % v for v in p])

# ---------------------------------------------------------------- 8
print("\n=== 8. Düşük rütbe parametreleme Delta W = B A ===")
for m, n, r in [(4096, 4096, 8), (4096, 4096, 64), (768, 3072, 16)]:
    tam, dus = m * n, r * (m + n)
    print(f"m={m}, n={n}, r={r}: tam {tam:,} | B A {dus:,} | oran {dus / tam:.4%}")
B = rng.normal(size=(64, 4))
Al = rng.normal(size=(4, 48))
print("rank(B A) =", np.linalg.matrix_rank(B @ Al), " (r = 4, şekil", (B @ Al).shape, ")")
x = rng.normal(size=48)
print("(B A) x ile B (A x) göreli fark:", f"{goreli(B @ (Al @ x), (B @ Al) @ x):.1e}")
print("\nPNG:", (CIKTI / "0002_guc_yinelemesi.png").name, (CIKTI / "0002_eckart_young.png").name)
