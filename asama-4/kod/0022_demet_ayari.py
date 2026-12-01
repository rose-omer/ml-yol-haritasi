"""Ders 0022 — Demet ayarı ve seyrek çözüm.

Bölümler:
  1. Elle örnek: 1B oyuncak demet ayarı (2 kamera, 3 nokta), Schur adımı, ayar serbestliği,
     LM adımı, izdüşüm Jacobian'ı ve sağlam ağırlıklar
  2. Dönme parametreleştirmesi: yerel artım, 9 serbest eleman, kuaterniyon (tek kamera pozu)
  3. Sentetik sahne: 10 kamera, 500 nokta; analitik Jacobian'ın sonlu farkla denetimi
  4. Ayar serbestliği: J^T J'nin 7 sıfır özdeğeri; ilk kamera + bir öteleme bileşeni sabit
  5. Kendi LM'imiz (Schur ile) ve GN; SciPy least_squares (jac_sparsity) ile karşılaştırma
  6. Seyreklik deseni çizimi (J, ok başı J^T J, indirgenmiş kamera sistemi)
  7. Schur tümleyenli ve tümleyensiz çözüm: eşitlik ve süre; nokta sayısıyla büyüme
  8. Sağlam kayıp: %5 aykırı gözlemde en küçük kareler, Huber, Cauchy (IRLS) ve SciPy loss
  9. İlk değerin önemi: başlangıç gürültüsüne göre yakınsama oranı
Bu derste kamera karesi yerine sentetik sahne kullanılır (gerçek değer bilinir).
Yalnız CPU, bu makinede yaklaşık 2-4 dakika (çoğu seyreklik verilmeyen SciPy). Tohum sabit.
"""
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)


def baslik(s):
    print(f"\n=== {s} ===")


def esik(ad, deger, sinir, kucuk=True):
    """Doğrulama satırı: değer sınırın altında (ya da üstünde) mı?"""
    gecti = deger < sinir if kucuk else deger > sinir
    isaret = "<" if kucuk else ">"
    print(f"  [{'GEÇTİ' if gecti else 'KALDI'}] {ad}: {deger:.3g} {isaret} {sinir:g}")


def sure_olc(f, tekrar=5, isinma=1):
    """Isınma + tekrar; medyan süre (ms)."""
    for _ in range(isinma):
        f()
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t))


# ---------------------------------------------------------------- dönme araçları (SZ §2.1.4)
def sapka(v):
    """[v]x: çapraz çarpım matrisi (SZ (2.32)). v: (..., 3) -> (..., 3, 3)."""
    v = np.asarray(v, float)
    O = np.zeros(v.shape[:-1] + (3, 3))
    O[..., 0, 1], O[..., 0, 2] = -v[..., 2], v[..., 1]
    O[..., 1, 0], O[..., 1, 2] = v[..., 2], -v[..., 0]
    O[..., 2, 0], O[..., 2, 1] = -v[..., 1], v[..., 0]
    return O


def exp_so3(w):
    """Eksen-açı vektörü w = θ k̂ -> R (Rodrigues, SZ (2.34))."""
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + sapka(w)                   # SZ (2.35): küçük açı
    Kh = sapka(w / th)
    return np.eye(3) + np.sin(th) * Kh + (1 - np.cos(th)) * Kh @ Kh


def log_so3(R):
    """R -> eksen-açı vektörü (OpenCV Rodrigues ile)."""
    return cv2.Rodrigues(np.ascontiguousarray(R))[0].ravel()


def aci_derece(Ra, Rb):
    """İki dönme arasındaki açı (derece): R_a R_b^T'nin dönme açısı."""
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def quat_R(q):
    """Birim kuaterniyon q = (x, y, z, w) -> R (SZ (2.41)); q burada normalleştirilir."""
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ================================================================ 1. Elle örnek
baslik("1. Elle örnek: 1B oyuncak demet ayarı")
# Ölçüm z_ij = p_i - c_j; c_1 = 0 sabit (ayar), bilinmeyen x = (p1, p2, p3, c2): noktalar önce.
z = {(1, 1): 2.1, (1, 2): 0.9, (2, 1): 3.0, (2, 2): 2.1, (3, 1): 4.9, (3, 2): 4.0}
gozlem = sorted(z)                                    # (i, j) sırası: 11, 12, 21, 22, 31, 32


def oyuncak_r(x):
    p, c2 = x[:3], x[3]
    c = {1: 0.0, 2: c2}
    return np.array([p[i - 1] - c[j] - z[(i, j)] for i, j in gozlem])


J = np.zeros((6, 4))
for k, (i, j) in enumerate(gozlem):
    J[k, i - 1] = 1.0                                 # ∂r/∂p_i
    if j == 2:
        J[k, 3] = -1.0                                # ∂r/∂c_2
x0 = np.array([2.1, 3.0, 4.9, 0.0])
r0 = oyuncak_r(x0)
H = J.T @ J
g = J.T @ r0
print("J =\n", J)
print("r0 =", r0, " F0 = 0.5*|r0|^2 =", 0.5 * r0 @ r0)
print("H = J^T J =\n", H)
print("g = J^T r0 =", g)
# Schur: noktaları ele
Hpp, Hpc, Hcc = H[:3, :3], H[:3, 3:], H[3:, 3:]
bp, bc = -g[:3], -g[3:]
S = Hcc - Hpc.T @ np.linalg.solve(Hpp, Hpc)
bc2 = bc - Hpc.T @ np.linalg.solve(Hpp, bp)
dc = np.linalg.solve(S, bc2)
dp = np.linalg.solve(Hpp, bp - Hpc @ dc)
print("S =", S.ravel(), " b_c' =", bc2, " Δc2 =", dc, " Δp =", dp)
dtam = np.linalg.solve(H, -g)
print("tam çözüm Δ =", dtam)
x1 = x0 + dtam
r1 = oyuncak_r(x1)
print("x1 =", x1, " r1 =", r1, " F1 =", 0.5 * r1 @ r1)
esik("Schur ile tam çözüm farkı", np.abs(np.r_[dp, dc] - dtam).max(), 1e-12)
# Ayar serbestliği: c1 de serbest olsun
Jg = np.zeros((6, 5))
for k, (i, j) in enumerate(gozlem):
    Jg[k, i - 1] = 1.0
    Jg[k, 3 + j - 1] = -1.0
Hg = Jg.T @ Jg
print("c1 serbest: H·(1,1,1,1,1) =", Hg @ np.ones(5), " özdeğerler:", np.linalg.eigvalsh(Hg))
# LM adımı, λ = 1, D = diag(H)
lam = 1.0
D = np.diag(np.diag(H))
dlm = np.linalg.solve(H + lam * D, -g)
F0, Flm = 0.5 * r0 @ r0, 0.5 * oyuncak_r(x0 + dlm) @ oyuncak_r(x0 + dlm)
tahmin = 0.5 * dlm @ H @ dlm + lam * dlm @ D @ dlm
print("LM λ=1: Δ =", dlm, f" F = {Flm:.6f}  tahmin edilen azalma = {tahmin:.6f}"
      f"  gerçek azalma = {F0 - Flm:.6f}  kazanç oranı = {(F0 - Flm) / tahmin:.6f}")
# İzdüşüm Jacobian'ı: f = 100, ana nokta 0, R = I, t = 0, X = (0.5, 0.25, 5)
f0 = 100.0
Xc = np.array([0.5, 0.25, 5.0])
A = np.array([[f0 / Xc[2], 0, -f0 * Xc[0] / Xc[2] ** 2], [0, f0 / Xc[2], -f0 * Xc[1] / Xc[2] ** 2]])
print("u =", f0 * Xc[:2] / Xc[2], " ∂u/∂X_c =\n", A)
print("-[X_c]x =\n", -sapka(Xc), "\n∂u/∂ω =\n", A @ -sapka(Xc))
for s in [0.5, 3.0]:
    print(f"|r| = {s}, δ = 1: Huber ağırlığı = {min(1, 1 / s):.4f}, Cauchy ağırlığı = {1 / (1 + s * s):.4f}")


# ================================================================ ortak BA araçları
def izdusum(Rs, ts, X, K, ci, pi):
    """Her gözlem için u = π(K (R_j X_i + t_j)). Döner: uv (N,2), RX (N,3), Xc (N,3)."""
    RX = np.einsum("nab,nb->na", Rs[ci], X[pi])
    Xc = RX + ts[ci]
    uv = np.stack([K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2],
                   K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]], 1)
    return uv, RX, Xc


def jacobian_bloklari(Rs, ts, X, K, ci, pi):
    """Gözlem başına kamera bloğu B (2x6: δω, δt) ve nokta bloğu C (2x3)."""
    _, RX, Xc = izdusum(Rs, ts, X, K, ci, pi)
    iz = 1.0 / Xc[:, 2]
    A = np.zeros((len(ci), 2, 3))                     # ∂u/∂X_c
    A[:, 0, 0] = K[0, 0] * iz
    A[:, 0, 2] = -K[0, 0] * Xc[:, 0] * iz ** 2
    A[:, 1, 1] = K[1, 1] * iz
    A[:, 1, 2] = -K[1, 1] * Xc[:, 1] * iz ** 2
    B = np.concatenate([A @ -sapka(RX), A], axis=2)   # ∂X_c/∂δω = -[R X]x, ∂X_c/∂δt = I
    C = A @ Rs[ci]                                    # ∂X_c/∂X = R
    return B, C


class Problem:
    """Gözlemler, sabit iç parametre K ve ayar seçimi (sabit kamera sütunları)."""

    def __init__(self, K, ci, pi, z, m, n, sabit_kamera=0, olcek=None):
        self.K, self.ci, self.pi, self.z, self.m, self.n = K, ci, pi, z, m, n
        kol = -np.ones((m, 6), int)                   # kamera parametresi -> sütun (−1: sabit)
        k = 0
        for j in range(m):
            for a in range(6):
                if j == sabit_kamera:
                    continue
                if olcek is not None and (j, a) == olcek:
                    continue
                kol[j, a] = k
                k += 1
        self.kol, self.nc = kol, k
        self.N = 3 * n + self.nc                       # sıralama: noktalar önce, kameralar sonra

    def artik(self, Rs, ts, X):
        return (izdusum(Rs, ts, X, self.K, self.ci, self.pi)[0] - self.z).ravel()

    def seyrek_J(self, Rs, ts, X):
        """Tam seyrek Jacobian (2N_g x (3n + nc)), noktalar önce."""
        B, C = jacobian_bloklari(Rs, ts, X, self.K, self.ci, self.pi)
        Ng = len(self.ci)
        sat = np.repeat(np.arange(2 * Ng).reshape(Ng, 2, 1), 3, axis=2)
        sut = np.broadcast_to((3 * self.pi)[:, None, None] + np.arange(3), (Ng, 2, 3))
        Jp = sp.csr_matrix((C.ravel(), (sat.ravel(), sut.ravel())), shape=(2 * Ng, 3 * self.n))
        kc = self.kol[self.ci]                         # (Ng, 6)
        maske = np.broadcast_to(kc[:, None, :] >= 0, (Ng, 2, 6))
        sat6 = np.repeat(np.arange(2 * Ng).reshape(Ng, 2, 1), 6, axis=2)
        sut6 = np.broadcast_to(kc[:, None, :], (Ng, 2, 6))
        Jc = sp.csr_matrix((B[maske], (sat6[maske], sut6[maske])), shape=(2 * Ng, self.nc))
        return sp.hstack([Jp, Jc]).tocsr(), B, C

    def guncelle(self, Rs, ts, X, d):
        """Δ'yı uygula: noktalar toplanır, dönme yerel artımla R <- exp([δω]x) R."""
        X2 = X + d[:3 * self.n].reshape(-1, 3)
        dc = d[3 * self.n:]
        Rs2, ts2 = Rs.copy(), ts.copy()
        for j in range(self.m):
            v = np.where(self.kol[j] >= 0, dc[np.maximum(self.kol[j], 0)], 0.0)
            Rs2[j] = exp_so3(v[:3]) @ Rs[j]
            ts2[j] = ts[j] + v[3:]
        return Rs2, ts2, X2


def agirlik(r2, kayip, delta):
    """Radyal sağlam kayıp (Triggs (3)): ρ_δ(s) = δ² ρ(s/δ²), s = |r_ij|². Döner ρ_δ ve ρ'."""
    if kayip == "kare":
        return r2, np.ones_like(r2)
    zz = r2 / delta ** 2
    if kayip == "huber":
        rho = np.where(zz <= 1, zz, 2 * np.sqrt(zz) - 1)
        w = np.where(zz <= 1, 1.0, 1 / np.sqrt(np.maximum(zz, 1e-300)))
    else:                                              # cauchy
        rho, w = np.log1p(zz), 1 / (1 + zz)
    return delta ** 2 * rho, w


def maliyet(pr, Rs, ts, X, kayip="kare", delta=1.0):
    r = pr.artik(Rs, ts, X).reshape(-1, 2)
    if not np.all(np.isfinite(r)):
        return np.inf
    return 0.5 * agirlik((r ** 2).sum(1), kayip, delta)[0].sum()


def normal_denklem(pr, Rs, ts, X, kayip, delta):
    """Ağırlıklı (IRLS) normal denklem parçaları: H_pp blokları, H_pc, H_cc, g."""
    r = pr.artik(Rs, ts, X).reshape(-1, 2)
    _, w = agirlik((r ** 2).sum(1), kayip, delta)
    Jt, B, C = pr.seyrek_J(Rs, ts, X)
    W = sp.diags(np.repeat(w, 2))
    g = Jt.T @ (W @ r.ravel())
    Hpp = np.zeros((pr.n, 3, 3))
    np.add.at(Hpp, pr.pi, np.einsum("kai,kaj->kij", C * w[:, None, None], C))
    Jp, Jc = Jt[:, :3 * pr.n], Jt[:, 3 * pr.n:]
    Hpc = (Jp.T @ (W @ Jc)).toarray()                 # (3n, nc)
    Hcc = (Jc.T @ (W @ Jc)).toarray()
    return Jt, W, Hpp, Hpc, Hcc, g


def coz_schur(Hpp, Hpc, Hcc, g, lam):
    """(H + λ diag H) Δ = -g; noktalar Schur tümleyeniyle elenir (Triggs (19), SZ (7.56))."""
    n = Hpp.shape[0]
    Hppd = Hpp.copy()
    idx = np.arange(3)
    Hppd[:, idx, idx] *= (1 + lam)
    Hccd = Hcc + lam * np.diag(np.diag(Hcc))
    Pinv = np.linalg.inv(Hppd)                        # n tane 3x3 ters
    bp, bc = -g[:3 * n].reshape(n, 3), -g[3 * n:]
    Hpc3 = Hpc.reshape(n, 3, -1)
    T = np.einsum("nij,njc->nic", Pinv, Hpc3)          # H_pp^-1 H_pc (blok blok)
    S = Hccd - np.einsum("nic,nid->cd", Hpc3, T)       # indirgenmiş kamera sistemi
    bc2 = bc - np.einsum("nic,ni->c", T, bp)           # b_c - H_cp H_pp^-1 b_p (H_pp simetrik)
    dc = cho_solve(cho_factor(S), bc2)
    dp = np.einsum("nij,nj->ni", Pinv, bp - np.einsum("nic,c->ni", Hpc3, dc))
    return np.r_[dp.ravel(), dc], S


def coz_tam_yogun(H, g, lam):
    """Tümleyensiz: tam H (yoğun dizi) sönümlenir, Cholesky ile çözülür."""
    Hd = H.copy()
    Hd[np.diag_indices_from(Hd)] *= (1 + lam)
    return cho_solve(cho_factor(Hd, overwrite_a=True), -g)


def coz_tam_seyrek(H, g, lam):
    """Tümleyensiz: tam H (seyrek csc) sönümlenir, SuperLU (spsolve) ile çözülür."""
    return spsolve((H + lam * sp.diags(H.diagonal())).tocsc(), -g)


def lm(pr, Rs, ts, X, kayip="kare", delta=1.0, lam0=1e-3, en_cok=100, gn=False, gecmis=None):
    """Levenberg-Marquardt (Ders 13 kuralı): kabulde λ/10, retde 10λ. gn=True: λ = 0, hep kabul."""
    F = maliyet(pr, Rs, ts, X, kayip, delta)
    lam = 0.0 if gn else lam0
    if gecmis is not None:
        gecmis.append(F)
    for it in range(en_cok):
        Jt, W, Hpp, Hpc, Hcc, g = normal_denklem(pr, Rs, ts, X, kayip, delta)
        while True:
            d, _ = coz_schur(Hpp, Hpc, Hcc, g, lam)
            R2, t2, X2 = pr.guncelle(Rs, ts, X, d)
            F2 = maliyet(pr, R2, t2, X2, kayip, delta)
            if gn or F2 < F:
                break
            lam *= 10
            if lam > 1e12:
                return Rs, ts, X, F, it
        dF = F - F2
        Rs, ts, X, F = R2, t2, X2, F2
        if not gn:
            lam = max(lam / 10, 1e-12)
        if gecmis is not None:
            gecmis.append(F)
        if not np.isfinite(F) or abs(dF) < 1e-10 * max(F, 1e-12):
            break
    return Rs, ts, X, F, it + 1


# ================================================================ 2. Dönme parametreleştirmesi
baslik("2. Dönme parametreleştirmesi: tek kamera pozu")
rng = np.random.default_rng(22)
K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
Xt = rng.uniform([-1.5, -1, 4], [1.5, 1, 7], size=(60, 3))
R_g, t_g = exp_so3([0.1, -0.2, 0.05]), np.array([0.2, -0.1, 0.3])
u_g = (Xt @ R_g.T + t_g) @ K.T
u_obs = u_g[:, :2] / u_g[:, 2:] + rng.normal(0, 1.0, (60, 2))


def poz_artik(R, t):
    u = (Xt @ R.T + t) @ K.T
    return (u[:, :2] / u[:, 2:] - u_obs).ravel()


R_bas = exp_so3([0.13, -0.17, 0.08])
t_bas = t_g + 0.05
# (a) tanjant uzayında yerel artım: R = exp([δω]x) R_bas, 6 parametre
a = least_squares(lambda v: poz_artik(exp_so3(v[:3]) @ R_bas, v[3:]), np.r_[np.zeros(3), t_bas],
                  method="lm", xtol=1e-14, ftol=1e-14)
Ra = exp_so3(a.x[:3]) @ R_bas
# (b) R'nin dokuz elemanı serbest: 12 parametre
b = least_squares(lambda v: poz_artik(v[:9].reshape(3, 3), v[9:]), np.r_[R_bas.ravel(), t_bas],
                  method="lm", xtol=1e-14, ftol=1e-14)
Rb = b.x[:9].reshape(3, 3)
# (c) kuaterniyon, izdüşümde normalleştirilir: 7 parametre
qb = np.r_[cv2.Rodrigues(R_bas)[0].ravel(), 0]
th = np.linalg.norm(qb[:3])
qb = np.r_[np.sin(th / 2) * qb[:3] / th, np.cos(th / 2)]
c = least_squares(lambda v: poz_artik(quat_R(v[:4]), v[4:]), np.r_[qb, t_bas],
                  method="lm", xtol=1e-14, ftol=1e-14)
Rc = quat_R(c.x[:4])
for ad, s, R in [("yerel artım (6)", a, Ra), ("9 eleman (12)", b, Rb), ("kuaterniyon (7)", c, Rc)]:
    ozd = np.linalg.eigvalsh(s.jac.T @ s.jac)
    Rn = R / np.cbrt(np.linalg.det(R))               # ölçeği ayıkla: det = 1
    print(f"{ad:16s}: maliyet = {s.cost:.4f}  det R = {np.linalg.det(R):.4g}"
          f"  |R'^T R' - I|_F = {np.linalg.norm(Rn.T @ Rn - np.eye(3)):.2e} (R' = R/det^(1/3))"
          f"  J^TJ en küçük/en büyük özdeğer = {ozd[0] / ozd[-1]:.2e}")
print(f"kuaterniyon normu = {np.linalg.norm(c.x[:4]):.5f}  (izdüşüm q/|q| kullanır; |q| yönü boşta)")
print(f"gerçek pozla dönme farkı: yerel artım {aci_derece(Ra, R_g):.4f}°, kuaterniyon {aci_derece(Rc, R_g):.4f}°")
esik("yerel artım R'si dikgen (|R^T R - I|)", np.linalg.norm(Ra.T @ Ra - np.eye(3)), 1e-12)
Rbn = Rb / np.cbrt(np.linalg.det(Rb))
esik("9 eleman: ölçeği ayıklanmış R' bile dikgen değil", np.linalg.norm(Rbn.T @ Rbn - np.eye(3)), 1e-4, kucuk=False)
esik("kuaterniyon J^TJ tekil (oran)", np.linalg.eigvalsh(c.jac.T @ c.jac)[0]
     / np.linalg.eigvalsh(c.jac.T @ c.jac)[-1], 1e-12)


# ================================================================ 3. Sentetik sahne
def sahne(n, m=10, tohum=22, tut=0.7, sigma=1.0):
    """m kamera yay üstünde, n nokta kutuda. Dünya çerçevesi = kamera 0 çerçevesi."""
    rg = np.random.default_rng(tohum)
    X = rg.uniform([-2, -1.5, -1.5], [2, 1.5, 1.5], size=(n, 3))
    Rs, ts = np.zeros((m, 3, 3)), np.zeros((m, 3))
    for j, phi in enumerate(np.radians(np.linspace(-35, 35, m))):
        Cj = np.array([7 * np.sin(phi), -0.5 + 0.3 * (-1) ** j, -7 * np.cos(phi)])
        zc = -Cj / np.linalg.norm(Cj)                 # orijine bak
        xc = np.cross(zc, [0, -1, 0])
        xc /= np.linalg.norm(xc)
        yc = np.cross(zc, xc)
        Rs[j] = np.stack([xc, yc, zc])
        ts[j] = -Rs[j] @ Cj
    R0, t0 = Rs[0].copy(), ts[0].copy()               # kamera 0 çerçevesine taşı
    X = X @ R0.T + t0
    for j in range(m):
        ts[j] = ts[j] - Rs[j] @ R0.T @ t0
        Rs[j] = Rs[j] @ R0.T
    ci, pi = np.meshgrid(np.arange(m), np.arange(n), indexing="ij")
    ci, pi = ci.ravel(), pi.ravel()
    uv, _, Xc = izdusum(Rs, ts, X, K, ci, pi)
    gor = (Xc[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < 640) & (uv[:, 1] >= 0) & (uv[:, 1] < 480)
    gor &= rg.random(len(ci)) < tut
    sayi = np.bincount(pi[gor], minlength=n)
    gor &= sayi[pi] >= 2                              # en az iki kamerada görünen noktalar
    ci, pi, uv = ci[gor], pi[gor], uv[gor]
    tutulan, pi = np.unique(pi, return_inverse=True)  # hiç görünmeyen noktaları at, yeniden numarala
    X = X[tutulan]
    z = uv + rg.normal(0, sigma, uv.shape)
    return Rs, ts, X, ci, pi, z


def baslangic(Rs, ts, X, olcek_kol, tohum=7, rot_deg=2.0, t_sig=0.1, x_sig=0.1):
    """Gerçek değeri boz; kamera 0 ve kamera 1'in ölçek bileşeni gerçek kalır (ayar)."""
    rg = np.random.default_rng(tohum)
    R0, t0, X0 = Rs.copy(), ts.copy(), X + rg.normal(0, x_sig, X.shape)
    for j in range(1, len(Rs)):
        R0[j] = exp_so3(rg.normal(0, np.radians(rot_deg), 3)) @ Rs[j]
        e = rg.normal(0, t_sig, 3)
        if j == 1:
            e[olcek_kol] = 0.0
        t0[j] = ts[j] + e
    return R0, t0, X0


baslik("3. Sentetik sahne ve Jacobian denetimi")
m = 10
Rs, ts, X, ci, pi, zobs = sahne(500, m)
n = len(X)
k_olcek = int(np.argmax(np.abs(ts[1])))               # kamera 1'in en büyük öteleme bileşeni
pr = Problem(K, ci, pi, zobs, m, n, sabit_kamera=0, olcek=(1, 3 + k_olcek))
print(f"kamera {m}, nokta {n}, gözlem {len(ci)} (nokta başına ortalama {len(ci) / n:.2f} kamera)")
print(f"artık sayısı {2 * len(ci)}, parametre {pr.N} = 3·{n} nokta + {pr.nc} kamera"
      f" (6·{m} − 7 ayar), kamera 1 sabit bileşen t[{k_olcek}] = {ts[1][k_olcek]:.4f}")
Rb0, tb0, Xb0 = baslangic(Rs, ts, X, k_olcek)
Jt, B, C = pr.seyrek_J(Rb0, tb0, Xb0)
print(f"J: {Jt.shape[0]}x{Jt.shape[1]}, sıfır olmayan {Jt.nnz} (yoğunluk %{100 * Jt.nnz / np.prod(Jt.shape):.3f})")
# sonlu farkla denetim: rastgele 40 sütun
r_b = pr.artik(Rb0, tb0, Xb0)
en_buyuk = 0.0
for kol in np.random.default_rng(1).choice(pr.N, 40, replace=False):
    e = np.zeros(pr.N)
    e[kol] = 1e-6
    fd = (pr.artik(*pr.guncelle(Rb0, tb0, Xb0, e)) - pr.artik(*pr.guncelle(Rb0, tb0, Xb0, -e))) / 2e-6
    an = Jt[:, kol].toarray().ravel()
    en_buyuk = max(en_buyuk, np.abs(fd - an).max() / max(np.abs(an).max(), 1e-12))
esik("analitik J ile merkezî fark (göreli en büyük fark, 40 sütun)", en_buyuk, 1e-6)

# ================================================================ 4. Ayar serbestliği
baslik("4. Ayar serbestliği")
pr_serbest = Problem(K, ci, pi, zobs, m, n, sabit_kamera=-1, olcek=None)
Jf = pr_serbest.seyrek_J(Rs, ts, X)[0]
ozd = np.linalg.eigvalsh((Jf.T @ Jf).toarray())
print("bütün kameralar serbest: parametre", pr_serbest.N)
print("en küçük 9 özdeğer / en büyük:", ozd[:9] / ozd[-1])
esik("7. özdeğer / 8. özdeğer", ozd[6] / ozd[7], 1e-8)
ozd2 = np.linalg.eigvalsh((Jt.T @ Jt).toarray())
print(f"kamera 0 + t1[{k_olcek}] sabit: en küçük özdeğer / en büyük = {ozd2[0] / ozd2[-1]:.3e}")
esik("sabitlenmiş sistemin en küçük göreli özdeğeri", ozd2[0] / ozd2[-1], 1e-12, kucuk=False)
# 7 boş yönü elle kur: öteleme (3), dönme (3), ölçek (1); J v ≈ 0 olmalı
bos = []
for a in range(3):                                    # dünya ötelemesi X -> X + e_a, t_j -> t_j - R_j e_a
    v = np.zeros(pr_serbest.N)
    v[3 * np.arange(n) + a] = 1
    for j in range(m):
        v[3 * n + 6 * j + 3:3 * n + 6 * j + 6] = -Rs[j][:, a]
    bos.append(v)
for a in range(3):                                    # dünya dönmesi X -> X + e_a x X, R_j -> R_j exp(-[e_a])
    ea = np.eye(3)[a]
    v = np.zeros(pr_serbest.N)
    v[:3 * n] = np.cross(ea, X).ravel()
    for j in range(m):
        v[3 * n + 6 * j:3 * n + 6 * j + 3] = -Rs[j] @ ea  # sol artım: R exp(-[e]) = exp(-[R e]) R
    bos.append(v)
v = np.zeros(pr_serbest.N)                            # ölçek: X -> (1+ε) X, t -> (1+ε) t
v[:3 * n] = X.ravel()
for j in range(m):
    v[3 * n + 6 * j + 3:3 * n + 6 * j + 6] = ts[j]
bos.append(v)
oran = [np.linalg.norm(Jf @ v) / np.linalg.norm(v) for v in bos]
print("|J v|/|v| (öteleme x3, dönme x3, ölçek):", np.array(oran))
esik("en büyük |J v|/|v| (gerçek durumda)", max(oran), 1e-9)

# ================================================================ 5. LM, GN, SciPy
baslik("5. Kendi LM'imiz (Schur) ve SciPy least_squares")
F_bas = maliyet(pr, Rb0, tb0, Xb0)
gec_lm, gec_gn = [], []
t0 = time.perf_counter()
R_lm, t_lm, X_lm, F_lm, it_lm = lm(pr, Rb0, tb0, Xb0, gecmis=gec_lm)
sure_lm = time.perf_counter() - t0
_, _, _, F_gn, it_gn = lm(pr, Rb0, tb0, Xb0, gn=True, en_cok=30, gecmis=gec_gn)
Ng = len(ci)
rms = np.sqrt(2 * F_lm / (2 * Ng))                   # bileşen başına RMS
print(f"başlangıç maliyeti {F_bas:.1f}; LM: {it_lm} yineleme, {sure_lm:.2f} s, maliyet {F_lm:.4f},"
      f" RMS yeniden izdüşüm {rms:.4f} px")
print(f"GN: {it_gn} yineleme, maliyet {F_gn:.4f}")
beklenen = np.sqrt((2 * Ng - pr.N) / (2 * Ng))
print(f"beklenen RMS ≈ σ·sqrt((2N_g − N)/(2N_g)) = {beklenen:.4f} px")
dn = np.sqrt(((X_lm - X) ** 2).sum(1).mean())
dn0 = np.sqrt(((Xb0 - X) ** 2).sum(1).mean())
dr0 = [aci_derece(Rb0[j], Rs[j]) for j in range(m)]
dr = [aci_derece(R_lm[j], Rs[j]) for j in range(m)]
print(f"nokta RMSE: başlangıç {dn0:.4f} -> {dn:.4f} birim")
print("kamera dönme hatası (°) başlangıç:", np.round(dr0, 3))
print("kamera dönme hatası (°) son      :", np.round(dr, 3))
esik("RMS yeniden izdüşümün beklenenden sapması (px)", abs(rms - beklenen), 0.05)
esik("son / başlangıç en büyük dönme hatası", max(dr) / max(dr0), 0.1)

# SciPy: parametre vektörü = noktalar + serbest kameralar (global eksen-açı + t)
w_bas = np.array([log_so3(R) for R in Rb0])


def paket(Rs_, ts_, X_):
    cam = np.concatenate([np.array([log_so3(R) for R in Rs_]), ts_], 1)
    return np.r_[X_.ravel(), cam[pr.kol >= 0]]


def scipy_artik(x, prb=pr):
    X_ = x[:3 * n].reshape(-1, 3)
    cam = np.concatenate([np.array([log_so3(R) for R in Rb0]), tb0], 1)
    cam[pr.kol >= 0] = x[3 * n:]
    Rs_ = np.array([exp_so3(w) for w in cam[:, :3]])
    return prb.artik(Rs_, cam[:, 3:], X_)


# seyreklik deseni: her gözlemin 2 satırı, kendi noktasının 3 ve kendi kamerasının 6 sütununa bağlı
A_desen = sp.lil_matrix((2 * Ng, pr.N), dtype=np.int8)
for k in range(Ng):
    A_desen[2 * k:2 * k + 2, 3 * pi[k]:3 * pi[k] + 3] = 1
    for c_ in pr.kol[ci[k]][pr.kol[ci[k]] >= 0]:
        A_desen[2 * k:2 * k + 2, 3 * n + c_] = 1
x_bas = paket(Rb0, tb0, Xb0)
t0 = time.perf_counter()
s_sey = least_squares(scipy_artik, x_bas, jac_sparsity=A_desen, method="trf", x_scale="jac",
                      ftol=1e-10, xtol=1e-10)
sure_sey = time.perf_counter() - t0
print(f"SciPy trf + jac_sparsity: {s_sey.nfev} çağrı, {sure_sey:.2f} s, maliyet {s_sey.cost:.4f}")
esik("SciPy ile kendi LM'imizin göreli maliyet farkı", abs(s_sey.cost - F_lm) / F_lm, 1e-4)
t0 = time.perf_counter()
s_yog = least_squares(scipy_artik, x_bas, method="trf", x_scale="jac", ftol=1e-10, xtol=1e-10)
sure_yog = time.perf_counter() - t0
print(f"SciPy trf, seyreklik yok (yoğun J, her sütun için ayrı sonlu fark): {s_yog.nfev} çağrı,"
      f" {sure_yog:.2f} s, maliyet {s_yog.cost:.4f}; süre oranı {sure_yog / sure_sey:.0f}x")

# ================================================================ 6. Seyreklik çizimi
baslik("6. Seyreklik deseni")
n_k = 30                                              # çizim için küçük alt problem
sec = pi < n_k
pr_k = Problem(K, ci[sec], pi[sec], zobs[sec], m, n_k, sabit_kamera=0, olcek=(1, 3 + k_olcek))
Jk = pr_k.seyrek_J(Rs, ts, X[:n_k])[0]
Hk = (Jk.T @ Jk).toarray()
Sk = coz_schur(*normal_denklem(pr_k, Rs, ts, X[:n_k], "kare", 1.0)[2:], 0.0)[1]
H_tam = (Jt.T @ Jt)
print(f"alt problem: J {Jk.shape}, H {Hk.shape}, S {Sk.shape}")
print(f"tam problem: H {H_tam.shape}, sıfır olmayan {H_tam.nnz} (yoğunluk %{100 * H_tam.nnz / np.prod(H_tam.shape):.2f});"
      f" H_pp bloğu köşegen: nokta-nokta blok dışı sıfır olmayan eleman sayısı {np.count_nonzero(H_tam[:3 * n, :3 * n].toarray() * (1 - np.kron(np.eye(n), np.ones((3, 3)))))}")
fig, ax = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.3, 1, 0.7]})
ax[0].spy(Jk, markersize=1.2, aspect="auto")
ax[0].axvline(3 * n_k - 0.5, color="C1", lw=1)
ax[0].set_title(f"J ({Jk.shape[0]}x{Jk.shape[1]}): solda nokta, sağda kamera sütunları", fontsize=9)
ax[1].spy(Hk, markersize=1.5)
ax[1].axvline(3 * n_k - 0.5, color="C1", lw=1)
ax[1].axhline(3 * n_k - 0.5, color="C1", lw=1)
ax[1].set_title("J^T J: ok başı (blok köşegen H_pp + kenar)", fontsize=9)
ax[2].spy(np.abs(Sk) > 1e-9 * np.abs(Sk).max(), markersize=3)
ax[2].set_title(f"Schur tümleyeni S ({Sk.shape[0]}x{Sk.shape[1]})", fontsize=9)
fig.tight_layout()
fig.savefig(CIKTI / "0022_seyreklik.png", dpi=110)
plt.close(fig)
print("yazıldı: 0022_seyreklik.png")

# ================================================================ 7. Schur ile ve Schur'suz süre
baslik("7. Schur tümleyenli ve tümleyensiz çözüm")
Jt_, W_, Hpp_, Hpc_, Hcc_, g_ = normal_denklem(pr, Rb0, tb0, Xb0, "kare", 1.0)
d_s = coz_schur(Hpp_, Hpc_, Hcc_, g_, 1e-3)[0]
H_ = (Jt_.T @ (W_ @ Jt_)).tocsc()
d_y = coz_tam_yogun(H_.toarray(), g_, 1e-3)
d_sy = coz_tam_seyrek(H_, g_, 1e-3)
fark = max(np.abs(d_s - d_y).max(), np.abs(d_s - d_sy).max()) / np.abs(d_y).max()
esik("Schur ile tam çözüm göreli farkı", fark, 1e-8)
satirlar = []
for nn in [500, 1000, 2000, 3000]:
    Rs_n, ts_n, X_n, ci_n, pi_n, z_n = sahne(nn, m)
    nn = len(X_n)
    pr_n = Problem(K, ci_n, pi_n, z_n, m, nn, sabit_kamera=0, olcek=(1, 3 + k_olcek))
    R_n0, t_n0, X_n0 = baslangic(Rs_n, ts_n, X_n, k_olcek)
    parca = normal_denklem(pr_n, R_n0, t_n0, X_n0, "kare", 1.0)
    Jn, Wn, a1, a2, a3, gn_ = parca
    Hs = (Jn.T @ (Wn @ Jn)).tocsc()                  # tam H bir kez kurulur; süreye girmez
    Hy = Hs.toarray()
    t_s = sure_olc(lambda: coz_schur(a1, a2, a3, gn_, 1e-3))
    t_sy = sure_olc(lambda: coz_tam_seyrek(Hs, gn_, 1e-3))
    t_y = sure_olc(lambda: coz_tam_yogun(Hy, gn_, 1e-3), tekrar=3)
    del Hy
    satirlar.append((nn, pr_n.N, t_y, t_sy, t_s))
print(" nokta  parametre  yoğun Cholesky (ms)  seyrek tam LU (ms)  Schur (ms)  yoğun/Schur")
for nn, N_, a_, b_, c_ in satirlar:
    print(f"{nn:6d} {N_:10d} {a_:20.1f} {b_:19.1f} {c_:11.1f} {a_ / c_:11.1f}")
esik("500 noktada Schur hızlanması (yoğun/Schur)", satirlar[0][2] / satirlar[0][4], 1.0, kucuk=False)

# ================================================================ 8. Sağlam kayıp
baslik("8. Sağlam kayıp: %5 aykırı gözlem")
rg = np.random.default_rng(5)
z_ayk = zobs.copy()
ayk = rg.random(Ng) < 0.05
z_ayk[ayk] = rg.uniform([0, 0], [640, 480], (ayk.sum(), 2))
pr_a = Problem(K, ci, pi, z_ayk, m, n, sabit_kamera=0, olcek=(1, 3 + k_olcek))
print(f"aykırı gözlem: {ayk.sum()} / {Ng}")
sonuc = {}
for ad, kayip in [("kare", "kare"), ("Huber δ=2", "huber"), ("Cauchy δ=2", "cauchy")]:
    t0 = time.perf_counter()
    R_, t_, X_, F_, it_ = lm(pr_a, Rb0, tb0, Xb0, kayip=kayip, delta=2.0)
    r_ = pr_a.artik(R_, t_, X_).reshape(-1, 2)
    ic_rms = np.sqrt((r_[~ayk] ** 2).sum(1).mean() / 2)
    e3 = np.linalg.norm(X_ - X, axis=1)               # nokta başına 3B hata
    dr_ = np.mean([aci_derece(R_[j], Rs[j]) for j in range(m)])
    sonuc[ad] = np.median(e3)
    print(f"{ad:11s}: {it_:3d} yineleme, {time.perf_counter() - t0:4.2f} s; iç değer RMS {ic_rms:6.3f} px,"
          f" 3B hata medyanı {np.median(e3):.4f}, hatası > 0.1 olan nokta %{100 * np.mean(e3 > 0.1):.1f},"
          f" ortalama dönme hatası {dr_:.4f}°")
s_hub = least_squares(scipy_artik, x_bas, kwargs={"prb": pr_a}, jac_sparsity=A_desen, method="trf", x_scale="jac", loss="huber", f_scale=2.0)
e3 = np.linalg.norm(s_hub.x[:3 * n].reshape(-1, 3) - X, axis=1)
print(f"SciPy loss='huber', f_scale=2 (bileşen başına): {s_hub.nfev} çağrı, 3B hata medyanı {np.median(e3):.4f},"
      f" hatası > 0.1 olan nokta %{100 * np.mean(e3 > 0.1):.1f}")
print(f"aykırısız veride (5. bölüm) 3B hata medyanı: {np.median(np.linalg.norm(X_lm - X, axis=1)):.4f}")
esik("Cauchy 3B hata medyanı / kare 3B hata medyanı", sonuc["Cauchy δ=2"] / sonuc["kare"], 0.1)

# ================================================================ 9. İlk değerin önemi
baslik("9. İlk değerin önemi")
duzey = [(2, 0.1), (10, 0.5), (20, 1.0), (40, 2.0)]
basari = []
for rot, sig in duzey:
    say = 0
    for tohum in range(5):
        R0_, t0_, X0_ = baslangic(Rs, ts, X, k_olcek, tohum=100 + tohum, rot_deg=rot, t_sig=sig, x_sig=sig)
        R_, t_, X_, F_, it_ = lm(pr, R0_, t0_, X0_, en_cok=60)
        rms_ = np.sqrt(F_ / Ng) if np.isfinite(F_) else np.inf
        say += rms_ < 1.2
    basari.append(say / 5)
    print(f"dönme σ = {rot:2d}°, öteleme/nokta σ = {sig:.1f}: 5 denemeden {say} tanesi yakınsadı (RMS < 1.2 px)")
esik("en kötü başlangıçta başarı oranı (yerel minimum)", basari[-1], basari[0])

fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
ax[0].semilogy(gec_lm, "o-", ms=3, label="LM (Schur)")
ax[0].semilogy(gec_gn, "s--", ms=3, label="GN")
ax[0].axhline(s_sey.cost, color="k", ls=":", label="SciPy son maliyet")
ax[0].set_xlabel("yineleme")
ax[0].set_ylabel("maliyet ½Σ|r|²")
ax[0].legend(fontsize=8)
ax[0].set_title("Yakınsama (10 kamera, 500 nokta)", fontsize=9)
nn_ = [s[0] for s in satirlar]
ax[1].loglog(nn_, [s[2] for s in satirlar], "o-", label="yoğun Cholesky (tam)")
ax[1].loglog(nn_, [s[3] for s in satirlar], "s-", label="seyrek LU (tam)")
ax[1].loglog(nn_, [s[4] for s in satirlar], "^-", label="Schur + 53x53 Cholesky")
ax[1].set_xlabel("nokta sayısı")
ax[1].set_ylabel("bir doğrusal çözüm (ms)")
ax[1].legend(fontsize=8)
ax[1].set_title("Doğrusal çözüm süresi", fontsize=9)
ax[2].bar(range(len(duzey)), basari, color="C2")
ax[2].set_xticks(range(len(duzey)), [f"{r}°/{s}" for r, s in duzey])
ax[2].set_xlabel("başlangıç gürültüsü (dönme / öteleme ve nokta)")
ax[2].set_ylabel("yakınsama oranı")
ax[2].set_ylim(0, 1.05)
ax[2].set_title("İlk değer ve yerel minimum", fontsize=9)
fig.tight_layout()
fig.savefig(CIKTI / "0022_yakinsama_sure.png", dpi=110)
plt.close(fig)
print("yazıldı: 0022_yakinsama_sure.png")
