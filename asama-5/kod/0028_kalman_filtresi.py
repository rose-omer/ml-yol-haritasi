"""Ders 0028 — Kalman filtresinin türetilmesi.

Bölümler:
  1. Elle örnek: 1B sabit hız modeli, iki adım (her ara sayı)
  2. Gauss koşullamasıyla aynı sonuç (Ders 0008 formülü) ve 7B SORT boyutunda denetim
  3. Kazancın izi en küçükleyişi: Joseph biçimi, rastgele K'lar, gradyan, Monte Carlo
  4. Joseph biçimi ve sayısal kararlılık (float32, kötü koşullu P)
  5. SORT durumu (x, y, s, r, vx, vy, vs): kutu <-> durum dönüşümü, F, H, Q, R, P0
  6. Gürültülü 2B yörünge: filtreli ve filtresiz RMSE (uyumlu ve uyumsuz model)
  7. Q/R oranı taraması: RMSE, durağan kazanç
  8. Mahalanobis kapısı: ki-kare eşiği 9,4877 ve ölçülen kapsama
  9. Gözlem kaçınca: yalnız tahmin, belirsizliğin büyümesi, kapının büyümesi
Çalıştırma (CPU yeter; GPU kullanılmaz):
  asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0028_kalman_filtresi.py > asama-5/kod/cikti/0028_cikti.txt
Tohum sabit. Dış veri yok.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True, linewidth=120)


# --------------------------------------------------------------------------
# Çekirdek: Kalman filtresi (NumPy, sıfırdan)
# --------------------------------------------------------------------------
def tahmin(x, P, F, Q):
    """x- = F x ; P- = F P F^T + Q."""
    return F @ x, F @ P @ F.T + Q


def guncelle(x, P, z, H, R, joseph=True, K=None):
    """Yenilik y = z - H x; S = H P H^T + R; K = P H^T S^-1; x+ = x + K y.
    joseph=True: P+ = (I-KH) P (I-KH)^T + K R K^T; False: P+ = (I-KH) P.
    K verilirse (en iyi olmayan kazanç) o kullanılır."""
    y = z - H @ x
    S = H @ P @ H.T + R
    if K is None:
        K = P @ H.T @ np.linalg.inv(S)
    I = np.eye(len(x), dtype=P.dtype)
    xn = x + K @ y
    if joseph:
        A = I - K @ H
        Pn = A @ P @ A.T + K @ R @ K.T
    else:
        Pn = (I - K @ H) @ P
    return xn, Pn, y, S, K


def sabit_hiz_F(boyut, dt=1.0):
    """boyut=konum sayısı; durum (konumlar, hızlar)."""
    F = np.eye(2 * boyut)
    F[:boyut, boyut:] = dt * np.eye(boyut)
    return F


def beyaz_ivme_Q(boyut, q, dt=1.0):
    """Ayrık beyaz ivme gürültüsü (her eksen için q * [[dt^4/4, dt^3/2],[dt^3/2, dt^2]])."""
    Q1 = q * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
    Q = np.zeros((2 * boyut, 2 * boyut))
    for i in range(boyut):
        Q[np.ix_([i, boyut + i], [i, boyut + i])] = Q1
    return Q


def baslik(s):
    print()
    print("=== " + s + " ===")


# --------------------------------------------------------------------------
baslik("1. Elle örnek: 1B sabit hız, iki adım")
F1 = np.array([[1.0, 1.0], [0.0, 1.0]])
H1 = np.array([[1.0, 0.0]])
Q1 = np.array([[0.05, 0.10], [0.10, 0.20]])      # q = 0,2 ile beyaz ivme
R1 = np.array([[1.0]])
x = np.array([0.0, 1.0])
P = np.eye(2)
zs = [np.array([1.4]), np.array([2.3])]
print("F =", F1.tolist(), " H =", H1.tolist(), " Q =", Q1.tolist(), " R =", R1.tolist())
print("x0 =", x, " P0 =", P.tolist())
x_el, P_el = x.copy(), P.copy()
for t, z in enumerate(zs, 1):
    xp, Pp = tahmin(x_el, P_el, F1, Q1)
    xn, Pn, y, S, K = guncelle(xp, Pp, z, H1, R1, joseph=False)
    xj, Pj, _, _, _ = guncelle(xp, Pp, z, H1, R1, joseph=True)
    print(f"-- adım {t}: z = {z[0]}")
    print("   x-  =", xp)
    print("   P-  =", Pp.tolist())
    print("   y   =", y, "  S =", S.tolist())
    print("   K   =", K.ravel())
    print("   x+  =", xn)
    print("   P+ (basit)  =", Pn.tolist())
    print("   P+ (Joseph) =", Pj.tolist())
    print("   |basit - Joseph| =", float(abs(Pn - Pj).max()))
    if t == 1:
        A_ = np.eye(2) - K @ H1
        print("   Joseph parçaları: I-KH =", A_.tolist())
        print("     (I-KH) P- (I-KH)^T =", (A_ @ Pp @ A_.T).tolist())
        print("     K R K^T            =", (K @ R1 @ K.T).tolist())
    print("   d^2 (Mahalanobis) =", float(y @ np.linalg.inv(S) @ y))
    x_el, P_el = xn, Pn
xp, Pp = tahmin(x_el, P_el, F1, Q1)
print("-- adım 3: gözlem yok, yalnız tahmin (x+ = x-, P+ = P-)")
print("   x-  =", xp)
print("   P-  =", Pp.tolist())
print("   konum sd: adım 2 sonu %.4f -> adım 3 tahmini %.4f" % (np.sqrt(P_el[0, 0]), np.sqrt(Pp[0, 0])))

# --------------------------------------------------------------------------
baslik("2. Gauss koşullamasıyla aynı sonuç")
rng = np.random.default_rng(28)


def kosullama(x_on, P_on, z, H, R):
    """Ortak Gauss (x, z): mu = (x-, H x-), Sigma = [[P, P H^T],[H P, S]].
    Ders 0008: mu_1|2 = mu_1 + S12 S22^-1 (z - mu_2); S_1|2 = S11 - S12 S22^-1 S21."""
    mu2 = H @ x_on
    S11, S12 = P_on, P_on @ H.T
    S22 = H @ P_on @ H.T + R
    mu = x_on + S12 @ np.linalg.solve(S22, z - mu2)
    Sg = S11 - S12 @ np.linalg.solve(S22, S12.T)
    return mu, Sg


xp, Pp = tahmin(np.array([0.0, 1.0]), np.eye(2), F1, Q1)
xk, Pk, *_ = guncelle(xp, Pp, zs[0], H1, R1, joseph=False)
xc, Pc = kosullama(xp, Pp, zs[0], H1, R1)
print("1B örnek, adım 1: Kalman x+ =", xk, " koşullama =", xc)
print("                  Kalman P+ =", Pk.tolist())
print("                  koşullama =", Pc.tolist())
print("                  en büyük fark = %.2e" % max(abs(xk - xc).max(), abs(Pk - Pc).max()))
fark = 0.0
for _ in range(1000):                      # rastgele 7B durum, 4B ölçüm
    A = rng.normal(size=(7, 7)); Pr = A @ A.T + 0.1 * np.eye(7)
    B = rng.normal(size=(4, 4)); Rr = B @ B.T + 0.1 * np.eye(4)
    Hr = rng.normal(size=(4, 7)); xr = rng.normal(size=7); zr = rng.normal(size=4)
    a, b, *_ = guncelle(xr, Pr, zr, Hr, Rr, joseph=True)
    c, d = kosullama(xr, Pr, zr, Hr, Rr)
    fark = max(fark, abs(a - c).max() / (1 + abs(c).max()), abs(b - d).max() / (1 + abs(d).max()))
print("1000 rastgele 7B durum / 4B ölçüm, en büyük göreli fark: %.2e" % fark)

# --------------------------------------------------------------------------
baslik("3. Kazancın izi en küçükleyişi")
n, m = 4, 2
A = rng.normal(size=(n, n)); Pb = A @ A.T + np.eye(n)
H3 = np.zeros((m, n)); H3[0, 0] = 1; H3[1, 1] = 1
B = rng.normal(size=(m, m)); R3 = B @ B.T + 0.5 * np.eye(m)
S3 = H3 @ Pb @ H3.T + R3
Kopt = Pb @ H3.T @ np.linalg.inv(S3)


def P_of_K(K):
    A_ = np.eye(n) - K @ H3
    return A_ @ Pb @ A_.T + K @ R3 @ K.T


def grad_iz(K):
    # d tr P(K) / dK = -2 (I-KH) P H^T + 2 K R   (Ders 0001, matris türevi)
    return -2 * (np.eye(n) - K @ H3) @ Pb @ H3.T + 2 * K @ R3


print("tr P(K*)           = %.6f" % np.trace(P_of_K(Kopt)))
print("|grad tr P| (K*)   = %.2e" % abs(grad_iz(Kopt)).max())
# sayısal gradyan
eps = 1e-6; gn = np.zeros_like(Kopt)
for i in range(n):
    for j in range(m):
        E = np.zeros_like(Kopt); E[i, j] = eps
        gn[i, j] = (np.trace(P_of_K(Kopt + E)) - np.trace(P_of_K(Kopt - E))) / (2 * eps)
print("sayısal gradyan (K*): %.2e" % abs(gn).max())
K0 = rng.normal(size=(n, m))
gn0 = np.zeros_like(K0)
for i in range(n):
    for j in range(m):
        E = np.zeros_like(K0); E[i, j] = eps
        gn0[i, j] = (np.trace(P_of_K(K0 + E)) - np.trace(P_of_K(K0 - E))) / (2 * eps)
print("analitik gradyan - sayısal gradyan (rastgele K'da): %.2e" % abs(grad_iz(K0) - gn0).max())
# fark kapalı biçim: tr P(K) - tr P(K*) = tr[(K-K*) S (K-K*)^T]
artik_max = 0.0; kucuk = 0
for _ in range(2000):
    D = rng.normal(size=(n, m)) * rng.choice([1e-3, 1e-1, 1.0])
    K = Kopt + D
    fark_iz = np.trace(P_of_K(K)) - np.trace(P_of_K(Kopt))
    kapali = np.trace(D @ S3 @ D.T)
    artik_max = max(artik_max, abs(fark_iz - kapali) / (1e-12 + kapali))
    kucuk += fark_iz < 0
print("2000 rastgele K: iz farkı < 0 olan sayısı =", kucuk)
print("tr P(K) - tr P(K*) = tr[(K-K*) S (K-K*)^T] formülü, en büyük göreli sapma: %.2e" % artik_max)
# Monte Carlo: en iyi olmayan K = 0,5 K*
Kyar = 0.5 * Kopt
N = 2_000_000
Lp = np.linalg.cholesky(Pb); Lr = np.linalg.cholesky(R3)
e_on = rng.normal(size=(N, n)) @ Lp.T          # tahmin hatası ~ N(0, P)
v = rng.normal(size=(N, m)) @ Lr.T             # ölçüm gürültüsü ~ N(0, R)
e_son = e_on @ (np.eye(n) - Kyar @ H3).T - v @ Kyar.T
Pemp = e_son.T @ e_son / N
Pj = P_of_K(Kyar)
Pbasit = (np.eye(n) - Kyar @ H3) @ Pb
print("K = 0,5 K*, %d örnek: Joseph ile ampirik farkı = %.4f" % (N, abs(Pemp - Pj).max()))
print("                      basit (I-KH)P ile ampirik farkı = %.4f" % abs(Pemp - Pbasit).max())
print("                      tr: ampirik %.4f, Joseph %.4f, basit %.4f, en iyi K* %.4f" % (
    np.trace(Pemp), np.trace(Pj), np.trace(Pbasit), np.trace(P_of_K(Kopt))))

# --------------------------------------------------------------------------
baslik("4. Joseph biçimi ve sayısal kararlılık (float32)")
NT = 300
for KOND in (1e6, 1e8):
    rng4 = np.random.default_rng(4)
    neg = [0, 0]; asi = [0.0, 0.0]
    for _ in range(NT):
        Qm, _ = np.linalg.qr(rng4.normal(size=(4, 4)))
        ev = np.logspace(0, -np.log10(KOND), 4)
        P0 = (Qm * ev) @ Qm.T; P0 = (P0 + P0.T) / 2
        Hh = np.zeros((2, 4)); Hh[0, 0] = 1; Hh[1, 1] = 1
        Rm = np.eye(2) * 1e-6
        P0, Hh, Rm = P0.astype(np.float32), Hh.astype(np.float32), Rm.astype(np.float32)
        I4 = np.eye(4, dtype=np.float32)
        Pa = P0.copy(); Pb_ = P0.copy()
        for _ in range(50):                           # 50 ardışık güncelleme (tahminsiz)
            S = Hh @ Pa @ Hh.T + Rm; Kk = Pa @ Hh.T @ np.linalg.inv(S)
            Pa = (I4 - Kk @ Hh) @ Pa
            S = Hh @ Pb_ @ Hh.T + Rm; Kk = Pb_ @ Hh.T @ np.linalg.inv(S)
            A_ = I4 - Kk @ Hh
            Pb_ = A_ @ Pb_ @ A_.T + Kk @ Rm @ Kk.T
        for j, Pm in enumerate((Pa, Pb_)):
            neg[j] += np.linalg.eigvalsh(((Pm + Pm.T) / 2).astype(np.float64)).min() < 0
            asi[j] = max(asi[j], float(abs(Pm - Pm.T).max()))
    print("float32, P0 koşul sayısı %.0e, R = 1e-6, 50 güncelleme, %d deneme:" % (KOND, NT))
    print("  basit biçim  : negatif özdeğerli P sayısı = %d, en büyük asimetri = %.2e" % (neg[0], asi[0]))
    print("  Joseph biçimi: negatif özdeğerli P sayısı = %d, en büyük asimetri = %.2e" % (neg[1], asi[1]))

# --------------------------------------------------------------------------
baslik("5. SORT durumu: (x, y, s, r, vx, vy, vs)")


def kutu_to_z(b):
    """b = (x1, y1, x2, y2) -> z = (x, y, s, r); s = w*h, r = w/h."""
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w * h, w / h])


def x_to_kutu(x):
    w = np.sqrt(x[2] * x[3]); h = x[2] / w
    return np.array([x[0] - w / 2, x[1] - h / 2, x[0] + w / 2, x[1] + h / 2])


F7 = np.eye(7); F7[0, 4] = F7[1, 5] = F7[2, 6] = 1.0
H7 = np.zeros((4, 7)); H7[:4, :4] = np.eye(4)
R7 = np.eye(4); R7[2:, 2:] *= 10.0
Q7 = np.eye(7); Q7[-1, -1] *= 0.01; Q7[4:, 4:] *= 0.01
P7 = np.eye(7); P7[4:, 4:] *= 1000.0; P7 *= 10.0
print("F (7x7) birim + üç kayma terimi: F[0,4] = F[1,5] = F[2,6] = 1")
print("H = [I4 | 0]; R = diag", np.diag(R7))
print("Q = diag", np.diag(Q7))
print("P0 = diag", np.diag(P7))
kutu0 = np.array([100.0, 200.0, 140.0, 300.0])          # 40 x 100 piksel
z0 = kutu_to_z(kutu0)
print("kutu", kutu0, "-> z =", z0, "(s = 40*100 = 4000, r = 0,4)")
print("z -> kutu geri dönüşüm farkı: %.2e" % abs(x_to_kutu(z0) - kutu0).max())
x7 = np.array([*z0, 0, 0, 0.0]); Pk7 = P7.copy()
kutu1 = np.array([103.0, 202.0, 143.0, 302.0])          # (3, 2) kaymış
x7, Pk7 = tahmin(x7, Pk7, F7, Q7)
x7, Pk7, y7, S7, K7 = guncelle(x7, Pk7, kutu_to_z(kutu1), H7, R7)
print("1. güncelleme sonrası hız (vx, vy, vs) =", x7[4:], " (gerçek kayma (3, 2, 0))")
print("kazanç K[4,0] (vx <- x yeniliği) = %.4f ; K[0,0] = %.4f" % (K7[4, 0], K7[0, 0]))
xt, Pt = tahmin(x7, Pk7, F7, Q7)
print("sonraki kutu tahmini:", x_to_kutu(xt))
xneg = np.array([0, 0, 100.0, 1.0, 0, 0, -150.0])
print("uyarı: s = 100, vs = -150 ise tahmin s = %.0f < 0 (kök alınamaz)" % (F7 @ xneg)[2])

# --------------------------------------------------------------------------
baslik("6. Gürültülü 2B yörünge: filtreli ve filtresiz RMSE")
SIG = 2.0                                   # ölçüm gürültüsü std (piksel)
Q_GER = 0.05                                # modelin ve gerçek yörüngenin ivme ölçeği
T = 200
F2 = sabit_hiz_F(2); H2 = np.hstack([np.eye(2), np.zeros((2, 2))]); R2 = SIG**2 * np.eye(2)


def yorunge_uyumlu(rng, q=Q_GER):
    Q = beyaz_ivme_Q(2, q)
    L = np.linalg.cholesky(Q + 1e-12 * np.eye(4))
    xs = np.zeros((T, 4)); x = np.array([0.0, 0.0, 1.5, 1.0])
    for t in range(T):
        x = F2 @ x + L @ rng.normal(size=4)
        xs[t] = x
    return xs


def yorunge_manevra(rng):
    t = np.arange(T)
    px = 2.0 * t + 40 * np.sin(t / 25.0)
    py = 1.0 * t + 40 * np.cos(t / 20.0)
    return np.stack([px, py], 1)


def filtre(zler, q, R=R2, x0=None, P0=None, joseph=True):
    Q = beyaz_ivme_Q(2, q)
    x = np.array([*zler[0], 0, 0.0]) if x0 is None else x0
    P = np.diag([R[0, 0], R[1, 1], 25.0, 25.0]) if P0 is None else P0
    out = np.zeros((len(zler), 4)); Ps = np.zeros((len(zler), 4, 4))
    out[0] = x; Ps[0] = P
    for t in range(1, len(zler)):
        x, P = tahmin(x, P, F2, Q)
        x, P, *_ = guncelle(x, P, zler[t], H2, R, joseph=joseph)
        out[t] = x; Ps[t] = P
    return out, Ps


def rmse(a, b):
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


NS = 50
sonuc = {"uyumlu": [], "manevra": []}
for s in range(NS):
    r = np.random.default_rng(1000 + s)
    xs = yorunge_uyumlu(r); zz = xs[:, :2] + SIG * r.normal(size=(T, 2))
    f, _ = filtre(zz, Q_GER)
    sonuc["uyumlu"].append((rmse(zz, xs[:, :2]), rmse(f[:, :2], xs[:, :2])))
    ps = yorunge_manevra(r); zz = ps + SIG * r.normal(size=(T, 2))
    f, _ = filtre(zz, Q_GER)
    sonuc["manevra"].append((rmse(zz, ps), rmse(f[:, :2], ps)))
for ad in sonuc:
    a = np.array(sonuc[ad])
    print("%-8s: ham ölçüm RMSE = %.3f, filtreli RMSE = %.3f (ortalama, %d tohum); oran %.3f" % (
        ad, a[:, 0].mean(), a[:, 1].mean(), NS, a[:, 1].mean() / a[:, 0].mean()))
print("kuram: ham RMSE = sigma*sqrt(2) = %.3f" % (SIG * np.sqrt(2)))

# Şekil: tek tohum, manevra yörüngesi ve uyumlu yörünge
r = np.random.default_rng(1000)
xs = yorunge_uyumlu(r); zu = xs[:, :2] + SIG * r.normal(size=(T, 2)); fu, _ = filtre(zu, Q_GER)
ps = yorunge_manevra(r); zm = ps + SIG * r.normal(size=(T, 2)); fm, _ = filtre(zm, Q_GER)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a_, gt, zz, ff, bs in ((ax[0], xs[:, :2], zu, fu, "Uyumlu model"), (ax[1], ps, zm, fm, "Manevralı yörünge")):
    a_.plot(zz[:, 0], zz[:, 1], ".", ms=3, color="#bbbbbb", label="ölçüm")
    a_.plot(gt[:, 0], gt[:, 1], "-", lw=1.5, color="#1f77b4", label="gerçek")
    a_.plot(ff[:, 0], ff[:, 1], "-", lw=1.5, color="#d95f02", label="filtre")
    a_.set_title("%s: ham RMSE %.2f, filtre %.2f" % (bs, rmse(zz, gt), rmse(ff[:, :2], gt)), fontsize=10)
    a_.set_xlabel("x (piksel)"); a_.set_ylabel("y (piksel)"); a_.legend(fontsize=8)
fig.tight_layout(); fig.savefig(CIKTI / "0028_yorunge.png", dpi=110); plt.close(fig)

# --------------------------------------------------------------------------
baslik("7. Q/R oranı taraması")
oranlar = np.logspace(-6, 3, 19)             # q / sigma^2 (q ivme ölçeği, R = sigma^2 sabit)
rm_u = []; rm_m = []; kd = []
NS2 = 30
for q_oran in oranlar:
    q = q_oran * SIG**2
    ru = []; rmn = []
    for s in range(NS2):
        r = np.random.default_rng(2000 + s)
        xs = yorunge_uyumlu(r); zz = xs[:, :2] + SIG * r.normal(size=(T, 2))
        f, _ = filtre(zz, q); ru.append(rmse(f[:, :2], xs[:, :2]))
        ps = yorunge_manevra(r); zz = ps + SIG * r.normal(size=(T, 2))
        f, _ = filtre(zz, q); rmn.append(rmse(f[:, :2], ps))
    rm_u.append(np.mean(ru)); rm_m.append(np.mean(rmn))
    # durağan kazanç: Riccati yinelemesi
    Q = beyaz_ivme_Q(2, q); Pp = np.eye(4) * 100
    for _ in range(3000):
        S = H2 @ Pp @ H2.T + R2; K = Pp @ H2.T @ np.linalg.inv(S)
        Pu = (np.eye(4) - K @ H2) @ Pp
        Pp = F2 @ Pu @ F2.T + Q
    kd.append((K[0, 0], K[2, 0]))
rm_u = np.array(rm_u); rm_m = np.array(rm_m); kd = np.array(kd)
print("q/sigma^2      RMSE(uyumlu)  RMSE(manevra)  K_konum  K_hiz")
for i, o in enumerate(oranlar):
    print("%10.2e   %10.3f   %12.3f   %7.4f  %7.4f" % (o, rm_u[i], rm_m[i], kd[i, 0], kd[i, 1]))
iu = int(np.argmin(rm_u)); im = int(np.argmin(rm_m))
print("en iyi oran: uyumlu %.2e (gerçek q/sigma^2 = %.2e); manevra %.2e" % (
    oranlar[iu], Q_GER / SIG**2, oranlar[im]))
print("ham ölçüm RMSE = %.3f" % (SIG * np.sqrt(2)))
# Skaler rastgele yürüyüş (F = H = 1): durağan P- = (Q + sqrt(Q^2 + 4 Q R)) / 2, K = P-/(P- + R)
for Qs, Rs in ((1.0, 1.0), (0.01, 1.0), (100.0, 1.0)):
    Pm = 10.0
    for _ in range(2000):
        Kz = Pm / (Pm + Rs); Pu = (1 - Kz) * Pm; Pm = Pu + Qs
    Pk = (Qs + np.sqrt(Qs**2 + 4 * Qs * Rs)) / 2
    print("skaler Q = %g, R = %g: yineleme P- = %.6f, kapalı biçim %.6f; K = %.6f; sqrt(Q/R) = %.4f" % (
        Qs, Rs, Pm, Pk, Pk / (Pk + Rs), np.sqrt(Qs / Rs)))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
ax[0].loglog(oranlar, rm_u, "o-", color="#1f77b4", label="uyumlu yörünge")
ax[0].loglog(oranlar, rm_m, "s-", color="#d95f02", label="manevralı yörünge")
ax[0].axhline(SIG * np.sqrt(2), color="gray", ls="--", label="ham ölçüm")
ax[0].axvline(Q_GER / SIG**2, color="#1f77b4", ls=":", lw=1)
ax[0].set_xlabel("q / R (q: ivme ölçeği, R = σ²)"); ax[0].set_ylabel("konum RMSE (piksel)"); ax[0].legend(fontsize=8)
ax[1].semilogx(oranlar, kd[:, 0], "o-", color="#1f77b4", label="konum kazancı")
ax[1].semilogx(oranlar, kd[:, 1], "s-", color="#d95f02", label="hız kazancı")
ax[1].set_xlabel("q / R"); ax[1].set_ylabel("durağan kazanç K"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(CIKTI / "0028_qr_tarama.png", dpi=110); plt.close(fig)

# --------------------------------------------------------------------------
baslik("8. Mahalanobis kapısı ve ki-kare eşiği")
for df in (1, 2, 3, 4, 7):
    print("ki-kare ters CDF(0,95; sd = %d) = %.4f" % (df, chi2.ppf(0.95, df)))
print("DeepSORT eşiği (makale): 9,4877; hesaplanan: %.4f" % chi2.ppf(0.95, 4))
# SORT modelinde: gerçek durum modelden üretilir, tahmin dağılımına göre d^2 ölçülür
rng8 = np.random.default_rng(8)
Lq = np.linalg.cholesky(Q7); Lr = np.linalg.cholesky(R7)
d2_hepsi = []
for _ in range(400):
    xg = rng8.multivariate_normal(np.zeros(7), P7)       # gerçek durum ~ N(0, P0)
    xf = np.zeros(7); Pf = P7.copy()
    for t in range(60):
        xg = F7 @ xg + Lq @ rng8.normal(size=7)
        xf, Pf = tahmin(xf, Pf, F7, Q7)
        z = H7 @ xg + Lr @ rng8.normal(size=4)
        if t >= 5:
            Sg = H7 @ Pf @ H7.T + R7; y = z - H7 @ xf
            d2_hepsi.append(float(y @ np.linalg.solve(Sg, y)))
        xf, Pf, *_ = guncelle(xf, Pf, z, H7, R7)
d2 = np.array(d2_hepsi)
print("7B SORT modeli, %d ölçüm: ortalama d^2 = %.3f (kuram 4), kapı içi oranı = %.4f (kuram 0,95)" % (
    len(d2), d2.mean(), np.mean(d2 <= 9.4877)))
# kapı dışı: konum yeniliği k sigma
xf = np.array([*z0, 0, 0, 0.0]); Pf = P7.copy()
for _ in range(10):
    xf, Pf = tahmin(xf, Pf, F7, Q7)
    xf, Pf, *_ = guncelle(xf, Pf, z0, H7, R7)
xf, Pf = tahmin(xf, Pf, F7, Q7)
Sg = H7 @ Pf @ H7.T + R7
print("10 sabit gözlemden sonra tahmin: S köşegeni =", np.diag(Sg))
for dx in (0, 2, 5, 10, 20):
    y = np.array([dx, 0, 0, 0.0]); print("  x yeniliği %2d piksel: d^2 = %7.3f -> %s" % (
        dx, y @ np.linalg.solve(Sg, y), "kapı içi" if y @ np.linalg.solve(Sg, y) <= 9.4877 else "yasak"))

# --------------------------------------------------------------------------
baslik("9. Gözlem kaçınca: yalnız tahmin")
r = np.random.default_rng(9)
xs = yorunge_uyumlu(r, q=Q_GER)
zz = xs[:, :2] + SIG * r.normal(size=(T, 2))
GOZ0, GOZ1 = 100, 120                        # kare 100..119 gözlem yok (20 kare)
Q = beyaz_ivme_Q(2, Q_GER)
x = np.array([*zz[0], 0, 0.0]); P = np.diag([SIG**2, SIG**2, 25.0, 25.0])
sd_konum = []; hata = []; kapi_yari = []
for t in range(1, T):
    x, P = tahmin(x, P, F2, Q)
    if not (GOZ0 <= t < GOZ1):
        x, P, *_ = guncelle(x, P, zz[t], H2, R2)
    sd_konum.append(float(np.sqrt(P[0, 0])))
    hata.append(float(np.linalg.norm(x[:2] - xs[t, :2])))
    S = H2 @ P @ H2.T + R2
    kapi_yari.append(float(np.sqrt(9.4877 * S[0, 0])))
sd_konum = np.array(sd_konum); hata = np.array(hata); kapi_yari = np.array(kapi_yari)
print("kare 99 (son gözlemden önce): sd_x = %.3f, kapı yarıçapı (x ekseni) = %.2f piksel" % (sd_konum[98], kapi_yari[98]))
for k in (100, 105, 110, 115, 119, 120, 121, 125):
    print("kare %3d: sd_x = %7.3f, kapı yarıçapı = %7.2f, gerçek hata = %7.2f" % (
        k, sd_konum[k - 1], kapi_yari[k - 1], hata[k - 1]))
print("gözlem 20 kare kesilince sd_x %.1f kat büyüdü (%.3f -> %.3f)" % (
    sd_konum[118] / sd_konum[98], sd_konum[98], sd_konum[118]))
# Kuram: sabit hız, q = 0 ve P konum-hız bloğu -> sd_x ~ t^(3/2) büyüme
print("kapı yarıçapı gözlem döndükten 3 kare sonra: %.2f piksel" % kapi_yari[122])
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
kar = np.arange(1, T)
ax[0].plot(kar, sd_konum, color="#1f77b4", label="σ_x (P'den)")
ax[0].plot(kar, hata, color="#d95f02", lw=0.9, label="gerçek hata")
ax[0].axvspan(GOZ0, GOZ1, color="#cccccc", alpha=0.5, label="gözlem yok")
ax[0].set_xlabel("kare"); ax[0].set_ylabel("piksel"); ax[0].set_yscale("log"); ax[0].legend(fontsize=8)
ax[1].plot(kar, kapi_yari, color="#7570b3")
ax[1].axvspan(GOZ0, GOZ1, color="#cccccc", alpha=0.5)
ax[1].set_xlabel("kare"); ax[1].set_ylabel("kapı yarıçapı, x ekseni (piksel)"); ax[1].set_yscale("log")
fig.tight_layout(); fig.savefig(CIKTI / "0028_gozlem_kacirma.png", dpi=110); plt.close(fig)
# Yalnız tahmin, Q = 0: P_k = F^k P0 (F^k)^T; konum varyansı = Pxx + 2k Pxv + k^2 Pvv
P0f = np.array([[2.0, 0.5], [0.5, 1.0]]); Pk_ = P0f.copy()
for k in range(1, 11):
    Pk_ = F1 @ Pk_ @ F1.T
kf = P0f[0, 0] + 2 * 10 * P0f[0, 1] + 100 * P0f[1, 1]
print("Q = 0, 10 adım yalnız tahmin: P_xx = %.4f, formül Pxx + 2k Pxv + k^2 Pvv = %.4f" % (Pk_[0, 0], kf))
print("PNG: 0028_yorunge.png, 0028_qr_tarama.png, 0028_gozlem_kacirma.png")
