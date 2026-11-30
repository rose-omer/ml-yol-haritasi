"""Ders 0001: matris türevi ve diferansiyel yöntem.

Derste türetilen her gradyanı ve iki Hessian'ı merkezi farkla doğrular.
Çalıştırma: .venv/Scripts/python.exe kod/0001_matris_turevi.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran yok; yalnız PNG dosyası yaz
import matplotlib.pyplot as plt
import numpy as np

ESIK = 1e-6                                # kabul eşiği: göreli hata bunun altında
CIKTI = Path(__file__).parent / "cikti"


# ---------- 1) Genel araçlar ----------
def sayisal_gradyan(f, X, h=1e-6):
    """Skaler f'nin X'e göre gradyanı, merkezi farkla. Sonuç X ile aynı şekilde."""
    X = np.array(X, dtype=np.float64)     # kopya: çağıranın dizisi değişmez
    G = np.zeros_like(X)
    for i in np.ndindex(X.shape):          # her eleman için (i, j, ...) indisi
        eski = X[i]
        X[i] = eski + h
        f_arti = f(X)                      # f(X + h E_i)
        X[i] = eski - h
        f_eksi = f(X)                      # f(X - h E_i)
        X[i] = eski                        # eski değeri geri koy
        G[i] = (f_arti - f_eksi) / (2 * h)
    return G


def goreli_hata(a, n):
    """||a - n|| / (||a|| + ||n||): a analitik, n sayısal sonuç."""
    return np.linalg.norm(a - n) / (np.linalg.norm(a) + np.linalg.norm(n))


def denetle(ad, analitik, sayisal):
    """Şekli ve göreli hatayı yaz; eşik aşılırsa programı durdur."""
    assert analitik.shape == sayisal.shape, (ad, analitik.shape, sayisal.shape)
    hata = goreli_hata(analitik, sayisal)
    durum = "GECTI" if hata < ESIK else "KALDI"
    print(f"{ad:<34} şekil {str(analitik.shape):<8} göreli hata {hata:.2e}  {durum}")
    assert hata < ESIK, ad
    return hata


def vec(M):
    """Sütunları alt alta dizer (MC §10.2.2). NumPy'de order='F'."""
    return M.reshape(-1, order="F")


def sayisal_jacobian(F, X):
    """J[i, j] = d vec(F)_i / d vec(X)_j (pay düzeni). Her satır bir gradyandır."""
    m = vec(F(X)).size
    J = np.zeros((m, X.size))
    for i in range(m):
        J[i] = vec(sayisal_gradyan(lambda Z: vec(F(Z))[i], X))
    return J


def sayisal_hessian(grad, x):
    """H[i, j] = d g_i / d x_j: analitik gradyanın her bileşeni farkla türetilir."""
    H = np.zeros((x.size, x.size))
    for i in range(x.size):
        H[i] = sayisal_gradyan(lambda v: grad(v)[i], x)
    return H


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)   # taşmayı önler; sonucu değiştirmez
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def sigmoid(t):
    return 1.0 / (1.0 + np.exp(-t))


np.set_printoptions(precision=6, suppress=True)

# ---------- 2) Elle örnekler ----------
print("== Elle örnek 1: ln det X ==")
X1 = np.array([[3., 1.], [2., 2.]])
print("det X =", round(np.linalg.det(X1), 12))
print("X^-1 =", np.linalg.inv(X1).round(12).tolist())
print("X^-T =", np.linalg.inv(X1).T.round(12).tolist())
print("sayısal gradyan =", sayisal_gradyan(lambda X: np.log(np.linalg.det(X)), X1).round(8).tolist())

print("== Elle örnek 2: en küçük kareler ==")
A2 = np.array([[1., 0.], [1., 1.], [1., 2.]])
b2 = np.array([1., 2., 2.])
x2 = np.array([0., 1.])
r2 = A2 @ x2 - b2
print("r = Ax - b =", r2.tolist(), " f =", r2 @ r2)
print("gradyan 2A^T r =", (2 * A2.T @ r2).tolist())
print("Hessian 2A^T A =", (2 * A2.T @ A2).tolist())
print("Hessian özdeğerleri =", np.linalg.eigvalsh(2 * A2.T @ A2).round(6).tolist())
print("normal denklem çözümü =", np.linalg.solve(A2.T @ A2, A2.T @ b2).round(6).tolist())

print("== Elle örnek 3: vec(AXB) ==")
A3 = np.array([[1., 2.], [0., 1.]])
X3 = np.array([[1., 3.], [2., 4.]])
B3 = np.array([[1., 0.], [1., 1.]])
K3 = np.kron(B3.T, A3)
print("AXB =", (A3 @ X3 @ B3).tolist())
print("vec(X) (order='F') =", vec(X3).tolist())
print("B^T kron A =", K3.tolist())
print("(B^T kron A) vec(X) =", (K3 @ vec(X3)).tolist(), " vec(AXB) =", vec(A3 @ X3 @ B3).tolist())
print("yanlış: satır düzenli reshape ile =", (K3 @ X3.reshape(-1)).tolist())
GY3 = np.array([[1., 0.], [0., 0.]])       # L = (AXB)_11 için G_Y
print("G_Y = E11: A^T G_Y B^T =", (A3.T @ GY3 @ B3.T).tolist(), " L = (AXB)_11 =", (A3 @ X3 @ B3)[0, 0])

print("== Elle örnek 4: softmax-çapraz entropi, N = 1 ==")
z4 = np.array([[0., np.log(3.), 0.]])
y4 = np.array([[1., 0., 0.]])
p4 = softmax(z4)
print("p =", p4.round(6).tolist(), " L =", round(-np.log(p4[0, 0]), 6), " p - y =", (p4 - y4).round(6).tolist())

print("== Elle örnek 5: lojistik kayıp, w = 0 ==")
X5 = np.array([[1., 2.], [1., -1.], [1., 0.]])
y5 = np.array([1., 0., 1.])
p5 = sigmoid(X5 @ np.zeros(2))
print("p =", p5.tolist())
print("gradyan =", (X5.T @ (p5 - y5) / 3).round(6).tolist())
print("Hessian =", (X5.T @ np.diag(p5 * (1 - p5)) @ X5 / 3).round(6).tolist())

# ---------- 3) Rastgele verilerle gradyan denetimi ----------
print("== Gradyan denetimi (float64, h = 1e-6, eşik", ESIK, ") ==")
rng = np.random.default_rng(0)
hatalar = []

# (a) f(x) = a^T x  ->  a
a = rng.standard_normal(4)
x = rng.standard_normal(4)
hatalar.append(denetle("a^T x", a, sayisal_gradyan(lambda v: a @ v, x)))

# (b) f(x) = x^T A x  ->  (A + A^T) x   (A simetrik değil)
A = rng.standard_normal((4, 4))
hatalar.append(denetle("x^T A x", (A + A.T) @ x, sayisal_gradyan(lambda v: v @ A @ v, x)))

# (c) f(x) = ||Ax - b||^2  ->  2 A^T (Ax - b)
A_ls = rng.standard_normal((5, 3))
b_ls = rng.standard_normal(5)
x = rng.standard_normal(3)
en_kucuk_kare = lambda v: np.sum((A_ls @ v - b_ls) ** 2)
ls_grad = lambda v: 2 * A_ls.T @ (A_ls @ v - b_ls)
hatalar.append(denetle("||Ax - b||^2", ls_grad(x), sayisal_gradyan(en_kucuk_kare, x)))

# (d) f(X) = tr(A X B)  ->  A^T B^T
A = rng.standard_normal((2, 3))
X = rng.standard_normal((3, 4))
B = rng.standard_normal((4, 2))
hatalar.append(denetle("tr(AXB)", A.T @ B.T, sayisal_gradyan(lambda Z: np.trace(A @ Z @ B), X)))

# (d') Genel sonuç (bölüm 6): Y = A X B, L = tr(G_Y^T Y)  ->  A^T G_Y B^T
# Ayrı üreteç: aşağıdaki denetimlerin rastgele verisi değişmez.
rng_gy = np.random.default_rng(1)
A = rng_gy.standard_normal((2, 3))
X = rng_gy.standard_normal((3, 4))
B = rng_gy.standard_normal((4, 5))         # p = 2, q = 5: G_Y kare değil
G_Y = rng_gy.standard_normal((2, 5))
hatalar.append(denetle("Y = AXB: dL/dX = A^T G_Y B^T", A.T @ G_Y @ B.T,
                       sayisal_gradyan(lambda Z: np.sum(G_Y * (A @ Z @ B)), X)))

# (e) f(X) = ln det X  ->  X^{-T}   (det X > 0 olacak biçimde kur)
X = rng.standard_normal((4, 4)) + 4 * np.eye(4)
assert np.linalg.det(X) > 0
hatalar.append(denetle("ln det X", np.linalg.inv(X).T,
                       sayisal_gradyan(lambda Z: np.log(np.linalg.det(Z)), X)))

# (f) MC (49): f(X) = det X  ->  det(X) X^{-T}
hatalar.append(denetle("det X  [MC (49)]", np.linalg.det(X) * np.linalg.inv(X).T,
                       sayisal_gradyan(np.linalg.det, X)))

# (g) Ters matris: f(X) = tr(Q^T X^{-1})  ->  -X^{-T} Q X^{-T}
Q = rng.standard_normal((4, 4))
Xit = np.linalg.inv(X).T
hatalar.append(denetle("tr(Q^T X^-1)", -Xit @ Q @ Xit,
                       sayisal_gradyan(lambda Z: np.trace(Q.T @ np.linalg.inv(Z)), X)))

# (h) Eleman bazlı: f(X) = tr(Q^T tanh(X))  ->  Q o (1 - tanh(X)^2)
X = rng.standard_normal((3, 4))
Q = rng.standard_normal((3, 4))
hatalar.append(denetle("tr(Q^T tanh X)", Q * (1 - np.tanh(X) ** 2),
                       sayisal_gradyan(lambda Z: np.sum(Q * np.tanh(Z)), X)))

# (i) Doğrusal katman: Y = X W^T + 1 b^T, L = tr(G^T Y)  (G: yukarıdan gelen gradyan)
N, D_in, D_out = 5, 4, 3
X = rng.standard_normal((N, D_in))
W = rng.standard_normal((D_out, D_in))
bb = rng.standard_normal(D_out)
G = rng.standard_normal((N, D_out))
katman = lambda X_, W_, b_: np.sum(G * (X_ @ W_.T + b_))
hatalar.append(denetle("dogrusal katman dL/dW = G^T X", G.T @ X,
                       sayisal_gradyan(lambda Z: katman(X, Z, bb), W)))
hatalar.append(denetle("dogrusal katman dL/db = G^T 1", G.sum(axis=0),
                       sayisal_gradyan(lambda Z: katman(X, W, Z), bb)))
hatalar.append(denetle("dogrusal katman dL/dX = G W", G @ W,
                       sayisal_gradyan(lambda Z: katman(Z, W, bb), X)))

# (j) Softmax-çapraz entropi: L = -(1/N) sum Y o ln softmax(Z)  ->  (P - Y)/N
N, Csinif = 4, 3
Z = rng.standard_normal((N, Csinif))
Y = np.eye(Csinif)[rng.integers(0, Csinif, N)]   # her satır tek-sıcak (one-hot)
ce = lambda Z_: -np.sum(Y * np.log(softmax(Z_))) / N
hatalar.append(denetle("softmax-CE (P - Y)/N", (softmax(Z) - Y) / N, sayisal_gradyan(ce, Z)))

# (k) Lojistik kayıp: L(w) = -(1/N) sum [y ln p + (1-y) ln(1-p)], p = sigma(Xw)
N, D = 6, 3
Xl = rng.standard_normal((N, D))
yl = rng.integers(0, 2, N).astype(float)
w = rng.standard_normal(D)
def lojistik(w_):
    p = sigmoid(Xl @ w_)
    return -np.mean(yl * np.log(p) + (1 - yl) * np.log(1 - p))
loj_grad = lambda w_: Xl.T @ (sigmoid(Xl @ w_) - yl) / N
hatalar.append(denetle("lojistik gradyan X^T(p - y)/N", loj_grad(w), sayisal_gradyan(lojistik, w)))

# (l) MC (77): f(X) = b^T X^T X c  ->  X (b c^T + c b^T)
X = rng.standard_normal((3, 4))
b4 = rng.standard_normal(4)
c4 = rng.standard_normal(4)
hatalar.append(denetle("b^T X^T X c  [MC (77)]", X @ (np.outer(b4, c4) + np.outer(c4, b4)),
                       sayisal_gradyan(lambda Z: b4 @ Z.T @ Z @ c4, X)))

# ---------- 4) İki Hessian ----------
print("== Hessian denetimi ==")
x = rng.standard_normal(3)
hatalar.append(denetle("Hessian ||Ax - b||^2 = 2 A^T A", 2 * A_ls.T @ A_ls, sayisal_hessian(ls_grad, x)))
p = sigmoid(Xl @ w)
H_loj = Xl.T @ np.diag(p * (1 - p)) @ Xl / N
hatalar.append(denetle("Hessian lojistik X^T S X / N", H_loj, sayisal_hessian(loj_grad, w)))
print("lojistik Hessian özdeğerleri:", np.linalg.eigvalsh(H_loj))
print("üst sınır lambda_max(X^T X)/(4N):", np.linalg.eigvalsh(Xl.T @ Xl).max() / (4 * N))

# ---------- 5) vec ve Kronecker: Jacobian'ı kur ----------
print("== vec(AXB) = (B^T kron A) vec(X) ==")
A = rng.standard_normal((2, 3))
X = rng.standard_normal((3, 4))
B = rng.standard_normal((4, 2))
J = sayisal_jacobian(lambda Z: A @ Z @ B, X)
K = np.kron(B.T, A)
print("Jacobian şekli:", J.shape, " Kronecker şekli:", K.shape)
hatalar.append(denetle("Jacobian vs B^T kron A", K, J))
print("vec özdeşliği (order='F') en büyük fark:", np.abs(vec(A @ X @ B) - K @ vec(X)).max())
print("satır düzenli reshape ile en büyük fark:", np.abs((A @ X @ B).reshape(-1) - K @ X.reshape(-1)).max())
print("satır düzeninde doğru eş (A kron B^T):",
      np.abs((A @ X @ B).reshape(-1) - np.kron(A, B.T) @ X.reshape(-1)).max())

# ---------- 6) Düzen farkı: MC (81) ile MML (5.107) ----------
print("== Düzen farkı ==")
Bq = rng.standard_normal((3, 3))
x = rng.standard_normal(3)
mc81 = (Bq + Bq.T) @ x                     # MC: sütun, x ile aynı şekil
mml107 = (x @ (Bq + Bq.T)).reshape(1, 3)   # MML: 1 x n satır (pay düzeni)
print("MC (81) şekli:", mc81.shape, " MML (5.107) şekli:", mml107.shape,
      " aynı sayılar mı:", np.allclose(mc81, mml107.ravel()))

print(f"== {len(hatalar)} denetimin hepsi {ESIK:g} altında; en büyük göreli hata {max(hatalar):.2e} ==")

# ---------- 7) Adım boyu h seçimi: ileri fark ile merkezi fark ----------
X = rng.standard_normal((3, 3)) + 3 * np.eye(3)
f_lndet = lambda Z: np.log(np.linalg.det(Z))
dogru = np.linalg.inv(X).T
hs = np.logspace(-1, -13, 25)
ileri, merkezi = [], []
for h in hs:
    g_ileri = np.zeros_like(X)
    for i in np.ndindex(X.shape):
        Xp = X.copy()
        Xp[i] += h
        g_ileri[i] = (f_lndet(Xp) - f_lndet(X)) / h
    ileri.append(goreli_hata(dogru, g_ileri))
    merkezi.append(goreli_hata(dogru, sayisal_gradyan(f_lndet, X, h)))
en_iyi = hs[int(np.argmin(merkezi))]
print(f"merkezi fark: en küçük hata {min(merkezi):.1e} (h = {en_iyi:.0e}); h = 1e-6 için {merkezi[10]:.1e}")
print(f"ileri fark:   en küçük hata {min(ileri):.1e} (h = {hs[int(np.argmin(ileri))]:.0e})")

CIKTI.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
ax.loglog(hs, ileri, color="#c2571a", lw=2, marker="o", ms=4, label="ileri fark (f(x+h) - f(x)) / h")
ax.loglog(hs, merkezi, color="#1f5fbf", lw=2, marker="o", ms=4, label="merkezi fark (f(x+h) - f(x-h)) / 2h")
ax.axhline(ESIK, color="#5c6570", lw=1, ls="--")
ax.text(8e-2, ESIK * 0.45, "eşik 1e-6", color="#5c6570", fontsize=9, va="top")
ax.set_xlabel("adım boyu h")
ax.set_ylabel("göreli hata (ln det X gradyanı)")
ax.invert_xaxis()
ax.grid(True, which="major", color="#dcd8cf", lw=0.6)
ax.legend(frameon=False, fontsize=9, loc="upper center")
fig.tight_layout()
fig.savefig(CIKTI / "0001_adim_boyu.png")
print("grafik:", (CIKTI / "0001_adim_boyu.png").name)
