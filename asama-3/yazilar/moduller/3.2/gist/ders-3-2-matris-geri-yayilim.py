import numpy as np

# ---------- Katmanlar: her biri ileri ve geri geçişi bilir ----------
class Linear:
    def __init__(self, d_in, d_out, rng):
        # W şekli (d_out, d_in); sapma b şekli (d_out,)
        self.W = rng.standard_normal((d_out, d_in)) * 0.5
        self.b = rng.standard_normal(d_out) * 0.1

    def forward(self, X):                  # X: (N, d_in)
        self.X = X                         # geri geçiş için girdiyi sakla
        return X @ self.W.T + self.b       # (N, d_out); b, N satıra broadcast edilir

    def backward(self, G):                 # G = dL/dY: (N, d_out)
        self.dW = G.T @ self.X             # (d_out, N) @ (N, d_in) = (d_out, d_in)
        self.db = G.sum(axis=0)            # batch ekseni üzerinden topla: (d_out,)
        return G @ self.W                  # (N, d_out) @ (d_out, d_in) = (N, d_in)

class ReLU:
    def forward(self, Z):
        self.maske = (Z > 0)               # türev: Z > 0 ise 1, değilse 0
        return np.where(self.maske, Z, 0.0)

    def backward(self, G):                 # eleman bazlı: eleman eleman çarp
        return np.where(self.maske, G, 0.0)

def mse(A, T):
    # L = 1/2 * (tüm elemanların toplamı) (A - T)^2 ; dL/dA = A - T
    return 0.5 * np.sum((A - T) ** 2), A - T

# ---------- 1) Elle örnek: 2x2 ----------
X = np.array([[1., 2.], [3., 4.]])
W = np.array([[1., 0.], [-1., 2.]])
b = np.array([0.5, -3.5])
T = np.ones((2, 2))
lin = Linear(2, 2, np.random.default_rng(0))
lin.W, lin.b = W, b
relu = ReLU()
Z = lin.forward(X)
A = relu.forward(Z)
L, GA = mse(A, T)
GZ = relu.backward(GA)
GX = lin.backward(GZ)
print("Z =", Z.tolist())
print("A =", A.tolist(), " L =", L)
print("GA =", GA.tolist())
print("GZ =", GZ.tolist())
print("dW =", lin.dW.tolist())
print("db =", lin.db.tolist())
print("dX =", GX.tolist())

# ---------- 2) Sayısal gradyan (merkezi fark) ----------
def sayisal_grad(f, P, h=1e-6):
    g = np.zeros_like(P)
    it = np.nditer(P, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        eski = P[i]
        P[i] = eski + h; fp = f()          # f(p + h)
        P[i] = eski - h; fm = f()          # f(p - h)
        P[i] = eski                        # eski değeri geri koy
        g[i] = (fp - fm) / (2 * h)
    return g

def bagil_hata(a, n):
    return np.linalg.norm(a - n) / (np.linalg.norm(a) + np.linalg.norm(n) + 1e-12)

f = lambda: mse(relu.forward(lin.forward(X)), T)[0]
print("hata dW:", bagil_hata(lin.dW, sayisal_grad(f, lin.W)))
print("hata db:", bagil_hata(lin.db, sayisal_grad(f, lin.b)))
print("hata dX:", bagil_hata(GX, sayisal_grad(f, X)))

# ---------- 3) Jacobian'ı kur ve I_N (x) W olduğunu göster ----------
N, d_in, d_out = 3, 4, 2
rng = np.random.default_rng(1)
lin2 = Linear(d_in, d_out, rng)
X2 = rng.standard_normal((N, d_in))
J = np.zeros((N * d_out, N * d_in))        # satır: Y'nin elemanı, sütun: X'in elemanı
h = 1e-6
for k in range(N * d_in):
    Xp = X2.copy().reshape(-1); Xp[k] += h
    Xm = X2.copy().reshape(-1); Xm[k] -= h
    yp = lin2.forward(Xp.reshape(N, d_in)).reshape(-1)
    ym = lin2.forward(Xm.reshape(N, d_in)).reshape(-1)
    J[:, k] = (yp - ym) / (2 * h)
print("J şekli:", J.shape, " kron(I_N, W) ile fark:",
      np.abs(J - np.kron(np.eye(N), lin2.W)).max())
G2 = rng.standard_normal((N, d_out))
vjp = (J.T @ G2.reshape(-1)).reshape(N, d_in)   # J^T v : tam Jacobian ile
print("VJP = G @ W ile aynı mı:", np.allclose(vjp, G2 @ lin2.W))

# Tam Jacobian ne kadar bellek ister? (float32 = 4 bayt)
for n, di, do in [(64, 1024, 1024), (256, 4096, 4096)]:
    elemanlar = (n * do) * (n * di)
    print(f"N={n}, d_in={di}, d_out={do}: Jacobian {elemanlar:,} eleman = {elemanlar*4/2**30:.1f} GiB; "
          f"W yalnız {do*di*4/2**20:.1f} MiB")

# ---------- 4) İki katmanlı ağ: Linear-ReLU-Linear, sayısal denetim ----------
rng = np.random.default_rng(42)
N, d0, d1, d2 = 5, 4, 6, 3
l1, a1, l2 = Linear(d0, d1, rng), ReLU(), Linear(d1, d2, rng)
Xb = rng.standard_normal((N, d0))
Tb = rng.standard_normal((N, d2))

def ileri():
    return mse(l2.forward(a1.forward(l1.forward(Xb))), Tb)

L, G = ileri()
G = l2.backward(G)          # önce son katman
G = a1.backward(G)
G = l1.backward(G)
print("L =", round(L, 6))
for ad, analitik, parametre in [("l1.W", l1.dW, l1.W), ("l1.b", l1.db, l1.b),
                                ("l2.W", l2.dW, l2.W), ("l2.b", l2.db, l2.b)]:
    sayisal = sayisal_grad(lambda: ileri()[0], parametre)
    print(f"{ad}: şekil {analitik.shape}, göreli hata {bagil_hata(analitik, sayisal):.2e}")
