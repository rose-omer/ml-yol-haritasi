import numpy as np
np.set_printoptions(precision=6, suppress=True)

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)         # kaydırma: sonucu değiştirmez, taşmayı önler
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))   # log-sum-exp

def ce_loss(z, y):
    # z: (N, C) logit; y: (N, C) hedef dağılım (one-hot ya da yumuşatılmış)
    return -(y * log_softmax(z)).sum(axis=-1).mean()          # örnek başına kayıp, sonra batch ortalaması

def ce_grad(z, y):
    # dL/dz = (p - y) / N   (1/N: ortalama alındığı için)
    return (softmax(z) - y) / z.shape[0]

def sayisal_grad(f, P, h=1e-6):
    g = np.zeros_like(P)
    for i in np.ndindex(*P.shape):
        eski = P[i]
        P[i] = eski + h; fp = f()
        P[i] = eski - h; fm = f()
        P[i] = eski
        g[i] = (fp - fm) / (2 * h)
    return g

# ---------- 1) Softmax Jacobian'ı: diag(p) - p p^T ----------
z = np.array([2.0, 1.0, 0.1])
p = softmax(z)
J = np.diag(p) - np.outer(p, p)                   # i=j: p_i(1-p_i); i!=j: -p_i p_j
J_say = np.zeros((3, 3))
for j in range(3):                                # sayısal Jacobian: sütun j = softmax'ın z_j'ye türevi
    zp, zm = z.copy(), z.copy()
    zp[j] += 1e-6; zm[j] -= 1e-6
    J_say[:, j] = (softmax(zp) - softmax(zm)) / 2e-6
print("p =", p)
print("J =\n", J)
print("sayısal J ile en büyük fark:", np.abs(J - J_say).max())
print("J @ 1 =", J @ np.ones(3), "(sıfır: kaydırmaya değişmezlik)")

# ---------- 2) Tek örnek: gradyan p - y ----------
y = np.array([[1.0, 0.0, 0.0]])
Z = z[None, :]
print("L =", ce_loss(Z, y))
print("p - y =", ce_grad(Z, y)[0])
print("sayısal =", sayisal_grad(lambda: ce_loss(Z, y), Z)[0])
v = -y[0] / p                                     # dL/dp
print("J^T v (Jacobian yolu) =", J.T @ v)

# ---------- 3) Batch (N=2): 1/N çarpanı ----------
Zb = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, -1.0]])
Yb = np.array([[1.0, 0, 0], [0, 1.0, 0]])
print("P =\n", softmax(Zb))
print("L (ortalama) =", ce_loss(Zb, Yb))
print("G = (P - Y)/N =\n", ce_grad(Zb, Yb))
print("sayısal G =\n", sayisal_grad(lambda: ce_loss(Zb, Yb), Zb))

# ---------- 4) Etiket yumuşatma ----------
eps, C = 0.1, 3
ys = (1 - eps) * y + eps / C                      # yumuşatılmış hedef; toplam hâlâ 1
print("yumuşak hedef =", ys[0], " toplam =", ys.sum())
print("p - y_yumuşak =", ce_grad(Z, ys)[0])
print("sayısal       =", sayisal_grad(lambda: ce_loss(Z, ys), Z)[0])
print("ek terim eps*(y - 1/C) =", eps * (y[0] - 1 / C))
C10, g = 10, np.log((1 - eps + eps / 10) / (eps / 10))
print(f"C=10, eps=0.1: gradyanın sıfırlandığı logit farkı = {g:.4f}")

# ---------- 5) Sigmoid + ikili çapraz entropi: aynı sadelik ----------
sig = lambda t: 1 / (1 + np.exp(-t))
zz, yy = np.array([0.7]), 1.0
bce = lambda: float(-(yy * np.log(sig(zz)) + (1 - yy) * np.log(1 - sig(zz)))[0])
print("BCE gradyanı sigmoid(z)-y =", (sig(zz) - yy)[0], " sayısal =", sayisal_grad(bce, zz)[0])

# ---------- 6) Sayısal kararlılık: p'yi önce hesaplayan saf yol ----------
zk = np.array([-1000.0, 0.0])                     # doğru sınıf 0, ama logit çok küçük
yk = np.array([1.0, 0.0])
with np.errstate(all="ignore"):
    e = np.exp(zk); pk = e / e.sum()              # p = [0, 1]; exp(-1000) alttan taşar: 0
    dLdp = -yk / pk                               # -1/0 = -inf
    Jk = np.diag(pk) - np.outer(pk, pk)
    print("saf yol: p =", pk, " dL/dp =", dLdp, " dL/dz =", Jk.T @ dLdp)
print("p - y yolu: dL/dz =", softmax(zk) - yk, " L =", -(yk * log_softmax(zk)).sum())

# ---------- 7) Sigmoid + MSE ile CE'nin gradyan karşılaştırması (y=1, z=-10) ----------
zq = -10.0
pq = sig(zq)
print(f"z=-10: CE gradyanı = {pq - 1:.6f};  MSE gradyanı = {(pq - 1) * pq * (1 - pq):.3e}")
