import numpy as np
from mlp import log_softmax, kayip          # yukarıdaki kodu mlp.py olarak kaydet

# 2-2-2 küçük ağ, tek örnek (N=1), doğru sınıf 0
X = np.array([[1.0, 2.0]])
y = np.array([0])
P = {"W1": np.array([[0.5, -1.0], [1.0, 0.5]]), "b1": np.array([0.5, 0.0]),
     "W2": np.array([[1.0, 0.5], [-1.0, 1.0]]),  "b2": np.array([0.0, 0.0])}

def ileri2(P, X):
    Z1 = X @ P["W1"].T + P["b1"]
    A1 = np.maximum(Z1, 0)
    Z2 = A1 @ P["W2"].T + P["b2"]
    return Z2, (X, Z1, A1)

Z2, (X_, Z1, A1) = ileri2(P, X)
print("Z1 =", Z1, " A1 =", A1, " Z2 =", Z2)
p = np.exp(log_softmax(Z2))
print("p =", p, " L =", kayip(Z2, y))

G2 = p.copy(); G2[0, y[0]] -= 1                 # p - y  (N=1)
dW2 = G2.T @ A1; db2 = G2.sum(0)
dA1 = G2 @ P["W2"]
dZ1 = np.where(Z1 > 0, dA1, 0.0)           # ReLU maskesi
dW1 = dZ1.T @ X; db1 = dZ1.sum(0)
print("G2 =", G2, "\ndW2 =", dW2.tolist(), " db2 =", db2)
print("dA1 =", dA1, " dZ1 =", dZ1, "\ndW1 =", dW1.tolist(), " db1 =", db1)

lr = 0.5
for ad, g in (("W1", dW1), ("b1", db1), ("W2", dW2), ("b2", db2)):
    P[ad] = P[ad] - lr * g                      # güncelle
print("yeni W1 =", P["W1"].tolist(), " b1 =", P["b1"])
print("yeni W2 =", P["W2"].tolist(), " b2 =", P["b2"])
Z2n, (_, Z1n, A1n) = ileri2(P, X)
print("yeni Z1 =", Z1n, " yeni Z2 =", Z2n, " yeni p =", np.exp(log_softmax(Z2n)))
print("yeni kayıp =", kayip(Z2n, y))
