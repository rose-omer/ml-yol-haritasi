# Ders 26: tek batch testi, başlangıç kaybı, güncelleme/ağırlık oranı ve ölü birim oranı (yalnız NumPy)
import numpy as np

rng = np.random.default_rng(0)
N, D, H, C = 16, 20, 32, 5            # örnek, girdi, gizli birim, sınıf sayısı
X = rng.normal(size=(N, D))           # tek batch: 16 örnek
y = rng.integers(0, C, size=N)        # rastgele etiket: ezberlemek dışında çare yok

def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)                  # kaydırma: kararlılık
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

def ilkle(son_olcek=1.0):
    # Kaiming ilklendirme (ReLU için); son katman son_olcek ile çarpılır
    W1 = rng.normal(0, np.sqrt(2.0 / D), size=(H, D)); b1 = np.zeros(H)
    W2 = rng.normal(0, np.sqrt(1.0 / H), size=(C, H)) * son_olcek; b2 = np.zeros(C)
    return [W1, b1, W2, b2]

def ileri_geri(P, X, y):
    W1, b1, W2, b2 = P
    a1 = X @ W1.T + b1                    # (N,H)
    h1 = np.maximum(a1, 0.0)              # ReLU
    z = h1 @ W2.T + b2                    # (N,C) logit
    lp = log_softmax(z)
    kayip = -lp[np.arange(len(y)), y].mean()
    dz = np.exp(lp); dz[np.arange(len(y)), y] -= 1.0; dz /= len(y)   # p - y, bölü N
    dW2 = dz.T @ h1; db2 = dz.sum(0)
    dh1 = dz @ W2; da1 = dh1 * (a1 > 0)
    dW1 = da1.T @ X; db1 = da1.sum(0)
    return kayip, [dW1, db1, dW2, db2], h1

# --- 1) Başlangıç kaybı: beklenen log C ---
print("log C                     :", round(float(np.log(C)), 4))
for olcek in (0.01, 1.0, 10.0):
    P = ilkle(olcek)
    k, _, _ = ileri_geri(P, X, y)
    print(f"ilk kayıp, son katman x{olcek:<5g}: {k:.4f}")

# --- 2) Tek batch'e ezberletme + izleme ---
P = ilkle(1.0)
lr = 0.1
print("\nadım  kayıp    gradyan_norm  güncelleme/ağırlık(W1)  ölü_birim_oranı")
for adim in range(1, 301):
    k, g, h1 = ileri_geri(P, X, y)
    if adim in (1, 2, 5, 10, 50, 100, 200, 300):
        gn = np.sqrt(sum((gi ** 2).sum() for gi in g))
        oran = lr * np.linalg.norm(g[0]) / np.linalg.norm(P[0])   # SGD: ||lr*g|| / ||w||
        olu = float(np.mean((h1 > 0).sum(axis=0) == 0))           # hiçbir örnekte ateşlenmeyen birim
        print(f"{adim:4d}  {k:.4f}   {gn:10.4f}    {oran:12.5f} (log10={np.log10(oran):6.2f})   {olu:.3f}")
    for p, gi in zip(P, g):
        p -= lr * gi
k, _, _ = ileri_geri(P, X, y)
print("son kayıp:", round(float(k), 6))

# --- 3) Elle örnek doğrulaması: iki kez softmax ---
z = np.array([[2.0, 0.0, -1.0]])
p = np.exp(log_softmax(z))
print("\nbir kez softmax p        :", np.round(p, 3))
print("kayıp (doğru sınıf 0)    :", round(float(-np.log(p[0, 0])), 3))
p2 = np.exp(log_softmax(p))
print("iki kez softmax p'       :", np.round(p2, 3))
print("kayıp (iki kez)          :", round(float(-np.log(p2[0, 0])), 3))
print("iki kez softmax kayıp tabanı (C=3) :", round(float(np.log((np.e + 2) / np.e)), 3))

# --- 4) Ölçek örneği: lr=0.1, ||w||=12, ||g||=0.5 ---
w_norm, g_norm, lr_ = 12.0, 0.5, 0.1
oran = lr_ * g_norm / w_norm
print("\nörnek oran:", round(oran, 5), "log10:", round(float(np.log10(oran)), 2))
print("C=10  log C:", round(float(np.log(10)), 4), "| C=1000  log C:", round(float(np.log(1000)), 4))
