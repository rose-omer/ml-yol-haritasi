import numpy as np


# ======== PARÇA 1: veri, küçük MLP, eğitim (SGD ve SAM), keskinlik ölçümü ========
def aylar(n, gurultu, rng):
    """İki ay biçimli iki sınıflı yapay veri (n çift sayı)."""
    t = rng.uniform(0, np.pi, n // 2)
    a = np.stack([np.cos(t), np.sin(t)], 1)                   # üst ay
    b = np.stack([1 - np.cos(t), 0.5 - np.sin(t)], 1)         # alt ay
    X = np.vstack([a, b]) + rng.normal(0, gurultu, (n, 2))
    y = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    return X, y

H = 32                                                        # gizli birim sayısı
SEKILLER = [(2, H), (H,), (H, H), (H,), (H, 1), (1,)]         # W1, b1, W2, b2, W3, b3
BOYUTLAR = [int(np.prod(s)) for s in SEKILLER]

def ac(theta):
    """Düz parametre vektörünü katman şekillerine böl."""
    parcalar, i = [], 0
    for s, n in zip(SEKILLER, BOYUTLAR):
        parcalar.append(theta[i:i + n].reshape(s)); i += n
    return parcalar

def ilklendir(rng):
    p = []
    for s in SEKILLER:
        if len(s) == 2: p.append((rng.normal(size=s) * np.sqrt(1.0 / s[0])).ravel())   # varyans 1/fan_in
        else: p.append(np.zeros(s))                                                    # sapma 0
    return np.concatenate(p)

def kayip_gradyan(theta, X, y):
    """tanh'lı iki gizli katman, ikili çapraz entropi (logit üzerinden). Geri yayılım elle."""
    W1, b1, W2, b2, W3, b3 = ac(theta)
    h1 = np.tanh(X @ W1 + b1)
    h2 = np.tanh(h1 @ W2 + b2)
    z = (h2 @ W3 + b3)[:, 0]
    L = np.mean(np.logaddexp(0, z) - y * z)                   # kararlı: log(1+e^z) - y z
    dz = ((1 / (1 + np.exp(-z))) - y)[:, None] / len(y)       # dL/dz = (sigmoid(z) - y) / N
    gW3 = h2.T @ dz; gb3 = dz.sum(0)
    d2 = (dz @ W3.T) * (1 - h2 ** 2)                          # tanh' = 1 - tanh^2
    gW2 = h1.T @ d2; gb2 = d2.sum(0)
    d1 = (d2 @ W2.T) * (1 - h1 ** 2)
    gW1 = X.T @ d1; gb1 = d1.sum(0)
    return L, np.concatenate([g.ravel() for g in (gW1, gb1, gW2, gb2, gW3, gb3)])

def dogruluk(theta, X, y):
    W1, b1, W2, b2, W3, b3 = ac(theta)
    z = (np.tanh(np.tanh(X @ W1 + b1) @ W2 + b2) @ W3 + b3)[:, 0]
    return np.mean((z > 0) == (y > 0.5))

def egit(theta, X, y, lr, batch, adim, rng, rho=0.0):
    """rho = 0: sıradan SGD. rho > 0: SAM (iki ileri-geri geçiş)."""
    theta = theta.copy(); n = len(y)
    for _ in range(adim):
        idx = np.arange(n) if batch >= n else rng.choice(n, batch, replace=False)
        _, g = kayip_gradyan(theta, X[idx], y[idx])           # 1. geçiş: w noktasında gradyan
        if rho > 0:
            eps = rho * g / (np.linalg.norm(g) + 1e-12)       # en kötü yön: rho * g / ||g||
            _, g = kayip_gradyan(theta + eps, X[idx], y[idx]) # 2. geçiş: w + eps noktasında gradyan
        theta -= lr * g                                       # güncelleme, 2. geçişin gradyanı ile
    return theta

def hvp(theta, v, X, y, h=1e-4):
    """Hessian-vektör çarpımı: merkezi farkla (g(w+hv) - g(w-hv)) / 2h. Hessian kurulmaz."""
    return (kayip_gradyan(theta + h * v, X, y)[1] - kayip_gradyan(theta - h * v, X, y)[1]) / (2 * h)

def lambda_maks(theta, X, y, tekrar=60):
    """Güç yinelemesi: Hessian'ın mutlak değerce en büyük özdeğeri (minimumda genellikle pozitiftir)."""
    v = np.random.default_rng(0).normal(size=theta.size); v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(tekrar):
        w = hvp(theta, v, X, y); lam = v @ w; v = w / np.linalg.norm(w)
    return lam

def deney_keskinlik(tohum_sayisi=5):
    rng = np.random.default_rng(0)
    X, y = aylar(200, 0.2, rng); Xt, yt = aylar(4000, 0.2, rng)
    sonuc = {}
    for ad, batch, rho in [("tam batch, SGD ", 200, 0.0), ("batch 8,   SGD ", 8, 0.0),
                           ("tam batch, SAM ", 200, 0.1), ("batch 8,   SAM ", 8, 0.1)]:
        satir = []
        for s in range(tohum_sayisi):
            th0 = ilklendir(np.random.default_rng(100 + s))
            th = egit(th0, X, y, 0.1, batch, 3000, np.random.default_rng(s), rho)
            satir.append((kayip_gradyan(th, X, y)[0], kayip_gradyan(th, Xt, yt)[0],
                          dogruluk(th, Xt, yt), lambda_maks(th, X, y)))
        sonuc[ad] = np.array(satir)
    return sonuc, (X, y, Xt, yt)
