# ======== PARÇA 2: küçük matematik denetimleri ========
def eyer_ornegi():
    Hs = np.array([[2.0, 3.0], [3.0, 2.0]])                   # f(x, y) = x^2 + 3xy + y^2 Hessian'ı
    return np.linalg.eigh(Hs)

def sayisal_hessian(f, w, h=1e-4):
    n = len(w); Hs = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            e_i = np.eye(n)[i] * h; e_j = np.eye(n)[j] * h
            Hs[i, j] = (f(w + e_i + e_j) - f(w + e_i - e_j) - f(w - e_i + e_j) + f(w - e_i - e_j)) / (4 * h * h)
    return Hs

def yeniden_olcekleme():
    """L(a, b) = 0.5 (a b - 1)^2: a b = 1 üzerindeki her nokta aynı fonksiyonu verir, ama keskinlik değişir."""
    f = lambda w: 0.5 * (w[0] * w[1] - 1) ** 2
    sonuc = []
    for a in [1.0, 2.0, 4.0]:
        w = np.array([a, 1 / a])
        sonuc.append((a, f(w), np.linalg.eigvalsh(sayisal_hessian(f, w)).max(), a * a + 1 / (a * a)))
    return sonuc

def sgd_gurultu_tabani(lam, eta, sigma2_B, adim=400000, seed=0):
    """w <- w - eta (lam w + gürültü). Durağan beklenen kayıp: eta sigma2_B / (2 (2 - eta lam))."""
    rng = np.random.default_rng(seed)
    gur = rng.normal(0, np.sqrt(sigma2_B), adim)
    w, toplam = 0.0, 0.0
    for t in range(adim):
        w = w - eta * (lam * w + gur[t])
        if t > 1000: toplam += 0.5 * lam * w * w
    return float(toplam / (adim - 1001)), eta * sigma2_B / (2 * (2 - eta * lam))

def sam_adimi_2b():
    """L(w) = 0.5 (5 w1^2 + w2^2). w = (1, 2), rho = 0.5, lr = 0.1."""
    grad = lambda w: np.array([5.0 * w[0], 1.0 * w[1]])
    w, rho, lr = np.array([1.0, 2.0]), 0.5, 0.1
    g = grad(w)
    eps = rho * g / np.linalg.norm(g)
    g2 = grad(w + eps)
    return g, eps, w + eps, g2, w - lr * g, w - lr * g2      # SGD adımı ve SAM adımı

def kuyular(w):
    """Dar ve derin kuyu w=-1'de (taban 0), geniş ve sığ kuyu w=+1'de (taban ~0.1)."""
    return 1 - np.exp(-(w + 1) ** 2 / (2 * 0.08 ** 2)) - 0.9 * np.exp(-(w - 1) ** 2 / (2 * 0.5 ** 2))

def sam_kaybi_1b(rho, w_izgara):
    """L_SAM(w) = max_{|e| <= rho} L(w + e), ızgarada."""
    e = np.linspace(-rho, rho, 201)
    return np.array([kuyular(w + e).max() for w in w_izgara])
