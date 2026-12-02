import numpy as np


class SGD:
    """Düz gradyan inişi: theta <- theta - lr * g"""
    def __init__(self, lr):
        self.lr = lr

    def step(self, theta, g):
        return theta - self.lr * g


class AdaGrad:
    """G_t = G_{t-1} + g^2 ;  theta <- theta - lr * g / (sqrt(G_t) + eps)"""
    def __init__(self, lr, eps=1e-8):
        self.lr, self.eps = lr, eps
        self.G = None

    def step(self, theta, g):
        if self.G is None:
            self.G = np.zeros_like(theta)       # toplam kare gradyan, 0'dan başlar
        self.G = self.G + g * g                 # eski gradyanlar hiç unutulmaz
        return theta - self.lr * g / (np.sqrt(self.G) + self.eps)


class RMSProp:
    """v_t = rho*v + (1-rho)*g^2 ;  theta <- theta - lr * g / (sqrt(v_t) + eps)"""
    def __init__(self, lr, rho=0.9, eps=1e-8):
        self.lr, self.rho, self.eps = lr, rho, eps
        self.v = None

    def step(self, theta, g):
        if self.v is None:
            self.v = np.zeros_like(theta)
        self.v = self.rho * self.v + (1 - self.rho) * g * g   # g^2'nin üstel ortalaması
        return theta - self.lr * g / (np.sqrt(self.v) + self.eps)


class Adam:
    """Adam: birinci moment m, ikinci moment v, ikisi için bias düzeltmesi."""
    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = None
        self.v = None
        self.t = 0                                            # adım sayacı (1'den başlar)

    def step(self, theta, g):
        if self.m is None:
            self.m = np.zeros_like(theta)
            self.v = np.zeros_like(theta)
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g         # g'nin üstel ortalaması
        self.v = self.b2 * self.v + (1 - self.b2) * g * g     # g^2'nin üstel ortalaması
        m_hat = self.m / (1 - self.b1 ** self.t)              # bias düzeltmesi (birinci moment)
        v_hat = self.v / (1 - self.b2 ** self.t)              # bias düzeltmesi (ikinci moment)
        return theta - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def egit(opt, grad_fn, theta0, adim):
    """Eniyileyiciyi 'adim' kez çalıştırır; yörüngeyi (adim+1, d) dizisi olarak döndürür."""
    theta = np.array(theta0, dtype=float)
    yol = [theta.copy()]
    for _ in range(adim):
        theta = opt.step(theta, grad_fn(theta))
        yol.append(theta.copy())
    return np.array(yol)


# Kötü koşullu ikinci dereceden yüzey: f(x, y) = 0.5 * (10 x^2 + 0.1 y^2)
H = np.array([10.0, 0.1])

def f(p):
    return 0.5 * np.sum(H * p * p)

def grad_f(p):
    return H * p


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)

    print("=== 1. Elle örnek: f(theta) = theta^2, theta0 = 1, lr = 0.1, 3 adım ===")
    opt = Adam(lr=0.1)
    theta = np.array([1.0])
    for t in range(1, 4):
        g = 2 * theta                       # f'(theta) = 2 theta
        theta = opt.step(theta, g)
        print(f"t={t}  g={g[0]:.6f}  m={opt.m[0]:.6f}  v={opt.v[0]:.6f}  theta={theta[0]:.6f}")

    print("\n=== 2. İlk adımın büyüklüğü gradyan ölçeğine bağlı değil ===")
    for c in [1e-3, 1.0, 1e3]:
        opt = Adam(lr=0.1)
        yeni = opt.step(np.array([1.0]), np.array([c]))
        print(f"g = {c:g}  ->  adım = {1.0 - yeni[0]:.8f}")

    print("\n=== 3. Ölçek değişmezliği: kaybı 1000 ile çarp ===")
    y1 = egit(Adam(lr=0.05), grad_f, [1.0, 4.0], 200)
    y2 = egit(Adam(lr=0.05), lambda p: 1000.0 * grad_f(p), [1.0, 4.0], 200)
    y3 = egit(SGD(lr=0.01), grad_f, [1.0, 4.0], 200)
    y4 = egit(SGD(lr=0.01), lambda p: 1000.0 * grad_f(p), [1.0, 4.0], 20)
    print("Adam, normal kayıp, adım 200 :", y1[-1])
    print("Adam, 1000 x kayıp, adım 200 :", y2[-1])
    print("Adam iki yörünge arasındaki en büyük fark:", np.abs(y1 - y2).max())
    print("SGD, normal kayıp, adım 200  :", y3[-1])
    print("SGD, 1000 x kayıp, adım 20   :", y4[-1], "(patladı)")

    print("\n=== 4. Kötü koşullu yüzeyde karşılaştırma (200 adım, başlangıç (1, 4)) ===")
    for ad, opt in [("SGD   lr=0.18", SGD(0.18)),
                    ("AdaGrad lr=0.5", AdaGrad(0.5)),
                    ("RMSProp lr=0.05", RMSProp(0.05)),
                    ("Adam lr=0.05", Adam(0.05))]:
        yol = egit(opt, grad_f, [1.0, 4.0], 200)
        print(f"{ad:16s} son nokta = {yol[-1]}   f = {f(yol[-1]):.3e}")

    print("\n=== 5. AdaGrad neden durur: ilk gradyan 10, sonra hep 0.1 ===")
    opt = AdaGrad(lr=1.0)
    taze = AdaGrad(lr=1.0)                  # karşılaştırma: ilk gradyanı hiç görmemiş AdaGrad
    theta = np.array([0.0])
    theta2 = np.array([0.0])
    for t in range(1, 10001):
        g = np.array([10.0 if t == 1 else 0.1])
        yeni = opt.step(theta, g)
        yeni2 = taze.step(theta2, np.array([0.1]))   # her adımda g = 0.1
        if t in (1, 2, 10, 100, 1000, 10000):
            print(f"t={t:5d}  adım = {abs(yeni[0] - theta[0]):.6f}   (ilk gradyan 0.1 olsaydı: {abs(yeni2[0] - theta2[0]):.6f})")
        theta, theta2 = yeni, yeni2

    print("\n=== 6. RMSProp'un ilk adımı: lr / sqrt(1 - rho) ===")
    for rho in [0.9, 0.99]:
        opt = RMSProp(lr=1.0, rho=rho)
        yeni = opt.step(np.array([0.0]), np.array([0.5]))
        print(f"rho = {rho}: ilk adım = {abs(yeni[0]):.4f}   (beklenen {1 / np.sqrt(1 - rho):.4f})")
