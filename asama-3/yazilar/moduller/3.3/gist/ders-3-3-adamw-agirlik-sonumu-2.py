import numpy as np


class AdamL2:
    """Adam + L2: sönüm terimi lam*theta gradyana eklenir (PyTorch Adam(weight_decay=lam) böyle yapar)."""
    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, l2=0.0):
        self.lr, self.b1, self.b2, self.eps, self.l2 = lr, b1, b2, eps, l2
        self.m = self.v = None
        self.t = 0

    def step(self, theta, g):
        if self.m is None:
            self.m, self.v = np.zeros_like(theta), np.zeros_like(theta)
        self.t += 1
        g = g + self.l2 * theta                        # L2 gradyana girer ...
        self.m = self.b1 * self.m + (1 - self.b1) * g  # ... m ve v'ye de girer
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        m_hat = self.m / (1 - self.b1 ** self.t)
        v_hat = self.v / (1 - self.b2 ** self.t)
        return theta - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)   # ... ve sqrt(v_hat)'e bölünür


class AdamW:
    """AdamW: parametre grupları destekler. Sönüm gradyana girmez; doğrudan ağırlığa uygulanır.
    groups = [{'params': [dizi, dizi], 'weight_decay': 0.01}, {'params': [...], 'weight_decay': 0.0}]
    Diziler yerinde (in-place) güncellenir."""
    def __init__(self, groups, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=1e-2):
        self.groups = []
        for g in groups:
            g = dict(g)
            g.setdefault("weight_decay", weight_decay)   # grup kendi değerini vermediyse varsayılan
            g.setdefault("lr", lr)
            self.groups.append(g)
        self.b1, self.b2, self.eps = b1, b2, eps
        self.m = [[np.zeros_like(p) for p in g["params"]] for g in self.groups]
        self.v = [[np.zeros_like(p) for p in g["params"]] for g in self.groups]
        self.t = 0

    def step(self, grads):
        """grads: gruplarla aynı sırada, dizi listelerinin listesi."""
        self.t += 1
        for gi, grp in enumerate(self.groups):
            for pi, p in enumerate(grp["params"]):
                g = grads[gi][pi]
                m, v = self.m[gi][pi], self.v[gi][pi]
                m[:] = self.b1 * m + (1 - self.b1) * g            # moment'lere yalnız kayıp gradyanı girer
                v[:] = self.b2 * v + (1 - self.b2) * g * g
                m_hat = m / (1 - self.b1 ** self.t)
                v_hat = v / (1 - self.b2 ** self.t)
                p *= 1 - grp["lr"] * grp["weight_decay"]          # 1) sönüm: theta <- (1 - lr*wd) theta
                p -= grp["lr"] * m_hat / (np.sqrt(v_hat) + self.eps)   # 2) Adam adımı


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)

    print("=== 1. SGD'de L2 ile ağırlık sönümü aynı yörüngeyi verir ===")
    rng = np.random.default_rng(0)
    A = rng.normal(size=(5, 5)); A = A @ A.T + np.eye(5)       # kayıp: 0.5 x^T A x - b^T x
    b = rng.normal(size=5)
    grad = lambda x: A @ x - b
    eta, lam = 0.01, 0.1
    x1 = np.ones(5); x2 = np.ones(5)
    for _ in range(500):
        x1 = x1 - eta * (grad(x1) + lam * x1)                  # L2: gradyana lam*x eklendi
        x2 = (1 - eta * lam) * x2 - eta * grad(x2)             # sönüm: ağırlığı doğrudan küçült
    print("en büyük fark:", np.abs(x1 - x2).max())

    print("\n=== 2. Elle örnek: aynı adımda Adam+L2 ile AdamW'nin sönüm payı ===")
    eta, lam, theta = 0.1, 0.1, 1.0
    # iki parametrenin gradyan istatistikleri (varsayım): E[g] ve E[g^2]
    for ad, Eg, Eg2 in [("p1 (büyük gradyan)", 1.0, 100.0), ("p2 (küçük gradyan)", 0.01, 0.0004)]:
        m_hat = Eg + lam * theta                               # EMA doğrusal: m_hat(g + lam*theta)
        v_hat = Eg2 + 2 * lam * theta * Eg + (lam * theta) ** 2   # E[(g + lam*theta)^2]
        sönüm_l2 = eta * lam * theta / (np.sqrt(v_hat) + 1e-8)   # Adam+L2'de sönüm payı
        adim_l2 = eta * m_hat / (np.sqrt(v_hat) + 1e-8)
        sönüm_w = eta * lam * theta                            # AdamW'de sönüm payı
        adim_w = eta * Eg / (np.sqrt(Eg2) + 1e-8) + sönüm_w
        print(f"{ad}: Adam+L2 sönüm={sönüm_l2:.6f}  toplam adım={adim_l2:.6f} | AdamW sönüm={sönüm_w:.6f}  toplam adım={adim_w:.6f}")

    print("\n=== 3. Kayıp gradyanı 0 iken: yalnız sönüm (theta0=1, lr=0.01) ===")
    for lam in [0.1, 0.001]:
        opt = AdamL2(lr=0.01, l2=lam)
        th = np.array([1.0]); yol = [1.0]
        for _ in range(300):
            th = opt.step(th, np.zeros(1)); yol.append(th[0])
        print(f"Adam+L2 (lam={lam}): t=50 -> {yol[50]:.4f}  t=90 -> {yol[90]:.4f}  t=100 -> {yol[100]:.4f}")
    print("AdamW   (lam=0.1)  : t=50 ->", round((1 - 0.01 * 0.1) ** 50, 4), " t=300 ->", round((1 - 0.01 * 0.1) ** 300, 4))
    print("AdamW   (lam=0.001): t=300 ->", round((1 - 0.01 * 0.001) ** 300, 6))

    print("\n=== 4. Sönüm zaman sabiti: lr*wd = 1e-5 ===")
    print("100000 adım sonra kalan oran:", (1 - 1e-5) ** 100000, " (e^-1 =", np.exp(-1), ")")

    print("\n=== 5. Parametre grupları: doğrusal regresyon y = X w + b ===")
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3)); w_gercek = np.array([3.0, -2.0, 0.5]); b_gercek = 5.0
    y = X @ w_gercek + b_gercek + 0.1 * rng.normal(size=200)

    def egit(sonum_b):
        w = np.zeros(3); b = np.zeros(1)
        opt = AdamW([{"params": [w], "weight_decay": 0.5},
                     {"params": [b], "weight_decay": sonum_b}], lr=0.01)
        for _ in range(3000):
            r = X @ w + b[0] - y                          # kalıntı
            opt.step([[X.T @ r / len(y)], [np.array([r.mean()])]])   # MSE/2 gradyanları
        return w, b[0]

    for sb in [0.0, 0.5]:
        w, b0 = egit(sb)
        print(f"sapmaya sönüm={sb}:  w={w}  b={b0:.4f}   (gerçek w={w_gercek}, b={b_gercek})")
