import numpy as np

# ---------- Yüzey: L(th) = 1/2 * sum(lam_i * th_i^2) ----------
def yuzey(lam):
    lam = np.asarray(lam, dtype=float)
    return (lambda th: 0.5 * np.sum(lam * th ** 2)), (lambda th: lam * th)

# ---------- Eniyileyiciler (hepsi yörüngeyi (adim+1, d) dizisi olarak döndürür) ----------
def sgd_yol(grad, th0, lr, adim):
    th = th0.copy(); yol = [th.copy()]
    for _ in range(adim):
        th = th - lr * grad(th)                         # düz gradyan inişi
        yol.append(th.copy())
    return np.array(yol)

def momentum_yol(grad, th0, lr, beta, adim, damp=0.0):
    # PyTorch biçimi: buf = beta*buf + (1-damp)*g ;  th = th - lr*buf
    th = th0.copy(); buf = np.zeros_like(th); yol = [th.copy()]
    for t in range(adim):
        g = grad(th)
        buf = g.copy() if t == 0 else beta * buf + (1 - damp) * g   # ilk adımda buf = g (PyTorch gibi)
        th = th - lr * buf
        yol.append(th.copy())
    return np.array(yol)

def momentumB_yol(grad, th0, lr_dizisi, beta):
    # Sutskever/Goodfellow biçimi: v = beta*v - lr*g ;  th = th + v   (lr adım adım değişebilir)
    th = th0.copy(); v = np.zeros_like(th); yol = [th.copy()]
    for lr in lr_dizisi:
        v = beta * v - lr * grad(th)
        th = th + v
        yol.append(th.copy())
    return np.array(yol)

def momentumA_yol(grad, th0, lr_dizisi, beta):
    # PyTorch biçimi, ama lr her adımda değişebilir (lr, güncelleme anında çarpılır)
    th = th0.copy(); buf = np.zeros_like(th); yol = [th.copy()]
    for lr in lr_dizisi:
        buf = beta * buf + grad(th)
        th = th - lr * buf
        yol.append(th.copy())
    return np.array(yol)

def nesterov_yol(grad, th0, lr, beta, adim):
    # gerçek ileri bakış: gradyan, momentumun götüreceği noktada (th - lr*beta*v) hesaplanır
    th = th0.copy(); v = np.zeros_like(th); yol = [th.copy()]
    for _ in range(adim):
        ileri = th - lr * beta * v                       # bakılan nokta
        v = beta * v + grad(ileri)
        th = th - lr * v
        yol.append(th.copy())
    return np.array(yol)

def nesterov_torch_yol(grad, p0, lr, beta, adim):
    # PyTorch'un yeniden parametrelenmiş biçimi: gradyan hep geçerli noktada alınır
    p = p0.copy(); buf = np.zeros_like(p); yol = [p.copy()]
    for _ in range(adim):
        g = grad(p)
        buf = beta * buf + g
        p = p - lr * (g + beta * buf)                   # güncelleme = g + beta*buf
        yol.append(p.copy())
    return np.array(yol), buf

def main():
    # ---- 1) EMA ağırlıkları ve etkin pencere ----
    for beta in (0.5, 0.9, 0.99):
        w = (1 - beta) * beta ** np.arange(2000)          # ağırlık: (1-beta) beta^k
        pencere = int(round(1 / (1 - beta)))
        print(f"beta={beta}: ağırlık toplamı {w.sum():.4f}, ortalama yaş {np.sum(np.arange(2000)*w):.2f} "
              f"(= beta/(1-beta) = {beta/(1-beta):.2f}), son {pencere} adımın payı {w[:pencere].sum():.3f}")

    # ---- 2) Momentum ve etkin öğrenme oranı ----
    beta = 0.9
    v_sabit = v_alt = 0.0
    for t in range(200):
        v_sabit = beta * v_sabit + 1.0                    # sabit gradyan g = 1
        v_alt = beta * v_alt + (-1.0) ** t                # işaret değiştiren gradyan +1, -1, +1, ...
    print(f"sabit g=1: v -> {v_sabit:.3f} (1/(1-beta) = {1/(1-beta):.1f});  "
          f"değişken işaret: |v| -> {abs(v_alt):.3f} (1/(1+beta) = {1/(1+beta):.3f})")
    for damp in (0.0, 0.5, 0.9):                          # dampening: buf = beta*buf + (1-damp)*g, ilk adımda buf = g
        buf = 1.0
        for t in range(200):
            buf = beta * buf + (1 - damp) * 1.0
        print(f"dampening={damp}: sabit g=1 için buf -> {buf:.3f} (kuram (1-damp)/(1-beta) = {(1-damp)/(1-beta):.3f})")

    # ---- 3) İki yazım: sabit lr'de aynı, lr değişirse farklı ----
    ilk, grad = yuzey([1.0, 10.0])
    th0 = np.array([1.0, 1.0])
    lr = 0.02
    A = momentumA_yol(grad, th0, [lr] * 60, 0.9)
    B = momentumB_yol(grad, th0, [lr] * 60, 0.9)
    print("sabit lr: en büyük yörünge farkı =", np.abs(A - B).max())
    cizelge = [lr] * 30 + [lr / 10] * 30                   # 30. adımda lr 10 kat küçülür
    A2 = momentumA_yol(grad, th0, cizelge, 0.9)
    B2 = momentumB_yol(grad, th0, cizelge, 0.9)
    print("lr 30. adımda 10 kat düşerse: en büyük fark =", round(np.abs(A2 - B2).max(), 5))

    # ---- 4) Elle örnek: 3 adım, A = diag(1, 10), lr=0.02, beta=0.9 ----
    for ad, yol in (("SGD (lr=0.02)", sgd_yol(grad, th0, 0.02, 3)),
                    ("momentum    ", momentum_yol(grad, th0, 0.02, 0.9, 3)),
                    ("Nesterov    ", nesterov_yol(grad, th0, 0.02, 0.9, 3))):
        print(ad, [f"({a:.5f}, {b:.5f}) L={ilk(np.array([a, b])):.4f}" for a, b in yol[1:]])

    # ---- 5) Kötü koşullu yüzey: A = diag(1, 100) ----
    ilk, grad = yuzey([1.0, 100.0])
    th0 = np.array([1.0, 0.3])
    lam_max, lam_min = 100.0, 1.0
    kappa = lam_max / lam_min
    beta_en_iyi = ((np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)) ** 2          # Polyak: beta* = ((sqrt k - 1)/(sqrt k + 1))^2
    eta_en_iyi = 4 / (np.sqrt(lam_max) + np.sqrt(lam_min)) ** 2               # eta* = 4/(sqrt(lam_max)+sqrt(lam_min))^2
    print(f"kappa={kappa:.0f}: SGD hızı (k-1)/(k+1) = {(kappa-1)/(kappa+1):.4f}; momentum hızı sqrt(beta*) = "
          f"{np.sqrt(beta_en_iyi):.4f}, beta* = {beta_en_iyi:.4f}, eta* = {eta_en_iyi:.4f}")
    yontemler = {
        "SGD lr=2/101": lambda n: sgd_yol(grad, th0, 2 / 101, n),
        "momentum 0.9": lambda n: momentum_yol(grad, th0, 0.005, 0.9, n),
        "Nesterov 0.9": lambda n: nesterov_yol(grad, th0, 0.005, 0.9, n),
        "momentum en iyi": lambda n: momentum_yol(grad, th0, eta_en_iyi, beta_en_iyi, n),
    }
    print(f"SGD kararlılık sınırı 2/lam_max = {2/lam_max}; momentum sınırı 2(1+beta)/lam_max = {2*1.9/lam_max}")
    for ad, f in yontemler.items():
        yol = f(3000)
        L = np.array([ilk(p) for p in yol])
        ilk_adim = int(np.argmax(L < 1e-3))               # L ilk kez 1e-3'ün altına inen adım
        print(f"{ad:14s} L(10)={L[10]:.3f}  L(100)={L[100]:.2e}  L < 1e-3 olan ilk adım: {ilk_adim}")

    # ---- 6) PyTorch biçimi Nesterov = gerçek Nesterov (değişken dönüşümüyle) ----
    gercek = nesterov_yol(grad, th0, 0.005, 0.9, 50)
    p_yol, buf = nesterov_torch_yol(grad, th0, 0.005, 0.9, 50)
    # th = p + lr*beta*v ; son adımda v = buf
    th_son = p_yol[-1] + 0.005 * 0.9 * buf
    print("gerçek Nesterov ile PyTorch biçimi farkı:", np.abs(gercek[-1] - th_son).max())

if __name__ == "__main__":
    main()
