import numpy as np

# ===== Bölüm 1: ikinci dereceden yüzeyde gradyan inişi =====
A = np.diag([1.0, 10.0])                 # L(th) = 1/2 th^T A th ; özdeğerler 1 ve 10, koşul sayısı 10

def L_kuad(th):
    return 0.5 * th @ A @ th

def gd(th0, lr, adim):
    th = th0.copy()
    yol = [th.copy()]
    for _ in range(adim):
        th = th - lr * (A @ th)           # güncelleme: th <- th - lr * gradyan ; gradyan = A th
        yol.append(th.copy())
    return np.array(yol)

# ===== Bölüm 2/3: doğrusal regresyonda mini-batch gradyanı =====
def veri(n, rng):
    X = rng.standard_normal((n, 2)) * np.array([1.0, 3.0])   # ikinci öznitelik 3 kat büyük: kötü koşullu
    w_gercek = np.array([2.0, -1.0])
    y = X @ w_gercek + 0.5 * rng.standard_normal(n)
    return X, y

def ornek_gradyanlari(w, X, y):
    # l_i = 1/2 (w.x_i - y_i)^2  ->  grad_i = (w.x_i - y_i) x_i ; şekil (n, 2)
    return (X @ w - y)[:, None] * X

def sgd(w0, X, y, lr, B, adim, rng):
    w = w0.copy()
    yol = [w.copy()]
    for _ in range(adim):
        idx = rng.integers(0, len(y), B)                     # B örnek rastgele seç (yerine koymalı)
        g = ornek_gradyanlari(w, X[idx], y[idx]).mean(axis=0)  # mini-batch gradyanı = ortalama
        w = w - lr * g
        yol.append(w.copy())
    return np.array(yol)

def main():
    # ---- 1) öğrenme oranı ve yakınsama ----
    lam = np.linalg.eigvalsh(A)
    kappa = lam[-1] / lam[0]
    print(f"özdeğerler {lam}, koşul sayısı {kappa:.0f}, kararlılık sınırı 2/lam_max = {2/lam[-1]:.3f}")
    print(f"en iyi lr = 2/(lam_min+lam_max) = {2/(lam[0]+lam[-1]):.4f}, hız (k-1)/(k+1) = {(kappa-1)/(kappa+1):.4f}")
    th0 = np.array([1.0, 1.0])
    for lr in [0.05, 2 / 11, 0.19, 0.2, 0.21]:
        yol = gd(th0, lr, 40)
        carpan = 1 - lr * lam                                 # her eksendeki adım çarpanı 1 - lr*lambda
        L = [L_kuad(yol[t]) for t in (0, 10, 20, 40)]
        print(f"lr={lr:.4f} çarpanlar {np.round(carpan, 3)}  L(0,10,20,40) = {np.array2string(np.array(L), precision=3)}")

    # ---- 2) mini-batch gradyanı yansız mı, varyans 1/B ile mi düşüyor? ----
    rng = np.random.default_rng(0)
    X, y = veri(2000, rng)
    w = np.zeros(2)
    G = ornek_gradyanlari(w, X, y)                            # (2000, 2) örnek başına gradyan
    g_tam = G.mean(axis=0)                                    # tam batch gradyanı
    iz_sigma = ((G - g_tam) ** 2).sum(axis=1).mean()          # örnek gradyanı kovaryansının izi
    print(f"tam gradyan {np.round(g_tam, 3)}, iz(Sigma) = {iz_sigma:.2f}")
    print("   B   yanlılık   E||g_B - g||^2   iz(Sigma)/B   oran")
    for B in [1, 4, 16, 64, 256]:
        idx = rng.integers(0, len(y), (4000, B))              # 4000 farklı mini-batch
        gB = G[idx].mean(axis=1)                              # (4000, 2)
        yanlilik = np.linalg.norm(gB.mean(axis=0) - g_tam)
        var = ((gB - g_tam) ** 2).sum(axis=1).mean()
        print(f"{B:4d}   {yanlilik:8.4f}   {var:14.4f}   {iz_sigma/B:11.4f}   {var/(iz_sigma/B):.3f}")

    # ---- 3) SGD yörüngesi: aynı lr, farklı batch ----
    w_opt = np.linalg.lstsq(X, y, rcond=None)[0]              # tam çözüm
    w0 = np.array([-1.0, 2.0])
    print("tam çözüm:", np.round(w_opt, 3))
    for B in [1, 10, 2000]:
        yol = sgd(w0, X, y, lr=0.05, B=B, adim=300, rng=np.random.default_rng(1))
        son = yol[-100:]                                       # son 100 adım
        print(f"B={B:5d}: son nokta {np.round(yol[-1], 3)}, son 100 adımda ortalama uzaklık "
              f"{np.linalg.norm(son - w_opt, axis=1).mean():.3f}")

if __name__ == "__main__":
    main()
