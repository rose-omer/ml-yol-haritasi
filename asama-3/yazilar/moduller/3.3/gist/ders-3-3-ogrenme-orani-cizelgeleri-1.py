import math
import numpy as np


# ---------------- öğrenme oranı çizelgeleri ----------------
# t: adım sayısı (0'dan başlar), T: toplam adım, eta0: başlangıç / en yüksek oran

def sabit(t, eta0):
    return eta0

def adim_adim(t, eta0, gamma=0.1, s=300):
    """Step: her s adımda gamma ile çarp."""
    return eta0 * gamma ** (t // s)

def ustel(t, eta0, eta_son, T):
    """Üstel: eta_t = eta0 * g^t, öyle ki eta_T = eta_son."""
    g = (eta_son / eta0) ** (1.0 / T)
    return eta0 * g ** t

def dogrusal(t, eta0, eta_son, T):
    """Doğrusal azalma: eta0'dan eta_son'a düz çizgi."""
    return eta0 + (eta_son - eta0) * t / T

def kosinus(t, eta0, eta_son, T):
    """Kosinüs: eta_son + 0.5 (eta0 - eta_son)(1 + cos(pi t / T))"""
    return eta_son + 0.5 * (eta0 - eta_son) * (1 + math.cos(math.pi * t / T))

def bir_dongu(t, eta_max, T, pct=0.3, div=25.0, son_div=1e4):
    """One-cycle: küçükten eta_max'a kosinüsle çık (ilk pct), sonra eta_son'a kosinüsle in."""
    eta_ilk = eta_max / div
    eta_son = eta_ilk / son_div
    t1 = pct * T
    if t < t1:
        return eta_max + (eta_ilk - eta_max) * 0.5 * (1 + math.cos(math.pi * t / t1))
    return eta_son + (eta_max - eta_son) * 0.5 * (1 + math.cos(math.pi * (t - t1) / (T - t1)))

def warmup_kosinus(t, eta_max, eta_min, T_w, T):
    """Doğrusal warmup (T_w adım) + kosinüs azalma (T - T_w adım)."""
    if t < T_w:
        return eta_max * (t + 1) / T_w                # ilk adımda bile 0 olmasın diye t+1
    ilerleme = (t - T_w) / (T - T_w)
    return eta_min + 0.5 * (eta_max - eta_min) * (1 + math.cos(math.pi * ilerleme))


# ---------------- LR aralık testi (küçük MLP, NumPy) ----------------
def moons(n, rng):
    """İki ay biçiminde 2 sınıflı yapay veri; kodla üretilir."""
    t = rng.uniform(0, math.pi, n)
    y = rng.integers(0, 2, n)
    x = np.where(y[:, None] == 0, np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    return x + 0.15 * rng.normal(size=x.shape), y

def aralik_testi(lr_min=1e-5, lr_max=10.0, adim=120, seed=0, beta=0.9):
    """Öğrenme oranını her adımda üstel artır; yumuşatılmış kaybı kaydet."""
    rng = np.random.default_rng(seed)
    X, y = moons(2000, rng)
    W1 = rng.normal(size=(2, 32)) * math.sqrt(2 / 2); b1 = np.zeros(32)
    W2 = rng.normal(size=(32, 2)) * math.sqrt(1 / 32); b2 = np.zeros(2)
    oranlar, ham, yumusak = [], [], []
    ema = 0.0
    for i in range(adim):
        lr = lr_min * (lr_max / lr_min) ** (i / (adim - 1))      # üstel artan oran
        idx = rng.integers(0, len(X), 64)                         # mini-batch
        xb, yb = X[idx], y[idx]
        h = np.maximum(xb @ W1 + b1, 0)                           # ileri geçiş
        z = h @ W2 + b2
        z = z - z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        kayip = -np.log(p[np.arange(64), yb] + 1e-12).mean()
        dz = p.copy(); dz[np.arange(64), yb] -= 1; dz /= 64        # geri geçiş
        dW2 = h.T @ dz; db2 = dz.sum(0)
        dh = dz @ W2.T; dh[h <= 0] = 0
        dW1 = xb.T @ dh; db1 = dh.sum(0)
        W1 -= lr * dW1; b1 -= lr * db1; W2 -= lr * dW2; b2 -= lr * db2   # SGD adımı
        ema = beta * ema + (1 - beta) * kayip                     # EMA ile yumuşat
        yumusak_i = ema / (1 - beta ** (i + 1))                   # bias düzeltmesi
        oranlar.append(lr); ham.append(kayip); yumusak.append(yumusak_i)
        if not np.isfinite(kayip) or yumusak_i > 4 * min(yumusak):  # patlama: dur
            break
    return np.array(oranlar), np.array(ham), np.array(yumusak)


if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True)
    T = 1000

    print("=== 1. Çizelge değerleri (T = 1000, eta0 = 0.1) ===")
    print(f"{'t':>5} {'sabit':>9} {'adım':>9} {'üstel':>9} {'doğrusal':>9} {'kosinüs':>9} {'bir-döngü':>10} {'warmup+kos':>11}")
    for t in [0, 50, 100, 250, 300, 500, 600, 750, 900, 999, 1000]:
        print(f"{t:5d} {sabit(t, 0.1):9.5f} {adim_adim(t, 0.1):9.5f} {ustel(t, 0.1, 1e-3, T):9.5f} "
              f"{dogrusal(t, 0.1, 0.0, T):9.5f} {kosinus(t, 0.1, 0.0, T):9.5f} {bir_dongu(t, 0.1, T):10.6f} "
              f"{warmup_kosinus(t, 0.1, 0.0, 100, T):11.5f}")

    print("\n=== 2. Sabit oranın gürültü tabanı: V = eta*sigma^2 / (lam*(2 - eta*lam)) ===")
    rng = np.random.default_rng(0)
    lam, sigma = 1.0, 1.0
    for eta in [0.5, 0.1, 0.02]:
        th = np.zeros(20000)                              # 20000 bağımsız zincir
        for _ in range(3000):
            th = th - eta * (lam * th + sigma * rng.normal(size=th.shape))
        kuram = eta * sigma ** 2 / (lam * (2 - eta * lam))
        print(f"eta={eta:5.2f}  ölçülen Var = {th.var():.5f}   formül = {kuram:.5f}")

    print("\n=== 3. Saf gürültüde Adam'ın ilk adımları: RMS(m_hat) ve RMS(m_hat/sqrt(v_hat)) ===")
    b1, b2 = 0.9, 0.999
    n = 100000
    rng = np.random.default_rng(1)
    m = np.zeros(n); v = np.zeros(n)
    print(f"{'t':>4} {'RMS(m_hat)':>11} {'formül':>8} {'RMS(m_hat/sqrt(v_hat))':>24}")
    for t in range(1, 101):
        g = rng.normal(size=n)                            # ortalaması 0, std 1 gürültü
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        if t in (1, 2, 3, 5, 10, 20, 50, 100):
            kuram = math.sqrt((1 - b1) / (1 + b1) * (1 + b1 ** t) / (1 - b1 ** t))
            print(f"{t:4d} {np.sqrt((mh ** 2).mean()):11.4f} {kuram:8.4f} {np.sqrt(((mh / np.sqrt(vh)) ** 2).mean()):24.4f}")
    print("kararlı durum sqrt((1-b1)/(1+b1)) =", round(math.sqrt((1 - b1) / (1 + b1)), 4))

    print("\n=== 4. LR aralık testi (SGD, iki ay verisi, 2-32-2 MLP) ===")
    lrs, ham, yum = aralik_testi()
    for i in range(0, len(lrs), 8):
        print(f"adım {i:3d}  lr = {lrs[i]:.2e}  yumuşak kayıp = {yum[i]:.4f}")
    egim = np.gradient(yum, np.log10(lrs))             # d(kayıp) / d(log10 lr)
    i_min = int(np.argmin(yum))
    i_dik = 10 + int(np.argmin(egim[10:i_min]))        # en küçük kayıptan önceki en dik iniş (ilk 10 nokta: atla)
    print(f"kaydedilen adım sayısı: {len(lrs)}")
    print(f"en küçük yumuşak kayıp: lr = {lrs[i_min]:.2e} (kayıp {yum[i_min]:.4f})")
    print(f"en dik iniş (log lr'ye göre): lr = {lrs[i_dik]:.2e}")
    print(f"öneri (en küçük kayıp noktasının 1/10'u): {lrs[i_min] / 10:.2e}")

    print("\n=== 5. Doğrusal ölçekleme: batch k kat -> oran k kat (5 epoch, doğrusal regresyon) ===")
    rng = np.random.default_rng(3)
    N, d = 4096, 10
    X = rng.normal(size=(N, d)); w_gercek = rng.normal(size=d)
    y = X @ w_gercek + 0.5 * rng.normal(size=N)
    def egit(B, eta, epoch=5, seed=0):
        r = np.random.default_rng(seed)
        w = np.zeros(d)
        for _ in range(epoch):
            perm = r.permutation(N)
            for i in range(0, N, B):
                idx = perm[i:i + B]
                g = X[idx].T @ (X[idx] @ w - y[idx]) / len(idx)   # mini-batch gradyanı
                w = w - eta * g
        return 0.5 * np.mean((X @ w - y) ** 2)
    print(f"B=16,  eta=0.01 (temel)         : kayıp = {egit(16, 0.01):.4f}")
    print(f"B=128, eta=0.01 (ölçekleme yok) : kayıp = {egit(128, 0.01):.4f}")
    print(f"B=128, eta=0.08 (8x ölçekleme)  : kayıp = {egit(128, 0.08):.4f}")
    print(f"en iyi olası kayıp (gürültü)    : {0.5 * 0.25:.4f}")
