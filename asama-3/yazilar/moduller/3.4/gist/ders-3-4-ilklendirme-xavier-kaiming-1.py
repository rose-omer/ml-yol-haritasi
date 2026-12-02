import math
import numpy as np

# Ağırlık şekli (fan_out, fan_in): y = W x. Doğrusal katmanda fan_in = girdi sayısı, fan_out = çıktı sayısı.

def sifir(shape, rng):
    return np.zeros(shape)

def sabit(shape, rng, c=0.5):
    return np.full(shape, c)

def normal(shape, rng, std):
    return rng.normal(0.0, std, shape)

def lecun_normal(shape, rng):
    fan_out, fan_in = shape
    return rng.normal(0.0, math.sqrt(1.0 / fan_in), shape)                  # Var = 1/fan_in

def xavier_normal(shape, rng, gain=1.0):
    fan_out, fan_in = shape
    return rng.normal(0.0, gain * math.sqrt(2.0 / (fan_in + fan_out)), shape)   # Var = 2/(fan_in+fan_out)

def xavier_uniform(shape, rng, gain=1.0):
    fan_out, fan_in = shape
    a = gain * math.sqrt(6.0 / (fan_in + fan_out))                          # U(-a,a) varyansı a^2/3
    return rng.uniform(-a, a, shape)

def kaiming_normal(shape, rng, mod="fan_in", gain=math.sqrt(2.0)):
    fan_out, fan_in = shape
    fan = fan_in if mod == "fan_in" else fan_out
    return rng.normal(0.0, gain / math.sqrt(fan), shape)                    # Var = 2/fan

def kaiming_uniform(shape, rng, mod="fan_in", gain=math.sqrt(2.0)):
    fan_out, fan_in = shape
    fan = fan_in if mod == "fan_in" else fan_out
    a = gain * math.sqrt(3.0 / fan)                                         # = sqrt(6/fan)
    return rng.uniform(-a, a, shape)

def torch_varsayilan(shape, rng):
    fan_out, fan_in = shape
    a = 1.0 / math.sqrt(fan_in)                                             # nn.Linear: U(-1/sqrt(fan_in), +1/sqrt(fan_in))
    return rng.uniform(-a, a, shape)

AKT = {"relu": lambda z: np.maximum(z, 0.0), "tanh": np.tanh, "dogrusal": lambda z: z}


def ileri_std(init, akt, genislik=256, derinlik=50, batch=512, seed=0):
    """Her katmanın çıkışının (aktivasyondan sonra) std'sini ve ön-aktivasyon varyansını döndürür."""
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(batch, genislik))                                  # girdi: N(0,1)
    std_h, var_z = [], []
    for _ in range(derinlik):
        W = init((genislik, genislik), rng)
        z = h @ W.T                                                         # y = W x, satır biçimi
        h = AKT[akt](z)
        std_h.append(h.std()); var_z.append(z.var())
    return np.array(std_h), np.array(var_z)


def ileri_geri(init, genislikler, seed=0, batch=2048):
    """ReLU MLP; farklı genişlikler. İleri aktivasyon std'si ve geri gradyan RMS'ini katman katman döndürür."""
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(batch, genislikler[0]))
    Ws, Zs, Hs = [], [], [h]
    for n_in, n_out in zip(genislikler[:-1], genislikler[1:]):
        W = init((n_out, n_in), rng)
        z = h @ W.T
        h = np.maximum(z, 0.0)
        Ws.append(W); Zs.append(z); Hs.append(h)
    g = rng.normal(size=h.shape)                                            # çıkıştan gelen gradyan: N(0,1)
    geri = [np.sqrt((g ** 2).mean())]
    for W, z in zip(reversed(Ws), reversed(Zs)):
        g = (g * (z > 0)) @ W                                               # ReLU geçidi, sonra W^T ile geri
        geri.append(np.sqrt((g ** 2).mean()))
    return [x.std() for x in Hs[1:]], geri[::-1]                            # geri: girişten çıkışa sıralı


def ce_kayip(logit, y):
    logit = logit - logit.max(1, keepdims=True)
    log_p = logit - np.log(np.exp(logit).sum(1, keepdims=True))
    return -log_p[np.arange(len(y)), y].mean()


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    rng = np.random.default_rng(0)

    print("=== 1. Başlatıcıların std ve sınırları (fan_in = fan_out = 256) ===")
    n = 256
    print(f"LeCun normal       std = {math.sqrt(1/n):.4f}")
    print(f"Xavier normal      std = {math.sqrt(2/(2*n)):.4f}   (gain=1)")
    print(f"Xavier uniform     a   = {math.sqrt(6/(2*n)):.4f}   (std = a/sqrt(3) = {math.sqrt(6/(2*n))/math.sqrt(3):.4f})")
    print(f"Kaiming normal     std = {math.sqrt(2/n):.4f}")
    print(f"Kaiming uniform    a   = {math.sqrt(6/n):.4f}   (std = a/sqrt(3) = {math.sqrt(6/n)/math.sqrt(3):.4f})")
    print(f"PyTorch varsayılan a   = {1/math.sqrt(n):.4f}   (std = {1/math.sqrt(3*n):.4f}; Var = 1/(3 fan_in))")
    for ad, fn in [("xavier_normal", xavier_normal), ("xavier_uniform", xavier_uniform),
                   ("kaiming_normal", kaiming_normal), ("kaiming_uniform", kaiming_uniform)]:
        W = fn((n, n), rng)
        print(f"  ölçülen {ad:16s} std = {W.std():.4f}  min/max = {W.min():.3f}/{W.max():.3f}")

    print("\n=== 2. Elle örnek: n_in = 2, w_i = +-s eşit olasılıkla, x = (1, 2) ===")
    s = 1.0
    sonuc = []
    for w1 in (-s, s):
        for w2 in (-s, s):
            y = w1 * 1 + w2 * 2
            sonuc.append(y)
            print(f"w = ({w1:+.1f}, {w2:+.1f})  ->  y = {y:+.2f}   y^2 = {y*y:.4f}")
    Ey2 = np.mean(np.square(sonuc))
    print(f"E[y] = {np.mean(sonuc):.4f}   E[y^2] = {Ey2:.4f}   formül n*Var(w)*E[x^2] = {2 * s**2 * (1 + 4) / 2:.4f}")

    print("\n=== 3. Var(y) = n_in Var(w) E[x^2] (Monte Carlo, normal ve düzgün w) ===")
    for n_in in [16, 256, 1024]:
        x = rng.normal(size=(20000, n_in)) * 1.5 + 0.0                      # E[x^2] = 2.25
        var_w = 0.02
        for ad in ["normal", "düzgün"]:
            # her örnek için ayrı W çek: beklenti hem x hem W üzerinden
            Wm = (rng.normal(0, math.sqrt(var_w), (20000, n_in)) if ad == "normal"
                  else rng.uniform(-math.sqrt(3 * var_w), math.sqrt(3 * var_w), (20000, n_in)))
            y = (Wm * x).sum(1)
            print(f"n_in={n_in:5d} {ad:7s} Var(y) ölçülen = {y.var():8.4f}   formül = {n_in * var_w * 2.25:8.4f}")

    print("\n=== 4. ReLU: E[relu(z)^2] = 0.5 * E[z^2] (z simetrik, sıfır ortalamalı) ===")
    z = rng.normal(0, 3.0, 1000000)
    print(f"E[z^2] = {np.mean(z**2):.4f}   E[relu(z)^2] = {np.mean(np.maximum(z,0)**2):.4f}   oran = {np.mean(np.maximum(z,0)**2)/np.mean(z**2):.4f}")

    print("\n=== 5. 50 katmanlı ReLU ağı: aktivasyon std'si (genişlik 256, girdi N(0,1)) ===")
    secim = [0, 4, 9, 24, 49]
    print(f"{'ilklendirme':30s} katman: 1, 5, 10, 25, 50")
    for ad, init in [("sıfır", sifir), ("sabit 0.5", sabit), ("normal std=0.01", lambda s, r: normal(s, r, 0.01)),
                     ("normal std=0.2", lambda s, r: normal(s, r, 0.2)),
                     ("PyTorch varsayılan", torch_varsayilan), ("LeCun (1/n)", lecun_normal),
                     ("Xavier normal", xavier_normal), ("Kaiming normal", kaiming_normal),
                     ("Kaiming uniform", kaiming_uniform)]:
        st, _ = ileri_std(init, "relu")
        print(f"{ad:30s}", " ".join(f"{v:10.3e}" for v in st[secim]))

    print("\n=== 6. 50 katmanlı tanh ağı: aktivasyon std'si ===")
    print(f"{'ilklendirme':30s} katman: 1, 5, 10, 25, 50")
    for ad, init in [("normal std=0.01", lambda s, r: normal(s, r, 0.01)),
                     ("normal std=0.2", lambda s, r: normal(s, r, 0.2)),
                     ("LeCun (1/n)", lecun_normal),
                     ("Xavier normal gain=1", xavier_normal),
                     ("Xavier normal gain=5/3", lambda s, r: xavier_normal(s, r, gain=5.0 / 3.0)),
                     ("Kaiming normal (gain sqrt2)", kaiming_normal)]:
        st, _ = ileri_std(init, "tanh")
        print(f"{ad:30s}", " ".join(f"{v:10.3e}" for v in st[secim]))

    print("\n=== 7. Genişlikleri farklı ReLU ağı: fan_in kipi ve fan_out kipi ===")
    gen = [256, 512, 128, 512, 256, 64, 256, 128, 512]
    for mod in ["fan_in", "fan_out"]:
        ileri, geri = ileri_geri(lambda s, r, m=mod: kaiming_normal(s, r, mod=m), gen)
        print(f"kip={mod:8s} ileri std (katman 1..8): ", " ".join(f"{v:6.3f}" for v in ileri))
        print(f"{'':16s} geri RMS (giriş..çıkış) : ", " ".join(f"{v:6.3f}" for v in geri))
    print("kuram: fan_in kipinde giriş/çıkış geri gradyan RMS oranı sqrt(n_son/n_ilk) = sqrt(2) = 1.414 (üstel değil; sonlu genişlik ve örnekleme farkı var).")

    print("\n=== 8. Simetri: sıfır ve sabit ilklendirme (2-4-2 tanh MLP, 200 adım SGD) ===")
    def egit(W1, W2, adim=200, lr=0.5):
        r = np.random.default_rng(5)
        X = r.normal(size=(64, 2)); y = (X[:, 0] * X[:, 1] > 0).astype(int)       # XOR benzeri etiket
        W1, W2 = W1.copy(), W2.copy(); b1 = np.zeros(4); b2 = np.zeros(2)
        for _ in range(adim):
            h = np.tanh(X @ W1.T + b1); z = h @ W2.T + b2
            p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            dz = p.copy(); dz[np.arange(64), y] -= 1; dz /= 64
            dW2 = dz.T @ h; dh = dz @ W2; dz1 = dh * (1 - h * h); dW1 = dz1.T @ X
            W1 -= lr * dW1; b1 -= lr * dz1.sum(0); W2 -= lr * dW2; b2 -= lr * dz.sum(0)
        return W1, W2, ce_kayip(np.tanh(X @ W1.T + b1) @ W2.T + b2, y)
    for ad, W1, W2 in [("sıfır", np.zeros((4, 2)), np.zeros((2, 4))),
                       ("sabit (0.5 ve 0.3)", np.full((4, 2), 0.5), np.full((2, 4), 0.3)),
                       ("rastgele (std 0.5)", np.random.default_rng(1).normal(0, 0.5, (4, 2)), np.random.default_rng(2).normal(0, 0.5, (2, 4)))]:
        W1s, W2s, kayip = egit(W1, W2)
        satir_fark = np.abs(W1s - W1s[0]).max()
        print(f"{ad:20s} son kayıp = {kayip:.4f}   W1 satırları arası en büyük fark = {satir_fark:.2e}   |W1| max = {np.abs(W1s).max():.3f}")

    print("\n=== 9. Başlangıç kaybı: logit std'si s iken beklenen çapraz entropi (C = 10) ===")
    C = 10
    y = rng.integers(0, C, 200000)
    print(f"log C = {math.log(C):.4f}")
    for s_ in [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
        logit = rng.normal(0, s_, (200000, C))
        print(f"s = {s_:5.1f}  ->  başlangıç kaybı = {ce_kayip(logit, y):8.4f}")

    print("\n=== 10. Çıkış katmanını küçük ilklendirmek (3 katmanlı ReLU MLP, He) ===")
    for carpan in [1.0, 0.1, 0.01]:
        r = np.random.default_rng(7)
        X = r.normal(size=(4096, 128)); y = r.integers(0, C, 4096)
        W1 = kaiming_normal((256, 128), r); W2 = kaiming_normal((256, 256), r)
        W3 = kaiming_normal((C, 256), r) * carpan                          # çıkış katmanı ölçeklenir
        h = np.maximum(np.maximum(X @ W1.T, 0) @ W2.T, 0)
        print(f"çıkış W çarpanı = {carpan:5.2f}  ->  başlangıç kaybı = {ce_kayip(h @ W3.T, y):.4f}")

    print("\n=== 11. Sınıf dengesizliğinde çıkış sapması: öncelikler (0.7, 0.2, 0.1) ===")
    pi = np.array([0.7, 0.2, 0.1])
    y3 = rng.choice(3, 200000, p=pi)
    for ad, b in [("b = 0", np.zeros(3)), ("b = log(pi)", np.log(pi))]:
        logit = np.tile(b, (len(y3), 1))
        print(f"{ad:12s} başlangıç kaybı = {ce_kayip(logit, y3):.4f}")
    print(f"log 3 = {math.log(3):.4f}   H(pi) = {-(pi * np.log(pi)).sum():.4f}")
