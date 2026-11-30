import numpy as np

# ---------- Veri: iki ay (kodla üretilir) ----------
def iki_ay(n, gurultu, rng):
    t = rng.uniform(0, np.pi, n)                       # yarım daire üzerinde rastgele açı
    y = rng.integers(0, 2, n)                          # sınıf: 0 ya da 1
    x1 = np.where(y == 0, np.cos(t), 1 - np.cos(t))    # sınıf 0: üst ay; sınıf 1: kaydırılmış alt ay
    x2 = np.where(y == 0, np.sin(t), 0.5 - np.sin(t))
    X = np.stack([x1, x2], axis=1) + rng.normal(0, gurultu, (n, 2))
    return X, y

# ---------- Yardımcılar ----------
def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)               # kararlılık için en büyüğü çıkar
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

def kayip(logit, y):
    # ortalama çapraz entropi: -log p_doğru, örnekler üzerinde ortalama
    return -log_softmax(logit)[np.arange(len(y)), y].mean()

def dogruluk(logit, y):
    return (logit.argmax(axis=1) == y).mean()

# ---------- Parametreler: 2 -> 16 -> 16 -> 2 ----------
def baslat(boyutlar, rng):
    P = {}
    for k in range(1, len(boyutlar)):
        d_in, d_out = boyutlar[k - 1], boyutlar[k]
        P[f"W{k}"] = rng.standard_normal((d_out, d_in)) * np.sqrt(2.0 / d_in)   # He ölçeği (Ders 15)
        P[f"b{k}"] = np.zeros(d_out)
    return P

# ---------- İleri geçiş ----------
def ileri(P, X):
    Z1 = X @ P["W1"].T + P["b1"]        # (N,2)  @ (2,16)  -> (N,16)
    A1 = np.maximum(Z1, 0)              # ReLU                (N,16)
    Z2 = A1 @ P["W2"].T + P["b2"]       # (N,16) @ (16,16) -> (N,16)
    A2 = np.maximum(Z2, 0)              # ReLU                (N,16)
    Z3 = A2 @ P["W3"].T + P["b3"]       # (N,16) @ (16,2)  -> (N,2)  logit
    return Z3, (X, Z1, A1, Z2, A2)      # geri geçiş için ara değerleri sakla

# ---------- Geri geçiş ----------
def geri(P, cache, logit, y):
    X, Z1, A1, Z2, A2 = cache
    N = len(y)
    G3 = np.exp(log_softmax(logit))     # p
    G3[np.arange(N), y] -= 1.0          # p - y (one-hot çıkarma)
    G3 /= N                             # 1/N: ortalama kayıp (Ders 7)             (N,2)
    g = {}
    g["W3"] = G3.T @ A2                 # (2,N) @ (N,16)  -> (2,16)
    g["b3"] = G3.sum(axis=0)            #                    (2,)
    dA2 = G3 @ P["W3"]                  # (N,2) @ (2,16)  -> (N,16)
    dZ2 = dA2 * (Z2 > 0)                # ReLU geri geçişi: maske                  (N,16)
    g["W2"] = dZ2.T @ A1                # (16,N) @ (N,16) -> (16,16)
    g["b2"] = dZ2.sum(axis=0)           #                    (16,)
    dA1 = dZ2 @ P["W2"]                 # (N,16) @ (16,16)-> (N,16)
    dZ1 = dA1 * (Z1 > 0)                #                                          (N,16)
    g["W1"] = dZ1.T @ X                 # (16,N) @ (N,2)  -> (16,2)
    g["b1"] = dZ1.sum(axis=0)           #                    (16,)
    return g

# ---------- Gradyan denetimi ----------
def gradyan_denetimi(P, X, y, h=1e-6):
    logit, cache = ileri(P, X)
    g = geri(P, cache, logit, y)
    sonuc = {}
    for ad, deger in P.items():
        sayisal = np.zeros_like(deger)
        for i in np.ndindex(*deger.shape):
            eski = deger[i]
            deger[i] = eski + h; fp = kayip(ileri(P, X)[0], y)
            deger[i] = eski - h; fm = kayip(ileri(P, X)[0], y)
            deger[i] = eski
            sayisal[i] = (fp - fm) / (2 * h)
        a = g[ad]
        sonuc[ad] = np.linalg.norm(a - sayisal) / (np.linalg.norm(a) + np.linalg.norm(sayisal) + 1e-12)
    return sonuc

# ---------- Eğitim ----------
def egit(P, Xe, ye, Xd, yd, lr, epoch, yaz=True):
    gecmis = []
    for e in range(epoch + 1):
        logit, cache = ileri(P, Xe)                  # 1) ileri
        L = kayip(logit, ye)                         # 2) kayıp
        if e % 50 == 0 or e == epoch:                # izleme (doğrulama: gradyan yok)
            ld = kayip(ileri(P, Xd)[0], yd)
            gecmis.append((e, L, ld, dogruluk(logit, ye), dogruluk(ileri(P, Xd)[0], yd)))
            if yaz:
                print(f"epoch {e:4d}  eğitim kaybı {L:.4f}  doğrulama kaybı {ld:.4f}  "
                      f"eğitim doğr. {gecmis[-1][3]:.3f}  doğrulama doğr. {gecmis[-1][4]:.3f}")
        g = geri(P, cache, logit, ye)                # 3) geri
        for ad in P:                                 # 4) güncelle: p <- p - lr * gradyan
            P[ad] -= lr * g[ad]
    return gecmis

def hazirla():
    rng = np.random.default_rng(0)                           # sabit tohum: sonuç her çalıştırmada aynı
    X, y = iki_ay(500, 0.2, rng)
    Xe, ye, Xd, yd = X[:300], y[:300], X[300:], y[300:]      # eğitim: 300, doğrulama: 200
    P = baslat([2, 16, 16, 2], rng)
    P["W3"] *= 0.01                                          # çıkış katmanını küçük başlat: başlangıç kaybı ~ log 2
    return P, Xe, ye, Xd, yd

def main():
    P, Xe, ye, Xd, yd = hazirla()
    print("şekiller:", Xe.shape, ye.shape, Xd.shape, yd.shape)
    print("parametre sayısı:", sum(v.size for v in P.values()))
    logit, _ = ileri(P, Xe)
    print(f"başlangıç kaybı {kayip(logit, ye):.4f}  (log 2 = {np.log(2):.4f})")

    hata = gradyan_denetimi(P, Xe[:8], ye[:8])              # 8 örnekle küçük denetim
    print("göreli gradyan hatası:", {k: f"{v:.1e}" for k, v in hata.items()})
    assert max(hata.values()) < 1e-6, "gradyan hatalı!"

    egit(P, Xe, ye, Xd, yd, lr=0.5, epoch=600)

if __name__ == "__main__":
    main()
