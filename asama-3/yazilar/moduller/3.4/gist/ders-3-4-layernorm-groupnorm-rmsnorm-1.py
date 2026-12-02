import numpy as np
rng = np.random.default_rng(0)

# ---------- 1) Tek işlev, farklı eksenler ----------
def normalle(x, eksen, eps=1e-5):
    mu = x.mean(axis=eksen, keepdims=True)           # istatistik kümesi S üzerinden ortalama
    var = x.var(axis=eksen, keepdims=True)           # yanlı varyans (1/|S|)
    return (x - mu) / np.sqrt(var + eps)

def bn(x):    return normalle(x, (0, 2, 3))          # kanal başına: N, H, W üzerinden
def ln(x):    return normalle(x, (1, 2, 3))          # örnek başına: C, H, W üzerinden
def inorm(x): return normalle(x, (2, 3))             # örnek ve kanal başına: H, W üzerinden
def gn(x, G):
    N, C, H, W = x.shape
    xg = x.reshape(N, G, C // G, H, W)               # kanalları G gruba böl
    return normalle(xg, (2, 3, 4)).reshape(N, C, H, W)

N, C, H, W = 4, 6, 5, 5
x = rng.normal(3.0, 2.0, (N, C, H, W))
print("küme boyutu |S|   BN:", N*H*W, " LN:", C*H*W, " IN:", H*W, " GN(G=2):", (C//2)*H*W)
print("istatistik sayısı BN:", C, " LN:", N, " IN:", N*C, " GN(G=2):", N*2)

# Her yöntemde ortalaması 0 ve varyansı 1 olan kümeyi doğrula
print("BN kanal  ort max:", abs(bn(x).mean(axis=(0,2,3))).max().round(8), " var:", bn(x).var(axis=(0,2,3)).round(3))
print("LN örnek  ort max:", abs(ln(x).mean(axis=(1,2,3))).max().round(8), " var:", ln(x).var(axis=(1,2,3)).round(3))
print("IN ö+kanal ort max:", abs(inorm(x).mean(axis=(2,3))).max().round(8))
print("GN grup   ort max:", abs(gn(x,2).reshape(N,2,-1).mean(axis=2)).max().round(8))
print("GN(G=1) == LN :", np.allclose(gn(x, 1), ln(x)))
print("GN(G=C) == IN :", np.allclose(gn(x, C), inorm(x)))

# Batch'ten bağımsızlık: 0. örneği değiştir, 1. örneğin çıktısı değişiyor mu?
x2 = x.copy()
x2[0] = rng.normal(10.0, 5.0, (C, H, W))
for ad, fn in [("BN", bn), ("LN", ln), ("IN", inorm), ("GN", lambda t: gn(t, 2))]:
    print("örnek 0 değişince örnek 1 çıktı farkı %s: %.2e" % (ad, abs(fn(x)[1] - fn(x2)[1]).max()))

# ---------- 2) LayerNorm ve RMSNorm: ileri ve geri geçiş ----------
def sayisal_grad(f, a, h=1e-6):
    gr = np.zeros_like(a)
    it = np.nditer(a, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        eski = a[i]
        a[i] = eski + h; fp = f()
        a[i] = eski - h; fm = f()
        a[i] = eski
        gr[i] = (fp - fm) / (2 * h)
    return gr

class LayerNorm:
    def __init__(self, D, eps=1e-5):
        self.gamma, self.beta, self.eps = np.ones(D), np.zeros(D), eps
    def ileri(self, x):                                  # x: (..., D); son eksen üzerinden
        mu = x.mean(-1, keepdims=True)
        var = x.var(-1, keepdims=True)
        s = 1.0 / np.sqrt(var + self.eps)
        xh = (x - mu) * s
        self.onb = (xh, s)
        return self.gamma * xh + self.beta
    def geri(self, g):
        xh, s = self.onb
        ek = tuple(range(g.ndim - 1))                    # son eksen dışındaki eksenler
        self.dbeta = g.sum(axis=ek)
        self.dgamma = (g * xh).sum(axis=ek)
        gh = g * self.gamma
        return s * (gh - gh.mean(-1, keepdims=True) - xh * (gh * xh).mean(-1, keepdims=True))

class RMSNorm:
    def __init__(self, D, eps=1e-6):
        self.gamma, self.eps = np.ones(D), eps          # beta yok
    def ileri(self, x):
        ms = (x ** 2).mean(-1, keepdims=True)            # ortalama kare
        r = 1.0 / np.sqrt(ms + self.eps)
        xt = x * r                                       # ortalama çıkarma yok
        self.onb = (xt, r)
        return self.gamma * xt
    def geri(self, g):
        xt, r = self.onb
        ek = tuple(range(g.ndim - 1))
        self.dgamma = (g * xt).sum(axis=ek)
        gh = g * self.gamma
        return r * (gh - xt * (gh * xt).mean(-1, keepdims=True))   # ortalama terimi yok

xs = rng.normal(1.0, 2.0, (3, 4, 8))                     # (B, T, D): 3 cümle, 4 token, 8 öznitelik
w = rng.normal(size=xs.shape)                            # L = sum(w * y)
for ad, katman in [("LayerNorm", LayerNorm(8)), ("RMSNorm", RMSNorm(8))]:
    katman.gamma = rng.normal(1, 0.3, 8)
    if ad == "LayerNorm": katman.beta = rng.normal(0, 0.3, 8)
    L = lambda: (w * katman.ileri(xs)).sum()
    katman.ileri(xs); dx = katman.geri(w)
    print("%-9s dx hata: %.1e  dgamma hata: %.1e" % (ad, abs(dx - sayisal_grad(L, xs)).max(),
                                                   abs(katman.dgamma - sayisal_grad(L, katman.gamma)).max()))
    if ad == "LayerNorm": print("%-9s dbeta hata: %.1e" % (ad, abs(katman.dbeta - sayisal_grad(L, katman.beta)).max()))

# Ortalama kare = var + ort^2  ve  ortalaması 0 olan girdide RMSNorm == LayerNorm (beta=0)
v = rng.normal(2.0, 3.0, 8)
print("ortalama kare = var + ort^2 :", np.isclose((v**2).mean(), v.var() + v.mean()**2))
v0 = v - v.mean()
print("ort=0 iken RMSNorm == LayerNorm:", np.allclose(RMSNorm(8, 1e-12).ileri(v0), LayerNorm(8, 1e-12).ileri(v0)))
print("ort!=0 iken fark (max)         :", abs(RMSNorm(8, 1e-12).ileri(v) - LayerNorm(8, 1e-12).ileri(v)).max().round(3))

# ---------- 3) Ağırlık ölçeğine değişmezlik ----------
E = 1e-12                                                # değişmezlik için epsilon çok küçük
LNf  = lambda z: normalle(z, (-1,), E)                   # örnek başına, çıkış öznitelikleri üzerinden
RMSf = lambda z: z / np.sqrt((z**2).mean(-1, keepdims=True) + E)
BNf  = lambda z: normalle(z, (0,), E)                    # öznitelik başına, batch üzerinden
X = rng.normal(size=(8, 5)); Wm = rng.normal(size=(6, 5)); u = rng.normal(size=5)
def fark(norm, W2, X2=None):
    X2 = X if X2 is None else X2
    return abs(norm(X2 @ W2.T) - norm(X @ Wm.T)).max()
W_tum = 3 * Wm                                           # bütün W'yu 3 ile çarp
W_sat = Wm.copy(); W_sat[0] *= 3                         # yalnız bir satırı 3 ile çarp
X_orn = X.copy(); X_orn[0] *= 3                          # yalnız bir örneği 3 ile çarp
W_kay = Wm + np.ones((6, 1)) * u                         # her satıra aynı u'yu ekle
print("%-26s %9s %9s %9s" % ("değişiklik", "BN", "LN", "RMS"))
for ad, W2, X2 in [("W -> 3W", W_tum, None), ("tek satır w_k -> 3 w_k", W_sat, None),
                   ("tek örnek x_n -> 3 x_n", Wm, X_orn), ("her satıra aynı u ekle", W_kay, None)]:
    print("%-26s %9.1e %9.1e %9.1e" % (ad, fark(BNf, W2, X2), fark(LNf, W2, X2), fark(RMSf, W2, X2)))

# ---------- 4) Etkin öğrenme oranı: y = LN(W x), SGD ----------
Xd = rng.normal(size=(16, 3)); Td = rng.normal(size=(16, 4))
Wd = rng.normal(size=(4, 3)); eta = 0.5
norm_gecmisi, kare_toplam, ic_carpim = [], 0.0, []
n0 = np.sum(Wd ** 2)
for adim in range(301):
    z = Xd @ Wd.T
    mu = z.mean(1, keepdims=True); s = 1 / np.sqrt(z.var(1, keepdims=True) + E)
    zh = (z - mu) * s                                    # LN çıkışı (gamma=1, beta=0)
    g = (zh - Td) / len(Xd)                              # dL/dzh, L = 0.5*mean(sum (zh - T)^2)
    dz = s * (g - g.mean(1, keepdims=True) - zh * (g * zh).mean(1, keepdims=True))
    dW = dz.T @ Xd
    norm_gecmisi.append(np.sqrt(np.sum(Wd ** 2)))
    ic_carpim.append(abs(np.sum(Wd * dW)))               # <W, grad> sıfır olmalı
    kare_toplam += eta ** 2 * np.sum(dW ** 2)
    if adim in (0, 50, 100, 200, 300):
        print("adım %3d  ||W|| = %.4f  etkin oran = eta/||W||^2 = %.4f  kayıp = %.4f" % (
            adim, norm_gecmisi[-1], eta / norm_gecmisi[-1] ** 2, 0.5 * np.sum((zh - Td) ** 2) / len(Xd)))
    Wd = Wd - eta * dW
print("max |<W, grad>| : %.1e" % max(ic_carpim))
print("||W_301||^2 = %.6f ; ||W_0||^2 + eta^2*toplam||grad||^2 = %.6f" % (np.sum(Wd**2), n0 + kare_toplam))

# ---------- 5) Pre-norm ve post-norm: artık akımın büyüklüğü ----------
D, DERINLIK = 64, 12
Wa = [rng.normal(0, np.sqrt(2 / D), (D, D)) for _ in range(DERINLIK)]
Wb = [rng.normal(0, np.sqrt(1 / D), (D, D)) for _ in range(DERINLIK)]
F = lambda h, i: np.maximum(h @ Wa[i].T, 0) @ Wb[i].T    # alt blok: doğrusal-ReLU-doğrusal
LN1 = lambda h: normalle(h, (-1,), 1e-5)
xp = xq = rng.normal(size=(32, D))
std_pre, std_post = [], []                               # her bloktan sonra akımın std'si
for i in range(DERINLIK):
    xp = xp + F(LN1(xp), i)                              # pre-norm : x + F(LN(x))
    xq = LN1(xq + F(xq, i))                              # post-norm: LN(x + F(x))
    std_pre.append(xp.std()); std_post.append(xq.std())
    if i in (0, 2, 5, 8, 11):
        print("blok %2d  std(pre-norm akımı) = %.2f   std(post-norm akımı) = %.2f" % (i + 1, xp.std(), xq.std()))
