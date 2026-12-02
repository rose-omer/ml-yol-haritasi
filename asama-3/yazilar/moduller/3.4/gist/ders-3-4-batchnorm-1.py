import numpy as np

class BatchNorm:
    """Kanal ekseni 1 olan (N,C) ya da (N,C,H,W) girdi için BatchNorm."""
    def __init__(self, C, eps=1e-5, momentum=0.1):
        self.gamma = np.ones(C)            # ölçek parametresi, ilk değer 1
        self.beta = np.zeros(C)            # kayma parametresi, ilk değer 0
        self.eps, self.momentum = eps, momentum
        self.run_mean = np.zeros(C)        # hareketli ortalama (buffer, eğitilmez)
        self.run_var = np.ones(C)          # hareketli varyans (buffer)
        self.egitim = True                 # True: train() modu, False: eval() modu

    def _eksen(self, x):
        # Kanal dışındaki bütün eksenler üzerinden istatistik alınır.
        ek = tuple(i for i in range(x.ndim) if i != 1)
        sekil = [1] * x.ndim
        sekil[1] = x.shape[1]              # parametreleri x ile broadcast etmek için
        return ek, tuple(sekil)

    def ileri(self, x):
        ek, sk = self._eksen(x)
        if self.egitim:
            mu = x.mean(axis=ek, keepdims=True)          # batch ortalaması
            var = x.var(axis=ek, keepdims=True)          # yanlı varyans (1/m)
            m = x.size // x.shape[1]                     # kanal başına değer sayısı
            a = self.momentum
            self.run_mean = (1 - a) * self.run_mean + a * mu.reshape(-1)
            # PyTorch hareketli varyansa yansız (m/(m-1)) tahmini koyar
            self.run_var = (1 - a) * self.run_var + a * var.reshape(-1) * m / (m - 1)
            s = 1.0 / np.sqrt(var + self.eps)            # s = 1/sqrt(var+eps)
            xh = (x - mu) * s                            # normalleştirilmiş değer
            self.onbellek = (xh, s)                      # geri geçiş için sakla
        else:
            mu = self.run_mean.reshape(sk)               # çıkarımda sabit istatistik
            var = self.run_var.reshape(sk)
            xh = (x - mu) / np.sqrt(var + self.eps)
        return self.gamma.reshape(sk) * xh + self.beta.reshape(sk)

    def geri(self, g):
        """Kısa formül: dx = s*(gh - ort(gh) - xh*ort(gh*xh)), gh = gamma*g."""
        xh, s = self.onbellek
        ek, sk = self._eksen(g)
        self.dbeta = g.sum(axis=ek)                      # dL/dbeta  = toplam g
        self.dgamma = (g * xh).sum(axis=ek)              # dL/dgamma = toplam g*xh
        gh = g * self.gamma.reshape(sk)                  # dL/dxh
        return s * (gh - gh.mean(axis=ek, keepdims=True)
                    - xh * (gh * xh).mean(axis=ek, keepdims=True))

    def geri_graf(self, g):
        """Aynı sonuç, hesap grafının düğümlerini tek tek geçerek."""
        xh, s = self.onbellek
        ek, sk = self._eksen(g)
        m = g.size // g.shape[1]
        d = xh / s                                       # d = x - mu
        gh = g * self.gamma.reshape(sk)                  # dL/dxh
        dd = gh * s                                      # d'ye doğrudan yol
        ds = (gh * d).sum(axis=ek, keepdims=True)        # dL/ds
        dv = -0.5 * s**3 * ds                            # dL/dvar
        dd = dd + dv * 2 * d / m                         # var üzerinden gelen yol
        dmu = -dd.sum(axis=ek, keepdims=True)            # dL/dmu
        return dd + dmu / m                              # x'e doğrudan + mu yolu

def sayisal_grad(f, x, h=1e-6):
    """Merkezi farkla df/dx; x'in her elemanını sırayla oynatır."""
    gr = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        eski = x[i]
        x[i] = eski + h; fp = f()
        x[i] = eski - h; fm = f()
        x[i] = eski
        gr[i] = (fp - fm) / (2 * h)
    return gr

rng = np.random.default_rng(0)

# ---- 1) Gradyan denetimi (N,C) ----
bn = BatchNorm(3)
bn.gamma = rng.normal(1, 0.3, 3); bn.beta = rng.normal(0, 0.3, 3)
x = rng.normal(2.0, 3.0, (6, 3))
w = rng.normal(size=(6, 3))            # sabit rastgele ağırlık: L = sum(w*y)
# Dikkat: L = sum(y) alınırsa dL/dx tam sıfır çıkar (BN çıktısının toplamı hep sabit).
L = lambda: (w * bn.ileri(x)).sum()
y = bn.ileri(x)
dx = bn.geri(w)
dxg = bn.geri_graf(w)                  # önbellek sayısal türevden önce kullanılmalı
print("dx graf  vs kısa     :", np.abs(dxg - dx).max())
print("dx kısa  vs sayısal  :", np.abs(dx - sayisal_grad(L, x)).max())
print("dgamma vs sayısal    :", np.abs(bn.dgamma - sayisal_grad(L, bn.gamma)).max())
print("dbeta  vs sayısal    :", np.abs(bn.dbeta - sayisal_grad(L, bn.beta)).max())
print("sum_i dx_i (kanal başı):", dx.sum(axis=0).round(12))

# ---- 2) Evrişim biçimi (N,C,H,W): istatistik N,H,W üzerinden ----
bc = BatchNorm(4)
xc = rng.normal(5.0, 2.0, (8, 4, 5, 5))
yc = bc.ileri(xc)
print("conv y ortalama (kanal):", yc.mean(axis=(0, 2, 3)).round(6))
print("conv y varyans  (kanal):", yc.var(axis=(0, 2, 3)).round(4))
print("kanal başı m = N*H*W   :", 8 * 5 * 5)
xs = rng.normal(size=(2, 4, 3, 3)); ws = rng.normal(size=xs.shape)
bc2 = BatchNorm(4); bc2.gamma = rng.normal(1, .2, 4)
Lc = lambda: (ws * bc2.ileri(xs)).sum()
bc2.ileri(xs); dxc = bc2.geri(ws)
print("conv dx vs sayısal    :", np.abs(dxc - sayisal_grad(Lc, xs)).max())

# ---- 3) Hareketli ortalamalar ve eğitim/çıkarım farkı ----
bn2 = BatchNorm(1)
for _ in range(100):                                   # gerçek dağılım: N(3, 2^2)
    bn2.ileri(rng.normal(3.0, 2.0, (32, 1)))
print("run_mean:", bn2.run_mean.round(3), " run_var:", bn2.run_var.round(3), "(beklenen 3 ve 4)")
a = np.array([[3.0]])
b1 = np.vstack([a, rng.normal(3, 2, (31, 1))])         # aynı örnek, farklı komşular
b2 = np.vstack([a, rng.normal(9, 2, (31, 1))])
bn2.egitim = True
print("train: aynı örnek, iki batch ->", bn2.ileri(b1)[0].round(3), bn2.ileri(b2)[0].round(3))
bn2.egitim = False
print("eval : aynı örnek, iki batch ->", bn2.ileri(b1)[0].round(3), bn2.ileri(b2)[0].round(3))

# ---- 4) BatchNorm öncesi sapma gereksizdir ----
W = rng.normal(size=(5, 3)); xin = rng.normal(size=(16, 5))
b_a, b_b = np.zeros(3), np.array([10.0, -4.0, 7.0])
bn3 = BatchNorm(3)
ya = bn3.ileri(xin @ W + b_a); yb = bn3.ileri(xin @ W + b_b)
print("sapma değişince çıktı farkı:", np.abs(ya - yb).max())
dz = bn3.geri(rng.normal(size=ya.shape))               # dL/d(W x + b)
print("dL/db = sum_i dz_i        :", dz.sum(axis=0).round(12))
