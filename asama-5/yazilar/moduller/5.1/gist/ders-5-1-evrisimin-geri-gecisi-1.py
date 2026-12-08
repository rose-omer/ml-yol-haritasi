"""Ders 0003 — Evrişim ve havuzlamanın geri geçişi.

Bölümler:
  1. Elle örnek: 3x3 girdi, 2x2 çekirdek; dL/dW, dL/db, dL/dX döngüyle
  2. NumPy Conv2d (im2col / col2im) ileri ve geri; formül yolu (seyreltme + çevirme)
     ve torch.autograd ile karşılaştırma (adım, dolgu, kalanlı boy)
  3. Sayısal gradyan denetimi (merkezi fark) ve eps taraması (PNG)
  4. Transpoze evrişim = girdi gradyanı (açık M matrisi, conv_transpose2d)
  5. MaxPool2d ileri ve geri; eşitlik davranışı; örtüşen pencere
  6. AvgPool2d geri geçişi
  7. Bellek: geri geçiş için saklanan tensörler
Yalnız CPU, yaklaşık 10 saniye. Tohum sabit. Hesaplar float64.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                          # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)                 # tohum sabit
torch.manual_seed(0)
np.set_printoptions(precision=4, suppress=True)
ESIK = 1e-10                                   # float64 analitik karşılaştırma eşiği
ESIK_SAYISAL = 1e-7                            # merkezi fark eşiği


def goreli(a, b):
    """Göreli hata ||a - b|| / ||b||."""
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def tt(a):
    """NumPy dizisini gradyan isteyen float64 tensöre çevir."""
    return torch.tensor(a, dtype=torch.float64, requires_grad=True)


def cikis_boyu(H, k, s, p):
    """PyTorch Conv2d formülü (genişletme 1): floor((H + 2p - k) / s) + 1."""
    return (H + 2 * p - k) // s + 1


def dolgu(x, p):
    """(N, C, H, W) tensörünün iki uzamsal ekseninin iki yanına p sıfır ekle."""
    return np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))


# ------------------------------------------------------------- im2col yolu
def im2col(xp, k, s, Ho, Wo):
    """Dolgulu girdiden yama matrisi. Satır: (n, i, j); sütun: (c, u, v)."""
    N, C = xp.shape[:2]
    cols = np.empty((N, C, k, k, Ho, Wo))
    for u in range(k):
        for v in range(k):
            # (u, v) çekirdek konumunun bütün çıkış konumlarında gördüğü girdiler
            cols[:, :, u, v] = xp[:, :, u:u + s * Ho:s, v:v + s * Wo:s]
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * Ho * Wo, C * k * k)


def col2im(dcols, xp_shape, k, s, Ho, Wo):
    """im2col'un eşleniği: her yama satırını geldiği yere geri TOPLA."""
    N, C = xp_shape[:2]
    d = dcols.reshape(N, Ho, Wo, C, k, k).transpose(0, 3, 4, 5, 1, 2)
    dxp = np.zeros(xp_shape)
    for u in range(k):
        for v in range(k):
            dxp[:, :, u:u + s * Ho:s, v:v + s * Wo:s] += d[:, :, u, v]   # += : örtüşme toplanır
    return dxp


class Conv2dNP:
    """NumPy evrişim katmanı (çapraz korelasyon), adım s, dolgu p."""

    def __init__(self, W, b, s=1, p=0):
        self.W, self.b, self.s, self.p = W, b, s, p

    def ileri(self, x):
        N, C, H, Wd = x.shape
        Co, _, k, _ = self.W.shape
        Ho, Wo = cikis_boyu(H, k, self.s, self.p), cikis_boyu(Wd, k, self.s, self.p)
        xp = dolgu(x, self.p)
        cols = im2col(xp, k, self.s, Ho, Wo)            # (N Ho Wo, C k k)
        self.saklanan = (cols, xp.shape, x.shape)       # dW için girdi (yama biçiminde) gerekir
        y = cols @ self.W.reshape(Co, -1).T + self.b    # (N Ho Wo, Co)
        return y.reshape(N, Ho, Wo, Co).transpose(0, 3, 1, 2)

    def geri(self, g):
        cols, xp_shape, (N, C, H, Wd) = self.saklanan
        Co, _, k, _ = self.W.shape
        _, _, Ho, Wo = g.shape
        gm = g.transpose(0, 2, 3, 1).reshape(-1, Co)    # (N Ho Wo, Co)
        dW = (gm.T @ cols).reshape(self.W.shape)        # batch ve konum üzerinden toplam
        db = gm.sum(axis=0)                             # uzamsal + batch toplamı
        dcols = gm @ self.W.reshape(Co, -1)             # (N Ho Wo, C k k)
        dxp = col2im(dcols, xp_shape, k, self.s, Ho, Wo)
        p = self.p
        dx = dxp[:, :, p:p + H, p:p + Wd]               # dolgunun gradyanı atılır (kırpma)
        return dx, dW, db


# ------------------------------------------------------- türetme (formül) yolu
def seyrelt(g, s):
    """Gradyanın elemanları arasına s-1 sıfır serpiştir (dilate)."""
    N, C, Ho, Wo = g.shape
    gd = np.zeros((N, C, s * (Ho - 1) + 1, s * (Wo - 1) + 1))
    gd[:, :, ::s, ::s] = g
    return gd


def geri_formul(x, W, g, s, p):
    """dW = X ile seyreltilmiş G'nin korelasyonu; dX = seyreltilmiş G'nin çevrilmiş W ile tam evrişimi."""
    N, C, H, Wd = x.shape
    k = W.shape[2]
    xp = dolgu(x, p)
    gd = seyrelt(g, s)
    Hd, Wdd = gd.shape[2:]
    dW = np.empty_like(W)
    for u in range(k):
        for v in range(k):
            dW[:, :, u, v] = np.einsum("noab,ncab->oc", gd, xp[:, :, u:u + Hd, v:v + Wdd])
    gdp = np.pad(gd, ((0, 0), (0, 0), (k - 1, k - 1), (k - 1, k - 1)))   # tam (full) için k-1 dolgu
    Wf = W[:, :, ::-1, ::-1]                                             # 180 derece çevir
    Hf, Wf_ = Hd + k - 1, Wdd + k - 1                                    # = s(Ho-1)+k
    dxp = np.zeros(xp.shape)
    for u in range(k):
        for v in range(k):
            # kanal rolleri yer değiştirir: toplam çıkış kanalı o üzerinden
            dxp[:, :, :Hf, :Wf_] += np.einsum("noab,oc->ncab", gdp[:, :, u:u + Hf, v:v + Wf_], Wf[:, :, u, v])
    return dxp[:, :, p:p + H, p:p + Wd], dW, g.sum(axis=(0, 2, 3)), xp.shape[2] - Hf


# ---------------------------------------------------------------- havuzlama
def maxpool_ileri(x, k, s):
    N, C, H, Wd = x.shape
    Ho, Wo = (H - k) // s + 1, (Wd - k) // s + 1
    pen = np.empty((N, C, Ho, Wo, k * k))
    for u in range(k):
        for v in range(k):
            pen[..., u * k + v] = x[:, :, u:u + s * Ho:s, v:v + s * Wo:s]
    idx = pen.argmax(axis=-1)                    # eşitlikte satır öncelikli İLK konum
    y = np.take_along_axis(pen, idx[..., None], axis=-1)[..., 0]
    return y, idx


def maxpool_geri(g, idx, x_shape, k, s):
    dx = np.zeros(x_shape)
    Ho, Wo = g.shape[2:]
    for u in range(k):
        for v in range(k):
            dx[:, :, u:u + s * Ho:s, v:v + s * Wo:s] += g * (idx == u * k + v)   # yalnız en büyüğe
    return dx


def avgpool_ileri(x, k, s):
    Ho, Wo = (x.shape[2] - k) // s + 1, (x.shape[3] - k) // s + 1
    y = np.zeros(x.shape[:2] + (Ho, Wo))
    for u in range(k):
        for v in range(k):
            y += x[:, :, u:u + s * Ho:s, v:v + s * Wo:s]
    return y / (k * k)


def avgpool_geri(g, x_shape, k, s):
    dx = np.zeros(x_shape)
    Ho, Wo = g.shape[2:]
    for u in range(k):
        for v in range(k):
            dx[:, :, u:u + s * Ho:s, v:v + s * Wo:s] += g / (k * k)    # pencereye eşit pay
    return dx


def sayisal_gradyan(f, a, eps):
    """Merkezi fark: (f(a + eps e_i) - f(a - eps e_i)) / (2 eps), her eleman için."""
    gr = np.zeros_like(a)
    it = np.nditer(a, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        eski = a[i]
        a[i] = eski + eps
        fp = f()
        a[i] = eski - eps
        fm = f()
        a[i] = eski
        gr[i] = (fp - fm) / (2 * eps)
    return gr


# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek: 3x3 girdi, 2x2 çekirdek ===")
X = np.arange(9.0).reshape(3, 3)
W = np.array([[0.0, 1.0], [2.0, 3.0]])
G = np.array([[1.0, -1.0], [0.0, 2.0]])          # dL/dY (L = sum G * Y)
Y = np.array([[np.sum(W * X[i:i + 2, j:j + 2]) for j in range(2)] for i in range(2)])
print("Y =\n", Y)
dW = np.array([[np.sum(G * X[u:u + 2, v:v + 2]) for v in range(2)] for u in range(2)])
Gp = np.pad(G, 1)                                 # tam evrişim için k-1 = 1 dolgu
Wf = W[::-1, ::-1]
dX = np.array([[np.sum(Gp[p:p + 2, q:q + 2] * Wf) for q in range(3)] for p in range(3)])
print("dL/dW =\n", dW, "\ndL/db =", G.sum(), "\nG dolgulu =\n", Gp, "\nW çevrilmiş =\n", Wf, "\ndL/dX =\n", dX)
L = np.sum(G * Y)
print(f"L = {L:.0f}, <dW, W> = {np.sum(dW * W):.0f}, <dX, X> = {np.sum(dX * X):.0f}")
Xt, Wt, bt = tt(X[None, None]), tt(W[None, None]), tt(np.zeros(1))
(torch.sum(torch.tensor(G) * F.conv2d(Xt, Wt, bt))).backward()
print("autograd dW =\n", Wt.grad[0, 0].numpy(), "\nautograd dX =\n", Xt.grad[0, 0].numpy(), "\nautograd db =", bt.grad.numpy())
print("elle = autograd ?", np.array_equal(dW, Wt.grad[0, 0].numpy()), np.array_equal(dX, Xt.grad[0, 0].numpy()))
# 1B adımlı örnek: x = (1..5), w = (1, 0, -1), p = 1, s = 2, g = (1, 2, -1)
x1d, w1d, g1d = np.arange(1.0, 6.0), np.array([1.0, 0.0, -1.0]), np.array([1.0, 2.0, -1.0])
gd1 = np.zeros(5)
gd1[::2] = g1d                                    # seyreltme: s(Ho-1)+1 = 5
gdp1 = np.pad(gd1, 2)                             # tam evrişim için k-1 = 2 dolgu
dxp1 = np.array([np.sum(gdp1[a:a + 3] * w1d[::-1]) for a in range(7)])
xt1, wt1 = tt(x1d[None, None]), tt(w1d[None, None])
y1d = F.conv1d(xt1, wt1, stride=2, padding=1)
(y1d * torch.tensor(g1d)).sum().backward()
print("1B: y =", y1d.detach().numpy().ravel(), " g seyreltilmiş =", gd1, " dX dolgulu =", dxp1, " dX =", dxp1[1:6])
print("1B autograd: dX =", xt1.grad.numpy().ravel(), " dW =", wt1.grad.numpy().ravel())

# ---------------------------------------------------------------- 2
print("\n=== 2. NumPy Conv2d: im2col, formül yolu ve autograd ===")
ayarlar = [  # (N, C_in, C_out, H, W, k, s, p)
    (2, 3, 4, 7, 7, 3, 1, 0),
    (2, 3, 4, 7, 7, 3, 1, 1),
    (2, 3, 4, 8, 8, 3, 2, 1),     # (8 + 2 - 3) % 2 = 1: son satır hiç kullanılmaz
    (3, 2, 5, 9, 6, 3, 2, 0),
    (1, 4, 2, 10, 10, 5, 3, 2),
]
en_buyuk = 0.0
for (N, Ci, Co, H, Wd, k, s, p) in ayarlar:
    x = rng.normal(size=(N, Ci, H, Wd))
    Wk = rng.normal(size=(Co, Ci, k, k))
    b = rng.normal(size=Co)
    kat = Conv2dNP(Wk, b, s, p)
    y = kat.ileri(x)
    g = rng.normal(size=y.shape)
    dx, dWk, db = kat.geri(g)
    dx2, dW2, db2, kullanilmayan = geri_formul(x, Wk, g, s, p)
    xt, wt, btt = tt(x), tt(Wk), tt(b)
    yt = F.conv2d(xt, wt, btt, stride=s, padding=p)
    (yt * torch.tensor(g)).sum().backward()
    h = [goreli(y, yt.detach().numpy()),
         goreli(dx, xt.grad.numpy()), goreli(dWk, wt.grad.numpy()), goreli(db, btt.grad.numpy()),
         goreli(dx2, dx), goreli(dW2, dWk), goreli(db2, db)]
    en_buyuk = max(en_buyuk, max(h))
    oran = kat.saklanan[0].size / x.size
    print(f"X{x.shape} W{Wk.shape} s={s} p={p} -> Y{y.shape} | kullanılmayan dolgulu satır: {kullanilmayan} | yama/girdi eleman oranı {oran:.2f}")
    print("   ileri {:.1e} | im2col-autograd dX {:.1e} dW {:.1e} db {:.1e} | formül-im2col dX {:.1e} dW {:.1e} db {:.1e}".format(*h))
print(f"en büyük göreli fark {en_buyuk:.1e} < {ESIK:g} ? {en_buyuk < ESIK}")

# ---------------------------------------------------------------- 3
print("\n=== 3. Sayısal gradyan denetimi (L = sum G * sin(Y)) ===")
N, Ci, Co, H, Wd, k, s, p = 2, 2, 3, 6, 6, 3, 2, 1
x = rng.normal(size=(N, Ci, H, Wd))
Wk = rng.normal(size=(Co, Ci, k, k))
b = rng.normal(size=Co)
kat = Conv2dNP(Wk, b, s, p)
Gs = rng.normal(size=(N, Co, cikis_boyu(H, k, s, p), cikis_boyu(Wd, k, s, p)))


def kayip():
    return float(np.sum(Gs * np.sin(kat.ileri(x))))


y = kat.ileri(x)
dx, dWk, db = kat.geri(Gs * np.cos(y))           # dL/dY = G cos(Y)
eps = 1e-5
hx = goreli(sayisal_gradyan(kayip, x, eps), dx)
hw = goreli(sayisal_gradyan(kayip, Wk, eps), dWk)
hb = goreli(sayisal_gradyan(kayip, b, eps), db)
print(f"eps={eps:g}: göreli hata dX {hx:.1e}, dW {hw:.1e}, db {hb:.1e}  (< {ESIK_SAYISAL:g} ? {max(hx, hw, hb) < ESIK_SAYISAL})")
epsler = np.logspace(-1, -12, 23)
hatalar = [goreli(sayisal_gradyan(kayip, Wk, e), dWk) for e in epsler]
i_min = int(np.argmin(hatalar))
print(f"eps taraması: en küçük hata {hatalar[i_min]:.1e} (eps={epsler[i_min]:.1e}); eps=1e-1: {hatalar[0]:.1e}; eps=1e-12: {hatalar[-1]:.1e}")
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.loglog(epsler, hatalar, "o-", color="#1f5fbf", label="ölçülen göreli hata (dL/dW)")
ax.loglog(epsler, epsler ** 2 * hatalar[0] / epsler[0] ** 2, "--", color="#c2571a", label=r"$\propto \varepsilon^2$ (kesme)")
ax.loglog(epsler, 1e-16 / epsler * hatalar[-1] / (1e-16 / epsler[-1]), ":", color="#1a7f37", label=r"$\propto u/\varepsilon$ (yuvarlama)")
ax.set_xlabel(r"adım $\varepsilon$")
ax.set_ylabel("göreli hata")
ax.set_ylim(1e-13, 1)
ax.legend(fontsize=8)
ax.set_title("Merkezi fark: kesme ve yuvarlama hatası", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0003_sayisal_gradyan_eps.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 4
print("\n=== 4. Transpoze evrişim = girdi gradyanı ===")
H, k, s, p = 4, 3, 2, 1
Wk1 = rng.normal(size=(1, 1, k, k))
Ho = cikis_boyu(H, k, s, p)
M = np.zeros((Ho * Ho, H * H))                    # evrişim matrisi: y = M x
for j in range(H * H):
    e = np.zeros(H * H)
    e[j] = 1.0
    M[:, j] = F.conv2d(torch.tensor(e.reshape(1, 1, H, H)), torch.tensor(Wk1), stride=s, padding=p).numpy().ravel()
print("M şekli:", M.shape, " sıfır olmayan eleman:", int(np.count_nonzero(M)), "/", M.size)
x1 = rng.normal(size=(1, 1, H, H))
g1 = rng.normal(size=(1, 1, Ho, Ho))
xt = tt(x1)
(F.conv2d(xt, torch.tensor(Wk1), stride=s, padding=p) * torch.tensor(g1)).sum().backward()
op = (H + 2 * p - k) % s                          # output_padding: kalan satır
z = F.conv_transpose2d(torch.tensor(g1), torch.tensor(Wk1), stride=s, padding=p, output_padding=op).numpy()
z0 = F.conv_transpose2d(torch.tensor(g1), torch.tensor(Wk1), stride=s, padding=p).shape
print(f"output_padding={op}; olmadan çıkış {tuple(z0)}, ile {z.shape}")
print(f"|M^T g - X.grad| göreli {goreli((M.T @ g1.ravel()).reshape(H, H), xt.grad.numpy()[0, 0]):.1e}, "
      f"|conv_transpose2d(g) - X.grad| göreli {goreli(z, xt.grad.numpy()):.1e}")
# çok kanallı: ayar 3 ile aynı şekiller
N, Ci, Co, H, Wd, k, s, p = 2, 3, 4, 8, 8, 3, 2, 1
x = rng.normal(size=(N, Ci, H, Wd))
Wk = rng.normal(size=(Co, Ci, k, k))
xt = tt(x)
yt = F.conv2d(xt, torch.tensor(Wk), stride=s, padding=p)
g = torch.randn(yt.shape, dtype=torch.float64)
(yt * g).sum().backward()
z = F.conv_transpose2d(g, torch.tensor(Wk), stride=s, padding=p, output_padding=(H + 2 * p - k) % s)
print(f"çok kanallı: conv_transpose2d ağırlığı {tuple(Wk.shape)} (C_out, C_in, k, k), çıkış {tuple(z.shape)}, "
      f"göreli fark {goreli(z.numpy(), xt.grad.numpy()):.1e} < {ESIK:g} ? {goreli(z.numpy(), xt.grad.numpy()) < ESIK}")

# ---------------------------------------------------------------- 5
print("\n=== 5. MaxPool2d ===")
Xm = np.array([[1.0, 3, 2, 0],
               [4, 2, 1, 1],
               [0, 1, 5, 5],
               [2, 1, 3, 1]])[None, None]
Gm = np.array([[1.0, 2], [3, 4]])[None, None]
ym, idx = maxpool_ileri(Xm, 2, 2)
dxm = maxpool_geri(Gm, idx, Xm.shape, 2, 2)
print("Y =\n", ym[0, 0], "\npencere içi indis (u*k+v) =\n", idx[0, 0], "\nNumPy dX =\n", dxm[0, 0])
xt = tt(Xm)
(F.max_pool2d(xt, 2, 2) * torch.tensor(Gm)).sum().backward()
print("torch max_pool2d dX =\n", xt.grad[0, 0].numpy())
xt2 = tt(Xm)
pen = xt2.unfold(2, 2, 2).unfold(3, 2, 2)          # (1, 1, 2, 2, 2, 2) pencereler
(pen.amax(dim=(-2, -1)) * torch.tensor(Gm)).sum().backward()
print("torch amax dX =\n", xt2.grad[0, 0].numpy())
xs = Xm.copy()
sm = sayisal_gradyan(lambda: float(np.sum(Gm * maxpool_ileri(xs, 2, 2)[0])), xs, 1e-6)
print("sayısal (merkezi fark) dX =\n", sm[0, 0])
# örtüşen pencere (k=3, s=2), rastgele sürekli girdi: eşitlik yok
x = rng.normal(size=(2, 3, 9, 9))
y, idx = maxpool_ileri(x, 3, 2)
g = rng.normal(size=y.shape)
dx = maxpool_geri(g, idx, x.shape, 3, 2)
xt = tt(x)
yt = F.max_pool2d(xt, 3, 2)
(yt * torch.tensor(g)).sum().backward()
xs = x.copy()
num = sayisal_gradyan(lambda: float(np.sum(g * maxpool_ileri(xs, 3, 2)[0])), xs, 1e-6)
sayac = np.zeros(x.shape)
for u in range(3):
    for v in range(3):
        sayac[:, :, u:u + 2 * 4:2, v:v + 2 * 4:2] += (idx == u * 3 + v)
print(f"örtüşen k=3 s=2: Y{y.shape}; ileri {goreli(y, yt.detach().numpy()):.1e}, dX-autograd {goreli(dx, xt.grad.numpy()):.1e}, "
      f"dX-sayısal {goreli(dx, num):.1e}; birden çok pencerenin en büyüğü olan girdi: {int((sayac > 1).sum())}, en çok {int(sayac.max())} pencere")

# ---------------------------------------------------------------- 6
print("\n=== 6. AvgPool2d ===")
dxa = avgpool_geri(Gm, Xm.shape, 2, 2)
print("elle örnek dX (G/4) =\n", dxa[0, 0])
y = avgpool_ileri(x, 3, 2)
dx = avgpool_geri(g, x.shape, 3, 2)
xt = tt(x)
yt = F.avg_pool2d(xt, 3, 2)
(yt * torch.tensor(g)).sum().backward()
xs = x.copy()
num = sayisal_gradyan(lambda: float(np.sum(g * avgpool_ileri(xs, 3, 2))), xs, 1e-6)
print(f"örtüşen k=3 s=2: ileri {goreli(y, yt.detach().numpy()):.1e}, dX-autograd {goreli(dx, xt.grad.numpy()):.1e}, dX-sayısal {goreli(dx, num):.1e}")

fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.3))
for a_, veri, baslik in [(axs[0], x[0, 0], "girdi X (9×9)"),
                         (axs[1], sayac[0, 0], "max: kaç pencerenin\nen büyüğü (k=3, s=2)"),
                         (axs[2], avgpool_geri(np.ones((1, 1, 4, 4)), (1, 1, 9, 9), 3, 2)[0, 0] * 9,
                          "avg: kaç pencereye giriyor\n(G=1 iken dX·9)")]:
    im = a_.imshow(veri, cmap="viridis")
    a_.set_title(baslik, fontsize=9)
    a_.set_xticks([])
    a_.set_yticks([])
    fig.colorbar(im, ax=a_, fraction=0.046)
fig.tight_layout()
fig.savefig(CIKTI / "0003_havuzlama_gradyan.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 7
print("\n=== 7. Bellek: geri geçiş için saklanan tensörler ===")
torch.manual_seed(0)
conv1 = torch.nn.Conv2d(3, 16, 3, padding=1)
conv2 = torch.nn.Conv2d(16, 32, 3, padding=1)
xb = torch.randn(8, 3, 32, 32)
y1 = conv1(xb)
print("Conv2d grad_fn:", type(y1.grad_fn).__name__,
      {a: tuple(getattr(y1.grad_fn, a).shape) for a in dir(y1.grad_fn) if a.startswith("_saved_") and torch.is_tensor(getattr(y1.grad_fn, a))})
pr = torch.relu(y1)
print("ReLU grad_fn:", type(pr.grad_fn).__name__,
      {a: tuple(getattr(pr.grad_fn, a).shape) for a in dir(pr.grad_fn) if a.startswith("_saved_") and torch.is_tensor(getattr(pr.grad_fn, a))})
pm = F.max_pool2d(y1, 2)
print("MaxPool2d grad_fn:", type(pm.grad_fn).__name__,
      {a: (tuple(getattr(pm.grad_fn, a).shape), str(getattr(pm.grad_fn, a).dtype)) for a in dir(pm.grad_fn)
       if a.startswith("_saved_") and torch.is_tensor(getattr(pm.grad_fn, a))})
pa = F.avg_pool2d(y1, 2)
print("AvgPool2d grad_fn:", type(pa.grad_fn).__name__,
      {a: tuple(getattr(pa.grad_fn, a).shape) for a in dir(pa.grad_fn) if a.startswith("_saved_") and torch.is_tensor(getattr(pa.grad_fn, a))})
parametre = {q.data_ptr() for q in list(conv1.parameters()) + list(conv2.parameters())}


def olc(N, grad=True):
    """Küçük ağın ileri geçişinde saklanan tensörleri say (parametre hariç, aynı bellek bir kez)."""
    gorulen = {}

    def paketle(t):
        if t.data_ptr() not in parametre:
            gorulen[t.data_ptr()] = (tuple(t.shape), str(t.dtype).replace("torch.", ""), t.numel() * t.element_size())
        return t
    xb = torch.randn(N, 3, 32, 32)
    with torch.autograd.graph.saved_tensors_hooks(paketle, lambda t: t), torch.set_grad_enabled(grad):
        h = F.max_pool2d(torch.relu(conv1(xb)), 2)
        conv2(h).sum()
    return gorulen


for N in (8, 16):
    kayit = olc(N)
    print(f"N={N}: saklanan {len(kayit)} tensör, toplam {sum(v[2] for v in kayit.values()):,} bayt")
    if N == 8:
        for v in kayit.values():
            print("   ", v)
beklenen = 8 * (3 * 32 * 32 * 4 + 16 * 32 * 32 * 4 + 16 * 16 * 16 * 8 + 16 * 16 * 16 * 4)
print(f"formül (N=8): X 4B + ReLU çıkışı 4B + indis 8B + havuz çıkışı 4B = {beklenen:,} bayt")
print(f"no_grad: saklanan {len(olc(8, grad=False))} tensör")
print("\nPNG: 0003_sayisal_gradyan_eps.png 0003_havuzlama_gradyan.png")
