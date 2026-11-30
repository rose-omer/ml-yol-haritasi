import numpy as np

# ---------- Kararlı yapı taşları ----------
def logsumexp(z, eksen=-1):
    m = np.max(z, axis=eksen, keepdims=True)          # en büyük logit
    return (m + np.log(np.sum(np.exp(z - m), axis=eksen, keepdims=True))).squeeze(eksen)

def log_softmax(z):
    # log p_i = z_i - LSE(z); softmax'ı ayrıca hesaplamadan
    return z - logsumexp(z)[..., None]

def softmax(z):
    return np.exp(log_softmax(z))

def capraz_entropi(z, y):
    # z: (N,C) logit, y: (N,) tamsayı etiket; ortalama negatif log-olabilirlik
    lp = log_softmax(z)
    return -np.mean(lp[np.arange(len(y)), y])

def ikili_capraz_entropi_logit(z, y):
    # BCE = softplus(z) - y z = max(z,0) - y z + log(1+e^{-|z|}), taşma yok
    return np.mean(np.maximum(z, 0) - y * z + np.log1p(np.exp(-np.abs(z))))

def mse(tahmin, y):
    return np.mean((tahmin - y) ** 2)

# ---------- 1. Elle örnek: 3 sınıf ----------
z = np.array([[2.0, 1.0, 0.1]])
p = softmax(z)
print("softmax([2,1,0.1])   :", np.round(p[0], 4), " toplam =", round(float(p.sum()), 6))
print("sınıf 0 için kayıp   :", round(float(capraz_entropi(z, np.array([0]))), 4), " (= -ln 0.6590)")
print("sınıf 2 için kayıp   :", round(float(capraz_entropi(z, np.array([2]))), 4))
print("kaydırma (+100) sonrası aynı mı:", np.allclose(softmax(z + 100.0), p))

# ---------- 2. İkili çapraz entropi: tanım ile kararlı biçim ----------
zb = np.array([-3.0, -0.5, 0.0, 2.0])
yb = np.array([0.0, 1.0, 1.0, 1.0])
s = 1.0 / (1.0 + np.exp(-zb))
tanim = -np.mean(yb * np.log(s) + (1 - yb) * np.log(1 - s))
print("\nBCE tanımdan:", round(float(tanim), 6), " kararlı biçim:", round(float(ikili_capraz_entropi_logit(zb, yb)), 6))
print("tek örnek z=0, y=1 :", round(float(ikili_capraz_entropi_logit(np.array([0.0]), np.array([1.0]))), 4), "(= ln 2)")

# ---------- 3. MSE = Gauss varsayımı altında en büyük olabilirlik ----------
rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, 50)
y = 2.0 * x + 1.0 + rng.normal(0, 0.3, 50)         # gerçek eğim 2, sapma 1, gürültü 0.3
egimler = np.linspace(0.0, 4.0, 401)               # b=1 sabit; yalnız eğimi tara
sigma = 0.3
def nll_gauss(w):                                  # negatif log-olabilirlik
    r = y - (w * x + 1.0)
    return np.sum(0.5 * np.log(2 * np.pi * sigma ** 2) + r ** 2 / (2 * sigma ** 2))
nll = np.array([nll_gauss(w) for w in egimler])
mse_ = np.array([mse(w * x + 1.0, y) for w in egimler])
print("\nNLL en küçük eğim:", egimler[nll.argmin()], " MSE en küçük eğim:", egimler[mse_.argmin()])
r = y - (egimler[nll.argmin()] * x + 1.0)
print("sigma^2 için ML tahmini (= MSE):", round(float(np.mean(r ** 2)), 4))

# ---------- 4. Entropi, çapraz entropi, KL ----------
P = np.array([0.7, 0.2, 0.1])
Q = np.array([0.5, 0.3, 0.2])
H = -np.sum(P * np.log(P))
CE = -np.sum(P * np.log(Q))
KL = np.sum(P * np.log(P / Q))
print("\nH(P)=%.4f  H(P,Q)=%.4f  KL(P||Q)=%.4f  H+KL=%.4f" % (H, CE, KL, H + KL))
print("KL(Q||P)=%.4f  (KL simetrik değil)" % np.sum(Q * np.log(Q / P)))
onehot = np.array([1.0, 0.0, 0.0])
ce_oh = -np.sum(onehot[onehot > 0] * np.log(Q[onehot > 0]))
print("one-hot P için H=0, CE = -ln q_doğru = %.4f" % ce_oh)

# ---------- 5. Sayısal kararlılık (float32) ----------
zf = np.array([0.0, 200.0, 100.0], dtype=np.float32)   # sınıf 0'ın logiti çok küçük
with np.errstate(all="ignore"):
    naif_softmax = np.exp(zf) / np.sum(np.exp(zf))     # exp(200) float32'de sonsuz
    print("\nnaif softmax float32 :", naif_softmax)
    p_dar = np.exp(zf - zf.max())
    p_dar = p_dar / p_dar.sum()                        # kaydırılmış ama sonra log alınıyor
    print("kaydırılmış softmax  :", p_dar, "-> log:", np.log(p_dar))
print("log_softmax (LSE)    :", log_softmax(zf).astype(np.float32))
print("sınıf 0 için kayıp   :", float(-log_softmax(zf)[0]))
zb2 = np.array([[1000.0, 0.0]])
print("z=[1000,0] kayıp (sınıf 1):", float(capraz_entropi(zb2, np.array([1]))))
with np.errstate(over="ignore"):
    print("float32 exp(88)=%.3e  exp(89)=%s" % (np.exp(np.float32(88)), np.exp(np.float32(89))))
