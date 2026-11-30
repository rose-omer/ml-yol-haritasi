import math
import numpy as np

# ---------- Aktivasyonlar ve türevleri (z: NumPy dizisi) ----------
def sigmoid(z):
    # Kararlı biçim: z>=0 için 1/(1+e^-z), z<0 için e^z/(1+e^z); taşma olmaz
    out = np.empty_like(z)
    p = z >= 0
    out[p] = 1.0 / (1.0 + np.exp(-z[p]))
    e = np.exp(z[~p])
    out[~p] = e / (1.0 + e)
    return out
def d_sigmoid(z):
    s = sigmoid(z)
    return s * (1.0 - s)                      # sigma' = sigma (1 - sigma)

def tanh(z): return np.tanh(z)
def d_tanh(z): return 1.0 - np.tanh(z) ** 2   # tanh' = 1 - tanh^2

def relu(z): return np.maximum(z, 0.0)
def d_relu(z): return (z > 0).astype(float)   # z=0 için 0 seçildi

def leaky_relu(z, a=0.01): return np.where(z > 0, z, a * z)
def d_leaky_relu(z, a=0.01): return np.where(z > 0, 1.0, a)

erf = np.vectorize(math.erf)
def Phi(z): return 0.5 * (1.0 + erf(z / math.sqrt(2.0)))            # standart normal CDF
def phi(z): return np.exp(-0.5 * z ** 2) / math.sqrt(2.0 * math.pi)  # standart normal yoğunluk
def gelu(z): return z * Phi(z)
def d_gelu(z): return Phi(z) + z * phi(z)      # (z Phi)' = Phi + z phi
def gelu_tanh(z):                              # tanh yaklaşığı
    return 0.5 * z * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (z + 0.044715 * z ** 3)))

def silu(z): return z * sigmoid(z)
def d_silu(z):
    s = sigmoid(z)
    return s * (1.0 + z * (1.0 - s))           # sigma + z sigma (1 - sigma)

ETKINLER = {
    "sigmoid": (sigmoid, d_sigmoid), "tanh": (tanh, d_tanh), "relu": (relu, d_relu),
    "leaky_relu": (leaky_relu, d_leaky_relu), "gelu": (gelu, d_gelu), "silu": (silu, d_silu),
}

# ---------- 1. Sayısal türevle karşılaştırma (merkezi fark) ----------
z = np.linspace(-6, 6, 241)
z = z[np.abs(z) > 1e-9]                 # ReLU'nun köşesi olan 0'ı dışarıda bırak
h = 1e-5
print("Analitik türev ile merkezi fark arasındaki en büyük mutlak fark:")
for ad, (fn, dfn) in ETKINLER.items():
    sayisal = (fn(z + h) - fn(z - h)) / (2 * h)
    print(f"  {ad:11s} {np.max(np.abs(sayisal - dfn(z))):.2e}")

# ---------- 2. Çıkış aralığı ve türevin değeri ----------
print("\nz        sigmoid'   tanh'     relu'  silu'    gelu'")
for v in [-10.0, -5.0, -1.0, 0.5, 1.0, 5.0, 10.0]:
    a = np.array([v])
    print(f"{v:6.1f}  {d_sigmoid(a)[0]:.6f}  {d_tanh(a)[0]:.6f}  {d_relu(a)[0]:.0f}  {d_silu(a)[0]:+.4f}  {d_gelu(a)[0]:+.4f}")
print("sigmoid' en büyük değeri (z=0):", d_sigmoid(np.array([0.0]))[0])
print("0,25'in 10. kuvveti:", 0.25 ** 10)

# ---------- 3. Özdeşlikler ----------
zz = np.linspace(-5, 5, 101)
print("\ntanh(z) = 2 sigmoid(2z) - 1 :", np.allclose(np.tanh(zz), 2 * sigmoid(2 * zz) - 1))
print("max |gelu - gelu_tanh|      :", f"{np.max(np.abs(gelu(zz) - gelu_tanh(zz))):.2e}")
ince = np.linspace(-4, 4, 800001)
for ad, fn in [("gelu", gelu), ("silu", silu)]:
    y = fn(ince)
    i = int(np.argmin(y))
    print(f"{ad} en küçük değeri: {y[i]:.4f}  (z = {ince[i]:.3f})")

# ---------- 4. Sıfır merkezli çıkış ----------
rng = np.random.default_rng(0)
girdi = rng.standard_normal((1000, 4))
w = rng.standard_normal(4)
for ad, fn in [("sigmoid", sigmoid), ("tanh", tanh), ("relu", relu)]:
    print(f"{ad:8s} çıkış ortalaması: {fn(girdi @ w).mean():+.3f}")

# ---------- 5. Ölü ReLU ----------
x = rng.uniform(0.0, 1.0, size=(1000, 2))           # girdiler [0,1] aralığında
wn, bn = np.array([0.5, -0.3]), -10.0               # sapma çok negatif
zn = x @ wn + bn
print("\nölü nöron: z>0 olan örnek sayısı:", int((zn > 0).sum()), "/ 1000")
print("ReLU türevi toplamı  :", d_relu(zn).sum(), " -> w ve b için gradyan 0")
print("Leaky ReLU türevi min:", d_leaky_relu(zn).min(), " -> gradyan sıfır olmaz")

# ---------- 6. ReLU ile eğri kurmak: sin(x) ----------
def parcali_dogrusal_relu(f, a, b, n):
    """[a,b] aralığında f'yi n parçalı doğru ile kurar:
       g(x) = f(a) + e0 (x-a) + sum_k (e_k - e_{k-1}) ReLU(x - x_k)"""
    xs = np.linspace(a, b, n + 1)
    ys = f(xs)
    egim = np.diff(ys) / np.diff(xs)                 # parça eğimleri
    c = ys[0]
    e = np.concatenate(([egim[0]], np.diff(egim)))   # ReLU katsayıları = eğim değişimleri
    def g(x):
        out = c + np.zeros_like(x)
        for k in range(n):
            out = out + e[k] * relu(x - xs[k])       # her ReLU bir köşe ekler
        return out
    return g, xs, e
xt = np.linspace(0, 2 * math.pi, 2001)
print("\nsin(x) için ReLU sayısı ve en büyük hata:")
for n in [2, 4, 8, 16, 32]:
    g, xs, e = parcali_dogrusal_relu(np.sin, 0, 2 * math.pi, n)
    print(f"  {n:2d} ReLU  max hata = {np.max(np.abs(g(xt) - np.sin(xt))):.4f}")
