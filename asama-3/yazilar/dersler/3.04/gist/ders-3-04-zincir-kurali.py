import math
import numpy as np

# ---------- 1. Elle örnek: L = (w*x + b - y)^2, hesap grafı ----------
x, y = 2.0, 5.0
w, b = 3.0, 1.0

# İleri geçiş: her ara değer bir düğüm
p = w * x          # p = w*x
z = p + b          # z = p + b
e = z - y          # e = z - y  (hata)
L = e ** 2         # L = e^2
print("ileri:  p=%g  z=%g  e=%g  L=%g" % (p, z, e, L))

# Geri geçiş: dL/düğüm = (üst düğümün gradyanı) * (yerel türev)
dL = 1.0                 # dL/dL
de = dL * 2 * e          # L = e^2        -> yerel türev 2e
dz = de * 1.0            # e = z - y      -> d e/d z = 1
dy = de * (-1.0)         #                -> d e/d y = -1
dp = dz * 1.0            # z = p + b      -> d z/d p = 1
db = dz * 1.0            #                -> d z/d b = 1
dw = dp * x              # p = w*x        -> d p/d w = x
dx = dp * w              #                -> d p/d x = w
print("geri :  dL/de=%g dL/dz=%g dL/dy=%g dL/dp=%g" % (de, dz, dy, dp))
print("        dL/dw=%g dL/db=%g dL/dx=%g" % (dw, db, dx))

def kayip(w, b, x, y):
    return (w * x + b - y) ** 2

# Sayısal denetim: merkezi fark
h = 1e-6
sayisal_w = (kayip(w + h, b, x, y) - kayip(w - h, b, x, y)) / (2 * h)
sayisal_b = (kayip(w, b + h, x, y) - kayip(w, b - h, x, y)) / (2 * h)
sayisal_x = (kayip(w, b, x + h, y) - kayip(w, b, x - h, y)) / (2 * h)
print("sayısal: dL/dw=%.6f dL/db=%.6f dL/dx=%.6f" % (sayisal_w, sayisal_b, sayisal_x))

# ---------- 2. İleri mod: ikili sayılar (değer, teğet) ----------
class Ikili:
    """a + a' eps, eps^2 = 0. t: seçilen girdi yönündeki türev."""
    def __init__(self, v, t=0.0): self.v, self.t = v, t
    def __add__(s, o): o = o if isinstance(o, Ikili) else Ikili(o); return Ikili(s.v + o.v, s.t + o.t)
    def __sub__(s, o): o = o if isinstance(o, Ikili) else Ikili(o); return Ikili(s.v - o.v, s.t - o.t)
    def __mul__(s, o): o = o if isinstance(o, Ikili) else Ikili(o); return Ikili(s.v * o.v, s.v * o.t + s.t * o.v)

def ileri_mod_L(w, b, x, y, hangisi):
    # hangisi: 'w' ise w'nin teğeti 1, diğerlerininki 0 (tek geçiş = tek girdi yönü)
    W = Ikili(w, 1.0 if hangisi == "w" else 0.0)
    B = Ikili(b, 1.0 if hangisi == "b" else 0.0)
    E = W * x + B - y
    return (E * E).t
gecis = 0
for ad in ["w", "b"]:
    gecis += 1
    print("ileri mod, geçiş %d: dL/d%s = %g" % (gecis, ad, ileri_mod_L(w, b, x, y, ad)))
print("geri mod: 1 geçişte dL/dw=%g ve dL/db=%g" % (dw, db))

n, m = 1_000_000, 1
print("n=%d girdi, m=%d çıktı: ileri mod %d geçiş, geri mod %d geçiş" % (n, m, n, m))

# ---------- 3. Bir değişken iki yoldan etkiler: z = x*x ----------
xv = 3.0
a_, b_ = xv, xv                 # düğüm a ve b, ikisi de x
zz = a_ * b_
dz_da, dz_db = b_, a_           # yerel türevler
dz_dx = dz_da * 1.0 + dz_db * 1.0   # iki yolun toplamı
print("\nz=x*x, x=3: dz/dx = %g (iki yol: %g + %g), beklenen 2x = %g" % (dz_dx, dz_da, dz_db, 2 * xv))

# ---------- 4. Gradyan en dik artış yönüdür ----------
def f2(px, py): return px ** 2 + 3 * py ** 2
gx, gy = 2 * 1.0, 6 * 1.0       # (1,1) noktasında gradyan
acilar = np.deg2rad(np.arange(0, 360, 1.0))
adim = 1e-6
artis = np.array([(f2(1 + adim * np.cos(a), 1 + adim * np.sin(a)) - f2(1, 1)) / adim for a in acilar])
print("\ngradyan = (%g, %g), yönü %.2f derece" % (gx, gy, math.degrees(math.atan2(gy, gx))))
print("en çok artış veren açı: %d derece, artış hızı %.4f (|grad| = %.4f)" % (
    np.rad2deg(acilar[artis.argmax()]), artis.max(), math.hypot(gx, gy)))

# ---------- 5. Sayısal türev: hata ve adım büyüklüğü ----------
x0 = 1.0
gercek = math.cos(x0)              # d/dx sin x = cos x
print("\n   h        ileri fark hatası   merkezi fark hatası")
en_iyi_ileri, en_iyi_merkez = (1, None), (1, None)
for k in range(1, 16):
    hh = 10.0 ** (-k)
    ileri = (math.sin(x0 + hh) - math.sin(x0)) / hh
    merkez = (math.sin(x0 + hh) - math.sin(x0 - hh)) / (2 * hh)
    ei, em = abs(ileri - gercek), abs(merkez - gercek)
    if ei < en_iyi_ileri[0]: en_iyi_ileri = (ei, hh)
    if em < en_iyi_merkez[0]: en_iyi_merkez = (em, hh)
    print("1e-%02d   %.3e           %.3e" % (k, ei, em))
print("en iyi ileri fark : h=%g hata=%.2e (kuram: h ~ sqrt(eps) = %.1e)" % (en_iyi_ileri[1], en_iyi_ileri[0], math.sqrt(2.2e-16)))
print("en iyi merkezi fark: h=%g hata=%.2e (kuram: h ~ eps^(1/3) = %.1e)" % (en_iyi_merkez[1], en_iyi_merkez[0], 2.2e-16 ** (1 / 3)))
