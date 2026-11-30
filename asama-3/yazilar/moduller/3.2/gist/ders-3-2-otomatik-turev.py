import math
import random

# =====================================================================
#  Skaler otomatik türev motoru (micrograd tarzı)
# =====================================================================
class Value:
    def __init__(self, data, girdiler=(), islem=""):
        self.data = float(data)          # ileri geçişte hesaplanan değer
        self.grad = 0.0                  # dL/d(bu düğüm); başlangıçta 0
        self._backward = lambda: None    # bu düğümün gradyanını girdilerine dağıtan kapanış
        self._prev = set(girdiler)       # bu düğümü üreten girdi düğümleri
        self._op = islem                 # yalnız gösterim için

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # ---- toplama: c = a + b ; dc/da = 1, dc/db = 1 ----
    def __add__(self, diger):
        diger = diger if isinstance(diger, Value) else Value(diger)
        cikis = Value(self.data + diger.data, (self, diger), "+")
        def _backward():
            self.grad += 1.0 * cikis.grad     # += : bir düğüm birden çok yerde kullanılabilir
            diger.grad += 1.0 * cikis.grad
        cikis._backward = _backward
        return cikis

    # ---- çarpma: c = a * b ; dc/da = b, dc/db = a ----
    def __mul__(self, diger):
        diger = diger if isinstance(diger, Value) else Value(diger)
        cikis = Value(self.data * diger.data, (self, diger), "*")
        def _backward():
            self.grad += diger.data * cikis.grad
            diger.grad += self.data * cikis.grad
        cikis._backward = _backward
        return cikis

    # ---- üs (sabit üs n): c = a**n ; dc/da = n a^(n-1) ----
    def __pow__(self, n):
        assert isinstance(n, (int, float)), "üs sabit bir sayı olmalı"
        cikis = Value(self.data ** n, (self,), f"**{n}")
        def _backward():
            self.grad += n * self.data ** (n - 1) * cikis.grad
        cikis._backward = _backward
        return cikis

    # ---- tanh: c = tanh(a) ; dc/da = 1 - c^2 ----
    def tanh(self):
        t = math.tanh(self.data)
        cikis = Value(t, (self,), "tanh")
        def _backward():
            self.grad += (1.0 - t * t) * cikis.grad
        cikis._backward = _backward
        return cikis

    # ---- ReLU: c = max(0,a) ; dc/da = 1 (a>0), 0 (aksi) ----
    def relu(self):
        cikis = Value(self.data if self.data > 0 else 0.0, (self,), "relu")
        def _backward():
            self.grad += (1.0 if cikis.data > 0 else 0.0) * cikis.grad
        cikis._backward = _backward
        return cikis

    # ---- exp: c = e^a ; dc/da = c ----
    def exp(self):
        e = math.exp(self.data)
        cikis = Value(e, (self,), "exp")
        def _backward():
            self.grad += e * cikis.grad
        cikis._backward = _backward
        return cikis

    # ---- log: c = ln a ; dc/da = 1/a ----
    def log(self):
        cikis = Value(math.log(self.data), (self,), "log")
        def _backward():
            self.grad += (1.0 / self.data) * cikis.grad
        cikis._backward = _backward
        return cikis

    # ---- türetilmiş işlemler: yeni yerel türev yazmadan mevcutlardan kurulur ----
    def __neg__(self): return self * -1.0
    def __sub__(self, diger): return self + (-diger if isinstance(diger, Value) else Value(-diger))
    def __truediv__(self, diger): return self * (diger if isinstance(diger, Value) else Value(diger)) ** -1
    def __radd__(self, diger): return self + diger
    def __rmul__(self, diger): return self * diger
    def __rsub__(self, diger): return Value(diger) + (-self)
    def __rtruediv__(self, diger): return Value(diger) * self ** -1

    # ---- topolojik sıralama: bir düğüm, kendisini kullanan bütün düğümlerden SONRA gelir ----
    def _topo(self):
        sira, ziyaret = [], set()
        def dfs(v):
            if v not in ziyaret:
                ziyaret.add(v)
                for c in v._prev:
                    dfs(c)            # önce girdiler
                sira.append(v)        # sonra kendisi (girdiler listede kendisinden önce)
        dfs(self)
        return sira

    def backward(self):
        sira = self._topo()
        self.grad = 1.0               # dL/dL = 1
        for v in reversed(sira):      # çıktıdan girdiye
            v._backward()

    def zero_grad(self):
        for v in self._topo():        # graftaki her düğümün gradyanını sıfırla
            v.grad = 0.0

# =====================================================================
#  1. Elle örnek: a=2, b=-3, c=a*b, d=c+a, L=d**2   (a iki yerde kullanılıyor)
# =====================================================================
a, b = Value(2.0), Value(-3.0)
c = a * b
d = c + a
L = d ** 2
L.backward()
print("ileri : c=%g d=%g L=%g" % (c.data, d.data, L.data))
print("geri  : dL/dd=%g dL/dc=%g dL/da=%g dL/db=%g" % (d.grad, c.grad, a.grad, b.grad))
print("elle  : dL/da = 2a(b+1)^2 = %g, dL/db = 2a^2(b+1) = %g" % (2*2*(-3+1)**2, 2*4*(-3+1)))

# Küçük ikinci örnek: L = ln(exp(a) + relu(b)), a=0.5, b=2
a3, b3 = Value(0.5), Value(2.0)
L3 = (a3.exp() + b3.relu()).log()
L3.backward()
print("\nL3=%.6f dL/da=%.6f dL/db=%.6f" % (L3.data, a3.grad, b3.grad))
print("elle : dL/da = e^a/(e^a+b) = %.6f, dL/db = 1/(e^a+b) = %.6f" % (math.exp(0.5) / (math.exp(0.5) + 2), 1 / (math.exp(0.5) + 2)))

# zero_grad olmadan ikinci backward: gradyanlar birikir
L.backward()
print("zero_grad olmadan 2. backward: dL/da =", a.grad, "(yanlış: birikti)")
L.zero_grad()
L.backward()
print("zero_grad sonrası            : dL/da =", a.grad)

# Bölme: 6/2, türev -a/b^2
p6, q2 = Value(6.0), Value(2.0)
bol = p6 / q2
bol.backward()
print("6/2 = %g  d/da = %g  d/db = %g (elle: 1/b = 0.5, -a/b^2 = -1.5)" % (bol.data, p6.grad, q2.grad))

# =====================================================================
#  2. += yerine = kullanılsaydı: aynı grafı atama kuralıyla çalıştır
# =====================================================================
def geri_atama_ile(kok):
    kok.zero_grad()
    kok.grad = 1.0
    for v in reversed(kok._topo()):
        onceki = {id(x): x.grad for x in v._prev}
        v._backward()
        for x in v._prev:                       # birikimi sil: yalnız son katkı kalsın (= gibi)
            x.grad = x.grad - onceki[id(x)]
geri_atama_ile(L)
print("atama kuralı ile: dL/da =", a.grad, "(doğrusu 16)")

# =====================================================================
#  3. Yanlış sıra: topolojik sıra yerine genişlik öncelikli sıra
# =====================================================================
x, y = Value(2.0), Value(3.0)
a2 = x * y
b2 = Value(4.0)
c2 = a2 * b2
d2 = a2 + c2
d2.backward()
dogru = (x.grad, y.grad)
d2.zero_grad()
d2.grad = 1.0
for v in [d2, a2, c2, b2, x, y]:     # a2, c2'den ÖNCE işleniyor: a2.grad eksik iken dağıtılır
    v._backward()
print("\ndoğru sıra : dx=%g dy=%g" % dogru)
print("yanlış sıra: dx=%g dy=%g" % (x.grad, y.grad))

# =====================================================================
#  4. Sayısal gradyan denetimi (merkezi fark) - tüm işlemler tek ifadede
# =====================================================================
def ifade(p, q, r):
    return ((p * q + r).tanh() + (p - r).relu() + (q * 0.5).exp()) / (p ** 2 + 1.0) + (r * r + 1.0).log()

def sayisal(f, noktalar, i, h=1e-5):
    ileri = list(noktalar); geri = list(noktalar)
    ileri[i] += h; geri[i] -= h
    return (f(*[Value(v) for v in ileri]).data - f(*[Value(v) for v in geri]).data) / (2 * h)

nokta = [0.7, -1.3, 0.4]
girdiler = [Value(v) for v in nokta]
cikis = ifade(*girdiler)
cikis.backward()
print("\nifade değeri:", round(cikis.data, 6))
for i, ad in enumerate("pqr"):
    s = sayisal(ifade, nokta, i)
    g = girdiler[i].grad
    goreli = abs(g - s) / max(abs(g), abs(s), 1e-12)
    print(f"d/d{ad}: otomatik={g:+.8f} sayısal={s:+.8f} göreli fark={goreli:.1e}")

# =====================================================================
#  5. Tek nöron eğitimi: y = tanh(w1 x1 + w2 x2 + b), MSE, gradyan inişi
# =====================================================================
rng = random.Random(0)
veri = []
while len(veri) < 12:                          # x1+x2 işaretine göre etiket (+0.8 / -0.8)
    x1, x2 = rng.uniform(-1, 1), rng.uniform(-1, 1)
    if abs(x1 + x2) > 0.3:                     # sınıra çok yakın noktaları atla
        veri.append(((x1, x2), 0.8 if x1 + x2 > 0 else -0.8))

w1, w2, bb = Value(0.1), Value(-0.2), Value(0.0)
parametreler = [w1, w2, bb]

def kayip_hesapla():
    toplam = Value(0.0)
    for (x1, x2), hedef in veri:
        cikis = (w1 * x1 + w2 * x2 + bb).tanh()
        toplam = toplam + (cikis - hedef) ** 2
    return toplam * (1.0 / len(veri))          # ortalama kare hata

def dogruluk():
    dogru = sum(1 for (x1, x2), h in veri if ((w1.data * x1 + w2.data * x2 + bb.data) > 0) == (h > 0))
    return dogru / len(veri)

# ilk adımda otomatik gradyan ile sayısal gradyanı karşılaştır
kayip = kayip_hesapla()
kayip.backward()
otomatik = [p.grad for p in parametreler]
sayisal_g = []
for p in parametreler:
    eski = p.data
    p.data = eski + 1e-5; art = kayip_hesapla().data
    p.data = eski - 1e-5; eks = kayip_hesapla().data
    p.data = eski
    sayisal_g.append((art - eks) / 2e-5)
print("\nilk adım gradyanları (otomatik):", [round(g, 6) for g in otomatik])
print("ilk adım gradyanları (sayısal)  :", [round(g, 6) for g in sayisal_g])

lr = 0.5
kayiplar = []                                  # her adımın kaybı (eğri çizmek için)
for adim in range(31):
    kayip = kayip_hesapla()                    # ileri geçiş + kayıp
    kayip.zero_grad()                          # eski gradyanları sil
    kayip.backward()                           # geri geçiş
    kayiplar.append(kayip.data)
    for p in parametreler:
        p.data -= lr * p.grad                  # gradyan inişi güncellemesi
    if adim % 5 == 0:
        print(f"adım {adim:2d}  kayıp={kayip.data:.4f}  doğruluk={dogruluk():.2f}")
print("son parametreler: w1=%.3f w2=%.3f b=%.3f" % (w1.data, w2.data, bb.data))
