# Derin Öğrenme 3.05 · 2/2 — Otomatik türev motorunu sıfırdan yazmak: elle örnek, kod ve sınav

Derin Öğrenme Türkçe · Aşama 3 · Ders 05 · Parça 2/2 · Okuma süresi: yaklaşık 14 dk

**Ön koşul: **Bu dersin 1. parçası: `Value` düğümü, kapanış, `+=` birikimi, topolojik sıra ve `zero_grad`.

## Bu parçada

- *L* = (*ab* + *a*)² grafında geri geçişi adım adım elle izlersin; exp, ReLU ve log içeren ikinci bir örneği çözersin.
- Motorun tam kodunu okur, çıktısını satır satır yorumlar ve PyTorch ile karşılaştırırsın.
- Beş sık hatayı tanır, beş soruluk sınavla ve üç alıştırmayla kendini yoklarsın.

## Elle örnek

### Şekil 2'nin grafı

*a* = 2, *b* = −3. *c* = *a*·*b*, *d* = *c* + *a*, *L* = *d*².

![Türetme kartı: Şekil 2'nin grafı](gorsel/tur-01.png)

*Türetme kartı: Şekil 2'nin grafı (adımlar numaralı).*

### Küçük ikinci örnek: exp, ReLU, log

*L* = ln(*e*ᵃ + ReLU(*b*)), *a* = 0,5, *b* = 2. İleri: `u = e^(0,5) = 1,648721`, *v* = ReLU(2) = 2, *s* = *u* + *v* = 3,648721, *L* = ln *s* = 1,294377. Geri: *s̄* = 1/*s* = 0,274069. *ū* = *s̄*, *v̄* = *s̄*. *ā* = *u*·*ū* = 1,648721·0,274069 = 0,451863. *b̄* = [*b* > 0] *v̄* = 0,274069. Kod çıktısı: `dL/da=0.451863 dL/db=0.274069`. Kapalı formül: ∂*L*/∂*a* = *e*ᵃ/(*e*ᵃ + *b*) ✓.

## Kod: sıfırdan

Tek dosya, yalnız standart kütüphane (`math`, `random`). Dosya beş parçadır: (1) motor; (2) elle örnek ve `zero_grad`; (3) yanlış sıra deneyi; (4) sayısal denetim; (5) tek nöron eğitimi. Kodun üst kısmı motorun kendisidir.

```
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
```

Beklenen çıktı (bu makinede çalıştırıldı, Python 3.12):

```
ileri : c=-6 d=-4 L=16
geri  : dL/dd=-8 dL/dc=-8 dL/da=16 dL/db=-16
elle  : dL/da = 2a(b+1)^2 = 16, dL/db = 2a^2(b+1) = -16

L3=1.294377 dL/da=0.451863 dL/db=0.274069
elle : dL/da = e^a/(e^a+b) = 0.451863, dL/db = 1/(e^a+b) = 0.274069
zero_grad olmadan 2. backward: dL/da = 72.0 (yanlış: birikti)
zero_grad sonrası            : dL/da = 16.0
6/2 = 3  d/da = 0.5  d/db = -1.5 (elle: 1/b = 0.5, -a/b^2 = -1.5)
atama kuralı ile: dL/da = 24.0 (doğrusu 16)

doğru sıra : dx=15 dy=10
yanlış sıra: dx=3 dy=2

ifade değeri: 0.384729
d/dp: otomatik=-0.23069109 sayısal=-0.23069109 göreli fark=9.0e-11
d/dq: otomatik=+0.54122748 sayısal=+0.54122748 göreli fark=1.7e-12
d/dr: otomatik=+0.54143471 sayısal=+0.54143471 göreli fark=1.1e-10

ilk adım gradyanları (otomatik): [-0.848308, -1.033828, -0.549049]
ilk adım gradyanları (sayısal)  : [-0.848308, -1.033828, -0.549049]
adım  0  kayıp=0.7520  doğruluk=0.83
adım  5  kayıp=0.0382  doğruluk=1.00
adım 10  kayıp=0.0197  doğruluk=1.00
adım 15  kayıp=0.0146  doğruluk=1.00
adım 20  kayıp=0.0125  doğruluk=1.00
adım 25  kayıp=0.0115  doğruluk=1.00
adım 30  kayıp=0.0110  doğruluk=1.00
son parametreler: w1=1.008 w2=1.193 b=-0.036
```

Çıktıyı okuma:

- İlk üç satır Elle örnekle birebir aynı. İkinci örnek (`L3`) kapalı formüle uyuyor.
- `zero_grad` olmadan ikinci `backward` *ā* = 72 verir; `zero_grad` sonrası 16.
- Atama kuralı `24.0` verir; `+=` ile 16.
- Yanlış sırada `dx=3 dy=2`; doğru sırada `dx=15 dy=10`.
- Her işlemi içeren ifadede otomatik ve sayısal gradyan en çok 2×10⁻¹⁰ göreli fark gösterir.
- Nöron eğitiminde kayıp 0,7520'den 0,0110'a, doğruluk 0,83'ten 1,00'a çıkar. İlk adımda otomatik ve sayısal gradyan 6 haneye kadar aynı.

![Tek nöron eğitiminde kayıp eğrisi: ilk adımlarda hızlı düşüş, sonra yavaşlama](gorsel/sek-04.png)

*Şekil 4. Tek nöron eğitiminde kayıp eğrisi. Noktalar kodun ürettiği 31 kayıp değeridir.*

Bu motor gerçek bir derin öğrenme çerçevesi değildir: yalnız skaler çalışır, vektörleştirme yoktur, tekrar eden hesaplar yavaştır. PyTorch aynı mantığı tensör işlemlerinin yerel türevleriyle yapar (Ders 6 ve 24). PyTorch 2.15 (CPU) ile aynı ifadeler denendi: *L* = (*ab* + *a*)² için `a.grad=16`, `b.grad=-16`; ln(*e*ᵃ + ReLU(*b*)) için 0,451863 ve 0,274069; 6/2 için 0,5 ve −1,5; tek nöron eğitiminde kayıp adım 0'da 0,7520, adım 30'da 0,0110 ve son parametreler aynı (*w*₁ = 1,008, *w*₂ = 1,193, *b* = −0,036). Fark: `retain_graph=True` ile sıfırlamadan ikinci `backward` çağırınca PyTorch `a.grad=32` verir (yaprak gradyanı 16+16; ara düğümlerin gradyanı saklanmaz). Bu motor ara düğümlerde de biriktirdiği için 72 çıkar.

## Sık yapılan hatalar

**Hata 1.** Belirti: bir değişken iki yerde kullanıldığında gradyan yanlış (kodda 24 yerine 16). Neden: kapanışta `+=` yerine `=` yazıldı. Düzeltme: her kapanışta gradyanı biriktir; sayısal denetimi karşılaştırmadan geçme.

**Hata 2.** Belirti: eğitimde gradyanlar adım adım büyüyor, kayıp dağılıyor. Neden: `zero_grad` çağrılmadı. Düzeltme: her adımda ileri geçişten sonra, `backward`'dan önce sıfırla (bu kodda `kayip.zero_grad()`).

**Hata 3.** Belirti: gradyan yalnız bazı yollar için doğru. Neden: topolojik sıra yok; düğümler eksik gradyanla dağıtılıyor (kodda `dx=3`). Düzeltme: DFS ile topolojik sıra çıkar; tersten işle.

**Hata 4.** Belirti: parametre güncellemesi sonrası graf büyüyor, yavaşlıyor. Neden: `p = p - lr*p.grad` gibi `Value` işlemiyle güncelleme yeni düğümler üretir ve eski graf bellekte kalır. Düzeltme: güncellemeyi sayıya uygula (`p.data -= lr*p.grad`). PyTorch'ta karşılığı `torch.no_grad()` (Ders 24).

**Hata 5.** Belirti: `log` ya da `**` sonrası `nan` ya da `inf`. Neden: ln *a* için *a* ≤ 0, *a*⁻¹ için *a* = 0. Düzeltme: işlemin tanım kümesini bil; gerekirse girdiyi sınırla (Ders 3, log-sum-exp).

## Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar bu parçanın sonundaki Cevaplar bölümünde.

**Soru 1.** *L* = (*ab* + *a*)², *a* = 2, *b* = −3 için doğru ∂*L*/∂*a* kaçtır?

a) 24: yalnız *c* = *ab* yolu

b) 16: iki yolun toplamı (−8 + 24)

c) −8: yalnız *d* = *c* + *a* yolu

d) 32: gradyan iki kat sayılır

**Soru 2.** Geri geçiş neden topolojik sıranın *tersiyle* yapılır?

a) Python listeleri yalnız tersten gezilebilir

b) Gradyanın işareti her adımda terslenir

c) Ters sıra bellekte daha az yer tutar

d) Düğüm, onu kullananlar işlendikten sonra dağıtılır

**Soru 3.** *y* = 3*w* grafı, *w* = 1. `y.backward()` iki kez çağrılıyor, aradan `zero_grad` yok. `w.grad` kaçtır?

a) 6: her çağrı 3 ekler

b) 3: ikinci çağrı üzerine yazar

c) 9: üç çağrı sayılır

d) 0: ikinci çağrı sıfırlar

**Soru 4.** `t = Value(0.0).tanh()`, sonra `t.backward()`. Girdi düğümünün gradyanı nedir?

a) 0: tanh(0) = 0 olduğundan türev de 0

b) 0,5: sigmoid türevi gibi

c) 1: 1 − tanh²(0) = 1

d) −1: tanh tek fonksiyon olduğundan

**Soru 5.** `p = Value(6.0)`, `q = Value(2.0)`, `c = p / q`, `c.backward()`. `q.grad` kaçtır?

a) −3: −*a*/*b* hesabı

b) −1,5: −*a*/*b*²

c) 0,5: 1/*b*

d) −0,75: −*a*/(2*b*²)

## Kendin yap

1. **Kaynağa bakmadan yaz.** `Value` sınıfını yalnız `+`, `*`, `tanh`, `backward` ile baştan yaz (topolojik sıralama dahil). Beklenen çıktı: *a* = 2, *b* = −3, *L* = (*ab* + *a*)² için `L.data = 16`, `a.grad = 16`, `b.grad = -16`.
2. **Bozup ölç.** Motora `sigmoid` işlemi ekle (yerel türev *σ*(1 − *σ*), Ders 2). Üç farklı noktada sayısal gradyanla göreli farkı yazdır (< 10⁻⁶ beklenir). Sonra `+=`'ları `=` yap ve `L=(ab+a)^2` grafında hangi gradyanın bozulduğunu, sayısal denetimle göster.
3. **Medium yazısı.** Başlık: "100 satırda otomatik türev: gradyan nasıl kendi kendine hesaplanır?". Üç şekil fikri: (a) bir ifadenin hesap grafı; ileri değerler ve geri gradyanlar aynı şekilde; (b) iki yoldan kullanılan değişkende gradyan birikimi (Şekil 2'nin kendi sürümün); (c) doğru ve yanlış geri geçiş sırasını yan yana gösteren çizim.

## Parça özeti

- Elle örnekte *ā* = −8 + 24 = 16 ve *b̄* = −16 çıkar; kod ve kapalı formül aynı sonucu verir.
- Her işlemi içeren ifadede otomatik ve sayısal gradyan en çok 2×10⁻¹⁰ göreli fark gösterir. Tek nöronda kayıp 0,7520'den 0,0110'a iner.
- PyTorch aynı gradyanları verir. Fark: sıfırlamadan ikinci `backward` PyTorch'ta `a.grad=32`, bu motorda 72 verir; çünkü motor ara düğümlerde de biriktirir.

## Cevaplar

### Kendini sına

**Soru 1: b)** Doğru: ∂*L*/∂*a* = 2*a*(*b* + 1)² = 2·2·4 = 16. *d* = *ab* + *a* = −4, *d̄* = 2*d* = −8. *a*'ya katkılar: doğrudan −8, *c* üzerinden *b*·*c̄* = (−3)(−8) = 24. 24 ve −8 yalnız bir yoldur. 32 uydurmadır.

**Soru 2: d)** Doğru: düğümün gradyanı, onu kullanan düğümlerin katkılarının toplamıdır; hepsi işlenmeden dağıtırsan katkı eksik kalır (Şekil 3: *x* ve *y* yanlış). Liste her iki yönde gezilebilir. İşaret terslenmez. Bellek farkı yoktur.

**Soru 3: a)** Doğru: ∂*y*/∂*w* = 3. Her `backward` +3 ekler (`+=`). İkinci çağrıdan sonra 6. Burada *y*'nin kendi gradyanı 1'e sabitlendiği için ara düğüm birikimi yoktur; ara düğümler olsaydı (örnek: 72) sayı daha da büyürdü.

**Soru 4: c)** Doğru: yerel türev 1 − *t*² = 1 − 0 = 1; *t̄* = 1. Çıkış değeri 0 olması türevin 0 olduğunu göstermez. 0,5 sigmoid'in *z* = 0 değeridir (türevi 0,25). Tek olması türevi negatif yapmaz; tanh türevi her zaman pozitiftir.

**Soru 5: b)** Doğru: bölme *a*·*b*⁻¹ olarak kurulur; ∂/∂*b* = *a*·(−*b*⁻²) = −6/4 = −1,5. 0,5, *p*'nin gradyanıdır (1/*b*). −3, *b*'nin karesini unutur. −0,75 anlamsız bir çarpandır.

## Gezinme

- Önceki parça: Derin Öğrenme 3.05 · 1/2 — Otomatik türev motorunu sıfırdan yazmak: kapanış ve topolojik sıra (yakında)
- Sonraki ders: Derin Öğrenme 3.06 — Matris biçiminde geri yayılım (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Birincil kaynak

Kaynak 1: [micrograd (Karpathy)](https://github.com/karpathy/micrograd) — depodaki `engine.py`: bu dersteki motorun özgün hâli. Okuması kısa.

Kaynak 2: [Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html) — ilk video (micrograd'ı sıfırdan yazma): `Value` sınıfı, `backward`, tek nöron.

Kaynak 3: [CMU 10-414/714 Deep Learning Systems](https://dlsyscourse.org/) — otomatik türev dersleri: hesap grafı ve geri mod algoritması.

Kaynak 4: [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/) — Bölüm 6.5: hesap grafı üzerinde geri yayılım algoritması.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
