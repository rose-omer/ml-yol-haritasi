# Derin Öğrenme 3.04 · 2/2 — Türev, zincir kuralı ve hesap grafı: elle örnek, kod, hatalar ve sınav

Derin Öğrenme Türkçe · Aşama 3 · Ders 04 · Parça 2/2 · Okuma süresi: yaklaşık 11 dk

**Ön koşul: **Bu dersin 1. parçası: zincir kuralı, hesap grafı, ileri ve geri mod, merkezi fark.

## Bu parçada

- *L* = (*wx* + *b* − *y*)² grafında ileri ve geri geçişi elle hesaplar, sonucu üç yolla denetlersin.
- Dersin NumPy kodunu okur ve çıktısını yorumlarsın: ileri ve geri mod, açı taraması, adım büyüklüğü tablosu.
- Beş sık hatayı tanır ve beş soruluk sınavla kendini yoklarsın.

## Elle örnek

*L* = (*wx* + *b* − *y*)² ve *x* = 2, *y* = 5, *w* = 3, *b* = 1. Ara düğümleri adlandır: *p* = *w*·*x*, *z* = *p* + *b*, *e* = *z* − *y*, *L* = *e*² (Şekil 3).

### İleri geçiş (değerler)

- *p* = 3·2 = 6
- *z* = 6 + 1 = 7
- *e* = 7 − 5 = 2
- *L* = 2² = 4

### Yerel türevler (değerler yerine konmuş)

![Tablo](gorsel/tab-03.png)

### Geri geçiş (gradyanlar), çıktıdan girdiye

![Türetme kartı: Geri geçiş (gradyanlar), çıktıdan girdiye](gorsel/tur-06.png)

*Türetme kartı: Geri geçiş (gradyanlar), çıktıdan girdiye (adımlar numaralı).*

Her düğüm yalnız bir kez kullanıldığından toplanacak ikinci yol yoktur.

### Üç denetim

- **Yol çarpımı.** *w* → *p* → *z* → *e* → *L* tek yoldur: *x*·1·1·2*e* = 2·1·1·4 = 8. ✓
- **Elle türev.** *L* = (*wx* + *b* − *y*)². ∂*L*/∂*w* = 2(*wx* + *b* − *y*) *x* = 2·2·2 = 8. ∂*L*/∂*b* = 2·2·1 = 4. ∂*L*/∂*x* = 2·2·3 = 12. ✓
- **Sayısal (merkezi fark, *h* = 10⁻⁶).** ∂*L*/∂*w* = 8,000000, ∂*L*/∂*b* = 4,000000, ∂*L*/∂*x* = 12,000000 (kod çıktısı). ✓

### İleri mod ile aynı sonuç

*w* yönünde teğet taşı: *ẇ* = 1, *ẋ* = *ḃ* = *ẏ* = 0. *ṗ* = *ẇ* *x* + *w* *ẋ* = 1·2 + 0 = 2. *ż* = *ṗ* + *ḃ* = 2. *ė* = *ż* − *ẏ* = 2. *L̇* = 2*e* *ė* = 4·2 = 8. Sonuç ∂*L*/∂*w* = 8: aynı. Ama *b* için ikinci bir geçiş gerekir (*ḃ* = 1 ile: *L̇* = 4). Geri mod ikisini tek geçişte verdi.

### Bir değişken iki yoldan: *z* = *x*·*x*, *x* = 3

*a* = *b* = 3, *z* = 9. ∂*z*/∂*a* = *b* = 3, ∂*z*/∂*b* = *a* = 3. *x̄* = *ā* + *b̄* = 3 + 3 = 6 (= 2*x*).

## Kod: sıfırdan

Betik şunları yapar: elle örnek grafında ileri ve geri geçiş; sayısal denetim; ikili sayılarla ileri mod; iki yollu örnek; gradyanın en dik artış yönü olduğunun açı taramasıyla doğrulanması; ileri ve merkezi farkın hata tablosu.

```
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
```

Beklenen çıktı (bu makinede çalıştırıldı, NumPy 2.5.5):

```
ileri:  p=6  z=7  e=2  L=4
geri :  dL/de=4 dL/dz=4 dL/dy=-4 dL/dp=4
        dL/dw=8 dL/db=4 dL/dx=12
sayısal: dL/dw=8.000000 dL/db=4.000000 dL/dx=12.000000
ileri mod, geçiş 1: dL/dw = 8
ileri mod, geçiş 2: dL/db = 4
geri mod: 1 geçişte dL/dw=8 ve dL/db=4
n=1000000 girdi, m=1 çıktı: ileri mod 1000000 geçiş, geri mod 1 geçiş

z=x*x, x=3: dz/dx = 6 (iki yol: 3 + 3), beklenen 2x = 6

gradyan = (2, 6), yönü 71.57 derece
en çok artış veren açı: 72 derece, artış hızı 6.3244 (|grad| = 6.3246)

   h        ileri fark hatası   merkezi fark hatası
1e-01   4.294e-02           9.001e-04
1e-02   4.216e-03           9.005e-06
1e-03   4.208e-04           9.005e-08
1e-04   4.207e-05           9.004e-10
1e-05   4.207e-06           1.114e-11
1e-06   4.207e-07           2.772e-11
1e-07   4.183e-08           1.943e-10
1e-08   2.970e-09           2.581e-09
1e-09   5.254e-08           2.970e-09
1e-10   5.848e-08           5.848e-08
1e-11   1.169e-06           1.169e-06
1e-12   4.324e-05           1.227e-05
1e-13   7.339e-04           1.788e-04
1e-14   3.707e-03           3.707e-03
1e-15   1.481e-02           1.481e-02
en iyi ileri fark : h=1e-08 hata=2.97e-09 (kuram: h ~ sqrt(eps) = 1.5e-08)
en iyi merkezi fark: h=1e-05 hata=1.11e-11 (kuram: h ~ eps^(1/3) = 6.0e-06)
```

Çıktıyı okuma:

- İleri ve geri değerler Elle örnekle birebir aynı: *L* = 4, ∂*L*/∂*w* = 8, ∂*L*/∂*b* = 4, ∂*L*/∂*x* = 12.
- İleri mod iki geçişte iki türev verdi; geri mod tek geçişte.
- Açı taramasında en dik artış 72° (1° adımlı ızgara; kuramsal 71,57°).
- Hata tablosu V biçimli. İleri farkta en iyi *h* = 10⁻⁸ (hata 3×10⁻⁹). Merkezi farkta en iyi *h* = 10⁻⁵ (hata 1×10⁻¹¹). *h* = 10⁻¹⁵'te hata 10⁻² mertebesine çıkıyor.

## Sık yapılan hatalar

**Hata 1.** Belirti: birden çok yerde kullanılan düğümün gradyanı eksik çıkıyor (*z* = *x*·*x*'te yarısı). Neden: bir düğüm iki yerde kullanılırken gradyanlar toplanmadı, sonuncusu öncekinin üstüne yazıldı. Düzeltme: gradyanlar toplanır (*ā* = Σⱼ *c̄*ⱼ∂*c*ⱼ/∂*a*). Ders 5'te `+=`.

**Hata 2.** Belirti: sayısal türev anlamsız (0 ya da gürültü). Neden: *h* çok küçük (10⁻¹⁵) ya da float32 kullanıldı. Düzeltme: float64 ve merkezi fark, *h* ≈ 10⁻⁵.

**Hata 3.** Belirti: sayısal ve analitik gradyan arasında küçük ama düzenli fark. Neden: ileri fark kullanıldı (hata *O*(*h*)). Düzeltme: merkezi fark (hata *O*(*h*²)).

**Hata 4.** Belirti: kayıp artıyor. Neden: gradyanın *yönünde* adım atıldı; gradyan artış yönüdür. Düzeltme: *θ* ← *θ* − *η*∇*L* (eksi işareti).

**Hata 5.** Belirti: sayısal gradyan denetiminde ReLU gibi köşeli fonksiyon uyuşmuyor. Neden: köşe noktasında türev tanımsız; *x* ± *h* köşenin iki yanına düşebilir. Düzeltme: köşeden uzak rastgele noktada denetle; tek tek eleman için 10⁻⁴'ü aşan göreli farkı incele (Ders 8).

## Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar bu parçanın sonundaki Cevaplar bölümünde.

**Soru 1.** *f*(*x*, *y*) = *x*²*y* için (2, 3) noktasında gradyan nedir?

a) (4, 12): sıra yer değiştirmiş

b) (12, 12): iki kısmi türev aynı

c) (12, 4): (2*xy*, *x*²) değerleri

d) (6, 2): yarı değerler

**Soru 2.** *z* = *a*·*b*, *a* = *x*², *b* = *x* + 1. *x* = 2 için *dz*/*dx* nedir?

a) 12: yalnız *a* yolu, *b*·2*x*

b) 4: yalnız *b* yolu, *a*·1

c) 7: *a* + *b* = 4 + 3, değerlerin toplamı

d) 16: iki yolun toplamı, 12 + 4

**Soru 3.** Bir ağın *n* = 10⁶ parametresi ve tek bir skaler kaybı (*m* = 1) var. Bütün gradyanı bulmak için hangi mod, kaç geçiş gerektirir?

a) Geri mod; 1 geçiş

b) İleri mod; 1 geçiş

c) İleri mod; 10⁶ geçiş

d) Geri mod; 10⁶ geçiş

**Soru 4.** Float64'te sin *x* için merkezi farkın en küçük hatayı veren adımı yaklaşık hangisidir?

a) 10⁻¹⁶: makine epsilonu kadar küçük

b) 10⁻⁵: kesme ve yuvarlama dengelenir

c) 10⁻¹: büyük adım daha kararlıdır

d) 10⁻¹²: ne kadar küçükse o kadar iyi

**Soru 5.** *f* = *x*² + 3*y*², (1, 1) noktası. *f*'yi en hızlı azaltan birim yön hangisidir?

a) (0,316; 0,949): gradyan yönü

b) (−0,949; −0,316): bileşenler yer değiştirmiş

c) (−0,316; −0,949): −∇*f*/‖∇*f*‖

d) (−2; −6): eksi gradyan, uzunluğu 1 değil

## Kendin yap

1. **Kaynağa bakmadan yaz.** `sayisal_gradyan(f, x, h=1e-5)` yaz: *x* bir NumPy vektörü; her eleman için merkezi fark. *f*(*x*) = *x*₀²*x*₁ + sin *x*₂, *x* = (2, 3, 0) için beklenen: (12, 4, 1).
2. **Bozup ölç.** *f*(*x*) = *e*ˣ, *x* = 1 için *h* = 10⁻¹, …, 10⁻¹⁵ hata tablosunu hem `float64` hem `float32` ile çıkar. Her ikisinde en iyi *h*'yi ve hatayı yaz; kuramla (`ε^(1/3)`) karşılaştır.
3. **Medium yazısı.** Başlık: "Geri yayılım neden geriye doğru çalışır? Hesap grafı üzerinde ileri ve geri mod". Üç şekil fikri: (a) bir ifadenin hesap grafı; ileri geçiş mavi, geri geçiş turuncu oklarla; (b) Jacobian matrisinin sütun ve satır taraması (Şekil 5'in kendi sürümün); (c) sayısal türevin V biçimli hata grafiği, en iyi *h* işaretli.

## Parça özeti

- Elle örnekte *p* = 6, *z* = 7, *e* = 2, *L* = 4; geri geçiş ∂*L*/∂*w* = 8, ∂*L*/∂*b* = 4, ∂*L*/∂*x* = 12 verir; sayısal türevle aynıdır.
- Açı taramasında en dik artış 72° çıktı (kuram 71,57°). İleri mod iki türev için iki geçiş, geri mod tek geçiş istedi.
- Merkezi farkta en iyi *h* = 10⁻⁵ (hata yaklaşık 10⁻¹¹), ileri farkta 10⁻⁸; *h* çok küçülünce hata yeniden büyür.

## Cevaplar

### Kendini sına

**Soru 1: c)** Doğru: ∂*f*/∂*x* = 2*xy* = 2·2·3 = 12; ∂*f*/∂*y* = *x*² = 4. Gradyan (12, 4). (4, 12) sırayı karıştırır. (12, 12) ve (6, 2) formül kaynaklı değil.

**Soru 2: d)** Doğru: *b*·2*x* + *a*·1 = 3·4 + 4·1 = 16. *z* = *x*³ + *x*² olduğundan *z*′ = 3*x*² + 2*x* = 16 ile uyuşur. Tek yol almak eksik; iki yolun toplanması gerekir. 7 yanlış türev formülüdür.

**Soru 3: a)** Doğru: geri mod bir satırı (skaler çıktının tüm girdilere türevini) bir geçişte verir. İleri mod parametre başına bir geçiş ister (10⁶); bu yüzden derin öğrenmede kullanılmaz. Geri mod *m* geçiş ister; burada *m* = 1.

**Soru 4: b)** Doğru: `h* ≈ ε^(1/3) ≈ 6×10⁻⁶`. *h* çok küçükse yuvarlama hatası *ε*|*f*|/*h* baskındır (10⁻¹²'de hata 10⁻⁵ mertebesinde, tablo). *h* = 10⁻¹'de kesme hatası 9×10⁻⁴.

**Soru 5: c)** Doğru: ∇*f* = (2, 6), ‖∇*f*‖ = √(40) = 6,325. Eksisi, normalize: (−0,316; − 0,949). Seçenek 1 artış yönüdür. Seçenek 4 doğru yönde ama birim değil (uzunluk 6,32).

## Gezinme

- Önceki parça: Derin Öğrenme 3.04 · 1/2 — Türev, zincir kuralı ve hesap grafı: gradyan, ileri ve geri mod (yakında)
- Sonraki ders: Derin Öğrenme 3.05 — Otomatik türev motorunu sıfırdan yazmak (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Birincil kaynak

Kaynak 1: [Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html) — ilk video (micrograd): başlangıçtaki türev sezgisi ve hesap grafı bölümleri.

Kaynak 2: [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/) — Bölüm 6.5 (Back-Propagation and Other Differentiation Algorithms): hesap grafı ve zincir kuralı.

Kaynak 3: [CMU 10-414/714 Deep Learning Systems](https://dlsyscourse.org/) — otomatik türev dersi: ileri ve geri mod, hesap grafı.

Kaynak 4: [Dive into Deep Learning](https://d2l.ai/) — 1.5 "Automatic Differentiation"; hesap grafı ve geri yayılım.

Kaynak 5: [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/) — Bölüm 7 (Gradients and initialization): geri yayılımın türetilmesi.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
