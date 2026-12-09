# Derin Öğrenme 3.2 — Geri yayılım: otomatik türev, matris gradyanları ve sıfırdan MLP

Derin Öğrenme Türkçe · Aşama 3 · Ders 3.2 · Okuma süresi: yaklaşık 94 dk

**Bu dersin sonunda:**

- Saf Python ile küçük bir otomatik türev motoru yazarsın, her işlemin yerel türevini ve gradyan birikimini gerekçelendirirsin ve bu motorla tek bir nöronu eğitirsin.
- Doğrusal katmanın ∂*L*/∂*W*, ∂*L*/∂*b* ve ∂*L*/∂*X* formüllerini indislerle türetir, şekil eşleme ile denetlersin.
- Softmax'ın Jacobian'ını türetir, çapraz entropiyle birleşince ∂*L*/∂*z* = *p* − *y* sonucuna ulaşırsın; bunu batch, sigmoid ve etiket yumuşatma için genelleştirirsin.
- İki gizli katmanlı bir MLP'nin ileri ve geri geçişini her satırın şekliyle yazar, gradyan denetimiyle doğrular, NumPy'da sıfırdan eğitir ve kayıp eğrisini okursun.

## Bu derste

- Konu 1: Otomatik türev motorunu sıfırdan yazmak
- Konu 2: Matris biçiminde geri yayılım
- Konu 3: Softmax ve çapraz entropinin gradyanı
- Konu 4: MLP'yi sıfırdan eğitmek

## Konu 1: Otomatik türev motorunu sıfırdan yazmak

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Bir düğüm hesap grafında iki farklı düğümde kullanılıyorsa, ona gelen gradyanlarla ne yapılır? Örnek ver.

**Soru 2.** tanh ′(*z*) nedir? tanh(*z*) = *t* bilindiğinde *z*'yi bilmeden hesaplanır mı?

**Soru 3.** Neden derin öğrenmede ileri mod yerine geri mod kullanılır?

### Neden gerekli

Ders 3.1'de kuramı gördün: hesap grafı, yerel türev, geri geçiş kuralı. Kuramı okumak ile çalışan bir sistem kurmak aynı şey değildir. Bu derste yaklaşık 100 satırlık bir motor yazacaksın. PyTorch'un `autograd` motoru aynı fikri tensörler üzerinde çalıştırır; bu motorda yalnız tek sayılar (skalerler) var. Fikir aynıdır.

Motoru yazmak üç şeyi görünür yapar:

- Gradyan hesabının sihir olmadığını: her işlemin kendi yerel türevi vardır ve onlar zincirlenir.
- Sık hataların kökünü: gradyan birikimi (`+=`), sıfırlama (`zero_grad`), işlem sırası.
- PyTorch'ta hata ayıklarken neye baktığını.

Not: Bu motorun tasarımı Karpathy'nin micrograd projesine dayanır (kaynak bölümünde bağlantı var). Kod bu derste baştan yazıldı ve Ders 3.1'in gösterimiyle açıklandı. micrograd'ın `engine.py` dosyası ile karşılaştırınca toplama, çarpma, üs, ReLU, türetilmiş işlemler (eksi, çıkarma, bölme) ve `backward()` içindeki DFS aynı mantıktadır. Bilinçli farklar:

- `engine.py`'de tanh, exp ve log yoktur. tanh ve exp, Karpathy'nin videosunda eklenir; log bu derste eklendi.
- micrograd'da `zero_grad`, `nn.py` içindeki `Module` sınıfındadır ve yalnız parametreleri sıfırlar. Buradaki `zero_grad`, graftaki bütün düğümleri sıfırlar.
- Burada `data` her zaman `float`'a çevrilir; micrograd değeri olduğu gibi saklar.

### Sezgi

Fikir: her sayıyı bir `Value` nesnesine sar. Nesne üç şey taşır: değeri, gradyanı ve kendisini hangi düğümlerden ürettiği. İki `Value`'yu toplayınca ya da çarpınca *yeni bir* `Value` döner. Bu yeni nesne, "gradyan gelirse ben bunu girdilerime şöyle dağıtırım" bilgisini bir fonksiyon (kapanış, closure) olarak saklar.

![Value nesnesinin alanları ve bir çarpma işleminin düğüm yapısı](gorsel/k1-sek-01.png)

*Şekil 1. `Value`'nun alanları (sol) ve bir çarpmanın oluşturduğu düğüm (sağ). Kapanış, girdi değerlerini ve çıktı gradyanını hatırlar.*

Hesap bitince ifadenin sonuç düğümünde `backward()` çağırırsın. Motor grafı çıktıdan girdiye gezer ve her düğümün kapanışını çalıştırır. Hepsi bu.

![a iki yoldan kullanılan hesap grafı; a.grad iki katkının toplamıdır](gorsel/k1-sek-02.png)

*Şekil 2. *c* = *a*·*b*, *d* = *c* + *a*, *L* = *d*² grafı; *a* = 2, *b* = −3. *a* iki yoldan kullanılıyor: *a* → *c* → *d* ve doğrudan *a* → *d*. *a*'nın gradyanı iki katkının toplamıdır. Değerler kodun çıktısıdır.*

### Matematik: adım adım

Motorun matematiği Ders 3.1'den gelir. Burada her parçayı koda dönüştüreceğimiz biçimde yazıyoruz.

#### 1. Her düğüm ne tutar

*a* düğümü için: `data` (*a*'nın değeri), `grad` (∂*L*/∂*a*; başta 0), `_prev` (*a*'yı hesaplamakta kullanılan düğümler), `_backward` (bir fonksiyon). Terim uyarısı: micrograd, `_prev` için "children" (çocuklar) der. Bu, girdi düğümleridir (operand). Ders 3.1'de "kullanan düğüm" dediğimizin tersidir; karıştırma. Biz "girdi düğümleri" diyeceğiz.

#### 2. Yerel türevler ve kapanışlar

Bir işlem *c* = op(*a*, *b*) olsun. `c._backward` çalışınca *c*'nin gradyanı (*c̄* = ∂*L*/∂*c*, yani `c.grad`) hazırdır. Ders 3.1, bölüm 6'nın kuralı: her girdi için *ā* += *c̄*·∂*c*/∂*a*. İşlem işlem yerel türevler:

![Tablo](gorsel/k1-tab-01.png)

Gerekçeler: toplamada ∂(*a* + *b*)/∂*a* = 1. Çarpmada ∂(*ab*)/∂*a* = *b*. Üste: (*d*/*da*) *a*ⁿ = *na*ⁿ⁻¹ (*n* sabit sayı; *a*'ya bağlı olmayan üs). tanh: Ders 3.1'de türetildi, 1 − tanh²; çıkış değeri *c* zaten hesaplanmış olduğundan yeniden hesaplamaya gerek yok. ReLU: *a* > 0 ise eğim 1, *a* < 0 ise 0; *a* = 0 için 0 seçtik (Ders 3.1). exp: (*d*/*da*) *e*ᵃ = *e*ᵃ, yani çıkışın kendisi. log: (*d*/*da*) ln *a* = 1/*a*; *a* ≤ 0 için tanımsız.

**Türetilmiş işlemler (yeni yerel türev yazmadan).**

- Eksi: −*a* = *a*·(−1).
- Çıkarma: *a* − *b* = *a* + (−*b*).
- Bölme: *a*/*b* = *a*·*b*⁻¹. *b*⁻¹ üs işlemidir: yerel türevi −*b*⁻². Zincirle ∂(*a*/*b*)/∂*b* = *a*·(−*b*⁻²) = −*a*/*b*². Kodda: 6/2 için ∂/∂*a* = 1/*b* = 0,5, ∂/∂*b* = −6/4 = −1,5.

**Neden kapanış?** Gradyan, ileri geçişte bilinmez; *c̄* ancak geri geçişte gelir. Ama yerel türev için gerekli değerler (*a*, *b*, *c*) ileri geçişte vardır. Kapanış, bu değerleri "cebinde taşır" ve geri geçişte *c̄* ile çalışır. Her işlem kendi kapanışını bir kez yazar; motor ise işlemden habersizdir.

#### 3. Gradyanlar neden `+=` ile biriktirilir

Ders 3.1, bölüm 6: *ā* = Σⱼ *c̄*ⱼ∂*c*ⱼ/∂*a* (toplam, *a*'yı kullanan bütün *c*ⱼ üzerinden). Her *c*ⱼ'nin kapanışı kendi terimini bağımsız olarak ekler. Toplamı doğal olarak `+=` verir. Atama (`=`) kullanılırsa son çalışan kapanış önceki katkıları siler.

Örnek: *L* = (*ab* + *a*)², *a* = 2, *b* = −3 (Şekil 2).

- *d* = *c* + *a* düğümü: *a*'ya katkı 1·*d̄* = −8.
- *c* = *ab* düğümü: *a*'ya katkı *b*·*c̄* = −3·(−8) = +24.
- Toplam: *ā* = −8 + 24 = 16. Elle denetim: *L* = *a*²(*b* + 1)² ⇒ ∂*L*/∂*a* = 2*a*(*b* + 1)² = 2·2·4 = 16. ✓
- Atama kullanılsa son çalışan katkı (+24) kalırdı. Kodda bu simüle edildi: `24.0` (yanlış).

Aynı düğüm tek işlemde iki kez de kullanılabilir: *c* = *x*·*x*. Bu durumda `_prev` bir küme olduğundan {*x*} olur; *x* bir kez görünür. Ama çarpma kapanışı iki satırı da çalıştırır: `self.grad += ...` ve `diger.grad += ...`; ikisi de aynı *x*'e eklenir. Sonuç *x̄* = *x* *c̄* + *x* *c̄* = 2*x* *c̄*, doğrudur. Atama kullanılsaydı yine yarısı kalırdı.

#### 4. Topolojik sıralama ve neden gerekli

*ā* formülü, *a*'yı kullanan *bütün* düğümlerin *c̄*ⱼ değerleri hazır olunca uygulanabilir. Hazır değilse eksik katkıyla dağıtım yaparız; sonradan gelen katkı girdilere ulaşamaz.

**Topolojik sıra**: yönlü, döngüsüz bir grafın düğümlerini, her düğüm kendi girdilerinden *sonra* gelecek biçimde dizmek. Algoritma (derinlik öncelikli arama, DFS):

1. Bir düğüme girince "ziyaret edildi" diye işaretle.
2. Önce bütün girdi düğümlerini (özyinelemeyle) ziyaret et.
3. Sonra düğümün kendisini listeye ekle.

**İspat (liste girdileri önce koyar).** Bir *v* düğümü listeye, girdilerinin ziyaretleri bittikten sonra eklenir. Bir girdi daha önce ziyaret edilmişse ya listededir ya da şu an tamamlanmamış bir üst çağrıdadır; ikinci durum döngü demektir, graf döngüsüzdür. O hâlde girdiler *v*'den önce listededir.

**Ters çevirince.** Listeyi tersten gezersek bir düğüm, kullanan bütün düğümlerden sonra gelir. Bir düğümü işlediğimiz anda onu kullanan düğümlerin hepsi çoktan işlenmiştir; yani `grad`'ı tamdır. İşte bu yüzden geri geçiş topolojik sırayı *ters* kullanır.

![Topolojik sıra: bir düğüm kullanan bütün düğümlerden sonra işlenir](gorsel/k1-sek-03.png)

*Şekil 3. *a* = *xy*, *c* = *ab*, *d* = *a* + *c* grafı. Doğru sıra: *d*, *c*, *b*, *a*, *x*, *y*. Yanlış sıra *d*, *a*, *c*, …: *a*, *c*'den önce dağıtılınca *x* ve *y* eksik gradyan alır.*

Sayılarla (*x* = 2, *y* = 3, *b* = 4): *a* = 6, *c* = 24, *d* = 30. Doğru gradyanlar: *d̄* = 1, *c̄* = 1, *ā* = 1 + *b*·1 = 5, *x̄* = *ā* *y* = 15, *ȳ* = *ā* *x* = 10. Yanlış sırada *a*, yalnız *d*'den gelen 1 ile dağıtılır: *x̄* = 1·3 = 3, *ȳ* = 1·2 = 2. *c*'nin sonradan *a*'ya eklediği 4, artık kimseye ulaşmaz. Kod çıktısı: doğru `dx=15 dy=10`, yanlış `dx=3 dy=2`.

Not 1: Düğümler üretildiği sırayla bir listeye eklenseydi, bu liste de zaten topolojik olurdu (bir düğüm girdilerinden sonra üretilir). Motor bu listeyi tutmaz; DFS sırayı graftan çıkarır. Not 2: DFS özyinelemelidir; Python'un varsayılan özyineleme sınırı (yaklaşık 1000) çok derin graflarda aşılabilir. Çok derin graf için yinelemeli (yığıt kullanan) DFS yaz.

#### 5. `backward()` ve `zero_grad()`

`backward()`: topolojik listeyi çıkar; `self.grad=1` (∂*L*/∂*L* = 1); listeyi tersten gez ve her düğümün `_backward()`'ını çağır.

Gradyanlar `+=` ile biriktiğinden, ikinci bir `backward()` öncekilerin üstüne ekler. Kodda: aynı grafta `zero_grad` olmadan ikinci `backward()` sonrası *ā* = 72 çıktı (doğrusu 16). Sayı 32 değil; ara düğümlerin eski gradyanları da kalmıştı. İkinci geçişte başlangıç durumu: *d̄* = −8, *c̄* = −8, *ā* = 16, *b̄* = −16. *L̄* = 1; *d̄* += 2*d* = −8 ⇒ *d̄* = −16. *d* = *c* + *a*: *c̄* += −16 ⇒ −24; *ā* += −16 ⇒ 0. *c* = *ab*: *ā* += *b**c̄* = (−3)(−24) = 72 ⇒ *ā* = 72; *b̄* += *a**c̄* = −48 ⇒ −64. Eğitimde her adım graf yeniden kurulur ve parametrelerin gradyanı sıfırlanmazsa adım adım birikir. `zero_grad()`, graftaki bütün düğümlerin `grad`'ını 0 yapar.

> **Sonuç.** Motorun üç kuralı: (1) her işlem kendi kapanışında yerel türevi, girdi gradyanına **ekler** (`+=`). (2) `backward()` grafı topolojik sıranın tersiyle gezer. (3) Her eğitim adımından önce gradyanlar sıfırlanır.

#### 6. Sayısal gradyan denetimi

Ders 3.1'in merkezi farkı: (*f*(*x* + *h*) − *f*(*x* − *h*))/2*h*, *h* = 10⁻⁵, float64. Karşılaştırma ölçüsü, göreli fark:

![Formül: \text{göreli fark}=\frac{|g_{oto}-g_{say}|}{\max(|g_{oto}|,\ |g_{say}|,\ 10^{-12})}](gorsel/k1-form-01.png)

Ders 3.1'e göre merkezi farkın kendisi ≈ 10⁻¹¹ hata taşır. Bu yüzden 10⁻⁶ ya da altı beklenir; 10⁻³ üstü bir hata işaretidir. Kodda tüm işlemleri bir ifadede deniyoruz (tanh, ReLU, exp, log, üs, bölme).

#### 7. Tek nöron eğitimi

Model: *ŷ* = tanh(*w*₁*x*₁ + *w*₂*x*₂ + *b*). Kayıp: ortalama kare hata *L* = (1/*N*) Σₙ(*ŷ*ₙ − *y*ₙ)² (Ders 3.1'de MSE). Güncelleme (Ders 3.3'te türetilecek, burada yalnız uygulanıyor): *w* ← *w* − *η*∂*L*/∂*w*, *η* = 0,5 öğrenme oranı. Her adım dört iştir: ileri geçiş ve kayıp, `zero_grad`, `backward`, parametre güncellemesi (Konu 4'te ayrıntı).

Veri: 12 nokta (*x*₁, *x*₂) ∈ [−1, 1]²; *x*₁ + *x*₂ > 0 ise hedef +0,8, değilse −0,8. Sınıra çok yakın noktalar (|*x*₁ + *x*₂| ≤ 0,3) atılır. Hedef ±0,8 seçildi; çünkü tanh çıkışı ±1'e yalnız sonsuzda varır (Ders 3.1, doygunluk).

### Elle örnek

#### Şekil 2'nin grafı

*a* = 2, *b* = −3. *c* = *a*·*b*, *d* = *c* + *a*, *L* = *d*².

![Türetme kartı: Şekil 2'nin grafı](gorsel/k1-tur-01.png)

*Türetme kartı: Şekil 2'nin grafı (adımlar numaralı).*

#### Küçük ikinci örnek: exp, ReLU, log

*L* = ln(*e*ᵃ + ReLU(*b*)), *a* = 0,5, *b* = 2. İleri: `u = e^(0,5) = 1,648721`, *v* = ReLU(2) = 2, *s* = *u* + *v* = 3,648721, *L* = ln *s* = 1,294377. Geri: *s̄* = 1/*s* = 0,274069. *ū* = *s̄*, *v̄* = *s̄*. *ā* = *u*·*ū* = 1,648721·0,274069 = 0,451863. *b̄* = [*b* > 0] *v̄* = 0,274069. Kod çıktısı: `dL/da=0.451863 dL/db=0.274069`. Kapalı formül: ∂*L*/∂*a* = *e*ᵃ/(*e*ᵃ + *b*) ✓.

### Kod: sıfırdan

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

![Tek nöron eğitiminde kayıp eğrisi: ilk adımlarda hızlı düşüş, sonra yavaşlama](gorsel/k1-sek-04.png)

*Şekil 4. Tek nöron eğitiminde kayıp eğrisi. Noktalar kodun ürettiği 31 kayıp değeridir.*

Bu motor gerçek bir derin öğrenme çerçevesi değildir: yalnız skaler çalışır, vektörleştirme yoktur, tekrar eden hesaplar yavaştır. PyTorch aynı mantığı tensör işlemlerinin yerel türevleriyle yapar (Konu 2 ve Ders 3.6). PyTorch 2.15 (CPU) ile aynı ifadeler denendi: *L* = (*ab* + *a*)² için `a.grad=16`, `b.grad=-16`; ln(*e*ᵃ + ReLU(*b*)) için 0,451863 ve 0,274069; 6/2 için 0,5 ve −1,5; tek nöron eğitiminde kayıp adım 0'da 0,7520, adım 30'da 0,0110 ve son parametreler aynı (*w*₁ = 1,008, *w*₂ = 1,193, *b* = −0,036). Fark: `retain_graph=True` ile sıfırlamadan ikinci `backward` çağırınca PyTorch `a.grad=32` verir (yaprak gradyanı 16+16; ara düğümlerin gradyanı saklanmaz). Bu motor ara düğümlerde de biriktirdiği için 72 çıkar.

### Sık yapılan hatalar

**Hata 1.** Belirti: bir değişken iki yerde kullanıldığında gradyan yanlış (kodda 24 yerine 16). Neden: kapanışta `+=` yerine `=` yazıldı. Düzeltme: her kapanışta gradyanı biriktir; sayısal denetimi karşılaştırmadan geçme.

**Hata 2.** Belirti: eğitimde gradyanlar adım adım büyüyor, kayıp dağılıyor. Neden: `zero_grad` çağrılmadı. Düzeltme: her adımda ileri geçişten sonra, `backward`'dan önce sıfırla (bu kodda `kayip.zero_grad()`).

**Hata 3.** Belirti: gradyan yalnız bazı yollar için doğru. Neden: topolojik sıra yok; düğümler eksik gradyanla dağıtılıyor (kodda `dx=3`). Düzeltme: DFS ile topolojik sıra çıkar; tersten işle.

**Hata 4.** Belirti: parametre güncellemesi sonrası graf büyüyor, yavaşlıyor. Neden: `p = p - lr*p.grad` gibi `Value` işlemiyle güncelleme yeni düğümler üretir ve eski graf bellekte kalır. Düzeltme: güncellemeyi sayıya uygula (`p.data -= lr*p.grad`). PyTorch'ta karşılığı `torch.no_grad()` (Ders 3.6).

**Hata 5.** Belirti: `log` ya da `**` sonrası `nan` ya da `inf`. Neden: ln *a* için *a* ≤ 0, *a*⁻¹ için *a* = 0. Düzeltme: işlemin tanım kümesini bil; gerekirse girdiyi sınırla (Ders 3.1, log-sum-exp).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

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

### Kendin yap

1. **Kaynağa bakmadan yaz.** `Value` sınıfını yalnız `+`, `*`, `tanh`, `backward` ile baştan yaz (topolojik sıralama dahil). Beklenen çıktı: *a* = 2, *b* = −3, *L* = (*ab* + *a*)² için `L.data = 16`, `a.grad = 16`, `b.grad = -16`.
2. **Bozup ölç.** Motora `sigmoid` işlemi ekle (yerel türev *σ*(1 − *σ*), Ders 3.1). Üç farklı noktada sayısal gradyanla göreli farkı yazdır (< 10⁻⁶ beklenir). Sonra `+=`'ları `=` yap ve `L=(ab+a)^2` grafında hangi gradyanın bozulduğunu, sayısal denetimle göster.
3. **Medium yazısı.** Başlık: "100 satırda otomatik türev: gradyan nasıl kendi kendine hesaplanır?". Üç şekil fikri: (a) bir ifadenin hesap grafı; ileri değerler ve geri gradyanlar aynı şekilde; (b) iki yoldan kullanılan değişkende gradyan birikimi (Şekil 2'nin kendi sürümün); (c) doğru ve yanlış geri geçiş sırasını yan yana gösteren çizim.

## Konu 2: Matris biçiminde geri yayılım

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 3.1).** *X* şekli (*N*, *D*ᵢₙ) ve *W* şekli (*D*ₒᵤₜ, *D*ᵢₙ) iken *Y* = *XW*ᵀ + *b* tensörünün şekli nedir? Katmanın parametre sayısı kaçtır?

**Soru 2 (Ders 3.1).** Bir değişken çıktıyı iki farklı yoldan etkiliyorsa toplam türev nasıl bulunur?

**Soru 3 (Konu 1).** `Value` sınıfında `_backward` içinde gradyanlar neden `=` ile değil `+=` ile yazılır?

### Neden gerekli

Konu 1'de skaler bir motor yazdın. Her sayı ayrı bir `Value` nesnesiydi. Bu motor doğrudur ama çok yavaştır.

Bir doğrusal katman için bunu say. *N* = 64 örnek, *D*ᵢₙ = *D*ₒᵤₜ = 1024 olsun. Katman 64·1024·1024 ≈ 67 milyon çarpma yapar. Skaler motor bunların her biri için bir Python nesnesi ve bir `_backward` kapanışı kurar. Optimize edilmiş bir matris çarpımı (BLAS ya da GPU çekirdeği) aynı işi nesne kurmadan, bellekte ardışık dizilmiş sayılar üzerinde yapar. Bu yüzden büyüklük sırasıyla daha hızlıdır.

Çözüm: geri geçişi de matris çarpımı olarak yaz. Matris çarpımı BLAS ve GPU çekirdeklerinde çok hızlı çalışır. Bunun için üç şeyi bilmen gerekir:

- Vektör girdili, vektör çıktılı bir fonksiyonun türevi nedir (Jacobian).
- Geri geçiş neden Jacobian'ı kurmaz, yalnız onunla bir vektör çarpar (VJP).
- Doğrusal katman, aktivasyon ve sapma için bu çarpımların matris biçimi nedir.

Bu ders PyTorch'un `nn.Linear` geri geçişinin tam içeriğini verir. Konu 4'te bunları bir MLP'ye bağlayacaksın.

### Sezgi

#### Jacobian: her çıktının her girdiye duyarlılığı

Bir fonksiyon *n* sayı alıp *m* sayı verirse, "hangi çıktı hangi girdiye ne kadar bağlı" sorusunun cevabı bir tablodur: *m*×*n* tane kısmi türev. Bu tabloya Jacobian matrisi (Jacobian matrix) denir.

Doğrusal katman için bu tabloyu çizelim. Küçük bir örnek al: *N* = 3 örnek, *D*ᵢₙ = 4, *D*ₒᵤₜ = 2. *Y* altı sayıdan, *X* on iki sayıdan oluşur. Jacobian 6×12 olur. Şekil 1'de görüyorsun: tablonun çoğu sıfır.

![Doğrusal katmanın X'e göre Jacobian'ı: köşegen üzerinde W blokları, diğer her yer sıfır](gorsel/k2-sek-01.png)

*Şekil 1. Doğrusal katmanın Jacobian'ı. Y ve X satır sırasıyla düz vektöre açılmıştır. Mavi bloklar W'dir; kalan yer sıfırdır.*

Gerçek boyutlarda bu tablo hesaplanamayacak kadar büyür. *N* = 64, *D*ᵢₙ = *D*ₒᵤₜ = 1024 için Jacobian 4,29 milyar eleman tutar. Bu, float32 ile 16 GiB eder. Oysa *W* yalnız 4 MiB'tır. Aşağıdaki kodda bu sayıları ölçeceksin.

Geri geçişin hilesi şudur: Jacobian'ı hiç kurmazsın. Zaten ihtiyacın olan şey Jacobian değil, Jacobian ile bir vektörün çarpımıdır. Bu çarpımı doğrudan yazarsın.

#### Ağın ileri ve geri yolu: şekillerle

![Linear, ReLU, Linear, MSE zincirinde ileri geçiş şekilleri ve geri geçişte dolaşan gradyan şekilleri](gorsel/k2-sek-02.png)

*Şekil 2. İki katmanlı ağda ileri geçiş (siyah) ve geri geçiş (turuncu). Her ok üzerindeki sayı o tensörün şeklidir. Geri geçişte her tensör, ileri geçişteki aynı yerin tensörüyle aynı şekle sahiptir. X'in gradyanı gerekmez; çünkü X veridir.*

Şekil 2'den iki gözlem çıkar.

- Gradyan, ait olduğu değişkenle **aynı şekle** sahiptir. ∂*L*/∂*W* matrisi *W* ile aynı şekildedir. Bu kural dersin en güçlü denetim aracıdır.
- Her katman, kendisine gelen ∂*L*/∂*Y* tensörünü alır. İçeride iki iş yapar: parametre gradyanlarını hesaplar, ∂*L*/∂*X*'i bir önceki katmana verir.

### Matematik: adım adım

#### 1. Jacobian'ın tanımı

*f* fonksiyonu *n* boyutlu bir *x* ∈ ℝⁿ vektörünü *m* boyutlu bir *y* = *f*(*x*) ∈ ℝᵐ vektörüne götürsün. Çıktının *i*. elemanı *y*ᵢ = *f*ᵢ(*x*) olsun. Jacobian *J*, *m*×*n* şekilli bir matristir:

![Formül: J_{ij} = \frac{\partial y_i}{\partial x_j}, \qquad i = 1,\dots,m,\quad j = 1,\dots,n.](gorsel/k2-form-01.png)

Satır *i* çıktı *i*'nin tüm girdilere türevidir. Sütun *j* tüm çıktıların girdi *j*'ye türevidir. Küçük örnek: *f*(*x*₁, *x*₂) = (*x*₁*x*₂, *x*₁ + *x*₂²). Burada *n* = *m* = 2. Kısmi türevleri tek tek al: ∂*y*₁/∂*x*₁ = *x*₂, ∂*y*₁/∂*x*₂ = *x*₁, ∂*y*₂/∂*x*₁ = 1, ∂*y*₂/∂*x*₂ = 2*x*₂. Böylece

![Formül: J = \begin{pmatrix} x_2 & x_1 \\ 1 & 2x_2 \end{pmatrix}.](gorsel/k2-form-02.png)

*x* = (3, 2) noktasında `J = [[2, 3], [1, 4]]`.

#### 2. Vektör-Jacobian çarpımı (VJP)

Ağın sonunda skaler bir kayıp *L* var. *y* vektörünün *L*'ye etkisi *v*ᵢ = ∂*L*/∂*y*ᵢ sayılarıyla verilir. Bu *v* ∈ ℝᵐ vektörü, geri geçişte katmana *yukarıdan gelen gradyan* (upstream gradient) olarak ulaşır. Ödev: ∂*L*/∂*x*ⱼ değerini bul.

*L*, *x*ⱼ'ye bütün *y*ᵢ üzerinden bağlıdır. Çok değişkenli zincir kuralı (Ders 3.1) her yolun katkısını toplar:

![Formül: \frac{\partial L}{\partial x_j} = \sum_{i=1}^{m} \frac{\partial L}{\partial y_i}\,\frac{\partial y_i}{\partial x_j} = \sum_{i=1}^{m} v_i\, J_{ij}.](gorsel/k2-form-03.png)

Σᵢ *J*ᵢⱼ*v*ᵢ ifadesi *J*ᵀ matrisinin *j*. satırı ile *v*'nin çarpımıdır. Çünkü (*J*ᵀ)ⱼᵢ = *J*ᵢⱼ. Böylece

![Formül: \frac{\partial L}{\partial x} = J^\top v.](gorsel/k2-form-04.png)

> **Sonuç: VJP.** Geri geçişte bir katmanın işi *J*ᵀ*v* hesaplamaktır: gradyanı *y*'den *x*'e taşır. Gradyan sütun vektör kabul edilir ve değişkenle aynı şekildedir. *J*'nin kendisine ihtiyaç yoktur; yalnız bu çarpımın sonucu gerekir.

Örnek: yukarıdaki *f* için *x* = (3, 2), *v* = (1, −1) olsun. `Jᵀv = [[2, 1], [3, 4]]·(1, −1) = (2·1 + 1·(−1), 3·1 + 4·(−1)) = (1, −1)`.

#### 3. Jacobian'ın tamamı neden kurulmaz

Üç neden var.

1. **Bellek.** Doğrusal katmanda *J* şekli (*ND*ₒᵤₜ)×(*ND*ᵢₙ)'dir. *N* = 64, *D*ᵢₙ = *D*ₒᵤₜ = 1024 için 4,29 milyar eleman. Gerçek ağda katman sayısı da çok.
2. **Sıfırlar.** Şekil 1'de gördüğün gibi *J*'nin 1 − 1/*N* oranı sıfırdır. Sıfırlarla çarpmak boşa iştir.
3. **Maliyet.** *J*'yi kurmak, sonra *J*ᵀ*v* hesaplamak çok pahalıdır. Aşağıdaki formüller *J*ᵀ*v*'yi doğrudan, ileri geçişle aynı büyüklükte bir matris çarpımıyla verir.

Not: Ders 3.1'deki ileri mod / geri mod ayrımı burada geri modun karşılığıdır. Geri mod, her adımda *J*ᵀ*v* (bir vektör) taşır ve tek skaler kaybın bütün girdilere göre gradyanını tek geri geçişte verir. İleri mod ise her geçişte *Ju* (Jacobian-vektör çarpımı) taşır; aynı gradyan için *n* girdinin her biri için ayrı bir geçiş, yani *n* geçiş ister.

#### 4. Doğrusal katman: tek eleman indisleriyle türetme

Notasyon:

- `X ∈ ℝ^(N×D_in)`: girdi. *n* örnek sırası, *k* girdi özelliği sırası. Eleman: *X*ₙₖ.
- `W ∈ ℝ^(D_out×D_in)`: ağırlık. *j* çıktı birimi sırası. Eleman: *W*ⱼₖ.
- `b ∈ ℝ^(D_out)`: sapma. Eleman: *b*ⱼ.
- `Y ∈ ℝ^(N×D_out)`: çıktı. Eleman: *Y*ₙⱼ.
- *G*ₙⱼ = ∂*L*/∂*Y*ₙⱼ: yukarıdan gelen gradyan. *G*'nin şekli *Y* ile aynıdır: (*N*, *D*ₒᵤₜ).
- `δ_ab` Kronecker deltasıdır: *a* = *b* ise 1, değilse 0. Bir toplamda *δ* varsa toplam o indise çöker: `Σ_a δ_ab t_a = t_b`.

İleri geçişi indislerle yaz. Matris çarpımının tanımı gereği (*XW*ᵀ)ₙⱼ = Σₖ *X*ₙₖ(*W*ᵀ)ₖⱼ = Σₖ *X*ₙₖ*W*ⱼₖ. Buna sapmayı ekle:

![Formül: Y_{nj} = \sum_{k=1}^{D_{in}} X_{nk} W_{jk} + b_j.](gorsel/k2-form-05.png)

**(a) Ağırlık gradyanı ∂*L*/∂*W*ⱼₖ.** *W*ⱼₖ, kayba tüm `Y_(n′j′)` elemanları üzerinden etki eder. Zincir kuralı toplamı:

![Formül: \frac{\partial L}{\partial W_{jk}} = \sum_{n'=1}^{N}\sum_{j'=1}^{D_{out}} G_{n'j'}\,\frac{\partial Y_{n'j'}}{\partial W_{jk}}.](gorsel/k2-form-06.png)

Yerel türevi hesapla. `Y_(n′j′)` ifadesinde toplam indisini *k*′ olarak yeniden adlandır:

![Formül: \frac{\partial Y_{n'j'}}{\partial W_{jk}} = \frac{\partial}{\partial W_{jk}}\Big(\sum_{k'} X_{n'k'} W_{j'k'} + b_{j'}\Big) = \sum_{k'} X_{n'k'}\,\frac{\partial W_{j'k'}}{\partial W_{jk}}.](gorsel/k2-form-07.png)

`b_(j′)` *W*'ye bağlı değildir; türevi 0'dır. Bir ağırlık elemanının kendisine türevi 1, başka elemana türevi 0'dır: `∂W_(j′k′)/∂W_jk = δ_(j′j) δ_(k′k)`. Yerine koy; toplam *k*′ üzerinde `δ_(k′k)` ile çöker:

![Formül: \frac{\partial Y_{n'j'}}{\partial W_{jk}} = \sum_{k'} X_{n'k'}\,\delta_{j'j}\,\delta_{k'k} = \delta_{j'j}\,X_{n'k}.](gorsel/k2-form-08.png)

Bunu ilk toplama yerleştir. *j*′ toplamı `δ_(j′j)` ile çöker:

![Formül: \frac{\partial L}{\partial W_{jk}} = \sum_{n'}\sum_{j'} G_{n'j'}\,\delta_{j'j}\,X_{n'k} = \sum_{n'} G_{n'j}\,X_{n'k}.](gorsel/k2-form-09.png)

Son ifade matris çarpımının tanımıdır: (*G*ᵀ*X*)ⱼₖ = Σₙ(*G*ᵀ)ⱼₙ*X*ₙₖ = Σₙ *G*ₙⱼ*X*ₙₖ. Yani ∂*L*/∂*W* = *G*ᵀ*X*.

**(b) Sapma gradyanı ∂*L*/∂*b*ⱼ.** Aynı zincir kuralı:

![Formül: \frac{\partial L}{\partial b_j} = \sum_{n'}\sum_{j'} G_{n'j'}\,\frac{\partial Y_{n'j'}}{\partial b_j}, \qquad \frac{\partial Y_{n'j'}}{\partial b_j} = \delta_{j'j}.](gorsel/k2-form-10.png)

Çünkü `Y_(n′j′)` içinde `b_(j′)` bir toplanan olarak durur; *X* ve *W* terimleri *b*'ye bağlı değildir. `δ_(j′j)` ile *j*′ toplamı çöker:

![Formül: \frac{\partial L}{\partial b_j} = \sum_{n'} G_{n'j}.](gorsel/k2-form-11.png)

Bu, *G*'nin *j*. sütununun toplamıdır. Yani `∂L/∂b = Σ_n G_(n,:)` (batch ekseni boyunca toplam).

**(c) Girdi gradyanı ∂*L*/∂*X*ₙₖ.**

![Formül: \frac{\partial L}{\partial X_{nk}} = \sum_{n'}\sum_{j'} G_{n'j'}\,\frac{\partial Y_{n'j'}}{\partial X_{nk}}, \qquad \frac{\partial Y_{n'j'}}{\partial X_{nk}} = \sum_{k'} \frac{\partial X_{n'k'}}{\partial X_{nk}} W_{j'k'} = \sum_{k'} \delta_{n'n}\,\delta_{k'k}\,W_{j'k'} = \delta_{n'n}\,W_{j'k}.](gorsel/k2-form-12.png)

Yerleştir. *n*′ toplamı `δ_(n′n)` ile çöker:

![Formül: \frac{\partial L}{\partial X_{nk}} = \sum_{n'}\sum_{j'} G_{n'j'}\,\delta_{n'n}\,W_{j'k} = \sum_{j'} G_{nj'}\,W_{j'k} = (GW)_{nk}.](gorsel/k2-form-13.png)

Bu da matris çarpımının tanımıdır. Yani ∂*L*/∂*X* = *GW*.

> **Sonuç: doğrusal katmanın geri geçişi.** *Y* = *XW*ᵀ + *b* ve *G* = ∂*L*/∂*Y* ise:
>
> ![Formül: \frac{\partial L}{\partial W} = G^\top X,\qquad \frac{\partial L}{\partial b} = \sum_{n} G_{n,:}\;(\text{batch ekseninde toplam}),\qquad \frac{\partial L}{\partial X} = G\,W.](gorsel/k2-form-14.png)
>
> Şekiller: (*D*ₒᵤₜ, *D*ᵢₙ), (*D*ₒᵤₜ,), (*N*, *D*ᵢₙ). Her biri kendi değişkeniyle aynı şekildedir.

Kaynak okurken dikkat: d2l.ai ağırlığı (*D*ᵢₙ, *D*ₒᵤₜ) şeklinde tutar ve ileri geçişi *Y* = *XW* yazar. O düzende aynı türetme ∂*L*/∂*W* = *X*ᵀ*G* ve ∂*L*/∂*X* = *GW*ᵀ verir. Bu ders PyTorch'un `nn.Linear` düzenini (*W* şekli (*D*ₒᵤₜ, *D*ᵢₙ)) kullanır; iki sonuç birbirinin devriğidir.

#### 5. Şekil eşleme yöntemi: türevi şekillerden okumak

Formülleri ezberlemek yerine şekillerden kurabilirsin. Üç adım:

![Türetme kartı: 5. Şekil eşleme yöntemi: türevi şekillerden okumak](gorsel/k2-tur-01.png)

*Türetme kartı: Şekil eşleme yöntemi: türevi şekillerden okumak (adımlar numaralı).*

∂*L*/∂*W* için hedef (*D*ₒᵤₜ, *D*ᵢₙ). *G*'den *D*ₒᵤₜ, *X*'ten *D*ᵢₙ gelmeli. İki matrisin ortak boyutu *N* ve her ikisinde birinci eksen. Çarpımın iç boyutu *N* olması için *G*'yi transpoze et: (*D*ₒᵤₜ, *N*)·(*N*, *D*ᵢₙ). Sonuç *G*ᵀ*X*.

![Üç gradyan için matris çarpımı şekilleri: G devrik çarpı X, G çarpı W, birler satırı çarpı G](gorsel/k2-sek-03.png)

*Şekil 3. Şekil eşleme. Her satırda iç boyut (turuncu) eşleşir; kalan dış boyutlar hedef gradyanın şeklini verir. 1 simgesi, tüm elemanları 1 olan N uzunluklu vektördür.*

**Uyarı.** Şekil eşleme bir **denetimdir**, ispat değildir. *N* = *D*ᵢₙ gibi eşit boyutlarda yanlış formül de şekil denetiminden geçer. Bu yüzden yukarıda indislerle ispat yaptık ve aşağıda sayısal gradyanla doğrulayacağız.

#### 6. Batch üzerinden toplama

∂*L*/∂*W* = *G*ᵀ*X* formülünü elemanlarına aç:

![Formül: \Big(\frac{\partial L}{\partial W}\Big)_{jk} = \sum_{n=1}^{N} G_{nj}\,X_{nk} = \sum_{n=1}^{N} \big(g_n\, x_n^\top\big)_{jk}.](gorsel/k2-form-15.png)

Burada `x_n ∈ ℝ^(D_in)` örnek *n*'in girdi vektörü (*X*'in *n*. satırı), `g_n ∈ ℝ^(D_out)` örnek *n*'in çıktı gradyanı (*G*'nin *n*. satırı) ve *g*ₙ*x*ₙᵀ şekli (*D*ₒᵤₜ, *D*ᵢₙ) olan dış çarpımdır (outer product): (*g*ₙ*x*ₙᵀ)ⱼₖ = *g*ₙⱼ *x*ₙₖ.

Yani batch gradyanı, örnek başına gradyanların **toplamıdır**. Aynı şey sapma için de geçerlidir: ∂*L*/∂*b* = Σₙ *g*ₙ. Tek örnekte (*N* = 1) formüller ∂*L*/∂*W* = *g* *x*ᵀ, ∂*L*/∂*b* = *g*, ∂*L*/∂*x* = *W*ᵀ*g* olur. (*GW* formülünün tek satırı *g*ᵀ*W* satır vektörüdür; transpoze edince *W*ᵀ*g* çıkar.)

Kayıp batch ortalamasıysa *L* = (1/*N*) Σₙ ℓₙ, 1/*N* çarpanı yalnız bir kez yer alır: geri geçişin ilk adımında, kaybın türevi *G*'yi başlatırken. Katmanların içinde *N*'e bölmezsin. Konu 3'te bunu somut göreceksin.

> **Sonuç: batch toplamı.** ∂*L*/∂*W* = Σₙ *g*ₙ*x*ₙᵀ ve ∂*L*/∂*b* = Σₙ *g*ₙ. Batch gradyanı, örnek başına gradyanların toplamıdır. Ortalama kayıpta 1/*N* çarpanı *G*'nin içinde bir kez bulunur.

#### 7. Eleman bazlı aktivasyonun geri geçişi

*A* = *φ*(*Z*) olsun; *φ* skaler fonksiyon ve her elemana ayrı uygulanır: *A*ₙⱼ = *φ*(*Z*ₙⱼ). Bir çıktı yalnız kendi girdisine bağlıdır:

![Formül: \frac{\partial A_{n'j'}}{\partial Z_{nj}} = \varphi'(Z_{nj})\,\delta_{n'n}\,\delta_{j'j}.](gorsel/k2-form-16.png)

Jacobian köşegen bir matristir (vektöre açılmış hâliyle). Yukarıdan gelen gradyan `G^A_(n′j′) = ∂L/∂A_(n′j′)` olsun. Zincir kuralı:

![Formül: \frac{\partial L}{\partial Z_{nj}} = \sum_{n'}\sum_{j'} G^A_{n'j'}\,\varphi'(Z_{nj})\,\delta_{n'n}\,\delta_{j'j} = G^A_{nj}\,\varphi'(Z_{nj}).](gorsel/k2-form-17.png)

> **Sonuç: eleman bazlı aktivasyon.** ∂*L*/∂*Z* = ∂*L*/∂*A*⊙*φ*′(*Z*). Burada ⊙ eleman eleman çarpımdır (Hadamard çarpımı). Matris çarpımı yoktur; maliyet *O*(*ND*)'dir. ReLU için *φ*′(*z*) = 1 (*z* > 0), aksi hâlde 0; yani gradyan maske ile çarpılır. *z* = 0'da türev tanımsızdır; bu kod ve PyTorch 0 alır.

Ders 3.1'deki türevler burada kullanılır: tanh için 1 − *A*², sigmoid için *A*(1 − *A*). İkisi de ileri geçişte hesaplanan *A*'dan çıkar; bu yüzden *A* saklanır.

#### 8. Broadcast edilen sapmanın geri geçişi

İleri geçişte *b* şekli (*D*ₒᵤₜ,) iken *XW*ᵀ şekli (*N*, *D*ₒᵤₜ)'dir. NumPy, *b*'yi her satıra kopyalar (broadcast, Ders 3.1). Bunu açık yazarsan *Y* = *XW*ᵀ + **1** *b*ᵀ olur; **1**, *N* tane birden oluşan sütundur. Her *b*ⱼ tam *N* çıktıyı etkiler: `Y_1j, …, Y_Nj`. Bir değişken *N* yoldan etkiliyorsa gradyanlar toplanır (Soru 2). Bu, 4(b)'deki sonucun kendisidir.

![Solda b vektörünün iki satıra kopyalanması, sağda G matrisinin sütun toplamlarıyla db'nin bulunması](gorsel/k2-sek-04.png)

*Şekil 4. Broadcast'in geri geçişi toplamadır. Sayılar aşağıdaki elle örnekten gelir: G = [[0,5; 0]; [2,5; 0,5]], db = [3; 0,5].*

Genel kural (kısaca): ileri geçişte bir eksen boyunca **kopyalama** (broadcast) varsa, geri geçişte aynı eksen boyunca **toplama** vardır. Tersi de doğrudur: ileri geçişte toplama varsa geri geçişte kopyalama vardır. *b*'nin şekli (1, *D*ₒᵤₜ) ise toplamayı `keepdims=True` ile yap ki gradyan şekli korunsun.

> **Sonuç: broadcast.** İleri geçişte bir eksen boyunca kopyalama varsa geri geçişte aynı eksen boyunca toplama vardır. Sapma için `db = G.sum(axis=0)`, şekil (*D*ₒᵤₜ,).

#### 9. Maliyet

İleri geçişteki *XW*ᵀ çarpımı yaklaşık 2*ND*ᵢₙ*D*ₒᵤₜ kayan nokta işlemi (FLOP) tutar (her çarpmaya bir toplama eşlik eder). Geri geçişte iki matris çarpımı vardır: *G*ᵀ*X* ve *GW*. Her biri aynı büyüklüktedir. Yani doğrusal katmanda geri geçiş, ileri geçişin yaklaşık iki katı iş yapar; toplam yaklaşık üç katıdır. İlk katmanda *X* veridir, ∂*L*/∂*X* hesaplanmaz; bu çarpım atlanır.

Bellek notu: ∂*L*/∂*W* = *G*ᵀ*X* için *X* gerekir. Bu yüzden ileri geçişte her katmanın girdisi saklanır. Bu saklanan aktivasyonlar batch boyutu ve derinlikle doğrusal büyür; büyük batch'te eğitim belleğinin çoğu zaman en büyük kalemidir. Çıkarımda bu saklama gerekmez.

### Elle örnek

Ağ: tek doğrusal katman, ardından ReLU, ardından `L = ½ Σ_(n,j) (A_nj − T_nj)²` kaybı. *T* hedeftir. Sayılar:

![Formül: X = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix},\quad W = \begin{pmatrix} 1 & 0 \\ -1 & 2 \end{pmatrix},\quad b = \begin{pmatrix} 0{,}5 \\ -3{,}5 \end{pmatrix},\quad T = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}.](gorsel/k2-form-18.png)

Şekiller: *N* = 2, *D*ᵢₙ = 2, *D*ₒᵤₜ = 2. Bu örnekte indisler koddaki gibi 0'dan başlar: *Z*₀₀ ilk örneğin ilk çıktısıdır.

#### İleri geçiş

Önce `Wᵀ = [[1, −1], [0, 2]]`. Her *Z*ₙⱼ = Σₖ *X*ₙₖ*W*ⱼₖ + *b*ⱼ:

- *Z*₀₀ = 1·1 + 2·0 + 0,5 = 1,5
- *Z*₀₁ = 1·(−1) + 2·2 + (−3,5) = −1 + 4 − 3,5 = −0,5
- *Z*₁₀ = 3·1 + 4·0 + 0,5 = 3,5
- *Z*₁₁ = 3·(−1) + 4·2 + (−3,5) = −3 + 8 − 3,5 = 1,5

Yani `Z = [[1,5; −0,5]; [3,5; 1,5]]`. ReLU negatifi 0 yapar: `A = [[1,5; 0]; [3,5; 1,5]]`. Kayıp:

![Formül: L = \tfrac12\big[(1{,}5-1)^2 + (0-1)^2 + (3{,}5-1)^2 + (1{,}5-1)^2\big] = \tfrac12\,[0{,}25 + 1 + 6{,}25 + 0{,}25] = \tfrac12 \cdot 7{,}75 = 3{,}875.](gorsel/k2-form-19.png)

#### Geri geçiş

![Türetme kartı: Geri geçiş](gorsel/k2-tur-02.png)

*Türetme kartı: Geri geçiş (adımlar numaralı).*

#### Bir elemanı doğrudan sınayalım

*W*₀₀'ı 1'den 1 + *h*'ye çıkar. Bu, *Z*₀₀ = *X*₀₀*W*₀₀ + … ifadesini *X*₀₀*h* = 1·*h*, *Z*₁₀ ifadesini *X*₁₀*h* = 3*h* kadar artırır. Başka *Z* değişmez. *A*₀₀ ve *A*₁₀ pozitif olduğu için ReLU'dan aynen geçer. Kayıp değişimi (birinci mertebe): *G*₀₀ᴬ·*h* + *G*₁₀ᴬ·3*h* = 0,5*h* + 2,5·3*h* = 8*h*. Türev 8. Formülün verdiği *dW*₀₀ = 8 ile aynı. Burada yaptığımız, 4(a)'daki toplamın elle açılmış hâlidir.

Kodun çıktısı aşağıda bu sayıları verir; kod ve elle hesap aynı değerlere varır.

### Kod: sıfırdan

Kod dört parçadan oluşur. (1) Katman sınıfları: her biri `forward` ve `backward` bilir. (2) Elle örneğin aynısı. (3) Merkezi farkla sayısal gradyan ve göreli hata. (4) Jacobian'ı bir kez kurup `I_N ⊗ W` olduğunu doğrulama ve belleğini hesaplama. Sonunda iki katmanlı ağın bütün parametre gradyanları denetlenir.

Göreli hata ‖*a* − *n*‖/(‖*a*‖ + ‖*n*‖) ile ölçülür; *a* analitik, *n* sayısal gradyandır. Float64 kullanılır; float32 ile *h* = 10⁻⁶ adımı yuvarlama gürültüsüne gömülür.

```
import numpy as np

# ---------- Katmanlar: her biri ileri ve geri geçişi bilir ----------
class Linear:
    def __init__(self, d_in, d_out, rng):
        # W şekli (d_out, d_in); sapma b şekli (d_out,)
        self.W = rng.standard_normal((d_out, d_in)) * 0.5
        self.b = rng.standard_normal(d_out) * 0.1

    def forward(self, X):                  # X: (N, d_in)
        self.X = X                         # geri geçiş için girdiyi sakla
        return X @ self.W.T + self.b       # (N, d_out); b, N satıra broadcast edilir

    def backward(self, G):                 # G = dL/dY: (N, d_out)
        self.dW = G.T @ self.X             # (d_out, N) @ (N, d_in) = (d_out, d_in)
        self.db = G.sum(axis=0)            # batch ekseni üzerinden topla: (d_out,)
        return G @ self.W                  # (N, d_out) @ (d_out, d_in) = (N, d_in)

class ReLU:
    def forward(self, Z):
        self.maske = (Z > 0)               # türev: Z > 0 ise 1, değilse 0
        return np.where(self.maske, Z, 0.0)

    def backward(self, G):                 # eleman bazlı: eleman eleman çarp
        return np.where(self.maske, G, 0.0)

def mse(A, T):
    # L = 1/2 * (tüm elemanların toplamı) (A - T)^2 ; dL/dA = A - T
    return 0.5 * np.sum((A - T) ** 2), A - T

# ---------- 1) Elle örnek: 2x2 ----------
X = np.array([[1., 2.], [3., 4.]])
W = np.array([[1., 0.], [-1., 2.]])
b = np.array([0.5, -3.5])
T = np.ones((2, 2))
lin = Linear(2, 2, np.random.default_rng(0))
lin.W, lin.b = W, b
relu = ReLU()
Z = lin.forward(X)
A = relu.forward(Z)
L, GA = mse(A, T)
GZ = relu.backward(GA)
GX = lin.backward(GZ)
print("Z =", Z.tolist())
print("A =", A.tolist(), " L =", L)
print("GA =", GA.tolist())
print("GZ =", GZ.tolist())
print("dW =", lin.dW.tolist())
print("db =", lin.db.tolist())
print("dX =", GX.tolist())

# ---------- 2) Sayısal gradyan (merkezi fark) ----------
def sayisal_grad(f, P, h=1e-6):
    g = np.zeros_like(P)
    it = np.nditer(P, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        eski = P[i]
        P[i] = eski + h; fp = f()          # f(p + h)
        P[i] = eski - h; fm = f()          # f(p - h)
        P[i] = eski                        # eski değeri geri koy
        g[i] = (fp - fm) / (2 * h)
    return g

def bagil_hata(a, n):
    return np.linalg.norm(a - n) / (np.linalg.norm(a) + np.linalg.norm(n) + 1e-12)

f = lambda: mse(relu.forward(lin.forward(X)), T)[0]
print("hata dW:", bagil_hata(lin.dW, sayisal_grad(f, lin.W)))
print("hata db:", bagil_hata(lin.db, sayisal_grad(f, lin.b)))
print("hata dX:", bagil_hata(GX, sayisal_grad(f, X)))

# ---------- 3) Jacobian'ı kur ve I_N (x) W olduğunu göster ----------
N, d_in, d_out = 3, 4, 2
rng = np.random.default_rng(1)
lin2 = Linear(d_in, d_out, rng)
X2 = rng.standard_normal((N, d_in))
J = np.zeros((N * d_out, N * d_in))        # satır: Y'nin elemanı, sütun: X'in elemanı
h = 1e-6
for k in range(N * d_in):
    Xp = X2.copy().reshape(-1); Xp[k] += h
    Xm = X2.copy().reshape(-1); Xm[k] -= h
    yp = lin2.forward(Xp.reshape(N, d_in)).reshape(-1)
    ym = lin2.forward(Xm.reshape(N, d_in)).reshape(-1)
    J[:, k] = (yp - ym) / (2 * h)
print("J şekli:", J.shape, " kron(I_N, W) ile fark:",
      np.abs(J - np.kron(np.eye(N), lin2.W)).max())
G2 = rng.standard_normal((N, d_out))
vjp = (J.T @ G2.reshape(-1)).reshape(N, d_in)   # J^T v : tam Jacobian ile
print("VJP = G @ W ile aynı mı:", np.allclose(vjp, G2 @ lin2.W))

# Tam Jacobian ne kadar bellek ister? (float32 = 4 bayt)
for n, di, do in [(64, 1024, 1024), (256, 4096, 4096)]:
    elemanlar = (n * do) * (n * di)
    print(f"N={n}, d_in={di}, d_out={do}: Jacobian {elemanlar:,} eleman = {elemanlar*4/2**30:.1f} GiB; "
          f"W yalnız {do*di*4/2**20:.1f} MiB")

# ---------- 4) İki katmanlı ağ: Linear-ReLU-Linear, sayısal denetim ----------
rng = np.random.default_rng(42)
N, d0, d1, d2 = 5, 4, 6, 3
l1, a1, l2 = Linear(d0, d1, rng), ReLU(), Linear(d1, d2, rng)
Xb = rng.standard_normal((N, d0))
Tb = rng.standard_normal((N, d2))

def ileri():
    return mse(l2.forward(a1.forward(l1.forward(Xb))), Tb)

L, G = ileri()
G = l2.backward(G)          # önce son katman
G = a1.backward(G)
G = l1.backward(G)
print("L =", round(L, 6))
for ad, analitik, parametre in [("l1.W", l1.dW, l1.W), ("l1.b", l1.db, l1.b),
                                ("l2.W", l2.dW, l2.W), ("l2.b", l2.db, l2.b)]:
    sayisal = sayisal_grad(lambda: ileri()[0], parametre)
    print(f"{ad}: şekil {analitik.shape}, göreli hata {bagil_hata(analitik, sayisal):.2e}")
```

Beklenen çıktı:

```
Z = [[1.5, -0.5], [3.5, 1.5]]
A = [[1.5, 0.0], [3.5, 1.5]]  L = 3.875
GA = [[0.5, -1.0], [2.5, 0.5]]
GZ = [[0.5, 0.0], [2.5, 0.5]]
dW = [[8.0, 11.0], [1.5, 2.0]]
db = [3.0, 0.5]
dX = [[0.5, 0.0], [2.0, 1.0]]
hata dW: 2.9682753986098275e-11
hata db: 6.988898348446749e-11
hata dX: 7.585723852945788e-11
J şekli: (6, 12)  kron(I_N, W) ile fark: 3.183514563076528e-11
VJP = G @ W ile aynı mı: True
N=64, d_in=1024, d_out=1024: Jacobian 4,294,967,296 eleman = 16.0 GiB; W yalnız 4.0 MiB
N=256, d_in=4096, d_out=4096: Jacobian 1,099,511,627,776 eleman = 4096.0 GiB; W yalnız 64.0 MiB
L = 6.207293
l1.W: şekil (6, 4), göreli hata 1.75e-10
l1.b: şekil (6,), göreli hata 6.99e-11
l2.W: şekil (3, 6), göreli hata 1.43e-10
l2.b: şekil (3,), göreli hata 1.23e-10
```

Çıktıyı oku:

- `GZ`, `dW`, `db`, `dX` değerleri elle örnekteki sayılarla aynıdır. (`-0.0` yoktur; `np.where` ile sıfır işareti temizlendi.)
- Göreli hatalar 10⁻¹⁰ mertebesindedir. Bu, formüllerin doğru olduğunu gösterir. Merkezi farkın kesme hatası *h*² ile orantılıdır, yani 10⁻¹² mertebesinde. Baskın olan yuvarlama hatasıdır: yaklaşık `ε_float64/h` ≈ 10⁻¹⁶/10⁻⁶ = 10⁻¹⁰.
- Jacobian ile `I_N ⊗ W` arasındaki fark 10⁻¹¹'dir: Şekil 1'deki blok yapı doğrulandı.
- VJP, *J*ᵀ*v* ile *GW* aynı sonucu verir. Biri 16 GiB'lık matris ister, öbürü yalnız *W*'yi kullanır.

### Sık yapılan hatalar

**Hata 1.** *dW* için `G.T @ X` yerine `X.T @ G` yazmak → sonuç (*D*ᵢₙ, *D*ₒᵤₜ) çıkar, yani *W*ᵀ şeklinde. *D*ᵢₙ = *D*ₒᵤₜ ise şekil denetimi geçer ama ağırlıklar gerçek gradyanın devriğiyle güncellenir. Düzeltme: sonucu `W.shape` ile karşılaştır ve sayısal gradyan denetimi yap.

**Hata 2.** `db`'yi yanlış eksende toplamak (`axis=1`) → şekil (*N*,) çıkar; *N* = *D*ₒᵤₜ olursa fark edilmez. Düzeltme: batch ekseni her zaman 0'dır; `G.sum(axis=0)`.

**Hata 3.** İleri geçişte `X`'i saklamamak ya da sonradan yerinde değiştirmek → `dW` yanlış veriyle hesaplanır. Düzeltme: `self.X = X` ile referans tut ve girdiyi yerinde değiştirme.

**Hata 4.** 1/*N* çarpanını hem kayıpta hem katmanlarda uygulamak → gradyan *N* kat küçük çıkar. Düzeltme: ortalamayı yalnız kaybın gradyanında bir kez uygula.

**Hata 5.** Gradyan denetiminde ReLU'nun kırılma noktasına (*Z* ≈ 0) denk gelmek → sayısal gradyan iki taraftaki farklı eğimleri karıştırır; göreli hata beklenmedik büyür. Düzeltme: rastgele girdilerde nadir olur; yine de çıkarsa *h*'yi küçült ya da başka tohum dene.

**Hata 6.** Sayısal gradyanı float32 ile *h* = 10⁻⁶ alarak yapmak → fark gürültüde kaybolur. Düzeltme: denetimi float64 ile yap.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir doğrusal katmanda *N* = 32, *D*ᵢₙ = 100, *D*ₒᵤₜ = 10 olsun. ∂*L*/∂*W* tensörünün şekli nedir?

a) (100, 10): girdi sayısı önce, çıktı sayısı sonra gelir

b) (32, 10): batch boyutu ve çıktı sayısı kalır

c) (10, 100): gradyan, W ile aynı şekilde olur

d) (32, 100): batch boyutu ve girdi sayısı kalır

**Soru 2.** *N* = 8, *D*ᵢₙ = 5, *D*ₒᵤₜ = 3 için *Y*'nin *X*'e göre tam Jacobian'ı kaç elemanlıdır?

a) 15 eleman: yalnız *D*ᵢₙ*D*ₒᵤₜ sayısı kadar

b) 64 eleman: *N* kare, örnekler arası çiftler kadar

c) 120 eleman: *ND*ᵢₙ*D*ₒᵤₜ kadar, yani W'nin N katı

d) 960 eleman: (*ND*ₒᵤₜ)×(*ND*ᵢₙ) = 24×40

**Soru 3.** ReLU'dan önce *Z* = (−1, 2, 0.5) ve yukarıdan gelen gradyan *G*ᴬ = (3, 4, 5) ise ∂*L*/∂*Z* nedir?

a) (3, 4, 5): gradyan aynen geçer, ReLU bir kapı değildir

b) (0, 4, 5): negatif girdiye ait gradyan sıfırlanır

c) (0, 8, 2.5): gradyan girdi değeriyle çarpılır

d) (−3, 4, 5): gradyan girdinin işaretini taşır

**Soru 4.** `G = [[1, 2], [3, 4], [5, 6]]` (*N* = 3, *D*ₒᵤₜ = 2) ise ∂*L*/∂*b* nedir?

a) (9, 12): sütunlar toplanır, çünkü her b\_j üç satıra kopyalandı

b) (3, 7, 11): satırlar toplanır, çünkü her örnek ayrı bir yoldur

c) (3, 4): son satır alınır, çünkü b yalnız son örneğe uygulanır

d) (1, 2): ilk satır alınır, çünkü b ilk örnekte tanımlanır

**Soru 5.** Tek örnek için `W = [[2, 0], [1, 3]]`, yukarıdan gelen gradyan *g* = (1, 2) ise ∂*L*/∂*x* nedir? (*y* = *Wx* + *b*)

a) (2, 7): *Wg*, yani *W* ile doğrudan çarpılır

b) (4, 6): *W*ᵀ*g*, yani *gW* satır çarpımı

c) (3, 5): *g*'nin elemanlarına W'nin köşegeni eklenir

d) (2, 6): *g* ile *W*'nin köşegeni eleman eleman çarpılır

### Kendin yap

1. **Kaynağa bakmadan yaz.** Boş bir dosyada `Linear` ve `ReLU` sınıflarını ve merkezi fark gradyan denetimini yeniden yaz. Girdi: *N* = 7, *D*ᵢₙ = 5, *D*ₒᵤₜ = 4, rastgele veri. Beklenen: üç gradyanın (dW, db, dX) göreli hatası 10⁻⁸'in altında. İpucu: önce şekilleri kâğıda yaz, sonra kodla.
2. **Bozup ölç.** `db` hesabını `G.sum(axis=1)`'e, sonra `dW`'yi `X.T @ G`'ye çevir. Her seferinde (a) *N* = *D*ₒᵤₜ iken, (b) *N* ≠ *D*ₒᵤₜ iken ne olduğunu yaz. Hangisinde şekil hatası alırsın, hangisinde yalnız sayısal denetim yakalar? Göreli hatayı tabloya yaz.
3. **Medium yazısı.** Başlık: "Geri yayılımı şekillerden okumak: nn.Linear'ın gradyanı neden G'nin devriği çarpı X". Şekil fikirleri: (1) köşegen bloklu Jacobian ve yanında 16 GiB / 4 MiB karşılaştırması; (2) üç matris çarpımının iç boyutlarını renklendiren şekil eşleme çizimi; (3) broadcast'in ileri ve geri hâlini yan yana gösteren küçük sayılı çizim.

## Konu 3: Softmax ve çapraz entropinin gradyanı

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 3.1).** Softmax'ın iki temel özelliği nedir?

**Soru 2 (Ders 3.1).** Çok sınıflı çapraz entropi kaybının formülü nedir? One-hot etiketle neye indirgenir?

**Soru 3 (Konu 2).** Bir fonksiyonun Jacobian'ı *J* ve yukarıdan gelen gradyan *v* = ∂*L*/∂*y* ise girdi gradyanı nedir? Jacobian neden kurulmaz?

### Neden gerekli

Her sınıflandırma ağının geri geçişi aynı yerden başlar: logit'lere göre kaybın gradyanı. Bu gradyan, ağın geri kalanına giden bütün öğrenme sinyalidir.

Softmax ve çapraz entropiyi ayrı ayrı türetip zincirleyebilirsin. Ama bu yol iki sorun çıkarır:

- Kalabalık: *C* sınıf için *C*×*C* Jacobian ve her yerde 1/*p*ᵢ bölmesi.
- Sayısal kırılganlık: *p*ᵢ çok küçülürse 1/*p*ᵢ taşar. Aşağıda göreceğin gibi sonuç `NaN` olur.

İki işlem birleşince her şey sadeleşir: ∂*L*/∂*z* = *p* − *y*. Tahmin eksi hedef. Bu formül `nn.CrossEntropyLoss` ile `F.cross_entropy` içinde işler. PyTorch kaybı `log_softmax` ile `nll_loss` birleşimi olarak hesaplar; ara adımda *p* ve 1/*p* bölmesi hiç oluşmaz, geri geçiş de *p* − *y* sonucuna eşdeğerdir. Neden böyle olduğunu bu derste kâğıtta görürsün.

Bu ders ayrıca üç soruyu cevaplar: Batch ortalamasında 1/*N* nereye girer? İkili çapraz entropide aynı sonuç çıkar mı? Etiket yumuşatma gradyanı nasıl değiştirir?

### Sezgi

#### Softmax'ın türevi bir tablodur

Softmax *C* sayı alır ve *C* olasılık verir. Her çıktı her girdiye bağlıdır: bir logit'i büyütürsen o sınıfın olasılığı artar, hepsinin toplamı 1 kaldığı için diğerleri azalır. Bu duyarlılık tablosu *C*×*C* bir matristir. Şekil 1, *z* = (2, 1, 0,1) için bu tabloyu gösterir.

![Softmax Jacobian matrisi: köşegen pozitif, köşegen dışı negatif](gorsel/k3-sek-01.png)

*Şekil 1. z = (2; 1; 0,1) için softmax Jacobian'ı (kodla hesaplandı). Köşegen pozitif: kendi logit'ini artırmak kendi olasılığını artırır. Köşegen dışı negatif: başka sınıfın logit'ini artırmak bu sınıfı azaltır. Her satırın toplamı 0'dır.*

#### Birleşince: tahmin eksi hedef

Aynı *z* için doğru sınıf 1 olsun. Çapraz entropi kaybının logit'lere gradyanı, ham olasılık ile hedef arasındaki farktır. Şekil 2'de üç çubuk grubu görürsün.

![Üç sınıflı örnekte p, y ve p−y çubukları](gorsel/k3-sek-02.png)

*Şekil 2. Üç sınıflı örnek: p (mavi), hedef y (yeşil) ve gradyan p − y (turuncu). Doğru sınıfın gradyanı negatif: o logit'i artırmak kaybı azaltır. Yanlış sınıfların gradyanı pozitif: onları artırmak kaybı büyütür. Üç sayının toplamı 0'dır.*

Eğitimde güncelleme gradyanın tersine gider. Yani doğru sınıfın logit'i artar, yanlışlarınki azalır. Hata ne kadar büyükse itme o kadar güçlüdür. Doğru sınıfa *p* = 1 verirsen gradyan sıfır olur; öğrenme durur.

### Matematik: adım adım

Notasyon:

- `z ∈ ℝ^C`: logit vektörü; *C* sınıf sayısı; *z*ᵢ elemanı.
- `S = Σ_(k=1)^C e^(z_k)`: softmax'ın paydası.
- `p_i = e^(z_i)/S`: softmax çıktısı; *p*ᵢ > 0 ve Σᵢ *p*ᵢ = 1.
- `y ∈ ℝ^C`: hedef dağılım; *y*ᵢ ≥ 0, Σᵢ *y*ᵢ = 1. One-hot ya da yumuşatılmış olabilir.
- *L* = −Σᵢ *y*ᵢ ln *p*ᵢ: çapraz entropi.
- *δ*ᵢⱼ: Kronecker deltası; *i* = *j* ise 1, değilse 0.

#### 1. Softmax'ın Jacobian'ı

Hedef: ∂*p*ᵢ/∂*z*ⱼ. Bölüm türevi kuralını kullan: (*u*/*v*)′ = (*u*′*v* − *uv*′)/*v*². Burada `u = e^(z_i)`, *v* = *S*. Önce *S*'nin türevi: toplamdaki yalnız *k* = *j* terimi *z*ⱼ'ye bağlıdır, yani

![Formül: \frac{\partial S}{\partial z_j} = e^{z_j}.](gorsel/k3-form-01.png)

**Durum *i* = *j*.** Pay da *z*ᵢ'ye bağlıdır: `∂e^(z_i)/∂z_i = e^(z_i)`. Kural uygulanır:

![Formül: \frac{\partial p_i}{\partial z_i} = \frac{e^{z_i}\,S - e^{z_i}\,e^{z_i}}{S^2} = \frac{e^{z_i}}{S} - \left(\frac{e^{z_i}}{S}\right)^2 = p_i - p_i^2 = p_i(1 - p_i).](gorsel/k3-form-02.png)

**Durum *i* ≠ *j*.** Pay `e^(z_i)`, *z*ⱼ'ye bağlı değildir: *u*′ = 0. Kural:

![Formül: \frac{\partial p_i}{\partial z_j} = \frac{0\cdot S - e^{z_i}\,e^{z_j}}{S^2} = -\frac{e^{z_i}}{S}\cdot\frac{e^{z_j}}{S} = -p_i\,p_j.](gorsel/k3-form-03.png)

İki durum tek formülde birleşir. *i* = *j* iken *δ*ᵢⱼ = 1 ve *p*ᵢ(1 − *p*ⱼ) = *p*ᵢ(1 − *p*ᵢ); *i* ≠ *j* iken *δ*ᵢⱼ = 0 ve *p*ᵢ(0 − *p*ⱼ) = −*p*ᵢ*p*ⱼ. Yani

![Formül: \frac{\partial p_i}{\partial z_j} = p_i\,(\delta_{ij} - p_j), \qquad J = \mathrm{diag}(p) - p\,p^\top.](gorsel/k3-form-04.png)

Çapraz denetim (log yoluyla): ln *p*ᵢ = *z*ᵢ − ln *S* olduğundan `∂ln p_i/∂z_j = δ_ij − e^(z_j)/S = δ_ij − p_j`. Zincir kuralı ∂*p*ᵢ/∂*z*ⱼ = *p*ᵢ∂ln *p*ᵢ/∂*z*ⱼ verir; aynı sonuç.

> **Sonuç: softmax Jacobian'ı.** ∂*p*ᵢ/∂*z*ⱼ = *p*ᵢ(*δ*ᵢⱼ − *p*ⱼ), yani *i* = *j* için *p*ᵢ(1 − *p*ᵢ), *i* ≠ *j* için −*p*ᵢ*p*ⱼ. Matris: *J* = diag(*p*) − *pp*ᵀ. Simetriktir. Satır toplamı Σⱼ *J*ᵢⱼ = *p*ᵢ − *p*ᵢ Σⱼ *p*ⱼ = 0; yani *J***1** = 0. Bu, kaydırmaya değişmezliğin türev biçimidir: tüm *z*ⱼ birlikte artarsa *p* değişmez.

#### 2. Çapraz entropi ile birleştirme

Önce kaybın *p*'ye türevi. *L* = −Σᵢ *y*ᵢ ln *p*ᵢ ve ∂ln *p*ᵢ/∂*p*ᵢ = 1/*p*ᵢ:

![Formül: \frac{\partial L}{\partial p_i} = -\frac{y_i}{p_i}.](gorsel/k3-form-05.png)

Şimdi zincir kuralı: *L*, *z*ⱼ'ye bütün *p*ᵢ'ler üzerinden bağlıdır (Ders 3.1, Konu 2: VJP).

![Formül: \frac{\partial L}{\partial z_j} = \sum_{i=1}^{C} \frac{\partial L}{\partial p_i}\,\frac{\partial p_i}{\partial z_j}.](gorsel/k3-form-06.png)

Toplamı iki parçaya böl: *i* = *j* terimi ve *i* ≠ *j* terimleri.

- *i* = *j* terimi: (−*y*ⱼ/*p*ⱼ)*p*ⱼ(1 − *p*ⱼ) = −*y*ⱼ(1 − *p*ⱼ) = −*y*ⱼ + *y*ⱼ*p*ⱼ.
- *i* ≠ *j* terimleri: `Σ_(i≠j) (−y_i/p_i)(−p_i p_j) = p_j Σ_(i≠j) y_i = p_j (1 − y_j)`. Burada `Σ_(i≠j) y_i = 1 − y_j` çünkü Σᵢ *y*ᵢ = 1.

İkisini topla:

![Formül: \frac{\partial L}{\partial z_j} = -y_j + y_j p_j + p_j - p_j y_j = p_j - y_j.](gorsel/k3-form-07.png)

*y*ⱼ*p*ⱼ terimleri birbirini götürür. 1/*p*ᵢ bölmeleri *p*ᵢ çarpanıyla sadeleşti; bu sadeleşme sayısal kararlılığın kaynağıdır (bölüm 6).

**Kısa yol.** Aynı sonuca log-sum-exp ile tek adımda varılır. Σᵢ *y*ᵢ = 1 olduğundan

![Formül: L = -\sum_i y_i (z_i - \ln S) = -\sum_i y_i z_i + \ln S\sum_i y_i = -\sum_i y_i z_i + \ln S.](gorsel/k3-form-08.png)

Türev: ∂(−Σᵢ *y*ᵢ*z*ᵢ)/∂*z*ⱼ = −*y*ⱼ ve `∂ln S/∂z_j = e^(z_j)/S = p_j`. Toplam *p*ⱼ − *y*ⱼ. Önemli: bu türetme Σᵢ *y*ᵢ = 1 varsayar. Toplam 1 değilse sonuç *p*ⱼ Σᵢ *y*ᵢ − *y*ⱼ olur.

> **Sonuç: softmax + çapraz entropi.**
>
> ![Formül: \frac{\partial L}{\partial z} = p - y.](gorsel/k3-form-09.png)
>
> Her bileşen [−1, 1] aralığındadır. One-hot *y* için ‖*p* − *y*‖ ≤ √2 (aşağıda). Bileşenlerin toplamı 0'dır: Σⱼ(*p*ⱼ − *y*ⱼ) = 1 − 1 = 0.

Norm sınırının kanıtı: *y* doğru sınıf *c*'de one-hot olsun ve `q = 1 − p_c = Σ_(i≠c) p_i` olsun. `‖p − y‖^2 = (1 − p_c)^2 + Σ_(i≠c) p_i^2 = q^2 + Σ_(i≠c) p_i^2`. Pozitif sayılar için Σ *p*ᵢ² ≤ (Σ *p*ᵢ)², yani `Σ_(i≠c) p_i^2 ≤ q^2`. Böylece ‖*p* − *y*‖² ≤ 2*q*² ≤ 2. Logit ne kadar büyük olursa olsun gradyan sınırlıdır.

#### 3. Batch ortalaması ve 1/*N*

Batch'te *N* örnek var. *Z* şekli (*N*, *C*), *Y* şekli (*N*, *C*), satır *n* örnek *n*'dir. Ortalama kayıp:

![Formül: L = \frac{1}{N}\sum_{m=1}^{N} L_m, \qquad L_m = -\sum_i Y_{mi}\ln P_{mi}.](gorsel/k3-form-10.png)

*L*ₘ yalnız `Z_(m,:)` satırına bağlıdır. *Z*ₙⱼ'ye türev alırken *m* ≠ *n* terimleri sıfırdır:

![Formül: \frac{\partial L}{\partial Z_{nj}} = \frac{1}{N}\,\frac{\partial L_n}{\partial Z_{nj}} = \frac{1}{N}\,(P_{nj} - Y_{nj}).](gorsel/k3-form-11.png)

> **Sonuç: batch.** *G* = ∂*L*/∂*Z* = (1/*N*)(*P* − *Y*), şekil (*N*, *C*). Toplam kayıp kullanırsan (`reduction='sum'`) 1/*N* yoktur: *G* = *P* − *Y*. Konu 2'deki 1/*N* kuralı budur: ortalama yalnız burada, bir kez uygulanır. PyTorch'ta `reduction='mean'` varsayılandır.

#### 4. Sigmoid ve ikili çapraz entropi

Tek bir logit *z*, *p* = *σ*(*z*) = 1/(1 + *e*⁻ᶻ) ve etiket *y* ∈ {0, 1} olsun. İkili çapraz entropi (Ders 3.1):

![Formül: L = -\big[\,y\ln p + (1-y)\ln(1-p)\,\big].](gorsel/k3-form-12.png)

Adım 1, *p*'ye türev:

![Formül: \frac{\partial L}{\partial p} = -\frac{y}{p} + \frac{1-y}{1-p} = \frac{-y(1-p) + (1-y)p}{p(1-p)} = \frac{p - y}{p(1-p)}.](gorsel/k3-form-13.png)

Pay: −*y* + *yp* + *p* − *yp* = *p* − *y*. Adım 2, sigmoid türevi: *σ*′(*z*) = *σ*(*z*)(1 − *σ*(*z*)) = *p*(1 − *p*) (Ders 3.1). Zincir kuralı:

![Formül: \frac{\partial L}{\partial z} = \frac{p - y}{p(1-p)}\cdot p(1-p) = p - y.](gorsel/k3-form-14.png)

> **Sonuç: sigmoid + BCE.** ∂*L*/∂*z* = *σ*(*z*) − *y*. Aynı biçim: tahmin eksi hedef. İki sınıflı softmax ile aynıdır: *z*₁ ve *z*₀ iki logit ise *p*₁ = *σ*(*z*₁ − *z*₀). Gradyan fark logit'i *d* = *z*₁ − *z*₀'a göre *p*₁ − *y*₁ çıkar; *z*₁ için *p*₁ − *y*₁, *z*₀ için *p*₀ − *y*₀ = −(*p*₁ − *y*₁).

#### 5. Bu sadelik sayısal kararlılığa ne kazandırır

Saf yol: *p*'yi hesapla, ln *p* al, ardından zincirle: −*y*ᵢ/*p*ᵢ ve *p*ᵢ(1 − *p*ᵢ) çarpımı. Bir logit en büyük logit'ten çok küçükse, kaydırmadan sonra `e^(z_i−max(z))` alttan taşar (underflow) ve tam 0 olur (float64'te *z*ᵢ − max(*z*) < −745 civarı). O zaman:

- *p*ᵢ = 0 olur; ln *p*ᵢ = −∞; kayıp sonsuz.
- ∂*L*/∂*p*ᵢ = −*y*ᵢ/0 = −∞.
- *J* elemanı *p*ᵢ(1 − *p*ᵢ) = 0. Sonuç −∞·0 = `NaN`.

Birleşik formül *p* − *y* hiçbir bölme içermez. *p*ᵢ = 0 olsa bile gradyan 0 − *y*ᵢ olarak sonlu çıkar. Kayıp tarafında da log-softmax, *z* − max(*z*) − ln Σ *e*ᶻ⁻ᵐᵃˣ⁽ᶻ⁾ biçiminde hesaplanır (Ders 3.1); −∞ hiç oluşmaz. Kodda bu kıyas var.

İkinci kazanç öğrenme sinyali ile ilgilidir. Sigmoid çıktısına MSE uygularsan *L* = ½(*p* − *y*)², ∂*L*/∂*z* = (*p* − *y*) *p*(1 − *p*) olur. Model çok yanlış ve emin ise (*y* = 1, *z* = −10) *p*(1 − *p*) ≈ 4,5·10⁻⁵ gradyanı yok eder. Çapraz entropi bu çarpanı sadeleştirir ve gradyan ≈ −1 kalır (Şekil 3). Yanlış olduğunda en çok öğrenir.

![Çapraz entropi ve MSE gradyanı logit'e göre](gorsel/k3-sek-03.png)

*Şekil 3. Doğru etiket y = 1 iken logit z'ye göre gradyan (formüllerden hesaplandı). Çapraz entropi (mavi) yanlış tahminde −1'e yaklaşır. Sigmoid + MSE (turuncu) z ≪ 0 bölgesinde sıfıra gider: doygunluk gradyanı öldürür.*

#### 6. Etiket yumuşatma (label smoothing)

Sert hedef one-hot'tur: `y_c = 1`, diğerleri 0. Yumuşatılmış hedef *ε* ∈ (0, 1) ile

![Formül: \tilde y = (1-\varepsilon)\,y + \frac{\varepsilon}{C}\mathbf{1}.](gorsel/k3-form-15.png)

Doğru sınıfta `ỹ_c = 1 − ε + ε/C`; diğer sınıflarda *ε*/*C*. Toplam: (1 − *ε* + *ε*/*C*) + (*C* − 1)*ε*/*C* = 1 − *ε* + *ε* = 1. Yani Σ *ỹ* = 1 ve bölüm 2'nin türetmesi aynen geçerlidir:

![Formül: \frac{\partial L}{\partial z} = p - \tilde y = (p - y) + \varepsilon\left(y - \frac{1}{C}\mathbf{1}\right).](gorsel/k3-form-16.png)

İkinci terim, *ε*(*y* − 1/*C*), doğru sınıfta +*ε*(1 − 1/*C*), yanlışlarda −*ε*/*C* değerindedir. Etkisi şudur:

- Sert hedefle gradyan `p_c − 1` hiçbir zaman tam sıfır olmaz: `p_c → 1` için logit farkı sonsuza gider. Ağ bu yüzden logit'leri şişirir.
- Yumuşak hedefle gradyan, `p_c = 1 − ε + ε/C` olduğunda sıfırdır. Diğer *C* − 1 logit eşit ve `g = z_c − z_(diğer)` ise `p_c = e^g/(e^g + C − 1)`. Sıfır noktası: *e*ᵍ/(*e*ᵍ + *C* − 1) = 1 − *ε* + *ε*/*C*. Çöz: *g*\* = ln[(1 − *ε* + *ε*/*C*)(*C* − 1) / (1 − (1 − *ε* + *ε*/*C*))] = ln[(1 − *ε* + *ε*/*C*)(*C* − 1) / (*ε*(*C* − 1)/*C*)] = ln[(1 − *ε* + *ε*/*C*) / (*ε*/*C*)]. *ε* = 0,1, *C* = 10 için *g*\* = ln(0,91/0,01) = ln 91 ≈ 4,51.

![Sert ve yumuşatılmış hedefle doğru sınıf gradyanı](gorsel/k3-sek-04.png)

*Şekil 4. Doğru sınıf logit'ine gradyan, logit farkına göre (C = 10, formülden hesaplandı). Sert hedef (mavi) sıfıra yalnız sonsuzda yaklaşır. Yumuşak hedef (turuncu) fark ≈ 4,51'de sıfırı keser; ötesinde gradyan pozitif olur ve logit'i geri çeker.*

Yumuşak hedefle doğru sınıfın logit'i sınırsız büyümez; ağ "çok emin" olmaktan vazgeçirilir. Bu bir düzenlileştirmedir (Ders 3.5'te ayrıntılı).

> **Sonuç: etiket yumuşatma.** *ỹ* = (1 − *ε*)*y* + *ε*/*C* ise ∂*L*/∂*z* = *p* − *ỹ* = (*p* − *y*) + *ε*(*y* − 1/*C*). Gradyan `p_c = 1 − ε + ε/C` iken sıfırlanır; logit farkı *g*\* = ln[(1 − *ε* + *ε*/*C*) / (*ε*/*C*)] ile sınırlı kalır (*ε* = 0,1, *C* = 10 için 4,51).

### Elle örnek

#### Üç sınıflı tek örnek

*z* = (2, 1, 0,1), doğru sınıf 1: *y* = (1, 0, 0).

![Türetme kartı: Üç sınıflı tek örnek](gorsel/k3-tur-01.png)

*Türetme kartı: Üç sınıflı tek örnek (adımlar numaralı).*

#### Aynı sonucu Jacobian yolundan bul

∂*L*/∂*p* = −*y*/*p* = (−1/0,659001, 0, 0) = (−1,51745, 0, 0). *J* simetrik olduğu için *J*ᵀ*v* = *Jv* ve *v*'nin yalnız ilk elemanı sıfırdan farklı: sonuç *J*'nin ilk sütununun −1,51745 katıdır. İlk sütun (Şekil 1'den): (0,2247, −0,1598, −0,0650). Çarpım:

- 0,224719×(−1,51745) = −0,340999
- −0,159764×(−1,51745) = 0,242433
- −0,064955×(−1,51745) = 0,098566

Aynı vektör: *p* − *y*. Birleşik formül, *J*'yi kurmadan bu sonucu verir.

#### Batch: *N* = 2

İkinci örnek: *z* = (0,5, 2,5, −1), doğru sınıf 2. Üstel değerler: 1,648721, 12,182494, 0,367879; toplam 14,199094. *p* = (0,116115, 0,857977, 0,025909). Kayıp −ln 0,857977 = 0,153178. Batch ortalaması: *L* = (0,417030 + 0,153178)/2 = 0,285104.

Gradyan *G* = (*P* − *Y*)/*N*:

- Örnek 1: (−0,340999, 0,242433, 0,098566)/2 = (−0,170499, 0,121216, 0,049283).
- Örnek 2: (0,116115, 0,857977 − 1, 0,025909)/2 = (0,058057, −0,071012, 0,012954).

#### Etiket yumuşatma: *ε* = 0,1, *C* = 3

Yumuşak hedef: *ỹ*₁ = 0,9 + 0,1/3 = 0,933333; *ỹ*₂ = *ỹ*₃ = 0,1/3 = 0,033333. Gradyan *p* − *ỹ* = (0,659001 − 0,933333, 0,242433 − 0,033333, 0,098566 − 0,033333) = (−0,274332, 0,209100, 0,065233). Sert hedefe göre doğru sınıfın itme gücü 0,341'den 0,274'e düştü. Yumuşak kayıp: 0,933333×0,417030 + 0,033333×1,417030 + 0,033333×2,317030 = 0,5137.

Kodun çıktısı aşağıda bu sayıların hepsini verir.

### Kod: sıfırdan

Kod yedi bölümden oluşur: (1) softmax Jacobian'ı ve sayısal Jacobian; (2) tek örnekte *p* − *y* ve Jacobian yolu; (3) batch ve 1/*N*; (4) etiket yumuşatma; (5) sigmoid + BCE; (6) saf yolun `NaN` üretmesi; (7) sigmoid + MSE ile çapraz entropi gradyanı karşılaştırması. `softmax` ve `log_softmax` kararlı yazılır: önce en büyük logit çıkarılır.

```
import numpy as np
np.set_printoptions(precision=6, suppress=True)

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)         # kaydırma: sonucu değiştirmez, taşmayı önler
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))   # log-sum-exp

def ce_loss(z, y):
    # z: (N, C) logit; y: (N, C) hedef dağılım (one-hot ya da yumuşatılmış)
    return -(y * log_softmax(z)).sum(axis=-1).mean()          # örnek başına kayıp, sonra batch ortalaması

def ce_grad(z, y):
    # dL/dz = (p - y) / N   (1/N: ortalama alındığı için)
    return (softmax(z) - y) / z.shape[0]

def sayisal_grad(f, P, h=1e-6):
    g = np.zeros_like(P)
    for i in np.ndindex(*P.shape):
        eski = P[i]
        P[i] = eski + h; fp = f()
        P[i] = eski - h; fm = f()
        P[i] = eski
        g[i] = (fp - fm) / (2 * h)
    return g

# ---------- 1) Softmax Jacobian'ı: diag(p) - p p^T ----------
z = np.array([2.0, 1.0, 0.1])
p = softmax(z)
J = np.diag(p) - np.outer(p, p)                   # i=j: p_i(1-p_i); i!=j: -p_i p_j
J_say = np.zeros((3, 3))
for j in range(3):                                # sayısal Jacobian: sütun j = softmax'ın z_j'ye türevi
    zp, zm = z.copy(), z.copy()
    zp[j] += 1e-6; zm[j] -= 1e-6
    J_say[:, j] = (softmax(zp) - softmax(zm)) / 2e-6
print("p =", p)
print("J =\n", J)
print("sayısal J ile en büyük fark:", np.abs(J - J_say).max())
print("J @ 1 =", J @ np.ones(3), "(sıfır: kaydırmaya değişmezlik)")

# ---------- 2) Tek örnek: gradyan p - y ----------
y = np.array([[1.0, 0.0, 0.0]])
Z = z[None, :]
print("L =", ce_loss(Z, y))
print("p - y =", ce_grad(Z, y)[0])
print("sayısal =", sayisal_grad(lambda: ce_loss(Z, y), Z)[0])
v = -y[0] / p                                     # dL/dp
print("J^T v (Jacobian yolu) =", J.T @ v)

# ---------- 3) Batch (N=2): 1/N çarpanı ----------
Zb = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, -1.0]])
Yb = np.array([[1.0, 0, 0], [0, 1.0, 0]])
print("P =\n", softmax(Zb))
print("L (ortalama) =", ce_loss(Zb, Yb))
print("G = (P - Y)/N =\n", ce_grad(Zb, Yb))
print("sayısal G =\n", sayisal_grad(lambda: ce_loss(Zb, Yb), Zb))

# ---------- 4) Etiket yumuşatma ----------
eps, C = 0.1, 3
ys = (1 - eps) * y + eps / C                      # yumuşatılmış hedef; toplam hâlâ 1
print("yumuşak hedef =", ys[0], " toplam =", ys.sum())
print("p - y_yumuşak =", ce_grad(Z, ys)[0])
print("sayısal       =", sayisal_grad(lambda: ce_loss(Z, ys), Z)[0])
print("ek terim eps*(y - 1/C) =", eps * (y[0] - 1 / C))
C10, g = 10, np.log((1 - eps + eps / 10) / (eps / 10))
print(f"C=10, eps=0.1: gradyanın sıfırlandığı logit farkı = {g:.4f}")

# ---------- 5) Sigmoid + ikili çapraz entropi: aynı sadelik ----------
sig = lambda t: 1 / (1 + np.exp(-t))
zz, yy = np.array([0.7]), 1.0
bce = lambda: float(-(yy * np.log(sig(zz)) + (1 - yy) * np.log(1 - sig(zz)))[0])
print("BCE gradyanı sigmoid(z)-y =", (sig(zz) - yy)[0], " sayısal =", sayisal_grad(bce, zz)[0])

# ---------- 6) Sayısal kararlılık: p'yi önce hesaplayan saf yol ----------
zk = np.array([-1000.0, 0.0])                     # doğru sınıf 0, ama logit çok küçük
yk = np.array([1.0, 0.0])
with np.errstate(all="ignore"):
    e = np.exp(zk); pk = e / e.sum()              # p = [0, 1]; exp(-1000) alttan taşar: 0
    dLdp = -yk / pk                               # -1/0 = -inf
    Jk = np.diag(pk) - np.outer(pk, pk)
    print("saf yol: p =", pk, " dL/dp =", dLdp, " dL/dz =", Jk.T @ dLdp)
print("p - y yolu: dL/dz =", softmax(zk) - yk, " L =", -(yk * log_softmax(zk)).sum())

# ---------- 7) Sigmoid + MSE ile CE'nin gradyan karşılaştırması (y=1, z=-10) ----------
zq = -10.0
pq = sig(zq)
print(f"z=-10: CE gradyanı = {pq - 1:.6f};  MSE gradyanı = {(pq - 1) * pq * (1 - pq):.3e}")
```

Beklenen çıktı:

```
p = [0.659001 0.242433 0.098566]
J =
 [[ 0.224719 -0.159764 -0.064955]
 [-0.159764  0.183659 -0.023896]
 [-0.064955 -0.023896  0.088851]]
sayısal J ile en büyük fark: 7.943584678926641e-11
J @ 1 = [0. 0. 0.] (sıfır: kaydırmaya değişmezlik)
L = 0.41703001627783354
p - y = [-0.340999  0.242433  0.098566]
sayısal = [-0.340999  0.242433  0.098566]
J^T v (Jacobian yolu) = [-0.340999  0.242433  0.098566]
P =
 [[0.659001 0.242433 0.098566]
 [0.116115 0.857977 0.025909]]
L (ortalama) = 0.2851041117000609
G = (P - Y)/N =
 [[-0.170499  0.121216  0.049283]
 [ 0.058057 -0.071012  0.012954]]
sayısal G =
 [[-0.170499  0.121216  0.049283]
 [ 0.058057 -0.071012  0.012954]]
yumuşak hedef = [0.933333 0.033333 0.033333]  toplam = 1.0
p - y_yumuşak = [-0.274332  0.2091    0.065233]
sayısal       = [-0.274332  0.2091    0.065233]
ek terim eps*(y - 1/C) = [ 0.066667 -0.033333 -0.033333]
C=10, eps=0.1: gradyanın sıfırlandığı logit farkı = 4.5109
BCE gradyanı sigmoid(z)-y = -0.33181222783183384  sayısal = -0.331812227805095
saf yol: p = [0. 1.]  dL/dp = [-inf  -0.]  dL/dz = [nan nan]
p - y yolu: dL/dz = [-1.  1.]  L = 1000.0
z=-10: CE gradyanı = -0.999955;  MSE gradyanı = -4.539e-05
```

Çıktıyı oku:

- Jacobian ile sayısal Jacobian arasındaki fark 10⁻¹⁰ mertebesi: formül doğru. *J***1** = 0.
- *p* − *y*, sayısal gradyan ve *J*ᵀ*v* yolu üç basamaktan fazla aynı sayıları verir.
- Batch gradyanında her satır 1/2 ile ölçeklenmiş; sayısal gradyan bunu doğrular.
- Yumuşak hedef gradyanı elle hesapla aynı; `ek terim` *ε*(*y* − 1/*C*) farkı verir: −0,340999 + 0,066667 = −0,274332.
- Saf yol *z* = (−1000, 0) için `NaN` üretir. *p* − *y* yolu (−1, 1) verir; kayıp 1000: doğru sınıfın logit'i diğerinden 1000 geridedir ve `log_softmax` bunu eksi sonsuz üretmeden hesaplar.
- *z* = −10, *y* = 1: çapraz entropi gradyanı −0,99996; sigmoid + MSE gradyanı −4,5·10⁻⁵.

### Sık yapılan hatalar

**Hata 1.** Modelin sonuna `softmax` koyup `nn.CrossEntropyLoss` kullanmak → kayıp iki kez softmax görür; olasılıklar düzleşir, gradyan zayıflar, eğitim yavaşlar ama hata vermez. Düzeltme: `CrossEntropyLoss`'a ham logit ver. Softmax'ı yalnız çıkarımda ve olasılık göstermek için uygula.

**Hata 2.** *p* üzerinde `log` alıp ayrı yazmak (`np.log(softmax(z))`) → *p* = 0 olunca `-inf`, ardından `NaN`. Düzeltme: `log_softmax` kullan (log-sum-exp).

**Hata 3.** Σ *y* ≠ 1 olan hedefle *p* − *y* kullanmak (çok etiketli, hatalı yumuşatma) → gerçek gradyan *p* Σ *y* − *y*'dir; *p* − *y* yanlış çıkar. Düzeltme: hedefi normalleştir ya da çok etiketli görevde sigmoid + BCE kullan.

**Hata 4.** 1/*N* çarpanını atlamak ya da iki kez uygulamak → gradyan *N* kat büyük ya da küçük; öğrenme oranı yanlış ayarlanmış gibi görünür. Düzeltme: `reduction` modunu bil ve gradyan denetimiyle doğrula.

**Hata 5.** Etiket yumuşatmalı kaybı doğrulama kaybı olarak raporlamak → kaybın alt sınırı sıfır değil, *ỹ* dağılımının entropisidir; bu yüzden sert etiketli kayıpla kıyaslanamaz. Düzeltme: doğrulamada *ε* = 0 ile ölç ya da bunu açıkça yaz.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Softmax çıktısı *p* = (0,5, 0,3, 0,2) ise ∂*p*₁/∂*z*₂ kaçtır?

a) +0,15: *p*₁*p*₂ çarpımının kendisi

b) +0,35: *p*₁(1 − *p*₂) ifadesi

c) −0,15: −*p*₁*p*₂ ifadesi

d) −0,35: −*p*₁(1 − *p*₂) ifadesi

**Soru 2.** *N* = 4 örneklik batch'te, ortalama kayıpla, bir örneğin softmax çıktısı *p* = (0,7, 0,2, 0,1) ve doğru sınıf 3'tür. Bu örneğin logit gradyanı nedir?

a) (0,175; 0,05; −0,225): (*p* − *y*)/*N*

b) (0,7; 0,2; −0,9): *p* − *y*, *N*'e bölünmeden

c) (0,175; 0,05; 0,025): *p*/*N*, hedef çıkarılmadan

d) (−0,175; −0,05; 0,225): (*y* − *p*)/*N*, işaret ters

**Soru 3.** *C* = 5, *ε* = 0,1 etiket yumuşatma kullanılıyor. Doğru sınıfa `p_c = 0,9` verilmiş. Doğru sınıf logit'ine gradyan kaçtır?

a) −0,10: sert hedefle gradyan 0,9 − 1

b) 0,00: model hedefe tam ulaşmış sayılır

c) +0,02: `ỹ_c − p_c` ters işaretle

d) −0,02: `p_c − ỹ_c`, `ỹ_c = 0,92`

**Soru 4.** Logit'ler *z* = (−1000, 0), doğru sınıf 0. *p* hesaplanıp −*y*/*p* ve Jacobian ile zincirlenirse ne olur? *p* − *y* kullanılırsa ne olur?

a) İkisi de (−1, 1) verir; *e*⁻¹⁰⁰⁰ küçük ama pozitiftir

b) Zincir yolu `NaN` verir; *p* − *y* yolu (−1, 1) verir

c) Zincir yolu (−1, 1) verir; *p* − *y* yolu `NaN` verir

d) İkisi de `NaN` verir; çünkü logit çok negatiftir

**Soru 5.** Tek örnekte ∂*L*/∂*z* = *p* − *y* gradyanının iki bileşeni 0,3 ve −0,1 ise üçüncü bileşen kaçtır? (*C* = 3, Σ *y* = 1)

a) 0,2: ilk iki bileşenin toplamı

b) 0,0: gradyan yalnız iki sınıfta olur

c) −0,2: bileşenlerin toplamı sıfırdır

d) 0,8: 1 − 0,3 + 0,1 ifadesi

### Kendin yap

1. **Kaynağa bakmadan yaz.** `log_softmax`, `ce_loss` ve `ce_grad` fonksiyonlarını sıfırdan yaz. Girdi: *N* = 6, *C* = 4 rastgele logit ve rastgele etiket. Beklenen: analitik gradyan ile merkezi fark gradyanı arasında göreli hata 10⁻⁸'in altında; her satırın gradyan toplamı 10⁻¹⁵ mertebesinde sıfır.
2. **Bozup ölç.** Logit'leri *z*·*k* ile ölçekle (*k* = 1, 10, 100, 1000) ve saf yolu (önce softmax, sonra −*y*/*p* ile zincir) ve *p* − *y* yolunu karşılaştır. Hangi *k*'de saf yol `NaN` verir? *p* − *y* yolunda gradyan normu ne olur? Sonuçları tabloya yaz.
3. **Medium yazısı.** Başlık: "Neden softmax + çapraz entropinin gradyanı sadece p − y?" Şekil fikirleri: (1) renk kodlu 3×3 softmax Jacobian'ı ve satır toplamlarının sıfır olması; (2) çapraz entropi ve sigmoid + MSE gradyanının logit'e göre eğrileri (Şekil 3'ün kendi hesabınla yeniden çizimi); (3) etiket yumuşatmada sert ve yumuşak hedefin gradyan eğrisinin sıfır noktası.

## Konu 4: MLP'yi sıfırdan eğitmek

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 2).** *N* = 8, *D*ᵢₙ = 3, *D*ₒᵤₜ = 5 olan bir doğrusal katmanda yukarıdan gelen gradyan *G* şekli (8, 5) ise ∂*L*/∂*W*, ∂*L*/∂*b* ve ∂*L*/∂*X* formülleri ve şekilleri nedir?

**Soru 2 (Konu 3).** *N* örneklik batch'te ortalama çapraz entropi kaybının logit gradyanı nedir?

**Soru 3 (Ders 3.1).** ReLU'nun türevi nedir? Hangi durumda gradyan geri akmaz?

### Neden gerekli

Şimdiye kadar parçaları ayrı ayrı gördün: doğrusal katman (Ders 3.1), ReLU (Ders 3.1), çapraz entropi (Ders 3.1 ve Konu 3), matris biçimli geri yayılım (Konu 2). Bu derste hepsini tek bir çalışan eğitim koduna bağlarsın.

Bunun üç faydası var.

- **Kütüphane kutusunu açarsın.** PyTorch'ta `loss.backward()` yazdığında olan şey, aşağıdaki on satırlık geri geçiştir. Eğitim bozulduğunda neye bakacağını bilirsin.
- **Her şeyi sayısal olarak doğrularsın.** Gradyan denetimi, kütüphanesiz çalışırken hatayı yakalamanın tek güvenilir yoludur. Bu alışkanlık PyTorch'ta özel `autograd.Function` yazarken de gerekecek (Ders 3.6).
- **Eğitim döngüsünü görürsün.** İleri, kayıp, geri, güncelle. Sonraki derslerin her konusu bu döngünün bir yerini değiştirir: eniyileyici dördüncü adımı, ilklendirme başlangıcı, normalizasyon ileri geçişi, düzenlileştirme kaybı.

### Sezgi

#### Ağ

Bu derste kullanacağımız ağ iki girdi, 16 + 16 birimlik iki gizli katman ve iki çıktıdan oluşur. Çıktılar iki sınıfın logit'leridir; kayıp softmax + çapraz entropidir. Şekil 1 bu yapıyı ve her katmanın parametre şeklini gösterir.

![2-16-16-2 MLP mimarisi ve her katmanın parametre şekilleri](gorsel/k4-sek-01.png)

*Şekil 1. İki gizli katmanlı MLP: 2 → 16 → 16 → 2. Her çizgi bir ağırlıktır. Parametre sayısı: 2·16 + 16 = 48, 16·16 + 16 = 272, 16·2 + 2 = 34; toplam 354.*

#### Eğitim döngüsünün dört adımı

![Eğitim döngüsü: ileri geçiş, kayıp, geri geçiş, güncelleme](gorsel/k4-sek-02.png)

*Şekil 2. Eğitim döngüsü. Her tur dört adımdan oluşur. Doğrulama kümesinde yalnız ilk iki adım yapılır; ağırlıklar güncellenmez.*

![Türetme kartı: Eğitim döngüsünün dört adımı](gorsel/k4-tur-01.png)

*Türetme kartı: Eğitim döngüsünün dört adımı (adımlar numaralı).*

Adım 4'teki eksi işareti Ders 3.1'den gelir: gradyan, kaybın en dik arttığı yönü gösterir; azaltmak için ters yöne gidersin. Adım büyüklüğünün neden *η* ile sınırlı olması gerektiğini Ders 3.3'te türeteceğiz.

#### Eğitim ve doğrulama

Veriyi ikiye ayır: eğitim kümesi (gradyan buradan hesaplanır) ve doğrulama kümesi (yalnız ölçüm için). Ağ doğrulama örneklerini hiç görmez. Doğrulama kaybı, ağın *görmediği* veride ne yaptığını ölçer. Eğitim kaybı ağın ezberleme düzeyini de içerir; doğrulama kaybı içermez. İkisinin farkı genelleme açığıdır (Ders 3.5).

### Matematik: adım adım

Notasyon: *N* batch boyutu. *X* ∈ ℝᴺˣ² girdi. *y* ∈ {0, 1}ᴺ sınıf etiketleri; *Y* ∈ ℝᴺˣ² one-hot hâli. Parametreler: *W*₁ ∈ ℝ¹⁶ˣ², *b*₁ ∈ ℝ¹⁶, *W*₂ ∈ ℝ¹⁶ˣ¹⁶, *b*₂ ∈ ℝ¹⁶, *W*₃ ∈ ℝ²ˣ¹⁶, *b*₃ ∈ ℝ². ⊙ eleman eleman çarpımdır.

#### İleri geçiş

![Formül: Z_1 = XW_1^\top + b_1,\quad A_1 = \mathrm{ReLU}(Z_1),\quad Z_2 = A_1W_2^\top + b_2,\quad A_2 = \mathrm{ReLU}(Z_2),\quad Z_3 = A_2W_3^\top + b_3,](gorsel/k4-form-01.png)

![Formül: L = \frac{1}{N}\sum_{n=1}^{N} -\ln \mathrm{softmax}(Z_{3,n,:})_{y_n}.](gorsel/k4-form-02.png)

![Tablo](gorsel/k4-tab-01.png)

#### Geri geçiş

Geri geçiş, ileri geçişin satırlarını tersten gezer. Her satır, Konu 2 ve 3'te türettiğin bir kuralı uygular. Yeni türetme yoktur; bu bir *birleştirmedir*.

![Tablo](gorsel/k4-tab-02.png)

∂*L*/∂*X* hesaplanmaz; *X* veridir ve parametre değildir. Örüntüye bak: *G*ₗ = ∂*L*/∂*Z*ₗ ve *A*₀ = *X* olsun. Her katman *l* için sırayla (1) ∂*L*/∂*W*ₗ = *G*ₗᵀ*A*ₗ₋₁, (2) `∂L/∂b_l = Σ_n G_(l,n,:)`, (3) ∂*L*/∂*A*ₗ₋₁ = *G*ₗ*W*ₗ ve (4) bir önceki katmanın aktivasyon türeviyle çarp: *G*ₗ₋₁ = ∂*L*/∂*A*ₗ₋₁⊙*φ*′(*Z*ₗ₋₁). İster 3 ister 100 katman olsun, kod aynı döngüdür.

Geri geçişin `cache` ihtiyacı: (b) için *A*₂, (f) için *A*₁, (j) için *X*, (e) ve (i) için *Z*₂ ve *Z*₁ gerekir. Ara değerler ileri geçişte hesaplanır, geri geçişe kadar bellekte tutulur. Büyük batch'li derin ağlarda bellek tüketiminin çoğu zaman en büyük kalemi budur.

#### Güncelleme

![Formül: \theta \leftarrow \theta - \eta\,\frac{\partial L}{\partial \theta},\qquad \theta \in \{W_1, b_1, W_2, b_2, W_3, b_3\}.](gorsel/k4-form-03.png)

Bütün gradyanlar **önce** hesaplanır, **sonra** güncellenir. Sıra önemlidir: (d) adımı *W*₃'ün eski değerini kullanır. *W*₃'ü önce güncellersen ∂*L*/∂*A*₂ yanlış çıkar.

#### Doğruluk

Doğruluk (accuracy): `(1/N) Σ_n 𝟙[arg max_j Z_(3,nj) = y_n]`. Kayıp ağın *güvenini* ölçer, doğruluk yalnız *sıralamayı*. Doğruluk 0,96'da sabit kalırken kayıp değişebilir; aşağıda bunu göreceksin.

#### Gradyan denetimi (gradient check)

Geri geçişi elle yazdığında hata yapmak çok kolaydır. Denetim, analitik gradyanı sayısal gradyanla karşılaştırır (Ders 3.1: merkezi fark). Her parametre elemanı *θ*ᵢ için:

![Formül: g_i^{\text{say}} = \frac{L(\theta_i + h) - L(\theta_i - h)}{2h}.](gorsel/k4-form-04.png)

Burada *h* küçük bir adımdır (10⁻⁶); *L*(*θ*ᵢ ± *h*), yalnız *θ*ᵢ değiştirilip bütün ileri geçişin yeniden çalıştırılmasıyla bulunur. Analitik gradyan *a* ile sayısal gradyan *s* (ikisi de parametre tensörünün tamamı) *göreli hata* ile karşılaştırılır:

![Formül: \mathrm{hata} = \frac{\lVert a - s\rVert}{\lVert a\rVert + \lVert s\rVert + \epsilon}, \qquad \epsilon = 10^{-12}.](gorsel/k4-form-05.png)

Neden göreli? Mutlak fark gradyanın ölçeğine bağlıdır: gradyan 10⁻⁶ ise 10⁻⁵'lik fark kocaman bir hatadır; gradyan 10³ ise önemsizdir. Paydadaki *ε*, iki gradyan da sıfırsa 0/0'ı önler. Yorum için yaygın kural (float64 ve türevlenebilir nokta için):

- < 10⁻⁷: çok iyi. Formül büyük olasılıkla doğru.
- 10⁻⁷ ile 10⁻⁴ arası: kabul edilir; ReLU gibi kırılma noktası olan ağlarda ya da küçük gradyanlarda olağan.
- 10⁻⁴ ile 10⁻² arası: şüpheli; tekrar bak.
- > 10⁻²: büyük olasılıkla hata var.

Bu eşikler kesin teorem değil, pratik bir kuraldır; ağın derinliğine, *h* seçimine ve veri ölçeğine göre biraz oynar. Bu derste eşiği 10⁻⁶ aldık: doğru bir geri geçiş burada 10⁻⁸ civarında kalır; hatalı bir geri geçiş çoğunlukla çok daha büyük bir hata verir (Kendin yap, görev 2'de ölçeceksin).

Pratik kurallar:

- Her zaman float64 kullan; *h* = 10⁻⁶ ile float32 gürültüde boğulur (Konu 2).
- Küçük bir batch (8 örnek) ve küçük ağ yeter. Denetim parametre başına iki ileri geçiş ister; yani 354 parametre için 708 ileri geçiş. Eğitim sırasında asla çalıştırma.
- Her parametre tensörünü ayrı denetle; böylece hata hangi katmanda görünür.
- Rastgele dropout ya da veri artırma gibi rastgele işlemleri kapat; yoksa iki çağrı farklı kayıp verir.
- Kodu her değiştirdiğinde denetimi yeniden çalıştır.

![Her parametre için gradyan denetimi göreli hatası](gorsel/k4-sek-03.png)

*Şekil 3. Gradyan denetiminin sonucu (kodla hesaplandı, 8 örnek, ilk durum). Altı parametrenin tümü 10⁻⁷ çizgisinin altında. Turuncu çizgi, hata kuşkusunun başladığı seviye.*

> **Sonuç.** MLP eğitimi = (1) ileri, (2) kayıp, (3) geri, (4) güncelle. Geri geçiş her katmanda dört satırdır: *dW*ₗ = *G*ₗᵀ*A*ₗ₋₁, `db_l = Σ_n G_(l,n,:)`, *dA*ₗ₋₁ = *G*ₗ*W*ₗ, *G*ₗ₋₁ = *dA*ₗ₋₁⊙*φ*′(*Z*ₗ₋₁). Başlangıç noktası, *M* katmanlı ağda `G_M = (P − Y)/N` (bu derste *M* = 3). Doğruluğu gradyan denetimiyle doğrula: göreli hata < 10⁻⁶.

#### Kayıp eğrisini okumak

Eğitimin sağlığını kayıp eğrisinden okursun. Şekil 4 bu derste eğittiğimiz ağın gerçek eğrilerini gösterir.

![Eğitim ve doğrulama kaybı, epoch'a göre](gorsel/k4-sek-04.png)

*Şekil 4. Eğitim kaybı (mavi) ve doğrulama kaybı (turuncu), her 50 epoch'ta ölçüldü. Eğitim kaybı sürekli düşer. Doğrulama kaybı epoch 200'e kadar düşer, sonra yavaşça yükselir.*

Eğriden ne çıkar?

- **Başlangıç.** Kayıp ≈ ln 2 = 0,693 ile başlar. İki sınıf ve ilk tahminler yaklaşık eşit olduğu için bu beklenen değerdir. Başka bir değerle başlıyorsa ilklendirmede ya da kayıpta hata vardır (Ders 3.4 ve 3.6).
- **İlk 100 epoch.** İki eğri birlikte düşer. Ağ henüz sinyali öğreniyor; ezberleme yok.
- **Epoch 200 sonrası.** Eğitim kaybı düşmeye devam eder, doğrulama kaybı yükselir. Bu aşırı öğrenmenin (overfitting) başlangıcıdır. Ağ eğitim örneklerinin ayrıntılarına uyar. Doğrulama doğruluğu ise (0,965) neredeyse sabittir: ağ yanlış örneklerde fazla emin olmaya başlamıştır; sıralama bozulmamıştır. Bu yüzden yalnız doğruluğa bakmak yetmez.
- **Pratik karar.** Doğrulama kaybı en düşük olduğu epoch'ta durmak (erken durdurma, Ders 3.5) ya da düzenlileştirme eklemek gerekir.

![Tablo](gorsel/k4-tab-03.png)

Ders 3.6'da bu tablo tamamlanır.

![Eğitilen MLP'nin karar sınırı ve veri noktaları](gorsel/k4-sek-05.png)

*Şekil 5. Eğitilen ağın karar sınırı. Arka plan renkleri ağın her noktada tahmin ettiği sınıftır; noktalar veridir (dolu: eğitim, halka: doğrulama). Ağ iki ayı doğrusal olmayan bir sınırla ayırır; birkaç gürültülü nokta yanlış tarafta kalır.*

### Elle örnek

Küçük bir ağda tam bir eğitim adımı yapalım: 2 girdi, 2 gizli birim (ReLU), 2 logit. Tek örnek (*N* = 1), *x* = (1, 2), doğru sınıf 0 (*y* = (1, 0)). Parametreler:

![Formül: W_1 = \begin{pmatrix} 0{,}5 & -1 \\ 1 & 0{,}5\end{pmatrix},\ b_1 = \begin{pmatrix} 0{,}5 \\ 0\end{pmatrix},\quad W_2 = \begin{pmatrix} 1 & 0{,}5 \\ -1 & 1\end{pmatrix},\ b_2 = \begin{pmatrix}0\\0\end{pmatrix},\quad \eta = 0{,}5.](gorsel/k4-form-06.png)

#### İleri geçiş

- *Z*₁ = *W*₁*x* + *b*₁: ilk eleman 0,5·1 + (−1)·2 + 0,5 = −1; ikinci eleman 1·1 + 0,5·2 + 0 = 2. *Z*₁ = (−1, 2).
- *A*₁ = ReLU(*Z*₁) = (0, 2). Birinci birim negatif girdi aldı, kapalı.
- *Z*₂ = *W*₂*A*₁ + *b*₂: ilk eleman 1·0 + 0,5·2 = 1; ikinci eleman (−1)·0 + 1·2 = 2. *Z*₂ = (1, 2).
- Softmax: *e*¹ = 2,718282, *e*² = 7,389056, toplam 10,107338. *p* = (0,268941, 0,731059).
- Kayıp: *L* = −ln *p*₀ = −ln 0,268941 = 1,313262.

#### Geri geçiş

![Türetme kartı: Geri geçiş](gorsel/k4-tur-02.png)

*Türetme kartı: Geri geçiş (adımlar numaralı).*

#### Güncelleme (*η* = 0,5)

- *W*₂ ← [(1, 0,5 + 0,731059); (−1, 1 − 0,731059)] = [(1, 1,231059); (−1, 0,268941)]; *b*₂ ← (0,365530, −0,365530).
- *W*₁ ← [(0,5, −1); (1 − 0,182765, 0,5 − 0,365530)] = [(0,5, −1); (0,817235, 0,134470)]; *b*₁ ← (0,5, −0,182765).

#### Kayıp düştü mü?

Yeni ileri geçiş: *Z*₁ = (−1, 0,817235 + 2·0,134470 − 0,182765) = (−1, 0,903410); *A*₁ = (0, 0,903410). *Z*₂ = (0,365530 + 1,231059·0,903410, −0,365530 + 0,268941·0,903410) = (1,477683, −0,122564). Yeni olasılık *p*₀ = 0,832053. Yeni kayıp −ln 0,832053 = 0,183859. Kayıp 1,313'ten 0,184'e düştü. (*η* = 0,5 bu küçük örnek için büyük bir adımdır; gerçek eğitimde adımlar çok daha küçüktür.) Aşağıdaki ikinci kod bu sayıları üretir.

### Kod: sıfırdan

Kod, tek dosyada yedi parçadan oluşur.

- `iki_ay`: yapay veri. Sınıf 0 üst yarım daire, sınıf 1 kaydırılmış alt yarım daire; üstüne Gauss gürültüsü (*σ* = 0,2) eklenir. Veri tamamen kodla üretilir.
- `log_softmax`, `kayip`, `dogruluk`: kararlı kayıp (Ders 3.1) ve ölçüt.
- `baslat`: He ölçeğinde ilklendirme √(2/*d*ᵢₙ) (nedeni Ders 3.4'te türetilecek; şimdilik "ReLU ağlarında aktivasyon ölçeğini korur" bilgisi yeter). Çıkış katmanı 0,01 ile küçültülür: başlangıç kaybı ln 2'ye yakın olsun.
- `ileri`, `geri`: yukarıdaki tablolar satır satır. Her satırın yanında şekli yazılıdır.
- `gradyan_denetimi`: merkezi fark ve göreli hata.
- `egit`: dört adımlı döngü; her 50 epoch'ta doğrulama ölçümü.
- `hazirla` ve `main`: veriyi üret ve böl (300 eğitim, 200 doğrulama), parametreleri kur, denetle, eğit. Sabit tohum kullanıldığı için çıktı her çalıştırmada aynıdır.

Eğitim tam batch ile yapılır (300 örneğin hepsi her adımda). Mini-batch ve SGD Ders 3.3'te gelir.

```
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
```

Beklenen çıktı:

```
şekiller: (300, 2) (300,) (200, 2) (200,)
parametre sayısı: 354
başlangıç kaybı 0.6895  (log 2 = 0.6931)
göreli gradyan hatası: {'W1': '3.3e-08', 'b1': '3.3e-08', 'W2': '2.0e-08', 'b2': '3.6e-08', 'W3': '7.6e-11', 'b3': '2.1e-10'}
epoch    0  eğitim kaybı 0.6895  doğrulama kaybı 0.6896  eğitim doğr. 0.857  doğrulama doğr. 0.875
epoch   50  eğitim kaybı 0.1834  doğrulama kaybı 0.2159  eğitim doğr. 0.937  doğrulama doğr. 0.915
epoch  100  eğitim kaybı 0.1192  doğrulama kaybı 0.1440  eğitim doğr. 0.963  doğrulama doğr. 0.960
epoch  150  eğitim kaybı 0.0768  doğrulama kaybı 0.1104  eğitim doğr. 0.977  doğrulama doğr. 0.970
epoch  200  eğitim kaybı 0.0614  doğrulama kaybı 0.1058  eğitim doğr. 0.980  doğrulama doğr. 0.965
epoch  250  eğitim kaybı 0.0549  doğrulama kaybı 0.1077  eğitim doğr. 0.983  doğrulama doğr. 0.965
epoch  300  eğitim kaybı 0.0528  doğrulama kaybı 0.1102  eğitim doğr. 0.983  doğrulama doğr. 0.965
epoch  350  eğitim kaybı 0.0523  doğrulama kaybı 0.1133  eğitim doğr. 0.983  doğrulama doğr. 0.965
epoch  400  eğitim kaybı 0.0512  doğrulama kaybı 0.1168  eğitim doğr. 0.980  doğrulama doğr. 0.965
epoch  450  eğitim kaybı 0.0513  doğrulama kaybı 0.1193  eğitim doğr. 0.983  doğrulama doğr. 0.965
epoch  500  eğitim kaybı 0.0501  doğrulama kaybı 0.1214  eğitim doğr. 0.983  doğrulama doğr. 0.965
epoch  550  eğitim kaybı 0.0501  doğrulama kaybı 0.1241  eğitim doğr. 0.983  doğrulama doğr. 0.965
epoch  600  eğitim kaybı 0.0499  doğrulama kaybı 0.1257  eğitim doğr. 0.983  doğrulama doğr. 0.965
```

Çıktıyı oku:

- Parametre sayısı 354: Şekil 1 başlığındaki hesapla aynı.
- Başlangıç kaybı 0,6895 ≈ ln 2: çıkış küçük ilklendi.
- Gradyan denetimi: altı tensörün hatası 4·10⁻⁸ ve altında. `assert` geçti.
- Kayıp 0,69'dan 0,05'e iner. Doğrulama kaybı epoch 200'de (0,1058) en düşük; sonra 0,1257'ye çıkar. Doğrulama doğruluğu 0,965'te kalır. Şekil 4'ün sayıları bunlardır.
- Epoch 0'da bile eğitim doğruluğu 0,857: kayıp ln 2 olsa da logit'lerin işareti rastgele ağda bu tohumda tesadüfen ay yönüne denk gelmiş. Kayıp güveni, doğruluk sıralamayı ölçer. Başka tohumda bu sayı değişir.

#### Elle örneğin kodu

Yukarıdaki kodu `mlp.py` olarak kaydet. Aşağıdaki betik, elle örneği aynı fonksiyonlarla (`log_softmax`, `kayip`) çözer.

```
import numpy as np
from mlp import log_softmax, kayip          # yukarıdaki kodu mlp.py olarak kaydet

# 2-2-2 küçük ağ, tek örnek (N=1), doğru sınıf 0
X = np.array([[1.0, 2.0]])
y = np.array([0])
P = {"W1": np.array([[0.5, -1.0], [1.0, 0.5]]), "b1": np.array([0.5, 0.0]),
     "W2": np.array([[1.0, 0.5], [-1.0, 1.0]]),  "b2": np.array([0.0, 0.0])}

def ileri2(P, X):
    Z1 = X @ P["W1"].T + P["b1"]
    A1 = np.maximum(Z1, 0)
    Z2 = A1 @ P["W2"].T + P["b2"]
    return Z2, (X, Z1, A1)

Z2, (X_, Z1, A1) = ileri2(P, X)
print("Z1 =", Z1, " A1 =", A1, " Z2 =", Z2)
p = np.exp(log_softmax(Z2))
print("p =", p, " L =", kayip(Z2, y))

G2 = p.copy(); G2[0, y[0]] -= 1                 # p - y  (N=1)
dW2 = G2.T @ A1; db2 = G2.sum(0)
dA1 = G2 @ P["W2"]
dZ1 = np.where(Z1 > 0, dA1, 0.0)           # ReLU maskesi
dW1 = dZ1.T @ X; db1 = dZ1.sum(0)
print("G2 =", G2, "\ndW2 =", dW2.tolist(), " db2 =", db2)
print("dA1 =", dA1, " dZ1 =", dZ1, "\ndW1 =", dW1.tolist(), " db1 =", db1)

lr = 0.5
for ad, g in (("W1", dW1), ("b1", db1), ("W2", dW2), ("b2", db2)):
    P[ad] = P[ad] - lr * g                      # güncelle
print("yeni W1 =", P["W1"].tolist(), " b1 =", P["b1"])
print("yeni W2 =", P["W2"].tolist(), " b2 =", P["b2"])
Z2n, (_, Z1n, A1n) = ileri2(P, X)
print("yeni Z1 =", Z1n, " yeni Z2 =", Z2n, " yeni p =", np.exp(log_softmax(Z2n)))
print("yeni kayıp =", kayip(Z2n, y))
```

Beklenen çıktı:

```
Z1 = [[-1.  2.]]  A1 = [[0. 2.]]  Z2 = [[1. 2.]]
p = [[0.26894142 0.73105858]]  L = 1.3132616875182228
G2 = [[-0.73105858  0.73105858]] 
dW2 = [[0.0, -1.4621171572600098], [0.0, 1.4621171572600098]]  db2 = [-0.73105858  0.73105858]
dA1 = [[-1.46211716  0.36552929]]  dZ1 = [[0.         0.36552929]] 
dW1 = [[0.0, 0.0], [0.36552928931500245, 0.7310585786300049]]  db1 = [0.         0.36552929]
yeni W1 = [[0.5, -1.0], [0.8172353553424988, 0.13447071068499755]]  b1 = [ 0.5        -0.18276464]
yeni W2 = [[1.0, 1.2310585786300048], [-1.0, 0.2689414213699951]]  b2 = [ 0.36552929 -0.36552929]
yeni Z1 = [[-1.          0.90341213]]  yeni Z2 = [[ 1.47768254 -0.12256435]]  yeni p = [[0.83205289 0.16794711]]
yeni kayıp = 0.18385927200612134
```

Her sayı elle hesapla aynıdır: *L* = 1,3133, *dW*₂, *dW*₁, yeni kayıp 0,1839.

### Sık yapılan hatalar

**Hata 1.** Parametreyi geri geçiş sırasında güncellemek (ör. *W*₃'ü hesaplayıp hemen güncelleyip sonra *dA*₂ = *G*₃*W*₃ hesaplamak) → *dA*₂ yeni *W*₃ ile hesaplanır; önceki katmanlara yanlış gradyan gider. Bu dersteki `gradyan_denetimi` bunu yakalar: `geri` parametreyi değiştirdiği için analitik ve sayısal gradyan farklı noktalarda hesaplanır; ilk durumda göreli hata 0,6 ile 1 arasında çıkar (*η* = 0,5 ile denendi). Denetimi atlarsan tek belirti eğitimin kötü gitmesidir. Düzeltme: önce bütün gradyanlar, sonra güncelleme.

**Hata 2.** Doğrulama kümesiyle güncelleme yapmak ya da doğrulamaya göre hiperparametreyi çok kez ayarlamak → doğrulama kaybı artık görülmemiş veriyi ölçmez; genelleme tahmini iyimser olur. Düzeltme: doğrulamada yalnız ileri geçiş ve kayıp; son raporu ayrı bir test kümesiyle ver (Ders 3.5).

**Hata 3.** Gradyan denetimini bir kez yapıp unutmak → sonra yeni bir katman ya da kayıp eklenir ve geri geçiş sessizce bozulur. Düzeltme: denetim bir test fonksiyonu olsun; her değişiklikte çalışsın.

**Hata 4.** Tüm ağırlıkları sıfır başlatmak → bir katmandaki bütün birimler aynı gradyanı alır; simetri hiç kırılmaz (Ders 3.4). Düzeltme: rastgele ilklendirme; sapma sıfır olabilir.

**Hata 5.** Yalnız doğruluğa bakmak → kayıp yükselirken doğruluk aynı kalabilir (Şekil 4). Düzeltme: ikisini birlikte izle; erken durdurmayı kayba göre yap.

**Hata 6.** Başlangıç kaybını kontrol etmemek → ln *C*'den çok farklıysa (ör. 2 sınıfta 3,5) ilklendirme ölçeği ya da kayıp hatalı. Düzeltme: eğitime başlamadan önce ilk kaybı yazdır ve ln *C* ile karşılaştır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 784 → 128 → 64 → 10 boyutlu bir MLP'nin (her katmanda sapma var) toplam parametre sayısı kaçtır?

a) 109 184: yalnız ağırlık matrisleri sayılmış

b) 109 386: ağırlıklar ve sapmalar birlikte

c) 218 772: ağırlık sayısı iki kez sayılmış

d) 100 480: yalnız ilk katmanın parametreleri

**Soru 2.** *N* = 32 örnekli batch'te 20 → 50 → 10 boyutlu ağda (ReLU arada) son katmanın ağırlık gradyanı ∂*L*/∂*W*₂ hangi şekildedir? (*G*₂ şekli (32, 10), *A*₁ şekli (32, 50))

a) (50, 10): girdi boyutu önce gelir

b) (32, 50): batch ve gizli boyut kalır

c) (10, 50): *G*₂ᵀ*A*₁ sonucu

d) (32, 10): batch ve çıkış boyutu kalır

**Soru 3.** Gradyan denetiminde bir parametre tensörü için analitik gradyanın normu 0,50 ve sayısal gradyanın normu 0,55, farkın normu 0,05 çıktı. ‖*a* − *s*‖/(‖*a*‖ + ‖*s*‖) göreli hatası yaklaşık kaçtır ve ne anlama gelir?

a) 0,048: 10⁻² üstü, büyük olasılıkla geri geçişte hata var

b) 0,091: 10⁻¹'e yakın ama sayısal hata olarak kabul edilir

c) 0,100: ölçek farkıdır, denetim geçmiş sayılır

d) 0,050: 10⁻⁷ altı, denetim geçmiştir

**Soru 4.** Eğitim döngüsünde ağırlıklar yanlışlıkla doğrulama kümesinin gradyanıyla da güncellenirse en önemli sonuç ne olur?

a) Doğrulama kaybı hiç hesaplanamaz, çünkü ileri geçiş bozulur

b) Eğitim sürer ve sonuçlar bir tur için aynı kalır

c) Doğrulama kaybı her zaman eğitim kaybından yüksek çıkar

d) Doğrulama artık ayrı veri olmaz; genelleme tahmini iyimser çıkar

**Soru 5.** 10 sınıflı bir sınıflandırma ağı doğru ilklendirilmiş. Eğitimin ilk adımında (öğrenmeden önce) ortalama çapraz entropi kaybı yaklaşık ne olmalıdır?

a) 2,30: ln 10, tahminler yaklaşık eşit olasılıklı

b) 0,10: 1/*C*, sınıf başına olasılık

c) 1,00: doğru sınıfa tam olasılık verilmiş gibi

d) 10,0: sınıf sayısına eşit

### Kendin yap

1. **Kaynağa bakmadan yaz.** Katman sayısından bağımsız bir `MLP` sınıfı yaz: `boyutlar = [2, 16, 16, 16, 2]` gibi bir listeyi alsın; `ileri` ve `geri` bir döngüyle çalışsın (yukarıdaki dört satırlık örüntü). İki ay verisini yeniden üret, 4 katmanlı ağda gradyan denetimini çalıştır. Beklenen: bütün tensörlerde göreli hata 10⁻⁶'nın altı; doğrulama doğruluğu ≥ 0,93.
2. **Bozup ölç.** Üç ayrı deney yap ve her birinde gradyan denetiminin hatasını ve eğitim kaybını yaz: (a) `G3 /= N` satırını sil; (b) güncellemeyi geri geçiş içine al (*W*₃ hemen güncellensin); (c) bütün ağırlıkları sıfırla. Hangisini gradyan denetimi yakalar, hangisini yalnız eğitim eğrisi gösterir?
3. **Medium yazısı.** Başlık: "60 satır NumPy ile MLP: geri yayılımı elle yazıp gradyan denetimiyle doğrulamak". Şekil fikirleri: (1) epoch 0, 50, 200 ve 600'de karar sınırının yan yana dört küçük çizimi; (2) her satırında şekli yazılı ileri-geri geçiş tablosu; (3) doğrulama kaybının epoch 200'de dönüş yaptığı eğri ve "erken durdurma noktası" işareti.

## Cevaplar

### Konu 1: Otomatik türev motorunu sıfırdan yazmak

#### Önce hatırla

**Soru 1.** Toplanır. *z* = *a*·*b*, *a* = *b* = *x* için *dz*/*dx* = *b*·1 + *a*·1 = 2*x* (Ders 3.1, bölüm 5).

**Soru 2.** tanh ′(*z*) = 1 − *t*². Evet, yalnız çıkış değeri *t* yeter (Ders 3.1). Motorda bu hesabı kolaylaştırır.

**Soru 3.** Kayıp tek bir sayıdır (*m* = 1) ve parametre sayısı çoktur (*n* büyük). Geri mod tek geçişte bütün gradyanı verir; ileri mod *n* geçiş ister (Ders 3.1, bölüm 7).

#### Kendini sına

**Soru 1: b)** Doğru: ∂*L*/∂*a* = 2*a*(*b* + 1)² = 2·2·4 = 16. *d* = *ab* + *a* = −4, *d̄* = 2*d* = −8. *a*'ya katkılar: doğrudan −8, *c* üzerinden *b*·*c̄* = (−3)(−8) = 24. 24 ve −8 yalnız bir yoldur. 32 uydurmadır.

**Soru 2: d)** Doğru: düğümün gradyanı, onu kullanan düğümlerin katkılarının toplamıdır; hepsi işlenmeden dağıtırsan katkı eksik kalır (Şekil 3: *x* ve *y* yanlış). Liste her iki yönde gezilebilir. İşaret terslenmez. Bellek farkı yoktur.

**Soru 3: a)** Doğru: ∂*y*/∂*w* = 3. Her `backward` +3 ekler (`+=`). İkinci çağrıdan sonra 6. Burada *y*'nin kendi gradyanı 1'e sabitlendiği için ara düğüm birikimi yoktur; ara düğümler olsaydı (örnek: 72) sayı daha da büyürdü.

**Soru 4: c)** Doğru: yerel türev 1 − *t*² = 1 − 0 = 1; *t̄* = 1. Çıkış değeri 0 olması türevin 0 olduğunu göstermez. 0,5 sigmoid'in *z* = 0 değeridir (türevi 0,25). Tek olması türevi negatif yapmaz; tanh türevi her zaman pozitiftir.

**Soru 5: b)** Doğru: bölme *a*·*b*⁻¹ olarak kurulur; ∂/∂*b* = *a*·(−*b*⁻²) = −6/4 = −1,5. 0,5, *p*'nin gradyanıdır (1/*b*). −3, *b*'nin karesini unutur. −0,75 anlamsız bir çarpandır.

### Konu 2: Matris biçiminde geri yayılım

#### Önce hatırla

**Soru 1.** *Y* şekli (*N*, *D*ₒᵤₜ). Parametre sayısı *D*ₒᵤₜ*D*ᵢₙ + *D*ₒᵤₜ: ağırlık matrisi ve sapma vektörü. Batch boyutu *N* parametre sayısını değiştirmez.

**Soru 2.** İki yoldan gelen türevler toplanır. Her yolun katkısı, o yol boyunca yerel türevlerin çarpımıdır. Çok değişkenli zincir kuralı budur: ∂*L*/∂*x* = Σᵢ(∂*L*/∂*y*ᵢ)(∂*y*ᵢ/∂*x*).

**Soru 3.** Bir düğüm birden çok düğümün girdisi olabilir. Her tüketici düğüm, kendi yolundan bir katkı getirir. Toplam gradyan bu katkıların toplamıdır. `=` kullanırsan son katkı öncekileri siler. Bu dersin "broadcast edilen sapma toplanır" kuralı aynı fikrin matris biçimidir.

#### Kendini sına

**Soru 1: c)** Doğru: (10, 100). Gradyan, değişkenle aynı şekildedir; *W* şekli (*D*ₒᵤₜ, *D*ᵢₙ) olduğu için *G*ᵀ*X* çarpımı (10, 32)·(32, 100) = (10, 100) verir. (100, 10) *W*ᵀ'nin şeklidir. Batch boyutu *N* çarpımda iç boyut olarak toplanıp yok olur; sonuçta kalmaz.

**Soru 2: d)** Doğru: 960. Satır sayısı *Y*'nin eleman sayısı 8·3 = 24; sütun sayısı *X*'in eleman sayısı 8·5 = 40; 24·40 = 960. Bunların yalnız *ND*ᵢₙ*D*ₒᵤₜ = 120 tanesi sıfırdan farklıdır (köşegen bloklar). 15 yalnız *W*'nin eleman sayısıdır.

**Soru 3: b)** Doğru: (0, 4, 5). ReLU türevi *Z* > 0 için 1, aksi hâlde 0'dır; geri geçiş *G*ᴬ⊙𝟙[*Z* > 0]'dır. *Z*₁ = −1 negatif olduğundan o elemanın gradyanı 0 olur. Gradyan *Z* değeriyle çarpılmaz; yalnız türev ile çarpılır.

**Soru 4: a)** Doğru: (9, 12). 1 + 3 + 5 = 9 ve 2 + 4 + 6 = 12. Her *b*ⱼ ileri geçişte *N* = 3 satıra kopyalanır; geri geçişte üç yolun gradyanı toplanır, yani batch ekseni (eksen 0) boyunca toplam alınır. Satır toplamları *D*ₒᵤₜ yerine *N* uzunluklu vektör verir; şekil de uymaz.

**Soru 5: b)** Doğru: (4, 6). `∂L/∂x = Wᵀg = [[2, 1], [0, 3]]·(1, 2) = (2 + 2, 0 + 6) = (4, 6)`. (2, 7) *Wg* sonucudur: ileri geçiş *W* ile çarpar, geri geçiş *W*ᵀ ile çarpar. Eleman eleman çarpım yalnız eleman bazlı aktivasyonlarda geçerlidir.

### Konu 3: Softmax ve çapraz entropinin gradyanı

#### Önce hatırla

**Soru 1.** (1) Çıktıların toplamı 1'dir ve hepsi pozitiftir; yani bir olasılık dağılımıdır. (2) Kaydırmaya değişmezdir: tüm logit'lere aynı *c* eklenirse çıktı değişmez, softmax(*z* + *c***1**) = softmax(*z*). Bu yüzden pratikte önce max(*z*) çıkarılır (taşma önlenir).

**Soru 2.** `L = −Σ_(i=1)^C y_i ln p_i`. *y* one-hot ise yalnız doğru sınıf *c* kalır: `L = −ln p_c`. Bu, doğru sınıfa verilen olasılığın negatif log-olabilirliğidir.

**Soru 3.** ∂*L*/∂*x* = *J*ᵀ*v* (vektör-Jacobian çarpımı). *J* büyük ve çoğunlukla sıfırdır; yalnız çarpımın sonucu gerekir. Bu derste softmax için *J*'yi kendimiz yazacağız, çünkü *C* küçük bir sayıdır ve *J* ile türetme yapmak öğreticidir. Sonunda *J*'nin hiç kurulmadığı kısa bir formül çıkacak.

#### Kendini sına

**Soru 1: c)** Doğru: −0,15. *i* = 1 ≠ *j* = 2 durumunda ∂*p*ᵢ/∂*z*ⱼ = −*p*ᵢ*p*ⱼ = −0,5·0,3 = −0,15. İşaret negatiftir: başka sınıfın logit'i artarsa bu sınıfın olasılığı azalır. *p*₁(1 − *p*₂) yanlış bir birleşmedir; köşegen formülü *p*ᵢ(1 − *p*ᵢ) yalnız *i* = *j* içindir.

**Soru 2: a)** Doğru: (0,175; 0,05; −0,225). *p* − *y* = (0,7, 0,2, 0,1 − 1) = (0,7, 0,2, −0,9); ortalama kayıpta her satır 1/*N* = 1/4 ile çarpılır. İşareti ters çevirmek gradyanı değil, gradyanın eksilisini (iniş yönünü) verir.

**Soru 3: d)** Doğru: −0,02. `ỹ_c = 1 − ε + ε/C = 0,9 + 0,02 = 0,92`. Gradyan `p_c − ỹ_c = 0,9 − 0,92 = −0,02`. Sert hedefle bu −0,10 olurdu. Gradyanın sıfır olduğu nokta `p_c = 0,92`'dir; 0,9 ona çok yakındır, ama henüz değildir.

**Soru 4: b)** Doğru: zincir yolu NaN, *p* − *y* yolu (−1, 1). float64'te *e*⁻¹⁰⁰⁰ alttan taşar ve 0 olur: *p*₀ = 0. Zincir yolunda −1/0 = −∞ ile *p*₀(1 − *p*₀) = 0 çarpılır, sonuç −∞·0 = NaN. *p* − *y* hiçbir bölme içermez: *p* = (0, 1), *y* = (1, 0), fark (−1, 1).

**Soru 5: c)** Doğru: −0,2. Σⱼ(*p*ⱼ − *y*ⱼ) = Σⱼ *p*ⱼ − Σⱼ *y*ⱼ = 1 − 1 = 0. 0,3 + (−0,1) + *x* = 0 ise *x* = −0,2. Bu, softmax'ın kaydırmaya değişmezliğinin gradyandaki izidir.

### Konu 4: MLP'yi sıfırdan eğitmek

#### Önce hatırla

**Soru 1.** ∂*L*/∂*W* = *G*ᵀ*X*, şekil (5, 3). `∂L/∂b = Σ_n G_(n,:)` (eksen 0 üzerinden toplam), şekil (5,). ∂*L*/∂*X* = *GW*, şekil (8, 3). Her gradyan kendi değişkeniyle aynı şekildedir.

**Soru 2.** *G* = (*P* − *Y*)/*N*. *P* softmax çıktısı, *Y* one-hot etiket, şekil (*N*, *C*). 1/*N* çarpanı ortalamadan gelir ve yalnız burada bir kez uygulanır.

**Soru 3.** ReLU′(*z*) = 1 (*z* > 0), aksi hâlde 0. Girdisi negatif olan birimde gradyan sıfırlanır. Bir birim hiçbir örnekte pozitif girdi almazsa hiç öğrenmez (ölü ReLU).

#### Kendini sına

**Soru 1: b)** Doğru: 109 386. Katman 1: 784·128 + 128 = 100 480. Katman 2: 128·64 + 64 = 8 256. Katman 3: 64·10 + 10 = 650. Toplam 100 480 + 8 256 + 650 = 109 386. 109 184 sapmalar (128 + 64 + 10 = 202) unutulunca çıkar.

**Soru 2: c)** Doğru: (10, 50). *W*₂ şekli (*D*ₒᵤₜ, *D*ᵢₙ) = (10, 50) ve gradyan aynı şekildedir. Çarpım *G*₂ᵀ*A*₁ = (10, 32)·(32, 50): iç boyut *N* = 32 toplanıp yok olur.

**Soru 3: a)** Doğru: 0,048. Payda 0,50 + 0,55 = 1,05; 0,05/1,05 = 0,0476. Bu 10⁻²'den büyüktür; formül büyük olasılıkla yanlış. 0,100 yalnız *a*'ya, 0,091 yalnız *s*'ye bölünce çıkar. 0,05 mutlak farktır; 10⁻⁷'nin çok üstündedir.

**Soru 4: d)** Doğru: doğrulama artık ayrı veri olmaz. Ağ bu örneklerden öğrendiyse doğrulama kaybı, görülmemiş veriyi değil, görülmüş veriyi ölçer; genelleme olduğundan iyi görünür. İleri geçiş bozulmaz ve kayıp rahatça hesaplanır; ama değeri yanıltıcıdır.

**Soru 5: a)** Doğru: 2,30. Çıktı logit'leri yaklaşık eşitse `p_c ≈ 1/10` ve *L* = −ln(1/10) = ln 10 = 2,303. 1/*C* = 0,1 olasılıktır, kayıp değil. 1,00 ve 10 hiçbir ilk durumu doğru betimlemez. Çok farklı bir ilk kayıp ilklendirme ya da kayıp hatasının işaretidir.

## Ders özeti

- Her işlem yerel türevini kendi kapanışında yazar ve girdi gradyanına `+=` ile ekler. `backward()` grafı topolojik sıraya dizer ve tersten gezer; her eğitim adımından önce `zero_grad()` çağrılır.
- Geri geçişte bir katmanın işi *J*ᵀ*v* hesaplamaktır; tam Jacobian kurulmaz. *Y* = *XW*ᵀ + *b* için ∂*L*/∂*W* = *G*ᵀ*X*, ∂*L*/∂*b* = *G*'nin sütun toplamı, ∂*L*/∂*X* = *GW*.
- Softmax + çapraz entropinin logit gradyanı *p* − *y*'dir; batch ortalamasında (*P* − *Y*)/*N*. Formülde bölme yoktur; *p*ᵢ = 0 olsa da gradyan sonludur.
- MLP eğitimi dört adımdır: ileri, kayıp, geri, güncelle. Geri geçişi gradyan denetimiyle doğrula: göreli hata 10⁻⁶'nın altında olmalı.
- Kaybı ve doğruluğu birlikte izle; eğitim kaybı düşerken doğrulama kaybı yükselirse aşırı öğrenme başlamıştır.

## Gezinme

- Önceki ders: [Derin Öğrenme 3.1 — Yapı taşları](https://medium.com/p/4f69d8aab8e8)
- Sonraki ders: [Derin Öğrenme 3.3 — Optimizasyon](https://medium.com/p/03bce7d416da)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [micrograd (Karpathy)](https://github.com/karpathy/micrograd) — Konu 1: depodaki `engine.py`: bu dersteki motorun özgün hâli. Okuması kısa.

Kaynak 2: [Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html) — Konu 1: ilk video (micrograd'ı sıfırdan yazma): `Value` sınıfı, `backward`, tek nöron. Konu 2: "Building makemore Part 4: Becoming a Backprop Ninja" videosu; matris biçimli geri yayılımı elle yazar. Ders sayfasından ya da [video listesinden](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) bul. Konu 3: "Building makemore Part 4: Becoming a Backprop Ninja" videosu; logit gradyanının softmax çıkarılmış hâlini elle türetir. [Video listesi](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ). Konu 4: "Building makemore Part 4: Becoming a Backprop Ninja" videosu: elle geri yayılım ve gradyan karşılaştırması. "Building makemore Part 2: MLP" videosu: eğitim ve doğrulama ayrımı, kayıp eğrisi. [Video listesi](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ).

Kaynak 3: [CMU 10-414/714 Deep Learning Systems](https://dlsyscourse.org/) — Konu 1: otomatik türev dersleri: hesap grafı ve geri mod algoritması. Konu 2: otomatik türev dersleri; geri modun tensörler üzerinde nasıl kurulduğu.

Kaynak 4: [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/) — Konu 1: Bölüm 6.5: hesap grafı üzerinde geri yayılım algoritması. Konu 2: Bölüm 6, geri yayılım alt bölümü; Jacobian ve vektör-Jacobian çarpımı genel hâliyle. Konu 3: Bölüm 4'te sayısal hesap (softmax taşma ve alt taşma), Bölüm 6'da softmax çıkış birimleri. Konu 4: Bölüm 6: ileri beslemeli ağlar ve geri yayılım.

Kaynak 5: [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/) — Konu 2: gradyanların hesabı ve geri yayılım bölümü ("Gradients and initialization"). Matris biçimli geri yayılım orada tekrar edilir. Konu 3: kayıp fonksiyonları bölümü (çok sınıflı sınıflandırma, çapraz entropi). Konu 4: sığ ve derin ağlar bölümleri ile gradyanların hesabı.

Kaynak 6: [Dive into Deep Learning](https://d2l.ai/) — Konu 2: 4.3 "Backpropagation" (hesap grafı ve geri yayılım). Ağırlık şekli (*D*ᵢₙ, *D*ₒᵤₜ) olduğu için formüller bu dersteki formüllerin devriğidir. Konu 3: 3.1 "Softmax Regression"; kayıp ve türev alt başlığı aynı *p* − *y* sonucunu verir. Konu 4: 4. bölüm "Multilayer Perceptrons": 4.2 "Implementation" ve 4.3 "Backpropagation".

Kaynak 7: [nn-zero-to-hero (kod)](https://github.com/karpathy/nn-zero-to-hero) — Konu 4: videoların defterleri.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
