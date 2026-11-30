# Derin Öğrenme 3.05 · 1/2 — Otomatik türev motorunu sıfırdan yazmak: kapanış ve topolojik sıra

Derin Öğrenme Türkçe · Aşama 3 · Ders 05 · Parça 1/2 · Okuma süresi: yaklaşık 8 dk

**Ön koşul: **Derin Öğrenme 3.04: hesap grafı, zincir kuralı, geri geçiş kuralı ve merkezi fark. Ders 3.02'nin aktivasyon türevleri de geçer.

## Bu parçada

- Her sayıyı bir `Value` düğümüne sarar, yerel türevi bir kapanışta (closure) saklarsın.
- Gradyanların neden `+=` ile biriktiğini ve geri geçişin neden topolojik sıranın tersiyle yapıldığını sayılarla görürsün.
- `zero_grad`, sayısal gradyan denetimi ve tek nöron eğitiminin adımlarını kurarsın.

## Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Bir düğüm hesap grafında iki farklı düğümde kullanılıyorsa, ona gelen gradyanlarla ne yapılır? Örnek ver.

**Soru 2.** tanh ′(*z*) nedir? tanh(*z*) = *t* bilindiğinde *z*'yi bilmeden hesaplanır mı?

**Soru 3.** Neden derin öğrenmede ileri mod yerine geri mod kullanılır?

## Neden gerekli

Ders 4'te kuramı gördün: hesap grafı, yerel türev, geri geçiş kuralı. Kuramı okumak ile çalışan bir sistem kurmak aynı şey değildir. Bu derste yaklaşık 100 satırlık bir motor yazacaksın. PyTorch'un `autograd` motoru aynı fikri tensörler üzerinde çalıştırır; bu motorda yalnız tek sayılar (skalerler) var. Fikir aynıdır.

Motoru yazmak üç şeyi görünür yapar:

- Gradyan hesabının sihir olmadığını: her işlemin kendi yerel türevi vardır ve onlar zincirlenir.
- Sık hataların kökünü: gradyan birikimi (`+=`), sıfırlama (`zero_grad`), işlem sırası.
- PyTorch'ta hata ayıklarken neye baktığını.

Not: Bu motorun tasarımı Karpathy'nin micrograd projesine dayanır (kaynak bölümünde bağlantı var). Kod bu derste baştan yazıldı ve Ders 4'ün gösterimiyle açıklandı. micrograd'ın `engine.py` dosyası ile karşılaştırınca toplama, çarpma, üs, ReLU, türetilmiş işlemler (eksi, çıkarma, bölme) ve `backward()` içindeki DFS aynı mantıktadır. Bilinçli farklar:

- `engine.py`'de tanh, exp ve log yoktur. tanh ve exp, Karpathy'nin videosunda eklenir; log bu derste eklendi.
- micrograd'da `zero_grad`, `nn.py` içindeki `Module` sınıfındadır ve yalnız parametreleri sıfırlar. Buradaki `zero_grad`, graftaki bütün düğümleri sıfırlar.
- Burada `data` her zaman `float`'a çevrilir; micrograd değeri olduğu gibi saklar.

## Sezgi

Fikir: her sayıyı bir `Value` nesnesine sar. Nesne üç şey taşır: değeri, gradyanı ve kendisini hangi düğümlerden ürettiği. İki `Value`'yu toplayınca ya da çarpınca *yeni bir* `Value` döner. Bu yeni nesne, "gradyan gelirse ben bunu girdilerime şöyle dağıtırım" bilgisini bir fonksiyon (kapanış, closure) olarak saklar.

![Value nesnesinin alanları ve bir çarpma işleminin düğüm yapısı](gorsel/sek-01.png)

*Şekil 1. `Value`'nun alanları (sol) ve bir çarpmanın oluşturduğu düğüm (sağ). Kapanış, girdi değerlerini ve çıktı gradyanını hatırlar.*

Hesap bitince ifadenin sonuç düğümünde `backward()` çağırırsın. Motor grafı çıktıdan girdiye gezer ve her düğümün kapanışını çalıştırır. Hepsi bu.

![a iki yoldan kullanılan hesap grafı; a.grad iki katkının toplamıdır](gorsel/sek-02.png)

*Şekil 2. *c* = *a*·*b*, *d* = *c* + *a*, *L* = *d*² grafı; *a* = 2, *b* = −3. *a* iki yoldan kullanılıyor: *a* → *c* → *d* ve doğrudan *a* → *d*. *a*'nın gradyanı iki katkının toplamıdır. Değerler kodun çıktısıdır.*

## Matematik: adım adım

Motorun matematiği Ders 4'ten gelir. Burada her parçayı koda dönüştüreceğimiz biçimde yazıyoruz.

### 1. Her düğüm ne tutar

*a* düğümü için: `data` (*a*'nın değeri), `grad` (∂*L*/∂*a*; başta 0), `_prev` (*a*'yı hesaplamakta kullanılan düğümler), `_backward` (bir fonksiyon). Terim uyarısı: micrograd, `_prev` için "children" (çocuklar) der. Bu, girdi düğümleridir (operand). Ders 4'te "kullanan düğüm" dediğimizin tersidir; karıştırma. Biz "girdi düğümleri" diyeceğiz.

### 2. Yerel türevler ve kapanışlar

Bir işlem *c* = op(*a*, *b*) olsun. `c._backward` çalışınca *c*'nin gradyanı (*c̄* = ∂*L*/∂*c*, yani `c.grad`) hazırdır. Ders 4, bölüm 6'nın kuralı: her girdi için *ā* += *c̄*·∂*c*/∂*a*. İşlem işlem yerel türevler:

![Tablo](gorsel/tab-01.png)

Gerekçeler: toplamada ∂(*a* + *b*)/∂*a* = 1. Çarpmada ∂(*ab*)/∂*a* = *b*. Üste: (*d*/*da*) *a*ⁿ = *na*ⁿ⁻¹ (*n* sabit sayı; *a*'ya bağlı olmayan üs). tanh: Ders 2'de türetildi, 1 − tanh²; çıkış değeri *c* zaten hesaplanmış olduğundan yeniden hesaplamaya gerek yok. ReLU: *a* > 0 ise eğim 1, *a* < 0 ise 0; *a* = 0 için 0 seçtik (Ders 2). exp: (*d*/*da*) *e*ᵃ = *e*ᵃ, yani çıkışın kendisi. log: (*d*/*da*) ln *a* = 1/*a*; *a* ≤ 0 için tanımsız.

**Türetilmiş işlemler (yeni yerel türev yazmadan).**

- Eksi: −*a* = *a*·(−1).
- Çıkarma: *a* − *b* = *a* + (−*b*).
- Bölme: *a*/*b* = *a*·*b*⁻¹. *b*⁻¹ üs işlemidir: yerel türevi −*b*⁻². Zincirle ∂(*a*/*b*)/∂*b* = *a*·(−*b*⁻²) = −*a*/*b*². Kodda: 6/2 için ∂/∂*a* = 1/*b* = 0,5, ∂/∂*b* = −6/4 = −1,5.

**Neden kapanış?** Gradyan, ileri geçişte bilinmez; *c̄* ancak geri geçişte gelir. Ama yerel türev için gerekli değerler (*a*, *b*, *c*) ileri geçişte vardır. Kapanış, bu değerleri "cebinde taşır" ve geri geçişte *c̄* ile çalışır. Her işlem kendi kapanışını bir kez yazar; motor ise işlemden habersizdir.

### 3. Gradyanlar neden `+=` ile biriktirilir

Ders 4, bölüm 6: *ā* = Σⱼ *c̄*ⱼ∂*c*ⱼ/∂*a* (toplam, *a*'yı kullanan bütün *c*ⱼ üzerinden). Her *c*ⱼ'nin kapanışı kendi terimini bağımsız olarak ekler. Toplamı doğal olarak `+=` verir. Atama (`=`) kullanılırsa son çalışan kapanış önceki katkıları siler.

Örnek: *L* = (*ab* + *a*)², *a* = 2, *b* = −3 (Şekil 2).

- *d* = *c* + *a* düğümü: *a*'ya katkı 1·*d̄* = −8.
- *c* = *ab* düğümü: *a*'ya katkı *b*·*c̄* = −3·(−8) = +24.
- Toplam: *ā* = −8 + 24 = 16. Elle denetim: *L* = *a*²(*b* + 1)² ⇒ ∂*L*/∂*a* = 2*a*(*b* + 1)² = 2·2·4 = 16. ✓
- Atama kullanılsa son çalışan katkı (+24) kalırdı. Kodda bu simüle edildi: `24.0` (yanlış).

Aynı düğüm tek işlemde iki kez de kullanılabilir: *c* = *x*·*x*. Bu durumda `_prev` bir küme olduğundan {*x*} olur; *x* bir kez görünür. Ama çarpma kapanışı iki satırı da çalıştırır: `self.grad += ...` ve `diger.grad += ...`; ikisi de aynı *x*'e eklenir. Sonuç *x̄* = *x* *c̄* + *x* *c̄* = 2*x* *c̄*, doğrudur. Atama kullanılsaydı yine yarısı kalırdı.

### 4. Topolojik sıralama ve neden gerekli

*ā* formülü, *a*'yı kullanan *bütün* düğümlerin *c̄*ⱼ değerleri hazır olunca uygulanabilir. Hazır değilse eksik katkıyla dağıtım yaparız; sonradan gelen katkı girdilere ulaşamaz.

**Topolojik sıra**: yönlü, döngüsüz bir grafın düğümlerini, her düğüm kendi girdilerinden *sonra* gelecek biçimde dizmek. Algoritma (derinlik öncelikli arama, DFS):

1. Bir düğüme girince "ziyaret edildi" diye işaretle.
2. Önce bütün girdi düğümlerini (özyinelemeyle) ziyaret et.
3. Sonra düğümün kendisini listeye ekle.

**İspat (liste girdileri önce koyar).** Bir *v* düğümü listeye, girdilerinin ziyaretleri bittikten sonra eklenir. Bir girdi daha önce ziyaret edilmişse ya listededir ya da şu an tamamlanmamış bir üst çağrıdadır; ikinci durum döngü demektir, graf döngüsüzdür. O hâlde girdiler *v*'den önce listededir.

**Ters çevirince.** Listeyi tersten gezersek bir düğüm, kullanan bütün düğümlerden sonra gelir. Bir düğümü işlediğimiz anda onu kullanan düğümlerin hepsi çoktan işlenmiştir; yani `grad`'ı tamdır. İşte bu yüzden geri geçiş topolojik sırayı *ters* kullanır.

![Topolojik sıra: bir düğüm kullanan bütün düğümlerden sonra işlenir](gorsel/sek-03.png)

*Şekil 3. *a* = *xy*, *c* = *ab*, *d* = *a* + *c* grafı. Doğru sıra: *d*, *c*, *b*, *a*, *x*, *y*. Yanlış sıra *d*, *a*, *c*, …: *a*, *c*'den önce dağıtılınca *x* ve *y* eksik gradyan alır.*

Sayılarla (*x* = 2, *y* = 3, *b* = 4): *a* = 6, *c* = 24, *d* = 30. Doğru gradyanlar: *d̄* = 1, *c̄* = 1, *ā* = 1 + *b*·1 = 5, *x̄* = *ā* *y* = 15, *ȳ* = *ā* *x* = 10. Yanlış sırada *a*, yalnız *d*'den gelen 1 ile dağıtılır: *x̄* = 1·3 = 3, *ȳ* = 1·2 = 2. *c*'nin sonradan *a*'ya eklediği 4, artık kimseye ulaşmaz. Kod çıktısı: doğru `dx=15 dy=10`, yanlış `dx=3 dy=2`.

Not 1: Düğümler üretildiği sırayla bir listeye eklenseydi, bu liste de zaten topolojik olurdu (bir düğüm girdilerinden sonra üretilir). Motor bu listeyi tutmaz; DFS sırayı graftan çıkarır. Not 2: DFS özyinelemelidir; Python'un varsayılan özyineleme sınırı (yaklaşık 1000) çok derin graflarda aşılabilir. Çok derin graf için yinelemeli (yığıt kullanan) DFS yaz.

### 5. `backward()` ve `zero_grad()`

`backward()`: topolojik listeyi çıkar; `self.grad=1` (∂*L*/∂*L* = 1); listeyi tersten gez ve her düğümün `_backward()`'ını çağır.

Gradyanlar `+=` ile biriktiğinden, ikinci bir `backward()` öncekilerin üstüne ekler. Kodda: aynı grafta `zero_grad` olmadan ikinci `backward()` sonrası *ā* = 72 çıktı (doğrusu 16). Sayı 32 değil; ara düğümlerin eski gradyanları da kalmıştı. İkinci geçişte başlangıç durumu: *d̄* = −8, *c̄* = −8, *ā* = 16, *b̄* = −16. *L̄* = 1; *d̄* += 2*d* = −8 ⇒ *d̄* = −16. *d* = *c* + *a*: *c̄* += −16 ⇒ −24; *ā* += −16 ⇒ 0. *c* = *ab*: *ā* += *b**c̄* = (−3)(−24) = 72 ⇒ *ā* = 72; *b̄* += *a**c̄* = −48 ⇒ −64. Eğitimde her adım graf yeniden kurulur ve parametrelerin gradyanı sıfırlanmazsa adım adım birikir. `zero_grad()`, graftaki bütün düğümlerin `grad`'ını 0 yapar.

> **Sonuç.** Motorun üç kuralı: (1) her işlem kendi kapanışında yerel türevi, girdi gradyanına **ekler** (`+=`). (2) `backward()` grafı topolojik sıranın tersiyle gezer. (3) Her eğitim adımından önce gradyanlar sıfırlanır.

### 6. Sayısal gradyan denetimi

Ders 4'ün merkezi farkı: (*f*(*x* + *h*) − *f*(*x* − *h*))/2*h*, *h* = 10⁻⁵, float64. Karşılaştırma ölçüsü, göreli fark:

![Formül: \text{göreli fark}=\frac{|g_{oto}-g_{say}|}{\max(|g_{oto}|,\ |g_{say}|,\ 10^{-12})}](gorsel/form-01.png)

Ders 4'e göre merkezi farkın kendisi ≈ 10⁻¹¹ hata taşır. Bu yüzden 10⁻⁶ ya da altı beklenir; 10⁻³ üstü bir hata işaretidir. Kodda tüm işlemleri bir ifadede deniyoruz (tanh, ReLU, exp, log, üs, bölme).

### 7. Tek nöron eğitimi

Model: *ŷ* = tanh(*w*₁*x*₁ + *w*₂*x*₂ + *b*). Kayıp: ortalama kare hata *L* = 1/*N* Σₙ(*ŷ*ₙ − *y*ₙ)² (Ders 3'te MSE). Güncelleme (Ders 9'da türetilecek, burada yalnız uygulanıyor): *w* ← *w* − *η*∂*L*/∂*w*, *η* = 0,5 öğrenme oranı. Her adım dört iştir: ileri geçiş ve kayıp, `zero_grad`, `backward`, parametre güncellemesi (Ders 8'de ayrıntı).

Veri: 12 nokta (*x*₁, *x*₂) ∈ [−1, 1]²; *x*₁ + *x*₂ > 0 ise hedef +0,8, değilse −0,8. Sınıra çok yakın noktalar (|*x*₁ + *x*₂| ≤ 0,3) atılır. Hedef ±0,8 seçildi; çünkü tanh çıkışı ±1'e yalnız sonsuzda varır (Ders 2, doygunluk).

## Parça özeti

- Her işlem yerel türevini kendi kapanışında yazar ve girdi gradyanına ekler (`+=`); atama iki yoldan gelen katkıyı siler.
- `backward()` grafı DFS ile topolojik sıraya dizer ve tersten gezer; yanlış sırada `dx=3 dy=2` çıkar, doğrusu `dx=15 dy=10`.
- Gradyanlar birikir: her eğitim adımından önce `zero_grad()` çağır. Motoru merkezi farkla denetle; göreli fark 10⁻⁶ ya da altı olmalı.

## Cevaplar

### Önce hatırla

**Soru 1.** Toplanır. *z* = *a*·*b*, *a* = *b* = *x* için *dz*/*dx* = *b*·1 + *a*·1 = 2*x* (Ders 4, bölüm 5).

**Soru 2.** tanh ′(*z*) = 1 − *t*². Evet, yalnız çıkış değeri *t* yeter (Ders 2). Motorda bu hesabı kolaylaştırır.

**Soru 3.** Kayıp tek bir sayıdır (*m* = 1) ve parametre sayısı çoktur (*n* büyük). Geri mod tek geçişte bütün gradyanı verir; ileri mod *n* geçiş ister (Ders 4, bölüm 7).

## Gezinme

- Önceki ders: Derin Öğrenme 3.04 — Türev, zincir kuralı ve hesap grafı (yakında)
- Sonraki parça: Derin Öğrenme 3.05 · 2/2 — Otomatik türev motorunu sıfırdan yazmak: elle örnek, kod ve sınav (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)
