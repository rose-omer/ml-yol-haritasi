# Derin Öğrenme 3.03 · 1/2 — Kayıp fonksiyonları ve olabilirlik: MSE, çapraz entropi, softmax ve KL

Derin Öğrenme Türkçe · Aşama 3 · Ders 03 · Parça 1/2 · Okuma süresi: yaklaşık 11 dk

**Ön koşul: **Derin Öğrenme 3.01 ve 3.02: doğrusal katmanın çıkış şekli, sigmoid ve ReLU. Bağımsız olayların olasılığının çarpım olduğunu bilmen yeter.

## Bu parçada

- Kaybı olasılık modelinden çıkarırsın: en büyük olabilirlik ilkesi ve negatif log-olabilirlik.
- MSE'yi Gauss gürültüsünden, ikili çapraz entropiyi Bernoulli dağılımından, çok sınıflı çapraz entropiyi kategorik dağılımdan türetirsin.
- Softmax'ın özelliklerini ispatlarsın; entropi, çapraz entropi ve KL ilişkisini ve log-sum-exp ile sayısal kararlılığı öğrenirsin.

## Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** 10 sınıflı bir sınıflandırıcının son doğrusal katmanına `(32, 128)` şekilli bir batch girerse çıktının şekli nedir?

**Soru 2.** *σ*′(*z*) formülü nedir ve en büyük değeri kaçtır?

**Soru 3.** Bir ReLU nöron neden "ölür"?

## Neden gerekli

Bir sinir ağı (neural network) sayılar üretir. Sayının "iyi" ya da "kötü" olduğunu söyleyen bir ölçü gerekir. Bu ölçüye **kayıp** (loss) denir. Eğitim, kaybı küçülten ağırlıkları (weight) bulma işidir.

Neden doğruluk (accuracy) kayıp olarak kullanılmaz? Doğruluk sayma işlemidir: ağırlığı biraz değiştirirsen tahmin ya aynı kalır ya da bir anda değişir. Türev ya 0'dır ya tanımsızdır. Gradyan (gradient) yoksa öğrenme yok. Kaybın türevlenebilir ve pürüzsüz olması gerekir.

Ama "pürüzsüz herhangi bir ölçü" yeterli değil. Doğru kayıp seçimi, problemin olasılık modelinden çıkar. Bu derste bir kural öğreneceksin: *modelin veriye verdiği olasılığı büyüt* (en büyük olabilirlik). Bu kuraldan üç tanıdık kayıp doğar: MSE, ikili çapraz entropi, çok sınıflı çapraz entropi. Aynı zamanda bu kayıpları bilgisayarda nasıl *doğru hesaplayacağını* da göreceksin: yanlış hesaplanan bir softmax, float32'de NaN üretir.

## Sezgi

### Model bir sayı değil, bir dağılım söyler

Regresyonda ağ *f*(*x*) çıkarır. Gerçek *y* bu değerin tam üstünde değildir; gürültü vardır. Gürültüyü Gauss (normal) çan eğrisiyle modelleriz. Çan eğrisinin tepesi *f*(*x*)'tedir. Gözlenen *y* tepeye ne kadar yakınsa, modelin o veriye verdiği olasılık yoğunluğu o kadar yüksektir.

![Doğru etrafında Gauss gürültüsü: her x için y'nin dağılımı bir çan eğrisidir](gorsel/sek-01.png)

*Şekil 1. Doğru *f*(*x*) = 2*x* + 1 etrafında Gauss gürültüsü. Yeşil çanlar iki örnek *x* için *p*(*y* | *x*)'i gösterir. Noktalar örnek veridir.*

### Sınıflandırmada: doğru sınıfa verilen olasılık

Sınıflandırmada ağ olasılık söyler. Kayıp, *doğru sınıfa verilen olasılığın* −ln'idir. Olasılık 1'e yakınsa kayıp 0'a yakındır. Olasılık 0'a yakınsa kayıp sonsuza gider. Şekil 2, −ln *p*'nin bu davranışını gösterir.

![İkili çapraz entropi: doğru sınıfa verilen olasılık azalınca kayıp sınırsız artar](gorsel/sek-02.png)

*Şekil 2. İkili çapraz entropi. Mavi: gerçek etiket 1 iken kayıp. Turuncu: gerçek etiket 0 iken kayıp. Değerler formülden hesaplandı.*

### Softmax: skorları olasılığa çevirmek

Ağın son katmanı ham skorlar üretir (logitler). Softmax bunları önce *e*ᶻ ile pozitif yapar, sonra toplamla bölerek toplamı 1 olan olasılıklara çevirir (Şekil 3).

![Softmax adımları: logitler, üstel değerler, toplama bölme sonucu olasılıklar](gorsel/sek-03.png)

*Şekil 3. Logitler *z* = (2,0; 1,0; 0,1) için softmax. Çubuk yükseklikleri hesaplanan değerlerdir.*

## Matematik: adım adım

### 1. Kayıp nedir

Eğitim kümesi {(*x*ₙ, *y*ₙ)}ₙ₌₁ᴺ. Model *f*(*x*; *θ*); *θ* bütün ağırlıkları ve sapmaları (bias) taşır. **Örnek kaybı** ℓ(*f*(*x*ₙ; *θ*), *y*ₙ) tek örneğin ne kadar yanlış olduğunu söyleyen bir sayıdır. **Kayıp** bunların ortalamasıdır:

![Formül: L(\theta)=\frac1N\sum_{n=1}^{N}\ell\bigl(f(x_n;\theta),y_n\bigr)](gorsel/form-01.png)

Öğrenme `min_θ L(θ)` problemidir. Kayıp (eğitimde optimize edilen, türevlenebilir ölçü) ile *metrik* (doğruluk, F1 gibi, sonucu raporlamak için kullanılan ölçü) aynı şey değildir. Kayıp optimize edilir; metrik raporlanır.

### 2. Olabilirlik fikri

Modelin her *x* için *y* üzerinde bir olasılık dağılımı *p*(*y* | *x*; *θ*) verdiğini varsay. Örnekler bağımsız olsun. Veri kümesinin olabilirliği (likelihood), her örneğin olasılığının çarpımıdır (Ders 1, Soru 3'ün genellemesi):

![Formül: \mathcal{L}(\theta)=\prod_{n=1}^{N}p(y_n\mid x_n;\theta)](gorsel/form-02.png)

**En büyük olabilirlik** (maximum likelihood) ilkesi: ℒ'yi en büyük yapan *θ*'yı seç. Üç düzeltme yaparız:

![Türetme kartı: 2. Olabilirlik fikri](gorsel/tur-01.png)

*Türetme kartı: Olabilirlik fikri (adımlar numaralı, sonuç kutusu en altta).*

### 3. MSE: Gauss varsayımından

Model: *y*ₙ = *f*(*x*ₙ; *θ*) + *ε*ₙ; gürültü *ε*ₙ ∼ 𝒩(0, *σ*²), bağımsız, *σ*² sabit. Bu bölümde *σ* gürültünün standart sapmasıdır; sigmoid fonksiyonu değildir. Normal dağılımın yoğunluğu:

![Formül: p(y_n\mid x_n;\theta)=\frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\Bigl(-\frac{(y_n-f_n)^2}{2\sigma^2}\Bigr),\qquad f_n:=f(x_n;\theta)](gorsel/form-03.png)

![Türetme kartı: 3. MSE: Gauss varsayımından](gorsel/tur-02.png)

*Türetme kartı: MSE: Gauss varsayımından (adımlar numaralı).*

***σ*²'nin kendisi.** *σ*² de bilinmiyorsa *S* = Σₙ *r*ₙ² (*r*ₙ = *y*ₙ − *f*ₙ) olsun. NLL'yi *v* = *σ*²'ye göre türevle: *d*/*dv*[*N*/2 ln *v* + *S*/2*v*] = *N*/2*v* − *S*/2*v*². Sıfıra eşitle: *Nv* = *S* ⇒ *v* = *S*/*N*.

> **Sonuç.**
>
> ![Formül: L_{\text{MSE}}=\frac1N\sum_{n=1}^{N}(y_n-f_n)^2,\qquad \hat\sigma^2_{ML}=L_{\text{MSE}}(\hat\theta)](gorsel/form-04.png)
>
> MSE, "sabit varyanslı Gauss gürültüsü" varsayımının olabilirlik kaybıdır. En küçük MSE, tahmin edilen gürültü varyansıdır. Kare, büyük hataları çok cezalandırır; aykırı değerlere (outlier) duyarlıdır.

### 4. İkili çapraz entropi: Bernoulli'den

İkili sınıflandırma: *y* ∈ {0, 1}. Model *p* = *P*(*y* = 1 | *x*) verir. Ağ *p*'yi doğrudan değil, bir **logit** *z* ∈ ℝ olarak üretir ve *p* = *σ*(*z*) alınır. (Logit: istatistikte logit(*p*) = ln *p*/(1 − *p*); bu, sigmoid'in tersidir: *p* = 1/(1 + *e*⁻ᶻ) ⇒ 1/*p* − 1 = *e*⁻ᶻ ⇒ *z* = ln *p*/(1 − *p*). Derin öğrenmede "logit" kısaca son sigmoid/softmax'tan önceki ham skora denir.)

Bernoulli dağılımı: *P*(*y* | *x*) = *p*ʸ(1 − *p*)¹⁻ʸ. Denetle: *y* = 1 için *p*; *y* = 0 için 1 − *p*.

![Türetme kartı: 4. İkili çapraz entropi: Bernoulli'den](gorsel/tur-03.png)

*Türetme kartı: İkili çapraz entropi: Bernoulli'den (adımlar numaralı).*

**Logit cinsinden kararlı biçim.** softplus(*a*) = ln(1 + *e*ᵃ) tanımla.

![Türetme kartı: 4. İkili çapraz entropi: Bernoulli'den](gorsel/tur-04.png)

*Türetme kartı: İkili çapraz entropi: Bernoulli'den (adımlar numaralı, sonuç kutusu en altta).*

### 5. Softmax ve özellikleri

*C* sınıf. Ağ `z = (z_1, …, z_C)` logitlerini üretir. **Softmax**:

![Formül: p_k=\operatorname{softmax}(z)_k=\frac{e^{z_k}}{\sum_{j=1}^{C}e^{z_j}}](gorsel/form-05.png)

![Türetme kartı: 5. Softmax ve özellikleri](gorsel/tur-05.png)

*Türetme kartı: Softmax ve özellikleri (adımlar numaralı).*

Özellik 3 şunu söyler: *C* logitten yalnız *C* − 1 tanesi bağımsızdır; hepsine eklenen bir sabit modeli değiştirmez.

### 6. Çok sınıflı çapraz entropi: kategorik dağılımdan

Etiket tek-sıcak (one-hot) vektör *y*: doğru sınıf *c* için `y_c = 1`, diğerleri 0. Kategorik dağılım: `P(y | x) = ∏_(k=1)^C p_k^(y_k)`. Tek-sıcak olduğundan çarpımdaki tek sıfırdan farklı kuvvet `p_c^1`'dir; yani `P(y | x) = p_c`.

![Türetme kartı: 6. Çok sınıflı çapraz entropi: kategorik dağılımdan](gorsel/tur-06.png)

*Türetme kartı: Çok sınıflı çapraz entropi: kategorik dağılımdan (adımlar numaralı, sonuç kutusu en altta).*

İlk adım için bir not: bütün logitler eşitse (*z* = 0) *p*ₖ = 1/*C*, kayıp ln *C* olur. 10 sınıflı bir problemde rastgele başlayan ağın çıkış logitleri küçükse (*z* ≈ 0) kaybı ln 10 ≈ 2,303 civarında olmalıdır. Bu, Ders 15 ve 26'da bir sağlama testi olacak.

### 7. Entropi, çapraz entropi, KL ve aralarındaki ilişki

*P* ve *Q*, *C* sınıf üzerinde iki olasılık dağılımı olsun (*P* gerçek, *Q* model). Tanımlar (doğal logaritma; birim nat):

![Formül: H(P)=-\sum_kP_k\ln P_k,\qquad H(P,Q)=-\sum_kP_k\ln Q_k,\qquad \mathrm{KL}(P\Vert Q)=\sum_kP_k\ln\frac{P_k}{Q_k}](gorsel/form-06.png)

(*P*ₖ = 0 terimleri için 0 ln 0 = 0 kabul edilir.) İlişki: KL = Σₖ *P*ₖ ln *P*ₖ − Σₖ *P*ₖ ln *Q*ₖ = −*H*(*P*) + *H*(*P*, *Q*):

![Formül: H(P,Q)=H(P)+\mathrm{KL}(P\Vert Q)](gorsel/form-07.png)

**KL negatif olamaz (Gibbs eşitsizliği).** ln *u* ≤ *u* − 1 (eşitlik yalnız *u* = 1 için). *u* = *Q*ₖ/*P*ₖ al (*P*ₖ > 0 olan *k* için):

![Türetme kartı: 7. Entropi, çapraz entropi, KL ve aralarındaki ilişki](gorsel/tur-07.png)

*Türetme kartı: Entropi, çapraz entropi, KL ve aralarındaki ilişki (adımlar numaralı).*

**Bağ.** Veri dağılımı *P* modelden bağımsızdır; *H*(*P*) *θ*'ya bağlı değildir. `H(P, Q_θ) = H(P) + KL(P‖Q_θ)` olduğundan çapraz entropiyi küçültmek, KL'yi küçültmekle aynıdır. Etiketler tek-sıcak ise *H*(*P*) = 0 (tek sınıf olasılığı 1; 1 ln 1 = 0), dolayısıyla `H(P, Q) = −ln Q_c`, yani bölüm 6'daki NLL'dir. Batch ortalamasında *P*, eğitim verisinin deneysel (empirical) dağılımıdır. Böylece dört hedef aynı *θ*'yı verir:

> **Sonuç.** En büyük olabilirlik ⇔ NLL'yi küçültmek ⇔ çapraz entropiyi küçültmek ⇔ `KL(P_(veri)‖Q_θ)`'yı küçültmek.

KL simetrik değildir: KL(*P*‖*Q*) ≠ KL(*Q*‖*P*) (sayı örneği: 0,0851 ve 0,0920).

![İki dağılımın çubuk grafiği ve entropi, çapraz entropi, KL değerleri](gorsel/sek-04.png)

*Şekil 4. *P* = (0,7; 0,2; 0,1) ve *Q* = (0,5; 0,3; 0,2). Çapraz entropi = entropi + KL.*

### 8. Sayısal kararlılık: log-sum-exp

Bilgisayarda float32'nin en büyük sayısı yaklaşık 3,4×10³⁸'dir. *e*ᶻ bu sınırı *z* ≈ 88,7'de aşar ve `inf` olur; float64 için sınır *z* ≈ 709,8. float32'de orta büyüklükte bir logit (örneğin 100) bile naif softmax'ı bozar: inf/inf = nan.

**Log-sum-exp hilesi.** *m* = maxⱼ *z*ⱼ olsun.

![Türetme kartı: 8. Sayısal kararlılık: log-sum-exp](gorsel/tur-08.png)

*Türetme kartı: Sayısal kararlılık: log-sum-exp (adımlar numaralı).*

**Neden ln(softmax(*z*)) ayrı hesaplanmaz?** İki sebep.

- *Alt taşma.* Softmax'ın küçük çıkışı gerçekte temsil edilemeyecek kadar küçük olabilir. Logitler (0, 120) ise sınıf 0 için gerçek olasılık *e*⁻¹²⁰ ≈ 7,7×10⁻⁵³'tür. float32'nin en küçük pozitif sayısı yaklaşık 1,4×10⁻⁴⁵ olduğundan bu değer 0 olarak saklanır; ln 0 = −∞. Oysa gerçek log-olasılık −120'dir, sonlu bir sayıdır. Kodda logitler (0, 200, 100) için *e*⁻¹⁰⁰ ≈ 3,7×10⁻⁴⁴ denormal sayı olarak saklanır ve log −99,98 çıkar (gerçek −100): duyarlılık kaybı.
- *Gereksiz iş.* ln *p*ₖ = *z*ₖ − LSE(*z*) tek adımdır. Önce üstel alıp bölmek, sonra log almak iki yuvarlama hatası ve olası alt taşma ekler.

> **Sonuç.**
>
> ![Formül: \ln p_k=z_k-m-\ln\sum_je^{z_j-m},\qquad \ell=-\ln p_c](gorsel/form-08.png)
>
> Çapraz entropi daima log-softmax üzerinden, ham logitlerle hesaplanır. PyTorch'ta `F.cross_entropy` ve `nn.CrossEntropyLoss` ham logit ister; içinde log-softmax uygular.

![Naif ve kararlı log-softmax hesabının akış karşılaştırması](gorsel/sek-05.png)

*Şekil 5. Naif hesap iki yerde bozulur (taşma ve alt taşma). Kararlı hesap en büyük logiti çıkarır.*

## Parça özeti

- Kayıp, modelin veriye verdiği olasılığın negatif logaritmasıdır; kaybı küçültmek olabilirliği büyütmektir.
- MSE sabit varyanslı Gauss gürültüsünün, ikili ve çok sınıflı çapraz entropi Bernoulli ve kategorik dağılımın olabilirlik kaybıdır.
- Çapraz entropiyi küçültmek KL'yi küçültmektir; çapraz entropi daima ham logitlerle, log-softmax ve log-sum-exp üzerinden hesaplanır.

## Cevaplar

### Önce hatırla

**Soru 1.** `(32, 10)`. *W*: (10, 128), *Y* = *XW*ᵀ + *b*. Bu 10 sayı bu derste "logit" adını alacak.

**Soru 2.** *σ*′(*z*) = *σ*(*z*)(1 − *σ*(*z*)); en büyük değeri *z* = 0'da 0,25.

**Soru 3.** Bütün örnekler için *z* < 0 olursa türev 0 olur; ağırlık gradyanı 0 çıkar, ağırlık hiç güncellenmez.

## Gezinme

- Önceki ders: Derin Öğrenme 3.02 — Aktivasyon fonksiyonları (yakında)
- Sonraki parça: Derin Öğrenme 3.03 · 2/2 — Kayıp fonksiyonları ve olabilirlik: elle örnek, kod, hatalar ve sınav (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)
