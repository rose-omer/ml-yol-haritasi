# Derin Öğrenme 3.01 · 1/2 — Nöron ve doğrusal katman: tensör şekilleri, tek nöron ve katmanın matematiği

Derin Öğrenme Türkçe · Aşama 3 · Ders 01 · Parça 1/2 · Okuma süresi: yaklaşık 11 dk

**Ön koşul: **Türev kavramı, matris çarpımı, bağımsız olayların olasılığı. Önce hatırla bölümündeki üç soru bunu yoklar.

## Bu parçada

- Tensörün eksen sayısını, şeklini ve eleman sayısını ayırırsın; tek nöronu ağırlıklı toplam olarak okursun.
- Doğrusal katmanı *Y* = *XW*ᵀ + *b* biçiminde türetirsin ve her tensörün şeklini yazarsın.
- Parametre sayısını elle hesaplarsın; doğrusal katmanları üst üste koymanın neden tek katmana çöktüğünü ve XOR'un neden çözülemediğini ispatlarsın.

## Önce hatırla

Bu ilk ders. Önceki ders yok; üç ön bilgi sorusu var. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** *f*(*x*) = *x*² fonksiyonunun türevi nedir? *x* = 3 noktasında bu sayı ne anlatır?

**Soru 2.** *A* matrisi 2×3, *B* matrisi 3×4 ise *AB* tanımlı mıdır? Şekli nedir? *BA* tanımlı mıdır?

**Soru 3.** Adil bir zarı iki kez atıyoruz. İkisinde de 6 gelme olasılığı nedir? Neden?

## Neden gerekli

Bir görüntü sınıflandırıcı yazmak istiyorsun. Girdi: 3 kanallı 224×224 görüntü. Çıktı: 1000 sınıf için 1000 sayı. Bu fonksiyonun içinde ne var? Ağırlıklar nerede duruyor ve hangi şekilde?

Derin öğrenmede bütün sayılar **tensör** (tensor) denen çok eksenli dizilerde yaşar. Sinir ağı (neural network), bu tensörleri birbirine bağlayan bir hesap zinciridir. Zincirin en küçük parçası doğrusal katmandır (linear layer).

Pratikte en sık hata türü şekil hatasıdır. Şekil hatalarının bir kısmı hata mesajı verir; bir kısmı vermez ve model sessizce yanlış öğrenir. Bu ders üç şeyi sağlam yerleştirir:

- Gösterim: her simgenin şekli bellidir. 30 dersin tamamı bu gösterimi kullanır.
- Doğrusal katman: kodda ve kâğıtta aynı şeyi hesaplayan tek formül.
- Sınır: doğrusal katman tek başına neyi yapamaz? Bu soru Ders 2'ye (aktivasyon fonksiyonları) kapıyı açar.

## Sezgi

### Tensör: eksenleri olan sayı tablosu

Dört kavramı ayır. Bunlar sık karışır.

- **Eksen sayısı** (rank, `ndim`): tablonun kaç yönü var.
- **Şekil** (shape): her eksenin uzunluğu. Örnek: `(2, 3)`.
- **Eleman sayısı** (size): şeklin çarpımı. `(2, 3)` için 6.
- **Boyut** sözcüğünden kaçın: bazen eksen sayısı, bazen bir eksenin uzunluğu anlamına gelir. Bu derslerde "eksen" ve "uzunluk" diyeceğiz.

![Skaler, vektör, matris ve üç eksenli tensör; her birinin eksen sayısı ve şekli](gorsel/sek-01.png)

*Şekil 1. Skaler (0 eksen), vektör (1 eksen), matris (2 eksen), tensör (3 ve daha çok eksen). Şekil, her eksenin uzunluğunu listeler.*

Bu derslerde "tensör", çok eksenli sayı dizisi demektir. Fizikteki tensör kavramı değildir. Örnekler:

- Tek bir RGB görüntü: `(3, 224, 224)` (PyTorch düzeni: kanal, yükseklik, genişlik). OpenCV ve NumPy görüntüleri genelde `(224, 224, 3)` (yükseklik, genişlik, kanal) olur. Bu fark, şekil hatalarının sık kaynağıdır.
- 8 görüntülük bir yığın (batch): `(8, 3, 224, 224)`. Birinci eksen örnek sayısıdır.

### Tek nöron: ağırlıklı oy toplamı

Nöron (neuron), girdi sayılarının ağırlıklı toplamını alıp bir sapma ekleyen küçük bir fonksiyondur. Her girdinin bir **ağırlığı** (weight) vardır. Ağırlık büyükse o girdi sonuca çok etki eder. Ağırlık negatifse girdi sonucu düşürür. **Sapma** (bias) ise sonuca sabit bir kayma ekler.

![Tek nöron: üç girdi, üç ağırlık, bir sapma, toplama ve çıkış](gorsel/sek-02.png)

*Şekil 2. Tek nöron: üç girdi, üç ağırlık (mavi oklar), bir sapma (turuncu ok). Σ düğümü hepsini toplar.*

Öğrenme, bu ağırlıkları ve sapmayı veriden bulma işidir. Nöronun kendisi yalnızca bir iç çarpımdır (dot product).

## Matematik: adım adım

### 1. Gösterim ve ön hatırlatma

- Skaler: tek sayı. *a* ∈ ℝ ("*a*, gerçel sayılar kümesinden bir sayıdır").
- Vektör: *D* sayının sıralı listesi. *x* ∈ ℝᴰ, elemanları `x_1, …, x_D`. Matematikte sütun vektörü kabul edilir (şekil *D*×1). NumPy'da şekli `(D,)` olan tek eksenli dizidir.
- Matris: *A* ∈ ℝᵐˣⁿ, *m* satır, *n* sütun. *A*ᵢⱼ: *i*. satır, *j*. sütundaki eleman.
- Devrik (transpose): (*A*ᵀ)ᵢⱼ = *A*ⱼᵢ. Satırlar sütun olur. Şekil *m*×*n*'den *n*×*m*'ye döner.
- Matris çarpımı: *A* ∈ ℝᵐˣⁿ, *B* ∈ ℝⁿˣᵖ ise (*AB*)ᵢⱼ = Σₖ₌₁ⁿ *A*ᵢₖ*B*ₖⱼ ve *AB* ∈ ℝᵐˣᵖ.

Bu derste kullanacağımız büyüklükler:

![Tablo](gorsel/tab-01.png)

### 2. Tek nöron

Girdi `x ∈ ℝ^(D_in)`, ağırlık vektörü `w ∈ ℝ^(D_in)`, sapma *b* ∈ ℝ. Nöronun çıkışı:

![Formül: y = \sum_{i=1}^{D_{in}} w_i x_i + b = w^\top x + b](gorsel/form-01.png)

Burada *w*ᵀ şekli 1×*D*ᵢₙ olan satır vektörüdür; *x* şekli *D*ᵢₙ×1 olan sütun vektörüdür. Çarpımları 1×1, yani bir skalerdir. Sayısal örnek: *w* = (1, 0, −1), *x* = (1, 2, 3), *b* = 0,5 için *y* = 1·1 + 0·2 + (−1)·3 + 0,5 = −1,5.

Not: Matematikçiler *w*ᵀ*x* + *b* için "afin" (affine) der; "doğrusal" yalnızca *b* = 0 olunca kesindir. Derin öğrenmede *b* dahil katmana "doğrusal katman" denir. Biz de öyle diyeceğiz.

Ders 2'de nöron çıkışına bir aktivasyon (activation) fonksiyonu *φ* uygulayacağız: *y* = *φ*(*z*). Bu derste *y* = *z* alıyoruz; yani aktivasyon yok.

### 3. Geometrik anlam: *w* bir düzlemin normalidir

*z*(*x*) = *w*ᵀ*x* + *b* olsun ve *w* ≠ 0 olsun. *z*(*x*) = 0 kümesi `ℝ^(D_in)` içinde bir hiper düzlemdir (2B'de doğru). Bir *x*₀ noktasının düzleme işaretli uzaklığını bulalım.

![Türetme kartı: 3. Geometrik anlam: w bir düzlemin normalidir](gorsel/tur-01.png)

*Türetme kartı: Geometrik anlam: w bir düzlemin normalidir (adımlar numaralı, sonuç kutusu en altta).*

### 4. Doğrusal katman: *D*ₒᵤₜ nöronu yan yana koymak

*j*. nöronun ağırlık vektörü `w_j ∈ ℝ^(D_in)`, sapması *b*ⱼ olsun (*j* = 1, …, *D*ₒᵤₜ). Bütün ağırlık vektörlerini *satır* olarak üst üste dizelim:

![Formül: W\in\mathbb{R}^{D_{out}\times D_{in}},\qquad W_{ji} = (w_j)_i](gorsel/form-02.png)

Yani *W*'nin *j*. satırı *j*. nöronun ağırlığıdır. Sapmaları `b ∈ ℝ^(D_out)` vektörüne topla. Tek örnek *x* (sütun vektörü) için:

![Formül: z_j = \sum_{i=1}^{D_{in}} W_{ji}x_i + b_j \quad\Longleftrightarrow\quad z = Wx + b](gorsel/form-03.png)

Şekiller: (*D*ₒᵤₜ×*D*ᵢₙ)(*D*ᵢₙ×1) = (*D*ₒᵤₜ×1), sonra *b* ile aynı şekil. Uyuşuyor.

### 5. Batch biçimi: *Y* = *XW*ᵀ + *b*

Kodda *N* örneği aynı anda işleriz. Her örnek *X*'in bir *satırı* olsun: `X ∈ ℝ^(N×D_in)`, *X*ₙᵢ = (*x*ₙ)ᵢ. İstediğimiz çıktı `Y ∈ ℝ^(N×D_out)` ve *Y*ₙⱼ, *n*. örneğin *j*. nöronundaki değerdir.

![Türetme kartı: 5. Batch biçimi: Y = XWᵀ + b](gorsel/tur-02.png)

*Türetme kartı: Batch biçimi: Y = XWᵀ + b (adımlar numaralı, sonuç kutusu en altta).*

![Doğrusal katmanın şekilleri: X çarpı W devrik artı b eşittir Y](gorsel/sek-03.png)

*Şekil 3. Doğrusal katmanın şekil akışı (N=4, D\_in=3, D\_out=2). Kesik çerçeveler, broadcast ile oluşan sanal kopyalardır.*

İki önemli sonuç:

- **Örnekler birbirini etkilemez.** *Y*'nin *n*. satırı yalnız *X*'in *n*. satırına bağlıdır. Batch boyutu *N*, sonucu değiştirmez; yalnız hız ve bellek kullanımını etkiler. (Ders 16'da BatchNorm bu kuralı bozar; orada dikkat edeceğiz.)
- ***N* parametre sayısına girmez.** *W* ve *b*, *N*'den bağımsızdır.

Not: `X @ W.T` işlemi, *X*'in başında birden çok eksen varsa da (`(B, T, D_giris)` gibi) son eksen üzerinde çalışır. Katman yalnızca son ekseni *D*ᵢₙ'den *D*ₒᵤₜ'a çevirir.

### 6. Broadcast kuralı

Yukarıda *b*'yi *N* satıra ekleyen işlem **broadcast** adını taşır. NumPy ve PyTorch iki tensörün şeklini şöyle uyuşturur:

1. İki şekli *sağa* hizala. Kısa olanın soluna uzunluğu 1 olan eksenler ekle.
2. Her eksen çifti için: uzunluklar eşitse tamam. Biri 1 ise o tensör, o eksende kopyalanarak diğerinin uzunluğuna genişler. İkisi farklı ve hiçbiri 1 değilse hata verir: NumPy'da `ValueError`, PyTorch'ta `RuntimeError`.
3. Sonuç şeklinin her ekseni, ikisinin büyüğüdür.

Kopyalama gerçekte bellekte yapılmaz; sanaldır. Şekil 4 iki örnek gösterir.

![Broadcast örnekleri: satır vektörünün kopyalanması ve sütunla satırın dış toplamı](gorsel/sek-04.png)

*Şekil 4. A: satır vektörü her satıra eklenir. B: bir sütun ile bir satırın toplamı tam bir tablo üretir.*

Örnekler:

- `(4,3) + (3,)`: (3,) → (1, 3) → (4, 3). Sonuç `(4,3)`. Bu, sapma toplamıdır.
- `(4,1) + (1,3)`: sonuç `(4,3)`.
- `(4,3) + (4,)`: sağdan hizalayınca 3 ile 4 karşılaşır; hata.
- `(5,1) - (5,)`: `(5,)` önce `(1,5)` olur; sonuç `(5,5)`. Hata vermez ama anlamsızdır. Bu, kayıp hesaplarında klasik sessiz hatadır (bkz. "Sık yapılan hatalar").

### 7. Parametre sayısı

*W* için *D*ₒᵤₜ×*D*ᵢₙ ağırlık, *b* için *D*ₒᵤₜ sapma var:

![Formül: \text{parametre sayısı} = D_{out}D_{in} + D_{out} = D_{out}(D_{in}+1)](gorsel/form-04.png)

Birden çok katman zincirinde toplam, katmanların toplamıdır. Örnek: 784 → 128 → 10 için (784·128 + 128) + (128·10 + 10) = 100 480 + 1 290 = 101 770.

Büyük girdi, ağı hemen ağırlaştırır: 3×224×224 görüntüyü düzleştirirsen *D*ᵢₙ = 150 528 olur. Tek bir 150 528 → 1000 katman 150 528·1000 + 1000 = 150 529 000 parametre taşır. float32 için ≈ 602 MB eder (parametre başına 4 bayt). Aşama 5'te evrişimli katman bu sorunu paylaşılan ağırlıkla çözecek.

### 8. Doğrusal katmanları üst üste koymak neden hâlâ doğrusaldır

İki katman düşün. Birinci: *h* = *W*₁*x* + *b*₁ (`W_1 ∈ ℝ^(H×D_in)`). İkinci: *y* = *W*₂*h* + *b*₂ (`W_2 ∈ ℝ^(D_out×H)`). Aralarında aktivasyon yok.

![Türetme kartı: 8. Doğrusal katmanları üst üste koymak neden hâlâ doğrusaldır](gorsel/tur-03.png)

*Türetme kartı: Doğrusal katmanları üst üste koymak neden hâlâ doğrusaldır (adımlar numaralı, sonuç kutusu en altta).*

![İki doğrusal katman, W2 W1 ağırlıklı tek doğrusal katmana eşdeğerdir](gorsel/sek-05.png)

*Şekil 5. İki doğrusal katman, W′ = W₂W₁ ve b′ = W₂b₁ + b₂ ile tek katmana çöker.*

İki ek not. Birincisi: çökmüş katmanın parametresi daha azdır. 5→4→3 için iki katmanda 24 + 15 = 39 parametre var; çökmüş 5→3 katmanda 18. Fazla parametre yeni bir şey öğretmez. İkincisi: rank(*W*₂*W*₁) ≤ min(rank *W*₂, rank *W*₁). Yani dar bir gizli katman (*H* küçük), *W*′*x* değerlerini en çok *H* boyutlu bir alt uzaya sıkıştırır; *b*′ eklenince bu alt uzay yalnız kayar.

### 9. XOR: doğrusal modelin sınırı

XOR (özel veya) fonksiyonu iki ikili girdi alır; girdiler farklıysa 1, aynıysa 0 verir:

![Tablo](gorsel/tab-02.png)

Doğrusal model *z* = *w*₁*x*₁ + *w*₂*x*₂ + *b* hesaplar. Karar kuralı: *z* > 0 ise sınıf 1, değilse sınıf 0. Dört noktayı doğru sınıflayan *w*₁, *w*₂, *b* var mı? **Yok.** İspat (çelişki ile):

![Türetme kartı: 9. XOR: doğrusal modelin sınırı](gorsel/tur-04.png)

*Türetme kartı: XOR: doğrusal modelin sınırı (adımlar numaralı).*

![XOR dört noktası ve iki aday doğru; hiçbir doğru sınıfları ayıramaz](gorsel/sek-06.png)

*Şekil 6. XOR'un dört noktası ve iki aday doğru. Doğrunun bir yanı sınıf 1'dir; her doğru en iyi yönüyle bile bir noktayı yanlış sınıflar. Hiçbir doğru iki turuncu noktayı iki mavi noktadan ayıramaz.*

> **Sonuç.** Doğrusal bir model, girdi uzayını tek bir düzlemle ikiye böler. Sınıflar bu düzlemle ayrılamıyorsa model ne kadar eğitilirse eğitilsin yapamaz. Derinlik de çare değildir (bölüm 8).

### 10. Çıkış yolu: doğrusal olmayan bir adım ekle

İki katman arasına *φ*(*z*) = max(0, *z*) (ReLU, Ders 2) koyalım. Gizli katman: *h*₁ = max(0, *x*₁ + *x*₂), *h*₂ = max(0, *x*₁ + *x*₂ − 1). Çıkış: *y* = *h*₁ − 2*h*₂. Dört girdi için (*h*₁, *h*₂, *y*):

- (0, 0): *h* = (0, 0), *y* = 0.
- (0, 1): *h* = (1, 0), *y* = 1.
- (1, 0): *h* = (1, 0), *y* = 1.
- (1, 1): *h* = (2, 1), *y* = 2 − 2 = 0.

Dördü de doğru. Neden çalıştı? Gizli katman noktaları yeni bir uzaya taşıdı: (0, 1) ve (1, 0) aynı noktaya (1, 0) düştü. Yeni uzayda *h*₁ − 2*h*₂ = 0,5 doğrusu sınıfları ayırır (Şekil 7). Katmanlar arasındaki doğrusal olmayan adım, uzayı büküp doğrusal ayrımı mümkün kıldı.

![Gizli katmandan sonra XOR noktaları bir doğruyla ayrılır](gorsel/sek-07.png)

*Şekil 7. Gizli katmandan sonra noktalar (h₁, h₂) uzayında. İki turuncu nokta çakıştı; yeşil doğru sınıfları ayırır.*

## Parça özeti

- Tensör, eksenleri olan sayı tablosudur; bir katmanın hatası çoğu zaman şekil hatasıdır.
- Doğrusal katman *Y* = *XW*ᵀ + *b* hesaplar; parametre sayısı *D*ₒᵤₜ(*D*ᵢₙ + 1) olur ve batch boyutuna bağlı değildir.
- Aralarında aktivasyon olmayan doğrusal katmanlar tek katmana çöker ve XOR çözülemez; çıkış yolu araya doğrusal olmayan bir adım koymaktır.

## Cevaplar

### Önce hatırla

**Soru 1.** *f*′(*x*) = 2*x*. *x* = 3 için *f*′(3) = 6. Anlamı: *x* çok az artarsa *f* yaklaşık 6 katı kadar artar. Türev, o noktadaki teğetin eğimidir. Ders 4'te bunu limitle tanımlayacağız.

**Soru 2.** *AB* tanımlıdır, şekli 2×4. Kural: (*m*×*n*)(*n*×*p*) = (*m*×*p*); ortadaki iki sayı eşit olmalı. Eleman formülü: *C*ᵢⱼ = Σₖ *A*ᵢₖ*B*ₖⱼ. *BA* için ortadaki sayılar 4 ve 2'dir; eşit değil, tanımsız.

**Soru 3.** 1/6×1/6 = 1/36. Atışlar birbirinden bağımsız olduğu için ortak olayın olasılığı olasılıkların çarpımıdır. Ders 3'te veri kümesinin olabilirliğini (likelihood) bu çarpımla kuracağız.

## Gezinme

- Önceki parça: yok (dizinin ilk yazısı)
- Sonraki parça: Derin Öğrenme 3.01 · 2/2 — Nöron ve doğrusal katman: elle örnek, NumPy kodu, sık hatalar ve sınav (yakında)
- Aşama dizini: Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin (yakında)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)
