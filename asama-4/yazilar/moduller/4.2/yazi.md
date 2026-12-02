# Derin Öğrenme 4.2 — Filtreleme, frekans ve verimli uygulama: filtreleme, kenar ve köşe, Fourier ve verimli OpenCV

Derin Öğrenme Türkçe · Aşama 4 · Ders 4.2 · Okuma süresi: yaklaşık 287 dk

**Bu dersin sonunda:**

- Çapraz korelasyon ile konvolüsyonu ayırır, doğrusallığı ve kaydırmaya değişmezliği ispatlar, sınır modlarının sonucunu sayıyla hesaplarsın; integral görüntüyle *O*(1) ortalama alır, Gauss çekirdeğinin boyunu *σ*'dan seçer, ayrılabilir çekirdekte maliyetin *k*²'den 2*k*'ya indiğini gösterirsin.
- Gauss ve tuz-biber gürültüsüne doğru filtreyi (kutu, Gauss, medyan, çift taraflı) seçer, morfolojik işlemlerle sabit kameranın ön plan maskesini temizlersin.
- Görüntü türevini sonlu farkla yazar, Sobel ve Scharr çekirdeklerini türev × düzgünleştirme olarak kurar, Canny'yi dört adımda NumPy ile yazıp `cv2.Canny` ile karşılaştırırsın; yapı tensörünü türetir, Harris, Shi-Tomasi ve FAST'i OpenCV ile karşılaştırırsın.
- DFT'yi tanımdan yazar, konvolüsyon teoremini ispatlar ve NumPy FFT ile doğrularsın; örtüşmeyi gösterir, küçültmeden önce düzgünleştirme için *σ* seçer, Gauss ve Laplace piramidini kurar, faz korelasyonuyla kamera titreşimini ölçersin.
- NumPy dizisinin `cv::Mat`'e eşlenmesini, görünüm ile kopya farkını ve `dst=` ile tampon yeniden kullanmayı açıklar; aynı hattı Python döngüsü, NumPy, OpenCV ve UMat ile yazıp kare başına ms tablosu çıkarır, 25 FPS'lik 40 ms bütçesine sığarsın.

## Bu derste

- Konu 1: Konvolüsyon ve görüntü filtreleme
- Konu 2: Görüntü gradyanı, kenar ve köşe tespiti
- Konu 3: Fourier dönüşümü, örnekleme ve piramitler
- Konu 4: OpenCV ile verimli uygulama

## Konu 1: Konvolüsyon ve görüntü filtreleme

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0003](0003-sensor-ve-isp-hatti.html)): Pikseller bağımsız, her birinin gürültü varyansı *σ*². 3×3 kutu filtresi (dokuz pikselin ortalaması) çıkışta varyansı kaç katına indirir?

**Soru 2.** Soru 2 ([Ders 0004](0004-renk-uzaylari-ve-kare-bicimleri.html)): İki rengin farkını ölçmek için RGB'de Öklid uzaklığı yerine neden Lab'da uzaklık (Δ*E*) kullanılır?

**Soru 3.** Soru 3 ([Aşama 1, Ders 0002](../../asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html)): *A* = *uv*ᵀ dış çarpımının rütbesi kaçtır? SVD'de kaç tekil değeri sıfırdan farklıdır?

### Neden gerekli

Görüntü işlemenin çoğu bir komşuluk işlemidir: çıkış pikseli, girdi pikselinin çevresinden hesaplanır. Bulanıklaştırma, gürültü azaltma, keskinleştirme, kenar bulma ve maske temizleme bu ailedendir. Bir IP kamera hattında bu işlemler her karede çalışır:

- **Gürültü.** Gece kareleri gürültülüdür. Hareket tespiti gürültüyü hareket sanır. Doğru filtre yanlış alarmı azaltır; yanlış filtre kenarı da siler.
- **Ön işleme.** Kenar ve köşe dedektörleri (Ders 0006) önce Gauss ile düzgünleştirir. Küçültmeden önce Gauss ile örtüşme önlenir (Ders 0007). *σ* ve çekirdek boyu yanlış seçilirse bu adımlar bozulur.
- **Hız.** 25 FPS'de bir kareye 40 ms düşer. 31×31 bir çekirdeği doğrudan uygulamak piksel başına 961 çarpmadır. Ayrılabilirlik ve integral görüntü bu maliyeti 62'ye ya da 4 okumaya indirir.
- **Maske temizliği.** Sabit kamerada arka plan çıkarma her karede yüzlerce küçük leke üretir. Morfoloji bu lekeleri saniyenin binde biri kadar sürede siler.
- **Derin öğrenme bağlantısı.** Evrişimli sinir ağının katmanı, bu dersteki işlemin ağırlıkları öğrenilen hâlidir. PyTorch'un `conv2d`'si aslında çapraz korelasyon yapar. Farkı bilmeyen, elle kurulan bir filtreyi ağa aktarırken işaret ya da yön hatası yapar.

Bu derste kamera karesi yerine OpenCV örnek görüntüsü (`building.jpg`) ve örnek videosu (`vtest.avi`, sabit kamera) kullanılır. Sentetik veride (basamak kenarı, elle matrisler) gerçek değeri biliriz; her yöntemin hatasını ölçebiliriz.

### Sezgi

Görüntünün üstünde küçük bir pencere kaydırdığını düşün. Pencerenin her hücresinde bir ağırlık yazar. Pencere bir pikselin üstüne geldiğinde altındaki değerleri ağırlıklarla çarpar ve toplarsın. Toplam o pikselin yeni değeridir. Ağırlık tablosuna çekirdek (kernel) ya da filtre denir. Bütün ağırlıklar eşitse sonuç ortalamadır: görüntü bulanıklaşır. Merkez ağır, çevre hafifse sonuç yumuşak bir bulanıklıktır: Gauss. Ağırlıklar artı ve eksi ise sonuç fark alır: kenar bulunur.

Pencereyi koyarken tabloyu olduğu gibi mi koyacaksın, yoksa 180° döndürüp mü? İlkine çapraz korelasyon (cross-correlation), ikincisine konvolüsyon (convolution) denir. Simetrik çekirdekte ikisi aynıdır. Simetrik olmayan çekirdekte sonuç değişir. Şekil 1 farkı tek pikselde gösterir.

![Aynı pencerede korelasyon ve konvolüsyon: çekirdek 180 derece döndürülür](gorsel/k1-sek-01.png)

*Şekil 1. Korelasyon çekirdeği pencereye olduğu gibi koyar; konvolüsyon önce 180° döndürür. Pencerenin sol üst değeri 2, merkezi 2, sağ altı 3'tür. Korelasyonda sol üst ağırlık 1, konvolüsyonda 3 olur. Simetrik olmayan çekirdekte iki işlem farklı sonuç verir (kodun 1. bölümü: 15 ve 13).*

Doğrusal filtre her pikselde aynı ağırlıkları kullanır. Medyan ve çift taraflı filtre ise komşuluğa bakıp karar verir: aykırı değeri atar ya da kenarın öbür tarafını dışarıda bırakır. Morfoloji ikili (0/1) maskede aynı pencere fikrini "pencerede kaç tane 1 var" sorusuna çevirir.

### Matematik: adım adım

**Gösterim.** *f*(*i*, *j*) girdi görüntüsüdür; *i* satır, *j* sütun, ikisi de 0'dan sayılır. *g* çıkış görüntüsüdür. *h*(*k*, *l*) çekirdektir; *k*, *l* ∈ {−*r*, …, *r*} merkeze göre kaymadır. Çekirdek boyu *k*ₛ = 2*r* + 1 yerine metinde kısaca "*k*×*k* çekirdek" deriz; bağlamdan karışmaz. Görüntü *H*×*W* boyutludur. SZ, Szeliski'nin kitabıdır (kaynak bölümü). Kod çıktısında ondalık ayırıcı noktadır; metinde virgüldür.

#### 1. Sabit filtre ve öğrenilebilir evrişim katmanı

Bu dersteki çekirdekler elle tasarlanır: kutu, Gauss, Sobel. Ağırlıklar bir formülden gelir ve sabittir. Evrişimli sinir ağında (convolutional neural network) aynı işlem bir katmandır: ağırlıklar veriden geri yayılımla öğrenilir, çok kanallıdır ve bir sapma eklenir. İşlemin matematiği aynıdır; fark ağırlığın kaynağıdır. Katmanın dolgu, adım ve genişletme gibi ayrıntıları [Aşama 5, Ders 0001](../../asama-5/lessons/0001-evrisim-dolgu-adim-genisletme.html)'dedir. Bu dersin terimi: sabit filtre işlemine "konvolüsyon", öğrenilen katmana "evrişim katmanı" diyoruz.

Bir ayrıntı önemlidir. Derin öğrenme kütüphanelerinin "convolution" adlı katmanı çekirdeği çevirmez; matematiksel olarak çapraz korelasyondur (kodun 14. bölümü: `torch.nn.functional.conv2d` ile `cv2.filter2D` arasındaki göreli fark 2,8×10⁻⁷; gerçek konvolüsyonla fark 1,11). Öğrenilen ağırlıkta bu fark önemsizdir: ağ çevrilmiş çekirdeği öğrenir. Elle tasarlanan çekirdeği ağa aktarırken ise önemlidir.

#### 2. Çapraz korelasyon ve konvolüsyon: tanım ve çekirdeğin çevrilmesi

SZ §3.2, doğrusal filtreyi girdi piksellerinin ağırlıklı toplamı olarak tanımlar. İki biçim vardır:

![Formül: g(i, j) = \sum_{k=-r}^{r}\sum_{l=-r}^{r} f(i + k, j + l)\, h(k, l), \qquad g = f \otimes h \qquad \text{(SZ 3.12-3.13, korelasyon)}](gorsel/k1-form-01.png)

![Formül: g(i, j) = \sum_{k=-r}^{r}\sum_{l=-r}^{r} f(i - k, j - l)\, h(k, l) = \sum_{k, l} f(k, l)\, h(i - k, j - l), \qquad g = f * h \qquad \text{(SZ 3.14-3.15, konvolüsyon)}](gorsel/k1-form-02.png)

![Türetme kartı: 2. Çapraz korelasyon ve konvolüsyon: tanım ve çekirdeğin çevrilmesi](gorsel/k1-tur-01.png)

*Türetme kartı: Çapraz korelasyon ve konvolüsyon: tanım ve çekirdeğin çevrilmesi (adımlar numaralı, sonuç kutusu en altta).*

#### 3. Doğrusallık ve kaydırmaya değişmezlik

SZ (3.16)-(3.17), korelasyon ve konvolüsyonun doğrusal ve kaydırmaya değişmez (linear shift-invariant, LSI) işleç olduğunu söyler. İki özelliği tanımdan ispatlayalım. ℋ işleci *f* ↦ *f*\**h* olsun.

![Türetme kartı: 3. Doğrusallık ve kaydırmaya değişmezlik](gorsel/k1-tur-02.png)

*Türetme kartı: Doğrusallık ve kaydırmaya değişmezlik (adımlar numaralı).*

#### 4. Sınır işleme: sıfır, yansıtma, tekrar

Çekirdek sınıra yaklaşınca pencere görüntünün dışına taşar. *f*(−1, 0) gibi değerler tanımsızdır. Bir dolgu (padding) kuralı seçilir (SZ §3.2, "Padding", Şekil 3.13). *n* uzunluklu bir satırda *x* < 0 ya da *x* ≥ *n* indisinin hangi değeri alacağı:

- **Sıfır (zero, `BORDER_CONSTANT`):** *f*(*x*) = 0. Sınırda karartır.
- **Yansıtma (`BORDER_REFLECT_101`, OpenCV varsayılanı):** kenar pikseli tekrarlanmadan aynala: *f*(−*x*) = *f*(*x*). Dizi `c b | a b c d e | d c`. NumPy'da `np.pad(..., mode="reflect")`.
- **Yansıtma, kenar dahil (`BORDER_REFLECT`):** *f*(−*x*) = *f*(*x* − 1). Dizi `b a | a b c d e | e d`. NumPy'da `mode="symmetric"`. İki "yansıtma"nın adları karışır; Hata 3.
- **Tekrar (replicate, clamp, `BORDER_REPLICATE`):** *f*(*x*) = *f*(0) (*x* < 0); kenar pikseli sonsuza uzar. NumPy'da `mode="edge"`.
- **Sarma (wrap):** *f*(*x*) = *f*(*x* mod *n*). Görüntü torus gibi kapanır. Fourier tabanlı filtrelemenin örtük kuralıdır (Ders 0007).

![Bir satırın beş dolgu kuralıyla iki piksel genişletilmesi](gorsel/k1-sek-02.png)

*Şekil 2. Beş dolgu kuralı. Turuncu hücreler dolgudur. Sıfır dolgu sınırda yapay bir karanlık ekler. İki yansıtma kenar pikselini tekrar edip etmemekle ayrılır. Tekrar, kenar pikselini uzatır; sarma karşı kenarı getirir (SZ Şekil 3.13).*

**Sıfır dolgunun karartması.** Her yerde değeri *c* olan görüntüye *k*×*k* kutu (ortalama) filtresi uygula, *k* = 2*r* + 1. İçeride çıkış *c*'dir. Köşe pikselinde (0, 0) pencerenin yalnız (*r* + 1)×(*r* + 1) hücresi görüntünün içindedir; diğerleri 0'dır. Çıkış *c* (*r* + 1)²/*k*². Kenarın ortasında *c* (*r* + 1)*k*/*k*². *k* = 15, *r* = 7, *c* = 100: köşe 100·64/225 = 28,44, kenar 100·120/225 = 53,33. Kod 4. bölüm aynı sayıları ölçer. Yansıtma ve tekrar sabit görüntüde 100 verir: dolgu da 100'dür.

Fark yalnız ilk *r* satır ve sütunda oluşur. Kodda `building.jpg` üzerinde sıfır ile yansıtma arasındaki fark ilk 7 satır/sütunda 160,3 düzeyine çıkar; 7 piksel içeride 10⁻¹³ düzeyindedir. Hangi kural seçilmeli? Doğal görüntüde yansıtma ya da tekrar: sınırın ötesinin içeriye benzediğini varsayar. Sıfır dolgu yalnız dışarının gerçekten 0 olduğu yerde doğrudur: maske, alfa kanalı, Fourier'de sıfırla uzatma.

#### 5. Kutu filtresi ve integral görüntü ile *O*(1) ortalama

Kutu filtresi (box filter) *k*×*k* penceredeki ortalamadır: *h*(*k*, *l*) = 1/*k*² (SZ §3.2.2). Doğrudan hesap piksel başına *k*² toplama ister. Büyük ve değişken pencerelerde integral görüntü (integral image, summed area table) maliyeti pencere boyundan bağımsız yapar (SZ §3.2.3).

![Formül: s(i, j) = \sum_{k=0}^{i} \sum_{l=0}^{j} f(k, l) \qquad \text{(SZ 3.30)}](gorsel/k1-form-03.png)

![Türetme kartı: 5. Kutu filtresi ve integral görüntü ile O(1) ortalama](gorsel/k1-tur-03.png)

*Türetme kartı: Kutu filtresi ve integral görüntü ile O(1) ortalama (adımlar numaralı).*

![İntegral görüntüde dört köşe okumasıyla dikdörtgen toplamı](gorsel/k1-sek-03.png)

*Şekil 3. İntegral görüntü ile dikdörtgen toplamı (SZ 3.32, Şekil 3.17). Her köşe noktası, orijinden o noktaya kadar olan dikdörtgenin toplamını tutar. Yeşil *S* bölgesi dört okumayla bulunur.*

#### 6. Gauss çekirdeği, *σ* ve çekirdek boyu

Birim alanlı Gauss (SZ 3.24):

![Formül: G(x, y; \sigma) = \frac{1}{2\pi\sigma^2}\, \exp\!\left(-\frac{x^2 + y^2}{2\sigma^2}\right).](gorsel/k1-form-04.png)

![Türetme kartı: 6. Gauss çekirdeği, σ ve çekirdek boyu](gorsel/k1-tur-04.png)

*Türetme kartı: Gauss çekirdeği, σ ve çekirdek boyu (adımlar numaralı).*

#### 7. Ayrılabilir çekirdek: *k*²'den 2*k*'ya

Bir çekirdek, bir dikey 1B çekirdek *v* ile bir yatay 1B çekirdek *h*ₓ'in dış çarpımıysa ayrılabilirdir (separable) (SZ §3.2.1):

![Formül: K = v\, h_x^\top, \qquad K(k, l) = v(k)\, h_x(l). \qquad \text{(SZ 3.20)}](gorsel/k1-form-05.png)

![Türetme kartı: 7. Ayrılabilir çekirdek: k²'den 2k'ya](gorsel/k1-tur-05.png)

*Türetme kartı: Ayrılabilir çekirdek: k²'den 2k'ya (adımlar numaralı).*

#### 8. İki Gauss'un konvolüsyonu bir Gauss'tur: *σ*² toplanır

**İddia.** `G_(σ_1)*G_(σ_2) = G_σ`, *σ*² = *σ*₁² + *σ*₂². Ayrılabilirlik sayesinde 1B ispat yeter; 2B sonuç iki eksenin çarpımıdır.

![Türetme kartı: 8. İki Gauss'un konvolüsyonu bir Gauss'tur: σ² toplanır](gorsel/k1-tur-06.png)

*Türetme kartı: İki Gauss'un konvolüsyonu bir Gauss'tur: σ² toplanır (adımlar numaralı, sonuç kutusu en altta).*

#### 9. Gürültü modelleri: Gauss ve tuz-biber

- **Toplamsal Gauss gürültüsü.** *z*(*i*, *j*) = *f*(*i*, *j*) + *n*(*i*, *j*), *n* ∼ 𝒩(0, *σ*ₙ²), pikseller bağımsız. Atış, okuma ve kuantalama gürültülerinin toplamı aydınlık bölgede buna yakındır (Ders 0003). Her piksel biraz bozulur.
- **Tuz-biber (salt-and-pepper, dürtü) gürültüsü.** Her piksel *p* olasılıkla bozulur ve 0 ya da 255 olur; 1 − *p* olasılıkla sağlam kalır. Az piksel çok bozulur. Kaynağı ölü veya sıcak pikseller, iletim hataları ve bit hatalarıdır. SZ §3.3.1 bu türü "shot noise" diye adlandırır; bu derste Ders 0003'teki Poisson atış gürültüsüyle karışmasın diye "tuz-biber" diyoruz.

Ölçüt: tepe sinyal-gürültü oranı (peak signal-to-noise ratio) PSNR = 10 log₁₀(255²/MSE) dB, MSE temiz görüntüye göre ortalama kare hatadır. 3 dB artış MSE'nin yarıya inmesidir. Doğrusal filtre tuz-biberde zayıftır: 255 değerli bir piksel 5×5 kutuda 255/25 ≈ 10 birimlik bir leke olarak 25 piksele yayılır; silinmez (Şekil 5).

#### 10. Medyan filtresi ve kenar korunumu

Medyan filtresi (median filter) penceredeki değerleri sıralar ve ortadakini seçer (SZ §3.3.1). Doğrusal değildir: med(*f*₀ + *f*₁) ≠ med(*f*₀) + med(*f*₁) genelde. SZ (3.33), ağırlıklı ortalamayı ve medyanı aynı amaçla birleştirir:

![Formül: g(i, j) = \arg\min_{g} \sum_{k,l} w(k,l)\, \big|f(i + k, j + l) - g\big|^p . \qquad \text{(SZ 3.33)}](gorsel/k1-form-06.png)

![Türetme kartı: 10. Medyan filtresi ve kenar korunumu](gorsel/k1-tur-07.png)

*Türetme kartı: Medyan filtresi ve kenar korunumu (adımlar numaralı).*

#### 11. Çift taraflı (bilateral) filtre: formül ve iki *σ*

Fikir: Gauss ağırlığını koru, ama değeri merkezden çok farklı komşuyu yumuşakça dışla (SZ §3.3.1, Tomasi ve Manduchi 1998). Çıkış normalleştirilmiş ağırlıklı ortalamadır:

![Formül: g(i, j) = \frac{\sum_{k,l} f(k, l)\, w(i, j, k, l)}{\sum_{k,l} w(i, j, k, l)} \qquad \text{(SZ 3.34)}](gorsel/k1-form-07.png)

![Formül: d(i,j,k,l) = \exp\!\left(-\frac{(i-k)^2 + (j-l)^2}{2\sigma_d^2}\right), \qquad r(i,j,k,l) = \exp\!\left(-\frac{\lVert f(i,j) - f(k,l)\rVert^2}{2\sigma_r^2}\right) \qquad \text{(SZ 3.35-3.36)}](gorsel/k1-form-08.png)

![Formül: w(i,j,k,l) = d \cdot r = \exp\!\left(-\frac{(i-k)^2 + (j-l)^2}{2\sigma_d^2} - \frac{\lVert f(i,j) - f(k,l)\rVert^2}{2\sigma_r^2}\right). \qquad \text{(SZ 3.37)}](gorsel/k1-form-09.png)

Bu formülde (*k*, *l*) komşunun mutlak konumudur, kayma değil (SZ'nin gösterimi). İki *σ* vardır:

- **`σ_d`, tanım (domain) ya da uzay *σ*'sı:** uzaklığa göre ağırlık. Sıradan Gauss gibidir. OpenCV'de `sigmaSpace`; pencere çapı `d`.
- ***σ*ᵣ, değer (range) ya da renk *σ*'sı:** değer farkına göre ağırlık. OpenCV'de `sigmaColor`. Renkli görüntüde fark vektör uzaklığıdır.

![Türetme kartı: 11. Çift taraflı (bilateral) filtre: formül ve iki σ](gorsel/k1-tur-08.png)

*Türetme kartı: Çift taraflı (bilateral) filtre: formül ve iki σ (adımlar numaralı).*

#### 12. Morfolojik işlemler: aşındırma, genişletme, açma, kapama

Morfoloji ikili görüntüde şekli değiştirir (SZ §3.3.2). Önce eşikleme ile ikili görüntü elde edilir: *θ*(*f*, *t*) = 1 eğer *f* ≥ *t*, değilse 0 (SZ 3.41). Sonra bir yapı elemanı (structuring element) *s* seçilir: 3×3 kare, disk ya da elips. *S*, *s*'deki 1 sayısıdır. SZ işlemleri sayımla birleştirir:

![Formül: c = f \otimes s \qquad \text{(SZ 3.42)},](gorsel/k1-form-10.png)

*c*(*i*, *j*), (*i*, *j*) çevresinde yapı elemanının altına düşen 1'lerin sayısıdır. Sonra:

- **Genişletme (dilation):** dilate(*f*, *s*) = *θ*(*c*, 1). Pencerede en az bir 1 varsa 1. Nesneyi büyütür, delikleri doldurur.
- **Aşındırma (erosion):** erode(*f*, *s*) = *θ*(*c*, *S*). Pencerenin hepsi 1 ise 1. Nesneyi küçültür, küçük lekeleri siler.
- **Açma (opening):** open(*f*, *s*) = dilate(erode(*f*, *s*), *s*). Yapı elemanından küçük lekeleri siler, büyük nesneyi yaklaşık geri getirir.
- **Kapama (closing):** close(*f*, *s*) = erode(dilate(*f*, *s*), *s*). Yapı elemanından küçük delik ve boşlukları kapatır.

![Türetme kartı: 12. Morfolojik işlemler: aşındırma, genişletme, açma, kapama](gorsel/k1-tur-09.png)

*Türetme kartı: Morfolojik işlemler: aşındırma, genişletme, açma, kapama (adımlar numaralı).*

#### 13. Sabit IP kamerada arka plan çıkarma maskesinin temizlenmesi

Sabit kamerada arka plan yavaş değişir; hareketli nesneler ön plandır. Arka plan çıkarma (background subtraction) her piksel için bir arka plan modeli tutar ve modele uymayan pikseli ön plan sayar. Bu derste modeli hazır alıyoruz: OpenCV'nin `createBackgroundSubtractorMOG2`'si her piksel için Gauss karışımı tutar; çıktıda 255 ön plan, 127 gölge, 0 arka plandır. Konumuz modelin kendisi değil, çıkan maskenin temizliğidir.

![Türetme kartı: 13. Sabit IP kamerada arka plan çıkarma maskesinin temizlenmesi](gorsel/k1-tur-10.png)

*Türetme kartı: Sabit IP kamerada arka plan çıkarma maskesinin temizlenmesi (adımlar numaralı).*

### Elle örnek

Şekil 1'deki görüntü ve çekirdek:

![Formül: f = \begin{pmatrix} 1 & 2 & 0 & 1 \\ 3 & 1 & 2 & 0 \\ 0 & 2 & 1 & 3 \\ 1 & 0 & 2 & 1 \end{pmatrix}, \qquad h = \begin{pmatrix} 1 & 0 & 0 \\ 0 & 2 & 0 \\ 0 & 0 & 3 \end{pmatrix}, \quad h(-1,-1) = 1,\ h(0,0) = 2,\ h(1,1) = 3.](gorsel/k1-form-11.png)

Çekirdekte yalnız köşegen sıfırdan farklıdır. Korelasyon (SZ 3.12): *g*(*i*, *j*) = *f*(*i* − 1, *j* − 1) + 2*f*(*i*, *j*) + 3*f*(*i* + 1, *j* + 1). Konvolüsyon (SZ 3.14): *g*(*i*, *j*) = *f*(*i* + 1, *j* + 1) + 2*f*(*i*, *j*) + 3*f*(*i* − 1, *j* − 1).

#### Adım 1: iç pikseller

- **(1,1).** *f*(0, 0) = 1, *f*(1, 1) = 1, *f*(2, 2) = 1. Korelasyon 1 + 2 + 3 = 6. Konvolüsyon 1 + 2 + 3 = 6. Köşegen sabitse iki işlem aynıdır.
- **(1,2).** *f*(0, 1) = 2, *f*(1, 2) = 2, *f*(2, 3) = 3. Korelasyon 1·2 + 2·2 + 3·3 = 15. Konvolüsyon 1·3 + 2·2 + 3·2 = 13.
- **(2,1).** *f*(1, 0) = 3, *f*(2, 1) = 2, *f*(3, 2) = 2. Korelasyon 3 + 4 + 6 = 13. Konvolüsyon 2 + 4 + 9 = 15.
- **(2,2).** *f*(1, 1) = 1, *f*(2, 2) = 1, *f*(3, 3) = 1. İkisi de 6.

#### Adım 2: sınır pikseli (0,1) ve üç dolgu

Korelasyon *g*(0, 1) = *f*(−1, 0) + 2*f*(0, 1) + 3*f*(1, 2) = *f*(−1, 0) + 4 + 6. *f*(−1, 0) görüntüde yoktur:

- Sıfır dolgu: *f*(−1, 0) = 0 ⇒ *g* = 10.
- Yansıtma (REFLECT\_101): *f*(−1, 0) = *f*(1, 0) = 3 ⇒ *g* = 13.
- Tekrar: *f*(−1, 0) = *f*(0, 0) = 1 ⇒ *g* = 11.

Aynı piksel, aynı çekirdek; yalnız dolgu kuralı sonucu 10, 11 ya da 13 yapar.

#### Adım 3: dürtü yanıtı

5×5 dürtü (merkez 1). Korelasyonun orta 3×3'ü: *g*(*i*, *j*) = *h*(−*i*, −*j*) ⇒ sol üstte 3, sağ altta 1: `[[3, 0, 0], [0, 2, 0], [0, 0, 1]]`. Konvolüsyon *h*'nin kendisini verir. Bir kütüphanenin hangisini yaptığını bu tek denemeyle anlarsın.

#### Adım 4: integral görüntü

*f* = 4×4, değerler 1'den 16'ya satır sırasıyla. Sıfır satır/sütunlu integral *ŝ*:

![Formül: \hat s = \begin{pmatrix} 0 & 0 & 0 & 0 & 0 \\ 0 & 1 & 3 & 6 & 10 \\ 0 & 6 & 14 & 24 & 36 \\ 0 & 15 & 33 & 54 & 78 \\ 0 & 28 & 60 & 96 & 136 \end{pmatrix}.](gorsel/k1-form-12.png)

Özyineleme denetimi (SZ 3.31): *s*(1, 1) = *s*(0, 1) + *s*(1, 0) − *s*(0, 0) + *f*(1, 1) = 3 + 6 − 1 + 6 = 14. Doğru. Satır 1-2, sütun 1-3 dikdörtgeni: *S* = *ŝ*(3, 4) − *ŝ*(1, 4) − *ŝ*(3, 1) + *ŝ*(1, 1) = 78 − 10 − 15 + 1 = 54. Doğrudan: 6 + 7 + 8 + 10 + 11 + 12 = 54. Kod aynı sonucu ve `cv2.integral` ile birebir eşitliği basar.

#### Adım 5: Gauss ve çift taraflı ağırlık

*k* = 5, *σ* = 1 Gauss çekirdeği Bölüm 6'da hesaplandı: (0,0545; 0,2442; 0,4026; 0,2442; 0,0545). Şimdi 1B üç noktalı bir pencerede basamak: sol komşu 50, merkez 50, sağ komşu 200. `σ_d = 3`, *σ*ᵣ = 50.

- Yalnız tanım ağırlığı (Gauss): komşu ağırlıkları 0,9460, merkez 1. *g* = (0,946·50 + 50 + 0,946·200)/(0,946 + 1 + 0,946) = (47,30 + 50 + 189,20)/2,892 = 286,50/2,892 = 99,07. Kenar pikseli 50'den 99'a kayar.
- Çift taraflı: sağ komşunun ağırlığı 0,9460·0,0111 = 0,0105. *g* = (47,30 + 50 + 0,0105·200)/(0,946 + 1 + 0,0105) = (47,30 + 50 + 2,10)/1,9565 = 99,40/1,9565 = 50,81. Piksel neredeyse yerinde kalır.

#### Adım 6: morfoloji

11×11 ikili görüntü: satır 2-5, sütun 2-5'te 4×4 nesne; nesnenin içinde (3,3)'te bir delik; ayrıca (8,8)'de tek piksel leke. Yapı elemanı 3×3 kare, *S* = 9. Nesne çevresinde sayım *c* (satır 1-6, sütun 1-6):

![Formül: c = \begin{pmatrix} 1 & 2 & 3 & 3 & 2 & 1 \\ 2 & 3 & 5 & 5 & 4 & 2 \\ 3 & 5 & 8 & 8 & 6 & 3 \\ 3 & 5 & 8 & 8 & 6 & 3 \\ 2 & 4 & 6 & 6 & 4 & 2 \\ 1 & 2 & 3 & 3 & 2 & 1 \end{pmatrix}.](gorsel/k1-form-13.png)

- **Örnek sayım.** (2,2) pikselinin penceresi satır 1-3, sütun 1-3'tür. İçindeki 1'ler: (2,2), (2,3), (3,2); (3,3) deliktir. *c* = 3. Tabloda sol üstten ikinci satır, ikinci sütun: 3. Doğru.
- **Aşındırma.** *c* = 9 olan piksel yok: en büyük sayım 8'dir, çünkü nesnenin iç 2×2 bölgesinin her pikselinin penceresi deliği içerir. Leke de silinir. Sonuç boş görüntü.
- **Genişletme.** *c* ≥ 1: nesne satır 1-6, sütun 1-6'ya büyür, delik dolar. Leke 3×3 olur (satır 7-9, sütun 7-9).
- **Açma.** Aşındırma boş olduğu için açma da boştur. Nesne de leke ile birlikte silinir.
- **Kapama.** Genişletilmiş nesnede iç 4×4 bölgenin her pikselinin penceresi tam doludur: aşındırma 4×4'ü deliksiz geri verir. Leke: 3×3'ün yalnız merkezi tam pencerelidir; tek piksel geri gelir. Kapama deliği kapatır, lekeyi korur.
- **Önce kapama, sonra açma.** Deliksiz 4×4 nesne açmada 2×2'ye aşınır, genişletmede 4×4'e döner. Leke silinir. Sonuç: tam istenen 4×4 nesne.
- **Önce açma, sonra kapama.** Açma her şeyi siler; kapama boş görüntüyü değiştirmez. Sonuç: 0 piksel. Sıra yanlış seçilirse nesne kaybolur.

Kod 12. bölüm her matrisi basar ve `cv2.erode`, `cv2.dilate`, `cv2.morphologyEx` ile birebir eşitliği doğrular.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-4/kod/0005_konvolusyon_filtreleme.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0005_konvolusyon_filtreleme.py`. Yalnız CPU, yaklaşık 35 saniye (çoğu süre ölçümleri ve video). Tohum sabit (`default_rng(0)`, `cv2.setRNGSeed(0)`). Ortam: Python 3.12, NumPy 2.5.5, OpenCV contrib 5.1.0, PyTorch 2.15 (CPU), Matplotlib 3.11.2. Girdi: `asama-4/veri/opencv/building.jpg` ve `vtest.avi`; dosya yoksa kod indirme adresini yazar. Bu derste kamera karesi yerine OpenCV örnek görüntüsü ve videosu kullanılır.

**Süre ölçümü.** `sure()` işlevi 2 ısınma çağrısı yapar, sonra 20 tekrarın medyanını ve p95'ini verir (bütün ölçümlerde). `cv2.setNumThreads(1)` ile OpenCV tek iş parçacığında çalışır; NumPy ile karşılaştırma adil olsun. Ölçümler, makinede başka işler çalışırken alındı. Sayılar bu makineye özgüdür; oranlar önemlidir.

**Yardımcı işlevler.**

- `genislet(f, ry, rx, sinir)`: `np.pad` ile dolgu. `PAD` sözlüğü dersin adlarını NumPy modlarına eşler: `yansit101` → `"reflect"` (OpenCV `BORDER_REFLECT_101`), `yansit` → `"symmetric"`, `tekrar` → `"edge"`, `sar` → `"wrap"`.
- `konv_dongulu(f, h)`: SZ (3.14)'ün dört iç içe döngüyle birebir yazımı. *f*(*i* − *k*, *j* − *l*), genişletilmiş dizide `fp[i - k + ry, j - l + rx]`'dir. Yalnız öğretim içindir.
- `kor_vektor(f, h)`: SZ (3.12). Piksel döngüsü yoktur. Çekirdeğin her (*u*, *v*) hücresi için genişletilmiş görüntünün kaydırılmış dilimi `fp[u:u+H, v:v+W]` o ağırlıkla çarpılıp toplanır. Döngü *k*² adımdır; her adım bütün görüntüde vektör işlemidir.
- `konv_vektor(f, h)`: `kor_vektor(f, h[::-1, ::-1])`. Bölüm 2'deki çevirme kuralı.
- `ayrik_konv(f, v, hy)`: Bölüm 7. Önce yatay *k* dilim, ara tampon `ara` (*r* satır fazlasıyla), sonra dikey *k* dilim. Simetrik çekirdek varsayar (çevirme gerekmez).
- `gauss_1b(sigma, k)`: Bölüm 6'nın örneklenmiş, normalleştirilmiş 1B Gauss'u.
- `kutu_integral(f, k)`: genişlet, iki `cumsum`, başa sıfır satır/sütun, sonra SZ (3.32)'nin dört dilimle vektör yazımı.
- `bilateral(f8, d, sigma_r, sigma_d)`: SZ (3.34)-(3.37). Pencere yarıçapı `d // 2` olan dairedir (OpenCV ile aynı). Pay ve payda kaydırılmış dilimlerle birikir.
- `asindir`, `genislet_m`: SZ (3.42)'nin sayımı ve *θ*(*c*, *S*), *θ*(*c*, 1) eşikleri. Aşındırmada dış 1 ile, genişletmede 0 ile doldurulur (OpenCV varsayılanı).

**Bölümler.** 1. elle örnek ve dürtü; 2. doğrusallık ve kaydırma; 3. döngülü, vektör ve `filter2D`; 4. sınır modları; 5. integral görüntü ve süre tablosu; 6. Gauss çekirdeği ve OpenCV'nin boy kuralı; 7. ayrılabilirlik, SVD, `GaussianBlur` ile karşılaştırma; 8. Gauss yarı grubu; 9. gürültü ve PSNR tablosu; 10. basamak kenarında kenar genişliği; 11. bilateral; 12. morfoloji; 13. `vtest.avi` maskesi; 14. `torch` `conv2d`.

```
"""Ders 0005 — Konvolüsyon ve görüntü filtreleme.

Bölümler:
  1. Elle örnek: 4x4 görüntü, 3x3 çekirdek; korelasyon ve konvolüsyon; dürtü yanıtı; üç sınır modu
  2. Doğrusallık ve kaydırmaya değişmezlik (sayısal denetim)
  3. NumPy ile 2B konvolüsyon: döngülü ve vektörleştirilmiş; cv2.filter2D ile karşılaştırma
  4. Sınır işleme: sıfır, yansıtma, tekrar; kenardaki fark
  5. Kutu filtresi ve integral görüntü: cv2.integral ve cv2.blur ile karşılaştırma; süre
  6. Gauss çekirdeği: getGaussianKernel formülü, ksize=(0,0) kuralı, 6 sigma kuralı
  7. Ayrılabilir çekirdek: SVD rütbesi, işlem sayısı k^2 -> 2k, süre; cv2.GaussianBlur ile karşılaştırma
  8. İki Gauss'un konvolüsyonu: sigma^2 toplamı
  9. Gürültü modelleri ve filtreler: Gauss ve tuz-biber; kutu, Gauss, medyan, bilateral; PSNR
 10. Kenar korunumu: gürültülü basamakta kenar genişliği ve düz bölge gürültüsü
 11. Bilateral filtre: SZ (3.34)-(3.37) NumPy ile; cv2.bilateralFilter ile karşılaştırma
 12. Morfoloji: SZ (3.42) sayım yoluyla aşındırma/genişletme; elle örnek; cv2 ile karşılaştırma
 13. Sabit kamerada arka plan çıkarma (vtest.avi) ve maskenin morfolojiyle temizlenmesi
 14. Sabit filtre ve evrişim katmanı: torch conv2d de çapraz korelasyondur
Kamera yok: OpenCV örnek görüntüleri kullanılır (asama-4/veri/opencv/). Yalnız CPU. Tohum sabit.
"""
import math
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch

KOK = Path(__file__).resolve().parent
VERI = KOK.parent / "veri" / "opencv"
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)
cv2.setRNGSeed(0)
cv2.setNumThreads(1)                       # süre ölçümü tek iş parçacığında: karşılaştırma adil olsun
torch.manual_seed(0)


def oku(ad, bayrak=cv2.IMREAD_GRAYSCALE):
    """Örnek görüntüyü oku; yoksa indirme adresini yazdır."""
    yol = VERI / ad
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{ad}")
    return cv2.imread(str(yol), bayrak)


def baslik(s):
    print(f"\n=== {s} ===")


def sure(fn, tekrar=20, isinma=2):
    """Isınma + tekrar; medyan ve p95 (ms)."""
    for _ in range(isinma):
        fn()
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t)), float(np.percentile(t, 95))


# np.pad modu <-> OpenCV sınır sabiti
PAD = {"sifir": "constant", "yansit101": "reflect", "yansit": "symmetric", "tekrar": "edge", "sar": "wrap"}
CV_SINIR = {"sifir": cv2.BORDER_CONSTANT, "yansit101": cv2.BORDER_REFLECT_101,
            "yansit": cv2.BORDER_REFLECT, "tekrar": cv2.BORDER_REPLICATE}


def genislet(f, ry, rx, sinir):
    """Görüntüyü üstten/alttan ry, soldan/sağdan rx piksel genişlet."""
    return np.pad(f, ((ry, ry), (rx, rx)), mode=PAD[sinir])


def konv_dongulu(f, h, sinir="yansit101"):
    """SZ (3.14): g(i,j) = sum_{k,l} f(i-k, j-l) h(k,l). Dört iç içe döngü; yalnız öğretim için."""
    H, W = f.shape
    kh, kw = h.shape
    ry, rx = kh // 2, kw // 2
    fp = genislet(f.astype(np.float64), ry, rx, sinir)
    g = np.zeros((H, W))
    for i in range(H):
        for j in range(W):
            s = 0.0
            for k in range(-ry, ry + 1):
                for l in range(-rx, rx + 1):
                    # f(i-k, j-l): genişletilmiş dizide indis (i-k+ry, j-l+rx)
                    s += fp[i - k + ry, j - l + rx] * h[k + ry, l + rx]
            g[i, j] = s
    return g


def kor_vektor(f, h, sinir="yansit101"):
    """SZ (3.12): g(i,j) = sum_{k,l} f(i+k, j+l) h(k,l). Piksel döngüsü yok: k*l kaydırılmış dilim toplanır."""
    H, W = f.shape
    kh, kw = h.shape
    ry, rx = kh // 2, kw // 2
    fp = genislet(f.astype(np.float64), ry, rx, sinir)
    g = np.zeros((H, W))
    for u in range(kh):                    # u = k + ry
        for v in range(kw):                # v = l + rx
            if h[u, v] != 0:
                g += h[u, v] * fp[u:u + H, v:v + W]
    return g


def konv_vektor(f, h, sinir="yansit101"):
    """Konvolüsyon = çevrilmiş çekirdekle korelasyon."""
    return kor_vektor(f, h[::-1, ::-1], sinir)


def ayrik_konv(f, v, hy, sinir="yansit101"):
    """Ayrılabilir: önce yatay 1B (hy), sonra dikey 1B (v). K = v hy^T (SZ 3.20). Simetrik çekirdek varsayılır."""
    H, W = f.shape
    r = len(hy) // 2
    fp = genislet(f.astype(np.float64), r, r, sinir)
    ara = np.zeros((H + 2 * r, W))
    for l in range(len(hy)):               # yatay geçiş: k çarpma
        ara += hy[l] * fp[:, l:l + W]
    g = np.zeros((H, W))
    for k in range(len(v)):                # dikey geçiş: k çarpma
        g += v[k] * ara[k:k + H, :]
    return g


def gauss_1b(sigma, k):
    """Örneklenmiş, toplamı 1 olan 1B Gauss: G_i = a exp(-(i-(k-1)/2)^2 / (2 sigma^2))."""
    x = np.arange(k) - (k - 1) / 2
    g = np.exp(-x ** 2 / (2 * sigma ** 2))
    return g / g.sum()


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * math.log10(255 ** 2 / mse)


# ================================================================ 1. Elle örnek
baslik("1. Elle örnek: 4x4 görüntü, 3x3 köşegen çekirdek")
f = np.array([[1, 2, 0, 1],
              [3, 1, 2, 0],
              [0, 2, 1, 3],
              [1, 0, 2, 1]], dtype=np.float64)
h = np.array([[1, 0, 0],
              [0, 2, 0],
              [0, 0, 3]], dtype=np.float64)      # h(-1,-1)=1, h(0,0)=2, h(1,1)=3
print("f =\n", f)
print("h =\n", h)
print("çevrilmiş h =\n", h[::-1, ::-1])
kor = kor_vektor(f, h, "sifir")
kon = konv_vektor(f, h, "sifir")
print("korelasyon (sıfır dolgu) =\n", kor)
print("konvolüsyon (sıfır dolgu) =\n", kon)
print("(1,2) pikselinde: korelasyon", kor[1, 2], ", konvolüsyon", kon[1, 2])
ocv_kor = cv2.filter2D(f, -1, h, borderType=cv2.BORDER_CONSTANT)
ocv_kon = cv2.filter2D(f, -1, h[::-1, ::-1].copy(), borderType=cv2.BORDER_CONSTANT)
print("cv2.filter2D(h) - korelasyon: en büyük fark", np.abs(ocv_kor - kor).max())
print("cv2.filter2D(çevrilmiş h) - konvolüsyon: en büyük fark", np.abs(ocv_kon - kon).max())
print("cv2.filter2D(h) - konvolüsyon: en büyük fark", np.abs(ocv_kor - kon).max(), "(filter2D konvolüsyon yapmaz)")
d = np.zeros((5, 5)); d[2, 2] = 1.0              # dürtü (impulse)
print("dürtünün korelasyonu (orta 3x3):\n", kor_vektor(d, h, "sifir")[1:4, 1:4])
print("dürtünün konvolüsyonu (orta 3x3):\n", konv_vektor(d, h, "sifir")[1:4, 1:4])
print("(0,1) pikselinde korelasyon, sınır moduna göre:")
for s in ["sifir", "yansit101", "tekrar"]:
    fp = genislet(f, 1, 1, s)
    print(f"  {s:10s} f(-1,0)={fp[0, 1]:.0f}  g(0,1)={kor_vektor(f, h, s)[0, 1]:.0f}"
          f"  cv2={cv2.filter2D(f, -1, h, borderType=CV_SINIR[s])[0, 1]:.0f}")

# ================================================================ 2. Doğrusallık, kaydırma
baslik("2. Doğrusallık ve kaydırmaya değişmezlik")
f0 = rng.random((64, 64)); f1 = rng.random((64, 64)); a, b = 2.5, -1.3
hk = rng.standard_normal((5, 5))
sol = konv_vektor(a * f0 + b * f1, hk)
sag = a * konv_vektor(f0, hk) + b * konv_vektor(f1, hk)
print(f"doğrusallık: en büyük |h*(a f0 + b f1) - (a h*f0 + b h*f1)| = {np.abs(sol - sag).max():.2e}")
kay = (3, -5)
g_sonra = np.roll(konv_vektor(f0, hk, "sar"), kay, axis=(0, 1))
g_once = konv_vektor(np.roll(f0, kay, axis=(0, 1)), hk, "sar")
print(f"kaydırma (dairesel sınır): en büyük fark = {np.abs(g_sonra - g_once).max():.2e}")
g_sonra = np.roll(konv_vektor(f0, hk, "yansit101"), kay, axis=(0, 1))
g_once = konv_vektor(np.roll(f0, kay, axis=(0, 1)), hk, "yansit101")
fark = np.abs(g_sonra - g_once)
print(f"kaydırma (yansıtma sınırı): tüm görüntüde en büyük fark = {fark.max():.3f}; "
      f"kenardan 8 piksel içeride = {fark[8:-8, 8:-8].max():.2e}")

# ================================================================ 3. Döngülü ve vektörleştirilmiş
baslik("3. NumPy 2B konvolüsyon: döngülü, vektörleştirilmiş, cv2.filter2D")
img = oku("building.jpg").astype(np.float64)
print("building.jpg gri:", img.shape)
parca = img[100:164, 200:264]                    # 64x64 parça: döngülü sürüm yavaş
h5 = rng.standard_normal((5, 5))
g_d = konv_dongulu(parca, h5)
g_v = konv_vektor(parca, h5)
g_c = cv2.filter2D(parca, -1, h5[::-1, ::-1].copy())    # varsayılan sınır BORDER_REFLECT_101
print(f"64x64, 5x5: döngülü - vektör en büyük fark {np.abs(g_d - g_v).max():.2e}; "
      f"vektör - cv2.filter2D(çevrilmiş) {np.abs(g_v - g_c).max():.2e}")
md, p9 = sure(lambda: konv_dongulu(parca, h5))
print(f"süre 64x64 döngülü:  medyan {md:8.2f} ms  p95 {p9:8.2f} ms")
md, p9 = sure(lambda: konv_vektor(parca, h5))
print(f"süre 64x64 vektör:   medyan {md:8.3f} ms  p95 {p9:8.3f} ms")
md, p9 = sure(lambda: cv2.filter2D(parca, -1, h5))
print(f"süre 64x64 filter2D: medyan {md:8.3f} ms  p95 {p9:8.3f} ms")
g_v = konv_vektor(img, h5)
g_c = cv2.filter2D(img, -1, h5[::-1, ::-1].copy())
print(f"tam görüntü {img.shape}: vektör - filter2D en büyük fark {np.abs(g_v - g_c).max():.2e}")
h15 = rng.standard_normal((15, 15))             # büyük çekirdekte filter2D DFT yoluna geçer
g_v = konv_vektor(img, h15)
g_c = cv2.filter2D(img, -1, h15[::-1, ::-1].copy())
print(f"15x15 çekirdek: vektör - filter2D en büyük fark {np.abs(g_v - g_c).max():.2e} "
      f"(çıktı ölçeği {np.abs(g_v).max():.0f})")

# ================================================================ 4. Sınır işleme
baslik("4. Sınır işleme: 15x15 kutu, sabit 100 görüntü")
sabit = np.full((40, 40), 100.0)
kutu15 = np.ones((15, 15)) / 225
for s in ["sifir", "yansit101", "tekrar"]:
    g = cv2.filter2D(sabit, -1, kutu15, borderType=CV_SINIR[s])
    print(f"  {s:10s} köşe {g[0, 0]:7.3f}  kenar ortası {g[0, 20]:7.3f}  merkez {g[20, 20]:7.3f}")
print("  kuram (sıfır): köşe 100*64/225 =", f"{100 * 64 / 225:.3f}", "; kenar 100*120/225 =", f"{100 * 120 / 225:.3f}")
sonuc = {s: cv2.filter2D(img, -1, kutu15, borderType=CV_SINIR[s]) for s in ["sifir", "yansit101", "tekrar"]}
for s in ["sifir", "tekrar"]:
    fk = np.abs(sonuc[s] - sonuc["yansit101"])
    print(f"  building {s:7s} - yansıt101: ilk 7 satır/sütunda en büyük fark {fk.max():6.1f}; "
          f"7 piksel içeride {fk[7:-7, 7:-7].max():.2e}")

# ================================================================ 5. Kutu ve integral görüntü
baslik("5. Kutu filtresi ve integral görüntü")
f6 = np.arange(1, 17, dtype=np.float64).reshape(4, 4)
s6 = np.zeros((5, 5)); s6[1:, 1:] = f6.cumsum(0).cumsum(1)
print("f =\n", f6)
print("integral (başa sıfır satır/sütun) =\n", s6)
print("cv2.integral aynı mı:", np.array_equal(s6, cv2.integral(f6, sdepth=cv2.CV_64F)))
i0, i1, j0, j1 = 1, 2, 1, 3
S = s6[i1 + 1, j1 + 1] - s6[i0, j1 + 1] - s6[i1 + 1, j0] + s6[i0, j0]
print(f"satır {i0}-{i1}, sütun {j0}-{j1} toplamı: integralden {S:.0f}, doğrudan {f6[i0:i1 + 1, j0:j1 + 1].sum():.0f}")


def kutu_integral(f, k, sinir="yansit101"):
    """k x k ortalama: genişlet, integral al, her pikselde 4 okuma (SZ 3.32). Maliyet k'dan bağımsız."""
    r = k // 2
    H, W = f.shape
    fp = genislet(f, r, r, sinir)
    s = np.zeros((H + 2 * r + 1, W + 2 * r + 1))
    s[1:, 1:] = fp.cumsum(0).cumsum(1)
    return (s[k:k + H, k:k + W] - s[0:H, k:k + W] - s[k:k + H, 0:W] + s[0:H, 0:W]) / (k * k)


for k in [3, 15, 63]:
    print(f"k={k:2d}: integral - cv2.blur en büyük fark {np.abs(kutu_integral(img, k) - cv2.blur(img, (k, k))).max():.2e}")
kucuk = img[::2, ::2].copy()                     # 300x434: doğrudan yöntem büyük k'da yavaş
print(f"süre ({kucuk.shape[0]}x{kucuk.shape[1]}, float64, tek iş parçacığı; ısınma 2, 20 tekrar, medyan ms):")
print("   k   doğrudan k^2   ayrılabilir 2k   integral   cv2.blur")
sureler = {"dogrudan": [], "ayrik": [], "integral": [], "blur": []}
k_list = [3, 7, 15, 31, 63]
for k in k_list:
    kut = np.ones((k, k)) / (k * k); kb = np.ones(k) / k
    t_d = sure(lambda: kor_vektor(kucuk, kut))[0]
    t_a = sure(lambda: ayrik_konv(kucuk, kb, kb))[0]
    t_i = sure(lambda: kutu_integral(kucuk, k))[0]
    t_b = sure(lambda: cv2.blur(kucuk, (k, k)))[0]
    for ad, t in zip(sureler, [t_d, t_a, t_i, t_b]):
        sureler[ad].append(t)
    print(f"  {k:2d}   {t_d:10.2f}   {t_a:12.2f}   {t_i:9.2f}   {t_b:8.3f}")

# ================================================================ 6. Gauss çekirdeği
baslik("6. Gauss çekirdeği")
for k, s in [(5, 1.0), (7, 1.5), (9, 2.0)]:
    print(f"k={k}, sigma={s}: kendi - getGaussianKernel en büyük fark "
          f"{np.abs(gauss_1b(s, k) - cv2.getGaussianKernel(k, s).ravel()).max():.2e}")
print("k=5, sigma=1:", gauss_1b(1.0, 5))
for k in [3, 5, 7, 9]:
    s_form = 0.3 * ((k - 1) * 0.5 - 1) + 0.8
    ocv = cv2.getGaussianKernel(k, 0).ravel()
    print(f"sigma<=0, k={k}: formül sigma={s_form:.2f}; OpenCV {ocv}; formülle örnekleme farkı "
          f"{np.abs(ocv - gauss_1b(s_form, k)).max():.4f}")
print("1B Gauss kütlesi |x| <= 3 sigma:", f"{math.erf(3 / math.sqrt(2)):.5f}",
      "; dışarıda kalan:", f"{1 - math.erf(3 / math.sqrt(2)):.5f}")
print("2B kare pencere [-3s,3s]^2 kütlesi:", f"{math.erf(3 / math.sqrt(2)) ** 2:.5f}")
for m in [1, 2, 3, 4]:
    print(f"  pencere +-{m} sigma: 1B kütle {math.erf(m / math.sqrt(2)):.5f}")
# ksize=(0,0) iken OpenCV hangi k'yı seçiyor? Aday k'larla birebir eşleşmeyi ara.
img8 = oku("building.jpg")
img32 = img8.astype(np.float32)
print("GaussianBlur(ksize=(0,0)): hangi açık k aynı çıktıyı veriyor?")
for s in [0.8, 1.0, 1.5, 2.0, 3.3]:
    sec = {}
    for ad, im in [("uint8", img8), ("float32", img32)]:
        ref = cv2.GaussianBlur(im, (0, 0), s)
        sec[ad] = [k for k in range(1, 41, 2) if np.array_equal(cv2.GaussianBlur(im, (k, k), s), ref)]
    k8 = int(round(s * 3 * 2 + 1)) | 1; k32 = int(round(s * 4 * 2 + 1)) | 1
    print(f"  sigma={s}: float32 eşleşen {sec['float32']}, kural round(8s+1)|1 = {k32};"
          f" uint8 eşleşen k >= {sec['uint8'][0]} (hepsi aynı), kural round(6s+1)|1 = {k8} listede: {k8 in sec['uint8']}")

# ================================================================ 7. Ayrılabilirlik
baslik("7. Ayrılabilir çekirdek")
g1 = gauss_1b(1.5, 9)
K = np.outer(g1, g1)                            # K = v h^T (SZ 3.20)
sv = np.linalg.svd(K, compute_uv=False)
print("9x9 Gauss tekil değerleri (ilk 3):", sv[:3])
U, Sv, Vt = np.linalg.svd(K)
v_ = np.sqrt(Sv[0]) * U[:, 0]; h_ = np.sqrt(Sv[0]) * Vt[0]
print(f"sqrt(s0) u0 ile g farkı: {np.abs(np.abs(v_) - g1).max():.2e} (işaret serbest)")
disk = (np.add.outer(np.arange(-4, 5) ** 2, np.arange(-4, 5) ** 2) <= 16).astype(float)
print("9x9 disk tekil değerleri (ilk 4):", np.linalg.svd(disk, compute_uv=False)[:4],
      "; rütbe", np.linalg.matrix_rank(disk))
print(f"ayrılabilir - 2B: en büyük fark {np.abs(ayrik_konv(img, g1, g1) - konv_vektor(img, K)).max():.2e}")
print("piksel başına çarpma: k^2 ve 2k")
for k in [3, 5, 9, 15, 31]:
    print(f"  k={k:2d}: {k * k:4d} / {2 * k:3d}  oran {k * k / (2 * k):5.1f}")
g_cv = cv2.GaussianBlur(img32, (9, 9), 1.5)
g_np = ayrik_konv(img32, g1, g1)
print(f"float32 GaussianBlur(9x9, 1.5) - NumPy ayrılabilir: en büyük fark {np.abs(g_cv - g_np).max():.2e}")
g_cv8 = cv2.GaussianBlur(img8, (9, 9), 1.5)
fark8 = np.abs(g_cv8.astype(int) - np.round(g_np).astype(int))
print(f"uint8 GaussianBlur - round(NumPy): en büyük fark {fark8.max()} DN; "
      f"farklı piksel oranı {np.mean(fark8 > 0) * 100:.2f}%")
print(f"sepFilter2D - NumPy ayrılabilir (float32): "
      f"{np.abs(cv2.sepFilter2D(img32, -1, g1, g1) - g_np).max():.2e}")

# ================================================================ 8. Gauss * Gauss
baslik("8. İki Gauss'un konvolüsyonu")
s1, s2 = 2.0, 3.0
x = np.arange(-40, 41)
G1 = np.exp(-x ** 2 / (2 * s1 ** 2)); G1 /= G1.sum()
G2 = np.exp(-x ** 2 / (2 * s2 ** 2)); G2 /= G2.sum()
G12 = np.convolve(G1, G2)                       # uzunluk 161, merkez 80
x12 = np.arange(-80, 81)
var = lambda p, xx: float((p * xx ** 2).sum() - (p * xx).sum() ** 2)
print(f"ayrık varyans: G1 {var(G1, x):.6f}, G2 {var(G2, x):.6f}, G1*G2 {var(G12, x12):.6f}, "
      f"toplam {var(G1, x) + var(G2, x):.6f}")
s3 = math.sqrt(s1 ** 2 + s2 ** 2)
G3 = np.exp(-x12 ** 2 / (2 * s3 ** 2)); G3 /= G3.sum()
print(f"sqrt(4+9) = {s3:.4f}; G1*G2 - G(sqrt 13) en büyük fark {np.abs(G12 - G3).max():.2e} (tepe {G3.max():.4f})")
iki = cv2.GaussianBlur(cv2.GaussianBlur(img32, (0, 0), s1), (0, 0), s2)
tek = cv2.GaussianBlur(img32, (0, 0), s3)
print(f"building: blur(2) sonra blur(3) - blur(sqrt 13): içeride en büyük fark "
      f"{np.abs(iki - tek)[40:-40, 40:-40].max():.3f} DN")

# ================================================================ 9. Gürültü ve filtreler
baslik("9. Gürültü modelleri ve filtreler (building.jpg gri, PSNR dB)")
temiz = img8
gauss_g = np.clip(np.round(temiz + rng.normal(0, 20, temiz.shape)), 0, 255).astype(np.uint8)
tb = temiz.copy()
u = rng.random(temiz.shape)
tb[u < 0.025] = 0; tb[(u >= 0.025) & (u < 0.05)] = 255     # %5 tuz-biber
print(f"tuz-biber piksel oranı: {np.mean((tb != temiz) & ((tb == 0) | (tb == 255))) * 100:.2f}% "
      f"(seçilen %5; bir kısmı zaten 0/255)")
filtreler = {
    "kutu 5x5": lambda z: cv2.blur(z, (5, 5)),
    "Gauss s=1.5": lambda z: cv2.GaussianBlur(z, (0, 0), 1.5),
    "medyan 3x3": lambda z: cv2.medianBlur(z, 3),
    "medyan 5x5": lambda z: cv2.medianBlur(z, 5),
    "bilateral d=9": lambda z: cv2.bilateralFilter(z, 9, 50, 3),
}
print(f"  {'filtre':16s} {'Gauss s=20':>11s} {'tuz-biber':>10s}")
print(f"  {'(filtresiz)':16s} {psnr(gauss_g, temiz):11.2f} {psnr(tb, temiz):10.2f}")
filtreli = {}
for ad, fn in filtreler.items():
    filtreli[ad] = (fn(gauss_g), fn(tb))
    print(f"  {ad:16s} {psnr(filtreli[ad][0], temiz):11.2f} {psnr(filtreli[ad][1], temiz):10.2f}")
print(f"  {'(temiz, Gauss)':16s} {psnr(cv2.GaussianBlur(temiz, (0, 0), 1.5), temiz):11.2f}  "
      "<- filtrenin temiz görüntüye verdiği kayıp")

# ================================================================ 10. Kenar korunumu
baslik("10. Kenar korunumu: gürültülü basamak 50 -> 200, sigma 10")
basamak = np.full((200, 200), 50.0); basamak[:, 100:] = 200.0
bas_g = np.clip(np.round(basamak + rng.normal(0, 10, basamak.shape)), 0, 255).astype(np.uint8)


def kenar_genisligi(z):
    """Ortalama satır profilinde %10-%90 yükseliş genişliği (piksel, doğrusal ara değerleme)."""
    p = z[20:-20].astype(np.float64).mean(0)
    lo, hi = 50 + 0.1 * 150, 50 + 0.9 * 150
    xs = np.arange(len(p))
    a_ = np.interp(lo, p[80:120], xs[80:120]); b_ = np.interp(hi, p[80:120], xs[80:120])
    return b_ - a_


print(f"  {'filtre':16s} {'kenar %10-90 (px)':>18s} {'düz bölge std':>14s}")
print(f"  {'(gürültülü)':16s} {kenar_genisligi(bas_g):18.2f} {bas_g[20:-20, 20:80].std():14.2f}")
profiller = {"gürültülü": bas_g[20:-20].mean(0)}
for ad, fn in filtreler.items():
    z = fn(bas_g)
    profiller[ad] = z[20:-20].astype(np.float64).mean(0)
    print(f"  {ad:16s} {kenar_genisligi(z):18.2f} {z[20:-20, 20:80].astype(np.float64).std():14.2f}")

# ================================================================ 11. Bilateral
baslik("11. Bilateral filtre: NumPy (SZ 3.34-3.37) ve cv2.bilateralFilter")


def bilateral(f8, d, sigma_r, sigma_d):
    """f8 uint8 gri. Pencere: yarıçap d//2 içindeki daire (OpenCV ile aynı). Sınır: yansıt101."""
    r = d // 2
    f = f8.astype(np.float64)
    H, W = f.shape
    fp = genislet(f, r, r, "yansit101")
    pay = np.zeros((H, W)); payda = np.zeros((H, W))
    for k in range(-r, r + 1):
        for l in range(-r, r + 1):
            if k * k + l * l > r * r:
                continue                   # dairenin dışı
            komsu = fp[r + k:r + k + H, r + l:r + l + W]
            w = np.exp(-(k * k + l * l) / (2 * sigma_d ** 2)          # tanım çekirdeği (3.35)
                       - (komsu - f) ** 2 / (2 * sigma_r ** 2))       # değer çekirdeği (3.36)
            pay += w * komsu                                          # (3.34) pay
            payda += w                                                # (3.34) payda
    return pay / payda


parca8 = gauss_g[200:328, 300:428].copy()
b_np = bilateral(parca8, 9, 50, 3)
b_cv = cv2.bilateralFilter(parca8, 9, 50, 3)
fk = np.abs(np.round(b_np) - b_cv.astype(np.float64))
print(f"128x128, d=9, sigma_r=50, sigma_d=3: en büyük fark {fk.max():.0f} DN; "
      f"farklı piksel {np.mean(fk > 0) * 100:.2f}%; ortalama |fark| {np.abs(b_np - b_cv).mean():.3f}")
b_np = bilateral(parca8, 5, 1e6, 1.0)          # sigma_r çok büyük: değer çekirdeği ~1
r2 = np.add.outer(np.arange(-2, 3) ** 2, np.arange(-2, 3) ** 2)
wd = np.where(r2 <= 4, np.exp(-r2 / 2.0), 0.0)  # aynı dairesel pencerede tanım çekirdeği
wd /= wd.sum()
print(f"sigma_r=1e6: bilateral - aynı pencereli Gauss en büyük fark "
      f"{np.abs(b_np - konv_vektor(parca8.astype(float), wd)).max():.2e}")
# Basamakta tek piksel ağırlıkları: kenarın hemen solundaki piksel
y0, x0 = 100, 99
w_d = math.exp(-1 / (2 * 3 ** 2)); w_r = math.exp(-150 ** 2 / (2 * 50 ** 2))
print(f"basamak (50|200), sigma_d=3, sigma_r=50: sağ komşu ağırlığı tanım {w_d:.4f} x değer {w_r:.4f} = {w_d * w_r:.5f}")

# ================================================================ 12. Morfoloji
baslik("12. Morfoloji")
B = np.zeros((11, 11), np.uint8)
B[2:6, 2:6] = 1; B[3, 3] = 0; B[8, 8] = 1      # 4x4 nesne, içinde delik, ayrıca tek piksel leke
SE = np.ones((3, 3), np.uint8)


def yaz(ad, z):
    print(ad)
    for satir in z:
        print("  " + " ".join(str(int(v)) for v in satir))


yaz("B =", B)
c = kor_vektor(B.astype(float), SE.astype(float), "sifir").astype(int)
print("c = B (x) s, 3x3 sayım (SZ 3.42), sıfır dolgu; satır 1-6, sütun 1-6:")
for satir in c[1:7, 1:7]:
    print("  " + " ".join(f"{v:d}" for v in satir))


def asindir(b, s):
    """erode = theta(c, S): pencerenin hepsi 1. Dış: 1 (OpenCV varsayılanı gibi sınır aşındırmaz)."""
    r = s.shape[0] // 2
    bp = np.pad(b, r, constant_values=1)
    cc = kor_vektor(bp.astype(float), s.astype(float), "sifir")[r:-r, r:-r]
    return (cc >= s.sum()).astype(np.uint8)


def genislet_m(b, s):
    """dilate = theta(c, 1): pencerede en az bir 1. Dış: 0."""
    cc = kor_vektor(b.astype(float), s.astype(float), "sifir")
    return (cc >= 1).astype(np.uint8)


ac = lambda b, s: genislet_m(asindir(b, s), s)
kapa = lambda b, s: asindir(genislet_m(b, s), s)
yaz("aşındırma =", asindir(B, SE))
yaz("genişletme =", genislet_m(B, SE))
yaz("açma =", ac(B, SE))
yaz("kapama =", kapa(B, SE))
yaz("önce kapama sonra açma =", ac(kapa(B, SE), SE))
print("önce açma sonra kapama: 1 sayısı", int(kapa(ac(B, SE), SE).sum()))
print("cv2 ile aynı mı (elle örnek):",
      np.array_equal(asindir(B, SE), cv2.erode(B, SE)), np.array_equal(genislet_m(B, SE), cv2.dilate(B, SE)),
      np.array_equal(ac(kapa(B, SE), SE),
                     cv2.morphologyEx(cv2.morphologyEx(B, cv2.MORPH_CLOSE, SE), cv2.MORPH_OPEN, SE)))
ikili = (img8 > 128).astype(np.uint8)
for ad, s in [("3x3 kare", np.ones((3, 3), np.uint8)),
              ("5x5 elips", cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))]:
    e = np.array_equal(asindir(ikili, s), cv2.erode(ikili, s))
    dd = np.array_equal(genislet_m(ikili, s), cv2.dilate(ikili, s))
    o = np.array_equal(ac(ikili, s), cv2.morphologyEx(ikili, cv2.MORPH_OPEN, s))
    k_ = np.array_equal(kapa(ikili, s), cv2.morphologyEx(ikili, cv2.MORPH_CLOSE, s))
    print(f"building>128, {ad}: erode {e}, dilate {dd}, open {o}, close {k_} (birebir eşit mi)")
# İkilik: aşındırma = tümleyenin genişletmesinin tümleyeni (simetrik s için)
s5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
ic = (slice(5, -5), slice(5, -5))
print("ikilik erode(b) = 1 - dilate(1-b), iç bölgede:",
      np.array_equal(asindir(ikili, s5)[ic], (1 - genislet_m(1 - ikili, s5))[ic]))
gri_e = cv2.erode(img8, np.ones((3, 3), np.uint8))
print("gri aşındırma = 3x3 en küçük değer:",
      np.array_equal(gri_e[1:-1, 1:-1],
                     np.lib.stride_tricks.sliding_window_view(img8, (3, 3)).min(axis=(2, 3))))

# ================================================================ 13. Arka plan çıkarma
baslik("13. Sabit kamerada arka plan çıkarma (vtest.avi) ve morfolojik temizlik")
yol = VERI / "vtest.avi"
if not yol.exists():
    raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi")
cap = cv2.VideoCapture(str(yol))
mog = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=16, detectShadows=True)
k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
istat = {"ham": [], "temiz": [], "ham_kucuk": [], "temiz_kucuk": [], "ham_px": [], "temiz_px": []}
t_temiz = []
ornek = None
n = 0
while True:
    ok, kare = cap.read()
    if not ok:
        break
    m = mog.apply(kare)                    # 255 ön plan, 127 gölge, 0 arka plan
    n += 1
    if n <= 200:                           # model ısınıyor: ilk 200 kareyi sayma
        continue
    on = np.where(m == 255, 255, 0).astype(np.uint8)      # gölgeyi at
    t0 = time.perf_counter()
    tz = cv2.morphologyEx(on, cv2.MORPH_OPEN, k3)         # küçük lekeleri sil
    tz = cv2.morphologyEx(tz, cv2.MORPH_CLOSE, k7)        # kişi içindeki delikleri kapat
    t_temiz.append((time.perf_counter() - t0) * 1e3)
    for ad, z in [("ham", on), ("temiz", tz)]:
        nb, _, st, _ = cv2.connectedComponentsWithStats(z, connectivity=8)
        alan = st[1:, cv2.CC_STAT_AREA]
        istat[ad].append(nb - 1)
        istat[ad + "_kucuk"].append(int((alan < 50).sum()))
        istat[ad + "_px"].append(int((z > 0).sum()))
    if n == 400:
        ornek = (kare.copy(), m.copy(), on.copy(), tz.copy())
cap.release()
print(f"kare sayısı {n}; sayılan {n - 200} (ilk 200 ısınma); boyut {ornek[0].shape[1]}x{ornek[0].shape[0]}")
print(f"  {'':6s} {'bileşen/kare':>13s} {'<50 px bileşen/kare':>20s} {'ön plan px/kare':>16s}")
for ad in ["ham", "temiz"]:
    print(f"  {ad:6s} {np.mean(istat[ad]):13.1f} {np.mean(istat[ad + '_kucuk']):20.1f} "
          f"{np.mean(istat[ad + '_px']):16.0f}")
print(f"temizlik süresi (açma 3x3 + kapama 7x7, {len(t_temiz)} kare): medyan {np.median(t_temiz):.3f} ms, "
      f"p95 {np.percentile(t_temiz, 95):.3f} ms")

# ================================================================ 14. Evrişim katmanı
baslik("14. Sabit filtre ve evrişim katmanı (torch)")
x_t = torch.from_numpy(img[None, None].astype(np.float32))
w_t = torch.from_numpy(h5[None, None].astype(np.float32))
y_t = torch.nn.functional.conv2d(x_t, w_t, padding=2)[0, 0].numpy()
y_kor = cv2.filter2D(img.astype(np.float32), -1, h5.astype(np.float32), borderType=cv2.BORDER_CONSTANT)
y_kon = cv2.filter2D(img.astype(np.float32), -1, h5[::-1, ::-1].astype(np.float32).copy(),
                     borderType=cv2.BORDER_CONSTANT)
print(f"torch conv2d - filter2D (korelasyon, sıfır dolgu): göreli en büyük fark "
      f"{np.abs(y_t - y_kor).max() / np.abs(y_kor).max():.2e}")
print(f"torch conv2d - gerçek konvolüsyon: göreli en büyük fark "
      f"{np.abs(y_t - y_kon).max() / np.abs(y_kon).max():.2e}")

# ================================================================ Şekiller
# Şekil A: sınır modları
fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
kesit = (slice(0, 60), slice(-90, None))     # sağ üst köşe: aydınlık, sıfır dolgunun kararttığı görünür
ax[0].imshow(img8[kesit], cmap="gray", vmin=0, vmax=255); ax[0].set_title("girdi (sağ üst köşe, 60x90)", fontsize=9)
for a_, s in zip(ax[1:], ["sifir", "yansit101", "tekrar"]):
    a_.imshow(sonuc[s][kesit], cmap="gray", vmin=0, vmax=255)
    a_.set_title({"sifir": "sıfır dolgu", "yansit101": "yansıtma (REFLECT_101)", "tekrar": "tekrar (REPLICATE)"}[s]
                 + ", kutu 15x15", fontsize=9)
for a_ in ax:
    a_.axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0005_sinir_modlari.png", dpi=110); plt.close(fig)

# Şekil B: gürültü ve filtreler
fig, ax = plt.subplots(2, 5, figsize=(15, 6.4))
kesit = (slice(250, 370), slice(330, 490))
for r, (ad0, gir) in enumerate([("Gauss gürültü s=20", gauss_g), ("tuz-biber %5", tb)]):
    ax[r, 0].imshow(gir[kesit], cmap="gray", vmin=0, vmax=255)
    ax[r, 0].set_title(f"{ad0}\nPSNR {psnr(gir, temiz):.1f} dB", fontsize=9)
    for cc, ad in enumerate(["kutu 5x5", "Gauss s=1.5", "medyan 5x5", "bilateral d=9"]):
        z = filtreli[ad][r]
        ax[r, cc + 1].imshow(z[kesit], cmap="gray", vmin=0, vmax=255)
        ax[r, cc + 1].set_title(f"{ad}\nPSNR {psnr(z, temiz):.1f} dB", fontsize=9)
for a_ in ax.ravel():
    a_.axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0005_gurultu_filtreler.png", dpi=100); plt.close(fig)

# Şekil C: kenar profili ve süre
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
xs = np.arange(200)
for ad, p in profiller.items():
    if ad in ["gürültülü", "kutu 5x5", "Gauss s=1.5", "medyan 5x5", "bilateral d=9"]:
        ax[0].plot(xs[85:115], p[85:115], marker=".", label=ad)
ax[0].set_xlabel("sütun"); ax[0].set_ylabel("ortalama değer (160 satır)")
ax[0].set_title("Basamak kenarı: doğrusal filtre yayar, medyan ve bilateral korur", fontsize=9)
ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
for ad, et in [("dogrudan", "doğrudan k² (NumPy)"), ("ayrik", "ayrılabilir 2k (NumPy)"),
               ("integral", "integral görüntü (NumPy)"), ("blur", "cv2.blur")]:
    ax[1].plot(k_list, sureler[ad], marker="o", label=et)
ax[1].set_xscale("log"); ax[1].set_yscale("log")
ax[1].set_xticks(k_list); ax[1].set_xticklabels([str(k) for k in k_list]); ax[1].minorticks_off()
ax[1].set_xlabel("çekirdek boyu k"); ax[1].set_ylabel("medyan süre (ms)")
ax[1].set_title(f"Kutu filtresi süresi, {kucuk.shape[0]}x{kucuk.shape[1]} float64, tek iş parçacığı", fontsize=9)
ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, which="both")
fig.tight_layout(); fig.savefig(CIKTI / "0005_kenar_ve_sure.png", dpi=110); plt.close(fig)

# Şekil D: arka plan maskesi
kare, m, on, tz = ornek
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
ax[0].imshow(kare[..., ::-1]); ax[0].set_title("vtest.avi, kare 400", fontsize=9)
ax[1].imshow(m, cmap="gray"); ax[1].set_title("MOG2 çıktısı (gri: gölge)", fontsize=9)
ax[2].imshow(on, cmap="gray"); ax[2].set_title("ön plan (gölge atıldı)", fontsize=9)
ax[3].imshow(tz, cmap="gray"); ax[3].set_title("açma 3x3 + kapama 7x7", fontsize=9)
for a_ in ax:
    a_.axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0005_arka_plan.png", dpi=100); plt.close(fig)

print("\nPNG:", ", ".join(p.name for p in sorted(CIKTI.glob("0005_*.png"))))
```

Gerçek çıktı (bu makinede çalıştırıldı):

```
=== 1. Elle örnek: 4x4 görüntü, 3x3 köşegen çekirdek ===
f =
 [[1. 2. 0. 1.]
 [3. 1. 2. 0.]
 [0. 2. 1. 3.]
 [1. 0. 2. 1.]]
h =
 [[1. 0. 0.]
 [0. 2. 0.]
 [0. 0. 3.]]
çevrilmiş h =
 [[3. 0. 0.]
 [0. 2. 0.]
 [0. 0. 1.]]
korelasyon (sıfır dolgu) =
 [[ 5. 10.  0.  2.]
 [12.  6. 15.  0.]
 [ 0. 13.  6.  8.]
 [ 2.  0.  6.  3.]]
konvolüsyon (sıfır dolgu) =
 [[ 3.  6.  0.  2.]
 [ 8.  6. 13.  0.]
 [ 0. 15.  6. 12.]
 [ 2.  0. 10.  5.]]
(1,2) pikselinde: korelasyon 15.0 , konvolüsyon 13.0
cv2.filter2D(h) - korelasyon: en büyük fark 0.0
cv2.filter2D(çevrilmiş h) - konvolüsyon: en büyük fark 0.0
cv2.filter2D(h) - konvolüsyon: en büyük fark 4.0 (filter2D konvolüsyon yapmaz)
dürtünün korelasyonu (orta 3x3):
 [[3. 0. 0.]
 [0. 2. 0.]
 [0. 0. 1.]]
dürtünün konvolüsyonu (orta 3x3):
 [[1. 0. 0.]
 [0. 2. 0.]
 [0. 0. 3.]]
(0,1) pikselinde korelasyon, sınır moduna göre:
  sifir      f(-1,0)=0  g(0,1)=10  cv2=10
  yansit101  f(-1,0)=3  g(0,1)=13  cv2=13
  tekrar     f(-1,0)=1  g(0,1)=11  cv2=11

=== 2. Doğrusallık ve kaydırmaya değişmezlik ===
doğrusallık: en büyük |h*(a f0 + b f1) - (a h*f0 + b h*f1)| = 1.24e-14
kaydırma (dairesel sınır): en büyük fark = 0.00e+00
kaydırma (yansıtma sınırı): tüm görüntüde en büyük fark = 4.289; kenardan 8 piksel içeride = 0.00e+00

=== 3. NumPy 2B konvolüsyon: döngülü, vektörleştirilmiş, cv2.filter2D ===
building.jpg gri: (600, 868)
64x64, 5x5: döngülü - vektör en büyük fark 6.82e-13; vektör - cv2.filter2D(çevrilmiş) 0.00e+00
süre 64x64 döngülü:  medyan    33.31 ms  p95    34.64 ms
süre 64x64 vektör:   medyan    0.139 ms  p95    0.191 ms
süre 64x64 filter2D: medyan    0.022 ms  p95    0.023 ms
tam görüntü (600, 868): vektör - filter2D en büyük fark 0.00e+00
15x15 çekirdek: vektör - filter2D en büyük fark 1.18e-11 (çıktı ölçeği 6334)

=== 4. Sınır işleme: 15x15 kutu, sabit 100 görüntü ===
  sifir      köşe  28.444  kenar ortası  53.333  merkez 100.000
  yansit101  köşe 100.000  kenar ortası 100.000  merkez 100.000
  tekrar     köşe 100.000  kenar ortası 100.000  merkez 100.000
  kuram (sıfır): köşe 100*64/225 = 28.444 ; kenar 100*120/225 = 53.333
  building sifir   - yansıt101: ilk 7 satır/sütunda en büyük fark  160.3; 7 piksel içeride 2.27e-13
  building tekrar  - yansıt101: ilk 7 satır/sütunda en büyük fark   51.6; 7 piksel içeride 1.99e-13

=== 5. Kutu filtresi ve integral görüntü ===
f =
 [[ 1.  2.  3.  4.]
 [ 5.  6.  7.  8.]
 [ 9. 10. 11. 12.]
 [13. 14. 15. 16.]]
integral (başa sıfır satır/sütun) =
 [[  0.   0.   0.   0.   0.]
 [  0.   1.   3.   6.  10.]
 [  0.   6.  14.  24.  36.]
 [  0.  15.  33.  54.  78.]
 [  0.  28.  60.  96. 136.]]
cv2.integral aynı mı: True
satır 1-2, sütun 1-3 toplamı: integralden 54, doğrudan 54
k= 3: integral - cv2.blur en büyük fark 2.84e-14
k=15: integral - cv2.blur en büyük fark 2.84e-14
k=63: integral - cv2.blur en büyük fark 2.84e-14
süre (300x434, float64, tek iş parçacığı; ısınma 2, 20 tekrar, medyan ms):
   k   doğrudan k^2   ayrılabilir 2k   integral   cv2.blur
   3         0.89           1.70        2.05      0.112
   7         3.25           2.65        2.54      0.201
  15        13.04           5.46        2.61      0.141
  31        56.27          11.01        2.25      0.173
  63       236.45          20.91        2.79      0.182

=== 6. Gauss çekirdeği ===
k=5, sigma=1.0: kendi - getGaussianKernel en büyük fark 5.55e-17
k=7, sigma=1.5: kendi - getGaussianKernel en büyük fark 2.78e-17
k=9, sigma=2.0: kendi - getGaussianKernel en büyük fark 2.78e-17
k=5, sigma=1: [0.0545 0.2442 0.4026 0.2442 0.0545]
sigma<=0, k=3: formül sigma=0.80; OpenCV [0.25 0.5  0.25]; formülle örnekleme farkı 0.0220
sigma<=0, k=5: formül sigma=1.10; OpenCV [0.0625 0.25   0.375  0.25   0.0625]; formülle örnekleme farkı 0.0083
sigma<=0, k=7: formül sigma=1.40; OpenCV [0.0312 0.1094 0.2188 0.2812 0.2188 0.1094 0.0312]; formülle örnekleme farkı 0.0068
sigma<=0, k=9: formül sigma=1.70; OpenCV [0.0156 0.0508 0.1172 0.1992 0.2344 0.1992 0.1172 0.0508 0.0156]; formülle örnekleme farkı 0.0020
1B Gauss kütlesi |x| <= 3 sigma: 0.99730 ; dışarıda kalan: 0.00270
2B kare pencere [-3s,3s]^2 kütlesi: 0.99461
  pencere +-1 sigma: 1B kütle 0.68269
  pencere +-2 sigma: 1B kütle 0.95450
  pencere +-3 sigma: 1B kütle 0.99730
  pencere +-4 sigma: 1B kütle 0.99994
GaussianBlur(ksize=(0,0)): hangi açık k aynı çıktıyı veriyor?
  sigma=0.8: float32 eşleşen [7], kural round(8s+1)|1 = 7; uint8 eşleşen k >= 5 (hepsi aynı), kural round(6s+1)|1 = 7 listede: True
  sigma=1.0: float32 eşleşen [9], kural round(8s+1)|1 = 9; uint8 eşleşen k >= 7 (hepsi aynı), kural round(6s+1)|1 = 7 listede: True
  sigma=1.5: float32 eşleşen [13], kural round(8s+1)|1 = 13; uint8 eşleşen k >= 9 (hepsi aynı), kural round(6s+1)|1 = 11 listede: True
  sigma=2.0: float32 eşleşen [17], kural round(8s+1)|1 = 17; uint8 eşleşen k >= 13 (hepsi aynı), kural round(6s+1)|1 = 13 listede: True
  sigma=3.3: float32 eşleşen [27], kural round(8s+1)|1 = 27; uint8 eşleşen k >= 21 (hepsi aynı), kural round(6s+1)|1 = 21 listede: True

=== 7. Ayrılabilir çekirdek ===
9x9 Gauss tekil değerleri (ilk 3): [0.1889 0.     0.    ]
sqrt(s0) u0 ile g farkı: 1.04e-16 (işaret serbest)
9x9 disk tekil değerleri (ilk 4): [6.5823 1.6498 1.248  1.1806] ; rütbe 4
ayrılabilir - 2B: en büyük fark 2.84e-13
piksel başına çarpma: k^2 ve 2k
  k= 3:    9 /   6  oran   1.5
  k= 5:   25 /  10  oran   2.5
  k= 9:   81 /  18  oran   4.5
  k=15:  225 /  30  oran   7.5
  k=31:  961 /  62  oran  15.5
float32 GaussianBlur(9x9, 1.5) - NumPy ayrılabilir: en büyük fark 5.80e-05
uint8 GaussianBlur - round(NumPy): en büyük fark 1 DN; farklı piksel oranı 1.94%
sepFilter2D - NumPy ayrılabilir (float32): 5.80e-05

=== 8. İki Gauss'un konvolüsyonu ===
ayrık varyans: G1 4.000000, G2 9.000000, G1*G2 13.000000, toplam 13.000000
sqrt(4+9) = 3.6056; G1*G2 - G(sqrt 13) en büyük fark 2.78e-17 (tepe 0.1106)
building: blur(2) sonra blur(3) - blur(sqrt 13): içeride en büyük fark 0.007 DN

=== 9. Gürültü modelleri ve filtreler (building.jpg gri, PSNR dB) ===
tuz-biber piksel oranı: 4.98% (seçilen %5; bir kısmı zaten 0/255)
  filtre            Gauss s=20  tuz-biber
  (filtresiz)            22.66      17.46
  kutu 5x5               26.89      25.37
  Gauss s=1.5            27.38      25.77
  medyan 3x3             28.53      35.19
  medyan 5x5             28.12      30.19
  bilateral d=9          28.77      17.92
  (temiz, Gauss)         28.21  <- filtrenin temiz görüntüye verdiği kayıp

=== 10. Kenar korunumu: gürültülü basamak 50 -> 200, sigma 10 ===
  filtre            kenar %10-90 (px)  düz bölge std
  (gürültülü)                    0.80           9.88
  kutu 5x5                       4.01           1.99
  Gauss s=1.5                    3.97           1.87
  medyan 3x3                     0.87           3.98
  medyan 5x5                     0.91           2.48
  bilateral d=9                  0.82           1.53

=== 11. Bilateral filtre: NumPy (SZ 3.34-3.37) ve cv2.bilateralFilter ===
128x128, d=9, sigma_r=50, sigma_d=3: en büyük fark 1 DN; farklı piksel 0.01%; ortalama |fark| 0.249
sigma_r=1e6: bilateral - aynı pencereli Gauss en büyük fark 3.46e-07
basamak (50|200), sigma_d=3, sigma_r=50: sağ komşu ağırlığı tanım 0.9460 x değer 0.0111 = 0.01051

=== 12. Morfoloji ===
B =
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 1 1 1 1 0 0 0 0 0
  0 0 1 0 1 1 0 0 0 0 0
  0 0 1 1 1 1 0 0 0 0 0
  0 0 1 1 1 1 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 1 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
c = B (x) s, 3x3 sayım (SZ 3.42), sıfır dolgu; satır 1-6, sütun 1-6:
  1 2 3 3 2 1
  2 3 5 5 4 2
  3 5 8 8 6 3
  3 5 8 8 6 3
  2 4 6 6 4 2
  1 2 3 3 2 1
aşındırma =
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
genişletme =
  0 0 0 0 0 0 0 0 0 0 0
  0 1 1 1 1 1 1 0 0 0 0
  0 1 1 1 1 1 1 0 0 0 0
  0 1 1 1 1 1 1 0 0 0 0
  0 1 1 1 1 1 1 0 0 0 0
  0 1 1 1 1 1 1 0 0 0 0
  0 1 1 1 1 1 1 0 0 0 0
  0 0 0 0 0 0 0 1 1 1 0
  0 0 0 0 0 0 0 1 1 1 0
  0 0 0 0 0 0 0 1 1 1 0
  0 0 0 0 0 0 0 0 0 0 0
açma =
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
kapama =
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 1 1 1 1 0 0 0 0 0
  0 0 1 1 1 1 0 0 0 0 0
  0 0 1 1 1 1 0 0 0 0 0
  0 0 1 1 1 1 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 1 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
önce kapama sonra açma =
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 1 1 1 1 0 0 0 0 0
  0 0 1 1 1 1 0 0 0 0 0
  0 0 1 1 1 1 0 0 0 0 0
  0 0 1 1 1 1 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
  0 0 0 0 0 0 0 0 0 0 0
önce açma sonra kapama: 1 sayısı 0
cv2 ile aynı mı (elle örnek): True True True
building>128, 3x3 kare: erode True, dilate True, open True, close True (birebir eşit mi)
building>128, 5x5 elips: erode True, dilate True, open True, close True (birebir eşit mi)
ikilik erode(b) = 1 - dilate(1-b), iç bölgede: True
gri aşındırma = 3x3 en küçük değer: True

=== 13. Sabit kamerada arka plan çıkarma (vtest.avi) ve morfolojik temizlik ===
kare sayısı 795; sayılan 595 (ilk 200 ısınma); boyut 768x576
          bileşen/kare  <50 px bileşen/kare  ön plan px/kare
  ham            274.4                267.5             9315
  temiz           13.9                  8.0             8931
temizlik süresi (açma 3x3 + kapama 7x7, 595 kare): medyan 0.443 ms, p95 0.654 ms

=== 14. Sabit filtre ve evrişim katmanı (torch) ===
torch conv2d - filter2D (korelasyon, sıfır dolgu): göreli en büyük fark 2.76e-07
torch conv2d - gerçek konvolüsyon: göreli en büyük fark 1.11e+00

PNG: 0005_arka_plan.png, 0005_gurultu_filtreler.png, 0005_kenar_ve_sure.png, 0005_sinir_modlari.png
```

**Çıktıyı okuma.**

- **1. bölüm:** `filter2D(h)` korelasyonla fark 0; konvolüsyonla fark 4. Çevrilmiş çekirdekle konvolüsyona fark 0. Dürtünün korelasyonu çekirdeği döndürür. Sınır pikseli üç dolguda 10, 13, 11; OpenCV aynı.
- **2. bölüm:** doğrusallık hatası 10⁻¹⁴ (kayan nokta). Kaydırma dairesel sınırda tam; yansıtmada yalnız kenar şeridinde bozulur (4,289), içeride 0.
- **3. bölüm (eşik: fark ≤ 10⁻⁹ göreli):** döngülü ile vektör farkı 6,8×10⁻¹³; vektör ile `filter2D` 5×5'te 0. 15×15'te OpenCV DFT yoluna geçer; fark 1,2×10⁻¹¹, çıktı ölçeği 6334: göreli 2×10⁻¹⁵. Süre: döngülü 33,3 ms, vektör 0,14 ms, `filter2D` 0,022 ms. Python piksel döngüsü 240 kat, NumPy ise OpenCV'den 6 kat yavaş.
- **4. bölüm:** sıfır dolgu köşede 28,444, kenarda 53,333 (kuramla aynı). Fark yalnız ilk 7 satır/sütunda.
- **5. bölüm:** integral ile `cv2.blur` farkı her *k*'da 2,8×10⁻¹⁴. Süre tablosu: doğrudan yol *k*² ile büyür (3'ten 63'e 0,89 → 236,5 ms, 266 kat; *k*² oranı 441); ayrılabilir yol *k* ile (1,70 → 20,91 ms); integral sabit kalır (2,1-2,8 ms). *k* = 3'te doğrudan yol en hızlısıdır: integralin sabit maliyeti küçük pencerede kazanmaz. `cv2.blur` her *k*'da 0,11-0,20 ms: OpenCV kutu filtresini kayan toplamla yapar, o da *k*'dan bağımsızdır.
- **6. bölüm:** kendi Gauss'umuz ile `getGaussianKernel` farkı 10⁻¹⁷. `float32`'de boy round(8*σ* + 1), `uint8`'de round(6*σ* + 1) ile tutarlı. *σ* = 0 iken küçük *k*'da sabit tablo.
- **7. bölüm (eşik: `uint8`'de en çok 1 DN, `float32`'de ≤ 10⁻⁴):** ayrılabilir ile 2B farkı 2,8×10⁻¹³. `float32` `GaussianBlur` ile fark 5,8×10⁻⁵ (`float32` birikimi). `uint8` `GaussianBlur` ile en çok 1 DN, piksellerin %1,94'ünde: OpenCV 8 bitte sabit noktalı (fixed-point) aritmetik kullanır; yuvarlama farkıdır.
- **8. bölüm:** varyanslar 4 + 9 = 13 tam; `G_(σ=2)*G_(σ=3)` ile `G_(√(13))` farkı 3×10⁻¹⁷.
- **9-10. bölüm:** Gauss gürültüde bilateral (28,77 dB) ve medyan 3×3 (28,53) en iyisi; tuz-biberde medyan 3×3 (35,19) açık ara önde, bilateral başarısız (17,92). Basamakta kutu ve Gauss kenarı 4 piksele yayar; medyan ve bilateral 0,8-0,9 pikselde tutar. Gauss'un düz bölge std'si 1,87 (kuram 1,88).
- **11. bölüm (eşik: en çok 1 DN):** NumPy bilateral ile OpenCV en çok 1 DN farklı.
- **12-13. bölüm:** morfolojik işlemler OpenCV ile birebir eşit. Maske temizliği bileşen sayısını 20 kat azaltır, ön plan pikselinin %96'sını korur.
- **14. bölüm:** `torch` `conv2d` korelasyonla aynı (göreli 2,8×10⁻⁷, `float32`); gerçek konvolüsyondan tamamen farklı (göreli 1,11).

![Sağ üst köşede 15x15 kutu filtresi: sıfır dolgu, yansıtma ve tekrar](gorsel/k1-sek-04.png)

*Şekil 4. `building.jpg`'nin sağ üst köşesi (60×90), 15×15 kutu filtresi. Sıfır dolgu üst ve sağ kenarda 7 piksel genişliğinde koyu bir çerçeve üretir. Yansıtma ve tekrar kenarı doğal bırakır; aralarındaki fark gözle zor görülür.*

![Gauss ve tuz-biber gürültüsünde kutu, Gauss, medyan ve çift taraflı filtre](gorsel/k1-sek-05.png)

*Şekil 5. Üst sıra Gauss gürültüsü (*σ*ₙ = 20), alt sıra %5 tuz-biber. Kutu ve Gauss her iki gürültüyü yayar; tuz-biber noktaları kare lekelere döner. Medyan tuz-biberi tümüyle siler. Bilateral Gauss gürültüsünde en iyisidir, tuz-biberde hiçbir şey yapmaz: bozuk piksel komşularından çok farklıdır, komşuların ağırlığı sıfıra iner.*

![Basamak kenarı profili ve kutu filtresinin çekirdek boyuna göre süresi](gorsel/k1-sek-06.png)

*Şekil 6. Solda gürültülü basamağın ortalama satır profili: kutu ve Gauss kenarı 97-102. sütunlara yayar; medyan ve bilateral basamağı 99-100 arasında tutar. Sağda kutu filtresinin süresi (log-log): doğrudan yol eğimi 2 (*k*²), ayrılabilir yol eğimi 1 (*k*), integral görüntü ve `cv2.blur` yatay (*k*'dan bağımsız).*

![vtest.avi karesinde MOG2 maskesi ve morfolojik temizlik](gorsel/k1-sek-07.png)

*Şekil 7. `vtest.avi`, kare 400. MOG2 çıktısında gri bölgeler gölgedir; dağınık noktalar gürültüdür. Üstteki ince, yay biçimli çizgi sahnedeki ince bir nesnenin hareketidir (büyük olasılıkla bir kablo; görüntüde seçilmiyor). Gölge atıldıktan sonra açma (3×3) noktaları siler, kapama (7×7) kişi siluetlerini bütünler. İnce çizgi de açmada silinir: genişliği yapı elemanından küçüktür.*

### Sık yapılan hatalar

**Hata 1: filter2D'yi konvolüsyon sanmak.** Belirti: simetrik olmayan bir çekirdek (türev, hareket bulanıklığı, eşleme şablonu) beklenenin ayna görüntüsünü verir; türevin işareti ters çıkar; nesne yanlış yöne kayar. Neden: `cv2.filter2D` ve `torch` `conv2d` korelasyon yapar (Bölüm 2). Düzeltme: gerçek konvolüsyon için `h[::-1, ::-1].copy()` ver. Emin değilsen dürtüyle dene (Elle örnek, Adım 3).

**Hata 2: Normalleştirilmemiş çekirdek.** Belirti: bulanıklaştırınca görüntü parlar ya da kararır; `uint8`'de 255'te doyar. Neden: düzgünleştirme çekirdeğinin toplamı 1 değildir (örneğin `np.ones((5,5))`). Düzeltme: bölerek normalleştir (`/ h.sum()`); türev çekirdeğinde toplam 0 olmalıdır. Kendi Gauss'unda örneklemeden sonra yeniden normalleştir (Bölüm 6).

**Hata 3: Sınır kuralını karıştırmak.** Belirti: NumPy sürümün OpenCV ile içeride aynı, kenarda farklı çıkar; kenarda koyu çerçeve görünür. Neden: OpenCV varsayılanı `BORDER_REFLECT_101`'dir ve NumPy'da `mode="reflect"`'e karşılık gelir; `mode="symmetric"` ise `BORDER_REFLECT`'tir. `scipy.ndimage`'in `mode="reflect"`'i de kenar pikselini tekrar eder; adlar kütüphaneler arasında tutarsızdır. Düzeltme: sınırı açıkça ver; karşılaştırmayı önce iç bölgede, sonra sınırda yap (kod 4. bölüm).

**Hata 4: Gauss'ta σ ile çekirdek boyunu bağımsız seçmek.** Belirti: `GaussianBlur(img, (3, 3), 5)` beklenen bulanıklığı vermez, kutu filtresine benzer; ya da `(31, 31), 1` gereksiz yavaştır. Neden: *k* = 3 pencere *σ* = 5'in ancak ±0,2*σ*'sını kapsar; ağırlıklar neredeyse eşittir. Düzeltme: *k* ≈ 6*σ* (tek sayı), ya da `ksize=(0, 0)` verip boyu OpenCV'ye bırak. *σ* = 0 verme: küçük *k*'da sabit tablo devreye girer (Bölüm 6).

**Hata 5: İntegral görüntüde taşma ve duyarlık kaybı.** Belirti: büyük karede sağ alt pencerelerin ortalaması saçma (negatif ya da çok büyük) çıkar; `float32` integralde küçük pencerede ortalama birkaç DN sapar. Neden: toplam 255 *HW*'ye kadar büyür; 4K `uint8`'de `int32` sınırına 3,2×10⁷ kalır, kare toplamı kesin taşar. `float32`'nin 24 bitlik anlamlı kısmı 10⁹ düzeyinde 64'lük adımlarla sayar; dört büyük sayının farkı küçük bir pencere toplamını bozar. Düzeltme: `cv2.integral(..., sdepth=cv2.CV_64F)` ya da `int64`; kare toplamı için her zaman `float64`.

**Hata 6: Tuz-biber gürültüsüne Gauss ya da bilateral uygulamak.** Belirti: noktalar silinmez, bulanık lekelere döner; bilateral hiç etki etmez. Neden: doğrusal filtre aykırı değeri yayar; bilateral, komşudan çok farklı pikseli "kenar" sayıp korur (Bölüm 11). Düzeltme: önce medyan (3×3 çoğu zaman yeter); kalan Gauss gürültüsü için sonra bilateral ya da Gauss (kod 9. bölüm: medyan 35,19 dB, bilateral 17,92 dB).

**Hata 7: Morfolojide sıra ve yapı elemanı boyu.** Belirti: temizlikten sonra küçük ya da delikli nesneler (uzaktaki kişi) tümüyle kaybolur; ya da yan yana iki kişi tek bileşen olur. Neden: açma, yapı elemanından ince her parçayı siler; delikli nesnede önce açma nesneyi yok eder (Elle örnek, Adım 6). Büyük kapama yakın nesneleri birleştirir. Düzeltme: elemanı en küçük ilgili nesne ve en dar ara boşluktan seç; sırayı veriye göre belirle; temizlikten sonra ön plan piksel kaybını ölç (kodda %4).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir kütüphanenin "convolution" işlevinin gerçekten konvolüsyon mu, yoksa korelasyon mu yaptığını en kısa yoldan nasıl anlarsın?

a) Simetrik bir Gauss çekirdeği uygular, sonucu elle hesapla karşılaştırırım

b) Ortasında tek 1 olan dürtü görüntüsüne simetrik olmayan bir çekirdek uygularım; çıkış çekirdeğin kendisiyse konvolüsyon, 180° döndürülmüşüyse korelasyondur

c) Sabit bir görüntü veririm; çıkış değişmezse konvolüsyondur

d) Belgedeki işlev adına bakarım; adı "convolution" ise konvolüsyondur

**Soru 2.** Her yerde 100 olan görüntüye sıfır dolguyla 9×9 kutu filtresi uygulanıyor. Köşe pikselinin değeri nedir?

a) 100

b) 50

c) 11,1

d) 30,9

**Soru 3.** Görüntü önce *σ* = 3, sonra *σ* = 4 Gauss ile bulanıklaştırılıyor. Tek adımda aynı sonucu hangi *σ* verir?

a) 7

b) 3,5

c) 5

d) 12

**Soru 4.** 21×21 Gauss filtresini ayrılabilir uygularsan piksel başına kaç çarpma yaparsın ve kazanç kaç kattır?

a) 42 çarpma; 10,5 kat

b) 21 çarpma; 21 kat

c) 441 çarpma; kazanç yok

d) 4 okuma; 110 kat

**Soru 5.** Sabit bir IP kameranın ön plan maskesinde çok sayıda 1-2 piksellik leke var ve yürüyen kişilerin gövdesinde küçük delikler açılıyor. Hangi hat uygundur?

a) Büyük (9×9) aşındırma, sonra hiçbir şey

b) Küçük yapı elemanıyla açma (lekeleri siler), sonra biraz daha büyük elemanla kapama (delikleri kapatır)

c) Yalnız genişletme; lekeler ve delikler birlikte kaybolur

d) 5×5 Gauss bulanıklığı, sonra 128 eşiği; morfoloji gereksizdir

### Kendin yap

1. **Yansıtma ile kutu filtresinin sınırda ağırlıkları.** 1B sinyal *f* = (*a*, *b*, *c*, *d*, *e*), 3 uzunluklu kutu filtresi (1/3, 1/3, 1/3). `BORDER_REFLECT_101` ile ilk pikselin çıkışını yaz. Bu çıkış, girdinin hangi ağırlıklarla toplamıdır? Bunu *g* = *Hf* matris biçiminde ilk satır olarak yaz ve satır toplamının 1 olduğunu göster. Sıfır dolguda ilk satırın toplamı kaçtır? **Cevap:**  REFLECT\_101'de *f*(−1) = *f*(1) = *b*. Çıkış *g*(0) = (*b* + *a* + *b*)/3 = *a*/3 + 2*b*/3. *H*'nin ilk satırı (1/3, 2/3, 0, 0, 0); toplam 1: sabit sinyal korunur. İçerideki satırlar (…, 1/3, 1/3, 1/3, …)'tür; sınır satırı farklıdır, bu yüzden *H* sınırda Toeplitz değildir ve kaydırmaya değişmezlik bozulur (Bölüm 3). Sıfır dolguda ilk satır (1/3, 1/3, 0, 0, 0), toplam 2/3: sınır %33 kararır. Denetim: `cv2.filter2D(np.array([[1., 2, 3, 4, 5]]), -1, np.ones((1, 3)) / 3)` ilk değer 1/3 + 4/3 = 5/3 = 1,667 vermeli.
2. **Kutu filtresini art arda uygulamak.** 1B kutu filtresi **1**/*k*'yı (uzunluk *k*) bir sinyale *n* kez art arda uyguluyorsun. Eşdeğer çekirdeğin varyansı nedir? *σ* = 3 bir Gauss'a yaklaşmak için *k* = 5 kutuyu kaç kez uygulamalısın? Kodla dene ve `cv2.GaussianBlur` ile en büyük farkı ölç. **Cevap:**  Kutu, {−*r*, …, *r*} üzerinde düzgün dağılımdır; varyansı (1/*k*) Σₓ₌₋ᵣʳ *x*² = ((*k*² − 1))/12. *k* = 5: 24/12 = 2. Bölüm 8'in olasılık bakışıyla *n* konvolüsyonun varyansı *n*(*k*² − 1)/12. *σ*² = 9 için 2*n* = 9 ⇒ *n* = 4,5; 4 kez (*σ* = 2,83) ya da 5 kez (*σ* = 3,16). Merkezi limit teoremi gereği çekirdek Gauss'a yaklaşır (SZ §3.2.2: art arda kutu ile yaklaşık Gauss, Wells 1986). İntegral görüntüyle her kutu *O*(1) olduğundan büyük *σ*'da bu yol hızlıdır. Kod iskeleti: `z = img.astype(np.float64); for _ in range(4): z = cv2.blur(z, (5, 5))`; sonra `np.abs(z - cv2.GaussianBlur(img.astype(np.float64), (0, 0), np.sqrt(8)))[20:-20, 20:-20]`. `building.jpg`'de ölçüldü: 4 kezde (*σ* = √8) en büyük fark 3,29 DN, ortalama 0,26 DN; 5 kezde (*σ* = √(10)) 2,55 ve 0,22 DN. Kutu sayısı arttıkça fark küçülür. 2B kutu ayrılabilir olduğundan her eksende aynı hesap geçerlidir.
3. **Gece kamerasında filtre seçimi.** Gece IR modunda bir kameranın görüntüsünde düz duvarda gürültü std'si 12 DN; kapı kenarlarının kontrastı 80-120 DN; ayrıca birkaç ölü piksel (hep 255) var. Bilateral filtrenin *σ*ᵣ'sini kuramla nasıl seçersin? Ölü pikseller bilateral için neden sorundur? Sonra deneyle karar ver: `building.jpg`'ye 𝒩(0, 12²) gürültü ekle, 200 rastgele pikseli 255 yap (`default_rng(1)`). `bilateralFilter(d=5, sigmaSpace=1.5)` ile *σ*ᵣ ∈ {15, 25, 35} için dört hattın PSNR'sini ölç: yalnız medyan 3×3, yalnız bilateral, medyan → bilateral, bilateral → medyan. **Cevap:**  **Kuram.** İki gürültülü pikselin farkının std'si √2·12 = 17 DN; farkların %95'i ±34 içinde. *σ*ᵣ = 25 seçersen 17 DN'lik fark *e*^(−17²/(2·25²)) = 0,79 ağırlık alır (düzgünleşir); 100 DN'lik kenar farkı `e^(−100^2/1250) = 0,0003` alır (korunur). Ölü piksel komşusundan ≈ 200 DN farklıdır: komşuların ağırlığı sıfıra iner, bilateral ölü pikseli olduğu gibi bırakır (Bölüm 11). Hatta medyan bulunmalıdır. **Deney (bu makinede ölçüldü, PSNR dB).** Filtresiz 26,61; yalnız medyan 31,54. *σ*ᵣ = 15: yalnız bilateral 29,64; medyan → bilateral 31,86; bilateral → medyan 31,96. *σ*ᵣ = 25: 31,26; 31,67; 32,18. *σ*ᵣ = 35: 31,86; 31,48; 32,16. Daha büyük pencerede (`d=9, sigmaSpace=3`) *σ*ᵣ = 25 ve 35'te bilateral içeren hatlar 0,6-1,7 dB düşer: dokulu cephe fazla düzleşir. *σ*ᵣ = 15'te fark küçüktür (−0,4 ile +0,2 dB). **Okuma.** (1) Medyansız her hat ölü pikseli taşır. (2) Bu görüntüde en iyisi bilateral → medyan, *σ*ᵣ = 25-35: bilateral Gauss gürültüsünü azaltır, ölü pikseli dokunmadan bırakır; son medyan onu siler. İki sıra arasındaki fark 0,1-0,7 dB'dir. (3) Farklar 1 dB'den küçüktür; sıra sezgiyle değil, ölçümle seçilir. Gerçek kamerada ölü pikseller sabittir: haritası bir kez çıkarılır ve yalnız o piksellere komşu medyanı yazılır; hatta tam görüntü medyanına gerek kalmaz.

**Medium yazısı fikri.** Başlık: "Aynı çekirdek, üç farklı sonuç: `filter2D`, konvolüsyon ve PyTorch'un `conv2d`'si". Üç şekil: (1) Şekil 1'deki 15 ve 13; (2) Şekil 6'daki süre grafiği ve "*k*², 2*k*, *O*(1)" özeti; (3) Şekil 5'teki tuz-biber satırı: medyan siler, bilateral göremez.

## Konu 2: Görüntü gradyanı, kenar ve köşe tespiti

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0005).** `cv2.filter2D` ile [−1, 0, 1] çekirdeğini bir satıra uygularsan *x* pikselinde hangi sayı çıkar? Aynı sonucu konvolüsyonla almak için çekirdek ne olmalı?

**Soru 2 (Ders 0005).** *K* = *v* *h*ᵀ biçiminde yazılan *k*×*k* bir çekirdek kaç çarpmayla uygulanır? İki Gauss'un konvolüsyonu nedir?

**Soru 3.** Soru 3 ([Aşama 1, Ders 0002](../../asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html)): *A* simetrik 2×2 bir matris. Birim vektör *v* için *v*ᵀ*Av*'nin en büyük ve en küçük değeri nedir?

### Neden gerekli

Bir görüntüde bilgi, parlaklığın değiştiği yerdedir. Düz bir duvar ya da gökyüzü az şey söyler. Değişimi ölçen araç türevdir: görüntü gradyanı (image gradient). Bu ders üç yapı taşını kurar:

- **Kenar (edge).** Parlaklığın tek yönde hızla değiştiği çizgi. Şerit, kapı kasası, nesne sınırı. Kenar haritası kontur bulmaya, doğru bulmaya (Hough) ve ölçüm kurallarına girdi olur.
- **Köşe (corner).** Parlaklığın iki ayrı yönde değiştiği nokta. Bir köşe iki karede güvenle eşlenir. Görüntü hizalama, homografi (Ders 0012), kalibrasyon (Ders 0013), optik akış (Ders 0021) ve SLAM köşeyle başlar.
- **Hız.** Sabit bir IP kamerası saniyede 25 kare üretir; kare bütçesi 40 ms'dir. FAST köşe dedektörü 768×576 bir karede yarım milisaniyede çalışır (kod 9. bölüm). Hangi dedektörün bütçeye sığdığını sayıyla bilmek gerekir.

Ayrıca öğrenilmiş modellerin ilk evrişim katmanları çoğu zaman kenar ve köşe dedektörüne benzer süzgeçler öğrenir (ayrıntı Aşama 5, Ders 0001). Burada süzgeçleri elle türetiyoruz. Bu derste kamera karesi yerine OpenCV örnek görüntüleri kullanılır: `building.jpg` ve `vtest.avi` videosunun ilk karesi. Doğrulamada sentetik veri tercih edilir; gerçek değeri biliriz.

### Sezgi

Gri görüntüyü bir yükseklik haritası gibi düşün (SZ §4.2.1). Parlak piksel tepe, koyu piksel çukurdur. Gradyan her noktada en dik yokuş yukarı yönü gösterir. Uzunluğu yokuşun dikliğidir. Kenar, dik bir yamaçtır. Kenarın kendisi yamaca diktir; gradyan kenara dik, kenar boyunca sıfıra yakındır.

Köşeyi anlamak için küçük bir pencere al ve onu biraz kaydır. Pencerenin içeriği ne kadar değişir? Şekil 1 üç durumu gösterir. Düz bölgede hiçbir kaydırma bir şey değiştirmez. Kenarda kenar boyunca kaydırma da bir şey değiştirmez; yalnız kenara dik kaydırma fark yaratır. Buna açıklık problemi (aperture problem) denir (SZ Şekil 4.4). Köşede her yöndeki kaydırma içeriği değiştirir. Bu yüzden köşenin yeri iki karede tek anlamlı bulunur. Bölüm 7, bu "kaydırınca ne kadar değişir" sorusunu bir 2×2 matrise çevirir.

![Düz bölge, kenar ve köşede pencere kaydırması](gorsel/k2-sek-01.png)

*Şekil 1. Siyah kare: pencere. Kesik çizgili kareler: kaydırılmış pencere. Düz bölgede (solda) kaydırma içeriği değiştirmez. Kenarda (ortada) kenar boyunca kaydırma (yeşil) aynı içeriği verir, kenara dik kaydırma (turuncu) farklı içerik verir. Köşede (sağda) her kaydırma içeriği değiştirir. *E*: kaydırma öncesi ve sonrası kare fark toplamı; *λ*₁, *λ*₂: Bölüm 8'deki özdeğerler.*

Türev gürültüyü büyütür. Komşu iki piksel arasındaki rastgele fark, yavaş değişen bir sinyalin farkından büyük olabilir. Çözüm: önce düzgünleştir, sonra türev al. Sobel, Scharr ve Gauss'un türevi bu iki işi tek çekirdekte yapar. Düzgünleştirmenin ölçeği *σ* bir ödünleşim getirir: büyük *σ* gürültüyü bastırır, yakın kenarları birbirine karıştırır.

### Matematik: adım adım

**Gösterim.** *I*(*x*, *y*) gri görüntüdür. *x* sütun indisi (sağa artar), *y* satır indisi (aşağı artar). *I*ₓ = ∂*I*/∂*x*, `I_y = ∂I/∂y`. Gradyan `∇I = (I_x, I_y)^T`. `g_σ (x) = (1/√(2π)σ)e^(−x^2/(2σ^2))` 1B Gauss, `G_σ (x, y) = g_σ (x)g_σ (y)` 2B Gauss (SZ (3.24)). *σ*ₙ gürültünün standart sapmasıdır. Yapı tensörü *M*, özdeğerleri *λ*₁ ≥ *λ*₂ ≥ 0. SZ aynı matrise *A* der ve küçük özdeğeri *λ*₀ ile yazar. Kod çıktısında ondalık ayırıcı noktadır; metinde virgüldür.

#### 1. Sonlu farkla görüntü türevi

Görüntü yalnız tam sayı konumlarda bilinir. Türevi komşu piksellerden kestiririz. Hatayı Taylor açılımı verir. Piksel aralığı 1:

![Türetme kartı: 1. Sonlu farkla görüntü türevi](gorsel/k2-tur-01.png)

*Türetme kartı: Sonlu farkla görüntü türevi (adımlar numaralı).*

#### 2. Sobel ve Scharr: türev × düzgünleştirme

Çözüm: bir yönde türev al, dik yönde düzgünleştir. Ayrılabilir çekirdek iki 1B çekirdeğin dış çarpımıdır: *K* = *v* *h*ᵀ (SZ (3.20)). Sobel'de *h* = (1/2)[−1, 0, 1]ᵀ (*x*'te merkezî fark), *v* = (1/4)[1, 2, 1]ᵀ (*y*'de düzgünleştirme):

![Formül: K_x^{\text{Sobel}} = \tfrac14\begin{pmatrix}1\\2\\1\end{pmatrix}\tfrac12\begin{pmatrix}-1 & 0 & 1\end{pmatrix} = \tfrac18\begin{pmatrix}-1 & 0 & 1\\ -2 & 0 & 2\\ -1 & 0 & 1\end{pmatrix}, \qquad K_y = K_x^\top .](gorsel/k2-form-01.png)

SZ Şekil 3.14(d) bu çekirdeği "yatay merkezî fark ve dikey çadır (tent) süzgecinin ayrılabilir birleşimi" diye tanımlar (SZ §3.2.2, s. 118). OpenCV ölçeksiz biçimi kullanır: `cv2.Sobel` sonucu 8 kat büyüktür. Kodda birim gradyan için 8'e böleriz.

![Sobel ve Scharr çekirdeklerinin dış çarpım olarak kurulması](gorsel/k2-sek-02.png)

*Şekil 2. Sobel ve Scharr çekirdekleri dış çarpımdır. Mavi: *y* yönünde düzgünleştirme. Turuncu: *x* yönünde merkezî fark. Yeşil: 3×3 sonuç (OpenCV'nin ölçeksiz biçimi). Alttaki bölen birim gradyan verir. Düzgünleştirme [*p*, 1 − 2*p*, *p*] ailesindendir: Sobel *p* = 1/4, Scharr *p* = 3/16.*

![Türetme kartı: 2. Sobel ve Scharr: türev × düzgünleştirme](gorsel/k2-tur-02.png)

*Türetme kartı: Sobel ve Scharr: türev × düzgünleştirme (adımlar numaralı).*

**Yön hatasının türetmesi.** Yönü *θ*, açısal frekansı *ω* olan bir düzlem dalga al: *I* = *e*ⁱ⁽ᵘˣ⁺ᵛʸ⁾, *u* = *ω* cos *θ*, *v* = *ω* sin *θ*. Gerçek gradyan *i*(*u*, *v*) *I*'dır; yönü *θ*'dır.

![Türetme kartı: 2. Sobel ve Scharr: türev × düzgünleştirme](gorsel/k2-tur-03.png)

*Türetme kartı: Sobel ve Scharr: türev × düzgünleştirme (adımlar numaralı).*

**Sayısal denetim.** *ω* = 0,5: Sobel 0,25·(1/12)/4 = 0,005208 rad = 0,298°; kod 0,301°. Scharr 0,25·(1/48)/4 = 0,0013 rad = 0,075°; kod 0,071°. Merkezî fark 0,25·(1/6)/4 rad = 0,597°; kod 0,608°. Yüksek frekansta dördüncü mertebe terimler devreye girer. Kodun taramasında hatayı en küçükleyen *p*, *ω* = 0,5'te 0,168, *ω* = 2'de 0,191'dir. Scharr'ın 3/16 = 0,1875 değeri bu bandın içinde, yüksek frekans ucuna yakındır: *ω* ≤ 2 aralığında en büyük hata 0,326°; *p* = 1/6'da 2,07°, Sobel'de 5,61° (Şekil 7). OpenCV belgesi de Scharr'ın 3×3 Sobel'den daha doğru sonuç verebileceğini yazar. Sentetik dalgada (*ω* = 1, *θ* = 30°) ölçülen yön Sobel'de 28,915°, Scharr'da 29,793°; çözümleme aynı sayıları verir.

#### 3. Gradyan büyüklüğü ve yönü

![Türetme kartı: 3. Gradyan büyüklüğü ve yönü](gorsel/k2-tur-04.png)

*Türetme kartı: Gradyan büyüklüğü ve yönü (adımlar numaralı).*

#### 4. Gauss'un türevi ve ölçek

Sobel sabit, küçük bir düzgünleştirme kullanır. Gürültü fazlaysa ya da kenar bulanıksa ölçeği seçebilmek isteriz. Gauss ile düzgünleştir, sonra türev al (SZ (4.20)):

![Formül: \nabla(G_\sigma * I) = (\nabla G_\sigma) * I, \qquad \frac{\partial G_\sigma}{\partial x}(x,y) = -\frac{x}{\sigma^2}\,G_\sigma(x,y) = g_\sigma'(x)\,g_\sigma(y).](gorsel/k2-form-02.png)

![Türetme kartı: 4. Gauss'un türevi ve ölçek](gorsel/k2-tur-05.png)

*Türetme kartı: Gauss'un türevi ve ölçek (adımlar numaralı).*

**Basamak kenarında SNR.** Model: *I* = *h*·**1**[*x* > 0] + *n*, *n* bağımsız, 𝒩(0, *σ**n*²).

![Türetme kartı: 4. Gauss'un türevi ve ölçek](gorsel/k2-tur-06.png)

*Türetme kartı: Gauss'un türevi ve ölçek (adımlar numaralı, sonuç kutusu en altta).*

**Konum hatası.** Tepe *r*′(*x*) + *n*′(*x*) = 0 olan yerdedir. *r*′(0) = 0. Birinci mertebede *r*′′(0) *δ* + *n*′(0) = 0, yani *δ* = −*n*′(0)/*r*′′(0).

![Türetme kartı: 4. Gauss'un türevi ve ölçek](gorsel/k2-tur-07.png)

*Türetme kartı: Gauss'un türevi ve ölçek (adımlar numaralı).*

Kuram √6·10/(4·20) = 0,306 piksel. Kod *σ* = 2'de 0,344, *σ* = 4'te 0,292 ölçer. *σ* = 1'de 2,146 çıkar: SNR 3,6 iken gürültü tepeleri bazı satırlarda gerçek tepeyi geçer; doğrusal yaklaşım geçersizdir, bu bir yanlış tespittir. 1B'de (kenar boyunca düzgünleştirme yok) tablo farklıdır: SNR √*σ* ile artar, konum hatası √*σ* ile büyür. Bu, Canny'nin (1986) tespit-konum ödünleşimidir (Alıştırma 3).

**Ölçeğin bedeli: çözünürlük.** Büyük *σ* yakın kenarların yanıtlarını üst üste bindirir. Kodda 4 piksel genişliğinde bir çizginin kenarları 29,5 ve 33,5'tedir. |*g*ₓ| tepeleri *σ* = 1'de 29, 33; *σ* = 4'te 27, 36: iki yanıt birbirini dışa iter. Kural: gürültüyü yeterince bastıran en küçük *σ*'yı seç. Farklı ölçekteki kenarlar için ölçek uzayı gerekir (SZ §4.2.1, s. 242; Ders 0007 ve 0009).

#### 5. Laplace işleci, LoG ve sıfır geçişleri

![Türetme kartı: 5. Laplace işleci, LoG ve sıfır geçişleri](gorsel/k2-tur-08.png)

*Türetme kartı: Laplace işleci, LoG ve sıfır geçişleri (adımlar numaralı).*

#### 6. Canny'nin dört adımı

SZ, Canny'nin (1986) dedektörünü çok atıf alan ve yaygın kullanılan kenar dedektörü diye anar (§4.4, s. 259). Dört adım:

![Türetme kartı: 6. Canny'nin dört adımı](gorsel/k2-tur-09.png)

*Türetme kartı: Canny'nin dört adımı (adımlar numaralı).*

![Canny maksimum olmayanı bastırma: dört yön sınıfı ve komşular](gorsel/k2-sek-03.png)

*Şekil 3. NMS'de gradyan yönünün dört sınıfı. Merkez piksel (mavi) gradyan yönündeki iki komşusuyla (turuncu) karşılaştırılır. Çapraz sınıfta hangi köşegenin seçileceğini `g_x g_y`'nin işareti belirler; *y* aşağı arttığı için `g_x g_y > 0` sağ alt yöndür.*

![Türetme kartı: 6. Canny'nin dört adımı](gorsel/k2-tur-10.png)

*Türetme kartı: Canny'nin dört adımı (adımlar numaralı, sonuç kutusu en altta).*

#### 7. Yapı tensörü: kaydırılmış kare fark toplamının Taylor açılımı

Bu bölümün matrisi *M*, yapı tensörüdür (structure tensor). Sezgideki soruyu formüle çevir. *x*ᵢ pencere pikselleri, *w*(*x*ᵢ) ≥ 0 pencere ağırlığı (kutu ya da Gauss), Δ*u* = (Δ*u*, Δ*v*)ᵀ küçük kaydırma. Pencereyi kendisiyle karşılaştır (SZ (4.2)):

![Formül: E(\Delta u) = \sum_i w(x_i)\,\big[I(x_i + \Delta u) - I(x_i)\big]^2 .](gorsel/k2-form-03.png)

![Türetme kartı: 7. Yapı tensörü: kaydırılmış kare fark toplamının Taylor açılımı](gorsel/k2-tur-11.png)

*Türetme kartı: Yapı tensörü: kaydırılmış kare fark toplamının Taylor açılımı (adımlar numaralı).*

**Yaklaşımın denetimi.** Kod analitik bir köşe kullanır: *I* = 100 Φ(((*x* − 40)/3))Φ(((*y* − 40)/3)). Kaydırma ve gradyan tam hesaplanır; enterpolasyon hatası yoktur. 11×11 kutu pencerede Δ*u*ᵀ*M*Δ*u*/*E* oranı: (0,1; 0)'da 1,0001; (0,5; 0)'da 1,0017; (1; 0)'da 1,0070; (2; 0)'da 1,0290; (4; 0)'da 1,1328. Kaydırma büyüdükçe atılan terimler büyür. (0,5; 0,5)'te oran 0,958'dir: köşegen yönünde üçüncü mertebe terim daha büyüktür. Bu ad, yapı tensörü (structure tensor), optik akışta (Ders 0021) aynı matrisle yeniden karşımıza çıkar.

#### 8. Özdeğerlerle düz bölge, kenar ve köşe

![Türetme kartı: 8. Özdeğerlerle düz bölge, kenar ve köşe](gorsel/k2-tur-12.png)

*Türetme kartı: Özdeğerlerle düz bölge, kenar ve köşe (adımlar numaralı).*

Kod (sentetik kare, 5×5 kutu): düz bölgede *λ*₁ = *λ*₂ = 0; kenarda *λ*₁ = 25 000, *λ*₂ = 0; köşede *λ*₁ = 15 625, *λ*₂ = 10 625.

![Özdeğer düzleminde düz, kenar ve köşe bölgeleri: Harris ve Shi-Tomasi](gorsel/k2-sek-04.png)

*Şekil 4. Özdeğer düzlemi. Solda Harris: *R* = 0 eğrileri orijinden geçen iki doğrudur (*k* = 0,05 için *λ*₁/*λ*₂ = 17,94 ve 1/17,94). Arası köşe (yeşil, *R* > 0), eksenlere yakın şeritler kenar (turuncu, *R* < 0), orijin çevresi düz (mavi). Sağda Shi-Tomasi: iki özdeğer de *τ*'dan büyükse köşe. Ölçek görseldir; düz bölgenin sınırı mutlak eşikle belirlenir.*

#### 9. Harris yanıtı ve Shi-Tomasi

Özdeğer hesabı karekök ister. Harris ve Stephens (1988) yalnız iz ve determinantla çalışan bir ölçü önerdi (SZ (4.9)):

![Formül: R = \det M - k\,\mathrm{tr}(M)^2 = \lambda_1\lambda_2 - k(\lambda_1 + \lambda_2)^2 .](gorsel/k2-form-04.png)

SZ *α* = 0,06 yazar; OpenCV'de parametre adı *k*, tipik *k* ∈ [0,04; 0,06]. Eşitliğin sağ yanı Bölüm 8'deki *λ*₁ + *λ*₂ = *a* + *c* ve *λ*₁*λ*₂ = *ac* − *b*² bağıntılarından gelir.

![Türetme kartı: 9. Harris yanıtı ve Shi-Tomasi](gorsel/k2-tur-13.png)

*Türetme kartı: Harris yanıtı ve Shi-Tomasi (adımlar numaralı).*

**OpenCV ölçeği (kodla bulundu).** `cv2.cornerHarris(src, blockSize, ksize, k)` Sobel ve `blockSize`×`blockSize` kutu toplam kullanır; ama türevi bizim 1/8 ölçeğimizden farklı ölçekler. `float32` girdide `R_cv/R_(NumPy)` oranı her pikselde 0,197531'dir (en küçük 0,197516, en büyük 0,197536). Bu (2/3)⁴'tür. Açıklama: OpenCV türevi 1/(4·blockSize) = 1/12 ile ölçekler; bizimki 1/8. Türev oranı 8/12 = 2/3; *M* karesiyle, *R* dördüncü kuvvetiyle ölçeklenir. `uint8` girdide ek bir 1/255⁴ = 2,365×10⁻¹⁰ çarpanı gelir. `cv2.cornerMinEigenVal` oranı (2/3)² = 0,444444'tür. Sonuç: `cornerHarris` çıktısına mutlak eşik koyma; göreli eşik kullan.

#### 10. NMS ile köşe seçimi

Köşe yanıtı tek bir piksel değil, birkaç piksel genişliğinde bir tepedir. Eşiğin üstündeki bütün pikselleri almak bir köşeyi düzinelerce noktaya çevirir.

![Türetme kartı: 10. NMS ile köşe seçimi](gorsel/k2-tur-14.png)

*Türetme kartı: NMS ile köşe seçimi (adımlar numaralı).*

#### 11. FAST: 16 piksellik çember testi

Harris her pikselde türev, çarpım ve süzgeç ister. FAST (Rosten ve Drummond 2006; SZ §4.1.1'in kaynakçasında) yalnız karşılaştırma yapar.

![Türetme kartı: 11. FAST: 16 piksellik çember testi](gorsel/k2-tur-15.png)

*Türetme kartı: FAST: 16 piksellik çember testi (adımlar numaralı).*

![FAST: merkez pikselin çevresindeki 16 piksellik çember ve elle örneğin değerleri](gorsel/k2-sek-05.png)

*Şekil 5. FAST çemberi ve elle örneğin değerleri. Her hücrede sol üstte çember indeksi *k* (OpenCV sırası), ortada parlaklık. *k* = 0…8 dokuz ardışık parlak pikseldir; *p* köşedir. *k* = 14 de parlaktır ama yay *k* = 15'te kopar. Kalın çerçeveli dört hücre ön testin pusula pikselleridir.*

#### 12. Değişmezlik: dönme, ışık, ölçek

Ölçüt: tekrarlanabilirlik (repeatability). A görüntüsündeki köşeleri bilinen dönüşümle B'ye taşı; 1,5 piksel içinde bir B köşesi bulunan oranı say (SZ s. 215, Schmid ve ark. 2000). Kod her görüntüde Gauss türevli (`σ_d = 1`, *σ*ᵢ = 2) Harris'in en güçlü 300 köşesini alır.

![Türetme kartı: 12. Değişmezlik: dönme, ışık, ölçek](gorsel/k2-tur-16.png)

*Türetme kartı: Değişmezlik: dönme, ışık, ölçek (adımlar numaralı).*

### Elle örnek

8×8 görüntü. Sol üst bölge 0, sağ alttaki 4×4 kare 8 (satır ve sütun 4-7). Satır ve sütunlar 0'dan sayılır. Kenar dışı pikseller yansıtmayla tamamlanır (`BORDER_REFLECT_101`).

![Formül: I = \begin{pmatrix} 0&0&0&0&0&0&0&0\\ 0&0&0&0&0&0&0&0\\ 0&0&0&0&0&0&0&0\\ 0&0&0&0&0&0&0&0\\ 0&0&0&0&8&8&8&8\\ 0&0&0&0&8&8&8&8\\ 0&0&0&0&8&8&8&8\\ 0&0&0&0&8&8&8&8 \end{pmatrix}](gorsel/k2-form-05.png)

#### Adım 1: Sobel, (4,4) pikseli

Komşuluk satır 3-5, sütun 3-5: `[[0, 0, 0], [0, 8, 8], [0, 8, 8]]`. Ölçeksiz Sobel:

- *g*ₓ: satır 3: −0 + 0 = 0; satır 4: −2·0 + 2·8 = 16; satır 5: −1·0 + 1·8 = 8. Toplam 24.
- `g_y` (alt satır eksi üst satır, ağırlık [1, 2, 1]): alt 1·0 + 2·8 + 1·8 = 24; üst 0. Toplam 24.
- L2 = 24√2 = 33,9411; L1 = 48 (oran √2: 45°). Yön atan2(24, 24) = 45°: sağ alt, parlak kareye doğru.
- Birim gradyan (÷8): `I_x = I_y = 3`.

#### Adım 2: gradyan alanı

Aynı hesap bütün pikseller için (÷8). Sıfır olmayanlar: *I*ₓ yalnız sütun 3 ve 4'te: satır 3'te 1, satır 4'te 3, satır 5-7'de 4. `I_y` yalnız satır 3 ve 4'te: sütun 3'te 1, sütun 4'te 3, sütun 5-7'de 4. Satır 3'teki 1, Sobel'in dikey düzgünleştirmesi satır 4'ü de gördüğü için çıkar.

#### Adım 3: yapı tensörü, 3×3 kutu pencere

**Köşe (4,4).** Pencere satır 3-5, sütun 3-5.

![Formül: I_x = \begin{pmatrix}1&1&0\\3&3&0\\4&4&0\end{pmatrix}, \qquad I_y = \begin{pmatrix}1&3&4\\1&3&4\\0&0&0\end{pmatrix}.](gorsel/k2-form-06.png)

- Σ *I*ₓ² = 1 + 1 + 9 + 9 + 16 + 16 = 52.
- `Σ I_y^2 = 1 + 9 + 16 + 1 + 9 + 16 = 52`.
- `Σ I_x I_y`: satır 3: 1·1 + 1·3 + 0 = 4; satır 4: 3·1 + 3·3 + 0 = 12; satır 5: 0. Toplam 16.
- *M* = `[[52, 16], [16, 52]]`. Özdeğer: 52 ± √(0 + 16²) = 52 ± 16 ⇒ *λ*₁ = 68, *λ*₂ = 36. Oran 1,89 < 17,94.
- det = 52² − 16² = 2704 − 256 = 2448. tr = 104, tr² = 10 816. *R* = 2448 − 0,05·10 816 = 2448 − 540,8 = 1907,2 > 0: köşe. Shi-Tomasi = 36.

**Kenar (6,4).** Pencere satır 5-7, sütun 3-5. *I*ₓ her satırda (4, 4, 0); `I_y` hep 0. Σ *I*ₓ² = 6·16 = 96. *M* = `[[96, 0], [0, 0]]`, *λ* = 96, 0. *R* = 0 − 0,05·96² = −460,8 < 0: kenar. Shi-Tomasi 0.

**Düz (1,1).** Penceredeki bütün gradyanlar 0: *M* = 0, *R* = 0.

#### Adım 4: Laplace ve sıfır geçişi, satır 6

Satır 6: (0, 0, 0, 0, 8, 8, 8, 8). İkinci fark *I*(*x* − 1) − 2*I*(*x*) + *I*(*x* + 1): *x* = 3'te 0 − 0 + 8 = 8; *x* = 4'te 0 − 16 + 8 = −8; diğerleri 0. İşaret 3 ile 4 arasında değişir. SZ (4.25): `x_z = (3·(−8) − 4·8)/(−8 − 8) = (−56)/(−16) = 3,5`. Kenar tam olarak 3 ile 4 arasındadır. `cv2.Laplacian(ksize=1)` satır 6'da (0, 0, 0, 8, −8, 0, 0, 0) verir; satır 5 ve 7 aynı olduğu için dikey terim 0'dır.

#### Adım 5: Canny NMS ve histerezis

- **NMS.** Bir pikselde *g*ₓ = 30, `g_y = 5`, büyüklük 90. `|g_y| = 5 < 0,4142·30 = 12,43`: yatay sınıf, sol ve sağ komşu. Sol 70, sağ 85: 90 > 70 ve 90 ≥ 85: piksel kalır.
- **Histerezis.** Bir kenar zinciri boyunca büyüklükler (200, 120, 60, 40, 90, 30, 160); düşük 50, yüksek 150. Aday (> 50): (1, 1, 1, 0, 1, 0, 1). Tohum (> 150): (1, 0, 0, 0, 0, 0, 1). Aday bileşenleri: {0, 1, 2}, {4}, {6}. Tohum içerenler {0, 1, 2} ve {6}. Kalan: (1, 1, 1, 0, 0, 0, 1). 90 değerindeki piksel tek başına kalır ve silinir; 60 değerindeki tohuma bağlı olduğu için kalır.

#### Adım 6: FAST

Merkez *I*ₚ = 100, *t* = 20. Çember (OpenCV sırası, *k* = 0…15): 150×9, 100, 60, 100, 100, 100, 130, 100. Farklar *d*ₖ = *I*ₖ − *I*ₚ: (50×9, 0, −40, 0, 0, 0, 30, 0). Parlak (*d* > 20): *k* = 0…8 ve 14. En uzun ardışık parlak yay 9 (*k* = 0…8): 9 ≥ 9, köşe. Pusula pikselleri *k* = 0, 4, 8 parlak, *k* = 12 değil: ön testten 3 geçer (≥ 2). Skor: *k* = 0…8 yayında en küçük fark 50; diğer yaylar daha küçük bir değer içerir. Skor = max(20, 50) − 1 = 49. `cv2.FastFeatureDetector` (NMS açık) merkeze 49 verir; NumPy da 49.

#### Adım 7: kodla denetim

Kodun 1. bölümü bütün ara sonuçları basar: Sobel 24, 24; *M* değerleri 52, 16, 52 ve 96, 0, 0; *R* = 1907,2 ve −460,8; `x_z = 3,50`; FAST skoru 49. `cv2.Sobel` ile fark 0.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-4/kod/0006_gradyan_kenar_kose.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0006_gradyan_kenar_kose.py`. Yalnız CPU, yaklaşık 30 saniye (çoğu süre ölçümü). Tohum sabit (`default_rng(0)`); süreler dışında iki çalıştırmanın çıktısı birebir aynı. Ortam: Python 3.12, NumPy 2.5.5, SciPy 1.18.1, OpenCV contrib 5.1.0, Matplotlib 3.11.2. Girdi: `asama-4/veri/opencv/building.jpg` ve `vtest.avi`; dosya yoksa kod indirme adresini yazar.

**Yardımcı fonksiyonlar.**

- `korelasyon(img, k, kenar)`: 2B çapraz korelasyon. Görüntüyü `np.pad` ile genişletir (`"reflect"` = `BORDER_REFLECT_101`, `"edge"` = `BORDER_REPLICATE`). Döngü çekirdek elemanları üzerindedir: her eleman için kaydırılmış dilimi ağırlığıyla toplar. Piksel döngüsü yoktur.
- `ayrilabilir(img, kx, ky)`: önce satır, sonra sütun boyunca 1B korelasyon (Ders 0005).
- `sobel(img)`: *K*ₓ = [1, 2, 1]ᵀ[−1, 0, 1] ve devriği; ölçeksiz, OpenCV ile aynı.
- `gauss_cekirdek(s)`, `gauss_turev_cekirdek(s)`, `gauss_gradyan(img, s)`: Bölüm 4. Türev çekirdeği *k*ᵢ = (*i*/*σ*²)*g*(*i*).
- `yapi_tensoru(Ix, Iy, pencere)`: `I_x^2, I_x I_y, I_y^2` görüntülerini kutu (toplam) ya da Gauss pencereyle süzer (Bölüm 7, 5. adım).
- `harris`, `shi_tomasi`: Bölüm 9 formülleri, her pikselde vektörel.
- `nms_koseler(R, esik, r)`: `ndimage.maximum_filter` ile yerel en büyük ve eşik (Bölüm 10).
- `canny_numpy(img, dusuk, yuksek, L2)`: Bölüm 6. `sobel(..., kenar="edge")`; büyüklük; üç sınıf maskesi (`yatay`, `dikey`, `capraz`); `kom(dy, dx)` sıfırla genişletilmiş büyüklükten komşu dilimi; OpenCV'nin >/≥ kuralları; `ndimage.label` ile 8-bağlı aday bileşenleri; tohum içerenler tutulur.
- `cember_farklari`, `ardisik_en_az`, `yay_min_maks`, `fast_numpy`: Bölüm 11. 16 kaydırılmış dilimle *d*ₖ = *I*ₖ − *I*ₚ yığını; sarmal yay için ilk *n* − 1 eleman sona eklenir; birikimli toplamla 16 yayın her biri tek çıkarmayla sayılır; skor OpenCV tanımıyla; NMS'de 8 komşudan kesin büyüklük.
- `ms_olc(f, isinma, tekrar)`: ısınma + tekrar; medyan ve p95 (ms).

**Bölümler.**

1. Elle örnek: 8×8 görüntü; her ara sonuç basılır; `cv2.Sobel`, `cv2.Laplacian`, `cv2.FastFeatureDetector` ile denetim.
2. Sobel ve Scharr: NumPy ile `cv2.Sobel`/`cv2.Scharr` farkı (eşik: 0); *p*'ye göre yön hatası tablosu; hatayı en küçükleyen *p*; sentetik dalgada ölçülen yön ile çözümlemenin eşitliği.
3. Büyüklük ve yön: L1/L2 oranının [1, √2] aralığı.
4. Gauss türevi: gürültü std'si (ölçülen, ayrık ve sürekli kuram), SNR, konum std'si, 4 piksellik çizgi.
5. Laplace ve LoG: 5 noktalı çekirdek ile `cv2.Laplacian` farkı (eşik: 0); LoG merkez değeri; ∇²(*G*\**I*) ile korelasyon; alt piksel sıfır geçişi; `building.jpg`'de sıfır geçişi oranı.
6. Canny: dört ayarda `cv2.Canny` ile iç bölgede farklı piksel sayısı (eşik: 0); histerezis ve düzgünleştirmenin etkisi.
7. Yapı tensörü: (a) Taylor denetimi; (b) özdeğer sınıfları; (c) `cv2.cornerHarris` ve `cv2.cornerMinEigenVal` oranları (eşik: oranın 10⁻⁴ içinde sabit olması); (d) NMS sayıları; (e) değişmezlik.
8. FAST: üç eşikte NMS'li ve NMS'siz NumPy ile `cv2.FastFeatureDetector` nokta kümeleri (eşik: küme eşitliği) ve skor eşitliği; ön testin hiçbir köşeyi kaçırmadığı.
9. Kamera karesi yerine `vtest.avi`'nin ilk karesi: sayı ve süre.

Kodun tamamı:

```
"""Ders 0006 — Görüntü gradyanı, kenar ve köşe tespiti.

Bölümler:
  1. Elle örnek: 8x8 kare görüntüde Sobel, yapı tensörü, Harris, Shi-Tomasi, Laplace sıfır geçişi, FAST
  2. Sobel ve Scharr: dış çarpım çekirdekleri, cv2.Sobel / cv2.Scharr ile karşılaştırma,
     düzgünleştirme ağırlığı p'ye göre yön hatası (çözümleme ve sentetik dalga)
  3. Gradyan büyüklüğü ve yönü: L1 / L2 oranı
  4. Gauss'un türevi ve ölçek: gürültü std'si, SNR = 2 h sigma / sigma_n, konum saçılımı, iki kenarın birleşmesi
  5. Laplace, LoG ve sıfır geçişi: cv2.Laplacian, LoG çekirdeği, alt piksel sıfır geçişi
  6. Canny: NumPy ile dört adım ve cv2.Canny ile piksel piksel karşılaştırma
  7. Yapı tensörü: Taylor yaklaşımı denetimi, özdeğer sınıfları, cv2.cornerHarris ve
     cv2.cornerMinEigenVal ile oran, NMS, dönme / ışık / ölçek değişmezliği
  8. FAST: NumPy ile 16 piksellik çember testi, skor ve NMS; cv2.FastFeatureDetector ile karşılaştırma
  9. Kamera karesi yerine vtest.avi'nin ilk karesi: köşe sayısı ve süre (ısınma + tekrar, medyan, p95)
Bu derste kamera karesi yerine OpenCV örnek görüntüleri (building.jpg, vtest.avi) ve sentetik veri kullanılır.
Yalnız CPU, yaklaşık 30 saniye. Tohum sabit.
"""
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "opencv"
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=4, suppress=True, linewidth=120)


def oku(ad):
    yol = VERI / ad
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{ad}")
    return yol


def baslik(s):
    print(f"\n=== {s} ===")


# ---------------------------------------------------------------- temel işlevler
def korelasyon(img, k, kenar="reflect"):
    """2B çapraz korelasyon (çekirdek çevrilmez; cv2.filter2D gibi).
    kenar="reflect" -> BORDER_REFLECT_101, "edge" -> BORDER_REPLICATE.
    Döngü çekirdek elemanları üzerindedir; piksel döngüsü yoktur."""
    kh, kw = k.shape
    ry, rx = kh // 2, kw // 2
    p = np.pad(img.astype(np.float64), ((ry, ry), (rx, rx)), mode=kenar)
    h, w = img.shape
    out = np.zeros((h, w))
    for dy in range(kh):
        for dx in range(kw):
            if k[dy, dx] != 0:
                out += k[dy, dx] * p[dy:dy + h, dx:dx + w]
    return out


def ayrilabilir(img, kx, ky, kenar="reflect"):
    """Ayrılabilir korelasyon: önce satır boyunca kx, sonra sütun boyunca ky."""
    a = korelasyon(img, kx[None, :], kenar)
    return korelasyon(a, ky[:, None], kenar)


TUREV = np.array([-1.0, 0.0, 1.0])          # merkezî fark (x 2)
DUZ_SOBEL = np.array([1.0, 2.0, 1.0])       # üçgen düzgünleştirme (x 4)
DUZ_SCHARR = np.array([3.0, 10.0, 3.0])     # Scharr düzgünleştirme (x 16)
SOBEL_X = np.outer(DUZ_SOBEL, TUREV)        # 3x3, ölçeksiz (OpenCV ile aynı)
SCHARR_X = np.outer(DUZ_SCHARR, TUREV)


def sobel(img, kenar="reflect"):
    """Ölçeksiz Sobel: gx = [1,2,1]^T [-1,0,1]; gy onun devriği."""
    return korelasyon(img, SOBEL_X, kenar), korelasyon(img, SOBEL_X.T, kenar)


def gauss_cekirdek(s, r=None):
    """Örneklenmiş ve toplamı 1'e normalleştirilmiş 1B Gauss; yarıçap 3 sigma."""
    r = int(np.ceil(3 * s)) if r is None else r
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-x ** 2 / (2 * s ** 2))
    return x, g / g.sum()


def gauss_turev_cekirdek(s):
    """dG/dx = -x / s^2 * G (örneklenmiş). Korelasyon için işaret: d/dx'in
    korelasyon çekirdeği -dG/dx(-x) = dG/dx(x)'in tersidir; bu yüzden -(dG/dx) değil,
    x / s^2 * G kullanılır (sağdaki piksel artı ağırlık alır)."""
    x, g = gauss_cekirdek(s)
    d = x / s ** 2 * g
    return d, g


def gauss_gradyan(img, s):
    d, g = gauss_turev_cekirdek(s)
    return ayrilabilir(img, d, g), ayrilabilir(img, g, d)


def yapi_tensoru(Ix, Iy, pencere):
    """M'nin üç elemanı (Ixx, Ixy, Iyy). pencere=("kutu", b) toplam; ("gauss", s) ağırlıklı toplam."""
    tur, deger = pencere
    if tur == "kutu":
        k = np.ones(deger)
    else:
        k = gauss_cekirdek(deger)[1]
    return [ayrilabilir(a, k, k) for a in (Ix * Ix, Ix * Iy, Iy * Iy)]


def harris(Sxx, Sxy, Syy, k=0.05):
    return Sxx * Syy - Sxy ** 2 - k * (Sxx + Syy) ** 2


def shi_tomasi(Sxx, Sxy, Syy):
    """2x2 simetrik matrisin küçük özdeğeri: tr/2 - sqrt((a-c)^2/4 + b^2)."""
    return (Sxx + Syy) / 2 - np.sqrt(((Sxx - Syy) / 2) ** 2 + Sxy ** 2)


def nms_koseler(R, esik, r=1):
    """(2r+1)x(2r+1) komşulukta en büyük ve esik'ten büyük pikseller -> (N,2) [x, y]."""
    tepe = ndimage.maximum_filter(R, size=2 * r + 1, mode="nearest")
    y, x = np.nonzero((R == tepe) & (R > esik))
    return np.stack([x, y], axis=1), R[y, x]


def en_guclu(noktalar, skor, n):
    i = np.argsort(-skor)[:n]
    return noktalar[i]


def ms_olc(f, isinma=3, tekrar=30):
    """Isınma + tekrar; medyan ve p95 (ms)."""
    for _ in range(isinma):
        f()
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        t.append((time.perf_counter() - t0) * 1e3)
    return np.median(t), np.percentile(t, 95)


# ---------------------------------------------------------------- Canny (NumPy)
TG22 = np.tan(np.deg2rad(22.5))


def canny_numpy(img_u8, dusuk, yuksek, L2=False, adimlar=False):
    """cv2.Canny ile aynı kurallar: Sobel 3x3 (kenar tekrar), büyüklük L1 ya da L2 (karesi),
    dört yönlü NMS (bir yönde >, öbür yönde >=; çaprazda iki yönde >), 8-komşu histerezis.
    Düzgünleştirme bu işlevin dışında yapılır (cv2.Canny de yapmaz)."""
    gx, gy = sobel(img_u8, kenar="edge")
    if L2:
        m = gx ** 2 + gy ** 2
        dusuk, yuksek = np.floor(dusuk) ** 2, np.floor(yuksek) ** 2
    else:
        m = np.abs(gx) + np.abs(gy)
        dusuk, yuksek = np.floor(dusuk), np.floor(yuksek)
    h, w = m.shape
    p = np.pad(m, 1, mode="constant")           # görüntü dışı büyüklük 0
    def kom(dy, dx):
        return p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    ax, ay = np.abs(gx), np.abs(gy)
    yatay = ay < TG22 * ax                          # gradyan yataya yakın: sol-sağ komşu
    dikey = ay > (TG22 + 2) * ax                    # tan 67,5 = tan 22,5 + 2
    capraz = ~(yatay | dikey)
    s = np.where(gx * gy < 0, -1, 1)                # işaretler farklıysa sağ üst - sol alt
    tepe = np.zeros_like(yatay)
    tepe |= yatay & (m > kom(0, -1)) & (m >= kom(0, 1))
    tepe |= dikey & (m > kom(-1, 0)) & (m >= kom(1, 0))
    c1 = (m > kom(-1, -1)) & (m > kom(1, 1))        # s = +1: sol üst ve sağ alt
    c2 = (m > kom(-1, 1)) & (m > kom(1, -1))        # s = -1: sağ üst ve sol alt
    tepe |= capraz & np.where(s > 0, c1, c2)
    aday = tepe & (m > dusuk)
    guclu = aday & (m > yuksek)
    etiket, n = ndimage.label(aday, structure=np.ones((3, 3)))   # 8-komşu bileşenler
    tut = np.zeros(n + 1, bool)
    tut[np.unique(etiket[guclu])] = True
    tut[0] = False
    kenar = tut[etiket]
    if adimlar:
        return kenar, dict(m=m, tepe=tepe, aday=aday, guclu=guclu)
    return kenar


# ---------------------------------------------------------------- FAST (NumPy)
# OpenCV'nin çember sırası (dx, dy): saat yönünde, yarıçap 3, 16 piksel
CEMBER = [(0, 3), (1, 3), (2, 2), (3, 1), (3, 0), (3, -1), (2, -2), (1, -3),
          (0, -3), (-1, -3), (-2, -2), (-3, -1), (-3, 0), (-3, 1), (-2, 2), (-1, 3)]


def cember_farklari(img):
    """d_k = I_k - I_p, (16, H-6, W-6) int; kenardan 3 piksel içerdeki pikseller."""
    I = img.astype(np.int32)
    h, w = I.shape
    p = I[3:h - 3, 3:w - 3]
    return np.stack([I[3 + dy:h - 3 + dy, 3 + dx:w - 3 + dx] - p for dx, dy in CEMBER])


def ardisik_en_az(b, n=9):
    """b: (16, ...) bool. Çemberde (sarmalı) en az n ardışık True var mı?"""
    e = np.concatenate([b, b[:n - 1]], axis=0).astype(np.int32)
    cs = np.concatenate([np.zeros((1,) + b.shape[1:], np.int32), np.cumsum(e, axis=0)])
    pencere = cs[n:n + 16] - cs[:16]               # 16 başlangıçlı n uzunluklu yaylar
    return (pencere == n).any(axis=0)


def yay_min_maks(d, n=9):
    """max over 16 yay (min over yay d): en zayıf halkanın en iyi yayı."""
    e = np.concatenate([d, d[:n - 1]], axis=0)
    en = None
    for s in range(16):
        v = e[s:s + n].min(axis=0)
        en = v if en is None else np.maximum(en, v)
    return en


def fast_numpy(img, t, nms=True):
    d = cember_farklari(img)
    parlak = ardisik_en_az(d > t)
    karanlik = ardisik_en_az(d < -t)
    kose = parlak | karanlik
    skor = np.zeros(d.shape[1:], np.int32)
    A = yay_min_maks(-d)                            # karanlık yay: min(I_p - I_k)
    B = yay_min_maks(d)                             # parlak yay: min(I_k - I_p)
    skor[kose] = np.maximum(np.maximum(A, B), t)[kose] - 1   # OpenCV cornerScore
    if nms:
        p = np.pad(skor, 1, mode="constant")
        h, w = skor.shape
        tepe = np.ones_like(kose)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    tepe &= skor > p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        kose = kose & tepe
    y, x = np.nonzero(kose)
    return np.stack([x + 3, y + 3], axis=1), skor[y, x]


def cv_fast(img, t, nms=True):
    f = cv2.FastFeatureDetector_create(threshold=t, nonmaxSuppression=nms,
                                       type=cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)
    kp = f.detect(img)
    return np.array([[round(k.pt[0]), round(k.pt[1])] for k in kp], dtype=int).reshape(-1, 2), kp


def kume(noktalar):
    return set(map(tuple, np.asarray(noktalar).tolist()))


# ================================================================ 1. Elle örnek
baslik("1. Elle örnek: 8x8 görüntü, sol üst 0, sağ alt 4x4 kare 8")
I8 = np.zeros((8, 8))
I8[4:, 4:] = 8
gx_ham, gy_ham = sobel(I8)
print("ölçeksiz Sobel (4,4): gx =", gx_ham[4, 4], " gy =", gy_ham[4, 4])
print(f"büyüklük L2 = {np.hypot(gx_ham[4, 4], gy_ham[4, 4]):.4f}, L1 = {abs(gx_ham[4, 4]) + abs(gy_ham[4, 4]):.0f}, "
      f"yön = {np.degrees(np.arctan2(gy_ham[4, 4], gx_ham[4, 4])):.1f} derece")
cvx = cv2.Sobel(I8, cv2.CV_64F, 1, 0, ksize=3)
cvy = cv2.Sobel(I8, cv2.CV_64F, 0, 1, ksize=3)
print("cv2.Sobel ile en büyük fark:", np.abs(cvx - gx_ham).max(), np.abs(cvy - gy_ham).max())
Ix8, Iy8 = gx_ham / 8, gy_ham / 8               # birim: gri düzey / piksel
print("Ix = Sobel_x / 8:\n", Ix8)
print("Iy = Sobel_y / 8:\n", Iy8)
Sxx8, Sxy8, Syy8 = yapi_tensoru(Ix8, Iy8, ("kutu", 3))
for ad, (y, x) in [("düz (1,1)", (1, 1)), ("kenar (6,4)", (6, 4)), ("köşe (4,4)", (4, 4))]:
    M = np.array([[Sxx8[y, x], Sxy8[y, x]], [Sxy8[y, x], Syy8[y, x]]])
    lam = np.linalg.eigvalsh(M)
    print(f"{ad:12s} M = {M.ravel()}  özdeğer = {lam}  det = {np.linalg.det(M):.1f}  "
          f"iz = {np.trace(M):.0f}  Harris(k=0.05) = {harris(*M.ravel()[[0, 1, 3]]):.1f}  "
          f"min özdeğer = {shi_tomasi(*M.ravel()[[0, 1, 3]]):.1f}")
satir = I8[6]
lap1 = satir[:-2] - 2 * satir[1:-1] + satir[2:]
print("satır 6:", satir, " ikinci fark (x=1..6):", lap1)
xi, xj = 3, 4
Si, Sj = lap1[xi - 1], lap1[xj - 1]
print(f"sıfır geçişi (SZ 4.25): x_z = ({xi}*{Sj:.0f} - {xj}*{Si:.0f}) / ({Sj:.0f} - {Si:.0f}) = {(xi * Sj - xj * Si) / (Sj - Si):.2f}")
lap8 = cv2.Laplacian(I8, cv2.CV_64F, ksize=1)
print("cv2.Laplacian (ksize=1) satır 6:", lap8[6])
# FAST elle: 7x7 yama, merkez 100, t = 20
yama = np.full((13, 13), 100, np.uint8)
cember_deg = [150, 150, 150, 150, 150, 150, 150, 150, 150, 100, 60, 100, 100, 100, 130, 100]
for (dx, dy), v in zip(CEMBER, cember_deg):
    yama[6 + dy, 6 + dx] = v
d = np.array(cember_deg) - 100
print("FAST elle: d_k = I_k - I_p =", d.tolist())
print("  parlak (d > 20):", (d > 20).astype(int).tolist(), " en uzun ardışık yay:",
      max(len(s) for s in "".join(map(str, (d > 20).astype(int).tolist() * 2)).split("0")))
noktalar, kp = cv_fast(yama, 20, nms=True)
print("  cv2 FAST (t=20, NMS var) köşeler:", sorted(kume(noktalar)),
      " merkez skoru:", [k.response for k in kp if (round(k.pt[0]), round(k.pt[1])) == (6, 6)])
nn, sk = fast_numpy(yama, 20, nms=True)
print("  NumPy FAST merkez köşe mi?:", (6, 6) in kume(nn), " skor:",
      [int(s) for p_, s in zip(nn.tolist(), sk) if tuple(p_) == (6, 6)])
# Canny elle: NMS yön sınıfı ve histerezis
gx0, gy0 = 30.0, 5.0
print(f"NMS: gx={gx0}, gy={gy0}: |gy| < tan22.5 |gx| ? {abs(gy0)} < {TG22 * abs(gx0):.3f} -> "
      f"{'yatay sınıf, sol-sağ komşu' if abs(gy0) < TG22 * abs(gx0) else 'başka sınıf'}; "
      f"m=90, sol 70, sağ 85: 90 > 70 ve 90 >= 85 -> {90 > 70 and 90 >= 85}")
zincir = np.array([200, 120, 60, 40, 90, 30, 160])
aday_z = zincir > 50
guclu_z = zincir > 150
et, n_et = ndimage.label(aday_z)
tut_z = np.isin(et, np.unique(et[guclu_z])) & aday_z
print("histerezis zinciri:", zincir.tolist(), " aday (>50):", aday_z.astype(int).tolist(),
      " güçlü (>150):", guclu_z.astype(int).tolist(), " bileşen:", et.tolist(), " kalan:", tut_z.astype(int).tolist())

# ================================================================ 2. Sobel ve Scharr
baslik("2. Sobel ve Scharr: türev x düzgünleştirme")
print("Sobel_x = [1,2,1]^T [-1,0,1]:\n", SOBEL_X)
print("Scharr_x = [3,10,3]^T [-1,0,1]:\n", SCHARR_X)
bina = cv2.imread(str(oku("building.jpg")), cv2.IMREAD_GRAYSCALE)
bf = bina.astype(np.float64)
for ad, k, cvf in [("Sobel", SOBEL_X, lambda a, dx, dy: cv2.Sobel(a, cv2.CV_64F, dx, dy, ksize=3)),
                   ("Scharr", SCHARR_X, lambda a, dx, dy: cv2.Scharr(a, cv2.CV_64F, dx, dy))]:
    ex = np.abs(korelasyon(bf, k) - cvf(bf, 1, 0)).max()
    ey = np.abs(korelasyon(bf, k.T) - cvf(bf, 0, 1)).max()
    print(f"{ad:6s} NumPy - cv2 en büyük fark (building.jpg, {bina.shape}): x {ex:.2e}, y {ey:.2e}")


def yon_hatasi(p, w, teta):
    """Düzlem dalga exp(i w (x cos t + y sin t)). Türev [-1,0,1]/2 x düzgünleştirme [p,1-2p,p].
    gx ~ sin(u) S(v), gy ~ sin(v) S(u), S(a) = 1 - 2p + 2p cos a. Hata derece."""
    u, v = w * np.cos(teta), w * np.sin(teta)
    S = lambda a: 1 - 2 * p + 2 * p * np.cos(a)
    kest = np.arctan2(np.sin(v) * S(u), np.sin(u) * S(v))
    return np.degrees(kest - teta)


teta = np.linspace(0, np.pi / 2, 721)
P = {"merkezî fark (p=0)": 0.0, "p=1/6 ([1,4,1]/6)": 1 / 6, "Scharr (p=3/16)": 3 / 16, "Sobel (p=1/4)": 0.25}
print("en büyük |yön hatası| (derece), teta 0-90:")
print(f"  {'çekirdek':22s}" + "".join(f"  w={w:<5}" for w in (0.5, 1.0, 1.5, 2.0)))
for ad, p in P.items():
    print(f"  {ad:22s}" + "".join(f"  {np.abs(yon_hatasi(p, w, teta)).max():7.3f}" for w in (0.5, 1.0, 1.5, 2.0)))
pler = np.linspace(0, 0.3, 3001)
for w in (0.5, 1.0, 1.5, 2.0):
    hata = [np.abs(yon_hatasi(p, w, teta)).max() for p in pler]
    print(f"  w={w}: hatayı en küçükleyen p = {pler[int(np.argmin(hata))]:.4f}")
# sentetik dalga ile doğrulama (w = 1.0, teta = 30 derece)
w0, t0 = 1.0, np.radians(30)
yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
dalga = 100 + 50 * np.sin(w0 * (xx * np.cos(t0) + yy * np.sin(t0)))
for ad, k in [("merkezî fark", np.outer([0, 1, 0], TUREV)), ("Sobel", SOBEL_X), ("Scharr", SCHARR_X)]:
    gx_, gy_ = korelasyon(dalga, k), korelasyon(dalga, k.T)
    ic = (slice(8, -8), slice(8, -8))
    buyuk = np.hypot(gx_, gy_)[ic] > 0.5 * np.hypot(gx_, gy_)[ic].max()   # sıfıra yakın gradyanı atla
    aci = np.degrees(np.arctan2(gy_[ic], gx_[ic]))[buyuk]
    aci = np.where(aci < -90, aci + 180, np.where(aci > 90, aci - 180, aci))
    p_ = {"merkezî fark": 0, "Sobel": 0.25, "Scharr": 3 / 16}[ad]
    print(f"  sentetik dalga w=1, teta=30: {ad:12s} ölçülen yön = {np.median(aci):.3f}, "
          f"çözümleme = {30 + yon_hatasi(p_, w0, t0):.3f}")

# ================================================================ 3. Büyüklük ve yön
baslik("3. Gradyan büyüklüğü ve yönü (building.jpg, Sobel / 8)")
gxb, gyb = sobel(bf)
gxb, gyb = gxb / 8, gyb / 8
L2b = np.hypot(gxb, gyb)
L1b = np.abs(gxb) + np.abs(gyb)
mask = L2b > 1
oran = L1b[mask] / L2b[mask]
print(f"L1 / L2 oranı: en küçük {oran.min():.4f}, en büyük {oran.max():.4f} (kuram 1 ve sqrt2 = {np.sqrt(2):.4f}), "
      f"ortalama {oran.mean():.4f}")
yon = np.degrees(np.arctan2(gyb, gxb))[L2b > 20]
h, _ = np.histogram(np.mod(yon, 180), bins=[0, 22.5, 67.5, 112.5, 157.5, 180])
print("güçlü gradyan (> 20) yön dağılımı, 0-180 derece: yatay", h[0] + h[4], " çapraz /", h[1],
      " dikey", h[2], " çapraz \\", h[3])

# ================================================================ 4. Gauss'un türevi ve ölçek
baslik("4. Gauss'un türevi ve ölçek: gürültülü basamak kenarı")
H_, W_ = 256, 256
hbas, sn = 20.0, 10.0
basamak = np.zeros((H_, W_))
basamak[:, 128:] = hbas
gurultulu = basamak + rng.normal(0, sn, (H_, W_))
yalniz_gurultu = rng.normal(0, sn, (H_, W_))
print(f"basamak yüksekliği h = {hbas}, gürültü std = {sn}; kenar x = 127.5")
sigmalar = [1.0, 2.0, 4.0]
snr_tablo = []
for s in sigmalar:
    d, g = gauss_turev_cekirdek(s)
    # sürekli çekirdekle aynı ölçek: dG/dx'in tam katsayısı (normalleştirilmiş Gauss'un türevi)
    gx_g = ayrilabilir(gurultulu, d, g)
    gx_n = ayrilabilir(yalniz_gurultu, d, g)
    gx_temiz = ayrilabilir(basamak, d, g)
    ic = (slice(20, -20), slice(20, -20))
    std_olc = gx_n[ic].std()
    std_kur = sn * np.sqrt((d ** 2).sum() * (g ** 2).sum())        # ayrık: sigma_n * ||k||
    std_sur = sn / (np.sqrt(8 * np.pi) * s ** 2)                     # sürekli yaklaşım
    tepe = gx_temiz[128, 127:129].mean()
    tepe_sur = hbas / (np.sqrt(2 * np.pi) * s)
    # her satırda tepe konumu (parabol ile alt piksel), arama 110-146
    sat = gx_g[20:-20, 110:146]
    j = np.argmax(sat, axis=1)
    j = np.clip(j, 1, sat.shape[1] - 2)
    r_ = np.arange(sat.shape[0])
    a_, b_, c_ = sat[r_, j - 1], sat[r_, j], sat[r_, j + 1]
    konum = 110 + j + 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_)
    snr_tablo.append((s, tepe / std_olc, 2 * hbas * s / sn))
    print(f"sigma={s}: gürültü std ölçülen {std_olc:.4f}, ayrık kuram {std_kur:.4f}, sürekli kuram {std_sur:.4f} | "
          f"tepe {tepe:.4f} (sürekli {tepe_sur:.4f}) | SNR ölçülen {tepe / std_olc:.2f}, kuram 2hs/sn = {2 * hbas * s / sn:.2f} | "
          f"konum ort {konum.mean():.3f}, std {konum.std():.3f} (kuram sqrt6 sn/(4h) = {np.sqrt(6) * sn / (4 * hbas):.3f})")
# iki kenar arası 4 piksel: ince çizgi
cizgi = np.zeros((64, 64))
cizgi[:, 30:34] = 20.0
for s in sigmalar:
    d, g = gauss_turev_cekirdek(s)
    prof = np.abs(ayrilabilir(cizgi, d, g)[32])
    tepeler = [x for x in range(1, 63) if prof[x] > prof[x - 1] and prof[x] >= prof[x + 1] and prof[x] > 0.1 * prof.max()]
    print(f"4 piksel genişlikte çizgi, sigma={s}: |gx| tepeleri x = {tepeler}")

# ================================================================ 5. Laplace, LoG, sıfır geçişi
baslik("5. Laplace, LoG ve sıfır geçişi")
LAP5 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float64)
print("5 noktalı Laplace NumPy - cv2.Laplacian(ksize=1) en büyük fark:",
      np.abs(korelasyon(bf, LAP5) - cv2.Laplacian(bf, cv2.CV_64F, ksize=1)).max())


def log_cekirdek(s):
    """SZ (3.26): ((x^2+y^2)/s^4 - 2/s^2) G(x,y;s), G toplamı 1; ortalaması çıkarılır (toplam 0)."""
    r = int(np.ceil(4 * s))
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    G = np.exp(-(x ** 2 + y ** 2) / (2 * s ** 2)) / (2 * np.pi * s ** 2)
    k = ((x ** 2 + y ** 2) / s ** 4 - 2 / s ** 2) * G
    return k, k.sum()


for s in (1.0, 2.0):
    k, toplam = log_cekirdek(s)
    k0 = k - k.mean()
    # LoG * I  ile  Laplace( G * I ) karşılaştırması (sürekli eşitlik; ayrıkta yaklaşık)
    xg, gg = gauss_cekirdek(s, r=int(np.ceil(4 * s)))
    lap_g = korelasyon(ayrilabilir(bf, gg, gg), LAP5)
    log_i = korelasyon(bf, k0)
    ic = (slice(20, -20), slice(20, -20))
    kor = np.corrcoef(lap_g[ic].ravel(), log_i[ic].ravel())[0, 1]
    print(f"LoG sigma={s}: boyut {k.shape}, ham toplam {toplam:.2e}, merkez {k[k.shape[0] // 2, k.shape[1] // 2]:.4f} "
          f"(kuram -1/(pi s^4) = {-1 / (np.pi * s ** 4):.4f}); Laplace(G*I) ile korelasyon {kor:.5f}")
# alt piksel sıfır geçişi: bulanık basamak, kenar x0 = 20.3
x0 = 20.3
xs = np.arange(48, dtype=np.float64)
from math import erf
prof = np.array([10 * (1 + erf((x - x0) / (np.sqrt(2) * 1.5))) for x in xs])
lap = prof[:-2] - 2 * prof[1:-1] + prof[2:]            # x = 1..46
xg_ = xs[1:-1]
i = np.nonzero((lap[:-1] > 0) & (lap[1:] <= 0))[0][0]
xi, xj, Si, Sj = xg_[i], xg_[i + 1], lap[i], lap[i + 1]
xz = (xi * Sj - xj * Si) / (Sj - Si)
print(f"bulanık basamak (sigma 1.5) gerçek kenar {x0}: işaret değişimi {xi:.0f}-{xj:.0f}, S = {Si:.4f}, {Sj:.4f}, "
      f"x_z = {xz:.4f}, hata {xz - x0:+.4f}")
# building.jpg'de LoG sıfır geçişleri
k, _ = log_cekirdek(2.0)
S = korelasyon(bf, k - k.mean())
isaret = S > 0
zc = np.zeros_like(isaret)
zc[:, :-1] |= isaret[:, :-1] != isaret[:, 1:]
zc[:-1, :] |= isaret[:-1, :] != isaret[1:, :]
egim = np.hypot(*gauss_gradyan(bf, 2.0))
zc_guclu = zc & (egim > 4.0)
print(f"LoG(sigma=2) sıfır geçişi pikseli: hepsi {zc.sum()} (%{100 * zc.mean():.1f}), "
      f"gradyan > 4 olanlar {zc_guclu.sum()} (%{100 * zc_guclu.mean():.1f})")

# ================================================================ 6. Canny
baslik("6. Canny: NumPy ve cv2.Canny")
bul = cv2.GaussianBlur(bina, (0, 0), 1.4)                # 1. adım: düzgünleştirme (uint8)
print("1. adım: cv2.GaussianBlur(sigma=1.4) -> uint8; her iki sürüm aynı girdiyi alır")
for L2 in (False, True):
    for (lo, hi) in [(50, 150), (100, 200)]:
        e_np, ara = canny_numpy(bul, lo, hi, L2=L2, adimlar=True)
        e_cv = cv2.Canny(bul, lo, hi, apertureSize=3, L2gradient=L2) > 0
        ic = (slice(2, -2), slice(2, -2))
        fark = (e_np[ic] != e_cv[ic]).sum()
        print(f"L2gradient={L2!s:5s} eşik ({lo},{hi}): NMS sonrası tepe {ara['tepe'].sum()}, aday {ara['aday'].sum()}, "
              f"güçlü {ara['guclu'].sum()}, kenar NumPy {e_np.sum()}, cv2 {e_cv.sum()}, iç bölgede farklı piksel {fark}")
e_np = canny_numpy(bul, 50, 150)
e_cv = cv2.Canny(bul, 50, 150) > 0
dt = ndimage.distance_transform_edt(~e_cv)
print(f"1 piksel toleransla NumPy kenarlarının cv2 kenarına yakınlığı: %{100 * (dt[e_np] <= 1).mean():.2f}")
# histerezisin etkisi: tek eşik
tek_yuksek = canny_numpy(bul, 150, 150)
tek_dusuk = canny_numpy(bul, 50, 50)
lab_h, nh = ndimage.label(e_np, structure=np.ones((3, 3)))
lab_d, nd = ndimage.label(tek_dusuk, structure=np.ones((3, 3)))
lab_y, ny = ndimage.label(tek_yuksek, structure=np.ones((3, 3)))
print(f"tek eşik 150: {tek_yuksek.sum()} piksel, {ny} parça | histerezis (50,150): {e_np.sum()} piksel, {nh} parça | "
      f"tek eşik 50: {tek_dusuk.sum()} piksel, {nd} parça")
# düzgünleştirmesiz Canny: gürültüye etki
gur_bina = np.clip(bf + rng.normal(0, 8, bf.shape), 0, 255).astype(np.uint8)
e_ham = canny_numpy(gur_bina, 50, 150)
e_duz = canny_numpy(cv2.GaussianBlur(gur_bina, (0, 0), 1.4), 50, 150)
print(f"gürültü std 8 eklenmiş: düzgünleştirmesiz {e_ham.sum()} kenar pikseli, sigma 1.4 ile {e_duz.sum()}")

# ================================================================ 7. Yapı tensörü, Harris, Shi-Tomasi
baslik("7a. Taylor yaklaşımı: E(du) = sum w [I(x+du) - I(x)]^2  ile  du^T M du")
# pürüzsüz analitik görüntü: Gauss ile bulanıklaştırılmış kare köşesi, köşe (40, 40), bulanıklık 3 piksel
# I(x, y) = 100 Phi((x-40)/3) Phi((y-40)/3); Phi standart normal birikimli dağılım. Kaydırma ve gradyan tam hesaplanır.
from scipy.special import ndtr


def analitik(x, y):
    return 100.0 * ndtr((x - 40) / 3) * ndtr((y - 40) / 3)


def analitik_grad(x, y):
    phi = lambda u: np.exp(-u ** 2 / 2) / np.sqrt(2 * np.pi)
    ux, uy = (x - 40) / 3, (y - 40) / 3
    return 100.0 * phi(ux) / 3 * ndtr(uy), 100.0 * ndtr(ux) * phi(uy) / 3


yy, xx = np.mgrid[35:46, 35:46].astype(np.float64)    # 11x11 kutu pencere, w = 1
I0 = analitik(xx, yy)
gxa, gya = analitik_grad(xx, yy)
Ms = np.array([[np.sum(gxa ** 2), np.sum(gxa * gya)], [np.sum(gxa * gya), np.sum(gya ** 2)]])
print("M (köşe, 11x11 pencere, analitik gradyan):\n", Ms)
print("M özdeğerleri:", np.linalg.eigvalsh(Ms))
for du in [(0.1, 0.0), (0.25, 0.0), (0.5, 0.0), (0.5, 0.5), (0.5, -0.5), (1.0, 0.0), (2.0, 0.0), (4.0, 0.0)]:
    E = np.sum((analitik(xx + du[0], yy + du[1]) - I0) ** 2)
    q = np.array(du) @ Ms @ np.array(du)
    print(f"  du = {du}: E gerçek {E:10.3f}, ikinci derece du^T M du {q:10.3f}, oran {q / E:.4f}")

baslik("7b. Özdeğerlerle düz, kenar, köşe (sentetik kare, Sobel/8, 5x5 kutu)")
kare = np.full((64, 64), 50.0)
kare[20:44, 20:44] = 150.0
Ixk, Iyk = sobel(kare)
Sk = yapi_tensoru(Ixk / 8, Iyk / 8, ("kutu", 5))
for ad, (y, x) in [("düz (8,8)", (8, 8)), ("düz (32,32)", (32, 32)), ("kenar (32,20)", (32, 20)),
                   ("kenar (20,32)", (20, 32)), ("köşe (20,20)", (20, 20)), ("köşe (43,43)", (43, 43))]:
    M = np.array([[Sk[0][y, x], Sk[1][y, x]], [Sk[1][y, x], Sk[2][y, x]]])
    l1, l2 = np.linalg.eigvalsh(M)[::-1]
    print(f"  {ad:14s} lambda1 = {l1:9.1f}  lambda2 = {l2:9.1f}  Harris = {harris(M[0, 0], M[0, 1], M[1, 1]):12.1f}  "
          f"Shi-Tomasi = {shi_tomasi(M[0, 0], M[0, 1], M[1, 1]):8.1f}")

baslik("7c. Harris: NumPy ile cv2.cornerHarris oranı (building.jpg, float32, blockSize=3, ksize=3, k=0.05)")
b32 = bina.astype(np.float32)
Ixb, Iyb = sobel(bf)
Sb = yapi_tensoru(Ixb / 8, Iyb / 8, ("kutu", 3))
R_np = harris(*Sb, k=0.05)
R_cv = cv2.cornerHarris(b32, blockSize=3, ksize=3, k=0.05).astype(np.float64)
ic = (slice(3, -3), slice(3, -3))
buyuk = np.abs(R_np[ic]) > 1e-3 * np.abs(R_np).max()
oran = R_cv[ic][buyuk] / R_np[ic][buyuk]
print(f"oran R_cv / R_numpy: medyan {np.median(oran):.6f}, en küçük {oran.min():.6f}, en büyük {oran.max():.6f}; "
      f"kuram (2/blockSize)^4 = {(2 / 3) ** 4:.6f}")
print(f"tüm görüntüde |R_cv - oran*R_np| / max|R_cv| = {np.abs(R_cv - (2 / 3) ** 4 * R_np).max() / np.abs(R_cv).max():.2e}")
R_cv8 = cv2.cornerHarris(bina, 3, 3, 0.05).astype(np.float64)
print(f"uint8 girdide ek ölçek: R_cv(uint8) / R_cv(float32) medyan = {np.median(R_cv8[ic][buyuk] / R_cv[ic][buyuk]):.4e}, "
      f"kuram 1/255^4 = {255.0 ** -4:.4e}")
ST_np = shi_tomasi(*Sb)
ST_cv = cv2.cornerMinEigenVal(b32, blockSize=3, ksize=3).astype(np.float64)
print(f"Shi-Tomasi: ST_cv / ST_numpy medyan = {np.median(ST_cv[ic][ST_np[ic] > 1] / ST_np[ic][ST_np[ic] > 1]):.6f}; "
      f"kuram (2/blockSize)^2 = {(2 / 3) ** 2:.6f}")

baslik("7d. NMS ile köşe seçimi (building.jpg)")
esik = 0.01 * R_np.max()
ham = (R_np > esik).sum()
k3, _ = nms_koseler(R_np, esik, r=1)
k5, _ = nms_koseler(R_np, esik, r=2)
print(f"R > 0.01 max: {ham} piksel | 3x3 NMS sonrası {len(k3)} köşe | 5x5 NMS sonrası {len(k5)} köşe")
tepe_cv = (R_cv == ndimage.maximum_filter(R_cv, 3, mode="nearest")) & (R_cv > 0.01 * R_cv.max())
print(f"aynı kural cv2.cornerHarris yanıtında: {tepe_cv.sum()} köşe; NumPy ile ortak {len(kume(k3) & kume(np.argwhere(tepe_cv)[:, ::-1]))}")

baslik("7e. Değişmezlik: tekrarlanabilirlik (SZ: 1.5 piksel içinde bulunma oranı)")


def harris_noktalari(img, n=300, sd=1.0, si=2.0, k=0.05):
    Ix, Iy = gauss_gradyan(img, sd)
    R = harris(*yapi_tensoru(Ix, Iy, ("gauss", si)), k=k)
    R[:12, :] = R[-12:, :] = R[:, :12] = R[:, -12:] = -np.inf     # kenar şeridini at
    nok, skor = nms_koseler(R, 0.0, r=2)
    return en_guclu(nok, skor, n), R


def tekrarlanabilirlik(nA, nB, donustur, sekilB, tol=1.5, pay=15):
    """A noktalarını B'ye taşı; B içinde kalanlardan B noktasına tol içinde olanların oranı."""
    p = donustur(nA.astype(np.float64))
    hB, wB = sekilB
    icte = (p[:, 0] > pay) & (p[:, 0] < wB - pay) & (p[:, 1] > pay) & (p[:, 1] < hB - pay)
    p = p[icte]
    if len(p) == 0:
        return 0.0, 0
    d = np.sqrt(((p[:, None, :] - nB[None, :, :].astype(np.float64)) ** 2).sum(-1)).min(1)
    return (d <= tol).mean(), len(p)


A = bf
nA, RA = harris_noktalari(A)
hA, wA = A.shape
# dönme 90 derece: (x, y) -> (y, W-1-x)  [np.rot90 saat yönünün tersine]
B = np.rot90(A).copy()
nB, _ = harris_noktalari(B)
r, n = tekrarlanabilirlik(nA, nB, lambda p: np.stack([p[:, 1], wA - 1 - p[:, 0]], 1), B.shape)
print(f"dönme 90 derece:            tekrarlanabilirlik {r:.3f} ({n} nokta)")
for aci in (30.0, 45.0):
    Mr = cv2.getRotationMatrix2D(((wA - 1) / 2, (hA - 1) / 2), aci, 1.0)
    B = cv2.warpAffine(A.astype(np.float32), Mr, (wA, hA), flags=cv2.INTER_CUBIC).astype(np.float64)
    nB, _ = harris_noktalari(B)
    gecerli = cv2.warpAffine(np.ones_like(A, np.float32), Mr, (wA, hA), flags=cv2.INTER_NEAREST) > 0
    gecerli = ndimage.binary_erosion(gecerli, iterations=15)
    nB = nB[gecerli[nB[:, 1], nB[:, 0]]]
    tA = lambda p, Mr=Mr: p @ Mr[:, :2].T + Mr[:, 2]
    pA = tA(nA.astype(np.float64))
    xi_, yi_ = np.round(pA).astype(int).T
    ok = (xi_ >= 0) & (xi_ < wA) & (yi_ >= 0) & (yi_ < hA)
    ok[ok] = gecerli[yi_[ok], xi_[ok]]
    r, n = tekrarlanabilirlik(nA[ok], nB, tA, B.shape)
    print(f"dönme {aci:.0f} derece:            tekrarlanabilirlik {r:.3f} ({n} nokta)")
# ışık: afin a I + b
a_, b_ = 0.6, 30.0
B = a_ * A + b_
nB, RB = harris_noktalari(B)
r, n = tekrarlanabilirlik(nA, nB, lambda p: p, B.shape)
ic = (slice(12, -12), slice(12, -12))
sec = np.abs(RA[ic]) > 1e-3 * np.abs(RA[ic]).max()
print(f"ışık 0.6 I + 30:            tekrarlanabilirlik {r:.3f}; R_B / R_A medyan {np.median(RB[ic][sec] / RA[ic][sec]):.6f} "
      f"(kuram a^4 = {a_ ** 4:.6f})")
T_mutlak = 0.01 * RA[ic].max()
print(f"  mutlak eşik (0.01 max R_A) ile köşe sayısı: A {len(nms_koseler(RA, T_mutlak, 2)[0])}, "
      f"B {len(nms_koseler(RB, T_mutlak, 2)[0])}; göreli eşik (0.01 max R_B) ile B {len(nms_koseler(RB, 0.01 * RB[ic].max(), 2)[0])}")
B = 255.0 * (A / 255.0) ** 0.5
nB, _ = harris_noktalari(B)
r, n = tekrarlanabilirlik(nA, nB, lambda p: p, B.shape)
print(f"ışık gama 0.5 (doğrusal değil): tekrarlanabilirlik {r:.3f}")
for olcek in (0.5, 0.75, 1.5):
    B = cv2.resize(A.astype(np.float32), None, fx=olcek, fy=olcek,
                   interpolation=cv2.INTER_AREA if olcek < 1 else cv2.INTER_CUBIC).astype(np.float64)
    nB, _ = harris_noktalari(B)                     # iki görüntüde aynı N = 300
    r, n = tekrarlanabilirlik(nA, nB, lambda p, o=olcek: (p + 0.5) * o - 0.5, B.shape)
    print(f"ölçek {olcek} (aynı sigma):      tekrarlanabilirlik {r:.3f} ({n} nokta)")
for olcek in (0.5, 0.75, 1.5):
    B = cv2.resize(A.astype(np.float32), None, fx=olcek, fy=olcek,
                   interpolation=cv2.INTER_AREA if olcek < 1 else cv2.INTER_CUBIC).astype(np.float64)
    nB, _ = harris_noktalari(B, sd=1.0 * olcek, si=2.0 * olcek)
    r, n = tekrarlanabilirlik(nA, nB, lambda p, o=olcek: (p + 0.5) * o - 0.5, B.shape)
    print(f"ölçek {olcek} (sigma da ölçekli): tekrarlanabilirlik {r:.3f} ({n} nokta)")

# ================================================================ 8. FAST
baslik("8. FAST: NumPy ile 16 piksellik çember testi, cv2.FastFeatureDetector ile karşılaştırma")
for t in (10, 20, 40):
    n_np, _ = fast_numpy(bina, t, nms=False)
    n_cv, _ = cv_fast(bina, t, nms=False)
    m_np, _ = fast_numpy(bina, t, nms=True)
    m_cv, _ = cv_fast(bina, t, nms=True)
    print(f"t={t}: NMS yok -> NumPy {len(n_np)}, cv2 {len(n_cv)}, ortak {len(kume(n_np) & kume(n_cv))} | "
          f"NMS var -> NumPy {len(m_np)}, cv2 {len(m_cv)}, ortak {len(kume(m_np) & kume(m_cv))}")
_, kp = cv_fast(bina, 20, nms=True)
m_np, sk_np = fast_numpy(bina, 20, nms=True)
skor_np = {tuple(p): s for p, s in zip(m_np.tolist(), sk_np.tolist())}
esit = sum(1 for k in kp if skor_np.get((round(k.pt[0]), round(k.pt[1]))) == int(k.response))
print(f"t=20 NMS: skor eşitliği {esit} / {len(kp)}")
# hızlı ön test: pusula pikselleri 0, 4, 8, 12 (1, 5, 9, 13 numaralı)
d = cember_farklari(bina)
t = 20
pus = d[[0, 4, 8, 12]]
on_gecer = ((pus > t).sum(0) >= 2) | ((pus < -t).sum(0) >= 2)
kose = ardisik_en_az(d > t) | ardisik_en_az(d < -t)
print(f"ön test (4 pusula pikselinden en az 2'si aynı yönde): geçen %{100 * on_gecer.mean():.1f}, "
      f"köşe olup ön testi geçemeyen {int((kose & ~on_gecer).sum())}")
on12 = ((pus > t).sum(0) >= 3) | ((pus < -t).sum(0) >= 3)
kose12 = ardisik_en_az(d > t, 12) | ardisik_en_az(d < -t, 12)
print(f"n=12 için ön test (en az 3'ü): geçen %{100 * on12.mean():.1f}, FAST-12 köşesi {int(kose12.sum())}, "
      f"ön testi geçemeyen köşe {int((kose12 & ~on12).sum())}")
# dönme altında FAST: 90 derece
nA_f, _ = fast_numpy(bina, 20)
nB_f, _ = fast_numpy(np.rot90(bina).copy(), 20)
r, n = tekrarlanabilirlik(nA_f, nB_f, lambda p: np.stack([p[:, 1], wA - 1 - p[:, 0]], 1), (wA, hA))
print(f"FAST t=20, dönme 90 derece: tekrarlanabilirlik {r:.3f} ({n} nokta)")

# ================================================================ 9. Kamera karesi: sayı ve süre
baslik("9. Kamera karesi yerine vtest.avi ilk karesi: köşe sayısı ve süre")
cap = cv2.VideoCapture(str(oku("vtest.avi")))
ok, kare_bgr = cap.read()
cap.release()
gri = cv2.cvtColor(kare_bgr, cv2.COLOR_BGR2GRAY)
gri32 = gri.astype(np.float32)
print(f"kare {gri.shape}, cv2 iş parçacığı {cv2.getNumThreads()}, ölçüm: 3 ısınma + 30 tekrar (NumPy: 2 + 20), medyan / p95")
fast_det = cv2.FastFeatureDetector_create(20, True, cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)


def harris_cv_sec():
    R = cv2.cornerHarris(gri32, 3, 3, 0.05)
    return nms_koseler(R, 0.01 * R.max(), 1)[0]


def harris_np_sec():
    Ix, Iy = sobel(gri)
    R = harris(*yapi_tensoru(Ix / 8, Iy / 8, ("kutu", 3)), 0.05)
    return nms_koseler(R, 0.01 * R.max(), 1)[0]


islemler = [
    ("cv2.Sobel x ve y", lambda: (cv2.Sobel(gri, cv2.CV_16S, 1, 0), cv2.Sobel(gri, cv2.CV_16S, 0, 1)), None, True),
    ("cv2.Canny (50,150)", lambda: cv2.Canny(gri, 50, 150), lambda r: int((r > 0).sum()), True),
    ("cv2.cornerHarris (yanıt)", lambda: cv2.cornerHarris(gri32, 3, 3, 0.05), None, True),
    ("cv2.cornerHarris + NMS", harris_cv_sec, len, True),
    ("cv2.goodFeaturesToTrack", lambda: cv2.goodFeaturesToTrack(gri, 0, 0.01, 1), len, True),
    ("cv2.FAST t=20 NMS", lambda: fast_det.detect(gri), len, True),
    ("NumPy Sobel x ve y", lambda: sobel(gri), None, False),
    ("NumPy Canny (50,150)", lambda: canny_numpy(gri, 50, 150), lambda r: int(r.sum()), False),
    ("NumPy Harris + NMS", harris_np_sec, len, False),
    ("NumPy FAST t=20 NMS", lambda: fast_numpy(gri, 20)[0], len, False),
]
sureler = {}
for ad, f, say, hizli in islemler:
    med, p95 = ms_olc(f, *((3, 30) if hizli else (2, 20)))
    sureler[ad] = med
    sonuc = f()
    s = "" if say is None else f"{say(sonuc):6d}"
    print(f"  {ad:26s} medyan {med:8.2f} ms   p95 {p95:8.2f} ms   sayı {s}")
print(f"25 FPS kare bütçesi 40 ms; cv2.FAST bütçenin %{100 * sureler['cv2.FAST t=20 NMS'] / 40:.2f}'i, "
      f"cv2.cornerHarris + NMS %{100 * sureler['cv2.cornerHarris + NMS'] / 40:.1f}'i")

# ================================================================ şekiller
kesit = (slice(60, 360), slice(250, 650))
gxs_, gys_ = sobel(bf)
fig, ax = plt.subplots(2, 3, figsize=(13, 6.6))
for a in ax.ravel():
    a.axis("off")
ax[0, 0].imshow(bina[kesit], cmap="gray"); ax[0, 0].set_title("building.jpg (kesit)")
ax[0, 1].imshow(np.hypot(gxs_, gys_)[kesit] / 8, cmap="magma"); ax[0, 1].set_title("|∇I| (Sobel / 8)")
ax[0, 2].imshow(zc_guclu[kesit], cmap="gray_r"); ax[0, 2].set_title("LoG σ=2 sıfır geçişi (gradyan > 4)")
ax[1, 0].imshow(e_np[kesit], cmap="gray_r"); ax[1, 0].set_title("Canny NumPy (σ=1,4; 50/150)")
ax[1, 1].imshow(e_cv[kesit], cmap="gray_r"); ax[1, 1].set_title("cv2.Canny (aynı girdi)")
ax[1, 2].imshow(tek_yuksek[kesit], cmap="gray_r"); ax[1, 2].set_title("tek eşik 150 (histerezis yok)")
plt.tight_layout()
plt.savefig(CIKTI / "0006_kenarlar.png", dpi=90)
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for ad, p in P.items():
    ax[0].plot(np.degrees(teta), yon_hatasi(p, 1.5, teta), label=ad)
ax[0].axhline(0, color="gray", lw=0.6)
ax[0].set_xlabel("gerçek yön θ (derece)"); ax[0].set_ylabel("yön hatası (derece)")
ax[0].set_title("Düzlem dalga, ω = 1,5 rad/piksel"); ax[0].legend(fontsize=8)
ss = np.array([r[0] for r in snr_tablo])
ax[1].plot(ss, [r[1] for r in snr_tablo], "o", label="ölçülen")
sg = np.linspace(0.8, 4.2, 50)
ax[1].plot(sg, 2 * hbas * sg / sn, "-", label="kuram 2hσ/σₙ")
ax[1].set_xlabel("σ (piksel)"); ax[1].set_ylabel("SNR"); ax[1].set_title("Gauss türevi: SNR σ ile doğrusal artar")
ax[1].legend()
plt.tight_layout()
plt.savefig(CIKTI / "0006_yon_ve_olcek.png", dpi=90)
plt.close()

Ixg, Iyg = sobel(gri)
Sg = yapi_tensoru(Ixg / 8, Iyg / 8, ("kutu", 3))
Rg = harris(*Sg, 0.05)
kh = nms_koseler(Rg, 0.01 * Rg.max(), 1)[0]
st = cv2.goodFeaturesToTrack(gri, 300, 0.01, 7).reshape(-1, 2)
kf = fast_det.detect(gri)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for a in ax:
    a.imshow(gri, cmap="gray"); a.axis("off")
ax[0].plot(kh[:, 0], kh[:, 1], "r+", ms=5); ax[0].set_title(f"Harris NumPy + 3×3 NMS: {len(kh)}")
ax[1].plot(st[:, 0], st[:, 1], "c+", ms=5); ax[1].set_title(f"Shi-Tomasi (goodFeaturesToTrack, en çok 300): {len(st)}")
pf = np.array([k.pt for k in kf])
ax[2].plot(pf[:, 0], pf[:, 1], "y.", ms=2); ax[2].set_title(f"FAST-9 t=20 NMS: {len(kf)}")
plt.tight_layout()
plt.savefig(CIKTI / "0006_koseler.png", dpi=80)
plt.close()
print("\nPNG:", ", ".join(p.name for p in sorted(CIKTI.glob("0006_*.png"))))
```

Gerçek çıktı (bu makinede çalıştırıldı):

```

=== 1. Elle örnek: 8x8 görüntü, sol üst 0, sağ alt 4x4 kare 8 ===
ölçeksiz Sobel (4,4): gx = 24.0  gy = 24.0
büyüklük L2 = 33.9411, L1 = 48, yön = 45.0 derece
cv2.Sobel ile en büyük fark: 0.0 0.0
Ix = Sobel_x / 8:
 [[0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 1. 0. 0. 0.]
 [0. 0. 0. 3. 3. 0. 0. 0.]
 [0. 0. 0. 4. 4. 0. 0. 0.]
 [0. 0. 0. 4. 4. 0. 0. 0.]
 [0. 0. 0. 4. 4. 0. 0. 0.]]
Iy = Sobel_y / 8:
 [[0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 3. 4. 4. 4.]
 [0. 0. 0. 1. 3. 4. 4. 4.]
 [0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0.]]
düz (1,1)    M = [0. 0. 0. 0.]  özdeğer = [0. 0.]  det = 0.0  iz = 0  Harris(k=0.05) = 0.0  min özdeğer = 0.0
kenar (6,4)  M = [96.  0.  0.  0.]  özdeğer = [ 0. 96.]  det = 0.0  iz = 96  Harris(k=0.05) = -460.8  min özdeğer = 0.0
köşe (4,4)   M = [52. 16. 16. 52.]  özdeğer = [36. 68.]  det = 2448.0  iz = 104  Harris(k=0.05) = 1907.2  min özdeğer = 36.0
satır 6: [0. 0. 0. 0. 8. 8. 8. 8.]  ikinci fark (x=1..6): [ 0.  0.  8. -8.  0.  0.]
sıfır geçişi (SZ 4.25): x_z = (3*-8 - 4*8) / (-8 - 8) = 3.50
cv2.Laplacian (ksize=1) satır 6: [ 0.  0.  0.  8. -8.  0.  0.  0.]
FAST elle: d_k = I_k - I_p = [50, 50, 50, 50, 50, 50, 50, 50, 50, 0, -40, 0, 0, 0, 30, 0]
  parlak (d > 20): [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0]  en uzun ardışık yay: 9
  cv2 FAST (t=20, NMS var) köşeler: [(4, 4), (4, 8), (6, 6)]  merkez skoru: [49.0]
  NumPy FAST merkez köşe mi?: True  skor: [49]
NMS: gx=30.0, gy=5.0: |gy| < tan22.5 |gx| ? 5.0 < 12.426 -> yatay sınıf, sol-sağ komşu; m=90, sol 70, sağ 85: 90 > 70 ve 90 >= 85 -> True
histerezis zinciri: [200, 120, 60, 40, 90, 30, 160]  aday (>50): [1, 1, 1, 0, 1, 0, 1]  güçlü (>150): [1, 0, 0, 0, 0, 0, 1]  bileşen: [1, 1, 1, 0, 2, 0, 3]  kalan: [1, 1, 1, 0, 0, 0, 1]

=== 2. Sobel ve Scharr: türev x düzgünleştirme ===
Sobel_x = [1,2,1]^T [-1,0,1]:
 [[-1.  0.  1.]
 [-2.  0.  2.]
 [-1.  0.  1.]]
Scharr_x = [3,10,3]^T [-1,0,1]:
 [[ -3.   0.   3.]
 [-10.   0.  10.]
 [ -3.   0.   3.]]
Sobel  NumPy - cv2 en büyük fark (building.jpg, (600, 868)): x 0.00e+00, y 0.00e+00
Scharr NumPy - cv2 en büyük fark (building.jpg, (600, 868)): x 0.00e+00, y 0.00e+00
en büyük |yön hatası| (derece), teta 0-90:
  çekirdek                w=0.5    w=1.0    w=1.5    w=2.0  
  merkezî fark (p=0)        0.608    2.580    6.455   13.566
  p=1/6 ([1,4,1]/6)         0.005    0.089    0.519    2.073
  Scharr (p=3/16)           0.071    0.238    0.310    0.326
  Sobel (p=1/4)             0.301    1.240    2.933    5.613
  w=0.5: hatayı en küçükleyen p = 0.1681
  w=1.0: hatayı en küçükleyen p = 0.1723
  w=1.5: hatayı en küçükleyen p = 0.1798
  w=2.0: hatayı en küçükleyen p = 0.1909
  sentetik dalga w=1, teta=30: merkezî fark ölçülen yön = 32.185, çözümleme = 32.185
  sentetik dalga w=1, teta=30: Sobel        ölçülen yön = 28.915, çözümleme = 28.915
  sentetik dalga w=1, teta=30: Scharr       ölçülen yön = 29.793, çözümleme = 29.793

=== 3. Gradyan büyüklüğü ve yönü (building.jpg, Sobel / 8) ===
L1 / L2 oranı: en küçük 1.0000, en büyük 1.4142 (kuram 1 ve sqrt2 = 1.4142), ortalama 1.2427
güçlü gradyan (> 20) yön dağılımı, 0-180 derece: yatay 19826  çapraz / 15879  dikey 30007  çapraz \ 6475

=== 4. Gauss'un türevi ve ölçek: gürültülü basamak kenarı ===
basamak yüksekliği h = 20.0, gürültü std = 10.0; kenar x = 127.5
sigma=1.0: gürültü std ölçülen 1.9975, ayrık kuram 1.9940, sürekli kuram 1.9947 | tepe 7.2669 (sürekli 7.9788) | SNR ölçülen 3.64, kuram 2hs/sn = 4.00 | konum ort 127.431, std 2.146 (kuram sqrt6 sn/(4h) = 0.306)
sigma=2.0: gürültü std ölçülen 0.5054, ayrık kuram 0.4997, sürekli kuram 0.4987 | tepe 3.8909 (sürekli 3.9894) | SNR ölçülen 7.70, kuram 2hs/sn = 8.00 | konum ort 127.453, std 0.344 (kuram sqrt6 sn/(4h) = 0.306)
sigma=4.0: gürültü std ölçülen 0.1278, ayrık kuram 0.1251, sürekli kuram 0.1247 | tepe 1.9729 (sürekli 1.9947) | SNR ölçülen 15.44, kuram 2hs/sn = 16.00 | konum ort 127.434, std 0.292 (kuram sqrt6 sn/(4h) = 0.306)
4 piksel genişlikte çizgi, sigma=1.0: |gx| tepeleri x = [29, 33]
4 piksel genişlikte çizgi, sigma=2.0: |gx| tepeleri x = [29, 34]
4 piksel genişlikte çizgi, sigma=4.0: |gx| tepeleri x = [27, 36]

=== 5. Laplace, LoG ve sıfır geçişi ===
5 noktalı Laplace NumPy - cv2.Laplacian(ksize=1) en büyük fark: 0.0
LoG sigma=1.0: boyut (9, 9), ham toplam -1.44e-04, merkez -0.3183 (kuram -1/(pi s^4) = -0.3183); Laplace(G*I) ile korelasyon 0.99851
LoG sigma=2.0: boyut (17, 17), ham toplam -1.73e-04, merkez -0.0199 (kuram -1/(pi s^4) = -0.0199); Laplace(G*I) ile korelasyon 0.99979
bulanık basamak (sigma 1.5) gerçek kenar 20.3: işaret değişimi 20-21, S = 0.6243, -1.3412, x_z = 20.3176, hata +0.0176
LoG(sigma=2) sıfır geçişi pikseli: hepsi 110891 (%21.3), gradyan > 4 olanlar 39922 (%7.7)

=== 6. Canny: NumPy ve cv2.Canny ===
1. adım: cv2.GaussianBlur(sigma=1.4) -> uint8; her iki sürüm aynı girdiyi alır
L2gradient=False eşik (50,150): NMS sonrası tepe 108254, aday 44198, güçlü 22106, kenar NumPy 31227, cv2 31227, iç bölgede farklı piksel 0
L2gradient=False eşik (100,200): NMS sonrası tepe 108254, aday 29624, güçlü 16370, kenar NumPy 23220, cv2 23220, iç bölgede farklı piksel 0
L2gradient=True  eşik (50,150): NMS sonrası tepe 113381, aday 39414, güçlü 18440, kenar NumPy 27618, cv2 27618, iç bölgede farklı piksel 0
L2gradient=True  eşik (100,200): NMS sonrası tepe 113381, aday 26044, güçlü 12438, kenar NumPy 19834, cv2 19834, iç bölgede farklı piksel 0
1 piksel toleransla NumPy kenarlarının cv2 kenarına yakınlığı: %100.00
tek eşik 150: 22106 piksel, 796 parça | histerezis (50,150): 31227 piksel, 459 parça | tek eşik 50: 44198 piksel, 2276 parça
gürültü std 8 eklenmiş: düzgünleştirmesiz 89649 kenar pikseli, sigma 1.4 ile 31465

=== 7a. Taylor yaklaşımı: E(du) = sum w [I(x+du) - I(x)]^2  ile  du^T M du ===
M (köşe, 11x11 pencere, analitik gradyan):
 [[3618.7051 2183.2577]
 [2183.2577 3618.7051]]
M özdeğerleri: [1435.4474 5801.9629]
  du = (0.1, 0.0): E gerçek     36.185, ikinci derece du^T M du     36.187, oran 1.0001
  du = (0.25, 0.0): E gerçek    226.072, ikinci derece du^T M du    226.169, oran 1.0004
  du = (0.5, 0.0): E gerçek    903.115, ikinci derece du^T M du    904.676, oran 1.0017
  du = (0.5, 0.5): E gerçek   3029.122, ikinci derece du^T M du   2900.981, oran 0.9577
  du = (0.5, -0.5): E gerçek    716.343, ikinci derece du^T M du    717.724, oran 1.0019
  du = (1.0, 0.0): E gerçek   3593.621, ikinci derece du^T M du   3618.705, oran 1.0070
  du = (2.0, 0.0): E gerçek  14067.481, ikinci derece du^T M du  14474.821, oran 1.0290
  du = (4.0, 0.0): E gerçek  51109.439, ikinci derece du^T M du  57899.282, oran 1.1328

=== 7b. Özdeğerlerle düz, kenar, köşe (sentetik kare, Sobel/8, 5x5 kutu) ===
  düz (8,8)      lambda1 =       0.0  lambda2 =       0.0  Harris =          0.0  Shi-Tomasi =      0.0
  düz (32,32)    lambda1 =       0.0  lambda2 =       0.0  Harris =          0.0  Shi-Tomasi =      0.0
  kenar (32,20)  lambda1 =   25000.0  lambda2 =       0.0  Harris =  -31250000.0  Shi-Tomasi =      0.0
  kenar (20,32)  lambda1 =   25000.0  lambda2 =       0.0  Harris =  -31250000.0  Shi-Tomasi =      0.0
  köşe (20,20)   lambda1 =   15625.0  lambda2 =   10625.0  Harris =  131562500.0  Shi-Tomasi =  10625.0
  köşe (43,43)   lambda1 =   15625.0  lambda2 =   10625.0  Harris =  131562500.0  Shi-Tomasi =  10625.0

=== 7c. Harris: NumPy ile cv2.cornerHarris oranı (building.jpg, float32, blockSize=3, ksize=3, k=0.05) ===
oran R_cv / R_numpy: medyan 0.197531, en küçük 0.197516, en büyük 0.197536; kuram (2/blockSize)^4 = 0.197531
tüm görüntüde |R_cv - oran*R_np| / max|R_cv| = 2.24e-07
uint8 girdide ek ölçek: R_cv(uint8) / R_cv(float32) medyan = 2.3650e-10, kuram 1/255^4 = 2.3650e-10
Shi-Tomasi: ST_cv / ST_numpy medyan = 0.444444; kuram (2/blockSize)^2 = 0.444444

=== 7d. NMS ile köşe seçimi (building.jpg) ===
R > 0.01 max: 10941 piksel | 3x3 NMS sonrası 1432 köşe | 5x5 NMS sonrası 1019 köşe
aynı kural cv2.cornerHarris yanıtında: 1432 köşe; NumPy ile ortak 1432

=== 7e. Değişmezlik: tekrarlanabilirlik (SZ: 1.5 piksel içinde bulunma oranı) ===
dönme 90 derece:            tekrarlanabilirlik 1.000 (281 nokta)
dönme 30 derece:            tekrarlanabilirlik 0.974 (230 nokta)
dönme 45 derece:            tekrarlanabilirlik 0.965 (229 nokta)
ışık 0.6 I + 30:            tekrarlanabilirlik 1.000; R_B / R_A medyan 0.129600 (kuram a^4 = 0.129600)
  mutlak eşik (0.01 max R_A) ile köşe sayısı: A 686, B 342; göreli eşik (0.01 max R_B) ile B 686
ışık gama 0.5 (doğrusal değil): tekrarlanabilirlik 0.523
ölçek 0.5 (aynı sigma):      tekrarlanabilirlik 0.612 (250 nokta)
ölçek 0.75 (aynı sigma):      tekrarlanabilirlik 0.784 (269 nokta)
ölçek 1.5 (aynı sigma):      tekrarlanabilirlik 0.613 (300 nokta)
ölçek 0.5 (sigma da ölçekli): tekrarlanabilirlik 0.848 (250 nokta)
ölçek 0.75 (sigma da ölçekli): tekrarlanabilirlik 0.929 (269 nokta)
ölçek 1.5 (sigma da ölçekli): tekrarlanabilirlik 0.907 (300 nokta)

=== 8. FAST: NumPy ile 16 piksellik çember testi, cv2.FastFeatureDetector ile karşılaştırma ===
t=10: NMS yok -> NumPy 48690, cv2 48690, ortak 48690 | NMS var -> NumPy 9063, cv2 9063, ortak 9063
t=20: NMS yok -> NumPy 19142, cv2 19142, ortak 19142 | NMS var -> NumPy 3913, cv2 3913, ortak 3913
t=40: NMS yok -> NumPy 5456, cv2 5456, ortak 5456 | NMS var -> NumPy 1273, cv2 1273, ortak 1273
t=20 NMS: skor eşitliği 3913 / 3913
ön test (4 pusula pikselinden en az 2'si aynı yönde): geçen %19.6, köşe olup ön testi geçemeyen 0
n=12 için ön test (en az 3'ü): geçen %4.4, FAST-12 köşesi 6445, ön testi geçemeyen köşe 0
FAST t=20, dönme 90 derece: tekrarlanabilirlik 1.000 (3610 nokta)

=== 9. Kamera karesi yerine vtest.avi ilk karesi: köşe sayısı ve süre ===
kare (576, 768), cv2 iş parçacığı 16, ölçüm: 3 ısınma + 30 tekrar (NumPy: 2 + 20), medyan / p95
  cv2.Sobel x ve y           medyan     0.07 ms   p95     0.10 ms   sayı 
  cv2.Canny (50,150)         medyan     0.71 ms   p95     1.51 ms   sayı  30764
  cv2.cornerHarris (yanıt)   medyan     5.83 ms   p95     9.35 ms   sayı 
  cv2.cornerHarris + NMS     medyan    14.70 ms   p95    17.42 ms   sayı    406
  cv2.goodFeaturesToTrack    medyan    13.50 ms   p95    16.31 ms   sayı   1752
  cv2.FAST t=20 NMS          medyan     0.54 ms   p95     1.19 ms   sayı   2352
  NumPy Sobel x ve y         medyan    20.94 ms   p95    25.26 ms   sayı 
  NumPy Canny (50,150)       medyan    50.22 ms   p95    63.50 ms   sayı  30764
  NumPy Harris + NMS         medyan    98.02 ms   p95   117.29 ms   sayı    406
  NumPy FAST t=20 NMS        medyan   430.69 ms   p95   538.13 ms   sayı   2352
25 FPS kare bütçesi 40 ms; cv2.FAST bütçenin %1.35'i, cv2.cornerHarris + NMS %36.8'i

PNG: 0006_kenarlar.png, 0006_koseler.png, 0006_yon_ve_olcek.png
```

**Süre ölçümünün koşulu.** 3 ısınma + 30 tekrar (NumPy sürümlerinde 2 + 20); medyan ve p95. OpenCV 16 iş parçacığı kullandı. Ölçüm, makinede başka işler çalışırken alındı; sayılar bu makineye özgüdür ve çalıştırmadan çalıştırmaya oynar. Örneğin `cv2.Canny`'nin medyanı iki çalıştırmada 0,71 ve 1,33 ms, p95'i 1,51 ve 10,03 ms çıktı: kısa işlerde iş parçacığı zamanlaması p95'i şişirir. Sıralama değişmedi: FAST en hızlıdır; Harris yanıtı FAST'ten yaklaşık 10 kat yavaştır; NMS'yi SciPy ile yapmak Harris'in süresini iki buçuk katına çıkarır (5,83 → 14,70 ms). NumPy FAST yavaştır (431 ms), çünkü skor bütün pikseller için 16 yayda hesaplanır; OpenCV skoru yalnız köşelerde ve tam sayı aritmetiğiyle hesaplar.

**Okuma.** 25 FPS'lik bir IP kamerada 40 ms'lik bütçenin %1,35'i FAST'e, %36,8'i Harris + Python NMS'ye gider. Aynı karede FAST 2 352, Harris (3×3 NMS, 0,01 max) 406, `goodFeaturesToTrack` (`minDistance=1`) 1 752 nokta verir. Sayı karşılaştırılamaz: her yöntemin eşiği farklıdır. Şekil 8, Harris'in araç ve tabela gibi yüksek kontrastlı bölgelerde yoğunlaştığını, FAST'in çimdeki dokuda da nokta bulduğunu gösterir.

![building.jpg kesitinde gradyan büyüklüğü, LoG sıfır geçişleri, NumPy ve OpenCV Canny ile tek eşikli sonuç](gorsel/k2-sek-06.png)

*Şekil 6. `building.jpg` kesiti. Üstte: görüntü, |∇*I*|, LoG (*σ* = 2) sıfır geçişleri (gradyan > 4). Altta: NumPy Canny, `cv2.Canny` (aynı girdi; piksel piksel aynı) ve histerezissiz tek eşik 150: kenarlar kopuk.*

![Düzgünleştirme ağırlığına göre yön hatası ve Gauss türevinde SNR'ın sigma ile artışı](gorsel/k2-sek-07.png)

*Şekil 7. Solda: *ω* = 1,5 rad/piksel düzlem dalgada yön hatası. Merkezî fark ve Sobel ters işaretli hata yapar; Scharr en düz eğridir. Eğriler sin 4*θ* biçimindedir (Bölüm 2). Sağda: Gauss türevinde SNR; ölçülen noktalar 2*hσ*/*σ*ₙ doğrusunun biraz altında (yarım piksel örnekleme).*

![vtest.avi ilk karesinde Harris, Shi-Tomasi ve FAST köşeleri](gorsel/k2-sek-08.png)

*Şekil 8. `vtest.avi`'nin ilk karesi (kamera karesi yerine). Solda NumPy Harris + 3×3 NMS (406), ortada `goodFeaturesToTrack` (en çok 300, `minDistance=7`), sağda FAST-9, *t* = 20, NMS (2 352).*

### Sık yapılan hatalar

**Hata 1: Türevi uint8 çıktıyla almak.** Belirti: kenarların yalnız bir yanı görünür; karanlıktan aydınlığa geçişler var, tersi yok. Neden: `cv2.Sobel(img, cv2.CV_8U, 1, 0)` negatif değerleri 0'a kırpar, 255'in üstünü 255'e. Çözüm: çıktı derinliği `cv2.CV_16S`, `CV_32F` ya da `CV_64F`; görüntülemek için sonra `cv2.convertScaleAbs`.

**Hata 2: Canny'den önce düzgünleştirmemek.** Belirti: kenar haritası kumlu; binlerce kısa parça. Neden: `cv2.Canny` Gauss uygulamaz; 3×3 Sobel gürültüyü bastırmaya yetmez. Kod: gürültü std'si 8 olan karede 89 649'a karşı 31 465 kenar pikseli. Çözüm: önce `cv2.GaussianBlur(img, (0, 0), sigma)`; *σ*'yı gürültüye göre seç (Bölüm 4).

**Hata 3: Canny eşiklerini yanlış birimde düşünmek.** Belirti: aynı eşikle L2'ye geçince kenarlar azalır; normalleştirilmiş gradyanla seçilen eşik hiç kenar vermez. Neden: eşikler ölçeksiz Sobel birimindedir (birim gradyanın 8 katı) ve varsayılan L1'dir. L1 ≥ L2 olduğu için aynı eşik L2'de daha az piksel geçirir (kod: 31 227'ye karşı 27 618). Çözüm: ayarı (L1/L2) sabitle, eşiği o ayarda kalibre et.

**Hata 4: cornerHarris çıktısına mutlak eşik koymak.** Belirti: aynı eşik bir kamerada yüzlerce, öbüründe hiç köşe vermez; `uint8` ile `float32` girdi arasında sonuç uçar. Neden: *R*, kontrastın dördüncü kuvvetiyle ölçeklenir (*R*′ = *a*⁴*R*); OpenCV ayrıca `blockSize`'a ve girdi türüne bağlı ölçek uygular ((2/3)⁴, 1/255⁴). Çözüm: göreli eşik (0,01 max *R*) ya da en güçlü *N* köşe.

**Hata 5: Harris'i ölçeğe değişmez sanmak.** Belirti: kamera yakınlaştırınca (zoom) ya da nesne uzaklaşınca eşleşmeler kaybolur. Neden: pencere piksel cinsinden sabittir; ölçek değişince başka içerik görür. Kod: ölçek 0,5'te, aynı *σ* ile tekrarlanabilirlik 0,612; dönmede 0,97-1,00. Çözüm: ölçek uzayında dedektör (SIFT, Ders 0009) ya da piramit (Ders 0007).

**Hata 6: Korelasyon ile konvolüsyonu karıştırmak.** Belirti: *g*ₓ'in işareti ters; yön 180° kayık; Canny çapraz sınıfı yanlış köşegeni seçer. Neden: `cv2.filter2D` çekirdeği çevirmez, `scipy.ndimage.convolve` ve `scipy.signal.convolve2d` çevirir. Çözüm: kütüphaneyi değiştirince [−1, 0, 1]'in sonucunu bilinen bir basamakta denetle.

**Hata 7: y eksenini yukarı varsaymak.** Belirti: gradyan açısı ya da köşe yönü ayna görüntüsü gibi çıkar. Neden: görüntüde *y* aşağı artar; `atan2(g_y, g_x) > 0` ekranda saat yönüdür. Çözüm: açıyı yorumlarken ve çizerken bu kuralı açıkça yaz; çizimde `imshow` ile aynı eksen yönünü kullan.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Türev çekirdeği (1/2)[−1, 0, 1], dik yönde düzgünleştirme [*p*, 1 − 2*p*, *p*]. Düşük frekansta gradyan yön hatasını ikinci mertebede sıfırlayan *p* hangisidir?

a) *p* = 1/4 (Sobel)

b) *p* = 3/16 (Scharr)

c) *p* = 1/6

d) *p* = 0 (düzgünleştirme yok)

**Soru 2.** Bir penceredeki bütün gradyanlar aynı yönde (düz bir kenar). Harris (*k* = 0,05) ve Shi-Tomasi ne verir?

a) *R* > 0, Shi-Tomasi büyük

b) *R* < 0, Shi-Tomasi = 0

c) *R* = 0, Shi-Tomasi büyük

d) *R* > 0, Shi-Tomasi = 0

**Soru 3.** Görüntü *I*′ = 0,5 *I* + 40 olarak değişiyor. Harris yanıtı *R* ne olur?

a) *R*/2

b) Değişmez; *b* = 40 parlaklığı artırır

c) *R*/4

d) *R*/16

**Soru 4.** FAST'te *n* = 12 için ön test neden "4 pusula pikselinden en az 3'ü aynı yönde" der?

a) Pusula pikselleri 4 adım arayla durur; 12 ardışık piksellik her yay tam 3'ünü içerir

b) Pusula pikselleri en parlak piksellerdir

c) 3, deneyle bulunmuş bir sayıdır; kanıtı yoktur

d) Dördü de geçerse köşe kesinleşir, 3 yeterli bir yaklaşıktır

**Soru 5.** 2B Gauss türeviyle (kenar boyunca da aynı *σ* düzgünleştirme) bir basamak kenarı buluyorsun. *σ*'yı 2'den 4'e çıkarırsan ne olur?

a) SNR √2 kat artar, konum hatası √2 kat büyür

b) SNR değişmez, yalnız gürültü azalır

c) SNR 2 kat artar, konum hatası (küçük gürültüde) değişmez; yakın kenarlar karışır

d) SNR 4 kat artar, konum hatası yarıya iner

### Kendin yap

1. **Yön hatası, *ω* = 1.** Bölüm 2'nin kapalı formülüyle *ω* = 1 rad/piksel için merkezî fark, Sobel ve Scharr'ın en büyük yön hatasını derece olarak hesapla. Kod tablosuyla karşılaştır. Fark neden Scharr'da Sobel'den oransal olarak daha büyük? **Cevap:**  En büyük hata *ω*²|1/6 − *p*|/4 rad, *θ* = 22,5°'de. *ω* = 1: merkezî fark 1/24 rad = 2,387° (kod 2,580°); Sobel 1/4·1/12 = 1/48 rad = 1,194° (kod 1,240°); Scharr 1/4·1/48 = 1/192 rad = 0,298° (kod 0,238°). Formül yalnız *ω*² terimini tutar. Scharr'da bu terim küçük olduğu için atılan *ω*⁴ terimi oransal olarak büyüktür ve ters işaretlidir; gerçek hata formülün altında kalır. Denetim: `np.abs(yon_hatasi(0.25, 1.0, teta)).max()`.
2. **Harris'in *k* sınırı.** *k* = 0,04 ve *k* = 0,06 için *R* > 0 olan en büyük *λ*₁/*λ*₂ oranını bul. *k* = 1/4 olursa ne olur? Sonucu kodla denetle. **Cevap:**  *r*₊ = ((1 − 2*k*) + √(1 − 4*k*))/2*k* (Bölüm 9). *k* = 0,04: (0,92 + √(0,84))/0,08 = (0,92 + 0,9165)/0,08 = 22,96. *k* = 0,06: (0,88 + √(0,76))/0,12 = (0,88 + 0,8718)/0,12 = 14,60. *k* = 1/4: √(1 − 4*k*) = 0, *r*₊ = *r*₋ = 1. Yalnız *λ*₁ = *λ*₂ için *R* = 0, diğer her yerde *R* < 0: hiçbir köşe çıkmaz. Kod: `for r in (22.9, 23.0): print(harris(r, 0.0, 1.0, k=0.04))`; *M* = diag(*r*, 1) için işaret 22,9'da artı, 23,0'da eksi olmalıdır.
3. **1B Canny ödünleşimi.** Kenar boyunca düzgünleştirme yokken (1B sinyal, *I* = *h* **1**[*x* > 0] + *n*, süzgeç `g_σ′`) SNR'ı ve tepe konumunun std'sini *σ* cinsinden türet. *σ* dört katına çıkınca ikisi nasıl değişir? **Cevap:**  Bölüm 4'ün adımları, `∫ g_σ^2` çarpanı olmadan. Gürültü std'si `σ_n √(∫ g′^2) = σ_n/(2π^(1/4) σ^(3/2))`. SNR `= (h/(√(2π)σ))/(σ_n/(2π^(1/4) σ^(3/2))) = (√2/(π^(1/4)))h√σ/σ_n ≈ 1,062 h√σ/σ_n`. Konum: std(*n*′) = *σ*ₙ√(3/8√*πσ*⁵), |*r*′′(0)| = *h*/√(2*π*)*σ*³. std(*δ*) = *σ*ₙ√(3/8√*π*)√(2*π*) √*σ*/*h* = √(3√*π*/4)*σ*ₙ√*σ*/*h* ≈ 1,153 *σ*ₙ√*σ*/*h*. *σ* dört kat: SNR 2 kat iyileşir, konum hatası 2 kat kötüleşir. Bu, Canny'nin tespit ve konum ölçütleri arasındaki ödünleşimdir. 2B'de kenar boyunca düzgünleştirme ikisine de √*σ* kazandırır (Bölüm 4). Kodla denemek için kodun 4. bölümünde `ayrilabilir(gurultulu, d, g)` yerine `ayrilabilir(gurultulu, d, np.array([1.0]))` yaz.

**Medium yazısı fikri.** Başlık: "Sobel neden [1, 2, 1]? Bir köşe neden iki özdeğerdir?". Üç şekil: (1) Şekil 7'deki yön hatası eğrileri ve tek satırlık (*ω*²/4)(1/6 − *p*) sin 4*θ* formülü; (2) Şekil 4'teki özdeğer düzlemi ve elle örnekteki *M* = `[[52, 16], [16, 52]]`; (3) Şekil 8'deki üç dedektör ve "FAST 0,5 ms, Harris 5,8 ms" tablosu.

## Konu 3: Fourier dönüşümü, örnekleme ve piramitler

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0005).** `cv2.filter2D(img, -1, k)` konvolüsyon mu yapar, korelasyon mu? Konvolüsyon sonucu için ne yaparsın?

**Soru 2 (Ders 0005).** *σ*₁ = 3 ve *σ*₂ = 4 olan iki Gauss çekirdeği art arda uygulanıyor. Tek eşdeğer Gauss'un *σ*'sı nedir?

**Soru 3 (Ders 0006).** Türev almadan önce görüntü neden düzgünleştirilir?

### Neden gerekli

Görüntü işlemede birçok soru frekansla sorulunca kolaylaşır:

- **Hız.** 63×63 bir çekirdekle doğrudan konvolüsyon piksel başına 3969 çarpma ister. FFT ile maliyet çekirdek boyundan neredeyse bağımsızdır. Kodda 256×256 görüntüde doğrudan yol 150 ms, FFT 1,9 ms sürer.
- **Model girdisi.** 1920×1080 kare 640×360'a küçültülür. Ön süzgeç yoksa ince desenler (çit, tuğla, ekran) sahte dalgalara döner: örtüşme (aliasing). Model bu sahte deseni öğrenir ya da şaşırır.
- **Çok ölçekli arama.** Uzak araç küçük, yakın araç büyük görünür. Piramit aynı dedektörü her ölçekte çalıştırmayı ucuzlatır. Optik akış ve hizalama kabadan inceye gider (SZ §8.1.1).
- **IP kamera sorunları.** Direğe monteli kamera rüzgârda titrer; faz korelasyonu titreşimi alt piksel duyarlıkla ölçer. LED aydınlatma kayan deklanşörle yatay bantlar üretir; bantlar spektrumda tek bir tepedir ve çentik filtreyle silinir.

Bu derste kamera karesi yerine OpenCV örnek görüntüsü (`building.jpg`, `fruits.jpg`, `vtest.avi`) ve sentetik veri kullanılır. Sentetik veride gerçek değeri biliriz; her yöntemin hatasını ölçeriz.

### Sezgi

Bir ses kaydını düşün. Kulak onu zamanda duyar; ekolayzır onu frekans bantlarında gösterir. İki gösterim aynı bilgiyi taşır. Fourier dönüşümü bu çeviriyi yapar: her sinyali farklı frekanstaki sinüslerin toplamı olarak yazar.

Sinüsün özel bir yanı vardır. Doğrusal ve kaydırmaya değişmez bir filtreden (Ders 0005) sinüs geçirirsen çıkışta aynı frekansta bir sinüs alırsın. Yalnız genliği ve fazı değişir (SZ (3.48), Şekil 3.24). Filtre bu yüzden her frekansta tek bir karmaşık sayıyla tanımlanır: genlik kazancı ve faz kayması. Bu tabloya filtrenin Fourier dönüşümü denir (SZ (3.51)). Konvolüsyon böylece frekans başına tek çarpmaya iner.

Örnekleme tersini yapar ve bilgi kaybettirir. Piksel ızgarası ancak piksel başına yarım devire kadar olan dalgaları ayırt eder. Daha hızlı bir dalga, örnek noktalarında daha yavaş bir dalgayla aynı değerleri verir. Şekil 1 bunu gösterir: iki farklı kosinüs aynı siyah noktalardan geçer. Bu "takma ad" (alias) etkisine örtüşme denir.

![Frekansı 0,75 ve 0,25 devir/örnek olan iki kosinüsün aynı örneklerden geçmesi](gorsel/k3-sek-01.png)

*Şekil 1. Örnekleme hızı 1 örnek/piksel. Nyquist sınırı 0,5 devir/piksel. 0,75'lik dalga sınırı aşar ve 0,25'lik dalgayla aynı örnekleri verir (SZ Şekil 2.24'e benzer: kitapta *f* = 3/4 ve 5/4 sinüsleri 2 hızıyla örneklenir; burada örnekleme hızı 1, frekanslar 0,25 ve 0,75). Örneklerden hangisinin gerçek olduğu anlaşılamaz.*

Piramit bu iki fikri birleştirir. Önce yüksek frekansı sil (düzgünleştir), sonra her ikinci pikseli at. Kalan görüntü yarı boyutta ve örtüşmesiz olur. Attığın ayrıntıyı ayrı bir katta sakla: bu Laplace piramididir. Tabandan başlayıp katları geri eklersen özgün görüntü hatasız döner.

### Matematik: adım adım

**Gösterim.** *x*ₙ, *n* = 0, …, *N* − 1 ayrık sinyaldir. *X*ₖ onun DFT'sidir. *j* sanal birimdir (*j*² = −1); *i* yerine *j* kullanırız, çünkü *i* indis olarak lazım (SZ §3.4 aynı kuralı izler). *ω* açısal frekanstır (radyan/örnek), *f* = *ω*/2*π* devir/örnektir. *z̄* ya da *z*\* karmaşık eşleniktir. ∗ konvolüsyondur. `W_N = e^(−j2π/N)`. Metinde ondalık ayırıcı virgüldür; kod çıktısında noktadır.

#### 1. Sinüsten DFT'ye: tanım, frekans, genlik ve faz

**Tanım.** *N* örnekli *x* sinyalinin DFT'si:

![Formül: X_k = \sum_{n=0}^{N-1} x_n\, e^{-j 2\pi k n / N}, \qquad k = 0, 1, \dots, N-1.](gorsel/k3-form-01.png)

![Türetme kartı: 1. Sinüsten DFT'ye: tanım, frekans, genlik ve faz](gorsel/k3-tur-01.png)

*Türetme kartı: Sinüsten DFT'ye: tanım, frekans, genlik ve faz (adımlar numaralı).*

**Dikkat: 1/N nereye konur.** SZ (3.54) ileri dönüşüme 1/*N* koyar: `H(k) = (1/N) Σ_x h(x)e^(−j2πkx/N)`. NumPy (`norm="backward"`, varsayılan) ve OpenCV `cv2.dft` ileri dönüşümde 1/*N* koymaz; 1/*N* tersine gider. Bu derste NumPy kuralını kullanıyoruz. Kitaptaki bir formülü koda geçirirken çarpanı denetle. Kural değişince konvolüsyon teoremi *N* çarpanı kazanır ya da kaybeder; Parseval'in sağındaki 1/*N* yer değiştirir.

#### 2. Ters DFT: diklik ispatı ve birimcil matris

**İddia.** `x_n = (1/N) Σ_(k=0)^(N−1) X_ke^(j2πkn/N)`.

![Türetme kartı: 2. Ters DFT: diklik ispatı ve birimcil matris](gorsel/k3-tur-02.png)

*Türetme kartı: Ters DFT: diklik ispatı ve birimcil matris (adımlar numaralı).*

#### 3. Özellikler: doğrusallık, kaydırma, gerçek sinyal simetrisi, Parseval

SZ Tablo 3.1 özellikleri listeler. Burada kullanacaklarımızı ispatlıyoruz. İndisler mod *N* alınır (dairesel).

![Türetme kartı: 3. Özellikler: doğrusallık, kaydırma, gerçek sinyal simetrisi, Parseval](gorsel/k3-tur-03.png)

*Türetme kartı: Özellikler: doğrusallık, kaydırma, gerçek sinyal simetrisi, Parseval (adımlar numaralı).*

#### 4. 2B DFT ve ayrılabilirlik

`N_y` satırlı, *N*ₓ sütunlu *f*(*y*, *x*) görüntüsü için (SZ (3.64), `1/(N_y N_x)` olmadan):

![Formül: F(k_y, k_x) = \sum_{y=0}^{N_y-1}\sum_{x=0}^{N_x-1} f(y,x)\, e^{-j2\pi\left(\frac{k_y y}{N_y} + \frac{k_x x}{N_x}\right)}.](gorsel/k3-form-02.png)

![Türetme kartı: 4. 2B DFT ve ayrılabilirlik](gorsel/k3-tur-04.png)

*Türetme kartı: 2B DFT ve ayrılabilirlik (adımlar numaralı).*

#### 5. FFT ve *O*(*N* ln *N*) maliyeti

Tanım her *k* için *N* çarpma ister: toplam *N*². Hızlı Fourier dönüşümü (Fast Fourier Transform, FFT) aynı sonucu *O*(*N* ln *N*) işlemle verir (SZ §3.4). *N* ikinin kuvveti olsun; Cooley-Tukey radix-2 türetmesi:

![Türetme kartı: 5. FFT ve O(N ln N) maliyeti](gorsel/k3-tur-05.png)

*Türetme kartı: FFT ve O(N ln N) maliyeti (adımlar numaralı).*

![N=4 için radix-2 FFT kelebek şeması ve x=[1,2,3,4] sayıları](gorsel/k3-sek-02.png)

*Şekil 2. *N* = 4 için radix-2 FFT, *x* = [1, 2, 3, 4]. Birinci katta çift (*x*₀, *x*₂) ve tek (*x*₁, *x*₃) çiftlerin 2 noktalı DFT'si: toplam ve fark. İkinci katta *X*ₖ = *E*ₖ + *W*₄ᵏ*O*ₖ, *X*ₖ₊₂ = *E*ₖ − *W*₄ᵏ*O*ₖ. Örnek: *X*₁ = −2 + (−*j*)(−2) = −2 + 2*j*. Sonuç Elle örnek'teki tanımdan bulunanla aynıdır.*

*N* ikinin kuvveti değilse FFT kütüphaneleri karışık tabanlı (mixed-radix) algoritma kullanır. *N*'nin asal çarpanları küçükse hızlıdır. OpenCV bunun için `cv2.getOptimalDFTSize` verir: verilen boydan büyük ya da eşit, 2, 3 ve 5 çarpanlı en küçük boy (OCV core).

#### 6. Konvolüsyon teoremi ve ispatı

**Dairesel konvolüsyon.** `y_n = (x ⊛ h)_n = Σ_{m=0..N−1} x_m h_{(n−m) mod N}`. Sinyal bir halka gibi sarılır: soldan taşan sağdan girer.

**Teorem.** *Y*ₖ = *X*ₖ*H*ₖ (SZ Tablo 3.1 "convolution").

![Türetme kartı: 6. Konvolüsyon teoremi ve ispatı](gorsel/k3-tur-06.png)

*Türetme kartı: Konvolüsyon teoremi ve ispatı (adımlar numaralı).*

**Doğrusal konvolüsyon.** Görüntü filtrelemede istediğimiz doğrusal konvolüsyondur: taşan kısım sıfır sayılır. Uzunluğu *N*ₓ ve *N*ₕ olan iki dizinin doğrusal konvolüsyonu *N*ₓ + *N*ₕ − 1 uzunluğundadır.

![Türetme kartı: 6. Konvolüsyon teoremi ve ispatı](gorsel/k3-tur-07.png)

*Türetme kartı: Konvolüsyon teoremi ve ispatı (adımlar numaralı).*

**Korelasyon.** `c_n = Σ_m x_m h_{(m−n) mod N}` (*h* gerçek) için aynı adımlar `C_k = X_k · conj(H_k)` verir (SZ Tablo 3.1 "correlation", (8.18)). Kodda fark 9,55×10⁻¹². Faz korelasyonu bu biçimi kullanır.

#### 7. Büyük çekirdekte frekans alanı ne zaman hızlı

*N*×*N* görüntü, *k*×*k* çekirdek. İşlem sayısını karşılaştıralım.

- **Doğrudan.** Piksel başına *k*² çarp-topla: *N*²*k*². *k* iki katına çıkınca süre dört katına çıkar.
- **Ayrılabilir çekirdek** (Ders 0005): 2*N*²*k*. Gauss ayrılabilir; rastgele çekirdek değil.
- **FFT.** *P* = *N* + *k* − 1. Görüntünün ve çekirdeğin ileri FFT'si ve bir ters FFT: ≈ 3 *c* *P*² log₂(*P*²); artı *P*² karmaşık çarpma. *k* yalnız *P*'yi biraz büyütür; süre neredeyse sabittir. Çekirdek birçok görüntüde aynıysa FFT'si bir kez alınır: iki FFT kalır.

**Ölçüm** (kod 5. bölüm; 256×256, `cv2.setNumThreads(1)`, 2 ısınma + 20 tekrar, medyan). NumPy doğrudan yol (kaydır-topla, *k*² dilim) *k* = 3'te 0,33 ms, *k* = 63'te 150 ms. scipy `fftconvolve` 1,2-1,9 ms arasında, *k*'dan neredeyse bağımsız. Kesişim *k* ≈ 7-9 (ölçümden ölçüme değişir; bu çalıştırmada 7). `cv2.filter2D` *k* = 11'de 0,23 ms, *k* = 13'te 1,75 ms: süre sıçrar ve sonra düzleşir. Bu FFT'nin imzasıdır. OCV belgesi `filter2D`'nin yaklaşık 11×11 ve üstü çekirdekte DFT tabanlı algoritmaya geçtiğini yazar; ölçüm sıçramayı 11 ile 13 arasında gösterir. Ayrılabilir çekirdekte `sepFilter2D` *k* = 63'te bile 1,14 ms'dir.

> **Sonuç: frekans alanı ne zaman.** (1) Çekirdek büyük ve ayrılamaz (bulanıklık çekirdeği, öğrenilmiş şablon). (2) Aynı çekirdek çok görüntüye uygulanır. (3) Bütün kaydırmalar için korelasyon gerekir (şablon arama, faz korelasyonu). Küçük ya da ayrılabilir çekirdekte doğrudan yol kazanır. Ölçümler bu makineye özgüdür; başka işler aynı anda çalışırken alındı.

![Çekirdek boyuna göre konvolüsyon süresi](gorsel/k3-sek-03.png)

*Şekil 3. 256×256 görüntüde konvolüsyon süresi (log eksen). Doğrudan yol *k*² ile büyür. FFT yaklaşık sabittir. `cv2.filter2D` 11 ile 13 arasında DFT yoluna geçer.*

#### 8. Alçak, yüksek ve bant geçiren filtre

Frekans alanında filtre, her frekansı bir *H*(**ρ**) ile çarpar. `ρ = √(f_x^2 + f_y^2)` devir/piksel cinsinden radyal frekanstır.

- **Alçak geçiren (low-pass, AG).** Düşük frekansı geçirir. İdeal: *H* = 1 (`ρ ≤ ρ_c`), yoksa 0. Gauss: *H* = *e*^(−*ρ*²/(2*σ**f*²)).
- **Yüksek geçiren (high-pass, YG).** `H_YG = 1 − H_AG`. Uzayda *δ* − *g*: görüntüden bulanık hâlini çıkarmak. Keskinleştirme (unsharp mask) bunu görüntüye geri ekler (SZ (3.22), Tablo 3.2).
- **Bant geçiren (band-pass, BG).** İki alçak geçirenin farkı: `H_BG = e^(−ρ²/(2σ_2²)) − e^(−ρ²/(2σ_1²))`, *σ*₂ > *σ*₁. Uzayda iki Gauss'un farkıdır (DoG, SZ (3.84)). DC kazancı 1 − 1 = 0.

**İdeal filtre neden halkalanır.** İdeal AG frekansta bir kutudur. Kutunun ters dönüşümü sinc'tir (SZ (3.55)-(3.56)): sonsuz sayıda yan lobu vardır, bazıları negatiftir. Basamak kenarı sinc ile konvolüsyonda her iki yanda dalgalanır. Bu Gibbs olayıdır: aşma kesim frekansından bağımsız olarak yaklaşık %9'dur. Kodda %8,94. Gauss filtrenin uzay çekirdeği pozitiftir: çıktı girdinin ağırlıklı ortalamasıdır ve aşma yapamaz (kodda %0,00). Görüntüde ideal filtre kenarlarda hayalet çizgiler bırakır (Şekil 4).

**Uzay-frekans ilişkisi.** Bölüm 9'dan: uzayda *σ* olan Gauss frekansta `e^(−σ^2ω^2/2)`'dir. *ω* = 2*πρ* koy: *e*^(−(2π*σ*)²*ρ*²/2). O hâlde `σ_f = 1/(2πσ)`. Kodda `σ_f = 0,06` için *σ* = 2,6526 piksel; `cv2.GaussianBlur` ile iç bölge farkı en çok 0,005 gri düzey.

![Frekans alanında alçak, yüksek ve bant geçiren filtre](gorsel/k3-sek-04.png)

*Şekil 4. Üst: girdi, log genlik spektrumu (merkez DC; çizgiler kenarlara dik ışınlar), ideal AG (kenarlarda halkalanma). Alt: Gauss AG, Gauss YG (yalnız kenar ve doku), Gauss BG (orta ölçekli yapı). Enerji oranları: ideal AG 0,9925; Gauss AG 0,9678; YG 0,0111; BG 0,0187.*

![İki görüntünün genlik ve fazının takası](gorsel/k3-sek-05.png)

*Şekil 5. Genlik ve faz takası. |*A*| + faz(*B*) meyveye, |*B*| + faz(*A*) binaya benzer. Yapıyı faz taşır.*

#### 9. Gauss'un Fourier dönüşümü Gauss'tur

**İddia** (SZ (3.58) ve Tablo 3.2). `G(x) = (1/√(2π)σ)e^(−x^2/(2σ^2))` için `Ĝ(ω) = ∫_(−∞)^(∞) G(x) e^(−jωx) dx = e^(−σ^2ω^2/2)`. Sürekli dönüşüm SZ (3.53)'tür. Varsayım: *σ* > 0; *G* ve *xG* mutlak integrallenebilir, bu yüzden integral altında türev alınabilir.

![Türetme kartı: 9. Gauss'un Fourier dönüşümü Gauss'tur](gorsel/k3-tur-08.png)

*Türetme kartı: Gauss'un Fourier dönüşümü Gauss'tur (adımlar numaralı).*

**Sonuçlar.** (1) Frekanstaki genişlik 1/*σ*'dır: uzayda geniş Gauss frekansta dardır (SZ: "width *σ*⁻¹"). (2) İki Gauss'un konvolüsyonu, dönüşümlerin çarpımıdır: `e^(−σ_1²ω²/2) · e^(−σ_2²ω²/2) = e^(−(σ_1²+σ_2²)ω²/2)`. Varyanslar toplanır (Ders 0005). (3) Gauss pozitif ve tek tepelidir; dönüşümü de öyle. Bu yüzden halkalanma yapmaz.

**Ayrık durum.** Örneklenmiş Gauss'un DFT'si, sürekli dönüşümün 2*π* aralıklı kopyalarının toplamıdır (Bölüm 10, adım 4). *σ* büyükse kopyalar örtüşmez. Kodda *σ* = 3'te formülden sapma 1,7×10⁻¹⁶. *σ* = 1'de *ω* = *π*'deki kazanç kuramın tam iki katıdır (0,0144'e karşı 0,0072): *ω* = *π*'ye *ω* = −*π* kopyası eşit katkı verir. *σ* = 0,5'te sapma 0,28'dir. *σ* < 1 piksellik ayrık Gauss frekansta Gauss değildir.

**Binom çekirdeği.** [1, 1]/2'nin dönüşümü `(1 + e^(−jω))/2 = e^(−jω/2) cos(ω/2)`. Dört kez konvolüsyon [1, 4, 6, 4, 1]/16'yı verir. Merkezlenince faz çarpanı düşer: *B*(*ω*) = cos⁴(*ω*/2) = ((1 + cos *ω*)/2)². *ω* = *π*/2'de 0,25; *ω* = *π*'de 0. Varyansı 1'dir. Kodda fark 2,2×10⁻¹⁶. Bu çekirdek Gauss piramidinin süzgecidir (Bölüm 13).

#### 10. Örnekleme, Nyquist sınırı ve örtüşme

![Türetme kartı: 10. Örnekleme, Nyquist sınırı ve örtüşme](gorsel/k3-tur-09.png)

*Türetme kartı: Örnekleme, Nyquist sınırı ve örtüşme (adımlar numaralı).*

**Seyreltme (decimation).** Her *r*'inci pikseli tutmak, örnekleme hızını 1/*r*'ye indirir. Yeni Nyquist sınırı özgün piksel cinsinden 0,5/*r* devirdir. 0,5/*r* ile 0,5 arasındaki bütün bileşenler katlanır ve düşük frekansa sahte desen olarak iner.

![Bölge plakasının dört kat küçültülmesinde örtüşme](gorsel/k3-sek-06.png)

*Şekil 6. Bölge plakası (zone plate): faz *αr*², *α* = *π*/512; yerel frekans *f*(*r*) = *αr*/*π* = *r*/512 devir/piksel, merkezden kenar ortasına (*r* = 256) 0'dan 0,5'e doğrusal artar. Köşelerde (*r* > 256) özgün görüntü de örtüşür; kenar ortalarındaki halkalar bundandır. 4 kat küçültmede yeni sınır 0,125'tir. İdeal sonuç: orta halkalar kalır, dışı düz gri olur. Doğrudan seyreltme ve `INTER_LINEAR` dışarıda sahte halkalar üretir. Gauss *σ* = 2,73 ve iki kez `pyrDown` neredeyse temizdir.*

#### 11. Küçültmeden önce düzgünleştirme kuralı

Kural (SZ §3.5.2, (3.80)): önce alçak geçiren filtre uygula, sonra her *r*'inci örneği tut: `g(i, j) = Σ_(k,l) f(k, l) h(ri − k, rj − l)`. Pratikte filtre yalnız tutulacak noktalarda hesaplanır. Gauss için *σ*'yı türetelim:

![Türetme kartı: 11. Küçültmeden önce düzgünleştirme kuralı](gorsel/k3-tur-10.png)

*Türetme kartı: Küçültmeden önce düzgünleştirme kuralı (adımlar numaralı).*

**Ölçüm** (kod 9. bölüm). Korunan RMS: tam çözünürlükte *r* < 24 bölgesinde (*f* < 0,047) dalganın gücü (ideal 0,3700). Örtüşme RMS: 96 < *r* < 250 bölgesinde (*f* = 0,1875-0,49, yeni sınır 0,125'in üstü) kalan desen (ideal 0).

![Tablo](gorsel/k3-tab-01.png)

`INTER_LINEAR` küçültmede ön süzgeç yapmaz: her çıktı pikseli yalnız her eksende iki, toplam dört komşu kaynak pikselden hesaplanır. 4 kat küçültmede kaynak piksellerin çoğu hiç okunmaz. `INTER_AREA` kutu filtresidir: dönüşümü sinc'tir ve yan lobları örtüşmeyi tam kesmez. Modele girdi hazırlarken büyük oranlı küçültmede önce Gauss uygula ya da piramitle in.

#### 12. Ara değerleme: en yakın, iki doğrusal, iki kübik ve `INTER_AREA`

Büyütmede (ara değerleme, interpolation) ızgara arasındaki değerler tahmin edilir. Genel biçim SZ (3.78): *g*(*i*) = Σₖ *f*(*k*) *h*(*i* − *rk*). Her örneğe bir çekirdek kopyası koy, ağırlıklı topla. Ayrılabilir uygulamada önce satırlar, sonra sütunlar işlenir.

**Koordinat kuralı.** Hedef piksel *i*'nin kaynaktaki konumu *u* = (*i* + 0,5) *s* − 0,5, `s = N_(kaynak)/N_(hedef)`. Piksel merkezleri hizalanır. Kodumuz bu kuralla `cv2.resize`'ı 10⁻⁵ düzeyinde tutturur.

- **En yakın komşu.** Çekirdek kutudur. OpenCV `INTER_NEAREST` indisi ⌊*i* *s*⌋ alır; kodda fark tam 0. Bu kural merkezleri hizalamaz: görüntü yaklaşık yarım hedef pikseli (*s*/2 kaynak pikseli) sağa-aşağı kayar. `INTER_NEAREST_EXACT` merkeze yakındır; ⌊(*i* + 0,5)*s*⌋ ile indislerin %85,6-97,5'i aynı, kalanlar 1 indis farklı (sabit noktalı hesap). İki bayrağın çıktısı 64→40'ta piksellerin %89,9'unda farklıdır.
- **İki doğrusal (bilinear).** Çekirdek çadırdır (tent, SZ (3.57)): *h*(*t*) = max(0, 1 − |*t*|). İki komşuyu 1 − *t* ve *t* ile ağırlıklandırır. Sürekli ama türevi kırıklıdır.
- **İki kübik (bicubic).** SZ (3.79):

![Formül: h(t) = \begin{cases} 1 - (a + 3)|t|^2 + (a + 2)|t|^3, & |t| < 1,\\ a(|t| - 1)(|t| - 2)^2, & 1 \le |t| < 2,\\ 0, & \text{diğer}. \end{cases}](gorsel/k3-form-03.png)

**Kübik çekirdeğin türetmesi.** İki parça kübik: iç *p*(*t*) = *A* + *Bt* + *Ct*² + *Dt*³ (0 ≤ *t* < 1), dış *q*(*t*) (1 ≤ *t* < 2). *h* çifttir; *t* ≥ 0 yeter.

![Türetme kartı: 12. Ara değerleme: en yakın, iki doğrusal, iki kübik ve INTER_AREA](gorsel/k3-tur-11.png)

*Türetme kartı: Ara değerleme: en yakın, iki doğrusal, iki kübik ve INTER\_AREA (adımlar numaralı).*

**`INTER_AREA`.** Küçültmede her hedef piksel, kaynakta kapladığı alanın ağırlıklı ortalamasıdır. Tam sayı oranda bu blok ortalamasıdır: kodda 2 ve 4 kat için fark tam 0. Oran tam sayı değilse kesirli örtüşme alanları ağırlık olur; ortalama korunur (64→48'de 180,2083 → 180,2083). OCV belgesine göre büyütmede `INTER_NEAREST`'e benzer davranır.

**Kalite** (kod 10. bölüm; 512 → 128 → 512, PSNR): `INTER_NEAREST` 22,94 dB; `INTER_LINEAR` 24,65 dB; `INTER_CUBIC` 26,14 dB; `INTER_LANCZOS4` 26,28 dB. Kübikte *a* = −0,5: 25,90 dB.

![Ara değerleme çekirdekleri ve 8 kat büyütülmüş kesit](gorsel/k3-sek-07.png)

*Şekil 7. Solda çekirdekler: kutu, çadır, üç kübik. Kübiklerin negatif lobu keskinliği artırır. Sağda 8 kat büyütme: en yakın komşu bloklu, iki doğrusal yumuşak, iki kübik daha keskin.*

#### 13. Gauss piramidi

![Türetme kartı: 13. Gauss piramidi](gorsel/k3-tur-12.png)

*Türetme kartı: Gauss piramidi (adımlar numaralı).*

#### 14. Laplace piramidi ve geri kurma

![Türetme kartı: 14. Laplace piramidi ve geri kurma](gorsel/k3-tur-13.png)

*Türetme kartı: Laplace piramidi ve geri kurma (adımlar numaralı).*

![Laplace piramidi analiz ve geri kurma şeması](gorsel/k3-sek-08.png)

*Şekil 8. Laplace piramidi. Analizde her kat *G*ₗ'den, bir üst katın genişletilmiş hâli çıkarılır. Geri kurmada aynı genişletme eklenir. İki yönde aynı işlem kullanıldığı için geri kurma süzgeçten bağımsız olarak hatasızdır.*

![Gauss ve Laplace piramidi katları](gorsel/k3-sek-09.png)

*Şekil 9. Üstte Gauss piramidi (512 → 32). Altta Laplace katları: *L*₀ ince kenarlar, *L*₃ kaba yapı. Son panel geri kurulan görüntü (hata 1,5×10⁻⁵). Katların RMS değeri 10,06; 15,28; 21,68; 25,88.*

**Kullanım.** Kabadan inceye hizalama ve optik akış (SZ §8.1.1): en küçük katta büyük kayma küçük görünür; bulunan kayma iki katına çıkarılıp bir alt katta iyileştirilir. Çok ölçekli harmanlama (SZ §3.5.5): iki görüntünün Laplace katları ayrı ayrı birleştirilir; dikiş görünmez. Ders 0009'daki SIFT ölçek uzayı aynı fikri kullanır: her oktavda *s* = 3 ara ölçek (`k = 2^(1/3)`), alt örnekleme yalnız oktav geçişinde.

#### 15. Faz korelasyonu ile öteleme kestirimi

**Model.** *b*(**x**) = *a*(**x** − **d**): *b*, *a*'nın `d = (d_x, d_y)` kadar kaymış hâlidir. Kaydırma dairesel varsayılır.

![Türetme kartı: 15. Faz korelasyonu ile öteleme kestirimi](gorsel/k3-tur-14.png)

*Türetme kartı: Faz korelasyonu ile öteleme kestirimi (adımlar numaralı).*

**İşaret kuralı: deneyle doğrula.** SZ (8.17) ve (8.25) *I*₁(**x** + **u**) = *I*₀(**x**) kuralını ve `I_0 · conj(I_1)` çarpımını kullanır; açısal *ω* ile devir cinsinden 2*π* çarpanları aynı satırda karışır. Formülden işaret okumak hatalıdır. Kodda: `b = np.roll(a, (5, 3))` (aşağı 5, sağa 3) için `cv2.phaseCorrelate(a, b)` (3,0; 5,0) döndürür. Kural: `phaseCorrelate(a, b)` = *b*'nin *a*'ya göre `(d_x, d_y)` kayması. Bizim NumPy sürümümüz *BĀ* kullanır ve aynı sonucu verir.

**Alt piksel.** Kayma kesirliyse tepe komşu piksellere yayılır. OpenCV tepe çevresindeki 5×5 pencerenin ağırlıklı merkezini alır. Bizim sürümümüz de 5×5 merkez kullanır; `cv2.phaseCorrelate` ile farkı 9,9×10⁻¹⁴'tür, yani yöntem aynıdır. "Yanıt" (response) bu 5×5 penceredeki değerlerin toplamıdır. Tam kaymada 1'e yakındır; zayıf eşleşmede düşer. Yüzeyin başka yerlerinde negatif değerler olabildiği için 1'i biraz aşabilir (kodda 1,049).

**Pencere.** FFT görüntünün sağ kenarını sol kenarına yapıştırılmış sayar. Gerçek kaydırma dairesel değildir; kenarda sıçrama oluşur ve sahte tepe üretir. Hanning penceresi (`cv2.createHanningWindow`) kenarları sıfıra indirir (SZ (8.21), pencereli korelasyon). Kodda pencere tam sayı kaymada hatayı düşürür: (3, 5) için pencereli (3,001; 5,005), penceresiz (3,391; 4,790).

**Doğruluk sınırı.** 5×5 merkez kestiricisi kesirli kaymada tam sayıya doğru yanlıdır. Kodda (−7,25; 2,50) için `d_y = 2,163` (0,34 piksel hata); (0,40; −0,30) için *d*ₓ = 0,232. Sinc biçimli tepenin merkezi, ağırlık merkezinden farklıdır. Tipik hata 0,1-0,3 piksel düzeyidir.

**Ne zaman iyi.** SZ §8.1.2: beyazlatma dar bantlı gürültüyü (düşük frekans aydınlatma değişimi, tek frekanslı uğultu) bastırır. Bazı frekanslarda sinyal-gürültü oranı düşükse (bulanık, dokusuz görüntü) beyazlatma gürültüyü büyütür ve sonucu kötüleştirir. Dönme ve ölçek için log-kutupsal yeniden örnekleme gerekir (SZ (8.26)-(8.31)).

#### 16. Kamera titreşiminin ölçülmesi

Direğe monteli kamerada sahne durağandır; kayma bütün kareye yayılır. Yöntem:

![Türetme kartı: 16. Kamera titreşiminin ölçülmesi](gorsel/k3-tur-15.png)

*Türetme kartı: Kamera titreşiminin ölçülmesi (adımlar numaralı).*

**Ölçüm** (kod 12. bölüm). Sentetik titreşim: 40 kare, 𝒩(0, 1,5²) kayma, gürültü *σ* = 3. Gerçek RMS genlik 2,095 piksel, ölçülen 2,073. Kestirim RMS hatası 0,089 piksel. `vtest.avi` (durağan kamera, yürüyen insanlar) ilk 59 karede en büyük kayma |*d*ₓ| = 0,222, `|d_y| = 0,132`; yanıt medyanı 0,490. Aynı karelere yapay titreşim eklenince RMS hata 0,19 piksel. 576×768 karede `cv2.phaseCorrelate` 14,4 ms (medyan, p95 20,1 ms), NumPy sürümü 68,9 ms.

![Faz korelasyonu yüzeyi ve titreşim ölçümü](gorsel/k3-sek-10.png)

*Şekil 10. Solda faz korelasyonu yüzeyi: gerçek kayma (12,6; −9,1)'de tek keskin tepe. Sağda 40 karelik titreşim: çizgi gerçek, noktalar `cv2.phaseCorrelate` kestirimi.*

#### 17. Periyodik gürültü ve çentik filtre

**Titreyen ışık bantları.** Kayan deklanşörde (Ders 0003) satırlar sırayla pozlanır: *y*. satırın zamanı `t_y = y t_(satır)`. Işık *f* Hz ile titrerse (*L*(*t*) = *L*₀(1 + *m* sin 2*πft*)) *y*. satır `1 + m sin(2πf t_(satır)y)` çarpanını görür. Görüntüde periyodu `P = 1/(f t_(satır))` satır olan yatay bantlar oluşur. 512 satırlık görüntüde DFT indisi *k*₀ = 512/*P*.

![Türetme kartı: 17. Periyodik gürültü ve çentik filtre](gorsel/k3-tur-16.png)

*Türetme kartı: Periyodik gürültü ve çentik filtre (adımlar numaralı).*

**Ölçüm** (kod 13. bölüm, *m* = 0,15, iç bölge RMS hatası):

![Tablo](gorsel/k3-tab-02.png)

Log alanındaki çentik tabana çok yakındır: kalan 4,4'lük hata, çentiğin görüntünün kendi içeriğinden de o frekansları silmesidir. Doğrusal alanda kopyalar çentiğin dışına taşar. Şerit çentik görüntü içeriğini fazla siler. Bulanıklık bantlarla birlikte bütün ayrıntıyı siler ve hiç düzeltmemekten kötüdür.

> **Sonuç: 100 Hz bantları.** Şebeke titreşiminde *k*₀ = 2'dir; tepe DC'ye yapışıktır ve çentik gerçek aydınlatma değişimini de siler. Doğru çözüm kaynakta: pozlama süresini titreşim periyodunun tam katı yap (100 Hz için 10 ms). Satır bir tam periyodu topladığında sin teriminin integrali sıfırdır; bütün satırlar aynı ışığı görür (Alıştırma 3). IP kameralarda bu "anti-flicker 50 Hz" ayarıdır.

![Titreyen ışık bantları, spektrum ve çentik sonuçları](gorsel/k3-sek-11.png)

*Şekil 11. Soldan: 800 Hz LED titreşimiyle bantlı görüntü; spektrumun merkezi (`k_y = ±16`'da tepeler); doğrusal alanda nokta çentik (bant izleri kalır); log alanında çentik.*

### Elle örnek

*x* = [1, 2, 3, 4], *h* = [1, 1, 0, 0], *N* = 4. Her ara sonucu yazıyoruz. Kod 1. bölüm aynı sayıları basar.

#### Adım 1: DFT matrisi

`W_4 = e^(−j2π/4) = e^(−jπ/2) = −j`. *W*ₖₙ = (−*j*)ᵏⁿ. Kuvvetler: (−*j*)⁰ = 1, (−*j*)¹ = −*j*, (−*j*)² = −1, (−*j*)³ = *j*, sonra tekrar eder.

![Formül: W = \begin{pmatrix} 1 & 1 & 1 & 1 \\ 1 & -j & -1 & j \\ 1 & -1 & 1 & -1 \\ 1 & j & -1 & -j \end{pmatrix}.](gorsel/k3-form-04.png)

#### Adım 2: *X* = *Wx*

- *X*₀ = 1 + 2 + 3 + 4 = 10.
- *X*₁ = 1·1 + 2(−*j*) + 3(−1) + 4(*j*) = (1 − 3) + (−2*j* + 4*j*) = −2 + 2*j*.
- *X*₂ = 1 − 2 + 3 − 4 = −2.
- *X*₃ = 1 + 2*j* − 3 − 4*j* = −2 − 2*j*. Denetim: `X_3 = conj(X_1)` (gerçek sinyal simetrisi).

**Genlik ve faz.** |*X*₀| = 10, faz 0°. |*X*₁| = √(4 + 4) = 2,8284, faz atan2(2, −2) = 135°. |*X*₂| = 2, faz ±180° (kod −180 basar: sanal kısım −0). |*X*₃| = 2,8284, faz −135°.

#### Adım 3: *H* = *Wh*

*H*ₖ = 1 + (−*j*)ᵏ: *H*₀ = 2, *H*₁ = 1 − *j*, *H*₂ = 0, *H*₃ = 1 + *j*. *H*₂ = 0: iki örneklik ortalama en hızlı dalgayı (+, −, +, −) tamamen siler.

#### Adım 4: *Y* = *X*·*H*

- *Y*₀ = 10·2 = 20.
- *Y*₁ = (−2 + 2*j*)(1 − *j*) = −2 + 2*j* + 2*j* − 2*j*² = −2 + 4*j* + 2 = 4*j*.
- *Y*₂ = (−2)·0 = 0.
- *Y*₃ = (−2 − 2*j*)(1 + *j*) = −2 − 2*j* − 2*j* − 2*j*² = −4*j*.

#### Adım 5: ters DFT

*y*ₙ = (1/4) Σₖ *Y*ₖ *j*ᵏⁿ (`e^(j2π/4) = j`).

- *y*₀ = (1/4)(20 + 4*j* + 0 − 4*j*) = 5.
- *y*₁ = (1/4)(20 + 4*j*·*j* + 0 + (−4*j*)·*j*³) = (1/4)(20 − 4 + (−4*j*)(−*j*)) = (1/4)(20 − 4 − 4) = 3.
- *y*₂ = (1/4)(20 + 4*j*·*j*² + 0 + (−4*j*)·*j*⁶) = (1/4)(20 − 4*j* + 4*j*) = 5 (*j*² = *j*⁶ = −1).
- *y*₃ = (1/4)(20 + 4*j*·*j*³ + 0 + (−4*j*)·*j*⁹) = (1/4)(20 + 4 + 4) = 7 (*j*³ = −*j*, *j*⁹ = *j*).

**Tanımla denetim.** `y_n = x_n + x_{(n−1) mod 4}`: *y*₀ = 1 + 4 = 5 (sarma: *x*₋₁ = *x*₃), *y*₁ = 2 + 1 = 3, *y*₂ = 3 + 2 = 5, *y*₃ = 4 + 3 = 7. Teorem doğrulandı.

#### Adım 6: doğrusal konvolüsyon için sıfır dolgu

Doğrusal sonuç *N*ₓ + *N*ₕ − 1 = 4 + 2 − 1 = 5 uzunlukta: [1, 1 + 2, 2 + 3, 3 + 4, 4] = [1, 3, 5, 7, 4]. Dairesel sonuçta son 4, *y*₀'a sarılmıştı (1 + 4 = 5). *x*'i ve *h*'yi 5'e dolgula; FFT yolu [1, 3, 5, 7, 4] verir.

#### Adım 7: Parseval

Σ *x*² = 1 + 4 + 9 + 16 = 30. Σ |*X*|² = 100 + 8 + 4 + 8 = 120; 120/4 = 30. Eşit.

#### Adım 8: 1B faz korelasyonu

*b* = [4, 1, 2, 3]: *x*'in bir örnek sağa dairesel kayması (*d* = 1). Kaydırma özelliği: *B*ₖ = *X*ₖ(−*j*)ᵏ.

- *B*₀ = 10; *B*₁ = (−2 + 2*j*)(−*j*) = 2*j* − 2*j*² = 2 + 2*j*; *B*₂ = (−2)(−1) = 2; *B*₃ = (−2 − 2*j*)(*j*) = 2 − 2*j*.
- *BX̄*: 10·10 = 100; (2 + 2*j*)(−2 − 2*j*) = −(2 + 2*j*)² = −8*j*; 2·(−2) = −4; (2 − 2*j*)(−2 + 2*j*) = 8*j*.
- Genliğe böl: `C = [1, −j, −1, j] = (−j)^k = e^(−j2πk·1/4)`.
- Ters DFT: *c*₁ = (1/4)(1 + (−*j*)*j* + (−1)(−1) + *j*(−*j*)) = (1/4)(1 + 1 + 1 + 1) = 1. Diğerleri 0. Tepe *n* = 1 = *d*.

#### Adım 9: örtüşme

cos(2*π*·0,75 *n*), *n* = 0..7: cos(0) = 1, cos(1,5*π*) = 0, cos(3*π*) = −1, cos(4,5*π*) = 0, … cos(2*π*·0,25 *n*): 1, 0, −1, 0, … Aynı. 0,75 = 1 − 0,25 (Bölüm 10, adım 3).

#### Adım 10: kodla denetim

Kod 1. bölüm: `X = ['+10.000+0.000j', '-2.000+2.000j', '-2.000+0.000j', '-2.000-2.000j']`, `ifft(X*H) = [5. 3. 5. 7.]`, sıfır dolgulu FFT `[1. 3. 5. 7. 4.]`, `ifft(C) = [0. 1. -0. 0.]`. `np.fft.fft` ile fark 2×10⁻¹⁵.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-4/kod/0007_fourier_piramit.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0007_fourier_piramit.py`. Yalnız CPU, yaklaşık 16-21 saniye. Tohum sabit (`default_rng(0)`); süreler dışında çıktı her çalıştırmada aynı. Ortam: Python 3.12, NumPy 2.5.5, SciPy 1.18.1, OpenCV contrib 5.1.0, Matplotlib 3.11.2. Girdi: `asama-4/veri/opencv/` altında `building.jpg`, `fruits.jpg`, `vtest.avi`; dosya yoksa kod indirme adresini yazar. Süre ölçümü: 2 ısınma + 20 tekrar, medyan ve p95; ölçüm sırasında makinede başka işler de çalışıyordu.

**Yardımcı fonksiyonlar.**

- `dft_matrisi(N)`: `np.outer(n, n)` ile *kn* tablosu, sonra `e^(−j2πkn/N)`. Bölüm 1'in tanımı.
- `olc(f)`: 2 ısınma, 20 tekrar; `time.perf_counter` farkı ms; medyan ve 95. yüzdelik.
- `fft_r2(v)`: Bölüm 5'in özyinelemesi. `v[0::2]` çift, `v[1::2]` tek indisler; `w` dönme çarpanları; `np.concatenate([E + w*O, E - w*O])` kelebek çifti.
- `konv_kaydir_topla(img, ker)`: doğrudan konvolüsyon. Görüntü sıfırla dolgulanır; çevrilmiş çekirdeğin her elemanı bir kaydırılmış dilimle çarpılıp toplanır. *k*² dilim: maliyet *N*²*k*².
- `yeniden_1b`, `yeniden`: tek eksende yeniden örnekleme. *u* = (*i* + 0,5)*s* − 0,5; taban indis `floor(u)`, kesir *t*; komşular `np.clip` ile kenarda tekrarlanır. İki eksen art arda: ayrılabilirlik. `cekirdek_kubik` SZ (3.79)'u `np.where` ile yazar.
- `ayrilabilir`, `pyr_down`, `pyr_up`: `np.pad(..., mode="reflect")` (`BORDER_REFLECT_101`'in eşi) ve beş dilimin ağırlıklı toplamı. `pyr_down` sonra `[::2, ::2]` alır; `pyr_up` önce sıfır ekler, 2*b* ile süzer.
- `laplace_piramidi`, `geri_kur`: Bölüm 14'ün iki denklemi; `dstsize` ile boy eşlenir.
- `faz_korelasyonu(a, b)`: Hanning penceresi, *BĀ*/|*BĀ*|, ters FFT, `argmax`, 5×5 ağırlıklı merkez, dairesel indisi işaretliye çevirme.
- `kaydir(img, dx, dy)`: `warpAffine` ile kesirli öteleme (iki kübik, yansıtmalı kenar). Kesit sonra alınır: kaydırma dairesel değildir.
- `centik(merkezler, sx, sy)`: Bölüm 17'nin Gauss çukurlarının çarpımı.

**Bölümler.** 1: elle örnek. 2: DFT tanımı, ters, birimcillik, 2B ayrılabilirlik, simetri. 3: FFT çarpma sayısı ve süre. 4: konvolüsyon teoremi (doğrusal, dairesel, `filter2D`, korelasyon). 5: çekirdek boyuna göre süre. 6: Gauss ve binom dönüşümü. 7: AG, YG, BG ve halkalanma. 8: genlik-faz takası. 9: örtüşme. 10: ara değerleme. 11: piramitler. 12: faz korelasyonu ve titreşim. 13: çentik.

```
"""Ders 0007 — Fourier dönüşümü, örnekleme ve piramitler.

Bölümler:
  1. Elle örnek: N=4 DFT, genlik ve faz, dairesel konvolüsyon, sıfır dolgu, Parseval, örtüşen kosinüs
  2. DFT tanımı: matrisle DFT ve np.fft.fft, ters dönüşüm, birimcillik, 2B ayrılabilirlik, gerçek sinyal simetrisi
  3. FFT: özyinelemeli radix-2 FFT, çarpma sayısı ve süre (DFT matrisi, kendi FFT, np.fft)
  4. Konvolüsyon teoremi: 2B doğrusal ve dairesel konvolüsyon, NumPy FFT ile doğrulama, cv2.filter2D
  5. Süre: çekirdek boyuna göre doğrudan, FFT, cv2.filter2D ve cv2.sepFilter2D
  6. Gauss'un Fourier dönüşümü Gauss'tur; binom çekirdeğinin yanıtı
  7. Frekans alanında alçak, yüksek ve bant geçiren filtre; ideal filtrede halkalanma
  8. Genlik ve faz: iki görüntünün genlik ve fazını takas etmek
  9. Örtüşme: 1B kosinüs; 2B bölge plakası (zone plate) küçültmede ön süzgeç karşılaştırması
 10. Ara değerleme: en yakın, iki doğrusal, iki kübik, INTER_AREA; NumPy ile cv2.resize karşılaştırması
 11. Gauss ve Laplace piramidi: NumPy pyrDown/pyrUp, cv2 ile karşılaştırma, geri kurma, uint8 tuzağı
 12. Faz korelasyonu: NumPy sürümü, cv2.phaseCorrelate, işaret kuralı, alt piksel, titreşim ölçümü, vtest.avi
 13. Çentik filtre: titreyen ışık bantları (çarpımsal), doğrusal ve log alanında çentik
Kamera yok: OpenCV örnek görüntüleri (asama-4/veri/opencv/) ve sentetik veri. Yalnız CPU. Tohum sabit.
"""
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import ndimage, signal

KOK = Path(__file__).resolve().parent
VERI = KOK.parent / "veri" / "opencv"
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)
cv2.setRNGSeed(0)
T_BASLA = time.perf_counter()


def oku_gri(ad):
    """Örnek görüntüyü gri ve float64 oku; yoksa indirme adresini yazdır."""
    yol = VERI / ad
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{ad}")
    return cv2.imread(str(yol), cv2.IMREAD_GRAYSCALE).astype(np.float64)


def baslik(s):
    print(f"\n=== {s} ===")


def kfmt(z):
    """Karmaşık sayıyı '-2.000+2.000j' biçiminde yaz; -0'ı 0 yap."""
    re = 0.0 if abs(z.real) < 1e-12 else z.real
    im = 0.0 if abs(z.imag) < 1e-12 else z.imag
    return f"{re:+.3f}{im:+.3f}j"


def olc(f, tekrar=20, isinma=2):
    """Isınma + tekrar; medyan ve p95 (ms)."""
    for _ in range(isinma):
        f()
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t)), float(np.percentile(t, 95))


def dft_matrisi(N):
    """W[k, n] = exp(-j 2 pi k n / N)  (NumPy kuralı: ileri dönüşümde 1/N yok)."""
    n = np.arange(N)
    return np.exp(-2j * np.pi * np.outer(n, n) / N)


def psnr(a, b, tepe=255.0):
    return 10 * np.log10(tepe**2 / np.mean((a - b) ** 2))


# =========================================================== 1. Elle örnek
baslik("1. Elle örnek: N=4 DFT, konvolüsyon teoremi, Parseval, örtüşme")
x = np.array([1.0, 2.0, 3.0, 4.0])
h = np.array([1.0, 1.0, 0.0, 0.0])
W4 = dft_matrisi(4)
print("W4 (yuvarlanmış gerçek ve sanal kısım):")
print(np.round(W4.real).astype(int))
print(np.round(W4.imag).astype(int))
X = W4 @ x
H = W4 @ h
print("X =", [kfmt(v) for v in X])
print("|X| =", np.round(np.abs(X), 4), " faz (derece) =", np.round(np.degrees(np.angle(X)), 1))
print("H =", [kfmt(v) for v in H])
y_dairesel = np.array([sum(x[m] * h[(n - m) % 4] for m in range(4)) for n in range(4)])
Y = X * H
print("dairesel konvolüsyon (tanımdan) y =", y_dairesel)
print("Y = X*H =", [kfmt(v) for v in Y])
print("DFT(y) =", [kfmt(v) for v in W4 @ y_dairesel])
print("ifft(X*H) =", np.round(np.fft.ifft(Y).real, 10))
print("np.fft.fft(x) ile fark:", np.abs(np.fft.fft(x) - X).max())
lin = np.convolve(x, h)[:5]                # h'nin son sıfırı uzunluğu 7 yapar; ilk 5 eleman yeterli
x5 = np.pad(x, (0, 1)); h5 = np.pad(h[:2], (0, 3))
lin_fft = np.fft.ifft(np.fft.fft(x5) * np.fft.fft(h5)).real
print("doğrusal konvolüsyon np.convolve =", lin, " sıfır dolgulu FFT =", np.round(lin_fft, 10))
print(f"Parseval: sum x^2 = {np.sum(x**2):.1f}, sum |X|^2 / N = {np.sum(np.abs(X)**2) / 4:.1f}")
b_ = np.roll(x, 1)                          # b[n] = x[n-1]: bir örnek sağa kayma
B_ = W4 @ b_
C_ = B_ * X.conj() / np.abs(B_ * X.conj())  # normalleştirilmiş çapraz güç spektrumu
print("b = roll(x, 1) =", b_, " B =", [kfmt(v) for v in B_])
print("C = B conj(X) / |B conj(X)| =", [kfmt(v) for v in C_], " ifft(C) =", np.round(np.fft.ifft(C_).real, 10))
n8 = np.arange(8)
print("cos(2 pi 0.75 n) =", np.round(np.cos(2 * np.pi * 0.75 * n8), 4))
print("cos(2 pi 0.25 n) =", np.round(np.cos(2 * np.pi * 0.25 * n8), 4))

# =========================================================== 2. DFT tanımı
baslik("2. DFT tanımı: matris, ters, birimcillik, 2B ayrılabilirlik, simetri")
N = 256
s = rng.standard_normal(N)
W = dft_matrisi(N)
S = W @ s
print(f"N={N}: |W s - np.fft.fft(s)| en çok = {np.abs(S - np.fft.fft(s)).max():.2e}")
s_geri = (W.conj() @ S) / N               # ters DFT: eşlenik matris ve 1/N
print(f"ters DFT (W^H S / N) - s en çok = {np.abs(s_geri - s).max():.2e}")
U = W / np.sqrt(N)
print(f"birimcillik: ||U^H U - I||_max = {np.abs(U.conj().T @ U - np.eye(N)).max():.2e}")
print(f"Parseval (N={N}): sum s^2 = {np.sum(s**2):.6f}, sum |S|^2/N = {np.sum(np.abs(S)**2) / N:.6f}")
img2 = rng.standard_normal((64, 48))
F_satir_sutun = np.fft.fft(np.fft.fft(img2, axis=1), axis=0)
print(f"2B ayrılabilirlik: |fft2 - satır sonra sütun FFT| en çok = {np.abs(np.fft.fft2(img2) - F_satir_sutun).max():.2e}")
k_ters = (-np.arange(N)) % N
print(f"gerçek sinyal: |S[k] - conj(S[N-k])| en çok = {np.abs(S - S[k_ters].conj()).max():.2e};"
      f" rfft uzunluğu = {np.fft.rfft(s).size} (= N/2+1)")
print(f"S[0] = {S[0].real:.4f} = sum s = {s.sum():.4f};  S[N/2] sanal kısım = {S[N // 2].imag:.1e}")

# =========================================================== 3. FFT
baslik("3. FFT: radix-2, çarpma sayısı ve süre")


def fft_r2(v):
    """Özyinelemeli radix-2 Cooley-Tukey; len(v) ikinin kuvveti."""
    n = v.size
    if n == 1:
        return v.astype(np.complex128)
    E = fft_r2(v[0::2])                     # çift indisler
    O = fft_r2(v[1::2])                     # tek indisler
    w = np.exp(-2j * np.pi * np.arange(n // 2) / n)   # dönme çarpanları W_N^k
    return np.concatenate([E + w * O, E - w * O])


print(f"{'N':>6} {'DFT çarpma N^2':>15} {'FFT çarpma (N/2)log2N':>22} {'oran':>7} "
      f"{'DFT ms med/p95':>16} {'kendi FFT ms med/p95':>21} {'np.fft ms med/p95':>18} {'|kendi-np| en çok':>18}")
for N in (64, 256, 1024, 2048):
    v = rng.standard_normal(N)
    Wn = dft_matrisi(N)
    t_dft = olc(lambda: Wn @ v)
    t_r2 = olc(lambda: fft_r2(v))
    t_np = olc(lambda: np.fft.fft(v))
    carp_dft = N * N
    carp_fft = (N // 2) * int(np.log2(N))
    hata = np.abs(fft_r2(v) - np.fft.fft(v)).max()
    print(f"{N:>6} {carp_dft:>15} {carp_fft:>22} {carp_dft / carp_fft:>7.1f} "
          f"{t_dft[0]:>7.3f} / {t_dft[1]:>6.3f} {t_r2[0]:>10.3f} / {t_r2[1]:>8.3f} {t_np[0]:>8.4f} / {t_np[1]:>7.4f} {hata:>18.2e}")
print("ölçüm: 2 ısınma + 20 tekrar, medyan / p95; DFT süresi yalnız matris-vektör çarpımı (matris önceden kuruldu)")

# =========================================================== 4. Konvolüsyon teoremi (2B)
baslik("4. Konvolüsyon teoremi: 2B doğrulama")
bina = oku_gri("building.jpg")              # 600 x 868
g = bina[:256, 300:556].copy()             # 256 x 256 kesit
k15 = rng.standard_normal((15, 15))
# 4a doğrusal konvolüsyon: sıfır dolgu ile P = 256 + 15 - 1 = 270
P = 256 + 15 - 1
dogrusal_fft = np.fft.irfft2(np.fft.rfft2(g, (P, P)) * np.fft.rfft2(k15, (P, P)), (P, P))
dogrusal_tanim = signal.convolve2d(g, k15, mode="full")
print(f"doğrusal (full, {P}x{P}): |FFT - convolve2d| en çok = {np.abs(dogrusal_fft - dogrusal_tanim).max():.2e}"
      f"  (değer ölçeği {np.abs(dogrusal_tanim).max():.0f})")
# 4b dairesel konvolüsyon: dolgu yok, çekirdeğin merkezi (7,7) başlangıca kaydırılır
kpad = np.zeros_like(g)
kpad[:15, :15] = k15
kpad = np.roll(kpad, (-7, -7), axis=(0, 1))
dairesel_fft = np.fft.ifft2(np.fft.fft2(g) * np.fft.fft2(kpad)).real
dairesel_tanim = ndimage.convolve(g, k15, mode="wrap")
print(f"dairesel (wrap): |FFT - ndimage.convolve(wrap)| en çok = {np.abs(dairesel_fft - dairesel_tanim).max():.2e}")
dolgusuz_hata = np.abs(dairesel_fft - dogrusal_tanim[7:7 + 256, 7:7 + 256])
print(f"dolgusuz FFT'yi doğrusal 'same' sanmak: kenarda en çok fark = {dolgusuz_hata.max():.1f},"
      f" iç bölgede (7 piksel içeride) = {dolgusuz_hata[7:-7, 7:-7].max():.2e}")
# 4c cv2.filter2D korelasyon yapar: konvolüsyon için çekirdek çevrilir
f2d = cv2.filter2D(g, cv2.CV_64F, cv2.flip(k15, -1), borderType=cv2.BORDER_CONSTANT)
f2d_ters = cv2.filter2D(g, cv2.CV_64F, k15, borderType=cv2.BORDER_CONSTANT)
ayni = dogrusal_tanim[7:7 + 256, 7:7 + 256]
print(f"cv2.filter2D(çevrilmiş çekirdek, BORDER_CONSTANT) - convolve2d 'same': {np.abs(f2d - ayni).max():.2e}")
print(f"cv2.filter2D(çevrilmemiş çekirdek) - convolve2d 'same': {np.abs(f2d_ters - ayni).max():.1f}  (korelasyon != konvolüsyon)")
# 4d korelasyon özelliği: F{f ⋆ h} = F conj(H)
kor_fft = np.fft.ifft2(np.fft.fft2(g) * np.fft.fft2(kpad).conj()).real
kor_tanim = ndimage.correlate(g, k15, mode="wrap")
print(f"korelasyon: |ifft(F conj(H)) - ndimage.correlate(wrap)| en çok = {np.abs(kor_fft - kor_tanim).max():.2e}")

# =========================================================== 5. Süre: çekirdek boyu
baslik("5. Süre: doğrudan ve FFT konvolüsyonu (256x256, çekirdek k x k, tek iş parçacığı)")


def konv_kaydir_topla(img, ker):
    """Doğrudan 2B konvolüsyon ('same', sıfır dolgu): k*k kaydırılmış dilimin ağırlıklı toplamı."""
    k = ker.shape[0]
    p = k // 2
    pad = np.pad(img, p)
    kf = ker[::-1, ::-1]                     # konvolüsyon = çevrilmiş çekirdekle korelasyon
    out = np.zeros_like(img)
    for i in range(k):
        for j in range(k):
            out += kf[i, j] * pad[i:i + img.shape[0], j:j + img.shape[1]]
    return out


ker = rng.standard_normal((15, 15))
print(f"kaydır-topla doğrulama (k=15): |NumPy - convolve2d same| en çok = "
      f"{np.abs(konv_kaydir_topla(g, ker) - signal.convolve2d(g, ker, mode='same')).max():.2e}")
cv2.setNumThreads(1)                         # tek çekirdek: yöntemleri eşit koşulda karşılaştır
g32 = g.astype(np.float32)
ks = [3, 5, 7, 9, 11, 13, 15, 21, 31, 45, 63]
sure = {"NumPy doğrudan (kaydır-topla)": [], "scipy fftconvolve": [], "cv2.filter2D": [], "cv2.sepFilter2D": []}
f2d_hata = []
print(f"{'k':>3} {'k^2':>5} | {'NumPy doğrudan':>17} | {'scipy FFT':>13} | {'cv2.filter2D':>13} | {'cv2.sepFilter2D':>15} | {'filter2D float32 hatası':>23}")
for k in ks:
    ker = rng.standard_normal((k, k))
    ker32 = ker.astype(np.float32)
    k1 = rng.standard_normal(k).astype(np.float32)
    a = olc(lambda: konv_kaydir_topla(g, ker))
    b = olc(lambda: signal.fftconvolve(g, ker, mode="same"))
    c = olc(lambda: cv2.filter2D(g32, -1, ker32, borderType=cv2.BORDER_CONSTANT))
    d = olc(lambda: cv2.sepFilter2D(g32, -1, k1, k1, borderType=cv2.BORDER_CONSTANT))
    ref64 = cv2.filter2D(g32.astype(np.float64), -1, ker32.astype(np.float64), borderType=cv2.BORDER_CONSTANT)
    hata = np.abs(cv2.filter2D(g32, -1, ker32, borderType=cv2.BORDER_CONSTANT) - ref64).max() / np.abs(ref64).max()
    f2d_hata.append(hata)
    for anahtar, deger in zip(sure, (a, b, c, d)):
        sure[anahtar].append(deger[0])
    print(f"{k:>3} {k * k:>5} | {a[0]:>7.3f} / {a[1]:>7.3f} | {b[0]:>5.3f} / {b[1]:>5.3f} | "
          f"{c[0]:>5.3f} / {c[1]:>5.3f} | {d[0]:>6.3f} / {d[1]:>6.3f} | {hata:>23.2e}")
print("sütunlar: medyan / p95 (ms); hata: göreli, float64 sonuca göre")
kesisim = next((k for k, a, b in zip(ks, sure["NumPy doğrudan (kaydır-topla)"], sure["scipy fftconvolve"]) if b < a), None)
print(f"FFT'nin NumPy doğrudan yoldan hızlı olduğu ilk k = {kesisim}")
ker = rng.standard_normal((15, 15))
fark = np.abs(konv_kaydir_topla(g, ker) - signal.fftconvolve(g, ker, mode="same")).max()
print(f"k=15: doğrudan ile FFT sonucunun farkı = {fark:.2e}")
print("ölçüm: 2 ısınma + 20 tekrar, medyan ve p95; cv2.setNumThreads(1); makinede başka işler de çalışıyor olabilir")
cv2.setNumThreads(-1)
plt.figure(figsize=(7, 4.2))
for anahtar, deger in sure.items():
    plt.plot(ks, deger, "o-", label=anahtar)
plt.yscale("log"); plt.xlabel("çekirdek kenarı k"); plt.ylabel("ms (medyan)")
plt.title("256x256 görüntüde konvolüsyon süresi (tek iş parçacığı)"); plt.grid(alpha=.3); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig(CIKTI / "0007_sure.png", dpi=110); plt.close()

# =========================================================== 6. Gauss'un FT'si
baslik("6. Gauss'un Fourier dönüşümü Gauss'tur")
N = 256
n_isaretli = np.minimum(np.arange(N), N - np.arange(N))   # dairesel uzaklık 0,1,...,128,...,1
w = 2 * np.pi * np.fft.fftfreq(N)          # açısal frekans (radyan/piksel), [-pi, pi)
for sig in (3.0, 1.0, 0.5):
    gk = np.exp(-n_isaretli**2 / (2 * sig**2))
    gk /= gk.sum()
    Gk = np.fft.fft(gk)
    kuram = np.exp(-sig**2 * w**2 / 2)
    print(f"sigma={sig}: en büyük |sanal| = {np.abs(Gk.imag).max():.1e}; "
          f"|FFT - exp(-sigma^2 w^2/2)| en çok = {np.abs(Gk.real - kuram).max():.2e}; "
          f"w=pi'deki kazanç: ölçülen {Gk.real[N // 2]:.4f}, kuram {np.exp(-sig**2 * np.pi**2 / 2):.4f}")
b5 = np.zeros(N); b5[[0, 1, 2, -1, -2]] = np.array([6, 4, 1, 4, 1]) / 16
B5 = np.fft.fft(b5).real
print(f"binom [1,4,6,4,1]/16: |FFT - ((1+cos w)/2)^2| en çok = {np.abs(B5 - ((1 + np.cos(w)) / 2) ** 2).max():.2e};"
      f" kazanç w=pi/2: {B5[N // 4]:.4f}, w=pi: {B5[N // 2]:.4f}; varyans = {np.sum(b5 * n_isaretli**2):.4f}")

# =========================================================== 7. Frekans alanında filtreler
baslik("7. Alçak, yüksek ve bant geçiren filtre")
g512 = bina[44:556, 178:690].copy()        # 512 x 512
fy = np.fft.fftfreq(512)[:, None]
fx = np.fft.fftfreq(512)[None, :]
rho = np.sqrt(fx**2 + fy**2)               # devir/piksel
G = np.fft.fft2(g512)


def uygula(Hf):
    return np.fft.ifft2(G * Hf).real


ideal_ag = (rho <= 0.1).astype(float)
sf = 0.06                                   # frekans alanı Gauss genişliği (devir/piksel)
gauss_ag = np.exp(-rho**2 / (2 * sf**2))
yg = 1 - gauss_ag
bg = np.exp(-rho**2 / (2 * 0.12**2)) - np.exp(-rho**2 / (2 * 0.03**2))
sonuc = {"ideal AG (rho<=0.1)": uygula(ideal_ag), "Gauss AG": uygula(gauss_ag),
         "Gauss YG": uygula(yg), "Gauss BG": uygula(bg)}
enerji = np.sum(np.abs(G) ** 2)
for ad, Hf in (("ideal AG", ideal_ag), ("Gauss AG", gauss_ag), ("Gauss YG", yg), ("Gauss BG", bg)):
    print(f"{ad:<9}: geçen enerji oranı = {np.sum(np.abs(G * Hf) ** 2) / enerji:.4f};"
          f" DC kazancı H(0,0) = {Hf[0, 0]:.3f}")
sig_x = 1 / (2 * np.pi * sf)
gb = cv2.GaussianBlur(g512, (0, 0), sig_x, borderType=cv2.BORDER_REFLECT_101)
ic = (slice(32, -32), slice(32, -32))
print(f"frekans Gauss'u sigma_f={sf} <-> uzay sigma = 1/(2 pi sigma_f) = {sig_x:.4f} piksel;"
      f" cv2.GaussianBlur ile fark (iç bölge) en çok = {np.abs(sonuc['Gauss AG'] - gb)[ic].max():.3f}"
      f", ortalama = {np.abs(sonuc['Gauss AG'] - gb)[ic].mean():.4f}")
# 1B basamak: ideal filtrede Gibbs halkalanması
N = 1024
basamak = np.zeros(N); basamak[256:768] = 1.0
f1 = np.fft.fftfreq(N)
for ad, Hf in (("ideal AG fc=0.05", (np.abs(f1) <= 0.05).astype(float)),
               ("Gauss AG sigma_f=0.02", np.exp(-f1**2 / (2 * 0.02**2)))):
    yb = np.fft.ifft(np.fft.fft(basamak) * Hf).real
    print(f"basamak, {ad:<22}: en büyük {yb.max():.4f} (aşma %{(yb.max() - 1) * 100:.2f}),"
          f" en küçük {yb.min():.4f}")
fig, ax = plt.subplots(2, 3, figsize=(11, 7.4))
ax[0, 0].imshow(g512, cmap="gray"); ax[0, 0].set_title("girdi (building.jpg)")
ax[0, 1].imshow(np.log1p(np.abs(np.fft.fftshift(G))), cmap="magma"); ax[0, 1].set_title("log(1+|F|), merkez DC")
ax[0, 2].imshow(sonuc["ideal AG (rho<=0.1)"], cmap="gray"); ax[0, 2].set_title("ideal AG: halkalanma")
ax[1, 0].imshow(sonuc["Gauss AG"], cmap="gray"); ax[1, 0].set_title("Gauss AG")
ax[1, 1].imshow(sonuc["Gauss YG"], cmap="gray", vmin=-40, vmax=40); ax[1, 1].set_title("Gauss YG = 1 - AG")
ax[1, 2].imshow(sonuc["Gauss BG"], cmap="gray", vmin=-40, vmax=40); ax[1, 2].set_title("Gauss BG (iki Gauss farkı)")
for a in ax.ravel():
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0007_filtreler.png", dpi=95); plt.close()

# =========================================================== 8. Genlik ve faz
baslik("8. Genlik ve faz takası")
A_img = g
meyve = oku_gri("fruits.jpg")
B_img = meyve[100:356, 128:384].copy()
FA, FB = np.fft.fft2(A_img), np.fft.fft2(B_img)
genlikA_fazB = np.fft.ifft2(np.abs(FA) * np.exp(1j * np.angle(FB))).real
genlikB_fazA = np.fft.ifft2(np.abs(FB) * np.exp(1j * np.angle(FA))).real


def korel(u, v):
    return np.corrcoef(u.ravel(), v.ravel())[0, 1]


print(f"|A| + faz(B): bina ile korelasyon {korel(genlikA_fazB, A_img):.3f}, meyve ile {korel(genlikA_fazB, B_img):.3f}")
print(f"|B| + faz(A): bina ile korelasyon {korel(genlikB_fazA, A_img):.3f}, meyve ile {korel(genlikB_fazA, B_img):.3f}")
kayik = np.roll(A_img, (10, 25), axis=(0, 1))
Fk = np.fft.fft2(kayik)
print(f"kaydırma (10,25): |genlik farkı| en çok = {np.abs(np.abs(Fk) - np.abs(FA)).max():.2e};"
      f" faz farkı (k=(0,1)) = {np.angle(Fk[0, 1] / FA[0, 1]):.4f} rad, kuram -2 pi 25/256 = {-2 * np.pi * 25 / 256:.4f}")
fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
for a, im, t in zip(ax, (A_img, B_img, genlikA_fazB, genlikB_fazA),
                    ("A: bina", "B: meyve", "|A| + faz(B)", "|B| + faz(A)")):
    a.imshow(im, cmap="gray"); a.set_title(t); a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0007_genlik_faz.png", dpi=95); plt.close()

# =========================================================== 9. Örtüşme
baslik("9. Örtüşme: 1B kosinüs ve 2B bölge plakası")
n100 = np.arange(100)                      # 100 örnek: frekans çözünürlüğü 0.01
for f0 in (0.25, 0.30, 0.75, 0.90):
    spek = np.abs(np.fft.rfft(np.cos(2 * np.pi * f0 * n100)))
    print(f"f0 = {f0:.2f} devir/örnek -> rfft tepe frekansı = {np.argmax(spek) / 100:.4f}"
          f" (kuram: |f0 - round(f0)| = {abs(f0 - round(f0)):.4f})")
N = 512
yy, xx = np.mgrid[:N, :N] - N / 2 + 0.5
r = np.sqrt(xx**2 + yy**2)
alfa = np.pi / N                            # faz = alfa r^2  =>  yerel frekans = alfa r / pi = r / N devir/piksel
plaka = 0.5 + 0.5 * np.cos(alfa * r**2)
print(f"bölge plakası: yerel frekans f(r) = r/{N}; r=256'da {256 / N:.3f} (tam çözünürlükte Nyquist)")
R_ = 4
korunan = (r < 24)[::R_, ::R_]                    # f < 0.047 < 0.125: korunmalı
ortusen = ((r > 96) & (r < 250))[::R_, ::R_]      # f > 0.1875 > 0.125: silinmeli


def sigma_kural(rr, kazanc):
    """Yeni Nyquist w = pi/rr'de Gauss kazancı 'kazanc' olsun: exp(-s^2 (pi/rr)^2 / 2) = kazanc."""
    return rr / np.pi * np.sqrt(2 * np.log(1 / kazanc))


s01 = sigma_kural(R_, 0.1)
print(f"sigma kuralı: kazanç 0.1 için sigma = r/pi*sqrt(2 ln 10) = {s01:.4f} (r=4); r/2 = {R_ / 2}")
kucuk = {
    "doğrudan seyreltme [::4]": plaka[::R_, ::R_],
    "Gauss sigma=1 + [::4]": cv2.GaussianBlur(plaka, (0, 0), 1.0)[::R_, ::R_],
    "Gauss sigma=2 (r/2) + [::4]": cv2.GaussianBlur(plaka, (0, 0), 2.0)[::R_, ::R_],
    f"Gauss sigma={s01:.2f} + [::4]": cv2.GaussianBlur(plaka, (0, 0), s01)[::R_, ::R_],
    "cv2.resize INTER_LINEAR": cv2.resize(plaka, (N // R_, N // R_), interpolation=cv2.INTER_LINEAR),
    "cv2.resize INTER_AREA": cv2.resize(plaka, (N // R_, N // R_), interpolation=cv2.INTER_AREA),
    "cv2.pyrDown x2": cv2.pyrDown(cv2.pyrDown(plaka)),
}
print(f"{'yöntem':<30} {'korunan RMS (r<24)':>19} {'örtüşme RMS (96<r<250)':>23}")
print(f"{'(ideal)':<30} {np.sqrt(np.mean((plaka[::R_, ::R_][korunan] - 0.5) ** 2)):>19.4f} {0.0:>23.4f}")
for ad, im in kucuk.items():
    print(f"{ad:<30} {np.sqrt(np.mean((im[korunan] - 0.5) ** 2)):>19.4f} {np.sqrt(np.mean((im[ortusen] - 0.5) ** 2)):>23.4f}")
fig, ax = plt.subplots(2, 4, figsize=(12, 6.6))
ax = ax.ravel()
ax[0].imshow(plaka, cmap="gray", vmin=0, vmax=1); ax[0].set_title("bölge plakası 512x512")
for a, (ad, im) in zip(ax[1:], kucuk.items()):
    a.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest"); a.set_title(ad, fontsize=9)
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0007_ortusme.png", dpi=95); plt.close()

# =========================================================== 10. Ara değerleme
baslik("10. Ara değerleme: NumPy ile cv2.resize karşılaştırması")


def cekirdek_kubik(t, a):
    """SZ (3.79): |t|<1: 1-(a+3)t^2+(a+2)|t|^3 ; 1<=|t|<2: a(|t|-1)(|t|-2)^2."""
    t = np.abs(t)
    return np.where(t < 1, 1 - (a + 3) * t**2 + (a + 2) * t**3,
                    np.where(t < 2, a * (t - 1) * (t - 2) ** 2, 0.0))


def yeniden_1b(img, n_yeni, yontem, a=-0.75, eksen=0):
    """Tek eksende yeniden örnekleme; kaynak konumu u = (i+0.5)*s - 0.5 (piksel merkezi kuralı)."""
    img = np.moveaxis(img, eksen, 0)
    m = img.shape[0]
    s = m / n_yeni
    i = np.arange(n_yeni)
    if yontem == "en_yakin":                 # OpenCV INTER_NEAREST: floor(i*s)
        out = img[np.minimum(np.floor(i * s).astype(int), m - 1)]
    elif yontem == "en_yakin_tam":           # INTER_NEAREST_EXACT: floor((i+0.5)*s)
        out = img[np.minimum(np.floor((i + 0.5) * s).astype(int), m - 1)]
    else:
        u = (i + 0.5) * s - 0.5
        f = np.floor(u).astype(int)
        t = u - f
        if yontem == "iki_dogrusal":
            uclar, agirlik = (0, 1), lambda d: np.where(d == 0, 1 - t, t)
        else:                                 # iki kübik
            uclar, agirlik = (-1, 0, 1, 2), lambda d: cekirdek_kubik(t - d, a)
        out = 0
        for d in uclar:
            idx = np.clip(f + d, 0, m - 1)    # kenarda tekrar (replicate)
            wgt = agirlik(d)
            out = out + wgt.reshape((-1,) + (1,) * (img.ndim - 1)) * img[idx]
    return np.moveaxis(out, 0, eksen)


def yeniden(img, boyut, yontem, a=-0.75):
    h_, w_ = boyut
    return yeniden_1b(yeniden_1b(img, h_, yontem, a, eksen=0), w_, yontem, a, eksen=1)


kucuk_img = g[:64, :64].astype(np.float32)
for ad, yontem, bayrak in (("en yakın", "en_yakin", cv2.INTER_NEAREST),
                           ("iki doğrusal", "iki_dogrusal", cv2.INTER_LINEAR),
                           ("iki kübik a=-0.75", "kubik", cv2.INTER_CUBIC)):
    for boyut in ((160, 160), (40, 40)):
        bizim = yeniden(kucuk_img.astype(np.float64), boyut, yontem)
        ocv = cv2.resize(kucuk_img, boyut[::-1], interpolation=bayrak)
        print(f"{ad:<18} 64->{boyut[0]:<3}: |NumPy - cv2| en çok = {np.abs(bizim - ocv).max():.2e}")
ocv_kubik = cv2.resize(kucuk_img, (160, 160), interpolation=cv2.INTER_CUBIC)
for a in (-0.5, -1.0):
    print(f"iki kübik a={a}: cv2.INTER_CUBIC'ten fark en çok = "
          f"{np.abs(yeniden(kucuk_img.astype(np.float64), (160, 160), 'kubik', a) - ocv_kubik).max():.3f}")
sira = np.arange(64, dtype=np.float32)[None, :].repeat(2, 0)   # değer = sütun indisi
for n_ in (40, 48, 160):
    idx_cv = cv2.resize(sira, (n_, 2), interpolation=cv2.INTER_NEAREST_EXACT)[0]
    idx_formul = np.floor((np.arange(n_) + 0.5) * 64 / n_)
    print(f"INTER_NEAREST_EXACT 64->{n_}: floor((i+0.5)s) ile aynı indis oranı = {np.mean(idx_cv == idx_formul):.3f},"
          f" en çok indis farkı = {np.abs(idx_cv - idx_formul).max():.0f}")
en_yakin_fark = np.abs(cv2.resize(kucuk_img, (40, 40), interpolation=cv2.INTER_NEAREST)
                       - cv2.resize(kucuk_img, (40, 40), interpolation=cv2.INTER_NEAREST_EXACT))
print(f"INTER_NEAREST ile INTER_NEAREST_EXACT farklı piksel oranı (64->40): {np.mean(en_yakin_fark > 0):.3f}")
for r_ in (2, 4):
    blok = kucuk_img.reshape(64 // r_, r_, 64 // r_, r_).mean(axis=(1, 3))
    print(f"INTER_AREA x{r_}: |blok ortalaması - cv2| en çok = "
          f"{np.abs(blok - cv2.resize(kucuk_img, (64 // r_, 64 // r_), interpolation=cv2.INTER_AREA)).max():.2e}")
alan_3 = cv2.resize(kucuk_img, (48, 48), interpolation=cv2.INTER_AREA)
print(f"INTER_AREA 64->48 (oran 4/3, tam sayı değil): çıktı {alan_3.shape}, ortalama korunur:"
      f" {kucuk_img.mean():.4f} -> {alan_3.mean():.4f}")
# Kalite: 512 -> 128 (INTER_AREA), sonra 128 -> 512 her yöntemle
dusuk = cv2.resize(g512.astype(np.float32), (128, 128), interpolation=cv2.INTER_AREA)
print("128 -> 512 büyütme, 512'lik özgün görüntüye PSNR (dB):")
for ad, bayrak in (("INTER_NEAREST", cv2.INTER_NEAREST), ("INTER_LINEAR", cv2.INTER_LINEAR),
                   ("INTER_CUBIC", cv2.INTER_CUBIC), ("INTER_LANCZOS4", cv2.INTER_LANCZOS4)):
    print(f"  {ad:<15} {psnr(cv2.resize(dusuk, (512, 512), interpolation=bayrak), g512):.3f}")
for a in (-0.5, -0.75, -1.0):
    print(f"  NumPy kübik a={a:<5} {psnr(yeniden(dusuk.astype(np.float64), (512, 512), 'kubik', a), g512):.3f}")
# Şekil: çekirdekler ve büyütülmüş kesit
fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
tt = np.linspace(-2.5, 2.5, 501)
ax[0].plot(tt, (np.abs(tt) < 0.5).astype(float), label="en yakın (kutu)")
ax[0].plot(tt, np.maximum(0, 1 - np.abs(tt)), label="iki doğrusal (çadır)")
for a in (-0.5, -0.75, -1.0):
    ax[0].plot(tt, cekirdek_kubik(tt, a), label=f"kübik a={a}")
ax[0].axhline(0, color="gray", lw=.6); ax[0].legend(fontsize=7); ax[0].set_title("ara değerleme çekirdekleri")
kes = (slice(40, 72), slice(40, 72))
for a_, (ad, bayrak) in zip(ax[1:], (("INTER_NEAREST", cv2.INTER_NEAREST), ("INTER_LINEAR", cv2.INTER_LINEAR),
                                     ("INTER_CUBIC", cv2.INTER_CUBIC))):
    a_.imshow(cv2.resize(dusuk[kes], (256, 256), interpolation=bayrak), cmap="gray"); a_.set_title(f"x8 {ad}")
    a_.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0007_ara_deger.png", dpi=95); plt.close()

# =========================================================== 11. Piramitler
baslik("11. Gauss ve Laplace piramidi")
b1 = np.array([1, 4, 6, 4, 1], dtype=np.float64) / 16        # SZ (3.83)


def ayrilabilir(img, k1, sinir):
    """Satır ve sütunda 1B konvolüsyon; sınır: np.pad 'reflect' = BORDER_REFLECT_101."""
    p = k1.size // 2
    out = np.pad(img, ((p, p), (0, 0)), mode=sinir)
    out = sum(k1[i] * out[i:i + img.shape[0]] for i in range(k1.size))
    out = np.pad(out, ((0, 0), (p, p)), mode=sinir)
    return sum(k1[i] * out[:, i:i + img.shape[1]] for i in range(k1.size))


def pyr_down(img):
    """Gauss ile süz, çift indisleri al; çıktı ((H+1)//2, (W+1)//2)."""
    return ayrilabilir(img, b1, "reflect")[::2, ::2]


def pyr_up(img, boyut):
    """Sıfır ekle (çift indislere yerleştir), 2*b1 ile süz (her eksende kazanç 2)."""
    up = np.zeros(boyut)
    up[::2, ::2] = img[:(boyut[0] + 1) // 2, :(boyut[1] + 1) // 2]
    return ayrilabilir(up, 2 * b1, "reflect")


g32 = g512.astype(np.float32)
d_np = pyr_down(g512)
d_cv = cv2.pyrDown(g32)
print(f"pyrDown 512->256: |NumPy - cv2| en çok = {np.abs(d_np - d_cv).max():.2e}")
tek = g512[:481, :333]
print(f"tek boyut 481x333: NumPy {pyr_down(tek).shape}, cv2 {cv2.pyrDown(tek.astype(np.float32)).shape},"
      f" fark en çok = {np.abs(pyr_down(tek) - cv2.pyrDown(tek.astype(np.float32))).max():.2e}")
u_np = pyr_up(d_np, (512, 512))
u_cv = cv2.pyrUp(d_cv)
fark_up = np.abs(u_np - u_cv)
print(f"pyrUp 256->512: |NumPy - cv2| en çok = {fark_up.max():.2e}; iç bölge (2 piksel kenar hariç) = {fark_up[2:-2, 2:-2].max():.2e}")
print(f"pyrUp(pyrDown(481x333)) dstsize olmadan: {cv2.pyrUp(cv2.pyrDown(tek.astype(np.float32))).shape}"
      f"; dstsize=(333, 481) ile: {cv2.pyrUp(cv2.pyrDown(tek.astype(np.float32)), dstsize=(333, 481)).shape}")


def gauss_piramidi(img, seviye):
    G_ = [img]
    for _ in range(seviye):
        G_.append(cv2.pyrDown(G_[-1]))
    return G_


def laplace_piramidi(img, seviye):
    G_ = gauss_piramidi(img, seviye)
    L_ = [G_[i] - cv2.pyrUp(G_[i + 1], dstsize=G_[i].shape[::-1]) for i in range(seviye)]
    return L_ + [G_[-1]]                      # en üstte bulanık taban


def geri_kur(L_):
    img = L_[-1]
    for Li in reversed(L_[:-1]):
        img = Li + cv2.pyrUp(img, dstsize=Li.shape[::-1])
    return img


L = laplace_piramidi(g32, 4)
kur = geri_kur(L)
print("Laplace seviyeleri:", [l_.shape for l_ in L])
print("seviye RMS:", [round(float(np.sqrt(np.mean(l_**2))), 2) for l_ in L[:-1]], " taban ortalaması:", round(float(L[-1].mean()), 2))
toplam = sum(l_.size for l_ in L)
print(f"örnek sayısı: {toplam} = özgünün {toplam / g32.size:.4f} katı (sınır 4/3 = {4 / 3:.4f})")
print(f"float32 geri kurma: |kurulan - özgün| en çok = {np.abs(kur - g32).max():.2e}")
# uint8 tuzağı: Laplace farkı negatif olabilir; cv2.subtract uint8'de 0'a kırpar
g8 = g512.astype(np.uint8)
G8 = [g8]
for _ in range(4):
    G8.append(cv2.pyrDown(G8[-1]))
L8 = [cv2.subtract(G8[i], cv2.pyrUp(G8[i + 1], dstsize=G8[i].shape[::-1])) for i in range(4)] + [G8[-1]]
kur8 = L8[-1]
for Li in reversed(L8[:-1]):
    kur8 = cv2.add(Li, cv2.pyrUp(kur8, dstsize=Li.shape[::-1]))
print(f"uint8 Laplace (cv2.subtract kırpar): geri kurma hatası en çok = {np.abs(kur8.astype(float) - g8).max():.0f},"
      f" ortalama = {np.abs(kur8.astype(float) - g8).mean():.2f}; negatif L0 oranı (float) = {np.mean(L[0] < 0):.3f}")
fig, ax = plt.subplots(2, 5, figsize=(13, 5.6))
G_ = gauss_piramidi(g32, 4)
for i in range(5):
    ax[0, i].imshow(G_[i], cmap="gray"); ax[0, i].set_title(f"G{i} {G_[i].shape[0]}x{G_[i].shape[1]}")
    if i < 4:
        ax[1, i].imshow(L[i], cmap="gray", vmin=-30, vmax=30); ax[1, i].set_title(f"L{i}")
    else:
        ax[1, i].imshow(kur, cmap="gray"); ax[1, i].set_title("geri kurulan")
for a in ax.ravel():
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0007_piramit.png", dpi=95); plt.close()

# =========================================================== 12. Faz korelasyonu
baslik("12. Faz korelasyonu ve titreşim ölçümü")


def faz_korelasyonu(a, b, pencere=True):
    """b'nin a'ya göre kaymasını (dx, dy) döndürür; tepe 5x5 ağırlıklı merkezle alt piksele iner."""
    h_, w_ = a.shape
    if pencere:
        hw = cv2.createHanningWindow((w_, h_), cv2.CV_64F)
        a, b = a * hw, b * hw
    Fa, Fb = np.fft.fft2(a), np.fft.fft2(b)
    C = Fb * Fa.conj()
    C /= np.abs(C) + 1e-12                     # beyazlatma (SZ 8.24)
    r_ = np.fft.ifft2(C).real
    py, px = np.unravel_index(np.argmax(r_), r_.shape)
    oy, ox = np.mgrid[-2:3, -2:3]
    pen = r_[(py + oy) % h_, (px + ox) % w_]
    yanit = pen.sum()
    dy = py + (pen * oy).sum() / yanit
    dx = px + (pen * ox).sum() / yanit
    dy = dy - h_ if dy > h_ / 2 else dy        # dairesel indis -> işaretli kayma
    dx = dx - w_ if dx > w_ / 2 else dx
    return (dx, dy), yanit, r_


def kaydir(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, img.shape[::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


bina32 = bina.astype(np.float32)
pencere_kesit = (slice(150, 406), slice(300, 556))
ref = bina32[pencere_kesit].astype(np.float64)
dairesel = np.roll(ref, (5, 3), axis=(0, 1))
print(f"işaret kuralı: b = roll(a, dy=5, dx=3) -> cv2.phaseCorrelate(a, b) = {tuple(round(v, 3) for v in cv2.phaseCorrelate(ref, dairesel)[0])},"
      f" NumPy = {tuple(round(float(v), 3) for v in faz_korelasyonu(ref, dairesel, pencere=False)[0])}")
print(f"{'gerçek (dx,dy)':>18} | {'NumPy (pencereli)':>20} {'yanıt':>6} | {'cv2.phaseCorrelate':>20} {'yanıt':>6} | {'NumPy penceresiz':>18}")
for dx, dy in ((3.0, 5.0), (-7.25, 2.5), (0.4, -0.3), (12.6, -9.1), (-0.1, 0.05)):
    b_ = kaydir(bina32, dx, dy)[pencere_kesit].astype(np.float64)
    (ex, ey), yn, _ = faz_korelasyonu(ref, b_)
    (cx, cy), cy_yanit = cv2.phaseCorrelate(ref, b_, window=cv2.createHanningWindow(ref.shape[::-1], cv2.CV_64F))
    (nx, ny), _, _ = faz_korelasyonu(ref, b_, pencere=False)
    print(f"{f'({dx:+.2f},{dy:+.2f})':>18} | {f'({ex:+.3f},{ey:+.3f})':>20} {yn:>6.3f} | {f'({cx:+.3f},{cy:+.3f})':>20} {cy_yanit:>6.3f} | {f'({nx:+.3f},{ny:+.3f})':>18}")
# Titreşim: 40 kare, gerçek kayma N(0, 1.5^2), görüntü gürültüsü sigma=3
gercek = rng.normal(0, 1.5, (40, 2))
tahmin_np, tahmin_cv = [], []
hw = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_64F)
for dx, dy in gercek:
    b_ = kaydir(bina32, dx, dy)[pencere_kesit].astype(np.float64) + rng.normal(0, 3, ref.shape)
    tahmin_np.append(faz_korelasyonu(ref, b_)[0])
    tahmin_cv.append(cv2.phaseCorrelate(ref, b_, window=hw)[0])
tahmin_np, tahmin_cv = np.array(tahmin_np), np.array(tahmin_cv)
hata_np = np.sqrt(np.mean(np.sum((tahmin_np - gercek) ** 2, axis=1)))
hata_cv = np.sqrt(np.mean(np.sum((tahmin_cv - gercek) ** 2, axis=1)))
print(f"titreşim (40 kare, gürültü sigma=3): gerçek RMS genlik = {np.sqrt(np.mean(np.sum(gercek**2, 1))):.3f} piksel;"
      f" ölçülen (cv2) = {np.sqrt(np.mean(np.sum(tahmin_cv**2, 1))):.3f}")
print(f"  kestirim RMS hatası: NumPy = {hata_np:.4f} piksel, cv2 = {hata_cv:.4f} piksel;"
      f" NumPy ile cv2 farkı en çok = {np.abs(tahmin_np - tahmin_cv).max():.2e}")
# Durağan kamera: vtest.avi'nin ilk 60 karesi ilk kareye göre
yol = VERI / "vtest.avi"
if not yol.exists():
    raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi")
cap = cv2.VideoCapture(str(yol))
kareler = []
for _ in range(60):
    ok, kare = cap.read()
    kareler.append(cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY).astype(np.float64))
cap.release()
hwv = cv2.createHanningWindow(kareler[0].shape[::-1], cv2.CV_64F)
olcum = np.array([cv2.phaseCorrelate(kareler[0], k_, window=hwv) for k_ in kareler[1:]], dtype=object)
kv = np.array([o[0] for o in olcum], dtype=float)
yanitlar = np.array([o[1] for o in olcum], dtype=float)
print(f"vtest.avi (durağan kamera, {kareler[0].shape}), 59 kare: |dx| en çok = {np.abs(kv[:, 0]).max():.3f},"
      f" |dy| en çok = {np.abs(kv[:, 1]).max():.3f}, yanıt medyanı = {np.median(yanitlar):.3f}")
titrek = [kaydir(k_.astype(np.float32), *gercek[i]).astype(np.float64) for i, k_ in enumerate(kareler[1:41])]
kv2 = np.array([cv2.phaseCorrelate(kareler[0], k_, window=hwv)[0] for k_ in titrek])
print(f"vtest.avi + yapay titreşim (40 kare): kestirim RMS hatası = {np.sqrt(np.mean(np.sum((kv2 - gercek) ** 2, 1))):.4f} piksel")
t_pc = olc(lambda: cv2.phaseCorrelate(kareler[0], kareler[1], window=hwv))
t_np = olc(lambda: faz_korelasyonu(kareler[0], kareler[1]))
print(f"süre 576x768: cv2.phaseCorrelate {t_pc[0]:.2f} ms (p95 {t_pc[1]:.2f}), NumPy {t_np[0]:.2f} ms (p95 {t_np[1]:.2f})")
_, _, yuzey = faz_korelasyonu(ref, kaydir(bina32, 12.6, -9.1)[pencere_kesit].astype(np.float64))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].imshow(np.fft.fftshift(yuzey)[98:158, 98:158], cmap="viridis", extent=(-30, 30, 30, -30))
ax[0].set_title("faz korelasyonu yüzeyi, gerçek (12.6, -9.1)"); ax[0].set_xlabel("dx"); ax[0].set_ylabel("dy")
ax[1].plot(gercek[:, 0], "k-", label="gerçek dx"); ax[1].plot(tahmin_cv[:, 0], "o", ms=3, label="cv2 dx")
ax[1].plot(gercek[:, 1] - 5, "k--", label="gerçek dy - 5"); ax[1].plot(tahmin_cv[:, 1] - 5, "s", ms=3, label="cv2 dy - 5")
ax[1].set_xlabel("kare"); ax[1].set_ylabel("piksel"); ax[1].legend(fontsize=8); ax[1].set_title("titreşim ölçümü")
plt.tight_layout(); plt.savefig(CIKTI / "0007_faz_korelasyonu.png", dpi=95); plt.close()

# =========================================================== 13. Çentik filtre
baslik("13. Çentik filtre: titreyen ışık bantları")
t_satir = 20e-3 / 512                       # 512 satır 20 ms'de okunur
f_titresim = 800.0                          # LED sürücüsünün PWM frekansı (Hz)
P_satir = 1 / (f_titresim * t_satir)
k0 = int(round(512 / P_satir))
print(f"satır süresi {t_satir * 1e6:.2f} us, titreşim {f_titresim:.0f} Hz -> bant periyodu {P_satir:.1f} satır, k0 = {k0}")
print(f"karşılaştırma: şebeke 50 Hz -> 100 Hz titreşim -> periyot {1 / (100 * t_satir):.1f} satır, k0 = {512 * 100 * t_satir:.1f}")
temiz = g512.copy()
m = 0.15
y_ = np.arange(512)[:, None]
bantli = temiz * (1 + m * np.sin(2 * np.pi * y_ / P_satir + 0.7))
Fb = np.fft.fft2(bantli)
sutun = np.abs(Fb[:, 0]).copy()
sutun[:4] = 0; sutun[-3:] = 0              # DC ve çok düşük frekansı arama dışı bırak
bulunan = int(np.argmax(sutun[:256]))
print(f"tepe arama (kx=0 sütunu, |ky|>=4): bulunan ky = {bulunan}")
KY = np.fft.fftfreq(512, 1 / 512)[:, None]  # tam sayı frekans indisleri
KX = np.fft.fftfreq(512, 1 / 512)[None, :]


def centik(merkezler, sx, sy):
    Hn = np.ones((512, 512))
    for cy in merkezler:
        for isaret in (1, -1):
            Hn *= 1 - np.exp(-((KY - isaret * cy) ** 2 / (2 * sy**2) + KX**2 / (2 * sx**2)))
    return Hn


H_nokta = centik([bulunan], 0.5, 0.5)
H_serit = centik([bulunan], 1e6, 0.5)       # bütün kx boyunca şerit
dogrusal_nokta = np.fft.ifft2(Fb * H_nokta).real
dogrusal_serit = np.fft.ifft2(Fb * H_serit).real
log_b = np.log1p(bantli)
H_log = centik([bulunan, 2 * bulunan, 3 * bulunan], 0.5, 0.5)
log_centik = np.expm1(np.fft.ifft2(np.fft.fft2(log_b) * H_log).real)
taban = np.expm1(np.fft.ifft2(np.fft.fft2(np.log1p(temiz)) * H_log).real)   # temiz görüntüye aynı çentik
bulanik = cv2.GaussianBlur(bantli, (0, 0), P_satir / 4)
ic = (slice(16, -16), slice(16, -16))
print(f"{'yöntem':<38} {'RMS hata (temize göre)':>23} {'PSNR dB':>8}")
for ad, im in (("bantlı (düzeltme yok)", bantli),
               ("doğrusal, nokta çentik (+-k0, kx=0)", dogrusal_nokta),
               ("doğrusal, şerit çentik (ky=+-k0, her kx)", dogrusal_serit),
               ("log alanı, nokta çentik (k0, 2k0, 3k0)", log_centik),
               (f"Gauss bulanıklığı sigma={P_satir / 4:.0f}", bulanik),
               ("(taban) temiz görüntüye log çentik", taban)):
    print(f"{ad:<38} {np.sqrt(np.mean((im - temiz)[ic] ** 2)):>23.3f} {psnr(im[ic], temiz[ic]):>8.2f}")
fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
ax[0].imshow(bantli, cmap="gray"); ax[0].set_title("titreyen ışık bantları")
ax[1].imshow(np.log1p(np.abs(np.fft.fftshift(Fb)))[256 - 40:256 + 41, 256 - 40:256 + 41], cmap="magma",
             extent=(-40, 40, 40, -40)); ax[1].set_title("log|F| merkez; tepeler ky=±16")
ax[2].imshow(dogrusal_nokta, cmap="gray"); ax[2].set_title("doğrusal nokta çentik")
ax[3].imshow(log_centik, cmap="gray"); ax[3].set_title("log alanında çentik")
for a in (ax[0], ax[2], ax[3]):
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0007_centik.png", dpi=95); plt.close()

print(f"\nSürümler: NumPy {np.__version__}, SciPy {scipy.__version__}, OpenCV {cv2.__version__}")
print(f"toplam süre: {time.perf_counter() - T_BASLA:.1f} s")
```

**Çıktı** (bu makinede, birebir):

```

=== 1. Elle örnek: N=4 DFT, konvolüsyon teoremi, Parseval, örtüşme ===
W4 (yuvarlanmış gerçek ve sanal kısım):
[[ 1  1  1  1]
 [ 1  0 -1  0]
 [ 1 -1  1 -1]
 [ 1  0 -1  0]]
[[ 0  0  0  0]
 [ 0 -1  0  1]
 [ 0  0  0  0]
 [ 0  1  0 -1]]
X = ['+10.000+0.000j', '-2.000+2.000j', '-2.000+0.000j', '-2.000-2.000j']
|X| = [10.      2.8284  2.      2.8284]  faz (derece) = [   0.  135. -180. -135.]
H = ['+2.000+0.000j', '+1.000-1.000j', '+0.000+0.000j', '+1.000+1.000j']
dairesel konvolüsyon (tanımdan) y = [5. 3. 5. 7.]
Y = X*H = ['+20.000+0.000j', '+0.000+4.000j', '+0.000+0.000j', '+0.000-4.000j']
DFT(y) = ['+20.000+0.000j', '+0.000+4.000j', '+0.000+0.000j', '+0.000-4.000j']
ifft(X*H) = [5. 3. 5. 7.]
np.fft.fft(x) ile fark: 1.9860273225978185e-15
doğrusal konvolüsyon np.convolve = [1. 3. 5. 7. 4.]  sıfır dolgulu FFT = [1. 3. 5. 7. 4.]
Parseval: sum x^2 = 30.0, sum |X|^2 / N = 30.0
b = roll(x, 1) = [4. 1. 2. 3.]  B = ['+10.000+0.000j', '+2.000+2.000j', '+2.000+0.000j', '+2.000-2.000j']
C = B conj(X) / |B conj(X)| = ['+1.000+0.000j', '+0.000-1.000j', '-1.000+0.000j', '+0.000+1.000j']  ifft(C) = [ 0.  1. -0.  0.]
cos(2 pi 0.75 n) = [ 1. -0. -1.  0.  1. -0. -1. -0.]
cos(2 pi 0.25 n) = [ 1.  0. -1. -0.  1.  0. -1. -0.]

=== 2. DFT tanımı: matris, ters, birimcillik, 2B ayrılabilirlik, simetri ===
N=256: |W s - np.fft.fft(s)| en çok = 1.56e-12
ters DFT (W^H S / N) - s en çok = 1.03e-13
birimcillik: ||U^H U - I||_max = 2.23e-14
Parseval (N=256): sum s^2 = 262.091923, sum |S|^2/N = 262.091923
2B ayrılabilirlik: |fft2 - satır sonra sütun FFT| en çok = 0.00e+00
gerçek sinyal: |S[k] - conj(S[N-k])| en çok = 1.77e-12; rfft uzunluğu = 129 (= N/2+1)
S[0] = 0.4848 = sum s = 0.4848;  S[N/2] sanal kısım = -2.7e-13

=== 3. FFT: radix-2, çarpma sayısı ve süre ===
     N  DFT çarpma N^2  FFT çarpma (N/2)log2N    oran   DFT ms med/p95  kendi FFT ms med/p95  np.fft ms med/p95  |kendi-np| en çok
    64            4096                    192    21.3   0.134 /  1.482      0.432 /    0.482   0.0053 /  0.0059           5.62e-15
   256           65536                   1024    64.0   0.111 /  2.795      1.911 /    3.027   0.0071 /  0.0075           1.55e-14
  1024         1048576                   5120   204.8   0.162 /  0.453      7.622 /   13.825   0.0135 /  0.0143           4.97e-14
  2048         4194304                  11264   372.4   1.935 /  8.613     17.257 /   29.731   0.0186 /  0.0354           7.55e-14
ölçüm: 2 ısınma + 20 tekrar, medyan / p95; DFT süresi yalnız matris-vektör çarpımı (matris önceden kuruldu)

=== 4. Konvolüsyon teoremi: 2B doğrulama ===
doğrusal (full, 270x270): |FFT - convolve2d| en çok = 6.37e-12  (değer ölçeği 5665)
dairesel (wrap): |FFT - ndimage.convolve(wrap)| en çok = 9.09e-12
dolgusuz FFT'yi doğrusal 'same' sanmak: kenarda en çok fark = 3220.9, iç bölgede (7 piksel içeride) = 4.55e-12
cv2.filter2D(çevrilmiş çekirdek, BORDER_CONSTANT) - convolve2d 'same': 6.37e-12
cv2.filter2D(çevrilmemiş çekirdek) - convolve2d 'same': 7290.7  (korelasyon != konvolüsyon)
korelasyon: |ifft(F conj(H)) - ndimage.correlate(wrap)| en çok = 9.55e-12

=== 5. Süre: doğrudan ve FFT konvolüsyonu (256x256, çekirdek k x k, tek iş parçacığı) ===
kaydır-topla doğrulama (k=15): |NumPy - convolve2d same| en çok = 7.50e-12
  k   k^2 |    NumPy doğrudan |     scipy FFT |  cv2.filter2D | cv2.sepFilter2D | filter2D float32 hatası
  3     9 |   0.329 /   4.426 | 1.387 / 5.384 | 0.027 / 0.033 |  0.073 /  0.120 |                1.67e-07
  5    25 |   1.058 /   2.043 | 1.239 / 1.346 | 0.054 / 0.055 |  0.085 /  0.135 |                3.82e-07
  7    49 |   1.496 /  17.424 | 1.272 / 15.712 | 0.099 / 0.113 |  0.113 /  0.325 |                2.87e-07
  9    81 |   2.529 /  13.272 | 1.351 / 3.144 | 0.145 / 0.152 |  0.141 /  0.307 |                4.90e-07
 11   121 |   3.914 /   9.725 | 1.347 / 2.288 | 0.226 / 0.969 |  0.171 /  0.179 |                5.52e-07
 13   169 |   5.083 /   8.006 | 1.292 / 1.660 | 1.747 / 5.577 |  0.188 /  0.260 |                5.12e-08
 15   225 |   6.646 /  16.525 | 1.419 / 1.584 | 1.608 / 1.772 |  0.231 /  0.389 |                3.15e-08
 21   441 |  14.851 /  48.799 | 1.714 / 9.454 | 1.610 / 1.927 |  0.309 /  0.332 |                4.08e-08
 31   961 |  29.386 /  50.475 | 1.352 / 1.409 | 1.623 / 1.771 |  0.463 /  0.576 |                5.16e-08
 45  2025 |  73.735 /  97.115 | 1.650 / 2.801 | 1.607 / 12.504 |  0.687 /  3.185 |                3.53e-08
 63  3969 | 150.257 / 181.131 | 1.938 / 13.623 | 0.535 / 0.635 |  1.140 /  4.100 |                3.49e-08
sütunlar: medyan / p95 (ms); hata: göreli, float64 sonuca göre
FFT'nin NumPy doğrudan yoldan hızlı olduğu ilk k = 7
k=15: doğrudan ile FFT sonucunun farkı = 7.28e-12
ölçüm: 2 ısınma + 20 tekrar, medyan ve p95; cv2.setNumThreads(1); makinede başka işler de çalışıyor olabilir

=== 6. Gauss'un Fourier dönüşümü Gauss'tur ===
sigma=3.0: en büyük |sanal| = 9.1e-17; |FFT - exp(-sigma^2 w^2/2)| en çok = 1.67e-16; w=pi'deki kazanç: ölçülen 0.0000, kuram 0.0000
sigma=1.0: en büyük |sanal| = 1.2e-16; |FFT - exp(-sigma^2 w^2/2)| en çok = 7.19e-03; w=pi'deki kazanç: ölçülen 0.0144, kuram 0.0072
sigma=0.5: en büyük |sanal| = 5.6e-17; |FFT - exp(-sigma^2 w^2/2)| en çok = 2.83e-01; w=pi'deki kazanç: ölçülen 0.5742, kuram 0.2912
binom [1,4,6,4,1]/16: |FFT - ((1+cos w)/2)^2| en çok = 2.22e-16; kazanç w=pi/2: 0.2500, w=pi: 0.0000; varyans = 1.0000

=== 7. Alçak, yüksek ve bant geçiren filtre ===
ideal AG : geçen enerji oranı = 0.9925; DC kazancı H(0,0) = 1.000
Gauss AG : geçen enerji oranı = 0.9678; DC kazancı H(0,0) = 1.000
Gauss YG : geçen enerji oranı = 0.0111; DC kazancı H(0,0) = 0.000
Gauss BG : geçen enerji oranı = 0.0187; DC kazancı H(0,0) = 0.000
frekans Gauss'u sigma_f=0.06 <-> uzay sigma = 1/(2 pi sigma_f) = 2.6526 piksel; cv2.GaussianBlur ile fark (iç bölge) en çok = 0.005, ortalama = 0.0007
basamak, ideal AG fc=0.05      : en büyük 1.0894 (aşma %8.94), en küçük -0.0894
basamak, Gauss AG sigma_f=0.02 : en büyük 1.0000 (aşma %0.00), en küçük -0.0000

=== 8. Genlik ve faz takası ===
|A| + faz(B): bina ile korelasyon 0.087, meyve ile 0.496
|B| + faz(A): bina ile korelasyon 0.496, meyve ile -0.043
kaydırma (10,25): |genlik farkı| en çok = 2.33e-10; faz farkı (k=(0,1)) = -0.6136 rad, kuram -2 pi 25/256 = -0.6136

=== 9. Örtüşme: 1B kosinüs ve 2B bölge plakası ===
f0 = 0.25 devir/örnek -> rfft tepe frekansı = 0.2500 (kuram: |f0 - round(f0)| = 0.2500)
f0 = 0.30 devir/örnek -> rfft tepe frekansı = 0.3000 (kuram: |f0 - round(f0)| = 0.3000)
f0 = 0.75 devir/örnek -> rfft tepe frekansı = 0.2500 (kuram: |f0 - round(f0)| = 0.2500)
f0 = 0.90 devir/örnek -> rfft tepe frekansı = 0.1000 (kuram: |f0 - round(f0)| = 0.1000)
bölge plakası: yerel frekans f(r) = r/512; r=256'da 0.500 (tam çözünürlükte Nyquist)
sigma kuralı: kazanç 0.1 için sigma = r/pi*sqrt(2 ln 10) = 2.7323 (r=4); r/2 = 2.0
yöntem                          korunan RMS (r<24)  örtüşme RMS (96<r<250)
(ideal)                                     0.3700                  0.0000
doğrudan seyreltme [::4]                    0.3700                  0.3539
Gauss sigma=1 + [::4]                       0.3613                  0.0623
Gauss sigma=2 (r/2) + [::4]                 0.3365                  0.0040
Gauss sigma=2.73 + [::4]                    0.3103                  0.0003
cv2.resize INTER_LINEAR                     0.3665                  0.1740
cv2.resize INTER_AREA                       0.3578                  0.0503
cv2.pyrDown x2                              0.3285                  0.0009

=== 10. Ara değerleme: NumPy ile cv2.resize karşılaştırması ===
en yakın           64->160: |NumPy - cv2| en çok = 0.00e+00
en yakın           64->40 : |NumPy - cv2| en çok = 0.00e+00
iki doğrusal       64->160: |NumPy - cv2| en çok = 1.53e-05
iki doğrusal       64->40 : |NumPy - cv2| en çok = 1.34e-05
iki kübik a=-0.75  64->160: |NumPy - cv2| en çok = 4.48e-05
iki kübik a=-0.75  64->40 : |NumPy - cv2| en çok = 3.66e-05
iki kübik a=-0.5: cv2.INTER_CUBIC'ten fark en çok = 8.060
iki kübik a=-1.0: cv2.INTER_CUBIC'ten fark en çok = 8.311
INTER_NEAREST_EXACT 64->40: floor((i+0.5)s) ile aynı indis oranı = 0.975, en çok indis farkı = 1
INTER_NEAREST_EXACT 64->48: floor((i+0.5)s) ile aynı indis oranı = 0.896, en çok indis farkı = 1
INTER_NEAREST_EXACT 64->160: floor((i+0.5)s) ile aynı indis oranı = 0.856, en çok indis farkı = 1
INTER_NEAREST ile INTER_NEAREST_EXACT farklı piksel oranı (64->40): 0.899
INTER_AREA x2: |blok ortalaması - cv2| en çok = 0.00e+00
INTER_AREA x4: |blok ortalaması - cv2| en çok = 0.00e+00
INTER_AREA 64->48 (oran 4/3, tam sayı değil): çıktı (48, 48), ortalama korunur: 180.2083 -> 180.2083
128 -> 512 büyütme, 512'lik özgün görüntüye PSNR (dB):
  INTER_NEAREST   22.939
  INTER_LINEAR    24.645
  INTER_CUBIC     26.135
  INTER_LANCZOS4  26.280
  NumPy kübik a=-0.5  25.895
  NumPy kübik a=-0.75 26.135
  NumPy kübik a=-1.0  26.136

=== 11. Gauss ve Laplace piramidi ===
pyrDown 512->256: |NumPy - cv2| en çok = 0.00e+00
tek boyut 481x333: NumPy (241, 167), cv2 (241, 167), fark en çok = 0.00e+00
pyrUp 256->512: |NumPy - cv2| en çok = 0.00e+00; iç bölge (2 piksel kenar hariç) = 0.00e+00
pyrUp(pyrDown(481x333)) dstsize olmadan: (482, 334); dstsize=(333, 481) ile: (481, 333)
Laplace seviyeleri: [(512, 512), (256, 256), (128, 128), (64, 64), (32, 32)]
seviye RMS: [10.06, 15.28, 21.68, 25.88]  taban ortalaması: 162.87
örnek sayısı: 349184 = özgünün 1.3320 katı (sınır 4/3 = 1.3333)
float32 geri kurma: |kurulan - özgün| en çok = 1.53e-05
uint8 Laplace (cv2.subtract kırpar): geri kurma hatası en çok = 191, ortalama = 25.20; negatif L0 oranı (float) = 0.487

=== 12. Faz korelasyonu ve titreşim ölçümü ===
işaret kuralı: b = roll(a, dy=5, dx=3) -> cv2.phaseCorrelate(a, b) = (3.0, 5.0), NumPy = (3.0, 5.0)
    gerçek (dx,dy) |    NumPy (pencereli)  yanıt |   cv2.phaseCorrelate  yanıt |   NumPy penceresiz
     (+3.00,+5.00) |      (+3.001,+5.005)  0.980 |      (+3.001,+5.005)  0.980 |    (+3.391,+4.790)
     (-7.25,+2.50) |      (-7.242,+2.163)  0.967 |      (-7.242,+2.163)  0.967 |    (-7.232,+2.617)
     (+0.40,-0.30) |      (+0.232,-0.260)  1.049 |      (+0.232,-0.260)  1.049 |    (+0.410,-0.286)
    (+12.60,-9.10) |     (+12.749,-9.118)  0.971 |     (+12.749,-9.118)  0.971 |   (+12.496,-9.183)
     (-0.10,+0.05) |      (-0.133,+0.071)  1.001 |      (-0.133,+0.071)  1.001 |    (-0.127,+0.067)
titreşim (40 kare, gürültü sigma=3): gerçek RMS genlik = 2.095 piksel; ölçülen (cv2) = 2.073
  kestirim RMS hatası: NumPy = 0.0894 piksel, cv2 = 0.0894 piksel; NumPy ile cv2 farkı en çok = 9.93e-14
vtest.avi (durağan kamera, (576, 768)), 59 kare: |dx| en çok = 0.222, |dy| en çok = 0.132, yanıt medyanı = 0.490
vtest.avi + yapay titreşim (40 kare): kestirim RMS hatası = 0.1923 piksel
süre 576x768: cv2.phaseCorrelate 27.14 ms (p95 67.90), NumPy 95.56 ms (p95 113.47)

=== 13. Çentik filtre: titreyen ışık bantları ===
satır süresi 39.06 us, titreşim 800 Hz -> bant periyodu 32.0 satır, k0 = 16
karşılaştırma: şebeke 50 Hz -> 100 Hz titreşim -> periyot 256.0 satır, k0 = 2.0
tepe arama (kx=0 sütunu, |ky|>=4): bulunan ky = 16
yöntem                                  RMS hata (temize göre)  PSNR dB
bantlı (düzeltme yok)                                   19.715    22.24
doğrusal, nokta çentik (+-k0, kx=0)                      8.857    29.19
doğrusal, şerit çentik (ky=+-k0, her kx)                  13.124    25.77
log alanı, nokta çentik (k0, 2k0, 3k0)                   4.524    35.02
Gauss bulanıklığı sigma=8                               39.740    16.15
(taban) temiz görüntüye log çentik                       4.429    35.20

Sürümler: NumPy 2.5.5, SciPy 1.18.1, OpenCV 5.1.0
toplam süre: 20.7 s
```

**Doğrulama özeti.**

- DFT matrisi ile `np.fft.fft`: 1,56×10⁻¹². Kendi FFT'miz ile `np.fft`: en çok 7,6×10⁻¹⁴.
- Konvolüsyon teoremi: doğrusal 6,37×10⁻¹², dairesel 9,09×10⁻¹², korelasyon 9,55×10⁻¹² (değer ölçeği binler).
- Gauss dönüşümü (*σ* = 3): 1,7×10⁻¹⁶; binom: 2,2×10⁻¹⁶.
- `cv2.resize`: en yakın 0; iki doğrusal 1,5×10⁻⁵; iki kübik (*a* = −0,75) 4,5×10⁻⁵; `INTER_AREA` (2 ve 4 kat) 0.
- `cv2.pyrDown` ve `cv2.pyrUp`: fark 0. Laplace geri kurma (float32): 1,53×10⁻⁵.
- `cv2.phaseCorrelate`: işaret (3, 5) → (3,0; 5,0); NumPy sürümüyle fark 9,9×10⁻¹⁴; titreşim kestirim RMS hatası 0,089 piksel.
- Çentik: RMS hata 19,715 → 4,524 (taban 4,429).

### Sık yapılan hatalar

**Hata 1: Dolgusuz FFT ile "doğrusal" konvolüsyon.** Belirti: filtrelenmiş görüntünün bir kenarında öbür kenarın gölgesi; kenar piksellerinde büyük sapma. Neden: FFT çarpımı dairesel konvolüsyondur (Bölüm 6). Kodda kenarda 3220,9 fark. Düzeltme: iki diziyi de *P* ≥ *N* + *k* − 1 boya sıfırla dolgula; sonra istenen bölgeyi kes. `scipy.signal.fftconvolve` bunu kendisi yapar.

**Hata 2: Ön süzgeçsiz küçültme.** Belirti: modele giden küçük karede çit, ızgara, tuğla ya da ekranda sahte dalgalı desen (moiré); küçük ölçekte doğruluk düşüşü. Neden: `cv2.resize(..., INTER_LINEAR)` ve `[::r]` yüksek frekansı silmez (kodda örtüşme RMS 0,1740 ve 0,3539). Düzeltme: büyük oranda önce Gauss (*σ* = (*r*/*π*)√(2 ln(1/*g*)), *r* = 4 için yaklaşık 2,7) ya da `pyrDown` zinciri; en az `INTER_AREA`. Eğitimde ve çıkarımda aynı küçültme yolunu kullan.

**Hata 3: Faz korelasyonunda işaret ve pencere.** Belirti: sabitleme titreşimi azaltacağına iki katına çıkarır; ya da kayma sürekli 0,3-0,4 piksel sapar. Neden: `phaseCorrelate(a, b)`, *b*'nin *a*'ya göre kaymasını verir; argüman sırası ters olunca işaret döner. Pencere olmadan kenar sıçraması sahte tepe üretir (kodda (3, 5) için (3,391; 4,790)). Düzeltme: sentetik `np.roll` ile işareti bir kez dene; `window=cv2.createHanningWindow(...)` ver.

**Hata 4: Laplace piramidini uint8 ile kurmak.** Belirti: geri kurulan görüntüde karanlık lekeler, kenar çevresinde siyah halo. Neden: Laplace katı işaretlidir; kodda *L*₀'ın %48,7'si negatif. `cv2.subtract` `uint8`'de negatifi 0'a kırpar. Kodda geri kurma hatası en çok 191, ortalama 25,20. Düzeltme: piramidi `float32`'de kur (hata 1,5×10⁻⁵); saklamak gerekirse 128 ekleyip ölçekle.

**Hata 5: pyrUp'ta dstsize unutmak.** Belirti: tek boyutlu görüntüde `L = G0 - cv2.pyrUp(G1)` satırı boy uyuşmazlığı hatası verir. Neden: 481 → 241 → 482. Düzeltme: `cv2.pyrUp(G1, dstsize=(G0.shape[1], G0.shape[0]))`. Sıra (genişlik, yükseklik)'tir.

**Hata 6: Spektrumu yanlış okumak.** Belirti: "tepe *k* = 500'de, çok yüksek frekans" sanılır; ya da kitaptaki formül kodda *N* kat farklı sonuç verir. Neden: *k* > *N*/2 negatif frekanstır; NumPy ileri dönüşümde 1/*N* koymaz, SZ (3.54) koyar. Düzeltme: `np.fft.fftfreq` ile frekans ekseni kur, görüntülerken `fftshift` uygula; normalleştirme kuralını bir kez yaz ve hep onu kullan.

**Hata 7: INTER\_NEAREST ile maske küçültüp yarım piksel kaydırmak.** Belirti: küçültülmüş bölütleme maskesi görüntüye göre sağa-aşağı kayık; küçük nesnelerde IoU düşer. Neden: `INTER_NEAREST` indisi ⌊*i* *s*⌋ alır, piksel merkezlerini hizalamaz (Bölüm 12). Düzeltme: etiket maskesinde `INTER_NEAREST_EXACT` kullan; görüntü ve maske için aynı geometriyi denetle.

**Hata 8: İdeal (keskin) frekans filtresi.** Belirti: filtre sonrası kenarlara paralel hayalet çizgiler. Neden: kutu biçimli *H*'nin uzay çekirdeği sinc'tir; Gibbs aşması %8,94. Düzeltme: Gauss ya da yumuşak geçişli (Hann pencereli) maske kullan.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 256×256 görüntüyü 15×15 çekirdekle FFT kullanarak doğrusal konvolüsyondan geçireceksin. Sarma olmaması için her eksende en küçük FFT boyu nedir?

a) 256

b) 263

c) 270

d) 512

**Soru 2.** `pyrDown`'un [1, 4, 6, 4, 1]/16 çekirdeğinin yeni Nyquist frekansındaki (*ω* = *π*/2) genlik kazancı nedir?

a) 0

b) 0,25

c) 0,5

d) 0,707

**Soru 3.** `cv2.phaseCorrelate(ref, kare)` (3,0; 5,0) döndürdü. Bu ne demektir?

a) Karenin içeriği referansa göre 3 piksel sağa, 5 piksel aşağı kaymış

b) Karenin içeriği 3 piksel sola, 5 piksel yukarı kaymış

c) Kare 3 satır, 5 sütun kaymış

d) Kamera 3 derece dönmüş, 5 kat büyütmüş

**Soru 4.** Bir kareyi 4 kat küçülteceksin ve ince desenlerde sahte dalga istemiyorsun. Kod 9. bölümdeki ölçüme göre hangisi en az örtüşme bırakır?

a) `cv2.resize(..., INTER_NEAREST)`

b) `cv2.resize(..., INTER_LINEAR)`

c) Gauss *σ* ≈ 2,7, sonra her 4. piksel

d) `cv2.resize(..., INTER_AREA)`

**Soru 5.** Titreyen ışık bantlarında çentik neden log alanında daha iyi çalışır?

a) Log, görüntünün gürültüsünü azaltır

b) Log alanında FFT daha hızlıdır

c) Log, bantları daha yüksek frekansa taşır

d) Bantlar çarpımsaldır; log çarpımı toplama çevirir ve bant yalnız *k*ₓ = 0 sütununda kalır

### Kendin yap

1. **Kaydırma ve faz.** *x* = [1, 0, −1, 0] için DFT'yi elle bul. Sonra *x*'i bir örnek sağa dairesel kaydır ve yeni DFT'yi kaydırma özelliğiyle bul. Hangi frekansın fazı kaç derece değişti? **Cevap:**  *X*ₖ = Σₙ *x*ₙ(−*j*)ᵏⁿ = 1 − (−*j*)²ᵏ = 1 − (−1)ᵏ. *X* = [0, 2, 0, 2]. Sinyal *k* = 1 frekanslı kosinüstür; enerji *k* = 1 ve *k* = 3 = −1'de. Kaydırma: *Y*ₖ = *X*ₖ(−*j*)ᵏ: *Y*₁ = 2(−*j*) = −2*j*, *Y*₃ = 2(*j*) = 2*j*. *Y* = [0, −2*j*, 0, 2*j*]. Denetim: *y* = [0, 1, 0, −1], *Y*₁ = 0 + 1(−*j*) + 0 + (−1)(*j*) = −2*j*. *k* = 1'in fazı 0°'den −90°'ye iner: −2*π*·1·1/4 radyan. Genlik 2 kalır. Kod: `np.fft.fft([0, 1, 0, -1])`.
2. **Küçültme için *σ*.** 1920×1080 kareyi 640×360'a (*r* = 3) küçülteceksin. Yeni Nyquist frekansında Gauss kazancı en çok 0,05 olsun. *σ* ne olmalı? İki kez `pyrDown` (*r* = 4) yapılsaydı etkin *σ* kaç olurdu? **Cevap:**  Bölüm 11: *σ* = (*r*/*π*)√(2 ln(1/*g*)). ln 20 = 2,9957; 2 ln 20 = 5,9915; karekök 2,4478. *r*/*π* = 3/3,1416 = 0,9549. *σ* = 0,9549·2,4478 = 2,337 piksel. Uygulama: `cv2.resize(cv2.GaussianBlur(img, (0, 0), 2.337), (640, 360), interpolation=cv2.INTER_AREA)`; oran tam sayı (3) olduğundan `INTER_AREA` 3×3 blok ortalaması alır ve Gauss'un üstüne küçük bir ek süzme ekler. İki `pyrDown`: Bölüm 13, *σ*₂² = (4² − 1)/3 = 5, *σ*₂ = 2,236. Kod 9. bölümdeki tabloya `sigma_kural(3, 0.05)` satırını ekle; 2,337 basmalı.
3. **Titreşimsiz pozlama.** Işık *L*(*t*) = *L*₀(1 + *m* sin 2*πft*), *f* = 100 Hz. Bir satır [*t*, *t* + *T*] aralığında ışık topluyor. Satırlar arası parlaklık farkının genliğini *T*'ye bağlı bul. *T* = 1, 8 ve 10 ms için bant genliğini *m* cinsinden hesapla. **Cevap:**  ∫ₜᵗ⁺ᵀ *L* *ds* = *L*₀[*T* + (*m*/2*πf*)(cos 2*πft* − cos 2*πf*(*t* + *T*))]. Kosinüs farkını çarpıma çevir: cos *α* − cos *β* = 2 sin((*α* + *β*)/2) sin((*β* − *α*)/2). Değişen terim (*m*/*πf*) sin(*πfT*) sin(2*πft* + *πfT*). Ortalamaya (*L*₀*T*) bölünen genlik: *m*|sin(*πfT*)|/*πfT*. *fT* tam sayıysa sıfırdır. *T* = 10 ms: *πfT* = *π*, sin *π* = 0: bant yok. *T* = 8 ms: *πfT* = 2,5133, sin = 0,5878, genlik 0,234 *m*. *T* = 1 ms: *πfT* = 0,3142, sin = 0,3090, genlik 0,984 *m*. Kısa pozlama (gündüz, parlak sahne) bantları neredeyse tam gösterir; anti-flicker ayarı pozlamayı 10 ms'nin katına kilitler. Kod 13. bölümde `bantli`'yı bu genlikle yeniden üretip çentik sonucunu karşılaştırabilirsin.

**Medium yazısı fikri.** Başlık: "Görüntüyü küçültmek neden bu kadar zor: örtüşme, piramitler ve titreyen ışık". Üç şekil: (1) Şekil 1'deki aynı noktalardan geçen iki kosinüs; (2) Şekil 6'daki bölge plakası küçültme karşılaştırması ve Bölüm 11'deki tablo; (3) Şekil 11'deki LED bantlarının log alanında silinmesi.

## Konu 4: OpenCV ile verimli uygulama

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0003).** 8 bitlik bir kanalda sRGB gaması gibi bir nokta işlemi (point operator) uygulanıyor. Girdi kaç farklı değer alabilir? Bu, işlemi hızlandırmak için ne söyler?

**Soru 2 (Ders 0005).** *k*×*k* ayrılabilir (separable) bir çekirdekle süzmede piksel başına kaç çarpma gerekir?

**Soru 3 (Ders 0004).** `cv2.imread` renkli bir JPEG'i hangi düzende ve hangi kanal sırasıyla döndürür?

### Neden gerekli

Bir IP kamera saniyede 25 kare gönderir. Her kare için 40 ms vardır. Bu sürede kare çözülür, ön işlenir, modele verilir ve sonuç işlenir. Ön işlemenin bütçesi çoğu zaman birkaç milisaniyedir. Aynı matematik dört farklı yazımla 0,3 ms ile 25 saniye arasında sürer. Fark algoritmada değil, uygulamadadır:

- **Bellek düzeni.** Yanlış düzendeki dizi OpenCV'ye girerken sessizce kopyalanır ya da çıktı olarak hiç kabul edilmez.
- **Bellek ayırma.** Her karede yeni çıktı dizisi ayırmak işlemin kendisinden pahalı olabilir.
- **Veri türü.** `uint8` yerine `float32` bellek trafiğini 4 katına çıkarır. NumPy'nin `uint8` toplaması ise taşar ve sessizce yanlış sonuç verir.
- **Paralellik.** OpenCV kendi iş parçacıklarını kullanır ve çağrı boyunca Python'un GIL kilidini bırakır. Bunu bilmeyen kod çekirdekleri boşa harcar ya da aşırı abone eder.
- **Ölçüm.** Isınmasız, ortalamaya dayanan tek ölçüm yanıltır. Gerçek zamanlı sistemde medyan değil, kuyruk (p95, p99) karar verir.
- **Gecikme.** Kamera sürücüsünün tamponu yavaş işleyen bir hatta karelerin saniyelerce eski olmasına yol açar.

Bu derste aynı hattı (gama + Gauss + eşik) dört yolla yazıyoruz ve her farkı türetiyoruz. Bu derste kamera karesi yerine OpenCV örnek videosu (`vtest.avi`) kullanılır; ilk kare 1920×1080'e büyütülür ve tam HD bir IP kamera karesi gibi işlenir.

### Sezgi

Görüntüyü bir kitap rafı gibi düşün. Raf tek sıradır: bellek tek boyutludur. Görüntünün satırları rafa art arda dizilir. Bir satırdan sonrakine geçmek için kaç bayt atlanacağı satır adımıdır (stride). Bir ROI (region of interest, ilgi bölgesi) almak, rafa yeni kitap koymak değildir. Yalnız "şu kitaptan başla, her satırda şu kadar oku, sonra şu kadar atla" diyen bir not yazarız. Bu not görünümdür (view). Kitapları başka rafa taşımak kopyadır (copy).

OpenCV'nin `cv::Mat` türü de aynı notu tutar: başlangıç adresi, satır sayısı, sütun sayısı, eleman türü ve satır adımı. NumPy dizisi bu nota uyuyorsa OpenCV aynı belleği kopyasız kullanır. Uymuyorsa ya kopyalar ya da reddeder. Şekil 1 4×6 piksellik, 3 kanallı bir görüntünün bellekteki yerini ve bir ROI'yi gösterir.

![4x6x3 görüntünün bellek düzeni ve ROI görünümü](gorsel/k4-sek-01.png)

*Şekil 1. Üstte 4×6 piksellik 3 kanallı görüntü; her kutudaki sayı pikselin ilk baytının (B) düz bellekteki konumudur. Mavi kutular `img[1:3, 2:5]` ROI'sidir. Altta aynı bellek tek sıra hâlinde: ROI'nin ilk satırı 24. bayttan başlar, 9 bayt sürer; sonraki satır 18 bayt ileridedir. Arada 9 baytlık boşluk vardır; ROI bu yüzden C-bitişik değildir ama yine görünümdür.*

İkinci sezgi zamanla ilgilidir. Kare bütçesini bir bant gibi düşün. 40 ms'lik bantta her aşama bir parça kaplar: çözme, ön işleme, model, son işleme. Bant taşarsa ya kare atlanır ya da kareler kuyrukta bekler ve gecikme büyür. Şekil 2 bütçeyi ve `UMat`'in ek maliyetlerini gösterir.

![40 ms kare bütçesi ve UMat yükleme indirme maliyeti](gorsel/k4-sek-02.png)

*Şekil 2. Üstte 40 ms'lik kare bütçesinin örnek dağılımı: çözme 5 ms, model 25 ms ve son işleme 2 ms varsayımdır; ön işlemeye 8 ms kalır (şekilde 1 ms kullanılmış, 7 ms boş). Altta aynı ön işleme hattının dört yazımının ölçülen medyanı aynı ölçekte (16 piksel = 1 ms). Yalnız OpenCV sürümleri bütçeye sığar.*

### Matematik: adım adım

**Gösterim.** *H*, *W*, *C*: satır, sütun ve kanal sayısı. *b*: bir elemanın bayt sayısı (`uint8` için 1, `float32` için 4). `s_y, s_x, s_c`: satır, sütun ve kanal yönündeki adım (bayt). *N* = *HW*: piksel sayısı. *T*: kare aralığı (ms). *P*: bir karenin işleme süresi (ms). *B*: tampondaki kare sayısı. *n*: tekrar sayısı ya da iş parçacığı sayısı (bağlamdan belli). Metinde ondalık ayırıcı virgüldür; kod çıktısında noktadır.

#### 1. Bellek eşlemesi: HWC düzeni ve adres formülü

Bellek tek boyutlu bir bayt dizisidir. Üç boyutlu dizi bu diziye bir kuralla yerleştirilir. NumPy'nin varsayılanı ve `cv2.imread`'in döndürdüğü düzen C sırasıdır (row-major): son indis en hızlı değişir. Görüntü için bu HWC (height, width, channel) düzenidir.

![Türetme kartı: 1. Bellek eşlemesi: HWC düzeni ve adres formülü](gorsel/k4-tur-01.png)

*Türetme kartı: Bellek eşlemesi: HWC düzeni ve adres formülü (adımlar numaralı).*

`cv::Mat` aynı bilgiyi başka adla tutar: `data` başlangıç işaretçisi, `step[0]` satır adımı (`s_y`), `elemSize()` bir pikselin bayt sayısı (*Cb*). `cv::Mat`'in ek bir kısıtı vardır: bir pikselin kanalları bitişik ve bir satırın pikselleri bitişik olmalıdır. Yani `s_c = b` ve *s*ₓ = *Cb* şarttır; yalnız `s_y ≥ WCb` serbesttir. Satır sonunda boşluk olabilir, piksel arasında olamaz.

> **Sonuç: cv::Mat uyumluluk koşulu.** Bir NumPy dizisi kopyasız `cv::Mat` olur ancak ve ancak `s_c = b`, *s*ₓ = *Cb* ve `s_y ≥ WCb` ise (`s_y > 0`). Koşul sağlanmazsa OpenCV girdiyi sessizce kopyalar; çıktıyı (`dst` ya da çizim hedefi) ise "Layout of the output array … is incompatible with cv::Mat" hatasıyla reddeder (kod 1. bölüm).

#### 2. Görünüm, kopya ve ROI

Dilimleme yeni bellek ayırmaz. `img[y0:y1, x0:x1]` için yeni dizi tanımı:

![Türetme kartı: 2. Görünüm, kopya ve ROI](gorsel/k4-tur-02.png)

*Türetme kartı: Görünüm, kopya ve ROI (adımlar numaralı).*

Kopyasız olmanın iki yüzü vardır. Hızlıdır: 1080p karede ROI almak sabit zamanlıdır. Ama ROI'ye yazmak asıl görüntüyü değiştirir. Kodda `cv2.rectangle(roi, …)` sonrası `img[1,2]` değeri `[255 255 255]` olur. Bağımsız bir parça gerekiyorsa `.copy()` kullanılır: adımlar (9, 3, 1)'e döner, ortak bellek kalmaz.

Koşulu bozan dört sık görünüm:

- `img[..., 0]`: tek kanal. Yeni dizi 2B, eleman 1 bayt, ama *s*ₓ = 3. `cv::Mat` 1 kanallı dizide *s*ₓ = 1 ister.
- `img[:, ::2]`: sütun atlama. *s*ₓ = 6 ≠ *Cb* = 3.
- `img.transpose(1, 0, 2)`: `s_y = 3 < s_x = 18`. Satır adımı piksel adımından küçük.
- `bgr[..., ::-1]`: kanal sırasını çevirir. `s_c = −1`: negatif adım. `np.ascontiguousarray` ile kopyalanınca (1536, 3, 1) olur.

#### 3. Bellek ayırma maliyeti ve `dst=`

OpenCV'nin Python işlevleri çıktıyı döndürür. `dst` verilmezse her çağrı yeni bir dizi ayırır. Neden pahalı olabilir?

![Türetme kartı: 3. Bellek ayırma maliyeti ve dst=](gorsel/k4-tur-03.png)

*Türetme kartı: Bellek ayırma maliyeti ve dst= (adımlar numaralı).*

`cv2.add(a, b)` yeni dizi ile 0,621 ms, `dst=tampon` ile 0,020 ms sürdü. Toplamanın kendisi ihmal edilebilir; sürenin %97'si ayırma ve sayfa hatasıdır.

**Dikkat: dst türü uymazsa.** `dst` dizisinin biçimi ya da türü sonuçla uymazsa OpenCV hata vermez. Yeni dizi ayırır ve onu döndürür. Kodda `float32` dst verdik; dönen nesne dst değildir (`r2 is yanlis` → `False`), türü `uint8`'dir. Kural: dönen değeri her zaman kullan ya da `r is dst` ile bir kez denetle.

#### 4. Nokta işlemi, arama tablosu ve gama

SZ §3.1.1 nokta işlemini *g*(*i*, *j*) = *h*(*f*(*i*, *j*)) olarak tanımlar (SZ (3.2)). Gama düzeltmesi örneğidir: `g = f^(1/γ)`, *γ* ≈ 2,2 (SZ (3.7)). 8 bitlik değer için [0, 1]'e ölçekleyip geri döneriz:

![Formül: \mathrm{LUT}[v] = \mathrm{round}\!\left(255\left(\frac{v}{255}\right)^{1/\gamma}\right), \qquad v = 0, 1, \dots, 255.](gorsel/k4-form-01.png)

![Türetme kartı: 4. Nokta işlemi, arama tablosu ve gama](gorsel/k4-tur-04.png)

*Türetme kartı: Nokta işlemi, arama tablosu ve gama (adımlar numaralı).*

#### 5. Veri türü ve doygun aritmetik

**NumPy'nin `uint8` aritmetiği modülerdir.** İki `uint8` toplandığında sonuç da `uint8`'dir ve 2⁸ = 256'ya göre kalan alınır:

![Formül: a \oplus b = (a + b) \bmod 256.](gorsel/k4-form-02.png)

Örnek: 250 + 10 = 260 ≡ 4; 10 − 20 = −10 ≡ 246; 100·3 = 300 ≡ 44. Parlak piksel kararır, karanlık piksel parlar.

**OpenCV'nin aritmetiği doygundur (saturating).** `saturate_cast` tanımı:

![Formül: \mathrm{sat}(x) = \min\!\big(\max(\mathrm{round}(x),\, 0),\, 255\big).](gorsel/k4-form-03.png)

250 + 10 → 255, 10 − 20 → 0, 100·3 → 255. Yuvarlama yarımı çifte yuvarlar: `cv2.multiply([7, 5, 3], 0.5)` → `[4 2 2]` (3,5 → 4; 2,5 → 2; 1,5 → 2; kod 3. bölüm).

**Ortalama hatasının ispatı.** NumPy'de `(a + b) // 2` yazılıyor, *a*, *b* `uint8`.

![Türetme kartı: 5. Veri türü ve doygun aritmetik](gorsel/k4-tur-05.png)

*Türetme kartı: Veri türü ve doygun aritmetik (adımlar numaralı).*

Çözüm: `cv2.addWeighted(a, 0.5, b, 0.5, 0)` (en çok 0,5 DN yuvarlama hatası: *a* + *b* tekse (*a* + *b*)/2 yarımlı çıkar) ya da önce `int16`'ya çevirmek.

**Tür seçimi.** 1080p gri kare `uint8`'de 2,07 MB, `float32`'de 8,29 MB, `float64`'te 16,59 MB'tır. Bellek trafiği aynı oranda büyür. SIMD yazmacına sığan eleman sayısı da türe bağlıdır: 256 bitlik AVX2 yazmacı 32 adet 8 bitlik ya da 8 adet 32 bitlik eleman tutar. OpenCV 8 bitlik Gauss'u sabit noktalı (fixed-point) tam sayı aritmetiğiyle hesaplar. Ölçüm (5×5 Gauss, 1080p): `uint8` 0,70 ms, `float32` 2,99 ms, `float64` 11,28 ms. Kural: girdi ve çıktı 8 bitse hattı 8 bitte tut; ara sonuçta hassasiyet gerekiyorsa (türev, birikim, normalleştirme) `float32`'ye geç; `float64`'ü yalnız sayısal kararlılık gerektiren yerde (Aşama 1, Ders 0002'deki SVD gibi) kullan.

#### 6. Aynı hat, dört yazım: maliyet modeli

Hat üç adımdır. Her adımın formülü:

![Türetme kartı: 6. Aynı hat, dört yazım: maliyet modeli](gorsel/k4-tur-06.png)

*Türetme kartı: Aynı hat, dört yazım: maliyet modeli (adımlar numaralı).*

**Python döngüsü.** Her piksel için yorumlayıcı 25 çarpma-toplama, 30 sınır yansıtma çağrısı (satır için 5, sütun için 25) ve dizi erişimi yapar. Her Python işlemi onlarca nanosaniye ile birkaç yüz nanosaniye arası sürer: tür denetimi, nesne oluşturma, başvuru sayacı. Ölçüm: 11,84 µs/piksel. 1080p'de 11,84·2 073 600 ≈ 24,5 s/kare.

**NumPy.** Döngü C'ye iner, ama her işlem bütün diziyi bir kez gezen bir geçiştir (pass) ve çoğu yeni geçici dizi ayırır. `hat_numpy`'de geçişleri sayalım: tablo okuma 1, `np.pad` 1, `astype` 1, yatay süzgeç 5 dokunuş × 2 (çarpım geçici dizisi + toplama) = 10, dikey 10, `rint` 1, karşılaştırma 1, `where` 1, `astype` 1. Yaklaşık 27 geçiş. Bir tuzak daha var: `K1[j]` bir NumPy `float64` skaleridir. NumPy 2'nin tür kuralı (NEP 50) `K1[j] * p` çarpımını `float64`'e yükseltir. O hâlde 10 çarpım geçici dizisinin her biri 16,6 MB'tır (yaklaşık 4050 sayfa). Bölüm 3'teki 0,74 µs ile geçici dizi başına yaklaşık 3 ms yalnız sayfa hatası. Ölçüm 111,5 ms (kod 5. bölüm) ve 142,8 ms'dir (kod 7. bölüm; yük altında oynak).

**OpenCV.** Üç işlev, üç geçiş. Her geçiş 2,07 MB okur, 2,07 MB yazar: toplam 6·2,07 = 12,4 MB. Gauss satır tamponlarını önbellekte tutar; ara dizi oluşturmaz. Kod SIMD ile yazılmıştır (bu pakette AVX2 ve AVX-512 dağıtımı var), iş parçacıklarına bölünür ve bazı işlevler Intel IPP'ye gider (SZ Ek C.2 OpenCV'nin IPP'den yararlandığını yazar). Ölçüm 0,274 ms: etkin bant genişliği 12,4/0,274 ≈ 45 GB/s. Bütün kare bu işlemcinin L3 önbelleğine sığar.

> **Sonuç: hızın kaynağı.** Fark üç kaynaktan gelir: (1) yorumlayıcı yükü (döngü → NumPy, yaklaşık 220 kat); (2) geçiş ve geçici dizi sayısı ile veri türü (NumPy → OpenCV, tabloda 407,5 kat; yüke göre 200-500 kat); (3) iş parçacığı ve SIMD. Sonuç pikselleri aynıdır: kırpıntıda döngü, NumPy ve OpenCV eşik çıktısı arasında 0 farklı piksel; 1080p'de Gauss ara çıktısı en çok 1 DN farklı (OpenCV'nin sabit noktalı yuvarlaması), eşik çıktısında 2 073 600 pikselin 49'u farklı (değer tam 127/128 sınırında).

#### 7. İş parçacığı: Amdahl yasası ve GIL

`cv2.setNumThreads(n)`, OpenCV'nin kendi paralel döngüleri (`parallel_for_`) için iş parçacığı sayısını belirler. Bu paket Windows'ta "Concurrency" paralel çatısıyla derlenmiştir. `setNumThreads(-1)` varsayılana döner (bu makinede 16).

**Amdahl yasası.** Tek iş parçacığında süre *T*₁. İşin *p* kesri paralelleşir, 1 − *p* kesri sıralı kalır.

![Türetme kartı: 7. İş parçacığı: Amdahl yasası ve GIL](gorsel/k4-tur-07.png)

*Türetme kartı: İş parçacığı: Amdahl yasası ve GIL (adımlar numaralı).*

**Ölçümden *p*.** `bilateralFilter` (*d* = 9, 1080p): *T*₁ = 43,68 ms, *T*₁₆ = 9,74 ms, *S*(16) = 4,48. 1/*S* = (1 − *p*) + *p*/16 ⇒ 0,2230 = 1 − (15/16)*p* ⇒ *p* = (1 − 0,2230)·16/15 = 0,829. Bu *p* ile kuram: *S*(2) = 1,71, *S*(4) = 2,64, *S*(8) = 3,64. Ölçülen: 1,58; 2,55; 3,77. Amdahl yaklaşık tutar ama tam değil. İki neden: işlemci 8 fiziksel çekirdekli, 16 mantıksal (SMT); 8'den sonra iki mantıksal çekirdek aynı yürütme birimlerini paylaşır. İkincisi: ölçüm sırasında başka işler çalışıyordu (Windows işlemci yükü çalıştırmadan sonra %100 okundu). Sonuç: *p* "işin paralel kesri" değil, bu makinede bu yükteki etkin değerdir.

**GIL.** CPython'da (3.12) aynı anda yalnız bir iş parçacığı Python bayt kodu çalıştırabilir: küresel yorumlayıcı kilidi (global interpreter lock, GIL). Saf Python döngüsünü 4 iş parçacığına bölmek hızlandırmaz. OpenCV'nin Python bağlayıcısı ise her C++ çağrısının çevresinde GIL'i bırakır. O hâlde OpenCV çağrısı yapan Python iş parçacıkları gerçekten paralel çalışır. Ölçüm (16 kare, her biri `GaussianBlur σ=3`, `setNumThreads(1)`): sıralı 64,1 ms, 4 iş parçacığı 19,8 ms, hızlanma 3,23. Saf Python döngüsü: 269,8 ms ve 278,7 ms, hızlanma 0,97 (her biri 1 ısınma, 20 tekrar, medyan).

**Aşırı abonelik (oversubscription).** 4 Python iş parçacığı × 16 OpenCV iş parçacığı = 64 iş parçacığı, 16 mantıksal çekirdekte yarışır. Bağlam değiştirme ve önbellek kirlenmesi süreyi artırır. Kural: dışarıda *m* Python iş parçacığı varsa OpenCV'ye ⌊16/*m*⌋ ya da 1 ver. Bu deneyde `setNumThreads(1)` bu yüzden kullanıldı.

#### 8. Kare bütçesi: 40 ms, hat ve çözünürlük

**Bütçe.** Kare hızı *f* ise kare aralığı *T* = 1/*f*. *f* = 25 için *T* = 1000/25 = 40 ms.

**Sıralı ve boru hattı (pipeline) çalışma.** Aşamaların süresi *t*₁, …, *t*ₘ olsun.

![Türetme kartı: 8. Kare bütçesi: 40 ms, hat ve çözünürlük](gorsel/k4-tur-08.png)

*Türetme kartı: Kare bütçesi: 40 ms, hat ve çözünürlük (adımlar numaralı).*

**Örnek bütçe** (Şekil 2). Model çıkarımı 25 ms, çözme 5 ms, son işleme 2 ms (varsayım). Ön işlemeye 40 − 25 − 5 − 2 = 8 ms kalır. 1080p'de NumPy hattı (142,83 ms) sığmaz. OpenCV hattı (0,441 ms) sığar.

**Çözünürlük düşürme.** Görüntüyü her eksende *s* ile ölçekle (*s* < 1). Piksel sayısı *N*′ = *s*²*N*.

![Türetme kartı: 8. Kare bütçesi: 40 ms, hat ve çözünürlük](gorsel/k4-tur-09.png)

*Türetme kartı: Kare bütçesi: 40 ms, hat ve çözünürlük (adımlar numaralı).*

Ölçüm NumPy hattında *t* ∝ *N*'i kabaca doğrular: 1080p 142,83 ms; 720p, 540p ve 360p için kuram 142,83·(0,4444; 0,25; 0,1111) = 63,5; 35,7; 15,9 ms, ölçülen 54,21; 34,38; 13,46 ms. Ölçülenler kuramın altındadır: 1080p ölçümü yük altında yüksek kalmıştır (aynı hat kodun 5. bölümünde 111,52 ms). OpenCV hattında *a* + *bN* modeli: 1080p ve 360p noktalarından *b* = (0,441 − 0,109)/(2 073 600 − 230 400) = 1,80×10⁻⁷ ms/piksel, *a* = 0,068 ms. 720p tahmini 0,234, ölçülen 0,191 ms.

**ROI ile bütçe.** Olayın olabileceği bölge karenin yalnız bir parçasıysa (yol şeridi, kapı önü) yalnız o bölge işlenir. ROI kopyasızdır (Bölüm 2). Süre ROI alanıyla orantılıdır. Kodda 1080p'nin alt orta 960×540 bölgesi: OpenCV 0,137 ms; tam kare 0,441 ms. Küçültmeden farkı: ROI çözünürlük kaybettirmez; uzak ve küçük nesne kaybolmaz. Ödünleşim: ROI dışında olan biteni görmezsin.

#### 9. T-API (`UMat`) ve `cv2.cuda`

**T-API (transparent API).** Aynı OpenCV işlevi, girdi `cv2.UMat` ise OpenCL çekirdeğiyle çalışmayı dener. OpenCL yoksa ya da kapalıysa (`cv2.ocl.setUseOpenCL(False)`) aynı çağrı CPU'da çalışır. Kod değişmez; yalnız veri türü değişir. Bu makinede varsayılan OpenCL aygıtı GPU'dur (NVIDIA sürücüsünün OpenCL'i). Ders kuralı "yalnız CPU" olsa da `UMat`'i denemek için bu aygıt kullanıldı; iş çok küçüktür.

**Maliyet modeli.** *m* çekirdekli bir zincirin süresi

![Formül: t_{\text{UMat}} = t_{\text{yükle}} + \sum_{i=1}^{m}\big(t_{\text{başlat}} + t_{\text{çekirdek},i}\big) + t_{\text{eşzaman}} + t_{\text{indir}}.](gorsel/k4-form-04.png)

![Türetme kartı: 9. T-API (UMat) ve cv2.cuda](gorsel/k4-tur-10.png)

*Türetme kartı: T-API (UMat) ve cv2.cuda (adımlar numaralı).*

**Ölçüm.** Gauss + LUT + eşik zinciri, 1080p: veri aygıttayken 4,33 ms; yükle + hesapla + indir 6,08 ms (p95 11,13); OpenCL kapalı `UMat` 2,61 ms; düz OpenCV 0,274 ms. Ayrı ayrı: yalnız yükleme 0,86 ms, yalnız indirme 0,65 ms, aygıtta tek `add` 4,10 ms (p95 10,80). Yükleme kuramsal alt sınırın (0,065 ms) yaklaşık 13 katı, tek `add` yaklaşık 60 katıdır. Kopya değil, aygıtın paylaşımı ve başlatma gecikmesi baskındır: GPU aynı anda ekranı ve başka süreçleri de çalıştırıyordu. Yükle + hesapla + indir ölçümü çalıştırmalar arasında 6-253 ms arasında oynadı (önceki bir çalıştırmada medyan 252,7 ms, p95 563,8 ms).

> **Sonuç: UMat ne zaman.** UMat yalnız şu durumda kazandırır: zincir uzun, her çekirdek ağır (büyük çekirdekli süzgeç, büyük çarpıtma, yoğun akış), veri aygıtta kalıyor ve aygıt boşta. Hafif, bellek sınırlı 8 bitlik işlemlerde CPU'daki OpenCV daha hızlıdır ve daha kararlıdır. Karar ölçümle verilir; p95 de bakılır.

**`cv2.cuda`.** CUDA modülü açık bellek yönetimi ister: `cv2.cuda.GpuMat` aygıt belleğindeki dizidir; `upload()` ana bellekten aygıta, `download()` aygıttan ana belleğe kopyalar. T-API'nin aksine kopya kendiliğinden olmaz; programcı ne zaman kopyalanacağını seçer. Maliyet modeli yukarıdakiyle aynıdır. pip ile kurulan `opencv-contrib-python` paketi CUDA'sız derlenir: modül adı vardır ama `getCudaEnabledDeviceCount()` 0 döner ve `GpuMat.upload` "(-216:No CUDA support)" hatası verir (kod 8. bölüm). CUDA modülü için OpenCV kaynaktan `WITH_CUDA=ON` ile derlenmelidir. CUDA temelleri: [Aşama 8, Ders 0002](../../asama-8/lessons/0002-cuda-is-parcacigi-hiyerarsisi.html)-[0004](../../asama-8/lessons/0004-cuda-akislar-cuda-graphs.html).

#### 10. Ölçüm yöntemi: ısınma, tekrar, medyan, p95

**Isınma (warm-up).** İlk çağrılar sistematik olarak yavaştır: tembel ilklendirme, OpenCL derleme, ilk dokunuş sayfa hataları (Bölüm 3), soğuk önbellek, düşük işlemci frekansı. Kodda yeni bir OpenCL çekirdeğinin ilk çağrısı (derleme dahil) 6,43 ms; ısınmasız 50 ölçümün ilk üçü 1,806; 2,105; 1,572 ms, medyan 1,704 ms. Bu çalıştırmada ilk üç ölçüm medyana yakındır; ilk çağrı ise yaklaşık 4 kat yavaştır. Isınma çağrıları ölçüme katılmaz.

**Neden medyan.** *n* ölçümden biri çok büyükse (işletim sistemi kesintisi) ortalama Δ/*n* kadar kayar; tek bir aykırı ölçüm ortalamayı istediği kadar bozabilir. Medyanı bozmak için ölçümlerin yarısının bozulması gerekir: kırılma noktası (breakdown point) %50'dir. Elle örnekte bir 9,8 ms ölçümü ortalamayı 4,72'ye çıkarır; medyan 4,15'te kalır.

**p95 tanımı.** Ölçümleri sırala: *x*₍₀₎ ≤ … ≤ *x*₍ₙ₋₁₎ (0 tabanlı). *q* yüzdeliği için *h* = (*n* − 1)*q*. Doğrusal ara değerleme (NumPy varsayılanı):

![Formül: \mathrm{p}_q = x_{(\lfloor h \rfloor)} + \big(h - \lfloor h \rfloor\big)\big(x_{(\lfloor h \rfloor + 1)} - x_{(\lfloor h \rfloor)}\big).](gorsel/k4-form-05.png)

Gerçek zamanlı sistemde p95 önemlidir: p95 40 ms'yi aşıyorsa karelerin %5'i bütçeyi aşar. Kodda 1000 ölçümlük OpenCV hattında medyan 0,398 ms ama p95 2,130 ms, p99 7,153 ms, en büyük 11,727 ms. Bu kuyruk hattın değil, makinedeki yükün etkisidir: başka işler işlemciyi doldurduğunda iş parçacıkları bekler.

**Medyanın güven aralığı.** Ölçümler bağımsız ve aynı dağılımlı olsun (varsayım). Gerçek medyan *m* için her ölçümün *m*'den küçük olma olasılığı 1/2'dir.

![Türetme kartı: 10. Ölçüm yöntemi: ısınma, tekrar, medyan, p95](gorsel/k4-tur-11.png)

*Türetme kartı: Ölçüm yöntemi: ısınma, tekrar, medyan, p95 (adımlar numaralı).*

Aralık dağılımın biçimini varsaymaz; bağımsız ve aynı dağılımlı (sürekli) ölçüm ister. *j*, *k* normal yaklaşımla seçildiği için kapsama tam %95 değil, yaklaşıktır. Ama ölçümler tam bağımsız değildir: ısı, frekans ve arka plan yükü zamanla değişir. Aynı hattı kodun 5. ve 7. bölümlerinde iki kez ölçtük: NumPy 1080p medyanı 111,52 ve 142,83 ms. Fark güven aralığından çok büyüktür; ölçüm koşulu değişmiştir. Kural: karşılaştırılan sürümleri aynı koşulda, ardı ardına ölç; ölçüm koşulunu (ısınma, tekrar, medyan, yük) sonuçla birlikte yaz.

**Saat.** `time.perf_counter_ns()` tekdüze, yüksek çözünürlüklü saattir. OpenCV'nin `getTickCount()` / `getTickFrequency()` çifti aynı işi görür; bu makinede frekans 10⁹ Hz. Ayrıntılı profil çıkarma (hangi işlev ne kadar): [Aşama 8, Ders 0005](../../asama-8/lessons/0005-cikarim-profili-nsight-systems.html).

#### 11. `VideoCapture` ve tampon gecikmesi

`cap = cv2.VideoCapture(kaynak)` dosya, kamera aygıtı ya da akış adresi açar. `cap.read()` iki adımdır: `grab()` sıradaki kareyi alır ve çözer; `retrieve()` onu BGR diziye çevirir. `cap.read(tampon)` var olan diziye yazar (Bölüm 3'teki `dst=` fikri). Kodda `vtest.avi` (FFMPEG arka ucu, 768×576, 10 FPS, 795 kare): `read()` medyan 1,152 ms, `grab()` 0,300 ms.

Canlı kamerada sürücü ve arka uç birkaç kareyi tamponda tutar. Okuyucu yavaşsa tampon dolar ve okunan kare eski olur. Model kuralım (Şekil 3):

![Türetme kartı: 11. VideoCapture ve tampon gecikmesi](gorsel/k4-tur-12.png)

*Türetme kartı: VideoCapture ve tampon gecikmesi (adımlar numaralı).*

Kontrol (kod 10. bölüm, *T* = 40, *P* = 60): *B* = 4: kuram [200, 240), benzetim 200-220 ms. *B* = 16: kuram [920, 960), benzetim 920-940 ms. Model işlem hızını değiştirmez; yalnız tampon büyüdükçe kareyi eskitir. 16 karelik tamponda olay ekranda neredeyse 1 saniye geç görünür.

**Çözüm.** Ayrı bir okuyucu iş parçacığı kareleri sürekli okur ve yalnız en yenisini tutar; işleyici her seferinde en yeni kareyi alır. Gecikme [0, *T*) aralığına iner (benzetimde 20 ms). Bedel: kareler atlanır; işlenen kare hızı 1/*P* (60 ms'de 16,7 FPS), 25 karenin yaklaşık üçte biri hiç işlenmez. Bazı arka uçlar `CAP_PROP_BUFFERSIZE` ile tampon boyunu kabul eder; dosya arka ucu kabul etmedi (`set` → `False`). Bu yüzden okuyucu iş parçacığı arka uçtan bağımsız çözümdür. RTSP akışı ve donanım kod çözme: [Aşama 8, Ders 0023](../../asama-8/lessons/0023-rtsp-ffmpeg-donanim-kod-cozme.html).

![Sürücü tamponu FIFO gecikmesi ve en yeni kare stratejisi](gorsel/k4-sek-03.png)

*Şekil 3. Üstte FIFO sürücü tamponu: işleyici kameradan yavaşken tampon dolu kalır ve her okunan kare *B* okuma önce girmiştir. Altta gecikme aralıkları: *B* = 1 için 20-60 ms, *B* = 4 için 200-240 ms; en yeni kare stratejisinde 0-40 ms.*

### Elle örnek

Her ara sonucu yaz. Kodun 1. ve 3. bölümü aynı sayıları basar.

#### Adım 1: adres ve ROI

*H* = 4, *W* = 6, *C* = 3, `uint8` (*b* = 1). Adımlar: `s_c = 1`, *s*ₓ = *Cb* = 3, `s_y = WCb = 18`: `(18, 3, 1)`.

- (*y*, *x*, *c*) = (2, 3, 1): 2·18 + 3·3 + 1·1 = 36 + 9 + 1 = 46. Dizi 0, 1, 2, … ile doldurulduğu için değer de 46'dır. Kod: `img[y,x,c] = 46`.
- ROI `img[1:3, 2:5]`: başlangıç kayması 1·18 + 2·3 = 24 bayt. Biçim (2, 3, 3), adımlar yine (18, 3, 1). Bir ROI satırı 3·3 = 9 bayt; satır adımı 18: arada 9 bayt boşluk. C-bitişik değil, ortak bellek var. Kod: kayma 24, `C-bitişik False`, `ortak bellek True`.
- `roi.copy()`: yeni dizi (2, 3, 3), bitişik: `s_y = 3·3 = 9`. Adımlar `(9, 3, 1)`.

#### Adım 2: gama tablosunun bir girişi

*v* = 64, *γ* = 2,2.

1. 64/255 = 0,25098.
2. ln 0,25098 = −1,38238.
3. −1,38238/2,2 = −0,628355.
4. `e^(−0,628355) = 0,53347`.
5. 255·0,53347 = 136,035. Yuvarla: 136.

Kod: `LUT[64]=136`, `cv2.LUT=136`. Karanlık değer 64, 136'ya çıkar: gama orta tonları açar.

#### Adım 3: Gauss'un bir pikseli

*k*₁ = (0,0545; 0,2442; 0,4026; 0,2442; 0,0545), toplam 1. 5×5 yamanın her satırı aynı: (10, 50, 90, 200, 220). Merkez pikseli hesapla.

1. **Yatay geçiş, merkez satır.** Dört basamaklı katsayılarla: 0,0545·10 = 0,545; 0,2442·50 = 12,210; 0,4026·90 = 36,234; 0,2442·200 = 48,840; 0,0545·220 = 11,990. Tam katsayılarla kod: 0,5449; 12,2101; 36,2358; 48,8403; 11,9875. Toplam 109,8185.
2. **Dikey geçiş.** Her satır aynı olduğu için yatay geçişin sonucu her satırda 109,8185'tir. Dikey geçiş bu beş eşit sayıyı *k*₁ ile ağırlıklandırır: `Σ_i k_(1,i)·109,8185 = 109,8185·1`. Değişmez.
3. **8 bite çevir.** 109,8185 → 110. Kod: `uint8: 110`, `float32: 109.818535`.

#### Adım 4: eşik ve doygun toplama

- Eşik: 110 > 127 değil → 0. Sınır: `[126, 127, 128]` → `[0, 0, 255]`; 127 eşiği geçmez.
- 250 + 10: NumPy 260 − 256 = 4; OpenCV min(260, 255) = 255.
- 10 − 20: NumPy −10 + 256 = 246; OpenCV max(−10, 0) = 0.

#### Adım 5: medyan ve p95

On ölçüm (ms): 4,1; 4,0; 4,3; 4,2; 9,8; 4,1; 4,0; 4,4; 4,2; 4,1.

1. Sırala: 4,0; 4,0; 4,1; 4,1; 4,1; 4,2; 4,2; 4,3; 4,4; 9,8.
2. Ortalama: toplam 47,2, 47,2/10 = 4,72.
3. Medyan: *n* = 10 çift; 5. ve 6. elemanların ortalaması (4,1 + 4,2)/2 = 4,15.
4. p95: *h* = (10 − 1)·0,95 = 8,55. *x*₍₈₎ = 4,4, *x*₍₉₎ = 9,8 (0 tabanlı). 4,4 + 0,55·(9,8 − 4,4) = 4,4 + 2,97 = 7,37.

Kod: ortalama `4.720`, medyan `4.150`, p95 `7.370`; `np.percentile` aynı.

#### Adım 6: bütçe ve tampon

- Bütçe 1000/25 = 40 ms. Ön işlemeye 8 ms kalır (Bölüm 8). NumPy hattı 1080p'de 142,83 ms. *t* ∝ *N* ile 640×360'ta tahmin 142,83·0,1111 = 15,87 ms: yine 8 ms'ye sığmaz. OpenCV hattı 1080p'de sığar.
- Tampon *B* = 4, *P* = 60, *T* = 40: gecikme [4·60 − 40, 4·60) = [200, 240) ms. Benzetim 200-220 ms.

### Kod: dört sürüm ve doğrulama

Dosya: `asama-4/kod/0008_verimli_opencv.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0008_verimli_opencv.py`. Yaklaşık 45 saniye; en uzun kısım Python döngüsü ve tekrarlı ölçümlerdir. Tohum sabit (`default_rng(0)`); süreler dışındaki bütün sayılar her çalıştırmada aynıdır. Ortam: Python 3.12.10, NumPy 2.5.5, OpenCV contrib 5.1.0, Windows 11, AMD Ryzen 7 9700X (8 çekirdek, 16 mantıksal), OpenCL aygıtı RTX 5070 Ti. Girdi: `asama-4/veri/opencv/vtest.avi` ve `baboon.jpg`; dosya yoksa kod indirme adresini yazar.

**Ölçüm koşulu.** Her süre `olc()` ile alınır: önce `isinma` kez boşa çağrı, sonra `tekrar` kez `perf_counter_ns` ile ölçüm (çoğunda 5 ısınma ve 30-100 tekrar; en az 20 tekrar: Python döngüsü, GIL deneyi ve küçük çözünürlükte NumPy; bunlarda 1-2 ısınma). Raporlanan değer medyan ve p95'tir. Ölçüm sırasında makinede başka işler çalışıyordu: Windows işlemci yükü çalıştırmadan sonra %100 okundu, GPU başka süreçlerle paylaşılıyordu. Medyanlar sürümler arası sıralamayı güvenilir verir; p95 değerleri bu yükü yansıtır. Sayılar bu makineye ve bu yüke özgüdür.

**Yardımcı fonksiyonlar.**

- `olc(f, isinma, tekrar)`: ısınma, sonra tekrarlı ölçüm; ms dizisi döndürür. `ozet(t)`: medyan ve p95 (`np.percentile`, doğrusal ara değerleme; Bölüm 10).
- `gama_lut()`: Bölüm 4'ün formülüyle 256 girişli `uint8` tablo. `np.rint` yuvarlar, `np.clip` aralıkta tutar.
- `K1`, `K2`: `getGaussianKernel(5, 1.0)` ve dış çarpımı (SZ (3.20)).
- `yansit101(i, n)`: `BORDER_REFLECT_101` indis kuralı: −1 → 1, *n* → *n* − 2.
- `hat_dongu`: iki iç içe döngüyle gama, dört iç içe döngüyle 5×5 Gauss, sonra eşik. Her piksel için `round(s)` ve `> ESIK`.
- `hat_numpy`: `LUT[gri]` dizinlemesi; `np.pad(..., mode="reflect")` (NumPy'nin "reflect"i kenarı tekrarlamaz: `REFLECT_101` ile aynı); 5 kaydırılmış dilimle yatay, 5 ile dikey geçiş; `np.rint` ve `np.where`.
- `HatOpenCV`: üç tampon kurucuda bir kez ayrılır; her çağrı `dst=` ile aynı belleğe yazar. `hat_opencv_yeni`: aynı çağrılar, `dst` yok.
- `hat_umat`: aynı çağrılar; girdi `UMat` olduğu için çıktılar da `UMat`.
- `benzet(B, P, T, sure, en_yeni)`: Bölüm 11'in ayrık olay benzetimi. `while k*T <= t` döngüsü *t* anına kadar gelen kareleri tampona ekler (doluysa atar). Tampon boşsa zaman sonraki kareye atlar. FIFO'da `pop(0)` en eskiyi, en yeni stratejisinde `tampon[-1]` en yeniyi alır ve tamponu boşaltır.

**Bölümler.**

1. Bellek eşlemesi: 4×6×3 dizide adres formülü, ROI, kopya; üç uyumsuz görünümün çıktı olarak reddi; uyumsuz girdinin kopyalanması; `imread` düzeni ve negatif adım.
2. `dst=`: dönen nesnenin kimliği; yanlış türde dst; yeni dizi ve hazır tampon süreleri; 24,9 MB'ta sayfa hatası maliyeti.
3. Elle örnek: gama, Gauss satırı, eşik sınırı, doygun ve modüler aritmetik, yarımı çifte yuvarlama, 3 kanala skaler toplama, medyan ve p95.
4. Veri türü: Gauss süresi üç türde; `cv2.LUT`'un `float32` reddi; 1080p'de doğrudan üs ile `cv2.LUT` süresi ve en büyük farkı; taşma oranı ve ortalama hatası.
5. Dört sürüm: 96×128 kırpıntıda döngü ölçümü ve 1080p kestirimi; sürümler arası piksel karşılaştırması (eşik: kırpıntıda 0 fark; 1080p Gauss ara çıktısında en çok 1 DN); kare başına ms tablosu; ilk OpenCL çağrısı.
6. İş parçacığı: `bilateralFilter` ile 1-16 iş parçacığı; GIL deneyi (4 Python iş parçacığı, OpenCV ve saf Python).
7. Kare bütçesi: dört çözünürlükte küçültme, NumPy ve OpenCV süresi; 960×540 ROI.
8. T-API aktarımı: yükleme, indirme, aygıtta işlem, boş `finish`; `cv2.cuda` denemesi.
9. Ölçüm: ısınmasız ilk çağrılar; 1000 ölçümde ortalama, medyan, p95, p99 ve medyan güven aralığı; `getTickCount`.
10. `VideoCapture`: özellikler, `BUFFERSIZE`, `read` ve `grab` süresi; tampon benzetimi ve kuramla karşılaştırma.

```
"""Ders 0008 — OpenCV ile verimli uygulama.

Bölümler:
  1. Bellek eşlemesi: HWC, uint8, adım (stride), C-bitişik; görünüm, kopya, ROI
  2. dst= ile çıktı tamponunu yeniden kullanma; bellek ayırma maliyeti
  3. Elle örnek: gama LUT, 5 dokunuşlu Gauss, eşik, doygun toplama
  4. Veri türü: uint8 ve float32; doygun aritmetik ve NumPy taşması
  5. Aynı hat (gama + Gauss + eşik): Python döngüsü, NumPy, OpenCV, UMat; kare başına ms
  6. İş parçacığı: cv2.setNumThreads ölçeklemesi ve GIL'in bırakılması
  7. Kare bütçesi: 25 FPS = 40 ms; çözünürlük düşürme ve ROI
  8. T-API ve cv2.cuda: yükleme/indirme maliyeti, CUDA'sız pip paketi
  9. Ölçüm yöntemi: ısınma, tekrar, medyan, p95
 10. VideoCapture: dosyadan kare okuma ve tampon gecikmesi benzetimi
Bu derste kamera karesi yerine OpenCV örnek videosu (vtest.avi) kullanılır.
Süreler bu makineye özgüdür; başka işler aynı anda çalışırken alınmış olabilir.
Yalnız CPU hesap; UMat bölümü OpenCL aygıtını kullanır (bu makinede GPU sürücüsü).
"""
import math
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "opencv"
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=4, suppress=True)

GAMA = 2.2                                 # SZ (3.7): g = f^(1/gamma)
KSIZE, SIGMA = 5, 1.0                      # Gauss çekirdeği
ESIK = 127                                 # cv2: dst = 255 eğer src > 127
VARSAYILAN_IP = cv2.getNumThreads()        # başlangıçtaki iş parçacığı sayısı


def baslik(s):
    print(f"\n=== {s} ===")


# ---------------------------------------------------------------- ölçüm aracı
def olc(f, isinma=5, tekrar=30):
    """f()'yi isinma kez boşa çalıştır, sonra tekrar kez ölç. ms cinsinden dizi döner."""
    for _ in range(isinma):
        f()
    t = np.empty(tekrar)
    for i in range(tekrar):
        t0 = time.perf_counter_ns()
        f()
        t[i] = (time.perf_counter_ns() - t0) / 1e6
    return t


def ozet(t):
    """Medyan ve p95 (np.percentile, doğrusal ara değerleme)."""
    return float(np.median(t)), float(np.percentile(t, 95))


# ---------------------------------------------------------------- hattın parçaları
def gama_lut(gama=GAMA):
    """256 girişli tablo: LUT[v] = round(255 * (v/255)^(1/gama))."""
    v = np.arange(256, dtype=np.float64) / 255.0
    return np.clip(np.rint(255.0 * v ** (1.0 / gama)), 0, 255).astype(np.uint8)


LUT = gama_lut()
K1 = cv2.getGaussianKernel(KSIZE, SIGMA).ravel()       # 5 dokunuş, toplamı 1
K2 = np.outer(K1, K1)                                  # SZ (3.20): K = v h^T


def yansit101(i, n):
    """BORDER_REFLECT_101: -1 -> 1, -2 -> 2, n -> n-2, n+1 -> n-3."""
    if i < 0:
        return -i
    if i >= n:
        return 2 * n - 2 - i
    return i


def hat_dongu(gri):
    """Piksel döngüsü: her piksel için gama, 5x5 Gauss, eşik. Yalnız küçük kırpıntıda."""
    h, w = gri.shape
    gam = np.empty((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            gam[y, x] = LUT[gri[y, x]]
    out = np.empty((h, w), np.uint8)
    r = KSIZE // 2
    for y in range(h):
        for x in range(w):
            s = 0.0
            for dy in range(-r, r + 1):
                yy = yansit101(y + dy, h)
                for dx in range(-r, r + 1):
                    s += K2[dy + r, dx + r] * gam[yy, yansit101(x + dx, w)]
            g = int(round(s))
            out[y, x] = 255 if g > ESIK else 0
    return out


def hat_numpy(gri):
    """Vektörleştirilmiş: LUT dizinleme, ayrılabilir Gauss (iki 1B geçiş), karşılaştırma."""
    gam = LUT[gri]                                       # dizinleme = tablo okuma
    p = np.pad(gam, KSIZE // 2, mode="reflect").astype(np.float32)   # reflect = REFLECT_101
    h, w = gri.shape
    yatay = np.zeros((h + KSIZE - 1, w), np.float32)
    for j in range(KSIZE):                               # 5 kaydırılmış dilim
        yatay += K1[j] * p[:, j:j + w]
    dikey = np.zeros((h, w), np.float32)
    for i in range(KSIZE):
        dikey += K1[i] * yatay[i:i + h, :]
    g = np.rint(dikey)
    return np.where(g > ESIK, 255, 0).astype(np.uint8)


def hat_numpy_ara(gri):
    """hat_numpy'nin eşikten önceki Gauss çıktısı (uint8), karşılaştırma için."""
    gam = LUT[gri]
    p = np.pad(gam, KSIZE // 2, mode="reflect").astype(np.float32)
    h, w = gri.shape
    yatay = np.zeros((h + KSIZE - 1, w), np.float32)
    for j in range(KSIZE):
        yatay += K1[j] * p[:, j:j + w]
    dikey = np.zeros((h, w), np.float32)
    for i in range(KSIZE):
        dikey += K1[i] * yatay[i:i + h, :]
    return np.clip(np.rint(dikey), 0, 255).astype(np.uint8)


class HatOpenCV:
    """OpenCV sürümü; ara ve çıktı tamponları bir kez ayrılır, her karede dst= ile yeniden kullanılır."""

    def __init__(self, shape):
        self.gam = np.empty(shape, np.uint8)
        self.bul = np.empty(shape, np.uint8)
        self.out = np.empty(shape, np.uint8)

    def __call__(self, gri):
        cv2.LUT(gri, LUT, dst=self.gam)
        cv2.GaussianBlur(self.gam, (KSIZE, KSIZE), SIGMA, dst=self.bul)
        cv2.threshold(self.bul, ESIK, 255, cv2.THRESH_BINARY, dst=self.out)
        return self.out


def hat_opencv_yeni(gri):
    """Aynı OpenCV hattı, ama her çağrıda yeni çıktı dizisi ayrılır."""
    gam = cv2.LUT(gri, LUT)
    bul = cv2.GaussianBlur(gam, (KSIZE, KSIZE), SIGMA)
    return cv2.threshold(bul, ESIK, 255, cv2.THRESH_BINARY)[1]


def hat_umat(u):
    """T-API: girdi UMat ise her çağrı OpenCL çekirdeğiyle çalışabilir; çıktı UMat."""
    gam = cv2.LUT(u, LUT)
    bul = cv2.GaussianBlur(gam, (KSIZE, KSIZE), SIGMA)
    return cv2.threshold(bul, ESIK, 255, cv2.THRESH_BINARY)[1]


# ---------------------------------------------------------------- veri
def video_yolu():
    yol = VERI / "vtest.avi"
    if not yol.exists():
        print("vtest.avi yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi")
        raise SystemExit(1)
    return yol


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, OpenCV {cv2.__version__}")
    print(f"CPU mantıksal çekirdek: {os.cpu_count()}, cv2.getNumThreads(): {VARSAYILAN_IP}")

    # ============================================================ 1
    baslik("1. Bellek eşlemesi: HWC, adım, görünüm ve kopya")
    img = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)   # 4 satır, 6 sütun, 3 kanal
    print("img shape", img.shape, "dtype", img.dtype, "strides", img.strides,
          "C-bitişik", img.flags["C_CONTIGUOUS"])
    y, x, c = 2, 3, 1
    adres = y * img.strides[0] + x * img.strides[1] + c * img.strides[2]
    print(f"(y={y}, x={x}, c={c}) bayt konumu = {y}*18 + {x}*3 + {c}*1 = {adres};"
          f" düz dizide değer {img.ravel()[adres]}, img[y,x,c] = {img[y, x, c]}")
    roi = img[1:3, 2:5]
    kayma = roi.__array_interface__["data"][0] - img.__array_interface__["data"][0]
    print("roi = img[1:3, 2:5]: shape", roi.shape, "strides", roi.strides,
          "C-bitişik", roi.flags["C_CONTIGUOUS"], "ortak bellek", np.shares_memory(roi, img),
          "başlangıç kayması", kayma, "bayt")
    kop = img[1:3, 2:5].copy()
    print("roi.copy(): strides", kop.strides, "C-bitişik", kop.flags["C_CONTIGUOUS"],
          "ortak bellek", np.shares_memory(kop, img))
    cv2.rectangle(roi, (0, 0), (2, 1), (255, 255, 255), -1)        # ROI'ye yerinde çizim
    print("ROI'ye cv2.rectangle sonrası img[1,2] =", img[1, 2], "(asıl dizi değişti)")
    for ad, dizi in [("img[..., 0] (tek kanal)", img[..., 0]), ("img[:, ::2] (sütun atlama)", img[:, ::2]),
                     ("img.transpose(1,0,2)", img.transpose(1, 0, 2))]:
        try:
            cv2.rectangle(dizi, (0, 0), (1, 1), 0, -1)
            print(f"  çıktı olarak {ad}: kabul edildi")
        except cv2.error as e:
            satir = [s for s in str(e).splitlines() if "Layout" in s][0].strip(" >-")
            print(f"  çıktı olarak {ad}: HATA -> {satir}; strides {dizi.strides}")
    girdi = img[:, ::2]
    sonuc = cv2.GaussianBlur(girdi, (3, 3), 1.0)
    print("girdi olarak img[:, ::2] (strides", girdi.strides, "): kabul edildi, OpenCV önce kopyalar;"
          " sonuç strides", sonuc.strides)
    bgr = cv2.imread(str(VERI / "baboon.jpg"))
    print("cv2.imread baboon.jpg: shape", bgr.shape, "dtype", bgr.dtype, "strides", bgr.strides,
          "-> HWC, BGR sırası")
    rgb_gorunum = bgr[..., ::-1]
    print("bgr[..., ::-1] strides", rgb_gorunum.strides, "C-bitişik", rgb_gorunum.flags["C_CONTIGUOUS"],
          "; np.ascontiguousarray sonrası", np.ascontiguousarray(rgb_gorunum).strides)

    # ============================================================ veri: video karesi
    cap = cv2.VideoCapture(str(video_yolu()))
    ok, kare = cap.read()
    cap.release()
    gri_vga = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)                         # 576x768
    gri = cv2.resize(gri_vga, (1920, 1080), interpolation=cv2.INTER_LINEAR)  # 1080p sahte IP kamera
    print(f"\nvtest.avi ilk kare {kare.shape} -> gri 1080p {gri.shape}, {gri.nbytes / 1e6:.3f} MB;"
          f" BGR 1080p {1920 * 1080 * 3 / 1e6:.3f} MB")

    # ============================================================ 2
    baslik("2. dst= ile çıktı tamponunu yeniden kullanma")
    out = np.empty_like(gri)
    r = cv2.GaussianBlur(gri, (5, 5), 1.0, dst=out)
    print("doğru tür ve boyutta dst: dönen nesne dst ile aynı mı?", r is out)
    yanlis = np.empty((1080, 1920), np.float32)
    r2 = cv2.GaussianBlur(gri, (5, 5), 1.0, dst=yanlis)
    print("float32 dst verildi: dönen nesne aynı mı?", r2 is yanlis, "dönen dtype", r2.dtype,
          "-> OpenCV sessizce yeni dizi ayırdı")
    a = gri
    b = gri[::-1].copy()
    tampon = np.empty_like(a)
    for ad, f in [("cv2.add(a, b)            yeni dizi", lambda: cv2.add(a, b)),
                  ("cv2.add(a, b, dst=tampon) yeniden", lambda: cv2.add(a, b, dst=tampon)),
                  ("np.empty(1080x1920) + ilk yazma", lambda: np.empty((1080, 1920), np.uint8).fill(0)),
                  ("tampon.fill(0) (sayfalar hazır)", lambda: tampon.fill(0))]:
        m, p = ozet(olc(f, isinma=10, tekrar=200))
        print(f"  {ad:38s} medyan {m:.4f} ms  p95 {p:.4f} ms")
    buyuk = 1920 * 1080 * 3 * 4                                      # float32 BGR 1080p, 24.9 MB
    m1, p1 = ozet(olc(lambda: np.empty(buyuk, np.uint8).fill(0), isinma=3, tekrar=30))
    tb = np.empty(buyuk, np.uint8)
    m2, p2 = ozet(olc(lambda: tb.fill(0), isinma=3, tekrar=30))
    print(f"  24.9 MB: yeni ayır + yaz medyan {m1:.3f} ms, hazır tampona yaz medyan {m2:.3f} ms,"
          f" oran {m1 / m2:.2f}")

    # ============================================================ 3
    baslik("3. Elle örnek")
    v = 64
    ara = v / 255
    print(f"gama: v={v}, v/255={ara:.5f}, ln={math.log(ara):.5f}, /2.2={math.log(ara) / GAMA:.6f},"
          f" exp={math.exp(math.log(ara) / GAMA):.5f}, *255={255 * math.exp(math.log(ara) / GAMA):.3f},"
          f" LUT[64]={LUT[64]}, cv2.LUT={cv2.LUT(np.array([[64]], np.uint8), LUT)[0, 0]}")
    print("LUT[0, 16, 64, 128, 192, 255] =", LUT[[0, 16, 64, 128, 192, 255]])
    print("Gauss çekirdeği k =", K1, "toplam", K1.sum())
    sat = np.array([10, 50, 90, 200, 220], np.float64)
    terim = K1 * sat
    print("satır", sat, "terimler", terim, "toplam", terim.sum())
    yama = np.tile(np.array([10, 50, 90, 200, 220], np.uint8), (5, 1))   # 5x5, satırlar aynı
    print("5x5 yama (her satır aynı) merkez, cv2.GaussianBlur uint8:",
          cv2.GaussianBlur(yama, (5, 5), 1.0)[2, 2],
          " float32:", cv2.GaussianBlur(yama.astype(np.float32), (5, 5), 1.0)[2, 2])
    t = np.array([[126, 127, 128]], np.uint8)
    print("cv2.threshold([126,127,128], 127, 255, BINARY) =", cv2.threshold(t, 127, 255, cv2.THRESH_BINARY)[1])
    print("uint8: 250 + 10 NumPy =", (np.array([250], np.uint8) + np.array([10], np.uint8))[0],
          ", cv2.add =", cv2.add(np.array([[250]], np.uint8), np.array([[10]], np.uint8))[0, 0])
    print("uint8: 10 - 20 NumPy =", (np.array([10], np.uint8) - np.array([20], np.uint8))[0],
          ", cv2.subtract =", cv2.subtract(np.array([[10]], np.uint8), np.array([[20]], np.uint8))[0, 0])
    print("uint8: 100 * 3 NumPy =", (np.array([100], np.uint8) * np.uint8(3))[0],
          ", cv2.multiply =", cv2.multiply(np.array([[100]], np.uint8), np.array([[3]], np.uint8))[0, 0])
    print("cv2.multiply(7, 0.5) yuvarlama:", cv2.multiply(np.array([[7, 5, 3]], np.uint8), 0.5).ravel(),
          "(7*0.5=3.5, 5*0.5=2.5, 3*0.5=1.5)")
    uc = np.full((1, 1, 3), 100, np.uint8)
    print("3 kanal + skaler: cv2.add(uc, 10) =", cv2.add(uc, 10).ravel(),
          " cv2.add(uc, (10,0,0,0)) =", cv2.add(uc, (10, 0, 0, 0)).ravel())
    zaman = np.array([4.1, 4.0, 4.3, 4.2, 9.8, 4.1, 4.0, 4.4, 4.2, 4.1])
    s = np.sort(zaman)
    print("10 ölçüm (ms):", zaman, "sıralı:", s)
    h95 = (len(s) - 1) * 0.95
    print(f"ortalama {zaman.mean():.3f}, medyan {np.median(zaman):.3f}, h=(n-1)*0.95={h95:.2f},"
          f" p95 = s[8] + 0.55*(s[9]-s[8]) = {s[8] + 0.55 * (s[9] - s[8]):.3f},"
          f" np.percentile = {np.percentile(zaman, 95):.3f}")

    # ============================================================ 4
    baslik("4. Veri türü: uint8 ve float32")
    grif = gri.astype(np.float32) / 255.0
    print(f"bellek: uint8 {gri.nbytes / 1e6:.3f} MB, float32 {grif.nbytes / 1e6:.3f} MB, float64"
          f" {gri.nbytes * 8 / 1e6:.3f} MB")
    for ad, src in [("uint8  ", gri), ("float32", grif), ("float64", grif.astype(np.float64))]:
        m, p = ozet(olc(lambda s=src: cv2.GaussianBlur(s, (5, 5), 1.0), isinma=10, tekrar=100))
        print(f"  GaussianBlur 5x5 {ad}: medyan {m:.3f} ms, p95 {p:.3f} ms")
    try:
        cv2.LUT(grif, LUT)
    except cv2.error as e:
        print("cv2.LUT(float32 girdi) HATA:", str(e).splitlines()[0][-90:])
    us = lambda: np.clip(np.rint(255.0 * (gri / 255.0) ** (1.0 / GAMA)), 0, 255).astype(np.uint8)
    m_us, p_us = ozet(olc(us, isinma=3, tekrar=30))
    m_lut, p_lut = ozet(olc(lambda: cv2.LUT(gri, LUT), isinma=10, tekrar=100))
    print(f"gama 1080p: doğrudan üs (np.rint(255*(g/255)**(1/2.2))) medyan {m_us:.2f} ms (p95 {p_us:.2f}),"
          f" cv2.LUT medyan {m_lut:.3f} ms (p95 {p_lut:.3f}), oran {m_us / m_lut:.0f},"
          f" en büyük fark {int(np.max(np.abs(us().astype(int) - cv2.LUT(gri, LUT).astype(int))))} DN")
    x8 = gri.astype(np.int32)
    toplam_np = (gri + gri[::-1])                           # uint8, mod 256
    toplam_cv = cv2.add(gri, gri[::-1].copy())              # doygun
    gercek = np.clip(x8 + x8[::-1], 0, 255)
    print(f"1080p kare + ters kare: NumPy yanlış piksel oranı {np.mean(toplam_np != gercek):.4f},"
          f" cv2.add yanlış piksel {int(np.sum(toplam_cv != gercek))}")
    ortalama_np = ((gri + gri[::-1]) // 2)
    ortalama_dogru = ((x8 + x8[::-1]) // 2).astype(np.uint8)
    print(f"(a+b)//2 uint8: en büyük hata {int(np.max(np.abs(ortalama_np.astype(int) - ortalama_dogru)))} DN;"
          f" cv2.addWeighted(a,0.5,b,0.5,0) en büyük hata"
          f" {np.max(np.abs(cv2.addWeighted(gri, 0.5, gri[::-1].copy(), 0.5, 0).astype(int) - (x8 + x8[::-1]) / 2)):.1f} DN")

    # ============================================================ 5
    baslik("5. Aynı hat: Python döngüsü, NumPy, OpenCV, UMat")
    kirp = np.ascontiguousarray(gri[500:596, 900:1028])       # 96x128
    t_d = olc(lambda: hat_dongu(kirp), isinma=1, tekrar=20)
    m_d = float(np.median(t_d))
    piksel_basi = m_d / kirp.size
    print(f"Python döngüsü {kirp.shape} kırpıntı: medyan {m_d:.1f} ms ({piksel_basi * 1e3:.2f} µs/piksel);"
          f" 1080p kestirimi {piksel_basi * gri.size / 1000:.1f} s/kare")
    ref_cv = HatOpenCV(kirp.shape)(kirp).copy()
    d_out = hat_dongu(kirp)
    n_out = hat_numpy(kirp)
    print("kırpıntıda eşik çıktısı farklı piksel: döngü-OpenCV", int(np.sum(d_out != ref_cv)),
          ", NumPy-OpenCV", int(np.sum(n_out != ref_cv)), ", döngü-NumPy", int(np.sum(d_out != n_out)))
    bul_np = hat_numpy_ara(gri)
    bul_cv = cv2.GaussianBlur(cv2.LUT(gri, LUT), (5, 5), 1.0)
    fark = np.abs(bul_np.astype(int) - bul_cv.astype(int))
    print(f"1080p Gauss ara çıktı NumPy(float32) - OpenCV(uint8 sabit nokta): en büyük {fark.max()} DN,"
          f" farklı piksel oranı {np.mean(fark > 0):.4f}")
    n_full = hat_numpy(gri)
    hcv = HatOpenCV(gri.shape)
    c_full = hcv(gri).copy()
    print(f"1080p eşik çıktısı NumPy-OpenCV farklı piksel {int(np.sum(n_full != c_full))}"
          f" / {gri.size} (yalnız Gauss değeri 127/128 sınırında)")

    sonuclar = {}
    sonuclar["Python döngüsü (kestirim)"] = (piksel_basi * gri.size, float(np.percentile(t_d, 95)) / kirp.size * gri.size)
    sonuclar["NumPy"] = ozet(olc(lambda: hat_numpy(gri), isinma=3, tekrar=30))
    sonuclar["OpenCV (yeni dizi)"] = ozet(olc(lambda: hat_opencv_yeni(gri), isinma=5, tekrar=100))
    sonuclar["OpenCV (dst=)"] = ozet(olc(lambda: hcv(gri), isinma=5, tekrar=100))

    print("OpenCL var mı:", cv2.ocl.haveOpenCL(), "kullanılıyor mu:", cv2.ocl.useOpenCL())
    aygit = cv2.ocl.Device.getDefault()
    print("OpenCL aygıtı:", aygit.name(), "| tür", "GPU" if aygit.type() == 4 else aygit.type(),
          "| hesap birimi", aygit.maxComputeUnits())
    u_gri = cv2.UMat(gri)
    t0 = time.perf_counter_ns()
    ilk = hat_umat(u_gri).get()
    print(f"UMat ilk çağrı (OpenCL çekirdek derleme/önbellek dahil): {(time.perf_counter_ns() - t0) / 1e6:.1f} ms")
    print("UMat sonucu OpenCV ile farklı piksel:", int(np.sum(ilk != c_full)))

    def umat_tam():                                         # yükle + hesapla + indir
        return hat_umat(cv2.UMat(gri)).get()

    def umat_yerinde():                                     # veri aygıtta; yalnız hesap
        r = hat_umat(u_gri)
        cv2.ocl.finish()                                    # OpenCL eşzamansız: bitmesini bekle
        return r

    sonuclar["UMat (yükle+hesapla+indir)"] = ozet(olc(umat_tam, isinma=10, tekrar=100))
    sonuclar["UMat (veri aygıtta)"] = ozet(olc(umat_yerinde, isinma=10, tekrar=100))
    cv2.ocl.setUseOpenCL(False)
    sonuclar["UMat (OpenCL kapalı)"] = ozet(olc(umat_tam, isinma=5, tekrar=100))
    cv2.ocl.setUseOpenCL(True)

    print(f"\nKare başına süre, 1080p gri ({gri.shape[1]}x{gri.shape[0]}), cv2 iş parçacığı {cv2.getNumThreads()}:")
    ref = sonuclar["OpenCV (dst=)"][0]
    print(f"  {'sürüm':30s} {'medyan ms':>12s} {'p95 ms':>12s} {'OpenCV(dst=)ye oran':>20s}")
    for ad, (m, p) in sonuclar.items():
        print(f"  {ad:30s} {m:12.3f} {p:12.3f} {m / ref:20.1f}")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    adlar = list(sonuclar)
    med = [sonuclar[k][0] for k in adlar]
    ax.barh(adlar[::-1], med[::-1], color="#3b6ea8")
    ax.set_xscale("log")
    ax.axvline(40, color="#c0392b", ls="--", lw=1)
    ax.text(40 * 1.1, 0.0, "40 ms (25 FPS)", color="#c0392b", va="bottom", fontsize=8)
    for i, m in enumerate(med[::-1]):
        x_et = 40 * 1.1 if 40 / 4 < m < 40 else m * 1.15          # etiket kesikli çizgiye binmesin
        ax.text(x_et, i, f"{m:.3g} ms", va="center", fontsize=8)
    ax.set_xlabel("kare başına medyan süre (ms, log)")
    ax.set_title("Gama + Gauss 5x5 + eşik, 1080p gri kare")
    ax.set_xlim(0.05, max(med) * 20)
    fig.tight_layout()
    fig.savefig(CIKTI / "0008_sure_tablosu.png", dpi=120)
    plt.close(fig)

    fig, axs = plt.subplots(1, 4, figsize=(12, 2.6))
    for a_, (ad, im) in zip(axs, [("girdi (gri)", gri), ("gama LUT", cv2.LUT(gri, LUT)),
                                  ("Gauss 5x5", bul_cv), ("eşik > 127", c_full)]):
        a_.imshow(im[300:780, 700:1340], cmap="gray", vmin=0, vmax=255)
        a_.set_title(ad, fontsize=9)
        a_.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0008_hat_adimlari.png", dpi=110)
    plt.close(fig)

    # ============================================================ 6
    baslik("6. İş parçacığı: setNumThreads ve GIL")
    agir = lambda: cv2.bilateralFilter(gri, 9, 50, 5)       # piksel başına ~80 komşu, paralel döngü
    ip_listesi = [1, 2, 4, 8, 16]
    ip_sure = []
    for n in ip_listesi:
        cv2.setNumThreads(n)
        m, p = ozet(olc(agir, isinma=5, tekrar=40))
        ip_sure.append(m)
        print(f"  setNumThreads({n:2d}): bilateralFilter d=9 1080p medyan {m:.3f} ms, p95 {p:.3f} ms,"
              f" hızlanma {ip_sure[0] / m:.2f}")
    cv2.setNumThreads(1)                                     # GIL deneyi: OpenCV'nin kendi paraleli kapalı
    kareler = [gri.copy() for _ in range(16)]
    is_cv = lambda k: cv2.GaussianBlur(k, (0, 0), 3.0)

    def is_py(_):
        s = 0
        for i in range(300_000):
            s += i * i
        return s

    gil = {}
    for ad, f in [("OpenCV GaussianBlur", is_cv), ("saf Python döngüsü", is_py)]:
        t_sira = np.median(olc(lambda: [f(k) for k in kareler], isinma=1, tekrar=20))
        with ThreadPoolExecutor(max_workers=4) as hav:
            t_paralel = np.median(olc(lambda: list(hav.map(f, kareler)), isinma=1, tekrar=20))
        gil[ad] = (t_sira, t_paralel)
        print(f"  16 iş, {ad:20s}: sıralı {t_sira:8.1f} ms, 4 Python iş parçacığı {t_paralel:8.1f} ms,"
              f" hızlanma {t_sira / t_paralel:.2f}")
    cv2.setNumThreads(-1)
    print("setNumThreads(-1) sonrası getNumThreads():", cv2.getNumThreads())

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    axs[0].plot(ip_listesi, [ip_sure[0] / s for s in ip_sure], "o-", label="ölçülen")
    axs[0].plot(ip_listesi, ip_listesi, "--", color="gray", label="doğrusal (ideal)")
    axs[0].set_xscale("log", base=2)
    axs[0].set_xlabel("cv2.setNumThreads(n)")
    axs[0].set_ylabel("hızlanma")
    axs[0].set_title("bilateralFilter d=9, 1080p")
    axs[0].legend(fontsize=8)
    ad2 = list(gil)
    xs = np.arange(len(ad2))
    axs[1].bar(xs - 0.18, [gil[k][0] for k in ad2], 0.36, label="sıralı")
    axs[1].bar(xs + 0.18, [gil[k][1] for k in ad2], 0.36, label="4 iş parçacığı")
    axs[1].set_xticks(xs, ad2)
    axs[1].set_ylabel("16 iş, toplam ms")
    axs[1].set_title("GIL: OpenCV bırakır, saf Python bırakmaz")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0008_is_parcacigi.png", dpi=110)
    plt.close(fig)

    # ============================================================ 7
    baslik("7. Kare bütçesi: 25 FPS = 40 ms")
    print("bütçe = 1000 / 25 =", 1000 / 25, "ms")
    hcv_cache = {}
    for (w, h) in [(1920, 1080), (1280, 720), (960, 540), (640, 360)]:
        kucuk = cv2.resize(gri, (w, h), interpolation=cv2.INTER_AREA)
        m_r, _ = ozet(olc(lambda: cv2.resize(gri, (w, h), interpolation=cv2.INTER_AREA), tekrar=40)) if w != 1920 else (0.0, 0.0)
        hcv_cache[w] = HatOpenCV(kucuk.shape)
        m_np, p_np = ozet(olc(lambda: hat_numpy(kucuk), isinma=2, tekrar=20))
        m_cv, p_cv = ozet(olc(lambda: hcv_cache[w](kucuk), tekrar=60))
        print(f"  {w}x{h}: piksel oranı {w * h / gri.size:.4f}, küçültme {m_r:.3f} ms,"
              f" NumPy {m_np:.2f} ms (p95 {p_np:.2f}), OpenCV {m_cv:.3f} ms (p95 {p_cv:.3f})")
    roi_v = gri[540:1080, 480:1440]                          # alt orta yarı: 960x540 görünüm
    print("ROI görünüm C-bitişik:", roi_v.flags["C_CONTIGUOUS"], "ortak bellek:", np.shares_memory(roi_v, gri))
    h_roi = HatOpenCV(roi_v.shape)
    m_roi, p_roi = ozet(olc(lambda: h_roi(roi_v), tekrar=60))
    m_roin, _ = ozet(olc(lambda: hat_numpy(roi_v), isinma=2, tekrar=20))
    print(f"  ROI 960x540 (kopyasız): OpenCV {m_roi:.3f} ms (p95 {p_roi:.3f}), NumPy {m_roin:.2f} ms")
    s_ = 0.5
    print(f"  ölçek s={s_}: O(N) işlem s^2={s_ ** 2}; sabit fiziksel bulanıklıkta ayrılmaz çekirdek s^4={s_ ** 4},"
          f" ayrılabilir s^3={s_ ** 3}")

    # ============================================================ 8
    baslik("8. T-API aktarımı ve cv2.cuda")
    bgr1080 = cv2.resize(kare, (1920, 1080))
    for ad, dizi in [("gri 1080p", gri), ("BGR 1080p", bgr1080)]:
        def yukle_indir(d=dizi):
            u = cv2.UMat(d)
            u2 = cv2.add(u, 0)                               # aygıtta en ucuz işlem: aktarımı zorlar
            return u2.get()
        m, p = ozet(olc(yukle_indir, isinma=10, tekrar=100))
        print(f"  UMat yükle + add(0) + indir, {ad} ({dizi.nbytes / 1e6:.2f} MB):"
              f" medyan {m:.3f} ms, p95 {p:.3f} ms, ~{2 * dizi.nbytes / 1e6 / m:.2f} GB/s (iki yön)")
    u_res = cv2.UMat(gri)
    cv2.add(u_res, 0)
    cv2.ocl.finish()
    for ad, f in [("yalnız yükleme cv2.UMat(gri) + finish", lambda: (cv2.UMat(gri), cv2.ocl.finish())),
                  ("yalnız indirme u.get()", lambda: u_res.get()),
                  ("aygıtta add(0) + finish", lambda: (cv2.add(u_res, 0), cv2.ocl.finish())),
                  ("boş finish (kuyruk boş)", lambda: cv2.ocl.finish())]:
        m, p = ozet(olc(f, isinma=10, tekrar=100))
        print(f"  {ad:40s} medyan {m:.4f} ms, p95 {p:.4f} ms")
    print("cv2.cuda modülü var mı:", hasattr(cv2, "cuda"),
          "| getCudaEnabledDeviceCount():", cv2.cuda.getCudaEnabledDeviceCount())
    try:
        g = cv2.cuda.GpuMat()
        g.upload(gri)
    except cv2.error as e:
        print("GpuMat.upload HATA:", [s for s in str(e).splitlines() if "CUDA" in s][0].split("error: ")[-1])

    # ============================================================ 9
    baslik("9. Ölçüm yöntemi: ısınma, tekrar, medyan, p95")
    cv2.setNumThreads(-1)
    soguk = cv2.UMat(gri_vga[::-1].copy())
    t0 = time.perf_counter_ns()
    cv2.GaussianBlur(soguk, (7, 7), 2.0).get()               # bu çekirdek boyu ilk kez: derleme
    print(f"ilk UMat GaussianBlur 7x7 (yeni çekirdek): {(time.perf_counter_ns() - t0) / 1e6:.2f} ms")
    t = olc(lambda: cv2.GaussianBlur(soguk, (7, 7), 2.0).get(), isinma=0, tekrar=50)
    print("ısınmasız 50 ölçüm: ilk 3", np.round(t[:3], 3), f"| ortalama {t.mean():.3f}, medyan {np.median(t):.3f},"
          f" p95 {np.percentile(t, 95):.3f}, en büyük {t.max():.3f} ms")
    uzun = olc(lambda: hcv(gri), isinma=20, tekrar=1000)
    srt = np.sort(uzun)
    n = len(srt)
    # medyan için ~%95 güven aralığı: binom(n, 1/2) ile sıra istatistikleri
    j = int(np.floor(n / 2 - 1.96 * math.sqrt(n) / 2))
    k = int(np.ceil(n / 2 + 1.96 * math.sqrt(n) / 2))
    print(f"OpenCV hattı 1000 ölçüm: ortalama {uzun.mean():.4f}, medyan {np.median(uzun):.4f},"
          f" p95 {np.percentile(uzun, 95):.4f}, p99 {np.percentile(uzun, 99):.4f}, en büyük {uzun.max():.4f} ms")
    print(f"medyan %95 güven aralığı: sıra {j}..{k} (1 tabanlı) -> [{srt[j - 1]:.4f}, {srt[k - 1]:.4f}] ms")
    tick = cv2.getTickCount()
    hcv(gri)
    print(f"cv2.getTickCount ile tek ölçüm: {(cv2.getTickCount() - tick) / cv2.getTickFrequency() * 1e3:.4f} ms,"
          f" getTickFrequency = {cv2.getTickFrequency():.0f} Hz")

    # ============================================================ 10
    baslik("10. VideoCapture ve tampon gecikmesi")
    cap = cv2.VideoCapture(str(video_yolu()))
    print("arka uç:", cap.getBackendName(), "| FPS:", cap.get(cv2.CAP_PROP_FPS),
          "| kare sayısı:", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
          "| boy:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    print("CAP_PROP_BUFFERSIZE=1 kabul edildi mi (dosya arka ucu):", cap.set(cv2.CAP_PROP_BUFFERSIZE, 1))
    okuma = []
    kare_tampon = None
    for _ in range(200):
        t0 = time.perf_counter_ns()
        ok, kare_tampon = cap.read(kare_tampon)              # var olan diziye çöz (dst= gibi)
        okuma.append((time.perf_counter_ns() - t0) / 1e6)
    okuma = np.array(okuma)
    print(f"200 kare read(): medyan {np.median(okuma):.3f} ms, p95 {np.percentile(okuma, 95):.3f} ms;"
          f" kare {kare_tampon.shape}")
    grab = olc(cap.grab, isinma=0, tekrar=100)
    print(f"grab() (çöz, BGR'ye çevirme yok) medyan {np.median(grab):.3f} ms")
    cap.release()

    def benzet(B, P, T=40.0, sure=20_000.0, en_yeni=False):
        """Ayrık olay benzetimi. Kamera her T ms'de kare üretir; sürücü tamponu B kare tutar,
        doluyken yeni kare atılır. Tüketici tampondan en eskiyi (ya da en yeniyi) alır, P ms işler.
        Döner: alınan karelerin gecikmesi (işleme başlangıcı - çekim anı)."""
        tampon, gec, t, sonraki = [], [], 0.0, 0.0
        k = 0
        while t < sure:
            while k * T <= t:                              # t anına kadar gelen kareler
                if len(tampon) < B:
                    tampon.append(k * T)
                k += 1
            if not tampon:                                  # boşsa bir sonraki kareyi bekle
                t = k * T
                continue
            if en_yeni:
                cekim = tampon[-1]
                tampon.clear()
            else:
                cekim = tampon.pop(0)
            gec.append(t - cekim)
            t += P
        return np.array(gec)

    print("Benzetim: T=40 ms (25 FPS), işleme P ms, tampon B kare; kararlı durum (son yarı) gecikmesi")
    tablo = []
    for B in [1, 4, 16]:
        for P in [30.0, 60.0]:
            gg = benzet(B, P)
            son = gg[len(gg) // 2:]
            tablo.append((B, P, son))
            kuram = f"kuram [B*P-T, B*P) = [{B * P - 40:.0f}, {B * P:.0f})" if P > 40 else "kuram: P<T, tampon boş, 0"
            print(f"  B={B:2d}, P={P:4.0f}: medyan {np.median(son):7.1f} ms, en küçük {son.min():7.1f},"
                  f" en büyük {son.max():7.1f} ms; {kuram}")
    for P in [60.0]:
        gg = benzet(16, P, en_yeni=True)
        son = gg[len(gg) // 2:]
        print(f"  B=16, P={P:.0f}, en yeni kare alınır (tampon boşaltılır): medyan {np.median(son):.1f} ms,"
              f" en büyük {son.max():.1f} ms")

    fig, ax = plt.subplots(figsize=(8, 3.4))
    for B, P in [(1, 60.0), (4, 60.0), (16, 60.0)]:
        gg = benzet(B, P)
        ax.plot(np.arange(len(gg)) * P / 1000, gg, label=f"FIFO, B={B}, P={P:.0f} ms")
    gg = benzet(16, 60.0, en_yeni=True)
    ax.plot(np.arange(len(gg)) * 60 / 1000, gg, label="en yeni kare, B=16, P=60 ms", ls="--")
    ax.set_xlabel("zaman (s)")
    ax.set_ylabel("kare gecikmesi (ms)")
    ax.set_title("İşleme 40 ms'den yavaşken sürücü tamponu gecikmesi")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0008_tampon_gecikmesi.png", dpi=110)
    plt.close(fig)
    print("\nPNG: 0008_sure_tablosu.png, 0008_hat_adimlari.png, 0008_is_parcacigi.png, 0008_tampon_gecikmesi.png")


if __name__ == "__main__":
    main()
```

Çıktı (son çalıştırma, birebir):

```
Python 3.12.10, NumPy 2.5.5, OpenCV 5.1.0
CPU mantıksal çekirdek: 16, cv2.getNumThreads(): 16

=== 1. Bellek eşlemesi: HWC, adım, görünüm ve kopya ===
img shape (4, 6, 3) dtype uint8 strides (18, 3, 1) C-bitişik True
(y=2, x=3, c=1) bayt konumu = 2*18 + 3*3 + 1*1 = 46; düz dizide değer 46, img[y,x,c] = 46
roi = img[1:3, 2:5]: shape (2, 3, 3) strides (18, 3, 1) C-bitişik False ortak bellek True başlangıç kayması 24 bayt
roi.copy(): strides (9, 3, 1) C-bitişik True ortak bellek False
ROI'ye cv2.rectangle sonrası img[1,2] = [255 255 255] (asıl dizi değişti)
  çıktı olarak img[..., 0] (tek kanal): HATA -> Layout of the output array img is incompatible with cv::Mat; strides (18, 3)
  çıktı olarak img[:, ::2] (sütun atlama): HATA -> Layout of the output array img is incompatible with cv::Mat; strides (18, 6, 1)
  çıktı olarak img.transpose(1,0,2): HATA -> Layout of the output array img is incompatible with cv::Mat; strides (3, 18, 1)
girdi olarak img[:, ::2] (strides (18, 6, 1) ): kabul edildi, OpenCV önce kopyalar; sonuç strides (9, 3, 1)
cv2.imread baboon.jpg: shape (512, 512, 3) dtype uint8 strides (1536, 3, 1) -> HWC, BGR sırası
bgr[..., ::-1] strides (1536, 3, -1) C-bitişik False ; np.ascontiguousarray sonrası (1536, 3, 1)

vtest.avi ilk kare (576, 768, 3) -> gri 1080p (1080, 1920), 2.074 MB; BGR 1080p 6.221 MB

=== 2. dst= ile çıktı tamponunu yeniden kullanma ===
doğru tür ve boyutta dst: dönen nesne dst ile aynı mı? True
float32 dst verildi: dönen nesne aynı mı? False dönen dtype uint8 -> OpenCV sessizce yeni dizi ayırdı
  cv2.add(a, b)            yeni dizi     medyan 0.6209 ms  p95 4.1039 ms
  cv2.add(a, b, dst=tampon) yeniden      medyan 0.0202 ms  p95 0.0269 ms
  np.empty(1080x1920) + ilk yazma        medyan 0.5607 ms  p95 0.9733 ms
  tampon.fill(0) (sayfalar hazır)        medyan 0.0182 ms  p95 0.0511 ms
  24.9 MB: yeni ayır + yaz medyan 5.216 ms, hazır tampona yaz medyan 0.741 ms, oran 7.04

=== 3. Elle örnek ===
gama: v=64, v/255=0.25098, ln=-1.38238, /2.2=-0.628355, exp=0.53347, *255=136.035, LUT[64]=136, cv2.LUT=136
LUT[0, 16, 64, 128, 192, 255] = [  0  72 136 186 224 255]
Gauss çekirdeği k = [0.0545 0.2442 0.4026 0.2442 0.0545] toplam 1.0
satır [ 10.  50.  90. 200. 220.] terimler [ 0.5449 12.2101 36.2358 48.8403 11.9875] toplam 109.8185281677085
5x5 yama (her satır aynı) merkez, cv2.GaussianBlur uint8: 110  float32: 109.818535
cv2.threshold([126,127,128], 127, 255, BINARY) = [[  0   0 255]]
uint8: 250 + 10 NumPy = 4 , cv2.add = 255
uint8: 10 - 20 NumPy = 246 , cv2.subtract = 0
uint8: 100 * 3 NumPy = 44 , cv2.multiply = 255
cv2.multiply(7, 0.5) yuvarlama: [4 2 2] (7*0.5=3.5, 5*0.5=2.5, 3*0.5=1.5)
3 kanal + skaler: cv2.add(uc, 10) = [110 110 110]  cv2.add(uc, (10,0,0,0)) = [110 100 100]
10 ölçüm (ms): [4.1 4.  4.3 4.2 9.8 4.1 4.  4.4 4.2 4.1] sıralı: [4.  4.  4.1 4.1 4.1 4.2 4.2 4.3 4.4 9.8]
ortalama 4.720, medyan 4.150, h=(n-1)*0.95=8.55, p95 = s[8] + 0.55*(s[9]-s[8]) = 7.370, np.percentile = 7.370

=== 4. Veri türü: uint8 ve float32 ===
bellek: uint8 2.074 MB, float32 8.294 MB, float64 16.589 MB
  GaussianBlur 5x5 uint8  : medyan 0.697 ms, p95 3.023 ms
  GaussianBlur 5x5 float32: medyan 2.985 ms, p95 7.158 ms
  GaussianBlur 5x5 float64: medyan 11.277 ms, p95 26.205 ms
cv2.LUT(float32 girdi) HATA: ))) || ((lut_size == 65536) && ((depth == CV_16U)||(depth == CV_16S))) ) in function 'LUT'
gama 1080p: doğrudan üs (np.rint(255*(g/255)**(1/2.2))) medyan 56.99 ms (p95 82.18), cv2.LUT medyan 0.475 ms (p95 1.073), oran 120, en büyük fark 0 DN
1080p kare + ters kare: NumPy yanlış piksel oranı 0.3842, cv2.add yanlış piksel 0
(a+b)//2 uint8: en büyük hata 128 DN; cv2.addWeighted(a,0.5,b,0.5,0) en büyük hata 0.5 DN

=== 5. Aynı hat: Python döngüsü, NumPy, OpenCV, UMat ===
Python döngüsü (96, 128) kırpıntı: medyan 145.4 ms (11.84 µs/piksel); 1080p kestirimi 24.5 s/kare
kırpıntıda eşik çıktısı farklı piksel: döngü-OpenCV 0 , NumPy-OpenCV 0 , döngü-NumPy 0
1080p Gauss ara çıktı NumPy(float32) - OpenCV(uint8 sabit nokta): en büyük 1 DN, farklı piksel oranı 0.0034
1080p eşik çıktısı NumPy-OpenCV farklı piksel 49 / 2073600 (yalnız Gauss değeri 127/128 sınırında)
OpenCL var mı: True kullanılıyor mu: True
OpenCL aygıtı: NVIDIA GeForce RTX 5070 Ti | tür GPU | hesap birimi 70
UMat ilk çağrı (OpenCL çekirdek derleme/önbellek dahil): 114.3 ms
UMat sonucu OpenCV ile farklı piksel: 0

Kare başına süre, 1080p gri (1920x1080), cv2 iş parçacığı 16:
  sürüm                             medyan ms       p95 ms  OpenCV(dst=)ye oran
  Python döngüsü (kestirim)         24542.089    30396.009              89667.8
  NumPy                               111.522      121.967                407.5
  OpenCV (yeni dizi)                    1.216        2.035                  4.4
  OpenCV (dst=)                         0.274        0.377                  1.0
  UMat (yükle+hesapla+indir)            6.075       11.127                 22.2
  UMat (veri aygıtta)                   4.328        7.460                 15.8
  UMat (OpenCL kapalı)                  2.610        4.263                  9.5

=== 6. İş parçacığı: setNumThreads ve GIL ===
  setNumThreads( 1): bilateralFilter d=9 1080p medyan 43.684 ms, p95 50.003 ms, hızlanma 1.00
  setNumThreads( 2): bilateralFilter d=9 1080p medyan 27.690 ms, p95 31.516 ms, hızlanma 1.58
  setNumThreads( 4): bilateralFilter d=9 1080p medyan 17.100 ms, p95 21.297 ms, hızlanma 2.55
  setNumThreads( 8): bilateralFilter d=9 1080p medyan 11.583 ms, p95 17.823 ms, hızlanma 3.77
  setNumThreads(16): bilateralFilter d=9 1080p medyan 9.742 ms, p95 19.376 ms, hızlanma 4.48
  16 iş, OpenCV GaussianBlur : sıralı     64.1 ms, 4 Python iş parçacığı     19.8 ms, hızlanma 3.23
  16 iş, saf Python döngüsü  : sıralı    269.8 ms, 4 Python iş parçacığı    278.7 ms, hızlanma 0.97
setNumThreads(-1) sonrası getNumThreads(): 16

=== 7. Kare bütçesi: 25 FPS = 40 ms ===
bütçe = 1000 / 25 = 40.0 ms
  1920x1080: piksel oranı 1.0000, küçültme 0.000 ms, NumPy 142.83 ms (p95 175.51), OpenCV 0.441 ms (p95 2.418)
  1280x720: piksel oranı 0.4444, küçültme 0.879 ms, NumPy 54.21 ms (p95 64.16), OpenCV 0.191 ms (p95 0.297)
  960x540: piksel oranı 0.2500, küçültme 0.025 ms, NumPy 34.38 ms (p95 43.15), OpenCV 0.126 ms (p95 0.196)
  640x360: piksel oranı 0.1111, küçültme 0.298 ms, NumPy 13.46 ms (p95 19.65), OpenCV 0.109 ms (p95 0.131)
ROI görünüm C-bitişik: False ortak bellek: True
  ROI 960x540 (kopyasız): OpenCV 0.137 ms (p95 0.175), NumPy 34.99 ms
  ölçek s=0.5: O(N) işlem s^2=0.25; sabit fiziksel bulanıklıkta ayrılmaz çekirdek s^4=0.0625, ayrılabilir s^3=0.125

=== 8. T-API aktarımı ve cv2.cuda ===
  UMat yükle + add(0) + indir, gri 1080p (2.07 MB): medyan 5.393 ms, p95 15.306 ms, ~0.77 GB/s (iki yön)
  UMat yükle + add(0) + indir, BGR 1080p (6.22 MB): medyan 7.872 ms, p95 17.569 ms, ~1.58 GB/s (iki yön)
  yalnız yükleme cv2.UMat(gri) + finish    medyan 0.8581 ms, p95 2.8492 ms
  yalnız indirme u.get()                   medyan 0.6492 ms, p95 1.0468 ms
  aygıtta add(0) + finish                  medyan 4.1041 ms, p95 10.8008 ms
  boş finish (kuyruk boş)                  medyan 0.0017 ms, p95 0.0022 ms
cv2.cuda modülü var mı: True | getCudaEnabledDeviceCount(): 0
GpuMat.upload HATA: (-216:No CUDA support) The library is compiled without CUDA support in function 'throw_no_cuda'

=== 9. Ölçüm yöntemi: ısınma, tekrar, medyan, p95 ===
ilk UMat GaussianBlur 7x7 (yeni çekirdek): 6.43 ms
ısınmasız 50 ölçüm: ilk 3 [1.806 2.105 1.572] | ortalama 2.024, medyan 1.704, p95 3.877, en büyük 5.448 ms
OpenCV hattı 1000 ölçüm: ortalama 0.7008, medyan 0.3979, p95 2.1296, p99 7.1528, en büyük 11.7268 ms
medyan %95 güven aralığı: sıra 469..531 (1 tabanlı) -> [0.3892, 0.4077] ms
cv2.getTickCount ile tek ölçüm: 0.3851 ms, getTickFrequency = 1000000000 Hz

=== 10. VideoCapture ve tampon gecikmesi ===
arka uç: FFMPEG | FPS: 10.0 | kare sayısı: 795 | boy: 768 x 576
CAP_PROP_BUFFERSIZE=1 kabul edildi mi (dosya arka ucu): False
200 kare read(): medyan 1.152 ms, p95 3.161 ms; kare (576, 768, 3)
grab() (çöz, BGR'ye çevirme yok) medyan 0.300 ms
Benzetim: T=40 ms (25 FPS), işleme P ms, tampon B kare; kararlı durum (son yarı) gecikmesi
  B= 1, P=  30: medyan     0.0 ms, en küçük     0.0, en büyük     0.0 ms; kuram: P<T, tampon boş, 0
  B= 1, P=  60: medyan    20.0 ms, en küçük    20.0, en büyük    40.0 ms; kuram [B*P-T, B*P) = [20, 60)
  B= 4, P=  30: medyan     0.0 ms, en küçük     0.0, en büyük     0.0 ms; kuram: P<T, tampon boş, 0
  B= 4, P=  60: medyan   220.0 ms, en küçük   200.0, en büyük   220.0 ms; kuram [B*P-T, B*P) = [200, 240)
  B=16, P=  30: medyan     0.0 ms, en küçük     0.0, en büyük     0.0 ms; kuram: P<T, tampon boş, 0
  B=16, P=  60: medyan   940.0 ms, en küçük   920.0, en büyük   940.0 ms; kuram [B*P-T, B*P) = [920, 960)
  B=16, P=60, en yeni kare alınır (tampon boşaltılır): medyan 20.0 ms, en büyük 20.0 ms

PNG: 0008_sure_tablosu.png, 0008_hat_adimlari.png, 0008_is_parcacigi.png, 0008_tampon_gecikmesi.png
```

**Doğrulama özeti.**

- **1. bölüm:** adres formülü 46 = `img[2,3,1]`; ROI kayması 24 bayt; üç uyumsuz görünüm çıktı olarak reddedildi; ROI'ye çizim asıl diziyi değiştirdi.
- **2. bölüm:** doğru dst ile `r is out` → `True`; yanlış türde `False`. Hazır tampon `cv2.add`'i 0,621 ms'den 0,020 ms'ye indirdi. Sayfa başına maliyet iki boyda 0,74 ve 1,07 µs.
- **3. bölüm:** elle örneğin bütün sayıları: 136, 109,8185 → 110, `[0 0 255]`, 4/255, 246/0, 44/255, 4,15, 7,37.
- **4. bölüm:** taşan piksel oranı 0,3842; ortalama hatası tam 128 DN (Bölüm 5'teki ispat); `addWeighted` en çok 0,5 DN; `cv2.LUT` doğrudan üsle 0 DN farklı, 120 kat hızlı.
- **5. bölüm:** eşik çıktısı kırpıntıda döngü, NumPy ve OpenCV arasında 0 farklı piksel (eşik: 0); 1080p Gauss ara çıktısı NumPy-OpenCV en çok 1 DN (eşik: 1 DN); UMat-OpenCV 0 farklı piksel. Kare başına ms tablosu çıktıda.
- **6. bölüm:** 16 iş parçacığında hızlanma 4,48; GIL deneyinde OpenCV 3,23, saf Python 0,97.
- **9. bölüm:** medyan güven aralığı sıraları 469 ve 531 (Bölüm 10'daki hesap).
- **10. bölüm:** benzetim gecikmeleri kuramsal [*BP* − *T*, *BP*) aralığında: *B* = 1, 4, 16 için 20-40, 200-220, 920-940 ms.

![Dört sürümün 1080p kare başına medyan süresi, logaritmik eksen](gorsel/k4-sek-04.png)

*Şekil 4. Aynı hattın yedi ölçümü, logaritmik eksende. Kırmızı çizgi 40 ms bütçesi. Python döngüsü ile OpenCV (`dst=`) arasında yaklaşık 5 onluk fark vardır. `UMat`'in yükle-hesapla-indir süresi bu makinede GPU paylaşımı yüzünden en oynak ölçümdür (bu çalıştırmada 6,08 ms, önceki bir çalıştırmada 252,7 ms).*

![Hattın adımları: gri girdi, gama, Gauss ve eşik](gorsel/k4-sek-05.png)

*Şekil 5. `vtest.avi` ilk karesinin 1080p'ye büyütülmüş hâlinden bir parça. Gama koyu tonları açar; Gauss ince ayrıntıyı yumuşatır; 127 eşiği yalnız koyu nesneleri (yaya, tripod) siyah bırakır.*

![setNumThreads ile hızlanma ve GIL deneyi](gorsel/k4-sek-06.png)

*Şekil 6. Solda `bilateralFilter` hızlanması ideal doğrunun altında kalır: Amdahl yasası, 8 fiziksel çekirdek ve makinedeki yük. Sağda dört Python iş parçacığı OpenCV işini yaklaşık üç kat hızlandırır; saf Python işini hiç hızlandırmaz.*

![Tampon boyuna göre kare gecikmesi benzetimi](gorsel/k4-sek-07.png)

*Şekil 7. İşleme 60 ms, kamera 40 ms. Tampon dolana kadar gecikme büyür, sonra [*BP* − *T*, *BP*) aralığında kalır: *B* = 16 için yaklaşık 930 ms. En yeni kare stratejisi gecikmeyi 40 ms'nin altında tutar.*

### Sık yapılan hatalar

**Hata 1: dst'nin kullanıldığını sanmak.** Belirti: `dst=` verildiği hâlde bellek ayırma sürmez, süre düşmez; ya da tampon eski değerini korur ve sonraki adım yanlış veriyle çalışır. Neden: dst'nin türü ya da biçimi sonuçla uymuyor; OpenCV sessizce yeni dizi ayırıp onu döndürür. Düzeltme: tamponu sonucun türü ve biçimiyle ayır (`np.empty_like(girdi)` ya da açık `dtype`); dönen değeri kullan; kurulumda bir kez `assert r is dst`.

**Hata 2: Kanal dilimi ya da çevrik diziyi OpenCV'ye vermek.** Belirti: "Layout of the output array … is incompatible with cv::Mat" hatası; ya da hata yok ama işlev beklenenden yavaş. Neden: `img[..., 0]`, `img[:, ::2]`, `.transpose()`, `[..., ::-1]` `cv::Mat` koşulunu bozar (Bölüm 1). Çıktıda reddedilir; girdide her çağrıda gizli kopya yapılır. Düzeltme: kanal için `cv2.split` ya da `cv2.extractChannel`; BGR→RGB için `cv2.cvtColor`; gerekirse bir kez `np.ascontiguousarray`.

**Hata 3: uint8 üzerinde NumPy aritmetiği.** Belirti: parlak bölgelerde kara lekeler, iki karenin ortalamasında 128 DN'lik sıçramalar, fark görüntüsünde karanlıkta parlak gürültü. Neden: NumPy `uint8` toplaması modülerdir (Bölüm 5). Düzeltme: `cv2.add`, `cv2.subtract`, `cv2.absdiff`, `cv2.addWeighted`; ya da önce `int16`/`float32`'ye çevir, sonra `np.clip`.

**Hata 4: Isınmasız, tek ölçüm ya da ortalama.** Belirti: "UMat 900 ms sürüyor" ya da iki sürüm arasında her çalıştırmada değişen kazanan. Neden: ilk çağrı derleme ve sayfa hatası içerir; tek ölçüm yük sıçramasına denk gelebilir; ortalama aykırı değere duyarlıdır. `UMat`'te `finish`/`get` olmadan yalnız kuyruğa koyma ölçülür. Düzeltme: ısınma + en az 20-30 tekrar; medyan ve p95; karşılaştırılan sürümler ardı ardına ve aynı koşulda; OpenCL'de eşzamanla.

**Hata 5: Python iş parçacığı × OpenCV iş parçacığı.** Belirti: dört kamera için dört iş parçacığı açıldı; toplam hız artacağına düştü. Neden: her OpenCV çağrısı kendi başına 16 iş parçacığı kullanır; 64 iş parçacığı 16 mantıksal çekirdekte yarışır. Düzeltme: `cv2.setNumThreads(max(1, cekirdek // m))`; ya da tek dış iş parçacığı ve OpenCV'nin iç paralelliği. Saf Python işini iş parçacığına bölmek GIL yüzünden işe yaramaz; süreç (process) kullan.

**Hata 6: Eski kareyi işlemek.** Belirti: canlı izlemede olay ekranda yarım ya da bir saniye geç görünür; gecikme açılıştan sonra birkaç saniyede büyüyüp sabitlenir. Neden: işleme kare aralığından yavaş; sürücü tamponu dolu; gecikme [*BP* − *T*, *BP*) (Bölüm 11). Düzeltme: okuyucu iş parçacığı ve "yalnız en yeni kare"; destekleyen arka uçta `CAP_PROP_BUFFERSIZE`; işlemeyi bütçeye sığdır.

**Hata 7: Çok kanallı görüntüye skaler eklemek.** Belirti: parlaklık artırma yalnız mavi kanalı değiştirir ya da OpenCV sürümü değişince sonuç değişir. Neden: Python skalerinin `cv::Scalar`'a çevrilme kuralı sürümler arasında farklı olmuştur; bu derste OpenCV 5.1.0'da `cv2.add(uc, 10)` üç kanala da 10 ekledi. Düzeltme: sürümden bağımsız yaz: `cv2.add(img, (10, 10, 10, 0))` ya da aynı biçimde bir dizi.

**Hata 8: Eşiği ≥ sanmak.** Belirti: kitaptaki formülle yazılan test, OpenCV çıktısıyla tam 127/128 sınırında tutmaz. Neden: SZ (3.41) *f* ≥ *t*; `THRESH_BINARY` *f* > *t*. Düzeltme: *f* ≥ *t* için `thresh = t - 1` (tam sayı görüntüde).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** C-bitişik, 720×1280×3 bir `uint8` görüntünün `strides` değeri nedir?

a) (3, 1280, 1)

b) (3840, 3, 1)

c) (1280, 3, 1)

d) (2764800, 3840, 3)

**Soru 2.** `a = np.array([200], np.uint8)`, `b = np.array([100], np.uint8)`. `a + b` ve `cv2.add(a, b)` sırasıyla nedir?

a) 300 ve 300

b) 255 ve 255

c) 44 ve 255

d) 44 ve 44

**Soru 3.** Bir işlemin %90'ı paralelleşiyor (*p* = 0,9). Amdahl yasasına göre 8 iş parçacığında hızlanma yaklaşık kaçtır?

a) 4,7

b) 7,2

c) 8,0

d) 10,0

**Soru 4.** Kamera 25 FPS (*T* = 40 ms), işleme *P* = 50 ms, sürücü tamponu *B* = 8 kare, okuyucu FIFO. Kararlı durumda kare gecikmesi hangi aralıktadır?

a) [0, 40) ms

b) [40, 50) ms

c) [280, 320) ms

d) [360, 400) ms

**Soru 5.** 1080p gri karede LUT + Gauss + eşik zinciri ölçülecek; girdi ve çıktı ana bellekte. Bu derste `UMat` neden düz OpenCV'den yavaş çıktı?

a) OpenCL, OpenCV'den farklı sonuç ürettiği için yeniden hesaplama yapıldı

b) İşlemler hafif ve bellek sınırlı; yükleme, çekirdek başlatma ve eşzaman süresi hesap süresinden büyük

c) UMat her çağrıda kopyalanır ve 8 bitlik türü desteklemez

d) GIL OpenCL çağrılarında bırakılmaz

### Kendin yap

1. **Geçici dizisiz NumPy.** `hat_numpy`'yi geçici dizi ayırmadan yaz: `yatay`, `dikey` ve bir çarpım tamponunu bir kez ayır; döngüde `np.multiply(p[:, j:j+w], K1[j], out=tmp)` ve `np.add(yatay, tmp, out=yatay)` kullan. Süreyi aynı koşulda `hat_numpy` ile ölç. Kaç kat hızlanma beklersin? Neden OpenCV'ye yetişemez?

**Cevap:**

Geçiş sayısı aynı kalır (yaklaşık 27). Ama 10 adet 16,6 MB'lık `float64` geçici dizinin ayırma ve sayfa hatası maliyeti (Bölüm 3 ve 6) kalkar; çarpım `out=tmp` ile `float32`'de kalır, bellek trafiği yarıya iner. Bu makinede yük altında ölçtüğümüzde 1080p'de 154 ms'den 45 ms'ye indi (yaklaşık 3,4 kat; 2 ısınma, 10 tekrar, medyan). OpenCV'ye yetişemez: NumPy her dokunuşta bütün diziyi bellekten okur ve yazar (geçiş sayısı ≈ 27 ile 3), `float32` kullanır (4 kat bayt) ve tek iş parçacığında çalışır. İskelet:

```
def hat_numpy_out(gri, tamp):
    h, w = gri.shape
    p = np.pad(LUT[gri], 2, mode="reflect").astype(np.float32)
    yatay, dikey, tmp = tamp["yatay"], tamp["dikey"], tamp["tmp"]
    yatay.fill(0); dikey.fill(0)
    for j in range(5):
        np.multiply(p[:, j:j + w], K1[j], out=tmp)
        np.add(yatay, tmp, out=yatay)
    for i in range(5):
        np.multiply(yatay[i:i + h], K1[i], out=tmp[:h])
        np.add(dikey, tmp[:h], out=dikey)
    return np.where(np.rint(dikey) > ESIK, 255, 0).astype(np.uint8)
```

Tamponlar: `yatay` ve `tmp` (*h* + 4, *w*), `dikey` (*h*, *w*), hepsi `float32`. Sonucu `hat_numpy` ile karşılaştır: `vtest.avi`'nin 1080p karesinde 0 farklı piksel çıktı. Çarpım artık `float32`'de yuvarlandığı için başka karede 127/128 sınırında birkaç piksel farklı çıkabilir; Gauss ara çıktısını `np.max(np.abs(...))` ile denetle.

1. **Amdahl'dan çekirdek sayısı.** Bir ön işleme hattı 1 iş parçacığında 24 ms, 4 iş parçacığında 9 ms sürüyor. (a) *p*'yi bul. (b) 16 iş parçacığında süre ne olur? (c) 25 FPS ve 8 ms ön işleme bütçesi için kaç iş parçacığı gerekir? **Cevap:**  (a) *T*₄/*T*₁ = 9/24 = 0,375 = (1 − *p*) + *p*/4 = 1 − 0,75*p* ⇒ *p* = 0,625/0,75 = 0,8333. (b) *T*₁₆ = 24 (0,1667 + 0,8333/16) = 24 (0,1667 + 0,0521) = 24·0,2188 = 5,25 ms. (c) 24 (0,1667 + 0,8333/*n*) ≤ 8 ⇒ 0,8333/*n* ≤ 0,3333 − 0,1667 = 0,1667 ⇒ *n* ≥ 5. En az 5 iş parçacığı; ama tavan 24·0,1667 = 4 ms'dir: sıralı kısım 4 ms'nin altına inmez. Kodla denemek için 6. bölümdeki döngüye `for n in [1, 4, 5, 16]` koy ve kendi işleminin *p*'sini aynı yolla bul.
2. **En yeni kareyi tutan okuyucu.** `vtest.avi`'yi gerçek zamanda (her kare arasında *T* bekleyerek) okuyan bir iş parçacığı yaz; yalnız en yeni kareyi ve çekim anını tutsun. Ana iş parçacığı kareyi alsın, 60 ms işlesin (`time.sleep(0.06)` yerine yoğun bir OpenCV işlemi de olur). Gecikmeyi ve atlanan kare oranını ölç. Kuramla karşılaştır.

**Cevap:**

Kuram (Bölüm 11): gecikme [0, *T*); dosyanın FPS'i 10 olduğundan *T* = 100 ms ve gecikme 0-100 ms. İşlenen kare hızı 1/*P* = 16,7 FPS'tir; kaynak 10 FPS olduğundan bu durumda kare atlanmaz. *T* = 40 ms ile oynatırsan işlenen 16,7, gelen 25 FPS: 1 − 40/60 = 1/3 kare atlanır. İskelet:

```
import threading, time, cv2
class Okuyucu(threading.Thread):
    def __init__(self, yol, T):
        super().__init__(daemon=True)
        self.cap, self.T = cv2.VideoCapture(yol), T
        self.kilit, self.kare, self.an, self.sayac = threading.Lock(), None, 0.0, 0
    def run(self):
        while True:
            ok, k = self.cap.read()       # OpenCV çağrısı GIL'i bırakır
            if not ok:
                break
            with self.kilit:
                self.kare, self.an = k, time.perf_counter()
                self.sayac += 1
            time.sleep(self.T)            # canlı kamerayı taklit et
    def al(self):
        with self.kilit:
            return self.kare, self.an, self.sayac
```

Ana döngüde `kare, an, s = ok.al()`; gecikme `time.perf_counter() - an`; atlanan kare sayısı ardışık `s` değerleri arasındaki fark eksi bir. Aynı kare iki kez işlenmesin diye son `s`'yi sakla.

**Medium yazısı fikri.** Başlık: "Aynı görüntü işleme hattı: 25 saniye mi, 0,3 milisaniye mi?". Üç şekil: (1) Şekil 1'deki bellek düzeni ve ROI; (2) Şekil 4'teki logaritmik süre tablosu, her basamağın nedeniyle; (3) Şekil 7'deki tampon gecikmesi ve "kare hızı yetmez, gecikmeye de bak" sonucu.

## Cevaplar

### Konu 1: Konvolüsyon ve görüntü filtreleme

#### Önce hatırla

**Soru 1.** Çıkış (1/9) Σᵢ₌₁⁹ *x*ᵢ. Bağımsızlıkla Var = 1/81·9*σ*² = *σ*²/9. Genel kural: ağırlıkları *w*ᵢ olan doğrusal filtrede Var = *σ*² Σᵢ *w*ᵢ². Ders 0003'te kod 0,1112 ölçtü (kuram 0,1111). Bu derste aynı kuralla Gauss filtresinin gürültü azaltmasını türeteceğiz (Bölüm 6).

**Soru 2.** Lab algısal olarak yaklaşık düzgün bir uzaydır: Lab'daki eşit uzaklık, göze yaklaşık eşit fark gibi gelir. RGB'de aynı sayısal uzaklık bir bölgede görünmez, başka bölgede belirgin olabilir. Bu derste çift taraflı filtrenin değer çekirdeği bir renk uzaklığı kullanır; SZ §3.3.1 (dipnot 5), renkli görüntüde bu uzaklığın CIELAB'da alınmasını önerir.

**Soru 3.** Her sütun *u*'nun bir katıdır (*j*. sütun *v*ⱼ*u*). Sütun uzayı tek boyutludur: rütbe 1. SVD'de yalnız *σ*₀ = ‖*u*‖‖*v*‖ sıfırdan farklıdır. Bu derste ayrılabilir çekirdeğin tam olarak rütbe 1 matris olduğunu göreceğiz (Bölüm 7).

#### Kendini sına

**Soru 1: b)** Doğru: *δ*\**h* = *h*, *δ*⊗*h* = *h*(−*i*, −*j*) (Bölüm 2). Simetrik çekirdekte iki işlem aynıdır; ayırt edemezsin. Sabit görüntü yalnız toplamı sınar. Ad yanıltır: `torch` `conv2d` korelasyondur (kod 14. bölüm).

**Soru 2: d)** Doğru: *r* = 4. Köşede pencerenin (*r* + 1)² = 25 hücresi içeridedir. 100·25/81 = 30,9 (Bölüm 4). 50, kenar ortası için bile yanlıştır (100·45/81 = 55,6); 11,1, köşede yalnız 3×3 = 9 hücrenin içeride olduğunu varsayar (*r* yerine 1 alınmış); 100 yansıtma ya da tekrar dolgusunun sonucudur.

**Soru 3: c)** Doğru: varyanslar toplanır, *σ*² = 9 + 16 = 25, *σ* = 5 (Bölüm 8). 7, *σ*'ları toplar; 3,5 ortalamadır; 12 çarpımdır. Kodda 2 ve 3 için √(13) ile fark 0,007 DN.

**Soru 4: a)** Doğru: yatayda 21, dikeyde 21; toplam 2*k* = 42. Doğrudan *k*² = 441. Oran 441/42 = 10,5 = *k*/2 (Bölüm 7). 4 okuma integral görüntünün maliyetidir; o yalnız kutu filtresi için geçerlidir, Gauss için değil.

**Soru 5: b)** Doğru: açma, elemandan küçük lekeleri siler; kapama, elemandan küçük delikleri doldurur (Bölüm 12-13). Kodda bileşen sayısı 274'ten 14'e iner, ön planın %96'sı korunur. Büyük aşındırma kişileri de inceltir ya da siler. Genişletme lekeleri büyütür. Gauss + eşik lekeleri biraz azaltır, ama boyuta göre seçici değildir ve nesne kenarını kaydırır.

### Konu 2: Görüntü gradyanı, kenar ve köşe tespiti

#### Önce hatırla

**Soru 1.** `cv2.filter2D` çapraz korelasyon yapar; çekirdeği çevirmez. Çıkış −1·*I*(*x* − 1) + 0·*I*(*x*) + 1·*I*(*x* + 1) = *I*(*x* + 1) − *I*(*x* − 1) olur. Konvolüsyon çekirdeği çevirir. Aynı sonuç için konvolüsyon çekirdeği [1, 0, −1] olmalıdır. Bu derste bütün çekirdekleri korelasyon biçiminde yazıyoruz; sağdaki piksel artı ağırlık alır.

**Soru 2.** Önce satır boyunca *h* (*k* çarpma), sonra sütun boyunca *v* (*k* çarpma): piksel başına 2*k* çarpma; *k*² değil. İki Gauss'un konvolüsyonu yine Gauss'tur; varyanslar toplanır: *σ*² = *σ*₁² + *σ*₂². Sobel çekirdeği ayrılabilir bir çekirdektir (Bölüm 2).

**Soru 3.** Spektral teoremle *A* = *Q*Λ*Q*ᵀ, *Q* dik. *z* = *Q*ᵀ*v* de birim vektördür. *v*ᵀ*Av* = *λ*₁*z*₁² + *λ*₂*z*₂², *z*₁² + *z*₂² = 1. Bu ağırlıklı ortalama *λ*₂ ≤ *v*ᵀ*Av* ≤ *λ*₁ aralığındadır. Uçlar özvektörlerde alınır (Rayleigh bölümü). Ayrıca *λ*₁ + *λ*₂ = iz(*A*), *λ*₁*λ*₂ = det *A*. Köşe tespiti tamamen bu sonuca dayanır (Bölüm 8).

#### Kendini sına

**Soru 1: c)** Doğru: hata (*ω*²/4)(1/6 − *p*) sin 4*θ* (Bölüm 2). Yalnız *p* = 1/6 katsayıyı sıfırlar. Scharr'ın 3/16'sı daha geniş bir frekans bandında en iyidir; dördüncü mertebe terimleri de dengeler. Sobel'in katsayısı 1/12, Scharr'ınki 1/48.

**Soru 2: b)** Doğru: *M* = (Σ *wγ*²)*nn*ᵀ rütbe 1; *λ*₂ = 0 (Bölüm 8). *R* = −*kλ*₁² < 0, min(*λ*₁, *λ*₂) = 0. Elle örnekte kenar (6,4): *R* = −460,8, Shi-Tomasi 0.

**Soru 3: d)** Doğru: ∇*I*′ = 0,5∇*I*, *b* türevde kaybolur. *M*′ = 0,25 *M*; det ve tr² dörder kat küçülür: *R*′ = 0,5⁴*R* = *R*/16 (Bölüm 12). Köşelerin yeri aynıdır; mutlak eşik kullanılırsa sayı düşer. *R*/4, *M*'nin ölçeğidir.

**Soru 4: a)** Doğru: 16 piksellik çemberde *k* = 0, 4, 8, 12 eşit aralıklıdır. 12 uzunluklu her ardışık yay tam üç pusula pikseli kapsar. Köşe varsa bu üçü aynı yönde geçer; üçten azı geçiyorsa köşe olamaz. Kod: ön testi geçemeyen FAST-12 köşesi 0. Ön test köşeyi kesinleştirmez; yalnız eler.

**Soru 5: c)** Doğru: SNR = 2*hσ*/*σ*ₙ; konum std'si (√6/4)*σ*ₙ/*h*, *σ*'dan bağımsız (Bölüm 4). Kod: SNR 7,70 → 15,44; konum std'si 0,344 → 0,292. Bedel çözünürlüktür: 4 piksellik çizginin tepeleri dışa itilir. Birinci şık 1B durumudur (Alıştırma 3).

### Konu 3: Fourier dönüşümü, örnekleme ve piramitler

#### Önce hatırla

**Soru 1.** Korelasyon yapar: `g(i, j) = Σ_(u,v) k(u, v) f(i + u, j + v)`. Konvolüsyon `g(i, j) = Σ_(u,v) k(u, v) f(i − u, j − v)`'dir. Çekirdeği iki eksende çevir (`cv2.flip(k, -1)`) ve öyle ver. Bu derste kod 4. bölümde çevrilmemiş çekirdekle fark 7290,7; çevrilmişle 6,37×10⁻¹² çıkar.

**Soru 2.** Varyanslar toplanır: *σ*² = 9 + 16 = 25, *σ* = 5. Bu derste aynı sonucu frekans alanında tek satırda bulacağız: Gauss'un dönüşümü `e^(−σ^2ω^2/2)`'dir; iki dönüşümün çarpımı `e^(−(σ_1²+σ_2²)ω²/2)` olur (Bölüm 9).

**Soru 3.** Sonlu fark gürültüyü büyütür. Komşu iki pikselin gürültüsü bağımsızsa farkın varyansı 2*σ*² olur. Bu derste nedeni frekansla görülür: türevin dönüşümü *jωF*(*ω*)'dır (SZ Tablo 3.1). Türev yüksek frekansı *ω* ile çarpar; gürültü en çok yüksek frekanstadır.

#### Kendini sına

**Soru 1: c)** Doğru: *P* ≥ *N* + *k* − 1 = 256 + 15 − 1 = 270 (Bölüm 6). 256 dairesel konvolüsyon verir (kodda kenarda 3220,9 hata). 263, *N* + *k*/2'dir ve yetmez. 512 doğru sonuç verir ama gereksiz büyüktür; hız için `cv2.getOptimalDFTSize(270)` kullanılabilir.

**Soru 2: b)** Doğru: *B*(*ω*) = ((1 + cos *ω*)/2)²; cos(*π*/2) = 0, *B* = (1/2)² = 0,25 (Bölüm 9). Kod 0,2500 basar. 0 kazanç *ω* = *π*'dedir. Kazanç 0 olmadığı için piramitte az da olsa örtüşme kalır.

**Soru 3: a)** Doğru: dönüş `(d_x, d_y)`'dir ve ikinci argümanın birinciye göre kaymasıdır. Kodda `np.roll(a, (5, 3))` (5 satır aşağı, 3 sütun sağa) için (3,0; 5,0) çıkar. Sabitlemek için kareyi (−3, −5) kaydır. Dönme ve ölçek düz faz korelasyonuyla ölçülmez (Bölüm 15).

**Soru 4: c)** Doğru: Gauss *σ* = 2,73 örtüşme RMS 0,0003. `INTER_AREA` 0,0503, `INTER_LINEAR` 0,1740. `INTER_NEAREST` doğrudan seyreltmedir (0,3539 düzeyi). Bedeli: korunan RMS 0,3700'den 0,3103'e iner (Bölüm 11).

**Soru 5: d)** Doğru: ln(*I*(1 + *m* sin)) = ln *I* + ln(1 + *m* sin); ikinci terim yalnız *y*'ye bağlıdır (Bölüm 17). Doğrusal alanda çarpım, görüntü spektrumunu ±*k*₀'a kopyalar; nokta çentik kopyayı silemez. Kodda RMS hata 8,857'den 4,524'e iner.

### Konu 4: OpenCV ile verimli uygulama

#### Önce hatırla

**Soru 1.** Girdi 0-255 arası tam sayıdır: 256 farklı değer. Nokta işleminde çıktı yalnız aynı pikselin değerine bağlıdır (SZ (3.2): *g*(*i*, *j*) = *h*(*f*(*i*, *j*))). O hâlde *h*'yi 256 kez hesaplayıp bir tabloya yazmak yeter. Her piksel için üs almak yerine tablodan okuruz. Bu dersin 4. bölümü bu fikri (`cv2.LUT`) türetir; kodun 4. bölümü doğrudan üs alma ile karşılaştırıp ölçer.

**Soru 2.** Ayrılabilir çekirdek iki 1B çekirdeğin dış çarpımıdır: *K* = *vh*ᵀ (SZ (3.20)). Önce yatayda *k* dokunuşlu süzgeç, sonra dikeyde *k* dokunuşlu süzgeç uygulanır. Toplam 2*k* çarpma; doğrudan 2B süzmede *k*². *k* = 5 için 10'a karşı 25. Bu derste NumPy sürümü bu yolla yazılır.

**Soru 3.** (*H*, *W*, 3) biçiminde, `uint8` türünde, kanal sırası BGR olan bir dizi döner. Satır satır, her satırda piksel piksel, her pikselde B, G, R baytları art arda durur. Ders 0004'te NV12'nin satır adımını (stride) gördük. Bu derste aynı adım kavramını her dizi için genelleştiriyoruz.

#### Kendini sına

**Soru 1: b)** Doğru: `s_c = b = 1`, *s*ₓ = *Cb* = 3, `s_y = WCb = 1280·3 = 3840` (Bölüm 1). (1280, 3, 1) satır adımında kanalı unutur. Son seçenek eleman sayılarını adım sanır.

**Soru 2: c)** Doğru: NumPy modülerdir: 300 mod 256 = 44. OpenCV doygundur: min(300, 255) = 255 (Bölüm 5). `uint8` 300'ü tutamaz; ilk seçenek olanaksızdır.

**Soru 3: a)** Doğru: *S* = 1/((1 − 0,9) + 0,9/8) = 1/(0,1 + 0,1125) = 1/0,2125 = 4,71 (Bölüm 7). 8 ideal doğrusal hızlanmadır; 10 sonsuz iş parçacığındaki tavandır (1/(1 − *p*)).

**Soru 4: d)** Doğru: *P* > *T*; gecikme [*BP* − *T*, *BP*) = [8·50 − 40, 8·50) = [360, 400) ms (Bölüm 11). [280, 320) *BT*'yi kullanır; okuma aralığı *T* değil *P*'dir. [0, 40) en yeni kare stratejisinin aralığıdır.

**Soru 5: b)** Doğru: `t_(UMat) = t_(yükle) + Σ(t_(başlat) + t_(çekirdek)) + t_(eşzaman) + t_(indir)` (Bölüm 9). CPU'da bütün zincir 0,274 ms; aygıtta tek çekirdek başlatma ve eşzaman bile daha uzun. Sonuçlar aynıydı (0 farklı piksel); UMat `uint8` destekler.

## Ders özeti

- Filtre sabit çekirdekli bir doğrusal işlemdir. `cv2.filter2D` korelasyon yapar, çekirdeği çevirmez. Sınır modu sonucu değiştirir. Ayrılabilir çekirdekte maliyet *k*²'den 2*k*'ya iner; iki Gauss'un konvolüsyonu *σ*² toplamlı bir Gauss'tur.
- Gauss gürültüsüne Gauss filtresi, tuz-biber gürültüsüne medyan uygun olur. Çift taraflı filtre kenarı korur. Sabit kamerada ön plan maskesi morfolojiyle temizlenir.
- Gradyan türev × düzgünleştirmedir. Canny dört adımdır: düzgünleştirme, gradyan, maksimum olmayanı bastırma, histerezis. Yapı tensörünün özdeğerleri düz bölge, kenar ve köşeyi ayırır. Köşe dönmeye ve ışığa değişmezdir, ölçeğe değişmez değildir.
- Konvolüsyon teoremi: uzayda konvolüsyon, frekansta çarpımdır. Küçültmeden önce düzgünleştirmezsen örtüşme oluşur. Gauss ve Laplace piramidi hatasız geri kurulur; faz korelasyonu alt piksel öteleme verir.
- Kare bütçesi 25 FPS'de 40 ms'dir. Ölçümde ısınma, tekrar, medyan ve p95 kullan. Döngü yerine NumPy ya da OpenCV çağır; çıktı tamponunu `dst=` ile yeniden kullan.

## Gezinme

- Önceki ders: Derin Öğrenme 4.1 — Görüntü oluşumu ve kamera modeli (yakında)
- Sonraki ders: Derin Öğrenme 4.3 — Klasik öznitelikler, homografi ve kalibrasyon (yakında)
- Aşama dizini: [Derin Öğrenme 4 — Görüntü işleme ve geometrik görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-4/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Szeliski — Computer Vision: Algorithms and Applications](https://szeliski.org/Book/) — Konu 1: (1. baskı taslağı, 3 Eylül 2010). §3.2 doğrusal filtreleme (s. 111-122): korelasyon (3.12)-(3.13), konvolüsyon (3.14)-(3.15) ve dürtü yanıtı, LSI özellikleri (3.16)-(3.17), matris biçimi (3.19), dolgu ve Şekil 3.13; §3.2.1 ayrılabilir filtreleme (3.20)-(3.21), SVD ile test; §3.2.2 kutu, çadır ve Gauss çekirdekleri, art arda kutu ile Gauss yaklaşımı; §3.2.3 Gauss (3.24) ve integral görüntü (3.30)-(3.32), Şekil 3.17; §3.3.1 doğrusal olmayan filtreleme (s. 122-127): medyan, ağırlıklı medyan (3.33), çift taraflı filtre (3.34)-(3.37), Şekil 3.18-3.20; §3.3.2 morfoloji (s. 127-129): eşik (3.41), sayım (3.42), aşındırma, genişletme, açma, kapama, Şekil 3.21. Konu 2: (1. baskı taslağı, 3 Eylül 2010). §3.2.1 ayrılabilir süzgeç: (3.20) *K* = *vh*ᵀ (s. 116); §3.2.2 doğrusal süzgeç örnekleri: Şekil 3.14(d) Sobel (s. 118); §3.2.3 bant geçiren ve yönlendirilebilir süzgeç (s. 118-119): (3.24) Gauss, (3.25) Laplace, (3.26) LoG, (3.27)-(3.28) yönlü türev; §4.1.1 öznitelik dedektörleri (s. 209-216): (4.1)-(4.2) ağırlıklı kare fark toplamı ve otokorelasyon, Şekil 4.4 açıklık problemi, (4.3)-(4.8) Taylor açılımı ve otokorelasyon matrisi *A* (bu derste *M*), (4.9) Harris, (4.10) Triggs, (4.11) harmonik ortalama, Algoritma 4.1, ANMS ve tekrarlanabilirlik (s. 215), ölçek değişmezliği (s. 216-218); §4.2.1 kenar tespiti (s. 238-242): (4.19) gradyan, (4.20)-(4.21) Gauss'un türevi, (4.22)-(4.24) LoG, (4.25) alt piksel sıfır geçişi, ölçek seçimi (s. 242); §4.2.2 kenar bağlama ve histerezis (s. 246); §4.4 ek okuma, Canny (1986) (s. 259). SZ'nin aktardığı özgün çalışmalar: Harris ve Stephens (1988), Shi ve Tomasi (1994), Canny (1986), Marr ve Hildreth (1980), Rosten ve Drummond (2006), Schmid, Mohr ve Bauckhage (2000). Konu 3: (1. baskı taslağı, 3 Eylül 2010). §2.3.1 örnekleme ve örtüşme (s. 77-79): Şekil 2.24, Nyquist (2.102), Şekil 2.25. §3.4 Fourier dönüşümleri (s. 132-140): sinüs yanıtı (3.47)-(3.51), sürekli ve ayrık dönüşüm (3.53)-(3.54), FFT, Tablo 3.1 özellikler, §3.4.1 dönüşüm çiftleri: kutu ve sinc (3.55)-(3.56), çadır (3.57), Gauss (3.58), Tablo 3.2 ve 3.3; §3.4.2 2B dönüşüm (3.62)-(3.64). §3.5 piramitler (s. 144-153): §3.5.1 ara değerleme (3.78), kübik çekirdek (3.79), Şekil 3.27-3.29; §3.5.2 seyreltme (3.80)-(3.81), Tablo 3.4; §3.5.3 çok çözünürlüklü gösterim, Burt-Adelson çekirdeği (3.82)-(3.83), Şekil 3.32-3.34, DoG (3.84). §8.1.1 hiyerarşik hareket kestirimi; §8.1.2 Fourier tabanlı hizalama (s. 388-391): (8.17)-(8.25), pencereli korelasyon (8.21)-(8.22), faz korelasyonu (8.24)-(8.25), dönme ve ölçek (8.26)-(8.31). Konu 4: (1. baskı taslağı, 3 Eylül 2010). §3.1 nokta işlemleri (s. 101-104): (3.1)-(3.2) nokta işlemi *g* = *h*(*f*), (3.3) kazanç ve sapma, (3.7) gama `g = f^(1/γ)`, *γ* ≈ 2,2; §3.2 doğrusal filtreleme: (3.12) korelasyon (s. 111); §3.2.1 ayrılabilir filtreleme (s. 115-116): *K*² yerine 2*K* işlem, (3.20) *K* = *vh*ᵀ, (3.21) SVD ile ayrılabilirlik; §3.3.2 (3.41) eşik işlevi *θ*(*f*, *t*), *f* ≥ *t* (s. 127-128); Ek C.2 yazılım (s. 780-781): OpenCV'nin işlev grupları ve Intel IPP'den yararlanması.

Kaynak 2: [OpenCV 4.x belgesi](https://docs.opencv.org/4.x/) — Konu 1: imgproc, "Image Filtering": `filter2D` (korelasyon, varsayılan `BORDER_REFLECT_101`), `sepFilter2D`, `blur`/`boxFilter`, `GaussianBlur`, `getGaussianKernel` (örnekleme formülü ve *σ* = 0,3((*k* − 1)/2 − 1) + 0,8), `medianBlur`, `bilateralFilter`, `erode`, `dilate`, `morphologyEx`, `getStructuringElement`; "Miscellaneous Image Transformations": `integral`; video modülü: `createBackgroundSubtractorMOG2`. Bu derste kullanılan sürüm 5.1.0'dır; `ksize=(0,0)` boy kuralı ve küçük *k*'da sabit tablo bu sürümde ölçüldü (kod 6. bölüm). Konu 2: imgproc: `Sobel`, `Scharr`, `Laplacian`, `Canny` (`L2gradient`), `cornerHarris`, `cornerMinEigenVal`, `goodFeaturesToTrack`; imgproc öğreticileri: Canny kenar dedektörü; features2d: `FastFeatureDetector` (`TYPE_9_16`, `nonmaxSuppression`). Bu derste OpenCV 5.1.0 kullanıldı. Canny, Sobel, Scharr, Laplacian ve FAST sonuçları NumPy ile birebir; `cornerHarris` ve `cornerMinEigenVal` sabit bir ölçek oranıyla eşleşti (kod 7c). Konu 3: imgproc: `filter2D` (büyük çekirdekte DFT yolu), `sepFilter2D`, `GaussianBlur`, `resize` ve `InterpolationFlags` (`INTER_NEAREST`, `INTER_NEAREST_EXACT`, `INTER_LINEAR`, `INTER_CUBIC`, `INTER_AREA`, `INTER_LANCZOS4`), `pyrDown`, `pyrUp`, `phaseCorrelate`, `createHanningWindow`; core: `dft`, `getOptimalDFTSize`. Bu derste OpenCV 5.1.0 ile denendi: `INTER_CUBIC`'in *a* = −0,75 kullandığı, `phaseCorrelate`'in işaret kuralı ve `filter2D`'nin DFT'ye geçiş noktası kodla ölçüldü. Konu 4: core: `Mat` (veri, adım), `saturate_cast`, `add`/`subtract`/`addWeighted`, `LUT`, `UMat` ve `ocl` (T-API), `setNumThreads`/`getNumThreads`, `getTickCount`/`getTickFrequency`; imgproc: `GaussianBlur`, `getGaussianKernel`, `threshold`, `bilateralFilter`, `resize`; videoio: `VideoCapture`, `read`/`grab`/`retrieve`, `CAP_PROP_BUFFERSIZE`; cuda: `GpuMat`, `getCudaEnabledDeviceCount`. Bu derste bütün adlar OpenCV 5.1.0 ile denendi; 5.x farkı olarak skalerin çok kanallı görüntüye eklenme kuralı not edildi (Hata 7).

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
