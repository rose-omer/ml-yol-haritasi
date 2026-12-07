# Derin Öğrenme 5.2 — CNN mimarileri: LeNet, AlexNet, VGG, ResNet, MobileNet, EfficientNet ve ConvNeXt

Derin Öğrenme Türkçe · Aşama 5 · Ders 5.2 · Okuma süresi: yaklaşık 246 dk

**Bu dersin sonunda:**

- LeNet-5, AlexNet ve VGG'yi katman katman şekil tablosuyla kurar, iki 3×3 ile bir 5×5'in aynı alıcı alanı daha az parametreyle verdiğini hesaplar, VGG-16 parametrelerinin çoğunun tam bağlı katmanda olduğunu gösterirsin.
- ResNet'in düz ağa karşı deneyini, temel ve darboğaz bloğu, izdüşüm kısayolunu, ResNet-D ve ResNeXt değişikliklerini açıklar, mimari ile eğitim reçetesini ayırırsın.
- Ters artık bloğu, sıkıştır-uyar bloğunu ve bileşik ölçeklemeyi türetir; FLOP, parametre ve gecikmenin farklı şeyler olduğunu ölçümle gösterirsin.
- ConvNeXt'in ResNet-50'den başlayan değişiklik adımlarını sayar, ConvNeXt V2'nin küresel yanıt normalizasyonunu yazarsın.
- LeNet-5, VGG, ResNet-18/50, ters artık blok, SE bloğu ve ConvNeXt bloğunu PyTorch ile sıfırdan yazar, parametre sayılarını `torchinfo`, `torchvision` ve `timm` ile karşılaştırırsın.

## Bu derste

- Konu 1: LeNet, AlexNet ve VGG
- Konu 2: ResNet ailesi: ResNet, ResNet-D, ResNeXt
- Konu 3: MobileNet ve EfficientNet: verimli CNN'ler
- Konu 4: ConvNeXt: CNN'i yeniden tasarlamak

## Konu 1: LeNet, AlexNet ve VGG

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0001).** 224×224 girdi, 11×11 çekirdek, adım 4, dolgu 0. Çıkış kaç piksel olur?

**Soru 2 (Ders 0002).** adımı 1 olan iki 3×3 evrişimden sonra bir çıkış pikseli girdinin kaç×kaç bölgesini görür?

**Soru 3.** Soru 3 (Aşama 3, Ders 0021): dropout'ta tutma olasılığı *q* = 0,5. PyTorch eğitimde tutulan birimi neden 1/*q* ile çarpar?

### Neden gerekli

Bugün kimse VGG-16'yı sıfırdan üretim modeli olarak eğitmez. Ama bugünkü her evrişimli ağ bu üç mimarinin kararlarını taşır:

- **LeNet-5 (1998):** evrişim → havuzlama → evrişim → havuzlama → tam bağlı düzeni. Kanal artar, uzamsal boy azalır. Bu iskelet hâlâ geçerlidir.
- **AlexNet (2012):** ReLU, dropout, veri artırma ve GPU eğitimi. ImageNet'te top-5 hatayı %26,2'den %15,3'e indirdi (D2L §7.1). Derin öğrenme çağı bu sonuçla başladı.
- **VGG (2014):** yalnız 3×3 çekirdek ve tekrarlanan blok. Mimari bir "liste" hâline geldi. ResNet, VGG'nin blok düzenini aldı.

Mühendislik açısından üç pratik ders var. (1) Parametre ile hesap aynı yerde değildir: VGG-16'da parametrelerin %89'u tam bağlı başlıkta, hesabın %99'u evrişimdedir. Model boyutunu küçültmek ile hızlandırmak farklı işlerdir. (2) Başlığı küresel ortalama havuzlamayla değiştirmek modeli 9 kat küçültür ve her girdi boyunu kabul eder. (3) Derinlik tek başına yetmez: BatchNorm'suz VGG yüksek öğrenme oranında hiç öğrenemez; BatchNorm olsa da çok derin düz ağın eğitim hatası artar. Bu son gözlem bir sonraki dersin (ResNet) çıkış noktasıdır.

### Sezgi

Üç mimari aynı fikrin büyüyen hâlleridir. Girdi önce evrişim katmanlarından geçer. Her aşamada uzamsal boy küçülür, kanal sayısı artar: ağ "nerede" bilgisini azaltır, "ne" bilgisini çoğaltır. Sonunda öznitelik haritası bir vektöre açılır ve tam bağlı katmanlar sınıf skorunu üretir. Şekil 1 LeNet-5'i gösterir.

![LeNet-5 katman düzeni ve tensör şekilleri](gorsel/k1-sek-01.png)

*Şekil 1. LeNet-5'in bugünkü yaygın biçimi. "6@28×28" 6 kanal, 28×28 piksel demektir. Kanal 1 → 6 → 16 → 120 artar; boy 32 → 28 → 14 → 10 → 5 → 1 azalır. Toplam 61 706 parametrenin %78'i C5 katmanındadır.*

AlexNet bu iskeleti ölçekler: 224×224 renkli girdi, 5 evrişim, 3 tam bağlı katman, 1000 sınıf. VGG ise ölçeklemeyi kurala bağlar: her evrişim 3×3, her aşamadan sonra 2×2 havuzlama, kanal her aşamada ikiye katlanır. Büyük çekirdek yerine küçük çekirdekleri üst üste koymak aynı alanı görmeyi sağlar (Şekil 3). Bedeli derinliktir; derinlik de kendi sorununu getirir (alt bölüm 13).

### Matematik: adım adım

#### 1. Katman başına şekil ve parametre kuralları

Bütün tablolar dört kurala dayanır. Hepsi Ders 0001 ve 0002'de türetildi; burada yalnız kullanıyoruz.

![Türetme kartı: 1. Katman başına şekil ve parametre kuralları](gorsel/k1-tur-01.png)

*Türetme kartı: Katman başına şekil ve parametre kuralları (adımlar numaralı).*

Kural 2 ile kural 4'ün farkına dikkat et. Evrişimin bir ağırlığı her çıkış pikselinde yeniden kullanılır; tam bağlı katmanın ağırlığı örnek başına bir kez kullanılır. Bu yüzden parametre tam bağlı katmanda, hesap evrişimde birikir.

#### 2. LeNet-5: düzen ve katman tablosu

LeCun ve ark. (1998) LeNet-5'i el yazısı rakam tanıma için kurdu. Girdi 32×32 gri görüntüdür. MNIST rakamları 28×28'dir; makale her yana 2 piksel boşluk ekler (D2L §6.6.1). Tablo bugünkü yaygın biçimi verir (Şekil 1):

![Tablo](gorsel/k1-tab-01.png)

C5'in çıkışı 1×1'dir. Bu yüzden C5 aslında 400 → 120 tam bağlı katmandır: 5×5 çekirdek girdinin tamamını kaplar. D2L aynı sayıyı (61 706) 28×28 girdi ve ilk evrişimde 2 dolgu ile bulur (D2L §6.6.3, Tablo 6.1). İki kurulum aynı şekilleri verir.

**Özgün 1998 sürümü dört noktada farklıdır.** D2L §6.6.1 bu farkları sayar; parametre etkisini biz hesaplıyoruz:

![Türetme kartı: 2. LeNet-5: düzen ve katman tablosu](gorsel/k1-tur-02.png)

*Türetme kartı: LeNet-5: düzen ve katman tablosu (adımlar numaralı).*

Özgün toplam: 156 + 12 + 1 516 + 32 + 48 120 + 10 164 + 840 = 60 840. Fark: 61 706 − 60 840 = 900 − 44 + 10 = 866. Kodun 2. bölümü iki sayıyı da üretir.

> **Sonuç: LeNet-5.** İki evrişim-havuzlama bloğu + üç tam bağlı katman (C5, 1×1 çıktılı evrişimdir). 32 → 28 → 14 → 10 → 5 → 1. Bugünkü biçim 61 706, özgün biçim 60 840 parametre. Parametrelerin %78'i C5'te.

#### 3. ImageNet, ILSVRC ve top-1 / top-5 hata

**Görev.** ImageNet sınıflandırma görevinde her görüntüye 1000 sınıftan biri atanır. Veri kümesinde 1 281 167 eğitim, 50 000 doğrulama, 100 000 test görüntüsü vardır (UDL §10.5.1). ILSVRC (ImageNet Large Scale Visual Recognition Challenge) bu veriyle yıllarca yapılan yarışmadır; AlexNet'ten sonraki birkaç yılın ilerlemesini bu yarışma sürükledi (UDL Böl. 10 Notlar). Tipik sistem girdiyi 224×224 RGB boyuna getirir ve 1000 sınıf üzerinde olasılık dağılımı üretir.

**Tanım.** *N* örnek, *C* sınıf. Model *i*. örnek için skor vektörü `s_i ∈ ℝ^C` üretir. *T*ₖ(*s*ᵢ), en yüksek *k* skorun sınıf kümesidir (|*T*ₖ| = *k*). Gerçek etiket *y*ᵢ. Top-*k* hata:

![Formül: E_k = \frac{1}{N}\sum_{i=1}^{N} \mathbf{1}\left[\,y_i \notin T_k(s_i)\,\right]](gorsel/k1-form-01.png)

Top-1 hata, en yüksek skorun yanlış olma oranıdır (1−doğruluk). Top-5 hata, gerçek sınıfın ilk beş tahmin arasında olmama oranıdır (D2L §7.1).

**Özellik: *E*ₖ, *k* arttıkça artmaz.** İspat. Skorları büyükten küçüğe sırala. İlk *k* sınıf, ilk *k* + 1 sınıfın içindedir: *T*ₖ(*s*) ⊂ *T*ₖ₊₁(*s*). Öyleyse *y* ∈ *T*ₖ ⇒ *y* ∈ *T*ₖ₊₁. Karşıt tersi: *y* ∉ *T*ₖ₊₁ ⇒ *y* ∉ *T*ₖ. Gösterge fonksiyonu için **1**[*y* ∉ *T*ₖ₊₁] ≤ **1**[*y* ∉ *T*ₖ]. Toplam ve ortalama sırayı korur: *E*ₖ₊₁ ≤ *E*ₖ. Uç durum: `T_C` bütün sınıflardır, `E_C = 0`. `∎`

**Neden top-5?** ImageNet görüntülerinin çoğunda birden fazla nesne vardır ve bazı sınıflar çok yakındır (köpek ırkları). Görüntüde başka bir geçerli nesneyi bulan model top-1'de cezalanır. Top-5 bu belirsizliği yumuşatır.

**Tarihsel sayılar.** 2011'de derin olmayan en iyi yöntemin top-5 hatası yaklaşık %25'ti (UDL §10.5.1). 2012'de AlexNet yedi ağlık topluluğuyla top-5 hatayı %15,3'e indirdi; el yapımı öznitelikli en iyi yöntem %26,2'de kaldı; tek ağ yaklaşık %18'e ulaştı (D2L §7.1). UDL §10.5.1 AlexNet için %16,4 top-5 ve %38,1 top-1, VGG için %6,8 top-5 ve %23,7 top-1 verir. Bu sayılar topluluk ve çok kırpımlı test içerir. Tek VGG-16, 10 kırpımlı testte doğrulama kümesinde %28,07 top-1 ve %9,33 top-5 hata verir (ResNet makalesi, 1512.03385, Tablo 3). Karşılaştırmada her zaman şunu sor: tek model mi topluluk mu, kaç kırpım, doğrulama mı test mi?

> **Sonuç: top-k hata.** *E*ₖ = (1/*N*) Σᵢ **1**[*y*ᵢ ∉ *T*ₖ(*s*ᵢ)]. `E_1 ≥ E_2 ≥ … ≥ E_C = 0`. ImageNet: 1000 sınıf, 1,28 milyon eğitim görüntüsü; ILSVRC top-5 hatayla sıralanır.

#### 4. AlexNet: mimari

Krizhevsky, Sutskever ve Hinton (2012) LeNet'i ImageNet ölçeğine taşıdı. Ağ sekiz ağırlıklı katmandır: 5 evrişim, 3 tam bağlı (UDL §10.5.1, Şekil 10.16). Makaledeki iki GPU'lu biçimin tablosu (girdi 227×227; nedeni 6. alt bölümde):

![Tablo](gorsel/k1-tab-02.png)

Toplam yaklaşık 61 milyondur; UDL "yaklaşık 60 milyon" der. Evrişimler parametrelerin yalnız %3,8'ini taşır; %96,2'si tam bağlı katmanlardadır. fc6'nın girdi boyu 256·6·6 = 9 216'dır. Havuz boyları: ⌊(55 − 3)/2⌋ + 1 = 27, ⌊(27 − 3)/2⌋ + 1 = 13, ⌊(13 − 3)/2⌋ + 1 = 6. torchinfo bu ağ için 227×227 girdide 725,1 M MAC sayar.

**torchvision AlexNet farklıdır.** `torchvision.models.alexnet` tek GPU biçimidir: kanallar 64-192-384-256-256, grup yok, LRN yok, ilk evrişimde dolgu 2. Parametre sayısı 61 100 840'tır. Ağırlık yüklerken hangi sürümü kullandığını bil.

Dört yeniliği sırayla inceleyelim.

#### 5. ReLU, dropout, LRN ve örtüşen havuzlama

**(a) ReLU.** ReLU(*a*) = max(0, *a*). Türevi *a* > 0 iken 1'dir. Sigmoid *σ*(*a*) için *σ*′(*a*) = *σ*(*a*)(1 − *σ*(*a*)) ≤ 1/4 (*σ* = 1/2'de en büyük; Aşama 3, Ders 0002). Geri yayılımda (Aşama 3, Ders 0014) her katmanın aktivasyon türevi gradyana çarpan olarak girer. *M* sigmoid katmanından geçen gradyanda aktivasyon türevlerinin çarpımı en çok 4⁻ᴹ'dir; ReLU'nun etkin birimlerinde bu çarpım 1'dir. Makale ReLU'lu ağın CIFAR-10'da %25 eğitim hatasına tanh'lı ağdan altı kat hızlı ulaştığını raporlar (D2L §7.1.2). Doymayan (non-saturating) aktivasyon büyük ağı eğitilebilir kıldı.

**(b) Dropout.** fc6 ve fc7'nin girdisinde dropout vardır. Tutma olasılığı *q* = 0,5 (PyTorch'ta `p = 0.5`). Ayrıntı Aşama 3, Ders 0021'de. Makale testte çıktıyı 0,5 ile çarpar; PyTorch eğitimde 1/*q* ile çarpar (ters dropout). Makaleye göre dropout'suz ağ ciddi aşırı öğrenir; dropout yakınsamak için gereken yineleme sayısını yaklaşık ikiye katlar.

**(c) Yerel yanıt normalizasyonu (local response normalization, LRN).** Aynı konumdaki komşu kanallar birbirini bastırır. `a_(x,y)^i`, *i*. kanalın (*x*, *y*) konumundaki ReLU çıktısı, *N*ₖ kanal sayısı olsun. Makalenin formülü:

![Formül: b^i_{x,y} = a^i_{x,y} \Big/ \left(k + \alpha \sum_{j=\max(0,\,i-n/2)}^{\min(N_k-1,\,i+n/2)} \left(a^j_{x,y}\right)^2 \right)^{\beta}](gorsel/k1-form-02.png)

Toplam *n* komşu kanal üzerindedir (*n*/2 aşağı yuvarlanır). AlexNet değerleri: *k* = 2, *n* = 5, *α* = 10⁻⁴, *β* = 0,75. LRN conv1 ve conv2'nin ReLU'sundan sonra gelir. Öğrenilen parametresi yoktur.

- **Yorum.** Bir kanalın yanıtı, komşu kanalların enerjisi büyükse küçülür. Biyolojideki yanal bastırmaya (lateral inhibition) benzer.
- **Etkisi küçüktür.** Aktivasyonlar küçükken payda `≈ k^β = 2^(0,75) ≈ 1,68` olur; LRN sabit bir ölçeklemeye yaklaşır. Makale top-1 ve top-5 hatada 1,4 ve 1,2 puan kazanç raporlar. VGG makalesi LRN'li A yapılandırmasında (A-LRN) kazanç bulmadı ve LRN'yi bıraktı. Bugün yerini BatchNorm (Aşama 3, Ders 0016) aldı.
- **PyTorch tuzağı.** `nn.LocalResponseNorm(size, alpha, beta, k)` toplamı *α*/*n* ile çarpar: `b = a (k + (α/n) Σ a^2)^(−β)`. Makaleyi elde etmek için `alpha = n * 1e-4` yaz. Kodun 1. bölümü farkı ölçer.

**(d) Örtüşen havuzlama (overlapping pooling).** Havuz penceresi *z*, adımı *s* olsun. *z* = *s* ise pencereler örtüşmez (LeNet: *z* = *s* = 2). AlexNet *z* = 3, *s* = 2 kullanır: komşu pencereler bir satır/sütun paylaşır. Çıkış boyu formülü aynıdır: 55 → ⌊(55 − 3)/2⌋ + 1 = 27. *z* = *s* = 2 olsaydı ⌊(55 − 2)/2⌋ + 1 = 27; boy değişmez, yalnız her çıkış daha geniş bir bölgenin en büyüğünü alır. Makale top-1/top-5 hatada 0,4 ve 0,3 puan kazanç ve biraz daha az aşırı öğrenme raporlar.

> **Sonuç: AlexNet'in dört yeniliği.** ReLU (doymayan aktivasyon, gradyan çarpanı 1), dropout (fc6 ve fc7 girdisinde, *q* = 0,5), LRN (*k* = 2, *n* = 5, *α* = 10⁻⁴, *β* = 0,75; PyTorch'ta `alpha = 5e-4`), örtüşen havuzlama (*z* = 3, *s* = 2).

#### 6. İki GPU'ya bölme ve büyük ilk çekirdek

**İki GPU.** Makale iki GTX 580 kullandı; her birinin belleği 3 GB'tı. Ağ tek karta sığmadı. Çözüm: her katmanın çekirdeklerinin yarısı bir GPU'da, yarısı öbüründe. GPU'lar yalnız belirli katmanlarda iletişim kurar (Şekil 2):

- conv2, conv4, conv5: her GPU yalnız kendi önceki yarısını görür. Bu, grup sayısı *g* = 2 olan gruplu evrişimdir.
- conv3 ve bütün tam bağlı katmanlar: iki yarıyı da görür (*g* = 1).

Gruplu evrişimde parametre *g* kat azalır (kural 2). conv2 için: tam bağlantıda 256(96·25 + 1) = 614 656; *g* = 2 ile 256(48·25 + 1) = 307 456. Kodun 3. bölümü `groups=2` evrişimin, kanalları ikiye bölüp ayrı evrişim almakla aynı olduğunu doğrular. Gruplu evrişim burada bellek zorunluluğuydu (UDL Böl. 10 Notlar); ResNeXt (Ders 0005) onu bilinçli bir tasarım aracına çevirir.

![AlexNet'in iki GPU'ya bölünmesi](gorsel/k1-sek-02.png)

*Şekil 2. AlexNet'in iki GPU'ya bölünmesi. conv2, conv4 ve conv5 gruplu evrişimdir (g = 2). conv3 ve tam bağlı katmanlar iki GPU'nun çıktısını birlikte alır. İletişim yalnız turuncu geçişlerde olur.*

**Büyük ilk çekirdek: 11×11, adım 4.** İlk katman 224×224'lük girdiyi hızla küçültmelidir; yoksa sonraki katmanların hesabı patlar. conv1'in MAC sayısı (kural 4, 227 girdi):

![Formül: 55^2 \cdot 96 \cdot (3\cdot 11^2) = 3\,025 \cdot 96 \cdot 363 = 105\,415\,200 \approx 105 \text{ M}](gorsel/k1-form-03.png)

Adım 1 olsaydı çıkış 227 − 11 + 1 = 217 olurdu: 217²·96·363 = 1 640 957 472 ≈ 1,64 G. Oran (217/55)² ≈ 15,6. Adım 4 ilk katmanın hesabını yaklaşık 16 kat azaltır. 11×11 pencere adım 4 ile kaydığında komşu pencereler 11 − 4 = 7 piksel örtüşür; hiçbir piksel atlanmaz. Bedeli: ilk katmanda ince ayrıntı kaba örneklenir. Sonraki ağlar (Zeiler-Fergus, VGG) temelde AlexNet'e benzeyen, daha büyük ve daha derin yapılara geçti (UDL Böl. 10 Notlar). İkisi ilk çekirdeği de küçülttü: Zeiler-Fergus 7×7 adım 2, VGG 3×3 adım 1 kullanır.

**224 mü, 227 mi?** Makale girdiyi 224×224×3 ve conv1 çıktısını 55×55 olarak verir. Ama dolgu yoksa ⌊(224 − 11)/4⌋ + 1 = 54'tür; bölme tam bile değildir. 55 için girdi 227 olmalıdır: (227 − 11)/4 + 1 = 55, bölme tam. Uygulamalar ya 227 girdi kullanır ya da 224 girdiye dolgu ekler (torchvision `padding=2`: ⌊(224 + 4 − 11)/4⌋ + 1 = 55). D2L dolgusuz 224 ile 54 bulur (D2L §7.1.2). Kodun 3. bölümü 224 ve 227 durumunu hesaplar; torchvision durumu yukarıdaki elle hesaptır.

> **Sonuç: iki GPU ve ilk çekirdek.** İki GPU'ya bölme = conv2, conv4, conv5'te *g* = 2 gruplu evrişim; bu katmanların parametresi yarıya iner. 11×11 adım 4 ilk katman hesabı adım 1'e göre yaklaşık 16 kat azaltır. 55×55 çıktı 227×227 girdi gerektirir.

#### 7. AlexNet'in veri artırması ve eğitim reçetesi

60 milyon parametre 1,2 milyon görüntüyü kolayca ezberler. Makale iki veri artırma (Aşama 3, Ders 0022) kullanır:

![Türetme kartı: 7. AlexNet'in veri artırması ve eğitim reçetesi](gorsel/k1-tur-03.png)

*Türetme kartı: AlexNet'in veri artırması ve eğitim reçetesi (adımlar numaralı).*

**Eğitim reçetesi.** Makalenin "öğrenme ayrıntıları" bölümüne göre:

- SGD, batch 128, momentum 0,9, ağırlık sönümü 0,0005 (UDL §10.5.1 batch, momentum ve L2 sönümü doğrular).
- Güncelleme kuralı, makalenin yapısıyla (*η*: öğrenme oranı; makale *ε* yazar; `⟨·⟩_(D_t)`: *t*. batch üzerinde ortalama):

![Formül: v_{t} = 0{,}9\,v_{t-1} - 0{,}0005\,\eta\,\theta_{t-1} - \eta\,\left\langle \frac{\partial L}{\partial \theta}\Big|_{\theta_{t-1}} \right\rangle_{D_t}, \qquad \theta_t = \theta_{t-1} + v_t](gorsel/k1-form-04.png)

Sönüm terimi momentum tamponunun içindedir; bu L2 biçimidir (Aşama 3, Ders 0012). Makale küçük sönümün yalnız düzenlileştirici olmadığını, eğitim hatasını da düşürdüğünü not eder.

- İlklendirme: ağırlıklar 𝒩(0, 0,01²). Sapmalar conv2, conv4, conv5 ve gizli tam bağlı katmanlarda 1, diğerlerinde 0. Sapma 1, ReLU'ya başta pozitif girdi verir ve erken öğrenmeyi hızlandırır.
- Öğrenme oranı 0,01 ile başlar. Doğrulama hatası iyileşmeyi bırakınca 10'a bölünür; eğitim boyunca üç kez bölündü. Yaklaşık 90 epoch, iki GTX 580 ile 5-6 gün.

Hesap bütçesi (D2L Denklem 7.1): ileri geçiş yaklaşık 10⁹ MAC, geri geçiş ileri geçişin iki katı, MAC başına 2 FLOP: 10⁹·3·2·1,2×10⁶·90 ≈ 6,5×10¹⁷ FLOP.

> **Sonuç: AlexNet reçetesi.** 256'dan rastgele 224 kırpma + ayna, PCA renk gürültüsü (*σ* = 0,1), 10 yamalı test. SGD + momentum 0,9, batch 128, sönüm 5×10⁻⁴, *η*₀ = 0,01, platoda ÷10 (üç kez), ~90 epoch.

#### 8. VGG: yalnız 3×3 çekirdek ve blok düzeni

Simonyan ve Zisserman (2014) tek bir soruyu sordu: başka her şey sabitken derinlik ne kazandırır? Bunun için tasarımı sabitlediler:

- Her evrişim 3×3, adım 1, dolgu 1. Çıkış boyu *H* + 2 − 3 + 1 = *H*; evrişim boyu korur.
- Örnek seyreltmeyi yalnız 2×2, adım 2 en büyük havuzlama yapar: *H* → *H*/2.
- Kanal sayısı 64'ten başlar, her havuzlamadan sonra ikiye katlanır, 512'de durur.
- Gövdeden sonra AlexNet'in başlığı: 4096, 4096, 1000 (ilk ikisinde dropout).

Böylece mimari bir listeyle tanımlanır. Bir blok "*M* adet 3×3 evrişim + havuzlama"dır; ağ, beş bloğun (*M*, *C*) çiftleridir (D2L §7.2.1). Bu bölümden sonra *C* kanal sayısıdır (Bölüm 3'te sınıf sayısıydı). Makalenin yapılandırmaları:

![Tablo](gorsel/k1-tab-03.png)

Makale A, B, D, E için 133, 133, 138, 144 milyon verir; kodun 5. bölümü dört sayıyı `torchvision` ile birebir eşler. Derinlik 11'den 19'a çıkarken parametre yalnız %8 artar. Neden? Parametrenin çoğu başlıktadır ve başlık değişmez (alt bölüm 10).

**Neden 3×3?** 3×3, sol-sağ ve yukarı-aşağı komşuları yakalayan en küçük simetrik çekirdektir (D2L §7.2.1.1). 1×1 uzamsal bilgi taşımaz; 2×2'nin merkezi yoktur. Büyük alanı görmek için 3×3'ler üst üste konur. Bunun ne kazandırdığı bir sonraki alt bölümün konusudur.

#### 9. Üç 3×3 = bir 7×7: alıcı alan ve parametre (ispat)

**Önerme 1 (alıcı alan).** Adımı 1 olan *M* adet 3×3 evrişimin üst üste konmasıyla bir çıkış pikselinin alıcı alanı (2*M* + 1)×(2*M* + 1)'dir.

**İspat (tümevarım).** Ders 0002'nin yinelemesini kullan: `r_l = r_(l−1) + (k_l − 1) ∏_(i<l) s_i`, *r*₀ = 1.

![Türetme kartı: 9. Üç 3×3 = bir 7×7: alıcı alan ve parametre (ispat)](gorsel/k1-tur-04.png)

*Türetme kartı: Üç 3×3 = bir 7×7: alıcı alan ve parametre (ispat) (adımlar numaralı).*

**Önerme 2 (parametre).** Giriş ve çıkış kanalı *C* olsun, sapmayı ihmal et. *M* adet 3×3: *M*·9*C*². Aynı alanı tek katmanla görmek: (2*M* + 1)²*C*².

- *M* = 2: 18*C*² ile 25*C*². Oran 18/25 = 0,72; %28 tasarruf.
- *M* = 3: 27*C*² ile 49*C*². Oran 27/49 ≈ 0,551; %45 tasarruf.
- Genel: oran 9*M*/(2*M* + 1)². *M* büyüdükçe ≈ 9/(4*M*); sıfıra gider.

Sapmalarla birlikte, *C* = 2 için: bir 5×5 102, iki 3×3 76; bir 7×7 198, üç 3×3 114 parametre (Elle örnek C). *C* = 512 için üç 3×3 = 7 077 888, bir 7×7 = 12 845 056 ağırlık.

![İki 3x3 evrişimin alıcı alanı bir 5x5 ile aynı](gorsel/k1-sek-03.png)

*Şekil 3. Tek boyutta alıcı alan. Solda üstteki turuncu çıkış, 1. katmanda 3 birimi (mavi), girdide 5 birimi (yeşil) görür. Sağda tek 5×5 aynı 5 birimi doğrudan görür. İki boyutta 5×5 bölge iki yolda da aynıdır; sol yol %28 daha az ağırlık ve bir fazla doğrusal olmayan adım kullanır.*

**Aynı alan, aynı fonksiyon değil.** İki yığın aynı pikselleri görür ama aynı fonksiyon ailesini temsil etmez. Bunu iki adımda gösterelim.

![Türetme kartı: 9. Üç 3×3 = bir 7×7: alıcı alan ve parametre (ispat)](gorsel/k1-tur-05.png)

*Türetme kartı: Üç 3×3 = bir 7×7: alıcı alan ve parametre (ispat) (adımlar numaralı).*

VGG makalesi bunu şöyle yorumlar: üç 3×3 yığını, 7×7 çekirdeğe "3×3'lere ayrışma" kısıtı koyan bir düzenlileştirmedir. Aradaki ReLU'lar ise yığını tek bir doğrusal çekirdekten daha ifade gücü yüksek yapar: iki 3×3'te iki, bir 5×5'te bir doğrusal olmayan adım vardır (D2L §7.2.1.1).

**Dolgu kenarda farkı açar.** "Aynı" dolgu ile (her 3×3'e dolgu 1, 5×5'e dolgu 2) iç bölgede iki yol eşittir. En dış 1 piksellik halkada değildir: ikinci 3×3, birinci katmanın sıfır dolgusunu görür; 5×5 ise girdinin gerçek pikselinden hesaplanan değeri kullanır. Kodun 4. bölümü iç bölgede 10⁻¹⁴ mertebesinde, kenar halkasında büyük fark ölçer.

> **Sonuç: 3×3 yığını.** *M* adet 3×3 (adım 1) → alıcı alan (2*M* + 1)². Ağırlık 9*MC*² ile (2*M* + 1)²*C*²: iki 3×3 %28, üç 3×3 %45 daha az. Doğrusal yığın, 5×5/7×7 çekirdeklerin bir alt kümesini üretir; ReLU'lar ifade gücü ekler.

#### 10. VGG-16 parametre sayımı: parametre nerede?

224×224 girdi. Beş havuzlama: 224 → 112 → 56 → 28 → 14 → 7. Kural 2 ile her evrişim *C*ₒᵤₜ(9*C*ᵢₙ + 1):

![Tablo](gorsel/k1-tab-04.png)

Ara sayılar: 9·64 = 576, 9·128 = 1 152, 9·256 = 2 304, 9·512 = 4 608; örneğin 512(4 608 + 1) = 2 359 808. fc6'nın girdisi 512·7·7 = 25 088.

- **Tam bağlı pay:** 123 642 856/138 357 544 = %89,36. Yalnız fc6: %74,27.
- **Hesap tersidir:** torchinfo'ya göre VGG-16 224×224'te 15,48 G MAC yapar (sapma dahil; ResNet makalesi §4.1 15,3 milyar verir); tam bağlı katmanların payı yalnız %0,80'dir. Hesabın çoğu yüksek çözünürlüklü bloklardadır: 224×224'te tek bir 64→64 evrişim 224²·64·576 ≈ 1,85 G MAC yapar.

Ders: model dosyasını küçültmek istiyorsan başlığa bak; hızlandırmak istiyorsan gövdeye bak.

![VGG-16 katman başına parametre sayısı, log ölçek; tam bağlı katmanlar baskın](gorsel/k1-sek-04.png)

*Şekil 4. VGG-16'da katman başına parametre (log ölçek). 13 evrişim 1,8 bin ile 2,4 milyon arasındadır; fc6 tek başına 102,8 milyondur.*

> **Sonuç: VGG-16.** Evrişim 14 714 688, tam bağlı 123 642 856, toplam 138 357 544. Parametrenin %89,4'ü başlıkta, hesabın %99,2'si gövdede.

#### 11. Tam bağlı başlık yerine küresel ortalama havuzlama

Küresel ortalama havuzlama (global average pooling, GAP), her kanalın bütün uzamsal konumlarının ortalamasını alır (Ders 0002):

![Formül: g_c = \frac{1}{HW}\sum_{x=1}^{H}\sum_{y=1}^{W} A_{c,x,y}, \qquad A \in \mathbb{R}^{C\times H\times W} \;\Rightarrow\; g \in \mathbb{R}^{C}](gorsel/k1-form-05.png)

VGG-16'da *A* 512×7×7'dir. GAP'tan sonra tek doğrusal katman 512 → 1000 sınıfa gider. Parametre hesabı:

![Türetme kartı: 11. Tam bağlı başlık yerine küresel ortalama havuzlama](gorsel/k1-tur-06.png)

*Türetme kartı: Tam bağlı başlık yerine küresel ortalama havuzlama (adımlar numaralı).*

İki ek kazanç vardır:

- **Girdi boyundan bağımsızlık.** fc6 tam 25 088 girdi bekler; 320×320 girdi 10×10×512 = 51 200 verir ve katman çalışmaz. GAP her *H*×*W*'yi *C* boyuna indirir. Kod 224 ve 320 girdide (1, 1000) çıktı alır.
- **Konumdan bağımsız skor.** Evrişim ötelemeyle eşdeğişirdir, ortalama konum sırasından bağımsızdır; nesne nerede olursa olsun skor benzer kalır (kenar ve adım etkileri hariç). Tam bağlı başlık her konum için ayrı ağırlık öğrenir (D2L §7.2.2.2).

Bedel: uzamsal düzen bilgisi kaybolur ve başlığın kapasitesi düşer. Network in Network bu fikri yaygınlaştırdı; ResNet ve sonraki omurgalar GAP başlığı kullanır (D2L §7.2.2). D2L §7.2.2.4 aynı VGG gövdesinde başlığı GAP ile değiştirip doğruluğu karşılaştırır.

> **Sonuç: GAP başlığı.** VGG-16 + GAP + 512→1000: 15 227 688 parametre (%89 azalma). Her girdi boyunu kabul eder. torchvision'daki `AdaptiveAvgPool2d((7, 7))` GAP değildir: yalnız boyu 7×7'ye sabitler, başlık yine 25 088 girdilidir.

#### 12. VGG'ye BatchNorm eklemek

VGG 2014'te BatchNorm'suz eğitildi. Makale derin yapılandırmaları doğrudan rastgele ilklendirmeyle başlatmadı: önce sığ A ağı eğitildi, sonra derin ağların ilk dört evrişimi ve son üç tam bağlı katmanı A'dan kopyalandı. Makale sonradan Glorot ilklendirmesiyle (Aşama 3, Ders 0015) ön eğitimsiz başlatmanın da mümkün olduğunu not eder. Derin düz ağı başlatmak zordu.

BatchNorm (Aşama 3, Ders 0016) her evrişimden sonra, ReLU'dan önce eklenir: evrişim → BN → ReLU. `torchvision.models.vgg16_bn` bu düzendir.

- **Parametre maliyeti.** Her BN kanal başına *γ* ve *β* ekler: 2*C*. VGG-11'de 2(64 + 128 + 2·256 + 4·512) = 2·2 752 = 5 504. CIFAR VGG-11'de 9 225 610 → 9 231 114. Hareketli ortalama ve varyans tampondur, parametre sayılmaz.
- **Sapma gereksizleşir.** BN ortalamayı çıkarır; evrişimin sapması *b* ortalamaya eklenir ve geri çıkarılır. *β* aynı işi yapar. torchvision sapmayı yine de tutar; ResNet `bias=False` kullanır.
- **Eğitime etkisi.** UDL Böl. 11 Notlar'a göre Santurkar ve ark. VGG'de BN'nin gradyan yönünde kaybın ve gradyanın değişimini azalttığını gösterdi: kayıp yüzeyi daha düzgündür; bu yüzden daha büyük öğrenme oranı kullanılabilir. Aynı çalışma "iç kovaryans kayması" açıklamasını zayıflattı.

Bizim deneyimiz (kodun 6. bölümü): CIFAR-10'un sabit 10 000 örneklik alt kümesi, VGG-11 gövdesi, 10 epoch, SGD momentum 0,9, sönüm 5×10⁻⁴, bir-döngü (one-cycle) çizelge, AMP. BN'li ve BN'siz ağ üç tepe öğrenme oranında (0,01, 0,05, 0,2) eğitildi. Sonuç (10. epoch, test top-1 hata): BN'siz ağ 0,01'de %48,30, 0,05'te %43,23, 0,2'de %90,00. BN'li ağ 0,01'de %29,49, 0,05'te %26,88, 0,2'de %34,64. Okuma:

- **Her öğrenme oranında BN'li ağ daha iyidir.** En iyi BN'li koşu (%26,88) en iyi BN'siz koşudan (%43,23) 16 puan iyidir.
- **BN'siz ağ başta öğrenmez.** İlk epoch kaybı 2,27-2,31'dir; rastgele tahminin kaybı ln 10 = 2,3026'dır. BN'li ağ ilk epoch'ta 0,01 ile 1,98'e iner.
- **0,2'de BN'siz ağ tamamen takılır.** Kayıp 10 epoch boyunca ln 10 çevresinde (2,28-2,31) kalır; 10. epoch'ta test top-1 hata 0,9, test top-5 hata tam 0,5'tir. Neden tam 0,5? Ağ her görüntüye aynı sıralamayı verir; test kümesinde her sınıftan 1000 örnek vardır; sabit ilk beş, örneklerin tam yarısını kapsar. BN'li ağ aynı oranda öğrenir (%34,64): BN kullanılabilir öğrenme oranı aralığını genişletir.
- **Maliyet.** BN'li koşu 16,1-17,3 s, BN'siz 7,7-10,0 s sürdü (ilk koşu ısınma dahil). Tepe GPU belleği 0,61 GB.

Sınır: tek tohum, 10 000 örnek, 10 epoch. Buradaki farklar büyüktür; birkaç puanlık farkları yorumlamak için birden çok tohum gerekir.

![BN'li ve BN'siz VGG-11 için epoch başına eğitim kaybı ve test top-1 hata](gorsel/k1-sek-05.png)

*Şekil 5. CIFAR-10 alt kümesinde VGG-11. Solda eğitim kaybı (noktalı yatay çizgi ln 10, rastgele tahmin), sağda test top-1 hata. Renk öğrenme oranıdır; düz çizgi BN'li, kesikli çizgi BN'siz ağdır.*

> **Sonuç: VGG + BN.** Düzen evrişim → BN → ReLU; parametre artışı ihmal edilir (VGG-11'de 5 504). BN kayıp yüzeyini düzgünleştirir ve daha büyük öğrenme oranına izin verir. Deneyde 0,2'de BN'siz ağ hiç öğrenmedi, BN'li ağ öğrendi.

#### 13. Derinleştikçe eğitim hatasının artması (degradation)

AlexNet'ten (8 katman) VGG'ye (19 katman) derinlik arttı ve hata düştü. Doğal soru: katman eklemeye devam edersek? He ve ark. (ResNet, 1512.03385, §1 ve Şekil 1) BN'li düz ağları CIFAR-10'da 20 ve 56 katmanla eğitti. 56 katmanlı ağın *eğitim* hatası da test hatası da 20 katmanlınınkinden yüksekti. ImageNet'te düz-34'ün doğrulama top-1 hatası %28,54, düz-18'inki %27,94'tür (1512.03385, Tablo 2). UDL §11.1.1 aynı gözlemi verir.

**Bu aşırı öğrenme değildir.** Aşırı öğrenmede eğitim hatası düşük, test hatası yüksektir (Aşama 3, Ders 0020). Burada eğitim hatası yüksektir. Sorun genelleme değil, eniyilemedir.

**Yapı argümanı.** Derin modelin en az sığ model kadar iyi bir çözümü *vardır*:

![Türetme kartı: 13. Derinleştikçe eğitim hatasının artması (degradation)](gorsel/k1-tur-07.png)

*Türetme kartı: Derinleştikçe eğitim hatasının artması (degradation) (adımlar numaralı).*

Not: birim dönüşüm ReLU'lu düz bir katmanla da kurulabilir. Girdi ReLU çıktısı olduğu için negatif değildir; ağırlık birim matris, sapma 0 ise ReLU(*Ix*) = *x*. BN'li katmanda *γ* ve *β*, BN'yi (çıkarımda) birime çevirecek biçimde seçilir: *γ* = √(*σ*² + *ε*), *β* = *μ*. Yani kapasite gerçekten yeterlidir.

**Kaybolan gradyan da değildir.** Ağlar BN ile eğitildi; makale ileri sinyallerin sıfırdan farklı varyansta, geri gradyanların sağlıklı normda olduğunu doğruladı (1512.03385 §4.1). Makalenin tahmini: derin düz ağın yakınsama hızı üstel olarak düşük olabilir. Üç kat uzun eğitimde de bozulma sürdü (§4.1, dipnot 3). UDL §11.1.1 olası bir açıklama olarak, ilklendirmeden sonra erken katmanlardaki gradyanların parametre değişimiyle öngörülemez biçimde değişmesini (parçalanmış gradyanlar, shattered gradients) tartışır.

**Bizim deneyimiz** (kodun 7. bölümü): ResNet makalesinin CIFAR düz ağı, 6*n* + 2 katman, *n* = 3, 5, 9 (20, 32, 56 katman), BN'li, artık bağlantısız; aynı 10 000 örnek, 10 epoch, tepe öğrenme oranı 0,05. 10. epoch sonunda eğitim top-1 hata: düz-20 %39,07, düz-32 %51,07, düz-56 %68,21. Test hata: %43,17, %53,93, %68,31. Parametre: 269 722, 464 154, 853 018. Derin ağın parametresi üç kat fazladır ama eğitim hatası her epoch'ta daha yüksektir (Şekil 6). Eğitim ve test eğrileri neredeyse üst üstedir: aşırı öğrenme yoktur.

Dikkat: bu kısa bir eğitimdir. 10 epoch'taki farkın bir kısmı derin ağın daha yavaş yakınsamasıdır. ResNet makalesi farkın tam eğitimde de, üç kat uzun eğitimde de sürdüğünü raporlar (1512.03385 §4.1, dipnot 3). Deneyimiz yön olarak makaleyle uyumludur; büyüklük olarak karşılaştırılamaz.

![BN'li düz ağlar 20, 32, 56 katman; epoch başına eğitim ve test top-1 hata](gorsel/k1-sek-06.png)

*Şekil 6. BN'li düz ağlarda derinlik. Düz çizgi eğitim hatası (artırmasız eğitim alt kümesinde ölçülür), kesikli çizgi test hatası.*

**ResNet'e geçiş.** Yapı argümanı bir çözüm önerir. Eklenen katmanların birim dönüşümü öğrenmesi zorsa, birimi mimariye yaz: blok *H*(*x*) yerine *F*(*x*) = *H*(*x*) − *x* öğrensin, çıktı *F*(*x*) + *x* olsun. *F* = 0 ağırlıkları birim dönüşümü hemen verir. Bu artık bağlantıdır (Aşama 3, Ders 0018). Ders 0005, ResNet'in bu fikirle 18 ve 34 katmanlı ağda sonucu nasıl tersine çevirdiğini anlatır.

> **Sonuç: derinlik bozulması.** BN'li düz ağda derinlik belli bir noktadan sonra eğitim hatasını artırır. Bu aşırı öğrenme değil, eniyileme sorunudur: derin ağın sığ ağ kadar iyi bir çözümü vardır ama bulunamaz. Artık bağlantı (Ders 0005) birim dönüşümü kolaylaştırarak sorunu çözer.

### Elle örnek: küçük sayılarla üç hesap

#### A. Top-k hata

3 örnek, 5 sınıf. Skorlar ve gerçek etiketler:

![Tablo](gorsel/k1-tab-05.png)

Kural: *y*'nin sırası *r* ise, *k* ≥ *r* için örnek doğru, *k* < *r* için hatalıdır.

- Top-1: örnek 1 doğru (*r* = 1); örnek 2 (*r* = 2) ve 3 (*r* = 4) hatalı. *E*₁ = 2/3 = 0,6667.
- Top-2: örnek 1 ve 2 doğru; örnek 3 hatalı. *E*₂ = 1/3 = 0,3333.
- Top-3: örnek 3'ün sırası 4; hâlâ hatalı. *E*₃ = 1/3 = 0,3333.
- Top-4: hepsi doğru. *E*₄ = 0.

*E*₁ ≥ *E*₂ ≥ *E*₃ ≥ *E*₄: ispatla uyumlu. *E*₂ = *E*₃: *k* artınca hata her zaman düşmez; yalnız artmaz.

#### B. LRN tek pikselde

5 kanal, bir konum: *a* = (1, 2, 3, 0, 2). Elle kolay olsun diye *n* = 3, *k* = 1, *α* = 0,1, *β* = 1. Pencere *i* − 1 ile *i* + 1 arasıdır (*n*/2 = 1); kenarda kırpılır.

![Tablo](gorsel/k1-tab-06.png)

Gözlem: kanal 2 (*a* = 3) en güçlüdür ama komşuları da güçlü olduğu için 3 → 1,30'a iner. Kanal 4 (*a* = 2) komşusu zayıf olduğu için 2 → 1,43'te kalır ve kanal 2'yi geçer. PyTorch'ta aynı sonuç için `alpha = 3 * 0.1` gerekir; `alpha = 0.1` yazarsan en büyük fark 0,79 olur (kod çıktısı).

#### C. Yığın parametreleri, *C* = 2

- Bir 5×5: ağırlık 2·2·25 = 100, sapma 2. Toplam 102.
- İki 3×3: her biri 2·2·9 + 2 = 38. Toplam 76.
- Bir 7×7: 2·2·49 + 2 = 198.
- Üç 3×3: 3·38 = 114.

Ağırlık oranları sapmasız formülle aynı: 72/100 = 0,72 ve 108/196 ≈ 0,551. Kodun 1. bölümü 102, 76, 198, 114 sayılarını verir.

### Kod: sıfırdan

Dosya: `asama-5/kod/0004_lenet_alexnet_vgg.py`. LeNet-5, iki GPU'lu AlexNet ve VGG ailesi yapılandırma listesinden sıfırdan kurulur. Şekil ve parametre tabloları `torchinfo` 1.8.0 (bu ders için ortama `pip install torchinfo` ile kuruldu) ve `torchvision.models` ile karşılaştırılır. 6. ve 7. bölüm GPU'da eğitim yapar; betik `araclar/gpu_calistir.py` sarmalayıcısıyla çalıştırıldı (PyTorch 2.15, torchvision 0.29, RTX 5070 Ti). CIFAR-10 `torchvision.datasets.CIFAR10` ile `asama-5/veri/` altına indirildi.

Kodun ana parçaları:

- `sekil_tablosu`: her yaprak modüle ileri kanca (forward hook) takar; çıkış şeklini ve parametre sayısını toplar. Bu bizim "elle" tablomuzdur.
- `torchinfo_tablosu`: `torchinfo.summary` çıktısından yaprak katmanları alır. İki tablo eşitse kendi sayımımız doğrudur. torchinfo modeli hedef aygıta taşıdığı için `device="cpu"` verilir.
- `lrn_makale`: LRN formülünün döngülü hâli; `nn.LocalResponseNorm` ile karşılaştırılır.
- `AlexNet2012`: iki GPU'yu `groups=2` ile modeller.
- `alici_alan_olc`: ağırlıkları 1 olan yığında orta çıkış pikselinin girdi gradyanını alır; sıfırdan farklı bölgenin boyu alıcı alandır.
- `vgg_govde`: yapılandırma listesinden (sayı = 3×3 evrişim, "M" = havuzlama) gövde kurar. VGG'nin "mimari = liste" fikrinin kendisi.
- `artir`: GPU'da rastgele kırpma (4 dolgu) ve yatay çevirme; gelişmiş indekslemeyle döngüsüz.
- `egit`: SGD + momentum, bir-döngü çizelge, AMP (`GradScaler`); her epoch sonunda eğitim ve test top-1/top-5 hatası.

```
"""Ders 0004 — LeNet, AlexNet ve VGG.

Bölümler:
  1. Elle örnek: top-k hata, yerel yanıt normalizasyonu (LRN), 3x3 yığını parametresi
  2. LeNet-5 sıfırdan: şekil ve parametre tablosu, torchinfo ile karşılaştırma;
     1998 özgün sürümünün parametre sayımı (seyrek C3 tablosu)
  3. AlexNet (iki GPU biçimi: gruplu evrişim + LRN) sıfırdan: şekil, parametre,
     224/227 girdi tutarsızlığı, torchvision AlexNet ile fark
  4. Alıcı alan: iki ve üç 3x3 = bir 5x5 ve bir 7x7 (girdi gradyanıyla ölçüm)
  5. VGG sıfırdan (yapılandırma listesinden): VGG-11/16 ve BN'li sürümler
     torchvision ile; VGG-16 katman tablosu, tam bağlı pay, GAP başlığı kazancı (PNG)
  6. CIFAR-10 küçük VGG-11: torchinfo tablosu; 10 bin örnekte BN'li ve BN'siz
     kısa eğitim, üç öğrenme oranı (GPU, AMP) (PNG)
  7. Derinlik bozulması: BN'li düz ağlar 20 / 32 / 56 katman, eğitim hatası (PNG)
GPU bölümü gpu_calistir.py sarmalayıcısıyla çalıştırılır. Tohum sabit.
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                          # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchinfo
import torchvision
from torchinfo import summary

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri"
torch.manual_seed(0)
np.set_printoptions(precision=4, suppress=True)
import sys
sys.stdout.reconfigure(encoding="utf-8")
print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, torchinfo {torchinfo.__version__}")


def cikis_boyu(H, k, s=1, p=0):
    """Ders 0001 formülü (genişletme 1): floor((H + 2p - k) / s) + 1."""
    return (H + 2 * p - k) // s + 1


def param_say(model):
    return sum(p.numel() for p in model.parameters())


def sekil_tablosu(model, x):
    """Her yaprak modülün çıkış şeklini ve parametre sayısını kancayla (hook) topla."""
    satirlar, kancalar = [], []
    for ad, m in model.named_modules():
        if len(list(m.children())) == 0:                  # yalnız yaprak modüller
            def kanca(mod, girdi, cikti, ad=ad):
                satirlar.append((ad, type(mod).__name__, tuple(cikti.shape),
                                 sum(p.numel() for p in mod.parameters())))
            kancalar.append(m.register_forward_hook(kanca))
    with torch.no_grad():
        model(x)
    for k in kancalar:
        k.remove()
    return satirlar


def torchinfo_tablosu(model, girdi_boyu):
    """torchinfo'nun yaprak katman satırları: (sınıf, çıkış şekli, parametre)."""
    s = summary(model, input_size=girdi_boyu, verbose=0, device="cpu")
    satir = [(l.class_name, tuple(l.output_size), l.num_params)
             for l in s.summary_list if l.is_leaf_layer]
    return satir, s


# ===================================================================== 1
print("\n=== 1. Elle örnek ===")
# 1a. top-k hata: 3 örnek, 5 sınıf
skor = torch.tensor([[2.0, 1.0, 0.5, 0.1, -1.0],
                     [0.3, 2.2, 1.9, 0.0, 0.4],
                     [1.5, 0.2, 0.1, 1.7, 1.6]])
y = torch.tensor([0, 2, 1])


def topk_hata(skor, y, k):
    """Gerçek etiket en yüksek k skor arasında DEĞİLSE hata: ortalama 1[y not in topk]."""
    enust = skor.topk(k, dim=1).indices                   # (N, k)
    dogru = (enust == y[:, None]).any(dim=1)
    return 1.0 - dogru.float().mean().item()


for k in (1, 2, 3, 4):
    print(f"top-{k} hata = {topk_hata(skor, y, k):.4f}")
sira = (skor > skor.gather(1, y[:, None])).sum(1) + 1    # gerçek sınıfın sırası (1 = en üst)
print("gerçek sınıfın sırası:", sira.tolist())

# 1b. LRN: bir piksel, 5 kanal. Makale formülü: b_i = a_i / (k + alpha * sum_j a_j^2)^beta
a = torch.tensor([1.0, 2.0, 3.0, 0.0, 2.0])


def lrn_makale(a, n, k, alpha, beta):
    """AlexNet §3.3: toplam i-n/2 ile i+n/2 arasındaki komşu kanallar üzerinde (n tek)."""
    N, b = a.shape[0], torch.empty_like(a)
    for i in range(N):
        j0, j1 = max(0, i - n // 2), min(N - 1, i + n // 2)
        b[i] = a[i] / (k + alpha * (a[j0:j1 + 1] ** 2).sum()) ** beta
    return b


b_el = lrn_makale(a, n=3, k=1.0, alpha=0.1, beta=1.0)
print("LRN elle (n=3, k=1, alpha=0.1, beta=1):", b_el.numpy())
# PyTorch LocalResponseNorm alpha'yı n'ye böler: alpha_torch = n * alpha_makale
lrn_t = nn.LocalResponseNorm(size=3, alpha=3 * 0.1, beta=1.0, k=1.0)
b_t = lrn_t(a.view(1, 5, 1, 1)).view(-1)
print(f"PyTorch LRN (alpha=n*0.1) en büyük fark = {(b_t - b_el).abs().max().item():.2e}  (eşik 1e-6)")
b_yanlis = nn.LocalResponseNorm(size=3, alpha=0.1, beta=1.0, k=1.0)(a.view(1, 5, 1, 1)).view(-1)
print(f"PyTorch LRN (alpha=0.1, n'ye bölünmüş) en büyük fark = {(b_yanlis - b_el).abs().max().item():.4f}")
# AlexNet değerleri, rastgele 96 kanal
ar = torch.randn(2, 96, 7, 7, dtype=torch.float64)
ref = torch.stack([torch.stack([torch.stack([
    lrn_makale(ar[n, :, i, j], 5, 2.0, 1e-4, 0.75) for j in range(7)], -1)
    for i in range(7)], -2) for n in range(2)])
alx = nn.LocalResponseNorm(5, alpha=5 * 1e-4, beta=0.75, k=2.0)(ar)
print(f"AlexNet LRN (n=5,k=2,alpha=1e-4,beta=0.75) PyTorch fark = {(alx - ref).abs().max().item():.2e}")

# 1c. C = 2 kanal için yığın parametreleri
C = 2
for ad, katmanlar in [("bir 5x5", [5]), ("iki 3x3", [3, 3]), ("bir 7x7", [7]), ("üç 3x3", [3, 3, 3])]:
    m = nn.Sequential(*[nn.Conv2d(C, C, k, padding=k // 2) for k in katmanlar])
    print(f"C=2, {ad}: {param_say(m)} parametre")

# ===================================================================== 2
print("\n=== 2. LeNet-5 ===")


class LeNet5(nn.Module):
    """LeNet-5'in bugünkü yaygın biçimi: 32x32 girdi, tanh, ortalama havuzlama,
    tam bağlı C3, C5 5x5 evrişim (çıkışı 1x1), F6 84, çıkış 10 (RBF yerine doğrusal)."""
    def __init__(self, sinif=10):
        super().__init__()
        self.c1 = nn.Conv2d(1, 6, 5)          # 32 -> 28
        self.s2 = nn.AvgPool2d(2)             # 28 -> 14
        self.c3 = nn.Conv2d(6, 16, 5)         # 14 -> 10
        self.s4 = nn.AvgPool2d(2)             # 10 -> 5
        self.c5 = nn.Conv2d(16, 120, 5)       # 5 -> 1
        self.f6 = nn.Linear(120, 84)
        self.cikis = nn.Linear(84, sinif)

    def forward(self, x):
        x = self.s2(torch.tanh(self.c1(x)))
        x = self.s4(torch.tanh(self.c3(x)))
        x = torch.tanh(self.c5(x)).flatten(1)  # (N, 120, 1, 1) -> (N, 120)
        x = torch.tanh(self.f6(x))
        return self.cikis(x)


lenet = LeNet5()
x = torch.randn(1, 1, 32, 32)
el = sekil_tablosu(lenet, x)
ti, s_lenet = torchinfo_tablosu(lenet, (1, 1, 32, 32))
print(f"{'katman':8s} {'tür':10s} {'çıkış (kanca)':18s} {'param':>7s} | torchinfo çıkış, param")
for (ad, tur, sek, p), (tur2, sek2, p2) in zip(el, ti):
    print(f"{ad:8s} {tur:10s} {str(sek):18s} {p:7d} | {sek2}, {p2}")
print("kanca ve torchinfo tabloları aynı:", [(t, s, p) for _, t, s, p in el] == ti)
print(f"toplam parametre: kendi {param_say(lenet)}, torchinfo {s_lenet.total_params}")
print(f"torchinfo çarpma-toplama (MAC, sapma dahil): {s_lenet.total_mult_adds}")
# Elle şekil zinciri
H = 32
for ad, k, s in [("C1", 5, 1), ("S2", 2, 2), ("C3", 5, 1), ("S4", 2, 2), ("C5", 5, 1)]:
    H2 = cikis_boyu(H, k, s)
    print(f"  {ad}: floor(({H} - {k})/{s}) + 1 = {H2}")
    H = H2

# Özgün 1998 LeNet-5: C3 seyrek bağlantı tablosu (LeCun ve ark. 1998, Tablo I)
tablo = [[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 0], [5, 0, 1],
         [0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 0], [4, 5, 0, 1], [5, 0, 1, 2],
         [0, 1, 3, 4], [1, 2, 4, 5], [0, 2, 3, 5],
         [0, 1, 2, 3, 4, 5]]
c3_ozgun = sum(len(t) * 25 + 1 for t in tablo)
ozgun = {"C1": 6 * 25 + 6, "S2": 6 * 2, "C3": c3_ozgun, "S4": 16 * 2,
         "C5": 120 * (16 * 25 + 1), "F6": 84 * (120 + 1), "RBF çıkış": 10 * 84}
for ad, p in ozgun.items():
    print(f"  özgün {ad:10s}: {p}")
print(f"özgün LeNet-5 toplam eğitilebilir parametre: {sum(ozgun.values())}")
print(f"fark (modern - özgün) = {param_say(lenet) - sum(ozgun.values())}"
      f"  = C3 {6 * 16 * 25 + 16 - c3_ozgun} - S2/S4 {12 + 32} + çıkış sapması 10")

# ===================================================================== 3
print("\n=== 3. AlexNet (iki GPU biçimi) ===")


class AlexNet2012(nn.Module):
    """Krizhevsky ve ark. 2012, Şekil 2. İki GPU'ya bölme groups=2 ile modellenir:
    conv2, conv4, conv5 yalnız aynı GPU'daki yarım kanalları görür; conv3 ve FC'ler iki yarıyı da görür."""
    def __init__(self, sinif=1000):
        super().__init__()
        lrn = lambda: nn.LocalResponseNorm(5, alpha=5 * 1e-4, beta=0.75, k=2.0)
        self.ozellik = nn.Sequential(
            nn.Conv2d(3, 96, 11, stride=4), nn.ReLU(), lrn(), nn.MaxPool2d(3, 2),
            nn.Conv2d(96, 256, 5, padding=2, groups=2), nn.ReLU(), lrn(), nn.MaxPool2d(3, 2),
            nn.Conv2d(256, 384, 3, padding=1), nn.ReLU(),
            nn.Conv2d(384, 384, 3, padding=1, groups=2), nn.ReLU(),
            nn.Conv2d(384, 256, 3, padding=1, groups=2), nn.ReLU(), nn.MaxPool2d(3, 2))
        self.sinifla = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(256 * 6 * 6, 4096), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(4096, 4096), nn.ReLU(),
            nn.Linear(4096, sinif))

    def forward(self, x):
        return self.sinifla(self.ozellik(x).flatten(1))


alex = AlexNet2012()
for ad, m in alex.named_modules():
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        print(f"  {ad:12s} {str(tuple(m.weight.shape)):22s} param {sum(p.numel() for p in m.parameters()):>10,d}")
print(f"AlexNet (2012, iki GPU) toplam parametre: {param_say(alex):,d}")
conv_p = sum(p.numel() for p in alex.ozellik.parameters())
print(f"  evrişim payı {conv_p:,d} ({100 * conv_p / param_say(alex):.1f}%), "
      f"tam bağlı payı {param_say(alex) - conv_p:,d} ({100 * (1 - conv_p / param_say(alex)):.1f}%)")
for H0 in (224, 227):
    H1 = cikis_boyu(H0, 11, 4)
    print(f"  girdi {H0}: conv1 çıkışı floor(({H0}-11)/4)+1 = {H1}"
          f"  (tam bölünme: {(H0 - 11) % 4 == 0})")
el = sekil_tablosu(alex.eval(), torch.randn(1, 3, 227, 227))
print("  227 girdide şekiller:", [s for _, t, s, _ in el if t in ("Conv2d", "MaxPool2d")])
_, s_alex = torchinfo_tablosu(alex, (1, 3, 227, 227))
print(f"  torchinfo: param {s_alex.total_params:,d}, MAC {s_alex.total_mult_adds / 1e6:.1f} M")
tv_alex = torchvision.models.alexnet(weights=None)
print(f"torchvision AlexNet (tek GPU, 64-192-384-256-256 kanal, LRN yok): {param_say(tv_alex):,d}")
# Gruplu evrişim = iki yarının ayrı evrişimi (iki GPU)
g = alex.ozellik[4]
xg = torch.randn(1, 96, 27, 27)
y_grup = g(xg)
y_iki = torch.cat([F.conv2d(xg[:, :48], g.weight[:128], g.bias[:128], padding=2),
                   F.conv2d(xg[:, 48:], g.weight[128:], g.bias[128:], padding=2)], 1)
print(f"  conv2 groups=2 ile iki ayrı GPU yarısı farkı: {(y_grup - y_iki).abs().max().item():.2e}")
print(f"  conv2 tam bağlı olsaydı: {256 * 96 * 25 + 256:,d} parametre (gruplu: {param_say(g):,d})")

# ===================================================================== 4
print("\n=== 4. Alıcı alan: 3x3 yığını ===")


def alici_alan_olc(katmanlar, H=21):
    """Çıkışın orta pikselinin girdi gradyanı sıfırdan farklı olan bölgenin boyu."""
    torch.manual_seed(0)
    m = nn.Sequential(*[nn.Conv2d(1, 1, k, padding=k // 2, bias=False) for k in katmanlar]).double()
    for c in m:
        nn.init.constant_(c.weight, 1.0)              # pozitif ağırlık: sıfırlanma olmaz
    x = torch.zeros(1, 1, H, H, dtype=torch.float64, requires_grad=True)
    m(x)[0, 0, H // 2, H // 2].backward()
    nz = (x.grad[0, 0] != 0)
    return int(nz.any(1).sum()), int(nz.any(0).sum())


def alici_alan_formul(katmanlar):
    r = 1
    for k in katmanlar:                               # adım 1: r_l = r_{l-1} + (k_l - 1)
        r += k - 1
    return r


for katmanlar in ([3], [3, 3], [5], [3, 3, 3], [7]):
    print(f"  {katmanlar}: ölçülen {alici_alan_olc(katmanlar)}, formül {alici_alan_formul(katmanlar)}")
# İki doğrusal 3x3 (ReLU yok, sapma yok) = tek 5x5; birleşik çekirdek w[t] = sum_{u+v=t} w2[v] w1[u]
torch.manual_seed(0)
Ci, Cm, Co = 3, 4, 2
w1 = torch.randn(Cm, Ci, 3, 3, dtype=torch.float64)
w2 = torch.randn(Co, Cm, 3, 3, dtype=torch.float64)
w5 = torch.zeros(Co, Ci, 5, 5, dtype=torch.float64)
for u1 in range(3):
    for v1 in range(3):
        for u2 in range(3):
            for v2 in range(3):
                w5[:, :, u1 + u2, v1 + v2] += w2[:, :, u2, v2] @ w1[:, :, u1, v1]   # (Co,Cm)@(Cm,Ci)
xk = torch.randn(1, Ci, 12, 12, dtype=torch.float64)
iki = F.conv2d(F.conv2d(xk, w1), w2)                   # dolgusuz: 12 -> 10 -> 8
tek = F.conv2d(xk, w5)                                 # dolgusuz: 12 -> 8
print(f"  iki doğrusal 3x3 = tek 5x5 (dolgusuz) en büyük fark: {(iki - tek).abs().max().item():.2e}")
iki_p = F.conv2d(F.conv2d(xk, w1, padding=1), w2, padding=1)
tek_p = F.conv2d(xk, w5, padding=2)
fark = (iki_p - tek_p).abs()[0].amax(0)
print(f"  dolgu 1+1 ile 2: iç 10x10 fark {fark[1:-1, 1:-1].max().item():.2e}, kenar halkası fark {fark.max().item():.3f}")
for C in (64, 256, 512):
    print(f"  C={C}: iki 3x3 {2 * 9 * C * C:,d} / bir 5x5 {25 * C * C:,d} = {18 / 25:.2f};"
          f" üç 3x3 {27 * C * C:,d} / bir 7x7 {49 * C * C:,d} = {27 / 49:.4f}")

# ===================================================================== 5
print("\n=== 5. VGG ===")
YAPI = {
    "vgg11": [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "vgg13": [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "vgg16": [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"],
    "vgg19": [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M",
              512, 512, 512, 512, "M", 512, 512, 512, 512, "M"],
}


def vgg_govde(yapi, bn=False, c_in=3):
    """Yapılandırma listesinden VGG gövdesi: sayı = 3x3 evrişim (dolgu 1), "M" = 2x2 en büyük havuzlama."""
    katman = []
    for v in yapi:
        if v == "M":
            katman.append(nn.MaxPool2d(2, 2))
        else:
            katman.append(nn.Conv2d(c_in, v, 3, padding=1))
            if bn:
                katman.append(nn.BatchNorm2d(v))
            katman.append(nn.ReLU(inplace=True))
            c_in = v
    return nn.Sequential(*katman)


class VGG(nn.Module):
    """ImageNet VGG: gövde + 7x7 uyarlamalı havuzlama + 25088-4096-4096-1000 başlık.
    gap=True: başlık küresel ortalama havuzlama + tek doğrusal katman (512 -> sınıf)."""
    def __init__(self, yapi, bn=False, sinif=1000, gap=False):
        super().__init__()
        self.features = vgg_govde(yapi, bn)
        if gap:
            self.avgpool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Sequential(nn.Linear(512, sinif))
        else:
            self.avgpool = nn.AdaptiveAvgPool2d(7)
            self.classifier = nn.Sequential(
                nn.Linear(512 * 7 * 7, 4096), nn.ReLU(True), nn.Dropout(0.5),
                nn.Linear(4096, 4096), nn.ReLU(True), nn.Dropout(0.5),
                nn.Linear(4096, sinif))

    def forward(self, x):
        return self.classifier(self.avgpool(self.features(x)).flatten(1))


for ad in ("vgg11", "vgg13", "vgg16", "vgg19"):
    for bn in (False, True):
        biz = VGG(YAPI[ad], bn)
        tv = getattr(torchvision.models, ad + ("_bn" if bn else ""))(weights=None)
        ayni_sekil = [tuple(p.shape) for p in biz.parameters()] == [tuple(p.shape) for p in tv.parameters()]
        print(f"  {ad + ('_bn' if bn else ''):9s} kendi {param_say(biz):>12,d}  torchvision {param_say(tv):>12,d}"
              f"  eşit {param_say(biz) == param_say(tv)}  tensör şekilleri aynı {ayni_sekil}")

v16 = VGG(YAPI["vgg16"])
print("VGG-16 katman katman (224x224 girdi):")
H, satirlar = 224, []
for ad, m in v16.features.named_children():
    if isinstance(m, nn.Conv2d):
        p = sum(q.numel() for q in m.parameters())
        satirlar.append((f"conv {m.in_channels}->{m.out_channels}", H, p))
        print(f"  {ad:3s} conv3x3 {m.in_channels:3d}->{m.out_channels:3d}  {H:3d}x{H:<3d}"
              f"  9*{m.in_channels}*{m.out_channels}+{m.out_channels} = {p:>10,d}")
    elif isinstance(m, nn.MaxPool2d):
        H //= 2
for i, m in enumerate([l for l in v16.classifier if isinstance(l, nn.Linear)]):
    p = sum(q.numel() for q in m.parameters())
    satirlar.append((f"fc{6 + i}", 1, p))
    print(f"  fc{6 + i} {m.in_features}->{m.out_features}  {m.in_features}*{m.out_features}+{m.out_features} = {p:>12,d}")
conv16 = sum(q.numel() for q in v16.features.parameters())
fc16 = sum(q.numel() for q in v16.classifier.parameters())
print(f"VGG-16 evrişim {conv16:,d}, tam bağlı {fc16:,d}, toplam {conv16 + fc16:,d}")
print(f"  tam bağlı payı = {100 * fc16 / (conv16 + fc16):.2f}%; yalnız fc6 payı = "
      f"{100 * satirlar[13][2] / (conv16 + fc16):.2f}%")
_, s16 = torchinfo_tablosu(v16, (1, 3, 224, 224))
print(f"  torchinfo VGG-16: param {s16.total_params:,d}, MAC {s16.total_mult_adds / 1e9:.2f} G")
fc_mac = sum(l.macs for l in s16.summary_list if l.class_name == "Linear")
print(f"  tam bağlı MAC payı: {100 * fc_mac / s16.total_mult_adds:.2f}%")
v16gap = VGG(YAPI["vgg16"], gap=True)
print(f"VGG-16 + GAP başlığı: {param_say(v16gap):,d} parametre; "
      f"kazanç {param_say(v16) - param_say(v16gap):,d} ({100 * (1 - param_say(v16gap) / param_say(v16)):.2f}% azalma)")
for H0 in (224, 320):                                 # GAP başlığı her girdi boyunu kabul eder
    with torch.no_grad():
        print(f"  GAP başlıklı VGG-16, girdi {H0}: çıkış {tuple(v16gap(torch.randn(1, 3, H0, H0)).shape)}")

# Şekil: VGG-16 katman başına parametre (log ölçek)
fig, ax = plt.subplots(figsize=(8, 3.6))
renk = ["#1f5fbf" if s[0].startswith("conv") else "#c2571a" for s in satirlar]
ax.bar(range(len(satirlar)), [s[2] for s in satirlar], color=renk)
ax.set_yscale("log")
ax.set_xticks(range(len(satirlar)))
ax.set_xticklabels([f"c{i + 1}" for i in range(13)] + ["fc6", "fc7", "fc8"], fontsize=8)
ax.set_ylabel("parametre (log)")
ax.set_title("VGG-16: katman başına parametre (mavi evrişim, turuncu tam bağlı)")
for i, s in enumerate(satirlar):
    if s[0].startswith("fc"):
        ax.text(i, s[2] * 1.15, f"{s[2] / 1e6:.1f}M", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0004_vgg16_parametre.png", dpi=130)
plt.close(fig)

# ===================================================================== 6
print("\n=== 6. CIFAR-10: küçük VGG-11, BN'li ve BN'siz ===")
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


class VGGCifar(nn.Module):
    """VGG-11 gövdesi 32x32 girdide: 5 havuzlama -> 1x1x512; başlık tek doğrusal katman."""
    def __init__(self, bn, sinif=10):
        super().__init__()
        self.features = vgg_govde(YAPI["vgg11"], bn)
        self.classifier = nn.Linear(512, sinif)
        for m in self.modules():                       # torchvision VGG ilklendirmesi
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


vc = VGGCifar(bn=False)
el = sekil_tablosu(vc, torch.randn(1, 3, 32, 32))
ti, s_vc = torchinfo_tablosu(vc, (1, 3, 32, 32))
print(f"{'katman':14s} {'tür':10s} {'çıkış':16s} {'param':>9s}")
for ad, tur, sek, p in el:
    if tur != "ReLU":
        print(f"{ad:14s} {tur:10s} {str(sek):16s} {p:9,d}")
print("kanca ve torchinfo tabloları aynı:", [(t, s, p) for _, t, s, p in el] == ti)
print(f"VGG-11 (CIFAR) parametre: BN'siz {param_say(vc):,d}, BN'li {param_say(VGGCifar(True)):,d},"
      f" torchinfo {s_vc.total_params:,d}; MAC {s_vc.total_mult_adds / 1e6:.1f} M")

egitim = torchvision.datasets.CIFAR10(root=str(VERI), train=True, download=True)
test = torchvision.datasets.CIFAR10(root=str(VERI), train=False, download=True)
g = torch.Generator().manual_seed(0)
idx = torch.randperm(len(egitim), generator=g)[:10000]   # sabit 10 bin örnek
ort = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def tensore(veri, secim=None):
    x = torch.from_numpy(veri.data).permute(0, 3, 1, 2).float() / 255
    yy = torch.tensor(veri.targets)
    if secim is not None:
        x, yy = x[secim], yy[secim]
    return ((x - ort) / std).to(dev), yy.to(dev)


Xtr, Ytr = tensore(egitim, idx)
Xte, Yte = tensore(test)
print(f"eğitim alt kümesi {tuple(Xtr.shape)}, test {tuple(Xte.shape)}; "
      f"sınıf sayıları {torch.bincount(Ytr).tolist()}")


def artir(x, gen):
    """GPU'da veri artırma: 4 piksel dolgu + rastgele 32x32 kırpma, yarı olasılıkla yatay çevirme."""
    N = x.shape[0]
    xp = F.pad(x, (4, 4, 4, 4))
    dx = torch.randint(0, 9, (N,), device=dev, generator=gen)
    dy = torch.randint(0, 9, (N,), device=dev, generator=gen)
    ar = torch.arange(32, device=dev)
    sat = (dy[:, None] + ar)[:, :, None]               # (N, 32, 1) satır indisleri
    sut = (dx[:, None] + ar)[:, None, :]               # (N, 1, 32) sütun indisleri
    n = torch.arange(N, device=dev)[:, None, None]
    out = xp[n, :, sat, sut].permute(0, 3, 1, 2)       # gelişmiş indeksleme: (N, 32, 32, C) -> (N, C, 32, 32)
    cevir = torch.rand(N, device=dev, generator=gen) < 0.5
    out[cevir] = out[cevir].flip(3)
    return out


@torch.no_grad()
def degerlendir(model, X, Y, bs=1000):
    model.eval()
    kayip, h1, h5 = 0.0, 0, 0
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            z = model(X[i:i + bs])
        z = z.float()
        kayip += F.cross_entropy(z, Y[i:i + bs], reduction="sum").item()
        top5 = z.topk(5, 1).indices
        h1 += (top5[:, 0] != Y[i:i + bs]).sum().item()
        h5 += (~(top5 == Y[i:i + bs, None]).any(1)).sum().item()
    return kayip / len(X), h1 / len(X), h5 / len(X)


def egit(model, epoch=10, lr=0.05, bs=128, wd=5e-4, tohum=0):
    torch.manual_seed(tohum)
    gen = torch.Generator(device=dev).manual_seed(tohum)
    model = model.to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    adim = epoch * ((len(Xtr) + bs - 1) // bs)
    cizelge = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=adim,
                                                  pct_start=0.15, anneal_strategy="cos")
    olcek = torch.amp.GradScaler("cuda")
    gecmis = []
    t0 = time.time()
    for ep in range(epoch):
        model.train()
        sira = torch.randperm(len(Xtr), device=dev, generator=gen)
        top, say = 0.0, 0
        for i in range(0, len(Xtr), bs):
            j = sira[i:i + bs]
            xb, yb = artir(Xtr[j], gen), Ytr[j]
            with torch.autocast("cuda", dtype=torch.float16):
                kayip = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward()
            olcek.step(opt)
            olcek.update()
            cizelge.step()
            top += kayip.item() * len(j)
            say += len(j)
        tr = degerlendir(model, Xtr, Ytr)
        te = degerlendir(model, Xte, Yte)
        gecmis.append((top / say, tr[1], te[1], te[2]))
    torch.cuda.synchronize()
    return gecmis, time.time() - t0


torch.cuda.reset_peak_memory_stats()
sonuc = {}
for bn in (False, True):
    for lr in (0.01, 0.05, 0.2):
        torch.manual_seed(0)
        gecmis, sure = egit(VGGCifar(bn), lr=lr)
        sonuc[(bn, lr)] = gecmis
        print(f"BN={'var' if bn else 'yok'} lr={lr}: süre {sure:.1f} s")
        for ep, (k, e1, t1, t5) in enumerate(gecmis):
            if ep in (0, 1, 2, 4, 9):
                print(f"   epoch {ep + 1:2d}: eğitim kaybı {k:.4f}  eğitim top-1 hata {e1:.4f}"
                      f"  test top-1 hata {t1:.4f}  test top-5 hata {t5:.4f}")
print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB (eşik 6 GB)")
ilk = {k: v[0][0] for k, v in sonuc.items()}
print("1. epoch eğitim kaybı:", {f"BN={'var' if k[0] else 'yok'},lr={k[1]}": round(v, 4) for k, v in ilk.items()})
print(f"ln(10) = {np.log(10):.4f} (rastgele tahmin kaybı)")

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
renk_lr = {0.01: "#1f5fbf", 0.05: "#1a7f37", 0.2: "#c2571a"}          # renk: öğrenme oranı; çizgi: BN
for k, v in sonuc.items():
    et = f"BN {'var' if k[0] else 'yok'}, lr {k[1]}"
    ep = np.arange(1, len(v) + 1)
    axs[0].plot(ep, [a[0] for a in v], color=renk_lr[k[1]], marker="o", ms=3, label=et,
                ls="-" if k[0] else "--")
    axs[1].plot(ep, [a[2] for a in v], color=renk_lr[k[1]], marker="o", ms=3, label=et,
                ls="-" if k[0] else "--")
axs[0].set_title("eğitim kaybı (epoch ortalaması)")
axs[1].set_title("test top-1 hata")
for a in axs:
    a.set_xlabel("epoch")
    a.grid(alpha=.3)
axs[0].axhline(np.log(10), color="gray", lw=.8, ls=":")
axs[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0004_bn_egitim.png", dpi=130)
plt.close(fig)

# ===================================================================== 7
print("\n=== 7. Derinlik bozulması: BN'li düz ağlar ===")


class DuzAg(nn.Module):
    """He ve ark. 2016 CIFAR düz ağı: 3x3 kök (16), üç aşama x 2n evrişim (16, 32, 64),
    aşama başında adım 2, GAP, FC. Katman sayısı 6n + 2. Artık bağlantı YOK."""
    def __init__(self, n, sinif=10):
        super().__init__()
        katman, c_in = [nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(True)], 16
        for asama, c in enumerate((16, 32, 64)):
            for i in range(2 * n):
                s = 2 if (asama > 0 and i == 0) else 1
                katman += [nn.Conv2d(c_in, c, 3, stride=s, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True)]
                c_in = c
        self.govde = nn.Sequential(*katman)
        self.fc = nn.Linear(64, sinif)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.fc(self.govde(x).mean((2, 3)))


derin = {}
for n in (3, 5, 9):
    model = DuzAg(n)
    katman_say = sum(isinstance(m, (nn.Conv2d, nn.Linear)) for m in model.modules())
    gecmis, sure = egit(model, epoch=10, lr=0.05)
    derin[katman_say] = gecmis
    print(f"düz-{katman_say}: param {param_say(model):,d}, süre {sure:.1f} s, "
          f"son eğitim top-1 hata {gecmis[-1][1]:.4f}, son test top-1 hata {gecmis[-1][2]:.4f}")
    print("   eğitim hatası epoch'a göre:", [round(a[1], 3) for a in gecmis])
print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB (eşik 6 GB)")
fig, ax = plt.subplots(figsize=(6, 3.8))
for (M, v), r in zip(derin.items(), ("#1f5fbf", "#c2571a", "#1a7f37")):
    ax.plot(np.arange(1, len(v) + 1), [a[1] for a in v], color=r, marker="o", ms=3, label=f"düz-{M} eğitim")
    ax.plot(np.arange(1, len(v) + 1), [a[2] for a in v], color=r, ls="--", lw=1, label=f"düz-{M} test")
ax.set_xlabel("epoch")
ax.set_ylabel("top-1 hata")
ax.set_title("BN'li düz ağlar: derinlik arttıkça eğitim hatası")
ax.grid(alpha=.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0004_derinlik_bozulmasi.png", dpi=130)
plt.close(fig)
print("PNG: 0004_vgg16_parametre.png, 0004_bn_egitim.png, 0004_derinlik_bozulmasi.png")
```

Çıktı (bu makinede çalıştırıldı; standart çıktı akışı, birebir):

```
torch 2.15.0+cu132, torchvision 0.29.2+cu132, torchinfo 1.8.0

=== 1. Elle örnek ===
top-1 hata = 0.6667
top-2 hata = 0.3333
top-3 hata = 0.3333
top-4 hata = 0.0000
gerçek sınıfın sırası: [1, 2, 4]
LRN elle (n=3, k=1, alpha=0.1, beta=1): [0.6667 0.8333 1.3043 0.     1.4286]
PyTorch LRN (alpha=n*0.1) en büyük fark = 1.19e-07  (eşik 1e-6)
PyTorch LRN (alpha=0.1, n'ye bölünmüş) en büyük fark = 0.7887
AlexNet LRN (n=5,k=2,alpha=1e-4,beta=0.75) PyTorch fark = 2.22e-16
C=2, bir 5x5: 102 parametre
C=2, iki 3x3: 76 parametre
C=2, bir 7x7: 198 parametre
C=2, üç 3x3: 114 parametre

=== 2. LeNet-5 ===
katman   tür        çıkış (kanca)        param | torchinfo çıkış, param
c1       Conv2d     (1, 6, 28, 28)         156 | (1, 6, 28, 28), 156
s2       AvgPool2d  (1, 6, 14, 14)           0 | (1, 6, 14, 14), 0
c3       Conv2d     (1, 16, 10, 10)       2416 | (1, 16, 10, 10), 2416
s4       AvgPool2d  (1, 16, 5, 5)            0 | (1, 16, 5, 5), 0
c5       Conv2d     (1, 120, 1, 1)       48120 | (1, 120, 1, 1), 48120
f6       Linear     (1, 84)              10164 | (1, 84), 10164
cikis    Linear     (1, 10)                850 | (1, 10), 850
kanca ve torchinfo tabloları aynı: True
toplam parametre: kendi 61706, torchinfo 61706
torchinfo çarpma-toplama (MAC, sapma dahil): 423038
  C1: floor((32 - 5)/1) + 1 = 28
  S2: floor((28 - 2)/2) + 1 = 14
  C3: floor((14 - 5)/1) + 1 = 10
  S4: floor((10 - 2)/2) + 1 = 5
  C5: floor((5 - 5)/1) + 1 = 1
  özgün C1        : 156
  özgün S2        : 12
  özgün C3        : 1516
  özgün S4        : 32
  özgün C5        : 48120
  özgün F6        : 10164
  özgün RBF çıkış : 840
özgün LeNet-5 toplam eğitilebilir parametre: 60840
fark (modern - özgün) = 866  = C3 900 - S2/S4 44 + çıkış sapması 10

=== 3. AlexNet (iki GPU biçimi) ===
  ozellik.0    (96, 3, 11, 11)        param     34,944
  ozellik.4    (256, 48, 5, 5)        param    307,456
  ozellik.8    (384, 256, 3, 3)       param    885,120
  ozellik.10   (384, 192, 3, 3)       param    663,936
  ozellik.12   (256, 192, 3, 3)       param    442,624
  sinifla.1    (4096, 9216)           param 37,752,832
  sinifla.4    (4096, 4096)           param 16,781,312
  sinifla.6    (1000, 4096)           param  4,097,000
AlexNet (2012, iki GPU) toplam parametre: 60,965,224
  evrişim payı 2,334,080 (3.8%), tam bağlı payı 58,631,144 (96.2%)
  girdi 224: conv1 çıkışı floor((224-11)/4)+1 = 54  (tam bölünme: False)
  girdi 227: conv1 çıkışı floor((227-11)/4)+1 = 55  (tam bölünme: True)
  227 girdide şekiller: [(1, 96, 55, 55), (1, 96, 27, 27), (1, 256, 27, 27), (1, 256, 13, 13), (1, 384, 13, 13), (1, 384, 13, 13), (1, 256, 13, 13), (1, 256, 6, 6)]
  torchinfo: param 60,965,224, MAC 725.1 M
torchvision AlexNet (tek GPU, 64-192-384-256-256 kanal, LRN yok): 61,100,840
  conv2 groups=2 ile iki ayrı GPU yarısı farkı: 0.00e+00
  conv2 tam bağlı olsaydı: 614,656 parametre (gruplu: 307,456)

=== 4. Alıcı alan: 3x3 yığını ===
  [3]: ölçülen (3, 3), formül 3
  [3, 3]: ölçülen (5, 5), formül 5
  [5]: ölçülen (5, 5), formül 5
  [3, 3, 3]: ölçülen (7, 7), formül 7
  [7]: ölçülen (7, 7), formül 7
  iki doğrusal 3x3 = tek 5x5 (dolgusuz) en büyük fark: 2.84e-14
  dolgu 1+1 ile 2: iç 10x10 fark 2.84e-14, kenar halkası fark 25.603
  C=64: iki 3x3 73,728 / bir 5x5 102,400 = 0.72; üç 3x3 110,592 / bir 7x7 200,704 = 0.5510
  C=256: iki 3x3 1,179,648 / bir 5x5 1,638,400 = 0.72; üç 3x3 1,769,472 / bir 7x7 3,211,264 = 0.5510
  C=512: iki 3x3 4,718,592 / bir 5x5 6,553,600 = 0.72; üç 3x3 7,077,888 / bir 7x7 12,845,056 = 0.5510

=== 5. VGG ===
  vgg11     kendi  132,863,336  torchvision  132,863,336  eşit True  tensör şekilleri aynı True
  vgg11_bn  kendi  132,868,840  torchvision  132,868,840  eşit True  tensör şekilleri aynı True
  vgg13     kendi  133,047,848  torchvision  133,047,848  eşit True  tensör şekilleri aynı True
  vgg13_bn  kendi  133,053,736  torchvision  133,053,736  eşit True  tensör şekilleri aynı True
  vgg16     kendi  138,357,544  torchvision  138,357,544  eşit True  tensör şekilleri aynı True
  vgg16_bn  kendi  138,365,992  torchvision  138,365,992  eşit True  tensör şekilleri aynı True
  vgg19     kendi  143,667,240  torchvision  143,667,240  eşit True  tensör şekilleri aynı True
  vgg19_bn  kendi  143,678,248  torchvision  143,678,248  eşit True  tensör şekilleri aynı True
VGG-16 katman katman (224x224 girdi):
  0   conv3x3   3-> 64  224x224  9*3*64+64 =      1,792
  2   conv3x3  64-> 64  224x224  9*64*64+64 =     36,928
  5   conv3x3  64->128  112x112  9*64*128+128 =     73,856
  7   conv3x3 128->128  112x112  9*128*128+128 =    147,584
  10  conv3x3 128->256   56x56   9*128*256+256 =    295,168
  12  conv3x3 256->256   56x56   9*256*256+256 =    590,080
  14  conv3x3 256->256   56x56   9*256*256+256 =    590,080
  17  conv3x3 256->512   28x28   9*256*512+512 =  1,180,160
  19  conv3x3 512->512   28x28   9*512*512+512 =  2,359,808
  21  conv3x3 512->512   28x28   9*512*512+512 =  2,359,808
  24  conv3x3 512->512   14x14   9*512*512+512 =  2,359,808
  26  conv3x3 512->512   14x14   9*512*512+512 =  2,359,808
  28  conv3x3 512->512   14x14   9*512*512+512 =  2,359,808
  fc6 25088->4096  25088*4096+4096 =  102,764,544
  fc7 4096->4096  4096*4096+4096 =   16,781,312
  fc8 4096->1000  4096*1000+1000 =    4,097,000
VGG-16 evrişim 14,714,688, tam bağlı 123,642,856, toplam 138,357,544
  tam bağlı payı = 89.36%; yalnız fc6 payı = 74.27%
  torchinfo VGG-16: param 138,357,544, MAC 15.48 G
  tam bağlı MAC payı: 0.80%
VGG-16 + GAP başlığı: 15,227,688 parametre; kazanç 123,129,856 (88.99% azalma)
  GAP başlıklı VGG-16, girdi 224: çıkış (1, 1000)
  GAP başlıklı VGG-16, girdi 320: çıkış (1, 1000)

=== 6. CIFAR-10: küçük VGG-11, BN'li ve BN'siz ===
katman         tür        çıkış                param
features.0     Conv2d     (1, 64, 32, 32)      1,792
features.2     MaxPool2d  (1, 64, 16, 16)          0
features.3     Conv2d     (1, 128, 16, 16)    73,856
features.5     MaxPool2d  (1, 128, 8, 8)           0
features.6     Conv2d     (1, 256, 8, 8)     295,168
features.8     Conv2d     (1, 256, 8, 8)     590,080
features.10    MaxPool2d  (1, 256, 4, 4)           0
features.11    Conv2d     (1, 512, 4, 4)   1,180,160
features.13    Conv2d     (1, 512, 4, 4)   2,359,808
features.15    MaxPool2d  (1, 512, 2, 2)           0
features.16    Conv2d     (1, 512, 2, 2)   2,359,808
features.18    Conv2d     (1, 512, 2, 2)   2,359,808
features.20    MaxPool2d  (1, 512, 1, 1)           0
classifier     Linear     (1, 10)              5,130
kanca ve torchinfo tabloları aynı: True
VGG-11 (CIFAR) parametre: BN'siz 9,225,610, BN'li 9,231,114, torchinfo 9,225,610; MAC 152.9 M
eğitim alt kümesi (10000, 3, 32, 32), test (10000, 3, 32, 32); sınıf sayıları [1025, 1012, 993, 1020, 973, 984, 994, 972, 1016, 1011]
BN=yok lr=0.01: süre 10.0 s
   epoch  1: eğitim kaybı 2.2977  eğitim top-1 hata 0.8989  test top-1 hata 0.9000  test top-5 hata 0.4655
   epoch  2: eğitim kaybı 2.1788  eğitim top-1 hata 0.7702  test top-1 hata 0.7668  test top-5 hata 0.2498
   epoch  3: eğitim kaybı 1.9244  eğitim top-1 hata 0.7923  test top-1 hata 0.7972  test top-5 hata 0.2576
   epoch  5: eğitim kaybı 1.6817  eğitim top-1 hata 0.6099  test top-1 hata 0.6085  test top-5 hata 0.1103
   epoch 10: eğitim kaybı 1.3788  eğitim top-1 hata 0.4818  test top-1 hata 0.4830  test top-5 hata 0.0582
BN=yok lr=0.05: süre 9.1 s
   epoch  1: eğitim kaybı 2.2709  eğitim top-1 hata 0.8106  test top-1 hata 0.8068  test top-5 hata 0.3811
   epoch  2: eğitim kaybı 2.0819  eğitim top-1 hata 0.7613  test top-1 hata 0.7602  test top-5 hata 0.2058
   epoch  3: eğitim kaybı 1.9250  eğitim top-1 hata 0.8209  test top-1 hata 0.8287  test top-5 hata 0.2955
   epoch  5: eğitim kaybı 1.7107  eğitim top-1 hata 0.6281  test top-1 hata 0.6318  test top-5 hata 0.1237
   epoch 10: eğitim kaybı 1.1877  eğitim top-1 hata 0.4108  test top-1 hata 0.4323  test top-5 hata 0.0485
BN=yok lr=0.2: süre 7.7 s
   epoch  1: eğitim kaybı 2.3080  eğitim top-1 hata 0.9027  test top-1 hata 0.9000  test top-5 hata 0.5000
   epoch  2: eğitim kaybı 2.3022  eğitim top-1 hata 0.8769  test top-1 hata 0.8733  test top-5 hata 0.3964
   epoch  3: eğitim kaybı 2.2753  eğitim top-1 hata 0.8980  test top-1 hata 0.9000  test top-5 hata 0.5000
   epoch  5: eğitim kaybı 2.2928  eğitim top-1 hata 0.9016  test top-1 hata 0.9000  test top-5 hata 0.5000
   epoch 10: eğitim kaybı 2.3025  eğitim top-1 hata 0.8984  test top-1 hata 0.9000  test top-5 hata 0.5000
BN=var lr=0.01: süre 16.1 s
   epoch  1: eğitim kaybı 1.9751  eğitim top-1 hata 0.6657  test top-1 hata 0.6617  test top-5 hata 0.1257
   epoch  2: eğitim kaybı 1.5589  eğitim top-1 hata 0.5501  test top-1 hata 0.5580  test top-5 hata 0.0971
   epoch  3: eğitim kaybı 1.4137  eğitim top-1 hata 0.4614  test top-1 hata 0.4781  test top-5 hata 0.0588
   epoch  5: eğitim kaybı 1.1416  eğitim top-1 hata 0.4583  test top-1 hata 0.4869  test top-5 hata 0.0744
   epoch 10: eğitim kaybı 0.7182  eğitim top-1 hata 0.2095  test top-1 hata 0.2949  test top-5 hata 0.0219
BN=var lr=0.05: süre 16.9 s
   epoch  1: eğitim kaybı 2.0715  eğitim top-1 hata 0.8107  test top-1 hata 0.8125  test top-5 hata 0.2790
   epoch  2: eğitim kaybı 1.8157  eğitim top-1 hata 0.5801  test top-1 hata 0.5873  test top-5 hata 0.1086
   epoch  3: eğitim kaybı 1.4296  eğitim top-1 hata 0.5608  test top-1 hata 0.5726  test top-5 hata 0.0735
   epoch  5: eğitim kaybı 1.1668  eğitim top-1 hata 0.4188  test top-1 hata 0.4454  test top-5 hata 0.0484
   epoch 10: eğitim kaybı 0.6472  eğitim top-1 hata 0.1955  test top-1 hata 0.2688  test top-5 hata 0.0185
BN=var lr=0.2: süre 17.3 s
   epoch  1: eğitim kaybı 2.7546  eğitim top-1 hata 0.7801  test top-1 hata 0.7783  test top-5 hata 0.2149
   epoch  2: eğitim kaybı 1.9697  eğitim top-1 hata 0.6997  test top-1 hata 0.6993  test top-5 hata 0.1491
   epoch  3: eğitim kaybı 1.7279  eğitim top-1 hata 0.6344  test top-1 hata 0.6360  test top-5 hata 0.1152
   epoch  5: eğitim kaybı 1.4426  eğitim top-1 hata 0.6105  test top-1 hata 0.6145  test top-5 hata 0.1125
   epoch 10: eğitim kaybı 0.9448  eğitim top-1 hata 0.3144  test top-1 hata 0.3464  test top-5 hata 0.0317
tepe GPU belleği: 0.61 GB (eşik 6 GB)
1. epoch eğitim kaybı: {'BN=yok,lr=0.01': 2.2977, 'BN=yok,lr=0.05': 2.2709, 'BN=yok,lr=0.2': 2.308, 'BN=var,lr=0.01': 1.9751, 'BN=var,lr=0.05': 2.0715, 'BN=var,lr=0.2': 2.7546}
ln(10) = 2.3026 (rastgele tahmin kaybı)

=== 7. Derinlik bozulması: BN'li düz ağlar ===
düz-20: param 269,722, süre 18.7 s, son eğitim top-1 hata 0.3907, son test top-1 hata 0.4317
   eğitim hatası epoch'a göre: [0.793, 0.683, 0.662, 0.64, 0.574, 0.564, 0.506, 0.436, 0.405, 0.391]
düz-32: param 464,154, süre 27.6 s, son eğitim top-1 hata 0.5107, son test top-1 hata 0.5393
   eğitim hatası epoch'a göre: [0.84, 0.737, 0.736, 0.672, 0.627, 0.656, 0.601, 0.537, 0.514, 0.511]
düz-56: param 853,018, süre 45.7 s, son eğitim top-1 hata 0.6821, son test top-1 hata 0.6831
   eğitim hatası epoch'a göre: [0.883, 0.866, 0.812, 0.833, 0.76, 0.744, 0.717, 0.711, 0.679, 0.682]
tepe GPU belleği: 0.61 GB (eşik 6 GB)
PNG: 0004_vgg16_parametre.png, 0004_bn_egitim.png, 0004_derinlik_bozulmasi.png
```

Standart hata akışına (stderr) düşen tek uyarı:

```
asama-5\kod\0004_lenet_alexnet_vgg.py:501: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  cizelge.step()
```

**Doğrulamalar ve eşikler:**

- **Top-k:** 0,6667 / 0,3333 / 0,3333 / 0,0000; elle örnekle aynı.
- **LRN:** döngülü makale formülü ile `nn.LocalResponseNorm(alpha=n·α)` arasında en büyük fark float32'de 1,19×10⁻⁷, AlexNet değerleriyle float64'te 2,22×10⁻¹⁶ (eşik 10⁻⁶). `alpha=α` yazılırsa fark 0,7887.
- **LeNet-5:** kanca tablosu ile torchinfo tablosu aynı (`True`); 61 706 parametre. Özgün sürüm 60 840; fark 866 = 900 − 44 + 10. torchinfo MAC 423 038 = D2L Tablo 6.1'in 416 520'si + sapma toplamaları 6·784 + 16·100 + 120 + 84 + 10 = 6 518.
- **AlexNet:** 60 965 224 parametre (torchinfo aynı); 227 girdide 55 → 27 → 13 → 6. `groups=2` ile iki ayrı yarı evrişimi farkı 0. torchvision sürümü 61 100 840.
- **Alıcı alan:** girdi gradyanıyla ölçülen boy formülle aynı (3, 5, 5, 7, 7). İki doğrusal 3×3 = tek 5×5: dolgusuz fark 2,84×10⁻¹⁴; dolgulu durumda iç 10×10 bölgede 2,84×10⁻¹⁴, kenar halkasında 25,6.
- **VGG:** 8 model (11/13/16/19, BN'li ve BN'siz) `torchvision` ile aynı parametre sayısı ve aynı tensör şekilleri. VGG-16 tam bağlı payı %89,36; MAC 15,48 G (sapma dahil; ResNet makalesi §4.1 VGG-16 için 15,3 milyar FLOP verir); tam bağlı MAC payı %0,80; GAP başlığıyla 15 227 688.
- **CIFAR VGG-11:** kanca ile torchinfo tablosu aynı; BN'siz 9 225 610, BN'li 9 231 114 parametre.
- **Bellek:** tepe GPU belleği 0,61 GB (eşik 6 GB).
- **Uyarı:** AMP'de `GradScaler` ilk adımlarda taşan (inf) gradyan görürse `optimizer.step()`'i atlar; çizelge yine bir adım ilerler. PyTorch bu yüzden uyarır. Sonuca etkisi: bir-döngü çizelgenin ilk değeri atlanır; zararsızdır.

### Sık yapılan hatalar

**Hata 1: LRN'de PyTorch'un alpha'sını makaleninkiyle aynı sanmak.** Belirti: "AlexNet'i birebir kurdum" dersin ama normalizasyon makaledekinden *n* kat zayıftır. Neden: `nn.LocalResponseNorm` toplamı *α*/*n* ile çarpar. Düzeltme: makaledeki *α* = 10⁻⁴ için `alpha=5e-4` (*n* = 5) yaz. Elle örnekte yanlış ayar 0,79 fark verdi.

**Hata 2: AlexNet girdisini 224 alıp 55×55 beklemek.** Belirti: tam bağlı katmanda şekil uyuşmazlığı hatası; 9216 yerine başka bir boy gelir. Neden: dolgusuz 11×11 adım 4, 224'ten 54 verir; havuzlar 26, 12, 5 olur. Düzeltme: ya 227 girdi kullan ya conv1'e `padding=2` ver ya da fc6'dan önce `AdaptiveAvgPool2d((6, 6))` koy (torchvision böyle yapar). Her durumda şekil tablosunu çıkar.

**Hata 3: Parametre azaltmayı hızlandırma sanmak.** Belirti: VGG-16'nın başlığını GAP ile değiştirdin; model 9 kat küçüldü ama gecikme neredeyse aynı kaldı. Neden: başlık parametrenin %89'unu, hesabın yalnız %0,8'ini taşır. Hesap yüksek çözünürlüklü ilk bloklardadır. Düzeltme: hız için MAC'i ve gerçek gecikmeyi ölç (Ders 0006); parametreyi model boyutu ve bellek için kullan.

**Hata 4: BN'siz VGG'yi BN'li ağın öğrenme oranıyla eğitmek.** Belirti: kayıp epoch'lar boyunca ln 10 ≈ 2,30'da takılır; test top-1 hata 0,9'da kalır. Neden: BN'siz derin düz ağın kayıp yüzeyi daha serttir; büyük adım ağı ölü ReLU'lara ya da sabit tahmine iter. Düzeltme: BN ekle ya da öğrenme oranını düşür ve warmup kullan (Aşama 3, Ders 0013). Kodun 6. bölümünde tepe 0,2'de BN'siz ağ tam bu belirtiyi verdi.

**Hata 5: Derin ağın yüksek eğitim hatasını aşırı öğrenme sanmak.** Belirti: 56 katmanlı ağ 20 katmanlıdan kötü; dropout ve daha güçlü veri artırma eklersin, durum kötüleşir. Neden: eğitim hatası da yüksekse sorun genelleme değil, eniyilemedir. Düzenlileştirme eğitimi daha da zorlaştırır. Düzeltme: önce eğitim hatasına bak; yüksekse derinliği azalt ya da artık bağlantı kullan (Ders 0005).

**Hata 6: Farklı protokollerin top-5 sayılarını karşılaştırmak.** Belirti: "VGG %6,8 diyor; ResNet makalesinde VGG-16 %9,33; hangisi doğru?" Neden: biri topluluk ve çok kırpımlı/çok ölçekli test, öbürü tek model 10 kırpım. İkisi de doğrudur. Düzeltme: tablo kurarken model sayısı, kırpım sayısı, ölçek ve küme (doğrulama/test) sütunlarını ekle.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 4 örnekte gerçek sınıfın sırası 1, 3, 6, 2'dir. Top-1 ve top-5 hata kaçtır?

a) Top-1 0,25; top-5 0,25

b) Top-1 0,50; top-5 0,00

c) Top-1 0,75; top-5 0,25

d) Top-1 0,75; top-5 0,50

**Soru 2.** Giriş ve çıkış kanalı *C* = 256. Sapmasız, üç 3×3 evrişim ile tek 7×7 evrişimin ağırlık sayısı oranı nedir?

a) 9/49 ≈ 0,18

b) 27/49 ≈ 0,55

c) 3/7 ≈ 0,43

d) 1; alıcı alan aynı olduğu için parametre de aynıdır

**Soru 3.** VGG-16'nın tam bağlı başlığını GAP + tek doğrusal katmanla (512 → 1000) değiştirirsen ne olur?

a) Parametre %10 azalır, MAC %89 azalır

b) Parametre değişmez, yalnız girdi boyu serbestleşir

c) Parametre ve MAC ikisi de yaklaşık 9 kat azalır

d) Parametre yaklaşık %89 azalır, MAC %1'den az azalır

**Soru 4.** AlexNet'te conv4, 384 girdi ve 384 çıkış kanallı 3×3 evrişimdir ve iki GPU'ya bölünmüştür (*g* = 2). PyTorch'ta ağırlık tensörünün şekli nedir?

a) (384, 192, 3, 3)

b) (192, 384, 3, 3)

c) (384, 384, 3, 3)

d) (192, 192, 3, 3)

**Soru 5.** BN'li düz 56 katmanlı ağın eğitim hatası 20 katmanlıdan yüksek. En iyi açıklama hangisi?

a) Aşırı öğrenme; daha güçlü dropout gerekir

b) Kaybolan gradyan; BN bu derinlikte çalışmaz

c) Eniyileme sorunu; daha iyi çözüm vardır ama eniyileyici bulamaz

d) Kapasite sorunu; 56 katmanlı ağ 20 katmanlının fonksiyonunu ifade edemez

### Kendin yap

1. **VGG-19'u kâğıtta say.** Yapılandırma E: bloklarda 2, 2, 4, 4, 4 evrişim. Evrişim parametresini blok blok, tam bağlı parametreyi ayrı hesapla. Toplamı ve tam bağlı payını bul; kodla doğrula. **Cevap:**  Blok 1 ve 2 VGG-16 ile aynı: 38 720 + 221 440. Blok 3: 295 168 + 3·590 080 = 2 065 408. Blok 4: 1 180 160 + 3·2 359 808 = 8 259 584. Blok 5: 4·2 359 808 = 9 439 232. Evrişim toplamı 20 024 384. Tam bağlı aynı: 123 642 856. Toplam 143 667 240 (kodun 5. bölümündeki torchvision sayısı). Tam bağlı payı %86,06. VGG-16'ya göre 3 evrişim eklendi: 590 080 + 2·2 359 808 = 5 309 696 parametre.
2. **AlexNet'in alıcı alanı.** conv1 (11, adım 4), havuz1 (3, adım 2), conv2 (5, adım 1), havuz2 (3, adım 2), conv3, conv4, conv5 (3, adım 1), havuz3 (3, adım 2) için Ders 0002 yinelemesiyle her katmandan sonraki alıcı alanı hesapla. (UDL Problem 10.17 ilk üç katmanı sorar.) **Cevap:**  *r*₀ = 1, adım çarpımı *J*₀ = 1. conv1: *r* = 1 + 10·1 = 11, *J* = 4. havuz1: *r* = 11 + 2·4 = 19, *J* = 8. conv2: *r* = 19 + 4·8 = 51, *J* = 8. havuz2: *r* = 51 + 2·8 = 67, *J* = 16. conv3: *r* = 67 + 2·16 = 99. conv4: 131. conv5: 163. havuz3: 163 + 2·16 = 195. conv5'ten sonra her birim 227'lik girdinin 163×163'lük bölgesini görür.
3. **Deneyi genişlet.** Kodun 6. bölümünde BN'siz VGG-11'i tepe öğrenme oranı 0,2 ile bu kez daha uzun warmup ile eğit (`pct_start` değerini 0,15'ten 0,4'e çıkar). Kayıp ln 10'dan kurtuluyor mu? Sonra 7. bölüme *n* = 9 için artık bağlantılı sürüm ekle (her iki evrişimde *x* + *F*(*x*)); 56 katmanlı ağın eğitim hatası nasıl değişir? **İpucu ve beklenen yön:**  Daha uzun warmup erken adımları küçültür; BN'siz ağın takılma olasılığını azaltır, ama tepe oran yine yüksek olduğu için sonuç garanti değildir; ölç ve yaz. Artık bağlantıda aşama geçişinde kanal ve boy değişir; kısayolda 1×1, adım 2 evrişim (izdüşüm) kullan. Beklenen yön: artık 56, düz 56'dan düşük eğitim hatası verir. Ayrıntı ve ölçüm Ders 0005'te.

**Medium yazısı fikri.** Başlık: "VGG-16'nın 138 milyon parametresi nerede? Parametre ile hesabın ayrıldığı yer". Üç şekil: (1) Şekil 4 gibi katman başına parametre çubukları, (2) aynı katmanların MAC çubukları (ters dağılım), (3) GAP başlığıyla 138 M → 15 M.

## Konu 2: ResNet ailesi: ResNet, ResNet-D, ResNeXt

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 3, Ders 0018): Artık blok *x*ₗ₊₁ = *x*ₗ + *F*(*x*ₗ) için ∂*x*ₗ₊₁/∂*x*ₗ nedir? Gradyan neden kaybolmaz?

**Soru 2 (Ders 0004).** *C* kanallı iki 3×3 evrişim ile bir 5×5 evrişim aynı alıcı alanı verir. Parametre sayıları nedir?

**Soru 3 (Ders 0002).** *C*ᵢₙ = *C*ₒᵤₜ = 128, 3×3, *g* = 32 gruplu evrişimin parametre sayısı nedir?

### Neden gerekli

Ders 0004'ün sonunda bir sorun kaldı: VGG'yi derinleştirince eğitim hatası artar. Bu bir aşırı öğrenme (overfitting) değildir; eğitim kümesinde de hata artar. He ve arkadaşları (2015) buna bozulma sorunu (degradation problem) der ve çözüm olarak artık öğrenmeyi (residual learning) önerir.

ResNet bugün de bilgisayarlı görünün ölçü taşıdır:

- **Karşılaştırma tabanı.** Yeni bir mimari ya da eğitim yöntemi hâlâ ResNet-50 ile kıyaslanır (Ders 0007 ConvNeXt bu ağdan başlar).
- **Omurga (backbone).** Faster R-CNN, FPN, Mask R-CNN ve DeepLab gibi tespit ve bölütleme ağları ResNet'in dört aşamasını öznitelik kaynağı olarak kullanır (Ders 0015, 0024, 0025).
- **Öznitelik çıkarıcı.** PatchCore anomali tespiti önceden eğitilmiş Wide ResNet-50'nin orta katmanlarını kullanır (Ders 0040).

Ailenin üç dersi de önemlidir. ResNet-D, mimarideki küçük bir ayrıntının doğruluğu değiştirdiğini gösterir. ResNeXt, aynı hesap bütçesinde "derinlik ve genişlik" dışında üçüncü bir boyut (kardinalite) açar. ResNet Strikes Back çalışması ise aynı mimarinin yalnız eğitim reçetesiyle 4 puan kazandığını gösterir. Bu yüzden bir makaledeki doğruluk farkını okurken mimariyi reçeteden ayırmayı öğrenmelisin.

### Sezgi

Bir yığın katmanın öğrenmesini istediğin fonksiyon *H*(*x*) olsun. Düz ağ *H*'yi doğrudan öğrenir. Artık ağ ise farkı öğrenir: *F*(*x*): = *H*(*x*) − *x*, çıkış *F*(*x*) + *x* olur (ResNet makalesi, §1 ve §3.1). Uç durumu düşün: en iyi *H* özdeşlikse, düz ağ birkaç doğrusal olmayan katmanla özdeşliği taklit etmek zorundadır. Artık ağda ise *F* = 0 yeter; ağırlıkları sıfıra itmek kolaydır.

ResNet'in geri kalanı mühendisliktir: blokları nasıl dizersin, çözünürlüğü nerede düşürürsün, kanal sayısını nasıl artırırsın, boyut değişince kısayolu nasıl eşlersin. Şekil 1 ResNet-50'nin bütün düzenini gösterir.

![ResNet-50 genel düzeni: kök, dört aşama ve başlık](gorsel/k2-sek-01.png)

*Şekil 1. ResNet-50 düzeni (224×224 girdi). Kök çözünürlüğü dörde böler. Dört aşama 3, 4, 6, 3 darboğaz blok içerir. Aşama 2, 3 ve 4'ün ilk bloğu adım 2 ile seyreltir. Aşama çıkışları C2–C5, girdiye göre 4, 8, 16 ve 32 kat küçüktür.*

### Matematik: adım adım

#### 1. Makalenin deneyi: düz ağ ile artık ağın eğitim hatası

Makale önce iki düz (plain) ağ kurar: 18 ve 34 ağırlıklı katman. Düz ağ VGG'nin iki kuralını izler (ResNet, §3.3): (i) aynı çıkış boyutundaki katmanlar aynı sayıda filtre kullanır; (ii) harita boyutu yarıya inince filtre sayısı iki katına çıkar. Sonra her 3×3 çiftine bir kısayol ekleyerek eş artık ağları kurar. İki ağ aynı parametre, derinlik ve hesap maliyetine sahiptir; tek fark kısayoldur.

![Tablo](gorsel/k2-tab-01.png)

Kaynak: ResNet, Tablo 2 ve Şekil 4. Okuma:

- **Düz ağda bozulma.** Düz-34, düz-18'den kötüdür. Şekil 4 (sol) daha önemlisini gösterir: düz-34'ün *eğitim* hatası da bütün eğitim boyunca yüksektir.
- **Artık ağda tersine döner.** ResNet-34, ResNet-18'den 2,8 puan iyidir. Eğitim hatası da düşüktür.
- **18 katmanda fark yok, hız farkı var.** Düz-18 ile ResNet-18 aynı doğruluğa ulaşır; ResNet-18 erken aşamada daha hızlı yakınsar.

**Neden bir eniyileme sorunu (ispat).** Düz-18'in çözüm uzayı düz-34'ün çözüm uzayının alt kümesidir. Kanıt: düz-34'teki fazladan katmanların özdeşliği hesaplayabildiğini göster.

![Türetme kartı: 1. Makalenin deneyi: düz ağ ile artık ağın eğitim hatası](gorsel/k2-tur-01.png)

*Türetme kartı: Makalenin deneyi: düz ağ ile artık ağın eğitim hatası (adımlar numaralı).*

Makale kaybolan gradyanı (vanishing gradient) da dışlar: ağlar BatchNorm ile eğitilir; ileri sinyallerin varyansı sıfır değildir ve geri gradyanların normu sağlıklıdır (§4.1). Makale 3 kat uzun eğitimde de bozulmanın sürdüğünü bildirir (dipnot 3) ve nedeni açık soru olarak bırakır. UDL §11.1.1 bir aday açıklama verir: derin düz ağda gradyan, parametreyle çok hızlı değişir ("parçalanmış gradyan", shattered gradients); sonlu adımlı eniyileyici ilerleyemez. Artık bağlantı özdeşliği orijine taşır: *F*'nin ağırlıkları sıfırken blok zaten özdeşliktir (D2L §7.4.1).

> **Sonuç: bozulma.** Derin düz ağ sığ olanı ifade edebilir, ama eniyileyici bulamaz. Kısayol özdeşliği "bedava" yapar; ResNet-34 ResNet-18'i geçer (25,03 ile 27,88).

#### 2. Mimari: kök, dört aşama, seyreltme ve kanal ikiye katlama

Çıkış boyutu formülü (Ders 0001): *H*ₒᵤₜ = ⌊(*H* + 2*p* − *k*)/*s*⌋ + 1. Bunu katman katman uygula:

![Türetme kartı: 2. Mimari: kök, dört aşama, seyreltme ve kanal ikiye katlama](gorsel/k2-tur-02.png)

*Türetme kartı: Mimari: kök, dört aşama, seyreltme ve kanal ikiye katlama (adımlar numaralı).*

**Neden kanal iki katına çıkar?** Bir 3×3 evrişimin MAC sayısı *HW*·9·*C*ᵢₙ*C*ₒᵤₜ'dur (Ders 0001). *C*ᵢₙ = *C*ₒᵤₜ = *C* ise 9*HWC*². Çözünürlük yarıya, kanal iki katına çıkınca:

![Formül: \frac{H}{2}\cdot\frac{W}{2}\cdot 9 \cdot (2C)(2C) = \frac{HW}{4}\cdot 9 \cdot 4C^2 = 9HWC^2 .](gorsel/k2-form-01.png)

Katman başına hesap değişmez. Makale bunu "katman başına zaman karmaşıklığını korumak" diye gerekçelendirir (§3.3). Sonuç: hesap bütün aşamalara kabaca eşit dağılır; derin aşamaların ağırlıkları ise *C*² ile büyüdüğü için parametrelerin çoğu son aşamadadır (bölüm 4'teki tablo).

> **Sonuç: aşama kuralı.** Kök 224'ü 56'ya indirir. Aşama 2, 3, 4'ün ilk bloğu adım 2 ile yarıya indirir ve kanalı iki katına çıkarır; katman başına MAC sabit kalır.

#### 3. Temel blok ve darboğaz blok

**Temel blok** (basic block, ResNet-18/34): iki 3×3 evrişim. Her evrişimden hemen sonra BatchNorm gelir, ReLU BN'den sonradır (§3.4). İkinci ReLU toplamadan *sonra* uygulanır (§3.2, Şekil 2): *y* = ReLU(*F*(*x*) + *x*).

**Darboğaz blok** (bottleneck block, ResNet-50/101/152): 1×1, 3×3, 1×1. İlk 1×1 kanalı daraltır (256 → 64). 3×3 dar temsilde çalışır. Son 1×1 kanalı geri genişletir (64 → 256). Genişleme oranı 4'tür (§4.1 "Deeper Bottleneck Architectures", Şekil 5).

![Temel blok ve darboğaz blok karşılaştırması](gorsel/k2-sek-02.png)

*Şekil 2. Temel blok ve darboğaz blok (ResNet, Şekil 5). İki blok kabaca aynı hesabı yapar. Darboğaz blok dört kat geniş (256) bir temsili taşır ve aynı bütçeyle iki yerine üç katman kullanır.*

**Maliyet (56×56 harita, BN hariç).** Evrişim parametresi *k*²*C*ᵢₙ*C*ₒᵤₜ, MAC ise bunun *H*ₒᵤₜ*W*ₒᵤₜ katıdır.

- Temel blok: 9·64·64 + 9·64·64 = 36 864 + 36 864 = 73 728. MAC: 73 728·3136 = 231 211 008 ≈ 231,2 M.
- Darboğaz: 256·64 + 9·64·64 + 64·256 = 16 384 + 36 864 + 16 384 = 69 632. MAC: 69 632·3136 = 218 365 952 ≈ 218,4 M.

İki blok "benzer zaman karmaşıklığına" sahiptir (§4.1). Kazanç: darboğaz bloğun girdi ve çıkışı 256 kanaldır, yani ağ dört kat geniş bir temsil taşır.

**Darboğazda özdeşlik kısayolu neden önemli?** Kısayol iki yüksek boyutlu ucu (256 ve 256) bağlar. İzdüşüm kullanılsaydı 1×1 evrişim 256·256 = 65 536 parametre eklerdi. Bu, bloğun kendi 69 632 parametresine yakındır; model boyutu ve hesap yaklaşık iki katına çıkardı (§4.1). Bu yüzden ResNet-50/101/152 izdüşümü yalnız boyut değişen yerde kullanır.

**Genel parametre formülleri** (BN'in *γ* ve *β*'sı kanal başına 2 parametre; evrişimlerde sapma yoktur, çünkü ardından BN gelir — Aşama 3, Ders 0016):

![Formül: P_{\text{temel}}(C_{in}, C) = 9C_{in}C + 9C^2 + 4C \;+\; \underbrace{(C_{in}C + 2C)}_{\text{izdüşüm varsa}}](gorsel/k2-form-02.png)

![Formül: P_{\text{darboğaz}}(C_{in}, w) = C_{in}w + 9w^2 + 4w^2 + 12w \;+\; \underbrace{(4wC_{in} + 8w)}_{\text{izdüşüm varsa}}](gorsel/k2-form-03.png)

Darboğazda çıkış 4*w* kanaldır. BN terimi: 2*w* + 2*w* + 2·4*w* = 12*w*. İzdüşüm: *C*ᵢₙ·4*w* ağırlık ve 2·4*w* = 8*w* BN parametresi.

> **Sonuç: iki blok.** Temel blok: iki 3×3. Darboğaz: 1×1 daralt, 3×3, 1×1 genişlet (×4). Aynı MAC bütçesinde darboğaz daha derin ve daha geniş temsil verir; özdeşlik kısayolu bu verimin koşuludur.

#### 4. ResNet-18/34/50/101 katman tablosu

Aşama başına blok sayıları (ResNet, Tablo 1):

![Tablo](gorsel/k2-tab-02.png)

Katman sayımı: kök evrişimi (1) + bloklardaki evrişimler + tam bağlı katman (1). İzdüşüm evrişimleri sayılmaz. Makale FLOP'u "çarpma-toplama" olarak verir (§3.3); yani makaledeki "FLOP" bu derste MAC'tir. Parametreler `torchvision.models` ile ölçüldü; makale ImageNet modelleri için parametre sayısı vermez, ResNet-D makalesi ResNet-50 için "25 M" yazar (Bag of Tricks, Tablo 5).

**Neden ResNet-50'nin MAC'i 3,8 değil 4,09 G?** Bu fark bölüm 6'nın konusudur (adımın yeri). ResNeXt makalesi aynı ResNet-50 için 4,1 G yazar (ResNeXt, Tablo 1); çünkü adımı 3×3'e koyan uygulamayı kullanır (§4).

> **Sonuç: tablo.** Derinlik yalnız aşama başına blok sayısıyla değişir. 50 ve 101 aynı darboğaz bloğu kullanır; fark aşama 3'tedir (6 ile 23 blok).

#### 5. İzdüşüm kısayolunun yeri: A, B, C seçenekleri

Artık blok (ResNet, Denklem 1): *y* = *F*(*x*, {*W*ᵢ}) + *x*. Toplama için *F*(*x*) ile *x* aynı şekilde olmalıdır. Aşama geçişinde bu bozulur: çözünürlük yarıya iner, kanal iki katına çıkar. Makale iki eşleme önerir (§3.3):

- **A, sıfır dolgu.** Kısayol yine özdeşliktir. Adım 2 ile her ikinci satır ve sütun alınır; yeni kanallar sıfırla doldurulur. Parametre eklemez.
- **B, izdüşüm (Denklem 2).** *y* = *F*(*x*, {*W*ᵢ}) + *W*ₛ*x*. *W*ₛ bir 1×1 evrişimdir (adım 2) ve ardından BN gelir. Yalnız boyut değişen bloklarda kullanılır; diğer kısayollar özdeşliktir.
- **C, her yerde izdüşüm.** Bütün kısayollar 1×1 izdüşümdür.

Kodun 4. bölümü ResNet-34 için sayar: A'da ek parametre 0 (düz-34 ile aynı: 21 623 848). B'de 3 izdüşüm ve 173 824 ek parametre. C'de 16 izdüşüm ve 1 092 992 ek parametre. Makale C için "on üç" izdüşümden söz eder (§4.1); bu, B'nin üç izdüşümüne eklenen 16 − 3 = 13 izdüşümdür.

![Tablo](gorsel/k2-tab-03.png)

Kaynak: ResNet, Tablo 3. Makalenin yorumu: B, A'dan biraz iyidir, çünkü A'da sıfırla doldurulan kanallar artık öğrenme yapmaz; o kanallarda kısayol hiçbir şey taşımaz. C, B'den çok az iyidir; bunu fazladan parametrelere bağlar. Farklar küçüktür; demek ki izdüşüm bozulma sorununu çözmek için şart değildir. Bu yüzden makale C'yi bırakır ve ResNet-50/101/152'de B'yi kullanır (Tablo 3 açıklaması). Bugünkü `torchvision` ve `timm` uygulamaları da B'dir.

**Bir ayrıntı:** ResNet-50'nin ilk aşamasında çözünürlük değişmez (adım 1), ama kanal 64'ten 256'ya çıkar. Bu yüzden layer1'in ilk bloğunda da adım 1'li bir izdüşüm vardır (kodun 2. bölümündeki parametre dökümünde görülür).

> **Sonuç: kısayol seçenekleri.** A: sıfır dolgu, parametresiz. B: yalnız boyut değişen blokta 1×1 izdüşüm (standart). C: her blokta izdüşüm; kazanç küçük, maliyet büyük.

#### 6. Adımın yeri: ResNet v1 ve "v1.5" (ResNet-B)

Makalede aşama başındaki darboğaz blok, adım 2'yi ilk 1×1 evrişimde kullanır (Bag of Tricks, §4.1 "path A"). Torch ve sonra `torchvision` adımı 3×3'e taşıdı. Bag of Tricks bu değişikliğe ResNet-B der (§4.2). Gerekçe:

![Türetme kartı: 6. Adımın yeri: ResNet v1 ve "v1.5" (ResNet-B)](gorsel/k2-tur-03.png)

*Türetme kartı: Adımın yeri: ResNet v1 ve "v1.5" (ResNet-B) (adımlar numaralı).*

**Bedeli: MAC.** Aşama 2'nin ilk bloğunu düşün: girdi 256×56×56, darboğaz genişliği 128.

- v1: ilk 1×1 adım 2 ile 28×28'de çalışır: 784·256·128 = 25 690 112.
- ResNet-B: ilk 1×1 adım 1 ile 56×56'da çalışır: 3136·256·128 = 102 760 448.
- 3×3 ve son 1×1 her iki sürümde 28×28 çıkış üretir; MAC'leri aynıdır.
- Fark: (3136 − 784)·256·128 = 2352·32 768 = 77 070 336.

Aşama 3'te: (784 − 196)·512·256 = 588·131 072 = 77 070 336. Aşama 4'te: (196 − 49)·1024·512 = 147·524 288 = 77 070 336. Üç fark aynıdır; bölüm 2'deki "çözünürlük yarı, kanal iki kat" kuralının sonucudur. Toplam 3·77 070 336 = 231 211 008 MAC. Kodun 3. bölümü bunu ölçer: 3,858 G'den 4,089 G'ye. Bag of Tricks Tablo 5'te de ResNet-50 3,8 G, ResNet-50-B 4,1 G'dir.

> **Sonuç: adımın yeri.** Adım 1×1'deyse girdinin 3/4'ü atılır. 3×3'e taşımak bilgi kaybını kaldırır, aşama başına 77 M MAC ekler; ImageNet top-1 yaklaşık 0,5 puan artar (76,21 → 76,66).

#### 7. Bloğun son BatchNorm *γ*'sını sıfır ilklendirme

Bag of Tricks §3.1 "Zero *γ*": artık bloğun son katmanı bir BN'dir: *γx̂* + *β*. Normalde *γ* = 1, *β* = 0 ile başlar. Sezgisel yöntem: blok sonundaki BN'lerin hepsinde *γ* = 0 yap. Ders 0018'de (Aşama 3, §6) artık dalın son katmanını sıfırlamanın genel fikrini gördün. Burada ResNet'e özgü sonucu türetiyoruz.

![Türetme kartı: 7. Bloğun son BatchNorm γ'sını sıfır ilklendirme](gorsel/k2-tur-04.png)

*Türetme kartı: Bloğun son BatchNorm γ'sını sıfır ilklendirme (adımlar numaralı).*

Sonuç: ağ başlangıçta yalnız "kök + 4 izdüşüm bloğu + başlık" kadar derindir; daha sığ bir ağ gibi davranır ve başta kolay eğitilir (Bag of Tricks, §3.1). Eğitim ilerledikçe *γ* değerleri büyür ve bloklar devreye girer. Kodun 6. bölümü ResNet-50'nin 12 izdüşümsüz bloğunda max |*y* − *x*| = 0 ölçer.

**Varyans büyümesi.** UDL §11.4.1'e göre BN'li artık ağda başlangıçta varyans her blokta bir birim artar; ağ katman katman doğrusal büyüyen varyans taşır ve sonraki bloklar görece küçük katkı yapar. *γ* = 1 ile kodun ölçtüğü standart sapmalar aşama içinde artar: aşama 3'te 0,83; 1,00; 1,16; 1,30; 1,44; 1,56. Kareleri 0,69; 1,00; 1,35; 1,69; 2,07; 2,43'tür; ardışık farklar 0,31 ile 0,38 arasındadır, yani varyans yaklaşık doğrusal artar. (Birim değil de yaklaşık 0,35 artmasının nedeni toplamadan sonraki ReLU'dur; UDL'nin incelediği blokta toplamadan sonra ReLU yoktur.) Her aşama başında izdüşüm bloğu varyansı başlangıç düzeyine (std ≈ 0,83) geri indirir. Sıfır *γ* ile standart sapma bütün ağ boyunca 0,58–0,59'da kalır.

Etkisi küçük ama ölçülebilir: Bag of Tricks Tablo 4'te ResNet-50'nin top-1 doğruluğu batch 256'da 76,03'ten 76,19'a, batch 1024'te 75,93'ten 76,37'ye çıkar. Büyük batch ve büyük öğrenme oranında etkisi daha belirgindir.

![ResNet-50 bloklarının çıkış standart sapması, gamma 1 ve gamma 0](gorsel/k2-sek-03.png)

*Şekil 3. ResNet-50, rastgele ilklendirme, eğitim kipi. *γ* = 1 ile blok çıkışının standart sapması her aşama içinde büyür ve aşama başındaki izdüşüm bloğunda düşer. Blok sonu *γ* = 0 ile izdüşümsüz bloklar özdeşlik olduğu için büyüklük sabit kalır.*

> **Sonuç: sıfır γ.** Blok sonu BN'de *γ* = 0 ise *y* = ReLU(*x*) = *x* olur, çünkü *x* ≥ 0. Ağ sığ başlar, kendi derinliğini eğitimde açar.

#### 8. ResNet-C ve ResNet-D

Bag of Tricks §4.2 üç değişikliği art arda uygular (Şekil 2). ResNet-B'yi bölüm 6'da gördük. Diğer ikisi:

**ResNet-C: derin kök.** 7×7, 64, adım 2 evrişimi üç 3×3 ile değişir: 32 (adım 2), 32, 64 kanal. Gerekçe: evrişim maliyeti çekirdek kenarının karesiyle büyür; 7×7, 3×3'ün 49/9 ≈ 5,4 katıdır. Hesabı 112×112 çıkış (12 544 konum) için yap:

- Özgün kök: 12 544·49·3·64 = 118 013 952.
- Derin kök: 12 544·9·(3·32 + 32·32 + 32·64) = 12 544·9·3168 = 357 654 528.
- Fark: +239 640 576 MAC. Kök daha pahalıdır. Alıcı alan 7'den 11'e büyür: 3 + 2·2 + 2·2 = 11, çünkü ilk evrişim adım 2'dir (Ders 0002). Yani 7×7'yi kapsar; araya da iki ReLU girer.

**ResNet-D: kısayolda ortalama havuzlama.** ResNet-B, A yolundaki (blok içi) bilgi kaybını gidermişti. Ama B yolunda (kısayol) hâlâ 1×1, adım 2 evrişim vardır; o da girdinin 3/4'ünü atar (bölüm 6, 1. adım). ResNet-D bu evrişimin önüne 2×2, adım 2 ortalama havuzlama koyar ve evrişimin adımını 1 yapar (§4.2, Şekil 2c).

![Türetme kartı: 8. ResNet-C ve ResNet-D](gorsel/k2-tur-05.png)

*Türetme kartı: ResNet-C ve ResNet-D (adımlar numaralı).*

![Tablo](gorsel/k2-tab-04.png)

Dikkat: "ResNet-50-D" adı üç değişikliğin toplamıdır (B + C + D). `timm`'deki `resnet50d` de böyledir: kodun 1. bölümünde bizim "derin kök + ortalama havuzlu kısayol" modelimiz `timm.create_model("resnet50d")` ile aynı 25 576 264 parametreyi verir ve ağırlıkları birebir yüklenir. Bütün değişiklikler toplam 1 puan kazandırır; eğitim hızı yalnız %3 düşer (§4.3).

![Örnek seyreltme bloğu: özgün, ResNet-B ve ResNet-D](gorsel/k2-sek-04.png)

*Şekil 4. Aşama başındaki örnek seyreltme bloğu (Bag of Tricks, Şekil 1, 2a ve 2c'den yeniden çizildi; BN ve ReLU gösterilmedi). ResNet-B adımı A yolunda 3×3'e taşır. ResNet-D ayrıca B yolunda 1×1'in önüne ortalama havuzlama koyar.*

**Not (müfredat ifadesi).** "Örnek seyreltmeyi 1×1'den 3×3'e taşıma" adımının makaledeki adı ResNet-B'dir; ResNet-D yalnız kısayoldaki ortalama havuzlamadır. Pratikte "ResNet-D" denince üçünün birleşimi kastedilir.

> **Sonuç: ResNet-D.** B: A yolunda adım 3×3'e. C: 7×7 kök yerine üç 3×3. D: kısayolda 2×2 ortalama havuz + 1×1 adım 1. Parametre aynı (~25 M), MAC 3,86 → 4,33 G, top-1 76,21 → 77,16.

#### 9. ResNeXt: kardinalite ve gruplu evrişim

**Böl, dönüştür, birleştir.** ResNeXt (§3.2) basit bir nöronla başlar: Σᵢ₌₁ᴰ *w*ᵢ*x*ᵢ (Denklem 1). Bu iç çarpım üç adımdır: girdiyi tek boyutlu parçalara böl (*x*ᵢ), her parçayı dönüştür (*w*ᵢ*x*ᵢ), topla. ResNeXt, *w*ᵢ*x*ᵢ yerine küçük bir ağ `T_i` koyar (§3.3, Denklem 2 ve 3):

![Formül: \mathcal{F}(x) = \sum_{i=1}^{C} \mathcal{T}_i(x), \qquad y = x + \sum_{i=1}^{C} \mathcal{T}_i(x).](gorsel/k2-form-04.png)

*C* kardinalitedir (cardinality): toplanan dönüşüm sayısı. Bütün `T_i` aynı topolojidedir: 256 → *d* (1×1), *d* → *d* (3×3), *d* → 256 (1×1). ResNeXt-50 (32×4d) şablonunda *C* = 32, *d* = 4.

**Eşdeğerlik (ResNeXt, Şekil 3a = 3b = 3c) ispatı.** Bir konumdaki girdi *x* ∈ ℝ²⁵⁶ olsun. *ρ* ReLU'dur (öğe öğe). *i*. yol: *A*ᵢ ∈ ℝᵈˣ²⁵⁶, 3×3 evrişim *K*ᵢ (*d* → *d*), *B*ᵢ ∈ ℝ²⁵⁶ˣᵈ. `T_i(x) = B_i ρ(K_i * ρ(A_i x))`.

![Türetme kartı: 9. ResNeXt: kardinalite ve gruplu evrişim](gorsel/k2-tur-06.png)

*Türetme kartı: ResNeXt: kardinalite ve gruplu evrişim (adımlar numaralı).*

Kodun 5. bölümü bunu sayıyla doğrular: 32 ayrı yolun toplamı ile gruplu evrişimli biçim arasında en büyük fark 1,49×10⁻⁷ (float32 yuvarlama).

**Derinlik 2 olursa?** İki katmanlı blokta (temel blok) ortada gruplu katman kalmaz: 1. adım ilk katmanı, 3. adım son katmanı yoğun yapar. Sonuç sıradan, daha geniş bir bloktur (ResNeXt, Şekil 4). Kardinalite ancak derinlik en az 3 olduğunda yeni bir şeydir.

![ResNeXt bloğu: otuz iki yol ve gruplu evrişim biçimi](gorsel/k2-sek-05.png)

*Şekil 5. ResNeXt-50 (32×4d) bloğu. (a) 32 özdeş yol (her biri 4 kanallı darboğaz) toplanır. (c) Aynı fonksiyon tek 1×1, 32 gruplu 3×3 ve tek 1×1 ile yazılır (ResNeXt, Şekil 3). Uygulamalar (c) biçimini kullanır.*

**Aynı hesapta kardinalite.** Bir şablonun parametresi (ResNeXt, Denklem 4):

![Formül: P(C, d) = C\cdot(256\, d + 9\, d^2 + d\cdot 256).](gorsel/k2-form-05.png)

*C* = 1, *d* = 64 ResNet'in darboğazıdır: 69 632. *C* = 32, *d* = 4: 32·(1024 + 144 + 1024) = 32·2192 = 70 144. İkisi neredeyse eşittir, ama ResNeXt'in 3×3 katmanı 64 yerine *Cd* = 128 kanal genişliğindedir. Genişlik, gruplama sayesinde 9(*Cd*)²/*C* = 9*Cd*² maliyetle elde edilir. Tablo 2'nin bütün satırları (*C* = 1, 2, 4, 8, 32) yaklaşık 70 bin parametredir; kodun 5. bölümü formülü modülün gerçek sayımıyla eşler.

![Tablo](gorsel/k2-tab-05.png)

Aynı hesapta kardinalite artınca hata düşer. ResNeXt-50'nin eğitim hatası da düşüktür; makale kazancı düzenlileştirmeye değil, daha güçlü temsile bağlar (§5.1). *d* çok küçülünce kazanç doyar; makale *d* ≥ 4 seçer. Ölçülen sayılar: ResNeXt-50 32×4d 25 028 904 parametre ve 4,230 G MAC; ResNet-50 25 557 032 ve 4,089 G. Bu ölçümde 224 girdi ve `torchvision` tanımı kullanıldı; ResNeXt, Tablo 1'de 4,1 ve 4,2 G yazar.

**Uyarı:** Gruplu evrişimin MAC'i *g* kat düşer ama duvar saati süresi aynı oranda düşmez; bellek erişimi azalmaz (Ders 0002; D2L §7.4.5.1). Aynı FLOP'ta ResNeXt-50, ResNet-50'den GPU'da genellikle yavaştır.

> **Sonuç: ResNeXt.** *C* özdeş yolun toplamı = 1×1, *g* = *C* gruplu 3×3, 1×1. Aynı parametre ve FLOP'ta 3×3 katmanı genişler; ImageNet top-1 hatası 23,9'dan 22,2'ye iner.

#### 10. Wide ResNet: genişlik ile derinlik ödünleşimi

Hesap bütçesini artırmanın üç yolu vardır: daha derin (daha çok blok), daha geniş (daha çok kanal), daha çok kardinalite. Wide ResNet (Zagoruyko ve Komodakis, 2016) genişliği seçer. `torchvision`'daki Wide ResNet-50-2, ResNet-50'nin darboğaz genişliğini iki katına çıkarır (`width_per_group=128`): 1×1 katmanların maliyeti 2 kat, 3×3 katmanın maliyeti 2² = 4 kat olur; giriş ve çıkış kanalları (256, 512, 1024, 2048) aynı kalır.

Ölçülen: 68 883 240 parametre (ResNet-50'nin 2,7 katı) ve 11,398 G MAC (2,8 katı). Derinlik 50'de kalır; ağ yalnız genişler.

**Ödünleşim.** ResNeXt Tablo 4 aynı iki kat bütçeyi (yaklaşık 15 G FLOP) üç yolla harcar; ResNet-101 (22,0) tabanına göre top-1 hata:

- Daha derin, ResNet-200: 21,7.
- Daha geniş, ResNet-101 1×100d: 21,3.
- Daha çok kardinalite, ResNeXt-101 2×64d: 20,7; 64×4d: 20,4.

Bu bütçede derinlik en az, genişlik daha çok, kardinalite en çok kazandırır. CIFAR'da da ResNeXt-29 (34,4 M param) %3,65 hata verir; Wide ResNet (36,5 M) %4,17 verir (ResNeXt, Tablo 7). Genişliğin pratik avantajı ise donanımdır: geniş ve sığ ağın katmanları büyük matris çarpımlarıdır; GPU'yu iyi doldurur ve ardışık katman sayısı azdır. Bu yüzden Wide ResNet-50, özellikle orta seviye öznitelikleri zengin ve geniş olduğu için öznitelik çıkarıcı olarak sevilir: PatchCore (Ders 0040) onun aşama 2 ve 3 çıkışlarını kullanır.

> **Sonuç: genişlik.** WRN-50-2: darboğaz iki kat geniş, 68,9 M param, 11,4 G MAC. Aynı bütçede ImageNet'te kardinalite > genişlik > derinlik; genişlik GPU'da verimli ve iyi öznitelik verir.

#### 11. Aynı mimari, farklı reçete: ResNet Strikes Back

Wightman ve arkadaşları (2021) ResNet-50'nin tek katmanını değiştirmeden yalnız eğitim reçetesini yeniledi. ImageNet top-1 doğruluğu %76,1'den %80,4'e çıktı (D2L §7.6, PDF s. 543). %80,4'lük model LAMB eniyileyicisi, 600 epoch ve ikili çapraz entropi kaybıyla eğitildi (D2L §7.6.1). D2L Tablo 7.4 bu dönemin tipik reçetesini özetler: AdamW ya da LAMB, warmup'lı kosinüs çizelgesi, RandAugment, Mixup, CutMix, rastgele silme, etiket yumuşatma, stokastik derinlik, 300–600 epoch ve ağırlıkların üstel hareketli ortalaması. Çoğu Aşama 3'te anlatıldı (Ders 0012, 0013, 0018 §7, 0021, 0022); LAMB ve ağırlık EMA'sı burada yalnız adıyla geçer.

Aynı etkiyi bu makinede indirmeden görebilirsin. `torchvision` ResNet-50 için iki ağırlık sunar; ikisi de aynı 25 557 032 parametreli mimaridir. Kodun 8. bölümü ağırlık kartından okur: `IMAGENET1K_V1` %76,130, `IMAGENET1K_V2` (yeni reçete) %80,858. Bag of Tricks da yalnız eğitim hileleri ve küçük mimari değişiklikleriyle ResNet-50'yi %75,3'ten %79,29'a çıkarır (özet ve Tablo 1).

**Mimari ile reçeteyi ayırmak.** Bir makale "yeni mimarimiz ResNet-50'den 2 puan iyi" diyorsa, ResNet-50 sayısının hangi reçeteden geldiğine bak. 2015 reçeteli 76,1 ile modern reçeteli 80,4 arasında 4,3 puan vardır; bu, birçok "yeni mimari" kazancından büyüktür (D2L §7.6). Adil karşılaştırma için iki model aynı reçeteyle eğitilmelidir. Ders 0007 (ConvNeXt) tam olarak bunu yapar: önce reçeteyi modernleştirir, sonra mimariyi adım adım değiştirir.

> **Sonuç: reçete.** Aynı ResNet-50: 2015 reçetesi %76,1, modern reçete %80,4 (`torchvision` V1/V2: 76,13 / 80,86). Doğruluk farkını mimariye bağlamadan önce reçeteyi eşitle.

#### 12. Omurga olarak ResNet: dört ölçekli öznitelik

Sınıflandırma yalnız C5'i kullanır. Tespit ve bölütleme ise dört aşamanın çıkışını birlikte ister:

![Tablo](gorsel/k2-tab-06.png)

Adım 2ˡ ile *C*ₗ gösterimi FPN'den gelir. Sığ çıkışlar (C2, C3) yüksek çözünürlüklüdür ama anlamsal olarak zayıftır; derin çıkışlar (C4, C5) güçlü anlam taşır ama kabadır. FPN bunları yukarıdan aşağı yol ve yanal bağlantılarla birleştirir (Ders 0015). Küçük nesne yüksek çözünürlük ister; büyük nesne büyük alıcı alan ister. Omurga tam evrişimli olduğu için herhangi bir girdi boyunda çalışır: 512 girdide çıkışlar 128, 64, 32, 16'dır. Kodun 7. bölümü kendi `ozellikler()` yöntemimizi `torchvision`'ın `create_feature_extractor` aracıyla karşılaştırır: fark 0.

> **Sonuç: omurga.** ResNet'in aşama çıkışları C2–C5, adım 4–32 ve kanal 256–2048'dir. Tespit/bölütleme başlıkları bu piramidi kullanır; başlık atılır, gövde kalır.

### Elle örnek

#### A. ResNet-18'in parametrelerini aşama aşama say

Bölüm 3'teki formülü uygula. BN her kanalda 2 parametredir.

![Türetme kartı: A. ResNet-18'in parametrelerini aşama aşama say](gorsel/k2-tur-07.png)

*Türetme kartı: A. ResNet-18'in parametrelerini aşama aşama say (adımlar numaralı).*

Kodun 2. bölümü aynı sayıları basar. Okuma: aşama 4 tek başına 8,39/11,69 ≈ %72 parametredir; kanalın karesiyle büyüyen 3×3 ağırlıkları son aşamada toplanır. Hesap (MAC) ise aşamalara eşit dağılır (bölüm 2).

#### B. Aşama 2'nin ilk darboğaz bloğunda adımın yeri (ResNet-50)

Girdi 256×56×56, *w* = 128, çıkış 512×28×28. MAC = çıkış konumu × *k*² × *C*ᵢₙ × *C*ₒᵤₜ.

![Tablo](gorsel/k2-tab-07.png)

Fark 372 506 624 − 295 436 288 = 77 070 336. Üç aşamada 231 211 008; kodun 3. bölümündeki "v1 → B farkı" satırı bunu birebir ölçer.

#### C. ResNeXt şablonu, *C* = 32, *d* = 4

- Bir yol: 256·4 + 9·4·4 + 4·256 = 1024 + 144 + 1024 = 2192.
- 32 yol: 32·2192 = 70 144. ResNet darboğazı: 69 632. Oran 70 144/69 632 ≈ 1,007.
- Gruplu biçimle aynı sayı: 1×1 256·128 = 32 768; gruplu 3×3 9·128·128/32 = 4608; 1×1 128·256 = 32 768. Toplam 70 144.
- FLOP (56×56): 70 144·3136 ≈ 0,220 G; Tablo 2'deki "~0,22 milyar" ile aynı.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0005_resnet_ailesi.py`. Tek bir `ResNet` sınıfı bütün aileyi kurar: blok türü (temel/darboğaz), kısayol seçeneği (A/B/C), adımın yeri (v1/B), derin kök (C), ortalama havuzlu kısayol (D), kardinalite (ResNeXt), genişlik (WRN), sıfır *γ*, düz ağ ve CIFAR kökü. Alt modül adları `torchvision` ile aynıdır (`conv1`, `bn1`, `layer1`…, `downsample.0`); bu sayede başvuru modelinin ağırlıkları `strict=True` ile yüklenir ve çıktılar karşılaştırılır.

Ortam: Python 3.12, PyTorch 2.15 (CUDA 13.2), torchvision 0.29, timm; GPU RTX 5070 Ti. GPU bölümü `araclar/gpu_calistir.py` sarmalayıcısıyla çalıştırıldı:

```
asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-5/kod/0005_resnet_ailesi.py
```

Kodun bölümleri ve satırların görevi:

- **`conv3x3`, `conv1x1`:** sapmasız evrişimler. Ardından BN geldiği için sapma gereksizdir (Aşama 3, Ders 0016).
- **`KisayolA`:** A seçeneği. `x[:, :, ::2, ::2]` adım 2'yi uygular; `F.pad(x, (0,0,0,0,0,k))` kanal ekseninin sonuna *k* sıfır kanal ekler (son üç çift: genişlik, yükseklik, kanal).
- **`kisayol_kur`:** seçeneğe göre `None` (özdeşlik), A ya da `[1×1, BN]` izdüşüm döndürür. `avg_down=True` (ResNet-D) için `[AvgPool2d(2, 2), 1×1 adım 1, BN]`; `timm` ile aynı sıra (adım 1'de havuz yerine `Identity`).
- **`TemelBlok.forward`:** conv-BN-ReLU, conv-BN, sonra `F.relu(out + kimlik)`; ReLU toplamadan sonradır. `duz=True` ise kısayol eklenmez.
- **`DarbogazBlok`:** `w = int(planes * base_width/64) * groups` (`torchvision` formülü): ResNet-50'de *w* = 64·1·1; ResNeXt 32×4d'de *w* = int(64·4/64)·32 = 128; WRN-50-2'de *w* = 64·2 = 128. `stride_1x1` adımın 1×1'de mi 3×3'te mi olduğunu seçer.
- **`son_bn`:** blok sonu BN'e takma ad. `@property` olarak yazıldı; modül olarak atansaydı `state_dict`'e ikinci kez girer ve `strict` yükleme bozulurdu.
- **`ResNet.__init__`:** kök, dört `_asama` çağrısı (planes 64, 128, 256, 512; adım 1, 2, 2, 2), `fc`; ilklendirme: evrişimler Kaiming normal (`fan_out`, ReLU; Aşama 3, Ders 0015), BN *γ* = 1, *β* = 0; `sifir_gamma=True` ise blok sonu *γ* = 0.
- **`_asama`:** yalnız ilk blok adım 2 alır; `self.cin` bir sonraki bloğun girdi kanalını taşır.
- **`ozellikler`:** C2–C5 sözlüğü (omurga çıkışı). `forward` C5'i küresel ortalama havuzlar ve `fc`'ye verir.
- **`mac_kanca`:** her `Conv2d` için `H_out W_out k_h k_w (C_in/g)C_out`, her `Linear` için *n*ᵢₙ*n*ₒᵤₜ toplar. `mac_flopcounter` aynı sayıyı PyTorch'un `FlopCounterMode` aracıyla bulur (bir MAC = 2 FLOP).
- **Bölüm 5 (biçim a = c):** gruplu ağırlıkların dilimleri (`c1.weight[sl]`, `c2.weight[sl]`, `c3.weight[:, sl]`) tek tek 32 yolu kurar; toplam, gruplu biçimle karşılaştırılır.
- **`blok_std`:** her bloğa kanca takar; çıkışın standart sapmasını ve izdüşümsüz bloklarda max |*y* − *x*| değerini kaydeder.
- **Bölüm 9 (eğitim):** CIFAR-10'dan tohumlu rastgele 10 000 eğitim örneği, 10 000 test örneği. Bütün veri GPU'da tutulur. `artir`: 4 piksel sıfır dolgu, rastgele 32×32 kırpma (gelişmiş indeksleme ile örnek başına), yatay çevirme. CIFAR kökü (`cifar_kok=True`): tek 3×3 adım 1, havuzlama yok; 32×32 girdi çok küçük olduğu için. SGD (momentum 0,9, ağırlık sönümü 5×10⁻⁴ yalnız `ndim >= 2` tensörlerde; Aşama 3, Ders 0012), 1 epoch warmup + kosinüs (Ders 0013), AMP float16 + `GradScaler` (Ders 0027), `channels_last` bellek düzeni, 10 epoch, batch 128. Beş deney aynı tohumla aynı veri sırasını görür.

```
"""Ders 0005 — ResNet ailesi: ResNet, ResNet-D, ResNeXt.

Bölümler:
  1. Sıfırdan ResNet (temel blok, darboğaz blok, A/B/C kısayolu, ResNet-D, ResNeXt, Wide ResNet)
     ve torchvision / timm ile parametre, çıktı ve aşama şekli karşılaştırması
  2. ResNet-18'in elle sayılan parametreleri (aşama aşama)
  3. MAC sayımı: kanca ile analitik sayım, FlopCounterMode ile karşılaştırma; v1 / v1.5 / D farkı
  4. Kısayol seçenekleri A, B, C: ResNet-34 parametre sayısı
  5. Blok maliyeti: temel blok, darboğaz blok, ResNeXt şablonu (Tablo 2) ve üç biçimin eşitliği
  6. Sıfır gamma: blok başta özdeşlik olur; aktivasyon büyüklüğü blok blok
  7. Çok ölçekli öznitelik çıkışı (C2-C5) ve torchvision ile eşitlik
  8. Aynı mimari, farklı reçete: torchvision ağırlık kartındaki doğruluk (indirme yok)
  9. GPU: CIFAR-10 alt kümesinde düz-18/34, ResNet-18/34 ve sıfır gammalı ResNet-18 kısa eğitimi
Çalıştırma (GPU bölümü için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-5/kod/0005_resnet_ailesi.py
Tohum sabit. Toplam süre birkaç dakika.
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                          # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.flop_counter import FlopCounterMode
from torchvision.models.feature_extraction import create_feature_extractor

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri"
torch.manual_seed(0)                           # tohum sabit
torch.set_num_threads(8)


# ---------------------------------------------------------------------------
# 1. Sıfırdan ResNet
# ---------------------------------------------------------------------------
def conv3x3(cin, cout, stride=1, groups=1):
    # 3x3 evrişim; dolgu 1 olduğu için adım 1'de uzamsal boyut korunur. Sapma yok: ardından BN gelir.
    return nn.Conv2d(cin, cout, 3, stride, 1, groups=groups, bias=False)


def conv1x1(cin, cout, stride=1):
    # 1x1 evrişim: her konumda kanal karıştırma (doğrusal katman).
    return nn.Conv2d(cin, cout, 1, stride, 0, bias=False)


class KisayolA(nn.Module):
    """Makalenin A seçeneği: parametresiz kısayol. Adım 2 ile seyreltir, yeni kanalları sıfırla doldurur."""
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.cin, self.cout, self.stride = cin, cout, stride

    def forward(self, x):
        if self.stride > 1:
            x = x[:, :, ::self.stride, ::self.stride]          # her ikinci satır ve sütun
        return F.pad(x, (0, 0, 0, 0, 0, self.cout - self.cin))  # kanal ekseninde sona sıfır ekle


def kisayol_kur(cin, cout, stride, secenek, avg_down):
    """Bloğun kısayolu. None = özdeşlik.
    secenek 'A': boyut değişirse KisayolA; 'B': boyut değişirse 1x1 izdüşüm; 'C': her blokta izdüşüm.
    avg_down (ResNet-D): adım 2'li izdüşümden önce 2x2 ortalama havuzlama, 1x1 evrişimin adımı 1."""
    boyut_degisir = stride != 1 or cin != cout
    if secenek == "A":
        return KisayolA(cin, cout, stride) if boyut_degisir else None
    if secenek == "B" and not boyut_degisir:
        return None
    if avg_down:                       # timm düzeni: [havuz ya da Identity, 1x1, BN]
        havuz = (nn.AvgPool2d(stride, stride, ceil_mode=True, count_include_pad=False)
                 if stride > 1 else nn.Identity())
        return nn.Sequential(havuz, conv1x1(cin, cout), nn.BatchNorm2d(cout))
    return nn.Sequential(conv1x1(cin, cout, stride), nn.BatchNorm2d(cout))


class TemelBlok(nn.Module):
    """ResNet-18/34 bloğu: 3x3 -> BN -> ReLU -> 3x3 -> BN, sonra kısayolla topla ve ReLU."""
    genisleme = 1

    def __init__(self, cin, planes, stride, downsample, duz=False, **_):
        super().__init__()
        self.conv1, self.bn1 = conv3x3(cin, planes, stride), nn.BatchNorm2d(planes)
        self.conv2, self.bn2 = conv3x3(planes, planes), nn.BatchNorm2d(planes)
        self.downsample, self.duz = downsample, duz

    @property
    def son_bn(self):                                            # sıfır gamma bu BN'e uygulanır
        return self.bn2

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.duz:                                             # düz ağ: kısayol yok
            return F.relu(out)
        kimlik = x if self.downsample is None else self.downsample(x)
        return F.relu(out + kimlik)                              # toplamadan SONRA ReLU (Denklem 1)


class DarbogazBlok(nn.Module):
    """ResNet-50/101/152 bloğu: 1x1 (daralt) -> 3x3 -> 1x1 (genişlet, x4).
    stride_1x1=True: adım ilk 1x1'de (makale, 'v1'); False: adım 3x3'te (torchvision, 'ResNet-B').
    groups>1: ResNeXt (3x3 gruplu). base_width: grup başına kanal (ResNeXt d, Wide ResNet 128)."""
    genisleme = 4

    def __init__(self, cin, planes, stride, downsample, duz=False, groups=1, base_width=64,
                 stride_1x1=False):
        super().__init__()
        w = int(planes * (base_width / 64.0)) * groups           # darboğaz genişliği (torchvision formülü)
        s1, s3 = (stride, 1) if stride_1x1 else (1, stride)
        self.conv1, self.bn1 = conv1x1(cin, w, s1), nn.BatchNorm2d(w)
        self.conv2, self.bn2 = conv3x3(w, w, s3, groups), nn.BatchNorm2d(w)
        self.conv3, self.bn3 = conv1x1(w, planes * 4), nn.BatchNorm2d(planes * 4)
        self.downsample, self.duz = downsample, duz

    @property
    def son_bn(self):
        return self.bn3

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.duz:
            return F.relu(out)
        kimlik = x if self.downsample is None else self.downsample(x)
        return F.relu(out + kimlik)


class ResNet(nn.Module):
    def __init__(self, blok, katmanlar, siniflar=1000, groups=1, width_per_group=64, secenek="B",
                 stride_1x1=False, derin_kok=False, avg_down=False, duz=False, sifir_gamma=False,
                 cifar_kok=False):
        super().__init__()
        # --- kök (stem): 224 -> 56, kanal 3 -> 64
        if cifar_kok:                       # 32x32 girdi için: tek 3x3, adım 1, havuzlama yok
            self.conv1, self.maxpool = conv3x3(3, 64), nn.Identity()
        elif derin_kok:                     # ResNet-C: üç 3x3 (32, 32, 64), ilki adım 2
            self.conv1 = nn.Sequential(conv3x3(3, 32, 2), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                                       conv3x3(32, 32), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                                       conv3x3(32, 64))
            self.maxpool = nn.MaxPool2d(3, 2, 1)
        else:                               # özgün kök: 7x7, 64, adım 2 + 3x3 en büyük havuzlama, adım 2
            self.conv1, self.maxpool = nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.MaxPool2d(3, 2, 1)
        self.bn1 = nn.BatchNorm2d(64)
        self.cin = 64
        ayar = dict(duz=duz, groups=groups, base_width=width_per_group, stride_1x1=stride_1x1)
        # --- dört aşama: planes 64, 128, 256, 512; ilk aşama adım 1, diğerleri adım 2
        self.layer1 = self._asama(blok, 64, katmanlar[0], 1, secenek, avg_down, ayar)
        self.layer2 = self._asama(blok, 128, katmanlar[1], 2, secenek, avg_down, ayar)
        self.layer3 = self._asama(blok, 256, katmanlar[2], 2, secenek, avg_down, ayar)
        self.layer4 = self._asama(blok, 512, katmanlar[3], 2, secenek, avg_down, ayar)
        self.fc = nn.Linear(512 * blok.genisleme, siniflar)
        # --- ilklendirme: Kaiming (fan_out), BN gamma=1 beta=0; istenirse blok sonu gamma=0
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        if sifir_gamma:
            for m in self.modules():
                if isinstance(m, (TemelBlok, DarbogazBlok)):
                    nn.init.zeros_(m.son_bn.weight)

    def _asama(self, blok, planes, n, stride, secenek, avg_down, ayar):
        cout = planes * blok.genisleme
        bloklar = []
        for i in range(n):
            s = stride if i == 0 else 1                          # yalnız aşamanın ilk bloğu seyreltir
            ds = None if ayar["duz"] else kisayol_kur(self.cin, cout, s, secenek, avg_down)
            bloklar.append(blok(self.cin, planes, s, ds, **ayar))
            self.cin = cout
        return nn.Sequential(*bloklar)

    def ozellikler(self, x):
        """Çok ölçekli çıkış: C2..C5 (adım 4, 8, 16, 32)."""
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return {"C2": c2, "C3": c3, "C4": c4, "C5": c5}

    def forward(self, x):
        c5 = self.ozellikler(x)["C5"]
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(c5, 1), 1))   # küresel ortalama havuzlama


def say(m):
    return sum(p.numel() for p in m.parameters())


TB, DB = TemelBlok, DarbogazBlok
MODELLER = {   # ad: (bizim kurucu, başvuru kurucu)
    "resnet18": (lambda: ResNet(TB, [2, 2, 2, 2]), torchvision.models.resnet18),
    "resnet34": (lambda: ResNet(TB, [3, 4, 6, 3]), torchvision.models.resnet34),
    "resnet50": (lambda: ResNet(DB, [3, 4, 6, 3]), torchvision.models.resnet50),
    "resnet101": (lambda: ResNet(DB, [3, 4, 23, 3]), torchvision.models.resnet101),
    "resnext50_32x4d": (lambda: ResNet(DB, [3, 4, 6, 3], groups=32, width_per_group=4),
                        torchvision.models.resnext50_32x4d),
    "wide_resnet50_2": (lambda: ResNet(DB, [3, 4, 6, 3], width_per_group=128),
                        torchvision.models.wide_resnet50_2),
    "resnet50d (timm)": (lambda: ResNet(DB, [3, 4, 6, 3], derin_kok=True, avg_down=True),
                         lambda: timm.create_model("resnet50d", pretrained=False)),
}

print("=== 1. Sıfırdan ResNet ailesi ve başvuru kitaplığı (224x224, eval kipi) ===")
x224 = torch.randn(2, 3, 224, 224)
for ad, (biz_f, ref_f) in MODELLER.items():
    biz, ref = biz_f().eval(), ref_f().eval()
    sonuc = biz.load_state_dict(ref.state_dict(), strict=True)   # aynı adlar, aynı şekiller
    with torch.no_grad():
        fark = (biz(x224) - ref(x224)).abs().max().item()
    print(f"{ad:18s} param biz={say(biz):>11,d}  başvuru={say(ref):>11,d}  "
          f"eşit={say(biz) == say(ref)}  strict yükleme={str(sonuc)=='<All keys matched successfully>'}  "
          f"çıktı farkı={fark:.1e}")

print("\nResNet-50 aşama çıkış şekilleri (girdi 1x3x224x224):")
r50 = MODELLER["resnet50"][0]().eval()
with torch.no_grad():
    x = torch.randn(1, 3, 224, 224)
    kok = r50.conv1(x)
    print("  conv1 (7x7, s2)      ", tuple(kok.shape))
    kok = r50.maxpool(F.relu(r50.bn1(kok)))
    print("  maxpool (3x3, s2)    ", tuple(kok.shape))
    for ad, t in r50.ozellikler(x).items():
        print(f"  {ad} (adım {224 // t.shape[-1]:2d})        ", tuple(t.shape))
    print("  fc                   ", tuple(r50(x).shape))

# ---------------------------------------------------------------------------
# 2. ResNet-18 parametreleri aşama aşama (elle hesapla karşılaştır)
# ---------------------------------------------------------------------------
print("\n=== 2. ResNet-18 parametreleri aşama aşama ===")
r18 = MODELLER["resnet18"][0]()
parcalar = {"conv1+bn1": say(r18.conv1) + say(r18.bn1), "layer1": say(r18.layer1),
            "layer2": say(r18.layer2), "layer3": say(r18.layer3), "layer4": say(r18.layer4),
            "fc": say(r18.fc)}
for k, v in parcalar.items():
    print(f"  {k:10s} {v:>10,d}")
print(f"  {'toplam':10s} {sum(parcalar.values()):>10,d}")
print("  layer2 ilk blok:", say(r18.layer2[0]), " ikinci blok:", say(r18.layer2[1]),
      " izdüşüm (1x1+BN):", say(r18.layer2[0].downsample))


# ---------------------------------------------------------------------------
# 3. MAC sayımı
# ---------------------------------------------------------------------------
def mac_kanca(model, girdi):
    """Her Conv2d ve Linear için MAC = H_out W_out k_h k_w (C_in/g) C_out ; Linear: in*out."""
    toplam = [0]

    def kanca(m, inp, out):
        if isinstance(m, nn.Conv2d):
            kh, kw = m.kernel_size
            toplam[0] += out.shape[2] * out.shape[3] * kh * kw * (m.in_channels // m.groups) * m.out_channels
        elif isinstance(m, nn.Linear):
            toplam[0] += m.in_features * m.out_features
    tutamaklar = [m.register_forward_hook(kanca) for m in model.modules()
                  if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model(girdi)
    for t in tutamaklar:
        t.remove()
    return toplam[0]


def mac_flopcounter(model, girdi):
    sayac = FlopCounterMode(display=False)
    with sayac, torch.no_grad():
        model(girdi)
    return sayac.get_total_flops() // 2          # FlopCounterMode bir MAC'i 2 FLOP sayar


print("\n=== 3. MAC (çarpma-toplama) sayısı, 1x3x224x224 ===")
x1 = torch.randn(1, 3, 224, 224)
mac_modeller = {
    "ResNet-18": MODELLER["resnet18"][0],
    "ResNet-34": MODELLER["resnet34"][0],
    "ResNet-50 v1 (adım 1x1'de)": lambda: ResNet(DB, [3, 4, 6, 3], stride_1x1=True),
    "ResNet-50 (adım 3x3'te, B)": MODELLER["resnet50"][0],
    "ResNet-50-D (B+C+D)": MODELLER["resnet50d (timm)"][0],
    "ResNet-101": MODELLER["resnet101"][0],
    "ResNeXt-50 32x4d": MODELLER["resnext50_32x4d"][0],
    "Wide ResNet-50-2": MODELLER["wide_resnet50_2"][0],
}
mac_tablo = {}
for ad, f in mac_modeller.items():
    m = f().eval()
    a, b = mac_kanca(m, x1), mac_flopcounter(m, x1)
    mac_tablo[ad] = (say(m), a)
    print(f"{ad:28s} param={say(m) / 1e6:6.2f} M  MAC(kanca)={a / 1e9:6.3f} G  "
          f"MAC(FlopCounter)={b / 1e9:6.3f} G  eşit={a == b}")
fark = mac_tablo["ResNet-50 (adım 3x3'te, B)"][1] - mac_tablo["ResNet-50 v1 (adım 1x1'de)"][1]
print(f"v1 -> B farkı: {fark:,d} MAC  (üç aşama x 77,070,336 = {3 * 77070336:,d})")
fark_d = mac_tablo["ResNet-50-D (B+C+D)"][1] - mac_tablo["ResNet-50 (adım 3x3'te, B)"][1]
print(f"B -> D farkı: {fark_d:,d} MAC  (derin kök 357,654,528 - 7x7 kök 118,013,952 = {357654528 - 118013952:,d})")

# ---------------------------------------------------------------------------
# 4. Kısayol seçenekleri A, B, C (ResNet-34)
# ---------------------------------------------------------------------------
print("\n=== 4. ResNet-34 kısayol seçenekleri ===")
duz34 = ResNet(TB, [3, 4, 6, 3], duz=True)
for s in "ABC":
    m = ResNet(TB, [3, 4, 6, 3], secenek=s)
    izdusum = sum(1 for mm in m.modules() if isinstance(mm, nn.Sequential) and
                  any(isinstance(c, nn.Conv2d) and c.kernel_size == (1, 1) for c in mm))
    with torch.no_grad():
        cikis = m.eval()(torch.randn(1, 3, 224, 224)).shape
    print(f"Seçenek {s}: param={say(m):>11,d}  düz-34'e göre ek={say(m) - say(duz34):>9,d}  "
          f"izdüşüm sayısı={izdusum:2d}  çıktı={tuple(cikis)}")
print(f"Düz-34   : param={say(duz34):>11,d}")

# ---------------------------------------------------------------------------
# 5. Blok maliyeti ve ResNeXt şablonu
# ---------------------------------------------------------------------------
print("\n=== 5. Blok maliyeti (56x56 harita, yalnız evrişim ağırlıkları) ===")
temel = TemelBlok(64, 64, 1, None)
darb = DarbogazBlok(256, 64, 1, None)
for ad, b in [("temel blok 64-64", temel), ("darboğaz 256-64-256", darb)]:
    w = sum(m.weight.numel() for m in b.modules() if isinstance(m, nn.Conv2d))
    print(f"{ad:22s} evrişim param={w:>7,d}  MAC={w * 56 * 56 / 1e6:7.2f} M")

print("\nResNeXt şablonu, conv2 aşaması (Tablo 2): C*(256d + 9d^2 + 256d)")
for C, d in [(1, 64), (2, 40), (4, 24), (8, 14), (32, 4)]:
    formul = C * (256 * d + 9 * d * d + d * 256)
    blok = DarbogazBlok(256, 64, 1, None, groups=C, base_width=d)
    w = sum(m.weight.numel() for m in blok.modules() if isinstance(m, nn.Conv2d))
    print(f"  C={C:2d} d={d:2d}  gruplu 3x3 genişliği={C * d:3d}  formül={formul:>6,d}  "
          f"modül={w:>6,d}  FLOP(x56x56)={formul * 3136 / 1e9:.3f} G")

# Şekil 3: (a) C ayrı yolun toplamı ile (c) gruplu evrişim aynı fonksiyon (BN ve ReLU hariç doğrusal kısım + ReLU)
print("\nResNeXt biçim (a) = biçim (c) denetimi (C=32, d=4, 256 kanal, 14x14):")
torch.manual_seed(1)
C, d = 32, 4
xa = torch.randn(2, 256, 14, 14)
c1 = nn.Conv2d(256, C * d, 1, bias=False)
c2 = nn.Conv2d(C * d, C * d, 3, 1, 1, groups=C, bias=False)
c3 = nn.Conv2d(C * d, 256, 1, bias=False)
with torch.no_grad():
    y_c = c3(F.relu(c2(F.relu(c1(xa)))))                       # biçim (c)
    y_a = torch.zeros_like(y_c)
    for i in range(C):                                          # biçim (a): T_i(x) yollarının toplamı
        sl = slice(i * d, (i + 1) * d)
        h = F.relu(F.conv2d(xa, c1.weight[sl]))                 # 256 -> d (yolun 1x1'i)
        h = F.relu(F.conv2d(h, c2.weight[sl], padding=1))       # d -> d (yolun 3x3'ü)
        y_a += F.conv2d(h, c3.weight[:, sl])                    # d -> 256 (yolun 1x1'i), topla
print(f"  max |y_a - y_c| = {(y_a - y_c).abs().max().item():.2e}   (ölçek: max|y| = {y_c.abs().max().item():.2f})")

# ---------------------------------------------------------------------------
# 6. Sıfır gamma
# ---------------------------------------------------------------------------
print("\n=== 6. Sıfır gamma (ResNet-50, eğitim kipi, batch 8, 224x224) ===")


def blok_std(model, x):
    stdler, kimlik_farki = [], []

    def kanca(m, inp, out):
        stdler.append(out.float().std().item())
        if m.downsample is None:                               # boyut değişmeyen blok
            kimlik_farki.append((out - inp[0]).abs().max().item())
    tut = [m.register_forward_hook(kanca) for m in model.modules() if isinstance(m, (TB, DB))]
    with torch.no_grad():
        model(x)
    for t in tut:
        t.remove()
    return stdler, kimlik_farki


torch.manual_seed(0)
x8 = torch.randn(8, 3, 224, 224)
torch.manual_seed(0)
m_bir = ResNet(DB, [3, 4, 6, 3]).train()
torch.manual_seed(0)
m_sifir = ResNet(DB, [3, 4, 6, 3], sifir_gamma=True).train()
std_bir, _ = blok_std(m_bir, x8)
std_sifir, kf = blok_std(m_sifir, x8)
print("  blok:            ", " ".join(f"{i + 1:5d}" for i in range(16)))
print("  std (gamma=1):   ", " ".join(f"{s:5.2f}" for s in std_bir))
print("  std (sıfır gamma)", " ".join(f"{s:5.2f}" for s in std_sifir))
print(f"  sıfır gamma: boyut değişmeyen {len(kf)} blokta max |blok(x) - x| = {max(kf):.1e}")
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(range(1, 17), std_bir, "o-", label="γ = 1 (varsayılan)")
ax.plot(range(1, 17), std_sifir, "s-", label="blok sonu γ = 0")
for s in (3.5, 7.5, 13.5):
    ax.axvline(s, color="gray", lw=0.8, ls=":")
ax.set_xlabel("blok (ResNet-50, 16 darboğaz blok; noktalı çizgi = aşama sınırı)")
ax.set_ylabel("blok çıkışının std'si")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0005_sifir_gamma.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------------------
# 7. Çok ölçekli öznitelik çıkışı
# ---------------------------------------------------------------------------
print("\n=== 7. Çok ölçekli öznitelik çıkışı (omurga) ===")
tv50 = torchvision.models.resnet50().eval()
biz50 = MODELLER["resnet50"][0]().eval()
biz50.load_state_dict(tv50.state_dict())
cikarici = create_feature_extractor(tv50, return_nodes={"layer1": "C2", "layer2": "C3",
                                                        "layer3": "C4", "layer4": "C5"})
for boy in (224, 512):
    xx = torch.randn(1, 3, boy, boy)
    with torch.no_grad():
        a, b = biz50.ozellikler(xx), cikarici(xx)
    satir = "  ".join(f"{k}:{tuple(a[k].shape[1:])} s={boy // a[k].shape[-1]}" for k in a)
    fark = max((a[k] - b[k]).abs().max().item() for k in a)
    print(f"  girdi {boy}: {satir}  fark={fark:.1e}")

# ---------------------------------------------------------------------------
# 8. Aynı mimari, farklı reçete (torchvision ağırlık kartı; ağırlık indirilmez)
# ---------------------------------------------------------------------------
print("\n=== 8. Aynı mimari, farklı reçete (torchvision ağırlık kartı) ===")
from torchvision.models import ResNet50_Weights, ResNet18_Weights   # noqa: E402
for w in (ResNet18_Weights.IMAGENET1K_V1, ResNet50_Weights.IMAGENET1K_V1, ResNet50_Weights.IMAGENET1K_V2):
    print(f"  {str(w):34s} top-1={w.meta['_metrics']['ImageNet-1K']['acc@1']:.3f}  "
          f"param={w.meta['num_params']:,d}")

# ---------------------------------------------------------------------------
# 9. GPU: CIFAR-10 alt kümesinde kısa eğitim
# ---------------------------------------------------------------------------
print("\n=== 9. CIFAR-10 alt kümesi: düz ağ ve artık ağ ===")
cihaz = "cuda"
egitim = torchvision.datasets.CIFAR10(root=str(VERI), train=True, download=False)
test = torchvision.datasets.CIFAR10(root=str(VERI), train=False, download=False)
g = torch.Generator().manual_seed(0)
secim = torch.randperm(len(egitim.data), generator=g)[:10000]          # 10 bin eğitim örneği
ORT = torch.tensor([0.4914, 0.4822, 0.4465], device=cihaz).view(1, 3, 1, 1)
SS = torch.tensor([0.2470, 0.2435, 0.2616], device=cihaz).view(1, 3, 1, 1)


def tensore(veri, etiket):
    x = torch.tensor(veri, device=cihaz).permute(0, 3, 1, 2).float().div(255)
    return (x - ORT) / SS, torch.tensor(etiket, device=cihaz)


Xtr, Ytr = tensore(egitim.data[secim.numpy()], np.array(egitim.targets)[secim.numpy()])
Xte, Yte = tensore(test.data, test.targets)
print(f"eğitim {tuple(Xtr.shape)}  test {tuple(Xte.shape)}  sınıf sayıları (eğitim): "
      f"{torch.bincount(Ytr).tolist()}")


def artir(x, gen):
    """GPU'da veri artırma: 4 piksel sıfır dolgu + rastgele 32x32 kırpma + yatay çevirme."""
    B = x.shape[0]
    xp = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (B,), device=cihaz, generator=gen)
    j = torch.randint(0, 9, (B,), device=cihaz, generator=gen)
    ar = torch.arange(32, device=cihaz)
    sat = (i[:, None] + ar)[:, None, :, None]                  # (B,1,32,1)
    sut = (j[:, None] + ar)[:, None, None, :]                  # (B,1,1,32)
    x = xp[torch.arange(B, device=cihaz)[:, None, None, None],
           torch.arange(3, device=cihaz)[None, :, None, None], sat, sut]
    cevir = torch.rand(B, device=cihaz, generator=gen) < 0.5
    return torch.where(cevir[:, None, None, None], x.flip(3), x)


def degerlendir(model):
    model.eval()
    dogru = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for k in range(0, len(Xte), 1000):
            dogru += (model(Xte[k:k + 1000]).argmax(1) == Yte[k:k + 1000]).sum().item()
    return dogru / len(Xte)


def egit(ad, model, epoch=10, batch=128, lr=0.1):
    torch.manual_seed(0)
    gen = torch.Generator(device=cihaz).manual_seed(0)
    model = model.to(cihaz).to(memory_format=torch.channels_last)
    karar = [p for p in model.parameters() if p.ndim >= 2]
    karar_yok = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.SGD([{"params": karar, "weight_decay": 5e-4},
                           {"params": karar_yok, "weight_decay": 0.0}], lr=lr, momentum=0.9)
    adim_sayisi = epoch * (len(Xtr) // batch)
    isinma = len(Xtr) // batch                                    # 1 epoch doğrusal warmup
    cizelge = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / isinma if t < isinma else
        0.5 * (1 + np.cos(np.pi * (t - isinma) / (adim_sayisi - isinma))))
    olcek = torch.amp.GradScaler()
    gecmis = {"kayip": [], "egitim_hata": [], "test_hata": []}
    torch.cuda.synchronize()
    bas = time.time()
    for ep in range(epoch):
        model.train()
        sira = torch.randperm(len(Xtr), device=cihaz, generator=gen)
        top_kayip, top_yanlis, n = 0.0, 0, 0
        for k in range(0, len(Xtr) - batch + 1, batch):         # son eksik batch atılır
            idx = sira[k:k + batch]
            xb = artir(Xtr[idx], gen).contiguous(memory_format=torch.channels_last)
            yb = Ytr[idx]
            with torch.autocast("cuda", dtype=torch.float16):
                cikis = model(xb)
                kayip = F.cross_entropy(cikis, yb)
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward()
            olcek.step(opt)
            olcek.update()
            cizelge.step()
            top_kayip += kayip.item() * batch
            top_yanlis += (cikis.argmax(1) != yb).sum().item()
            n += batch
        gecmis["kayip"].append(top_kayip / n)
        gecmis["egitim_hata"].append(top_yanlis / n)
        gecmis["test_hata"].append(1 - degerlendir(model))
    torch.cuda.synchronize()
    sure = time.time() - bas
    print(f"{ad:22s} param={say(model):>10,d}  son eğitim kaybı={gecmis['kayip'][-1]:.4f}  "
          f"eğitim hatası={100 * gecmis['egitim_hata'][-1]:5.2f}%  test doğruluğu="
          f"{100 * (1 - gecmis['test_hata'][-1]):5.2f}%  süre={sure:5.1f} s")
    print(f"{'':22s} epoch kaybı: " + " ".join(f"{v:.3f}" for v in gecmis["kayip"]))
    return gecmis


torch.cuda.reset_peak_memory_stats()
deneyler = {
    "düz-18": lambda: ResNet(TB, [2, 2, 2, 2], siniflar=10, cifar_kok=True, duz=True),
    "düz-34": lambda: ResNet(TB, [3, 4, 6, 3], siniflar=10, cifar_kok=True, duz=True),
    "ResNet-18": lambda: ResNet(TB, [2, 2, 2, 2], siniflar=10, cifar_kok=True),
    "ResNet-34": lambda: ResNet(TB, [3, 4, 6, 3], siniflar=10, cifar_kok=True),
    "ResNet-18 + sıfır γ": lambda: ResNet(TB, [2, 2, 2, 2], siniflar=10, cifar_kok=True, sifir_gamma=True),
}
sonuclar = {}
for ad, f in deneyler.items():
    torch.manual_seed(0)
    sonuclar[ad] = egit(ad, f())
print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
stiller = {"düz-18": ("C1", "--"), "düz-34": ("C3", "--"), "ResNet-18": ("C1", "-"),
           "ResNet-34": ("C3", "-"), "ResNet-18 + sıfır γ": ("C2", ":")}
ep = np.arange(1, 11)
for ad, g_ in sonuclar.items():
    renk, cizgi = stiller[ad]
    axs[0].plot(ep, g_["kayip"], color=renk, ls=cizgi, label=ad)
    axs[1].plot(ep, 100 * np.array(g_["test_hata"]), color=renk, ls=cizgi, label=ad)
axs[0].set_ylabel("eğitim kaybı (epoch ortalaması)")
axs[1].set_ylabel("test hatası (%)")
for a in axs:
    a.set_xlabel("epoch")
    a.grid(alpha=0.3)
axs[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0005_duz_artik_egitim.png", dpi=130)
plt.close(fig)
print("PNG: 0005_sifir_gamma.png, 0005_duz_artik_egitim.png")
```

Çıktı (bu makinede, tam ve değiştirilmeden):

```
=== 1. Sıfırdan ResNet ailesi ve başvuru kitaplığı (224x224, eval kipi) ===
resnet18           param biz= 11,689,512  başvuru= 11,689,512  eşit=True  strict yükleme=True  çıktı farkı=0.0e+00
resnet34           param biz= 21,797,672  başvuru= 21,797,672  eşit=True  strict yükleme=True  çıktı farkı=0.0e+00
resnet50           param biz= 25,557,032  başvuru= 25,557,032  eşit=True  strict yükleme=True  çıktı farkı=0.0e+00
resnet101          param biz= 44,549,160  başvuru= 44,549,160  eşit=True  strict yükleme=True  çıktı farkı=0.0e+00
resnext50_32x4d    param biz= 25,028,904  başvuru= 25,028,904  eşit=True  strict yükleme=True  çıktı farkı=0.0e+00
wide_resnet50_2    param biz= 68,883,240  başvuru= 68,883,240  eşit=True  strict yükleme=True  çıktı farkı=0.0e+00
resnet50d (timm)   param biz= 25,576,264  başvuru= 25,576,264  eşit=True  strict yükleme=True  çıktı farkı=0.0e+00

ResNet-50 aşama çıkış şekilleri (girdi 1x3x224x224):
  conv1 (7x7, s2)       (1, 64, 112, 112)
  maxpool (3x3, s2)     (1, 64, 56, 56)
  C2 (adım  4)         (1, 256, 56, 56)
  C3 (adım  8)         (1, 512, 28, 28)
  C4 (adım 16)         (1, 1024, 14, 14)
  C5 (adım 32)         (1, 2048, 7, 7)
  fc                    (1, 1000)

=== 2. ResNet-18 parametreleri aşama aşama ===
  conv1+bn1       9,536
  layer1        147,968
  layer2        525,568
  layer3      2,099,712
  layer4      8,393,728
  fc            513,000
  toplam     11,689,512
  layer2 ilk blok: 230144  ikinci blok: 295424  izdüşüm (1x1+BN): 8448

=== 3. MAC (çarpma-toplama) sayısı, 1x3x224x224 ===
ResNet-18                    param= 11.69 M  MAC(kanca)= 1.814 G  MAC(FlopCounter)= 1.814 G  eşit=True
ResNet-34                    param= 21.80 M  MAC(kanca)= 3.664 G  MAC(FlopCounter)= 3.664 G  eşit=True
ResNet-50 v1 (adım 1x1'de)   param= 25.56 M  MAC(kanca)= 3.858 G  MAC(FlopCounter)= 3.858 G  eşit=True
ResNet-50 (adım 3x3'te, B)   param= 25.56 M  MAC(kanca)= 4.089 G  MAC(FlopCounter)= 4.089 G  eşit=True
ResNet-50-D (B+C+D)          param= 25.58 M  MAC(kanca)= 4.329 G  MAC(FlopCounter)= 4.329 G  eşit=True
ResNet-101                   param= 44.55 M  MAC(kanca)= 7.801 G  MAC(FlopCounter)= 7.801 G  eşit=True
ResNeXt-50 32x4d             param= 25.03 M  MAC(kanca)= 4.230 G  MAC(FlopCounter)= 4.230 G  eşit=True
Wide ResNet-50-2             param= 68.88 M  MAC(kanca)=11.398 G  MAC(FlopCounter)=11.398 G  eşit=True
v1 -> B farkı: 231,211,008 MAC  (üç aşama x 77,070,336 = 231,211,008)
B -> D farkı: 239,640,576 MAC  (derin kök 357,654,528 - 7x7 kök 118,013,952 = 239,640,576)

=== 4. ResNet-34 kısayol seçenekleri ===
Seçenek A: param= 21,623,848  düz-34'e göre ek=        0  izdüşüm sayısı= 0  çıktı=(1, 1000)
Seçenek B: param= 21,797,672  düz-34'e göre ek=  173,824  izdüşüm sayısı= 3  çıktı=(1, 1000)
Seçenek C: param= 22,716,840  düz-34'e göre ek=1,092,992  izdüşüm sayısı=16  çıktı=(1, 1000)
Düz-34   : param= 21,623,848

=== 5. Blok maliyeti (56x56 harita, yalnız evrişim ağırlıkları) ===
temel blok 64-64       evrişim param= 73,728  MAC= 231.21 M
darboğaz 256-64-256    evrişim param= 69,632  MAC= 218.37 M

ResNeXt şablonu, conv2 aşaması (Tablo 2): C*(256d + 9d^2 + 256d)
  C= 1 d=64  gruplu 3x3 genişliği= 64  formül=69,632  modül=69,632  FLOP(x56x56)=0.218 G
  C= 2 d=40  gruplu 3x3 genişliği= 80  formül=69,760  modül=69,760  FLOP(x56x56)=0.219 G
  C= 4 d=24  gruplu 3x3 genişliği= 96  formül=69,888  modül=69,888  FLOP(x56x56)=0.219 G
  C= 8 d=14  gruplu 3x3 genişliği=112  formül=71,456  modül=71,456  FLOP(x56x56)=0.224 G
  C=32 d= 4  gruplu 3x3 genişliği=128  formül=70,144  modül=70,144  FLOP(x56x56)=0.220 G

ResNeXt biçim (a) = biçim (c) denetimi (C=32, d=4, 256 kanal, 14x14):
  max |y_a - y_c| = 1.49e-07   (ölçek: max|y| = 0.48)

=== 6. Sıfır gamma (ResNet-50, eğitim kipi, batch 8, 224x224) ===
  blok:                 1     2     3     4     5     6     7     8     9    10    11    12    13    14    15    16
  std (gamma=1):     0.82  1.00  1.16  0.83  1.00  1.16  1.30  0.83  1.00  1.16  1.30  1.44  1.56  0.83  1.00  1.16
  std (sıfır gamma)  0.58  0.58  0.58  0.58  0.58  0.58  0.58  0.59  0.59  0.59  0.59  0.59  0.59  0.59  0.59  0.59
  sıfır gamma: boyut değişmeyen 12 blokta max |blok(x) - x| = 0.0e+00

=== 7. Çok ölçekli öznitelik çıkışı (omurga) ===
  girdi 224: C2:(256, 56, 56) s=4  C3:(512, 28, 28) s=8  C4:(1024, 14, 14) s=16  C5:(2048, 7, 7) s=32  fark=0.0e+00
  girdi 512: C2:(256, 128, 128) s=4  C3:(512, 64, 64) s=8  C4:(1024, 32, 32) s=16  C5:(2048, 16, 16) s=32  fark=0.0e+00

=== 8. Aynı mimari, farklı reçete (torchvision ağırlık kartı) ===
  ResNet18_Weights.IMAGENET1K_V1     top-1=69.758  param=11,689,512
  ResNet50_Weights.IMAGENET1K_V1     top-1=76.130  param=25,557,032
  ResNet50_Weights.IMAGENET1K_V2     top-1=80.858  param=25,557,032

=== 9. CIFAR-10 alt kümesi: düz ağ ve artık ağ ===
eğitim (10000, 3, 32, 32)  test (10000, 3, 32, 32)  sınıf sayıları (eğitim): [1025, 1012, 993, 1020, 973, 984, 994, 972, 1016, 1011]
düz-18                 param=11,000,138  son eğitim kaybı=0.7776  eğitim hatası=28.20%  test doğruluğu=68.42%  süre= 43.4 s
                       epoch kaybı: 2.063 1.811 1.617 1.462 1.326 1.171 1.048 0.936 0.830 0.778
düz-34                 param=21,108,298  son eğitim kaybı=1.5902  eğitim hatası=60.44%  test doğruluğu=40.54%  süre= 83.7 s
                       epoch kaybı: 2.241 2.031 1.939 1.881 1.823 1.773 1.711 1.672 1.616 1.590
ResNet-18              param=11,173,962  son eğitim kaybı=0.7391  eğitim hatası=26.71%  test doğruluğu=69.71%  süre= 52.2 s
                       epoch kaybı: 2.290 1.735 1.554 1.409 1.254 1.125 1.001 0.890 0.790 0.739
ResNet-34              param=21,282,122  son eğitim kaybı=0.8789  eğitim hatası=31.74%  test doğruluğu=66.24%  süre= 86.5 s
                       epoch kaybı: 2.314 1.827 1.660 1.525 1.375 1.281 1.150 1.046 0.937 0.879
ResNet-18 + sıfır γ    param=11,173,962  son eğitim kaybı=0.9817  eğitim hatası=35.57%  test doğruluğu=62.94%  süre= 52.7 s
                       epoch kaybı: 2.103 1.891 1.691 1.546 1.414 1.280 1.171 1.090 1.014 0.982
tepe GPU belleği: 1.14 GB
PNG: 0005_sifir_gamma.png, 0005_duz_artik_egitim.png
```

Okuma:

- **1. bölüm:** yedi modelin hepsinde parametre sayısı başvuruyla eşit; başvurunun ağırlıkları `strict=True` ile yüklenir ve çıktı farkı 0. `timm`'in `resnet50d` modeli de bizim "derin kök + ortalama havuzlu kısayol" seçeneğimizle birebir aynıdır. ResNet-50 aşama şekilleri Şekil 1 ile aynıdır.
- **2. bölüm:** elle örnek A'nın bütün ara toplamları (9536; 147 968; 525 568; 2 099 712; 8 393 728; 513 000; toplam 11 689 512) ve aşama 2 ilk bloğu (230 144, izdüşüm 8448).
- **3. bölüm:** kanca ile sayılan MAC, `FlopCounterMode` ile sekiz modelde birebir eşit. v1 → B farkı 3·77 070 336; B → D farkı tamamen derin kökten gelir. Ölçülen 1,814 / 3,664 / 3,858 / 7,801 G değerleri makalenin 1,8 / 3,6 / 3,8 / 7,6 G değerleriyle uyumludur (ResNet-101 için makale v1'dir: 7,801 − 0,231 = 7,570).
- **4. bölüm:** A seçeneği düz-34 ile aynı parametreyi taşır; B 3, C 16 izdüşüm kullanır.
- **5. bölüm:** Tablo 2'nin beş satırı formülle ve modülle aynı; hepsi ~70 bin. 32 yolun toplamı ile gruplu biçim arasında fark 1,5×10⁻⁷ (float32 yuvarlama düzeyi).
- **6. bölüm:** sıfır *γ* ile 12 izdüşümsüz blokta max |*y* − *x*| = 0. Sabit standart sapma 0,58'dir: izdüşüm bloğunun çıkışı ReLU(*z*), *z* yaklaşık standart normal; Var(ReLU(*z*)) = 1/2 − 1/2*π* ≈ 0,341, karekökü 0,584.
- **7. bölüm:** C2–C5 adımları 4, 8, 16, 32; 224 ve 512 girdide `create_feature_extractor` ile fark 0.
- **8. bölüm:** aynı 25 557 032 parametre, iki reçete: %76,130 ve %80,858.
- **9. bölüm, bozulma:** düz-34'ün eğitim kaybı bütün eğitim boyunca düz-18'in üstündedir; 10. epoch'ta 1,590'a karşı 0,778, eğitim hatası %60,44'e karşı %28,20. Makalenin Şekil 4 (sol) gözlemi burada da çıkar. Kısa eğitimde fark ImageNet'tekinden çok daha büyüktür.
- **9. bölüm, kısayol:** aynı 34 katmana kısayol eklemek eğitim kaybını 1,590'dan 0,879'a, test doğruluğunu %40,54'ten %66,24'e taşır. 18 katmanda düz ağ ile artık ağ yakındır (%68,42 ve %69,71); ilk epoch dışında ResNet-18'in kaybı her epoch'ta biraz daha düşüktür. Makale de 18 katmanda benzer doğruluk ve daha hızlı yakınsama bildirir.
- **9. bölüm, sınır:** bu kısa eğitimde ResNet-34, ResNet-18'i geçmedi (%66,24 ve %69,71). Makaledeki 2,8 puanlık kazanç 1,28 milyon görüntü ve 600 bin yinelemeyle elde edildi; 10 bin örnek ve 10 epoch, iki kat parametreli ağın yararını göstermeye yetmez. Tek tohumla yapılan bu ölçüm bozulmayı gösterir, derinliğin kazancını göstermez.
- **9. bölüm, sıfır γ:** bu ayarda sıfır *γ* eğitimi yavaşlattı: kayıp 0,982, doğruluk %62,94. Bag of Tricks'teki kazanç (+0,16 puan, batch 256; +0,44 puan, batch 1024) uzun ImageNet eğitiminde ve büyük öğrenme oranında ölçülmüştür. 10 epoch'luk kısa çizelgede blokların "açılması" zaman alır. Tek tohum ve tek ayar olduğu için bu fark bir sonuç değil, bir uyarıdır: sezgisel yöntemlerin etkisi reçeteye bağlıdır.
- **Kaynak:** tepe GPU belleği 1,14 GB (sınır 6 GB). Süreler (43–87 s) aynı GPU'yu paylaşan başka bir uygulama varken ölçüldü; ancak sıralama için kullan. Eğitim hatası, artırılmış batch'ler üzerinde epoch boyunca toplanan hatadır. Standart hata akışındaki iki uyarı (triton yok; `GradScaler` ilk adımı atladığı için zamanlayıcı uyarısı) çıktıya alınmadı.

![CIFAR-10 alt kümesinde düz ve artık ağların eğitim kaybı ve test hatası](gorsel/k2-sek-06.png)

*Şekil 6. CIFAR-10, 10 bin eğitim örneği, 10 epoch. Sol: epoch ortalaması eğitim kaybı (veri artırmalı). Sağ: 10 bin örneklik test kümesinde hata. Kesikli çizgi düz ağ, düz çizgi artık ağdır; aynı renk aynı derinliktir.*

### Sık yapılan hatalar

**Hata 1: Makaledeki FLOP'u FLOP sanmak.** Belirti: ResNet-50 için bir araç 8,2 GFLOP, makale 3,8 G der; biri yanlış sanılır. Neden: ResNet makalesi "FLOP"u çarpma-toplama (MAC) olarak verir (§3.3); `FlopCounterMode` gibi araçlar bir MAC'i 2 FLOP sayar. Üstelik makalenin ağı v1'dir (3,86 G MAC), `torchvision` B'dir (4,09 G MAC). Düzeltme: birimi (MAC ya da FLOP) ve sürümü (v1 ya da B) her tabloda yaz.

**Hata 2: ReLU'yu toplamadan önce koymak ya da hiç koymamak.** Belirti: sıfırdan yazılan ResNet, `torchvision` ağırlıklarını yükler ama çıktısı farklıdır; doğruluk düşer. Neden: özgün blokta son BN'den sonra ReLU yoktur; ReLU *F*(*x*) + *x* toplamından sonra gelir (ResNet, §3.2). Düzeltme: `F.relu(bn2(conv2(out)) + kimlik)`. Önce-aktivasyonlu (pre-activation) sürüm ayrı bir mimaridir (Aşama 3, Ders 0018).

**Hata 3: Aşama 1'in ilk darboğaz bloğunda izdüşümü unutmak.** Belirti: ResNet-50'de `RuntimeError: The size of tensor a (256) must match ... (64)`. Neden: layer1'de çözünürlük değişmez (adım 1), ama kanal 64'ten 256'ya çıkar; özdeşlik kısayolu toplanamaz. Düzeltme: izdüşüm koşulu `stride != 1 or cin != cout` olmalı, yalnız `stride != 1` değil.

**Hata 4: ImageNet kökünü 32×32 CIFAR girdisinde kullanmak.** Belirti: CIFAR-10 doğruluğu aynı ağın CIFAR köklü sürümünün belirgin altında kalır. Neden: 7×7 adım 2 kök ve en büyük havuzlama 32×32'yi 8×8'e indirir; C3 4×4, C4 2×2, C5 1×1 olur; son aşamanın 3×3 evrişimleri dolgu dışında yalnız merkez ağırlığı kullanır. Düzeltme: CIFAR'da kök tek 3×3, adım 1 ve havuzlamasızdır (bu dersin kodu; ResNet makalesi §4.2 CIFAR ağları da 3×3 ile başlar).

**Hata 5: Aynı FLOP'ta aynı hızı beklemek.** Belirti: ResNeXt-50 ve ResNet-50 benzer MAC'e sahip, ama ResNeXt eğitimde belirgin yavaş. Neden: gruplu evrişimin aritmetik yoğunluğu düşüktür; bellek erişimi MAC ile aynı oranda azalmaz (Ders 0002, D2L §7.4.5.1). Düzeltme: mimari seçerken MAC'in yanında hedef donanımda ölçülen gecikmeyi de tabloya koy (Ders 0006).

**Hata 6: Farklı reçetelerle eğitilmiş modelleri karşılaştırmak.** Belirti: "Yeni modelim ResNet-50'den 3 puan iyi" sonucu, aynı reçeteyle eğitilince kaybolur. Neden: aynı ResNet-50 2015 reçetesiyle %76,1, modern reçeteyle %80,4'tür. Düzeltme: karşılaştırmada reçeteyi sabitle; başvuru doğruluğunun hangi ağırlıktan (`IMAGENET1K_V1` ya da `V2`) geldiğini yaz.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** ResNet-50'de (ResNet-B uygulaması) aşama 3'ün ilk bloğuna 512×28×28 girer. Bloğun çıkış şekli ve 3×3 evrişimin adımı nedir?

a) 1024×28×28; 3×3 adımı 1

b) 1024×14×14; 3×3 adımı 2

c) 512×14×14; 3×3 adımı 2

d) 2048×14×14; 1×1 adımı 2

**Soru 2.** ResNet-34'te C seçeneği (her kısayol izdüşüm), B seçeneğine göre kaç ek izdüşüm getirir?

a) 3, çünkü yalnız aşama geçişlerinde izdüşüm vardır

b) 16, çünkü ağda 16 blok vardır

c) 4, çünkü ağın dört aşaması vardır

d) 13, çünkü 16 bloğun 3'ü B'de zaten izdüşümlüdür

**Soru 3.** İzdüşümsüz bir artık bloğun son BN'inde *γ* = 0, *β* = 0. Bloğun girdisi bir ReLU çıkışıdır. Başlangıçta bloğun çıkışı nedir?

a) Girdinin kendisi: ReLU(0 + *x*) = *x*, çünkü *x* ≥ 0

b) Sıfır, çünkü son BN sıfır üretir

c) ReLU(*F*(*x*)), çünkü kısayol eğitimde devreye girer

d) 2*x*, çünkü dal ve kısayol aynı şeyi taşır

**Soru 4.** ResNet-D kısayolunda 1×1 adım 2 evrişim yerine "2×2 ortalama havuzlama (adım 2) + 1×1 adım 1" kullanılır. 1×1 evrişimin MAC'i nasıl değişir?

a) 4 kat artar, çünkü evrişim artık adım 1 ile çalışır

b) 4 kat azalır, çünkü havuzlama kanal sayısını düşürür

c) Değişmez, çünkü evrişim yine yarı çözünürlükteki haritada çalışır

d) 2 kat artar, çünkü havuzlama ve evrişim ayrı ayrı sayılır

**Soru 5.** ResNeXt-50 (32×4d) bloğu, ResNet-50 bloğuyla aynı parametre bütçesinde ne kazanır?

a) Daha az parametre; 3×3 katmanı aynı genişlikte kalır

b) 3×3 katmanı 64 yerine 128 kanal genişliğinde olur; maliyeti gruplama karşılar

c) Daha çok blok; ağ derinliği 50'den 101'e çıkar

d) Kısayolda izdüşüm; her blok boyut değiştirir

### Kendin yap

1. **ResNet-50'yi kâğıtta say.** Bölüm 3'teki darboğaz formülüyle ResNet-50'nin parametresini aşama aşama hesapla ve 25 557 032'ye ulaş. **Cevap:**  Kök 9536. Aşama 1: ilk blok 64·64 + 9·64² + 4·64² + 12·64 + (4·64·64 + 8·64) = 57 344 + 768 + 16 896 = 75 008; diğer iki blok (*C*ᵢₙ = 256) 69 632 + 768 = 70 400; aşama 215 808. Aşama 2: ilk blok 379 392, diğerleri 280 064; aşama 379 392 + 3·280 064 = 1 219 584. Aşama 3: ilk blok 1 512 448, diğerleri 1 117 184; aşama 1 512 448 + 5·1 117 184 = 7 098 368. Aşama 4: ilk 6 039 552, diğerleri 4 462 592; aşama 14 964 736. Başlık 2048·1000 + 1000 = 2 049 000. Toplam 9536 + 215 808 + 1 219 584 + 7 098 368 + 14 964 736 + 2 049 000 = 25 557 032. Denetim: `sum(p.numel() for p in torchvision.models.resnet50().parameters())`.
2. **CIFAR ResNet-20'yi A seçeneğiyle kur.** ResNet makalesi §4.2: ilk katman 3×3, 16 kanal; üç aşama 16, 32, 64 kanal; her aşamada *n* = 3 temel blok; küresel ortalama havuzlama ve 10 çıkışlı fc; boyut değişen yerde A kısayolu. Bu dersin `TemelBlok` ve `KisayolA` sınıflarını kullan. Parametre sayısını hesapla (makale: 0,27 M) ve 10 bin örnekte 10 epoch eğit. **Cevap:**  Kök 27·16 + 32 = 464. Aşama 1: üç blok, her biri 9·16²·2 + 4·16 = 4672; toplam 14 016. Aşama 2: ilk blok 9·16·32 + 9·32² + 128 = 4608 + 9216 + 128 = 13 952; iki blok 2·(2·9216 + 128) = 37 120; toplam 51 072. Aşama 3: ilk blok 9·32·64 + 9·64² + 256 = 18 432 + 36 864 + 256 = 55 552; iki blok 2·(73 728 + 256) = 147 968; toplam 203 520. fc 64·10 + 10 = 650. Toplam 464 + 14 016 + 51 072 + 203 520 + 650 = 269 722 ≈ 0,27 M. A kısayolu parametre eklemez. Eğitimde ResNet-18'den biraz düşük doğruluk bekle; model 40 kat küçüktür.
3. **Medium yazısı.** Başlık önerisi: "ResNet-50 neden 3,8 değil 4,1 GFLOP? Bir adımın yeri ve 77 milyon MAC". Üç şekil fikri: (1) Şekil 4 gibi özgün, B ve D seçeneklerinin yan yana çizimi; (2) 1×1 adım 2'nin okuduğu piksellerin ızgara üzerinde işaretlenmesi (her 2×2 hücrede 1 piksel); (3) bu dersin MAC tablosu: v1, B, D ve Bag of Tricks Tablo 5'in doğruluk sütunu. **Yazı için kontrol listesi:**  Birimi açıkla (MAC = makaledeki FLOP). 77 070 336'nın üç aşamada neden aynı olduğunu "yarı çözünürlük, iki kat kanal" kuralıyla göster. Ölçümü `FlopCounterMode` ile tekrar et ve sürüm numaralarını (PyTorch, torchvision) yaz. Doğruluk sayılarını Bag of Tricks Tablo 5'ten aktar; kendi ölçümün değildir, bunu belirt.

## Konu 3: MobileNet ve EfficientNet: verimli CNN'ler

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 5.1, Konu 2).** Derinlik ayrık evrişimin (depthwise separable convolution) MAC sayısı standart evrişimin kaçta kaçıdır?

**Soru 2 (Ders 5.2, Konu 2).** ResNet darboğaz bloğunda (bottleneck block) kanal sayısı nasıl değişir? Kısayol hangi uçları birleştirir?

**Soru 3 (Ders 5.1, Konu 2).** Aynı MAC sayısına sahip iki katmanın süresi neden farklı olabilir?

### Neden gerekli

ResNet-50 bir 224×224 görüntü için yaklaşık 4,1 milyar MAC (çarpma-toplama, multiply-accumulate) yapar ve 25,6 milyon parametre taşır. Telefon, kamera ve gömülü kartta (kenar cihazı, edge device) bu bütçe çoğu zaman yoktur. Sınırlar dörttür: gecikme (latency), enerji, bellek ve model boyutu.

- **MobileNetV1** standart evrişimi derinlik ayrık bloğa böldü; maliyet yaklaşık 8–9 kat düştü.
- **MobileNetV2** bloğu tersine çevirdi: ince giriş, geniş iç katman, ince ve *doğrusal* çıkış.
- **MobileNetV3** sıkıştır-uyar (squeeze-and-excitation, SE) bloğunu ve h-swish aktivasyonunu ekledi; mimariyi arama ile buldu.
- **EfficientNet** tek bir taban ağı derinlik, genişlik ve çözünürlükte birlikte büyüttü (bileşik ölçekleme, compound scaling).

Bu derste bir tuzak da var. MAC sayısını düşürmek, gecikmeyi aynı oranda düşürmez. MobileNetV3-Large, ResNet-50'den 19 kat az MAC yapar. Bu makinenin GPU'sunda batch 1 ile ondan daha hızlı değildir. Nedenini ölçerek göreceğiz.

### Sezgi

**Ters darboğaz.** ResNet darboğazı pahalı 3×3 evrişimi ucuzlatmak için kanalı daraltır. MobileNetV2'de 3×3 evrişim derinlik evrişimidir; kanal başına tek süzgeçtir ve çok ucuzdur. O hâlde onu *geniş* uzayda çalıştırmak akıllıcadır. Blok ince girer, genişler, süzer ve tekrar incelir. Kısayol ince uçları birleştirir (Şekil 1).

![Klasik darboğaz ile ters artık bloğun kanal genişlikleri](gorsel/k3-sek-01.png)

*Şekil 1. Kutu genişliği kanal sayısını gösterir. Solda ResNet darboğazı: geniş → dar → geniş; pahalı 3×3 dar uzayda. Sağda MobileNetV2 ters artık bloğu (MobileNetV2 Şekil 3 ve Tablo 1): ince → geniş → ince; ucuz derinlik evrişimi geniş uzayda. Son 1×1 katmanında aktivasyon yoktur.*

**Doğrusal darboğaz.** ReLU negatif koordinatı sıfıra çeker. Az boyutlu bir uzayda bu, bilgiyi geri dönüşsüz siler: iki farklı girdi aynı çıktıya düşer. Çok boyutlu uzayda ise bilgi başka koordinatlarda yaşamaya devam eder. Bu yüzden ReLU yalnız geniş katmanlarda kalır; ince izdüşüm katmanı doğrusaldır.

**Kanal dikkati.** Evrişim yalnız yerel pencereye bakar. SE bloğu bütün görüntünün özetinden her kanal için 0 ile 1 arasında bir kapı (gate) üretir. Örneğin "bu görüntüde gökyüzü yok" bilgisi, gökyüzü kanallarını kısar (Şekil 2).

![Sıkıştır-uyar bloğunun akışı](gorsel/k3-sek-02.png)

*Şekil 2. SE bloğu. Sıkıştır: her kanalın uzamsal ortalaması. Uyar: iki katmanlı küçük ağ ve kapı. Ölçekle: her kanal kendi kapı değeriyle çarpılır. MobileNetV3 Şekil 4'teki yerleşim: SE derinlik evrişiminden sonra, geniş temsil üzerindedir.*

**Bileşik ölçekleme.** Daha büyük görüntüde nesne daha çok piksele yayılır. Onu görmek için daha geniş alıcı alan (daha çok katman) ve daha ince desenler için daha çok kanal gerekir. Üç boyutu ayrı ayrı büyütmek çabuk doyar. EfficientNet üçünü sabit oranlarla birlikte büyütür.

### Matematik: adım adım

Gösterim. Bir evrişim katmanının çıkışı *h*×*w* uzamsal boyutludur; giriş kanalı *d*ᵢ, çıkış kanalı *d*ⱼ, çekirdek *k*×*k*'dir (MobileNetV2 §3.1'in gösterimi). MAC: bir çarpma ve bir toplama. FLOP genelde 2× MAC'tir. Batch boyutu 1 kabul edilir. Sapma (bias) ve BatchNorm'un MAC'i ihmal edilir.

#### 1. MobileNetV1: derinlik ayrık blok ve genişlik çarpanı

Türetme Ders 5.1, Konu 2'dedir; burada sonucu kuruyoruz. Standart evrişimin maliyeti (MobileNetV2 §3.1):

![Formül: \mathrm{MAC}_{\text{std}} = h\,w\,d_i\,d_j\,k^2](gorsel/k3-form-01.png)

Derinlik ayrık evrişimin maliyeti (MobileNetV2 §3.1, Denklem 1):

![Formül: \mathrm{MAC}_{\text{ayrık}} = \underbrace{h\,w\,d_i\,k^2}_{\text{derinlik}} + \underbrace{h\,w\,d_i\,d_j}_{\text{noktasal}} = h\,w\,d_i\,(k^2 + d_j)](gorsel/k3-form-02.png)

Oran 1/*d*ⱼ + 1/*k*²'dir. Makalenin dipnotu kazancı tam olarak *k*²*d*ⱼ/(*k*² + *d*ⱼ) diye yazar; bu, oranın tersidir. *k* = 3 ve büyük *d*ⱼ için kazanç 9'a yaklaşır (D2L §7.5.1.1, Denklem 7.6).

**V1 bloğu.** 3×3 derinlik evrişimi → BatchNorm → ReLU → 1×1 noktasal evrişim → BatchNorm → ReLU. Örnek seyreltme ayrı havuzlamayla değil, adımı 2 olan derinlik evrişimiyle yapılır. Ağ, tek bir standart kök evrişimiyle başlar ve küresel ortalama havuzlama ile tek tam bağlı katmanla biter (D2L §7.5.1.2). D2L'ye göre ImageNet'te VGG-16'ya 1 puan yaklaşır: 0,57 milyar MAC ve 4,2 milyon parametre.

**Genişlik çarpanı (width multiplier).** Her katmanın kanal sayısı aynı *ω* ∈ (0, 1] ile çarpılır. (V1 makalesi bunu *α* ile gösterir. EfficientNet'te *α* derinlik katsayısı olduğu için burada *ω* yazıyoruz.) Maliyeti adım adım bulalım:

![Türetme kartı: 1. MobileNetV1: derinlik ayrık blok ve genişlik çarpanı](gorsel/k3-tur-01.png)

*Türetme kartı: MobileNetV1: derinlik ayrık blok ve genişlik çarpanı (adımlar numaralı).*

Çözünürlük çarpanı *ρ* girdiyi küçültür: *h*, *w* → *ρh*, *ρw*. MAC *ρ*² ile düşer; parametre değişmez. MobileNetV2 §4 bu iki düğmeyi "ödünleşim hiperparametresi" olarak kullanır: çözünürlük 96–224, genişlik 0,35–1,4. Bir ayrıntı: *ω* < 1 iken son evrişim katmanı (1280 kanal) küçültülmez.

> **Sonuç: V1.** Derinlik ayrık blok maliyeti *hwd*ᵢ(*k*² + *d*ⱼ); kazanç ≈ *k*². Genişlik çarpanı maliyeti *ω* ile *ω*² arasında, pratikte ≈ *ω*² düşürür; çözünürlük çarpanı *ρ*² düşürür.

#### 2. MobileNetV2: ters artık blok

Blok *d*′ kanaldan *d*′′ kanala gider; genişletme oranı (expansion ratio) *t*, adım *s*, derinlik çekirdeği *k*'dir (MobileNetV2 Tablo 1):

![Tablo](gorsel/k3-tab-01.png)

Kısayol yalnız *s* = 1 ve *d*′ = *d*′′ iken eklenir (MobileNetV2 Şekil 4: kısayol yalnız adım 1 blokta vardır; MobileNetV3 §3 kanal koşulunu yazar). *t* bloğun *girdi* kanalına uygulanır: 64 kanaldan 128 kanala giden blokta iç katman 64·6 = 384 kanaldır (MobileNetV2 §4). Makale *t* = 6 kullanır; 5 ile 10 arası neredeyse aynı sonucu verir.

**MAC türetmesi.** Her katmanın MAC'i "çıkış konumu sayısı × konum başına MAC"tır.

![Türetme kartı: 2. MobileNetV2: ters artık blok](gorsel/k3-tur-02.png)

*Türetme kartı: MobileNetV2: ters artık blok (adımlar numaralı).*

Makale formülü adım 1 içindir. *s* = 2 blokta derinlik ve izdüşüm dört kat az konumda çalışır; makale formülü bu blokta maliyeti fazla sayar. Elle örnekte iki durumu sayıyla göreceğiz.

**Parametre.** Evrişim ağırlıkları: *d*′·*td*′ + *td*′·*k*² + *td*′·*d*′′. Her BatchNorm kanal başına *γ* ve *β* ekler: 2(*td*′ + *td*′ + *d*′′). Evrişimlerde sapma yoktur; BN'nin *β*'sı onun işini görür.

**Bellek.** Bloklar arasında yalnız ince tensör saklanır. Geniş iç tensör (*td*′ kanal) blok içinde parça parça hesaplanabilir; bu yüzden çıkarımda tepe bellek küçüktür (MobileNetV2 §5.1 ve Tablo 3: 16 bit aktivasyonla tepe 400K, MobileNetV1'de 1600K). Klasik artık blokta kısayol geniş tensörleri birleştirdiği için geniş tensörün tamamı bellekte durmak zorundadır.

**Bilgi akışı yorumu.** MobileNetV2 §3.4: darboğaz kanal sayısı ağın *kapasitesi*, iç katmanın dönüşümü *ifade gücü*dür. Ters artık blok ikisini ayırır. İç derinlik 0 olursa blok kısayol sayesinde özdeşliktir. *t* < 1 olursa klasik artık bloğa döner.

> **Sonuç: ters artık blok.** MAC = *hwd*′*t* (*d*′ + (*k*² + *d*′′)/*s*²). Kısayol ince uçlarda; son 1×1 doğrusal; ReLU6 yalnız geniş katmanlarda.

#### 3. Doğrusal darboğaz: ReLU düşük boyutta neden bilgi kaybettirir

MobileNetV2 Ek A, *x* ∈ ℝⁿ (bir pikselin *n* kanalı) ve *B* ∈ ℝᵐˣⁿ için ReLU(*Bx*) işlecini inceler. *m* genişletilmiş boyuttur.

**Önerme 1 (Ek A, Lemma 1).** *S*(*X*) = {ReLU(*x*): *x* ∈ *X*} kümesinin hacmi sıfırdan büyükse, *S*(*X*)'in iç bölgesi *X*'in alt kümesidir.

![Türetme kartı: 3. Doğrusal darboğaz: ReLU düşük boyutta neden bilgi kaybettirir](gorsel/k3-tur-03.png)

*Türetme kartı: Doğrusal darboğaz: ReLU düşük boyutta neden bilgi kaybettirir (adımlar numaralı).*

Yorum: ReLU'dan sonra "hacim koruyan" kısım aslında doğrusal dönüşümden geçmiştir. Doğrusal olmayanlık yalnız sıfırlanan, yani çöken kısımda iş görür. Çöken kısım ise bilgi kaybıdır.

**Önerme 2 (Ek A, Lemma 2, ReLU'nun tersinirliği).** *y*₀ = ReLU(*Bx*₀) olsun. *y*₀ = ReLU(*Bx*) denkleminin *x*'e göre tek çözümü olması için gerek ve yeter koşul: *y*₀'ın en az *n* sıfırdan farklı koordinatı olması ve bu koordinatlara karşılık gelen satırlar arasında *n* doğrusal bağımsız satır bulunması. "Gerek" yönü için bir varsayım gerekir: *y*₀'ın sıfır koordinatlarında (*Bx*₀)ᵢ < 0 olsun, yani (*Bx*₀)ᵢ = 0 olmasın. Gauss *B*'de ve *x*₀ ≠ 0 için bu olasılık 1 ile sağlanır.

![Türetme kartı: 3. Doğrusal darboğaz: ReLU düşük boyutta neden bilgi kaybettirir](gorsel/k3-tur-04.png)

*Türetme kartı: Doğrusal darboğaz: ReLU düşük boyutta neden bilgi kaybettirir (adımlar numaralı).*

**Çökme olasılığı (Ek A, Teorem 1'in nokta başına biçimi).** Varsayımlar: *x* ≠ 0 sabit; *B*'nin elemanları bağımsız 𝒩(0, 1).

![Türetme kartı: 3. Doğrusal darboğaz: ReLU düşük boyutta neden bilgi kaybettirir](gorsel/k3-tur-05.png)

*Türetme kartı: Doğrusal darboğaz: ReLU düşük boyutta neden bilgi kaybettirir (adımlar numaralı).*

Sonuç: girdi boyutu *n*'ye göre çok geniş bir uzayda (*m* ≫ *n*) ReLU neredeyse hiç bilgi kaybettirmez. Dar uzayda (*m* ≈ *n*) ise noktaların çoğu çöker. Bu yüzden ReLU geniş katmana konur; *td*′ → *d*′′ izdüşümü ince uzaya iner ve doğrusal kalır. Makalenin deneyi (§6.4, Şekil 6a): darboğazda doğrusal olmayanlık birkaç puan doğruluk kaybettirir. Makale bir noktayı da yazar: doğrusal darboğazlı model ifade gücü bakımından kesin olarak *daha zayıftır*; buna rağmen daha iyi sonuç verir. Kodun 2. bölümü olasılığı ve geri kurmayı ölçer.

> **Sonuç: doğrusal darboğaz.** *n* boyutlu nokta ReLU(*Bx*) ile *m* boyuta gidince çökme olasılığı `2^(−m)Σ_(j<n)C(m, j)`. Küçük *m*'de yüksek, büyük *m*'de sıfıra yakın. ReLU'yu genişte kullan, inceye doğrusal in.

#### 4. ReLU6

![Formül: \mathrm{ReLU6}(x) = \min(\max(0, x), 6)](gorsel/k3-form-03.png)

MobileNetV2 §4 bunu düşük duyarlıklı hesapta sağlamlık (robustness) için seçer. Gerekçe: çıktı aralığı sabittir, [0, 6]. 8 bitlik sabit noktalı (fixed-point) gösterimde aralık 256 düzeye bölünür; adım 6/255 ≈ 0,0235 olur ve bütün katmanlar aynı ölçeği kullanabilir. Sınırsız ReLU'da tek bir büyük aktivasyon ölçeği büyütür ve küçük değerlerin çözünürlüğü kaybolur. Türev: 0 < *x* < 6 iken 1, dışında 0.

#### 5. SE bloğu: formül ve kanal dikkati

Girdi `X ∈ ℝ^(C×H×W)`. Azaltma oranı `r_SE` (makaleler *r* der; bu derste *r* çözünürlük katsayısıdır). *δ* iç aktivasyon (ReLU ya da SiLU), *g* kapı (sigmoid ya da h-sigmoid).

![Türetme kartı: 5. SE bloğu: formül ve kanal dikkati](gorsel/k3-tur-06.png)

*Türetme kartı: SE bloğu: formül ve kanal dikkati (adımlar numaralı).*

**Maliyet.** Parametre: *W*₁ için `C·C/r_SE`, *W*₂ için `C/r_SE·C`, sapmalar `C/r_SE + C`. Toplam `2C^2/r_SE + C/r_SE + C` (D2L §7.5.2.3: yaklaşık `2C^2/r_SE`). MAC: görüntü başına `2C^2/r_SE`; piksel sayısından bağımsızdır. Ölçekleme *CHW* çarpma ekler ama ağırlık okumaz.

**Kanal dikkati yorumu.** *s*, girdinin bütününden hesaplanır ve kanalları yeniden ağırlıklandırır. Bu bir dikkat (attention) biçimidir: dikkat ağırlıkları uzamsal konum yerine kanal üzerindedir (UDL Böl. 10 notları; Böl. 12 notları SE'yi "dikkate benzer mekanizma" diye anar). BatchNorm'un *γ*'sı da kanalı ölçekler; ama *γ* eğitimden sonra sabittir. SE'nin ölçeği her görüntüde farklıdır: dinamiktir.

**Yerleşim.** ResNet tabanlı SE bloğun sonuna konur. MobileNetV3 (§3, Şekil 4) ve MnasNet SE'yi derinlik evrişiminden sonra, geniş temsile koyar. MobileNetV3 §5.3: SE iç boyu genişletilmiş kanal sayısının 1/4'üdür. torchvision'ın EfficientNet uygulamasında iç boy *blok girdisinin* 1/4'üdür (*t* = 6 iken genişletilmiş kanalın 1/24'ü). Kodun 3. bölümü ikisini de birebir doğrular.

> **Sonuç: SE.** *Y* = *X*⊙*g*(*W*₂*δ*(*W*₁*X̄* + *b*₁) + *b*₂); parametre `2C^2/r_SE + C/r_SE + C`, MAC `2C^2/r_SE`. Girdiye bağlı kanal ağırlıklandırması.

#### 6. MobileNetV3: h-swish ve SE'nin yerleşimi

Swish *x* *σ*(*x*) ReLU yerine konunca doğruluk artar; ama sigmoid mobil cihazda pahalıdır (MobileNetV3 §5.2). Çözüm parçalı doğrusal yaklaşımdır:

![Formül: \text{h-sigmoid}(x) = \frac{\mathrm{ReLU6}(x+3)}{6}, \qquad \text{h-swish}(x) = x\,\frac{\mathrm{ReLU6}(x+3)}{6}](gorsel/k3-form-04.png)

h-swish'i parça parça açalım.

![Türetme kartı: 6. MobileNetV3: h-swish ve SE'nin yerleşimi](gorsel/k3-tur-07.png)

*Türetme kartı: MobileNetV3: h-swish ve SE'nin yerleşimi (adımlar numaralı).*

Makaledeki gerekçeler: ReLU6 her yazılım ve donanımda vardır; nicemlenmiş (quantized) kipte sigmoid yaklaşımlarının farklılığından doğan duyarlık kaybı olmaz; parçalı uygulama bellek erişimini azaltır. Ayrıca aktivasyonun maliyeti derinlikte azalır (çözünürlük düşer); swish'in faydasının çoğu derin katmanlardan gelir. Bu yüzden V3 h-swish'i yalnız ağın ikinci yarısında ve kökte kullanır (Tablo 1: HS ve RE sütunu).

![Swish, h-swish, sigmoid ve h-sigmoid eğrileri](gorsel/k3-sek-03.png)

*Şekil 3. Swish (mavi) ve h-swish (turuncu) çok yakındır; en büyük fark *x* = ±3'te 0,142'dir (kodun 1. bölümü yalnız ilk noktayı, −3'ü basar; swish(*x*) − *x* = −swish(−*x*) olduğundan fark iki noktada eşittir). Kapılar ölçek için 6 ile çarpılarak çizildi: h-sigmoid, *x* = 0'da sigmoid'le aynı değeri (0,5) alan, eğimi 1/6 olan bir doğru ve iki doyma parçasıdır (sigmoid'in *x* = 0'daki eğimi 1/4). Kaynak: MobileNetV3 §5.2 ve Şekil 6.*

**Diğer V3 değişiklikleri (§4–5.1).** Blok yapısı platforma duyarlı NAS (mimari arama) ile, katman genişlikleri NetAdapt ile bulundu. Son aşamada 1×1 genişletme katmanı ortalama havuzlamanın *arkasına* taşındı: 7×7 yerine 1×1 çözünürlükte çalışır. Bu, 30 milyon MAdd ve Pixel 1'de 7 ms (%11) kazandırır. Kök 32 yerine 16 süzgeç ve h-swish kullanır: 2 ms ve 10 milyon MAdd kazanç. V3-Large: 219 milyon MAdd, 5,4 milyon parametre, ImageNet top-1 %75,2 (Tablo 3).

#### 7. EfficientNet: bileşik ölçekleme

**Problem (EfficientNet §3.1).** Bir CNN aşamalardan oluşur; aşama *i*'de katman *F̂*ᵢ, *M̂*ᵢ kez tekrarlanır ve girdi şekli ⟨*Ĥ*ᵢ, *Ŵ*ᵢ, *Ĉ*ᵢ⟩'dir (Denklem 1). Katman tipini sabit tutup yalnız *M*ᵢ, *C*ᵢ, *H*ᵢ, *W*ᵢ'yi büyütmek "ölçekleme"dir. Katman sayısı burada *M*ᵢ'dir; makale aynı sayıya *L*ᵢ der. Tasarım uzayını küçültmek için bütün katmanlar aynı oranla büyür:

![Formül: \max_{d,w,r}\ \mathrm{Doğruluk}\big(\mathcal{N}(d,w,r)\big) \quad \text{öyle ki}\quad \mathcal{N}(d,w,r) = \bigodot_{i=1\dots s} \hat F_i^{\,d\cdot \hat M_i}\big(X_{\langle r\hat H_i,\, r\hat W_i,\, w\hat C_i\rangle}\big),\ \ \mathrm{Bellek} \le \text{hedef},\ \mathrm{FLOPS} \le \text{hedef}](gorsel/k3-form-05.png)

Bu, makalenin Denklem 2'sidir. İki gözlem (§3.2–3.3): tek bir boyutu büyütmek doğruluğu artırır ama kazanç çabuk doyar; boyutlar arasında denge kurmak gerekir.

**Adım 1: tek katmanın maliyeti.** Standart evrişim: MAC = *H* *W* *C*ᵢₙ *C*ₒᵤₜ *k*².

**Adım 2: genişlik ve çözünürlük.** *H*, *W* → *rH*, *rW* ve *C*ᵢₙ, *C*ₒᵤₜ → *wC*ᵢₙ, *wC*ₒᵤₜ:

![Formül: (rH)(rW)(wC_{in})(wC_{out})k^2 = r^2 w^2 \cdot H W C_{in} C_{out} k^2](gorsel/k3-form-06.png)

**Adım 3: derinlik.** Her aşamada katman sayısı *M*ᵢ → *dM*ᵢ. Ağın toplam maliyeti katmanların toplamıdır; her aşamanın toplamı *d* ile çarpılır.

**Adım 4: toplam.** Bütün katmanlar aynı biçimde ölçeklendiği için:

![Formül: \mathrm{FLOPS}(d, w, r) \approx d\,w^2\,r^2\cdot \mathrm{FLOPS}(1,1,1)](gorsel/k3-form-07.png)

Makale bunu şöyle yazar: derinliği iki katına çıkarmak FLOPS'u iki katına, genişliği ya da çözünürlüğü iki katına çıkarmak dört katına çıkarır (§3.3).

**Adım 5: bileşik katsayı.** Tek bir *ϕ* ile (Denklem 3):

![Formül: d = \alpha^\phi,\quad w = \beta^\phi,\quad r = \gamma^\phi,\qquad \alpha\ge1,\ \beta\ge1,\ \gamma\ge1](gorsel/k3-form-08.png)

Adım 4'e koy: `FLOPS ∝ α^ϕ (β^ϕ)^2 (γ^ϕ)^2 = (αβ^2 γ^2)^ϕ`.

**Adım 6: kısıt.** İstek: *ϕ* bir birim artınca kaynak iki katına çıksın; yani `FLOPS(ϕ) = 2^ϕFLOPS(0)`. Her *ϕ* için `(αβ^2 γ^2)^ϕ = 2^ϕ` olmalı; iki tarafın *ϕ*. kökü:

![Formül: \alpha\,\beta^2\,\gamma^2 \approx 2](gorsel/k3-form-09.png)

Böylece *ϕ*, "kaç kez iki katı kaynak" sayacıdır. *α*, *β*, *γ* ≥ 1: hiçbir boyut küçülmez.

**Adım 7: katsayıların bulunması (§4).** 1. adım: *ϕ* = 1 sabit, kısıt altında küçük ızgara araması; B0 için *α* = 1,2, *β* = 1,1, *γ* = 1,15. 2. adım: bu sabitlerle *ϕ* büyütülerek B1–B7 elde edilir. Arama yalnız küçük ağda yapılır; büyük ağda arama çok pahalıdır.

**Neden "≈".** (a) 1,2·1,1²·1,15² = 1,920; tam 2 değil. (b) Katman sayısı tamsayıdır (yukarı yuvarlanır), kanal sayısı 8'in katına yuvarlanır (makalenin 3. dipnotu: yuvarlama yüzünden FLOPS kuramdan sapabilir). (c) **Derinlik evrişimi *w*² ile değil *w* ile büyür**: maliyeti *HWCk*²'dir, tek bir *C* içerir. Toplam MAC'in *f* kesri derinlik evrişimindeyse çarpan *d* *r*² (*f* *w* + (1 − *f*) *w*²) olur. B0'da *f* ≈ 0,09 (kodun 4. bölümü); etkisi küçüktür. (d) Tam bağlı baş ve kök tüm ölçeklemeye uymaz.

Kod, yuvarlamanın küçük ağda büyük etki yaptığını gösterir. B0'ın aşama başına blok sayısı [1, 2, 2, 3, 3, 4, 1]'dir. *ϕ* = 1'de her biri 1,2 ile çarpılıp yukarı yuvarlanır: [2, 3, 3, 4, 4, 5, 2]. Blok sayısı 16'dan 23'e çıkar; etkin *d* = 1,44, 1,2 değil. Ölçülen MAC oranı 2,57'dir, kuram 1,92.

> **Sonuç: bileşik ölçekleme.** `FLOPS ∝ d w^2r^2 = (αβ^2 γ^2)^ϕ`. *αβ*²*γ*² ≈ 2 seçilince her *ϕ* adımı kaynağı yaklaşık iki katına çıkarır. B0: *α*, *β*, *γ* = 1,2; 1,1; 1,15.

#### 8. MBConv bloğu

EfficientNet-B0'ın yapı taşı mobil ters darboğaz MBConv'dur (§4): MobileNetV2 ters artık bloğu + SE + Swish (PyTorch'ta `nn.SiLU`). "MBConv6, k5x5": genişletme *t* = 6, derinlik çekirdeği 5×5. MBConv1'de *t* = 1; genişletme 1×1'i yoktur. Eğitimde bloğa stokastik derinlik (stochastic depth) eklenir; çıkarımda etkisizdir. B0 (Tablo 1):

![Tablo](gorsel/k3-tab-02.png)

Çözünürlük sütunu aşamanın *girdi* çözünürlüğüdür; aşamanın ilk bloğu adım 2 olabilir. B0 aramada FLOPS hedefi 400M ile bulundu; amaç ACC(*m*)×[FLOPS(*m*)/*T*]ʷ, *w* = −0,07. Bu *w* genişlik katsayısı değil, ödünleşim üssüdür. Makale gecikme yerine FLOPS'u eniyiler, çünkü belirli bir donanımı hedeflemez.

#### 9. FLOP, parametre ve gecikme farklı şeylerdir

- **Parametre**: depolama ve ağırlık belleği. Hızı doğrudan belirlemez. SE ve tam bağlı katman çok parametre, az MAC taşır.
- **MAC / FLOP**: aritmetik iş. Aktivasyon fonksiyonları, BatchNorm, toplama, havuzlama ve SE'nin ölçeklemesi genelde sayılmaz; hepsi bellekten okuyup yazar.
- **Gecikme**: tek girdinin uçtan uca süresi. Donanım, kitaplık, sayı duyarlığı, bellek düzeni ve batch boyutuna bağlıdır.

Bir katmanın süresi için kaba bir alt sınır (tavan modeli, roofline):

![Formül: t \gtrsim \max\left(\frac{\text{FLOP}}{\text{tepe FLOP/s}},\ \frac{\text{bayt}}{\text{bellek bant genişliği}}\right) + t_{\text{başlatma}}](gorsel/k3-form-10.png)

`t_(başlatma)`: her GPU çekirdeğinin (kernel) başlatma ve CPU tarafı yükü; batch 1'de onlarca mikrosaniyelik katman sayısı kadar birikir. MobileNetV3 ve EfficientNet-B0'da evrişim katmanı sayısı ResNet-50'den fazladır (62 ve 81'e karşı 53), SE'ler ve aktivasyonlar ayrı çekirdek ister. Bu yüzden MAC 10–19 kat azken GPU batch 1 gecikmesi azalmaz.

#### 10. Derinlik evrişiminin GPU'da düşük aritmetik yoğunluğu

**Aritmetik yoğunluk (arithmetic intensity)** = FLOP / bellek trafiği (bayt). Varsayım: girdi ve çıktı bir kez okunup yazılır (en iyi durum), float32 (4 bayt), batch *B* (§3'teki *B* matrisi değil), *C*ᵢₙ = *C*ₒᵤₜ = *C*, dolgu "same".

![Türetme kartı: 10. Derinlik evrişiminin GPU'da düşük aritmetik yoğunluğu](gorsel/k3-tur-08.png)

*Türetme kartı: Derinlik evrişiminin GPU'da düşük aritmetik yoğunluğu (adımlar numaralı).*

Bir GPU, tepe FLOP/s'ini bellek bant genişliğine bölen "kırılma noktası"nın üstündeki yoğunlukta hesap sınırlı (compute-bound), altında bellek sınırlıdır (memory-bound). Modern GPU'larda bu nokta onlarca FLOP/bayttır. 2,25 FLOP/bayt ile derinlik evrişimi her zaman bellek sınırlıdır: MAC'i 128 kat azaltmak süreyi ancak trafik kadar azaltır. D2L §7.5.1.5 aynı sonucu yazar: yoğun 3×3 her girdi okumasında 9*c*ₒ, derinlik 3×3 yalnız 9 çarpma-toplama yapar. Kodun 6. bölümü bunu ölçer.

#### 11. EfficientNetV2'de Fused-MBConv gerekçesi

Fused-MBConv, MBConv'un ilk iki katmanını (1×1 genişletme + *k*×*k* derinlik) tek bir yoğun *k*×*k* evrişimle değiştirir: *k*×*k* evrişim *C* → *tC*, ardından 1×1 izdüşüm *tC* → *C*. Piksel başına MAC'i karşılaştıralım (*s* = 1):

![Türetme kartı: 11. EfficientNetV2'de Fused-MBConv gerekçesi](gorsel/k3-tur-09.png)

*Türetme kartı: EfficientNetV2'de Fused-MBConv gerekçesi (adımlar numaralı).*

Fused-MBConv her zaman yaklaşık 5 kat *fazla* MAC yapar. Yine de erken aşamalarda (az kanal, büyük çözünürlük) daha hızlıdır: yoğun evrişim GPU'nun matris birimlerini doldurur; derinlik evrişimi bellek sınırlıdır ve ara geniş tensörü bir kez daha yazıp okumak gerekir. Geç aşamada (çok kanal, küçük çözünürlük) 5 kat MAC baskın olur ve MBConv kazanır. D2L §7.5.2.2'ye göre EfficientNetV2, aramada MAC yerine ölçülen eğitim hızını kullandı ve arama erken aşamalardaki derinlik bloklarını kendiliğinden yoğun 3×3 ile değiştirdi. torchvision'ın `efficientnet_v2_s` ayarında ilk üç aşama Fused-MBConv, son üç aşama MBConv'dur. Kodun 7. bölümü iki aşamayı ölçer.

#### 12. Mobil ve kenar hedefinde seçim ölçütü

1. **Hedef cihazda ölç.** Aynı çalışma zamanı (runtime), aynı duyarlık (fp16, int8), aynı batch ve aynı girdi boyu. MAC ve parametre yalnız ön elemedir.
2. **Gecikme bütçesinde en iyi doğruluk.** Modelleri doğruluk-gecikme düzleminde karşılaştır; aynı gecikmede daha doğru olanı seç (MobileNetV3 Şekil 1 böyle çizilir).
3. **Tepe bellek.** Aktivasyon belleği çoğu zaman ağırlık belleğinden önce sınırdır (MobileNetV2 Tablo 3).
4. **İşleç desteği ve nicemleme.** ReLU6 ve h-swish nicemlemeye dosttur; SiLU ve sigmoid bazı hızlandırıcılarda yavaş ya da desteksizdir. SE küresel havuzlama gerektirir; akış (pipeline) donanımında pahalı olabilir.
5. **Batch ve kullanım biçimi.** Sunucuda yüksek batch ile verim (throughput) önemlidir; kamerada batch 1 gecikmesi önemlidir. Sıralama ikisinde farklı çıkabilir (kodun 5. bölümü).

MobileNetV4 ve damıtmada (distillation) öğrenci modeli seçimi Aşama 8, Ders 0011'dedir.

### Elle örnek

#### A. Ters artık blok: *h* = *w* = 56, *d*′ = 24, *t* = 6, *k* = 3

Genişletilmiş kanal *td*′ = 144. Konum sayısı 56² = 3136.

***s* = 1, *d*′′ = 24.**

- Genişletme: 3136·24·144 = 3136·3456 = 10 838 016.
- Derinlik: 3136·144·9 = 3136·1296 = 4 064 256.
- İzdüşüm: 3136·144·24 = 10 838 016.
- Toplam: 25 740 288. Makale formülü: 3136·24·6·(24 + 9 + 24) = 3136·144·57 = 25 740 288. Aynı.
- Evrişim ağırlığı: 24·144 + 144·9 + 144·24 = 3456 + 1296 + 3456 = 8208. BN: 2(144 + 144 + 24) = 624. Toplam 8832.

***s* = 2, *d*′′ = 32.** Derinlik ve izdüşüm 28² = 784 konumda çalışır.

- Genişletme: yine 10 838 016 (56×56'da).
- Derinlik: 784·144·9 = 1 016 064.
- İzdüşüm: 784·144·32 = 3 612 672.
- Toplam: 15 466 752. Makale formülü 3136·144·(24 + 9 + 32) = 29 352 960 verir; neredeyse iki kat fazla.
- Ağırlık: 3456 + 1296 + 144·32 = 9360; BN 2(144 + 144 + 32) = 640; toplam 10 000.

**Karşılaştırma.** 24→24 standart 3×3: 3136·24·24·9 = 16 257 024. 144→144 standart 3×3: 585 252 864. Ters artık blok, 144 kanallı iç uzayda çalıştığı hâlde geniş standart evrişimin 0,044'ü kadar MAC yapar.

#### B. SE: 2 kanal, 2×2 uzam, `C/r_SE = 1`

`X_1 = [1 2; 3 6]`, `X_2 = [0 −2; 2 4]`. *W*₁ = (0,5 −1), *b*₁ = 0; *W*₂ = (2 −2)ᵀ, *b*₂ = 0.

![Türetme kartı: B. SE: 2 kanal, 2×2 uzam, C/r_SE = 1](gorsel/k3-tur-10.png)

*Türetme kartı: B. SE: 2 kanal, 2×2 uzam, C/r\_SE = 1 (adımlar numaralı).*

Okuma: ortalaması büyük olan kanal 1 güçlenir, kanal 2 bastırılır. Kapı uzamsal deseni değiştirmez; yalnız kanalın ölçeğini değiştirir.

#### C. h-swish ve swish

![Tablo](gorsel/k3-tab-03.png)

Örnek: *x* = 1: 1·4/6 = 0,666667; swish 1·*σ*(1) = 0,731059. En büyük fark *x* = ±3'tedir: |0 − (−0,142278)| = |3 − 2,857722| = 0,142278.

#### D. Bileşik ölçekleme sayıları

- *αβ*²*γ*² = 1,2·1,21·1,3225 = 1,452·1,3225 = 1,92027.
- *ϕ* = 1: *d* = 1,2, *w* = 1,1, *r* = 1,15 (224 → 258). FLOPS çarpanı 1,920. Yayımlanan B1 bu değerleri kullanmaz: *w* = 1,0, *d* = 1,1, çözünürlük 240.
- *ϕ* = 2: *d* = 1,44, *w* = 1,21, *r* = 1,3225 (224 → 296). Çarpan 1,92027² = 3,687.
- *ϕ* = 3: *d* = 1,728, *w* = 1,331, *r* = 1,5209 (224 → 341). Çarpan 7,081; hedef 2³ = 8.

#### E. Çökme olasılığı, *n* = 2

- *m* = 2: (1 + 2)/4 = 0,75. Dört işaret deseninden yalnız (+, +) tersinir.
- *m* = 3: 4/8 = 0,5. En az iki pozitifli desenler: `C(3, 2)+C(3, 3) = 4`.
- *m* = 5: 6/32 = 0,1875.

Kodun 1. ve 2. bölümü bu sayıların hepsini basar.

### Kod: sıfırdan ve ölçüm

Dosya: `asama-5/kod/0006_verimli_cnn.py`. Çalıştırma (GPU sarmalayıcısıyla):

```
asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-5/kod/0006_verimli_cnn.py
```

Ortam: Python 3.12, PyTorch 2.15.0+cu132, torchvision 0.29.2, NumPy 2.5.4, Matplotlib 3.11.2; GPU: RTX 5070 Ti. Süre yaklaşık iki dakika. Tohum sabit. Ağırlıklar rastgeledir; hiçbir şey indirilmez. Parametre, MAC ve gecikme ağırlığın değerine bağlı değildir. Tepe GPU belleği 2,36 GB.

**Yardımcılar ve sınıflar.**

- `mac_say(model, x)`: `FlopCounterMode` evrişim ve matris çarpımının FLOP'unu sayar; 2'ye bölünce MAC çıkar. Gruplu evrişimi doğru sayar (ağırlık şekli *C*ₒᵤₜ×*C*ᵢₙ/*g*×*k*×*k*).
- `SikistirUyar`: SE formülünün satır satır karşılığı. `x.mean(dim=(2, 3))` sıkıştırır; `azalt` = *W*₁, *b*₁; `genislet` = *W*₂, *b*₂; `s[:, :, None, None]` kapıyı (*B*, *C*, 1, 1) şekline getirip yayınla (broadcast) her piksele uygular.
- `kna(...)`: evrişim + BatchNorm + isteğe bağlı aktivasyon. `groups=c_gen` derinlik evrişimini kurar. `eps` parametresi BN'nin *ε*'udur (aşağıda neden gerektiğini göreceğiz).
- `TersArtik`: Tablo 1. `c_gen != c_in` değilse genişletme katmanı atlanır (*t* = 1). İzdüşümde `akt=None`: doğrusal darboğaz. `kisayol` yalnız `s == 1 and c_in == c_out`. `se_ara > 0` ise SE derinlik evrişiminden sonra eklenir (V3 ve MBConv).
- `agirlik_kopyala`: torchvision bloğunun ağırlıklarını sırayla bizim bloğa kopyalar. torchvision SE'de 1×1 `Conv2d` kullanır, biz `Linear`; (*C*′, *C*, 1, 1) şekli (*C*′, *C*) yapılır. İki işlem aynıdır: 1×1 evrişim her piksele aynı doğrusal katmanı uygular; SE'de tek "piksel" vardır.
- `rastgele_bn`: BN istatistiklerini 0 ve 1'den uzaklaştırır; aksi hâlde *ε* farkı gibi hatalar görünmez.
- `mac_dagilimi`: her `Conv2d`/`Linear` çıkışına kanca (hook) takar. MAC = çıkış eleman sayısı × `m.weight[0].numel()` (bir çıkış elemanının okuduğu ağırlık sayısı, *C*ᵢₙ/*g*·*k*²). Katmanı derinlik, 1×1, standart ya da tam bağlı diye ayırır. Evrişim çıkışlarının toplam eleman sayısı aktivasyon trafiğinin vekilidir.
- `gecikme(model, x, isinma, tekrar)`: önce `isinma` kez çalıştırır (cuDNN algoritma seçimi, bellek ayırıcı, önbellek). Sonra her tekrarda saati başlatır, ileri geçişi yapar, `torch.cuda.synchronize()` ile GPU'nun bitirmesini bekler ve saati durdurur. Ortanca (median) ve 10./90. yüzdelik döner. CUDA çekirdekleri eşzamansızdır; senkronizasyon olmadan saat yalnız işin kuyruğa eklenme süresini ölçer.

**Bölümler.**

1. Elle örnek: A–E'nin sayıları; MAC'ler ayrıca `FlopCounterMode` ile sayılır.
2. Sarmal deneyi (MobileNetV2 Şekil 1'in yeniden üretimi): 400 noktalı 2B sarmal, rastgele *T* ∈ ℝᵐˣ², ReLU, sözde ters *T*⁺ ile geri izdüşüm. Sonra her *m* için 2000 rastgele *B* ile çöken nokta oranı ölçülür ve (1 + *m*)/2ᵐ ile karşılaştırılır. Çökmeyen noktalarda Önerme 2'nin ispatındaki sistem `B_T x = y_T` en küçük kareler ile çözülür ve *x* birebir geri bulunur mu bakılır.
3. Bloklar: altı torchvision bloğu (V2 adım 1 ve 2, V3 ReLU+SE ve h-swish+SE, B0 MBConv6 ve MBConv1) ile parametre sayısı ve çıktı karşılaştırması; SE'nin `torchvision.ops.SqueezeExcitation` ile karşılaştırması. Eşik: en büyük mutlak fark 10⁻⁵.
4. Model tablosu ve MAC dağılımı; B0–B3 ve Denklem 3'ün birebir uygulanması (`_efficientnet_conf` ile `w = 1,1^ϕ`, `d = 1,2^ϕ`).
5. Gecikme: CPU 4 iş parçacığı, batch 1, 10 ısınma, 50 tekrar; GPU batch 1 fp32, 30 ısınma, 100 tekrar; GPU batch 64 fp16 `channels_last`, 10 ısınma, 50 tekrar. Ayrıca senkronizasyonsuz yanlış ölçüm.
6. Aritmetik yoğunluk: 32×128×56×56 girdi; standart 3×3, 1×1 ve derinlik 3×3.
7. Fused-MBConv ile MBConv: erken aşama (48 kanal, 112×112, *t* = 4) ve geç aşama (160 kanal, 14×14, *t* = 6).

```
"""Ders 0006 — MobileNet ve EfficientNet: verimli CNN'ler.

Bölümler:
  1. Elle örnek sayıları: ters artık blok MAC ve parametre, SE, h-swish, bileşik ölçekleme
  2. ReLU'nun düşük boyutta bilgi kaybı: sarmal deneyi ve "çöken nokta" olasılığı (1+m)/2^m
  3. Ters artık blok, SE bloğu ve MBConv sıfırdan; torchvision bloklarıyla sayısal karşılaştırma
  4. ResNet-50, MobileNetV3-Large, EfficientNet-B0: parametre, MAC, MAC dağılımı;
     EfficientNet-B0..B3 ile bileşik ölçeklemenin MAC denetimi
  5. Gecikme: CPU ve GPU, ısınma, torch.cuda.synchronize, tekrar, ortanca
  6. GPU'da aritmetik yoğunluk: standart, derinlik (depthwise) ve 1x1 evrişim
  7. Fused-MBConv ile MBConv: erken ve geç aşamada MAC ve GPU süresi
GPU bölümleri araclar/gpu_calistir.py ile çalıştırılır. Ağırlıklar rastgele (indirme yok):
parametre, MAC ve gecikme ağırlığın değerine bağlı değildir. Tohum sabit.
"""
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                          # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.flop_counter import FlopCounterMode
from torchvision.ops import SqueezeExcitation

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
torch.manual_seed(0)                           # tohum sabit
torch.set_num_threads(4)                       # CPU süresi için sabit iş parçacığı sayısı
GPU = torch.cuda.is_available()
print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, "
      f"GPU: {torch.cuda.get_device_name(0) if GPU else 'yok'}")


def mac_say(model, x):
    """FlopCounterMode evrişim ve matris çarpımı FLOP'unu sayar; 1 MAC = 2 FLOP."""
    with FlopCounterMode(display=False) as sayac, torch.inference_mode():
        model(x)
    return sayac.get_total_flops() // 2


def param_say(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# 1. Elle örnek sayıları
# ---------------------------------------------------------------------------
print("\n=== 1. Elle örnek ===")
# 1a. Ters artık blok: h = w = 56, d' = 24, t = 6, k = 3
h, d1, t, k = 56, 24, 6, 3
for s, d2 in [(1, 24), (2, 32)]:
    ic = d1 * t                                # genişletilmiş kanal sayısı (144)
    ho = h // s                                # derinlik evrişimi ve izdüşüm bu boyda çalışır
    m_gen = h * h * d1 * ic                    # 1x1 genişletme: h*w*d'*(t d')
    m_der = ho * ho * ic * k * k               # kxk derinlik: (h/s)(w/s)*(t d')*k^2
    m_izd = ho * ho * ic * d2                  # 1x1 izdüşüm: (h/s)(w/s)*(t d')*d''
    makale = h * h * d1 * t * (d1 + k * k + d2)  # makale formülü h w d' t (d' + k^2 + d'')
    blok = nn.Sequential(nn.Conv2d(d1, ic, 1, bias=False), nn.Conv2d(ic, ic, k, s, 1, groups=ic, bias=False),
                         nn.Conv2d(ic, d2, 1, bias=False))
    sayac = mac_say(blok, torch.zeros(1, d1, h, h))
    print(f"s={s}, d''={d2}: genişletme {m_gen}, derinlik {m_der}, izdüşüm {m_izd}, toplam {m_gen + m_der + m_izd}, "
          f"sayaç {sayac}, makale formülü {makale}, ağırlık {param_say(blok)}")
print(f"standart 3x3, 24->24, 56x56: MAC {h * h * 24 * 24 * 9}; standart 3x3, 144->144: MAC {h * h * 144 * 144 * 9}")
print(f"blok / geniş standart = {25740288 / (h * h * 144 * 144 * 9):.5f}")

# 1b. SE: 2 kanal, 2x2 uzam; gizli boy 1
X = torch.tensor([[[[1., 2.], [3., 6.]], [[0., -2.], [2., 4.]]]])
z = X.mean(dim=(2, 3))                         # sıkıştır: küresel ortalama havuzlama
W1, b1 = torch.tensor([[0.5, -1.0]]), torch.zeros(1)
W2, b2 = torch.tensor([[2.0], [-2.0]]), torch.zeros(2)
u = torch.relu(z @ W1.T + b1)                  # azaltma katmanı + ReLU
a = u @ W2.T + b2                             # genişletme katmanı (kapı öncesi)
for ad, kapi in [("sigmoid", torch.sigmoid), ("h-sigmoid", nn.functional.hardsigmoid)]:
    g = kapi(a)
    print(f"SE ({ad}): z={z.tolist()}, u={u.tolist()}, a={a.tolist()}, kapı={[round(v, 6) for v in g[0].tolist()]}, "
          f"çıkış kanal1={(X[0, 0] * g[0, 0]).flatten().tolist()}, kanal2={[round(v, 6) for v in (X[0, 1] * g[0, 1]).flatten().tolist()]}")

# 1c. h-swish ve swish
xs = torch.tensor([-4., -3., -1., 0., 1., 3., 4.])
print("x       :", xs.tolist())
print("swish   :", [round(v, 6) for v in (xs * torch.sigmoid(xs)).tolist()])
print("h-swish :", [round(v, 6) for v in (xs * torch.clamp(xs + 3, 0, 6) / 6).tolist()])
print("nn.Hardswish eşit mi:", torch.equal(nn.functional.hardswish(xs), xs * torch.clamp(xs + 3, 0, 6) / 6))
izgara = torch.linspace(-6, 6, 120001, dtype=torch.float64)
fark = (izgara * torch.sigmoid(izgara) - nn.functional.hardswish(izgara)).abs()
print(f"[-6, 6] aralığında en büyük |swish - h-swish| = {fark.max():.6f}, x = {izgara[fark.argmax()]:.4f}")

# 1d. Bileşik ölçekleme
al, be, ga = 1.2, 1.1, 1.15
c = al * be ** 2 * ga ** 2
print(f"alpha*beta^2*gamma^2 = {c:.5f}")
for phi in [1, 2, 3]:
    print(f"phi={phi}: d={al ** phi:.4f}, w={be ** phi:.4f}, r={ga ** phi:.4f}, FLOP çarpanı {c ** phi:.4f} (2^phi={2 ** phi})")

# ---------------------------------------------------------------------------
# 2. ReLU'nun düşük boyutta bilgi kaybı (MobileNetV2 Şekil 1 ve Ek A)
# ---------------------------------------------------------------------------
print("\n=== 2. ReLU ile bilgi kaybı: sarmal R^2 -> R^m -> ReLU -> geri ===")
rng = np.random.default_rng(0)
ts = np.linspace(0.5, 4 * np.pi, 400)
sarmal = np.stack([ts * np.cos(ts), ts * np.sin(ts)], 1) / (4 * np.pi)   # 400 x 2, n = 2
boylar = [2, 3, 5, 15, 30]
fig, eks = plt.subplots(1, 6, figsize=(16, 2.9))
eks[0].scatter(sarmal[:, 0], sarmal[:, 1], c=ts, s=4, cmap="viridis")
eks[0].set_title("girdi (n=2)")
for e_, m in zip(eks[1:], boylar):
    T = rng.standard_normal((m, 2))            # rastgele gömme matrisi B (m x n)
    Y = np.maximum(sarmal @ T.T, 0)            # ReLU(Bx)
    geri = Y @ np.linalg.pinv(T).T             # makaledeki gibi T^{-1} (sözde ters) ile geri izdüşüm
    e_.scatter(geri[:, 0], geri[:, 1], c=ts, s=4, cmap="viridis")
    e_.set_title(f"m={m}")                     # T+ geri izdüşümü bükülmeyi de hata sayar; kayıp ölçüsü aşağıdaki tablo
for e_ in eks:
    e_.set_xticks([]); e_.set_yticks([]); e_.set_aspect("equal")
fig.tight_layout()
fig.savefig(CIKTI / "0006_relu_sarmal.png", dpi=110)
plt.close(fig)

# Önerme 2 koşulu: en az n pozitif koordinat (ve o satırların rütbesi n) -> ReLU(Bx) tersinir.
# Gauss B için (Bx)_i bağımsız ve simetrik: P(çöker) = sum_{j<n} C(m, j) / 2^m. n = 2 için (1 + m)/2^m.
print("   m | çöken oran (deney, 2000 B) | kuram (1+m)/2^m | tam geri kurulan oran (deney)")
for m in boylar:
    coken, kurulan = 0, 0
    for _ in range(2000):
        B = rng.standard_normal((m, 2))
        Z = sarmal @ B.T
        poz = Z > 0
        az = poz.sum(1) < 2                    # 2'den az pozitif koordinat: bilgi kaybı
        coken += az.sum()
        # Önerme 2'nin ispatındaki çözüm: pozitif koordinatların sistemi B_T x = y_T
        for i in np.flatnonzero(~az)[:5]:      # her B için ilk 5 uygun noktada çöz
            xg = np.linalg.lstsq(B[poz[i]], np.maximum(Z[i], 0)[poz[i]], rcond=None)[0]
            kurulan += np.allclose(xg, sarmal[i], atol=1e-10)
    print(f"  {m:2d} | {coken / (2000 * len(sarmal)):.6f}                   | {(1 + m) / 2 ** m:.6f}        | "
          f"{kurulan}/{2000 * 5}")

# ---------------------------------------------------------------------------
# 3. Bloklar sıfırdan
# ---------------------------------------------------------------------------
print("\n=== 3. Ters artık blok, SE ve MBConv sıfırdan; torchvision ile karşılaştırma ===")


class SikistirUyar(nn.Module):
    """SE: s = kapı(W2 akt(W1 z + b1) + b2), z_c = kanal c'nin uzamsal ortalaması; çıkış X_c * s_c."""

    def __init__(self, c, c_ara, akt=nn.ReLU, kapi=nn.Sigmoid):
        super().__init__()
        self.azalt = nn.Linear(c, c_ara)       # W1: c -> c_ara
        self.genislet = nn.Linear(c_ara, c)    # W2: c_ara -> c
        self.akt, self.kapi = akt(), kapi()

    def forward(self, x):
        z = x.mean(dim=(2, 3))                 # sıkıştır: (B, C, H, W) -> (B, C)
        s = self.kapi(self.genislet(self.akt(self.azalt(z))))  # uyar: (B, C), her biri (0, 1)
        return x * s[:, :, None, None]         # kanal başına ölçekle (broadcast)


def kna(c_in, c_out, k, s, gruplar, akt, eps=1e-5):
    """Evrişim + BatchNorm (+ aktivasyon). Evrişimde sapma yok: BN'nin beta'sı onun işini görür."""
    katmanlar = [nn.Conv2d(c_in, c_out, k, s, k // 2, groups=gruplar, bias=False), nn.BatchNorm2d(c_out, eps=eps)]
    if akt is not None:
        katmanlar.append(akt())
    return nn.Sequential(*katmanlar)


class TersArtik(nn.Module):
    """MobileNetV2 Tablo 1: 1x1 genişlet (akt) -> kxk derinlik (akt) -> [SE] -> 1x1 izdüşüm (DOĞRUSAL).
    Kısayol yalnız s = 1 ve c_in = c_out iken. se_ara > 0 ise SE eklenir (MobileNetV3 / MBConv)."""

    def __init__(self, c_in, c_out, c_gen, k=3, s=1, akt=nn.ReLU6, se_ara=0, se_akt=nn.ReLU, se_kapi=nn.Sigmoid,
                 eps=1e-5):
        super().__init__()
        katmanlar = []
        if c_gen != c_in:                      # t = 1 ise genişletme katmanı yok
            katmanlar.append(kna(c_in, c_gen, 1, 1, 1, akt, eps))
        katmanlar.append(kna(c_gen, c_gen, k, s, c_gen, akt, eps))   # gruplar = kanal sayısı: derinlik evrişimi
        if se_ara:
            katmanlar.append(SikistirUyar(c_gen, se_ara, se_akt, se_kapi))  # SE geniş temsilde
        katmanlar.append(kna(c_gen, c_out, 1, 1, 1, None, eps))       # doğrusal darboğaz: aktivasyon yok
        self.govde = nn.Sequential(*katmanlar)
        self.kisayol = s == 1 and c_in == c_out

    def forward(self, x):
        y = self.govde(x)
        return x + y if self.kisayol else y


def agirlik_kopyala(benim, onun):
    """İki modülün state_dict'i aynı sıradadır; SE'de torchvision 1x1 Conv kullanır, biz Linear:
    (C', C, 1, 1) şekli (C', C) yapılır."""
    hedef = benim.state_dict()
    for (ad, v), (_, w) in zip(hedef.items(), onun.state_dict().items()):
        assert v.numel() == w.numel(), (ad, v.shape, w.shape)
        hedef[ad] = w.reshape(v.shape).clone()
    benim.load_state_dict(hedef)


def rastgele_bn(model):
    """BN istatistiklerini 0/1'den uzaklaştır; karşılaştırma her terimi sınasın."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.copy_(torch.randn(m.num_features, generator=g) * 0.1)
                m.running_var.copy_(torch.rand(m.num_features, generator=g) + 0.5)
                m.weight.copy_(torch.rand(m.num_features, generator=g) + 0.5)
                m.bias.copy_(torch.randn(m.num_features, generator=g) * 0.1)


mv2 = torchvision.models.mobilenet_v2()
mv3 = torchvision.models.mobilenet_v3_large()
eb0 = torchvision.models.efficientnet_b0()
for m in (mv2, mv3, eb0):
    rastgele_bn(m)
    m.eval()
hs, hsig = nn.Hardswish, nn.Hardsigmoid
karsilastir = [
    ("MobileNetV2 features[3] (24->24, t=6, s=1)", mv2.features[3], TersArtik(24, 24, 144, 3, 1), 56),
    ("MobileNetV2 features[4] (24->32, t=6, s=2)", mv2.features[4], TersArtik(24, 32, 144, 3, 2), 56),
    ("MobileNetV3 features[5] (40->40, exp 120, k5, SE, ReLU)", mv3.features[5],
     TersArtik(40, 40, 120, 5, 1, nn.ReLU, se_ara=32, se_kapi=hsig, eps=1e-3), 28),
    ("MobileNetV3 features[13] (112->160, exp 672, k5, s2, SE, h-swish)", mv3.features[13],
     TersArtik(112, 160, 672, 5, 2, hs, se_ara=168, se_kapi=hsig, eps=1e-3), 14),
    ("EfficientNet-B0 features[2][1] MBConv6 (24->24, k3, SE, SiLU)", eb0.features[2][1],
     TersArtik(24, 24, 144, 3, 1, nn.SiLU, se_ara=6, se_akt=nn.SiLU), 56),
    ("EfficientNet-B0 features[1][0] MBConv1 (32->16, k3, SE)", eb0.features[1][0],
     TersArtik(32, 16, 32, 3, 1, nn.SiLU, se_ara=8, se_akt=nn.SiLU), 112),
]
x_g = torch.Generator().manual_seed(2)
for ad, onun, benim, boy in karsilastir:
    agirlik_kopyala(benim, onun)
    benim.eval()
    c_in = benim.govde[0][0].in_channels
    x = torch.randn(2, c_in, boy, boy, generator=x_g)
    with torch.inference_mode():
        fark = (benim(x) - onun(x)).abs().max().item()
    print(f"{ad}: parametre benim {param_say(benim)} / torchvision {param_say(onun)}, "
          f"en büyük fark {fark:.2e} -> {'TUTTU' if fark < 1e-5 and param_say(benim) == param_say(onun) else 'TUTMADI'}")

se_b = SikistirUyar(144, 36)
se_t = SqueezeExcitation(144, 36)
agirlik_kopyala(se_b, se_t)
x = torch.randn(2, 144, 14, 14, generator=x_g)
with torch.inference_mode():
    print(f"SE (144, 36) ops.SqueezeExcitation ile: parametre {param_say(se_b)} (formül 2*144*36+36+144 = "
          f"{2 * 144 * 36 + 36 + 144}), en büyük fark {(se_b(x) - se_t(x)).abs().max():.2e}")
    s = torch.sigmoid(se_b.genislet(torch.relu(se_b.azalt(x.mean(dim=(2, 3))))))
    print(f"kapı aralığı [{s.min():.4f}, {s.max():.4f}]; SE MAC 2*144*36 = {2 * 144 * 36}, "
          f"14x14 derinlik 3x3 MAC = {14 * 14 * 144 * 9}")

# ---------------------------------------------------------------------------
# 4. Model tablosu: parametre, MAC, MAC dağılımı
# ---------------------------------------------------------------------------
print("\n=== 4. Parametre ve MAC (224x224, batch 1) ===")


def mac_dagilimi(model, x):
    """Her Conv2d/Linear için MAC = çıkış eleman sayısı * (C_in/g * k_h * k_w). Türlere ayır;
    ayrıca evrişim çıkışlarının toplam eleman sayısı (aktivasyon trafiği vekili) ve katman sayısı."""
    tur = {"standart kxk": 0, "1x1": 0, "derinlik": 0, "tam bağlı": 0}
    akt = [0, 0]

    def kanca(m, girdi, cikti):
        mac = cikti.numel() * m.weight[0].numel()   # her çıkış elemanı bir çekirdek dilimini okur
        if isinstance(m, nn.Linear):
            tur["tam bağlı"] += mac
            return
        akt[0] += cikti.numel()
        akt[1] += 1
        if m.groups == m.in_channels and m.groups > 1:
            tur["derinlik"] += mac
        elif m.kernel_size == (1, 1):
            tur["1x1"] += mac
        else:
            tur["standart kxk"] += mac

    kancalar = [m.register_forward_hook(kanca) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.inference_mode():
        model(x)
    for kc in kancalar:
        kc.remove()
    return tur, akt[0], akt[1]


modeller = {"ResNet-50": torchvision.models.resnet50(), "MobileNetV3-Large": mv3, "EfficientNet-B0": eb0}
makale = {"ResNet-50": "26M, 4.1B (EfficientNet Tablo 2)", "MobileNetV3-Large": "5.4M, 219M (V3 Tablo 3)",
          "EfficientNet-B0": "5.3M, 0.39B (EfficientNet Tablo 2)"}
x224 = torch.randn(1, 3, 224, 224)
tablo = {}
for ad, m in modeller.items():
    m.eval()
    p, mac = param_say(m), mac_say(m, x224)
    tur, akt, katman = mac_dagilimi(m, x224)
    toplam = sum(tur.values())
    tablo[ad] = {"param": p, "mac": mac}
    print(f"{ad:18s} parametre {p:10,d}  MAC {mac:13,d}  (makale: {makale[ad]})  kanca toplamı {toplam:13,d}")
    print("   MAC payı: " + ", ".join(f"{k} %{100 * v / toplam:.1f}" for k, v in tur.items())
          + f" | evrişim katmanı {katman}, evrişim çıkış elemanı {akt:,d}, MAC/çıkış elemanı {toplam / akt:.0f}")

print("-- EfficientNet B0..B3: bileşik ölçekleme denetimi (torchvision çarpanları, makale çözünürlüğü)")
from torchvision.models.efficientnet import EfficientNet, _efficientnet_conf


def blok_sayisi(model):
    return sum(len(asama) for asama in model.features[1:-1])   # kök ve son 1x1 hariç MBConv blokları


ebler = [("b0", torchvision.models.efficientnet_b0, 1.0, 1.0, 224), ("b1", torchvision.models.efficientnet_b1, 1.0, 1.1, 240),
         ("b2", torchvision.models.efficientnet_b2, 1.1, 1.2, 260), ("b3", torchvision.models.efficientnet_b3, 1.2, 1.4, 300)]
mac0 = None
for ad, f, w, d, r in ebler:
    m = f().eval()
    mac = mac_say(m, torch.zeros(1, 3, r, r))
    mac0 = mac0 or mac
    tur, _, _ = mac_dagilimi(m, torch.zeros(1, 3, r, r))
    print(f"{ad}: w={w}, d={d}, r={r}: parametre {param_say(m):10,d}, MAC {mac:13,d}, B0'a oran {mac / mac0:.3f}, "
          f"d*w^2*(r/224)^2 = {d * w * w * (r / 224) ** 2:.3f}, blok {blok_sayisi(m)} (etkin d {blok_sayisi(m) / 16:.3f}), "
          f"derinlik payı %{100 * tur['derinlik'] / sum(tur.values()):.1f}")
print("-- Denklem (3) birebir: d = 1.2^phi, w = 1.1^phi, r = round(224 * 1.15^phi)")
for phi in [0, 1, 2, 3]:
    ayar, son_kanal = _efficientnet_conf("efficientnet_b0", width_mult=1.1 ** phi, depth_mult=1.2 ** phi)
    m = EfficientNet(ayar, dropout=0.2, last_channel=son_kanal).eval()
    r = round(224 * 1.15 ** phi)
    mac = mac_say(m, torch.zeros(1, 3, r, r))
    mac_phi0 = mac if phi == 0 else mac_phi0
    print(f"phi={phi}: r={r}, blok {blok_sayisi(m)}, parametre {param_say(m):10,d}, MAC {mac:13,d}, "
          f"oran {mac / mac_phi0:.3f}, kuram 1.92027^phi = {1.92027 ** phi:.3f}, 2^phi = {2 ** phi}")

# ---------------------------------------------------------------------------
# 5. Gecikme ölçümü
# ---------------------------------------------------------------------------
print("\n=== 5. Gecikme (batch 1, 224x224; ortanca) ===")


def gecikme(model, x, isinma, tekrar):
    """Her tekrarda: senkronize et, saati başlat, ileri geçiş, senkronize et, saati durdur.
    CUDA çekirdekleri eşzamansızdır; synchronize olmadan saat yalnız kuyruğa ekleme süresini ölçer."""
    cuda = x.is_cuda
    sureler = []
    with torch.inference_mode():
        for _ in range(isinma):                # ısınma: cuDNN algoritma seçimi, önbellek, bellek ayırıcı
            model(x)
        if cuda:
            torch.cuda.synchronize()
        for _ in range(tekrar):
            t0 = time.perf_counter()
            model(x)
            if cuda:
                torch.cuda.synchronize()
            sureler.append(time.perf_counter() - t0)
    s = np.array(sureler) * 1e3
    return float(np.median(s)), float(np.percentile(s, 10)), float(np.percentile(s, 90))


torch.backends.cudnn.benchmark = True          # sabit girdi şekli: en hızlı cuDNN algoritmasını seç
for ad, m in modeller.items():
    ort, p10, p90 = gecikme(m, x224, 10, 50)
    tablo[ad]["cpu"] = ort
    print(f"CPU (4 iş parçacığı) {ad:18s}: ortanca {ort:7.2f} ms  [p10 {p10:.2f}, p90 {p90:.2f}]  50 tekrar")
if GPU:
    for ad, m in modeller.items():
        mg = m.cuda()
        xg = x224.cuda()
        ort, p10, p90 = gecikme(mg, xg, 30, 100)
        tablo[ad]["gpu1"] = ort
        print(f"GPU batch 1 fp32     {ad:18s}: ortanca {ort:7.2f} ms  [p10 {p10:.2f}, p90 {p90:.2f}]  100 tekrar")
    for ad, m in modeller.items():
        mg = m.cuda().to(memory_format=torch.channels_last)
        xg = torch.randn(64, 3, 224, 224, device="cuda").to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            ort, p10, p90 = gecikme(mg, xg, 10, 50)
        tablo[ad]["gpu64"] = ort
        print(f"GPU batch 64 fp16 CL {ad:18s}: ortanca {ort:7.2f} ms -> {64 / ort * 1e3:7.0f} görüntü/s  50 tekrar")
    print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")

    # Yanlış ölçüm: synchronize yok
    m = modeller["ResNet-50"].float().to(memory_format=torch.contiguous_format)
    xg = torch.randn(64, 3, 224, 224, device="cuda")
    with torch.inference_mode():
        for _ in range(5):
            m(xg)
        torch.cuda.synchronize()
        t0 = time.perf_counter(); m(xg); t1 = time.perf_counter()
        torch.cuda.synchronize(); t2 = time.perf_counter()
    print(f"ResNet-50 batch 64 fp32 tek çağrı: synchronize olmadan {1e3 * (t1 - t0):.2f} ms, "
          f"synchronize ile {1e3 * (t2 - t0):.2f} ms")

    fig, eks = plt.subplots(1, 4, figsize=(15, 3.4))
    adlar = list(tablo)
    renk = ["#1f5fbf", "#c2571a", "#2e8b57"]
    for e_, (anahtar, baslik) in zip(eks, [("mac", "MAC (milyar)"), ("cpu", "CPU batch 1 (ms)"),
                                           ("gpu1", "GPU batch 1 fp32 (ms)"), ("gpu64", "GPU batch 64 fp16 (ms)")]):
        deger = [tablo[a][anahtar] / (1e9 if anahtar == "mac" else 1) for a in adlar]
        e_.bar(range(3), deger, color=renk)
        e_.set_xticks(range(3), ["ResNet-50", "MNv3-L", "EffNet-B0"])
        e_.set_title(baslik)
        for i, v in enumerate(deger):
            e_.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(CIKTI / "0006_mac_gecikme.png", dpi=110)
    plt.close(fig)

# ---------------------------------------------------------------------------
# 6. GPU'da aritmetik yoğunluk
# ---------------------------------------------------------------------------
if GPU:
    print("\n=== 6. Aritmetik yoğunluk (GPU, fp32, x: 32x128x56x56) ===")
    Bt, C, H = 32, 128, 56
    x = torch.randn(Bt, C, H, H, device="cuda")
    katmanlar = [("standart 3x3", nn.Conv2d(C, C, 3, padding=1, bias=False)),
                 ("1x1", nn.Conv2d(C, C, 1, bias=False)),
                 ("derinlik 3x3", nn.Conv2d(C, C, 3, padding=1, groups=C, bias=False))]
    yog = []
    for ad, m in katmanlar:
        m = m.cuda()
        mac = Bt * H * H * m.weight[0].numel() * C
        bayt = 4 * (2 * x.numel() + m.weight.numel())     # en az trafik: girdi oku + çıkış yaz + ağırlık
        ort, _, _ = gecikme(m, x, 20, 100)
        yog.append((ad, mac, bayt, ort))
        print(f"{ad:13s}: MAC {mac:13,d}, en az bayt {bayt:11,d}, FLOP/bayt {2 * mac / bayt:7.1f}, "
              f"süre {ort:7.3f} ms, {2 * mac / ort / 1e9:7.2f} TFLOP/s, {bayt / ort / 1e6:7.1f} GB/s")
    print(f"derinlik / standart: MAC oranı {yog[2][1] / yog[0][1]:.4f}, süre oranı {yog[2][3] / yog[0][3]:.4f}")

# ---------------------------------------------------------------------------
# 7. Fused-MBConv ile MBConv
# ---------------------------------------------------------------------------
if GPU:
    print("\n=== 7. Fused-MBConv ile MBConv (GPU, fp16 autocast, channels_last, SE yok) ===")

    def mbconv(c, t, k=3):
        return nn.Sequential(kna(c, c * t, 1, 1, 1, nn.SiLU), kna(c * t, c * t, k, 1, c * t, nn.SiLU),
                             kna(c * t, c, 1, 1, 1, None))

    def fused(c, t, k=3):
        return nn.Sequential(kna(c, c * t, k, 1, 1, nn.SiLU), kna(c * t, c, 1, 1, 1, None))

    # geç aşamada iş küçüktür; gürültüyü azaltmak için batch 256 ve üç tur x 200 tekrarın ortancası
    for asama, c, t, boy, bt in [("erken: 48 kanal, 112x112, batch 32", 48, 4, 112, 32),
                                 ("geç: 160 kanal, 14x14, batch 256", 160, 6, 14, 256)]:
        x = torch.randn(bt, c, boy, boy, device="cuda").to(memory_format=torch.channels_last)
        sonuc = []
        for ad, f in [("MBConv", mbconv), ("Fused-MBConv", fused)]:
            m = f(c, t).cuda().eval().to(memory_format=torch.channels_last)
            mac = mac_say(m, x)
            with torch.autocast("cuda", dtype=torch.float16):
                ort = float(np.median([gecikme(m, x, 20, 200)[0] for _ in range(3)]))
            sonuc.append((ad, param_say(m), mac, ort))
        for ad, p, mac, ort in sonuc:
            print(f"{asama:34s} {ad:12s}: parametre {p:8,d}, MAC {mac:14,d}, süre {ort:7.3f} ms, "
                  f"{2 * mac / ort / 1e9:6.2f} TFLOP/s")
        print(f"   Fused / MBConv: MAC {sonuc[1][2] / sonuc[0][2]:.2f} kat, süre {sonuc[1][3] / sonuc[0][3]:.2f} kat")
```

Çıktı (bu makinede gerçek çalıştırma):

```
torch 2.15.0+cu132, torchvision 0.29.2+cu132, GPU: NVIDIA GeForce RTX 5070 Ti

=== 1. Elle örnek ===
s=1, d''=24: genişletme 10838016, derinlik 4064256, izdüşüm 10838016, toplam 25740288, sayaç 25740288, makale formülü 25740288, ağırlık 8208
s=2, d''=32: genişletme 10838016, derinlik 1016064, izdüşüm 3612672, toplam 15466752, sayaç 15466752, makale formülü 29352960, ağırlık 9360
standart 3x3, 24->24, 56x56: MAC 16257024; standart 3x3, 144->144: MAC 585252864
blok / geniş standart = 0.04398
SE (sigmoid): z=[[3.0, 1.0]], u=[[0.5]], a=[[1.0, -1.0]], kapı=[0.731059, 0.268941], çıkış kanal1=[0.7310585975646973, 1.4621171951293945, 2.193175792694092, 4.386351585388184], kanal2=[0.0, -0.537883, 0.537883, 1.075766]
SE (h-sigmoid): z=[[3.0, 1.0]], u=[[0.5]], a=[[1.0, -1.0]], kapı=[0.666667, 0.333333], çıkış kanal1=[0.6666666865348816, 1.3333333730697632, 2.0, 4.0], kanal2=[0.0, -0.666667, 0.666667, 1.333333]
x       : [-4.0, -3.0, -1.0, 0.0, 1.0, 3.0, 4.0]
swish   : [-0.071945, -0.142278, -0.268941, 0.0, 0.731059, 2.857722, 3.928055]
h-swish : [-0.0, -0.0, -0.333333, 0.0, 0.666667, 3.0, 4.0]
nn.Hardswish eşit mi: True
[-6, 6] aralığında en büyük |swish - h-swish| = 0.142278, x = -3.0000
alpha*beta^2*gamma^2 = 1.92027
phi=1: d=1.2000, w=1.1000, r=1.1500, FLOP çarpanı 1.9203 (2^phi=2)
phi=2: d=1.4400, w=1.2100, r=1.3225, FLOP çarpanı 3.6874 (2^phi=4)
phi=3: d=1.7280, w=1.3310, r=1.5209, FLOP çarpanı 7.0809 (2^phi=8)

=== 2. ReLU ile bilgi kaybı: sarmal R^2 -> R^m -> ReLU -> geri ===
   m | çöken oran (deney, 2000 B) | kuram (1+m)/2^m | tam geri kurulan oran (deney)
   2 | 0.748809                   | 0.750000        | 9889/10000
   3 | 0.500295                   | 0.500000        | 10000/10000
   5 | 0.187974                   | 0.187500        | 10000/10000
  15 | 0.000628                   | 0.000488        | 10000/10000
  30 | 0.000000                   | 0.000000        | 10000/10000

=== 3. Ters artık blok, SE ve MBConv sıfırdan; torchvision ile karşılaştırma ===
MobileNetV2 features[3] (24->24, t=6, s=1): parametre benim 8832 / torchvision 8832, en büyük fark 0.00e+00 -> TUTTU
MobileNetV2 features[4] (24->32, t=6, s=2): parametre benim 10000 / torchvision 10000, en büyük fark 0.00e+00 -> TUTTU
MobileNetV3 features[5] (40->40, exp 120, k5, SE, ReLU): parametre benim 20992 / torchvision 20992, en büyük fark 2.38e-07 -> TUTTU
MobileNetV3 features[13] (112->160, exp 672, k5, s2, SE, h-swish): parametre benim 429224 / torchvision 429224, en büyük fark 1.19e-07 -> TUTTU
EfficientNet-B0 features[2][1] MBConv6 (24->24, k3, SE, SiLU): parametre benim 10710 / torchvision 10710, en büyük fark 2.38e-07 -> TUTTU
EfficientNet-B0 features[1][0] MBConv1 (32->16, k3, SE): parametre benim 1448 / torchvision 1448, en büyük fark 1.19e-07 -> TUTTU
SE (144, 36) ops.SqueezeExcitation ile: parametre 10548 (formül 2*144*36+36+144 = 10548), en büyük fark 2.38e-07
kapı aralığı [0.4528, 0.5455]; SE MAC 2*144*36 = 10368, 14x14 derinlik 3x3 MAC = 254016

=== 4. Parametre ve MAC (224x224, batch 1) ===
ResNet-50          parametre 25,557,032  MAC 4,089,184,256  (makale: 26M, 4.1B (EfficientNet Tablo 2))  kanca toplamı 4,089,184,256
   MAC payı: standart kxk %48.1, 1x1 %51.8, derinlik %0.0, tam bağlı %0.1 | evrişim katmanı 53, evrişim çıkış elemanı 11,113,984, MAC/çıkış elemanı 368
MobileNetV3-Large  parametre  5,483,032  MAC   216,589,760  (makale: 5.4M, 219M (V3 Tablo 3))  kanca toplamı   216,589,760
   MAC payı: standart kxk %2.5, 1x1 %87.8, derinlik %8.5, tam bağlı %1.2 | evrişim katmanı 62, evrişim çıkış elemanı 4,404,888, MAC/çıkış elemanı 49
EfficientNet-B0    parametre  5,288,548  MAC   385,814,752  (makale: 5.3M, 0.39B (EfficientNet Tablo 2))  kanca toplamı   385,814,752
   MAC payı: standart kxk %2.8, 1x1 %87.9, derinlik %9.0, tam bağlı %0.3 | evrişim katmanı 81, evrişim çıkış elemanı 6,747,036, MAC/çıkış elemanı 57
-- EfficientNet B0..B3: bileşik ölçekleme denetimi (torchvision çarpanları, makale çözünürlüğü)
b0: w=1.0, d=1.0, r=224: parametre  5,288,548, MAC   385,814,752, B0'a oran 1.000, d*w^2*(r/224)^2 = 1.000, blok 16 (etkin d 1.000), derinlik payı %9.0
b1: w=1.0, d=1.1, r=240: parametre  7,794,184, MAC   686,802,832, B0'a oran 1.780, d*w^2*(r/224)^2 = 1.263, blok 23 (etkin d 1.438), derinlik payı %8.8
b2: w=1.1, d=1.2, r=260: parametre  9,109,994, MAC   993,561,872, B0'a oran 2.575, d*w^2*(r/224)^2 = 1.956, blok 23 (etkin d 1.438), derinlik payı %8.0
b3: w=1.2, d=1.4, r=300: parametre 12,233,232, MAC 1,827,141,392, B0'a oran 4.736, d*w^2*(r/224)^2 = 3.616, blok 26 (etkin d 1.625), derinlik payı %7.3
-- Denklem (3) birebir: d = 1.2^phi, w = 1.1^phi, r = round(224 * 1.15^phi)
phi=0: r=224, blok 16, parametre  5,288,548, MAC   385,814,752, oran 1.000, kuram 1.92027^phi = 1.000, 2^phi = 1
phi=1: r=258, blok 23, parametre  9,109,994, MAC   992,629,472, oran 2.573, kuram 1.92027^phi = 1.920, 2^phi = 2
phi=2: r=296, blok 26, parametre 12,233,232, MAC 1,809,892,064, oran 4.691, kuram 1.92027^phi = 3.687, 2^phi = 4
phi=3: r=341, blok 31, parametre 16,338,888, MAC 3,250,498,024, oran 8.425, kuram 1.92027^phi = 7.081, 2^phi = 8

=== 5. Gecikme (batch 1, 224x224; ortanca) ===
CPU (4 iş parçacığı) ResNet-50         : ortanca   75.40 ms  [p10 58.28, p90 247.48]  50 tekrar
CPU (4 iş parçacığı) MobileNetV3-Large : ortanca   23.47 ms  [p10 18.64, p90 32.46]  50 tekrar
CPU (4 iş parçacığı) EfficientNet-B0   : ortanca   25.53 ms  [p10 20.91, p90 35.54]  50 tekrar
GPU batch 1 fp32     ResNet-50         : ortanca    4.35 ms  [p10 3.98, p90 9.57]  100 tekrar
GPU batch 1 fp32     MobileNetV3-Large : ortanca    4.46 ms  [p10 4.00, p90 11.97]  100 tekrar
GPU batch 1 fp32     EfficientNet-B0   : ortanca    6.63 ms  [p10 5.48, p90 21.77]  100 tekrar
GPU batch 64 fp16 CL ResNet-50         : ortanca   17.03 ms ->    3758 görüntü/s  50 tekrar
GPU batch 64 fp16 CL MobileNetV3-Large : ortanca    6.86 ms ->    9335 görüntü/s  50 tekrar
GPU batch 64 fp16 CL EfficientNet-B0   : ortanca    8.46 ms ->    7566 görüntü/s  50 tekrar
tepe GPU belleği: 2.36 GB
ResNet-50 batch 64 fp32 tek çağrı: synchronize olmadan 5.32 ms, synchronize ile 40.74 ms

=== 6. Aritmetik yoğunluk (GPU, fp32, x: 32x128x56x56) ===
standart 3x3 : MAC 14,797,504,512, en az bayt 103,350,272, FLOP/bayt   286.4, süre   0.988 ms,   29.95 TFLOP/s,   104.6 GB/s
1x1          : MAC 1,644,167,168, en az bayt 102,825,984, FLOP/bayt    32.0, süre   0.262 ms,   12.57 TFLOP/s,   393.1 GB/s
derinlik 3x3 : MAC   115,605,504, en az bayt 102,765,056, FLOP/bayt     2.2, süre   0.322 ms,    0.72 TFLOP/s,   319.4 GB/s
derinlik / standart: MAC oranı 0.0078, süre oranı 0.3256

=== 7. Fused-MBConv ile MBConv (GPU, fp16 autocast, channels_last, SE yok) ===
erken: 48 kanal, 112x112, batch 32 MBConv      : parametre   21,024, MAC  8,092,385,280, süre   3.206 ms,   5.05 TFLOP/s
erken: 48 kanal, 112x112, batch 32 Fused-MBConv: parametre   92,640, MAC 36,993,761,280, süre   2.358 ms,  31.38 TFLOP/s
   Fused / MBConv: MAC 4.57 kat, süre 0.74 kat
geç: 160 kanal, 14x14, batch 256   MBConv      : parametre  320,000, MAC 15,847,587,840, süre   1.872 ms,  16.93 TFLOP/s
geç: 160 kanal, 14x14, batch 256   Fused-MBConv: parametre 1,538,240, MAC 77,070,336,000, süre   2.399 ms,  64.24 TFLOP/s
   Fused / MBConv: MAC 4.86 kat, süre 1.28 kat
```

**Okuma.**

- **1. bölüm:** elle örneğin bütün sayıları birebir çıkar. Sayaç MAC'i elle hesapla aynıdır. *s* = 2 blokta makale formülü 29 352 960, gerçek 15 466 752.
- **2. bölüm:** ölçülen çöken oran kuramı izler: *m* = 2 için 0,7488 (kuram 0,75), *m* = 3 için 0,5003 (0,5), *m* = 5 için 0,1880 (0,1875). *m* = 15'te 0,000628 ile 0,000488 arasındaki fark gürültüdür: sarmalın komşu noktaları aynı *B* ile birlikte çöker, örnekler bağımsız değildir; beklenen çöken nokta yalnız yaklaşık 390'dır ve 2000 *B*'nin azı bunu üretir. Çökmeyen noktaların hepsi birebir geri kurulur; yalnız *m* = 2'de 10 000 noktanın 111'i 10⁻¹⁰ eşiğini geçemez: iki satır neredeyse paralelse `B_T` kötü koşulludur. Şekil 4'te *m* = 2, 3 sarmalı parçalar, *m* = 15, 30 sarmalı korur.
- **3. bölüm:** altı bloğun hepsi TUTTU: parametre sayısı aynı, fark 10⁻⁷ düzeyinde ya da 0. İlk çalıştırmada iki MobileNetV3 bloğu 9×10⁻⁴ farkla TUTMADI. Neden: torchvision MobileNetV3'te BN *ε* = 0,001, bizde varsayılan 10⁻⁵ idi. `eps` parametresi eklenince fark kayboldu. SE parametresi formülle aynı: 10 548. SE'nin MAC'i (10 368) aynı bloktaki 14×14 derinlik evrişiminin (254 016) yüzde 4'ü.
- **4. bölüm:** sayılar makaleyle uyumlu: ResNet-50 25,6M / 4,09 milyar MAC (makale 26M, 4,1B), MobileNetV3-Large 5,48M / 217M (5,4M, 219M), EfficientNet-B0 5,29M / 386M (5,3M, 0,39B). EfficientNet'in "FLOPS" dediği sayı aslında MAC'tir: 0,39B bizim MAC sayımıza eşittir; FLOP olsaydı 0,77B olurdu. İki mobil ağda MAC'in %88'i 1×1 evrişimde, yalnız %9'u derinlik evrişiminde. ResNet-50'de evrişim çıkışı başına 368 MAC, MobileNetV3'te 49, B0'da 57: mobil ağlar her yazdığı aktivasyon elemanı için çok daha az iş yapar.
- **4. bölüm, bileşik ölçekleme:** Denklem 3'ü birebir uygulayınca MAC oranları 2,573 / 4,691 / 8,425; kuram 1,920 / 3,687 / 7,081. Fark yuvarlamadan: blok sayısı 16 → 23 → 26 → 31, yani etkin *d* 1,44 / 1,63 / 1,94; kanal 8'in katına yuvarlanır. Yayımlanan B1–B3 (resmî sürüm ve torchvision aynı katsayıları kullanır) Denklem 3'ü birebir izlemez: B1 için *w* = 1,0, *d* = 1,1, *r* = 240. B2 aynı genişlik ve derinliği *ϕ* = 1 ile paylaşır (parametre ikisinde de 9 109 994).
- **5. bölüm:** CPU'da sıralama MAC'i kabaca izler: ResNet-50 75,4 ms, MobileNetV3-Large 23,5 ms, EfficientNet-B0 25,5 ms. MAC 19 ve 10,6 kat azdır; süre yalnız 3,2 ve 3,0 kat. GPU batch 1 fp32'de sıralama tersine döner: ResNet-50 4,35 ms, MobileNetV3-Large 4,46 ms, B0 6,63 ms. Batch 64, fp16, `channels_last` ile mobil ağlar yeniden öndedir: saniyede 3758, 9335 ve 7566 görüntü; kazanç yalnız 2,5 ve 2,0 kat. Senkronizasyonsuz ölçüm 5,32 ms, doğru ölçüm 40,74 ms: yedi kattan fazla yanılgı. CPU ölçümleri makinede başka işler çalışırken alındı (ResNet-50'de p90 247 ms); aynı kodun önceki bir çalıştırmasında CPU ortancaları yarı yarıya düşük çıktı (ResNet-50 37,4 ms), sıralama değişmedi. Gecikme sayıları bu makineye özgüdür; başka makinede farklı çıkar.
- **6. bölüm:** Derinlik 3×3, standart 3×3'ün 0,0078'i kadar MAC yapar ama 0,326'sı kadar süre alır. Ulaşılan hız: standart 30,0 TFLOP/s, 1×1 12,6 TFLOP/s, derinlik 0,72 TFLOP/s; yani 42 kat düşük. Derinlik ve 1×1 katmanı bellekten saniyede yaklaşık 320–390 GB taşır ve süreleri birbirine yakındır (0,322 ve 0,262 ms): ikisi de bellek sınırlıdır ve aynı miktarda veri okuyup yazar. Yoğunluk sütunu türetmeyle aynıdır: 286,4 ≈ *Ck*²/4 = 288; 32,0 = *C*/4; 2,2 ≈ *k*²/4 = 2,25 (küçük fark ağırlık teriminden). Not: bu sürümde `torch.backends.cudnn.allow_tf32` varsayılanı `True`'dur; fp32 evrişim TF32 matris birimlerini kullanabilir.
- **7. bölüm:** Erken aşamada Fused-MBConv 4,57 kat fazla MAC yaptığı hâlde 0,74 kat sürede biter: yoğun 3×3 31 TFLOP/s'e ulaşır, MBConv 5,1 TFLOP/s'te kalır. Geç aşamada 4,86 kat MAC farkı baskındır: Fused 1,28 kat yavaştır. Oranlar *C*(*k*² + 1)/(2*C* + *k*²) formülüyle aynıdır. Geç aşamada iş küçük olduğu için batch 32 ile yapılan ilk ölçüm gürültülüydü (iki çalıştırmada 1,52 ve 0,87 kat); batch 256 ve üç turun ortancası kararlı sonuç verdi (ayrı bir denemede fp32 ve fp16'da 1,28–1,6 kat). EfficientNetV2'nin Fused-MBConv'u yalnız erken aşamalarda kullanması bu ölçümle uyumludur.

![ReLU ile genişletilip geri izdüşürülen sarmal, m = 2, 3, 5, 15, 30](gorsel/k3-sek-04.png)

*Şekil 4. MobileNetV2 Şekil 1'in yeniden üretimi. Sarmal ℝ²'den rastgele *T* ile ℝᵐ'ye gömülür, ReLU uygulanır, *T*⁺ ile geri izdüşürülür. *m* = 2, 3: sarmalın parçaları tek doğruya ya da noktaya çöker; bilgi kaybolur. *m* = 15, 30: sarmal biçimini korur ama doğrusal olmayan biçimde bükülür. Panellerde hata sayısı yoktur: *T*⁺ ile geri izdüşüm bu bükülmeyi de hata sayar, bu yüzden çökme olmasa bile hata sıfır olmaz. Bilgi kaybının ölçüsü kodun 2. bölümündeki tablodur: çöken oran ve `B_T x = y_T` ile geri kurulan oran.*

![Üç modelin MAC sayısı ile CPU ve GPU gecikmeleri](gorsel/k3-sek-05.png)

*Şekil 5. Soldan sağa: MAC (milyar), CPU batch 1, GPU batch 1 fp32, GPU batch 64 fp16 süresi (ms). MAC sıralaması ile GPU batch 1 sıralaması terstir; batch 64'te mobil ağlar yeniden öne geçer. Sıralama donanıma ve kullanım biçimine bağlıdır.*

### Sık yapılan hatalar

**Hata 1: GPU süresini senkronizasyonsuz ölçmek.** Belirti: model şaşırtıcı derecede hızlı görünür; batch büyüdükçe süre değişmez. Neden: CUDA çağrıları eşzamansızdır; `model(x)` işi kuyruğa ekleyip hemen döner. Kodda ResNet-50, batch 64 için senkronizasyonsuz 5,32 ms, senkronizasyonla 40,74 ms. Düzeltme: saati durdurmadan önce `torch.cuda.synchronize()`; ya da `torch.cuda.Event(enable_timing=True)`.

**Hata 2: Isınmasız ve tek tekrarla ölçmek.** Belirti: ilk çağrı onlarca kat yavaş; iki çalıştırma arasında büyük fark. Neden: ilk çağrıda cuDNN algoritma seçer (`cudnn.benchmark`), bellek ayırıcı bellek alır, CPU önbellekleri dolar. Ayrıca makinedeki başka işler gürültü ekler (bu makinede CPU'da 90. yüzdelik ortancanın ResNet-50 için 3,3 katı). Düzeltme: ısınma turu, en az 50 tekrar, ortanca ve yüzdelik; aynı iş parçacığı sayısı ve aynı batch.

**Hata 3: MAC ile FLOP'u ve MAC ile gecikmeyi karıştırmak.** Belirti: iki makaleden alınan sayılar 2 kat farklı; "10 kat az FLOP" diye seçilen model cihazda daha yavaş. Neden: bazı makaleler (EfficientNet dahil) çarpma-toplamayı "FLOPS" diye yazar; bazı araçlar 2×MAC basar. Gecikme ise bellek trafiğine, katman sayısına ve donanıma bağlıdır. Düzeltme: hangi birimin kullanıldığını yaz; seçimden önce hedef cihazda gecikme ölç.

**Hata 4: İzdüşüm katmanına ReLU koymak.** Belirti: ters artık bloklu ağ beklenenden birkaç puan kötü. Neden: ince uzayda ReLU koordinatların çoğunu sıfırlar; *n* boyutlu girdide çökme olasılığı `2^(−m)Σ_(j<n)C(m, j)` dar uzayda yüksektir. Düzeltme: son 1×1'den sonra yalnız BatchNorm; aktivasyon yok (torchvision'da `Conv2dNormActivation(..., activation_layer=None)`).

**Hata 5: Önceden eğitilmiş ağırlığı yüklerken BN ε'unu gözden kaçırmak.** Belirti: kendi yazdığın blok, torchvision bloğuyla 10⁻³ düzeyinde farklı çıktı verir; derin ağda fark birikir. Neden: torchvision MobileNetV3'te `BatchNorm2d(eps=0.001)`, varsayılan 10⁻⁵. Düzeltme: *ε*'u ve `momentum`'u kaynak uygulamadan kopyala; karşılaştırmadan önce BN istatistiklerini rastgele yap (kodun 3. bölümü).

**Hata 6: Makale MAC formülünü adım 2 blokta kullanmak.** Belirti: elle hesaplanan MAC sayaçtan neredeyse iki kat büyük. Neden: *hwd*′*t*(*d*′ + *k*² + *d*′′) bütün katmanları *h*×*w*'de varsayar; adım 2'de derinlik ve izdüşüm *hw*/4 konumda çalışır. Düzeltme: *hwd*′*t* (*d*′ + (*k*² + *d*′′)/*s*²).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Ters artık blok: *h* = *w* = 28, *d*′ = *d*′′ = 40, *t* = 6, *k* = 3, *s* = 1. MAC kaçtır?

a) 11 289 600 (784·40·40·9, standart 3×3)

b) 7 526 400 (784·240·40, yalnız iki 1×1)

c) 16 746 240 (784·240·89)

d) 15 052 800 (derinlik terimi unutulmuş)

**Soru 2.** MobileNetV2'de son 1×1 izdüşüm katmanından sonra neden ReLU yoktur?

a) Hesap tasarrufu için; doğruluk etkilenmez

b) İnce uzayda ReLU koordinatların çoğunu sıfırlar ve noktalar çöker

c) Kısayolla toplanınca değerler negatif olamayacağı için

d) BatchNorm ReLU ile birlikte kullanılamadığı için

**Soru 3.** h-swish(−1) kaçtır?

a) −0,333

b) −0,269

c) 0

d) −0,375

**Soru 4.** *α* = 1,2, *β* = 1,1, *γ* = 1,15, *ϕ* = 2. Yuvarlama yokken FLOPS kaç katına çıkar?

a) 4 (tam `2^ϕ`)

b) 2,30 (*αβγ* karesi)

c) 1,92 (*ϕ* üssü unutulmuş)

d) 3,69 ((*αβ*²*γ*²)²)

**Soru 5.** Bu makinenin GPU'sunda batch 1'de MobileNetV3-Large, ResNet-50'den 19 kat az MAC yaptığı hâlde hızlı değildir. Ana neden nedir?

a) MobileNetV3'ün parametresi daha fazladır

b) FlopCounterMode derinlik evrişimini yanlış sayar

c) Süre aritmetikle değil; katman başına başlatma yükü ve bellek trafiğiyle sınırlıdır

d) h-swish GPU'da hesaplanamaz, CPU'ya düşer

### Kendin yap

1. **SE'yi taşı.** MobileNetV3 `features[5]` bloğunda (40 → 120 → 40) SE'yi izdüşümden sonraya, ince temsile taşı; iç boy yine kanalın 1/4'ü olsun. Parametre ve MAC farkını hesapla ve `TersArtik`'i değiştirerek doğrula. **Cevap:** Geniş temsilde: *C* = 120, iç boy 32: 2·120·32 + 32 + 120 = 7832 parametre, MAC 7680. İnce temsilde: *C* = 40, iç boy 10: 2·40·10 + 10 + 40 = 850 parametre, MAC 800. SE dokuz kat ucuzlar; ama kapı yalnız 40 kanalı seçebilir. MobileNetV3 §3 SE'yi "en büyük temsile dikkat uygulamak" için genişte tutar; MobileNetV3 §5.3'e göre bu sabit 1/4 oranı doğruluğu artırır ve ölçülebilir gecikme eklemez.
2. **Genişlik çarpanını tahmin et.** `torchvision.models.mobilenet_v2(width_mult=0.5)` için MAC ve parametre oranını önce *ω*² ile tahmin et, sonra ölç. Tahmin neden sapıyor? **Cevap:** Tahmin: 0,5² = 0,25. Ölçüm (bu makinede): MAC 300 774 272 → 97 131 840, oran 0,323; parametre 3 504 872 → 1 968 680, oran 0,562. MAC sapması: derinlik terimi *ω* ile ölçeklenir; kök ve 8'e yuvarlama da payı artırır. Parametre sapması daha büyük: son 1×1 katmanı (1280 kanal) *ω* < 1'de küçültülmez (MobileNetV2 §4), sınıflandırıcı 1280×1000 = 1,28 milyon parametre olarak sabit kalır.
3. **Fused-MBConv'un kırılma noktasını bul.** Kodun 7. bölümünü *C* ∈ {24, 48, 96, 160, 256} ve çözünürlüğü *C* ile ters orantılı (ör. *C*·boy ≈ 5400) seçerek çalıştır. Hangi kanalda Fused-MBConv yavaşlamaya başlıyor? MAC oranını formülle önceden yaz. **Cevap:** MAC oranı *C*(*k*² + 1)/(2*C* + *k*²): *C* = 24: 240/57 = 4,21; 48: 4,57; 96: 4,78; 160: 4,86; 256: 4,92. Oran neredeyse sabittir; değişen, MBConv'un bellek sınırlı derinlik katmanının toplam süredeki payıdır. Bu makinede 48 kanal/112×112'de (batch 32) Fused 0,74 kat süre aldı, 160 kanal/14×14'te (batch 256) 1,28 kat. Kırılma bu ikisinin arasındadır; tam yer GPU'ya, duyarlığa ve batch'e bağlıdır. EfficientNetV2-S'in Fused/MBConv sınırı da 64 → 128 kanal geçişindedir (torchvision ayarı).

**Medium yazısı fikri.** Başlık: "10 kat az FLOP, aynı gecikme: verimli CNN'lerin gizli maliyeti". Üç şekil: (1) Şekil 1 gibi klasik ve ters darboğaz karşılaştırması, (2) (1 + *m*)/2ᵐ eğrisi ve sarmal deneyi, (3) MAC ile CPU/GPU gecikmesinin yan yana çubukları.

## Konu 4: ConvNeXt: CNN'i yeniden tasarlamak

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 5.1, Konu 2).** *k*×*k* çekirdekli, *C* girdi ve *C* çıkış kanallı standart evrişimde kaç ağırlık var? Derinlik ayrık (depthwise) evrişimde kaç?

**Soru 2 (Ders 5.2, Konu 2).** ResNet-50'nin ilk aşamasındaki darboğaz bloğu (1×1, 256→64; 3×3, 64; 1×1, 64→256) sapmasız kaç ağırlık taşır?

**Soru 3 (Ders 5.2, Konu 3).** MobileNetV2'nin ters artık bloğunda genişleme oranı ne işe yarar? Son 1×1 katmandan sonra neden aktivasyon yoktur?

### Neden gerekli

2020'de Vision Transformer (ViT) ve 2021'de Swin Transformer görüntü sınıflandırmada CNN'leri geçti. Swin-T, ImageNet-1K'da %81,3 top-1 aldı. Benzer hesaptaki ResNet-50 %76,1'de kaldı. Yaygın yorum şuydu: fark öz-dikkatten (self-attention) gelir.

Liu ve arkadaşları (2022) bu yorumu sınadı. Bir ResNet-50'yi aldılar. Swin'in tasarım kararlarını tek tek ekleyip her adımda doğruluğu ölçtüler. Hiç dikkat katmanı eklemediler. Sonuç saf bir CNN oldu: ConvNeXt-T, %82,0 (Tablo 10) ile Swin-T'yi geçti.

- **Bilimsel ders:** iki modeli karşılaştırırken karıştırıcı değişkenleri (confounding variables) ayır. 76,1'den 82,0'ye çıkan 5,9 puanın 2,7 puanı (yaklaşık yarısı) yalnız eğitim reçetesinden geldi.
- **Mühendislik dersi:** ConvNeXt standart katmanlardan oluşur: evrişim, LayerNorm, GELU, doğrusal katman. Kaydırılmış pencere, göreli konum sapması gibi özel modüller yoktur. Her çözünürlükte çalışır.
- **Uygulama:** tespit ve bölütlemede dört ölçekli öznitelik haritası verir. Güvenlik kamerası gibi yüksek çözünürlüklü girdide maliyeti piksel sayısıyla doğrusal büyür.

Gösterim: bu derste *C* kanal sayısıdır (makaledeki gibi). *H*, *W* öznitelik haritasının boyu ve eni, *k* çekirdek boyu, *N* batch boyutu, *M* aşama başına blok sayısıdır. Sınıf sayısını simgeyle yazmıyoruz (ImageNet'te 1000).

### Sezgi

Ana fikir: bir transformer bloğu iki iş yapar. Dikkat katmanı *uzayda* (konumlar arasında) bilgi karıştırır. MLP *kanallarda* bilgi karıştırır. Derinlik ayrık evrişim de yalnız uzayda karıştırır; 1×1 evrişim yalnız kanallarda karıştırır. Öyleyse "derinlik ayrık evrişim + 1×1 MLP" bir transformer bloğunun evrişimli karşılığıdır. Makale bunu §2.3'te söyler: derinlik ayrık evrişim, dikkatteki kanal başına ağırlıklı toplama benzer. Fark: dikkat ağırlıkları veriye bağlıdır, evrişim ağırlıkları sabittir.

![ResNet, ConvNeXt ve Swin blokları](gorsel/k4-sek-01.png)

*Şekil 1. ResNet darboğaz bloğu, ConvNeXt bloğu ve Swin bloğu (makale Şekil 4'ten yeniden çizildi). ConvNeXt bloğu Swin'in MLP yarısına benzer; dikkat yerine 7×7 derinlik ayrık evrişim vardır. Normalizasyon ve aktivasyon sayısı birdir.*

Yol haritası beş gruptan oluşur. Her adım bir öncekinin üstüne eklenir. Hesap (FLOP) yaklaşık 4,5 G civarında tutulur.

1. **Eğitim reçetesi:** 90 epoch SGD yerine 300 epoch AdamW, güçlü veri artırma ve düzenlileştirme. 76,1 → 78,8.
2. **Makro tasarım:** aşama oranı 3:3:9:3 (78,8 → 79,4) ve "patchify" kök (→ 79,5).
3. **ResNeXt-leştirme:** derinlik ayrık evrişim (→ 78,3) ve genişlik 64 → 96 (→ 80,5).
4. **Ters darboğaz ve büyük çekirdek:** ince-geniş-ince blok (→ 80,6), derinlik ayrık katmanı başa taşıma (→ 79,9), 7×7 çekirdek (→ 80,6).
5. **Mikro tasarım:** GELU (80,6), tek aktivasyon (81,3), tek normalizasyon (81,4), BN → LN (81,5), ayrı seyreltme katmanı (82,0).

![ResNet-50'den ConvNeXt-T'ye adım adım doğruluk ve hesap](gorsel/k4-sek-02.png)

*Şekil 2. Çubuklar: makalenin Tablo 10'daki ImageNet-1K doğrulukları (üç tohum ortalaması). Kırmızı çizgi: bu dersin kodunun her ara mimari için ölçtüğü GMAC. Siyah çarpı: makalenin GFLOPs değeri. On bir adımda ölçüm ile makale 0,01 G içinde aynıdır. Mikro tasarım adımları (GELU, norm) hesabı değiştirmediği için grafikte ayrı gösterilmedi.*

Grafikteki iki iniş öğreticidir. Derinlik ayrık evrişim hesabı yarıya indirir ve doğruluğu düşürür; genişlik artışı bunu geri alır. Derinlik ayrık katmanı başa taşımak doğruluğu düşürür; bu bir hazırlık adımıdır, çünkü büyük çekirdek artık az kanalda ucuza çalışır.

### Matematik: adım adım

Bu bölümde her adımın ne değiştirdiğini ve hesabı nasıl etkilediğini türetiyoruz. Hesap birimi çarpma-toplamadır (MAC, multiply-accumulate). Makale "FLOPs" diye MAC sayısını verir (D2L §7.7 bunu açıkça söyler). Bir evrişimin MAC sayısı: `H_(çıkış)W_(çıkış)·k^2·C_(girdi)/g·C_(çıkış)`; burada *g* grup sayısıdır (Ders 5.1, Konu 2). Normalizasyon, aktivasyon, toplama ve sapma MAC'e katılmaz; bunlar toplamın %1'inden azdır.

#### 1. Eğitim reçetesinin modernleştirilmesi

İlk adım mimariye dokunmaz. ResNet-50, DeiT ve Swin'in reçetesine yakın bir reçeteyle yeniden eğitilir (§2.1, Tablo 5). Doğruluk %76,1'den %78,8'e çıkar (+2,7). Yol haritasındaki bütün ara modeller bu sabit reçeteyle eğitilir. Her doğruluk üç tohumun ortalamasıdır.

![Tablo](gorsel/k4-tab-01.png)

Stokastik derinliği hatırla. *l*. bloğun artık dalı eğitimde 1 − *q*ₗ olasılıkla tamamen kapanır; *q*ₗ tutma olasılığıdır. Kapanmadığında dal 1/*q*ₗ ile ölçeklenir:

![Formül: x_{l+1} = x_l + \frac{b_l}{q_l}\,F_l(x_l), \qquad b_l \sim \mathrm{Bernoulli}(q_l).](gorsel/k4-form-01.png)

Beklenen değer: 𝔼[*b*ₗ/*q*ₗ] = *q*ₗ/*q*ₗ = 1. Yani eğitimdeki ortalama çıktı, çıkarımdaki (dal hep açık) çıktıya eşittir. Ders 0018'de tutma olasılığı *p*ₗ ile yazıldı; burada NOTES kuralına göre *q*ₗ kullanıyoruz. `timm`'in `drop_path_rate` değeri 1 − *q*ₗ'nin en büyüğüdür. ConvNeXt-T'de 18 blok vardır; düşürme oranı ilk blokta 0, son blokta 0,1'dir ve doğrusal artar: 1 − *q*ₗ = 0,1·*l*/17, *l* = 0, …, 17. Kodun 6. bölümü bu oranları `timm` ile karşılaştırır.

> **Sonuç: reçete.** Aynı mimari, modern reçeteyle +2,7 puan kazanır. CNN ile transformer karşılaştırmalarında farkın önemli bir kısmı eğitim tekniğidir. Mimari karşılaştırma ancak aynı reçeteyle anlamlıdır.

#### 2. Aşama oranı 3:3:9:3

ResNet-50'nin aşama blok sayıları (3, 4, 6, 3)'tür. Swin-T'nin oranı 1:1:3:1'dir. Makale blok sayılarını (3, 3, 9, 3) yapar (§2.2). Hesap neden 4,09'dan 4,53'e çıkar? Bir darboğaz bloğunun maliyetini türetelim.

![Türetme kartı: 2. Aşama oranı 3:3:9:3](gorsel/k4-tur-01.png)

*Türetme kartı: Aşama oranı 3:3:9:3 (adımlar numaralı).*

Hesap her aşamada blok başına eşit dağıldığı için "aşama hesap oranı" blok sayısı oranına eşittir. ResNet'in ağır 3. aşaması (res4) tespit başlığının 14×14 haritada çalışması için seçilmişti. Doğruluk 78,8'den 79,4'e çıkar.

#### 3. "Patchify" kök: 4×4, adım 4 evrişim

ResNet kökü 7×7 adım 2 evrişim ve 3×3 adım 2 maksimum havuzlamadır; toplam 4 kat seyreltir. ViT kökü görüntüyü örtüşmeyen yamalara böler: çekirdek boyu adıma eşittir (Ders 0008'de 16×16 adım 16). Swin aynı fikri 4×4 yamayla kullanır. ConvNeXt kökü: 4×4, adım 4 evrişim, 3 → 96 kanal (§2.2).

![Türetme kartı: 3. "Patchify" kök: 4×4, adım 4 evrişim](gorsel/k4-tur-02.png)

*Türetme kartı: "Patchify" kök: 4×4, adım 4 evrişim (adımlar numaralı).*

**Örtüşmeme ne demek?** Çekirdek *k* = 4, adım *s* = 4 ise ardışık iki çıkış biriminin alıcı alanları *k* − *s* = 0 piksel paylaşır. Her 4×4×3 yama, 48 boyutlu bir vektöre açılır ve aynı 48×96 matrisle çarpılır. Yani patchify kök "yamaya böl + doğrusal katman" ile aynı işlemdir. Doğruluk 79,4'ten 79,5'e çıkar: daha basit kök aynı başarımı verir. Makale kökten sonra bir LayerNorm da ekler (adım 9).

> **Sonuç: makro tasarım.** Darboğaz bloğu 17*w*²*HW* MAC tutar ve bu değer aşamadan bağımsızdır. Aşama oranı 3:3:9:3 hesabı +0,437 G artırır. Patchify kök hesabı −0,108 G azaltır. Ölçüm (kod 4. bölüm): 4,526 ve 4,418 G.

#### 4. ResNeXt-leştirme: derinlik ayrık evrişim ve genişlik

ResNeXt'in ilkesi "daha çok grup, daha geniş ağ"dır (Ders 5.2, Konu 2). Gruplu evrişimde *g* grup varsa MAC *g* kat azalır. ConvNeXt en uç durumu seçer: grup sayısı = kanal sayısı, yani derinlik ayrık evrişim (§2.3). 3×3 katmanın maliyeti 9*w*²*HW*'den 9*wHW*'ye iner.

![Türetme kartı: 4. ResNeXt-leştirme: derinlik ayrık evrişim ve genişlik](gorsel/k4-tur-03.png)

*Türetme kartı: ResNeXt-leştirme: derinlik ayrık evrişim ve genişlik (adımlar numaralı).*

Hesap yarıya iner, doğruluk 79,5'ten 78,3'e düşer. Telafi için genişlik Swin-T'ninkine çıkarılır: *w* = 64 → 96. *w*² terimleri (96/64)² = 2,25 kat büyür; hesap 5,27 G olur. Doğruluk %80,5'e çıkar. Bu noktadan sonra uzaysal karıştırma (derinlik ayrık) ve kanal karıştırma (1×1) ayrıdır; transformer'daki dikkat/MLP ayrımı gibi.

#### 5. Ters darboğaz

Transformer MLP'sinin gizli boyutu girdi boyutunun 4 katıdır. Bu, MobileNetV2'nin yaydığı ters darboğaz fikridir (Ders 5.2, Konu 3); ConvNeXt genişleme oranını transformer gibi 4 seçer (MobileNetV2'de 6). Makale bloğu Şekil 3(a)'dan 3(b)'ye çevirir (§2.4).

![ResNeXt bloğu, ters darboğaz ve derinlik ayrık katmanın yukarı taşınması](gorsel/k4-sek-03.png)

*Şekil 3. Makale Şekil 3'ün yeniden çizimi, *C* = 96 için. (a) ResNeXt bloğu (genişlik 96'ya çıkarılmış), (b) ters darboğaz, (c) derinlik ayrık katman başa taşınmış. Alt satır: piksel başına MAC (1×1'ler ve derinlik ayrık katman).*

**Piksel başına blok maliyeti.** *C* = 96 için:

- (a): 384·96 + 9·96 + 96·384 = 36 864 + 864 + 36 864 = 74 592.
- (b): 96·384 + 9·384 + 384·96 = 36 864 + 3 456 + 36 864 = 77 184.

Blok tek başına *pahalılaşır* (+27*C* MAC/piksel). Ama ağın toplamı 5,27'den 4,64 G'ye *iner*. Neden? Makalenin cevabı: seyreltme bloklarının kısayol 1×1 evrişimi ucuzlar. Türetelim. (a)'da artık akış 4*C* kanallıdır; (b)'de *C* kanallıdır.

![Türetme kartı: 5. Ters darboğaz](gorsel/k4-tur-04.png)

*Türetme kartı: Ters darboğaz (adımlar numaralı).*

Diğer katmanlar değişmez: (a)'nın 1×1'leri (4*C* → *C*, *C* → 4*C*) ile (b)'ninkiler (*C* → 4*C*, 4*C* → *C*) aynı MAC'i tutar. Aşama başındaki bloklarda giriş 1×1'i iki tasarımda da 8*C*²*HW*'dir. Doğruluk 80,5'ten 80,6'ya çıkar; ResNet-200 düzeyinde kazanç daha büyüktür (81,9 → 82,6).

#### 6. Derinlik ayrık katmanı başa taşıma ve büyük çekirdek

Transformer'da dikkat katmanı MLP'den önce gelir. ConvNeXt de derinlik ayrık katmanı bloğun başına taşır: Şekil 3(b) → 3(c) (§2.5). Gerekçe: pahalı ve verimsiz katman (dikkat ya da büyük çekirdek) az kanalda çalışsın; yoğun 1×1'ler asıl işi yapsın.

![Türetme kartı: 6. Derinlik ayrık katmanı başa taşıma ve büyük çekirdek](gorsel/k4-tur-05.png)

*Türetme kartı: Derinlik ayrık katmanı başa taşıma ve büyük çekirdek (adımlar numaralı).*

**Dikkat: makalede yazmayan ayrıntı.** Makale ara modellerde seyreltmenin nasıl yapıldığını yazmaz. Bu ders adım 2'yi bloğun uzaysal katmanına ve 1×1 adımlı kısayola koyar (torchvision ResNet-50 gibi). Bu yorumla kod Tablo 10'un on bir GFLOP değerini 0,01 G içinde tutturdu (kod 4. bölüm). Bu, yorumun makaleninkine yakın olduğunu gösterir; kanıtlamaz. Başa taşımanın hesap kazancının çoğu (0,52 / 0,58 G) adım 2'nin yerinden gelir.

Doğruluk geçici olarak 79,9'a düşer. Şimdi çekirdek büyütülür. Derinlik ayrık katmanın maliyeti *k*² *C* *HW*'dir; *k* 3'ten 7'ye çıkınca blok başına 40 *C* *HW* eklenir:

![Formül: \Delta = 40\Big(\sum_{\text{bloklar}} C_iH_iW_i - \tfrac12\,(150\,528 + 75\,264 + 37\,632)\Big) = 40\,(2\,145\,024 - 131\,712) = 80\,532\,480.](gorsel/k4-form-02.png)

4,065 + 0,081 = 4,146 G. Tablo 10: 4,15. Hesap neredeyse değişmez, çünkü *k*²*C* terimi 8*C*² teriminin yanında küçüktür (*C* = 96'da 49·96 = 4 704, 8·96² = 73 728). Doğruluk: 3 → 79,9; 5 → 80,4; 7 → 80,6; 9 → 80,6; 11 → 80,5. Kazanç 7×7'de doyar. Swin'in pencere boyu da 7×7'dir.

> **Sonuç: blok düzeni.** Ters darboğaz kısayolları ucuzlatır (−0,77 G). Derinlik ayrık katmanı başa taşımak, aşama başında genişletmeyi düşük çözünürlüğe taşır (−0,52 G). 7×7 çekirdek yalnız +0,08 G ekler ve alıcı alanı büyütür.

#### 7. Mikro tasarım: GELU, daha az aktivasyon, daha az normalizasyon

**GELU.** GELU(*x*) = *x* Φ(*x*); Φ standart normal dağılımın birikimli dağılım fonksiyonudur (Aşama 3, Ders 0002). ReLU'nun pürüzsüz bir biçimidir. ReLU yerine GELU doğruluğu değiştirmez (80,6) ama transformer'larla aynı seçimi yapar (§2.6).

**Tek aktivasyon.** Bir transformer bloğunda yalnız MLP'nin içinde bir aktivasyon vardır. ResNet her evrişimden sonra aktivasyon koyar. ConvNeXt bloktaki bütün GELU'ları kaldırır; yalnız iki 1×1 katmanın arasındakini bırakır. Doğruluk 80,6 → 81,3 (+0,7). Bu, yol haritasındaki en büyük mikro kazançtır.

**Tek normalizasyon.** İki BN kaldırılır; derinlik ayrık katmandan sonra tek BN kalır. 81,3 → 81,4. Makaleye göre bloğun başına bir BN daha eklemek kazandırmaz. Bu, transformer'dan bile az normalizasyondur (Swin'in her bloğunda iki LN vardır: dikkatten ve MLP'den önce).

Bu üç adım MAC'i değiştirmez: aktivasyon ve normalizasyon çarpma-toplama sayılmaz. Tablo 10'da üçü de 4,15 G'dir.

#### 8. BatchNorm yerine LayerNorm (kanal ekseninde)

BN kanal başına istatistiği batch ve uzay üzerinden toplar (Aşama 3, Ders 0016). Eğitimde ve çıkarımda farklı davranır; küçük batch'te kötüleşir. ResNet'te BN'i doğrudan LN ile değiştirmek başarımı düşürür. Ama bu modern ağda ve modern reçeteyle LN sorunsuz eğitilir ve biraz daha iyidir: 81,5 (§2.6).

![BatchNorm, ConvNeXt LayerNorm ve GroupNorm(1) istatistik kümeleri](gorsel/k4-sek-04.png)

*Şekil 4. Üç normalizasyonun tek bir ortalama/varyans için kullandığı sayılar (mavi). ConvNeXt LN her (*n*, *h*, *w*) konumunu yalnız kanallar üzerinden normalleştirir. UDL Şekil 11.14c'deki LayerNorm ise kanal ve uzay üzerinden normalleştirir; o, GroupNorm(1, C) ile aynıdır ve ConvNeXt'inki değildir.*

**Tanım.** `x ∈ ℝ^(N×C×H×W)` olsun. Her (*n*, *h*, *w*) konumu için:

![Formül: \mu_{nhw} = \frac1C\sum_{c=1}^{C} x_{nchw}, \qquad \sigma^2_{nhw} = \frac1C\sum_{c=1}^{C}\big(x_{nchw}-\mu_{nhw}\big)^2,](gorsel/k4-form-03.png)

![Formül: y_{nchw} = \gamma_c\,\frac{x_{nchw}-\mu_{nhw}}{\sqrt{\sigma^2_{nhw}+\epsilon}} + \beta_c .](gorsel/k4-form-04.png)

Varyans yanlıdır (1/*C*), BN ve LN'de olduğu gibi (Aşama 3, Ders 0017). ConvNeXt *ε* = 10⁻⁶ kullanır (PyTorch varsayılanı 10⁻⁵). `γ, β ∈ ℝ^C`: kanal başına ölçek ve kaydırma.

**İki yazım aynı işlemdir (ispat).** `nn.LayerNorm(C)` yalnız *son* eksende normalleştirir. Tensör (N, C, H, W) ise son eksen *W*'dir; yanlış eksendir. İki doğru yol vardır: (i) kanal eksenini elle normalleştir (`channels_first`); (ii) tensörü (N, H, W, C) düzenine çevir, `nn.LayerNorm(C)` uygula, geri çevir (`channels_last`).

![Türetme kartı: 8. BatchNorm yerine LayerNorm (kanal ekseninde)](gorsel/k4-tur-06.png)

*Türetme kartı: BatchNorm yerine LayerNorm (kanal ekseninde) (adımlar numaralı).*

İki yazım matematikte aynıdır; kayan nokta toplama sırası farklı olabilir. Fark yuvarlama düzeyinde kalır (float32'de ∼ 10⁻⁶). Kodun 1. bölümü bunu (8, 96, 56, 56) tensörde ölçer. ConvNeXt bloğunun içinde tensör zaten (N, H, W, C) düzenindedir, çünkü ardından gelen 1×1 evrişimler `nn.Linear` olarak son eksende çalışır. Kök sonrası, seyreltme öncesi ve baştaki LN'ler ise (N, C, H, W) tensöre uygulanır; `timm` bunun için `LayerNorm2d` (permute + LN + permute) kullanır.

> **Sonuç: kanal LayerNorm.** ConvNeXt LN her konumu *C* kanal üzerinden normalleştirir. `channels_first` elle yazım ile `channels_last` + `nn.LayerNorm(C)` aynı işlemdir: *P*⁻¹∘LN∘*P*. `GroupNorm(1, C)` ve `F.layer_norm(x, (C,H,W))` farklı işlemdir.

#### 9. Ayrı seyreltme katmanı ve layer scale

ResNet'te çözünürlük, aşamanın ilk bloğundaki adım 2 ile düşer. Swin'de aşamalar arasında ayrı bir yama birleştirme katmanı vardır. ConvNeXt aşamalar arasına 2×2, adım 2 evrişim koyar (§2.6). Bu tek başına eğitimi ıraksatır. Çözünürlüğün değiştiği yerlere LN eklemek eğitimi kararlı yapar: her seyreltmeden önce bir LN, kökten sonra bir LN, küresel ortalama havuzlamadan sonra bir LN. Doğruluk 81,5'ten 82,0'a çıkar.

Seyreltme katmanının parametresi: LN 2*C*ᵢ₋₁ ve evrişim 4*C*ᵢ₋₁*C*ᵢ + *C*ᵢ. Hesabı: *H*ᵢ*W*ᵢ·4·*C*ᵢ₋₁·*C*ᵢ. 2. aşama için 784·4·96·192 = 57 802 752; 3. ve 4. aşama aynı.

**Layer scale.** Ana metin §3.1 ve Tablo 5'e göre her bloğun dalı kanal başına öğrenilen bir `γ ∈ ℝ^C` ile çarpılır (Touvron ve ark., CaiT [74]); başlangıç değeri 10⁻⁶'dır:

![Formül: x_{l+1} = x_l + \gamma_l\odot F_l(x_l), \qquad \gamma_l = 10^{-6}\cdot\mathbf 1 \ \text{(başlangıç)}.](gorsel/k4-form-05.png)

Jacobian: ∂*x*ₗ₊₁/∂*x*ₗ = *I* + diag(*γ*ₗ)∂*F*ₗ/∂*x*ₗ. Başlangıçta ikinci terim 10⁻⁶ ölçeğindedir; her blok neredeyse özdeşlik dönüşümüdür. Gradyan artık yoldan bozulmadan akar (Aşama 3, Ders 0018). Derin ağ sığ bir ağ gibi başlar; *γ* eğitimde büyür. Kodun 2. bölümü ‖blok(*x*) − *x*‖/‖*x*‖ oranını ölçer: *γ* = 10⁻⁶ ile 2×10⁻⁷, *γ* = 1 ile 0,2.

> **Sonuç: ConvNeXt bloğu.** `x ↦ x + γ⊙Lin_(4C→C) (GELU(Lin_(C→4C) (LN(dw_(7×7) (x)))))`, eğitimde stokastik derinlikle. Aşamalar arasında LN + 2×2 adım 2 evrişim.

#### 10. ConvNeXt-T: parametre sayısının tam türetmesi

![ConvNeXt-T makro yapısı](gorsel/k4-sek-05.png)

*Şekil 5. ConvNeXt-T: *C* = (96, 192, 384, 768), *M* = (3, 3, 9, 3) (§3). Seyreltme katmanları (DS) aşama 2, 3 ve 4'ün başındadır. Diğer boylar (S/B/L/XL) yalnız *C* ve *M* ile ayrılır.*

**Blok başına parametre.** Sapmalar dahil:

![Türetme kartı: 10. ConvNeXt-T: parametre sayısının tam türetmesi](gorsel/k4-tur-07.png)

*Türetme kartı: ConvNeXt-T: parametre sayısının tam türetmesi (adımlar numaralı).*

![Tablo](gorsel/k4-tab-02.png)

Makale Tablo 9: 28,6 M. Ölçüm (kod 3. bölüm): benim modelim, `timm` ve `torchvision` üçü de 28 589 128. Parametrelerin %88'i son iki aşamadadır; 4. aşamanın üç bloğu tek başına %50'dir. Hesap ise aşamalara eşit yayılır (aşağıdaki elle örnek).

#### 11. ConvNeXt V2: FCMAE ve GRN

ConvNeXt V2 (Woo ve ark., 2023, "ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders") iki şey ekler. Bu makale kaynak notunda yok; aşağıdaki GRN formülü `timm` 1.0.31'in `timm/layers/grn.py` uygulamasından alındı ve kodla doğrulandı.

**FCMAE: tam evrişimli maskeli otokodlayıcı (fully convolutional masked autoencoder).** MAE fikri (Ders 0012) şudur: görüntünün büyük kısmını maskele, kalanından maskeli pikselleri yeniden kur. ViT'de bu kolaydır: maskeli belirteçler kodlayıcıya hiç girmez. CNN'de sorun vardır: evrişim penceresi kayar ve maskeli bölgeleri de görür. Maskeli alanı sıfırla doldurmak iki zarar verir: model maske kenarlarını öğrenir ve ön eğitim ile ince ayar dağılımı farklılaşır. FCMAE çözümü: kodlayıcıyı *seyrek evrişim* (sparse convolution) gibi çalıştır; yalnız görünür konumlarda hesap yap. Yoğun uygulamada bu, her katmandan sonra ikili maskeyi yeniden uygulamakla taklit edilir. Kod çözücü hafiftir (tek bir ConvNeXt bloğu). Kayıp, yalnız maskeli yamalarda yeniden kurma hatasıdır (MSE). Ön eğitimden sonra seyrek katmanlar sıradan evrişime döner; ince ayar ek işlem istemez.

**Neden GRN?** FCMAE ile ön eğitilen ConvNeXt'in MLP katmanında öznitelik çöküşü (feature collapse) görülür: kanalların çoğu ölü ya da birbirinin kopyası olur. GRN kanallar arasında rekabet kurar ve çeşitliliği artırır. Üç adımdır. `X ∈ ℝ^(H×W×C)` tek bir örneğin öznitelik haritası, *X*ᵢ ∈ ℝᴴˣᵂ *i*. kanal olsun.

![Türetme kartı: 11. ConvNeXt V2: FCMAE ve GRN](gorsel/k4-tur-08.png)

*Türetme kartı: ConvNeXt V2: FCMAE ve GRN (adımlar numaralı).*

Konum: GRN, blok içinde GELU'dan sonra, ikinci 1×1'den önce gelir (4*C* kanal). V2 bloğu layer scale'i kaldırır. Blok başına parametre değişimi: +2·4*C* − *C* = +7*C*. ConvNeXt-T için Σ *C* (blok başına) = 3·96 + 3·192 + 9·384 + 3·768 = 6 624; fark 7·6 624 = 46 368. V2-T: 28 589 128 + 46 368 = 28 635 496 (kod 5. bölüm, `timm` ile aynı).

> **Sonuç: GRN.** *G*ᵢ = ‖*X*ᵢ‖₂, *N*ᵢ = *G*ᵢ/(ortⱼ*G*ⱼ + *ε*), *X*ᵢ′ = *γ*ᵢ*X*ᵢ*N*ᵢ + *β*ᵢ + *X*ᵢ. Ortalamadan güçlü kanal büyütülür, zayıf kanal görece bastırılır. Ek parametre 2·4*C* (blok başına), ek hesap ihmal edilebilir.

#### 12. Tespit ve bölütleme omurgası olarak ConvNeXt

Düz ViT tek ölçeklidir: bütün katmanlar 16 adımlı tek bir haritada çalışır ve küresel dikkatin maliyeti belirteç sayısının karesiyle büyür (§1; Ders 0008). Tespit ve bölütleme ise yüksek çözünürlük ve çok ölçek ister. Swin bunu pencereli dikkat ve hiyerarşiyle çözer (Ders 0009). ConvNeXt aynı hiyerarşiyi doğal olarak verir: adım 4, 8, 16, 32 haritaları (Şekil 5). Maliyet piksel sayısıyla doğrusaldır. Çözünürlük değişince konum gömmesi ara değerlemesi gerekmez (§3.1).

![Tablo](gorsel/k4-tab-03.png)

Küçük modelde ConvNeXt Swin'e eşit ya da biraz iyidir. ImageNet-22K ön eğitimli büyük modellerde fark çoğu zaman yaklaşık +1 AP'dir (§4). Eğitim belleği de düşüktür: Cascade Mask R-CNN'de ConvNeXt-B 17,4 GB, Swin-B 18,5 GB (GPU başına batch 2). Makale §4, derinlik ayrık ağların aynı FLOP'ta yavaş olabildiğini ve daha çok bellek isteyebildiğini bilinen bir sorun olarak anar; ConvNeXt'in Swin'den hızlı olduğunu gösterir, ResNet ile karşılaştırmaz. FLOP gecikme değildir. Sınırlar (Ek F): çok kipli (multimodal) öğrenmede çapraz dikkat daha esnek olabilir.

İzotropik (tek ölçekli) ConvNeXt de ViT ile yarışır (§3.3, Tablo 2). Yani hiyerarşi tek açıklama değildir; ama tespit omurgası için hiyerarşi pratik bir avantajdır.

### Elle örnek

#### A. Kanal LayerNorm: iki piksel, üç kanal

Tensör (N, C, H, W) = (1, 3, 1, 2). A pikselinin kanalları (1, 2, 3), B pikselinin kanalları (2, 4, 9). *γ* = 1, *β* = 0, *ε* = 10⁻⁶ (ihmal edilebilir).

![Tablo](gorsel/k4-tab-04.png)

Ara adım (B): −3/2,9439 = −1,0190; −1/2,9439 = −0,3397; 4/2,9439 = 1,3587. Her pikselin çıktısının ortalaması 0, yanlı varyansı 1'dir.

**GroupNorm(1, C) ile karşılaştır.** Altı sayı birlikte normalleştirilir: *μ* = 21/6 = 3,5. Sapma kareleri toplamı 6,25 + 2,25 + 0,25 + 2,25 + 0,25 + 30,25 = 41,5; *σ*² = 41,5/6 = 6,9167, *σ* = 2,6300. A'nın ilk kanalı: (1 − 3,5)/2,63 = −0,9506. Kanal LN'de aynı sayı −1,2247 idi. İki işlem farklıdır. Kodun 1. bölümü bu altı sayıyı yazdırır.

#### B. ConvNeXt-T'nin hesabı (MAC), aşama aşama

Blok başına MAC: derinlik ayrık 49 *C* *HW* + iki 1×1 8*C*²*HW* = *HW* (49*C* + 8*C*²).

![Tablo](gorsel/k4-tab-05.png)

Toplam 4,456 G. Kodun 4. bölümü kendi modelimde ve `timm`'de 4,456 ölçer. Makale Tablo 1 ve 9: 4,5 G; Tablo 10: 4,49. Blok başına hesap her aşamada 0,23–0,25 G'dir: 8*C*²*HW* terimi aşamadan bağımsızdır (adım 2'deki gibi). Parametrenin tersine hesap aşamalara blok sayısıyla orantılı yayılır.

#### C. GRN: dört konum, iki kanal

*H* = *W* = 2, *C* = 2. Kanal 0'ın dört değeri (3, 4, 0, 0); kanal 1'in dört değeri (0, 1, 1, 1). *γ* = 1, *β* = 0.

![Türetme kartı: C. GRN: dört konum, iki kanal](gorsel/k4-tur-09.png)

*Türetme kartı: C. GRN: dört konum, iki kanal (adımlar numaralı).*

Kodun 5. bölümü aynı sayıları verir: 7,4563; 9,9417 ve 1,5146.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0007_convnext_sifirdan.py`. Yedi bölüm:

1. Kanal LayerNorm: elle örnek; `channels_first` elle yazım, `channels_last` + `nn.LayerNorm` ve `timm` `LayerNorm2d` eşitliği (eşik 10⁻⁵).
2. ConvNeXt bloğu: 8*C*² + 58*C* formülü dört genişlikte; layer scale'in başlangıç etkisi.
3. ConvNeXt-T sıfırdan: parametre dökümü; `timm` ve `torchvision` ile sayı karşılaştırması; `timm` ağırlıkları `strict=True` ile yüklenir ve çıktı karşılaştırılır (eşik 10⁻⁴).
4. Yol haritası: her ara mimari kurulur, `FlopCounterMode` ile MAC ölçülür, Tablo 10 ile yan yana yazılır. `FlopCounterMode` FLOP'u 2×MAC sayar; kod 2'ye böler.
5. GRN: elle örnek; `timm` `GlobalResponseNorm` ile karşılaştırma; V2-T parametre sayısı ve çıktı karşılaştırması.
6. Stokastik derinlik: düşürme oranı ve beklenen değer; blok oranlarının `timm` ile karşılaştırması.
7. GPU: batch 1, 224×224 gecikme (20 ısınma, 100 tekrar, `torch.cuda.synchronize()`, medyan); batch 64 verim; eğitim adımı tepe belleği. `gpu_calistir.py` ile çalıştırıldı.

Ortam: Python 3.12, PyTorch 2.15.0 (cu132), torchvision 0.29.2, timm 1.0.31; GPU RTX 5070 Ti. Ek paket kurulmadı. Ağırlık indirilmedi: bütün modeller rastgele ilklendirilir (parametre sayısı ve eşdeğerlik için ön eğitimli ağırlık gerekmez).

```
"""Ders 0007 — ConvNeXt: CNN'i yeniden tasarlamak.

Bölümler:
  1. Kanal ekseninde LayerNorm: elle örnek; channels_first, channels_last ve timm karşılaştırması
  2. ConvNeXt bloğu sıfırdan: parametre formülü 8C^2 + 58C ve layer scale etkisi
  3. ConvNeXt-T sıfırdan: parametre dökümü, timm/torchvision ile sayı ve çıktı karşılaştırması
  4. Yol haritası: ResNet-50'den ConvNeXt-T'ye her adımın GFLOP değeri (makale Tablo 10 ile)
  5. ConvNeXt V2 GRN: elle örnek, timm GlobalResponseNorm ile karşılaştırma, V2 parametre farkı
  6. Stokastik derinlik (drop path): beklenen değer ve timm oranları
  7. GPU: gecikme (batch 1, 224x224, medyan) ve tepe bellek; channels_last etkisi
GPU bölümü gpu_calistir.py ile çalışır. Tohum sabit. Toplam süre birkaç dakika.
"""
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                         # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from timm.layers.grn import GlobalResponseNorm
from torch.utils.flop_counter import FlopCounterMode

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False)


def say(model):
    """Modeldeki öğrenilen parametre sayısı."""
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# 1. Kanal ekseninde LayerNorm
# ---------------------------------------------------------------------------
class LayerNormKanalOnce(nn.Module):
    """channels_first (N, C, H, W) tensörde her (n, h, w) konumunu C kanal üzerinden normalleştirir."""
    def __init__(self, C, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(C))     # gamma
        self.bias = nn.Parameter(torch.zeros(C))      # beta
        self.eps = eps

    def forward(self, x):
        mu = x.mean(dim=1, keepdim=True)                        # (N,1,H,W): kanal ortalaması
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)         # yanlı varyans (1/C), LayerNorm gibi
        x = (x - mu) / torch.sqrt(var + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


def ln_channels_last(x, ln):
    """(N,C,H,W) -> (N,H,W,C), son eksende nn.LayerNorm(C), geri (N,C,H,W)."""
    return ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


print("=== 1. Kanal ekseninde LayerNorm ===")
x = torch.tensor([[1., 2.], [2., 4.], [3., 9.]]).reshape(1, 3, 1, 2)   # C=3, H=1, W=2
lnf = LayerNormKanalOnce(3)
lnl = nn.LayerNorm(3, eps=1e-6)
ln_timm = timm.layers.LayerNorm2d(3, eps=1e-6)
print("A pikseli (1,2,3) ve B pikseli (2,4,9)")
print("channels_first :", lnf(x)[0, :, 0, :].T.detach())
print("channels_last  :", ln_channels_last(x, lnl)[0, :, 0, :].T.detach())
print("timm LayerNorm2d:", ln_timm(x)[0, :, 0, :].T.detach())
gn = nn.GroupNorm(1, 3, eps=1e-6)                                       # C, H, W birlikte
print("GroupNorm(1, C) :", gn(x)[0, :, 0, :].T.detach(), "<- farklı: 6 sayının ortak ortalaması")

x = torch.randn(8, 96, 56, 56) * 3 + 1
lnf, lnl, ln_timm = LayerNormKanalOnce(96), nn.LayerNorm(96, eps=1e-6), timm.layers.LayerNorm2d(96)
with torch.no_grad():                                                   # aynı gamma ve beta
    g, b = torch.randn(96), torch.randn(96)
    for m in (lnf, lnl, ln_timm):
        m.weight.copy_(g)
        m.bias.copy_(b)
    y1, y2, y3 = lnf(x), ln_channels_last(x, lnl), ln_timm(x)
fark12 = (y1 - y2).abs().max().item()
fark13 = (y1 - y3).abs().max().item()
print(f"rastgele (8,96,56,56): max|first - last| = {fark12:.2e}, max|first - timm| = {fark13:.2e}"
      f"  eşik 1e-5 -> {'GEÇTİ' if max(fark12, fark13) < 1e-5 else 'KALDI'}")
mu_kanal = y2.permute(0, 2, 3, 1).sub(b).div(g).mean(-1).abs().max().item()
print(f"normalleştirilmiş değerin konum başına kanal ortalaması (en büyük |.|) = {mu_kanal:.2e}")
y4n = F.layer_norm(x, x.shape[1:])
print(f"(C,H,W) üzerinden LayerNorm ile fark (gamma=1, beta=0 karşılaştırma): "
      f"{(y4n - LayerNormKanalOnce(96)(x)).abs().max().item():.3f}  <- farklı işlem")


# ---------------------------------------------------------------------------
# 2. ConvNeXt bloğu
# ---------------------------------------------------------------------------
def drop_path(x, p, egitim):
    """Stokastik derinlik: örnek başına dalı p olasılıkla sıfırla, kalanı 1/(1-p) ile ölçekle."""
    if p == 0.0 or not egitim:
        return x
    q = 1.0 - p                                                         # tutma olasılığı
    maske = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(q)
    return x * maske / q


class Mlp(nn.Module):
    """1x1 evrişim ikilisi; channels_last tensörde Linear olarak yazılır."""
    def __init__(self, C, grn=False):
        super().__init__()
        self.fc1 = nn.Linear(C, 4 * C)                                  # genişlet: C -> 4C
        self.act = nn.GELU()                                            # blokta tek aktivasyon
        self.grn = GRN(4 * C) if grn else None                          # V2: GRN, GELU'dan sonra
        self.fc2 = nn.Linear(4 * C, C)                                  # daralt: 4C -> C

    def forward(self, x):
        x = self.act(self.fc1(x))
        if self.grn is not None:
            x = self.grn(x)
        return self.fc2(x)


class ConvNeXtBlok(nn.Module):
    """dw7x7 -> LN -> 1x1 (4C) -> GELU -> 1x1 (C) -> layer scale -> drop path -> + girdi."""
    def __init__(self, C, ls_init=1e-6, dp=0.0, grn=False):
        super().__init__()
        self.conv_dw = nn.Conv2d(C, C, kernel_size=7, padding=3, groups=C)   # derinlik ayrık 7x7
        self.norm = nn.LayerNorm(C, eps=1e-6)                                 # kanal ekseninde
        self.mlp = Mlp(C, grn)
        self.gamma = nn.Parameter(ls_init * torch.ones(C)) if ls_init else None
        self.dp = dp

    def forward(self, x):                       # x: (N, C, H, W)
        r = x
        x = self.conv_dw(x)
        x = x.permute(0, 2, 3, 1)               # (N, H, W, C): LN ve Linear son eksende çalışır
        x = self.mlp(self.norm(x))
        if self.gamma is not None:
            x = self.gamma * x                  # kanal başına ölçek, başta 1e-6
        x = x.permute(0, 3, 1, 2)
        return r + drop_path(x, self.dp, self.training)


print("\n=== 2. ConvNeXt bloğu ===")
for C in (96, 192, 384, 768):
    blok = ConvNeXtBlok(C)
    print(f"C={C:4d}: ölçülen={say(blok):9d}  formül 8C^2+58C={8 * C * C + 58 * C:9d}")
blok = ConvNeXtBlok(96).eval()
x = torch.randn(2, 96, 56, 56)
with torch.no_grad():
    y = blok(x)
    blok.gamma.fill_(1.0)
    y1 = blok(x)
print(f"layer scale 1e-6: ||blok(x)-x|| / ||x|| = {((y - x).norm() / x.norm()).item():.2e}")
print(f"layer scale 1   : ||blok(x)-x|| / ||x|| = {((y1 - x).norm() / x.norm()).item():.2e}")


# ---------------------------------------------------------------------------
# 3. ConvNeXt-T sıfırdan
# ---------------------------------------------------------------------------
class LN2d(nn.LayerNorm):
    """(N,C,H,W) tensörde kanal ekseninde LayerNorm (permute + nn.LayerNorm)."""
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Asama(nn.Module):
    def __init__(self, c_once, C, derinlik, dps, grn=False):
        super().__init__()
        if c_once == C:
            self.downsample = nn.Identity()                             # ilk aşama: kök zaten seyreltti
        else:                                                           # ayrı seyreltme katmanı
            self.downsample = nn.Sequential(LN2d(c_once, eps=1e-6),
                                            nn.Conv2d(c_once, C, kernel_size=2, stride=2))
        ls = None if grn else 1e-6                                      # V2 layer scale kullanmaz
        self.blocks = nn.Sequential(*[ConvNeXtBlok(C, ls, dps[i], grn) for i in range(derinlik)])

    def forward(self, x):
        return self.blocks(self.downsample(x))


class Head(nn.Module):
    def __init__(self, C, sinif):
        super().__init__()
        self.norm = nn.LayerNorm(C, eps=1e-6)                           # havuzlamadan sonra LN
        self.fc = nn.Linear(C, sinif)

    def forward(self, x):
        return self.fc(self.norm(x.mean(dim=(2, 3))))                   # küresel ortalama havuzlama


class ConvNeXt(nn.Module):
    def __init__(self, derinlikler=(3, 3, 9, 3), kanallar=(96, 192, 384, 768),
                 sinif=1000, dp_orani=0.0, grn=False):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, kanallar[0], kernel_size=4, stride=4),   # patchify
                                  LN2d(kanallar[0], eps=1e-6))
        toplam = sum(derinlikler)
        dps = [dp_orani * i / (toplam - 1) for i in range(toplam)]       # doğrusal artan drop path
        self.stages = nn.Sequential()
        c_once, k = kanallar[0], 0
        for d, C in zip(derinlikler, kanallar):
            self.stages.append(Asama(c_once, C, d, dps[k:k + d], grn))
            c_once, k = C, k + d
        self.head = Head(kanallar[-1], sinif)

    def forward(self, x):
        return self.head(self.stages(self.stem(x)))


print("\n=== 3. ConvNeXt-T sıfırdan ===")
benim = ConvNeXt()
torch.manual_seed(0)
t_model = timm.create_model("convnext_tiny", pretrained=False)
tv_model = torchvision.models.convnext_tiny()
kok = say(benim.stem)
inis = sum(say(s.downsample) for s in benim.stages)
bloklar = sum(say(s.blocks) for s in benim.stages)
bas = say(benim.head)
print(f"kök={kok}  bloklar={bloklar}  seyreltme={inis}  baş={bas}")
print(f"toplam: benim={say(benim)}  timm={say(t_model)}  torchvision={say(tv_model)}"
      f"  -> {'EŞİT' if say(benim) == say(t_model) == say(tv_model) else 'FARKLI'}")
eksik = benim.load_state_dict(t_model.state_dict(), strict=True)   # adlar birebir aynı
benim.eval()
t_model.eval()
x = torch.randn(2, 3, 224, 224)
with torch.no_grad():
    fark = (benim(x) - t_model(x)).abs().max().item()
print(f"timm ağırlıkları yüklendi ({eksik}); çıktı farkı max = {fark:.2e}"
      f"  eşik 1e-4 -> {'GEÇTİ' if fark < 1e-4 else 'KALDI'}")
with torch.no_grad():
    h = benim.stem(x)
    print("öznitelik haritaları:", tuple(h.shape), end="")
    for s in benim.stages:
        h = s(h)
        print(" ->", tuple(h.shape), end="")
    print()


# ---------------------------------------------------------------------------
# 4. Yol haritası: her adımın FLOP değeri
# ---------------------------------------------------------------------------
def cv(ci, co, k, s=1, g=1):
    return nn.Conv2d(ci, co, k, s, k // 2, groups=g, bias=False)


class YolBlok(nn.Module):
    """Yol haritasının ara blokları. tur: 'darbogaz' (ResNet), 'ters' (Şekil 3b), 'yukari' (Şekil 3c)."""
    def __init__(self, ci, C, s, tur, k, dw):
        super().__init__()
        if tur == "darbogaz":                        # 1x1 C -> kxk (gruplu) -> 1x1 4C
            self.cikis = 4 * C
            self.f = nn.Sequential(cv(ci, C, 1), cv(C, C, k, s, C if dw else 1), cv(C, 4 * C, 1))
        elif tur == "ters":                          # 1x1 C -> 4C, dw kxk 4C, 1x1 4C -> C
            self.cikis = C
            self.f = nn.Sequential(cv(ci, 4 * C, 1), cv(4 * C, 4 * C, k, s, 4 * C), cv(4 * C, C, 1))
        else:                                        # dw kxk önce (az kanal), sonra 1x1'ler
            self.cikis = C
            self.f = nn.Sequential(cv(ci, ci, k, s, ci), cv(ci, 4 * C, 1), cv(4 * C, C, 1))
        gerek = ci != self.cikis or s != 1
        self.kisa = cv(ci, self.cikis, 1, s) if gerek else nn.Identity()   # 1x1 adımlı kısayol

    def forward(self, x):
        return self.f(x) + self.kisa(x)


def yol_ag(derinlik, kok, w, tur, k=3, dw=False, kok_cikis=64):
    L = [nn.Conv2d(3, kok_cikis, 7, 2, 3, bias=False), nn.MaxPool2d(3, 2, 1)] if kok == "resnet" \
        else [nn.Conv2d(3, kok_cikis, 4, 4)]
    ci = kok_cikis
    for i, d in enumerate(derinlik):
        for j in range(d):
            b = YolBlok(ci, w * 2 ** i, 2 if (j == 0 and i > 0) else 1, tur, k, dw)
            L.append(b)
            ci = b.cikis
    L += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(ci, 1000)]
    return nn.Sequential(*L)


def gmac(model):
    """Çarpma-toplama (MAC) sayısı, milyar. FlopCounterMode 2*MAC sayar."""
    model.eval()
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(torch.randn(1, 3, 224, 224))
    return fc.get_total_flops() / 2e9


R = (3, 3, 9, 3)
adimlar = [   # (ad, model, makale doğruluk %, makale GFLOPs)  — makale Tablo 10
    ("ResNet-50 (geliştirilmiş reçete)", torchvision.models.resnet50(), 78.82, 4.09),
    ("aşama oranı 3:3:9:3", yol_ag(R, "resnet", 64, "darbogaz"), 79.36, 4.53),
    ("patchify kök", yol_ag(R, "patch", 64, "darbogaz"), 79.51, 4.42),
    ("derinlik ayrık evrişim", yol_ag(R, "patch", 64, "darbogaz", dw=True), 78.28, 2.35),
    ("genişlik 64 -> 96", yol_ag(R, "patch", 96, "darbogaz", dw=True, kok_cikis=96), 80.50, 5.27),
    ("ters darboğaz", yol_ag(R, "patch", 96, "ters", kok_cikis=96), 80.64, 4.64),
    ("dw evrişimi yukarı taşı", yol_ag(R, "patch", 96, "yukari", kok_cikis=96), 79.92, 4.07),
    ("çekirdek 5", yol_ag(R, "patch", 96, "yukari", 5, kok_cikis=96), 80.35, 4.10),
    ("çekirdek 7", yol_ag(R, "patch", 96, "yukari", 7, kok_cikis=96), 80.57, 4.15),
    ("çekirdek 9", yol_ag(R, "patch", 96, "yukari", 9, kok_cikis=96), 80.57, 4.21),
    ("çekirdek 11", yol_ag(R, "patch", 96, "yukari", 11, kok_cikis=96), 80.47, 4.29),
    ("ayrı seyreltme (ConvNeXt-T)", ConvNeXt(), 81.97, 4.49),
]
print("\n=== 4. Yol haritası: GMAC (224x224, batch 1) ===")
print(f"{'adım':34s} {'ölçülen':>8s} {'makale':>7s} {'fark':>6s} {'param (M)':>9s}")
olcum = []
for ad, m, acc, g_m in adimlar:
    g = gmac(m)
    olcum.append(g)
    print(f"{ad:34s} {g:8.3f} {g_m:7.2f} {g - g_m:+6.2f} {say(m) / 1e6:9.2f}")
print(f"timm convnext_tiny: {gmac(t_model):.3f} GMAC; makale Tablo 1: 4.5G")
print("Not: GELU, LN/BN değişimleri FLOP değiştirmez; tablodaki ReLU->GELU, az aktivasyon,"
      " az norm adımları 'çekirdek 7' ile aynı yapıdadır.")

fig, ax1 = plt.subplots(figsize=(9, 4.6))
x_ek = range(len(adimlar))
ax1.bar(x_ek, [a[2] for a in adimlar], color="#4c78a8", alpha=0.8, label="makale doğruluğu (%)")
ax1.set_ylim(77.5, 82.5)
ax1.set_ylabel("ImageNet-1K top-1 (%) — Tablo 10")
ax1.set_xticks(list(x_ek))
ax1.set_xticklabels([a[0] for a in adimlar], rotation=55, ha="right", fontsize=8)
ax2 = ax1.twinx()
ax2.plot(list(x_ek), olcum, "o-", color="#e45756", label="ölçülen GMAC (bu kod)")
ax2.plot(list(x_ek), [a[3] for a in adimlar], "x", color="black", label="makale GFLOPs")
ax2.set_ylim(0, 7)
ax2.set_ylabel("GMAC")
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper left", ncol=3, fontsize=8)
ax1.set_title("ResNet-50'den ConvNeXt-T'ye: doğruluk (makale) ve hesap (ölçüm)")
fig.tight_layout()
fig.savefig(CIKTI / "0007_yol_haritasi.png", dpi=130)
plt.close(fig)


# ---------------------------------------------------------------------------
# 5. ConvNeXt V2: küresel yanıt normalizasyonu (GRN)
# ---------------------------------------------------------------------------
class GRN(nn.Module):
    """Girdi (N, H, W, C). G_i = ||X_i||_2 (uzay üzerinden), N_i = G_i / (ort_j G_j + eps),
    çıktı = gamma * (X_i * N_i) + beta + X_i."""
    def __init__(self, C, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(C))                     # gamma (timm adı: weight)
        self.bias = nn.Parameter(torch.zeros(C))                       # beta (timm adı: bias)
        self.eps = eps

    def forward(self, x):
        G = torch.sqrt((x * x).sum(dim=(1, 2), keepdim=True))          # (N,1,1,C)
        Nx = G / (G.mean(dim=-1, keepdim=True) + self.eps)              # kanallar arası bölücü
        return self.weight * (x * Nx) + self.bias + x


print("\n=== 5. ConvNeXt V2: GRN ===")
x = torch.tensor([[3., 0.], [4., 1.], [0., 1.], [0., 1.]]).reshape(1, 2, 2, 2)  # (N,H,W,C=2)
grn = GRN(2)
with torch.no_grad():
    grn.weight.fill_(1.0)
    G = torch.sqrt((x * x).sum(dim=(1, 2)))
    print("kanal 0 değerleri:", x[0, ..., 0].flatten().tolist(), " kanal 1:", x[0, ..., 1].flatten().tolist())
    print("G (L2 normlar):", G.flatten().tolist())
    print("N = G / ort(G):", (G / G.mean()).flatten().tolist())
    print("çıktı kanal 0:", grn(x)[0, ..., 0].flatten().tolist())
    print("çıktı kanal 1:", grn(x)[0, ..., 1].flatten().tolist())
x = torch.randn(4, 14, 14, 384)
benim_grn, t_grn = GRN(384), GlobalResponseNorm(384, eps=1e-6, channels_last=True)
with torch.no_grad():
    w, b = torch.randn(384), torch.randn(384)
    benim_grn.weight.copy_(w)
    benim_grn.bias.copy_(b)
    t_grn.weight.copy_(w)
    t_grn.bias.copy_(b)
    fark = (benim_grn(x) - t_grn(x)).abs().max().item()
    birim = (GRN(384)(x) - x).abs().max().item()
print(f"timm GlobalResponseNorm ile fark max = {fark:.2e}  eşik 1e-5 -> {'GEÇTİ' if fark < 1e-5 else 'KALDI'}")
print(f"gamma=beta=0 iken GRN(x) - x = {birim:.1e}  (başta birim dönüşüm)")
v2 = ConvNeXt(grn=True)
t_v2 = timm.create_model("convnextv2_tiny", pretrained=False)
sumC = sum(d * c for d, c in zip((3, 3, 9, 3), (96, 192, 384, 768)))
print(f"V2-T param: benim={say(v2)}  timm={say(t_v2)}  V1 + 7*sum(C)={say(benim) + 7 * sumC}")
v2.load_state_dict(t_v2.state_dict(), strict=True)
v2.eval()
t_v2.eval()
with torch.no_grad():
    for p in t_v2.parameters():                                        # GRN'yi sıfırdan farklı yap
        if p.ndim == 1:
            p.add_(0.1 * torch.randn_like(p))
    v2.load_state_dict(t_v2.state_dict(), strict=True)
    x = torch.randn(2, 3, 224, 224)
    fark = (v2(x) - t_v2(x)).abs().max().item()
print(f"V2-T çıktı farkı (timm ağırlıklarıyla) max = {fark:.2e}  eşik 1e-4 -> {'GEÇTİ' if fark < 1e-4 else 'KALDI'}")


# ---------------------------------------------------------------------------
# 6. Stokastik derinlik
# ---------------------------------------------------------------------------
print("\n=== 6. Stokastik derinlik ===")
torch.manual_seed(0)
f = torch.ones(200000, 1)
cikis = drop_path(f, 0.2, egitim=True)
print(f"p=0.2: sıfırlanan oran={(cikis == 0).float().mean().item():.4f}  ortalama={cikis.mean().item():.4f}"
      f"  (beklenen 0.2 ve 1.0)")
t_dp = timm.create_model("convnext_tiny", drop_path_rate=0.1)
oranlar = [round(b.drop_path.drop_prob, 4) if hasattr(b.drop_path, "drop_prob") else 0.0
           for s in t_dp.stages for b in s.blocks]
benim_dp = ConvNeXt(dp_orani=0.1)
benim_oran = [round(b.dp, 4) for s in benim_dp.stages for b in s.blocks]
print("timm  :", oranlar)
print("benim :", benim_oran, "->", "AYNI" if oranlar == benim_oran else "FARKLI")


# ---------------------------------------------------------------------------
# 7. GPU: gecikme ve bellek
# ---------------------------------------------------------------------------
print("\n=== 7. GPU: gecikme (batch 1, 224x224) ve tepe bellek ===")
if not torch.cuda.is_available():
    print("CUDA yok; bölüm atlandı.")
else:
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    print("GPU:", torch.cuda.get_device_name(0))

    def gecikme_ms(model, x, tekrar=100, isinma=20):
        sureler = []
        with torch.no_grad():
            for i in range(isinma + tekrar):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                model(x)
                torch.cuda.synchronize()
                if i >= isinma:
                    sureler.append((time.perf_counter() - t0) * 1000)
        return statistics.median(sureler)

    sonuclar = {}
    for ad, yap in [("ResNet-50", torchvision.models.resnet50), ("ConvNeXt-T", ConvNeXt)]:
        for bicim in ("contiguous", "channels_last"):
            torch.manual_seed(0)
            m = yap().to(dev).eval()
            x = torch.randn(1, 3, 224, 224, device=dev)
            if bicim == "channels_last":
                m = m.to(memory_format=torch.channels_last)
                x = x.to(memory_format=torch.channels_last)
            fp32 = gecikme_ms(m, x)
            with torch.autocast("cuda", dtype=torch.float16):
                amp = gecikme_ms(m, x)
            sonuclar[(ad, bicim)] = (fp32, amp)
            print(f"{ad:10s} {bicim:13s}: fp32 medyan={fp32:6.2f} ms   AMP fp16 medyan={amp:6.2f} ms")
            del m, x
            torch.cuda.empty_cache()

    for ad, yap in [("ResNet-50", torchvision.models.resnet50), ("ConvNeXt-T", ConvNeXt)]:
        torch.manual_seed(0)                                            # batch 64: verim (görüntü/s)
        m = yap().to(dev).to(memory_format=torch.channels_last).eval()
        x = torch.randn(64, 3, 224, 224, device=dev).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            ms = gecikme_ms(m, x, tekrar=50, isinma=10)
        print(f"{ad:10s} batch 64, channels_last, AMP: medyan={ms:6.2f} ms  verim={64000 / ms:7.0f} görüntü/s")
        del m, x
        torch.cuda.empty_cache()

    for ad, yap in [("ResNet-50", torchvision.models.resnet50), ("ConvNeXt-T", ConvNeXt)]:
        torch.manual_seed(0)
        m = yap().to(dev).to(memory_format=torch.channels_last).train()
        opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=0.05)
        x = torch.randn(32, 3, 224, 224, device=dev).to(memory_format=torch.channels_last)
        y = torch.randint(0, 1000, (32,), device=dev)
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.float16):
                kayip = F.cross_entropy(m(x), y)
            kayip.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        tepe = torch.cuda.max_memory_allocated() / 2**30
        print(f"{ad:10s} eğitim adımı (batch 32, AMP, AdamW): tepe bellek = {tepe:.2f} GB")
        del m, opt, x, y
        torch.cuda.empty_cache()

    fig, ax = plt.subplots(figsize=(7, 3.8))
    etiketler = [f"{a}\n{b}" for a, b in sonuclar]
    xs = range(len(sonuclar))
    ax.bar([i - 0.2 for i in xs], [v[0] for v in sonuclar.values()], 0.4, label="fp32", color="#4c78a8")
    ax.bar([i + 0.2 for i in xs], [v[1] for v in sonuclar.values()], 0.4, label="AMP fp16", color="#f58518")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(etiketler, fontsize=8)
    ax.set_ylabel("medyan gecikme (ms), batch 1")
    ax.set_title(f"Gecikme: {torch.cuda.get_device_name(0)}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0007_gecikme.png", dpi=130)
    plt.close(fig)
print("\nPNG: cikti/0007_yol_haritasi.png, cikti/0007_gecikme.png")
```

Gerçek çıktı (komut: `python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-5/kod/0007_convnext_sifirdan.py`; `triton` uyarı satırı çıkarıldı):

```
=== 1. Kanal ekseninde LayerNorm ===
A pikseli (1,2,3) ve B pikseli (2,4,9)
channels_first : tensor([[-1.2247,  0.0000,  1.2247],
        [-1.0190, -0.3397,  1.3587]])
channels_last  : tensor([[-1.2247,  0.0000,  1.2247],
        [-1.0190, -0.3397,  1.3587]])
timm LayerNorm2d: tensor([[-1.2247,  0.0000,  1.2247],
        [-1.0190, -0.3397,  1.3587]])
GroupNorm(1, C) : tensor([[-0.9506, -0.5704, -0.1901],
        [-0.5704,  0.1901,  2.0913]]) <- farklı: 6 sayının ortak ortalaması
rastgele (8,96,56,56): max|first - last| = 1.91e-06, max|first - timm| = 1.91e-06  eşik 1e-5 -> GEÇTİ
normalleştirilmiş değerin konum başına kanal ortalaması (en büyük |.|) = 1.29e-07
(C,H,W) üzerinden LayerNorm ile fark (gamma=1, beta=0 karşılaştırma): 1.101  <- farklı işlem

=== 2. ConvNeXt bloğu ===
C=  96: ölçülen=    79296  formül 8C^2+58C=    79296
C= 192: ölçülen=   306048  formül 8C^2+58C=   306048
C= 384: ölçülen=  1201920  formül 8C^2+58C=  1201920
C= 768: ölçülen=  4763136  formül 8C^2+58C=  4763136
layer scale 1e-6: ||blok(x)-x|| / ||x|| = 2.00e-07
layer scale 1   : ||blok(x)-x|| / ||x|| = 1.99e-01

=== 3. ConvNeXt-T sıfırdan ===
kök=4896  bloklar=26262720  seyreltme=1550976  baş=770536
toplam: benim=28589128  timm=28589128  torchvision=28589128  -> EŞİT
timm ağırlıkları yüklendi (<All keys matched successfully>); çıktı farkı max = 0.00e+00  eşik 1e-4 -> GEÇTİ
öznitelik haritaları: (2, 96, 56, 56) -> (2, 96, 56, 56) -> (2, 192, 28, 28) -> (2, 384, 14, 14) -> (2, 768, 7, 7)

=== 4. Yol haritası: GMAC (224x224, batch 1) ===
adım                                ölçülen  makale   fark param (M)
ResNet-50 (geliştirilmiş reçete)      4.089    4.09  -0.00     25.56
aşama oranı 3:3:9:3                   4.526    4.53  -0.00     28.57
patchify kök                          4.418    4.42  -0.00     28.56
derinlik ayrık evrişim                2.350    2.35  -0.00     15.66
genişlik 64 -> 96                     5.268    5.27  -0.00     33.67
ters darboğaz                         4.644    4.64  +0.00     25.73
dw evrişimi yukarı taşı               4.065    4.07  -0.00     25.54
çekirdek 5                            4.097    4.10  -0.00     25.64
çekirdek 7                            4.146    4.15  -0.00     25.78
çekirdek 9                            4.210    4.21  +0.00     25.97
çekirdek 11                           4.291    4.29  +0.00     26.21
ayrı seyreltme (ConvNeXt-T)           4.456    4.49  -0.03     28.59
timm convnext_tiny: 4.456 GMAC; makale Tablo 1: 4.5G
Not: GELU, LN/BN değişimleri FLOP değiştirmez; tablodaki ReLU->GELU, az aktivasyon, az norm adımları 'çekirdek 7' ile aynı yapıdadır.

=== 5. ConvNeXt V2: GRN ===
kanal 0 değerleri: [3.0, 4.0, 0.0, 0.0]  kanal 1: [0.0, 1.0, 1.0, 1.0]
G (L2 normlar): [5.0, 1.7320507764816284]
N = G / ort(G): [1.485431432723999, 0.5145685076713562]
çıktı kanal 0: [7.456293106079102, 9.941723823547363, 0.0, 0.0]
çıktı kanal 1: [0.0, 1.5145683288574219, 1.5145683288574219, 1.5145683288574219]
timm GlobalResponseNorm ile fark max = 3.81e-06  eşik 1e-5 -> GEÇTİ
gamma=beta=0 iken GRN(x) - x = 0.0e+00  (başta birim dönüşüm)
V2-T param: benim=28635496  timm=28635496  V1 + 7*sum(C)=28635496
V2-T çıktı farkı (timm ağırlıklarıyla) max = 7.15e-07  eşik 1e-4 -> GEÇTİ

=== 6. Stokastik derinlik ===
p=0.2: sıfırlanan oran=0.2003  ortalama=0.9996  (beklenen 0.2 ve 1.0)
timm  : [0.0, 0.0059, 0.0118, 0.0176, 0.0235, 0.0294, 0.0353, 0.0412, 0.0471, 0.0529, 0.0588, 0.0647, 0.0706, 0.0765, 0.0824, 0.0882, 0.0941, 0.1]
benim : [0.0, 0.0059, 0.0118, 0.0176, 0.0235, 0.0294, 0.0353, 0.0412, 0.0471, 0.0529, 0.0588, 0.0647, 0.0706, 0.0765, 0.0824, 0.0882, 0.0941, 0.1] -> AYNI

=== 7. GPU: gecikme (batch 1, 224x224) ve tepe bellek ===
GPU: NVIDIA GeForce RTX 5070 Ti
ResNet-50  contiguous   : fp32 medyan=  6.17 ms   AMP fp16 medyan=  7.31 ms
ResNet-50  channels_last: fp32 medyan=  6.57 ms   AMP fp16 medyan=  5.50 ms
ConvNeXt-T contiguous   : fp32 medyan=  4.28 ms   AMP fp16 medyan=  5.78 ms
ConvNeXt-T channels_last: fp32 medyan=  4.54 ms   AMP fp16 medyan=  6.15 ms
ResNet-50  batch 64, channels_last, AMP: medyan= 19.57 ms  verim=   3271 görüntü/s
ConvNeXt-T batch 64, channels_last, AMP: medyan= 27.47 ms  verim=   2330 görüntü/s
ResNet-50  eğitim adımı (batch 32, AMP, AdamW): tepe bellek = 1.71 GB
ConvNeXt-T eğitim adımı (batch 32, AMP, AdamW): tepe bellek = 2.26 GB

PNG: cikti/0007_yol_haritasi.png, cikti/0007_gecikme.png
```

**Doğrulamalar.**

- Kanal LN: iki yazımın ve `timm`'in farkı 1,9×10⁻⁶ (eşik 10⁻⁵). Normalleştirilmiş değerlerin konum başına kanal ortalaması 10⁻⁷ düzeyinde. (*C*, *H*, *W*) üzerinden LN ile fark 1,1: farklı işlem.
- Blok formülü dört genişlikte birebir. Layer scale 10⁻⁶ ile blok çıktısı girdiden yalnız 2×10⁻⁷ oranında ayrılır.
- ConvNeXt-T: 28 589 128 parametre; benim modelim, `timm` ve `torchvision` aynı. `timm` ağırlıkları bütün anahtarlarla yüklendi; çıktı farkı 0 (aynı işlemler aynı sırayla).
- Yol haritası: on bir adımda ölçülen MAC, Tablo 10 ile 0,005 G içinde. Son model 4,456 G; Tablo 10 4,49 diyor (aşağıdaki not).
- GRN: `timm` ile fark 3,8×10⁻⁶ (eşik 10⁻⁵); *γ* = *β* = 0 iken tam özdeşlik. V2-T 28 635 496 parametre, `timm` ile aynı; çıktı farkı 7×10⁻⁷.
- Stokastik derinlik: sıfırlanan oran 0,2003, ortalama 0,9996 (beklenen 0,2 ve 1). 18 bloğun oranları `timm` ile aynı.

**4,456 ile 4,49 farkı.** Tablo 10'da "BN → LN" adımı hesabı 4,15'ten 4,46'ya çıkarır. LN'nin MAC'i yoktur; bu artış kodla açıklanamadı. Kodda 4,15'ten 4,456'ya çıkış "ayrı seyreltme" adımındadır (seyreltme evrişimleri 0,173 G, kökteki 96 kanal ve kısayolların kalkması). Makalenin sayacı (fvcore olabilir) normalizasyon ya da başka işlemleri de saymış olabilir; makale bunu yazmaz. Tablo 1 ve Tablo 9'daki 4,5 G ile ölçüm uyumludur.

![ResNet-50 ve ConvNeXt-T için batch 1 medyan gecikme](gorsel/k4-sek-06.png)

*Şekil 6. Batch 1, 224×224 medyan gecikme (RTX 5070 Ti, 100 tekrar). Bu batch'te süre çekirdek başlatma yüküyle belirlenir; AMP ve `channels_last` beklenen hızlanmayı vermez.*

**GPU sonuçlarını okumak.** Ölçüm, makinedeki başka bir uygulama GPU'yu kullanırken yapıldı; mutlak sayılar birkaç ms oynar. Batch 1 sayıları tekrar edilen çalıştırmalarda 1–2 ms oynadı. Kararlı gözlemler:

- **Batch 1:** iki model de 4–7 ms'dir. Eager kipte her katman ayrı bir çekirdek çağrısıdır; tek görüntüde her çekirdek çok az iş yapar ve GPU çoğu zaman CPU'nun çekirdek başlatmasını bekler. Bu rejimde AMP hızlandırmaz, hatta yavaşlatabilir (tür dönüşümü ek çekirdektir).
- **Batch 64, AMP, `channels_last`:** ResNet-50 3271, ConvNeXt-T 2330 görüntü/s. ConvNeXt-T benzer MAC'le (4,46 ve 4,09 G) %29 daha az verimlidir. Neden: derinlik ayrık 7×7 evrişim ve LayerNorm bellek sınırlıdır; tensör çekirdekleri yoğun 1×1 ve 3×3 evrişimde daha iyi kullanılır. Makale §4 bu riski yazar; Tablo 12'deki +%47 hız Swin'e karşıdır, ResNet'e karşı değildir.
- **Eğitim belleği (batch 32, AMP, AdamW):** ResNet-50 1,71 GB, ConvNeXt-T 2,26 GB. ConvNeXt'in 4C genişlikli ara aktivasyonları (GELU girdisi ve çıktısı) geri geçiş için saklanır.

Sonuç: omurga seçerken MAC'e değil, hedef donanım ve batch'teki ölçüme bak (Ders 0009'da Swin ve ViT ile aynı tablo kurulacak).

### Sık yapılan hatalar

**Hata 1: nn.LayerNorm(C)'yi (N, C, H, W) tensöre doğrudan uygulamak.** Belirti: `RuntimeError` (son eksen *W* ≠ *C*) ya da daha kötüsü *W* = *C* ise sessizce yanlış sonuç: normalleştirme genişlik ekseninde yapılır. Neden: `nn.LayerNorm` yalnız son eksen(ler)de çalışır. Düzeltme: `x.permute(0, 2, 3, 1)` → `nn.LayerNorm(C)` → `permute(0, 3, 1, 2)`; ya da `timm.layers.LayerNorm2d`. Test: konum başına kanal ortalaması ~0 olmalı (kod 1. bölüm).

**Hata 2: GroupNorm(1, C) ya da F.layer\_norm(x, (C,H,W)) ile ConvNeXt LN'yi aynı sanmak.** Belirti: GroupNorm(1, C) ile parametre sayısı aynıdır (2*C*), ağırlıklar hatasız yüklenir ama çıktı bozulur (Kendin yap 2: logit farkı 0,52). Neden: bu iki işlem istatistiği kanal *ve* uzay üzerinden alır (UDL Şekil 11.14c'deki LayerNorm da budur). ConvNeXt yalnız kanal üzerinden alır. Elle örnekte aynı sayı −0,95 ve −1,22 çıktı. Düzeltme: Şekil 4'teki eksenleri denetle.

**Hata 3: FLOP ile MAC'i karıştırmak.** Belirti: ConvNeXt-T için "8,9 GFLOP" yazılır ve makaleyle iki kat uyuşmazlık görülür. Neden: `torch.utils.flop_counter` bir çarpma-toplamayı 2 FLOP sayar. Makale ve `fvcore` "FLOPs" diye MAC verir. Düzeltme: sayıyı yazarken birimi belirt; makaleyle karşılaştırırken 2'ye böl.

**Hata 4: Hesap (FLOP) eşitse hızın da eşit olduğunu sanmak.** Belirti: ConvNeXt-T'nin MAC'i ResNet-50'ninkine yakınken (4,46 ve 4,09 G) beklenen verim görülmez. Neden: derinlik ayrık evrişimin aritmetik yoğunluğu düşüktür (bellek sınırlı); batch 1'de çekirdek başlatma süresi baskındır. Makale §4 bunu bilinen bir sorun olarak anar; ConvNeXt'in Swin'den hızlı olduğunu gösterir, ResNet ile karşılaştırmaz. Düzeltme: hedef donanımda, hedef batch ve bellek düzeninde (`channels_last`) ısınmalı ve senkronlu ölç; medyan raporla (kod 7. bölüm).

**Hata 5: Layer scale'i yanlış başlatmak ya da V2'de tutmak.** Belirti: derin ConvNeXt eğitimin başında ıraksar; ya da V2 bloğunda hem GRN hem *γ* olur, parametre sayısı `timm`'den Σ *C* fazla çıkar. Neden: *γ* = 1 ile her blok başlangıçta tam güçle toplanır (kodda göreli değişim 0,2; 18 blokta birikir). V2 layer scale kullanmaz. Düzeltme: V1'de *γ* = 10⁻⁶; V2'de `ls_init=None`.

**Hata 6: Stokastik derinliği çıkarımda açık bırakmak ya da ölçeklemeyi unutmak.** Belirti: aynı girdiye her çağrıda farklı çıktı; ya da eğitim ile çıkarım arasında sistematik kayma. Neden: `drop_path` yalnız `model.train()` kipinde çalışmalı ve tutulan dalı 1/*q*ₗ ile ölçeklemelidir. Düzeltme: `self.training` denetimi; Monte Carlo ile ortalamanın 1 olduğunu sına (kod 6. bölüm).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** ConvNeXt bloğunda *C* = 192. Sapmalar, LN ve layer scale dahil blok kaç parametre taşır?

a) 294 912 (yalnız iki 1×1 ağırlığı)

b) 304 320 (1×1 ağırlıkları ve 7×7 ağırlıkları)

c) 306 048 (8*C*² + 58*C*)

d) 1 201 920 (*C* = 384 için değer)

**Soru 2.** *x* şekli (N, C, H, W). Hangisi ConvNeXt'in kanal LayerNorm'una eşittir?

a) `nn.GroupNorm(1, C)(x)`

b) `nn.LayerNorm(C)(x.permute(0,2,3,1)).permute(0,3,1,2)`

c) `nn.BatchNorm2d(C)(x)`

d) `nn.LayerNorm([C, H, W])(x)`

**Soru 3.** Derinlik ayrık katmanı bloğun başına taşımak hesabı 4,64'ten 4,07 G'ye indirir. Bu kazancın en büyük kaynağı nedir?

a) 7×7 çekirdeğe geçiş

b) GELU'nun ReLU'dan ucuz olması

c) Kısayol 1×1 evrişimlerinin kalkması

d) Aşama başında 1×1 genişletmenin adımlı katmandan sonra, düşük çözünürlükte çalışması

**Soru 4.** Layer scale *γ* başlangıçta 10⁻⁶. Eğitimin başında bir ConvNeXt bloğu nasıl davranır?

a) Neredeyse özdeşlik dönüşümüdür; Jacobian ≈ *I*

b) Çıktısı sıfıra yakındır; gradyan kaybolur

c) Stokastik derinlikle aynıdır; dal rastgele kapanır

d) LN'nin yerini alır; normalleştirme yapar

**Soru 5.** GRN'de bir kanalın L2 normu kanalların ortalama normunun 2 katıdır. *γ* = 1, *β* = 0, *ε* ihmal. Bu kanal kaç katına çıkar?

a) 1 katı (GRN özdeşliktir)

b) 2 katı

c) 3 katı

d) 1,5 katı

### Kendin yap

1. **Kaynağa bakmadan yaz.** ConvNeXt-T'yi sıfırdan yaz; `timm` ağırlıklarını `strict=True` ile yükle. Sonra 7×7 çekirdeği 3×3 yap. Parametre sayısını önce kâğıtta hesapla, sonra ölç. **Cevap:** Blok başına derinlik ayrık ağırlık 49*C*'den 9*C*'ye iner: −40*C*. Bütün bloklarda Σ *C* = 6 624: −40·6 624 = −264 960. Yeni toplam 28 589 128 − 264 960 = 28 324 168. Hesap: −40 Σ *C*ᵢ*H*ᵢ*W*ᵢ = −40·2 145 024 = −85 800 960 MAC; 4,456 → 4,370 G. Ağırlıklar artık `timm`'e yüklenmez (şekil uyuşmaz).
2. **Bozup ölç.** `LN2d` yerine `nn.GroupNorm(1, C)` koy; parametre sayısını ve `timm` ağırlıklarıyla çıktı farkını ölç. Sonra `gamma`'yı 10⁻⁶ yerine 1 başlat; rastgele girdide 18 blok boyunca ‖*x*ₗ‖'yi yazdır. **Cevap:** GroupNorm'un parametresi de 2*C*'dir: toplam yine 28 589 128. Anahtar adları (`weight`, `bias`) aynı olduğu için ağırlık hatasız yüklenir. Ama çıktı farkı büyüktür: bu makinede rastgele ilklendirilmiş `timm` ağırlıklarıyla en büyük logit farkı 0,52; logitlerin en büyük mutlak değeri 1,90. Sayı eşitliği eşdeğerlik kanıtı değildir. *γ* = 1 ile her blok ‖*x*‖'i %2–6 büyütür (bu makinede ölçüm: 1,018–1,056); büyüme aşama içinde birikir, 18 bloğun çarpımı yaklaşık 2'dir. *γ* = 10⁻⁶ ile oranların hepsi 1,000'dir.
3. **Hesabı kâğıtta yap.** 512×512 girdide ConvNeXt-T'nin MAC'ini, 224×224 sonucundan türet. Sonra `FlopCounterMode` ile doğrula. Aynı soruyu düz ViT-S/16 için düşün: neden doğrusal ölçeklenmez? **Cevap:** Sınıflandırıcı dışında her terim *HW* ile orantılıdır. Oran (512/224)² = 5,2245. (4 455 531 264 − 768 000)·5,2245 + 768 000 ≈ 23,27 G; `FlopCounterMode` ölçümü 23,275 G. (512 sayısı 32'ye bölündüğü için bütün haritalar tamsayıdır: 128, 64, 32, 16.) ViT'de doğrusal katmanlar belirteç sayısı *n* ile, dikkat ise *n*² ile büyür; 16 adımda *n* 196'dan 1024'e çıkar, dikkat matrisi 27 kat büyür (Ders 0008).

**Medium yazısı fikri.** Başlık: "Dikkat olmadan Swin'i geçmek: ConvNeXt'in 11 adımı ve her adımın hesabı". Üç şekil: (1) Şekil 2 gibi doğruluk çubukları ve ölçülen GMAC çizgisi; (2) Şekil 3 gibi ince-geniş-ince blok ve kısayolun neden ucuzladığı; (3) Şekil 4 gibi BN, kanal LN ve GroupNorm(1) eksen karşılaştırması.

## Cevaplar

### Konu 1: LeNet, AlexNet ve VGG

#### Önce hatırla

**Soru 1.** Formül ⌊(*H* + 2*p* − *k*)/*s*⌋ + 1. Yerine koy: ⌊(224 − 11)/4⌋ + 1 = ⌊53,25⌋ + 1 = 54. Bölme tam değil; son satır ve sütun hiçbir pencerenin sağ/alt kenarına denk gelmez. Bu derste AlexNet'in "224 mü 227 mi" sorusu buradan çıkar.

**Soru 2.** Alıcı alan yinelemesi `r_l = r_(l−1) + (k_l − 1) ∏_(i<l) s_i`. Başlangıç *r*₀ = 1. İlk katmandan sonra *r*₁ = 1 + 2 = 3. İkinciden sonra *r*₂ = 3 + 2·1 = 5. Cevap 5×5. Bu dersin VGG bölümü bu sonucu kullanır.

**Soru 3.** Beklenen çıktı korunsun diye. Birim *q* olasılıkla tutulur ve 1/*q* ile çarpılır: *E*[*h̃*] = *q*·*h*/*q* = *h*. Böylece çıkarımda ölçekleme gerekmez. AlexNet makalesi tersini yapar: eğitimde ölçeklemez, testte çıktıyı 0,5 ile çarpar. Beklenen değerde ikisi aynıdır.

#### Kendini sına

**Soru 1: c)** Doğru: top-1'de yalnız sırası 1 olan doğru; 3 hata → 0,75. Top-5'te sırası ≤ 5 olanlar doğru (1, 3, 2); yalnız sırası 6 olan hatalı → 0,25. Sıra *r* ise *k* ≥ *r* için doğru sayılır.

**Soru 2: b)** Doğru: üç 3×3 3·9*C*² = 27*C*², bir 7×7 49*C*². Oran *C*'ye bağlı değildir. 9/49 tek bir 3×3'ü sayar; 3/7 çekirdek kenarlarının oranıdır. Alıcı alan aynı olsa da parametre farklıdır.

**Soru 3: d)** Doğru: başlık 123,6 milyon parametredir; yerine 513 000 gelir: 138,4 M → 15,2 M (%89). Başlığın MAC payı yalnız %0,8'dir; hesabın çoğu evrişimdedir. Girdi boyu da serbestleşir, ama parametre değişmez demek yanlıştır.

**Soru 4: a)** Doğru: gruplu evrişimde şekil (*C*ₒᵤₜ, *C*ᵢₙ/*g*, *k*, *k*)'dir: (384, 192, 3, 3). Her çıkış kanalı yalnız kendi grubunun 192 girdisini görür. (192, 192, 3, 3) tek bir GPU'nun payıdır; iki pay *C*ₒᵤₜ ekseninde birleşir.

**Soru 5: c)** Doğru: eklenen katmanlar birim dönüşüm olursa 56 katmanlı ağ 20 katmanlının fonksiyonunu tam hesaplar; yani kapasite yeterlidir. Eğitim hatası yüksek olduğundan aşırı öğrenme değildir. ResNet makalesi BN ile gradyan normlarının sağlıklı olduğunu doğrular. Kalan açıklama eniyilemedir.

### Konu 2: ResNet ailesi: ResNet, ResNet-D, ResNeXt

#### Önce hatırla

**Soru 1.** Türev *I* + ∂*F*/∂*x*ₗ olur. *M* blok üst üste gelince Jacobian'ların çarpımı açılır: içinde her zaman *I* terimi kalır. Kayıp gradyanı ilk bloğa en az bir "doğrudan yol" ile ulaşır. Düz ağda bu yol yoktur; gradyan yalnız katman Jacobian'larının çarpımıyla taşınır. Ayrıntı ve sayısal örnek [Aşama 3, Ders 0018](../../asama-3/lessons/0018-artik-baglantilar.html)'dedir. Bu ders o sonucu mimariye çevirir.

**Soru 2.** İki 3×3: 2·9*C*² = 18*C*². Bir 5×5: 25*C*². İki 3×3 hem daha ucuzdur hem araya bir ReLU daha koyar. ResNet bu VGG kuralını korur: gövdede yalnız 3×3 ve 1×1 vardır. ResNet-C değişikliği aynı fikri köke de uygular.

**Soru 3.** Her grup 128/32 = 4 girdi kanalından 4 çıkış kanalı üretir. Grup başına 4·4·9 = 144, toplam 32·144 = 4608. Standart evrişim 128·128·9 = 147 456 olurdu; oran tam 1/*g* = 1/32. ResNeXt bu katmanı bloğun ortasına koyar.

#### Kendini sına

**Soru 1: b)** Doğru: aşama 3'te planes 256, çıkış 4·256 = 1024 kanaldır; ilk blok çözünürlüğü yarıya indirir (28 → 14). ResNet-B'de adım 3×3'tedir; ilk 1×1 adım 1 ile çalışır. 2048 aşama 4'ün çıkışıdır; "1×1 adımı 2" makalenin v1 düzenidir.

**Soru 2: d)** Doğru: ResNet-34'te 3 + 4 + 6 + 3 = 16 blok vardır. B'de yalnız boyut değişen 3 blok (aşama 2, 3, 4'ün ilki) izdüşümlüdür. C'de 16'sı da izdüşümlüdür; ek 16 − 3 = 13. Makale "thirteen" projection shortcuts diye bundan söz eder (§4.1). Kod: B'de 3, C'de 16 izdüşüm.

**Soru 3: a)** Doğru: dal sıfır üretir, kısayol *x*'i taşır; toplam *x*'tir. ReLU, negatif olmayan *x*'i değiştirmez. Çıkış sıfır değildir, çünkü kısayol vardır. Kodun 6. bölümü 12 blokta max |*y* − *x*| = 0 ölçer.

**Soru 4: c)** Doğru: havuzlama önce çözünürlüğü yarıya indirir; 1×1 evrişim adım 1 ile o yarı çözünürlükte çalışır. Çıkış konumu sayısı v1 ile aynıdır; MAC değişmez. Havuzlama MAC değil, yalnız toplama yapar. Kodda B → D farkı tamamen kökten gelir (239 640 576).

**Soru 5: b)** Doğru: *P*(32, 4) = 70 144 ≈ 69 632 = *P*(1, 64). Gruplu 3×3'ün maliyeti 9(*Cd*)²/*C* olduğundan genişlik *Cd* = 128'e çıkabilir. Derinlik ve kısayollar aynıdır. ImageNet top-1 hata 23,9 → 22,2 (ResNeXt, Tablo 3).

### Konu 3: MobileNet ve EfficientNet: verimli CNN'ler

#### Önce hatırla

**Soru 1.** Standart *k*×*k* evrişim her çıkış konumunda *C*ᵢₙ*C*ₒᵤₜ*k*² MAC yapar. Derinlik adımı *C*ᵢₙ*k*², noktasal (pointwise) adım *C*ᵢₙ*C*ₒᵤₜ yapar. Oran (*C*ᵢₙ*k*² + *C*ᵢₙ*C*ₒᵤₜ)/(*C*ᵢₙ*C*ₒᵤₜ*k*²) = 1/*C*ₒᵤₜ + 1/*k*². *k* = 3, *C*ₒᵤₜ = 128 için yaklaşık 0,119: sekiz kattan fazla kazanç.

**Soru 2.** Düzen 1×1 → 3×3 → 1×1'dir. İlk 1×1 kanalı daraltır (ör. 256 → 64), 3×3 dar uzayda çalışır, son 1×1 kanalı geri genişletir (64 → 256). Kısayol *geniş* uçları (256 kanal) birleştirir. Bu derste düzen tersine döner.

**Soru 3.** Süreyi yalnız aritmetik belirlemez. Her katman girdisini okur ve çıktısını belleğe yazar. MAC başına okunan bayt çoksa işlemci veri bekler. Ders 5.1, Konu 2'de CPU'da derinlik evrişimi, MAC oranından çok daha yavaş çıktı. Bu derste aynı olguyu GPU'da ve bütün modellerde ölçeceğiz.

#### Kendini sına

**Soru 1: c)** Doğru: *hwd*′*t*(*d*′ + *k*² + *d*′′) = 784·40·6·(40 + 9 + 40) = 784·240·89 = 16 746 240. Parçalar: genişletme 784·40·240 = 7 526 400, derinlik 784·240·9 = 1 693 440, izdüşüm 7 526 400. Son seçenek derinlik terimini atlar: 15 052 800.

**Soru 2: b)** Doğru: *n* boyutlu bilgi dar bir uzayda tutulur; ReLU'dan sonra en az *n* pozitif koordinat kalmazsa farklı girdiler aynı çıktıya düşer. Olasılık `2^(−m)Σ_(j<n)C(m, j)` dar uzayda yüksektir. Makalenin ablasyonu (§6.4) doğrusal darboğazın birkaç puan iyi olduğunu gösterir. ReLU'nun hesap maliyeti önemsizdir; bu yüzden ilk seçenek yanlıştır.

**Soru 3: a)** Doğru: −1·ReLU6(2)/6 = −2/6 = −0,333. −0,269 swish(−1)'dir. 0, *x* ≤ −3 bölgesi içindir. −0,375 h-swish'in en küçük değeridir; *x* = −1,5'te alınır.

**Soru 4: d)** Doğru: `FLOPS ∝ dw^2 r^2 = (αβ^2 γ^2)^ϕ = 1,92027^2 = 3,687`. Kısıt "≈ 2" olduğu için tam 4 değildir. *αβγ*'nın karesi genişlik ve çözünürlüğün karesel etkisini yanlış ele alır. Gerçek ağda yuvarlama bunu 4,69'a çıkarır (kodun 4. bölümü).

**Soru 5: c)** Doğru: batch 1'de GPU'nun hesap birimleri boştur; süre çoğunlukla katman sayısı × çekirdek başlatma ve bellek okuma-yazma ile belirlenir. Derinlik evrişiminin yoğunluğu *k*²/4 FLOP/bayttır. Parametre MobileNetV3'te 4,7 kat azdır. Sayaç derinlik evrişimini doğru sayar (kodun 1. bölümü). h-swish GPU'da çalışır.

### Konu 4: ConvNeXt: CNN'i yeniden tasarlamak

#### Önce hatırla

**Soru 1.** Standart evrişim: *k*²*C*². Her çıkış kanalı bütün girdi kanallarını görür. Derinlik ayrık evrişim: *k*²*C*. Her kanal yalnız kendi süzgeciyle evrişir; kanallar karışmaz. Oran 1/*C*'dir. Bu derste 7×7 derinlik ayrık evrişim 49*C* ağırlıkla geniş bir alıcı alan alır.

**Soru 2.** 256·64 + 9·64·64 + 64·256 = 16 384 + 36 864 + 16 384 = 69 632. Bloğun girdisi ve çıktısı geniş (256), ortası dar (64). Bu derste ters darboğaz bu düzeni çevirir: ince-geniş-ince.

**Soru 3.** Genişleme (tipik 6) derinlik ayrık evrişimin çok kanalda çalışmasını sağlar; artık bağlantı ince uçlar arasındadır. Son katman doğrusal darboğazdır: düşük boyutlu temsilde ReLU bilgi siler. ConvNeXt de bloğu ince-geniş-ince kurar ve aktivasyon sayısını bire indirir.

#### Kendini sına

**Soru 1: c)** Doğru: 8·192² + 58·192 = 294 912 + 11 136 = 306 048. 294 912 sapmaları, LN'yi, 7×7 katmanı ve *γ*'yı atlar. 304 320, 8*C*² + 49*C*'dir; 9C'lik sapma, LN ve *γ* eksiktir. 1 201 920, 3. aşamanın blok değeridir.

**Soru 2: b)** Doğru: permütasyon kanalları son eksene getirir; LN her (*n*, *h*, *w*) için *C* sayıyı normalleştirir; geri permütasyon düzeni onarır (*P*⁻¹∘LN∘*P*). GroupNorm(1, C) ve LayerNorm([C,H,W]) istatistiği bütün *C*·*H*·*W* sayıdan alır. BatchNorm kanal başına batch ve uzay üzerinden alır.

**Soru 3: d)** Doğru: aşama başındaki blokta adım 2 artık ilk katmandadır (derinlik ayrık). Genişletme 1×1'i 4*HW* yerine *HW* konumda çalışır: 8*C*²*HW* → 2*C*²*HW*. Üç aşamada 0,52 G eder. Derinlik ayrık katmanın 4*C* yerine *C* kanalda çalışması yalnız 0,06 G'dir. Çekirdek bu adımda hâlâ 3×3'tür. Kısayollar ters darboğaz adımında ucuzlamıştı.

**Soru 4: a)** Doğru: *x*ₗ₊₁ = *x* + *γ*⊙*F*(*x*) ≈ *x*. Jacobian *I* + diag(*γ*)∂*F*/∂*x* ≈ *I*. Gradyan artık yoldan tam akar; kaybolmaz. Çıktı sıfır değil, girdinin kendisidir (kodda göreli fark 2×10⁻⁷). Rastgelelik ve normalleştirme yoktur; *γ* kanal başına öğrenilen bir ölçektir.

**Soru 5: c)** Doğru: *N*ᵢ = 2. *X*ᵢ′ = *γX*ᵢ*N*ᵢ + *β* + *X*ᵢ = 2*X*ᵢ + *X*ᵢ = 3*X*ᵢ. Artık terim +*X*ᵢ unutulursa 2 bulunur. GRN yalnız *γ* = *β* = 0 iken özdeşliktir.

## Ders özeti

- VGG yalnız 3×3 çekirdek kullanır; parametrelerin çoğu tam bağlı katmandadır, küresel ortalama havuzlama bu yükü kaldırır. Derinleştikçe eğitim hatasının artması (degradation) artık bağlantıyı gerektirir.
- ResNet kök, dört aşama ve aşama başında adım 2 ile kanal ikiye katlamadan oluşur; darboğaz blok 1×1-3×3-1×1 düzenindedir. ResNeXt gruplu evrişimle kardinalite ekler. Doğruluk kazancının bir kısmı mimariden değil, modern eğitim reçetesinden gelir.
- MobileNetV2 ters artık blok ve doğrusal darboğaz kullanır; EfficientNet bileşik ölçeklemede α·β²·γ² ≈ 2 kısıtını koyar. Derinlik ayrık evrişim GPU'da düşük aritmetik yoğunluklu olduğundan MAC sayısı gecikmeyi tek başına vermez.
- ConvNeXt, ResNet-50'yi 3:3:9:3 aşama oranı, 4×4 adım 4 patchify kök, 7×7 derinlik ayrık evrişim, GELU ve LayerNorm ile yeniden tasarlar. ConvNeXt V2 küresel yanıt normalizasyonu (GRN) ekler.

## Gezinme

- Önceki ders: Derin Öğrenme 5.1 — Evrişim katmanı (yakında)
- Sonraki ders: Derin Öğrenme 5.3 — Görü transformer'ları ve yorumlama (yakında)
- Aşama dizini: [Derin Öğrenme 5 — Modern bilgisayarlı görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-5/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/) — Konu 1: §10.5.1 görüntü sınıflandırma: ImageNet sayıları, AlexNet (Şekil 10.16), VGG (Şekil 10.17), top-1/top-5 sonuçları; Böl. 10 Notlar: LeNet, ILSVRC, AlexNet'te gruplu evrişim; §11.1.1 sıralı işlemenin sınırları (derinlik bozulması); Böl. 11 Notlar: BatchNorm'un VGG'de kayıp yüzeyine etkisi. Problem 10.16-10.18. Konu 2: §11.1.1 (sıralı işlemenin sınırı, parçalanmış gradyan), §11.4.1 (BN'li artık ağda varyansın doğrusal büyümesi ve etkin derinlik), §11.5.1 (ResNet ve darboğaz blok, Şekil 11.7–11.8). Konu 3: Böl. 10 notları: derinlik evrişimi ve SE; Böl. 12 notları: SE'nin dikkatle ilişkisi. Konu 4: , Böl. 10 Notlar: derinlik ayrık ve gruplu evrişim (PDF s. 195); Böl. 11 Notlar ve Şekil 11.14: normalizasyon şemaları, LayerNorm/GroupNorm (PDF s. 217-218).

Kaynak 2: [Dive into Deep Learning](https://d2l.ai/) — Konu 1: §6.6 LeNet (Tablo 6.1 parametre ve MAC); §7.1 AlexNet (Tablo 7.1, Denklem 7.1 hesap bütçesi); §7.2.1 VGG blokları ve 3×3 yığını; §7.2.2 NiN ve küresel ortalama havuzlama; §7.3 BatchNorm; §7.4 artık ağlar ve bozulma sorunu. Konu 2: §7.4.1 (iç içe fonksiyon sınıfları), §7.4.4 (ResNet-18 kökü, aşamaları, başlığı), §7.4.5.1 (ResNeXt, gruplu evrişimin maliyeti ve duvar saati), §7.6 ve Tablo 7.4 (2015 ve 2022 reçeteleri; ResNet-50 %76,1 → %80,4). Konu 3: §7.5 "Efficient Convnets": 7.5.1 derinlik ayrık ağlar, Denklem 7.6, MobileNet, ters darboğaz ve GPU zaman ölçümü; 7.5.2 bileşik ölçekleme, mimari arama (EfficientNetV2) ve SE kapıları.

Kaynak 3: [Deep Residual Learning for Image Recognition (He ve ark., 2015)](https://arxiv.org/abs/1512.03385) — Konu 1: §1 ve Şekil 1: bozulma sorunu ve yapı argümanı; §4.1: Tablo 2 (düz-18/34), Tablo 3 (VGG-16 tek model), BN ile gradyan normu, dipnot 3. Konu 2: §1 (artık öğrenme fikri), §3.1–3.2 Denklem 1 ve 2 (özdeşlik ve izdüşüm kısayolu, ReLU'nun toplamadan sonra yeri), §3.3 (düz ağın iki kuralı, A ve B seçenekleri, 3,6 milyar FLOP = çarpma-toplama), §3.4 (BN yerleşimi, eğitim reçetesi), §4.1 Tablo 1 (katman tablosu ve FLOP), Tablo 2 ve Şekil 4 (düz-18/34 ile ResNet-18/34), Tablo 3 (A/B/C), Şekil 5 ve "Deeper Bottleneck Architectures" (darboğaz blok), dipnot 3; §4.2 (CIFAR ağları).

Kaynak 4:  — Konu 1: LeCun, Bottou, Bengio, Haffner (1998), "Gradient-Based Learning Applied to Document Recognition" — LeNet-5, C3 bağlantı tablosu, RBF çıkış. Metin indirilmedi; sayfa numarası verilmez.

Kaynak 5:  — Konu 1: Krizhevsky, Sutskever, Hinton (2012), "ImageNet Classification with Deep Convolutional Neural Networks" — ReLU, iki GPU, LRN, örtüşen havuzlama, veri artırma, dropout, öğrenme ayrıntıları. Metin indirilmedi; sayfa numarası verilmez.

Kaynak 6:  — Konu 1: Simonyan, Zisserman (2014), "Very Deep Convolutional Networks for Large-Scale Image Recognition" — A-E yapılandırma tablosu, 3×3 yığını gerekçesi, sığ ağdan başlatma. Metin indirilmedi; sayfa numarası verilmez.

Kaynak 7: [Bag of Tricks for Image Classification with Convolutional Neural Networks (He ve ark., 2019)](https://arxiv.org/abs/1812.01187) — Konu 2: §3.1 "Zero *γ*" ve "No bias decay", Tablo 4 (her sezgisel yöntemin etkisi), §4.1 (ResNet düzeni, A ve B yolları), §4.2 Şekil 2 (ResNet-B, C, D), §4.3 Tablo 5 (parametre, FLOP, doğruluk).

Kaynak 8: [Aggregated Residual Transformations for Deep Neural Networks, ResNeXt (Xie ve ark., 2017)](https://arxiv.org/abs/1611.05431) — Konu 2: §3.1 (şablon ve iki kural), Tablo 1, §3.2 Denklem 1, §3.3 Denklem 2–3 ve Şekil 3 (üç eşdeğer biçim), Şekil 4 (derinlik 2), §3.4 Denklem 4 ve Tablo 2, §4 (uygulama: adım 3×3'te, B kısayolu), §5.1 Tablo 3 ve 4, §5.3 Tablo 7 (Wide ResNet ile CIFAR karşılaştırması).

Kaynak 9: [MobileNetV2: Inverted Residuals and Linear Bottlenecks (Sandler ve ark., 2018)](https://arxiv.org/abs/1801.04381) — Konu 3: §3.1 Denklem 1 (derinlik ayrık maliyet ve dipnot 1), §3.2 doğrusal darboğaz ve Şekil 1, §3.3 ters artık ve MAC formülü, §3.4 bilgi akışı yorumu, §4 Tablo 1–2 (ReLU6, *t* = 6, genişlik çarpanı), §5.1 bellek, §6.4 ablasyon, Ek A Lemma 1–2 ve Teorem 1.

Kaynak 10: [Searching for MobileNetV3 (Howard ve ark., 2019)](https://arxiv.org/abs/1905.02244) — Konu 3: §3 Şekil 3–4 (SE'nin yerleşimi), §4 NAS ve NetAdapt, §5.1 pahalı katmanların yeniden tasarımı, §5.2 h-sigmoid ve h-swish, §5.3 büyük SE (1/4), Tablo 1 ve Tablo 3.

Kaynak 11: [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks (Tan ve Le, 2019)](https://arxiv.org/abs/1905.11946) — Konu 3: §3.1 Denklem 1–2, §3.2–3.3 gözlemler ve Denklem 3, dipnot 3 (yuvarlama), §4 Tablo 1 (B0) ve iki adımlı arama, Tablo 2 ve Tablo 4.

Kaynak 12: [Liu ve ark. — A ConvNet for the 2020s (ConvNeXt), arXiv 2201.03545v2](https://arxiv.org/abs/2201.03545) — Konu 4: . §2 yol haritası (Şekil 2); §2.1 eğitim teknikleri; §2.2 aşama oranı ve patchify kök; §2.3 ResNeXt-leştirme; §2.4 ters darboğaz (Şekil 3); §2.5 büyük çekirdek; §2.6 mikro tasarım (Şekil 4); §3 boylar ve ayarlar (layer scale 10⁻⁶); §3.3 izotropik ConvNeXt (Tablo 2); §4 COCO ve ADE20K (Tablo 3, 4) ve verim notu; Ek A.1 Tablo 5 (reçete); Tablo 9 (mimari, 28,6 M, 4,5 G); Tablo 10 (adım adım sonuçlar); Tablo 12 (A100 verimi); Ek F sınırlar.

Kaynak 13: [Zhang ve ark. — Dive into Deep Learning](https://d2l.ai) — Konu 4: , §7.7 "ConvNeXt: Modernizing a ResNet Step by Step" (PDF s. 554-555; Tablo 7.6 yol haritası; "GFLOPs" = çarpma-toplama notu).

Kaynak 14:  — Konu 4: `timm` 1.0.31 kaynak kodu: `timm/layers/grn.py` (`GlobalResponseNorm`), `timm/layers/norm.py` (`LayerNorm2d`), `timm/models/convnext.py` (`ConvNeXtBlock`). GRN formülü bu koddan doğrulandı; ConvNeXt V2 makalesi kaynak notunda yoktur.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
