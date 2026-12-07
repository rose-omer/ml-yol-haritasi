# Derin Öğrenme 5.1 — Evrişim katmanı: evrişim işlemi, alıcı alan, havuzlama ve geri geçiş

Derin Öğrenme Türkçe · Aşama 5 · Ders 5.1 · Okuma süresi: yaklaşık 165 dk

**Bu dersin sonunda:**

- Derin öğrenmedeki evrişimin çapraz korelasyon olduğunu söyler, çok kanallı ağırlık tensörünün şeklini (*C*out, *C*in, *k*, *k*) yazar, çıkış boyutu formülünü türetir; parametre ve MAC sayısını hesaplar, 1×1 evrişimi ve im2col'u açıklarsın.
- Alıcı alanın katman katman yinelemesini türetir, etkin alıcı alanı yorumlar, öteleme eşdeğişirliği ile değişmezliğini ispatla ayırır; gruplu ve derinlik ayrık evrişimin maliyet oranını çıkarırsın.
- Evrişimin ∂*L*/∂*W* ve ∂*L*/∂*X* türetmesini yapar, adımlı evrişim, dolgu, im2col ve havuzlamanın geri geçişini kurar, transpoze evrişimi girdi gradyanı olarak tanırsın.
- NumPy ile döngülü evrişimi, im2col evrişimini, `Conv2d` ve `MaxPool2d` ileri ve geri geçişini yazar, sonuçları `torch` ile sayısal olarak karşılaştırırsın.

## Bu derste

- Konu 1: Evrişim işlemi: dolgu, adım, genişletme
- Konu 2: Alıcı alan, havuzlama ve derinlik ayrık evrişim
- Konu 3: Evrişim ve havuzlamanın geri geçişi

## Konu 1: Evrişim işlemi: dolgu, adım, genişletme

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Aşama 3, Ders 0001](../../asama-3/lessons/0001-noron-ve-dogrusal-katman.html)): *D*ᵢₙ = 512, *D*ₒᵤₜ = 256 olan doğrusal katmanda (layer) kaç parametre vardır? *Y* = *XW*ᵀ + *b* yazımında *W*'nin şekli nedir?

**Soru 2.** Soru 2 ([Aşama 3, Ders 0006](../../asama-3/lessons/0006-matris-biciminde-geri-yayilim.html)): Batch boyu *B* = 32 iken bu katmanın ileri geçişi kaç çarpma-toplama yapar?

**Soru 3.** Soru 3 ([Aşama 4, Ders 0005](../../asama-4/lessons/0005-konvolusyon-ve-goruntu-filtreleme.html)): Çapraz korelasyon ile konvolüsyon arasındaki fark nedir? Görüntünün kenarında pencere dışarı taşarsa ne yapılır?

### Neden gerekli

**Aşama 4'ü atladıysan tek paragraf:** Sabit çekirdekli filtre (fixed-kernel filter) küçük bir sayı tablosudur (ör. 3×3 Gauss ya da Sobel). Görüntü üzerinde kaydırılır; her konumda pencere ile çekirdek eleman eleman çarpılıp toplanır. Çevirmeden kaydırmaya çapraz korelasyon (cross-correlation), çekirdeği 180° çevirip kaydırmaya konvolüsyon (convolution) denir. Pencere görüntü dışına taştığında bir sınır işleme (boundary handling) kuralı gerekir: sıfır, yansıtma ya da tekrar. Aşama 4'te çekirdeği biz seçtik. Bu derste çekirdeği veriden öğreniyoruz.

224×224 RGB bir görüntüde 3·224·224 = 150 528 sayı vardır. Aynı boyda bir gizli katmana tam bağlı katman (fully connected layer) koyarsan 150 528² ≈ 2,3×10¹⁰ ağırlık gerekir. Bu hem belleğe sığmaz hem de veriden öğrenilemez. Görüntünün iki özelliği bu israfı önler:

- **Yerellik:** bir pikselin anlamı önce komşularına bağlıdır. Her çıktı yalnız küçük bir pencereye bakabilir.
- **Konumdan bağımsızlık:** kenar sol üstte de sağ altta da kenardır. Aynı ağırlıklar her konumda kullanılabilir (ağırlık paylaşımı, weight sharing).

Evrişim katmanı (convolutional layer) bu iki fikrin tam karşılığıdır. ResNet, ConvNeXt, YOLO, U-Net ve ViT'nin "patchify" girişi bu işlemin değişkenleridir. Bu derste katmanın dört ayarını öğreniyoruz: kanal sayıları, dolgu (padding), adım (stride) ve genişletme (dilation). Her mimari dersinde bu ayarlarla şekil ve maliyet hesabı yapacağız.

### Sezgi

Çekirdeği girdinin üzerine koy. Üst üste gelen sayıları çarp, topla. Sonucu çıktıya yaz. Çekirdeği *s* piksel kaydır, tekrarla. Girdinin kenarına *p* piksellik çerçeve eklersen (dolgu), çekirdek kenar piksellerinin de üstüne oturabilir.

![Dolgulu 7x7 girdi üzerinde adım 2 ile kayan 3x3 pencere](gorsel/k1-sek-01.png)

*Şekil 1. Elle örneğin geometrisi. Sarı hücreler sıfır dolgudur (*p* = 1). Mavi çerçeve `Y_(0,0)`'ın, yeşil kesikli çerçeve `Y_(0,1)`'in penceresidir; adım 2 olduğu için pencere 2 sütun kayar ve iki pencere bir sütunu paylaşır. Çekirdek her konumda aynıdır (ağırlık paylaşımı).*

Gerçek ağda girdi çok kanallıdır (RGB'de 3, ara katmanda 64, 256…). O zaman çekirdek de bütün kanalları kapsayan bir küptür: *C*ᵢₙ×*k*×*k*. Bir küp bir çıkış kanalı üretir. *C*ₒᵤₜ tane küp *C*ₒᵤₜ çıkış kanalı üretir. Her küpün kendi tek sapması vardır.

![Çok kanallı evrişim: her çıkış kanalı için bir C_in×k×k çekirdek ve bir sapma](gorsel/k1-sek-02.png)

*Şekil 2. Çok kanallı evrişim. Her çıkış kanalı *o* için bir *C*ᵢₙ×*k*×*k* küp *K*ₒ ve tek bir sapma *b*ₒ vardır. Küp bütün girdi kanallarını birlikte toplar. Küpler yan yana konunca ağırlık tensörü (*C*ₒᵤₜ, *C*ᵢₙ, *k*, *k*) olur.*

Genişletme çekirdeğin ağırlıklarını aralıklı yerleştirir: aynı 9 ağırlık daha geniş bir alana bakar. Çıktının boyu üç ayarın ortak sonucudur; matematik bölümünde bunu tek formülle türetiyoruz.

### Matematik: adım adım

#### 0. Gösterim

- Girdi `X ∈ ℝ^(B×C_in×H×W)`: batch, kanal, yükseklik, genişlik (PyTorch'un NCHW sırası).
- Ağırlık tensörü (çekirdek) `K ∈ ℝ^(C_(out)× C_(in)× k× k)`. PyTorch'ta `conv.weight`. Genişlik *W* ile karışmasın diye ağırlığa bu derste *K* diyoruz.
- Sapma `b ∈ ℝ^(C_out)`. Dolgu *p*, adım *s*, genişletme *d*; hepsi tam sayı, *p* ≥ 0, *s* ≥ 1, *d* ≥ 1.
- İndisler 0'dan başlar (PyTorch ve NumPy gibi). ⌊·⌋ aşağı yuvarlama, ⌈·⌉ yukarı yuvarlamadır.
- Yükseklik ve genişlik için ayarlar ayrı olabilir; formüller her eksene ayrı uygulanır. Yazıyı kısa tutmak için kare çekirdek ve aynı ayar varsayıyoruz.

#### 1. Derin öğrenmedeki "evrişim" çapraz korelasyondur

Tek kanal, dolgu yok, adım 1. Derin öğrenme kitaplıklarının hesapladığı işlem:

![Formül: Y_{i,j} = \sum_{u=0}^{k-1}\sum_{v=0}^{k-1} K_{u,v}\,X_{i+u,\,j+v}](gorsel/k1-form-01.png)

Bu, D2L §6.2.1 denklem (6.8) ve UDL §10.2.1 denklem (10.3)'ün 2B biçimidir (UDL denk. 10.6). Matematiksel konvolüsyon ise (D2L denk. 6.5):

![Formül: (X * K)_{i,j} = \sum_{a}\sum_{b} X_{a,b}\,K_{i-a,\,j-b}](gorsel/k1-form-02.png)

**İddia:** çapraz korelasyon, çevrilmiş çekirdekle konvolüsyondur. **İspat** (indis tanım kümesi dışında *K* = 0 kabul edilir):

![Türetme kartı: 1. Derin öğrenmedeki "evrişim" çapraz korelasyondur](gorsel/k1-tur-01.png)

*Türetme kartı: Derin öğrenmedeki "evrişim" çapraz korelasyondur (adımlar numaralı).*

UDL bunu §10.2.1'in 1. dipnotunda açıkça söyler: makine öğrenmesindeki tanım "aslında" çapraz korelasyondur, ama gelenek böyledir. **Neden önemsiz:** *K* öğrenilir. Ağ konvolüsyonla eğitilseydi, öğrenilen çekirdek bizim çekirdeğimizin çevrilmiş hâli olurdu. İki yolun temsil edebildiği fonksiyon kümesi aynıdır. **Ne zaman önemli:** dışarıdan hazır bir çekirdek yüklediğinde (Sobel gibi simetrik olmayan bir çekirdek) ya da sonucu `scipy.signal.convolve2d` ile karşılaştırdığında. Kodun 2. bölümü farkı gösterir: `convolve2d` ile en büyük fark 5,0; çevrilmiş çekirdekle 0,0.

> **Sonuç: adlandırma.** PyTorch `conv2d` = çapraz korelasyon = çevrilmiş çekirdekle matematiksel konvolüsyon. Bu derste "evrişim" derken kitaplığın işlemini kastediyoruz.

#### 2. Çok kanallı evrişim ve ağırlık tensörünün şekli

Girdi *C*ᵢₙ kanallıysa her çıkış kanalı bütün girdi kanallarının toplamıdır (D2L denk. 6.17-6.18; UDL §10.2.5 ve §10.3). Dolgu, adım ve genişletmeyi de katarak bütün katmanın tanımı:

![Formül: Y_{n,o,i,j} = b_o + \sum_{c=0}^{C_{in}-1}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} K_{o,c,u,v}\;\tilde X_{n,c,\;is+ud,\;js+vd}](gorsel/k1-form-03.png)

Burada *X̃* dolgulu girdidir: `X̃_(n,c,r,q) = X_(n,c,r−p,q−p)` eğer 0 ≤ *r* − *p* < *H* ve 0 ≤ *q* − *p* < *W*; aksi hâlde dolgu kuralının verdiği değer (sıfır dolguda 0). İndislerin anlamı:

- *n*: batch elemanı. Her örnek ayrı işlenir; ağırlık örnekler arasında paylaşılır.
- *o*: çıkış kanalı. Her *o* için ayrı bir `K_o ∈ ℝ^(C_in×k×k)` küpü vardır.
- *c*: girdi kanalı. Toplamın içindedir: girdi kanalları birbirine karışır.
- *u*, *v*: çekirdek içi konum. *is* pencerenin başlangıcı (adım), *ud* ağırlıklar arası aralık (genişletme).

Bundan iki sonuç çıkar:

![Türetme kartı: 2. Çok kanallı evrişim ve ağırlık tensörünün şekli](gorsel/k1-tur-02.png)

*Türetme kartı: Çok kanallı evrişim ve ağırlık tensörünün şekli (adımlar numaralı, sonuç kutusu en altta).*

#### 3. Dolgu: "valid", "same" ve `padding_mode`

Dolgusuz (*p* = 0) *k*×*k* evrişim her eksende *k* − 1 piksel kaybettirir (D2L denk. 6.9). Ayrıca kenar pikselleri az pencereye girer: köşe pikseli tek pencereye, iç piksel *k*² pencereye girer (D2L §6.3.1.1). İki yaklaşım vardır (UDL §10.2.2):

- **"valid" dolgu:** *p* = 0. Yalnız çekirdeğin tamamen sığdığı konumlar hesaplanır. Kenara uydurma bilgi eklenmez; ama çıktı küçülür.
- **"same" dolgu:** *s* = 1 iken *H*ₒᵤₜ = *H* olacak kadar dolgu. Aşağıdaki formülde *s* = 1 koy: *H* + 2*p* − *d*(*k* − 1) − 1 + 1 = *H* olmalı, yani toplam dolgu 2*p* = *d*(*k* − 1).

**"same" dolgunun tek sayı koşulu.** *d*(*k* − 1) çiftse her yana *p* = *d*(*k* − 1)/2 eklenir. Tek *k*'de (*k* − 1 çift) bu her zaman tam sayıdır: *k* = 3, *d* = 1 için *p* = 1; *k* = 3, *d* = 2 için *p* = 2. Çift *k* ve tek *d*'de toplam dolgu tektir; iki yana eşit bölünemez. PyTorch `padding="same"` bu durumda sola/üste ⌊*d*(*k* − 1)/2⌋, sağa/alta kalanı koyar. Kodun 4. bölümü bunu doğrular: *k* = 4, *d* = 1 için sol/üst 1, sağ/alt 2.

**PyTorch'ta "same" ve adım.** `padding="same"` yalnız *s* = 1'de geçerlidir. *s* = 2 ile çağrı `RuntimeError` verir (kod, 4. bölüm). Adımlı katmanda sayı olarak *p* yazılır.

**Dolgu değeri: `padding_mode`.** `nn.Conv2d` dört kip kabul eder (D2L §6.3.1.3; UDL §10.2.2):

![Tablo](gorsel/k1-tab-01.png)

`torch.nn.functional.conv2d` yalnız sıfır dolgu yapar. Başka kip için önce `F.pad(x, ..., mode=...)` çağrılır; `nn.Conv2d` bunu içeride kendisi yapar. Sıfır dolgu sabit bir görüntüde kenarı karartır: birler görüntüsü ve birler çekirdeğiyle iç değer 9, kenar 6, köşe 4 çıkar (kod, 4. bölüm; D2L §6.3.1.3 ile aynı sonuç). `replicate` ve `reflect` sabit görüntüyü sabit bırakır. Sınıflandırma ağlarında sıfır dolgu standarttır; görüntü üreten ve onaran ağlarda `reflect` sık seçilir (D2L §6.3.1.3).

> **Sonuç: dolgu.** "valid": *p* = 0. "same" (*s* = 1): toplam dolgu *d*(*k* − 1); tek *k*'de her yana *d*(*k* − 1)/2. Dolgu değeri `padding_mode` ile seçilir; varsayılan sıfırdır.

#### 4. Adım: örnek seyreltme

Adım *s*, pencerenin bir çıktıdan ötekine kaç piksel kaydığıdır (UDL §10.2.3; D2L §6.3.2). **İddia:** *s* adımlı evrişimin çıktısı, aynı *p* ve *d* ile *s* = 1 evrişiminin her *s*'inci satır ve sütunudur:

![Formül: Y^{(s)}_{n,o,i,j} = Y^{(1)}_{n,o,\;is,\;js}](gorsel/k1-form-04.png)

**İspat.** Tanımda `Y_(n,o,i,j)^((s))`, *X̃*'i *is* + *ud*, *js* + *vd* konumlarında okur. `Y_(n,o,i′,j′)^((1))` ise *i*′ + *ud*, *j*′ + *vd* konumlarında okur. *i*′ = *is*, *j*′ = *js* koyunca iki toplam terim terim aynıdır. `∎`

Bu yüzden adım bir örnek seyreltmedir (downsampling): hesaplanıp atılacak çıktıları hiç hesaplamaz. MAC sayısı yaklaşık *s*² kat düşer. Kodun 3. bölümü *s* = 2 ve *s* = 3 için farkı 2,7×10⁻¹⁵ bulur. (Seyreltmenin örtüşme, aliasing, yaratması Ders 0002'nin konusudur.)

**"same" dolgu ile adım.** 2*p* = *k* − 1 ve *d* = 1 iken aşağıdaki formül *H*ₒᵤₜ = ⌊(*H* − 1)/*s*⌋ + 1 = ⌈*H*/*s*⌉ verir (D2L §6.3.2.1). Son eşitliğin ispatı: *H* = *ms* − *t*, *m* tam sayı ve 0 ≤ *t* ≤ *s* − 1 yaz. O zaman ⌈*H*/*s*⌉ = *m*. Ayrıca (*H* − 1)/*s* = *m* − (*t* + 1)/*s* ve 1 ≤ *t* + 1 ≤ *s* olduğundan ⌊(*H* − 1)/*s*⌋ = *m* − 1. Bir eklersen *m*. `∎` Örnek: *H* = 56, 3×3, *p* = 1, *s* = 2 → 28. *H* = 7 → 4.

#### 5. Genişletme ve etkin çekirdek boyu

Genişletilmiş (dilated, "à trous") evrişimde ağırlıklar *d* piksel arayla yerleştirilir (UDL §10.2.3; D2L §6.3.3). UDL'nin tanımı: genişletme oranı, ağırlıklar arasına konan sıfır sayısının bir fazlasıdır. Çekirdek ağırlıkları *u* = 0, 1, …, *k* − 1 için *ud* konumlarına oturur.

![Türetme kartı: 5. Genişletme ve etkin çekirdek boyu](gorsel/k1-tur-03.png)

*Türetme kartı: Genişletme ve etkin çekirdek boyu (adımlar numaralı).*

![Formül: k_{\text{etkin}} = d(k-1) + 1](gorsel/k1-form-05.png)

Bu D2L denklem (6.15)'tir. *k* = 3: *d* = 1 için 3, *d* = 2 için 5, *d* = 4 için 9. Parametre sayısı değişmez (*k*²), MAC sayısı da değişmez: yalnız okunan pikseller aralanır. Kodun 6. bölümünde *d* = 2, *p* = 2 katmanı *d* = 1, *p* = 1 katmanıyla aynı parametre (36 928) ve aynı MAC'i (115 605 504) verir. Çıkış boyu açısından genişletilmiş çekirdek, *k*ₑₜₖᵢₙ boylu yoğun çekirdek gibi davranır.

![Genişletme ve çıkış boyu türetmesi](gorsel/k1-sek-03.png)

*Şekil 3. Solda: 3×3 çekirdeğin *d* = 1 ve *d* = 2'deki dokunuşları (mavi). Sağda: çıkış boyu türetmesinin 1B örneği. Dolgulu uzunluk 9 (sarı uçlar dolgu). Her pencere *is*'den başlar, *d* = 2 arayla 3 piksel okur; son dokunuş 8'i geçemez. *i* = 3 penceresi 6, 8, 10'u okumak isterdi; 10 dışarıdadır.*

#### 6. Çıkış boyu formülü ve türetmesi

**Varsayım:** etkin çekirdek dolgulu girdiye sığar: *d*(*k* − 1) + 1 ≤ *H* + 2*p*. Sığmazsa PyTorch hata verir ("Kernel size can't be greater than actual input size").

![Türetme kartı: 6. Çıkış boyu formülü ve türetmesi](gorsel/k1-tur-04.png)

*Türetme kartı: Çıkış boyu formülü ve türetmesi (adımlar numaralı).*

![Formül: H_{out} = \left\lfloor \frac{H + 2p - d(k-1) - 1}{s} \right\rfloor + 1](gorsel/k1-form-06.png)

Bu PyTorch `Conv2d` belgesindeki formül ve D2L denklem (6.16)'dır. Özel durumlar: *d* = 1 koyunca D2L (6.13); ayrıca *s* = 1 koyunca (6.12): *H* + 2*p* − *k* + 1; ayrıca *p* = 0 koyunca (6.9): *H* − *k* + 1. Genişlik için *W* ile aynı formül.

**Aşağı yuvarlamanın bedeli.** *A* sayısı *s*'ye tam bölünmezse dolgulu girdinin son `A mod s` satırı hiçbir pencerenin son dokunuşu olmaz. O satırlar sessizce atlanabilir. Örnek: *H* = 8, *k* = 3, *p* = 0, *s* = 2: *A* = 5, *H*ₒᵤₜ = 3; son pencere 4-6 satırlarını okur, 7. satır hiç okunmaz.

> **Sonuç: çıkış boyu.** *H*ₒᵤₜ = ⌊(*H* + 2*p* − *d*(*k* − 1) − 1)/*s*⌋ + 1. Etkin çekirdek *d*(*k* − 1) + 1. Kodun 3. bölümü bu formülü 72 (*k*, *p*, *s*, *d*) bileşiminde `F.conv2d` şekliyle karşılaştırır: 0 uyuşmazlık.

#### 7. Parametre sayısı ve MAC sayısı

**Parametre.** Her çıkış kanalı için bir *C*ᵢₙ×*k*×*k* küp ve bir sapma vardır (UDL §10.3; D2L denk. 6.19):

![Formül: P_{\text{conv}} = C_{out}\,C_{in}\,k^2 + C_{out}](gorsel/k1-form-07.png)

Formülde *H*, *W*, *p*, *s*, *d* yoktur. Parametre sayısı görüntü boyundan bağımsızdır; bu ağırlık paylaşımının doğrudan sonucudur.

**MAC.** Bir çarpma-toplama (multiply-accumulate, MAC) bir çarpım ve bir toplamadır. Katmanın tanımındaki iç toplam *C*ᵢₙ*k*² terimlidir: her çıkış elemanı *C*ᵢₙ*k*² MAC ister. Çıkış elemanı sayısı *B* *C*ₒᵤₜ *H*ₒᵤₜ *W*ₒᵤₜ'tir. Çarp (D2L denk. 6.20, batch ile):

![Formül: \text{MAC} = B\;H_{out}\,W_{out}\;C_{out}\,C_{in}\,k^2](gorsel/k1-form-08.png)

Sapma ekleme *B* *C*ₒᵤₜ*H*ₒᵤₜ*W*ₒᵤₜ toplamadır; MAC sayımında genelde ayrı tutulur. **Birim:** FLOP sayan araçlar bir MAC'i 2 FLOP sayar. `torch.utils.flop_counter.FlopCounterMode` da böyledir: kodun 6. bölümünde sayacın FLOP değerinin yarısı formülün MAC değerine altı katmanda birebir eşittir (sapma sayılmaz). Makale ve kitaplıklar "FLOPs" derken bazen MAC'i kastedir; birimi her zaman kontrol et.

**Örnek (ResNet kökü).** *C*ᵢₙ = 3, *C*ₒᵤₜ = 64, *k* = 7, *s* = 2, *p* = 3, *H* = 224. Çıkış: ⌊(224 + 6 − 6 − 1)/2⌋ + 1 = ⌊223/2⌋ + 1 = 112. Parametre: 64·3·49 + 64 = 9 472. MAC: 112²·64·3·49 = 118 013 952. Kodun çıktısı aynı sayıları verir.

**Gözlem.** Kodun tablosunda 64 → 64 kanal 56×56 ile 256 → 256 kanal 14×14 aynı MAC'i (115 605 504) verir. Kanal sayısı *a* katına çıkıp her eksende çözünürlük *a* kat düşünce MAC değişmez: (*aC*)²(*H*/*a*)² = *C*²*H*²; tabloda *a* = 4. CNN'lerin "adım 2'de kanalı ikiye katla" kuralı buradan gelir (Ders 0005).

> **Sonuç: maliyet.** Parametre *C*ₒᵤₜ*C*ᵢₙ*k*² + *C*ₒᵤₜ. MAC *B* *H*ₒᵤₜ*W*ₒᵤₜ *C*ₒᵤₜ*C*ᵢₙ*k*². 1 MAC = 2 FLOP. Genişletme ikisini de değiştirmez; adım MAC'i yaklaşık *s*² kat düşürür.

#### 8. 1×1 evrişim: kanal karıştırma = her pikselde doğrusal katman

*k* = 1, *p* = 0, *s* = 1, *d* = 1 koy. Tanımdaki *u*, *v* toplamı tek terime iner (UDL §10.4.3; D2L §6.4.3):

![Türetme kartı: 8. 1×1 evrişim: kanal karıştırma = her pikselde doğrusal katman](gorsel/k1-tur-05.png)

*Türetme kartı: 1×1 evrişim: kanal karıştırma = her pikselde doğrusal katman (adımlar numaralı).*

Sonuç: 1×1 evrişim uzamsal komşuluğa bakmaz; yalnız kanalları karıştırır. Kanal sayısını ucuza değiştirmek için kullanılır (darboğaz bloğu, Ders 0005; noktasal evrişim, Ders 0002). Bütün görüntü tek matris çarpımıdır: *X*'i (*C*ᵢₙ, *HW*) biçimine aç, *V* ile soldan çarp (D2L §6.4.3). Kodun 5. bölümü `nn.Conv2d(16, 8, 1)` ile `nn.Linear(16, 8)`'i aynı ağırlıkla karşılaştırır: fark 4,4×10⁻¹⁶.

#### 9. Ağırlık paylaşımı: evrişim seyrek ve bağlı bir tam bağlı katmandır

Girdiyi `x = vec(X) ∈ ℝ^(C_inHW)`, çıktıyı `y ∈ ℝ^(C_(out)H_(out)W_(out))` diye düzleştir. Evrişim doğrusaldır; öyleyse bir *A* matrisi için *y* = *Ax* + *b*′ yazılır. UDL §10.2.4 bunu denk. (10.4) ile (10.5)'i karşılaştırarak gösterir: evrişim, ağırlıkların çoğu sıfır, kalanları birbirine eşit olan özel bir tam bağlı katmandır (UDL Şekil 10.4).

![Türetme kartı: 9. Ağırlık paylaşımı: evrişim seyrek ve bağlı bir tam bağlı katmandır](gorsel/k1-tur-06.png)

*Türetme kartı: Ağırlık paylaşımı: evrişim seyrek ve bağlı bir tam bağlı katmandır (adımlar numaralı).*

**Tasarruf.** Aynı girdi ve çıktı boyunda serbest bir tam bağlı katman:

![Formül: P_{\text{FC}} = (C_{in}HW)(C_{out}H_{out}W_{out}) + C_{out}H_{out}W_{out}](gorsel/k1-form-09.png)

Örnek: 3×32×32 → 64×32×32 (3×3, *p* = 1). Evrişim 64·3·9 + 64 = 1 792 parametre. Tam bağlı katman 3072·65 536 + 65 536 = 201 392 128 parametre. Oran yaklaşık 112 384. Kodun 7. bölümü elle örneğin katmanını 9×25 matris olarak kurar: 225 elemandan 33'ü sıfır değildir, *A* vec(*X*) sonucu elle örnekle birebir aynıdır. UDL §10.2'nin yorumu: evrişim, tam bağlı katmanın çözümlerinin çoğuna sonsuz ceza koyan bir düzenlileştiricidir.

#### 10. im2col: evrişimi matris çarpımına çevirmek

Döngülü evrişim her çıktı için küçük bir toplam yapar; bu yavaştır. im2col ("image to columns") her pencereyi bir sütuna açar ve bütün katmanı tek matris çarpımına çevirir (D2L §6.2.3).

![Türetme kartı: 10. im2col: evrişimi matris çarpımına çevirmek](gorsel/k1-tur-07.png)

*Türetme kartı: im2col: evrişimi matris çarpımına çevirmek (adımlar numaralı).*

![im2col: pencereleri sütunlara açıp tek matris çarpımı](gorsel/k1-sek-04.png)

*Şekil 4. im2col. Her pencere (mavi kare) *C*ᵢₙ*k*² uzunluğunda bir sütun olur. Ağırlık tensörü *C*ₒᵤₜ×*C*ᵢₙ*k*² matrisine açılır. Tek matris çarpımı bütün çıktıyı verir.*

**Bellek maliyeti.** Girdi *C*ᵢₙ*HW* eleman, Col *C*ᵢₙ*k*²*H*ₒᵤₜ*W*ₒᵤₜ eleman. Oran:

![Formül: \frac{|\mathrm{Col}|}{|X|} = \frac{k^2\,H_{out}W_{out}}{HW} \approx \frac{k^2}{s^2} \quad (\text{"same" dolgu, } H_{out} \approx H/s)](gorsel/k1-form-10.png)

Sebep: her iç piksel, kendisini içeren her pencerede bir kez kopyalanır; *s* = 1'de bu *k*² penceredir (D2L §6.2.3). MAC sayısı değişmez; im2col hesabı azaltmaz, yalnız biçimini değiştirir. Kazanç, büyük matris çarpımının (GEMM) önbelleği ve vektör birimlerini çok iyi kullanmasıdır. Bedel ek bellektir: kodun 8. bölümünde 8×64×56×56 float32 girdi 6,1 MiB, 7×7 çekirdek için Col 300,1 MiB (49 kat). Bu yüzden kitaplıklar birkaç algoritma arasından seçer; im2col bunlardan biridir (D2L §6.2.3).

> **Sonuç: im2col.** *Y*ₙ = *K*ₘₐₜ Colₙ + *b*. *K*ₘₐₜ: *C*ₒᵤₜ×*C*ᵢₙ*k*²; Col: *C*ᵢₙ*k*²×*H*ₒᵤₜ*W*ₒᵤₜ. Ek bellek yaklaşık *k*²/*s*² kat.

### Elle örnek

Tek kanal, 5×5 girdi, 3×3 çekirdek, *p* = 1, *s* = 2, *d* = 1, sapma 0:

![Formül: X = \begin{pmatrix}1&2&0&1&3\\0&1&2&3&1\\2&1&0&1&2\\1&3&1&0&1\\0&2&1&2&1\end{pmatrix}, \qquad K = \begin{pmatrix}1&0&-1\\1&2&0\\0&1&1\end{pmatrix}](gorsel/k1-form-11.png)

**Adım 1: çıkış boyu.** *H*ₒᵤₜ = ⌊(5 + 2·1 − 1·(3 − 1) − 1)/2⌋ + 1 = ⌊4/2⌋ + 1 = 3. Çıktı 3×3.

**Adım 2: dolgu.** Her yana bir sıra sıfır ekle; dolgulu girdi *X̃* 7×7 olur (Şekil 1'in solu). Satır ve sütun indisleri 0-6.

**Adım 3: pencereler.** `Y_(i,j)` penceresi *X̃*'in 2*i*…2*i* + 2 satırları ve 2*j*…2*j* + 2 sütunlarıdır. Her pencereyi *P* diye yaz. Çekirdekte üç sıfır var (`K_(0,1), K_(1,2), K_(2,0)`); kalan altı terim:

![Formül: Y_{i,j} = P_{0,0} - P_{0,2} + P_{1,0} + 2P_{1,1} + P_{2,1} + P_{2,2}](gorsel/k1-form-12.png)

![Tablo](gorsel/k1-tab-02.png)

![Formül: Y = \begin{pmatrix}3&7&8\\7&0&9\\-3&7&4\end{pmatrix}](gorsel/k1-form-13.png)

**Adım 4: im2col ile aynı hesap.** Col 9×9'dur (*C*ᵢₙ*k*² = 9 satır, *H*ₒᵤₜ*W*ₒᵤₜ = 9 sütun). İlk sütun `Y_(0,0)` penceresinin satır satır açılmış hâlidir: (0, 0, 0, 0, 1, 2, 0, 0, 1)ᵀ. *K*ₘₐₜ = (1, 0, −1, 1, 2, 0, 0, 1, 1) ile iç çarpımı 2·1 + 1·1 = 3. Diğer sekiz sütun tablodaki öteki sekiz pencere; çarpım *Y*'nin dokuz elemanını tek seferde verir.

**Adım 5: sapma.** *b* = 1 olsaydı dokuz elemanın hepsine 1 eklenirdi: `Y_(0,0) = 4`. Sapma konumdan bağımsız tek sayıdır.

**Adım 6: maliyet.** Parametre 1·1·9 + 1 = 10. MAC 3·3·1·1·9 = 81 (sıfır ağırlıklar da çarpılır; donanım sıfıra bakmaz). *s* = 1 olsaydı 5×5 çıktı ve 225 MAC; adım 2 maliyeti 225/81 ≈ 2,8 kat düşürdü (*s*² = 4'e kenar etkisi nedeniyle tam ulaşmaz).

**Adım 7: konvolüsyon olsaydı.** *p* = 0, *s* = 1 alalım. Çapraz korelasyonun ilk çıktısı: sol üst 3×3 blok (1, 2, 0/0, 1, 2/2, 1, 0) ile 1·1 − 1·0 + 1·0 + 2·1 + 1·1 + 1·0 = 4. Matematiksel konvolüsyon çevrilmiş çekirdeği *K*′ = (1, 1, 0/0, 2, 1/ − 1, 0, 1) kullanır: 1·1 + 1·2 + 2·1 + 1·2 − 1·2 + 1·0 = 5. Sonuç farklıdır; kodun 2. bölümü bütün çıktıda en büyük farkı 5,0 bulur.

Kodun 1. bölümü bu hesabı yazdırır ve `F.conv2d`, döngülü evrişim ve im2col ile en büyük farkı 0,0 bulur.

### Kod

Dosya: `asama-5/kod/0001_evrisim_im2col.py`. Ortam: `asama-5/.venv-gpu`, Python 3.12, PyTorch 2.15.0, NumPy 2.5.4, SciPy 1.18.1, Matplotlib 3.11.2. Yalnız CPU; ek paket gerekmez. Çalıştırma (proje kökünden):

```
asama-5/.venv-gpu/Scripts/python.exe asama-5/kod/0001_evrisim_im2col.py
```

Kodu bölüm bölüm veriyoruz; parçalar sırayla birleşince dosyanın tamamıdır.

#### Başlık, yardımcı fonksiyonlar, döngülü evrişim ve im2col

```
"""Aşama 5, Ders 0001 — Evrişim işlemi: dolgu, adım, genişletme.

Bölümler:
  1. Elle örnek: 5x5 girdi, 3x3 çekirdek, p=1, s=2 (her pencere ve her toplam)
  2. Çapraz korelasyon ile matematiksel evrişim farkı (SciPy ile)
  3. Döngülü evrişim ve im2col evrişimi; F.conv2d ile 72 (k, p, s, d) bileşiminde karşılaştırma
  4. Dolgu kipleri: zeros, reflect, replicate, circular; padding='same' ve 'valid'
  5. 1x1 evrişim ile doğrusal katmanın eşdeğerliği
  6. Parametre ve MAC sayısı (formül, nn.Conv2d, FlopCounterMode); tam bağlı katmanla karşılaştırma
  7. Evrişimi seyrek tam bağlı matris olarak kurmak (ağırlık paylaşımı)
  8. im2col bellek maliyeti ve süre
Yalnız CPU, yarım dakikadan kısa (çoğu Python döngüsü). Tohum sabit.
"""
from pathlib import Path
import time
import warnings

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import convolve2d, correlate2d
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
torch.manual_seed(0)
torch.set_num_threads(4)
warnings.filterwarnings("ignore", message="Using padding='same' with even kernel")  # Bölüm 4'te bilerek çift k
np.set_printoptions(precision=4, suppress=True, linewidth=110)

# PyTorch padding_mode adı -> np.pad kip adı
NP_KIP = {"zeros": "constant", "reflect": "reflect", "replicate": "edge", "circular": "wrap"}


def cikis_boyu(H, k, p, s, d):
    """Çıkış boyu: floor((H + 2p - d(k-1) - 1) / s) + 1  (PyTorch Conv2d belgesi; D2L denk. 6.16)."""
    return (H + 2 * p - d * (k - 1) - 1) // s + 1


def dolgula(x, p, kip="zeros"):
    """x: (N, C, H, W). Yalnız son iki eksene her yandan p dolgu ekler."""
    if p == 0:
        return x
    return np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode=NP_KIP[kip])


def conv2d_dongu(x, w, b, s=1, p=0, d=1, kip="zeros"):
    """Döngülü evrişim (çapraz korelasyon).
    x: (N, C_in, H, W), w: (C_out, C_in, k, k), b: (C_out,). Döndürür (N, C_out, H_out, W_out)."""
    N, C_in, H, W = x.shape
    C_out, _, k, _ = w.shape
    H_out, W_out = cikis_boyu(H, k, p, s, d), cikis_boyu(W, k, p, s, d)
    xp = dolgula(x, p, kip)
    y = np.zeros((N, C_out, H_out, W_out), dtype=x.dtype)
    for n in range(N):
        for o in range(C_out):
            for i in range(H_out):
                for j in range(W_out):
                    # pencere: satır i*s, i*s+d, ..., i*s+d(k-1); sütun aynı biçimde
                    pencere = xp[n, :, i * s: i * s + d * (k - 1) + 1: d,
                                       j * s: j * s + d * (k - 1) + 1: d]   # (C_in, k, k)
                    y[n, o, i, j] = np.sum(pencere * w[o]) + b[o]
    return y


def im2col(x, k, s=1, p=0, d=1, kip="zeros"):
    """x: (N, C, H, W) -> sütun matrisi (N, C*k*k, H_out*W_out).
    Satır sırası (c, u, v): ağırlığın w.reshape(C_out, -1) sırasıyla aynı."""
    N, C, H, W = x.shape
    H_out, W_out = cikis_boyu(H, k, p, s, d), cikis_boyu(W, k, p, s, d)
    xp = dolgula(x, p, kip)
    cols = np.empty((N, C, k, k, H_out, W_out), dtype=x.dtype)
    for u in range(k):
        for v in range(k):
            # (u, v) çekirdek konumunun bütün çıkış konumlarında gördüğü pikseller
            cols[:, :, u, v] = xp[:, :, u * d: u * d + s * (H_out - 1) + 1: s,
                                        v * d: v * d + s * (W_out - 1) + 1: s]
    return cols.reshape(N, C * k * k, H_out * W_out), H_out, W_out


def conv2d_im2col(x, w, b, s=1, p=0, d=1, kip="zeros"):
    """im2col + tek matris çarpımı: Y = W_mat @ cols + b."""
    C_out, _, k, _ = w.shape
    cols, H_out, W_out = im2col(x, k, s, p, d, kip)
    y = w.reshape(C_out, -1) @ cols + b[:, None]          # (N, C_out, H_out*W_out); @ batch üzerinde yayınlanır
    return y.reshape(x.shape[0], C_out, H_out, W_out)


def torch_conv(x, w, b, s, p, d):
    return F.conv2d(torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(b),
                    stride=s, padding=p, dilation=d).numpy()
```

- `matplotlib.use("Agg")`: pencere açmadan PNG yazar. `rng` ve `torch.manual_seed(0)`: tohum sabit, her çalıştırmada aynı sayılar. `set_num_threads(4)`: süre ölçümü makineden makineye az oynasın.
- `warnings.filterwarnings`: 4. bölümde çift *k* ile `padding="same"` bilerek denenir; PyTorch'un "kopya gerekebilir" uyarısı çıktıyı kirletmesin diye susturulur.
- `NP_KIP`: PyTorch kip adlarını `np.pad` adlarına eşler (Matematik §3 tablosu).
- `cikis_boyu`: §6'daki formül. `//` Python'da her zaman aşağı yuvarlayan tam sayı bölmesidir; formüldeki ⌊·⌋'ın tam karşılığıdır.
- `dolgula`: yalnız son iki eksene (H, W) her yandan *p* ekler; batch ve kanal eksenine `(0, 0)` verilir.
- `conv2d_dongu`: §2'deki tanımın düz çevirisi. Dört döngü *n*, *o*, *i*, *j* içindir. `pencere` dilimi `i*s : i*s + d*(k-1) + 1 : d`: başlangıç *is*, son dokunuş *is* + *d*(*k* − 1) (dahil olsun diye +1), adım *d*. Sonuç (*C*ᵢₙ, *k*, *k*) şekilli; `w[o]` ile eleman eleman çarpılıp toplanır, `b[o]` eklenir. Böylece *c*, *u*, *v* toplamı tek `np.sum` olur.
- `im2col`: döngü çıktı konumları üzerinde değil, çekirdek konumları (*u*, *v*) üzerindedir: yalnız *k*² tur. Her turda `xp[:, :, u*d : u*d + s*(H_out-1) + 1 : s, ...]` dilimi, (*u*, *v*) ağırlığının bütün çıkış konumlarında okuduğu pikselleri verir: satır *ud* + *is*, *i* = 0, …, *H*ₒᵤₜ − 1. Bu, §10'daki Col tanımıdır. `cols` önce (*B*, *C*, *k*, *k*, *H*ₒᵤₜ, *W*ₒᵤₜ) şeklinde tutulur; `reshape` ile (*B*, *Ck*², *H*ₒᵤₜ*W*ₒᵤₜ) olur. Satır sırası (*c*, *u*, *v*): `w.reshape(C_out, -1)` ile aynı sıra.
- `conv2d_im2col`: `w.reshape(C_out, -1) @ cols`. `@` üç boyutlu `cols` üzerinde batch'e yayınlanır (broadcast); her örnek için *K*ₘₐₜColₙ. `b[:, None]` sapmayı her sütuna ekler.
- `torch_conv`: NumPy dizilerini tensöre çevirip `F.conv2d` çağırır. Bütün karşılaştırmalar float64'tür; fark yalnız yuvarlama hatası kadar olmalıdır.

#### Bölüm 1: elle örnek

```
# ------------------------------------------------------------------ 1
print("=== 1. Elle örnek: 5x5 girdi, 3x3 çekirdek, p=1, s=2, d=1 ===")
X = np.array([[1, 2, 0, 1, 3],
              [0, 1, 2, 3, 1],
              [2, 1, 0, 1, 2],
              [1, 3, 1, 0, 1],
              [0, 2, 1, 2, 1]], dtype=np.float64)
K = np.array([[1, 0, -1],
              [1, 2, 0],
              [0, 1, 1]], dtype=np.float64)
p, s, d, k = 1, 2, 1, 3
Xp = np.pad(X, p)
print("dolgulu girdi (7x7):")
print(Xp.astype(int))
H_out = cikis_boyu(5, k, p, s, d)
print(f"H_out = floor((5 + 2*1 - 1*(3-1) - 1)/2) + 1 = floor(4/2) + 1 = {H_out}")
Y = np.zeros((H_out, H_out))
for i in range(H_out):
    for j in range(H_out):
        P = Xp[i * s: i * s + k, j * s: j * s + k]
        terimler = [f"{int(K[u, v])}*{int(P[u, v])}" for u in range(k) for v in range(k) if K[u, v] != 0]
        Y[i, j] = np.sum(P * K)
        print(f"Y[{i},{j}]: pencere satır {i*s}-{i*s+2}, sütun {j*s}-{j*s+2} -> "
              + " + ".join(terimler) + f" = {int(Y[i, j])}")
print("Y =")
print(Y.astype(int))
Yt = torch_conv(X[None, None], K[None, None], np.zeros(1), s, p, d)[0, 0]
print("F.conv2d ile en büyük fark:", np.abs(Yt - Y).max())
Yd = conv2d_dongu(X[None, None], K[None, None], np.zeros(1), s, p, d)[0, 0]
Yc = conv2d_im2col(X[None, None], K[None, None], np.zeros(1), s, p, d)[0, 0]
print("döngü ve im2col ile en büyük fark:", np.abs(Yd - Y).max(), np.abs(Yc - Y).max())
cols, _, _ = im2col(X[None, None], k, s, p, d)
print("im2col sütun matrisi şekli:", cols.shape[1:], " (C*k*k = 9 satır, H_out*W_out = 9 sütun)")
print("ilk sütun (Y[0,0] penceresi, satır satır):", cols[0, :, 0].astype(int))
print("sapma b=1 eklenirse Y[0,0] =", int(Y[0, 0] + 1))
```

`np.pad(X, p)` 2B diziye her yandan sıfır ekler. Çift döngü her (*i*, *j*) için penceresi `Xp[i*s : i*s+k, j*s : j*s+k]`'yi alır (*d* = 1). `terimler` yalnız sıfır olmayan ağırlıkları yazdırır (tablodaki altı terim). Sonra aynı hesap `F.conv2d`, `conv2d_dongu` ve `conv2d_im2col` ile yapılır ve farklar basılır. `X[None, None]` girdiyi (1, 1, 5, 5) yapar: batch ve kanal ekseni ekler.

#### Bölüm 2: çapraz korelasyon ve konvolüsyon

```
# ------------------------------------------------------------------ 2
print("\n=== 2. Çapraz korelasyon mu, evrişim mi? (p=0, s=1, 'valid') ===")
yt = torch_conv(X[None, None], K[None, None], np.zeros(1), 1, 0, 1)[0, 0]
ykor = correlate2d(X, K, mode="valid")
yevr = convolve2d(X, K, mode="valid")
yevr_cevrik = convolve2d(X, K[::-1, ::-1], mode="valid")
print("F.conv2d (3x3 çıktı):\n", yt.astype(int))
print("|F.conv2d - correlate2d|     en büyük:", np.abs(yt - ykor).max())
print("|F.conv2d - convolve2d|      en büyük:", np.abs(yt - yevr).max())
print("|F.conv2d - convolve2d(K çevrik)| en büyük:", np.abs(yt - yevr_cevrik).max())
```

`correlate2d` çapraz korelasyon, `convolve2d` matematiksel konvolüsyondur. `mode="valid"` *p* = 0 demektir. `K[::-1, ::-1]` çekirdeği iki eksende ters çevirir (§1'deki *K*′).

#### Bölüm 3: 72 bileşimde karşılaştırma ve adım = seyreltme

```
# ------------------------------------------------------------------ 3
print("\n=== 3. Döngü ve im2col, F.conv2d ile 72 bileşimde (float64) ===")
N, C_in, C_out, H = 2, 3, 4, 9
x = rng.standard_normal((N, C_in, H, H))
en_buyuk_d, en_buyuk_c, sekil_hata, sayi = 0.0, 0.0, 0, 0
for k in (2, 3):
    w = rng.standard_normal((C_out, C_in, k, k))
    b = rng.standard_normal(C_out)
    for p in (0, 1, 2):
        for s in (1, 2, 3):
            for d in (1, 2, 3, 4):
                if d * (k - 1) + 1 > H + 2 * p:      # etkin çekirdek dolgulu girdiye sığmaz
                    continue
                yt = torch_conv(x, w, b, s, p, d)
                yd = conv2d_dongu(x, w, b, s, p, d)
                yc = conv2d_im2col(x, w, b, s, p, d)
                beklenen = (N, C_out, cikis_boyu(H, k, p, s, d), cikis_boyu(H, k, p, s, d))
                sekil_hata += (yt.shape != beklenen) + (yd.shape != beklenen) + (yc.shape != beklenen)
                en_buyuk_d = max(en_buyuk_d, np.abs(yd - yt).max())
                en_buyuk_c = max(en_buyuk_c, np.abs(yc - yt).max())
                sayi += 1
print(f"bileşim sayısı: {sayi}, şekil uyuşmazlığı: {sekil_hata}")
print(f"döngü  - F.conv2d en büyük mutlak fark: {en_buyuk_d:.2e}")
print(f"im2col - F.conv2d en büyük mutlak fark: {en_buyuk_c:.2e}")
print("eşik 1e-10 ->", "GEÇTİ" if max(en_buyuk_d, en_buyuk_c) < 1e-10 and sekil_hata == 0 else "KALDI")
# adım = seyreltme: s adımlı çıktı, s=1 çıktısının her s'inci satır ve sütunudur
w = rng.standard_normal((C_out, C_in, 3, 3))
y1 = torch_conv(x, w, np.zeros(C_out), 1, 1, 1)
for s in (2, 3):
    ys = torch_conv(x, w, np.zeros(C_out), s, 1, 1)
    print(f"s={s}: şekil {tuple(ys.shape[2:])}, |y_s - y_1[::s, ::s]| en büyük {np.abs(ys - y1[:, :, ::s, ::s]).max():.1e}")
print("örnek şekiller (H=9):")
for (k, p, s, d) in [(3, 0, 1, 1), (3, 1, 1, 1), (3, 1, 2, 1), (3, 2, 1, 2), (3, 0, 2, 2), (2, 0, 2, 1), (3, 1, 3, 4)]:
    yt = torch_conv(x, rng.standard_normal((C_out, C_in, k, k)), np.zeros(C_out), s, p, d)
    print(f"  k={k} p={p} s={s} d={d}: etkin çekirdek {d*(k-1)+1}, formül {cikis_boyu(H, k, p, s, d)}, F.conv2d {tuple(yt.shape[2:])}")
```

*k* ∈ {2, 3}, *p* ∈ {0, 1, 2}, *s* ∈ {1, 2, 3}, *d* ∈ {1, 2, 3, 4}: 72 bileşim. Etkin çekirdek dolgulu girdiye sığmayan bileşim (§6'nın varsayımı) atlanır; *H* = 9'da hiçbiri atlanmaz. Her bileşimde üç şekil (döngü, im2col, PyTorch) formülle karşılaştırılır ve en büyük mutlak fark tutulur. Eşik 10⁻¹⁰: float64 yuvarlaması 10⁻¹⁵ mertebesidir; eşik bundan çok büyük, gerçek bir indis hatasından (fark ∼ 1) çok küçüktür. Ardından §4'teki iddia sınanır: `y1[:, :, ::s, ::s]`, *s* = 1 çıktısının her *s*'inci satır ve sütunudur.

#### Bölüm 4: dolgu kipleri, "same" ve "valid"

```
# ------------------------------------------------------------------ 4
print("\n=== 4. Dolgu kipleri ve 'same' / 'valid' ===")
x4 = rng.standard_normal((1, 2, 6, 7))
w4 = rng.standard_normal((3, 2, 3, 3))
b4 = rng.standard_normal(3)
for kip in ("zeros", "reflect", "replicate", "circular"):
    katman = nn.Conv2d(2, 3, 3, padding=1, padding_mode=kip, dtype=torch.float64)
    with torch.no_grad():
        katman.weight.copy_(torch.from_numpy(w4))
        katman.bias.copy_(torch.from_numpy(b4))
        yt = katman(torch.from_numpy(x4)).numpy()
    yc = conv2d_im2col(x4, w4, b4, 1, 1, 1, kip)
    print(f"padding_mode={kip:9s} şekil {yt.shape}  im2col farkı {np.abs(yc - yt).max():.2e}")
bir = np.ones((1, 1, 5, 5))
print("sabit 1 görüntü, 3x3 birler çekirdeği, zeros dolgu:\n",
      conv2d_im2col(bir, np.ones((1, 1, 3, 3)), np.zeros(1), 1, 1, 1, "zeros")[0, 0].astype(int))
print("aynısı replicate dolgu:\n",
      conv2d_im2col(bir, np.ones((1, 1, 3, 3)), np.zeros(1), 1, 1, 1, "replicate")[0, 0].astype(int))
xt = torch.from_numpy(rng.standard_normal((1, 2, 8, 9)))
for k in (3, 4):
    for d in (1, 2):
        wt = torch.from_numpy(rng.standard_normal((3, 2, k, k)))
        ys = F.conv2d(xt, wt, padding="same", dilation=d)
        yv = F.conv2d(xt, wt, padding="valid", dilation=d)
        # 'same' toplam dolgu d(k-1); sol/üst = toplam//2, sağ/alt = kalan
        top = d * (k - 1)
        sol, sag = top // 2, top - top // 2
        yelle = F.conv2d(F.pad(xt, (sol, sag, sol, sag)), wt, dilation=d)
        print(f"k={k} d={d}: same {tuple(ys.shape[2:])}, valid {tuple(yv.shape[2:])}, "
              f"same dolgusu sol/üst={sol} sağ/alt={sag}, elle dolguyla fark {(ys - yelle).abs().max().item():.1e}")
try:
    F.conv2d(xt, wt, padding="same", stride=2)
except Exception as hata:
    print("padding='same', stride=2 ->", type(hata).__name__ + ":", str(hata).splitlines()[0])
```

Her kip için `nn.Conv2d(..., padding_mode=kip)` kurulur; ağırlık ve sapması `copy_` ile bizim `w4`, `b4` değerlerine eşitlenir (`no_grad` içinde, çünkü yaprak tensöre yerinde yazıyoruz). Bizim im2col'umuz aynı kipte `np.pad` kullanır. Sonra birler görüntüsü ile kenar etkisi gösterilir. "same" kısmında toplam dolgu `d*(k-1)` sola `top // 2`, sağa kalanı olarak elle eklenir (`F.pad` sırası: sol, sağ, üst, alt) ve PyTorch'un `padding="same"` sonucuyla karşılaştırılır. Son satır adımlı "same" çağrısının hatasını yakalar.

#### Bölüm 5: 1×1 evrişim = doğrusal katman

```
# ------------------------------------------------------------------ 5
print("\n=== 5. 1x1 evrişim = her pikselde aynı doğrusal katman ===")
x5 = torch.randn(2, 16, 5, 6, dtype=torch.float64)
conv1 = nn.Conv2d(16, 8, kernel_size=1, dtype=torch.float64)
lin = nn.Linear(16, 8, dtype=torch.float64)
with torch.no_grad():
    lin.weight.copy_(conv1.weight[:, :, 0, 0])       # (8, 16, 1, 1) -> (8, 16)
    lin.bias.copy_(conv1.bias)
y_conv = conv1(x5)                                   # (2, 8, 5, 6)
y_lin = lin(x5.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)   # kanalı sona al, Linear, geri çevir
print("şekiller:", tuple(y_conv.shape), tuple(y_lin.shape))
print(f"en büyük fark: {(y_conv - y_lin).abs().max().item():.2e}  (eşik 1e-12 ->",
      "GEÇTİ)" if (y_conv - y_lin).abs().max().item() < 1e-12 else "KALDI)")
y_mat = (conv1.weight[:, :, 0, 0] @ x5.reshape(2, 16, -1) + conv1.bias[:, None]).reshape(2, 8, 5, 6)
print(f"matris çarpımı (C_out x C_in) @ (C_in x HW) ile fark: {(y_conv - y_mat).abs().max().item():.2e}")
```

`conv1.weight[:, :, 0, 0]`: (8, 16, 1, 1) şeklini (8, 16) matrisine indirir (§8'deki *V*). `permute(0, 2, 3, 1)`: kanalı son eksene taşır; `nn.Linear` son eksen üzerinde çalışır ve önceki eksenleri (batch, H, W) batch gibi görür. Sonra eksenler geri çevrilir. Son satır aynı işi (*C*ₒᵤₜ×*C*ᵢₙ)@ (*C*ᵢₙ×*HW*) tek çarpımıyla yapar.

#### Bölüm 6: parametre ve MAC

```
# ------------------------------------------------------------------ 6
print("\n=== 6. Parametre ve MAC sayısı ===")
ornekler = [(3, 64, 7, 2, 3, 1, 224), (64, 64, 3, 1, 1, 1, 56), (256, 256, 3, 1, 1, 1, 14),
            (64, 128, 3, 2, 1, 1, 56), (256, 64, 1, 1, 0, 1, 56), (64, 64, 3, 1, 2, 2, 56)]
print(" C_in C_out k s p d   H -> H_out |  param(formül) param(nn) |   MAC(formül)  FLOP(sayaç)/2")
for (ci, co, k, s, p, d, H) in ornekler:
    katman = nn.Conv2d(ci, co, k, stride=s, padding=p, dilation=d)
    Ho = cikis_boyu(H, k, p, s, d)
    param_f = co * ci * k * k + co
    param_n = sum(q.numel() for q in katman.parameters())
    mac_f = Ho * Ho * co * ci * k * k
    with FlopCounterMode(display=False) as sayac:
        with torch.no_grad():
            katman(torch.zeros(1, ci, H, H))
    flop = sayac.get_total_flops()
    print(f" {ci:4d} {co:4d} {k} {s} {p} {d} {H:3d} -> {Ho:3d}  | {param_f:10,d} {param_n:10,d} | "
          f"{mac_f:13,d} {flop // 2:13,d}")
ci, co, H = 3, 64, 32
conv_p = co * ci * 3 * 3 + co
fc_p = (ci * H * H) * (co * H * H) + co * H * H
print(f"3x32x32 -> 64x32x32: evrişim {conv_p:,d} parametre; aynı girdi/çıktı boyunda tam bağlı katman "
      f"{fc_p:,d} parametre; oran {fc_p / conv_p:,.0f}")
```

Her satır bir katmandır: ResNet kökü, 56×56'da 3×3, 14×14'te 256 kanal, adımlı geçiş, 1×1 darboğaz ve genişletilmiş 3×3. `param_n`: PyTorch'un gerçekten tuttuğu sayı (ağırlık + sapma). `FlopCounterMode(display=False)`: bağlam içindeki işlemlerin FLOP'unu sayar, tablo basmaz. Girdi sıfırlardan oluşur; FLOP sayımı değerlere bakmaz, yalnız şekle bakar. `flop // 2`: FLOP'tan MAC'e çevirir. Son satır §9'daki tam bağlı karşılaştırmadır.

#### Bölüm 7: evrişimin tam bağlı matrisi

```
# ------------------------------------------------------------------ 7
print("\n=== 7. Evrişim = paylaşımlı ağırlıklı seyrek tam bağlı katman ===")
# elle örneğin katmanını (5x5 -> 3x3, p=1, s=2) 9x25 matris olarak kur
k, p, s, d = 3, 1, 2, 1
A = np.zeros((9, 25))
for i in range(3):
    for j in range(3):
        for u in range(k):
            for v in range(k):
                r, q = i * s + u * d - p, j * s + v * d - p     # dolgusuz koordinat
                if 0 <= r < 5 and 0 <= q < 5:                    # dolgu bölgesi sıfır katkı verir
                    A[i * 3 + j, r * 5 + q] = K[u, v]
print("A şekli:", A.shape, " sıfırdan farklı:", np.count_nonzero(A), "/", A.size,
      " farklı değer sayısı (0 hariç):", len(np.unique(A[A != 0])))
print("A @ vec(X) ile elle örnek Y farkı:", np.abs(A @ X.ravel() - Y.ravel()).max())
print("A'nın ilk satırı 5x5 olarak (Y[0,0] hangi piksellere bakar):")
print(A[0].reshape(5, 5).astype(int))
```

Beş iç içe döngü: her çıktı (*i*, *j*) ve her ağırlık (*u*, *v*) için okunan dolgusuz piksel *r* = *is* + *ud* − *p*, *q* = *js* + *vd* − *p* hesaplanır. Piksel görüntünün içindeyse *A*'nın `i*3 + j` satırına, `r*5 + q` sütununa `K_(u,v)` yazılır (satır öncelikli düzleştirme). Dışarıdaysa (dolgu) hiçbir şey yazılmaz: sıfır dolgu sıfır katkıdır. Son olarak `A @ X.ravel()` elle örnekle karşılaştırılır.

#### Bölüm 8: im2col belleği ve süre

```
# ------------------------------------------------------------------ 8
print("\n=== 8. im2col bellek maliyeti ve süre ===")
N, C, H = 8, 64, 56
x8 = rng.standard_normal((N, C, H, H)).astype(np.float32)
for (k, s, p) in [(1, 1, 0), (3, 1, 1), (3, 2, 1), (5, 1, 2), (7, 1, 3), (7, 2, 3)]:
    cols, Ho, Wo = im2col(x8, k, s, p, 1)
    oran = cols.nbytes / x8.nbytes
    print(f"k={k} s={s} p={p}: girdi {x8.nbytes/2**20:6.1f} MiB, sütun matrisi {cols.nbytes/2**20:7.1f} MiB, "
          f"oran {oran:5.2f}  (k^2*H_out*W_out/(H*W) = {k*k*Ho*Wo/(H*H):5.2f})")
x9 = rng.standard_normal((2, 16, 32, 32))
w9 = rng.standard_normal((32, 16, 3, 3))
b9 = np.zeros(32)
def sure(f, tekrar):
    f()                                       # ısınma
    t0 = time.perf_counter()
    for _ in range(tekrar):
        f()
    return (time.perf_counter() - t0) / tekrar * 1e3
t_d = sure(lambda: conv2d_dongu(x9, w9, b9, 1, 1, 1), 1)
t_c = sure(lambda: conv2d_im2col(x9, w9, b9, 1, 1, 1), 20)
t_t = sure(lambda: torch_conv(x9, w9, b9, 1, 1, 1), 20)
print(f"2x16x32x32, 32 çekirdek 3x3, float64, CPU: döngü {t_d:8.1f} ms, im2col {t_c:6.2f} ms, F.conv2d {t_t:6.2f} ms")
```

`cols.nbytes / x8.nbytes`: Col'un girdiye bayt oranı; parantez içindeki değer §10'daki formüldür. Süre ölçümü: önce bir ısınma çağrısı (ilk çağrıdaki bellek ayırma ve önbellek etkisi sayılmasın), sonra tekrar ortalaması. Döngülü sürüm yavaş olduğu için bir kez, diğerleri 20 kez çalışır. Süreler makineye ve o anki yüke göre değişir; sıralama değişmez.

#### Şekiller

```
# --------------------------------------------------- şekil 1: im2col bellek oranı
ks = np.arange(1, 10)
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=130)
for s_, renk in ((1, "tab:blue"), (2, "tab:orange")):
    olc = []
    for kk in ks:
        pp = kk // 2
        cols, Ho, Wo = im2col(x8[:1, :4], kk, s_, pp, 1)
        olc.append(cols.nbytes / x8[:1, :4].nbytes)
    ax.plot(ks, olc, "o", color=renk, label=f"ölçülen, s={s_}")
    ax.plot(ks, ks ** 2 / s_ ** 2, "--", color=renk, lw=1, label=f"$k^2/s^2$, s={s_}")
ax.set_xlabel("çekirdek boyu k (dolgu p = k//2, H = 56)")
ax.set_ylabel("sütun matrisi / girdi (bayt oranı)")
ax.set_title("im2col bellek maliyeti")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0001_im2col_bellek.png")
plt.close(fig)

# --------------------------------------------------- şekil 2: dolgu kiplerinin kenar etkisi
yy, xx = np.mgrid[0:32, 0:32]
goruntu = (0.5 + 0.5 * np.sin(xx / 5.0) * np.cos(yy / 7.0) + 0.3)[None, None]   # pürüzsüz, kenarda sıfır olmayan
kutu = np.ones((1, 1, 7, 7)) / 49.0                                             # 7x7 ortalama süzgeci
fig, eksen = plt.subplots(1, 5, figsize=(10, 2.4), dpi=130)
eksen[0].imshow(goruntu[0, 0], cmap="gray", vmin=0, vmax=1.3)
eksen[0].set_title("girdi 32x32", fontsize=9)
for a, kip in zip(eksen[1:], ("zeros", "reflect", "replicate", "circular")):
    yk = conv2d_im2col(goruntu, kutu, np.zeros(1), 1, 3, 1, kip)[0, 0]
    a.imshow(yk, cmap="gray", vmin=0, vmax=1.3)
    a.set_title(f"{kip}", fontsize=9)
for a in eksen:
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("7x7 ortalama süzgeci, p=3: dolgu kipine göre kenar", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0001_dolgu_kipleri.png")
plt.close(fig)
print("\nPNG yazıldı: cikti/0001_im2col_bellek.png, cikti/0001_dolgu_kipleri.png")
```

Şekil 5: her *k* için 4 kanallı tek örnekte Col/girdi oranı ölçülür ve *k*²/*s*² eğrisiyle çizilir. Şekil 6: pürüzsüz bir görüntü 7×7 ortalama süzgeciyle (bütün ağırlıklar 1/49) dört dolgu kipinde süzülür.

#### Çıktı

Standart çıktı aşağıda birebir. (Hata akışına PyTorch bir satır uyarı yazar: "triton not found; flop counting will not work for triton kernels". CPU evrişim sayımını etkilemez.)

```
=== 1. Elle örnek: 5x5 girdi, 3x3 çekirdek, p=1, s=2, d=1 ===
dolgulu girdi (7x7):
[[0 0 0 0 0 0 0]
 [0 1 2 0 1 3 0]
 [0 0 1 2 3 1 0]
 [0 2 1 0 1 2 0]
 [0 1 3 1 0 1 0]
 [0 0 2 1 2 1 0]
 [0 0 0 0 0 0 0]]
H_out = floor((5 + 2*1 - 1*(3-1) - 1)/2) + 1 = floor(4/2) + 1 = 3
Y[0,0]: pencere satır 0-2, sütun 0-2 -> 1*0 + -1*0 + 1*0 + 2*1 + 1*0 + 1*1 = 3
Y[0,1]: pencere satır 0-2, sütun 2-4 -> 1*0 + -1*0 + 1*2 + 2*0 + 1*2 + 1*3 = 7
Y[0,2]: pencere satır 0-2, sütun 4-6 -> 1*0 + -1*0 + 1*1 + 2*3 + 1*1 + 1*0 = 8
Y[1,0]: pencere satır 2-4, sütun 0-2 -> 1*0 + -1*1 + 1*0 + 2*2 + 1*1 + 1*3 = 7
Y[1,1]: pencere satır 2-4, sütun 2-4 -> 1*1 + -1*3 + 1*1 + 2*0 + 1*1 + 1*0 = 0
Y[1,2]: pencere satır 2-4, sütun 4-6 -> 1*3 + -1*0 + 1*1 + 2*2 + 1*1 + 1*0 = 9
Y[2,0]: pencere satır 4-6, sütun 0-2 -> 1*0 + -1*3 + 1*0 + 2*0 + 1*0 + 1*0 = -3
Y[2,1]: pencere satır 4-6, sütun 2-4 -> 1*3 + -1*0 + 1*2 + 2*1 + 1*0 + 1*0 = 7
Y[2,2]: pencere satır 4-6, sütun 4-6 -> 1*0 + -1*0 + 1*2 + 2*1 + 1*0 + 1*0 = 4
Y =
[[ 3  7  8]
 [ 7  0  9]
 [-3  7  4]]
F.conv2d ile en büyük fark: 0.0
döngü ve im2col ile en büyük fark: 0.0 0.0
im2col sütun matrisi şekli: (9, 9)  (C*k*k = 9 satır, H_out*W_out = 9 sütun)
ilk sütun (Y[0,0] penceresi, satır satır): [0 0 0 0 1 2 0 0 1]
sapma b=1 eklenirse Y[0,0] = 4

=== 2. Çapraz korelasyon mu, evrişim mi? (p=0, s=1, 'valid') ===
F.conv2d (3x3 çıktı):
 [[ 4  7  8]
 [ 6  0  4]
 [12  8  2]]
|F.conv2d - correlate2d|     en büyük: 0.0
|F.conv2d - convolve2d|      en büyük: 5.0
|F.conv2d - convolve2d(K çevrik)| en büyük: 0.0

=== 3. Döngü ve im2col, F.conv2d ile 72 bileşimde (float64) ===
bileşim sayısı: 72, şekil uyuşmazlığı: 0
döngü  - F.conv2d en büyük mutlak fark: 7.11e-15
im2col - F.conv2d en büyük mutlak fark: 4.44e-15
eşik 1e-10 -> GEÇTİ
s=2: şekil (5, 5), |y_s - y_1[::s, ::s]| en büyük 2.7e-15
s=3: şekil (3, 3), |y_s - y_1[::s, ::s]| en büyük 2.7e-15
örnek şekiller (H=9):
  k=3 p=0 s=1 d=1: etkin çekirdek 3, formül 7, F.conv2d (7, 7)
  k=3 p=1 s=1 d=1: etkin çekirdek 3, formül 9, F.conv2d (9, 9)
  k=3 p=1 s=2 d=1: etkin çekirdek 3, formül 5, F.conv2d (5, 5)
  k=3 p=2 s=1 d=2: etkin çekirdek 5, formül 9, F.conv2d (9, 9)
  k=3 p=0 s=2 d=2: etkin çekirdek 5, formül 3, F.conv2d (3, 3)
  k=2 p=0 s=2 d=1: etkin çekirdek 2, formül 4, F.conv2d (4, 4)
  k=3 p=1 s=3 d=4: etkin çekirdek 9, formül 1, F.conv2d (1, 1)

=== 4. Dolgu kipleri ve 'same' / 'valid' ===
padding_mode=zeros     şekil (1, 3, 6, 7)  im2col farkı 1.78e-15
padding_mode=reflect   şekil (1, 3, 6, 7)  im2col farkı 1.78e-15
padding_mode=replicate şekil (1, 3, 6, 7)  im2col farkı 2.66e-15
padding_mode=circular  şekil (1, 3, 6, 7)  im2col farkı 3.55e-15
sabit 1 görüntü, 3x3 birler çekirdeği, zeros dolgu:
 [[4 6 6 6 4]
 [6 9 9 9 6]
 [6 9 9 9 6]
 [6 9 9 9 6]
 [4 6 6 6 4]]
aynısı replicate dolgu:
 [[9 9 9 9 9]
 [9 9 9 9 9]
 [9 9 9 9 9]
 [9 9 9 9 9]
 [9 9 9 9 9]]
k=3 d=1: same (8, 9), valid (6, 7), same dolgusu sol/üst=1 sağ/alt=1, elle dolguyla fark 0.0e+00
k=3 d=2: same (8, 9), valid (4, 5), same dolgusu sol/üst=2 sağ/alt=2, elle dolguyla fark 0.0e+00
k=4 d=1: same (8, 9), valid (5, 6), same dolgusu sol/üst=1 sağ/alt=2, elle dolguyla fark 0.0e+00
k=4 d=2: same (8, 9), valid (2, 3), same dolgusu sol/üst=3 sağ/alt=3, elle dolguyla fark 0.0e+00
padding='same', stride=2 -> RuntimeError: padding='same' is not supported for strided convolutions

=== 5. 1x1 evrişim = her pikselde aynı doğrusal katman ===
şekiller: (2, 8, 5, 6) (2, 8, 5, 6)
en büyük fark: 4.44e-16  (eşik 1e-12 -> GEÇTİ)
matris çarpımı (C_out x C_in) @ (C_in x HW) ile fark: 4.44e-16

=== 6. Parametre ve MAC sayısı ===
 C_in C_out k s p d   H -> H_out |  param(formül) param(nn) |   MAC(formül)  FLOP(sayaç)/2
    3   64 7 2 3 1 224 -> 112  |      9,472      9,472 |   118,013,952   118,013,952
   64   64 3 1 1 1  56 ->  56  |     36,928     36,928 |   115,605,504   115,605,504
  256  256 3 1 1 1  14 ->  14  |    590,080    590,080 |   115,605,504   115,605,504
   64  128 3 2 1 1  56 ->  28  |     73,856     73,856 |    57,802,752    57,802,752
  256   64 1 1 0 1  56 ->  56  |     16,448     16,448 |    51,380,224    51,380,224
   64   64 3 1 2 2  56 ->  56  |     36,928     36,928 |   115,605,504   115,605,504
3x32x32 -> 64x32x32: evrişim 1,792 parametre; aynı girdi/çıktı boyunda tam bağlı katman 201,392,128 parametre; oran 112,384

=== 7. Evrişim = paylaşımlı ağırlıklı seyrek tam bağlı katman ===
A şekli: (9, 25)  sıfırdan farklı: 33 / 225  farklı değer sayısı (0 hariç): 3
A @ vec(X) ile elle örnek Y farkı: 0.0
A'nın ilk satırı 5x5 olarak (Y[0,0] hangi piksellere bakar):
[[2 0 0 0 0]
 [1 1 0 0 0]
 [0 0 0 0 0]
 [0 0 0 0 0]
 [0 0 0 0 0]]

=== 8. im2col bellek maliyeti ve süre ===
k=1 s=1 p=0: girdi    6.1 MiB, sütun matrisi     6.1 MiB, oran  1.00  (k^2*H_out*W_out/(H*W) =  1.00)
k=3 s=1 p=1: girdi    6.1 MiB, sütun matrisi    55.1 MiB, oran  9.00  (k^2*H_out*W_out/(H*W) =  9.00)
k=3 s=2 p=1: girdi    6.1 MiB, sütun matrisi    13.8 MiB, oran  2.25  (k^2*H_out*W_out/(H*W) =  2.25)
k=5 s=1 p=2: girdi    6.1 MiB, sütun matrisi   153.1 MiB, oran 25.00  (k^2*H_out*W_out/(H*W) = 25.00)
k=7 s=1 p=3: girdi    6.1 MiB, sütun matrisi   300.1 MiB, oran 49.00  (k^2*H_out*W_out/(H*W) = 49.00)
k=7 s=2 p=3: girdi    6.1 MiB, sütun matrisi    75.0 MiB, oran 12.25  (k^2*H_out*W_out/(H*W) = 12.25)
2x16x32x32, 32 çekirdek 3x3, float64, CPU: döngü    267.4 ms, im2col   2.54 ms, F.conv2d   1.07 ms

PNG yazıldı: cikti/0001_im2col_bellek.png, cikti/0001_dolgu_kipleri.png
```

**Doğrulamaların özeti.** Elle örnek: üç yöntemle fark 0,0. 72 (*k*, *p*, *s*, *d*) bileşimi: şekil uyuşmazlığı 0; döngü 7,1×10⁻¹⁵, im2col 4,4×10⁻¹⁵ en büyük fark; eşik 10⁻¹⁰, GEÇTİ. Adım = seyreltme: 2,7×10⁻¹⁵. Dört dolgu kipi: en büyük fark 3,6×10⁻¹⁵. 1×1 = doğrusal: 4,4×10⁻¹⁶, eşik 10⁻¹², GEÇTİ. Parametre ve MAC: altı katmanda formül, `nn.Conv2d` ve `FlopCounterMode` birebir aynı. im2col bellek oranı formülle iki ondalığa kadar aynı.

![im2col sütun matrisinin girdiye bellek oranı, çekirdek boyuna göre](gorsel/k1-sek-05.png)

*Şekil 5. im2col sütun matrisinin girdiye oranı (*H* = 56, dolgu *p* = ⌊*k*/2⌋). Noktalar ölçüm, kesikli çizgiler *k*²/*s*². Çift *k*'de bu dolgu *H*ₒᵤₜ = *H* + 1 verir (*s* = 1); bu yüzden noktalar çizginin biraz üstündedir. 7×7 çekirdek, *s* = 1: 49 kat bellek.*

![7x7 ortalama süzgecinin dört dolgu kipinde kenar etkisi](gorsel/k1-sek-06.png)

*Şekil 6. Aynı 7×7 ortalama süzgeci, *p* = 3, dört `padding_mode`. `zeros` kenarda koyu bir çerçeve yaratır: pencerenin bir kısmı sıfırdır. `reflect` ve `replicate` girdiye yakın kalır. `circular` karşı kenardaki pikselleri karıştırır: üst kenar alt kenarın parlaklığını alır.*

### Sık yapılan hatalar

**Hata 1: Genişletmede dolguyu k//2 bırakmak.** Belirti: *d* = 2 katmanı çıktıyı her eksende 2 piksel küçültür; artık bağlantıda toplama şekil hatası verir. Neden: "same" için toplam dolgu *d*(*k* − 1), yani 3×3, *d* = 2'de *p* = 2 gerekir. Düzeltme: *p* = *d*(*k* − 1)/2 yaz ya da *s* = 1'de `padding="same"` kullan.

**Hata 2: Adımlı katmanda padding="same".** Belirti: `RuntimeError: padding='same' is not supported for strided convolutions`. Neden: *s* > 1'de çıkış girdiyle aynı boy olamaz. Düzeltme: sayı ver; 3×3 için *p* = 1, *s* = 2 çıktıyı ⌈*H*/*s*⌉ yapar.

**Hata 3: Ağırlık eksen sırasını karıştırmak.** Belirti: hazır ağırlık yüklenince şekil hatası ya da anlamsız çıktı. Neden: PyTorch `weight` sırası (*C*ₒᵤₜ, *C*ᵢₙ, *k*, *k*); başka çerçeveler ve bazı dosyalar (*k*, *k*, *C*ᵢₙ, *C*ₒᵤₜ) tutar. Düzeltme: yüklerken `permute(3, 2, 0, 1)` gibi açık eksen çevirisi yap ve bir girdide sonucu karşılaştır.

**Hata 4: Hazır filtreyi konvolüsyon sanarak yüklemek.** Belirti: Sobel çekirdeği yüklenir, kenar yönü ters işaretli çıkar. Neden: `conv2d` çapraz korelasyondur; kitaptaki konvolüsyon çekirdeği çevrilmeden kullanılmıştır. Düzeltme: konvolüsyon için tanımlanmış çekirdeği `torch.flip(K, dims=(-2, -1))` ile çevir. Simetrik çekirdekte (Gauss, kutu) sorun yoktur.

**Hata 5: MAC ile FLOP'u karıştırmak.** Belirti: iki kaynağın "FLOPs" değeri 2 kat farklıdır. Neden: biri MAC sayar, öteki 1 MAC = 2 FLOP sayar. `FlopCounterMode` FLOP sayar. Düzeltme: sayının birimini yaz; karşılaştırmada aynı birime çevir.

**Hata 6: Aşağı yuvarlamayla kaybolan satırları görmemek.** Belirti: kodlayıcı-çözücü ağda yukarı örneklenen çıktı atlama bağlantısından 1 piksel kısa kalır. Neden: (*H* + 2*p* − *d*(*k* − 1) − 1) *s*'ye bölünmezse son satırlar atlanır; geri büyütme aynı boya dönmez. Düzeltme: girdi boyunu toplam adımın katı seç (ör. 32'nin katı) ya da kırp/dolgula.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *H* = 32, *k* = 5, *p* = 2, *s* = 2, *d* = 1. Çıkış yüksekliği kaçtır?

a) 15

b) 16

c) 17

d) 14

**Soru 2.** `nn.Conv2d(128, 256, kernel_size=3, padding=1)` kaç parametre tutar?

a) 294 912

b) 295 040

c) 1 179 648

d) 295 168

**Soru 3.** 3×3 çekirdek, *d* = 3, *s* = 1. Çıktının girdiyle aynı boyda kalması için her yana kaç dolgu gerekir?

a) 3

b) 1

c) 2

d) 4

**Soru 4.** 1×1 evrişim için hangisi doğrudur?

a) Komşu pikselleri karıştırır ama kanalları ayrı tutar

b) Ağırlığı (*C*ₒᵤₜ, *C*ᵢₙ) olan doğrusal katmandan daha çok parametre tutar

c) Her pikselin kanal vektörüne aynı doğrusal katmanı uygular

d) Yalnız *C*ₒᵤₜ = *C*ᵢₙ iken tanımlıdır

**Soru 5.** 64×56×56 girdide 3×3, *p* = 1, *s* = 1 evrişimi im2col ile hesaplanıyor. Sütun matrisi girdinin kaç katı bellek tutar?

a) Yaklaşık 3 kat

b) Tam 9 kat

c) Tam 64 kat

d) Ek bellek yok; im2col yalnız bir görünümdür

### Kendin yap

1. **Şekil ve maliyet tablosu.** Girdi 3×224×224. Katmanlar sırayla: (a) 7×7, 64 kanal, *s* = 2, *p* = 3; (b) 3×3, 64 kanal, *s* = 1, *p* = 1; (c) 3×3, 128 kanal, *s* = 2, *p* = 1; (d) 3×3, 128 kanal, *d* = 2, *p* = 2; (e) 1×1, 256 kanal. Her katmanın çıkış şeklini, parametre ve MAC sayısını kâğıtta hesapla. Sonra `nn.Sequential` kurup `FlopCounterMode` ile doğrula.
2. **Kopyasız pencere.** `np.lib.stride_tricks.sliding_window_view` ile im2col yaz: önce dolgulu girdide (*B*, *C*, *H*′, *W*′, *k*, *k*) pencere görünümü al, sonra `[:, :, ::s, ::s]` ile adımı uygula, sonra `einsum` ile ağırlıkla çarp. Görünüm kopya mıdır? Hangi adımda bellek ayrılır? Sonucu `F.conv2d` ile karşılaştır (*d* = 1 yeterli).
3. **Medium yazısı.** Başlık: "Evrişim katmanında çıktı boyu neden ⌊·⌋ + 1? Dolgu, adım ve genişletmeyi tek formülde görmek". Üç şekil fikri: (1) Şekil 1 gibi dolgulu girdi üzerinde adım 2 ile kayan pencere, (2) Şekil 3'teki 1B türetme: pencere başlangıçları ve son dokunuş koşulu, (3) im2col'un *k*² bellek eğrisi (Şekil 5).

Cevap 1

(a) ⌊(224 + 6 − 6 − 1)/2⌋ + 1 = 112: 64×112×112. Parametre 64·3·49 + 64 = 9 472. MAC 112²·64·3·49 = 118 013 952.  (b) 112: 64×112×112. Parametre 64·64·9 + 64 = 36 928. MAC 112²·64·64·9 = 462 422 016.  (c) ⌊(112 + 2 − 2 − 1)/2⌋ + 1 = 56: 128×56×56. Parametre 128·64·9 + 128 = 73 856. MAC 56²·128·64·9 = 231 211 008.  (d) ⌊(56 + 4 − 4 − 1)/1⌋ + 1 = 56: 128×56×56. Parametre 128·128·9 + 128 = 147 584. MAC 56²·128·128·9 = 462 422 016.  (e) 256×56×56. Parametre 256·128 + 256 = 33 024. MAC 56²·256·128 = 102 760 448.  `FlopCounterMode` toplamı 2× MAC toplamı = 2×1 376 829 440 = 2 753 658 880 FLOP vermelidir.

**Cevap 2:**

`sliding_window_view` bir görünümdür: aynı belleği farklı adımlarla (strides) okur, kopya yapmaz ([Aşama 3, Ders 0024](../../asama-3/lessons/0024-pytorch-tensor-ve-autograd.html): depo + bakış açısı). `[:, :, ::s, ::s]` de görünümdür. Bellek ilk kez `einsum` (ya da `reshape`) bitişik olmayan diziyi işlerken ayrılır. `einsum("bchwuv,ocuv->bohw", pencereler, w)` doğrudan çıktıyı üretebilir; NumPy içeride yine ara dizi kurabilir. Fark 10⁻¹⁵ mertebesinde çıkmalıdır.

```
from numpy.lib.stride_tricks import sliding_window_view as swv
xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
pen = swv(xp, (k, k), axis=(2, 3))[:, :, ::s, ::s]     # (B, C, H_out, W_out, k, k), görünüm
y = np.einsum("bchwuv,ocuv->bohw", pen, w) + b[None, :, None, None]
```

Cevap 3

Yazı planı: (1) tam bağlı katmanın parametre patlaması ile giriş (150 528² ağırlık); (2) çapraz korelasyon notu; (3) 1B türetme: *is* + *d*(*k* − 1) ≤ *H* + 2*p* − 1; (4) üç özel durum (6.9, 6.12, 6.13); (5) im2col ve bellek bedeli; (6) kendi tablonu çıkaran 20 satırlık kod.

## Konu 2: Alıcı alan, havuzlama ve derinlik ayrık evrişim

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 5.1, Konu 1](0001-evrisim-dolgu-adim-genisletme.html)): 5×5 girdi, 3×3 çekirdek, *p* = 1, *s* = 2, *d* = 1. Çıkış kaç × kaçtır?

**Soru 2.** Soru 2 ([Ders 5.1, Konu 1](0001-evrisim-dolgu-adim-genisletme.html)): 3×3 çekirdek genişletme *d* = 2 ile kaç piksellik bir alanı kaplar? Kaç ağırlığı vardır?

**Soru 3.** Soru 3 ([Aşama 3, Ders 0024](../../asama-3/lessons/0024-pytorch-tensor-ve-autograd.html)): `y = ag(x)` ise `y[0, 0, i, i].backward()` çağrısından sonra `x.grad` neyi tutar?

### Neden gerekli

Bir evrişim katmanı yalnız çekirdeği kadar komşuya bakar. Oysa "bu görüntüde kedi var mı" sorusu bütün görüntüye bakmayı ister. Tespitte büyük bir nesnenin kutusunu çizmek için de çıkış biriminin o nesnenin tamamını "görmesi" gerekir. Ders 5.1, Konu 1'de tek katmanı kurduk. Bu ders üç pratik soruyu yanıtlar:

- **Ne kadar uzağı görür?** Bir çıkış birimini etkileyen girdi bölgesi alıcı alandır (receptive field). Katman, adım ve genişletme bu alanı büyütür. Ama ağırlığın çoğu merkezde toplanır. Mimari seçerken iki büyüklüğü de bilmek gerekir.
- **Çözünürlük nasıl düşürülür?** Havuzlama (pooling) ya da adımlı evrişimle. İkisi de kaymaya karşı ağı kısmen dayanıklı yapar. İkisi de örtüşme (aliasing) üretir. Bir piksellik kayma sınıflandırıcının çıktısını değiştirebilir.
- **Hesap nasıl ucuzlar?** Gruplu (grouped) ve derinlik ayrık (depthwise separable) evrişimle. MobileNet ailesi bunun üstüne kurulur. Ama MAC sayısı 8 kat düşünce süre 8 kat düşmez. Sebebi bellek erişimidir.

Modül 2'deki mimarilerin (VGG, ResNet, MobileNet, ConvNeXt) her biri bu üç sorunun bir cevabıdır. Ders 5.2, Konu 2'de ResNeXt gruplu evrişimi, Ders 5.2, Konu 3'te MobileNet derinlik ayrık evrişimi kullanır.

### Sezgi

**Alıcı alan bir piramittir.** En üstteki birim alttaki üç birime bakar. Onların her biri yine alttaki üç birime bakar. Adım 1'de her katman alana *k* − 1 piksel ekler. Adım 2'li bir katmandan sonra üstteki katmanın komşu birimleri girdide 2 piksel aralıklıdır. Bu yüzden sonraki her katman alanı iki kat hızlı büyütür. Bu aralığa atlama (jump) diyeceğiz ve *j* ile göstereceğiz.

![Adımlı üç katmanda alıcı alanın büyümesi](gorsel/k2-sek-01.png)

*Şekil 1. Tek eksende üç katman, dolgu yok. Girdiden yukarı: *k* = 3, *s* = 2; *k* = 3, *s* = 2; *k* = 3, *s* = 1. Katman 1'in komşu birimleri girdide 2 piksel, katman 2'ninkiler 4 piksel aralıklıdır (*j*). Turuncu: katman 2'nin ilk birimi ve onu besleyen birimler; alanı 7 piksel. Mavi üst birim katman 2'nin üç birimini okur; bunlar 4'er piksel aralıklı olduğundan alan 7 + 2·4 = 15 olur (D2L Denklem 6.14 örneği).*

**Alanın içi eşit değildir.** Kenardaki bir girdi pikselinden en üst birime tek bir yol gider. Merkezdeki pikselden çok sayıda yol gider. Gradyan bu yolların toplamıdır. Bu yüzden duyarlılık merkezde yoğunlaşır ve kenara doğru Gauss gibi söner. Buna etkin alıcı alan (effective receptive field) denir.

**Eşdeğişirlik ile değişmezlik farklıdır.** Evrişim kaymayı korur: girdi 2 piksel kayarsa öznitelik haritası da 2 piksel kayar. Buna öteleme eşdeğişirliği (translation equivariance) denir. Küresel ortalama havuzlama kaymayı siler: kayan haritanın ortalaması aynıdır. Buna öteleme değişmezliği (translation invariance) denir. Sınıflandırıcı ikisini art arda kullanır.

![Evrişim kaymayı korur, küresel ortalama kaymayı siler](gorsel/k2-sek-02.png)

*Şekil 2. Üst satır: girdide tek bir tepe (turuncu). 3'lük evrişim onu üç hücreye yayar (mavi). Alt satır: girdi 2 piksel kaydırılmış. Öznitelik haritası da 2 piksel kayar: *f*(*T*₂*x*) = *T*₂*f*(*x*). Küresel ortalama iki satırda da aynı sayıyı verir: *G*(*T*₂*y*) = *G*(*y*). Sayı örnektir: evrişim ağırlıkları (1, 1, 1), tepe 1, 8 hücre; 3/8 = 0,375.*

**Ucuz evrişim iki işi ayırır.** Standart evrişim aynı anda hem uzamsal komşuları hem kanalları karıştırır. Derinlik ayrık evrişim bunu iki adıma böler: önce her kanalı kendi *k*×*k* çekirdeğiyle süzer (derinlik adımı, depthwise), sonra kanalları 1×1 evrişimle karıştırır (noktasal adım, pointwise). İki ucuz adım bir pahalı adımın yerini alır.

### Matematik: adım adım

Gösterim. Katman indisi *l* = 1, …, *M*. Katman *l*'nin çekirdek boyu *k*ₗ, adımı *s*ₗ, dolgusu *p*ₗ, genişletmesi *d*ₗ. Havuzlama katmanı da aynı dört sayıyla tanımlanır (*d*ₗ = 1). Hesaplar tek eksende yapılır; yükseklik ve genişlik aynı formülü ayrı ayrı kullanır (D2L §6.3.3.1, Denklem 6.16'nın altındaki not). İndisler 0'dan başlar, PyTorch gibi.

#### 1. Alıcı alanın tanımı

Bir gizli birimin alıcı alanı, girdinin o birimi besleyen bölgesidir (UDL §10.2.6). Daha kesin hâli: girdi pikseli *x*ₜ, çıkış birimi *y*'nin alıcı alanındadır ancak ve ancak *x*ₜ'den *y*'ye ağ grafiğinde bir yol varsa (D2L §6.2.4). Bu tanım ağırlıkların değerine bakmaz; yalnız bağlantıya bakar. Bu yüzden ona *kuramsal* alıcı alan da denir.

#### 2. Yineleme formülünün türetilmesi

Katman *l*'deki birimleri üç sayı ile betimle:

- *r*ₗ: bir birimin alıcı alanının boyu (girdi pikseli cinsinden).
- *j*ₗ: atlama. Katman *l*'de komşu iki birimin alıcı alanlarının başlangıçları arasındaki girdi uzaklığı.
- *a*ₗ: 0 indisli birimin alıcı alanının ilk girdi pikseli. Dolgu yüzünden negatif olabilir.

**Önerme.** Katman *l*'nin *i* indisli birimi girdide [*a*ₗ + *i* *j*ₗ, *a*ₗ + *i* *j*ₗ + *r*ₗ − 1] aralığını kaplar ve

![Formül: j_l = j_{l-1}\,s_l, \qquad r_l = r_{l-1} + (k_l - 1)\,d_l\,j_{l-1}, \qquad a_l = a_{l-1} - p_l\,j_{l-1},](gorsel/k2-form-01.png)

başlangıç değerleri *r*₀ = 1, *j*₀ = 1, *a*₀ = 0 (girdinin kendisi: her piksel yalnız kendini görür).

**İspat (tümevarım).** *l* = 0 için önerme doğrudur: piksel *i*, [*i*, *i*] aralığını kaplar. Şimdi önermenin *l* − 1 için doğru olduğunu varsay.

![Türetme kartı: 2. Yineleme formülünün türetilmesi](gorsel/k2-tur-01.png)

*Türetme kartı: Yineleme formülünün türetilmesi (adımlar numaralı).*

**Kapalı biçim.** Yinelemeyi aç. `j_(l−1) = ∏_(i<l) s_i` olur (boş çarpım 1). Toplam:

![Formül: r_M = 1 + \sum_{l=1}^{M} (k_l - 1)\,d_l \prod_{i<l} s_i .](gorsel/k2-form-02.png)

*d*ₗ = 1 için bu, müfredattaki `r_l = r_(l−1) + (k_l − 1) ∏_(i<l) s_i` yinelemesidir ve D2L Denklem 6.14 ile aynıdır. Bütün adımlar 1 ise D2L Denklem 6.11'e iner: *r* = 1 + Σₗ(*k*ₗ − 1).

**Üç gözlem.** (1) Dolgu *p*ₗ yalnız *a*ₗ'ye girer, *r*ₗ'ye girmez: dolgu alanın boyunu değil, yerini belirler (D2L §6.3.2.2). (2) Adım *s*ₗ kendi katmanının *r*ₗ'sine girmez; yalnız *sonraki* katmanların katkısını çarpar. (3) Havuzlama katmanı da formüle bir katman olarak girer: 2×2, adım 2'li havuz *r*'ye 1·*j*ₗ₋₁ ekler ve *j*'yi ikiye katlar.

> **Sonuç: alıcı alan yinelemesi.** *j*ₗ = *j*ₗ₋₁*s*ₗ, *r*ₗ = *r*ₗ₋₁ + (*k*ₗ − 1) *d*ₗ *j*ₗ₋₁, *a*ₗ = *a*ₗ₋₁ − *p*ₗ *j*ₗ₋₁; *r*₀ = *j*₀ = 1, *a*₀ = 0. Birim *i*'nin alanı [*a*ₗ + *ij*ₗ, *a*ₗ + *ij*ₗ + *r*ₗ − 1].

#### 3. Genişletmenin alıcı alana etkisi ve delikler

Genişletilmiş katman, etkin boyu *k*′ = *d*(*k* − 1) + 1 olan bir çekirdek gibi davranır (D2L Denklem 6.15). Yinelemede (*k*ₗ − 1) yerine (*k*′ₗ − 1) = *d*ₗ(*k*ₗ − 1) gelir; formüldeki *d*ₗ çarpanı budur. Örnek: adım 1, 3×3 çekirdek, genişletme *d*ₗ = 1, 2, 4, …, 2ᴹ⁻¹. Her katman 2 *d*ₗ ekler: `r_M = 1 + 2(1 + 2 + … + 2^(M−1)) = 2^(M+1) − 1`. Alan çözünürlük düşmeden üstel büyür (D2L §6.3.3.2).

**Dikkat: *r*ₗ bir *aralıktır*, dolu bir küme olmayabilir.** 2. adımdaki ispat en sol ve en sağ okumaya baktı. Aradaki okumalar arasında boşluk kalabilir. Ardışık iki okuma *q*ₘ ve *q*ₘ₊₁'in alanlarının başlangıçları *d*ₗ *j*ₗ₋₁ uzaktır; her biri *r*ₗ₋₁ uzunluğundadır. Alanlar birbirine değer ancak ve ancak

![Formül: r_{l-1} \ge d_l\,j_{l-1} .](gorsel/k2-form-03.png)

Bu koşul bozulursa aralıkta hiç okunmayan pikseller kalır. Buna ızgara etkisi (gridding) denir. Elle örnekte bunu sayıyla göreceğiz: 23 piksellik aralığın 2 pikseli çıktıyı hiç etkilemez.

#### 4. Etkin alıcı alan: tanım ve Gauss biçiminin türetilmesi

**Tanım.** Kuramsal alan "hangi pikseller etkileyebilir" der. "Ne kadar etkiler" demez. Etkiyi gradyanla ölç: merkezdeki çıkış birimi `y_c` için

![Formül: \mathrm{ERF}(t) = \left|\frac{\partial y_c}{\partial x_t}\right| .](gorsel/k2-form-04.png)

Rastgele ağda bunu birçok girdi ve ilklendirme üzerinden ortalarız. Luo vd. (2016) bu yöntemle etkin alanın merkezden uzaklaştıkça Gauss benzeri bir çanla söndüğünü gösterdi (D2L §6.2.4.2 bu sonucu aktarır).

**Türetme (doğrusal, eşit ağırlıklı ağ).** Varsayımlar: tek eksen; *n* katman (2. bölümdeki katman sayısı *M*; bu bölümde, kodda ve sınavda *n* = *M* yazılır); her katman *h*⁽ˡ⁾[*i*] = Σₘ₌₋₁¹ *w*[*m*] *h*⁽ˡ⁻¹⁾[*i* + *m*]; *w*[*m*] = 1/3; doğrusal (aktivasyon yok); *h*⁽⁰⁾ = *x*.

![Türetme kartı: 4. Etkin alıcı alan: tanım ve Gauss biçiminin türetilmesi](gorsel/k2-tur-02.png)

*Türetme kartı: Etkin alıcı alan: tanım ve Gauss biçiminin türetilmesi (adımlar numaralı).*

**2B.** 3×3 çekirdek, her ağırlık 1/9: *w*₂[*a*, *b*] = *w*[*a*] *w*[*b*]. Çekirdek ayrılabilir; gradyan haritası iki 1B dağılımın dış çarpımıdır. Satırlar üzerinden toplanınca 1B dağılım çıkar. Kod bu toplamla ölçer.

**Varsayımların sınırı.** İspat negatif olmayan, toplamı 1 olan ağırlıklar ve doğrusal ağ içindir. Rastgele işaretli ağırlık ve ReLU ile kesin bir ispat vermiyoruz. Ölçüm (kod, 2. bölüm) aynı merkezde yoğunlaşmayı gösterir. Luo vd., eğitimin etkin alanı genişlettiğini de bildirir; bu derste eğitilmiş ağ ölçmüyoruz.

> **Sonuç: etkin alıcı alan.** Kuramsal alan derinlikle doğrusal (2*n* + 1), etkin alanın genişliği karekökle (√(2*n*/3)) büyür. Derin bir ağın çıktısını çoğunlukla alanın merkezi belirler.

#### 5. Havuzlama: en büyük, ortalama, küresel ortalama

Havuzlama her kanala ayrı uygulanır ve öğrenilen parametresi yoktur (D2L §6.5; UDL §10.4.1). *k*×*k* pencere, adım *s*, kanal *c*:

![Formül: \text{en büyük: } y_c[i,j] = \max_{0 \le u,v < k} x_c[s i + u,\, s j + v], \qquad \text{ortalama: } y_c[i,j] = \frac{1}{k^2}\sum_{u,v} x_c[s i + u,\, s j + v] .](gorsel/k2-form-05.png)

Küresel ortalama havuzlama (global average pooling) pencereyi bütün haritaya genişletir: `g_c = (1/HW) Σ_(i,j) x_c[i, j]`. Her kanal tek sayıya iner; *C*×*H*×*W* tensör *C* boyutlu vektör olur. Sınıflandırıcıda tam bağlı katmandan önce kullanılır (D2L §6.5.3).

**Önerme (adımlı işlem = adım 1 + seyreltme).** Seyreltme (downsampling) işlecini (*D*ₛ*y*)[*i*] = *y*[*s* *i*] diye tanımla. Adım *s*'li evrişim de havuzlama da önce adım 1 ile hesaplanıp sonra *D*ₛ uygulanmış hâldir: opₛ = *D*ₛ∘op₁.

**İspat.** Adım 1'li işlemin *i*. çıkışı *x*[*i* − *p* + *md*] değerlerinden hesaplanır. Adım *s*'li işlemin *i*. çıkışı *x*[*si* − *p* + *md*] değerlerinden aynı formülle hesaplanır. Bu, adım 1'li çıkışın *si*. elemanıdır: (opₛ*x*)[*i*] = (op₁*x*)[*si*] = (*D*ₛ op₁*x*)[*i*]. `∎` (UDL Problem 10.15 aynı şeyi ağırlık matrisiyle sorar.) Bu önerme önemlidir: adımlı her işlemin kayma davranışı *D*ₛ'nin davranışına indirgenir.

**Ortalama havuzlama bir evrişimdir.** *k*×*k* ortalama havuz, her ağırlığı 1/*k*² olan, öğrenilmeyen bir derinlik evrişimidir (kanal başına ayrı, kanallar karışmaz). En büyük havuzlama doğrusal değildir; evrişim olarak yazılamaz.

#### 6. Adımlı evrişim ile havuzlama

İkisi de çözünürlüğü *s* kat düşürür ve alıcı alanı aynı formülle büyütür. Fark başka yerlerdedir:

![Tablo](gorsel/k2-tab-01.png)

Modern ağlar iki rolü ayırır: ara seyreltmeyi adım 2'li evrişim yapar, ağın sonunda küresel ortalama havuzlama durur (D2L §6.5.3).

#### 7. Öteleme eşdeğişirliği ve değişmezliği (ispatlı)

**Tanımlar** (UDL §10.1). *t*[·] bir dönüşüm olsun. *f*, *t*'ye göre

![Formül: \text{değişmezdir (invariant):}\quad f[t[x]] = f[x] \quad \text{(UDL Denklem 10.1)}, \qquad \text{eşdeğişirdir (equivariant):}\quad f[t[x]] = t[f[x]] \quad \text{(UDL Denklem 10.2)}.](gorsel/k2-form-06.png)

**Varsayım: dairesel sınır.** Sınırda sorun çıkmasın diye girdi uzunluğu *H* olsun ve indisler *H* modunda alınsın (dairesel dolgu). Öteleme `(T_τ x)[i] = x[i − τ]`. Sıfır dolgu ile sonuçlar yalnız sınırdan uzak bölgede geçerlidir (D2L §6.5.3).

**Teorem 1. Evrişim ötelemeye eşdeğişirdir.** *y*[*i*] = *b* + Σₘ *w*[*m*] *x*[*i* + *md* − *p*] olsun.

![Türetme kartı: 7. Öteleme eşdeğişirliği ve değişmezliği (ispatlı)](gorsel/k2-tur-03.png)

*Türetme kartı: Öteleme eşdeğişirliği ve değişmezliği (ispatlı) (adımlar numaralı).*

**Önerme 2.** Noktasal işlemler (ReLU, sapma ekleme, BatchNorm'un çıkarım hâli) eşdeğişirdir: `σ(T_τ x)[i] = σ(x[i − τ]) = T_τ (σ(x))[i]`. Adım 1'li en büyük havuzlama da eşdeğişirdir: Teorem 1'in ispatında toplam yerine en büyük değer koy; adımlar aynen geçer. Eşdeğişir işlemlerin bileşkesi eşdeğişirdir: *f*(*g*(*Tx*)) = *f*(*Tg*(*x*)) = *Tf*(*g*(*x*)).

**Teorem 3. Seyreltme yalnız adımın katı kaymalara eşdeğişirdir.** *H*, *s*'nin katı olsun. (a) *τ* = *sτ*′ ise `D_s T_(sτ′) = T_(τ′) D_s`. (b) *τ*, *s*'nin katı değilse bu eşitlik genelde hiçbir *τ*′ için sağlanmaz.

![Türetme kartı: 7. Öteleme eşdeğişirliği ve değişmezliği (ispatlı)](gorsel/k2-tur-04.png)

*Türetme kartı: Öteleme eşdeğişirliği ve değişmezliği (ispatlı) (adımlar numaralı).*

**Teorem 4. Küresel ortalama havuzlama ötelemeye değişmezdir.** *G*(*x*) = (1/*H*) Σᵢ₌₀ᴴ⁻¹ *x*[*i*]. `G(T_τ x) = (1/H) Σ_i x[i − τ]`. `i ↦ i − τ mod H` bir eşlemedir (her indis bir kez gelir). Toplamın sırası değişir, değeri değişmez: `G(T_τ x) = G(x)`. `∎` Aynı ispat küresel en büyük havuzlama için de geçerlidir.

**Sonuç 5 (sınıflandırıcı).** Ağ *F* = *G*∘*E* olsun; *E* adımları `s_1, …, s_M` olan katmanlardan oluşsun, toplam adım *S* = ∏ₗ *s*ₗ; sınır dairesel ve girdi uzunluğu *H*, *S*'nin katı olsun. O hâlde her *τ*′ tam sayısı için `F(T_(Sτ′) x) = F(x)`.

**İspat.** Her adımlı katmanı 5. bölümdeki önermeyle `D_(s_l)∘op_1` diye yaz. Soldan sağa yürü: adım 1'li işlemler `T_(Sτ′)`'yu olduğu gibi geçirir (Teorem 1, Önerme 2). *l*. seyreltmeden önce uzunluk *H*/(*s*₁⋯*s*ₗ₋₁)'dir; *H*, *S*'nin katı olduğundan bu uzunluk *s*ₗ'ye bölünür ve Teorem 3'ün koşulu sağlanır. İlk seyreltme `D_(s_1)`, Teorem 3(a) ile `T_(Sτ′)`'yu `T_((S/s_1)τ′)`'ya çevirir. Her seyreltmede kayma kendi adımına bölünür ve tam sayı kalır, çünkü *S* bütün adımların çarpımıdır. Sonunda `E(T_(Sτ′) x) = T_(τ′) E(x)`. Teorem 4 ile *G* kaymayı siler. `∎`

Toplam adımın katı olmayan kaymalar için garanti yoktur. Kod (4. bölüm) bunu ölçer: adım 2'li ağda 2 piksel kaymada hata 10⁻¹⁶, 1 piksel kaymada %10. D2L §6.5.3 aynı sonucu sözle verir. En büyük havuzlamanın verdiği değişmezlik ise yalnız "kısmi"dir (UDL §10.2): kayma pencerenin içinde kalırsa çıktı aynı kalır, pencere sınırını geçerse çıktı bir hücre atlar (D2L §6.5.2).

#### 8. Örtüşme ve bulanıklaştırarak seyreltme

Teorem 3(b)'deki karşı örnek bir örtüşme (aliasing) örneğidir. (1, 0, 1, 0, …) sinyali, örnekleme hızının izin verdiğinden hızlı değişir. Seyreltmeden sonra yüksek frekans sabit bir değere "katlanır" ve hangi sabit olduğu bir piksellik kaymaya bağlıdır. Örnekleme kuramı ve Nyquist sınırı [Aşama 4, Ders 0007](../../asama-4/lessons/0007-fourier-ornekleme-ve-piramitler.html)'de işlenir; burada yalnız CNN'e etkisini kullanıyoruz.

**Çare: önce alçak geçiren süzgeç, sonra seyreltme** (anti-aliasing). Örnek: [1, 2, 1]/4 bulanıklaştırma süzgeci. (1, 0, 1, 0, …)'a uygula: her konumda (0 + 2·1 + 0)/4 = 0,5 ya da (1 + 0 + 1)/4 = 0,5. Sonuç sabit 0,5; seyreltme kaymadan bağımsızdır. Zhang (2019) bunu ağa taşıdı (UDL Böl. 10 notları ve D2L §6.5.2 bu çalışmayı anar). En büyük havuzlamayı iki parçaya ayırdı:

![Formül: \text{MaxPool}_{s=2} = D_2 \circ \text{Max}_{s=1} \quad\longrightarrow\quad \text{MaxBlurPool} = D_2 \circ \text{Blur} \circ \text{Max}_{s=1} .](gorsel/k2-form-07.png)

Adım 1'li en büyük işlem eşdeğişirdir (Önerme 2). Bulanıklaştırma bir evrişimdir, o da eşdeğişirdir (Teorem 1). Örtüşmeyi yalnız *D*₂ üretir; ondan önce yüksek frekansı zayıflatmak katlanan enerjiyi azaltır. Kesin değişmezlik gelmez: [1, 2, 1]/4 süzgeci yüksek frekansı tamamen silmez. Adımlı evrişim için aynı fikir: evrişimi adım 1 ile yap, bulanıklaştır, sonra seyrelt.

> **Sonuç: eşdeğişirlik ve değişmezlik.** Evrişim, noktasal işlemler ve adım 1'li havuz ötelemeye eşdeğişirdir. Seyreltme yalnız adımın katı kaymalara eşdeğişirdir. Küresel havuzlama değişmezdir. Toplam adımı *S* olan ağ yalnız *S*'nin katı kaymalara kesin değişmezdir; bulanıklaştırma diğer kaymalarda hatayı azaltır.

#### 9. Gruplu evrişim

Gruplu evrişim (grouped convolution) *C*ᵢₙ girdi kanalını *g* ayrık gruba böler. Her grup *C*ᵢₙ/*g* kanaldan *C*ₒᵤₜ/*g* çıkış kanalı üretir; gruplar birbirini görmez (D2L §7.4.5.1). Koşul: *g*, hem *C*ᵢₙ'i hem *C*ₒᵤₜ'u böler. PyTorch'ta ağırlık şekli (*C*ₒᵤₜ, *C*ᵢₙ/*g*, *k*, *k*)'dır.

![Türetme kartı: 9. Gruplu evrişim](gorsel/k2-tur-05.png)

*Türetme kartı: Gruplu evrişim (adımlar numaralı).*

AlexNet iki GPU'ya sığmak için *g* = 2 kullandı; ResNeXt gruplu evrişimi doğruluk için kullanır (Ders 5.2, Konu 2). Bedeli: bir çıkış kanalı girdinin yalnız 1/*g*'sini görür.

#### 10. Derinlik ayrık evrişim ve maliyet oranı

İki adım (MobileNetV2 §3.1; D2L §7.5.1.1):

- **Derinlik adımı:** gruplu evrişimin uç hâli, *g* = *C*ᵢₙ, çıkış kanalı *C*ᵢₙ. Her kanal kendi *k*×*k* çekirdeğiyle süzülür; kanallar karışmaz.
- **Noktasal adım:** 1×1 standart evrişim, *C*ᵢₙ → *C*ₒᵤₜ. Uzamsal karışım yok, kanallar karışır.

Çıkış *H*×*W*, dolgu "same" (adım 1) varsay; sapma sayılmaz.

![Türetme kartı: 10. Derinlik ayrık evrişim ve maliyet oranı](gorsel/k2-tur-06.png)

*Türetme kartı: Derinlik ayrık evrişim ve maliyet oranı (adımlar numaralı).*

*k* = 3 ve büyük *C*ₒᵤₜ için oran 1/9'a yaklaşır; kazanç "8–9 kat"tır (MobileNetV2 §3.1). Kesin kazanç çarpanı *k*²*C*ₒᵤₜ/(*k*² + *C*ₒᵤₜ)'dur (aynı bölümün dipnotu). *C*ₒᵤₜ = 128, *k* = 3: 1152/137 = 8,41.

**Neyi kaybederiz?** Derinlik ayrık evrişim doğrusaldır. Noktasal ağırlık `P_(o,c)`, derinlik çekirdeği `D_c` olsun. Çıkış `y_o = Σ_c P_(o,c) (D_c ⋆ x_c) = Σ_c (P_(o,c)D_c) ⋆ x_c` (evrişimin doğrusallığı). Bu, çekirdekleri `K_(o,c) = P_(o,c)D_c` biçiminde zorlanmış bir standart evrişimdir (D2L §7.5.1.1). Her çıkış kanalı, girdi kanalı *c* için aynı uzamsal süzgecin bir katını kullanmak zorundadır. Standart evrişim her (*o*, *c*) çifti için bağımsız bir *k*×*k* süzgeç öğrenebilir. Kazanç bu kısıttan gelir.

![Standart evrişim ile derinlik ayrık evrişimin karşılaştırması](gorsel/k2-sek-03.png)

*Şekil 3. Üstte standart evrişim: her çıkış kanalı bütün girdi kanallarını kendi *k*×*k* süzgeciyle okur. Altta derinlik ayrık evrişim: derinlik adımı her kanalı ayrı süzer (*g* = *C*ᵢₙ), noktasal adım kanalları 1×1 ile karıştırır. Ara tensör ek bellek trafiği getirir (12. bölüm).*

#### 11. Kanal karıştırma neden gerekir

**Önerme.** Aynı *g* ile iki gruplu evrişim art arda gelirse ikinci katmanın *γ* grubundaki çıkışlar yalnız girdinin *γ* grubuna bağlıdır.

**İspat.** Kanalları grup sırasıyla diz. Gruplu evrişimin kanal bağlantı matrisi (hangi çıkış kanalı hangi girdi kanalını okur) blok köşegendir: *g* blok, her biri (*C*/*g*)×(*C*/*g*). İki katmanın bileşkesinin bağlantısı bu iki matrisin çarpımının sıfır olmayan desenidir. İki blok köşegen matrisin çarpımı aynı blok yapıda blok köşegendir. Yani gruplar arasında hiç bilgi geçmez. `∎` Ağ *g* bağımsız dar ağa bölünür.

**Kanal karıştırma (channel shuffle).** İki katman arasına bir kanal permütasyonu koy: *C* kanalı (*g*, *C*/*g*) tablosuna yaz, tabloyu çevir (transpoze), düzleştir. Yeni sıradaki *n* = *c*′ *g* + *γ* kanalı, eski sıradaki *γ* (*C*/*g*) + *c*′ kanalıdır. Ardışık her *g* yeni kanal, her eski gruptan tam bir kanal içerir. İkinci katmanın bir grubu *C*/*g* ardışık yeni kanalı okur. *C*/*g* ≥ *g* ise bu *C*/*g* kanal en az bir tam *g*'li dizi içerir; her eski gruptan en az bir kanal görür. İki katman sonra her çıkış bütün girdi kanallarına bağlıdır. Bu fikir ShuffleNet'in (Zhang vd., 2018) temelidir. ResNeXt aynı sorunu grupların iki yanına 1×1 standart evrişim koyarak çözer (D2L §7.4.5.1).

![Gruplu evrişimde kanal karıştırma](gorsel/k2-sek-04.png)

*Şekil 4. 8 kanal, *g* = 2 grup (her grupta 4 kanal), iki gruplu 1×1 evrişim (G1, G2). Çizgi rengi bilginin hangi girdi grubundan geldiğini gösterir. Solda mavi ve turuncu hiç karışmaz: ağ iki bağımsız dar ağa bölünür. Sağda G1 çıkışı (2, 4) tablosu çevrilerek yeniden sıralanır (yeni sıra 0, 4, 1, 5, 2, 6, 3, 7); G2'nin her grubu iki girdi grubundan da kanal alır. Koşul *C*/*g* = 4 ≥ *g* = 2 sağlanır.*

#### 12. MAC sayısı ile gerçek gecikme neden farklıdır

MAC yalnız aritmetiği sayar. Gerçek süre en az iki şeye bağlıdır: aritmetik ve bellek trafiği. Kaba bir model (çatı çizgisi, roofline; D2L §13.1.1):

![Formül: \text{süre} \approx \max\left( \frac{\mathrm{MAC}}{\text{MAC hızı}},\; \frac{\text{bayt}}{\text{bellek bant genişliği}} \right), \qquad I = \frac{\mathrm{MAC}}{\text{bayt}} \;\text{(aritmetik yoğunluk, arithmetic intensity)} .](gorsel/k2-form-08.png)

D2L yoğunluğu FLOP/bayt ile verir; 1 MAC = 2 FLOP olduğundan oradaki değer buradakinin 2 katıdır.

*I* küçükse işlem bellek sınırlıdır: işlemci veri bekler, MAC birimleri boş kalır. En az trafiği float32 (4 bayt) için hesapla: girdiyi bir kez oku, çıktıyı bir kez yaz, ağırlığı bir kez oku. Batch *B*, *C*ᵢₙ = *C*ₒᵤₜ = *C*, "same" dolgu, *BHW* büyük:

- **Standart:** *I* = *BHW* *C*²*k*²/(4(2 *BHW* *C* + *C*²*k*²)) ≈ *C* *k*²/8. *C* = 128, *k* = 3: yaklaşık 144.
- **Derinlik adımı:** *I* = *BHW* *C* *k*²/(4(2 *BHW* *C* + *C* *k*²)) ≈ *k*²/8 = 1,125. Kanal sayısından bağımsızdır.

Derinlik adımı MAC'i 128 kat azaltır ama okuyup yazdığı veri standart evrişiminkiyle aynıdır. Bu yüzden süresi MAC kadar düşmez. Başka etkenler de vardır: derinlik ayrık blok iki çekirdek çağrısı ve araya bir ara tensör (yazılıp yeniden okunur) ekler; küçük gruplar işlemci vektör birimlerini ve iş parçacıklarını iyi dolduramaz; kitaplığın seçtiği algoritma gruba göre değişir. D2L §7.4.5.1 aynı uyarıyı yapar: bellek trafiği aritmetik kadar küçülmez. Profil çıkarma ve bellek biçimi (`channels_last`) [Aşama 3, Ders 0028](../../asama-3/lessons/0028-performans-torch-compile.html)'de işlendi.

> **Sonuç: maliyet.** Gruplu: parametre ve MAC 1/*g*. Derinlik ayrık: oran 1/*C*ₒᵤₜ + 1/*k*². Ama derinlik adımının aritmetik yoğunluğu ≈ *k*²/8 MAC/bayt'tır; bellek sınırlıdır. Süre için ölç, MAC'e güvenme.

### Elle örnek

#### A. Dört katmanlı ağın alıcı alanı

Girdi 32×32. Katmanlar: conv1 (*k* = 3, *s* = 1, *p* = 1), conv2 (*k* = 3, *s* = 2, *p* = 1), havuz (*k* = 2, *s* = 2, *p* = 0), conv3 (*k* = 3, *s* = 1, *p* = 2, *d* = 2). Başlangıç *r*₀ = 1, *j*₀ = 1, *a*₀ = 0.

- **conv1.** *r*₁ = 1 + (3 − 1)·1·1 = 3. *a*₁ = 0 − 1·1 = −1. *j*₁ = 1·1 = 1. Boy: ⌊(32 + 2 − 2 − 1)/1⌋ + 1 = 32.
- **conv2.** *r*₂ = 3 + 2·1·1 = 5. *a*₂ = −1 − 1·1 = −2. *j*₂ = 1·2 = 2. Boy: ⌊(32 + 2 − 2 − 1)/2⌋ + 1 = ⌊31/2⌋ + 1 = 16.
- **havuz.** *r*₃ = 5 + (2 − 1)·1·2 = 7. *a*₃ = −2 − 0 = −2. *j*₃ = 2·2 = 4. Boy: ⌊(16 − 1 − 1)/2⌋ + 1 = 8.
- **conv3.** *r*₄ = 7 + (3 − 1)·2·4 = 23. *a*₄ = −2 − 2·4 = −10. *j*₄ = 4. Boy: ⌊(8 + 4 − 4 − 1)/1⌋ + 1 = 8.

Çıkış 8×8. Ortadaki birim *i* = 4: alan [*a*₄ + 4*j*₄, *a*₄ + 4*j*₄ + *r*₄ − 1] = [−10 + 16, 6 + 22] = [6, 28]. Boy 23.

**Delik denetimi** (3. bölüm). Her katmanda *r*ₗ₋₁ ≥ *d*ₗ *j*ₗ₋₁ mi? conv1: 1 ≥ 1 evet. conv2: 3 ≥ 1 evet. havuz: 5 ≥ 2 evet. conv3: 7 ≥ 2·4 = 8 *hayır*. conv3, havuz katmanının *q*, *q* + 2, *q* + 4 birimlerini okur. Bunların alanları 8 piksel aralıkla başlar, her biri 7 piksel sürer. Aralarında 1'er piksellik iki delik kalır. *i* = 4 için havuz birimleri *q* = 4 − 2 = 2, 4, 6; alanları [−2 + 2·4, …] = [6, 12], [14, 20], [22, 28]. Delikler: 13 ve 21. Aralığın 23 pikselinden 21'i çıktıyı etkiler.

#### B. Havuzlama

`X = [1 3 2 0; 4 2 1 5; 0 1 3 2; 2 6 1 1]`, 2×2 pencere, adım 2.

- En büyük: sol üst max(1, 3, 4, 2) = 4; sağ üst max(2, 0, 1, 5) = 5; sol alt max(0, 1, 2, 6) = 6; sağ alt max(3, 2, 1, 1) = 3. Sonuç `[4 5; 6 3]`.
- Ortalama: (1 + 3 + 4 + 2)/4 = 2,5; (2 + 0 + 1 + 5)/4 = 2; (0 + 1 + 2 + 6)/4 = 2,25; (3 + 2 + 1 + 1)/4 = 1,75.
- Küresel ortalama: satır toplamları 6, 12, 6, 10; toplam 34; 34/16 = 2,125. Dört ortalama havuz çıktısının ortalaması da (2,5 + 2 + 2,25 + 1,75)/4 = 2,125'tir: örtüşmeyen ortalama havuzdan sonra küresel ortalama değişmez.

#### C. Etkin alıcı alan, *n* = 2

*w* = (1, 1, 1)/3. İki kez evrişim: (1, 1, 1)\*(1, 1, 1) = (1, 2, 3, 2, 1); bölü 9. Konumlar −2, …, 2. Varyans: Σₜ *t*²*P*(*t*) = (4·1 + 1·2 + 0·3 + 1·2 + 4·1)/9 = 12/9 = 4/3. Formül: 2*n*/3 = 4/3. Tutar. Kuramsal alan 5 piksel; ama kütlenin 3/9'u tek merkez pikselde, 7/9'u ortadaki 3 pikseldedir.

#### D. Standart, gruplu ve derinlik ayrık evrişimin maliyeti

*C*ᵢₙ = 32, *C*ₒᵤₜ = 64, *k* = 3, çıkış 10×10, sapma yok.

- Standart: parametre 64·32·9 = 18 432. MAC = 100·18 432 = 1 843 200.
- Gruplu *g* = 4: parametre 18 432/4 = 4 608. MAC 460 800.
- Derinlik adımı: parametre 32·9 = 288. MAC 100·288 = 28 800.
- Noktasal adım: parametre 32·64 = 2 048. MAC 204 800.
- Derinlik ayrık toplam: parametre 2 336, MAC 233 600. Oran 2 336/18 432 = 0,126736. Formül: 1/64 + 1/9 = 0,015625 + 0,111111 = 0,126736. Tutar; kazanç 7,89 kat.

Kod bu dört katmanın parametresini ve `FlopCounterMode` MAC'ini basar (5. bölümün ilk dört satırı); sayılar birebir aynıdır.

### Kod

Dosya: `asama-5/kod/0002_alici_alan_maliyet.py`. Çalıştırma: `asama-5\.venv-gpu\Scripts\python.exe asama-5\kod\0002_alici_alan_maliyet.py`. Yalnız CPU, 4 iş parçacığı, bir dakikadan kısa (makine yüküne bağlı). Tohum sabit (`torch.manual_seed(0)`). Ortam: Python 3.12.10, PyTorch 2.15.0 (cu132 derlemesi, CPU'da), torchvision 0.29.2, NumPy 2.5.4, Matplotlib 3.11.2. Ek paket gerekmedi.

Altı bölüm. (1) `alici_alan` fonksiyonu katman listesi alır ve her katman için *r*, *j*, *a* ve delik bayrağını döndürür. Doğrulama: ağırlıkları pozitif, sapmasız bir ağ kurulur; ortadaki çıkış biriminin girdi gradyanı alınır; gradyanı sıfır olmayan satırlar formüldeki aralıkla karşılaştırılır. Pozitif ağırlık önemlidir: yollar birbirini götürmez. Havuz katmanı denetimde ortalama havuzdur, çünkü en büyük havuzun gradyanı yalnız en büyük konuma gider. Aynı denetim torchvision ResNet-18'e de uygulanır (ReLU özdeşlikle, en büyük havuz ortalama havuzla değiştirilir, ağırlıkların mutlak değeri alınır). (2) Doğrusal, eşit ağırlıklı ağda etkin alan ve ReLU'lu rastgele ağda |gradyan| ortalaması. (3) Havuzlama ve "adımlı = adım 1 + seyreltme" denetimi. (4) Dairesel dolgu ile eşdeğişirlik ve değişmezlik, float64. (5) Maliyet tablosu: parametre, formül MAC, `FlopCounterMode` MAC (FLOP / 2), CPU süresi (10 ısınma, 50 ölçüm), en az bellek trafiğiyle aritmetik yoğunluk. (6) Kanal karıştırma: gradyanla hangi girdi kanalının hangi çıkışa ulaştığı.

```
"""Ders 0002 — Alıcı alan, havuzlama ve derinlik ayrık evrişim.

Bölümler:
  1. Alıcı alan hesaplayıcı (katman listesi alır) ve girdi gradyanıyla doğrulama
  2. Etkin alıcı alan: girdi gradyanı, Gauss genişliği sqrt(2n/3)
  3. Havuzlama: elle örnek, adımlı işlem = adım 1 + seyreltme
  4. Öteleme eşdeğişirliği ve değişmezliği; örtüşme ve bulanıklaştırma
  5. Standart, gruplu ve derinlik ayrık evrişim: parametre, MAC, CPU süresi
  6. Kanal karıştırma: gruplu iki katmanda hangi girdi kanalı hangi çıkışa ulaşır
Yalnız CPU, bir dakikadan kısa (makine yüküne bağlı). Tohum sabit.
"""
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                         # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
torch.manual_seed(0)                          # tohum sabit
torch.set_num_threads(4)                      # süre ölçümü için sabit iş parçacığı sayısı


# ---------------------------------------------------------------------------
# 1. Alıcı alan hesaplayıcı
# ---------------------------------------------------------------------------
def alici_alan(katmanlar):
    """katmanlar: [(ad, tur, k, s, p, d)] listesi; tur 'conv', 'max' ya da 'avg'.
    Her katmandan sonra (r, j, a, bosluk) döndürür:
      r: alıcı alan boyu (girdi pikseli), j: atlama (iki komşu birimin girdi uzaklığı),
      a: 0 indisli birimin alıcı alanının ilk girdi pikseli (dolgu yüzünden negatif olabilir),
      bosluk: r_{l-1} < d_l j_{l-1} ise okunan birimlerin alanları birbirine değmez (delik kalır)."""
    r, j, a = 1, 1, 0                         # girdi katmanı: r0 = 1, j0 = 1, a0 = 0
    bosluk = False
    tablo = []
    for ad, tur, k, s, p, d in katmanlar:
        bosluk = bosluk or (k > 1 and r < d * j)   # bir kez delik açılırsa üst katmanlara taşınabilir
        r = r + (k - 1) * d * j               # r_l = r_{l-1} + (k_l - 1) d_l j_{l-1}
        a = a - p * j                         # a_l = a_{l-1} - p_l j_{l-1}
        j = j * s                             # j_l = j_{l-1} s_l  (en son güncellenir)
        tablo.append((ad, k, s, p, d, r, j, a, bosluk))
    return tablo


def cikis_boyu(n, k, s, p, d):
    """PyTorch Conv2d belgesindeki formül: floor((n + 2p - d(k-1) - 1)/s) + 1."""
    return (n + 2 * p - d * (k - 1) - 1) // s + 1


def ag_kur(katmanlar):
    """Tek kanallı, sapmasız, ağırlıkları pozitif ağ. Pozitif ağırlıkta gradyanlar birbirini
    götürmez; böylece gradyanı sıfır olmayan pikseller tam olarak alıcı alanı verir."""
    moduller = []
    for _, tur, k, s, p, d in katmanlar:
        if tur == "conv":
            m = nn.Conv2d(1, 1, k, stride=s, padding=p, dilation=d, bias=False)
            nn.init.uniform_(m.weight, 0.5, 1.5)
        else:                                 # gradyan denetiminde havuzlama = ortalama
            m = nn.AvgPool2d(k, stride=s, padding=p)
        moduller.append(m)
    return nn.Sequential(*moduller).double()


def gradyanla_alici_alan(katmanlar, n):
    """n x n girdi; son katmanın ortadaki biriminin girdi gradyanından satır aralığını ölç."""
    ag = ag_kur(katmanlar)
    x = torch.zeros(1, 1, n, n, dtype=torch.float64, requires_grad=True)
    y = ag(x)
    i = y.shape[-1] // 2                      # ortadaki birim (kenara değmesin)
    y[0, 0, i, i].backward()
    satir = (x.grad[0, 0].abs().sum(dim=1) > 0).nonzero().flatten().tolist()
    delik = sorted(set(range(satir[0], satir[-1] + 1)) - set(satir))   # aralıktaki etkisiz satırlar
    return i, y.shape[-1], satir[0], satir[-1], delik


print("=== 1. Alıcı alan hesaplayıcı ve gradyanla doğrulama ===")
ornekler = {
    "Elle örnek": [("conv1", "conv", 3, 1, 1, 1), ("conv2", "conv", 3, 2, 1, 1),
                   ("havuz", "avg", 2, 2, 0, 1), ("conv3", "conv", 3, 1, 2, 2)],
    "UDL Problem 10.11": [("H1", "conv", 5, 2, 2, 1), ("H2", "conv", 3, 1, 1, 1),
                          ("H3", "conv", 5, 1, 4, 2)],
    "D2L, adımlar (1,1,1)": [(f"c{i}", "conv", 3, 1, 1, 1) for i in range(1, 4)],
    "D2L, adımlar (2,2,1)": [("c1", "conv", 3, 2, 1, 1), ("c2", "conv", 3, 2, 1, 1),
                             ("c3", "conv", 3, 1, 1, 1)],
}
for baslik, katmanlar in ornekler.items():
    print(f"-- {baslik}")
    print("  katman  k  s  p  d |   r   j    a  delik?")
    for ad, k, s, p, d, r, j, a, bos in alici_alan(katmanlar):
        print(f"  {ad:6s} {k:2d} {s:2d} {p:2d} {d:2d} | {r:3d} {j:3d} {a:4d}  {'evet' if bos else 'hayır'}")
    n = 32 if baslik == "Elle örnek" else 64
    i, boy, ilk, son, delik = gradyanla_alici_alan(katmanlar, n)
    _, _, _, _, _, r, j, a, _ = alici_alan(katmanlar)[-1]
    bek_ilk, bek_son = a + i * j, a + i * j + r - 1
    print(f"  girdi {n}x{n}, çıkış {boy}x{boy}, birim i={i}: gradyan satırları [{ilk}, {son}], "
          f"formül [{bek_ilk}, {bek_son}], boy {son - ilk + 1} -> "
          f"{'TUTTU' if (ilk, son) == (bek_ilk, bek_son) else 'TUTMADI'}; aralıkta etkisiz satırlar {delik}")
print("Elle örnek çıkış boyları:", [cikis_boyu(32, 3, 1, 1, 1), cikis_boyu(32, 3, 2, 1, 1),
                                    cikis_boyu(16, 2, 2, 0, 1), cikis_boyu(8, 3, 1, 2, 2)])

# ResNet-18 ana yolu: kök (7x7 adım 2, 3x3 havuz adım 2) + 4 aşama x 2 temel blok x 2 conv 3x3
resnet18 = [("conv1", "conv", 7, 2, 3, 1), ("maxpool", "max", 3, 2, 1, 1)]
for asama in range(1, 5):
    for b in range(4):
        s = 2 if (asama > 1 and b == 0) else 1
        resnet18.append((f"l{asama}.{b}", "conv", 3, s, 1, 1))
rn = alici_alan(resnet18)
print("ResNet-18 aşama sonları (r, j):", [(t[0], t[5], t[6]) for t in rn if t[0].endswith(".3")])

# torchvision ResNet-18 ile gradyan denetimi: ReLU -> özdeşlik, maxpool -> avgpool, ağırlık |w|
import torchvision
model = torchvision.models.resnet18(weights=None).double().eval()
for mod in model.modules():
    if isinstance(mod, nn.Conv2d):
        mod.weight.data.abs_()
model.relu = nn.Identity()
for blok in [b for katman in (model.layer1, model.layer2, model.layer3, model.layer4) for b in katman]:
    blok.relu = nn.Identity()
model.maxpool = nn.AvgPool2d(3, 2, 1)
govde = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool,
                      model.layer1, model.layer2, model.layer3, model.layer4)
x = torch.zeros(1, 3, 768, 768, dtype=torch.float64, requires_grad=True)
y = govde(x)
i = y.shape[-1] // 2
y[0, :, i, i].sum().backward()
satir = (x.grad[0].abs().sum(dim=(0, 2)) > 0).nonzero().flatten()
_, _, _, _, _, r, j, a, _ = rn[-1]
print(f"torchvision ResNet-18, girdi 768x768, layer4 çıkışı {y.shape[-1]}x{y.shape[-1]}, birim i={i}: "
      f"gradyan [{int(satir.min())}, {int(satir.max())}] (boy {int(satir.max() - satir.min()) + 1}), "
      f"formül [{a + i * j}, {a + i * j + r - 1}] (boy {r})")


# ---------------------------------------------------------------------------
# 2. Etkin alıcı alan
# ---------------------------------------------------------------------------
print("\n=== 2. Etkin alıcı alan ===")


def dogrusal_tekduze_erf(n_katman):
    """n katman 3x3, ağırlıklar 1/9, doğrusal. Ortadaki çıkışın girdi gradyanı."""
    boy = 2 * n_katman + 9
    x = torch.zeros(1, 1, boy, boy, dtype=torch.float64, requires_grad=True)
    w = torch.full((1, 1, 3, 3), 1 / 9, dtype=torch.float64)
    h = x
    for _ in range(n_katman):
        h = F.conv2d(h, w, padding=1)
    c = boy // 2
    h[0, 0, c, c].backward()
    return x.grad[0, 0]


def std_1b(g):
    """2B gradyan haritasını satırlara topla, olasılık dağılımı gibi standart sapmasını al."""
    p = g.sum(dim=1)
    p = p / p.sum()
    m = torch.arange(len(p), dtype=torch.float64)
    mu = (p * m).sum()
    return float(((p * (m - mu) ** 2).sum()).sqrt())


g2 = dogrusal_tekduze_erf(2)
p2 = g2.sum(dim=1) / g2.sum()
print("n=2, satır profili x9:", (9 * p2[p2 > 0]).round().int().tolist(),
      f"| varyans {std_1b(g2) ** 2:.6f} (2n/3 = {4 / 3:.6f})")
derinlikler = [5, 10, 20, 40]
olculen = []
for n_k in derinlikler:
    g = dogrusal_tekduze_erf(n_k)
    sd = std_1b(g)
    olculen.append(sd)
    p = g.sum(dim=1) / g.sum()
    c = len(p) // 2
    yari = int(math.ceil(2 * sd))             # merkezden +-2 std
    kutle = float(p[c - yari:c + yari + 1].sum())
    print(f"n={n_k:2d}: kuramsal alıcı alan {2 * n_k + 1:3d} piksel | ölçülen std {sd:.6f}, "
          f"sqrt(2n/3) = {math.sqrt(2 * n_k / 3):.6f} | merkezdeki {2 * yari + 1} piksel "
          f"(+-2 std) kütlenin {kutle:.4f}'i | std / (kuramsal yarı genişlik) = {sd / n_k:.3f}")


def relu_ag_erf(n_katman, kanal=8, boy=64, tekrar=16):
    """Kaiming ilklendirmeli, ReLU'lu rastgele ağ; |gradyan| ortalaması (Luo vd. 2016 yöntemi)."""
    toplam = torch.zeros(boy, boy, dtype=torch.float64)
    for t in range(tekrar):
        torch.manual_seed(100 + t)
        katmanlar = [nn.Conv2d(1, kanal, 3, padding=1)]
        for _ in range(n_katman - 1):
            katmanlar += [nn.ReLU(), nn.Conv2d(kanal, kanal, 3, padding=1)]
        ag = nn.Sequential(*katmanlar).double()
        for m in ag.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        x = torch.randn(1, 1, boy, boy, dtype=torch.float64, requires_grad=True)
        y = ag(x)
        y[0, :, boy // 2, boy // 2].sum().backward()
        toplam += x.grad[0, 0].abs()
    return toplam / tekrar


g_relu = relu_ag_erf(10)
sd_relu = std_1b(g_relu)
c = 32
icerde = float(g_relu[c - 10:c + 11, c - 10:c + 11].sum() / g_relu.sum())
merkez = float(g_relu[c - 3:c + 4, c - 3:c + 4].sum() / g_relu.sum())
disari = int((g_relu.abs() > 0).sum() - g_relu[c - 10:c + 11, c - 10:c + 11].gt(0).sum())
print(f"ReLU ağı, 10 katman 3x3 (kuramsal alıcı alan 21x21): ölçülen std {sd_relu:.3f} | "
      f"21x21 kare içinde kütle {icerde:.4f} (dışarıda sıfır olmayan piksel: {disari}) | "
      f"merkezdeki 7x7 (alanın %{100 * 49 / 441:.1f}'i) kütlenin {merkez:.4f}'i")

g20 = dogrusal_tekduze_erf(20)
fig, eksen = plt.subplots(1, 3, figsize=(13, 4))
eksen[0].imshow(g20.numpy(), cmap="viridis")
eksen[0].set_title("Doğrusal, 20 katman 3x3, ağırlık 1/9\nkuramsal alıcı alan 41x41")
eksen[1].imshow(g_relu.numpy(), cmap="viridis")
eksen[1].add_patch(plt.Rectangle((c - 10.5, c - 10.5), 21, 21, fill=False, ec="w", ls="--"))
eksen[1].set_title("ReLU ağı, 10 katman, 16 deneme ortalaması\nkesikli kare: kuramsal 21x21")
n_s = np.arange(1, 41)
eksen[2].plot(n_s, n_s, "--", label="kuramsal yarı genişlik n")
eksen[2].plot(n_s, np.sqrt(2 * n_s / 3), label="sqrt(2n/3) (kuram, std)")
eksen[2].plot(derinlikler, olculen, "o", label="ölçülen std (gradyan)")
eksen[2].set_xlabel("katman sayısı n")
eksen[2].set_ylabel("piksel")
eksen[2].legend()
eksen[2].set_title("Kuramsal alan doğrusal, etkin alan karekök büyür")
for e in eksen[:2]:
    e.set_xticks([])
    e.set_yticks([])
fig.tight_layout()
fig.savefig(CIKTI / "0002_etkin_alici_alan.png", dpi=110)
plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Havuzlama
# ---------------------------------------------------------------------------
print("\n=== 3. Havuzlama ===")
X = torch.tensor([[1., 3, 2, 0], [4, 2, 1, 5], [0, 1, 3, 2], [2, 6, 1, 1]]).view(1, 1, 4, 4)
print("en büyük havuzlama 2x2 adım 2:", F.max_pool2d(X, 2).view(2, 2).tolist())
print("ortalama havuzlama 2x2 adım 2:", F.avg_pool2d(X, 2).view(2, 2).tolist())
print("küresel ortalama havuzlama  :", F.adaptive_avg_pool2d(X, 1).item())

x = torch.randn(2, 4, 17, 17, dtype=torch.float64)
w = torch.randn(6, 4, 3, 3, dtype=torch.float64)
fark1 = (F.conv2d(x, w, stride=2, padding=1) - F.conv2d(x, w, padding=1)[..., ::2, ::2]).abs().max()
fark2 = (F.max_pool2d(x, 3, 2, 1) - F.max_pool2d(x, 3, 1, 1)[..., ::2, ::2]).abs().max()
w_ort = torch.full((4, 1, 2, 2), 0.25, dtype=torch.float64)
fark3 = (F.avg_pool2d(x, 2) - F.conv2d(x, w_ort, stride=2, groups=4)).abs().max()
print(f"adım 2'li evrişim = adım 1 + [::2] seyreltme, en büyük fark: {float(fark1):.1e}")
print(f"adım 2'li en büyük havuzlama = adım 1 + seyreltme, en büyük fark: {float(fark2):.1e}")
print(f"ortalama havuzlama = sabit 1/4 ağırlıklı derinlik evrişimi, en büyük fark: {float(fark3):.1e}")
conv_s2 = nn.Conv2d(64, 64, 3, stride=2, padding=1)
print(f"64 kanalda parametre: adım 2'li 3x3 evrişim {sum(p.numel() for p in conv_s2.parameters())}, "
      f"havuzlama 0")


# ---------------------------------------------------------------------------
# 4. Eşdeğişirlik, değişmezlik ve örtüşme
# ---------------------------------------------------------------------------
print("\n=== 4. Öteleme eşdeğişirliği, değişmezliği ve örtüşme ===")


def kaydir(t, tau):
    """Dairesel öteleme T_tau: (T x)[i] = x[i - tau], iki eksende."""
    return torch.roll(t, shifts=(tau, tau), dims=(-2, -1))


def dairesel_conv(t, w, stride=1, groups=1):
    k = w.shape[-1]
    return F.conv2d(F.pad(t, (k // 2,) * 4, mode="circular"), w, stride=stride, groups=groups)


torch.manual_seed(1)
x = torch.randn(8, 3, 32, 32, dtype=torch.float64)
w1 = torch.randn(16, 3, 3, 3, dtype=torch.float64)
w2 = torch.randn(16, 16, 3, 3, dtype=torch.float64)


def E(t):                                     # adım 1: evrişim, ReLU, evrişim
    return dairesel_conv(F.relu(dairesel_conv(t, w1)), w2)


def goreli(a, b):
    return float((a - b).norm() / b.norm())


print(f"adım 1'li ağ, tau=1: ||E(Tx) - T E(x)|| / ||E(x)|| = {goreli(E(kaydir(x, 1)), kaydir(E(x), 1)):.1e}")
G = lambda t: t.mean(dim=(-2, -1))            # küresel ortalama havuzlama
print(f"adım 1'li ağ + küresel ortalama, tau=1: değişmezlik hatası {goreli(G(E(kaydir(x, 1))), G(E(x))):.1e}")


def E2(t):                                    # adım 2'li ağ (ilk evrişim adım 2)
    return dairesel_conv(F.relu(dairesel_conv(t, w1, stride=2)), w2)


print(f"adım 2'li ağ, tau=2: ||E2(T2 x) - T1 E2(x)|| / ||E2(x)|| = "
      f"{goreli(E2(kaydir(x, 2)), kaydir(E2(x), 1)):.1e}")
print(f"adım 2'li ağ, tau=1: ||E2(T1 x) - E2(x)|| / ||E2(x)|| = {goreli(E2(kaydir(x, 1)), E2(x)):.3f}")
print(f"adım 2'li ağ + küresel ortalama: tau=2 hatası {goreli(G(E2(kaydir(x, 2))), G(E2(x))):.1e}, "
      f"tau=1 hatası {goreli(G(E2(kaydir(x, 1))), G(E2(x))):.4f}")

a = torch.tensor([1., 0.] * 8)
print("alternatif sinyal 1,0,1,0,...  [::2] seyreltme:", a[::2].tolist())
print("bir piksel kaydırılmış sinyal  [::2] seyreltme:", torch.roll(a, 1)[::2].tolist())
bulanik = lambda s: (torch.roll(s, 1) + 2 * s + torch.roll(s, -1)) / 4   # [1,2,1]/4, dairesel
print("önce [1,2,1]/4 bulanıklaştır, sonra seyrelt:", bulanik(a)[::2].tolist(),
      "| kaydırılmış:", bulanik(torch.roll(a, 1))[::2].tolist())

b1 = torch.tensor([1., 2, 1], dtype=torch.float64)
B = (b1[:, None] * b1[None, :] / 16).expand(16, 1, 3, 3).contiguous()   # 2B bulanıklaştırma, kanal başına


def havuz_max(t):                             # en büyük havuzlama 2x2, adım 2 (dairesel dolgu gerekmez)
    return F.max_pool2d(t, 2, 2)


def havuz_maxblur(t):                         # Zhang (2019) MaxBlurPool: max adım 1 -> bulanık -> seyrelt
    m = F.max_pool2d(F.pad(t, (0, 1, 0, 1), mode="circular"), 2, 1)
    return dairesel_conv(m, B, groups=16)[..., ::2, ::2]


def havuz_ort(t):
    return F.avg_pool2d(t, 2, 2)


def seyrelt(t):                               # adım 2'li 1x1 evrişimin uzamsal kısmı: yalnız [::2]
    return t[..., ::2, ::2]


def bulanik_seyrelt(t):
    return dairesel_conv(t, B, groups=16)[..., ::2, ::2]


w3 = torch.randn(16, 16, 3, 3, dtype=torch.float64)
duyarlilik = {}
for ad, h in [("seyreltme [::2]", seyrelt), ("en büyük havuz 2x2", havuz_max),
              ("ortalama havuz 2x2", havuz_ort), ("bulanık + seyreltme", bulanik_seyrelt),
              ("MaxBlurPool", havuz_maxblur)]:
    f = lambda t: G(F.relu(dairesel_conv(h(F.relu(dairesel_conv(t, w1))), w3)))
    d1 = goreli(f(kaydir(x, 1)), f(x))
    d2 = goreli(f(kaydir(x, 2)), f(x))
    duyarlilik[ad] = d1
    print(f"{ad:20s}: 1 piksel kaydırmada çıktı değişimi {d1:.4f} | 2 piksel kaydırmada {d2:.1e}")

fig, eksen = plt.subplots(1, 2, figsize=(11, 3.6))
eksen[0].stem(np.arange(16), a.numpy(), basefmt=" ", label="x: 1,0,1,0,...")
eksen[0].plot(np.arange(0, 16, 2), a[::2].numpy(), "s", ms=9, mfc="none", label="x[::2] (hep 1)")
eksen[0].plot(np.arange(0, 16, 2), torch.roll(a, 1)[::2].numpy() - 0.05, "x", ms=9,
              label="(T1 x)[::2] (hep 0)")
eksen[0].plot(np.arange(0, 16, 2), bulanik(a)[::2].numpy(), "D", ms=6,
              label="bulanık sonra seyrelt (hep 0,5)")
eksen[0].set_ylim(-0.2, 1.9)
eksen[0].legend(fontsize=8, loc="upper center", ncol=2)
eksen[0].set_title("Örtüşme: 1 piksel kayma çıktıyı 1'den 0'a çevirir")
adlar = list(duyarlilik)
eksen[1].barh(adlar, [duyarlilik[k] for k in adlar], color="#1f5fbf")
eksen[1].set_xlabel("1 piksel kaydırmada göreli çıktı değişimi (küresel ortalama sonrası)")
eksen[1].invert_yaxis()
eksen[1].set_title("Bulanıklaştırma kayma duyarlılığını düşürür")
fig.tight_layout()
fig.savefig(CIKTI / "0002_kayma_duyarliligi.png", dpi=110)
plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Standart, gruplu ve derinlik ayrık evrişim: parametre, MAC, CPU süresi
# ---------------------------------------------------------------------------
print("\n=== 5. Parametre, MAC ve CPU süresi (C_in = C_out = 128, 56x56, k = 3, batch 8, float32) ===")
C, H, k, Bt = 128, 56, 3, 8
with torch.inference_mode():                  # elle örnek: C_in=32, C_out=64, k=3, 10x10 çıkış
    xe = torch.randn(1, 32, 10, 10)
    for ad, m in [("standart", nn.Conv2d(32, 64, 3, padding=1, bias=False)),
                  ("gruplu g=4", nn.Conv2d(32, 64, 3, padding=1, groups=4, bias=False)),
                  ("derinlik", nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False)),
                  ("noktasal", nn.Conv2d(32, 64, 1, bias=False))]:
        with FlopCounterMode(display=False) as sayac:
            m(xe)
        print(f"elle örnek {ad:10s}: parametre {sum(p.numel() for p in m.parameters()):6d}, "
              f"MAC {sayac.get_total_flops() // 2:8d}")


class DerinlikAyrik(nn.Module):
    def __init__(self, c_in, c_out, k):
        super().__init__()
        self.derinlik = nn.Conv2d(c_in, c_in, k, padding=k // 2, groups=c_in, bias=False)
        self.noktasal = nn.Conv2d(c_in, c_out, 1, bias=False)

    def forward(self, t):
        return self.noktasal(self.derinlik(t))


turler = [("standart (g=1)", nn.Conv2d(C, C, k, padding=1, bias=False), C * C * k * k),
          ("gruplu g=2", nn.Conv2d(C, C, k, padding=1, groups=2, bias=False), C * C * k * k // 2),
          ("gruplu g=8", nn.Conv2d(C, C, k, padding=1, groups=8, bias=False), C * C * k * k // 8),
          ("gruplu g=32", nn.Conv2d(C, C, k, padding=1, groups=32, bias=False), C * C * k * k // 32),
          ("yalnız derinlik (g=128)", nn.Conv2d(C, C, k, padding=1, groups=C, bias=False), C * k * k),
          ("yalnız noktasal 1x1", nn.Conv2d(C, C, 1, bias=False), C * C),
          ("derinlik ayrık", DerinlikAyrik(C, C, k), C * k * k + C * C)]
x = torch.randn(Bt, C, H, H)
sonuc = []
print(f"{'tür':24s} {'parametre':>9s} {'MAC formül':>12s} {'MAC sayaç':>12s} {'MAC oranı':>9s} "
      f"{'ortanca ms':>10s} {'en kısa ms':>10s} {'süre oranı':>10s} {'MAC/bayt':>8s}")
with torch.inference_mode():
    for ad, m, param_formul in turler:
        param = sum(p.numel() for p in m.parameters())
        mac_formul = Bt * H * H * param_formul        # her çıkış konumunda her ağırlık bir kez çarpılır
        with FlopCounterMode(display=False) as sayac:
            y = m(x)
        mac_sayac = sayac.get_total_flops() // 2        # 1 MAC = 2 FLOP
        for _ in range(10):                             # ısınma
            m(x)
        sureler = []
        for _ in range(50):
            t0 = time.perf_counter()
            m(x)
            sureler.append(time.perf_counter() - t0)
        ms = 1000 * float(np.median(sureler))          # ortanca: tipik süre
        ms_min = 1000 * float(np.min(sureler))         # en kısa: gürültüsü en az olan
        ara_bayt = 0 if ad != "derinlik ayrık" else 2 * x.numel() * 4   # ara tensör: yaz + oku
        bayt = 4 * (x.numel() + y.numel() + param) + ara_bayt           # en az bellek trafiği
        sonuc.append((ad, param, mac_formul, mac_sayac, ms, mac_sayac / bayt, ms_min))
        assert param == param_formul and mac_formul == mac_sayac
for ad, param, mac_f, mac_s, ms, yogunluk, ms_min in sonuc:
    print(f"{ad:24s} {param:9d} {mac_f:12d} {mac_s:12d} {mac_s / sonuc[0][3]:9.4f} {ms:10.2f} "
          f"{ms_min:10.2f} {ms_min / sonuc[0][6]:10.3f} {yogunluk:8.1f}")
oran = sonuc[-1][3] / sonuc[0][3]
print(f"derinlik ayrık MAC oranı {oran:.6f}, formül 1/C_out + 1/k^2 = {1 / C + 1 / k ** 2:.6f}")
print(f"MAC kazancı {1 / oran:.2f} kat, süre kazancı (en kısa süreyle) {sonuc[0][6] / sonuc[-1][6]:.2f} kat")
print(f"yalnız derinlik: MAC oranı {sonuc[4][3] / sonuc[0][3]:.4f}, süre oranı (en kısa) {sonuc[4][6] / sonuc[0][6]:.3f}")

fig, e = plt.subplots(figsize=(9, 4))
yer = np.arange(len(sonuc))
e.bar(yer - 0.2, [s[3] / sonuc[0][3] for s in sonuc], 0.4, label="MAC oranı", color="#1f5fbf")
e.bar(yer + 0.2, [s[6] / sonuc[0][6] for s in sonuc], 0.4, label="CPU süre oranı (en kısa)", color="#c2571a")
e.set_yscale("log")
e.set_xticks(yer)
e.set_xticklabels([s[0] for s in sonuc], rotation=20, ha="right", fontsize=8)
e.set_ylabel("standart evrişime oran (log)")
e.set_title("MAC ne kadar düşerse düşsün, süre aynı oranda düşmez")
e.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0002_mac_sure.png", dpi=110)
plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Kanal karıştırma
# ---------------------------------------------------------------------------
print("\n=== 6. Kanal karıştırma (C = 16, g = 4, iki gruplu 1x1 evrişim) ===")


def kanal_karistir(t, g):
    """(B, C, H, W) -> (B, g, C/g, H, W) -> eksen 1 ile 2'yi değiştir -> (B, C, H, W)."""
    b, c, h, w_ = t.shape
    return t.view(b, g, c // g, h, w_).transpose(1, 2).reshape(b, c, h, w_)


print("karıştırma sırası (16 kanal, g=4):", kanal_karistir(torch.arange(16.).view(1, 16, 1, 1), 4).flatten().int().tolist())
g1 = nn.Conv2d(16, 16, 1, groups=4, bias=False)
g2 = nn.Conv2d(16, 16, 1, groups=4, bias=False)
for m in (g1, g2):
    nn.init.uniform_(m.weight, 0.5, 1.5)
for karistir in (False, True):
    ulasan = []
    for o in range(16):
        x = torch.zeros(1, 16, 1, 1, requires_grad=True)
        h = g1(x)
        if karistir:
            h = kanal_karistir(h, 4)
        g2(h)[0, o].sum().backward()
        ulasan.append(int((x.grad.flatten() != 0).sum()))
    print(f"karıştırma {'var' if karistir else 'yok'}: her çıkış kanalına ulaşan girdi kanalı sayısı "
          f"{sorted(set(ulasan))}; çıkış 0 için girdi kanalları ->",
          end=" ")
    x = torch.zeros(1, 16, 1, 1, requires_grad=True)
    h = g1(x)
    h = kanal_karistir(h, 4) if karistir else h
    g2(h)[0, 0].sum().backward()
    print((x.grad.flatten() != 0).nonzero().flatten().tolist())
print("\nPNG dosyaları:", sorted(p.name for p in CIKTI.glob("0002_*.png")))
```

Gerçek çıktı (standart çıktı birebir; PyTorch standart hata akışına bir satır "triton not found" uyarısı yazar, CPU sayımını etkilemez):

```
=== 1. Alıcı alan hesaplayıcı ve gradyanla doğrulama ===
-- Elle örnek
  katman  k  s  p  d |   r   j    a  delik?
  conv1   3  1  1  1 |   3   1   -1  hayır
  conv2   3  2  1  1 |   5   2   -2  hayır
  havuz   2  2  0  1 |   7   4   -2  hayır
  conv3   3  1  2  2 |  23   4  -10  evet
  girdi 32x32, çıkış 8x8, birim i=4: gradyan satırları [6, 28], formül [6, 28], boy 23 -> TUTTU; aralıkta etkisiz satırlar [13, 21]
-- UDL Problem 10.11
  katman  k  s  p  d |   r   j    a  delik?
  H1      5  2  2  1 |   5   2   -2  hayır
  H2      3  1  1  1 |   9   2   -4  hayır
  H3      5  1  4  2 |  25   2  -12  hayır
  girdi 64x64, çıkış 32x32, birim i=16: gradyan satırları [20, 44], formül [20, 44], boy 25 -> TUTTU; aralıkta etkisiz satırlar []
-- D2L, adımlar (1,1,1)
  katman  k  s  p  d |   r   j    a  delik?
  c1      3  1  1  1 |   3   1   -1  hayır
  c2      3  1  1  1 |   5   1   -2  hayır
  c3      3  1  1  1 |   7   1   -3  hayır
  girdi 64x64, çıkış 64x64, birim i=32: gradyan satırları [29, 35], formül [29, 35], boy 7 -> TUTTU; aralıkta etkisiz satırlar []
-- D2L, adımlar (2,2,1)
  katman  k  s  p  d |   r   j    a  delik?
  c1      3  2  1  1 |   3   2   -1  hayır
  c2      3  2  1  1 |   7   4   -3  hayır
  c3      3  1  1  1 |  15   4   -7  hayır
  girdi 64x64, çıkış 16x16, birim i=8: gradyan satırları [25, 39], formül [25, 39], boy 15 -> TUTTU; aralıkta etkisiz satırlar []
Elle örnek çıkış boyları: [32, 16, 8, 8]
ResNet-18 aşama sonları (r, j): [('l1.3', 43, 4), ('l2.3', 99, 8), ('l3.3', 211, 16), ('l4.3', 435, 32)]
torchvision ResNet-18, girdi 768x768, layer4 çıkışı 24x24, birim i=12: gradyan [167, 601] (boy 435), formül [167, 601] (boy 435)

=== 2. Etkin alıcı alan ===
n=2, satır profili x9: [1, 2, 3, 2, 1] | varyans 1.333333 (2n/3 = 1.333333)
n= 5: kuramsal alıcı alan  11 piksel | ölçülen std 1.825742, sqrt(2n/3) = 1.825742 | merkezdeki 9 piksel (+-2 std) kütlenin 0.9918'i | std / (kuramsal yarı genişlik) = 0.365
n=10: kuramsal alıcı alan  21 piksel | ölçülen std 2.581989, sqrt(2n/3) = 2.581989 | merkezdeki 13 piksel (+-2 std) kütlenin 0.9907'i | std / (kuramsal yarı genişlik) = 0.258
n=20: kuramsal alıcı alan  41 piksel | ölçülen std 3.651484, sqrt(2n/3) = 3.651484 | merkezdeki 17 piksel (+-2 std) kütlenin 0.9814'i | std / (kuramsal yarı genişlik) = 0.183
n=40: kuramsal alıcı alan  81 piksel | ölçülen std 5.163978, sqrt(2n/3) = 5.163978 | merkezdeki 23 piksel (+-2 std) kütlenin 0.9748'i | std / (kuramsal yarı genişlik) = 0.129
ReLU ağı, 10 katman 3x3 (kuramsal alıcı alan 21x21): ölçülen std 3.438 | 21x21 kare içinde kütle 1.0000 (dışarıda sıfır olmayan piksel: 0) | merkezdeki 7x7 (alanın %11.1'i) kütlenin 0.4527'i

=== 3. Havuzlama ===
en büyük havuzlama 2x2 adım 2: [[4.0, 5.0], [6.0, 3.0]]
ortalama havuzlama 2x2 adım 2: [[2.5, 2.0], [2.25, 1.75]]
küresel ortalama havuzlama  : 2.125
adım 2'li evrişim = adım 1 + [::2] seyreltme, en büyük fark: 3.6e-15
adım 2'li en büyük havuzlama = adım 1 + seyreltme, en büyük fark: 0.0e+00
ortalama havuzlama = sabit 1/4 ağırlıklı derinlik evrişimi, en büyük fark: 0.0e+00
64 kanalda parametre: adım 2'li 3x3 evrişim 36928, havuzlama 0

=== 4. Öteleme eşdeğişirliği, değişmezliği ve örtüşme ===
adım 1'li ağ, tau=1: ||E(Tx) - T E(x)|| / ||E(x)|| = 3.5e-17
adım 1'li ağ + küresel ortalama, tau=1: değişmezlik hatası 1.0e-16
adım 2'li ağ, tau=2: ||E2(T2 x) - T1 E2(x)|| / ||E2(x)|| = 7.1e-17
adım 2'li ağ, tau=1: ||E2(T1 x) - E2(x)|| / ||E2(x)|| = 1.114
adım 2'li ağ + küresel ortalama: tau=2 hatası 1.3e-16, tau=1 hatası 0.1028
alternatif sinyal 1,0,1,0,...  [::2] seyreltme: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
bir piksel kaydırılmış sinyal  [::2] seyreltme: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
önce [1,2,1]/4 bulanıklaştır, sonra seyrelt: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5] | kaydırılmış: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
seyreltme [::2]     : 1 piksel kaydırmada çıktı değişimi 0.1021 | 2 piksel kaydırmada 1.1e-16
en büyük havuz 2x2  : 1 piksel kaydırmada çıktı değişimi 0.0311 | 2 piksel kaydırmada 1.1e-16
ortalama havuz 2x2  : 1 piksel kaydırmada çıktı değişimi 0.0178 | 2 piksel kaydırmada 1.0e-16
bulanık + seyreltme : 1 piksel kaydırmada çıktı değişimi 0.0099 | 2 piksel kaydırmada 7.5e-17
MaxBlurPool         : 1 piksel kaydırmada çıktı değişimi 0.0045 | 2 piksel kaydırmada 1.1e-16

=== 5. Parametre, MAC ve CPU süresi (C_in = C_out = 128, 56x56, k = 3, batch 8, float32) ===
elle örnek standart  : parametre  18432, MAC  1843200
elle örnek gruplu g=4: parametre   4608, MAC   460800
elle örnek derinlik  : parametre    288, MAC    28800
elle örnek noktasal  : parametre   2048, MAC   204800
tür                      parametre   MAC formül    MAC sayaç MAC oranı ortanca ms en kısa ms süre oranı MAC/bayt
standart (g=1)              147456   3699376128   3699376128    1.0000      13.32       9.77      1.000    140.8
gruplu g=2                   73728   1849688064   1849688064    0.5000       7.53       5.62      0.575     71.2
gruplu g=8                   18432    462422016    462422016    0.1250       3.40       2.74      0.280     17.9
gruplu g=32                   4608    115605504    115605504    0.0312       2.93       2.25      0.231      4.5
yalnız derinlik (g=128)       1152     28901376     28901376    0.0078       2.27       1.47      0.150      1.1
yalnız noktasal 1x1          16384    411041792    411041792    0.1111       2.76       2.00      0.204     16.0
derinlik ayrık               17536    439943168    439943168    0.1189       6.57       5.22      0.534      8.6
derinlik ayrık MAC oranı 0.118924, formül 1/C_out + 1/k^2 = 0.118924
MAC kazancı 8.41 kat, süre kazancı (en kısa süreyle) 1.87 kat
yalnız derinlik: MAC oranı 0.0078, süre oranı (en kısa) 0.150

=== 6. Kanal karıştırma (C = 16, g = 4, iki gruplu 1x1 evrişim) ===
karıştırma sırası (16 kanal, g=4): [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
karıştırma yok: her çıkış kanalına ulaşan girdi kanalı sayısı [4]; çıkış 0 için girdi kanalları -> [0, 1, 2, 3]
karıştırma var: her çıkış kanalına ulaşan girdi kanalı sayısı [16]; çıkış 0 için girdi kanalları -> [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

PNG dosyaları: ['0002_etkin_alici_alan.png', '0002_kayma_duyarliligi.png', '0002_mac_sure.png']
```

- **1. bölüm:** dört ağın hepsinde gradyan aralığı formülle aynı: elle örnek [6, 28], UDL Problem 10.11 için *r* = 5, 9, 25, D2L'nin iki yığını için 7 ve 15. Elle örnekteki delikler (13 ve 21) gradyanda da sıfır çıkar; hesaplayıcı conv3'ü "delik: evet" diye işaretler. torchvision ResNet-18'in son aşamasında alan 435 piksel, atlama 32; 768×768 girdide gradyan aralığı [167, 601], formül de [167, 601]. Kısayol yolları ana yoldan dar olduğu için birleşim ana yolun alanıdır.
- **2. bölüm:** *n* = 2 profili (1, 2, 3, 2, 1)/9, varyans 4/3: elle örnek C. Ölçülen standart sapma her *n* için √(2*n*/3)'e altı basamak eşit. *n* = 40'ta kuramsal alan 81 piksel; kütlenin %97,5'i ortadaki 23 pikselde. Std / yarı genişlik oranı 0,365 → 0,129: *n* 8 kat artınca oran √8 = 2,83 kat düştü. ReLU'lu rastgele ağda kütlenin tamamı kuramsal 21×21 karenin içinde; alanın %11,1'i olan merkez 7×7 kütlenin %45,3'ünü taşır.
- **3. bölüm:** elle örnek B'nin sayıları birebir. Adımlı evrişim = adım 1 + seyreltme (fark 3,6×10⁻¹⁵, float64 yuvarlama); en büyük havuzlamada ve "ortalama havuz = sabit derinlik evrişimi" denetiminde fark tam 0.
- **4. bölüm:** adım 1'li ağ eşdeğişir (3,5×10⁻¹⁷), küresel ortalamayla değişmez (10⁻¹⁶). Adım 2'li ağ: 2 piksel kayma çıktıyı 1 hücre kaydırır (7,1×10⁻¹⁷); 1 piksel kaymada eşdeğişirlik yok (göreli fark 1,11) ve küresel ortalamadan sonra bile %10,3 fark kalır. Sonuç 5 tutar. Alternatif sinyal örneği Teorem 3(b)'nin karşı örneğidir; [1, 2, 1]/4 sonrası iki kayma da 0,5 verir. Aynı rastgele ağda 1 piksel kayma duyarlılığı: yalnız seyreltme 0,1021; en büyük havuz 0,0311; ortalama havuz 0,0178; bulanık + seyreltme 0,0099; MaxBlurPool 0,0045. MaxBlurPool en büyük havuza göre yaklaşık 7 kat az duyarlı. 2 piksel kaymada hepsi 10⁻¹⁶: toplam adım 2'nin katı.
- **5. bölüm:** elle örnek D'nin dört satırı birebir. Büyük tabloda parametre ve MAC formülü `FlopCounterMode` ile her satırda aynı (betikteki `assert` geçti). Derinlik ayrık MAC oranı 0,118924 = 1/128 + 1/9. Süreler: derinlik ayrık blok MAC'i 8,41 kat azaltır, en kısa süreyi yalnız 1,87 kat azaltır. Yalnız derinlik adımı MAC'in %0,78'ini ama sürenin %15'ini harcar. Aritmetik yoğunluk standartta 140,8, derinlik adımında 1,1 MAC/bayt: 12. bölümdeki *Ck*²/8 ve *k*²/8 yaklaşımları. Derinlik ayrık bloğun süresi iki parçasının toplamından (1,47 + 2,00 ms) büyük çıktı: ara tensör (12,8 MB) bir kez daha yazılıp okunur ve bellekte yer ayrılır.
- **6. bölüm:** karıştırma yokken her çıkış kanalı 4 girdi kanalına (kendi grubuna) bağlı; karıştırmayla 16'sına. 11. bölümdeki önerme ve *C*/*g* = 4 ≥ *g* = 4 koşulu.

**Sürelerin tekrarlanabilirliği.** CPU süresi makinenin yüküne bağlıdır. Betiğin bu sürümü (en kısa süreyle oran) bu makinede beş kez çalıştı; derinlik ayrık bloğun süre kazancı 1,6 ile 3,3 kat arasında, yalnız derinlik adımının süre oranı 0,10 ile 0,17 arasında çıktı. Ortanca süre daha gürültülüdür: bir çalıştırmada standart evrişimin ortancası 55 ms, en kısası 9 ms çıktı. Parametre, MAC ve diğer bütün sayılar her çalıştırmada aynıdır. Sonuç değişmez: süre kazancı MAC kazancının (8,41) çok altındadır. Oranlarda en kısa süre kullanılır, çünkü arka plandaki işlerden en az o etkilenir.

![Etkin alıcı alan ısı haritaları ve standart sapmanın katman sayısıyla büyümesi](gorsel/k2-sek-05.png)

*Şekil 5. Sol: 20 katmanlı doğrusal ağ, ağırlıklar 1/9; kuramsal alan 41×41 ama parlak bölge merkezde küçük bir Gauss lekesidir. Orta: 10 katmanlı ReLU'lu rastgele ağ (Kaiming ilklendirme), 16 denemenin |gradyan| ortalaması; kesikli kare kuramsal 21×21 alan. Sağ: kuramsal yarı genişlik *n* (kesikli, doğrusal) ile etkin standart sapma √(2*n*/3) (sürekli eğri) ve ölçülen değerler (noktalar).*

![Örtüşme örneği ve seyreltme türlerine göre kayma duyarlılığı](gorsel/k2-sek-06.png)

*Şekil 6. Sol: 1, 0, 1, 0, … sinyali (mavi). Seyreltme *x*[: : 2] hep 1 (kare), bir piksel kaydırılmış sinyalin seyreltmesi hep 0 (çarpı). Önce [1, 2, 1]/4 bulanıklaştırınca iki durumda da 0,5 (karo). Sağ: aynı rastgele ağda seyreltme türüne göre 1 piksel kaydırmada küresel ortalama çıktısının göreli değişimi; bulanıklaştırma kullanan iki tür en alttadır.*

![Evrişim türlerine göre MAC oranı ve CPU süre oranı](gorsel/k2-sek-07.png)

*Şekil 7. *C* = 128, 56×56, batch 8, float32, 4 iş parçacığı. Mavi: standart evrişime göre MAC oranı. Turuncu: en kısa CPU süresinin oranı (log eksen). MAC ne kadar düşerse turuncu çubuk o kadar geride kalır; en büyük fark yalnız derinlik adımındadır (aritmetik yoğunluk 1,1 MAC/bayt).*

### Sık yapılan hatalar

**Hata 1: Alıcı alanı adımı yanlış katmanda çarparak hesaplamak.** Belirti: hesaplanan alan ölçülenden büyük ya da küçük çıkar. Neden: katman *l*'nin adımı kendi katkısını değil, *sonraki* katmanların katkısını çarpar: *r*ₗ = *r*ₗ₋₁ + (*k*ₗ − 1)*d*ₗ *j*ₗ₋₁; *j*ₗ değil *j*ₗ₋₁. Düzeltme: yinelemede *r* ve *a*'yı güncelle, *j*'yi en son güncelle (koddaki sıra). Havuz katmanlarını listeye eklemeyi de unutma.

**Hata 2: Alıcı alanın içini dolu ve eşit sanmak.** Belirti: "alan 435 piksel, nesne 400 piksel, yeterli" denir; ama ağ nesnenin kenarını kullanmaz. Neden: etkin alan √*n* ile büyür, kütle merkezde toplanır; genişletmeli katmanlarda aralıkta delik de kalabilir. Düzeltme: alanı gradyanla ölç; genişletme seçerken *r*ₗ₋₁ ≥ *d*ₗ *j*ₗ₋₁ koşuluna bak.

**Hata 3: CNN'i kendiliğinden kaymaya değişmez sanmak.** Belirti: girdiyi bir piksel kaydırınca sınıf olasılıkları belirgin değişir. Neden: değişmezlik yalnız toplam adımın katı kaymalar için ve dairesel sınırda kesindir; sıfır dolgu da sınırda eşdeğişirliği bozar. Düzeltme: seyreltmeden önce bulanıklaştır (MaxBlurPool ya da evrişim + bulanık + seyreltme); veri artırmada küçük kaymalar kullan.

**Hata 4: Gradyanla alan ölçerken en büyük havuz ya da ReLU bırakmak.** Belirti: ölçülen alan formülden küçük çıkar. Neden: en büyük havuzun gradyanı yalnız pencerenin en büyük konumuna gider (Ders 5.1, Konu 3); ReLU negatif girişte gradyanı sıfırlar; işaretli ağırlıklar yolları birbirine götürebilir. Düzeltme: kuramsal alanı ölçerken ağırlıkları pozitif yap, ReLU'yu özdeşlikle ve en büyük havuzu ortalama havuzla değiştir. Etkin alanı ölçerken ise ağı olduğu gibi bırak ve birçok girdi üzerinden ortala.

**Hata 5: MAC'i 8 kat düşen modelin 8 kat hızlanmasını beklemek.** Belirti: MobileNet tarzı model CPU'da ya da GPU'da beklenenden yavaş. Neden: derinlik adımı bellek sınırlıdır (≈ *k*²/8 MAC/bayt); ara tensör ek trafik getirir; küçük gruplar donanımı dolduramaz. Düzeltme: hedef donanımda, hedef batch boyutunda ölç; MAC'i yalnız ilk eleme için kullan. `FlopCounterMode` FLOP sayar: MAC için 2'ye böl.

**Hata 6: Gruplu evrişimleri karıştırmasız üst üste koymak.** Belirti: *g* arttıkça doğruluk beklenenden çok düşer. Neden: aynı *g* ile art arda gelen gruplu katmanlar ağı *g* bağımsız dar ağa böler (11. bölüm). Düzeltme: araya kanal karıştırma ya da 1×1 standart evrişim koy.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Katmanlar: conv (*k* = 3, *s* = 1), en büyük havuz (*k* = 2, *s* = 2), conv (*k* = 3, *s* = 1). Son katmandaki bir birimin alıcı alanı kaç pikseldir?

a) 6

b) 7

c) 8

d) 9

**Soru 2.** *C*ᵢₙ = 64, *C*ₒᵤₜ = 256, *k* = 3. Derinlik ayrık evrişimin MAC'i standart evrişiminkinin kaçta kaçıdır?

a) 1/9 ≈ 0,111

b) 1/256 + 1/9 ≈ 0,115

c) 1/64 + 1/9 ≈ 0,127

d) 1/64 + 1/256 ≈ 0,020

**Soru 3.** Bir ağda iki tane adım 2'li katman var, dolgu dairesel, sonda küresel ortalama havuz. Hangi kaymalar için çıktının değişmeyeceği *garantidir*?

a) Her kayma için; küresel ortalama her kaymayı siler

b) Yalnız 2'nin katı kaymalar için

c) Hiçbir kayma için; adımlı katman eşdeğişirliği bozar

d) Yalnız 4'ün katı kaymalar için

**Soru 4.** Doğrusal, eşit ağırlıklı 3×3 evrişim yığınının derinliği 4 katına çıkarılır. Kuramsal alıcı alan ve etkin alanın standart sapması nasıl değişir?

a) Kuramsal yaklaşık 4 kat, standart sapma 2 kat

b) İkisi de 4 kat

c) Kuramsal 4 kat, standart sapma 16 kat

d) Kuramsal 2 kat, standart sapma 4 kat

**Soru 5.** Derinlik adımı MAC'i standart evrişimin %0,78'ine indirdi ama süre yalnız %15'e indi. En iyi açıklama hangisidir?

a) PyTorch derinlik evrişimini aslında standart evrişim olarak hesaplar

b) `FlopCounterMode` gruplu evrişimin MAC'ini yanlış sayar

c) Girdi ve çıktı trafiği aynı kalır; aritmetik yoğunluk ≈ *k*²/8 MAC/bayt olduğundan işlem bellek sınırlıdır

d) Derinlik adımının parametresi çok olduğu için ağırlık okumak uzun sürer

### Kendin yap

1. **Kaynağa bakmadan yaz.** `alici_alan` fonksiyonunu sıfırdan yaz. VGG-16'nın evrişim gövdesine uygula: 2 conv, havuz, 2 conv, havuz, 3 conv, havuz, 3 conv, havuz, 3 conv (her conv 3×3, *s* = 1, *p* = 1; her havuz 2×2, *s* = 2). Son evrişimin (conv5\_3) ve son havuzun alıcı alanı kaçtır? Gradyan yöntemiyle 256×256 girdide doğrula. **Cevap:** Blok 1: 1 + 2 + 2 = 5; havuz: +1 → 6, *j* = 2. Blok 2: +4 + 4 → 14; havuz +2 → 16, *j* = 4. Blok 3: +8×3 → 40; havuz +4 → 44, *j* = 8. Blok 4: +16×3 → 92; havuz +8 → 100, *j* = 16. Blok 5: +32×3 → 196 (conv5\_3); son havuz +16 → 212, *j* = 32. Delik yok: her katmanda *r*ₗ₋₁ ≥ *j*ₗ₋₁.
2. **Hesapla ve ölç.** *C* = 256, *k* = 3 için üç blok karşılaştır: (a) standart 3×3; (b) gruplu 3×3 (*g* = 8) + 1×1 standart; (c) derinlik ayrık. Parametre sayılarını kâğıtta bul (sapma yok). Sonra kodun 5. bölümünü bu üç blokla çalıştır ve en kısa süreleri karşılaştır. **Cevap:** (a) 256·256·9 = 589 824. (b) 589 824/8 + 256·256 = 73 728 + 65 536 = 139 264. (c) 256·9 + 256·256 = 2 304 + 65 536 = 67 840; oran 1/256 + 1/9 = 0,1150, 67 840/589 824 = 0,1150. Süreler makineye bağlıdır; beklenen yön: (b) ve (c)'nin süre kazancı parametre kazancından (4,2 ve 8,7 kat) belirgin biçimde küçük çıkar.
3. **Medium yazısı.** Başlık: "Ağınız ne kadar uzağı görüyor? Alıcı alanın formülü, delikleri ve Gauss sırrı". Üç şekil fikri: (1) Şekil 1 gibi adımlı katman piramidi ve *r*, *j* etiketleri; (2) genişletmeli katmanda delikli alan (elle örnek A, 13 ve 21 numaralı satırlar); (3) Şekil 5'teki kuramsal ve etkin alanın derinlikle büyüme eğrileri.

## Konu 3: Evrişim ve havuzlamanın geri geçişi

### Önce hatırla

Ön koşul: [Aşama 3, Ders 0006](../../asama-3/lessons/0006-matris-biciminde-geri-yayilim.html) ve [Aşama 3, Ders 0024](../../asama-3/lessons/0024-pytorch-tensor-ve-autograd.html). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Aşama 3, Ders 0006](../../asama-3/lessons/0006-matris-biciminde-geri-yayilim.html)): Doğrusal katman *Y* = *XW*ᵀ + *b*, *X* ∈ ℝᴺˣᴰ, *W* ∈ ℝᴹˣᴰ. *G* = ∂*L*/∂*Y* verilmiş. ∂*L*/∂*W* ve ∂*L*/∂*X* nedir?

**Soru 2.** Soru 2 ([Ders 0001](0001-evrisim-dolgu-adim-genisletme.html)): *H* = 8, çekirdek *k* = 3, adım *s* = 2, dolgu *p* = 1. Çıkış yüksekliği kaçtır? Dolgulu girdinin kaç satırı hiçbir pencereye girmez?

**Soru 3.** Soru 3 ([Aşama 3, Ders 0024](../../asama-3/lessons/0024-pytorch-tensor-ve-autograd.html)): Merkezi fark (*f*(*a* + *ε*) − *f*(*a* − *ε*))/(2*ε*) ile gradyan denetiminde hata hangi iki kaynaktan gelir? Neden float64 kullanırız?

### Neden gerekli

PyTorch evrişimin gradyanını kendisi hesaplar. Yine de formülü bilmen gerekir:

- **Transpoze evrişim.** Bölütleme çözücüleri (Ders 0024) ve üretici ağlar yukarı örneklemeyi transpoze evrişimle yapar. Bu katman, evrişimin girdi gradyanından başka bir şey değildir. Çıkış boyunu ve `output_padding` ayarını bu dersten çıkarırsın.
- **Hata ayıklama.** Özel bir katman yazdığında (ör. özel dolgu, maskeli evrişim) `backward`'ı elle yazman gerekir. Çevirmeyi ya da kırpmayı unutmak sessiz bir hata üretir; ağ yine eğitilir ama kötü eğitilir.
- **Yorumlama.** Grad-CAM ve girdi gradyanı haritası (Ders 0010) öznitelik haritasına göre gradyanı okur. O gradyanın evrişimden nasıl geçtiğini bilmezsen haritayı yorumlayamazsın.
- **Bellek.** Eğitimde GPU belleğinin çoğunu ağırlıklar değil, geri geçiş için saklanan aktivasyonlar doldurur. Hangi tensörün neden saklandığını bilirsen batch boyunu ve çözünürlüğü hesapla seçersin.
- **Havuzlama.** En büyük havuzlamada gradyan yalnız bir konuma gider. Eşitlikte hangi konuma gittiği kütüphaneye göre değişir. Sayısal gradyan denetimi tam bu noktada "başarısız" görünür.

### Sezgi

Evrişim katmanı, ağırlıkları paylaşılan bir doğrusal katmandır (UDL Şekil 10.4). Aynı çekirdek bütün konumlarda kullanılır. Geri geçişin bütün kuralları bu tek gözlemden çıkar:

- **Ağırlık gradyanı bir toplamdır.** *W*ᵤᵥ ağırlığı her çıkış konumunda bir kez kullanılır. Çok değişkenli zincir kuralına göre bir değişken birden çok yerde kullanılırsa gradyanları toplanır ([Aşama 3, Ders 0004](../../asama-3/lessons/0004-turev-zincir-kurali-hesap-grafi.html)). O hâlde ∂*L*/∂*W*ᵤᵥ, bütün çıkış konumlarındaki katkıların toplamıdır. Her katkı "o konumun gradyanı × o konumda *W*ᵤᵥ'nin çarptığı piksel"dir. Bu, girdi ile çıkış gradyanının çapraz korelasyonudur (Şekil 1).
- **Girdi gradyanı da bir toplamdır.** Bir piksel en çok *k*² pencereye girer. Her penceredeki çıkış gradyanı, o pikseli çarpan ağırlıkla çarpılıp piksele geri gelir. İleri geçişte çekirdek pikselleri *toplar*; geri geçişte çıkış gradyanını piksellere *dağıtır*. Dağıtmayı toplama diye yazınca çekirdek 180° çevrilmiş olarak çıkar (Şekil 2).
- **Sapma gradyanı en basitidir.** *b* her çıkışa aynen eklenir. Gradyanı, çıkış gradyanının bütün konumlar ve bütün örnekler üzerindeki toplamıdır.
- **Havuzlama yönlendirir.** En büyük havuzlama yalnız en büyük pikseli geçirir; gradyan da yalnız ona döner. Ortalama havuzlama her piksele eşit pay verir; gradyan da eşit bölünür.

Bir de matris görüşü var. Evrişimi seyrek bir matrisle çarpım olarak yaz: *y* = *Mx*. Doğrusal katmanın kuralına göre ∂*L*/∂*x* = *M*ᵀ*g*. Transpoze evrişim tam bu *M*ᵀ çarpımıdır (UDL Şekil 10.13; D2L §32.10.3). Adı da buradan gelir.

### Matematik: adım adım

**Gösterim.** İndisler 0'dan başlar (kodla aynı). *X* ∈ ℝᴴˣᵂ girdi, *W* ∈ ℝᵏˣᵏ çekirdek, *b* sapma, `Y ∈ ℝ^(H_out×W_out)` çıkış. Şekil yazımında *W* genişlik için de geçer (*H*×*W*, (*N*, *C*ᵢₙ, *H*, *W*)); bağlamdan ayrılır, kod genişliği `Wd` diye adlandırır. Kare çekirdek yalnız yazıyı kısaltır; `k_h ≠ k_w` için her şey eksen eksen aynıdır. *L* skaler kayıptır ve *X*, *W*, *b*'ye yalnız *Y* üzerinden bağlıdır. Çıkış gradyanı *G* = ∂*L*/∂*Y*, yani *G*ᵢⱼ = ∂*L*/∂*Y*ᵢⱼ ([Aşama 3, Ders 0006](../../asama-3/lessons/0006-matris-biciminde-geri-yayilim.html)'daki adla). *G* ile *Y* aynı şekildedir. [·] gösterge fonksiyonudur: koşul doğruysa 1, değilse 0. `⋆` çapraz korelasyon (cross-correlation), \* gerçek evrişimdir (convolution). Genişletme (dilation) bu derste 1'dir; genişletmeli durum Kendin yap 2'dedir.

#### 1. İleri geçiş ve zincir kuralının biçimi

Tek kanal, adım 1, dolgusuz evrişim (D2L denklem 6.8; UDL denklem 10.6 aynı işlemi merkezli indislerle yazar):

![Formül: Y_{ij} = b + \sum_{u=0}^{k-1}\sum_{v=0}^{k-1} W_{uv}\,X_{i+u,\,j+v}, \qquad 0 \le i < H_{out} = H-k+1 .](gorsel/k3-form-01.png)

Bu, matematikteki evrişim değil, çapraz korelasyondur: çekirdek çevrilmez (UDL §10.2.1, dipnot 1; Ders 0001). Kısa yazımı `Y = X ⋆ W + b`.

*L*, herhangi bir *θ* parametresine yalnız *Y*'nin elemanları üzerinden bağlıdır. Çok değişkenli zincir kuralı ([Aşama 3, Ders 0006](../../asama-3/lessons/0006-matris-biciminde-geri-yayilim.html)'daki vektör-Jacobian çarpımı):

![Formül: \frac{\partial L}{\partial \theta} = \sum_{i,j} \frac{\partial L}{\partial Y_{ij}}\,\frac{\partial Y_{ij}}{\partial \theta} = \sum_{i,j} G_{ij}\,\frac{\partial Y_{ij}}{\partial \theta}. \tag{Z}](gorsel/k3-form-02.png)

Bütün türetmeler bu tek denkleme dayanır. Her seferinde yalnız ∂*Y*ᵢⱼ/∂*θ*'yı bulacağız.

#### 2. Ağırlık gradyanı: girdi ile çıkış gradyanının korelasyonu

![Türetme kartı: 2. Ağırlık gradyanı: girdi ile çıkış gradyanının korelasyonu](gorsel/k3-tur-01.png)

*Türetme kartı: Ağırlık gradyanı: girdi ile çıkış gradyanının korelasyonu (adımlar numaralı).*

![Ağırlık gradyanı: girdi X ile çıkış gradyanı G'nin korelasyonu](gorsel/k3-sek-01.png)

*Şekil 1. Elle örneğin ağırlık gradyanı. *G*, çekirdek gibi *X* üzerinde kayar. Mavi çerçeve (*u*, *v*) = (0, 1) penceresidir; *G* ile eleman eleman çarpılıp toplanır ve ∂*L*/∂*W*₀₁ = 9 çıkar. Çevirme yoktur.*

> **Sonuç: ağırlık gradyanı.** `(∂L)/(∂W) = X ⋆ G`, yani `∂L/∂W_uv = Σ_ij G_ij X_(i+u,j+v)`. Her ağırlık bütün konumlarda kullanıldığı için bütün konumların katkısı toplanır.

#### 3. Sapma gradyanı

∂*Y*ᵢⱼ/∂*b* = 1 her (*i*, *j*) için. (Z)'den ∂*L*/∂*b* = Σᵢⱼ *G*ᵢⱼ: çıkış gradyanının uzamsal toplamı. Batch'te her örnek ayrı bir *Y* üretir ve hepsi aynı *b*'yi kullanır. Aynı kural yine geçerlidir: batch üzerinden de toplanır (Bölüm 5). Kayıp batch ortalamasıysa 1/*N* çarpanı zaten *G*'nin içindedir; ayrıca bölme.

#### 4. Girdi gradyanı: çevrilmiş çekirdekle tam evrişim

![Türetme kartı: 4. Girdi gradyanı: çevrilmiş çekirdekle tam evrişim](gorsel/k3-tur-02.png)

*Türetme kartı: Girdi gradyanı: çevrilmiş çekirdekle tam evrişim (adımlar numaralı).*

![Girdi gradyanı: dolgulu G ile çevrilmiş çekirdeğin korelasyonu](gorsel/k3-sek-02.png)

*Şekil 2. Elle örneğin girdi gradyanı. *G*'nin çevresine *k* − 1 = 1 sıfır eklenir (soluk sayılar). Çekirdek `W = [0 1; 2 3]` 180° çevrilir. Mavi pencere (*p*, *q*) = (1, 1) konumudur ve ∂*L*/∂*X*₁₁ = 1 verir. Köşedeki pencereler yalnız bir *G* elemanı görür: *X*₀₀ yalnız *Y*₀₀'a katkı vermişti.*

> **Sonuç: girdi gradyanı.** `(∂L)/(∂X) = G * W = pad_(k−1)(G) ⋆ rot180(W)`: çıkış gradyanının 180° çevrilmiş çekirdekle tam evrişimi. Çevirme, "dağıtmayı" "toplama" olarak yazmanın bedelidir.

**Neden çevirme ağırlık gradyanında yok?** ∂*L*/∂*W*ᵤᵥ'de *X*'in indisi *i* + *u*: iki indis aynı yönde ilerler, korelasyon. `∂L/∂X_pq`'de *G*'nin indisi *p* − *u*: zıt yönde ilerler, evrişim. Fark, hangi değişken üzerinden topladığımızdan gelir.

**Denetim: Euler özdeşliği.** *b* = 0 iken *L* = Σᵢⱼ *G*ᵢⱼ*Y*ᵢⱼ seçersek *L*, *W*'de doğrusaldır ve *X*'te doğrusaldır. Doğrusal (birinci dereceden homojen) fonksiyon için ⟨∂*L*/∂*W*, *W*⟩ = *L* ve ⟨∂*L*/∂*X*, *X*⟩ = *L* olur (⟨*A*, *B*⟩ = Σ *A*ᵢⱼ*B*ᵢⱼ). Elle örnekte üç sayı da 80 çıkar. Basit ama güçlü bir denetimdir: yanlış indisli bir gradyan bu eşitliği neredeyse hiç sağlamaz.

#### 5. Çok kanallı ve batch'li genelleme, adım ve dolguyla

Gerçek katman şöyledir. *X̃*, *X*'in iki uzamsal ekseninin iki yanına *p* sıfır eklenmiş hâlidir. Adım *s*:

![Formül: Y_{n,o,i,j} = b_o + \sum_{c=0}^{C_{in}-1}\sum_{u,v} W_{o,c,u,v}\,\tilde X_{n,c,\,si+u,\,sj+v}.](gorsel/k3-form-03.png)

![Tablo](gorsel/k3-tab-01.png)

(Z) şimdi *n*, *o*, *i*, *j* üzerinden toplanır. Yerel türevler Bölüm 2-4'teki gibi bulunur:

![Türetme kartı: 5. Çok kanallı ve batch'li genelleme, adım ve dolguyla](gorsel/k3-tur-03.png)

*Türetme kartı: Çok kanallı ve batch'li genelleme, adım ve dolguyla (adımlar numaralı).*

**Şekil eşleme.** Ağırlık gradyanı Σₙ içerir; girdi gradyanı içermez. Sebep: *W* bütün örneklerde ortak, *X*ₙ ise yalnız *Y*ₙ'yi etkiler. Bu, doğrusal katmandaki *G*ᵀ*X* (örnekler üzerinden toplam) ve *GW* (örnek başına) ayrımının aynısıdır.

#### 6. Adımlı evrişimin geri geçişi: gradyana sıfır serpiştirme

*s* > 1 iken Bölüm 5'teki toplam hâlâ doğrudur, ama bir evrişim olarak yazılmaz: *W*'nin indisi *a* − *si*, *i*'nin *s* katıyla ilerler. Çözüm, *G*'yi seyreltmektir (dilate).

![Türetme kartı: 6. Adımlı evrişimin geri geçişi: gradyana sıfır serpiştirme](gorsel/k3-tur-04.png)

*Türetme kartı: Adımlı evrişimin geri geçişi: gradyana sıfır serpiştirme (adımlar numaralı).*

![Adımlı 1B evrişimin matrisi ve devriği](gorsel/k3-sek-03.png)

*Şekil 3. *x* ∈ ℝ⁵, *p* = 1, *k* = 3, *s* = 2 için evrişim matrisi *M̃* (dolgulu girdiye göre) ve devriği. Boş hücreler sıfırdır. Devrikte *x̃*ₐ satırını oku: *x̃*₂ satırında *w*₂ (*g*₀'dan) ve *w*₀ (*g*₁'den) vardır. Satırlar *M̃*ᵀ*g*'yi, sütunlar ise her *g*ᵢ'nin *w* ile çarpılıp üç girdiye dağıldığını gösterir. İlk ve son satır dolguya aittir; Bölüm 7'de atılır. UDL Şekil 10.13 aynı resmi 1B yukarı örnekleme için çizer.*

> **Sonuç: adımlı geri geçiş.** `∂L/∂X̃ = pad_(k−1)(G^(↑))⋆rot180(W)`, `G^(↑)`: *s* − 1 sıfır serpiştirilmiş *G*. Son `(H+2p−k) mod s` satırın gradyanı 0'dır. `∂L/∂W = X̃ ⋆ G^(↑)`, ilk *k*×*k* eleman.

#### 7. Dolgunun geri geçişte kırpılması

![Türetme kartı: 7. Dolgunun geri geçişte kırpılması](gorsel/k3-tur-05.png)

*Türetme kartı: Dolgunun geri geçişte kırpılması (adımlar numaralı).*

Dolgu hiç gradyan almıyor değildir: ∂*L*/∂*X̃*'in kenarında sıfırdan farklı değerler olur. Yalnız onları kullanacak bir değişken yoktur. Elle 1B örnekte dolgulu gradyan (1, 0, 1, 0, −3, 0, 1) çıkar; kenardaki iki 1 atılır.

#### 8. im2col yolunda geri geçiş: col2im ve üst üste binen katkılar

im2col (D2L §6.2.3, Şekil 6.8) her pencereyi düzleştirip bir satıra koyar. Satır (*n*, *i*, *j*), sütun (*c*, *u*, *v*):

![Formül: X_{col}[(n,i,j),\,(c,u,v)] = \tilde X_{n,c,\,si+u,\,sj+v}, \qquad X_{col} \in \mathbb{R}^{(N H_{out} W_{out})\times(C_{in}k^2)}.](gorsel/k3-form-04.png)

*W*'yi `W_(mat)∈ℝ^(C_(out)× C_(in)k^2)` diye, *G*'yi `G_(mat)∈ℝ^((NH_(out)W_(out))× C_(out))` diye düzleştir. İleri geçiş tek bir matris çarpımıdır: `Y_mat = X_col W_mat^T + b`. Bu tam olarak Soru 1'deki doğrusal katmandır.

![Türetme kartı: 8. im2col yolunda geri geçiş: col2im ve üst üste binen katkılar](gorsel/k3-tur-06.png)

*Türetme kartı: im2col yolunda geri geçiş: col2im ve üst üste binen katkılar (adımlar numaralı).*

**Aynı sonuç mu?** Evet. `G_mat^T X_col`'ın (*o*, (*c*, *u*, *v*)) elemanı `Σ_(n,i,j) G_(n,o,i,j)X̃_(n,c,si+u,sj+v)`: Bölüm 5'in ağırlık formülü. col2im'in sonucu Bölüm 5'in girdi formülü. Kodun 2. bölümü iki yolu 10⁻¹⁶ düzeyinde eşit bulur.

**Bellek.** `X_col`'nın eleman sayısı *NC*ᵢₙ*k*²*H*ₒᵤₜ*W*ₒᵤₜ. Adım 1, "aynı" dolgu ve *k* = 3'te girdinin tam 9 katıdır (kod: "yama/girdi eleman oranı 9.00"). Geri geçişte `X_col`'yı saklarsan bu 9 katı saklarsın. Kütüphaneler bu yüzden yalnız *X*'i saklar ve gerekirse yamaları yeniden üretir.

#### 9. Transpoze evrişim, evrişimin girdi gradyanıdır

**Önerme.** Evrişimi *y* = *Mx* diye yaz (*x*, *X*'in düzleştirilmişi; `M ∈ ℝ^((H_(out)W_(out))×(HW))`). Transpoze evrişim (transposed convolution) *z* = *M*ᵀ*g* işlemidir. O hâlde aynı ağırlıklı transpoze evrişim, *G* girdisiyle, tam olarak ∂*L*/∂*X*'i verir.

![Türetme kartı: 9. Transpoze evrişim, evrişimin girdi gradyanıdır](gorsel/k3-tur-07.png)

*Türetme kartı: Transpoze evrişim, evrişimin girdi gradyanıdır (adımlar numaralı).*

**Çıkış boyu.** Bölüm 6'dan: ∂*L*/∂*X̃*'in dolu kısmı *s*(*H*ᵢₙ − 1) + *k*, kırpmadan sonra *s*(*H*ᵢₙ − 1) + *k* − 2*p*; burada *H*ᵢₙ transpoze evrişimin girdisi, yani *H*ₒᵤₜ'tur. Evrişimin girdi boyu *H* bundan `r = (H+2p−k) mod s` kadar büyük olabilir. Aynı *H*ₒᵤₜ'u birden çok *H* verir; transpoze evrişim hangisini istediğini bilemez. `output_padding` bu *r*'yi sona ekler:

![Formül: H_{T} = s\,(H_{in}-1) - 2p + k + \text{output_padding}.](gorsel/k3-form-05.png)

Kodun 4. bölümünde *H* = 4, *k* = 3, *s* = 2, *p* = 1: *H*ₒᵤₜ = 2. `output_padding` olmadan çıkış 3×3, *r* = 1 ile 4×4 çıkar ve *M*ᵀ*g* ile aynıdır.

**Dikkat: devrik, ters değildir.** *M*ᵀ şekli geri getirir, değerleri getirmez. *M*ᵀ*Mx* ≠ *x*. Transpoze evrişim bir "ters evrişim" (deconvolution) değildir; bu ad yanıltıcıdır. Ağırlıkları öğrenilir ve yukarı örnekleme yapan ayrı bir katman olarak kullanılır. Adım *k*'yı bölmediğinde katkıların bazı piksellerde üst üste binmesi dama tahtası deseni üretir; bu konu Ders 0024'te ölçülür.

#### 10. En büyük havuzlamanın geri geçişi

Kanal başına, pencere *k*×*k*, adım *s*: `Y_ij = max_(u,v) X_(si+u,sj+v)` (UDL §10.4.1, Şekil 10.11b; D2L §6.5.1). Öğrenilen parametre yoktur; yalnız ∂*L*/∂*X* gerekir.

![Türetme kartı: 10. En büyük havuzlamanın geri geçişi](gorsel/k3-tur-08.png)

*Türetme kartı: En büyük havuzlamanın geri geçişi (adımlar numaralı).*

![En büyük havuzlamada gradyanın yönlendirilmesi ve eşitlik durumu](gorsel/k3-sek-04.png)

*Şekil 4. 2×2, adım 2 en büyük havuzlama. Kalın çizgiler pencereleri ayırır. Mavi hücreler pencerenin en büyüğüdür; her pencerenin *G* değeri yalnız oraya döner. Sağ alt pencerede iki 5 eşittir: `max_pool2d` gradyanın tamamını (4) ilk konuma verir; `amax` ve merkezi fark ikiye böler (2 + 2). Üçü de toplamı korur.*

> **Sonuç: en büyük havuzlama.** Gradyan yalnız en büyük konuma gider; örtüşen pencerelerde toplanır. Eşitlikte türev yoktur; her dışbükey bölüşüm geçerli bir alt gradyandır. `max_pool2d` ilk konumu seçer, `amax` eşit böler. Geri geçiş için en büyük konumların indisi saklanır.

#### 11. Ortalama havuzlamanın geri geçişi

![Türetme kartı: 11. Ortalama havuzlamanın geri geçişi](gorsel/k3-tur-09.png)

*Türetme kartı: Ortalama havuzlamanın geri geçişi (adımlar numaralı).*

En büyük havuzlamadan farkı: gradyan seyrek değildir. Her piksel gradyan alır. Ayrıca eşitlik sorunu yoktur; ortalama her yerde türevlenebilir.

#### 12. Geri geçişin bellek maliyeti: ne saklanır?

Bir katmanın geri geçişi, formüllerde geçen ileri geçiş değerlerine ihtiyaç duyar. İleri geçişte onları saklamak gerekir ([Aşama 3, Ders 0024](../../asama-3/lessons/0024-pytorch-tensor-ve-autograd.html): autograd fişi). Formüllerden okuyalım:

![Tablo](gorsel/k3-tab-02.png)

- **Ağırlık zaten bellektedir.** *W* bir parametredir; saklamak ek bellek istemez. Ek maliyet aktivasyonlardandır.
- **Aynı tensör bir kez sayılır.** ReLU çıkışı, ardından gelen havuzlamanın girdisidir. İkisi aynı belleği gösterir. Kodun 7. bölümü saklanan tensörleri bellek adresine göre sayar: *N* = 8 için 4 tensör, 1 015 808 bayt. Elle: *X* 8·3·32·32·4 = 98 304; ReLU çıkışı 8·16·32·32·4 = 524 288; indis 8·16·16·16·8 = 262 144; havuz çıkışı (ikinci evrişimin girdisi) 8·16·16·16·4 = 131 072. Toplam aynı.
- **İndis pahalıdır.** int64 indis, float32 aktivasyonun iki katı bayt tutar. Bu ağda saklanan belleğin dörtte biri indistir.
- **Batch ile doğrusal.** *N* = 16'da toplam tam iki katıdır (2 031 616 bayt). Aktivasyon belleği ≈ *N* Σₗ *C*ₗ*H*ₗ*W*ₗ× bayt. Örnek: *N* = 64, 64×112×112 float32 tek bir aktivasyon 64·64·112·112·4 = 205 520 896 bayt ≈ 205,5 MB'tır. Ağırlıkların sayısı çözünürlüğe bağlı değildir; aktivasyonlarınki bağlıdır.
- **Çıkarımda hiçbir şey saklanmaz.** `torch.no_grad()` altında saklanan tensör sayısı 0'dır (kod). Çıkarım belleği eğitimden bu yüzden çok küçüktür.
- **Saklamak yerine yeniden hesaplamak.** Bir bloğun aktivasyonlarını atıp geri geçişte ileri geçişi yeniden çalıştırmak mümkündür (gradient checkpointing). Bellek azalır, hesap artar. Formüller değişmez; yalnız *X*'in nereden geldiği değişir.

> **Sonuç: bellek.** Evrişim girdisini (∂*L*/∂*W* için), en büyük havuzlama indisini, ReLU çıkışını saklar. Sapma ve (ilke olarak) ortalama havuzlama aktivasyon gerektirmez. Aktivasyon belleği batch ve çözünürlükle doğrusal büyür; ağırlık belleği büyümez.

### Elle örnek

D2L'nin Şekil 6.7 örneğini kullanıyoruz: 3×3 girdi ve 2×2 çekirdek. Çıkış gradyanını biz seçiyoruz. Sapma *b* = 0.

![Formül: X = \begin{pmatrix}0&1&2\\3&4&5\\6&7&8\end{pmatrix},\quad W = \begin{pmatrix}0&1\\2&3\end{pmatrix},\quad G = \frac{\partial L}{\partial Y} = \begin{pmatrix}1&-1\\0&2\end{pmatrix},\quad L = \sum_{ij}G_{ij}Y_{ij}.](gorsel/k3-form-06.png)

*L*'yi böyle seçince ∂*L*/∂*Y* = *G* tam olarak doğrudur: *L*, *Y*'nin doğrusal fonksiyonudur.

#### Adım 1: ileri geçiş

- *Y*₀₀ = 0·0 + 1·1 + 2·3 + 3·4 = 0 + 1 + 6 + 12 = 19.
- *Y*₀₁ = 0·1 + 1·2 + 2·4 + 3·5 = 0 + 2 + 8 + 15 = 25.
- *Y*₁₀ = 0·3 + 1·4 + 2·6 + 3·7 = 0 + 4 + 12 + 21 = 37.
- *Y*₁₁ = 0·4 + 1·5 + 2·7 + 3·8 = 0 + 5 + 14 + 24 = 43.
- *L* = 1·19 + (−1)·25 + 0·37 + 2·43 = 19 − 25 + 0 + 86 = 80.

#### Adım 2: `∂L/∂W = X⋆ G`

*G*'yi *X* üzerinde kaydır; her konumda eleman eleman çarp, topla (Şekil 1):

- (*u*, *v*) = (0, 0): pencere `[0 1; 3 4]`. 1·0 + (−1)·1 + 0·3 + 2·4 = 0 − 1 + 0 + 8 = 7.
- (0, 1): pencere `[1 2; 4 5]`. 1 − 2 + 0 + 10 = 9.
- (1, 0): pencere `[3 4; 6 7]`. 3 − 4 + 0 + 14 = 13.
- (1, 1): pencere `[4 5; 7 8]`. 4 − 5 + 0 + 16 = 15.

![Formül: \frac{\partial L}{\partial W} = \begin{pmatrix}7&9\\13&15\end{pmatrix}.](gorsel/k3-form-07.png)

Düzen dikkat çekici: sağa her adımda 2, aşağı her adımda 6 artar. Sebep: *X* sağa 1, aşağı 3 artar ve Σ *G* = 2. Pencere bir sütun kayınca toplam Σ *G*·1 = 2 artar; bir satır kayınca Σ *G*·3 = 6.

#### Adım 3: ∂*L*/∂*b*

∂*L*/∂*b* = 1 + (−1) + 0 + 2 = 2.

#### Adım 4: ∂*L*/∂*X*, iki yoldan

**Doğrudan formül** (Bölüm 4, adım 2): `∂L/∂X_pq = Σ_ij G_ij W_(p−i,q−j)`. Her pikselin hangi çıkışlara katkı verdiğini yaz:

- *X*₀₀: yalnız *Y*₀₀'da, *W*₀₀ ile. 1·0 = 0.
- *X*₀₁: *Y*₀₀ (*W*₀₁) ve *Y*₀₁ (*W*₀₀). 1·1 + (−1)·0 = 1.
- *X*₀₂: yalnız *Y*₀₁ (*W*₀₁). (−1)·1 = −1.
- *X*₁₀: *Y*₀₀ (*W*₁₀) ve *Y*₁₀ (*W*₀₀). 1·2 + 0·0 = 2.
- *X*₁₁: dört çıkışın hepsinde. *G*₀₀*W*₁₁ + *G*₀₁*W*₁₀ + *G*₁₀*W*₀₁ + *G*₁₁*W*₀₀ = 3 − 2 + 0 + 0 = 1.
- *X*₁₂: *Y*₀₁ (*W*₁₁) ve *Y*₁₁ (*W*₀₁). (−1)·3 + 2·1 = −1.
- *X*₂₀: yalnız *Y*₁₀ (*W*₁₀). 0·2 = 0.
- *X*₂₁: *Y*₁₀ (*W*₁₁) ve *Y*₁₁ (*W*₁₀). 0·3 + 2·2 = 4.
- *X*₂₂: yalnız *Y*₁₁ (*W*₁₁). 2·3 = 6.

**Dolgu ve çevirme yolu** (Bölüm 4, adım 4; Şekil 2): `Ĝ = [0 0 0 0; 0 1 −1 0; 0 0 2 0; 0 0 0 0]`, `W' = [3 2; 1 0]`. *Ĝ*'nin her 2×2 penceresini *W*′ ile çarp, topla:

- (0, 0): `[0 0; 0 1]` → 1·0 = 0. (0, 1): `[0 0; 1 −1]` → 1·1 + (−1)·0 = 1. (0, 2): `[0 0; −1 0]` → −1.
- (1, 0): `[0 1; 0 0]` → 1·2 = 2. (1, 1): `[1 −1; 0 2]` → 3 − 2 + 0 + 0 = 1. (1, 2): `[−1 0; 2 0]` → −3 + 2 = −1.
- (2, 0): `[0 0; 0 0]` → 0. (2, 1): `[0 2; 0 0]` → 2·2 = 4. (2, 2): `[2 0; 0 0]` → 2·3 = 6.

![Formül: \frac{\partial L}{\partial X} = \begin{pmatrix}0&1&-1\\2&1&-1\\0&4&6\end{pmatrix}.](gorsel/k3-form-08.png)

İki yol aynı sonucu verir.

#### Adım 5: Euler denetimi

- ⟨∂*L*/∂*W*, *W*⟩ = 7·0 + 9·1 + 13·2 + 15·3 = 0 + 9 + 26 + 45 = 80 = *L*.
- ⟨∂*L*/∂*X*, *X*⟩ = 0 + 1 − 2 + 6 + 4 − 5 + 0 + 28 + 48 = 80 = *L*.

Kodun 1. bölümü bütün sayıları ve `autograd` sonucunu yazar; ikisi birebir aynıdır.

#### Adım 6: adımlı 1B örnek (seyreltme ve kırpma)

*x* = (1, 2, 3, 4, 5), *w* = (1, 0, −1), *p* = 1, *s* = 2. Dolgulu *x̃* = (0, 1, 2, 3, 4, 5, 0). *H*ₒᵤₜ = ⌊(5 + 2 − 3)/2⌋ + 1 = 3.

- İleri: *y*₀ = 0 − 2 = −2 (*x̃*₀, *x̃*₁, *x̃*₂); *y*₁ = 2 − 4 = −2 (*x̃*₂..*x̃*₄); *y*₂ = 4 − 0 = 4 (*x̃*₄..*x̃*₆).
- Çıkış gradyanı *g* = (1, 2, −1). Kalan `r = (5 + 2 − 3) mod 2 = 0`.
- Seyrelt: `g^(↑) = (1, 0, 2, 0, −1)`, boy 2(3 − 1) + 1 = 5.
- *k* − 1 = 2 dolgu: (0, 0, 1, 0, 2, 0, −1, 0, 0). Çevrilmiş çekirdek *w*′ = (−1, 0, 1).
- Korelasyon: ∂*L*/∂*x̃*ₐ = −*ĝ*ₐ + *ĝ*ₐ₊₂: *a* = 0..6 için (0 + 1, 0 + 0, −1 + 2, 0 + 0, −2 − 1, 0 + 0, 1 + 0) = (1, 0, 1, 0, −3, 0, 1). Boy 7 = *s*(*H*ₒᵤₜ − 1) + *k*.
- Kırp (*p* = 1): ∂*L*/∂*x* = (0, 1, 0, −3, 0).
- Ağırlık: ∂*L*/∂*w*ᵤ = Σᵢ *g*ᵢ*x̃*₂ᵢ₊ᵤ. *u* = 0: 1·0 + 2·2 + (−1)·4 = 0. *u* = 1: 1·1 + 2·3 + (−1)·5 = 2. *u* = 2: 1·2 + 2·4 + (−1)·0 = 10.
- Euler: *L* = −2 − 4 − 4 = −10; ⟨∂*L*/∂*x*, *x*⟩ = 2 − 12 = −10; ⟨∂*L*/∂*w*, *w*⟩ = 0 + 0 − 10 = −10.

Kod (`conv1d`) aynı (0, 1, 0, −3, 0) ve (0, 2, 10)'u verir.

#### Adım 7: havuzlama

Şekil 4'teki 4×4 girdi, 2×2 pencere, adım 2, `G = [1 2; 3 4]`.

- Pencereler: sol üst {1, 3, 4, 2} → en büyük 4, konum (1, 0). Sağ üst {2, 0, 1, 1} → 2, (0, 2). Sol alt {0, 1, 2, 1} → 2, (3, 0). Sağ alt {5, 5, 3, 1} → 5, (2, 2) ve (2, 3) eşit.
- `Y = [4 2; 2 5]`.
- `max_pool2d`: ∂*L*/∂*X*'te (1, 0) = 1, (0, 2) = 2, (3, 0) = 3, (2, 2) = 4; diğerleri 0.
- `amax` ve merkezi fark: aynı, yalnız (2, 2) = (2, 3) = 2. Merkezi fark hesabı: *X*₂₂'yi +*ε* yap → *Y*₁₁ = 5 + *ε*; −*ε* yap → *Y*₁₁ = 5 (diğer 5 kalır). Fark 4*ε*, bölü 2*ε*: 2.
- Ortalama havuzlama: her pencere *G*ᵢⱼ/4'ü dört piksele dağıtır: sol üst dört piksel 0,25, sağ üst 0,5, sol alt 0,75, sağ alt 1.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0003_evrisim_geri_gecis.py`. Çalıştırma: `asama-5\.venv-gpu\Scripts\python.exe asama-5\kod\0003_evrisim_geri_gecis.py`. Yalnız CPU; bu makinede yaklaşık 10 saniye (çoğu, sayısal gradyan taramasının döngüleri). Tohum sabit (`default_rng(0)`, `torch.manual_seed(0)`). Ortam: Python 3.12.10, PyTorch 2.15.0+cu132 (CPU yolu), NumPy 2.5.4, Matplotlib 3.11.2. Bütün karşılaştırmalar float64'tür.

**Yardımcı fonksiyonlar.**

- `goreli(a, b)`: göreli hata ‖*a* − *b*‖/‖*b*‖ (Frobenius normu).
- `tt(a)`: NumPy dizisini `requires_grad=True` float64 tensöre çevirir.
- `cikis_boyu(H, k, s, p)`: kaynak notundaki ⌊(*H* + 2*p* − *k*)/*s*⌋ + 1 formülü (genişletme 1).
- `dolgu(x, p)`: `np.pad` ile yalnız son iki eksene *p* sıfır.
- `im2col(xp, k, s, Ho, Wo)`: (*u*, *v*) çekirdek konumunu sabitleyip `xp[:, :, u:u+s*Ho:s, v:v+s*Wo:s]` dilimini alır. Bu dilim, *W*ᵤᵥ'nin bütün çıkış konumlarında çarptığı *H*ₒᵤₜ×*W*ₒᵤₜ piksellerdir. *k*² dilim, `transpose` ve `reshape` ile satır (*n*, *i*, *j*), sütun (*c*, *u*, *v*) düzenine girer. Sütun düzeni `W.reshape(Co, -1)` ile aynıdır: ikisi de (*c*, *u*, *v*) sırasıdır.
- `col2im(...)`: aynı dilimlere `+=` ile geri yazar. `+=` üst üste binen pencerelerin katkısını toplar (Bölüm 8, adım 3).
- `Conv2dNP`: `ileri` `X_col W_mat^T + b` hesaplar ve geri geçiş için `X_col`'yı saklar; `geri` Bölüm 8'in üç formülünü uygular, col2im yapar ve dolguyu kırpar (`dxp[:, :, p:p+H, p:p+W]`).
- `seyrelt(g, s)` ve `geri_formul(...)`: im2col'suz ikinci yol. Bölüm 6'nın tarifini harfiyen kodlar: seyrelt, *k* − 1 dolgu, `W[:, :, ::-1, ::-1]` ile çevir, `einsum("noab,oc->ncab")` ile *o* üzerinden topla (kanal rolleri yer değiştirir). Dördüncü dönüş değeri, hiç kullanılmayan dolgulu satır sayısıdır (*r*).
- `maxpool_ileri`, `maxpool_geri`: pencereyi son eksende *u*·*k* + *v* sırasıyla dizer; `argmax` eşitlikte ilk konumu verir. Geri geçiş, `idx == u*k+v` maskesiyle gradyanı yalnız en büyük konuma `+=` ile yazar.
- `avgpool_ileri`, `avgpool_geri`: pencereye *G*/*k*² eşit pay.
- `sayisal_gradyan(f, a, eps)`: *a*'nın her elemanını yerinde ±*ε* değiştirip merkezi farkı alır. *f*, *a*'yı kapanış (closure) ile görür; bu yüzden aynı dizi nesnesi değiştirilmelidir, kopya değil.

**Bölümler ve eşikler.**

1. Elle örnek: döngüyle *Y*, ∂*L*/∂*W*, ∂*L*/∂*b*, ∂*L*/∂*X* (dolgu + çevirme yolu); Euler denetimi; `autograd` ile birebir eşitlik. Adımlı 1B örnek `conv1d` ile.
2. Beş ayar (adım 1-3, dolgu 0-2, *k* 3 ve 5, kare olmayan girdi, kalanlı boy): im2col yolu ↔ `autograd`, formül yolu ↔ im2col yolu. Eşik: göreli fark < 10⁻¹⁰.
3. Sayısal gradyan: *L* = Σ *G*⊙sin(*Y*), yani ∂*L*/∂*Y* = *G*⊙cos(*Y*). Doğrusal olmayan kayıp seçildi: doğrusal kayıpta merkezi fark kesme hatası vermez ve denetim zayıflar. *ε* = 10⁻⁵, eşik 10⁻⁷. Sonra *ε* taraması (PNG).
4. Transpoze evrişim: 4×4 girdi için açık *M* matrisi; *M*ᵀ*g*, `conv_transpose2d` ve `X.grad` karşılaştırması; çok kanallı durumda aynı ağırlık tensörü. Eşik 10⁻¹⁰.
5. En büyük havuzlama: elle örnek ve eşitlik (`max_pool2d`, `amax`, merkezi fark); örtüşen 3×3, adım 2 havuzlama rastgele girdide `autograd` ve sayısal gradyanla.
6. Ortalama havuzlama: aynı denetimler.
7. Bellek: `grad_fn`'in `_saved_*` öznitelikleri; `torch.autograd.graph.saved_tensors_hooks` ile ileri geçişte saklanan her tensörü yakalayıp bellek adresine göre tekilleştirme (parametreler hariç); formülle karşılaştırma; `no_grad`.

```
"""Ders 0003 — Evrişim ve havuzlamanın geri geçişi.

Bölümler:
  1. Elle örnek: 3x3 girdi, 2x2 çekirdek; dL/dW, dL/db, dL/dX döngüyle
  2. NumPy Conv2d (im2col / col2im) ileri ve geri; formül yolu (seyreltme + çevirme)
     ve torch.autograd ile karşılaştırma (adım, dolgu, kalanlı boy)
  3. Sayısal gradyan denetimi (merkezi fark) ve eps taraması (PNG)
  4. Transpoze evrişim = girdi gradyanı (açık M matrisi, conv_transpose2d)
  5. MaxPool2d ileri ve geri; eşitlik davranışı; örtüşen pencere
  6. AvgPool2d geri geçişi
  7. Bellek: geri geçiş için saklanan tensörler
Yalnız CPU, yaklaşık 10 saniye. Tohum sabit. Hesaplar float64.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                          # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)                 # tohum sabit
torch.manual_seed(0)
np.set_printoptions(precision=4, suppress=True)
ESIK = 1e-10                                   # float64 analitik karşılaştırma eşiği
ESIK_SAYISAL = 1e-7                            # merkezi fark eşiği


def goreli(a, b):
    """Göreli hata ||a - b|| / ||b||."""
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def tt(a):
    """NumPy dizisini gradyan isteyen float64 tensöre çevir."""
    return torch.tensor(a, dtype=torch.float64, requires_grad=True)


def cikis_boyu(H, k, s, p):
    """PyTorch Conv2d formülü (genişletme 1): floor((H + 2p - k) / s) + 1."""
    return (H + 2 * p - k) // s + 1


def dolgu(x, p):
    """(N, C, H, W) tensörünün iki uzamsal ekseninin iki yanına p sıfır ekle."""
    return np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))


# ------------------------------------------------------------- im2col yolu
def im2col(xp, k, s, Ho, Wo):
    """Dolgulu girdiden yama matrisi. Satır: (n, i, j); sütun: (c, u, v)."""
    N, C = xp.shape[:2]
    cols = np.empty((N, C, k, k, Ho, Wo))
    for u in range(k):
        for v in range(k):
            # (u, v) çekirdek konumunun bütün çıkış konumlarında gördüğü girdiler
            cols[:, :, u, v] = xp[:, :, u:u + s * Ho:s, v:v + s * Wo:s]
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * Ho * Wo, C * k * k)


def col2im(dcols, xp_shape, k, s, Ho, Wo):
    """im2col'un eşleniği: her yama satırını geldiği yere geri TOPLA."""
    N, C = xp_shape[:2]
    d = dcols.reshape(N, Ho, Wo, C, k, k).transpose(0, 3, 4, 5, 1, 2)
    dxp = np.zeros(xp_shape)
    for u in range(k):
        for v in range(k):
            dxp[:, :, u:u + s * Ho:s, v:v + s * Wo:s] += d[:, :, u, v]   # += : örtüşme toplanır
    return dxp


class Conv2dNP:
    """NumPy evrişim katmanı (çapraz korelasyon), adım s, dolgu p."""

    def __init__(self, W, b, s=1, p=0):
        self.W, self.b, self.s, self.p = W, b, s, p

    def ileri(self, x):
        N, C, H, Wd = x.shape
        Co, _, k, _ = self.W.shape
        Ho, Wo = cikis_boyu(H, k, self.s, self.p), cikis_boyu(Wd, k, self.s, self.p)
        xp = dolgu(x, self.p)
        cols = im2col(xp, k, self.s, Ho, Wo)            # (N Ho Wo, C k k)
        self.saklanan = (cols, xp.shape, x.shape)       # dW için girdi (yama biçiminde) gerekir
        y = cols @ self.W.reshape(Co, -1).T + self.b    # (N Ho Wo, Co)
        return y.reshape(N, Ho, Wo, Co).transpose(0, 3, 1, 2)

    def geri(self, g):
        cols, xp_shape, (N, C, H, Wd) = self.saklanan
        Co, _, k, _ = self.W.shape
        _, _, Ho, Wo = g.shape
        gm = g.transpose(0, 2, 3, 1).reshape(-1, Co)    # (N Ho Wo, Co)
        dW = (gm.T @ cols).reshape(self.W.shape)        # batch ve konum üzerinden toplam
        db = gm.sum(axis=0)                             # uzamsal + batch toplamı
        dcols = gm @ self.W.reshape(Co, -1)             # (N Ho Wo, C k k)
        dxp = col2im(dcols, xp_shape, k, self.s, Ho, Wo)
        p = self.p
        dx = dxp[:, :, p:p + H, p:p + Wd]               # dolgunun gradyanı atılır (kırpma)
        return dx, dW, db


# ------------------------------------------------------- türetme (formül) yolu
def seyrelt(g, s):
    """Gradyanın elemanları arasına s-1 sıfır serpiştir (dilate)."""
    N, C, Ho, Wo = g.shape
    gd = np.zeros((N, C, s * (Ho - 1) + 1, s * (Wo - 1) + 1))
    gd[:, :, ::s, ::s] = g
    return gd


def geri_formul(x, W, g, s, p):
    """dW = X ile seyreltilmiş G'nin korelasyonu; dX = seyreltilmiş G'nin çevrilmiş W ile tam evrişimi."""
    N, C, H, Wd = x.shape
    k = W.shape[2]
    xp = dolgu(x, p)
    gd = seyrelt(g, s)
    Hd, Wdd = gd.shape[2:]
    dW = np.empty_like(W)
    for u in range(k):
        for v in range(k):
            dW[:, :, u, v] = np.einsum("noab,ncab->oc", gd, xp[:, :, u:u + Hd, v:v + Wdd])
    gdp = np.pad(gd, ((0, 0), (0, 0), (k - 1, k - 1), (k - 1, k - 1)))   # tam (full) için k-1 dolgu
    Wf = W[:, :, ::-1, ::-1]                                             # 180 derece çevir
    Hf, Wf_ = Hd + k - 1, Wdd + k - 1                                    # = s(Ho-1)+k
    dxp = np.zeros(xp.shape)
    for u in range(k):
        for v in range(k):
            # kanal rolleri yer değiştirir: toplam çıkış kanalı o üzerinden
            dxp[:, :, :Hf, :Wf_] += np.einsum("noab,oc->ncab", gdp[:, :, u:u + Hf, v:v + Wf_], Wf[:, :, u, v])
    return dxp[:, :, p:p + H, p:p + Wd], dW, g.sum(axis=(0, 2, 3)), xp.shape[2] - Hf


# ---------------------------------------------------------------- havuzlama
def maxpool_ileri(x, k, s):
    N, C, H, Wd = x.shape
    Ho, Wo = (H - k) // s + 1, (Wd - k) // s + 1
    pen = np.empty((N, C, Ho, Wo, k * k))
    for u in range(k):
        for v in range(k):
            pen[..., u * k + v] = x[:, :, u:u + s * Ho:s, v:v + s * Wo:s]
    idx = pen.argmax(axis=-1)                    # eşitlikte satır öncelikli İLK konum
    y = np.take_along_axis(pen, idx[..., None], axis=-1)[..., 0]
    return y, idx


def maxpool_geri(g, idx, x_shape, k, s):
    dx = np.zeros(x_shape)
    Ho, Wo = g.shape[2:]
    for u in range(k):
        for v in range(k):
            dx[:, :, u:u + s * Ho:s, v:v + s * Wo:s] += g * (idx == u * k + v)   # yalnız en büyüğe
    return dx


def avgpool_ileri(x, k, s):
    Ho, Wo = (x.shape[2] - k) // s + 1, (x.shape[3] - k) // s + 1
    y = np.zeros(x.shape[:2] + (Ho, Wo))
    for u in range(k):
        for v in range(k):
            y += x[:, :, u:u + s * Ho:s, v:v + s * Wo:s]
    return y / (k * k)


def avgpool_geri(g, x_shape, k, s):
    dx = np.zeros(x_shape)
    Ho, Wo = g.shape[2:]
    for u in range(k):
        for v in range(k):
            dx[:, :, u:u + s * Ho:s, v:v + s * Wo:s] += g / (k * k)    # pencereye eşit pay
    return dx


def sayisal_gradyan(f, a, eps):
    """Merkezi fark: (f(a + eps e_i) - f(a - eps e_i)) / (2 eps), her eleman için."""
    gr = np.zeros_like(a)
    it = np.nditer(a, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        eski = a[i]
        a[i] = eski + eps
        fp = f()
        a[i] = eski - eps
        fm = f()
        a[i] = eski
        gr[i] = (fp - fm) / (2 * eps)
    return gr


# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek: 3x3 girdi, 2x2 çekirdek ===")
X = np.arange(9.0).reshape(3, 3)
W = np.array([[0.0, 1.0], [2.0, 3.0]])
G = np.array([[1.0, -1.0], [0.0, 2.0]])          # dL/dY (L = sum G * Y)
Y = np.array([[np.sum(W * X[i:i + 2, j:j + 2]) for j in range(2)] for i in range(2)])
print("Y =\n", Y)
dW = np.array([[np.sum(G * X[u:u + 2, v:v + 2]) for v in range(2)] for u in range(2)])
Gp = np.pad(G, 1)                                 # tam evrişim için k-1 = 1 dolgu
Wf = W[::-1, ::-1]
dX = np.array([[np.sum(Gp[p:p + 2, q:q + 2] * Wf) for q in range(3)] for p in range(3)])
print("dL/dW =\n", dW, "\ndL/db =", G.sum(), "\nG dolgulu =\n", Gp, "\nW çevrilmiş =\n", Wf, "\ndL/dX =\n", dX)
L = np.sum(G * Y)
print(f"L = {L:.0f}, <dW, W> = {np.sum(dW * W):.0f}, <dX, X> = {np.sum(dX * X):.0f}")
Xt, Wt, bt = tt(X[None, None]), tt(W[None, None]), tt(np.zeros(1))
(torch.sum(torch.tensor(G) * F.conv2d(Xt, Wt, bt))).backward()
print("autograd dW =\n", Wt.grad[0, 0].numpy(), "\nautograd dX =\n", Xt.grad[0, 0].numpy(), "\nautograd db =", bt.grad.numpy())
print("elle = autograd ?", np.array_equal(dW, Wt.grad[0, 0].numpy()), np.array_equal(dX, Xt.grad[0, 0].numpy()))
# 1B adımlı örnek: x = (1..5), w = (1, 0, -1), p = 1, s = 2, g = (1, 2, -1)
x1d, w1d, g1d = np.arange(1.0, 6.0), np.array([1.0, 0.0, -1.0]), np.array([1.0, 2.0, -1.0])
gd1 = np.zeros(5)
gd1[::2] = g1d                                    # seyreltme: s(Ho-1)+1 = 5
gdp1 = np.pad(gd1, 2)                             # tam evrişim için k-1 = 2 dolgu
dxp1 = np.array([np.sum(gdp1[a:a + 3] * w1d[::-1]) for a in range(7)])
xt1, wt1 = tt(x1d[None, None]), tt(w1d[None, None])
y1d = F.conv1d(xt1, wt1, stride=2, padding=1)
(y1d * torch.tensor(g1d)).sum().backward()
print("1B: y =", y1d.detach().numpy().ravel(), " g seyreltilmiş =", gd1, " dX dolgulu =", dxp1, " dX =", dxp1[1:6])
print("1B autograd: dX =", xt1.grad.numpy().ravel(), " dW =", wt1.grad.numpy().ravel())

# ---------------------------------------------------------------- 2
print("\n=== 2. NumPy Conv2d: im2col, formül yolu ve autograd ===")
ayarlar = [  # (N, C_in, C_out, H, W, k, s, p)
    (2, 3, 4, 7, 7, 3, 1, 0),
    (2, 3, 4, 7, 7, 3, 1, 1),
    (2, 3, 4, 8, 8, 3, 2, 1),     # (8 + 2 - 3) % 2 = 1: son satır hiç kullanılmaz
    (3, 2, 5, 9, 6, 3, 2, 0),
    (1, 4, 2, 10, 10, 5, 3, 2),
]
en_buyuk = 0.0
for (N, Ci, Co, H, Wd, k, s, p) in ayarlar:
    x = rng.normal(size=(N, Ci, H, Wd))
    Wk = rng.normal(size=(Co, Ci, k, k))
    b = rng.normal(size=Co)
    kat = Conv2dNP(Wk, b, s, p)
    y = kat.ileri(x)
    g = rng.normal(size=y.shape)
    dx, dWk, db = kat.geri(g)
    dx2, dW2, db2, kullanilmayan = geri_formul(x, Wk, g, s, p)
    xt, wt, btt = tt(x), tt(Wk), tt(b)
    yt = F.conv2d(xt, wt, btt, stride=s, padding=p)
    (yt * torch.tensor(g)).sum().backward()
    h = [goreli(y, yt.detach().numpy()),
         goreli(dx, xt.grad.numpy()), goreli(dWk, wt.grad.numpy()), goreli(db, btt.grad.numpy()),
         goreli(dx2, dx), goreli(dW2, dWk), goreli(db2, db)]
    en_buyuk = max(en_buyuk, max(h))
    oran = kat.saklanan[0].size / x.size
    print(f"X{x.shape} W{Wk.shape} s={s} p={p} -> Y{y.shape} | kullanılmayan dolgulu satır: {kullanilmayan} | yama/girdi eleman oranı {oran:.2f}")
    print("   ileri {:.1e} | im2col-autograd dX {:.1e} dW {:.1e} db {:.1e} | formül-im2col dX {:.1e} dW {:.1e} db {:.1e}".format(*h))
print(f"en büyük göreli fark {en_buyuk:.1e} < {ESIK:g} ? {en_buyuk < ESIK}")

# ---------------------------------------------------------------- 3
print("\n=== 3. Sayısal gradyan denetimi (L = sum G * sin(Y)) ===")
N, Ci, Co, H, Wd, k, s, p = 2, 2, 3, 6, 6, 3, 2, 1
x = rng.normal(size=(N, Ci, H, Wd))
Wk = rng.normal(size=(Co, Ci, k, k))
b = rng.normal(size=Co)
kat = Conv2dNP(Wk, b, s, p)
Gs = rng.normal(size=(N, Co, cikis_boyu(H, k, s, p), cikis_boyu(Wd, k, s, p)))


def kayip():
    return float(np.sum(Gs * np.sin(kat.ileri(x))))


y = kat.ileri(x)
dx, dWk, db = kat.geri(Gs * np.cos(y))           # dL/dY = G cos(Y)
eps = 1e-5
hx = goreli(sayisal_gradyan(kayip, x, eps), dx)
hw = goreli(sayisal_gradyan(kayip, Wk, eps), dWk)
hb = goreli(sayisal_gradyan(kayip, b, eps), db)
print(f"eps={eps:g}: göreli hata dX {hx:.1e}, dW {hw:.1e}, db {hb:.1e}  (< {ESIK_SAYISAL:g} ? {max(hx, hw, hb) < ESIK_SAYISAL})")
epsler = np.logspace(-1, -12, 23)
hatalar = [goreli(sayisal_gradyan(kayip, Wk, e), dWk) for e in epsler]
i_min = int(np.argmin(hatalar))
print(f"eps taraması: en küçük hata {hatalar[i_min]:.1e} (eps={epsler[i_min]:.1e}); eps=1e-1: {hatalar[0]:.1e}; eps=1e-12: {hatalar[-1]:.1e}")
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.loglog(epsler, hatalar, "o-", color="#1f5fbf", label="ölçülen göreli hata (dL/dW)")
ax.loglog(epsler, epsler ** 2 * hatalar[0] / epsler[0] ** 2, "--", color="#c2571a", label=r"$\propto \varepsilon^2$ (kesme)")
ax.loglog(epsler, 1e-16 / epsler * hatalar[-1] / (1e-16 / epsler[-1]), ":", color="#1a7f37", label=r"$\propto u/\varepsilon$ (yuvarlama)")
ax.set_xlabel(r"adım $\varepsilon$")
ax.set_ylabel("göreli hata")
ax.set_ylim(1e-13, 1)
ax.legend(fontsize=8)
ax.set_title("Merkezi fark: kesme ve yuvarlama hatası", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0003_sayisal_gradyan_eps.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 4
print("\n=== 4. Transpoze evrişim = girdi gradyanı ===")
H, k, s, p = 4, 3, 2, 1
Wk1 = rng.normal(size=(1, 1, k, k))
Ho = cikis_boyu(H, k, s, p)
M = np.zeros((Ho * Ho, H * H))                    # evrişim matrisi: y = M x
for j in range(H * H):
    e = np.zeros(H * H)
    e[j] = 1.0
    M[:, j] = F.conv2d(torch.tensor(e.reshape(1, 1, H, H)), torch.tensor(Wk1), stride=s, padding=p).numpy().ravel()
print("M şekli:", M.shape, " sıfır olmayan eleman:", int(np.count_nonzero(M)), "/", M.size)
x1 = rng.normal(size=(1, 1, H, H))
g1 = rng.normal(size=(1, 1, Ho, Ho))
xt = tt(x1)
(F.conv2d(xt, torch.tensor(Wk1), stride=s, padding=p) * torch.tensor(g1)).sum().backward()
op = (H + 2 * p - k) % s                          # output_padding: kalan satır
z = F.conv_transpose2d(torch.tensor(g1), torch.tensor(Wk1), stride=s, padding=p, output_padding=op).numpy()
z0 = F.conv_transpose2d(torch.tensor(g1), torch.tensor(Wk1), stride=s, padding=p).shape
print(f"output_padding={op}; olmadan çıkış {tuple(z0)}, ile {z.shape}")
print(f"|M^T g - X.grad| göreli {goreli((M.T @ g1.ravel()).reshape(H, H), xt.grad.numpy()[0, 0]):.1e}, "
      f"|conv_transpose2d(g) - X.grad| göreli {goreli(z, xt.grad.numpy()):.1e}")
# çok kanallı: ayar 3 ile aynı şekiller
N, Ci, Co, H, Wd, k, s, p = 2, 3, 4, 8, 8, 3, 2, 1
x = rng.normal(size=(N, Ci, H, Wd))
Wk = rng.normal(size=(Co, Ci, k, k))
xt = tt(x)
yt = F.conv2d(xt, torch.tensor(Wk), stride=s, padding=p)
g = torch.randn(yt.shape, dtype=torch.float64)
(yt * g).sum().backward()
z = F.conv_transpose2d(g, torch.tensor(Wk), stride=s, padding=p, output_padding=(H + 2 * p - k) % s)
print(f"çok kanallı: conv_transpose2d ağırlığı {tuple(Wk.shape)} (C_out, C_in, k, k), çıkış {tuple(z.shape)}, "
      f"göreli fark {goreli(z.numpy(), xt.grad.numpy()):.1e} < {ESIK:g} ? {goreli(z.numpy(), xt.grad.numpy()) < ESIK}")

# ---------------------------------------------------------------- 5
print("\n=== 5. MaxPool2d ===")
Xm = np.array([[1.0, 3, 2, 0],
               [4, 2, 1, 1],
               [0, 1, 5, 5],
               [2, 1, 3, 1]])[None, None]
Gm = np.array([[1.0, 2], [3, 4]])[None, None]
ym, idx = maxpool_ileri(Xm, 2, 2)
dxm = maxpool_geri(Gm, idx, Xm.shape, 2, 2)
print("Y =\n", ym[0, 0], "\npencere içi indis (u*k+v) =\n", idx[0, 0], "\nNumPy dX =\n", dxm[0, 0])
xt = tt(Xm)
(F.max_pool2d(xt, 2, 2) * torch.tensor(Gm)).sum().backward()
print("torch max_pool2d dX =\n", xt.grad[0, 0].numpy())
xt2 = tt(Xm)
pen = xt2.unfold(2, 2, 2).unfold(3, 2, 2)          # (1, 1, 2, 2, 2, 2) pencereler
(pen.amax(dim=(-2, -1)) * torch.tensor(Gm)).sum().backward()
print("torch amax dX =\n", xt2.grad[0, 0].numpy())
xs = Xm.copy()
sm = sayisal_gradyan(lambda: float(np.sum(Gm * maxpool_ileri(xs, 2, 2)[0])), xs, 1e-6)
print("sayısal (merkezi fark) dX =\n", sm[0, 0])
# örtüşen pencere (k=3, s=2), rastgele sürekli girdi: eşitlik yok
x = rng.normal(size=(2, 3, 9, 9))
y, idx = maxpool_ileri(x, 3, 2)
g = rng.normal(size=y.shape)
dx = maxpool_geri(g, idx, x.shape, 3, 2)
xt = tt(x)
yt = F.max_pool2d(xt, 3, 2)
(yt * torch.tensor(g)).sum().backward()
xs = x.copy()
num = sayisal_gradyan(lambda: float(np.sum(g * maxpool_ileri(xs, 3, 2)[0])), xs, 1e-6)
sayac = np.zeros(x.shape)
for u in range(3):
    for v in range(3):
        sayac[:, :, u:u + 2 * 4:2, v:v + 2 * 4:2] += (idx == u * 3 + v)
print(f"örtüşen k=3 s=2: Y{y.shape}; ileri {goreli(y, yt.detach().numpy()):.1e}, dX-autograd {goreli(dx, xt.grad.numpy()):.1e}, "
      f"dX-sayısal {goreli(dx, num):.1e}; birden çok pencerenin en büyüğü olan girdi: {int((sayac > 1).sum())}, en çok {int(sayac.max())} pencere")

# ---------------------------------------------------------------- 6
print("\n=== 6. AvgPool2d ===")
dxa = avgpool_geri(Gm, Xm.shape, 2, 2)
print("elle örnek dX (G/4) =\n", dxa[0, 0])
y = avgpool_ileri(x, 3, 2)
dx = avgpool_geri(g, x.shape, 3, 2)
xt = tt(x)
yt = F.avg_pool2d(xt, 3, 2)
(yt * torch.tensor(g)).sum().backward()
xs = x.copy()
num = sayisal_gradyan(lambda: float(np.sum(g * avgpool_ileri(xs, 3, 2))), xs, 1e-6)
print(f"örtüşen k=3 s=2: ileri {goreli(y, yt.detach().numpy()):.1e}, dX-autograd {goreli(dx, xt.grad.numpy()):.1e}, dX-sayısal {goreli(dx, num):.1e}")

fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.3))
for a_, veri, baslik in [(axs[0], x[0, 0], "girdi X (9×9)"),
                         (axs[1], sayac[0, 0], "max: kaç pencerenin\nen büyüğü (k=3, s=2)"),
                         (axs[2], avgpool_geri(np.ones((1, 1, 4, 4)), (1, 1, 9, 9), 3, 2)[0, 0] * 9,
                          "avg: kaç pencereye giriyor\n(G=1 iken dX·9)")]:
    im = a_.imshow(veri, cmap="viridis")
    a_.set_title(baslik, fontsize=9)
    a_.set_xticks([])
    a_.set_yticks([])
    fig.colorbar(im, ax=a_, fraction=0.046)
fig.tight_layout()
fig.savefig(CIKTI / "0003_havuzlama_gradyan.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 7
print("\n=== 7. Bellek: geri geçiş için saklanan tensörler ===")
torch.manual_seed(0)
conv1 = torch.nn.Conv2d(3, 16, 3, padding=1)
conv2 = torch.nn.Conv2d(16, 32, 3, padding=1)
xb = torch.randn(8, 3, 32, 32)
y1 = conv1(xb)
print("Conv2d grad_fn:", type(y1.grad_fn).__name__,
      {a: tuple(getattr(y1.grad_fn, a).shape) for a in dir(y1.grad_fn) if a.startswith("_saved_") and torch.is_tensor(getattr(y1.grad_fn, a))})
pr = torch.relu(y1)
print("ReLU grad_fn:", type(pr.grad_fn).__name__,
      {a: tuple(getattr(pr.grad_fn, a).shape) for a in dir(pr.grad_fn) if a.startswith("_saved_") and torch.is_tensor(getattr(pr.grad_fn, a))})
pm = F.max_pool2d(y1, 2)
print("MaxPool2d grad_fn:", type(pm.grad_fn).__name__,
      {a: (tuple(getattr(pm.grad_fn, a).shape), str(getattr(pm.grad_fn, a).dtype)) for a in dir(pm.grad_fn)
       if a.startswith("_saved_") and torch.is_tensor(getattr(pm.grad_fn, a))})
pa = F.avg_pool2d(y1, 2)
print("AvgPool2d grad_fn:", type(pa.grad_fn).__name__,
      {a: tuple(getattr(pa.grad_fn, a).shape) for a in dir(pa.grad_fn) if a.startswith("_saved_") and torch.is_tensor(getattr(pa.grad_fn, a))})
parametre = {q.data_ptr() for q in list(conv1.parameters()) + list(conv2.parameters())}


def olc(N, grad=True):
    """Küçük ağın ileri geçişinde saklanan tensörleri say (parametre hariç, aynı bellek bir kez)."""
    gorulen = {}

    def paketle(t):
        if t.data_ptr() not in parametre:
            gorulen[t.data_ptr()] = (tuple(t.shape), str(t.dtype).replace("torch.", ""), t.numel() * t.element_size())
        return t
    xb = torch.randn(N, 3, 32, 32)
    with torch.autograd.graph.saved_tensors_hooks(paketle, lambda t: t), torch.set_grad_enabled(grad):
        h = F.max_pool2d(torch.relu(conv1(xb)), 2)
        conv2(h).sum()
    return gorulen


for N in (8, 16):
    kayit = olc(N)
    print(f"N={N}: saklanan {len(kayit)} tensör, toplam {sum(v[2] for v in kayit.values()):,} bayt")
    if N == 8:
        for v in kayit.values():
            print("   ", v)
beklenen = 8 * (3 * 32 * 32 * 4 + 16 * 32 * 32 * 4 + 16 * 16 * 16 * 8 + 16 * 16 * 16 * 4)
print(f"formül (N=8): X 4B + ReLU çıkışı 4B + indis 8B + havuz çıkışı 4B = {beklenen:,} bayt")
print(f"no_grad: saklanan {len(olc(8, grad=False))} tensör")
print("\nPNG: 0003_sayisal_gradyan_eps.png 0003_havuzlama_gradyan.png")
```

**Çıktı** (bu makinede, birebir):

```
=== 1. Elle örnek: 3x3 girdi, 2x2 çekirdek ===
Y =
 [[19. 25.]
 [37. 43.]]
dL/dW =
 [[ 7.  9.]
 [13. 15.]] 
dL/db = 2.0 
G dolgulu =
 [[ 0.  0.  0.  0.]
 [ 0.  1. -1.  0.]
 [ 0.  0.  2.  0.]
 [ 0.  0.  0.  0.]] 
W çevrilmiş =
 [[3. 2.]
 [1. 0.]] 
dL/dX =
 [[ 0.  1. -1.]
 [ 2.  1. -1.]
 [ 0.  4.  6.]]
L = 80, <dW, W> = 80, <dX, X> = 80
autograd dW =
 [[ 7.  9.]
 [13. 15.]] 
autograd dX =
 [[ 0.  1. -1.]
 [ 2.  1. -1.]
 [ 0.  4.  6.]] 
autograd db = [2.]
elle = autograd ? True True
1B: y = [-2. -2.  4.]  g seyreltilmiş = [ 1.  0.  2.  0. -1.]  dX dolgulu = [ 1.  0.  1.  0. -3.  0.  1.]  dX = [ 0.  1.  0. -3.  0.]
1B autograd: dX = [ 0.  1.  0. -3.  0.]  dW = [ 0.  2. 10.]

=== 2. NumPy Conv2d: im2col, formül yolu ve autograd ===
X(2, 3, 7, 7) W(4, 3, 3, 3) s=1 p=0 -> Y(2, 4, 5, 5) | kullanılmayan dolgulu satır: 0 | yama/girdi eleman oranı 4.59
   ileri 2.0e-16 | im2col-autograd dX 4.0e-17 dW 7.3e-17 db 3.9e-16 | formül-im2col dX 1.6e-16 dW 2.6e-16 db 2.4e-16
X(2, 3, 7, 7) W(4, 3, 3, 3) s=1 p=1 -> Y(2, 4, 7, 7) | kullanılmayan dolgulu satır: 0 | yama/girdi eleman oranı 9.00
   ileri 1.3e-16 | im2col-autograd dX 4.4e-17 dW 1.1e-16 db 1.0e-16 | formül-im2col dX 1.6e-16 dW 3.8e-16 db 1.9e-16
X(2, 3, 8, 8) W(4, 3, 3, 3) s=2 p=1 -> Y(2, 4, 4, 4) | kullanılmayan dolgulu satır: 1 | yama/girdi eleman oranı 2.25
   ileri 1.9e-16 | im2col-autograd dX 7.6e-17 dW 6.5e-17 db 1.2e-16 | formül-im2col dX 1.2e-16 dW 2.2e-16 db 3.8e-16
X(3, 2, 9, 6) W(5, 2, 3, 3) s=2 p=0 -> Y(3, 5, 4, 2) | kullanılmayan dolgulu satır: 0 | yama/girdi eleman oranı 1.33
   ileri 1.9e-16 | im2col-autograd dX 1.3e-16 dW 1.6e-16 db 2.0e-16 | formül-im2col dX 1.2e-16 dW 2.1e-16 db 2.2e-16
X(1, 4, 10, 10) W(2, 4, 5, 5) s=3 p=2 -> Y(1, 2, 4, 4) | kullanılmayan dolgulu satır: 0 | yama/girdi eleman oranı 4.00
   ileri 2.7e-16 | im2col-autograd dX 3.7e-17 dW 1.5e-16 db 1.9e-16 | formül-im2col dX 1.2e-16 dW 1.6e-16 db 0.0e+00
en büyük göreli fark 3.9e-16 < 1e-10 ? True

=== 3. Sayısal gradyan denetimi (L = sum G * sin(Y)) ===
eps=1e-05: göreli hata dX 8.2e-11, dW 6.4e-11, db 6.3e-11  (< 1e-07 ? True)
eps taraması: en küçük hata 6.4e-11 (eps=1.0e-05); eps=1e-1: 6.3e-03; eps=1e-12: 2.4e-04

=== 4. Transpoze evrişim = girdi gradyanı ===
M şekli: (4, 16)  sıfır olmayan eleman: 25 / 64
output_padding=1; olmadan çıkış (1, 1, 3, 3), ile (1, 1, 4, 4)
|M^T g - X.grad| göreli 8.0e-17, |conv_transpose2d(g) - X.grad| göreli 0.0e+00
çok kanallı: conv_transpose2d ağırlığı (4, 3, 3, 3) (C_out, C_in, k, k), çıkış (2, 3, 8, 8), göreli fark 0.0e+00 < 1e-10 ? True

=== 5. MaxPool2d ===
Y =
 [[4. 2.]
 [2. 5.]] 
pencere içi indis (u*k+v) =
 [[2 0]
 [2 0]] 
NumPy dX =
 [[0. 0. 2. 0.]
 [1. 0. 0. 0.]
 [0. 0. 4. 0.]
 [3. 0. 0. 0.]]
torch max_pool2d dX =
 [[0. 0. 2. 0.]
 [1. 0. 0. 0.]
 [0. 0. 4. 0.]
 [3. 0. 0. 0.]]
torch amax dX =
 [[0. 0. 2. 0.]
 [1. 0. 0. 0.]
 [0. 0. 2. 2.]
 [3. 0. 0. 0.]]
sayısal (merkezi fark) dX =
 [[0. 0. 2. 0.]
 [1. 0. 0. 0.]
 [0. 0. 2. 2.]
 [3. 0. 0. 0.]]
örtüşen k=3 s=2: Y(2, 3, 4, 4); ileri 0.0e+00, dX-autograd 1.1e-17, dX-sayısal 4.5e-10; birden çok pencerenin en büyüğü olan girdi: 22, en çok 4 pencere

=== 6. AvgPool2d ===
elle örnek dX (G/4) =
 [[0.25 0.25 0.5  0.5 ]
 [0.25 0.25 0.5  0.5 ]
 [0.75 0.75 1.   1.  ]
 [0.75 0.75 1.   1.  ]]
örtüşen k=3 s=2: ileri 0.0e+00, dX-autograd 5.2e-17, dX-sayısal 1.4e-09

=== 7. Bellek: geri geçiş için saklanan tensörler ===
Conv2d grad_fn: ConvolutionBackward0 {'_saved_input': (8, 3, 32, 32), '_saved_weight': (16, 3, 3, 3)}
ReLU grad_fn: ReluBackward0 {'_saved_result': (8, 16, 32, 32)}
MaxPool2d grad_fn: MaxPool2DWithIndicesBackward0 {'_saved_result1': ((8, 16, 16, 16), 'torch.int64'), '_saved_self': ((8, 16, 32, 32), 'torch.float32')}
AvgPool2d grad_fn: AvgPool2DBackward0 {'_saved_self': (8, 16, 32, 32)}
N=8: saklanan 4 tensör, toplam 1,015,808 bayt
    ((8, 3, 32, 32), 'float32', 98304)
    ((8, 16, 32, 32), 'float32', 524288)
    ((8, 16, 16, 16), 'int64', 262144)
    ((8, 16, 16, 16), 'float32', 131072)
N=16: saklanan 4 tensör, toplam 2,031,616 bayt
formül (N=8): X 4B + ReLU çıkışı 4B + indis 8B + havuz çıkışı 4B = 1,015,808 bayt
no_grad: saklanan 0 tensör

PNG: 0003_sayisal_gradyan_eps.png 0003_havuzlama_gradyan.png
```

**Çıktıyı oku.**

- **1. bölüm:** elle bulunan bütün sayılar çıkar: *Y*, ∂*L*/∂*W* = (7, 9; 13, 15), ∂*L*/∂*b* = 2, ∂*L*/∂*X*. Euler denetimi üç kez 80. `autograd` ile eşitlik tam (`True True`), çünkü bütün sayılar tam sayıdır. 1B adımlı örnekte dolgulu gradyan (1, 0, 1, 0, −3, 0, 1), kırpılmış (0, 1, 0, −3, 0), ∂*L*/∂*w* = (0, 2, 10): elle hesapla aynı.
- **2. bölüm:** beş ayarda en büyük göreli fark 3,9×10⁻¹⁶ (eşik 10⁻¹⁰). Formül yolu (seyrelt-çevir) ile im2col yolu da aynı. Üçüncü ayarda (*H* = 8, *s* = 2, *p* = 1) bir dolgulu satır hiç kullanılmaz; gradyanı sıfır kalır ve yine doğru çıkar. Yama/girdi oranı adım 1 ve "aynı" dolguda 9,00'dır (*k*²); adım 2'de 2,25'e iner (9/4).
- **3. bölüm:** *ε* = 10⁻⁵'te göreli hata 10⁻¹¹ mertebesinde (eşik 10⁻⁷). Tarama Şekil 5'tedir: büyük *ε*'da hata *ε*² ile, küçük *ε*'da 1/*ε* ile büyür; en küçük hata *ε* ≈ 10⁻⁵'tedir (Soru 3'teki `u^(1/3)`).
- **4. bölüm:** *M* 4×16; 64 elemandan 25'i sıfırdan farklı (dolgu kenarında çekirdeğin bir kısmı dışarı taşar, bu yüzden 4·9 = 36'dan az). *M*ᵀ*g* ve `conv_transpose2d` girdi gradyanına eşit. `output_padding` olmadan çıkış 3×3; *r* = 1 ile 4×4. Çok kanallı durumda ağırlık tensörü (*C*ₒᵤₜ, *C*ᵢₙ, *k*, *k*) = (4, 3, 3, 3) olduğu gibi verilir ve çıkış girdinin şekli (2, 3, 8, 8)'dir.
- **5. bölüm:** pencere içi indis matrisi (2, 0; 2, 0): sol üstte *u*·2 + *v* = 2 yani (1, 0), sağ altta 0 yani (2, 2). NumPy ve `max_pool2d` gradyanı ilk konuma verir; `amax` ve merkezi fark ikiye böler. Rastgele girdide eşitlik yoktur; örtüşen havuzlamada sayısal fark 4,5×10⁻¹⁰.
- **6. bölüm:** elle örnekteki 0,25/0,5/0,75/1 dağılımı çıkar. Örtüşen ortalama havuzlama `autograd` ve sayısal gradyanla uyumlu.
- **7. bölüm:** evrişim girdisini ve ağırlığını, en büyük havuzlama girdisini ve int64 indisini saklar. Ortalama havuzlama da girdisini saklar; formül yalnız şekle ihtiyaç duysa da PyTorch'un bu sürümü tensörü tutar. Saklanan bellek formülle bayt bayt aynı ve *N*'yle doğrusal; `no_grad`'da sıfır.

![Merkezi farkın göreli hatası adım büyüklüğüne göre, log-log ölçek](gorsel/k3-sek-05.png)

*Şekil 5. Evrişim ağırlık gradyanının merkezi fark hatası, float64. Sağda kesme hatası (∝ *ε*², turuncu kesikli), solda yuvarlama hatası (∝ *u*/*ε*, yeşil noktalı) baskındır. Dip *ε* ≈ 10⁻⁵'te, hata 6,4×10⁻¹¹. *ε* = 10⁻¹²'de hata 2,4×10⁻⁴'e çıkar: "küçük adım daha iyi" yanlıştır.*

![Rastgele 9x9 girdi, en büyük havuzlamada piksel başına kazanılan pencere sayısı ve ortalama havuzlamada piksel başına pencere sayısı](gorsel/k3-sek-06.png)

*Şekil 6. 9×9 rastgele girdi (ilk örnek, ilk kanal), 3×3 pencere, adım 2. Orta: her pikselin kaç pencerenin en büyüğü olduğu. Çoğu piksel 0'dır, yani hiç gradyan almaz; bir piksel 4 pencerenin en büyüğüdür ve dört gradyanın toplamını alır. Sağ: ortalama havuzlamada her pikselin kaç pencereye girdiği (*G* = 1 iken ∂*L*/∂*X*·9). Desen düzenlidir: örtüşen satır ve sütunlar 2 ya da 4 pencereye girer.*

### Sık yapılan hatalar

**Hata 1: Çekirdeği çevirmeyi unutmak.** Belirti: gradyan denetimi yalnız bazı çekirdeklerde başarısız olur. Simetrik çekirdekte (*W* = rot180(*W*)) hata görünmez; testi 3×3 ortalama çekirdekle yaptıysan geçer. Neden: ∂*L*/∂*X*'te *G*'nin indisi *p* − *u*, zıt yönde ilerler (Bölüm 4). Düzeltme: `W[..., ::-1, ::-1]` kullan ve testi rastgele, simetrik olmayan çekirdekle yap. Ağırlık gradyanında çevirme *yoktur*; oraya eklemek de aynı hatadır.

**Hata 2: col2im'de atama ya da yinelenen indisle +=.** Belirti: girdi gradyanı yalnız adım ≥ *k* iken doğru; örtüşen pencerede yanlış çıkar (yalnız son pencerenin katkısı kalır). Neden: `dxp[...] = ...` önceki pencerenin katkısını siler. Daha sinsi biçimi: NumPy'de `dx[idx] += v`, `idx` aynı konumu iki kez içerse bile yalnız bir kez ekler (tamponlu atama). Düzeltme: dilim başına `+=` (bu dersin kodu) ya da `np.add.at(dx, idx, v)`. PyTorch'ta `index_add_` ya da `scatter_add_`.

**Hata 3: Adımlı evrişimde kalan satırı ve output\_padding'i unutmak.** Belirti: girdi gradyanının şekli bir eksik çıkar; ya da transpoze evrişimle yukarı örneklenen harita atlama bağlantısıyla birleştirilemez (31×31 ile 32×32). Neden: *s*(*H*ₒᵤₜ − 1) + *k* < *H* + 2*p* olabilir; fark `r = (H+2p−k) mod s`. Düzeltme: sonucu *X̃* boyunda sıfır diziye yaz (kod: `dxp[:, :, :Hf, :Wf_] +=`); transpoze evrişimde `output_padding=r` ver ya da `output_size` parametresiyle hedef boyu açıkça iste.

**Hata 4: En büyük havuzlamayı (ya da ReLU'yu) eşitlikli girdide sayısal gradyanla denetlemek.** Belirti: "analitik 4, sayısal 2" farkı; test başarısız. Neden: eşitlik noktasında türev yoktur; merkezi fark iki tek yönlü türevin ortalamasını verir (Bölüm 10, adım 4). Tam sayılı test girdileri, sıfırla dolgu, ReLU'dan sonra gelen sıfırlar bu noktayı sık üretir. Düzeltme: denetimi sürekli rastgele girdiyle yap (eşitlik olasılığı 0); *ε*'u en büyük ile ikinci büyük arasındaki farktan küçük tut. Eşitlikte iki farklı sonuç da doğrudur; yalnız alt gradyan seçimi farklıdır.

**Hata 5: Sapma gradyanında batch toplamını atlamak ya da iki kez ortalamak.** Belirti: ∂*L*/∂*b* *N* kat küçük ya da büyük; sapma ağırlıklardan farklı hızda öğrenir. Neden: *b* bütün örneklerde ve bütün konumlarda paylaşılır; gradyan *n*, *i*, *j* üzerinden *toplamdır*. Kayıp batch ortalamasıysa 1/*N* zaten *G*'nin içindedir. Düzeltme: `db = g.sum(axis=(0, 2, 3))`; ayrıca bölme yapma.

**Hata 6: Kaybı grafla birlikte biriktirmek.** Belirti: eğitim döngüsünde bellek her adımda artar ve sonunda biter. Neden: `toplam_kayip += loss` satırı `loss` tensörünü ve onun bütün grafını, yani Bölüm 12'deki bütün saklanan aktivasyonları yaşatır. Düzeltme: `toplam_kayip += loss.item()` ya da `loss.detach()`. Değerlendirmede `torch.no_grad()` kullan; kod saklanan tensör sayısını orada 0 ölçer.

**Hata 7: Gradyan denetimini float32 ile ve çok küçük ε ile yapmak.** Belirti: doğru kod "10⁻³ göreli hata" ile başarısız görünür; ya da hatalı kod tesadüfen geçer. Neden: merkezi farkın en iyi hatası `≈ u^(2/3)`; float32'de 10⁻⁵ civarı. *ε* küçüldükçe yuvarlama hatası büyür (Şekil 5). Düzeltme: denetimi float64'te, *ε* ≈ 10⁻⁵–10⁻⁶ ile yap; eşiği 10⁻⁷ civarında koy.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Tek kanal, *X* 32×32, çekirdek 5×5, adım 1, dolgu yok. `∂L/∂W = X⋆ G` korelasyonunda "çekirdek" rolündeki *G*'nin şekli ve sonucun şekli nedir?

a) *G*: 32×32; sonuç 1×1

b) *G*: 5×5; sonuç 28×28

c) *G*: 28×28; sonuç 5×5

d) *G*: 28×28; sonuç 32×32

**Soru 2.** Adım 1, dolgu yok. ∂*L*/∂*X* hangisidir?

a) `X ⋆ G`

b) `pad_(k−1)(G) ⋆ rot180(W)`

c) `pad_(k−1)(G) ⋆ W`

d) `G ⋆ rot180(W)`

**Soru 3.** `Conv2d(k=3, s=2, p=1)` 32×32 girdiden 16×16 çıkış üretir. Aynı ayarlı `ConvTranspose2d`'nin 16×16'dan 32×32 üretmesi için `output_padding` kaç olmalı?

a) 1

b) 0

c) 2

d) Hiçbir değer yetmez; dolgu değişmeli

**Soru 4.** En büyük havuzlama penceresi {5, 5, 3, 1}, çıkış gradyanı *G* = 4. Hangisi doğrudur?

a) `max_pool2d` (2, 2, 0, 0) verir; tek doğru cevap budur

b) Gradyan dört konuma da 1'er dağılır

c) Eşitlikte gradyan sıfırdır; hiçbir konum almaz

d) `max_pool2d` (4, 0, 0, 0), merkezi fark (2, 2, 0, 0) verir; ikisi de geçerli alt gradyandır

**Soru 5.** *G*'nin şekli (8, 16, 10, 10). ∂*L*/∂*b*'nin şekli nedir ve her eleman kaç sayının toplamıdır? Ayrıca ∂*L*/∂*W* için ileri geçişten hangi tensör saklanmalıdır?

a) (8, 16); 100 sayı; çıkış *Y*

b) (16); 800 sayı; girdi *X*

c) (16); 100 sayı; girdi *X*

d) (16, 10, 10); 8 sayı; hiçbir şey

### Kendin yap

1. **Elle geri geçiş.** `X = [1 2 0; 0 1 3; 2 0 1]`, `W = [1 −1; 0 2]`, *b* = 0, `G = [1 0; −1 1]`, *L* = Σ *G*⊙*Y*. *Y*, *L*, ∂*L*/∂*W*, ∂*L*/∂*b*, ∂*L*/∂*X*'i hesapla. Euler denetimini yap. Sonucu `F.conv2d` ve `backward` ile doğrula. **Cevap:**  İleri: *Y*₀₀ = 1 − 2 + 0 + 2 = 1, *Y*₀₁ = 2 − 0 + 0 + 6 = 8, *Y*₁₀ = 0 − 1 + 0 + 0 = −1, *Y*₁₁ = 1 − 3 + 0 + 2 = 0. *L* = 1·1 + 0·8 + (−1)(−1) + 1·0 = 2. `∂L/∂W = X⋆ G`: (0, 0): 1·1 + 0·2 + (−1)·0 + 1·1 = 2. (0, 1): 2 + 0 − 1 + 3 = 4. (1, 0): 0 + 0 − 2 + 0 = −2. (1, 1): 1 + 0 − 0 + 1 = 2. Sonuç `[2 4; −2 2]`. ∂*L*/∂*b* = 1 + 0 − 1 + 1 = 1. `∂L/∂X = pad_1(G)⋆ W'`, `W' = [2 0; −1 1]`: `[1 −1 0; −1 4 −1; 0 −2 2]`. Örnek: *X*₁₁ dört çıkışta: *G*₀₀*W*₁₁ + *G*₀₁*W*₁₀ + *G*₁₀*W*₀₁ + *G*₁₁*W*₀₀ = 2 + 0 + 1 + 1 = 4. Euler: ⟨∂*L*/∂*W*, *W*⟩ = 2 − 4 + 0 + 4 = 2; ⟨∂*L*/∂*X*, *X*⟩ = 1 − 2 + 0 + 0 + 4 − 3 + 0 + 0 + 2 = 2. İkisi de *L*. PyTorch aynı sayıları verir.
2. **Genişletmeli evrişimin geri geçişi.** Genişletme *d* ile ileri geçiş `Y_ij = Σ_(u,v) W_uv X_(i+du,j+dv)` (Ders 0001). ∂*L*/∂*W* ve ∂*L*/∂*X*'i türet. Her birini `F.conv2d` ile tek satırda yaz ve `autograd` ile karşılaştır (7×7 girdi, 3×3 çekirdek, *d* = 2).

**Cevap:**

`∂L/∂W_uv = Σ_ij G_ij X_(i+du,j+dv)`. Bu, *G*'yi çekirdek alıp *X* üzerinde *adım* *d* ile korelasyondur: (*u*, *v*) konumunda pencere *du*'dan başlar. Yani ileri geçişteki genişletme, ağırlık gradyanında adıma dönüşür (Bölüm 6'nın tersi). ∂*L*/∂*X*: *W*'yi genişlet (`W^(↑)`, elemanlar arasına *d* − 1 sıfır; boy *d*(*k* − 1) + 1), Bölüm 4'ü uygula: `pad_(d(k−1))(G)⋆rot180(W^(↑))`.

```
x = torch.randn(1, 1, 7, 7, dtype=torch.float64, requires_grad=True)
w = torch.randn(1, 1, 3, 3, dtype=torch.float64, requires_grad=True)
y = F.conv2d(x, w, dilation=2)                 # (1, 1, 3, 3)
g = torch.randn_like(y)
(y * g).sum().backward()
dw = F.conv2d(x.detach(), g, stride=2)         # genişletme -> adım
wd = torch.zeros(1, 1, 5, 5, dtype=torch.float64)
wd[..., ::2, ::2] = w.detach()                 # W'yi genişlet
dx = F.conv2d(F.pad(g, (4, 4, 4, 4)), wd.flip(-1, -2))
print((dw - w.grad).abs().max(), (dx - x.grad).abs().max())   # ikisi de ~1e-16
```

Bu makinede iki fark 8,9×10⁻¹⁶ ve 1,1×10⁻¹⁶ çıktı.

1. **`np.add.at` ile col2im ve tuzak.** Kodun `col2im` fonksiyonunu, bütün yama elemanlarının hedef indislerini önceden hesaplayıp tek bir `np.add.at(dxp, (n, c, a, b), dcols_duz)` çağrısıyla yeniden yaz. Sonra aynı satırı `dxp[n, c, a, b] += dcols_duz` ile yaz. Adım 1'de iki sonucu `autograd` ile karşılaştır. Hangisi neden yanlış? **Cevap:**  İndisler: *a* = *si* + *u*, *b* = *sj* + *v*; satır (*n*, *i*, *j*), sütun (*c*, *u*, *v*) için `np.meshgrid` ya da broadcast ile kurulur. `np.add.at` yinelenen indislerde her katkıyı ayrı ekler: sonuç `autograd` ile 10⁻¹⁶ düzeyinde aynıdır. `dxp[idx] += v` ise önce `dxp[idx] + v`'yi hesaplar, sonra atar; aynı indis birden çok kez geçtiğinde yalnız sonuncusu kalır. Adım 1'de iç pikseller *k*² = 9 kez geçer; bu piksellerin gradyanında yalnız bir pencerenin katkısı kalır, diğer sekizi kaybolur. Adım ≥ *k* olsaydı pencereler örtüşmez ve iki yol aynı sonucu verirdi; hata yalnız örtüşmede görünür (Hata 2).

**Medium yazısı fikri.** Başlık: "Evrişimin geri geçişi: neden çekirdek çevrilir ve transpoze evrişim nereden gelir?" Üç şekil: (1) Şekil 1-2 gibi aynı 3×3 örnekte `X⋆ G` ve `pad(G)⋆rot180(W)`; (2) Şekil 3 gibi evrişim matrisi ve devriği; (3) Şekil 4 gibi en büyük havuzlamada eşitlik ve iki kütüphane davranışı.

## Cevaplar

### Konu 1: Evrişim işlemi: dolgu, adım, genişletme

#### Önce hatırla

**Soru 1.** *W* şekli (*D*ₒᵤₜ, *D*ᵢₙ) = (256, 512): 131 072 ağırlık (weight). Sapma (bias) *b* 256 elemanlıdır. Toplam 131 328. Bu derste evrişim katmanının parametre sayısını aynı yolla sayacağız ve farkı göreceğiz.

**Soru 2.** *Y* = *XW*ᵀ çarpımında *Y*'nin her elemanı *D*ᵢₙ çarpım ve toplam ister. *Y*'nin *B*·*D*ₒᵤₜ elemanı vardır. Toplam *B* *D*ᵢₙ *D*ₒᵤₜ = 32·512·256 = 4 194 304 çarpma-toplama. Evrişimde aynı sayımı "çıkış elemanı sayısı × eleman başına iş" diye yapacağız.

**Soru 3.** Konvolüsyon çekirdeği 180° çevirip kaydırır; çapraz korelasyon çevirmeden kaydırır. Simetrik çekirdekte ikisi aynıdır. Kenarda üç yol vardır: sıfırla doldurmak, yansıtmak, kenar pikselini tekrarlamak. Seçim kenardaki sonucu değiştirir.

#### Kendini sına

**Soru 1: b)** Doğru: ⌊(32 + 4 − 4 − 1)/2⌋ + 1 = ⌊31/2⌋ + 1 = 15 + 1 = 16. "Same" dolgu (2*p* = *k* − 1) ve adım 2 olduğundan ⌈32/2⌉ = 16 ile de bulunur. 15, +1'i unutmaktır; 17, aşağı yerine yukarı yuvarlamaktır.

**Soru 2: d)** Doğru: 256·128·9 + 256 = 294 912 + 256 = 295 168. 294 912 sapmayı unutur. 295 040, sapmayı girdi kanalı başına (128) sayar; sapma çıkış kanalı başına tek sayıdır. Dolgu parametre sayısını değiştirmez.

**Soru 3: a)** Doğru: etkin boy *d*(*k* − 1) + 1 = 7; toplam dolgu *d*(*k* − 1) = 6, her yana 3. 1, genişletmeyi unutup *k*//2 almaktır (Hata 1).

**Soru 4: c)** Doğru: `y_(n,i,j) = Vx_(n,i,j) + b`; *V* ve *b* konumdan bağımsız. Komşuluğa hiç bakmaz, kanalları karıştırır (ilk seçenek tersidir). Parametresi *C*ₒᵤₜ*C*ᵢₙ + *C*ₒᵤₜ: doğrusal katmanla aynı. Kanal sayısını değiştirmek için kullanılır.

**Soru 5: b)** Doğru: oran *k*²*H*ₒᵤₜ*W*ₒᵤₜ/(*HW*); "same" dolgu ve *s* = 1'de *H*ₒᵤₜ = *H*, oran *k*² = 9. Kodun 8. bölümü 6,1 MiB'a karşı 55,1 MiB ölçer. Kanal sayısı oranda sadeleşir. Col gerçek bir kopyadır: her piksel 9 sütunda bulunur.

### Konu 2: Alıcı alan, havuzlama ve derinlik ayrık evrişim

#### Önce hatırla

**Soru 1.** Formül: *H*ₒᵤₜ = ⌊(*H* + 2*p* − *d*(*k* − 1) − 1)/*s*⌋ + 1. Yerine koy: ⌊(5 + 2 − 2 − 1)/2⌋ + 1 = ⌊4/2⌋ + 1 = 3. Çıkış 3×3. Bu derste aynı formülle her katmanın boyunu bulacağız; alıcı alanın hangi birimler için tanımlı olduğunu o belirler.

**Soru 2.** Etkin çekirdek boyu *d*(*k* − 1) + 1 = 2·2 + 1 = 5. Alan 5×5'tir; ağırlık sayısı yine 3·3 = 9'dur. Aradaki pikseller okunmaz. Bu "okunmayan piksel" fikri bu derste alıcı alanda delik olarak geri gelecek.

**Soru 3.** `x.grad`, tek bir çıkış biriminin girdiye göre türevini tutar: `∂y_(i,i)/∂x`. Şekli *x*'in şeklidir. Bir girdi pikselinin türevi sıfırdan farklıysa o piksel bu çıkışı etkiler. Bu derste alıcı alanı tam olarak böyle ölçeceğiz.

#### Kendini sına

**Soru 1: c)** Doğru: 8. *r*₁ = 1 + 2·1 = 3, *j*₁ = 1. Havuz: *r*₂ = 3 + 1·1 = 4, *j*₂ = 2. *r*₃ = 4 + 2·*j*₂ = 8. 6, adımı yok saymaktır (1 + 2 + 1 + 2). 7, havuzun adımını sayıp kendi katkısını unutmaktır (1 + 2 + 2·2). 9, her katmanı *j*ₗ₋₁ yerine *j*ₗ ile çarpmaktır (3 + 1·2 + 2·2): Hata 1.

**Soru 2: b)** Doğru: oran 1/*C*ₒᵤₜ + 1/*k*²; *C*ᵢₙ sadeleşir. 1/256 + 1/9 = 0,0039 + 0,1111 = 0,1150; yaklaşık 8,7 kat kazanç. 1/9 yalnız *C*ₒᵤₜ → ∞ sınırıdır. 1/64 yazmak *C*ᵢₙ ile *C*ₒᵤₜ'u karıştırmaktır.

**Soru 3: d)** Doğru: toplam adım *S* = 2·2 = 4. Sonuç 5'e göre `F(T_(4τ′) x) = F(x)`. 2 piksel kayma ilk seyreltmeden sonra 1 piksele iner; ikinci seyreltme için 2'nin katı değildir (Teorem 3b). Küresel ortalama yalnız kendi girdisindeki kaymayı siler; önceki seyreltmeler kaymayı kaymadan başka bir şeye çevirmiş olabilir.

**Soru 4: a)** Doğru: kuramsal yarı genişlik *n* ile, standart sapma √(2*n*/3) ile büyür. *n* → 4*n*: yarı genişlik 4 kat, standart sapma √4 = 2 kat. Koddaki *n* = 10 → 40: 2,582 → 5,164, tam 2 kat.

**Soru 5: c)** Doğru: derinlik adımı da *BHWC* girdiyi okur ve *BHWC* çıktıyı yazar; MAC ise 128 kat azdır. Yoğunluk 1,1 MAC/bayt: işlemci veri bekler. Sayaç formülle birebir aynıdır (kod, `assert`). Ağırlık yalnız 1 152 sayıdır; trafiğin önemsiz bir kısmıdır.

### Konu 3: Evrişim ve havuzlamanın geri geçişi

#### Önce hatırla

**Soru 1.** ∂*L*/∂*W* = *G*ᵀ*X* (*M*×*D*), ∂*L*/∂*X* = *GW* (*N*×*D*), `∂L/∂b = Σ_n G_(n,:)`. Şekil eşleme kuralı: gradyanın şekli parametrenin şekliyle aynıdır. Bu derste aynı kuralı dört eksenli tensörlere uygulayacağız. im2col yolunda (Bölüm 8) bu üç formül aynen geri gelir.

**Soru 2.** *H*ₒᵤₜ = ⌊(8 + 2 − 3)/2⌋ + 1 = ⌊3,5⌋ + 1 = 4. Son pencere *s*(*H*ₒᵤₜ − 1) = 6. satırdan başlar ve 6 + *k* − 1 = 8. satırda biter (0'dan sayarak). Dolgulu girdinin boyu *H* + 2*p* = 10; 9. satır hiçbir pencereye girmez. Kalan satır sayısı `(H+2p−k) mod s = 7 mod 2 = 1`. Bu kalan, Bölüm 6'da ve transpoze evrişimde (Bölüm 9) yeniden çıkacak.

**Soru 3.** Kesme hatası ∝ *ε*² (Taylor açılımının atılan üçüncü dereceden terimi) ve yuvarlama hatası ∝ *u*/*ε* (*u* makine epsilonu). İkisinin toplamı `ε ≈ u^(1/3)` civarında en küçüktür. float64'te *u* ≈ 1,1×10⁻¹⁶, `u^(1/3) ≈ 5×10^(−6)`; hata 10⁻¹¹–10⁻¹⁰ mertebesine iner. float32'de *u* ≈ 6×10⁻⁸; en iyi hata ancak 10⁻⁵ civarındadır ve gerçek bir hatayı gizleyebilir. Kodun 3. bölümü bu eğriyi çizer.

#### Kendini sına

**Soru 1: c)** Doğru: *G*, *Y* ile aynı şekildedir: 32 − 5 + 1 = 28. Geçerli korelasyonun çıkışı 32 − 28 + 1 = 5: *W*'nin şekli (Bölüm 2, adım 4). 32×32 sonuç, girdi gradyanının şeklidir; o da tam evrişimle çıkar.

**Soru 2: b)** Doğru: *G*'nin *W* ile tam evrişimi; korelasyonla yazınca çekirdek çevrilir ve *G*'ye *k* − 1 dolgu eklenir (Bölüm 4). `X⋆ G` ağırlık gradyanıdır. Çevirmesiz seçenek simetrik çekirdekte tesadüfen doğru çıkar (Hata 1). Dolgusuz seçenek *H*ₒᵤₜ − *k* + 1 boyunda, yanlış şekilde bir sonuç verir.

**Soru 3: a)** Doğru: `H_T = s(H_in − 1) − 2p + k + op = 2·15 − 2 + 3 + op = 31 + op`. 32 için op = 1. Bu, evrişimdeki kalan satırdır: `r = (32 + 2 − 3) mod 2 = 1` (Bölüm 9). op = 0 ile 31×31 çıkar ve atlama bağlantısı birleşmez (Hata 3).

**Soru 4: d)** Doğru: eşitlikte max türevlenemez; alt gradyan kümesi {(4*λ*, 4(1 − *λ*), 0, 0)}'dır (Bölüm 10, adım 5). `max_pool2d` ilk konumu seçer (*λ* = 1); merkezi fark ve `amax` *λ* = 1/2 verir. Dört konuma eşit dağıtma ortalama havuzlamadır. Sıfır gradyan toplamı korumaz.

**Soru 5: b)** Doğru: sapma çıkış kanalı başına tektir: (*C*ₒᵤₜ) = (16). Her eleman batch ve uzamsal toplamdır: 8·10·10 = 800 sayı (Bölüm 3, 5). `∂L/∂W = X⋆ G` girdiyi ister; PyTorch `_saved_input` olarak saklar (Bölüm 12). 100 sayı batch toplamını unutur (Hata 5).

## Ders özeti

- Evrişim çapraz korelasyondur; ağırlık tensörü (*C*out, *C*in, *k*, *k*) şeklindedir. Genişletmeyle etkin çekirdek boyu *d*(*k*−1)+1 olur. Çıkış boyutu ⌊(*H* + 2*p* − *d*(*k*−1) − 1)/*s*⌋ + 1'dir. 1×1 evrişim kanal karıştırır; im2col evrişimi matris çarpımına çevirir ve bellek harcar.
- Alıcı alan *r**l* = *r**l*−1 + (*k**l* − 1)∏*i*<*l* *s**i* ile büyür. Evrişim öteleme eşdeğişirdir; havuzlama yaklaşık değişmezlik verir. Derinlik ayrık evrişimin maliyet oranı 1/*C*out + 1/*k*²'dir. MAC sayısı gerçek gecikmeyi tek başına vermez.
- ∂*L*/∂*W* girdi ile çıkış gradyanının çapraz korelasyonudur. ∂*L*/∂*X* çıkış gradyanının 180° çevrilmiş çekirdekle tam evrişimidir. Adımlı evrişimde gradyana sıfır serpiştirilir. En büyük havuzlamada gradyan yalnız en büyük konuma gider. Transpoze evrişim, evrişimin girdi gradyanıdır.

## Gezinme

- Önceki ders: yok
- Sonraki ders: Derin Öğrenme 5.2 — CNN mimarileri (yakında)
- Aşama dizini: [Derin Öğrenme 5 — Modern bilgisayarlı görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-5/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Understanding Deep Learning (Prince, 2023)](https://udlbook.github.io/udlbook/) — Konu 1: Bölüm 10: §10.2.1 denk. (10.3) ve 1. dipnot (çapraz korelasyon), §10.2.2 dolgu ("valid" evrişim), §10.2.3 adım, çekirdek boyu ve genişletme, §10.2.4 denk. (10.4)-(10.5) ve Şekil 10.4 (tam bağlı katmanla karşılaştırma), §10.2.5 kanallar, §10.3 denk. (10.6) ve *C*ᵢ*C*ₒ*K*² ağırlık sayısı, §10.4.3 1×1 evrişim. Konu 2: Bölüm 10: §10.1 değişmezlik ve eşdeğişirlik (Denklem 10.1, 10.2); §10.2.1 eşdeğişirlik notu (Denklem 10.3 ve Problem 10.1); §10.2.6 alıcı alan; §10.4.1 seyreltme ve havuzlama; bölüm sonu notları ("Types of convolutional layers": derinlik ve gruplu evrişim; "Invariance and equivariance": max-blur-pool). Problemler 10.9–10.11 (alıcı alan), 10.15 (adımlı evrişim = evrişim + seyreltme), 10.17 (AlexNet alıcı alanı). Konu 3: (MIT Press 2023; PDF sürümü 2026-09-02). §7.4 geri yayılım algoritması, denklem 7.25 (geri geçişte ağırlık matrisinin devriğiyle çarpma, s. 106); §10.2.1 1B evrişim, denklem 10.3 ve dipnot 1 (makine öğrenmesindeki "evrişim" çapraz korelasyondur, s. 163); Şekil 10.4 (evrişim, ağırlıkları paylaşılan seyrek bir tam bağlı matristir, s. 166); §10.3 2B evrişim, denklem 10.6 (s. 170); §10.4.1 örnek seyreltme, Şekil 10.11 (en büyük ve ortalama havuzlama, s. 172-173); §10.4.2 yukarı örnekleme, Şekil 10.13 (transpoze evrişimin matrisi, aşağı örnekleme matrisinin devriğidir, s. 173-174).

Kaynak 2: [Dive into Deep Learning (Zhang, Lipton, Li, Smola)](https://d2l.ai/) — Konu 1: PDF sürümünün numaralarıyla: §6.2 denk. (6.4), (6.5), (6.8), (6.9) ve §6.2.3 "Convolution as Matrix Multiplication" (im2col); §6.3 denk. (6.12), (6.13), (6.15), (6.16) ve §6.3.1.3 dolgu değerleri; §6.4 denk. (6.17)-(6.20) ve §6.4.3 1×1 evrişim. Web sürümünde bölüm numaraları farklıdır. Konu 2: PDF numaralarıyla: §6.2.4 alıcı alan (Denklem 6.11), §6.2.4.2 etkin alıcı alan; §6.3.2.2 adım ve alıcı alan (Denklem 6.14); §6.3.3 genişletme (Denklem 6.15, 6.16); §6.5.1–6.5.3 havuzlama, kaymaya tolerans, örtüşme ve küresel havuzlama; §7.4.5.1 ResNeXt ve gruplu evrişim; §7.5.1 derinlik ayrık evrişim (Denklem 7.6) ve MobileNet; §13.1.1 aritmetik yoğunluk ve çatı çizgisi.

Kaynak 3:  — Konu 1: PyTorch belgesi — `torch.nn.Conv2d` (çıkış boyu formülü, `padding_mode`, `padding="same"`), `torch.nn.functional.conv2d`, `torch.utils.flop_counter.FlopCounterMode`.

Kaynak 4: [MobileNetV2: Inverted Residuals and Linear Bottlenecks (Sandler vd., 2018)](https://arxiv.org/abs/1801.04381) — Konu 2: §3.1 derinlik ayrık evrişim, Denklem (1) maliyet *h*ᵢ*w*ᵢ*d*ᵢ(*k*² + *d*ⱼ) ve dipnot 1'deki kesin kazanç çarpanı *k*²*d*ⱼ/(*k*² + *d*ⱼ).

Kaynak 5: [PyTorch belgesi: torch.nn.Conv2d](https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) — Konu 2: çıkış boyu formülü, `groups` ve ağırlık şekli (*C*ₒᵤₜ, *C*ᵢₙ/*g*, *k*, *k*). Ayrıca `torch.nn.MaxPool2d` ve `FlopCounterMode` (`torch.utils.flop_counter`) belgeleri.

Kaynak 6: [Zhang, Lipton, Li, Smola — Dive into Deep Learning](https://d2l.ai) — Konu 3: (PDF sürümü). §6.2 Convolutions for Images, denklem 6.8 (sıfır tabanlı çapraz korelasyon `Y = X⋆ K`) ve Şekil 6.7 (bu dersin elle örneğinin girdisi ve çekirdeği); §6.2.3 Convolution as Matrix Multiplication, Şekil 6.8 (im2col); §6.2 alıştırması "Backward pass of a convolution" (∂ℓ/∂*K* ve ∂ℓ/∂*X* türetmesi ve sonlu farkla denetim); §6.5.1 Maximum Pooling and Average Pooling; §32.10 Transposed Convolution, §32.10.3 Connection to Matrix Transposition (ileri ve geri geçişin *W* ve *W*ᵀ ile yer değiştirmesi).

Kaynak 7: [PyTorch belgesi: `torch.nn.Conv2d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) — Konu 3: çıkış boyu formülü ve ağırlık şekli `(C_out, C_in/groups, k_h, k_w)`; [`torch.nn.functional.conv2d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.conv2d.html); [`torch.nn.MaxPool2d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html). `conv_transpose2d`'nin çıkış boyu, eşitlikte `max_pool2d` ve `amax` davranışı ve saklanan tensörler bu derste kodla ölçüldü (PyTorch 2.15.0).

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
