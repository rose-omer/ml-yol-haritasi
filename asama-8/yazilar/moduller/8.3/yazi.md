# Derin Öğrenme 8.3 — ONNX, TensorRT ve OpenVINO: ONNX, ONNX Runtime, TensorRT, eklenti, OpenVINO ve torch.export

Derin Öğrenme Türkçe · Aşama 8 · Ders 8.3 · Okuma süresi: yaklaşık 299 dk

**Bu dersin sonunda:**

- Bir ONNX dosyasını ModelProto, GraphProto, düğüm ve başlatıcı olarak elle kurar ve okur, ResNet-50 ve YOLO11n'i dinamik batch ile dışa aktarır, grafiği onnx-graphsurgeon ile değiştirir, PyTorch ile sayısal karşılaştırmayı mutlak ve göreli toleransla yaparsın.
- InferenceSession'ın yaşam döngüsünü yönetir, üç grafik eniyileme düzeyinin düğüm sayısına etkisini ölçer, yürütme sağlayıcılarının bölümlemesini profil günlüğünden okur, IOBinding ve iş parçacığı ayarlarını yorumlar, quantize\_static ile nicemlersin.
- Bir ONNX modelini TensorRT Python API'siyle motora (.plan) derler, evrişim ve BatchNorm katlamasını elle türetir, motorun katman bilgisinden füzyonu okur, motoru çalıştırıp PyTorch ile karşılaştırır, gecikme, GPU hesap süresi ve verimi ayrı ölçersin.
- TensorRT 11'de örtük nicemlemenin kalktığını ve Q/DQ düğümlerinin aldığını gösterir, ModelOpt ile INT8 ve FP8 Q/DQ ekler, Polygraphy ile hassas katmanı bulup FP16'da tutar, doğruluk, gecikme ve bellek bedelini ölçersin.
- Eklentinin ne zaman gerektiğini söyler, anchor-free kutu çözmeyi elle türetir, aynı işlemi IPluginV3 ve tensorrt.plugin ile yazar, CuPy çekirdeğini eklentiye bağlar, eklentili ve eklentisiz motoru karşılaştırırsın.
- YOLO11n'i OpenVINO IR'ye çevirir, nncf.quantize ile nicemler, LATENCY ve THROUGHPUT modlarını Little yasasıyla açıklar, OpenVINO ile TensorRT'yi adil karşılaştırırsın.
- torch.export ile ExportedProgram yakalar, dinamik batch bildirir, AOTInductor ile .pt2 ve ExecuTorch ile .pte üretir, "hangi yol ne zaman" tablosunu yazarsın.
- YOLO11n için FP32, FP16 ve INT8 TensorRT planlarını kurar, gecikme p50 ve p95, verim, bellek, plan boyutu ve mAP'i ölçüp sonucu nedenleriyle raporlarsın.
- Her konunun kodunu çalıştırır, ölçtüğün değeri PyTorch çıktısıyla karşılaştırırsın.

## Bu derste

- Konu 1: ONNX dışa aktarma ve hesap grafı
- Konu 2: ONNX Runtime ve yürütme sağlayıcıları
- Konu 3: TensorRT motoru: derleme ve katman füzyonu
- Konu 4: TensorRT'de hassasiyet ve INT8/FP8 kalibrasyonu
- Konu 5: TensorRT eklentisi yazmak
- Konu 6: OpenVINO ve NNCF
- Konu 7: torch.export, AOTInductor ve ExecuTorch
- Konu 8: Proje: YOLO'yu TensorRT ile FP16 ve INT8 derlemek

## Konu 1: ONNX dışa aktarma ve hesap grafı

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0006).** afin nicemlemede *q* ile *x̂* arasındaki bağıntı nedir?

**Soru 2 (Ders 0004).** CUDA Graph neden yakalama sırasındaki şekilleri sabit ister?

**Soru 3 (Ders 0011).** öğretmenden öğrenciye aktarılan şey ağırlık mı, çıktı dağılımı mı? Bu ders için sonucu ne?

### Neden gerekli

Eğittiğin PyTorch modeli bir Python programıdır. Üretimde Python yoktur, ya da başka bir çalışma zamanı vardır: ONNX Runtime (Ders 0013), TensorRT (Ders 0014), OpenVINO (Ders 0017). Hepsinin ortak girdisi aynı şeydir: araçtan bağımsız bir **hesap grafı**. ONNX bu grafın dosya biçimidir.

Dışa aktarma bir dönüştürme değildir; *yakalama* işlemidir. PyTorch kodunu çalıştırır, hangi işlemlerin yapıldığını kaydeder. Üç şey ters gidebilir:

- **Kırılma:** yakalayıcı kodu izleyemez (veri bağımlı `if`) ya da operatörün ONNX karşılığı yoktur. Hata verir; en ucuz durum budur.
- **Sessiz sabitleme:** eski iz sürme yolu, örnek girdide gördüğü dalı ya da `.item()` değerini grafiğe sabit olarak gömer. Dosya geçerlidir, `onnx.checker` geçer, yanlış sonuç verir. Bölüm 3'te ölçeriz.
- **Sürüm uyuşmazlığı:** aynı operatör adı farklı opset sürümünde farklı anlama gelebilir. Bölüm 2'de `Softmax`'ı iki sürümde çalıştırıp farkı ölçeriz.

İkinci neden maliyettir. Dinamik batch, tek dosya ile hem 1 hem 32 örnek yürütmeyi sağlar; ama her dinamik eksen, derleyicinin (Ders 0014) bilmediği bir boyuttur. Hangi ekseni dinamik bırakacağın bir tasarım kararıdır. Üçüncü neden NMS gibi veri bağımlı çıktı boyutlu adımların grafiğe girip girmeyeceğidir; karar çıkarım hattının geri kalanını belirler.

### Sezgi

ONNX dosyası bir **protobuf** iletisidir. En üstte `ModelProto` durur: IR sürümü, opset listesi, üretici adı ve tek bir `GraphProto`. Graf; girdi ve çıktı bildirimleri, **başlatıcılar** (initializer: ağırlık gibi sabit tensörler), **düğümler** (operatör çağrıları) ve isteğe bağlı **değer bilgisi** (`value_info`: ara tensörlerin tür ve şekli) taşır. Düğümler tensör *adlarıyla* birbirine bağlanır; adın üreticisi tek, tüketicisi çok olabilir. Dosyada döngü yoktur; düğümler topolojik sırada dizilir.

![ModelProto, GraphProto ve düğümlerin yapısı](gorsel/k1-sek-01.png)

*Şekil 1. Bölüm 1'de elle kurduğumuz 2-2-1 ağın `ModelProto` yapısı. Dört başlatıcı, beş düğüm, dört ara değer bilgisi. Sayılar kodun çıktısıyla aynıdır (düğüm=5, initializer=4, şekil çıkarımı sonrası value\_info=4).*

İkinci sezgi: dışa aktarıcı bir *çevirmen* değil, bir *kayıtçıdır*. Modeli örnek girdiyle çalıştırır ve gördüklerini yazar. Ne gördüğü yakalama yöntemine bağlıdır. Şekil 2 iki yolu yan yana koyar.

![Dynamo tabanlı ve eski TorchScript tabanlı dışa aktarma hatları](gorsel/k1-sek-02.png)

*Şekil 2. İki dışa aktarma hattı. Üst: `torch.export` sembolik şekil taşır ve veri bağımlı denetim akışında hata verir. Alt: iz sürme tek bir koşuyu kaydeder. Bölüm 3'te iki hattın aynı modelde nasıl ayrıştığı ölçülür.*

### Matematik: adım adım

**Gösterim.** *N*: batch boyutu (grafikte sembolik ad). *θ*: başlatıcıların (initializer) kümesi. *u* = 2⁻²⁴ ≈ 5,96×10⁻⁸: FP32 birim yuvarlama hatası. *s*: adım (stride), *p*: dolgu, *d*: genişleme, *k*: çekirdek boyu. Kaynaklar: ONNX belgesi (`https://onnx.ai/onnx/intro/concepts.html`, operatör sayfaları `https://onnx.ai/onnx/operators/`) ve ONNX Runtime belgesi; sürüm numaraları kurulu paketlerden okundu (onnx 1.23.2, onnxruntime-gpu 1.32.0, torch 2.15.0+cu132, onnx-graphsurgeon 0.6.1). Bu belgelerin metni `kaynaklar/metin/` altında yok; aşağıdaki "belge der ki" olarak verilen her tanım için sayfa adresi yukarıdadır, sayılar ise bu makinede ölçülmüştür.

#### 1. Graf bir işlevdir

Bir `GraphProto`, adlı tensörler üzerinde tanımlı yönlü ve döngüsüz bir çizgedir (DAG). Düğüm *k*, *m*ₖ girdi adı `a_(k,1), …, a_(k,m_k)` ve *r*ₖ çıktı adı alır; *f*ₖ onun operatörüdür (`op_type` ve sürümü ile belirlenir). Bir *ortam* `ℰ`, ad → tensör eşlemesidir. Değerlendirme:

![Türetme kartı: 1. Graf bir işlevdir](gorsel/k1-tur-01.png)

*Türetme kartı: Graf bir işlevdir (adımlar numaralı).*

Adım 2'nin geçerli olması için iki koşul gerekir: (i) `a_(k,j)` adı daha önce tanımlı olmalı (başlatıcı, girdi ya da önceki bir düğümün çıktısı); (ii) her ad en çok bir kez üretilmeli (tek atama). Bunlar `onnx.checker`'ın denetlediği koşullardır. Koşul (i) bozulursa kod hata verir: Bölüm 1 çıktısında `input 'z' of node ... is not output of any previous nodes`. Topolojik sıra bulunamadığı için "sırayla" tanımsızdır. Sonuç: model, *θ* ile parametrelenmiş bir işlev `F_θ: X → Y`'dir. Dışa aktarmanın doğruluğu, `F_θ`'nın PyTorch işlevine *her girdide* eşit olmasıdır; biz yalnız örnek girdilerde deneyebiliriz. Bu yüzden Bölüm 3'teki sessiz hata tehlikelidir: örnek girdide eşit, başka girdide farklıdır.

#### 2. Şekil çıkarımı: kural, sembol, sayı

Şekil çıkarımı (`onnx.shape_inference.infer_shapes`) her düğüm için çıktı şeklini girdi şekillerinden hesaplayan bir kuraldır. İki örnek:

**MatMul.** (*N*, 2)×(2, 2) → (*N*, 2): iç boyutlar eşleşmeli (2 = 2), dış boyutlar kalır. *N* bir sembol olarak geçer; kural onu hiç sayıya çevirmez. Bölüm 1 çıktısı bunu gösterir: `m1: FLOAT ['N', 2]`.

**Evrişim ve havuzlama.** Bir boyutta uzunluk *H*, dolgu *p* (iki yana), çekirdek *k*, genişleme *d*, adım *s* olsun. Çekirdeğin *i*. konumu (*i* = 0, 1, …) girdide *is*'ten *is* + *d*(*k* − 1)'e uzanır. Dolgulu girdinin son indeksi *H* + 2*p* − 1. Konum geçerlidir ancak ve ancak

![Formül: is + d(k-1) \le H + 2p - 1 \;\Longleftrightarrow\; i \le \frac{H + 2p - d(k-1) - 1}{s}.](gorsel/k1-form-01.png)

*i* tamsayıdır ve 0'dan başlar; geçerli konum sayısı

![Formül: H_{out} = \left\lfloor \frac{H + 2p - d(k-1) - 1}{s} \right\rfloor + 1 .](gorsel/k1-form-02.png)

ResNet-50'nin ilk evrişimi: *H* = 224, *k* = 7, *s* = 2, *p* = 3, *d* = 1: ⌊(224 + 6 − 6 − 1)/2⌋ + 1 = ⌊111,5⌋ + 1 = 112. Ardından 3×3 havuzlama, *s* = 2, *p* = 1: ⌊(112 + 2 − 2 − 1)/2⌋ + 1 = ⌊55,5⌋ + 1 = 56. Kod aynı şekilleri çıkarır: `['batch', 64, 112, 112]` ve `['batch', 64, 56, 56]`. Yani *H* ve *W* *sayı* olarak grafta durur; yalnız batch sembol kalmıştır. Bu bilginin bir sonucu var: girdiyi 256×256 yaparsan ONNX Runtime `Expected: 224` hatası verir (kod çıktısı). Dinamik boyut bir *seçimdir*; seçmediğin eksen sabittir.

#### 3. Opset sürümlemesi ve operatör çözümü

Bir model, her alan (domain) için tek bir `opset_import` sürümü bildirir (ör. `("", 17)`; boş alan = `ai.onnx`). Her operatörün şeması, tanımının değiştiği sürümlerde yeni bir `since_version` ile yeniden yazılır. Model sürümü *V* ise düğüm için şema, *S*ₒₚ o operatörün `since_version` kümesi olmak üzere

![Formül: v^* = \max\{\, v \in S_{op} : v \le V \,\}](gorsel/k1-form-03.png)

sürümünden alınır (belge: ONNX sürümleme ilkesi). Kurulu paketten ölçülen kümeler (Bölüm 2 çıktısı): `S_(Softmax) = {1, 11, 13}`, `S_(Conv) = {1, 11, 22}`, `S_(Resize) = {10, 11, 13, 18, 19}`, `S_(NonMaxSuppression) = {10, 11}`. Örnek: *V* = 12 için Softmax şeması 11'dir; *V* = 13 için 13'tür.

**Softmax-11 ile Softmax-13 neden farklı?** Şema `axis` varsayılanını 1 (sürüm 11) ve −1 (sürüm 13) olarak verir (kod çıktısı). Sürüm 11 girdiyi *axis* ekseninden 2 boyutlu matrise düzleştirir: \(a = \prod\_{i

satır üzerinde alınır. Sürüm 13 yalnız *axis* ekseni boyunca alır. (1, 2, 3) girdide:

- Sürüm 11, *axis* = 1: *a* = 1, *b* = 2·3 = 6. Tek satır, 6 eleman. Girdi tümüyle sıfırsa her eleman 1/6.
- Sürüm 13, *axis* = −1: 3 elemanlı 2 satır. Her eleman 1/3.

Aynı girdi [[1, 2, 3], [1, 2, 3]] için: *e*¹ + *e*² + *e*³ = 2,71828 + 7,38906 + 20,08554 = 30,19288. Sürüm 13: (0,0900; 0,2447; 0,6652). Sürüm 11: toplam iki katı (60,38576): (0,0450; 0,1224; 0,3326). Kodun çıktısı bu sayılarla aynıdır; sürüm 11'de tüm elemanların toplamı 1, sürüm 13'te 2'dir. PyTorch `softmax(dim=-1)` yalnız sürüm 13 ile eşit çıkar. Sonuç: `opset_version`'ı düşürmek, operatörün anlamını değiştirebilir; dışa aktarıcı bunu sembolik fonksiyonuyla telafi eder (ya da telafi etmeyi unutursa sessizce yanlış olur).

#### 4. Sabit katlama ve BatchNorm katlama

**Sabit katlama.** Bir düğümün bütün girdileri sabitse (başlatıcı ya da başka sabit düğümün çıktısı), çıktısı *θ*'ya bağlı bir sabittir. Dışa aktarmada hesaplanıp başlatıcıya yazılabilir; düğüm silinir. Örnek: *y* = *x*⊙(*a*⊙*b* + *c*), *a* = (1, 2), *b* = (3, 4), *c* = 0,5. *a*⊙*b* = (3, 8), +*c* = (3,5; 8,5). Katlamadan sonra grafta tek `Mul` ve tek başlatıcı kalır. Kod, `optimize=False` için `['Mul', 'Constant', 'Add', 'Mul']`, `optimize=True` için `['Mul']` verir; sonuç iki durumda aynı. Gereksiz düğüm silme de aynı fikirdir: çıktıya hiç ulaşmayan düğüm (ölü kod) ya da girdisini aynen geçiren düğüm (`Identity`) çıkarılır; sonuç değişmez. Bölüm 8'deki `cleanup()` çağrısı graphsurgeon'da bunu yapar: tüketicisi kalmayan düğümleri siler.

**BatchNorm'u evrişime katlamak.** Çıkarım kipinde BatchNorm, kanal başına afin bir dönüşümdür. Evrişim çıktısı *z* = *W*\**x* + *b* olsun; *μ*, *σ*² çalışan ortalama ve varyans, *γ*, *β* öğrenilen ölçek ve kaydırma, *ε* küçük sabit:

![Formül: y = \gamma \frac{z - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta = \underbrace{\frac{\gamma}{\sqrt{\sigma^2+\varepsilon}}}_{g}\,(W * x) + \underbrace{g\,(b - \mu) + \beta}_{b'} .](gorsel/k1-form-04.png)

Evrişim doğrusal olduğundan *g* (*W*\**x*) = (*gW*)\**x*. Yeni ağırlık *W*′ = *gW* (her çıktı kanalı kendi *g* ile ölçeklenir) ve yeni bias *b*′ olur. Tek `Conv` yeter. ResNet-50'de evrişimler biassızdır (*b* = 0), yani *b*′ = *β* − *gμ*. Ölçüm: iki dışa aktarılan grafikte de `BatchNormalization` düğümü 0'dır ve 53 `Conv` vardır. Sayım denetimi: 1 ilk evrişim + 16 blok × 3 + 4 aşağı örnekleme = 53; `Relu` 1 + 16·3 = 49; artık toplama 16. Toplam düğüm: 53 + 49 + 16+ `MaxPool` + (ortalama havuzlama) + (düzleştirme) + `Gemm` = 122 (dynamo ve eski yol aynı). Başlatıcı sayısı eski yolda 53 ağırlık +53 bias +2 (fc) = 108 ve ölçüm 108'dir; dynamo yolu iki ek sabit (`ReduceMean` ekseni ve `Reshape` şekli) taşır: 110.

#### 5. Sayısal karşılaştırma: mutlak ve göreli tolerans

İki çıktı *a* (ONNX) ve *b* (PyTorch) için NumPy'nin `allclose` koşulu

![Formül: |a_i - b_i| \le \mathrm{atol} + \mathrm{rtol}\,|b_i| \quad \forall i .](gorsel/k1-form-05.png)

Yalnız göreli hata |*a* − *b*|/|*b*| kullanırsan, *b*ᵢ → 0 iken oran sınırsız büyür; küçük bir mutlak fark bile "büyük hata" gibi görünür. Ölçüm bunu gösterir: eski yol, batch 8 için en büyük göreli hata 2,6×10⁻² iken en büyük mutlak fark 4,3×10⁻⁶ ve |*b*|ₘₐₓ = 8,33. Mutlak hatayı logit ölçeğine bölersek 5,2×10⁻⁷ olur: yaklaşık 9*u*. Bu yüzden tolerans iki terimlidir; `atol` sıfıra yakın değerleri, `rtol` büyük değerleri yönetir.

**Beklenen büyüklük.** FP32'de *n* terimli bir iç çarpımın hatası, standart sınırla |*ŝ* − *s*| ≤ *γ*ₙ Σᵢ |*w*ᵢ*x*ᵢ|, *γ*ₙ = *nu*/(1 − *nu*). ResNet-50'nin en geniş evrişimi 3×3×512 girdili: *n* = 4608. *γ*ₙ ≈ 4608·5,96×10⁻⁸ = 2,75×10⁻⁴. Bu en kötü durum sınırıdır; hatalar çoğunlukla birbirini götürür, ölçülen en büyük mutlak fark ∼ 3×10⁻⁶ (logit ∼ 8). Sınır geçerli, ölçüm sınırın çok altında. İki hesap sırası (PyTorch oneDNN, ONNX Runtime MLAS) aynı sayıyı vermez; vermesini beklemek hatadır. Tolerans seçimi: `rtol=1e-3`, `atol=1e-4`, ve sınıflandırma için `argmax` eşitliği.

#### 6. Harici veri ve 2 GiB

Protobuf iletisinin serileştirilmiş boyutu 2 GiB (2³¹ = 2 147 483 648 bayt) ile sınırlıdır. ResNet-50'nin ağırlığı 25 557 032×4 = 102 228 128 bayt; sınırın %4,8'i. 7 milyar parametreli FP16 model 7×10⁹×2 = 14×10⁹ bayt; sınırın 6,5 katı. Çözüm: büyük tensörün verisini ayrı bir dosyaya yazıp `.onnx`'te yalnız (dosya adı, ofset, uzunluk) tutmak. Ölçüm: aynı ResNet-50 için `.onnx` 237,9 KiB, `.data` 97,4 MiB; ONNX Runtime çıktısı gömülü sürümle *birebir* aynı. Kural: `.onnx` dosyasını taşırken `.data` dosyasını yanında götür; adı `.onnx` içine yazılmıştır.

#### 7. NMS: tanım, çıktı boyutu, karar

İki kutunun IoU'su IoU(*A*, *B*) = |*A* ∩ *B*|/(|*A*| + |*B*| − |*A* ∩ *B*|). Açgözlü NMS: kutuları skora göre sırala; en yüksek skorluyu tut; ona IoU'su eşikten *büyük* olanları at; kalanlarla tekrarla. ONNX `NonMaxSuppression` bunu sınıf başına yapar ve çıktı olarak [num, 3] tamsayı matrisi (batch, sınıf, kutu indeksi) verir. Satır sayısı *veriye* bağlıdır, en çok `N_(batch)·C·M` (*M*: sınıf başına en çok kutu). Bu, grafiğin ilk veri bağımlı çıktı boyutudur; derleyiciler için sorunludur (Ders 0014).

**Karar ölçütü.** NMS'i grafiğe al: çalışma zamanı tek çağrı ile bitirsin, dil ve platform fark etmesin istiyorsan. Dışarıda bırak: hedef çalışma zamanı ya da derleyici veri bağımlı çıktıyı hızlı işleyemiyorsa (Ders 0014'te bunun derleyiciye etkisine bakarız), ya da skor eşiği, sınıf sayısı gibi ayarları uygulama tarafında değiştirmek istiyorsan. Bu derste ikisini de yapıp aynı kümeyi verdiklerini doğrularız (Bölüm 7).

### Elle örnek

Bütün dersi tek bir küçük ağla izleyelim: *h* = ReLU(*xW*₁ + *b*₁), *y* = *hW*₂ + *b*₂. Satır vektörü kullanıyoruz (ONNX `MatMul` *x* solda). Ağırlıklar:

![Formül: W_1 = \begin{pmatrix}1 & -1\\ 0{,}5 & 2\end{pmatrix},\quad b_1 = (0,\ -1),\quad W_2 = \begin{pmatrix}2\\ -1\end{pmatrix},\quad b_2 = (0{,}5).](gorsel/k1-form-06.png)

#### Adım 1: ileri geçiş, *x* = (1, 2)

- `MatMul`: *m*₁ = *xW*₁ = (1·1 + 2·0,5, 1·(−1) + 2·2) = (2, 3).
- `Add`: *h*ₒₙ = *m*₁ + *b*₁ = (2, 3 − 1) = (2, 2).
- `Relu`: *h* = (2, 2) (ikisi de pozitif).
- `MatMul`: *m*₂ = *hW*₂ = 2·2 + 2·(−1) = 2.
- `Add`: *y* = 2 + 0,5 = 2,5.

#### Adım 2: *x* = (3, 1)

- *m*₁ = (3 + 0,5, −3 + 2) = (3,5, −1); *h*ₒₙ = (3,5, −2).
- `Relu`: *h* = (3,5, 0). İkinci bileşen sıfırlandı; bu örnekte Relu devrede.
- *m*₂ = 3,5·2 + 0 = 7; *y* = 7,5.

Kod çıktısı: `h_on = [[2.0, 2.0], [3.5, -2.0]]`, `relu = [[2.0, 2.0], [3.5, 0.0]]`, `y = [2.5, 7.5]`. Elle kurulan `ModelProto`, ONNX Runtime ve dynamo ile dışa aktarılan model üçü de [2,5; 7,5] verir.

#### Adım 3: yapıyı say

Elle model: 5 düğüm (`MatMul, Add, Relu, MatMul, Add`), 4 başlatıcı, 4 ara tensör (`m1, h_on, h, m2`); şekil çıkarımı bu dördünü `value_info`'ya yazar. Dynamo ile aynı ağ: `['Gemm', 'Relu', 'Gemm']` üç düğüm. `Gemm` *αAB*ᵀ + *βC* hesaplar (`transB=1`): PyTorch'un `Linear` ağırlığı (çıkış, girdi) düzeninde olduğundan *W*ᵀ gerekmez; `MatMul+Add` ikilisi tek düğüme iner. Başlatıcı adları PyTorch'taki gibi (`0.weight` [2, 2], `2.weight` [1, 2]).

#### Adım 4: düğüm silmek

Relu'yu atlarsak (*h* = *h*ₒₙ): *x* = (1, 2) için *y* = 2·2 − 1·2 + 0,5 = 2,5 (değişmez, çünkü Relu devrede değildi). *x* = (3, 1) için *y* = 3,5·2 + (−2)(−1) + 0,5 = 9,5. Kod, `graphsurgeon` ile Relu silindikten sonra `[2.5, 9.5]` verir.

#### Adım 5: NMS'in elle sınaması

*A* = (0, 0, 2, 2), *B* = (1, 1, 3, 3), *C* = (0, 0, 2, 1) (köşe biçimi *x*₁, *y*₁, *x*₂, *y*₂); skorlar 0,9; 0,8; 0,7; eşik 0,45.

- |*A*| = 4, |*B*| = 4, |*C*| = 2.
- *A* ∩ *B* = (1, 1, 2, 2): alan 1. IoU(*A*, *B*) = 1/(4 + 4 − 1) = 1/7 = 0,1429 < 0,45: *B* kalır.
- *A* ∩ *C* = *C*: alan 2. IoU(*A*, *C*) = 2/(4 + 2 − 2) = 0,5 > 0,45: *C* atılır.
- Tutulanlar: *A*, *B*, yani indeks [0, 1].

Kod: `IoU matrisi (satır 0): [1.0, 0.1428571492433548, 0.5]` ve `nms ... tutar: [0, 1]`. Elle sonuçla aynı.

### Kod: dışa aktar, denetle, karşılaştır, değiştir

Dosya: `asama-8/kod/0012_onnx_disa_aktarma.py`. Çalıştırma: `asama-8\.venv-gpu\Scripts\python.exe -X utf8 asama-8\kod\0012_onnx_disa_aktarma.py`. Yalnız CPU (dışa aktarma ve ONNX Runtime CPU); GPU kullanılmaz, bu yüzden `gpu_calistir.py` gerekmedi. Tek çalıştırma yaklaşık 30 saniye. Tohum sabit (`torch.manual_seed(0)`). `-X utf8` bayrağı Windows'ta `torch.onnx`'in ilerleme satırlarındaki simgeler için gerekir; bayraksız `UnicodeEncodeError` alırsın. `onnx-graphsurgeon` 0.6.1 bu derste `pip install` ile eklendi. ResNet-50 ağırlığı torchvision önbelleğindeki IMAGENET1K ağırlığıdır; YOLO11n ağırlığı `asama-5/agirlik/ultralytics/yolo11n.pt`; görüntü `coco128`'in ilk resmidir (`000000000009.jpg`, 640×640'a yeniden boyutlandırıldı; letterbox yok).

**Netron.** Bu derste tarayıcı ve yerel sunucu kullanılmadığından Netron çalıştırılmadı. Eşdeğeri: işlem türü dağılımı (Şekil 3), `value_info` dökümü ve düğüm listeleri. Gerçek çalışmada `pip install netron` ve `netron model.onnx` ile aynı grafı görsel olarak gezersin; düğüme tıklayınca `op_type`, sürüm, öznitelikler ve başlatıcı şekilleri yan panelde çıkar.

#### Bölüm 1: elle `ModelProto`, checker ve şekil çıkarımı

```
girdi = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 2])
cikis = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 1])
dugumler = [
    helper.make_node("MatMul", ["x", "W1"], ["m1"], name="matmul1"),
    helper.make_node("Add", ["m1", "b1"], ["h_on"], name="add1"),
    helper.make_node("Relu", ["h_on"], ["h"], name="relu1"),
    helper.make_node("MatMul", ["h", "W2"], ["m2"], name="matmul2"),
    helper.make_node("Add", ["m2", "b2"], ["y"], name="add2"),
]
graf = helper.make_graph(
    dugumler, "kucuk_ag", [girdi], [cikis],
    initializer=[numpy_helper.from_array(W1, "W1"), numpy_helper.from_array(b1, "b1"),
                 numpy_helper.from_array(W2, "W2"), numpy_helper.from_array(b2, "b2")])
elle = helper.make_model(graf, opset_imports=[helper.make_opsetid("", 17)], producer_name="ders0012")
elle.ir_version = 9
checker.check_model(elle)
print("checker: tamam")
print(f"ModelProto: ir_version={elle.ir_version}, opset={[(o.domain or 'ai.onnx', o.version) for o in elle.opset_import]}, "
      f"üretici={elle.producer_name!r}")
print(f"GraphProto: düğüm={len(elle.graph.node)}, initializer={len(elle.graph.initializer)}, "
      f"girdi={[i.name for i in elle.graph.input]}, çıktı={[o.name for o in elle.graph.output]}, "
      f"value_info(önce)={len(elle.graph.value_info)}")
cikarim = shape_inference.infer_shapes(elle, strict_mode=True)
print("value_info(şekil çıkarımı sonrası):")
for vi in cikarim.graph.value_info:
    d = [(x.dim_param or x.dim_value) for x in vi.type.tensor_type.shape.dim]
    print(f"  {vi.name}: {TensorProto.DataType.Name(vi.type.tensor_type.elem_type)} {d}")
elle_yol = g("kucuk_elle.onnx")
onnx.save(elle, elle_yol)
```

Bu bölüm elle örneğin kod karşılığıdır. `helper.make_*` işlevleri protobuf alanlarını doldurur; `check_model` Bölüm 1'deki iki koşulu denetler; `infer_shapes(strict_mode=True)` `value_info`'yu doldurur ve tutarsızlıkta hata verir (aşağıda bildirilen çıktı `int64`, çıkarılan `float` iken verdiği hata görülür).

```
=== 1. Elle örnek: 2-2-1 ağı elle ModelProto ===
h_on = [[2.0, 2.0], [3.5, -2.0]]  relu = [[2.0, 2.0], [3.5, 0.0]]  y = [2.5, 7.5]
checker: tamam
ModelProto: ir_version=9, opset=[('ai.onnx', 17)], üretici='ders0012'
GraphProto: düğüm=5, initializer=4, girdi=['x'], çıktı=['y'], value_info(önce)=0
value_info(şekil çıkarımı sonrası):
  m1: FLOAT ['N', 2]
  h_on: FLOAT ['N', 2]
  h: FLOAT ['N', 2]
  m2: FLOAT ['N', 1]
ORT çıktısı: [2.5, 7.5] | elle hesap: [2.5, 7.5] | eşit: True
dynamo ile aynı ağ: opset [20] düğümler: ['Gemm', 'Relu', 'Gemm'] initializer: [('0.weight', [2, 2]), ('0.bias', [2]), ('2.weight', [1, 2]), ('2.bias', [1])]
dynamo modeli ORT: [2.5, 7.5] | elle hesap ile eşit: True
checker (tanımsız girdi): ValidationError | Nodes in a graph must be topologically sorted, however input 'z' of node:  name:  OpType: Add  is not output of any previous nodes.
şekil çıkarımı (bildirilen çıktı int64, çıkarılan float): InferenceError | [ShapeInferenceError] Inference error(s): (op_type:Relu): [TypeInferenceError] Inferred elem type differs from existing elem type: (1) vs (7) 
```

#### Bölüm 2: operatör sürümlemesi

```
sonuc = {}
for v in (11, 13):
    m = helper.make_model(helper.make_graph(
        [helper.make_node("Softmax", ["a"], ["b"])], "sm",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 2, 3])],
        [helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 2, 3])]),
        opset_imports=[helper.make_opsetid("", v)])
    m.ir_version = 9
    yol = g(f"softmax{v}.onnx")
    onnx.save(m, yol)
    sonuc[v] = oturum(yol).run(None, {"a": xs})[0]
```

Aynı `Softmax` düğümü iki opset ile kaydedilir; yalnız `opset_imports` değişir.

```
=== 2. Operatör sürümlemesi ===
onnx 1.23.2 | bu sürümün en yüksek ai.onnx opset'i: 28 | IR sürümü: 14
Softmax: tanım sürümleri (since_version) = [1, 11, 13]
Conv: tanım sürümleri (since_version) = [1, 11, 22]
BatchNormalization: tanım sürümleri (since_version) = [1, 6, 7, 9, 14, 15]
Resize: tanım sürümleri (since_version) = [10, 11, 13, 18, 19]
NonMaxSuppression: tanım sürümleri (since_version) = [10, 11]
Gemm: tanım sürümleri (since_version) = [1, 6, 7, 9, 11, 13]
Softmax opset 11: since_version=11, axis varsayılanı=1
Softmax opset 13: since_version=13, axis varsayılanı=-1
opset 11: satır 0 = [0.045, 0.1224, 0.3326], satır 1 = [0.045, 0.1224, 0.3326], toplam = 1.0000
opset 13: satır 0 = [0.09, 0.2447, 0.6652], satır 1 = [0.09, 0.2447, 0.6652], toplam = 2.0000
PyTorch softmax(dim=-1) ile eşit: opset 11: False | opset 13: True
sıfır girdi, opset 11 ilk eleman: 0.166667 (1/6 = 0.166667 ) | opset 13: 0.333333 (1/3 = 0.333333 )
```

#### Bölüm 3: kırılma ve sessiz sabitleme

```
class DalModul(nn.Module):
    def forward(self, x):
        if x.sum() > 0:
            return x * 2
        return x - 1
```

```
xp = torch.tensor([[1.0, 2.0]])
xn = torch.tensor([[-1.0, -2.0]])
try:
    sessiz(torch.onnx.export, DalModul().eval(), (xp,), dynamo=True)
    print("(a) if x.sum() > 0, dynamo: dışa aktarıldı")
except Exception as e:
    print("(a) if x.sum() > 0, dynamo ->", ilk_satir(e))
sessiz(torch.onnx.export, DalModul().eval(), (xp,), g("dal_eski.onnx"), dynamo=False, input_names=["x"], output_names=["y"])
se = oturum(g("dal_eski.onnx"))
```

Dynamo yolu veri bağımlı `if`'te hata verir (`GuardOnDataDependentSymNode`); eski yol sessizce dışa aktarır ve grafiğe yalnız `['Constant', 'Mul']` yazar. *x* = (−1, −2) için ONNX (−2, −4), PyTorch (−2, −3) verir: ikinci dal kayıp. `torch.cond` ile iki dal da `If` düğümüne girer ve iki girdide de PyTorch ile eşit çıkar. Python tarafı son işleme (örneğin kutu çözme ya da NMS'i NumPy ile yazmak) `forward` dışında kalır; dışa aktarma onu hiç yakalamaz, dosyada yoktur ve çalışma zamanı çıktısı ham tensör olur. Bu kırılma değil, bir sözleşme sorunudur: son işlemi grafiğe almak ya da dışarıda tutmak Bölüm 7'deki karardır. `eigvalsh` için dönüştürücü `No ONNX function found` der: desteklenmeyen operatör. Son iki satır `.item()` örneğidir: dynamo yolu doğru, eski yol *x*.max() = 3 değerini grafiğe sabit olarak gömer.

```
=== 3. Dışa aktarmada kırılan durumlar ===
(a) if x.sum() > 0, dynamo -> TorchExportError: <class 'torch.fx.experimental.symbolic_shapes.GuardOnDataDependentSymNode'>: Could not guard on data-dependent expression Eq(u0, 1) (unhinted: Eq(u0, 1)).  (Size-like sym
    eski yol (iz sürme) sessizce aktardı. Düğümler: ['Constant', 'Mul'] | x=[-1,-2]: ORT [[-2.0, -4.0]] PyTorch [[-2.0, -3.0]]
    torch.cond ile: düğümler ['ReduceSum', 'Greater', 'If'] | x=[1,2]: [[2.0, 4.0]] x=[-1,-2]: [[-2.0, -3.0]] PyTorch: [[2.0, 4.0]] [[-2.0, -3.0]]
(b) torch.linalg.eigvalsh -> ConversionError: <class 'torch.onnx._internal.exporter._errors.DispatchError'>: No ONNX function found for <OpOverload(op='aten._linalg_e
(c) x * x.max().item(), dynamo=True: yeni girdi [1,2,5] için ORT [[5.0, 10.0, 25.0]] | PyTorch [[5.0, 10.0, 25.0]]
(c) x * x.max().item(), dynamo=False: yeni girdi [1,2,5] için ORT [[3.0, 6.0, 15.0]] | PyTorch [[5.0, 10.0, 25.0]]
```

#### Bölüm 4: sabit katlama

```
class SabitModul(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("a", torch.tensor([[1.0, 2.0]]))
        self.register_buffer("b", torch.tensor([[3.0, 4.0]]))

    def forward(self, x):
        return x * (self.a * self.b + 0.5)
```

```
for opt in (False, True):
    p = sessiz(torch.onnx.export, SabitModul().eval(), (xs4,), dynamo=True, optimize=opt, input_names=["x"], output_names=["y"])
    mm = p.model_proto
    p.save(g(f"sabit{int(opt)}.onnx"), external_data=False)
```

```
=== 4. Sabit katlama ===
optimize=False: düğümler=['Mul', 'Constant', 'Add', 'Mul'], initializer=[('a', [1.0, 2.0]), ('b', [3.0, 4.0])], sonuç=[[3.5, 8.5], [7.0, 25.5]]
optimize=True: düğümler=['Mul'], initializer=[('add', [3.5, 8.5])], sonuç=[[3.5, 8.5], [7.0, 25.5]]
elle: a*b+0,5 = [3,8]+0,5 = [3,5; 8,5]; x=[2,3] -> [7,0; 25,5]
```

#### Bölüm 5: ResNet-50, iki yol, dinamik batch, PyTorch karşılaştırması

```
batch = torch.export.Dim("batch", min=1, max=64)
t0 = time.perf_counter()
p_rn = sessiz(torch.onnx.export, rn, (gir,), dynamo=True, input_names=["girdi"], output_names=["logit"],
              dynamic_shapes={"x": {0: batch}})
t_dyn = time.perf_counter() - t0
p_rn.save(g("resnet50_dynamo.onnx"), external_data=False)
t0 = time.perf_counter()
sessiz(torch.onnx.export, rn, (gir,), g("resnet50_eski.onnx"), dynamo=False, input_names=["girdi"], output_names=["logit"],
       dynamic_axes={"girdi": {0: "batch"}, "logit": {0: "batch"}}, opset_version=17)
```

Dynamo yolunda `dynamic_shapes={"x": {0: batch}}` anahtarı `forward`'ın *parametre adıdır* (`x`), ONNX girdi adı (`girdi`) değil. Eski yolda `dynamic_axes` anahtarları ONNX girdi/çıktı adlarıdır. İki adlandırmayı karıştırmak sık bir hatadır.

```
with torch.no_grad():
    for ad in ("dynamo", "eski"):
        s = oturum(g(f"resnet50_{ad}.onnx"))
        for B in (1, 3, 8):
            xb = torch.randn(B, 3, 224, 224)
            yt = rn(xb).numpy()
            yo = s.run(None, {"girdi": xb.numpy()})[0]
            mutlak = float(np.abs(yt - yo).max())
            goreli = float((np.abs(yt - yo) / (np.abs(yt) + 1e-6)).max())
            maxl = float(np.abs(yt).max())
            print(f"[{ad}] batch={B}: çıktı {yo.shape} | max|fark|={mutlak:.2e} | max göreli={goreli:.2e} | max|logit|={maxl:.2f} | "
                  f"allclose(rtol=1e-3, atol=1e-4)={bool(np.allclose(yt, yo, rtol=1e-3, atol=1e-4))} | argmax eşit={bool((yt.argmax(1) == yo.argmax(1)).all())}")
# dinamik batch dışındaki boyutu değiştirince
```

```
=== 5. ResNet-50: iki dışa aktarma yolu, dinamik batch ===
ResNet-50: 25,557,032 parametre (FP32 97.5 MiB)
dışa aktarma süresi: dynamo 3.0 sn, eski yol 0.7 sn (tek ölçüm)
[dynamo] checker tamam | dosya 97.6 MiB | opset [20] | ir_version 10 | üretici pytorch 2.15.0+cu132 | düğüm 122 | initializer 110 | girdi girdi ['batch', 3, 224, 224]
[dynamo] op dağılımı: {'Conv': 53, 'Relu': 49, 'Add': 16, 'MaxPool': 1, 'ReduceMean': 1, 'Reshape': 1, 'Gemm': 1}
[dynamo] şekil çıkarımı: value_info 231 -> 231; çıktı şekli ['batch', 1000]
[dynamo] ilk Conv çıktı şekli: ['batch', 64, 112, 112]
[dynamo] ilk MaxPool çıktı şekli: ['batch', 64, 56, 56]
[dynamo] BatchNormalization düğümü: 0
[eski] checker tamam | dosya 97.4 MiB | opset [17] | ir_version 8 | üretici pytorch 2.15.0 | düğüm 122 | initializer 108 | girdi girdi ['batch', 3, 224, 224]
[eski] op dağılımı: {'Conv': 53, 'Relu': 49, 'Add': 16, 'MaxPool': 1, 'GlobalAveragePool': 1, 'Flatten': 1, 'Gemm': 1}
[eski] şekil çıkarımı: value_info 0 -> 121; çıktı şekli ['batch', 1000]
[eski] ilk Conv çıktı şekli: ['batch', 64, 112, 112]
[eski] ilk MaxPool çıktı şekli: ['batch', 64, 56, 56]
[eski] BatchNormalization düğümü: 0
[dynamo] batch=1: çıktı (1, 1000) | max|fark|=2.26e-06 | max göreli=1.29e-03 | max|logit|=7.87 | allclose(rtol=1e-3, atol=1e-4)=True | argmax eşit=True
[dynamo] batch=3: çıktı (3, 1000) | max|fark|=2.62e-06 | max göreli=1.36e-04 | max|logit|=7.87 | allclose(rtol=1e-3, atol=1e-4)=True | argmax eşit=True
[dynamo] batch=8: çıktı (8, 1000) | max|fark|=2.98e-06 | max göreli=8.55e-04 | max|logit|=8.48 | allclose(rtol=1e-3, atol=1e-4)=True | argmax eşit=True
[eski] batch=1: çıktı (1, 1000) | max|fark|=4.77e-06 | max göreli=6.29e-04 | max|logit|=8.11 | allclose(rtol=1e-3, atol=1e-4)=True | argmax eşit=True
[eski] batch=3: çıktı (3, 1000) | max|fark|=5.72e-06 | max göreli=3.95e-04 | max|logit|=8.37 | allclose(rtol=1e-3, atol=1e-4)=True | argmax eşit=True
[eski] batch=8: çıktı (8, 1000) | max|fark|=4.29e-06 | max göreli=2.60e-02 | max|logit|=8.33 | allclose(rtol=1e-3, atol=1e-4)=True | argmax eşit=True
256x256 girdi (yalnız batch dinamik) -> InvalidArgument | [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for input: girdi for the following indices  index: 2 Got: 256 Expected: 224  index: 3 Got: 256 Expected
ORT CPU batch=1: medyan 9.4 ms | örnek başına 9.4 ms (5 ölçüm, 4 iş parçacığı)
ORT CPU batch=4: medyan 35.9 ms | örnek başına 9.0 ms (5 ölçüm, 4 iş parçacığı)
ORT CPU batch=8: medyan 76.7 ms | örnek başına 9.6 ms (5 ölçüm, 4 iş parçacığı)
```

Şekil 3 iki grafın işlem dağılımını, Şekil 4 aynı dosyanın farklı batch ile gecikmesini gösterir.

![ResNet-50 iki dışa aktarma yolunun işlem türü dağılımı](gorsel/k1-sek-03.png)

*Şekil 3. ResNet-50 ONNX grafı, işlem türüne göre düğüm sayısı. Solda dynamo (opset 20), sağda eski TorchScript yolu (opset 17). İkisinde de 122 düğüm ve 53 `Conv` vardır, `BatchNormalization` yoktur (katlanmış). Fark son katmanlarda: dynamo `ReduceMean + Reshape`, eski yol `GlobalAveragePool + Flatten` yazar.*

![ONNX Runtime CPU gecikmesi, batch 1, 4 ve 8](gorsel/k1-sek-04.png)

*Şekil 4. ResNet-50, ONNX Runtime CPU, 4 iş parçacığı, 5 ölçümün medyanı (Bölüm 5 çıktısındaki `medyan` satırları). Çubuk toplam gecikme, çizgi örnek başına. CPU'da örnek başına süre batch ile neredeyse sabittir; dinamik batch burada verim kazandırmaz, yalnız tek dosyayla her batch'i yürütmeyi sağlar. GPU davranışı farklıdır; o ölçüm Ders 0013'te.*

#### Bölüm 6: harici veri

```
onnx.save_model(m, dis_yol, save_as_external_data=True, all_tensors_to_one_file=True,
                location="0012_resnet50_dis.data", size_threshold=1024)
print(f".onnx dosyası: {os.path.getsize(dis_yol) / 1024:.1f} KiB | .data dosyası: {os.path.getsize(g('resnet50_dis.data')) / 2**20:.1f} MiB")
checker.check_model(dis_yol)
```

```
=== 6. Harici veri ve 2 GiB sınırı ===
.onnx dosyası: 237.9 KiB | .data dosyası: 97.4 MiB
harici veriyle ORT çıktısı gömülü sürümle birebir: True
protobuf iletisi sınırı 2 GiB = 2,147,483,648 bayt; ResNet-50 FP32 ağırlığı = 102,228,128 bayt (sınırın %4.8'i); 7 milyar parametre FP16 = 14,000,000,000 bayt = 6.5 kat
```

#### Bölüm 7: YOLO11n, dinamik batch ve NMS kararı

```
# Detect başlığı çapaları "self.shape != shape" ile önbelleğe alır: bu karşılaştırma batch'i sabitler.
# dynamic=True her çağrıda çapaları yeniden kurar (Ultralytics'in kendi dynamic dışa aktarımı da bunu yapar).
yolo.model[-1].dynamic = True
```

Ultralytics'in `Detect` başlığı çapa ızgarasını `self.shape != shape` karşılaştırmasıyla önbelleğe alır. Bu karşılaştırma batch'i de içerir; `torch.export` onu sabit sayıya özelleştirir. Bu satır olmadan dışa aktarma sessizce `batch=2` sabit grafik üretti: ONNX Runtime'a batch 1 verince `Expected: 2` hatası aldık (geliştirme sırasında ölçüldü; bu hata derste ayrı bir çıktı değildir). `dynamic = True` ile her çağrıda çapalar yeniden kurulur ve `batch` sembolik kalır.

```
kes = lambda ad, bas, son: gs.Node(op="Slice", name=ad, inputs=[cik,
        gs.Constant(ad + "_bas", np.array([bas], dtype=np.int64)), gs.Constant(ad + "_son", np.array([son], dtype=np.int64)),
        gs.Constant(ad + "_eks", np.array([1], dtype=np.int64))], outputs=[gs.Variable(ad + "_cikti", dtype=np.float32)])
n_kutu, n_skor = kes("kutu_kes", 0, 4), kes("skor_kes", 4, 84)
n_tr = gs.Node(op="Transpose", name="kutu_devrik", attrs={"perm": [0, 2, 1]}, inputs=[n_kutu.outputs[0]],
               outputs=[gs.Variable("kutular", dtype=np.float32)])
secilen = gs.Variable("secilen", dtype=np.int64, shape=["secilen_sayi", 3])
n_nms = gs.Node(op="NonMaxSuppression", name="nms", attrs={"center_point_box": 1},
                inputs=[n_tr.outputs[0], n_skor.outputs[0],
                        gs.Constant("kps", np.array([KPS], dtype=np.int64)),
                        gs.Constant("iou", np.array([IOU], dtype=np.float32)),
                        gs.Constant("esik", np.array([ESIK], dtype=np.float32))],
                outputs=[secilen])
gy_graf.nodes += [n_kutu, n_skor, n_tr, n_nms]
gy_graf.outputs = [cik, secilen]
gy_graf.cleanup().toposort()
```

`graphsurgeon` ile çıktının üzerine dört düğüm eklenir: iki `Slice` (kutu: kanal 0-3; skor: kanal 4-83), kutular için `Transpose` ((*N*, 84, 8400) → (*N*, 8400, 4)) ve `NonMaxSuppression` (`center_point_box=1`: kutular *x*, *y*, *w*, *h*). YOLO11n'in çıktısı zaten [*N*, 80, 8400] skor tensörünü içerdiğinden NMS'in ikinci girdisi için yeniden düzen gerekmez.

```
=== 7. YOLO11n: dinamik batch ve NMS kararı ===
PyTorch çıktısı: (2, 84, 8400) = (batch, 4 kutu + 80 sınıf, 8400 çapa)
YOLO11n ONNX: 4.3 sn | dosya 10.7 MiB | düğüm 335 | opset [20]
op dağılımı: {'Conv': 88, 'Mul': 79, 'Sigmoid': 78, 'Concat': 22, 'Slice': 18, 'Add': 16, 'Reshape': 12, 'MaxPool': 6, 'Transpose': 4, 'Split': 2, 'MatMul': 2, 'Softmax': 2, 'Resize': 2, 'Sub': 2, 'Unsqueeze': 1, 'Div': 1}
çıktı şekli: ['batch', 84, 8400]
batch=1: (1, 84, 8400) | max|fark|=8.24e-04 | max|değer|=636.7
batch=2: (2, 84, 8400) | max|fark|=9.77e-04 | max|değer|=637.6
görüntü 000000000009.jpg: ORT-PyTorch max|fark| = 1.34e-03
elle NMS örneği: IoU matrisi (satır 0): [1.0, 0.1428571492433548, 0.5] | nms(skor [0,9; 0,8; 0,7], eşik 0,45) tutar: [0, 1]
aday (kutu, sınıf) çifti (skor>0.25): 47 | torchvision batched_nms sonrası: 5
NMS'li graf: düğüm 335 -> 339 | çıktılar: ['cikti', 'secilen']
graf içi NMS: seçilen (5, 3) (batch, sınıf, kutu) | torchvision ile küme eşit: True | yalnız ORT'de 0, yalnız torchvision'da 0
veri bağımlı çıktı boyutu: yalnız rastgele gürültü: seçilen (0, 3), batch sütunu sayımı {}
veri bağımlı çıktı boyutu: gerçek görüntü: seçilen (5, 3), batch sütunu sayımı {0: 5}
veri bağımlı çıktı boyutu: gerçek görüntü + gürültü: seçilen (5, 3), batch sütunu sayımı {0: 5}
görüntüde bulunan sınıflar (indeks: adet): {45: 3, 50: 2}
```

#### Bölüm 8: graphsurgeon ile çıkış değiştirmek

```
logit = gr.outputs[0]
print("önce: çıktılar", [(o.name, o.shape) for o in gr.outputs], "| son düğüm:", logit.inputs[0].op, logit.inputs[0].name)
prob = gs.Variable("olasilik", dtype=np.float32, shape=["batch", 1000])
gr.nodes.append(gs.Node(op="Softmax", name="son_softmax", attrs={"axis": -1}, inputs=[logit], outputs=[prob]))
gr.outputs = [logit, prob]
gr.cleanup().toposort()
```

```
relu = [n for n in ks.nodes if n.op == "Relu"][0]
girdi_t, cikti_t = relu.inputs[0], relu.outputs[0]
for n in ks.nodes:                                   # Relu çıktısını tüketenler artık Relu girdisini tüketsin
    n.inputs = [girdi_t if t is cikti_t else t for t in n.inputs]
relu.outputs.clear()
ks.cleanup().toposort()
```

```
=== 8. graphsurgeon: çıkışı değiştir, düğümü sil ===
önce: çıktılar [('logit', ['batch', 1000])] | son düğüm: Gemm node_linear
sonra: çıktılar ['logit', 'olasilik'] | düğüm 122 -> 123
olasılık toplamı (satır) min/max: 1.000000 / 1.000000 | PyTorch softmax ile max|fark| = 4.77e-07 | argmax eşit: True
Relu silindi: düğümler ['MatMul', 'Add', 'MatMul', 'Add'] | ORT: [2.5, 9.5] | elle (Relu'suz): [2.5, 9.5]

şekiller yazıldı: 0012_op_dagilimi.png, 0012_batch_gecikme.png
```

**Ölçüm dışı not.** Bu derste çalıştırılmayanlar: Netron (tarayıcı yok), GPU yürütme sağlayıcıları (Ders 0013), TensorRT ayrıştırıcı (Ders 0014). ResNet-50 girdisi rastgele gürültüdür; sınıflandırma *doğruluğu* ölçülmedi, yalnız PyTorch ile ONNX çıktısının sayısal eşitliği ölçüldü. YOLO tespiti tek görüntüdür; 5 seçilen kutu ile torchvision'un 5 kutusu aynı kümedir, ama bu bir doğruluk (mAP) ölçümü değildir.

### Sık yapılan hatalar

**Hata 1: Eski yolda checker geçti diye modeli doğru sanmak.** Belirti: dosya geçerli, ONNX Runtime çalışır, ama bazı girdilerde çıktı PyTorch'tan farklı. Neden: iz sürme örnek girdideki dalı ve `.item()` değerini sabitler; `checker` yalnız *biçimi* denetler, anlamı değil. Bölüm 3'te *x* = (−1, −2) için (−2, −4) ile (−2, −3) farkı ve `.item()` örneğinde (3, 6, 15) ile (5, 10, 25) farkı ölçüldü. Düzeltme: dışa aktarılan modeli *birden çok girdi sınıfıyla* (her dal, her uç değer) PyTorch ile karşılaştır; veri bağımlı dalı `torch.cond` ile yaz.

**Hata 2: Dinamik batch ilan edip grafiğin batch'i sabitlemesi.** Belirti: `dynamic_shapes` verdin, ama ONNX Runtime batch 1'de `Expected: 2` der. Neden: model kodu batch'e bağlı Python karşılaştırması yapar (Ultralytics `Detect.shape != shape`); dışa aktarıcı sembolü sayıya özelleştirir. Düzeltme: dışa aktardıktan sonra *girdi şeklini ve her çıktı şeklini* oku (`['batch', 84, 8400]` beklenir), iki farklı batch ile çalıştır. Örnek girdinin batch'i 1 ise 0/1 özelleşmesi de riskli; 2 ile dışa aktar.

**Hata 3: Yalnız göreli hata ile karşılaştırmak.** Belirti: "PyTorch ile fark %2,6" alarmı, oysa logitler 8 civarında ve fark 4×10⁻⁶. Neden: |*a* − *b*|/|*b*|, *b* ≈ 0 iken sınırsız büyür. Düzeltme: |*a* − *b*| ≤ atol + rtol|*b*| kullan; ayrıca görevin metriğini (argmax eşitliği, tespit kümesi) karşılaştır. Yalnız mutlak hata da yetmez: ölçeği bilinmeyen çıktıda anlamsızdır.

**Hata 4: opset\_version'ı "düşük olan en uyumludur" diye düşürmek.** Belirti: eski bir çalışma zamanı için opset 11 seçtin; Softmax gibi operatörlerin `axis` anlamı değişti, çıktı toplamı 1 yerine farklı. Neden: şema max{*v* ∈ *S*ₒₚ: *v* ≤ *V*} kuralıyla seçilir; sürüm 11 Softmax'ı 2 boyutlu düzleştirir. Düzeltme: hedef çalışma zamanının desteklediği *en yüksek* opset'i seç; düşürdüysen her operatörün tanımını karşılaştır ve sonucu PyTorch ile sına (Bölüm 2 çıktısı).

**Hata 5: Harici veri dosyasını yanında götürmemek.** Belirti: `.onnx` küçük (237,9 KiB) ve yüklenirken "dosya bulunamadı". Neden: ağırlıklar `.data` dosyasında; `.onnx` yalnız onun adını tutar. Düzeltme: iki dosyayı birlikte kopyala, adı değiştirme; ya da `size_threshold` ile küçük tensörleri gömülü bırak. 2 GiB'ı aşan modelde `check_model`'e yol (path) ver, yüklenmiş `ModelProto` değil.

**Hata 6: NMS'li ve NMS'siz çıktıyı karıştırmak.** Belirti: aynı model iki sitede farklı çıktı şekli veriyor; kutu sayısı sabit sanılıyor. Neden: ham YOLO çıktısı (*N*, 84, 8400) sabit şekillidir; `NonMaxSuppression` çıktısı (num, 3) ve `num` veriye bağlı (rastgele gürültüde 0, gerçek görüntüde 5). Düzeltme: sözleşmeyi yaz: çıktı ham mı, NMS'li mi; `score_threshold` ve `iou_threshold` grafikte sabit mi. Bu eşikleri değiştirmek isteyen uygulama için NMS'i dışarıda bırak ya da eşikleri girdi yap (opsiyonel girdiler).

**Hata 7: -X utf8 ve çıktı kodlamasını unutmak (Windows).** Belirti: dışa aktarma `UnicodeEncodeError: 'charmap' codec can't encode character` ile durur, oysa model doğru. Neden: `torch.onnx` ilerleme satırlarında Unicode simge basar; stdout yönlendirilince yerel kod sayfası kullanılır. Düzeltme: `python -X utf8` (ya da `PYTHONUTF8=1`).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Girdisi tümüyle sıfır olan (1, 2, 3) şekilli tensöre `Softmax` uygulanıyor, `axis` belirtilmemiş. Opset 11 ve opset 13 için ilk elemanlar sırasıyla nedir?

a) 1/3 ve 1/3

b) 1/3 ve 1/6

c) 1/6 ve 1/3

d) 1/2 ve 1/3

**Soru 2.** `forward` içinde `x * x.max().item()` var. Örnek girdi (1, 2, 3) ile *eski* (`dynamo=False`) yoldan dışa aktarılıyor; sonra (1, 2, 5) verilince ONNX Runtime ne döndürür?

a) (5, 10, 25), PyTorch ile aynı

b) (3, 6, 15), PyTorch (5, 10, 25) verir

c) Hata: `.item()` dışa aktarılamaz

d) (1, 2, 5), çünkü maksimum grafikte değişkendir ve çarpma birim olur

**Soru 3.** 7 milyar parametreli bir model FP16 ağırlıkla ONNX'e yazılacak. Protobuf sınırı 2³¹ bayttır. Ne olur?

a) Sığar: 7×10⁹×2 = 14×10⁹ < 2³¹

b) Sığar, çünkü FP16 yarım bayttır

c) Sığmaz; ağırlıklar bu yüzden her zaman FP8'e çevrilir

d) Sığmaz (sınırın yaklaşık 6,5 katı); ağırlıklar harici veri dosyasına yazılır

**Soru 4.** `np.allclose(a, b, rtol=1e-3, atol=1e-4)` kullanıyorsun. *b* = 0,001, *a* = 0,0012. Sonuç?

a) Yanlış: |*a* − *b*| = 2×10⁻⁴ > 10⁻⁴ + 10⁻³·10⁻³ = 1,01×10⁻⁴

b) Doğru: göreli hata %20 ama rtol bunu kabul eder

c) Doğru: mutlak fark 10⁻³'ten küçük

d) Yanlış: `atol` yalnız *b* 0 olduğunda kullanılır

**Soru 5.** Kutular *A* = (0, 0, 2, 2), *B* = (1, 1, 3, 3), *C* = (0, 0, 2, 1), skorlar 0,9; 0,8; 0,7, IoU eşiği 0,45. NMS hangi indeksleri tutar?

a) [0]

b) [0, 1]

c) [0, 2]

d) [0, 1, 2]

### Kendin yap

1. **BatchNorm katlama.** Tek kanallı bir evrişim: *W* = 2, *b* = 0 (tek skaler çekirdek). BatchNorm: *γ* = 3, *β* = 1, *μ* = 0,5, *σ*² + *ε* = 4. Katlanmış *W*′ ve *b*′'yi bul; *x* = 1 için iki yolu karşılaştır. **Cevap:**  *g* = *γ*/√4 = 3/2 = 1,5. *W*′ = *gW* = 3. *b*′ = *g*(*b* − *μ*) + *β* = 1,5·(−0,5) + 1 = 0,25. Katlanmamış: *z* = 2·1 = 2; *y* = 1,5 (2 − 0,5) + 1 = 3,25. Katlanmış: 3·1 + 0,25 = 3,25. Eşit. Kodla sınamak için `torch.nn.utils.fusion.fuse_conv_bn_eval` ile aynı sayıyı al.
2. **Softmax opset 11, 3 boyutlu girdi.** Girdi (2, 3, 4), sıfır tensör, `axis` belirtilmemiş. Opset 11 ve 13 için her elemanın değeri nedir? Opset 11'de çıktının toplamı kaç? **Cevap:**  Opset 11: *axis* = 1, *a* = 2 satır, *b* = 3·4 = 12 sütun. Her satır 12 eşit elemanın softmax'ı: 1/12. Toplam: iki satır × 1 = 2 (her satır 1'e toplanır). Opset 13: *axis* = −1, 4 elemanlı 2·3 = 6 satır: her eleman 1/4; toplam 6. Ders kodundaki `helper.make_model` bloğunu (2, 3, 4) şekline çevirerek doğrula.
3. **Dışa aktarılan modelin tolerans sınırı.** Bir ResNet-50 evrişiminde *n* = 2304 (3×3×256) çarpım toplanıyor. FP32 için *γ*ₙ en kötü durum göreli sınırını hesapla. Ders çıktısındaki en büyük mutlak fark (∼ 3×10⁻⁶) bu sınırla nasıl ilişkilidir? **Cevap:**  *γ*ₙ ≈ *nu* = 2304·5,96×10⁻⁸ = 1,37×10⁻⁴ (*nu* ≪ 1 olduğundan paydadaki 1 − *nu* ihmal edilebilir). Bu sınır Σ |*w*ᵢ*x*ᵢ| ile çarpılır; yani tek bir evrişim çıktısında en kötü durum ∼ 10⁻⁴ göreli. Ölçülen fark logit ölçeğinde (∼ 8) ∼ 4×10⁻⁷; sınırın çok altında, çünkü yuvarlama hataları rastgele işaretlidir ve ağın ardışık katmanları hatayı büyütmeden sönümler. Sınır yanlış değil, gevşektir. Tolerans seçerken bu iki sayı arasında (ölçülen, kuramsal) bir değer seç ve sınıflandırma çıktısında argmax eşitliğini de iste.

**Medium yazısı fikri.** Başlık: "ONNX dosyası bir işlevdir: `checker` geçti, çıktı yanlış". Üç şekil: (1) Şekil 1 gibi `ModelProto` yapısı; (2) Şekil 2 gibi iki dışa aktarma hattı; (3) `.item()` ve veri bağımlı `if` örneğinde PyTorch ile ONNX çıktısı yan yana.

## Konu 2: ONNX Runtime ve yürütme sağlayıcıları

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0012).** bir ONNX grafında düğüm, başlatıcı ve değer bilgisi ne işe yarar? Dinamik batch grafikte nasıl görünür?

**Soru 2 (Ders 0006 ve 0007).** afin nicemlemede *s* ve *z* aralıktan nasıl çıkar? Kalibrasyon neyi seçer?

**Soru 3 (Ders 0003).** ana bellekten GPU belleğine kopya hangi hattan geçer? GPU bellek bant genişliğiyle kıyası nedir?

### Neden gerekli

ONNX dosyası (Ders 0012) bir *sözleşmedir*: hangi hesabın yapılacağını söyler, nasıl yapılacağını söylemez. Nasıl yapılacağını çalışma zamanı seçer. ONNX Runtime üç karar verir: (1) grafı yeniden yazar (eniyileme düzeyleri); (2) her düğümü bir **yürütme sağlayıcısına** (execution provider, EP) atar; (3) tensörleri hangi bellekte tutacağını belirler. Üç karar da gecikmeyi değiştirir ve üçü de sessizce yanlış gidebilir.

- **Sessiz CPU'ya düşme.** İstediğin sağlayıcı yüklenemezse ya da bir düğümün çekirdeği yoksa ORT hata vermez; işi CPU'ya verir. "GPU'da koşuyor" sanırsın, yarısı CPU'dadır. Bu derste hem bir düğümün düşmesini hem de bir sağlayıcının hiç yüklenmemesini ölçeriz.
- **Taşınmaz eniyileme.** Diske yazılan eniyilenmiş model, onu üreten makinenin CPU özelliklerine bağlı olabilir.
- **Doğruluk ve hız ayrı eksenler.** INT8 modelin doğruluğu aynı kalabilir, hızı ise biçime (QDQ ya da QOperator) ve etkinleştirme türüne (uint8 ya da int8) göre 5 kat değişebilir. Bölüm 5 çıktısı bunu ölçer.

İkinci neden maliyet bütçesidir. Bir görüntü hattında (Ders 0005'teki profil gibi) modelin koşusu toplam sürenin parçasıdır; kopya, ön işleme ve oturum kurma geri kalanı. Hangi parçanın büyük olduğunu bilmeden eniyileme yapılmaz. Bu ders ölçüm düzenini kurar: önce profil günlüğü, sonra karar.

### Sezgi

Bir oturum kurulurken ONNX Runtime sırayla üç iş yapar. Önce **temel** eniyilemeleri çalıştırır (sabit katlama, gereksiz düğüm silme). Sonra sağlayıcıları *öncelik sırasıyla* gezer ve her biri grafın hangi düğümlerini üstlenebileceğini bildirir (`GetCapability`). Bir düğümü ilk talep eden sağlayıcı alır; kimsenin almadığını CPU alır. Üstlenilen bölgelerde sağlayıcıya özgü eniyilemeler (**genişletilmiş** füzyon, **düzen** dönüşümü) çalışır. Şekil 1 bu akışı gösterir.

![ONNX Runtime oturum kurma hattı: temel eniyileme, sağlayıcı bölümleme, genişletilmiş ve düzen eniyilemesi, koşu](gorsel/k2-sek-01.png)

*Şekil 1. Oturum kurma hattı. Temel eniyileme bölümlemeden önce, genişletilmiş füzyon ve düzen dönüşümü bölümlemeden sonra çalışır (ONNX Runtime belgesi, graph optimizations sayfası). Bölümleme, sağlayıcı listesinin sırasını izler.*

İkinci sezgi **kopya** üzerinedir. Varsayılan `run` çağrısı girdiyi ana bellekten GPU'ya taşır, hesaplar, çıktıyı geri getirir. `IOBinding` girdiyi ve çıktıyı GPU belleğinde tutar; ardışık çağrılar arasında (örneğin bir ön işleme çekirdeğinden doğrudan modele) kopya sıfırlanır. Şekil 2 iki yolu yan yana koyar.

![run ile IOBinding arasında veri yolu farkı](gorsel/k2-sek-02.png)

*Şekil 2. `run(numpy)` her çağrıda iki yönlü kopya yapar (H2D: ana bellekten cihaza, D2H: cihazdan ana belleğe). `IOBinding` girdi ve çıktıyı GPU belleğinde bağlar; kopyanın ne zaman yapılacağı çağıranındır. Ölçüm Bölüm 8'dedir.*

Üçüncü sezgi nicemleme biçimidir. **QOperator** biçimi `Conv` düğümünü `QLinearConv` ile değiştirir: tek düğüm hem nicemleme parametrelerini hem tamsayı evrişimi taşır. **QDQ** biçimi orijinal `Conv`'u olduğu gibi bırakır, girdisine `QuantizeLinear → DequantizeLinear` çifti, ağırlığına `DequantizeLinear` ekler. Çalışma zamanı bu kalıbı tanıyıp tamsayı çekirdeğine çevirebilir ya da (TensorRT gibi) Q/DQ çiftlerini kendi nicemleme bilgisi olarak okuyabilir. Şekil 3 iki biçimi çizer.

![QDQ ve QOperator biçimleri](gorsel/k2-sek-03.png)

*Şekil 3. QDQ ve QOperator biçimi. Bölüm 5 çıktısındaki op sayıları: QDQ'da 74 `DequantizeLinear` ve 32 `QuantizeLinear` (ResNet-18, 20 evrişim); QOperator'da 20 `QLinearConv` ve 8 `QLinearAdd`.*

### Matematik: adım adım

**Gösterim.** *V*: graf düğümleri; *E*₁, …, *E*ₘ: sağlayıcı listesi (öncelik sırasıyla). *C*ᵢ ⊆ *V*: *E*ᵢ'nin üstlenebileceği düğümler. *t*ᵥ: düğüm *v*'nin süresi. *b*ᵤᵥ: *u*'dan *v*'ye giden tensörün bayt sayısı. *B*: kopya hattının bant genişliği, *L*: kopya başına sabit gecikme. *s*, *z*: nicemleme adımı ve sıfır noktası. *p*: iş parçacığı sayısı. Kaynaklar: ONNX Runtime belgesi (`https://onnxruntime.ai/docs`: graph optimizations, execution providers, IOBinding ve quantization sayfaları; bu sayfalar derste okundu, sayfa adresleri kaynak bölümünde), Jacob ve ark. 2018 (`1712.05877`, §2.1-2.2, denklem 1-6), Krishnamoorthi 2018 (`1806.08342`, kanal başına nicemleme). Sürüm numaraları kurulu paketlerden okundu: onnxruntime-gpu 1.32.0, onnx 1.23.2, torch 2.15.0+cu132, TensorRT 11.5.0.63.

#### 1. Eniyileme bir yeniden yazımdır

Bir eniyileme kuralı, grafın bir alt grafını anlamca eşdeğer, daha ucuz bir alt grafla değiştirir. İki tür kural işimizi görür.

![Türetme kartı: 1. Eniyileme bir yeniden yazımdır](gorsel/k2-tur-01.png)

*Türetme kartı: Eniyileme bir yeniden yazımdır (adımlar numaralı).*

Düzeyler birikimlidir: temel ⊂ genişletilmiş ⊂ düzen. ONNX Runtime belgesine göre temel düzey sabit katlama, gereksiz düğüm silme (`Identity`) ve anlamı koruyan füzyonları (örneğin `Conv+Mul`, `Conv+BatchNorm`) içerir; genişletilmiş düzey `GEMM+etkinleştirme`, `MatMul+Add`, `Conv+etkinleştirme` füzyonlarını CPU'da yapar; düzen düzeyi CPU'da NCHWc veri düzenine geçer. Hangi dönüşümün hangi modelde gerçekten çalıştığını belgeden değil *düğüm sayısından* okuruz. Tutarlılık denetimi, ResNet-50 için: 53 `Conv` ve 49 `Relu` var; genişletilmiş düzeyde 33 `FusedConv` + 20 `Conv` kalır, 49 − 33 = 16 `Relu` kalır (kalan 16, artık toplamasından sonra gelenlerdir). Düğüm sayısı 122 − 33 = 89. Çıktı bunu birebir verir (Bölüm 3).

#### 2. Bölümleme: ilk talep eden alır

Her düğüm için atama ata(*v*) = min{*i*: *v* ∈ *C*ᵢ} olur; CPU listenin sonundadır ve çekirdeği olan her düğümü üstlenir. Toplam süre, düğüm sürelerinin ve *sağlayıcı sınırlarını geçen* kenarların kopya maliyetinin toplamıdır:

![Formül: T \;=\; \sum_{v\in V} t_v \;+\; \sum_{(u,v):\ \mathrm{ata}(u)\ne \mathrm{ata}(v)} \Big( L + \frac{b_{uv}}{B} \Big).](gorsel/k2-form-01.png)

Bu yüzden tek bir CPU'ya düşen düğüm, çevresinde iki kopya (içeri ve dışarı) ekler. Düğüm CPU'da ucuz olsa bile *L* ve *b*/*B* terimi toplamı büyütebilir. Bölüm 7'de bunu gerçek bir zincirde (Relu → `Unique` → Relu) profil günlüğünden okuyacağız.

#### 3. `run` ile `IOBinding` arasındaki fark

Girdiyi ana bellekte veren bir `run` çağrısının süresi

![Formül: T_{run} = T_{H2D} + T_{hes} + T_{D2H},\qquad T_{H2D} = L + \frac{b_{gir}}{B_{H2D}},\quad T_{D2H} = L + \frac{b_{cik}}{B_{D2H}}.](gorsel/k2-form-02.png)

IOBinding girdi ve çıktıyı GPU'da bağlarsa *T*ᵣᵤₙ → *T*ₕₑₛ olur (kopya çağıranın seçimindedir). Elle sayı: batch 32, 3×224×224 FP32 girdi = 32·3·224·224·4 = 19 267 584 bayt = 18,375 MiB. Çıktı 32·1000·4 = 128 000 bayttır; yani kopya yükünün %99,3'ü girdidedir. Batch 1'de girdi 602 112 bayttır. Kazanç `T_H2D + T_D2H` kadar olabilir; *T*ₕₑₛ büyükse (ResNet-50, batch 32) bu terim toplamda küçük kalır. Bölüm 8 bu tahmini ölçümle karşılaştırır.

#### 4. İş parçacığı: Amdahl yasası

Hesabın paralelleşebilen oranı *f* ise *p* iş parçacığıyla hızlanma

![Formül: S(p) = \frac{T(1)}{T(p)} = \frac{1}{(1-f) + f/p}.](gorsel/k2-form-03.png)

Ölçülen: *T*(1) = 151,4 ms, *T*(2) = 71,5 ms, *T*(4) = 61,5 ms, *T*(8) = 37,4 ms. Hızlanmalar *S*(2) = 2,12, *S*(4) = 2,46, *S*(8) = 4,05. *S*(2) doğrusal sınırın (2) üstündedir: Amdahl modelinde bu değer olanaksızdır (gerçekte önbellek etkisi doğrusal üstü hızlanma verebilir; burada daha olası neden ölçüm gürültüsüdür: başka süreçler, ısı, çekirdek paylaşımı). *f*'yi en büyük *p*'den çözmek gürültüye en az duyarlı seçimdir: *f* = (1 − 1/*S*(8))/(1 − 1/8) = 0,861. Bu *f* ile *S*(2) = 1/((1 − *f*) + *f*/2) = 1,75 ve *S*(4) = 2,82. Yasa yönü ve büyüklük sırasını verir (hızlanma *p*'nin altında kalır); tek bir ölçümle sayıyı tutturmaz. `inter_op_num_threads` yalnız `execution_mode = ORT_PARALLEL` ile devreye girer ve birbirinden bağımsız düğümleri eşzamanlı koşturur. ResNet büyük ölçüde bir zincir olduğundan kazanç beklenmez; çıktı da bunu gösterir (ardışık *p* = 4: 61,5 ms; paralel *p* = 4, inter 2: 68,2 ms, inter 4: 61,5 ms).

#### 5. Afin nicemleme ve tamsayı evrişim

Jacob ve ark. 2018 denklem (1): *r* = *S*(*q* − *Z*). Ters yön: *q* = clip(round(*r*/*S*) + *Z*, *q*ₘᵢₙ, *q*ₘₐₓ). Aralık [*r*ₘᵢₙ, *r*ₘₐₓ] ve *b* bit için

![Formül: s = \frac{r_{max} - r_{min}}{q_{max} - q_{min}},\qquad z = \mathrm{round}\!\Big(q_{min} - \frac{r_{min}}{s}\Big).](gorsel/k2-form-04.png)

Yuvarlama hatası, aralık içindeki her *r* için |*r* − *r̂*| ≤ *s*/2 olur (*z* yuvarlaması aralığın uçlarını en çok *s*/2 kaydırabilir; elle örnekte uç değerlerde 0,0039 = *s*/4 görülür). Simetrik biçimde *z* = 0 ve *s* = max |*r*|/*q*ₘₐₓ.

İki nicemlenmiş matrisin çarpımı (Jacob ve ark. denklem 2-5): `r_α = S_α (q_α − Z_α)` yazılıp *r*₃ = *r*₁*r*₂ açılırsa

![Formül: q_3^{(i,k)} = Z_3 + M \sum_{j=1}^{N} \big(q_1^{(i,j)} - Z_1\big)\big(q_2^{(j,k)} - Z_2\big),\qquad M = \frac{S_1 S_2}{S_3}.](gorsel/k2-form-05.png)

Toplamın içi tamsayıdır (int32 birikim); tek gerçek sayı *M*'dir. Makale *M*'nin hep (0, 1) aralığında çıktığını gözlemler ve *M* = 2⁻ⁿ*M*₀, *M*₀ ∈ [0,5, 1) biçiminde, sabit noktalı çarpma ve bit kaydırmayla uygular (denklem 6). Varsayımsal bir sayıyla: *S*₁ = 0,016141, *S*₂ = 0,01, *S*₃ = 0,05 ise *M* = 0,003228 = 2⁻⁸·0,8264: *n* = 8, *M*₀ = 0,8264. Bu çevrim kanal başına ağırlık ölçeğiyle (*S*₂ kanal başına bir değer) kanal başına bir *M* üretir; Krishnamoorthi 2018 ağırlıkta kanal başına, etkinleştirmede katman başına nicemlemeyi önerir.

**Yuvarlama kuralı.** ONNX `QuantizeLinear` en yakın çifte yuvarlar (2,5 → 2, 3,5 → 4, 0,5 → 0). `floor(x + 0{,}5)` farklıdır (2,5 → 3). Elle yazılan bir nicemleyiciyle ORT çıktısı bu yüzden yarım noktalarda ayrışır; Bölüm 2 çıktısı iki kuralı yan yana verir.

#### 6. Kalibrasyon okuyucusu

`quantize_static`, `CalibrationDataReader` alt sınıfından bir nesne ister. Sözleşme iki yöntemdir: `get_next()` bir `{girdi_adı: dizi}` sözlüğü döner, veri bitince `None`; `rewind()` başa sarar. Kalibratör modeli bu verilerle FP32 koşturur, her nicemlenecek tensörün aralığını toplar (MinMax: en küçük ve en büyük; entropi: histogramdan KL en küçük eşik; yüzdelik: kuyruk atma) ve *s*, *z*'yi yukarıdaki formülle üretir. Elle doğrulama için aynı aralığı kalibrasyon verisinden okuyup formüle koyarız (Bölüm 5 son satır).

### Elle örnek

Altı düğümlü bir ağ: *y* = ReLU(*xW* + *b*)·(*c*₁*c*₂), girdi *x* şekli (*N*, 4). Düğümler: `Identity → MatMul → Add → Relu`, ayrıca `Mul(c1, c2) → c` ve son `Mul(r, c)`. Ağırlıklar:

![Formül: W = \begin{pmatrix}1&0&2\\0&1&1\\1&1&0\\0&2&1\end{pmatrix},\quad b = (0{,}5,\ -1,\ 0),\quad c_1 = 2,\ c_2 = 3.](gorsel/k2-form-06.png)

#### Adım 1: ileri geçiş, *x* = (1, 2, 3, 4)

- `MatMul`: *xW* = (1·1 + 2·0 + 3·1 + 4·0, 1·0 + 2·1 + 3·1 + 4·2, 1·2 + 2·1 + 3·0 + 4·1) = (4, 13, 8).
- `Add`: (4,5, 12, 8). `Relu`: aynı (hepsi pozitif).
- Sabit: *c* = 2·3 = 6. Çıktı: 6·(4,5, 12, 8) = (27, 72, 48).

#### Adım 2: *x* = (−1, 0, 1, −2)

- *xW* = (−1 + 0 + 1 + 0, 0 + 0 + 1 − 4, −2 + 0 + 0 − 2) = (0, −3, −4); +*b* = (0,5, −4, −4); `Relu`: (0,5, 0, 0); çıktı (3, 0, 0).

Kod çıktısı (Bölüm 1): `[[27.0, 72.0, 48.0], [3.0, 0.0, 0.0]]`. Beş eniyileme düzeyinin hepsinde `elle hesapla eşit=True`: eniyileme sonucu değiştirmez.

#### Adım 3: düzeyler grafı nasıl küçültür

- **Temel:** `Identity` silinir (−1); `Mul(c1, c2)` katlanır, *c* = 6 yeni başlatıcıdır (−1); `MatMul + Add` tek `Gemm` olur (−1). Altı düğüm üç olur: `['Gemm', 'Relu', 'Mul']`. Başlatıcılar: *W*, *b*, *c* (3; *c*₁, *c*₂ gitti). Not: Bölüm 1'de belge MatMul+Add füzyonunu genişletilmiş düzeye yazar; bu kurulumda (1.32.0) ölçüm onu temel düzeyde gösterir. Düzeyin sınırını belge değil düğüm sayısı belirler.
- **Genişletilmiş:** `Gemm + Relu` tek `FusedGemm` olur: iki düğüm, `['FusedGemm', 'Mul']`. Ara tensör *a* (2×3 FP32, 24 bayt) artık yazılmaz.
- **Düzen ve Tümü:** bu küçük grafta genişletilmiş düzeyden farklı bir şey yapmaz; NCHWc dönüşümü evrişim ister (ResNet-50'de görülür: Bölüm 3).

#### Adım 4: nicemleme parametreleri, aralık [−1, 3]

- **uint8, asimetrik:** *s* = 4/255 = 0,015686; *z* = round(0 + 1/*s*) = round(63,75) = 64.
- *x* = 0,5: *q* = round(0,5/0,015686) + 64 = round(31,875) + 64 = 32 + 64 = 96. Geri: *x̂* = 0,015686·(96 − 64) = 0,5020.
- *x* = 2,9: *q* = round(184,875) + 64 = 185 + 64 = 249; *x̂* = 0,015686·185 = 2,9020.
- *x* = −1: *q* = round(−63,75) + 64 = −64 + 64 = 0; *x̂* = 0,015686·(0 − 64) = −1,0039. Hata 0,0039 = *s*/4 (*z* yuvarlaması: 63,75 → 64).
- **int8, simetrik:** *s* = 3/127 = 0,023622, *z* = 0. *x* = 0,5 → round(21,17) = 21; *x* = −1 → round(−42,33) = −42; *x* = 2,9 → round(122,77) = 123.

Kod çıktısı (Bölüm 2): `q(u8) = [0, 64, 96, 249, 255]` ve `q(s8) = [-42, 0, 21, 123, 127]`; ORT'nin `QuantizeLinear`/`DequantizeLinear` düğümleri elle sonuçla eşit. Yarım noktalarda (*x*/*s* = 0,5; 1,5; 2,5; 3,5; −0,5) ORT [0, 2, 2, 4, 0] verir; `floor(x+0,5)` [1, 2, 3, 4, 0] verir.

#### Adım 5: tamsayı çarpım, *x* = (1; 2), *w* = (0,5; 0,25)ᵀ, *b* = 0,1

- Gerçek: *y* = 1·0,5 + 2·0,25 = 1; biasla 1,1.
- *s*ₓ = 0,02 ⇒ *q*ₓ = (50, 100); `s_w = 0,005 ⇒ q_w = (100, 50)`; `s_y = 0,01`.
- int32 birikim: 50·100 + 100·50 = 10 000.
- `M = s_x s_w/s_y = 0,02·0,005/0,01 = 0,01`. `q_y = round(0,01·10 000) = 100 ⇒ ŷ = 1,00`.
- Bias int32 ve ölçeği `s_x s_w = 10^(−4)`: `q_b = 0,1/10^(−4) = 1000`. Birikim `11 000 ⇒ q_y = 110 ⇒ ŷ = 1,10`.
- Sabit nokta: *M* = 0,01 = 2⁻⁶·0,64 (*n* = 6, *M*₀ = 0,64); *M*₀ int32 = round(2³¹·0,64) = 1 374 389 535 ( ≥ 2³⁰). 11 000·*M*₀ⁱⁿᵗ/2³¹ = 7040; 7040/2⁶ = 110.

Kod çıktısı (Bölüm 10): `q_y = 100` (ORT `QLinearMatMul` ile elle aynı), bias'lı `110`, sabit nokta yolu `7040 → 110`.

#### Adım 6: kalibrasyondan *s*, *z* (ResNet-18, CIFAR-10 girdisi)

Girdi normalizasyonu (*p*/255 − *μ*)/*σ* ile yapıldığından aralık uçları kanal başına −*μ*/*σ* ve (1 − *μ*)/*σ*'dır. En küçük: −0,4914/0,2470 = −1,9895. En büyük: (1 − 0,4822)/0,2435 = 2,1265. int8 asimetrik: *s* = (2,1265 + 1,9895)/255 = 4,1160/255 = 0,016141; *z* = round(−128 − (−1,9895)/0,016141) = round(−128 + 123,26) = round(−4,74) = −5. ORT'nin ürettiği ilk `QuantizeLinear`: *s* = 0,016141, *z* = −5, tür `int8` (Bölüm 5 son iki satır). Eşit.

#### Adım 7: kopya tahmini (IOBinding)

Batch 32 girdisi 19 267 584 bayt. Bölüm 8'de ölçülen H2D hızı ≈ 8,5 GB/s ise `T_H2D = 19,27×10^6/8,5×10^9 = 2,27` ms tahmin edilir; ölçülen 2,28 ms. (Hız ölçümün kendisinden çıktığı için bu bir doğrulama değil, tutarlılık denetimidir; bağımsız doğrulama batch 8 ve batch 1 satırlarıdır: 4,59 MiB / 0,38 ms = 12,6 GB/s, 0,57 MiB / 0,08 ms ≈ 8 GB/s: küçük kopyada sabit gecikme *L* görünür.) Çıktı yalnız 128 000 bayttır; D2H ihmal edilir.

### Kod: oturum, sağlayıcı, IOBinding, nicemleme

Dosya: `asama-8/kod/0013_onnx_runtime.py`. Beş aşama vardır; her aşama ayrı bir süreçtir ve tek çalıştırması 10 dakikanın altında kalacak biçimde bölündü. Çalıştırma (cwd = `asama-8`):

```
.venv-gpu\Scripts\python.exe -X utf8 kod\0013_onnx_runtime.py --asama cpu    # Bölüm 1-4
.venv-gpu\Scripts\python.exe -X utf8 kod\0013_onnx_runtime.py --asama nic    # Bölüm 5
.venv-gpu\Scripts\python.exe -X utf8 kod\0013_onnx_runtime.py --asama ek     # Bölüm 10
python ..\araclar\gpu_calistir.py .venv-gpu\Scripts\python.exe -X utf8 kod\0013_onnx_runtime.py --asama gpu    # Bölüm 6-9
python ..\araclar\gpu_calistir.py .venv-gpu\Scripts\python.exe -X utf8 kod\0013_onnx_runtime.py --asama gpu2   # Bölüm 11
.venv-gpu\Scripts\python.exe -X utf8 kod\0013_onnx_runtime.py --asama sekil  # şekiller
```

GPU kullanan iki aşama `gpu_calistir.py` ile koşar (tek GPU süreci, bellek kapısı). Aşamalar sayıları `.denetim/0013_sonuc.json` dosyasına yazar; `sekil` aşaması bu dosyadan üç şekli çizer. Bu sayfadaki `cikti` blokları aşama çıktılarının dosyadaki hâlidir (`kod/cikti/0013_cikti.txt`, bölüm numarası sırasıyla birleştirilmiş). `gpu` aşamasının ilk koşusundaki üç satır (CPU'ya düşme yasağının çakışma iletisi ve ORT'nin okunaksız stderr satırları) kodun sonraki hâlinde Bölüm 11'e taşındığı için bu dosyadan çıkarıldı. Gecikme sayıları medyandır; bu makinede aynı anda başka işler koşar, CPU süreleri bu yüzden gürültülüdür.

#### Bölüm 1-2: elle model, düzeyler, nicemleme sayıları

```
dug = [
    helper.make_node("Identity", ["x"], ["xi"], name="kimlik"),
    helper.make_node("MatMul", ["xi", "W"], ["m"], name="matmul"),
    helper.make_node("Add", ["m", "b"], ["a"], name="ekle"),
    helper.make_node("Relu", ["a"], ["r"], name="relu"),
    helper.make_node("Mul", ["c1", "c2"], ["c"], name="sabit_carp"),
    helper.make_node("Mul", ["r", "c"], ["y"], name="olcekle"),
]
gr = helper.make_graph(dug, "kucuk", [helper.make_tensor_value_info("x", F32, ["N", 4])],
                       [helper.make_tensor_value_info("y", F32, ["N", 3])],
                       initializer=[numpy_helper.from_array(W, "W"), numpy_helper.from_array(b, "b"),
                                    numpy_helper.from_array(np.array(c1), "c1"),
                                    numpy_helper.from_array(np.array(c2), "c2")])
kucuk = helper.make_model(gr, opset_imports=[helper.make_opsetid("", 17)])
kucuk.ir_version = 9
checker.check_model(kucuk)
onnx.save(kucuk, g("kucuk.onnx"))
```

```
lo, hi = -1.0, 3.0
s_u8 = (hi - lo) / 255
z_u8 = int(round(0 - lo / s_u8))
s_s8 = max(abs(lo), abs(hi)) / 127
print(f"aralık [{lo}, {hi}]: uint8 asimetrik s=(hi-lo)/255={s_u8:.6f} z=round(-lo/s)={z_u8}")
print(f"                    int8 simetrik  s=max|x|/127={s_s8:.6f} z=0")
xs = np.array([-1.0, 0.0, 0.5, 2.9, 3.0], dtype=np.float32)
q_u8 = np.clip(np.round(xs / s_u8) + z_u8, 0, 255)
xh_u8 = s_u8 * (q_u8 - z_u8)
y4 = lambda v: [float(f"{u:.4f}") for u in v]
print("x      =", y4(xs))
print("q(u8)  =", q_u8.astype(int).tolist(), " x^ =", y4(xh_u8),
      " max|x-x^| =", f"{np.abs(xs - xh_u8).max():.6f}", f"(s/2={s_u8 / 2:.6f})")
q_s8 = np.clip(np.round(xs / s_s8), -128, 127)
xh_s8 = s_s8 * q_s8
print("q(s8)  =", q_s8.astype(int).tolist(), " x^ =", y4(xh_s8),
      " max|x-x^| =", f"{np.abs(xs - xh_s8).max():.6f}", f"(s/2={s_s8 / 2:.6f})")
# ONNX Runtime'ın QuantizeLinear/DequantizeLinear'ı ile doğrula
ql = helper.make_graph(
    [helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"]), helper.make_node("DequantizeLinear", ["q", "s", "z"], ["xh"])],
    "qdq", [helper.make_tensor_value_info("x", F32, [5])],
    [helper.make_tensor_value_info("q", TensorProto.UINT8, [5]), helper.make_tensor_value_info("xh", F32, [5])],
    initializer=[numpy_helper.from_array(np.float32(s_u8), "s"), numpy_helper.from_array(np.uint8(z_u8), "z")])
qm = helper.make_model(ql, opset_imports=[helper.make_opsetid("", 19)])
qm.ir_version = 9
checker.check_model(qm)
onnx.save(qm, g("ql.onnx"))
qo, xo = oturum_ac(g("ql.onnx")).run(None, {"x": xs})
print("ORT q(u8) =", qo.astype(int).tolist(), " x^ =", y4(xo),
      " elle ile eşit:", bool(np.array_equal(qo, q_u8.astype(np.uint8)) and np.allclose(xo, xh_u8, atol=1e-6)))
```

```
=== 1. Elle örnek: grafik eniyileme düzeyleri (küçük model) ===
elle: x@W+b = [[4.5, 12.0, 8.0], [0.5, -4.0, -4.0]]  relu*(2*3) = [[27.0, 72.0, 48.0], [3.0, 0.0, 0.0]]
orijinal: 6 düğüm ['Identity', 'MatMul', 'Add', 'Relu', 'Mul', 'Mul']
ORT_DISABLE_ALL     : 6 düğüm ['Identity', 'MatMul', 'Add', 'Relu', 'Mul', 'Mul']  initializer=4  elle hesapla eşit=True
ORT_ENABLE_BASIC    : 3 düğüm ['Gemm', 'Relu', 'Mul']  initializer=3  elle hesapla eşit=True
ORT_ENABLE_EXTENDED : 2 düğüm ['FusedGemm', 'Mul']  initializer=3  elle hesapla eşit=True
ORT_ENABLE_LAYOUT   : 2 düğüm ['FusedGemm', 'Mul']  initializer=3  elle hesapla eşit=True
ORT_ENABLE_ALL      : 2 düğüm ['FusedGemm', 'Mul']  initializer=3  elle hesapla eşit=True

=== 2. Elle örnek: nicemleme parametreleri ===
aralık [-1.0, 3.0]: uint8 asimetrik s=(hi-lo)/255=0.015686 z=round(-lo/s)=64
                    int8 simetrik  s=max|x|/127=0.023622 z=0
x      = [-1.0, 0.0, 0.5, 2.9, 3.0]
q(u8)  = [0, 64, 96, 249, 255]  x^ = [-1.0039, 0.0, 0.502, 2.902, 2.9961]  max|x-x^| = 0.003922 (s/2=0.007843)
q(s8)  = [-42, 0, 21, 123, 127]  x^ = [-0.9921, 0.0, 0.4961, 2.9055, 3.0]  max|x-x^| = 0.007874 (s/2=0.011811)
ORT q(u8) = [0, 64, 96, 249, 255]  x^ = [-1.0039, 0.0, 0.502, 2.902, 2.9961]  elle ile eşit: True
yuvarlama x/s = [0.5, 1.5, 2.5, 3.5, -0.5] -> ORT q = [0, 2, 2, 4, 0] | floor(x+0,5) = [1, 2, 3, 4, 0] | np.round = [0, 2, 2, 4, 0]
```

#### Bölüm 3: ResNet-50 üzerinde düzeyler, diske yazma

Bir oturum kurmanın çekirdeği `oturum_ac`'tır; `optimized_model_filepath` oturum kurulurken eniyilenmiş grafı diske yazar.

```
def oturum_ac(yol, duzey=None, saglayici=CPU, **secenek):
    so = ort.SessionOptions()
    if duzey is not None:
        so.graph_optimization_level = duzey
    for k, v in secenek.items():
        setattr(so, k, v)
    return ort.InferenceSession(str(yol), so, providers=saglayici)
```

```
yol = g(f"resnet50_{ad}.onnx")
olus = []
for _ in range(3):
    b0 = time.perf_counter()
    s = oturum_ac(yol50, d, intra_op_num_threads=4, optimized_model_filepath=yol)
    olus.append(time.perf_counter() - b0)
m = onnx.load(yol)
ops = op_say(m)
s = oturum_ac(yol50, d, intra_op_num_threads=4)
gec = medyan_ms(lambda: s.run(None, {"girdi": rn_x1}), tekrar=15)
fark = float(np.abs(s.run(None, {"girdi": rn_x1})[0] - ref).max())
tablo3[ad] = {"dugum": len(m.graph.node), "gecikme": gec, "olusturma": statistics.median(olus)}
ilk = ", ".join(f"{k}={v}" for k, v in ops.most_common(5))
print(f"{ad:20s}: düğüm={len(m.graph.node):3d}  oturum kurma={statistics.median(olus):.2f} sn  "
      f"batch=1 medyan={gec:6.1f} ms  max|fark|={fark:.1e}  dosya={os.path.getsize(yol) / 2**20:.1f} MiB  [{ilk}]")
```

```
=== 3. ResNet-50: eniyileme düzeyleri ===
model: 97.6 MiB, ONNX Runtime 1.32.0
ORT_DISABLE_ALL     : düğüm=122  oturum kurma=0.21 sn  batch=1 medyan=  19.6 ms  max|fark|=0.0e+00  dosya=97.6 MiB  [Conv=53, Relu=49, Add=16, MaxPool=1, ReduceMean=1]
ORT_ENABLE_BASIC    : düğüm=122  oturum kurma=0.19 sn  batch=1 medyan=  24.4 ms  max|fark|=0.0e+00  dosya=97.6 MiB  [Conv=53, Relu=49, Add=16, MaxPool=1, ReduceMean=1]
ORT_ENABLE_EXTENDED : düğüm= 89  oturum kurma=0.22 sn  batch=1 medyan=  22.7 ms  max|fark|=0.0e+00  dosya=97.4 MiB  [FusedConv=33, Conv=20, Add=16, Relu=16, MaxPool=1]
ORT_ENABLE_LAYOUT   : düğüm= 58  oturum kurma=0.29 sn  batch=1 medyan=  14.8 ms  max|fark|=1.9e-06  dosya=97.4 MiB  [Conv=53, MaxPool=1, ReorderOutput=1, ReduceMean=1, Reshape=1]
ORT_ENABLE_ALL      : düğüm= 58  oturum kurma=0.30 sn  batch=1 medyan=  14.4 ms  max|fark|=1.9e-06  dosya=97.4 MiB  [Conv=53, MaxPool=1, ReorderOutput=1, ReduceMean=1, Reshape=1]
EXTENDED çıktısı DISABLE_ALL ile yüklenince: kurma 0.06 sn (ham model EXTENDED ile 0.06 sn); çıktı eşit=True
```

Düğüm sayıları ilk bölümdeki kuralı doğrular: temel düzey ResNet-50'de bir şey değiştirmez (122), çünkü graf zaten sabit katlanmış ve evrişimin ardından `Mul` ya da `BatchNorm` yok (Ders 0012: katlanmış). Genişletilmiş düzey 33 `Conv + Relu` çiftini `FusedConv` yapar (122 → 89). Düzen düzeyi CPU'da NCHWc veri düzenine geçer (89 → 58; `ReorderOutput` belirir) ve evrişim çıktısına Relu ve Add'i katar. Sayısal fark: genişletilmiş düzeyde 0, düzende en çok 1,9×10⁻⁶ (sıra değişen toplamalar). Gecikme sütunu gürültülüdür: temel düzey, grafı hiç değiştirmediği hâlde (122 düğüm) `DISABLE_ALL`'dan yavaş görünür (24,4 ms, 19,6 ms); aynı graf için bu fark gürültüdür. Düzen düzeyi ise iki ölçümde de belirgin en düşük çıkar (14,8 ve 14,4 ms; yaklaşık 1,4 kat). Diske yazılan modelin yeniden yüklenmesi (`DISABLE_ALL`) kurma süresini ve çıktıyı korur (son satır).

#### Bölüm 4: iş parçacığı ayarları

```
for intra in (1, 2, 4, 8):
    s = oturum_ac(yol50, intra_op_num_threads=intra, inter_op_num_threads=1,
                  execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL)
    t = medyan_ms(lambda: s.run(None, {"girdi": rn_x4}), tekrar=7, isinma=2)
    tablo4[f"intra{intra}"] = t
    print(f"intra_op={intra} inter_op=1 SEQUENTIAL: medyan {t:7.1f} ms  (örnek başına {t / 4:6.1f} ms)")
for inter in (2, 4):
    s = oturum_ac(yol50, intra_op_num_threads=4, inter_op_num_threads=inter,
                  execution_mode=ort.ExecutionMode.ORT_PARALLEL)
    t = medyan_ms(lambda: s.run(None, {"girdi": rn_x4}), tekrar=7, isinma=2)
    tablo4[f"par{inter}"] = t
    print(f"intra_op=4 inter_op={inter} PARALLEL  : medyan {t:7.1f} ms  (örnek başına {t / 4:6.1f} ms)")
```

```
=== 4. İş parçacığı ayarları (ResNet-50, CPU, batch 4) ===
mantıksal çekirdek sayısı: 16
intra_op=1 inter_op=1 SEQUENTIAL: medyan   151.4 ms  (örnek başına   37.9 ms)
intra_op=2 inter_op=1 SEQUENTIAL: medyan    71.5 ms  (örnek başına   17.9 ms)
intra_op=4 inter_op=1 SEQUENTIAL: medyan    61.5 ms  (örnek başına   15.4 ms)
intra_op=8 inter_op=1 SEQUENTIAL: medyan    37.4 ms  (örnek başına    9.4 ms)
intra_op=4 inter_op=2 PARALLEL  : medyan    68.2 ms  (örnek başına   17.0 ms)
intra_op=4 inter_op=4 PARALLEL  : medyan    61.5 ms  (örnek başına   15.4 ms)
```

#### Bölüm 5: nicemleme, kalibrasyon okuyucusu

Okuyucu sözleşmesi iki yöntemdir. Kalibrasyon için eğitim kümesinden tohumlu 200 örnek seçilir; test kümesine dokunulmaz.

```
class CifarOkuyucu(CalibrationDataReader):
    """get_next: {girdi_adı: dizi} sözlüğü, veri bitince None; rewind: başa sar."""

    def __init__(self, n=200, bs=10):
        idx = np.random.default_rng(0).choice(len(Xtr), n, replace=False)
        self.kumeler = [norm(Xtr[idx[i:i + bs]]) for i in range(0, n, bs)]
        self.it = iter(self.kumeler)

    def get_next(self):
        k = next(self.it, None)
        return None if k is None else {"girdi": k}

    def rewind(self):
```

```
for fmt, akt in ((QuantFormat.QDQ, QuantType.QInt8), (QuantFormat.QDQ, QuantType.QUInt8),
                 (QuantFormat.QOperator, QuantType.QUInt8)):
    for yad, y in YONTEM:
        if (fmt == QuantFormat.QOperator or akt == QuantType.QUInt8) and yad != "MinMax":
            continue
        yol = g(f"r18_{fmt.name}_{akt.name}_{yad}.onnx")
        b0 = time.perf_counter()
        sessiz(quantize_static, g("r18_on.onnx"), yol, CifarOkuyucu(), quant_format=fmt, per_channel=True,
               activation_type=akt, weight_type=QuantType.QInt8, calibrate_method=y)
```

```
=== 5. ONNX Runtime ile nicemleme: ResNet-18, CIFAR-10 ===
test (10000, 3, 32, 32), kalibrasyon: eğitim kümesinden 200 örnek (tohum 0), 10'ar örneklik 20 küme
FP32: doğruluk %91.11  dosya 42.62 MiB
      CPU gecikme: batch 1 2.41 ms, batch 64 94.0 ms
--- quantize_static (per_channel=True, ağırlık int8) ---
QDQ       act=QInt8  MinMax    : doğruluk %91.15  argmax FP32 ile aynı %99.58  ort|Δlogit|=0.069  kalibrasyon+yazma 1.2 sn  dosya 10.77 MiB
                                   batch 1 2.94 ms  batch 64 125.2 ms  [DequantizeLinear=74, QuantizeLinear=32, Conv=20, Add=8]
QDQ       act=QInt8  Entropy   : doğruluk %91.15  argmax FP32 ile aynı %99.58  ort|Δlogit|=0.069  kalibrasyon+yazma 3.7 sn  dosya 10.77 MiB
                                   batch 1 3.09 ms  batch 64 127.8 ms  [DequantizeLinear=74, QuantizeLinear=32, Conv=20, Add=8]
QDQ       act=QInt8  Percentile: doğruluk %91.18  argmax FP32 ile aynı %99.57  ort|Δlogit|=0.067  kalibrasyon+yazma 3.7 sn  dosya 10.77 MiB
                                   batch 1 2.74 ms  batch 64 118.9 ms  [DequantizeLinear=74, QuantizeLinear=32, Conv=20, Add=8]
QDQ       act=QUInt8 MinMax    : doğruluk %91.17  argmax FP32 ile aynı %99.56  ort|Δlogit|=0.069  kalibrasyon+yazma 1.2 sn  dosya 10.77 MiB
                                   batch 1 0.59 ms  batch 64 25.5 ms  [DequantizeLinear=74, QuantizeLinear=32, Conv=20, Add=8]
QOperator act=QUInt8 MinMax    : doğruluk %91.17  argmax FP32 ile aynı %99.56  ort|Δlogit|=0.069  kalibrasyon+yazma 1.2 sn  dosya 10.71 MiB
                                   batch 1 0.53 ms  batch 64 24.8 ms  [QLinearConv=20, QLinearAdd=8, QuantizeLinear=1, QLinearGlobalAveragePool=1]
--- quantize_dynamic ---
dinamik (yalnız ilk 1000 test örneği): doğruluk %91.10  aynı örneklerde FP32 %91.20  argmax FP32 ile aynı %99.70  ort|Δlogit|=0.064  dosya 10.71 MiB
         batch 1 47.30 ms  batch 64 3009.1 ms  [Mul=42, Add=29, Cast=21, Reshape=20, ConvInteger=20]
QDQ ilk QuantizeLinear: girdi='girdi' s=0.016141 z=-5 tür=int8
elle: kalibrasyon girdisi min=-1.9895 max=2.1265 -> s=(max-min)/255=0.016141  z=round(-128-min/s)=-5
```

![ResNet-18 CIFAR-10: nicemleme yöntemlerine göre doğruluk ve CPU gecikmesi](gorsel/k2-sek-04.png)

*Şekil 6. ResNet-18, CIFAR-10. Sol: doğruluk (eksen kısaltılmıştır; farklar 0,1 puan mertebesinde). Sağ: CPU gecikmesi, batch 64, log ölçek. `QDQ_QInt8` FP32'den yavaş, `QUInt8` ve QOperator yaklaşık 4 kat hızlı, dinamik 30 kat yavaştır.*

**Ne ölçüldü, ne ölçülmedi.** Doğruluk farkı bu modelde ve bu kalibrasyonla ihmal edilir düzeydedir (%91,11 → %91,15-91,18; 10 000 örnekte ±0,3 puan örnekleme belirsizliği dolayısıyla "kazanç" yorumu yapılmaz). Ders 0007'de aynı ağın PTQ'su PyTorch'ta yapılmıştı; burada ONNX Runtime'ın kalibratörleri (MinMax, entropi, yüzdelik) aynı sonucu verdi, çünkü ResNet-18'in 8 bit'e dayanıklılığı yüksektir. Hız tarafında üç şey çıktı: (1) `QDQ` + `uint8` etkinleştirme ve `QOperator` + `uint8` FP32'den yaklaşık 4 kat hızlı; (2) `QDQ` + `int8` etkinleştirme FP32'den *yavaş*; (3) `quantize_dynamic` bu CNN'de FP32'den yaklaşık 20 (batch 1) ile 32 (batch 64) kat yavaş (`ConvInteger` + her çağrıda `DynamicQuantizeLinear`). ONNX Runtime belgesi S8S8 + QDQ'yu varsayılan ve dengeli diye önerir ve S8S8 + QOperator'ın x86-64'te yavaş olacağını söyler; bu makinede QDQ'nun S8 etkinleştirmesi de yavaş çıktı. Nedeni (hangi komut kümesi, hangi çekirdek) bu derste ayrıca ölçülmedi; hedef donanımda iki türü de ölç.

#### Bölüm 10: tamsayı çarpım, elle ve ORT ile

```
x = np.array([[1.0, 2.0]], dtype=np.float32)
w = np.array([[0.5], [0.25]], dtype=np.float32)
b_ = 0.1
s_x, s_w, s_y = 0.02, 0.005, 0.01
qx = np.round(x / s_x).astype(np.int8)
qw = np.round(w / s_w).astype(np.int8)
acc = int((qx.astype(np.int32) @ qw.astype(np.int32))[0, 0])
M = s_x * s_w / s_y
print(f"gerçek: y = x@w = {float((x @ w)[0, 0]):.4f}, bias ile {float((x @ w)[0, 0]) + b_:.4f}")
print(f"q_x={qx.ravel().tolist()} (s_x={s_x}), q_w={qw.ravel().tolist()} (s_w={s_w}), int32 birikim = {acc}")
print(f"M = s_x*s_w/s_y = {M:.6f}  ->  q_y = round(M*birikim) = {int(round(M * acc))}  ->  y^ = {int(round(M * acc)) * s_y:.4f}")
qb = int(round(b_ / (s_x * s_w)))
acc_b = acc + qb
print(f"bias int32: q_b = round(b/(s_x*s_w)) = {qb}; birikim+bias = {acc_b}  ->  q_y = {int(round(M * acc_b))}  ->  y^ = {int(round(M * acc_b)) * s_y:.4f}")
n = 0
M0 = M
while M0 < 0.5:
    M0 *= 2
    n += 1
M0i = int(round(M0 * 2**31))
y1 = (acc_b * M0i + 2**30) >> 31
y2 = (y1 + (1 << (n - 1))) >> n
print(f"M = 2^-n * M0: n={n}, M0={M0:.4f}, M0 int32 = {M0i} (>= 2^30: {M0i >= 2**30}); "
      f"sabit nokta: (birikim*M0i + 2^30)>>31 = {y1}, sonra {n} bit kaydırma (yuvarlamalı) = {y2}")
qm = helper.make_model(helper.make_graph(
    [helper.make_node("QLinearMatMul", ["a", "sa", "za", "b", "sb", "zb", "sy", "zy"], ["y"])], "qmm",
    [helper.make_tensor_value_info("a", TensorProto.INT8, [1, 2])], [helper.make_tensor_value_info("y", TensorProto.INT8, [1, 1])],
    initializer=[numpy_helper.from_array(np.float32(s_x), "sa"), numpy_helper.from_array(np.int8(0), "za"),
                 numpy_helper.from_array(qw, "b"), numpy_helper.from_array(np.float32(s_w), "sb"),
                 numpy_helper.from_array(np.int8(0), "zb"), numpy_helper.from_array(np.float32(s_y), "sy"),
                 numpy_helper.from_array(np.int8(0), "zy")]), opset_imports=[helper.make_opsetid("", 17)])
qm.ir_version = 9
checker.check_model(qm)
onnx.save(qm, g("qlinearmatmul.onnx"))
qy = oturum_ac(g("qlinearmatmul.onnx")).run(None, {"a": qx})[0]
print(f"ORT QLinearMatMul (bias'sız): q_y = {int(qy[0, 0])}  (elle: {int(round(M * acc))})")
```

```
=== 10. Elle örnek: tamsayı çarpım ve sabit noktalı çarpan M ===
gerçek: y = x@w = 1.0000, bias ile 1.1000
q_x=[50, 100] (s_x=0.02), q_w=[100, 50] (s_w=0.005), int32 birikim = 10000
M = s_x*s_w/s_y = 0.010000  ->  q_y = round(M*birikim) = 100  ->  y^ = 1.0000
bias int32: q_b = round(b/(s_x*s_w)) = 1000; birikim+bias = 11000  ->  q_y = 110  ->  y^ = 1.1000
M = 2^-n * M0: n=6, M0=0.6400, M0 int32 = 1374389535 (>= 2^30: True); sabit nokta: (birikim*M0i + 2^30)>>31 = 7040, sonra 6 bit kaydırma (yuvarlamalı) = 110
ORT QLinearMatMul (bias'sız): q_y = 100  (elle: 100)
```

#### Bölüm 6: sağlayıcılar, yaşam döngüsü, düğüm ataması

Düğüm ataması profil günlüğünden okunur: `enable_profiling` açılır, her düğüm olayının `args["provider"]` alanı o düğümü koşturan sağlayıcıyı verir.

```
def profilden_atama(yol, saglayici, feeds, secenek=None):
    """Profil günlüğünden her düğümün hangi sağlayıcıda koştuğunu oku: {sağlayıcı: sayı}, {(op, sağlayıcı): sayı}."""
    so = ort.SessionOptions()
    so.enable_profiling = True
    so.profile_file_prefix = g("profil")
    s = ort.InferenceSession(str(yol), so, providers=saglayici, provider_options=secenek)
    s.run(None, feeds)
    s.run(None, feeds)
    f = s.end_profiling()
    olay = json.load(open(f))
    os.remove(f)
    dugum = [e for e in olay if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
    # iki koşu: ikinci koşu = son yarı
    dugum = dugum[len(dugum) // 2:]
    sag = collections.Counter(e["args"].get("provider") for e in dugum)
    opsag = collections.Counter((e["args"].get("op_name"), e["args"].get("provider")) for e in dugum)
    return s, sag, opsag
```

```
=== 6. Sağlayıcılar ve düğüm ataması ===
onnxruntime 1.32.0, cihaz=GPU, torch 2.15.0+cu132
kurulu sağlayıcılar: ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
OpenVINOExecutionProvider istendi; oturumun sağlayıcıları: ['CPUExecutionProvider']
yaşam döngüsü (CUDA, ResNet-50, batch 1): oturum kurma 505 ms | ilk üç koşu 946.7, 11.2, 5.1 ms | kararlı medyan 4.80 ms
CUDA sağlayıcı seçeneklerinden: {'device_id': '0', 'arena_extend_strategy': 'kNextPowerOfTwo', 'cudnn_conv_algo_search': 'EXHAUSTIVE', 'gpu_mem_limit': '18446744073709551615', 'use_tf32': '1', 'do_copy_in_default_stream': '1'}
cudnn_conv_algo_search=EXHAUSTIVE: kurma + ilk koşu     179 ms | kararlı batch 1 4.80 ms
cudnn_conv_algo_search=HEURISTIC : kurma + ilk koşu     168 ms | kararlı batch 1 5.22 ms
cudnn_conv_algo_search=DEFAULT   : kurma + ilk koşu     349 ms | kararlı batch 1 10.85 ms
oturum sağlayıcıları: ['CUDAExecutionProvider', 'CPUExecutionProvider']
ResNet-50, CUDA önce, CPU sonra; profil günlüğünden düğüm ataması: {'CUDAExecutionProvider': 122}
   Conv               CUDAExecutionProvider    53
   Relu               CUDAExecutionProvider    49
   Add                CUDAExecutionProvider    16
   MaxPool            CUDAExecutionProvider    1
   ReduceMean         CUDAExecutionProvider    1
   Reshape            CUDAExecutionProvider    1
   Gemm               CUDAExecutionProvider    1
```

Üç bulgu. (1) **İlk koşu pahalıdır**: kurma 505 ms, ilk koşu 946,7 ms, üçüncü 5,1 ms, kararlı 4,80 ms. Bu yüzden her ölçüm ısınma ister. (2) **Kurulu olmayan sağlayıcı sessizce atlanır**: `OpenVINOExecutionProvider` istendi, hata gelmedi, oturum `['CPUExecutionProvider']` ile açıldı (bu pakette OpenVINO sağlayıcısı yok; Ders 0017 OpenVINO'yu doğrudan kullanır). (3) **ResNet-50'nin 122 düğümünün 122'si CUDA'da** koşar; CUDA sağlayıcısında düğüm sayısı CPU'daki gibi 58'e inmedi (Bölüm 3'teki füzyonlar CPU'ya özgüdür). `cudnn_conv_algo_search` tablosunu dikkatli oku: ilk oturumda ilk koşu 946,7 ms'ydi; sonraki üç oturumun "kurma + ilk koşu" süreleri aynı süreçte ölçüldüğünden 0,17-0,35 s çıktı. Süreç içi önbellek bu farkın makul bir açıklamasıdır ama bu derste ayrı sınanmadı. Kararlı gecikme sütunu geçerlidir: `DEFAULT` bu modelde 10,85 ms ile `EXHAUSTIVE`'in (4,80 ms) iki katından yavaş.

#### Bölüm 7: desteklenmeyen düğüm CPU'ya düşer

```
n1 = helper.make_node("Relu", ["x"], ["xr"], name="relu_once")
n2 = helper.make_node(d.op_type, ["xr"], ["u"], name="cpu_dugumu")
n3 = helper.make_node("Cast", ["u"], ["uf"], to=F32, name="cast") if ad == "NonZero" else None
sonra = helper.make_node("Relu", ["uf" if n3 else "u"], ["y"], name="relu_sonra")
dugumler = [n1, n2] + ([n3] if n3 else []) + [sonra]
zm = helper.make_model(helper.make_graph(dugumler, "zincir", [vi("x", F32, [8])], [vi("y", F32, [None])]),
                       opset_imports=[helper.make_opsetid("", 17)])
zm.ir_version = 9
onnx.save(zm, g("zincir.onnx"))
fe = {"x": np.array([3, -1, 3, 2, 0, 2, 5, -4], dtype=np.float32)}
s, sag, opsag = profilden_atama(g("zincir.onnx"), CUDA, fe)
```

```
=== 7. Desteklenmeyen düğümün CPU'ya düşmesi ===
tek düğümlü model Relu       -> koşan sağlayıcı: ['CUDA']
tek düğümlü model Round      -> koşan sağlayıcı: ['CUDA']
tek düğümlü model Mod        -> koşan sağlayıcı: ['CUDA']
tek düğümlü model Einsum     -> koşan sağlayıcı: ['CUDA']
tek düğümlü model NonZero    -> koşan sağlayıcı: ['CUDA']
tek düğümlü model Unique     -> koşan sağlayıcı: ['CPU']
tek düğümlü model Det        -> koşan sağlayıcı: ['CPU']
tek düğümlü model Bernoulli  -> koşan sağlayıcı: ['CUDA']
CUDA kernel'i olmayıp CPU'ya düşen: ['Unique', 'Det']
zincir Relu -> Unique -> Relu: ağ girdisi [3.0, -1.0, 3.0, 2.0, 0.0, 2.0, 5.0, -4.0] -> çıktı [0.0, 2.0, 3.0, 5.0]
   MemcpyFromHost         CUDAExecutionProvider
   MemcpyToHost           CUDAExecutionProvider
   Relu                   CUDAExecutionProvider
   Unique                 CPUExecutionProvider
```

Sekiz tek düğümlü modelden ikisinin (`Unique`, `Det`) CUDA çekirdeği yoktur; `NonZero`, `Einsum`, `Mod`, `Round` ve `Bernoulli` CUDA'da koşar. (`Bernoulli` işlev olarak açılır ve parçaları CUDA'dadır.) Bu sekiz satır bir *operatör desteği tablosu* değildir: ONNX Runtime belgesi sağlayıcı başına operatör tabloları yayımlar (bu derste okunmadı) ve tablo bir sürüme aittir. Ölçüm, tabloyu okurken yapılması gerekeni gösterir: kendi modelinin düğümlerini kendi sağlayıcı sürümünle dene. Eksik operatör için çözüm yolları: (1) operatörü grafikte desteklenen operatörlerle yeniden yaz (Ders 0012'deki graphsurgeon); (2) kütüphane içi bir eşdeğerle değiştir; (3) özel operatör yaz ve kaydet (`register_custom_ops_library`; Ders 0016'da TensorRT eklentisi); (4) CPU'ya düşmeyi bilerek kabul et ve Memcpy maliyetini ölç. Zincirde araya `MemcpyFromHost` ve `MemcpyToHost` düğümleri girer: Bölüm 2'deki sınır maliyeti.

#### Bölüm 8: IOBinding

```
xg = ort.OrtValue.ortvalue_from_numpy(X, "cuda", 0)
io_ = s.io_binding()
io_.bind_ortvalue_input("girdi", xg)
io_.bind_output("logit", "cuda", 0)

def kos():
    s.run_with_iobinding(io_)
    io_.synchronize_outputs()
t_io = medyan_ms(kos, tekrar=30)
esit = bool(np.array_equal(io_.copy_outputs_to_cpu()[0], yaz))
```

```
=== 8. IOBinding ===
batch  1: girdi   0.57 MiB | run(numpy)    4.67 ms | IOBinding(GPU girdi+çıktı)    4.20 ms | fark   0.46 ms | ölçülen H2D  0.08 ms ( 8.0 GB/s) + D2H  0.01 ms | çıktı birebir eşit=True
batch  8: girdi   4.59 MiB | run(numpy)    5.81 ms | IOBinding(GPU girdi+çıktı)    5.05 ms | fark   0.76 ms | ölçülen H2D  0.38 ms (12.6 GB/s) + D2H  0.03 ms | çıktı birebir eşit=True
batch 32: girdi  18.38 MiB | run(numpy)   21.07 ms | IOBinding(GPU girdi+çıktı)   17.63 ms | fark   3.44 ms | ölçülen H2D  2.28 ms ( 8.5 GB/s) + D2H  0.05 ms | çıktı birebir eşit=True
```

Batch 32'de fark 3,44 ms (21,07 → 17,63 ms). Ölçülen H2D 2,28 ms (19 267 584 bayt / 2,28 ms ≈ 8,5 GB/s) ve D2H 0,05 ms; ikisinin toplamı 2,33 ms. Matematik bölümündeki tahmin (`T_H2D = b/B`) bu yüzden farkın büyük kısmını açıklar; kalan 1,11 ms ORT'nin kopya yolundaki ek işlerdir (ara tampon, eşzamanlama) ve ayrı ölçülmedi. Batch 1'de fark 0,46 ms, toplam gecikmenin %10'i; batch 32'de %16'i. Girdi büyüdükçe mutlak kazanç büyür; ResNet-50 gibi hesabı ağır bir modelde göreli kazanç küçük kalır. IOBinding'in asıl değeri hat üzerinde ortaya çıkar: ön işleme çekirdeği çıktısını zaten GPU'da üretiyorsa kopya sıfır olur. Çıktılar birebir eşit: `copy_outputs_to_cpu()` sonucu `run` sonucuyla aynı.

![run(numpy) ile IOBinding gecikmesi, batch 1, 8 ve 32](gorsel/k2-sek-05.png)

*Şekil 4. ResNet-50, CUDA sağlayıcısı, 30 ölçümün medyanı. IOBinding'de girdi ve çıktı GPU'dadır; fark kopya ve ilgili eşzamanlama maliyetidir.*

#### Bölüm 9: CPU, CUDA ve TensorRT

ONNX Runtime'ın TensorRT sağlayıcısı bu makinede yüklenmedi (Bölüm 11'de ayrıntı). TensorRT'yi doğrudan Python API ile çalıştırdık: FP32 ONNX, güçlü tipli ağ (TensorRT 11'de varsayılan; `STRONGLY_TYPED` bayrağı açık çıktı), tek optimizasyon profili (min 1, opt 8, max 32). `trtexec` bu makinede yok; ayrıntı Ders 0014'tedir.

```
gunluk = trt.Logger(trt.Logger.ERROR)
plan_yol = GECICI / "0013_resnet50.plan"
b0 = time.perf_counter()
yapici = trt.Builder(gunluk)
ag = yapici.create_network()
ayr = trt.OnnxParser(ag, gunluk)
if not ayr.parse_from_file(str(yol50)):
    raise SystemExit("; ".join(str(ayr.get_error(i)) for i in range(ayr.num_errors)))
cfg = yapici.create_builder_config()
cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
prof = yapici.create_optimization_profile()
prof.set_shape("girdi", (1, 3, 224, 224), (8, 3, 224, 224), (32, 3, 224, 224))
cfg.add_optimization_profile(prof)
plan = yapici.build_serialized_network(ag, cfg)
```

```
=== 9. CPU, CUDA, TensorRT karşılaştırması ve motor önbelleği ===
CPU (intra_op=8, FP32): batch 1 9.8 ms, batch 32 327.2 ms
CUDA (FP32): batch  1    4.69 ms  max|fark| CPU'ya göre 8.2e-03  argmax eşit=True
CUDA (FP32): batch 32   21.37 ms  max|fark| CPU'ya göre 9.0e-03  argmax eşit=True
*************** EP Error ***************
EP Error N:\_work\1\s\onnxruntime\python\onnxruntime_pybind_state.cc:729 onnxruntime::python::RegisterTensorRTPluginsAsCustomOps Please install TensorRT libraries as mentioned in the GPU requirements page, make sure they're in the PATH or LD_LIBRARY_PATH, and that your GPU is supported.
 when using [('TensorrtExecutionProvider', {'trt_engine_cache_enable': True, 'trt_engine_cache_path': 'C:\\iyex\\githup\\ml-yol-haritasi\\asama-8\\.denetim\\0013_trt_onbellek', 'trt_profile_min_shapes': 'girdi:1x3x224x224', 'trt_profile_opt_shapes': 'girdi:8x3x224x224', 'trt_profile_max_shapes': 'girdi:32x3x224x224'}), 'CUDAExecutionProvider', 'CPUExecutionProvider']
Falling back to ['CUDAExecutionProvider', 'CPUExecutionProvider'] and retrying.
****************************************
TensorRT sağlayıcısı istendi; oturumun gerçek sağlayıcıları: ['CUDAExecutionProvider', 'CPUExecutionProvider']
TensorRT Python API 11.5.0.63
güçlü tipli ağ=True  katman=126  derleme 52.0 sn  plan dosyası 97.7 MiB
aynı planı diskten yükleme (TRT sağlayıcısındaki 'motor önbelleği'nin yaptığı iş) 0.09 sn -> derlemeden 598 kat hızlı
TensorRT API (FP32 ağ, GPU'da girdi/çıktı): batch  1    2.87 ms  max|fark| CPU'ya göre 1.0e-02  argmax eşit=True
TensorRT API (FP32 ağ, GPU'da girdi/çıktı): batch 32   11.47 ms  max|fark| CPU'ya göre 1.2e-02  argmax eşit=True

şekiller: 0013_saglayici_gecikme.png, 0013_iobinding.png, 0013_nicemleme.png
```

![ResNet-50 gecikmesi: CPU, CUDA, CUDA IOBinding, TensorRT API, batch 1 ve 32](gorsel/k2-sek-06.png)

*Şekil 5. ResNet-50 gecikmesi (log ölçek). CPU sütunu 8 iş parçacığı, numpy girdi. CUDA iki sütun: `run(numpy)` ve IOBinding. TensorRT sütunu GPU'da girdi ve çıktıyla ölçüldü; adil karşılaştırma IOBinding sütunuyladır.*

Sayıları oku. Batch 1'de CUDA CPU'dan 9,8/4,69 = 2,1 kat, batch 32'de 327,2/21,37 = 15,3 kat (IOBinding ile 18,6 kat) hızlıdır: GPU büyük batch'te yatırımını geri öder. Aynı koşullarda (girdi GPU'da) TensorRT, CUDA sağlayıcısından batch 1'de 4,20/2,87 = 1,46, batch 32'de 17,63/11,47 = 1,54 kat hızlıdır. Bu bir hata ölçütü değildir: üç yolun çıktısı CPU FP32'ye göre ≤ 1,2×10⁻² mutlak farkla ve her iki batch için argmax eşitliğiyle uyuşur. CUDA ve TensorRT farkı TF32 kaynaklı olabilir (`use_tf32 = 1` seçeneği açık; TensorRT'nin FP32 ağda TF32 kullanıp kullanmadığı bu derste okunmadı); farkın kaynağı ayrı ölçülmedi. Argmax karşılaştırması gürültü girdisiyle yapıldığı için zayıf bir sınamadır; görev doğruluğu Bölüm 5'teki gibi gerçek veriyle ölçülmelidir.

**Motor önbelleği.** TensorRT'nin motor derlemesi 52,0 sn sürdü; aynı planı diskten yüklemek 0,09 sn (598 kat hızlı), plan dosyası 97,7 MiB. ONNX Runtime'ın TensorRT sağlayıcısındaki `trt_engine_cache_enable` tam olarak bu işi otomatikleştirir: ilk oturumda derler ve önbelleğe yazar, sonrakilerde yükler. Bu makinede sağlayıcı yüklenmediği için o seçeneğin kendisi sınanmadı; yalnız gerekçesi (derleme süresi / yükleme süresi) ölçüldü. Önbellek motoru GPU modeline ve TensorRT sürümüne bağlıdır (Ders 0014).

#### Bölüm 11: CPU'ya düşmeyi yasaklamak ve TensorRT sağlayıcısının yüklenmemesi

```
so = ort.SessionOptions()
so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
try:
    ort.InferenceSession(zincir, so, providers=["CUDAExecutionProvider"])
    print("  + session.disable_cpu_ep_fallback=1: oturum açıldı")
except Exception as e:
    print("  + session.disable_cpu_ep_fallback=1 ->", type(e).__name__, ":", str(e).replace("\n", " ")[:300])
so = ort.SessionOptions()

s_trt, hata = stderr_yakala(lambda: ort.InferenceSession(
    yol50, providers=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]))
print("TensorRT sağlayıcısı istendi; oturumun gerçek sağlayıcıları:", s_trt.get_providers())
hata = hata.replace(chr(0), "")        # ORT stderr'e UTF-16 yazar
```

```
=== 11. CPU'ya düşmeyi yasaklama; TensorRT sağlayıcısı yükleme hatası ===
Relu -> Unique -> Relu, providers=['CUDAExecutionProvider'] (CPU listede yok): oturum sağlayıcıları ['CUDAExecutionProvider', 'CPUExecutionProvider']
  CPU listede açıkça var + session.disable_cpu_ep_fallback=1 -> InvalidArgument : [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Conflicting session configuration: explicitly added the CPU EP to the session, but also disabled fallback to the CPU EP via session configuration options.
  + session.disable_cpu_ep_fallback=1 -> Fail : [ONNXRuntimeError] : 1 : FAIL : This session contains graph nodes that are assigned to the default CPU EP, but fallback to CPU EP has been explicitly disabled by the user.
ResNet-50 + aynı bayrak: oturum açıldı, sağlayıcılar ['CUDAExecutionProvider', 'CPUExecutionProvider']
*************** EP Error ***************
EP Error N:\_work\1\s\onnxruntime\python\onnxruntime_pybind_state.cc:729 onnxruntime::python::RegisterTensorRTPluginsAsCustomOps Please install TensorRT libraries as mentioned in the GPU requirements page, make sure they're in the PATH or LD_LIBRARY_PATH, and that your GPU is supported.
 when using ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
Falling back to ['CUDAExecutionProvider', 'CPUExecutionProvider'] and retrying.
****************************************
TensorRT sağlayıcısı istendi; oturumun gerçek sağlayıcıları: ['CUDAExecutionProvider', 'CPUExecutionProvider']
ORT iletisi (stderr): onnxruntime_providers_tensorrt.dll bağımlılık olarak nvinfer_10.dll istiyor, bulunamadı
kurulu TensorRT DLL'i: ['nvinfer_11.dll']
```

Üç bulgu. (1) **CPU her zaman listededir.** `providers=['CUDAExecutionProvider']` ile açılan oturum `['CUDAExecutionProvider', 'CPUExecutionProvider']` bildirir: ORT, CPU'yu örtük olarak ekler. (2) **CPU'ya düşme hata yapılabilir.** `session.disable_cpu_ep_fallback = 1` ile `Relu → Unique → Relu` modeli "This session contains graph nodes that are assigned to the default CPU EP" hatasıyla açılmaz; ResNet-50 aynı bayrakla açılır, yani 122 düğümün hiçbiri CPU'ya düşmemiştir (Bölüm 6 ile tutarlı). CPU'yu listeye *açıkça* yazarsan bayrak onunla çakışır (`InvalidArgument: Conflicting session configuration`): CPU'ya düşmeyi yasaklamak için CPU'yu yazma. (3) **TensorRT sağlayıcısı kurulu görünür, yüklenmez.** `get_available_providers()` TensorRT'yi listeler; oturum kurulurken ORT sağlayıcı DLL'inin `nvinfer_10.dll` bağımlılığını bulamadığını bildirir ("EP Error"), sağlayıcıyı listeden düşürür ve oturumu `['CUDAExecutionProvider', 'CPUExecutionProvider']` ile açar. Bu makinede kurulu TensorRT paketi 11.5.0.63'tür ve DLL'i `nvinfer_11.dll`'dir. Yani bu ORT sürümünün TensorRT sağlayıcısı bu TensorRT sürümüyle çalışmaz. TensorRT 10 kütüphanelerini ayrıca kurmak ya da TensorRT 11'e uygun bir ORT yapısı beklemek çözümdür; ikisi de bu derste denenmedi (ikisi de yeni paket indirmeyi gerektirir). Bu yüzden Bölüm 9'da TensorRT Python API ile ölçtük.

### Sık yapılan hatalar

**Hata 1: İstenen sağlayıcının yüklendiğini varsaymak.** Belirti: kod `providers=["TensorrtExecutionProvider", "CUDAExecutionProvider", ...]` diyor, hata yok, ama gecikme TensorRT'ye benzemiyor. Neden: bu makinede `get_available_providers()` TensorRT'yi listeler, ama sağlayıcı DLL'i `nvinfer_10.dll` ister, kurulu TensorRT 11.5'tir (`nvinfer_11.dll`); ORT "EP Error" yazıp listeden düşürür ve oturum `['CUDAExecutionProvider', 'CPUExecutionProvider']` ile açılır. Kurulu olmayan `OpenVINOExecutionProvider` için hata bile gelmez (oturum `['CPUExecutionProvider']`). Düzeltme: oturum kurulduktan sonra `session.get_providers()`'ı denetle ve beklenenle karşılaştır; ölçüm raporuna yaz.

**Hata 2: Tek düğümün CPU'ya düştüğünü fark etmemek.** Belirti: model "GPU'da" ama gecikme beklenenden yüksek. Neden: `Unique` ve `Det` gibi bir düğümün CUDA çekirdeği yoktur; ORT onu CPU'ya atar ve sınırlara `MemcpyFromHost`/`MemcpyToHost` ekler (Bölüm 7). Düzeltme: profil günlüğünden düğüm başına `provider` alanını say. CPU'ya düşmeyi hata saymak istiyorsan `session.disable_cpu_ep_fallback = 1` kullan ve sağlayıcı listesine CPU'yu *yazma*: CPU listede açıkça varsa bayrakla çakışır (Bölüm 11 çıktısı).

**Hata 3: Ölçüme ısınmadan başlamak.** Belirti: ResNet-50 CUDA, batch 1: "946,7 ms". Neden: ilk koşuda cuDNN algoritma araması (varsayılan `EXHAUSTIVE`) ve bellek ayırma yapılır; üçüncü koşu 5,1 ms, kararlı değer 4,80 ms (Bölüm 6). Düzeltme: en az 3 ısınma koşusu at, sonra medyan al; başlangıç gecikmesi ayrı bir sayıdır, ayrı raporla.

**Hata 4: Eniyilenmiş modeli en yüksek düzeyle yazıp başka makineye götürmek.** Belirti: ORT, `ORT_ENABLE_ALL` ile yazarken "model donanıma özgü eniyilemeler içerebilir" uyarısı basar. Neden: düzen düzeyi NCHWc ve CPU'ya özgü çekirdek adları ekler (Bölüm 3: `ReorderOutput`; ONNX Runtime belgesi: AVX2 ile eniyilenmiş model AVX2 ister, GPU için eniyilenmiş model yalnız CPU'lu makinede koşmaz). Düzeltme: taşınacak dosyayı `ORT_ENABLE_EXTENDED` ile yaz ya da hedef makinede yaz; dosyayı yüklerken `DISABLE_ALL` kullan.

**Hata 5: INT8 modelin hızlı olacağını varsaymak.** Belirti: nicemlenmiş model FP32'den yavaş. Neden: bu makinede QDQ + `int8` etkinleştirme batch 64'te 125,2 ms ile FP32'den (94,0 ms) yavaştı; aynı model QDQ + `uint8` ile 25,5 ms oldu. `quantize_dynamic` bu CNN'de batch 1'de 47,3 ms (FP32: 2,41 ms): `ConvInteger` ve her çağrıda etkinleştirme nicemlemesi. Düzeltme: CNN'de `quantize_static` kullan; hedef donanımda `QuantType` ve `QuantFormat` kombinasyonlarını ölç; doğruluğu ve gecikmeyi birlikte raporla.

**Hata 6: IOBinding'de eşzamanlamayı atlamak.** Belirti: IOBinding ile ölçülen süre gerçekçi olmayacak kadar küçük olabilir. Neden: çıktı GPU'da kaldığı için çağrının dönmesi çıktının hazır olduğunu garanti etmeyebilir; zamanlayıcıyı eşzamanlamadan durdurursan yalnız kuyruğa atmayı ölçersin. Bu derste eşzamanlamasız ölçüm denenmedi; önlem olarak her ölçüm `io.synchronize_outputs()` ile biter ve `copy_outputs_to_cpu()` çıktısı `run` çıktısıyla karşılaştırıldı (Bölüm 8: birebir eşit). Düzeltme: zamanlamayı eşzamanlamadan sonra durdur.

**Hata 7: Yarım noktalarda elle nicemleyiciyi ORT ile eşit sanmak.** Belirti: kendi yazdığın `floor(x/s + 0,5)` nicemleyicisi ORT'den farklı *q* üretir. Neden: ONNX `QuantizeLinear` en yakın çifte yuvarlar: 2,5 → 2, 3,5 → 4 (Bölüm 2: ORT `[0, 2, 2, 4, 0]`, `floor` yolu `[1, 2, 3, 4, 0]`). Düzeltme: `np.round` (aynı kural) kullan ya da doğrudan ORT'nin düğümüyle karşılaştır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir modelin %90'ı paralelleşebilir (*f* = 0,9). Amdahl yasasına göre 8 iş parçacığıyla hızlanma yaklaşık nedir?

a) 8

b) 7,2

c) 4,7

d) 9

**Soru 2.** Bir etkinleştirme tensörünün aralığı [−2, 6]. uint8 asimetrik nicemlemede *s* ve *z* nedir?

a) *s* = 8/255 ≈ 0,0314, *z* = 64

b) *s* = 8/255, *z* = 128

c) *s* = 6/127, *z* = 0

d) *s* = 8/256, *z* = 85

**Soru 3.** ResNet-50, batch 16, 3×224×224 FP32 girdi, ana bellekten GPU'ya kopya hattı ölçülen ≈ 8 GB/s. Yalnız girdi kopyası ne kadar sürer?

a) 0,15 ms

b) 1,2 ms

c) 12 ms

d) 120 ms

**Soru 4.** *s*ₓ = 0,04, `s_w = 0,002`, `s_y = 0,02` için Jacob ve ark.'nın çarpanı *M* = *S*₁*S*₂/*S*₃ normalize biçimde *M* = 2⁻ⁿ*M*₀, *M*₀ ∈ [0,5, 1) olarak yazılırsa *n* ve *M*₀ nedir?

a) *n* = 5, *M*₀ = 0,128

b) *n* = 6, *M*₀ = 0,256

c) *n* = 8, *M*₀ = 1,024

d) *n* = 7, *M*₀ = 0,512

**Soru 5.** Sağlayıcı listesi `["CUDAExecutionProvider", "CPUExecutionProvider"]`. Graf Relu → Unique → Relu; yalnız `Unique`'in CUDA çekirdeği yok. Sağlayıcı sınırını geçen kenar sayısı kaç, araya hangi düğümler girer?

a) 0; hiçbir düğüm girmez, ORT çekirdeği CPU'da çalıştırır ve çıktıyı doğrudan verir

b) 2; `MemcpyToHost` ve `MemcpyFromHost`

c) 1; yalnız `MemcpyToHost`

d) 3; her düğümün girdisine bir kopya

### Kendin yap

1. **Yarım noktada yuvarlama.** Simetrik int8 nicemleme, aralık [−6, 3] (yani max |*x*| = 6). *x* = 3 için *s*, *q*, *x̂* ve hata nedir? **Cevap:**  *s* = 6/127 = 0,047244. *x*/*s* = 3·127/6 = 63,5: tam yarım nokta. En yakın çifte yuvarlama: *q* = 64 (63 değil). *x̂* = 64·0,047244 = 3,0236; hata 0,0236 = *s*/2, sınırın üst ucu. `floor(x/s + 0,5)` de 64 verirdi; ama *x* = 2,5·*s* gibi *x*/*s* = 2,5 noktalarında iki kural ayrışır (Bölüm 2). Kodla sınamak için `QuantizeLinear` modelini *s* = 6/127 ile kur.
2. **Füzyon trafiği.** ResNet-50'nin ilk evrişim çıktısı (64, 112, 112) FP32. Batch 8'de `Conv+Relu` füzyonu kaç bayt bellek trafiği kaldırır? GPU belleği 896 GB/s ise bu trafik kaç ms eder? Sonucu kararlı gecikmeyle (batch 8: Bölüm 8, 5,05 ms IOBinding) kıyasla. **Cevap:**  Ara tensör: 8·64·112·112·4 = 25 690 112 bayt. Yazma + okuma: 2× = 51 380 224 bayt. 51 380 224/(896×10⁹) = 5,7×10⁻⁵ s = 0,057 ms. Bu, 5,05 ms'nin %1,1'idir. Tek füzyonun kazancı küçüktür; 33 evrişim ve diğer ara tensörler boyunca birikir ve çekirdek başlatma yükü de kalkar. Gerçek kazancı bu hesap değil, füzyonlu/füzyonsuz ölçüm verir.
3. **Amdahl'ı ters çöz.** Bölüm 4 çıktısındaki *T*(1) ve *T*(8) değerlerinden paralel oranı *f*'yi bul; *T*(2)'yi tahmin et ve ölçülenle karşılaştır. **Cevap:**  *S*(8) = *T*(1)/*T*(8) = 151,4/37,4 = 4,048. *f* = (1 − 1/4,048)/(1 − 1/8) = 0,7530/0,875 = 0,8605. Tahmin: *S*(2) = 1/(0,1395 + 0,4303) = 1,755, yani *T*(2) ≈ 86,3 ms; ölçülen 71,5 ms. Fark %21. Bu makinede ölçülen *S*(2) = 2,12 doğrusal sınırı aşar; tahmin ile ölçüm arasındaki fark yasanın değil ölçümün sınırıdır. Çözüm: tekrar sayısını artır, makinede başka iş koşmuyorken ölç.

**Medium yazısı fikri.** Başlık: "ONNX Runtime 'GPU'da koşuyor' demek yetmez: `get_providers()` ve profil günlüğü". Üç şekil: (1) Şekil 1 gibi oturum kurma hattı ve sağlayıcı bölümlemesi; (2) `Relu → Unique → Relu` zincirinde Memcpy düğümleri; (3) Şekil 5 gibi CPU / CUDA / IOBinding / TensorRT gecikme sütunları.

## Konu 3: TensorRT motoru: derleme ve katman füzyonu

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0012).** ResNet-50'yi `torch.onnx.export` ile dışa aktarınca grafta kaç düğüm vardır ve `BatchNormalization` düğümü neden görünmez?

**Soru 2 (Ders 0013).** ONNX Runtime'da TensorRT sağlayıcısı bu makinede neden yüklenmedi ve plan önbelleği ne işe yarar?

**Soru 3 (Ders 0001).** Roofline modelinde bir eleman bazlı işlem (ReLU, toplama) neden bellek bant genişliğiyle sınırlıdır ve süresi nasıl kestirilir?

### Neden gerekli

ONNX Runtime (Ders 0013) çalışma zamanında grafı yeniden yazar ve düğümleri çekirdeklere dağıtır. TensorRT farklı bir sözleşme sunar: **derleme ile koşuyu ayırır**. Derleme sırasında hedef GPU'da adaylar tek tek ölçülür, en hızlısı seçilir ve sonuç tek bir dosyaya (*plan*) yazılır. Koşuda yalnız o plan yüklenir. Bu yaklaşımın bedeli ve getirisi bu derste ölçülür:

- **Getiri: füzyon ve çekirdek seçimi.** Bu makinede ResNet-50, batch 32, GPU hesap süresi: TensorRT FP32 10,84 ms, PyTorch FP32 29,34 ms (aynı GPU, aynı girdi; PyTorch'ta TF32 kapalı, TensorRT'te açık: adil kıyas Bölüm 11'de). FP16 motor 3,72 ms. Ölçümler Bölüm 11'dedir.
- **Bedel 1: derleme süresi.** Soğuk derleme 21,9 sn; zamanlama önbelleğiyle 7,4 sn (2,98 kat). Bu süre her model sürümünde ve her GPU modelinde yeniden ödenir.
- **Bedel 2: taşınabilirlik.** TensorRT belgesine göre varsayılan olarak plan yalnız onu derleyen TensorRT sürümünde ve derlendiği aygıt türünde çalışır; plan sürümü ve hesap yeteneğini kaydeder, uyuşmazlıkta yükleme başarısız olur (Engine Compatibility sayfası, "Compatibility Checks"). Bu makinede yalnız bir GPU ve bir sürüm olduğundan bu kural *denenmedi*; belgeden aktarıldı.
- **Bedel 3: şekil sözleşmesi.** Dinamik girdide plan, derleme sırasında verilen (min, opt, max) aralığı için üretilir. Aralık dışı şekil koşulamaz (Bölüm 13).

Not: bu makinede `trtexec` ikilisi yok. Python API'nin eşdeğeri kullanıldı. `trtexec`'in yaptığı üç iş, yani ONNX'ten motor derleme, katman bilgisi dökme ve gecikme/verim ölçme, aşağıda tek tek Python'la yapılır ve komut karşılıkları Bölüm 6'da yazılıdır (çalıştırılmadı).

### Sezgi

TensorRT'yi bir *derleyici* gibi düşün. Girdisi bir ağ tanımıdır, çıktısı hedef GPU için hazır bir ikili plandır. Şekil 1 hattı gösterir. Dört kavramı ayır:

- **Ağ tanımı (`INetworkDefinition`).** ONNX ayrıştırıcısı (`OnnxParser`) grafı TensorRT katmanlarına çevirir. Bu makinede ResNet-50'nin 122 ONNX düğümü 126 ağ katmanı olur (Bölüm 7). TensorRT 11'de ağ *güçlü tiplidir*: her tensörün türünü ağın kendisi taşır; FP16 isteyen FP16 türlü bir model verir. TensorRT belgesine göre (Precision Control sayfası) 11.0'dan beri yalnız güçlü tipli ağlar desteklenir; `FP16` ya da `INT8` oluşturucu bayrağı bu sürümde yoktur (Bölüm 4 çıktısı: paketten okundu).
- **Oluşturucu yapılandırması (`IBuilderConfig`).** Çalışma alanı sınırı, optimizasyon profili, zamanlama önbelleği, ayrıntı düzeyi burada ayarlanır.
- **Plan.** Serileştirilmiş motor: ağırlıklar ve seçilmiş çekirdekler. `Runtime.deserialize_cuda_engine` onu bellekte `ICudaEngine` yapar; her eşzamanlı koşu için ayrı bir `IExecutionContext` açılır.
- **Koşu.** `execute_async_v3(akış)` işi bir CUDA akışına *kuyruğa atar* ve döner. Süre ölçmek için akışı eşzamanlamak sana kalır (Bölüm 11).

![TensorRT iş akışı: ONNX, ayrıştırıcı, ağ tanımı, oluşturucu, plan dosyası, çalışma zamanı, motor, yürütme bağlamı](gorsel/k3-sek-01.png)

*Şekil 1. TensorRT 11 iş akışı. Üst sıra derleme, alt sıra çalışma zamanıdır. Plan, ikisini bağlayan tek üründür. Ağ "güçlü tipli" kurulur; bu derste ağ `create_network(0)` ile açılır ve `flags=1` (STRONGLY\_TYPED) çıkar.*

İkinci düşünce füzyondur. Ayrı çalışan `Conv → BN → ReLU → Add` zincirinde her ara tensör GPU belleğine yazılır ve sonraki çekirdek geri okur. Bu işlemler bellek bant genişliğiyle sınırlıdır (Ders 0001), yani süre baytla orantılıdır. Füzyon bu gidiş-dönüşleri çekirdeğin içine alır. BatchNorm daha da ileri gider: çıkarımda sabit bir ölçek ve kaymadır, o yüzden evrişimin *ağırlığına* katlanır ve çalışma zamanında hiç hesaplanmaz (Bölüm 1).

![Füzyon öncesi ve sonrası: Conv, BatchNorm, Relu ayrı çekirdekler ve bellek gidiş-dönüşü; füzyonda tek çekirdek](gorsel/k3-sek-02.png)

*Şekil 2. Füzyonun mantığı. BatchNorm ağırlığa katlanır (Bölüm 1); ReLU ve artık toplama evrişim çekirdeğinin son adımı olur. Kaç düğümün hangi katmana girdiği Bölüm 9 çıktısındadır.*

Üçüncü düşünce bellektir. Dışa aktarılmış grafta her düğümün çıktısı ayrı bir tensördür; hepsini ayrı tutmak batch 32'de 3228,5 MiB eder. Ama bir tensör yalnız kullanılacağı ana kadar yaşar; sonra belleği başka tensöre verilir. Derleyici bu ömür çizelgesini çıkarır. Bu makinede ölçülen etkinleştirme belleği 245,0 MiB'dir (Bölüm 8).

### Matematik: adım adım

**Gösterim.** *x*: girdi; *w*, *b*: evrişim ağırlığı ve sapması; *z* = *w*\**x* + *b*: evrişim çıktısı (tek çıktı kanalı için). BatchNorm: *μ*, *σ*² hareketli ortalama ve varyans, *γ*, *β* öğrenilen ölçek ve kayma, *ε* küçük sabit. |*t*|: bir tensörün bayt sayısı; *B*: GPU bellek bant genişliği (896 GB/s). `𝒯(l)`: *l* katmanı için aday çekirdek (taktik) kümesi; *t*ₗ(*τ*): *τ* taktiğinin ölçülen süresi; *W*: çalışma alanı sınırı. *M*: ağdaki düğüm sayısı (katman indisi *l*). Kaynaklar: ONNX `BatchNormalization` operatörü tanımı (`https://onnx.ai`); TensorRT Developer Guide (`https://docs.nvidia.com/deeplearning/tensorrt/`). Türetme bu derstedir ve FP64'te kodla doğrulandı (Bölüm 2).

#### 1. BatchNorm'u evrişime katlamak

ONNX `BatchNormalization` çıkarım kipinde şunu hesaplar (kanal başına):

![Formül: y \;=\; \gamma\,\frac{z - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta.](gorsel/k3-form-01.png)

![Türetme kartı: 1. BatchNorm'u evrişime katlamak](gorsel/k3-tur-01.png)

*Türetme kartı: BatchNorm'u evrişime katlamak (adımlar numaralı).*

#### 2. Füzyonun bellek trafiği ve süre sınırı

Ayrı çalışan bir eleman bazlı işlem, girdisini okur (|*t*|) ve çıktısını yazar (|*t*|); bant genişliğiyle sınırlı olduğundan süresi en az

![Formül: t_{\text{eleman}} \;\ge\; \frac{2\,|t|}{B}.](gorsel/k3-form-02.png)

ResNet-50'nin ilk evrişim çıktısı (64, 112, 112) FP32'dir: |*t*| = 64·112·112·4 = 3 211 264 bayt/örnek (Bölüm 2 çıktısı). Batch 32'de |*t*| = 102 760 448 bayt; tek bir ayrı BN ya da ReLU geçişi 2|*t*| = 205 520 896 bayt taşır: 205 520 896/(896×10⁹) = 0,229 ms. Bu tek tensörde iki ek geçiş (BN, ReLU) en az 0,459 ms eder. Bu bir *alt sınırdır* ve ölçülmüş bir "füzyonsuz" süre değildir: bu derste füzyonu kapatan bir motor derlenmedi.

#### 3. Taktik seçimi, çalışma alanı ve zamanlama önbelleği

Her katman *l* için TensorRT aday kümesini `𝒯(l)` kurar, her adayı hedef GPU'da çalıştırıp süresini ölçer ve çalışma alanı sınırına uyanlar arasından en hızlıyı seçer:

![Formül: \tau_l^\star \;=\; \arg\min_{\tau \in \mathcal{T}(l),\ \text{ws}(\tau)\le W} t_l(\tau).](gorsel/k3-form-03.png)

İki sonuç çıkar. (i) Küme boşsa seçim yoktur: derleme "Could not find any implementation" ile düşer. Bölüm 6'da *W* 256 MiB ve altında bu hatayı gördük. (ii) Derleme süresi yaklaşık `Σ_l |𝒯(l)|·t_(ölçüm)` ile büyür. Zamanlama önbelleği `(katman imzası) ↦ (τ^⋆, t)` eşlemesini saklar; aynı imza gelince ölçüm atlanır. Ölçülen: soğuk 21,9 sn, sıcak 7,4 sn.

#### 4. Etkinleştirme belleği: ömre göre yeniden kullanım

Düğümler *i* = 1, …, *M* sırayla koşar. *t* tensörü üretildiği düğümden son tüketildiği düğüme kadar yaşar. *i*. adımda canlı tensörlerin kümesi `𝒞_i` ise, hiçbir yeniden kullanım şeması bundan az bellekle çalışamaz:

![Formül: M_{\text{etk}} \;\ge\; \max_{i}\ \sum_{t\in\mathcal{C}_i} |t|, \qquad M_{\text{ayrı}} = \sum_{t} |t|.](gorsel/k3-form-04.png)

Bu, *aynı grafta* geçerli bir alt sınırdır. TensorRT füzyonla grafı değiştirir (BN ve ReLU çıktıları hiç oluşmaz), bu yüzden onun belleği, orijinal grafın tepe canlı kümesinin altına inebilir. Bölüm 3 ve 8 sayıları bunu gösterir: 3228,5 MiB (hepsi ayrı), 294,0 MiB (orijinal grafın tepe canlı kümesi), 245,0 MiB (motor).

#### 5. Dinamik şekil ve optimizasyon profili

Profil üç şekil verir: *d*ₘᵢₙ ≤ *d*ₒₚₜ ≤ *d*ₘₐₓ. Taktikler *opt* şekilde ölçülür; koşulabilir şekil kümesi *d*ₘᵢₙ ≤ *d* ≤ *d*ₘₐₓ (her boyut için). Bu derste batch için (1, 8, 32) verildi. Batch 33 koşulamaz (Bölüm 13).

#### 6. Üç ayrı süre

Aynı koşu için üç sayı vardır ve karıştırılmaz:

- **GPU hesap süresi** `t_gpu`: CUDA olayları arasındaki süre; yalnız çekirdekler.
- **Uçtan uca gecikme** `L = t_H2D + t_gpu + t_D2H + t_ek`: ana bellekten girdi kopyası, koşu, çıktı kopyası, eşzamanlama. Tek isteğin bekleme süresi budur.
- **Verim** `X = B_(batch)/t`: art arda kuyruğa atılan koşularda görüntü/sn. Kararlı durumda `t → t_gpu` olduğundan `X ≈ B_(batch)/t_gpu`.

### Elle örnek

#### Adım 1: Conv + BatchNorm + ReLU, tek kanal

1×1 evrişim, 2 girdi kanalı, 1 çıktı kanalı: *w* = (2, − 1), *b* = 2. BatchNorm: *γ* = 1,5, *β* = 0,2, *μ* = 1, *σ*² = 3,96, *ε* = 0,04 (elle hesap kolay olsun diye; ResNet'te *ε* = 10⁻⁵). Girdi *x* = (3, 4).

- Evrişim: *z* = 2·3 + (−1)·4 + 2 = 4.
- Ölçek: *s* = 1,5/√(3,96 + 0,04) = 1,5/2 = 0,75.
- BN: *y* = 0,75 (4 − 1) + 0,2 = 2,45. ReLU: 2,45 (pozitif).

#### Adım 2: katlanmış evrişim

- *w*′ = *s* *w* = 0,75·(2, − 1) = (1,5, − 0,75).
- *b*′ = *β* + *s* (*b* − *μ*) = 0,2 + 0,75 (2 − 1) = 0,95.
- *y*′ = 1,5·3 − 0,75·4 + 0,95 = 4,5 − 3 + 0,95 = 2,45. Eşit.

Kod çıktısı (Bölüm 1): `BN(y) = 2.4500`, `y' = 2.4500`, `eşit: True`. ResNet-50'nin gerçek `conv1`+`bn1` çifti FP64'te katlanınca en büyük fark 6,2×10⁻¹⁵ çıktı (Bölüm 2): katlama yuvarlama düzeyinde tam.

#### Adım 3: ömre göre bellek, dört düğümlü zincir

Zincir *t*₀ → *t*₁ → *t*₂ → *t*₃; bayt boyutları 8, 4, 4, 2 KiB; üç düğüm.

- Düğüm 1 koşarken *t*₀ ve *t*₁ canlı: 8 + 4 = 12 KiB.
- Düğüm 2: *t*₁ + *t*₂ = 4 + 4 = 8 KiB. Düğüm 3: *t*₂ + *t*₃ = 4 + 2 = 6 KiB.
- Tepe canlı küme = 12 KiB; hepsi ayrı = 8 + 4 + 4 + 2 = 18 KiB; oran 18/12 = 1,5.

Kod, ResNet-50 grafında aynı algoritmayı koşar (Bölüm 3): hepsi ayrı 3228,5 MiB, tepe canlı küme 294,0 MiB, oran 11,0.

#### Adım 4: bir ayrı eleman bazlı geçişin bant sınırı

İlk evrişim çıktısı, batch 32: |*t*| = 32·3 211 264 = 102 760 448 bayt. Bir geçiş: 2|*t*|/*B* = 205 520 896/(896×10⁹) = 2,29×10⁻⁴ s = 0,229 ms. Tüm ağın ölçülen GPU süresi 10,84 ms'dir; bu tek tensörde BN ve ReLU'nun ayrı geçişi için alt sınır 0,459 ms, toplamın yaklaşık %4, 2'idir. Tek füzyonun kazancı küçüktür; ağ boyunca (49 ReLU, 16 Add, 53 BN) birikir.

### Kod: derleme, motor, füzyon sayımı, ölçüm

Dosya: `asama-8/kod/0014_tensorrt_motor.py`. Dört aşama vardır: `elle` (CPU), `derle`, `olc` (GPU) ve `sekil`. GPU aşamaları `gpu_calistir.py` ile koşar (tek GPU süreci, bellek kapısı); her aşama 10 dakikanın altındadır (derleme dahil). Ders 0012'nin ONNX dışa aktarma yolu (`dynamo=True`) aynen kullanıldı; BatchNorm'lu sürüm için `dynamo=False` ve `TrainingMode.PRESERVE` eklendi. Çalıştırma (cwd = `asama-8`):

```
.venv-gpu\Scripts\python.exe -X utf8 kod\0014_tensorrt_motor.py --asama elle     # Bölüm 1-3
python ..\araclar\gpu_calistir.py .venv-gpu\Scripts\python.exe -X utf8 kod\0014_tensorrt_motor.py --asama derle   # Bölüm 4-7
python ..\araclar\gpu_calistir.py .venv-gpu\Scripts\python.exe -X utf8 kod\0014_tensorrt_motor.py --asama olc     # Bölüm 8-14
.venv-gpu\Scripts\python.exe -X utf8 kod\0014_tensorrt_motor.py --asama sekil     # şekiller
```

**Önemli ölçüm uyarısı.** Bu makinede canlı bir görüntü işleme uygulaması aynı GPU'yu kullanır ve ders betikleri sırayla çalışır. Mutlak milisaniyeler koşudan koşuya değişir. Karşılaştırmalar aynı süreçte, art arda ölçülmüş sayılardır; medyan alınır. Büyük farklar (2-3 kat) yorumlanır, yüzde birkaç farklar yorumlanmaz.

#### Bölüm 1-3: katlama ve bellek ömrü (CPU)

```
def katla(w, b, gam, bet, mu, var, eps):
    """Conv+BN katlama: w' = w*gam/sqrt(var+eps), b' = bet + (b-mu)*gam/sqrt(var+eps)."""
    s = gam / np.sqrt(var + eps)
    return w * s.reshape(-1, *([1] * (w.ndim - 1))), bet + (b - mu) * s
```

```
=== 1. Conv+BatchNorm katlama: elle örnek ===
x=[3.0, 4.0]  w=[2.0, -1.0]  b=2.0
evrişim y = 4.0   s = gam/sqrt(var+eps) = 0.75   BN(y) = (y-mu)*s+bet = 2.4500
katlanmış w' = [1.5, -0.75]  b' = 0.9500   y' = 2.4500   ReLU(y') = 2.4500
eşit: True

=== 2. ResNet-50 conv1+bn1 katlama doğrulaması (FP64) ===
max|BN(conv(x)) - conv'(x)| = 6.217e-15   (FP64, eps=1e-05)
conv1 çıktısı (64, 112, 112): FP32 ara tensör 3211264 bayt/örnek; katlanmazsa BN için 6422528 bayt trafik

=== 3. Ara tensör belleği: hepsi ayrı mı, ömre göre yeniden kullanım mı ===
r50_bn: 179 düğüm, ara tensör 179 adet; hepsi ayrı (32 örnek): 4585.7 MiB; tepe canlı küme: 294.5 MiB  (oran 15.6x)
r50_f32: 122 düğüm, ara tensör 122 adet; hepsi ayrı (32 örnek): 3228.5 MiB; tepe canlı küme: 294.0 MiB  (oran 11.0x)
```

Bölüm 3 aynı grafın ONNX gösterimini `shape_inference` ile boyutlandırır: BatchNorm'lu graf 179, BatchNorm'suz graf 122 ara tensör üretir; tepe canlı küme her ikisinde yaklaşık 294 MiB'dir. BatchNorm'lu grafın "hepsi ayrı" toplamı (4585,7 MiB) bu yüzden daha büyüktür.

#### Bölüm 4-5: ortam, ağ kipi, ayrıştırıcı hatası

`create_network(0)` ile açılan ağın `flags` değeri 1'dir: `STRONGLY_TYPED` açıktır. `BuilderFlag` içinde `FP16` ve `INT8` yoktur; `TF32` vardır ve varsayılan açıktır. Ayrıştırıcıya tanımadığı bir operatör (alan adı `ozel`, operatör `BenimOp`) verince `parse` `False` döner; hata nesnesi düğüm sırasını, adını ve nedenini taşır.

```
=== 4. Ortam ve ağ kipi ===
TensorRT 11.5.0.63  torch 2.15.0+cu132  GPU NVIDIA GeForce RTX 5070 Ti  hesap yeteneği (12, 0)
BuilderFlag içinde FP16/INT8/FP8/OBEY_PRECISION_CONSTRAINTS var mı: {'FP16': False, 'INT8': False, 'FP8': False, 'OBEY_PRECISION_CONSTRAINTS': False, 'TF32': True}
NetworkDefinitionCreationFlag: ['PREFER_AOT_PYTHON_PLUGINS', 'PREFER_JIT_PYTHON_PLUGINS', 'STRONGLY_TYPED']
create_network(0): flags=1  STRONGLY_TYPED açık mı: True
varsayılan çalışma alanı sınırı: 15.89 GiB  optimizasyon düzeyi: 3
BuilderFlag.TF32 varsayılan olarak açık mı: True

=== 5. ONNX ayrıştırıcı: desteklenmeyen düğümü okumak ===
parse sonucu: False  hata sayısı: 1
  hata 0: kod=ErrorCode.INVALID_NODE  düğüm=1 (ozel1, BenimOp)  ileti=creator && "Plugin not found, are the plugin name, version, and namespace correct?"
```

#### Bölüm 6-7: derleme işlevi, çalışma alanı sınırı, zamanlama önbelleği

Aşağıdaki işlev bütün derlemelerin ortak yoludur: ayrıştır, yapılandır (çalışma alanı, ayrıntılı profil bilgisi, isteğe bağlı TF32 kapatma, profil, zamanlama önbelleği), derle, süreyi ölç. Zamanlama önbelleği bayt olarak girer ve bayt olarak çıkar; böylece dosyaya yazılıp sonraki derlemede yeniden kullanılabilir.

```
def derle(yol, onbellek=b"", calisma=2 << 30, profil=PROFIL, tf32=True, girdi=GIRDI, bicim=(3, 224, 224)):
    """ONNX -> serileştirilmiş plan. Döner: (plan baytı, saniye, zamanlama önbelleği baytı, günlük, ayrıştırma düğüm sayısı)."""
    L = Gunluk.olustur()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    if not pr.parse_from_file(yol):
        raise RuntimeError([pr.get_error(i).desc() for i in range(pr.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, calisma)
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if not tf32:
        cfg.clear_flag(trt.BuilderFlag.TF32)
    p = b.create_optimization_profile()
    p.set_shape(girdi, (profil[0], *bicim), (profil[1], *bicim), (profil[2], *bicim))
    cfg.add_optimization_profile(p)
    tc = cfg.create_timing_cache(onbellek)
    cfg.set_timing_cache(tc, False)
    t = time.perf_counter()
    plan = b.build_serialized_network(net, cfg)
    sure = time.perf_counter() - t
    if plan is None:
        raise RuntimeError("derleme başarısız: " + " | ".join(m for s, m in L.kayit if s <= 1)[:300])
    return bytes(plan), sure, bytes(tc.serialize()), L, net.num_layers
```

`trtexec` karşılıkları (bu makinede *çalıştırılmadı*, ikili yok; belge adı: TensorRT Developer Guide): `trtexec --onnx=model.onnx --minShapes=girdi:1x3x224x224 --optShapes=girdi:8x3x224x224 --maxShapes=girdi:32x3x224x224 --memPoolSize=workspace:2048 --timingCacheFile=zaman.cache --saveEngine=model.plan --dumpLayerInfo --profilingVerbosity=detailed`. Yukarıdaki `derle` işlevi bunun Python eşdeğeridir; `Motor` ve `gpu_suresi`/`uctan_uca` ise `trtexec`'in ölçüm kısmını (GPU hesap süresi, uçtan uca gecikme, verim ayrı raporlanır) yerine getirir.

```
=== 6. Çalışma alanı sınırı: ResNet-50 layer1 (3 bloklu), batch 1-8-32 profili ===
çalışma alanı  2 GiB: derleme  12.5 sn  plan  0.92 MiB  katman 13  batch 32 GPU süresi 2.865 ms
çalışma alanı 256 MiB: HATA derleme başarısız: IBuilder::buildSerializedNetwork: Error Code 10: Internal Error (Could not find any implementation for node {ForeignNode[/0/downsample/downsample.0/Conv.../2/relu_2/Relu]}. In nvinf
çalışma alanı 64 MiB: HATA derleme başarısız: IBuilder::buildSerializedNetwork: Error Code 10: Internal Error (Could not find any implementation for node {ForeignNode[/0/downsample/downsample.0/Conv.../2/relu_2/Relu]}. In nvinf
çalışma alanı 16 MiB: HATA derleme başarısız: IBuilder::buildSerializedNetwork: Error Code 10: Internal Error (Could not find any implementation for node {ForeignNode[/0/downsample/downsample.0/Conv.../2/relu_2/Relu]}. In nvinf
çalışma alanı  1 MiB: HATA derleme başarısız: IBuilder::buildSerializedNetwork: Error Code 10: Internal Error (Could not find any implementation for node {ForeignNode[/0/downsample/downsample.0/Conv.../2/relu_2/Relu]}. In nvinf

=== 7. ResNet-50 derlemesi: zamanlama önbelleği, BN'li ve FP16 ===
f32_soguk  ONNX r50_f32: 122 düğüm -> ağ 126 katman; derleme   21.9 sn; plan   97.7 MiB; önbellek   24.3 KiB; günlük iletisi (ciddiyet:adet) {2: 1, 3: 28, 4: 4575}
           günlük: orijinal 126 katman -> Myelin sonrası 1; geçişler {'ReduceToPoolingFusion': 1, 'ConstShuffleFusion': 1}; etkinleştirme belleği 245.0 MiB; ağırlık 97.4 MiB; derleyici arka ucu True
f32_sicak  ONNX r50_f32: 122 düğüm -> ağ 126 katman; derleme    7.4 sn; plan   97.7 MiB; önbellek   24.3 KiB; günlük iletisi (ciddiyet:adet) {2: 1, 3: 28, 4: 2762}
           günlük: orijinal 126 katman -> Myelin sonrası 1; geçişler {'ReduceToPoolingFusion': 1, 'ConstShuffleFusion': 1}; etkinleştirme belleği 245.0 MiB; ağırlık 97.4 MiB; derleyici arka ucu True
bn_sicak   ONNX r50_bn: 179 düğüm -> ağ 281 katman; derleme   10.1 sn; plan   97.7 MiB; önbellek   32.1 KiB; günlük iletisi (ciddiyet:adet) {2: 1, 3: 28, 4: 5328}
           günlük: orijinal 259 katman -> Myelin sonrası 1; geçişler {'IdentityToCastTransform': 4, 'ConstShuffleFusion': 13, 'ConvScaleFusion': 49, 'ReduceToPoolingFusion': 1}; etkinleştirme belleği 245.0 MiB; ağırlık 97.4 MiB; derleyici arka ucu True
f16_soguk  ONNX r50_f16: 122 düğüm -> ağ 126 katman; derleme   28.5 sn; plan   49.2 MiB; önbellek   27.1 KiB; günlük iletisi (ciddiyet:adet) {2: 1, 3: 28, 4: 4604}
           günlük: orijinal 126 katman -> Myelin sonrası 1; geçişler {'ReduceToPoolingFusion': 1, 'ConstShuffleFusion': 1}; etkinleştirme belleği 134.8 MiB; ağırlık 48.7 MiB; derleyici arka ucu True
f32_tf32yok ONNX r50_f32: 122 düğüm -> ağ 126 katman; derleme   19.3 sn; plan   98.2 MiB; önbellek  103.0 KiB; günlük iletisi (ciddiyet:adet) {2: 1, 3: 28, 4: 4237}
           günlük: orijinal 126 katman -> Myelin sonrası 1; geçişler {'ReduceToPoolingFusion': 1, 'ConstShuffleFusion': 1}; etkinleştirme belleği 269.5 MiB; ağırlık 97.4 MiB; derleyici arka ucu True
soğuk/sıcak oran (FP32): 2.98
```

Sayıları oku. (1) Çalışma alanı: ResNet-50'nin 3 bloklu `layer1` parçası 2 GiB sınırında derlendi; 256, 64, 16 ve 1 MiB'de *hiç* derlenmedi ("Could not find any implementation"). Eşik 256 MiB ile 2 GiB arasındadır; tam değeri aramadık. Nedeni bu derste doğrulanmadı; makul açıklama: bu motor kümesi (ForeignNode) ara tensörlerini çalışma alanından alır ve batch 32'de `layer1` tensörleri (256 kanal, 56×56, ≈ 98 MiB her biri) birkaçı birlikte 256 MiB'ı aşar. Sınır küçültmek derlemeyi hızlandırmaz, yalnız başarısız kılabilir; varsayılan 15,89 GiB (Bölüm 4) bu yüzden bırakılır ya da en az ağın etkinleştirme belleği kadar verilir. (2) Zamanlama önbelleği: FP32 soğuk 21,9 sn, aynı modeli önbellekle 7,4 sn (2,98 kat). (3) BatchNorm'lu 179 düğümlü ONNX de önbellekle 10,1 sn'de derlendi ve *aynı büyüklükte plan* (97,7 MiB) verdi: BN ağırlığa katlandı. (4) FP16 plan 49,2 MiB'dir: ağırlıklar yarıya indi. (5) TF32 kapalı FP32 planı 98,2 MiB ve 67 katmandır; TF32'li planda 58 katman vardır (Bölüm 8).

#### Bölüm 8: motoru yüklemek ve koşturmak

`Motor` sınıfı planı yükler (`deserialize_cuda_engine`), yürütme bağlamını açar, girdi şeklini `set_input_shape` ile bildirir ve girdi/çıktı tamponlarının adreslerini `set_tensor_address` ile verir. Tamponlar torch CUDA tensörleridir; böylece ayrıca bir CUDA bağı gerekmez. `kos` yalnız kuyruğa atar; `cikarim` ise kopyalar, koşar ve akışı eşzamanlar.

```
class Motor:
    """Planı yükler; tek profil, tek akış; girdi/çıktı tamponları torch CUDA tensörüdür."""

    def __init__(self, plan, girdi=GIRDI, cikti=CIKTI_AD):
        self.L = Gunluk.olustur()
        self.rt = trt.Runtime(self.L)
        t = time.perf_counter()
        self.eng = self.rt.deserialize_cuda_engine(plan)
        self.yukleme_sn = time.perf_counter() - t
        self.ctx = self.eng.create_execution_context()
        self.girdi, self.cikti = girdi, cikti
        self.akis = torch.cuda.Stream()
        self.tip = {trt.float32: torch.float32, trt.float16: torch.float16}[self.eng.get_tensor_dtype(girdi)]

    def hazirla(self, batch, bicim=(3, 224, 224)):
        self.ctx.set_input_shape(self.girdi, (batch, *bicim))
        cs = tuple(self.ctx.get_tensor_shape(self.cikti))
        self.x = torch.empty((batch, *bicim), device="cuda", dtype=self.tip)
        self.y = torch.empty(cs, device="cuda", dtype=self.tip)
        self.ctx.set_tensor_address(self.girdi, self.x.data_ptr())
        self.ctx.set_tensor_address(self.cikti, self.y.data_ptr())

    def kos(self):
        """Yalnız kuyruğa atar (girdi self.x içinde, GPU'da)."""
        ok = self.ctx.execute_async_v3(self.akis.cuda_stream)
        assert ok, "execute_async_v3 başarısız"

    def cikarim(self, x_gpu):
        self.x.copy_(x_gpu)
        self.akis.wait_stream(torch.cuda.current_stream())
        self.kos()
        self.akis.synchronize()
        return self.y.float().clone()
```

```
=== 8. Motor özeti (trtexec yerine Python API) ===
f32  plan   97.7 MiB  yükleme   30.1 ms  girdi tipi DataType.FLOAT  profil min/opt/max (1, 3, 224, 224)/(8, 3, 224, 224)/(32, 3, 224, 224)  ONNX düğüm 122 -> motor katmanı 58  etkinleştirme belleği (max profil) 245.0 MiB  donanım uyumluluğu HardwareCompatibilityLevel.NONE
bn   plan   97.7 MiB  yükleme   11.7 ms  girdi tipi DataType.FLOAT  profil min/opt/max (1, 3, 224, 224)/(8, 3, 224, 224)/(32, 3, 224, 224)  ONNX düğüm 179 -> motor katmanı 58  etkinleştirme belleği (max profil) 245.0 MiB  donanım uyumluluğu HardwareCompatibilityLevel.NONE
f16  plan   49.2 MiB  yükleme    9.6 ms  girdi tipi DataType.HALF  profil min/opt/max (1, 3, 224, 224)/(8, 3, 224, 224)/(32, 3, 224, 224)  ONNX düğüm 122 -> motor katmanı 58  etkinleştirme belleği (max profil) 134.8 MiB  donanım uyumluluğu HardwareCompatibilityLevel.NONE
f32n plan   98.2 MiB  yükleme   17.7 ms  girdi tipi DataType.FLOAT  profil min/opt/max (1, 3, 224, 224)/(8, 3, 224, 224)/(32, 3, 224, 224)  ONNX düğüm 122 -> motor katmanı 67  etkinleştirme belleği (max profil) 269.5 MiB  donanım uyumluluğu HardwareCompatibilityLevel.NONE
karşılaştırma (batch 32, FP32): ara tensörlerin hepsi ayrı 3228.5 MiB, tepe canlı küme 294.0 MiB, motor f32 245.0 MiB
```

Okuma: tüm motorlarda 122 (ya da 179) düğüm **58 katmana** iner; TF32'siz FP32 motorda 67 katmandır. Etkinleştirme belleği FP32'de 245,0 MiB, FP16'da 134,8 MiB; ilkini Bölüm 3'ün 3228,5 MiB ve 294,0 MiB sayılarıyla kıyasla. `hardware_compatibility_level = NONE`: plan varsayılan taşınabilirlik ayarındadır (aygıta ve sürüme bağlı).

#### Bölüm 9: katman bilgisinden füzyon sayımı

`engine.create_engine_inspector().get_engine_information(JSON)` katman listesini verir (profil ayrıntısı `DETAILED` olduğu için). Her katman adı, o katmana giren ONNX düğümlerini " + " ile birleştirir. İşlev adı kesip işlem türünü çıkarır ve desenleri sayar. `trtexec --dumpLayerInfo` aynı bilgiyi döker.

```
def ad_op(segment):
    """'/layer1/layer1.0/conv1/Conv_3' -> 'Conv'; 'node_Conv_5' -> 'Conv'."""
    son = segment.strip().split("/")[-1]
    son = re.sub(r"_\d+$", "", son)
    for op in ("BatchNormalization", "Conv", "Relu", "Add", "MaxPool", "GlobalAveragePool", "ReduceMean",
               "Flatten", "Reshape", "Gemm", "Identity"):
        if op in son:
            return op
    return son
```

```
def katman_ozeti(eng):
    """Motor katman bilgisi (JSON): katman listesi ve füzyon sayımı."""
    ins = eng.create_engine_inspector()
    bilgi = json.loads(ins.get_engine_information(trt.LayerInformationFormat.JSON))
    katman = bilgi["Layers"]
    adlar = [k["Name"] if isinstance(k, dict) else k for k in katman]
    tip = collections.Counter((k.get("LayerType") or k.get("ParameterType") or "?") if isinstance(k, dict) else "?"
                              for k in katman)
    yeniden = [a for a in adlar if a.startswith("Reformatting")]
    asil = [a for a in adlar if not a.startswith("Reformatting")]
    desen = collections.Counter(tuple(ad_op(s) for s in a.split(" + ")) for a in asil)
    return adlar, asil, yeniden, tip, desen, katman
```

```
=== 9. Katman bilgisi ve füzyon (engine inspector, DETAILED) ===
[bn] motor katmanı 58 (yeniden biçimleme 0); ONNX düğüm 179; füzyonlu katman (ad içinde ' + ') 49; katman adlarında geçen ONNX düğümü 107
     katman türleri: {'correlation': 53, 'shape_call': 1, 'kgen': 1, 'maxpool': 1, 'avgpool': 1, 'gemm': 1}
      49 x Conv + BatchNormalization
       4 x Conv
       1 x __mye2610_0_myl0
       1 x __myl_Move_myl0
       1 x MaxPool
       1 x GlobalAveragePool
     ilk 6 katman adı: ['__mye2610_0_myl0_0', '__myl_Move_myl0_1', '/conv1/Conv + /bn1/BatchNormalization_myl0_2', '/maxpool/MaxPool_myl0_3', '/layer1/layer1.0/conv1/Conv + /layer1/layer1.0/bn1/BatchNormalization_', '/layer1/layer1.0/conv2/Conv + /layer1/layer1.0/bn2/BatchNormalization_']
[f32] motor katmanı 58 (yeniden biçimleme 0); ONNX düğüm 122; füzyonlu katman (ad içinde ' + ') 0; katman adlarında geçen ONNX düğümü 58
     katman türleri: {'correlation': 53, 'shape_call': 1, 'kgen': 1, 'maxpool': 1, 'avgpool': 1, 'gemm': 1}
      53 x Conv
       1 x __mye2229_0_myl0
       1 x __myl_Move_myl0
       1 x node_max_pool2d_myl0
       1 x node_mean_myl0
       1 x node_linear_myl0
     ilk 6 katman adı: ['__mye2229_0_myl0_0', '__myl_Move_myl0_1', 'node_Conv_754_myl0_2', 'node_max_pool2d_myl0_3', 'node_Conv_756_myl0_4', 'node_Conv_758_myl0_5']
     ONNX işlem türleri: {'Conv': 53, 'Relu': 49, 'MaxPool': 1, 'Add': 16, 'ReduceMean': 1, 'Reshape': 1, 'Gemm': 1}  -> Conv+MaxPool+ReduceMean+Gemm dışında kalan 66 düğümün adı hiçbir katmanda geçmez
[f16] motor katmanı 58 (yeniden biçimleme 0); ONNX düğüm 122; füzyonlu katman (ad içinde ' + ') 0; katman adlarında geçen ONNX düğümü 58
     katman türleri: {'correlation': 53, 'shape_call': 1, 'kgen': 1, 'maxpool': 1, 'avgpool': 1, 'gemm': 1}
      53 x Conv
       1 x __mye2229_0_myl0
       1 x __myl_MoveReplConc_myl0
       1 x node_max_pool2d_myl0
       1 x node_mean_myl0
       1 x node_linear_myl0
```

Bulgular, sırayla:

- **122 düğüm → 58 katman.** 53 Conv, 1 MaxPool, 1 ortalama (`node_mean`), 1 Gemm ve 2 yardımcı katman. 66 düğüm (49 Relu + 16 Add + 1 Reshape) hiçbir katman adında geçmez: bunlar evrişim çekirdeklerine ya da komşu katmanlara gömülmüştür. Bu çıkarım adlardan ve sayıdan yapıldı; çekirdeğin içi bu derste açılmadı. Doğrulama dolaylıdır: çıktı PyTorch ile uyuşur (Bölüm 10).
- **BatchNorm'lu graf (179 düğüm):** 49 katmanın adı `Conv + BatchNormalization`. Derleme günlüğü (Bölüm 7) 49 kez `ConvScaleFusion` geçişi çalıştığını söyler: "Fusing conv with BatchNormalization". Dört `downsample` evrişiminin adında BN geçmez; BN yine ortadan kalkmıştır (179 → 58, çıktı BN'siz modelle 5,4×10⁻³ içinde). Hangi geçişin dördünü aldığı günlükten çıkmadı; tahmin yazmıyorum.
- **"Myelin sonrası 1 katman".** Bölüm 7 günlüğünde derleyici arka ucu ağın tamamını önce tek düğüme (`ForeignNode`) çevirir, sonra içinde çekirdek üretir. Bu yüzden katman adları `node_Conv_754_myl0_2` gibidir ve füzyon kararları ad listesinden okunur, ayrı bir `Conv+Relu` adı aranmaz.
- **FP16 motorda desen aynıdır** (58 katman): füzyon türe bağlı değildir; plan boyutu yarıya iner.

#### Bölüm 10: PyTorch ile sayısal karşılaştırma

64 CIFAR-10 test görüntüsü 224×224'e büyütülüp ImageNet istatistikleriyle normalize edildi (ImageNet bu makinede yok; amaç doğruluk ölçmek değil, iki hesabın aynı çıktıyı verdiğini göstermek). Referans: PyTorch FP32, TF32 kapalı, GPU. Karşılaştırma ölçüsü: en büyük ve ortalama mutlak logit farkı; ilk sınıf (top-1) aynılığı; ilk 5 sınıfın *kümesi* aynılığı.

```
=== 10. Sayısal karşılaştırma: PyTorch FP32 (TF32 kapalı, GPU) ile ===
TensorRT f32                 max|Δlogit| 2.87e-02  ort|Δlogit| 2.68e-03  top-1 aynı %100.0  top-5 kümesi aynı %100.0  (logit aralığı -8.7..18.8)
TensorRT f32n                max|Δlogit| 2.48e-05  ort|Δlogit| 3.12e-06  top-1 aynı %100.0  top-5 kümesi aynı %100.0  (logit aralığı -8.7..18.8)
TensorRT bn                  max|Δlogit| 3.10e-02  ort|Δlogit| 2.68e-03  top-1 aynı %100.0  top-5 kümesi aynı %100.0  (logit aralığı -8.7..18.8)
TensorRT bn - TensorRT f32   max|Δlogit| 5.41e-03
TensorRT f16                 max|Δlogit| 7.04e-02  ort|Δlogit| 6.35e-03  top-1 aynı %100.0  top-5 kümesi aynı %98.4  (logit aralığı -8.7..18.8)
PyTorch FP16                 max|Δlogit| 4.94e-02  ort|Δlogit| 3.95e-03  top-1 aynı %100.0  top-5 kümesi aynı %98.4  (logit aralığı -8.7..18.8)
```

Sayıları oku. Varsayılan FP32 motor (TF32 açık) referanstan en çok 2,87×10⁻² sapar; TF32'yi kapatınca 2,48×10⁻⁵, yani ≈ 1000 kat küçülür. Fark, TF32'nin 10 bitlik mantisinden gelir; bu açıklama farkın büyüklüğüyle uyumludur (kapatmanın etkisi doğrudan ölçüldü). Top-1 tüm motorlarda %100 aynıdır. FP16 motor top-5 kümesinde 64 görüntünün birinde ayrışır (%98,4); PyTorch FP16 de aynı değeri verir, yani bu FP16'nın doğası, TensorRT'nin hatası değil. BatchNorm'lu motor ile BN'siz motor arasındaki fark 5,4×10⁻³: iki ayrı katlama yolu (derleyici katlaması, dışa aktarıcı katlaması), TF32 düzeyinde uyuşur.

#### Bölüm 11: gecikme, GPU hesap süresi, verim

`gpu_suresi` yalnız çekirdekleri CUDA olaylarıyla ölçer; `uctan_uca` ana bellekten kopyayı ve çıktı kopyasını da içerir; `surekli_verim` koşuları art arda kuyruğa atıp sonunda bir kez eşzamanlar. PyTorch için `torch_sure` aynı olay yöntemini kullanır.

```
def gpu_suresi(motor, tekrar=100, isinma=20):
    """GPU hesap süresi (ms): yalnız çekirdekler, CUDA olayları arasında; medyan."""
    sure = []
    for i in range(isinma + tekrar):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(motor.akis)
        motor.kos()
        e1.record(motor.akis)
        motor.akis.synchronize()
        if i >= isinma:
            sure.append(e0.elapsed_time(e1))
    return statistics.median(sure)
```

```
def uctan_uca(motor, x_ana, tekrar=100, isinma=20):
    """Gecikme (ms): ana bellekten girdi kopyası + kuyruğa atma + çıktı kopyası + eşzamanlama; medyan."""
    sure = []
    x_pin = x_ana.to(motor.tip).pin_memory()
    y_pin = torch.empty(motor.y.shape, dtype=motor.tip).pin_memory()
    for i in range(isinma + tekrar):
        t = time.perf_counter()
        with torch.cuda.stream(motor.akis):
            motor.x.copy_(x_pin, non_blocking=True)
            motor.kos()
            y_pin.copy_(motor.y, non_blocking=True)
        motor.akis.synchronize()
        if i >= isinma:
            sure.append((time.perf_counter() - t) * 1e3)
    return statistics.median(sure)
```

```
=== 11. Gecikme, GPU hesap süresi, verim (medyan; 100 koşu, 20 ısınma) ===
                 batch    GPU ms  uçtan uca ms  sürekli ms  görüntü/sn
TensorRT f32         1     1.696         2.539       2.169         461
TensorRT f32n        1     2.735         3.411       2.904         344
TensorRT bn          1     2.117         2.652       2.127         470
TensorRT f16         1     1.529         2.010       1.922         520
torch fp32           1     6.152             -           -         163
torch fp16           1    14.435             -           -          69
TensorRT f32        32    10.837        12.448      11.205        2856
TensorRT f32n       32    15.276        16.690      15.513        2063
TensorRT bn         32    10.906        12.569      11.318        2827
TensorRT f16        32     3.716         4.775       3.859        8292
torch fp32          32    29.336             -           -        1091
torch fp16          32    14.511             -           -        2205
torch fp32 TF32     32    25.272             -           -        1266
```

![ResNet-50: ONNX düğüm sayısı ve motor katman sayısı; GPU hesap süresi](gorsel/k3-sek-03.png)

*Şekil 3. Sol: derleme öncesi düğüm sayısı ve sonrası motor katman sayısı (üç ONNX sürümü, hepsi 58). Sağ: GPU hesap süresi, batch 1 ve 32, log ölçek.*

Sayıları oku (batch 32). TensorRT FP32 10,84 ms; PyTorch FP32 29,34 ms: 29, 34/10, 84 = 2, 71 kat. Bu kıyas adil değildir: TensorRT FP32 motorda TF32 açıktır, PyTorch referansında kapalıdır. PyTorch'ta TF32'yi açınca süre 25,27 ms olur; adil oran 25,27/10, 84 = 2, 33 kat. TF32 kapalı TensorRT 15,28 ms, yani TF32 açıkken 15, 28/10, 84 = 1, 41 kat hızlı; bunun bedeli Bölüm 10'daki sapmadır. FP16 motor 3,72 ms, FP32'den 10, 84/3, 72 = 2, 92 kat hızlı. PyTorch FP16 14,51 ms: TensorRT FP16 onun 14,51/3, 72 = 3, 91 katı hızlıdır.

Üç süre farklıdır. Batch 32 FP32: GPU hesap süresi 10,84 ms; uçtan uca gecikme 12,45 ms (fark 1,61 ms: girdi kopyası 32·3·224·224·4 = 19,3 MB ve çıktı kopyası); art arda koşuda koşu başına 11,21 ms. Verim: GPU süresinden 32/0, 01084 sn = 2953 görüntü/sn; uçtan uca gecikmeden 32/0, 01245 = 2571; ölçülen sürekli verim 2856. Bir kullanıcıya "motor 2953 görüntü/sn" demek, her isteğin kopya ve eşzamanlama bedelini saklar. Batch 1'de bu üç sayı yakındır (1,70 / 2,54 / 2,17 ms) ve küçük batch'te iş çok kısa olduğundan koşular arasındaki değişim büyüktür; PyTorch FP16'nın batch 1'de FP32'den yavaş çıkması (14,43 ms ve 6,15 ms) bu paylaşılan GPU'da tekrar edilmedi, yorum yapılmaz.

#### Bölüm 12-14: katman profili, dinamik şekil sınırı, bellek

`IProfiler` arayüzü her katman için süre bildirir (`trtexec`'in katman profili aynı mekanizmadır). Profilleyiciyle koşu hafif yavaşlar: katman süreleri toplamı profilsiz GPU süresinden büyük çıkar.

```
=== 12. Katman profili: IProfiler (batch 32, FP32 motor) ===
profilli koşuda katman sayısı 58; katman süreleri toplamı 11.096 ms; profilsiz GPU süresi 10.837 ms
   0.688 ms  % 6.2  node_Conv_770_myl0_11
   0.571 ms  % 5.1  node_Conv_842_myl0_47
   0.390 ms  % 3.5  node_Conv_774_myl0_13
   0.334 ms  % 3.0  node_Conv_812_myl0_32
   0.324 ms  % 2.9  node_Conv_772_myl0_12
adında Conv geçen katmanların payı: %97.3; diğer: %2.7

=== 13. Dinamik şekil: profil sınırı ===
set_input_shape batch 32: sonuç True  motor günlüğü: []
set_input_shape batch 33: sonuç False  motor günlüğü: ['IExecutionContext::setInputShape: Error Code 3: API Usage Error (Parameter check failed, condition: satisfyProfile. Set dimension [33,3,224,224] for tensor girdi does not satisfy a']
set_input_shape batch 64: sonuç False  motor günlüğü: ['IExecutionContext::setInputShape: Error Code 3: API Usage Error (Parameter check failed, condition: satisfyProfile. Set dimension [64,3,224,224] for tensor girdi does not satisfy a']

=== 14. Bellek ===
torch tepe ayrılan bellek (bu süreç, torch tamponları): 0.54 GiB
şekiller: 0014_fuzyon_gecikme.png, 0014_derleme_calisma_alani.png
```

![Zamanlama önbelleğiyle derleme süresi; çalışma alanı sınırının layer1 koşusuna etkisi](gorsel/k3-sek-04.png)

*Şekil 4. Sol: derleme süreleri (soğuk, önbellekle sıcak, BatchNorm'lu, FP16). Sağ: çalışma alanı sınırı; yalnız 2 GiB başarıyla derlendi, diğer sınırlar çıkarılmadı (çubuk yok).*

Okuma. (1) 58 katmanın toplamı 11,10 ms; profilsiz GPU süresi 10,84 ms: profilleyici %2, 4 ek yük getirir; profil süresini mutlak gecikme saymak yanlıştır, katmanların *sırasını* bulmak içindir. (2) Adında Conv geçen katmanlar toplamın %97, 3'ini alır; en yavaş katman %6'dır: süre ağ boyunca yayılmıştır, tek bir "darboğaz katman" yoktur. Katman adında Conv geçmesi, çekirdeğin ReLU ve Add'i de içerdiği anlamına gelir (Bölüm 9). (3) Dinamik şekil: `set_input_shape` profil dışında `False` döner ve motor günlüğüne "does not satisfy" yazar; *istisna atmaz*. Dönüş değerine bakmayan kod, bir sonraki `execute_async_v3`'te belirsiz hatayla karşılaşır.

### Sık yapılan hatalar

**Hata 1: FP16 için bayrak aramak.** Belirti: eski örnekteki `config.set_flag(trt.BuilderFlag.FP16)` bu sürümde `AttributeError` verir. Neden: TensorRT 11.5'te `BuilderFlag` içinde `FP16`, `INT8`, `FP8` yoktur (Bölüm 4); ağ güçlü tiplidir. Düzeltme: FP16 türlü ONNX üret (bu derste `modeli.half()` ile dışa aktarıldı, plan 49,2 MiB oldu). TF32 ise hâlâ bir bayraktır ve varsayılan açıktır; kapatmak doğruluğu ≈ 1000 kat iyileştirir, hızı 1, 41 kat düşürür (Bölüm 10-11).

**Hata 2: Profil dışı şekil ve yoksayılan dönüş değeri.** Belirti: batch 33 ile koşu garip hatayla düşer. Neden: profil (1, 8, 32)'dir; `set_input_shape((33,...))` `False` döner ve yalnız motor günlüğüne yazar (Bölüm 13). Düzeltme: dönüş değerini denetle (`assert ctx.set_input_shape(...)`); profili gerçek üst sınıra göre kur; opt şekli en sık görülen batch'e koy (taktikler opt şekilde ölçülür).

**Hata 3: Çalışma alanını küçültüp "bellek tasarrufu" beklemek.** Belirti: derleme "Could not find any implementation for node" ile düşer. Neden: ResNet-50 `layer1` parçası 2 GiB sınırında derlendi, 256 MiB ve altında hiçbir sınırda derlenmedi (Bölüm 6). Sınır, *derleme sırasında* taktiklerin kullanabileceği belleği kısıtlar; çalışma belleğini küçültmenin yolu değildir (o, etkinleştirme belleğidir: ağın tamamı için 245,0 MiB). Düzeltme: varsayılanı (15,89 GiB) kullan ya da ağın etkinleştirme belleğinin üstünde bir sınır ver.

**Hata 4: Füzyonu katman adlarında Conv + Relu arayıp "füzyon yok" demek.** Belirti: BN'siz ONNX'ten derlenmiş motorun katman listesinde yalnız `node_Conv_754_myl0_2` gibi adlar vardır; hiçbir adda Relu ya da Add geçmez. Neden: TensorRT 11'in derleyici arka ucu ağı tek düğüme çevirip içinde çekirdek üretir; 49 Relu ve 16 Add evrişim çekirdeklerine gömülür (122 düğüm → 58 katman, Bölüm 9). Düzeltme: füzyonu *sayıyla* doğrula: ONNX düğüm sayısı, motor katman sayısı, `Conv + BatchNormalization` adlı katman sayısı ve derleme günlüğündeki `ConvScaleFusion` sayısı; son olarak çıktıyı referansla karşılaştır.

**Hata 5: Soğuk derleme süresini sürekli maliyet saymak (ya da tersi).** Belirti: CI'da derleme 22 sn, yerelde 7 sn. Neden: zamanlama önbelleği taktik ölçümlerini saklar; yalnız aynı imzalı katmanlarda işe yarar: BatchNorm'lu ONNX önbellekle 10,1 sn, TF32 kapalı model 19,3 sn sürdü (taktikler başka). Düzeltme: önbellek dosyasını model ve TensorRT sürümü başına sakla; önbelleğin GPU modeline ve sürüme bağlı olduğunu unutma.

**Hata 6: Planı başka GPU'ya ya da başka TensorRT sürümüne taşımak.** Belirti: dağıtımda plan yüklenmez. Neden: TensorRT belgesine göre plan, sürümü ve hesap yeteneğini kaydeder; varsayılan olarak yalnız derlendiği sürümde ve aygıt türünde çalışır (Engine Compatibility sayfası). Bu makinede ikinci bir GPU ya da sürüm olmadığından kural *denenmedi*. Düzeltme: planı hedef GPU'da ve hedef sürümde derle; ya da belgedeki donanım/sürüm uyumluluğu seçeneklerini bilerek kullan (daha yavaş olabilir).

**Hata 7: Eşzamanlamadan süre ölçmek ve profil süresini gecikme saymak.** Belirti: gecikme gerçek dışı küçük ya da büyük. Neden: `execute_async_v3` kuyruğa atıp döner; akışı eşzamanlamadan zamanlayıcıyı durdurursan yalnız kuyruğa atmayı ölçersin. `IProfiler` ile koşu da kendi yükünü ekler (katman toplamı 11,10 ms, profilsiz 10,84 ms). Düzeltme: her ölçüm `akis.synchronize()` ile biter; GPU süresi için CUDA olayı, uçtan uca için kopyalar dahil ana saat kullan; ikisini ayrı raporla.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir evrişim: *w* = (2, −1), *b* = 2. BatchNorm: *γ* = 1,5, *β* = 0,2, *μ* = 1, *σ*² + *ε* = 4. Girdi *x* = (1, 2). BN'li zincirin çıktısı (ReLU'dan önce) nedir?

a) 0,95

b) 2,45

c) 0,2

d) 1,7

**Soru 2.** TensorRT 11.5'te bir ResNet-50'nin FP16 motorunu elde etmenin doğru yolu hangisidir?

a) FP16 türlü bir ONNX modeli verip güçlü tipli ağ olarak derlemek

b) `config.set_flag(trt.BuilderFlag.FP16)` çağırmak

c) `create_network(0)` yerine `create_network(FP16)` çağırmak

d) Planı derleyip `engine.precision = FP16` atamak

**Soru 3.** ResNet-50'nin `layer1` çıkışı (256, 56, 56) FP32. Batch 8'de bu tensör için *ayrı* bir eleman bazlı BN geçişinin bant sınırı alt değeri nedir (*B* = 896 GB/s)?

a) 0,057 ms

b) 0,029 ms

c) 0,46 ms

d) 5,7 ms

**Soru 4.** Plan, RTX 5070 Ti'de (hesap yeteneği 12,0) varsayılan ayarlarla (`hardware_compatibility_level = NONE`, sürüm uyumluluğu kapalı) derlendi. Aynı TensorRT sürümünün kurulu olduğu, hesap yeteneği 8,9 olan başka bir GPU'ya götürülürse ne beklenir?

a) Yükleme başarısız olur: plan sürümü ve hesap yeteneğini kaydeder, uyuşmazlıkta `deserialize` hata verir

b) Plan sessizce yeniden derlenir

c) Plan çalışır, yalnız daha yavaş olur

d) Plan yalnız FP16 katmanlarda çalışır

**Soru 5.** Batch 32, FP32 motor: GPU hesap süresi 10,84 ms, uçtan uca gecikme 12,45 ms. "Motorun verimi" olarak kararlı durum için hangi sayı doğrudur (`X ≈ B_(batch)/t_gpu`)?

a) 2953 görüntü/sn

b) 2571 görüntü/sn

c) 10, 84 görüntü/sn

d) 9228 görüntü/sn

### Kendin yap

1. **Katlamayı elle yap.** 1×1 evrişim, *w* = (1, 3), *b* = 0; BatchNorm *γ* = 2, *β* = −1, *μ* = 0,5, *σ*² + *ε* = 1. Girdi *x* = (1, 1). *w*′, *b*′ ve iki yoldan çıktıyı hesapla. **Cevap:**  *s* = 2/√1 = 2. BN'li yol: *z* = 1 + 3 + 0 = 4; *y* = 2 (4 − 0,5) − 1 = 6. Katlanmış: *w*′ = 2·(1, 3) = (2, 6); *b*′ = *β* + *s* (*b* − *μ*) = −1 + 2 (0 − 0,5) = −2; *y*′ = 2 + 6 − 2 = 6. Eşit. Kodla sınamak için `katla` işlevini bu sayılarla çağır.
2. **Bellek tasarrufunu hesapla.** Bölüm 3 ve 8 sayılarıyla: motorun etkinleştirme belleği "hepsi ayrı" toplamın kaçta biridir? Orijinal grafın tepe canlı kümesine göre ne kadar küçüktür ve bu farkı hangi mekanizma açıklar? **Cevap:**  3228,5/245,0 = 13,2: motor, hepsi ayrı toplamın ≈ 1/13'ünü kullanır. Tepe canlı kümeye göre 294,0/245,0 = 1,20: motor %17 daha küçüktür. Matematik 4. adıma göre canlı küme, *aynı grafta* hiçbir şemanın aşamayacağı alt sınırdır; motor grafı değiştirdiği için (BN'siz, ReLU ve Add evrişim çekirdeğinde) o sınırın altına inebilir. Hangi tensörlerin hiç oluşmadığı bu derste ayrıca sayılmadı; açıklama hesapla uyumludur ama bu hesapla doğrulanmadı. Daha güçlü sınama: füzyonu kapatan bir motor derleyip belleği ölçmek.
3. **TF32 pazarlığı.** Bölüm 10 ve 11 sayılarıyla TF32'yi açmanın kazancını (hız) ve bedelini (sapma) say. Bir sınıflandırıcıda TF32'yi açık bırakmayı nasıl savunursun, hangi koşulda kapatırsın? **Cevap:**  Kazanç: batch 32'de 15, 28/10, 84 = 1, 41 kat hızlanma. Bedel: en büyük logit farkı 2,87×10⁻² (TF32 kapalıyken 2,48×10⁻⁵), yani ≈ 1000 kat. Logit aralığı −8,7…18,8 olduğundan bu fark küçüktür ve 64 görüntüde top-1 ve top-5 kümesi aynı kaldı. Savunma: sınıflandırma kararı marjı bu sapmadan büyükse. Kapatma koşulu: logit'ler bir eşikle karşılaştırılıyorsa ya da küçük farkların önemli olduğu bir sonraki aşamaya (ör. kalibrasyon, regresyon çıktısı) veriliyorsa. Karar 64 görüntüye değil kendi doğrulama kümene bakarak verilir; burada yalnız bir örnektir.

**Medium yazısı fikri.** Başlık: "TensorRT 11'de `BuilderFlag.FP16` yok: güçlü tipli ağ ve 122 düğümün 58 katmana inişi". Üç şekil: (1) Şekil 1 gibi derleme hattı; (2) Şekil 3 sol (düğüm → katman); (3) Şekil 4 sol (önbellekle derleme süresi).

## Konu 4: TensorRT'de hassasiyet ve INT8/FP8 kalibrasyonu

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0006).** simetrik INT8'de ölçek, nicemleme ve geri nicemleme formülleri nedir? Aralığı [−1,9; 1,9] olan tensörde *x* = 0,27 neye gider?

**Soru 2 (Ders 0007).** max kalibrasyonu aykırı değer görünce neden kötüleşir ve entropi (KL) kalibrasyonu bunu nasıl düzeltir?

**Soru 3 (Ders 0014).** TensorRT 11.5'te FP16 motoru nasıl elde edilir ve bu neden INT8 için de önemlidir?

### Neden gerekli

Ders 0014'te FP32 ve FP16 motorlar derledin. INT8 ve FP8 iki yeni şey getirir: 1 bayt'lık değerler ve bu değerlerle çalışan tensör çekirdekleri. Bu derste ölçülen sayılar (ResNet-50, batch 32, RTX 5070 Ti, GPU başka işlerle paylaşılıyor):

- **Getiri 1: bellek.** Plan boyutu FP32 97,7 MiB, FP16 49,3 MiB, INT8 27,5 MiB, FP8 27,3 MiB. Yürütme bağlamı açılınca GPU boş belleğinin düşüşü FP32'de 374 MiB, FP16'da 168 MiB, INT8'de 106 MiB. Etkinleştirme belleği (en büyük profil) FP32 245,0 MiB, INT8 72,0 MiB.
- **Getiri 2: hız.** Batch 32 GPU hesap süresi FP32 10,65 ms, FP16 3,62 ms, INT8 (max) 2,86 ms, FP8 3,23 ms. INT8, FP16'dan yalnız 1,26 kat hızlıdır; FP16 zaten tensör çekirdeğinde koşar (Bölüm O2).
- **Bedel 1: doğruluk.** 3925 görüntüde top-1: FP32 76,59 %, INT8 (entropi) 76,51 %, FP8 75,46 %. Standart hata ≈ 0,68 puan; top-1 farkları bu bandın içindedir. Ama FP32 ile *aynı tahmini veren* görüntü oranı INT8'de yalnız 95,90 %'dir: top-1 sabit kalırken yaklaşık 25 görüntüden biri farklı sınıfa gider (bazıları yanlıştan doğruya, bazıları doğrudan yanlışa).
- **Bedel 2: karar sende.** TensorRT 11'de hangi tensörün hangi ölçekle nicemleneceği ONNX'tedir. Yanlış kalibrasyon hata vermez; yalnız doğruluğu sessizce düşürür.
- **Bedel 3: eski betikler kırılır.** `BuilderFlag.INT8`, `IInt8EntropyCalibrator2`, `config.int8_calibrator` ve `layer.precision` TensorRT 11.5'te yoktur (Bölüm U1).

Not: bu makinede `trtexec` yok; Ders 0014'teki gibi Python API kullanılır. TensorRT Model Optimizer (ModelOpt 0.48.0) ve Polygraphy (0.53.6) ortak ortama kurulmadı; `onnxruntime-gpu` sürümünü düşürdükleri için `--no-deps --target` ile ayrı bir klasöre kuruldu ve betik o klasörü yola ekler.

### Sezgi

Nicemleme kararı iki parçadan oluşur: *nereyi nicemleyeceğim* (hangi tensörün önüne Q/DQ koyacağım) ve *hangi ölçekle* (*s*). TensorRT 11'de ikisi de modelin içindedir. Derleyici kararı vermez, yalnız uygular. Şekil 1 eski ve yeni sorumluluk bölüşümünü karşılaştırır.

![Örtük nicemleme (TensorRT 10 ve öncesi, kalibratör) ve açık nicemleme (TensorRT 11, ModelOpt ile Q/DQ) iş akışı karşılaştırması](gorsel/k4-sek-01.png)

*Şekil 1. Örtük ve açık nicemleme. TensorRT 11.5'te `BuilderFlag` içinde `INT8` ve `FP8` yoktur, `IInt8Calibrator` yoktur ve `ILayer.precision` yoktur (Bölüm U1). Nicemleme, ONNX grafındaki Q/DQ düğümleri aracılığıyla yapılır; TensorRT belgesinin 10'dan 11'e geçiş sayfasında bu bayrakların karşılığı "Q/DQ düğümleriyle açık nicemleme" olarak listelenir.*

İkinci düşünce Q/DQ'nun yeridir. Bir `Conv`'un girdisi ve ağırlığı nicemleneceği için ikisinin önüne *Q* → *DQ* çifti konur. *Çıktının* önüne varsayılan olarak konmaz: çıktı ReLU'dan geçip bir sonraki evrişimin girdisi olunca orada nicemlenir. Bu yüzden Q/DQ'lar ReLU çıktılarında durur (Şekil 2; Bölüm U5'in çıktısıyla aynı sıra).

![ResNet bottleneck bloğunda Q/DQ yerleşimi: ReLU çıktısına Q/DQ, evrişim girdisi DQ'dan gelir, artık toplamda iki girdi: evrişim çıktısı ve DQ'dan gelen atlama girdisi](gorsel/k4-sek-02.png)

*Şekil 2. Bottleneck bloğunda Q/DQ yerleşimi. Sıra Bölüm U5'in düğüm dökümünden alındı: `Conv → Relu → Q → DQ → Conv` ve `Add(Conv çıktısı, DQ çıktısı)`. Nicemlenmemiş kayan nokta bölgesi yalnız evrişim çıktısıyla toplamın girdisi arasındadır.*

Üçüncü düşünce *hatanın nerede doğduğunu* sormaktır. 16 artık bloktan oluşan bir ağda her blok biraz gürültü ekler ve gürültü derinlikle birikir. Dolayısıyla "tüm model INT8" demek yerine blok çıkışlarında FP32'ye göre SQNR ölçersin; hata belli bloklarda yoğunlaşıyorsa yalnız onları FP16'da bırakırsın (Bölüm 6 ve K, M ölçümleri).

### Matematik: adım adım

**Gösterim.** *x*: gerçel tensör; *s*: ölçek; *q*: tamsayı; *Q*, *DQ*: nicemleme ve geri nicemleme düğümü; *a*ₘₐₓ = max |*x*|: kalibrasyonda görülen tepe; *T*: kalibrasyon eşiği (kırpma sınırı); *M*: yeniden ölçekleme çarpanı; SQNR = 10 log₁₀(‖*x*‖²/‖*x* − *x̂*‖²). INT8 simetriktir (*z* = 0, düzeyler −127…127); afin tanım *q* = clip(round(*x*/*s*) + *z*), *x̂* = *s*(*q* − *z*) Jacob ve ark. (1712.05877) denklem (1)'dendir.

#### 1. Açık nicemleme: Q/DQ çifti ve tamsayı hattı

ONNX'te *Q* ve *DQ* birer düğümdür:

![Formül: Q(x;s) = \mathrm{clip}\big(\mathrm{round}(x/s),\,-127,\,127\big), \qquad DQ(q;s) = s\,q.](gorsel/k4-form-01.png)

![Türetme kartı: 1. Açık nicemleme: Q/DQ çifti ve tamsayı hattı](gorsel/k4-tur-01.png)

*Türetme kartı: Açık nicemleme: Q/DQ çifti ve tamsayı hattı (adımlar numaralı).*

#### 2. Ölçek seçimi: yuvarlama hatası ve kırpma hatası

Eşik *T* verilirse *s* = *T*/127. Aralık içindeki değerde yuvarlama hatası adım boyunca düzgün dağıldığı varsayılırsa varyansı *s*²/12'dir. Aralığın dışındaki değer *T*'ye kırpılır ve |*x*| − *T* kadar hata verir:

![Formül: \mathrm{MSE}(T) \;\approx\; \underbrace{\frac{T^2}{12\cdot127^2}}_{\text{yuvarlama (büyür)}} \;+\; \underbrace{\int_{|x|>T} (|x|-T)^2\,p(x)\,dx}_{\text{kırpma (azalır)}}.](gorsel/k4-form-02.png)

![Türetme kartı: 2. Ölçek seçimi: yuvarlama hatası ve kırpma hatası](gorsel/k4-tur-02.png)

*Türetme kartı: Ölçek seçimi: yuvarlama hatası ve kırpma hatası (adımlar numaralı).*

#### 3. Entropi kalibrasyonu: KL ile eşik seçimi

![Türetme kartı: 3. Entropi kalibrasyonu: KL ile eşik seçimi](gorsel/k4-tur-03.png)

*Türetme kartı: Entropi kalibrasyonu: KL ile eşik seçimi (adımlar numaralı).*

#### 4. FP8: ölçek kuralı ve INT8 ile fark

E4M3'te en büyük sonlu değer 448 = 1,75·2⁸'dir (Micikevicius ve ark., 2209.05433, Tablo 1). Tensör başına ölçek *s* = *a*ₘₐₓ/448 ve *x̂* = *s*·FP8(*x*/*s*) (Ders 0009).

![Türetme kartı: 4. FP8: ölçek kuralı ve INT8 ile fark](gorsel/k4-tur-04.png)

*Türetme kartı: FP8: ölçek kuralı ve INT8 ile fark (adımlar numaralı).*

#### 5. Artık toplama ve ölçek uyumu

![Türetme kartı: 5. Artık toplama ve ölçek uyumu](gorsel/k4-tur-05.png)

*Türetme kartı: Artık toplama ve ölçek uyumu (adımlar numaralı).*

#### 6. Hatanın bloklara dağılması ve hassas katmanı FP16'da tutma

![Türetme kartı: 6. Hatanın bloklara dağılması ve hassas katmanı FP16'da tutma](gorsel/k4-tur-06.png)

*Türetme kartı: Hatanın bloklara dağılması ve hassas katmanı FP16'da tutma (adımlar numaralı).*

### Elle örnek

Aşağıdaki her sayı Bölüm E1-E4 çıktısında da vardır; kod aynı hesabı yapar.

#### Adım 1: Q/DQ ve tamsayı hattı

*x* = (0,62; − 1,30; 2,06), *w* = (0,50; − 0,26; 0,10). Tepeler: *a*ₓ = 2,54, `a_w = 0,508`, `a_y = 1,27`. Ölçekler: *s*ₓ = 2,54/127 = 0,02, `s_w = 0,508/127 = 0,004`, `s_y = 1,27/127 = 0,01`.

- *q*ₓ = round(*x*/0,02) = (31; − 65; 103) (2,06/0,02 = 103). `q_w = round(w/0,004) = (125; − 65; 25)`.
- FP32 çıktı: 0,62·0,50 + 1,30·0,26 + 2,06·0,10 = 0,310 + 0,338 + 0,206 = 0,854.
- Tamsayı birikim: 31·125 + (−65)(−65) + 103·25 = 3875 + 4225 + 2575 = 10675.
- *M* = 0,02·0,004/0,01 = 0,008. `q_y = round(10675·0,008) = round(85,4) = 85`. Geri nicemleme: 85·0,01 = 0,85. Hata |0,854 − 0,85| = 0,004 (adımın yarısı 0,005'ten küçük).
- DQ-evrişim-Q yolu: *x̂* = (0,62; −1,30; 2,06), *ŵ* = (0,5; −0,26; 0,1), *y* = 0,854, *Q*(*y*) = round(85,4) = 85. İki yol aynı tamsayıyı verir.

#### Adım 2: INT8 ve FP8, aynı vektör

*v* = (0,03; − 0,11; 0,27; 0,64; − 1,05; 1,90), *a*ₘₐₓ = 1,9. *s*ᵢₙₜ₈ = 1,9/127 = 0,014961, `s_fp8 = 1,9/448 = 0,004241`.

- INT8, *x* = 0,64: 0,64/0,014961 = 42,78 → 43 → 43·0,014961 = 0,64331; hata 0,00331.
- FP8, *x* = 0,64: 0,64/0,004241 = 150,9. Bu değer [128, 256) ikili basamağındadır; adım 128/8 = 16: komşular 144 ve 160. 144 daha yakındır (fark 6,9 ve 9,1). 144·0,004241 = 0,61071; hata 0,02929.
- FP8, *x* = 0,03: 0,03/0,004241 = 7,07. Bu değer [4, 8) ikili basamağındadır; adım 4/8 = 0,5; en yakın düzey 7,0, hata 0,00031. INT8 aynı değerde 0,03/0,014961 = 2,005 → 2 verir, hata 0,00008. Vektördeki hatalar değere göre değişir; toplam SQNR: INT8 50,46 dB, FP8 34,40 dB. FP8'in adımı değerle büyüdüğü için tepeye yakın 1,05 ve 0,64 değerlerinde hatası INT8 hatasının yaklaşık on katıdır (0,03214 ve 0,02929'a karşı 0,00276 ve 0,00331).

#### Adım 3: artık toplama

*a* = *b* = 1,0; *s*₁ = 0,02, *q*₁ = 50; *s*₂ = 0,05, *q*₂ = 20. Ham toplam *q*₁ + *q*₂ = 70 ve *s*₁·70 = 1,40 (yanlış). Doğrusu *s*₁*q*₁ + *s*₂*q*₂ = 1,0 + 1,0 = 2,00.

#### Adım 4: max, entropi, MSE eşiği

Bir milyon örnekli log-normal |*x*| (tohum 0): tepe 44,061. Max eşiği *T* = 44,061 (*s* = 0,34693): SQNR 25,56 dB. Entropi *T* = 13,769 (*s* = 0,10842), kırpılan %0,0523: SQNR 23,16 dB. MSE'yi doğrudan küçülten *T* = 25,930 (kırpılan %0,0027): 28,81 dB. Bu yapay dağılımda entropi max'ten *kötüdür* (MSE ölçütüyle); amaç farklı olduğu için şaşırtıcı değildir (Matematik 3, madde 5). Gerçek aktivasyonlarda eşikler Bölüm U6'da ölçülür.

### Kod: Q/DQ ekleme, motor derleme, ölçüm, katman katman karşılaştırma

Dosya: `asama-8/kod/0015_tensorrt_nicemleme.py`. Aşamalar: `elle`, `uret` (CPU), `derle`, `olc`, `katman`, `karma` (GPU; `gpu_calistir.py` ile) ve `sekil`. Her GPU çalıştırması 10 dakikanın altındadır. Çıktılar `kod/cikti/0015_cikti.txt` dosyasındaki gerçek çıktıdır; bölüm başlıkları (E, U, D, O, K, M) aşama harfini taşır.

```
.venv-gpu\Scripts\python.exe -X utf8 kod\0015_tensorrt_nicemleme.py --asama elle      # E1-E4
.venv-gpu\Scripts\python.exe -X utf8 kod\0015_tensorrt_nicemleme.py --asama uret      # U1-U6 (CPU)
python ..\araclar\gpu_calistir.py .venv-gpu\Scripts\python.exe -X utf8 kod\0015_tensorrt_nicemleme.py --asama gpu1   # derle + olc: D1, O1-O3
python ..\araclar\gpu_calistir.py .venv-gpu\Scripts\python.exe -X utf8 kod\0015_tensorrt_nicemleme.py --asama gpu2   # katman + karma: K1-K3, M1-M3
.venv-gpu\Scripts\python.exe -X utf8 kod\0015_tensorrt_nicemleme.py --asama sekil
```

**Ölçüm uyarısı.** GPU, canlı görüntü işleme uygulamasıyla ve başka ders betikleriyle paylaşılıyor. Mutlak milisaniyeler koşudan koşuya değişir: aynı FP32 motor bir koşuda 8,76 ms, bir sonrakinde 10,77 ms ölçüldü (batch 32). Bu yüzden gecikme, modellerin turlara serpiştirildiği 7 turun en küçük medyanıdır ve yapısı aynı olan iki motorun farkı gürültü ölçeğini verir (Bölüm O2: `int8_ent` ile `int8_ent_n16`, batch 32'de 2,798 ve 2,901 ms; aynı grafın iki kalibrasyonu). Yüzde birkaçlık farkları yorumlama.

#### Bölüm E1-E4: elle örneğin kodu (CPU)

Ders 0009'dan `fp_yuvarla`, `int_nicemle`, `fp8_olcekli` ve `E4M3` içe aktarılır; yeniden yazılmadı.

```
def elle():
    d9 = importlib.import_module("0009_fp8_int8_dogruluk")        # Ders 0009: fp_yuvarla, E4M3 ...

    baslik(1, "Q/DQ ve tamsayı hattı: tek çıktılı 1x1 evrişim (elle örnek)")
    x = np.array([0.62, -1.30, 2.06])
    w = np.array([0.50, -0.26, 0.10])
    amax_x, amax_w, amax_y = 2.54, 0.508, 1.27
    sx, sw, sy = amax_x / 127, amax_w / 127, amax_y / 127
    qx = np.clip(np.round(x / sx), -127, 127).astype(np.int32)
    qw = np.clip(np.round(w / sw), -127, 127).astype(np.int32)
    y32 = float(w @ x)
    xh, wh = qx * sx, qw * sw                                     # DQ
    y_dq = float(wh @ xh)                                         # DQ -> kayan nokta evrişim
    qy_dq = int(np.clip(np.round(y_dq / sy), -127, 127))          # Q
    acc = int(qx @ qw)                                            # int32 birikim
    M = sx * sw / sy
    qy_int = int(np.clip(np.round(acc * M), -127, 127))           # yeniden ölçekleme
    print(f"s_x={sx:.6f} s_w={sw:.6f} s_y={sy:.6f}   x={x.tolist()} w={w.tolist()}")
    print(f"q_x={qx.tolist()} q_w={qw.tolist()}   x^={xh.round(5).tolist()} w^={wh.round(5).tolist()}")
    print(f"FP32 y = {y32:.5f}   DQ-evrişim y = {y_dq:.5f}   Q(y) = {qy_dq}   Q(y)*s_y = {qy_dq * sy:.5f}")
    print(f"int32 birikim = {acc}   M = s_x s_w / s_y = {M:.6f}   acc*M = {acc * M:.4f}   q_y = {qy_int}")
    print(f"iki yol aynı tamsayıyı verir: {qy_dq == qy_int}   nicemleme hatası |y - s_y q_y| = {abs(y32 - qy_int * sy):.5f}")

    baslik(2, "Ölçek kuralı: INT8 amax/127, FP8 E4M3 amax/448 (aynı vektör)")
    v = np.array([0.03, -0.11, 0.27, 0.64, -1.05, 1.90])
    amax = float(np.abs(v).max())
    int8 = d9.int_nicemle(v, 8, amax)
    fp8 = d9.fp8_olcekli(v, d9.E4M3, amax)
    print(f"amax = {amax}   s_int8 = {amax / 127:.6f}   s_fp8 = {amax / 448:.6f}")
    print(f"INT8 x^ = {np.round(int8, 5).tolist()}   |hata| = {np.round(np.abs(v - int8), 5).tolist()}")
    print(f"FP8  x^ = {np.round(fp8, 5).tolist()}   |hata| = {np.round(np.abs(v - fp8), 5).tolist()}")
    print(f"SQNR: INT8 {sqnr_db(v, int8):.2f} dB   FP8 E4M3 {sqnr_db(v, fp8):.2f} dB")

    baslik(3, "Artık toplama: iki girdinin ölçeği farklıysa ham tamsayılar toplanamaz")
    s1, s2 = 0.02, 0.05
    a, b = 1.0, 1.0
    q1, q2 = round(a / s1), round(b / s2)
    print(f"a = b = 1.0   s1 = {s1}  q1 = {q1}   s2 = {s2}  q2 = {q2}")
    print(f"ham toplam q1+q2 = {q1 + q2}  -> s1*(q1+q2) = {s1 * (q1 + q2):.2f}  (doğru toplam 2.00)")
    print(f"DQ sonra topla: s1*q1 + s2*q2 = {s1 * q1 + s2 * q2:.2f}")

    baslik(4, "Kalibrasyon eşiği: max, entropi (KL), MSE (sentetik log-normal aktivasyon, 1 milyon örnek)")
    rng = np.random.default_rng(0)
    t = rng.lognormal(0.0, 0.8, 1_000_000)                        # pozitif, ağır kuyruklu (ReLU çıktısı gibi)
    amax = float(t.max())

    def nic(T):
        s = T / 127
        return np.clip(np.round(t / s), 0, 127) * s
    T_mse = min(np.linspace(1, amax, 400), key=lambda T: float(np.mean((t - nic(T)) ** 2)))
    nb = 2048
    hist, kenar = np.histogram(t, bins=nb, range=(0, amax))

    def kl(i, nq=128):
        P = hist[:i].astype(float).copy()
        P[i - 1] += hist[i:].sum()
        nz = P > 0
        parca = np.minimum(np.arange(i) * nq // i, nq - 1)
        top = np.bincount(parca, weights=hist[:i], minlength=nq)
        say = np.bincount(parca, weights=hist[:i] > 0, minlength=nq)
        Q = np.where(hist[:i] > 0, top[parca] / np.maximum(say[parca], 1), 0.0)
        p, q = P / P.sum(), Q / max(Q.sum(), 1e-12)
        ok = nz & (q > 0)
        return float(np.sum(p[ok] * np.log(p[ok] / q[ok])))
    i_ent = min(range(128, nb + 1, 8), key=kl)
    T_ent = float(kenar[i_ent])
    for ad, T in (("max", amax), ("entropi", T_ent), ("MSE", float(T_mse))):
        print(f"{ad:8s} eşik T = {T:7.3f}  ölçek s = {T / 127:.5f}  SQNR = {sqnr_db(t, nic(T)):6.2f} dB  "
              f"kırpılan oran = {np.mean(t > T) * 100:.4f} %")
```

```
=== E1. Q/DQ ve tamsayı hattı: tek çıktılı 1x1 evrişim (elle örnek) ===
s_x=0.020000 s_w=0.004000 s_y=0.010000   x=[0.62, -1.3, 2.06] w=[0.5, -0.26, 0.1]
q_x=[31, -65, 103] q_w=[125, -65, 25]   x^=[0.62, -1.3, 2.06] w^=[0.5, -0.26, 0.1]
FP32 y = 0.85400   DQ-evrişim y = 0.85400   Q(y) = 85   Q(y)*s_y = 0.85000
int32 birikim = 10675   M = s_x s_w / s_y = 0.008000   acc*M = 85.4000   q_y = 85
iki yol aynı tamsayıyı verir: True   nicemleme hatası |y - s_y q_y| = 0.00400

=== E2. Ölçek kuralı: INT8 amax/127, FP8 E4M3 amax/448 (aynı vektör) ===
amax = 1.9   s_int8 = 0.014961   s_fp8 = 0.004241
INT8 x^ = [0.02992, -0.10472, 0.26929, 0.64331, -1.04724, 1.9]   |hata| = [8e-05, 0.00528, 0.00071, 0.00331, 0.00276, 0.0]
FP8  x^ = [0.02969, -0.11027, 0.27143, 0.61071, -1.01786, 1.9]   |hata| = [0.00031, 0.00027, 0.00143, 0.02929, 0.03214, 0.0]
SQNR: INT8 50.46 dB   FP8 E4M3 34.40 dB

=== E3. Artık toplama: iki girdinin ölçeği farklıysa ham tamsayılar toplanamaz ===
a = b = 1.0   s1 = 0.02  q1 = 50   s2 = 0.05  q2 = 20
ham toplam q1+q2 = 70  -> s1*(q1+q2) = 1.40  (doğru toplam 2.00)
DQ sonra topla: s1*q1 + s2*q2 = 2.00

=== E4. Kalibrasyon eşiği: max, entropi (KL), MSE (sentetik log-normal aktivasyon, 1 milyon örnek) ===
max      eşik T =  44.061  ölçek s = 0.34693  SQNR =  25.56 dB  kırpılan oran = 0.0000 %
entropi  eşik T =  13.769  ölçek s = 0.10842  SQNR =  23.16 dB  kırpılan oran = 0.0523 %
MSE      eşik T =  25.930  ölçek s = 0.20417  SQNR =  28.81 dB  kırpılan oran = 0.0027 %
```

Okuma. (1) E1'de iki yol (DQ-evrişim-Q ve tamsayı birikim + *M*) aynı `q_y = 85`'i verir. (2) E2'de FP8, tepeye yakın değerlerde INT8'den kabadır (hata 0,032 ve 0,029, INT8'de 0,003); küçük değerlerde FP8 göreli olarak iyidir. (3) E3'te ölçekler farklıyken ham toplam 1,40 verir, doğrusu 2,00. (4) E4'te max, entropi ve MSE eşikleri farklı SQNR verir; entropi bu yapay dağılımda MSE ölçütüyle max'ten kötüdür.

#### Bölüm U1-U3: API denetimi, veri, ONNX

`BuilderFlag`, `IInt8Calibrator` ve `ILayer.precision` denetimi `hasattr` ile yapılır. Veri: Imagenette val 3925 görüntü (kısa kenar 224'e bilinear, merkez kırpma) ve eğitim bölümünden tohum 0 ile seçilmiş 256 kalibrasyon görüntüsü; 10 sınıf ImageNet-1k indekslerine eşlenir. FP16 ONNX, ModelOpt AutoCast ile üretilir (girdi ve çıktı FP32 kalır).

```
def veri_yukle():
    """(val_x uint8, val_y ImageNet indeksi, cal_x uint8) — ilk çağrıda önbelleğe yazar."""
    f = {k: GECICI / f"0015_{k}.npy" for k in ("val_x", "val_y", "cal_x")}
    if not all(p.exists() for p in f.values()):
        vy, vx = [], []
        for k, sinif in enumerate(IMAGENETTE):
            yol = sorted((VERI / "val" / sinif).glob("*.JPEG"))
            vx += yol
            vy += [IMAGENET_IDX[k]] * len(yol)
        ty = sorted(p for s in IMAGENETTE for p in (VERI / "train" / s).glob("*.JPEG"))
        rng = np.random.default_rng(0)
        cal = [ty[i] for i in rng.permutation(len(ty))[:256]]
        np.save(f["val_x"], goruntu_oku(vx))
        np.save(f["val_y"], np.array(vy))
        np.save(f["cal_x"], goruntu_oku(cal))
    return np.load(f["val_x"]), np.load(f["val_y"]), np.load(f["cal_x"])
```

```
def onnx_fp32():
    yol = g("r50_f32.onnx")
    if not Path(yol).exists():
        import torch
        b = torch.export.Dim("batch", min=1, max=64)
        p = sessiz(torch.onnx.export, resnet50(), (torch.randn(1, 3, 224, 224),), dynamo=True,
                   input_names=[GIRDI], output_names=[CIKTI_AD], dynamic_shapes={"x": {0: b}})
        p.save(yol, external_data=False)
    return yol


def onnx_fp16():
    yol = g("fp16.onnx")
    if not Path(yol).exists():
        import onnx
        from modelopt.onnx.autocast import convert_to_mixed_precision
        m = sessiz(convert_to_mixed_precision, onnx_fp32(), low_precision_type="fp16", keep_io_types=True)
        onnx.save(m, yol)
    return yol
```

```
def uret():
    import onnx
    import onnxruntime as ort
    import tensorrt as trt
    import torch
    import logging
    import modelopt
    import polygraphy
    logging.disable(logging.WARNING)                                # ModelOpt günlüğü stdout'a yazar

    baslik(1, "Ortam ve TensorRT 11 API denetimi")
    print(f"TensorRT {trt.__version__}  ModelOpt {modelopt.__version__}  Polygraphy {polygraphy.__version__}  "
          f"onnx {onnx.__version__}  onnxruntime {ort.__version__}  torch {torch.__version__}")
    bf = {k: hasattr(trt.BuilderFlag, k) for k in ("FP16", "INT8", "FP8", "OBEY_PRECISION_CONSTRAINTS", "TF32")}
    print(f"BuilderFlag içinde var mı: {bf}")
    print(f"trt.IInt8Calibrator var mı: {hasattr(trt, 'IInt8Calibrator')}   "
          f"IInt8EntropyCalibrator2: {hasattr(trt, 'IInt8EntropyCalibrator2')}   "
          f"IBuilderConfig.int8_calibrator: {hasattr(trt.IBuilderConfig, 'int8_calibrator')}   "
          f"ILayer.precision: {hasattr(trt.ILayer, 'precision')}")
    print(f"NetworkDefinitionCreationFlag: {[k for k in dir(trt.NetworkDefinitionCreationFlag) if k.isupper()]}")

    baslik(2, "Veri: Imagenette val ve kalibrasyon kümesi")
    vx, vy, cx = veri_yukle()
    print(f"val {vx.shape} uint8 ({vx.nbytes / 2 ** 20:.0f} MiB)  sınıf başına {np.bincount(np.searchsorted(IMAGENET_IDX, vy)).tolist()}")
    print(f"kalibrasyon (train, tohum 0) {cx.shape}; ImageNet indeksleri {IMAGENET_IDX}")

    baslik(3, "ONNX üretimi: FP32 (dynamo) ve FP16 (ModelOpt AutoCast, FP32 girdi/çıktı)")
    y32, y16 = onnx_fp32(), onnx_fp16()
    for ad, yol in (("fp32", y32), ("fp16", y16)):
        m = onnx.load(yol)
        ops = collections.Counter(n.op_type for n in m.graph.node)
        print(f"{ad}: {len(m.graph.node)} düğüm {dict(ops)}  dosya {Path(yol).stat().st_size / 2 ** 20:.1f} MiB  "
              f"opset {m.opset_import[0].version}")
```

```
=== U1. Ortam ve TensorRT 11 API denetimi ===
TensorRT 11.5.0.63  ModelOpt 0.48.0  Polygraphy 0.53.6  onnx 1.23.2  onnxruntime 1.32.0  torch 2.15.0+cu132
BuilderFlag içinde var mı: {'FP16': False, 'INT8': False, 'FP8': False, 'OBEY_PRECISION_CONSTRAINTS': False, 'TF32': True}
trt.IInt8Calibrator var mı: False   IInt8EntropyCalibrator2: False   IBuilderConfig.int8_calibrator: False   ILayer.precision: False
NetworkDefinitionCreationFlag: ['PREFER_AOT_PYTHON_PLUGINS', 'PREFER_JIT_PYTHON_PLUGINS', 'STRONGLY_TYPED']

=== U2. Veri: Imagenette val ve kalibrasyon kümesi ===
val (3925, 3, 224, 224) uint8 (563 MiB)  sınıf başına [387, 395, 357, 386, 409, 394, 389, 419, 399, 390]
kalibrasyon (train, tohum 0) (256, 3, 224, 224); ImageNet indeksleri [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]

=== U3. ONNX üretimi: FP32 (dynamo) ve FP16 (ModelOpt AutoCast, FP32 girdi/çıktı) ===
fp32: 122 düğüm {'Conv': 53, 'Relu': 49, 'MaxPool': 1, 'Add': 16, 'ReduceMean': 1, 'Reshape': 1, 'Gemm': 1}  dosya 97.6 MiB  opset 20
fp16: 124 düğüm {'Cast': 2, 'Conv': 53, 'Relu': 49, 'MaxPool': 1, 'Add': 16, 'ReduceMean': 1, 'Reshape': 1, 'Gemm': 1}  dosya 48.7 MiB  opset 20
```

Okuma. (1) `BuilderFlag` içinde `FP16`, `INT8`, `FP8` ve `OBEY_PRECISION_CONSTRAINTS` yok; `TF32` var. `IInt8Calibrator`, `IInt8EntropyCalibrator2`, `IBuilderConfig.int8_calibrator` ve `ILayer.precision` yok. Ağ yaratma bayrağı yalnız `STRONGLY_TYPED` ve iki Python eklenti bayrağıdır. (2) Imagenette val'de 10 sınıf dengeli (357-419 görüntü). (3) FP16 ONNX 122 düğümün 124'üne çıkar: yalnız girdi ve çıktıya iki `Cast` eklenir; dosya yarıya iner.

#### Bölüm U4: ModelOpt ile Q/DQ eklemek

`quantize` çağrısı kalibrasyon verisini, yöntemi (`entropy` ya da `max`) ve kalibrasyonun koşacağı yürütme sağlayıcısını alır. Kalibrasyon CPU'da koşturuldu (GPU kilidi gerekmez). `nodes_to_exclude` düğümleri FP16'da bırakır. FP8 için ModelOpt int8'in max-kalibre edilmiş ölçeklerini FP8'e çevirir; ölçeği *a*ₘₐₓ/448'e çeken ikinci bir model (`fp8_448`) deneme için elle üretilir.

```
def blok_dugumleri(yol):
    """{'stem': [conv adı], 'layer1.0': [...], ..., 'fc': [gemm adı]} — ağırlık adından."""
    import onnx
    m = onnx.load(yol)
    d = collections.defaultdict(list)
    for n in m.graph.node:
        if n.op_type == "Conv":
            w = n.input[1]
            b = re.match(r"(layer\d\.\d+)\.", w)
            d[b.group(1) if b else "stem"].append(n.name)
        elif n.op_type == "Gemm":
            d["fc"].append(n.name)
    return dict(d)


def nicemle(ad, mod, yontem, n_cal, haric=None):
    """ModelOpt ile Q/DQ ekler (açık nicemleme). Kalibrasyon CPU'da koşar."""
    yol = g(ad + ".onnx")
    if Path(yol).exists():
        return yol, 0.0
    import modelopt.onnx.quantization as q
    _, _, cal = veri_yukle()
    t = time.perf_counter()
    sessiz(q.quantize, onnx_fp32(), quantize_mode=mod, calibration_data={GIRDI: normla(cal[:n_cal])},
           calibration_method=yontem, calibration_eps=["cpu"], output_path=yol,
           nodes_to_exclude=haric, log_level="ERROR")
    return yol, time.perf_counter() - t


def fp8_448(kaynak="fp8_max"):
    """ModelOpt'un FP8 ölçeği amax/36'dır (INT8 ölçeği x 448/127). Ölçeği amax/448'e çeker: x 127^2/448^2."""
    yol = g("fp8_448.onnx")
    if not Path(yol).exists():
        import onnx
        from onnx import numpy_helper
        m = onnx.load(g(kaynak + ".onnx"))
        adlar = {n.input[1] for n in m.graph.node if n.op_type in ("QuantizeLinear", "DequantizeLinear")}
        for i, ini in enumerate(m.graph.initializer):
            if ini.name in adlar:
                a = numpy_helper.to_array(ini)
                m.graph.initializer[i].CopyFrom(numpy_helper.from_array(np.maximum(a * (127 ** 2 / 448 ** 2), 6e-8).astype(a.dtype), ini.name))
        onnx.save(m, yol)
    return yol
```

```
    baslik(4, "ModelOpt ile açık nicemleme (kalibrasyon CPU'da)")
    bd = blok_dugumleri(y32)
    print(f"blok -> evrişim sayısı: {len(bd)} anahtar; stem {bd['stem']}, fc {bd['fc']}")
    surel = {}
    for ad, mod, yon, n in (("int8_ent", "int8", "entropy", 256), ("int8_max", "int8", "max", 256),
                            ("fp8_max", "fp8", "max", 256), ("int8_ent_n16", "int8", "entropy", 16),
                            ("int8_koru", "int8", "entropy", 256)):
        haric = [f"^{n}$" for n in bd["stem"] + bd["fc"]] if ad == "int8_koru" else None
        yol, sn = nicemle(ad, mod, yon, n, haric)
        sn = sn or oku().get("nicemle_sure", {}).get(ad, 0.0)          # önbellekteki modelin ilk süresi
        c = qdq_say(yol)
        m = onnx.load(yol)
        ops = collections.Counter(x.op_type for x in m.graph.node)
        print(f"{ad:13s} mod={mod} yöntem={yon:7s} görüntü={n:3d}  nicemleme {sn:5.1f} sn  Q/DQ {dict(c)}  "
              f"Conv {ops['Conv']} Gemm {ops['Gemm']}  dosya {Path(yol).stat().st_size / 2 ** 20:.1f} MiB")
        surel[ad] = sn
    kaydet("nicemle_sure", surel)
    y448 = fp8_448()
    print(f"fp8_448       fp8_max ölçekleri x (127/448)^2 ile çarpıldı (ONNX yeniden yazıldı, kalibrasyon yok)  "
          f"dosya {Path(y448).stat().st_size / 2 ** 20:.1f} MiB")
```

```
=== U4. ModelOpt ile açık nicemleme (kalibrasyon CPU'da) ===
blok -> evrişim sayısı: 18 anahtar; stem ['node_Conv_754'], fc ['node_linear']
int8_ent      mod=int8 yöntem=entropy görüntü=256  nicemleme  65.2 sn  Q/DQ {'Q ağırlık': 53, 'Q etkinleştirme': 54, 'DQ': 107}  Conv 53 Gemm 1  dosya 49.0 MiB
int8_max      mod=int8 yöntem=max     görüntü=256  nicemleme  20.9 sn  Q/DQ {'Q ağırlık': 53, 'Q etkinleştirme': 54, 'DQ': 107}  Conv 53 Gemm 1  dosya 49.0 MiB
fp8_max       mod=fp8 yöntem=max     görüntü=256  nicemleme  19.6 sn  Q/DQ {'Q ağırlık': 52, 'DQ': 104, 'Q etkinleştirme': 52}  Conv 53 Gemm 1  dosya 49.0 MiB
int8_ent_n16  mod=int8 yöntem=entropy görüntü= 16  nicemleme   9.6 sn  Q/DQ {'Q ağırlık': 53, 'Q etkinleştirme': 54, 'DQ': 107}  Conv 53 Gemm 1  dosya 49.0 MiB
int8_koru     mod=int8 yöntem=entropy görüntü=256  nicemleme  58.0 sn  Q/DQ {'Q ağırlık': 52, 'DQ': 105, 'Q etkinleştirme': 53}  Conv 53 Gemm 1  dosya 49.0 MiB
fp8_448       fp8_max ölçekleri x (127/448)^2 ile çarpıldı (ONNX yeniden yazıldı, kalibrasyon yok)  dosya 49.0 MiB
```

Okuma. (1) INT8'de 53 evrişimin 53 ağırlığı ve 54 etkinleştirme tensörü nicemlenir; 107 DQ vardır. Gemm (fc) nicemlenmez (U5). (2) FP8'de 52 ağırlık ve 52 etkinleştirme: stem evrişimi FP8'de nicemlenmez (Bölüm U6'da 52 ortak tensör). (3) Entropi kalibrasyonu CPU'da 65,2 sn sürdü, max 20,9 sn: entropi histogramı ve KL aramasını ek olarak yapar. (4) `int8_koru`'da stem evrişimi FP16'dadır: Q ağırlık 52, evrişim sayısı yine 53.

#### Bölüm U5: Q/DQ yerleşimini grafta okumak

```
    baslik(5, "Q/DQ yerleşimi: INT8 modelde ilk bottleneck bloğu (ağırlık Q/DQ hariç)")
    m = onnx.load(g("int8_ent.onnx"))
    init = {i.name for i in m.graph.initializer}
    ns = [n for n in m.graph.node if "weight_" not in n.name]
    for n in ns[:24]:
        print(f"{n.op_type:16s} {n.name:28s} girdi={n.input[0]:30s} -> {n.output[0]}")
    uretici = {o: n.op_type for n in m.graph.node for o in n.output}
    tuket = collections.Counter()
    for n in m.graph.node:
        for i in n.input:
            if uretici.get(i) == "DequantizeLinear":
                tuket[n.op_type] += 1
    print(f"DQ çıktısını tüketen işlemler (ağırlık DQ dahil): {dict(tuket)}")
    ek = collections.Counter(tuple(uretici.get(i, "?") for i in n.input) for n in m.graph.node if n.op_type == "Add")
    print(f"Add girdilerinin üreticileri: {dict(ek)}")
    gemm = [n for n in m.graph.node if n.op_type == "Gemm"][0]
    print(f"Gemm (fc) girdi üreticileri: {[uretici.get(i, 'ağırlık') for i in gemm.input]}")
```

```
=== U5. Q/DQ yerleşimi: INT8 modelde ilk bottleneck bloğu (ağırlık Q/DQ hariç) ===
Cast             girdi_cast_to_fp16           girdi=girdi                          -> girdi_cast_to_fp16
QuantizeLinear   girdi_QuantizeLinear         girdi=girdi_cast_to_fp16             -> girdi_QuantizeLinear_Output
DequantizeLinear girdi_DequantizeLinear       girdi=girdi_QuantizeLinear_Output    -> girdi_DequantizeLinear_Output
Conv             node_Conv_754                girdi=girdi_DequantizeLinear_Output  -> getitem
Relu             node_relu                    girdi=getitem                        -> relu
QuantizeLinear   relu_QuantizeLinear          girdi=relu                           -> relu_QuantizeLinear_Output
DequantizeLinear relu_DequantizeLinear        girdi=relu_QuantizeLinear_Output     -> relu_DequantizeLinear_Output
MaxPool          node_max_pool2d              girdi=relu_DequantizeLinear_Output   -> max_pool2d
QuantizeLinear   max_pool2d_QuantizeLinear    girdi=max_pool2d                     -> max_pool2d_QuantizeLinear_Output
DequantizeLinear max_pool2d_DequantizeLinear  girdi=max_pool2d_QuantizeLinear_Output -> max_pool2d_DequantizeLinear_Output
Conv             node_Conv_756                girdi=max_pool2d_DequantizeLinear_Output -> getitem_3
Conv             node_Conv_762                girdi=max_pool2d_DequantizeLinear_Output -> getitem_12
Relu             node_relu_1                  girdi=getitem_3                      -> relu_1
QuantizeLinear   getitem_12_QuantizeLinear    girdi=getitem_12                     -> getitem_12_QuantizeLinear_Output
QuantizeLinear   relu_1_QuantizeLinear        girdi=relu_1                         -> relu_1_QuantizeLinear_Output
DequantizeLinear getitem_12_DequantizeLinear  girdi=getitem_12_QuantizeLinear_Output -> getitem_12_DequantizeLinear_Output
DequantizeLinear relu_1_DequantizeLinear      girdi=relu_1_QuantizeLinear_Output   -> relu_1_DequantizeLinear_Output
Conv             node_Conv_758                girdi=relu_1_DequantizeLinear_Output -> getitem_6
Relu             node_relu_2                  girdi=getitem_6                      -> relu_2
QuantizeLinear   relu_2_QuantizeLinear        girdi=relu_2                         -> relu_2_QuantizeLinear_Output
DequantizeLinear relu_2_DequantizeLinear      girdi=relu_2_QuantizeLinear_Output   -> relu_2_DequantizeLinear_Output
Conv             node_Conv_760                girdi=relu_2_DequantizeLinear_Output -> getitem_9
Add              node_add_25                  girdi=getitem_9                      -> add_25
Relu             node_relu_3                  girdi=add_25                         -> relu_3
DQ çıktısını tüketen işlemler (ağırlık DQ dahil): {'Conv': 106, 'MaxPool': 1, 'Add': 16}
Add girdilerinin üreticileri: {('Conv', 'DequantizeLinear'): 16}
Gemm (fc) girdi üreticileri: ['Reshape', 'ağırlık', 'ağırlık']
```

Okuma. (1) `girdi` önce FP16'ya çevrilir (`Cast`), sonra *Q* → *DQ* ile INT8'den geçer; girdi görüntüsünün kendisi nicemlenir. (2) Her ReLU çıktısı *Q* → *DQ* çiftine girer ve bir sonraki evrişimi besler; `MaxPool` bile *DQ* girdisi alır ve çıktısı yeniden nicemlenir. (3) İndirgeme (downsample) kolu `getitem_12` evrişim çıktısında nicemlenir; çünkü o çıktı `Add`'e atlama girdisi olarak girer. (4) 16 `Add`'in her birinin girdi üreticileri `(Conv, DequantizeLinear)`: evrişim çıktısı nicemlenmeden, atlama girdisi nicemlenmiş olarak girer (Şekil 2). (5) `Gemm` girdisi `Reshape` çıktısıdır; fc nicemlenmedi.

#### Bölüm U6: kalibrasyon ölçeklerini ölçülen tepeyle karşılaştırmak

ONNX Runtime ile FP32 grafı 256 kalibrasyon görüntüsünde koşturulur, her Q girdisinin tepesi max |*x*| ölçülür; Q düğümünün ölçeği ile oranlanır: *T*/*a*ₘₐₓ = 127 *s*/*a*ₘₐₓ (FP8'de 448).

```
    baslik(6, "Kalibrasyon ölçekleri: max = ölçülen tepe; entropi eşiği tepeden ne kadar küçük")
    tens = {}
    for ad in ("int8_max", "int8_ent", "int8_ent_n16", "fp8_max"):
        tens[ad] = etkinlestirme_olcekleri(g(ad + ".onnx"))
    adlar = [a for a in tens["int8_max"] if a != "girdi_cast_to_fp16"]
    m32 = onnx.load(y32)
    var = {o for n in m32.graph.node for o in n.output}
    adlar = [a for a in adlar if a in var]
    mm = onnx.load(y32)
    for a in adlar:
        mm.graph.output.append(onnx.helper.make_tensor_value_info(a, onnx.TensorProto.FLOAT, None))
    oturum = ort.InferenceSession(mm.SerializeToString(), providers=["CPUExecutionProvider"])
    amax = {a: 0.0 for a in adlar}
    cal = normla(cx)
    for i in range(0, 256, 32):
        for a, r in zip(["logit"] + adlar, oturum.run(None, {GIRDI: cal[i:i + 32]})):
            if a != "logit":
                amax[a] = max(amax[a], float(np.abs(r).max()))
    kaydet("amax", amax)
    print(f"karşılaştırılan etkinleştirme tensörü sayısı: {len(adlar)}  (ölçülen tepe: 256 kalibrasyon görüntüsü, FP32, CPU)")
    for ad, kat in (("int8_max", 127), ("int8_ent", 127), ("int8_ent_n16", 127), ("fp8_max", 448)):
        ortak = [a for a in adlar if a in tens[ad]]                 # FP8'de stem evrişimi nicemlenmez
        r = np.array([kat * tens[ad][a] / amax[a] for a in ortak])
        print(f"{ad:13s} T/tepe = kat*ölçek/amax:  medyan {np.median(r):.4f}  en küçük {r.min():.4f}  "
              f"en büyük {r.max():.4f}  T<0.9*tepe olan tensör: {int((r < 0.9).sum())}/{len(r)}")
    r = np.array([127 * tens["int8_ent"][a] / amax[a] for a in adlar])
    sira = np.argsort(r)[:3]
    print("entropi: en çok kırpılan 3 tensör: " + "; ".join(f"{adlar[i]} T/tepe={r[i]:.3f} (tepe {amax[adlar[i]]:.2f})" for i in sira))
    a16 = etkinlestirme_olcekleri(g("int8_ent_n16.onnx"))
    ae = tens["int8_ent"]
    print(f"entropi: 256 ve 16 görüntüyle ölçeği farklı çıkan tensör: {sum(ae[k] != a16[k] for k in ae)}/{len(ae)}")
    kaydet("oran_ent", r.tolist())
    kaydet("oran_max", [127 * tens["int8_max"][a] / amax[a] for a in adlar])
    print(f"\nGPU belleği kullanılmadı: {not torch.cuda.is_initialized()}")


# ================================================================ TensorRT ortak
```

```
=== U6. Kalibrasyon ölçekleri: max = ölçülen tepe; entropi eşiği tepeden ne kadar küçük ===
karşılaştırılan etkinleştirme tensörü sayısı: 53  (ölçülen tepe: 256 kalibrasyon görüntüsü, FP32, CPU)
int8_max      T/tepe = kat*ölçek/amax:  medyan 1.0000  en küçük 0.9996  en büyük 1.0004  T<0.9*tepe olan tensör: 0/53
int8_ent      T/tepe = kat*ölçek/amax:  medyan 0.6055  en küçük 0.3194  en büyük 0.9651  T<0.9*tepe olan tensör: 52/53
int8_ent_n16  T/tepe = kat*ölçek/amax:  medyan 0.6058  en küçük 0.3194  en büyük 0.9503  T<0.9*tepe olan tensör: 52/53
fp8_max       T/tepe = kat*ölçek/amax:  medyan 12.4430  en küçük 12.4342  en büyük 12.4501  T<0.9*tepe olan tensör: 0/52
entropi: en çok kırpılan 3 tensör: relu_47 T/tepe=0.319 (tepe 3.31); relu_33 T/tepe=0.366 (tepe 4.93); relu_25 T/tepe=0.375 (tepe 2.71)
entropi: 256 ve 16 görüntüyle ölçeği farklı çıkan tensör: 9/54

GPU belleği kullanılmadı: True
```

Okuma. (1) Max kalibrasyonunda *T*/*a*ₘₐₓ medyanı 1,0000, en küçüğü 0,9996: ölçek ölçülen tepeyle aynıdır (fark FP16 ölçek yuvarlamasıdır). Bu, "max = tepe" tanımının sayısal doğrulamasıdır. (2) Entropi kalibrasyonunda medyan 0,6055: bir etkinleştirme tensörünün tepesinin yaklaşık %40'ı kırpılır; 53 tensörün 52'sinde `T < 0,9 a_(max)`. En çok kırpılan tensör `relu_47` (*T*/*a*ₘₐₓ = 0,319, tepe 3,31). (3) 16 ve 256 görüntüyle kalibrasyon 54 ölçeğin 9'unu değiştirir; medyan aynı kalır. (4) FP8'de 448 *s*/*a*ₘₐₓ = 12,44: ölçek *a*ₘₐₓ/448 değil *a*ₘₐₓ/36'dır (Matematik 4, madde 4).

#### Bölüm D1: motor derleme

Ders 0014'teki akış (ayrıştırıcı, güçlü tipli ağ, profil 1-8-32, 2 GiB çalışma alanı); zamanlama önbelleği dosyada tutulur. Q/DQ'lu ONNX doğrudan `OnnxParser`'a verilir; INT8 için hiçbir bayrak gerekmez. Plan zaten diskteyse derleme atlanır ve ilk derlemenin süresi yazılır (süreler zamanlama önbelleğinin ısınma durumuna bağlıdır).

```
def derle_motor(onnx_yolu, plan_yolu):
    L = gunluk()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    if not pr.parse_from_file(str(onnx_yolu)):
        raise RuntimeError([pr.get_error(i).desc() for i in range(pr.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    p = b.create_optimization_profile()
    p.set_shape(GIRDI, (PROFIL[0], 3, 224, 224), (PROFIL[1], 3, 224, 224), (PROFIL[2], 3, 224, 224))
    cfg.add_optimization_profile(p)
    tc = cfg.create_timing_cache(ZAMANLAMA.read_bytes() if ZAMANLAMA.exists() else b"")
    cfg.set_timing_cache(tc, False)
    t = time.perf_counter()
    plan = b.build_serialized_network(net, cfg)
    sn = time.perf_counter() - t
    if plan is None:
        raise RuntimeError("derleme başarısız: " + " | ".join(m for s, m in L.kayit if s <= 1)[:300])
    ZAMANLAMA.write_bytes(bytes(tc.serialize()))
    Path(plan_yolu).write_bytes(bytes(plan))
    return sn, plan.nbytes, net.num_layers


def derle(adlar=None, no=1):
    trt_yukle()
    baslik(no, "Derleme: her model güçlü tipli ağ olarak, aynı profil (1, 8, 32), 2 GiB çalışma alanı")
    sonuc = {}
    for ad in (adlar or MODELLER):
        if not Path(onnx_yolu(ad)).exists():
            print(f"{ad:13s} ONNX yok, atlandı")
            continue
        eski = oku().get("derle", {}).get(ad)
        if eski and Path(g(ad + ".plan")).exists():
            sn, boyut, kat = eski["sure"], eski["plan"], eski["katman"]       # plan önbellekte: ilk derleme değerleri
        else:
            sn, boyut, kat = derle_motor(onnx_yolu(ad), g(ad + ".plan"))
        sonuc[ad] = dict(sure=sn, plan=boyut, katman=kat)
        print(f"{ad:13s} ağ {kat:3d} katman  derleme {sn:6.1f} sn  plan {boyut / 2 ** 20:6.1f} MiB   ({ACIKLAMA[ad]})")
    d = oku().get("derle", {})
    d.update(sonuc)
    kaydet("derle", d)
    print("\n(plan zaten diskteyse derleme atlanır ve ilk derlemenin süresi yazılır)")
```

```
=== D1. Derleme: her model güçlü tipli ağ olarak, aynı profil (1, 8, 32), 2 GiB çalışma alanı ===
fp32          ağ 126 katman  derleme   14.4 sn  plan   97.7 MiB   (FP32 (TF32 açık))
fp16          ağ 128 katman  derleme   17.1 sn  plan   49.3 MiB   (FP16 (AutoCast))
int8_ent      ağ 823 katman  derleme   25.8 sn  plan   27.5 MiB   (INT8 entropi, 256 görüntü)
int8_max      ağ 823 katman  derleme   27.4 sn  plan   27.5 MiB   (INT8 max, 256 görüntü)
fp8_max       ağ 596 katman  derleme   12.5 sn  plan   27.3 MiB   (FP8 E4M3 max, ModelOpt ölçeği (amax/36))
fp8_448       ağ 596 katman  derleme   12.9 sn  plan   27.3 MiB   (FP8 E4M3 max, ölçek amax/448)
int8_ent_n16  ağ 823 katman  derleme   27.1 sn  plan   27.5 MiB   (INT8 entropi, 16 görüntü)
int8_koru     ağ 810 katman  derleme   28.5 sn  plan   27.5 MiB   (INT8 entropi, stem FP16)
int8_hassas   ağ 732 katman  derleme   23.1 sn  plan   27.7 MiB   (INT8 entropi, hassas 2 blok FP16)

(plan zaten diskteyse derleme atlanır ve ilk derlemenin süresi yazılır)
```

Okuma. (1) Plan boyutu: FP32 97,7 MiB, FP16 49,3, INT8 27,5, FP8 27,3. INT8 planı ağırlıkları 1 bayt tutar (97,7/4 ≈ 24,4 MiB ağırlık, kalanı ölçekler, FP16 parçalar ve çekirdek kodu). (2) Ağ katman sayısı INT8'de 823'tür (Q/DQ düğümleri katmandır); motorda bunlar füzyonla erir (Bölüm O3). (3) Derleme süreleri 12-29 sn (zamanlama önbelleği ısınmış).

#### Bölüm O1-O3: doğruluk, uyum, gecikme, verim, bellek

FP32 başvuru PyTorch'ta, TF32 kapalı koşar. Her motor 3925 görüntüyü batch 32 ile işler. Ölçütler: (a) 1000 sınıflı top-1 (tahmin tam olarak eşlenen ImageNet sınıfı mı); (b) 10 sınıflı top-1 (yalnız 10 logit arasında); (c) FP32 ile aynı tahmini veren görüntü oranı; (d) logit SQNR; (e) FP32 doğruyken motorun yanlış (−) ve tersi (+) bildiği görüntü sayısı.

```
class Motor:
    def __init__(self, plan_yolu):
        import torch
        self.torch = torch
        self.L = gunluk()
        self.rt = trt.Runtime(self.L)
        bos0 = torch.cuda.mem_get_info()[0]
        self.eng = self.rt.deserialize_cuda_engine(Path(plan_yolu).read_bytes())
        self.ctx = self.eng.create_execution_context()
        self.bellek_mib = (bos0 - torch.cuda.mem_get_info()[0]) / 2 ** 20
        self.akis = torch.cuda.Stream()
        tip = {trt.float32: torch.float32, trt.float16: torch.float16}
        self.tip_girdi = tip[self.eng.get_tensor_dtype(GIRDI)]
        self.tip_cikti = tip[self.eng.get_tensor_dtype(CIKTI_AD)]

    def hazirla(self, batch):
        torch = self.torch
        assert self.ctx.set_input_shape(GIRDI, (batch, 3, 224, 224))
        self.x = torch.empty((batch, 3, 224, 224), device="cuda", dtype=self.tip_girdi)
        self.y = torch.empty(tuple(self.ctx.get_tensor_shape(CIKTI_AD)), device="cuda", dtype=self.tip_cikti)
        self.ctx.set_tensor_address(GIRDI, self.x.data_ptr())
        self.ctx.set_tensor_address(CIKTI_AD, self.y.data_ptr())

    def kos(self):
        assert self.ctx.execute_async_v3(self.akis.cuda_stream)

    def cikarim(self, x_gpu):
        self.x.copy_(x_gpu)
        self.akis.wait_stream(self.torch.cuda.current_stream())
        self.kos()
        self.akis.synchronize()
        return self.y.float().clone()

    def gpu_suresi(self, tekrar=40, isinma=20, tur=5):
        """Paylaşılan GPU'da gürültüye karşı: 5 turun medyanlarının en küçüğü."""
        return min(self._tur(tekrar, isinma) for _ in range(tur))

    def _tur(self, tekrar, isinma):
        torch = self.torch
        sure = []
        for i in range(isinma + tekrar):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(self.akis)
            self.kos()
            e1.record(self.akis)
            self.akis.synchronize()
            if i >= isinma:
                sure.append(e0.elapsed_time(e1))
        return statistics.median(sure)
```

```
    baslik(2, "Motorlar: doğruluk, FP32 ile uyum, gecikme, verim, bellek")
    print(f"{'model':13s} {'top1/1000':>9s} {'top1/10':>8s} {'uyum%':>7s} {'FP32+/-':>9s} {'SQNR dB':>8s} "
          f"{'plan MiB':>8s} {'bağlam MiB':>10s} {'b1 ms':>7s} {'b8 ms':>7s} {'b32 ms':>7s} {'img/s b32':>9s}")
    tablo, motorlar = {}, {}
    for ad in MODELLER:
        if not Path(g(ad + ".plan")).exists():
            continue
        mo = Motor(g(ad + ".plan"))
        mo.hazirla(32)
        lg = []
        for i in range(0, len(vx), 32):
            xb = torch.from_numpy(vx[i:i + 32]).cuda().float() / 255
            xb = (xb - ort_) / ss_
            if len(xb) < 32:
                mo.hazirla(len(xb))
            lg.append(mo.cikarim(xb.to(mo.tip_girdi)).cpu())
        lg = torch.cat(lg).numpy()
        dogru_ref = ref_arg == vy
        dogru_m = lg.argmax(1) == vy
        kaybet = int((dogru_ref & ~dogru_m).sum())
        kazan = int((~dogru_ref & dogru_m).sum())
        tablo[ad] = dict(top1=ilk1(lg), top1_10=ilk1_10(lg), uyum=float((lg.argmax(1) == ref_arg).mean() * 100),
                         sqnr=sqnr_db(ref, lg), kaybet=kaybet, kazan=kazan, plan=Path(g(ad + ".plan")).stat().st_size / 2 ** 20,
                         baglam=mo.bellek_mib, etk_bellek=mo.eng.device_memory_size_v2 / 2 ** 20)
        ins = mo.eng.create_engine_inspector()
        ad_l = json.loads(ins.get_engine_information(trt.LayerInformationFormat.JSON))["Layers"]
        ad_l = [x if isinstance(x, str) else x.get("Name", "") for x in ad_l]
        tablo[ad]["motor_katman"] = len(ad_l)
        tablo[ad]["yeniden_bicim"] = sum("reformat" in x.lower() or "cast" in x.lower() for x in ad_l)
        motorlar[ad] = mo
    # Gecikme: paylaşılan GPU'da gürültü var. Modeller turlara serpiştirilir; model başına 7 turun en küçük medyanı.
    ms = {ad: {b: float("inf") for b in PROFIL} for ad in motorlar}
    for tur in range(7):
        for b in PROFIL:
            for ad, mo in motorlar.items():
                mo.hazirla(b)
                mo.x.normal_()
                ms[ad][b] = min(ms[ad][b], mo._tur(30, 15))
    for ad, t in tablo.items():
        t.update(b1=ms[ad][1], b8=ms[ad][8], b32=ms[ad][32], verim=32 / ms[ad][32] * 1e3)
        print(f"{ad:13s} {t['top1']:9.2f} {t['top1_10']:8.2f} {t['uyum']:7.2f} {'-' + str(t['kaybet']) + '/+' + str(t['kazan']):>9s} "
              f"{t['sqnr']:8.2f} {t['plan']:8.1f} {t['baglam']:10.0f} {t['b1']:7.3f} {t['b8']:7.3f} {t['b32']:7.3f} {t['verim']:9.0f}")
```

```
=== O1. FP32 başvuru (PyTorch, TF32 kapalı) ve etiket tabanı ===
görüntü 3925   PyTorch FP32 top-1 (1000 sınıf) 76.59 %   top-1 (10 sınıf) 98.65 %
iki terimli standart hata ~ 0.68 yüzde puan (n = 3925)

=== O2. Motorlar: doğruluk, FP32 ile uyum, gecikme, verim, bellek ===
model         top1/1000  top1/10   uyum%   FP32+/-  SQNR dB plan MiB bağlam MiB   b1 ms   b8 ms  b32 ms img/s b32
fp32              76.59    98.65   99.97     -0/+0    58.34     97.7        374   1.652   3.028  10.650      3005
fp16              76.66    98.65   99.52     -5/+8    51.45     49.3        168   1.030   0.897   3.619      8841
int8_ent          76.51    98.65   95.90   -56/+53    22.80     27.5        106   1.513   1.829   2.798     11435
int8_max          76.74    98.68   95.62   -51/+57    21.28     27.5        104   0.759   1.735   2.862     11179
fp8_max           75.46    98.62   94.52   -84/+40    19.62     27.3        152   0.707   1.674   3.225      9922
fp8_448           75.75    98.83   94.57   -79/+46    19.68     27.3        120   0.681   1.692   3.133     10215
int8_ent_n16      76.56    98.65   96.33   -46/+45    22.83     27.5        106   0.820   1.304   2.901     11030
int8_koru         76.08    98.65   96.94   -47/+27    23.95     27.5        120   0.694   1.123   3.050     10491
int8_hassas       76.59    98.62   96.28   -47/+47    23.54     27.7        178   0.744   1.488   3.181     10060

=== O3. Motor katmanları (engine inspector): toplam ve yeniden biçimleme/Cast katmanı ===
fp32          motor katmanı  59   adında reformat ya da cast geçen   0   etkinleştirme belleği (max profil)  245.0 MiB
fp16          motor katmanı  58   adında reformat ya da cast geçen   2   etkinleştirme belleği (max profil)  134.8 MiB
int8_ent      motor katmanı  93   adında reformat ya da cast geçen   3   etkinleştirme belleği (max profil)   72.0 MiB
int8_max      motor katmanı  93   adında reformat ya da cast geçen   3   etkinleştirme belleği (max profil)   72.0 MiB
fp8_max       motor katmanı  91   adında reformat ya da cast geçen  19   etkinleştirme belleği (max profil)  116.4 MiB
fp8_448       motor katmanı  91   adında reformat ya da cast geçen  19   etkinleştirme belleği (max profil)  116.4 MiB
int8_ent_n16  motor katmanı  93   adında reformat ya da cast geçen   3   etkinleştirme belleği (max profil)   72.0 MiB
int8_koru     motor katmanı  94   adında reformat ya da cast geçen   4   etkinleştirme belleği (max profil)   85.8 MiB
int8_hassas   motor katmanı  86   adında reformat ya da cast geçen   5   etkinleştirme belleği (max profil)  145.5 MiB

'FP32+/-': PyTorch FP32'nin doğru, motorun yanlış bildiği (-) ve tersi (+) görüntü sayısı.
'bağlam MiB': plan yüklenip yürütme bağlamı açılınca GPU boş belleğinin düşüşü (etkinleştirme dahil).
tepe GPU belleği (torch ayırıcısı): 808 MiB
```

Okuma. (1) FP32 PyTorch ile FP32 TensorRT (TF32 açık) aynı sonuçları verir (uyum %99, 97). (2) FP16 uyumu %99, 52; INT8 ve FP8'de %94-%97. Top-1 farkı standart hata (0,68) içinde kalırken tahminlerin %3-%6'sı değişir: `int8_ent`'te FP32'nin doğru bildiği 56 görüntü yanlışa gider, 53 görüntü yanlıştan doğruya gelir; net fark -3 görüntü. Net farka bakmak yanıltır. (3) INT8 entropi ve max, doğrulukta ayırt edilemez (76, 51 ve 76, 74); logit SQNR'de entropi 22, 80 dB, max 21, 28 dB: entropinin logit sapması daha küçüktür. (4) FP8 (ModelOpt ölçeği) top-1'de 75, 46, %94, 52 uyum ve 19, 62 dB: bu ağda INT8'in biraz gerisindedir. Ölçeği *a*ₘₐₓ/448'e çekmek (`fp8_448`) top-1'i 75, 75'e getirir, ama fark standart hata içindedir ve SQNR 19, 68 dB ile aynıdır: ölçek farkının etkisi bu ölçümde ayırt edilemedi. (5) Gecikme (batch 32): FP32 10, 65, FP16 3, 62, INT8 2, 80-2, 86, FP8 3, 23 ms. INT8/FP16 hız oranı 1, 26, FP8/FP16 1, 12. Batch 1 ve 8 süreleri kuyruğa atma ve çekirdek arası boşluklarla sınırlıdır ve gürültülüdür (FP16'da b1 süresi b8'den büyük çıktı); yorum için batch 32'yi kullan. (6) Motor katmanı: FP16 58, INT8 93: Q/DQ ve füzyon birleşimi motorda ek yeniden biçimleme ve çevirme katmanları bırakır; FP8'de adında `reformat` ya da `cast` geçen katman 19'dur (INT8'de 3). Bu FP8'in INT8 kadar hızlı olmamasının bir adayıdır ama bu derste *kanıtlanmadı*: katman başına süre ölçülmedi.

#### Bölüm K1-K3: Polygraphy ile katman katman karşılaştırma

Polygraphy iki koşuyu karşılaştırır. FP32 başvuru: `polygraphy run model.onnx --onnxrt --onnx-outputs ...`; aynı 17 tensör (stem çıkışı ve 16 blok çıkışı) çıktı olarak işaretlenir, 8 gerçek görüntü verilir ve sonuçlar JSON'a yazılır. Her TensorRT motoru için `--trt --trt-outputs ...` ile aynı tensörler motordan okunur. SQNR'yi Python'da hesaplarız. İşaretlenen tensör motorda gerçek bir çıktı olmak zorundadır; bu da tensörün Q ile füzyonunu bozabilir: ölçülen motor, ders motorundan biraz farklıdır.

```
def pg_calistir(model, cikislar, kayit, trt_mi):
    """polygraphy run: trt_mi ise TensorRT, değilse ONNX Runtime (CPU). Çıktılar JSON'a yazılır."""
    sh = f"{GIRDI}:[8,3,224,224]"
    kom = [sys.executable, "-X", "utf8", "-c", "import sys; from polygraphy.tools import main; main()", "run", str(model),
           "--data-loader-script", str(PG_VERI), "--save-outputs", str(kayit)]
    if trt_mi:
        kom += ["--trt", "--trt-outputs", *cikislar, "--trt-min-shapes", f"{GIRDI}:[1,3,224,224]",
                "--trt-opt-shapes", sh, "--trt-max-shapes", f"{GIRDI}:[32,3,224,224]",
                "--save-timing-cache", str(GECICI / "0015_pg.cache")]
        if (GECICI / "0015_pg.cache").exists():
            kom += ["--load-timing-cache", str(GECICI / "0015_pg.cache")]
    else:
        kom += ["--onnxrt", "--onnx-outputs", *cikislar]
    t = time.perf_counter()
    env = dict(os.environ, PYTHONPATH=str(GECICI / "0015_paketler"))
    r = subprocess.run(kom, capture_output=True, text=True, encoding="utf-8", env=env)
    return r.returncode, time.perf_counter() - t, (r.stdout + r.stderr)
```

```
def katman():
    def _rr():
        from polygraphy.comparator import RunResults
        return RunResults
    RunResults = sessiz(_rr)
    vx, vy, _ = veri_yukle()
    rng = np.random.default_rng(1)
    idx = np.sort(rng.choice(len(vx), 8, replace=False))
    np.save(GECICI / "0015_pg_girdi.npy", normla(vx[idx]))
    PG_VERI.write_text("import numpy as np\n\n\ndef load_data():\n    yield {'%s': np.load(r'%s')}\n"
                       % (GIRDI, GECICI / "0015_pg_girdi.npy"), encoding="utf-8")
    cik = blok_cikislari(onnx_fp32())
    baslik(1, "Polygraphy ile FP32 başvuru: ONNX Runtime, 17 blok çıkışı işaretli, 8 gerçek görüntü")
    rc, sn, log = pg_calistir(onnx_fp32(), cik, g("pg_ref.json"), False)
    print(f"çıkış kodu {rc}  süre {sn:.1f} sn  işaretlenen tensör {len(cik)}: {cik[:4]} ... {cik[-1]}")
    assert rc == 0, log[-600:]
    ref = sessiz(RunResults.load, g("pg_ref.json"))[0][1][0]
    baslik(2, "TensorRT motorları: aynı tensörler motor çıktısı olarak işaretli; blok başına SQNR (dB)")
    sonuc = {}
    for ad in ("fp16", "int8_ent", "int8_max", "fp8_max"):
        rc, sn, log = pg_calistir(onnx_yolu(ad), cik, g(f"pg_{ad}.json"), True)
        Path(g(f"pg_{ad}.log")).write_text(log, encoding="utf-8")
        if rc != 0 or not Path(g(f"pg_{ad}.json")).exists():
            print(f"{ad}: HATA kod {rc}: {log[-700:]}")
            continue
        r = sessiz(RunResults.load, g(f"pg_{ad}.json"))[0][1][0]
        s = [sqnr_db(ref[c], np.asarray(r[c], np.float32)) for c in cik]
        sonuc[ad] = s
        print(f"{ad:10s} derleme+koşu {sn:5.1f} sn  SQNR: " + " ".join(f"{v:5.1f}" for v in s))
    kaydet("katman", dict(cikislar=cik, sqnr=sonuc))
    baslik(3, "Hata kaynağı: bloktan bloğa SQNR düşüşü (INT8 entropi); en büyük iki düşüş")
    s = sonuc["int8_ent"]
    dus = [(s[i - 1] - s[i], cik[i], i) for i in range(1, len(s))]
    for d, c, i in sorted(dus, reverse=True)[:5]:
        print(f"blok çıkışı {c:9s} (sıra {i:2d}): SQNR {s[i - 1]:.2f} -> {s[i]:.2f} dB  düşüş {d:.2f} dB")
    kaydet("dusus", [(float(d), c, int(i)) for d, c, i in dus])
```

```
=== K1. Polygraphy ile FP32 başvuru: ONNX Runtime, 17 blok çıkışı işaretli, 8 gerçek görüntü ===
çıkış kodu 0  süre 4.9 sn  işaretlenen tensör 17: ['max_pool2d', 'relu_3', 'relu_6', 'relu_9'] ... relu_48

=== K2. TensorRT motorları: aynı tensörler motor çıktısı olarak işaretli; blok başına SQNR (dB) ===
fp16       derleme+koşu  27.9 sn  SQNR:  64.4  55.3  51.2  47.1  46.7  46.0  44.7  43.8  44.4  44.4  44.1  43.9  43.3  43.1  43.0  43.7  45.4
int8_ent   derleme+koşu  33.5 sn  SQNR:  34.8  25.8  22.1  19.1  18.1  17.3  16.0  15.5  15.2  15.0  14.8  14.2  13.3  12.9  13.1  14.0  16.2
int8_max   derleme+koşu  31.4 sn  SQNR:  33.5  24.2  20.5  17.4  16.6  15.7  14.3  13.9  13.8  13.9  13.8  13.6  13.0  12.8  12.9  13.6  15.1
fp8_max    derleme+koşu  20.7 sn  SQNR:  64.4  21.9  19.6  17.0  16.0  15.0  13.6  13.2  13.4  13.3  13.2  13.0  12.6  12.4  12.6  13.3  14.7

=== K3. Hata kaynağı: bloktan bloğa SQNR düşüşü (INT8 entropi); en büyük iki düşüş ===
blok çıkışı relu_3    (sıra  1): SQNR 34.77 -> 25.82 dB  düşüş 8.95 dB
blok çıkışı relu_6    (sıra  2): SQNR 25.82 -> 22.10 dB  düşüş 3.72 dB
blok çıkışı relu_9    (sıra  3): SQNR 22.10 -> 19.09 dB  düşüş 3.01 dB
blok çıkışı relu_18   (sıra  6): SQNR 17.29 -> 15.96 dB  düşüş 1.33 dB
blok çıkışı relu_12   (sıra  4): SQNR 19.09 -> 18.08 dB  düşüş 1.00 dB
```

Okuma. (1) FP16: stem çıkışında 64,4 dB, son blokta 45,4 dB; yüksek ve yavaş azalır. INT8 (entropi): stem çıkışında zaten 34,8 dB; yani INT8 kaybının önemli bir parçası stem'de (girdi görüntüsünün nicemlenmesi ve ilk evrişim) doğar. Son blokta 16,2 dB. (2) FP8 stem çıkışında FP16 ile aynıdır (64,4): ModelOpt FP8'de stem evrişimini ve girdiyi nicemlemedi. İlk artık blokta 21,9 dB'ye düşer. (3) Blok başına düşüş (K3): INT8'de en büyük düşüş `relu_3` (layer1.0, 8,95 dB), sonra layer1.1 (3,72 dB) ve layer1.2 (3,01 dB). Hata ağın başında doğar ve sonra yavaş birikir (Δ küçülür). (4) Entropi, max'ten blok çıkışlarında 1-2 dB iyidir (örn. son blokta 16,2 ve 15,1 dB).

#### Bölüm M1-M3: hassas blokları FP16'da tutmak

K3'te en büyük iki düşüşü veren bloklar (layer1.0 ve layer1.1) seçilir; bu 7 evrişim `nodes_to_exclude` ile FP16'da kalır. Karşılaştırma `int8_koru`: yalnız stem evrişimi FP16'dadır (fc zaten nicemlenmemişti).

```
def blok_adi_sirasi():
    """blok çıkışı sırası (1..16) -> 'layerX.Y' adı."""
    ad = []
    for k, n in zip((3, 4, 6, 3), (1, 2, 3, 4)):
        ad += [f"layer{n}.{j}" for j in range(k)]
    return ad


def karma():
    import torch
    trt_yukle()
    d = oku()
    dus = sorted(d["dusus"], reverse=True)
    secilen = [blok_adi_sirasi()[i - 1] for _, _, i in dus[:2]]
    baslik(1, "Hassas blokları seç: SQNR düşüşü en büyük iki bloğun evrişimleri FP16'da kalsın")
    print(f"seçilen bloklar: {secilen}")
    bd = blok_dugumleri(onnx_fp32())
    haric = [f"^{n}$" for b in secilen for n in bd[b]]
    print(f"FP16'da bırakılan evrişim düğümü sayısı: {len(haric)} / 53")
    yol, sn = nicemle("int8_hassas", "int8", "entropy", 256, haric)
    print(f"nicemleme {sn:.1f} sn  Q/DQ {dict(qdq_say(yol))}")
    derle(["int8_hassas"], no=2)
    kaydet("hassas_bloklar", secilen)
    baslik(3, "Hassas model: blok çıkışlarında SQNR (dB), FP32'ye göre (aynı 8 görüntü)")
    from polygraphy.comparator import RunResults
    cik = blok_cikislari(onnx_fp32())
    rc, sn, log = pg_calistir(onnx_yolu("int8_hassas"), cik, g("pg_int8_hassas.json"), True)
    assert rc == 0, log[-600:]
    ref = sessiz(RunResults.load, g("pg_ref.json"))[0][1][0]
    r = sessiz(RunResults.load, g("pg_int8_hassas.json"))[0][1][0]
    s = [sqnr_db(ref[c], np.asarray(r[c], np.float32)) for c in cik]
    print(f"int8_hassas derleme+koşu {sn:5.1f} sn  SQNR: " + " ".join(f"{v:5.1f}" for v in s))
    k = d["katman"]
    print(f"int8_ent    (karşılaştırma)           SQNR: " + " ".join(f"{v:5.1f}" for v in k["sqnr"]["int8_ent"]))
    k["sqnr"]["int8_hassas"] = s
    kaydet("katman", k)
```

```
=== M1. Hassas blokları seç: SQNR düşüşü en büyük iki bloğun evrişimleri FP16'da kalsın ===
seçilen bloklar: ['layer1.0', 'layer1.1']
FP16'da bırakılan evrişim düğümü sayısı: 7 / 53
nicemleme 46.2 sn  Q/DQ {'Q ağırlık': 46, 'Q etkinleştirme': 47, 'DQ': 93}

=== M2. Derleme: her model güçlü tipli ağ olarak, aynı profil (1, 8, 32), 2 GiB çalışma alanı ===
int8_hassas   ağ 732 katman  derleme   23.1 sn  plan   27.7 MiB   (INT8 entropi, hassas 2 blok FP16)

(plan zaten diskteyse derleme atlanır ve ilk derlemenin süresi yazılır)

=== M3. Hassas model: blok çıkışlarında SQNR (dB), FP32'ye göre (aynı 8 görüntü) ===
int8_hassas derleme+koşu  30.7 sn  SQNR:  34.8  27.6  23.2  20.2  19.0  18.2  16.8  16.2  15.9  15.6  15.4  14.6  13.7  13.3  13.5  14.4  16.7
int8_ent    (karşılaştırma)           SQNR:  34.8  25.8  22.1  19.1  18.1  17.3  16.0  15.5  15.2  15.0  14.8  14.2  13.3  12.9  13.1  14.0  16.2
```

Okuma. (1) Hassas model blok SQNR'sini yükseltir: ilk blokta 25,8 → 27,6 dB, son blokta 16,2 → 16,7 dB. (2) Ama O2 tablosunda `int8_hassas`: top-1 76, 59, uyum %96, 28, logit SQNR 23, 54 dB, batch 32'de 3, 18 ms (`int8_ent`: 76, 51; %95, 90; 22, 80 dB; 2, 80 ms). Kazanç küçük ve gecikme bedeli var. (3) `int8_koru` (yalnız stem FP16) uyumda %96, 94 ve SQNR'de 23, 95 dB ile hassas modelden iyidir, ama top-1 76, 08'dir; top-1 farkları standart hata içindedir. K2'deki stem kaybı (34,8 dB) tahmini ipucuyla uyumludur; K3'ün sıralaması stem'in kendi kaybını (girdiden stem çıkışına) içermez, çünkü Δᵢ yalnız blok çıkışları arasındadır. Ders: Δᵢ vekili *bütün* kaynakları göstermez; ilk bloktan önceki parçayı ayrıca incele.

#### Bölüm Ş: şekiller

`sekil` aşaması üç PNG üretir (matplotlib; `kod/cikti/0015_*.png`).

![Blok çıkışlarında FP32'ye göre SQNR: FP16, INT8 entropi, INT8 max, FP8 ve hassas INT8](gorsel/k4-sek-03.png)

*Şekil 3. Blok çıkışlarında SQNR (dB). FP16 yüksekte ve yavaş azalır; INT8 stem'de 34,8 dB'ye düşer ve ilk bloklarda hızla kaybeder; FP8'in stem noktası FP16'dadır (stem nicemlenmedi). Hassas model (ilk iki blok FP16) INT8'den 1-2 dB yukarıdadır.*

![Doğruluk ve gecikme: her motor için top-1 ve batch 32 GPU süresi](gorsel/k4-sek-04.png)

*Şekil 4. Doğruluk (top-1, 1000 sınıf) ve batch 32 GPU süresi. Dikey eksendeki farklar standart hata (0,68 puan) içindedir; yatay eksende FP32 ile diğerleri arasında büyük fark vardır.*

![Kalibrasyon eşiğinin ölçülen tepeye oranı: max ve entropi histogramı](gorsel/k4-sek-05.png)

*Şekil 5. *T*/*a*ₘₐₓ dağılımı (INT8, 53 tensör). Max bire yapışıktır; entropi 0,32-0,97 aralığına yayılır ve medyanı 0,61'dir.*

**Tespit metriği.** Bu derste yalnız sınıflandırma ölçüldü. Tespitte aynı mantık geçerlidir: FP32 ve nicemlenmiş modeli *aynı* değerlendirme koduyla, aynı eşiklerle çalıştır ve mAP (örneğin mAP@[0,5:0,95]) farkına bak; ayrıca kutuların FP32 ile eşleşme oranına (uyum karşılığı) bak. Tespit başlığı özellikle aykırı değerlere duyarlıdır (kutu regresyon çıkışları). Tespit için ölçüm bu derste *yapılmadı*; YOLO ile Ders 0019'da yapılacak.

### Sık yapılan hatalar

**Hata 1: INT8 için bayrak ya da kalibratör aramak.** Belirti: eski örnekteki `config.set_flag(trt.BuilderFlag.INT8)` ve `config.int8_calibrator = ...` bu sürümde `AttributeError` verir. Neden: TensorRT 11.5'te `BuilderFlag` içinde `INT8`, `FP8`, `FP16` ve `OBEY_PRECISION_CONSTRAINTS` yok; `IInt8Calibrator` yok (Bölüm U1); ağ güçlü tipli. Düzeltme: Q/DQ'lu ONNX üret (ModelOpt) ve ayrıştırıcıya ver; katman başına duyarlığı `layer.precision` ile değil, ONNX'te hangi düğümün Q/DQ'dan geçtiğiyle belirle.

**Hata 2: Yalnız top-1'e bakıp "kayıp yok" demek.** Belirti: INT8 top-1'i 76,51 %, FP32'nin 76,59 %'ine eşit görünür. Neden: top-1 net sayıdır; kayıp ve kazanç birbirini götürür. Ölçülen: `int8_ent`'te FP32'nin doğru bildiği 56 görüntü yanlışa gitti, 53 görüntü doğruya geldi; FP32 ile aynı tahmin oranı %95, 90. Düzeltme: top-1 ile birlikte FP32 ile uyum, logit SQNR ve (−/+) görüntü sayısını raporla; farkı standart hata ile karşılaştır (*n* = 3925 için ≈ 0,68 puan).

**Hata 3: "Entropi her zaman max'ten iyidir" ya da tersi.** Belirti: kalibrasyon yöntemi tartışması. Neden: entropi dağılım şeklini korur, MSE'yi değil. Yapay log-normal verinin MSE'sinde entropi max'ten kötü çıktı (E4: 23,16 ve 25,56 dB); ResNet-50 etkinleştirmelerinde logit SQNR'de entropi daha iyi (22, 80 ve 21, 28 dB) ve top-1 ayırt edilemez. Wu ve ark. (2004.09602, Tablo 5) da hiçbir yöntemin her ağda en iyi olmadığını bildirir. Düzeltme: iki yöntemi kendi verinle ölç; SQNR ve uyumu karşılaştır.

**Hata 4: Artık toplamda ölçek uyumunu unutmak.** Belirti: elle Q/DQ yazılan modelde artık bağlantı sonrası doğruluk çöker. Neden: iki girdinin ölçeği farklıysa ham tamsayılar toplanamaz (E3: 1,40 ve doğrusu 2,00). Düzeltme: atlama girdisini nicemle (`Add`'in iki girdisi de DQ ile gerçele ya da ortak ölçeğe dönsün); ModelOpt grafında 16 `Add`'in hepsinde atlama girdisi DQ'dan gelir (U5).

**Hata 5: FP8 ölçeğini kalibratörden beklemek.** Belirti: FP8 ölçeği *a*ₘₐₓ/448 sanılır. Neden: ModelOpt 0.48 FP8 ölçeğini INT8 ölçeğinden ×448/127 ile türetir; ölçülen 448 *s*/*a*ₘₐₓ = 12,44 (Bölüm U6), yani ölçek *a*ₘₐₓ/36. Bu ağda doğruluk farkı ölçülemedi (top-1 75, 46 ve 75, 75), ama farklı bir ağda aralığın yalnız %8'i kullanılır. Düzeltme: üretilen ONNX'in ölçeklerini oku (U6 gibi) ve ölçek kuralını doğrula.

**Hata 6: Gecikmeyi tek koşuyla kıyaslamak.** Belirti: INT8 ya da FP8 "daha yavaş" çıkar. Neden: paylaşılan GPU'da aynı FP32 motor batch 32'de 8,76 ve 10,77 ms ölçüldü (%23 sapma); yapısı aynı iki INT8 motor (`int8_ent` ve `int8_ent_n16`) birbirinden %4 ayrıldı. Düzeltme: modelleri turlara serpiştir, her tur medyan al, en küçüğü seç; gürültü büyüklüğünü aynı yapıdaki iki motorla ölç.

**Hata 7: Hassas katmanı tek vekille seçmek.** Belirti: en çok SQNR düşüren iki blok FP16'ya alınır, kazanç küçük kalır. Neden: Δᵢ yalnız bloklar arası düşüşü gösterir; stem'in kaybı (34,8 dB) listeye girmez. Ölçülen: hassas model uyumda %96, 28, yalnız stem'i FP16 bırakan model %96, 94. Düzeltme: Wu ve ark. §5.1 gibi tek tek duyarlık ölçümü ya da vekili ilk bloktan önceki parçayla birlikte kullan; sonucu tabloyla doğrula.

**Hata 8: Kalibrasyon kümesini küçük ve tek tip seçmek.** Belirti: yeni veride beklenmedik kayıp. Neden: kalibrasyon 54 ölçeğin 9'unu 16 ve 256 görüntü arasında değiştirdi (U6). Bu veride 16 görüntü yetti (top-1 76, 56 ve 76, 51); bu, her veri için 16'ın yeteceği demek değildir. Düzeltme: kalibrasyon kümesini dağıtımı temsil edecek biçimde (sınıf ve koşul çeşitliliği) seç; boyutu ölçerek doğrula.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *s*ₓ = 0,02, `s_w = 0,004`, `s_y = 0,01` olan bir evrişimde int32 birikim 10675'tir. Çıktı `q_y` nedir?

a) 85

b) 107

c) 10675

d) 0,85

**Soru 2.** TensorRT 11.5'te bir ResNet-50'yi INT8 koşturmanın doğru yolu hangisidir?

a) Q/DQ düğümleri eklenmiş ONNX vermek (ör. ModelOpt) ve ayrıştırıcıdan geçirmek

b) `config.set_flag(trt.BuilderFlag.INT8)` ve bir `IInt8EntropyCalibrator2` vermek

c) Her katmana `layer.precision = trt.int8` atamak

d) FP16 motoru derleyip `engine.precision = INT8` yapmak

**Soru 3.** INT8 (max kalibrasyonu) modelde bir etkinleştirme tensörünün ölçülen tepesi *a*ₘₐₓ = 3,306'dır. Q düğümünün ölçeği (FP16 yuvarlaması göz ardı) nedir; aynı tensör ModelOpt FP8 modelinde hangi ölçeği alır?

a) 0,02603; FP8'de 0,09183 (*a*ₘₐₓ/36)

b) 0,02603; FP8'de 0,00738 (*a*ₘₐₓ/448)

c) 0,00738; FP8'de 0,02603

d) 0,02603; FP8'de 0,02603 (iki biçimde aynı ölçek)

**Soru 4.** Bu derste INT8 (entropi) motorda top-1 FP32'ye eşit (76,51 ve 76,59), uyum %95,90, −56/ + 53. Hangi yorum doğrudur?

a) Top-1 farkı standart hata içindedir ama tahminlerin yaklaşık %4'ü değişti; "kayıp yok" demek için uyumu ve görüntü bazında farkı da raporla

b) Uyum %95,90 olduğundan model %4,1 daha kötüdür

c) Top-1 eşit olduğundan nicemleme kayıpsızdır

d) −56/ + 53 FP32'nin hatalı olduğunu gösterir

**Soru 5.** Blok çıkışı SQNR'leri (INT8 entropi): stem 34,77 dB, layer1.0 25,82 dB, layer1.1 22,10 dB, layer1.2 19,09 dB. Bir sonraki karar için hangisi doğrudur?

a) En büyük blok düşüşü layer1.0'dadır (8,95 dB); ama stem'in kendi kaybı bu sıralamada görünmez ve ayrıca ölçülmelidir

b) Hata son bloklarda doğar, o yüzden son blokları FP16'ya almalıyız

c) Stem'de SQNR yüksek olduğundan stem güvenlidir

d) Düşüşler eşit olduğundan hiçbir blok seçilemez

### Kendin yap

1. **Q/DQ'yu elle uygula.** *x* = (1,0; − 0,5; 0,25), *w* = (0,8; 0,4; − 0,6); *a*ₓ = 1,0, `a_w = 0,8`, `a_y = 1,0`. INT8 simetrik ölçekleri, *q*ₓ, `q_w`, int32 birikimi, *M* ve `q_y`'yi hesapla; FP32 çıktıyla karşılaştır. **Cevap:**  *s*ₓ = 1/127 = 0,007874, `s_w = 0,8/127 = 0,006299`, `s_y = 1/127 = 0,007874`. *q*ₓ = (127; − 64; 32) (−0,5/0,007874 = −63,5 → −64, çifte yuvarlama −64; 0,25/0,007874 = 31,75 → 32). `q_w = (127; 64; − 95)` (0,4/0,006299 = 63,5 → 64; −0,6/0,006299 = −95,25 → −95). Birikim: 127·127 + (−64)(64) + 32·(−95) = 16129 − 4096 − 3040 = 8993. `M = s_x s_w/s_y = s_w = 0,006299` (çünkü `s_x = s_y`); `8993·0,006299 = 56,65 → q_y = 57`; 57·0,007874 = 0,4488. FP32: 0,8 − 0,2 − 0,15 = 0,45. Hata 0,0012, adımın yarısından (0,0039) küçük. Kodla sınamak için E1 bölümündeki hesabı bu sayılarla çalıştır.
2. **Entropi eşiğini yorumla.** Bölüm U6 çıktısıyla: entropi kalibrasyonunda tensörlerin kaçta kaçı tepeden en az %10 küçük bir eşik aldı, medyan oran nedir ve bu hangi riski taşır? Bu riski görmek için hangi ölçümü yaparsın? **Cevap:**  53 tensörün 52'sinde `T < 0,9 a_(max)`; medyan *T*/*a*ₘₐₓ = 0,6055, en küçüğü 0,319 (`relu_47`). Risk: kalibrasyon kümesinde görülmeyen, ama gerçek veride görünen büyük değerler kırpılır; kırpma hatası (Matematik 2'deki ikinci terim) büyür. Ölçüm: eşiğin üstüne çıkan değerlerin oranını kalibrasyon *dışı* veride say; ya da INT8 modelin FP32 ile uyumunu ve logit SQNR'yi ayrı bir veride ölç (bu derste Imagenette val: uyum %95, 90, SQNR 22, 80 dB).
3. **Hassas katman kararı.** O2 tablosundan `int8_ent`, `int8_koru` ve `int8_hassas` için uyum, SQNR ve batch 32 süresini karşılaştır. Hangisini üretime önerirsin ve kararı hangi ek ölçümle sağlamlaştırırsın? **Cevap:**  Uyum: %95, 90, %96, 94, %96, 28; SQNR 22, 80, 23, 95, 23, 54 dB; batch 32 2, 80, 3, 05, 3, 18 ms. Yalnız stem'i FP16'da bırakmak en yüksek uyumu ve en yüksek SQNR'yi verir; batch 32 süresi %9 artar (yapısı aynı iki motorun gürültü farkı %4 olduğundan bu artış gerçek bir bedeldir). Hassas iki blok FP16 olunca süre %14 artar ve etkinleştirme belleği 145, 5 MiB'e çıkar (INT8: 72, 0 MiB); SQNR kazancı daha küçüktür. Öneri: `int8_koru` ile başla. Ek ölçüm: kendi veride (kalibrasyon dışı) uyum ve hedef metrik (tespitte mAP); farkı standart hata ya da bootstrap aralığıyla karşılaştır; gecikmeyi turlara serpiştirerek tekrar ölç.

**Medium yazısı fikri.** Başlık: "TensorRT 11'de INT8 bayrağı yok: Q/DQ'yu grafta okumak ve entropi eşiğinin %40'ı kırptığını ölçmek". Üç şekil: (1) Şekil 1 (örtük ve açık nicemleme); (2) Şekil 3 (blok SQNR, stem kaybı); (3) Şekil 5 (*T*/*a*ₘₐₓ dağılımı).

## Konu 5: TensorRT eklentisi yazmak

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0014).** ONNX'ten TensorRT motoruna giderken ayrıştırıcı bilinmeyen bir operatörle karşılaşırsa ne olur?

**Soru 2 (Ders 0001).** bir çekirdeğin süresi için bellek bant genişliğine dayalı alt sınır nasıl hesaplanır?

**Soru 3 (Ders 0004).** CUDA akışı nedir ve bir çekirdeği "hangi akışta" başlatmak neden önemlidir?

### Neden gerekli

TensorRT'nin yerleşik operatörleri çoğu modeli kapsar; kapsamadığı üç durumda eklenti yazarsın:

- **Desteklenmeyen operatör.** Ayrıştırıcı düğümü tanımaz (Bölüm G1: `ok=False`, "Plugin not found").
- **Özel son işleme.** Detektör başlığının çıktısını (uzaklıklar ve sınıf logitleri) kutuya, skora ve sınıfa çevirmek model dışı koddur; GPU'da kalırsa CPU'ya hiç inmez.
- **Füzyon fırsatı.** Aynı çözümü standart ONNX operatörleriyle yazınca ağ 30 katman olur; TensorRT'nin kendi füzyonu bunu 9 motor katmanına indirir (G2). Eklentili motor 2 katmandır (eklenti ve TensorRT'nin eklediği bir yardımcı katman).

Bu derste ölçülen sayılar (RTX 5070 Ti, GPU canlı uygulamayla paylaşılıyor; *N* = 8400 çıpa, 80 sınıf):

- **Doğruluk:** eklenti çıktısı PyTorch karşılığıyla birebir aynı: kutu farkı 0, skor farkı 0, sınıf kimliği farkı 0 (batch 1, 4, 8; Bölüm G3). Standart operatörlerle derlenen motorun skorunda 1,19×10⁻⁷ fark var.
- **Süre (tek çağrı, en küçük tur medyanı):** batch 8'de eklenti (V3) 0,057 ms, standart motor 0,154 ms, PyTorch 0,111 ms. V3 eklentisi standart motordan 2,70 kat hızlı. Batch 1'de 0,043 ms ve 0,062 ms: 1,44 kat.
- **Bedel 1:** Python eklentisi her çağrıda Python'a geri döner. Çekirdeklerin kendi süresi batch 8'de 0,037 ms, eklentili motor 0,057 ms: yaklaşık 0,020 ms (20 mikrosaniye) Python ve TensorRT yükü. `tensorrt.plugin` ile yazılan sürüm daha yavaştı (0,091 ve 0,170 ms).
- **Bedel 2:** plan eklentinin kodunu taşımaz. Yeni süreçte creator kayıtlı değilse motor yüklenir ama yürütme bağlamı kurulamaz (Bölüm Y1).

GPU başka işlerle paylaşılıyor. Aynı ölçüm turlarında en küçük ve en büyük tur medyanı arasında 3 ile 10 kat fark var (G5). Bu derste her sayı "9 turun en küçüğü"dür; mutlak milisaniyeleri değil, sıralamayı ve kat oranlarını yorumla.

### Sezgi

Eklenti, TensorRT'ye "bu kutunun içini ben doldururum" demektir. TensorRT dört şeyi senden öğrenmek ister: (1) çıktının tipi ve şekli nedir, (2) hangi tip ve düzen birleşimlerini destekliyorsun, (3) ne kadar ek belleğe (çalışma alanı) ihtiyacın var, (4) çalıştırırken hangi GPU işini hangi akışa koyuyorsun. Geri kalan (bellek ayırma, sıralama, profil, serileştirme) TensorRT'dedir. Şekil 1 bu sorumluluk bölüşümünü yaşam döngüsü boyunca gösterir.

![IPluginV3 eklentisinin derleme ve çalışma zamanı yaşam döngüsü: ONNX düğümü, creator, çıktı tipi ve şekli, biçim birleşimleri, çalışma alanı, serileştirme alanları; yükleme, creator araması, bağlama ekleme, enqueue](gorsel/k5-sek-01.png)

*Şekil 1. Eklenti yaşam döngüsü. Yöntem adları kurulu `tensorrt` 11.5'in `IPluginV3OneCore/OneBuild/OneRuntime` üyelerinden alındı (Bölüm K1). Ölçülen halka: yeni süreçte creator yoksa bağlam kurulamaz (Y1). Yöntemlerin çağrı sırası arayüz adlarından okunmuştur; bu derste her yöntemin çağrı anı ayrı ayrı izlenmedi.*

İkinci sezgi füzyondur. Standart yol, sınıf logitlerini (*B*×*N*×80 kayan nokta, batch 8'de 21,5 MB) en az iki kez okur: bir kez `ReduceMax` için, bir kez `ArgMax` için. Eklenti tek geçişte hem en büyüğü hem sırasını bulur ve kutuyu aynı çekirdekte yazar. Şekil 2 akışı gösterir.

![Eklentinin iki çekirdeği: çıpa tablosu çalışma alanına yazılır, kutu çözme çekirdeği uzaklıkları ve sınıf logitlerini okuyup kutu, skor ve sınıf kimliği yazar](gorsel/k5-sek-02.png)

*Şekil 2. Eklentinin veri akışı. Boyutlar Bölüm E3'tedir: batch 8'de okunan 22,58 MB, yazılan 1,61 MB. Çalışma alanı batch'e bağlı değildir.*

### Matematik: adım adım

**Gösterim.** *S*: girdi çözünürlüğü (640); *s*ₗ: seviye *l*'nin adımı (8, 16, 32); *g*ₗ = *S*/*s*ₗ: ızgara kenarı (80, 40, 20); *N*: çıpa sayısı; *B*: batch; *C*: sınıf sayısı (80); **d** = (*l*, *t*, *r*, *b*): çıpadan dört kenara uzaklık (ızgara biriminde); `a = (a_x, a_y)`: çıpa merkezi; *σ*: sigmoid; *BW*: bellek bant genişliği. Bu bölümdeki tanımlar bu dersin kod konvansiyonudur (YOLO tarzı başlıkların yaygın düzeni); eklenti arayüzüne dair iddialar TensorRT Developer Guide ve kurulu `tensorrt` 11.5 paketindendir (Bölüm K1).

#### 1. Çıpa ızgarası ve indeks çözümü

![Türetme kartı: 1. Çıpa ızgarası ve indeks çözümü](gorsel/k5-tur-01.png)

*Türetme kartı: Çıpa ızgarası ve indeks çözümü (adımlar numaralı).*

#### 2. Uzaklıktan kutuya

Başlık, kutuyu çıpadan dört kenara olan uzaklıklarla verir. Piksel koordinatları:

![Formül: x_1 = (a_x - l)\,s,\quad y_1 = (a_y - t)\,s,\quad x_2 = (a_x + r)\,s,\quad y_2 = (a_y + b)\,s.](gorsel/k5-form-01.png)

![Türetme kartı: 2. Uzaklıktan kutuya](gorsel/k5-tur-02.png)

*Türetme kartı: Uzaklıktan kutuya (adımlar numaralı).*

#### 3. Sınıf skoru: en büyük logitte sigmoid

İddia: maxₖ *σ*(*c*ₖ) = *σ*(maxₖ *c*ₖ) ve arg maxₖ *σ*(*c*ₖ) = arg maxₖ *c*ₖ.

![Türetme kartı: 3. Sınıf skoru: en büyük logitte sigmoid](gorsel/k5-tur-03.png)

*Türetme kartı: Sınıf skoru: en büyük logitte sigmoid (adımlar numaralı).*

#### 4. Çıktı şekli, dinamik batch ve çalışma alanı

![Türetme kartı: 4. Çıktı şekli, dinamik batch ve çalışma alanı](gorsel/k5-tur-04.png)

*Türetme kartı: Çıktı şekli, dinamik batch ve çalışma alanı (adımlar numaralı).*

#### 5. Neden hızlanır: bellek trafiği alt sınırı

![Türetme kartı: 5. Neden hızlanır: bellek trafiği alt sınırı](gorsel/k5-tur-05.png)

*Türetme kartı: Neden hızlanır: bellek trafiği alt sınırı (adımlar numaralı).*

### Elle örnek

Aşağıdaki her sayı Bölüm E1-E6 çıktısında vardır; kod aynı hesabı yapar.

#### Adım 1: indeks 6443'ten çıpa ve kutu

- *i* = 6443. *o* = (0, 6400, 8000) olduğundan `6400 ≤ 6443 < 8000`: seviye 1 (adım *s* = 16, *g* = 40).
- *j* = 6443 − 6400 = 43. `g_y = ⌊43/40⌋ = 1`, *g*ₓ = 43 − 40 = 3. Çıpa: **a** = (3,5; 1,5).
- **d** = (1,2; 0,8; 2,0; 1,6). *x*₁ = (3,5 − 1,2)·16 = 2,3·16 = 36,8. *y*₁ = (1,5 − 0,8)·16 = 0,7·16 = 11,2. *x*₂ = (3,5 + 2,0)·16 = 5,5·16 = 88,0. *y*₂ = (1,5 + 1,6)·16 = 3,1·16 = 49,6.
- Kutu genişliği 88,0 − 36,8 = 51,2 piksel, yüksekliği 49,6 − 11,2 = 38,4 piksel.

#### Adım 2: sınıf skoru

Logitler (−1,3; 2,2; 0,4). En büyüğü 2,2 (sınıf 1). `σ(2,2) = 1/(1 + e^(−2,2)) = 1/(1 + 0,11080) = 0,90025`. Üç sigmoidin en büyüğü de 0,90025 (Bölüm 3'ün iddiası): *σ*(−1,3) = 0,21417, *σ*(0,4) = 0,59869. PyTorch karşılığı kutuyu (36,8; 11,2; 88,0; 49,6), skoru 0,90025, sınıfı 1 verir (E2).

#### Adım 3: sayılar ve bayt

- Çalışma alanı: 8400·3·4 = 100 800 bayt. TensorRT'nin yürütme belleğinde V3 motoru, QDP motorundan 100 864 bayt fazla ayırdı (G2): 64 bayt fark (büyük olasılıkla hizalama payı; ayrıca doğrulanmadı).
- Batch 8: iş parçacığı 67 200, blok 263; girdi baytları 1 075 200 + 21 504 000; çıktı baytları 1 075 200 + 268 800 + 268 800 (E3).
- ReduceMax ve ArgMax'in ayrı işlenmesi logit okumasını 2×21,50 = 43,01 MB yapar; eklenti 21,50 MB okur (E4). ArgMax'in int64 çıktısı 0,538 MB'dır; eklenti int32 ile 0,269 MB yazar.
- Alt sınır süreleri: batch 1 için 3,38 *μ*s, batch 8 için 27,00 *μ*s (E5).

```
=== E1. seviye kaydırmaları ve çıpa sayısı ===
img=640 adımlar=[8, 16, 32] ızgaralar=[80, 40, 20] çıpa/seviye=[6400, 1600, 400] N=8400
seviye başlangıç kaydırmaları=[0, 6400, 8000, 8400]
çıpa tablosu şekli=(8400, 3) bayt=100800 (çalışma alanı: N*3*4 = 100800)
tablo[0]=[0.5, 0.5, 8.0]  tablo[6400]=[0.5, 0.5, 16.0]  tablo[8399]=[19.5, 19.5, 32.0]
```

```
=== E2. tek çıpanın çözümü (seviye 1, adım 16) ===
i=6443 yerel j=43 ızgara=40 gy=1 gx=3  çıpa=(3.5, 1.5) adım=16.0
l,t,r,b=[1.2, 0.8, 2.0, 1.6]  x1=(3.5-1.2)*16=36.8  y1=(1.5-0.8)*16=11.2  x2=(3.5+2.0)*16=88.0  y2=(1.5+1.6)*16=49.6
sınıf logitleri=[-1.3, 2.2, 0.4]  en büyük=2.2 (sınıf 1)  sigmoid=0.90025  (sigmoid tekdüze: sigmoid(max) = max(sigmoid) = 0.90025)
PyTorch karşılığı: kutu=[36.8, 11.2, 88.0, 49.6] skor=0.90025 sınıf=1
```

```
=== E4. füzyon kazancı: ham bellek trafiği (batch 8) ===
ayrı işlemler: cls en az iki kez okunur (ReduceMax ve ArgMax): 43.01 MB; eklenti: bir kez: 21.50 MB; ArgMax int64 çıktısı 0.538 MB yerine int32 0.269 MB
```

```
=== E5. bellek bant genişliği alt sınırı (RTX 5070 Ti: 896 GB/s, Ders 0001) ===
batch 1: toplam bayt=3024000 (3.024 MB)  alt sınır süre = bayt/896e9 = 3.38 us
batch 8: toplam bayt=24192000 (24.192 MB)  alt sınır süre = bayt/896e9 = 27.00 us
```

### Kod: iki çekirdekli kutu çözme eklentisi (IPluginV3 ve tensorrt.plugin)

Dosya: `asama-8/kod/0016_tensorrt_eklenti.py`. Aşamalar: `elle` (E1-E6), `kayit` (K1-K2) (CPU); `gpu1` (G1-G5) ve `yukle` (Y1-Y2) (GPU; `gpu_calistir.py` ile); `sekil`. Her GPU çalıştırması 10 dakikanın altındadır. Çıktılar `kod/cikti/0016_cikti.txt` dosyasındaki gerçek çıktıdır.

```
.venv-gpu\Scripts\python.exe -X utf8 kod\0016_tensorrt_eklenti.py --asama elle      # E1-E6
.venv-gpu\Scripts\python.exe -X utf8 kod\0016_tensorrt_eklenti.py --asama kayit     # K1-K2
python ..\araclar\gpu_calistir.py .venv-gpu\Scripts\python.exe -X utf8 kod\0016_tensorrt_eklenti.py --asama gpu1    # G1-G5
python ..\araclar\gpu_calistir.py .venv-gpu\Scripts\python.exe -X utf8 kod\0016_tensorrt_eklenti.py --asama yukle   # Y1-Y2 (yeni süreç)
.venv-gpu\Scripts\python.exe -X utf8 kod\0016_tensorrt_eklenti.py --asama sekil
```

**Araç notu.** Bu makinede `nvcc`, MSVC ve `trtexec` yoktur. Çekirdekler CuPy `RawModule` ile (NVRTC) derlenir; eklenti Python'da yazılır (`IPluginV3` Python bağlaması). C++ eklentisi yazılmadı ve derlenmedi: C++ ile Python farkı bu bölümün sonunda belgeye ve ölçülene dayanarak anlatılır.

#### Bölüm E: referans ve çıpa tablosu (CPU)

Referans PyTorch hesabı eklentiyi doğrulayan ölçüttür; çıpa tablosu çekirdek 1'in NumPy karşılığıdır.

```
def cipa_tablosu(img=IMG, strides=STRIDES):
    """(N,3): çıpa merkezi gx+0,5, gy+0,5 (ızgara birimi) ve adım. Sıra: seviye seviye, her seviyede satır satır."""
    satir = []
    for s in strides:
        g = img // s
        for gy in range(g):
            for gx in range(g):
                satir.append((gx + 0.5, gy + 0.5, float(s)))
    return np.array(satir, dtype=np.float32)


def ref_coz(dist, cls, tab):
    """PyTorch referansı. dist (B,N,4) = l,t,r,b (ızgara birimi); cls (B,N,C) logit; tab (N,3)."""
    import torch
    a = tab[:, :2].unsqueeze(0)
    s = tab[:, 2:3].unsqueeze(0)
    x1y1 = (a - dist[..., :2]) * s
    x2y2 = (a + dist[..., 2:]) * s
    kutu = torch.cat([x1y1, x2y2], dim=-1)
    m, k = cls.max(dim=-1)
    return kutu, torch.sigmoid(m), k.to(torch.int32)
```

#### Bölüm K1-K2: arayüz ve hazır eklentiler (CPU)

`EfficientNMS_TRT` hazır eklentidir: `init_libnvinfer_plugins` sonrası kayıt defterinde bulunur. Kayıt defterinde 20 V3 ve 47 eski tip creator vardır (toplam 67); EfficientNMS eski tip (`IPluginCreator`) creator'dır.

```
=== K1. kurulu TensorRT'nin IPluginV3 arayüzü ===
tensorrt 11.5.0.63
IPluginV3OneCore: ['plugin_name', 'plugin_namespace', 'plugin_version']
IPluginV3OneBuild: ['DEFAULT_FORMAT_COMBINATION_LIMIT', 'configure_plugin', 'format_combination_limit', 'get_output_data_types', 'get_output_shapes', 'get_valid_tactics', 'get_workspace_size', 'metadata_string', 'num_outputs', 'supports_format_combination', 'timing_cache_id']
IPluginV3OneRuntime: ['attach_to_context', 'enqueue', 'get_fields_to_serialize', 'on_shape_change', 'set_tactic']
IPluginCreatorV3One: ['create_plugin', 'field_names', 'name', 'plugin_namespace', 'plugin_version']
PluginCapabilityType: {'CORE': 0, 'BUILD': 1, 'RUNTIME': 2}
Quick* (tensorrt.plugin'in kullandığı): ['IPluginV3QuickAOTBuild', 'IPluginV3QuickBuild', 'IPluginV3QuickCore', 'IPluginV3QuickRuntime']
```

```
=== K2. hazır eklenti kayıt defteri: EfficientNMS ===
kayıtlı creator sayısı=67  türlere göre={'IPluginCreatorV3One': 20, 'IPluginCreator': 47}
NMS ailesi: [('EfficientNMS_Explicit_TF_TRT', '1'), ('EfficientNMS_Implicit_TF_TRT', '1'), ('EfficientNMS_TRT', '1')]
EfficientNMS_TRT alanları: [('score_threshold', 'FLOAT32'), ('iou_threshold', 'FLOAT32'), ('max_output_boxes', 'INT32'), ('background_class', 'INT32'), ('score_activation', 'INT32'), ('class_agnostic', 'INT32'), ('box_coding', 'INT32')]
özel eklentimiz (iyex::IyexBoxDecode) kayıt defterinde, kayıttan önce: False
```

Kullanım koşulu: hazır eklentiyi ağa eklemeden önce `init_libnvinfer_plugins` çağrılmalıdır (TensorRT Developer Guide: standart eklentiler yükleme ve kayıt ister). Alanlar (`score_threshold`, `iou_threshold`, `max_output_boxes`, `box_coding` vb.) creator'ın `field_names` listesindendir. Bu derste EfficientNMS bir ağa bağlanıp çalıştırılmadı; yalnız kaydı ve alanları okundu.

#### Bölüm C: çekirdekler (CuPy RawModule)

İki çekirdek: `cipa_tablosu` (çalışma alanına yazar), `kutu_coz` (her *b*·*N* + *i* için bir iş parçacığı). Python tarafındaki yardımcı `cekirdekleri_calistir` ham işaretçileri alır: TensorRT bize torch ya da CuPy dizisi değil, tamsayı adresi verir.

```
CEKIRDEK = r"""
extern "C" __global__ void cipa_tablosu(float* tab, const int* meta, int nlev, int n_toplam)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_toplam) return;
    int ofs = 0, l = 0;
    for (; l < nlev; ++l) {                       // i hangi seviyede?
        int cnt = meta[2 * l] * meta[2 * l];
        if (i < ofs + cnt) break;
        ofs += cnt;
    }
    int g = meta[2 * l], adim = meta[2 * l + 1];
    int j = i - ofs, gy = j / g, gx = j - gy * g;
    tab[3 * i]     = gx + 0.5f;
    tab[3 * i + 1] = gy + 0.5f;
    tab[3 * i + 2] = (float)adim;
}

extern "C" __global__ void kutu_coz(const float* dist, const float* cls, const float* tab,
                                    float* kutu, float* skor, int* kimlik, int n, int nc, int toplam)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;      // idx = b * n + i
    if (idx >= toplam) return;
    int i = idx % n;
    float ax = tab[3 * i], ay = tab[3 * i + 1], s = tab[3 * i + 2];
    const float* d = dist + 4 * (long long)idx;
    kutu[4 * (long long)idx]     = (ax - d[0]) * s;
    kutu[4 * (long long)idx + 1] = (ay - d[1]) * s;
    kutu[4 * (long long)idx + 2] = (ax + d[2]) * s;
    kutu[4 * (long long)idx + 3] = (ay + d[3]) * s;
    const float* c = cls + (long long)idx * nc;
    float m = c[0];
    int k = 0;
    for (int j = 1; j < nc; ++j) if (c[j] > m) { m = c[j]; k = j; }
    skor[idx] = 1.0f / (1.0f + expf(-m));                  // sigmoid tekdüze: sigmoid(max) = max(sigmoid)
    kimlik[idx] = k;
}
"""
MOD = cp.RawModule(code=CEKIRDEK)
K_TAB = MOD.get_function("cipa_tablosu")
K_COZ = MOD.get_function("kutu_coz")
```

```
def ptr(p):
    return np.intp(p)


def meta_dizisi(img, strides):
    return cp.asarray(np.array([[img // s, s] for s in strides], dtype=np.int32).ravel())


def cekirdekleri_calistir(dist_p, cls_p, kutu_p, skor_p, kimlik_p, tab_p, batch, n, nc, meta, nlev):
    """İki çekirdek: (1) çıpa tablosu (çalışma alanına), (2) kutu çözme. Geçerli CuPy akışında çalışır."""
    K_TAB(((n + 255) // 256,), (256,), (ptr(tab_p), ptr(meta.data.ptr), np.int32(nlev), np.int32(n)))
    top = batch * n
    K_COZ(((top + 255) // 256,), (256,),
          (ptr(dist_p), ptr(cls_p), ptr(tab_p), ptr(kutu_p), ptr(skor_p), ptr(kimlik_p),
           np.int32(n), np.int32(nc), np.int32(top)))
```

#### Bölüm V3: elle `IPluginV3` eklentisi

Üç yetenek aynı nesnede: `get_capability_interface` kendini döndürür. Yöntemler yaşam döngüsü sırasıyla gruplandı (CORE, BUILD, RUNTIME).

```
V3_IZ = {"cagri": 0}


class KutuCoz(trt.IPluginV3, trt.IPluginV3OneCore, trt.IPluginV3OneBuild, trt.IPluginV3OneRuntime):
    def __init__(self, img=IMG, strides=None):
        for sinif in (trt.IPluginV3, trt.IPluginV3OneCore, trt.IPluginV3OneBuild, trt.IPluginV3OneRuntime):
            sinif.__init__(self)
        self.plugin_namespace, self.plugin_name, self.plugin_version = NS, OP_AD, "1"
        self.num_outputs = 3
        self.img, self.strides = int(img), [int(s) for s in (strides or STRIDES)]
        self.meta = None

    # --- CORE
    def get_capability_interface(self, tur):
        return self                                      # üç yetenek tek nesnede

    def clone(self):
        yeni = KutuCoz(self.img, self.strides)
        return yeni

    # --- BUILD
    def get_output_data_types(self, input_types):
        return [trt.float32, trt.float32, trt.int32]

    def get_output_shapes(self, inputs, shape_inputs, eb):
        d = inputs[0]                                    # DimsExprs (B, N, 4): simgesel, B dinamik olabilir
        kutu, skor, kimlik = trt.DimsExprs(3), trt.DimsExprs(2), trt.DimsExprs(2)
        kutu[0], kutu[1], kutu[2] = d[0], d[1], eb.constant(4)
        skor[0], skor[1] = d[0], d[1]
        kimlik[0], kimlik[1] = d[0], d[1]
        return [kutu, skor, kimlik]

    def supports_format_combination(self, pos, in_out, num_inputs):
        desc = in_out[pos].desc
        if desc.format != trt.TensorFormat.LINEAR:
            return False
        beklenen = [trt.float32, trt.float32, trt.float32, trt.float32, trt.int32]
        return desc.type == beklenen[pos]

    def configure_plugin(self, inp, out):
        n = inp[0].desc.dims[1]
        toplam = sum(g * g for g in (self.img // s for s in self.strides))
        assert n == toplam, f"girdi N={n}, eklentinin alanlarından N={toplam}"

    def get_workspace_size(self, inp, out):
        return int(inp[0].desc.dims[1]) * 3 * 4          # çıpa tablosu: N * 3 * float32

    def get_valid_tactics(self):
        return []                                        # tek taktik (varsayılan)

    def get_fields_to_serialize(self):
        return trt.PluginFieldCollection([
            trt.PluginField("img_size", np.array([self.img], dtype=np.int32), trt.PluginFieldType.INT32),
            trt.PluginField("strides", np.array(self.strides, dtype=np.int32), trt.PluginFieldType.INT32)])

    # --- RUNTIME
    def attach_to_context(self, ctx):
        return self.clone()                              # her yürütme bağlamına ayrı nesne

    def on_shape_change(self, inp, out):
        pass

    def set_tactic(self, taktik):
        pass

    def enqueue(self, input_desc, output_desc, inputs, outputs, workspace, stream):
        b, n = int(input_desc[0].dims[0]), int(input_desc[0].dims[1])
        nc = int(input_desc[1].dims[2])
        if self.meta is None:
            self.meta = meta_dizisi(self.img, self.strides)
        V3_IZ["cagri"] += 1
        with cp.cuda.ExternalStream(stream):
            cekirdekleri_calistir(inputs[0], inputs[1], outputs[0], outputs[1], outputs[2], workspace,
                                  b, n, nc, self.meta, len(self.strides))
```

Creator, ONNX ayrıştırıcının ve serileştirilmiş planın eklentiyi bulduğu yerdir. `CREATOR` modül düzeyinde tutulur (Python nesnesi). `register_creator(creator, ad_alanı)` kaydı yapar.

```
class KutuCozCreator(trt.IPluginCreatorV3One):
    def __init__(self):
        trt.IPluginCreatorV3One.__init__(self)
        self.name, self.plugin_namespace, self.plugin_version = OP_AD, NS, "1"
        self.field_names = trt.PluginFieldCollection([
            trt.PluginField("img_size", np.array([], dtype=np.int32), trt.PluginFieldType.INT32),
            trt.PluginField("strides", np.array([], dtype=np.int32), trt.PluginFieldType.INT32)])

    def create_plugin(self, name, field_collection, phase):
        a = {f.name: f.data for f in field_collection}
        return KutuCoz(int(a["img_size"][0]), a["strides"].tolist())


CREATOR = KutuCozCreator()                                # Python nesnesi canlı kalmalı (yoksa kayıt boşa düşer)


def v3_kaydet():
    trt.get_plugin_registry().register_creator(CREATOR, NS)
```

#### Bölüm Q: `tensorrt.plugin` (QDP) ile aynı işlem

`@trtp.register` çıktı tip ve şeklini bildirir; `@trtp.impl` çalıştırır. Biçim birleşimi, serileştirme alanları, creator ve sınıf iskeleti kütüphane tarafından üretilir (kaynak: `tensorrt_bindings/plugin/_plugin_class.py`). Bedeli: çalışma alanı isteği yoktur; tabloyu eklenti kendi tutar (`QDP_IZ["tab"]`); G2'de QDP motorunun yürütme belleği 0,0 KiB'dir.

```
QDP_AD = OP_AD + "Q"
QDP_IZ = {"cagri": 0, "meta": None, "tab": {}}


@trtp.register(f"{NS}::{QDP_AD}")
def qdp_tanim(dist: trtp.TensorDesc, cls: trtp.TensorDesc, img_size: int,
              strides: npt.NDArray[np.int32]) -> Tuple[trtp.TensorDesc, trtp.TensorDesc, trtp.TensorDesc]:
    kutu = trtp.from_shape_expr((dist.shape_expr[0], dist.shape_expr[1], 4), dtype=trt.float32)
    skor = trtp.from_shape_expr((dist.shape_expr[0], dist.shape_expr[1]), dtype=trt.float32)
    kimlik = trtp.from_shape_expr((dist.shape_expr[0], dist.shape_expr[1]), dtype=trt.int32)
    return kutu, skor, kimlik


@trtp.impl(f"{NS}::{QDP_AD}")
def qdp_calistir(dist: trtp.Tensor, cls: trtp.Tensor, img_size: int, strides: npt.NDArray[np.int32],
                 outputs: Tuple[trtp.Tensor], stream: int) -> None:
    b, n, nc = int(dist.shape[0]), int(dist.shape[1]), int(cls.shape[2])
    QDP_IZ["cagri"] += 1
    if QDP_IZ["meta"] is None:
        QDP_IZ["meta"] = meta_dizisi(int(img_size), [int(s) for s in strides])
    if n not in QDP_IZ["tab"]:
        QDP_IZ["tab"][n] = cp.empty(n * 3, dtype=cp.float32)      # QDP'de çalışma alanı isteği yok: tabloyu kendimiz tutarız
    tab = QDP_IZ["tab"][n]
    with cp.cuda.ExternalStream(stream):
        cekirdekleri_calistir(dist.data_ptr, cls.data_ptr, outputs[0].data_ptr, outputs[1].data_ptr,
                              outputs[2].data_ptr, tab.data.ptr, b, n, nc, QDP_IZ["meta"], len(strides))
```

#### Bölüm O: ONNX'e özel düğüm ve eklentisiz taban çizgisi

Özel düğümde operatör adı creator'ın adıdır (`IyexBoxDecode`); alan adı ve sürüm `plugin_namespace` ve `plugin_version` öznitelikleridir; diğer öznitelikler creator'ın alanlarına gider. `domain` (`trt.plugins`) ONNX'in kendi biçimi için yazılır. Taban çizgisi aynı çözümün 10 standart düğümle yazılışıdır.

```
def girdi_cikti_bilgisi():
    gi = [helper.make_tensor_value_info("dist", TensorProto.FLOAT, ["B", N, 4]),
          helper.make_tensor_value_info("cls", TensorProto.FLOAT, ["B", N, NC])]
    co = [helper.make_tensor_value_info("kutu", TensorProto.FLOAT, ["B", N, 4]),
          helper.make_tensor_value_info("skor", TensorProto.FLOAT, ["B", N]),
          helper.make_tensor_value_info("kimlik", TensorProto.INT32, ["B", N])]
    return gi, co


def onnx_ozel(yol, op_ad):
    """Tek düğümlü graf: op_type=op_ad, domain=trt.plugins; alan adı ve sürüm düğüm özniteliğidir."""
    gi, co = girdi_cikti_bilgisi()
    dugum = helper.make_node(op_ad, ["dist", "cls"], ["kutu", "skor", "kimlik"], name=op_ad.lower(),
                             domain="trt.plugins", plugin_namespace=NS, plugin_version="1",
                             img_size=IMG, strides=STRIDES)
    g = helper.make_graph([dugum], "ozel_dugum", gi, co)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("trt.plugins", 1)])
    m.ir_version = 9
    onnx.save(m, str(yol))
    return m


def onnx_standart(yol):
    """Aynı çözümün standart ONNX operatörleriyle yazılışı (eklentisiz taban çizgisi)."""
    tab = cipa_tablosu()
    gi, co = girdi_cikti_bilgisi()
    init = [helper.make_tensor("anc", TensorProto.FLOAT, [N, 2], tab[:, :2].ravel().tolist()),
            helper.make_tensor("adim", TensorProto.FLOAT, [N, 1], tab[:, 2].tolist())]
    D = helper.make_node
    dugumler = [
        D("Split", ["dist"], ["lt", "rb"], axis=-1, split=[2, 2], name="bol"),
        D("Sub", ["anc", "lt"], ["a1"], name="cikar"),
        D("Mul", ["a1", "adim"], ["xy1"], name="carp1"),
        D("Add", ["anc", "rb"], ["a2"], name="topla"),
        D("Mul", ["a2", "adim"], ["xy2"], name="carp2"),
        D("Concat", ["xy1", "xy2"], ["kutu"], axis=-1, name="birlestir"),
        D("ReduceMax", ["cls"], ["mx"], axes=[-1], keepdims=0, name="en_buyuk"),
        D("Sigmoid", ["mx"], ["skor"], name="sigmoid"),
        D("ArgMax", ["cls"], ["am"], axis=-1, keepdims=0, name="argmax"),
        D("Cast", ["am"], ["kimlik"], to=TensorProto.INT32, name="tur"),
    ]
    g = helper.make_graph(dugumler, "standart", gi, co, initializer=init)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.save(m, str(yol))
    return m
```

#### Bölüm D: derleme, motor, karşılaştırma

```
def derle(onnx_yolu):
    """ONNX -> plan. Döner: (plan baytı, ağ katman sayısı, derleme süresi sn, günlük)."""
    L = Gunluk()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    if not pr.parse_from_file(str(onnx_yolu)):
        raise RuntimeError([pr.get_error(i).desc() for i in range(pr.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    p = b.create_optimization_profile()
    p.set_shape("dist", (PROFIL[0], N, 4), (PROFIL[1], N, 4), (PROFIL[2], N, 4))
    p.set_shape("cls", (PROFIL[0], N, NC), (PROFIL[1], N, NC), (PROFIL[2], N, NC))
    cfg.add_optimization_profile(p)
    t = time.perf_counter()
    plan = b.build_serialized_network(net, cfg)
    sure = time.perf_counter() - t
    if plan is None:
        raise RuntimeError("derleme başarısız: " + " | ".join(m for s, m in L.kayit if s <= 1)[:400])
    return bytes(plan), net.num_layers, sure, L


class Motor:
    def __init__(self, plan, ad):
        self.ad = ad
        self.L = Gunluk()
        self.rt = trt.Runtime(self.L)
        self.eng = self.rt.deserialize_cuda_engine(plan)
        assert self.eng is not None, [m for s, m in self.L.kayit if s <= 1]
        self.ctx = self.eng.create_execution_context()
        self.akis = torch.cuda.Stream()

    def hazirla(self, dist, cls):
        b = dist.shape[0]
        ok = self.ctx.set_input_shape("dist", tuple(dist.shape)) and self.ctx.set_input_shape("cls", tuple(cls.shape))
        assert ok, f"set_input_shape batch {b} reddedildi"
        self.dist, self.cls = dist, cls
        self.kutu = torch.empty((b, N, 4), device="cuda", dtype=torch.float32)
        self.skor = torch.empty((b, N), device="cuda", dtype=torch.float32)
        self.kimlik = torch.empty((b, N), device="cuda", dtype=torch.int32)
        for ad, t in (("dist", dist), ("cls", cls), ("kutu", self.kutu), ("skor", self.skor), ("kimlik", self.kimlik)):
            self.ctx.set_tensor_address(ad, t.data_ptr())

    def kos(self):
        assert self.ctx.execute_async_v3(self.akis.cuda_stream), "execute_async_v3 başarısız"
```

```
def girdiler(batch, tohum=0):
    g = torch.Generator().manual_seed(tohum)
    dist = (torch.rand(batch, N, 4, generator=g) * 6.0 + 0.1).cuda()
    cls = (torch.randn(batch, N, NC, generator=g) * 2.5).cuda()
    return dist, cls


def karsilastir(m, dist, cls, tab):
    m.hazirla(dist, cls)
    with torch.cuda.stream(m.akis):
        m.kos()
    m.akis.synchronize()
    k, s, c = ref_coz(dist, cls, tab)
    return (float((m.kutu - k).abs().max()), float((m.skor - s).abs().max()), int((m.kimlik != c).sum()))
```

#### Bölüm G1: creator kayıtsız ve kayıtlı ayrıştırma

```
def gpu1():
    tab = torch.tensor(cipa_tablosu()).cuda()
    cekirdekleri_calistir_isinma()

    baslik("G1", "özel düğüm: creator kayıtsızken ONNX ayrıştırma, sonra kayıt")
    onnx_ozel(GECICI / "0016_v3.onnx", OP_AD)
    m = onnx.load(str(GECICI / "0016_v3.onnx"))
    d = m.graph.node[0]
    print(f"düğüm: op_type={d.op_type} domain={d.domain!r}  öznitelikler="
          f"{[(a.name, helper.get_attribute_value(a) if a.type != 7 else list(a.ints)) for a in d.attribute]}")
    print(f"opset: {[(o.domain, o.version) for o in m.opset_import]}")
    L = Gunluk()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    ok = pr.parse_from_file(str(GECICI / "0016_v3.onnx"))
    print(f"creator KAYITSIZ: ayrıştırma ok={ok}  hata={[pr.get_error(i).desc()[:140] for i in range(pr.num_errors)][:1]}")
    v3_kaydet()
    creator = trt.get_plugin_registry().get_creator(OP_AD, "1", NS)
    print(f"kayıttan sonra: get_creator('{OP_AD}', '1', '{NS}') -> {type(creator).__name__}  "
          f"alanlar={[(f.name, f.type.name) for f in creator.field_names]}")
    L = Gunluk()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    ok = pr.parse_from_file(str(GECICI / "0016_v3.onnx"))
    ly = net.get_layer(0)
    print(f"creator KAYITLI: ayrıştırma ok={ok}  ağ katman sayısı={net.num_layers}  katman türü={ly.type.name}  "
          f"çıktı sayısı={ly.num_outputs}  çıktı şekilleri={[tuple(ly.get_output(i).shape) for i in range(ly.num_outputs)]}")
```

```
=== G1. özel düğüm: creator kayıtsızken ONNX ayrıştırma, sonra kayıt ===
düğüm: op_type=IyexBoxDecode domain='trt.plugins'  öznitelikler=[('img_size', 640), ('plugin_namespace', b'iyex'), ('plugin_version', b'1'), ('strides', [8, 16, 32])]
opset: [('', 17), ('trt.plugins', 1)]
creator KAYITSIZ: ayrıştırma ok=False  hata=['creator && "Plugin not found, are the plugin name, version, and namespace correct?"']
kayıttan sonra: get_creator('IyexBoxDecode', '1', 'iyex') -> KutuCozCreator  alanlar=[('img_size', 'INT32'), ('strides', 'INT32')]
creator KAYITLI: ayrıştırma ok=True  ağ katman sayısı=1  katman türü=PLUGIN_V3  çıktı sayısı=3  çıktı şekilleri=[(-1, 8400, 4), (-1, 8400), (-1, 8400)]
```

#### Bölüm G2-G3: motorlar ve sayısal doğrulama

Üç motor derlenir: V3 eklentisi, QDP eklentisi, standart operatörler. Ağ katmanı, motor katmanı, yürütme belleği ve eklenti çağrı sayacı yazdırılır. Derleme sırasında eklenti çağrılmadı (`v3=0 qdp=0`): TensorRT bu eklentiler için derleme anında `enqueue` çalıştırmadı.

```
=== G2. derleme: eklentili (V3 ve QDP) ve eklentisiz (standart operatörler) ===
v3  : plan=    13.3 KiB  ağ katmanı=  1  motor katmanı=  2  yürütme belleği=    98.5 KiB  derleme çağrısında eklenti çağrısı: v3=0 qdp=0
qdp : plan=    12.8 KiB  ağ katmanı=  1  motor katmanı=  2  yürütme belleği=     0.0 KiB  derleme çağrısında eklenti çağrısı: v3=0 qdp=0
std : plan=   185.2 KiB  ağ katmanı= 30  motor katmanı=  9  yürütme belleği=   525.0 KiB  derleme çağrısında eklenti çağrısı: v3=0 qdp=0
V3 get_workspace_size(N=8400) = 100800 bayt (yürütme belleğine dahil: V3 yürütme belleği - QDP yürütme belleği = 100864 bayt)
v3 motor katman adları: ['__mye27_0_myl0_0', 'iyexboxdecode_myl0_1']
qdp motor katman adları: ['__mye26_0_myl0_0', 'iyexboxdecodeq_myl0_1']
std motor katman adları: ['__mye934_0_myl0_0', '__myl_Topk_myl0_1', '__mye4236_myl0_2', '__mye4238_myl0_3', '__myl_CastReshCast_myl0_4', '__myl_MaxrReshSigm_myl0_5', '__myl_MoveSlicSlicAddMulSubMulConc_myl0_6', 'exit^bb^signal^1_myl0_7', 'exit^bb^wait^1_myl0_8']
```

```
=== G3. sayısal doğrulama: PyTorch karşılığına göre (rastgele girdi, tohum 0) ===
motor batch   çıktı şekli (kutu)  max|kutu-ref|  max|skor-ref|  kimlik farklı
v3        1         (1, 8400, 4)      0.000e+00      0.000e+00              0
v3        4         (4, 8400, 4)      0.000e+00      0.000e+00              0
v3        8         (8, 8400, 4)      0.000e+00      0.000e+00              0
qdp       1         (1, 8400, 4)      0.000e+00      0.000e+00              0
qdp       4         (4, 8400, 4)      0.000e+00      0.000e+00              0
qdp       8         (8, 8400, 4)      0.000e+00      0.000e+00              0
std       1         (1, 8400, 4)      0.000e+00      1.192e-07              0
std       4         (4, 8400, 4)      0.000e+00      1.192e-07              0
std       8         (8, 8400, 4)      0.000e+00      1.192e-07              0
batch 9 (profil üst sınırı 8): set_input_shape sonucu=False
v3 ile std motor farkı (batch 8): kutu 0.000e+00  skor 1.192e-07  kimlik 0
```

#### Bölüm G4-G5: serileştirme ve süre

Süre için her yöntem 9 tur, her turda 100 çağrı (10 ısınma) çalıştırıldı; yöntemler turlarda serpiştirildi. `cekirdek` sütunu yalnız iki çekirdeğin süresidir (TensorRT ve eklenti arayüzü olmadan).

```
    baslik("G5", "gecikme (tek çağrı, eşzamanlı; 9 tur serpiştirilmiş, her turun medyanı, en küçüğü)")
    sonuc = {}
    for bt in (1, 8):
        dd, cc = girdiler(bt)
        for mt in motorlar.values():
            mt.hazirla(dd, cc)

        def torch_fn():
            ref_coz(dd, cc, tab)
            torch.cuda.synchronize()

        def motor_fn(mt):
            def f():
                with torch.cuda.stream(mt.akis):
                    mt.kos()
                mt.akis.synchronize()
            return f

        def cekirdek_fn():
            kutu = torch.empty((bt, N, 4), device="cuda")
            skor = torch.empty((bt, N), device="cuda")
            kimlik = torch.empty((bt, N), device="cuda", dtype=torch.int32)
            meta = meta_dizisi(IMG, STRIDES)
            tb = torch.empty((N, 3), device="cuda")
            def f():
                cekirdekleri_calistir(dd.data_ptr(), cc.data_ptr(), kutu.data_ptr(), skor.data_ptr(), kimlik.data_ptr(),
                                      tb.data_ptr(), bt, N, NC, meta, 3)
                cp.cuda.Stream.null.synchronize()
            return f

        yarislar = {"torch": torch_fn, "std": motor_fn(motorlar["std"]), "v3": motor_fn(motorlar["v3"]),
                    "qdp": motor_fn(motorlar["qdp"]), "cekirdek": cekirdek_fn()}
        tur = {k: [] for k in yarislar}
        for _ in range(9):
            for k, f in yarislar.items():
                tur[k].append(sure_olc(f, tekrar=100, isinma=10))
        sonuc[bt] = {k: min(v) for k, v in tur.items()}
        print(f"batch {bt}: " + "  ".join(f"{k}={min(v):.3f}" for k, v in tur.items()) + " ms (tur medyanlarının en küçüğü)")
        print(f"         " + "  ".join(f"{k}={max(v):.3f}" for k, v in tur.items()) + " ms (tur medyanlarının en büyüğü)")
```

```
=== G4. serileştirme: planda ne saklanır ===
v3: plan 13612 bayt; 'IyexBoxDecode' geçiyor mu=True; 'cekirdekleri_calistir' (Python kodu) geçiyor mu=False; 'kutu_coz' (çekirdek adı) geçiyor mu=False; 'img_size' alanı geçiyor mu=True
qdp: plan 13156 bayt; 'IyexBoxDecode' geçiyor mu=True; 'cekirdekleri_calistir' (Python kodu) geçiyor mu=False; 'kutu_coz' (çekirdek adı) geçiyor mu=False; 'img_size' alanı geçiyor mu=True
get_fields_to_serialize: [('img_size', 'INT32', [640]), ('strides', 'INT32', [8, 16, 32])]
```

```
=== G5. gecikme (tek çağrı, eşzamanlı; 9 tur serpiştirilmiş, her turun medyanı, en küçüğü) ===
batch 1: torch=0.083  std=0.062  v3=0.043  qdp=0.091  cekirdek=0.023 ms (tur medyanlarının en küçüğü)
         torch=0.307  std=0.347  v3=0.265  qdp=0.339  cekirdek=0.236 ms (tur medyanlarının en büyüğü)
batch 8: torch=0.111  std=0.154  v3=0.057  qdp=0.170  cekirdek=0.037 ms (tur medyanlarının en küçüğü)
         torch=0.504  std=0.699  v3=0.383  qdp=0.535  cekirdek=0.240 ms (tur medyanlarının en büyüğü)
eklenti çağrı sayacı (V3 / QDP, tüm koşular): 1984 / 1983
torch tepe ayrılan bellek: 117.4 MiB
```

#### Bölüm Y: yeni süreçte yükleme

```
def yukle():
    tab = torch.tensor(cipa_tablosu()).cuda()
    baslik("Y1", "yeni süreç: V3 planı, creator kayıtsız")
    plan_v3 = (GECICI / "0016_v3.plan").read_bytes()
    L = Gunluk()
    eng = trt.Runtime(L).deserialize_cuda_engine(plan_v3)
    hata = [m for s, m in L.kayit if s <= 1]
    print(f"deserialize_cuda_engine -> {'None' if eng is None else 'motor'};  ilk hata iletisi: {hata[0][:170] if hata else '-'}")
    if eng is not None:
        L.kayit.clear()
        ctx = eng.create_execution_context()
        hata = [m for s, m in L.kayit if s <= 1]
        print(f"create_execution_context -> {'None' if ctx is None else 'bağlam'};  ilk hata iletisi: {hata[0][:200] if hata else '-'}")
    baslik("Y2", "creator kaydı sonrası")
    v3_kaydet()
    for ad in ("v3", "qdp"):
        plan = (GECICI / f"0016_{ad}.plan").read_bytes()
        mt = Motor(plan, ad)
        for bt in (1, 8):
            dd, cc = girdiler(bt)
            e1, e2, e3 = karsilastir(mt, dd, cc, tab)
            print(f"{ad}: yüklenen plan, batch {bt}: max|kutu-ref|={e1:.3e} max|skor-ref|={e2:.3e} kimlik farklı={e3}")
    print(f"süreç kimliği: {os.getpid()} (derleyen süreçten farklı); eklenti çağrıları V3={V3_IZ['cagri']} QDP={QDP_IZ['cagri']}")
```

```
=== Y1. yeni süreç: V3 planı, creator kayıtsız ===
deserialize_cuda_engine -> motor;  ilk hata iletisi: -
create_execution_context -> None;  ilk hata iletisi: IPluginRegistry::getCreator: Error Code 4: API Usage Error (Cannot find plugin: IyexBoxDecodeiyex, version: 1, namespace:iyex. In nvinfer1::PluginRegistry::getCreatorInternal at C:\_src\runtime\dispat
```

```
=== Y2. creator kaydı sonrası ===
v3: yüklenen plan, batch 1: max|kutu-ref|=0.000e+00 max|skor-ref|=0.000e+00 kimlik farklı=0
v3: yüklenen plan, batch 8: max|kutu-ref|=0.000e+00 max|skor-ref|=0.000e+00 kimlik farklı=0
qdp: yüklenen plan, batch 1: max|kutu-ref|=0.000e+00 max|skor-ref|=0.000e+00 kimlik farklı=0
qdp: yüklenen plan, batch 8: max|kutu-ref|=0.000e+00 max|skor-ref|=0.000e+00 kimlik farklı=0
süreç kimliği: 26296 (derleyen süreçten farklı); eklenti çağrıları V3=2 QDP=2
```

![Batch 1 ve batch 8 için tek çağrı süreleri: PyTorch, TensorRT standart, eklenti V3, eklenti QDP, yalnız çekirdekler](gorsel/k5-sek-03.png)

*Şekil 3. G5'in çubuk grafiği (`--asama sekil`). Değerler 9 turun en küçük medyanıdır; tur medyanlarının en büyüğü 3-10 kat yüksekti, bu yüzden yalnız sıralamayı ve oranları oku.*

#### C++ ile Python eklentisi: fark

- **Arayüz aynı.** C++ eklentisi de `IPluginV3` ve `IPluginV3OneCore/Build/Runtime` uygular (TensorRT Developer Guide: "Adding Custom Layers Using the C++ API"); Python sürümü aynı yöntem adlarını taşır (K1).
- **Çalıştırma yükü.** Python eklentisi her `enqueue`'da Python'a döner: bu derste yaklaşık 20 *μ*s sabit yük ölçüldü (V3), QDP'de daha yüksek (G5). C++ eklentisinin yükü bu derste ölçülmedi (derleyici yok).
- **Dağıtım.** Bu derste yazılan Python (JIT) eklentisi, planı yükleyen süreçte Python ve creator ister (Y1, Y2). TensorRT belgesi, Python tanımlı eklentilerin motora gömülerek Python'dan bağımsız çalıştırılabildiğini söyler; kurulu pakette bunun yolu `@trtp.aot_impl`'dir (`IPluginV3QuickAOTBuild`, K1). AOT yolu bu derste yazılmadı ve çalıştırılmadı.

### Sık yapılan hatalar

**Hata 1: Creator'ı kaydetmeden ONNX ayrıştırmak.** Belirti: `parse_from_file` `False` döner; iletide "Plugin not found, are the plugin name, version, and namespace correct?" yazar (G1). Neden: ayrıştırıcı düğümün `op_type`, `plugin_version` ve `plugin_namespace` değerlerini kayıt defterinde arar. Düzeltme: `register_creator`'ı ayrıştırmadan önce çağır; adı, sürümü ve alan adını düğümle creator'da aynı yaz (`IyexBoxDecode`, `1`, `iyex`).

**Hata 2: Planın Python'suz çalışacağını sanmak.** Belirti: yeni süreçte `deserialize_cuda_engine` motor döndürür, ama `create_execution_context` `None` verir; ileti "Cannot find plugin: ..." (Y1). Neden: plan yalnız eklenti adını, sürümünü, alan adını ve `get_fields_to_serialize` alanlarını taşır; `cekirdekleri_calistir` ve `kutu_coz` dizgileri planda yoktur (G4). Düzeltme: yükleyen süreçte aynı creator'ı kaydet (Y2: sonuç birebir); Python'dan bağımsız dağıtım gerekiyorsa AOT yolunu ya da C++ eklentisini seç.

**Hata 3: Tek turluk süreye bakıp karar vermek.** Belirti: aynı motorun süresi koşudan koşuya 3-10 kat oynar. Neden: GPU canlı uygulamayla paylaşılıyor. Ölçülen: batch 1'de V3 0,043 ms (en küçük tur) ve 0,265 ms (en büyük tur). Düzeltme: yöntemleri turlara serpiştir, her turda medyan al, en küçüğü raporla ve oranları yorumla.

**Hata 4: Eklentiden büyük kazanç beklemek.** Belirti: "tek çekirdek her zaman en hızlı" varsayımı. Neden: TensorRT standart grafı zaten kaynaştırır (30 ağ katmanı, 9 motor katmanı); batch 1'de eklenti yalnız 1,44 kat hızlıdır (0,043 ve 0,062 ms) ve QDP sürümü standart motordan yavaştır (0,091 ms). Batch 1'de çekirdek süresi alt sınırın %15'idir; kalan başlatma ve Python yüküdür. Düzeltme: eklentiyi yazmadan önce eklentisiz motoru ölç; kazancı hedef batch'te ölç.

**Hata 5: Çalışma alanını QDP'de aramak.** Belirti: `tensorrt.plugin` ile yazılan eklentide çalışma alanı bildirimi bulunmaz. Neden: QDP sınıf iskeletinde `get_workspace_size` yoktur (`_plugin_class.py` okundu); V3 motorunun yürütme belleği 98,5 KiB, QDP motorunun 0,0 KiB'dir (G2). Düzeltme: gerçek çalışma alanı gerekiyorsa elle `IPluginV3` yaz; QDP'de ara tamponu kendin ayır ve tut (kod: `QDP_IZ["tab"]`); bu tampon TensorRT'nin bellek yönetiminin dışındadır.

**Hata 6: Profil dışı şekle güvenmek.** Belirti: batch 9 istenir. Neden: eklenti dinamik batch'i ifadeyle taşır ama sınırı optimizasyon profili koyar; `set_input_shape` batch 9 için `False` döndü (G3). Düzeltme: profil üst sınırını gerçek en büyük batch'e göre seç.

**Hata 7: "Fark sıfır" sonucunu her girdi için kanıt saymak.** Belirti: rastgele girdide kutu, skor ve kimlik farkı 0. Neden: bu 3 batch ve tohum 0'da ölçülen bir sonuçtur; eşit logitler (argmax bağı), çok büyük logitler ve NaN bu derste denenmedi. Düzeltme: eşitlik, aşırı değer ve NaN içeren sınır girdileriyle de karşılaştır; bağda hangi indeksin seçileceğini referansla birlikte sabitle.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Girdi 640, adımlar 8/16/32. Çalışma alanı 3*N* float32 ise kaç bayttır ve *i* = 8100 hangi seviyededir?

a) 100 800 bayt; seviye 2 (adım 32)

b) 33 600 bayt; seviye 1 (adım 16)

c) 100 800 bayt; seviye 1 (adım 16)

d) 25 200 bayt; seviye 2 (adım 32)

**Soru 2.** Yeni süreçte creator kaydı yapılmadan plan yüklendi. Bu derste ne gözlendi?

a) `deserialize_cuda_engine` motor döndürdü; `create_execution_context` `None` döndürdü ve ileti eklentiyi bulamadığını söyledi

b) `deserialize_cuda_engine` `None` döndürdü

c) Motor çalıştı, ama çıktılar sıfırdı

d) Plan Python kodunu taşıdığı için her şey sorunsuz çalıştı

**Soru 3.** Çekirdek neden 80 sigmoid yerine tek sigmoid hesaplar?

a) *σ* kesin artandır (*σ*′ = *σ*(1 − *σ*) > 0); bu yüzden max *σ*(*c*ₖ) = *σ*(max *c*ₖ) ve argmax değişmez

b) *σ* azalandır; bu yüzden en küçük logit en büyük skoru verir

c) Sigmoid sınıflar arasında toplamı 1 yapar, tek hesap yeter

d) Tek sigmoid yaklaşıktır; hata 10⁻³ olur

**Soru 4.** Batch 8'de en küçük tur medyanları: V3 0,057 ms, standart motor 0,154 ms, yalnız çekirdekler 0,037 ms. Hangi yorum doğrudur?

a) V3 standart motordan ≈ 2,7 kat hızlıdır; V3 ile çekirdek farkı ≈ 0,020 ms Python ve TensorRT yüküdür; mutlak değerler paylaşılan GPU'da oynar

b) V3 standart motordan ≈ 1,4 kat hızlıdır

c) Eklenti çekirdekten hızlıdır, çünkü TensorRT çekirdeği optimize eder

d) Fark yalnız 0,020 ms olduğundan eklenti işe yaramaz

**Soru 5.** Elle `IPluginV3` ile `tensorrt.plugin` (QDP) arasında bu derste ölçülen fark hangisidir?

a) V3'te 100 800 bayt çalışma alanı bildirilir (yürütme belleği 98,5 KiB); QDP'de çalışma alanı isteği yoktur (yürütme belleği 0,0 KiB) ve QDP daha yavaş çıktı

b) QDP plana kendi Python kodunu gömer, V3 gömmez

c) V3 yalnız batch 1'i destekler, QDP dinamik batch'i

d) İkisinin sayısal sonucu farklıdır

### Kendin yap

1. **Küçük görüntü.** Girdi 320, adımlar 8/16/32. *N*, seviye kaydırmaları, çalışma alanı baytı ve *i* = 1650 için çıpa, ardından **d** = (1; 2; 3; 1) ile kutu nedir? **Cevap:**  Izgaralar 40, 20, 10; *N* = 1600 + 400 + 100 = 2100; kaydırmalar (0, 1600, 2000, 2100); *W* = 2100·12 = 25 200 bayt. *i* = 1650: seviye 1 (`1600 ≤ 1650 < 2000`), *j* = 50, *g* = 20: `g_y = 2`, *g*ₓ = 10; çıpa (10,5; 2,5), adım 16. *x*₁ = (10,5 − 1)·16 = 152, *y*₁ = (2,5 − 2)·16 = 8, *x*₂ = (10,5 + 3)·16 = 216, *y*₂ = (2,5 + 1)·16 = 56. Bölüm E6 aynı sayıları verir.
2. **Dört seviye.** Girdi 640, adımlar 4/8/16/32. *N* ve çalışma alanı nedir? Kodda neler değişir? **Cevap:**  *N* = 160² + 80² + 40² + 20² = 25600 + 6400 + 1600 + 400 = 34 000; *W* = 34 000·12 = 408 000 bayt (E6). Değişenler: ONNX düğümünün `strides` özniteliği ve girdi şekillerindeki *N* (`configure_plugin` bunu `assert n == toplam` ile denetler). Çekirdek değişmez: seviye sayısı `nlev` ve `meta` dizisinden okunur.
3. **Bant genişliği alt sınırı.** Batch 4 için okunan artı yazılan bayt ve 896 GB/s'de alt sınır süresi nedir? Ölçülen batch 1 (23 *μ*s) ve batch 8 (37 *μ*s) süreleri neden alt sınır gibi doğrusal artmaz? **Cevap:**  360·4·8400 = 12 096 000 bayt; *T*ₐₗₜ = 12,096×10⁶/896×10⁹ = 13,5 *μ*s. Alt sınır *B* = 1'de 3,38, *B* = 8'de 27,0 *μ*s; ölçülen 23 ve 37 *μ*s. Fark 23 − 3,4 = 19,6 ve 37 − 27,0 = 10 *μ*s: küçük batch'te sabit başlatma payı baskındır, büyük batch'te bant genişliği. Batch 4'ün çekirdek süresi bu derste ölçülmedi; 23 ile 37 arasında beklenir, kodla ölçerek doğrula.

**Medium yazısı fikri.** Başlık: "TensorRT'ye Python ile eklenti yazdım: 1984 çağrı, sıfır fark ve plana kodun girmediğini ölçmek". Üç şekil: (1) Şekil 1 (yaşam döngüsü); (2) Şekil 3 (süre çubukları); (3) Y1 çıktısı (creator kayıtsızken bağlamın `None` dönmesi).

## Konu 6: OpenVINO ve NNCF

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0006).** afin nicemlemede *q* ve *x̂* nasıl hesaplanır; simetrik nicemlemede *z* kaç olur?

**Soru 2 (Ders 0007).** PTQ'da kalibrasyon kümesi ne işe yarar ve hangi hata türü onu bozar?

**Soru 3 (Ders 0012 ve 0014).** ONNX dosyası hedef çalışma zamanına giderken ne olur?

### Neden gerekli

Bir görüntü işleme hattı her zaman NVIDIA GPU'da çalışmaz. Kamera kenar kutusunda, ofis bilgisayarında ya da GPU'suz sunucuda çıkarım CPU'da yapılır. OpenVINO bu durumda iki işi birlikte yapar: modeli cihaza göre derler ve INT8 çekirdeklerini kullanır. NNCF modeli INT8'e nicelemenin aracıdır. Bu derste bir YOLO11n modelini (2,6 milyon parametre) baştan sona götürürsün. Ölçülen sayılar (AMD Ryzen 7 9700X, 16 mantıksal çekirdek; makine başka işlerle paylaşılıyor):

- **Boyut:** IR `.bin` dosyası FP32'de 10,08 MiB, INT8'de 2,65 MiB: 3,80 kat küçük (N, H4).
- **Doğruluk (mAP@0,5:0,95, 400 val görüntüsü):** FP32 0,4359. Düz INT8 (`PERFORMANCE`) 0,3697 (−0,066). Baş kısmını nicelemeden çıkarınca (`MIXED` ve `ignored_scope`) 0,4333 (−0,0026).
- **Gecikme (batch 1, LATENCY):** p50 FP32 35,2 ms, INT8 19,0 ms (1,86 kat). Aynı kodun üç koşusunda oran 1,77, 2,15 ve 1,86 çıktı.
- **Verim (THROUGHPUT, `AsyncInferQueue`):** FP32 79,4 FPS, INT8 145,1 FPS. Akış sayısı 1'den 16'ya çıkınca INT8 62,7'den 218,7 FPS'e gider (B4).
- **İlk tuzak:** bu CPU'da OpenVINO'nun varsayılan `INFERENCE_PRECISION_HINT` değeri `bfloat16`'dır. "FP32" derlenen model aslında bf16 çalışır: çıktı SQNR'si 124,1 dB yerine 40,5 dB olur (H6).

Bu makinede başka oturumlar CPU kullanıyor. Aynı ölçüm turunda en küçük çağrı ile p50 arasında 2 ile 5 kat fark var (B2: 7,45 ve 35,24 ms). Mutlak milisaniyeleri değil, sıralamayı ve oranları yorumla. Ölçüm protokolü: FP32 ve INT8 çağrıları turlara serpiştirilir, p50 ve p95 raporlanır, `benchmark_app` ile çapraz denetim yapılır.

### Sezgi

OpenVINO'nun üç kavramı vardır. **IR**: modelin `.xml` (graf) ve `.bin` (ağırlık) dosyası; cihazdan bağımsızdır. **Derleme**: `core.compile_model(model, cihaz, ipuçları)` grafı seçilen cihaza ve ipuçlarına göre kaynaştırır. **İstek**: `infer_request` bir çıkarımın durumunu taşır; eşzamanlı çağırırsan gecikmeyi, çok isteği aynı anda başlatırsan verimi ölçersin. Şekil 1 hattı gösterir.

![OpenVINO hattı: PyTorch ve ONNX modeli ovc ile IR dosyasına, NNCF ile INT8 IR'ye, compile_model ile cihaza, sonra eşzamanlı ya da eşzamansız çıkarım](gorsel/k6-sek-01.png)

*Şekil 1. Bu dersin hattı. Dönüşüm, nicemleme ve ön işleme modeli değiştirir; `compile_model` ve çıkarım modeli değiştirmez. `PrePostProcessor.build()` modeli yerinde değiştirir (Hata 4).*

İkinci sezgi akış sayısıdır. Tek bir çıkarım CPU'nun bütün çekirdeklerini dolduramaz: küçük katmanlarda iş parçacıkları bekler. Akış (stream) CPU'yu gruplara böler; her grup kendi isteğini çalıştırır. `LATENCY` tek akış ve fiziksel çekirdek sayısı kadar iş parçacığı seçti (8 iş parçacığı, B1). `THROUGHPUT` 4 akış ve 16 iş parçacığı seçti (B3). Şekil 2 akış sayısına göre FPS'i gösterir: akış sayısı arttıkça verim artar, ama her istek daha geç biter.

![NUM_STREAMS taraması: FP32 ve INT8 modelinin akış sayısına göre FPS değeri](gorsel/k6-sek-02.png)

*Şekil 2. NUM\_STREAMS taraması. INT8'de 1 akıştan 16 akışa 3,49 kat, FP32'de 2,75 kat. Ölçümler paylaşılan CPU'da alındı; küçük farkları (ör. 4 ve 8 akış) yorumlama.*

![Akış taraması ve istek gecikmesi çubukları](gorsel/k6-sek-03.png)

*Şekil 3. Sol: akış taraması (Şekil 2'nin çizgi hâli). Sağ: bir isteğin gecikmesi; THROUGHPUT'ta istek başına gecikme LATENCY'den büyüktür (verim için gecikmeden vazgeçilir). Kaynak: `kod/0017_openvino_nncf.py --asama sekil`.*

![INT8 varyantlarının mAP ve gecikme noktaları](gorsel/k6-sek-04.png)

*Şekil 4. Dört INT8 varyantı (A-D) ve FP32 için mAP ve gecikme. Varyant gecikmeleri nicemleme aşamasında kısa (60 çağrılık) ölçümle alındı; bu eksen gürültülüdür, mAP ekseni değildir. Karar için B bölümündeki ölçümü kullan.*

### Matematik: adım adım

**Gösterim.** *x*: gerçek değer; *s*: ölçek; *z*: sıfır noktası; *q*: tamsayı; [*α*, *β*]: etkinleştirme aralığı; *N*: eşzamanlı istek sayısı (akış sayısı); *λ*: verim (istek/sn); *W*: bir isteğin sistemde kalma süresi. Nicemleme gösterimi Ders 0006'nın kullandığı gösterimdir (Jacob ve ark. 2018, Denk. 1).

#### 1. Aralıktan ölçek ve sıfır noktası

![Türetme kartı: 1. Aralıktan ölçek ve sıfır noktası](gorsel/k6-tur-01.png)

*Türetme kartı: Aralıktan ölçek ve sıfır noktası (adımlar numaralı).*

#### 2. Tamsayı çarpımı ve sabit nokta çarpanı

![Türetme kartı: 2. Tamsayı çarpımı ve sabit nokta çarpanı](gorsel/k6-tur-02.png)

*Türetme kartı: Tamsayı çarpımı ve sabit nokta çarpanı (adımlar numaralı).*

#### 3. NNCF ön ayarları

Kurulu `nncf 3.4.0`'ın `QuantizationPreset.get_params_configured_by_preset` işlevi (`nncf/common/quantization/structs.py`) şunu yapar: grup etkinleştirme ve ön ayar `MIXED` ise asimetrik, geri kalan her durumda simetrik. Yani `PERFORMANCE`: ağırlık ve etkinleştirme simetrik; `MIXED`: ağırlık simetrik, etkinleştirme asimetrik. Asimetrik şema *z* ≠ 0 getirir; Bölüm 1'deki SiLU çıktısı gibi [−0,28; 5,95] aralığında simetrik şema negatif tarafı boşa harcar (tamsayı aralığının yarısı [−5,95; 0] için ayrılır).

#### 4. Little yasası ve akış sayısı

![Türetme kartı: 4. Little yasası ve akış sayısı](gorsel/k6-tur-03.png)

*Türetme kartı: Little yasası ve akış sayısı (adımlar numaralı).*

#### 5. Doğruluk denetimli nicemleme

![Türetme kartı: 5. Doğruluk denetimli nicemleme](gorsel/k6-tur-04.png)

*Türetme kartı: Doğruluk denetimli nicemleme (adımlar numaralı).*

#### 6. SQNR

SQNR = 10 log₁₀(‖*x*‖²/‖*x* − *x̂*‖²) dB (kaynak notu). Ham YOLO çıktısı iki parçadır: kutu kanalları (piksel biriminde, değerler yüzlerce) ve sınıf skorları ([0, 1]). İki parçanın SQNR'si ayrı raporlanır.

#### 7. OpenVINO ve TensorRT'yi adil karşılaştırmak

Beş ölçüt ve hepsi aynı olmalı: (1) aynı model dosyası (aynı ONNX), (2) aynı batch, (3) aynı sayısal hassasiyet (FP32 ve FP32, FP16 ve FP16), (4) aynı ölçüm sınırı (host belleğinden girdi, host belleğine çıktı, ön ve son işleme dahil ya da hariç), (5) aynı doğruluk (çıktı SQNR'si ya da mAP). Bu derste (1)-(4) uygulanır; farklı donanımda (CPU ile GPU) bir "hangisi hızlı" kararı verilmez. Aynı donanımda karşılaştırma için OpenVINO'nun GPU eklentisi RTX 5070 Ti'yi de listeler (C1); bu eklentiyi TensorRT ile aynı kart üzerinde ölçersin (T2 ve C3).

### Elle örnek

Aşağıdaki her sayı Bölüm E çıktısında vardır; kod aynı hesabı yapar.

#### Adım 1: etkinleştirme aralığı [−0,28; 5,95], uint8

- *s* = (5,95 − (−0,28))/255 = 6,23/255 = 0,024431.
- *z* = 0 − (−0,28)/0,024431 = 11,4607 ⇒ *z* = 11.
- *x* = 1,0: *x*/*s* = 40,9310, *q* = 41 + 11 = 52, *x̂* = 0,024431 (52 − 11) = 1,00169; hata 0,00169 ≤ *s*/2 = 0,01222.
- *x* = −0,28: *x*/*s* = −11,4607, round = −11, *q* = −11 + 11 = 0, *x̂* = −0,26875; hata 0,01125. *x* = 5,95: *q* = 244 + 11 = 255, *x̂* = 5,96125; hata 0,01125. Uçlardaki hata *s*/2'den küçük; *z*'nin yuvarlanması aralık uçlarını 0,01125 kaydırdı (0,4607 *s*).

#### Adım 2: bir nokta çarpımı, tamsayıyla

- Ağırlık *w* = (0,30; − 0,12; 0,05), simetrik: `s_w = 0,30/127 = 0,002362`, `q_w = (127, − 51, 21)`, `z_w = 0`.
- Girdi *x* = (1,0; − 0,4; 3,0), aralık [−0,5; 3,0]: *s*ₓ = 3,5/255 = 0,013725, *z*ₓ = round(36,43) = 36, *q*ₓ = (109, 7, 255).
- Denk. 4'ün toplamı: 73·127 + (−29)(−51) + 219·21 = 9271 + 1479 + 4599 = 15349.
- Denk. 7'nin açılımı: `Σ q_x q_w = 13843 − 357 + 5355 = 18841`; `Σ q_w = 97`; `z_x Σ q_w = 36·97 = 3492`; 18841 − 3492 = 15349. Aynı sonuç.
- Gerçek değere geri çevir: `s_x s_w·15349 = 0,49765`. Kayan noktalı *w*·*x* = 0,300 + 0,048 + 0,150 = 0,49800. Fark 0,00035.

#### Adım 3: sabit nokta çarpanı

Çıktı ölçeği `s_y = 0,01`: `M = s_x s_w/s_y = 0,003242`. 0,003242·2⁸ = 0,830014 ∈ [0,5; 1), yani *n* = 8, *M*₀ = 0,830014; int32 karşılığı round(2³¹·0,830014) = 1 782 441 268.

#### Adım 4: ön işleme ve letterbox

- BGR piksel (10, 128, 250): renk sırası ters çevrilir: RGB (250, 128, 10); 255'e bölünür: (0,98039; 0,50196; 0,03922). `PrePostProcessor` bunu modele gömer (P).
- Görüntü 500×375 (genişlik×yükseklik): *r* = min(640/375, 640/500) = 1,28; yeni boyut 640×480; dikey dolgu toplam 160: üst round(79,9) = 80, alt round(80,1) = 80.
- Model çıktısındaki kutu *x*₁ = 320 ise özgün görüntüde (320 − 0)/1,28 = 250,00; *y*₁ = 240 ise (240 − 80)/1,28 = 125,00.

#### Adım 5: Little yasası ve boyut

*N* = 4, *W* = 30,0 ms ⇒ *λ* = 4/0,030 = 133,3 istek/sn. YOLO11n'in 2 616 248 parametresi FP32'de 2 616 248·4/2²⁰ = 9,98 MiB, INT8'de 2,50 MiB eder (oran 4). Ölçülen `.bin` 10,08 ve 2,65 MiB: ağırlık dışı sabitler ve ölçek/sıfır noktası tensörleri payı ekler.

### Kod: YOLO11n'i IR'ye çevir, INT8'e nicele, ölç

Dosya: `asama-8/kod/0017_openvino_nncf.py`. Aşamalar: `elle` (E), `donustur` (H), `ppp` (P), `nicemle` (N), `denetim` (D), `olc` (B), `cihaz` (C), `trt` (T), `sekil` (S). Çıktılar `kod/cikti/0017_cikti.txt` dosyasındaki gerçek çıktıdır. Veri: kalibrasyon COCO128'in 128 görüntüsü; doğrulama COCO val2017'nin 500 görüntüsü (0-99: doğruluk denetimi; 100-499: nihai mAP). Model `yolo11n.pt` (Ultralytics 8.4.223, `asama-5/agirlik`).

```
.venv-gpu\Scripts\python.exe -X utf8 kod\0017_openvino_nncf.py --asama elle
.venv-gpu\Scripts\python.exe -X utf8 kod\0017_openvino_nncf.py --asama donustur
.venv-gpu\Scripts\python.exe -X utf8 kod\0017_openvino_nncf.py --asama ppp
.venv-gpu\Scripts\python.exe -X utf8 kod\0017_openvino_nncf.py --asama nicemle --varyant A,B
.venv-gpu\Scripts\python.exe -X utf8 kod\0017_openvino_nncf.py --asama nicemle --varyant C,D
.venv-gpu\Scripts\python.exe -X utf8 kod\0017_openvino_nncf.py --asama denetim
.venv-gpu\Scripts\python.exe -X utf8 kod\0017_openvino_nncf.py --asama olc
python ..\araclar\gpu_calistir.py .venv-gpu\Scripts\python.exe -X utf8 kod\0017_openvino_nncf.py --asama cihaz
python ..\araclar\gpu_calistir.py .venv-gpu\Scripts\python.exe -X utf8 kod\0017_openvino_nncf.py --asama trt
.venv-gpu\Scripts\python.exe -X utf8 kod\0017_openvino_nncf.py --asama sekil
```

**Araç notu.** `trtexec` yok: TensorRT Python API ile derlenir (T). TensorRT 11.5'te `BuilderFlag.FP16` yoktur (`AttributeError`, denendi); FP16 motor için ONNX'in kendisi FP16 dışa aktarılır (`half=True`). Önceki derslerin (0001-0011) kodu bu derste gerekmedi: model OpenVINO ve NNCF ile çalışır. CPU aşamaları GPU kapısı gerektirmez; `cihaz` ve `trt` aşamaları GPU kullandığı için `gpu_calistir.py` ile koşuldu.

#### Bölüm E: elle örneğin sayıları (CPU)

Adım 1-5 yukarıdaki sayıları kodla üretir.

```
=== E1: afin nicemleme, etkinleştirme aralığı [-0,28; 5,95], uint8 (q: 0..255) ===
E1 ölçek s = (b-a)/255 = 6.23/255 = 0.024431
E1 sıfır noktası z = qmin - a/s = 11.4607 -> z = 11
E1 x=+1.00: x/s=40.9310, q=round(x/s)+z=52, x_hat=1.00169, hata=0.00169 (s/2=0.01222)
E1 x=+0.00: x/s=0.0000, q=round(x/s)+z=11, x_hat=0.00000, hata=0.00000 (s/2=0.01222)
E1 x=-0.28: x/s=-11.4607, q=round(x/s)+z=0, x_hat=-0.26875, hata=0.01125 (s/2=0.01222)
E1 x=+5.95: x/s=243.5393, q=round(x/s)+z=255, x_hat=5.96125, hata=0.01125 (s/2=0.01222)
=== E2: tamsayı nokta çarpımı (Jacob ve ark. Denk. 4, 7, 8) ===
E2 s_w = 0,30/127 = 0.002362; q_w = [127, -51, 21]   (z_w = 0, simetrik)
E2 s_x = (3 - (-0,5))/255 = 0.013725; z_x = 36; q_x = [109, 7, 255]
E2 Denk.(4): sum (q_x - z_x) q_w = 15349; Denk.(7) açılımı: sum q_x q_w - z_x sum q_w = 18841 - 36*97 = 15349
E2 kayan nokta w.x = 0.49800; tamsayı sonuç s_x s_w acc = 0.49765; fark = 0.00035
E2 çıktı ölçeği s_y = 0.01; M = s_x s_w / s_y = 0.003242 = 2^-8 * 0.830014; sabit nokta tamsayısı round(2^31 M0) = 1782441268
=== E3: ön işleme (PrePostProcessor) tek piksel ===
E3 BGR u8 = [10, 128, 250] -> RGB = [250, 128, 10] -> /255 = [0.98039, 0.50196, 0.03922]
=== E4: letterbox sayıları (görüntü 500x375, w x h) ===
E4 r = min(640/375, 640/500) = 1.2800; yeni boyut 640x480; dikey dolgu toplam 160, üst = round(79.9) = 80, alt = round(80.1) = 80
E4 geri dönüş: kutu x1=320 (letterbox) -> (320 - sol)/r = 250.00 piksel; y1=240 -> (240 - 80)/r = 125.00
=== E5: Little yasası: L = lambda W ===
E5 eşzamanlı istek N=1, istek başına gecikme W=12.0 ms -> verim lambda = N/W = 83.3 istek/sn
E5 eşzamanlı istek N=4, istek başına gecikme W=30.0 ms -> verim lambda = N/W = 133.3 istek/sn
E5 eşzamanlı istek N=8, istek başına gecikme W=52.0 ms -> verim lambda = N/W = 153.8 istek/sn
=== E6: model büyüklüğü ===
E6 yolo11n parametre = 2616248; FP32 ağırlık = 9.98 MiB; INT8 ağırlık = 2.50 MiB; oran = 4
```

#### Bölüm H: ONNX'ten IR'ye, sayısal denetim

Görüntü, ön ve son işleme işlevleri (letterbox, NCHW RGB [0, 1], kutu çözme ve NMS) bütün aşamalarda ortaktır:

```
def letterbox(bgr):
    """BGR görüntüyü 640x640'a yerleştirir (oran korunur, gri 114 dolgu). Döner: (görüntü, r, sol, üst)."""
    import cv2
    h, w = bgr.shape[:2]
    r = min(S / h, S / w)
    nw, nh = round(w * r), round(h * r)
    im = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else bgr
    dw, dh = (S - nw) / 2, (S - nh) / 2
    ust, alt = round(dh - 0.1), round(dh + 0.1)
    sol, sag = round(dw - 0.1), round(dw + 0.1)
    im = cv2.copyMakeBorder(im, ust, alt, sol, sag, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return im, r, sol, ust

def onisle(lb):
    """letterbox'lı BGR uint8 (640,640,3) -> RGB float32 NCHW [0,1]."""
    return np.ascontiguousarray(lb[..., ::-1].transpose(2, 0, 1)[None]).astype(np.float32) / 255.0

def coz(cikti, v, esik=0.001, en_cok=300):
    """YOLO ham çıktısı (1,84,8400) -> kutu (xyxy, özgün piksel), skor, sınıf. Çoklu etiket + NMS(0,7)."""
    import torch
    import torchvision
    p = cikti[0].T
    sk = p[:, 4:]
    i, c = np.nonzero(sk > esik)
    s = sk[i, c]
    if len(s) > 3000:
        k = np.argpartition(-s, 3000)[:3000]
        i, c, s = i[k], c[k], s[k]
    b = p[i, :4]
    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    if len(s) == 0:
        return xyxy, s, c
    keep = torchvision.ops.batched_nms(torch.from_numpy(xyxy), torch.from_numpy(s), torch.from_numpy(c), 0.7)[:en_cok].numpy()
    xyxy, s, c = xyxy[keep], s[keep], c[keep]
    xyxy[:, [0, 2]] = ((xyxy[:, [0, 2]] - v["sol"]) / v["r"]).clip(0, v["w"])
    xyxy[:, [1, 3]] = ((xyxy[:, [1, 3]] - v["ust"]) / v["r"]).clip(0, v["h"])
    return xyxy, s, c
```

H3: `ovc` komut satırı ile `openvino.convert_model` aynı `.bin` dosyasını üretir (SHA-256 aynı). H4: FP16 sıkıştırma `.bin`'i yarıya indirir. H5: PyTorch modülünü doğrudan çevirmek, Detect başlığı çıpa tablosunu ilk çağrıda önbelleğe aldığı için ısınma çağrısı ister. H6: üç sayısal karşılaştırma ve bf16 tuzağı. H7: mAP.

```
H1 ONNX: yolo11n.onnx, 10.21 MiB, opset 17, girdi [('images', [1, 3, 640, 640])], çıktı [('output0', [1, 84, 8400])]
H1 ONNX düğüm sayısı 355; en sık: [('Conv', 88), ('Mul', 81), ('Sigmoid', 78), ('Constant', 29), ('Concat', 21)]
H2 ov.convert_model: girdi [1,3,640,640] <Type: 'float32'>, çıktı [1,84,8400]; düğüm 552
H2 OV op türleri (ilk 6): [('Constant', 217), ('Add', 104), ('Convolution', 81), ('Swish', 77), ('Concat', 21), ('Reshape', 11)]
H3 ovc çıkış kodu 0; iletinin son satırı: [ SUCCESS ] BIN file: C:\iyex\githup\ml-yol-haritasi\asama-8\kod\cikti\tmp0017\ir_ovc\yolo11n.bin
H3 yolo11n.bin SHA-256 (ilk 12): convert_model a06631ceb061; ovc a06631ceb061
H4 FP32 IR: xml 304.0 KiB, bin 10.08 MiB
H4 FP16 IR: xml 409.3 KiB, bin 5.04 MiB
H5 ısınmasız dönüşüm hata verdi: Couldn't get TorchScript module by tracing. (['ERROR: Graphs differed across invocations!'])
H5 ov.convert_model(torch.nn.Module, example_input): çıktı [?,84,8400], düğüm 631
H6 CPU varsayılan INFERENCE_PRECISION_HINT = <Type: 'bfloat16'>; f32 istenen = <Type: 'float32'>
H6 PyTorch ile ONNX Runtime CPU: maks |fark| = 1.62e-03, SQNR = 133.5 dB
H6 PyTorch ile OpenVINO (f32): maks |fark| = 8.94e-03, SQNR = 124.1 dB
H6 PyTorch ile OpenVINO (varsayılan ipucu): maks |fark| = 1.35e+02, SQNR = 40.5 dB
H6 PyTorch'tan dönüştürülen IR (f32) ile PyTorch: maks |fark| = 1.59e-03
H6 skor > 0,25 olan (çıpa, sınıf) sayısı: PyTorch 79, OV f32 79, OV varsayılan 79
H7 mAP@0,5:0,95 (val görüntü 100-499, 400 adet): OV FP32 (f32 ipucu) 0.4359, mAP@0,5 0.5931; ölçüm 22.8 sn
H7 mAP@0,5:0,95: OV FP32 (varsayılan ipucu = bf16) 0.4353, mAP@0,5 0.5930
```

H6'yı oku: varsayılan ipucuyla çıktının en büyük farkı 135 (kutu koordinatı, piksel), SQNR 40,5 dB. Buna rağmen mAP yalnız 0,4359'dan 0,4353'e düştü (H7): kutu koordinatları yüzlerce olduğundan bf16'nın (8 bitlik mantis) mutlak hatası büyük, görece hatası küçüktür. Yine de FP32 diye derlediğin modelin bf16 çalıştığını bilmen gerekir.

#### Bölüm P: PrePostProcessor

```
def asama_ppp():
    import openvino as ov
    from openvino import Layout, Type
    from openvino.preprocess import ColorFormat, PrePostProcessor
    core = ov.Core()
    m = core.read_model(str(IR32))
    ppp = PrePostProcessor(core.read_model(str(IR32)))        # build() modeli yerinde değiştirir: ayrı kopya
    ppp.input().tensor().set_element_type(Type.u8).set_layout(Layout("NHWC")).set_color_format(ColorFormat.BGR)
    ppp.input().model().set_layout(Layout("NCHW"))
    ppp.input().preprocess().convert_element_type(Type.f32).convert_color(ColorFormat.RGB).scale(255.0)
    mp = ppp.build()
    print(f"P1 PrePostProcessor sonrası girdi: {mp.inputs[0].partial_shape} {mp.inputs[0].element_type}; ilk girdi adı {mp.inputs[0].get_any_name()}")
    ov.save_model(mp, str(TMP / "ir_fp32_ppp" / "yolo11n.xml"), compress_to_fp16=False)
    gor = goruntu_yukle(VAL, val_listesi(30))
    cm_a = core.compile_model(m, "CPU", {**F32, "PERFORMANCE_HINT": "LATENCY"})
    cm_b = core.compile_model(mp, "CPU", {**F32, "PERFORMANCE_HINT": "LATENCY"})
    ra, rb = cm_a.create_infer_request(), cm_b.create_infer_request()
    mx = 0.0
    for v in gor[:10]:
        ya = ra.infer({0: onisle(v["lb"])})[0]
        yb = rb.infer({0: v["lb"][None]})[0]
        mx = max(mx, float(np.abs(ya - yb).max()))
    print(f"P2 elle ön işleme ile gömülü ön işleme: 10 görüntüde maks |çıktı farkı| = {mx:.2e}")
    # süre: ön işleme + çıkarım
    ta, tb, pa = [], [], []
    lb = gor[0]["lb"]
    for tur in range(3):
        for _ in range(100):
            t0 = time.perf_counter(); x = onisle(lb); t1 = time.perf_counter(); ra.infer({0: x}); t2 = time.perf_counter()
            pa.append((t1 - t0) * 1e3); ta.append((t2 - t0) * 1e3)
            t0 = time.perf_counter(); rb.infer({0: lb[None]}); t1 = time.perf_counter()
            tb.append((t1 - t0) * 1e3)
    a50, a95 = p50_p95(ta); b50, b95 = p50_p95(tb)
    print(f"P3 numpy ön işleme (RGB, NCHW, f32, /255) tek başına: p50 {p50_p95(pa)[0]:.2f} ms")
    print(f"P3 uçtan uca (ön işleme + çıkarım), elle: p50 {a50:.2f} ms, p95 {a95:.2f} ms")
    print(f"P3 uçtan uca, PrePostProcessor gömülü: p50 {b50:.2f} ms, p95 {b95:.2f} ms")
    print(f"P3 girdi baytı: elle f32 NCHW {1 * 3 * S * S * 4 / 2 ** 20:.2f} MiB; gömülü u8 NHWC {1 * 3 * S * S / 2 ** 20:.2f} MiB")
    sonuc_yaz(ppp=dict(elle_p50=a50, gomulu_p50=b50, onisle_p50=p50_p95(pa)[0]))
```

P2 gömülü ön işlemenin çıktısını elle ön işlemeyle karşılaştırır; fark 8,5×10⁻³ (çıktı değerleri yüzlerce; elle yol *x*/255 böler, gömülü yol *x*·(1/255) çarpabilir, 1 ulp fark ağlar boyunca büyür; bu açıklama denenmedi, farkın kaynağı ayrıca ölçülmedi). P3: gömülü yolda giriş baytı 4 kat az.

```
P1 PrePostProcessor sonrası girdi: [1,640,640,3] <Type: 'uint8_t'>; ilk girdi adı images
P2 elle ön işleme ile gömülü ön işleme: 10 görüntüde maks |çıktı farkı| = 8.54e-03
P3 numpy ön işleme (RGB, NCHW, f32, /255) tek başına: p50 3.18 ms
P3 uçtan uca (ön işleme + çıkarım), elle: p50 33.94 ms, p95 67.10 ms
P3 uçtan uca, PrePostProcessor gömülü: p50 29.43 ms, p95 55.56 ms
P3 girdi baytı: elle f32 NCHW 4.69 MiB; gömülü u8 NHWC 1.17 MiB
```

#### Bölüm N: nncf.quantize ve dört varyant

Varyantlar: A = `PERFORMANCE`; B = `MIXED`; C = `MIXED` ve `ignored_scope`; D = `PERFORMANCE` ve `ignored_scope`. `ignored_scope` Detect başlığının son işlem düğümlerini (DFL, toplama, çıkarma, bölme, çarpma) nicelemeden çıkarır; 16 düğüm eşleşti.

```
def bas_ignored():
    import nncf
    return nncf.IgnoredScope(patterns=[r"/model\.23/dfl/.*", r"/model\.23/(Add|Add_1|Add_2|Sub|Sub_1|Div|Div_1|Mul_1|Mul_2)"])

def varyant_ayar(ad):
    import nncf
    P, M = nncf.QuantizationPreset.PERFORMANCE, nncf.QuantizationPreset.MIXED
    return {"A": dict(preset=P), "B": dict(preset=M), "C": dict(preset=M, ignored_scope=bas_ignored()),
            "D": dict(preset=P, ignored_scope=bas_ignored())}[ad]
```

İlk koşu (A ve B):

```
N1 kalibrasyon: COCO128'den 128 görüntü; öğe şekli (1, 3, 640, 640) float32
N2 varyant A (performance): nicemleme 26.0 sn; FakeQuantize 106; bin 2.65 MiB; mAP@0,5:0,95 0.3697, mAP@0,5 0.5697; SQNR kutu 27.3 dB, sınıf 15.1 dB; gecikme p50 16.14 ms
N2 varyant B (mixed): nicemleme 21.2 sn; FakeQuantize 106; bin 2.65 MiB; mAP@0,5:0,95 0.3892, mAP@0,5 0.5724; SQNR kutu 30.7 dB, sınıf 15.0 dB; gecikme p50 11.37 ms
N3 FP32 taban: mAP@0,5:0,95 0.4359; mAP@0,5 0.5931; bin 10.08 MiB
N3 en yüksek mAP: varyant B (0.3892); düşüş +0.0467
```

İkinci koşu (C ve D). NNCF günlük satırları çıktı dosyasında durur; aşağıda yalnız sonuç satırları var:

```
N2 varyant C (mixed + ignored_scope): nicemleme 22.9 sn; FakeQuantize 101; bin 2.65 MiB; mAP@0,5:0,95 0.4333, mAP@0,5 0.5894; SQNR kutu 31.0 dB, sınıf 15.0 dB; gecikme p50 17.13 ms
```

```
N2 varyant D (performance + ignored_scope): nicemleme 20.9 sn; FakeQuantize 101; bin 2.65 MiB; mAP@0,5:0,95 0.4285, mAP@0,5 0.5894; SQNR kutu 27.5 dB, sınıf 15.1 dB; gecikme p50 20.25 ms
N3 FP32 taban: mAP@0,5:0,95 0.4359; mAP@0,5 0.5931; bin 10.08 MiB
N3 en yüksek mAP: varyant C (0.4333); düşüş +0.0026
```

Oku: A'dan D'ye SQNR kutu 27,3 → 27,5 dB (neredeyse aynı) iken mAP 0,3697 → 0,4285 oldu; SQNR ve mAP burada aynı sıralamayı vermedi. Bir yorum (denenmedi): SQNR ham çıktının 8400 çıpasının tamamında, mAP ise yalnız yüksek skorlu kutularda ölçer. En iyi sonuç C: −0,0026 mAP, 101 FakeQuantize.

#### Bölüm D: doğruluk denetimli nicemleme

```
def asama_denetim():
    import nncf
    import openvino as ov
    core = ov.Core()
    m = core.read_model(str(IR32))
    cal = nncf.Dataset(kalibrasyon_dizisi())
    gor_v = goruntu_yukle(VAL, val_listesi(500))
    dogr = gor_v[:100]
    sec = list(range(0, 100, 2))                       # denetim görüntüleri: 50 adet
    cm32 = core.compile_model(m, "CPU", F32)
    tp, fp, fn = f1_say(ov_tahminci(cm32), [dogr[i] for i in sec])
    f1_fp32 = f1(tp, fp, fn)
    print(f"D1 FP32 F1 (skor>=0,25, IoU>=0,5; denetim kümesi {len(sec)} görüntü): tp={tp}, fp={fp}, fn={fn}, F1={f1_fp32:.4f}")

    def dogrulama(model, ogeler):
        tah = ov_tahminci(model)
        tp = fp = fn = 0
        for i in ogeler:
            a, b, c = f1_say(tah, [dogr[i]])
            tp += a; fp += b; fn += c
        return f1(tp, fp, fn), None

    val = nncf.Dataset(sec)
    t = time.perf_counter()
    ad = nncf.AdvancedAccuracyRestorerParameters(max_num_iterations=8, ranking_subset_size=10)
    qa = sessiz(nncf.quantize_with_accuracy_control, m, cal, val, dogrulama, max_drop=0.01, drop_type=nncf.DropType.ABSOLUTE,
                preset=nncf.QuantizationPreset.PERFORMANCE, subset_size=128, advanced_accuracy_restorer_parameters=ad)
    sn = time.perf_counter() - t
    from collections import Counter
    sayac = Counter(op.get_type_name() for op in qa.get_ops())
    d = TMP / "ir_int8_denetim"
    ov.save_model(qa, str(d / "yolo11n.xml"), compress_to_fp16=False)
    cmq = core.compile_model(qa, "CPU", F32)
    tp, fp, fn = f1_say(ov_tahminci(cmq), [dogr[i] for i in sec])
    fq_d = f1(tp, fp, fn)
    # düz PTQ (aynı preset) ile karşılaştır
    qd = sessiz(nncf.quantize, m, cal, preset=nncf.QuantizationPreset.PERFORMANCE, subset_size=128)
    sayac_d = Counter(op.get_type_name() for op in qd.get_ops())
    cmd = core.compile_model(qd, "CPU", F32)
    tp, fp, fn = f1_say(ov_tahminci(cmd), [dogr[i] for i in sec])
    f1_duz = f1(tp, fp, fn)
    print(f"D2 düz PTQ (PERFORMANCE): FakeQuantize {sayac_d.get('FakeQuantize', 0)}, F1 {f1_duz:.4f}, düşüş {f1_fp32 - f1_duz:+.4f}")
    print(f"D2 doğruluk denetimli (max_drop=0,01, mutlak): {sn:.1f} sn; FakeQuantize {sayac.get('FakeQuantize', 0)}, F1 {fq_d:.4f}, düşüş {f1_fp32 - fq_d:+.4f}")
    gv = gor_v[100:]
    mp_d = coco_map(ov_tahminci(cmd), gv, None)
    mp_a = coco_map(ov_tahminci(cmq), gv, None)
    print(f"D3 nihai mAP@0,5:0,95 (görüntü 100-499): düz PTQ {mp_d[0]:.4f}; denetimli {mp_a[0]:.4f}")
    print(f"D3 bin boyutu: düz {mb(TMP / 'ir_int8_A' / 'yolo11n.bin') if (TMP / 'ir_int8_A').exists() else float('nan'):.2f} MiB; denetimli {mb(d / 'yolo11n.bin'):.2f} MiB")
    sonuc_yaz(denetim=dict(f1_fp32=f1_fp32, f1_duz=f1_duz, f1_den=fq_d, fq_duz=sayac_d.get("FakeQuantize", 0),
                           fq_den=sayac.get("FakeQuantize", 0), sn=sn, map_duz=mp_d[0], map_den=mp_a[0]))
    print(f"D4 kaldırılan API: hasattr(nncf, 'create_compressed_model') = {hasattr(nncf, 'create_compressed_model')}; "
          f"hasattr(nncf.torch, 'create_compressed_model') = {hasattr(__import__('nncf.torch', fromlist=['x']), 'create_compressed_model')}; "
          f"hasattr(nncf.torch, 'wrap_model') = {hasattr(__import__('nncf.torch', fromlist=['x']), 'wrap_model')}")
```

```
D1 FP32 F1 (skor>=0,25, IoU>=0,5; denetim kümesi 50 görüntü): tp=196, fp=72, fn=165, F1=0.6232
```

```
INFO:nncf:Metric of initial model: 0.6232114467408585
INFO:nncf:Collecting values for each data item using the initial model
INFO:nncf:Elapsed Time: 00:00:02
INFO:nncf:Validation of quantized model was started
INFO:nncf:Elapsed Time: 00:00:00
INFO:nncf:Elapsed Time: 00:00:00
INFO:nncf:Metric of quantized model: 0.6099071207430341
INFO:nncf:Collecting values for each data item using the quantized model
INFO:nncf:Elapsed Time: 00:00:01
INFO:nncf:Accuracy drop: 0.013304325997824384 (absolute)
INFO:nncf:Accuracy drop: 0.013304325997824384 (absolute)
INFO:nncf:Total number of quantized operations in the model: 110
INFO:nncf:Number of parallel workers to rank quantized operations: 1
INFO:nncf:ORIGINAL metric is used to rank quantizers
INFO:nncf:Elapsed Time: 00:01:05
INFO:nncf:Changing the scope of quantizer nodes was started
INFO:nncf:Reverted 2 operations to the floating-point precision: 
	/model.23/Sub_1
	/model.23/Add_2
INFO:nncf:Algorithm completed: metric of the quantized model is greater than the metric of the initial model
INFO:nncf:2 out of 110 were reverted back to the floating-point precision:
	/model.23/Sub_1
	/model.23/Add_2
```

```
D2 düz PTQ (PERFORMANCE): FakeQuantize 106, F1 0.6109, düşüş +0.0124
D2 doğruluk denetimli (max_drop=0,01, mutlak): 96.5 sn; FakeQuantize 104, F1 0.6289, düşüş -0.0057
D3 nihai mAP@0,5:0,95 (görüntü 100-499): düz PTQ 0.3697; denetimli 0.4066
D3 bin boyutu: düz 2.65 MiB; denetimli 2.65 MiB
D4 kaldırılan API: hasattr(nncf, 'create_compressed_model') = False; hasattr(nncf.torch, 'create_compressed_model') = False; hasattr(nncf.torch, 'wrap_model') = True
```

Oku: *F*₁ farkı 0,0133'tü, hedef 0,01 (D1 sonrası günlük). NNCF 110 nicemleyiciden 2'sini (`/model.23/Sub_1`, `/model.23/Add_2`, ikisi de Detect başında) FP32'ye aldı. Denetim kümesinde *F*₁ 0,6109 → 0,6289 oldu (FP32'nin 0,6232'sinin üstünde). Ama nihai mAP yalnız 0,3697 → 0,4066: varyant C'nin 0,4333'ünün altında. Neden: 50 görüntülük F1, 400 görüntülük mAP'in yerini tutmadı ve 2 geri alma baş kısmının geri kalanını (DFL ve Softmax) düzeltmedi. Metrik seçimi ve küme boyutu sonucu belirler.

D4: `create_compressed_model` kurulu NNCF 3.4.0'da hem `nncf` hem `nncf.torch` altında yoktur; `nncf.torch.wrap_model` vardır. Yani eski "sıkıştırma denetleyicisi" API'si yerine PTQ için `nncf.quantize` (PyTorch, ONNX, OpenVINO modeli üzerinde) kullanılır. Bu API'nin hangi sürümde kaldırıldığını ölçmedim; yalnız kurulu sürümde bulunmadığını doğruladım.

#### Bölüm B: LATENCY, THROUGHPUT, akış taraması

Çıkarım isteği eşzamanlı (`infer`) ya da eşzamansız (`AsyncInferQueue`) çalışır. Verim ölçümü:

```
def verim(cm, x, is_sayisi, kare):
    import openvino as ov
    q = ov.AsyncInferQueue(cm, is_sayisi)
    lat = []

    def cb(req, t0):
        lat.append((time.perf_counter() - t0) * 1e3)
    q.set_callback(cb)
    for _ in range(is_sayisi * 2):
        q.start_async({0: x}, time.perf_counter())
    q.wait_all()
    lat.clear()
    t = time.perf_counter()
    for _ in range(kare):
        q.start_async({0: x}, time.perf_counter())
    q.wait_all()
    sn = time.perf_counter() - t
    return kare / sn, statistics.mean(lat)
```

B2 gecikmeyi, B3 ipucunun seçtiği akış sayısını, B4 akış taramasını, B5 `benchmark_app` ile çapraz denetimi verir:

```
B0 CPU: AMD Ryzen 7 9700X 8-Core Processor; mantıksal çekirdek 16; yetenekler ['BF16', 'WINOGRAD', 'FP32', 'INT8', 'BIN', 'EXPORT_IMPORT']
B1 FP32 LATENCY: NUM_STREAMS=1, INFERENCE_NUM_THREADS=8, OPTIMAL_NUMBER_OF_INFER_REQUESTS=1
B1 INT8 LATENCY: NUM_STREAMS=1, INFERENCE_NUM_THREADS=8, OPTIMAL_NUMBER_OF_INFER_REQUESTS=1
B2 FP32 gecikme (batch 1, 300 çağrı): p50 35.24 ms, p95 58.99 ms, en küçük 7.45 ms; p50'den FPS 28.4
B2 INT8 gecikme (batch 1, 300 çağrı): p50 18.96 ms, p95 34.75 ms, en küçük 4.95 ms; p50'den FPS 52.7
B2 INT8/FP32 p50 oranı = 1.86x
B3 FP32 THROUGHPUT ipucu: NUM_STREAMS=4, OPTIMAL_NUMBER_OF_INFER_REQUESTS=4, INFERENCE_NUM_THREADS=16: 79.4 FPS; istek başına gecikme ort. 61.6 ms; Little: N/W = 64.9
B3 INT8 THROUGHPUT ipucu: NUM_STREAMS=4, OPTIMAL_NUMBER_OF_INFER_REQUESTS=4, INFERENCE_NUM_THREADS=16: 145.1 FPS; istek başına gecikme ort. 33.1 ms; Little: N/W = 120.7
B4 FP32 NUM_STREAMS taraması (iş sayısı = akış sayısı, 300 kare, iki denemenin iyisi): 1 akış 27.8 FPS, 2 akış 39.7 FPS, 4 akış 50.4 FPS, 8 akış 70.1 FPS, 16 akış 76.5 FPS
B4 INT8 NUM_STREAMS taraması (iş sayısı = akış sayısı, 300 kare, iki denemenin iyisi): 1 akış 62.7 FPS, 2 akış 83.6 FPS, 4 akış 132.8 FPS, 8 akış 190.3 FPS, 16 akış 218.7 FPS
B5 benchmark_app FP32 latency: Median: Median:        33.70 ms; Throughput: Throughput:   27.09 FPS
B5 benchmark_app FP32 throughput: Median: Median:        31.81 ms; Throughput: Throughput:   66.98 FPS
B5 benchmark_app INT8 latency: Median: Median:        20.19 ms; Throughput: Throughput:   43.70 FPS
B5 benchmark_app INT8 throughput: Median: Median:        15.83 ms; Throughput: Throughput:   134.77 FPS
```

Oku: INT8 her ölçümde FP32'den hızlı. LATENCY p50 oranı 1,86, THROUGHPUT oranı 145,1/79,4 = 1,83, `benchmark_app` verim oranı 134,77/66,98 = 2,01. Aynı kodun daha önceki iki koşusunda (kayıtlı değil, çıktı dosyasında yok) LATENCY p50 oranı 1,77 ve 2,15 çıkmıştı; bu yüzden "yaklaşık 2 kat" de, "tam 1,86 kat" deme. Little yasası: *N*/*W* gerçek FPS'ten %17 küçük (Matematik 4).

#### Bölüm C ve T: cihazlar ve TensorRT ile karşılaştırma

OpenVINO bu makinede 3 cihaz görür; NPU yoktur. `AUTO` LATENCY ipucuyla CPU'yu seçti. Her GPU ayrı süreçte denendi (derleme hatası ana süreci düşürmesin).

```
C1 OpenVINO 2026.5.0; available_devices = ['CPU', 'GPU.0', 'GPU.1']
C1 CPU: AMD Ryzen 7 9700X 8-Core Processor; TYPE Type.INTEGRATED
C1 GPU.0: NVIDIA GeForce RTX 5070 Ti (dGPU); TYPE Type.DISCRETE
C1 GPU.1: gfx1036 (iGPU); TYPE Type.INTEGRATED
C1 'NPU' available_devices içinde mi: False
C2 AUTO (ipucu LATENCY): EXECUTION_DEVICES = ['CPU']
C2 AUTO:CPU: EXECUTION_DEVICES = ['CPU']
C3 GPU.0: derleme 1.2 sn; gecikme p50 9.34 ms; CPU f32 ile SQNR 118.8 dB; INFERENCE_PRECISION_HINT <Type: 'float16'>
C3 GPU.1: derleme 21.6 sn; gecikme p50 65.77 ms; CPU f32 ile SQNR 43.7 dB; INFERENCE_PRECISION_HINT <Type: 'float16'>
```

GPU.0 aynı RTX 5070 Ti'dir (OpenCL üzerinden). TensorRT aynı ONNX'ten FP32 ve FP16 motor derler:

```
T1 TensorRT 11.5.0.63; GPU NVIDIA GeForce RTX 5070 Ti; trtexec yok, Python API kullanıldı
T1 FP16 ONNX: 5.14 MiB (FP32 ONNX 10.21 MiB)
T2 TensorRT FP32: derleme 32.7 sn; plan 11.91 MiB; uçtan uca (girdi kopyası + çalıştır + çıktı kopyası, batch 1) p50 3.75 ms, p95 5.70 ms
T2 TensorRT FP16: derleme 26.3 sn; plan 7.04 MiB; uçtan uca (girdi kopyası + çalıştır + çıktı kopyası, batch 1) p50 4.44 ms, p95 7.31 ms
T3 TensorRT FP32 ile OpenVINO CPU FP32 çıktı SQNR = 121.4 dB
T3 TensorRT FP16 ile OpenVINO CPU FP32 çıktı SQNR = 60.2 dB
```

Aynı kartta ve aynı ONNX'te uçtan uca (host girdi, host çıktı, batch 1) p50: OpenVINO GPU.0 (FP16 ipucu) 9,34 ms, TensorRT FP16 4,44 ms: 2,1 kat. TensorRT FP32 3,75 ms ve FP16 4,44 ms; bu ölçümde FP16 FP32'den hızlı çıkmadı (nedeni ölçülmedi). CPU INT8 (OpenVINO, p50 19 ms) ile GPU (TensorRT) farklı donanımdır; sıralama değil, ölçüm biçimi (ölçüt 1-4) karşılaştırılır. Sayısal uyum: TensorRT FP32 ve OpenVINO CPU FP32 çıktıları 121,4 dB SQNR ile örtüşür; FP16 60,2 dB.

### Sık yapılan hatalar

**Hata 1: "FP32" modelin gerçekte bf16 çalışmasına izin vermek.** Belirti: `compile_model(m, "CPU")` sonucu PyTorch'tan büyük fark verir (maks 135, SQNR 40,5 dB; H6). Neden: bu CPU bf16 destekler (`OPTIMIZATION_CAPABILITIES` içinde `BF16`) ve varsayılan `INFERENCE_PRECISION_HINT` `bfloat16` çıkar. Düzeltme: doğruluk ve karşılaştırma ölçümünde `{"INFERENCE_PRECISION_HINT": "f32"}` ver (kodda `F32`); hassasiyetin ipucunu çıktıda `get_property` ile oku.

**Hata 2: Detect başlığını da nicelemek.** Belirti: düz `nncf.quantize` mAP'i 0,4359'dan 0,3697'e düşürür (A). Neden: başlıktaki DFL, çıpa toplama, çıkarma ve çarpma düğümleri ham koordinat (yüzlerce) üretir; 8 bit ölçek bu aralığı zor taşır. Düzeltme: son işlem düğümlerini `ignored_scope` ile çıkar (0,4333, C); düğüm adlarını modelden oku (`get_friendly_name`).

**Hata 3: PyTorch modülünü ısınma çağrısı olmadan çevirmek.** Belirti: `convert_model` "Couldn't get TorchScript module by tracing" ve "Graphs differed across invocations" verir (H5). Neden: Detect başlığı çıpa tablosunu ilk çağrıda hesaplayıp önbelleğe alır; iz sürme iki çağrıda farklı graf görür. Düzeltme: önce `net(x)` bir kez çağır; ya da ONNX üzerinden git. Sonuç grafın batch boyutu `?` (dinamik) çıkar.

**Hata 4: PrePostProcessor sonrası eski modeli kullanmak.** Belirti: `RuntimeError ... got [1,3,640,640] expecting [1,640,640,3]` (bu dersin yazımında alındı). Neden: `ppp.build()` modeli yerinde değiştirir; "ön işlemesiz" sandığın nesne artık u8 NHWC girdi bekler. Düzeltme: `PrePostProcessor(core.read_model(...))` için ayrı bir kopya oku (kodda böyle).

**Hata 5: Tek çağrıya ya da tek koşuya güvenmek.** Belirti: aynı kodun üç koşusunda INT8/FP32 p50 oranı 1,77, 2,15, 1,86; en küçük çağrı ile p50 arasında 2-5 kat (B2). Neden: CPU başka süreçlerle paylaşılıyor. Düzeltme: p50 ve p95 raporla, çağrıları serpiştir, `benchmark_app` ile çapraz denetle, oranı aralık olarak yaz.

**Hata 6: Doğruluk denetiminde küçük ve farklı bir metriğe güvenmek.** Belirti: denetim kümesinde F1 FP32'nin üstüne çıktı ama nihai mAP 0,4066'da kaldı (D2, D3). Neden: 50 görüntü ve farklı bir ölçüt. Düzeltme: denetim metriği nihai ölçütle aynı olsun (mAP), küme geniş olsun; `max_drop`'u nihai ölçütte doğrula.

**Hata 7: TensorRT 11'de BuilderFlag.FP16 aramak.** Belirti: `AttributeError: ... BuilderFlag has no attribute 'FP16'` (denendi). Neden: kurulu TensorRT 11.5'te bu bayrak yok. Düzeltme: FP16 modeli ONNX düzeyinde üret (`half=True`); hassasiyeti ağın kendisi taşısın.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** `ppp.build()`'dan sonra eski model nesnesine [1, 3, 640, 640] float girdi verdin ve hata aldın. Neden?

a) OpenVINO NCHW düzenini desteklemez

b) `build()` modeli yerinde değiştirdi: girdi artık u8 NHWC [1, 640, 640, 3]

c) FP32 model u8 girdiyle çalışamaz

d) IR dosyası bozuldu

**Soru 2.** `compile_model(m, "CPU")` sonucu PyTorch'a göre SQNR 40,5 dB, `INFERENCE_PRECISION_HINT=f32` ile 124,1 dB verdi. Hangisi doğru?

a) OpenVINO'nun FP32 çekirdekleri hatalı

b) PyTorch çıktısı bf16'dır

c) Bu CPU'da varsayılan ipucu bfloat16'dır; model "FP32" değil bf16 çalıştı

d) f32 ipucu modeli INT8'e çevirdi

**Soru 3.** THROUGHPUT'ta INT8, *N* = 4 istek ve ölçülen ortalama *W* = 33,1 ms. Little yasası kaç FPS verir ve ölçülen 145,1 FPS'ten neden küçüktür?

a) ≈ 121 FPS; zaman `start_async` çağrısından önce alındığı için boş istek bekleme süresi *W*'ye girer

b) ≈ 121 FPS; Little yasası yanlıştır

c) ≈ 482 FPS; ölçüm hatalı

d) ≈ 33 FPS; *N* hesaba katılmaz

**Soru 4.** *s*ₓ = 0,013725, `s_w = 0,002362`, `s_y = 0,01`. Sabit nokta çarpanı *M* = 2⁻ⁿ*M*₀ için *n* ve *M*₀ nedir?

a) *n* = 6, *M*₀ = 0,21

b) *n* = 0, *M*₀ = 0,003242

c) *n* = 10, *M*₀ = 3,32

d) *n* = 8, *M*₀ = 0,830

**Soru 5.** YOLO11n INT8 sonuçları: A (düz PTQ) mAP 0,3697; C (`MIXED` ve `ignored_scope`) 0,4333; doğruluk denetimli 0,4066; FP32 0,4359. Hangi çıkarım doğrudur?

a) Doğruluk denetimi her zaman en iyi sonucu verir

b) Başlığı nicelemeden çıkarmak bu modelde denetimden daha büyük kazanç getirdi; denetim yalnız 2 nicemleyiciyi geri aldı ve ölçütü (F1, 50 görüntü) nihai mAP ile uyuşmadı

c) INT8 bu modelde mAP'i 0,01'den fazla düşüremez

d) MIXED önayarı `ignored_scope`'tan her zaman önemlidir

### Kendin yap

1. **Aralık ve hata.** Etkinleştirme aralığı [−0,278; 6,0], uint8. *s*, *z*, *x* = 2,5 için *q*, *x̂* ve hatayı bul. **Cevap:**  *s* = 6,278/255 = 0,024620. *z* = round(0,278/0,024620) = round(11,29) = 11. *x*/*s* = 101,54, round = 102, *q* = 102 + 11 = 113. *x̂* = 0,024620 (113 − 11) = 2,5112. Hata 0,0112 ≤ *s*/2 = 0,0123.
2. **Kaç istek?** Hedef verim 200 FPS, bir isteğin ortalama kalma süresi *W* = 25 ms. Kaç eşzamanlı istek gerekir? Bu derste ölçülen INT8 *W* = 33,1 ms ile aynı hesabı yap. **Cevap:**  *N* = *λW* = 200·0,025 = 5. *W* = 33,1 ms ile *N* = 200·0,0331 = 6,6, yani 7 istek. Ama *W* *N* ile büyür (B4): hesap bir başlangıç tahminidir; sonucu `--asama olc` benzeri bir taramayla doğrula.
3. **Letterbox.** Görüntü 1280×720 (genişlik×yükseklik). *r*, yeni boyut, üst ve alt dolgu ve letterbox'ta (*x*₁, *y*₁) = (100, 200) olan kutunun özgün koordinatı nedir? **Cevap:**  *r* = min(640/720, 640/1280) = min(0,8889; 0,5) = 0,5. Yeni boyut 640×360; dikey dolgu toplam 280: üst round(139,9) = 140, alt round(140,1) = 140; yatay dolgu 0. Özgün: *x*₁ = (100 − 0)/0,5 = 200, *y*₁ = (200 − 140)/0,5 = 120. Kod: `letterbox` ve `coz`.

## Konu 7: torch.export, AOTInductor ve ExecuTorch

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 3, Ders 0028): `torch.compile` graf kırılması (graph break) nedir ve neden çıkarım dağıtımında sorun olur?

**Soru 2 (Ders 0012).** ONNX dışa aktarmada dinamik batch'i nasıl bildirmiştin?

**Soru 3 (Ders 0006 ve 0007).** PTQ'da kalibrasyon verisi neden gerçek dağılımdan gelmelidir?

### Neden gerekli

PyTorch'ta eğittiğin model üretimde üç engelle karşılaşır. **Python süreci:** telefon, mikrodenetleyici ve Python'suz sunucu hizmeti Python çalıştıramaz. **İlk çağrı derlemesi:** `torch.compile` derlemeyi ilk çağrıda yapar; her süreç başlangıcında bu bedeli öder. **Operatör çeşitliliği:** PyTorch'ta binlerce operatör var; uç cihaz çalışma zamanı hepsini taşıyamaz. Bu üç engelin çözümü sırasıyla: modeli çevrimdışı yakalamak (`torch.export`), çevrimdışı derlemek (AOTInductor), küçük bir operatör kümesine indirip taşınabilir dosyaya yazmak (ExecuTorch). Bu derste MobileNetV3-small (2,54 milyon parametre; rastgele ağırlık) ile hepsini çalıştırırsın. Ölçülen sayılar (AMD CPU, makine başka işlerle paylaşılıyor; GPU kullanılmadı):

- **Yakalama:** `torch.export` 1,44 s; 157 düğüm, 12 operatör. `run_decompositions` sonrası 295 düğüm, 12 operatör; 261 işlem düğümünün hepsi Core ATen etiketli (Bölüm Y).
- **AOTInductor:** derleme 98,4 s (bir kez, çevrimdışı); `.pt2` paketi 10,54 MiB; ayrı süreçte yükleme 0,72 s; aynı girdide PyTorch çıktısından fark 2×10⁻⁷ (SQNR 118,2 dB).
- **ExecuTorch:** XNNPACK'li `.pte` 9,73 MiB, gecikme p50 9,32 ms; temsilcisiz taşınabilir `.pte` p50 113,97 ms: 12,2 kat yavaş (H5).
- **PT2E INT8 `.pte`:** 2,61 MiB; FP32 `.pte`'den 3,73 kat küçük; sınıf uyumu 46/50 (rastgele ağırlıkta; doğruluk değil).
- **İki sürpriz:** AOTI paketi `Dim` üst sınırı 64'ün üstündeki batch 65'e hata vermeden çalıştı (H4); ExecuTorch'un FP32 `.pte` gecikmesi PyTorch eager ile aynı mertebede çıktı: bu CPU'da hızlanma ölçülmedi (B).

Makine paylaşımlı: aynı ölçümde p95, p50'nin 2-3 katı çıkabilir (AOTI: 10,84 ve 33,53 ms). Sekiz ile on bir milisaniye arasındaki farklar gürültüdür; yalnız büyük oranlar (portable ve XNNPACK arasındaki 12 kat) güvenilirdir. Model rastgele başlatılmıştır: ImageNet ağırlığı yok. Bu derste doğruluk değil, biçim dönüşümünün sayısal sadakati (aynı girdide çıktı farkı, SQNR), dosya boyutu ve gecikme ölçülür.

### Sezgi

PyTorch modeli üç aşamada "bitmiş ürüne" dönüşür. **1. Yakala:** `torch.export.export(model, örnek_girdi)` modeli bir kez çalıştırır ve işlemleri bir graf olarak kaydeder: `ExportedProgram`. Python denetim akışı (`if`, `for`) çalışma sırasında bir yol seçtiyse yalnız o yol grafa girer; seçim girdi değerine bağlıysa export hata verir. **2. İndir:** `run_decompositions` grafı Core ATen'e indirir: küçük, kararlı bir operatör kümesi (bu derste 12 ayrı operatör yetti). **3. Hedefe yaz:** aynı graf iki yola girer. AOTInductor onu C++ koduna çevirir, derler ve `.pt2` paketine koyar (sunucu CPU/GPU). ExecuTorch onu `to_edge` ile Edge dilinde ifade eder, bir *temsilciye* (delegate; örn. XNNPACK) devreder ve `to_executorch` ile `.pte` programına yazar (uç cihaz). Şekil 1 hattı gösterir.

![Hat: nn.Module torch.export ile ExportedProgram, run_decompositions ile Core ATen; oradan AOTInductor ile pt2 paketi ya da to_edge, XNNPACK bölümleme ve to_executorch ile pte dosyası](gorsel/k7-sek-01.png)

*Şekil 1. Bu dersin hattı. Sarı kutular modeli dönüştürür; boş kutular dosya ve çalışma biçimidir. Aynı `ExportedProgram` iki hedefe gider: sunucu için AOTInductor, uç cihaz için ExecuTorch. Süreler bu makinede ölçülmüştür.*

İkinci sezgi **simgesel şekildir**. `Dim("batch")` verdiğinde export batch boyutunu bir sayı değil bir sembol (`s77`) olarak izler. Her işlem şekli sembol ifadesi olarak kaydeder (birleştirme: `s17 + s77`). Kodda şekle bağlı bir karar varsa (`if x.shape[0] > 4`) derleyici bir *koruma* (guard) üretir ve bu korumanın senin bildirdiğin aralıkta her zaman doğru olması gerekir. Veriye bağlı karar (`if x.sum() > 0`) için sembol yoktur: değeri çalışma anına kadar bilinmez. Bu durumu `torch.cond` çözer: iki dalı da yakalar, hangisinin çalışacağını grafın içinde seçer.

Üçüncü sezgi **temsilcidir**. ExecuTorch'un taşınabilir çekirdekleri küçük ve yavaştır (her operatör genel C++). XNNPACK temsilcisi grafın büyük parçasını tek bir "çağrı" düğümüne devreder; o düğümün içinde ayrı, çok iyi optimize edilmiş çekirdekler çalışır. Aynı model temsilcisiz 113,97 ms, temsilciyle 9,32 ms sürdü (Bölüm X).

### Matematik: adım adım

**Gösterim.** *B*: batch (simgesel boyut); [ℓ, *u*]: bildirilen aralık; *N*: parametre sayısı; *C*: çıktı kanalı sayısı; *s*: nicemleme ölçeği; SQNR = 10 log₁₀(‖*y*‖²/‖*y* − *ŷ*‖²) (ortak notlardaki tanım). Nicemleme gösterimi Ders 0006'dakiyle aynıdır.

#### 1. Simgesel şekil ve aralık yayılımı

![Türetme kartı: 1. Simgesel şekil ve aralık yayılımı](gorsel/k7-tur-01.png)

*Türetme kartı: Simgesel şekil ve aralık yayılımı (adımlar numaralı).*

#### 2. Sıfır-bir özelleşmesi (0/1 specialization)

![Türetme kartı: 2. Sıfır-bir özelleşmesi (0/1 specialization)](gorsel/k7-tur-02.png)

*Türetme kartı: Sıfır-bir özelleşmesi (0/1 specialization) (adımlar numaralı).*

#### 3. Koruma (guard) kanıtı

![Türetme kartı: 3. Koruma (guard) kanıtı](gorsel/k7-tur-03.png)

*Türetme kartı: Koruma (guard) kanıtı (adımlar numaralı).*

#### 4. Veriye bağlı denetim ve `torch.cond`

![Türetme kartı: 4. Veriye bağlı denetim ve torch.cond](gorsel/k7-tur-04.png)

*Türetme kartı: Veriye bağlı denetim ve torch.cond (adımlar numaralı).*

#### 5. Core ATen'e ayrışma ve operatör sayıları

![Türetme kartı: 5. Core ATen'e ayrışma ve operatör sayıları](gorsel/k7-tur-05.png)

*Türetme kartı: Core ATen'e ayrışma ve operatör sayıları (adımlar numaralı).*

#### 6. AOT derlemenin maliyet modeli

![Türetme kartı: 6. AOT derlemenin maliyet modeli](gorsel/k7-tur-06.png)

*Türetme kartı: AOT derlemenin maliyet modeli (adımlar numaralı).*

#### 7. Dosya boyutu ve SQNR

![Türetme kartı: 7. Dosya boyutu ve SQNR](gorsel/k7-tur-07.png)

*Türetme kartı: Dosya boyutu ve SQNR (adımlar numaralı).*

### Elle örnek

Aşağıdaki her sayı kod çıktısında vardır; kod aynı hesabı yapar (Bölüm E).

#### Adım 1: iki girdiyi birleştir, *a*, *b* ∈ [1, 8]

- Çıktı satırı *a* + *b*. En küçük 1 + 1 = 2, en büyük 8 + 8 = 16.
- *a* = 3, *b* = 5: 8 satır. Kod: `(8, 4)`. *a* = 1, *b* = 8: 9 satır. Kod: `(9, 4)`.
- *a* = 9: aralık dışı. Kod: "Expected input at \*args[0].shape[0] to be <= 8, but got 9".

#### Adım 2: `torch.cond` iki dal

- *x* = (1; 2; −0,5): toplam 1 + 2 − 0,5 = 2,5 > 0; dal `sin`: sin 1 = 0,841471, sin 2 = 0,909297, sin(−0,5) = −0,479426.
- *x* = (−1; −2; 0,5): toplam −2,5 ≤ 0; dal `cos`: cos(−1) = 0,540302, cos(−2) = −0,416147, cos(0,5) = 0,877583.
- Aynı `ExportedProgram` iki girdide iki farklı dalı çalıştırdı; graf tek ve içinde bir `cond` düğümü var.

#### Adım 3: parametre ve bayt hesabı

- `N = N_w + N_BN + N_b = 2525832 + 12112 + 4912 = 2542856` (kod toplamı: 2542856).
- FP32: 4*N* = 10171424 bayt (9,700 MiB). Ölçülen XNNPACK FP32 `.pte`: 10199456 bayt; fark 28032 bayt (%0,28): kaynağı ayrıştırılmadı.
- INT8 tahmini: 2525832 + 4·10968 + 4·4912 = 2525832 + 43872 + 19648 = 2589352 bayt. Ölçülen INT8 `.pte`: 2737440 bayt; tahminden 148088 bayt (%5,7) fazla. Farkın kaynağını ayrıştırmadım: temsilci dışı kalan 19 düğüm, etkinleştirme nicemleme parametreleri ve flatbuffer üstbilgisi aday nedenlerdir.

#### Adım 4: PT2E sayaçları

- Gözlemci sayısı 163. Çıktıdaki nicemleme düğümleri: `quantize_per_tensor` 109, `dequantize_per_channel` 54. 109 + 54 = 163: her gözlemci bir nicemleme düğümü olur.
- Kanal başına çözme 54 = 52 + 2: 52 evrişim ve 2 doğrusal katmanın ağırlığı (Bölüm 3'te *C* = 10968 kanal ölçeği bunlar için).

### Kod: yakala, paketle, uç cihaz biçimine yaz, ölç

Dosya: `asama-8/kod/0018_torch_export_executorch.py`. Aşamalar: `elle` (E), `yakala` (Y), `ayrisma` (A), `aoti` (O), `executorch` (X), `pt2e` (P), `sekil` (S). Çıktılar `kod/cikti/0018_cikti.txt` dosyasındaki gerçek çıktıdır. Model: `torchvision.models.mobilenet_v3_small(weights=None)`, tohum 0, rastgele; sınıflandırıcı std 0,1, BN istatistikleri rastgele girdiyle ısıtıldı (ısıtmadan çıktı ∼ 10⁻⁸ mertebesine söner; bu gözlem yazım sırasında yapıldı, çıktı dosyasında yok). Sürümler: torch 2.15.0, executorch 1.6.0 (pip), torchao 0.18.0.

```
.venv-gpu\Scripts\python.exe -X utf8 kod\0018_torch_export_executorch.py --asama elle
.venv-gpu\Scripts\python.exe -X utf8 kod\0018_torch_export_executorch.py --asama yakala
.venv-gpu\Scripts\python.exe -X utf8 kod\0018_torch_export_executorch.py --asama ayrisma
.venv-gpu\Scripts\python.exe -X utf8 kod\0018_torch_export_executorch.py --asama aoti
.venv-gpu\Scripts\python.exe -X utf8 kod\0018_torch_export_executorch.py --asama executorch
.venv-gpu\Scripts\python.exe -X utf8 kod\0018_torch_export_executorch.py --asama pt2e
.venv-gpu\Scripts\python.exe -X utf8 kod\0018_torch_export_executorch.py --asama sekil
```

**Araç notu.** Bu ders GPU kullanmaz: AOTInductor'ın CUDA yolu Triton ister ve Windows'ta Triton yok; `aoti` aşaması CPU için MSVC (`cl.exe`) ile derler (betik `vcvars64.bat`'ı kendisi bulup ortama alır). ExecuTorch, `pip install executorch` ile kuruldu (1.6.0, Windows cp312 tekerleği; `torch==2.15.0` bağımlılığı kuruluyla örtüştü). XNNPACK serileştirmesi için `flatc` gerekir; betik venv'in `Scripts` klasörünü `PATH`'e ekler (H8). Önceki derslerin (0001-0011) kodu bu derste gerekmedi. **Çalıştırılmadı:** Torch-TensorRT (kurulu değil; yalnız anlatılır), ExecuTorch'un Vulkan, Qualcomm ve Arm arka uçları (cihaz yok), AOTI'nin C++ yükleyicisi (yükleme Python API ile yapıldı), Jetson.

#### Bölüm E: elle örneğin sayıları

```
=== ELLE 1: simgesel şekil cebiri (iki girdiyi birleştir) ===
  x            torch.Size([s77, 4])
  y            torch.Size([s17, 4])
  cat          torch.Size([s17 + s77, 4])
  aralıklar: {'s77': (1, 8), 's17': (1, 8)}
  çıktı satırı = s17 + s77; beklenen en küçük 1+1=2, en büyük 8+8=16
  örnek çalıştırma: x(3,4), y(5,4) -> (8, 4)   x(1,4), y(8,4) -> (9, 4)
  a=9 (aralık dışı): Expected input at *args[0].shape[0] to be <= 8, but got 9

=== ELLE 2: veri bağımlı dal -> torch.cond ===
  x=[1.0, 2.0, -0.5]  toplam=2.5  dal=sin  çıktı=[0.841471, 0.909297, -0.479426]
  x=[-1.0, -2.0, 0.5]  toplam=-2.5  dal=cos  çıktı=[0.540302, -0.416147, 0.877583]
  elle: sin(1)=0,841471  sin(2)=0,909297  sin(-0,5)=-0,479426 ; cos(-1)=0,540302  cos(-2)=-0,416147  cos(0,5)=0,877583
  cond düğümü: ['cond']

=== ELLE 3: parametre sayısı, FP32 ve INT8 bayt tahmini ===
  toplam parametre N = 2542856  (conv+doğrusal ağırlığı 2525832, BN (gama, beta) 12112, sapma 4912)
  FP32 bayt = 4N = 10171424  (9.700 MiB); BN ortalama/varyans tamponları ayrıca
  BN tamponları (running_mean+running_var) = 12112 sayı = 48448 bayt
  FP32 durum bayt = 4(N+tampon) = 10219872
  INT8 kaba tahmin (BN katlanır): ağırlık 2525832 B + kanal başına FP32 ölçek 4x10968=43872 B + sapma 4x4912=19648 B = 2589352 B
```

#### Bölüm Y: yakalama, Core ATen, dinamik batch, hatalar

`torch.export.export(m, (x,))` modeli `ExportedProgram`'a çevirir; `ep.module()` aynı graftan çağrılabilir bir modül verir. `run_decompositions()` yeni bir `ExportedProgram` döndürür (yerinde değiştirmez). Çıktıda önce hatalar, sonra düzeltmeler görünür.

```
torch 2.15.0+cu132
=== torch.export: tam graf yakalama ===
export süresi 1.44 s
ExportedProgram (eğitim IR'si): 157 işlem düğümü, 12 ayrı operatör
    52  aten.conv2d.default
    34  aten.batch_norm.default
    19  aten.hardswish_.default
    10  aten.adaptive_avg_pool2d.default
     9  aten.relu.default
     9  aten.hardsigmoid.default
  parametre+tampon girdisi: 244 ; kullanıcı girdisi: 1
  çıktı farkı ep.module() - eager (maks mutlak): 0.000e+00

=== run_decompositions: Core ATen ===
Core ATen: 295 düğüm, 12 ayrı operatör
    56  aten.clamp.default
    52  aten.convolution.default
    34  aten._native_batch_norm_legit_no_training.default
    34  <built-in function getitem>
    34  aten.add.Tensor
    28  aten.mul.Tensor
    28  aten.div.Tensor
    14  aten.relu.default
    10  aten.mean.dim
     2  aten.permute.default
     2  aten.addmm.default
     1  aten.view.default
torch.Tag.core etiketli düğüm: 261; etiketsiz: 0 []
  çıktı farkı (ayrışmış) : 0.000e+00

=== dinamik batch (Dim) ===
HATA (örnek batch=1, Dim işaretli): Constraints violated (batch)! | - You marked batch as dynamic but your code specialized it to be a constant (1). If you're using mark_dynamic, either remove it or use maybe_mark_dynamic. If you're using Dim.DYNAMIC, replace it with either Dim.STATIC or Dim.AUTO. | Suggested fixes:
aralık kısıtı: {'s77': (1, 64)}
  batch= 1: çıktı (1, 1000)  fark 0.000e+00
  batch= 2: çıktı (2, 1000)  fark 0.000e+00
  batch= 8: çıktı (8, 1000)  fark 0.000e+00
  batch=64: çıktı (64, 1000)  fark 0.000e+00
  batch=65: Expected input at *args[0].shape[0] to be <= 64, but got 65

=== koruma (guard) ve veri bağımlılığı hataları ===
şekil koşulu if x.shape[0] > 4: Constraints violated (b)! | - Not all values of b = L['x'].size()[0] in the specified range b <= 64 satisfy the generated guard 5 <= L['x'].size()[0] and L['x'].size()[0] <= 64 | Suggested fixes: | b = Dim('b', min=5, max=64)
veri koşulu if x.sum() > 0: Could not guard on data-dependent expression Eq(u0, 1) (unhinted: Eq(u0, 1)).  (Size-like symbols: none)
```

#### Bölüm A: ayrışmanın operatör kaydı

```
=== Core ATen ayrışması: tek operatörlü modüller ===
  Hardswish     : add -> clamp -> clamp -> mul -> div
  Hardsigmoid   : add -> clamp -> clamp -> div
  BatchNorm2d   : _native_batch_norm_legit_no_training -> <built-in function getitem>
=== MobileNetV3-small: eğitim IR'sindeki bütün operatörler ===
    52  aten.conv2d.default
    34  aten.batch_norm.default
    19  aten.hardswish_.default
    10  aten.adaptive_avg_pool2d.default
     9  aten.relu.default
     9  aten.hardsigmoid.default
     9  aten.mul.Tensor
     6  aten.add_.Tensor
     5  aten.relu_.default
     2  aten.linear.default
     1  aten.flatten.using_ints
     1  aten.dropout_.default
  elle: add = 3'ün eklenmesi: hardswish 19 + hardsigmoid 9 + artık toplama 6 = 34
  elle: mul = hardswish 19 + SE ölçekleme 9 = 28; div = hardswish 19 + hardsigmoid 9 = 28
```

#### Bölüm O: AOTInductor paketi ve ayrı süreçte yükleme

`torch._inductor.aoti_compile_and_package(ep, package_path=...)` paketi yazar; `torch._inductor.aoti_load_package(yol)` yükler. Yükleme `--asama aoti_yukle` iç aşamasında, ayrı bir Python sürecinde yapılır; o süreç `torchvision`'ı içe aktarmaz (model sınıfı orada yoktur; çıktıdaki "içe aktarıldı mı: False" satırı).

```
=== AOTInductor: .pt2 paketi (CPU) ===
derleme süresi 98.4 s; paket mobilenet.pt2: 10.54 MiB
paket içi dosya sayısı 10; uzantılar: {'.cpp': 2, '.json': 2, '.pyd': 1, '': 5}
  mobilenet/data/aotinductor/model/ckajrvhtsokyreug2wrnpkklhivbzea7dxhznsxrgihf2swd2d5o.wrapper.cpp  0.27 MiB
  mobilenet/data/aotinductor/model/c4rb6zt4gawfz6ij6mjggsa2nvorntubcri4il3k57ai6mtrvdyc.kernel.cpp  0.15 MiB
  mobilenet/data/aotinductor/model/ckajrvhtsokyreug2wrnpkklhivbzea7dxhznsxrgihf2swd2d5o.wrapper.pyd  10.11 MiB
--- ayrı süreç ---
yükleme 721 ms; 'torchvision' içe aktarıldı mı: False
  batch= 1: çıktı (1, 1000)  maks fark (eager'a göre) 2.002e-07  SQNR 118.2 dB
  batch= 8: çıktı (8, 1000)  maks fark (eager'a göre) 3.725e-07  SQNR 118.2 dB
  batch=33: çıktı (33, 1000)  maks fark (eager'a göre) 7.451e-07  SQNR 117.6 dB
  batch=65 (Dim üst sınırı 64'ün üstü): HATA YOK; çıktı (65, 1000); maks fark 7.451e-07
AOTI paketi (4 iş parçacığı) batch=1: p50 10.84 ms, p95 33.53 ms
eager (4 iş parçacığı) batch=1: p50 8.27 ms, p95 15.68 ms
ExportedProgram.module() batch=1: p50 8.13 ms, p95 16.61 ms
```

#### Bölüm X: ExecuTorch, temsilcisiz ve XNNPACK'li

Klasik yol: `to_edge(ep)` Edge dilinde graf kurar; `.to_executorch()` `.pte` baytlarını üretir. Kısa yol: `to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()])` önce bölümler ve temsilciye devreder. Çalıştırma: `Runtime.get().load_program(yol).load_method("forward").execute([x])`.

```
executorch 1.6.0 (pip)
=== a) temsilcisiz: to_edge -> to_executorch (taşınabilir çekirdekler) ===
  Edge dilinde 351 düğüm, 13 ayrı operatör; ilk 5:
      56  dim_order_ops._to_dim_order_copy.default
      56  aten.clamp.default
      52  aten.convolution.default
      34  aten._native_batch_norm_legit_no_training.default
      34  <built-in function getitem>
  dönüştürme 5.1 s
  taşınabilir .pte: boyut 10247560 B (9.77 MiB); maks fark 9.537e-07; SQNR 110.7 dB; gecikme p50 113.97 ms, p95 126.05 ms

=== b) XNNPACK temsilcisi: to_edge_transform_and_lower ===
  bölümlemeden sonra graf: 20 düğüm; temsilci çağrısı: 1; kalan:
      18  dim_order_ops._to_dim_order_copy.default
       1  executorch_call_delegate
       1  <built-in function getitem>
  dönüştürme 11.8 s
  program yöntemleri: ['x'] -> forward
  XNNPACK .pte: boyut 10199456 B (9.73 MiB); maks fark 4.470e-07; SQNR 116.7 dB; gecikme p50 9.32 ms, p95 11.12 ms

=== c) torch kıyas: aynı girdide eager (4 iş parçacığı) ===
  eager: p50 7.72 ms, p95 14.44 ms
```

#### Bölüm P: PT2E ile INT8

Sıra: `export(...).module()` → `prepare_pt2e(gm, XNNPACKQuantizer)` (gözlemci ekler) → kalibrasyon (32 rastgele girdi) → `convert_pt2e` (nicemle/çöz düğümleri) → tekrar `export` → XNNPACK'e bölümle → `.pte`. Nicemleyici ağırlıkta kanal başına simetrik, etkinleştirmede tensör başına ayarlanır.

```
=== PT2E: export -> prepare -> kalibrasyon -> convert -> lower ===
  prepare_pt2e: 163 gözlemci (activation_post_process)
  kalibrasyon+convert 6.3 s
  nicemleme düğümleri: {'quantized_decomposed.dequantize_per_channel.default': 54, 'quantized_decomposed.dequantize_per_tensor.default': 124, 'quantized_decomposed.quantize_per_tensor.default': 109}
  FP32'ye göre (nicemlenmiş graf, ExecuTorch öncesi): SQNR 20.7 dB; en büyük sınıf aynı mı: True
  temsilci çağrısı: 1; temsilci dışı kalan düğüm: 19
  INT8 .pte: boyut 2737440 B (2.61 MiB); maks fark 2.996e-02; SQNR 20.2 dB; gecikme p50 7.40 ms, p95 9.18 ms
  50 yeni girdide FP32-XNNPACK ile INT8-XNNPACK en büyük sınıf uyumu: 46/50; SQNR ortalama 18.0 dB (en küçük 15.6)
```

#### Bölüm S: şekil

![Gecikme (ms, batch 1) ve dosya boyutu çubukları: eager, ExportedProgram, AOTI, ExecuTorch taşınabilir, XNNPACK FP32, XNNPACK INT8](gorsel/k7-sek-02.png)

*Şekil 2. Aynı modelin CPU'da altı çalışma biçimindeki gecikmesi (p50; çubuk p95) ve dört dosyanın boyutu. Taşınabilir `.pte` bariz biçimde yavaştır; geri kalan beşinin farkı bu makinede gürültü içindedir.*

#### B: ölçümün okunması

![Logaritmik eksende p50 gecikme çubukları ve p95 çizgileri: eager 8,27; ExportedProgram 8,13; AOTI 10,84; ExecuTorch taşınabilir 113,97; XNNPACK FP32 9,32; XNNPACK INT8 7,40 milisaniye](gorsel/k7-sek-03.png)

*Şekil 3. Aynı ölçümler logaritmik eksende. Beş çubuk 7 ile 11 ms arasında toplanır (aralarındaki fark gürültü içinde); taşınabilir `.pte` 113,97 ms ile 12,2 kat uzaktadır. AOTI'nin uzun p95 çizgisi (33,53 ms) paylaşımlı makinenin etkisidir.*

Okuma. (1) Sağlam sonuç: temsilci ya da değil, 12 kat. (2) Sağlam sonuç: INT8 dosyası 3,73 kat küçük. (3) Ölçülemeyen sonuç: INT8 gecikme kazancı (7,40 ve 9,32 ms; p95 9,18 ve 11,12 ms). Batch 1'de ve küçük bir ağda ölçüm gürültüsü kazançtan büyük olabilir; kesin yargı için yinelenen ölçüm ve gerçek hedef cihaz gerekir. (4) AOTI ve `ep.module()` eager'dan hızlı çıkmadı: MobileNet bu CPU'da bellek ve çekirdek başlatma bakımından sınırlı olabilir; bu bir hipotezdir, ölçülmedi.

### Hangi yol ne zaman

Aşağıdaki tablo bu dersin önerisidir; yalnız "Bu makinede" sütunu ölçüldü. Diğer satırlar donanım gerektirir ve çalıştırılmadı.

![Tablo](gorsel/k7-tab-01.png)

**Torch-TensorRT.** Düşünce: `torch.compile`'ın arka ucu TensorRT olur. Dynamo grafı yakalar, TensorRT'nin desteklediği parçalar TensorRT motoruna gider, kalanı PyTorch'ta çalışır. `torch.export` ile birlikte kullanıldığında `ExportedProgram` TensorRT'ye derlenebilir. Bu makinede paket kurulu değil; derste çalıştırma yoktur. Çıkarım yolu GPU'da `.pt2` yerine TensorRT motorudur.

**Temsilciler.** Temsilci, grafın bir parçasını belirli bir donanıma özgü çekirdeklere devreden arka uçtur; bölümleyici (partitioner) hangi düğümlerin devredileceğini seçer, kalan düğümler taşınabilir çekirdeklerde çalışır. XNNPACK: CPU (Arm ve x86). Vulkan: mobil GPU. Qualcomm: Qualcomm NPU (Hexagon). Arm: Arm tabanlı NPU ve Cortex-M mikrodenetleyici. Bu derste yalnız XNNPACK çalıştırıldı; diğer üçü cihaz ister ve bu betikte denenmedi.

**ExecuTorch 1.0.** Ekim 2025'te kararlı sürüm 1.0 yayımlandı (kurulum tarihi ve sürüm geçmişi belgelerden okunmadı; bu bilgi ders müfredatından gelir; kurulan sürüm 1.6.0 ve `pip index` 1.0.0'dan 1.6.0'a on sürüm listeler). Kurulu pakette arka uç klasörleri: `xnnpack`, `vulkan`, `qualcomm`, `arm`, `apple`, `mediatek`, `openvino`, `cuda` ve diğerleri.

### Sık yapılan hatalar

**Hata 1: Örnek batch 1 iken Dim bildirmek.** Belirti: "You marked batch as dynamic but your code specialized it to be a constant (1)" (Bölüm Y). Neden: 0/1 özelleşmesi (Matematik 2). Düzeltme: örnek girdiye batch ≥ 2 ver; aralık [1, 64] olarak kalır ve batch 1 çalışır (çıktıda `batch= 1: ... fark 0.000e+00`).

**Hata 2: Şekle bağlı koşul ile aralığı uyuşturmamak.** Belirti: `if x.shape[0] > 4` ile "Constraints violated (b)!" ve önerilen düzeltme `b = Dim('b', min=5, max=64)`. Neden: koruma *B* ≥ 5 ister, aralık 1'den başlar. Düzeltme: ya aralığı önerildiği gibi daralt, ya koşulu graftan çıkar (örn. her iki dalı sayısal olarak yazılabilir biçimde ifade et).

**Hata 3: Veriye bağlı if yazmak.** Belirti: `GuardOnDataDependentSymNode: Could not guard on data-dependent expression Eq(u0, 1)`. Neden: `x.sum() > 0` çalışma anına kadar bilinmez. Düzeltme: `torch.cond(x.sum() > 0, f1, f2, (x,))` (Elle örnek, Adım 2). İki dal aynı şekil ve türde çıktı vermelidir.

**Hata 4: Aralığın çalışma zamanında hep denetleneceğini sanmak.** Belirti: `ep.module()` batch 65'e "Expected input ... to be <= 64" hatası verir; AOTI paketi ise batch 65'i hatasız çalıştırdı (çıktı (65, 1000), fark 7,45×10⁻⁷). Neden: AOTI paketi bu sürümde (torch 2.15.0, CPU) üst sınırı çalışma zamanında zorla denetlemedi. Burada sonuç doğru çıktı, ama bildirilen aralığın dışına dayanmak, bu ölçümde garanti olarak görülmedi; nedeni ayrıştırılmadı. Düzeltme: aralık denetimini çağıran kod yapsın; ya da paketi gerçek üst sınırla derle.

**Hata 5: to\_executorch'ı temsilcisiz çalıştırmak.** Belirti: `.pte` doğru çalışır (SQNR 110,7 dB) ama p50 113,97 ms (XNNPACK'te 9,32 ms). Neden: `to_edge(ep).to_executorch()` grafı taşınabilir çekirdeklere bırakır; 351 düğümün 34'ü `getitem`, 317'si Edge operatörü. Düzeltme: `to_edge_transform_and_lower` ile bölümleyici ver; graf 20 düğüme iner (1 temsilci çağrısı).

**Hata 6: PT2E sonucunu doğruluk sanmak.** Belirti: SQNR 20,2 dB, sınıf uyumu 46/50. Neden: ağırlık rastgele, kalibrasyon rastgele girdi: bu sayılar nicemlemenin gürültüsünü gösterir, görev doğruluğunu değil. Düzeltme: gerçek modelde gerçek kalibrasyon kümesiyle ve görev ölçütüyle (Ders 0007) ölç; bu dersteki kod yalnız boru hattının çalıştığını gösterir.

**Hata 7: Windows'ta derleyiciyi ortama almamak.** Belirti: `InductorError: InvalidCxxCompiler: Compiler: cl is not found` (bu dersin yazımında alındı). Neden: AOTInductor C++ üretir ve `cl.exe` ister. Düzeltme: "x64 Native Tools" isteminden çalıştır ya da `vcvars64.bat` ortamını al (kodda `vc_ortami`). Ek: yükleyici süreç kapanırken (`.pyd` paketinin geçici klasörünü silerken "Erişim engellendi" uyarısı verdi ve süreç çıkış kodu 139 (segmentasyon hatası) ile bitti); kodda çıktı yazıldıktan sonra `os._exit(0)` ile bu kapanış atlandı. Bu torch 2.15.0 ve Windows'a özgü bir gözlemdir.

**Hata 8: flatc yolda değil.** Belirti: XNNPACK `to_executorch` sırasında `FileNotFoundError: [WinError 2]` (bu dersin yazımında alındı). Neden: serileştirici `flatc` ikilisini `PATH`'te arar; pip onu venv'in `Scripts` klasörüne koyar. Düzeltme: `Scripts`'i `PATH`'e ekle (kodun başında).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Örnek girdi batch 1 ve `dynamic_shapes=({0: Dim("batch", min=1, max=64)},)` ile export "kodun bunu sabit 1'e özelleştirdi" hatası verdi. Doğru düzeltme hangisidir?

a) Aralığı min = 0 yap

b) Örnek girdide batch'i en az 2 ver; aralık [1, 64] kalsın

c) `Dim` yerine `torch.cond` kullan

d) Modeli `train()` kipine al

**Soru 2.** `if x.shape[0] > 4: return x*2` içeren modeli *B* ∈ [1, 64] ile export ettin ve hata aldın. Hata iletisinin önerdiği düzeltme neden doğru?

a) *B* hep 4'ten büyük olduğu için kod gereksiz

b) Koşul veriye bağlı olduğu için `cond` zorunlu

c) Aralığın üst sınırı 64 olamaz

d) Örnek *B* = 8 "doğru" dalı seçti ve koruma *B* ≥ 5 kaydetti; aralığın [5, 64] olması gerekir

**Soru 3.** Aynı grafa, toplamı −2,5 olan girdi *x* = (−1; −2; 0,5) verildi (`torch.cond(x.sum() > 0, sin, cos, ...)`). Çıktı ne olur ve iki dalın bedeli nedir?

a) (0,5403; −0,4161; 0,8776), cos dalı; iki alt graf da pakette, yalnız biri çalışır

b) (−0,8415; −0,9093; 0,4794), sin dalı; yalnız doğru dal pakete girer

c) Hata: `cond` negatif toplamı desteklemez

d) İki dalın toplamı: sin *x* + cos *x*

**Soru 4.** `to_edge(ep).to_executorch()` ile üretilen `.pte` doğru çıktı verdi (SQNR 110,7 dB) ama p50 113,97 ms; XNNPACK temsilcili sürüm 9,32 ms. Oran ve neden?

a) 1,2 kat; ölçüm gürültüsü

b) 12,2 kat; XNNPACK bellekte daha az yer tutar

c) 12,2 kat; temsilcisiz graf taşınabilir çekirdeklerle 317 Edge operatörü olarak çalışır, XNNPACK ise tek çağrıda optimize çekirdekleri kullanır

d) 0,08 kat; temsilci daha yavaştır

**Soru 5.** PT2E çıktısında 163 gözlemci, 109 `quantize_per_tensor` ve 54 `dequantize_per_channel` var. 54 sayısı neye karşılık gelir ve INT8 `.pte` neden 3,73 kat küçük?

a) 54 aktivasyon; ağırlıklar FP32 kalır, küçülme BN'den

b) 54 = 52 evrişim + 2 doğrusal ağırlık (kanal başına); ağırlıklar 4 bayttan 1 bayta iner

c) 54 BN katmanı; küçülme budamadan

d) 54 rastgele sayıdır; boyut kalibrasyona bağlıdır

### Kendin yap

1. **Aralık yayılımı.** `x` için `Dim("a", min=1, max=8)`, `y` için `Dim("b", min=2, max=5)`; çıktı `torch.cat([x, y], 0)`. Çıktı satırı ifadesi ve aralığı nedir? *a* = 8, *b* = 6 çalışır mı? **Cevap:**  İfade *a* + *b*; aralık [1 + 2, 8 + 5] = [3, 13]. *b* = 6 bildirilen *b* ≤ 5'i aşar: giriş denetimi hata verir (Elle örnek Adım 1'deki *a* = 9 gibi). Doğrulama: ders kodundaki `Birlestir` sınıfını bu aralıklarla çalıştır.
2. **INT8 bayt tahmini.** Bir modelde conv ve doğrusal ağırlık sayısı `N_w = 3 200 000`, toplam çıktı kanalı *C* = 14 000, sapma sayısı `N_b = 6 000`. FP32 ve INT8 bayt tahminini ve oranı bul (BN katlanmış varsay). **Cevap:**  FP32: `4(N_w + N_b) = 4·3 206 000 = 12 824 000` bayt. INT8: `N_w + 4C + 4N_b = 3 200 000 + 56 000 + 24 000 = 3 280 000` bayt. Oran 12 824 000/3 280 000 = 3,91. Bu derste ölçülen oran 3,73 (üstbilgi ve temsilci dışı düğümler oranı düşürür).
3. **SQNR'den hata oranı.** Bir `.pte` PyTorch'a göre SQNR 20,2 dB, AOTI paketi 118,2 dB verdi. İkisinin bağıl genlik hatası nedir ve oranları kaçtır? **Cevap:**  `10^(−20,2/20) = 10^(−1,01) = 0,0977`; `10^(−118,2/20) = 10^(−5,91) = 1,23×10^(−6)`. Oran 0,0977/1,23×10⁻⁶ ≈ 79 400, yani `10^(98/20) = 10^(4,9)` (iki SQNR farkı 98 dB). INT8 nicemleme hatası, FP32 yeniden derleme hatasından yaklaşık 8×10⁴ kat büyüktür.

## Konu 8: Proje: YOLO'yu TensorRT ile FP16 ve INT8 derlemek

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0015).** TensorRT 11'de INT8 nasıl istenir? `BuilderFlag.INT8` var mı?

**Soru 2 (Ders 0007).** Kalibrasyonda *max* ile *entropi* yöntemi eşiği nasıl seçer?

**Soru 3 (Ders 0012).** YOLO'yu dinamik batch ile ONNX'e aktarırken Detect başlığında ne düzeltmiştin ve NMS'i nereye koymuştun?

### Neden gerekli

Bir model "çalışıyor" demek dağıtım kararı vermez. Karar için tek bir tablo gerekir: hangi duyarlıkta, hangi batch'te, ne kadar hızlı, ne kadar bellek, ne kadar doğruluk kaybı. Bu ders bu tabloyu üretir. Ders 0014 ve 0015'te ResNet-50 ile öğrendiklerini tek bir tespit modeline uygular; ölçüm yöntemi ve raporlama bu dersin asıl çıktısıdır. Aşağıdaki sayılar bu makinede ölçüldü (RTX 5070 Ti, TensorRT 11.5.0.63, YOLO11n, 640×640).

- **FP16:** mAP@0,5:0,95 42,84 (FP32: 42,81); fark +0,03 puan. Plan 12,97 MiB'den 7,11 MiB'e iner (batch 1). Gecikme p50: batch 1'de 3,636 ms (FP32: 3,611), batch 8'de 3,682 ms (FP32: 4,460).
- **INT8 (karma kalibrasyon kümesi):** mAP@0,5:0,95 37,38: −5,43 puan. Hız da kazanılmadı: p50 batch 1'de 4,206 ms (FP32'ye göre 0,86 kat), batch 8'de 6,617 ms (0,67 kat).
- **Duyarlılık analizi:** en hassas 8 grubu FP16'da bırakmak kaybı −4,43 puana indirdi; tamamını kapatmadı.
- **Kalibrasyon kümesi:** karma (gündüz, gece, yağmur) küme rastgele ve parlak kümeden daha iyi çıkmadı (37,4 / 37,8 / 38,2). Bu ölçümden küme üstünlüğü sonucu çıkmaz (Hata 4).
- **Sürpriz:** INT8 batch 8 planı 199,92 MiB; FP32 planı 11,21 MiB. Ağırlık hesabına göre INT8 için 2,52 MiB beklenirdi. Nedeni ayrıştırılmadı (Hata 5).

GPU, canlı bir uygulamayla paylaşımlı. Aynı betiğin iki koşusunda FP32 batch 1 p50 4,535 ve 3,612 ms çıktı (ilki çıktı dosyasında yok; geliştirme koşusu). mAP değerleri iki koşuda aynıydı; gecikmeler değildi. Gecikme farklarını %25 altında yorumlama.

Bu makinede projeye özgü ince ayarlı model (Aşama 5, Ders 0021) ve hedef kamera görüntüleri yok. Model: hazır COCO ağırlığı `yolo11n.pt`. Değerlendirme: COCO val2017'nin bu makinedeki 500 görüntüsü. Kalibrasyon: `coco128` (val ile ayrık). "Yağmur" görüntüleri **sentetik** (kod: `yagmur`); gerçek kamera yağmuru değildir. "Gece" = havuzdaki en karanlık görüntüler.

### Sezgi

Proje bir deneydir; bir hat ve bir ölçüm planı gerekir. Hat beş adımdır: (1) PyTorch YOLO'yu ONNX'e aktar, NMS dışarıda; (2) FP16 için ModelOpt AutoCast, INT8 için ModelOpt PTQ; (3) her ONNX'ten TensorRT planı derle; (4) planı aynı kodla ölç; (5) tabloyu CSV'den üret.

![Hat: YOLO11n PyTorch, ONNX dışa aktarma, FP16 AutoCast ya da INT8 PTQ ile ModelOpt, TensorRT derleme, plan, ölçüm ve CSV](gorsel/k8-sek-01.png)

*Şekil 1. Proje hattı. İki kol (FP16 ve INT8) aynı ONNX'ten çıkar ve aynı derleme ve ölçüm koduna girer; karşılaştırma bu yüzden adildir.*

İkinci sezgi **ölçüm disiplinidir**. Ortalama gecikme uç değerlerle kayar; p50 ve p95 kuyruğu gösterir. Verim batch'e bağlıdır: batch 8'in FPS değeri tek bir karenin gecikmesini söylemez. mAP ise yalnız sabit tutulan bir hat ile karşılaştırılır: aynı görüntüler, aynı ön işleme, aynı eşik ve NMS ayarı. Bu derste eşik 0,001, NMS IoU 0,7, en çok 300 kutu.

Üçüncü sezgi **INT8 hız garantisi değildir**. INT8 çekirdekleri hızlıdır ama nicemleme sınırlarında (FP16'dan INT8'e geçişte) dönüşüm katmanları gerekir ve SiLU gibi etkinleştirmeler Q/DQ'yu kaynaştırmayı zorlaştırır. Küçük bir model olan YOLO11n'de çekirdekler zaten kısa sürer; dönüşüm bedeli kazancı yutabilir. Bu makinede INT8 yavaş çıktı ve planda çok sayıda Cast var; ama nedeni ayrıştırılmadı (Sonuç tablosu bölümü: "Gözlem, kanıtlanmadı").

![Sol: mAP@0,5:0,95 sütunları; sağ: batch 1 ve batch 8 için p50 gecikme sütunları; beş model](gorsel/k8-sek-02.png)

*Şekil 2. Ölçülen sonuç. Sol: mAP, FP16'da FP32 ile aynı, INT8'de 4-5 puan düşük. Sağ: p50 GPU süresi; INT8 hiçbir batch'te FP32'den hızlı değil. Değerler `0019_sonuc.csv`'den.*

### Matematik: adım adım

**Gösterim.** *B*: batch; *t*: bir çalıştırmanın GPU süresi (ms); *x*₍ᵢ₎: sıralı örnek; *s*: nicemleme ölçeği; *σ*: standart sapma; SQNR = 10 log₁₀(‖*x*‖²/‖*x* − *x̂*‖²) (ortak notlardaki tanım). Nicemleme gösterimi Ders 0006 ve Jacob ve ark. 2018, Bölüm 2.1 ile uyumludur: *q* = clip(round(*x*/*s*) + *z*, *q*ₘᵢₙ, *q*ₘₐₓ); geri nicemleme *x̂* = *s*(*q* − *z*) Denklem (1)'dir (*r* = *S*(*q* − *Z*)).

#### 1. Yüzdelik gecikme ve verim

![Türetme kartı: 1. Yüzdelik gecikme ve verim](gorsel/k8-tur-01.png)

*Türetme kartı: Yüzdelik gecikme ve verim (adımlar numaralı).*

#### 2. IoU, eşleştirme ve AP (101 nokta)

![Türetme kartı: 2. IoU, eşleştirme ve AP (101 nokta)](gorsel/k8-tur-02.png)

*Türetme kartı: IoU, eşleştirme ve AP (101 nokta) (adımlar numaralı).*

#### 3. INT8 hata modeli: SQNR ve amax/*σ*

![Türetme kartı: 3. INT8 hata modeli: SQNR ve amax/σ](gorsel/k8-tur-03.png)

*Türetme kartı: INT8 hata modeli: SQNR ve amax/σ (adımlar numaralı).*

#### 4. Bir-bir duyarlılık analizi

![Türetme kartı: 4. Bir-bir duyarlılık analizi](gorsel/k8-tur-04.png)

*Türetme kartı: Bir-bir duyarlılık analizi (adımlar numaralı).*

#### 5. Plan boyutu öngörüsü

![Türetme kartı: 5. Plan boyutu öngörüsü](gorsel/k8-tur-05.png)

*Türetme kartı: Plan boyutu öngörüsü (adımlar numaralı).*

### Elle örnek

Aşağıdaki her sayı kod çıktısındadır (Bölüm E).

#### Adım 1: IoU

- GT\_1: *x*, *y*, *w*, *h* = 10, 10, 40, 40; GT\_2: 60, 60, 30, 30.
- d\_1 (skor 0,95): kutu (30, 30, 40, 40); GT\_1 ile kesişim 20×20 = 400, birleşim 1600 + 1600 − 400 = 2800; IoU = 0,1429. Yüksek skorlu ama yanlış kutu.
- d\_2 (0,90): (12, 12, 40, 40); kesişim 38×38 = 1444, birleşim 1756; IoU = 0,8223.
- d\_3 (0,80): (58, 62, 30, 30); GT\_2 ile kesişim 28×28 = 784, birleşim 1016; IoU = 0,7717.
- d\_4 (0,60): GT\_1'e IoU 0,8257 ama GT\_1 d\_2 ile eşleşti: FP.

#### Adım 2: AP, *τ* = 0,5

- tp = [0, 1, 1, 0]. Birikimli TP = [0, 1, 2, 2], FP = [1, 1, 1, 2].
- Kesinlik = [0; 0,5; 0,6667; 0,5]; yineleme = [0; 0,5; 1; 1].
- Zarf (sağdan en büyük) = [0,6667; 0,6667; 0,6667; 0,5].
- *r* ∈ [0, 1] için ilk *r*ₖ ≥ *r* olan *k* hep ≤ 2; zarf 0,6667. `AP_(0,5) = 0,66667`. *τ* = 0,75 için tp aynı (0,8223 ve 0,7717 ≥ 0,75); AP aynı.

#### Adım 3: mAP@0,5:0,95

- *τ* = 0,80: d\_2 geçer (0,8223), d\_3 kalır (0,7717). tp = [0, 1, 0, 0]; yineleme en çok 0,5, zarf 0,5. *r* ≤ 0,5 için 51 nokta: `AP_(0,80) = 51·0,5/101 = 0,2525`.
- *τ* = 0,85, 0,90, 0,95: hiçbir tespit geçmez; AP = 0.
- mAP = (6·0,6667 + 0,2525 + 0 + 0 + 0)/10 = 0,42525. pycocotools: 0,42525, `AP_(0,5) = 0,66667`. Aynı.

#### Adım 4: yüzdelik gecikme

- 12 ölçüm: *n* − 1 = 11. *p*₅₀: *h* = 5,5; *x*₍₅₎ = *x*₍₆₎ = 2,31; *p*₅₀ = 2,31.
- *p*₉₅: *h* = 0,95·11 = 10,45; *x*₍₁₀₎ = 2,74, *x*₍₁₁₎ = 3,90; *p*₉₅ = 2,74 + 0,45·1,16 = 3,262.
- Ortalama 2,475; *p*₅₀ = 2,31 ile %7 fark. Verim: 1000/2,31 = 432,9 FPS (*B* = 1).

#### Adım 5: SQNR modeli

- *N*(0, 1), 10⁶ örnek: amax = 4,732, *σ* = 1,0007; oran 4,73; 52,868 − 20 log₁₀ 4,73 = 39,37 dB. Ölçülen: 39,37 dB.
- Aynı vektöre 20*σ*'lık 10 uç değer ekle: oran 19,98; formül 26,86 dB; ölçülen 26,86 dB. On örnek 12,5 dB kaybettirdi.

### Kod: ONNX'ten plana, plandan tabloya

Dosya: `asama-8/kod/0019_yolo_tensorrt_proje.py`. Aşamalar: `elle` (E), `uret` (U: ONNX, FP16, kalibrasyon kümeleri, duyarlılık, INT8), `derle` (D), `olc` (O), `teshis` (S), `tablo` (T). Çıktılar `kod/cikti/0019_cikti.txt` ve `0019_sonuc.csv`, şekil `0019_sonuc.png`. Ders 0006'nın `simetrik_parametre`, `nicemle`, `geri_nicemle` ve `sqnr_db` işlevleri içe aktarılır. YOLO sarmalayıcı ve ModelOpt çağrıları Ders 0012 ve 0015'tekiyle aynı desendir.

```
.venv-gpu\Scripts\python.exe -X utf8 kod\0019_yolo_tensorrt_proje.py --asama elle
.venv-gpu\Scripts\python.exe -X utf8 kod\0019_yolo_tensorrt_proje.py --asama uret
python ..\araclar\gpu_calistir.py .venv-gpu\Scripts\python.exe -X utf8 kod\0019_yolo_tensorrt_proje.py --asama derle --modeller fp32,fp16,int8_karma
python ..\araclar\gpu_calistir.py .venv-gpu\Scripts\python.exe -X utf8 kod\0019_yolo_tensorrt_proje.py --asama olc
python ..\araclar\gpu_calistir.py .venv-gpu\Scripts\python.exe -X utf8 kod\0019_yolo_tensorrt_proje.py --asama teshis
.venv-gpu\Scripts\python.exe -X utf8 kod\0019_yolo_tensorrt_proje.py --asama tablo
```

**Araç notu.** `trtexec` bu makinede yok; yerine Python API kullanıldı. Eşdeğer komut (bu makinede *çalıştırılmadı*): `trtexec --onnx=yolo11n.onnx --shapes=girdi:8x3x640x640 --stronglyTyped --iterations=450 --warmUp=30 --percentile=95` (bayrak adları belgeden okunmadı; kendi sürümünde `trtexec --help` ile doğrula). ModelOpt ve ONNX Runtime ile TensorRT 11'in uyumu için ModelOpt ayrı klasöre (`.denetim/0015_paketler`) kuruldu; betik o klasörü `sys.path`'e ekler.

#### Bölüm E: elle örneğin sayıları

Elle AP hesabı ve pycocotools karşılaştırması:

```
def ap_elle(sk, tp, n_gt):
    """sk: azalan skorlu tespitler için doğru/yanlış (tp: 1/0). 101 noktalı AP (COCO tanımı)."""
    tpc = np.cumsum(tp)
    fpc = np.cumsum(1 - np.array(tp))
    rc = tpc / n_gt
    pr = tpc / (tpc + fpc)
    for i in range(len(pr) - 2, -1, -1):                    # sağdan sola en büyük: tek yönlü azalan zarf
        pr[i] = max(pr[i], pr[i + 1])
    r101 = np.linspace(0, 1, 101)
    ap_ = 0.0
    for r_ in r101:
        k = np.searchsorted(rc, r_, side="left")
        ap_ += pr[k] if k < len(pr) else 0.0
    return ap_ / 101, rc, pr
```

Çıktı (E1-E5):

```
=== E1. IoU ve eşik: iki GT kutusu, dört tespit (xywh, piksel) ===
d1 skor 0.95 kutu [30, 30, 40, 40]: en iyi GT1  kesişim 400  birleşim 2800  IoU = 0.1429
d2 skor 0.90 kutu [12, 12, 40, 40]: en iyi GT1  kesişim 1444  birleşim 1756  IoU = 0.8223
d3 skor 0.80 kutu [58, 62, 30, 30]: en iyi GT2  kesişim 784  birleşim 1016  IoU = 0.7717
d4 skor 0.60 kutu [14, 8, 36, 44]: en iyi GT1  kesişim 1440  birleşim 1744  IoU = 0.8257

=== E2. AP (101 nokta) ve mAP@0.5:0.95: elle ve pycocotools ===
IoU eşiği 0.50: tp = [0, 1, 1, 0]  yineleme(recall) = [0.0, 0.5, 1.0, 1.0]  kesinlik(zarf) = [0.6667, 0.6667, 0.6667, 0.5]  AP = 0.66667
IoU eşiği 0.75: tp = [0, 1, 1, 0]  yineleme(recall) = [0.0, 0.5, 1.0, 1.0]  kesinlik(zarf) = [0.6667, 0.6667, 0.6667, 0.5]  AP = 0.66667
10 eşik için AP: [0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.6667, 0.2525, 0.0, 0.0, 0.0]  mAP@0.5:0.95 = 0.42525
pycocotools: AP@[.5:.95] = 0.42525  AP@.5 = 0.66667  AP@.75 = 0.66667
elle ile pycocotools aynı: True

=== E3. Yüzdelik gecikme: 12 ölçüm (ms), doğrusal aradeğerleme ===
p50: konum = 0.50 x (12 - 1) = 5.50  ts[5] = 2.31  ts[6] = 2.31  -> 2.3100  np.percentile = 2.3100
p95: konum = 0.95 x (12 - 1) = 10.45  ts[10] = 2.74  ts[11] = 3.90  -> 3.2620  np.percentile = 3.2620
ortalama = 2.4750  (uç değer 3,90 ortalamayı çeker; p50 çekmez)
verim FPS = B x 1000 / t: B=1: 432.9  B=8 (t aynı varsayımıyla): 3463.2

=== E4. INT8 hata modeli: SQNR = 10 log10(12) + 20 log10(127) - 20 log10(amax/sigma) (Ders 0006 işlevleri) ===
sabit terim 10 log10(12) + 20 log10(127) = 10.792 + 42.076 = 52.868 dB
N(0,1), 1 milyon örnek               amax =  4.732  sigma = 1.0007  amax/sigma =   4.73  ölçülen SQNR =  39.37 dB  formül =  39.37 dB
N(0,1) + 20 sigma'lık 10 uç değer    amax = 20.000  sigma = 1.0010  amax/sigma =  19.98  ölçülen SQNR =  26.86 dB  formül =  26.86 dB

=== E5. Plan boyutu tahmini: parametre sayısı x bayt (YOLO11n) ===
FP32 ağırlık sayısı = 2,641,454  FP32 = 10.08 MiB  FP16 = 5.04 MiB  INT8 (1 bayt) = 2.52 MiB
```

#### Bölüm U: ONNX, kalibrasyon kümeleri, duyarlılık, INT8

Duyarlılık döngüsü: her grup tek başına nicemlenir (`nodes_to_quantize`, tam eşleşme için `^ad$`), çıktı SQNR'ı FP32'ye göre ölçülür. ModelOpt düğüm adlarını düzenli ifade sayar; `node_conv2d` yazarsan `node_conv2d_1`, `node_conv2d_2`... de eşleşir (Hata 1).

```
def gruplar(onnx_yolu):
    import onnx
    m = onnx.load(onnx_yolu)
    d = collections.defaultdict(list)
    for n in m.graph.node:
        if n.op_type == "Conv":
            d[grup_adi(n, n.input[1])].append("^" + re.escape(n.name) + "$")     # ModelOpt adı düzenli ifade sayar: tam eşleşme
        elif n.op_type == "MatMul":
            d["matmul"].append("^" + re.escape(n.name) + "$")
    return dict(sorted(d.items()))
```

```
for ad, dugumler in G.items():
    yol = g(f"sens_{ad}.onnx")
    if not Path(yol).exists():
        sessiz(mq.quantize, g("f32.onnx"), quantize_mode="int8", calibration_data={GIRDI: xk}, calibration_method="max",
               calibration_eps=["cpu"], nodes_to_quantize=dugumler, output_path=yol, log_level="ERROR", high_precision_dtype="fp32")
    s = ort.InferenceSession(yol, providers=["CPUExecutionProvider"])
    y = np.concatenate([s.run(None, {GIRDI: xt[i:i + 1]})[0] for i in range(len(xt))])
    sens[ad] = dict(n=len(dugumler), kutu=float(sqnr_db(ref[:, :4], y[:, :4])), sinif=float(sqnr_db(ref[:, 4:], y[:, 4:])))
    Path(yol).unlink()
```

Kalibrasyon kümeleri ve INT8 üretimi:

```
def kalibrasyon_kumeleri(V):
    """Üç küme (her biri N_KAL görüntü): rastgele; yalnız parlak; karma = %50 gündüz + %25 gece + %25 yağmur.
    Duyarlılık sınaması için havuzdan 16 görüntü ayrılır; hiçbir kümede yer almaz."""
    rng = np.random.default_rng(TOHUM)
    n = len(V["Xh"])
    sira = rng.permutation(n)
    tut, havuz = sira[:16], sira[16:]
    lh = V["lh"]
    havuz_s = havuz[np.argsort(lh[havuz])]                  # parlaklığa göre artan
    rast = rng.choice(havuz, N_KAL, replace=False)
    parlak = havuz_s[-N_KAL:]
    gunduz = rng.choice(havuz_s[len(havuz_s) // 2:], N_KAL // 2, replace=False)
    gece = havuz_s[: N_KAL // 4]
    ygm = rng.choice(havuz_s[len(havuz_s) // 2:], N_KAL // 4, replace=False)
    Xk = np.concatenate([V["Xh"][gunduz], V["Xh"][gece],
                         np.stack([yagmur(V["Xh"][i], np.random.default_rng(TOHUM + 500 + int(i))) for i in ygm])])
    return dict(rastgele=V["Xh"][rast], parlak=V["Xh"][parlak], karma=Xk), V["Xh"][tut], dict(
        lum_rast=float(lh[rast].mean()), lum_parlak=float(lh[parlak].mean()),
        lum_karma=float(np.mean(list(lh[gunduz]) + list(lh[gece]) + [lh[i] * 0.85 for i in ygm])))
```

```
plan = [("int8_karma", "karma", "entropy", None), ("int8_rastgele", "rastgele", "entropy", None),
        ("int8_parlak", "parlak", "entropy", None), ("int8_max", "karma", "max", None),
        ("int8_hassas", "karma", "entropy", sum((G[a] for a in hassas), [])),
        ("int8_genis", "karma", "entropy", sum((G[a] for a in genis), []))]
```

Çıktı (U1-U4; U2'deki "süre 0,0 sn" ONNX'in önbellekten okunduğunu gösterir):

```
=== U1. Ortam ===
TensorRT 11.5.0.63  ModelOpt 0.48.0  onnx 1.23.2  onnxruntime 1.32.0  torch 2.15.0+cu132
BuilderFlag içinde FP16/INT8 var mı: {'FP16': False, 'INT8': False}

=== U2. ONNX dışa aktarma: YOLO11n, girdi (batch, 3, 640, 640), batch 1-8 dinamik, NMS grafın dışında ===
düğüm 335  opset [20]  dosya 10.70 MiB  süre 0.0 sn
op dağılımı: {'Conv': 88, 'Mul': 79, 'Sigmoid': 78, 'Concat': 22, 'Slice': 18, 'Add': 16, 'Reshape': 12, 'MaxPool': 6}
çıktı şekli: ['batch', 84, 8400] = (batch, 4 kutu + 80 sınıf, 8400 çapa)
ORT CPU - PyTorch: max|fark| = 1.55e-02  (batch 2, gerçek görüntü)

=== U3. FP16: ModelOpt AutoCast (FP32 girdi/çıktı korunur) ===
fp16: 338 düğüm {'Conv': 88, 'Mul': 79, 'Sigmoid': 78, 'Concat': 22, 'Slice': 18, 'Add': 16}  dosya 5.15 MiB

=== U4. Kalibrasyon kümeleri (coco128 havuzu, val ile ayrık; 16 görüntü duyarlılık sınaması için ayrıldı) ===
val: 500 görüntü  karanlık çeyrek 125  sentetik yağmur 125  | havuz 128
val parlaklık ort. (gri/255): tümü 0.437  karanlık çeyrek 0.283
küme parlaklıkları: rastgele 0.443  parlak 0.523  karma 0.437  (her küme 64 görüntü)
```

Duyarlılık sırası (U5; bölümün tamamı çıktı dosyasında):

```
=== U5. Duyarlılık analizi: her grup tek başına INT8, gerisi FP32 (max kalibrasyon, 16 görüntü; SQNR 16 ayrılmış görüntüde) ===
grup matmul    düğüm  2  SQNR kutu  37.74 dB  sınıf  18.73 dB
grup 02        düğüm  4  SQNR kutu  29.39 dB  sınıf  19.61 dB
grup 01        düğüm  1  SQNR kutu  33.14 dB  sınıf  19.96 dB
grup 23.sinif  düğüm 15  SQNR kutu  49.58 dB  sınıf  21.94 dB
grup 04        düğüm  4  SQNR kutu  33.32 dB  sınıf  23.40 dB
grup 23.dfl    düğüm  1  SQNR kutu  44.51 dB  sınıf    inf dB
en hassas 3 grup (min SQNR): ['matmul', '02', '01']
en hassas 8 grup: ['matmul', '02', '01', '23.sinif', '04', '09', '10', '13']
```

INT8 üretimi ve kalibrasyon kümesine göre etkinleştirme ölçekleri (U6, U7). "önbellekte" ifadesi: bu modeller geliştirme koşusunda üretildi, betik yeniden üretmedi.

```
=== U6. ModelOpt PTQ: INT8 modeller (Q/DQ), kalibrasyon CPU'da ===
int8_karma     yöntem entropy küme karma    Q 191 DQ 191 Conv 88  dışlanan düğüm 0  önbellekte (ilk üretim yeniden yapılmadı)  dosya 5.34 MiB
int8_rastgele  yöntem entropy küme rastgele Q 191 DQ 191 Conv 88  dışlanan düğüm 0  önbellekte (ilk üretim yeniden yapılmadı)  dosya 5.34 MiB
int8_parlak    yöntem entropy küme parlak   Q 191 DQ 191 Conv 88  dışlanan düğüm 0  önbellekte (ilk üretim yeniden yapılmadı)  dosya 5.34 MiB
int8_max       yöntem max     küme karma    Q 191 DQ 191 Conv 88  dışlanan düğüm 0  önbellekte (ilk üretim yeniden yapılmadı)  dosya 5.34 MiB
int8_hassas    yöntem entropy küme karma    Q 178 DQ 178 Conv 88  dışlanan düğüm 7  önbellekte (ilk üretim yeniden yapılmadı)  dosya 5.33 MiB
int8_genis     yöntem entropy küme karma    Q 118 DQ 118 Conv 88  dışlanan düğüm 39  süre  22.4 sn  dosya 5.25 MiB

=== U7. Etkinleştirme ölçekleri: kümeye göre (aynı grafik, aynı Q düğümü) ===
ortak etkinleştirme Q düğümü: 103
ölçek oranı parlak/karma: medyan 1.000  min 0.188  max 3.915  (<1: parlak küme daha dar aralık görür)
ölçek oranı rastgele/karma: medyan 1.091  min 0.548  max 2.118
```

#### Bölüm D: TensorRT derleme (`trtexec --shapes` eşdeğeri)

Her plan sabit batch ile derlenir (`min = opt = max = B`); ağ güçlü tiplidir, çalışma alanı 2 GiB, zamanlama önbelleği planlar arasında paylaşılır (derleme süreleri bu yüzden birbirinden farklı çıkar).

```
def derle_motor(yol, plan, B):
    """trtexec --onnx=... --shapes=girdi:BxHxW eşdeğeri: min=opt=max=B, güçlü tipli ağ, 2 GiB çalışma alanı."""
    L = gunluk()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    if not pr.parse_from_file(str(yol)):
        raise RuntimeError([pr.get_error(i).desc() for i in range(pr.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    p = b.create_optimization_profile()
    sh = (B, 3, BOY, BOY)
    p.set_shape(GIRDI, sh, sh, sh)
    cfg.add_optimization_profile(p)
    tc = cfg.create_timing_cache(ZAMANLAMA.read_bytes() if ZAMANLAMA.exists() else b"")
    cfg.set_timing_cache(tc, False)
    t = time.perf_counter()
    pl = b.build_serialized_network(net, cfg)
    sn = time.perf_counter() - t
    if pl is None:
        raise RuntimeError("derleme başarısız: " + " | ".join(m for s, m in L.kayit if s <= 1)[:300])
    ZAMANLAMA.write_bytes(bytes(tc.serialize()))
    Path(plan).write_bytes(bytes(pl))
    return sn, pl.nbytes, net.num_layers
```

```
=== D1. Derleme: güçlü tipli ağ, sabit batch (min=opt=max), 2 GiB çalışma alanı, zamanlama önbelleği paylaşılır ===
fp32           B=1  ağ 812 katman  derleme   61.4 sn  plan  12.97 MiB   (FP32)
fp32           B=8  ağ 812 katman  derleme   39.1 sn  plan  11.21 MiB   (FP32)
fp16           B=1  ağ 846 katman  derleme   39.3 sn  plan   7.11 MiB   (FP16 (AutoCast))
fp16           B=8  ağ 846 katman  derleme   42.1 sn  plan   6.40 MiB   (FP16 (AutoCast))
int8_karma     B=1  ağ 2079 katman  derleme   55.9 sn  plan  29.30 MiB   (INT8 entropi, karma küme)
int8_karma     B=8  ağ 2079 katman  derleme   56.5 sn  plan 199.92 MiB   (INT8 entropi, karma küme)
int8_hassas    B=1  ağ 1996 katman  derleme   30.7 sn  plan  28.93 MiB   (INT8 karma, hassas gruplar FP16)
int8_hassas    B=8  ağ 1996 katman  derleme   18.8 sn  plan 196.79 MiB   (INT8 karma, hassas gruplar FP16)
int8_rastgele  B=8  ağ 2079 katman  derleme   19.3 sn  plan 199.92 MiB   (INT8 entropi, rastgele küme)
int8_parlak    B=8  ağ 2079 katman  derleme   19.2 sn  plan 199.92 MiB   (INT8 entropi, yalnız parlak küme)
int8_max       B=8  ağ 2079 katman  derleme   19.6 sn  plan 199.92 MiB   (INT8 max, karma küme)
int8_genis     B=1  ağ 1604 katman  derleme   37.2 sn  plan  29.00 MiB   (INT8 karma, en hassas 8 grup FP16)
int8_genis     B=8  ağ 1604 katman  derleme   18.0 sn  plan 194.92 MiB   (INT8 karma, en hassas 8 grup FP16)
```

#### Bölüm O: ölçüm

Çıkarım sonrası işleme: çok etiketli NMS (her kutu-sınıf çifti aday), eşik 0,001, IoU 0,7. Gecikme: her çalıştırma CUDA olaylarıyla ölçülür; 30 ısınma, 3×150 ölçüm; yalnız GPU süresi (kopyalar ve NMS hariç; NMS ayrı ölçülür).

```
def sonlandir(cikti, esik=0.001, iou=0.7, maks=300, ham=30000):
    """Tek görüntü, (84, 8400): çok etiketli NMS (her (kutu, sınıf) çifti aday), torchvision batched_nms."""
    import torch
    import torchvision
    kutu, skor = cikti[:4].T, cikti[4:]
    si, ki = torch.nonzero(skor > esik, as_tuple=True)
    s = skor[si, ki]
    if len(s) > ham:
        top = s.topk(ham).indices
        si, ki, s = si[top], ki[top], s[top]
    b = kutu[ki]
    xyxy = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
    tut = torchvision.ops.batched_nms(xyxy, s, si, iou)[:maks]
    return xyxy[tut], s[tut], si[tut]
```

```
def sureler(self, tekrar=150, isinma=30, tur=3):
    torch = self.torch
    out = []
    for _ in range(tur):
        for i in range(isinma + tekrar):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(self.akis)
            self.kos()
            e1.record(self.akis)
            self.akis.synchronize()
            if i >= isinma:
                out.append(e0.elapsed_time(e1))
    return np.array(out)
```

```
=== O1. Donanım ve sürüm ===
GPU NVIDIA GeForce RTX 5070 Ti  torch 2.15.0+cu132  TensorRT 11.5.0.63  sürücü: nvidia-smi 621.14
değerlendirme: 500 val2017 görüntüsü | karanlık çeyrek 125 | sentetik yağmur 125 (aynı görüntüler yağmurlu) | eşik 0,001, NMS IoU 0,7, en çok 300

=== O2. mAP (batch 8 planı) ve gecikme: p50/p95 (3 tur x 150 çalıştırma, CUDA olayları, yalnız GPU süresi) ===
fp32           B=1  p50   3.612 ms  p95   5.317 ms  verim    276.9 FPS  bağlam belleği     40 MiB  etkinleştirme   37.2 MiB  plan  12.97 MiB
fp32           B=8  p50   4.460 ms  p95   9.533 ms  verim   1793.6 FPS  bağlam belleği    290 MiB  etkinleştirme  250.0 MiB  plan  11.21 MiB
               mAP@.5:.95 0.4281  mAP@.5 0.5836  karanlık 0.4681  yağmurlu görüntüler: temiz 0.4715 -> yağmur 0.3592
fp16           B=1  p50   3.636 ms  p95   5.838 ms  verim    275.0 FPS  bağlam belleği     22 MiB  etkinleştirme   18.1 MiB  plan   7.11 MiB
fp16           B=8  p50   3.682 ms  p95   5.900 ms  verim   2172.6 FPS  bağlam belleği    128 MiB  etkinleştirme  125.0 MiB  plan   6.40 MiB
               mAP@.5:.95 0.4284  mAP@.5 0.5836  karanlık 0.4696  yağmurlu görüntüler: temiz 0.4717 -> yağmur 0.3594
int8_karma     B=1  p50   4.206 ms  p95   6.271 ms  verim    237.7 FPS  bağlam belleği     76 MiB  etkinleştirme   38.1 MiB  plan  29.30 MiB
int8_karma     B=8  p50   6.617 ms  p95   9.103 ms  verim   1209.0 FPS  bağlam belleği    498 MiB  etkinleştirme  304.7 MiB  plan 199.92 MiB
               mAP@.5:.95 0.3738  mAP@.5 0.5547  karanlık 0.4023  yağmurlu görüntüler: temiz 0.4109 -> yağmur 0.3198
int8_hassas    B=1  p50   4.527 ms  p95   6.578 ms  verim    220.9 FPS  bağlam belleği     74 MiB  etkinleştirme   38.1 MiB  plan  28.93 MiB
int8_hassas    B=8  p50   6.663 ms  p95   9.021 ms  verim   1200.7 FPS  bağlam belleği    500 MiB  etkinleştirme  304.7 MiB  plan 196.79 MiB
               mAP@.5:.95 0.3765  mAP@.5 0.5553  karanlık 0.4111  yağmurlu görüntüler: temiz 0.4141 -> yağmur 0.3201
int8_genis     B=1  p50   3.872 ms  p95   6.174 ms  verim    258.3 FPS  bağlam belleği     74 MiB  etkinleştirme   38.1 MiB  plan  29.00 MiB
int8_genis     B=8  p50   6.164 ms  p95   9.083 ms  verim   1297.9 FPS  bağlam belleği    466 MiB  etkinleştirme  304.7 MiB  plan 194.92 MiB
               mAP@.5:.95 0.3838  mAP@.5 0.5667  karanlık 0.4234  yağmurlu görüntüler: temiz 0.4252 -> yağmur 0.3280
int8_rastgele  B=8  p50   6.493 ms  p95   9.205 ms  verim   1232.1 FPS  bağlam belleği    498 MiB  etkinleştirme  304.7 MiB  plan 199.92 MiB
               mAP@.5:.95 0.3777  mAP@.5 0.5592  karanlık 0.4150  yağmurlu görüntüler: temiz 0.4132 -> yağmur 0.3100
int8_parlak    B=8  p50   6.930 ms  p95   9.731 ms  verim   1154.5 FPS  bağlam belleği    498 MiB  etkinleştirme  304.7 MiB  plan 199.92 MiB
               mAP@.5:.95 0.3818  mAP@.5 0.5647  karanlık 0.4079  yağmurlu görüntüler: temiz 0.4277 -> yağmur 0.3223
int8_max       B=8  p50   6.604 ms  p95   8.805 ms  verim   1211.5 FPS  bağlam belleği    500 MiB  etkinleştirme  304.7 MiB  plan 199.92 MiB
               mAP@.5:.95 0.3738  mAP@.5 0.5535  karanlık 0.4004  yağmurlu görüntüler: temiz 0.4125 -> yağmur 0.3207
CSV yazıldı: 0019_sonuc.csv

=== O3. NMS süresi (GPU, torchvision batched_nms, FP16 çıktısında, görüntü başına) ===
NMS p50 1.648 ms  p95 2.792 ms  (yaklaşık ham aday sayısı ortalaması 546)
```

#### Bölüm S: plan içi katman dağılımı

```
def teshis():
    """Plan içindeki katmanlar: derlemeden sonra kalan katman sayısı ve Reformat/Cast/nicemleme katmanı sayısı."""
    trt_yukle()
    baslik("S1", "Plan içi katman dağılımı (IEngineInspector, batch 8 planı)")
    for ad in ["fp32", "fp16", "int8_karma", "int8_genis"]:
        rt = trt.Runtime(gunluk())
        eng = rt.deserialize_cuda_engine(Path(plan_yolu(ad, 8)).read_bytes())
        bilgi = json.loads(eng.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
        ad_l = [(l["Name"] if isinstance(l, dict) else str(l)) for l in bilgi["Layers"]]
        kok = collections.Counter()
        for n in ad_l:
            kok["Reformat" if "eformat" in n else "Cast" if "Cast" in n else "Q/DQ" if ("Quantize" in n or "Dequantize" in n) else "diğer"] += 1
        print(f"{ad:11s} motor katmanı {len(ad_l):4d}  {dict(kok)}")
        del eng
```

```
=== S1. Plan içi katman dağılımı (IEngineInspector, batch 8 planı) ===
fp32        motor katmanı  187  {'diğer': 187}
fp16        motor katmanı  195  {'diğer': 193, 'Cast': 2}
int8_karma  motor katmanı  244  {'diğer': 138, 'Cast': 106}
int8_genis  motor katmanı  236  {'diğer': 163, 'Cast': 73}
```

#### Bölüm T: sonuç tablosu

```
=== T1. Sonuç tablosu (RTX 5070 Ti, TensorRT 11.5, batch 1 ve 8; mAP 500 val2017 görüntüsü) ===
model           B   p50 ms   p95 ms      FPS  bellek MiB  plan MiB  mAP@.5:.95  mAP@.5  karanlık  yağmur
fp32            1    3.611    5.317    276.9         40     12.97      0.4281  0.5836    0.4681  0.3592
fp32            8    4.460    9.533   1793.6        290     11.21      0.4281  0.5836    0.4681  0.3592
fp16            1    3.636    5.838    275.0         22      7.11      0.4284  0.5836    0.4696  0.3594
fp16            8    3.682    5.900   2172.6        128      6.40      0.4284  0.5836    0.4696  0.3594
int8_karma      1    4.206    6.271    237.7         76     29.30      0.3738  0.5547    0.4023  0.3198
int8_karma      8    6.617    9.103   1209.0        498    199.92      0.3738  0.5547    0.4023  0.3198
int8_hassas     1    4.527    6.578    220.9         74     28.93      0.3765  0.5553    0.4111  0.3201
int8_hassas     8    6.663    9.021   1200.7        500    196.79      0.3765  0.5553    0.4111  0.3201
int8_genis      1    3.872    6.174    258.3         74     29.00      0.3838  0.5667    0.4234  0.3280
int8_genis      8    6.164    9.083   1297.9        466    194.92      0.3838  0.5667    0.4234  0.3280
int8_rastgele   8    6.493    9.205   1232.1        498    199.92      0.3777  0.5592    0.4150  0.3100
int8_parlak     8    6.930    9.731   1154.5        498    199.92      0.3818  0.5647    0.4079  0.3223
int8_max        8    6.604    8.805   1211.5        500    199.92      0.3738  0.5535    0.4004  0.3207

=== T2. FP32'ye göre kayıp ve hız ===
fp16           mAP@.5:.95  +0.03 puan  mAP@.5  +0.00  karanlık  +0.15  yağmur  +0.02  hızlanma(p50): B=1: 0.99x  B=8: 1.21x
int8_karma     mAP@.5:.95  -5.43 puan  mAP@.5  -2.89  karanlık  -6.58  yağmur  -3.94  hızlanma(p50): B=1: 0.86x  B=8: 0.67x
int8_hassas    mAP@.5:.95  -5.16 puan  mAP@.5  -2.83  karanlık  -5.70  yağmur  -3.91  hızlanma(p50): B=1: 0.80x  B=8: 0.67x
int8_genis     mAP@.5:.95  -4.43 puan  mAP@.5  -1.69  karanlık  -4.47  yağmur  -3.12  hızlanma(p50): B=1: 0.93x  B=8: 0.72x
int8_rastgele  mAP@.5:.95  -5.04 puan  mAP@.5  -2.44  karanlık  -5.31  yağmur  -4.92  hızlanma(p50): B=8: 0.69x
int8_parlak    mAP@.5:.95  -4.63 puan  mAP@.5  -1.89  karanlık  -6.02  yağmur  -3.69  hızlanma(p50): B=8: 0.64x
int8_max       mAP@.5:.95  -5.43 puan  mAP@.5  -3.01  karanlık  -6.77  yağmur  -3.85  hızlanma(p50): B=8: 0.68x
```

```
=== T3. Plan boyutu: öngörü ile ölçü ===
fp32        öngörü (ağırlık x 4 bayt)  10.08 MiB  ölçülen plan  11.21 MiB  fark  +1.13 MiB
fp16        öngörü (ağırlık x 2 bayt)   5.04 MiB  ölçülen plan   6.40 MiB  fark  +1.36 MiB
int8_karma  öngörü (ağırlık x 1 bayt)   2.52 MiB  ölçülen plan 199.92 MiB  fark +197.40 MiB
şekil: 0019_sonuc.png
```

### Sonuç tablosu ve Hız Defteri taslağı

**Donanım ve sürüm satırı.** NVIDIA RTX 5070 Ti (16 GB, canlı uygulamayla paylaşımlı), sürücü 621.14, Windows 11; torch 2.15.0+cu132, TensorRT 11.5.0.63, ModelOpt 0.48.0, ONNX 1.23.2 (opset 20), ONNX Runtime 1.32.0; model `yolo11n.pt` (COCO), girdi 640×640; değerlendirme 500 val2017 görüntüsü; ısınma 30, ölçüm 450 çalıştırma.

![Tablo](gorsel/k8-tab-01.png)

Bellek: plan yüklendikten ve çalıştırma bağlamı oluşturulduktan sonra boş GPU belleğindeki düşüş (`torch.cuda.mem_get_info`); paylaşımlı GPU'da diğer süreçler değeri oynatabilir. "Karanlık": val'in en karanlık 125 görüntüsü. "Yağmur": rastgele 125 görüntünün sentetik yağmurlu hâli; aynı görüntülerin temiz hâli FP32'de 47,2, yağmurlu 35,9.

#### FP32'ye göre fark

![Tablo](gorsel/k8-tab-02.png)

#### Neler söylenebilir, neler söylenemez

- **Söylenebilir:** FP16, bu modelde ve bu veri kümesinde doğruluktan ödün vermedi (+0,03 puan, mAP@0{,}5 aynı) ve plan boyutunu %45 küçülttü (batch 1: 12,97 → 7,11 MiB). Çalıştırma belleği batch 8'de 290 → 128 MiB.
- **Söylenebilir:** INT8, bu kurulumda (ModelOpt PTQ, güçlü tipli TensorRT 11 planı) FP32'den yavaş ve 4,4-5,4 puan daha az doğru.
- **Gözlem, kanıtlanmadı:** INT8 planında 106 Cast katmanı var, FP16 planında 2 (Bölüm S). INT8 hız kaybının nedeni olarak güçlü bir aday; Cast'siz bir INT8 grafı kurup ölçmedim.
- **Gözlem, kanıtlanmadı:** Batch 1'de FP16 ve FP32 aynı süreyi verdi (3,64 ve 3,61 ms). Model küçük olduğundan sınırın hesap olmadığı, çalıştırma başına sabit bir bedel olduğu düşünülür; `nsys` bu makinede yok, doğrulanmadı. Batch 8'de FP16 farkı 1,21 kat; geliştirme koşusunda 1,06 kat çıktı (ölçüm uyarısı): FP16 batch 8 hızlanması 1,06-1,21 arasında bir değerdir.
- **Söylenemez:** kalibrasyon kümesi kompozisyonunun etkisi (Hata 4); gerçek kamera yağmuru ve gece davranışı (veri yok); ince ayarlı projeye ait model davranışı.
- **NMS bedeli:** GPU'da torchvision NMS, görüntü başına p50 1,648 ms (ortalama 546 aday). Batch 1'de FP16 ile toplam 3,636 + 1,648 = 5,284 ms; NMS toplamın %31'i. NMS'i grafa gömmek (Ders 0012'deki `NonMaxSuppression`) veriye bağlı boyut yüzünden TensorRT'de ayrı bir iş; bu derste denenmedi.

#### "Hız Defteri" önce-sonra yazısı: taslak

**Başlık:** YOLO11n'i FP16'ya derledim: doğruluk aynı, bellek yarı; INT8 ise bu sefer kazandırmadı.   **Önce:** FP32 TensorRT planı, batch 1'de p50 3,61 ms, batch 8'de 4,46 ms (1794 FPS); plan 12,97 MiB; mAP@0,5:0,95 42,8.  **Sonra (FP16):** batch 1'de 3,64 ms, batch 8'de 3,68 ms (2173 FPS); plan 7,11 MiB; mAP 42,8. Tek kare gecikmesi değişmedi; batch'te verim arttı; bellek yarıya indi.  **INT8 denemesi:** ModelOpt PTQ, 64 görüntü: mAP 37,4 (−5,4 puan), p50 batch 8'de 6,62 ms (FP32'den yavaş). Duyarlılık analiziyle sekiz grubu FP16'da bırakınca 38,4; hız yine kazanılmadı. Plan içinde 106 Cast var.  **Sonuç:** Bu modelde ve bu GPU'da üretime FP16 gider. INT8 için sıradaki iş: Q/DQ'yu SiLU ile kaynaşacak biçimde yerleştirmek ve gerçek kamera görüntüleriyle kalibre etmek.  **Not:** Paylaşımlı GPU, tek koşu; gecikme farkları %25 altında yorumlanmaz. Yağmur ve gece verisi sentetik/yaklaşık.

### Sık yapılan hatalar

**Hata 1: ModelOpt'ta düğüm adını düzenli ifade olduğunu unutmak.** Belirti: bir evrişimi dışladım, INT8 grafı 191 yerine 33 Q düğümü verdi (geliştirme koşusu). Neden: `nodes_to_exclude` ve `nodes_to_quantize` düzenli ifadedir; `node_conv2d` adı `node_conv2d_1`, `node_conv2d_2`... ile de eşleşir. Duyarlılık analizinde ilk grup tüm modeli nicemledi ve "en hassas" göründü. Çözüm: `"^" + re.escape(ad) + "$"` (kodda `gruplar`).

**Hata 2: TensorRT 11'de BuilderFlag.FP16 / INT8 aramak.** Belirti: `AttributeError`; çıktı U1: `{'FP16': False, 'INT8': False}`. Neden: ağ güçlü tiplidir; duyarlık ONNX grafındaki tiplerden gelir. Çözüm: FP16 için FP16 ağırlıklı grafı (AutoCast), INT8 için Q/DQ'lu grafı ver.

**Hata 3: INT8'in hızlı olacağını varsaymak.** Belirti: INT8 p50 FP32'nin 1,2-1,5 katı (0,86× ve 0,67× hızlanma). Neden: küçük modelde çekirdek süresi kısa; 106 Cast katmanı ve kaynaşmayan Q/DQ bedeli kazancı yer (olası neden; kanıtlanmadı). Çözüm: INT8'i varsayma, ölç; yavaşsa FP16'da kal.

**Hata 4: Kalibrasyon kümesi etkisini tek koşudan "kanıtlanmış" saymak.** Belirti: hipotez "karma küme en iyisi"; sonuç: rastgele 37,8, parlak 38,2, karma 37,4 (karanlık alt kümede rastgele 41,5, karma 40,2). Farklar ≤ 0,8 puan; tek tohum, 500 görüntü, güven aralığı hesaplanmadı. Çözüm: aynı ölçüm birkaç tohumla ve önyükleme (bootstrap) aralığıyla tekrar edilmeden küme sıralaması yazılmaz; burada "etki gözlenmedi" yazılır.

**Hata 5: Plan boyutunu "ağırlık × bayt" ile öngörmek.** Belirti: INT8 için öngörü 2,52 MiB, ölçülen batch 8 planı 199,92 MiB (batch 1: 29,30 MiB; FP32 batch 8: 11,21 MiB). Neden: ayrıştırılmadı; plan, seçilen çekirdeklere özgü ağırlık kopyaları içerebilir. Çözüm: boyutu öngörüyle değil, derlenmiş plan dosyasından raporla.

**Hata 6: Gecikmeyi tek koşudan ve ortalamayla raporlamak.** Belirti: aynı betikte FP32 batch 1 p50 4,535 ve 3,612 ms (%25 fark). Neden: GPU paylaşımlı. Çözüm: p50 ve p95 ver, ısınma at, koşuyu tekrarla, %25 altındaki farkı yorumlama.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Tek sınıf, `N_GT = 2`; skora göre sıralı üç tespit: doğru, yanlış, doğru (tp = [1, 0, 1]). 101 noktalı AP nedir?

a) 0,667

b) 1,000

c) 0,835

d) 0,500

**Soru 2.** Bir aktivasyon tensöründe amax/*σ* = 30. Simetrik INT8 (*s* = amax/127) ile beklenen SQNR yaklaşık kaç dB?

a) 52,9 dB

b) 23,3 dB

c) 29,5 dB

d) 82,4 dB

**Soru 3.** INT8 plan, FP32'den hem daha az doğru hem daha yavaş çıktı (batch 8: 0,67×). Plan içinde 106 Cast katmanı (FP16'da 2). Hangi sonuç ölçüme dayanır?

a) INT8 çekirdekleri FP32'den yavaştır; INT8 hiçbir zaman kullanılmamalı

b) Cast katmanları INT8 yavaşlığının kesin nedenidir

c) Duyarlılık analizi INT8'i FP32'den hızlı yaptı

d) Bu kurulumda INT8 hız kazandırmadı; Cast sayısı güçlü bir aday neden, ama Cast'siz karşılaştırma yapılmadığı için kanıtlanmadı

**Soru 4.** Kalibrasyon: rastgele küme mAP 37,8, parlak 38,2, karma (gündüz/gece/yağmur) 37,4; tek tohum, 500 görüntü. Hangi sonuç doğru?

a) Karma kümenin üstünlüğü bu ölçümle gösterilemez; farklar küçük ve belirsizlik aralığı hesaplanmadı

b) Karma küme kötüdür; parlak küme kullanılmalı

c) Kalibrasyon kümesi hiçbir zaman etkili değildir

d) Karma küme en iyisidir çünkü hedef dağılıma en yakın

**Soru 5.** FP16 planı batch 8'de *t*₅₀ = 3,682 ms. Hangisi doğru?

a) Bir karenin gecikmesi 3,682/8 = 0,460 ms

b) Verim 8000/3,682 = 2172,6 FPS; bir karenin gecikmesi batch bitene kadar 3,682 ms'tir

c) Verim 3,682×8 = 29,5 FPS

d) Verim batch'ten bağımsızdır

### Kendin yap

1. **SQNR öngörüsü.** İki aktivasyon tensörü: amax/*σ* = 8 ve 40. Simetrik INT8 için SQNR nedir? Kodda hangi ölçümle doğrularsın? **Cevap:**  52,868 − 20 log₁₀ 8 = 52,868 − 18,062 = 34,81 dB. 52,868 − 20 log₁₀ 40 = 52,868 − 32,041 = 20,83 dB. Doğrulama: Bölüm E'deki *N*(0, 1) örneğini amax değerini 8*σ* ve 40*σ* olacak biçimde uç değer ekleyerek çalıştır; `d6.sqnr_db` ölçülen değeri verir.
2. **AP.** `N_GT = 4`, tp = [1, 1, 0, 1]. 101 noktalı AP'yi bul. **Cevap:**  Birikimli TP = [1, 2, 2, 3]; kesinlik = [1; 1; 0,6667; 0,75]; yineleme = [0,25; 0,5; 0,5; 0,75]; zarf = [1; 1; 0,75; 0,75]. *r* ≤ 0,25: 26 nokta ×1; `0,25 < r ≤ 0,5`: 25 nokta ×1; `0,5 < r ≤ 0,75`: 25 nokta ×0,75; *r* > 0,75: 25 nokta ×0. AP = (26 + 25 + 18,75)/101 = 0,6906.
3. **Karar.** Gecikme bütçesi: GPU süresi p95 ≤ 6 ms. Bölüm "Sonuç tablosu"ndaki sonuçlarla, bütçeye uyan en yüksek verimli yapılandırma hangisi? **Cevap:**  Bütçeyi sağlayanlar: FP32 batch 1 (5,32), FP16 batch 1 (5,84), FP16 batch 8 (5,90). FP32 batch 8 (9,53) ve tüm INT8'ler (6,0 üstü) dışarıda. En yüksek verim: FP16 batch 8, 2173 FPS. Uyarı: p95 yalnız GPU süresidir; batch'in dolmasını beklemek ve NMS (≈ 1,6 ms) eklenmedi; ölçüm uyarısındaki %25 belirsizlik FP16 B=1 (5,84) ile bütçe arasındaki farkı (%3) aşar.

## Cevaplar

### Konu 1: ONNX dışa aktarma ve hesap grafı

#### Önce hatırla

**Soru 1.** *q* = clip(round(*x*/*s*) + *z*, *q*ₘᵢₙ, *q*ₘₐₓ) ve *x̂* = *s*(*q* − *z*) (ikincisi Jacob ve ark. 2018, denklem 1: *r* = *S*(*q* − *Z*); yuvarlama ve kırpma adımı o makalede numaralı bir denklem değildir). ONNX bu iki adımı `QuantizeLinear` ve `DequantizeLinear` düğümleri olarak taşır. Bu derste düğüm, başlatıcı ve değer bilgisi kavramlarını kurarız; Ders 0013 ve 0015 Q/DQ düğümlerini bu grafta okur.

**Soru 2.** Yakalanan grafik, çekirdek çağrılarını ve bellek adreslerini donmuş olarak kaydeder. Şekil değişirse çekirdek ızgarası ve tampon boyutu da değişir; grafik yeniden yakalanır. ONNX'te de benzer bir ayrım var: *sembolik* (dinamik) boyut ile *sabit* boyut. Bu derste hangi boyutun grafikte sembol, hangisinin sayı olarak kaldığını ölçeriz.

**Soru 3.** Çıktı dağılımı (yumuşak hedef). Dışa aktarma ise tersine, *ağırlıkları ve hesap grafını* birlikte taşır. Dışa aktarılan model, kaynak model ile *aynı fonksiyonu* hesaplamalıdır; bunu damıtmadaki gibi "yaklaşık" değil, sayısal toleransla doğrularız.

#### Kendini sına

**Soru 1: c)** Doğru: sürüm 11 varsayılan `axis = 1` ile (1, 2·3) matrisine düzleştirir; 6 elemanın softmax'ı 1/6. Sürüm 13 varsayılan *axis* = −1 ile 3 elemanlı satırlarda 1/3 verir. Kod: `0.166667` ve `0.333333`. İlk seçenek iki sürümü aynı sanır; ikincisi sırayı ters alır; 1/2 eksen sayısıdır.

**Soru 2: b)** Doğru: iz sürme max = 3 değerini sabit olarak gömer; (1, 2, 5)·3 = (3, 6, 15). Dynamo yolu aynı kodu işlem olarak yakalar ve (5, 10, 25) verir (kod çıktısı). Dışa aktarma hata vermez; asıl tehlike budur.

**Soru 3: d)** Doğru: 14×10⁹/2 147 483 648 ≈ 6,5. Çözüm harici veridir (`save_as_external_data`). FP16 2 bayttır, yarım bayt değil. FP8'e çevirmek doğruluk kararıdır, biçim zorunluluğu değil. Karşılaştırma için ResNet-50: 102 228 128 bayt, sınırın %4,8'i.

**Soru 4: a)** Doğru: koşul |*a* − *b*| ≤ atol + rtol|*b*|; sağ taraf 1,01×10⁻⁴, sol 2×10⁻⁴: sağlanmaz. `atol` her zaman toplanır; yalnızca *b* = 0 için değil. Göreli hata %20 ve `rtol = 10^{-3}` (%0,1) olduğundan ikinci seçenek yanlıştır.

**Soru 5: b)** Doğru: IoU(*A*, *B*) = 1/7 ≈ 0,143 < 0,45, *B* kalır; IoU(*A*, *C*) = 2/4 = 0,5 > 0,45, *C* atılır. Kod: `[0.1428..., 0.5]` ve `tutar: [0, 1]`. [0, 2] IoU'ları ters okur; [0, 1, 2] eşiği uygulamaz.

### Konu 2: ONNX Runtime ve yürütme sağlayıcıları

#### Önce hatırla

**Soru 1.** Düğüm bir operatör çağrısıdır (`op_type`, girdi adları, çıktı adları). Başlatıcı ağırlık gibi sabit tensördür. Değer bilgisi ara tensörün türünü ve şeklini taşır. Dinamik batch, ilk boyutun sayı yerine sembol (`'batch'`) olmasıdır. Bu derste ONNX Runtime bu grafı *yeniden yazar*: düğümleri kaldırır, birleştirir, başka bir sağlayıcıya atar. Girdi ve çıktı adları aynı kalır.

**Soru 2.** *q* = clip(round(*x*/*s*) + *z*, *q*ₘᵢₙ, *q*ₘₐₓ), *x̂* = *s*(*q* − *z*) (Jacob ve ark. 2018, denklem 1: *r* = *S*(*q* − *Z*)). *s* = (*x*ₘₐₓ − *x*ₘᵢₙ)/(*q*ₘₐₓ − *q*ₘᵢₙ). Kalibrasyon, etkinleştirme tensörlerinin [*x*ₘᵢₙ, *x*ₘₐₓ] aralığını örnek veriden seçer (MinMax, entropi, yüzdelik). Bu derste aynı seçimi ONNX Runtime'ın kalibratörü yapar; sonucu elle hesapla doğrularız.

**Soru 3.** PCIe hattından. RTX 5070 Ti'nin GPU belleği 896 GB/s verir (Blackwell white paper, Ders 0001 notu); PCIe bu değerin çok altındadır. Bu yüzden her koşuda girdiyi ana bellekten kopyalamak, çıktıyı geri almak bir maliyettir. `IOBinding` bu maliyeti ölçülebilir ve kaçınılabilir yapar; Bölüm 8'de ölçeriz.

#### Kendini sına

**Soru 1: c)** Doğru: *S* = 1/((1 − 0,9) + 0,9/8) = 1/(0,1 + 0,1125) = 1/0,2125 ≈ 4,7. 8 doğrusal hızlanmadır (*f* = 1); 7,2 *f*'yi payla çarpmaktır (0,9·8); 9 sınırı aşar (*S* ≤ 1/(1 − *f*) = 10, ama *p* = 8 ile 8'i bile geçemez).

**Soru 2: a)** Doğru: *s* = (6 − (−2))/255 = 0,031373; *z* = round(0 − (−2)/*s*) = round(63,75) = 64. *z* = 128 aralık [−4, 4]'e (simetrik uint8) karşılık gelir. 6/127, *z* = 0 simetrik int8'in max |*x*| = 6 için değeridir; [−2, 6] aralığının sol ucunu −6'ya kadar harcar. Payda 255'tir (2⁸ − 1 aralık), 256 değil.

**Soru 3: b)** Doğru: girdi 16·3·224·224·4 = 9 633 792 bayt; 9 633 792/(8×10⁹) = 1,2 ms. 0,15 ms baytı yanlış sayar ya da 10¹⁰ GB/s varsayar; 12 ve 120 ms bir ve iki basamak fazla. Bölüm 8'de batch 32 için ölçülen H2D 2,28 ms'dir (19,27 MB ⇒ 8,5 GB/s): batch 16 tahmini bununla uyumlu.

**Soru 4: d)** Doğru: *M* = 0,04·0,002/0,02 = 0,004. 0,004·2⁷ = 0,512 ∈ [0,5, 1); yani *n* = 7, *M*₀ = 0,512. Diğerlerinde *M*₀ aralığın dışındadır (0,128 ve 0,256 küçük, 1,024 büyük). int32 temsil: round(2³¹·0,512) = 1 099 511 628 ≥ 2³⁰.

**Soru 5: b)** Doğru: Relu(CUDA) → Unique(CPU) kenarı ve Unique(CPU) → Relu(CUDA) kenarı iki sağlayıcı sınırıdır; ilkine `MemcpyToHost`, ikincisine `MemcpyFromHost` girer (Bölüm 7 çıktısı: profilde ikisi de görünür). Aynı sağlayıcıdaki ardışık düğümler arasında kopya yoktur; bu yüzden 3 yanlış. 0 ve 1 sınırı saymaz ya da dönüş kenarını unutur.

### Konu 3: TensorRT motoru: derleme ve katman füzyonu

#### Önce hatırla

**Soru 1.** Dinamik şekilli dışa aktarımda (`dynamo=True`) 122 düğüm çıkar: 53 `Conv`, 49 `Relu`, 16 `Add`, 1 `MaxPool`, 1 `ReduceMean`, 1 `Reshape`, 1 `Gemm`. Dışa aktarıcı çıkarım kipinde BatchNorm'u evrişimin ağırlığına ve sapmasına katlar. Bu derste aynı modeli BatchNorm'u *ayrı bırakan* eski dışa aktarıcıyla da üreteceğiz (179 düğüm) ve katlamayı TensorRT'nin yapıp yapmadığına bakacağız.

**Soru 2.** Sağlayıcı DLL'i `nvinfer_10.dll` ister; kurulu TensorRT 11.5'tir (`nvinfer_11.dll`). ORT sessizce CUDA sağlayıcısına düştü. Ders 0013'te TensorRT Python API'siyle derlenen ResNet-50 motoru 52,0 sn sürdü, aynı planı diskten yüklemek 0,09 sn. Bu derste o derleme adımını açar, her parçasını ayrı ayrı inceleriz.

**Soru 3.** İşlem başına bayt başına yapılan FLOP (*I*) çok küçüktür; *P* = min(*P*ₜₑₚₑ, *I*·*B*) ile başarım *I*·*B* tarafında kalır. Süre, taşınan bayt bölü bant genişliğidir: *t* ≈ bayt/*B*. RTX 5070 Ti için *B* = 896 GB/s (Ders 0001). Füzyonun kazancı tam olarak bu: ara tensörün belleğe yazılıp geri okunmasını kaldırmak.

#### Kendini sına

**Soru 1: a)** Doğru: *z* = 2·1 − 1·2 + 2 = 2; *s* = 1,5/√4 = 0,75; *y* = 0,75 (2 − 1) + 0,2 = 0,95. Katlanmış: *w*′ = (1,5, −0,75), *b*′ = 0,2 + 0,75 (2 − 1) = 0,95; *y*′ = 1,5 − 1,5 + 0,95 = 0,95. 2,45 dersteki *x* = (3, 4) girdisinin sonucudur; 0,2 *β*'dır (ölçekli terim unutulmuş, yalnız kayma kalmış); 1,7 ortalamayı çıkarmayı unutmaktır: *s* *z* + *β* = 0,75·2 + 0,2 (doğrusu *s* (*z* − *μ*) + *β*).

**Soru 2: a)** Doğru: Bölüm 4 çıktısına göre `BuilderFlag` içinde `FP16` yok ve ağ güçlü tipli (`flags=1`); tür modelden gelir. Bu derste FP16 ONNX'ten derlenen plan 49,2 MiB oldu (FP32: 97,7 MiB). İkinci seçenek eski sürüm örneğidir; üçüncü ve dördüncü API'de yoktur.

**Soru 3: a)** Doğru: |*t*| = 8·256·56·56·4 = 25 690 112 bayt; yaz + oku 2|*t*| = 51 380 224 bayt; 51 380 224/(896×10⁹) = 5,73×10⁻⁵ s = 0,057 ms. 0,029 ms yalnız okumayı (ya da yalnız yazmayı) sayar; 0,46 ve 5,7 ms bir ve iki basamak büyüktür (birim hatası).

**Soru 4: a)** Doğru: TensorRT belgesi (Engine Compatibility, "Compatibility Checks"): planlar TensorRT sürümünü ve hesap yeteneğini kaydeder ve uyuşmazlıkta yükleme başarısız olur; donanım uyumluluğu yalnız ilgili düzey açıkça seçilirse gevşer (ve daha yavaş olabilir). Bu makinede ikinci GPU olmadığından bu davranış denenmedi, belgeden aktarılıyor. Sessiz yeniden derleme TensorRT'de yoktur.

**Soru 5: a)** Doğru: 32/(10, 84×10⁻³) = 2953. Art arda kuyruğa atılan koşuda ölçülen değer 2856 bu değere yakındır. 2571 uçtan uca gecikmeden hesaplanır: tek isteğin bekleme süresine dayanır, kopya bedelini dahil eder ve kararlı durum verimini küçümser. 10, 84 ms'nin sayısal değeri bir süredir, hız değil. Sonuncu seçenek *B* yerine 100 kullanır.

### Konu 4: TensorRT'de hassasiyet ve INT8/FP8 kalibrasyonu

#### Önce hatırla

**Soru 1.** *s* = *a*ₘₐₓ/127, *q* = clip(round(*x*/*s*), −127, 127), *x̂* = *s* *q* (sıfır noktası *z* = 0). Burada *s* = 1,9/127 = 0,014961; 0,27/*s* = 18,05, yani *q* = 18 ve *x̂* = 0,26929. Hata 7,1×10⁻⁴ olur; adımın yarısından (*s*/2 = 0,0075) küçüktür.

**Soru 2.** Max'te *s* = *a*ₘₐₓ/127; tek bir büyük değer *s*'yi büyütür, iç değerler az sayıda düzey kullanır (yuvarlama hatası ≈ *s*²/12). Entropi kalibrasyonu eşik `T < a_(max)` seçer: *T*'nin üstündeki kuyruk *T*'ye kırpılır, karşılığında iç değerlerin çözünürlüğü artar. Bu derste aynı ayrımı gerçek ResNet-50 aktivasyonlarında ölçeceksin.

**Soru 3.** `BuilderFlag` içinde `FP16` ve `INT8` yoktur; ağ güçlü tiplidir (`flags=1`) ve tür modelden gelir: FP16 ONNX verirsin. INT8 için de aynı ilke geçerlidir. Türü grafın kendisi belirler; bu derste INT8'in "bayrağı" ONNX grafındaki Q/DQ düğümleridir.

#### Kendini sına

**Soru 1: a)** Doğru: `M = s_x s_w/s_y = 0,008`; `q_y = round(10675·0,008) = round(85,4) = 85`. 0,85 geri nicemlenmiş değerdir (85·0,01); 107 ve 10675 çarpanı uygulamamak ya da kırpmamaktır (INT8 sınırı 127).

**Soru 2: a)** Doğru: Bölüm U1'de `INT8` bayrağı, `IInt8Calibrator` ve `ILayer.precision` yok; ağ güçlü tipli. TensorRT belgesi bu bayrakların karşılığını Q/DQ düğümleriyle açık nicemleme olarak verir. Son seçenek API'de yoktur.

**Soru 3: a)** Doğru: INT8 ölçeği 3,306/127 = 0,02603. ModelOpt FP8 ölçeğini INT8 ölçeğinden ×448/127 ile üretir: 0,02603·3,528 = 0,09183 (Bölüm U6'da ölçülen 12,44 oranı bunun sonucudur). *a*ₘₐₓ/448 = 0,00738 kuramsal kuraldır, ModelOpt'un ürettiği değer değildir. Son seçenek FP8'in ölçeğini INT8'inkiyle aynı sanır; ölçülen oran 12,44 bunu çürütür.

**Soru 4: a)** Doğru: net fark −3 görüntü (≈ −0,08 puan), standart hata 0,68 puandır; ama −56 ve +53 değişim büyük ve birbirini götürür. İkinci seçenek uyumu doğruluk sanar (değişen tahminlerin bir kısmı yanlıştan doğruya gitti). Üçüncüsü net sayıya bakar. Dördüncüsü işareti ters yorumlar: − FP32'nin doğru, motorun yanlış bildiği görüntülerdir.

**Soru 5: a)** Doğru: Δ değerleri 8,95, 3,72, 3,01 dB'dir (başa yakın bloklar büyük); K2'de FP16'nın stem SQNR'si 64,4 dB iken INT8'in 34,8 dB'dir; stem kaybı Δ listesinde yoktur. Son blokların düşüşü 1 dB civarındadır. 34,8 dB FP16'nın 64,4 dB'sinin çok altındadır, "yüksek" değildir.

### Konu 5: TensorRT eklentisi yazmak

#### Önce hatırla

**Soru 1.** Ayrıştırıcı hata verir ve ağ kurulmaz. Ders 0014'te bunu bilerek bozduğun bir düğümle gördün: hata iletisi düğümü söyler, plan çıkmaz. Bu derste aynı durum, kayıtlı olmayan bir özel operatör için de yaşanacak (Bölüm G1).

**Soru 2.** *T*ₐₗₜ = bayt/*B* (okunan artı yazılan bayt, bant genişliği *B*). RTX 5070 Ti için *B* = 896 GB/s. Elementwise ve indirgeme çekirdekleri bu sınıra yaklaşır; hesap yoğun değildir (roofline: *P* = min(*P*ₜₑₚₑ, *I*·*B*)).

**Soru 3.** Akış, sırayla çalışan işler kuyruğudur. TensorRT `execute_async_v3` ile verdiğin akışa iş koyar; eklentinin çekirdeği başka bir akışa giderse TensorRT'nin öncesi ve sonrasındaki işlerle sıralanmaz ve sonuç yarış durumuna düşer. Bu derste eklentiye gelen `stream` tutamacı CuPy'ye `ExternalStream` ile verilir.

#### Kendini sına

**Soru 1: a)** Doğru: *N* = 8400, *W* = 8400·3·4 = 100 800. Kaydırmalar (0, 6400, 8000); 8100 ≥ 8000 olduğundan seviye 2 (adım 32). 33 600 yalnız *N*·4'tür; 25 200 başka bir çözünürlüğün (girdi 320, *N* = 2100) sayısıdır.

**Soru 2: a)** Doğru: Y1. Plan eklenti adı, sürüm, alan adı ve alanları saklar; kod saklamaz (G4). Creator aranması bağlam kurulurken olur. Üçüncü seçenek yanlıştır: çalıştırmaya hiç ulaşılmadı; dördüncü G4'e aykırıdır.

**Soru 3: a)** Doğru: Bölüm 3 türetmesi. İkinci seçenek türevin işaretini ters alır; üçüncüsü softmax'ı anlatır (sigmoid toplamı 1 yapmaz); dördüncüsü yanlıştır: G3'te skor farkı 0 ölçüldü, bu hesap yaklaşık değil tam eşdeğerdir.

**Soru 4: a)** Doğru: 0,154/0,057 = 2,70; 0,057 − 0,037 = 0,020 ms. 1,4 kat batch 1'in oranıdır (0,062/0,043). Eklentinin içindeki çekirdek aynı çekirdektir; eklenti ek yük getirir, hızlandırmaz. Son seçenek farkı yanlış okur: eklentinin rakibi standart motordur (0,154 ms).

**Soru 5: a)** Doğru: G2 ve G5. İkinci seçenek G4'e aykırıdır (iki plana da kod girmedi). İki motor da batch 1, 4 ve 8'de çalıştı (G3). Sayısal fark ikisinde de 0'dır.

### Konu 6: OpenVINO ve NNCF

#### Önce hatırla

**Soru 1.** *q* = clip(round(*x*/*s*) + *z*, *q*ₘᵢₙ, *q*ₘₐₓ) ve *x̂* = *s* (*q* − *z*) (Jacob ve ark., Denk. 1). Simetrik nicemlemede *z* = 0. Bu derste NNCF'in ağırlıklar için simetrik, `MIXED` önayarında etkinleştirmeler için asimetrik şemayı seçtiğini kaynak koddan okursun.

**Soru 2.** Kalibrasyon kümesi etkinleştirme aralıklarını (*s* ve *z*) belirler. Gerçek dağılımı temsil etmezse aralıklar yanlış çıkar. Bu derste kalibrasyon COCO128'den, doğrulama COCO val2017'den gelir; iki küme ayrıdır.

**Soru 3.** Çalışma zamanı grafı kendi operatörlerine çevirir ve kaynaştırır (TensorRT'de plan; ONNX Runtime'da yürütme sağlayıcısı). OpenVINO'da karşılığı IR'dir ve cihaza özgü derleme `compile_model` ile yapılır. Bu derste ONNX düğümü 355, OpenVINO grafı 552 düğüm çıkar; fark sabitlerden gelir (H2).

#### Kendini sına

**Soru 1: b)** Doğru: ikinci seçenek (Hata 4). İlk seçenek yanlış: IR NCHW'yi destekler, model orijinalde NCHW'ydi. Üçüncü: tersine, dönüşüm adımı u8'i f32'ye çevirir. Dördüncü: dosya diskte değişmedi; değişen bellekteki nesnedir.

**Soru 2: c)** Doğru: üçüncü (H6). mAP bu yüzden çok değişmedi (0,4359 ve 0,4353), ama sayısal olarak bf16 farklıdır. Birinci ve ikinci seçenek ölçümle çelişir: f32 ipucunda fark 8,9×10⁻³ (SQNR 124,1 dB). Dördüncü seçenek mantıksızdır: ipucu çıkarım hassasiyetini seçer, ağırlık türünü değil.

**Soru 3: a)** Doğru: 4/0,0331 = 120,8 (çıktıda 120,7, yuvarlama farkı). İkinci seçenek: yasa kararlı sistemlerde ortalamalar için geçerlidir; sorun *W*'nin tanımındadır. Üçüncü ve dördüncü seçenek *N*/*W*'yi yanlış hesaplar.

**Soru 4: d)** Doğru: *M* = 0,003242; *M*·2⁸ = 0,830 ∈ [0,5; 1). *M*₀ bu aralıkta olmalı (Denk. 6): ilk seçenekte 0,21, ikincide 0,0032 aralık dışı; üçüncüde 3,32 > 1.

**Soru 5: b)** Doğru: ikinci (D3, N). Birinci seçenek D3'e aykırı: `0,4066 < 0,4333`. Üçüncü: A düşüşü 0,066. Dördüncü: B (yalnız `MIXED`) 0,3892 iken `ignored_scope` eklemek 0,4333 verdi.

### Konu 7: torch.export, AOTInductor ve ExecuTorch

#### Önce hatırla

**Soru 1.** `torch.compile` Python kodunu izler; izleyemediği yerde grafı keser, o parçayı Python'da çalıştırır ve sonrasını yeni graf olarak derler. Sonuç: hâlâ Python süreci gerekir, ilk çağrıda derleme süresi ödenir. Bu derste `torch.export` kırılma yerine hata verir; elinde ya tam graf vardır ya hata.

**Soru 2.** Girdinin 0. ekseni "dinamik eksen" diye adlandırılmıştı. `torch.export`'ta karşılığı `Dim("batch", min=1, max=64)`: ad ve aralık birlikte bildirilir ve derleyici bu aralığı kanıtlamaya çalışır (Bölüm 2).

**Soru 3.** Kalibrasyon etkinleştirme aralıklarını (*s* ve *z*) belirler. Dağılım yanlışsa aralıklar yanlıştır. Bu derste kalibrasyon rastgele girdidir; bu yüzden INT8 sonuçlarını doğruluk değil sayısal sadakat olarak okursun (Hata 6).

#### Kendini sına

**Soru 1: b)** Doğru: ikinci seçenek (Hata 1). Birinci: 0 boyutu da özel davranır, çözüm değil. Üçüncü: `cond` veriye bağlı dallar içindir, şekil sembolü için değil. Dördüncü: kip, boyut özelleşmesiyle ilgisizdir. Çıktıda batch 2 örneğiyle yakalanan program batch 1, 2, 8 ve 64'te çalıştı.

**Soru 2: d)** Doğru: dördüncü (Matematik 3). Birinci yanlış: *B* = 1, 2, 3, 4 aralıkta. İkinci: şekil koşulu veriye bağlı değildir, simgesel şeklin işlevidir; önerilen düzeltme `Dim("b", min=5, max=64)`'tür. Üçüncü: 64 hata iletisinde sorun değildir (`L['x'].size()[0] <= 64` korumanın parçası).

**Soru 3: a)** Doğru: birinci (Matematik 4; Elle örnek Adım 2). Toplam −2,5 ≤ 0, cos dalı: cos(−1) = 0,5403, cos(−2) = −0,4161, cos(0,5) = 0,8776. İkinci yanlış dal ve sayıdır. Üçüncü: negatif toplamla sorun yoktur (iki girdi de çalıştı). Dördüncü: `cond` yalnız seçilen dalı çalıştırır.

**Soru 4: c)** Doğru: üçüncü (Hata 5). 113,97/9,32 = 12,2. Birinci yanlış: p95 bile 126,05 ve 11,12 ms ile ayrı. İkinci: boyut neredeyse aynı (9,77 ve 9,73 MiB). Dördüncü: oran tersine çevrilmiş.

**Soru 5: b)** Doğru: ikinci (Elle örnek Adım 4). 52 + 2 = 54. Ağırlıklar `4N_w`'den `N_w + 4C`'ye iner; kalan 19 temsilci dışı düğüm ve üstbilgi 2737440 baytı tahminin (2589352) üstüne çıkarır. Birinci yanlış: 34 BN katmanı vardı ve 54 değil; ağırlıklar nicemlendi. Üçüncü: budama yapılmadı. Dördüncü: boyut ağırlık sayısından gelir.

### Konu 8: Proje: YOLO'yu TensorRT ile FP16 ve INT8 derlemek

#### Önce hatırla

**Soru 1.** Yok. TensorRT 11'de ağ güçlü tiplidir; duyarlık ONNX grafındaki tiplerden gelir. INT8 için grafta `QuantizeLinear` ve `DequantizeLinear` (Q/DQ) düğümleri olur; bunları NVIDIA Model Optimizer (ModelOpt) ekler. Bu derste de aynı yol: ModelOpt PTQ, sonra Python API ile derleme.

**Soru 2.** Max: kalibrasyon verisinde görülen en büyük mutlak değer eşik olur, hiçbir değer kırpılmaz ama çözünürlük düşer. Entropi: gerçek ve nicemlenmiş dağılım arasındaki KL sapmasını en aza indiren eşik seçilir; uç değerler kırpılır, iç değerlerin çözünürlüğü artar (Wu ve ark. 2020, Bölüm 3.4).

**Soru 3.** Detect başlığı çapaları şekil değişmedikçe önbelleğe alır; bu karşılaştırma batch'i sabitler. `dynamic = True` her çağrıda çapaları yeniden kurar. NMS veriye bağlı çıktı boyutu verdiği için grafın dışında (torchvision) bırakıldı; bu derste de öyle.

#### Kendini sına

**Soru 1: c)** Doğru: üçüncü. Kesinlik [1; 0,5; 0,6667], yineleme [0,5; 0,5; 1], zarf [1; 0,6667; 0,6667]. *r* ≤ 0,5 için 51 nokta ×1; *r* > 0,5 için 50 nokta ×0,6667. AP = (51 + 33,33)/101 = 0,835. Birinci: zarfı yok sayıp son kesinliği almak. İkinci: yanlış pozitifi saymamak. Dördüncü: yinelemeyi AP sanmak.

**Soru 2: b)** Doğru: ikinci. 52,868 − 20 log₁₀ 30 = 52,868 − 29,542 = 23,33 dB (Matematik 3; kodda oran 19,98 için formül ve ölçüm 26,86 dB). Birinci: uç değer terimini unutmak. Üçüncü: yalnız 20 log₁₀ 30. Dördüncü: terimi toplamak.

**Soru 3: d)** Doğru: dördüncü (Hata 3). Birinci: genel bir yargı; ölçüm yalnız bu model, bu GPU ve bu Q/DQ yerleşimi için. İkinci: kanıtlanmadı. Üçüncü: hassas-8 batch 8'de 0,72× çıktı; hâlâ yavaş.

**Soru 4: a)** Doğru: birinci (Hata 4). Fark en çok 0,8 puan. İkinci ve üçüncü de tek koşudan kesin yargıdır. Dördüncü: hipotez, ölçüm onu desteklemedi. Ders 0007'de kalibrasyon verisinin önemi başka bir modelde ve başka bir kayıpla gösterilmişti; bu ölçüm onu çürütmez.

**Soru 5: b)** Doğru: ikinci (Matematik 1). Birinci: 0,460 ms görüntü başına *amortize* süredir; kare sonucu batch bitmeden çıkmaz. Üçüncü: çarpma yanlış yönde. Dördüncü: batch 1'de verim 275,0 FPS, batch 8'de 2172,6 FPS.

## Ders özeti

- Bir ONNX modeli ModelProto, GraphProto, düğüm, başlatıcı ve değer bilgisinden oluşur. Dışa aktarmanın doğruluğu PyTorch işlevine sayısal yakınlıkla ölçülür; mutlak ve göreli tolerans birlikte kullanılır.
- ONNX Runtime'da oturum kurulur, ısıtılır, sonra kararlı koşulur. Üç grafik eniyileme düzeyi düğüm sayısını değiştirir; sağlayıcı bölümlemesi ve CPU'ya düşme profil günlüğünden okunur.
- Katlanmış evrişim için w' = s·w ve b' = β + s·(b − μ); sonuç BatchNorm'lu zincirle aynı değeri verir, fark yalnız kayan noktalı yuvarlamadır. 122 (ya da 179) ONNX düğümü 58 motor katmanına iner.
- TensorRT 11'de nicemleme açıktır: kararı modeldeki Q/DQ düğümleri verir. Uç değer büyükse (amax/σ yüksek) tüm tensörün hatası artar; her ×10 oran 20 dB kaybettirir.
- Anchor-free çözmede 80 sigmoid yerine tek sigmoid hesaplanır: çekirdek logitler üzerinde bir geçişte (m, k) bulur, sonra σ(m) yazar. Eklenti IPluginV3 ile ya da tensorrt.plugin ile yazılır.
- OpenVINO modeli IR (.xml ve .bin) olarak çalıştırır; nncf.quantize ile PTQ yapılır. LATENCY ve THROUGHPUT modları Little yasasıyla açıklanır.
- torch.export ExportedProgram yakalar; AOTInductor .pt2, ExecuTorch .pte üretir. Hangi yolun ne zaman seçileceği tabloyla verilir.
- Plan, FP32, FP16 ve INT8 için ölçülür; mAP ve yüzdelik gecikme elle hesaplanıp pycocotools ile doğrulanır. Sonuç "hız yok, doğruluk kaybı var" biçiminde nedenleriyle raporlanır.

## Gezinme

- Önceki ders: Derin Öğrenme 8.2 — Model sıkıştırma (yakında)
- Sonraki ders: Derin Öğrenme 8.4 — Toplu çıkarım ve model sunumu (yakında)
- Aşama dizini: [Derin Öğrenme 8 — Üretim, hız ve ML sistemleri: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-8/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [ONNX belgesi — ONNX Concepts](https://onnx.ai/onnx/intro/concepts.html) — Konu 1: ve [ONNX operatör sayfaları](https://onnx.ai/onnx/operators/): `ModelProto`, `GraphProto`, başlatıcı, opset ve operatör şemaları (`Softmax`, `NonMaxSuppression`, `Gemm`). Sürüm numaraları ve `since_version` kümeleri bu makinede onnx 1.23.2 paketinden okundu. Belgenin gövdesi bu derste sayfa olarak okunamadı (sayfa metni yalnız gezinti öğelerini verdi); yapı tanımları paketin kendisinden ve ölçümlerden alındı.

Kaynak 2: [ONNX Runtime belgesi](https://onnxruntime.ai/docs) — Konu 1: : `InferenceSession` ve CPU yürütme sağlayıcısı; Ders 0013'te ayrıntılı. Bu derste yalnız CPU sağlayıcısı (onnxruntime-gpu 1.32.0 paketi içinde) ve ONNX çıktılarının doğrulanması için kullanıldı. Konu 2: : bu derste okunan sayfalar [graph optimizations](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html) (düzeyler, çevrimdışı mod, donanım uyarısı), [execution providers](https://onnxruntime.ai/docs/execution-providers/) (öncelik listesi, `GetCapability`), [IOBinding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html) ve [quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) (QDQ ve QOperator, S8S8 önerisi, dinamik ve statik fark). Sürüm numarası kurulu paketten okundu: onnxruntime-gpu 1.32.0. Belge cümlelerinin her biri bu makinede ayrıca sınanmadı; sınanan ve belgeyle ayrışan nokta QDQ + int8'in yavaş çıkmasıdır (Bölüm 5).

Kaynak 3: [PyTorch belgesi](https://docs.pytorch.org) — Konu 1: : `torch.onnx.export` imzası (`dynamo`, `dynamic_shapes`, `dynamic_axes`, `optimize`, `external_data`) torch 2.15.0+cu132 kurulu paketinin `inspect.signature` çıktısından okundu; dynamo hattının üç adımı (torch.export, ONNX'e çeviri, optimizasyon) hata iletisindeki "step 1/3" anlatımından doğrulandı. Konu 7: . Bu derste anılan arayüzler (`torch.export.export`, `Dim`, `run_decompositions`, `torch.cond`, `aoti_compile_and_package`, `aoti_load_package`, `to_edge`, `to_edge_transform_and_lower`, `XnnpackPartitioner`, `prepare_pt2e`, `convert_pt2e`) kurulu paketlerden (torch 2.15.0, executorch 1.6.0, torchao 0.18.0) çalıştırılarak ve hata iletileri okunarak doğrulandı; belge sayfaları ayrıca okunmadı. ExecuTorch 1.0 tarihi (Ekim 2025) ve Torch-TensorRT anlatımı belge okumasına değil ders müfredatına dayanır.

Kaynak 4: [ONNX belgesi](https://onnx.ai) — Konu 2: : `QuantizeLinear`, `DequantizeLinear`, `QLinearMatMul` operatörleri; yuvarlama kuralı ve çıktı türleri bu makinede onnx 1.23.2 ve ONNX Runtime ile çalıştırılarak doğrulandı (Bölüm 2 ve 10). Konu 3: : `BatchNormalization` operatörü (çıkarım kipi formülü, Bölüm 1); türetme ve katlama FP64'te kodla doğrulandı (Bölüm 2). Konu 8: : opset ve `QuantizeLinear`/`DequantizeLinear` işleçleri.

Kaynak 5:  — Konu 2: Jacob ve ark., Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference, 2018 (`1712.05877`): §2.1 denklem (1), §2.2 denklem (2)-(6), tamsayı çarpım ve *M* = *S*₁*S*₂/*S*₃; bias'ın int32 olması §2.4 (metin `kaynaklar/metin/` altında).

Kaynak 6:  — Konu 2: Krishnamoorthi, Quantizing deep convolutional networks for efficient inference: A whitepaper, 2018 (`1806.08342`): ağırlıkta kanal başına, etkinleştirmede katman başına nicemleme önerisi.

Kaynak 7: [TensorRT Developer Guide ve Python API](https://docs.nvidia.com/deeplearning/tensorrt/) — Konu 2: : bu derste yalnız `Builder`, `OnnxParser`, `build_serialized_network`, `Runtime`, `execute_async_v3` çağrıları kullanıldı; sürüm (11.5.0.63) ve `STRONGLY_TYPED` bayrağı paketten okundu. Belge gövdesi bu derste okunmadı; ayrıntı Ders 0014'tedir. Konu 3: : bu derste okunan sayfalar [Engine Compatibility](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html) (planın sürüme ve aygıta bağlılığı, uyumluluk düzeyleri, "Compatibility Checks"), [Precision Control](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/precision-control.html) (11.0'dan beri yalnız güçlü tipli ağlar; `TF32` bayrağı) ve [Advanced Topics](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/advanced.html) (yalnız dizin sayfası olarak görüldü). Sürüm (11.5.0.63), `BuilderFlag` üyeleri, `STRONGLY_TYPED` bayrağı, çalışma alanı varsayılanı ve hata kodları paketten ve çalıştırmadan okundu. Zamanlama önbelleği ve `trtexec` seçenekleri için belge gövdesi bu derste okunmadı; `trtexec` komutu yalnız karşılık olarak yazıldı, çalıştırılmadı. Konu 4: : bu derste okunan sayfalar [Explicit Quantization](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/quantized-types-explicit-quantization.html) ("Q/DQ Layer-Placement Recommendations": ağırlıklı işlemlerin girdileri, artık girdisi, ağırlıklı işlem çıktısı; ağırlıklar kanal başına, etkinleştirmeler tensör başına; FP8 için opset 19) ve [Removed Python APIs and Replacements](https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-10x-to-11x-python-api-reference.html) (`BuilderFlag.INT8`, `BuilderFlag.FP8`, `IInt8Calibrator`, `ILayer.precision` yerine Q/DQ ve güçlü tipleme). Bu derste sürüm ve API varlığı kurulu paketten (TensorRT 11.5.0.63) `hasattr` ile doğrulandı (Bölüm U1). Konu 5: : bu derste okunan sayfa [Extending TensorRT with Custom Layers](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/extending-custom-layers.html) (eklenti gerekçesi; standart eklentilerde `initLibNvInferPlugins` ve kayıt; C++ `IPluginV3`; Python eklentileri TensorRT 10.6'dan beri; "Advanced Plugin Topics" ve "Plugin API Description" alt sayfaları anılır, bu derste okunmadı). Arayüz üyeleri, `tensorrt.plugin` işlevleri ve kayıt defteri içeriği kurulu pakette (TensorRT 11.5.0.63) `dir()` ve kaynak okumasıyla doğrulandı (Bölüm K1, K2). Konu 8: . Anılan arayüzler: `Builder`, `OnnxParser`, optimizasyon profili, zamanlama önbelleği, `IEngineInspector`; ModelOpt `quantize` (`nodes_to_quantize`, `nodes_to_exclude`, `calibration_method`) ve AutoCast. Sürüm numaraları kurulu paketlerden okundu; arayüz adları kurulu paketin `inspect.signature` çıktısından alındı.

Kaynak 8:  — Konu 4: Polygraphy 0.53.6 (`polygraphy run`, `--onnx-outputs`, `--trt-outputs`, `--save-outputs`) ve TensorRT Model Optimizer 0.48.0 (`modelopt.onnx.quantization.quantize`, `modelopt.onnx.autocast`): kurulu paketlerin imzaları ve belge dizgileri okundu; FP8 ölçek dönüşümü paketin `modelopt/onnx/quantization/fp8.py` dosyasındaki `int8_to_fp8` işlevinden okundu (Bölüm U6).

Kaynak 9:  — Konu 4: Jacob ve ark., [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877) (1712.05877): denklem (1) afin nicemleme; §2.2 denklem (4)-(5) tamsayı matris çarpımı ve *M* = *S*₁*S*₂/*S*₃.

Kaynak 10:  — Konu 4: Wu ve ark., [Integer Quantization for Deep Learning Inference](https://arxiv.org/abs/2004.09602) (2004.09602): §3.4 kalibrasyon (max, entropi, yüzdelik); §4.1 ağırlıklar için kanal başına max; Tablo 5; §5.1 kısmi nicemleme ve tek tek duyarlık analizi.

Kaynak 11:  — Konu 4: Micikevicius ve ark., [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) (2209.05433): Tablo 1, E4M3 en büyük değer 448 = 1,75·2⁸.

Kaynak 12:  — Konu 5: RTX 5070 Ti bant genişliği (896 GB/s): Ders 0001'in kaynak notu (Blackwell whitepaper Tablo 5 ve sürücü sorgusu).

Kaynak 13: [OpenVINO ve NNCF belgeleri](https://docs.openvino.ai) — Konu 6: . Bu derste anılan arayüzler (`Core`, `compile_model`, `PrePostProcessor`, `AsyncInferQueue`, `nncf.quantize`, `quantize_with_accuracy_control`) ve ön ayar tanımları kurulu paketlerden (OpenVINO 2026.5, NNCF 3.4.0) `inspect` ve kaynak okumasıyla doğrulandı; belge sayfaları ayrıca okunmadı.

Kaynak 14:  — Konu 6: Jacob ve ark. 2018, [1712.05877](https://arxiv.org/abs/1712.05877): Denk. 1-8 (afin nicemleme, tamsayı çarpımı, sabit nokta çarpanı, sıfır noktası açılımı).

Kaynak 15:  — Konu 6: TensorRT Developer Guide ve Python API ([belge](https://docs.nvidia.com/deeplearning/tensorrt/)): karşılaştırma için kurulu `tensorrt` 11.5.0.63 paketi.

Kaynak 16: [Wu ve ark. 2020, Integer Quantization for Deep Learning Inference](https://arxiv.org/abs/2004.09602) — Konu 8: (2004.09602): Bölüm 3.4 (max, entropi, yüzdelik kalibrasyon), Bölüm 5.1 (bir-bir duyarlılık analizi ve kısmi nicemleme).

Kaynak 17: [Jacob ve ark. 2018](https://arxiv.org/abs/1712.05877) — Konu 8: (1712.05877): Bölüm 2.1, Denklem (1), afin nicemleme.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
