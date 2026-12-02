# Derin Öğrenme 4.1 — Görüntü oluşumu ve kamera modeli: kamera modeli, bozulma, sensör ve renk

Derin Öğrenme Türkçe · Aşama 4 · Ders 4.1 · Okuma süresi: yaklaşık 235 dk

**Bu dersin sonunda:**

- Perspektif izdüşümü benzer üçgenlerden türetir, *K*'nin her elemanını ve görüş alanı formülünü açıklar, kamera merkezinin −*R*ᵀ*t* olduğunu ve Rodrigues formülünü kâğıtta ispatlarsın; tavana monteli bir IP kameranın *R*, *t* değerlerini yükseklik ve eğimden yazarsın.
- Brown-Conrady modelini OpenCV katsayı sırasıyla yazar, balıkgözü modelini kurar, bozulmanın tersini yinelemeyle çözer, bozulma giderme haritasını bir kez kurup her karede yalnız `remap` çağırırsın.
- Bir pikselin fotondan 8 bitlik sRGB değerine giden yolunu yazar, atış ve kuantalama gürültüsünün varyansını türetir, kara seviye çıkarma, demozaik, beyaz dengesi, CCM ve sRGB gamasını NumPy ile kodlarsın.
- RGB'den XYZ, Lab, HSV ve YCbCr'ye giden dönüşümleri türetir, NV12 ve I420 tamponunu BGR'ye çevirir, BT.601/BT.709 ve tam/sınırlı aralık karışıklığını sayıyla tanır, JPEG ve H.264 artefaktlarının modele etkisini ölçersin.
- Her konunun NumPy kodunu çalıştırır, çıktısını OpenCV sonucuyla karşılaştırırsın.

## Bu derste

- Konu 1: Delikli kamera, iç ve dış parametreler
- Konu 2: Lens bozulması modelleri
- Konu 3: Sensör ve ISP hattı
- Konu 4: Renk uzayları ve video kare biçimleri

## Konu 1: Delikli kamera, iç ve dış parametreler

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Aşama 1, Ders 0002](../../asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html)): *Q*ᵀ*Q* = *I* olan bir matris vektörün uzunluğunu değiştirir mi?

**Soru 2.** Soru 2 ([Aşama 1, Ders 0002](../../asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html)): 3×4 bir *A* matrisinin rütbesi 3 ise *Ax* = 0 denkleminin sıfırdan farklı çözümü nasıl bulunur?

**Soru 3.** Soru 3 (doğrusal cebir): det(*AB*), det(*A*ᵀ) ve det(−*A*) (*A* 3×3) neye eşittir?

### Neden gerekli

Bir kamera üç boyutlu dünyayı iki boyutlu bir piksel ızgarasına basar. Görüntüdeki her ölçüm bu basma işleminden geçmiştir. Şu sorular hep aynı modele dayanır:

- Tavandaki IP kameranın görüntüsünde bir kişinin ayağı hangi piksele düşer? Ters yönde: bir piksel zeminde hangi noktaya karşılık gelir?
- Kamera 2,8 mm lensle kaç derecelik alan görür? Bir kapıyı görmek için lens nasıl seçilir?
- İki kameradan derinlik nasıl çıkar (stereo)? Bir video dizisinden 3B harita nasıl kurulur (SfM)?

Hepsinin ortak dili delikli kamera modelidir (pinhole camera model). Model iki parçadan oluşur. **Dış parametreler** (extrinsics) kameranın dünyadaki yerini ve yönünü verir: *R*, *t*. **İç parametreler** (intrinsics) kameranın kendi geometrisini verir: *K*. İkisi birlikte izdüşüm matrisini kurar: *P* = *K*[*R*| *t*]. Bu aşamanın sonraki dersleri (lens bozulması, homografi, kalibrasyon, epipolar geometri, stereo, SfM) bu modelin üstüne kurulur.

### Sezgi

Karanlık bir odanın duvarında küçük bir delik aç. Dışarıdaki bir ağacın her noktasından çıkan ışık demetinin yalnız bir ışını delikten geçer. Bu ışın karşı duvara bir noktada çarpar. Sonuç: karşı duvarda ağacın ters dönmüş görüntüsü oluşur. Bu düzeneğin adı karanlık odadır (camera obscura). Delikli kamera modeli bu düzeneğin matematiğidir: her 3B nokta, delikten geçen tek bir doğru boyunca görüntü düzlemine taşınır.

![Karanlık oda: nesne, iğne deliği, ters görüntü ve sanal görüntü düzlemi](gorsel/k1-sek-01.png)

*Şekil 1. Karanlık oda ve delikli kamera. Nesnenin tepesinden çıkan ışın (turuncu) delikten (O) geçer ve deliğin f arkasındaki sensöre ters olarak çarpar. Deliğin f önüne konan sanal düzlem aynı ışını düz bir görüntüde keser. Hesaplar sanal düzlemle yapılır; eksi işaret ortadan kalkar.*

İkinci sezgi ölçekle ilgilidir. Delikten geçen bir ışın üstündeki bütün noktalar aynı piksele düşer. Yakındaki küçük bir nesne ile uzaktaki büyük bir nesne aynı görüntüyü verebilir. Görüntü derinliği unutur. Homojen koordinatlar bu "ölçeğe kadar eşitlik" fikrini cebire taşır: (*x*, *y*, 1) ile (2*x*, 2*y*, 2) aynı noktadır.

![Homojen koordinatlar: orijinden geçen ışın ve w eşittir 1 doğrusu](gorsel/k1-sek-02.png)

*Şekil 2. Bir boyutlu noktanın homojen gösterimi (x, w). Orijinden geçen her ışın (mavi) tek bir noktadır; ışının w = 1 doğrusunu kestiği yer sıradan koordinatı verir. w küçüldükçe kesişim uzaklaşır (yeşil). w = 0 olan ışın (turuncu) w = 1 doğrusuna paraleldir ve onu hiç kesmez: bu bir yöndür, sonsuzdaki noktadır.*

### Matematik: adım adım

Gösterim. Dünya noktası `X_w ∈ ℝ^3`, kamera koordinatındaki aynı nokta `X_c = (X, Y, Z)`. Piksel (*u*, *v*): *u* sütun (sağa), *v* satır (aşağı). Homojen vektörler dalga işaretiyle yazılır: *x̃*. "∼" ölçeğe kadar eşitlik demektir. Kaynak: Szeliski (SZ) §2.1, 2010 taslağı; denklem numaraları SZ'nindir.

#### 1. Karanlık oda ve delikli kamera modeli

Delikli kamera modelinin üç varsayımı vardır:

![Türetme kartı: 1. Karanlık oda ve delikli kamera modeli](gorsel/k1-tur-01.png)

*Türetme kartı: Karanlık oda ve delikli kamera modeli (adımlar numaralı).*

Deliğin boyu bir ödünleşimdir. Büyük delikten bir noktanın birçok ışını geçer; görüntü bulanıklaşır. Çok küçük delik az ışık alır; ayrıca kırınım (diffraction) bulanıklık getirir. Gerçek kamera bu sorunu lensle çözer: lens geniş bir ışık demetini tek bir noktaya toplar. Odaklanmış bir lens, odak düzlemindeki noktalar için delikli kamera gibi davranır. Bu yüzden model lensli kameralarda da kullanılır.

Gerçek sensör deliğin *arkasındadır* ve görüntü terstir (Şekil 1). Hesapta düzlemi deliğin *f* *önüne* koyarız (SZ Şekil 2.9 ve 2.10'daki gibi). Sanal düzlemde görüntü düzdür. Sensör okuması da zaten ters çevrilerek verilir; iki ters çevirme birbirini götürür.

#### 2. Benzer üçgenlerle *x* = *fX*/*Z*

Kamera koordinat sistemi: orijin kamera merkezinde, *z* ekseni optik eksen boyunca ileri, *x* sağa, *y* aşağıya (OpenCV kuralı; SZ Şekil 2.9). Görüntü düzlemi *z* = *f* düzlemidir.

![Türetme kartı: 2. Benzer üçgenlerle x = fX/Z](gorsel/k1-tur-02.png)

*Türetme kartı: Benzer üçgenlerle x = fX/Z (adımlar numaralı).*

Bu, SZ (2.50)'nin *f*'li biçimidir: SZ önce *f* = 1 alır ve *x̄* = (*X*/*Z*, *Y*/*Z*, 1) yazar. *f* = 1 için (*x*, *y*) = (*X*/*Z*, *Y*/*Z*) çiftine **normalleştirilmiş görüntü koordinatı** (normalized image coordinates) denir. Formülün iki sonucu önemlidir:

- **Uzaklıkla küçülme.** Nesne iki kat uzaklaşırsa (*Z* → 2*Z*) görüntüsü yarıya iner.
- **Doğrusal değil.** *Z*'ye bölme vardır. Kartezyen koordinatta izdüşüm bir matris çarpımı değildir. Homojen koordinat bu bölmeyi matrisin dışına, en sona taşır.

> **Sonuç: perspektif izdüşüm.** *x* = *fX*/*Z*, *y* = *fY*/*Z*. Bölme derinlikle yapılır; görüntü boyu uzaklıkla ters orantılıdır.

#### 3. Homojen koordinatlar

**Tanım** (SZ §2.1.1, (2.2)). 2B bir nokta (*x*, *y*), üç bileşenli bir vektörle gösterilir: *x̃* = (*x̃*, *ỹ*, *w̃*). Yalnız ölçekle ayrışan vektörler aynı noktadır:

![Formül: \tilde x \sim \lambda\,\tilde x \quad (\lambda \ne 0).](gorsel/k1-form-01.png)

Bu vektörlerin kümesi ℙ² = ℝ³ ∖ {(0, 0, 0)} (ölçeğe göre denklik sınıfları), yani 2B izdüşümsel uzaydır (projective space). Kartezyen noktaya dönmek için son bileşene bölünür:

![Formül: \tilde x = (\tilde x, \tilde y, \tilde w) = \tilde w\,(x, y, 1) \;\Rightarrow\; (x, y) = \left(\frac{\tilde x}{\tilde w}, \frac{\tilde y}{\tilde w}\right).](gorsel/k1-form-02.png)

**Ölçek belirsizliği.** (3; 6; 1,5) ve (6, 12, 3) aynı noktadır: ikisi de (2, 4) verir (kodun 1. bölümü). Geometrik anlamı: ℝ³'te orijinden geçen bir doğru, ℙ²'de bir noktadır (Şekil 2). Bu doğru, kameranın ışınıdır. Bu yüzden homojen koordinat kameranın doğal dilidir.

**Sonsuzdaki nokta.** *w̃* = 0 olan vektörün Kartezyen karşılığı yoktur: sıfıra bölünemez. SZ bunlara ideal nokta ya da sonsuzdaki nokta (point at infinity) der. Anlamı bir yöndür. Kanıt: `(x_0 + λd_x, y_0 + λd_y)` noktasını homojen yaz ve *λ*'ya böl:

![Formül: (x_0 + \lambda d_x,\; y_0 + \lambda d_y,\; 1) \sim \left(\frac{x_0}{\lambda} + d_x,\; \frac{y_0}{\lambda} + d_y,\; \frac{1}{\lambda}\right) \xrightarrow{\lambda\to\infty} (d_x, d_y, 0).](gorsel/k1-form-03.png)

Yani bir doğru boyunca sonsuza giden nokta, homojen gösterimde (*d*, 0)'a yakınsar. Başlangıç noktası (*x*₀, *y*₀) limitte kaybolur: paralel doğrular aynı sonsuz noktada buluşur. 3B noktalar için aynı kural geçerlidir: *X̃* = (*X*, *Y*, *Z*, *W*) ∈ ℙ³, *W* = 0 ise (*X*, *Y*, *Z*) bir yöndür.

#### 4. İzdüşümün homojen koordinatta doğrusal yazılması

2. bölümün sonucunu homojen yaz. Hedef: (*fX*/*Z*, *fY*/*Z*).

![Türetme kartı: 4. İzdüşümün homojen koordinatta doğrusal yazılması](gorsel/k1-tur-03.png)

*Türetme kartı: İzdüşümün homojen koordinatta doğrusal yazılması (adımlar numaralı).*

Böylece doğrusal olmayan tek işlem (son bileşene bölme) en sona kalır. Bütün zincir (dönme, öteleme, odak, piksel ölçeği) tek bir matrise toplanabilir. SZ (2.51)'in yorumu: izdüşümden sonra noktanın uzaklığı geri alınamaz. 11. bölüm bunu sıfır uzayıyla kesinleştirir.

#### 5. İç parametre matrisi *K*

Sanal düzlemdeki (*x*, *y*) metre ya da milimetre cinsindendir; optik eksen (0, 0)'dadır. Sensör ise piksel verir; piksel (0, 0) sol üst köşededir. Aradaki dönüşümü adım adım kur.

![Türetme kartı: 5. İç parametre matrisi K](gorsel/k1-tur-04.png)

*Türetme kartı: İç parametre matrisi K (adımlar numaralı).*

**Çarpıklık (skew) *s*.** Sensörün iki ekseni tam dik değilse ortaya çıkar. Eksenler arasındaki açı *α* olsun. Dik koordinattaki bir nokta (*x*, *y*), eğik eksenler *e*₁ = (1, 0) ve *e*₂ = (cos *α*, sin *α*) cinsinden *a* *e*₁ + *b* *e*₂ diye yazılır.

![Türetme kartı: 5. İç parametre matrisi K](gorsel/k1-tur-05.png)

*Türetme kartı: İç parametre matrisi K (adımlar numaralı).*

Modern katı hâl sensörlerinde çarpıklık ihmal edilir (SZ §2.1.5, (2.53)'ün altı). **OpenCV notu (bu makinede denendi):** `cv2.projectPoints`, OpenCV 5.1.0'da *K*'nin (0, 1) elemanını kullanmaz. Kodun 7. bölümünde *s* = 50 verince sonuç *s* = 0 ile birebir aynı çıktı (fark 5,83×10⁻¹³ piksel); *s*'li NumPy sonucundan farkı 26,33 piksel oldu. OpenCV'nin modelinde çarpıklık yoktur; bu yüzden *K* dört sayıdır: `f_x, f_y, c_x, c_y`.

***K*'nin tersi** (*s* = 0). *K* üst üçgendir ve köşegeni sıfırdan farklıdır; tersi vardır. *u* = *f*ₓ*x* + *c*ₓ denklemini *x* için çöz: *x* = (*u* − *c*ₓ)/*f*ₓ. Aynı biçimde `y = (v − c_y)/f_y`. Matris olarak:

![Formül: K^{-1} = \begin{pmatrix} 1/f_x & 0 & -c_x/f_x \\ 0 & 1/f_y & -c_y/f_y \\ 0 & 0 & 1 \end{pmatrix}, \qquad K^{-1}\begin{pmatrix} u \\ v \\ 1\end{pmatrix} = \begin{pmatrix} (u - c_x)/f_x \\ (v - c_y)/f_y \\ 1\end{pmatrix}.](gorsel/k1-form-04.png)

Yani *K*⁻¹ pikseli normalleştirilmiş koordinata çevirir. 11. bölümdeki geri izdüşüm bu adımla başlar.

**Piksel merkezi kuralı.** OpenCV'de (0, 0), sol üst *pikselin merkezidir*. Görüntü yatayda [−0,5, *W* − 0,5] aralığını kaplar; tam orta (*W* − 1)/2'dir. Kaba modellerde *c*ₓ = *W*/2 alınır (SZ (2.59)'un altı); yarım piksellik fark ölçüm hassasiyetine göre önem kazanır. Kalibre edilmiş bir kamerada `c_x, c_y` ortadan birkaç on piksel sapabilir: `left_intrinsics.yml` dosyasındaki kamerada *c*ₓ = 342,28, oysa *W*/2 = 320.

> **Sonuç: iç parametre.** `ũ ∼ KX_c`, `K = [[f_x, s, c_x], [0, f_y, c_y], [0, 0, 1]]`. *f*ₓ = *m*ₓ*f* piksel cinsindendir. *K* en çok 5 serbestliklidir; OpenCV *s* = 0 varsayar.

#### 6. Odak uzaklığı ile görüş alanı (FOV)

![Odak uzaklığı, görüntü genişliği ve görüş alanı ilişkisi](gorsel/k1-sek-03.png)

*Şekil 3. Görüş alanı. Kamera merkezi C, odak uzaklığı f ve görüntü genişliği W bir dik üçgen kurar. Üçgenin C'deki açısı yarım görüş açısıdır (SZ Şekil 2.10).*

![Türetme kartı: 6. Odak uzaklığı ile görüş alanı (FOV)](gorsel/k1-tur-06.png)

*Türetme kartı: Odak uzaklığı ile görüş alanı (FOV) (adımlar numaralı).*

Dikey görüş alanı *H* ve `f_y` ile, köşegen görüş alanı √(*W*² + *H*²) ile aynı formülden çıkar. Kodun 2. bölümü: 1280×720, *f* = 1000 için yatay 65,24°, dikey 39,60°, köşegen 72,58°. `left_intrinsics.yml` kamerası (640×480, *f*ₓ = 535,92): ortalı formül 61,68°, gerçek *c*ₓ ile 61,62°. Fark küçüktür ama sıfır değildir.

**Ödünleşim.** *f* küçüldükçe açı genişler; ama bir nesneye düşen piksel sayısı azalır. Yatay 90° için *f* = *W*/2 = 640 piksel; 110° için 448,13 piksel. 90°'yi aşan geniş açılı lenslerde bozulma büyür; delikli model tek başına yetmez (balıkgözü modeli Ders 4.1, Konu 2'de).

> **Sonuç: görüş alanı.** *θ* = 2 arctan(*W*/(2*f*)) (SZ (2.60)). *f* ve *W* aynı birimde. Ana nokta ortada değilse iki yarı açı ayrı hesaplanır.

#### 7. Dış parametreler: *R*, *t* ve kamera merkezi

Dünya koordinat sistemi sahneye bağlıdır (örneğin zemin). Kamera koordinat sistemi kameraya bağlıdır. İkisi arasında katı cisim dönüşümü (rigid body transformation) vardır (SZ (2.24)):

![Formül: X_c = R\,X_w + t, \qquad R \in SO(3),\; t \in \mathbb{R}^3.](gorsel/k1-form-05.png)

Bu dönüşüm **dünyadan kameraya** gider. OpenCV'nin `rvec, tvec` değerleri de bu yöndedir.

***t*'nin anlamı.** `X_w = 0` koy: `X_c = t`. Yani *t*, dünya orijininin kamera koordinatındaki yeridir. Kameranın dünyadaki yeri *değildir*.

**Kamera merkezi *C* = −*R*ᵀ*t* (ispat).**

![Türetme kartı: 7. Dış parametreler: R, t ve kamera merkezi](gorsel/k1-tur-07.png)

*Türetme kartı: Dış parametreler: R, t ve kamera merkezi (adımlar numaralı).*

Bu, SZ (2.25)'teki *x*′ = *R*(*x* − *c*) yazımıyla aynıdır: `R(X_w − C) = RX_w − RC = RX_w + t`.

***R*'nin satırları.** Kamera ekseni `e_z = (0, 0, 1)`'in dünyadaki yönü nedir? Yönler ötelenmez; yalnız dönerler: `d_c = R d_w ⇒ d_w = R^T d_c`. `R^T e_z`, *R*ᵀ'nin 3. sütunudur, yani *R*'nin 3. satırı. Sonuç: *R*'nin 1., 2. ve 3. satırları sırasıyla kameranın *x*, *y* ve *z* (optik eksen) eksenlerinin dünya koordinatındaki birim vektörleridir. 12. bölümde *R*'yi tam bu yolla kuracağız.

**Ters dönüşüm.** Kameradan dünyaya: `X_w = R^T (X_c − t) = R^T X_c + C`.

> **Sonuç: dış parametreler.** `X_c = RX_w + t`. *t* dünya orijininin kameradaki yeridir. Kamera merkezi *C* = −*R*ᵀ*t*. *R*'nin satırları kamera eksenlerinin dünyadaki yönleridir.

#### 8. *SO*(3): dönme matrislerinin özellikleri

Tanım: *SO*(3) = {*R* ∈ ℝ³ˣ³: *R*ᵀ*R* = *I*, det *R* = +1} (SZ (2.24): *RR*ᵀ = *I*, |*R*| = 1).

- **Ortogonallik.** *R*ᵀ*R* = *I* ise *R*⁻¹ = *R*ᵀ. Uzunluk ve açı korunur (Soru 1). Sütunlar (ve satırlar) birim ve birbirine diktir: (*R*ᵀ*R*)ᵢⱼ = *r*ᵢᵀ*r*ⱼ = *δ*ᵢⱼ, burada *r*ᵢ *i*. sütundur.
- **Determinant +1.** 1 = det(*R*ᵀ*R*) = det(*R*)² olduğundan det *R* = ±1. −1 olanlar yansıma içerir (sağ el sistemini sol ele çevirir). Dönme, birim matristen sürekli biçimde elde edilir; determinant sürekli bir fonksiyondur ve yalnız ±1 değerini alabilir. det *I* = 1 olduğundan sürekli yolda −1'e atlayamaz. Bu yüzden dönmelerde det *R* = +1.
- **3 serbestlik.** *R*'nin 9 elemanı var. *R*ᵀ*R* = *I* simetrik bir matris denklemidir; bağımsız denklemler köşegen ve üst üçgendir: 3 birim uzunluk koşulu (*r*ᵢᵀ*r*ᵢ = 1) ve 3 diklik koşulu (*r*₁ᵀ*r*₂ = *r*₁ᵀ*r*₃ = *r*₂ᵀ*r*₃ = 0). 9 − 6 = 3. det *R* = +1 yeni bir denklem değildir; yalnız iki parçadan birini seçer.
- **Grup.** *R*₁, *R*₂ ∈ *SO*(3) ise (*R*₁*R*₂)ᵀ*R*₁*R*₂ = *R*₂ᵀ*R*₁ᵀ*R*₁*R*₂ = *I* ve det(*R*₁*R*₂) = 1. Çarpım yine dönmedir. Tersi *R*ᵀ de dönmedir. Çarpım değişmeli değildir: *R*₁*R*₂ ≠ *R*₂*R*₁ genelde.

**Her dönmenin bir ekseni vardır (ispat: 1 özdeğerdir).**

![Türetme kartı: 8. SO(3): dönme matrislerinin özellikleri](gorsel/k1-tur-08.png)

*Türetme kartı: SO(3): dönme matrislerinin özellikleri (adımlar numaralı).*

Diğer iki özdeğer `e^(±iθ)`'dır; mutlak değerleri 1'dir (uzunluk korunur). Özdeğerlerin toplamı izdir: `tr R = 1 + e^iθ + e^(−iθ) = 1 + 2 cos θ`. Kodun 3. bölümü: özdeğerler 0,8159 ± 0,5781*i* ve 1; iz 2,63188 ve 1 + 2 cos *θ* aynı çıktı.

> **Sonuç: SO(3).** *R*ᵀ*R* = *I*, det *R* = 1, 3 serbestlik. Her dönmenin bir ekseni (özdeğer 1) ve bir açısı vardır: tr *R* = 1 + 2 cos *θ*.

#### 9. Rodrigues formülü ve eksen-açı gösterimi

3 serbestlik, 3 sayılık bir gösterim ister. Eksen-açı gösterimi (axis-angle): birim eksen *k̂* ve açı *θ*, tek vektörde: *ω* = *θk̂*. OpenCV'nin `rvec` değeri budur. Türetme SZ §2.1.4, (2.29)-(2.34)'ü izler. *v* döndürülecek vektör, *u* sonuç olsun.

![Türetme kartı: 9. Rodrigues formülü ve eksen-açı gösterimi](gorsel/k1-tur-09.png)

*Türetme kartı: Rodrigues formülü ve eksen-açı gösterimi (adımlar numaralı).*

![Formül: R(\hat k, \theta) = I + \sin\theta\,[\hat k]_\times + (1 - \cos\theta)\,[\hat k]_\times^2 \qquad \text{(SZ (2.34))}.](gorsel/k1-form-06.png)

**Ters yön: *R*'den *ω*'ya.**

![Türetme kartı: 9. Rodrigues formülü ve eksen-açı gösterimi](gorsel/k1-tur-10.png)

*Türetme kartı: Rodrigues formülü ve eksen-açı gösterimi (adımlar numaralı).*

**Teklik.** Gösterim tek değildir (SZ §2.1.4): *θ*'ya 2*π*'nin katı eklemek aynı *R*'yi verir; (*k̂*, *θ*) ile (−*k̂*, −*θ*) aynıdır. Küçük açılarda `R ≈ I + [ω]_(×)` (SZ (2.35)); bu yaklaşım ileride demet ayarında (bundle adjustment, Ders 4.5) kullanılır.

**Euler açıları neden tercih edilmez?** SZ §2.1.4: üç eksen etrafında art arda dönme, sıraya bağlıdır ve bazı durumlarda küçük bir dönme değişimi için açılardan biri büyük sıçrar (gimbal kilidi). Bu yüzden eniyileme ve kalibrasyonda eksen-açı ya da birim kuaterniyon kullanılır.

> **Sonuç: Rodrigues.** `R = I + sin θ[k̂]_(×) + (1 − cos θ)[k̂]_(×)^2`. Ters yön: *θ* = arccos((tr*R* − 1)/2), `[k̂]_(×) = (R − R^T)/(2 sin θ)`. Kod: 1000 rastgele dönmede kendi formülümüz ile `cv2.Rodrigues` farkı 7,8×10⁻¹⁶.

#### 10. İzdüşüm matrisi *P* = *K*[*R*| *t*] ve 11 serbestlik

Üç adımı birleştir: dünyadan kameraya (`X_c = RX_w + t`), kameradan piksele (`ũ ∼ KX_c`).

![Türetme kartı: 10. İzdüşüm matrisi P = K[R| t] ve 11 serbestlik](gorsel/k1-tur-11.png)

*Türetme kartı: İzdüşüm matrisi P = K[R| t] ve 11 serbestlik (adımlar numaralı).*

**Serbestlik sayımı.** *P*'nin 12 elemanı var. *P* ile *λP* aynı pikselleri verir (pay ve payda aynı *λ* ile çarpılır; kod: 2*P* aynı pikseli verdi). Bu yüzden 12 − 1 = 11 serbestlik kalır. Parametrelerle denetle: *K* 5 (`f_x, f_y, c_x, c_y, s`), *R* 3, *t* 3: toplam 11. İki sayım uyar. Genel bir 3×4 matrisin sol 3×3 bloğu tersinir ise, bu blok RQ ayrışımıyla tek biçimde "üst üçgen × dik" çarpımına ayrılır (köşegen pozitif seçilirse). Sol 3×3 bloğun determinantı negatifse önce *P*'yi −1 ile çarp. *P* ölçeğe kadar tanımlı olduğu için aynı kamera kalır. Böylece dik çarpan bir dönme olur (det = +1). SZ (2.56)'nın altı bunu QR çarpanlaması olarak anar. Kodun 5. bölümü *P*'den *K*'yi ve *R*'yi bu yolla geri buldu (*R* farkı 1,7×10⁻¹⁶). Kalibrasyonun ayrıntısı Ders 4.3'te.

> **Sonuç: izdüşüm matrisi.** `ũ ∼ PX̃_w`, *P* = *K*[*R*| *t*] = *KR*[*I*| − *C*], 3×4, ölçeğe kadar tanımlı, 11 serbestlik = 5 + 3 + 3.

#### 11. Derinlik kaybı ve geri izdüşüm ışını

**Sıfır uzayı kamera merkezidir.** `P C̃ = K[R|t] (C; 1) = K(RC + t) = K·0 = 0`. *P*'nin rütbesi 3'tür (*KR* tersinir); sıfır uzayı 1 boyutludur ve yalnız *C̃*'yi içerir. Kodun 5. bölümünde SVD'nin son sağ tekil vektörü (Soru 2) (0, 0, 3, 1) çıktı: kameranın dünyadaki yeri. Merkezin kendisi hiçbir piksele düşmez.

**Bir pikselin ışını (türetme).** Piksel *ũ* = (*u*, *v*, 1) verilsin. Hangi `X_w` noktaları bu piksele düşer?

![Türetme kartı: 11. Derinlik kaybı ve geri izdüşüm ışını](gorsel/k1-tur-12.png)

*Türetme kartı: Derinlik kaybı ve geri izdüşüm ışını (adımlar numaralı).*

Sonuç bir ışındır (ray): kamera merkezinden çıkar, *d* yönünde gider. Ölçeği *K*⁻¹*ũ*'nun 3. bileşeni 1 olacak biçimde bırakırsan *λ* tam olarak derinlik `Z_c`'dir. Bir piksel *λ*'yı belirlemez: **derinlik kaybolur**. Kod: ışın üstünde *λ*'yı yarıya ve iki katına çıkarınca nokta değişti, piksel değişmedi.

**Derinliği geri almak için ek bilgi gerekir.** Seçenekler: ikinci kamera ile üçgenleme (triangulation, Ders 4.4) ya da stereo (Ders 4.4), bilinen nesne boyu ya da bilinen bir düzlem. Zemin düzlemi `Z_w = 0` bilinirse: `C_z + λd_z = 0 ⇒ λ = −C_z/d_z`. Koşul `d_z < 0`: ışın aşağı bakmalı; yoksa ışın zemini kameranın önünde kesmez; bu pikseller ufkun (horizon) üstündedir. Bu kesişim, Ders 4.3'teki zemin homografisinin tek nokta için hâlidir.

> **Sonuç: geri izdüşüm.** `X_w (λ) = C + λR^T K^(−1) ũ`. Piksel yalnız ışını verir; derinlik *λ* için ek bilgi (düzlem, ikinci görüntü, bilinen boy) gerekir.

#### 12. Tavana monteli IP kamera: yükseklik ve eğimden *R*, *t*

![Tavan kamerası yandan görünüş: yükseklik, eğim açısı, optik eksen ve kamera eksenleri](gorsel/k1-sek-04.png)

*Şekil 4. Tavan kamerası, yandan (ölçekli: h = 3 m, φ = 30°). Kamera optik eksenini yataydan φ kadar aşağı eğer. Optik eksen (yeşil) zemini Y = h/tan φ = 5,20 m'de keser. Ayaktan gelen ışın (mavi) bu noktanın biraz ötesine düşer; bu yüzden ayak görüntüde ana noktanın üstünde görünür.*

**Dünya sistemi.** Orijin kameranın tam altında, zeminde. *X* sağa, *Y* ileri (kameranın baktığı yöne, zeminde), *Z* yukarı. Kamera merkezi *C* = (0, 0, *h*).

**Adım 1: kamera eksenlerini dünyada yaz.** 7. bölümdeki kural: *R*'nin satırları kamera eksenlerinin dünyadaki birim vektörleridir. *s* = sin *φ*, *c* = cos *φ* yaz.

![Türetme kartı: 12. Tavana monteli IP kamera: yükseklik ve eğimden R, t](gorsel/k1-tur-13.png)

*Türetme kartı: Tavana monteli IP kamera: yükseklik ve eğimden R, t (adımlar numaralı).*

![Formül: R = \begin{pmatrix} 1 & 0 & 0 \\ 0 & -\sin\varphi & -\cos\varphi \\ 0 & \cos\varphi & -\sin\varphi \end{pmatrix}, \qquad t = -RC = \begin{pmatrix} 0 \\ h\cos\varphi \\ h\sin\varphi \end{pmatrix}.](gorsel/k1-form-07.png)

**Adım 2: *SO*(3) denetimi.** Satırlar birim ve dik: *s*² + *c*² = 1; ikinci ve üçüncü satırın iç çarpımı −*sc* + *cs* = 0. det *R* = 1·((−*s*)(−*s*) − (−*c*)(*c*)) = *s*² + *c*² = 1.

**Adım 3: *t*'yi hesapla.** *C* = (0, 0, *h*) olduğundan *RC*, *R*'nin 3. sütununun *h* katıdır: *RC* = *h*(0, −*c*, −*s*). *t* = −*RC* = (0, *hc*, *hs*). Denetim: *R*ᵀ*t*, *R*'nin satırlarının *t* bileşenleriyle ağırlıklı toplamıdır: 0·(1, 0, 0) + *hc* (0, −*s*, −*c*) + *hs* (0, *c*, −*s*) = (0, − *hcs* + *hsc*, − *hc*² − *hs*²) = (0, 0, −*h*). *C* = −*R*ᵀ*t* = (0, 0, *h*). Doğru.

**Adım 4: eksen-açı.** *R*, *x* ekseni etrafında 90° + *φ*'lik dönmedir. Denetim: *x* ekseni etrafında *α* dönmesi (Rodrigues, *k̂* = (1, 0, 0)) `[[1, 0, 0], [0, cos α, −sin α], [0, sin α, cos α]]`'dır. cos(90° + *φ*) = −sin *φ* ve sin(90° + *φ*) = cos *φ* koy: *R* çıkar. 90°'lik kısım "yatay bakan" kameraya geçiştir (kameranın *z*'si dünyanın *Y*'sine döner); *φ* eğimdir.

**Adım 5: ufuk çizgisi.** Kaybolma noktası (vanishing point): bir yönün sonsuzdaki noktasının görüntüsü, *P*(*d*, 0)ᵀ = *KRd*. Zemine paralel her yön *d* = (*a*, *b*, 0) için kaybolma noktası *KRd*'dir (sonsuzdaki nokta (*d*, 0), *P* ile çarpılır: *P*(*d*, 0)ᵀ = *KRd*). *Rd* = (*a*, − *sb*, *cb*). *K* ile çarpıp 3. bileşene böl: `v = (f_y (−sb) + c_ycb)/cb = c_y − f_y tan φ`. *a* ve *b*'den bağımsızdır: bütün yatay yönler (*b* ≠ 0) `v = c_y − f_y tan φ` doğrusunda kaybolur. Bu doğru ufuktur. *b* = 0 olan (*a*, 0, 0) yönünde *Rd*'nin 3. bileşeni 0'dır: bu yön görüntü satırlarına paraleldir, kaybolma noktası ufkun sonsuzdaki noktasıdır. Bu yüzden *X* yönündeki zemin çizgileri görüntüde yatay ve birbirine paralel kalır. *φ* = 30°, `f_y = 1000`, `c_y = 360` için *v* = −217,35: ufuk görüntünün üstünde, dışarıdadır. Görüntüdeki her piksel zemine bakar; bu tavan kamerası için istenen durumdur.

Kameranın sağa-sola dönmesi (pan) için *R*'ye bir *Z* dönmesi eklenir (Alıştırma 1).

> **Sonuç: tavan kamerası.** *R* = *x* etrafında 90° + *φ* dönme; satırları (1, 0, 0), (0, −*s*, −*c*), (0, *c*, −*s*). *t* = (0, *h* cos *φ*, *h* sin *φ*). Ufuk `v = c_y − f_y tan φ`.

### Elle örnek: dünya noktasından piksele, pikselden ışına

Kamera: 1280×720 IP kamera, `f_x = f_y = 1000`, *c*ₓ = 640, `c_y = 360`, *s* = 0. Kurulum: *h* = 3 m, *φ* = 30°. sin 30° = 0,5, cos 30° = 0,866025. Nokta: bir kişinin ayağı, `X_w = (1, 6, 0)` m. Bu derste kamera karesi yerine sentetik sahne kullanılır; gerçek değer bilindiği için her adım doğrulanır.

#### Adım 1: *R* ve *t*

![Formül: R = \begin{pmatrix} 1 & 0 & 0 \\ 0 & -0{,}5 & -0{,}866025 \\ 0 & 0{,}866025 & -0{,}5 \end{pmatrix}, \quad t = (0;\; 3\cdot0{,}866025;\; 3\cdot0{,}5) = (0;\; 2{,}598076;\; 1{,}5).](gorsel/k1-form-08.png)

#### Adım 2: dünyadan kameraya

- `RX_w`: 1. satır 1·1 = 1. 2. satır −0,5·6 − 0,866025·0 = −3. 3. satır 0,866025·6 − 0,5·0 = 5,196152.
- `X_c = RX_w + t = (1; − 3 + 2,598076; 5,196152 + 1,5) = (1; − 0,401924; 6,696152)`.
- `Z_c = 6,696152 > 0`: nokta kameranın önünde. Kameraya optik eksen boyunca uzaklığı 6,70 m.

#### Adım 3: normalleştirilmiş koordinat ve piksel

- *x* = *X*/*Z* = 1/6,696152 = 0,149339. *y* = *Y*/*Z* = −0,401924/6,696152 = −0,060023.
- *u* = *f*ₓ*x* + *c*ₓ = 149,339 + 640 = 789,339. `v = f_y y + c_y = −60,023 + 360 = 299,977`.
- Yorum: *v* < 360, ayak ana noktanın üstünde. Neden: optik eksen zemini 5,196 m'de keser; ayak 6 m'de, yani daha uzakta (Şekil 4).

#### Adım 4: aynı sonuç *P* ile

*P* = *K*[*R*| *t*]. *K*'nin satırlarıyla: 1. satır = 1000·(*R*| *t*)₁ + 640·(*R*| *t*)₃; 2. satır = 1000·(*R*| *t*)₂ + 360·(*R*| *t*)₃; 3. satır = (*R*| *t*)₃.

![Formül: P = \begin{pmatrix} 1000 & 554{,}256 & -320 & 960 \\ 0 & -188{,}231 & -1046{,}025 & 3138{,}076 \\ 0 & 0{,}866025 & -0{,}5 & 1{,}5 \end{pmatrix}.](gorsel/k1-form-09.png)

- Örnek eleman: *P*₁₂ = 1000·0 + 640·0,866025 = 554,256. *P*₂₄ = 1000·2,598076 + 360·1,5 = 3138,076.
- *P*(1, 6, 0, 1)ᵀ: 1. satır 1000 + 6·554,256 + 960 = 5285,538. 2. satır 6·(−188,231) + 3138,076 = 2008,691. 3. satır 6·0,866025 + 1,5 = 6,696152.
- Böl: *u* = 5285,538/6,696152 = 789,339, *v* = 2008,691/6,696152 = 299,977. Adım 3 ile aynı. Payda yine `Z_c`'dir.

#### Adım 5: pikselden ışına

- *K*⁻¹*ũ* = ((789,339 − 640)/1000; (299,977 − 360)/1000; 1) = (0,149339; − 0,060023; 1).
- *d* = *R*ᵀ*K*⁻¹*ũ*. *R*ᵀ'nin satırları *R*'nin sütunlarıdır: (1, 0, 0), (0; −0,5; 0,866025), (0; −0,866025; −0,5).  *d*ₓ = 0,149339. `d_y = −0,5·(−0,060023) + 0,866025 = 0,030012 + 0,866025 = 0,896037`. `d_z = −0,866025·(−0,060023) − 0,5 = 0,051982 − 0,5 = −0,448018`.
- Işın: `X_w (λ) = (0, 0, 3) + λ (0,149339; 0,896037; − 0,448018)`.

#### Adım 6: zemin kesişimi ve derinlik kaybı

- Zemin: 3 − 0,448018 *λ* = 0 ⇒ *λ* = 6,696152. Bu sayı Adım 2'deki `Z_c`'dir (11. bölüm: `λ = Z_c`).
- `X_w = (6,696152·0,149339; 6,696152·0,896037; 0) = (1,0000; 6,0000; 0)`. Başlangıç noktası geri geldi.
- *λ*/2 = 3,348 al: `X_w = (0,5; 3; 1,5)`. Bu, 3 m ilerideki bir masanın 1,5 m yüksekliğindeki bir nokta olabilir. Pikseli yine (789,339; 299,977)'dir. Görüntü ikisini ayıramaz; zemin varsayımı olmadan ayağın yeri bulunamaz.

#### Adım 7: Rodrigues vektörü

- tr *R* = 1 − 0,5 − 0,5 = 0. cos *θ* = (0 − 1)/2 = −0,5 ⇒ *θ* = 120° (= 90° + 30°).
- (*R*₃₂ − *R*₂₃)/2 = (0,866025 + 0,866025)/2 = 0,866025. Diğer iki fark 0. sin 120° = 0,866025. *k̂* = (1, 0, 0).
- *ω* = *θk̂* = (2,094395; 0; 0) radyan. `cv2.Rodrigues(R)` aynı sonucu verir (kodun 4. bölümü).

![Tablo](gorsel/k1-tab-01.png)

### Kod: izdüşüm ve geri izdüşüm

Dosya: `asama-4/kod/0001_delikli_kamera.py`. Ortam: Python 3.12, NumPy 2.5.5, SciPy 1.18.1, OpenCV (contrib) 5.1.0; yalnız CPU, yaklaşık 4 saniye. Tohum sabit. Dört temel işlev vardır:

- `izdusum(K, R, t, Xw)`: `X_c = RX_w + t`, `ũ = KX_c`, son bileşene bölme. Satır vektörleriyle çalışır: *N* nokta için `Xw @ R.T`, her satırda *RX* verir.
- `geri_izdusum(K, R, t, uv)`: *C* = −*R*ᵀ*t* ve birim yön *R*ᵀ*K*⁻¹*ũ*. Satır biçiminde *R*ᵀ*d*, `d @ R` olarak yazılır.
- `rodrigues` ve `rodrigues_ters`: SZ (2.34) ve 9. bölümdeki ters formül.
- `tavan_kamerasi(h, egim)`: 12. bölümdeki *R* ve *t* = −*RC*.

```
"""Ders 0001 — Delikli kamera, iç ve dış parametreler.

Bölümler:
  1. Homojen koordinat: ölçek belirsizliği ve sonsuzdaki nokta (kaybolma noktası)
  2. İç parametre K ve görüş alanı (FOV); left_intrinsics.yml ile gerçek kamera
  3. SO(3) ve Rodrigues: kendi formülümüz ile cv2.Rodrigues
  4. Tavan kamerası: yükseklik ve eğimden R, t; kamera merkezi C = -R^T t
  5. Elle örnek: dünya noktasından piksele, P = K[R|t], ölçek ve sıfır uzayı
  6. Geri izdüşüm: pikselden ışına, zemin kesişimi, derinlik kaybı
  7. cv2.projectPoints ile sayısal karşılaştırma (ve çarpıklık denemesi)
  8. Şekil: tavan kamerasının sentetik görüntüsü ve yandan görünüş
Bu derste kamera karesi yerine sentetik sahne ve OpenCV örnek dosyası kullanılır.
Yalnız CPU, birkaç saniye. Tohum sabit.
"""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import rq

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "opencv"
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=6, suppress=True)
ESIK = 1e-9                                # float64 karşılaştırma eşiği (piksel)


# ---------------------------------------------------------------- temel işlevler
def homojen(x):
    """(N, d) diziye 1 sütunu ekler: x -> (x, 1)."""
    return np.hstack([x, np.ones((len(x), 1))])


def K_kur(fx, fy, cx, cy, s=0.0):
    """İç parametre matrisi (SZ 2.57)."""
    return np.array([[fx, s, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def izdusum(K, R, t, Xw):
    """Dünya noktaları (N,3) -> pikseller (N,2) ve derinlik Z_c (N,).
    Adımlar: X_c = R X_w + t ; x~ = K X_c ; (u, v) = (x~_1 / x~_3, x~_2 / x~_3)."""
    Xc = Xw @ R.T + t                      # her satır R X + t
    x = Xc @ K.T                           # her satır K X_c
    return x[:, :2] / x[:, 2:3], Xc[:, 2]


def geri_izdusum(K, R, t, uv):
    """Pikseller (N,2) -> ışın: başlangıç C (3,) ve birim yönler (N,3), dünya koordinatında.
    X(lam) = C + lam * R^T K^{-1} (u, v, 1)."""
    C = -R.T @ t
    d_kam = homojen(uv) @ np.linalg.inv(K).T   # K^{-1} x~ : kamera koordinatında yön
    d = d_kam @ R                              # her satır R^T d_kam
    return C, d / np.linalg.norm(d, axis=1, keepdims=True)


def capraz(k):
    """[k]_x : k x v = [k]_x v (SZ 2.32)."""
    return np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])


def rodrigues(w):
    """Eksen-açı vektörü w = theta * k -> R (SZ 2.34)."""
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3)
    k = w / theta
    Kx = capraz(k)
    return np.eye(3) + np.sin(theta) * Kx + (1 - np.cos(theta)) * Kx @ Kx


def rodrigues_ters(R):
    """R -> w (0 < theta < pi için). theta = arccos((iz R - 1)/2), k = vee(R - R^T) / (2 sin theta)."""
    theta = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    return theta * v / np.sin(theta)


def tavan_kamerasi(h, egim_der):
    """Dünya: X sağ, Y ileri (zeminde), Z yukarı; orijin kameranın altında zeminde.
    Kamera: x sağ, y aşağı, z optik eksen. Kamera C = (0, 0, h); optik eksen yataydan egim kadar aşağı."""
    p = np.deg2rad(egim_der)
    s, c = np.sin(p), np.cos(p)
    R = np.array([[1.0, 0.0, 0.0],         # satırlar: kamera eksenlerinin dünyadaki yönleri
                  [0.0, -s, -c],           # y_k: aşağı (ve biraz geri)
                  [0.0, c, -s]])           # z_k: ileri ve aşağı
    C = np.array([0.0, 0.0, h])
    t = -R @ C                             # R C + t = 0
    return R, t


# ---------------------------------------------------------------- 1. homojen
print("=== 1. Homojen koordinat ===")
x_h = np.array([3.0, 6.0, 1.5])
print("x~ =", x_h, "-> (x, y) =", x_h[:2] / x_h[2])
print("2 x~ =", 2 * x_h, "-> (x, y) =", (2 * x_h)[:2] / (2 * x_h)[2], "(aynı nokta)")
K = K_kur(1000.0, 1000.0, 640.0, 360.0)
R, t = tavan_kamerasi(3.0, 30.0)
X0 = np.array([1.0, 6.0, 0.0])
d_Y = np.array([0.0, 1.0, 0.0])            # zemindeki ileri yön
for lam in [0, 10, 100, 1e4, 1e6]:
    uv, _ = izdusum(K, R, t, (X0 + lam * d_Y)[None])
    print(f"lam={lam:>9.0f}: (u, v) = ({uv[0, 0]:.4f}, {uv[0, 1]:.4f})")
kp = K @ R @ d_Y                           # P (d, 0) = K R d
print("kaybolma noktası K R d =", kp, "-> (u, v) =", kp[:2] / kp[2])
print("beklenen v = cy - f tan(30) =", 360 - 1000 * np.tan(np.deg2rad(30)))

# ---------------------------------------------------------------- 2. K ve FOV
print("\n=== 2. İç parametre ve görüş alanı ===")
W, H = 1280, 720


def fov(f, n):
    """Ana nokta ortadaysa tam görüş açısı (derece): 2 arctan(n / (2 f))."""
    return np.rad2deg(2 * np.arctan(n / (2 * f)))


print(f"1280x720, f=1000: yatay={fov(1000, W):.2f}  dikey={fov(1000, H):.2f}  "
      f"köşegen={fov(1000, np.hypot(W, H)):.2f} derece")
for hfov in [60, 90, 110]:
    print(f"yatay FOV {hfov} derece için f = (W/2)/tan(FOV/2) = {W / 2 / np.tan(np.deg2rad(hfov / 2)):.2f} piksel")
yml = VERI / "left_intrinsics.yml"
if yml.exists():
    fs = cv2.FileStorage(str(yml), cv2.FILE_STORAGE_READ)
    Kg = fs.getNode("camera_matrix").mat()
    wg, hg = int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real())
    fs.release()
    print("left_intrinsics.yml K =\n", Kg)
    fx, cx = Kg[0, 0], Kg[0, 2]
    tam = np.rad2deg(np.arctan(cx / fx) + np.arctan((wg - cx) / fx))
    print(f"{wg}x{hg}: yatay FOV ortalı formül={fov(fx, wg):.2f}  cx ile tam={tam:.2f} derece")
else:
    print("dosya yok; indir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/left_intrinsics.yml")

# ---------------------------------------------------------------- 3. SO(3), Rodrigues
print("\n=== 3. SO(3) ve Rodrigues ===")
Rx30 = rodrigues(np.deg2rad(30) * np.array([1.0, 0, 0]))
print("x ekseni etrafında 30 derece:\n", Rx30)
hata_R, hata_w, hata_orto, hata_det = 0.0, 0.0, 0.0, 0.0
for _ in range(1000):
    k = rng.normal(size=3)
    k /= np.linalg.norm(k)
    w = rng.uniform(0.01, np.pi - 0.01) * k
    Rm = rodrigues(w)
    Rc, _ = cv2.Rodrigues(w)
    wc, _ = cv2.Rodrigues(Rm)
    hata_R = max(hata_R, np.abs(Rm - Rc).max())
    hata_w = max(hata_w, np.abs(rodrigues_ters(Rm) - wc.ravel()).max())
    hata_orto = max(hata_orto, np.abs(Rm.T @ Rm - np.eye(3)).max())
    hata_det = max(hata_det, abs(np.linalg.det(Rm) - 1))
print(f"1000 rastgele dönme: max|R - cv2| = {hata_R:.2e}  max|w - cv2| = {hata_w:.2e}  (eşik {ESIK:.0e})")
print(f"max|R^T R - I| = {hata_orto:.2e}  max|det R - 1| = {hata_det:.2e}")
Rt = rodrigues(np.array([0.3, -0.2, 0.5]))
lam_, V = np.linalg.eig(Rt)
print("özdeğerler:", np.round(lam_, 6), " |özdeğer| =", np.round(np.abs(lam_), 6))
print("iz R = 1 + 2 cos(theta):", np.trace(Rt), 1 + 2 * np.cos(np.linalg.norm([0.3, -0.2, 0.5])))

# ---------------------------------------------------------------- 4. tavan kamerası
print("\n=== 4. Tavan kamerası (h = 3 m, eğim 30 derece) ===")
print("R =\n", R)
print("t =", t)
print("R^T R = I ?", np.allclose(R.T @ R, np.eye(3)), " det R =", np.linalg.det(R))
print("C = -R^T t =", np.round(-R.T @ t, 6) + 0.0)
print("optik eksen (R'nin 3. satırı) =", R[2])
wR, _ = cv2.Rodrigues(R)
print("cv2.Rodrigues(R) =", wR.ravel(), " açı (derece) =", np.rad2deg(np.linalg.norm(wR)))
print("optik eksenin zemini kestiği yer Y = h / tan(egim) =", 3 / np.tan(np.deg2rad(30)))

# ---------------------------------------------------------------- 5. elle örnek
print("\n=== 5. Elle örnek: X_w = (1, 6, 0) ===")
Xc = R @ X0 + t
print("R X_w =", R @ X0)
print("X_c = R X_w + t =", Xc)
xn = Xc / Xc[2]
print("normalleştirilmiş (x, y, 1) =", xn)
xt = K @ Xc
print("K X_c =", xt, "-> (u, v) =", xt[:2] / xt[2])
P = K @ np.hstack([R, t[:, None]])
print("P = K[R|t] =\n", P)
uvP = P @ np.append(X0, 1)
print("P X~ =", uvP, "-> (u, v) =", uvP[:2] / uvP[2])
uv2 = (2 * P) @ np.append(X0, 1)
print("2P ile (u, v) =", uv2[:2] / uv2[2], "(ölçek önemsiz)")
_, _, Vt = np.linalg.svd(P)
n = Vt[-1]
print("P'nin sıfır uzayı (SVD son satır) / son eleman =", np.round(n / n[3], 6) + 0.0, "(= C, 1)")
Kr, Rr = rq(P[:, :3])                      # P[:, :3] = K R ; RQ: üst üçgen x dik
D = np.diag(np.sign(np.diag(Kr)))          # K'nin köşegenini pozitif yap
Kr, Rr = Kr @ D, D @ Rr
print("RQ ile K (K[2,2]=1 ölçeğiyle) =\n", Kr / Kr[2, 2])
print("RQ ile R - R gerçek, max =", np.abs(Rr - R).max())

# ---------------------------------------------------------------- 6. geri izdüşüm
print("\n=== 6. Geri izdüşüm ===")
uv0, _ = izdusum(K, R, t, X0[None])
C, d = geri_izdusum(K, R, t, uv0)
d_ham = np.linalg.inv(K) @ np.append(uv0[0], 1)
print("K^{-1} (u, v, 1) =", d_ham)
print("R^T K^{-1} (u, v, 1) =", R.T @ d_ham)
dd = R.T @ d_ham
lam = -C[2] / dd[2]
print("zemin Z=0 için lam = -C_z / d_z =", lam, " X =", C + lam * dd)
print("geri dönüş hatası |X - X_w| =", np.linalg.norm(C + lam * dd - X0))
for kat in [0.5, 2.0]:
    Xk = C + kat * lam * dd
    uvk, zk = izdusum(K, R, t, Xk[None])
    print(f"ışın üstünde lam x {kat}: X = {Xk}, piksel = {uvk[0]}, Z_c = {zk[0]:.4f}")
# Rastgele 10 000 piksel: geri izdüşüm + zemin kesişimi + yeniden izdüşüm
uvr = rng.uniform([0, 400], [W, H], size=(10000, 2))   # alt bölge: ışınlar zemini keser
Cr, dr = geri_izdusum(K, R, t, uvr)
lr = -Cr[2] / dr[:, 2]
Xz = Cr + lr[:, None] * dr
uv_geri, _ = izdusum(K, R, t, Xz)
print(f"10000 piksel: piksel -> zemin -> piksel max hata = {np.abs(uv_geri - uvr).max():.2e} piksel (eşik {ESIK:.0e})")

# ---------------------------------------------------------------- 7. cv2.projectPoints
print("\n=== 7. cv2.projectPoints karşılaştırması ===")
Xw = np.column_stack([rng.uniform(-4, 4, 1000), rng.uniform(3, 15, 1000), rng.uniform(0, 2.5, 1000)])
uv_np, z = izdusum(K, R, t, Xw)
rvec, _ = cv2.Rodrigues(R)
uv_cv, _ = cv2.projectPoints(Xw, rvec, t, K, None)
print("tüm noktalar kameranın önünde mi (Z_c > 0):", bool((z > 0).all()))
fark = np.abs(uv_np - uv_cv.reshape(-1, 2)).max()
print(f"1000 nokta, max|NumPy - cv2| = {fark:.2e} piksel  eşik {ESIK:.0e}  -> {'GEÇTİ' if fark < ESIK else 'KALDI'}")
Ks = K_kur(1000.0, 1000.0, 640.0, 360.0, s=50.0)
uv_np_s, _ = izdusum(Ks, R, t, Xw)
uv_cv_s, _ = cv2.projectPoints(Xw, rvec, t, Ks, None)
print(f"çarpıklık s=50: max|NumPy - cv2| = {np.abs(uv_np_s - uv_cv_s.reshape(-1, 2)).max():.2f} piksel")
print(f"çarpıklık s=50: max|NumPy(s=0) - cv2(s=50)| = {np.abs(uv_np - uv_cv_s.reshape(-1, 2)).max():.2e} piksel")

# ---------------------------------------------------------------- 8. şekil
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
for xg in np.arange(-4, 4.01, 1.0):                    # zemin ızgarası: Y yönündeki çizgiler
    pts = np.column_stack([np.full(200, xg), np.linspace(1.8, 40, 200), np.zeros(200)])
    uv, _ = izdusum(K, R, t, pts)
    a1.plot(uv[:, 0], uv[:, 1], color="0.6", lw=0.8)
for yg in np.arange(2, 21, 1.0):                       # X yönündeki çizgiler
    pts = np.column_stack([np.linspace(-4, 4, 50), np.full(50, yg), np.zeros(50)])
    uv, _ = izdusum(K, R, t, pts)
    a1.plot(uv[:, 0], uv[:, 1], color="0.6", lw=0.8)
kisi = np.array([[1.0, 6.0, 0.0], [1.0, 6.0, 1.7]])     # 1,7 m boyunda kişi
uvk, _ = izdusum(K, R, t, kisi)
a1.plot(uvk[:, 0], uvk[:, 1], color="C1", lw=3, label="kişi (1,7 m), ayak X_w=(1, 6, 0)")
a1.plot(*uvk[0], "o", color="C0", ms=7, label=f"ayak pikseli ({uvk[0, 0]:.1f}, {uvk[0, 1]:.1f})")
a1.plot(640, 360, "+", color="C3", ms=12, mew=2, label="ana nokta (640, 360)")
a1.set_xlim(0, W); a1.set_ylim(H, 0); a1.set_aspect("equal")
a1.set_title("Tavan kamerası görüntüsü (h = 3 m, eğim 30°, f = 1000 px)")
a1.set_xlabel("u (piksel)"); a1.set_ylabel("v (piksel)")
a1.legend(loc="lower left", fontsize=8)
a2.axhline(0, color="0.3", lw=1)
a2.plot([0], [3], "ks")
for v_ in [0, H]:                                      # üst ve alt görüş sınırı ışınları (u = 640)
    C_, dv = geri_izdusum(K, R, t, np.array([[640.0, v_]]))
    lam_s = -C_[2] / dv[0, 2] if dv[0, 2] < 0 else 25
    q = C_ + min(lam_s, 25) * dv[0]
    a2.plot([0, q[1]], [3, q[2]], "--", color="C2", lw=1, label="v = 0 ve v = 720 ışınları" if v_ == 0 else None)
C_, dv = geri_izdusum(K, R, t, np.array([[640.0, 360.0]]))
q = C_ + (-C_[2] / dv[0, 2]) * dv[0]
a2.plot([0, q[1]], [3, q[2]], color="C3", lw=1.5, label="optik eksen")
a2.plot([0, 6], [3, 0], color="C0", lw=1.5, label="ayağın ışını")
a2.plot([6, 6], [0, 1.7], color="C1", lw=3)
a2.set_xlim(-0.5, 20); a2.set_ylim(-0.3, 4); a2.set_aspect("equal")
a2.set_xlabel("Y (m, ileri)"); a2.set_ylabel("Z (m, yukarı)")
a2.set_title("Yandan görünüş (YZ düzlemine izdüşüm)")
a2.legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0001_tavan_kamerasi.png", dpi=110)
print("\nyazıldı:", (CIKTI / "0001_tavan_kamerasi.png").name)
```

Bu makinedeki gerçek çıktı:

```
=== 1. Homojen koordinat ===
x~ = [3.  6.  1.5] -> (x, y) = [2. 4.]
2 x~ = [ 6. 12.  3.] -> (x, y) = [2. 4.] (aynı nokta)
lam=        0: (u, v) = (789.3395, 299.9769)
lam=       10: (u, v) = (705.1194, 8.2300)
lam=      100: (u, v) = (650.7183, -180.2211)
lam=    10000: (u, v) = (640.1154, -216.9506)
lam=  1000000: (u, v) = (640.0012, -217.3463)
kaybolma noktası K R d = [ 554.256258 -188.230855    0.866025] -> (u, v) = [ 640.       -217.350269]
beklenen v = cy - f tan(30) = -217.3502691896257

=== 2. İç parametre ve görüş alanı ===
1280x720, f=1000: yatay=65.24  dikey=39.60  köşegen=72.58 derece
yatay FOV 60 derece için f = (W/2)/tan(FOV/2) = 1108.51 piksel
yatay FOV 90 derece için f = (W/2)/tan(FOV/2) = 640.00 piksel
yatay FOV 110 derece için f = (W/2)/tan(FOV/2) = 448.13 piksel
left_intrinsics.yml K =
 [[535.915734   0.       342.283155]
 [  0.       535.915734 235.570829]
 [  0.         0.         1.      ]]
640x480: yatay FOV ortalı formül=61.68  cx ile tam=61.62 derece

=== 3. SO(3) ve Rodrigues ===
x ekseni etrafında 30 derece:
 [[ 1.        0.        0.      ]
 [ 0.        0.866025 -0.5     ]
 [ 0.        0.5       0.866025]]
1000 rastgele dönme: max|R - cv2| = 7.77e-16  max|w - cv2| = 4.18e-12  (eşik 1e-09)
max|R^T R - I| = 1.33e-15  max|det R - 1| = 1.33e-15
özdeğerler: [0.815941+0.578135j 0.815941-0.578135j 1.      +0.j      ]  |özdeğer| = [1. 1. 1.]
iz R = 1 + 2 cos(theta): 2.6318819410502896 2.63188194105029

=== 4. Tavan kamerası (h = 3 m, eğim 30 derece) ===
R =
 [[ 1.        0.        0.      ]
 [ 0.       -0.5      -0.866025]
 [ 0.        0.866025 -0.5     ]]
t = [0.       2.598076 1.5     ]
R^T R = I ? True  det R = 1.0
C = -R^T t = [0. 0. 3.]
optik eksen (R'nin 3. satırı) = [ 0.        0.866025 -0.5     ]
cv2.Rodrigues(R) = [2.094395 0.       0.      ]  açı (derece) = 120.00000000000001
optik eksenin zemini kestiği yer Y = h / tan(egim) = 5.196152422706632

=== 5. Elle örnek: X_w = (1, 6, 0) ===
R X_w = [ 1.       -3.        5.196152]
X_c = R X_w + t = [ 1.       -0.401924  6.696152]
normalleştirilmiş (x, y, 1) = [ 0.149339 -0.060023  1.      ]
K X_c = [5285.537551 2008.691084    6.696152] -> (u, v) = [789.339492 299.976906]
P = K[R|t] =
 [[ 1000.         554.256258  -320.         960.      ]
 [    0.        -188.230855 -1046.025404  3138.076211]
 [    0.           0.866025    -0.5          1.5     ]]
P X~ = [5285.537551 2008.691084    6.696152] -> (u, v) = [789.339492 299.976906]
2P ile (u, v) = [789.339492 299.976906] (ölçek önemsiz)
P'nin sıfır uzayı (SVD son satır) / son eleman = [0. 0. 3. 1.] (= C, 1)
RQ ile K (K[2,2]=1 ölçeğiyle) =
 [[1000.   -0.  640.]
 [   0. 1000.  360.]
 [   0.    0.    1.]]
RQ ile R - R gerçek, max = 1.6653345369377348e-16

=== 6. Geri izdüşüm ===
K^{-1} (u, v, 1) = [ 0.149339 -0.060023  1.      ]
R^T K^{-1} (u, v, 1) = [ 0.149339  0.896037 -0.448018]
zemin Z=0 için lam = -C_z / d_z = 6.696152422706632  X = [1. 6. 0.]
geri dönüş hatası |X - X_w| = 5.551115123125783e-16
ışın üstünde lam x 0.5: X = [0.5 3.  1.5], piksel = [789.339492 299.976906], Z_c = 3.3481
ışın üstünde lam x 2.0: X = [ 2. 12. -3.], piksel = [789.339492 299.976906], Z_c = 13.3923
10000 piksel: piksel -> zemin -> piksel max hata = 4.55e-13 piksel (eşik 1e-09)

=== 7. cv2.projectPoints karşılaştırması ===
tüm noktalar kameranın önünde mi (Z_c > 0): True
1000 nokta, max|NumPy - cv2| = 5.83e-13 piksel  eşik 1e-09  -> GEÇTİ
çarpıklık s=50: max|NumPy - cv2| = 26.33 piksel
çarpıklık s=50: max|NumPy(s=0) - cv2(s=50)| = 5.83e-13 piksel

yazıldı: 0001_tavan_kamerasi.png
```

**Bölüm bölüm okuma.**

- **1. bölüm:** (3; 6; 1,5) ve (6, 12, 3) aynı noktayı verdi. Zemindeki ileri yöndeki doğru üstünde *λ* büyüdükçe piksel (640; − 217,35)'e yakınsadı; *λ* = 10⁶'da fark *u*'da 0,0012, *v*'de 0,0040 piksel. Bu nokta *KRd* kaybolma noktasıdır ve `c_y − f tan 30°` formülüyle aynıdır.
- **2. bölüm:** görüş alanı sayıları. 90° için *f* = *W*/2 tam çıktı.
- **3. bölüm:** 1000 rastgele dönmede kendi Rodrigues formülümüz ile `cv2.Rodrigues` farkı 7,8×10⁻¹⁶ (matris) ve 4,2×10⁻¹² (vektör), eşik 10⁻⁹. Ters yönün farkı daha büyük: arccos türevi *θ* 0 ya da *π*'ye yakınken büyür ve yuvarlama hatasını büyütür. Ortogonallik ve determinant hatası 10⁻¹⁵ düzeyinde.
- **4. bölüm:** *R*, *t*, *C* = (0, 0, 3) ve *ω* = (2,094395; 0; 0) elle örnekle aynı.
- **5. bölüm:** elle örneğin bütün ara sonuçları. 2*P* aynı pikseli verdi. *P*'nin sıfır uzayı (0, 0, 3, 1): kamera merkezi. RQ ayrışımı *K*'yi ve *R*'yi geri verdi.
- **6. bölüm:** geri izdüşüm ve zemin kesişimi (1, 6, 0)'ı 5,6×10⁻¹⁶ hatayla geri verdi. Işın üstündeki iki başka nokta aynı pikseli verdi; *λ*×2 noktası zeminin altındadır (*Z* = −3): matematikte ışın devam eder, fizikte zemin onu durdurur. 10 000 rastgele piksel için piksel → zemin → piksel hatası 4,6×10⁻¹³ piksel, eşik 10⁻⁹.
- **7. bölüm:** 1000 sahne noktasında NumPy ile `cv2.projectPoints` farkı 5,83×10⁻¹³ piksel; eşik 10⁻⁹: GEÇTİ. Çarpıklık denemesi: `projectPoints` *s* = 50'yi yok saydı (5. bölümdeki not).

![Tavan kamerasının sentetik görüntüsünde zemin ızgarası, kişi ve ana nokta; yanda yandan görünüş](gorsel/k1-sek-05.png)

*Şekil 5. Kodun 8. bölümü. Solda: tavan kamerasının (h = 3 m, φ = 30°, f = 1000 px) sentetik görüntüsü. Zemindeki paralel çizgiler görüntünün üstünde, görüntü dışındaki ufka (v = −217,35) doğru yaklaşır. 1,7 m'lik kişi yukarıda uzar; tepesi v ≈ 39'dadır. Sağda: aynı sahnenin YZ düzlemine izdüşümü; kesikli çizgiler görüntünün üst ve alt sınırındaki ışınlardır.*

**`cv2.projectPoints` kullanım notları.** İmza: `projectPoints(objectPoints, rvec, tvec, cameraMatrix, distCoeffs)`. `rvec` ve `tvec` dünyadan kameraya dönüşümdür (bu dersteki *R*, *t*). `rvec` bir 3×3 matris değil, Rodrigues vektörüdür; bu yüzden `cv2.Rodrigues(R)` ile çevrilir. `distCoeffs=None` bozulmasız modeldir (bozulma Ders 4.1, Konu 2'de). Dönüş biçimi (*N*, 1, 2)'dir; `reshape(-1, 2)` gerekir. İşlev, kameranın arkasındaki noktaları (`Z_c < 0`) da sessizce izdüşürür; bu yüzden kod önce `Z_c > 0` denetimi yapar.

### Sık yapılan hatalar

**Hata 1: t'yi kameranın yeri sanmak.** Belirti: kamera haritada yanlış yerde çizilir; 3 m yükseklikteki kamera (0; 2,6; 1,5)'te görünür. Neden: *t*, dünya orijininin kamera koordinatındaki yeridir. Düzeltme: kameranın yeri *C* = −*R*ᵀ*t*. `solvePnP` ve `calibrateCamera` çıktısında da aynı kural geçerlidir.

**Hata 2: R ile Rᵀ'yi (yön) karıştırmak.** Belirti: izdüşüm saçma pikseller verir ya da kamera ters yöne bakar. Neden: bir kaynak dünyadan kameraya (`R_cw`), başka biri kameradan dünyaya (`R_wc = R_cw^T`) dönüşüm verir. OpenCV `rvec` dünyadan kameradır. Düzeltme: her matrisin yönünü değişken adında yaz (örneğin `R_cw`) ve *C*'yi hesaplayıp sağduyuyla denetle.

**Hata 3: f'yi milimetre ile pikseli karıştırmak.** Belirti: *K*'ye *f* = 2,8 yazılır; bütün noktalar ana noktaya yığılır. Neden: *K*'deki *f*ₓ piksel cinsindendir: *f*ₓ = *f*[mm]×*W*[piksel]/sensör genişliği[mm]. Düzeltme: birimi çevir (Alıştırma 3). Görüntü yeniden boyutlandırılırsa `f_x, f_y, c_x, c_y` de aynı oranla ölçeklenir.

**Hata 4: Kameranın arkasındaki noktaları izdüşürmek.** Belirti: kameranın arkasındaki bir nokta görüntüde, ters dönmüş biçimde, geçerli bir piksel gibi görünür. Neden: `Z_c < 0` iken *X*/*Z* yine hesaplanır; `projectPoints` uyarmaz. Düzeltme: bölmeden önce `Z_c > 0` (pratikte `Z_c > ε`) denetle; geri izdüşümde *λ* > 0 ve zemin için `d_z < 0` koşulunu ara.

**Hata 5: K'ye çarpıklık yazıp OpenCV'nin kullandığını sanmak.** Belirti: kendi formülün ile OpenCV onlarca piksel ayrışır. Neden: `cv2.projectPoints` *K*₀₁'i yok sayar (OpenCV 5.1.0'da denendi: *s* = 50 ile fark 26,33 piksel). Düzeltme: OpenCV ile çalışırken *s* = 0 al.

**Hata 6: (u, v) ile dizi indisini karıştırmak.** Belirti: nokta görüntüde yansımış ya da yanlış yerde çizilir. Neden: *u* sütundur, *v* satırdır; NumPy dizisi `img[v, u]` ile okunur. Düzeltme: piksel çiftini her zaman (*u*, *v*) = (sütun, satır) diye adlandır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *R* = *I*, *t* = (0, 0, 5). Kameranın dünyadaki yeri neresidir?

a) (0, 0, 5): *t* kameranın yeridir

b) (0, 0, −5): *C* = −*R*ᵀ*t*

c) (0, 0, 0): kamera hep orijindedir

d) (5, 0, 0): *t*'nin sırası terstir

**Soru 2.** *W* = 1920 piksellik bir kamerada yatay görüş alanı 90°'dir. *f*ₓ kaç pikseldir?

a) 1920

b) 1357,6 (*W*/√2)

c) 960

d) 480

**Soru 3.** *P* = *K*[*R*| *t*] neden 12 değil, 11 serbestlik taşır?

a) *R* dik olduğu için bir eleman diğerlerinden bulunur

b) *K*'nin (3, 3) elemanı her zaman 1'e eşittir

c) *t*'nin bir bileşeni derinlik kaybı yüzünden bilinemez

d) *P* ve *λP* aynı pikselleri verir; ölçek bilinemez

**Soru 4.** Bir dönme matrisinin izi tr *R* = 2'dir. Dönme açısı kaç derecedir?

a) 60°

b) 30°

c) 90°

d) 120°

**Soru 5.** Tavan kamerasında eğim *φ* artırılırsa (kamera daha aşağı bakarsa) ufuk çizgisi `v = c_y − f_y tan φ` ne olur?

a) Aşağı iner; görüntüde daha çok gökyüzü görünür

b) Yukarı çıkar; görüntüde daha çok zemin görünür

c) Değişmez; ufuk yalnız *f*'ye bağlıdır

d) Ana noktaya oturur; *φ* ufku etkilemez

### Kendin yap

1. **Pan açısı ekle.** Tavan kamerası yukarıdan bakınca saat yönünün tersine *ψ* = 20° dönsün (sola bakar). Yeni *R*′ ve *t*′'yi yaz. Ayak (1, 6, 0) hangi piksele düşer? Ayak görüntüde hangi yöne kayar, neden? **Cevap:**  Kameranın gövdesi dünyada `R_z (ψ)` kadar döner. Kameradan dünyaya dönme *R*ᵀ iken yenisi `R_z (ψ)R^T` olur; dünyadan kameraya `R′ = R R_z (ψ)^T`. Kamera merkezi değişmez: *C* = (0, 0, 3). `t′ = −R′C = −R R_z (ψ)^T C = −RC = t`, çünkü *C* *Z* ekseni üstündedir ve `R_z` onu değiştirmez. Sayılar: *R*′ satırları (0,939693; 0,342020; 0), (0,171010; − 0,469846; − 0,866025), (−0,296198; 0,813798; − 0,5); *t*′ = (0; 2,598076; 1,5). Piksel (1131,54; 351,79). Ayak sağa kayar: kamera sola dönünce sahne görüntüde sağa gider. Kodun `izdusum` işleviyle doğrula.
2. **Kişinin boyunu ölç.** Elle örnekteki kişinin başı (*u*, *v*) = (811,053; 39,419) pikseline düşüyor. Ayak pikseli (789,339; 299,977). Kişinin dik durduğunu ve ayağın zeminde olduğunu varsay. Boyu kaç metredir? **Cevap:**  1) Ayağın ışınını zeminle kes: (1, 6, 0) (elle örnek, Adım 6). 2) Başın ışını: *K*⁻¹*ũ* = (0,171053; − 0,320581; 1), *d* = *R*ᵀ*K*⁻¹*ũ* = (0,171053; 1,026316; − 0,222368). 3) Baş, ayağın tam üstündedir: *X* = 1, *Y* = 6. *λ* *d*ₓ = 1 ⇒ *λ* = 5,8461; denetim `λ d_y = 6,0000`. 4) *Z* = 3 − 5,8461·0,222368 = 1,7000 m. Bu yöntem iki varsayıma dayanır: ayak zeminde ve kişi dik. İkisi de bozulursa ölçüm bozulur (derinlik kaybı).
3. **Milimetreden piksele.** Bir IP kameranın lensi *f* = 2,8 mm; sensör genişliği 5,37 mm (varsayım); görüntü 1920 piksel genişliğinde. *f*ₓ'i ve yatay görüş alanını hesapla. **Cevap:**  Piksel aralığının tersi *m*ₓ = 1920/5,37 = 357,54 piksel/mm. *f*ₓ = *m*ₓ*f* = 357,54·2,8 = 1001,12 piksel. Görüş alanı milimetreyle: 2 arctan(5,37/(2·2,8)) = 2 arctan(0,9589) = 87,60°. Pikselle aynı: 2 arctan(960/1001,12) = 87,60°. Oran birimsizdir; iki yol aynı sonucu verir. Gerçek kamerada *f*ₓ kalibrasyonla bulunur (Ders 4.3); etiket değeri yalnız başlangıçtır.

**Yazı fikri.** Başlık: "Tavandaki kamera zemini nasıl görür? Bir pikselden metreye". Üç şekil: (1) karanlık oda ve sanal düzlem (Şekil 1), (2) yükseklik ve eğimden *R*, *t* (Şekil 4), (3) zemin ızgarası, ufuk ve bir kişinin görüntüsü (Şekil 5).

## Konu 2: Lens bozulması modelleri

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0001](0001-delikli-kamera-ic-ve-dis-parametreler.html)): `f_x = f_y = 800`, *c*ₓ = 320, `c_y = 240`, çarpıklık 0. (*u*, *v*) = (720, 440) pikseli hangi normalleştirilmiş noktaya, hangi ışına karşılık gelir?

**Soru 2.** Soru 2 ([Ders 0001](0001-delikli-kamera-ic-ve-dis-parametreler.html)): Delikli kamera 3B bir doğruyu görüntüde neye götürür? Neden?

**Soru 3.** Soru 3 ([Aşama 1, Ders 0004](../../asama-1/lessons/0004-kosul-sayisi-ve-en-kucuk-kareler.html)): *Dk* = *d* aşırı belirli bir sistem. En küçük kareler çözümü nedir? Ne zaman kötü koşullanır?

### Neden gerekli

Ders 0001'deki delikli kamera (pinhole) modeli bir idealdir. Gerçek kamerada ışık bir noktadan değil, cam merceklerden geçer. Mercekler ışını tam *r* = *f* tan *θ* kuralıyla kırmaz. Sonuç: düz kenarlar görüntüde eğrilir. Bu sapmaya lens bozulması (lens distortion) denir.

- **Büyüklüğü küçük değildir.** Bu dersin örnek kamerasında (OpenCV'nin `left*.jpg` görüntüleri, 640×480) sol üst köşe pikseli, bozulma giderilince 56,9 piksel yer değiştirir (koddaki 3. bölüm: (0, 0) → (−46,5; −32,9)).
- **Geometri hesabını bozar.** Homografi (Ders 0012), kalibrasyon (Ders 0013), stereo (Ders 0018) ve demet ayarı (Ders 0022) delikli modeli varsayar. Bozulma giderilmezse kenardaki her ölçüm birkaç piksel kayar. Bölüm 6'da doğrusal bir model (homografi) ham köşelere ortalama 1,28 px artıkla uyar; düzeltilmiş köşelere 0,31 px ile.
- **IP kameralarda daha ağırdır.** Geniş açılı güvenlik kameraları 100°-180° görür. Bu açıda fıçı bozulması belirgindir; 180°'de delikli model hiç çalışmaz. Balıkgözü (fisheye) modeli gerekir.
- **Gerçek zamanlı çalışır.** Her kare düzeltilecekse yöntem önemlidir. Haritayı bir kez kurmak bu makinede kare süresini 1920×1080'de yaklaşık 17-19 ms'den 1,3-9,6 ms'ye indirir; süre makinenin yüküne bağlıdır (bölüm 8).

Bu derste kamera karesi yerine OpenCV örnek görüntüsü kullanılır (`asama-4/veri/opencv/`). Kalibrasyon değerleri hazırdır: `left_intrinsics.yml`. Kalibrasyonun kendisi Ders 0013'tedir.

### Sezgi

Delikli kamerada optik eksenle *θ* açısı yapan ışın, görüntüde ana noktadan *r* = *f* tan *θ* uzağa düşer. *θ* 90°'ye yaklaşınca tan *θ* sonsuza gider. Geniş açılı bir lens bu yüzden kenardaki ışınları "sıkıştırmak" zorundadır: aksi hâlde sınırlı boyuttaki sensöre sığmazlar. Sıkıştırma, kenardaki noktaları merkeze doğru çeker. Buna fıçı bozulması (barrel distortion) denir. Ters yöndeki itme yastık bozulmasıdır (pincushion distortion).

![Delikli kamerada ideal görüntü noktası ve fıçı bozulmalı gerçek nokta](gorsel/k2-sek-01.png)

*Şekil 1. Mavi: delikli modelin ışını; görüntüde ana noktadan *r* = *f* tan *θ* uzağa düşer. Turuncu kesikli: fıçı bozulmalı lensin gerçek ışını; nokta merkeze daha yakındır (`r_d < r`). Bozulma modeli *r*'den `r_d`'ye giden fonksiyondur.*

Aşağıdaki PNG üç bozulma türünü düzgün bir ızgara üzerinde gösterir. Gri: ideal ızgara. Mavi: bozulmuş ızgara. Fıçıda çizgiler dışa doğru şişer; merkezden geçenler düz kalır. Yastıkta içe doğru göçer. Teğetsel bozulma simetriyi bozar: bir kenar diğerinden uzun olur.

![Fıçı, yastık ve teğetsel bozulmanın düzgün ızgaraya etkisi](gorsel/k2-sek-02.png)

*Şekil 2. Normalleştirilmiş koordinatta [−0,6; 0,6]² ızgarası. Sol: *k*₁ = −0,3. Orta: *k*₁ = +0,3. Sağ: *p*₁ = *p*₂ = 0,03 (gerçek lenste *p* değerleri 17-100 kat küçüktür; burada etkiyi görmek için büyütüldü).*

İkinci sezgi: bozulma görüntüye değil, ışına bağlıdır. Model normalleştirilmiş koordinatta yazılır. Görüntü boyutu değişince *K* değişir; bozulma katsayıları değişmez.

Üçüncü sezgi: bozmak kolay, geri almak zordur. Bozma bir polinomun hesaplanmasıdır. Geri alma, o polinomun kökünü bulmaktır. Görüntü düzeltirken bu zorluktan kaçmanın bir yolu vardır: çıktıdaki her pikselden geriye bakmak (bölüm 7).

### Matematik: adım adım

#### 1. Normalleştirilmiş görüntü koordinatları

Kamera koordinatındaki nokta `X_c = (X, Y, Z)`, *Z* > 0. Ders 0001'deki izdüşüm iki adımdır: önce perspektif bölme, sonra *K*.

![Türetme kartı: 1. Normalleştirilmiş görüntü koordinatları](gorsel/k2-tur-01.png)

*Türetme kartı: Normalleştirilmiş görüntü koordinatları (adımlar numaralı).*

Bozulma bu iki adımın *arasına* girer (SZ §2.1.6, denklem 2.77-2.79; OCV calib3d):

![Formül: (X, Y, Z) \xrightarrow{\ \text{bölme}\ } (x, y) \xrightarrow{\ \text{bozma}\ } (x_d, y_d) \xrightarrow{\ K\ } (u, v).](gorsel/k2-form-01.png)

Neden bu düzlem? Üç gerekçe. (1) Bozulma lensin özelliğidir; çözünürlükten ve piksel boyundan bağımsız olmalıdır. (2) Bozulmanın simetri merkezi ana noktadır; normalleştirilmiş düzlemde orijine düşer. Bu bir varsayımdır; Zhang da aynı varsayımı yazar (ZH §3.3: "The center of the radial distortion is the same as the principal point"). (3) *r* = √(*x*² + *y*²) = tan *θ* olur; yani *r* doğrudan ışının açısına bağlıdır.

> **Sonuç: bozulmanın yeri.** Bozulma, ideal normalleştirilmiş (*x*, *y*)'yi gözlenen normalleştirilmiş `(x_d, y_d)`'ye götürür. Sonra *K* uygulanır. Görüntü yeniden boyutlanınca `f_x, f_y, c_x, c_y` ölçeklenir; bozulma katsayıları aynı kalır.

#### 2. Radyal bozulma: neden yalnız çift kuvvetler?

Lens döner simetriktir: optik eksen etrafında döndürülünce aynı kalır. Ayrıca eksenden geçen her düzleme göre ayna simetriktir. Bu iki varsayımdan bozulmanın biçimini türetelim. Bozulma bir fonksiyon olsun: `x_d = d(x)`, **x** = (*x*, *y*)ᵀ.

![Türetme kartı: 2. Radyal bozulma: neden yalnız çift kuvvetler?](gorsel/k2-tur-02.png)

*Türetme kartı: Radyal bozulma: neden yalnız çift kuvvetler? (adımlar numaralı).*

![Formül: \mathbf{x}_d = \big(1 + k_1 r^2 + k_2 r^4 + k_3 r^6\big)\,\mathbf{x}, \qquad r^2 = x^2 + y^2.](gorsel/k2-form-02.png)

Yarıçap cinsinden: `r_d = r (1 + k_1 r^2 + k_2 r^4 + k_3 r^6) = r + k_1 r^3 + k_2 r^5 + k_3 r^7`. Yalnız tek kuvvetler vardır. SZ (2.78) ve (6.59) aynı modeli *κ*₁, *κ*₂ ile yazar; ZH §3.3 de yalnız *k*₁, *k*₂ kullanır. *k*₃ geniş açı içindir.

**Fıçı mı yastık mı?** *k*₁ < 0 (ve küçük *r*) ise `r_d < r`: noktalar merkeze çekilir, fıçı. *k*₁ > 0 ise dışa itilir, yastık. Düz çizgiye etkisini görelim. *x* = *c* > 0 dikey doğrusunu al. Yalnız *k*₁ ile: `x_d = c (1 + k_1 (c^2 + y^2))`. *k*₁ < 0 iken |*y*| büyüdükçe `x_d` küçülür. Doğrunun ortası (*y* = 0) uçlarından daha dışta kalır: çizgi dışa şişer. Şekil 2'nin sol panelinde gördüğün budur.

**Katlanma (fold).** Model ancak `r_d (r)` artansa terslenebilir. Türev: `dr_d/dr = 1 + 3k_1 r^2 + 5k_2 r^4 + 7k_3 r^6`. Bu sıfıra inerse iki farklı ışın aynı piksele düşer. Yalnız *k*₁ < 0 ile sınır *r* < 1/√( − 3*k*₁) olur. Örnek kamerada türevin [0; 1,5] aralığındaki en küçük değeri 0,7532'dir; katlanma yoktur (bölüm 4 çıktısı). Kalibrasyon katsayıları görüntü dışında anlamsız olabilir: *k*₃ gibi yüksek terimler yalnız görülen yarıçap aralığında güvenilirdir.

> **Sonuç: radyal model.** Döner ve ayna simetrisi `x_d = g(r) x` verir. Pürüzsüzlük *g*'nin *r*²'nin polinomu olmasını ister: *g* = 1 + *k*₁*r*² + *k*₂*r*⁴ + *k*₃*r*⁶. *k*₁ < 0 fıçı, *k*₁ > 0 yastık. Terslenebilirlik koşulu: 1 + 3*k*₁*r*² + 5*k*₂*r*⁴ + 7*k*₃*r*⁶ > 0.

#### 3. Teğetsel bozulma: *p*₁, *p*₂

Gerçek lens tam simetrik değildir. Mercek elemanları ortak eksenden biraz kayabilir (merkezden kayma, decentering). Lens grubu sensöre tam paralel olmayabilir (lens-sensör eğikliği). İkisi de döner simetriyi bozar. SZ §2.1.6 bunu "tangential distortions and decentering distortions (Slama 1980)" diye anar ve kitapta işlemez. OpenCV modelinde bu etki iki katsayıyla yazılır (OCV calib3d):

![Formül: \Delta x = 2p_1xy + p_2\,(r^2 + 2x^2), \qquad \Delta y = p_1\,(r^2 + 2y^2) + 2p_2xy.](gorsel/k2-form-03.png)

Bu terimin yapısını anlamak için vektör biçimine çevirelim. **q** = (*p*₂, *p*₁)ᵀ tanımla.

![Türetme kartı: 3. Teğetsel bozulma: p₁, p₂](gorsel/k2-tur-03.png)

*Türetme kartı: Teğetsel bozulma: p₁, p₂ (adımlar numaralı).*

![Radyal ve teğetsel yer değiştirme bileşenleri](gorsel/k2-sek-03.png)

*Şekil 3. Sol: radyal bozulma noktayı yalnız ana noktadan geçen doğru boyunca kaydırır. Sağ: "teğetsel" adlı terim aslında iki bileşenlidir; radyal payı teğetsel payın 3 katı ağırlıklıdır. Her iki pay da *r*² ile büyür; yönü **q**'ya bağlıdır, simetrik değildir.*

> **Sonuç: teğetsel terim.** Δ = *r*²**q** + 2(**q**·**x**)**x**, **q** = (*p*₂, *p*₁). Adı "teğetsel" olsa da radyal payı 3*r*²(**q**·**ê**), teğetsel payı *r*²(**q**·**t̂**)'dir. Kaynağı merkezden kayma ve lens-sensör eğikliğidir. Örnek kamerada *p*₁ = 0,00178, *p*₂ = −0,00028: görüntü içinde teğetsel yer değiştirme, radyal yer değiştirmeden yaklaşık 30-40 kat küçük.

#### 4. Brown-Conrady modelinin tam yazımı ve OpenCV katsayı sırası

Radyal ve teğetsel terimleri topla. Bu birleşik modele Brown-Conrady modeli denir. OpenCV'nin 5 katsayılı biçimi (OCV calib3d; kaynak notu bu formülü doğrulama listesine koyar):

![Formül: \begin{aligned} r^2 &= x^2 + y^2,\\ x_d &= x\,(1 + k_1r^2 + k_2r^4 + k_3r^6) + 2p_1xy + p_2\,(r^2 + 2x^2),\\ y_d &= y\,(1 + k_1r^2 + k_2r^4 + k_3r^6) + p_1\,(r^2 + 2y^2) + 2p_2xy,\\ u &= f_x x_d + s\,y_d + c_x, \qquad v = f_y y_d + c_y. \end{aligned}](gorsel/k2-form-04.png)

**Katsayı sırası.** OpenCV `distCoeffs` dizisi şöyledir:

![Formül: (k_1,\ k_2,\ p_1,\ p_2\ [,\ k_3\ [,\ k_4, k_5, k_6\ [,\ s_1, s_2, s_3, s_4\ [,\ \tau_x, \tau_y]]]]).](gorsel/k2-form-05.png)

*k*₃ üçüncü değil, *beşinci* sıradadır. Tarihsel neden: ilk sürümler yalnız 4 katsayı kullanıyordu; *k*₃ sonra eklendi. 8 katsayıda radyal çarpan rasyonel olur: (1 + *k*₁*r*² + *k*₂*r*⁴ + *k*₃*r*⁶)/(1 + *k*₄*r*² + *k*₅*r*⁴ + *k*₆*r*⁶). 12 katsayı ince prizma (thin prism) terimlerini *s*₁..*s*₄ ekler. 14 katsayı sensör eğikliğini `τ_x, τ_y` ile ayrı bir dönme olarak modeller. Bu derste 5 katsayı yeterlidir.

**Yön uyarısı.** Bu model ideal noktadan bozulmuş noktaya gider (ileri yön). SZ §2.1.6 dipnot 4 ve §6.3.5 dipnot 13, bazı kaynakların ters yönü kullandığını yazar: *x* = *x̂*(1 + *κ*₁*r̂*² + …). İki yönün katsayıları aynı değildir; birinden diğerine kopyalanamaz.

**Kaynakta yazım hatası.** SZ (2.79) `x_s = fx′_c + c_x` yazar. Önceki denklemde bozulmuş nokta `x̂_c` diye tanımlıdır; doğrusu `x_s = fx̂_c + c_x`'tir.

**Doğrulama.** Koddaki 2. bölüm bu formülü NumPy ile yazar. 1000 rastgele noktada `cv2.projectPoints` ile en büyük fark 1,14×10⁻¹³ pikseldir. *p*₁ ile *p*₂ yer değiştirince fark 1,796 piksele çıkar: sıra hatası sessiz ama ölçülebilir bir hatadır.

> **Sonuç: tam model.** `x_d = x g(r) + 2p_1 xy + p_2 (r^2 + 2x^2)`, `y_d = y g(r) + p_1 (r^2 + 2y^2) + 2p_2 xy`, *g* = 1 + *k*₁*r*² + *k*₂*r*⁴ + *k*₃*r*⁶. OpenCV sırası (*k*₁, *k*₂, *p*₁, *p*₂, *k*₃). Model ideal → bozulmuş yöndedir.

#### 5. Geniş açılı IP kamera: balıkgözü modeli

Delikli modelde *r* = *f* tan *θ*. Bu model 180° görüş alanını (FOV) hiçbir sonlu sensöre sığdıramaz: *θ* → 90° iken *r* → ∞. Polinom düzeltmesi bunu kurtaramaz; çünkü sapma artık "küçük bir düzeltme" değildir. Balıkgözü lensler ilk yaklaşımda açıyı doğrudan yarıçapa çevirir (SZ §2.1.6, Xiong ve Turkowski 1997):

![Formül: r = f\,\theta \qquad \text{(eşit uzaklıklı izdüşüm, equidistant projection)}.](gorsel/k2-form-06.png)

Burada *θ* = 90° için *r* = *fπ*/2 sonludur; 180° görüş bir daireye sığar. Aynı *f* = 300 piksel ve 400 piksel yarı genişlikte delikli model arctan(400/300) = 53,1° yarı açı görür; eşit uzaklıklı model 400/300 radyan = 76,4° görür (bölüm 9 çıktısı).

**Kannala-Brandt polinomu.** Gerçek balıkgözü tam eşit uzaklıklı değildir. OpenCV'nin `cv2.fisheye` modülü açıya bir polinom uygular (OCV fisheye; kaynak notu: 4 katsayı):

![Türetme kartı: 5. Geniş açılı IP kamera: balıkgözü modeli](gorsel/k2-tur-04.png)

*Türetme kartı: Geniş açılı IP kamera: balıkgözü modeli (adımlar numaralı).*

Bütün *k*ᵢ = 0 ise `r_d = θ`: tam eşit uzaklıklı model. Katsayılar bu temel eğriden sapmayı yakalar. Dikkat: `cv2.fisheye` modelinde *k*₁..*k*₄ açı polinomunun katsayılarıdır; standart modeldeki *k*₁, *k*₂ ile aynı anlamı taşımaz. `D` dizisi 4 elemanlıdır; teğetsel terim yoktur.

**Kannala-Brandt delikli modeli taklit edebilir mi?** Delikli model `r_d = tan θ` ister. Taylor açılımı: tan *θ* = *θ* + (1/3)*θ*³ + (2/15)*θ*⁵ + (17/315)*θ*⁷ + (62/2835)*θ*⁹ + … Öyleyse *k* = (1/3, 2/15, 17/315, 62/2835) seçilirse KB, delikli modelin ilk beş terimini verir. Bölüm 9 çıktısı: 40°'de 0,8389 / 0,8391; 60°'de 1,7056 / 1,7321; 85°'de 5,14 / 11,43. Dar açıda iki model birbirine uyar; 90°'ye yaklaşınca tan *θ*'nın tekilliği hiçbir polinomla yakalanamaz.

> **Sonuç: balıkgözü.** Delikli: *r* = *f* tan *θ*, 180° imkânsız. Eşit uzaklıklı: *r* = *fθ*. Kannala-Brandt: `θ_d = θ(1 + k_1 θ^2 + k_2 θ^4 + k_3 θ^6 + k_4 θ^8)`, `x_d = (θ_d/r)x`. OpenCV'de `cv2.fisheye`, 4 katsayı.

#### 6. Tersi: kapalı biçim yok, yineleme var

Görüntüde bir köşe bulduk: `(x_d, y_d)` biliniyor. İdeal (*x*, *y*) gerekli. Yalnız radyal modelde bile denklem şudur:

![Formül: r_d = r + k_1r^3 + k_2r^5 + k_3r^7.](gorsel/k2-form-07.png)

![Türetme kartı: 6. Tersi: kapalı biçim yok, yineleme var](gorsel/k2-tur-05.png)

*Türetme kartı: Tersi: kapalı biçim yok, yineleme var (adımlar numaralı).*

**Sabit nokta yinelemesi.** İleri modeli yeniden düzenle: `x_d = g(r) x + Δ(x)` ise

![Formül: \mathbf{x} = \frac{\mathbf{x}_d - \boldsymbol{\Delta}(\mathbf{x})}{g(r)} \quad\Longrightarrow\quad \mathbf{x}^{(n+1)} = \frac{\mathbf{x}_d - \boldsymbol{\Delta}(\mathbf{x}^{(n)})}{g(r^{(n)})}, \qquad \mathbf{x}^{(0)} = \mathbf{x}_d.](gorsel/k2-form-08.png)

OpenCV `undistortPoints` tam bu adımı uygular (koddaki 3. bölüm: NumPy 5 yineleme ile fark 3,33×10⁻¹⁶).

**Neden yakınsar, ne hızla?** Yalnız radyal durumda tek boyutlu inceleyelim. Yineleme *r*ₙ₊₁ = *φ*(*r*ₙ), `φ(r) = r_d/g(r)`.

![Türetme kartı: 6. Tersi: kapalı biçim yok, yineleme var](gorsel/k2-tur-06.png)

*Türetme kartı: Tersi: kapalı biçim yok, yineleme var (adımlar numaralı).*

Örnek kamerada (0, 0) pikseli için *r*\* = 0,8816, *L* = 0,1861. Ölçülen oran 0,1815'e oturur (bölüm 4). Küçük fark teğetsel terimden gelir: *p*₁ = *p*₂ = 0 alınınca ölçülen oran 0,1799 olur ve bu durumun kuramsal *L* = 0,1799 değerine birebir oturur. 5 yineleme sonra en büyük hata 0,0060 pikseldir; 10 yineleme sonra en büyük hata yaklaşık 2×10⁻⁶ piksel, medyan 10⁻⁹ pikseldir.

**OpenCV varsayılanı.** OpenCV 5.1.0 belgesi `undistortPoints` için açıkça yazar: varsayılan ölçüt tam 5 yinelemedir ve yakınsama denetlenmez; 0,01 eşiği kullanılmaz. Kaynak notundaki "varsayılan yineleme sayısı" sorusunun cevabı budur; bölüm 3 bunu sayıyla doğrular. Güçlü bozulmada `criteria=(COUNT+EPS, 20, 1e-6)` ver. `cv2.fisheye.undistortPoints` ise varsayılan olarak (MAX\_ITER+EPS, 10, 1e-8) kullanır; eşiği açı (radyan) üzerindedir. `P` verilmezse çıktı normalleştirilmiş koordinattır; `P=K` verilirse piksel.

> **Sonuç: ters bozulma.** Genel kapalı biçim yoktur (7. derece polinom, teğetselle bağlı sistem). Sabit nokta yinelemesi `x ← (x_d − Δ(x))/g(r)` doğrusal hızla yakınsar; oran *L* = |*rg*′(*r*)/*g*(*r*)|. OpenCV varsayılanı 5 yinelemedir.

#### 7. Bozulma giderme haritası: `initUndistortRectifyMap` + `remap`

Görüntüyü düzeltirken her piksel için ters bozma gerekir mi? Hayır. Yöntem ters eşlemedir (backward warping).

![Türetme kartı: 7. Bozulma giderme haritası: initUndistortRectifyMap + remap](gorsel/k2-tur-07.png)

*Türetme kartı: Bozulma giderme haritası: initUndistortRectifyMap + remap (adımlar numaralı).*

İleri eşleme (kaynaktan çıktıya) kullanılsaydı iki sorun olurdu: (1) ters bozma gerekirdi, (2) çıktıda boş delikler ve üst üste binen pikseller kalırdı. Ters eşleme her çıktı pikseline tam bir değer verir ve yalnız ileri modeli kullanır.

![Ters eşleme hattı: çıktı pikselinden kaynak pikseline](gorsel/k2-sek-04.png)

*Şekil 4. Ters eşleme. İlk dört adım yalnız *K*, *D*, *K*′ ve görüntü boyutuna bağlıdır; sonuç iki dizi (`map1`, `map2`) olarak saklanır. Her karede yalnız son adım (`remap`) çalışır.*

**Haritayı her karede yeniden hesaplama.** İlk dört adımın çıktısı kareye bağlı değildir. Kamera ve lens değişmedikçe harita sabittir. `cv2.undistort` ise her çağrıda haritayı yeniden kurar. Bölüm 8 ölçümü (bu makine, 16 iş parçacığı, medyan): 1920×1080'de `undistort` 19,16 ms, hazır haritayla `remap` 4,31 ms. 640×480'de 2,33 ms ve 0,26 ms. Haritayı OpenCV ile kurmak 1920×1080'de 2,91 ms, NumPy ile 241 ms sürer; bir kez yapılınca önemsizdir. Süreler makinenin yüküne göre birkaç kat oynar. Bu makinede dokuz çalıştırmada 1920×1080 `remap` süresi 1,3 ile 9,6 ms arasında, `undistort` süresi 16,8 ile 19,2 ms arasında kaldı. Hazır harita her çalıştırmada daha hızlıydı; oran 1,8 ile 15 kat arasında değişti. Tek sayıya güvenme; kendi donanımında birkaç kez ölç.

**Harita türü.** `CV_32FC1`: iki ayrı float dizisi. `CV_16SC2`: tam sayı konum + kesirli kısım tablosu; bellekte daha küçüktür. OpenCV belgesi sabit noktalı haritayı hızlı diye önerir; bu makinede ölçülen sonuç tersidir (640×480: 0,26 ms float, 0,46 ms 16SC2; 1920×1080: 4,31 ms ve 7,14 ms; bütün çalıştırmalarda 16SC2 daha yavaştı). Kesirli kısım 1/32 piksele yuvarlandığından çıktı en çok 4 gri düzey farklıdır. Sonuç: kendi donanımında ölç.

> **Sonuç: harita.** Ters eşleme: çıktı pikseli → *K*′⁻¹ → ileri bozma → *K* → kaynak konumu. Harita bir kez kurulur; her karede yalnız `remap`. NumPy haritası `initUndistortRectifyMap` ile birebir aynıdır (en büyük fark 0).

#### 8. `getOptimalNewCameraMatrix` ve `alpha`

Fıçı bozulması giderilince kaynak görüntünün kenarları dışa doğru açılır; köşeler en çok uzar. Düzeltilmiş kaynak alanı artık dikdörtgen değildir (Şekil 5). Çıktı dikdörtgeni nereye konmalı? İki uç seçenek var:

- **`alpha = 0`:** çıktıdaki her piksel kaynakta geçerli bir yere düşer. Siyah kenar yoktur; ama kaynağın köşeleri kırpılır.
- **`alpha = 1`:** kaynağın her pikseli çıktıda görünür. Hiçbir şey kırpılmaz; ama kaynağın dışına düşen çıktı pikselleri siyah kalır.

![Düzeltilmiş kaynak alanı, alpha sıfır iç dikdörtgen ve alpha bir dış dikdörtgen](gorsel/k2-sek-05.png)

*Şekil 5. Mavi alan: kaynak görüntünün düzeltilmiş düzlemdeki izi. `alpha = 0` en büyük iç dikdörtgeni, `alpha = 1` en küçük dış dikdörtgeni çıktıya yayar. Ara değerler ikisinin doğrusal karışımıdır.*

**Yöntem (NumPy ile yeniden kurup doğruladık).**

![Türetme kartı: 8. getOptimalNewCameraMatrix ve alpha](gorsel/k2-tur-08.png)

*Türetme kartı: getOptimalNewCameraMatrix ve alpha (adımlar numaralı).*

Bu yeniden kurulum OpenCV 5.1.0 çıktısıyla birebir aynıdır (bölüm 7: fark 0). Not: `f′_x ≠ f′_y` çıkabilir (*α* = 0 için 479,79 ve 503,85); yani düzeltilmiş görüntünün pikselleri kare olmayabilir. Örnek kamerada: *α* = 0 iken siyah piksel %0,03, görünen kaynak %95,73; *α* = 1 iken siyah %5,30, görünen kaynak %99,99. *α* = 0'da kalan %0,03 siyah, ızgaranın 9×9 seyrekliğinden gelir.

Hangisini seçmeli? Nesne algılama modeli siyah kenarı nesne sanabilir ve kenar dolgusuna alışkın değildir: genelde *α* = 0. Ölçüm ve geometride görüş alanı kaybı istenmez: *α* = 1 ya da arada bir değer. Döndürülen `validPixROI`, *α* = 1 görüntüsünde tamamen geçerli bölgeyi verir.

![Ham kare, alpha sıfır ve alpha bir ile düzeltilmiş kare](gorsel/k2-sek-06.png)

*Şekil 6. Sol: ham `left12.jpg`; kırmızı noktalar satranç köşeleri, camgöbeği doğrular dizinin uç köşelerini birleştirir. Köşeler doğrudan sapar. Orta: *α* = 0, siyah yok, köşeler kırpılmış. Sağ: *α* = 1, bütün kaynak görünür, kenarlarda siyah eğri bölgeler var.*

#### 9. Düz çizgi testi ve çekül doğrusu yöntemi

Hatırla soru 2: delikli model doğruyu doğruya götürür. Öyleyse sahnede düz olduğunu bildiğin kenarların görüntüdeki eğriliği, bozulmanın doğrudan ölçüsüdür. Satranç tahtasının her satırı ve sütunu düz bir doğrudur. 9×6 iç köşe 6 satır, 9 sütun, görüntü başına 15 doğru verir.

![Türetme kartı: 9. Düz çizgi testi ve çekül doğrusu yöntemi](gorsel/k2-tur-09.png)

*Türetme kartı: Düz çizgi testi ve çekül doğrusu yöntemi (adımlar numaralı).*

Sonuç (bölüm 5, 13 görüntü, 195 doğru): ham köşelerde RMS 0,685 px; düzeltilmiş köşelerde 0,152 px. Oran 4,5. Eşik "sonra < 0,2 px ve oran > 4" geçti. Kalan 0,15 px köşe tespitinin gürültüsü ve kalibrasyonun kendi hatasıdır (dosyadaki ortalama yeniden izdüşüm hatası 0,39 px). Düzeltmeden sonra en kötü iki görüntü `left02.jpg` ve `left13.jpg`'dir; kalibrasyon dosyasında da en yüksek görüntü başına hatalardan ikisi bunlardır.

**Çekül doğrusu (plumb-line) yöntemi.** Düzlüğü yalnız ölçmekle kalma; bozulmayı ondan kestir (SZ §6.3.5; Alıştırma 6.10). *K*'yı bilinen say, yalnız *k*₁ bilinmesin. *k*₁'i değiştir, köşeleri düzelt, düzlük RMS'ini hesapla; en küçük RMS'i veren *k*₁'i seç. Sonuç: *k*₁ = −0,2718, RMS 0,154 px (bölüm 5). Kalibrasyonun tam radyal eğrisine (*k*₁, *k*₂, *k*₃) *r* ≤ 0,8 aralığında en yakın tek *k*₁ ise −0,2297'dir. İkisi aynı değildir. Bunun nedeni koşullanma değildir. Tek katsayılı model eksik terimleri (*k*₂, *k*₃) soğurur; sonuç verinin hangi yarıçaplarda olduğuna bağlıdır. Çekül kestirimi köşelerin bulunduğu yarıçaplara göre ağırlıklanır; ikinci değer [0; 0,8] aralığına düzgün ağırlıkla uydurulmuştur. Hatırla soru 3'teki koşullanma ise üç katsayılı modelde görünür: aynı aralıkta *r*², *r*⁴, *r*⁶ sütunlarının koşul sayısı 71, *D*ᵀ*D*'ninki 5080'dir (bölüm 5). Bu yüzden *k*₁, *k*₂, *k*₃ tek tek değil, birlikte anlamlıdır.

#### 10. Bozulma kalibrasyonda neden ayrı bir adımdır?

DLT (doğrudan doğrusal dönüşüm, Ders 0012) izdüşüm matrisini doğrusal bir sistemle bulur. Bunun nedeni şudur. *P*'nin satırları **p**₁ᵀ, **p**₂ᵀ, **p**₃ᵀ olsun; *a* = **p**₁ᵀ*X̃*, *b* = **p**₂ᵀ*X̃*, *c* = **p**₃ᵀ*X̃*. Delikli modelde *x* = *a*/*c*. Paydayı çarpınca *x* *c* − *a* = 0: bu, *P*'nin 12 elemanında doğrusaldır. Her nokta iki doğrusal denklem verir; SVD ile çözülür.

Şimdi bozulmayı ekle (kısa olsun diye *K* = *I* ve yalnız *k*₁):

![Türetme kartı: 10. Bozulma kalibrasyonda neden ayrı bir adımdır?](gorsel/k2-tur-10.png)

*Türetme kartı: Bozulma kalibrasyonda neden ayrı bir adımdır? (adımlar numaralı).*

Geometrik yorum: projektif dönüşüm doğruyu doğruya götürür; bozulma doğruyu eğer. Hiçbir 3×4 (ya da düzlem için 3×3) matris eğriliği üretemez. Bölüm 6 bunu ölçer: en iyi homografi ham köşelere ortalama 1,278 px artıkla uyar; düzeltilmiş köşelere 0,305 px ile.

Zhang bu yüzden kalibrasyonu adımlara böler (ZH §3.3-3.4): (1) bozulmayı yok sayıp iç ve dış parametreleri kapalı biçimde bul (bozulma küçük varsayılır). (2) Bu parametrelerle ideal pikselleri hesapla; `ŭ − u = (u − u_0)[k_1 r^2 + k_2 r^4]` (ZH denklem 11-12) *k*'da *doğrusaldır*; *k* = (*D*ᵀ*D*)⁻¹*D*ᵀ*d* (ZH denklem 13). (3) Bütün parametreleri Levenberg-Marquardt ile birlikte iyileştir (ZH denklem 14). Ayrıntı Ders 0013'tedir. SZ §2.1.6 ince bir noktayı da ekler: bozulma *K* ile perspektif bölme arasında olduğu için *K*'yı bir dönmeyle üst üçgen biçime getirip dönmeyi dış parametreye katma hilesi artık genel olarak geçerli değildir.

> **Sonuç: ayrı adım.** Bozulmayla izdüşüm denklemi *P*'de kübik, *k*₁ ile çarpımlıdır; DLT'nin doğrusal sistemi kurulamaz. Önce bozulmasız doğrusal çözüm, sonra (diğerleri sabitken doğrusal olan) *k* kestirimi, en sonda birlikte doğrusal olmayan iyileştirme.

### Elle örnek: bir noktayı boz, sonra geri al

Kamera: `f_x = f_y = 800`, *c*ₓ = 320, `c_y = 240`. Bozulma: *k*₁ = −0,2, *k*₂ = 0,05, *p*₁ = 0,001, *p*₂ = −0,002, *k*₃ = 0. Nokta: `X_c = (1; 0,5; 2)`.

#### İleri yön

![Türetme kartı: İleri yön](gorsel/k2-tur-11.png)

*Türetme kartı: İleri yön (adımlar numaralı).*

Kod (bölüm 1) aynı sayıları verir; `cv2.projectPoints` ile fark 0.

#### Ters yön: ilk yineleme

![Türetme kartı: Ters yön: ilk yineleme](gorsel/k2-tur-12.png)

*Türetme kartı: Ters yön: ilk yineleme (adımlar numaralı).*

Kuramsal oran (bölüm 6): *L* = |2*k*₁*r*² + 4*k*₂*r*⁴|/*g* = | − 0,125 + 0,01953125|/0,94238281 = 0,10546875/0,94238281 = 0,1119. Koddaki hatalar 0,03347 → 0,003804 → 0,0004428 → 0,00005167; ardışık oranlar 0,114; 0,116; 0,117. Oran 0,112'ye yakındır; küçük fark teğetsel terimden gelir. 5 yinelemede hata 7×10⁻⁷'ye iner: bu, 800 piksellik odakta 0,0006 piksel demektir.

### Kod: sıfırdan ve OpenCV ile karşılaştırma

Dosya: `asama-4/kod/0002_lens_bozulmasi.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0002_lens_bozulmasi.py`. Yalnız CPU, yaklaşık 20-30 saniye. Tohum sabit (`default_rng(0)`). Ortam: Python 3.12, NumPy 2.5.5, SciPy 1.18.1, OpenCV contrib 5.1.0, Matplotlib 3.11.2. Veri: `asama-4/veri/opencv/` altındaki `left01..14.jpg`, `left_intrinsics.yml`, `building.jpg`; dosya yoksa kod indirme adresini yazar.

Kod dokuz bölümdür. Her bölümün ne yaptığı:

- **Yardımcılar.** `bozma` 5 katsayılı Brown-Conrady formülüdür; bölüm 4'teki denklemin satır satır karşılığıdır. `piksele` ve `normale` *K* ve *K*⁻¹'dir. `ters_bozma` sabit nokta yinelemesidir; `gecmis=True` her adımı saklar. `ters_newton` aynı denklemi Newton yöntemiyle çözer; Jacobian elle türetilmiştir (`∂x_d/∂x = g + 2x^2 ġ + 2p_1 y + 6p_2 x` vb., *ġ* = *dg*/*d*(*r*²)). Newton karesel yakınsar; "gerçek" çözüm olarak kullanılır. `kb_bozma` ve `kb_theta` Kannala-Brandt'ın ileri ve ters (Newton) hâlidir. `rms_duzluk` her nokta grubuna SVD ile doğru uydurur. `sure_olc` ısınma + 100 tekrar + medyan ölçer.
- **Bölüm 1-2.** Elle örneği adım adım yazdırır; `projectPoints` ile karşılaştırır. Sonra gerçek kalibrasyonla 1000 rastgele noktada aynı karşılaştırmayı yapar; *p*₁, *p*₂ yer değiştirince farkı ölçer.
- **Bölüm 3-4.** Görüntünün her yerine 33×25 ızgara koyar. Newton çözümünü referans alır; 1, 2, 3, 5, 10, 20 yinelemedeki hatayı ve `undistortPoints`'in varsayılan ve sıkı ölçütlü sonucunu karşılaştırır. Köşe pikselinde kuramsal *L* ile ölçülen oranı yan yana koyar; katlanma için türevin en küçük değerini arar.
- **Bölüm 5-6.** 13 satranç görüntüsünde köşeleri bulur (`findChessboardCorners` + `cornerSubPix`; ayrıntısı Ders 0013). Düzlük RMS'ini düzeltmeden önce ve sonra hesaplar. `minimize_scalar` ile çekül doğrusu *k*₁'ini bulur; *r*², *r*⁴, *r*⁶ sütunlarının koşul sayısını yazar. Her görüntüye en küçük kareler homografisi (`findHomography(..., 0)`) uydurup artığı ölçer.
- **Bölüm 7-8.** NumPy ters eşleme haritasını `initUndistortRectifyMap` ile karşılaştırır; `getOptimalNewCameraMatrix`'i yeniden kurar; siyah ve görünür piksel oranlarını sayar. Süreleri 640×480 ve 1920×1080'de ölçer. 1920×1080 için *K*'nın ilk iki satırı ölçek oranıyla çarpılır; *D* aynı kalır (sezgi bölümü).
- **Bölüm 9.** KB'yi `fisheye.distortPoints` ve `fisheye.undistortPoints` ile karşılaştırır. tan *θ* açılımının tablosunu basar. `building.jpg`'yi yatay 120° görüşlü delikli kamera sayar; KB ile sentetik balıkgözü kare üretir; `fisheye.initUndistortRectifyMap` ile geri düzeltir ve PSNR ölçer.

```
"""Ders 0002 — Lens bozulması modelleri.

Bölümler:
  1. Elle örnek: bir noktanın Brown-Conrady ile bozulması; cv2.projectPoints ile karşılaştırma
  2. Model ve katsayı sırası: rastgele 3B noktalarda NumPy bozma ile cv2.projectPoints; p1/p2 yer değişimi
  3. Ters: sabit nokta yinelemesi; cv2.undistortPoints (varsayılan 5 yineleme ve yakınsayana kadar)
  4. Daralma oranı: kuramsal L ile ölçülen hata oranı; katlanma yarıçapı
  5. Düz çizgi testi (OpenCV örnek satranç görüntüleri): bozulmuş ve düzeltilmiş köşeler; çekül doğrusu ile k1
  6. DLT (homografi) bozulmayı soğuramaz: ham ve düzeltilmiş köşelerde artık hata
  7. Bozulma giderme haritası: NumPy harita ile cv2.initUndistortRectifyMap; getOptimalNewCameraMatrix ve alpha
  8. Kare başına süre: harita her karede ve harita bir kez
  9. Balıkgözü (Kannala-Brandt): NumPy ile cv2.fisheye; tan(theta) açılımı; sentetik balıkgözü görüntüsü
Bu derste kamera karesi yerine OpenCV örnek görüntüleri kullanılır (asama-4/veri/opencv).
Yalnız CPU, yaklaşık 20-30 saniye. Tohum sabit.
"""
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf
KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri" / "opencv"
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=6, suppress=True)
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"


def veri_yolu(ad):
    """Örnek dosyanın yolunu döndürür; yoksa indirme adresini yazar ve çıkar."""
    yol = VERI / ad
    if not yol.exists():
        print(f"{yol} yok. İndir: {ADRES}{ad}")
        sys.exit(1)
    return yol


# ---------------------------------------------------------------- model
def bozma(x, y, D):
    """Brown-Conrady (OpenCV 5 katsayı): normalleştirilmiş (x, y) -> bozulmuş (xd, yd).
    D = (k1, k2, p1, p2, k3)."""
    k1, k2, p1, p2, k3 = D
    r2 = x * x + y * y
    radyal = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    xd = x * radyal + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radyal + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return xd, yd


def piksele(x, y, K):
    """Normalleştirilmiş koordinat -> piksel (çarpıklık dahil)."""
    return K[0, 0] * x + K[0, 1] * y + K[0, 2], K[1, 1] * y + K[1, 2]


def normale(u, v, K):
    """Piksel -> normalleştirilmiş koordinat (çarpıklık 0 varsayılır)."""
    return (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]


def ters_bozma(xd, yd, D, n_yineleme, gecmis=False):
    """Sabit nokta yinelemesi (OpenCV undistortPoints ile aynı adım):
    x <- (xd - teğetsel(x)) / radyal(x). İlk tahmin x = xd."""
    k1, k2, p1, p2, k3 = D
    x, y = xd.copy(), yd.copy()
    iz = [(x.copy(), y.copy())]
    for _ in range(n_yineleme):
        r2 = x * x + y * y
        radyal = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x = (xd - dx) / radyal
        y = (yd - dy) / radyal
        iz.append((x.copy(), y.copy()))
    return (x, y, iz) if gecmis else (x, y)


def ters_newton(xd, yd, D, n_yineleme=20):
    """Aynı denklemin Newton çözümü (karşılaştırma için 'doğru' değer). Jacobian sayısal değil, kapalı."""
    k1, k2, p1, p2, k3 = D
    x, y = xd.copy(), yd.copy()
    for _ in range(n_yineleme):
        r2 = x * x + y * y
        g = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        dg = k1 + 2 * k2 * r2 + 3 * k3 * r2**2              # dg = d g / d(r2); d g / dx = 2 x dg
        fx, fy = bozma(x, y, D)
        fx, fy = fx - xd, fy - yd
        # Jacobian J = d(xd, yd) / d(x, y)
        a = g + x * dg * 2 * x + 2 * p1 * y + p2 * 6 * x
        b = x * dg * 2 * y + 2 * p1 * x + p2 * 2 * y
        c = y * dg * 2 * x + p1 * 2 * x + 2 * p2 * y
        d = g + y * dg * 2 * y + p1 * 6 * y + 2 * p2 * x
        det = a * d - b * c
        x = x - (d * fx - b * fy) / det
        y = y - (-c * fx + a * fy) / det
    return x, y


def kb_bozma(x, y, k):
    """Kannala-Brandt (cv2.fisheye): normalleştirilmiş ideal (x, y) -> bozulmuş (xd, yd)."""
    r = np.hypot(x, y)
    th = np.arctan(r)
    th2 = th * th
    thd = th * (1 + k[0] * th2 + k[1] * th2**2 + k[2] * th2**3 + k[3] * th2**4)
    olcek = np.where(r > 1e-12, thd / np.maximum(r, 1e-12), 1.0)
    return x * olcek, y * olcek


def kb_theta(thd, k, n_yineleme=20):
    """theta_d = theta (1 + k1 theta^2 + ...) denklemini Newton ile theta için çözer."""
    th = thd.copy()
    for _ in range(n_yineleme):
        t2 = th * th
        f = th * (1 + k[0] * t2 + k[1] * t2**2 + k[2] * t2**3 + k[3] * t2**4) - thd
        df = 1 + 3 * k[0] * t2 + 5 * k[1] * t2**2 + 7 * k[2] * t2**3 + 9 * k[3] * t2**4
        th = th - f / df
    return th


def rms_duzluk(nokta_gruplari):
    """Her nokta grubuna toplam en küçük kareler doğrusu (SVD) uydurur; dik uzaklıkların RMS ve en büyüğü."""
    e = []
    for L in nokta_gruplari:
        m = L.mean(0)
        _, _, vt = np.linalg.svd(L - m)
        e.append((L - m) @ vt[1])              # doğrunun normali = en küçük tekil vektör
    e = np.concatenate(e)
    return np.sqrt(np.mean(e**2)), np.abs(e).max()


def satir_sutun(c):
    """6x9 köşe dizisinden 6 satır ve 9 sütun doğrusu."""
    return list(c) + list(c.transpose(1, 0, 2))


def sure_olc(f, tekrar=100, isinma=5):
    """Isınma + tekrar + medyan (ms)."""
    for _ in range(isinma):
        f()
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t))


print(f"OpenCV {cv2.__version__}, NumPy {np.__version__}, iş parçacığı {cv2.getNumThreads()}")

# ================================================================ 1
print("\n=== 1. Elle örnek: bir noktanın bozulması ===")
K0 = np.array([[800.0, 0, 320], [0, 800, 240], [0, 0, 1]])
D0 = np.array([-0.2, 0.05, 0.001, -0.002, 0.0])     # k1, k2, p1, p2, k3
X0 = np.array([[1.0, 0.5, 2.0]])
x, y = X0[0, 0] / X0[0, 2], X0[0, 1] / X0[0, 2]
r2 = x * x + y * y
radyal = 1 + D0[0] * r2 + D0[1] * r2**2
print(f"x = {x}, y = {y}, r^2 = {r2}, r^4 = {r2**2}")
print(f"radyal çarpan = {radyal:.10f}")
print(f"radyal: x*c = {x*radyal:.10f}, y*c = {y*radyal:.10f}")
dx = 2 * D0[2] * x * y + D0[3] * (r2 + 2 * x * x)
dy = D0[2] * (r2 + 2 * y * y) + 2 * D0[3] * x * y
print(f"teğetsel: dx = {dx:.10f}, dy = {dy:.10f}")
xd, yd = bozma(np.array([x]), np.array([y]), D0)
u, v = piksele(xd, yd, K0)
print(f"xd = {xd[0]:.10f}, yd = {yd[0]:.10f}")
print(f"piksel (NumPy)        u = {u[0]:.6f}, v = {v[0]:.6f}")
ideal = piksele(x, y, K0)
print(f"ideal piksel (bozulmasız) u = {ideal[0]:.6f}, v = {ideal[1]:.6f}")
uv_cv, _ = cv2.projectPoints(X0, np.zeros(3), np.zeros(3), K0, D0)
print(f"piksel (projectPoints) u = {uv_cv[0,0,0]:.6f}, v = {uv_cv[0,0,1]:.6f}")
print(f"fark = {np.abs(uv_cv[0,0] - [u[0], v[0]]).max():.2e} px")

# ================================================================ 2
print("\n=== 2. Model ve OpenCV katsayı sırası (rastgele 1000 nokta) ===")
fs = cv2.FileStorage(str(veri_yolu("left_intrinsics.yml")), cv2.FILE_STORAGE_READ)
K = fs.getNode("camera_matrix").mat()
D = fs.getNode("distortion_coefficients").mat().ravel()
fs.release()
print("left_intrinsics.yml  K =\n", K)
print("D (k1, k2, p1, p2, k3) =", D)
Xr = np.column_stack([rng.uniform(-1, 1, 1000), rng.uniform(-0.7, 0.7, 1000), rng.uniform(1.5, 3, 1000)])
xn, yn = Xr[:, 0] / Xr[:, 2], Xr[:, 1] / Xr[:, 2]
u, v = piksele(*bozma(xn, yn, D), K)
uv_cv, _ = cv2.projectPoints(Xr, np.zeros(3), np.zeros(3), K, D)
fark = np.abs(uv_cv.reshape(-1, 2) - np.column_stack([u, v])).max()
print(f"NumPy bozma ile projectPoints en büyük fark = {fark:.2e} px  (eşik 1e-6: {'GEÇTİ' if fark < 1e-6 else 'KALDI'})")
Dtakas = D[[0, 1, 3, 2, 4]]
u2, v2 = piksele(*bozma(xn, yn, Dtakas), K)
print(f"p1 ile p2 yer değişirse en büyük fark = {np.abs(uv_cv.reshape(-1, 2) - np.column_stack([u2, v2])).max():.3f} px")

# ================================================================ 3
print("\n=== 3. Ters: sabit nokta yinelemesi ve cv2.undistortPoints ===")
# Elle örneğin tersi: (xd, yd) -> (x, y)
xd1, yd1 = bozma(np.array([0.5]), np.array([0.25]), D0)
_, _, iz = ters_bozma(xd1, yd1, D0, 6, gecmis=True)
for i, (a, b) in enumerate(iz):
    print(f"  yineleme {i}: x = {a[0]:.10f}, y = {b[0]:.10f}, hata = {np.hypot(a[0]-0.5, b[0]-0.25):.3e}")
# Görüntünün her yerinden ızgara: bozulmuş pikseller
W, H = 640, 480
gu, gv = np.meshgrid(np.linspace(0, W - 1, 33), np.linspace(0, H - 1, 25))
pd = np.column_stack([gu.ravel(), gv.ravel()])
xdg, ydg = normale(pd[:, 0], pd[:, 1], K)
xt, yt = ters_newton(xdg, ydg, D, 50)                       # Newton: kalıntı ~ 1e-16
kal = np.hypot(*(np.array(bozma(xt, yt, D)) - [xdg, ydg])).max()
print(f"Newton çözümünün kalıntısı (bozma(x) - xd) en büyük = {kal:.2e}")
for n in (1, 2, 3, 5, 10, 20):
    xa, ya = ters_bozma(xdg, ydg, D, n)
    e = np.hypot(xa - xt, ya - yt) * K[0, 0]
    print(f"  NumPy {n:2d} yineleme: en büyük hata = {e.max():.2e} px, medyan = {np.median(e):.2e} px")
cv_var = cv2.undistortPoints(pd.reshape(-1, 1, 2), K, D).reshape(-1, 2)
x5, y5 = ters_bozma(xdg, ydg, D, 5)
print(f"undistortPoints (varsayılan) ile NumPy 5 yineleme farkı = {np.abs(cv_var - np.column_stack([x5, y5])).max():.2e}")
e_var = np.hypot(cv_var[:, 0] - xt, cv_var[:, 1] - yt) * K[0, 0]
print(f"undistortPoints (varsayılan) gerçek çözümden en büyük sapma = {e_var.max():.4f} px")
olcut = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 20, 1e-6)
cv_20 = cv2.undistortPoints(pd.reshape(-1, 1, 2), K, D, None, None, None, olcut).reshape(-1, 2)
e_20 = np.hypot(cv_20[:, 0] - xt, cv_20[:, 1] - yt) * K[0, 0]
print(f"undistortPoints (COUNT+EPS, 20, 1e-6) en büyük sapma = {e_20.max():.2e} px  (eşik 0.01 px: {'GEÇTİ' if e_20.max() < 0.01 else 'KALDI'})")
cv_P = cv2.undistortPoints(pd.reshape(-1, 1, 2), K, D, None, None, K, olcut).reshape(-1, 2)
print(f"P=K verilince çıktı piksel: ilk nokta {pd[0]} -> {cv_P[0]}")

# ================================================================ 4
print("\n=== 4. Daralma oranı ve katlanma yarıçapı ===")
# Köşe noktasında (0, 0) pikseli: radyal yalnız 1B model ile kuramsal oran
i0 = 0                                                      # ızgaranın ilk noktası = (0, 0) pikseli
rs = np.hypot(xt[i0], yt[i0])
k1, k2, p1, p2, k3 = D
g = 1 + k1 * rs**2 + k2 * rs**4 + k3 * rs**6
gp = 2 * k1 * rs + 4 * k2 * rs**3 + 6 * k3 * rs**5
L = abs(rs * gp / g)
print(f"(0,0) pikselinin ideal yarıçapı r* = {rs:.4f}; g(r*) = {g:.4f}; L = |r g'/g| = {L:.4f}")
_, _, iz = ters_bozma(np.array([xdg[i0]]), np.array([ydg[i0]]), D, 8, gecmis=True)
hatalar = [np.hypot(a[0] - xt[i0], b[0] - yt[i0]) for a, b in iz]
oranlar = [hatalar[i + 1] / hatalar[i] for i in range(len(hatalar) - 1)]
print("  ölçülen oran e_{n+1}/e_n:", " ".join(f"{o:.4f}" for o in oranlar))
r_g = np.linspace(0, 1.5, 150001)
turev = 1 + 3 * k1 * r_g**2 + 5 * k2 * r_g**4 + 7 * k3 * r_g**6
print(f"dr_d/dr en küçük değeri [0, 1.5] aralığında = {turev.min():.4f} (r = {r_g[turev.argmin()]:.3f}); sıfır yok -> katlanma yok")
D_tek = np.array([-0.266, 0, 0, 0, 0])
print(f"yalnız k1 = -0.266 olsaydı katlanma yarıçapı 1/sqrt(-3 k1) = {1/np.sqrt(3*0.266):.4f}; görüntü köşesi r* = {rs:.4f}")

# ================================================================ 5
print("\n=== 5. Düz çizgi testi (satranç köşeleri, 9x6) ===")
desen = (9, 6)
objp = np.zeros((54, 3), np.float32)
objp[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)
koseler, adlar = [], []
for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14):
    ad = f"left{i:02d}.jpg"
    g8 = cv2.imread(str(veri_yolu(ad)), cv2.IMREAD_GRAYSCALE)
    ok, c = cv2.findChessboardCorners(g8, desen)
    c = cv2.cornerSubPix(g8, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 1e-3))
    koseler.append(c.reshape(6, 9, 2).astype(np.float64))
    adlar.append(ad)
onc, son = [], []
for ad, c in zip(adlar, koseler):
    cu = cv2.undistortPoints(c.reshape(-1, 1, 2), K, D, None, None, K, olcut).reshape(6, 9, 2)
    a, b = rms_duzluk(satir_sutun(c)), rms_duzluk(satir_sutun(cu))
    onc.append(a[0]); son.append(b[0])
    print(f"  {ad}: önce RMS {a[0]:.3f} px (en büyük {a[1]:.2f}), sonra RMS {b[0]:.3f} px (en büyük {b[1]:.2f})")
tum_once = rms_duzluk([L for c in koseler for L in satir_sutun(c)])
tum_sonra = rms_duzluk([L for c in koseler for L in satir_sutun(
    cv2.undistortPoints(c.reshape(-1, 1, 2), K, D, None, None, K, olcut).reshape(6, 9, 2))])
print(f"Toplam (13 görüntü, 195 doğru): önce {tum_once[0]:.3f} px, sonra {tum_sonra[0]:.3f} px, oran {tum_once[0]/tum_sonra[0]:.1f}")
print(f"Eşik: sonra < 0.2 px ve oran > 4: {'GEÇTİ' if tum_sonra[0] < 0.2 and tum_once[0] / tum_sonra[0] > 4 else 'KALDI'}")

# Çekül doğrusu: yalnız k1 bilinmiyor (K biliniyor); düzlüğü en küçükleyen k1
from scipy.optimize import minimize_scalar


def duzluk_k1(k1v):
    Dk = np.array([k1v, 0, 0, 0, 0])
    gr = []
    for c in koseler:
        xd_, yd_ = normale(c[..., 0], c[..., 1], K)
        xa, ya = ters_bozma(xd_, yd_, Dk, 30)
        gr += satir_sutun(np.stack(piksele(xa, ya, K), -1))
    return rms_duzluk(gr)[0]


sonuc = minimize_scalar(duzluk_k1, bounds=(-0.6, 0.2), method="bounded", options={"xatol": 1e-5})
print(f"Çekül doğrusu: k1 = {sonuc.x:.4f}, RMS = {sonuc.fun:.3f} px (k1 = 0 iken {duzluk_k1(0.0):.3f} px)")
# Kalibrasyondaki (k1, k2, k3) ile aynı radyal eğriye en yakın tek k1 (r <= 0.8 aralığında)
rr = np.linspace(0, 0.8, 801)
f_tam = k1 * rr**2 + k2 * rr**4 + k3 * rr**6
k1_esd = np.sum(f_tam * rr**2) / np.sum(rr**4)
print(f"Kalibrasyon eğrisine (r<=0.8) en küçük kareler ile en yakın tek k1 = {k1_esd:.4f}")
# Koşullanma: aynı aralıkta r^2, r^4, r^6 sütunları ne kadar benzer?
A_r = np.stack([rr**2, rr**4, rr**6], 1)
print(f"[r^2, r^4, r^6] sütunlarının koşul sayısı (r<=0.8) = {np.linalg.cond(A_r):.0f}; D^T D için = {np.linalg.cond(A_r.T @ A_r):.0f}")

# ================================================================ 6
print("\n=== 6. Doğrusal (DLT) model bozulmayı soğuramaz: homografi artık hatası ===")
h_once, h_sonra = [], []
for c in koseler:
    cu = cv2.undistortPoints(c.reshape(-1, 1, 2), K, D, None, None, K, olcut).reshape(-1, 2)
    for nok, liste in ((c.reshape(-1, 2), h_once), (cu, h_sonra)):
        Hm, _ = cv2.findHomography(objp[:, :2].astype(np.float64), nok, 0)   # 0: tüm noktalarla en küçük kareler
        pr = cv2.perspectiveTransform(objp[:, :2].reshape(-1, 1, 2).astype(np.float64), Hm).reshape(-1, 2)
        liste.append(np.sqrt(np.mean(np.sum((pr - nok) ** 2, 1))))
print(f"Homografi RMS artığı: ham köşe ortalama {np.mean(h_once):.3f} px (en büyük {np.max(h_once):.3f}), "
      f"düzeltilmiş köşe ortalama {np.mean(h_sonra):.3f} px (en büyük {np.max(h_sonra):.3f})")

# ================================================================ 7
print("\n=== 7. Bozulma giderme haritası ve alpha ===")
img = cv2.imread(str(veri_yolu("left12.jpg")))
H, W = img.shape[:2]


def numpy_harita(K, D, Kyeni, boyut):
    """Çıktı pikseli (u', v') -> kaynak pikseli (u, v): ters eşleme (backward warping)."""
    Wb, Hb = boyut
    uu, vv = np.meshgrid(np.arange(Wb, dtype=np.float64), np.arange(Hb, dtype=np.float64))
    x_, y_ = normale(uu, vv, Kyeni)                         # ideal ışın (yeni kamerada)
    xd_, yd_ = bozma(x_, y_, D)                             # gerçek lensin bozduğu yer
    mx, my = piksele(xd_, yd_, K)                           # kaynak görüntüde piksel
    return mx.astype(np.float32), my.astype(np.float32)


for alpha in (0.0, 1.0):
    Kyeni, roi = cv2.getOptimalNewCameraMatrix(K, D, (W, H), alpha, (W, H))
    mx_cv, my_cv = cv2.initUndistortRectifyMap(K, D, None, Kyeni, (W, H), cv2.CV_32FC1)
    mx_np, my_np = numpy_harita(K, D, Kyeni, (W, H))
    hf = max(np.abs(mx_cv - mx_np).max(), np.abs(my_cv - my_np).max())
    disari = ((mx_np < 0) | (mx_np > W - 1) | (my_np < 0) | (my_np > H - 1)).mean()
    # Kaynak piksellerin ne kadarı çıktıda görünür: kaynak ızgarayı tersine çevir
    xs, ys = normale(*np.meshgrid(np.arange(0, W, 4.0), np.arange(0, H, 4.0)), K)
    xi, yi = ters_newton(xs, ys, D, 30)
    ui, vi = piksele(xi, yi, Kyeni)
    gorunur = ((ui >= 0) & (ui <= W - 1) & (vi >= 0) & (vi <= H - 1)).mean()
    print(f"alpha = {alpha}: fx' = {Kyeni[0,0]:.2f}, cx' = {Kyeni[0,2]:.2f}, cy' = {Kyeni[1,2]:.2f}, roi = {roi}")
    print(f"   NumPy harita ile initUndistortRectifyMap en büyük fark = {hf:.2e} px  (eşik 1e-3: {'GEÇTİ' if hf < 1e-3 else 'KALDI'})")
    print(f"   kaynağın dışına düşen (siyah) çıktı pikseli = %{100*disari:.2f}; çıktıda görünen kaynak pikseli = %{100*gorunur:.2f}")
    if alpha == 0.0:
        Ka0, harita0 = Kyeni, (mx_cv, my_cv)
    else:
        Ka1, harita1 = Kyeni, (mx_cv, my_cv)

# getOptimalNewCameraMatrix'in yöntemini NumPy ile yeniden kur: kenar ızgarası, iç ve dış dikdörtgen
N = 9
gx, gy = np.meshgrid(np.arange(N) * (W - 1) / (N - 1), np.arange(N) * (H - 1) / (N - 1))
nk = cv2.undistortPoints(np.column_stack([gx.ravel(), gy.ravel()]).reshape(-1, 1, 2).astype(np.float64), K, D).reshape(N, N, 2)
dis = (nk[..., 0].min(), nk[..., 1].min(), nk[..., 0].max(), nk[..., 1].max())
ic = (nk[:, 0, 0].max(), nk[0, :, 1].max(), nk[:, -1, 0].min(), nk[-1, :, 1].min())
for alpha, Kref in ((0.0, Ka0), (1.0, Ka1)):
    def tasi(r):
        fxx = (W - 1) / (r[2] - r[0]); fyy = (H - 1) / (r[3] - r[1])
        return fxx, fyy, -fxx * r[0], -fyy * r[1]
    a0, a1 = np.array(tasi(ic)), np.array(tasi(dis))
    fxx, fyy, cxx, cyy = a0 * (1 - alpha) + a1 * alpha
    print(f"NumPy yeniden kurulum alpha={alpha}: fx'={fxx:.4f} fy'={fyy:.4f} cx'={cxx:.4f} cy'={cyy:.4f}; "
          f"OpenCV ile en büyük fark = {np.abs([fxx - Kref[0,0], fyy - Kref[1,1], cxx - Kref[0,2], cyy - Kref[1,2]]).max():.2e}")

d0 = cv2.remap(img, *harita0, cv2.INTER_LINEAR)
d1 = cv2.remap(img, *harita1, cv2.INTER_LINEAR)
c12 = koseler[adlar.index("left12.jpg")]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for a_, im, bas in ((ax[0], img, "Ham kare (left12.jpg)"), (ax[1], d0, "Düzeltilmiş, alpha = 0 (kırpılmış)"),
                    (ax[2], d1, "Düzeltilmiş, alpha = 1 (siyah kenar)")):
    a_.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); a_.set_title(bas); a_.axis("off")
for L in satir_sutun(c12)[:6]:                            # ham karede satır uçlarını birleştiren düz doğru
    ax[0].plot([L[0, 0], L[-1, 0]], [L[0, 1], L[-1, 1]], "c-", lw=1)
    ax[0].plot(L[:, 0], L[:, 1], "r.", ms=3)
fig.tight_layout(); fig.savefig(CIKTI / "0002_duzeltme_alpha.png", dpi=110); plt.close(fig)

# ================================================================ 8
print("\n=== 8. Kare başına süre (ms, medyan) ===")
buyuk = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_LINEAR)
Kb = K.copy(); Kb[0] *= 1920 / 640; Kb[1] *= 1080 / 480
for ad_, kare, Kk in (("640x480", img, K), ("1920x1080", buyuk, Kb)):
    hh, ww = kare.shape[:2]
    Kn, _ = cv2.getOptimalNewCameraMatrix(Kk, D, (ww, hh), 0.0)
    m1, m2 = cv2.initUndistortRectifyMap(Kk, D, None, Kn, (ww, hh), cv2.CV_32FC1)
    s1, s2 = cv2.initUndistortRectifyMap(Kk, D, None, Kn, (ww, hh), cv2.CV_16SC2)
    t_und = sure_olc(lambda: cv2.undistort(kare, Kk, D, None, Kn))
    t_her = sure_olc(lambda: cv2.remap(kare, *cv2.initUndistortRectifyMap(Kk, D, None, Kn, (ww, hh), cv2.CV_32FC1), cv2.INTER_LINEAR))
    t_har = sure_olc(lambda: cv2.initUndistortRectifyMap(Kk, D, None, Kn, (ww, hh), cv2.CV_32FC1))
    t_npm = sure_olc(lambda: numpy_harita(Kk, D, Kn, (ww, hh)), tekrar=10)
    t_r32 = sure_olc(lambda: cv2.remap(kare, m1, m2, cv2.INTER_LINEAR))
    t_r16 = sure_olc(lambda: cv2.remap(kare, s1, s2, cv2.INTER_LINEAR))
    fark16 = np.abs(cv2.remap(kare, m1, m2, cv2.INTER_LINEAR).astype(int) - cv2.remap(kare, s1, s2, cv2.INTER_LINEAR).astype(int)).max()
    print(f"{ad_}: undistort {t_und:.2f} | yalnız harita {t_har:.2f} | harita+remap her karede {t_her:.2f} | NumPy harita {t_npm:.1f}")
    print(f"   remap (32F harita) {t_r32:.2f} | remap (16SC2 harita) {t_r16:.2f} | undistort/remap = {t_und/t_r32:.1f}x, "
          f"(harita+remap)/remap = {t_her/t_r32:.1f}x | 32F ile 16SC2 en büyük fark {fark16} gri düzey")

# ================================================================ 9
print("\n=== 9. Balıkgözü: Kannala-Brandt ve cv2.fisheye ===")
Kf = np.array([[300.0, 0, 400], [0, 300, 400], [0, 0, 1]])
kf = np.array([0.03, -0.006, 0.001, -0.0002])
th = np.deg2rad(rng.uniform(0, 85, 500)); ph = rng.uniform(0, 2 * np.pi, 500)
xi, yi = np.tan(th) * np.cos(ph), np.tan(th) * np.sin(ph)                  # ideal normalleştirilmiş
xb, yb = kb_bozma(xi, yi, kf)
ub, vb = piksele(xb, yb, Kf)
cvb = cv2.fisheye.distortPoints(np.column_stack([xi, yi]).reshape(-1, 1, 2), Kf, kf).reshape(-1, 2)
print(f"NumPy KB ile fisheye.distortPoints en büyük fark = {np.abs(cvb - np.column_stack([ub, vb])).max():.2e} px")
thd = np.hypot(xb, yb)
th_g = kb_theta(thd, kf)
geri = np.column_stack([xb, yb]) * (np.tan(th_g) / thd)[:, None]
cvu = cv2.fisheye.undistortPoints(cvb.reshape(-1, 1, 2), Kf, kf).reshape(-1, 2)
print(f"NumPy ters (Newton) theta hatası en büyük = {np.abs(th_g - th).max():.2e} rad")
print(f"fisheye.undistortPoints ile NumPy ters: açı farkı en büyük = "
      f"{np.abs(np.arctan(np.hypot(*cvu.T)) - th).max():.2e} rad")
# Delikli kamera r = tan(theta): KB açılımı k = (1/3, 2/15, 17/315, 62/2835)
k_tan = np.array([1 / 3, 2 / 15, 17 / 315, 62 / 2835])
for der in (20, 40, 60, 75, 85):
    t = np.deg2rad(der)
    kbv = t * (1 + k_tan[0] * t**2 + k_tan[1] * t**4 + k_tan[2] * t**6 + k_tan[3] * t**8)
    print(f"  theta = {der:2d} derece: tan = {np.tan(t):8.4f}, KB(tan açılımı) = {kbv:8.4f}, eşit uzaklık (theta) = {t:.4f}")

# Sentetik balıkgözü: building.jpg'yi yatay 120 derece görüşlü delikli kamera say; KB ile balıkgözü kare üret
src = cv2.imread(str(veri_yolu("building.jpg")))
hs, ws = src.shape[:2]
fs_ = (ws / 2) / np.tan(np.deg2rad(60))
Ks = np.array([[fs_, 0, ws / 2], [0, fs_, hs / 2], [0, 0, 1]])
uu, vv = np.meshgrid(np.arange(800.0), np.arange(800.0))
xd_, yd_ = normale(uu, vv, Kf)
thd_ = np.hypot(xd_, yd_)
th_ = kb_theta(thd_, kf)
gecerli = th_ < np.deg2rad(89)
olcek = np.where(gecerli, np.tan(np.minimum(th_, np.deg2rad(89))) / np.maximum(thd_, 1e-12), 0)
mx_f, my_f = piksele(xd_ * olcek, yd_ * olcek, Ks)
mx_f[~gecerli] = -1; my_f[~gecerli] = -1
balik = cv2.remap(src, mx_f.astype(np.float32), my_f.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
fm1, fm2 = cv2.fisheye.initUndistortRectifyMap(Kf, kf, np.eye(3), Ks, (ws, hs), cv2.CV_32FC1)
us_, vs_ = np.meshgrid(np.arange(float(ws)), np.arange(float(hs)))
nm1, nm2 = piksele(*kb_bozma(*normale(us_, vs_, Ks), kf), Kf)
print(f"NumPy balıkgözü haritası ile fisheye.initUndistortRectifyMap en büyük fark = "
      f"{max(np.abs(fm1 - nm1).max(), np.abs(fm2 - nm2).max()):.2e} px")
geri_img = cv2.remap(balik, fm1, fm2, cv2.INTER_LINEAR)
ic_ = (slice(20, hs - 20), slice(20, ws - 20))
mse = np.mean((geri_img[ic_].astype(float) - src[ic_].astype(float)) ** 2)
print(f"balıkgözü -> delikli geri dönüş PSNR (kenar 20 px hariç) = {10*np.log10(255**2/mse):.2f} dB")
# Delikli görüş alanı ile balıkgözü görüş alanı: aynı 800 px genişlik, aynı f = 300
print(f"aynı f = 300, yarı genişlik 400 px: delikli yarı açı = {np.degrees(np.arctan(400/300)):.1f} derece, "
      f"eşit uzaklık yarı açı = {np.degrees(400/300):.1f} derece")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
tt = np.linspace(0, np.deg2rad(89), 300)
ax[0].plot(np.degrees(tt), np.tan(tt), label="delikli: r = tan θ")
ax[0].plot(np.degrees(tt), tt, label="eşit uzaklık: r = θ")
ax[0].plot(np.degrees(tt), tt * (1 + kf[0]*tt**2 + kf[1]*tt**4 + kf[2]*tt**6 + kf[3]*tt**8), "--", label="KB (bu dersin k)")
ax[0].set_ylim(0, 4); ax[0].set_xlabel("θ (derece)"); ax[0].set_ylabel("r (f = 1)"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[0].set_title("Izdüşüm eğrileri")
ax[1].imshow(cv2.cvtColor(balik, cv2.COLOR_BGR2RGB)); ax[1].set_title("Sentetik balıkgözü (KB)"); ax[1].axis("off")
ax[2].imshow(cv2.cvtColor(geri_img, cv2.COLOR_BGR2RGB)); ax[2].set_title("fisheye.initUndistortRectifyMap + remap"); ax[2].axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0002_balikgozu.png", dpi=110); plt.close(fig)

# Bozulma ızgarası şekli: fıçı, yastık, teğetsel
fig, ax = plt.subplots(1, 3, figsize=(13, 4.4))
dogrular = np.linspace(-0.6, 0.6, 9)
s = np.linspace(-0.6, 0.6, 200)
for a_, Dg, bas in ((ax[0], (-0.3, 0, 0, 0, 0), "Fıçı: k1 = -0,3"), (ax[1], (0.3, 0, 0, 0, 0), "Yastık: k1 = +0,3"),
                    (ax[2], (0, 0, 0.03, 0.03, 0), "Teğetsel: p1 = p2 = 0,03")):
    for c in dogrular:
        for xx, yy in ((s, np.full_like(s, c)), (np.full_like(s, c), s)):
            a_.plot(xx, yy, color="0.8", lw=0.8)
            a_.plot(*bozma(xx, yy, Dg), color="C0", lw=1.2)
    a_.set_aspect("equal"); a_.set_xlim(-0.8, 0.8); a_.set_ylim(-0.8, 0.8); a_.set_title(bas)
fig.tight_layout(); fig.savefig(CIKTI / "0002_bozulma_izgarasi.png", dpi=110); plt.close(fig)
print("\nPNG: 0002_duzeltme_alpha.png, 0002_balikgozu.png, 0002_bozulma_izgarasi.png")
```

Gerçek çıktı (bu makine; süreler makineye özgüdür, diğer sayılar her çalıştırmada aynıdır):

```
OpenCV 5.1.0, NumPy 2.5.5, iş parçacığı 16

=== 1. Elle örnek: bir noktanın bozulması ===
x = 0.5, y = 0.25, r^2 = 0.3125, r^4 = 0.09765625
radyal çarpan = 0.9423828125
radyal: x*c = 0.4711914062, y*c = 0.2355957031
teğetsel: dx = -0.0013750000, dy = -0.0000625000
xd = 0.4698164062, yd = 0.2355332031
piksel (NumPy)        u = 695.853125, v = 428.426563
ideal piksel (bozulmasız) u = 720.000000, v = 440.000000
piksel (projectPoints) u = 695.853125, v = 428.426563
fark = 0.00e+00 px

=== 2. Model ve OpenCV katsayı sırası (rastgele 1000 nokta) ===
left_intrinsics.yml  K =
 [[535.915734   0.       342.283155]
 [  0.       535.915734 235.570829]
 [  0.         0.         1.      ]]
D (k1, k2, p1, p2, k3) = [-0.266373 -0.038589  0.001783 -0.000281  0.238392]
NumPy bozma ile projectPoints en büyük fark = 1.14e-13 px  (eşik 1e-6: GEÇTİ)
p1 ile p2 yer değişirse en büyük fark = 1.796 px

=== 3. Ters: sabit nokta yinelemesi ve cv2.undistortPoints ===
  yineleme 0: x = 0.4698164062, y = 0.2355332031, hata = 3.347e-02
  yineleme 1: x = 0.4965669884, y = 0.2483609510, hata = 3.804e-03
  yineleme 2: x = 0.4996004105, y = 0.2498093151, hata = 4.428e-04
  yineleme 3: x = 0.4999533709, y = 0.2499777498, hata = 5.167e-05
  yineleme 4: x = 0.4999945571, y = 0.2499974028, hata = 6.031e-06
  yineleme 5: x = 0.4999993647, y = 0.2499996968, hata = 7.040e-07
  yineleme 6: x = 0.4999999258, y = 0.2499999646, hata = 8.218e-08
Newton çözümünün kalıntısı (bozma(x) - xd) en büyük = 2.22e-16
  NumPy  1 yineleme: en büyük hata = 7.74e+00 px, medyan = 1.32e+00 px
  NumPy  2 yineleme: en büyük hata = 1.17e+00 px, medyan = 1.33e-01 px
  NumPy  3 yineleme: en büyük hata = 1.88e-01 px, medyan = 1.29e-02 px
  NumPy  5 yineleme: en büyük hata = 6.00e-03 px, medyan = 1.29e-04 px
  NumPy 10 yineleme: en büyük hata = 2.24e-06 px, medyan = 1.31e-09 px
  NumPy 20 yineleme: en büyük hata = 3.47e-13 px, medyan = 0.00e+00 px
undistortPoints (varsayılan) ile NumPy 5 yineleme farkı = 3.33e-16
undistortPoints (varsayılan) gerçek çözümden en büyük sapma = 0.0060 px
undistortPoints (COUNT+EPS, 20, 1e-6) en büyük sapma = 1.29e-06 px  (eşik 0.01 px: GEÇTİ)
P=K verilince çıktı piksel: ilk nokta [0. 0.] -> [-46.455343 -32.907466]

=== 4. Daralma oranı ve katlanma yarıçapı ===
(0,0) pikselinin ideal yarıçapı r* = 0.8816; g(r*) = 0.8816; L = |r g'/g| = 0.1861
  ölçülen oran e_{n+1}/e_n: 0.0322 0.1866 0.1804 0.1817 0.1815 0.1815 0.1815 0.1815
dr_d/dr en küçük değeri [0, 1.5] aralığında = 0.7532 (r = 0.663); sıfır yok -> katlanma yok
yalnız k1 = -0.266 olsaydı katlanma yarıçapı 1/sqrt(-3 k1) = 1.1194; görüntü köşesi r* = 0.8816

=== 5. Düz çizgi testi (satranç köşeleri, 9x6) ===
  left01.jpg: önce RMS 0.486 px (en büyük 1.71), sonra RMS 0.089 px (en büyük 0.20)
  left02.jpg: önce RMS 0.701 px (en büyük 2.29), sonra RMS 0.347 px (en büyük 2.60)
  left03.jpg: önce RMS 0.908 px (en büyük 2.91), sonra RMS 0.083 px (en büyük 0.28)
  left04.jpg: önce RMS 0.723 px (en büyük 2.16), sonra RMS 0.090 px (en büyük 0.25)
  left05.jpg: önce RMS 0.894 px (en büyük 3.04), sonra RMS 0.073 px (en büyük 0.19)
  left06.jpg: önce RMS 0.871 px (en büyük 2.91), sonra RMS 0.073 px (en büyük 0.21)
  left07.jpg: önce RMS 0.484 px (en büyük 1.57), sonra RMS 0.128 px (en büyük 0.82)
  left08.jpg: önce RMS 0.683 px (en büyük 1.94), sonra RMS 0.141 px (en büyük 0.40)
  left09.jpg: önce RMS 0.527 px (en büyük 1.70), sonra RMS 0.171 px (en büyük 0.97)
  left11.jpg: önce RMS 0.536 px (en büyük 1.59), sonra RMS 0.085 px (en büyük 0.30)
  left12.jpg: önce RMS 0.785 px (en büyük 2.41), sonra RMS 0.114 px (en büyük 0.39)
  left13.jpg: önce RMS 0.465 px (en büyük 1.72), sonra RMS 0.229 px (en büyük 1.72)
  left14.jpg: önce RMS 0.604 px (en büyük 2.00), sonra RMS 0.090 px (en büyük 0.28)
Toplam (13 görüntü, 195 doğru): önce 0.685 px, sonra 0.152 px, oran 4.5
Eşik: sonra < 0.2 px ve oran > 4: GEÇTİ
Çekül doğrusu: k1 = -0.2718, RMS = 0.154 px (k1 = 0 iken 0.685 px)
Kalibrasyon eğrisine (r<=0.8) en küçük kareler ile en yakın tek k1 = -0.2297
[r^2, r^4, r^6] sütunlarının koşul sayısı (r<=0.8) = 71; D^T D için = 5080

=== 6. Doğrusal (DLT) model bozulmayı soğuramaz: homografi artık hatası ===
Homografi RMS artığı: ham köşe ortalama 1.278 px (en büyük 1.874), düzeltilmiş köşe ortalama 0.305 px (en büyük 1.274)

=== 7. Bozulma giderme haritası ve alpha ===
alpha = 0.0: fx' = 479.79, cx' = 346.21, cy' = 235.78, roi = (0, 0, 639, 479)
   NumPy harita ile initUndistortRectifyMap en büyük fark = 0.00e+00 px  (eşik 1e-3: GEÇTİ)
   kaynağın dışına düşen (siyah) çıktı pikseli = %0.03; çıktıda görünen kaynak pikseli = %95.73
alpha = 1.0: fx' = 468.63, cx' = 341.96, cy' = 236.69, roi = (4, 17, 624, 446)
   NumPy harita ile initUndistortRectifyMap en büyük fark = 0.00e+00 px  (eşik 1e-3: GEÇTİ)
   kaynağın dışına düşen (siyah) çıktı pikseli = %5.30; çıktıda görünen kaynak pikseli = %99.99
NumPy yeniden kurulum alpha=0.0: fx'=479.7915 fy'=503.8468 cx'=346.2064 cy'=235.7791; OpenCV ile en büyük fark = 0.00e+00
NumPy yeniden kurulum alpha=1.0: fx'=468.6264 fy'=469.2632 cx'=341.9648 cy'=236.6937; OpenCV ile en büyük fark = 0.00e+00

=== 8. Kare başına süre (ms, medyan) ===
640x480: undistort 2.33 | yalnız harita 0.52 | harita+remap her karede 0.86 | NumPy harita 30.8
   remap (32F harita) 0.26 | remap (16SC2 harita) 0.46 | undistort/remap = 8.8x, (harita+remap)/remap = 3.2x | 32F ile 16SC2 en büyük fark 4 gri düzey
1920x1080: undistort 19.16 | yalnız harita 2.91 | harita+remap her karede 7.09 | NumPy harita 240.8
   remap (32F harita) 4.31 | remap (16SC2 harita) 7.14 | undistort/remap = 4.4x, (harita+remap)/remap = 1.6x | 32F ile 16SC2 en büyük fark 2 gri düzey

=== 9. Balıkgözü: Kannala-Brandt ve cv2.fisheye ===
NumPy KB ile fisheye.distortPoints en büyük fark = 2.27e-13 px
NumPy ters (Newton) theta hatası en büyük = 8.88e-16 rad
fisheye.undistortPoints ile NumPy ters: açı farkı en büyük = 8.88e-16 rad
  theta = 20 derece: tan =   0.3640, KB(tan açılımı) =   0.3640, eşit uzaklık (theta) = 0.3491
  theta = 40 derece: tan =   0.8391, KB(tan açılımı) =   0.8389, eşit uzaklık (theta) = 0.6981
  theta = 60 derece: tan =   1.7321, KB(tan açılımı) =   1.7056, eşit uzaklık (theta) = 1.0472
  theta = 75 derece: tan =   3.7321, KB(tan açılımı) =   3.1712, eşit uzaklık (theta) = 1.3090
  theta = 85 derece: tan =  11.4301, KB(tan açılımı) =   5.1447, eşit uzaklık (theta) = 1.4835
NumPy balıkgözü haritası ile fisheye.initUndistortRectifyMap en büyük fark = 3.05e-05 px
balıkgözü -> delikli geri dönüş PSNR (kenar 20 px hariç) = 34.80 dB
aynı f = 300, yarı genişlik 400 px: delikli yarı açı = 53.1 derece, eşit uzaklık yarı açı = 76.4 derece

PNG: 0002_duzeltme_alpha.png, 0002_balikgozu.png, 0002_bozulma_izgarasi.png
```

Çıktının okunuşu:

- Bölüm 1-2: NumPy modeli OpenCV ile 10⁻¹³ piksel düzeyinde aynıdır. Kaynak notundaki "OCV formülüyle birebir karşılaştır" maddesi doğrulandı.
- Bölüm 3: OpenCV varsayılanı ile NumPy 5 yineleme 3,3×10⁻¹⁶ farklıdır: OpenCV gerçekten 5 kez yineler. Bu kamerada kalan hata en çok 0,006 pikseldir. Sıkı ölçüt 1,3×10⁻⁶ piksele iner; eşik 0,01 px geçti.
- Bölüm 4: ölçülen oran 0,1815, kuramsal 1B oran 0,1861. İlk oran (0,032) küçüktür; çünkü `x^((0)) = x_d` doğrusal bölgenin dışındadır.
- Bölüm 7: harita farkı 0; `getOptimalNewCameraMatrix` yeniden kurulumu fark 0. Eşik 10⁻³ px geçti.
- Bölüm 9: KB ileri model 2×10⁻¹³ px, ters model 9×10⁻¹⁶ rad, harita 3×10⁻⁵ px (float32 yuvarlaması) farkla OpenCV ile aynı. Balıkgözü → delikli geri dönüş 34,8 dB: iki kez ara değerleme yapıldığı için kayıpsız değildir.

![Izdüşüm eğrileri, sentetik balıkgözü kare ve geri düzeltilmiş kare](gorsel/k2-sek-07.png)

*Şekil 7. Sol: *r*(*θ*) eğrileri; delikli model 90°'de sonsuza gider, eşit uzaklıklı ve KB doğrusala yakındır. Orta: `building.jpg`'den üretilen sentetik balıkgözü kare (kaynağın görüşü 120° olduğu için çevre siyah). Sağ: `cv2.fisheye.initUndistortRectifyMap` + `remap` ile geri düzeltilmiş kare; düz kenarlar yeniden düzdür.*

### Sık yapılan hatalar

**Hata 1: Katsayı sırasını yanlış yazmak.** Belirti: düzeltilmiş görüntüde kenarlar hâlâ eğri ya da ters yöne eğilmiş. Neden: OpenCV sırası (*k*₁, *k*₂, *p*₁, *p*₂, *k*₃)'tür; *k*₃ beşincidir. Başka araçtan alınan katsayılarda *p*₁, *p*₂ farklı tanımlanmış ya da yön ters (ideal = f(bozulmuş)) olabilir. Bölüm 2'de *p*₁, *p*₂ yer değişimi bile 1,8 px hata verdi. Düzeltme: katsayıları taşımadan önce birkaç noktada `projectPoints` ile kaynak aracın çıktısını karşılaştır.

**Hata 2: undistortPoints çıktısını piksel sanmak.** Belirti: düzeltilmiş noktalar görüntünün sol üst köşesinde, (0, 0) yakınında toplanır. Neden: `P` verilmezse çıktı normalleştirilmiş koordinattır (değerler yaklaşık −1..1). Düzeltme: piksel istiyorsan `P=K` (ya da `getOptimalNewCameraMatrix`'in *K*′'sı) ver. Haritada hangi *K*′ kullanıldıysa noktalarda da onu kullan; yoksa noktalar görüntüyle hizalanmaz.

**Hata 3: Her karede cv2.undistort çağırmak.** Belirti: video hattı beklenenden yavaş; profilde `undistort` öne çıkar. Neden: `undistort` her çağrıda haritayı yeniden kurar. Bu makinede 1920×1080'de 17-19 ms; hazır haritayla `remap` yüke göre 1,3-9,6 ms. 25 FPS'de bütçe 40 ms'dir. Düzeltme: `initUndistortRectifyMap`'i başlangıçta bir kez çağır; döngüde yalnız `remap`.

**Hata 4: Varsayılan 5 yinelemeye güvenmek.** Belirti: güçlü bozulmalı geniş açı kamerada köşe noktaları, düzeltilmiş görüntüdeki kenarlara 0,1-1 piksel uymaz. Neden: `undistortPoints` varsayılan olarak tam 5 kez yineler ve yakınsamayı denetlemez. Daralma oranı *L* büyüdükçe kalan hata *L*⁵*e*₀ büyür. Düzeltme: `criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 20, 1e-6)` ver.

**Hata 5: Görüntüyü küçültüp K'yı aynen kullanmak.** Belirti: küçültülmüş görüntüde düzeltme hiç tutmaz, görüntü kayar. Neden: *K* piksel birimindedir; *f*ₓ, *c*ₓ genişlik oranıyla, `f_y, c_y` yükseklik oranıyla ölçeklenmelidir. *D* normalleştirilmiş koordinatta tanımlıdır ve değişmez. Düzeltme: `K[0] *= sx; K[1] *= sy` (kodda bölüm 8). Kırpmada ise yalnız `c_x, c_y` kayar.

**Hata 6: Balıkgözü kameraya standart modeli uydurmak.** Belirti: kalibrasyon hatası düşük görünür ama kenarlarda düzeltme patlar, görüntü ters döner ya da katlanır. Neden: görüş 180°'ye yaklaştıkça *r* = *f* tan *θ* temeli çöker; *k*₁..*k*₃ polinomu bunu taşıyamaz ve görüntü dışında katlanabilir (`dr_d/dr ≤ 0`). Düzeltme: geniş açı IP kamerada `cv2.fisheye` (4 katsayı, açı polinomu) kullan; `D`'yi iki model arasında taşıma.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** OpenCV'de 5 elemanlı `distCoeffs` dizisinin sırası nedir?

a) (*k*₁, *k*₂, *k*₃, *p*₁, *p*₂)

b) (*p*₁, *p*₂, *k*₁, *k*₂, *k*₃)

c) (*k*₁, *k*₂, *p*₁, *p*₂, *k*₃)

d) (*k*₁, *p*₁, *k*₂, *p*₂, *k*₃)

**Soru 2.** Sabit nokta yinelemesinde daralma oranı *L* = 0,2, başlangıç hatası 10 piksel. Varsayılan 5 yinelemeden sonra hata yaklaşık kaç pikseldir?

a) 2 piksel (10·0,2)

b) 0,0032 piksel (10·0,2⁵)

c) 0 piksel; 5 yineleme kesin çözümü verir

d) 0,4 piksel (10·0,2·0,2)

**Soru 3.** Görüntüyü düzeltirken (`initUndistortRectifyMap`) neden yinelemeli ters bozma gerekmez?

a) OpenCV harita için kapalı biçimli bir ters formül bilir

b) Görüntü düzeltmede teğetsel terimler yok sayılır

c) Harita yalnız ana noktaya yakın pikseller için hesaplanır

d) Çıktı pikselinden geriye gidilir; yalnız ileri bozma uygulanır

**Soru 4.** 1920×1080'de kalibre edilmiş kamerayı 960×540'a küçültülmüş akışta kullanacaksın. Ne değişir?

a) `f_x, f_y, c_x, c_y` yarıya iner; *k*₁, *k*₂, *p*₁, *p*₂, *k*₃ aynı kalır

b) Bütün parametreler yarıya iner

c) *K* aynı kalır; *k*₁ dört katına çıkar

d) Hiçbir şey; parametreler çözünürlükten bağımsızdır

**Soru 5.** Bozulma katsayıları neden izdüşüm matrisiyle birlikte tek bir DLT adımında kestirilemez?

a) DLT yalnız düzlem sahneler için çalışır

b) Bozulma katsayıları her zaman negatiftir; SVD işareti belirleyemez

c) Bozulmalı denklem bilinmeyenlerde kübik ve çarpımlıdır; doğrusal sistem kurulamaz

d) DLT en az 100 nokta ister; satranç tahtası yetmez

### Kendin yap

1. **Kaynağa bakmadan yaz.** `bozma(x, y, D)` ve `ters_bozma(xd, yd, D, n)` fonksiyonlarını yaz. Elle örneğin sayılarıyla test et: *u* = 695,853125, *v* = 428,4265625 çıkmalı; ters yönde 6 yinelemede hata 10⁻⁷ altına inmeli. Sonra 2×2 Jacobian ile Newton sürümünü yaz ve aynı noktada kaç adımda 10⁻¹²'ye indiğini say. **Cevap:** İleri yön elle örnekteki 9 adımdır. Sabit nokta hataları: 3,35e-2, 3,80e-3, 4,43e-4, 5,17e-5, 6,03e-6, 7,04e-7, 8,22e-8 (koddaki bölüm 3); 6. adımda 8,2e-8. Newton'da hata her adımda yaklaşık karesine iner. Bu noktada ölçülen: 1. adım 3,3×10⁻⁴, 2. adım 3,3×10⁻⁸, 3. adım 4×10⁻¹⁶. Üç adım yeter; sabit nokta yinelemesi aynı düzeye yaklaşık 15 adımda iner (0,117¹⁵·0,033 ≈ 3×10⁻¹⁶). Jacobian: *g* = 1 + *k*₁*r*² + *k*₂*r*⁴ + *k*₃*r*⁶, *ġ* = *dg*/*d*(*r*²) = *k*₁ + 2*k*₂*r*² + 3*k*₃*r*⁴ olmak üzere (bölüm 6'daki *g*′(*r*) = *dg*/*dr* ile karıştırma) `∂x_d/∂x = g + 2x^2 ġ + 2p_1 y + 6p_2 x`, `∂x_d/∂y = 2xyġ + 2p_1 x + 2p_2 y`, `∂y_d/∂x = 2xyġ + 2p_1 x + 2p_2 y`, `∂y_d/∂y = g + 2y^2 ġ + 6p_1 y + 2p_2 x`. Koddaki `dg` değişkeni *ġ*'dir; ∂*g*/∂*x* = 2*xġ* olduğu için orada `x*dg*2*x` yazılır.
2. **Bozup ölç.** Örnek kameranın *K*'sını tut, bozulmayı güçlendir: *D* = (−0,45; 0,2; 0; 0; 0). (a) Önce `dr_d/dr > 0` koşulunu [0; 1,5] aralığında denetle. (b) 33×25 ızgarada `undistortPoints` varsayılanının en büyük hatasını, 100 yinelemelik sonuca göre bul. Kaç yinelemede 0,01 pikselin altına iner? (c) `alpha = 0` ve `alpha = 1` için siyah piksel oranını hesapla. **Cevap:** Bu makinede ölçülen: (a) türevin en küçük değeri 0,544; katlanma yok. (b) Varsayılan 5 yineleme en çok 0,298 piksel hata bırakır; 10 yinelemede 0,00086 piksel, 20'de 8×10⁻⁹. En büyük hata 8. yinelemede 0,0088 px ile 0,01 px altına iner (7. yinelemede 0,028 px). Örnek kamerada 5 yineleme 0,006 px bırakıyordu: bozulma güçlendikçe varsayılan yetersiz kalır (Hata 4). (c) *α* = 0: siyah %0,03 (*f*′ₓ = 436,9). *α* = 1: siyah %14,9 (*f*′ₓ = 403,0). Güçlü fıçıda iki uç arasındaki fark büyür: ya çok kırparsın ya çok siyah kenar alırsın.
3. **Medium yazısı.** Başlık önerisi: "Kameranız düz çizgiye neden yalan söylüyor? Lens bozulmasını 100 satır NumPy ile anlamak". Üç şekil fikri: (1) Şekil 2 gibi fıçı/yastık/teğetsel ızgarası; (2) Şekil 6'daki ham ve iki `alpha` ile düzeltilmiş kare; (3) bir köşe pikselinde sabit nokta yinelemesinin hatası (log ölçek) ve *L*ⁿ doğrusu. Yazının ana fikri: "bozmak bir polinom, geri almak bir kök bulma; görüntü düzeltirken geriye bakarak kökten kaçarız". **Cevap (taslak iskelet):** Giriş: güvenlik kamerasında eğri kapı kenarı. 1) Delikli model ve tan *θ*'nın sonsuza gitmesi. 2) Simetriden 1 + *k*₁*r*² + *k*₂*r*⁴ + *k*₃*r*⁶. 3) Teğetsel terimin vektör biçimi. 4) Ters bozma: 7. derece polinom, sabit nokta, *L*. 5) Ters eşleme ve "haritayı bir kez kur" (ms tablosu). 6) `alpha` seçimi. 7) Balıkgözü ve *r* = *fθ*. Kapanış: düz çizgi testi ile kendi kameranı 5 dakikada denetle.

## Konu 3: Sensör ve ISP hattı

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0001).** Kameradan *Z* = 10 m uzakta, optik eksene dik yönde *V* = 13,89 m/s (50 km/sa) hızla giden bir araç var. *f*ₓ = 1000 piksel. Araç görüntüde saniyede kaç piksel kayar?

**Soru 2 (Ders 0002).** Bozulma giderme haritası (`initUndistortRectifyMap`) neden her karede yeniden hesaplanmaz?

**Soru 3.** Soru 3 (olasılık temeli): `X_1, …, X_N` bağımsız, her birinin varyansı *σ*². Ortalamalarının varyansı nedir?

### Neden gerekli

Model sahneyi görmez. Model, kameranın görüntü sinyal işlemcisinin (image signal processor, ISP) ürettiği sayıları görür. Bu sayılar sahnenin ışığından birçok doğrusal olmayan adımla türetilir. Her adım modelin girdisini değiştirir:

- **Gürültü.** Gece kadrajında piksel değerleri atış gürültüsüyle titrer. Kazanç arttıkça gürültü görünür olur. Gündüz eğitilmiş bir dedektör gece yanlış alarm verir.
- **Renk.** Beyaz dengesi yanılırsa bütün kare maviye ya da turuncuya kayar. Renk eşiğine dayanan kural bozulur.
- **Geometri.** Kayan deklanşör hızlı nesneyi eğer. Dikey direk eğik görünür; plaka okuyucu karakteri bozuk görür.
- **Gama.** JPEG ve video kareleri doğrusal değildir. İki pikselin ortalamasını almak fiziksel ışık ortalaması değildir.
- **IP kameraya özgü.** WDR birleştirmesi hareketli nesnede hayalet bırakır. Gece IR modunda renk tamamen kaybolur. Keskinleştirme ayarı kameradan kameraya değişir; aynı model iki kamerada farklı sonuç verir.

Bu derste hattı baştan sona kuruyoruz. Her adımın formülünü türetiyor, NumPy ile yazıyor ve OpenCV ile karşılaştırıyoruz. Bu derste kamera karesi yerine OpenCV örnek görüntüsü (`fruits.jpg`) ve sentetik veri kullanılır. Sentetik veride gerçek değeri biliriz; her adımın hatasını ölçebiliriz.

### Sezgi

Her pikseli yağmurda duran bir kova gibi düşün. Fotonlar damladır. Deklanşör açık kaldığı sürece (pozlama, exposure) kova dolar. Damlalar rastgele düşer: aynı yağmurda iki kova aynı sayıda damla toplamaz. Bu rastgelelik atış gürültüsüdür (shot noise). Kova dolarsa taşar: bu doygunluktur (saturation). Pozlama bitince kovadaki su ölçülür. Ölçüm aletinin kendi titremesi vardır: okuma gürültüsü (read noise). Ölçüm tam sayıya yuvarlanır: kuantalama gürültüsü (quantization noise).

Kovaların önünde renkli camlar vardır. Her kova yalnız bir rengi toplar: kırmızı, yeşil ya da mavi. Bu düzen Bayer filtre dizisidir. Her pikselde eksik iki renk komşulardan tahmin edilir: demozaikleme (demosaicing). Sonra ISP renkleri düzeltir ve değerleri ekran için sıkıştırır. Şekil 1 bütün hattı gösterir.

![Sensör ve ISP hattının blok şeması](gorsel/k3-sek-01.png)

*Şekil 1. Sensör ve ISP hattı. Üst sıra analog sensördür; ham (RAW) değeri üretir. Alt sıra dijital ISP'dir; kara seviye çıkarmadan gamaya kadar adımlar sırayla uygulanır. Gamadan önceki adımlar doğrusal ışık uzayında çalışır. SZ Şekil 2.23 aynı hattı gürültü kaynaklarıyla birlikte gösterir.*

Sıra önemlidir. Kara seviye çıkarılmadan kazanç uygulanırsa renk kayar. Gama uygulandıktan sonra ışık toplamı anlamını yitirir. Bu derste her sıra kuralını bir türetmeyle göstereceğiz.

### Matematik: adım adım

**Gösterim.** *c* ∈ {*R*, *G*, *B*} renk kanalıdır. *N*ₑ bir pikselin topladığı elektron sayısıdır. DN (digital number) ADC'nin verdiği tam sayıdır. *g* dönüşüm kazancıdır (DN/e⁻). *G* analog kazanç çarpanıdır. *b* kara seviyedir (DN). *σ*ᵣ okuma gürültüsünün standart sapmasıdır (e⁻). Doğrusal değerler [0, 1] aralığına ölçeklenir. Kod çıktısında ondalık ayırıcı noktadır; metinde virgüldür.

#### 1. Fotondan elektrona: ışınım, pozlama, kuantum verimi

Sahne ışığı lensten geçip sensöre ulaşır. SZ (2.101), sahne parlaklığı (radiance) *L* ile sensördeki ışınım (irradiance) *E* arasındaki temel radyometrik bağıntıyı verir:

![Formül: E = L\,\frac{\pi}{4}\left(\frac{d}{f}\right)^2 \cos^4\alpha . \qquad \text{(SZ 2.101)}](gorsel/k3-form-01.png)

*d* diyafram çapı, *f* odak uzaklığı, *α* eksen dışı açıdır. *d*/*f* = 1/*N*, *N* f-sayısıdır. cos⁴ *α* terimi kenarlarda kararmadır (vignetting).

![Türetme kartı: 1. Fotondan elektrona: ışınım, pozlama, kuantum verimi](gorsel/k3-tur-01.png)

*Türetme kartı: Fotondan elektrona: ışınım, pozlama, kuantum verimi (adımlar numaralı).*

**Sayısal örnek.** *λ* = 550 nm: *hc*/*λ* = 6,626×10⁻³⁴·2,998×10⁸/5,5×10⁻⁷ = 3,61×10⁻¹⁹ J. *E* = 0,01 W/m², piksel kenarı 2,9 µm (*A* = 8,41×10⁻¹² m²), *t* = 10 ms. Enerji 0,01·8,41×10⁻¹²·0,01 = 8,41×10⁻¹⁶ J. Foton sayısı 8,41×10⁻¹⁶/3,61×10⁻¹⁹ = 2329. *η* = 0,6 ile *N̄*ₑ = 1397 elektron. Kod 5. bölümde aynı sayıları verir.

Küçük piksel daha az foton toplar. SZ §2.2.3, (2.101) ve ardından gelen paragraf, bu yüzden küçük sensörlü kameraların daha gürültülü olduğunu söyler. IP kameraların çoğu 2-3 µm piksellidir.

#### 2. Atış gürültüsü: Poisson dağılımı ve varyans = ortalama

**Model.** Pozlama süresini *M* küçük dilime böl. Her dilimde bir elektron oluşma olasılığı *p* = *N̄*ₑ/*M*, dilimler bağımsız. Elektron sayısı binom dağılır: *N*ₑ ∼ Bin(*M*, *p*).

![Türetme kartı: 2. Atış gürültüsü: Poisson dağılımı ve varyans = ortalama](gorsel/k3-tur-02.png)

*Türetme kartı: Atış gürültüsü: Poisson dağılımı ve varyans = ortalama (adımlar numaralı, sonuç kutusu en altta).*

Bu gürültü sensörün kusuru değildir; ışığın parçacık doğasıdır. Hiçbir elektronik onu yok edemez. SZ §2.3 düşük ışıkta Poisson modelinin Gauss modelinden daha uygun olduğunu söyler. Büyük *μ*'de Poisson, ortalaması ve varyansı *μ* olan Gauss'a yaklaşır; bu yüzden aydınlık bölgede gürültü sinyale bağımlı bir Gauss gibi davranır.

#### 3. Ham değer modeli, kuantalama ve foton aktarım eğrisi

Sensör elektron sayısını gerilime çevirir, yükseltir ve ADC (analog-to-digital converter) ile tam sayıya çevirir. Basit model:

![Formül: \mathrm{DN} = \text{kırp}\Big(\mathrm{round}\big(g\,(N_e + n_r)\big) + b,\; 0,\; 2^{B}-1\Big), \qquad n_r \sim \mathcal{N}(0, \sigma_r^2).](gorsel/k3-form-02.png)

*B* ADC bit sayısıdır (IP kamerada çoğunlukla 10 ya da 12). *b* kara seviyedir (black level): ışık yokken bile eklenen sabit ofset (Bölüm 6).

**Kuantalama gürültüsünün varyansı.** Adım Δ olsun (burada 1 DN). Yuvarlama hatası *q* = round(*x*) − *x*. Sinyal adıma göre geniş ve düzgün dağılmışsa *q*, [−Δ/2, Δ/2] aralığında düzgün dağılır (varsayım).

![Türetme kartı: 3. Ham değer modeli, kuantalama ve foton aktarım eğrisi](gorsel/k3-tur-03.png)

*Türetme kartı: Ham değer modeli, kuantalama ve foton aktarım eğrisi (adımlar numaralı).*

**Toplam varyans.** Atış, okuma ve kuantalama gürültüsü bağımsızdır; varyanslar toplanır. Var(*aX*) = *a*²Var(*X*) kuralıyla:

![Formül: \mathrm{Var}(\mathrm{DN}) = g^2\big(\bar N_e + \sigma_r^2\big) + \frac{1}{12}.](gorsel/k3-form-03.png)

Ortalama sinyal *μ* = *E*[DN] − *b* = *g* *N̄*ₑ. *N̄*ₑ = *μ*/*g* yerine koy:

![Formül: \mathrm{Var}(\mathrm{DN}) = g\,\mu + g^2\sigma_r^2 + \frac{1}{12}.](gorsel/k3-form-04.png)

Bu doğruya foton aktarım eğrisi (photon transfer curve) denir. Eğim *g*'dir: sensörün dönüşüm kazancını düz alan çekimlerinden ölçeriz. Kesen, karanlık karenin varyansıdır. SZ §2.3 ve §10.1.2 gürültü düzeyi fonksiyonunu (noise level function) aynı fikirle, parlaklığa göre varyans olarak kestirir. Kodda *g* = 0,3839 DN/e⁻ için ölçülen eğim 0,3835'tir; karanlık kare varyansı 1,4097, kuram 0,3839²·9 + 1/12 = 1,4097.

#### 4. Analog kazanç, düşük ışık ödünleşimi ve gürültü azaltma

Düşük ışıkta sinyal küçüktür. Kamera ya pozlamayı uzatır ya da analog kazancı (ISO, AGC) artırır. SZ §2.3 "Analog gain": kazanç kuramda düşük ışıkta yardım eder, pratikte gürültüyü de büyütür. Hangisi doğru? Gürültüyü kazançtan önce ve sonra eklenen iki parçaya ayıralım.

![Türetme kartı: 4. Analog kazanç, düşük ışık ödünleşimi ve gürültü azaltma](gorsel/k3-tur-04.png)

*Türetme kartı: Analog kazanç, düşük ışık ödünleşimi ve gürültü azaltma (adımlar numaralı).*

**Sayısal örnek** (*S* = 50, `σ_ön = 2`, *σ*ₛₒₙ = 8 e⁻, `N_fw = 10 000`). *G* = 1: SNR = 50/√(50 + 4 + 64) = 50/10,86 = 4,60; DR = 20 log₁₀(10 000/8,25) = 61,7 dB. *G* = 8: *σ*ₛₒₙ²/*G*² = 64/64 = 1; SNR = 50/√(50 + 4 + 1) = 50/7,42 = 6,74; taban √(4 + 1) = 2,24; DR = 20 log₁₀(1250/2,24) = 54,9 dB. *G* = 16'da SNR yalnız 6,79'a çıkar; DR 49,6 dB'ye iner. Sonuç: kazanç, kazanç sonrası gürültü baskınken işe yarar; ötesinde yalnız dinamik aralık kaybettirir.

**Pozlama mı kazanç mı?** Pozlamayı *k* katına çıkarmak *S*'yi *k* katına çıkarır; SNR yaklaşık √*k* kat artar. Kazanç bunu yapamaz. Ama uzun pozlama hareket bulanıklığı getirir (SZ §2.3 "Shutter speed"): hız *v* piksel/s, pozlama *t* ise bulanıklık *v* *t* pikseldir. 1389 piksel/s'lik araçta 10 ms pozlama 13,9 piksel bulanıklık demektir. IP kameraların gece "yavaş deklanşör" ayarı bu ödünleşimi seçer.

**Gürültü azaltma (noise reduction, NR).** Hatırla Soru 3: *N* bağımsız ölçümün ortalaması varyansı *N* kat azaltır.

- **Zamansal NR (3D NR).** Aynı pikselin *N* kare ortalaması: std √*N* kat düşer. Kodda 8 kare için ölçülen oran 2,820, kuram √8 = 2,828. Varsayım: sahne durağandır. Hareketli nesnede kareler farklı sahne görür; ortalama hayalet (ghosting) ve iz bırakır.
- **Uzamsal NR (2D NR).** 3×3 kutu ortalaması: 9 komşu, her ağırlık 1/9. Varyans 9·(1/9)²*σ*² = *σ*²/9. Varsayım: komşular aynı değeri taşır. Kenarda bu yanlıştır; kenar bulanıklaşır. Kenar korumalı filtreler (medyan, bilateral) Ders 0005'te.

#### 5. Küresel ve kayan deklanşör

Küresel deklanşörde (global shutter) bütün satırlar aynı anda pozlanır. Kayan deklanşörde (rolling shutter) satırlar sırayla pozlanır ve okunur. CMOS sensörlerin çoğu kayan deklanşörlüdür. Bir sütundaki bütün satırlar aynı sütun okuma devresini (ADC) paylaşır; satırlar sırayla okunur. Küresel deklanşör her pikselde ek bellek ister ve pahalıdır. SZ §2.3, dipnot 10: video çekiminde her satırı ayrı pozlayıp aktaran kayan deklanşör sık kullanılır.

![Küresel ve kayan deklanşör zamanlama şeması](gorsel/k3-sek-02.png)

*Şekil 2. Mavi şeritler her satırın pozlama aralığıdır. Küresel deklanşörde (solda) bütün satırlar *t*₀ anında başlar. Kayan deklanşörde (sağda) satır *r*, *t*₀ + *rτ* anında başlar; turuncu çizgi başlangıç anlarını birleştirir. Hareketli nesne her satırda farklı bir anda görülür.*

**Yatay hareket: eğilme (skew).**

![Türetme kartı: 5. Küresel ve kayan deklanşör](gorsel/k3-tur-05.png)

*Türetme kartı: Küresel ve kayan deklanşör (adımlar numaralı).*

**Dikey hareket: uzama ya da kısalma.** Nesnenin üst kenarı `y(t) = y_0 + v_y t` ile aşağı insin. Satır *r* üst kenarı `r = y_0 + v_y (t_0 + rτ)` olduğunda görür. Çöz: `r(1 − v_y τ) = y_0 + v_y t_0`. Aynı işlem alt kenar için yapılır. Görünen yükseklik `h′ = h/(1 − v_y τ)`. Nesne tarama yönünde hareket ederse uzar (`v_y > 0`), karşı yönde kısalır.

**IP kamera örneği.** 1080 satır, *T* = 30 ms: *τ* = 27,8 µs. Soru 1'deki araç *v* = 1389 piksel/s. Eğim 1389·27,8×10⁻⁶ = 0,0386 piksel/satır; açı 2,21°. Kare boyunca kayma 0,0386·1080 = 41,7 piksel. Araç 40 piksel boyundaysa üst ve alt kenarı 0,0386·40 = 1,5 piksel kayar: fark edilmez. Ama kadrajı boydan boya kesen direk 42 piksel eğilir. Kodda 240 satır, *T* = 20 ms, *v* = 1000 piksel/s: kuram eğimi 0,08333, ölçülen 0,08336 (açı 4,765°).

Kayan deklanşör geometrik görüyü bozar. Satırlar farklı kamera pozlarına aittir; Ders 0001'in tek [*R*| *t*] modeli artık tam doğru değildir. Hareketli kamerada (araç kamerası, dron) bu etki SLAM'de ayrıca modellenir.

#### 6. Kara seviye çıkarma

Işık yokken sensör sıfır vermez. Karanlık akım (dark current) ve elektronik ofset her piksele sabit bir değer ekler. Üreticiler ayrıca bilerek bir ofset koyar: okuma gürültüsü sıfırın altına da salınır; ofset olmasaydı negatif değerler ADC'de 0'a kırpılırdı. Bu ofset kara seviyedir *b*. 12 bit sensörde tipik değer 64-256 DN'dir. Değer sensörün maskelenmiş (ışık almayan) piksellerinden ya da RAW üst verisinden okunur.

**Önerme.** Her çarpımsal adımdan (beyaz dengesi, CCM, pozlama ölçeği) önce kara seviye çıkarılmalıdır.

![Türetme kartı: 6. Kara seviye çıkarma](gorsel/k3-tur-06.png)

*Türetme kartı: Kara seviye çıkarma (adımlar numaralı).*

Kodda kara seviye çıkarılmadan hesaplanan gri dünya kazançları (0,72; 1; 1,59), doğrusu (0,57; 1; 3,26): ikisi de 1'e doğru çekilmiş. Çıktının PSNR'ı 18,42 dB'den 12,41 dB'ye düşer.

**Negatif değerleri hemen kırpma.** *z* − *b* karanlıkta gürültü yüzünden negatif olabilir. max(*z* − *b*, 0) almak ortalamayı yukarı iter: sıfır ortalamalı gürültünün pozitif yarısı kalır, negatif yarısı sıfır olur. Ortalama bu yüzden *σ*/√(2*π*) ≈ 0,4*σ* kadar artar (Gauss için *E*[max(*n*, 0)] = *σ*/√(2*π*)). Hesap işaretli sayıyla (float) yapılır; kırpma en sonda, gamadan hemen önce yapılır.

#### 7. Bayer filtre dizisi ve iki doğrusal demozaikleme

Her fotodiyot yalnız ışık miktarını ölçer, rengi ayırt etmez. Renk için her pikselin önüne bir filtre konur. En yaygın düzen Bayer desenidir (SZ §2.3.2, Şekil 2.30): yeşil filtreler satranç tahtası gibi piksellerin yarısını kaplar; kırmızı ve mavi dörtte birer paylaşır. Yeşilin iki katı olmasının nedeni: parlaklık sinyali en çok yeşilden gelir ve görme sistemi parlaklıktaki ince ayrıntıya renk ayrıntısından çok daha duyarlıdır (SZ §2.3.2). Bu derste deseni sol üst 2×2 bloğuyla adlandırıyoruz: RGGB.

![RGGB Bayer deseni ve iki doğrusal demozaik çekirdekleri](gorsel/k3-sek-03.png)

*Şekil 3. Solda RGGB Bayer deseni. Ortada ve sağda iki doğrusal demozaik çekirdekleri. Her kanal önce kendi maskesiyle çarpılır (başka renkteki pikseller 0 olur), sonra çekirdekle süzülür. Aynı çekirdek her piksel türünde doğru ortalamayı verir; tablo Bölüm 7'de.*

**Tanım.** Ham düzlem *z*(*i*, *j*). Kanal maskesi `m_c (i, j) ∈ {0, 1}`: piksel *c* filtresi taşıyorsa 1. RGGB için `m_R = [i çift][j çift]`, `m_B = [i tek][j tek]`, `m_G = 1 − m_R − m_B`. İki doğrusal demozaik:

![Formül: \hat I_G = K_G * (m_G \odot z), \qquad \hat I_R = K_{RB} * (m_R \odot z), \qquad \hat I_B = K_{RB} * (m_B \odot z).](gorsel/k3-form-05.png)

⊙ eleman eleman çarpımdır, \* konvolüsyondur (çekirdekler simetrik; korelasyonla aynı sonuç, ayrıntı Ders 0005).

**Önerme.** Bu iki çekirdek her piksel türünde bilinen değeri korur ve eksik değeri en yakın aynı renkli komşuların ortalamasıyla doldurur. İspat, her durumu tek tek denetlemektir. `K_RB`'nin ağırlıkları: merkez 4/4, yatay ve dikey komşu 2/4, çapraz komşu 1/4.

![Tablo](gorsel/k3-tab-01.png)

Mavi kanal simetriktir (R ile B yer değiştirir). `K_G` için: G yerinde merkez ağırlığı 4/4, dört yatay-dikey komşu R ya da B olduğundan maskede sıfırdır; çapraz ağırlıklar zaten 0'dır. Değer korunur. R ya da B yerinde dört yatay-dikey komşunun hepsi G'dir; her biri 1/4 ağırlıkla toplanır: ortalama. ∎

**Neden "iki doğrusal".** Tek boyutta iki örnek arasındaki orta noktanın doğrusal ara değerlemesi (*a* + *b*)/2'dir. Çekirdek [1 2 1]/2 bunu yapar: bilinen noktada 1, komşuda 1/2. `K_RB = (1/4)[1 2 1]^T[1 2 1]`, yani iki yönde ayrı ayrı doğrusal ara değerlemedir: iki doğrusal (bilinear). Yeşil noktalar satranç tahtası (quincunx) kafesindedir; `K_G` bu kafeste ayrılabilir değildir.

**Örtüşme ve yanlış renk.** R ve B her yönde iki pikselde bir örneklenir. Örnekleme hızı yarıya iner; Nyquist sınırı da yarıya iner (SZ §2.3.1). İnce desende (çit, gömlek çizgisi) R ve B kanalları farklı örtüşür. Sonuç sahnede olmayan renkli saçaklar (false color) ve fermuar deseni (zippering) olur (SZ §10.3.1). Kenar duyarlı yöntemler ara değerlemeyi kenar boyunca yapar. OpenCV'de `_EA` (kenar duyarlı) ve `_VNG` (değişken sayıda gradyan) sürümleri vardır. Kodda gürültüsüz mozaikte PSNR: iki doğrusal 38,30 dB, `_VNG` 41,19 dB. `_EA` bu görüntüde 38,18 dB verdi; kazancı görüntüye bağlıdır.

**OpenCV adlandırması.** OpenCV'nin iki harfli adları (`COLOR_BayerBG2BGR` gibi) sol üst bloğu değil, ikinci satırın ikinci ve üçüncü pikselini anlatır. RGGB desende ikinci satır "G B G B"'dir; ikinci ve üçüncü piksel "B G"'dir. Bu yüzden RGGB için doğru sabit `COLOR_BayerBG2BGR`'dir. OpenCV 5.1.0'da dört harfli eş ad `COLOR_BayerRGGB2BGR` de vardır ve aynı sayıdır (46). Kodun 2. bölümü bunu sentetik desenle gösterir: RGGB desene `COLOR_BayerRG2BGR` uygulamak kırmızı ile maviyi yer değiştirir.

#### 8. Beyaz dengesi: gri dünya varsayımı ve kanal kazançları

Aynı beyaz kâğıt akkor lambada turuncu, gölgede mavi ölçülür. İnsan görmesi bunu kendiliğinden düzeltir; kamera düzeltmelidir. SZ §2.3.2 "Color balance": en basit düzeltme her kanalı ayrı bir çarpanla çarpmaktır, yani köşegen bir matris uygulamaktır.

![Türetme kartı: 8. Beyaz dengesi: gri dünya varsayımı ve kanal kazançları](gorsel/k3-tur-07.png)

*Türetme kartı: Beyaz dengesi: gri dünya varsayımı ve kanal kazançları (adımlar numaralı).*

**Varsayım yanlışsa.** 3. adımda `ρ̄_c` eşit değilse `k_c = (L_G/L_c)·(ρ̄_G/ρ̄_c)` çıkar. İkinci çarpan sahnenin kendi renginden gelen yanılmadır. Kodda `fruits.jpg` sahnesi turuncu ağırlıklıdır: `ρ̄_G/ρ̄_c = (0,746; 1; 1,793)`. Gerçek kazançlar (0,769; 1; 1,818); gri dünya (0,769·0,746; 1; 1,818·1,793) = (0,574; 1; 3,26) verir. Kod tam bunu ölçer. Sonuç: turuncu meyveler maviye kayar (Şekil 5, panel 3a); PSNR 18,42 dB, gerçek kazançla 30,31 dB.

Pratikte ISP'ler gri dünyayı sağlamlaştırır: doygun ve çok karanlık pikselleri dışlar, yalnız griye yakın pikselleri kullanır ya da en parlak yüzeyi beyaz sayar. Sabit IP kamerada beyaz dengesi sahnedeki büyük renkli bir nesne (kırmızı kamyon) girince kayabilir; bu da modelin girdisini kare kare değiştirir.

#### 9. Renk düzeltme matrisi (CCM)

Sensörün kırmızı, yeşil, mavi filtrelerinin spektral duyarlılığı standart renk uzayının (sRGB) ana renkleriyle aynı değildir. Filtreler örtüşür: kırmızı filtre biraz yeşil de geçirir. Kamera RGB'si *x*, doğrusal sRGB *s* ise yaklaşık `x = M_cams` yazılır (3×3). Düzeltme *s* = *C* *x*, `C = M_cam^(−1)`. Bu matrise renk düzeltme matrisi (color correction matrix, CCM) denir. SZ §2.3.2 bunu "color twist", yani genel 3×3 renk dönüşümü olarak anar.

![Türetme kartı: 9. Renk düzeltme matrisi (CCM)](gorsel/k3-tur-08.png)

*Türetme kartı: Renk düzeltme matrisi (CCM) (adımlar numaralı).*

#### 10. Gama ve sRGB aktarım eğrisi

SZ §2.3.2 "Gamma": eski CRT ekranların parlaklığı gerilime doğrusal bağlı değildi, `B = V^γ`, *γ* ≈ 2,2 (SZ 2.110). Kamera bunu dengelemek için ölçtüğü parlaklığı ters gamadan geçirirdi: `Y′ = Y^(1/γ)` (SZ 2.111). Bugün CRT yok; ama gama kalır, çünkü 8 bitlik kodları göze göre dağıtır: karanlık bölgede daha çok kod, aydınlıkta daha az. Görme sistemi göreli farklara duyarlıdır.

**sRGB eğrisi** (kaynak notunda doğrulandı). Doğrusal *c* ∈ [0, 1]'den kodlu *c*′'ye:

![Formül: c' = \begin{cases} 12{,}92\,c, & c \le 0{,}0031308 \\ 1{,}055\,c^{1/2{,}4} - 0{,}055, & c > 0{,}0031308 \end{cases} \qquad c = \begin{cases} c'/12{,}92, & c' \le 0{,}04045 \\ \left(\dfrac{c' + 0{,}055}{1{,}055}\right)^{2{,}4}, & c' > 0{,}04045 \end{cases}](gorsel/k3-form-06.png)

![Türetme kartı: 10. Gama ve sRGB aktarım eğrisi](gorsel/k3-tur-09.png)

*Türetme kartı: Gama ve sRGB aktarım eğrisi (adımlar numaralı).*

![sRGB aktarım eğrisi ve doğrusal ile kodlu ortalama farkı](gorsel/k3-sek-04.png)

*Şekil 4. Mavi: sRGB aktarım eğrisi; ince çapraz: doğrusal kodlama. Turuncu: doğrusal ortalama 0,5, kodlu 0,735 olur. Yeşil: kodlu 0,5 aslında doğrusal 0,214 ışıktır. Sayılar kodun 4. bölümünden.*

**Doğrusal ve gama kodlu değer farkı.** Işık toplanır: iki ışık kaynağının toplamı fiziksel olarak doğrusal uzayda toplanır. Bulanıklaştırma, yeniden boyutlandırma, pozlama birleştirme ve beyaz dengesi doğrusal uzayda doğrudur. SZ §2.3.2: fotometrik stereo ve bulanıklık giderme gibi nicel işlerde önce gama geri alınmalıdır; öznitelik eşleme gibi işlerde çoğunlukla gerekmez. JPEG, PNG ve video kareleri kodludur. Modeller de kodlu değerle eğitilir. Bu yüzden: (1) eğitimde ve kullanımda aynı uzayı kullan; (2) fizik taklit eden artırmaları (pozlama değişimi, gölge) doğrusal uzayda yap, sonra yeniden kodla.

#### 11. IP kamerada WDR/HDR birleştirme

Gerçek sahnenin parlaklık aralığı tek bir pozlamanın sığdırabileceğinden çok geniştir (SZ §10.2, Şekil 10.11: karanlık odadan güneşe 1: 2 000 000). Kapı girişini izleyen kamerada içerisi karanlık, kapı aralığı güneşlidir. Geniş dinamik aralık (wide dynamic range, WDR) ya da yüksek dinamik aralık (high dynamic range, HDR) birleştirme bunu çözer. SZ §10.2 üç adım verir: tepki eğrisini kestir, ışınım haritasını birleştir, ton eşle.

![Türetme kartı: 11. IP kamerada WDR/HDR birleştirme](gorsel/k3-tur-10.png)

*Türetme kartı: IP kamerada WDR/HDR birleştirme (adımlar numaralı).*

Kodda ışınım 1'den 10 000'e uzanır. Uzun pozlama 500'ün üstünde doyar; [1000, 10 000) onluğunda göreli RMS hata 0,81'dir. Kısa pozlama karanlıkta okuma gürültüsünde boğulur (göreli hata 2,29). Birleşik kestirim her onlukta ikisinin en iyisine eşit ya da daha iyidir: [100, 1000) aralığında 0,0315 (uzun 0,1727, kısa 0,0784).

**IP kamerada uygulama.** Üç yaygın yol: (1) çok pozlamalı WDR: kısa ve uzun pozlama ardışık ya da satır satır iç içe (line-interleaved) okunur; (2) çift dönüşüm kazancı: aynı pozlama iki kazançla okunur; (3) "dijital WDR": tek pozlamada yerel ton eşleme. Birinci yolda iki pozlama farklı anlardadır: hareketli nesnede iki kopya, renk saçağı ya da hayalet çıkar. Birleşik ışınım 8 bitlik H.264 akışına sığmaz; ISP ton eşleme (tone mapping, SZ §10.2.1) yapar. Ton eşleme yerel kontrastı değiştirir; gece ve gündüz modelin gördüğü kontrast farklılaşır.

#### 12. Gece IR modu ve tek kanallı görüntü

Silikon yaklaşık 1100 nm'ye kadar kızılötesi (infrared, IR) ışığa duyarlıdır. Gündüz bir IR-kesme filtresi (IR-cut filter) bu ışığı keser; yoksa renkler bozulur. Gece kamera filtreyi mekanik olarak çeker (ICR, IR-cut removable) ve 850 nm IR LED'lerini yakar.

![Türetme kartı: 12. Gece IR modu ve tek kanallı görüntü](gorsel/k3-tur-11.png)

*Türetme kartı: Gece IR modu ve tek kanallı görüntü (adımlar numaralı).*

#### 13. ISP ayarları model girdisini değiştirir

IP kamera menüsünde keskinlik, gürültü azaltma, kontrast, doygunluk ayarları vardır. Kurulumcu bunları göze göre ayarlar. Model ise bu ayarlarla eğitilmemiş olabilir.

**Keskinleştirme (bulanık maske, unsharp mask).** *y* = *x* + *a* (*x* − bulanık(*x*)) = (1 + *a*) *x* − *a* bulanık(*x*). *a* keskinleştirme miktarıdır. Bulanık olarak 3×3 kutu ortalaması al. Gürültü bağımsız ve varyansı *σ*² olsun (beyaz gürültü varsayımı).

![Türetme kartı: 13. ISP ayarları model girdisini değiştirir](gorsel/k3-tur-12.png)

*Türetme kartı: ISP ayarları model girdisini değiştirir (adımlar numaralı).*

**Gürültü azaltma** varyansı küçültür ama ayrıntıyı da siler (Bölüm 4). İkisi birlikte, sırasıyla, girdiyi belirgin biçimde değiştirir. Kodda `fruits.jpg` gri sürümünde *σ* = 6 gürültüyle dört ayar denendi. FAST köşe dedektörü (ayrıntı Ders 0006) aynı eşikle: temiz 1363 nokta; gürültülü 2166; gürültü azaltmalı 361; keskinleştirmeli 7442. Laplace varyansı (keskinlik ölçüsü) 20'den 3547'ye kadar değişir. Aynı sahne, aynı model; yalnız ISP ayarı farklı. Dedektörün eşiği bir ayarda doğru, ötekinde yanlıştır.

> **Sonuç: ISP ayarları.** Kamera ayarlarını model girdisinin parçası say. Kurulumda ayarları sabitle ve kaydet. Eğitim verisini aynı ayarla topla ya da eğitimde keskinleştirme, bulanıklık ve gürültü artırması kullan. Ayar değişince doğrulama setini yeniden ölç.

### Elle örnek

10 bitlik bir sensör (tavan 1023), kara seviye *b* = 64, RGGB deseni. 4×4 ham kare:

![Formül: z = \begin{pmatrix} 264 & 464 & 280 & 480 \\ 444 & 164 & 460 & 172 \\ 272 & 476 & 288 & 488 \\ 452 & 168 & 468 & 176 \end{pmatrix}, \quad \text{desen} \begin{pmatrix} R & G & R & G \\ G & B & G & B \\ R & G & R & G \\ G & B & G & B \end{pmatrix}.](gorsel/k3-form-07.png)

Satır ve sütunları 0'dan sayıyoruz. Kenar pikselleri tam komşuluğa sahip değil; ortadaki 2×2 bloğu (satır 1-2, sütun 1-2) hesaplıyoruz.

#### Adım 1: kara seviye çıkarma

Her elemandan 64 çıkar:

![Formül: x = z - 64 = \begin{pmatrix} 200 & 400 & 216 & 416 \\ 380 & 100 & 396 & 108 \\ 208 & 412 & 224 & 424 \\ 388 & 104 & 404 & 112 \end{pmatrix}.](gorsel/k3-form-08.png)

#### Adım 2: iki doğrusal demozaik

- **(1,1), B yeri.** B = 100 (kendisi). G = dört yatay-dikey komşu: (400 + 380 + 396 + 412)/4 = 1588/4 = 397. R = dört çapraz: (200 + 216 + 208 + 224)/4 = 848/4 = 212.
- **(1,2), B satırındaki G.** G = 396. R = üst ve alt: (216 + 224)/2 = 220. B = sol ve sağ: (100 + 108)/2 = 104.
- **(2,1), R satırındaki G.** G = 412. R = sol ve sağ: (208 + 224)/2 = 216. B = üst ve alt: (100 + 104)/2 = 102.
- **(2,2), R yeri.** R = 224. G = (396 + 404 + 412 + 424)/4 = 1636/4 = 409. B = dört çapraz: (100 + 108 + 104 + 112)/4 = 424/4 = 106.

#### Adım 3: gri dünya kazançları (dört piksel üzerinden)

Ortalamalar: *R̄* = (212 + 220 + 216 + 224)/4 = 218; *Ḡ* = (397 + 396 + 412 + 409)/4 = 1614/4 = 403,5; *B̄* = (100 + 104 + 102 + 106)/4 = 103. Kazançlar: `k_R = 403,5/218 = 1,8509`; `k_G = 1`; `k_B = 403,5/103 = 3,9175`.

(1,1) pikseli: *R* = 212·1,8509 = 392,39; *G* = 397; *B* = 100·3,9175 = 391,75. Piksel artık neredeyse gridir: gri dünya varsayımı bu dört pikseli gri saydı.

#### Adım 4: normalizasyon

Beyaz seviyesi kara seviye çıkarılmış tavandır: 1023 − 64 = 959. Böl: (392,39; 397; 391,75)/959 = (0,4092; 0,4140; 0,4085).

#### Adım 5: CCM

![Formül: C = \begin{pmatrix} 1{,}6 & -0{,}4 & -0{,}2 \\ -0{,}3 & 1{,}5 & -0{,}2 \\ 0 & -0{,}5 & 1{,}5 \end{pmatrix} \quad (\text{satır toplamları } 1).](gorsel/k3-form-09.png)

- *R*′ = 1,6·0,4092 − 0,4·0,4140 − 0,2·0,4085 = 0,6547 − 0,1656 − 0,0817 = 0,4074.
- *G*′ = −0,3·0,4092 + 1,5·0,4140 − 0,2·0,4085 = −0,1228 + 0,6210 − 0,0817 = 0,4165.
- *B*′ = 0 − 0,5·0,4140 + 1,5·0,4085 = −0,2070 + 0,6128 = 0,4058.

Gri bir piksel CCM'den sonra da yaklaşık gri kalır: satır toplamı 1 koşulu (Bölüm 9).

#### Adım 6: sRGB gaması

Üçü de eşiğin (0,0031308) üstünde; ikinci parça kullanılır. *R*′ için: ln 0,4074 = −0,8980; /2,4 = −0,3742; `e^(−0,3742) = 0,6879`; 1,055·0,6879 − 0,055 = 0,6707. 8 bit: 0,6707·255 = 171,0 → 171. Aynı yolla *G*′ → 0,6774 → 173, *B*′ → 0,6695 → 171.

Doğrusal 0,41 değeri 8 bitte 171 olur, 105 değil (0,41·255 = 104,6). Gama orta tonları yukarı taşır.

#### Adım 7: OpenCV ile denetim

Kara seviye çıkarılmış 4×4 diziyi `uint16` olarak `cv2.cvtColor(..., cv2.COLOR_BayerRGGB2BGR)`'a ver. Orta 2×2 blok RGB sırasıyla [212, 397, 100], [220, 396, 104], [216, 412, 102], [224, 409, 106] çıkar: elle bulduğumuzla aynı, fark 0 (kod 1. bölüm).

### Kod: sıfırdan ve doğrulama

Dosya: `asama-4/kod/0003_isp_hatti.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0003_isp_hatti.py`. Yalnız CPU, yaklaşık 5 saniye. Tohum sabit (`default_rng(0)`); iki çalıştırmanın çıktısı birebir aynı. Ortam: Python 3.12, NumPy 2.5.5, OpenCV contrib 5.1.0, Matplotlib 3.11.2. Girdi: `asama-4/veri/opencv/fruits.jpg`; dosya yoksa kod indirme adresini yazar.

**Yardımcı fonksiyonlar.**

- `srgb_kodla(c)`, `srgb_coz(v)`: Bölüm 10'un iki parçalı formülü. `np.where` iki parçayı da hesaplar, koşula göre seçer.
- `bayer_maskeleri(h, w)`: `np.mgrid` ile satır ve sütun indisleri; çift-çift R, tek-tek B, kalanı G.
- `mozaikle(rgb)`: her pikselde yalnız desenin kanalını tutar. Sentetik RAW üretir.
- `korelasyon3(img, k)`: 3×3 korelasyon. Görüntüyü 1 piksel yansıtarak genişletir (`np.pad(..., mode="reflect")`, OpenCV'nin `BORDER_REFLECT_101`'i). Dokuz kaydırılmış dilimi ağırlıklarıyla toplar: döngü 9 adımdır, piksel döngüsü yoktur.
- `demozaik_iki_dogrusal(raw)`: Bölüm 7'nin üç satırlık formülü: maske, çarp, çekirdekle süz.
- `gri_dunya(rgb)`: kanal ortalamaları ve `k_c = x̄_G/x̄_c`.

**Bölümler.**

1. Elle örnek: 4×4 ham kare; her ara sonuç basılır; orta blok `cv2.cvtColor` ile karşılaştırılır.
2. Bayer adları: RGGB desenli sabit renk (R=200, G=100, B=50); beş sabitin (4,4) pikseldeki sonucu.
3. Sentetik RAW hattı. `fruits.jpg` sRGB'den doğrusala çözülür ve sahne sayılır. Kamera uzayı `M_cam = C^(−1)`, sıcak ışık *L* = (1,30; 1; 0,55). Sensör: değer 1'de 6000 e⁻, tam kuyu 10 000 e⁻, Poisson atış gürültüsü, *σ*ᵣ = 3 e⁻, 12 bit, kara seviye 256. ISP: kara seviye çıkar ve pozlamayı normalleştir (`(DN - BL) / (g * Q)`, işaretli), demozaik, gri dünya ya da gerçek kazanç, CCM, kırp, sRGB. Karşılaştırma: aynı `uint16` mozaik üzerinde NumPy ve `cv2.cvtColor`; eşik iç bölgede en çok 1 DN (yuvarlama farkı). Ayrıca demozaik yöntemleri ve 24 yamalı kartla CCM kestirimi.
4. sRGB: süreklilik, türev, gidiş-dönüş, ortalama örneği, karanlık bölgedeki kod sayısı.
5. Gürültü: foton sayısı örneği; Poisson varyansı; kuantalama 1/12; foton aktarım eğimi ve karanlık kare; kazanç-SNR tablosu (kuram ve 400 000 örnekli benzetim); 8 kare ortalaması.
6. Kayan deklanşör: 240×320 kare, 20 ms okuma, 1000 piksel/s çubuk; her satırın çubuk merkezi bulunur, `np.polyfit` ile eğim ölçülür.
7. WDR: 4 onluk ışınım, uzun ve 1/32 kısa pozlama; ters varyans ağırlıklı birleştirme; onluk başına göreli hata.
8. Gece IR: gri görüntü üç kanala kopyalanır; HSV kırmızı eşiği ve ImageNet normalizasyonu.
9. ISP ayarları: düz alanda keskinleştirme ve kutu filtresinin varyans çarpanı; `fruits.jpg`'de dört ayarın FAST ve Laplace etkisi.

```
"""Ders 0003 — Sensör ve ISP hattı.

Bölümler:
  1. Elle örnek: 4x4 RGGB ham karede kara seviye, iki doğrusal demozaik, gri dünya, CCM, sRGB
  2. OpenCV Bayer adları: sentetik desenle hangi sabit doğru?
  3. Sentetik RAW hattı (fruits.jpg'den): NumPy hattı ve cv2.cvtColor ile karşılaştırma
  4. sRGB eğrisi: süreklilik, gidiş-dönüş, doğrusal ve gama kodlu ortalama
  5. Gürültü: Poisson varyansı, kuantalama, foton aktarım eğrisi, kazanç-SNR, kare ortalaması
  6. Kayan deklanşör: hareketli çubukta eğim
  7. WDR/HDR: iki pozlamanın birleştirilmesi
  8. Gece IR modu: tek kanallı görüntünün renk eşiğine ve normalizasyona etkisi
  9. ISP ayarları: keskinleştirme ve gürültü azaltmanın model girdisine etkisi
Bu derste kamera karesi yerine OpenCV örnek görüntüsü (fruits.jpg) ve sentetik veri kullanılır.
Yalnız CPU, birkaç saniye. Tohum sabit.
"""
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


# ---------------------------------------------------------------- temel işlevler
def srgb_kodla(c):
    """Doğrusal [0,1] -> sRGB kodlu [0,1] (parçalı eğri)."""
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def srgb_coz(v):
    """sRGB kodlu [0,1] -> doğrusal [0,1] (srgb_kodla'nın tersi)."""
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))


def bayer_maskeleri(h, w):
    """RGGB deseni için üç mantıksal maske (R, G, B). (0,0) pikseli R."""
    y, x = np.mgrid[0:h, 0:w]
    R = (y % 2 == 0) & (x % 2 == 0)
    B = (y % 2 == 1) & (x % 2 == 1)
    G = ~(R | B)
    return R, G, B


def mozaikle(rgb):
    """(H,W,3) doğrusal RGB -> (H,W) RGGB ham düzlem: her piksel tek kanal tutar."""
    R, G, B = bayer_maskeleri(*rgb.shape[:2])
    return rgb[..., 0] * R + rgb[..., 1] * G + rgb[..., 2] * B


def korelasyon3(img, k):
    """3x3 çekirdekle korelasyon; kenar yansıtma (BORDER_REFLECT_101 ile aynı)."""
    p = np.pad(img, 1, mode="reflect")
    h, w = img.shape
    out = np.zeros_like(img, dtype=np.float64)
    for dy in range(3):
        for dx in range(3):
            out += k[dy, dx] * p[dy:dy + h, dx:dx + w]
    return out


K_G = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4.0     # yeşil çekirdeği
K_RB = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4.0    # kırmızı/mavi çekirdeği


def demozaik_iki_dogrusal(raw):
    """RGGB ham düzlem -> (H,W,3) RGB, iki doğrusal ara değerleme.
    Her kanal: bilinen pikseller kalır, eksikler komşu ortalaması (çekirdek K_G ya da K_RB)."""
    R, G, B = bayer_maskeleri(*raw.shape)
    r = korelasyon3(raw * R, K_RB)
    g = korelasyon3(raw * G, K_G)
    b = korelasyon3(raw * B, K_RB)
    return np.stack([r, g, b], axis=-1)


def gri_dunya(rgb, maske=None):
    """Gri dünya kazançları: g_c = ort(G) / ort(c). G kazancı 1."""
    v = rgb.reshape(-1, 3) if maske is None else rgb[maske]
    m = v.mean(axis=0)
    return m[1] / m


def psnr(a, b, tepe=1.0):
    return 10 * np.log10(tepe ** 2 / np.mean((a - b) ** 2))


CCM = np.array([[1.60, -0.40, -0.20],
                [-0.30, 1.50, -0.20],
                [0.00, -0.50, 1.50]])           # satır toplamları 1: beyaz korunur


# ================================================================ 1. Elle örnek
print("=== 1. Elle örnek: 4x4 RGGB, 10 bit, kara seviye 64 ===")
BL1, WL1 = 64, 1023
raw4 = np.array([[264, 464, 280, 480],
                 [444, 164, 460, 172],
                 [272, 476, 288, 488],
                 [452, 168, 468, 176]], dtype=np.float64)
d4 = raw4 - BL1
print("kara seviye çıkarılmış:\n", d4)
rgb4 = demozaik_iki_dogrusal(d4)
print("orta 2x2 blok (satır 1-2, sütun 1-2), R G B:")
for (i, j) in [(1, 1), (1, 2), (2, 1), (2, 2)]:
    print(f"  ({i},{j}):", rgb4[i, j])
blok = rgb4[1:3, 1:3]
kaz = gri_dunya(blok)
print("blok ortalaması R G B:", blok.reshape(-1, 3).mean(0), " gri dünya kazançları:", kaz)
wb4 = blok * kaz
p11 = wb4[0, 0] / (WL1 - BL1)
print("(1,1) beyaz dengesi sonrası:", wb4[0, 0], " normalleştirilmiş:", p11)
c11 = CCM @ p11
print("(1,1) CCM sonrası:", c11)
s11 = srgb_kodla(c11)
print("(1,1) sRGB [0,1]:", s11, " 8 bit:", np.round(s11 * 255).astype(int))
u16 = d4.astype(np.uint16)
cv4 = cv2.cvtColor(u16, cv2.COLOR_BayerRGGB2BGR)[..., ::-1]   # BGR -> RGB
print("cv2 orta 2x2 (RGB):", cv4[1:3, 1:3].reshape(-1, 3).tolist())
print("orta 2x2 en büyük fark (cv2 - NumPy):", np.abs(cv4[1:3, 1:3] - rgb4[1:3, 1:3]).max())

# ================================================================ 2. Bayer adları
print("\n=== 2. OpenCV Bayer sabitleri, RGGB deseni (R=200, G=100, B=50) ===")
m = np.zeros((8, 8), np.uint8)
m[0::2, 0::2], m[0::2, 1::2], m[1::2, 0::2], m[1::2, 1::2] = 200, 100, 100, 50
for ad in ["COLOR_BayerRGGB2BGR", "COLOR_BayerBG2BGR", "COLOR_BayerRG2BGR",
           "COLOR_BayerGB2BGR", "COLOR_BayerGR2BGR"]:
    kod = getattr(cv2, ad)
    print(f"{ad:22s} = {kod}  -> (4,4) BGR: {cv2.cvtColor(m, kod)[4, 4]}")
print("doğru sonuç BGR = [50 100 200]")

# ================================================================ 3. Sentetik RAW hattı
print("\n=== 3. Sentetik RAW: fruits.jpg -> doğrusal sahne -> sensör -> ISP ===")
yol = VERI / "fruits.jpg"
if not yol.exists():
    raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/fruits.jpg")
ref_srgb = cv2.imread(str(yol))[..., ::-1].astype(np.float64) / 255.0   # RGB, [0,1]
ref_lin = srgb_coz(ref_srgb)                                            # sahne: doğrusal RGB
H, W = ref_lin.shape[:2]
M_cam = np.linalg.inv(CCM)                # kamera duyarlılığı: sRGB doğrusal -> kamera RGB
L_isik = np.array([1.30, 1.00, 0.55])     # sıcak ışık (akkor lamba benzeri), G = 1
cam = (ref_lin @ M_cam.T) * L_isik        # kamera uzayında doğrusal değer
print("M_cam satır toplamları:", M_cam.sum(1))
FW, Q = 10000.0, 6000.0                   # tam kuyu (e-), değer 1'deki elektron
BL, WL = 256, 4095                        # 12 bit, kara seviye
g = (WL - BL) / FW                        # DN / e-
SIG_R = 3.0                               # okuma gürültüsü (e-)
ideal_mozaik = mozaikle(cam)
elektron = np.minimum(rng.poisson(np.clip(ideal_mozaik, 0, None) * Q), FW)
DN = np.clip(np.round(g * (elektron + rng.normal(0, SIG_R, elektron.shape))) + BL, 0, WL)
print(f"kazanç g = {g:.4f} DN/e-, ham DN aralığı [{DN.min():.0f}, {DN.max():.0f}]")

ham = (DN - BL) / (g * Q)                 # kara seviye çıkar, pozlamayı normalleştir (işaretli)
rgb_cam = demozaik_iki_dogrusal(ham)
kaz_gd = gri_dunya(rgb_cam)
kaz_dogru = 1.0 / L_isik
print("gri dünya kazançları:", kaz_gd, " gerçek kazançlar (1/L):", kaz_dogru)
sahne_ort = (ref_lin @ M_cam.T).reshape(-1, 3).mean(0)
print("sahnenin kamera uzayındaki ortalaması (ışıksız):", sahne_ort,
      " -> gri dünyanın yanılma çarpanı ort(G)/ort(c):", sahne_ort[1] / sahne_ort)
def hatti_bitir(rgb, kaz):
    lin = np.clip((rgb * kaz) @ CCM.T, 0, 1)
    return srgb_kodla(lin)
cikis_gd = hatti_bitir(rgb_cam, kaz_gd)
cikis_dogru = hatti_bitir(rgb_cam, kaz_dogru)
ic = (slice(2, -2), slice(2, -2))
print(f"PSNR (sRGB, iç bölge): gri dünya {psnr(cikis_gd[ic], ref_srgb[ic]):.2f} dB, "
      f"gerçek kazanç {psnr(cikis_dogru[ic], ref_srgb[ic]):.2f} dB")
# gürültüsüz mozaikte yalnız demozaik hatası
dem_ideal = demozaik_iki_dogrusal(ideal_mozaik)
print(f"yalnız demozaik hatası (gürültüsüz, doğrusal kamera uzayı) PSNR: "
      f"{psnr(dem_ideal[ic], cam[ic], tepe=cam.max()):.2f} dB")
# kara seviye unutulursa
ham_yanlis = DN / (g * Q)
rgb_yanlis = demozaik_iki_dogrusal(ham_yanlis)
print("kara seviye çıkarılmadan gri dünya kazançları:", gri_dunya(rgb_yanlis))
print(f"kara seviye unutulunca PSNR: {psnr(hatti_bitir(rgb_yanlis, gri_dunya(rgb_yanlis))[ic], ref_srgb[ic]):.2f} dB")
# cv2 ile karşılaştırma: aynı uint16 mozaik
u16 = np.clip(DN - BL, 0, None).astype(np.uint16)
ocv = cv2.cvtColor(u16, cv2.COLOR_BayerRGGB2BGR)[..., ::-1].astype(np.float64)
biz = np.rint(demozaik_iki_dogrusal(u16.astype(np.float64)))
fark = np.abs(ocv - biz)
print(f"cv2.cvtColor ile fark (DN, 12 bit): iç bölge en büyük {fark[ic].max():.0f}, "
      f"ortalama {fark[ic].mean():.4f}; tam kare en büyük {fark.max():.0f}")
print("iç bölgede farklı piksel oranı:", f"{(fark[ic] > 0).mean():.4%}")
esik = 1
print(f"DOĞRULAMA iç bölge en büyük fark <= {esik} DN:", fark[ic].max() <= esik)
# demozaik yöntemleri: gürültüsüz 8 bit mozaikte doğruluk
gercek8 = np.clip(np.rint(cam / cam.max() * 255), 0, 255)
moz8 = mozaikle(gercek8).astype(np.uint8)
print("demozaik yöntemi, PSNR (8 bit, iç bölge, gürültüsüz):")
yontemler = {"NumPy iki doğrusal": np.rint(demozaik_iki_dogrusal(moz8.astype(np.float64))),
             "cv2 varsayılan": cv2.cvtColor(moz8, cv2.COLOR_BayerRGGB2BGR)[..., ::-1],
             "cv2 _EA (kenar duyarlı)": cv2.cvtColor(moz8, cv2.COLOR_BayerRGGB2BGR_EA)[..., ::-1],
             "cv2 _VNG": cv2.cvtColor(moz8, cv2.COLOR_BayerRGGB2BGR_VNG)[..., ::-1]}
for ad, im in yontemler.items():
    print(f"  {ad:24s} {psnr(im[ic].astype(np.float64), gercek8[ic], tepe=255):.2f} dB")
# CCM: renk kartından en küçük kareler kestirimi ve gürültü büyütmesi
s_kart = rng.uniform(0.05, 0.9, (24, 3))                       # 24 yamalı kart, doğrusal sRGB
c_kart = s_kart @ M_cam.T + rng.normal(0, 0.002, (24, 3))      # kamera ölçümü (beyaz dengeli)
C_t, *_ = np.linalg.lstsq(c_kart, s_kart, rcond=None)          # c C^T = s  ->  C^T
C_kest = C_t.T
print("kestirilen CCM:\n", C_kest, "\nen büyük fark (gerçek CCM ile):", f"{np.abs(C_kest - CCM).max():.4f}",
      " satır toplamları:", C_kest.sum(1))
n = rng.normal(0, 1.0, (200000, 3))
print("CCM sonrası gürültü std (girdi 1):", (n @ CCM.T).std(0), " kuram:", np.sqrt((CCM ** 2).sum(1)))

fig, ax = plt.subplots(1, 6, figsize=(18, 3.4))
y0, x0 = 150, 150                          # yakın plan penceresi
pen = (slice(y0, y0 + 120), slice(x0, x0 + 120))
moz_gor = np.zeros((H, W, 3))
for c, mk in enumerate(bayer_maskeleri(H, W)):
    moz_gor[..., c] = np.clip(ham, 0, 1) * mk
basliklar = ["1. Ham mozaik (doğrusal)", "2. Demozaik (beyaz dengesi yok)",
             "3a. Gri dünya + CCM + sRGB", "3b. Gerçek kazanç + CCM + sRGB",
             "4. cv2.cvtColor + 3b adımları", "Gerçek (fruits.jpg)"]
goruntuler = [srgb_kodla(moz_gor), srgb_kodla(np.clip(rgb_cam, 0, 1)), cikis_gd, cikis_dogru,
              hatti_bitir(ocv / (g * Q), kaz_dogru), ref_srgb]
for a, im, bs in zip(ax, goruntuler, basliklar):
    a.imshow(np.clip(im[pen], 0, 1), interpolation="nearest")
    a.set_title(bs, fontsize=9)
    a.axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0003_isp_adimlari.png", dpi=110)
plt.close(fig)

# ================================================================ 4. sRGB eğrisi
print("\n=== 4. sRGB eğrisi ===")
t = 0.0031308
print(f"eşikte iki parça: 12.92*t = {12.92 * t:.6f}, 1.055*t^(1/2.4)-0.055 = {1.055 * t ** (1 / 2.4) - 0.055:.6f}")
print(f"eşikte türevler: 12.92 ve {1.055 / 2.4 * t ** (1 / 2.4 - 1):.4f}")
x = np.linspace(0, 1, 100001)
print("gidiş-dönüş en büyük hata:", f"{np.abs(srgb_coz(srgb_kodla(x)) - x).max():.2e}")
print("0.5 doğrusal -> sRGB:", f"{float(srgb_kodla(0.5)):.4f}", "; 0.5 sRGB -> doğrusal:", f"{float(srgb_coz(0.5)):.4f}")
a_, b_ = 0.0, 1.0                           # siyah ve beyaz piksel
ort_lin = srgb_kodla((srgb_coz(a_) + srgb_coz(b_)) / 2)
print(f"siyah+beyaz ortalaması: doğrusalda alınırsa sRGB {float(ort_lin):.4f} (8 bit {round(float(ort_lin) * 255)}),"
      f" kodlu değerde alınırsa 0.5000 (8 bit 128)")
kodlar = np.arange(256) / 255
print("doğrusal [0, 0.01] aralığına düşen 8 bit kod sayısı: doğrusal kodlama",
      int((kodlar <= 0.01).sum()), ", sRGB kodlama", int((srgb_coz(kodlar) <= 0.01).sum()))

# ================================================================ 5. Gürültü
print("\n=== 5. Gürültü ===")
h_pl, c_ik, lam_d = 6.62607015e-34, 2.99792458e8, 550e-9
E_foton = h_pl * c_ik / lam_d                               # bir fotonun enerjisi (J)
E_sen, A_pk, t_p, QE = 0.01, (2.9e-6) ** 2, 0.010, 0.6     # W/m^2, piksel alanı, pozlama, kuantum verimi
n_foton = E_sen * A_pk * t_p / E_foton
print(f"foton enerjisi {E_foton:.4e} J; foton sayısı {n_foton:.0f}; elektron {QE * n_foton:.0f};"
      f" atış SNR = sqrt(N_e) = {np.sqrt(QE * n_foton):.1f}")
print("Poisson: ortalama, varyans, varyans/ortalama")
for lam in [2, 20, 200, 2000]:
    s = rng.poisson(lam, 400000)
    print(f"  lambda={lam:5d}: {s.mean():9.3f} {s.var():9.3f} {s.var() / s.mean():.4f}")
sinyal = rng.uniform(0, 100, 1_000_000)
q_hata = np.round(sinyal) - sinyal
print(f"kuantalama hatası varyansı (adım 1): {q_hata.var():.5f}  kuram 1/12 = {1 / 12:.5f}")
# foton aktarım eğrisi: düz alanlar
ort, var = [], []
for e_ort in np.geomspace(20, 8000, 12):
    e = rng.poisson(e_ort, 200000)
    dn = np.round(g * (e + rng.normal(0, SIG_R, e.shape))) + BL
    ort.append(dn.mean() - BL)
    var.append(dn.var())
egim, kesen = np.polyfit(ort, var, 1)
print(f"foton aktarım eğimi: {egim:.4f}  (kuram g = {g:.4f})")
karanlik = np.round(g * rng.normal(0, SIG_R, 1_000_000)) + BL
print(f"karanlık kare varyansı: {karanlik.var():.4f} DN^2  (kuram g^2 s_r^2 + 1/12 = {g ** 2 * SIG_R ** 2 + 1 / 12:.4f})")
# kazanç - SNR ödünleşimi (düşük ışık)
S, s_on, s_son = 50.0, 2.0, 8.0            # sinyal e-, kazanç öncesi ve sonrası gürültü (e-, G=1)
print("düşük ışık, S = 50 e-: kazanç G, SNR kuram, SNR benzetim, doygunluk (e-), DR (dB)")
for G in [1, 2, 4, 8, 16]:
    snr_k = S / np.sqrt(S + s_on ** 2 + (s_son / G) ** 2)
    e = rng.poisson(S, 400000) + rng.normal(0, s_on, 400000)
    v = G * e + rng.normal(0, s_son, 400000)     # kazanç sonrası gürültü eklenir
    snr_b = v.mean() / v.std()
    doy = min(FW, FW / G)                          # ADC tavanı FW/G elektronda dolar
    dr = 20 * np.log10(doy / np.sqrt(s_on ** 2 + (s_son / G) ** 2))
    print(f"  G={G:2d}: {snr_k:6.3f} {snr_b:6.3f} {doy:8.0f} {dr:6.1f}")
# kare ortalaması
N = 8
kareler = rng.poisson(50, (N, 100000)) + rng.normal(0, s_on, (N, 100000))
print(f"tek kare std {kareler[0].std():.3f}, {N} kare ortalaması std {kareler.mean(0).std():.3f},"
      f" oran {kareler[0].std() / kareler.mean(0).std():.3f} (kuram sqrt(8) = {np.sqrt(8):.3f})")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].loglog(ort, var, "o", label="benzetim")
oo = np.geomspace(0.5, 4000, 100)
ax[0].loglog(oo, g * oo + g ** 2 * SIG_R ** 2 + 1 / 12, "-", label="kuram: g·ort + g²σ²ᵣ + 1/12")
ax[0].set_xlabel("ortalama sinyal (DN, kara seviye çıkarılmış)")
ax[0].set_ylabel("varyans (DN²)")
ax[0].set_title("Foton aktarım eğrisi (12 bit, g = 0,384 DN/e⁻)", fontsize=10)
ax[0].legend(fontsize=8)
Gs = np.array([1, 2, 4, 8, 16, 32])
for Sx, stil in [(20, "o-"), (50, "s-"), (200, "^-")]:
    ax[1].plot(Gs, Sx / np.sqrt(Sx + s_on ** 2 + (s_son / Gs) ** 2), stil, label=f"S = {Sx} e⁻")
ax[1].set_xscale("log", base=2)
ax[1].set_xlabel("analog kazanç G")
ax[1].set_ylabel("SNR")
ax[1].set_title("Kazanç SNR'yi yalnız kazanç sonrası gürültüyü\nbastırarak artırır; tavan √S'nin altında", fontsize=10)
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0003_gurultu.png", dpi=110)
plt.close(fig)

# ================================================================ 6. Kayan deklanşör
print("\n=== 6. Kayan deklanşör ===")
Hr, Wr = 240, 320
T_ok = 0.020                               # bütün satırları okuma süresi (s)
tau = T_ok / Hr                            # satır süresi
v = 1000.0                                 # çubuğun hızı (piksel/s)
x0_, gen = 100.0, 10.0
def cubuk_kare(kayan, pozlama=0.0005, alt=20):
    img = np.zeros((Hr, Wr))
    xs = np.arange(Wr) + 0.5
    for r in range(Hr):
        t0 = r * tau if kayan else 0.0
        for k in range(alt):               # pozlama süresi boyunca alt adım
            xc = x0_ + v * (t0 + pozlama * (k + 0.5) / alt)
            img[r] += ((xs >= xc) & (xs < xc + gen)) / alt
    return img
kures, kayan = cubuk_kare(False), cubuk_kare(True)
satir = np.arange(Hr)
def merkez(img):
    xs = np.arange(Wr) + 0.5
    return (img * xs).sum(1) / img.sum(1)
eg_k = np.polyfit(satir, merkez(kures), 1)[0]
eg_r = np.polyfit(satir, merkez(kayan), 1)[0]
print(f"satır süresi tau = {tau * 1e6:.2f} us; kuram eğim v*tau = {v * tau:.5f} piksel/satır,"
      f" açı {np.degrees(np.arctan(v * tau)):.3f} derece")
print(f"ölçülen eğim: küresel {eg_k:.5f}, kayan {eg_r:.5f} (açı {np.degrees(np.arctan(eg_r)):.3f} derece)")
print(f"üst-alt kayma: {eg_r * (Hr - 1):.2f} piksel (kuram {v * tau * (Hr - 1):.2f})")
fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
for a, im, bs in zip(ax, [kures, kayan], ["Küresel deklanşör", "Kayan deklanşör (20 ms okuma)"]):
    a.imshow(im, cmap="gray", vmin=0, vmax=1)
    a.set_title(bs, fontsize=10)
    a.set_xlabel("x (piksel)")
ax[0].set_ylabel("satır")
fig.tight_layout()
fig.savefig(CIKTI / "0003_kayan_deklansor.png", dpi=110)
plt.close(fig)

# ================================================================ 7. WDR / HDR
print("\n=== 7. WDR/HDR: iki pozlama ===")
E = np.geomspace(1, 1e4, 4000)              # sahne ışınımı (göreli), 4 onluk
k_e = 20.0                                  # uzun pozlamada E=1 -> 20 e-
oran = 32.0
t_uzun, t_kisa = 1.0, 1.0 / oran
def pozla(t):
    e = np.minimum(rng.poisson(E * k_e * t), FW)
    return np.clip(np.round(g * (e + rng.normal(0, SIG_R, E.shape))) + BL, 0, WL)
z_u, z_k = pozla(t_uzun), pozla(t_kisa)
E_u = (z_u - BL) / (g * k_e * t_uzun)       # her pozlamadan ışınım kestirimi
E_k = (z_k - BL) / (g * k_e * t_kisa)
def agirlik(z, t):
    """Ters varyans ağırlığı: var(E_j) = (e_j + s_r^2) / (k t_j)^2  ->  w_j = t_j^2 / (e_j + s_r^2).
    Doygun piksel (z >= 0.95 WL) ağırlık 0 alır."""
    e = np.maximum((z - BL) / g, 0.0)
    return np.where(z >= 0.95 * WL, 0.0, t ** 2 / (e + SIG_R ** 2))
w_u, w_k = agirlik(z_u, t_uzun), agirlik(z_k, t_kisa)
E_b = (w_u * E_u + w_k * E_k) / (w_u + w_k)
print("ışınım aralığı, göreli RMS hata: yalnız uzun, yalnız kısa, birleşik")
for lo, hi in [(1, 10), (10, 100), (100, 1000), (1000, 10000)]:
    s = (E >= lo) & (E < hi)
    f = lambda Eh: np.sqrt(np.mean(((Eh[s] - E[s]) / E[s]) ** 2))
    print(f"  [{lo:5d}, {hi:5d}): {f(E_u):8.4f} {f(E_k):8.4f} {f(E_b):8.4f}")
print(f"uzun pozlama doygunluk ışınımı ~ {FW / (k_e * t_uzun):.0f}, kısa ~ {FW / (k_e * t_kisa):.0f}")
print(f"dinamik aralık kazancı log2({oran:.0f}) = {np.log2(oran):.1f} durak")
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for Eh, ad in [(E_u, "yalnız uzun"), (E_k, "yalnız kısa (1/32)"), (E_b, "birleşik")]:
    ax.loglog(E, np.abs(Eh - E) / E + 1e-5, ".", ms=2, label=ad)
ax.set_xlabel("sahne ışınımı (göreli)")
ax.set_ylabel("|göreli hata|")
ax.set_title("İki pozlamalı WDR: karanlıkta uzun, parlakta kısa pozlama", fontsize=10)
ax.legend(fontsize=8, markerscale=4)
fig.tight_layout()
fig.savefig(CIKTI / "0003_hdr.png", dpi=110)
plt.close(fig)

# ================================================================ 8. Gece IR modu
print("\n=== 8. Gece IR modu (yaklaşım: parlaklık kanalı üç kanala kopyalanır) ===")
bgr8 = cv2.imread(str(yol))
gri = cv2.cvtColor(bgr8, cv2.COLOR_BGR2GRAY)
ir3 = cv2.merge([gri, gri, gri])
def kirmizi_say(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, (0, 80, 50), (10, 255, 255))
    m2 = cv2.inRange(hsv, (170, 80, 50), (179, 255, 255))
    return int(((m1 > 0) | (m2 > 0)).sum())
print("HSV kırmızı eşiği piksel sayısı: renkli", kirmizi_say(bgr8), ", IR (tek kanal)", kirmizi_say(ir3))
ort_in = np.array([0.485, 0.456, 0.406]); std_in = np.array([0.229, 0.224, 0.225])   # ImageNet
for ad, im in [("renkli", bgr8), ("IR", ir3)]:
    x = (im[..., ::-1] / 255.0 - ort_in) / std_in
    kn = x.reshape(-1, 3)
    print(f"  {ad:6s} normalleştirilmiş kanal ortalamaları R,G,B: {kn.mean(0)}; "
          f"R-G farkının std'si: {(kn[:, 0] - kn[:, 1]).std():.4f}")

# ================================================================ 9. ISP ayarları
print("\n=== 9. ISP ayarları: keskinleştirme ve gürültü azaltma ===")
a = 1.0
duz = 128 + rng.normal(0, 4.0, (512, 512))  # düz alan, sigma = 4
kes = (1 + a) * duz - a * cv2.blur(duz, (3, 3), borderType=cv2.BORDER_REFLECT_101)
nr = cv2.blur(duz, (3, 3), borderType=cv2.BORDER_REFLECT_101)
ic2 = (slice(4, -4), slice(4, -4))
kuram = (1 + a) ** 2 - 2 * a * (1 + a) / 9 + a ** 2 / 9
print(f"keskinleştirme (a=1, 3x3 kutu): varyans çarpanı ölçülen {kes[ic2].var() / duz.var():.4f}, kuram {kuram:.4f}")
print(f"3x3 kutu gürültü azaltma: varyans çarpanı ölçülen {nr[ic2].var() / duz.var():.4f}, kuram {1 / 9:.4f}")
temiz = cv2.cvtColor(bgr8, cv2.COLOR_BGR2GRAY).astype(np.float64)
gurultulu = temiz + rng.normal(0, 6.0, temiz.shape)
def kesk(x):
    return (1 + a) * x - a * cv2.blur(x, (3, 3), borderType=cv2.BORDER_REFLECT_101)
varyantlar = {
    "gürültülü (ISP kapalı)": gurultulu,
    "gürültü azaltma (Gauss 5x5)": cv2.GaussianBlur(gurultulu, (5, 5), 1.2),
    "keskinleştirme (a=1)": kesk(gurultulu),
    "GA + keskinleştirme": kesk(cv2.GaussianBlur(gurultulu, (5, 5), 1.2)),
}
fast = cv2.FastFeatureDetector_create(threshold=20)
print("varyant: temize göre RMS fark, Laplace varyansı, FAST nokta sayısı")
t8 = np.clip(temiz, 0, 255).astype(np.uint8)
print(f"  {'temiz':28s} {0:7.2f} {cv2.Laplacian(temiz, cv2.CV_64F).var():9.1f} {len(fast.detect(t8)):6d}")
for ad, im in varyantlar.items():
    u8 = np.clip(np.round(im), 0, 255).astype(np.uint8)
    rms = np.sqrt(np.mean((im - temiz) ** 2))
    print(f"  {ad:28s} {rms:7.2f} {cv2.Laplacian(im, cv2.CV_64F).var():9.1f} {len(fast.detect(u8)):6d}")

print("\nPNG:", ", ".join(p.name for p in sorted(CIKTI.glob("0003_*.png"))))
```

Gerçek çıktı (bu makinede çalıştırıldı):

```
=== 1. Elle örnek: 4x4 RGGB, 10 bit, kara seviye 64 ===
kara seviye çıkarılmış:
 [[200. 400. 216. 416.]
 [380. 100. 396. 108.]
 [208. 412. 224. 424.]
 [388. 104. 404. 112.]]
orta 2x2 blok (satır 1-2, sütun 1-2), R G B:
  (1,1): [212. 397. 100.]
  (1,2): [220. 396. 104.]
  (2,1): [216. 412. 102.]
  (2,2): [224. 409. 106.]
blok ortalaması R G B: [218.  403.5 103. ]  gri dünya kazançları: [1.8509 1.     3.9175]
(1,1) beyaz dengesi sonrası: [392.3945 397.     391.7476]  normalleştirilmiş: [0.4092 0.414  0.4085]
(1,1) CCM sonrası: [0.4074 0.4165 0.4058]
(1,1) sRGB [0,1]: [0.6707 0.6774 0.6695]  8 bit: [171 173 171]
cv2 orta 2x2 (RGB): [[212, 397, 100], [220, 396, 104], [216, 412, 102], [224, 409, 106]]
orta 2x2 en büyük fark (cv2 - NumPy): 0.0

=== 2. OpenCV Bayer sabitleri, RGGB deseni (R=200, G=100, B=50) ===
COLOR_BayerRGGB2BGR    = 46  -> (4,4) BGR: [ 50 100 200]
COLOR_BayerBG2BGR      = 46  -> (4,4) BGR: [ 50 100 200]
COLOR_BayerRG2BGR      = 48  -> (4,4) BGR: [200 100  50]
COLOR_BayerGB2BGR      = 47  -> (4,4) BGR: [100 200 100]
COLOR_BayerGR2BGR      = 49  -> (4,4) BGR: [100 200 100]
doğru sonuç BGR = [50 100 200]

=== 3. Sentetik RAW: fruits.jpg -> doğrusal sahne -> sensör -> ISP ===
M_cam satır toplamları: [1. 1. 1.]
kazanç g = 0.3839 DN/e-, ham DN aralığı [253, 2922]
gri dünya kazançları: [0.5746 1.     3.2556]  gerçek kazançlar (1/L): [0.7692 1.     1.8182]
sahnenin kamera uzayındaki ortalaması (ışıksız): [0.1718 0.1282 0.0715]  -> gri dünyanın yanılma çarpanı ort(G)/ort(c): [0.7462 1.     1.7925]
PSNR (sRGB, iç bölge): gri dünya 18.42 dB, gerçek kazanç 30.31 dB
yalnız demozaik hatası (gürültüsüz, doğrusal kamera uzayı) PSNR: 38.36 dB
kara seviye çıkarılmadan gri dünya kazançları: [0.7161 1.     1.5901]
kara seviye unutulunca PSNR: 12.41 dB
cv2.cvtColor ile fark (DN, 12 bit): iç bölge en büyük 1, ortalama 0.1249; tam kare en büyük 306
iç bölgede farklı piksel oranı: 12.4892%
DOĞRULAMA iç bölge en büyük fark <= 1 DN: True
demozaik yöntemi, PSNR (8 bit, iç bölge, gürültüsüz):
  NumPy iki doğrusal       38.30 dB
  cv2 varsayılan           38.31 dB
  cv2 _EA (kenar duyarlı)  38.18 dB
  cv2 _VNG                 41.19 dB
kestirilen CCM:
 [[ 1.6027 -0.4014 -0.2003]
 [-0.3079  1.5061 -0.1984]
 [ 0.0061 -0.5035  1.4969]] 
en büyük fark (gerçek CCM ile): 0.0079  satır toplamları: [1.001  0.9998 0.9995]
CCM sonrası gürültü std (girdi 1): [1.6612 1.5401 1.5776]  kuram: [1.6613 1.5427 1.5811]

=== 4. sRGB eğrisi ===
eşikte iki parça: 12.92*t = 0.040450, 1.055*t^(1/2.4)-0.055 = 0.040450
eşikte türevler: 12.92 ve 12.7031
gidiş-dönüş en büyük hata: 4.44e-16
0.5 doğrusal -> sRGB: 0.7354 ; 0.5 sRGB -> doğrusal: 0.2140
siyah+beyaz ortalaması: doğrusalda alınırsa sRGB 0.7354 (8 bit 188), kodlu değerde alınırsa 0.5000 (8 bit 128)
doğrusal [0, 0.01] aralığına düşen 8 bit kod sayısı: doğrusal kodlama 3 , sRGB kodlama 26

=== 5. Gürültü ===
foton enerjisi 3.6117e-19 J; foton sayısı 2329; elektron 1397; atış SNR = sqrt(N_e) = 37.4
Poisson: ortalama, varyans, varyans/ortalama
  lambda=    2:     2.000     1.997 0.9987
  lambda=   20:    20.011    20.017 1.0003
  lambda=  200:   199.950   200.479 1.0026
  lambda= 2000:  1999.968  1999.822 0.9999
kuantalama hatası varyansı (adım 1): 0.08330  kuram 1/12 = 0.08333
foton aktarım eğimi: 0.3835  (kuram g = 0.3839)
karanlık kare varyansı: 1.4097 DN^2  (kuram g^2 s_r^2 + 1/12 = 1.4097)
düşük ışık, S = 50 e-: kazanç G, SNR kuram, SNR benzetim, doygunluk (e-), DR (dB)
  G= 1:  4.603  4.607    10000   61.7
  G= 2:  5.976  5.987     5000   61.0
  G= 4:  6.565  6.569     2500   58.9
  G= 8:  6.742  6.754     1250   54.9
  G=16:  6.788  6.808      625   49.6
tek kare std 7.319, 8 kare ortalaması std 2.596, oran 2.820 (kuram sqrt(8) = 2.828)

=== 6. Kayan deklanşör ===
satır süresi tau = 83.33 us; kuram eğim v*tau = 0.08333 piksel/satır, açı 4.764 derece
ölçülen eğim: küresel -0.00000, kayan 0.08336 (açı 4.765 derece)
üst-alt kayma: 19.92 piksel (kuram 19.92)

=== 7. WDR/HDR: iki pozlama ===
ışınım aralığı, göreli RMS hata: yalnız uzun, yalnız kısa, birleşik
  [    1,    10):   0.1544   2.2932   0.1534
  [   10,   100):   0.0463   0.3445   0.0456
  [  100,  1000):   0.1727   0.0784   0.0315
  [ 1000, 10000):   0.8142   0.0256   0.0256
uzun pozlama doygunluk ışınımı ~ 500, kısa ~ 16000
dinamik aralık kazancı log2(32) = 5.0 durak

=== 8. Gece IR modu (yaklaşım: parlaklık kanalı üç kanala kopyalanır) ===
HSV kırmızı eşiği piksel sayısı: renkli 7076 , IR (tek kanal) 0
  renkli normalleştirilmiş kanal ortalamaları R,G,B: [-0.2202 -0.5368 -0.9987]; R-G farkının std'si: 0.4550
  IR     normalleştirilmiş kanal ortalamaları R,G,B: [-0.5995 -0.4834 -0.259 ]; R-G farkının std'si: 0.0175

=== 9. ISP ayarları: keskinleştirme ve gürültü azaltma ===
keskinleştirme (a=1, 3x3 kutu): varyans çarpanı ölçülen 3.6681, kuram 3.6667
3x3 kutu gürültü azaltma: varyans çarpanı ölçülen 0.1112, kuram 0.1111
varyant: temize göre RMS fark, Laplace varyansı, FAST nokta sayısı
  temiz                           0.00     196.3   1363
  gürültülü (ISP kapalı)          6.01     919.8   2166
  gürültü azaltma (Gauss 5x5)     5.51      20.0    361
  keskinleştirme (a=1)           12.22    3546.9   7442
  GA + keskinleştirme             4.60      36.4    576

PNG: 0003_gurultu.png, 0003_hdr.png, 0003_isp_adimlari.png, 0003_kayan_deklansor.png
```

**Çıktıyı okuma.**

- **1. bölüm:** her ara sonuç elle hesapla aynı. `cv2.cvtColor` orta blokta 0 fark verir.
- **2. bölüm:** RGGB desende doğru sonucu (BGR = [50, 100, 200]) `COLOR_BayerBG2BGR` ve onun eş adı `COLOR_BayerRGGB2BGR` verir (ikisi de 46). `COLOR_BayerRG2BGR` kırmızı ile maviyi değiştirir. G ile başlayan iki sabit yeşil ile kırmızıyı karıştırır.
- **3. bölüm:** gri dünya kazançları gerçek kazançların sahne yanılma çarpanıyla çarpımıdır (0,7692·0,7462 = 0,574; 1,8182·1,7925 = 3,259). `cv2.cvtColor` ile iç bölgede en büyük fark 1 DN (eşik 1 DN; DOĞRULAMA True). Piksellerin %12,5'i 1 DN farklıdır: iki tarafın ortalamayı yuvarlama kuralı farklıdır. Kenarda fark 306 DN'ye çıkar: OpenCV en dış piksel halkasını kendi yöntemiyle doldurur; iç bölgeyi karşılaştır. CCM kestirimi gerçek matristen en çok 0,0079 sapar. CCM sonrası gürültü std'si kuramla aynı (1,661).
- **4. bölüm:** sRGB eşikte sürekli; gidiş-dönüş 4,4×10⁻¹⁶.
- **5. bölüm:** Poisson varyans/ortalama oranı dört *μ* değerinde 0,999-1,003. Kuantalama varyansı 0,08330 (kuram 0,08333). Foton aktarım eğimi 0,3835 (kuram 0,3839). Kazanç-SNR benzetimi kuramla üçüncü ondalıkta uyuşur.
- **6. bölüm:** küresel deklanşörde eğim 0; kayanda 0,08336 (kuram 0,08333).
- **7. bölüm:** birleşik hata her onlukta tek pozlamaların en iyisine eşit ya da daha küçük.
- **8-9. bölüm:** IR'de renk eşiği 0 piksel bulur. Keskinleştirme varyans çarpanı 3,668 (kuram 3,667); kutu filtresi 0,1112 (kuram 0,1111).

![ISP hattının adımları: ham mozaik, demozaik, gri dünya ve gerçek kazançla sonuç, OpenCV sonucu ve gerçek görüntü](gorsel/k3-sek-05.png)

*Şekil 5. `fruits.jpg`'nin 120×120 yakın planı. (1) Ham mozaik: her piksel tek renk. (2) Demozaik, beyaz dengesi ve CCM yok: renkler soluk ve sıcak; kamera uzayında filtreler örtüştüğü için doygunluk düşüktür. (3a) Gri dünya: sahne turuncu ağırlıklı olduğu için fazla düzeltir, kare maviye kayar. (3b) Gerçek kazanç: renkler doğru. (4) `cv2.cvtColor` demozaiği ve 3b adımları: 3b ile gözle ayırt edilemez. Son panel gerçek görüntü.*

![Foton aktarım eğrisi ve analog kazanca göre SNR](gorsel/k3-sek-06.png)

*Şekil 6. Solda foton aktarım eğrisi: düşük sinyalde kuram eğrisi okuma gürültüsü tabanına (1,41 DN²) doğru düzleşir (benzetim noktaları 7,6 DN'den başlar); yüksek sinyalde eğimi *g* olan doğruyu izler (log-log eksende 45°). Sağda analog kazanca göre SNR: kazanç yalnız kazanç sonrası gürültüyü bastırır; eğri `S/√(S + σ_ön^2)` tavanına yaklaşır ve orada durur.*

![Küresel ve kayan deklanşörde hareketli dikey çubuk](gorsel/k3-sek-07.png)

*Şekil 7. Aynı hareketli çubuk. Küresel deklanşörde dik; kayan deklanşörde üstten alta 19,9 piksel kayar (açı 4,77°).*

![İki pozlamalı WDR birleştirmede göreli hata](gorsel/k3-sek-08.png)

*Şekil 8. Mavi: uzun pozlama karanlıkta iyi, 500'ün üstünde doyar (hata 1'e yaklaşır). Turuncu: kısa pozlama karanlıkta okuma gürültüsünde boğulur; düşük ışınımda yaylar ve hata = 1 çizgisi kuantalamadan gelir (kestirim kesikli değerler alır; sıfıra yuvarlanınca hata 1). Yeşil: ters varyans ağırlıklı birleşik kestirim bütün aralıkta düşük hatalıdır.*

### Sık yapılan hatalar

**Hata 1: Yanlış Bayer sabiti.** Belirti: gökyüzü turuncu, ten mavi; ya da yeşil-mor dama deseni. Neden: OpenCV'nin iki harfli adları ikinci satırın ikinci-üçüncü pikselini anlatır; RGGB sensöre `COLOR_BayerRG2BGR` uygulanır. Düzeltme: sensör belgesinden deseni oku (RGGB, BGGR, GRBG, GBRG); dört harfli eş adı (`COLOR_BayerRGGB2BGR`) kullan; kodun 2. bölümündeki gibi sabit renkli sentetik desenle bir kez dene.

**Hata 2: Kara seviyeyi çıkarmamak ya da erken kırpmak.** Belirti: gölgeler gri-renkli sis içinde, kontrast düşük; beyaz dengesi kazançları 1'e yakın ve yetersiz. Neden: `k_c (x_c + b)` her kanala farklı ofset ekler (Bölüm 6). Erken `max(0, z - b)` ise karanlık ortalamayı ≈ 0,4*σ* yukarı iter. Düzeltme: `float` türünde *z* − *b* al; bütün doğrusal adımları işaretli değerle yap; kırpmayı gamadan hemen önce yap.

**Hata 3: Gama kodlu değerde fiziksel işlem yapmak.** Belirti: küçültülmüş görüntüde ince parlak çizgiler kararır; HDR birleşimde geçiş bantları; yapay pozlama artırması doğal görünmez. Neden: 8 bit JPEG değeri ışıkla orantılı değildir; kodlu 0,5 yalnız 0,214 doğrusal ışıktır (Bölüm 10). Düzeltme: önce `srgb_coz`, sonra işlem, sonra `srgb_kodla`. Model girdisinde ise eğitimdeki uzayı koru.

**Hata 4: Gri dünyayı her sahnede doğru sanmak.** Belirti: çimen sahası, deniz ya da turuncu bir ürün bandı izleyen kamerada renkler ters yöne kayar. Neden: gri dünya kazancı `(L_G/L_c)(ρ̄_G/ρ̄_c)`'dir; sahne tek renk ağırlıklıysa ikinci çarpan büyüktür (kodda mavi kazancı 1,82 yerine 3,26). Düzeltme: sabit kamerada beyaz dengesini kurulumda gri kartla kilitle; ya da yalnız griye yakın pikselleri kullanan sağlam yöntem seç.

**Hata 5: cvtColor çıktısını RGB sanmak.** Belirti: renkli modelde doğruluk düşer, kırmızı nesneler mavi sınıflanır. Neden: `COLOR_Bayer…2BGR` BGR sırasıyla döner; RGB ile eğitilmiş model ters kanal görür. Düzeltme: `[..., ::-1]` ile çevir ya da `COLOR_Bayer…2RGB` kullan. Ders 0004 bu hatayı ayrıca işler.

**Hata 6: Demozaik sonucunu kenarda karşılaştırmak.** Belirti: kendi demozaiğin OpenCV'den yüzlerce DN farklı çıkar; "kod yanlış" sanılır. Neden: iki uygulama kenar piksellerini farklı doldurur (kodda kenarda 306 DN). Düzeltme: karşılaştırmayı 2 piksellik kenar dışarıda bırakılarak yap; eşik iç bölgede 1 DN.

**Hata 7: Gündüz modelini gece IR karesinde aynen çalıştırmak.** Belirti: gece yanlış alarm ya da hiç tespit yok; renk kuralları sessizce sıfır döner. Neden: IR modunda *R* = *G* = *B*, girdi dağılımı kayar, atış gürültüsü ve keskinleştirme izleri artar. Düzeltme: kanal farkı std'si ile modu tespit et; gece verisiyle ya da gri artırmayla eğit; gece için ayrı eşik kullan.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir piksel ortalama 400 elektron topluyor. Okuma gürültüsü ihmal edilebilir. Işığı 4 katına çıkarırsak SNR ne olur?

a) 20'den 80'e çıkar

b) 400'den 1600'e çıkar

c) 20'den 40'a çıkar

d) Değişmez; SNR sensöre bağlıdır

**Soru 2.** Sensörün deseni RGGB (sol üst piksel kırmızı). OpenCV 5.1.0'da hangi sabit doğru BGR görüntüyü verir?

a) `COLOR_BayerBG2BGR` (eş adı `COLOR_BayerRGGB2BGR`)

b) `COLOR_BayerRG2BGR`

c) `COLOR_BayerGR2BGR`

d) `COLOR_BayerGB2BGR`

**Soru 3.** 1080 satırlı kayan deklanşörlü kamera bir kareyi 30 ms'de okuyor. Nesne yatayda 2000 piksel/s hızla gidiyor. Kadrajı boydan boya kesen dikey bir direğin üst ve alt ucu arasındaki yatay kayma yaklaşık kaç pikseldir?

a) 2 piksel

b) 15 piksel

c) 30 piksel

d) 60 piksel

**Soru 4.** Gri dünya beyaz dengesi yeşil çimen sahası izleyen kamerada ne yapar?

a) Doğru çalışır; gri dünya ışığın rengini her zaman bulur

b) Yeşili fazla bastırır; kare mora (kırmızı + mavi) kayar

c) Yalnız parlaklığı değiştirir, rengi değiştirmez

d) Kazançların hepsi 1 olur

**Soru 5.** Bağımsız, varyansı *σ*² olan gürültüye *a* = 1, 3×3 kutu tabanlı bulanık maske keskinleştirmesi uygulanıyor. Çıkış varyansı kaçtır?

a) *σ*²/9

b) 2*σ*²

c) ≈ 3,67 *σ*²

d) 4*σ*²

### Kendin yap

1. **Foton aktarım eğrisinden sensör parametreleri.** Bir sensörden düz alan çekimleri alıyorsun. Ortalama sinyal (kara seviye çıkarılmış) 100 DN iken varyans 52,5 DN²; 1000 DN iken 502,5 DN². Dönüşüm kazancı *g*'yi, okuma gürültüsünü (e⁻) ve 1000 DN'deki elektron sayısını bul. Kuantalama terimini 1/12 al. **Cevap:**  Bölüm 3: Var = *gμ* + *g*²*σ*ᵣ² + 1/12. İki denklemi çıkar: 502,5 − 52,5 = *g*(1000 − 100) ⇒ *g* = 450/900 = 0,5 DN/e⁻. Kesen: 52,5 − 0,5·100 = 2,5 DN². *g*²*σ*ᵣ² = 2,5 − 0,0833 = 2,4167 ⇒ *σ*ᵣ² = 2,4167/0,25 = 9,667 ⇒ *σ*ᵣ = 3,11 e⁻. Elektron sayısı *μ*/*g* = 1000/0,5 = 2000 e⁻. Denetim: atış varyansı *g*²·2000 = 500 DN², artı 2,5: 502,5. Doğru. Kodla denemek için 5. bölümdeki döngüde `g = 0.5`, `SIG_R = 3.11` koy; `np.polyfit` eğimi 0,5 vermeli.
2. **Demozaik yanlış rengi.** Kodun 3. bölümünü değiştir: sahne olarak dikey siyah-beyaz çizgiler kullan (1 piksel siyah, 1 piksel beyaz; doğrusal 0 ve 1; ışık beyaz, *L* = (1, 1, 1)). İki doğrusal demozaikten sonra çıkışta hangi renkler çıkar? Nedenini maske ve çekirdekle açıkla. **Cevap:**  Çift sütunlar beyaz (1), tek sütunlar siyah (0). RGGB'de R yalnız çift sütunlarda, B yalnız tek sütunlarda örneklenir. O hâlde R kanalı her zaman 1 görür, B kanalı her zaman 0 görür. İki doğrusal ara değerleme yalnız aynı renkli komşuları ortalar: `Î_R = 1`, `Î_B = 0` her yerde. G hem çift hem tek sütunda örneklenir; G yerinde kendisi kalır, R/B yerinde dört komşunun ortalaması (1 + 1 + 0 + 0)/4 = 0,5 olur. Sonuç: çift sütunlarda yaklaşık (1; 1 ya da 0,5; 0) sarı-turuncu, tek sütunlarda (1; 0 ya da 0,5; 0) kırmızı. Sahnede renk yok ama çıkış renkli: R ve B'nin Nyquist frekansındaki desen örtüşmesi (Bölüm 7, SZ §2.3.1 ve §10.3.1). Kod iskeleti: `sahne = np.zeros((64, 64, 3)); sahne[:, 0::2] = 1.0; out = demozaik_iki_dogrusal(mozaikle(sahne)); print(out[10, 10:14])`.
3. **WDR oranı seçimi.** Bir IP kamerada tam kuyu 10 000 e⁻, okuma gürültüsü 3 e⁻. Uzun pozlamada sahnenin en karanlık ilgi bölgesi 20 e⁻ veriyor, en parlak bölge uzun pozlamanın doygunluğunun 200 katı. Kısa pozlama süresi oranı `t_(uzun)/t_(kısa)` en az ne olmalı? Bu oranda karanlık bölgenin SNR'ı ne olur? Hareketli nesne için hangi riski getirir? **Cevap:**  Parlak bölge kısa pozlamada doymamalı: oran en az 200; 2'nin kuvveti seçilirse 256 (8 durak), birleştirmede bölme bit kaydırmaya döner. Karanlık bölge uzun pozlamadan okunur (kısa pozlamada 20/256 < 0,1 e⁻, işe yaramaz; ters varyans ağırlığı neredeyse sıfır). SNR = 20/√(20 + 9) = 3,71. Risk: kısa ve uzun pozlama farklı anlarda alınır; aralarındaki süre uzun pozlama kadar olabilir. Hareketli nesnenin parlak kısmı kısa pozlamadan, karanlık kısmı uzundan gelir; iki konum birleşir, hayalet ve kenar saçağı oluşur (Bölüm 11). Kodun 7. bölümünde `oran = 256.0` ile dene.

**Medium yazısı fikri.** Başlık: "Modelin gördüğü görüntü sahne değildir: bir pikselin fotondan sRGB'ye yolculuğu". Üç şekil: (1) Şekil 1'deki hat; (2) Şekil 5'teki adım adım görüntüler, gri dünyanın yanıldığı panel vurgulanır; (3) Şekil 6'daki kazanç-SNR eğrisi ve "kazanç gürültüyü azaltmaz" sonucu.

## Konu 4: Renk uzayları ve video kare biçimleri

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0003).** sRGB kodlu 8 bitlik değer 128 (yani *c* ≈ 0,5) ise doğrusal ışık değeri yaklaşık kaçtır? Neden 0,5 değildir?

**Soru 2 (Ders 0003).** Renk düzeltme matrisi (CCM) neden gama kodlu değere değil, doğrusal değere uygulanır?

**Soru 3.** Soru 3 ([Aşama 1, Ders 0002](../../asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html)): Bir 3×3 matrisin tersinin var olduğunu tekil değerlerden nasıl anlarsın? Ters neden sayısal olarak kötü olabilir?

### Neden gerekli

Bir IP kameranın görüntüsü modele gelene kadar en az dört renk biçiminden geçer. Kamera RGB üretir. Kodlayıcı (encoder) bunu YCbCr'ye çevirir ve renk kanallarını küçültür. Kod çözücü (decoder) NV12 tamponu verir. OpenCV bunu BGR'ye çevirir. Model ise çoğunlukla RGB ile eğitilmiştir.

Her geçişte sessiz bir hata yeri vardır:

- Kanal sırası (BGR ile RGB) yanlışsa kırmızı nesne modele mavi görünür.
- BT.601 ile BT.709 katsayıları karışırsa renkler hafifçe kayar.
- Tam ve sınırlı aralık karışırsa siyahlar gri görünür.
- Satır adımı (stride) yok sayılırsa görüntü kayar ve renkler bozulur.
- Düşük bit hızı blok ve bulanıklık getirir; model eğitimde bunu görmediyse doğruluk düşer.

Bu hataların hiçbiri istisna (exception) üretmez. Kod çalışır, yalnız doğruluk birkaç puan düşer. Bu ders her birini formülle anlatır ve sayıyla ölçer. Ayrıca doğru renk uzayını seçmeyi öğretir: eşikleme için HSV, renk farkı için Lab, fiziksel hesap için doğrusal RGB, iletim için YCbCr.

Bu derste kamera karesi yerine OpenCV örnek görüntüleri kullanılır: `fruits.jpg`, `baboon.jpg` ve `vtest.avi` (`asama-4/veri/opencv/`).

### Sezgi

Bir renk üç sayıyla yazılır, çünkü gözde üç tür koni vardır (SZ §2.3.2). Üç sayının hangi eksenlerde yazılacağı ise amaca bağlıdır. Aynı rengi farklı koordinat sistemleriyle yazarız:

- **Doğrusal RGB ve XYZ:** fiziksel ışık miktarı. Toplama ve ölçekleme anlamlıdır.
- **Lab:** algıya yakın eksenler. İki renk arasındaki uzaklık, gözün gördüğü farka yakındır.
- **HSV:** ton (hue) açısı, doygunluk (saturation) ve değer (value). "Turuncu olan pikseller" gibi soruları kolaylaştırır.
- **YCbCr:** parlaklık (luma) ve iki renk farkı. Göz renk ayrıntısını parlaklık ayrıntısından az görür; sıkıştırma bu farkı kullanır.

![sRGB değerinden diğer renk uzaylarına dönüşüm yolları](gorsel/k4-sek-01.png)

*Şekil 1. Bu dersteki dönüşüm yolları. XYZ ve Lab'a giden yol önce gamayı açar, çünkü matris doğrusal ışık ister. HSV ve Y'CbCr ise doğrudan gama kodlu R'G'B' değerinden hesaplanır. Video kodlayıcılar Y'CbCr'den sonra renk kanallarını küçültür (4:2:0) ve NV12 ya da I420 düzeninde saklar.*

İki ayrım bütün derste geçerlidir. Birincisi: *doğrusal* değer ile *gama kodlu* değer farklıdır. Kesme işaretli harf (*R*′, *Y*′) gama kodlu değeri gösterir (SZ (2.112)'deki yazım). İkincisi: OpenCV'nin 8 bit kodlamaları ders kitabındaki aralıklardan farklıdır. Örneğin OpenCV'de ton 0-180 arasıdır, 0-360 değil.

### Matematik: adım adım

#### 1. Üç uyarım değeri ve doğrusal RGB → XYZ

CIE, her saf renk ışığını pozitif katsayılarla yazmak için XYZ uzayını tanımladı. *Y* ekseni algılanan parlaklıktır (luminance). Beyaz ışık eşit değerli bir vektöre düşer (SZ §2.3.2, (2.103)). Kromatiklik (chromaticity) koordinatları parlaklığı atar ve yalnız rengi bırakır (SZ (2.104)):

![Formül: x = \frac{X}{X+Y+Z}, \qquad y = \frac{Y}{X+Y+Z}, \qquad z = \frac{Z}{X+Y+Z} = 1 - x - y.](gorsel/k4-form-01.png)

BT.709 standardı (sRGB'nin ana renkleri de aynıdır) üç ana rengin XYZ değerini verir. SZ (2.108) bunu matris olarak yazar:

![Formül: \begin{bmatrix} X \\ Y \\ Z \end{bmatrix} = \begin{bmatrix} 0{,}412453 & 0{,}357580 & 0{,}180423 \\ 0{,}212671 & 0{,}715160 & 0{,}072169 \\ 0{,}019334 & 0{,}119193 & 0{,}950227 \end{bmatrix} \begin{bmatrix} R_{709} \\ G_{709} \\ B_{709} \end{bmatrix}.](gorsel/k4-form-02.png)

Bu matris nereden gelir? Dört bilgiden kurulur: üç ana rengin kromatikliği ve beyazın kromatikliği. Adımlar:

![Türetme kartı: 1. Üç uyarım değeri ve doğrusal RGB → XYZ](gorsel/k4-tur-01.png)

*Türetme kartı: Üç uyarım değeri ve doğrusal RGB → XYZ (adımlar numaralı).*

BT.709 değerleri: R (0,64; 0,33), G (0,30; 0,60), B (0,15; 0,06), D65 beyazı (0,3127; 0,3290). Kodun 2. bölümü bu dört adımı uygular. Sonuç: *s* = (0,2126; 0,7152; 0,0722) ve kurulan *M*, (2.108) ile 3×10⁻⁴ farkla aynıdır (fark büyük olasılıkla beyaz kromatikliğinin dört basamağa yuvarlanmasından gelir). Satır toplamları beyazdır: (*X*ₙ, *Y*ₙ, *Z*ₙ) = (0,9505; 1; 1,0888). Bu üç sayı az sonra Lab'da kullanılır.

> **Sonuç: RGB → XYZ.** *M* = *P* diag(*P*⁻¹*W*). Matrisin ikinci satırı luma katsayılarıdır: BT.709 için 0,2126 / 0,7152 / 0,0722. Matris yalnız *doğrusal* RGB'ye uygulanır.

#### 2. Önce gamayı aç

Dosyadaki 8 bit değer gama kodludur (Ders 0003, Bölüm 10; SZ (2.110)-(2.111)). XYZ'ye geçmeden önce sRGB eğrisini ters çevir. *c* = değer/255 için:

![Formül: c_{lin} = \begin{cases} c/12{,}92 & c \le 0{,}04045 \\ \left(\dfrac{c + 0{,}055}{1{,}055}\right)^{2{,}4} & c > 0{,}04045 \end{cases}](gorsel/k4-form-03.png)

Bu, kaynak notundaki ileri sRGB formülünün tersidir: 0,0031308·12,92 = 0,04045, yani iki eşik aynı noktadır.

**Dikkat: OpenCV'nin XYZ dönüşümü gamayı açmaz.** `cv2.COLOR_BGR2XYZ`, matrisi girdiye doğrudan uygular. Kodun 4. bölümü bunu ölçer: (50, 100, 200) için çıktı *M*·(gama kodlu RGB) ile aynıdır, *M*·(doğrusal RGB) ile değil. Buna karşılık `COLOR_BGR2Lab` gamayı kendisi açar. Doğrusal girdi için `COLOR_LBGR2Lab` vardır ("L" = linear).

#### 3. Lab: algıya yakın uzay ve Δ*E*

XYZ parlaklığı ayırır, ama eşit XYZ uzaklığı eşit algılanan fark demek değildir. Görme sistemi yaklaşık logaritmik çalışır: yüzde 1 civarı göreli parlaklık farkını fark ederiz (SZ §2.3.2). CIE bu yüzden XYZ'yi doğrusal olmayan bir fonksiyondan geçirdi (SZ (2.105)-(2.107)):

![Formül: L^* = 116\, f\!\left(\frac{Y}{Y_n}\right) - 16, \qquad a^* = 500\left[f\!\left(\frac{X}{X_n}\right) - f\!\left(\frac{Y}{Y_n}\right)\right], \qquad b^* = 200\left[f\!\left(\frac{Y}{Y_n}\right) - f\!\left(\frac{Z}{Z_n}\right)\right]](gorsel/k4-form-04.png)

![Formül: f(t) = \begin{cases} t^{1/3} & t > \delta^3 \\ \dfrac{t}{3\delta^2} + \dfrac{2\delta}{3} & t \le \delta^3 \end{cases}, \qquad \delta = \frac{6}{29}.](gorsel/k4-form-05.png)

**Kaynakla fark.** SZ'nin 2010 taslağındaki (2.105) *L*\* = 116*f*(*Y*/*Y*ₙ) yazar; "−16" terimi yoktur. CIE tanımında ve OpenCV belgesinde −16 vardır. Bu olmadan beyazın *L*\* değeri 116 çıkar; −16 ile 100 çıkar. Kodun 4. bölümü beyaz için 100, siyah için 0 verir.

***f* neden iki parçalı?** Küp kökün sıfırda eğimi sonsuzdur; çok koyu değerlerde gürültü büyür. Bu yüzden küçük *t* için doğru parçası kullanılır. İki parçanın sınırda uyumunu denetleyelim (*t*₀ = *δ*³):

![Türetme kartı: 3. Lab: algıya yakın uzay ve ΔE](gorsel/k4-tur-02.png)

*Türetme kartı: Lab: algıya yakın uzay ve ΔE (adımlar numaralı).*

**Eksenlerin anlamı.** *L*\*: açıklık, 0 (siyah) ile 100 (beyaz) arası. *a*\*: yeşil (−) ile kırmızı/eflatun (+) karşıtlığı. *b*\*: mavi (−) ile sarı (+) karşıtlığı. Gri renkte *X*/*X*ₙ = *Y*/*Y*ₙ = *Z*/*Z*ₙ olduğu için *a*\* = *b*\* = 0 olur.

**Renk farkı.** En basit ölçü Öklid uzaklığıdır (CIE76):

![Formül: \Delta E_{76} = \sqrt{(\Delta L^*)^2 + (\Delta a^*)^2 + (\Delta b^*)^2}.](gorsel/k4-form-06.png)

Lab yalnız yaklaşık olarak algısal eşittir. Doygun renklerde Δ*E*₇₆ farkı abartır; daha sonraki Δ*E*₉₄ ve Δ*E*₂₀₀₀ formülleri ağırlık ekleyerek bunu düzeltir. Bu derste yalnız Δ*E*₇₆ kullanılır. Kodun 8. bölümü aynı RGB uzaklığının (20 birim) koyu gride (yeşil kanal +20) Δ*E* = 18,8, doygun kırmızıda Δ*E* = 8,5 verdiğini gösterir. RGB uzaklığı algılanan farkı ölçmez.

**OpenCV 8 bit kodlaması.** `COLOR_BGR2Lab`, `uint8` girdide *L* ← *L*\*·255/100, *a* ← *a*\* + 128, *b* ← *b*\* + 128 yazar. Yani 8 bit Lab'da Δ*E* hesaplamadan önce bu kodlamayı geri al. `float32` girdide (değerler 0-1) çıktı doğrudan *L*\* ∈ [0, 100], *a*\*, *b*\* işaretli sayıdır.

> **Sonuç: Lab.** Yol: 8 bit → *c* → gamayı aç → *M* → beyaza böl → *f* → *L*\*, *a*\*, *b*\*. Δ*E*₇₆ Lab'da Öklid uzaklığıdır. OpenCV 8 bit: *L*·2,55, *a* + 128, *b* + 128.

#### 4. HSV: formül, eşikleme ve ton gürültüsü

HSV, RGB küpünü gri köşegen boyunca izdüşürür. Değer (V) en büyük kanaldır. Doygunluk (S), griden uzaklığın ölçekli hâlidir. Ton (H), renk çemberindeki açıdır (SZ §2.3.2, "Other color spaces"). OpenCV belgesindeki tanım (girdi *R*, *G*, *B* ∈ [0, 1]):

![Formül: V = \max(R,G,B), \qquad \Delta = V - \min(R,G,B), \qquad S = \begin{cases} \Delta / V & V \ne 0 \\ 0 & V = 0 \end{cases}](gorsel/k4-form-07.png)

![Formül: H = \begin{cases} 60\,(G - B)/\Delta & V = R \\ 120 + 60\,(B - R)/\Delta & V = G \\ 240 + 60\,(R - G)/\Delta & V = B \end{cases}, \qquad H < 0 \Rightarrow H \leftarrow H + 360.](gorsel/k4-form-08.png)

**Formül nereden gelir?** Altıgen modeli düşün. Ana renkler (kırmızı 0°, yeşil 120°, mavi 240°) ve ara renkler (sarı 60°, camgöbeği 180°, eflatun 300°) çember üzerinde 60° arayla durur. En büyük kanal R ise renk kırmızının iki yanındaki dilimdedir: eflatun (−60°) ile sarı (+60°) arası. Bu dilimde konumu (*G* − *B*)/Δ ∈ [−1, 1] belirler. Denetim: *G* = *R*, *B* = min ise (*G* − *B*)/Δ = 1 ve *H* = 60° (sarı). *B* = *R*, *G* = min ise *H* = −60° → 300° (eflatun). Diğer iki dilim 120° ve 240° kaydırılarak aynı biçimde yazılır. Bu açı gerçek bir açı değildir; dilim içinde doğrusal bir yaklaşımdır.

**OpenCV 8 bit kodlaması.** *H* 0-360 arasıdır, bir bayta sığmaz. OpenCV `uint8` için *H* ← *H*/2 yazar (0-179), *S* ← 255*S*, *V* ← 255*V*. `COLOR_BGR2HSV_FULL` ise *H* ← *H*·256/360 yazar (0-255; uygulamada ton aralığı 256 alınır). Örnek: mavi (240°) 171 olur; 240·255/360 = 170 değil. İnternetteki eşik değerleri hangi kodlamaya göre yazılmış, önce buna bak.

**Eşikleme.** `cv2.inRange(hsv, alt, üst)` her pikselde üç koşulu birlikte sınar: `H_alt ≤ H ≤ H_üst`, *S* ≥ *S*ₐₗₜ, *V* ≥ *V*ₐₗₜ. Ton, ışık şiddetinden büyük ölçüde bağımsızdır; gölgedeki portakal ile güneşteki portakalın tonu yakındır. RGB'de aynı soruyu sormak için üç kanalın oranlarına bakmak gerekir.

**Kırmızının ton sarması.** Ton bir çemberdir: 179 ile 0 komşudur. Kırmızı nesnenin tonu iki uca dağılır. Tek aralık (0 ≤ *H* ≤ 10) nesnenin bir kısmını kaçırır. Çözüm iki maskenin birleşimidir: [0, 10] ∪ [170, 179]. Kodun 9. bölümünde gürültülü bir kırmızı yamada tek aralık piksellerin %60,2'sini, iki aralık %100'ünü yakalar.

**Düşük doygunlukta ton gürültüsü.** Ton neden *S* eşiği ister? Gürültünün tona etkisini birinci mertebe Taylor açılımıyla hesaplayalım. Varsayımlar: en büyük kanal R, en küçük B; her kanalda bağımsız, varyansı *σ*² olan gürültü; gürültü hangi kanalın en büyük olduğunu değiştirmeyecek kadar küçük.

![Türetme kartı: 4. HSV: formül, eşikleme ve ton gürültüsü](gorsel/k4-tur-03.png)

*Türetme kartı: HSV: formül, eşikleme ve ton gürültüsü (adımlar numaralı).*

Örnek: *σ* = 2, Δ = 20, *u* = 0,5: 60·2/20·√(1,5) = 7,35°. Aynı renk Δ = 150 olsaydı 0,98° olurdu. Eşikleme yaparken *S* ya da Δ için alt sınır koymanın nedeni budur (Alıştırma 2 bunu deneyle sınar).

> **Sonuç: HSV.** OpenCV 8 bit: *H* ∈ [0, 180), *S*, *V* ∈ [0, 255]. Kırmızıda iki aralık kullan. Ton gürültüsü ≈ 60*σ*√(1,5..2)/Δ derece; düşük doygunlukta ton güvenilmezdir.

#### 5. Y'CbCr: BT.601, BT.709 ve iki aralık

Video için parlaklığı renkten ayırırız. Luma (*Y*′), gama kodlu kanalların ağırlıklı toplamıdır. Katsayılar `K_R` ve `K_B` ile verilir; `K_G = 1 − K_R − K_B`:

![Formül: Y' = K_R R' + K_G G' + K_B B'.](gorsel/k4-form-09.png)

BT.601: `K_R = 0,299`, `K_B = 0,114` (SZ (2.112)). BT.709: `K_R = 0,2126`, `K_B = 0,0722`. SZ (2.113) bu katsayıları 0,2125 / 0,7154 / 0,0721 yazar; (2.108)'in ikinci satırı ve kaynak notu 0,2126 / 0,7152 / 0,0722 verir. Bu derste ikincisi kullanılır. Bölüm 1'deki sonucu hatırla: 709 katsayıları, ana renklerin parlaklıklarıdır. Not: bu katsayılar gama kodlu değere uygulanır; bu yüzden *Y*′ gerçek parlaklık (*Y*) değildir, yalnız ona yakındır.

**Renk farkı kanallarının türetmesi.** *R*′, *G*′, *B*′ ∈ [0, 1] olsun.

![Türetme kartı: 5. Y'CbCr: BT.601, BT.709 ve iki aralık](gorsel/k4-tur-04.png)

*Türetme kartı: Y'CbCr: BT.601, BT.709 ve iki aralık (adımlar numaralı).*

**Tam aralık (JPEG).** *R*′, *G*′, *B*′ ∈ [0, 255] ile çalış ve renk kanallarına 128 ekle. BT.601 katsayılarıyla bu SZ (2.115)'i verir. Denetim: `C_B` satırı `−K_R/1,772 = −0,168736`, `−K_G/1,772 = −0,331264`, `(1 − K_B)/1,772 = 0,5`. `C_R` satırı 0,5, −0,587/1,402 = −0,418688, −0,114/1,402 = −0,081312. Kitaptaki sayılarla aynı.

![Formül: \begin{bmatrix} Y' \\ C_B \\ C_R \end{bmatrix} = \begin{bmatrix} 0{,}299 & 0{,}587 & 0{,}114 \\ -0{,}168736 & -0{,}331264 & 0{,}5 \\ 0{,}5 & -0{,}418688 & -0{,}081312 \end{bmatrix}\begin{bmatrix} R' \\ G' \\ B' \end{bmatrix} + \begin{bmatrix} 0 \\ 128 \\ 128 \end{bmatrix}](gorsel/k4-form-10.png)

**Sınırlı aralık (video).** Yayın videosu alt ve üst uçta pay bırakır (SZ §2.3.2): *Y*′ ∈ [16, 235], `C_B, C_R ∈ [16, 240]`. [0, 1] ölçekli değerlerden:

![Formül: Y'_8 = 16 + 219\,Y', \qquad C_{B,8} = 128 + 224\,C_B, \qquad C_{R,8} = 128 + 224\,C_R.](gorsel/k4-form-11.png)

219 = 235 − 16 ve 224 = 240 − 16. Siyah (*Y*′ = 0) 16'ya, beyaz 235'e düşer. Sınırlı aralıklı video tam aralık sanılarak çözülürse siyah 16/255 gri kalır, beyaz 235/255 olur: görüntü soluk görünür. Tersi olursa koyu ve açık uçlar kırpılır.

**Ters dönüşüm.** Tanımlardan `R′ = Y′ + 2(1 − K_R)C_R` ve `B′ = Y′ + 2(1 − K_B)C_B`. *G*′ için *Y*′ tanımını çöz: `G′ = (Y′ − K_R R′ − K_B B′)/K_G`. *R*′ ve *B*′'yü yerine koy:

![Formül: G' = Y' - \frac{2K_B(1-K_B)}{K_G}\,C_B - \frac{2K_R(1-K_R)}{K_G}\,C_R.](gorsel/k4-form-12.png)

Sınırlı aralıktan 8 bit RGB'ye: *Y*′ = (*Y*′₈ − 16)/219, *C* = (*C*₈ − 128)/224, sonuç 255 ile çarpılır. BT.601 için sayılar:

![Formül: \begin{aligned} R &= 1{,}164\,(Y_8 - 16) + 1{,}596\,(V - 128) \\ G &= 1{,}164\,(Y_8 - 16) - 0{,}392\,(U - 128) - 0{,}813\,(V - 128) \\ B &= 1{,}164\,(Y_8 - 16) + 2{,}017\,(U - 128) \end{aligned}](gorsel/k4-form-13.png)

Hesap: 255/219 = 1,164384; 2(1 − 0,299)·255/224 = 1,596027; 2·0,114·0,886/0,587·255/224 = 0,391762; 2·0,299·0,701/0,587·255/224 = 0,812968; 2(1 − 0,114)·255/224 = 2,017232. Video dünyasında *U* ve *V* adları çoğu zaman `C_B` ve `C_R` için kullanılır (NV12'deki "UV" gibi). Analog YUV'un ölçeği farklıdır (SZ (2.114)); dijital videoda kastedilen `C_B, C_R`'dir.

BT.709 için aynı formüller 1,164 / 1,793 / 0,213 / 0,533 / 2,112 verir. Kodun 6d bölümü 709 ile kodlanmış bir kareyi 601 ile çözer: ortalama Δ*E*₇₆ = 2,4, en büyük 6,6. Göze hafif, ama renk eşiklemesine ve renk karşılaştırmasına yetecek kadar büyük bir kayma.

**OpenCV adlandırması.** `COLOR_BGR2YCrCb` tam aralık (JPEG) BT.601 kullanır ve kanalları **Y, Cr, Cb** sırasıyla yazar. `COLOR_YUV2BGR_NV12` ve `COLOR_BGR2YUV_I420` ise sınırlı aralık BT.601 kullanır. Kaynak notu bunu tahmin etmeden deneyle bulmayı istiyordu: kodun 6b bölümü 604 rastgele (Y, U, V) üçlüsünden en küçük kareler ile katsayıları kestirir. Kestirilen matris BT.601 sınırlı aralık formülüyle 0,001 farkla, BT.709 ile 0,28 farkla örtüşür. OpenCV 5.1'de bu dönüşümler için 709 ya da tam aralık seçeneği yoktur (Python'daki `COLOR_*` adları tarandı); 709 video için matrisi kendin uygula.

> **Sonuç: Y'CbCr.** `C_B = (B′ − Y′)/(2(1 − K_B))`, `C_R = (R′ − Y′)/(2(1 − K_R))`. Tam aralık: +128. Sınırlı: *Y* 16-235, *C* 16-240. OpenCV NV12/I420 = BT.601 sınırlı.

#### 6. Renk alt örneklemesi ve bellek hesabı

Göz renk değişimini parlaklık değişiminden daha düşük frekansta görür (SZ §2.3.3). Bu yüzden kodlayıcılar `C_B` ve `C_R` düzlemlerini küçültür. Gösterim J:a:b biçimindedir: genişliği J = 4 piksel, yüksekliği 2 satır olan bir blokta, a ilk satırdaki renk örneği sayısı, b ikinci satırda yeni gelen renk örneği sayısıdır.

![4:4:4, 4:2:2 ve 4:2:0 renk örnekleme ızgaraları](gorsel/k4-sek-02.png)

*Şekil 2. 4×2 piksellik blokta renk örnekleri. 4:4:4'te her pikselin kendi renk çifti vardır. 4:2:2'de yatayda iki piksel bir çifti paylaşır. 4:2:0'da 2×2 blok bir çifti paylaşır. Turuncu noktaların konumu basitleştirildi; standartlar örneğin tam yerini (siting) ayrıca tanımlar.*

**Bellek formülü.** Renk düzlemi yatayda *h*, dikeyde *v* kat küçültülsün. Bir *W*×*H* karede 8 bit örneklerle bayt sayısı:

![Formül: B = W H \left(1 + \frac{2}{h\,v}\right).](gorsel/k4-form-14.png)

4:4:4: *h* = *v* = 1, *B* = 3*WH*. 4:2:2: *h* = 2, *v* = 1, *B* = 2*WH*. 4:2:0: *h* = *v* = 2, *B* = 1,5 *WH*. 1920×1080 için: 6 220 800, 4 147 200 ve 3 110 400 bayt. 4:2:0, ham veriyi yarıya indirir; sıkıştırmadan önce bile.

Bu kaybın bedeli nedir? Kodun 10b bölümü `fruits.jpg`'de yalnız 4:2:0 alt örnekleme yapar (sıkıştırma yok): PSNR 40,25 dB. Kayıp keskin renk sınırlarında toplanır; parlaklık kenarları korunur. JPEG de 4:2:0 kullanırsa, kalite ne olursa olsun PSNR bu tavanın altında kalır: kalite 95'te 39,07 dB.

#### 7. NV12 ve I420 bellek düzeni, satır adımı

4:2:0 verisi iki yaygın düzende saklanır. İkisinde de önce tam çözünürlüklü *Y* düzlemi gelir.

- **I420** (YUV420p): *Y*, sonra *U* düzlemi (*W*/2×*H*/2), sonra *V* düzlemi. YV12 aynıdır, yalnız *V* önce gelir.
- **NV12**: *Y*, sonra tek bir iç içe (interleaved) *UV* düzlemi: *H*/2 satır, her satırda *U*₀*V*₀*U*₁*V*₁…, yani *W* bayt. Donanım kod çözücülerinin çoğu NV12 verir. NV21'de sıra *VU*'dur.

**Satır adımı (stride, pitch).** Donanım, her satırın başını bellekte hizalı bir adrese koymak ister. Bu yüzden bir satırın bellekteki uzunluğu (adım *s*) genişlikten büyük olabilir; aradaki baytlar dolgudur. Ayrıca bazı kod çözücüler yüksekliği de hizalar (H.264'te 16'nın katı; 1080 yerine 1088 satır). Yükseklik hizası *H*ₐ olsun. Piksel (*x*, *y*) için bayt konumları:

![Formül: \text{NV12:}\quad Y: \; y\,s + x, \qquad U: \; s\,H_a + \lfloor y/2 \rfloor\, s + 2\lfloor x/2 \rfloor, \qquad V: \; U + 1.](gorsel/k4-form-15.png)

![Formül: \text{I420 (sıkı, } s = W\text{):}\quad U: \; WH + \lfloor y/2 \rfloor\,\tfrac{W}{2} + \lfloor x/2 \rfloor, \qquad V: \; WH + \tfrac{WH}{4} + \lfloor y/2 \rfloor\,\tfrac{W}{2} + \lfloor x/2 \rfloor.](gorsel/k4-form-16.png)

![NV12 ve I420 bellek düzeni, satır adımı ile](gorsel/k4-sek-03.png)

*Şekil 3. Aynı 8×4 karenin iki düzeni. NV12'de her satır 10 bayt yer kaplar (2 bayt dolgu); UV düzlemi 40. baytta başlar. Adımı yok sayıp UV'yi 32. baytta arayan kod, Y'nin son satırını renk sanır. I420'de U ve V ayrı, ardışık düzlemlerdir; OpenCV bunu tek kanallı (*H*·3/2)×*W* dizi olarak bekler.*

Gerçek bir örnek: 1920×1080 kare, adım 2048 (256'ya hizalı), yükseklik hizası 1088. Tampon 2048·1088·1,5 = 3 342 336 bayttır. UV düzlemi 2 228 224. baytta başlar; sıkı düzende olsaydı 2 073 600. baytta başlardı (kodun 6a bölümü). `cv2.cvtColor(..., COLOR_YUV2BGR_NV12)` sıkı düzen bekler: girdisi (*H*·3/2)×*W* boyutlu, C-bitişik bir `uint8` dizisidir. Adımlı tamponu önce düzlemlere ayırıp dolguyu atman gerekir. Kodun 6c bölümünde adımı yok sayan okuma PSNR 9,37 dB verir: görüntü kullanılamaz.

#### 8. NV12 → BGR: algoritma

Kod çözücüden gelen bir NV12 tamponunu BGR'ye çeviren adımlar (kodda `nv12_bgr`):

![Türetme kartı: 8. NV12 → BGR: algoritma](gorsel/k4-tur-05.png)

*Türetme kartı: NV12 → BGR: algoritma (adımlar numaralı).*

#### 9. OpenCV'nin BGR sırası ve RGB ile eğitilmiş model

`cv2.imread`, `VideoCapture.read` ve `COLOR_YUV2BGR_*` dönüşümleri kanalları B, G, R sırasıyla verir. PIL, Matplotlib, torchvision ve çoğu önceden eğitilmiş model R, G, B sırası bekler. Sıra karışırsa model hata vermez; yalnız yanlış renk görür: kırmızı ile mavi yer değiştirir, yeşil yerinde kalır.

Kodun 7. bölümü bunu ölçer. Dört tonlu (kırmızı, sarı, yeşil, mavi) bir renk sınıflayıcısı RGB ile %100 doğruluk verir. Aynı test verisi BGR verilince doğruluk %24,9'a iner (şans düzeyi %25). Karışıklık tablosu kuralı gösterir: bütün kırmızılar "mavi", bütün maviler "kırmızı" olur; yeşil doğru kalır; sarı (R ve G yüksek) camgöbeğine yakın görünür ve "yeşil" olur. Gerçek bir sınıflayıcıda düşüş bu kadar büyük olmaz, çünkü şekil bilgisi de vardır. Ama renk ipucu taşıyan sınıflar (trafik ışığı, yangın, kask rengi) tam bu biçimde bozulur.

Çevirme yolları: `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` yeni bir dizi üretir. `img[..., ::-1]` kopya üretmez; negatif adımlı bir görünüm (view) döndürür. `torch.from_numpy` negatif adımı kabul etmez (bu kurulumda `ValueError` verdiği denendi); önce `np.ascontiguousarray` çağır. Normalleştirme ortalama ve standart sapma vektörleri de RGB sırasındadır; BGR görüntüye RGB ortalaması çıkarmak ikinci bir sessiz hatadır.

#### 10. Sıkıştırma artefaktları ve modele etkisi

**JPEG hattı** (SZ §2.3.3): RGB → Y'CbCr → renk düzlemlerini 4:2:0 küçült → 8×8 bloklara böl → her bloğa ayrık kosinüs dönüşümü (DCT) → katsayıları niceleme (quantization) → entropi kodlama. Kalite ayarı esas olarak niceleme adımını belirler: düşük kalite, büyük adım demektir. Video kodlayıcılar buna hareket dengelemeyi (motion compensation) ekler: bir bloğu önceki karedeki kaydırılmış bir bloktan tahmin eder ve yalnız farkı kodlar. Bağımsız kodlanmış I kareleri arasına tahminli P (ve B) kareleri girer (SZ §2.3.3). Kodek yapısı, GOP ve RTSP hattı Aşama 8, Ders 0023'te anlatılır.

**Artefaktlar.**

- **Blok (blocking).** Her 8×8 blok ayrı nicelenir. Düşük kalitede bir blokta yalnız DC (ortalama) katsayısı kalır ve blok düz bir kare olur; komşu bloklar arasında basamak oluşur (Şekil 5, q = 5). Bu basamaklar gerçek olmayan kenar ve köşe üretir: kenar ve köşe dedektörleri (Ders 0006) bunları yakalar.
- **Halkalanma (ringing, "sivrisinek gürültüsü").** Keskin bir kenarın yüksek frekans katsayıları nicelenip atılınca kenarın yanında dalgalanma kalır (SZ Şekil 2.33, "mosquito noise"). Metin, ince çizgi ve plaka gibi keskin yapılar en çok etkilenir.
- **Bulanıklık ve doku kaybı.** Yüksek frekanslar sıfırlanır. İnce doku (kumaş, yaprak, uzak yüz) düzleşir. H.264 ve H.265 kodlayıcının içindeki blok giderme (deblocking) süzgeci blokları yumuşatır; bu yüzden düşük bit hızlı H.264 görüntü çoğunlukla bloklu değil, bulanık görünür.
- **Hareket bulanıklığı ve sürüklenme.** Hareketli bölgede tahmin hatası büyüktür. Bit bütçesi yetmezse kodlayıcı farkı kaba niceler: hareketli nesne lekelenir, kenarları dağılır, önceki karenin parçaları bir süre kalır. Kamera hızlı nesneyi izlerken asıl doğruluk kaybı bu karelerde olur. Bir sonraki I karesinde kalite birden düzelir. Şekil 7 bunu `vtest.avi`'de gösterir: H.264 hatası yürüyen kişinin kenarlarında toplanır, durağan zeminde küçüktür.
- **Renk kayması ve taşma.** 4:2:0 ve kaba renk nicelemesi renk sınırlarını bulandırır; küçük renkli nesneler (kırmızı ışık, yelek) çevresine karışır. HSV eşiklemesi kenarlarda bozulur.

**H.265 (HEVC).** H.265 aynı hattı kullanır: blok tabanlı dönüşüm, niceleme, hareket dengeleme ve döngü içi süzgeç. Bu yüzden aynı artefakt sınıflarını (blok, halkalanma, bulanıklık, hareketli bölgede lekelenme) üretir. Bloklar daha büyük ve değişken boyutludur (64×64'e kadar); ek SAO süzgeci halkalanmayı azaltır. Aynı görsel kaliteyi daha düşük bit hızında verir; artefakt türü değişmez. Bu derste OpenCV yazıcısıyla H.265 denenmedi. Kodek ayrıntısı ve bit hızı taraması Aşama 8, Ders 0023'te.

**Ölçü: PSNR** (SZ (2.117)-(2.119)). Kaynak *I*, sıkıştırılmış *Î*, *n* değer:

![Formül: \mathrm{MSE} = \frac{1}{n}\sum_x \left[I(x) - \hat I(x)\right]^2, \qquad \mathrm{PSNR} = 10\log_{10}\frac{I_{max}^2}{\mathrm{MSE}} = 20\log_{10}\frac{I_{max}}{\mathrm{RMS}}.](gorsel/k4-form-17.png)

İkinci eşitlik: RMS = √(MSE) ve log₁₀(*a*²) = 2 log₁₀ *a*. 8 bit için *I*ₘₐₓ = 255. Örnek: MSE = 100 ise PSNR = 10 log₁₀(65025/100) = 28,13 dB. PSNR her 6,02 dB artışta RMS hatanın yarıya indiğini söyler (20 log₁₀ 2 = 6,02). PSNR algıyı ve modelin duyarlılığını tam yansıtmaz: aynı PSNR'de blok artefaktı bulanıklıktan daha göze batar.

**Düşük bit hızında doğruluk.** Kodun 12. bölümü iki görevi karşılaştırır. Rakam tanımada (kaba şekil) temiz eğitilmiş sınıflayıcı kalite 2'de bile 0,992'den yalnız 0,972'ye iner. İnce doku görevinde (sınıf = ızgaranın uzaysal frekansı) aynı tür sınıflayıcı 0,962'den kalite 10'da 0,788'e, kalite 5'te 0,539'a (şansa yakın) düşer. Etki göreve bağlıdır: yüksek frekans bilgisine dayanan görevler (küçük nesne, uzak yüz, plaka, doku) en çok etkilenir.

**Sıkıştırma artırması.** Eğitimde her örneğe rastgele kaliteyle JPEG uygula. Model artefaktı "görmüş" olur. 12. bölümde eğitim kümesine her örneğin bir JPEG kopyası eklendi (*q* ∼ *U*{2, …, 95}). İnce doku görevinde kalite 10'daki doğruluk 0,788'den 0,927'ye, kalite 5'te 0,539'dan 0,746'ya çıkar. Bedeli: temiz testte 0,962'den 0,950'ye küçük bir düşüş. Hazır araçlar: `torchvision.transforms.v2.JPEG` ve türevlenebilir `kornia.augmentation.RandomJPEG` (ikisinin de bu kurulumda var olduğu denendi). Kural: eğitimdeki kalite aralığı, sahada beklenen bit hızını kapsamalıdır. Video için en doğrusu, eğitim karelerini sahadaki kodlayıcı ayarıyla kodlayıp çözmektir.

#### 11. Renk uzayı seçimi

![Tablo](gorsel/k4-tab-01.png)

### Elle örnek

Tek bir piksel: (*R*, *G*, *B*) = (200, 100, 50). OpenCV dizisinde bu (*B*, *G*, *R*) = (50, 100, 200) olarak durur. Her sonuç kodun 1. bölümünde denetlenir.

#### Adım 1: HSV

- *V* = max = 200 (R kanalı). min = 50. Δ = 150.
- *S* = Δ/*V* = 150/200 = 0,75. 8 bit: 0,75·255 = 191,25 → 191.
- En büyük kanal R: *H* = 60 (*G* − *B*)/Δ = 60·50/150 = 20°. 8 bit: 20/2 = 10.
- OpenCV 8 bit: (10, 191, 200). Kod: NumPy ve cv2 ikisi de `[ 10 191 200]`.

#### Adım 2: doğrusal RGB ve XYZ

- *c* = (200, 100, 50)/255 = (0,784314; 0,392157; 0,196078). Üçü de 0,04045'ten büyük.
- (*c* + 0,055)/1,055 = (0,795558; 0,423845; 0,237989).
- 2,4. kuvvet: *c*ₗᵢₙ = (0,577580; 0,127438; 0,031896). Kırmızı 0,78 kodlu ama 0,58 ışık; mavi 0,20 kodlu ama 0,03 ışık.
- *X* = 0,412453·0,577580 + 0,357580·0,127438 + 0,180423·0,031896 = 0,238226 + 0,045569 + 0,005755 = 0,289549.
- *Y* = 0,212671·0,577580 + 0,715160·0,127438 + 0,072169·0,031896 = 0,122835 + 0,091138 + 0,002302 = 0,216275.
- *Z* = 0,019334·0,577580 + 0,119193·0,127438 + 0,950227·0,031896 = 0,011167 + 0,015190 + 0,030308 = 0,056665.

#### Adım 3: Lab

- Beyaza böl: *X*/*X*ₙ = 0,289549/0,950456 = 0,304642; *Y*/*Y*ₙ = 0,216275; *Z*/*Z*ₙ = 0,056665/1,088754 = 0,052046.
- Üçü de *δ*³ = 0,008856'dan büyük; `f = t^(1/3)`: (0,672868; 0,600254; 0,373361).
- *L*\* = 116·0,600254 − 16 = 53,63.
- *a*\* = 500 (0,672868 − 0,600254) = 36,31.
- *b*\* = 200 (0,600254 − 0,373361) = 45,38.
- OpenCV 8 bit: 53,63·2,55 = 136,76 → 137; 36,31 + 128 = 164,31 → 164; 45,38 + 128 = 173,38 → 173. Kod: NumPy ve cv2 ikisi de `[137 164 173]`.

#### Adım 4: Y'CbCr

- BT.601 luma: *Y*′ = 0,299·200 + 0,587·100 + 0,114·50 = 59,8 + 58,7 + 5,7 = 124,2.
- `C_B = (50 − 124,2)/1,772 = −41,874`; tam aralık: 128 − 41,874 = 86,126.
- `C_R = (200 − 124,2)/1,402 = 54,066`; tam aralık: 182,066. cv2 `YCrCb`: `[124 182  86]`, sıra Y, Cr, Cb.
- Sınırlı aralık: *Y*₈ = 16 + 124,2·219/255 = 16 + 106,666 = 122,666; *U* = 128 − 41,874·224/255 = 91,217; *V* = 128 + 54,066·224/255 = 175,493.
- BT.709 sınırlı aralık: *Y*′ = 0,2126·200 + 0,7152·100 + 0,0722·50 = 117,65; *Y*₈ = 117,041. `C_B = (50 − 117,65)/1,8556 = −36,457 → U = 95,975`. `C_R = (200 − 117,65)/1,5748 = 52,292 → V = 173,935`.

#### Adım 5: 709 kodlu değeri 601 ile çözmek

- 1,164384 (117,041 − 16) = 117,650.
- *R* = 117,650 + 1,596027·(173,935 − 128) = 117,650 + 73,314 = 190,96.
- *G* = 117,650 − 0,391762·(−32,025) − 0,812968·45,935 = 117,650 + 12,546 − 37,344 = 92,85.
- *B* = 117,650 + 2,017232·(−32,025) = 117,650 − 64,602 = 53,05.
- Sonuç (190,96; 92,85; 53,05); doğrusu (200; 100; 50). Kırmızı 9 birim düştü. Kod aynı sayıları verir.

#### Adım 6: 2×2 NV12 bloğunu çözmek

Y değerleri `[[118, 122], [124, 128]]`, tek renk çifti *U* = 91, *V* = 175. Dört piksel aynı renk çiftini paylaşır; renk terimleri bir kez hesaplanır:

- 1,596027·(175 − 128) = 75,013 (R'ye eklenir).
- 0,391762·(91 − 128) = −14,495 ve 0,812968·47 = 38,209; G'ye +14,495 − 38,209 = −23,714 eklenir.
- 2,017232·(−37) = −74,638 (B'ye eklenir).

![Tablo](gorsel/k4-tab-02.png)

Son sütun, bu 2×2 NV12 bloğunun `cv2.cvtColor(..., COLOR_YUV2BGR_NV12)` çıktısıdır (kanal sırası RGB'ye çevrildi). Dört piksel birebir aynı.

#### Adım 7: bellek

- 1280×720, 4:2:0: 1280·720·1,5 = 1 382 400 bayt. 4:2:2: 1 843 200. 4:4:4 (ya da BGR): 2 764 800.
- 25 kare/s sıkıştırmasız NV12: 1 382 400·25 = 34,56 MB/s. Bu 276 Mbit/s eder. Aynı akış H.264 ile tipik olarak birkaç Mbit/s'dir; sıkıştırma oranı 50-100 kat mertebesindedir.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-4/kod/0004_renk_uzaylari.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe -X utf8 asama-4\kod\0004_renk_uzaylari.py`. Yalnız CPU; bu makinede yaklaşık 40 saniye. Tohumlar sabit (`default_rng(0)`, `(1)`, `(2)`). Ortam: Python 3.12, NumPy 2.5.5, OpenCV contrib 5.1.0, scikit-learn 1.9.1, Matplotlib 3.11.2. Belge bağlantıları OpenCV 4.x içindir; bu derste kullanılan dönüşümlerde 5.1 ile fark görülmedi.

**Dönüşüm fonksiyonları.**

- `srgb_dogrusal(c)`: Bölüm 2'deki sRGB tersi.
- `bgr_hsv(bgr)`: Bölüm 4'teki formül. `np.where` ile üç dilimi seçer; Δ = 0 (gri) için tonu 0 yapar (OpenCV de 0 yazar); sonra 8 bit kodlamasını uygular: *H*/2 yuvarlanır ve 180'e göre kalanı alınır (359,5° → 180 → 0).
- `f_lab`, `bgr_lab_float`, `lab_u8`: Bölüm 3. Kanal sırası `[..., ::-1]` ile BGR'den RGB'ye çevrilir; `lin @ M_XYZ.T` her piksele *M* matrisini uygular (satır vektörü olduğu için devrik).
- `rgb_ycbcr`, `ycbcr_rgb`: Bölüm 5'in türetmesi, `K_R, K_B`'den genel olarak. Matris sabit yazılmaz; böylece 601 ve 709 aynı kodla çalışır.
- `bgr_nv12`: test için NV12 kodlayıcı. Renk düzlemini `reshape(H//2, 2, W//2, 2, 2).mean(axis=(1, 3))` ile 2×2 bloklarda ortalar. Tamponu adımlı kurar; dolgu baytlarına 0xCD yazar, böylece dolguyu okuyan bir hata görünür olur.
- `nv12_bgr`: Bölüm 8'in altı adımı. Yorum satırları adım numaralarını taşır. `Ha`: hizalı yükseklik; verilmezse *H*.
- `tum_renkler(r)`: *R* = *r* için 256×256'lık bütün (G, B) değerleri. 256 kez çağrılınca 2²⁴ rengin hepsi denenir; bellek bir seferde yalnız 65 536 piksel tutar.
- `psnr`: SZ (2.119). `jpeg`: `cv2.imencode` + `cv2.imdecode`; bayt sayısı da döner.

**Bölümler ve eşikler.**

1. Elle örnek: tek piksel için bütün dönüşümler.
2. *M*'yi kromatikliklerden kur; (2.108) ile fark < 10⁻³.
3. HSV: 2²⁴ renkte NumPy ile cv2; her kanalda fark ≤ 1. Ton farkı çembersel ölçülür: min(|*d*|, 180 − |*d*|).
4. Lab: 2²⁴ renkte 8 bit fark ≤ 3; `LBGR2Lab` (gamayı NumPy açınca) float fark < 0,05. Ayrıca `BGR2XYZ`'nin gamayı açmadığı gösterilir.
5. YCrCb: 2²⁴ renkte fark ≤ 1; sıra Y, Cr, Cb.
6. NV12/I420: bellek; OpenCV katsayılarının en küçük karelerle kestirimi (601 farkı < 0,01); `fruits.jpg`'de adımlı NV12'nin NumPy ve cv2 ile çözümü (fark ≤ 1); adımı yok sayan okuma; I420'den NV12'ye diziliş; 709/601 karışıklığının Δ*E* bedeli.
7. BGR/RGB: lojistik regresyon renk sınıflayıcısı, RGB ve BGR test.
8. Δ*E*₇₆: beş renk çifti, hepsi RGB'de 20 birim uzak.
9. HSV eşikleme ve kırmızı ton sarması; Şekil 4.
10. JPEG: kalite-boyut-PSNR tablosu; 4:2:0 ile 4:4:4; yalnız alt örnekleme; Şekil 5.
11. Video: `vtest.avi`'nin ilk 60 karesi H.264 (Windows Media Foundation) ve MPEG-4 Part 2 (OpenCV'nin FFmpeg'i) ile yazılır, geri okunur; H.264'ün en kötü karesinden hareketli bir kesit, Şekil 7.
12. Doğruluk ve JPEG artırması: rakamlar ve ince doku, SVC sınıflayıcı; Şekil 6.

```
"""Ders 0004 — Renk uzayları ve video kare biçimleri.

Bölümler:
  1. Elle örnek: tek piksel BGR (50, 100, 200) -> HSV, XYZ, Lab, YCbCr (601/709, tam/sınırlı)
  2. Doğrusal RGB -> XYZ matrisini ana renk kromatikliklerinden kurmak (SZ (2.108) ile karşılaştırma)
  3. BGR -> HSV: NumPy ile, 2^24 rengin hepsinde cv2.cvtColor ile karşılaştırma
  4. BGR -> Lab: NumPy ile (sRGB doğrusallaştırma + XYZ + f), 2^24 renkte karşılaştırma
  5. BGR -> YCrCb (JPEG tam aralık): 2^24 renkte karşılaştırma
  6. NV12 ve I420: bellek hesabı, satır adımı, NumPy ile NV12 -> BGR, cv2 ile karşılaştırma,
     OpenCV'nin kullandığı katsayıların deneyle bulunması, 601/709 karışıklığının bedeli
  7. RGB ile eğitilmiş sınıflayıcıya BGR girdi
  8. Lab ve Delta E: aynı RGB uzaklığı, farklı algısal fark
  9. HSV ile renk eşikleme (fruits.jpg) ve kırmızının ton sarması
 10. JPEG kalite -> boyut ve PSNR tablosu; 4:2:0 ve 4:4:4; örnek kesitler
 11. Video kodekleri: vtest.avi ile H.264 (Media Foundation) ve MPEG-4 Part 2; hareketli kesit
 12. Sıkıştırmanın doğruluğa etkisi ve JPEG artırması (rakamlar ve ince doku)
Kamera yok: OpenCV örnek görüntüleri kullanılır (asama-4/veri/opencv/). Yalnız CPU. Tohum sabit.
"""
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

KOK = Path(__file__).resolve().parent
VERI = KOK.parent / "veri" / "opencv"
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
cv2.setRNGSeed(0)


def oku(ad):
    """Örnek görüntüyü oku; yoksa indirme adresini yazdır."""
    yol = VERI / ad
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{ad}")
    return cv2.imread(str(yol), cv2.IMREAD_COLOR)


def baslik(s):
    print(f"\n=== {s} ===")


# ---------------------------------------------------------------- dönüşüm fonksiyonları
# SZ (2.108): doğrusal BT.709 (sRGB) ana renkleri -> XYZ, D65 beyaz.
M_XYZ = np.array([[0.412453, 0.357580, 0.180423],
                  [0.212671, 0.715160, 0.072169],
                  [0.019334, 0.119193, 0.950227]])
BEYAZ = M_XYZ.sum(axis=1)                  # (Xn, Yn, Zn) = M @ (1,1,1)


def srgb_dogrusal(c):
    """sRGB kodlu [0,1] değer -> doğrusal ışık (sRGB tanımının tersi)."""
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def bgr_hsv(bgr):
    """uint8 BGR -> OpenCV 8 bit HSV (H in [0,180), S, V in [0,255]); float64 formül + yuvarlama."""
    x = bgr.astype(np.float64)
    b, g, r = x[..., 0], x[..., 1], x[..., 2]
    v = x.max(axis=-1)
    mn = x.min(axis=-1)
    d = v - mn                                         # kroma (renk uzaklığı)
    s = np.where(v > 0, d / np.where(v > 0, v, 1), 0.0)
    dd = np.where(d > 0, d, 1)                         # sıfıra bölmeyi önle
    h = np.where(v == r, 60 * (g - b) / dd,
        np.where(v == g, 120 + 60 * (b - r) / dd, 240 + 60 * (r - g) / dd))
    h = np.where(d > 0, h, 0.0)                        # gri: ton tanımsız, OpenCV 0 yazar
    h = np.where(h < 0, h + 360, h)
    H = np.round(h / 2) % 180                          # 8 bit: derece / 2
    return np.stack([H, np.round(255 * s), v], axis=-1).astype(np.uint8)


def f_lab(t):
    """SZ (2.106): küp kökün sonlu eğimli yaklaşımı, delta = 6/29."""
    d = 6 / 29
    return np.where(t > d ** 3, np.cbrt(t), t / (3 * d * d) + 4 / 29)


def bgr_lab_float(bgr_u8):
    """uint8 BGR -> (L*, a*, b*) float64: sRGB doğrusallaştır, (2.108), beyaza böl, (2.105)-(2.107)."""
    rgb = bgr_u8[..., ::-1].astype(np.float64) / 255
    lin = srgb_dogrusal(rgb)
    xyz = lin @ M_XYZ.T
    fx, fy, fz = (f_lab(xyz[..., i] / BEYAZ[i]) for i in range(3))
    L = 116 * fy - 16                                  # CIE tanımı: -16 terimi var
    return np.stack([L, 500 * (fx - fy), 200 * (fy - fz)], axis=-1)


def lab_u8(lab):
    """OpenCV 8 bit Lab kodlaması: L*255/100, a+128, b+128."""
    o = np.stack([lab[..., 0] * 255 / 100, lab[..., 1] + 128, lab[..., 2] + 128], axis=-1)
    return np.clip(np.round(o), 0, 255).astype(np.uint8)


def katsayilar(std):
    """BT.601 ya da BT.709 için (Kr, Kg, Kb)."""
    kr, kb = {"601": (0.299, 0.114), "709": (0.2126, 0.0722)}[std]
    return kr, 1 - kr - kb, kb


def rgb_ycbcr(rgb, std="601", aralik="tam"):
    """[0,255] R'G'B' (float) -> Y'CbCr (float). tam: JPEG (2.115); sinirli: Y 16-235, C 16-240."""
    kr, kg, kb = katsayilar(std)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = kr * r + kg * g + kb * b                       # [0,255]
    cb = (b - y) / (2 * (1 - kb))                      # [-127.5, 127.5]
    cr = (r - y) / (2 * (1 - kr))
    if aralik == "tam":
        return np.stack([y, cb + 128, cr + 128], axis=-1)
    return np.stack([16 + y * 219 / 255, 128 + cb * 224 / 255, 128 + cr * 224 / 255], axis=-1)


def ycbcr_rgb(ycc, std="601", aralik="sinirli"):
    """Y'CbCr (float) -> [0,255] R'G'B' (float), rgb_ycbcr'nin tam tersi."""
    kr, kg, kb = katsayilar(std)
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 128, ycc[..., 2] - 128
    if aralik == "sinirli":
        y, cb, cr = (y - 16) * 255 / 219, cb * 255 / 224, cr * 255 / 224
    r = y + 2 * (1 - kr) * cr
    b = y + 2 * (1 - kb) * cb
    g = (y - kr * r - kb * b) / kg                     # Y = Kr R + Kg G + Kb B'den G'yi çöz
    return np.stack([r, g, b], axis=-1)


def bgr_nv12(bgr, std="601", adim=None):
    """uint8 BGR (H, W çift) -> NV12 bayt tamponu (sınırlı aralık, 2x2 kroma ortalaması).
    adim: satır adımı (stride) bayt; None ise W. Dolgu baytları 0xCD ile doldurulur (çöp)."""
    H, W = bgr.shape[:2]
    adim = adim or W
    ycc = rgb_ycbcr(bgr[..., ::-1].astype(np.float64), std, "sinirli")
    Y = np.clip(np.round(ycc[..., 0]), 0, 255).astype(np.uint8)
    C = ycc[..., 1:].reshape(H // 2, 2, W // 2, 2, 2).mean(axis=(1, 3))   # 2x2 blok ortalaması
    C = np.clip(np.round(C), 0, 255).astype(np.uint8)                       # (H/2, W/2, 2): Cb, Cr
    tampon = np.full(adim * H * 3 // 2, 0xCD, np.uint8)
    yd = tampon[: adim * H].reshape(H, adim)
    yd[:, :W] = Y
    uv = tampon[adim * H:].reshape(H // 2, adim)
    uv[:, :W] = C.reshape(H // 2, W)                   # U0 V0 U1 V1 ... (iç içe)
    return tampon


def nv12_bgr(tampon, H, W, adim=None, std="601", Ha=None):
    """NV12 bayt tamponu -> uint8 BGR. Adım adım: düzlemleri ayır, kromayı büyüt, matrisi uygula.
    Ha: hizalı yükseklik (ör. 1080 yerine 1088); UV düzlemi adim * Ha baytında başlar."""
    adim, Ha = adim or W, Ha or H
    Y = tampon[: adim * H].reshape(H, adim)[:, :W].astype(np.float64)         # 1. Y düzlemi
    u0 = adim * Ha
    uv = tampon[u0: u0 + adim * H // 2].reshape(H // 2, adim)[:, :W]          # 2. UV düzlemi
    U = uv[:, 0::2].astype(np.float64)                                         # 3. çift sütun Cb
    V = uv[:, 1::2].astype(np.float64)                                         #    tek sütun Cr
    U = U.repeat(2, axis=0).repeat(2, axis=1)                                  # 4. en yakın komşu büyütme
    V = V.repeat(2, axis=0).repeat(2, axis=1)
    rgb = ycbcr_rgb(np.stack([Y, U, V], axis=-1), std, "sinirli")             # 5. ters matris
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)[..., ::-1]         # 6. kırp, yuvarla, BGR


def tum_renkler(r):
    """R = r sabit; G ve B'nin 256x256 bütün değerleri, BGR uint8 görüntü olarak."""
    g, b = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    return np.stack([b, g, np.full_like(g, r)], axis=-1).astype(np.uint8)


def psnr(a, b):
    """SZ (2.119): 10 log10(255^2 / MSE)."""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)


def jpeg(img, q, ornekleme=None):
    """imencode + imdecode; (çözülmüş görüntü, bayt sayısı)."""
    p = [cv2.IMWRITE_JPEG_QUALITY, q]
    if ornekleme is not None:
        p += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, ornekleme]
    ok, buf = cv2.imencode(".jpg", img, p)
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED), buf.size


# ===================================================================== 1. Elle örnek
baslik("1. Elle örnek: BGR = (50, 100, 200)")
px = np.array([[[50, 100, 200]]], np.uint8)
print("HSV  NumPy:", bgr_hsv(px)[0, 0], " cv2:", cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0, 0])
print("HSV  float cv2 (H derece, S, V):", cv2.cvtColor(px.astype(np.float32) / 255, cv2.COLOR_BGR2HSV)[0, 0])
lin = srgb_dogrusal(px[0, 0, ::-1] / 255)
print("doğrusal RGB:", lin)
xyz = M_XYZ @ lin
print("XYZ:", xyz, " beyaz (Xn,Yn,Zn):", BEYAZ)
t = xyz / BEYAZ
print("X/Xn, Y/Yn, Z/Zn:", t, " f:", f_lab(t))
lab = bgr_lab_float(px)[0, 0]
print("Lab float NumPy:", lab, " cv2 float32:", cv2.cvtColor(px.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)[0, 0])
print("Lab 8 bit NumPy:", lab_u8(lab), " cv2:", cv2.cvtColor(px, cv2.COLOR_BGR2Lab)[0, 0])
rgb = px[0, 0, ::-1].astype(np.float64)
for std in ("601", "709"):
    for ar in ("tam", "sinirli"):
        print(f"Y'CbCr {std} {ar:8s}:", rgb_ycbcr(rgb, std, ar))
print("cv2 YCrCb (Y, Cr, Cb sırası!):", cv2.cvtColor(px, cv2.COLOR_BGR2YCrCb)[0, 0])
k709 = rgb_ycbcr(rgb, "709", "sinirli")
yanlis = ycbcr_rgb(k709, "601", "sinirli")
print("709 ile kodla, 601 ile çöz -> RGB:", yanlis, " (doğrusu", rgb, ")")

# ===================================================================== 2. XYZ matrisi
baslik("2. Doğrusal RGB -> XYZ matrisini kromatikliklerden kurmak")
xy = {"R": (0.64, 0.33), "G": (0.30, 0.60), "B": (0.15, 0.06), "W": (0.3127, 0.3290)}  # BT.709 / D65


def xyY_XYZ(x, y, Y=1.0):
    """(x, y) kromatikliği ve Y parlaklığından XYZ: X = xY/y, Z = (1-x-y)Y/y (SZ (2.104)'ün tersi)."""
    return np.array([x * Y / y, Y, (1 - x - y) * Y / y])


P = np.stack([xyY_XYZ(*xy[k]) for k in "RGB"], axis=1)  # sütunlar: Y=1 ölçekli ana renkler
Wt = xyY_XYZ(*xy["W"])                                    # beyazın XYZ'si (Y = 1)
S = np.linalg.solve(P, Wt)                                # P @ S = W  -> ölçek katsayıları
M = P * S                                                 # her sütunu kendi ölçeğiyle çarp
print("ölçekler S:", S)
print("kurulan M:\n", M)
fM = np.abs(M - M_XYZ).max()
print(f"SZ (2.108) ile en büyük fark: {fM:.2e}  EŞİK < 1e-3 ->", "GEÇTİ" if fM < 1e-3 else "KALDI")
print("satır toplamları (beyaz):", M.sum(axis=1), " ikinci satır = BT.709 luma:", M[1])

# ===================================================================== 3. HSV
baslik("3. BGR -> HSV: 2^24 renkte NumPy ve cv2.cvtColor")
t0 = time.perf_counter()
fark = np.zeros(3, np.int64)
esit = 0
dagilim = np.zeros(3, np.int64)   # H farkı 0, 1, >1
for r in range(256):
    im = tum_renkler(r)
    a = bgr_hsv(im).astype(np.int32)
    b = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.int32)
    dH = np.abs(a[..., 0] - b[..., 0])
    dH = np.minimum(dH, 180 - dH)                  # ton çemberdir: 179 ile 0 komşu
    d = np.stack([dH, np.abs(a[..., 1] - b[..., 1]), np.abs(a[..., 2] - b[..., 2])], axis=-1)
    fark = np.maximum(fark, d.reshape(-1, 3).max(axis=0))
    esit += int((d.max(axis=-1) == 0).sum())
    dagilim += np.bincount(np.minimum(dH.ravel(), 2), minlength=3)
print(f"en büyük fark (H, S, V): {fark}  birebir aynı: {esit / 2**24:.6f}  süre {time.perf_counter() - t0:.1f} s")
print("H farkı 0 / 1 / >1 olan renk sayısı:", dagilim)
print("EŞİK: H, S, V farkı <= 1 ->", "GEÇTİ" if fark.max() <= 1 else "KALDI")

# ===================================================================== 4. Lab
baslik("4. BGR -> Lab: 2^24 renkte NumPy ve cv2.cvtColor")
t0 = time.perf_counter()
fark8 = np.zeros(3, np.int64)
say8 = np.zeros(4, np.int64)                         # en büyük kanal farkı 0 / 1 / 2 / 3+
farkf = farkl = 0.0
for r in range(256):
    im = tum_renkler(r)
    lab = bgr_lab_float(im)
    a = lab_u8(lab).astype(np.int32)
    b = cv2.cvtColor(im, cv2.COLOR_BGR2Lab).astype(np.int32)
    d = np.abs(a - b)
    fark8 = np.maximum(fark8, d.reshape(-1, 3).max(axis=0))
    say8 += np.bincount(np.minimum(d.max(axis=-1).ravel(), 3), minlength=4)
    if r % 17 == 0:                                  # float32 yollarını 16 dilimde dene
        bf = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)            # cv2 gamayı kendisi açar
        lin = srgb_dogrusal(im / 255).astype(np.float32)                              # gamayı biz açarız
        bl = cv2.cvtColor(lin, cv2.COLOR_LBGR2Lab)                                    # "L" = doğrusal girdi
        farkf = max(farkf, float(np.abs(lab - bf).max()))
        farkl = max(farkl, float(np.abs(lab - bl).max()))
print(f"8 bit en büyük fark (L, a, b): {fark8}  süre {time.perf_counter() - t0:.1f} s")
print(f"8 bit renk sayısı, en büyük kanal farkı 0 / 1 / 2 / 3+: {say8}")
print(f"float32 COLOR_BGR2Lab  en büyük fark: {farkf:.4f}  (cv2'nin sRGB gama tablosu yaklaşık)")
print(f"float32 COLOR_LBGR2Lab en büyük fark: {farkl:.4f}  (gamayı NumPy açınca)")
gri = np.array([[[0, 0, 0], [255, 255, 255], [128, 128, 128]]], np.uint8)
print("siyah/beyaz/gri Lab float:", bgr_lab_float(gri)[0])
print("cv2 COLOR_BGR2XYZ (50,100,200):", cv2.cvtColor(px.astype(np.float32) / 255, cv2.COLOR_BGR2XYZ)[0, 0],
      " M @ (gamalı RGB):", M_XYZ @ (px[0, 0, ::-1] / 255), " M @ (doğrusal RGB):", M_XYZ @ srgb_dogrusal(px[0, 0, ::-1] / 255))
print("EŞİK: 8 bit fark <= 3 ve LBGR2Lab farkı < 0.05 ->", "GEÇTİ" if fark8.max() <= 3 and farkl < 0.05 else "KALDI")

# ===================================================================== 5. YCrCb
baslik("5. BGR -> YCrCb (JPEG tam aralık, SZ (2.115)): 2^24 renk")
fark = np.zeros(3, np.int64)
for r in range(256):
    im = tum_renkler(r)
    ycc = rgb_ycbcr(im[..., ::-1].astype(np.float64), "601", "tam")
    a = np.clip(np.round(ycc[..., [0, 2, 1]]), 0, 255).astype(np.int32)    # OpenCV sırası Y, Cr, Cb
    b = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb).astype(np.int32)
    fark = np.maximum(fark, np.abs(a - b).reshape(-1, 3).max(axis=0))
print("en büyük fark (Y, Cr, Cb):", fark, " EŞİK <= 1 ->", "GEÇTİ" if fark.max() <= 1 else "KALDI")

# ===================================================================== 6. NV12 / I420
baslik("6a. 1920x1080 kare için bellek (bayt)")
W, H = 1920, 1080
for ad, bpp in [("4:4:4", 3.0), ("4:2:2", 2.0), ("4:2:0", 1.5)]:
    print(f"{ad}: {int(W * H * bpp):>10,d}  ({bpp} bayt/piksel)")
adim, Hh = 2048, 1088                         # örnek: 256'ya hizalı adım, 16'ya hizalı yükseklik
print(f"NV12 adım={adim}, yükseklik hizası {Hh}: tampon {adim * Hh * 3 // 2:,d}; "
      f"UV düzlemi {adim * Hh:,d}. baytta başlar (sıkı düzende {W * H:,d})")

baslik("6b. OpenCV'nin NV12 -> BGR katsayıları (deneyle)")
rng = np.random.default_rng(0)
satir, cikis = [], []
for _ in range(4000):
    y, u, v = rng.integers(0, 256, 3)
    nv = np.zeros((3, 2), np.uint8)                # 2x2 kare: Y düzlemi 2 satır, UV 1 satır
    nv[:2] = y
    nv[2] = (u, v)
    o = cv2.cvtColor(nv, cv2.COLOR_YUV2BGR_NV12)[0, 0].astype(np.float64)
    if (o > 0).all() and (o < 255).all():          # kırpılan örnekleri at
        satir.append([y - 16, u - 128, v - 128, 1.0])
        cikis.append(o[::-1])                      # R, G, B
A, B = np.array(satir), np.array(cikis)
kat, *_ = np.linalg.lstsq(A, B, rcond=None)
print(f"{len(A)} örnek; satırlar (Y-16, U-128, V-128, sabit), sütunlar R, G, B:\n", kat)
for std in ("601", "709"):
    kr, kg, kb = katsayilar(std)
    s = 255 / 224
    beklenen = np.array([[255 / 219] * 3,
                         [0, -2 * kb * (1 - kb) / kg * s, 2 * (1 - kb) * s],
                         [2 * (1 - kr) * s, -2 * kr * (1 - kr) / kg * s, 0]])
    fk = np.abs(kat[:3] - beklenen).max()
    print(f"BT.{std} sınırlı aralık formülü, en büyük fark: {fk:.4f}" + (f"  EŞİK < 0.01 -> {'GEÇTİ' if fk < 0.01 else 'KALDI'}" if std == "601" else ""))

baslik("6c. NV12 -> BGR: NumPy ve cv2 (fruits.jpg, adım 576)")
img = oku("fruits.jpg")                            # 480x512; bu derste kamera karesi yerine örnek görüntü
H, W = img.shape[:2]
ADIM = 576                                         # 512 + 64 bayt dolgu
tam = bgr_nv12(img, "601", ADIM)
print("tampon boyu:", tam.size, "=", ADIM, "x", H, "x 1.5")
bizim = nv12_bgr(tam, H, W, ADIM)
sik = np.vstack([tam[: ADIM * H].reshape(H, ADIM)[:, :W],
                 tam[ADIM * H:].reshape(H // 2, ADIM)[:, :W]])   # cv2 için dolguyu at
ocv = cv2.cvtColor(np.ascontiguousarray(sik), cv2.COLOR_YUV2BGR_NV12)
d = np.abs(bizim.astype(int) - ocv.astype(int))
print(f"NumPy - cv2: en büyük fark {d.max()}, farklı kanal oranı {np.mean(d > 0):.4f}")
print(f"PSNR(orijinal, NumPy) = {psnr(img, bizim):.2f} dB; PSNR(orijinal, cv2) = {psnr(img, ocv):.2f} dB")
hatali = cv2.cvtColor(tam[: W * H * 3 // 2].reshape(H * 3 // 2, W), cv2.COLOR_YUV2BGR_NV12)
print(f"adımı yok sayan okuma: PSNR = {psnr(img, hatali):.2f} dB")
i420 = cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420)   # Y | U (W/2 x H/2) | V
Ypl = i420[:H]
Upl = i420[H:H + H // 4].reshape(H // 2, W // 2)
Vpl = i420[H + H // 4:].reshape(H // 2, W // 2)
nv_ocv = np.vstack([Ypl, np.stack([Upl, Vpl], axis=-1).reshape(H // 2, W)])   # I420 -> NV12
geri = cv2.cvtColor(nv_ocv, cv2.COLOR_YUV2BGR_NV12)
print(f"cv2 I420 kodla -> NV12'ye diz -> cv2 çöz: PSNR = {psnr(img, geri):.2f} dB;"
      f" I420 yolu ile fark {np.abs(geri.astype(int) - cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420).astype(int)).max()}")
ycc_f = rgb_ycbcr(img[..., ::-1].astype(np.float64), "601", "sinirli")[..., 1]   # tam çözünürlük Cb
print(f"cv2 I420 U düzlemi ile ortalama |fark|: sol üst örnek {np.abs(Upl - ycc_f[0::2, 0::2]).mean():.3f}, "
      f"2x2 ortalama {np.abs(Upl - ycc_f.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3))).mean():.3f}")
print("EŞİK: NumPy-cv2 farkı <= 1 ->", "GEÇTİ" if d.max() <= 1 else "KALDI")

baslik("6d. 709 ile kodlanmış kareyi 601 ile çözmek")
t709 = bgr_nv12(img, "709")
yanlis = cv2.cvtColor(t709.reshape(H * 3 // 2, W), cv2.COLOR_YUV2BGR_NV12)
dogru = nv12_bgr(t709, H, W, std="709")
dE = np.linalg.norm(bgr_lab_float(yanlis) - bgr_lab_float(dogru), axis=-1)
print(f"PSNR(doğru çözüm, yanlış çözüm) = {psnr(dogru, yanlis):.2f} dB; "
      f"Delta E76 ortalama {dE.mean():.2f}, %95 {np.percentile(dE, 95):.2f}, en büyük {dE.max():.2f}")

# ===================================================================== 7. BGR/RGB
baslik("7. RGB ile eğitilmiş renk sınıflayıcısına BGR girdi")
rng = np.random.default_rng(1)
tonlar = {"kırmızı": 0, "sarı": 30, "yeşil": 60, "mavi": 120}       # 8 bit OpenCV tonu (derece/2)


def ornek_uret(n):
    X, y = [], []
    for k, h in enumerate(tonlar.values()):
        hsv = np.stack([(h + rng.normal(0, 4, n)) % 180, rng.uniform(120, 255, n), rng.uniform(100, 255, n)], -1)
        rgb = cv2.cvtColor(hsv.astype(np.uint8)[None], cv2.COLOR_HSV2RGB)[0]
        X.append(rgb)
        y += [k] * n
    return np.vstack(X).astype(np.float64) / 255, np.array(y)


Xtr, ytr = ornek_uret(500)
Xte, yte = ornek_uret(500)
clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
dogru_rgb = (clf.predict(Xte) == yte).mean()
tahmin_bgr = clf.predict(Xte[:, ::-1])
print(f"RGB test doğruluğu: {dogru_rgb:.3f}   BGR (kanal ters) test doğruluğu: {(tahmin_bgr == yte).mean():.3f}")
adlar = list(tonlar)
for k, ad in enumerate(adlar):
    say = np.bincount(tahmin_bgr[yte == k], minlength=4)
    print(f"  gerçek {ad:8s} -> BGR ile tahmin: " + ", ".join(f"{adlar[j]} {say[j]}" for j in range(4)))

# ===================================================================== 8. Delta E
baslik("8. Aynı RGB uzaklığı (20 birim), farklı Delta E76")
ciftler = [((20, 20, 20), (20, 40, 20)), ((200, 200, 200), (200, 220, 200)),
           ((200, 30, 30), (220, 30, 30)), ((30, 30, 200), (30, 30, 220)), ((30, 200, 30), (30, 220, 30))]
for p1, p2 in ciftler:
    a = bgr_lab_float(np.array([[p1[::-1], p2[::-1]]], np.uint8))[0]   # (R,G,B) -> BGR dizisi
    print(f"RGB {p1} -> {p2}: Lab1 {np.round(a[0], 2)}, Lab2 {np.round(a[1], 2)}, Delta E76 = {np.linalg.norm(a[0] - a[1]):.2f}")

# ===================================================================== 9. HSV eşikleme
baslik("9. HSV eşikleme: fruits.jpg ve kırmızının ton sarması")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
araliklar = {"portakal": [(8, 20)], "limon+muz": [(21, 30)], "misket+kivi": [(31, 60)], "mor lahana": [(130, 179)]}
maskeler = {}
for ad, ar in araliklar.items():
    m = np.zeros((H, W), np.uint8)
    for lo, hi in ar:
        m |= cv2.inRange(hsv, (lo, 80, 30), (hi, 255, 255))
    maskeler[ad] = m
    print(f"{ad:12s} H {ar}, S>=80, V>=30: {int((m > 0).sum()):6d} piksel ({(m > 0).mean() * 100:.1f}%)")
rng = np.random.default_rng(2)
kirmizi = np.clip(np.stack([rng.normal(20, 8, 10000), rng.normal(20, 8, 10000), rng.normal(200, 10, 10000)], -1), 0, 255)
hk = cv2.cvtColor(kirmizi.astype(np.uint8)[None], cv2.COLOR_BGR2HSV)[0, :, 0]
tek = ((hk >= 0) & (hk <= 10)).mean()
cift = (((hk >= 0) & (hk <= 10)) | (hk >= 170)).mean()
print(f"gürültülü kırmızı yama: H<=10 aralığı {tek:.3f}, H<=10 veya H>=170 {cift:.3f}")

fig, ax = plt.subplots(1, 5, figsize=(15, 3.4))
ax[0].imshow(img[..., ::-1]); ax[0].set_title("fruits.jpg (BGR->RGB)")
for i, (ad, m) in enumerate(maskeler.items(), start=1):
    ax[i].imshow(m, cmap="gray"); ax[i].set_title(f"{ad}: H {araliklar[ad][0]}")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0004_hsv_esikleme.png", dpi=110); plt.close()

# ===================================================================== 10. JPEG
baslik("10a. JPEG kalite -> boyut ve PSNR (cv2.imencode, varsayılan 4:2:0)")
tablo = {}
for ad in ("baboon.jpg", "fruits.jpg"):
    g = oku(ad)
    print(f"{ad} {g.shape[1]}x{g.shape[0]}")
    print(" kalite   bayt   bit/piksel  PSNR(dB)")
    for q in (5, 10, 20, 30, 50, 70, 90, 95):
        dec, n = jpeg(g, q)
        tablo[(ad, q)] = (n, psnr(g, dec))
        print(f"  {q:3d}  {n:7d}   {8 * n / (g.shape[0] * g.shape[1]):6.3f}    {psnr(g, dec):6.2f}")

baslik("10b. Aynı kalitede 4:4:4 ve 4:2:0 (fruits.jpg)")
for q in (50, 90):
    for ad, sf in (("4:2:0", cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420), ("4:4:4", cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444)):
        dec, n = jpeg(img, q, sf)
        print(f"kalite {q} {ad}: {n:6d} bayt, PSNR {psnr(img, dec):.2f} dB")
ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.float64)
k = ycc[:, :, 1:].reshape(H // 2, 2, W // 2, 2, 2).mean(axis=(1, 3)).repeat(2, 0).repeat(2, 1)
alt = np.concatenate([ycc[:, :, :1], k], axis=-1)
alt = cv2.cvtColor(np.clip(np.round(alt), 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)
yalniz = cv2.cvtColor(np.clip(np.round(ycc), 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)
print(f"yalnız 4:2:0 alt örnekleme (sıkıştırma yok): PSNR {psnr(img, alt):.2f} dB; "
      f"yalnız YCrCb gidiş-dönüş yuvarlaması: {psnr(img, yalniz):.2f} dB")

g = oku("baboon.jpg")
y0, x0, s = 300, 180, 96                            # burun-yanak sınırından bir kesit
fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
for a, q in zip(ax, (None, 30, 10, 5)):
    if q is None:
        dec, baslik_ = g, "kaynak"
    else:
        dec, n = jpeg(g, q)
        baslik_ = f"q={q}: {8 * n / g[..., 0].size:.2f} bpp, {psnr(g, dec):.1f} dB"
    a.imshow(dec[y0:y0 + s, x0:x0 + s, ::-1], interpolation="nearest")
    a.set_title(baslik_, fontsize=10); a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0004_jpeg_kalite.png", dpi=110); plt.close()

# ===================================================================== 11. Video
baslik("11. Video kodekleri: vtest.avi, ilk 60 kare")
yol = VERI / "vtest.avi"
cap = cv2.VideoCapture(str(yol))
kareler = []
while len(kareler) < 60:
    ok, f = cap.read()
    if not ok:
        break
    kareler.append(f)
kaynak = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode()
cap.release()
h_, w_ = kareler[0].shape[:2]
print(f"{len(kareler)} kare, {w_}x{h_}; kaynak kodeği {kaynak}")
tmp = CIKTI / "_gecici"
tmp.mkdir(exist_ok=True)
video = {}                                   # kodek adı -> (çözülen kareler, PSNR listesi)
for ad, api, fcc in (("H.264 (Media Foundation)", cv2.CAP_MSMF, "H264"), ("MPEG-4 Part 2 (FFmpeg)", cv2.CAP_FFMPEG, "mp4v")):
    dosya = tmp / f"v_{fcc}.mp4"
    vw = cv2.VideoWriter(str(dosya), api, cv2.VideoWriter_fourcc(*fcc), 10, (w_, h_))
    if not vw.isOpened():
        print(f"{ad}: bu makinede yazıcı açılamadı, atlandı")
        continue
    for f in kareler:
        vw.write(f)
    vw.release()
    c = cv2.VideoCapture(str(dosya))
    ps, cozulen = [], []
    for f in kareler:
        ok, gg = c.read()
        if not ok:
            break
        ps.append(psnr(f, gg))
        cozulen.append(gg)
    c.release()
    n = dosya.stat().st_size
    print(f"{ad}: {n:,d} bayt, {8 * n / (len(kareler) * w_ * h_):.3f} bit/piksel, "
          f"PSNR ortalama {np.mean(ps):.2f} dB, en düşük {np.min(ps):.2f} dB (kare {int(np.argmin(ps))})")
    video[ad] = (cozulen, ps)
    dosya.unlink()
tmp.rmdir()

# Şekil 7: H.264'ün en düşük PSNR'li karesinde en çok hareket eden 96x96 kesit
if video:
    ad0 = next(iter(video))
    k = int(np.argmin(video[ad0][1]))
    hareket = np.abs(kareler[k].astype(np.int16) - kareler[max(k - 1, 0)].astype(np.int16)).sum(axis=2)
    s = 96
    toplam = cv2.boxFilter(hareket.astype(np.float64), -1, (s, s), normalize=False)[s // 2: h_ - s // 2, s // 2: w_ - s // 2]
    y0, x0 = np.unravel_index(np.argmax(toplam), toplam.shape)
    print(f"Şekil 7: kare {k}, kesit y={y0}-{y0 + s}, x={x0}-{x0 + s} (önceki kareden en çok değişen bölge)")
    paneller = [("kaynak", kareler[k])] + [(a, v[0][k]) for a, v in video.items()]
    fig, ax = plt.subplots(1, len(paneller) + 1, figsize=(3.3 * (len(paneller) + 1), 3.6))
    for a, (bas, f) in zip(ax, paneller):
        kes = f[y0:y0 + s, x0:x0 + s]
        if bas != "kaynak":
            bas = f"{bas.split(' (')[0]}: {psnr(kareler[k][y0:y0 + s, x0:x0 + s], kes):.1f} dB"
        a.imshow(kes[..., ::-1], interpolation="nearest"); a.set_title(bas, fontsize=10); a.axis("off")
    fark = np.abs(kareler[k][y0:y0 + s, x0:x0 + s].astype(np.int16) - video[ad0][0][k][y0:y0 + s, x0:x0 + s]).max(axis=2)
    ax[-1].imshow(fark, cmap="magma", vmin=0, vmax=20, interpolation="nearest")
    ax[-1].set_title("|kaynak - H.264| (0-20)", fontsize=10); ax[-1].axis("off")
    plt.tight_layout(); plt.savefig(CIKTI / "0004_video_artefakt.png", dpi=110); plt.close()

# ===================================================================== 12. Doğruluk ve artırma
baslik("12. JPEG kalitesine göre doğruluk ve JPEG artırması")


def jpeg_gri(x, q):
    """Gri uint8 görüntüyü q kalitesiyle JPEG'e yazıp geri oku."""
    return cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(q)])[1], cv2.IMREAD_GRAYSCALE)


def artir(xs, rng):
    """JPEG artırması: her örneğe rastgele kalite q ~ U{2..95} uygula."""
    return np.stack([jpeg_gri(x, rng.integers(2, 96)) for x in xs])


def deney(ad, Xtr, ytr, Xte, yte, ozellik, rng):
    """Temiz ve artırmalı (1 temiz + 1 JPEG kopya) eğitim; test kalitesine göre doğruluk."""
    m_temiz = SVC().fit(ozellik(Xtr), ytr)
    m_art = SVC().fit(ozellik(np.concatenate([Xtr, artir(Xtr, rng)])), np.concatenate([ytr, ytr]))
    print(f"{ad}: eğitim {len(Xtr)}, test {len(Xte)}")
    print("  test kalitesi  PSNR(dB)  temiz-eğitim  artırmalı-eğitim")
    sonuc = []
    for q in (None, 50, 20, 10, 5, 2):
        Xt = Xte if q is None else np.stack([jpeg_gri(x, q) for x in Xte])
        p = np.mean([psnr(a, b) for a, b in zip(Xte, Xt)]) if q else float("inf")
        a1 = (m_temiz.predict(ozellik(Xt)) == yte).mean()
        a2 = (m_art.predict(ozellik(Xt)) == yte).mean()
        sonuc.append((q, a1, a2))
        print(f"  {'kaynak' if q is None else q:>8}     {p:6.2f}     {a1:.3f}         {a2:.3f}")
    return sonuc


# (a) Rakamlar: sklearn digits, 16x16'ya büyütülmüş; şekil kaba, yüksek frekansa az bağlı.
rng = np.random.default_rng(0)
dg = load_digits()
X16 = np.stack([cv2.resize((x / 16 * 255).astype(np.uint8), (16, 16), interpolation=cv2.INTER_LINEAR) for x in dg.images])
sira = rng.permutation(len(X16))
tr, te = sira[:1200], sira[1200:]
piksel = lambda xs: xs.reshape(len(xs), -1) / 255.0
s_rakam = deney("(a) rakamlar 16x16, SVC(piksel)", X16[tr], dg.target[tr], X16[te], dg.target[te], piksel, rng)

# (b) İnce doku: 32x32 sinüs ızgarası; sınıf = uzaysal frekans (0,18-0,24 ya da 0,26-0,32 devir/piksel).
N = 32
yy, xx = np.mgrid[0:N, 0:N]


def izgara_uret(n):
    X, y = [], []
    for i in range(n):
        c = i % 2
        f = rng.uniform(0.18, 0.24) if c == 0 else rng.uniform(0.26, 0.32)
        th, ph, A = rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi), rng.uniform(15, 40)
        im = 128 + A * np.cos(2 * np.pi * f * (xx * np.cos(th) + yy * np.sin(th)) + ph) + rng.normal(0, 8, (N, N))
        X.append(np.clip(im, 0, 255).astype(np.uint8))
        y.append(c)
    return np.stack(X), np.array(y)


def genlik(xs):
    """Özellik: log(1 + |FFT|), yani genlik spektrumu (Ders 0007); faz ve konumdan bağımsız."""
    F = np.abs(np.fft.fft2(xs.astype(np.float64) - 128, axes=(1, 2)))
    return np.log1p(F.reshape(len(xs), -1))


Xtr, ytr = izgara_uret(1500)
Xte, yte = izgara_uret(1000)
s_doku = deney("(b) ince doku 32x32, SVC(genlik spektrumu)", Xtr, ytr, Xte, yte, genlik, rng)

fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
qs = [2, 5, 10, 20, 50]
for sonuc, ad, st in ((s_rakam, "rakamlar", "o"), (s_doku, "ince doku", "s")):
    d = {q: (a1, a2) for q, a1, a2 in sonuc}
    ax[0].plot(qs, [d[q][0] for q in qs], st + "-", label=f"{ad}: temiz eğitim")
    ax[0].plot(qs, [d[q][1] for q in qs], st + "--", label=f"{ad}: JPEG artırmalı")
ax[0].axhline(0.5, c="gray", lw=1, ls=":", label="doku: şans düzeyi")
ax[0].set_xscale("log"); ax[0].set_xticks(qs, [str(q) for q in qs]); ax[0].minorticks_off()
ax[0].set_xlabel("test JPEG kalitesi (log eksen)"); ax[0].set_ylabel("doğruluk")
ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ornek = Xte[1]
ax[1].imshow(np.hstack([ornek] + [jpeg_gri(ornek, q) for q in (20, 10, 5)]), cmap="gray", interpolation="nearest")
ax[1].set_title("doku örneği: kaynak | q=20 | q=10 | q=5", fontsize=10); ax[1].axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0004_jpeg_dogruluk.png", dpi=110); plt.close()
print("PNG: 0004_hsv_esikleme.png, 0004_jpeg_kalite.png, 0004_video_artefakt.png, 0004_jpeg_dogruluk.png")
```

Çıktı (bu makinede, olduğu gibi):

```
=== 1. Elle örnek: BGR = (50, 100, 200) ===
HSV  NumPy: [ 10 191 200]  cv2: [ 10 191 200]
HSV  float cv2 (H derece, S, V): [20.      0.75    0.7843]
doğrusal RGB: [0.5776 0.1274 0.0319]
XYZ: [0.2895 0.2163 0.0567]  beyaz (Xn,Yn,Zn): [0.9505 1.     1.0888]
X/Xn, Y/Yn, Z/Zn: [0.3046 0.2163 0.052 ]  f: [0.6729 0.6003 0.3734]
Lab float NumPy: [53.6295 36.3068 45.3787]  cv2 float32: [53.5156 36.375  45.3125]
Lab 8 bit NumPy: [137 164 173]  cv2: [137 164 173]
Y'CbCr 601 tam     : [124.2     86.1264 182.0656]
Y'CbCr 601 sinirli : [122.6659  91.2169 175.4929]
Y'CbCr 709 tam     : [117.65    91.5428 180.2924]
Y'CbCr 709 sinirli : [117.0406  95.9748 173.9352]
cv2 YCrCb (Y, Cr, Cb sırası!): [124 182  86]
709 ile kodla, 601 ile çöz -> RGB: [190.9639  92.8524  53.0478]  (doğrusu [200. 100.  50.] )

=== 2. Doğrusal RGB -> XYZ matrisini kromatikliklerden kurmak ===
ölçekler S: [0.2126 0.7152 0.0722]
kurulan M:
 [[0.4124 0.3576 0.1805]
 [0.2126 0.7152 0.0722]
 [0.0193 0.1192 0.9505]]
SZ (2.108) ile en büyük fark: 3.05e-04  EŞİK < 1e-3 -> GEÇTİ
satır toplamları (beyaz): [0.9505 1.     1.0891]  ikinci satır = BT.709 luma: [0.2126 0.7152 0.0722]

=== 3. BGR -> HSV: 2^24 renkte NumPy ve cv2.cvtColor ===
en büyük fark (H, S, V): [1 1 0]  birebir aynı: 0.966452  süre 3.5 s
H farkı 0 / 1 / >1 olan renk sayısı: [16409107   368109        0]
EŞİK: H, S, V farkı <= 1 -> GEÇTİ

=== 4. BGR -> Lab: 2^24 renkte NumPy ve cv2.cvtColor ===
8 bit en büyük fark (L, a, b): [2 3 2]  süre 4.7 s
8 bit renk sayısı, en büyük kanal farkı 0 / 1 / 2 / 3+: [12483785  4284919     8500       12]
float32 COLOR_BGR2Lab  en büyük fark: 0.4666  (cv2'nin sRGB gama tablosu yaklaşık)
float32 COLOR_LBGR2Lab en büyük fark: 0.0304  (gamayı NumPy açınca)
siyah/beyaz/gri Lab float: [[  0.      0.      0.   ]
 [100.      0.      0.   ]
 [ 53.585   0.      0.   ]]
cv2 COLOR_BGR2XYZ (50,100,200): [0.4991 0.4614 0.2482]  M @ (gamalı RGB): [0.4991 0.4614 0.2482]  M @ (doğrusal RGB): [0.2895 0.2163 0.0567]
EŞİK: 8 bit fark <= 3 ve LBGR2Lab farkı < 0.05 -> GEÇTİ

=== 5. BGR -> YCrCb (JPEG tam aralık, SZ (2.115)): 2^24 renk ===
en büyük fark (Y, Cr, Cb): [1 1 1]  EŞİK <= 1 -> GEÇTİ

=== 6a. 1920x1080 kare için bellek (bayt) ===
4:4:4:  6,220,800  (3.0 bayt/piksel)
4:2:2:  4,147,200  (2.0 bayt/piksel)
4:2:0:  3,110,400  (1.5 bayt/piksel)
NV12 adım=2048, yükseklik hizası 1088: tampon 3,342,336; UV düzlemi 2,228,224. baytta başlar (sıkı düzende 2,073,600)

=== 6b. OpenCV'nin NV12 -> BGR katsayıları (deneyle) ===
604 örnek; satırlar (Y-16, U-128, V-128, sabit), sütunlar R, G, B:
 [[ 1.1637  1.1643  1.1638]
 [-0.0003 -0.3907  2.0177]
 [ 1.5961 -0.8133  0.0007]
 [ 0.0218 -0.052   0.0343]]
BT.601 sınırlı aralık formülü, en büyük fark: 0.0010  EŞİK < 0.01 -> GEÇTİ
BT.709 sınırlı aralık formülü, en büyük fark: 0.2804

=== 6c. NV12 -> BGR: NumPy ve cv2 (fruits.jpg, adım 576) ===
tampon boyu: 414720 = 576 x 480 x 1.5
NumPy - cv2: en büyük fark 1, farklı kanal oranı 0.0417
PSNR(orijinal, NumPy) = 40.15 dB; PSNR(orijinal, cv2) = 40.15 dB
adımı yok sayan okuma: PSNR = 9.37 dB
cv2 I420 kodla -> NV12'ye diz -> cv2 çöz: PSNR = 37.18 dB; I420 yolu ile fark 0
cv2 I420 U düzlemi ile ortalama |fark|: sol üst örnek 0.252, 2x2 ortalama 1.160
EŞİK: NumPy-cv2 farkı <= 1 -> GEÇTİ

=== 6d. 709 ile kodlanmış kareyi 601 ile çözmek ===
PSNR(doğru çözüm, yanlış çözüm) = 38.69 dB; Delta E76 ortalama 2.38, %95 3.97, en büyük 6.61

=== 7. RGB ile eğitilmiş renk sınıflayıcısına BGR girdi ===
RGB test doğruluğu: 1.000   BGR (kanal ters) test doğruluğu: 0.249
  gerçek kırmızı  -> BGR ile tahmin: kırmızı 0, sarı 0, yeşil 0, mavi 500
  gerçek sarı     -> BGR ile tahmin: kırmızı 0, sarı 0, yeşil 440, mavi 60
  gerçek yeşil    -> BGR ile tahmin: kırmızı 0, sarı 1, yeşil 499, mavi 0
  gerçek mavi     -> BGR ile tahmin: kırmızı 500, sarı 0, yeşil 0, mavi 0

=== 8. Aynı RGB uzaklığı (20 birim), farklı Delta E76 ===
RGB (20, 20, 20) -> (20, 40, 20): Lab1 [ 6.32 -0.    0.  ], Lab2 [ 13.92 -13.42  10.69], Delta E76 = 18.77
RGB (200, 200, 200) -> (200, 220, 200): Lab1 [80.6  0.   0. ], Lab2 [ 85.82 -10.37   7.56], Delta E76 = 13.85
RGB (200, 30, 30) -> (220, 30, 30): Lab1 [43.22 63.04 45.22], Lab2 [47.29 68.45 50.29], Delta E76 = 8.45
RGB (30, 30, 200) -> (30, 30, 220): Lab1 [ 27.77  58.06 -83.88], Lab2 [ 30.33  63.82 -91.24], Delta E76 = 9.70
RGB (30, 200, 30) -> (30, 220, 30): Lab1 [ 70.65 -69.19  65.13], Lab2 [ 77.01 -74.84  70.77], Delta E76 = 10.21

=== 9. HSV eşikleme: fruits.jpg ve kırmızının ton sarması ===
portakal     H [(8, 20)], S>=80, V>=30:  84253 piksel (34.3%)
limon+muz    H [(21, 30)], S>=80, V>=30:  57050 piksel (23.2%)
misket+kivi  H [(31, 60)], S>=80, V>=30:  29624 piksel (12.1%)
mor lahana   H [(130, 179)], S>=80, V>=30:  18207 piksel (7.4%)
gürültülü kırmızı yama: H<=10 aralığı 0.602, H<=10 veya H>=170 1.000

=== 10a. JPEG kalite -> boyut ve PSNR (cv2.imencode, varsayılan 4:2:0) ===
baboon.jpg 512x512
 kalite   bayt   bit/piksel  PSNR(dB)
    5     9946    0.304     20.09
   10    16865    0.515     21.95
   20    27637    0.843     23.51
   30    36286    1.107     24.44
   50    50389    1.538     25.65
   70    74230    2.265     27.02
   90   137996    4.211     30.95
   95   190017    5.799     32.12
fruits.jpg 512x480
 kalite   bayt   bit/piksel  PSNR(dB)
    5     6033    0.196     24.42
   10     8664    0.282     27.26
   20    13401    0.436     29.72
   30    17473    0.569     30.92
   50    24411    0.795     32.25
   70    34285    1.116     33.45
   90    65800    2.142     37.00
   95    91238    2.970     39.07

=== 10b. Aynı kalitede 4:4:4 ve 4:2:0 (fruits.jpg) ===
kalite 50 4:2:0:  24411 bayt, PSNR 32.25 dB
kalite 50 4:4:4:  32430 bayt, PSNR 34.20 dB
kalite 90 4:2:0:  65800 bayt, PSNR 37.00 dB
kalite 90 4:4:4:  88603 bayt, PSNR 43.41 dB
yalnız 4:2:0 alt örnekleme (sıkıştırma yok): PSNR 40.25 dB; yalnız YCrCb gidiş-dönüş yuvarlaması: 64.09 dB

=== 11. Video kodekleri: vtest.avi, ilk 60 kare ===
60 kare, 768x576; kaynak kodeği MP43
H.264 (Media Foundation): 2,687,236 bayt, 0.810 bit/piksel, PSNR ortalama 43.05 dB, en düşük 40.61 dB (kare 3)
MPEG-4 Part 2 (FFmpeg): 881,517 bayt, 0.266 bit/piksel, PSNR ortalama 36.99 dB, en düşük 34.43 dB (kare 0)
Şekil 7: kare 3, kesit y=240-336, x=593-689 (önceki kareden en çok değişen bölge)

=== 12. JPEG kalitesine göre doğruluk ve JPEG artırması ===
(a) rakamlar 16x16, SVC(piksel): eğitim 1200, test 597
  test kalitesi  PSNR(dB)  temiz-eğitim  artırmalı-eğitim
    kaynak        inf     0.992         0.992
        50      33.26     0.992         0.992
        20      29.42     0.990         0.990
        10      26.51     0.987         0.990
         5      22.75     0.983         0.990
         2      19.13     0.972         0.980
(b) ince doku 32x32, SVC(genlik spektrumu): eğitim 1500, test 1000
  test kalitesi  PSNR(dB)  temiz-eğitim  artırmalı-eğitim
    kaynak        inf     0.962         0.950
        50      30.07     0.929         0.976
        20      27.27     0.870         0.961
        10      24.79     0.788         0.927
         5      22.74     0.539         0.746
         2      22.08     0.500         0.541
PNG: 0004_hsv_esikleme.png, 0004_jpeg_kalite.png, 0004_video_artefakt.png, 0004_jpeg_dogruluk.png
```

**Çıktıyı okuma.**

- **1. bölüm:** elle örneğin bütün sayıları çıkar. `float32` Lab'da cv2 53,52 verir, NumPy 53,63: fark 4. bölümde açıklanıyor.
- **2. bölüm:** ölçekler *s* = (0,2126; 0,7152; 0,0722) çıkar: BT.709 luma katsayıları ana renklerin parlaklığıdır. (2.108) ile fark 3,05×10⁻⁴. Kurulan beyazın *Z*'si 1,0891; (2.108)'inki 1,0888. Fark, beyaz kromatikliğinin dört basamağa yuvarlanmasından gelir.
- **3. bölüm (HSV):** 2²⁴ rengin %96,6'sı birebir aynı; kalan %3,4'ünde ton ya da doygunlukta 1 fark var (tonda 368 109 renk); 1'den büyük fark yok, V hep aynı. Fark, OpenCV'nin 8 bit yolunda bölmeyi tamsayı tablolarıyla yapmasından gelir; NumPy float64 ile hesaplayıp yuvarlar.
- **4. bölüm (Lab):** 8 bit yolda renklerin %74,4'ü birebir aynı, %25,5'inde 1 fark, 8 500 renkte 2, 12 renkte 3 fark var. OpenCV 8 bit Lab'ı sabit noktalı tablolarla hesaplar; 3 birim 8 bit *a* farkı, 3 birim *a*\* demektir. `float32` `BGR2Lab` yolu 0,47'ye kadar sapar; aynı dönüşüm gamayı NumPy açınca (`LBGR2Lab`) 0,03'e iner. Yani sapma OpenCV'nin sRGB gama tablosundan gelir. Hassas Δ*E* için gamayı kendin aç. `BGR2XYZ` çıktısı *M*·(gamalı RGB)'ye eşittir: OpenCV XYZ için gamayı açmaz.
- **5. bölüm:** `COLOR_BGR2YCrCb` = SZ (2.115), yuvarlamada en çok 1 fark.
- **6b:** kestirilen katsayılar 1,164 / 1,596 / −0,391 / −0,813 / 2,018; sabit terimler sıfıra yakın (0,02-0,05). `COLOR_YUV2BGR_NV12` = BT.601 sınırlı aralık.
- **6c:** NumPy ve cv2 NV12 çözümü kanalların %4,2'sinde 1 farklı, PSNR'leri aynı (40,15 dB). Adımı yok sayan okuma 9,37 dB. cv2'nin I420 kodlayıcısı ile yol 37,18 dB verir, bizim kodlayıcı 40,15 dB. Neden: son satır, cv2'nin U düzleminin 2×2 ortalamaya değil, bloğun sol üst pikseline yakın olduğunu gösterir (ortalama fark 0,25'e karşı 1,16). cv2 renk düzlemini ortalamadan örnekliyor; bu örtüşme (aliasing) üretir (Ders 0007).
- **6d:** 709 kodlu kareyi 601 ile çözmek ortalama Δ*E* = 2,38, en büyük 6,61 kayma verir; PSNR yine 38,7 dB'dir. PSNR bu hatayı neredeyse gizler.
- **7. bölüm:** RGB %100, BGR %24,9. Kırmızı ↔ mavi yer değiştirir, yeşil korunur.
- **8. bölüm:** 20 birimlik RGB farkı koyu gride (yeşil kanal +20) Δ*E* = 18,77, açık gride 13,85, doygun kırmızıda 8,45 verir. Aynı RGB uzaklığı iki kattan fazla farklı algısal fark demektir.
- **9. bölüm:** dört ton aralığı meyveleri ayırır (Şekil 4). Sınırlar kusursuz değil: portakal maskesi kivinin kahverengi kabuğunu da alır; gölgelerde *V* eşiği nesneyi keser. Kırmızı yamada tek aralık %60,2, iki aralık %100.
- **10a:** kalite 5'ten 95'e boyut yaklaşık 19 (baboon) ve 15 (fruits) kat artar. Dokulu `baboon.jpg` aynı kalitede iki kat daha fazla bit harcar ve yine de 4-7 dB daha düşük PSNR alır: doku pahalıdır. Kaynak dosyalar zaten JPEG'dir; PSNR çözülmüş kaynağa göredir.
- **10b:** kalite 90'da 4:4:4, 4:2:0'a göre %35 fazla bayt harcar ve 6,4 dB kazanır. Yalnız 4:2:0 alt örnekleme PSNR'yi 40,25 dB'e sınırlar; YCrCb gidiş-dönüş yuvarlaması tek başına 64 dB'dir (ihmal edilebilir).
- **11. bölüm:** H.264 0,81 bit/piksel ile ortalama 43,05 dB; MPEG-4 Part 2 0,27 bit/piksel ile 36,99 dB. OpenCV'nin bu iki yazıcısı bit hızı ayarı sunmaz (`VIDEOWRITER_PROP_QUALITY` Media Foundation'da sonucu değiştirmedi); bu yüzden iki kodlayıcı aynı bit hızında karşılaştırılamadı. Bit hızı taraması Aşama 8, Ders 0023'te FFmpeg ile yapılır. `vtest.avi` zaten MPEG-4 (MP43) ile sıkıştırılmıştır; PSNR çözülmüş kaynağa göredir. Bu bölüm Windows'a bağlıdır; yazıcı açılmazsa atlanır. H.264'ün en düşük PSNR'li karesi (kare 3) Şekil 7'de: önceki kareden en çok değişen 96×96 kesit yürüyen kişiyi içerir. Hata kişinin kenarlarında (özellikle bacaklarda) yoğunlaşır; durağan zeminde küçüktür. Yüksek bit hızında (0,81 bit/piksel) göz farkı zor seçer; hata haritası seçer.
- **12. bölüm:** rakamlarda düşüş küçük (0,992 → 0,972); ince dokuda büyük (0,962 → 0,539). Artırma ince dokuda kalite 10'da +0,139, kalite 5'te +0,207 kazandırır; kalite 2'de hiçbir model kurtaramaz (Şekil 6 sağda q = 5'te bile örnek düz gridir).

![fruits.jpg ve dört HSV ton aralığının maskeleri](gorsel/k4-sek-04.png)

*Şekil 4. `fruits.jpg` ve dört ton aralığının maskesi (*S* ≥ 80, *V* ≥ 30, OpenCV 8 bit ton). Portakal (8-20), limon ve muz (21-30), misket limonu ve kivi (31-60), mor lahana (130-179). Ton tek eksende iyi ayırır; ama portakal ile kivinin kahverengi kabuğu gibi yakın tonlar ve gölgeler maskeyi bozar: portakal maskesi kivi kabuğunu da alır.*

![baboon.jpg kesitinin dört JPEG kalitesinde görünümü](gorsel/k4-sek-05.png)

*Şekil 5. `baboon.jpg`'den 96×96 kesit, en yakın komşu büyütmeyle. Kalite 30'da doku yumuşar. Kalite 10'da 8×8 bloklar ve renk lekeleri görünür. Kalite 5'te bloklar düz karelere döner; 4:2:0 yüzünden renk blokları (16×16) parlaklık bloklarından iridir ve burun kenarında renk taşar.*

![vtest.avi karesinden hareketli kesit: kaynak, H.264, MPEG-4 Part 2 ve H.264 hata haritası](gorsel/k4-sek-06.png)

*Şekil 7. `vtest.avi`, kare 3 (H.264'ün en düşük PSNR'li karesi), önceki kareden en çok değişen 96×96 kesit, en yakın komşu büyütmeyle. Soldan: kaynak, H.264 (0,81 bit/piksel), MPEG-4 Part 2 (0,27 bit/piksel) ve H.264 mutlak hatası (en büyük kanal, 0-20 ölçeği). Hata yürüyen kişinin kenarlarında toplanır: hareketli bölgede tahmin hatası büyüktür. MPEG-4 Part 2'de zemin hafif bloklu ve lekelidir. Başlıktaki dB değeri kesitin PSNR'sidir.*

![Test JPEG kalitesine göre doğruluk; rakam ve ince doku görevleri](gorsel/k4-sek-07.png)

*Şekil 6. Solda: test görüntülerinin JPEG kalitesine göre doğruluk. Daireler rakam görevi, kareler ince doku görevi; düz çizgi temiz eğitim, kesikli çizgi JPEG artırmalı eğitim. Sağda: ince doku örneğinin kaynak, q = 20, q = 10 ve q = 5 hâlleri. q = 10'da ızgara 8×8 bloklara bölünür; q = 5'te yalnız blok ortalamaları kalır ve sınıf bilgisi kaybolur.*

### Sık yapılan hatalar

**Hata 1: RGB ile eğitilmiş modele BGR vermek.** Belirti: hata yok, doğruluk birkaç puan düşük; kırmızı ve mavi sınıflar karışır. Neden: `cv2.imread` ve `VideoCapture` BGR verir. Düzeltme: girişte bir kez `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` çağır; dönüşümü bir fonksiyona koy ve her yerde onu kullan. Test: kırmızı bir kare ver, modelin ilk katmanına giden tensörün 0. kanalının büyük olduğunu doğrula.

**Hata 2: NV12 satır adımını ve yükseklik hizasını yok saymak.** Belirti: görüntü eğik kayar, alt kısımda renkli şeritler çıkar, renkler yanlıştır (kodda PSNR 9,37 dB). Neden: UV düzlemini *W*·*H* baytında aramak; doğrusu *s*·*H*ₐ. Düzeltme: kod çözücünün verdiği adımı ve düzlem başlangıçlarını kullan; `cv2.cvtColor`'a vermeden önce dolguyu at.

**Hata 3: 601/709 ya da tam/sınırlı aralık karışıklığı.** Belirti: renkler hafifçe kayık (709 → 601: ortalama Δ*E* = 2,4); ya da siyahlar gri ve görüntü soluk (sınırlı aralığı tam sanmak). Neden: `COLOR_YUV2BGR_NV12` her zaman BT.601 sınırlı aralık varsayar. HD kameraların çoğu BT.709 kodlar. Düzeltme: akıştaki renk bilgisini oku; gerekiyorsa Bölüm 5'teki matrisi kendin uygula.

**Hata 4: OpenCV'nin 8 bit kodlamalarını unutmak.** Belirti: eşikler hiçbir şey yakalamaz ya da her şeyi yakalar; Δ*E* anlamsız çıkar. Neden: HSV'de *H* ∈ [0, 180) (`_FULL` ile 0-255); Lab'da *L*·2,55, *a* + 128, *b* + 128. İnternetteki eşikler çoğu zaman 0-360 derece ve 0-100 yüzdedir. Düzeltme: eşiği yazmadan önce birimini çevir; Δ*E*'yi float Lab'da hesapla.

**Hata 5: Gamayı açmadan doğrusal işlem yapmak.** Belirti: iki görüntünün ortalaması karanlık çıkar; XYZ ve renk sıcaklığı hesapları tutmaz. Neden: dosyadaki değer gama kodludur; `COLOR_BGR2XYZ` gamayı açmaz. Düzeltme: önce `srgb_dogrusal` uygula, işlemi yap, sonra yeniden gama kodla.

**Hata 6: Kırmızıyı tek ton aralığıyla eşiklemek.** Belirti: kırmızı nesnenin yarısı maskede yok. Neden: ton çemberdir; kırmızı 0 ve 179 çevresine bölünür. Düzeltme: [0, 10] ∪ [170, 179] iki maskeyi birleştir; ya da Lab'da *a*\* ile eşikle. Düşük doygunluklu pikselleri *S* alt sınırıyla dışarıda bırak.

**Hata 7: Eğitimi temiz görüntüyle, sahayı sıkıştırılmış akışla yapmak.** Belirti: doğrulama kümesinde yüksek doğruluk, sahada düşük; düşüş hızlı hareket eden ve küçük nesnelerde toplanır. Neden: eğitim verisinde blok, halka ve bulanıklık yok. Düzeltme: JPEG ya da video kodek artırması; doğrulama kümesini sahadaki bit hızıyla kodla ve ayrıca ölç.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** OpenCV dizisinde BGR = (0, 128, 255) olan pikselin `COLOR_BGR2HSV` ile 8 bit ton (H) değeri kaçtır?

a) 30 (derece cinsinden ton)

b) 15 (30° / 2)

c) 60 (turuncu, sarıya yakın)

d) 120 (yeşil kanal 128 olduğu için)

**Soru 2.** 1280×720 bir kare NV12 biçiminde, satır adımı 1280, yükseklik hizası yok. Tampon kaç bayttır?

a) 2 764 800 bayt (3 bayt/piksel)

b) 1 843 200 bayt (2 bayt/piksel)

c) 1 382 400 bayt (1,5 bayt/piksel)

d) 921 600 bayt (yalnız Y düzlemi)

**Soru 3.** Sınırlı aralıkla (Y 16-235) kodlanmış bir video, tam aralık varsayılarak çözülüyor. Görüntüde ne görürsün?

a) Siyahlar koyu gri, beyazlar hafif gri: soluk, kontrastı düşük görüntü

b) Siyahlar ve beyazlar kırpılır: kontrastı yüksek görüntü

c) Kırmızı ile mavi yer değiştirir

d) Hiçbir fark olmaz; aralık yalnız renk kanallarını etkiler

**Soru 4.** İki ürün renginin aynı olup olmadığını ölçmek istiyorsun. Hangi yol doğrudur?

a) 8 bit BGR değerlerinin Öklid uzaklığı

b) HSV'de yalnız ton farkı

c) `COLOR_BGR2XYZ` çıktısında Öklid uzaklığı

d) Gamayı aç, Lab'a çevir, float *L*\**a*\**b*\*'de Δ*E* hesapla

**Soru 5.** Kalite 90'da 4:4:4 JPEG, 4:2:0'a göre fruits.jpg'de 6,4 dB daha yüksek PSNR verdi. Bunun ana nedeni nedir?

a) 4:4:4 daha büyük DCT blokları kullanır

b) 4:2:0 renk düzlemini küçülttüğü için PSNR, kaliteden bağımsız bir tavana (yaklaşık 40 dB) takılır

c) 4:4:4 parlaklık kanalını daha ince niceler

d) 4:2:0'da renk kanalları hiç kodlanmaz

### Kendin yap

1. **I420 ve YV12 çözücü.** `i420_bgr(tampon, H, W)` fonksiyonunu yaz. U ve V düzlemlerini Bölüm 7'deki konumlardan oku; sonra `nv12_bgr`'nin 4-6. adımlarını kullan. `cv2.COLOR_YUV2BGR_I420` ile karşılaştır (fark ≤ 1 beklenir). Sonra YV12 için düzlem sırasını değiştir ve `COLOR_YUV2BGR_YV12` ile karşılaştır. **Cevap:**  `Y = t[:W*H].reshape(H, W)`; `U = t[W*H : W*H + W*H//4].reshape(H//2, W//2)`; `V = t[W*H + W*H//4 :].reshape(H//2, W//2)`. YV12'de U ile V'nin dilimleri yer değiştirir. Büyütme `repeat(2, 0).repeat(2, 1)`, matris `ycbcr_rgb(..., "601", "sinirli")`. OpenCV'nin I420 ve NV12 çözücüleri aynı katsayıları kullanır (kodun 6c bölümü I420 ve NV12 yolları arasında 0 fark buldu); bu yüzden fark yine en çok 1 olur.
2. **Ton gürültüsünü ölç.** *R* = 150, *G* = 150 − Δ/2, *B* = 150 − Δ rengini al (*u* = 0,5). Her kanala *σ* = 2 Gauss gürültüsü ekle (100 000 örnek). Tonu float formülle hesapla. Δ ∈ {20, 60, 150} için tonun standart sapmasını Bölüm 4'teki 60*σ*√(1,5)/Δ ile karşılaştır. **Cevap:**  Formül: 7,35°, 2,45°, 0,98°. Bu kurulumda ölçülen: 7,60°, 2,46°, 0,98°. Δ = 20'de ölçüm biraz büyüktür: *σ*/Δ = 0,1 olur ve birinci mertebe Taylor yaklaşımı zayıflar. Paydayı sabit sayan basit tahmin (∂*H*/∂*G* = 60/Δ, ∂*H*/∂*B* = −60/Δ, R yok sayılır) 8,49°, 2,83°, 1,13° verir ve gerçeği aşar. Tam türevde B paydada da vardır: ∂*H*/∂*B* = −60(1 − *u*)/Δ = −30/Δ; R'nin katkısı −30/Δ eklenir. Varyans çarpanı 2 yerine 1,5 olur.
3. **Aralık ve standart dedektörü.** Bir NV12 karesinin Y düzleminden tam mı sınırlı mı aralık olduğunu tahmin eden bir fonksiyon yaz. İpucu: Y'nin %0,1 ve %99,9 yüzdeliklerine bak. Sonra aynı kareyi 601 ve 709 ile çöz; kodun 6d bölümündeki gibi Δ*E* ortalamasını raporla. Hangi durumda bu tahmin yanılır? **Cevap:**  Sınırlı aralıkta Y neredeyse hiç 16'nın altına ve 235'in üstüne çıkmaz (kodlayıcılar ara sıra aşabilir). Kural: alt yüzdelik ≥ 14 ve üst yüzdelik ≤ 237 ise "sınırlı" de. Yanılma: düşük kontrastlı sahnede (sis, gece, gri duvar) tam aralıklı görüntü de 16-235 içinde kalır. Bu yüzden histogram yalnız ipucudur; asıl bilgi akışın renk alanlarındadır (H.264 VUI: `video_full_range_flag`, `matrix_coefficients`; Aşama 8, Ders 0023). 601 ile 709 arasını görüntüden ayırmak çok daha zordur; bunu meta veriden al.

**Medium yazısı fikri.** Başlık: "Modelim neden kırmızıyı mavi görüyordu? Kameradan modele renk hattındaki beş sessiz hata". Üç şekil: (1) Şekil 1'deki dönüşüm yolları, (2) NV12 adım hatasının görüntüsü, (3) Şekil 6'daki JPEG kalite-doğruluk eğrisi.

## Cevaplar

### Konu 1: Delikli kamera, iç ve dış parametreler

#### Önce hatırla

**Soru 1.** Değiştirmez. ‖*Qx*‖² = *x*ᵀ*Q*ᵀ*Qx* = *x*ᵀ*x* = ‖*x*‖². İki vektörün iç çarpımı da korunur: (*Qx*)ᵀ(*Qy*) = *x*ᵀ*y*. Bu derste dönme matrisi *R* böyle bir matristir. Bu yüzden kamera koordinatına geçişte uzunluklar ve açılar değişmez.

**Soru 2.** Sıfır uzayı (null space) 4 − 3 = 1 boyutludur. SVD *A* = *U*Σ*V*ᵀ yazılır. *V*'nin son sütunu (en küçük, burada sıfır olan tekil değere karşılık gelen sağ tekil vektör) çözümdür. Bu derste izdüşüm matrisi (camera matrix) *P*'nin sıfır uzayı kamera merkezini verecek.

**Soru 3.** det(*AB*) = det *A* det *B*. det(*A*ᵀ) = det *A*. det(−*A*) = (−1)³ det *A* = −det *A*, çünkü her satır −1 ile çarpılır ve satır başına bir −1 çarpanı çıkar. Bu üç kural, dönme matrisinin bir özdeğerinin 1 olduğunu ispatlarken kullanılacak.

#### Kendini sına

**Soru 1: b)** Doğru: *C* = −*R*ᵀ*t* = −(0, 0, 5). *t* = (0, 0, 5), dünya orijininin kameranın 5 m önünde olduğunu söyler; yani kamera orijinin 5 m gerisindedir. Kamera kendi koordinatında orijindedir, dünya koordinatında değil.

**Soru 2: c)** Doğru: *f* = (*W*/2)/tan(45°) = 960/1 = 960. 90° görüş alanında odak uzaklığı genişliğin yarısıdır.

**Soru 3: d)** Doğru: pay ve payda aynı *λ* ile çarpılır, bölüm değişmez. 12 elemandan biri ölçektir: 12 − 1 = 11 = 5 + 3 + 3. *R*'nin dikliği 6 koşul getirir; bu zaten "3" sayısının içindedir.

**Soru 4: a)** Doğru: tr *R* = 1 + 2 cos *θ* = 2 ⇒ cos *θ* = 0,5 ⇒ *θ* = 60°. Elle örnekte iz 0'dı ve açı 120° çıkmıştı.

**Soru 5: b)** Doğru: tan *φ* büyür, *v* küçülür; ufuk görüntünün üstüne doğru çıkar. Görüntü daha çok zemin gösterir. *φ* = 0'da (yatay bakış) ufuk ana noktadan geçer: `v = c_y`.

### Konu 2: Lens bozulması modelleri

#### Önce hatırla

**Soru 1.** *K*⁻¹ uygulanır: *x* = (*u* − *c*ₓ)/*f*ₓ = 400/800 = 0,5, `y = (v − c_y)/f_y = 200/800 = 0,25`. Işın kamera merkezinden (0,5; 0,25; 1) doğrultusunda gider; üzerindeki her nokta *λ* (0,5; 0,25; 1), *λ* > 0. Derinlik bilinmez. Bu derste bozulma tam bu (*x*, *y*) düzleminde tanımlanır.

**Soru 2.** Bir doğruya götürür (doğru kameradan geçmiyorsa). İzdüşüm homojen koordinatta doğrusaldır: *x̃* = *PX̃*. Doğru üzerindeki noktalar *X̃*₁ + *sX̃*₂ biçimindedir; görüntüleri *PX̃*₁ + *sPX̃*₂ olur. Bu, iki homojen noktanın doğrusal birleşimidir; görüntüde bir doğrudur. Bu derste "düz çizgi testi" bu özelliğe dayanır: görüntüde eğrilen her düz kenar, delikli modelden sapmanın kanıtıdır.

**Soru 3.** Normal denklemden *k* = (*D*ᵀ*D*)⁻¹*D*ᵀ*d*. *D*'nin sütunları neredeyse doğrusal bağımlıysa *D*ᵀ*D*'nin koşul sayısı büyür; küçük gürültü *k*'yı çok değiştirir. Bu derste Zhang'ın bozulma katsayısı kestirimi tam bu biçimdedir. *r*², *r*⁴, *r*⁶ sütunları birbirine çok benzediği için *k*₁, *k*₂, *k*₃ birbirinin yerine geçebilir; bölüm 5'te bunun izini göreceğiz.

#### Kendini sına

**Soru 1: c)** Doğru: (*k*₁, *k*₂, *p*₁, *p*₂, *k*₃). *k*₃ sonradan eklendiği için beşinci sıradadır. 8, 12 ve 14 elemanlı biçimler bu sıranın arkasına *k*₄..*k*₆, *s*₁..*s*₄, `τ_x, τ_y` ekler. Sırayı karıştırmak hata vermez; sessizce yanlış düzeltme verir.

**Soru 2: b)** Doğru: hata her adımda yaklaşık *L* ile çarpılır: *e*₅ ≈ *L*⁵*e*₀ = 0,00032·10 = 0,0032 piksel. Yineleme doğrusal hızla yakınsar; sonlu adımda tam çözüme ulaşmaz. *L* 0,5 olsaydı aynı 5 adım 0,31 piksel bırakırdı.

**Soru 3: d)** Doğru: ters eşlemede her çıktı pikseli (*u*′, *v*′) için ideal ışın bulunur, ileri model ile kaynakta nereye düştüğü hesaplanır ve oradan ara değerlenir. İleri model bir polinomdur; doğrudan hesaplanır. Ters bozma yalnız tek tek noktalar için (`undistortPoints`) gerekir.

**Soru 4: a)** Doğru: bozulma normalleştirilmiş koordinatta tanımlıdır; *x* = (*u* − *c*ₓ)/*f*ₓ oranı ölçeklemeden etkilenmez. *K* piksel birimindedir ve ölçek oranıyla çarpılır. (Kesin konuşursak piksel merkezi kuralına göre *c*ₓ'te yarım piksellik bir kayma olabilir; çoğu uygulamada ihmal edilir.)

**Soru 5: c)** Doğru: *c*³ ile çarpınca `x_d c^3 = ac^2 + k_1 a(a^2 + b^2)` çıkar; *a*, *b*, *c*, *P*'de doğrusaldır. Denklem *P*'de kübiktir ve *k*₁ ile çarpılır. Projektif dönüşüm doğruları korur, bozulma eğer; hiçbir matris eğriliği üretemez. Zhang önce bozulmasız çözer, sonra *k*'yı (diğerleri sabitken doğrusal olarak) kestirir, en sonda hepsini birlikte iyileştirir.

### Konu 3: Sensör ve ISP hattı

#### Önce hatırla

**Soru 1.** İzdüşüm *x* = *f*ₓ*X*/*Z* (Ders 0001). *Z* sabitken türev al: *ẋ* = *f*ₓ*Ẋ*/*Z* = 1000·13,89/10 = 1389 piksel/s. Bu sayıyı Bölüm 5'te kayan deklanşör eğimi için kullanacağız.

**Soru 2.** Harita yalnız *K*, bozulma katsayıları ve çıktı boyutuna bağlıdır. Bunlar kare kare değişmez. Harita bir kez hesaplanır; her karede yalnız `remap` çalışır. ISP hattının adımları da aynı mantıkla kurulur: sabit parametreler (kara seviye, CCM, gama tablosu) önceden hazırlanır, kareye yalnız uygulanır.

**Soru 3.** Var((1/*N*) Σᵢ *X*ᵢ) = (1/*N*²) Σᵢ Var(*X*ᵢ) = (1/*N*²)*Nσ*² = *σ*²/*N*. Bağımsızlık kovaryans terimlerini sıfırlar. Standart sapma √*N* kat küçülür. Bu derste gürültü azaltmanın temeli budur.

#### Kendini sına

**Soru 1: c)** Doğru: atış gürültüsünde Var = *N̄*ₑ, SNR = √(*N̄*ₑ) (Bölüm 2). √(400) = 20, √(1600) = 40. Işık 4 kat, SNR 2 kat. 80 doğrusal artış varsayar; 400 ve 1600 sinyalin kendisidir.

**Soru 2: a)** Doğru: iki harfli ad ikinci satırın ikinci-üçüncü pikselini anlatır. RGGB'de ikinci satır "G B G B"; ikinci ve üçüncü piksel "B G". Kodun 2. bölümünde `COLOR_BayerBG2BGR` = `COLOR_BayerRGGB2BGR` = 46 ve doğru sonuç [50, 100, 200]. `COLOR_BayerRG2BGR` R ile B'yi değiştirir.

**Soru 3: d)** Doğru: *τ* = 30/1080 ms = 27,8 µs. Eğim *vτ* = 2000·27,8×10⁻⁶ = 0,0556 piksel/satır. Toplam 0,0556·1079 ≈ 60 piksel, yani *vT* = 2000·0,03 (Bölüm 5). Tek satırdaki kayma yalnız 0,056 pikseldir; 2 ve 15 piksel *vT* çarpımından çok küçüktür. 30 piksel *T*'nin yarısını kullanır.

**Soru 4: b)** Doğru: kazanç `k_c = (L_G/L_c)(ρ̄_G/ρ̄_c)` (Bölüm 8). Çimende `ρ̄_G` büyüktür; R ve B kazançları gereğinden büyük çıkar. Kırmızı ve mavi artar: kare macentaya kayar. Kodda turuncu sahnenin maviye kayması aynı etkidir.

**Soru 5: c)** Doğru: katsayılar merkezde 2 − 1/9 = 17/9, sekiz komşuda −1/9. Σ *c*ᵢ² = 289/81 + 8/81 = 297/81 = 3,667 (Bölüm 13). Kod 3,668 ölçer. 4*σ*², bulanık terimi yok sayar ((1 + *a*)²); *σ*²/9 yalnız kutu filtresinin etkisidir.

### Konu 4: Renk uzayları ve video kare biçimleri

#### Önce hatırla

**Soru 1.** sRGB aktarım eğrisinin tersi: *c* > 0,04045 için `c_lin = ((c + 0,055)/1,055)^(2,4)`. *c* = 0,5 koy: `(0,555/1,055)^(2,4) = 0,526066^(2,4) ≈ 0,214`. Kamera, ışığı gama ile sıkıştırarak kodlar ([Ders 0003](0003-sensor-ve-isp-hatti.html), Bölüm 10). Bu derste XYZ ve Lab dönüşümü bu adımla başlar.

**Soru 2.** CCM 3×3 doğrusal bir karışımdır: çıktı kanalı, girdi kanallarının ağırlıklı toplamıdır. Işık doğrusal toplanır; iki ışığın toplamı, değerlerin toplamıdır. Gama kodlu değerde bu toplama kuralı bozulur. Bu dersteki RGB → XYZ matrisi de aynı nedenle doğrusal RGB ister.

**Soru 3.** Tekil değerlerin hiçbiri sıfır değilse matris tersinirdir (rütbe 3). Koşul sayısı *σ*ₘₐₓ/*σ*ₘᵢₙ büyükse ters, girdideki küçük hatayı büyütür. Bu derste RGB ↔ YCbCr ve RGB ↔ XYZ matrislerini ters çevireceğiz; ikisi de iyi koşulludur.

#### Kendini sına

**Soru 1: b)** Doğru: R = 255 en büyük, B = 0 en küçük, Δ = 255. *H* = 60·(128 − 0)/255 = 30,1°. OpenCV 8 bitte *H*/2 yazar: 15. "30" derece değeridir, 8 bit kodlamayı unutur. 120 yeşilin tonudur; burada en büyük kanal R'dir.

**Soru 2: c)** Doğru: NV12 4:2:0'dır: *B* = *WH*(1 + 2/4) = 1,5 *WH* = 1 382 400. İlk seçenek 4:4:4 (ya da BGR), ikincisi 4:2:2, sonuncusu yalnız Y düzlemidir.

**Soru 3: a)** Doğru: siyah *Y* = 16 olarak gelir ve 16/255 gri olarak gösterilir; beyaz 235/255 olur. Görüntü soluk görünür. Kırpma ters hatada olur (tam aralıklı veriyi sınırlı sanıp genişletmek). Kanal yer değiştirmesi BGR/RGB hatasıdır.

**Soru 4: d)** Doğru: Δ*E* algılanan farka yakındır. RGB uzaklığı algıyla uyuşmaz (kodda aynı 20 birim 8,45 ile 18,77 arası Δ*E* verdi). Ton açıklık ve doygunluk farkını görmez. XYZ algısal eşit değildir; üstelik `BGR2XYZ` gamayı açmaz.

**Soru 5: b)** Doğru: yalnız 4:2:0 alt örnekleme (sıkıştırma yok) PSNR'yi 40,25 dB'de sınırladı. Yüksek kalitede niceleme hatası küçülür ve geriye bu tavan kalır. Blok boyu ikisinde de 8×8'dir; Y niceleme tablosu aynıdır; 4:2:0'da renk kodlanır, yalnız çözünürlüğü düşüktür.

## Ders özeti

- Delikli kamera *x* = *fX*/*Z* verir; *P* = *K*[*R*|*t*] ölçeğe kadar tanımlıdır ve 11 serbestliklidir. Kamera merkezi *C* = −*R*ᵀ*t*'dir. Bir piksel yalnız ışını verir; derinlik için ek bilgi gerekir.
- Bozulma ideal normalleştirilmiş noktayı gözlenene götürür, sonra *K* uygulanır. Radyal terim *r*²'nin polinomudur; OpenCV sırası (*k*₁, *k*₂, *p*₁, *p*₂, *k*₃). Ters bozulmanın kapalı biçimi yoktur; harita bir kez kurulur, her karede yalnız remap çalışır.
- Atış gürültüsünde SNR = √*N*; ışık 4 katına çıkınca SNR 2 katına çıkar. Kara seviye çıkarılır, doğrusal değerde işlem yapılır, kodlu değerde yapılmaz. Kamera ayarları model girdisinin parçasıdır; ayar değişince doğrulama seti yeniden ölçülür.
- RGB→XYZ matrisi yalnız doğrusal RGB'ye uygulanır. OpenCV 8 bit HSV'de *H* ∈ [0, 180); NV12 ve I420 = BT.601 sınırlı aralıktır. Kanal sırasına (BGR/RGB) ve aralığa dikkat et.
- Her konudaki NumPy kodunu OpenCV çıktısıyla karşılaştır; farkı sayıyla yaz.

## Gezinme

- Önceki ders: yok
- Sonraki ders: Derin Öğrenme 4.2 — Filtreleme, frekans ve verimli uygulama (yakında)
- Aşama dizini: [Derin Öğrenme 4 — Görüntü işleme ve geometrik görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-4/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Szeliski — Computer Vision: Algorithms and Applications](https://szeliski.org/Book/) — Konu 1: (1. baskı taslağı, 3 Eylül 2010). §2.1.1 homojen koordinat ve ideal nokta, (2.2) (s. 32); §2.1.3 katı cisim dönüşümü (2.24), (2.25) (s. 40); §2.1.4 3B dönmeler: Euler açıları, eksen-açı, (2.29)-(2.35), Rodrigues (2.34) (s. 41-43); §2.1.5 3B'den 2B'ye izdüşüm: perspektif (2.50), (2.51) (s. 49), kamera iç parametreleri ve kalibrasyon matrisi (2.53)-(2.59), Şekil 2.8-2.9 (s. 50-52), odak uzaklığı ve görüş alanı (2.60), Şekil 2.10 (s. 53), kamera matrisi (2.63), (2.64) (s. 54). Konu 2: (1. baskı taslağı, 3 Eylül 2010). §2.1.6 Lens distortions (s. 58-60): denklem (2.77) normalleştirilmiş koordinat, (2.78) radyal polinom, (2.79) piksele geçiş (yazım: `x′_c` yerine `x̂_c`), Şekil 2.13 (fıçı, yastık, balıkgözü), dipnot 4 (ters yönlü yazım), eşit uzaklıklı balıkgözü (Xiong ve Turkowski 1997), *K*-dönme ayrışımı notu. §6.3.5 Radial distortion (s. 334-335): denklem (6.59), çekül doğrusu yöntemi, kalibrasyon hedefiyle bozulma. Alıştırma 6.10 (çekül doğrusu) ve 6.11 (hedefle bozulma). Konu 3: (1. baskı taslağı, 3 Eylül 2010). §2.2.3 optik (s. 73): temel radyometrik bağıntı (2.101) ve küçük sensörün gürültüsü; §2.3 dijital kamera (s. 73-79): Şekil 2.23 görüntü algılama hattı, deklanşör hızı, örnekleme aralığı, analog kazanç, sensör gürültüsü (atış, okuma, kuantalama; düşük ışıkta Poisson modeli), ADC çözünürlüğü, dipnot 10 (kayan deklanşör); §2.3.1 örnekleme ve örtüşme (s. 77-79); §2.3.2 renk (s. 80-89): Şekil 2.30 Bayer deseni (s. 86), renk dengesi ve 3×3 "color twist", gama (2.110)-(2.111) ve doğrusallaştırma gereği; §10.1.2 gürültü düzeyi kestirimi (s. 473); §10.2 yüksek dinamik aralık (s. 479-482): (10.3)-(10.5); §10.2.1 ton eşleme (s. 487); §10.3.1 renk demozaikleme (s. 502). Konu 4: (1. baskı taslağı, 3 Eylül 2010). §2.3.2 Renk: CIE RGB ve XYZ (2.103), kromatiklik (2.104) (s. 82-83); L\*a\*b\* (2.105)-(2.107) (s. 84); BT.709 ana renkleri (2.108) (s. 85); gama (2.110)-(2.111), Şekil 2.31 (s. 87); YIQ, YUV ve luma (2.112)-(2.114), Y'CbCr ve JPEG matrisi (2.115) (s. 89); HSV ve renk oranları (2.116) (s. 90). §2.3.3 Sıkıştırma: Y'CbCr, alt örnekleme, DCT, niceleme, hareket dengeleme, I/P/B kareleri, Şekil 2.33 (s. 90-92); MSE, RMS ve PSNR (2.117)-(2.119) (s. 92-93). Kitap sayfası = PDF sayfası − 22.

Kaynak 2: [OpenCV belgesi](https://docs.opencv.org/4.x/) — Konu 1: "Camera Calibration and 3D Reconstruction" (calib3d): `projectPoints`, `Rodrigues`; delikli kamera modeli ve *K* gösterimi. Bu derste OpenCV 5.1.0 ile denendi. Konu 3: imgproc, "Color conversions": Bayer → RGB dönüşümleri (`COLOR_Bayer*`, `_EA`, `_VNG`). Sabitlerin desene karşılığı belgede kafa karıştırıcıdır; bu derste OpenCV 5.1.0 ile sentetik desende denendi (kod 2. bölüm). Konu 4: imgproc, "Color conversions" sayfası: RGB ↔ XYZ, RGB ↔ YCrCb, RGB ↔ HSV (8 bit ton kodlaması), RGB ↔ CIE L\*a\*b\* (sabitler 0,008856, 7,787, 903,3; beyaz *X*ₙ = 0,950456, *Z*ₙ = 1,088754; 8 bit kodlama), YUV 4:2:0 (NV12, I420) ve Bayer dönüşümleri. `cvtColor` sabitlerinin listesi aynı modülün "Color Space Conversions" grubundadır. Bu dersteki sayılar OpenCV 5.1.0 ile ölçüldü.

Kaynak 3: [Zhang — A Flexible New Technique for Camera Calibration](https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/) — Konu 2: (MSR-TR-98-71). §3.3 Dealing with radial distortion: denklem (11)-(12) radyal model, (13) *k*'nın doğrusal en küçük kareler çözümü, (14) bütün parametrelerle en büyük olabilirlik; §3.4 önerilen kalibrasyon adımları.

Kaynak 4: [OpenCV belgesi — Camera Calibration and 3D Reconstruction](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) — Konu 2: : bozulma modeli ve `distCoeffs` sırası, `projectPoints`, `undistortPoints` (5.1.0 docstring: varsayılan tam 5 yineleme), `initUndistortRectifyMap`, `getOptimalNewCameraMatrix`. OpenCV 5.x'te bu fonksiyonlar aynı Python adlarıyla durur.

Kaynak 5: [OpenCV belgesi — Fisheye camera model](https://docs.opencv.org/4.x/db/d58/group__calib3d__fisheye.html) — Konu 2: : Kannala-Brandt formülü (`θ_d` polinomu, 4 katsayı), `fisheye.distortPoints`, `fisheye.undistortPoints`, `fisheye.initUndistortRectifyMap`.

Kaynak 6: [OpenCV belgesi — Geometric Image Transformations](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html) — Konu 2: : `remap`, harita türleri (`CV_32FC1`, `CV_16SC2`) ve `convertMaps`.

Kaynak 7:  — Konu 3: sRGB aktarım eğrisi: kaynak notundaki formül (eşik 0,0031308; 12,92; 1,055; 2,4). Sürekliliği ve tersi kodun 4. bölümünde doğrulandı.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
