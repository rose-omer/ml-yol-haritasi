# Derin Öğrenme 4.3 — Klasik öznitelikler, homografi ve kalibrasyon: SIFT, ORB, RANSAC, homografi ve Zhang kalibrasyonu

Derin Öğrenme Türkçe · Aşama 4 · Ders 4.3 · Okuma süresi: yaklaşık 380 dk

**Bu dersin sonunda:**

- Ölçek uzayının neden σ² ile normalleştirildiğini ispatlar, DoG'yi ısı denkleminden türetir, 26 komşuda uç değer ve Taylor ile alt piksel konum bulur, 128 boyutlu SIFT tanımlayıcısını NumPy ile kurar, oran testini ve FLANN'ı ölçerek seçersin.
- Hamming uzaklığının bir metrik olduğunu kanıtlar, BRIEF testini ve yoğunluk merkezi yönelimini türetir, ORB'yi NumPy ile OpenCV'ye birebir kurar, parametrelerin ms'ye etkisini ölçüp SIFT ile ORB arasında sayıyla karar verirsin.
- Tek aykırı değerin en küçük kareleri bozduğunu gösterir, RANSAC'ı doğru ve çember için yazar, yineleme sayısını türetir, eşiği χ² ile seçer, MSAC, LO-RANSAC, PROSAC, MAGSAC++ ve M-tahmincileri karşılaştırırsın.
- Homografinin yalnız düzlem sahne ve saf dönmede geçerli olduğunu türetir, normalleştirilmiş DLT'yi SVD ile çözer, RANSAC ile birleştirir, zemin homografisiyle pikselden metreye geçer, paralaksın yanıltısını sayıyla gösterirsin.
- Zhang yöntemini kapalı çözümden Levenberg-Marquardt iyileştirmesine kadar türetir, RMS yeniden projeksiyon hatasını yorumlar, sonucu düz çizgi ve bilinen uzunluk testiyle doğrularsın.
- Her konunun NumPy kodunu çalıştırır, çıktısını OpenCV sonucuyla karşılaştırırsın.

## Bu derste

- Konu 1: SIFT: ölçek uzayı ve tanımlayıcı
- Konu 2: ORB ve ikili tanımlayıcılar
- Konu 3: RANSAC ve sağlam kestirim
- Konu 4: Homografi, DLT ve düzlem tabanlı eşleme
- Konu 5: Kamera kalibrasyonu: Zhang yöntemi

## Konu 1: SIFT: ölçek uzayı ve tanımlayıcı

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0006).** Harris köşe dedektörü dönmeye değişmezdir. Görüntü yarıya küçülünce neden aynı köşeleri bulamaz?

**Soru 2 (Ders 0007).** Görüntü *σ*₁ = 1,6 ile bulanık. Toplam bulanıklığı *σ*₂ = 2,0159 yapmak için hangi *σ* ile bir kez daha süzersin?

**Soru 3 (Ders 0006).** Yapı tensörünün özdeğerleri *λ*₁ ≫ *λ*₂ ≈ 0 ise nokta nedir? Harris bu ayrımı özdeğer hesaplamadan nasıl yapar?

### Neden gerekli

İki görüntüde aynı sahne noktasını bulmak birçok işin ilk adımıdır: panorama birleştirme, nesne tanıma, kamera pozu, üç boyutlu yeniden kurma, görsel odometri. Bütün görüntüyü karşılaştırmak işe yaramaz: nesne kısmen örtülür, arka plan değişir, bakış açısı değişir. Bunun yerine görüntüden az sayıda, iyi seçilmiş küçük bölge çıkarılır. Bu bölgeye yerel öznitelik (local feature) denir. Her öznitelik iki parçadır: bir anahtar nokta (keypoint: konum, ölçek, yön) ve bir tanımlayıcı (descriptor: bölgenin görünüşünü özetleyen vektör).

İyi bir yerel öznitelik iki koşulu birlikte sağlar (LOWE §1; SZ §4.1):

- **Tekrarlanabilirlik (repeatability).** Aynı sahne noktası, dönmüş, ölçeklenmiş, ışığı değişmiş başka bir görüntüde de bulunur. Bu, dedektörün işidir. Ölçüt: ilk görüntüdeki noktaların kaçının ikinci görüntüde doğru konum ve ölçekte yeniden bulunduğu.
- **Ayırt edicilik (distinctiveness).** Tanımlayıcı, doğru eşi binlerce yanlış aday arasında en yakın komşu yapacak kadar özgündür. Bu, tanımlayıcının işidir. Ölçüt: en yakın komşunun doğru eş olma oranı.

İki koşul birbirine karşı çeker. Çok değişmez bir tanımlayıcı farklı bölgeleri de aynı gösterir. Çok ayırt edici bir tanımlayıcı küçük bozulmada bile değişir. Ek koşullar: yerellik (örtülmeye dayanıklılık), sayı (küçük nesnede bile en az 3 doğru eşleşme; LOWE §1) ve verim. SIFT (Scale Invariant Feature Transform, ölçeğe değişmez öznitelik dönüşümü; LOWE 2004) bu dengeyi kuran ilk yaygın yöntemdir. Bugün öğrenilmiş öznitelikler (SuperPoint, Aşama 4'ün ilerideki dersleri) de aynı iki ölçütle değerlendirilir.

Bu derste kamera karesi yerine OpenCV örnek görüntüsü kullanılır: `box.png` (nesne) ve `box_in_scene.png` (dağınık sahnede aynı nesne) iki kamera karesinin yerini tutar. Bilinen dönüşüm gereken yerde `graf1.png`'yi kendimiz döndürüp ölçekleriz; doğru eş o zaman kesin bilinir.

### Sezgi

Bir nesneyi yakından ve uzaktan çekersen aynı köşe birinde 10, ötekinde 40 piksel genişliğinde görünür. Dedektörün "bu yapının boyu kaç piksel" sorusunu da cevaplaması gerekir. Fikir şudur: görüntüyü giderek artan *σ* ile bulanıklaştır. Her bulanıklıkta bir "leke ölçer" uygula. Bir leke, ölçerin boyu lekenin boyuna eşit olduğunda en güçlü yanıtı verir. Konumda ve ölçekte birlikte en büyük yanıt, noktanın yerini ve boyunu birlikte verir. Görüntü iki kat büyürse yanıtın tepesi de iki kat büyük *σ*'ya kayar: ölçek, noktayla birlikte taşınır.

Leke ölçer Gauss'un Laplace'ıdır (LoG). Hesabı ucuz olsun diye LoG yerine komşu iki bulanıklığın farkı (DoG) kullanılır. Bulanık görüntüler zaten hesaplanmıştır; fark bir çıkarmadır. Hesap bir piramitte yapılır: her oktavda *σ* iki katına çıkar, sonra görüntü yarıya küçülür. Şekil 1 bir oktavı ve 26 komşu karşılaştırmasını gösterir.

![Bir oktavda altı Gauss katmanı, beş DoG katmanı ve 26 komşu karşılaştırması](gorsel/k1-sek-01.png)

*Şekil 1. Solda bir oktavın *s* + 3 = 6 Gauss katmanı ve *s* + 2 = 5 DoG katmanı. Uç değer yalnız iki komşusu olan D1, D2, D3'te aranır. L3'ün bulanıklığı 2*σ*₀'dır; her ikinci pikseli alınca sonraki oktavın tabanı olur. Sağda 26 komşu: aynı katmanda 8, üst ve alt katmanda 9'ar (alttaki 3×3 kat çizimde tek satırla kısaltıldı).*

Nokta bulunduktan sonra çevresinden bir tanımlayıcı çıkarılır. Pikselleri doğrudan karşılaştırmak kırılgandır: yarım piksellik kayma ya da biraz eğik bakış bütün değerleri değiştirir. SIFT bunun yerine gradyan yönlerinin histogramını kullanır. Bölge 4×4 hücreye bölünür. Her hücrede gradyanlar 8 yön kutusuna toplanır. Bir gradyan hücre içinde birkaç piksel kayarsa aynı kutuya düşmeye devam eder (LOWE §6.1). Bölge, baskın gradyan yönüne göre döndürülerek çıkarılır; bu dönmeye değişmezliği verir. Şekil 2 bu yapıyı gösterir.

![SIFT tanımlayıcısı: 16x16 örnek, 4x4 hücre, her hücrede 8 yönlü histogram](gorsel/k1-sek-02.png)

*Şekil 2. (a) Anahtar noktanın çevresinde, baskın yön *θ*'ya göre döndürülmüş 16×16 örnek. Her örnekte bir gradyan (mavi). Kesikli çember Gauss ağırlığıdır. (b) Her örnek, üç doğrusal ağırlıkla en yakın hücrelere ve yön kutularına paylaştırılır; 16 hücre × 8 yön = 128 sayı. Çizim temsilidir; ok boyları rastgele seçildi.*

Son adım eşlemedir. İki görüntünün tanımlayıcıları arasında en yakın komşu aranır. Yanlış eşleri ayıklamak için en yakın ile ikinci en yakın komşunun uzaklık oranına bakılır: doğru eşin yakınında rakip yoktur (Şekil 3).

![Oran testi: ayırt edici ve belirsiz sorgu](gorsel/k1-sek-03.png)

*Şekil 3. Tanımlayıcı uzayının iki boyutlu bir çizimi (gerçekte 128 boyut). Yeşil: doğru eş. Turuncu: ilgisiz tanımlayıcılar. Yanlış eşleşmede en yakın ve ikinci en yakın komşu benzer uzaklıktadır; oran 1'e yakındır (LOWE §7.1).*

### Matematik: adım adım

**Gösterim.** *I*(*x*, *y*) gri görüntüdür; değerler [0, 1] aralığında (LOWE'un eşikleri bu aralık içindir; OpenCV içeride 0-255 kullanır ve türevleri 1/255 ile çarpar). *x* sütun, *y* satır indisidir. *G*(*x*, *y*, σ) = 1/(2πσ²) · e−(*x*²+*y*²)/(2σ²) 2B Gauss'tur (LOWE §3; SZ (3.24)). *L*(*x*, *y*, *σ*) = *G*(·, ·, *σ*)\**I* ölçek uzayıdır. *D*(*x*, *y*, *σ*) = *L*(*x*, *y*, *kσ*) − *L*(*x*, *y*, *σ*) Gauss farkıdır (LOWE (1)). *s* oktav başına ara ölçek sayısıdır, `k = 2^(1/s)`. *σ*₀ = 1,6 her oktavın taban bulanıklığıdır. **x** = (*x*, *y*, *σ*)ᵀ örnek noktasından ofsettir. **H** DoG'nin 3×3 Hessian'ı, **H**₂ uzaydaki 2×2 Hessian'ıdır. *m* gradyan büyüklüğü, *θ* yönüdür. Tanımlayıcıda *d* = 4 hücre ve *n* = 8 yön kutusu vardır. Kod çıktısında ondalık ayırıcı noktadır; metinde virgüldür.

#### 1. Ölçek uzayı ve ölçek kovaryansı

Koenderink ve Lindeberg, makul varsayımlar altında tek ölçek uzayı çekirdeğinin Gauss olduğunu gösterdi (LOWE §3, s. 5). Varsayımlardan biri şudur: büyük ölçekte yeni yapı (yeni uç değer) doğmaz. Bu derste Gauss'u veri kabul ediyoruz ve ondan çıkan sonuçları türetiyoruz.

**İddia.** *I*′(**u**) = *I*(**u**/*c*) görüntünün *c* kat büyütülmüşü olsun (*c* > 0). O zaman *L*′(**u**, *cσ*) = *L*(**u**/*c*, *σ*).

![Türetme kartı: 1. Ölçek uzayı ve ölçek kovaryansı](gorsel/k1-tur-01.png)

*Türetme kartı: Ölçek uzayı ve ölçek kovaryansı (adımlar numaralı).*

**Türevler.** Zincir kuralıyla ∂²*L*′/∂*u*² (**u**, *cσ*) = *c*⁻²∂²*L*/∂*x*² (**u**/*c*, *σ*). Laplace için de aynı: ∇²*L*′ = *c*⁻²∇²*L*. Lindeberg'in *γ*-normalleştirilmiş yanıtı `σ^γ∇^2 L` olsun. *σ*′ = *cσ* koy:

![Formül: \sigma'^{\gamma}\,\nabla^2 L'(\mathbf{u}, \sigma') = c^{\gamma - 2}\,\sigma^\gamma\,\nabla^2 L(\mathbf{u}/c, \sigma).](gorsel/k1-form-01.png)

İki sonuç çıkar. (1) Sabit çarpan `c^(γ−2)` uç değerin yerini değiştirmez: bir görüntüde (**x**, *σ*)'daki uç değer, büyütülmüşte (*c***x**, *cσ*)'ya taşınır. (2) *γ* = 2 ise çarpan 1'dir: aynı yapı her boyda aynı yanıt değerini verir. Bu yüzden tek bir kontrast eşiği bütün ölçeklerde çalışır ve komşu ölçeklerin değerleri adil karşılaştırılır. LOWE (s. 6) bunu "gerçek ölçek değişmezliği için *σ*² normalleştirmesi gerekir" diye aktarır.

**Uç değerin varlığı: Gauss lekesi.** *I* = *G*(·, *s*₀) olsun (birim kütleli, boyu *s*₀ olan leke). Varyanslar toplanır (Ders 0007): *L* = *G*(·, *t*), *t*² = *σ*² + *s*₀². Merkezde LoG değeri (SZ (3.26)): ∇²*G*(0, *t*) = −2/*t*²·1/2*πt*² = −1/*πt*⁴. O hâlde

![Formül: f_\gamma(\sigma) = \big|\sigma^\gamma\nabla^2 L(0, \sigma)\big| = \frac{\sigma^\gamma}{\pi(\sigma^2 + s_0^2)^2}.](gorsel/k1-form-02.png)

![Türetme kartı: 1. Ölçek uzayı ve ölçek kovaryansı](gorsel/k1-tur-02.png)

*Türetme kartı: Ölçek uzayı ve ölçek kovaryansı (adımlar numaralı).*

#### 2. LoG ve DoG: ısı denklemi

**İddia** (LOWE s. 6): ∂*G*/∂*σ* = *σ*∇²*G*.

![Türetme kartı: 2. LoG ve DoG: ısı denklemi](gorsel/k1-tur-03.png)

*Türetme kartı: LoG ve DoG: ısı denklemi (adımlar numaralı).*

**DoG'ye geçiş.** *G*(*kσ*)'yı *σ* çevresinde Taylor'a aç: `G(kσ) = G(σ) + (k − 1)σ∂G/∂σ + (1/2)(k − 1)^2 σ^2 (∂^2 G/∂σ^2)|_ξ`. İlk terimi tut ve ısı denklemini koy:

![Formül: G(x, y, k\sigma) - G(x, y, \sigma) \approx (k-1)\,\sigma^2\,\nabla^2 G. \qquad \text{(LOWE s. 6)}](gorsel/k1-form-03.png)

- **Sonuç 1.** DoG, *σ*² normalleştirmesini kendiliğinden içerir. Ek çarpma gerekmez.
- **Sonuç 2.** (*k* − 1) bütün ölçeklerde aynı sabittir; uç değerin yerini değiştirmez (LOWE s. 7).
- **Hata.** Atılan terim (*k* − 1)² mertebesindedir; göreli hata (*k* − 1) ile büyür. Kod (*σ* = 1,6): *k* = 1,05'te 0,066; `k = 2^(1/3)`'te 0,343; *k* = 2'de 1,31 (Şekil 4, sağ). Biçim yine de benzerdir: `k = 2^(1/3)`'te iki çekirdeğin korelasyonu 0,982.
- **Daha iyi yaklaşık.** Farkı integral olarak yaz: `G(kσ) − G(σ) = ∫_σ^kσ t∇^2 G(t) dt`. *t* = *e*ᵘ koy (*dt* = *t* *du*): `= ∫_lnσ^(lnkσ) t^2∇^2 G(t) du`. Orta nokta kuralı *u*ₘ = ln(*σ*√*k*): ≈ ln *k*·*σ*ₘ²∇²*G*(*σ*ₘ), *σ*ₘ = *σ*√*k*. Kod: `k = 2^(1/3)`'te göreli hata 0,0140. Yorum: *σ* ile *kσ* arasındaki DoG, log-ölçekte ortadaki *σ*√*k*'da normalleştirilmiş LoG'dir. ln *k* = 0,231 ile *k* − 1 = 0,260 yakındır.

**DoG'de seçilen ölçek.** Aynı leke için *D*(0, *σ*) = (1/2*π*)(1/(*k*²*σ*² + *s*₀²) − (1/(*σ*² + *s*₀²))). Büyüklüğü (1/2*π*)((*k*² − 1)*σ*²)/((*k*²*σ*² + *s*₀²)(*σ*² + *s*₀²)). *u* = *σ*², *a* = *s*₀² koy; *g*(*u*) = *u*/((*k*²*u* + *a*)(*u* + *a*)). *g*′(*u*) = 0 ⇒ (*k*²*u* + *a*)(*u* + *a*) − *u*(*k*²(*u* + *a*) + (*k*²*u* + *a*)) = 0 ⇒ *a*² − *k*²*u*² = 0 ⇒ *u* = *a*/*k*. Sonuç: `σ* = s_0/√k`. Kod: 3,5635 (kuram 3,5636). Yani DoG'nin alt ölçeği *s*₀/√*k*'dır; log-ortası `σ*√k = s_0`. Bu, yukarıdaki orta nokta yorumuyla tutarlıdır. OpenCV anahtar noktanın ölçeğini alt Gauss'un *σ*'sıyla yazar (LOWE s. 9 tanımı); bildirilen *σ* lekenin *σ*'sından √*k* = 1,12 kat küçüktür (kod 7. bölüm).

![Gauss lekesinde normalleştirilmiş LoG, ham LoG ve DoG yanıtının sigma ile değişimi; DoG ile LoG yaklaşığının k ile göreli hatası](gorsel/k1-sek-04.png)

*Şekil 4. Sol: *s*₀ = 4 lekenin merkezinde yanıt. Normalleştirilmiş LoG *σ* = 4'te, DoG *σ* = 4/√*k* = 3,56'da tepe yapar (dikey çizgiler). Ham LoG tekdüze azalır; ölçek seçemez. Sağ: (*k* − 1)*σ*²∇²*G* yaklaşığının göreli L2 hatası *k* ile neredeyse doğrusal büyür.*

#### 3. Oktav, ara ölçekler ve artımlı *σ*

![Türetme kartı: 3. Oktav, ara ölçekler ve artımlı σ](gorsel/k1-tur-04.png)

*Türetme kartı: Oktav, ara ölçekler ve artımlı σ (adımlar numaralı).*

**Not: OpenCV'nin küçültmesi.** OpenCV yarıya küçültmeyi `INTER_NEAREST` ile `(w//2, h//2)` boyuna yapar. Kaynak indis ⌊*d*·*n*/⌊*n*/2⌋⌋'dir. Boy çiftse bu tam olarak her ikinci pikseldir. Boy tekse (223 satır) son satırlarda adım 2'den biraz büyük olur. NumPy sürümünde `[::2]` yazınca boy 112 olur, OpenCV'ninki 111'dir; kod bu kuralı birebir uygular.

#### 4. 26 komşuda uç değer

Her DoG örneği aynı katmandaki 8 komşusuyla ve alt ve üst katmandaki 9'ar komşusuyla karşılaştırılır. Hepsinden büyükse ya da hepsinden küçükse aday olur (LOWE §3.1, Şekil 2; SZ Şekil 4.11b). Çoğu örnek ilk birkaç karşılaştırmada elendiği için maliyet düşüktür. OpenCV iki ayrıntı ekler:

- **Ön eşik.** |*D*| > ⌊0,5·*T*/*s*·255⌋. *T* = 0,04 (`contrastThreshold`) için ⌊1,7⌋ = 1 gri düzey. Gürültüdeki küçük uç değerler baştan atılır.
- **Eşitlik.** Koşul *v* ≥ komşular (*v* > 0) ya da *v* ≤ komşular (*v* < 0). Düz tepede birden çok aday çıkabilir; iyileştirme onları aynı noktaya taşır.

Örneklemenin sınırı: iki uç değer keyfi yakın olabilir (LOWE §3.1'deki elips örneği). Hiçbir örnekleme sıklığı hepsini yakalamaz. Yakın uç değerler zaten kararsızdır; kaba örnekleme kararlı alt kümeyi bulur (LOWE §3.2).

#### 5. Taylor ile alt piksel konum ve ölçek

Aday, ızgaranın bir örneğidir. Gerçek tepe örnekler arasındadır. *D*'yi örnek noktası çevresinde ikinci mertebeye kadar aç (LOWE (2)):

![Formül: D(\mathbf{x}) \approx D + \nabla D^\top\mathbf{x} + \tfrac{1}{2}\mathbf{x}^\top\mathbf{H}\,\mathbf{x}, \qquad \nabla D = \frac{\partial D}{\partial\mathbf{x}},\ \ \mathbf{H} = \frac{\partial^2 D}{\partial\mathbf{x}^2}.](gorsel/k1-form-04.png)

![Türetme kartı: 5. Taylor ile alt piksel konum ve ölçek](gorsel/k1-tur-05.png)

*Türetme kartı: Taylor ile alt piksel konum ve ölçek (adımlar numaralı).*

#### 6. Düşük kontrastlı noktaların elenmesi

|*D*(**x̂**)| küçükse yanıt gürültüye duyarlıdır. LOWE |*D*(**x̂**)| < 0,03 olanları atar ([0, 1] aralığında; §4, s. 11). Örnek görüntüde 832 aday 729'a iner (LOWE Şekil 5c).

**OpenCV kuralı.** Koşul |*D*(**x̂**)|·*s* < *T* ise at. Varsayılan *T* = 0,04, yani etkin eşik 0,04/3 = 0,0133: LOWE'unkinden gevşek. Belge, LOWE'un 0,03'ü için *T* = 0,09 yazmayı önerir. Kod (`box.png`): *T* = 0,04 ile 604 nokta, *T* = 0,09 ile 372 nokta. OpenCV noktalarının en küçük yanıtı 0,01345 > 0,01333: eşik tutuyor. Yanıt alanı `KeyPoint.response` tam olarak |*D*(**x̂**)|'tir.

#### 7. Hessian oranı ile kenar yanıtının elenmesi

DoG kenar boyunca da güçlü yanıt verir. Kenar üstündeki noktanın kenar boyunca konumu belirsizdir; küçük gürültü onu kaydırır. Böyle bir tepede eğrilik kenara dik yönde büyük, kenar boyunca küçüktür. Asal eğrilikler uzaydaki 2×2 Hessian'ın özdeğerleriyle orantılıdır (LOWE (4)):

![Formül: \mathbf{H}_2 = \begin{bmatrix} D_{xx} & D_{xy} \\ D_{xy} & D_{yy} \end{bmatrix}.](gorsel/k1-form-05.png)

![Türetme kartı: 7. Hessian oranı ile kenar yanıtının elenmesi](gorsel/k1-tur-06.png)

*Türetme kartı: Hessian oranı ile kenar yanıtının elenmesi (adımlar numaralı).*

**Kaynak farkı.** SZ (4.13) eşiği "Tr(*H*)²/Det(*H*) > 10 ise at" diye yazar. LOWE'un kuralında 10, özdeğer oranı *r*'dir; tr²/det eşiği 12,1'dir. Bu derste LOWE ve OpenCV kuralı kullanılır: `tr*tr*r >= (r+1)^2*det` ise at.

**Ders 0006 ile ilişki.** Harris yapı tensörü *M*'nin (gradyanların ikinci momenti) özdeğer oranına bakar. SIFT ise DoG yüzeyinin eğriliğine, yani Hessian'a bakar. İkisi de aynı soruyu sorar: değişim tek yönde mi?

#### 8. Yönelim histogramı ve baskın yön

Her anahtar noktaya bir yön atanır; tanımlayıcı bu yöne göre çıkarılır (LOWE §5). Ölçeği en yakın Gauss katmanı *L* seçilir. Her örnekte (LOWE §5, s. 13):

![Formül: m = \sqrt{(L_{x+1,y} - L_{x-1,y})^2 + (L_{x,y+1} - L_{x,y-1})^2}, \qquad \theta = \operatorname{atan2}\big(L_{x,y+1} - L_{x,y-1},\ L_{x+1,y} - L_{x-1,y}\big).](gorsel/k1-form-06.png)

![Türetme kartı: 8. Yönelim histogramı ve baskın yön](gorsel/k1-tur-07.png)

*Türetme kartı: Yönelim histogramı ve baskın yön (adımlar numaralı).*

**OpenCV açı kuralı.** OpenCV `Δy = L_(y−1) − L_(y+1)` yazar: *y* ekseni yukarı pozitiftir. Sonra `KeyPoint.angle` = 360 − *θ* saklar. Tanımlayıcıda yine 360 − angle kullanır. Kendi kodunla OpenCV açısını karıştırırken bu iki dönüşümü unutma.

#### 9. Tanımlayıcı: 4×4×8 = 128

Konum, ölçek ve yön yerel bir koordinat sistemi kurar. Tanımlayıcı bu sistemde hesaplanır; bu yüzden üç dönüşüme değişmezdir (LOWE §6). Adımlar (LOWE §6.1; SZ s. 223 ve Şekil 4.18; kural ayrıntıları OpenCV'nin uygulamasından):

![Türetme kartı: 9. Tanımlayıcı: 4×4×8 = 128](gorsel/k1-tur-08.png)

*Türetme kartı: Tanımlayıcı: 4×4×8 = 128 (adımlar numaralı).*

**Işık değişmezliği.** *I*′ = *aI* + *b* (*a* > 0) olsun. Gradyan farkla hesaplanır: ∇*I*′ = *a*∇*I*; *b* yok olur. Yönler aynı kalır, büyüklükler *a* ile çarpılır. Vektör **v**′ = *a***v** olur. Birim normalleştirme: **v**′/‖**v**′‖ = *a***v**/(*a*‖**v**‖) = **v**/‖**v**‖. ∎ (LOWE s. 16; SZ s. 223.) Kod: *I* → 0,6*I* + 40 ile kosinüs benzerliği medyanı 1,0000, en küçüğü 0,9998; fark `uint8` yuvarlamasından gelir.

**Doğrusal olmayan ışık: 0,2 kırpma.** Kamera doygunluğu ya da farklı yönlü yüzeylerin farklı aydınlanması bazı gradyanların büyüklüğünü çok değiştirir; yönleri daha az değiştirir. Bu yüzden birim vektörün her bileşeni 0,2 ile sınırlanır, sonra yeniden birim uzunluğa getirilir (LOWE s. 16). Etki: büyük gradyanların ağırlığı azalır, yön dağılımı öne çıkar. 0,2 deneyle seçildi. Kırpılınca norm 1'in altına düşer; yeniden normalleştirmede bileşenler 0,2'yi aşabilir. Kod: OpenCV tanımlayıcısının en büyük bileşeni 216 = 0,422×512.

**OpenCV saklama biçimi.** Son vektör 512 ile çarpılır, tam sayıya yuvarlanır ve 255'e doyurulur. `float32` döner ama değerler tam sayıdır; normu yaklaşık 512'dir (kod: 510,60 ile 513,69 arası). Mutlak uzaklık eşiği kullanacaksan bu ölçeği hesaba kat.

#### 10. RootSIFT

SIFT tanımlayıcısı bir histogramdır. Öklid uzaklığı büyük kutulara aşırı ağırlık verir. RootSIFT bunu düzeltir: önce L1 normuyla olasılık dağılımına çevir, sonra bileşen bileşen karekök al:

![Formül: \mathbf{p} = \frac{\mathbf{v}}{\|\mathbf{v}\|_1}, \qquad \mathbf{r} = \sqrt{\mathbf{p}} \ \ (\text{bileşen bileşen}).](gorsel/k1-form-07.png)

![Türetme kartı: 10. RootSIFT](gorsel/k1-tur-09.png)

*Türetme kartı: RootSIFT (adımlar numaralı).*

Yöntemi Arandjelović ve Zisserman (2012) önerdi; bu dersin kaynak listesinde metni yok. Türetme yukarıdadır ve kodla sınanır. COLMAP (Schönberger ve Frahm 2016) bütün deneylerinde RootSIFT kullanır (§5, s. 7). Kod: bilinen dönüşümlü çiftte yalnız NN ile doğru eşleşme 938'den 961'e; oran < 0,8 ile 883/1016'dan 907/996'ya çıktı. `box` çiftinde 79/94'ten 83/94'e.

#### 11. En yakın komşu, oran testi ve karşılıklı denetim

**En yakın komşu.** Her tanımlayıcı için öteki görüntüde Öklid uzaklığı en küçük olan aranır (LOWE §7.1). Sabit uzaklık eşiği iyi çalışmaz: bazı tanımlayıcılar ötekilerden çok daha ayırt edicidir; uzayın her bölgesinde uygun eşik farklıdır (LOWE s. 19; SZ s. 229-230, Şekil 4.24).

**Oran testi.** *d*₁ en yakın, *d*₂ ikinci en yakın komşunun uzaklığı olsun. Eşleşme *d*₁/*d*₂ < *τ* ise kabul edilir (SZ (4.18), en yakın komşu uzaklık oranı, NNDR). Gerekçe (LOWE s. 20):

- Doğru eş, en yakın yanlış adaydan belirgin biçimde yakın olmalıdır. İkinci komşu, o bölgedeki yanlış eşlerin yoğunluğunu kestirir.
- Yanlış eşleşmede *d*₁ ve *d*₂ ikisi de ilgisiz tanımlayıcılara uzaklıktır. Yüksek boyutta ilgisiz noktalara uzaklıklar birbirine yakın değerlerde toplanır; oran 1'e yaklaşır.
- İkinci komşu, aynı nesnenin başka bir kopyasından değil, gerçekten başka bir şeyden gelmelidir (LOWE s. 20). Aynı konumda iki yönlü noktalar bu kuralı bozabilir (Hata 6).

LOWE *τ* = 0,8 ile yanlış eşleşmelerin %90'ının elendiğini, doğruların %5'inden azının kaybolduğunu bildirir (Şekil 11). Kodda bilinen dönüşümle: *τ* = 0,8 doğruların %94,1'ini tutar, yanlışların %92,3'ünü eler (Şekil 7). Sayılar makaleye yakın; doğru kaybı %5,9, LOWE'un %5 sınırının biraz üstünde.

**Karşılıklı denetim (mutual check).** *a* → *b* eşleşmesi, *b*'nin en yakın komşusu da *a* ise kabul edilir. Klasik hatta oran testinin yanında kullanılır (SG §2, s. 2). Tek başına zayıftır: `box` çiftinde NN'nin doğruluğu 0,154'ten 0,338'e çıkar; oran testi 0,840 verir. İkisi birlikte 0,905.

#### 12. FLANN ile yaklaşık en yakın komşu

![Türetme kartı: 12. FLANN ile yaklaşık en yakın komşu](gorsel/k1-tur-10.png)

*Türetme kartı: FLANN ile yaklaşık en yakın komşu (adımlar numaralı).*

### Elle örnek

Sayılar küçük. Her ara sonuç yazılı. Kodun 3. bölümü aynı sayıları yazar. *D* birimi 10⁻³'tür (yani 50, 0,050 demektir).

#### Adım 1: artımlı *σ*

Taban: girdi 0,5, büyütülmüş 1,0. Ek *σ* = √(1,6² − 1²) = √(1,56) = 1,2490. Katman 1: `σ_1 = 1,6·2^(1/3) = 1,6·1,2599 = 2,0159`. Ek √(2,0159² − 1,6²) = √(1,5038) = 1,2263. Kısa yol: *σ*₀√(*k*² − 1) = 1,6·√(0,5874) = 1,6·0,7664 = 1,2263. Kod: `[1.6 1.2263 1.545 1.9466 2.4525 3.09]` (ilk sayı tabanın toplam *σ*'sı).

#### Adım 2: 3×3×3 küp ve 26 komşu

Küpü bilinen bir kuadratikten üretiyoruz; böylece doğru cevap belli: *D*(**x**) = 50 + **g**ᵀ**x** + (1/2)**x**ᵀ**Ax**, **g** = (12,5; −7,5; 2), ***A*** = `[[−40, 10, 0], [10, −20, 0], [0, 0, −20]]`, **x** = (*x*, *y*, *s*). Orta katman (*s* = 0; satırlar *y* = −1, 0, 1; sütunlar *x* = −1, 0, 1):

![Tablo](gorsel/k1-tab-01.png)

Bir değeri denetle: *D*(1, 0, 0) = 50 + 12,5 + (1/2)(−40) = 42,5. *D*(−1, 1, 0) = 50 − 12,5 − 7,5 + (1/2)(−40 − 20 − 2·10) = 30 − 40 = −10. Alt katmanın merkezi *D*(0, 0, −1) = 50 − 2 − 10 = 38; üstün merkezi *D*(0, 0, 1) = 50 + 2 − 10 = 42. 26 komşunun en büyüğü 47,5 < 50: aday en büyüktür.

#### Adım 3: gradyan ve Hessian

- *D*ₓ = (42,5 − 17,5)/2 = 12,5; `D_y = (32,5 − 47,5)/2 = −7,5`; *D*ₛ = (42 − 38)/2 = 2.
- *D*ₓₓ = 42,5 + 17,5 − 100 = −40; `D_yy = 32,5 + 47,5 − 100 = −20`; *D*ₛₛ = 42 + 38 − 100 = −20.
- `D_xy = (D(1, 1) − D(−1, 1) − D(1, −1) + D(−1, −1))/4 = (35 + 10 − 30 + 25)/4 = 10`.
- *D*ₓₛ: üst katmanda *D*(±1, 0) = 34,5 ve 9,5; altta 30,5 ve 5,5. (34,5 − 9,5 − 30,5 + 5,5)/4 = 0. `D_ys` da 0.

Farklar **g** ve **A**'yı tam verir (Bölüm 5, adım 4: kuadratikte hata yok).

#### Adım 4: alt piksel ofset ve kontrast

**Hx̂** = −∇*D*. *s* ekseni ayrık: −20*ξ̂* = −2 ⇒ *ξ̂* = 0,1. *x*, *y* bloğu: `[[−40, 10], [10, −20]]`−1 = (1/700)·`[[−20, −10], [−10, −40]]` (det = 800 − 100 = 700). Sağ taraf (−12,5; 7,5). *x̂* = ((−20)(−12,5) + (−10)(7,5))/700 = (250 − 75)/700 = 0,25. *ŷ* = ((−10)(−12,5) + (−40)(7,5))/700 = (125 − 300)/700 = −0,25.

Bütün bileşenler 0,5'ten küçük: taşıma yok. *D*(**x̂**) = 50 + (1/2)(12,5·0,25 + (−7,5)(−0,25) + 2·0,1) = 50 + (1/2)(3,125 + 1,875 + 0,2) = 52,6, yani 0,0526. LOWE eşiği 0,03: geçer. OpenCV: 0,0526·3 = 0,158 ≥ 0,04: geçer. Ölçek (katman *i* = 1, oktav 0): `σ = 1,6·2^(1,1/3) = 1,6·1,2894 = 2,0630`.

#### Adım 5: kenar testi

tr = −40 − 20 = −60, det = 800 − 100 = 700 > 0. tr²/det = 3600/700 = 5,1429 < 12,1: geçer. Özdeğerler −30 ± √(100 + 100) = −44,14 ve −15,86; oran 2,78; (3,78)²/2,78 = 5,14: aynı sayı. İkinci örnek: **H**₂ = diag(−40, −2), oran 20. tr²/det = 42²/80 = 22,05 > 12,1: kenar, atılır.

#### Adım 6: baskın yön

Tepe kutu 5 (merkezi 50°; 45°-55°), komşular *h*ₗ = 6, `h_c = 10`, *h*ᵣ = 8. *t*\* = 1/2·(6 − 8)/(6 − 20 + 8) = 1/2·(−2)/(−6) = 0,1667. Açı (5 + 0,1667)·10 = 51,67°. OpenCV bunu `angle = 360 - 51.67 = 308.33` diye saklar.

#### Adım 7: üç doğrusal ağırlık

Bir örnek `r_b = 1,3`, `c_b = 2,6`, *o* = 4,25 noktasına düşsün; katkısı 1. *r*₀ = 1, *δ*ᵣ = 0,3; `c_0 = 2, δ_c = 0,6`; *o*₀ = 4, *δ*ₒ = 0,25. Ağırlıklar:

![Tablo](gorsel/k1-tab-02.png)

Toplam 1,000. En büyük pay en yakın kutuya (1, 3, 4) gider.

#### Adım 8: kırpma, oran testi, RootSIFT

- **Kırpma.** 4 boyutlu oyuncak vektör **v** = (0,9; 0,3; 0,3; 0,1), normu √(0,81 + 0,09 + 0,09 + 0,01) = 1. Kırp: (0,2; 0,2; 0,2; 0,1), norm √(0,13) = 0,3606. Yeniden normalleştir: (0,5547; 0,5547; 0,5547; 0,2774). Tek baskın gradyanın payı 0,9'dan 0,55'e indi; bileşenler 0,2'yi aştı.
- **Oran testi.** *d*₁ = 0,30, *d*₂ = 0,45: oran 0,667 < 0,8, kabul. *d*₁ = 0,40, *d*₂ = 0,44: oran 0,909, red.
- **RootSIFT.** **p**ₐ = (0,5; 0,3; 0,2), `p_b = (0,2; 0,3; 0,5)`. BC = √(0,1) + 0,3 + √(0,1) = 0,3162 + 0,3 + 0,3162 = 0,9325. `‖√(p_a) − √(p_b)‖^2 = 2 − 2·0,9325 = 0,1351`. Doğrudan: (0,7071 − 0,4472)²·2 + 0 = 0,0675·2 = 0,1351.

### Kod: NumPy SIFT ve OpenCV ile eşleme

Dosya: `asama-4/kod/0009_sift.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0009_sift.py`. Yaklaşık 10 saniye. Tohum sabit (`default_rng(0)`, `cv2.setRNGSeed(0)`); süreler dışındaki bütün sayılar her çalıştırmada aynıdır (iki çalıştırmanın çıktısı karşılaştırıldı). Ortam: Python 3.12, NumPy 2.5.5, OpenCV contrib 5.1.0, yalnız CPU; OpenCV iş parçacığı sayısı 4'e sabitlendi. Girdi: `asama-4/veri/opencv/` altındaki `box.png`, `box_in_scene.png`, `graf1.png` ve veritabanı için on örnek görüntü. Dosya yoksa kod indirme adresini yazar.

**Ölçüm koşulu.** Süreler `olc()` ile alınır: bir ısınma, 5-7 tekrar, medyan. Makinede başka işler çalışıyordu; aynı süre iki çalıştırma arasında 2,5 kata kadar oynadı (BF: 126 ile 305 ms). Süreleri yalnız sıralama için kullan.

**Yardımcı fonksiyonlar.**

- `gauss2`, `log2b`: sürekli *G* ve ∇²*G* (SZ (3.26)). 1. ve 2. bölümde ince ızgarada örneklenir.
- `gauss_cekirdek(sigma)`: `cv2.getGaussianKernel` kuralı; float görüntüde boy round(8*σ* + 1) tek sayıya yuvarlanır; toplam 1.
- `yansit_dolgu`: `BORDER_REFLECT_101` indisi; küçük oktavlarda dolgu boydan büyük olabilir, bu yüzden periyodik yansıma (2(*n* − 1) periyot) kullanılır.
- `gauss_bulanik`: ayrılabilir süzgeç; kaydırılmış dilimlerin ağırlıklı toplamı (Ders 0005).
- `iki_kat_dogrusal`: `cv2.resize` `INTER_LINEAR` kuralı: kaynak koordinat (*d* + 0,5)/2 − 0,5, kenarda kenetleme. `yari_en_yakin`: OpenCV'nin `INTER_NEAREST` küçültmesi (Bölüm 3 notu).
- `piramit`: Bölüm 3'ün bütün adımları; Gauss ve DoG katman listeleri döner.
- `uc_degerler`: 27 kaydırılmış görünümün en büyüğü ve en küçüğü; ön eşik ve 5 piksel kenar payı (Bölüm 4).
- `turevler`, `iyilestir`: Bölüm 5-7. Elenme nedeni sayılır: yakınsamadı, dışarı, kontrast, det ≤ 0, kenar.
- `yon_histogrami`, `baskin_yonler`: Bölüm 8; *y* yukarı kuralı ve 360 − *θ*.
- `tanimlayici`: Bölüm 9; `np.add.at` ile 8 kutuya üç doğrusal dağıtım; (*d* + 2)×(*d* + 2)×(*n* + 2) dizi kenar taşmalarını tutar; yön ekseni sonra katlanır.
- `rootsift`: Bölüm 10. `dogru_mu`: referans homografiye göre 5 piksel ölçütü.

**Bölümler ve doğrulamalar.**

1. Isı denklemi (fark < 10⁻⁹); DoG ile LoG'nin göreli hatası dört *k* için.
2. Leke ölçeği: normalleştirilmiş LoG tepesi = *s*₀; DoG tepesi = *s*₀/√*k* (kuramla 4 basamak).
3. Elle örneğin bütün sayıları.
4. NumPy piramidi ile `cv2.resize` + `cv2.GaussianBlur` piramidi (eşik: en büyük fark 10⁻² gri düzey).
5. NumPy dedektörü ile `cv2.SIFT_create().detect` (eşik: noktaların %95'i konum ve boyda 0,01 piksel, açıda 1° içinde eşleşmeli).
6. NumPy tanımlayıcısı ile OpenCV tanımlayıcısı aynı noktalarda (eşik: kosinüs benzerliği medyanı > 0,99); norm, kırpma ve ışık değişmezliği.
7. Sentetik Gauss lekesinde bildirilen boyut ve kuram.
8. Ölçek değişiminde tekrarlanabilirlik (LOWE ölçütü: konum *σ* içinde, ölçek √2 kat içinde).
9. `box` → `box_in_scene`: NN, karşılıklı denetim, oran testi, FLANN; veritabanında BF ve FLANN süresi ve doğruluğu.
10. Bilinen dönüşüm: oran testinin doğru ve yanlış eşleşme dağılımı; RootSIFT.
11. Tuzaklar: `float32` girdi, `crossCheck` ile `knnMatch`, `NORM_L2SQR`.

```
"""Ders 0009 — SIFT: ölçek uzayı ve tanımlayıcı.

Bölümler:
  1. LoG ve DoG: ısı denklemi dG/dsigma = sigma * Laplace(G); DoG ~ (k-1) sigma^2 Laplace(G)
  2. Ölçek seçimi: Gauss lekesinde sigma^2-normalleştirilmiş LoG ve DoG yanıtının tepesi
  3. Elle örnek: 3x3x3 küp, Taylor ile alt piksel, kontrast, kenar, parabol, üç doğrusal, kırpma, oran, RootSIFT
  4. NumPy ile DoG piramidi (OpenCV kuralları) ve cv2 ile karşılaştırma
  5. NumPy ile uç değer arama, iyileştirme, eleme ve yönelim; cv2.SIFT anahtar noktalarıyla karşılaştırma
  6. NumPy ile 128 boyutlu tanımlayıcı; cv2.SIFT tanımlayıcısıyla karşılaştırma
  7. Lekenin ölçeği: sentetik Gauss lekesinde bulunan boyut ve kuram
  8. Tekrarlanabilirlik: ölçek değişiminde SIFT anahtar noktaları
  9. İki karede eşleme: box.png ve box_in_scene.png; oran testi, karşılıklı denetim, FLANN
 10. Bilinen dönüşüm (sentetik): oran testinin dağılımı ve RootSIFT
 11. Tuzaklar: float girdi, crossCheck ile knnMatch, NORM_L2SQR ile oran eşiği
Kamera yok: OpenCV örnek görüntüleri (asama-4/veri/opencv/) ve sentetik veri. Yalnız CPU. Tohum sabit.
"""
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

KOK = Path(__file__).resolve().parent
VERI = KOK.parent / "veri" / "opencv"
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)
cv2.setRNGSeed(0)
cv2.setNumThreads(4)                       # süre ölçümleri için sabit iş parçacığı sayısı
T_BASLA = time.perf_counter()

# OpenCV SIFT sabitleri (varsayılan değerler; bu derste aynı adlarla kullanılır)
S = 3                 # oktav başına ara ölçek (nOctaveLayers)
SIGMA0 = 1.6          # her oktavın taban bulanıklığı
SIGMA_GIRDI = 0.5     # girdinin varsayılan bulanıklığı
KONTRAST = 0.04       # contrastThreshold (S'ye bölünerek uygulanır)
R_KENAR = 10.0        # edgeThreshold
KENAR_PAY = 5         # SIFT_IMG_BORDER
MAKS_ADIM = 5         # SIFT_MAX_INTERP_STEPS
ORI_KUTU = 36
ORI_SIG = 1.5
ORI_YARICAP = 3 * ORI_SIG
ORI_TEPE = 0.8
D_HUCRE = 4           # 4x4 hücre
N_YON = 8             # 8 yön kutusu
HUCRE_CARPAN = 3.0    # hücre genişliği = 3 * sigma
KIRPMA = 0.2
TAMSAYI_CARPAN = 512.0


def oku_gri(ad):
    """Örnek görüntüyü gri uint8 oku; yoksa indirme adresini yazdır."""
    yol = VERI / ad
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{ad}")
    return cv2.imread(str(yol), cv2.IMREAD_GRAYSCALE)


def baslik(s):
    print(f"\n=== {s} ===")


# ---------------------------------------------------------------- sürekli çekirdekler
def gauss2(x, y, s):
    return np.exp(-(x**2 + y**2) / (2 * s**2)) / (2 * np.pi * s**2)


def log2b(x, y, s):
    """Laplace(G) = ((x^2+y^2)/s^4 - 2/s^2) G   (SZ (3.26))."""
    return ((x**2 + y**2) / s**4 - 2 / s**2) * gauss2(x, y, s)


# ================================================================ 1. LoG ve DoG
baslik("1. Isı denklemi ve DoG ~ (k-1) sigma^2 LoG")
ax_ = np.arange(-15, 15.01, 0.05)
X, Y = np.meshgrid(ax_, ax_)
s = SIGMA0
h = 1e-4
dG_ds = (gauss2(X, Y, s + h) - gauss2(X, Y, s - h)) / (2 * h)       # merkezi fark
sag = s * log2b(X, Y, s)
print(f"sigma={s}: max|dG/dsigma - sigma*LoG| = {np.abs(dG_ds - sag).max():.2e}  "
      f"(max|dG/dsigma| = {np.abs(dG_ds).max():.4f})")
for k in [1.05, 2 ** (1 / 3), 2 ** 0.5, 2.0]:
    dog = gauss2(X, Y, k * s) - gauss2(X, Y, s)
    yak = (k - 1) * s**2 * log2b(X, Y, s)
    goreli = np.linalg.norm(dog - yak) / np.linalg.norm(dog)
    kor = np.sum(dog * yak) / (np.linalg.norm(dog) * np.linalg.norm(yak))
    # log-ölçekte orta nokta: u = ln t, G(k s) - G(s) = int t^2 LoG_t du ~ ln(k) * sm^2 * LoG_sm
    sm = s * np.sqrt(k)
    yak2 = np.log(k) * sm**2 * log2b(X, Y, sm)
    goreli2 = np.linalg.norm(dog - yak2) / np.linalg.norm(dog)
    print(f"k={k:.4f}: göreli hata {goreli:.4f}, korelasyon {kor:.5f}; "
          f"sigma*sqrt(k)'da LoG ile göreli hata {goreli2:.4f}")

# ================================================================ 2. Ölçek seçimi
baslik("2. Ölçek seçimi: Gauss lekesi (s0 = 4)")
s0 = 4.0
sig = np.linspace(0.5, 12, 23001)
st2 = sig**2 + s0**2                                   # G_sigma * G_s0 = G_sqrt(sigma^2+s0^2)
log_merkez = -2 / st2 / (2 * np.pi * st2)              # Laplace(G_st)(0) = -2/st^2 * 1/(2 pi st^2)
norm_yanit = np.abs(sig**2 * log_merkez)
ham_yanit = np.abs(log_merkez)
print(f"sigma^2-normalleştirilmiş |yanıt| tepesi sigma = {sig[np.argmax(norm_yanit)]:.4f} (kuram s0 = {s0})")
print(f"normalleştirilmemiş |yanıt|: sigma=0.5'te {ham_yanit[0]:.5f}, 12'de {ham_yanit[-1]:.6f}; "
      f"tekdüze azalan mı? {bool(np.all(np.diff(ham_yanit) < 0))}")
k = 2 ** (1 / S)
dog_yanit = np.abs(1 / (2 * np.pi * (k**2 * sig**2 + s0**2)) - 1 / (2 * np.pi * (sig**2 + s0**2)))
print(f"DoG (k=2^(1/3)) |yanıt| tepesi sigma = {sig[np.argmax(dog_yanit)]:.4f} "
      f"(kuram s0/sqrt(k) = {s0 / np.sqrt(k):.4f}); tepe/(k-1) = {dog_yanit.max() / (k - 1):.5f}, "
      f"normalleştirilmiş LoG tepesi = {norm_yanit.max():.5f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(sig, norm_yanit / norm_yanit.max(), label=r"$|\sigma^2\nabla^2 G|$ (normalleştirilmiş)")
ax[0].plot(sig, ham_yanit / ham_yanit.max(), "--", label=r"$|\nabla^2 G|$ (ham)")
ax[0].plot(sig, dog_yanit / dog_yanit.max(), ":", label="|DoG|, k = 2^(1/3)")
ax[0].axvline(s0, color="gray", lw=0.8)
ax[0].axvline(s0 / np.sqrt(k), color="gray", lw=0.8, ls=":")
ax[0].set_xlabel("σ (piksel)"); ax[0].set_ylabel("yanıt / en büyük")
ax[0].set_title("Lekenin merkezinde yanıt (s0 = 4)"); ax[0].legend(fontsize=8)
kk = [1.05, 1.1, 1.2, 2 ** (1 / 3), 1.3, 2 ** 0.5, 1.6, 1.8, 2.0]
hata = []
for kv in kk:
    dog = gauss2(X, Y, kv * s) - gauss2(X, Y, s)
    yak = (kv - 1) * s**2 * log2b(X, Y, s)
    hata.append(np.linalg.norm(dog - yak) / np.linalg.norm(dog))
ax[1].plot(kk, hata, "o-")
ax[1].set_xlabel("k"); ax[1].set_ylabel("göreli L2 hata")
ax[1].set_title(r"DoG ile $(k-1)\sigma^2\nabla^2G$ farkı (σ = 1,6)")
ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(CIKTI / "0009_olcek_secimi.png", dpi=110); plt.close(fig)

# ================================================================ 3. Elle örnek
baslik("3. Elle örnek (D birimi: 1e-3)")
D0 = 50.0
g = np.array([12.5, -7.5, 2.0])
A = np.array([[-40.0, 10.0, 0.0], [10.0, -20.0, 0.0], [0.0, 0.0, -20.0]])
kup = np.zeros((3, 3, 3))                               # kup[s, y, x], ofset -1..1
for si in range(3):
    for yi in range(3):
        for xi in range(3):
            v = np.array([xi - 1, yi - 1, si - 1], float)   # (x, y, s)
            kup[si, yi, xi] = D0 + g @ v + 0.5 * v @ A @ v
print("orta katman (s=0) satırlar y=-1,0,1:\n", kup[1])
print("alt katman (s=-1):\n", kup[0]); print("üst katman (s=+1):\n", kup[2])
komsu = np.delete(kup.ravel(), 13)
print(f"merkez {kup[1, 1, 1]:.1f}; 26 komşunun en büyüğü {komsu.max():.2f} -> en büyük mü? {kup[1, 1, 1] > komsu.max()}")
c = kup[1, 1, 1]
dD = np.array([(kup[1, 1, 2] - kup[1, 1, 0]) / 2, (kup[1, 2, 1] - kup[1, 0, 1]) / 2, (kup[2, 1, 1] - kup[0, 1, 1]) / 2])
dxx = kup[1, 1, 2] + kup[1, 1, 0] - 2 * c
dyy = kup[1, 2, 1] + kup[1, 0, 1] - 2 * c
dss = kup[2, 1, 1] + kup[0, 1, 1] - 2 * c
dxy = (kup[1, 2, 2] - kup[1, 2, 0] - kup[1, 0, 2] + kup[1, 0, 0]) / 4
dxs = (kup[2, 1, 2] - kup[2, 1, 0] - kup[0, 1, 2] + kup[0, 1, 0]) / 4
dys = (kup[2, 2, 1] - kup[2, 0, 1] - kup[0, 2, 1] + kup[0, 0, 1]) / 4
H = np.array([[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]])
print("gradyan (fark):", dD, " Hessian (fark):\n", H)
xhat = -np.linalg.solve(H, dD)
Dhat = c + 0.5 * dD @ xhat
print(f"x_hat = {xhat};  D(x_hat) = {Dhat:.4f} (1e-3) = {Dhat * 1e-3:.4f}; |D| >= 0.03? {abs(Dhat * 1e-3) >= 0.03}")
tr, det = dxx + dyy, dxx * dyy - dxy**2
print(f"kenar: tr = {tr}, det = {det}, tr^2/det = {tr**2 / det:.4f}, eşik (r+1)^2/r = {(R_KENAR + 1)**2 / R_KENAR:.1f} -> geçer mi? {det > 0 and tr**2 / det < (R_KENAR + 1)**2 / R_KENAR}")
H2 = np.array([[-40.0, 0.0], [0.0, -2.0]])
tr2, det2 = np.trace(H2), np.linalg.det(H2)
print(f"kenar örneği diag(-40,-2): tr^2/det = {tr2**2 / det2:.4f} -> geçer mi? {tr2**2 / det2 < 12.1}")
hl, hc, hr = 6.0, 10.0, 8.0
off = 0.5 * (hl - hr) / (hl - 2 * hc + hr)
print(f"parabol: kutu 5, komşular (6, 10, 8): ofset {off:.4f}, açı {(5 + off) * 10:.2f} derece")
rb, cb, ob = 1.3, 2.6, 4.25
r0, c0, o0 = int(np.floor(rb)), int(np.floor(cb)), int(np.floor(ob))
fr, fc, fo = rb - r0, cb - c0, ob - o0
w = {}
for dr in (0, 1):
    for dc in (0, 1):
        for do in (0, 1):
            w[(r0 + dr, c0 + dc, o0 + do)] = (fr if dr else 1 - fr) * (fc if dc else 1 - fc) * (fo if do else 1 - fo)
print("üç doğrusal ağırlıklar:", {k_: round(v_, 4) for k_, v_ in w.items()}, " toplam", round(sum(w.values()), 6))
v = np.array([0.9, 0.3, 0.3, 0.1])
v = v / np.linalg.norm(v)
vk = np.minimum(v, KIRPMA)
print(f"kırpma: v = {v}, kırpılmış = {vk}, norm {np.linalg.norm(vk):.4f}, yeniden normalleştirilmiş = {vk / np.linalg.norm(vk)}")
for d1, d2 in [(0.30, 0.45), (0.40, 0.44)]:
    print(f"oran testi: d1={d1}, d2={d2}, oran {d1 / d2:.4f} -> 0.8 ile kabul? {d1 / d2 < 0.8}")
a = np.array([0.5, 0.3, 0.2]); b = np.array([0.2, 0.3, 0.5])
e2 = np.sum((np.sqrt(a) - np.sqrt(b)) ** 2)
print(f"RootSIFT: ||sqrt(a)-sqrt(b)||^2 = {e2:.4f}; 2 - 2*sum(sqrt(ab)) = {2 - 2 * np.sum(np.sqrt(a * b)):.4f}; "
      f"Bhattacharyya katsayısı {np.sum(np.sqrt(a * b)):.4f}")


# ================================================================ 4. NumPy DoG piramidi
baslik("4. NumPy ile DoG piramidi")


def gauss_cekirdek(sigma):
    """cv2.getGaussianKernel ile aynı: boy = round(8 sigma + 1) | 1 (float görüntü), toplam 1."""
    n = int(np.floor(sigma * 8 + 1 + 0.5)) | 1
    x = np.arange(n) - (n - 1) / 2
    k_ = np.exp(-x**2 / (2 * sigma**2))
    return (k_ / k_.sum()).astype(np.float32)


def yansit_dolgu(a, p, eksen):
    """BORDER_REFLECT_101: kenar pikseli tekrarlanmaz. Küçük dizide çok katlı yansıma."""
    n = a.shape[eksen]
    idx = np.arange(-p, n + p)
    if n == 1:
        idx = np.zeros_like(idx)
    else:
        per = 2 * (n - 1)
        idx = np.mod(idx, per)
        idx = np.where(idx >= n, per - idx, idx)
    return np.take(a, idx, axis=eksen)


def gauss_bulanik(img, sigma):
    """Ayrılabilir Gauss: önce satır, sonra sütun (float32)."""
    k_ = gauss_cekirdek(sigma)
    r = len(k_) // 2
    p = yansit_dolgu(img, r, 1)
    yat = np.zeros_like(img)
    for j in range(len(k_)):
        yat += k_[j] * p[:, j:j + img.shape[1]]
    p = yansit_dolgu(yat, r, 0)
    out = np.zeros_like(img)
    for i in range(len(k_)):
        out += k_[i] * p[i:i + img.shape[0], :]
    return out


def iki_kat_dogrusal(img):
    """cv2.resize(..., 2x, INTER_LINEAR): kaynak x = (dx + 0.5)/2 - 0.5, kenarda kenetle."""
    def eksen(n):
        f = (np.arange(2 * n) + 0.5) / 2 - 0.5
        i0 = np.floor(f).astype(int)
        t = f - i0
        t = np.where(i0 < 0, 0.0, t); i0 = np.where(i0 < 0, 0, i0)
        t = np.where(i0 >= n - 1, 0.0, t); i0 = np.where(i0 >= n - 1, n - 1, i0)
        i1 = np.minimum(i0 + 1, n - 1)
        return i0, i1, t.astype(np.float32)
    y0, y1, ty = eksen(img.shape[0]); x0, x1, tx = eksen(img.shape[1])
    sat = img[y0] * (1 - ty)[:, None] + img[y1] * ty[:, None]
    return sat[:, x0] * (1 - tx)[None, :] + sat[:, x1] * tx[None, :]


def yari_en_yakin(img):
    """cv2.resize(..., (w//2, h//2), INTER_NEAREST): kaynak indis floor(d * n/(n//2)); çift boyda her 2. piksel."""
    h_, w_ = img.shape
    iy = np.minimum(np.floor(np.arange(h_ // 2) * (h_ / (h_ // 2))).astype(int), h_ - 1)
    ix = np.minimum(np.floor(np.arange(w_ // 2) * (w_ / (w_ // 2))).astype(int), w_ - 1)
    return img[np.ix_(iy, ix)].copy()


def piramit(gri):
    """OpenCV SIFT kuralı: 2x büyüt, taban sigma0, oktav başına S+3 Gauss, S+2 DoG."""
    taban = iki_kat_dogrusal(gri.astype(np.float32))
    taban = gauss_bulanik(taban, np.sqrt(max(SIGMA0**2 - (2 * SIGMA_GIRDI) ** 2, 0.01)))
    n_okt = int(round(np.log2(min(taban.shape)) - 2)) + 1          # firstOctave = -1
    k_ = 2 ** (1 / S)
    sig_ek = [SIGMA0] + [np.sqrt((SIGMA0 * k_**i) ** 2 - (SIGMA0 * k_**(i - 1)) ** 2) for i in range(1, S + 3)]
    gp, dp = [], []
    for o in range(n_okt):
        kat = []
        for i in range(S + 3):
            if o == 0 and i == 0:
                kat.append(taban)
            elif i == 0:
                kat.append(yari_en_yakin(gp[o - 1][S]))                # sigma = 2*sigma0 olan katman
            else:
                kat.append(gauss_bulanik(kat[-1], sig_ek[i]))
        gp.append(kat)
        dp.append([kat[i + 1] - kat[i] for i in range(S + 2)])
    return gp, dp, sig_ek


box = oku_gri("box.png")
t0 = time.perf_counter()
gp, dp, sig_ek = piramit(box)
t_pir = time.perf_counter() - t0
print(f"box.png {box.shape}; oktav sayısı {len(gp)}; oktav boyları {[g_[0].shape for g_ in gp]}")
print("ek sigma (artımlı):", np.round(sig_ek, 4), "; toplam sigma:", np.round([SIGMA0 * 2 ** (i / S) for i in range(S + 3)], 4))
# OpenCV ile aynı piramit (cv2.resize + cv2.GaussianBlur) ve karşılaştırma
ref = cv2.resize(box.astype(np.float32), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
print(f"2x büyütme: NumPy - cv2.resize en büyük fark {np.abs(iki_kat_dogrusal(box.astype(np.float32)) - ref).max():.2e}")
ref = cv2.GaussianBlur(ref, (0, 0), np.sqrt(SIGMA0**2 - 1.0))
fark = []
for o in range(len(gp)):
    for i in range(S + 3):
        if o == 0 and i == 0:
            r_ = ref
        elif i == 0:
            r_ = cv2.resize(r_kat[S], (r_kat[S].shape[1] // 2, r_kat[S].shape[0] // 2), interpolation=cv2.INTER_NEAREST)
        else:
            r_ = cv2.GaussianBlur(r_, (0, 0), sig_ek[i])
        if i == 0:
            r_kat = [r_]
        else:
            r_kat.append(r_)
        fark.append(np.abs(gp[o][i] - r_).max())
print(f"Gauss piramidi (0-255 ölçeği): NumPy - OpenCV en büyük fark {max(fark):.2e} (eşik 1e-2); süre NumPy {t_pir * 1e3:.0f} ms")

# ================================================================ 5. Uç değer, iyileştirme, eleme, yönelim
baslik("5. Uç değer arama ve eleme (NumPy) ile cv2.SIFT")


def uc_degerler(dp, esik):
    """26 komşuda uç değer: |v| > esik ve (v>0, v >= komşular) ya da (v<0, v <= komşular)."""
    adaylar = []
    for o, kat in enumerate(dp):
        h_, w_ = kat[0].shape
        if h_ <= 2 * KENAR_PAY or w_ <= 2 * KENAR_PAY:
            continue
        for i in range(1, S + 1):
            kup3 = np.stack(kat[i - 1:i + 2])                     # (3, h, w)
            c_ = kup3[1, 1:-1, 1:-1]
            mx = np.full_like(c_, -np.inf); mn = np.full_like(c_, np.inf)
            for dz in range(3):
                for dy in range(3):
                    for dx in range(3):
                        v_ = kup3[dz, dy:dy + h_ - 2, dx:dx + w_ - 2]
                        mx = np.maximum(mx, v_); mn = np.minimum(mn, v_)
            m = (np.abs(c_) > esik) & (((c_ > 0) & (c_ >= mx)) | ((c_ < 0) & (c_ <= mn)))
            ys, xs = np.nonzero(m)
            ys, xs = ys + 1, xs + 1
            ic = (ys >= KENAR_PAY) & (ys < h_ - KENAR_PAY) & (xs >= KENAR_PAY) & (xs < w_ - KENAR_PAY)
            adaylar += [(o, i, int(y_), int(x_)) for y_, x_ in zip(ys[ic], xs[ic])]
    return adaylar


def turevler(kat, i, r, c):
    """Merkezi farkla gradyan ve 3x3 Hessian; D birimi [0,1] (1/255)."""
    im, pr, nx = kat[i], kat[i - 1], kat[i + 1]
    s_ = 1 / 255
    dD = np.array([(im[r, c + 1] - im[r, c - 1]) * 0.5 * s_, (im[r + 1, c] - im[r - 1, c]) * 0.5 * s_,
                   (nx[r, c] - pr[r, c]) * 0.5 * s_], dtype=np.float64)
    v2 = 2.0 * im[r, c]
    dxx = (im[r, c + 1] + im[r, c - 1] - v2) * s_
    dyy = (im[r + 1, c] + im[r - 1, c] - v2) * s_
    dss = (nx[r, c] + pr[r, c] - v2) * s_
    dxy = (im[r + 1, c + 1] - im[r + 1, c - 1] - im[r - 1, c + 1] + im[r - 1, c - 1]) * 0.25 * s_
    dxs = (nx[r, c + 1] - nx[r, c - 1] - pr[r, c + 1] + pr[r, c - 1]) * 0.25 * s_
    dys = (nx[r + 1, c] - nx[r - 1, c] - pr[r + 1, c] + pr[r - 1, c]) * 0.25 * s_
    H_ = np.array([[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]], dtype=np.float64)
    return dD, H_


def iyilestir(dp, o, i, r, c, kontrast=KONTRAST, r_kenar=R_KENAR):
    """Taylor ile alt piksel; 0.5 kuralıyla taşı; kontrast ve kenar eleme. Sonuç ya da elenme nedeni."""
    kat = dp[o]
    h_, w_ = kat[0].shape
    for adim in range(MAKS_ADIM):
        dD, H_ = turevler(kat, i, r, c)
        try:
            X_ = np.linalg.solve(H_, dD)
        except np.linalg.LinAlgError:
            return None, "tekil"
        xc, xr, xi = -X_
        if abs(xi) < 0.5 and abs(xr) < 0.5 and abs(xc) < 0.5:
            break
        if max(abs(xi), abs(xr), abs(xc)) > 1e6:
            return None, "ıraksak"
        c += int(round(xc)); r += int(round(xr)); i += int(round(xi))
        if i < 1 or i > S or c < KENAR_PAY or c >= w_ - KENAR_PAY or r < KENAR_PAY or r >= h_ - KENAR_PAY:
            return None, "dışarı"
    else:
        return None, "yakınsamadı"
    dD, H_ = turevler(kat, i, r, c)
    kontr = kat[i][r, c] / 255 + 0.5 * dD @ np.array([xc, xr, xi])
    if abs(kontr) * S < kontrast:
        return None, "kontrast"
    tr_ = H_[0, 0] + H_[1, 1]
    det_ = H_[0, 0] * H_[1, 1] - H_[0, 1] ** 2
    if det_ <= 0:
        return None, "det<=0"
    if tr_ * tr_ * r_kenar >= (r_kenar + 1) ** 2 * det_:
        return None, "kenar"
    return dict(o=o, i=i, r=r, c=c, xc=xc, xr=xr, xi=xi, kontr=kontr), "kabul"


def yon_histogrami(img, y, x, yaricap, sigma, yumusat=True):
    """36 kutulu yönelim histogramı (OpenCV calcOrientationHist kuralı; y yukarı pozitif)."""
    h_, w_ = img.shape
    ii, jj = np.mgrid[-yaricap:yaricap + 1, -yaricap:yaricap + 1]
    yy, xx = y + ii, x + jj
    m = (yy > 0) & (yy < h_ - 1) & (xx > 0) & (xx < w_ - 1)
    yy, xx, ii, jj = yy[m], xx[m], ii[m], jj[m]
    dx = img[yy, xx + 1] - img[yy, xx - 1]
    dy = img[yy - 1, xx] - img[yy + 1, xx]
    agirlik = np.exp(-(ii**2 + jj**2) / (2 * sigma**2))
    aci = np.degrees(np.arctan2(dy, dx)) % 360
    kutu = np.floor(ORI_KUTU / 360 * aci + 0.5).astype(int) % ORI_KUTU
    hist = np.bincount(kutu, weights=agirlik * np.hypot(dx, dy), minlength=ORI_KUTU)
    if yumusat:   # OpenCV: [1 4 6 4 1]/16 dairesel düzgünleştirme (makalede yok)
        hist = (np.roll(hist, 2) + np.roll(hist, -2)) / 16 + (np.roll(hist, 1) + np.roll(hist, -1)) * 4 / 16 + hist * 6 / 16
    return hist


def baskin_yonler(hist):
    """En büyüğün %80'ini geçen yerel tepeler; üç kutulu parabol ile ara değer. OpenCV açı kuralı: 360 - aci."""
    n = len(hist)
    esik = hist.max() * ORI_TEPE
    acilar = []
    for j in range(n):
        l_, r_ = hist[(j - 1) % n], hist[(j + 1) % n]
        if hist[j] > l_ and hist[j] > r_ and hist[j] >= esik:
            b_ = j + 0.5 * (l_ - r_) / (l_ - 2 * hist[j] + r_)
            b_ = b_ + n if b_ < 0 else (b_ - n if b_ >= n else b_)
            a_ = 360 - 360 / n * b_
            acilar.append(0.0 if abs(a_ - 360) < 1e-6 else a_)
    return acilar


def numpy_sift_noktalari(gp, dp, kontrast=KONTRAST, r_kenar=R_KENAR, yumusat=True):
    esik = np.floor(0.5 * kontrast / S * 255)
    adaylar = uc_degerler(dp, esik)
    sayac = {}
    noktalar = []
    for (o, i, r, c) in adaylar:
        sonuc, neden = iyilestir(dp, o, i, r, c, kontrast, r_kenar)
        sayac[neden] = sayac.get(neden, 0) + 1
        if sonuc is None:
            continue
        o, i, r, c = sonuc["o"], sonuc["i"], sonuc["r"], sonuc["c"]
        boy_okt = SIGMA0 * 2 ** ((i + sonuc["xi"]) / S)               # oktav içi sigma
        hist = yon_histogrami(gp[o][i], r, c, int(round(ORI_YARICAP * boy_okt)), ORI_SIG * boy_okt, yumusat)
        for a_ in baskin_yonler(hist):
            olcek = 2.0 ** (o - 1)                                     # firstOctave = -1
            noktalar.append(dict(x=(c + sonuc["xc"]) * olcek, y=(r + sonuc["xr"]) * olcek,
                                 boy=2 * boy_okt * olcek, aci=a_, yanit=abs(sonuc["kontr"]), o=o, i=i))
    return adaylar, sayac, noktalar


t0 = time.perf_counter()
adaylar, sayac, bizim = numpy_sift_noktalari(gp, dp)
t_np = time.perf_counter() - t0
konum_sayisi = sayac.get("kabul", 0)
print(f"eşik floor(0.5*0.04/3*255) = {np.floor(0.5 * KONTRAST / S * 255):.0f} (0-255 ölçeğinde DoG)")
print(f"26 komşu uç değer adayı: {len(adaylar)}; iyileştirmede: {sayac}")
yon_sayisi = np.unique(np.array([[b_["x"], b_["y"], b_["boy"]] for b_ in bizim]), axis=0, return_counts=True)[1]
print(f"kabul edilen konum {konum_sayisi}; yönelimle anahtar nokta {len(bizim)}; "
      f"birden çok yön alan konum %{100 * np.mean(yon_sayisi > 1):.1f} (en çok {yon_sayisi.max()} yön); süre {t_np:.2f} s")
sift = cv2.SIFT_create()
kp_cv = sift.detect(box, None)
print(f"cv2.SIFT_create().detect: {len(kp_cv)} anahtar nokta; en küçük yanıt {min(k_.response for k_ in kp_cv):.5f} "
      f"(eşik 0.04/3 = {KONTRAST / S:.5f})")
P_cv = np.array([[k_.pt[0], k_.pt[1], k_.size, k_.angle] for k_ in kp_cv])
P_np = np.array([[b_["x"], b_["y"], b_["boy"], b_["aci"]] for b_ in bizim])
print(f"NumPy tekrarsız nokta (konum, boy, açı aynı olanlar bir sayılır): {len(np.unique(np.round(P_np, 3), axis=0))} "
      f"(OpenCV ikizleri siler)")


def eslesen_oran(A_, B_, tol_xy=0.01, tol_boy=0.01, tol_aci=1.0):
    """A'daki her nokta için B'de konumu, boyu ve açısı tutan nokta var mı?"""
    say = 0
    for p in A_:
        d = np.hypot(B_[:, 0] - p[0], B_[:, 1] - p[1])
        da = np.abs((B_[:, 3] - p[3] + 180) % 360 - 180)
        if np.any((d < tol_xy) & (np.abs(B_[:, 2] - p[2]) < tol_boy) & (da < tol_aci)):
            say += 1
    return say / len(A_)


print(f"NumPy noktalarının OpenCV'de karşılığı (konum < 0.01 px, boy < 0.01 px, açı < 1 derece): "
      f"%{100 * eslesen_oran(P_np, P_cv):.1f}; OpenCV noktalarının NumPy'de karşılığı %{100 * eslesen_oran(P_cv, P_np):.1f} (eşik %95)")
_, _, bizim_dz = numpy_sift_noktalari(gp, dp, yumusat=False)
P_dz = np.array([[b_["x"], b_["y"], b_["boy"], b_["aci"]] for b_ in bizim_dz])
print(f"histogram düzgünleştirmesi kapalı: {len(bizim_dz)} nokta; OpenCV'de karşılığı %{100 * eslesen_oran(P_dz, P_cv):.1f}")
for kt in [0.04, 0.09]:
    n_ = len(cv2.SIFT_create(contrastThreshold=kt).detect(box, None))
    print(f"contrastThreshold={kt} (|D| eşiği {kt / S:.4f}): {n_} nokta")
for rk in [5.0, 10.0, 1e9]:
    n_ = len(cv2.SIFT_create(edgeThreshold=rk).detect(box, None))
    print(f"edgeThreshold={rk:g}: {n_} nokta")

# Şekil: bir oktavın Gauss ve DoG katmanları + eleme aşamaları
fig = plt.figure(figsize=(15, 7.8))
gs = fig.add_gridspec(3, 6)
ax = np.array([[fig.add_subplot(gs[r, c]) for c in range(6)] for r in range(2)], dtype=object)
for i in range(S + 3):
    ax[0, i].imshow(gp[1][i], cmap="gray"); ax[0, i].set_title(f"L, σ={SIGMA0 * 2 ** (i / S):.2f}".replace(".", ","), fontsize=9)
for i in range(S + 2):
    v_ = np.abs(dp[1][i]).max()
    ax[1, i].imshow(dp[1][i], cmap="RdBu_r", vmin=-v_, vmax=v_); ax[1, i].set_title(f"D{i} = L{i + 1} - L{i}", fontsize=9)
ax[1, 5].axis("off")
ax[1, 5].text(0.0, 0.5, "Oktav 1 (asıl çözünürlük)\nüst: Gauss katmanları\norta: DoG katmanları\n"
              "uç değer yalnız D1, D2, D3'te\naranır (iki komşusu var)", fontsize=9, va="center")
aday_xy = np.array([[c_ * 2.0 ** (o_ - 1), r_ * 2.0 ** (o_ - 1)] for (o_, i_, r_, c_) in adaylar])
asamalar = [("26 komşu adayı", aday_xy)]
kontrast_gecen, kenar_gecen = [], []
for (o_, i_, r_, c_) in adaylar:
    snc, nd = iyilestir(dp, o_, i_, r_, c_, KONTRAST, 1e12)
    if snc is not None:
        kontrast_gecen.append([(snc["c"] + snc["xc"]) * 2.0 ** (o_ - 1), (snc["r"] + snc["xr"]) * 2.0 ** (o_ - 1)])
asamalar.append(("iyileştirme, kontrast ve det > 0 sonrası", np.array(kontrast_gecen)))
asamalar.append(("kenar elemesinden sonra (konum)", np.unique(P_np[:, :2], axis=0)))
alt = [fig.add_subplot(gs[2, 2 * j:2 * j + 2]) for j in range(3)]
for a_, (ad, P_) in zip(alt, asamalar):
    a_.imshow(box, cmap="gray"); a_.plot(P_[:, 0], P_[:, 1], "r.", ms=2.5); a_.set_title(f"{ad}: {len(P_)}", fontsize=9)
for a_ in list(ax.ravel()) + alt:
    a_.set_xticks([]); a_.set_yticks([])
fig.tight_layout(); fig.savefig(CIKTI / "0009_dog_piramidi.png", dpi=100); plt.close(fig)
print(f"şekil aşamaları: aday {len(aday_xy)}, kontrast sonrası {len(kontrast_gecen)}, kenar sonrası konum {konum_sayisi}")

# ================================================================ 6. Tanımlayıcı
baslik("6. NumPy ile 128 boyutlu tanımlayıcı ve cv2.SIFT")


def tanimlayici(img, ptf, aci, olcek_okt, d=D_HUCRE, n=N_YON):
    """OpenCV calcSIFTDescriptor kuralı. ptf oktav koordinatı, aci derece (OpenCV: 360 - kp.angle)."""
    px, py = int(np.floor(ptf[0] + 0.5)), int(np.floor(ptf[1] + 0.5))
    cos_t, sin_t = np.cos(np.radians(aci)), np.sin(np.radians(aci))
    hucre = HUCRE_CARPAN * olcek_okt
    yaricap = int(np.floor(hucre * np.sqrt(2) * (d + 1) * 0.5 + 0.5))
    yaricap = min(yaricap, int(np.hypot(*img.shape)))
    cos_t, sin_t = cos_t / hucre, sin_t / hucre
    ii, jj = np.mgrid[-yaricap:yaricap + 1, -yaricap:yaricap + 1]
    c_rot = jj * cos_t - ii * sin_t
    r_rot = jj * sin_t + ii * cos_t
    rbin, cbin = r_rot + d / 2 - 0.5, c_rot + d / 2 - 0.5
    rr, cc = py + ii, px + jj
    h_, w_ = img.shape
    m = (rbin > -1) & (rbin < d) & (cbin > -1) & (cbin < d) & (rr > 0) & (rr < h_ - 1) & (cc > 0) & (cc < w_ - 1)
    rr, cc, rbin, cbin, c_rot, r_rot = rr[m], cc[m], rbin[m], cbin[m], c_rot[m], r_rot[m]
    dx = img[rr, cc + 1] - img[rr, cc - 1]
    dy = img[rr - 1, cc] - img[rr + 1, cc]
    W = np.exp(-(c_rot**2 + r_rot**2) / (d * d * 0.5))                 # sigma = d/2 hücre
    obin = ((np.degrees(np.arctan2(dy, dx)) % 360) - aci) * (n / 360)
    mag = np.hypot(dx, dy) * W
    r0, c0, o0 = np.floor(rbin).astype(int), np.floor(cbin).astype(int), np.floor(obin).astype(int)
    fr, fc, fo = rbin - r0, cbin - c0, obin - o0
    o0 = np.where(o0 < 0, o0 + n, o0); o0 = np.where(o0 >= n, o0 - n, o0)
    hist = np.zeros((d + 2, d + 2, n + 2))
    for dr in (0, 1):
        for dc in (0, 1):
            for do in (0, 1):
                wt = (fr if dr else 1 - fr) * (fc if dc else 1 - fc) * (fo if do else 1 - fo)
                np.add.at(hist, (r0 + 1 + dr, c0 + 1 + dc, o0 + do), mag * wt)
    hist[:, :, 0] += hist[:, :, n]; hist[:, :, 1] += hist[:, :, n + 1]   # yön ekseni dairesel
    v_ = hist[1:d + 1, 1:d + 1, :n].ravel().astype(np.float64)
    ham = v_.copy()
    v_ = np.minimum(v_, KIRPMA * np.linalg.norm(v_))
    v_ = v_ * (TAMSAYI_CARPAN / max(np.linalg.norm(v_), 1e-7))
    return np.clip(np.floor(v_ + 0.5), 0, 255), ham


kp_cv, des_cv = sift.detectAndCompute(box, None)
des_np, kosinus, ham_liste = [], [], []
for k_ in kp_cv:
    okt = k_.octave & 255
    okt = okt if okt < 128 else okt - 256
    kat = (k_.octave >> 8) & 255
    olc_ = 2.0 ** (-okt)
    aci = 360 - k_.angle
    aci = 0.0 if abs(aci - 360) < 1e-6 else aci
    dsk, ham = tanimlayici(gp[okt + 1][kat], (k_.pt[0] * olc_, k_.pt[1] * olc_), aci, k_.size * olc_ * 0.5)
    des_np.append(dsk); ham_liste.append(ham)
des_np = np.array(des_np)
kos = np.sum(des_np * des_cv, 1) / (np.linalg.norm(des_np, axis=1) * np.linalg.norm(des_cv, axis=1))
print(f"{len(kp_cv)} nokta: kosinüs benzerliği medyan {np.median(kos):.5f}, en küçük {kos.min():.5f}, "
      f"%{100 * np.mean(kos > 0.99):.1f}'i > 0.99 (eşik: medyan > 0.99)")
print(f"aynı tam sayı olan bileşen oranı %{100 * np.mean(des_np == des_cv):.1f}; en büyük mutlak fark {np.abs(des_np - des_cv).max():.0f}")
nrm = np.linalg.norm(des_cv, axis=1)
print(f"cv2 tanımlayıcı normu: en küçük {nrm.min():.2f}, en büyük {nrm.max():.2f} (512 x birim vektör, tamsayıya yuvarlanmış)")
print(f"cv2 tanımlayıcı en büyük bileşen {des_cv.max():.0f} = {des_cv.max() / 512:.3f} x 512 (kırpma eşiği 0.2 x 512 = 102.4)")
ham = np.array(ham_liste)
ham_n = ham / np.linalg.norm(ham, axis=1, keepdims=True)
print(f"kırpmadan önce: noktaların %{100 * np.mean((ham_n > KIRPMA).any(1)):.1f}'inde en az bir bileşen > 0.2; "
      f"kırpılan bileşen oranı %{100 * np.mean(ham_n > KIRPMA):.2f}")
i_dom = int(np.argmax(ham_n.max(1)))
v_ = np.minimum(ham_n[i_dom], KIRPMA)
print(f"en baskın noktada: en büyük bileşen {ham_n[i_dom].max():.3f}; kırpınca norm {np.linalg.norm(v_):.3f}; "
      f"yeniden normalleştirince en büyük {v_.max() / np.linalg.norm(v_):.3f}")
# ışık değişmezliği: I -> a I + b
parlak = np.clip(box.astype(np.float64) * 0.6 + 40, 0, 255).astype(np.uint8)
_, des_p = sift.compute(parlak, kp_cv)
kos_p = np.sum(des_p * des_cv, 1) / (np.linalg.norm(des_p, axis=1) * np.linalg.norm(des_cv, axis=1))
print(f"I -> 0.6 I + 40 (aynı noktalar): kosinüs medyan {np.median(kos_p):.4f}, en küçük {kos_p.min():.4f} "
      f"(fark yalnız uint8 yuvarlamasından)")

# ================================================================ 7. Leke ölçeği
baslik("7. Sentetik Gauss lekesi: bulunan boyut")
for s0 in [3.0, 6.0]:
    yy, xx = np.mgrid[0:161, 0:161]
    leke = (40 + 160 * np.exp(-((xx - 80.0) ** 2 + (yy - 80.0) ** 2) / (2 * s0**2))).astype(np.uint8)
    kps = cv2.SIFT_create().detect(leke, None)
    merkez = [k_ for k_ in kps if np.hypot(k_.pt[0] - 80, k_.pt[1] - 80) < 1.0]
    en = max(merkez, key=lambda k_: k_.response)
    print(f"s0={s0}: merkezdeki nokta ({en.pt[0]:.2f}, {en.pt[1]:.2f}), size {en.size:.3f} -> sigma = size/2 = {en.size / 2:.3f}; "
          f"kuram s0/sqrt(k) = {s0 / np.sqrt(2 ** (1 / 3)):.3f} (bulanıklığı hesaba katınca sqrt(s0^2 - 0.5^2)/sqrt(k) = "
          f"{np.sqrt(s0**2 - 0.25) / np.sqrt(2 ** (1 / 3)):.3f})")

# ================================================================ 8. Tekrarlanabilirlik
baslik("8. Tekrarlanabilirlik: ölçek değişimi (graf1.png)")
graf1 = oku_gri("graf1.png")
kp0 = sift.detect(graf1, None)
P0 = np.array([[k_.pt[0], k_.pt[1], k_.size] for k_ in kp0])
for olc_ in [0.5, 0.75, 1.5]:
    img_s = cv2.resize(graf1, None, fx=olc_, fy=olc_, interpolation=cv2.INTER_AREA if olc_ < 1 else cv2.INTER_LINEAR)
    kp1 = sift.detect(img_s, None)
    P1 = np.array([[k_.pt[0], k_.pt[1], k_.size] for k_ in kp1])
    # eşleme: konumu (x+0.5)*s-0.5 kuralıyla taşı; konum farkı < sigma, ölçek oranı sqrt(2) içinde (Lowe §3.2)
    tasi = np.c_[(P0[:, 0] + 0.5) * olc_ - 0.5, (P0[:, 1] + 0.5) * olc_ - 0.5, P0[:, 2] * olc_]
    tutan = 0
    for p in tasi:
        d = np.hypot(P1[:, 0] - p[0], P1[:, 1] - p[1])
        oran = P1[:, 2] / p[2]
        if np.any((d < p[2] / 2) & (oran > 1 / np.sqrt(2)) & (oran < np.sqrt(2))):
            tutan += 1
    print(f"ölçek {olc_}: {len(kp0)} ve {len(kp1)} nokta; tekrarlanabilirlik {tutan / len(kp0):.3f} "
          f"(küçük kümeye göre {tutan / min(len(kp0), len(kp1)):.3f})")

# ================================================================ 9. Eşleme
baslik("9. Eşleme: box.png ve box_in_scene.png")
sahne = oku_gri("box_in_scene.png")
kpA, dA = sift.detectAndCompute(box, None)
kpB, dB = sift.detectAndCompute(sahne, None)
print(f"nokta sayısı: box {len(kpA)}, sahne {len(kpB)}")
bf = cv2.BFMatcher(cv2.NORM_L2)
t0 = time.perf_counter(); knn = bf.knnMatch(dA, dB, k=2); t_bf = (time.perf_counter() - t0) * 1e3
ters = bf.match(dB, dA)
ters_en = {m.queryIdx: m.trainIdx for m in ters}
ptsA = np.float32([k_.pt for k_ in kpA]); ptsB = np.float32([k_.pt for k_ in kpB])
# referans homografi: oran 0.7 + RANSAC (Ders 0011-0012); "doğru" = ona göre 5 px içinde
iyi = [m for m, n_ in knn if m.distance < 0.7 * n_.distance]
Hr, mask = cv2.findHomography(ptsA[[m.queryIdx for m in iyi]], ptsB[[m.trainIdx for m in iyi]], cv2.RANSAC, 3.0)
print(f"referans homografi: oran 0.7 ile {len(iyi)} eşleşme, RANSAC iç değer {int(mask.sum())}")


def dogru_mu(eslesmeler):
    a_ = ptsA[[m.queryIdx for m in eslesmeler]].reshape(-1, 1, 2)
    b_ = ptsB[[m.trainIdx for m in eslesmeler]]
    tah = cv2.perspectiveTransform(a_, Hr).reshape(-1, 2)
    return np.hypot(*(tah - b_).T) < 5.0


oranlar = np.array([m.distance / n_.distance for m, n_ in knn])
dogru_nn = dogru_mu([m for m, _ in knn])
mutual = np.array([ters_en.get(m.trainIdx, -1) == m.queryIdx for m, _ in knn])
print(f"{'strateji':34s} {'eşleşme':>8s} {'doğru':>6s} {'oran':>6s}")
for ad, maske in [("en yakın komşu (NN)", np.ones(len(knn), bool)),
                  ("NN + karşılıklı", mutual),
                  ("NN + oran < 0.8", oranlar < 0.8),
                  ("NN + oran < 0.7", oranlar < 0.7),
                  ("NN + oran < 0.8 + karşılıklı", (oranlar < 0.8) & mutual)]:
    n_ = int(maske.sum()); d_ = int(dogru_nn[maske].sum())
    print(f"{ad:34s} {n_:8d} {d_:6d} {d_ / max(n_, 1):6.3f}")
# FLANN: rastgele k-d ağaçları
flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
t0 = time.perf_counter(); knn_f = flann.knnMatch(dA, dB, k=2); t_fl = (time.perf_counter() - t0) * 1e3
ayni = np.mean([m.trainIdx == mf.trainIdx for (m, _), (mf, _) in zip(knn, knn_f)])
oran_f = np.array([m.distance / n_.distance for m, n_ in knn_f])
print(f"FLANN (5 ağaç, 50 denetim): en yakın komşunun BF ile aynı olma oranı {ayni:.3f}; oran < 0.8 eşleşme {int((oran_f < 0.8).sum())}, "
      f"doğru {int(dogru_mu([m for (m, _), o_ in zip(knn_f, oran_f) if o_ < 0.8]).sum())}")
# büyük veritabanı: sahne + 10 başka örnek görüntünün gerçek SIFT tanımlayıcıları (çeldirici)
db = [dB]
for ad in ["graf1.png", "graf3.png", "building.jpg", "fruits.jpg", "baboon.jpg", "messi5.jpg",
           "lena.jpg", "aloeL.jpg", "left01.jpg", "sudoku.png"]:
    db.append(sift.detectAndCompute(oku_gri(ad), None)[1])
taban_db = np.vstack(db).astype(np.float32)


def olc(f, tekrar=7):
    """Bir ısınma, sonra tekrar; medyan ms."""
    f()
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter(); f(); t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t))


knn_db = bf.knnMatch(dA, taban_db, k=2)
nn_bf = np.array([m.trainIdx for m, _ in knn_db])
kolay = np.array([m.distance < 0.8 * n_.distance for m, n_ in knn_db])
t_bf_db = olc(lambda: bf.knnMatch(dA, taban_db, k=2))
print(f"veritabanı {len(taban_db)} tanımlayıcı; {len(dA)} sorgu; BF {t_bf_db:.1f} ms; "
      f"oran < 0.8 geçen sorgu {int(kolay.sum())}")
for ch in [16, 50, 200, 800]:
    f_ = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=ch)); f_.add([taban_db]); f_.train()
    t_ = olc(lambda: f_.knnMatch(dA, k=2), 5)
    nn_ = np.array([m.trainIdx for m, _ in f_.knnMatch(dA, k=2)])
    print(f"  FLANN checks={ch:4d}: {t_:6.1f} ms; tam NN bulma oranı: hepsi {np.mean(nn_bf == nn_):.3f}, "
          f"oran testini geçenler {np.mean((nn_bf == nn_)[kolay]):.3f}")
# Şekil: oran testinden sonra eşleşmeler
sec = [m for (m, _), o_ in zip(knn, oranlar) if o_ < 0.8]
dg = dogru_mu(sec)
cizim = cv2.drawMatches(box, kpA, sahne, kpB, [m for m, d_ in zip(sec, dg) if d_], None,
                        matchColor=(0, 170, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
cizim = cv2.drawMatches(box, kpA, sahne, kpB, [m for m, d_ in zip(sec, dg) if not d_], cizim,
                        matchColor=(0, 0, 230), flags=cv2.DrawMatchesFlags_DRAW_OVER_OUTIMG | cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
fig, ax = plt.subplots(1, 1, figsize=(10, 4.6))
ax.imshow(cizim[:, :, ::-1]); ax.axis("off")
ax.set_title(f"Oran < 0,8: {len(sec)} eşleşme; yeşil doğru {int(dg.sum())}, kırmızı yanlış {int((~dg).sum())}")
fig.tight_layout(); fig.savefig(CIKTI / "0009_eslesme.png", dpi=100); plt.close(fig)

# ================================================================ 10. Bilinen dönüşüm
baslik("10. Bilinen dönüşüm: graf1 -> döndür 30 derece, ölçek 0.6 (+ gürültü)")
h_, w_ = graf1.shape
M = cv2.getRotationMatrix2D((w_ / 2, h_ / 2), 30, 0.6)
hedef = cv2.warpAffine(graf1, M, (w_, h_), flags=cv2.INTER_LINEAR, borderValue=0)
hedef = np.clip(hedef + rng.normal(0, 3, hedef.shape), 0, 255).astype(np.uint8)
k1, d1 = sift.detectAndCompute(graf1, None)
k2, d2 = sift.detectAndCompute(hedef, None)
p1 = np.float32([k_.pt for k_ in k1]); p2 = np.float32([k_.pt for k_ in k2])
gercek = p1 @ M[:, :2].T + M[:, 2]
knn2 = bf.knnMatch(d1, d2, k=2)
oran2 = np.array([m.distance / n_.distance for m, n_ in knn2])
dogru2 = np.array([np.hypot(*(p2[m.trainIdx] - gercek[m.queryIdx])) < 3.0 for m, _ in knn2])
print(f"graf1 {len(k1)} nokta, hedef {len(k2)} nokta; "
      f"NN doğru {int(dogru2.sum())}, yanlış {int((~dogru2).sum())}")
for t_ in [0.6, 0.7, 0.8, 0.9]:
    kabul = oran2 < t_
    print(f"oran < {t_}: doğrunun %{100 * np.mean(kabul[dogru2]):.1f}'i kalır, yanlışın %{100 * np.mean(~kabul[~dogru2]):.1f}'i elenir; "
          f"kalanlarda doğruluk {np.mean(dogru2[kabul]):.3f}")


def rootsift(d):
    d = d / np.maximum(d.sum(1, keepdims=True), 1e-12)          # L1 normalleştir
    return np.sqrt(d).astype(np.float32)                        # karekök: L2 normu 1


r1, r2 = rootsift(d1), rootsift(d2)
print(f"RootSIFT L2 normları: en küçük {np.linalg.norm(r1, axis=1).min():.6f}, en büyük {np.linalg.norm(r1, axis=1).max():.6f}")
a_, b_ = r1[0], r2[0]
print(f"denetim: ||r1-r2||^2 = {np.sum((a_ - b_) ** 2):.6f}, 2 - 2 sum sqrt(p q) = {2 - 2 * np.sum(a_ * b_):.6f}")
knn_r = bf.knnMatch(r1, r2, k=2)
oran_r = np.array([m.distance / n_.distance for m, n_ in knn_r])
dogru_r = np.array([np.hypot(*(p2[m.trainIdx] - gercek[m.queryIdx])) < 3.0 for m, _ in knn_r])
for t_ in [0.7, 0.8]:
    print(f"oran < {t_}: SIFT {int((dogru2 & (oran2 < t_)).sum())} doğru / {int((oran2 < t_).sum())}; "
          f"RootSIFT {int((dogru_r & (oran_r < t_)).sum())} doğru / {int((oran_r < t_).sum())}")
print(f"yalnız NN: SIFT {int(dogru2.sum())} doğru, RootSIFT {int(dogru_r.sum())} doğru")
# box çiftinde de RootSIFT
rA, rB = rootsift(dA), rootsift(dB)
knn_rb = bf.knnMatch(rA, rB, k=2)
sec_r = [m for m, n_ in knn_rb if m.distance < 0.8 * n_.distance]
print(f"box çifti, oran < 0.8: SIFT {int(dogru_mu(sec).sum())} doğru / {len(sec)}; RootSIFT {int(dogru_mu(sec_r).sum())} doğru / {len(sec_r)}")

fig, ax = plt.subplots(1, 1, figsize=(6.5, 3.6))
kutular = np.linspace(0, 1, 41)
ax.hist(oran2[dogru2], bins=kutular, density=True, alpha=0.6, label=f"doğru eşleşme ({int(dogru2.sum())})")
ax.hist(oran2[~dogru2], bins=kutular, density=True, alpha=0.6, label=f"yanlış eşleşme ({int((~dogru2).sum())})")
ax.axvline(0.8, color="k", ls="--", lw=1); ax.text(0.81, ax.get_ylim()[1] * 0.85, "0,8", fontsize=9)
ax.set_xlabel("d1 / d2 (en yakın / ikinci en yakın)"); ax.set_ylabel("olasılık yoğunluğu")
ax.set_title("Oran testi: graf1, 30° dönme, 0,6 ölçek, gürültü σ=3"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(CIKTI / "0009_oran_testi.png", dpi=110); plt.close(fig)

# ================================================================ 11. Tuzaklar
baslik("11. Tuzaklar")
try:
    sift.detect(graf1.astype(np.float32) / 255, None)
    print("float32 girdi kabul edildi")
except cv2.error as e:
    print("float32 girdi:", str(e).strip().splitlines()[-1].split("error: ")[-1][:120])
try:
    cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).knnMatch(d1, d2, k=2)
    print("crossCheck + knnMatch(k=2) çalıştı")
except cv2.error as e:
    print("crossCheck + knnMatch(k=2):", str(e).strip().splitlines()[-1].split("error: ")[-1][:120])
print(f"crossCheck=True ile match: {len(cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).match(d1, d2))} eşleşme "
      f"(karşılıklı denetimin hazır biçimi)")
knn_kare = cv2.BFMatcher(cv2.NORM_L2SQR).knnMatch(d1, d2, k=2)
oran_kare = np.array([m.distance / n_.distance for m, n_ in knn_kare])
print(f"NORM_L2SQR: ilk uzaklık {knn_kare[0][0].distance:.1f} = L2^2 ({knn2[0][0].distance ** 2:.1f}); "
      f"oran < 0.8 ile {int((oran_kare < 0.8).sum())}, oran < 0.64 ile {int((oran_kare < 0.64).sum())} "
      f"(L2 ile oran < 0.8: {int((oran2 < 0.8).sum())})")
iki_ayni = np.array([np.hypot(*(p2[m.trainIdx] - p2[n_.trainIdx])) < 0.5 for m, n_ in knn2])
print(f"ikinci komşu birinciyle aynı konumda (çok yönlü nokta): {int(iki_ayni.sum())} sorgu; "
      f"bunlardan doğru olup oranla elenen {int((iki_ayni & dogru2 & (oran2 >= 0.8)).sum())}")

print(f"\nPNG: 0009_olcek_secimi.png, 0009_dog_piramidi.png, 0009_eslesme.png, 0009_oran_testi.png")
print(f"toplam süre {time.perf_counter() - T_BASLA:.1f} s")
```

Çıktı:

```
=== 1. Isı denklemi ve DoG ~ (k-1) sigma^2 LoG ===
sigma=1.6: max|dG/dsigma - sigma*LoG| = 6.07e-10  (max|dG/dsigma| = 0.0777)
k=1.0500: göreli hata 0.0661, korelasyon 0.99912; sigma*sqrt(k)'da LoG ile göreli hata 0.0006
k=1.2599: göreli hata 0.3430, korelasyon 0.98197; sigma*sqrt(k)'da LoG ile göreli hata 0.0140
k=1.4142: göreli hata 0.5454, korelasyon 0.96225; sigma*sqrt(k)'da LoG ile göreli hata 0.0311
k=2.0000: göreli hata 1.3081, korelasyon 0.88544; sigma*sqrt(k)'da LoG ile göreli hata 0.1179

=== 2. Ölçek seçimi: Gauss lekesi (s0 = 4) ===
sigma^2-normalleştirilmiş |yanıt| tepesi sigma = 4.0000 (kuram s0 = 4.0)
normalleştirilmemiş |yanıt|: sigma=0.5'te 0.00121, 12'de 0.000012; tekdüze azalan mı? True
DoG (k=2^(1/3)) |yanıt| tepesi sigma = 3.5635 (kuram s0/sqrt(k) = 3.5636); tepe/(k-1) = 0.00440, normalleştirilmiş LoG tepesi = 0.00497

=== 3. Elle örnek (D birimi: 1e-3) ===
orta katman (s=0) satırlar y=-1,0,1:
 [[ 25.   47.5  30. ]
 [ 17.5  50.   42.5]
 [-10.   32.5  35. ]]
alt katman (s=-1):
 [[ 13.   35.5  18. ]
 [  5.5  38.   30.5]
 [-22.   20.5  23. ]]
üst katman (s=+1):
 [[ 17.   39.5  22. ]
 [  9.5  42.   34.5]
 [-18.   24.5  27. ]]
merkez 50.0; 26 komşunun en büyüğü 47.50 -> en büyük mü? True
gradyan (fark): [12.5 -7.5  2. ]  Hessian (fark):
 [[-40.  10.   0.]
 [ 10. -20.   0.]
 [  0.   0. -20.]]
x_hat = [ 0.25 -0.25  0.1 ];  D(x_hat) = 52.6000 (1e-3) = 0.0526; |D| >= 0.03? True
kenar: tr = -60.0, det = 700.0, tr^2/det = 5.1429, eşik (r+1)^2/r = 12.1 -> geçer mi? True
kenar örneği diag(-40,-2): tr^2/det = 22.0500 -> geçer mi? False
parabol: kutu 5, komşular (6, 10, 8): ofset 0.1667, açı 51.67 derece
üç doğrusal ağırlıklar: {(1, 2, 4): 0.21, (1, 2, 5): 0.07, (1, 3, 4): 0.315, (1, 3, 5): 0.105, (2, 2, 4): 0.09, (2, 2, 5): 0.03, (2, 3, 4): 0.135, (2, 3, 5): 0.045}  toplam 1.0
kırpma: v = [0.9 0.3 0.3 0.1], kırpılmış = [0.2 0.2 0.2 0.1], norm 0.3606, yeniden normalleştirilmiş = [0.5547 0.5547 0.5547 0.2774]
oran testi: d1=0.3, d2=0.45, oran 0.6667 -> 0.8 ile kabul? True
oran testi: d1=0.4, d2=0.44, oran 0.9091 -> 0.8 ile kabul? False
RootSIFT: ||sqrt(a)-sqrt(b)||^2 = 0.1351; 2 - 2*sum(sqrt(ab)) = 0.1351; Bhattacharyya katsayısı 0.9325

=== 4. NumPy ile DoG piramidi ===
box.png (223, 324); oktav sayısı 8; oktav boyları [(446, 648), (223, 324), (111, 162), (55, 81), (27, 40), (13, 20), (6, 10), (3, 5)]
ek sigma (artımlı): [1.6    1.2263 1.545  1.9466 2.4525 3.09  ] ; toplam sigma: [1.6    2.0159 2.5398 3.2    4.0317 5.0797]
2x büyütme: NumPy - cv2.resize en büyük fark 0.00e+00
Gauss piramidi (0-255 ölçeği): NumPy - OpenCV en büyük fark 9.16e-05 (eşik 1e-2); süre NumPy 163 ms

=== 5. Uç değer arama ve eleme (NumPy) ile cv2.SIFT ===
eşik floor(0.5*0.04/3*255) = 1 (0-255 ölçeğinde DoG)
26 komşu uç değer adayı: 1214; iyileştirmede: {'kenar': 370, 'yakınsamadı': 151, 'dışarı': 125, 'kabul': 488, 'kontrast': 56, 'det<=0': 24}
kabul edilen konum 488; yönelimle anahtar nokta 605; birden çok yön alan konum %23.2 (en çok 4 yön); süre 0.23 s
cv2.SIFT_create().detect: 604 anahtar nokta; en küçük yanıt 0.01345 (eşik 0.04/3 = 0.01333)
NumPy tekrarsız nokta (konum, boy, açı aynı olanlar bir sayılır): 603 (OpenCV ikizleri siler)
NumPy noktalarının OpenCV'de karşılığı (konum < 0.01 px, boy < 0.01 px, açı < 1 derece): %100.0; OpenCV noktalarının NumPy'de karşılığı %99.8 (eşik %95)
histogram düzgünleştirmesi kapalı: 605 nokta; OpenCV'de karşılığı %36.2
contrastThreshold=0.04 (|D| eşiği 0.0133): 604 nokta
contrastThreshold=0.09 (|D| eşiği 0.0300): 372 nokta
edgeThreshold=5: 456 nokta
edgeThreshold=10: 604 nokta
edgeThreshold=1e+09: 992 nokta
şekil aşamaları: aday 1214, kontrast sonrası 858, kenar sonrası konum 488

=== 6. NumPy ile 128 boyutlu tanımlayıcı ve cv2.SIFT ===
604 nokta: kosinüs benzerliği medyan 1.00000, en küçük 0.99999, %100.0'i > 0.99 (eşik: medyan > 0.99)
aynı tam sayı olan bileşen oranı %99.9; en büyük mutlak fark 1
cv2 tanımlayıcı normu: en küçük 510.60, en büyük 513.69 (512 x birim vektör, tamsayıya yuvarlanmış)
cv2 tanımlayıcı en büyük bileşen 216 = 0.422 x 512 (kırpma eşiği 0.2 x 512 = 102.4)
kırpmadan önce: noktaların %100.0'inde en az bir bileşen > 0.2; kırpılan bileşen oranı %5.09
en baskın noktada: en büyük bileşen 0.674; kırpınca norm 0.635; yeniden normalleştirince en büyük 0.315
I -> 0.6 I + 40 (aynı noktalar): kosinüs medyan 1.0000, en küçük 0.9998 (fark yalnız uint8 yuvarlamasından)

=== 7. Sentetik Gauss lekesi: bulunan boyut ===
s0=3.0: merkezdeki nokta (80.24, 80.24), size 5.293 -> sigma = size/2 = 2.646; kuram s0/sqrt(k) = 2.673 (bulanıklığı hesaba katınca sqrt(s0^2 - 0.5^2)/sqrt(k) = 2.635)
s0=6.0: merkezdeki nokta (80.24, 80.24), size 10.647 -> sigma = size/2 = 5.324; kuram s0/sqrt(k) = 5.345 (bulanıklığı hesaba katınca sqrt(s0^2 - 0.5^2)/sqrt(k) = 5.327)

=== 8. Tekrarlanabilirlik: ölçek değişimi (graf1.png) ===
ölçek 0.5: 2665 ve 1094 nokta; tekrarlanabilirlik 0.349 (küçük kümeye göre 0.849)
ölçek 0.75: 2665 ve 1931 nokta; tekrarlanabilirlik 0.552 (küçük kümeye göre 0.761)
ölçek 1.5: 2665 ve 2634 nokta; tekrarlanabilirlik 0.655 (küçük kümeye göre 0.662)

=== 9. Eşleme: box.png ve box_in_scene.png ===
nokta sayısı: box 604, sahne 969
referans homografi: oran 0.7 ile 73 eşleşme, RANSAC iç değer 71
strateji                            eşleşme  doğru   oran
en yakın komşu (NN)                     604     93  0.154
NN + karşılıklı                         260     88  0.338
NN + oran < 0.8                          94     79  0.840
NN + oran < 0.7                          73     71  0.973
NN + oran < 0.8 + karşılıklı             84     76  0.905
FLANN (5 ağaç, 50 denetim): en yakın komşunun BF ile aynı olma oranı 0.783; oran < 0.8 eşleşme 96, doğru 80
veritabanı 44573 tanımlayıcı; 604 sorgu; BF 304.8 ms; oran < 0.8 geçen sorgu 76
  FLANN checks=  16:    6.3 ms; tam NN bulma oranı: hepsi 0.341, oran testini geçenler 0.776
  FLANN checks=  50:   18.1 ms; tam NN bulma oranı: hepsi 0.551, oran testini geçenler 0.961
  FLANN checks= 200:   60.8 ms; tam NN bulma oranı: hepsi 0.745, oran testini geçenler 0.987
  FLANN checks= 800:  261.8 ms; tam NN bulma oranı: hepsi 0.924, oran testini geçenler 1.000

=== 10. Bilinen dönüşüm: graf1 -> döndür 30 derece, ölçek 0.6 (+ gürültü) ===
graf1 2665 nokta, hedef 1713 nokta; NN doğru 938, yanlış 1727
oran < 0.6: doğrunun %89.4'i kalır, yanlışın %99.5'i elenir; kalanlarda doğruluk 0.991
oran < 0.7: doğrunun %92.3'i kalır, yanlışın %97.2'i elenir; kalanlarda doğruluk 0.947
oran < 0.8: doğrunun %94.1'i kalır, yanlışın %92.3'i elenir; kalanlarda doğruluk 0.869
oran < 0.9: doğrunun %96.6'i kalır, yanlışın %73.9'i elenir; kalanlarda doğruluk 0.668
RootSIFT L2 normları: en küçük 1.000000, en büyük 1.000000
denetim: ||r1-r2||^2 = 1.216687, 2 - 2 sum sqrt(p q) = 1.216687
oran < 0.7: SIFT 866 doğru / 914; RootSIFT 883 doğru / 907
oran < 0.8: SIFT 883 doğru / 1016; RootSIFT 907 doğru / 996
yalnız NN: SIFT 938 doğru, RootSIFT 961 doğru
box çifti, oran < 0.8: SIFT 79 doğru / 94; RootSIFT 83 doğru / 94

=== 11. Tuzaklar ===
float32 girdi: (-5:Bad argument) image is empty or has incorrect depth (!=CV_8U) in function 'detectAndCompute'
crossCheck + knnMatch(k=2): (-215:Assertion failed) K == 1 && update == 0 && mask.empty() in function 'batchDistance'
crossCheck=True ile match: 1066 eşleşme (karşılıklı denetimin hazır biçimi)
NORM_L2SQR: ilk uzaklık 121493.0 = L2^2 (121493.0); oran < 0.8 ile 1328, oran < 0.64 ile 1016 (L2 ile oran < 0.8: 1016)
ikinci komşu birinciyle aynı konumda (çok yönlü nokta): 26 sorgu; bunlardan doğru olup oranla elenen 3

PNG: 0009_olcek_secimi.png, 0009_dog_piramidi.png, 0009_eslesme.png, 0009_oran_testi.png
toplam süre 12.0 s
```

**Doğrulama özeti.**

- **1-2. bölüm:** ısı denkleminin iki tarafı 6,07×10⁻¹⁰ içinde eşit. Leke ölçeği 4,0000 (kuram 4); DoG 3,5635 (kuram 3,5636).
- **3. bölüm:** **x̂** = (0,25; −0,25; 0,1), *D*(**x̂**) = 0,0526, tr²/det = 5,1429 ve 22,05, parabol 51,67°, ağırlık toplamı 1, kırpma ve RootSIFT sayıları elle örnekle aynı.
- **4. bölüm:** 2 kat büyütme farkı 0; Gauss piramidi farkı 9,16×10⁻⁵ gri düzey (eşik 10⁻²).
- **5. bölüm:** NumPy 605 nokta üretti; iki aday aynı noktaya yakınsadığı için 2'si ikizdir, tekrarsız 603. OpenCV ikizleri siler ve 604 nokta verir. NumPy noktalarının %100'ü, OpenCV noktalarının %99,8'i (603/604) karşılığını buldu (eşik %95). Ortak olmayan tek OpenCV noktası büyük olasılıkla bir eşik sınırındadır (OpenCV türevleri `float32`, NumPy `float64` hesaplar). Elenme dökümü: 1214 aday → 151 yakınsamadı, 125 dışarı, 56 kontrast, 24 det ≤ 0, 370 kenar → 488 konum → 605 yönlü nokta.
- **6. bölüm:** 604 tanımlayıcıda kosinüs medyanı 1,00000, en küçüğü 0,99999 (eşik 0,99); bileşenlerin %99,9'u aynı tam sayı, en büyük fark 1.
- **7. bölüm:** *s*₀ = 3 ve 6 için bildirilen *σ* 2,646 ve 5,324; kuram (girdi bulanıklığı 0,5 varsayımıyla) 2,635 ve 5,327.
- **9-10. bölüm:** oran 0,8: doğruların %94,1'i kalır, yanlışların %92,3'ü elenir (LOWE: %95'ten fazlası ve %90; doğru kaybı %5,9 ile LOWE sınırının biraz üstünde). FLANN `checks=50`: oran testini geçen sorgularda tam NN oranı 0,961.

![box.png için bir oktavın Gauss ve DoG katmanları ve eleme aşamaları](gorsel/k1-sek-05.png)

*Şekil 5. Üst: `box.png`'nin 1. oktavının (asıl çözünürlük) altı Gauss katmanı. Orta: beş DoG katmanı (kırmızı artı, mavi eksi). Alt: bütün oktavlardaki adaylar (1214), iyileştirme, kontrast ve det > 0 elemesinden sonra (858), kenar elemesinden sonra (487 ayrı konum; iki aday aynı noktaya yakınsadığı için 488'den bir eksik). Kenar elemesi yazının çizgileri üzerindeki noktaları temizler (LOWE Şekil 5 ile karşılaştır: 832 → 729 → 536).*

![box.png ile box_in_scene.png arasında oran testinden geçen eşleşmeler](gorsel/k1-sek-06.png)

*Şekil 6. `box.png` → `box_in_scene.png`, oran < 0,8: 94 eşleşme, 79 doğru (yeşil), 15 yanlış (kırmızı). "Doğru" ölçütü: oran 0,7 ve RANSAC ile kestirilen referans homografiye göre 5 piksel (RANSAC ve homografi Ders 0011-0012'de). Nesne dönmüş, küçülmüş ve kısmen örtülü. Referans aynı eşleşmelerden kestirildi; oran 0,7 satırı (0,973) bu yüzden iyimser. Yansız ölçüm Bölüm 10'daki bilinen dönüşümle yapılır.*

![Doğru ve yanlış eşleşmelerin d1/d2 oran dağılımı](gorsel/k1-sek-07.png)

*Şekil 7. Bilinen dönüşümle (graf1, 30° dönme, 0,6 ölçek, gürültü *σ* = 3) en yakın komşu oranının dağılımı. Doğru eşleşmeler 0,1-0,4'te, yanlışlar 0,85-1,0'da toplanır. LOWE Şekil 11 ile aynı iki tepeli biçim; bu dönüşüm daha kolay olduğu için (LOWE: 40 000 noktalık veritabanı, 30° derinlik dönmesi; burada düzlemsel dönüşüm) doğru tepesi daha solda.*

**Tekrarlanabilirlik (8. bölüm).** `graf1.png` 0,5 ölçekte: asıl görüntünün 2665 noktasının %34,9'u yeniden bulundu. Küçük görüntüde yalnız 1094 nokta var; küçük kümeye göre oran 0,849. Küçültme ince ölçekli noktaları siler; kalanlar büyük oranda yeniden bulunur. 0,75'te 0,552 (0,761); 1,5'te 0,655 (0,662).

### Sık yapılan hatalar

**Hata 1: LOWE'un 0,03 eşiğini contrastThreshold'a yazmak.** Belirti: nokta sayısı beklenenden çok fazla. Neden: OpenCV eşiği *s*'ye böler: `contrastThreshold=0.03` etkin olarak 0,01 demektir. Varsayılan 0,04 bile LOWE'dan gevşektir (0,0133). Düzeltme: LOWE'un 0,03'ü için `contrastThreshold=0.09` (kod: 604 yerine 372 nokta).

**Hata 2: Oran testini kare uzaklıkla yapmak.** Belirti: oran testi beklenenden çok eşleşme geçirir. Neden: `NORM_L2SQR` ya da elle yazılmış ‖*a* − *b*‖² kare uzaklık verir; *d*₁²/*d*₂² < 0,8, *d*₁/*d*₂ < 0,894 demektir. Kod: aynı veride 1016 yerine 1328 eşleşme. Düzeltme: `NORM_L2` kullan ya da kare uzaklıkta eşiği 0,8² = 0,64 yap (kod: 1016, aynı).

**Hata 3: crossCheck=True ile knnMatch.** Belirti: `(-215:Assertion failed) K == 1 && ...` hatası. Neden: OpenCV'nin hazır karşılıklı denetimi yalnız *k* = 1 ile çalışır; oran testi *k* = 2 ister. Düzeltme: oran testini `knnMatch(k=2)` ile yap; karşılıklı denetimi ters yönde bir `match` ile kendin uygula (kodun 9. bölümü).

**Hata 4: KeyPoint.size'ı yarıçap ya da σ sanmak.** Belirti: noktanın çevresinden kesilen yama iki kat büyük; ölçek oranları ya da tekrarlanabilirlik yanlış. Neden: OpenCV `size` alanına çapı yazar: size = 2*σ*. Ayrıca bildirilen *σ* DoG'nin alt Gauss'unun ölçeğidir; lekenin gerçek *σ*'sından yaklaşık √*k* = 1,12 kat küçüktür (kod 7. bölüm). Düzeltme: *σ* = size/2; oranlarda iki görüntüde aynı tanımı kullan.

**Hata 5: [0, 1] float görüntü vermek.** Belirti: `image is empty or has incorrect depth (!=CV_8U)`. Neden: OpenCV SIFT yalnız 8 bitlik girdi kabul eder (5.1.0'da denendi). Ham 16 bitlik ya da float görüntüyü kendin 0-255'e ölçeklersen eşikler o ölçeğe göre çalışır. Düzeltme: `cv2.normalize` ya da bilinen aralıkla `uint8`'e çevir; çok karanlık görüntüde önce gamayı düzelt (Ders 0003), yoksa kontrast eşiği noktaların çoğunu siler.

**Hata 6: Çok yönlü noktaların oran testini bozması.** Belirti: belirgin bir köşe hiç eşleşmez. Neden: aynı konumda iki yönlü iki nokta vardır; hedefte ikinci en yakın komşu, birincinin ikizidir; oran 1'e yaklaşır. LOWE ikinci komşunun başka bir nesneden gelmesini ister. Kod: bilinen dönüşümlü çiftte 26 sorguda ikinci komşu birinciyle aynı konumda; bunların 3'ü doğru olduğu hâlde elendi. Düzeltme: ikinci komşuyu, konumu birinciden en az 1-2 piksel uzak olanlar arasından seç.

**Hata 7: OpenCV tanımlayıcısını birim vektör sanmak.** Belirti: mutlak uzaklık eşiği (ör. 0,3) hiç eşleşme geçirmez; kosinüs benzerliği yerine iç çarpım 260 000 gibi sayılar verir. Neden: OpenCV tanımlayıcısı 512 ile ölçeklenmiş tam sayılardır (norm 510-514). Düzeltme: oran testi ölçekten bağımsızdır, onu kullan; mutlak eşik gerekiyorsa önce ‖**v**‖ ile böl. RootSIFT'te L1 normalleştirmeyi unutma; yalnız karekök almak birim norm vermez.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Gauss lekesinde (*s*₀ = 5) `σ^γ∇^2 L` yanıtının merkezdeki tepesi *γ* = 2 için hangi *σ*'dadır?

a) *σ* = 5/√2

b) Tepe yoktur; yanıt tekdüze azalır

c) *σ* = 5

d) *σ* = 5√2

**Soru 2.** Oktav başına *s* = 4 ara ölçek isteniyor. Oktavda kaç Gauss katmanı ve kaç DoG katmanı gerekir?

a) 4 Gauss, 3 DoG

b) 7 Gauss, 6 DoG

c) 6 Gauss, 5 DoG

d) 5 Gauss, 4 DoG

**Soru 3.** Bir noktada *D*ₓₓ = −30, `D_yy = −3`, `D_xy = 0` (birim önemsiz). *r* = 10 ile ne olur?

a) Kabul: tr²/det = 3,3 < 12,1

b) Atılır: determinant negatif

c) Kabul: oran tam 10, eşikte kalır

d) Atılır: tr²/det = 12,1, koşul katı küçüktür

**Soru 4.** Görüntünün bütün piksel değerleri *I* → 0,5*I* + 30 dönüştürülüyor (doygunluk yok). Aynı anahtar noktadaki SIFT tanımlayıcısına ne olur?

a) Değişmez: gradyan 0,5 ile çarpılır, 30 kaybolur; birim normalleştirme 0,5'i siler

b) Her bileşen yarıya iner

c) Her bileşene 30 eklenir

d) 0,2 kırpması yüzünden yön dağılımı değişir

**Soru 5.** 50 000 tanımlayıcılık veritabanında FLANN (`checks=50`) bütün sorguların yalnız yarısında tam en yakın komşuyu buluyor. Oran testli bir hat için bu neden çoğu zaman sorun değildir?

a) FLANN yanlış bulduğunda oran her zaman 1'den büyük çıkar

b) FLANN tam en yakın komşuyu yalnız doğru eşleşmelerde kaçırır

c) Oran testini geçen sorgularda en yakın komşu ikinciden belirgin yakındır; yaklaşık arama onu neredeyse her zaman bulur

d) Oran testi FLANN'ın ağaçlarını yeniden kurar

### Kendin yap

1. ***s* = 2 ile piramit.** Kodda `S = 2` yap. (a) *k*, toplam *σ* ve artımlı *σ* değerlerini önce elle hesapla. (b) DoG ile LoG yaklaşığının göreli hatası ne olur? (c) NumPy dedektörü ile `cv2.SIFT_create(nOctaveLayers=2)` yine aynı noktaları verir mi? Nokta sayısı nasıl değişir? **Cevap:**  (a) `k = 2^(1/2) = 1,4142`. Gauss katmanı *s* + 3 = 5: toplam *σ* 1,6; 2,2627; 3,2; 4,5255; 6,4. Artımlı: *σ*₀*k*ⁱ⁻¹√(*k*² − 1) = *σ*₀*k*ⁱ⁻¹·1: 1,6; 2,2627; 3,2; 4,5255. (b) Kodun 1. bölümü *k* = √2'yi zaten yazar: 0,545; log-orta nokta yaklaşığıyla 0,031. (c) Karşılaştırma işlevi `S`'yi kullandığı için OpenCV tarafına da `nOctaveLayers=2` ver; eşleşme oranı yine %95'in üstünde olmalı. Kontrast eşiği *T*/*s* olduğundan *s* = 2'de etkin eşik 0,02'ye çıkar, ölçek örneklemesi seyrekleşir: nokta sayısı düşer (LOWE Şekil 3'ün ikinci grafiği). Bu makinede denendi: NumPy 488 nokta (tekrarsız 480), OpenCV 480; iki yönde de %100 eşleşme; nokta sayısı 604'ten 480'e düştü. Ayrıca `contrastThreshold=0.04*2/3` ile eşiği sabit tutup yalnız örneklemenin etkisini ayır.
2. **Tanımlayıcı boyutu.** `tanimlayici` fonksiyonunu *d* = 2 ve *d* = 5 için çalıştır (OpenCV karşılaştırmasını kapat). Bilinen dönüşümlü çiftte (10. bölüm) oran < 0,8 ile doğru eşleşme sayısını karşılaştır. Beklentin nedir? **Cevap:**  *d* = 2: 32 boyut; ayırt edicilik düşer, oran testini geçen doğru eşleşme azalır. *d* = 5: 200 boyut; dış hücreler merkezden uzak, kayıt hatasına duyarlı; bu dönüşümde (yalnız dönme ve ölçek, düzlemsel) kazanç küçük olur ya da hiç olmaz. LOWE Şekil 8'de 50° eğik bakışta en iyi 4×4×8'dir; daha kolay durumlarda 5×5 biraz daha iyi olabilir (LOWE s. 16). İskelet: `for k_ in kp1:` içinde `tanimlayici(gp1[o+1][kat], pt, aci, sigma, d=D)`; `gp1` için `piramit(graf1)` ve `piramit(hedef)`; noktaları OpenCV'den al (`sift.detect`), tanımlayıcıyı kendin hesapla, sonra `bf.knnMatch` ve `dogru2`'deki ölçüt. Normalleştirme ve kırpma *d*'den bağımsızdır; 512 çarpanı değişmez.
3. **Oran testinin olasılık yorumu.** *d*₁, *d*₂ yanlış eşleşmede iki bağımsız ilgisiz tanımlayıcıya uzaklık olsun. 128 boyutta, bileşenleri bağımsız ve eşit varyanslı varsay. *d*²'nin göreli standart sapması boyutla nasıl ölçeklenir? Bundan *d*₁/*d*₂'nin neden 1'e yakın toplandığını çıkar. Sonra kodda yanlış eşleşmelerin *d*₁'ini ve *d*₂'sini yazdırıp göreli std'lerini ölç. **Cevap:**  *d*² = Σᵢ₌₁¹²⁸(*a*ᵢ − *b*ᵢ)²: 128 bağımsız terimin toplamı. Ortalama 128*μ*, varyans 128*v* (terim ortalaması *μ*, varyansı *v*). Göreli std √(128*v*)/128*μ* = (1/√(128))√*v*/*μ*: boyutun karekökü ile küçülür. *d* = √(*d*²) için göreli std yaklaşık yarısıdır (*δ*√*x* ≈ *δx*/2√*x*). Uzaklıklar dar bir bantta toplanır; en küçük iki uzaklığın oranı 1'e yakındır. Gerçek tanımlayıcılar bağımsız değildir (komşu kutular ilintili, 0,2 kırpması); etkin boyut daha küçüktür, bant daha geniştir. Şekil 7'de yanlışların yoğunluğu 0,85-1,0 arasındadır. Ölçüm: `d1 = np.array([m.distance for m, _ in knn2])[~dogru2]`; göreli std `d1.std() / d1.mean()`; aynısını `d2` için yap.

**Medium yazısı fikri.** Başlık: "SIFT'i NumPy ile yazdım, OpenCV ile nokta nokta aynı çıktı". Üç şekil: (1) Şekil 4: neden *σ*² ve DoG'nin *s*₀/√*k* tepesi; (2) Şekil 5: 1214 adaydan 488 konuma eleme dökümü; (3) Şekil 7: oran testinin iki tepeli dağılımı ve LOWE'un %90/%5 iddiasının 2026'da yeniden ölçümü.

## Konu 2: ORB ve ikili tanımlayıcılar

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0006).** FAST-9 bir pikseli hangi koşulla köşe sayar? FAST ölçeğe ve dönmeye değişmez mi?

**Soru 2 (Ders 0009).** SIFT tanımlayıcısı kaç boyutlu, hangi türde ve hangi uzaklıkla eşlenir? Lowe oran testi neyi ölçer?

**Soru 3 (Ders 0007).** Bir görüntüyü küçültmeden önce neden düzgünleştiririz? Gauss piramidinde düzeyler arası oran nedir?

### Neden gerekli

SIFT (Ders 0009) doğru ama pahalıdır. Bir kareden 1 000 SIFT noktası çıkarmak bu makinede 45-145 ms sürer (kod 12. bölüm; makine yüküne bağlı). Her tanımlayıcı 512 bayttır. 25 FPS'lik bir IP kamerada kare bütçesi 40 ms'dir. Görsel odometri ve SLAM her karede yüzlerce noktayı bir önceki kareyle ve haritayla eşler. Bu iş için daha ucuz bir tanımlayıcı gerekir.

- **İkili tanımlayıcı (binary descriptor).** Yamayı 256 bitlik bir diziye çevirir: 32 bayt. Her bit iki pikselin parlaklık karşılaştırmasıdır. Uzaklık, farklı bitlerin sayısıdır.
- **Hamming uzaklığı (Hamming distance).** İki tanımlayıcının XOR'unda 1 olan bitleri sayar. İşlemcinin `popcount` komutu 64 biti tek adımda sayar. 256 bit dört komutla biter.
- **ORB (Oriented FAST and Rotated BRIEF).** FAST köşelerine piramitle ölçek, yoğunluk merkeziyle yön ekler. BRIEF testlerini bu yöne göre döndürür ve testleri veriden seçer. ORB-SLAM ailesi (ORB-SLAM, ORB-SLAM2, ORB-SLAM3) bu tanımlayıcıyla izleme, harita eşleme ve döngü kapatma yapar (ORBS3 §II).

Kod varsayılan olarak OpenCV örnek videosu `vtest.avi`'yi (768×576, sabit kamera) ve örnek görüntüleri kullanır: `building.jpg`, `lena.jpg` ve diğerleri. Böylece çıktı her makinede aynı karelerden gelir. Kendi kameranla ölçmek için kodu `--kamera` ile çalıştır: 11. bölüm bilgisayar kamerasından 100 kare okur ve kare başına ms ile eşleşme sayısını aynı biçimde basar. Doğrulamada bilinen dönüşüm (sentetik dönme ve ölçek) tercih edilir; gerçek karşılığı biliriz.

**Kaynak durumu.** ORB ve BRIEF makaleleri bu dizinin kaynak listesinde yok; ORB makalesi indirilemedi. Bu yüzden ORB'nin ayrıntılarını iki yolla kuruyoruz: (1) OpenCV belgesi ve OpenCV 5.1.0'ın gözlenen davranışı. Kod, ORB'nin nokta seçimini, düzey payını ve yönelim açısını NumPy ile birebir yeniden üretir (Bölüm 4-6). (2) Szeliski §4.1: ANMS, yönelim, eşleme stratejileri ve LSH. Makaleye özgü sayıları (eğitim kümesi boyu, eşik değeri) kullanmıyoruz; rBRIEF'i kendi küçük eğitim kümemizde kuruyoruz.

### Sezgi

Bir yamayı tanımlamanın en ucuz yolu soru sormaktır: "Şu piksel bu pikselden koyu mu?" Cevap bir bittir. 256 soru 256 bit eder. Aynı yer başka bir karede görünürse soruların çoğu aynı cevabı alır. Başka bir yerde cevaplar yazı tura gibi rastgele dağılır. Şekil 1 üç soruyu ve iki tanımlayıcının karşılaştırılmasını gösterir.

![BRIEF testleri ve Hamming uzaklığı](gorsel/k2-sek-01.png)

*Şekil 1. Solda BRIEF: düzgünleştirilmiş yamada üç nokta çifti. Her çift bir bit üretir: birinci nokta ikinciden koyuysa 1. Sağda iki tanımlayıcının ilk baytı (elle örnekteki *a* ve *b*): XOR farklı bitleri 1 yapar; popcount onları sayar. Hamming uzaklığı 2.*

İki sorun kalır. Birincisi dönme: görüntü dönerse aynı piksel çiftleri başka içeriğe denk gelir ve bitler değişir. ORB, her noktaya bir yön verir ve soruları o yöne göre döndürür. Yönü yamanın "ağırlık merkezi" verir: parlak piksellerin ortalama konumu merkezden hangi yöne kaymışsa yön odur (Şekil 2). İkincisi ölçek: ORB görüntüyü 1,2 oranıyla küçülterek 8 düzeyli bir piramit kurar ve her düzeyde aynı işi yapar.

Hız nereden gelir? Tespit FAST'tir (Ders 0006): birkaç karşılaştırma. Yön 749 pikselin iki ağırlıklı toplamıdır. Tanımlayıcı 512 piksel okumasıdır. Eşleme XOR ve popcount'tur. Hiçbir adımda gradyan histogramı ya da kayan noktalı vektör yoktur.

### Matematik: adım adım

**Gösterim.** *I*(*x*, *y*) gri görüntü; *x* sütun (sağa artar), *y* satır (aşağı artar). Açılar atan2(*y*, *x*) ile ölçülür; *y* aşağı arttığı için pozitif açı ekranda saat yönüdür. Tanımlayıcı *a* ∈ {0, 1}ⁿ, *n* = 256. ⊕ bit düzeyinde XOR. `d_H` Hamming uzaklığı. *p* düzgünleştirilmiş yama, *S* yama kenarı (31 piksel), *r* = 15 yönelim dairesinin yarıçapı. *R*θ = `[[cos θ, −sin θ], [sin θ, cos θ]]` dönme matrisi. *s* piramit oranı, *q* = 1/*s*, `n_düz` piramit düzey sayısı (`nlevels`), `n_tab` LSH tablo sayısı, *N* istenen nokta sayısı. Φ standart normal dağılım fonksiyonu. Metinde ondalık ayırıcı virgüldür; kod çıktısında noktadır.

#### 1. İkili tanımlayıcı ve Hamming uzaklığı

![Türetme kartı: 1. İkili tanımlayıcı ve Hamming uzaklığı](gorsel/k2-tur-01.png)

*Türetme kartı: İkili tanımlayıcı ve Hamming uzaklığı (adımlar numaralı).*

#### 2. BRIEF: rastgele piksel çifti testleri

![Türetme kartı: 2. BRIEF: rastgele piksel çifti testleri](gorsel/k2-tur-02.png)

*Türetme kartı: BRIEF: rastgele piksel çifti testleri (adımlar numaralı, sonuç kutusu en altta).*

#### 3. FAST köşelerinin Harris yanıtıyla sıralanması

FAST (Ders 0006) hızlıdır ama skoru "köşelik" ölçmez: çemberdeki farkın büyüklüğünü ölçer. Kıvrık ya da kalın kenarlarda da yanıt verir. ORB bu yüzden FAST'i yalnız aday üretici olarak kullanır ve adayları Harris yanıtıyla sıralar. OpenCV 5.1.0'da her düzey için adımlar (kod 4. bölümde birebir yeniden kuruldu):

![Türetme kartı: 3. FAST köşelerinin Harris yanıtıyla sıralanması](gorsel/k2-tur-03.png)

*Türetme kartı: FAST köşelerinin Harris yanıtıyla sıralanması (adımlar numaralı).*

Neden önce 2*N*ₗ? Harris yalnız adaylarda hesaplanır; bütün görüntüde hesaplamaktan ucuzdur. Kod (`building.jpg`, 0. düzey): 3 913 FAST noktasından kenar şeridi sonrası 3 225 kalır; 222 aday; 109 seçilir. NumPy seçimi OpenCV ile aynı 109 noktayı verir; yanıtta en büyük göreli fark 3·10⁻⁷ (float32 yuvarlama). Kenar şeridinden sonra kalan 3 225 FAST noktasının %10,3'ünde *R* < 0: Harris'e göre kenar. FAST sıralaması ile Harris sıralamasının Spearman ilintisi 0,739; ilk 109'da yalnız 79 ortak nokta var. Harris'le sıralama sonucu gerçekten değiştirir.

#### 4. Piramit ile ölçek

![Türetme kartı: 4. Piramit ile ölçek](gorsel/k2-tur-04.png)

*Türetme kartı: Piramit ile ölçek (adımlar numaralı).*

#### 5. Yoğunluk merkezi ile yönelim

![Yoğunluk merkezi ve yönelim açısı, 90 derece döndürmede açının 90 derece artması](gorsel/k2-sek-02.png)

*Şekil 2. Elle örnekteki yama (ölçekli çizim). Mavi bölge parlak (100), geri kalan koyu (20). *C*: yoğunluk merkezi; turuncu ok merkezden *C*'ye giden yön, *θ* = atan2(*m*₀₁, *m*₁₀). Yama saat yönünde 90° dönünce moment vektörü de 90° döner ve açı tam 90° artar. Sabit 20 değeri momentlere katkı vermez; çünkü dairede Σ *x* = Σ *y* = 0.*

![Türetme kartı: 5. Yoğunluk merkezi ile yönelim](gorsel/k2-tur-05.png)

*Türetme kartı: Yoğunluk merkezi ile yönelim (adımlar numaralı).*

#### 6. Yönlendirilmiş BRIEF

![Türetme kartı: 6. Yönlendirilmiş BRIEF](gorsel/k2-tur-06.png)

*Türetme kartı: Yönlendirilmiş BRIEF (adımlar numaralı).*

#### 7. rBRIEF: ilintisi azaltılmış test seçimi

![Türetme kartı: 7. rBRIEF: ilintisi azaltılmış test seçimi](gorsel/k2-tur-07.png)

*Türetme kartı: rBRIEF: ilintisi azaltılmış test seçimi (adımlar numaralı).*

#### 8. ORB parametreleri

![Tablo](gorsel/k2-tab-01.png)

#### 9. Izgara ile düzgün nokta dağılımı

![Türetme kartı: 9. Izgara ile düzgün nokta dağılımı](gorsel/k2-tur-08.png)

*Türetme kartı: Izgara ile düzgün nokta dağılımı (adımlar numaralı).*

#### 10. Kaba kuvvet Hamming eşleme ve çapraz denetim

![Türetme kartı: 10. Kaba kuvvet Hamming eşleme ve çapraz denetim](gorsel/k2-tur-09.png)

*Türetme kartı: Kaba kuvvet Hamming eşleme ve çapraz denetim (adımlar numaralı).*

#### 11. LSH ile yaklaşık eşleme

Kaba kuvvet *N*₁*N*₂ ile büyür. Milyonlarca tanımlayıcılık bir veritabanında her sorgu için hepsine bakmak pahalıdır (SZ §4.1.3, s. 232). Konuma duyarlı karma (locality sensitive hashing, LSH) yakın tanımlayıcıları aynı kovaya koyar; sorgu yalnız kendi kovasındakilere bakar (SZ s. 233).

![Türetme kartı: 11. LSH ile yaklaşık eşleme](gorsel/k2-tur-10.png)

*Türetme kartı: LSH ile yaklaşık eşleme (adımlar numaralı).*

![LSH aday olma olasılığının Hamming uzaklığına göre değişimi](gorsel/k2-sek-03.png)

*Şekil 3. `P_(aday) (d) = 1 − (1 − p_k (d))^(n_tab)`, *p**k*(*d*) = C(256 − *d*, *k*)/C(256, *k*). Tek tablo (mavi) yakın çiftleri de kaçırır. Tablo sayısını artırmak eğriyi yukarı iter (turuncu). *k*'yı artırmak eğriyi dikleştirir: uzak çiftlerin çarpışması düşer (yeşil). İyi bir ayar, doğru eşleşme uzaklıklarında (*d* ≲ 40) yüksek, rastgele uzaklıklarda (*d* ≈ 128) sıfıra yakın olasılık verir.*

#### 12. CPU bütçesinde karar

![Türetme kartı: 12. CPU bütçesinde karar](gorsel/k2-tur-11.png)

*Türetme kartı: CPU bütçesinde karar (adımlar numaralı).*

#### 13. SIFT'e göre doğruluk ve hız ödünleşimi

Kod 12. bölüm `building.jpg`'yi bilinen dönme ve ölçekle dönüştürür. Gerçek konumdan 3 pikselden yakın eşleşme doğru sayılır. Çapraz denetimli kaba kuvvet eşleme, iki yöntemde de en çok 1 000 nokta.

![Tablo](gorsel/k2-tab-02.png)

- **Doğruluk.** SIFT her durumda daha doğrudur. Fark ölçek değişiminde büyür (0,5'te 0,610'a karşı 0,829): ORB'nin ölçeği kesikli düzeylerle sınırlıdır (Bölüm 4), SIFT'inki sürekli iyileştirilir.
- **Hız.** ORB bu çalıştırmada 13,1 kat hızlıdır; makine yükü değişince oran değişir (önceki bir çalıştırmada 10,9 ms'ye karşı 45,4 ms, 4,2 kat; başka birinde SIFT 145 ms). Eşleme ORB'de 3,4 ms, SIFT'te 12,6 ms (1 000 × 1 000).
- **Seçim.** Video hızında izleme, SLAM ve gömülü CPU: ORB. Az sayıda, farklı ölçek ve bakıştan çekilmiş görüntü (SfM, panorama, nesne tanıma): SIFT. Ara yol: ORB ile aday, geometrik doğrulama (RANSAC, Ders 0011) ile ayıklama.

### Elle örnek

#### Adım 1: Hamming uzaklığı (2 bayt)

- *a* = 10110010 01101100, *b* = 10011010 11100100.
- Birinci bayt XOR: 10110010 ⊕ 10011010 = 00101000. İki bit farklı.
- İkinci bayt XOR: 01101100 ⊕ 11100100 = 10001000. İki bit farklı.
- `d_H = 2 + 2 = 4`. Arama tablosu, `np.bitwise_count` ve `cv2.norm(NORM_HAMMING)` da 4 verir.

#### Adım 2: 7×7 yamada yoğunluk merkezi (*r* = 3)

Yama değeri 20; *u* ≥ 1 ve *v* ≤ 0 olan pikseller 100 (*u* sütun, *v* satır, merkez (0, 0), *v* aşağı artar). OpenCV kuralıyla *r* = 3 için *u*ₘₐₓ = (3, 3, 2, 1).

![Formül: I = \begin{pmatrix} 20&20&20&20&100&100&100\\ 20&20&20&20&100&100&100\\ 20&20&20&20&100&100&100\\ 20&20&20&20&100&100&100\\ 20&20&20&20&20&20&20\\ 20&20&20&20&20&20&20\\ 20&20&20&20&20&20&20 \end{pmatrix} \quad (\text{satır } v = -3, \dots, 3)](gorsel/k2-form-01.png)

- **Daire.** *v* = 0: |*u*| ≤ 3, 7 piksel. *v* = ±1: 7'şer. *v* = ±2: |*u*| ≤ 2, 5'er. *v* = ±3: |*u*| ≤ 1, 3'er. Toplam 7 + 14 + 10 + 6 = 37.
- **Dairedeki parlak pikseller.** *v* = 0: *u* = 1, 2, 3. *v* = −1: *u* = 1, 2, 3. *v* = −2: *u* = 1, 2. *v* = −3: *u* = 1. Toplam 9.
- **Yöntem.** *I* = 20 + 80·**1**[parlak]. Sabit 20'nin katkısı: `20 Σ_D u = 0` ve `20 Σ_D v = 0` (simetri). Öyleyse *m*₁₀ = 80 Σₚₐᵣₗₐₖ *u*, *m*₀₁ = 80 Σₚₐᵣₗₐₖ *v*.
- Σₚₐᵣₗₐₖ *u* = (1 + 2 + 3) + (1 + 2 + 3) + (1 + 2) + 1 = 6 + 6 + 3 + 1 = 16.
- Σₚₐᵣₗₐₖ *v* = 3·0 + 3·(−1) + 2·(−2) + 1·(−3) = 0 − 3 − 4 − 3 = −10.
- *m*₀₀ = 20·37 + 80·9 = 740 + 720 = 1460. *m*₁₀ = 80·16 = 1280. *m*₀₁ = 80·(−10) = −800.
- Merkez *C* = (1280/1460, −800/1460) = (0,8767; −0,5479): sağa ve yukarı.
- *θ* = atan2(−800, 1280) = −arctan(0,625) = −32,0054°, yani 327,9946°.
- **90° döndürme.** Yama saat yönünde 90° döner: (*u*, *v*) → (−*v*, *u*). Moment vektörü de döner: *R*₉₀(1280, −800)ᵀ = (800, 1280)ᵀ. *θ*′ = atan2(1280, 800) = 57,9946° = 327,9946° + 90° − 360°.
- **Işık değişimi.** 0,5 *I* + 40: *m*₁₀ = 0,5·1280 + 40·0 = 640, *m*₀₁ = −400. *θ* aynı: 327,9946°.

#### Adım 3: dört testlik BRIEF ve yönlendirme

- Test 1: *p*(−2, 0) = 20, *p*(2, 0) = 100; 20 < 100 → 1.
- Test 2: *p*(0, −2) = 20 (*u* = 0 parlak değil), *p*(0, 2) = 20; 20 < 20 yanlış → 0.
- Test 3: *p*(1, −1) = 100, *p*(−1, 1) = 20; → 0.
- Test 4: *p*(−1, −2) = 20, *p*(2, −1) = 100; → 1.
- Bitler (1, 0, 0, 1). Bayt 1·2⁰ + 0·2¹ + 0·2² + 1·2³ = 9.
- **Döndürülmüş yamada yönsüz test.** Aynı noktalar 90° dönmüş yamada (0, 1, 0, 0) verir: bayt 2. Dört bitten üçü değişti.
- **Yönlendirilmiş test.** Test noktaları da 90° döner: (*x*, *y*) → (−*y*, *x*). Yeni çiftler: ((0, −2), (0, 2)), ((2, 0), (−2, 0)), ((1, 1), (−1, −1)), ((2, −1), (1, 2)). Döndürülmüş yamada bitler yine (1, 0, 0, 1), bayt 9. Bölüm 6, adım 3'ün sayısal hâli.

#### Adım 4: piramit payı

- *N* = 500, *s* = 1,2, `n_düz = 8`. *q* = 0,833333, *q*⁸ = 0,232568.
- *n*₀ = 500·0,166667/0,767432 = 108,5873.
- Ham dizi: 108,59; 90,49; 75,41; 62,84; 52,37; 43,64; 36,37; 30,30.
- İlk yedisi yuvarlanır: 109, 90, 75, 63, 52, 44, 36; toplam 469. Son düzey 500 − 469 = 31 (30,30 değil).
- Toplam piksel oranı (1 − *q*¹⁶)/(1 − *q*²) = 3,0957.

#### Adım 5: LSH olasılığı

- *n* = 256, *k* = 12, `n_tab = 6`, *d* = 40. Yerine koyarak: (216/256)¹² = 0,84375¹² = 0,1302. Yerine koymadan: C(216, 12)/C(256, 12) = 0,1239.
- `P_(aday) = 1 − (1 − 0,1239)^6 = 1 − 0,8761^6 = 0,5479`.
- *d* = 128: *p* = 0,000186; `P_(aday) = 0,00112`.

#### Adım 6: kodla denetim

Kodun 1. bölümü her ara sonucu basar: Hamming 4 (dört yol ve `cv2.norm`); *m*₀₀ = 1460, *m*₁₀ = 1280, *m*₀₁ = −800, *θ* = 327,9946°; döndürülmüş yamada 57,9946°; bitler (1, 0, 0, 1), (0, 1, 0, 0), (1, 0, 0, 1); paylar 109, …, 31; LSH 0,547858.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-4/kod/0010_orb_ikili.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0010_orb_ikili.py`. Yalnız CPU, yaklaşık iki dakika. Kamera ile: `... 0010_orb_ikili.py --kamera`. Tohum sabit (`default_rng(0)`, `cv2.setRNGSeed(0)`); süreler dışında iki çalıştırmanın sayıları aynıdır (LSH deneme satırları da tohuma bağlıdır). Ortam: Python 3.12, NumPy 2.5.5, OpenCV contrib 5.1.0, Matplotlib. Girdi: `asama-4/veri/opencv/` altındaki `building.jpg`, `vtest.avi`, `lena.jpg` ve rBRIEF için diğer örnekler; dosya yoksa kod indirme adresini yazar. Windows konsolunda Türkçe karakter için `PYTHONIOENCODING=utf-8` ile çalıştır.

**Yardımcı fonksiyonlar.**

- `hamming_bit`, `hamming_tablo`, `hamming_bitcount`: tek çift için üç yol (bitleri açıp sayma; XOR + 256'lık tablo; XOR + `np.bitwise_count`).
- `hamming_matris(A, B)`: bütün çiftler. 32 baytı dört `uint64` sözcük olarak görür (`view`), XOR'u yayınlar (broadcast), `bitwise_count` ile sayar. Bellek için 256 satırlık bloklarla çalışır.
- `karsilikli_en_yakin(D)`: çapraz denetim, Bölüm 10.
- `daire_sinir(r)`, `daire_ofsetleri(r)`: OpenCV'nin *u*ₘₐₓ tablosu ve dairedeki (*u*, *v*) listesi, Bölüm 5 adım 7.
- `ic_acilar(I, xs, ys)`: her nokta için 749 pikseli tek dizinlemeyle toplar; *m*₁₀ = değer·*u*, *m*₀₁ = değer·*v* iki matris-vektör çarpımıdır.
- `orb_piramidi`: her düzey bir öncekinden `INTER_LINEAR_EXACT`; `harris_noktada`: 9×9 komşuluktan 7×7 Sobel ve *M*; `en_iyiyi_tut`: OpenCV'nin `retainBest` kuralı (eşitler kalır); `duzey_paylari`: Bölüm 4 adım 3-4.
- `yonlu_yamalar`: `c + R_θ (u, v)` noktalarında iki doğrusal örnekleme; *θ* = 0 yönsüz yama verir. `gauss_ciftleri`, `nokta_testleri`: BRIEF. `pencere_toplamlari`: integral görüntüyle 729 alt pencere toplamı (Ders 0005). `bit_istatistigi`: |*μ* − 0,5|, varyans, ortalama |*ρ*|, özdeğer yayılımı.
- `izgara_orb`, `doluluk`: Bölüm 9'un sade sürümü ve hücre sayımı. `ms_olc`: ısınma + tekrar; medyan ve p95.

**Bölümler ve doğrulama eşikleri.**

1. Elle örnek: bütün ara sonuçlar.
2. Hamming: dört NumPy yolu ve `cv2.norm` aynı; `BFMatcher` en yakın uzaklığı ile NumPy en küçüğü arasında fark (eşik: 0); Binom(256, ½) ortalama ve std; süre.
3. BRIEF gürültü: ölçülen çevrilme oranı ile bağımsız ve ilintili kuram.
4. FAST + Harris: NumPy seçimi ile cv2.ORB 0. düzey noktaları (eşik: 109/109 ortak).
5. Piramit: formül payı ile cv2.ORB düzey sayıları (eşik: aynı).
6. Yoğunluk merkezi: 500 noktada NumPy açısı ile cv2.ORB açısı (eşik: 0,01°); ışık değişimi; 90°'de açı ve tanımlayıcı (eşik: Hamming 0); 37° döndürmede hata dağılımı.
7. BRIEF ile ORB dönmede: en yakın komşunun doğru olma oranı.
8. rBRIEF: açgözlü seçim, dört tanımlayıcının bit istatistikleri, lena 30° eşlemesi.
9. Eşleme: NumPy karşılıklı en yakın komşu ile `BFMatcher(crossCheck)` (eşik: aynı küme); LSH olasılığı deney ve kuram; FLANN LSH bulma oranı.
10. Parametre taraması, çözünürlük, ızgara.
11. Video: 100 kare, kare başına ms ve eşleşme sayısı. Varsayılan kaynak `vtest.avi`; `--kamera` ile bilgisayar kamerası (kare önce okunur, süre yalnız ORB ve eşlemedir; kamera açılmazsa `vtest.avi`'ye döner). Bu makinede kamera yok; aşağıdaki çıktı `vtest.avi`'dendir.
12. SIFT ile ORB: bilinen dönüşümde doğru eşleşme oranı ve süre.

Kodun tamamı:

```
"""Ders 0010 — ORB ve ikili tanımlayıcılar.

Bölümler:
  1. Elle örnek: Hamming (2 bayt), 7x7 yamada yoğunluk merkezi, dört testlik BRIEF, LSH olasılığı, piramit payı
  2. Hamming uzaklığı: dört NumPy yolu, cv2.norm ve BFMatcher ile eşitlik; rastgele bitlerde Binom(256, 1/2);
     bellek ve süre (Hamming ile 128 boyutlu float L2)
  3. BRIEF ve düzgünleştirme: gürültüde bit çevrilme oranı, kuram ve ölçüm
  4. FAST + Harris: ORB'nin 0. düzey seçimini NumPy ile birebir kurma
  5. Piramit: düzey başına nokta payı (geometrik dizi) ve toplam piksel oranı
  6. Yoğunluk merkezi: NumPy açısı ile cv2.ORB açısı; dönme ve ışık değişimi; 90 derecede tanımlayıcı eşitliği
  7. Dönmeye dayanıklılık: BRIEF (yönsüz) ile ORB (yönlü) eşleme oranı
  8. rBRIEF: açgözlü test seçimi; BRIEF, yönlendirilmiş BRIEF, rBRIEF ve OpenCV ORB'nin bit istatistikleri
  9. Eşleme: NumPy karşılıklı en yakın komşu ile BFMatcher(crossCheck); LSH çarpışma olasılığı; FLANN LSH
 10. ORB parametreleri ve CPU bütçesi (vtest.avi), ızgara ile düzgün dağılım
 11. Video: kare başına ms ve eşleşme sayısı (varsayılan vtest.avi; --kamera ile bilgisayar kamerası)
 12. SIFT ile ORB: bilinen homografide doğru eşleşme oranı ve süre
Görüntüler OpenCV örnekleridir (building.jpg, vtest.avi ve diğerleri). 11. bölüm "--kamera" ile
bilgisayar kamerasından 100 kare okur; kamera açılmazsa vtest.avi'ye döner.
Yalnız CPU, yaklaşık iki dakika. Tohum sabit.
"""
import math
import sys
import time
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
cv2.setRNGSeed(0)
np.set_printoptions(precision=4, suppress=True, linewidth=120)


def oku(ad, renk=False):
    yol = VERI / ad
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{ad}")
    return cv2.imread(str(yol), cv2.IMREAD_COLOR if renk else cv2.IMREAD_GRAYSCALE)


def video_kareleri(n):
    yol = VERI / "vtest.avi"
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi")
    cap = cv2.VideoCapture(str(yol))
    kareler = []
    while len(kareler) < n:
        ok, k = cap.read()
        if not ok:
            break
        kareler.append(cv2.cvtColor(k, cv2.COLOR_BGR2GRAY))
    cap.release()
    return kareler


def kamera_kareleri(n, aygit=0):
    """--kamera: bilgisayar kamerasından n gri kare; kamera açılmazsa boş liste."""
    cap = cv2.VideoCapture(aygit)
    kareler = []
    while cap.isOpened() and len(kareler) < n:
        ok, k = cap.read()
        if not ok:
            break
        kareler.append(cv2.cvtColor(k, cv2.COLOR_BGR2GRAY))
    cap.release()
    return kareler


def baslik(s):
    print(f"\n=== {s} ===")


def ms_olc(f, isinma=3, tekrar=30):
    """Isınma + tekrar; medyan ve p95 (ms)."""
    for _ in range(isinma):
        f()
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t)), float(np.percentile(t, 95))


# ---------------------------------------------------------------- Hamming
POPCOUNT_TABLO = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_bit(a, b):
    """Tanım: bitleri aç, farklı olanları say."""
    return int(np.count_nonzero(np.unpackbits(a) != np.unpackbits(b)))


def hamming_tablo(a, b):
    """XOR + 256'lık arama tablosu (bayt başına bir okuma)."""
    return int(POPCOUNT_TABLO[np.bitwise_xor(a, b)].sum())


def hamming_bitcount(a, b):
    """XOR + np.bitwise_count (NumPy 2; işlemcinin popcnt komutu)."""
    return int(np.bitwise_count(np.bitwise_xor(a, b)).sum())


def hamming_matris(A, B, blok=256):
    """Bütün çiftler: (n1, 32) ve (n2, 32) uint8 -> (n1, n2) uzaklık.
    32 bayt = 4 tane uint64 sözcük; her çift için 4 XOR + 4 popcount + 3 toplama."""
    A64 = np.ascontiguousarray(A).view(np.uint64)
    B64 = np.ascontiguousarray(B).view(np.uint64)
    D = np.empty((len(A), len(B)), dtype=np.int32)
    for i in range(0, len(A), blok):
        x = np.bitwise_xor(A64[i:i + blok, None, :], B64[None, :, :])
        D[i:i + blok] = np.bitwise_count(x).sum(-1, dtype=np.int32)
    return D


def karsilikli_en_yakin(D):
    """Çapraz denetim: i'nin en yakını j ve j'nin en yakını i ise (i, j) tutulur."""
    j_of_i = D.argmin(1)
    i_of_j = D.argmin(0)
    i = np.arange(D.shape[0])
    tut = i_of_j[j_of_i] == i
    return i[tut], j_of_i[tut]


# ---------------------------------------------------------------- yoğunluk merkezi
def daire_sinir(r):
    """OpenCV ORB'nin umax tablosu: v satırında |u| <= umax[v].
    Önce yuvarlama, sonra 45 derece çevresinde simetri düzeltmesi (orb.cpp)."""
    vmax = int(math.floor(r * math.sqrt(2.0) / 2 + 1))
    vmin = int(math.ceil(r * math.sqrt(2.0) / 2))
    umax = [0] * (r + 2)
    for v in range(vmax + 1):
        umax[v] = int(round(math.sqrt(r * r - v * v)))
    v0 = 0
    for v in range(r, vmin - 1, -1):
        while umax[v0] == umax[v0 + 1]:
            v0 += 1
        umax[v] = v0
        v0 += 1
    return umax[:r + 1]


def daire_ofsetleri(r):
    umax = daire_sinir(r)
    u, v = [], []
    for vv in range(-r, r + 1):
        d = umax[abs(vv)]
        for uu in range(-d, d + 1):
            u.append(uu)
            v.append(vv)
    return np.array(u), np.array(v)


def ic_acilar(I, xs, ys, r=15):
    """Yoğunluk merkezi açısı (derece, [0, 360)), y aşağı.
    m10 = sum u I, m01 = sum v I (daire içinde); theta = atan2(m01, m10)."""
    u, v = daire_ofsetleri(r)
    xs = np.asarray(xs, dtype=np.int64)
    ys = np.asarray(ys, dtype=np.int64)
    deger = I[ys[:, None] + v[None, :], xs[:, None] + u[None, :]].astype(np.float64)
    m10 = deger @ u
    m01 = deger @ v
    return np.degrees(np.arctan2(m01, m10)) % 360.0, m10, m01


# ---------------------------------------------------------------- ORB piramidi ve Harris
def orb_piramidi(img, s=1.2, n_duz=8):
    """OpenCV ORB gibi: her düzey bir öncekinden INTER_LINEAR_EXACT ile küçültülür;
    boyut round(w / s^l)."""
    P = [img]
    for l in range(1, n_duz):
        olc = s ** l
        boy = (int(round(img.shape[1] / olc)), int(round(img.shape[0] / olc)))
        P.append(cv2.resize(P[-1], boy, interpolation=cv2.INTER_LINEAR_EXACT))
    return P


def harris_noktada(I, xs, ys, blok=7, k=0.04):
    """ORB'nin HarrisResponses'ı: 7x7 kutu pencerede ölçeksiz 3x3 Sobel;
    sonuç (4 * blok * 255)^-4 ile ölçeklenir."""
    I = I.astype(np.float64)
    r = blok // 2
    d = np.arange(-r - 1, r + 2)                       # 9x9 komşuluk
    xs = np.asarray(xs)[:, None, None]
    ys = np.asarray(ys)[:, None, None]
    p = I[ys + d[None, :, None], xs + d[None, None, :]]   # (n, 9, 9)
    sag, sol = p[:, :, 2:], p[:, :, :-2]
    alt, ust = p[:, 2:, :], p[:, :-2, :]
    Ix = (sag[:, :-2] + 2 * sag[:, 1:-1] + sag[:, 2:]) - (sol[:, :-2] + 2 * sol[:, 1:-1] + sol[:, 2:])
    Iy = (alt[:, :, :-2] + 2 * alt[:, :, 1:-1] + alt[:, :, 2:]) - (ust[:, :, :-2] + 2 * ust[:, :, 1:-1] + ust[:, :, 2:])
    a = (Ix * Ix).sum((1, 2))
    b = (Iy * Iy).sum((1, 2))
    c = (Ix * Iy).sum((1, 2))
    olcek = 1.0 / (4 * blok * 255.0)
    return (a * b - c * c - k * (a + b) ** 2) * olcek ** 4


def en_iyiyi_tut(yanit, n):
    """KeyPointsFilter::retainBest: n'inci en büyük yanıta eşit olanlar da kalır."""
    if n >= len(yanit):
        return np.arange(len(yanit))
    esik = np.sort(yanit)[::-1][n - 1]
    return np.flatnonzero(yanit >= esik)


def duzey_paylari(N, s, n_duz):
    """OpenCV ORB: n_0 = N (1 - q) / (1 - q^n_duz), q = 1/s; her düzey q ile çarpılır;
    son düzey kalan payı alır."""
    q = 1.0 / s
    n = N * (1 - q) / (1 - q ** n_duz)
    pay, kalan = [], N
    for _ in range(n_duz - 1):
        p = int(round(n))
        pay.append(p)
        kalan -= p
        n *= q
    pay.append(max(kalan, 0))
    return pay


# ---------------------------------------------------------------- yamalar ve test kümeleri
def yonlu_yamalar(G, xs, ys, acilar_derece, r=15):
    """(2r+1)x(2r+1) yama: G'den c + R(theta) (u, v) noktalarında iki doğrusal örnekleme.
    theta = 0 verilirse yönsüz yama çıkar. Sonuç (n, 31, 31) float32."""
    d = np.arange(-r, r + 1, dtype=np.float64)
    U, V = np.meshgrid(d, d)                           # U sütun (x), V satır (y)
    t = np.radians(np.asarray(acilar_derece, dtype=np.float64))[:, None, None]
    c, s = np.cos(t), np.sin(t)
    X = np.asarray(xs, dtype=np.float64)[:, None, None] + c * U - s * V
    Y = np.asarray(ys, dtype=np.float64)[:, None, None] + s * U + c * V
    x0 = np.floor(X).astype(np.int64)
    y0 = np.floor(Y).astype(np.int64)
    ax, ay = X - x0, Y - y0
    G = G.astype(np.float32)
    v00 = G[y0, x0]
    v01 = G[y0, x0 + 1]
    v10 = G[y0 + 1, x0]
    v11 = G[y0 + 1, x0 + 1]
    return ((1 - ay) * ((1 - ax) * v00 + ax * v01) + ay * ((1 - ax) * v10 + ax * v11)).astype(np.float32)


def gauss_ciftleri(n, r=15, S=31, rng=rng):
    """BRIEF G II: x, y ~ N(0, S^2/25), yamaya kırpılır, tam sayıya yuvarlanır."""
    P = np.rint(rng.normal(0.0, S / 5.0, size=(n, 4))).astype(np.int64)
    return np.clip(P, -r, r)                           # (x1, y1, x2, y2)


def nokta_testleri(yamalar, ciftler, r=15):
    """bit_i = [p(x1, y1) < p(x2, y2)]; ciftler merkez göreli."""
    x1, y1, x2, y2 = (ciftler[:, i] + r for i in range(4))
    return yamalar[:, y1, x1] < yamalar[:, y2, x2]      # (n, 256) bool


def pencere_toplamlari(yamalar, w=5):
    """Her yama için 5x5 alt pencere toplamları; sol üst köşe 0..26 -> (n, 27*27)."""
    n, h, _ = yamalar.shape
    C = np.zeros((n, h + 1, h + 1), dtype=np.float64)
    C[:, 1:, 1:] = yamalar.cumsum(1).cumsum(2)
    k = h - w + 1
    S = C[:, w:, w:] - C[:, :k, w:] - C[:, w:, :k] + C[:, :k, :k]
    return S.reshape(n, k * k)


def bit_istatistigi(B):
    """B: (n, 256) 0/1. Ortalamanın 0,5'ten sapması, ortalama |ilinti|,
    özdeğer yayılımı (ilk 10 bileşenin payı ve %90 için gereken bileşen)."""
    B = B.astype(np.float64)
    m = B.mean(0)
    C = np.cov(B, rowvar=False)
    sd = np.sqrt(np.clip(np.diag(C), 1e-12, None))
    R = C / np.outer(sd, sd)
    iu = np.triu_indices(B.shape[1], 1)
    ev = np.sort(np.linalg.eigvalsh(C))[::-1]
    pay = np.cumsum(ev) / ev.sum()
    return dict(sapma=float(np.abs(m - 0.5).mean()), varyans=float(np.diag(C).mean()),
                ilinti=float(np.abs(R[iu]).mean()), ilk10=float(pay[9]),
                k90=int(np.searchsorted(pay, 0.90) + 1), ev=ev, m=m)


def anahtar_noktalar_ve_yamalar(img, orb, r=15):
    """ORB noktaları; her nokta için düzey görüntüsünde (7x7, sigma 2 düzgünleştirilmiş)
    yönlü ve yönsüz 31x31 yama. Döner: yonlu, yonsuz, tanımlayıcılar."""
    kp, des = orb.detectAndCompute(img, None)
    P = orb_piramidi(img, orb.getScaleFactor(), orb.getNLevels())
    yonlu, yonsuz, dd = [], [], []
    for l in range(orb.getNLevels()):
        sec = [i for i, k in enumerate(kp) if k.octave == l]
        if not sec:
            continue
        olc = orb.getScaleFactor() ** l
        xs = np.array([int(round(kp[i].pt[0] / olc)) for i in sec])
        ys = np.array([int(round(kp[i].pt[1] / olc)) for i in sec])
        ac = np.array([kp[i].angle for i in sec])
        G = cv2.GaussianBlur(P[l], (7, 7), 2, borderType=cv2.BORDER_REFLECT_101)
        yonlu.append(yonlu_yamalar(G, xs, ys, ac, r))
        yonsuz.append(yonlu_yamalar(G, xs, ys, np.zeros(len(sec)), r))
        dd.append(des[sec])
    return np.concatenate(yonlu), np.concatenate(yonsuz), np.concatenate(dd)


# ================================================================ 1. Elle örnek
baslik("1. Elle örnek")
a = np.array([0b10110010, 0b01101100], dtype=np.uint8)
b = np.array([0b10011010, 0b11100100], dtype=np.uint8)
x = np.bitwise_xor(a, b)
print("a     =", " ".join(f"{v:08b}" for v in a))
print("b     =", " ".join(f"{v:08b}" for v in b))
print("a^b   =", " ".join(f"{v:08b}" for v in x), " popcount bayt:", POPCOUNT_TABLO[x].tolist())
print("Hamming: bit =", hamming_bit(a, b), " tablo =", hamming_tablo(a, b),
      " bitwise_count =", hamming_bitcount(a, b), " cv2.norm =", int(cv2.norm(a, b, cv2.NORM_HAMMING)))

print("\n7x7 yama, r = 3 daire; değer 20, parlak bölge (u >= 1, v <= 0) 100")
r3 = 3
print("umax (r=3) =", daire_sinir(r3), " (r=15) =", daire_sinir(15))
u3, v3 = daire_ofsetleri(r3)
print("daire piksel sayısı r=3:", len(u3), " r=15:", len(daire_ofsetleri(15)[0]))
yama = np.full((7, 7), 20.0)
for vv in range(-3, 4):
    for uu in range(-3, 4):
        if uu >= 1 and vv <= 0:
            yama[vv + 3, uu + 3] = 100.0
print(yama.astype(int))
ici = yama[v3 + 3, u3 + 3]
parlak = ici == 100
print("daire içinde parlak piksel:", int(parlak.sum()), " sum u (parlak) =", int(u3[parlak].sum()),
      " sum v (parlak) =", int(v3[parlak].sum()), " sum u (tüm daire) =", int(u3.sum()))
m00 = ici.sum()
m10 = (u3 * ici).sum()
m01 = (v3 * ici).sum()
th, _, _ = ic_acilar(yama, [3], [3], r=3)
print(f"m00 = {m00:.0f}, m10 = {m10:.0f}, m01 = {m01:.0f}, merkez = ({m10/m00:.4f}, {m01/m00:.4f}), "
      f"theta = {th[0]:.4f} derece")
yama90 = cv2.rotate(yama, cv2.ROTATE_90_CLOCKWISE)
th90, a10, a01 = ic_acilar(yama90, [3], [3], r=3)
print(f"saat yönünde 90 derece döndürülmüş yama: m10 = {a10[0]:.0f}, m01 = {a01[0]:.0f}, theta = {th90[0]:.4f}"
      f"  (beklenen {(th[0] + 90) % 360:.4f})")
thab, b10, b01 = ic_acilar(0.5 * yama + 40, [3], [3], r=3)
print(f"0.5 I + 40: m10 = {b10[0]:.0f}, m01 = {b01[0]:.0f}, theta = {thab[0]:.4f}")

print("\nDört testlik BRIEF (düzgünleştirme yok): bit_i = [p(x1) < p(x2)], bayt = sum 2^i bit_i")
ciftler4 = np.array([[-2, 0, 2, 0], [0, -2, 0, 2], [1, -1, -1, 1], [-1, -2, 2, -1]])


def dort_test(p, C):
    bitler = [int(p[y1 + 3, x1 + 3] < p[y2 + 3, x2 + 3]) for x1, y1, x2, y2 in C]
    return bitler, sum(bt << i for i, bt in enumerate(bitler))


for (x1, y1, x2, y2) in ciftler4:
    print(f"  ({x1:2d},{y1:2d}) -> {yama[y1+3, x1+3]:.0f}   ({x2:2d},{y2:2d}) -> {yama[y2+3, x2+3]:.0f}")
bt, bayt = dort_test(yama, ciftler4)
print("bitler (özgün yama):", bt, " bayt =", bayt)
bt90, bayt90 = dort_test(yama90, ciftler4)
print("bitler (90 derece döndürülmüş yama, yönsüz):", bt90, " bayt =", bayt90)
# yönlendirilmiş: test noktaları da 90 derece döndürülür: (x, y) -> (-y, x)
C90 = np.stack([-ciftler4[:, 1], ciftler4[:, 0], -ciftler4[:, 3], ciftler4[:, 2]], 1)
print("döndürülmüş test çiftleri:", C90.tolist())
bts, bayts = dort_test(yama90, C90)
print("bitler (90 derece yama, yönlendirilmiş testler):", bts, " bayt =", bayts)

print("\nLSH (bit örnekleme), n = 256, k = 12 bit/anahtar, n_tab = 6 tablo")
for d in (40, 128):
    p_yaklasik = (1 - d / 256) ** 12
    p_tam = math.comb(256 - d, 12) / math.comb(256, 12)
    print(f"  d = {d:3d}: (1-d/n)^k = {p_yaklasik:.6f}, C(n-d,k)/C(n,k) = {p_tam:.6f}, "
          f"n_tab = 6: 1-(1-p)^n_tab = {1 - (1 - p_tam) ** 6:.6f}")

print("\nPiramit payı: N = 500, s = 1.2, n_duz = 8")
q = 1 / 1.2
n0 = 500 * (1 - q) / (1 - q ** 8)
print(f"q = {q:.6f}, q^8 = {q**8:.6f}, n0 = {n0:.4f}; ham diz:", [round(n0 * q ** l, 2) for l in range(8)])
print("yuvarlanmış paylar:", duzey_paylari(500, 1.2, 8))
toplam_piksel = (1 - q ** 16) / (1 - q ** 2)
print(f"toplam piksel / 0. düzey = (1 - q^16) / (1 - q^2) = {toplam_piksel:.4f}")

# ================================================================ 2. Hamming
baslik("2. Hamming uzaklığı ve popcount")
A = rng.integers(0, 256, size=(2000, 32), dtype=np.uint8)
B = rng.integers(0, 256, size=(2000, 32), dtype=np.uint8)
D_np = hamming_matris(A, B)
ornek = [(0, 0), (5, 17), (1999, 3)]
print("tek çift, dört yol:", [(hamming_bit(A[i], B[j]), hamming_tablo(A[i], B[j]), hamming_bitcount(A[i], B[j]),
                               int(D_np[i, j]), int(cv2.norm(A[i], B[j], cv2.NORM_HAMMING))) for i, j in ornek])
bf = cv2.BFMatcher(cv2.NORM_HAMMING)
knn = bf.knnMatch(A, B, k=1)
fark_bf = max(abs(m[0].distance - D_np[m[0].queryIdx].min()) for m in knn)
print(f"BFMatcher en yakın uzaklık ile NumPy satır en küçüğü arasında en büyük fark: {fark_bf} (eşik: 0)")
tum = D_np.ravel()
print(f"rastgele çiftler: ortalama {tum.mean():.3f} (kuram 128), std {tum.std():.3f} (kuram 8), "
      f"en küçük {tum.min()}, P(d <= 64) ölçülen {np.mean(tum <= 64):.2e}")
p64 = sum(math.comb(256, i) for i in range(65)) / 2 ** 256
print(f"kuram P(d <= 64) = {p64:.3e};  en yakın komşu (2000 içinden) ortalaması {D_np.min(1).mean():.2f}")
print("bellek: ORB 32 bayt; SIFT 128 x float32 =", 128 * 4, "bayt; oran", 128 * 4 // 32)
Af = rng.standard_normal((2000, 128)).astype(np.float32)
Bf = rng.standard_normal((2000, 128)).astype(np.float32)


def l2_matris():
    return (Af * Af).sum(1)[:, None] - 2 * Af @ Bf.T + (Bf * Bf).sum(1)[None, :]


A_bits = np.unpackbits(A, axis=1)
B_bits = np.unpackbits(B, axis=1)


def hamming_acik():
    return (A_bits[:, None, :] != B_bits[None, :250, :]).sum(-1)    # yalnız 250 sütun: bellek


sure = {
    "NumPy bit açarak (2000x250)": ms_olc(hamming_acik, 1, 3),
    "NumPy uint64 + bitwise_count": ms_olc(lambda: hamming_matris(A, B), 1, 5),
    "cv2.BFMatcher Hamming knn k=1": ms_olc(lambda: bf.knnMatch(A, B, k=1), 1, 5),
    "cv2.BFMatcher L2 (128 float) k=1": ms_olc(lambda: cv2.BFMatcher(cv2.NORM_L2).knnMatch(Af, Bf, k=1), 1, 5),
    "NumPy L2 matmul (128 float)": ms_olc(l2_matris, 1, 5),
}
for ad, (md, p95) in sure.items():
    print(f"  {ad:34s} medyan {md:8.2f} ms   p95 {p95:8.2f} ms")
print("(2000 x 2000 çift; 'bit açarak' satırı 2000 x 250 çifttir, 8 ile çarpılarak karşılaştırılır)")

# ================================================================ 3. BRIEF ve düzgünleştirme
baslik("3. BRIEF: gürültüde bit çevrilme oranı ve düzgünleştirme")
bina = oku("building.jpg")
orb500 = cv2.ORB_create()
kpb = [k for k in orb500.detect(bina, None) if k.octave == 0]
xs = np.array([int(k.pt[0]) for k in kpb])
ys = np.array([int(k.pt[1]) for k in kpb])
ciftler = gauss_ciftleri(256)
sigma_n = 10.0
temiz = bina.astype(np.float32)
gurultu = rng.normal(0, sigma_n, temiz.shape).astype(np.float32)
g1d = cv2.getGaussianKernel(7, 2.0)
w2 = float(((g1d @ g1d.T) ** 2).sum())
print(f"7x7 Gauss (sigma 2) ağırlık kareleri toplamı = {w2:.5f};  sürekli yaklaşık 1/(4 pi sigma^2) = "
      f"{1 / (4 * math.pi * 4):.5f}")
from math import erf


def phi(z):
    return 0.5 * (1 + erf(z / math.sqrt(2)))


for ad, duz in (("düzgünleştirme yok", False), ("7x7 Gauss sigma=2", True)):
    if duz:
        T = cv2.GaussianBlur(temiz, (7, 7), 2, borderType=cv2.BORDER_REFLECT_101)
        Nn = cv2.GaussianBlur(temiz + gurultu, (7, 7), 2, borderType=cv2.BORDER_REFLECT_101)
        sn = sigma_n * math.sqrt(w2)
    else:
        T, Nn, sn = temiz, temiz + gurultu, sigma_n
    yT = yonlu_yamalar(T, xs, ys, np.zeros(len(xs)))
    yN = yonlu_yamalar(Nn, xs, ys, np.zeros(len(xs)))
    bT = nokta_testleri(yT, ciftler)
    bN = nokta_testleri(yN, ciftler)
    olculen = float((bT != bN).mean())
    x1, y1, x2, y2 = (ciftler[:, i] + 15 for i in range(4))
    delta = yT[:, y1, x1] - yT[:, y2, x2]
    # bağımsız gürültü varsayımı: farkın gürültü std'si sqrt(2) sn; aynı pikselse çevrilme yok
    ayni = (x1 == x2) & (y1 == y2)
    kuram = np.where(ayni[None, :], 0.0,
                     np.vectorize(phi)(-np.abs(delta) / (math.sqrt(2) * sn)))
    # ilintili gürültü: düzgünleştirilmiş gürültüde iki nokta arası ilinti
    # rho(dx, dy) = sum_k w(k) w(k + d) / sum_k w(k)^2; farkın varyansı 2 sn^2 (1 - rho)
    if duz:
        w = g1d @ g1d.T
        oto = cv2.filter2D(np.pad(w, 6), -1, w, borderType=cv2.BORDER_CONSTANT)  # 19x19 öz ilinti
        oto = oto / oto[9, 9]
        dx_, dy_ = x2 - x1, y2 - y1
        rho = np.where((np.abs(dx_) <= 9) & (np.abs(dy_) <= 9),
                       oto[np.clip(dy_ + 9, 0, 18), np.clip(dx_ + 9, 0, 18)], 0.0)
    else:
        rho = np.where(ayni, 1.0, 0.0)
    std_fark = math.sqrt(2) * sn * np.sqrt(np.clip(1 - rho, 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        z_ = np.where(std_fark[None, :] > 0, -np.abs(delta) / std_fark[None, :], -np.inf)
    kuram2 = np.vectorize(phi)(z_)
    print(f"  {ad:20s}: gürültü std {sn:6.3f}; çevrilen bit oranı ölçülen {olculen:.4f}, "
          f"kuram (bağımsız gürültü) {kuram.mean():.4f}, kuram (ilintili gürültü) {kuram2.mean():.4f}; "
          f"ortalama Hamming {olculen * 256:.1f}")
print(f"nokta sayısı {len(xs)}, test sayısı 256, sigma_n = {sigma_n}")

# ================================================================ 4. FAST + Harris
baslik("4. FAST + Harris: ORB 0. düzey seçimini NumPy ile kurma (building.jpg)")
kp_cv, des_cv = orb500.detectAndCompute(bina, None)
cv0 = {(int(k.pt[0]), int(k.pt[1])): k.response for k in kp_cv if k.octave == 0}
pay = duzey_paylari(500, 1.2, 8)
fast = cv2.FastFeatureDetector_create(20, True, cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)
fk = fast.detect(bina)
H, W = bina.shape
kenar = 31
fk = [k for k in fk if kenar <= k.pt[0] < W - kenar and kenar <= k.pt[1] < H - kenar]
fy = np.array([k.response for k in fk])
aday = en_iyiyi_tut(fy, 2 * pay[0])
fx = np.array([int(fk[i].pt[0]) for i in aday])
fyy = np.array([int(fk[i].pt[1]) for i in aday])
R = harris_noktada(bina, fx, fyy)
sec = en_iyiyi_tut(R, pay[0])
bizim = {(int(fx[i]), int(fyy[i])): R[i] for i in sec}
ortak = set(bizim) & set(cv0)
gor_hata = max(abs(bizim[p] - cv0[p]) / abs(cv0[p]) for p in ortak)
print(f"FAST t=20 NMS: {len(fast.detect(bina))} nokta; kenar 31 sonrası {len(fk)}; ilk 2*{pay[0]} aday "
      f"(eşitlerle) {len(aday)}; Harris ile seçilen {len(sec)}")
print(f"cv2.ORB 0. düzey nokta sayısı {len(cv0)}; ortak {len(ortak)} (eşik: hepsi); "
      f"yanıtta en büyük göreli fark {gor_hata:.2e}")
fast_ilk = set(np.argsort(-fy[aday])[:pay[0]])
harris_ilk = set(np.argsort(-R)[:pay[0]])
print(f"FAST skoruna göre ilk {pay[0]} ile Harris'e göre ilk {pay[0]} arasında ortak: {len(fast_ilk & harris_ilk)}")
R_tum = harris_noktada(bina, np.array([int(k.pt[0]) for k in fk]), np.array([int(k.pt[1]) for k in fk]))
print(f"bütün {len(fk)} FAST noktasında Harris R < 0 (kenar benzeri): {(R_tum < 0).sum()} "
      f"(oran {(R_tum < 0).mean():.3f}); 2N aday içinde R < 0: {(R < 0).sum()} / {len(R)}")
gec = R_tum > 0
print(f"FAST skoru ile Harris R arasında Spearman sıra ilintisi (R > 0 olanlar): "
      f"{np.corrcoef(np.argsort(np.argsort(fy[gec])), np.argsort(np.argsort(R_tum[gec])))[0, 1]:.3f}")

# ================================================================ 5. Piramit
baslik("5. Piramit: düzey payları ve boyutlar")
from collections import Counter
say = Counter(k.octave for k in kp_cv)
print("formül payı   :", pay, " toplam", sum(pay))
print("cv2.ORB sayısı:", [say[l] for l in range(8)], " (eşik: aynı)")
P = orb_piramidi(bina)
print("düzey boyutları (g x y):", [f"{p.shape[1]}x{p.shape[0]}" for p in P])
olcum_oran = sum(p.size for p in P) / P[0].size
print(f"toplam piksel / 0. düzey: ölçülen {olcum_oran:.4f}, formül {toplam_piksel:.4f}; "
      f"ölçek aralığı 1.2^7 = {1.2 ** 7:.3f}; anahtar nokta boyu (size) düzeyde 31 * 1.2^l:",
      sorted({round(k.size, 2) for k in kp_cv}))

# ================================================================ 6. Yoğunluk merkezi
baslik("6. Yoğunluk merkezi: NumPy ile cv2.ORB açısı")
farklar = []
for l in range(8):
    secl = [k for k in kp_cv if k.octave == l]
    olc = 1.2 ** l
    xs_l = [int(round(k.pt[0] / olc)) for k in secl]
    ys_l = [int(round(k.pt[1] / olc)) for k in secl]
    th_l, _, _ = ic_acilar(P[l], xs_l, ys_l)
    farklar.append((np.array([k.angle for k in secl]) - th_l + 180) % 360 - 180)
farklar = np.concatenate(farklar)
print(f"{len(farklar)} nokta, 8 düzey: en büyük |fark| {np.abs(farklar).max():.4f} derece (eşik: 0.01; "
      f"OpenCV fastAtan2 yaklaşıklığı)")

# ışık değişimi
kp0 = [k for k in kp_cv if k.octave == 0]
x0s = np.array([int(k.pt[0]) for k in kp0])
y0s = np.array([int(k.pt[1]) for k in kp0])
t_a, _, _ = ic_acilar(bina.astype(np.float64), x0s, y0s)
t_b, _, _ = ic_acilar(0.5 * bina.astype(np.float64) + 40, x0s, y0s)
print(f"I -> 0.5 I + 40 (float): en büyük açı farkı {np.abs((t_a - t_b + 180) % 360 - 180).max():.2e} derece")

# 90 derece: açı ve tanımlayıcı
rot = cv2.rotate(bina, cv2.ROTATE_90_CLOCKWISE)
xr, yr = H - 1 - y0s, x0s
t_r, _, _ = ic_acilar(rot, xr, yr)
print(f"saat yönünde 90 derece: açı farkı - 90 en büyük |hata| "
      f"{np.abs((t_r - t_a - 90 + 180) % 360 - 180).max():.2e} derece")
kpo = [cv2.KeyPoint(float(x), float(y), 31.0, float(t), 0, 0, i) for i, (x, y, t) in enumerate(zip(x0s, y0s, t_a))]
kpr = [cv2.KeyPoint(float(x), float(y), 31.0, float(t), 0, 0, i) for i, (x, y, t) in enumerate(zip(xr, yr, t_r))]
ko, do_ = orb500.compute(bina, kpo)
kr, dr = orb500.compute(rot, kpr)
ido = {k.class_id: i for i, k in enumerate(ko)}
idr = {k.class_id: i for i, k in enumerate(kr)}
ortak_id = sorted(set(ido) & set(idr))
hd = np.array([hamming_bitcount(do_[ido[c]], dr[idr[c]]) for c in ortak_id])
print(f"ORB tanımlayıcı, özgün ve 90 derece döndürülmüş: {len(hd)} nokta; Hamming = 0 olan {np.sum(hd == 0)}, "
      f"en büyük {hd.max()}")

# keyfi açı: 37 derece
c = (W / 2, H / 2)
aci = 37.0
Mr = cv2.getRotationMatrix2D(c, -aci, 1.0)            # OpenCV: pozitif açı ekranda saat yönü tersi
bina37 = cv2.warpAffine(bina, Mr, (W, H), flags=cv2.INTER_LINEAR)
p37 = (Mr @ np.vstack([x0s, y0s, np.ones(len(x0s))])).T
icte = (p37[:, 0] > 20) & (p37[:, 0] < W - 21) & (p37[:, 1] > 20) & (p37[:, 1] < H - 21)
t37, _, _ = ic_acilar(bina37, np.rint(p37[icte, 0]), np.rint(p37[icte, 1]))
hata37 = (t37 - t_a[icte] - aci + 180) % 360 - 180
print(f"{aci:.0f} derece döndürme (iki doğrusal ara değerleme): {icte.sum()} nokta, |hata| medyan "
      f"{np.median(np.abs(hata37)):.2f}, %90 {np.percentile(np.abs(hata37), 90):.2f}, en büyük "
      f"{np.abs(hata37).max():.2f} derece")
_, m10_a, m01_a = ic_acilar(bina.astype(np.float64), x0s[icte], y0s[icte])
gen = np.hypot(m10_a, m01_a)
kucuk = gen < np.percentile(gen, 25)
print(f"  merkez vektörü kısa olan çeyrekte |hata| medyan {np.median(np.abs(hata37[kucuk])):.2f}, "
      f"uzun üç çeyrekte {np.median(np.abs(hata37[~kucuk])):.2f} derece")

# ================================================================ 7. BRIEF ile ORB dönmede
baslik("7. Dönme: BRIEF (yönsüz) ile ORB (yoğunluk merkezi + yönlü test)")
brief = cv2.xfeatures2d.BriefDescriptorExtractor_create(32, False)
orb1000 = cv2.ORB_create(1000)
kp1 = [k for k in orb1000.detect(bina, None) if k.octave == 0]
x1s = np.array([k.pt[0] for k in kp1])
y1s = np.array([k.pt[1] for k in kp1])
t1, _, _ = ic_acilar(bina, x1s.astype(int), y1s.astype(int))
donme_sonuc = {}
for aci in (0, 15, 30, 45, 90, 180):
    M = cv2.getRotationMatrix2D(c, -aci, 1.0)
    w_img = cv2.warpAffine(bina, M, (W, H), flags=cv2.INTER_LINEAR)
    p = (M @ np.vstack([x1s, y1s, np.ones(len(x1s))])).T
    pr = np.rint(p).astype(int)
    ic = (pr[:, 0] > 40) & (pr[:, 0] < W - 41) & (pr[:, 1] > 40) & (pr[:, 1] < H - 41)
    idx = np.flatnonzero(ic)
    tw, _, _ = ic_acilar(w_img, pr[idx, 0], pr[idx, 1])
    kA = [cv2.KeyPoint(float(x1s[i]), float(y1s[i]), 31.0, float(t1[i]), 0, 0, int(i)) for i in idx]
    kB = [cv2.KeyPoint(float(pr[i, 0]), float(pr[i, 1]), 31.0, float(tw[j]), 0, 0, int(i)) for j, i in enumerate(idx)]
    sonuc = []
    for ad, ext in (("BRIEF", brief), ("ORB", orb500)):
        ka, da = ext.compute(bina, kA)
        kb, db = ext.compute(w_img, kB)
        ida = {k.class_id: i for i, k in enumerate(ka)}
        idb = {k.class_id: i for i, k in enumerate(kb)}
        ort = sorted(set(ida) & set(idb))
        Da = da[[ida[o] for o in ort]]
        Db = db[[idb[o] for o in ort]]
        Dm = hamming_matris(Da, Db)
        dogru = float(np.mean(Dm.argmin(1) == np.arange(len(ort))))
        sonuc.append((ad, len(ort), dogru, float(np.median(np.diag(Dm)))))
    donme_sonuc[aci] = sonuc
    print(f"  {aci:3d} derece: " + "   ".join(f"{ad}: n={n}, en yakın doğru {d:.3f}, doğru çift Hamming medyan {h:.0f}"
                                          for ad, n, d, h in sonuc))

# ================================================================ 8. rBRIEF
baslik("8. rBRIEF: açgözlü test seçimi ve bit istatistikleri")
egitim_ad = ["building.jpg", "fruits.jpg", "baboon.jpg", "messi5.jpg", "sudoku.png", "graf1.png", "box_in_scene.png"]
sinama_ad = ["lena.jpg", "aloeL.jpg", "left01.jpg", "box.png"]
orb_y = cv2.ORB_create(1000)
Ey, Eys = [], []
for ad in egitim_ad:
    y, ys_, _ = anahtar_noktalar_ve_yamalar(oku(ad), orb_y)
    Ey.append(y)
Ey = np.concatenate(Ey)
Sy, Sys, Sd = [], [], []
for ad in sinama_ad:
    y, ys_, d = anahtar_noktalar_ve_yamalar(oku(ad), orb_y)
    Sy.append(y); Sys.append(ys_); Sd.append(d)
Sy, Sys, Sd = np.concatenate(Sy), np.concatenate(Sys), np.concatenate(Sd)
print(f"eğitim yaması {len(Ey)} ({len(egitim_ad)} görüntü), sınama yaması {len(Sy)} ({len(sinama_ad)} görüntü)")

k27 = 27
konum = np.array([(i // k27, i % k27) for i in range(k27 * k27)])      # (satır, sütun) sol üst
ii, jj = np.triu_indices(k27 * k27, 1)
ortusmez = (np.abs(konum[ii, 0] - konum[jj, 0]) >= 5) | (np.abs(konum[ii, 1] - konum[jj, 1]) >= 5)
M_tum = int(ortusmez.sum())
print(f"5x5 alt pencere: {k27}x{k27} = {k27*k27} konum; çift sayısı {len(ii)}; örtüşmeyen çift M = {M_tum}")
aday_i = rng.choice(np.flatnonzero(ortusmez), size=50000, replace=False)
ti, tj = ii[aday_i], jj[aday_i]
egitim_alt = Ey[rng.choice(len(Ey), size=min(3000, len(Ey)), replace=False)]
SE = pencere_toplamlari(egitim_alt)
bitE = SE[:, ti] < SE[:, tj]                                           # (n, 50000)
ort = bitE.mean(0)
sira = np.argsort(np.abs(ort - 0.5), kind="stable")
Z = (bitE - ort) / np.sqrt(np.clip(ort * (1 - ort), 1e-12, None))        # standartlaştırılmış bitler
Z = Z.astype(np.float32)
n_e = len(SE)
esik = 0.2
while True:
    secilen = [sira[0]]
    taranan = 1
    for t in sira[1:]:
        taranan += 1
        z = Z[:, t]
        r_ = np.abs(Z[:, secilen].T @ z) / n_e
        if r_.max() < esik:
            secilen.append(t)
            if len(secilen) == 256:
                break
    if len(secilen) == 256:
        break
    print(f"  eşik {esik:.2f}: yalnız {len(secilen)} test; eşik artırılır")
    esik += 0.05
print(f"açgözlü seçim: eşik {esik:.2f}, taranan aday {taranan}, seçilen 256; "
      f"seçilenlerde |ortalama - 0.5| en büyük {np.abs(ort[secilen] - 0.5).max():.4f}")

ciftler_g = gauss_ciftleri(256)
SS = pencere_toplamlari(Sy)
varyant = {
    "BRIEF (yönsüz yama)": nokta_testleri(Sys, ciftler_g),
    "yönlendirilmiş BRIEF": nokta_testleri(Sy, ciftler_g),
    "rBRIEF (bizim)": SS[:, ti[secilen]] < SS[:, tj[secilen]],
    "OpenCV ORB": np.unpackbits(Sd, axis=1, bitorder="little"),
}
ist = {}
for ad, Bt in varyant.items():
    s_ = bit_istatistigi(Bt)
    ist[ad] = s_
    print(f"  {ad:22s} |ort-0.5| {s_['sapma']:.4f}  varyans {s_['varyans']:.4f}  ort |ilinti| {s_['ilinti']:.4f}  "
          f"ilk 10 bileşen payı {s_['ilk10']:.3f}  %90 için bileşen {s_['k90']}")

# eşleme ayırt ediciliği: lena 30 derece + gürültü
lena = oku("lena.jpg")
Hl, Wl = lena.shape
kpl = [k for k in cv2.ORB_create(1000).detect(lena, None) if k.octave == 0]
xl = np.array([k.pt[0] for k in kpl]); yl = np.array([k.pt[1] for k in kpl])
Ml = cv2.getRotationMatrix2D((Wl / 2, Hl / 2), -30, 1.0)
lena30 = cv2.warpAffine(lena, Ml, (Wl, Hl), flags=cv2.INTER_LINEAR)
lena30 = np.clip(lena30 + rng.normal(0, 5, lena30.shape), 0, 255).astype(np.uint8)
pl = np.rint((Ml @ np.vstack([xl, yl, np.ones(len(xl))])).T).astype(int)
ic = (pl[:, 0] > 25) & (pl[:, 0] < Wl - 26) & (pl[:, 1] > 25) & (pl[:, 1] < Hl - 26) & \
     (xl > 25) & (xl < Wl - 26) & (yl > 25) & (yl < Hl - 26)
xa, ya = xl[ic].astype(int), yl[ic].astype(int)
xb, yb = pl[ic, 0], pl[ic, 1]
ta, _, _ = ic_acilar(lena, xa, ya)
tb, _, _ = ic_acilar(lena30, xb, yb)
Ga = cv2.GaussianBlur(lena, (7, 7), 2); Gb = cv2.GaussianBlur(lena30, (7, 7), 2)
Ya, Yb = yonlu_yamalar(Ga, xa, ya, ta), yonlu_yamalar(Gb, xb, yb, tb)
print(f"lena, 30 derece + gürültü std 5, {ic.sum()} nokta: en yakın komşunun doğru olma oranı")
for ad, f in (("yönlendirilmiş BRIEF", lambda Y: nokta_testleri(Y, ciftler_g)),
              ("rBRIEF (bizim)", lambda Y: (lambda S: S[:, ti[secilen]] < S[:, tj[secilen]])(pencere_toplamlari(Y)))):
    ba, bb = np.packbits(f(Ya), axis=1), np.packbits(f(Yb), axis=1)
    Dm = hamming_matris(ba, bb)
    dg = np.diag(Dm).astype(float)
    yanlis = Dm[~np.eye(len(Dm), dtype=bool)].astype(float)
    print(f"  {ad:22s} {np.mean(Dm.argmin(1) == np.arange(len(Dm))):.3f}; doğru çift Hamming ort {dg.mean():.1f}, "
          f"yanlış çift ort {yanlis.mean():.1f} std {yanlis.std():.1f}")

# ================================================================ 9. Eşleme
baslik("9. Eşleme: çapraz denetim, oran testi, LSH")
kareler = video_kareleri(120)
orb = cv2.ORB_create()
k_a, d_a = orb.detectAndCompute(kareler[0], None)
k_b, d_b = orb.detectAndCompute(kareler[5], None)
D = hamming_matris(d_a, d_b)
qi, tj_ = karsilikli_en_yakin(D)
bfc = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
ms_cv = bfc.match(d_a, d_b)
cift_cv = {(m.queryIdx, m.trainIdx) for m in ms_cv}
cift_np = set(zip(qi.tolist(), tj_.tolist()))
print(f"kare 0 ile kare 5: NumPy karşılıklı {len(cift_np)}, BFMatcher(crossCheck) {len(cift_cv)}, "
      f"ortak {len(cift_np & cift_cv)} (eşik: aynı küme)")
uz_cv = sorted(m.distance for m in ms_cv)
print(f"  BFMatcher uzaklıkları: medyan {np.median(uz_cv):.0f}, <= 50 olan {sum(d <= 50 for d in uz_cv)}")
knn2 = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d_a, d_b, k=2)
oran = [m for m, n in knn2 if m.distance < 0.8 * n.distance]
print(f"  oran testi 0.8: {len(oran)} eşleşme; tüm 500 sorguda d1/d2 medyan "
      f"{np.median([m.distance / max(n.distance, 1) for m, n in knn2]):.3f}")
# eşitlik bozuklukları: en yakın uzaklık tamsayı olduğu için ilk iki eşit olabilir
esit = sum(1 for m, n in knn2 if m.distance == n.distance)
print(f"  d1 = d2 (beraberlik) olan sorgu: {esit}")

print("LSH çarpışma olasılığı: k = 12, n_tab = 6; deneysel (20000 deneme) ve kuram")
n_bit, k_lsh, n_tab = 256, 12, 6
for d in (20, 40, 60, 90, 128):
    deneme = 20000
    a_ = rng.integers(0, 2, size=(deneme, n_bit), dtype=np.uint8)
    b_ = a_.copy()
    for t in range(deneme):
        b_[t, rng.choice(n_bit, d, replace=False)] ^= 1
    cakis = np.zeros(deneme, dtype=bool)
    for _ in range(n_tab):
        konumlar = np.stack([rng.choice(n_bit, k_lsh, replace=False) for _ in range(deneme)])
        satir = np.arange(deneme)[:, None]
        cakis |= (a_[satir, konumlar] == b_[satir, konumlar]).all(1)
    p_t = math.comb(n_bit - d, k_lsh) / math.comb(n_bit, k_lsh)
    print(f"  d = {d:3d}: deneysel {cakis.mean():.4f}   kuram 1-(1-p)^n_tab = {1 - (1 - p_t) ** n_tab:.4f}   "
          f"(tek tablo p = {p_t:.5f})")

veritabani = np.concatenate([orb.detectAndCompute(k, None)[1] for k in kareler[:40]])
sorgu = orb.detectAndCompute(kareler[80], None)[1]
print(f"veritabanı {len(veritabani)} tanımlayıcı (40 kare), sorgu {len(sorgu)} (kare 80)")
bf_tam = cv2.BFMatcher(cv2.NORM_HAMMING)
tam = bf_tam.knnMatch(sorgu, veritabani, k=1)
tam_d = np.array([m[0].distance for m in tam])
for tablo, anahtar, prob in ((6, 12, 1), (12, 20, 2)):
    flann = cv2.FlannBasedMatcher(dict(algorithm=6, table_number=tablo, key_size=anahtar, multi_probe_level=prob),
                                  dict(checks=50))
    flann.add([veritabani])
    t0 = time.perf_counter(); flann.train(); t_kur = (time.perf_counter() - t0) * 1e3
    sonuc = flann.knnMatch(sorgu, k=1)
    bulunan = np.array([s[0].distance if len(s) else np.inf for s in sonuc])
    md, p95 = ms_olc(lambda: flann.knnMatch(sorgu, k=1), 1, 5)
    print(f"  FLANN LSH tablo={tablo} anahtar={anahtar} çoklu yoklama={prob}: kurma {t_kur:.1f} ms, sorgu medyan "
          f"{md:.2f} ms; tam en yakını bulma oranı {np.mean(bulunan == tam_d):.3f}; aday dönmeyen sorgu "
          f"{np.sum(~np.isfinite(bulunan))}")
    ib = np.isfinite(bulunan) & (tam_d <= 40)
    print(f"    tam uzaklığı <= 40 olan sorgularda bulma oranı {np.mean(bulunan[tam_d <= 40] == tam_d[tam_d <= 40]):.3f} "
          f"({np.sum(tam_d <= 40)} sorgu)")
md, p95 = ms_olc(lambda: bf_tam.knnMatch(sorgu, veritabani, k=1), 1, 5)
print(f"  BFMatcher (tam): sorgu medyan {md:.2f} ms")

# ================================================================ 10. Parametreler, bütçe, ızgara
baslik("10. ORB parametreleri ve CPU bütçesi (vtest.avi, 768x576)")
print(f"OpenCV iş parçacığı: {cv2.getNumThreads()}")
olcum_kare = kareler[:20]


def orb_sure(orb_, kareler_):
    say_ = []
    i = [0]

    def f():
        k, d = orb_.detectAndCompute(kareler_[i[0] % len(kareler_)], None)
        say_.append(len(k))
        i[0] += 1
    md, p95 = ms_olc(f, 5, 60)
    return md, p95, int(np.median(say_))


tablo = []
for ad, kw in [("varsayılan (500, 1.2, 8, 20)", {}),
               ("nfeatures 250", dict(nfeatures=250)), ("nfeatures 1000", dict(nfeatures=1000)),
               ("nfeatures 2000", dict(nfeatures=2000)),
               ("nlevels 1", dict(nlevels=1)), ("nlevels 4", dict(nlevels=4)),
               ("scaleFactor 1.5", dict(scaleFactor=1.5)), ("scaleFactor 2.0", dict(scaleFactor=2.0)),
               ("fastThreshold 5", dict(fastThreshold=5)), ("fastThreshold 10", dict(fastThreshold=10)),
               ("fastThreshold 40", dict(fastThreshold=40))]:
    md, p95, n = orb_sure(cv2.ORB_create(**kw), olcum_kare)
    tablo.append((ad, md, p95, n))
    print(f"  {ad:30s} medyan {md:6.2f} ms  p95 {p95:6.2f} ms  nokta {n:5d}")
for oran_ in (0.5, 0.75):
    kucuk_k = [cv2.resize(k, None, fx=oran_, fy=oran_, interpolation=cv2.INTER_AREA) for k in olcum_kare]
    md, p95, n = orb_sure(cv2.ORB_create(), kucuk_k)
    tablo.append((f"çözünürlük x{oran_}", md, p95, n))
    print(f"  {'çözünürlük x' + str(oran_) + ' (' + str(kucuk_k[0].shape[1]) + 'x' + str(kucuk_k[0].shape[0]) + ')':30s} "
          f"medyan {md:6.2f} ms  p95 {p95:6.2f} ms  nokta {n:5d}")
t1d = [t for t in tablo if t[0] == "nlevels 1"][0][1]
t8d = tablo[0][1]
print(f"nlevels 8 / nlevels 1 süre oranı {t8d / t1d:.2f}; piksel oranı (formül) {toplam_piksel:.2f}")

print("Izgara ile düzgün dağılım (kare 0): 8 x 6 hücre (96 x 96 piksel)")


def izgara_orb(img, N=500, sut=8, sat=6, orb_genis=cv2.ORB_create(2000, fastThreshold=7)):
    """Sadeleştirilmiş ORB-SLAM yaklaşımı: düşük eşikle çok nokta al, her hücreden en güçlü
    ceil(N / hücre) noktayı tut, kalan payı küresel en güçlülerle doldur."""
    kp_ = orb_genis.detect(img, None)
    h_, w_ = img.shape
    hucre = [(min(int(k.pt[1] * sat / h_), sat - 1), min(int(k.pt[0] * sut / w_), sut - 1)) for k in kp_]
    kota = math.ceil(N / (sut * sat))
    gruplar = {}
    for i, hc in enumerate(hucre):
        gruplar.setdefault(hc, []).append(i)
    tut = []
    for g in gruplar.values():
        tut += sorted(g, key=lambda i: -kp_[i].response)[:kota]
    tut = sorted(tut, key=lambda i: -kp_[i].response)[:N]
    if len(tut) < N:
        kalan = sorted(set(range(len(kp_))) - set(tut), key=lambda i: -kp_[i].response)
        tut += kalan[:N - len(tut)]
    return orb_genis.compute(img, [kp_[i] for i in tut])


def doluluk(kp_, shape, sut=8, sat=6):
    h_, w_ = shape
    S = np.zeros((sat, sut), int)
    for k in kp_:
        S[min(int(k.pt[1] * sat / h_), sat - 1), min(int(k.pt[0] * sut / w_), sut - 1)] += 1
    return S


kv, dv = orb.detectAndCompute(kareler[0], None)
kg, dg_ = izgara_orb(kareler[0])
for ad, kk in (("varsayılan ORB", kv), ("ızgaralı ORB", kg)):
    S = doluluk(kk, kareler[0].shape)
    print(f"  {ad:15s}: nokta {len(kk)}, dolu hücre {np.sum(S > 0)}/48, en kalabalık hücre {S.max()} "
          f"(payı {S.max() / len(kk):.3f})")
md_g, p95_g = ms_olc(lambda: izgara_orb(kareler[0]), 3, 20)
print(f"  ızgaralı ORB süresi medyan {md_g:.2f} ms, p95 {p95_g:.2f} ms")

# ================================================================ 11. Video
baslik("11. Video: kare başına süre ve eşleşme sayısı (kare t ile t+1)")
video, kaynak = kareler[:100], "vtest.avi 768x576 (kamera için: --kamera)"
if "--kamera" in sys.argv:
    kam = kamera_kareleri(100)                 # önce kareler alınır; süre yalnız ORB ve eşlemedir
    if len(kam) >= 2:
        video, kaynak = kam, f"kamera 0, {kam[0].shape[1]}x{kam[0].shape[0]}"
    else:
        print("  kamera açılmadı; vtest.avi kullanılıyor")
print(f"  video kaynağı: {kaynak}, {len(video)} kare")
for ad, cikar in (("varsayılan ORB", lambda k: orb.detectAndCompute(k, None)),
                  ("ızgaralı ORB", lambda k: izgara_orb(k))):
    for _ in range(3):
        cikar(video[0])
    t_c, t_e, n_e_, n_iyi = [], [], [], []
    onceki = None
    for k in video:
        t0 = time.perf_counter(); kp_, d_ = cikar(k); t_c.append((time.perf_counter() - t0) * 1e3)
        if onceki is not None:
            t0 = time.perf_counter(); m_ = bfc.match(onceki, d_); t_e.append((time.perf_counter() - t0) * 1e3)
            n_e_.append(len(m_)); n_iyi.append(sum(1 for x in m_ if x.distance <= 40))
        onceki = d_
    print(f"  {ad:15s}: çıkarım medyan {np.median(t_c):5.2f} ms p95 {np.percentile(t_c, 95):5.2f}; "
          f"eşleme medyan {np.median(t_e):4.2f} ms; eşleşme medyan {np.median(n_e_):.0f} "
          f"(Hamming <= 40: {np.median(n_iyi):.0f}); 40 ms bütçenin %{(np.median(t_c) + np.median(t_e)) / 40 * 100:.1f}'i")

# ================================================================ 12. SIFT ile ORB
baslik("12. SIFT ile ORB: bilinen dönüşümde doğru eşleşme (building.jpg, hata < 3 piksel)")
sift = cv2.SIFT_create(1000)
orb_k = cv2.ORB_create(1000)
bf_l2 = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)


def dogru_oran(det, norm, img2, Hm):
    k1, d1 = det.detectAndCompute(bina, None)
    k2, d2 = det.detectAndCompute(img2, None)
    m_ = cv2.BFMatcher(norm, crossCheck=True).match(d1, d2)
    p1 = np.array([k1[m.queryIdx].pt for m in m_])
    p2 = np.array([k2[m.trainIdx].pt for m in m_])
    ph = (Hm @ np.vstack([p1.T, np.ones(len(p1))]))
    ph = (ph[:2] / ph[2]).T
    dogru = np.linalg.norm(ph - p2, axis=1) < 3
    return len(m_), int(dogru.sum())


sift_orb = []
for aci, olc in [(0, 1.0), (30, 1.0), (60, 1.0), (90, 1.0), (0, 0.8), (0, 0.6), (0, 0.5), (30, 0.7)]:
    M = cv2.getRotationMatrix2D(c, -aci, olc)
    Hm = np.vstack([M, [0, 0, 1]])
    img2 = cv2.warpAffine(bina, M, (W, H), flags=cv2.INTER_LINEAR)
    so = dogru_oran(orb_k, cv2.NORM_HAMMING, img2, Hm)
    ss = dogru_oran(sift, cv2.NORM_L2, img2, Hm)
    sift_orb.append((aci, olc, so, ss))
    print(f"  dönme {aci:2d}, ölçek {olc:.1f}:  ORB {so[1]:4d}/{so[0]:4d} = {so[1] / so[0]:.3f}   "
          f"SIFT {ss[1]:4d}/{ss[0]:4d} = {ss[1] / ss[0]:.3f}")
md_o, p_o = ms_olc(lambda: orb_k.detectAndCompute(bina, None), 3, 20)
md_s, p_s = ms_olc(lambda: sift.detectAndCompute(bina, None), 3, 20)
_, do1 = orb_k.detectAndCompute(bina, None)
_, ds1 = sift.detectAndCompute(bina, None)
md_mo, _ = ms_olc(lambda: cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(do1, do1), 2, 10)
md_ms, _ = ms_olc(lambda: bf_l2.match(ds1, ds1), 2, 10)
print(f"çıkarım (868x600, 1000 nokta): ORB medyan {md_o:.2f} ms, SIFT medyan {md_s:.2f} ms, oran {md_s / md_o:.1f}")
print(f"eşleme 1000x1000 çapraz denetim: ORB {md_mo:.2f} ms, SIFT {md_ms:.2f} ms; tanımlayıcı 32 bayt / 512 bayt")

# ================================================================ Şekiller
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
renkli = cv2.cvtColor(bina, cv2.COLOR_GRAY2RGB)
ax[0].imshow(renkli)
for k in kp_cv[::3]:
    x_, y_ = k.pt
    r_ = k.size / 2
    ax[0].add_patch(plt.Circle((x_, y_), r_, fill=False, color="yellow", lw=0.7))
    t_ = math.radians(k.angle)
    ax[0].plot([x_, x_ + r_ * math.cos(t_)], [y_, y_ + r_ * math.sin(t_)], "r-", lw=0.8)
ax[0].set_title("ORB: daire = 31 x 1.2^düzey, çizgi = yoğunluk merkezi yönü (her 3. nokta)")
ax[0].axis("off")
ax[1].hist(hata37, bins=np.arange(-20, 20.5, 1), color="tab:blue")
ax[1].set_xlabel("açı hatası (derece)  [ölçülen - özgün - 37]")
ax[1].set_ylabel("nokta sayısı")
ax[1].set_title(f"37 derece döndürmede yönelim hatası (n = {len(hata37)})")
plt.tight_layout(); plt.savefig(CIKTI / "0010_yonelim.png", dpi=80); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for ad, s_ in ist.items():
    ax[0].hist(s_["m"], bins=np.linspace(0, 1, 41), histtype="step", lw=1.6, label=ad)
    ax[1].plot(np.arange(1, 257), np.cumsum(s_["ev"]) / s_["ev"].sum(), lw=1.6, label=ad)
ax[0].set_xlabel("bitin 1 olma oranı (sınama yamaları)"); ax[0].set_ylabel("test sayısı"); ax[0].legend()
ax[0].set_title("Bit ortalaması: 0,5'e yakın = yüksek varyans")
ax[1].axhline(0.9, color="gray", ls=":")
ax[1].set_xlabel("özdeğer sırası"); ax[1].set_ylabel("birikimli varyans payı"); ax[1].legend()
ax[1].set_title("Özdeğer yayılımı: yavaş yükselen eğri = ilintisiz bitler")
plt.tight_layout(); plt.savefig(CIKTI / "0010_bit_istatistigi.png", dpi=80); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for a_, (ad, kk) in zip(ax, (("varsayılan ORB (500)", kv), ("ızgaralı ORB (500, 8x6 hücre)", kg))):
    a_.imshow(kareler[0], cmap="gray")
    pp = np.array([k.pt for k in kk])
    a_.plot(pp[:, 0], pp[:, 1], "y.", ms=3)
    for i in range(1, 8):
        a_.axvline(i * 96, color="c", lw=0.5)
    for i in range(1, 6):
        a_.axhline(i * 96, color="c", lw=0.5)
    S = doluluk(kk, kareler[0].shape)
    a_.set_title(f"{ad}: dolu hücre {np.sum(S > 0)}/48"); a_.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0010_izgara.png", dpi=80); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
nf = [(250, tablo[1]), (500, tablo[0]), (1000, tablo[2]), (2000, tablo[3])]
ax[0].plot([x for x, _ in nf], [t[1] for _, t in nf], "o-", label="nfeatures (768x576)")
coz = [(0.5, tablo[-2]), (0.75, tablo[-1]), (1.0, tablo[0])]
ax0b = ax[0].twiny()
ax0b.plot([x for x, _ in coz], [t[1] for _, t in coz], "s--", color="tab:orange", label="çözünürlük oranı (500 nokta)")
ax[0].set_xlabel("nfeatures"); ax0b.set_xlabel("çözünürlük oranı"); ax[0].set_ylabel("ms / kare (medyan)")
ax[0].legend(loc="upper left"); ax0b.legend(loc="lower right")
ax[0].set_title("ORB süresi: nokta sayısı ve çözünürlük", pad=28)
etik = [f"{a}°, x{o}" for a, o, _, _ in sift_orb]
xx = np.arange(len(sift_orb))
ax[1].bar(xx - 0.2, [so[1] / so[0] for _, _, so, _ in sift_orb], 0.4, label="ORB")
ax[1].bar(xx + 0.2, [ss[1] / ss[0] for _, _, _, ss in sift_orb], 0.4, label="SIFT")
ax[1].set_xticks(xx); ax[1].set_xticklabels(etik, rotation=30)
ax[1].set_ylabel("doğru eşleşme oranı"); ax[1].set_ylim(0, 1.3)
ax[1].legend(loc="upper right", ncol=2)                # çubukların üstünde boş şeritte
ax[1].set_title("Bilinen dönüşümde çapraz denetimli eşleşme doğruluğu")
plt.tight_layout(); plt.savefig(CIKTI / "0010_butce_ve_sift.png", dpi=80); plt.close()
print("\nPNG:", ", ".join(p.name for p in sorted(CIKTI.glob("0010_*.png"))))
```

Gerçek çıktı (bu makinede çalıştırıldı):

```

=== 1. Elle örnek ===
a     = 10110010 01101100
b     = 10011010 11100100
a^b   = 00101000 10001000  popcount bayt: [2, 2]
Hamming: bit = 4  tablo = 4  bitwise_count = 4  cv2.norm = 4

7x7 yama, r = 3 daire; değer 20, parlak bölge (u >= 1, v <= 0) 100
umax (r=3) = [3, 3, 2, 1]  (r=15) = [15, 15, 15, 15, 14, 14, 14, 13, 13, 12, 11, 10, 9, 8, 6, 3]
daire piksel sayısı r=3: 37  r=15: 749
[[ 20  20  20  20 100 100 100]
 [ 20  20  20  20 100 100 100]
 [ 20  20  20  20 100 100 100]
 [ 20  20  20  20 100 100 100]
 [ 20  20  20  20  20  20  20]
 [ 20  20  20  20  20  20  20]
 [ 20  20  20  20  20  20  20]]
daire içinde parlak piksel: 9  sum u (parlak) = 16  sum v (parlak) = -10  sum u (tüm daire) = 0
m00 = 1460, m10 = 1280, m01 = -800, merkez = (0.8767, -0.5479), theta = 327.9946 derece
saat yönünde 90 derece döndürülmüş yama: m10 = 800, m01 = 1280, theta = 57.9946  (beklenen 57.9946)
0.5 I + 40: m10 = 640, m01 = -400, theta = 327.9946

Dört testlik BRIEF (düzgünleştirme yok): bit_i = [p(x1) < p(x2)], bayt = sum 2^i bit_i
  (-2, 0) -> 20   ( 2, 0) -> 100
  ( 0,-2) -> 20   ( 0, 2) -> 20
  ( 1,-1) -> 100   (-1, 1) -> 20
  (-1,-2) -> 20   ( 2,-1) -> 100
bitler (özgün yama): [1, 0, 0, 1]  bayt = 9
bitler (90 derece döndürülmüş yama, yönsüz): [0, 1, 0, 0]  bayt = 2
döndürülmüş test çiftleri: [[0, -2, 0, 2], [2, 0, -2, 0], [1, 1, -1, -1], [2, -1, 1, 2]]
bitler (90 derece yama, yönlendirilmiş testler): [1, 0, 0, 1]  bayt = 9

LSH (bit örnekleme), n = 256, k = 12 bit/anahtar, n_tab = 6 tablo
  d =  40: (1-d/n)^k = 0.130186, C(n-d,k)/C(n,k) = 0.123916, n_tab = 6: 1-(1-p)^n_tab = 0.547858
  d = 128: (1-d/n)^k = 0.000244, C(n-d,k)/C(n,k) = 0.000186, n_tab = 6: 1-(1-p)^n_tab = 0.001118

Piramit payı: N = 500, s = 1.2, n_duz = 8
q = 0.833333, q^8 = 0.232568, n0 = 108.5873; ham diz: [108.59, 90.49, 75.41, 62.84, 52.37, 43.64, 36.37, 30.3]
yuvarlanmış paylar: [109, 90, 75, 63, 52, 44, 36, 31]
toplam piksel / 0. düzey = (1 - q^16) / (1 - q^2) = 3.0957

=== 2. Hamming uzaklığı ve popcount ===
tek çift, dört yol: [(126, 126, 126, 126, 126), (116, 116, 116, 116, 116), (129, 129, 129, 129, 129)]
BFMatcher en yakın uzaklık ile NumPy satır en küçüğü arasında en büyük fark: 0.0 (eşik: 0)
rastgele çiftler: ortalama 127.998 (kuram 128), std 8.002 (kuram 8), en küçük 86, P(d <= 64) ölçülen 0.00e+00
kuram P(d <= 64) = 2.449e-16;  en yakın komşu (2000 içinden) ortalaması 100.56
bellek: ORB 32 bayt; SIFT 128 x float32 = 512 bayt; oran 16
  NumPy bit açarak (2000x250)        medyan   147.10 ms   p95   152.20 ms
  NumPy uint64 + bitwise_count       medyan   135.90 ms   p95   145.89 ms
  cv2.BFMatcher Hamming knn k=1      medyan    11.80 ms   p95    31.23 ms
  cv2.BFMatcher L2 (128 float) k=1   medyan    27.39 ms   p95    33.23 ms
  NumPy L2 matmul (128 float)        medyan    10.15 ms   p95    16.87 ms
(2000 x 2000 çift; 'bit açarak' satırı 2000 x 250 çifttir, 8 ile çarpılarak karşılaştırılır)

=== 3. BRIEF: gürültüde bit çevrilme oranı ve düzgünleştirme ===
7x7 Gauss (sigma 2) ağırlık kareleri toplamı = 0.02678;  sürekli yaklaşık 1/(4 pi sigma^2) = 0.01989
  düzgünleştirme yok  : gürültü std 10.000; çevrilen bit oranı ölçülen 0.0794, kuram (bağımsız gürültü) 0.0798, kuram (ilintili gürültü) 0.0798; ortalama Hamming 20.3
  7x7 Gauss sigma=2   : gürültü std  1.637; çevrilen bit oranı ölçülen 0.0166, kuram (bağımsız gürültü) 0.0196, kuram (ilintili gürültü) 0.0173; ortalama Hamming 4.2
nokta sayısı 109, test sayısı 256, sigma_n = 10.0

=== 4. FAST + Harris: ORB 0. düzey seçimini NumPy ile kurma (building.jpg) ===
FAST t=20 NMS: 3913 nokta; kenar 31 sonrası 3225; ilk 2*109 aday (eşitlerle) 222; Harris ile seçilen 109
cv2.ORB 0. düzey nokta sayısı 109; ortak 109 (eşik: hepsi); yanıtta en büyük göreli fark 3.05e-07
FAST skoruna göre ilk 109 ile Harris'e göre ilk 109 arasında ortak: 79
bütün 3225 FAST noktasında Harris R < 0 (kenar benzeri): 332 (oran 0.103); 2N aday içinde R < 0: 0 / 222
FAST skoru ile Harris R arasında Spearman sıra ilintisi (R > 0 olanlar): 0.739

=== 5. Piramit: düzey payları ve boyutlar ===
formül payı   : [109, 90, 75, 63, 52, 44, 36, 31]  toplam 500
cv2.ORB sayısı: [109, 90, 75, 63, 52, 44, 36, 31]  (eşik: aynı)
düzey boyutları (g x y): ['868x600', '723x500', '603x417', '502x347', '419x289', '349x241', '291x201', '242x167']
toplam piksel / 0. düzey: ölçülen 3.0953, formül 3.0957; ölçek aralığı 1.2^7 = 3.583; anahtar nokta boyu (size) düzeyde 31 * 1.2^l: [31.0, 37.2, 44.64, 53.57, 64.28, 77.14, 92.57, 111.08]

=== 6. Yoğunluk merkezi: NumPy ile cv2.ORB açısı ===
500 nokta, 8 düzey: en büyük |fark| 0.0090 derece (eşik: 0.01; OpenCV fastAtan2 yaklaşıklığı)
I -> 0.5 I + 40 (float): en büyük açı farkı 0.00e+00 derece
saat yönünde 90 derece: açı farkı - 90 en büyük |hata| 5.68e-14 derece
ORB tanımlayıcı, özgün ve 90 derece döndürülmüş: 109 nokta; Hamming = 0 olan 109, en büyük 0
37 derece döndürme (iki doğrusal ara değerleme): 71 nokta, |hata| medyan 1.21, %90 6.81, en büyük 11.39 derece
  merkez vektörü kısa olan çeyrekte |hata| medyan 5.05, uzun üç çeyrekte 0.97 derece

=== 7. Dönme: BRIEF (yönsüz) ile ORB (yoğunluk merkezi + yönlü test) ===
    0 derece: BRIEF: n=195, en yakın doğru 1.000, doğru çift Hamming medyan 0   ORB: n=195, en yakın doğru 1.000, doğru çift Hamming medyan 0
   15 derece: BRIEF: n=145, en yakın doğru 0.634, doğru çift Hamming medyan 40   ORB: n=145, en yakın doğru 0.972, doğru çift Hamming medyan 16
   30 derece: BRIEF: n=131, en yakın doğru 0.130, doğru çift Hamming medyan 72   ORB: n=131, en yakın doğru 0.924, doğru çift Hamming medyan 16
   45 derece: BRIEF: n=123, en yakın doğru 0.008, doğru çift Hamming medyan 97   ORB: n=123, en yakın doğru 0.959, doğru çift Hamming medyan 15
   90 derece: BRIEF: n=130, en yakın doğru 0.000, doğru çift Hamming medyan 134   ORB: n=130, en yakın doğru 1.000, doğru çift Hamming medyan 0
  180 derece: BRIEF: n=195, en yakın doğru 0.010, doğru çift Hamming medyan 142   ORB: n=195, en yakın doğru 1.000, doğru çift Hamming medyan 0

=== 8. rBRIEF: açgözlü test seçimi ve bit istatistikleri ===
eğitim yaması 6986 (7 görüntü), sınama yaması 3865 (4 görüntü)
5x5 alt pencere: 27x27 = 729 konum; çift sayısı 265356; örtüşmeyen çift M = 240856
  eşik 0.20: yalnız 38 test; eşik artırılır
  eşik 0.25: yalnız 66 test; eşik artırılır
  eşik 0.30: yalnız 102 test; eşik artırılır
  eşik 0.35: yalnız 161 test; eşik artırılır
  eşik 0.40: yalnız 245 test; eşik artırılır
açgözlü seçim: eşik 0.45, taranan aday 33195, seçilen 256; seçilenlerde |ortalama - 0.5| en büyük 0.2933
  BRIEF (yönsüz yama)    |ort-0.5| 0.0401  varyans 0.2447  ort |ilinti| 0.1956  ilk 10 bileşen payı 0.608  %90 için bileşen 109
  yönlendirilmiş BRIEF   |ort-0.5| 0.1756  varyans 0.2065  ort |ilinti| 0.1721  ilk 10 bileşen payı 0.553  %90 için bileşen 123
  rBRIEF (bizim)         |ort-0.5| 0.1277  varyans 0.2254  ort |ilinti| 0.1618  ilk 10 bileşen payı 0.508  %90 için bileşen 142
  OpenCV ORB             |ort-0.5| 0.0398  varyans 0.2477  ort |ilinti| 0.1502  ilk 10 bileşen payı 0.475  %90 için bileşen 147
lena, 30 derece + gürültü std 5, 203 nokta: en yakın komşunun doğru olma oranı
  yönlendirilmiş BRIEF   0.995; doğru çift Hamming ort 11.2, yanlış çift ort 102.9 std 25.2
  rBRIEF (bizim)         0.995; doğru çift Hamming ort 11.6, yanlış çift ort 113.6 std 21.4

=== 9. Eşleme: çapraz denetim, oran testi, LSH ===
kare 0 ile kare 5: NumPy karşılıklı 350, BFMatcher(crossCheck) 350, ortak 350 (eşik: aynı küme)
  BFMatcher uzaklıkları: medyan 6, <= 50 olan 328
  oran testi 0.8: 320 eşleşme; tüm 500 sorguda d1/d2 medyan 0.306
  d1 = d2 (beraberlik) olan sorgu: 17
LSH çarpışma olasılığı: k = 12, n_tab = 6; deneysel (20000 deneme) ve kuram
  d =  20: deneysel 0.9375   kuram 1-(1-p)^n_tab = 0.9365   (tek tablo p = 0.36836)
  d =  40: deneysel 0.5520   kuram 1-(1-p)^n_tab = 0.5479   (tek tablo p = 0.12392)
  d =  60: deneysel 0.2045   kuram 1-(1-p)^n_tab = 0.2044   (tek tablo p = 0.03738)
  d =  90: deneysel 0.0276   kuram 1-(1-p)^n_tab = 0.0283   (tek tablo p = 0.00478)
  d = 128: deneysel 0.0009   kuram 1-(1-p)^n_tab = 0.0011   (tek tablo p = 0.00019)
veritabanı 20000 tanımlayıcı (40 kare), sorgu 500 (kare 80)
  FLANN LSH tablo=6 anahtar=12 çoklu yoklama=1: kurma 11.7 ms, sorgu medyan 62.78 ms; tam en yakını bulma oranı 0.914; aday dönmeyen sorgu 0
    tam uzaklığı <= 40 olan sorgularda bulma oranı 0.993 (296 sorgu)
  FLANN LSH tablo=12 anahtar=20 çoklu yoklama=2: kurma 34.1 ms, sorgu medyan 37.25 ms; tam en yakını bulma oranı 0.956; aday dönmeyen sorgu 0
    tam uzaklığı <= 40 olan sorgularda bulma oranı 1.000 (296 sorgu)
  BFMatcher (tam): sorgu medyan 33.93 ms

=== 10. ORB parametreleri ve CPU bütçesi (vtest.avi, 768x576) ===
OpenCV iş parçacığı: 16
  varsayılan (500, 1.2, 8, 20)   medyan   6.38 ms  p95  31.27 ms  nokta   500
  nfeatures 250                  medyan   5.37 ms  p95  16.93 ms  nokta   250
  nfeatures 1000                 medyan   9.08 ms  p95  20.43 ms  nokta  1000
  nfeatures 2000                 medyan  12.39 ms  p95  41.33 ms  nokta  1991
  nlevels 1                      medyan   1.63 ms  p95   2.40 ms  nokta   500
  nlevels 4                      medyan   4.29 ms  p95   6.84 ms  nokta   500
  scaleFactor 1.5                medyan   3.84 ms  p95  10.24 ms  nokta   459
  scaleFactor 2.0                medyan   2.14 ms  p95   2.22 ms  nokta   444
  fastThreshold 5                medyan  11.85 ms  p95  31.31 ms  nokta   500
  fastThreshold 10               medyan   7.96 ms  p95  26.71 ms  nokta   500
  fastThreshold 40               medyan   4.92 ms  p95  57.75 ms  nokta   500
  çözünürlük x0.5 (384x288)      medyan   2.37 ms  p95   2.75 ms  nokta   478
  çözünürlük x0.75 (576x432)     medyan   4.76 ms  p95  24.51 ms  nokta   500
nlevels 8 / nlevels 1 süre oranı 3.90; piksel oranı (formül) 3.10
Izgara ile düzgün dağılım (kare 0): 8 x 6 hücre (96 x 96 piksel)
  varsayılan ORB : nokta 500, dolu hücre 21/48, en kalabalık hücre 82 (payı 0.164)
  ızgaralı ORB   : nokta 500, dolu hücre 36/48, en kalabalık hücre 65 (payı 0.130)
  ızgaralı ORB süresi medyan 15.51 ms, p95 50.96 ms

=== 11. Video: kare başına süre ve eşleşme sayısı (kare t ile t+1) ===
  video kaynağı: vtest.avi 768x576 (kamera için: --kamera), 100 kare
  varsayılan ORB : çıkarım medyan  6.49 ms p95 25.72; eşleme medyan 1.39 ms; eşleşme medyan 389 (Hamming <= 40: 362); 40 ms bütçenin %19.7'i
  ızgaralı ORB   : çıkarım medyan 18.61 ms p95 45.34; eşleme medyan 1.24 ms; eşleşme medyan 405 (Hamming <= 40: 384); 40 ms bütçenin %49.6'i

=== 12. SIFT ile ORB: bilinen dönüşümde doğru eşleşme (building.jpg, hata < 3 piksel) ===
  dönme  0, ölçek 1.0:  ORB 1000/1000 = 1.000   SIFT 1000/1000 = 1.000
  dönme 30, ölçek 1.0:  ORB  419/ 516 = 0.812   SIFT  463/ 535 = 0.865
  dönme 60, ölçek 1.0:  ORB  395/ 499 = 0.792   SIFT  414/ 479 = 0.864
  dönme 90, ölçek 1.0:  ORB  446/ 552 = 0.808   SIFT  521/ 575 = 0.906
  dönme  0, ölçek 0.8:  ORB  367/ 466 = 0.788   SIFT  671/ 703 = 0.954
  dönme  0, ölçek 0.6:  ORB  282/ 379 = 0.744   SIFT  513/ 568 = 0.903
  dönme  0, ölçek 0.5:  ORB  199/ 326 = 0.610   SIFT  401/ 484 = 0.829
  dönme 30, ölçek 0.7:  ORB  350/ 441 = 0.794   SIFT  554/ 599 = 0.925
çıkarım (868x600, 1000 nokta): ORB medyan 9.23 ms, SIFT medyan 120.68 ms, oran 13.1
eşleme 1000x1000 çapraz denetim: ORB 3.40 ms, SIFT 12.60 ms; tanımlayıcı 32 bayt / 512 bayt

PNG: 0010_bit_istatistigi.png, 0010_butce_ve_sift.png, 0010_izgara.png, 0010_yonelim.png
```

**Süre ölçümünün koşulu.** Parametre taramasında 5 ısınma + 60 tekrar, döngüde 20 farklı kare; medyan ve p95. OpenCV 16 iş parçacığı kullandı. Bu çalıştırma, makinede başka işler CPU'yu tam yüklerken (yük %100) alındı; p95 değerleri bu yüzden yüksektir. Sayılar bu makineye özgüdür ve çalıştırmadan çalıştırmaya oynar: önceki çalıştırmalarda varsayılan ORB 5,51 ve 6,30 ms, `nfeatures` 250 ise 5,70 ve 7,21 ms çıktı; SIFT 45,4 ve 145 ms ölçüldü. 250 ile 500 nokta arasındaki fark ölçüm saçılımı içinde kalır (bu çalıştırmada 5,37'ye karşı 6,38 ms). Sıralamalar değişmedi: düzey sayısı ve çözünürlük süreyi nokta sayısından çok etkiler; SIFT ORB'den birkaç kat yavaştır.

**Okuma: doğrulamalar.** OpenCV ORB'nin üç parçası NumPy ile birebir kuruldu: 0. düzey nokta kümesi (109/109), düzey payları (8 düzeyde aynı), yönelim açısı (500 noktada en büyük fark 0,009°; OpenCV `fastAtan2` yaklaşık bir arktanjanttır). Tanımlayıcı tablosu Python'dan okunamadığı için tanımlayıcı dolaylı doğrulandı: tam 90° dönmede 109 noktanın hepsinde Hamming 0. Hamming uzaklığı dört yolda ve `cv2.norm`/`BFMatcher` ile aynı; çapraz denetim kümesi aynı (350/350).

**Okuma: Hamming süreleri.** Kod 2. bölüm 2 000 × 2 000 çifti ölçer. OpenCV `BFMatcher`'da Hamming L2'den hızlıdır: 11,8 ms'ye karşı 27,4 ms (önceki çalıştırmada 4,0'a karşı 12,9 ms). NumPy'de tersi olur: `uint64` + `bitwise_count` 135,9 ms, L2 matmul 10,2 ms (önceki çalıştırmada 115,7'ye karşı 16,3 ms). Neden: `hamming_matris` her 256 satırlık blokta önce 256×2000×4 sözcüklük XOR dizisini (16 MB) belleğe yazar, sonra `bitwise_count` ile ikinci bir dizi, `sum` ile üçüncü bir geçiş yapar. Her ara dizi önbelleğe sığmaz; süreyi komut sayısı değil bellek trafiği belirler. L2 matmul ise BLAS'a gider: önbellek bloklu, çok iş parçacıklı, SIMD çarp-topla komutlarıyla çalışır. `BFMatcher` XOR ve popcount'u yazmaçta tutan sıkı bir döngüdür; Bölüm 1 adım 4'teki komut sayısı yalnız orada süreye dönüşür. Bellek kazancı (16 kat) ise her uygulamada geçerlidir. Sonuç: "Hamming her zaman hızlı" değildir; hızlı Hamming, popcount kullanan bir çekirdek ister.

**Okuma: video.** `vtest.avi`'de varsayılan ORB'nin çıkarımı medyan 6,49 ms, eşlemesi 1,39 ms; toplam 40 ms bütçenin %19,7'si. Ardışık karelerde medyan 389 çapraz denetimli eşleşme, bunların 362'sinin Hamming uzaklığı ≤ 40. Izgaralı sürüm daha fazla eşleşme (405) ve daha geniş kapsama verir; ama bütçenin %49,6'sını yer. p95 değerleri (25,7 ve 45,3 ms) medyanın 4,0 ve 2,4 katıdır (önceki çalıştırmada 2,7 ve 1,7 kat): gerçek zamanlı bir hatta bütçe p95'e göre ayrılmalıdır.

**Okuma: SIFT ile ORB'de 90°.** ORB tanımlayıcısı 90°'de birebir döner; yine de doğru oran 0,808'dir. Neden: kod görüntüyü aynı 868×600 tuvalde döndürür; döndürülmüş görüntünün kenarları kırpılır. Karşılığı tuval dışında kalan noktalar da bir eşleşmeye bağlanır ve yanlış sayılır. Aynı etki SIFT'i de etkiler.

![building.jpg üzerinde ORB noktaları ve yönleri; 37 derece döndürmede yönelim hatası histogramı](gorsel/k2-sek-04.png)

*Şekil 4. Solda `building.jpg`'de ORB noktaları (her üçüncüsü): daire boyu 31·1,2ˡ, kırmızı çizgi yoğunluk merkezi yönü. Sağda 37° döndürmede açı hatası: noktaların yarısı ±1,2° içinde (medyan mutlak hata 1,21°); kuyruk, merkez vektörü kısa olan noktalardan gelir (Bölüm 5 adım 8).*

![Dört tanımlayıcının bit ortalaması histogramı ve özdeğer yayılımı](gorsel/k2-sek-05.png)

*Şekil 5. Solda bit ortalamaları: yönsüz BRIEF ve OpenCV ORB 0,5 çevresinde dar; yönlendirilmiş BRIEF geniş yayılır (Bölüm 7 adım 2); bizim rBRIEF ikisinin arasında. Sağda birikimli özdeğer payı: en alttaki eğri (OpenCV ORB) varyansı en çok bileşene yayar, yani bitleri en ilintisizdir.*

![vtest.avi ilk karesinde varsayılan ve ızgaralı ORB noktaları](gorsel/k2-sek-06.png)

*Şekil 6. `vtest.avi`'nin ilk karesi (kamera karesi yerine), 8×6 hücre. Solda varsayılan ORB: noktalar yayalara ve araçlara yığılır (21/48 dolu hücre). Sağda ızgaralı ORB: arka plandaki çizgi ve tabelalarda da nokta var (36/48).*

![ORB süresinin nokta sayısı ve çözünürlükle değişimi; SIFT ve ORB doğru eşleşme oranları](gorsel/k2-sek-07.png)

*Şekil 7. Solda ORB süresi: nokta sayısı (mavi, alt eksen) 8 kat artınca süre 2,3 kat; piksel sayısı (turuncu, üst eksen; oran 0,5 → 1,0) 4 kat artınca 2,7 kat artar. Süreyi azaltmak için çözünürlük ve düzey sayısı nokta sayısından etkilidir. Sağda bilinen dönüşümde çapraz denetimli eşleşmelerin doğru oranı: SIFT her durumda önde; fark ölçek küçüldükçe büyür. PNG, yukarıdaki çıktıyla aynı çalıştırmada yazıldı; sağdaki oranlar her çalıştırmada aynıdır, soldaki süreler çalıştırmadan çalıştırmaya oynar.*

### Sık yapılan hatalar

**Hata 1: ORB tanımlayıcısını L2 ile eşlemek.** Belirti: eşleşmeler rastgele görünür; `BFMatcher()` varsayılanıyla doğru oran düşer. Neden: `BFMatcher`'ın varsayılan normu `NORM_L2`'dir; `uint8` baytları sayı gibi karşılaştırır. Bir bayttaki en yüksek bitin farkı 128, en düşüğünün farkı 1 olur; Hamming'de ikisi de 1'dir. Çözüm: `cv2.BFMatcher(cv2.NORM_HAMMING)`; `WTA_K` 3 ya da 4 ise `NORM_HAMMING2`. FLANN'da KD-ağacı değil LSH dizini (`algorithm=6`).

**Hata 2: compute'a açısı olmayan nokta vermek.** Belirti: kendi dedektörünün (ör. `goodFeaturesToTrack`) noktalarını `orb.compute`'a verince dönmeye değişmezlik kaybolur. Neden: `compute` verilen `KeyPoint.angle`'ı olduğu gibi kullanır; yönü yeniden hesaplamaz. Kodun 6. ve 7. bölümü açıyı bu yolla kendisi verir. Açı −1 ya da 0 kalırsa testler döndürülmez. Çözüm: noktaları `orb.detect` ile al ya da açıyı yoğunluk merkeziyle kendin hesapla (kodda `ic_acilar`).

**Hata 3: Oran testini SIFT'teki gibi körü körüne uygulamak.** Belirti: kolay sahnede bile birkaç doğru eşleşme kaybolur; eşik değişince sonuç sıçrar. Neden: Hamming uzaklığı tam sayıdır; *d*₁ = *d*₂ beraberliği sık görülür (kod: 500 sorgunun 17'si) ve oran kaba adımlıdır. Çözüm: çapraz denetim ya da mutlak uzaklık eşiğiyle birlikte kullan; eşiği kendi verinde doğru oranla ayarla.

**Hata 4: Süreyi yalnız nfeatures ile ayarlamaya çalışmak.** Belirti: nokta sayısını yarıya indirmek süreyi az düşürür; fark ölçüm saçılımı içinde kalır. Neden: süreyi çoğunlukla piramit ve FAST belirler; bu terim piksel sayısıyla orantılıdır (Bölüm 12). Kod: 500 → 250 nokta 6,38 → 5,37 ms (önceki çalıştırmada 5,51 → 5,70 ms); `nlevels` 1 ile 1,63 ms. Çözüm: önce çözünürlük ve düzey sayısı; sonra nokta sayısı.

**Hata 5: Kenar şeridini unutmak.** Belirti: görüntünün kenarındaki nesnede hiç nokta çıkmaz; küçük bir ROI'de ORB 0 nokta döner. Neden: `edgeThreshold` = 31 piksellik şeritte nokta aranmaz; her düzeyde şerit yeniden uygulanır, kaba düzeylerde özgün görüntüde 31·*s*ˡ piksele karşılık gelir. Çözüm: ROI'yi kenar payıyla kes; küçük görüntüde `edgeThreshold` ve `patchSize`'ı birlikte küçült.

**Hata 6: LSH'yi her zaman hızlı sanmak.** Belirti: FLANN LSH'ye geçince eşleme yavaşlar ve bazı en yakın komşular kaybolur. Neden: 20 000 tanımlayıcıda OpenCV'nin popcount'lu kaba kuvveti çok hızlıdır (kod: 33,9 ms'ye karşı 62,8 ms; önceki çalıştırmada 8,3'e karşı 18,2 ms); LSH yaklaşıktır (en yakını bulma oranı 0,914). Çözüm: veritabanı büyüklüğünde ikisini ölç; LSH'yi yüz binler ölçeğinde düşün; tablo ve anahtar boyunu Bölüm 11'in formülüyle seç.

**Hata 7: Yönelimi kare pencereyle ya da kaydırılmış merkezle hesaplamak.** Belirti: kendi yazdığın yönelim 45°'de bozulur ya da parlaklık değişince açı kayar. Neden: kare bölge dönmeyle kendine gitmez; merkezi simetrik olmayan bölgede Σ *x* ≠ 0 olur ve *b* sabiti açıya karışır (Bölüm 5 adım 5-6). Çözüm: nokta merkezli, simetrik bir daire.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** İki ilgisiz yamadan çıkan 256 bitlik tanımlayıcıların bitleri bağımsız ve 1/2 olasılıklı olsun. Hamming uzaklığının ortalaması ve standart sapması nedir?

a) Ortalama 256, std 16

b) Ortalama 128, std 8

c) Ortalama 128, std 64

d) Ortalama 64, std 8

**Soru 2.** Görüntü *I*′ = 0,5 *I* + 40 olarak değişiyor. Nokta merkezli dairede yoğunluk merkezi açısı ne olur?

a) 40 birimlik kayma merkezi görüntü merkezine doğru çeker; açı değişir

b) Açı yarıya iner

c) Açı 180° döner

d) Açı değişmez

**Soru 3.** LSH'de *k* = 12 bitlik anahtar ve `n_tab = 6` tablo var. `n_tab`'yi 24'e çıkarırsan ne olur?

a) Yakın çiftlerin aday olma olasılığı artar; uzak çiftlerinki de artar ve sorgu yavaşlar

b) Yalnız uzak çiftlerin çarpışması azalır

c) Hiçbir şey değişmez; olasılık yalnız *k*'ya bağlıdır

d) Yakın çiftlerin olasılığı düşer, uzak çiftlerinki artar

**Soru 4.** Yönlendirilmiş BRIEF'te bit ortalamaları neden 0,5'ten uzaklaşır?

a) Gauss düzgünleştirmesi kontrastı düşürür

b) Nokta çiftleri yamanın dışına taşar

c) Her kanonik yamada *m̂*₁₀ > 0, *m̂*₀₁ = 0; sağ yarı sistematik olarak parlaktır, testler öngörülebilir olur

d) FAST yalnız parlak köşeleri seçer

**Soru 5.** ORB 768×576 karede 6,4 ms sürüyor; bütçeyi yarıya indirmen gerekiyor. Ölçülen tabloya göre en etkili tek değişiklik hangisi?

a) `nfeatures`'ı 500'den 250'ye indirmek

b) Kareyi ×0,5 küçültmek ya da `nlevels`'ı azaltmak

c) `fastThreshold`'u 20'den 5'e indirmek

d) `WTA_K`'yı 4 yapmak

### Kendin yap

1. **Başka bir piramit.** `ORB_create(nfeatures=1000, scaleFactor=1.5, nlevels=4)` için düzey paylarını ve toplam piksel oranını elle hesapla. `building.jpg`'de düzey başına nokta sayısıyla karşılaştır. **Cevap:**  *q* = 2/3, *q*⁴ = 16/81 = 0,19753. *n*₀ = 1000·(1/3)/(1 − 0,19753) = 333,33/0,80247 = 415,38. Ham dizi 415,38; 276,92; 184,62; 123,08. İlk üçü yuvarlanır: 415, 277, 185 (toplam 877); son düzey 1000 − 877 = 123. Piksel oranı (1 − *q*⁸)/(1 − *q*²) = (1 − 0,03902)/(1 − 0,44444) = 0,96098/0,55556 = 1,7298. `building.jpg`'de OpenCV aynı sayıları verir: (415, 277, 185, 123). Denetim: `Counter(k.octave for k in cv2.ORB_create(1000, 1.5, 4).detect(img, None))` ve kodda `duzey_paylari(1000, 1.5, 4)`.
2. **LSH tasarımı.** *n* = 256. Doğru eşleşmeler *d* ≤ 30, ilgisiz tanımlayıcılar *d* ≈ 100 ve üstü. `P_(aday) (30) ≥ 0,9` ve `P_(aday) (100) ≤ 0,01` koşulunu sağlayan bir `(k, n_tab)` bul. *k* = 12 neden yetmez? **Cevap:**  *k* = 12: *p*(30) = 0,2163, *p*(100) = 0,002207. *P*(30) ≥ 0,9 için `(1 − 0,2163)^(n_tab) ≤ 0,1` ⇒ `n_tab ≥ ln 0,1/ln 0,7837 = 9,4`, yani `n_tab ≥ 10`. O zaman *P*(100) = 1 − (1 − 0,002207)¹⁰ = 0,0219 > 0,01. İki koşul birlikte sağlanmaz. *k* = 16: *p*(30) = 0,1275, *p*(100) = 0,000263. `n_tab = 24`: *P*(30) = 1 − 0,8725²⁴ = 0,962, *P*(100) = 1 − (1 − 0,000263)²⁴ = 0,0063. Koşul sağlanır. *k* = 20, `n_tab = 32` de sağlar (0,916; 0,00096). Denetim: `math.comb(256 - d, k) / math.comb(256, k)`.
3. **Düzgünleştirme ölçeği.** 7×7 Gauss çekirdeği için *σ* = 1 ve *σ* = 3'te Σ *w*²'yi ve *σ*ₙ = 10 gürültünün süzülmüş std'sini hesapla. Sürekli formül 1/(4*πσ*²) hangisinde iyi, hangisinde kötü yaklaşır? Neden? **Cevap:**  Kod satırı: `g = cv2.getGaussianKernel(7, s); w = g @ g.T; (w**2).sum()`. *σ* = 1: Σ *w*² = 0,07968, sürekli 0,07958; std 10√(0,07968) = 2,82. *σ* = 3: Σ *w*² = 0,02180, sürekli 0,00884; std 1,48. (*σ* = 2: 0,02678 ve 0,01989; std 1,64.) *σ* = 1'de çekirdek ±3*σ*'yı kapsar; kesme yok sayılır. *σ* = 3'te 7×7 pencere yalnız ±1*σ*'yı kapsar; kuyruk kesilir ve yeniden normalleştirilir, ağırlıklar düzgüne yaklaşır. 49 eşit ağırlıkta Σ *w*² = 1/49 = 0,0204 olurdu; 0,0218 buna yakındır. Ders: büyük *σ* seçeceksen pencereyi de büyüt (≈ 6*σ*, Ders 0005); yoksa gürültü beklenenden az düşer.

**Medium yazısı fikri.** Başlık: "256 soru, 32 bayt: ORB bir yamayı nasıl tanır?". Üç şekil: (1) Şekil 1'deki testler ve XOR + popcount; (2) Şekil 2'deki yoğunluk merkezi ve "90° dönünce açı tam 90° artar, tanımlayıcı birebir aynı" sonucu; (3) Şekil 7'deki SIFT-ORB doğruluk çubukları ve "ORB 4-13 kat hızlı, ölçek değişiminde daha zayıf" tablosu.

## Konu 3: RANSAC ve sağlam kestirim

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0009](0009-sift-olcek-uzayi-ve-tanimlayici.html)): Lowe oran testi *d*₁/*d*₂ < 0,8 bütün yanlış eşleşmeleri atar mı? Kalan yanlış eşleşmeler nasıl bir yapıdadır?

**Soru 2.** Soru 2 ([Aşama 1, Ders 0007](../../asama-1/lessons/0007-en-buyuk-olabilirlik-ve-map.html)): Ölçümler *y*ᵢ = *f*(*x*ᵢ; *θ*) + *n*ᵢ, *n**i* ~ 𝒩(0, σ²) bağımsız. *θ*'nın en büyük olabilirlik kestirimi hangi problemin çözümüdür?

**Soru 3.** Soru 3 ([Aşama 1, Ders 0002](../../asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html)): *S* simetrik, yarı pozitif tanımlı 2×2 matris. ‖*n*‖ = 1 kısıtıyla *n*ᵀ*Sn*'yi en küçükleyen *n* nedir? En küçük değer nedir?

### Neden gerekli

Görüntüden geometri kestiren her hat aynı sorunla karşılaşır: ölçümlerin bir kısmı yanlıştır. Eşleşmelerin %20-%60'ı yanlış olabilir. Yanlış eşleşme küçük bir gürültü değildir; bambaşka bir yerdedir. Buna aykırı değer (outlier) denir. Modele uyan ölçüme iç değer (inlier) denir.

- **En küçük kareler (least squares) dayanıksızdır.** Tek bir aykırı değer kestirimi istediğin kadar uzağa çeker (Bölüm 1). Elle örnekte beş doğru noktalı bir doğrunun eğimi 2'den 0,57'ye düşer.
- **Sonraki dersler buna dayanır.** Homografi (Ders 0012), temel matris (Ders 0015), esas matris ve göreli poz (Ders 0016), PnP ve SfM hepsi "eşleşmeler + sağlam kestirici" yapısındadır. Sağlam kestirici (robust estimator) çalışmazsa geometrinin geri kalanı çöker.
- **Süre bütçesi.** RANSAC'ın yineleme sayısı aykırı oranıyla üstel büyür. %50 aykırıda 8 noktalı bir modele 1 177 yineleme gerekir; 7 noktalıya 588; 5 noktalıya 146 (Bölüm 3). Doğru en küçük örneği ve doğru değişkeni (PROSAC, LO) seçmek gerçek zamanlı hatta milisaniye kazandırır.

Bu derste kamera karesi yerine OpenCV örnek görüntüleri kullanılır: `box.png` ve `box_in_scene.png`. Yöntemleri önce gerçek değeri bilinen sentetik veride (doğru, çember, homografi) sınarız.

### Sezgi

En küçük kareler bir oylama gibidir; ama her nokta oyunu artığının karesiyle verir. Uzaktaki tek nokta, yakındaki beş noktadan daha yüksek sesle bağırır. Şekil 1'de beş nokta tam olarak *y* = 2*x* + 1 üzerindedir. Altıncı nokta *x* = 5'te *y* = 1'dedir; olması gereken 11'dir. En küçük kareler doğrusu (turuncu) bu tek noktaya doğru yatar ve hiçbir noktadan geçmez.

RANSAC (RANdom SAmple Consensus, rastgele örnek uzlaşısı) oylamayı tersine çevirir (SZ §6.1.4). Önce modeli olabilecek en az sayıda noktadan kurar: doğru için iki nokta. Sonra her noktaya yalnız bir soru sorar: "Bu modele *t* uzaklıktan yakın mısın?" Evet diyenleri sayar. Uzaktaki nokta ne kadar uzakta olursa olsun en çok bir "hayır" oyu verir. Doğru iki nokta seçilirse beş nokta evet der. Aykırı noktayla kurulan bir model iki evet alır. En çok evet alan model kazanır.

![Tek aykırı değerli altı nokta: gerçek doğru, eşik bandı ve en küçük kareler doğrusu](gorsel/k3-sek-01.png)

*Şekil 1. Elle örneğin altı noktası (eksenlerde eşit ölçek). Mavi noktalar gerçek doğrunun üzerindedir; turuncu nokta aykırıdır. En küçük kareler doğrusu tek aykırı noktaya yatar. Bant, gerçek doğruya dik uzaklığı *t* = 1'den küçük olan bölgedir. Sağdaki sayılar Elle örnek kısmından ve kodun 1. bölümünden gelir.*

Bu fikrin bedeli rastgeleliktir. Hiç aykırı içermeyen bir örnek (temiz örnek) çekmek gerekir. Aykırı oranı arttıkça bu zorlaşır. Kaç kez denemek gerektiğini Bölüm 3 türetir. Sezgi şu: her deneme küçük bir başarı şansıdır; şanslar bağımsızsa başarısızlık olasılığı denemeyle üstel azalır.

İkinci sezgi: sayım kaba bir ölçüttür. Bandın içindeki her nokta eşit sayılır. Banda zar zor giren bir model ile tam ortadan geçen model aynı puanı alabilir (Şekil 1'de A ve B). MSAC, LO-RANSAC ve MAGSAC++ bu kabalığı farklı biçimlerde düzeltir. M-tahminciler (M-estimator) ise oylamayı yumuşatır: uzaktaki noktanın sesini kısar ama tümden kesmez.

### Matematik: adım adım

**Gösterim.** Veri *x*₁, …, *x*ₙ; model parametresi *θ*; artık (residual) *r*ᵢ(*θ*): *i*'nci ölçümün modelden işaretli uzaklığı. İç değer oranı *w*, aykırı oranı *ε* = 1 − *w*. En küçük örnek boyu *s*: modeli belirleyen en az nokta sayısı. İstenen başarı olasılığı (güven) *p*. Yineleme sayısı *N*. Eşik *t*. İç değer gürültüsünün standart sapması *σ*. SZ aynı nicelikleri başka harflerle yazar: iç değer olasılığı *p*, örnek boyu *k*, deneme sayısı *S*, başarı olasılığı *P* (SZ (6.29)-(6.30)). Biz müfredatın harflerini kullanıyoruz. Kod çıktısında ondalık ayırıcı noktadır; metinde virgüldür.

#### 1. Aykırı değer ve en küçük karelerin bozulması

Model *y* = *ax* + *b*. Artık *r*ᵢ = *y*ᵢ − (*ax*ᵢ + *b*). En küçük kareler *E*(*a*, *b*) = Σᵢ *r*ᵢ²'yi en küçükler.

![Türetme kartı: 1. Aykırı değer ve en küçük karelerin bozulması](gorsel/k3-tur-01.png)

*Türetme kartı: Aykırı değer ve en küçük karelerin bozulması (adımlar numaralı, sonuç kutusu en altta).*

#### 2. RANSAC döngüsü

Fischler ve Bolles (1981) yöntemi şöyle kurdu (SZ §6.1.4, s. 318-319):

![RANSAC döngüsü: örnek seç, dejenere denetimi, model kur, puanla, en iyiyi güncelle, yineleme sınırı, son iyileştirme](gorsel/k3-sek-02.png)

*Şekil 2. RANSAC döngüsü. Mavi kutular her yinelemede çalışır; yeşil kutu yalnız daha iyi bir model bulununca. Uyarlamalı yinelemede (Bölüm 4) *N* 5. adımda küçülür. LO-RANSAC'ın yerel iyileştirmesi (Bölüm 8) de 5. adımda çalışır. Kodda `ransac()` 1-6. adımları izler; 7. adım çağıran kodda yapılır.*

![Türetme kartı: 2. RANSAC döngüsü](gorsel/k3-tur-02.png)

*Türetme kartı: RANSAC döngüsü (adımlar numaralı).*

**Çember için en küçük örnek.** Üç noktadan geçen çember. Merkez *m*, yarıçap *R*: ‖*p*ⱼ − *m*‖² = *R*², *j* = 1, 2, 3.

![Türetme kartı: 2. RANSAC döngüsü](gorsel/k3-tur-03.png)

*Türetme kartı: RANSAC döngüsü (adımlar numaralı).*

**Çember artığı.** *r*ᵢ = ‖*x*ᵢ − *m*‖ − *R*: noktanın çembere en yakın uzaklığı (merkezden geçen ışın boyunca).

#### 3. Gereken yineleme sayısının türetmesi

**Varsayımlar.** (V1) Her yinelemenin örneği bağımsız çekilir. (V2) Bir örnekteki her nokta, ötekilerden bağımsız olarak *w* olasılıkla iç değerdir (yerine koyarak çekiliş ya da *n* ≫ *s*). (V3) Temiz bir örnek iyi bir model verir. Hepsi yaklaşıktır; kod V2 ve V3'ü ayrı ayrı sınar; V1 rastgele üreteçle sağlanır.

![Türetme kartı: 3. Gereken yineleme sayısının türetmesi](gorsel/k3-tur-04.png)

*Türetme kartı: Gereken yineleme sayısının türetmesi (adımlar numaralı).*

**Sayısal denetim.** SZ Tablo 6.2 (Stewart 1999, *P* = 0,99): *k* = 3, *p* = 0,5 için *S* = 35; *k* = 6, *p* = 0,6 için 97; *k* = 6, *p* = 0,5 için 293. Kod üçünü de aynı bulur. Aykırı oranına göre tablo (kod 2. bölüm):

![Tablo](gorsel/k3-tab-01.png)

Üç gözlem. (1) *N*, nokta sayısı *n*'ye bağlı değildir. (2) *s* arttıkça büyüme üsteldir: %70 aykırıda 2 noktalı model 49, 8 noktalı model 70 188 yineleme ister. Esas matris için 5 noktalı çözücünün (Ders 0016) 8 noktalı çözüme üstünlüğü budur. (3) Her yinelemede bütün *n* nokta puanlanır; toplam iş *N*·*n* ile orantılıdır.

**V2'nin sınanması: yerine koymadan çekiliş.** Gerçekte bir örnekte aynı nokta iki kez seçilmez. *n* noktanın *nw*'si iç değerse örneğin temiz olma olasılığı hipergeometriktir:

![Formül: q_{\text{koymadan}} = \frac{\binom{nw}{s}}{\binom{n}{s}} = \prod_{i=0}^{s-1}\frac{nw - i}{n - i} \;\le\; w^s .](gorsel/k3-form-01.png)

Her çarpan (*nw* − *i*)/(*n* − *i*) ≤ *w*'dur, çünkü *nw* − *i* ≤ *w*(*n* − *i*) ⇔ *i* ≥ *wi* ⇔ *w* ≤ 1. *n* = 100, *w* = 0,5, *s* = 8: *q* = 0,002885, oysa *w*⁸ = 0,003906. Formülün verdiği *N* = 1 177 ile gerçek başarı 0,99 değil, 1 − (1 − 0,002885)¹¹⁷⁷ = 0,967'dir. Kod 20 000 koşuda yerine koyarak 0,9897, koymadan 0,9676 ölçer. Küçük *n* ve büyük *s*'de formül iyimserdir. Düzeltme: *w*ˢ yerine çarpımı kullan ya da *p*'yi büyük seç.

**V3'ün sınanması.** Temiz örnek iyi model garantisi vermez. İki iç değer birbirine çok yakınsa gürültü doğrunun açısını büyük ölçüde bozar. Uzaklığı *d* olan iki noktanın dik gürültüleri *e*₁, *e*₂ ~ 𝒩(0, σ²) ise açı hatası yaklaşık (*e*₂ − *e*₁)/*d*, std'si √2 *σ*/*d* radyandır. *σ* = 1, *d* = 10: 8,1°. Böyle bir model banttaki iç değerlerin bir kısmını kaçırır. Bölüm 8'deki LO-RANSAC bunu düzeltir.

#### 4. Uyarlamalı yineleme sayısı

*w* genellikle bilinmez. Çözüm: *w*'yi çalışırken kestir.

![Türetme kartı: 4. Uyarlamalı yineleme sayısı](gorsel/k3-tur-05.png)

*Türetme kartı: Uyarlamalı yineleme sayısı (adımlar numaralı).*

**Neden güvenli.** O ana kadarki en iyi modelin iç değer oranı, gerçek modelin oranından genellikle küçüktür; gerçek model henüz bulunmamış olabilir. *ŵ* küçükse *N* büyük çıkar: hata tutucu yöndedir. *ŵ* yalnız artar, *N* yalnız azalır. İki uyarı. (a) Eşik bandı gerçek iç değerlerin yalnız %95'ini tutar (Bölüm 5); bu *ŵ*'yi biraz düşürür. (b) Bant içine düşen aykırılar *ŵ*'yi biraz artırır.

**Kodda.** 300 nokta, *ε* = 0,6. Gerçek *w* = 0,4 ile *N* = 27. Uyarlamalı koşunun geçmişi (yineleme, *ŵ*, *N*): (1; 0,0467; 2113), (2; 0,16; 178), (7; 0,4033; 26). Döngü 26'ncı yinelemede durur. 500 koşuda yineleme ortalaması 29,4, medyanı 28, en çok 60. Ortalama 27'nin biraz üstündedir. Nedeni V3'tür: iki noktalı model iç değerlerin bir kısmını kaçırır (sabit *N*'de ortalama 114 nokta, *ŵ* ≈ 0,38 → *N* ≈ 30); LO-RANSAC bunu düzeltir (Bölüm 8). (a) ile (b) gerçek modelin bandında birbirini neredeyse götürür (*ŵ* ≈ 121/300 → *N* ≈ 26).

#### 5. Eşik seçimi ve gürültü *σ* ile ilişkisi

Eşik keyfî bir sayı değildir. Gerçek iç değerlerin belli bir oranını (*α*, ör. 0,95) içeride bırakan uzaklıktır. Bunun için iç değer artığının dağılımını bilmek gerekir.

![Türetme kartı: 5. Eşik seçimi ve gürültü σ ile ilişkisi](gorsel/k3-tur-06.png)

*Türetme kartı: Eşik seçimi ve gürültü σ ile ilişkisi (adımlar numaralı, sonuç kutusu en altta).*

**Çemberde artık.** ‖*x*₀ + *e* − *m*‖ − *R*. *u* = (*x*₀ − *m*)/*R* birim radyal yön. İkinci mertebeye kadar Taylor: `‖Ru + e‖ ≈ R + u^T e + ‖e_(⊥)‖^2/2R`. Artık yaklaşık *u*ᵀ*e* ~ 𝒩(0, σ²); *R* ≫ *σ* iken *m* = 1 geçerlidir. Kod: radyal artık std'si 0,947 (*σ* = 1), |*r*| ≤ 1,96*σ* oranı 0,958. Örnek küçük (120 nokta); sapma örnekleme oynamasıdır.

**Ödünleşim.** Büyük *t*: bant aykırıları da içine alır; model aykırılara doğru çekilir ve yanlış modeller de çok oy alır. Küçük *t*: gerçek iç değerler dışarıda kalır; *ŵ* düşer, *N* büyür, son uydurma az noktayla yapılır.

***σ* bilinmiyorsa.** Ortanca mutlak sapma (MAD) kullanılır (SZ (B.20)). Standart normalde |*z*|'nin medyanı Φ⁻¹(0,75) = 0,6745'tir. Bu yüzden *σ̂* = MAD/0,6745 = 1,4826 MAD. SZ bu çarpanı yuvarlak olarak 1,4 yazar (SZ, s. 762). Dikkat: MAD'ı aykırılarla birlikte hesaplarsan kestirim büyür. Kod (*σ* = 1,5, gerçek modelin artıkları): *ε* = 0: 1,465; *ε* = 0,3: 2,231; *ε* = 0,5: 4,168. MAD'ı bir modelin iç değerlerinde hesapla; gerekirse eşikle birlikte yinele.

#### 6. İç değerlerle son en küçük kareler iyileştirmesi

En iyi model yalnız *s* noktadan kuruldu; gürültüsü büyüktür (Bölüm 3, V3). İç değerlerin hepsiyle yeniden uydurmak gürültüyü ortalar.

**Doğru: dik uzaklık karelerinin toplamı (total least squares).** Görüntüde iki koordinat da gürültülüdür; bu yüzden dikey artık değil dik artık kullanılır.

![Türetme kartı: 6. İç değerlerle son en küçük kareler iyileştirmesi](gorsel/k3-tur-07.png)

*Türetme kartı: İç değerlerle son en küçük kareler iyileştirmesi (adımlar numaralı).*

**Çember: Kåsa cebirsel uydurması.**

![Türetme kartı: 6. İç değerlerle son en küçük kareler iyileştirmesi](gorsel/k3-tur-08.png)

*Türetme kartı: İç değerlerle son en küçük kareler iyileştirmesi (adımlar numaralı).*

**Kodda.** Doğru (*ε* = 0,6): en küçük örnek modelinin açı hatası 0,159°; iç değerlerle TLS sonrası 0,060°. Bütün noktalarla TLS 0,55°, bütün noktalarla OLS eğimi 0,233 (gerçek 0,5). Çember: örnek modeli merkez (59,17; 50,19), *R* = 29,57; Kåsa ile (59,64; 50,12), *R* = 29,87; gerçek (60; 50), *R* = 30. Bütün noktalarla Kåsa (49,49; 45,64), *R* = 37,00.

#### 7. MSAC ve kesik kayıp

RANSAC puanı bant içindeki noktaları eşit sayar. MSAC (M-estimator SAmple Consensus; Torr ve Zisserman 2000) her iç değeri artığının karesiyle, her aykırıyı sabit *t*² ile cezalandırır:

![Formül: C_{\text{MSAC}}(\theta) = \sum_i \rho_t(r_i), \qquad \rho_t(r) = \min(r^2, t^2) = \begin{cases} r^2 & |r| \le t\\ t^2 & |r| > t\end{cases}.](gorsel/k3-form-02.png)

Bu, kesik kare kayıptır (truncated quadratic). Eşit iç değer sayısında artıkları küçük olan modeli seçer. Hesap maliyeti RANSAC ile aynıdır.

**Kesik kaybın türetmesi: karışım modeli.** Kesik kayıp keyfî değildir. Bir artığın dağılımını iki bileşenle yazalım: olasılık *w* ile iç değer (Gauss), 1 − *w* ile aykırı (genişliği *v* olan bir aralıkta tekdüze).

![Türetme kartı: 7. MSAC ve kesik kayıp](gorsel/k3-tur-09.png)

*Türetme kartı: MSAC ve kesik kayıp (adımlar numaralı).*

Yorum: eşik yalnız *σ*'ya değil, aykırı oranına ve aykırıların yayıldığı alana da bağlıdır. Aykırı az ve geniş alana yayılmışsa *t* büyür. MLESAC (Torr ve Zisserman 2000) toplamı yaklaşıklamadan bu karışım olabilirliğini doğrudan en büyükler ve *w*'yi de kestirir.

**Kodda.** Elle örnekte (Şekil 1) A ve B modellerinde 5 iç değer var; MSAC puanları 1,00 ve 1,64. 500 koşuluk deneyde (*ε* = 0,6, sabit *N* = 27) en küçük örnek modelinin medyan açı hatası RANSAC'ta 0,594°, MSAC'ta 0,583°. Bu düzende MSAC'ın tek başına kazancı küçüktür: aday modellerin hepsi aynı iki noktalı gürültüyü taşır. Kazanç, MSAC puanını yerel iyileştirmeyle birleştirince büyür (Bölüm 8).

#### 8. LO-RANSAC: yerel iyileştirme

Gözlem (Chum, Matas ve Kittler 2003): temiz bir örnekten kurulan model bile iç değerlerin bir kısmını kaçırır (Bölüm 3, V3). Sonuçları: (a) *ŵ* düşük çıkar, uyarlamalı *N* büyür; (b) en iyi model gürültülüdür.

![Türetme kartı: 8. LO-RANSAC: yerel iyileştirme](gorsel/k3-tur-10.png)

*Türetme kartı: LO-RANSAC: yerel iyileştirme (adımlar numaralı).*

**Kodda** (500 koşu, aynı veri ve aynı örnekler; son en küçük kareden önceki model):

![Tablo](gorsel/k3-tab-02.png)

Gerçek modelin bandına düşen gerçek iç değer ortalaması 114,1'dir. LO'lu yöntemlerin sayısı bunu biraz aşar; çünkü banda düşen birkaç aykırıyı da sayar. Açı hatası LO ile üç-dört kat küçülür. LightGlue makalesi göreli poz değerlendirmesinde düz RANSAC ile LO-RANSAC'ı ayrı ayrı raporlar; ikincisini daha üstün kestirici olarak anar (LG, s. 6-7).

#### 9. PROSAC: eşleşme kalitesine göre örnekleme

Eşleşmeler eşit değildir. Oran testinde *d*₁/*d*₂ küçük olan eşleşmenin doğru olma olasılığı daha yüksektir (Ders 0009). PROSAC (PROgressive SAmple Consensus; Chum ve Matas 2005) örnekleri önce en güvenilir eşleşmelerden çeker (SZ, s. 319).

![PROSAC: kaliteye göre sıralı liste ve büyüyen üst küme](gorsel/k3-sek-03.png)

*Şekil 3. PROSAC sıralı listenin başından örnekler. Üst küme *U*ₙ çizelgeye göre büyür. Kalite iç değerle ilintiliyse ilk örnekler büyük olasılıkla temizdir. Sıra bilgisizse PROSAC'ın ortalaması tekdüzeden biraz kötüdür (kod: 826'ya karşı 656), çünkü ilk adımlar küçük üst kümelere takılır; liste sonunda tekdüzeye döner.*

**Büyüme çizelgesinin türetmesi.** Hedef: PROSAC'ın üst kümeleri, tekdüze RANSAC'ın aynı kümelerden çekeceği örnek sayısı kadar kullanması.

![Türetme kartı: 9. PROSAC: eşleşme kalitesine göre örnekleme](gorsel/k3-tur-11.png)

*Türetme kartı: PROSAC: eşleşme kalitesine göre örnekleme (adımlar numaralı).*

**Kodda.** 500 eşleşme, *w* = 0,2, *s* = 4. Kalite iç değerde 𝒩(1; 0,5), aykırıda 𝒩(0; 0,5). Sıralı listenin ilk 20 / 50 / 100 öğesinde iç değer oranı 0,85/0,74/0,66. İlk temiz örneğe kadar yineleme (300 koşu): tekdüze medyan 445, ortalama 655,6 (kuram 1/*w*⁴ = 625); PROSAC medyan 1, ortalama 1,1. Sıra rastgeleyse PROSAC medyan 497, ortalama 825,8: tekdüzeden yaklaşık %26 kötü (300 koşuda std hata yaklaşık 40; fark yaklaşık 4 std hata). Olası neden: çizelgenin ilk adımları aynı küçük kümeden tekrar tekrar örnekler; o küme az iç değer içeriyorsa denemeler boşa gider. OpenCV'de `cv2.USAC_PROSAC` noktaların kaliteye göre sıralı verilmesini bekler.

#### 10. MAGSAC++: eşiksiz yaklaşım

RANSAC ve MSAC'ın ortak zayıflığı *t*'dir. *σ* bilinmez; görüntüden görüntüye, hatta görüntünün içinde değişir. MAGSAC (Barath, Matas ve Noskova 2019) ve MAGSAC++ (Barath ve ark. 2020) eşiği tek bir sayı olarak seçmez; *σ* üzerinden marjinalleştirir.

![Türetme kartı: 10. MAGSAC++: eşiksiz yaklaşım](gorsel/k3-tur-12.png)

*Türetme kartı: MAGSAC++: eşiksiz yaklaşım (adımlar numaralı).*

Ağırlık fonksiyonunun kapalı biçimi makalededir; kaynak notunda yoktur. Bu derste formülü yeniden yazmıyoruz. OpenCV'de kullanım: `cv2.findHomography(src, dst, cv2.USAC_MAGSAC, esik)`. Dönen maske yine eşikle hesaplanır; değişen, modelin eşiğe duyarlılığıdır.

**Kodda** (sentetik homografi, 400 eşleşme, %50 aykırı, *σ* = 1 px; ölçüt: 640×480 çerçevenin köşelerinde gerçek homografiye göre en büyük hata). Eşik 0,5'ten 20 piksele taranır. RANSAC'ın köşe hatası 0,64-1,55 px arasında oynar. USAC\_MAGSAC'ınki her eşikte 0,66 px'tir. İç değer sayısı ise eşikle değişir (MAGSAC: 30 → 203): maske eşikten gelir, model gelmez. `box` çiftinde eşik 0,5 → 20 px taranınca RANSAC modelinin köşeleri eşik 3 modeline göre 3,32 piksele kadar kayar; MAGSAC'ınki en çok 0,21 piksel. LightGlue makalesi homografi değerlendirmesinde OpenCV'nin USAC MAGSAC'ını kullanır ve eşiği her yöntem için ayrı ayarlar (LG, s. 15).

#### 11. M-tahminciler: Huber ve Cauchy

Başka bir yol: kare kaybı daha yavaş büyüyen bir *ρ* ile değiştirmek (SZ (6.25), (B.17)):

![Formül: E_{\text{RLS}}(\theta) = \sum_i \rho(r_i(\theta)) .](gorsel/k3-form-03.png)

![Türetme kartı: 11. M-tahminciler: Huber ve Cauchy](gorsel/k3-tur-13.png)

*Türetme kartı: M-tahminciler: Huber ve Cauchy (adımlar numaralı).*

**Huber kaybı** (Huber 1981). *k* eşiğinde kareden doğrusala geçer:

![Formül: \rho_H(r) = \begin{cases}\tfrac12 r^2 & |r| \le k\\ k|r| - \tfrac12 k^2 & |r| > k\end{cases}, \qquad \psi_H(r) = \begin{cases} r & |r| \le k\\ k\,\mathrm{sign}(r) & |r| > k\end{cases}, \qquad w_H(r) = \min\Big(1, \frac{k}{|r|}\Big).](gorsel/k3-form-04.png)

Denetim: |*r*| = *k*'da iki parça eşittir ((1/2)*k*² = *k*² − (1/2)*k*²) ve türevleri eşittir (*k*). `ρ_H` dışbükeydir (konveks); IRLS tek bir küresel en küçüğe yakınsar. `ψ_H` sınırlıdır: tek bir artığın etkisi en çok *k*'dır.

**Cauchy kaybı.**

![Formül: \rho_C(r) = \frac{c^2}{2}\ln\Big(1 + \frac{r^2}{c^2}\Big), \qquad \psi_C(r) = \frac{r}{1 + r^2/c^2}, \qquad w_C(r) = \frac{1}{1 + r^2/c^2}.](gorsel/k3-form-05.png)

Türetme: zincir kuralı, (*d*/*dr*) ln(1 + *r*²/*c*²) = (2*r*/*c*²)/(1 + *r*²/*c*²); *c*²/2 ile çarp. `ψ_C (r) → 0` (|*r*| → ∞): çok uzak nokta neredeyse hiç etkilemez (geri inen, redescending). Bedeli: `ρ_C` dışbükey değildir; IRLS yerel en küçüğe takılabilir. Başlangıç önemlidir. SZ (8.4)'teki Geman-McClure kaybı *x*²/(1 + *x*²/*a*²) de bu ailedendir ve daha da hızlı iner.

**Ölçek.** *k* ve *c*, *σ* biriminde seçilir. Yaygın seçimler *k* = 1,345 *σ* ve *c* = 2,385 *σ*: Gauss gürültüsünde en küçük karelere göre yaklaşık %95 verim verirler. *σ* bilinmiyorsa MAD ile kestirilir (Bölüm 5; SZ, s. 762).

**Kaldıraç.** Huber artığın etkisini sınırlar ama *x*'in etkisini sınırlamaz. Doğrusal modelde bir noktanın denkleme katkısı *x*ᵢ *ψ*(*r*ᵢ)'dir. *x*ᵢ çok büyükse ve aykırı nokta kestirimi kendine çekmişse artığı küçük kalır; ağırlığı düşmez. M-tahmincinin regresyondaki kırılma noktası bu yüzden kaldıraçlı aykırılarda yine 1/*n*'dir.

**RANSAC ile bağ.** MSAC'ın kesik karesi de bir M-tahminci kaybıdır: *ψ*ₜ(*r*) = *r* (|*r*| ≤ *t*), 0 (|*r*| > *t*). Dışbükey değildir ve çok sayıda yerel en küçüğü vardır. RANSAC, bu kaybı gradyanla değil rastgele örneklemeyle küresel olarak arar. SZ'nin önerisi bu birleşimdir: M-tahminciler aykırıların etkisini azaltır; ama başlangıçta çok aykırı varsa IRLS küresel en iyiye yakınsamayabilir; önce RANSAC ile iç değer kümesi bul (SZ, s. 318).

**Kodda.** Kendi IRLS'imiz `scipy.optimize.least_squares(loss='huber'|'cauchy', f_scale=k)` ile aynı sonucu verir: en büyük fark Huber'de 2,65·10⁻⁸, Cauchy'de 7,92·10⁻⁹. SciPy aynı *ρ*'yu (1/2)*c*²*ρ*₀(*r*²/*c*²) biçiminde yazar. Üç senaryoda 200 koşunun medyan |eğim hatası| (gerçek eğim 2, *σ* = 0,5):

![Tablo](gorsel/k3-tab-03.png)

Okuma. A'da M-tahminciler iyi çalışır; Cauchy RANSAC'tan bile iyidir, çünkü bütün iç değerleri yumuşak ağırlıkla kullanır. B'de kaldıraçlı aykırılar hem Huber'i hem LS'den başlayan Cauchy'yi bozar; LS'den bile kötü. C'de Huber ikinci yapıya doğru çekilir. RANSAC'tan başlayan Cauchy her senaryoda iyidir: önce küresel arama, sonra yerel yumuşak iyileştirme. MAGSAC++'ın fikri de budur.

#### 12. Kayıp fonksiyonlarının karşılaştırması

![LS, Huber, Cauchy ve MSAC için kayıp, etki ve ağırlık fonksiyonları](gorsel/k3-sek-04.png)

*Şekil 4. Solda kayıp *ρ*, ortada etki *ψ* = *ρ*′, sağda ağırlık *w* = *ψ*/*r*. Artık *σ* biriminde. LS'nin etkisi sınırsızdır. Huber'in etkisi *k*'da sabitlenir. Cauchy'nin etkisi tepe yapıp azalır. MSAC'ın etkisi *t*'de sıfıra düşer; ağırlığı 0-1'dir: RANSAC'ın sayımına artığın karesi eklenmiş hâli.*

#### 13. Dejenere örnekler

Dejenere örnek (degenerate sample): modeli tek anlamlı belirlemeyen en küçük örnek. Örnekler:

- **Doğru.** İki nokta çakışık: ‖*d*‖ = 0, normal tanımsız.
- **Çember.** Üç nokta doğrusal: det *A* = 0 (Bölüm 2). Neredeyse doğrusal üç nokta çok büyük yarıçaplı bir çember verir. Bu çember geniş bir yayı neredeyse düz bir doğru gibi geçer ve doğrusal bir aykırı yapının noktalarını iç değer sayabilir.
- **Homografi.** Dört noktanın üçü doğrusal (Ders 0012).
- **Temel matris.** Bütün noktalar tek bir düzlemde: veri dejenerelidir; örnek değil, verinin kendisi *F*'yi belirlemez (Ders 0015).

**Önlem.** (1) Modeli kurmadan önce ucuz bir denetim: determinant, koşul sayısı, örnek noktaları arasındaki en küçük uzaklık. (2) Fiziksel olmayan modeli ele: çok büyük yarıçap, çok küçük determinantlı homografi. (3) Dejenere örneği bir yineleme say; sayılmazsa döngü sonsuza kadar sürebilir. Kodda `cember_uc_nokta` |det *A*| < 10⁻⁹·max |*A*|² ya da `R > R_(en çok)` durumunda `None` döner. Doğru parçasındaki 50 noktadan çekilen 2 000 üçlünün 890'ı (*R* > 1000 sınırıyla) dejenere sayılır. Asıl çember koşusunda dejenere örnek çıkmadı; örneklerin çoğu doğru parçasından gelmez.

**Yapılı aykırı ve %50'nin üstü.** Çember verisinde aykırıların 50'si tek bir doğru üzerindedir. RANSAC çemberin 120 noktalık yapısını yine bulur: en çok oyu alan yapı çemberdir. Aykırılar çemberden daha büyük tek bir yapı kursaydı RANSAC onu seçerdi. Kırılma noktası "en büyük yapı" ölçütüne bağlıdır, aykırı oranına değil. Birden çok yapı varsa (iki düzlem, iki hareket) yapılar sırayla bulunur ve iç değerleri çıkarılır.

### Elle örnek

Altı nokta: (0, 1), (1, 3), (2, 5), (3, 7), (4, 9), (5, 1). İlk beşi *y* = 2*x* + 1 üzerindedir. Son noktanın doğru değeri 11'dir; ölçüm 1'dir: Δ = −10.

#### Adım 1: en küçük kareler

- *x̄* = 15/6 = 2,5. *ȳ* = 26/6 = 4,3333.
- *S*ₓₓ = 2,5² + 1,5² + 0,5² + 0,5² + 1,5² + 2,5² = 6,25 + 2,25 + 0,25 + 0,25 + 2,25 + 6,25 = 17,5.
- `S_xy = Σ(x_i − x̄)y_i = −2,5·1 − 1,5·3 − 0,5·5 + 0,5·7 + 1,5·9 + 2,5·1 = −2,5 − 4,5 − 2,5 + 3,5 + 13,5 + 2,5 = 10`.
- *a* = 10/17,5 = 0,5714. *b* = 4,3333 − 0,5714·2,5 = 2,9048. Gerçek *a* = 2, *b* = 1.

#### Adım 2: etki formülüyle denetim

- Temiz veride (*y*₆ = 11) LS kesin olarak *a* = 2, *b* = 1 verir.
- Δ*a* = (5 − 2,5)(−10)/17,5 = −25/17,5 = −1,4286 ⇒ *a* = 0,5714. Aynı sonuç.
- Δ*b* = −10/6 − 2,5·(−1,4286) = −1,6667 + 3,5714 = 1,9048 ⇒ *b* = 2,9048. Aynı sonuç.

#### Adım 3: iki RANSAC hipotezi (*t* = 1)

- **Hipotez 1: (1, 3) ve (4, 9).** *d* = (3, 6), ‖*d*‖ = √(45) = 6,7082. *n* = (−6, 3)/6,7082 = (−0,8944; 0,4472). *c* = *n*ᵀ(1, 3) = −0,8944 + 1,3416 = 0,4472. Dik uzaklıklar: ilk beşi 0. (5, 1): −0,8944·5 + 0,4472·1 − 0,4472 = −4,4721. Denetim: düşey sapma 10, doğrunun eğim açısının kosinüsü 1/√5; 10/√5 = 4,4721. İç değer: 5.
- **Hipotez 2: (0, 1) ve (5, 1).** *d* = (5, 0), *n* = (0, 1), *c* = 1: doğru *y* = 1. Uzaklıklar 0, 2, 4, 6, 8, 0. İç değer: 2.
- RANSAC hipotez 1'i seçer. 15 olası çiftin 10'u temizdir (`C52` = 10).

#### Adım 4: MSAC puanı

- **A: *y* = 2*x* + 1.** Uzaklıklar (0, 0, 0, 0, 0, −4,4721). MSAC = 0 + min(4,4721², 1) = 1,00.
- **B: *y* = 2*x* + 1,8.** Düşey kayma 0,8, dik uzaklık 0,8/√5 = 0,3578. İlk beşi −0,3578: hepsi iç değer (5). MSAC = 5·0,3578² + 1 = 5·0,128 + 1 = 1,64.
- RANSAC puanları eşit (5 ve 5). MSAC A'yı seçer.

#### Adım 5: yineleme sayısı

- *p* = 0,99, *w* = 0,5. ln(1 − *p*) = ln 0,01 = −4,6052.
- *s* = 2: ln(1 − 0,25) = ln 0,75 = −0,28768. Oran 16,008 ⇒ *N* = 17. Yaklaşık 4,6052/0,25 = 18,42.
- *s* = 3: ln 0,875 = −0,13353. Oran 34,49 ⇒ *N* = 35 (SZ Tablo 6.2).
- *s* = 4: ln 0,9375 = −0,064539. Oran 71,36 ⇒ *N* = 72.
- *s* = 8: ln(1 − 1/256) = −0,0039139. Oran 1176,6 ⇒ *N* = 1 177.
- Uyarlamalı (*s* = 2): *ŵ* = 0,3: ln(1 − 0,09) = −0,09431, oran 48,8 ⇒ *N* = 49. Daha iyi bir model *ŵ* = 0,45 verince: ln(1 − 0,2025) = −0,22627, oran 20,35 ⇒ *N* = 21. Yineleme sayacı 21'e ulaşınca dur.

#### Adım 6: eşik

- *σ* = 1,5 px. Doğruya uzaklık (*m* = 1): *t* = 1,96·1,5 = 2,94 px.
- 2B nokta hatası (*m* = 2): *t*² = 2 ln 20·*σ*² = 5,991·2,25 = 13,48, *t* = 3,67 px.

#### Adım 7: üç noktadan çember

- Noktalar *p*₁ = (7, 1), *p*₂ = (2, 6), *p*₃ = (−3, 1). *p*₂ − *p*₁ = (−5, 5), *p*₃ − *p*₁ = (−10, 0).
- *A* = 2·`[[−5, 5], [−10, 0]]` = `[[−10, 10], [−20, 0]]`. det *A* = (−10)(0) − (10)(−20) = 200.
- ‖*p*₁‖² = 50, ‖*p*₂‖² = 40, ‖*p*₃‖² = 10. *b* = (40 − 50, 10 − 50) = (−10, −40).
- İkinci satır: −20*m*ₓ = −40 ⇒ *m*ₓ = 2. Birinci satır: `−20 + 10m_y = −10` ⇒ `m_y = 1`. *R* = ‖(7, 1) − (2, 1)‖ = 5.
- Dejenere: (0, 0), (1, 1), (2, 2). *A* = 2·`[[1, 1], [2, 2]]`, det *A* = 4(2 − 2) = 0. Kod `None` döner.

#### Adım 8: Huber ve Cauchy ağırlıkları (*σ* = 1)

- *k* = 1,345, *c* = 2,385.
- *r* = 0,5: Huber *w* = 1 (|*r*| ≤ *k*). Cauchy 1/(1 + 0,0440) = 0,9579.
- *r* = 4: Huber 1,345/4 = 0,3362. Cauchy (4/2,385)² = 2,8128, 1/3,8128 = 0,2623.
- *r* = 10: Huber 0,1345. Cauchy (10/2,385)² = 17,580, 1/18,580 = 0,0538.

#### Adım 9: elle örnekte IRLS

Cauchy, *c* = 1, LS'den (*a* = 0,5714, *b* = 2,9048) başla. LS artıkları: 1 − 2,9048 = −1,905; 3 − 3,476 = −0,476; 5 − 4,048 = 0,952; 7 − 4,619 = 2,381; 9 − 5,190 = 3,810; 1 − 5,762 = −4,762. Ağırlık 1/(1 + *r*²): ilki 1/(1 + 3,628) = 0,2161; sonuncusu 1/(1 + 22,68) = 0,0422. Kod üç adımı basar:

- Adım 1: ağırlıklar (0,2161; 0,8152; 0,5244; 0,1499; 0,0645; 0,0422) ⇒ *a* = 1,2953, *b* = 1,8490.
- Adım 2: (0,5811; 0,9796; 0,7610; 0,3846; 0,2049; 0,0183) ⇒ *a* = 1,8466, *b* = 1,1767.
- Adım 3: (0,9697; 0,9995; 0,9833; 0,9256; 0,8396; 0,0112) ⇒ *a* = 1,9630, *b* = 1,0481.
- 10 adımda yakınsar: *a* = 1,9698, *b* = 1,0402. Aykırının ağırlığı sıfıra gitmez; küçük bir çekme kalır.
- Huber, *k* = 1: 15 adımda *a* = 1,7000, *b* = 1,4000. Huber aykırıyı sabit *k* kuvvetiyle çekmeye devam eder; Cauchy'ninki sönümlenir.

#### Adım 10: kodla denetim

Kodun 1. bölümü bütün ara sonuçları basar: *S*ₓₓ = 17,5, `S_xy = 10`; *a* = 0,5714, *b* = 2,9048; etki formülüyle aynı sayılar; *n* = (−0,8944; 0,4472), *c* = 0,4472; MSAC 1,00 ve 1,64; *N* = 17, 35, 72, 1177; *N* = 49 ve 21; ki-kare 3,8415 ve 5,9915; çember merkezi (2, 1), *R* = 5, det *A* = 200.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-4/kod/0011_ransac_saglam_kestirim.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0011_ransac_saglam_kestirim.py`. Yalnız CPU, yaklaşık 30-40 saniye. Tohum sabit (her bölüm kendi `default_rng` tohumunu kullanır; OpenCV için `cv2.setRNGSeed(0)`); süreler dışında iki çalıştırmanın çıktısı birebir aynı. Ortam: Python 3.12, NumPy 2.5.5, SciPy 1.18.1, OpenCV contrib 5.1.0, Matplotlib 3.11.2. Girdi: `asama-4/veri/opencv/box.png` ve `box_in_scene.png`; dosya yoksa kod indirme adresini yazar. Windows konsolunda Türkçe karakter için `PYTHONIOENCODING=utf-8` ayarla.

**Yardımcı fonksiyonlar.**

- `yineleme_sayisi(p, w, s)`: ⌈ln(1 − *p*)/ln(1 − *w*ˢ)⌉ (Bölüm 3). *w* = 1 ise 1, *w* = 0 ise sonsuz.
- `dogru_iki_nokta(P)`: normal biçimde doğru (*n*, *c*) (Bölüm 2); çakışık noktada `None`.
- `dogru_tls(P)`: ağırlık merkezi, saçılım matrisi, `np.linalg.eigh`'in en küçük özdeğerli özvektörü (Bölüm 6). `eigh` özdeğerleri artan sırada verir; bu yüzden ilk sütun.
- `dogru_artik(model, X)`: *Xn* − *c*, işaretli dik uzaklık.
- `cember_uc_nokta(P, R_en_cok)`: 2×2 doğrusal sistem (Bölüm 2); determinant ölçeğe göre küçükse ya da yarıçap `R_(en çok)`'u aşarsa dejenere (Bölüm 13).
- `cember_kasa(P)`: [*x* *y* 1](*D*, *E*, *F*)ᵀ = −(*x*² + *y*²), `np.linalg.lstsq` (Bölüm 6).
- `cember_artik`: ‖*x* − *m*‖ − *R*.
- `ransac(X, uydur, artik, s, esik, rng, ...)`: Şekil 2'deki döngü. `rng.choice(n, s, replace=False)` en küçük örneği çeker. `puan` iç fonksiyonu RANSAC'ta iç değer sayısının eksisini, MSAC'ta Σ min(*r*², *t*²)'yi döndürür; küçük puan iyidir. `lo=True` ise yeni en iyi modelde en çok 5 kez iç değerlerle `ls_uydur` çağrılır; puan iyileşmezse durur (Bölüm 8). `N_sabit` verilmezse her yeni en iyide *ŵ* ile *N* küçültülür (Bölüm 4). `kayit=True` ise (*k*, *ŵ*, *N*) geçmişi tutulur.
- `dogru_verisi(rng, n, eps, sigma, a, b, kutu)`: *y* = *ax* + *b* üzerinde izotrop gürültülü iç değerler ve 100×100 kutuda tekdüze aykırılar; etiket dizisi döner.
- `aci_farki(model, a)`: model doğrusunun yönü `(n_y, −n_x)` ile gerçek yön arasındaki açı (derece).
- `irls(Xm, yv, agirlik, theta0)`: Bölüm 11'in (a)-(c) adımları. `Xm * wv[:, None]`, *WX*'i köşegen matris kurmadan hesaplar; `np.linalg.solve` *X*ᵀ*WXθ* = *X*ᵀ*Wy*'yi çözer.
- `huber_w(k)`, `cauchy_w(c)`: ağırlık fonksiyonları; sıfıra bölmeyi önlemek için |*r*|'nin altı 10⁻¹² ile sınırlanır.
- `prosac_ornekleri(N, s, T_N, rng)`: Bölüm 9'daki çizelge (koddaki `N` ve `T_N`, metindeki *M* ve `T_M`'dir); üreteç olarak sonsuz sayıda örnek verir. `T_n_ust` tam sayı çizelge *T*′ₙ'dir.
- `dogru_dikey_iki`, `dikey_artik`: M-tahminci karşılaştırmasında RANSAC'ın da aynı (dikey) artığı kullanması için *y* = *ax* + *b* biçimi.
- `kose_hatasi(H, H_g)`: 640×480 çerçevenin dört köşesini iki homografiyle taşır, en büyük uzaklığı verir.

**Bölümler ve doğrulama ölçütleri.**

1. Elle örnek: her ara sonuç; etki formülü ile LS'nin eşitliği (eşik: 4 ondalıkta aynı sayı); IRLS adımları.
2. Yineleme sayısı: SZ Tablo 6.2'nin üç değeri (eşik: tam eşitlik); 20 000 koşuda başarı oranı. Yerine koyarak başarı ≥ *p* − 3·std hata olmalı (std hata ≈ 0,0007); yerine koymadan başarı hipergeometrik kurama uymalı.
3. Doğru RANSAC: uyarlamalı yineleme ortalaması ile kuramsal *N*; son LS'nin açı hatasını küçültmesi; 500 koşuda başarı oranı (açı hatası < 1°) ≥ 0,99; RANSAC / MSAC / LO karşılaştırması.
4. Eşik: yakalanan iç değer oranı 0,95'e ±0,005 içinde; MAD kestiriminin aykırıyla büyümesi.
5. Çember: RANSAC + Kåsa'nın gerçeğe yakınlığı; dejenere üçlü sayısı.
6. Başarı olasılığı: deney noktalarının kuram eğrisine uyması; Şekil 5.
7. PROSAC: ilk temiz örneğe kadar yineleme, sıralı ve rastgele sırada.
8. M-tahminci: IRLS ile SciPy farkı (eşik: 10⁻⁶); üç senaryoda karşılaştırma; Şekil 4.
9. OpenCV: sentetik homografide eşik taraması; `box` çiftinde iç değer, süre ve eşik taraması; Şekil 6.

Kodun tamamı:

```
"""Ders 0011 — RANSAC ve sağlam kestirim.

Bölümler:
  1. Elle örnek: tek aykırı değerle en küçük kareler, etki formülü, iki noktadan doğru,
     RANSAC ve MSAC puanı, yineleme sayısı, ki-kare eşiği, üç noktadan çember, Huber ve Cauchy ağırlığı
  2. Yineleme sayısı N = ln(1-p)/ln(1-w^s): SZ Tablo 6.2 denetimi ve deneyle denetim
     (yerine koyarak ve koymadan örnekleme)
  3. Doğru için RANSAC (NumPy): sabit N, uyarlamalı N, son en küçük kareler, MSAC, LO-RANSAC
  4. Eşik ve gürültü sigma: ki-kare eşiği, iç değer yakalama oranı, MAD ile sigma kestirimi
  5. Çember için RANSAC: üç nokta, dejenere örnek, Kasa iyileştirmesi
  6. Aykırı değer oranına göre başarı olasılığı: kuram ve deney (grafik)
  7. PROSAC: kaliteye göre sıralı örnekleme, ilk temiz örneğe kadar yineleme
  8. M-tahminciler: Huber ve Cauchy IRLS, scipy least_squares ile denetim, RANSAC ile karşılaştırma
  9. Homografide OpenCV: RANSAC, USAC_DEFAULT, USAC_PROSAC, USAC_MAGSAC; sentetik veride eşik taraması
     ve box / box_in_scene örnek görüntüleri (kamera karesi yerine)
Yalnız CPU, yaklaşık 30-40 saniye. Tohum sabit.
"""
import time
from math import comb
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats

KOK = Path(__file__).resolve().parent
VERI = KOK.parent / "veri" / "opencv"
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)


def baslik(metin):
    print(f"\n=== {metin} ===")


# ---------------------------------------------------------------------------
# Ortak yardımcılar
# ---------------------------------------------------------------------------
def yineleme_sayisi(p, w, s):
    """N = ln(1-p) / ln(1-w^s), yukarı yuvarlanır (SZ (6.30))."""
    if w >= 1.0:
        return 1
    if w <= 0.0:
        return np.inf
    return int(np.ceil(np.log(1 - p) / np.log(1 - w**s)))


def dogru_iki_nokta(P):
    """İki noktadan normal biçimde doğru: n·x = c, |n| = 1. Noktalar çakışıksa None (dejenere)."""
    d = P[1] - P[0]
    uz = np.hypot(d[0], d[1])
    if uz < 1e-9:
        return None
    n = np.array([-d[1], d[0]]) / uz        # yön vektörünü 90 derece döndür: normal
    return n, float(n @ P[0])


def dogru_tls(P):
    """Dik uzaklık karelerini en küçükleyen doğru: c = n·ortalama, n = saçılım matrisinin en küçük özvektörü."""
    m = P.mean(axis=0)
    Z = P - m
    ozdeger, ozvektor = np.linalg.eigh(Z.T @ Z)   # artan sırada özdeğer
    n = ozvektor[:, 0]
    return n, float(n @ m)


def dogru_artik(model, X):
    n, c = model
    return X @ n - c                         # işaretli dik uzaklık


def cember_uc_nokta(P, R_en_cok=1e4):
    """Üç noktadan çember. Doğrusal 2x2 sistem; det küçükse ya da yarıçap aşırı büyükse None."""
    A = 2.0 * np.array([P[1] - P[0], P[2] - P[0]])
    b = np.array([P[1] @ P[1] - P[0] @ P[0], P[2] @ P[2] - P[0] @ P[0]])
    olcek = np.abs(A).max() ** 2 + 1e-12
    if abs(np.linalg.det(A)) < 1e-9 * olcek:
        return None
    merkez = np.linalg.solve(A, b)
    R = float(np.linalg.norm(P[0] - merkez))
    if R > R_en_cok:
        return None
    return merkez, R


def cember_kasa(P):
    """Kasa cebirsel uydurması: x^2 + y^2 + D x + E y + F = 0 doğrusal en küçük kareler."""
    A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
    b = -(P[:, 0] ** 2 + P[:, 1] ** 2)
    D, E, F = np.linalg.lstsq(A, b, rcond=None)[0]
    merkez = np.array([-D / 2, -E / 2])
    return merkez, float(np.sqrt(merkez @ merkez - F))


def cember_artik(model, X):
    merkez, R = model
    return np.linalg.norm(X - merkez, axis=1) - R


def ransac(X, uydur, artik, s, esik, rng, p=0.99, N_sabit=None, N_en_cok=100_000,
           kayip="ransac", ls_uydur=None, lo=False, kayit=False):
    """Genel RANSAC / MSAC / LO-RANSAC döngüsü.

    N_sabit verilirse yineleme sayısı sabittir; verilmezse uyarlamalıdır (her yeni en iyi modelde
    w_hat = iç değer oranı ile N yeniden hesaplanır). Dejenere örnek de bir yineleme sayılır.
    Dönüş: model, iç değer maskesi, yineleme sayısı, dejenere örnek sayısı, N geçmişi.
    """
    n = len(X)
    t2 = esik**2

    def puan(r):                                   # küçük puan iyidir
        if kayip == "ransac":
            return -np.count_nonzero(r**2 <= t2)   # iç değer sayısının eksisi
        return np.minimum(r**2, t2).sum()          # MSAC: kesik kare kayıp

    en_iyi, en_iyi_puan = None, np.inf
    N = N_sabit if N_sabit is not None else N_en_cok
    k, dejenere, gecmis = 0, 0, []
    while k < N:
        k += 1
        idx = rng.choice(n, s, replace=False)      # en küçük örnek: s farklı nokta
        model = uydur(X[idx])
        if model is None:
            dejenere += 1
            continue
        r = artik(model, X)
        q = puan(r)
        if q < en_iyi_puan:
            if lo:                                 # yerel iyileştirme: iç değerlerle yinelenen LS
                for _ in range(5):
                    ic = r**2 <= t2
                    if ic.sum() <= s:
                        break
                    yeni = ls_uydur(X[ic])
                    r_yeni = artik(yeni, X)
                    q_yeni = puan(r_yeni)
                    if q_yeni >= q:
                        break
                    model, r, q = yeni, r_yeni, q_yeni
            en_iyi, en_iyi_puan = model, q
            w_hat = np.count_nonzero(r**2 <= t2) / n
            if N_sabit is None:
                N = min(N_en_cok, yineleme_sayisi(p, w_hat, s))
            if kayit:
                gecmis.append((k, round(float(w_hat), 4), int(N)))
    ic = artik(en_iyi, X) ** 2 <= t2
    return en_iyi, ic, k, dejenere, gecmis


def dogru_verisi(rng, n, eps, sigma=1.0, a=0.5, b=20.0, kutu=100.0):
    """y = a x + b doğrusu üzerinde izotrop gürültülü iç değerler + kutuda düzgün aykırı değerler."""
    n_ic = int(round(n * (1 - eps)))
    x = rng.uniform(0, kutu, n_ic)
    ic = np.column_stack([x, a * x + b]) + rng.normal(0, sigma, (n_ic, 2))
    dis = rng.uniform(0, kutu, (n - n_ic, 2))
    X = np.vstack([ic, dis])
    etiket = np.r_[np.ones(n_ic, bool), np.zeros(n - n_ic, bool)]
    return X, etiket


def aci_farki(model, a):
    """Model doğrusunun gerçek eğimli doğruyla açı farkı (derece)."""
    n = model[0]
    yon = np.array([n[1], -n[0]])
    gercek = np.array([1.0, a]) / np.hypot(1.0, a)
    return np.degrees(np.arccos(min(1.0, abs(yon @ gercek))))


# ---------------------------------------------------------------------------
# 1. Elle örnek
# ---------------------------------------------------------------------------
baslik("1. Elle örnek")
x = np.arange(6.0)
y = np.array([1.0, 3.0, 5.0, 7.0, 9.0, 1.0])            # son nokta aykırı: doğrusu 11 olmalı
X1 = np.column_stack([x, np.ones(6)])
a_ls, b_ls = np.linalg.lstsq(X1, y, rcond=None)[0]
xo, Sxx = x.mean(), ((x - x.mean()) ** 2).sum()
Sxy = ((x - xo) * y).sum()
print(f"x ortalama {xo:.4f}, y ortalama {y.mean():.4f}, Sxx {Sxx:.4f}, Sxy {Sxy:.4f}")
print(f"LS (6 nokta): a = {a_ls:.4f}, b = {b_ls:.4f}   (gerçek a = 2, b = 1)")
Delta = 1.0 - 11.0
da = (x[5] - xo) * Delta / Sxx
db = Delta / 6 - xo * da
print(f"etki formülü: Delta = {Delta:.0f}, da = {da:.4f}, db = {db:.4f} -> a = {2 + da:.4f}, b = {1 + db:.4f}")
for D in (-10, -100, -1000):
    print(f"  Delta = {D:6d}: a = {2 + (x[5] - xo) * D / Sxx:9.4f}")

P = np.column_stack([x, y])
n_, c_ = dogru_iki_nokta(P[[1, 4]])
r_ = dogru_artik((n_, c_), P)
print(f"(1,3) ve (4,9): n = {n_}, c = {c_:.4f}; dik uzaklıklar {r_}")
t = 1.0
print(f"t = {t}: iç değer sayısı {np.count_nonzero(np.abs(r_) <= t)}")
m2 = dogru_iki_nokta(P[[0, 5]])
r2 = dogru_artik(m2, P)
print(f"(0,1) ve (5,1): n = {m2[0]}, c = {m2[1]:.4f}; dik uzaklıklar {r2}; iç değer {np.count_nonzero(np.abs(r2) <= t)}")
# MSAC: aynı sayıda iç değer, farklı kalite
for ad, bb in (("A: y = 2x + 1", 1.0), ("B: y = 2x + 1.8", 1.8)):
    nB = np.array([-2.0, 1.0]) / np.sqrt(5.0)
    rB = P @ nB - bb / np.sqrt(5.0)
    print(f"{ad}: dik uzaklık {rB}, iç değer {np.count_nonzero(rB**2 <= t * t)}, "
          f"MSAC = {np.minimum(rB**2, t * t).sum():.4f}")
for s in (2, 3, 4, 8):
    kesin = np.log(1 - 0.99) / np.log(1 - 0.5**s)
    yaklasik = -np.log(1 - 0.99) / 0.5**s
    print(f"p=0.99, w=0.5, s={s}: ln(1-p)/ln(1-w^s) = {kesin:.4f} -> N = {yineleme_sayisi(0.99, 0.5, s)}; "
          f"yaklaşık -ln(1-p)/w^s = {yaklasik:.2f}")
for w in (0.3, 0.45):
    print(f"uyarlamalı: w_hat = {w}: N = {yineleme_sayisi(0.99, w, 2)}")
print(f"ki-kare 0.95 eşiği: m=1 -> {stats.chi2.ppf(0.95, 1):.4f}, m=2 -> {stats.chi2.ppf(0.95, 2):.4f}, "
      f"2 ln 20 = {2 * np.log(20):.4f}; sqrt: {np.sqrt(stats.chi2.ppf(0.95, 1)):.4f}, {np.sqrt(stats.chi2.ppf(0.95, 2)):.4f}")
Pc = np.array([[7.0, 1.0], [2.0, 6.0], [-3.0, 1.0]])
A_c = 2.0 * np.array([Pc[1] - Pc[0], Pc[2] - Pc[0]])
print(f"çember: A = {A_c.tolist()}, det(A) = {np.linalg.det(A_c):.1f}, model = {cember_uc_nokta(Pc)}")
print(f"doğrusal üç nokta (0,0),(1,1),(2,2): {cember_uc_nokta(np.array([[0.0, 0], [1, 1], [2, 2]]))}")
k_h, c_c = 1.345, 2.385
for r in (0.5, 4.0, 10.0):
    print(f"r = {r:4.1f}: Huber w = {min(1.0, k_h / r):.4f}, Cauchy w = {1 / (1 + (r / c_c) ** 2):.4f}")


def irls(Xm, yv, agirlik, theta0, yineleme=50, kayit=False):
    """theta = (X^T W X)^-1 X^T W y; ağırlık artıktan hesaplanır, W sabitken ağırlıklı LS çözülür."""
    theta = theta0.copy()
    for j in range(yineleme):
        r = yv - Xm @ theta
        wv = agirlik(r)
        Xw = Xm * wv[:, None]
        yeni = np.linalg.solve(Xm.T @ Xw, Xw.T @ yv)
        if kayit and j < 3:
            print(f"  IRLS adım {j + 1}: ağırlık {wv}, theta = {yeni}")
        if np.abs(yeni - theta).max() < 1e-10:
            theta = yeni
            break
        theta = yeni
    return theta, j + 1


def huber_w(k):
    return lambda r: np.minimum(1.0, k / np.maximum(np.abs(r), 1e-12))


def cauchy_w(c):
    return lambda r: 1.0 / (1.0 + (r / c) ** 2)


theta0 = np.array([a_ls, b_ls])
print("Cauchy (c = 1) IRLS, LS'den başlar:")
th_c, it_c = irls(X1, y, cauchy_w(1.0), theta0, kayit=True)
print(f"  yakınsama: {it_c} adım, a = {th_c[0]:.4f}, b = {th_c[1]:.4f}")
th_h, it_h = irls(X1, y, huber_w(1.0), theta0)
print(f"Huber (k = 1) IRLS: {it_h} adım, a = {th_h[0]:.4f}, b = {th_h[1]:.4f}")

# ---------------------------------------------------------------------------
# 2. Yineleme sayısı: tablo ve deney
# ---------------------------------------------------------------------------
baslik("2. Yineleme sayısı N = ln(1-p)/ln(1-w^s)")
print("SZ Tablo 6.2 (p = 0.99): k=3 p=0.5 S=35; k=6 p=0.6 S=97; k=6 p=0.5 S=293")
for s, w in ((3, 0.5), (6, 0.6), (6, 0.5)):
    print(f"  s={s}, w={w}: N = {yineleme_sayisi(0.99, w, s)}")
print("Gerekli N (p = 0.99):")
print("   eps  " + "".join(f"  s={s:<5d}" for s in (2, 3, 4, 5, 7, 8)))
for eps in (0.1, 0.3, 0.5, 0.7, 0.8):
    print(f"  {eps:4.1f}  " + "".join(f"  {yineleme_sayisi(0.99, 1 - eps, s):<7d}" for s in (2, 3, 4, 5, 7, 8)))

rng = np.random.default_rng(0)
R = 20_000                                     # bağımsız RANSAC koşusu sayısı
n_nokta = 100
print(f"Deney: {R} koşu, her koşuda N örnek; n = {n_nokta} nokta. Başarı = en az bir örnekte bütün noktalar iç değer.")
print("  s   w    N    kuram 1-(1-w^s)^N   yerine koyarak   koymadan (hipergeometrik)  koymadan kuramı")
for s, w in ((2, 0.5), (3, 0.5), (4, 0.5), (8, 0.5), (2, 0.3), (4, 0.7)):
    N = yineleme_sayisi(0.99, w, s)
    kuram = 1 - (1 - w**s) ** N
    n_ic = int(w * n_nokta)
    # yerine koyarak: bir örnekteki iç değer sayısı Binom(s, w)
    ic_b = rng.binomial(s, w, size=(R, N))
    bas_b = (ic_b == s).any(axis=1).mean()
    # yerine koymadan: iç değer sayısı hipergeometrik (n_ic iyi, n - n_ic kötü, s çekiliş)
    ic_h = rng.hypergeometric(n_ic, n_nokta - n_ic, s, size=(R, N))
    bas_h = (ic_h == s).any(axis=1).mean()
    q_h = comb(n_ic, s) / comb(n_nokta, s)
    kuram_h = 1 - (1 - q_h) ** N
    print(f"  {s}  {w:.1f} {N:5d}   {kuram:.4f}              {bas_b:.4f}           {bas_h:.4f}                     {kuram_h:.4f}")

# ---------------------------------------------------------------------------
# 3. Doğru için RANSAC
# ---------------------------------------------------------------------------
baslik("3. Doğru için RANSAC (NumPy)")
rng = np.random.default_rng(1)
a_g, b_g, sig = 0.5, 20.0, 1.0
Xd, etiket = dogru_verisi(rng, 300, 0.6, sigma=sig, a=a_g, b=b_g)
esik = 1.96 * sig
print(f"veri: 300 nokta, aykırı oranı 0.6, sigma = {sig}, eşik t = 1.96 sigma = {esik:.2f}")
N_kuram = yineleme_sayisi(0.99, 0.4, 2)
print(f"gerçek w = 0.4 ile N = {N_kuram}")
model, ic, k, dej, gecmis = ransac(Xd, dogru_iki_nokta, dogru_artik, 2, esik, rng, kayit=True)
print(f"uyarlamalı RANSAC: {k} yineleme, dejenere {dej}; N geçmişi (yineleme, w_hat, N): {gecmis}")
print(f"  en iyi modelin iç değeri {ic.sum()}, gerçek iç değerlerden yakalanan {np.count_nonzero(ic & etiket)} / {etiket.sum()}, "
      f"aykırıdan iç değer sayılan {np.count_nonzero(ic & ~etiket)}")
print(f"  açı hatası: en küçük örnek modeli {aci_farki(model, a_g):.4f} derece")
model_ls = dogru_tls(Xd[ic])
ic2 = np.abs(dogru_artik(model_ls, Xd)) <= esik
print(f"  son LS (iç değerlerle TLS): açı hatası {aci_farki(model_ls, a_g):.4f} derece, iç değer {ic2.sum()}")
model_tum = dogru_tls(Xd)
print(f"  karşılaştırma: bütün noktalarla TLS açı hatası {aci_farki(model_tum, a_g):.2f} derece")
X_ols = np.column_stack([Xd[:, 0], np.ones(len(Xd))])
print(f"  karşılaştırma: bütün noktalarla OLS a = {np.linalg.lstsq(X_ols, Xd[:, 1], rcond=None)[0]}")

# uyarlamalı yinelemenin ortalaması ve başarı (500 koşu)
kos = 500
yin, bas = [], 0
for _ in range(kos):
    Xd_, et_ = dogru_verisi(rng, 300, 0.6, sigma=sig, a=a_g, b=b_g)
    m_, ic_, k_, _, _ = ransac(Xd_, dogru_iki_nokta, dogru_artik, 2, esik, rng)
    yin.append(k_)
    bas += aci_farki(dogru_tls(Xd_[ic_]), a_g) < 1.0
print(f"uyarlamalı, {kos} koşu: yineleme ortalama {np.mean(yin):.1f}, medyan {np.median(yin):.0f}, "
      f"en çok {np.max(yin)}; kuram N = {N_kuram}; son LS sonrası açı hatası < 1 derece oranı {bas / kos:.3f}")

# RANSAC, MSAC, LO-RANSAC karşılaştırması: sabit N ile
print(f"Karşılaştırma ({kos} koşu, eps = 0.6, sigma = 1, sabit N = {N_kuram}, son LS'den ÖNCEKİ model):")
print("  yöntem          açı hatası medyan  p90      iç değer ort.  gerçek iç değer ort.  açı hatası > 10 derece olan koşu")
sonuc = {}
for ad, kw in (("RANSAC", dict(kayip="ransac")), ("MSAC", dict(kayip="msac")),
               ("LO-RANSAC", dict(kayip="ransac", lo=True, ls_uydur=dogru_tls)),
               ("LO-MSAC", dict(kayip="msac", lo=True, ls_uydur=dogru_tls))):
    rng_k = np.random.default_rng(7)             # her yöntem aynı veri ve aynı örneklerle
    hatalar, ic_say, ger_say = [], [], []
    for _ in range(kos):
        Xd_, et_ = dogru_verisi(rng_k, 300, 0.6, sigma=sig, a=a_g, b=b_g)
        m_, ic_, _, _, _ = ransac(Xd_, dogru_iki_nokta, dogru_artik, 2, esik, rng_k, N_sabit=N_kuram, **kw)
        hatalar.append(aci_farki(m_, a_g))
        ic_say.append(ic_.sum())
        ger_say.append(np.count_nonzero(np.abs(Xd_[et_] @ np.array([-a_g, 1]) / np.hypot(1, a_g)
                                                - b_g / np.hypot(1, a_g)) <= esik))
    hatalar = np.array(hatalar)
    sonuc[ad] = hatalar
    print(f"  {ad:<14s}  {np.median(hatalar):8.4f}          {np.percentile(hatalar, 90):7.4f}  {np.mean(ic_say):8.1f}       "
          f"{np.mean(ger_say):8.1f}              {np.count_nonzero(hatalar > 10)}")

# ---------------------------------------------------------------------------
# 4. Eşik ve sigma
# ---------------------------------------------------------------------------
baslik("4. Eşik ve gürültü sigma")
rng = np.random.default_rng(2)
sig = 1.5
n_ic = 100_000
xs = rng.uniform(0, 100, n_ic)
Pn = np.column_stack([xs, a_g * xs + b_g]) + rng.normal(0, sig, (n_ic, 2))
n_g = np.array([-a_g, 1.0]) / np.hypot(1, a_g)
r_d = Pn @ n_g - b_g / np.hypot(1, a_g)
print(f"izotrop 2B gürültü sigma = {sig}: dik uzaklık std ölçülen {r_d.std():.4f} (kuram {sig})")
for m, ad in ((1, "doğruya uzaklık"), (2, "2B nokta hatası")):
    t_m = np.sqrt(stats.chi2.ppf(0.95, m)) * sig
    if m == 1:
        oran = np.mean(np.abs(r_d) <= t_m)
    else:
        e2 = rng.normal(0, sig, (n_ic, 2))
        oran = np.mean(np.linalg.norm(e2, axis=1) <= t_m)
    print(f"  m = {m} ({ad}): t = sqrt({stats.chi2.ppf(0.95, m):.4f}) sigma = {t_m:.4f}; yakalanan iç değer oranı {oran:.4f}")
for kat in (1.0, 2.0, 3.0):
    print(f"  m = 1, t = {kat:.0f} sigma: yakalanan {np.mean(np.abs(r_d) <= kat * sig):.4f} "
          f"(kuram {2 * stats.norm.cdf(kat) - 1:.4f})")
# MAD ile sigma kestirimi
for eps in (0.0, 0.3, 0.5):
    n_dis = int(eps / (1 - eps) * 2000) if eps > 0 else 0
    r_ic = r_d[:2000]
    r_dis = rng.uniform(-50, 50, n_dis)
    r_tum = np.r_[r_ic, r_dis]
    mad = np.median(np.abs(r_tum))
    print(f"  MAD (gerçek modelin artıkları, eps = {eps}): 1.4826 MAD = {1.4826 * mad:.4f}  (gerçek sigma {sig})")

# ---------------------------------------------------------------------------
# 5. Çember için RANSAC
# ---------------------------------------------------------------------------
baslik("5. Çember için RANSAC")
rng = np.random.default_rng(3)
merkez_g, R_g, sig_c = np.array([60.0, 50.0]), 30.0, 1.0
aci = rng.uniform(0, 1.5 * np.pi, 120)                  # 270 derecelik yay
C_ic = merkez_g + R_g * np.column_stack([np.cos(aci), np.sin(aci)]) + rng.normal(0, sig_c, (120, 2))
xl = rng.uniform(0, 100, 50)                             # yapılı aykırı: bir doğru parçası
C_dog = np.column_stack([xl, 0.2 * xl + 5]) + rng.normal(0, 0.3, (50, 2))
C_dis = rng.uniform(0, 100, (80, 2))
Xc = np.vstack([C_ic, C_dog, C_dis])
et_c = np.r_[np.ones(120, bool), np.zeros(130, bool)]
esik_c = 1.96 * sig_c
print(f"veri: 120 iç değer (270 derece yay), 50 nokta bir doğruda, 80 düzgün aykırı; w = {120 / 250:.2f}; eşik {esik_c:.2f}")
print(f"gerçek w ile N (s = 3) = {yineleme_sayisi(0.99, 0.48, 3)}")
model_c, ic_c, k_c, dej_c, gecmis_c = ransac(Xc, cember_uc_nokta, cember_artik, 3, esik_c, rng, kayit=True)
print(f"uyarlamalı RANSAC: {k_c} yineleme, dejenere örnek {dej_c}; N geçmişi {gecmis_c}")
print(f"  örnek modeli: merkez {model_c[0]}, R = {model_c[1]:.4f}")
model_k = cember_kasa(Xc[ic_c])
print(f"  Kasa (iç değerlerle): merkez {model_k[0]}, R = {model_k[1]:.4f}; gerçek merkez {merkez_g}, R = {R_g}")
print(f"  iç değer {ic_c.sum()}, gerçekten yakalanan {np.count_nonzero(ic_c & et_c)}, aykırıdan {np.count_nonzero(ic_c & ~et_c)}")
print(f"  bütün noktalarla Kasa: merkez {cember_kasa(Xc)[0]}, R = {cember_kasa(Xc)[1]:.2f}")
# Dejenere örnek oranı: yalnız doğru parçasından üç nokta seçilirse
dej_say = 0
for _ in range(2000):
    if cember_uc_nokta(C_dog[rng.choice(50, 3, replace=False)], R_en_cok=1e3) is None:
        dej_say += 1
print(f"doğru parçasından 2000 üçlü: R > 1000 ya da det ~ 0 olan (dejenere) {dej_say}")
radyal = cember_artik((merkez_g, R_g), C_ic)
print(f"radyal artık std {radyal.std():.4f} (sigma = {sig_c}); |r| <= 1.96 sigma oranı {np.mean(np.abs(radyal) <= esik_c):.4f}")

# ---------------------------------------------------------------------------
# 6. Başarı olasılığı grafiği
# ---------------------------------------------------------------------------
baslik("6. Aykırı değer oranına göre başarı olasılığı")
rng = np.random.default_rng(4)
N_sabit = 50
eps_kuram = np.linspace(0, 0.95, 200)
eps_deney = np.arange(0.1, 0.95, 0.1)
fig, eks = plt.subplots(1, 2, figsize=(11, 4.2))
renk = {2: "C0", 3: "C1", 4: "C2", 8: "C3"}
print(f"N = {N_sabit} örnek, n = 200 nokta (koymadan), 4000 koşu")
for s in (2, 3, 4, 8):
    eks[0].plot(eps_kuram, 1 - (1 - (1 - eps_kuram) ** s) ** N_sabit, color=renk[s], label=f"s = {s} (kuram)")
    den = []
    for e in eps_deney:
        n_ic = int(round(200 * (1 - e)))
        h = rng.hypergeometric(n_ic, 200 - n_ic, s, size=(4000, N_sabit))
        den.append((h == s).any(axis=1).mean())
    eks[0].plot(eps_deney, den, "o", color=renk[s], ms=4)
    print(f"  s = {s}: " + ", ".join(f"eps {e:.1f}: {d:.3f} (kuram {1 - (1 - (1 - e) ** s) ** N_sabit:.3f})"
                                     for e, d in zip(eps_deney[::2], den[::2])))
    eks[1].semilogy(eps_kuram[:-10], [yineleme_sayisi(0.99, 1 - e, s) for e in eps_kuram[:-10]],
                    color=renk[s], label=f"s = {s}")
eks[0].set_xlabel("aykırı değer oranı ε = 1 − w")
eks[0].set_ylabel("başarı olasılığı")
eks[0].set_title(f"N = {N_sabit} örnekte en az bir temiz örnek")
eks[0].legend(fontsize=8)
eks[0].grid(alpha=0.3)
eks[1].set_xlabel("aykırı değer oranı ε")
eks[1].set_ylabel("gerekli N (p = 0,99)")
eks[1].set_title("N = ln(1−p) / ln(1−w^s)")
eks[1].legend(fontsize=8)
eks[1].grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(CIKTI / "0011_basari_olasiligi.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------------------
# 7. PROSAC
# ---------------------------------------------------------------------------
baslik("7. PROSAC: kaliteye göre sıralı örnekleme")


def prosac_ornekleri(N, s, T_N, rng):
    """Chum-Matas 2005 büyüme çizelgesi: sıralı listenin ilk n öğesinden örnek üretir (üreteç)."""
    n = s
    T_n = T_N
    for i in range(s):
        T_n *= (n - i) / (N - i)                  # T_s = T_N C(s,s)/C(N,s)
    T_n_ust = 1                                   # T'_n: tam sayı çizelge
    t = 0
    while True:
        t += 1
        if t == T_n_ust and n < N:
            T_yeni = T_n * (n + 1) / (n + 1 - s)  # T_{n+1} = T_n (n+1)/(n+1-s)
            T_n_ust += int(np.ceil(T_yeni - T_n))
            T_n = T_yeni
            n += 1
        if T_n_ust < t:
            yield rng.choice(n, s, replace=False)
        else:                                     # n'inci öğe zorunlu, kalan s-1 öğe ilk n-1'den
            yield np.r_[rng.choice(n - 1, s - 1, replace=False), n - 1]


rng = np.random.default_rng(5)
N_es, w_es, s_p = 500, 0.2, 4
print(f"{N_es} eşleşme, iç değer oranı {w_es}, s = {s_p} (homografi). Kalite: iç değerde N(1, 0.5), aykırıda N(0, 0.5)")
print(f"tekdüze örneklemede ilk temiz örneğe beklenen yineleme 1/w^s = {1 / w_es**s_p:.0f}")
ilk_u, ilk_p = [], []
for kos_i in range(300):
    ic_m = np.zeros(N_es, bool)
    ic_m[: int(w_es * N_es)] = True
    kalite = np.where(ic_m, rng.normal(1, 0.5, N_es), rng.normal(0, 0.5, N_es))
    sira = np.argsort(-kalite)
    ic_sira = ic_m[sira]                          # kaliteye göre sıralı listede iç değer mi
    if kos_i == 0:
        print(f"  ilk koşu: sıralı listenin ilk 20 / 50 / 100 öğesinde iç değer oranı "
              f"{ic_sira[:20].mean():.2f} / {ic_sira[:50].mean():.2f} / {ic_sira[:100].mean():.2f}")
    for j in range(1, 100_000):
        if ic_m[rng.choice(N_es, s_p, replace=False)].all():
            ilk_u.append(j)
            break
    for j, idx in enumerate(prosac_ornekleri(N_es, s_p, 200_000, rng), start=1):
        if ic_sira[idx].all():
            ilk_p.append(j)
            break
print(f"  ilk temiz örneğe kadar yineleme (300 koşu): tekdüze medyan {np.median(ilk_u):.0f}, ortalama {np.mean(ilk_u):.1f}; "
      f"PROSAC medyan {np.median(ilk_p):.0f}, ortalama {np.mean(ilk_p):.1f}")
# kalite bilgisi işe yaramazsa: rastgele sıra
ilk_r = []
for kos_i in range(300):
    ic_r = rng.permutation(np.r_[np.ones(int(w_es * N_es), bool), np.zeros(N_es - int(w_es * N_es), bool)])
    for j, idx in enumerate(prosac_ornekleri(N_es, s_p, 200_000, rng), start=1):
        if ic_r[idx].all():
            ilk_r.append(j)
            break
print(f"  kalite rastgele (bilgisiz sıra): PROSAC medyan {np.median(ilk_r):.0f}, ortalama {np.mean(ilk_r):.1f}")
# çizelgenin ilk adımları (küçük örnek)
T = [1.0]
for n in range(2, 6):
    T.append(T[-1] * (n + 1) / (n + 1 - 2))
print(f"  çizelge oranı s = 2: T3/T2 = {3 / 1:.3f}, T4/T3 = {4 / 2:.3f}, T5/T4 = {5 / 3:.3f}")

# ---------------------------------------------------------------------------
# 8. M-tahminciler
# ---------------------------------------------------------------------------
baslik("8. M-tahminciler: Huber ve Cauchy IRLS")
rng = np.random.default_rng(6)
sig_m = 0.5
k_h, c_c = 1.345 * sig_m, 2.385 * sig_m


def m_verisi(rng, senaryo):
    n = 100
    x = rng.uniform(0, 10, n)
    yv = 2.0 * x + 1.0 + rng.normal(0, sig_m, n)
    if senaryo == "A":                            # %20 dağınık, y yönünde kaba hata
        j = rng.choice(n, 20, replace=False)
        yv[j] = rng.uniform(-20, 40, 20)
    elif senaryo == "B":                          # %20 kaldıraç: x uzakta, y yanlış
        j = rng.choice(n, 20, replace=False)
        x[j] = rng.uniform(18, 20, 20)
        yv[j] = rng.normal(0, 1, 20)
    elif senaryo == "C":                          # %45 ikinci bir doğru
        j = rng.choice(n, 45, replace=False)
        yv[j] = -1.0 * x[j] + 25 + rng.normal(0, sig_m, 45)
    return x, yv


def dogru_dikey_iki(P):
    if abs(P[1, 0] - P[0, 0]) < 1e-9:
        return None
    a = (P[1, 1] - P[0, 1]) / (P[1, 0] - P[0, 0])
    return np.array([a, P[0, 1] - a * P[0, 0]])


def dikey_artik(theta, P):
    return P[:, 1] - (theta[0] * P[:, 0] + theta[1])


# IRLS ile scipy least_squares denetimi
x_m, y_m = m_verisi(rng, "A")
Xm = np.column_stack([x_m, np.ones_like(x_m)])
th0 = np.linalg.lstsq(Xm, y_m, rcond=None)[0]
for ad, wf, kayip_ad, olcek in (("Huber", huber_w(k_h), "huber", k_h), ("Cauchy", cauchy_w(c_c), "cauchy", c_c)):
    th_i, adim = irls(Xm, y_m, wf, th0, yineleme=200)
    sp = optimize.least_squares(lambda th: y_m - Xm @ th, th0, loss=kayip_ad, f_scale=olcek,
                                xtol=1e-14, ftol=1e-14, gtol=1e-14).x
    print(f"{ad}: IRLS ({adim} adım) {th_i}, scipy least_squares(loss='{kayip_ad}') {sp}, "
          f"en büyük fark {np.abs(th_i - sp).max():.2e}")

print("Eğim / kesişim (gerçek 2, 1); 200 koşunun medyan |eğim hatası|:")
print("  senaryo                 LS       Huber    Cauchy(LS'den)  Cauchy(RANSAC'tan)  RANSAC+LS")
for sen, ad in (("A", "A: %20 dağınık"), ("B", "B: %20 kaldıraç"), ("C", "C: %45 ikinci doğru")):
    hata = {k: [] for k in ("LS", "Huber", "CauchyLS", "CauchyR", "RANSAC")}
    for _ in range(200):
        x_m, y_m = m_verisi(rng, sen)
        Xm = np.column_stack([x_m, np.ones_like(x_m)])
        Pm = np.column_stack([x_m, y_m])
        th_ls = np.linalg.lstsq(Xm, y_m, rcond=None)[0]
        th_h, _ = irls(Xm, y_m, huber_w(k_h), th_ls)
        th_cl, _ = irls(Xm, y_m, cauchy_w(c_c), th_ls)
        m_r, ic_r, _, _, _ = ransac(Pm, dogru_dikey_iki, dikey_artik, 2, 1.96 * sig_m, rng)
        th_r = np.linalg.lstsq(Xm[ic_r], y_m[ic_r], rcond=None)[0]
        th_cr, _ = irls(Xm, y_m, cauchy_w(c_c), th_r)
        for kk, th in (("LS", th_ls), ("Huber", th_h), ("CauchyLS", th_cl), ("CauchyR", th_cr), ("RANSAC", th_r)):
            hata[kk].append(abs(th[0] - 2.0))
    print(f"  {ad:<22s}" + "".join(f"  {np.median(v):7.4f}" for v in hata.values()))

# kayıp, etki ve ağırlık fonksiyonları grafiği
r = np.linspace(-6, 6, 601)
t_m = 2.0
fonk = {
    "LS": (r**2 / 2, r, np.ones_like(r)),
    "Huber k=1,345": (np.where(np.abs(r) <= 1.345, r**2 / 2, 1.345 * np.abs(r) - 1.345**2 / 2),
                      np.clip(r, -1.345, 1.345), np.minimum(1, 1.345 / np.maximum(np.abs(r), 1e-12))),
    "Cauchy c=2,385": (2.385**2 / 2 * np.log1p((r / 2.385) ** 2), r / (1 + (r / 2.385) ** 2), 1 / (1 + (r / 2.385) ** 2)),
    "MSAC t=2": (np.minimum(r**2, t_m**2) / 2, np.where(np.abs(r) <= t_m, r, 0), (np.abs(r) <= t_m).astype(float)),
}
fig, eks = plt.subplots(1, 3, figsize=(12, 3.6))
for (ad, (rho, psi, wv)), c in zip(fonk.items(), ("C7", "C0", "C1", "C3")):
    eks[0].plot(r, rho, color=c, label=ad)
    eks[1].plot(r, psi, color=c, label=ad)
    eks[2].plot(r, wv, color=c, label=ad)
eks[0].set_ylim(0, 8)
for e, b in zip(eks, ("kayıp ρ(r)", "etki ψ(r) = ρ'(r)", "ağırlık w(r) = ψ(r)/r")):
    e.set_title(b)
    e.set_xlabel("artık r (σ birimi)")
    e.grid(alpha=0.3)
eks[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0011_m_tahminci.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------------------
# 9. Homografide OpenCV yöntemleri
# ---------------------------------------------------------------------------
baslik("9. OpenCV: RANSAC, USAC_DEFAULT, USAC_PROSAC, USAC_MAGSAC")
yontemler = {"RANSAC": cv2.RANSAC, "USAC_DEFAULT": cv2.USAC_DEFAULT,
             "USAC_PROSAC": cv2.USAC_PROSAC, "USAC_MAGSAC": cv2.USAC_MAGSAC}


def kose_hatasi(H, H_g, w=640, h=480):
    k = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64).reshape(-1, 1, 2)
    return np.linalg.norm(cv2.perspectiveTransform(k, H) - cv2.perspectiveTransform(k, H_g), axis=2).max()


rng = np.random.default_rng(8)
H_g = np.array([[0.9, 0.05, 30.0], [-0.04, 0.95, 20.0], [1e-4, -5e-5, 1.0]])
n_h, eps_h, sig_h = 400, 0.5, 1.0
src = rng.uniform([0, 0], [640, 480], (n_h, 2))
dst = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H_g).reshape(-1, 2)
n_ic_h = int(n_h * (1 - eps_h))
dst[:n_ic_h] += rng.normal(0, sig_h, (n_ic_h, 2))
dst[n_ic_h:] = rng.uniform([0, 0], [640, 480], (n_h - n_ic_h, 2))
kalite = np.r_[rng.normal(1, 0.5, n_ic_h), rng.normal(0, 0.5, n_h - n_ic_h)]
sira = np.argsort(-kalite)                       # PROSAC için kaliteye göre sıralı
src_s, dst_s = src[sira].astype(np.float32), dst[sira].astype(np.float32)
print(f"sentetik: {n_h} eşleşme, aykırı oranı {eps_h}, sigma {sig_h} px; ölçüt: 640x480 köşelerinde en büyük hata (px)")
esikler = [0.5, 1, 2, 3, 5, 8, 12, 20]
print("  eşik(px) " + "".join(f"{e:>8}" for e in esikler))
tarama = {}
for ad, bay in yontemler.items():
    satir_h, satir_i = [], []
    for e in esikler:
        cv2.setRNGSeed(0)
        H, mask = cv2.findHomography(src_s, dst_s, bay, e, maxIters=10000, confidence=0.999)
        satir_h.append(kose_hatasi(H, H_g) if H is not None else np.nan)
        satir_i.append(int(mask.sum()) if mask is not None else 0)
    tarama[ad] = (satir_h, satir_i)
    print(f"  {ad:<13s}" + "".join(f"{v:8.2f}" for v in satir_h) + "   köşe hatası")
    print(f"  {'':<13s}" + "".join(f"{v:8d}" for v in satir_i) + "   iç değer")
print(f"  gerçek iç değer sayısı {n_ic_h}; 1.96 sigma ve 2.45 sigma eşikleri {1.96 * sig_h:.2f}, {2.45 * sig_h:.2f} px")

# box / box_in_scene
yol1, yol2 = VERI / "box.png", VERI / "box_in_scene.png"
for yol in (yol1, yol2):
    if not yol.exists():
        print(f"{yol.name} yok; indir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{yol.name}")
        raise SystemExit
g1 = cv2.imread(str(yol1), cv2.IMREAD_GRAYSCALE)
g2 = cv2.imread(str(yol2), cv2.IMREAD_GRAYSCALE)
sift = cv2.SIFT_create()
k1, d1 = sift.detectAndCompute(g1, None)
k2, d2 = sift.detectAndCompute(g2, None)
eslesme = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
iyi = [(m.queryIdx, m.trainIdx, m.distance / n.distance) for m, n in eslesme if m.distance < 0.8 * n.distance]
iyi.sort(key=lambda t: t[2])                     # oran küçük = kalite yüksek (PROSAC sırası)
p1 = np.float32([k1[i].pt for i, _, _ in iyi])
p2 = np.float32([k2[j].pt for _, j, _ in iyi])
print(f"box.png {g1.shape[::-1]}, box_in_scene.png {g2.shape[::-1]}; SIFT {len(k1)} / {len(k2)} nokta; "
      f"oran testi 0.8 sonrası {len(iyi)} eşleşme")
print("  yöntem          eşik  iç değer  süre medyan (ms)")
H_ref = {}
for ad, bay in yontemler.items():
    for e in (3.0,):
        sureler = []
        for tekrar in range(23):
            cv2.setRNGSeed(0)
            t0 = time.perf_counter()
            H, mask = cv2.findHomography(p1, p2, bay, e)
            sureler.append((time.perf_counter() - t0) * 1000)
        H_ref[ad] = H
        print(f"  {ad:<14s}  {e:4.1f}  {int(mask.sum()):6d}    {np.median(sureler[3:]):8.3f}")
h1, w1 = g1.shape
kose = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2)
print("  eşik taraması (iç değer sayısı ve kutu köşelerinin RANSAC eşik 3 modeline göre en büyük kayması, px):")
print("  eşik(px)      " + "".join(f"{e:>8}" for e in esikler))
kutu_tarama = {}
for ad in ("RANSAC", "USAC_MAGSAC"):
    ics, kay = [], []
    for e in esikler:
        cv2.setRNGSeed(0)
        H, mask = cv2.findHomography(p1, p2, yontemler[ad], e)
        ics.append(int(mask.sum()))
        kay.append(np.linalg.norm(cv2.perspectiveTransform(kose, H) - cv2.perspectiveTransform(kose, H_ref["RANSAC"]),
                                  axis=2).max())
    kutu_tarama[ad] = (ics, kay)
    print(f"  {ad:<13s}" + "".join(f"{v:8d}" for v in ics) + "   iç değer")
    print(f"  {'':<13s}" + "".join(f"{v:8.2f}" for v in kay) + "   köşe kayması")

# Şekil: doğru, çember, kutu eşleşmeleri ve eşik taraması
fig, eks = plt.subplots(2, 2, figsize=(11, 8.6))
e = eks[0, 0]
e.plot(Xd[~ic, 0], Xd[~ic, 1], ".", color="0.6", ms=4, label="aykırı (RANSAC'a göre)")
e.plot(Xd[ic, 0], Xd[ic, 1], ".", color="C2", ms=4, label="iç değer")
xx = np.array([0, 100])
nl, cl = model_tum
e.plot(xx, (cl - nl[0] * xx) / nl[1], "C3--", label="bütün noktalarla TLS")
nl, cl = model_ls
e.plot(xx, (cl - nl[0] * xx) / nl[1], "C0-", label="RANSAC + son LS")
e.set_title("Doğru: %60 aykırı, σ = 1")
e.legend(fontsize=8)
e.set_aspect("equal")
e = eks[0, 1]
e.plot(Xc[~ic_c, 0], Xc[~ic_c, 1], ".", color="0.6", ms=4, label="aykırı")
e.plot(Xc[ic_c, 0], Xc[ic_c, 1], ".", color="C2", ms=4, label="iç değer")
tt = np.linspace(0, 2 * np.pi, 300)
mk, Rk = cember_kasa(Xc)
e.plot(mk[0] + Rk * np.cos(tt), mk[1] + Rk * np.sin(tt), "C3--", label="bütün noktalarla Kasa")
mk, Rk = model_k
e.plot(mk[0] + Rk * np.cos(tt), mk[1] + Rk * np.sin(tt), "C0-", label="RANSAC + Kasa")
e.set_title("Çember: yay + doğru parçası + düzgün aykırı")
e.legend(fontsize=8, loc="upper right")
e.set_aspect("equal")
e = eks[1, 0]
H, mask = cv2.findHomography(p1, p2, cv2.USAC_MAGSAC, 3.0)
sol =cv2.cvtColor(np.pad(g1, ((0, max(0, g2.shape[0] - h1)), (0, 0))), cv2.COLOR_GRAY2RGB)
tuval = np.hstack([sol, cv2.cvtColor(g2, cv2.COLOR_GRAY2RGB)])
e.imshow(tuval)
m_ = mask.ravel().astype(bool)
for (a1, a2), ok in zip(zip(p1, p2), m_):
    e.plot([a1[0], a2[0] + w1], [a1[1], a2[1]], "-", color="C2" if ok else "C3", lw=0.6, alpha=0.8 if ok else 0.5)
kose_s = cv2.perspectiveTransform(kose, H).reshape(-1, 2)
kose_s = np.vstack([kose_s, kose_s[:1]])
e.plot(kose_s[:, 0] + w1, kose_s[:, 1], "C0-", lw=2)
e.set_title(f"box → box_in_scene: USAC_MAGSAC iç değer {m_.sum()} / {len(m_)}")
e.axis("off")
e = eks[1, 1]
for ad, c in zip(yontemler, ("C3", "C1", "C4", "C0")):
    e.semilogy(esikler, np.maximum(tarama[ad][0], 1e-2), "o-", color=c, label=ad)
e.set_xlabel("eşik (px)")
e.set_ylabel("köşe hatası (px)")
e.set_title("Sentetik homografi: %50 aykırı, σ = 1 px")
e.legend(fontsize=8)
e.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(CIKTI / "0011_dogru_cember_homografi.png", dpi=110)
plt.close(fig)
print("\nPNG: 0011_basari_olasiligi.png, 0011_m_tahminci.png, 0011_dogru_cember_homografi.png")
```

Çıktı (bu makinede; süreler dışında tohumla birebir tekrarlanır):

```

=== 1. Elle örnek ===
x ortalama 2.5000, y ortalama 4.3333, Sxx 17.5000, Sxy 10.0000
LS (6 nokta): a = 0.5714, b = 2.9048   (gerçek a = 2, b = 1)
etki formülü: Delta = -10, da = -1.4286, db = 1.9048 -> a = 0.5714, b = 2.9048
  Delta =    -10: a =    0.5714
  Delta =   -100: a =  -12.2857
  Delta =  -1000: a = -140.8571
(1,3) ve (4,9): n = [-0.8944  0.4472], c = 0.4472; dik uzaklıklar [ 0.      0.      0.      0.     -0.     -4.4721]
t = 1.0: iç değer sayısı 5
(0,1) ve (5,1): n = [-0.  1.], c = 1.0000; dik uzaklıklar [0. 2. 4. 6. 8. 0.]; iç değer 2
A: y = 2x + 1: dik uzaklık [ 0.      0.      0.      0.     -0.     -4.4721], iç değer 5, MSAC = 1.0000
B: y = 2x + 1.8: dik uzaklık [-0.3578 -0.3578 -0.3578 -0.3578 -0.3578 -4.8299], iç değer 5, MSAC = 1.6400
p=0.99, w=0.5, s=2: ln(1-p)/ln(1-w^s) = 16.0078 -> N = 17; yaklaşık -ln(1-p)/w^s = 18.42
p=0.99, w=0.5, s=3: ln(1-p)/ln(1-w^s) = 34.4875 -> N = 35; yaklaşık -ln(1-p)/w^s = 36.84
p=0.99, w=0.5, s=4: ln(1-p)/ln(1-w^s) = 71.3554 -> N = 72; yaklaşık -ln(1-p)/w^s = 73.68
p=0.99, w=0.5, s=8: ln(1-p)/ln(1-w^s) = 1176.6195 -> N = 1177; yaklaşık -ln(1-p)/w^s = 1178.92
uyarlamalı: w_hat = 0.3: N = 49
uyarlamalı: w_hat = 0.45: N = 21
ki-kare 0.95 eşiği: m=1 -> 3.8415, m=2 -> 5.9915, 2 ln 20 = 5.9915; sqrt: 1.9600, 2.4477
çember: A = [[-10.0, 10.0], [-20.0, 0.0]], det(A) = 200.0, model = (array([2., 1.]), 5.0)
doğrusal üç nokta (0,0),(1,1),(2,2): None
r =  0.5: Huber w = 1.0000, Cauchy w = 0.9579
r =  4.0: Huber w = 0.3362, Cauchy w = 0.2623
r = 10.0: Huber w = 0.1345, Cauchy w = 0.0538
Cauchy (c = 1) IRLS, LS'den başlar:
  IRLS adım 1: ağırlık [0.2161 0.8152 0.5244 0.1499 0.0645 0.0422], theta = [1.2953 1.849 ]
  IRLS adım 2: ağırlık [0.5811 0.9796 0.761  0.3846 0.2049 0.0183], theta = [1.8466 1.1767]
  IRLS adım 3: ağırlık [0.9697 0.9995 0.9833 0.9256 0.8396 0.0112], theta = [1.963  1.0481]
  yakınsama: 10 adım, a = 1.9698, b = 1.0402
Huber (k = 1) IRLS: 15 adım, a = 1.7000, b = 1.4000

=== 2. Yineleme sayısı N = ln(1-p)/ln(1-w^s) ===
SZ Tablo 6.2 (p = 0.99): k=3 p=0.5 S=35; k=6 p=0.6 S=97; k=6 p=0.5 S=293
  s=3, w=0.5: N = 35
  s=6, w=0.6: N = 97
  s=6, w=0.5: N = 293
Gerekli N (p = 0.99):
   eps    s=2      s=3      s=4      s=5      s=7      s=8    
   0.1    3        4        5        6        8        9      
   0.3    7        11       17       26       54       78     
   0.5    17       35       72       146      588      1177   
   0.7    49       169      567      1893     21055    70188  
   0.8    113      574      2876     14389    359777   1798893
Deney: 20000 koşu, her koşuda N örnek; n = 100 nokta. Başarı = en az bir örnekte bütün noktalar iç değer.
  s   w    N    kuram 1-(1-w^s)^N   yerine koyarak   koymadan (hipergeometrik)  koymadan kuramı
  2  0.5    17   0.9925              0.9916           0.9917                     0.9920
  3  0.5    35   0.9907              0.9910           0.9885                     0.9891
  4  0.5    72   0.9904              0.9895           0.9879                     0.9872
  8  0.5  1177   0.9900              0.9897           0.9676                     0.9666
  2  0.3    49   0.9902              0.9907           0.9890                     0.9890
  4  0.7    17   0.9906              0.9919           0.9891                     0.9892

=== 3. Doğru için RANSAC (NumPy) ===
veri: 300 nokta, aykırı oranı 0.6, sigma = 1.0, eşik t = 1.96 sigma = 1.96
gerçek w = 0.4 ile N = 27
uyarlamalı RANSAC: 26 yineleme, dejenere 0; N geçmişi (yineleme, w_hat, N): [(1, 0.0467, 2113), (2, 0.16, 178), (7, 0.4033, 26)]
  en iyi modelin iç değeri 121, gerçek iç değerlerden yakalanan 114 / 120, aykırıdan iç değer sayılan 7
  açı hatası: en küçük örnek modeli 0.1586 derece
  son LS (iç değerlerle TLS): açı hatası 0.0600 derece, iç değer 122
  karşılaştırma: bütün noktalarla TLS açı hatası 0.55 derece
  karşılaştırma: bütün noktalarla OLS a = [ 0.2326 36.5095]
uyarlamalı, 500 koşu: yineleme ortalama 29.4, medyan 28, en çok 60; kuram N = 27; son LS sonrası açı hatası < 1 derece oranı 0.992
Karşılaştırma (500 koşu, eps = 0.6, sigma = 1, sabit N = 27, son LS'den ÖNCEKİ model):
  yöntem          açı hatası medyan  p90      iç değer ort.  gerçek iç değer ort.  açı hatası > 10 derece olan koşu
  RANSAC            0.5936           1.6616     114.0          114.1              0
  MSAC              0.5833           1.6786     113.7          114.1              0
  LO-RANSAC         0.2049           0.5558     121.8          114.1              0
  LO-MSAC           0.1327           0.3743     121.3          114.1              0

=== 4. Eşik ve gürültü sigma ===
izotrop 2B gürültü sigma = 1.5: dik uzaklık std ölçülen 1.5029 (kuram 1.5)
  m = 1 (doğruya uzaklık): t = sqrt(3.8415) sigma = 2.9399; yakalanan iç değer oranı 0.9492
  m = 2 (2B nokta hatası): t = sqrt(5.9915) sigma = 3.6716; yakalanan iç değer oranı 0.9497
  m = 1, t = 1 sigma: yakalanan 0.6811 (kuram 0.6827)
  m = 1, t = 2 sigma: yakalanan 0.9538 (kuram 0.9545)
  m = 1, t = 3 sigma: yakalanan 0.9973 (kuram 0.9973)
  MAD (gerçek modelin artıkları, eps = 0.0): 1.4826 MAD = 1.4652  (gerçek sigma 1.5)
  MAD (gerçek modelin artıkları, eps = 0.3): 1.4826 MAD = 2.2314  (gerçek sigma 1.5)
  MAD (gerçek modelin artıkları, eps = 0.5): 1.4826 MAD = 4.1683  (gerçek sigma 1.5)

=== 5. Çember için RANSAC ===
veri: 120 iç değer (270 derece yay), 50 nokta bir doğruda, 80 düzgün aykırı; w = 0.48; eşik 1.96
gerçek w ile N (s = 3) = 40
uyarlamalı RANSAC: 48 yineleme, dejenere örnek 0; N geçmişi [(1, 0.144, 1540), (6, 0.196, 610), (7, 0.372, 88), (14, 0.452, 48)]
  örnek modeli: merkez [59.1658 50.191 ], R = 29.5746
  Kasa (iç değerlerle): merkez [59.6416 50.1233], R = 29.8718; gerçek merkez [60. 50.], R = 30.0
  iç değer 113, gerçekten yakalanan 109, aykırıdan 4
  bütün noktalarla Kasa: merkez [49.491 45.643], R = 37.00
doğru parçasından 2000 üçlü: R > 1000 ya da det ~ 0 olan (dejenere) 890
radyal artık std 0.9471 (sigma = 1.0); |r| <= 1.96 sigma oranı 0.9583

=== 6. Aykırı değer oranına göre başarı olasılığı ===
N = 50 örnek, n = 200 nokta (koymadan), 4000 koşu
  s = 2: eps 0.1: 1.000 (kuram 1.000), eps 0.3: 1.000 (kuram 1.000), eps 0.5: 1.000 (kuram 1.000), eps 0.7: 0.990 (kuram 0.991), eps 0.9: 0.362 (kuram 0.395)
  s = 3: eps 0.1: 1.000 (kuram 1.000), eps 0.3: 1.000 (kuram 1.000), eps 0.5: 0.999 (kuram 0.999), eps 0.7: 0.744 (kuram 0.746), eps 0.9: 0.041 (kuram 0.049)
  s = 4: eps 0.1: 1.000 (kuram 1.000), eps 0.3: 1.000 (kuram 1.000), eps 0.5: 0.956 (kuram 0.960), eps 0.7: 0.318 (kuram 0.334), eps 0.9: 0.003 (kuram 0.005)
  s = 8: eps 0.1: 1.000 (kuram 1.000), eps 0.3: 0.942 (kuram 0.949), eps 0.5: 0.158 (kuram 0.178), eps 0.7: 0.004 (kuram 0.003), eps 0.9: 0.000 (kuram 0.000)

=== 7. PROSAC: kaliteye göre sıralı örnekleme ===
500 eşleşme, iç değer oranı 0.2, s = 4 (homografi). Kalite: iç değerde N(1, 0.5), aykırıda N(0, 0.5)
tekdüze örneklemede ilk temiz örneğe beklenen yineleme 1/w^s = 625
  ilk koşu: sıralı listenin ilk 20 / 50 / 100 öğesinde iç değer oranı 0.85 / 0.74 / 0.66
  ilk temiz örneğe kadar yineleme (300 koşu): tekdüze medyan 445, ortalama 655.6; PROSAC medyan 1, ortalama 1.1
  kalite rastgele (bilgisiz sıra): PROSAC medyan 497, ortalama 825.8
  çizelge oranı s = 2: T3/T2 = 3.000, T4/T3 = 2.000, T5/T4 = 1.667

=== 8. M-tahminciler: Huber ve Cauchy IRLS ===
Huber: IRLS (13 adım) [1.9995 1.0183], scipy least_squares(loss='huber') [1.9995 1.0183], en büyük fark 2.65e-08
Cauchy: IRLS (16 adım) [2.0113 1.0077], scipy least_squares(loss='cauchy') [2.0113 1.0077], en büyük fark 7.92e-09
Eğim / kesişim (gerçek 2, 1); 200 koşunun medyan |eğim hatası|:
  senaryo                 LS       Huber    Cauchy(LS'den)  Cauchy(RANSAC'tan)  RANSAC+LS
  A: %20 dağınık           0.4534   0.0213   0.0127   0.0127   0.0230
  B: %20 kaldıraç          2.3069   2.5675   2.5834   0.0237   0.0208
  C: %45 ikinci doğru      1.3611   0.2176   0.0320   0.0318   0.0232

=== 9. OpenCV: RANSAC, USAC_DEFAULT, USAC_PROSAC, USAC_MAGSAC ===
sentetik: 400 eşleşme, aykırı oranı 0.5, sigma 1.0 px; ölçüt: 640x480 köşelerinde en büyük hata (px)
  eşik(px)      0.5       1       2       3       5       8      12      20
  RANSAC           1.37    0.81    1.55    0.78    0.76    0.68    0.64    0.67   köşe hatası
                     30      91     165     198     201     201     202     203   iç değer
  USAC_DEFAULT     1.36    1.31    0.59    0.66    0.68    0.68    0.64    0.66   köşe hatası
                     35      92     177     199     201     201     202     203   iç değer
  USAC_PROSAC      1.14    1.23    0.75    0.66    0.68    0.68    0.64    0.66   köşe hatası
                     34      90     177     199     201     201     202     203   iç değer
  USAC_MAGSAC      0.66    0.66    0.66    0.66    0.66    0.66    0.66    0.66   köşe hatası
                     30      88     177     199     201     201     202     203   iç değer
  gerçek iç değer sayısı 200; 1.96 sigma ve 2.45 sigma eşikleri 1.96, 2.45 px
box.png (324, 223), box_in_scene.png (512, 384); SIFT 604 / 969 nokta; oran testi 0.8 sonrası 94 eşleşme
  yöntem          eşik  iç değer  süre medyan (ms)
  RANSAC           3.0      79       0.408
  USAC_DEFAULT     3.0      79       0.772
  USAC_PROSAC      3.0      79       0.059
  USAC_MAGSAC      3.0      79       0.171
  eşik taraması (iç değer sayısı ve kutu köşelerinin RANSAC eşik 3 modeline göre en büyük kayması, px):
  eşik(px)           0.5       1       2       3       5       8      12      20
  RANSAC             57      73      78      79      79      79      79      80   iç değer
                   1.29    0.39    0.22    0.00    0.00    0.00    0.00    3.32   köşe kayması
  USAC_MAGSAC        65      73      79      79      79      79      79      80   iç değer
                   0.20    0.16    0.21    0.21    0.21    0.04    0.07    0.16   köşe kayması

PNG: 0011_basari_olasiligi.png, 0011_m_tahminci.png, 0011_dogru_cember_homografi.png
```

**Doğrulama sonuçları.**

- **Formül ve deney.** Yerine koyarak çekilişte 6 düzenin hepsinde başarı 0,9895-0,9919; kuram sütunundan en çok 0,0013 uzakta (std hata yaklaşık 0,0007). Yerine koymadan çekilişte *s* = 8, *n* = 100: 0,9676; hipergeometrik kuram 0,9666. Formülün V2 varsayımı küçük *n* ve büyük *s*'de bozulur.
- **Başarı olasılığı eğrisi.** *N* = 50, *n* = 200: deney noktaları kurama 0,033 içinde uyar; çoğu biraz altındadır. Fark yine yerine koymadan çekilişten gelir; *ε* ve *s* büyüdükçe artar (*s* = 8, *ε* = 0,5: 0,158'e karşı 0,178).
- **Uyarlamalı yineleme.** 500 koşu, ortalama 29,4, kuram 27; son LS'den sonra açı hatası 1°'den küçük olan koşu oranı 0,992.
- **Eşik.** 0,9492 ve 0,9497; hedef 0,95.
- **IRLS = SciPy.** Fark 2,65·10⁻⁸ ve 7,92·10⁻⁹; eşik 10⁻⁶.
- **Çember.** RANSAC + Kåsa merkezi gerçekten 0,38 birim, yarıçapı 0,13 birim uzakta; bütün noktalarla Kåsa 11,4 birim ve 7 birim uzakta.
- **`box` çifti.** Dört yöntem de eşik 3 pikselde 94 eşleşmenin 79'unu iç değer bulur. Süreler milisaniyenin altındadır ve çalıştırmadan çalıştırmaya oynar (bu makinede 23 tekrarın son 20'sinin medyanı): USAC\_PROSAC en hızlı, USAC\_DEFAULT en yavaş. USAC\_DEFAULT yerel iyileştirme de yapar; bu küçük problemde ek iş süreye yansır.

![Aykırı değer oranına göre RANSAC başarı olasılığı ve gerekli yineleme sayısı](gorsel/k3-sek-05.png)

*Şekil 5. Solda: *N* = 50 örnekte en az bir temiz örnek bulma olasılığı. Çizgi kuram 1 − (1 − (1 − *ε*)ˢ)⁵⁰, noktalar deney (*n* = 200, yerine koymadan, 4 000 koşu). *s* büyüdükçe düşüş erken başlar. Sağda: *p* = 0,99 için gerekli *N*, logaritmik eksen. Basamaklar yukarı yuvarlamadan gelir.*

![Doğru ve çember RANSAC sonuçları, box eşleşmeleri ve sentetik homografide eşiğe göre köşe hatası](gorsel/k3-sek-06.png)

*Şekil 6. Sol üst: %60 aykırılı doğru; kesik kırmızı bütün noktalarla TLS, mavi RANSAC + son LS. Sağ üst: çember; aykırıların bir kısmı bir doğru parçasıdır. Sol alt: `box.png` → `box_in_scene.png` (kamera karesi yerine OpenCV örnek görüntüsü), yeşil iç değer, kırmızı aykırı, mavi çerçeve USAC\_MAGSAC homografisiyle taşınan kutu. Sağ alt: sentetik homografide eşiğe göre köşe hatası; USAC\_MAGSAC eşikten bağımsıza yakın.*

### Sık yapılan hatalar

**Hata 1: En küçük örnek modelini son sonuç diye döndürmek.** Belirti: iç değer kümesi doğru ama model biraz eğik; çıktı koşudan koşuya oynar. Neden: model yalnız *s* gürültülü noktadan kuruldu. Kod: açı hatası 0,159°; iç değerlerle TLS sonrası 0,060°. Çözüm: döngüden sonra iç değerlerle en küçük kareler (Bölüm 6); iç değerleri yeniden sınıfla. `cv2.findHomography` iç değerlerle kendi iyileştirmesini yapar; kendi yazdığın RANSAC'ta bu adım senin işin.

**Hata 2: Eşiği gürültüden bağımsız seçmek.** Belirti: aynı kod bir veri setinde iyi, ötekinde kötü; çözünürlük değişince bozulur. Neden: eşik piksel cinsindendir; gürültü *σ*, görüntü ölçeği ve artığın boyutu (*m*) değişir. Normalleştirilmiş koordinatlarda (esas matris, Ders 0016) 3 piksel anlamsızdır. Çözüm: `t = √(F_(χ_m^2)^(−1) (0,95)) σ` (Bölüm 5); *σ*'yı MAD ile iç değerlerde kestir; ya da USAC\_MAGSAC.

**Hata 3: N formülüne körü körüne güvenmek.** Belirti: hesaplanan *N* ile çalışan RANSAC beklenenden sık başarısız olur. Neden: formül yerine koyarak çekilişi (V2) ve "temiz örnek = iyi model"i (V3) varsayar. Kod: *n* = 100, *s* = 8, *w* = 0,5: başarı 0,99 değil 0,968. Çözüm: küçük *n*'de hipergeometrik olasılığı kullan; *p*'yi 0,999 seç; LO ile V3'ün etkisini azalt; `maxIters`'ı gerçek aykırı oranına göre yeterli tut.

**Hata 4: Bütün veriye Huber uygulayıp sağlam sanmak.** Belirti: aykırılar uçtaysa ya da tek bir yapı kuruyorsa sonuç LS'den bile kötü. Neden: Huber artığın etkisini sınırlar, *x*'in kaldıracını sınırlamaz; dışbükey olmayan Cauchy ise kötü başlangıçta yerel en küçüğe takılır. Kod B senaryosu: Huber 2,57, LS 2,31, RANSAC 0,021. Çözüm: önce RANSAC, sonra M-tahminciyle yerel iyileştirme.

**Hata 5: Dejenere örneği denetlememek.** Belirti: `LinAlgError: Singular matrix`, `nan` ya da 10⁶ yarıçaplı bir çember iç değer sayımını kazanır. Neden: doğrusal üç nokta, çakışık iki nokta. Çözüm: model kurmadan önce determinant ya da koşul sayısı denetimi; fiziksel olmayan modeli ele; dejenere örneği de yineleme say (Bölüm 13). Kod: doğru parçasından 2 000 üçlünün 890'ı elenir.

**Hata 6: USAC\_PROSAC'a sıralanmamış eşleşme vermek.** Belirti: PROSAC'ın tekdüze RANSAC'tan hızlı olmaması. Neden: PROSAC listenin başını güvenilir sayar; sıra rastgeleyse bilgi yoktur. Kod: sıralıda ilk temiz örnek medyan 1. yinelemede, rastgele sırada 497. Çözüm: eşleşmeleri oran testi değerine (küçükten büyüğe) ya da tanımlayıcı uzaklığına göre sırala.

**Hata 7: RANSAC sonucunu deterministik sanmak.** Belirti: aynı girdiyle iki çalıştırma farklı iç değer sayısı ve farklı model verir; birim testleri arada bir kırılır. Neden: örnekleme rastgeledir. Çözüm: NumPy'de `default_rng(tohum)`, OpenCV'de `cv2.setRNGSeed`; testte modeli değil, köşe hatası gibi bir toleransı denetle.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Aykırı oranı %50, *p* = 0,99. Esas matris için 5 noktalı çözücü yerine 8 noktalı doğrusal çözüm kullanırsan gerekli *N* yaklaşık kaç kat büyür?

a) 8/5 = 1,6 kat

b) Yaklaşık 2³ = 8 kat (146'dan 1 177'ye)

c) Değişmez; *N* yalnız *w*'ye bağlıdır

d) ln 8/ln 5 kat

**Soru 2.** Noktalar izotrop 2B Gauss gürültülü (*σ* = 2 px). Homografide aktarım hatası ‖*x*′ − *Hx*‖ iki bileşenlidir. İç değerlerin %95'ini tutan eşik nedir?

a) 1,96·2 = 3,92 px

b) 2·2 = 4 px

c) 3·2 = 6 px

d) √(5,99)·2 = 4,90 px

**Soru 3.** İki model aynı sayıda iç değer topluyor. Birinin iç değer artıkları ortalama 0,2*σ*, ötekinin 1,5*σ*. Hangisi ikisini ayırır?

a) MSAC: Σ min(*r*², *t*²) birinciyi seçer

b) RANSAC: iç değer sayısı birinciyi seçer

c) Uyarlamalı yineleme: *ŵ* farklıdır

d) Hiçbiri; ayırmak için yeni örnek gerekir

**Soru 4.** Aykırıların hepsi *x* ekseninde uzakta (kaldıraç). Hangi yöntem bu durumda da sağlamdır?

a) Huber IRLS, LS'den başlayarak

b) Cauchy IRLS, LS'den başlayarak

c) RANSAC + iç değerlerle LS

d) LS; çünkü çok nokta aykırıları ortalar

**Soru 5.** `cv2.USAC_MAGSAC` ile eşiği 1 pikselden 12 piksele çıkarıyorsun. Sentetik deneyde ne gözlendi?

a) Model ve iç değer sayısı ikisi de değişmedi

b) Model (köşe hatası 0,66 px) neredeyse sabit kaldı; maske iç değer sayısı 88'den 202'ye çıktı

c) Model RANSAC kadar oynadı; yalnız süre değişti

d) MAGSAC eşiği yok saydı; maske hep aynı

### Kendin yap

1. **Esas matris için *N*.** Beş noktalı çözücü, aykırı oranı %60. *p* = 0,99 ve *p* = 0,999 için *N*'yi elle hesapla. *N* = 300 yinelemenin başarı olasılığı nedir? Sonucu `yineleme_sayisi` ile denetle. **Cevap:**  *w* = 0,4, *w*⁵ = 0,01024. ln(1 − 0,01024) = −0,010293. *p* = 0,99: ln 0,01 = −4,6052, oran 447,4 ⇒ *N* = 448. *p* = 0,999: ln 0,001 = −6,9078, oran 671,1 ⇒ *N* = 672. Güveni bir basamak (0,99 → 0,999) artırmak *N*'yi ln(0,001)/ln(0,01) = 1,5 kat büyütür. *N* = 300: 1 − (1 − 0,01024)300 = 1 − e300·(−0,010293) = 1 − e−3,088 = 1 − 0,0456 = 0,954. Denetim: `yineleme_sayisi(0.99, 0.4, 5)` ve `yineleme_sayisi(0.999, 0.4, 5)`.
2. **Karışım modelinden MSAC eşiği.** *σ* = 1, *w* = 0,4, aykırı artıkları *v* = 100 genişliğinde bir aralıkta tekdüze. Bölüm 7'nin formülüyle *t*'yi bul. Kesin negatif log-olabilirlik −ln *f*(*r*)'nin *r* = 0 ve *r* = 10'daki değerlerini hesapla ve yaklaşıkla karşılaştır. **Cevap:**  *t*² = 2 ln(0,4·100/0,6·√(2*π*)) = 2 ln(40/1,50398) = 2 ln 26,596 = 2·3,2808 = 6,5616; *t* = 2,562. *χ*₁²'in 0,95 eşiği 1,96'dan büyüktür: aykırılar seyrek ve yayılmış olduğu için bant genişler. Kesin değer: *r* = 0'da −ln(0,4/√(2*π*) + 0,6/100) = −ln(0,15958 + 0,006) = −ln 0,16558 = 1,798. Yaklaşık: ln(√(2*π*)/0,4) = ln 6,2666 = 1,835; fark 0,037 < ln 2. *r* = 10'da Gauss terimi *e*⁻⁵⁰ ile yok olur: −ln 0,006 = 5,116; yaklaşıkla aynı. Kodla: `r = np.linspace(0, 10, 100001); f = -np.log(0.4*np.exp(-r**2/2)/np.sqrt(2*np.pi) + 0.6/100)`; iki terimin eşitlendiği *r* 2,5615 çıkar.
3. **İki noktalı modelin açı hatası.** Bölüm 3'teki √2 *σ*/*d* yaklaşımını türet ve *σ* = 1, *d* = 10 ve *d* = 50 için 200 000 örnekli bir benzetimle denetle. Bu sonuç LO-RANSAC'ın gerekçesini nasıl destekler? **Cevap:**  Doğruyu *x* ekseni boyunca al; iki nokta (0, *e*₁) ve (*d*, *e*₂), *e**j* ~ 𝒩(0, σ²) dik gürültü. Kestirilen açı arctan((*e*₂ − *e*₁)/*d*) ≈ (*e*₂ − *e*₁)/*d* (küçük açı). *e*₂ − *e*₁'in varyansı 2*σ*² (bağımsız toplamın varyansı). Std √2 *σ*/*d* rad. *d* = 10: 0,1414 rad = 8,10°; benzetim 7,98°. *d* = 50: 1,62°; benzetim 1,619°. *d* = 10'da küçük açı yaklaşımı biraz bozulur. Kod: `e = rng.normal(0, 1, (200000, 2)); np.degrees(np.arctan((e[:, 1] - e[:, 0]) / d)).std()`. Yorum: 100 birimlik bir doğruda iç değer çiftlerinin önemli bir kısmı birbirine yakındır; temiz örnek bile birkaç derece eğik model verir ve bandın uçlarındaki iç değerleri kaçırır. LO, bütün iç değerlerle yeniden uydurarak hatayı `√(n_ic)` ile küçültür (kod: medyan 0,594° → 0,205°).

**Medium yazısı fikri.** Başlık: "Tek bir nokta en küçük kareleri nasıl çökertir ve RANSAC kaç kez denemelidir?". Üç şekil: (1) Şekil 1'deki altı nokta ve "eğim 2'den 0,57'ye" etki formülü; (2) Şekil 5'teki başarı olasılığı eğrileri ve "8 nokta %50 aykırıda 1 177 deneme" tablosu, yerine koymadan çekilişin 0,968 tuzağı; (3) Şekil 6'nın sağ altındaki eşik taraması: "MAGSAC'ta model eşikten bağımsız".

## Konu 4: Homografi, DLT ve düzlem tabanlı eşleme

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Aşama 1, Ders 0002](../../asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html)): ‖*x*‖ = 1 kısıtı altında ‖*Ax*‖'i en küçük yapan *x* hangisidir?

**Soru 2.** Soru 2 ([Ders 4.1, Konu 1](0001-delikli-kamera-ic-ve-dis-parametreler.html)): homojen (6, 4, 2) hangi noktadır? *P* = *K*[*R*| *t*] neden ölçeğe kadar tanımlıdır?

**Soru 3.** Soru 3 ([Konu 3](0011-ransac-ve-saglam-kestirim.html)): en küçük örnek *s* = 4, iç değer oranı *w* = 0,5, başarı olasılığı *p* = 0,99. RANSAC kaç yineleme ister?

### Neden gerekli

Bir IP kamera sabit bir zemine bakar. Görüntüdeki piksel sayısı metre değildir. Şu işler hep aynı araçla yapılır:

- **Pikselden metreye.** Bir kişinin ayağı zeminde hangi noktadadır? İki kişi arasında kaç metre vardır? Bir araç saniyede kaç metre gider?
- **Kuşbakışı.** Eğik bakan kameranın görüntüsünü yukarıdan bakılmış gibi düzelt. Park yeri, şerit ve yaya geçidi ölçeklenmiş bir haritaya döner.
- **Düzlem nesne bulma.** Bir kutu kapağı, bir afiş ya da bir belge sahnede nerededir ve hangi açıyla durur?
- **Panorama.** Dönen bir PTZ kameranın karelerini tek geniş görüntüde birleştir.

Hepsinin aracı homografidir (homography): iki görüntü arasında 3×3 bir matrisle tanımlanan eşleme. Bu ders homografiyi baştan kurar: ne zaman geçerlidir, nokta eşleşmelerinden nasıl kestirilir, hangi hata en küçüklenir, nerede yanıltır. Konu 5'teki kalibrasyon (Zhang yöntemi) bu dersin homografisiyle başlar.

### Sezgi

Bir masa üstündeki kâğıda iki farklı yerden bak. Kâğıdın iki görüntüsü farklıdır: biri yamuk, öteki eğik. Ama kâğıt düzdür. Bir görüntüdeki her nokta, kâğıt üstünde tek bir noktaya karşılık gelir; o nokta da öteki görüntüde tek bir piksele düşer. Bu yüzden iki görüntü arasında birebir bir eşleme vardır. Bu eşleme doğruları doğrulara götürür; paralellikleri korumaz. Bu tür eşlemenin adı izdüşümsel dönüşüm ya da homografidir.

İkinci durum dönen kameradır. Kamera yerinde dönerse her ışın aynı merkezden geçmeye devam eder. Işın yönü değişir, ışın üstündeki derinlik önemsizleşir. Yakın ya da uzak, aynı ışındaki her nokta aynı piksele gider. Bu yüzden sahne düz olmasa bile iki görüntü yine bir homografiyle bağlanır.

![Homografinin iki geçerli durumu: düzlem sahne ve saf dönme](gorsel/k4-sek-01.png)

*Şekil 1. Homografinin geçerli olduğu iki durum. Solda: bütün noktalar bir düzlemde; iki kamera farklı yerde. Bir görüntüdeki piksel düzlemde tek bir X noktası verir, X de öteki görüntüde tek piksele düşer. Sağda: kamera merkezi değişmez, yalnız döner. Aynı ışındaki bütün noktalar (yeşil) derinlikten bağımsız olarak aynı piksele gider; sahne düz olmak zorunda değildir.*

Üçüncü sezgi serbestlikle ilgilidir. Bir görüntü dönüşümü ne kadar çok şey değiştirebilirse o kadar çok parametresi vardır (SZ Tablo 2.1, s. 38): öteleme 2, katı dönüşüm 3, benzerlik 4, afin 6, izdüşümsel 8 serbestlik. Homografi en genel düzlem dönüşümüdür ve 8 sayıyla tanımlanır. Her nokta çifti 2 denklem verir. Bu yüzden 4 nokta çifti gerekir.

### Matematik: adım adım

Gösterim. Görüntü 1'deki nokta (*x*, *y*), homojen biçimde **x** = (*x*, *y*, 1)ᵀ. Görüntü 2'deki eşi (*x*′, *y*′), **x**′ = (*x*′, *y*′, 1)ᵀ. "∼" ölçeğe kadar eşitliktir (Ders 4.1, Konu 1). *H*'nin satırları *h*₁ᵀ, *h*₂ᵀ, *h*₃ᵀ; *h* = (*h*11, *h*12, *h*13, *h*21, …, *h*33)ᵀ ∈ ℝ⁹, satır satır dizilmiş *H*'dir. Kaynak: Szeliski (SZ) 2010 taslağı; Zhang (ZH) 1998; OpenCV (OCV) belgesi. Kodda (*x*′, *y*′) yerine `u, v` adları geçer.

#### 1. Homografi: tanım ve 8 serbestlik

**Tanım** (SZ §2.1.2, (2.20)). Homografi, homojen koordinatlarda tersinir 3×3 bir matrisle yapılan eşlemedir:

![Formül: \mathbf x' \sim H\,\mathbf x, \qquad \det H \ne 0.](gorsel/k4-form-01.png)

Kartezyen koordinata dönmek için son bileşene böl (SZ (2.21)):

![Formül: x' = \frac{h_{11}x + h_{12}y + h_{13}}{h_{31}x + h_{32}y + h_{33}}, \qquad y' = \frac{h_{21}x + h_{22}y + h_{23}}{h_{31}x + h_{32}y + h_{33}}.](gorsel/k4-form-02.png)

**Serbestlik sayımı.**

![Türetme kartı: 1. Homografi: tanım ve 8 serbestlik](gorsel/k4-tur-01.png)

*Türetme kartı: Homografi: tanım ve 8 serbestlik (adımlar numaralı).*

**Doğrular korunur** (SZ (2.22)). Bir doğru **l**ᵀ**x** = 0 ile verilsin. **x** = *H*⁻¹**x**′ koy: **l**ᵀ*H*⁻¹**x**′ = 0. Yani **x**′ noktaları **l**′ = *H*⁻ᵀ**l** doğrusu üstündedir. Doğru doğruya gider; ama paralel doğrular sonlu bir noktada kesişebilir (Ders 4.1, Konu 1'deki kaybolma noktası). 9. bölümdeki dejenere ispatı bu özelliği kullanır.

**Grup.** İki homografinin çarpımı homografidir (det(*H*₁*H*₂) ≠ 0); tersi de homografidir. 12. bölümdeki zincir bu özelliğe dayanır.

> **Sonuç: tanım.** **x**′ ∼ *H***x**, *H* tersinir ve ölçeğe kadar tanımlı: 8 serbestlik. En az 4 nokta çifti gerekir. Doğrular doğrulara gider.

#### 2. Durum 1: düzlem sahne, *H* = *K*′(*R* − *t* *n*ᵀ/*d*)*K*⁻¹

**Kurulum.** Kamera 1'in koordinat sistemini dünya kabul et. Kamera 2'ye geçiş *X*₂ = *RX*₁ + *t* (Ders 4.1, Konu 1, dünyadan kameraya). İç parametreler *K* (kamera 1) ve *K*′ (kamera 2). Sahne noktaları bir düzlemdedir; düzlem kamera 1 koordinatında

![Formül: n^\top X_1 + d = 0, \qquad \|n\| = 1,\; d \ne 0](gorsel/k4-form-03.png)

ile verilir. |*d*|, kamera 1 merkezinin düzleme uzaklığıdır. *d* ≠ 0 varsayımı: düzlem kamera merkezinden geçmez (geçseydi düzlem kameraya bir doğru olarak görünürdü).

![Türetme kartı: 2. Durum 1: düzlem sahne, H = K′(R − t nᵀ/d)K⁻¹](gorsel/k4-tur-02.png)

*Türetme kartı: Durum 1: düzlem sahne, H = K′(R − t nᵀ/d)K⁻¹ (adımlar numaralı).*

![Formül: \mathbf x_2 \sim H\,\mathbf x_1, \qquad H = K'\left(R - \frac{t\,n^\top}{d}\right)K^{-1}.](gorsel/k4-form-04.png)

**İşaret kuralı.** Bu biçim düzlemi *n*ᵀ*X* + *d* = 0 diye yazar. Bazı kaynaklar düzlemi *n*ᵀ*X* = *d* diye yazar; o zaman 1. adımda *n*ᵀ*X*₁/*d* = 1 olur ve işaret artıya döner: *H* = *K*′(*R* + *t* *n*ᵀ/*d*)*K*⁻¹. İki yazım aynı düzlemi verir; yalnız *d*'nin işareti farklıdır. Kodun 2. bölümü yanlış işaretle 992,57 piksel hata, doğru işaretle 6,8×10⁻¹³ piksel hata verdi.

**SZ ile bağ.** SZ §2.1.5, (2.68)-(2.71) aynı sonucu genel 4×4 kamera matrisiyle kurar: **x̃**₁ ∼ *P*₁*P*₀⁻¹**x̃**₀ eşlemesinde *P*₀'ın son satırına düzlem denklemi konur; düzlemdeki noktalar için son sütun düşer ve 3×3 bir *H*₁₀ kalır (SZ (2.71), s. 56). Biz açık biçimi türettik.

**Dünya düzlemi *Z* = 0 özel durumu** (ZH §2.2, (2)). Dünya koordinatında düzlem *Z* = 0 ise *P*(*X*, *Y*, 0, 1)ᵀ = *K*[*r*₁ *r*₂ *r*₃ *t*](*X*, *Y*, 0, 1)ᵀ = *K*[*r*₁ *r*₂ *t*](*X*, *Y*, 1)ᵀ. *r*₃ sütunu 0 ile çarpılır ve düşer. Sonuç: düzlemden görüntüye homografi *H* = *K*[*r*₁ *r*₂ *t*]. 11. bölümdeki zemin homografisi budur; Konu 5 bu ilişkiden kalibrasyon kısıtlarını çıkaracak.

> **Sonuç: düzlem sahne.** Düzlem *n*ᵀ*X*₁ + *d* = 0 üstündeki noktalar için *H* = *K*′(*R* − *t* *n*ᵀ/*d*)*K*⁻¹. Sahne düzlemse kameralar arasında öteleme olabilir. Dünya düzlemi *Z* = 0 için *H* = *K*[*r*₁ *r*₂ *t*].

#### 3. Durum 2: saf dönme, *H* = *K*′*RK*⁻¹

![Türetme kartı: 3. Durum 2: saf dönme, H = K′RK⁻¹](gorsel/k4-tur-03.png)

*Türetme kartı: Durum 2: saf dönme, H = K′RK⁻¹ (adımlar numaralı).*

Bu, SZ (2.72) (s. 57) ve panorama bölümündeki SZ (9.5)'tir (s. 433). İkinci yol: 2. bölümdeki formülde *t* = 0 koy; ya da *d* → ∞ al (düzlem sonsuzda; SZ Şekil 9.3'teki `Π_(∞)`). İki limitte de *t* *n*ᵀ/*d* → 0 olur. Kodun 2. bölümü: 2-50 m arası rastgele derinlikteki 200 noktada *KRK*⁻¹ hatası 4,5×10⁻¹³ piksel.

**Yapı.** *K* biliniyorsa *K*⁻¹*HK* ∼ *R*: kestirilen homografiden dönme çıkar. Kodun 9. bölümü bunu denetler: det'e göre ölçeklenen *K*⁻¹*HK*'de |*R*ᵀ*R* − *I*| ≤ 7×10⁻⁴ ve sapma (yaw) açısı 12,00° çıktı.

> **Sonuç: iki geçerli durum.** (1) Sahne düzlem: öteleme serbest. (2) Kamera yalnız döner: sahne serbest. Bu ikisinin dışında (3B sahne + öteleme) iki görüntü arasında tek bir homografi yoktur; 13. bölümde bunun hatasını ölçeceğiz.

#### 4. Bir nokta çiftinden iki doğrusal denklem

**Yol 1: kesirden.**

![Türetme kartı: 4. Bir nokta çiftinden iki doğrusal denklem](gorsel/k4-tur-04.png)

*Türetme kartı: Bir nokta çiftinden iki doğrusal denklem (adımlar numaralı).*

Bu iki satır *h*'de doğrusaldır: *x*, *y*, *x*′, *y*′ ölçülen sayılardır. SZ (6.21) (s. 316) aynı satırları *h*₃₃ = 1 ve *h*ᵢᵢ için "1'den fark" parametresiyle yazar; ZH Ek A (s. 17) *Lx* = 0 adıyla aynı 2×9 bloğu verir.

**Yol 2: çapraz çarpımdan.** **x**′ ∼ *H***x**, iki vektörün paralel olması demektir: **x**′×*H***x** = 0. *H***x** = (*a*, *b*, *c*)ᵀ yaz (*a* = *h*₁ᵀ**x** vb.):

![Formül: \mathbf x' \times H\mathbf x = \begin{pmatrix} y'c - b \\ a - x'c \\ x'b - y'a \end{pmatrix} = 0.](gorsel/k4-form-05.png)

![Türetme kartı: 4. Bir nokta çiftinden iki doğrusal denklem](gorsel/k4-tur-05.png)

*Türetme kartı: Bir nokta çiftinden iki doğrusal denklem (adımlar numaralı).*

Üç denklemin rütbesi 2'dir; bir nokta çifti iki bilgi taşır. Kod: **x** = (1, 1, 1), **x**′ = (1,5; 1; 1) için **x**′×*H***x** = (0, 0, 0).

> **Sonuç: nokta başına iki satır.** `[[x, y, 1, 0, 0, 0, −x'x, −x'y, −x'], [0, 0, 0, x, y, 1, −y'x, −y'y, −y']]` *h* = 0.

#### 5. DLT: *Ah* = 0, ‖*h*‖ = 1 ve SVD

*N* nokta çiftinin satırlarını alt alta koy: *A* ∈ ℝ2*N*×9, *Ah* = 0. Bu yönteme doğrudan doğrusal dönüşüm (direct linear transform, DLT) denir: oranlı denklemleri paydayla çarparak doğrusal yapar (SZ (6.21) altındaki 6. dipnot, s. 316-317).

**Neden kısıt gerekir.** *h* = 0 her zaman çözümdür ve anlamsızdır. Ayrıca *h* çözümse *λh* de çözümdür (1. bölüm). Ölçeği sabitlemek gerekir. İki seçenek:

- *h*₃₃ = 1: 8 bilinmeyenli sıradan doğrusal sistem. Sorun: gerçek *h*₃₃ sıfır ya da sıfıra yakınsa ölçek sonsuza gider. *h*₃₃ = 0, *H*(0, 0, 1)ᵀ'in üçüncü bileşeninin 0 olması demektir: görüntü 1'in orijini görüntü 2'de sonsuza gider. SZ'nin 6. dipnotu bu parametrelemenin "bazı aşırı homografileri" işleyemediğini söyler.
- ‖*h*‖ = 1: her *H* için geçerlidir; hiçbir eleman özel değildir. DLT bunu seçer.

**Problem.** Gürültü varken *Ah* = 0 tam sağlanmaz (*N* > 4). En küçük kareler biçimi:

![Formül: \min_h \|Ah\|^2 \quad \text{koşul: } \|h\| = 1.](gorsel/k4-form-06.png)

**Çözüm ve ispat.** *A* = *U*Σ*V*ᵀ, tekil değerler *σ*₁ ≥ … ≥ *σ*₉ ≥ 0. (2*N* = 8 ise *A*'nın 8 tekil değeri vardır; *σ*₉ = 0 diye tamamla: *V*'nin 9. sütunu sıfır uzayındadır.)

![Türetme kartı: 5. DLT: Ah = 0, ‖h‖ = 1 ve SVD](gorsel/k4-tur-06.png)

*Türetme kartı: DLT: Ah = 0, ‖h‖ = 1 ve SVD (adımlar numaralı).*

Aynı sonuç Lagrange çarpanıyla da çıkar: ∇(*h*ᵀ*A*ᵀ*Ah* − *λ*(*h*ᵀ*h* − 1)) = 0 ⇒ *A*ᵀ*Ah* = *λh*; amaç değeri *λ*'dır; en küçük özdeğer seçilir (Aşama 1, Ders 0002, Rayleigh bölümü). ZH Ek A (s. 17-18) çözümü "en küçük tekil değerin sağ tekil vektörü" diye verir. Son adımda *H* istenirse *h*₃₃'e bölünür (*h*₃₃ ≠ 0 ise); bu yalnız gösterim içindir.

***N* = 4 özel durumu.** *A* 8×9'dur. Dört noktadan hiçbir üçü doğrusal değilse rütbe 8'dir; sıfır uzayı 1 boyutludur ve *h* tam çözümdür (‖*Ah*‖ = 0). Elle örnek bunu gösterir.

> **Sonuç: DLT.** *A*'yı kur, SVD al, *h* = *v*₉ (en küçük tekil değerin sağ tekil vektörü), *H*'yi 3×3'e diz. *N* ≥ 4; tam çözüm için *N* = 4, gürültüde en küçük kareler için *N* > 4.

#### 6. Hartley normalleştirmesi ve koşul sayısı

**Sorun: sütun ölçekleri.** 1280×720 görüntüde *x*, *y* ∼ 10³. *A*'nın sütunları: *x*, *y* ∼ 10³, sabit 1, *x*′*x* gibi çarpımlar ∼ 10⁶. Sütun normları 10⁶ kat farklıdır. *σ*₁, en büyük sütun normundan küçük olamaz (`σ_1 = max_(‖v‖=1)‖Av‖ ≥ ‖Ae_j‖`). Sonuç: koşul sayısı *σ*₁/*σ*₈ çok büyür. Kodun 3. bölümünde 300 denemenin medyanı 1,94×10⁶.

**Neden *σ*₈?** Çözüm *v*₉'dur. Gürültü *A*'yı Δ*A* kadar değiştirince *v*₉, *v*₁, …, *v*₈ yönlerine kayar. Kayma ‖Δ*A*‖'yı *σ*₈ − *σ*₉ aralığına bölen bir çarpanla büyür. Bu yüzden ilgili ölçek oranı *σ*₁/*σ*₈'dir. SZ §7.2 (s. 349) aynı sorunu sekiz nokta algoritması için anlatır: çarpım terimlerinde gürültü öteki çarpanla büyür; büyük koordinatlı (görüntü merkezinden uzak) noktalar çözüme orantısız etki eder.

**Çözüm: noktaları önce taşı ve ölçekle.** Her görüntü için ayrı bir benzerlik dönüşümü *T*:

![Türetme kartı: 6. Hartley normalleştirmesi ve koşul sayısı](gorsel/k4-tur-07.png)

*Türetme kartı: Hartley normalleştirmesi ve koşul sayısı (adımlar numaralı).*

![Formül: H = T'^{-1}\,\hat H\,T.](gorsel/k4-form-07.png)

![Normalleştirilmiş DLT hattı](gorsel/k4-sek-02.png)

*Şekil 2. Normalleştirilmiş DLT. İki görüntünün noktaları ayrı benzerlik dönüşümleriyle (T, T′) orijin merkezli ve ortalama uzaklığı √2 olan kümeye taşınır. DLT orada çözülür; sonuç T′⁻¹ ve T ile piksel koordinatına geri çevrilir.*

**Etkisi (kod, 3. bölüm).** Koşul sayısı medyanı 1,94×10⁶'dan 4,4'e indi. Gürültüye göre gerçek *H*'ye ızgara RMS hatası (100 deneme medyanı): *σ* = 0,25 pikselde ham ve normalleştirilmiş neredeyse aynı (0,2068 ve 0,2044); *σ* = 1'de 0,9458 ve 0,8261; *σ* = 4'te 8,5106 ve 3,0087. Gürültü büyüdükçe ham DLT daha hızlı bozulur (Şekil 6). Fark küçük gürültüde azdır; çünkü ham DLT'nin cebirsel hatası noktaları *c*ᵢ ve koordinat büyüklüğüyle keyfi ağırlıklandırır (7. bölüm). Bu yanlılık gürültüyle doğrusal olmayan biçimde büyür: ham/norm medyan oranı *σ* = 0,25'te 1,01, *σ* = 1'de 1,14, *σ* = 4'te 2,83. Float64 yuvarlaması (≈ 10⁻¹⁰) burada etkisizdir. En kötü durum ham DLT'de belirgindir: en büyük hata 5,29 piksel, normalleştirilmişte 1,67 piksel (300 deneme, *σ* = 1).

**Değişmezlik.** Normalleştirilmiş noktalar, girdiye önceden uygulanan öteleme ve ölçekten bağımsızdır: merkez ve ölçek veriden hesaplanır. Ham DLT'nin cebirsel hatası koordinat sisteminin seçimine bağlıdır; normalleştirme bu bağımlılığı kaldırır.

**Kaynak notu.** SZ (7.15)-(7.17) (s. 349) normalleştirmeyi sekiz nokta algoritması için verir ve "birim varyans" ölçeğini kullanır; 3. dipnot, Hartley'nin özgün önerisinin "ortalama uzaklık √2" olduğunu yazar. ZH Ek A (s. 18) homografi için "basit veri normalleştirmesi" önerir. Bu ders ve OpenCV belgesi √2 kuralını izler.

> **Sonuç: normalleştirme.** *T*: merkezi orijine, ortalama uzaklığı √2'ye taşı. DLT'yi *T***x** ↔ *T*′**x**′ üstünde çöz, *H* = *T*′⁻¹*ĤT*. Maliyeti iki 3×3 matristir; her zaman yap.

#### 7. Cebirsel hata, geometrik hata ve simetrik aktarım hatası

DLT bir hatayı en küçükler. Hangisini? Üç hata tanımı vardır.

**Cebirsel hata** (algebraic error): `E_ceb = ‖Ah‖^2`, ‖*h*‖ = 1. DLT tam bunu en küçükler. Bir noktanın iki artığını açık yaz. *H***x** = (*a*, *b*, *c*)ᵀ, tahmin *x̂*′ = *a*/*c*, *ŷ*′ = *b*/*c*:

![Türetme kartı: 7. Cebirsel hata, geometrik hata ve simetrik aktarım hatası](gorsel/k4-tur-08.png)

*Türetme kartı: Cebirsel hata, geometrik hata ve simetrik aktarım hatası (adımlar numaralı).*

Yani cebirsel hata, geometrik hatanın keyfi ağırlıklı biçimidir. Ağırlığın fiziksel anlamı yoktur. SZ (6.22) (s. 317) bu yüzden denklemleri 1/*D* ile yeniden ağırlıklandırmayı önerir (*D*: payda, burada *c*ᵢ). Üstünlüğü: doğrusaldır, tek SVD ile çözülür, yineleme ve başlangıç değeri istemez.

**Geometrik hata** (tek yönlü aktarım hatası, transfer error): *E*ₐₖₜ = Σᵢ *d*(**x**′ᵢ, *H***x**ᵢ)², *d*: piksel uzaklığı. Varsayım: gürültü yalnız görüntü 2'dedir, bağımsız ve aynı *σ*'lı Gauss'tur. O zaman en büyük olabilirlik (maximum likelihood) kestirimi bu toplamı en küçükler (ZH Ek A, s. 17: Σᵢ ‖*m*ᵢ − *m̂*ᵢ‖²). Doğrusal değildir; Levenberg-Marquardt gibi yinelemeli yöntem ister (türetmesi Konu 5'te).

**Simetrik aktarım hatası** (symmetric transfer error): *E*ₛᵢₘ = Σᵢ[*d*(**x**ᵢ, *H*⁻¹**x**′ᵢ)² + *d*(**x**′ᵢ, *H***x**ᵢ)²]. İki görüntüde de gürültü varsa iki yönü birlikte cezalandırır. İki görüntüye eşit davranır; *H* ile *H*⁻¹'i değiştirmek sonucu değiştirmez.

**Pratik hat.** (1) Normalleştirilmiş DLT ile başlangıç değeri. (2) Geometrik ya da simetrik hatayı yinelemeli en küçükle. OpenCV belgesine göre `findHomography` her yöntemde sonucu Levenberg-Marquardt ile yeniden projeksiyon hatası üstünden iyileştirir (sağlam yöntemde yalnız iç değerlerle). Kodun 3. bölümünde ilk denemenin 20 noktasında: normalleştirilmiş DLT simetrik RMS 2,2649 piksel; LM iyileştirmesi 2,2648; `cv2.findHomography(…, 0)` 2,2657; ham DLT 2,3019. Ham DLT'nin cebirsel hatası (0,190666) en küçüktür ama geometrik hataları en büyüktür: en küçüklenen şey ile istenen şey farklıdır.

> **Sonuç: üç hata.** Cebirsel ‖*Ah*‖²: doğrusal, hızlı, ağırlığı keyfi. Geometrik Σ *d*(**x**′, *H***x**)²: Gauss gürültüsünde en büyük olabilirlik, yinelemeli. Simetrik: iki yön toplamı. DLT başlatır, yinelemeli yöntem bitirir.

#### 8. RANSAC ile DLT ve iç değerlerle yeniden kestirim

Gerçek eşleşmelerde aykırı değer (outlier) vardır. Kodun 5. bölümünde 80 SIFT eşleşmesinin 5'i aykırıdır; bu 5 nokta yüzünden bütün eşleşmelerle DLT, kutu köşelerinde 496,9 piksel yanlış yer verdi. Çözüm RANSAC'tır (Konu 3; SZ §6.1.4, s. 318).

![Türetme kartı: 8. RANSAC ile DLT ve iç değerlerle yeniden kestirim](gorsel/k4-tur-09.png)

*Türetme kartı: RANSAC ile DLT ve iç değerlerle yeniden kestirim (adımlar numaralı).*

**Sonuçlar (kod, 5. bölüm).** Oran testli 80 eşleşmede *w* = 0,938: formül *N* = 4,7; döngü 8 yinelemede durdu. Bizim iç değer kümemiz (75) `cv2.findHomography(…, cv2.RANSAC, 3.0)` kümesiyle birebir aynı. Kutu köşelerinde iki *H*'nin farkı 0,048 piksel (eşik 1 piksel: GEÇTİ); `USAC_MAGSAC` ile 0,192 piksel.

**Zor durum.** Oran testi kaldırılınca 604 eşleşmenin yalnız yaklaşık %15'i doğrudur. *w* = 0,151 için formül 13 403 yineleme ister. Yineleme sınırı 2000 iken bizim RANSAC yanlış bir model buldu (43 iç değer, köşe farkı 52,08 piksel); sınır 50 000 iken 13 404 yinelemede doğru modeli buldu (91 iç değer, köşe farkı 0,261 piksel). OpenCV aynı veride 91 iç değer buldu. Ders: yineleme sınırını *w*'ye göre seç; düşük *w*'de oran testi gibi ön eleme RANSAC'ı ucuzlatır.

> **Sonuç: RANSAC + DLT.** 4 nokta → normalleştirilmiş DLT → aktarım hatasıyla iç değer sayımı → uyarlamalı *N* → bütün iç değerlerle yeniden kestirim (iki tur) → isteğe bağlı LM.

#### 9. Dejenere durumlar: doğrusal üç nokta

**İddia.** Eşleşmeler gürültüsüz ise (gerçek bir *H* varsa) ve 4 noktadan üçü bir doğru üstündeyse, *A*'nın sıfır uzayı en az 2 boyutludur; DLT tek bir *H* vermez.

![Türetme kartı: 9. Dejenere durumlar: doğrusal üç nokta](gorsel/k4-tur-10.png)

*Türetme kartı: Dejenere durumlar: doğrusal üç nokta (adımlar numaralı).*

**Gürültülü veride.** **x**′₁, **x**′₂, **x**′₃ artık tam doğrusal değildir; sıfır uzayı 1 boyuta iner. Ama tek çözüm rütbesi 1 olan *G*'dir, yani *H* tersinir değildir. DLT yine anlamlı bir *H* vermez.

**Kodda (4. bölüm).** (0, 0), (1, 0), (2, 0) *y* = 0 doğrusunda; (0, 1) dışarıda. *A*'nın tekil değerlerinden sonuncusu 0, rütbe 7 (iyi durumda 8). `cv2.findHomography` uyarı vermeden bir matris döndürdü: `[[2, −3,0353, 1], [0, −4,0706, 0], [1, −3,0353, 1]]`. Bu tam *H* + *βG*'dir: **l** = (0, 1, 0), **x**′₄ = (1, 2, 1), *G*'nin yalnız ikinci sütunu dolu (1, 2, 1)ᵀ; *β* = −3,0353 ile ikinci sütun (*β*, 2 + 2*β*, *β*) = (−3,0353; − 4,0706; − 3,0353). Dört noktada hata 4×10⁻⁸, ama (0,5; 0,5) noktası gerçek (1,33; 0,67) yerine (−27,3; 115,3)'e gitti.

**Öteki dejenere ve kötü koşullu durumlar.**

- Dört noktanın dördü doğrusal: sıfır uzayı daha da büyür.
- Neredeyse doğrusal üç nokta: *σ*₈ küçülür; çözüm gürültüye çok duyarlı olur (6. bölüm). RANSAC'taki açı eşiği bu yüzdendir.
- Noktaların hepsi görüntünün küçük bir köşesinde: *H* o bölgede iyidir, uzakta (dışa doğru kestirimde) hata hızla büyür.
- Aynı nokta iki kez: satırlar tekrarlanır, bilgi artmaz.

> **Sonuç: dejenere.** Üç doğrusal nokta ⇒ *αH* + *β* **x**′₄**l**ᵀ ailesi; *σ*₈ = 0. OpenCV uyarmaz. Örnekleri kendin denetle.

#### 10. `warpPerspective`: ileri ve ters eşleme

*H* bulunduktan sonra bütün görüntü çarpıtılır (warp). İki yol vardır (SZ §3.6.1, Algoritma 3.1 ve 3.2, s. 164-166).

- **İleri eşleme** (forward warping): kaynak her piksel **x** için **x**′ = *H***x** hesapla, değeri oraya yaz. Sorun 1: **x**′ tam sayı değildir; yuvarlama örtüşme yapar. Sorun 2: büyütmede bazı hedef piksellere hiç değer düşmez: delik (hole). Kod, 6. bölüm: 2,5 kat büyütmede hedef bölgenin %44,2'si boş kaldı.
- **Ters eşleme** (inverse warping): hedef her piksel **x**′ için kaynak **x** = *H*⁻¹**x**′ hesapla, kaynağı **x**'te ara değerle (Ders 4.2, Konu 3) oku. Her hedef piksel bir değer alır; delik yoktur.

![İleri eşleme delik bırakır, ters eşleme bırakmaz](gorsel/k4-sek-03.png)

*Şekil 3. Solda ileri eşleme: kaynak pikseller hedefe taşınır; büyütmede aralarda boş hedef pikseller kalır. Sağda ters eşleme: her hedef pikselin kaynaktaki yeri H⁻¹ ile bulunur ve dört komşudan iki doğrusal ara değerle okunur; delik oluşmaz.*

**OpenCV kuralı** (OCV, imgproc `warpPerspective`). dst(*x*′, *y*′) = src(*H*⁻¹(*x*′, *y*′)): işlev ters eşleme yapar. Sen kaynaktan hedefe giden *H*'yi verirsin; işlev onu kendisi ters çevirir. `WARP_INVERSE_MAP` bayrağı verilirse matris olduğu gibi (hedeften kaynağa) kullanılır. Kod: `warpPerspective(img, H)` ile `warpPerspective(img, H⁻¹, flags=… | WARP_INVERSE_MAP)` birebir aynı çıktı. `dsize` (genişlik, yükseklik) sırasındadır. Çıktı tuvali kaynağın görüntüsünü içermiyorsa önce bir öteleme ekle: `H_(tuval) = T_ötH` (12. bölümdeki mozaik böyle kurulur).

**Kendi ters eşlememiz.** NumPy ile iki doğrusal ters eşleme, `cv2.warpPerspective` (`INTER_LINEAR`) ile karşılaştırıldı: iç bölgede ortalama fark 0,196, en büyük 3,43 gri düzey (0-255). Fark yuvarlamadan gelir: OpenCV ara değer ağırlıklarını sabit noktalı tablolarla hesaplar; biz float64 kullandık. Nokta kümeleri için *H*'yi uygulayan işlev `cv2.perspectiveTransform`'dur (koddaki `uygula`'nın karşılığı).

#### 11. Zemin düzlemi: pikselden metreye, kuşbakışı ve araç hızı

**Zemin homografisi.** Zemin *Z* = 0 düzlemidir. 2. bölümün özel durumu: zeminden görüntüye `H_zg = K[r_1r_2t]` (ZH (2)). Ters yönü `H_gz = H_zg^(−1)` pikseli metreye götürür: `(X, Y, 1)^T ∼ H_gz (u, v, 1)^T`. Bu eşleme yalnız zemindeki noktalar için doğrudur.

***K*, *R*, *t* bilinmiyorsa.** Zemine 4 ya da daha çok referans nokta işaretle (şerit çizgisi, döşeme köşesi, şeritle ölçülmüş işaretler). Her birinin metre konumunu ve pikselini yaz. Normalleştirilmiş DLT ile `H_gz`'yi doğrudan kestir. Kalibrasyon gerekmez. Ama lens bozulması önce giderilmelidir (Ders 4.1, Konu 2): homografi delikli kamera modelini varsayar.

**Kuşbakışı.** Metreyi kuşbakışı görüntünün pikseline götüren ölçek-öteleme matrisi `M = [[k, 0, k o_x], [0, k, k o_y], [0, 0, 1]]` (*k*: piksel/metre, *o*: kenar payı). Bileşik eşleme `MH_gz`, `warpPerspective`'e verilir.

**Bu derste kamera karesi yerine OpenCV örnek görüntüsü** kullanılır: `left01.jpg`'deki satranç tahtası "zemin" rolündedir. `left_intrinsics.yml` kare boyunu 0,025 m verir. Kod (7. bölüm):

- Yalnız 4 dış köşeyle *H*: 54 köşede pikselden metreye RMS hata 1,325 mm.
- 54 köşenin hepsiyle: 0,631 mm.
- Önce bozulma giderilip 54 köşeyle: 0,136 mm. Bozulma (*k*₁ = −0,266) hatanın çoğunu taşıyordu.
- İlk ve son köşe arası ölçülen 0,2357 m, gerçek 0,2358 m. `cv2.findHomography` ile farkımız 1,4×10⁻⁵ m (eşik 10⁻³ m: GEÇTİ).

**Uzaklıkla çözünürlük kaybı (türetme).** Kamera *h* yükseklikte, zemine *α* açısıyla bakan bir ışın zemini *Y* = *h* cot α'da keser.

![Türetme kartı: 11. Zemin düzlemi: pikselden metreye, kuşbakışı ve araç hızı](gorsel/k4-tur-11.png)

*Türetme kartı: Zemin düzlemi: pikselden metreye, kuşbakışı ve araç hızı (adımlar numaralı).*

Sayı: *h* = 6 m, *f* = 1000: *Y* = 10 m'de 2,27 cm; 20 m'de 7,27 cm; 30 m'de 15,6 cm. Kod (8. bölüm) aynı kamerada 2,18; 7,22; 15,17 cm ölçtü. Fark, eksenden uzak pikselde *dα*'nın 1/*f*'den biraz küçük olmasındandır (cos² çarpanı).

**Araç hızı (sentetik trafik kamerası).** Kamera 6 m yükseklikte, 20° aşağı bakar; *f* = 1000, 1280×720. Şerit işaretleri 3,5 m genişlikte ve *Y* = 10-30 m arasında 4 köşe verir; köşelerin pikseli 0,5 piksel "tıklama gürültüsü" ile ölçülür.

![Türetme kartı: 11. Zemin düzlemi: pikselden metreye, kuşbakışı ve araç hızı](gorsel/k4-tur-12.png)

*Türetme kartı: Zemin düzlemi: pikselden metreye, kuşbakışı ve araç hızı (adımlar numaralı).*

![Tavan noktası zemin homografisiyle daha uzağa izdüşer](gorsel/k4-sek-04.png)

*Şekil 4. Zemin homografisi her pikselin zeminde olduğunu varsayar. Aracın tavanındaki P noktasının ışını (turuncu) zemini P'nin gerçek ayağından daha uzakta, G'de keser. Araç ilerledikçe G, P'den h/(h − z) kat hızlı ilerler: tavan noktası hızı büyük gösterir.*

**Tavan noktası yanıltır (türetme).** Kamera merkezi `C = (C_x, C_y, h)`, nokta `P = (P_x, P_y, z)`, 0 ≤ *z* < *h*.

![Türetme kartı: 11. Zemin düzlemi: pikselden metreye, kuşbakışı ve araç hızı](gorsel/k4-tur-13.png)

*Türetme kartı: Zemin düzlemi: pikselden metreye, kuşbakışı ve araç hızı (adımlar numaralı).*

Kod: tavan noktası (1,5 m) ile 66,75 km/h ölçüldü; beklenen oran 1,3333, ölçülen 1,3350 (fark eşiği 0,01: GEÇTİ). Hız ölçerken her zaman zemine değen noktayı (tekerlek ya da kutunun alt kenarının ortası) izle.

> **Sonuç: zemin homografisi.** 4+ referans noktadan `H_gz`; önce bozulmayı gider. Kuşbakışı `= MH_gz`. Çözünürlük uzakta (*h*² + *Y*²)/(*fh*) ile kötüleşir. Yalnız zemindeki noktayı ölç; *z* yüksekliğindeki nokta *h*/(*h* − *z*) kat yanılır.

#### 12. Panorama ve homografi zinciri

Yerinde dönen bir kamera (PTZ ya da elde döndürülen fotoğraf makinesi) 3. bölümün durumudur: ardışık görüntüler `H_(i→i+1) = KR_(i+1) R_i^T K^(−1)` ile bağlanır (SZ (9.5)).

![Türetme kartı: 12. Panorama ve homografi zinciri](gorsel/k4-tur-14.png)

*Türetme kartı: Panorama ve homografi zinciri (adımlar numaralı).*

**Hata birikimi.** Her kestirim küçük bir hata taşır: `Ĥ_(i→i+1) = H_(i→i+1) (I + E_i)`. Çarpımda birinci dereceden terimler toplanır; hata zincir boyuyla büyür. Kod (9. bölüm, sentetik saf dönme, 12° adımlı 5 görünüm): tek çift hataları 0,099-0,214 piksel; zincir 0 → 1: 0,099; 0 → 2: 0,249; 0 → 3: 1,369; 0 → 4: 1,510 piksel. 360° panoramada bu birikim başla sonun arasında açıklık ya da bindirme bırakır (SZ §9.1.4, s. 435). Çözüm, bütün çiftleri birlikte en iyileyen küresel hizalamadır (SZ §9.2, s. 441; demet ayarı, Ders 4.5).

Not: doğrudan 0 → 2 kestirimi 0,510 piksel hata verdi, zincir 0 → 1 → 2 ise 0,249. Az örtüşen çiftte eşleşme azdır ve dağılımı dardır; kısa zincir bazen doğrudan kestirimden iyidir. Genel kural: zincir uzadıkça hata büyür.

#### 13. Homografinin yanıltıcı olduğu durumlar

**Paralaks (türetme).** 2. bölümde düzlem dışı bir nokta al: *n*ᵀ*X*₁ + *d* = *δ*. *δ*, noktanın düzleme işaretli uzaklığıdır (‖*n*‖ = 1; *d* > 0 seçilirse, yani *n* düzlemden kameraya bakarsa, kamera tarafı artı).

![Türetme kartı: 13. Homografinin yanıltıcı olduğu durumlar](gorsel/k4-tur-15.png)

*Türetme kartı: Homografinin yanıltıcı olduğu durumlar (adımlar numaralı).*

Bu, SZ'nin "düzlem artı paralaks" (plane plus parallax) gösteriminin özüdür (SZ (2.66), s. 55). Kod (2. bölüm), ‖*t*‖ = 1,063 m, düzlem 5 m ötede:

![Tablo](gorsel/k4-tab-01.png)

Öteleme 10 kat küçülünce (0,5 m yükseklik) ortalama hata 21,90'dan 2,57 piksele indi. Tam 10 kat değil; çünkü izdüşümdeki bölme (*Z*₂'ye) de değişir.

**Yanıltıcı durumların listesi.**

- **Düzlem dışı nesne yüksekliği.** Zemin homografisiyle kişinin başı ya da aracın tavanı ölçülür (11. bölüm: %33,5 hız hatası).
- **Öteleme + 3B sahne.** Elde dolaşarak çekilmiş panoramada yakın nesneler "hayalet" (çift görüntü) bırakır. Dönme kameranın ön düğüm noktası (front nodal point) etrafında yapılmalıdır (SZ §2.2.3, s. 71); yerel düzeltme için SZ §9.2.2 paralaks giderme.
- **Düz olmayan zemin.** Rampa, kaldırım, eğimli otopark: tek düzlem varsayımı bozulur. Bölgelere ayrı homografi gerekir.
- **Lens bozulması.** Bozulmuş görüntüde doğrular eğridir; homografi doğruları doğruya götürür. 11. bölümde bozulma giderilmeden hata 4,6 kat büyüktü.
- **Hareketli kamera ve sabit *H*.** Rüzgârla sallanan direkteki kamerada bir kez kestirilen *H* zamanla geçersizleşir; referans noktaları düzenli denetle.

> **Sonuç: sınır.** Paralaks hatası ∝ *δ*‖*t*‖/*d*. Homografi yalnız düzlemde (*δ* = 0) ya da saf dönmede (*t* = 0) doğrudur. Gerisi yaklaşıklıktır; hatayı sayıyla ölç.

### Elle örnek: dört noktadan homografi

Gerçek homografi *H* = `[[2, 0, 1], [0, 2, 0], [1, 0, 1]]`. Kaynak noktalar birim karenin köşeleri. Amaç: eşleşmelerden *H*'yi geri bulmak ve her ara sonucu yazmak.

#### Adım 1: noktaları eşle

- (0, 0): *H*(0, 0, 1)ᵀ = (1, 0, 1) → (1, 0).
- (1, 0): (2 + 1, 0, 1 + 1) = (3, 0, 2) → (1,5; 0).
- (1, 1): (3, 2, 2) → (1,5; 1).
- (0, 1): (1, 2, 1) → (1, 2).

Kare bir yamuğa döndü: alt kenar [1; 1,5], sol kenar [0; 2]. Paralellik korunmadı; doğrular doğru kaldı.

#### Adım 2: *A* matrisi

Her çift iki satır verir (4. bölüm). Örnek: (1, 1) → (1,5; 1): birinci satır [1, 1, 1, 0, 0, 0, −1,5, −1,5, −1,5], ikinci satır [0, 0, 0, 1, 1, 1, −1, −1, −1].

![Formül: A = \begin{pmatrix} 0 & 0 & 1 & 0 & 0 & 0 & 0 & 0 & -1 \\ 0 & 0 & 0 & 0 & 0 & 1 & 0 & 0 & 0 \\ 1 & 0 & 1 & 0 & 0 & 0 & -1{,}5 & 0 & -1{,}5 \\ 0 & 0 & 0 & 1 & 0 & 1 & 0 & 0 & 0 \\ 1 & 1 & 1 & 0 & 0 & 0 & -1{,}5 & -1{,}5 & -1{,}5 \\ 0 & 0 & 0 & 1 & 1 & 1 & -1 & -1 & -1 \\ 0 & 1 & 1 & 0 & 0 & 0 & 0 & -1 & -1 \\ 0 & 0 & 0 & 0 & 1 & 1 & 0 & -2 & -2 \end{pmatrix}.](gorsel/k4-form-08.png)

#### Adım 3: gerçek *h* sıfır uzayında mı?

*h* = (2, 0, 1, 0, 2, 0, 1, 0, 1). Beşinci satır: 1·2 + 1·0 + 1·1 − 1,5·1 − 1,5·0 − 1,5·1 = 2 + 1 − 1,5 − 1,5 = 0. Altıncı satır: 0 + 2 + 0 − 1 − 0 − 1 = 0. Sekizinci satır: 2 + 0 − 0 − 2 = 0. Sekiz satırın hepsi 0 verir (kod: `A h = [0 … 0]`).

#### Adım 4: SVD ve ölçek

- *A*'nın 8 tekil değeri: 5,133; 2,681; 1,898; 1,289; 1,272; 0,811; 0,399; 0,120. Hiçbiri sıfır değil: rütbe 8. Dokuzuncu tekil değer yoktur, yani 0'dır; *v*₉ sıfır uzayını gerer.
- ‖*h*‖ = √(4 + 1 + 4 + 1 + 1) = √(11) = 3,316625. *h*/‖*h*‖ = (0,603023; 0; 0,301511; 0; 0,603023; 0; 0,301511; 0; 0,301511). SVD'nin *v*₉'u tam budur (işaret de aynı çıktı).
- *h*₃₃ = 0,301511'e böl: *H* = `[[2, 0, 1], [0, 2, 0], [1, 0, 1]]`. Gerçek *H* geri geldi (fark 3,1×10⁻¹⁵, eşik 10⁻⁹: GEÇTİ).
- Beşinci nokta (0,5; 0,5): *H***x** = (2; 1; 1,5) → (1,333333; 0,666667).

#### Adım 5: Hartley dönüşümleri

- **Kaynak.** Ağırlık merkezi (0,5; 0,5). Her köşenin uzaklığı √(0,25 + 0,25) = 0,707107; ortalama *d̄* = 0,707107. *s* = √2/0,707107 = 2. *T* = `[[2, 0, −1], [0, 2, −1], [0, 0, 1]]`. Normalleştirilmiş noktalar (±1, ±1): ortalama uzaklık √2.
- **Hedef.** Ağırlık merkezi ((1 + 1,5 + 1,5 + 1)/4; (0 + 0 + 1 + 2)/4) = (1,25; 0,75). Farklar: (−0,25; −0,75), (0,25; −0,75), (0,25; 0,25), (−0,25; 1,25). Uzaklıklar: √(0,625) = 0,790569 (iki kez), √(0,125) = 0,353553, √(1,625) = 1,274755. Ortalama 3,209447/4 = 0,802362.
- *s*′ = 1,414214/0,802362 = 1,762563. *T*′₁₃ = −*s*′·1,25 = −2,203204; *T*′₂₃ = −*s*′·0,75 = −1,321923.
- *T*′**x**′₁ = (1,762563·1 − 2,203204; − 1,321923) = (−0,440641; − 1,321923). Öteki üçü kodun çıktısında.
- Normalleştirilmiş DLT ve *H* = *T*′⁻¹*ĤT* yine gerçek *H*'yi verdi (fark 6,7×10⁻¹⁶).

#### Adım 6: gürültülü bir çiftte üç hata

Ölçülen çift: **x** = (0,5; 0,5), **x**′ = (1,4; 0,6). Gerçek *H* ile:

- **İleri aktarım.** *H***x** → (1,333333; 0,666667). *d*² = (1,4 − 1,333333)² + (0,6 − 0,666667)² = 0,004444 + 0,004444 = 0,008889.
- **Geri aktarım.** *H*⁻¹**x**′: *H*(*x*, *y*, 1)ᵀ = *λ*(1,4; 0,6; 1) çöz. Üçüncü satır *x* + 1 = *λ*; birinci satır 2*x* + 1 = 1,4*λ* = 1,4*x* + 1,4 → *x* = 0,666667, *λ* = 1,666667; ikinci satır 2*y* = 0,6*λ* = 1 → *y* = 0,5. *d*² = (0,666667 − 0,5)² + 0 = 0,027778.
- **Simetrik.** 0,008889 + 0,027778 = 0,036667. Geri yönde hata yaklaşık 3,1 kat büyük: *H*⁻¹ bu bölgede uzaklıkları büyütür.
- **Cebirsel** (*h*₃₃ = 1 ölçeği). *c* = *h*₃ᵀ**x** = 0,5 + 1 = 1,5. Birinci satır: *c*(*x̂*′ − *x*′) = 1,5·(1,333333 − 1,4) = −0,1. İkinci satır: 1,5·(0,666667 − 0,6) = 0,1. Doğrudan satır çarpımı da 2·0,5 + 1 − 1,4·(0,5 + 1) = −0,1 verir. Cebirsel artık, geometrik artığın *c* = 1,5 katıdır (7. bölüm).

![Tablo](gorsel/k4-tab-02.png)

### Kod: DLT, RANSAC, çarpıtma, zemin ve panorama

Dosya: `asama-4/kod/0012_homografi_dlt.py`. Ortam: Python 3.12, NumPy 2.5.5, SciPy 1.18.1, OpenCV (contrib) 5.1.0, Matplotlib; yalnız CPU, bu makinede yaklaşık 9 saniye. Tohum sabit (`np.random.default_rng(0)`, `cv2.setRNGSeed(0)`). Bu derste kamera karesi yerine OpenCV örnek görüntüleri (`box.png`, `box_in_scene.png`, `left01.jpg`, `building.jpg`) ve sentetik veri kullanılır. Dosya yoksa kod indirme adresini yazdırıp durur.

**Temel işlevler.**

- `homojen(p)`: (*N*, 2) noktaların sonuna 1 ekler.
- `uygula(H, p)`: **x**′ ∼ *H***x** ve son bileşene bölme. Satır vektörlerinde *H***x**, `x @ H.T` diye yazılır. `cv2.perspectiveTransform`'un karşılığıdır.
- `dlt_matrisi(x, xp)`: 4. bölümün iki satırı. Çift satırlar (`0::2`) *x*′ denklemi, tek satırlar (`1::2`) *y*′ denklemi; sütun sırası *h*'nin satır satır sırasıdır.
- `dlt(x, xp)`: `np.linalg.svd`'nin döndürdüğü `Vt`'nin son satırı *v*₉ᵀ'dur (5. bölüm). Gösterim için *h*₃₃'e bölünür.
- `hartley_T(p)`: ağırlık merkezi, ortalama uzaklık, *s* = √2/*d̄* ve *T* (6. bölüm).
- `dlt_norm(x, xp)`: *T*, *T*′ → noktaları dönüştür → `dlt` → *H* = *T*′⁻¹*ĤT*.
- `hata_cebirsel`, `hata_aktarim`, `hata_simetrik`: 7. bölümün üç tanımı. Aktarım işlevi nokta başına *d*² döndürür; RMS için ortalamanın karekökü alınır.
- `iyilestir(H0, x, xp)`: *h*₃₃ = 1 sabit, 8 parametreyle simetrik aktarım artıklarını `scipy.optimize.least_squares(method="lm")` ile en küçükler. Başlangıç: normalleştirilmiş DLT.
- `kose_farki(H1, H2, w, h)`: görüntünün dört köşesini iki matrisle eşler; en büyük piksel farkını verir. İki *H*'yi karşılaştırmanın piksel cinsinden ölçütüdür.
- `dejenere(p)`: dört noktanın dört üçlüsünde |*a*×*b*| ≤ 0,01‖*a*‖‖*b*‖ denetimi (8. bölüm). Ölçek bağımsızdır; birim karede de piksel koordinatında da çalışır.
- `ransac_H`: 8. bölümün altı adımı. `i` atılan dejenere örnekleri de sayar. `gerek`, en iyi model her iyileşince formülle güncellenir ve `maks` ile sınırlanır. Döngüden sonra iki tur yeniden kestirim yapılır.
- `kamera_dondur`, `izdusum`: sentetik kameralar için `R_y R_x R_z` ve *P* = *K*[*R*| *t*] izdüşümü (Ders 4.1, Konu 1). `izdusum` derinliği de döndürür; kamera önü denetimi için.
- `sift_eslesme`: SIFT (Ders 4.3, Konu 1), kaba kuvvet L2 eşleme, iki en yakın komşu ve Lowe oran testi (`oran`). `oran=1.01` testi fiilen kapatır.

```
"""Ders 0012 — Homografi, DLT ve düzlem tabanlı eşleme.

Bölümler:
  1. Elle örnek: 4 nokta, A matrisi, SVD ile DLT, Hartley normalleştirmesi
  2. Homografinin iki geçerli durumu: düzlem sahne H = K(R - t n^T/d)K^-1 ve saf dönme H = K R K^-1;
     düzlem dışı noktada paralaks hatası
  3. Normalleştirme ve koşul sayısı: ham ve normalleştirilmiş DLT, cebirsel / geometrik /
     simetrik aktarım hatası, doğrusal olmayan iyileştirme, cv2.findHomography ile karşılaştırma
  4. Dejenere durum: üçü doğrusal dört nokta
  5. RANSAC + DLT: box.png -> box_in_scene.png (SIFT), iç değerlerle yeniden kestirim,
     cv2.findHomography (RANSAC, USAC_MAGSAC) ile karşılaştırma
  6. warpPerspective: NumPy ile ters eşleme, cv2 ile karşılaştırma, ileri eşlemede delikler
  7. Zemin düzlemi: left01.jpg satranç tahtasında pikselden metreye ve kuşbakışı
  8. Araç hızı ölçümü (sentetik trafik kamerası) ve tavan noktasının yanıltması
  9. Panorama: saf dönme ile sentetik görünümler, homografi zinciri ve hata birikimi
Bu derste kamera karesi yerine OpenCV örnek görüntüleri (box, box_in_scene, left01, building) ve
sentetik veri kullanılır. Yalnız CPU, birkaç saniye. Tohum sabit.
"""
import math
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy.optimize import least_squares

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "opencv"
rng = np.random.default_rng(0)             # tohum sabit
cv2.setRNGSeed(0)                          # OpenCV RANSAC örneklemesi için
np.set_printoptions(precision=6, suppress=True, linewidth=120)
T0 = time.perf_counter()


def oku(ad, renk=cv2.IMREAD_COLOR):
    yol = VERI / ad
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{ad}")
    return cv2.imread(str(yol), renk)


def baslik(s):
    print(f"\n=== {s} ===")


def denetle(ad, deger, esik):
    """Sayısal denetim: deger < esik ise GEÇTİ."""
    print(f"  denetim: {ad} = {deger:.3e}  eşik {esik:.0e}  -> {'GEÇTİ' if deger < esik else 'KALDI'}")


# ---------------------------------------------------------------- temel işlevler
def homojen(p):
    """(N, 2) -> (N, 3): sona 1 ekle."""
    return np.hstack([p, np.ones((len(p), 1))])


def uygula(H, p):
    """x' ~ H x; (N, 2) noktaya uygula ve son bileşene böl."""
    q = homojen(p) @ H.T                   # satır vektörlerinde H x = x^T H^T
    return q[:, :2] / q[:, 2:3]


def dlt_matrisi(x, xp):
    """Her eşleşme için iki satır (ders, Bölüm 4):
       [x y 1 0 0 0 -u x -u y -u] h = 0
       [0 0 0 x y 1 -v x -v y -v] h = 0"""
    N = len(x)
    A = np.zeros((2 * N, 9))
    X, Y = x[:, 0], x[:, 1]
    u, v = xp[:, 0], xp[:, 1]
    A[0::2, 0], A[0::2, 1], A[0::2, 2] = X, Y, 1
    A[0::2, 6], A[0::2, 7], A[0::2, 8] = -u * X, -u * Y, -u
    A[1::2, 3], A[1::2, 4], A[1::2, 5] = X, Y, 1
    A[1::2, 6], A[1::2, 7], A[1::2, 8] = -v * X, -v * Y, -v
    return A


def dlt(x, xp):
    """Ham DLT: ||h|| = 1 altında ||A h|| en küçük -> V'nin son sütunu."""
    A = dlt_matrisi(x, xp)
    _, s, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2], s


def hartley_T(p):
    """Ağırlık merkezi orijine, ortalama uzaklık sqrt(2)."""
    m = p.mean(axis=0)
    d = np.sqrt(((p - m) ** 2).sum(axis=1)).mean()
    s = math.sqrt(2) / d
    return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1.0]])


def dlt_norm(x, xp):
    """Normalleştirilmiş DLT: H = T'^-1 Ĥ T."""
    T, Tp = hartley_T(x), hartley_T(xp)
    Hh, s = dlt(uygula(T, x), uygula(Tp, xp))
    H = np.linalg.inv(Tp) @ Hh @ T
    return H / H[2, 2], s


def hata_cebirsel(H, x, xp):
    """||A h||, ||h|| = 1 ölçeğinde (cebirsel hata)."""
    h = H.ravel() / np.linalg.norm(H)
    return np.linalg.norm(dlt_matrisi(x, xp) @ h)


def hata_aktarim(H, x, xp):
    """Tek yönlü aktarım hatası: her nokta için d(x', Hx)^2."""
    return ((uygula(H, x) - xp) ** 2).sum(axis=1)


def hata_simetrik(H, x, xp):
    """Simetrik aktarım hatası: d(x, H^-1 x')^2 + d(x', H x)^2."""
    return hata_aktarim(np.linalg.inv(H), xp, x) + hata_aktarim(H, x, xp)


def iyilestir(H0, x, xp):
    """Simetrik aktarım hatasını Levenberg-Marquardt ile en küçükle (8 parametre, h33 = 1)."""
    def artik(h8):
        H = np.append(h8, 1.0).reshape(3, 3)
        return np.concatenate([(uygula(H, x) - xp).ravel(),
                               (uygula(np.linalg.inv(H), xp) - x).ravel()])
    r = least_squares(artik, (H0 / H0[2, 2]).ravel()[:8], method="lm")
    return np.append(r.x, 1.0).reshape(3, 3)


def kose_farki(H1, H2, w, h):
    """Görüntünün dört köşesinin iki H altındaki görüntüleri arasındaki en büyük fark (piksel)."""
    k = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    return np.abs(uygula(H1, k) - uygula(H2, k)).max()


def dejenere(p, esik=1e-2):
    """Dört noktadan herhangi üçü (neredeyse) doğrusal mı?
    |a x b| = |a| |b| sin(açı); sin(açı) <= esik ise (yaklaşık 0,57 derece) doğrusal say."""
    for i, j, k in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]:
        a, b = p[j] - p[i], p[k] - p[i]
        if abs(a[0] * b[1] - a[1] * b[0]) <= esik * np.linalg.norm(a) * np.linalg.norm(b):
            return True
    return False


def ransac_H(x, xp, esik=3.0, p=0.999, maks=2000, rng=rng):
    """4 noktalı RANSAC + normalleştirilmiş DLT; uyarlamalı yineleme; iç değerlerle yeniden kestirim."""
    N = len(x)
    en_iyi, en_say, gerek, i, atlanan = None, 0, maks, 0, 0
    while i < gerek:
        i += 1
        idx = rng.choice(N, 4, replace=False)
        if dejenere(x[idx]) or dejenere(xp[idx]):
            atlanan += 1
            continue
        H, _ = dlt_norm(x[idx], xp[idx])
        ic = hata_aktarim(H, x, xp) < esik ** 2
        if ic.sum() > en_say:
            en_iyi, en_say = ic, ic.sum()
            w = en_say / N
            gerek = min(maks, math.ceil(math.log(1 - p) / math.log(1 - w ** 4))) if w < 1 else 1
    H, _ = dlt_norm(x[en_iyi], xp[en_iyi])        # iç değerlerle yeniden kestirim
    ic2 = hata_aktarim(H, x, xp) < esik ** 2       # yeni H ile iç değerleri yeniden say
    H, _ = dlt_norm(x[ic2], xp[ic2])
    return H, ic2, i, atlanan, en_say


def kamera_dondur(yaw=0.0, pitch=0.0, roll=0.0):
    """Ry(yaw) Rx(pitch) Rz(roll), derece."""
    a, b, c = np.deg2rad([yaw, pitch, roll])
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def izdusum(K, R, t, X):
    Xc = X @ R.T + t
    q = Xc @ K.T
    return q[:, :2] / q[:, 2:3], Xc[:, 2]


def sift_eslesme(g1, g2, oran=0.75):
    sift = cv2.SIFT_create()
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    es = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    iyi = [m for m, n in es if m.distance < oran * n.distance]
    x = np.float64([k1[m.queryIdx].pt for m in iyi])
    xp = np.float64([k2[m.trainIdx].pt for m in iyi])
    return x, xp, len(k1), len(k2), len(es)


# ================================================================ 1. Elle örnek
baslik("1. Elle örnek: dört nokta ve DLT")
H_gercek = np.array([[2.0, 0, 1], [0, 2, 0], [1, 0, 1]])
x4 = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
xp4 = uygula(H_gercek, x4)
print("x  =", x4.tolist())
print("x' = H x =", xp4.tolist())
A4 = dlt_matrisi(x4, xp4)
print("A (8x9) =\n", A4 + 0.0)                # + 0.0: -0 yazımını 0 yapar
h_g = H_gercek.ravel()
print("A h (gerçek h ile) =", A4 @ h_g)
H_dlt, s4 = dlt(x4, xp4)
print("tekil değerler =", s4)
print("V'nin son sütunu (||h|| = 1) =", np.round(np.linalg.svd(A4)[2][-1], 12) + 0.0)
print("h33'e bölünmüş H =\n", np.round(H_dlt, 12) + 0.0)
print("beşinci nokta (0.5, 0.5) ->", uygula(H_dlt, np.array([[0.5, 0.5]]))[0])
# çapraz çarpım biçimi: üç denklemden üçüncüsü ilk ikisinin birleşimi
xh, xph = np.array([1.0, 1, 1]), np.array([1.5, 1, 1])
Hx = H_gercek @ xh
print("H (1,1,1) =", Hx, " x' x Hx =", np.cross(xph, Hx))
T, Tp = hartley_T(x4), hartley_T(xp4)
print("T =\n", T)
print("T x =", uygula(T, x4).tolist())
print("x' ağırlık merkezi =", xp4.mean(0), " uzaklıklar =", np.sqrt(((xp4 - xp4.mean(0)) ** 2).sum(1)))
print("T' =\n", Tp)
print("T' x' =\n", uygula(Tp, xp4))
H_n, s4n = dlt_norm(x4, xp4)
print("normalleştirilmiş DLT H =\n", np.round(H_n, 12) + 0.0)
print("|H_norm - H_gerçek| max =", np.abs(H_n - H_gercek).max())
denetle("|H_dlt - H_gerçek| ve |H_norm - H_gerçek| büyüğü",
        max(np.abs(H_dlt - H_gercek).max(), np.abs(H_n - H_gercek).max()), 1e-9)
# gürültülü bir nokta için hatalar
x5 = np.array([[0.5, 0.5]]); xp5 = np.array([[1.4, 0.6]])
print("gürültülü çift (0.5,0.5)->(1.4,0.6): aktarım d^2 =", hata_aktarim(H_gercek, x5, xp5),
      " simetrik =", hata_simetrik(H_gercek, x5, xp5))
print("H^-1 (1.4, 0.6) =", uygula(np.linalg.inv(H_gercek), xp5)[0])
r5 = dlt_matrisi(x5, xp5) @ h_g
print("cebirsel artık (h33 = 1 ölçeğinde) =", r5, " w = h3^T x =", H_gercek[2] @ [0.5, 0.5, 1])

# ================================================================ 2. İki geçerli durum
baslik("2. Düzlem sahne ve saf dönme")
K = np.array([[800.0, 0, 640], [0, 800, 360], [0, 0, 1]])
R = kamera_dondur(yaw=10, pitch=-5, roll=2)
t = np.array([-1.0, 0.2, 0.3])
n = np.array([0.0, -0.6, -0.8]); n /= np.linalg.norm(n)   # düzlem: n^T X + d = 0 (kamera 1 koordinatı)
d = 5.0
H_duz = K @ (R - np.outer(t, n) / d) @ np.linalg.inv(K)
# düzlem üstünde rastgele noktalar: X = X0 + a e1 + b e2, n^T X0 = -d
X0 = -d * n
e1 = np.cross(n, [1.0, 0, 0]); e1 /= np.linalg.norm(e1)
e2 = np.cross(n, e1)
ab = rng.uniform(-2, 2, (200, 2))
Xp = X0 + ab[:, :1] * e1 + ab[:, 1:] * e2
print("düzlem denklemi artığı max |n^T X + d| =", np.abs(Xp @ n + d).max())
x1, z1 = izdusum(K, np.eye(3), np.zeros(3), Xp)
x2, z2 = izdusum(K, R, t, Xp)
print("bütün noktalar iki kameranın önünde:", bool((z1 > 0).all() and (z2 > 0).all()))
print("düzlem: max |H x1 - x2| =", np.abs(uygula(H_duz, x1) - x2).max(), "piksel")
H_yanlis = K @ (R + np.outer(t, n) / d) @ np.linalg.inv(K)
print("işaret ters (R + t n^T/d): max hata =", np.abs(uygula(H_yanlis, x1) - x2).max(), "piksel")
# saf dönme: herhangi derinlik
Xr = np.column_stack([rng.uniform(-3, 3, 200), rng.uniform(-2, 2, 200), rng.uniform(2, 50, 200)])
x1r, _ = izdusum(K, np.eye(3), np.zeros(3), Xr)
x2r, zr = izdusum(K, R, np.zeros(3), Xr)
H_don = K @ R @ np.linalg.inv(K)
print("saf dönme (derinlik 2-50 m): max |K R K^-1 x1 - x2| =", np.abs(uygula(H_don, x1r) - x2r).max(), "piksel")
denetle("düzlem ve saf dönme aktarımının büyüğü (piksel)",
        max(np.abs(uygula(H_duz, x1) - x2).max(), np.abs(uygula(H_don, x1r) - x2r).max()), 1e-9)
# öteleme varken düzlem dışı nokta: paralaks
print("düzlemden yükseklik (m) -> aktarım hatası (piksel), öteleme |t| = %.3f m" % np.linalg.norm(t))
for yuk in [0.0, 0.05, 0.2, 0.5, 1.0]:
    Xy = Xp + yuk * n                       # n düzlemden kameraya doğru gösterir: n^T 0 + d = d > 0
    a1, _ = izdusum(K, np.eye(3), np.zeros(3), Xy)
    a2, _ = izdusum(K, R, t, Xy)
    e = np.sqrt(hata_aktarim(H_duz, a1, a2))
    print(f"  yükseklik {yuk:4.2f}: ortalama {e.mean():8.3f}  en büyük {e.max():8.3f}")
print("aynı noktalarda t -> t/10 (küçük taban çizgisi), yükseklik 0.5 m:")
H_k = K @ (R - np.outer(t / 10, n) / d) @ np.linalg.inv(K)
Xy = Xp + 0.5 * n
a1, _ = izdusum(K, np.eye(3), np.zeros(3), Xy)
a2, _ = izdusum(K, R, t / 10, Xy)
print("  ortalama hata =", np.sqrt(hata_aktarim(H_k, a1, a2)).mean(), "piksel")

# ================================================================ 3. Normalleştirme ve koşul sayısı
baslik("3. Normalleştirme, koşul sayısı ve hata türleri")
H_s = np.array([[0.9, 0.05, 30], [-0.08, 1.1, 20], [2e-4, 1e-4, 1.0]])
izgara = np.stack(np.meshgrid(np.linspace(0, 1280, 9), np.linspace(0, 720, 6)), -1).reshape(-1, 2)
sonuc = {"ham": [], "norm": [], "norm+LM": [], "cv2 (0)": []}
kosul = {"ham": [], "norm": []}
cebir = {"ham": [], "norm": []}
NS = 300
sigma = 1.0
for deneme in range(NS):
    xa = rng.uniform([0, 0], [1280, 720], (20, 2))
    xb = uygula(H_s, xa) + rng.normal(0, sigma, (20, 2))
    Hh, sh = dlt(xa, xb)
    Hn, sn = dlt_norm(xa, xb)
    T_, Tp_ = hartley_T(xa), hartley_T(xb)
    sn_hat = np.linalg.svd(dlt_matrisi(uygula(T_, xa), uygula(Tp_, xb)), compute_uv=False)
    kosul["ham"].append(sh[0] / sh[-2]); kosul["norm"].append(sn_hat[0] / sn_hat[-2])
    Hl = iyilestir(Hn, xa, xb)
    Hc, _ = cv2.findHomography(xa, xb, 0)
    for ad, H_ in [("ham", Hh), ("norm", Hn), ("norm+LM", Hl), ("cv2 (0)", Hc)]:
        sonuc[ad].append(np.sqrt(hata_aktarim(H_, izgara, uygula(H_s, izgara)).mean()))
    if deneme == 0:
        print("ilk deneme, aynı 20 eşleşmede (ölçüm verisi) hatalar:")
        print(f"  {'yöntem':8s} {'cebirsel':>12s} {'aktarım RMS':>12s} {'simetrik RMS':>13s}")
        for ad, H_ in [("ham", Hh), ("norm", Hn), ("norm+LM", Hl), ("cv2 (0)", Hc)]:
            print(f"  {ad:8s} {hata_cebirsel(H_, xa, xb):12.6f} "
                  f"{np.sqrt(hata_aktarim(H_, xa, xb).mean()):12.4f} {np.sqrt(hata_simetrik(H_, xa, xb).mean()):13.4f}")
print(f"{NS} deneme, 20 nokta, gürültü sigma = {sigma} piksel, 1280x720:")
print("  koşul sayısı s1/s8 (A):  ham medyan %.3e   normalleştirilmiş medyan %.1f" %
      (np.median(kosul["ham"]), np.median(kosul["norm"])))
for ad in sonuc:
    e = np.array(sonuc[ad])
    print(f"  {ad:8s} gerçek H'ye göre ızgara RMS: medyan {np.median(e):.4f}  ortalama {e.mean():.4f}  en büyük {e.max():.4f} piksel")
print("  ham / norm medyan oranı = %.2f" % (np.median(sonuc["ham"]) / np.median(sonuc["norm"])))
# gürültü düzeyine göre (grafik için)
sig_list = [0.25, 0.5, 1, 2, 4]
graf = {"ham": [], "norm": [], "norm+LM": []}
for sg in sig_list:
    tmp = {k: [] for k in graf}
    for _ in range(100):
        xa = rng.uniform([0, 0], [1280, 720], (20, 2))
        xb = uygula(H_s, xa) + rng.normal(0, sg, (20, 2))
        Hn = dlt_norm(xa, xb)[0]
        for ad, H_ in [("ham", dlt(xa, xb)[0]), ("norm", Hn), ("norm+LM", iyilestir(Hn, xa, xb))]:
            tmp[ad].append(np.sqrt(hata_aktarim(H_, izgara, uygula(H_s, izgara)).mean()))
    for k in graf:
        graf[k].append(np.median(tmp[k]))
print("gürültüye göre medyan ızgara RMS (piksel):")
for i, sg in enumerate(sig_list):
    print(f"  sigma {sg:4.2f}: ham {graf['ham'][i]:.4f}  norm {graf['norm'][i]:.4f}  norm+LM {graf['norm+LM'][i]:.4f}")

# ================================================================ 4. Dejenere durum
baslik("4. Dejenere durum: üçü doğrusal dört nokta")
xd = np.array([[0, 0], [1, 0], [2, 0], [0, 1]], float)   # ilk üçü y = 0 doğrusunda
xpd = uygula(H_gercek, xd)
sd = np.linalg.svd(dlt_matrisi(xd, xpd), compute_uv=False)
print("x =", xd.tolist(), " x' =", xpd.tolist())
print("tekil değerler =", sd)
print("rütbe (eşik 1e-10 * s1) =", int((sd > 1e-10 * sd[0]).sum()), " (iyi durumda 8)")
print("dejenere() testi:", dejenere(xd), " iyi dörtlü için:", dejenere(x4))
Hcd, _ = cv2.findHomography(xd, xpd, 0)
print("cv2.findHomography sonucu:", None if Hcd is None else Hcd.round(4).tolist())
# 4 noktadaki hata 0 olsa da başka noktada yanlış olabilir
if Hcd is not None:
    print("cv2 sonucu 4 noktada max hata =", np.abs(uygula(Hcd, xd) - xpd).max(),
          " (0.5, 0.5) noktasında gerçek =", uygula(H_gercek, np.array([[0.5, 0.5]]))[0],
          " cv2 =", uygula(Hcd, np.array([[0.5, 0.5]]))[0])

# ================================================================ 5. RANSAC + DLT
baslik("5. RANSAC + DLT: box.png -> box_in_scene.png")
g1 = oku("box.png", cv2.IMREAD_GRAYSCALE)
g2 = oku("box_in_scene.png", cv2.IMREAD_GRAYSCALE)
x, xp, n1, n2, nes = sift_eslesme(g1, g2)
print(f"SIFT nokta: {n1} / {n2}; oran testi (0.75) sonrası eşleşme: {len(x)}")
t1 = time.perf_counter()
H_r, ic, yineleme, atlanan, ilk_say = ransac_H(x, xp, esik=3.0, rng=np.random.default_rng(1))
t_r = time.perf_counter() - t1
print(f"bizim RANSAC: yineleme {yineleme}, dejenere atlanan {atlanan}, en iyi örnekte iç değer {ilk_say}, "
      f"yeniden kestirim sonrası iç değer {ic.sum()} / {len(x)}  ({1000 * t_r:.1f} ms)")
w = ic.sum() / len(x)
print(f"iç değer oranı w = {w:.3f}; N = ln(0.001)/ln(1-w^4) = {math.log(0.001) / math.log(1 - w ** 4):.1f}")
H_cv, m_cv = cv2.findHomography(x, xp, cv2.RANSAC, 3.0)
H_mg, m_mg = cv2.findHomography(x, xp, cv2.USAC_MAGSAC, 3.0)
m_cv, m_mg = m_cv.ravel().astype(bool), m_mg.ravel().astype(bool)
print("cv2 RANSAC iç değer:", m_cv.sum(), "  USAC_MAGSAC iç değer:", m_mg.sum())
print("iç değer kümesi ortaklığı (bizim ve cv2 RANSAC): ortak", (ic & m_cv).sum(),
      " yalnız bizde", (ic & ~m_cv).sum(), " yalnız cv2'de", (~ic & m_cv).sum())
h1, w1 = g1.shape
print("kutu köşelerinde en büyük fark: bizim-cv2 RANSAC = %.3f px, bizim-MAGSAC = %.3f px"
      % (kose_farki(H_r, H_cv, w1, h1), kose_farki(H_r, H_mg, w1, h1)))
denetle("bizim - cv2 RANSAC köşe farkı (piksel)", kose_farki(H_r, H_cv, w1, h1), 1.0)
for ad, H_, m_ in [("bizim", H_r, ic), ("cv2 RANSAC", H_cv, m_cv), ("MAGSAC", H_mg, m_mg)]:
    e = np.sqrt(hata_aktarim(H_, x[m_], xp[m_]))
    es = np.sqrt(hata_simetrik(H_, x[m_], xp[m_]))
    print(f"  {ad:10s} iç değerlerde aktarım RMS {np.sqrt((e ** 2).mean()):.3f} px, simetrik RMS {np.sqrt((es ** 2).mean()):.3f} px")
H_tum, _ = dlt_norm(x, xp)
print("RANSAC'sız (bütün eşleşmelerle) DLT ile köşe farkı (bizim RANSAC'a göre) = %.1f px" % kose_farki(H_tum, H_r, w1, h1))
print("H (bizim, h33 = 1) =\n", H_r)
# zor durum: oran testi yok (her noktanın en yakın komşusu), aykırı değer çok
xz, xpz, *_ = sift_eslesme(g1, g2, oran=1.01)
Hz_cv, mz_cv = cv2.findHomography(xz, xpz, cv2.RANSAC, 3.0)
print(f"oran testi yok: eşleşme {len(xz)}; cv2 RANSAC iç değer {int(mz_cv.sum())}, "
      f"köşe farkı (oran testli bizim H'ye göre) {kose_farki(Hz_cv, H_r, w1, h1):.3f} px")
for maks in [2000, 50000]:
    t1 = time.perf_counter()
    Hz_r, icz, yz, az, _ = ransac_H(xz, xpz, esik=3.0, maks=maks, rng=np.random.default_rng(2))
    wz = icz.sum() / len(xz)
    print(f"  bizim, maks {maks}: iç değer {icz.sum()} (w = {wz:.3f}), yineleme {yz}, dejenere atlanan {az}, "
          f"formül N = {math.log(0.001) / math.log(1 - wz ** 4):.0f}, köşe farkı {kose_farki(Hz_r, H_r, w1, h1):.3f} px, "
          f"{time.perf_counter() - t1:.2f} s")

# ================================================================ 6. warpPerspective
baslik("6. warpPerspective ve ters eşleme")
kutu = oku("box.png", cv2.IMREAD_GRAYSCALE).astype(np.float64)
Hw, Ww = g2.shape


def ters_carpit(img, H, w, h):
    """Her hedef piksel x' için kaynak x = H^-1 x'; iki doğrusal örnekleme; dışarısı 0."""
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    q = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)], 1) @ np.linalg.inv(H).T
    xs, ys = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    ax, ay = xs - x0, ys - y0
    hh, ww = img.shape
    def al(yy, xx):
        ok = (xx >= 0) & (xx < ww) & (yy >= 0) & (yy < hh)
        out = np.zeros(xx.shape)
        out[ok] = img[yy[ok], xx[ok]]
        return out
    out = ((1 - ax) * (1 - ay) * al(y0, x0) + ax * (1 - ay) * al(y0, x0 + 1)
           + (1 - ax) * ay * al(y0 + 1, x0) + ax * ay * al(y0 + 1, x0 + 1))
    return out.reshape(h, w)


t1 = time.perf_counter()
bizim = ters_carpit(kutu, H_r, Ww, Hw)
t_np = time.perf_counter() - t1
t1 = time.perf_counter()
cvw = cv2.warpPerspective(kutu, H_r, (Ww, Hw), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
t_cv = time.perf_counter() - t1
ic_maske = cv2.warpPerspective(np.ones_like(kutu), H_r, (Ww, Hw), flags=cv2.INTER_NEAREST) > 0
ic_maske = cv2.erode(ic_maske.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # kenardan 2 piksel uzak
fark = np.abs(bizim - cvw)[ic_maske]
print(f"NumPy ters eşleme ile cv2.warpPerspective (iç bölge, {ic_maske.sum()} piksel): "
      f"ortalama |fark| {fark.mean():.4f}, en büyük {fark.max():.4f} gri düzey")
print(f"süre: NumPy {1000 * t_np:.1f} ms, cv2 {1000 * t_cv:.2f} ms (tek çalıştırma, kaba)")
cv_ters = cv2.warpPerspective(kutu, np.linalg.inv(H_r), (Ww, Hw), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
print("WARP_INVERSE_MAP ile H^-1 verme, H vermeyle aynı mı:", np.array_equal(cv_ters, cvw))
# ileri eşleme: büyütmede delik
S = np.diag([2.5, 2.5, 1.0])
hh, ww = kutu.shape
uu, vv = np.meshgrid(np.arange(ww), np.arange(hh))
hedef = np.rint(uygula(S @ H_r, np.stack([uu.ravel(), vv.ravel()], 1).astype(float))).astype(int)
Wb, Hb = int(Ww * 2.5), int(Hw * 2.5)
dolu = np.zeros((Hb, Wb), bool)
ok = (hedef[:, 0] >= 0) & (hedef[:, 0] < Wb) & (hedef[:, 1] >= 0) & (hedef[:, 1] < Hb)
dolu[hedef[ok, 1], hedef[ok, 0]] = True
bolge = cv2.warpPerspective(np.ones_like(kutu), S @ H_r, (Wb, Hb), flags=cv2.INTER_NEAREST) > 0
bolge = cv2.erode(bolge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
print(f"ileri eşleme (2.5 kat büyütme): bölgedeki {bolge.sum()} pikselden {(bolge & ~dolu).sum()} tanesi boş "
      f"(%{100 * (bolge & ~dolu).sum() / bolge.sum():.1f}); ters eşlemede boş piksel 0")

# ---- şekil: eşleşme ve çarpıtma
img1 = oku("box.png"); img2 = oku("box_in_scene.png")
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
birlesik = np.zeros((max(img1.shape[0], img2.shape[0]), img1.shape[1] + img2.shape[1], 3), np.uint8)
birlesik[:img1.shape[0], :img1.shape[1]] = img1
birlesik[:img2.shape[0], img1.shape[1]:] = img2
ax[0].imshow(cv2.cvtColor(birlesik, cv2.COLOR_BGR2RGB))
for (a, b), m_ in zip(zip(x, xp), ic):
    if not m_:
        ax[0].plot([a[0], b[0] + img1.shape[1]], [a[1], b[1]], color="tab:red", lw=0.5, alpha=0.5)
for (a, b), m_ in zip(zip(x, xp), ic):
    if m_:
        ax[0].plot([a[0], b[0] + img1.shape[1]], [a[1], b[1]], color="tab:green", lw=0.6)
k = uygula(H_r, np.array([[0, 0], [w1, 0], [w1, h1], [0, h1], [0, 0]], float))
ax[0].plot(k[:, 0] + img1.shape[1], k[:, 1], color="tab:blue", lw=2)
ax[0].set_title(f"SIFT eşleşmeleri: yeşil iç değer ({ic.sum()}), kırmızı aykırı ({(~ic).sum()})")
ax[0].axis("off")
kar = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB).astype(float) * 0.5
kar[..., 0] += 0.5 * np.clip(bizim, 0, 255)
ax[1].imshow(kar.astype(np.uint8))
ax[1].set_title("box.png, H ile sahneye ters eşlendi (kırmızı)")
ax[1].axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0012_ransac_kutu.png", dpi=100)
plt.close(fig)
print("yazıldı: 0012_ransac_kutu.png")

# ================================================================ 7. Zemin düzlemi: left01.jpg
baslik("7. Zemin düzlemi: satranç tahtasında pikselden metreye")
fs = cv2.FileStorage(str(VERI / "left_intrinsics.yml"), cv2.FILE_STORAGE_READ)
Kc = fs.getNode("camera_matrix").mat(); dist = fs.getNode("distortion_coefficients").mat()
kare = fs.getNode("square_size").real()
fs.release()
print("left_intrinsics.yml: kare boyu =", kare, "m; bozulma =", dist.ravel())
sol = oku("left01.jpg")
gri = cv2.cvtColor(sol, cv2.COLOR_BGR2GRAY)
bulundu, kos = cv2.findChessboardCorners(gri, (9, 6))
kos = cv2.cornerSubPix(gri, kos, (11, 11), (-1, -1),
                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)).reshape(-1, 2).astype(np.float64)
duz = np.array([[i * kare, j * kare] for j in range(6) for i in range(9)])    # metre, köşe sırası satır satır
print("köşe bulundu:", bulundu, len(kos))
dort = [0, 8, 53, 45]
H4, _ = dlt_norm(kos[dort], duz[dort])                         # piksel -> metre, yalnız 4 köşe
H54, _ = dlt_norm(kos, duz)                                    # bütün 54 köşe
for ad, H_ in [("4 dış köşe", H4), ("54 köşe   ", H54)]:
    e = np.sqrt(hata_aktarim(H_, kos, duz))
    print(f"  {ad}: piksel -> metre hata RMS {1000 * np.sqrt((e ** 2).mean()):.3f} mm, en büyük {1000 * e.max():.3f} mm")
# bozulmayı giderip yeniden
kos_d = cv2.undistortPoints(kos.reshape(-1, 1, 2), Kc, dist, P=Kc).reshape(-1, 2)
H54d, _ = dlt_norm(kos_d, duz)
e = np.sqrt(hata_aktarim(H54d, kos_d, duz))
print(f"  54 köşe, bozulma giderilmiş: RMS {1000 * np.sqrt((e ** 2).mean()):.3f} mm, en büyük {1000 * e.max():.3f} mm")
Hc54, _ = cv2.findHomography(kos_d, duz, 0)
print("  cv2.findHomography ile aynı veri, 54 köşede en büyük fark = %.2e m"
      % np.abs(uygula(Hc54, kos_d) - uygula(H54d, kos_d)).max())
denetle("bizim - cv2 zemin noktası farkı (m)", np.abs(uygula(Hc54, kos_d) - uygula(H54d, kos_d)).max(), 1e-3)
# iki köşe arası uzaklık ölçümü (pikselden metreye)
p_a, p_b = kos_d[0], kos_d[53]
m_ab = uygula(H54d, np.array([p_a, p_b]))
print("  ilk ve son köşe arası: ölçülen %.4f m, gerçek %.4f m" %
      (np.linalg.norm(m_ab[1] - m_ab[0]), math.hypot(8 * kare, 5 * kare)))
# kuşbakışı: metre -> kuşbakışı piksel (1 kare = 40 piksel, kenar payı 3 kare)
olcek, pay = 40 / kare, 3 * kare
M = np.array([[olcek, 0, olcek * pay], [0, olcek, olcek * pay], [0, 0, 1]])
sol_d = cv2.undistort(sol, Kc, dist)
kus = cv2.warpPerspective(sol_d, M @ H54d, (40 * 14, 40 * 11))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].imshow(cv2.cvtColor(sol_d, cv2.COLOR_BGR2RGB))
ax[0].plot(kos_d[dort + [0], 0], kos_d[dort + [0], 1], "-o", color="tab:orange", ms=4)
ax[0].set_title("left01.jpg (bozulma giderildi), 4 dış köşe")
ax[0].axis("off")
ax[1].imshow(cv2.cvtColor(kus, cv2.COLOR_BGR2RGB))
ax[1].set_title("kuşbakışı: 1 kare (25 mm) = 40 piksel")
ax[1].axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0012_kusbakisi.png", dpi=100)
plt.close(fig)
print("yazıldı: 0012_kusbakisi.png")

# ================================================================ 8. Araç hızı
baslik("8. Araç hızı: sentetik trafik kamerası")
Kt = np.array([[1000.0, 0, 640], [0, 1000, 360], [0, 0, 1]])
h_kam, egim = 6.0, 20.0
sf, cf = math.sin(math.radians(egim)), math.cos(math.radians(egim))
Rt = np.array([[1, 0, 0], [0, -sf, -cf], [0, cf, -sf]])     # Ders 0001'deki tavan kamerası kuralı
Ct = np.array([0, 0, h_kam]); tt = -Rt @ Ct
serit = np.array([[-1.75, 10, 0], [1.75, 10, 0], [1.75, 30, 0], [-1.75, 30, 0]])   # şerit işaretleri (m)
px_serit, _ = izdusum(Kt, Rt, tt, serit)
px_tik = px_serit + rng.normal(0, 0.5, px_serit.shape)          # elle tıklama gürültüsü
Hz, _ = dlt_norm(px_tik, serit[:, :2])                           # piksel -> zemin (m)
print("şerit köşeleri (piksel):\n", px_serit)
Hz_gercek = np.linalg.inv(Kt @ np.column_stack([Rt[:, 0], Rt[:, 1], tt]))  # Z = 0 için H = K [r1 r2 t]
Hz_gercek /= Hz_gercek[2, 2]
zg = np.c_[rng.uniform(-2, 2, (200, 1)), rng.uniform(10, 30, (200, 1)), np.zeros((200, 1))]
pg, _ = izdusum(Kt, Rt, tt, zg)
print("gerçek H = (K[r1 r2 t])^-1 ile pikselden zemine fark: %.2e m (gürültüsüz)"
      % np.abs(uygula(Hz_gercek, pg) - zg[:, :2]).max())
eg = np.linalg.norm(uygula(Hz, pg) - zg[:, :2], axis=1)
print("4 tıklamadan (0,5 px gürültü) kestirilen H: şeritte 200 noktada ortalama %.1f cm, en büyük %.1f cm"
      % (100 * eg.mean(), 100 * eg.max()))
hiz = 50 / 3.6                                              # m/s
fps, nk = 25, 26
tz = np.arange(nk) / fps
for ad, yuk in [("tekerlek temas noktası", 0.0), ("tavan noktası (1,5 m)", 1.5)]:
    yol = np.column_stack([np.full(nk, 0.8), 12 + hiz * tz, np.full(nk, yuk)])
    px, _ = izdusum(Kt, Rt, tt, yol)
    px_g = px + rng.normal(0, 0.5, px.shape)                # izleyici gürültüsü 0,5 piksel
    zem = uygula(Hz, px_g)
    v_egim = np.polyfit(tz, zem[:, 1], 1)[0]                # Y(t) doğrusunun eğimi
    print(f"  {ad}: kestirilen hız {3.6 * v_egim:.2f} km/h (gerçek 50.00); "
          f"beklenen oran h/(h - z) = {h_kam / (h_kam - yuk):.4f}, ölçülen oran {v_egim / hiz:.4f}")
    denetle("ölçülen oran - beklenen oran", abs(v_egim / hiz - h_kam / (h_kam - yuk)), 1e-2)
for Y in [10, 20, 30]:
    p0 = izdusum(Kt, Rt, tt, np.array([[0, Y, 0.0]]))[0]
    m1 = uygula(Hz_gercek, p0 + [0, 1])[0] - uygula(Hz_gercek, p0)[0]
    print(f"  Y = {Y} m: 1 piksel dikey kayma zeminde {100 * np.linalg.norm(m1):.2f} cm")

# ================================================================ 9. Panorama ve zincir
baslik("9. Panorama: saf dönme ve homografi zinciri")
bina = oku("building.jpg")
hb, wb = bina.shape[:2]
f_v, Wv, Hv = 520.0, 400, 400
Kv = np.array([[f_v, 0, Wv / 2], [0, f_v, Hv / 2], [0, 0, 1]])
K0 = np.array([[f_v, 0, wb / 2], [0, f_v, hb / 2], [0, 0, 1]])
acilar = [-24, -12, 0, 12, 24]
Rlar = [kamera_dondur(yaw=a) for a in acilar]
gorunum = [cv2.warpPerspective(bina, Kv @ Ri @ np.linalg.inv(K0), (Wv, Hv)) for Ri in Rlar]
Hgercek = lambda i, j: Kv @ Rlar[j] @ Rlar[i].T @ np.linalg.inv(Kv)   # i -> j
Hkom = {}
for i in range(4):
    a, b, *_ = sift_eslesme(cv2.cvtColor(gorunum[i], cv2.COLOR_BGR2GRAY), cv2.cvtColor(gorunum[i + 1], cv2.COLOR_BGR2GRAY))
    H_, m_ = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
    Hkom[(i, i + 1)] = H_
    Rk = np.linalg.inv(Kv) @ H_ @ Kv
    Rk /= np.cbrt(np.linalg.det(Rk))
    aci = math.degrees(math.atan2(Rk[0, 2], Rk[2, 2]))
    print(f"  {i}->{i + 1}: eşleşme {len(a)}, iç değer {int(m_.sum())}, köşe hatası (gerçeğe göre) "
          f"{kose_farki(H_, Hgercek(i, i + 1), Wv, Hv):.3f} px, |R^T R - I| {np.abs(Rk.T @ Rk - np.eye(3)).max():.4f}, yaw {aci:.3f} derece")
# zincir: 0 -> 4
Hz04 = np.eye(3)
for i in range(4):
    Hz04 = Hkom[(i, i + 1)] @ Hz04
    print(f"  zincir 0->{i + 1}: köşe hatası {kose_farki(Hz04, Hgercek(0, i + 1), Wv, Hv):.3f} px")
a, b, *_ = sift_eslesme(cv2.cvtColor(gorunum[0], cv2.COLOR_BGR2GRAY), cv2.cvtColor(gorunum[2], cv2.COLOR_BGR2GRAY))
Hd02, _ = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
print(f"  doğrudan 0->2 kestirimi: köşe hatası {kose_farki(Hd02, Hgercek(0, 2), Wv, Hv):.3f} px; "
      f"zincir 0->1->2: {kose_farki(Hkom[(1, 2)] @ Hkom[(0, 1)], Hgercek(0, 2), Wv, Hv):.3f} px")
# mozaik: her görünümü orta görünüme (2) taşı
Hk2 = {2: np.eye(3), 1: Hkom[(1, 2)], 0: Hkom[(1, 2)] @ Hkom[(0, 1)],
       3: np.linalg.inv(Hkom[(2, 3)]), 4: np.linalg.inv(Hkom[(2, 3)]) @ np.linalg.inv(Hkom[(3, 4)])}
kos_hep = np.vstack([uygula(Hk2[i], np.array([[0, 0], [Wv, 0], [Wv, Hv], [0, Hv]], float)) for i in range(5)])
mn, mx = np.floor(kos_hep.min(0)), np.ceil(kos_hep.max(0))
Tk = np.array([[1, 0, -mn[0]], [0, 1, -mn[1]], [0, 0, 1]])
Wm, Hm = int(mx[0] - mn[0]), int(mx[1] - mn[1])
top = np.zeros((Hm, Wm, 3)); say = np.zeros((Hm, Wm, 1))
for i in range(5):
    g = cv2.warpPerspective(gorunum[i].astype(np.float64), Tk @ Hk2[i], (Wm, Hm))
    m = cv2.warpPerspective((gorunum[i].sum(2) > 0).astype(np.float64), Tk @ Hk2[i], (Wm, Hm))[..., None]
    top += g * m; say += m
mozaik = (top / np.maximum(say, 1)).astype(np.uint8)
print(f"  mozaik boyutu {Wm}x{Hm}")
fig = plt.figure(figsize=(12, 6.2))
for i in range(5):
    a_ = fig.add_subplot(2, 5, i + 1)
    a_.imshow(cv2.cvtColor(gorunum[i], cv2.COLOR_BGR2RGB)); a_.set_title(f"görünüm {i} (yaw {acilar[i]}°)", fontsize=9)
    a_.axis("off")
a_ = fig.add_subplot(2, 1, 2)
a_.imshow(cv2.cvtColor(mozaik, cv2.COLOR_BGR2RGB)); a_.set_title("orta görünüme (2) göre mozaik; kenarlar saf dönme homografisinin yamuk biçimini gösterir")
a_.axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0012_panorama.png", dpi=100)
plt.close(fig)
print("yazıldı: 0012_panorama.png")

# ---- şekil: normalleştirme etkisi
fig, ax = plt.subplots(figsize=(6.4, 4))
for ad, st in [("ham", "o-"), ("norm", "s-"), ("norm+LM", "^-")]:
    ax.loglog(sig_list, graf[ad], st, label={"ham": "ham DLT", "norm": "normalleştirilmiş DLT",
                                             "norm+LM": "normalleştirilmiş + LM"}[ad])
ax.set_xticks(sig_list, ["0,25", "0,5", "1", "2", "4"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("nokta gürültüsü sigma (piksel)")
ax.set_ylabel("ızgarada RMS aktarım hatası (piksel)")
ax.set_title("20 nokta, 1280x720, 100 deneme medyanı")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0012_normallestirme.png", dpi=100)
plt.close(fig)
print("yazıldı: 0012_normallestirme.png")
print(f"\ntoplam süre: {time.perf_counter() - T0:.1f} s")
```

Bu makinedeki gerçek çıktı:

```
=== 1. Elle örnek: dört nokta ve DLT ===
x  = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
x' = H x = [[1.0, 0.0], [1.5, 0.0], [1.5, 1.0], [1.0, 2.0]]
A (8x9) =
 [[ 0.   0.   1.   0.   0.   0.   0.   0.  -1. ]
 [ 0.   0.   0.   0.   0.   1.   0.   0.   0. ]
 [ 1.   0.   1.   0.   0.   0.  -1.5  0.  -1.5]
 [ 0.   0.   0.   1.   0.   1.   0.   0.   0. ]
 [ 1.   1.   1.   0.   0.   0.  -1.5 -1.5 -1.5]
 [ 0.   0.   0.   1.   1.   1.  -1.  -1.  -1. ]
 [ 0.   1.   1.   0.   0.   0.   0.  -1.  -1. ]
 [ 0.   0.   0.   0.   1.   1.   0.  -2.  -2. ]]
A h (gerçek h ile) = [0. 0. 0. 0. 0. 0. 0. 0.]
tekil değerler = [5.133242 2.681104 1.898008 1.288775 1.271611 0.81087  0.399122 0.119695]
V'nin son sütunu (||h|| = 1) = [0.603023 0.       0.301511 0.       0.603023 0.       0.301511 0.       0.301511]
h33'e bölünmüş H =
 [[2. 0. 1.]
 [0. 2. 0.]
 [1. 0. 1.]]
beşinci nokta (0.5, 0.5) -> [1.333333 0.666667]
H (1,1,1) = [3. 2. 2.]  x' x Hx = [0. 0. 0.]
T =
 [[ 2.  0. -1.]
 [ 0.  2. -1.]
 [ 0.  0.  1.]]
T x = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
x' ağırlık merkezi = [1.25 0.75]  uzaklıklar = [0.790569 0.790569 0.353553 1.274755]
T' =
 [[ 1.762563  0.       -2.203204]
 [ 0.        1.762563 -1.321923]
 [ 0.        0.        1.      ]]
T' x' =
 [[-0.440641 -1.321923]
 [ 0.440641 -1.321923]
 [ 0.440641  0.440641]
 [-0.440641  2.203204]]
normalleştirilmiş DLT H =
 [[2. 0. 1.]
 [0. 2. 0.]
 [1. 0. 1.]]
|H_norm - H_gerçek| max = 6.661338147750939e-16
  denetim: |H_dlt - H_gerçek| ve |H_norm - H_gerçek| büyüğü = 3.109e-15  eşik 1e-09  -> GEÇTİ
gürültülü çift (0.5,0.5)->(1.4,0.6): aktarım d^2 = [0.008889]  simetrik = [0.036667]
H^-1 (1.4, 0.6) = [0.666667 0.5     ]
cebirsel artık (h33 = 1 ölçeğinde) = [-0.1  0.1]  w = h3^T x = 1.5

=== 2. Düzlem sahne ve saf dönme ===
düzlem denklemi artığı max |n^T X + d| = 8.881784197001252e-16
bütün noktalar iki kameranın önünde: True
düzlem: max |H x1 - x2| = 6.821210263296962e-13 piksel
işaret ters (R + t n^T/d): max hata = 992.5745056224628 piksel
saf dönme (derinlik 2-50 m): max |K R K^-1 x1 - x2| = 4.547473508864641e-13 piksel
  denetim: düzlem ve saf dönme aktarımının büyüğü (piksel) = 6.821e-13  eşik 1e-09  -> GEÇTİ
düzlemden yükseklik (m) -> aktarım hatası (piksel), öteleme |t| = 1.063 m
  yükseklik 0.00: ortalama    0.000  en büyük    0.000
  yükseklik 0.05: ortalama    1.990  en büyük    4.054
  yükseklik 0.20: ortalama    8.207  en büyük   17.209
  yükseklik 0.50: ortalama   21.896  en büyük   49.006
  yükseklik 1.00: ortalama   49.448  en büyük  127.304
aynı noktalarda t -> t/10 (küçük taban çizgisi), yükseklik 0.5 m:
  ortalama hata = 2.5691738062682714 piksel

=== 3. Normalleştirme, koşul sayısı ve hata türleri ===
ilk deneme, aynı 20 eşleşmede (ölçüm verisi) hatalar:
  yöntem       cebirsel  aktarım RMS  simetrik RMS
  ham          0.190666       1.4172        2.3019
  norm         0.193425       1.3972        2.2649
  norm+LM      0.193526       1.3975        2.2648
  cv2 (0)      0.193006       1.3970        2.2657
300 deneme, 20 nokta, gürültü sigma = 1.0 piksel, 1280x720:
  koşul sayısı s1/s8 (A):  ham medyan 1.942e+06   normalleştirilmiş medyan 4.4
  ham      gerçek H'ye göre ızgara RMS: medyan 0.8911  ortalama 1.0329  en büyük 5.2902 piksel
  norm     gerçek H'ye göre ızgara RMS: medyan 0.7612  ortalama 0.7966  en büyük 1.6696 piksel
  norm+LM  gerçek H'ye göre ızgara RMS: medyan 0.7577  ortalama 0.7994  en büyük 1.6037 piksel
  cv2 (0)  gerçek H'ye göre ızgara RMS: medyan 0.7536  ortalama 0.7927  en büyük 1.7125 piksel
  ham / norm medyan oranı = 1.17
gürültüye göre medyan ızgara RMS (piksel):
  sigma 0.25: ham 0.2068  norm 0.2044  norm+LM 0.2002
  sigma 0.50: ham 0.4252  norm 0.4103  norm+LM 0.4079
  sigma 1.00: ham 0.9458  norm 0.8261  norm+LM 0.8125
  sigma 2.00: ham 2.2729  norm 1.5217  norm+LM 1.4840
  sigma 4.00: ham 8.5106  norm 3.0087  norm+LM 3.0541

=== 4. Dejenere durum: üçü doğrusal dört nokta ===
x = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0]]  x' = [[1.0, 0.0], [1.5, 0.0], [1.6666666666666667, 0.0], [1.0, 2.0]]
tekil değerler = [5.264995 3.288933 2.609518 1.579514 0.92433  0.825568 0.106004 0.      ]
rütbe (eşik 1e-10 * s1) = 7  (iyi durumda 8)
dejenere() testi: True  iyi dörtlü için: False
cv2.findHomography sonucu: [[2.0, -3.0353, 1.0], [-0.0, -4.0706, 0.0], [1.0, -3.0353, 1.0]]
cv2 sonucu 4 noktada max hata = 3.973643014631989e-08  (0.5, 0.5) noktasında gerçek = [1.333333 0.666667]  cv2 = [-27.336934 115.347738]

=== 5. RANSAC + DLT: box.png -> box_in_scene.png ===
SIFT nokta: 604 / 969; oran testi (0.75) sonrası eşleşme: 80
bizim RANSAC: yineleme 8, dejenere atlanan 0, en iyi örnekte iç değer 75, yeniden kestirim sonrası iç değer 75 / 80  (3.2 ms)
iç değer oranı w = 0.938; N = ln(0.001)/ln(1-w^4) = 4.7
cv2 RANSAC iç değer: 75   USAC_MAGSAC iç değer: 75
iç değer kümesi ortaklığı (bizim ve cv2 RANSAC): ortak 75  yalnız bizde 0  yalnız cv2'de 0
kutu köşelerinde en büyük fark: bizim-cv2 RANSAC = 0.048 px, bizim-MAGSAC = 0.192 px
  denetim: bizim - cv2 RANSAC köşe farkı (piksel) = 4.831e-02  eşik 1e+00  -> GEÇTİ
  bizim      iç değerlerde aktarım RMS 0.488 px, simetrik RMS 1.050 px
  cv2 RANSAC iç değerlerde aktarım RMS 0.488 px, simetrik RMS 1.051 px
  MAGSAC     iç değerlerde aktarım RMS 0.489 px, simetrik RMS 1.053 px
RANSAC'sız (bütün eşleşmelerle) DLT ile köşe farkı (bizim RANSAC'a göre) = 496.9 px
H (bizim, h33 = 1) =
 [[  0.442664  -0.162744 118.813221]
 [  0.001158   0.405997 160.888309]
 [ -0.000244  -0.000349   1.      ]]
oran testi yok: eşleşme 604; cv2 RANSAC iç değer 91, köşe farkı (oran testli bizim H'ye göre) 0.214 px
  bizim, maks 2000: iç değer 43 (w = 0.071), yineleme 2000, dejenere atlanan 190, formül N = 268909, köşe farkı 52.078 px, 0.62 s
  bizim, maks 50000: iç değer 91 (w = 0.151), yineleme 13404, dejenere atlanan 1230, formül N = 13403, köşe farkı 0.261 px, 3.24 s

=== 6. warpPerspective ve ters eşleme ===
NumPy ters eşleme ile cv2.warpPerspective (iç bölge, 19387 piksel): ortalama |fark| 0.1958, en büyük 3.4338 gri düzey
süre: NumPy 18.8 ms, cv2 30.13 ms (tek çalıştırma, kaba)
WARP_INVERSE_MAP ile H^-1 verme, H vermeyle aynı mı: True
ileri eşleme (2.5 kat büyütme): bölgedeki 127716 pikselden 56493 tanesi boş (%44.2); ters eşlemede boş piksel 0
yazıldı: 0012_ransac_kutu.png

=== 7. Zemin düzlemi: satranç tahtasında pikselden metreye ===
left_intrinsics.yml: kare boyu = 0.02500000037252903 m; bozulma = [-0.266373 -0.038589  0.001783 -0.000281  0.238392]
köşe bulundu: True 54
  4 dış köşe: piksel -> metre hata RMS 1.325 mm, en büyük 2.280 mm
  54 köşe   : piksel -> metre hata RMS 0.631 mm, en büyük 1.824 mm
  54 köşe, bozulma giderilmiş: RMS 0.136 mm, en büyük 0.271 mm
  cv2.findHomography ile aynı veri, 54 köşede en büyük fark = 1.40e-05 m
  denetim: bizim - cv2 zemin noktası farkı (m) = 1.405e-05  eşik 1e-03  -> GEÇTİ
  ilk ve son köşe arası: ölçülen 0.2357 m, gerçek 0.2358 m
yazıldı: 0012_kusbakisi.png

=== 8. Araç hızı: sentetik trafik kamerası ===
şerit köşeleri (piksel):
 [[487.148851 553.723921]
 [792.851149 553.723921]
 [697.864822 207.155906]
 [582.135178 207.155906]]
gerçek H = (K[r1 r2 t])^-1 ile pikselden zemine fark: 1.42e-14 m (gürültüsüz)
4 tıklamadan (0,5 px gürültü) kestirilen H: şeritte 200 noktada ortalama 2.7 cm, en büyük 4.5 cm
  tekerlek temas noktası: kestirilen hız 49.94 km/h (gerçek 50.00); beklenen oran h/(h - z) = 1.0000, ölçülen oran 0.9987
  denetim: ölçülen oran - beklenen oran = 1.290e-03  eşik 1e-02  -> GEÇTİ
  tavan noktası (1,5 m): kestirilen hız 66.75 km/h (gerçek 50.00); beklenen oran h/(h - z) = 1.3333, ölçülen oran 1.3350
  denetim: ölçülen oran - beklenen oran = 1.640e-03  eşik 1e-02  -> GEÇTİ
  Y = 10 m: 1 piksel dikey kayma zeminde 2.18 cm
  Y = 20 m: 1 piksel dikey kayma zeminde 7.22 cm
  Y = 30 m: 1 piksel dikey kayma zeminde 15.17 cm

=== 9. Panorama: saf dönme ve homografi zinciri ===
  0->1: eşleşme 476, iç değer 443, köşe hatası (gerçeğe göre) 0.099 px, |R^T R - I| 0.0002, yaw 12.001 derece
  1->2: eşleşme 380, iç değer 347, köşe hatası (gerçeğe göre) 0.110 px, |R^T R - I| 0.0004, yaw 12.001 derece
  2->3: eşleşme 450, iç değer 386, köşe hatası (gerçeğe göre) 0.194 px, |R^T R - I| 0.0007, yaw 11.999 derece
  3->4: eşleşme 749, iç değer 698, köşe hatası (gerçeğe göre) 0.214 px, |R^T R - I| 0.0005, yaw 12.004 derece
  zincir 0->1: köşe hatası 0.099 px
  zincir 0->2: köşe hatası 0.249 px
  zincir 0->3: köşe hatası 1.369 px
  zincir 0->4: köşe hatası 1.510 px
  doğrudan 0->2 kestirimi: köşe hatası 0.510 px; zincir 0->1->2: 0.249 px
  mozaik boyutu 1042x530
yazıldı: 0012_panorama.png
yazıldı: 0012_normallestirme.png

toplam süre: 8.9 s
```

**Bölüm bölüm okuma.**

- **1. bölüm:** elle örneğin bütün ara sonuçları. `+ 0.0` ve `np.round` yalnız "-0." yazımını temizler. Çapraz çarpım biçimi (1, 1) çiftinde sıfır verdi. Ham ve normalleştirilmiş DLT gerçek *H*'yi 3,1×10⁻¹⁵ farkla buldu; eşik 10⁻⁹: GEÇTİ.
- **2. bölüm:** düzlem *n* = (0; −0,6; −0,8), *d* = 5 (düzlem kameradan 5 m uzakta). Düzlemde *H* = *K*(*R* − *tn*ᵀ/*d*)*K*⁻¹ hatası 6,8×10⁻¹³ piksel, saf dönmede 4,5×10⁻¹³; eşik 10⁻⁹: GEÇTİ. İşaret ters çevrilince hata 992,6 piksel. Düzleme yükseklik tablosu 13. bölümdedir. Noktayı düzlemden uzaklaştırırken +*n* yönü kullanılır: *n*ᵀ0 + *d* = *d* > 0, yani *n* düzlemden kameraya bakar.
- **3. bölüm:** 300 denemede 20 rastgele nokta ve *σ* = 1 piksel gürültü. Başarı ölçütü ölçüm noktaları değil, 9×6 ızgaradaki gerçek *H* ile farktır: kestirimin yeni noktalara genellemesi. Koşul sayısı 1,94×10⁶ → 4,4. LM ve `cv2.findHomography(…, 0)` normalleştirilmiş DLT'yi az farkla geçti; *σ* = 4'te LM'nin medyanı (3,0541) DLT'den (3,0087) biraz kötü çıktı: ölçüm verisinde simetrik hatayı en küçüklemek gerçek *H*'ye her zaman daha yakın olmak demek değildir.
- **4. bölüm:** dejenere dörtlüde son tekil değer 0, rütbe 7. `dejenere()` bu dörtlüyü yakaladı, birim kareyi geçirdi. OpenCV'nin sonucu *H* + *βG* ailesinden bir üyedir (9. bölüm).
- **5. bölüm:** 80 eşleşme, 75 iç değer; bizim ve OpenCV kümeleri aynı. İç değerlerde tek yönlü RMS 0,488, simetrik RMS 1,050 piksel: kutu sahnede küçüldüğü için (≈ 0,43 ölçek) geri yönde aynı gürültü yaklaşık iki kat büyür. Oran testi yokken yineleme sınırının etkisi 8. bölümde.
- **6. bölüm:** kendi ters eşlememiz ile OpenCV farkı ortalama 0,196 gri düzey. Süre satırı tek çalıştırmadır; ısınma ve tekrar yoktur, yalnız büyüklük fikri verir. İleri eşlemede %44,2 boş piksel.
- **7. bölüm:** `left01.jpg`; `findChessboardCorners` ve `cornerSubPix` ile 54 köşe (ayrıntı Konu 5). Köşe sırası satır satırdır; `duz` dizisi aynı sırada metre konumlarını tutar. Bozulma giderme `undistortPoints(…, P=K)` ile piksel koordinatında kalır.
- **8. bölüm:** *R*, Ders 4.1, Konu 1'deki tavan kamerası kuralıyla kurulur (satırlar: kamera *x*, *y*, *z* eksenleri). Gerçek `H_gz = (K[r_1r_2t])^(−1)` gürültüsüz pikselde 1,4×10⁻¹⁴ m hata verdi: ZH (2) doğrulandı. Hız `np.polyfit` ile *Y*(*t*) doğrusunun eğimidir.
- **9. bölüm:** `building.jpg` görünüm 2'nin "uzak sahnesi" sayılır; her görünüm *K*ᵥ*R*ᵢ*K*₀⁻¹ ile üretilir, böylece gerçek `H_(i→j) = K_v R_j R_i^T K_v^(−1)` bilinir. Komşu çiftlerde OpenCV RANSAC (eşik 2 piksel). *K*ᵥ⁻¹*HK*ᵥ, determinantın küp köküne bölününce dönme matrisine çok yakın çıktı.

![box.png ile box_in_scene.png arasında SIFT eşleşmeleri, iç ve aykırı değerler; sağda kutunun homografiyle sahneye bindirilmesi](gorsel/k4-sek-05.png)

*Şekil 5. Kodun 5. ve 6. bölümü. Solda: oran testli 80 SIFT eşleşmesi; yeşil 75 iç değer, kırmızı 5 aykırı değer; mavi dörtgen kutu köşelerinin H ile sahnedeki yeri. Sağda: box.png'nin H ile ters eşlenip sahneye kırmızı kanalda bindirilmesi.*

![Gürültüye göre ham, normalleştirilmiş ve iyileştirilmiş DLT hatası, log-log grafik](gorsel/k4-sek-06.png)

*Şekil 6. Kodun 3. bölümü. 20 nokta, 1280×720 görüntü; her gürültü düzeyinde 100 denemenin medyanı. Ham DLT (mavi) gürültü büyüdükçe normalleştirilmiş DLT'den hızla ayrışır; σ = 4 pikselde hata 2,8 kat büyüktür. LM iyileştirmesi küçük bir kazanç getirir.*

![left01.jpg satranç tahtası ve homografiyle elde edilen kuşbakışı görüntü](gorsel/k4-sek-07.png)

*Şekil 7. Kodun 7. bölümü. Solda: bozulması giderilmiş left01.jpg ve H için kullanılabilecek 4 dış köşe. Sağda: 54 köşeden kestirilen H ve M ölçeğiyle (1 kare = 25 mm = 40 piksel) kuşbakışı. Tahta düzlemi kare ızgaraya döndü; tahtanın dışındaki nesneler (kişi, masa) düzlemde olmadığı için çarpık görünür.*

![Saf dönmeyle üretilmiş beş görünüm ve orta görünüme göre mozaik](gorsel/k4-sek-08.png)

*Şekil 8. Kodun 9. bölümü. Üstte: building.jpg'den saf dönmeyle (−24° … 24°, 12° adım) üretilen beş görünüm. Altta: komşu homografilerin zinciriyle orta görünüme (2) taşınan mozaik. Kenar görünümleri yamuk biçim alır; bu, saf dönme homografisinin tipik biçimidir (SZ Şekil 9.4).*

**`cv2.findHomography` kullanım notları** (OCV, calib3d). İmza: `findHomography(srcPoints, dstPoints, method, ransacReprojThreshold)`. Dönüş `(H, maske)`; maske (*N*, 1) `uint8`, iç değerde 1. *H* kaynaktan hedefe gider: `x_dst ∼ Hx_src`. `method=0`: bütün noktalarla en küçük kareler; `cv2.RANSAC`, `cv2.LMEDS`, `cv2.RHO`, `cv2.USAC_MAGSAC` sağlam yöntemlerdir. Dönen *H* *h*₃₃ = 1 ölçeğindedir. Dejenere veride uyarı vermeden yanlış bir matris dönebilir (4. bölüm); bazı durumlarda `None` döner, kodda bunu denetle.

### Sık yapılan hatalar

**Hata 1: H'nin yönünü karıştırmak.** Belirti: kutu sahnede ters yamuk çizilir ya da kuşbakışı boş çıkar. Neden: `findHomography(src, dst)` src'den dst'ye gider; `warpPerspective(img, H)` da img'yi src kabul eder. Pikselden metreye matris, metreden piksele matrisin tersidir. Düzeltme: değişken adına yönü yaz (`H_goruntu_zemin`); bilinen bir noktayla denetle.

**Hata 2: normalleştirmeden piksel koordinatıyla DLT.** Belirti: aynı veride sonuç koordinat sistemine göre değişir; büyük gürültüde hata birkaç kat büyür. Neden: koşul sayısı ∼ 10⁶. Düzeltme: *T*, *T*′ ile normalleştir; *H* = *T*′⁻¹*ĤT*. Kod: *σ* = 4'te 8,51'e karşı 3,01 piksel.

**Hata 3: düzlemde olmayan noktayı zemin homografisiyle ölçmek.** Belirti: araç hızı ya da kişi konumu sistematik olarak büyük/uzak çıkar. Neden: homografi her pikselin zeminde olduğunu varsayar; *z* yüksekliğindeki nokta *h*/(*h* − *z*) kat uzağa düşer. Düzeltme: zemine değen noktayı (tekerlek, sınırlayıcı kutunun alt ortası) kullan. Kod: tavan noktası 50 km/h yerine 66,75 km/h verdi.

**Hata 4: dejenere ya da kümelenmiş referans noktaları.** Belirti: referans noktalarında hata sıfır, başka yerde onlarca piksel. Neden: üç doğrusal noktada çözüm ailesi tek değildir; kümelenmiş noktalarda uzak bölgede dışa kestirim yapılır. Düzeltme: referans noktalarını görüntüye yay; üçlülerin doğrusallığını denetle; 4'ten çok nokta kullan. Kod: OpenCV dört noktada 4×10⁻⁸ hata, (0,5; 0,5)'te (−27; 115).

**Hata 5: RANSAC yineleme sınırını düşük tutmak.** Belirti: aynı veride bazen doğru, bazen saçma *H*. Neden: düşük *w*'de gereken *N* binlercedir; sınır erken keser. Kod: *w* = 0,151, gereken 13 403; sınır 2000 iken köşe hatası 52 piksel. Düzeltme: oran testiyle *w*'yi artır ya da sınırı *N* formülüne göre seç.

**Hata 6: lens bozulmasını gidermeden homografi kestirmek.** Belirti: kuşbakışında düz çizgiler kenarlarda eğilir; hata görüntü kenarında büyür. Neden: bozulmuş görüntüde doğrular eğridir; homografi bunu modelleyemez. Düzeltme: önce `undistortPoints` ya da `undistort` (Ders 4.1, Konu 2). Kod: 0,631 mm → 0,136 mm.

**Hata 7: dsize'ı (satır, sütun) sırasıyla vermek.** Belirti: çıktı döndürülmüş boyutta ve kırpılmış çıkar. Neden: `warpPerspective` `(genişlik, yükseklik)` ister; NumPy `shape` `(yükseklik, genişlik)` verir. Düzeltme: `(img.shape[1], img.shape[0])`.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir homografi kaç serbestlik taşır ve en az kaç nokta çifti gerekir?

a) 9 serbestlik, 5 çift

b) 6 serbestlik, 3 çift

c) 8 serbestlik, 4 çift

d) 8 serbestlik, 8 çift

**Soru 2.** Hangi durumda iki görüntü arasında tek bir homografi *yoktur*?

a) Kamera yerinde döner, sahne 3B'dir

b) Kamera yer değiştirir, sahne farklı derinlikte nesneler içerir

c) Kamera yer değiştirir, bütün noktalar bir duvar üstündedir

d) Kamera yer değiştirmeden yakınlaştırır (zoom), sahne 3B'dir

**Soru 3.** ‖*h*‖ = 1 altında ‖*Ah*‖'yi en küçük yapan *h* hangisidir?

a) *U*'nun son sütunu

b) *V*'nin ilk sütunu

c) *A*ᵀ*A*'nın en büyük özdeğerinin özvektörü

d) *V*'nin en küçük tekil değere karşılık gelen sütunu

**Soru 4.** Normalleştirilmiş noktalarla *Ĥ* bulundu (**x̂** = *T***x**, **x̂**′ = *T*′**x**′). Piksel koordinatındaki *H* nedir?

a) *T*′⁻¹*ĤT*

b) *T*′*ĤT*⁻¹

c) *T*⁻¹*ĤT*′

d) *Ĥ*; normalleştirme sonucu değiştirmez

**Soru 5.** Kamera 8 m yükseklikte. Zemin homografisiyle bir aracın 2 m yükseklikteki noktası izlenince hız 60 km/h çıktı. Gerçek hız kaçtır?

a) 80 km/h

b) 60 km/h

c) 45 km/h

d) 75 km/h

### Kendin yap

1. **Saf dönme homografisi.** *K* = diag(500, 500, 1) (ana nokta orijinde), kamera *y* ekseni etrafında *θ* = 10° döner: `R = R_y (10°)`, koddaki `kamera_dondur(yaw=10)`. Görüntü 1'in (0, 0) pikseli görüntü 2'de nereye düşer? (500, 0) pikseli nereye düşer? **Cevap:**  *H* = *KRK*⁻¹. 1) (0, 0): *K*⁻¹(0, 0, 1) = (0, 0, 1); `R_y (0, 0, 1) = (sin θ, 0, cos θ)`; *K* ile (500 sin *θ*, 0, cos *θ*); böl: *u* = 500 tan 10° = 500·0,176327 = 88,16. 2) (500, 0): *K*⁻¹ → (1, 0, 1); `R_y → (cos θ + sin θ, 0, − sin θ + cos θ) = (1,158456; 0; 0,811160)`; *u* = 500·1,158456/0,811160 = 714,07. Doğrusal değil: ilk piksel 88,16, ikincisi 214,07 kaydı. Saf dönme homografisinde kayma kenara doğru büyür; Şekil 8'deki yamuk biçim bundandır. Kodun `uygula` işleviyle doğrula.
2. **Hartley dönüşümünü elle kur.** Noktalar (0, 0), (4, 0), (4, 3), (0, 3). *T*'yi yaz ve dönüştürülmüş noktaların ortalama uzaklığının √2 olduğunu göster. **Cevap:**  Ağırlık merkezi (2; 1,5). Her köşenin uzaklığı √(4 + 2,25) = 2,5; *d̄* = 2,5. *s* = √2/2,5 = 0,565685. *T* = `[[0,565685, 0, −1,131371], [0, 0,565685, −0,848528], [0, 0, 1]]`. Dönüşmüş noktalar (±1,131371; ± 0,848528). Uzaklık √(1,28 + 0,72) = √2. `hartley_T` ile doğrula.
3. **Zemin homografisinde çözünürlük.** Kamera *h* = 4 m'de, *f* = 1200 piksel. Optik eksene yakın bir pikselde, *Y* = 15 m uzaklıktaki zeminde bir pikselin kapladığı uzunluk yaklaşık kaç cm'dir? 25 FPS'de ardışık iki karede 0,5 piksel konum gürültüsü hız ölçümüne yaklaşık ne kadar belirsizlik ekler? **Cevap:**  Δ*Y* ≈ (*h*² + *Y*²)/(*fh*) = (16 + 225)/(1200·4) = 241/4800 = 0,0502 m ≈ 5,0 cm/piksel. 0,5 piksel gürültü ≈ 2,5 cm konum hatası. İki kare arası hız = Δ*Y*/0,04 s; iki bağımsız hatanın farkının standart sapması √2·2,5 = 3,55 cm; hız belirsizliği 3,55/0,04 = 88,7 cm/s ≈ 3,2 km/h. Bu yüzden kod hızı tek kare farkından değil, 26 karelik doğru uydurmadan hesaplar.

**Yazı fikri.** Başlık: "Bir IP kamerayla araç hızı ölçmek: dört nokta ve bir homografi". Üç şekil: (1) homografinin iki geçerli durumu (Şekil 1), (2) tavan noktasının yanıltması (Şekil 4), (3) satranç tahtasından kuşbakışı (Şekil 7).

## Konu 5: Kamera kalibrasyonu: Zhang yöntemi

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0001](0001-delikli-kamera-ic-ve-dis-parametreler.html)): *P* = *K*[*R*| *t*] izdüşüm matrisinde *K* kaç serbestliklidir, *R* kaç, *t* kaç? Dönme neden 9 elemanla değil 3 sayıyla yazılır?

**Soru 2.** Soru 2 ([Ders 0012](0012-homografi-dlt-ve-duzlem-esleme.html)): Homografi kaç serbestliklidir? DLT *A***h** = 0 sistemini nasıl çözer?

**Soru 3.** Soru 3 ([Ders 0002](0002-lens-bozulmasi-modelleri.html)): Bozulma hangi koordinatta tanımlıdır? OpenCV'nin 5 katsayısının sırası nedir?

### Neden gerekli

Kamera kalibrasyonu (camera calibration), *K* ve bozulma katsayılarını ölçmektir. Pikselden metreye her hesap bunlara dayanır: kuşbakışı dönüşüm (Ders 0012), stereo derinlik (Ders 0018), poz kestirimi ve demet ayarı (Ders 0022).

- **Üretici değeri yetmez.** Veri sayfasındaki odak uzaklığı milimetredir; piksel boyu, sensör kırpması ve lens toleransı bilinmez. Bu dersin örnek kamerasında kalibrasyon *f*ₓ = 533,09 piksel verir; standart sapma 0,41 piksel (kod bölüm 8 çıktısı).
- **Zhang yöntemi ucuzdur.** Gereken tek şey düz bir yüzeye yapıştırılmış basılı desendir. Kamera ya da desen elde serbestçe oynatılır; hareketin bilinmesi gerekmez (ZH §1). OpenCV'nin `calibrateCamera` fonksiyonu bu yöntemin üzerine kuruludur.
- **Hatalı kalibrasyon sessizdir.** RMS hatası küçük görünür ama ölçüm yanlış olabilir. Bu derste OpenCV örnek verisinin kendi kalibrasyon dosyası (`left_intrinsics.yml`) 0,39 piksel RMS verir. Aynı ayarlarla yalnız `cornerSubPix` penceresini `(11, 11)`'den `(5, 5)`'e küçültmek RMS'i 0,409'dan 0,196 piksele, *f*ₓ'i 536,5'ten 533,1'e indirir (kod bölüm 8; alıştırma 3). OpenCV'nin yml dosyası da 0,39 px verir ve aynı belirtiyi taşır (Hata 1).
- **IP kamerada koşullar değişir.** Otomatik odak ve zoom *K*'yı değiştirir. Odak %1 kayınca yeniden projeksiyon hatası neredeyse aynı kalır (0,195 → 0,209 px), ama ölçülen uzaklık %1 yanlış olur (kod bölüm 9).

Bu derste kamera karesi yerine OpenCV örnek görüntüsü kullanılır: `asama-4/veri/opencv/left01..14.jpg` (13 görüntü; `left10` yok). Satranç tahtası 9×6 iç köşelidir. Kare boyu görüntüden bilinemez; birim kare kullanılır (ölçek keyfi). `left_intrinsics.yml` dosyası kare boyunu 0,025 m yazar; bilinen uzunluk testinde bu değeri yalnız milimetreye çevirmek için kullanırız. Yöntemin kendisi önce bilinen gerçek değerli sentetik veride doğrulanır.

### Sezgi

Kalibrasyon hedefi düzdür. Dünya koordinatını hedefin üzerine koyarız: hedef *Z* = 0 düzlemidir. Düzlemdeki bir nokta (*X*, *Y*, 0) olduğu için *R*'nin üçüncü sütunu *r*₃ izdüşümden düşer. Geriye 3×3 bir matris kalır: homografi (homography). Her görüntü bir homografi verir. Homografi 8 sayı taşır. Bunların 6'sı o görüntünün pozudur (3 dönme, 3 öteleme). Kalan 2 sayı, bütün görüntülerde ortak olan *K* hakkında bilgi verir.

![Düzlem hedef, kamera merkezi ve görüntü düzlemi arasındaki homografi](gorsel/k5-sek-01.png)

*Şekil 1. Hedef düzlemindeki *M* = (*X*, *Y*, 0) noktası kamera merkezine giden ışın üzerinde görüntü düzlemini *m*'de keser. *Z* = 0 olduğu için *R*'nin *r*₃ sütunu çarpımdan düşer; *M*'den *m*'ye giden dönüşüm 3×3 bir homografidir: *H* = *K*[*r*₁ *r*₂ *t*].*

*r*₁ ve *r*₂ bir dönme matrisinin sütunlarıdır: birbirine diktir ve boyları 1'dir. Homografiden *r*₁ ∝ *K*⁻¹*h*₁ ve *r*₂ ∝ *K*⁻¹*h*₂ çıkar. Diklik ve eşit boy, *K* üzerinde iki denklem verir. *K* 5 bilinmeyenlidir; üç farklı yönde görüntü 2·3 = 6 denklem verir. Bu, kapalı çözüm için yeter. Kapalı çözüm cebirsel bir hatayı küçültür; fiziksel anlamı yoktur. Bu yüzden son adım, piksel cinsinden yeniden projeksiyon hatasını Levenberg-Marquardt ile küçültmektir.

![Zhang kalibrasyon zincirinin adımları](gorsel/k5-sek-02.png)

*Şekil 2. Zhang zinciri (ZH §3.4). Beyaz kutular ön işlem (köşe, homografi) ve doğrusal bozulma kestirimidir. Mavi kutular *K*, *R*, *t* için kapalı (doğrusal) çözümdür; bozulmayı yok sayar. Yeşil kutu doğrusal olmayan iyileştirmedir; kapalı çözüm yalnız başlangıç değeri verir.*

### Matematik: adım adım

Gösterim. `K = [[f_x, s, c_x], [0, f_y, c_y], [0, 0, 1]]` (Ders 0001). Zhang aynı matrisi *A* diye yazar: *α* = *f*ₓ, `β = f_y`, *γ* = *s*, *u*₀ = *c*ₓ, `v_0 = c_y`. *R*'nin *i*. sütunu *r*ᵢ; *H*'nin *i*. sütunu *h*ᵢ = (*h*ᵢ₁, *h*ᵢ₂, *h*ᵢ₃)ᵀ. Homojen nokta *m̃* = (*u*, *v*, 1)ᵀ. Üç farklı ölçek çarpanı geçer; karışmasın diye ayrı harf kullanırız: homografinin ölçeği *μ*, *B*'nin ölçeği *ν*, Levenberg-Marquardt sönümü *λ* (Zhang ilk ikisine de *λ* der).

#### 1. Kalibrasyon hedefleri

Hedef (calibration target), konumları bilinen noktaları taşıyan düz bir levhadır. Üç yaygın tür vardır (SZ §6.3.1; OCV calib3d):

- **Satranç tahtası (chessboard).** Nokta, iki siyah karenin değdiği iç köşedir. Köşe, her yöne kenar taşıdığı için alt piksel doğrulukla bulunur (bölüm 2). Eksik: tahtanın tamamı görünmelidir. `findChessboardCorners` köşelerin sırasını ızgara yapısından çıkarır; bir köşe örtülürse tahta hiç bulunmaz.
- **ChArUco.** Satranç tahtasının beyaz karelerine ArUco işaretçileri (marker) basılmıştır. Her işaretçinin kimliği (ID) vardır; her köşe hangi köşe olduğunu bilir. Tahtanın bir kısmı görünse de kullanılır. Bu, görüntü kenarlarını kapsamayı kolaylaştırır: tahtayı kısmen kadraj dışına taşırabilirsin.
- **Nokta ızgarası (circle grid).** Siyah daireler. Merkez, bölgenin ağırlık merkezinden bulunur; gürültüye dayanıklıdır. Eksik: perspektifte dairenin görüntüsü elipstir ve elipsin merkezi, daire merkezinin izdüşümü değildir. Sapma eğim arttıkça büyür. OpenCV 5.1 belgesi bunu açıkça yazar (`findCirclesGrid` notu).

Kod bölüm 7 üçünü bilinen köşeli sentetik görüntüde dener. Satranç: `cornerSubPix` sonrası ortalama hata 0,023 px. ChArUco: tahtanın sağ yarısı örtülünce satranç bulunamaz; ChArUco 54 köşeden 34'ünü kimliğiyle verir (ortalama 0,072 px). Nokta ızgarası: düzlem paralelken 0,019 px, 45° eğikken 0,131 px; sapma eğimle 7 kat büyür.

#### 2. Alt piksel köşe: `cornerSubPix`

`findChessboardCorners` köşeyi yaklaşık bulur (sentetik veride ortalama 0,056 px hata). `cornerSubPix` onu iyileştirir. Formül tek bir gözleme dayanır (OCV `cornerSubPix` belgesi).

![Türetme kartı: 2. Alt piksel köşe: cornerSubPix](gorsel/k5-tur-01.png)

*Türetme kartı: Alt piksel köşe: cornerSubPix (adımlar numaralı).*

**Pencere boyu.** `winSize=(w, w)` yarı boydur; arama penceresi (2*w* + 1)×(2*w* + 1) pikseldir (OCV belgesi). Pencere komşu bir köşeye ulaşırsa adım 1'deki gözlem bozulur: iki köşenin kenarları karışır. Koşul: 2*w* + 1 görüntüdeki en küçük kare kenarından belirgin biçimde küçük olmalıdır. Örnek veride en küçük kare 21,8 pikseldir. Yaygın kullanılan `winSize=(11, 11)` 23 piksellik pencere demektir; köşeler 6,6 piksele kadar kayar. `(5, 5)` ile kayma en çok 1,2 pikseldir ve RMS 0,409'dan 0,196'ya iner (kod bölüm 8).

> **Sonuç: alt piksel köşe.** **c** = (Σ *w*ᵢ**g**ᵢ**g**ᵢᵀ)⁻¹ Σ *w*ᵢ**g**ᵢ**g**ᵢᵀ**q**ᵢ. Dayanağı: köşeden geçen kenarda gradyan **q** − **c**'ye diktir. Pencere 2*w* + 1 en küçük kareden küçük seçilir.

#### 3. Düzlem hedef için *H* = *K*[*r*₁ *r*₂ *t*]

![Türetme kartı: 3. Düzlem hedef için H = K[r₁ r₂ t]](gorsel/k5-tur-02.png)

*Türetme kartı: Düzlem hedef için H = K[r₁ r₂ t] (adımlar numaralı).*

Her görüntünün *H*'si nokta çiftlerinden DLT ile bulunur (Ders 0012). Zhang DLT sonucunu ayrıca en büyük olabilirlikle iyileştirir (ZH Ek A). Kodumuz yalnız normalleştirilmiş DLT kullanır; nasıl olsa son adımda bütün parametreler birlikte iyileştirilir. Gürültüsüz veride DLT homografisi gerçek *H*'ye 2,75×10⁻¹⁶ bağıl farkla eşittir (kod bölüm 2).

#### 4. *r*₁, *r*₂ ortonormalliğinden iki kısıt

![Türetme kartı: 4. r₁, r₂ ortonormalliğinden iki kısıt](gorsel/k5-tur-03.png)

*Türetme kartı: r₁, r₂ ortonormalliğinden iki kısıt (adımlar numaralı).*

**Neden yalnız iki?** Serbestlik sayımı: *H* 8 serbestlik taşır. Bunların 6'sı o görüntünün dış parametreleridir (3 dönme, 3 öteleme). İç parametreler için 8 − 6 = 2 bilgi kalır (ZH §2.3). Geometrik yorum (ZH §2.4): *K*⁻ᵀ*K*⁻¹, mutlak koniğin görüntüsüdür (image of the absolute conic). Hedef düzlemi sonsuzdaki düzlemi bir doğruda keser; bu doğru mutlak koniği iki karmaşık "dairesel noktada" keser. Onların görüntüsü *h*₁ ± *i* *h*₂'dir. (*h*₁ ± *ih*₂)ᵀ*K*⁻ᵀ*K*⁻¹(*h*₁ ± *ih*₂) = 0 denkleminin gerçel kısmı (4)'ü, sanal kısmı (3)'ü verir.

> **Sonuç: iki kısıt.** *h*₁ᵀ*Bh*₂ = 0 ve *h*₁ᵀ*Bh*₁ − *h*₂ᵀ*Bh*₂ = 0, *B* = *K*⁻ᵀ*K*⁻¹. Kaynak: *r*₁ ⊥ *r*₂ ve ‖*r*₁‖ = ‖*r*₂‖. Ölçek *μ* sadeleşir.

#### 5. *B* = *K*⁻ᵀ*K*⁻¹ ve görüntü başına iki doğrusal denklem

![Türetme kartı: 5. B = K⁻ᵀK⁻¹ ve görüntü başına iki doğrusal denklem](gorsel/k5-tur-04.png)

*Türetme kartı: B = K⁻ᵀK⁻¹ ve görüntü başına iki doğrusal denklem (adımlar numaralı, sonuç kutusu en altta).*

#### 6. *V***b** = 0'ın çözümü ve normalleştirme

![Türetme kartı: 6. Vb = 0'ın çözümü ve normalleştirme](gorsel/k5-tur-05.png)

*Türetme kartı: Vb = 0'ın çözümü ve normalleştirme (adımlar numaralı).*

Kod bölüm 3: gürültüsüz veride kapalı çözüm *K*'yı 1,25×10⁻¹⁵ bağıl hatayla verir. *V*'nin koşul sayısı (*σ*₁/*σ*₅) ham pikselde 2580, normalleştirilmiş koordinatta 7,9'dur. Çift duyarlıkta 2580 zararsızdır: *σ* = 0,5 px gürültüde iki sonuç *f*ₓ'te 0,05 px ayrışır (823,69 ve 823,74). Normalleştirme burada bir güvenlik önlemidir; çok sayıda görüntüde ve tek duyarlıkta önem kazanır.

#### 7. *B*'den *K*'nın kapalı çözümü

SVD **b**'yi ölçeğe kadar verir: tahmin edilen *B* = *ν* *K*⁻ᵀ*K*⁻¹, *ν* bilinmez. *B* pozitif tanımlı olmalıdır; *B*₁₁ < 0 çıkarsa **b**'nin işareti çevrilir (*ν* > 0 olsun). Formüller ZH Ek B'dedir. Türetelim; bölüm 5'teki elemanları *ν* ile çarparak kullanırız.

![Türetme kartı: 7. B'den K'nın kapalı çözümü](gorsel/k5-tur-06.png)

*Türetme kartı: B'den K'nın kapalı çözümü (adımlar numaralı, sonuç kutusu en altta).*

Not: ZH Ek B'nin metninde *B* = *λA*⁻ᵀ*A* yazar. Denklem (5) ve bu türetme *A*⁻ᵀ*A*⁻¹ ile tutarlıdır; Ek B'deki ifade bir dizgi hatasıdır.

#### 8. Her görüntü için *R*, *t* ve en yakın dönme matrisi

![Türetme kartı: 8. Her görüntü için R, t ve en yakın dönme matrisi](gorsel/k5-tur-07.png)

*Türetme kartı: Her görüntü için R, t ve en yakın dönme matrisi (adımlar numaralı).*

**En yakın dönme matrisi (ZH Ek C).** Problem: `min_R‖R − Q‖_F^2`, *R*ᵀ*R* = *I*.

![Türetme kartı: 8. Her görüntü için R, t ve en yakın dönme matrisi](gorsel/k5-tur-08.png)

*Türetme kartı: Her görüntü için R, t ve en yakın dönme matrisi (adımlar numaralı).*

Kod bölüm 3 çıktısı: izdüşümden sonra `‖R^T R − I‖_F = 5,5×10^(−16)`, det *R* = 1. Kapalı çözümün dönmesi gerçek dönmeden 0,71° ayrıdır; bu fark LM ile kapanır.

> **Sonuç: dış parametreler.** *μ* = ‖*K*⁻¹*h*₁‖, *r*₁ = *K*⁻¹*h*₁/*μ*, *r*₂ = *K*⁻¹*h*₂/*μ*, *t* = *K*⁻¹*h*₃/*μ*, `t_z > 0` olacak işaret. *Q* = [*r*₁ *r*₂ *r*₁×*r*₂] = *USV*ᵀ ise *R* = *U* diag(1, 1, det *UV*ᵀ) *V*ᵀ.

#### 9. Bozulma için doğrusal kestirim (ZH §3.3)

![Türetme kartı: 9. Bozulma için doğrusal kestirim (ZH §3.3)](gorsel/k5-tur-09.png)

*Türetme kartı: Bozulma için doğrusal kestirim (ZH §3.3) (adımlar numaralı).*

**Varsayım ve sınırı.** Zhang bu adımı "radyal bozulmanın küçük olması beklendiği için" önerir: kapalı çözüm bozulmayı yok sayar ama *K*'yı yine de iyi kestirir varsayılır. Bozulma güçlüyse bu tutmaz. Kod bölüm 4: *k*₁ = −0,28 olan sentetik kamerada kapalı çözüm `c_y`'yi 245 yerine 187,6 bulur. Bu *K* ile formül *k* = (−0,137; 0,765) verir; RMS yalnız 4,94'ten 4,87 piksele iner. Aynı formül doğru *K* ve doğru pozlarla (−0,283; 0,160) verir: formül doğrudur, girdisi yanlıştır. Gerçek veride *k*₁'in işareti bile ters çıkar (+0,127; doğrusu yaklaşık −0,29). Zhang ilk değer için *k* = 0'ı da önerir (ZH §3.3). İki durumda da LM yakınsar (bölüm 10).

#### 10. Levenberg-Marquardt güncellemesinin türetmesi

Problem bir doğrusal olmayan en küçük kareler problemidir. Parametre vektörü **p**, artık (residual) vektörü **r**(**p**) = tahmin − gözlem, maliyet *F*(**p**) = 1/2‖**r**(**p**)‖². Jacobian *J* = ∂**r**/∂**p** (*M*×*P*). SZ (A.45)-(A.50) artığı ters işaretle (gözlem − tahmin) yazar; sağ taraf +*J*ᵀ**r** olur. Sonuç aynıdır.

![Türetme kartı: 10. Levenberg-Marquardt güncellemesinin türetmesi](gorsel/k5-tur-10.png)

*Türetme kartı: Levenberg-Marquardt güncellemesinin türetmesi (adımlar numaralı).*

![Levenberg-Marquardt adımının Gauss-Newton ile gradyan inişi arasındaki yolu](gorsel/k5-sek-03.png)

*Şekil 3. Doğrusallaştırılmış maliyetin eş yükselti elipsleri dar ve eğiktir. Yeşil: Gauss-Newton adımı elipslerin merkezine gider. Turuncu: ölçekli gradyan yönü −*D*⁻¹**g**. Ölçeksiz gradyan eş yükselti eğrisine diktir; *D* bu yönü parametre ölçeklerine göre düzeltir. İki yön de vadiyi kısa yoldan geçmez. Mavi kesikli: *λ* sonsuzdan sıfıra inerken LM adımının ucu bu iki yön arasında sürekli bir eğri çizer. Kod bölüm 5 çıktısı: *λ* = 10⁻⁶'da adımın GN yönüyle kosinüsü 0,9986; *λ* = 10³'te gradyan yönüyle kosinüsü 1,0000.*

**Dönmenin parametreleştirmesi.** *R*'nin 9 elemanı serbest bırakılırsa LM onları *R*ᵀ*R* = *I*'dan uzaklaştırır; çözüm bir dönme olmaz. Zhang dönmeyi 3 elemanlı Rodrigues vektörüyle yazar (ZH §3.2; Ders 0001). Kodda `p = (f_x, f_y, c_x, c_y, k_1, k_2, p_1, p_2, k_3, r_1, t_1, …, r_n, t_n)`: 9 + 6*n* parametre. Çarpıklık OpenCV'deki gibi 0'da sabittir. Jacobian merkezî farkla sayısal hesaplanır. Bir görüntünün poz parametreleri yalnız o görüntünün artıklarını etkiler; *J* blok seyrektir. Bu yapının sömürülmesi demet ayarının konusudur (Ders 0022).

> **Sonuç: LM adımı.** (*J*ᵀ*J* + *λ* diag(*J*ᵀ*J*)) Δ = −*J*ᵀ**r**. *λ* → 0: Gauss-Newton. *λ* → ∞: adımı 1/*λ* olan ölçekli gradyan inişi. *ρ* = (gerçek azalma)/(tahmin edilen azalma) > 0 ise kabul ve *λ*/10; değilse ret ve 10*λ*.

#### 11. Bozulma dahil doğrusal olmayan iyileştirme ve RMS

![Türetme kartı: 11. Bozulma dahil doğrusal olmayan iyileştirme ve RMS](gorsel/k5-tur-11.png)

*Türetme kartı: Bozulma dahil doğrusal olmayan iyileştirme ve RMS (adımlar numaralı).*

**Kod bölüm 5 sonuçları.** Zhang başlangıcından LM 12 adımda RMS 0,409971 px'e iner; bir adım reddedilir. Aynı başlangıçtan saf Gauss-Newton 50 adımda 0,4378 px'te kalır: adımlar kötü koşullu yönde gidip gelir. Ölçekli gradyan inişi 200 adımda 0,633 px'tedir. Kötü başlangıçta (*f* = 400, *k* = 0, RMS 83,4 px) LM 14 adımda aynı minimuma ulaşır. Sonuç OpenCV ile `f_x, f_y, c_x, c_y`'de en çok 1,9×10⁻⁴ px farklıdır. OpenCV'nin başlangıcı Zhang'ın tam kapalı çözümü değildir: `initCameraMatrix2D` ana noktayı görüntü merkezine, (319,5; 239,5)'e koyar (OCV belgesi: `imageSize` ana noktayı başlatmak için kullanılır).

![LM, Gauss-Newton ve gradyan inişinin RMS yakınsama eğrileri](gorsel/k5-sek-04.png)

*Şekil 4. Sol: Zhang başlangıcından RMS (log ölçek). LM birkaç adımda gürültü tabanına iner. Noktalı çizgi beklenen değerdir: *σ*√(2(*M* − *P*)/*M*) = 0,4107 px (bölüm 11). Gauss-Newton hızlı başlar ama kötü koşullu yönde takılır. Ölçekli gradyan inişi 200 adımda bile uzaktadır. Sağ: kötü başlangıçta iki yöntem de iner; LM daha erken durur.*

#### 12. İyi kalibrasyon: görüntü sayısı, poz çeşitliliği, eğim, kapsama

**Dejenere durum: paralel düzlemler (ZH §4, Önerme 1).** İkinci düzlem birinciye paralelse yeni kısıt gelmez. İspat:

![Türetme kartı: 12. İyi kalibrasyon: görüntü sayısı, poz çeşitliliği, eğim, kapsama](gorsel/k5-tur-12.png)

*Türetme kartı: İyi kalibrasyon: görüntü sayısı, poz çeşitliliği, eğim, kapsama (adımlar numaralı).*

Kod bölüm 6: üç paralel düzlemde *V*'nin tekil değerleri 4,95 ve 4,32; kalan dördü 10⁻¹⁵'ten küçüktür (yuvarlama): rütbe 2, çözüm tek değil. Üç farklı yönlü düzlemde 5 sıfırdan farklı tekil değer vardır; en küçüğü 4,79×10⁻⁷ (*σ*₅/*σ*₁ = 0,036). Altıncısı 1,55×10⁻²¹'dir: çözüm ölçeğe kadar tektir.

**Eğim açısı.** 3 görüntü, *σ* = 0,5 px, açı başına 50 deneme. *f*ₓ bağıl hatası (kapalı çözüm / LM sonrası): 5°'de %40,96 / %26,53 ve 8 deneme başarısız (B pozitif tanımlı çıkmadı ya da ana nokta görüntü dışında); 15°'de %6,45 / %6,16; 30°'de %2,95 / %1,77; 45°'de %1,51 / %1,18; 75°'de %0,89 / %0,70. Küçük açı paralel düzleme yakındır. ZH §5.1 (Şekil 3) en iyi sonucu yaklaşık 45°'de bulur ve büyük açıda köşe tespitinin kötüleştiğini not eder; bizim sentetik deneyimiz köşe tespitini modellemediği için hata 75°'ye kadar azalmayı sürdürür. Pratik öneri: 30°-60° arası, farklı eksenlerde eğ.

**Görüntü sayısı.** 45°'de *f*ₓ bağıl hatası (kapalı / LM): *n* = 2 (çarpıklık 0 satırıyla) %2,28 / %2,19; *n* = 3 %2,67 / %1,18; *n* = 5 %0,93 / %0,67; *n* = 10 %0,44 / %0,36; *n* = 15 %0,36 / %0,27. Hata *n* ile hızla azalır; 10 görüntüden sonra kazanç küçülür (kapalı çözümde 0,44 → 0,36). Düşüş 1/√*n*'den hızlıdır: LM'de *n* = 3'ten 15'e hata 4,4 kat azalır, √5 ise 2,24'tür. Gerçek veride 3 görüntülü rastgele alt kümelerde *f*ₓ'in standart sapması 9,12 px; 5 görüntüde 1,21; 8 görüntüde 0,39 px (kod bölüm 8). ZH §5.1 (Şekil 2) de 2'den 3'e geçişte büyük düşüş bildirir.

**Görüntü kapsaması.** Bozulma polinomu yalnız köşelerin bulunduğu yarıçapta sınanır. Dışarıda ekstrapolasyondur. Kod bölüm 6: köşeler yalnız merkezde (en uzak 83 px) toplanınca görüntünün sol üst köşesinde (410 px) bozulma düzeltmesi medyan 44,8 px yanlıştır. Köşeler 258 px'e kadar yayılınca hata 11,3 px'e (5 katsayı) ve 5,3 px'e (*k*₃ sabit) iner. Hedefi görüntünün dört köşesine ve kenarlarına da götür; ChArUco bunu kolaylaştırır.

![Eğim açısı ve görüntü sayısına göre odak uzaklığı hatası](gorsel/k5-sek-05.png)

*Şekil 5. Sentetik deney (*σ* = 0,5 px, 50 deneme ortalaması). Sol: düzlem eğimi küçükken (paralele yakın) kalibrasyon çöker. Sağ: görüntü sayısı arttıkça hata azalır; LM her durumda kapalı çözümden iyidir.*

#### 13. Parametre belirsizliği ve aşırı öğrenme (overfitting): *k*₃

![Türetme kartı: 13. Parametre belirsizliği ve aşırı öğrenme (overfitting): k₃](gorsel/k5-tur-13.png)

*Türetme kartı: Parametre belirsizliği ve aşırı öğrenme (overfitting): k₃ (adımlar numaralı).*

**Gerçek veride *k*₃ (kod bölüm 8).**

![Tablo](gorsel/k5-tab-01.png)

Okuma. *k*₃'ü serbest bırakmak eğitim RMS'ini yalnız 0,00025 px düşürür. Birini dışarıda bırakma (leave-one-out) hatası değişmez: 0,1997 ile 0,1998. Buna karşılık *k*₂'nin belirsizliği 5 kat artar ve *k*₃, 12'li alt kümelerde 0,113 ile 0,286 arasında oynar. Bu, aşırı öğrenmenin tanımıdır: model gürültüyü açıklamaya başlar, yeni veriye bir şey katmaz. "Yalnız *k*₁" ise eksik öğrenir: dışarıdaki hata 0,2255'e çıkar. Sentetik veride de aynı şey olur (kod bölüm 5): gerçek *k*₃ = 0 iken serbest *k*₃ = 2,41 ve *k*₂ = −0,44 (gerçek 0,10) çıkar; RMS yalnız 0,00025 px düşer.

***k*₃ ne zaman serbest bırakılır?** (1) Lens geniş açılıdır ve köşeler görüntünün köşelerine kadar yayılmıştır: *r*⁶ terimi ancak büyük *r*'de *r*⁴'ten ayrışır. (2) Dışarıda bırakılan görüntülerin hatası belirgin biçimde düşer. (3) *k*₃'ün standart sapması değerinden çok küçüktür. Üç koşul tutmuyorsa `CALIB_FIX_K3` kullan. Benzer biçimde *f*ₓ-`f_y` korelasyonu 0,98'dir; kare pikselli kamerada `CALIB_FIX_ASPECT_RATIO` bir serbestliği kaldırır (OpenCV örnek dosyası `flags: 2` ile bunu yapar).

#### 14. Monteli IP kamerada sabit odak, otomatik odak ve zoom

- **Sabit odak.** *K* ve bozulma bir kez ölçülür. Kalibrasyon, kameranın çalışacağı odak ayarında ve çözünürlükte yapılır. Akış başka çözünürlükteyse *K* ölçeklenir; bozulma katsayıları aynı kalır (Ders 0002, Hata 5).
- **Otomatik odak.** Odaklama lens grubunu oynatır; *f* değişir. Kod bölüm 9: *f* %1 değişip eski *K* kullanılınca poz yeniden kestirildiğinde RMS 0,195'ten 0,209 px'e çıkar; fark neredeyse görünmez. Ama kestirilen uzaklık 1,0099 katına çıkar: %1 derinlik hatası. Nedeni: *f* ile *Z* birlikte ölçeklenince izdüşüm *fX*/*Z* aynı kalır. Kural: ölçüm yapan kamerada otomatik odağı kilitle; kalibrasyonu kilitli odakta yap.
- **Zoom.** Zoom *f*'yi katlarla değiştirir; bozulma ve ana nokta da kayar. Her zoom adımı ayrı kalibrasyon ister ya da birkaç zoom değerinde ölçüp ara değerleme tablosu kurulur. PTZ kamerada önce zoom değeri okunur, sonra uygun *K* seçilir.
- **Gece modu.** IR kesme filtresinin çıkması ve kızılötesi dalga boyu odak düzlemini biraz kaydırabilir. Ölçüm gece de yapılacaksa doğrulamayı (bölüm 15) IR modunda ayrıca yap.

#### 15. Sonuç doğrulama: düz çizgi ve bilinen uzunluk testi

Düşük RMS, modelin kendi verisine uyduğunu söyler; ölçümün doğru olduğunu söylemez. İki bağımsız test:

![Türetme kartı: 15. Sonuç doğrulama: düz çizgi ve bilinen uzunluk testi](gorsel/k5-tur-14.png)

*Türetme kartı: Sonuç doğrulama: düz çizgi ve bilinen uzunluk testi (adımlar numaralı).*

Kod bölüm 9 sonucu: kalibre *K*, *D* ile kare kenarı 1,0006 ± 0,0046 kare (25 mm kabulüyle 25,02 ± 0,11 mm); köşe konum hatası RMS 0,0086 kare. Bozulma yok sayılınca 1,0106 ± 0,0280 kare ve konum hatası 0,0858 kare: 10 kat kötü. Sınır: bu test aynı görüntüleri kullanır; tam bağımsız değildir. Sahada, kalibrasyona girmemiş bir görüntüde, cetvelle ölçülmüş bir uzunlukla yap.

### Elle örnek: küçük sayılarla bütün zincir

Kamera: `f_x = f_y = 200`, *c*ₓ = 100, `c_y = 80`, *s* = 0. Poz: *x* ekseni etrafında cos *θ* = 0,8, sin *θ* = 0,6 dönme; *r*₁ = (1; 0; 0), *r*₂ = (0; 0,8; 0,6), *t* = (−1; −0,5; 5).

#### Homografi

![Türetme kartı: Homografi](gorsel/k5-tur-15.png)

*Türetme kartı: Homografi (adımlar numaralı).*

#### Gerçek **b** ve iki denklem

![Türetme kartı: Gerçek b ve iki denklem](gorsel/k5-tur-16.png)

*Türetme kartı: Gerçek b ve iki denklem (adımlar numaralı).*

#### **b**'den *K* (Ek B)

![Türetme kartı: b'den K (Ek B)](gorsel/k5-tur-17.png)

*Türetme kartı: b'den K (Ek B) (adımlar numaralı).*

#### Dış parametreler

![Türetme kartı: Dış parametreler](gorsel/k5-tur-18.png)

*Türetme kartı: Dış parametreler (adımlar numaralı).*

#### En yakın dönme

Gürültülü bir *Q* = `[[1, −0,1, 0], [0,1, 1, 0], [0, 0, 1]]` al. Üst 2×2 blok √(1,01) kez bir dönmedir: `[[1, −0,1], [0,1, 1]]` = √1,01 · `[[cos φ, −sin φ], [sin φ, cos φ]]`, cos *ϕ* = 1/√(1,01) = 0,995037, sin *ϕ* = 0,1/√(1,01) = 0,099504. SVD: `U = blok(R_ϕ, 1)`, *S* = diag(√(1,01), √(1,01), 1), *V* = *I*. `R = UV^T = blok(R_ϕ, 1)`: elemanlar 0,995037 ve ±0,099504. Ölçek atılır, dönme korunur.

#### Tek değişkenli LM adımı

*r*(*p*) = *p*² − 2, *p*₀ = 1. *r* = −1, *J* = 2*p* = 2, *F* = (1/2)*r*² = 0,5, *g* = *Jr* = −2, *A* = *J*² = 4.

![Türetme kartı: Tek değişkenli LM adımı](gorsel/k5-tur-19.png)

*Türetme kartı: Tek değişkenli LM adımı (adımlar numaralı).*

Kod bölüm 1 aynı sayıları verir: **v**₁₂ᵀ**b** = 1,8×10⁻¹⁴, (**v**₁₁ − **v**₂₂)ᵀ**b** = −1,2×10⁻¹³ (yuvarlama), *K* tam, 1/*μ* = 5,0, *ρ* = 0,9375 ve 1,0781.

### Kod: sıfırdan Zhang, LM ve OpenCV ile karşılaştırma

Dosya: `asama-4/kod/0013_zhang_kalibrasyon.py`. Çalıştırma: `asama-4\.venv\Scripts\python.exe asama-4\kod\0013_zhang_kalibrasyon.py`. Yalnız CPU, bu makinede yaklaşık 40 saniye. Tohumlar sabit (`default_rng(0..4)`, `cv2.setRNGSeed(0)`). Ortam: Python 3.12, NumPy 2.5.5, OpenCV contrib 5.1.0, Matplotlib 3.11.2. Veri: `asama-4/veri/opencv/left01..14.jpg` ve `left_intrinsics.yml`; dosya yoksa kod indirme adresini yazar. Bu derste "kendi kamera" yerine OpenCV örnek görüntüleri kullanılır.

- **Yardımcılar.** `homografi_dlt`: Hartley normalleştirmeli DLT (Ders 0012). `v_ij`, `V_kur`: ZH (7)-(9). `K_from_b`: Ek B, satır satır bölüm 7. `zhang_kapali`: normalleştirme *T*, SVD, *K* = *T*⁻¹*K*′. `en_yakin_donme`, `dis_parametre`: bölüm 8. `proje`: Rodrigues + Brown-Conrady + *K*. `jacobian`: merkezî fark. `lm`: bölüm 10'daki döngü; `yontem="gn"` *λ* = 0, `"gd"` ölçekli gradyan inişi. `kisitla`: bir parametreyi (örneğin *k*₃) sabit tutar. `dogrusal_k`: ZH (13).
- **Bölüm 1-4.** Elle örnek; sentetik kamera (*f*ₓ = 820, `f_y = 810`, *c* = (330, 245), *k*₁ = −0,28, *k*₂ = 0,10, *p*₁ = 0,001, *p*₂ = −0,0005), 10 rastgele poz (20°-45°), 9×6 köşe, 25 mm kare. Gürültüsüz ve gürültülü kapalı çözüm; en yakın dönme; doğrusal *k*.
- **Bölüm 5.** *λ*'ya göre adım yönü tablosu; LM adım tablosu; GN ve gradyan inişiyle karşılaştırma; kötü başlangıç; `cv2.calibrateCamera` ile parametre tablosu (*k*₃ sabit ve serbest).
- **Bölüm 6-7.** Eğim açısı, görüntü sayısı, paralel düzlem ve kapsama deneyleri. Hedefler: 8 kat süper örneklemeyle (8×8 kutu ortalaması) bilinen köşeli sentetik görüntü üretilir; satranç, ChArUco ve nokta ızgarası bulunur ve gerçek konumla karşılaştırılır.
- **Bölüm 8-9.** Gerçek görüntüler: iki `cornerSubPix` penceresi; kendi zincirimiz ve `calibrateCameraExtended` (3 bayrak); kovaryans; görünüm başına hata; birini dışarıda bırakma; alt kümeler; düz çizgi, bilinen uzunluk ve odak testleri. En sonda eşikli doğrulama özeti.

```
"""Ders 0013 — Kamera kalibrasyonu: Zhang yöntemi.

Bölümler:
  1. Elle örnek: H = K[r1 r2 t], v12 ve v11-v22, B'den K, R ve t; tek değişkenli LM adımı
  2. Sentetik veri: bilinen K ve bozulma, 10 poz; normalleştirilmiş DLT ile homografi
  3. Zhang kapalı çözümü: Vb = 0, Ek B ile K; koşul sayısı; en yakın dönme matrisi (SVD)
  4. Bozulma için doğrusal en küçük kareler (ZH denklem 13)
  5. Levenberg-Marquardt sıfırdan: adım tablosu; lambda ile GN-gradyan geçişi; GN ve gradyan inişi; cv2.calibrateCamera
  6. Poz çeşitliliği: eğim açısı, görüntü sayısı, paralel düzlemler, görüntü kapsaması
  7. Kalibrasyon hedefleri: sentetik satranç tahtasında cornerSubPix doğruluğu; ChArUco; nokta ızgarası
  8. Gerçek görüntü (OpenCV örneği left01..14): kendi zincirimiz ve cv2.calibrateCameraExtended; k3 ve dışarıda bırakma
  9. Doğrulama: düz çizgi testi, bilinen uzunluk testi, odak değişiminin etkisi
Bu derste kamera karesi yerine OpenCV örnek görüntüleri kullanılır (asama-4/veri/opencv).
Yalnız CPU, yaklaşık 40 saniye. Tohum sabit.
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
np.set_printoptions(precision=6, suppress=True)
cv2.setRNGSeed(0)
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
DESEN = (9, 6)                             # iç köşe sayısı (sütun, satır)


def veri_yolu(ad):
    """Örnek dosyanın yolunu döndürür; yoksa indirme adresini yazar ve çıkar."""
    yol = VERI / ad
    if not yol.exists():
        print(f"{yol} yok. İndir: {ADRES}{ad}")
        sys.exit(1)
    return yol


# ---------------------------------------------------------------- homografi (Ders 0012)
def normallestirme(p):
    """Hartley: ağırlık merkezi orijine, ortalama uzaklık sqrt(2). 3x3 T döner."""
    m = p.mean(axis=0)
    s = np.sqrt(2) / np.mean(np.linalg.norm(p - m, axis=1))
    return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])


def homografi_dlt(src, dst):
    """Normalleştirilmiş DLT: dst ~ H src. src, dst: (N, 2)."""
    Ts, Td = normallestirme(src), normallestirme(dst)
    s = (Ts @ np.c_[src, np.ones(len(src))].T).T
    d = (Td @ np.c_[dst, np.ones(len(dst))].T).T
    satir = []
    for (x, y, _), (u, v, _) in zip(s, d):
        satir.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        satir.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.array(satir))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


# ---------------------------------------------------------------- Zhang kapalı çözümü
def v_ij(H, i, j):
    """ZH (7): h_i^T B h_j = v_ij^T b, b = (B11, B12, B22, B13, B23, B33)."""
    a, c = H[:, i], H[:, j]
    return np.array([a[0] * c[0], a[0] * c[1] + a[1] * c[0], a[1] * c[1],
                     a[2] * c[0] + a[0] * c[2], a[2] * c[1] + a[1] * c[2], a[2] * c[2]])


def V_kur(Hler, carpiklik_sifir=False):
    """ZH (8)-(9): her homografi iki satır. İsteğe bağlı gamma = 0 satırı (n = 2 için)."""
    satir = []
    for H in Hler:
        satir += [v_ij(H, 0, 1), v_ij(H, 0, 0) - v_ij(H, 1, 1)]
    if carpiklik_sifir:
        satir.append(np.array([0, 1, 0, 0, 0, 0.0]))
    return np.array(satir)


def K_from_b(b):
    """ZH Ek B: b'den (ölçek nu keyfi) alpha, beta, gamma, u0, v0."""
    if b[0] < 0:                            # B pozitif tanımlı olmalı: işareti düzelt
        b = -b
    B11, B12, B22, B13, B23, B33 = b
    v0 = (B12 * B13 - B11 * B23) / (B11 * B22 - B12**2)
    nu = B33 - (B13**2 + v0 * (B12 * B13 - B11 * B23)) / B11
    alfa = np.sqrt(nu / B11)
    beta = np.sqrt(nu * B11 / (B11 * B22 - B12**2))
    gama = -B12 * alfa**2 * beta / nu
    u0 = gama * v0 / beta - B13 * alfa**2 / nu
    return np.array([[alfa, gama, u0], [0, beta, v0], [0, 0, 1]])


def zhang_kapali(Hler, boyut=None, carpiklik_sifir=False, bilgi=False):
    """Kapalı çözüm. boyut verilirse piksel koordinatı önce T ile normalleştirilir:
    T H = (T K)[r1 r2 t] ve T K hâlâ üst üçgendir; sonra K = T^-1 (T K)."""
    if boyut is not None:
        w, h = boyut
        s = 2.0 / (w + h)
        T = np.array([[s, 0, -s * w / 2], [0, s, -s * h / 2], [0, 0, 1]])
    else:
        T = np.eye(3)
    V = V_kur([T @ H for H in Hler], carpiklik_sifir)
    _, S, Vt = np.linalg.svd(V)
    K = np.linalg.inv(T) @ K_from_b(Vt[-1])
    K = K / K[2, 2]
    if bilgi:
        return K, S
    return K


def en_yakin_donme(Q):
    """ZH Ek C: min ||R - Q||_F, R^T R = I. Ek olarak det(R) = +1 zorlanır."""
    U, _, Vt = np.linalg.svd(Q)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1, 1, d]) @ Vt


def dis_parametre(K, H):
    """ZH §3.1: mu = ||K^-1 h1||; r1 = K^-1 h1 / mu, r2 = K^-1 h2 / mu, r3 = r1 x r2, t = K^-1 h3 / mu."""
    Ki = np.linalg.inv(K)
    n1, n2 = np.linalg.norm(Ki @ H[:, 0]), np.linalg.norm(Ki @ H[:, 1])
    mu_ters = 1.0 / n1
    r1, r2, t = mu_ters * Ki @ H[:, 0], mu_ters * Ki @ H[:, 1], mu_ters * Ki @ H[:, 2]
    if t[2] < 0:                            # düzlem kameranın önünde olmalı
        r1, r2, t = -r1, -r2, -t
    Q = np.c_[r1, r2, np.cross(r1, r2)]
    return Q, en_yakin_donme(Q), t, n1 / n2


# ---------------------------------------------------------------- izdüşüm modeli
def bozma(x, y, D):
    """Brown-Conrady, OpenCV sırası D = (k1, k2, p1, p2, k3) (Ders 0002)."""
    k1, k2, p1, p2, k3 = D
    r2 = x * x + y * y
    g = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    return (x * g + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * g + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)


def proje(p, nesne, n):
    """p = (fx, fy, cx, cy, k1, k2, p1, p2, k3, rvec_1, tvec_1, ..., rvec_n, tvec_n).
    Çarpıklık 0 (OpenCV gibi). Dönüş: (n, M, 2) piksel."""
    fx, fy, cx, cy = p[:4]
    D = p[4:9]
    cikti = np.empty((n, len(nesne), 2))
    for i in range(n):
        R = cv2.Rodrigues(p[9 + 6 * i: 12 + 6 * i])[0]
        Xc = nesne @ R.T + p[12 + 6 * i: 15 + 6 * i]
        xd, yd = bozma(Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2], D)
        cikti[i, :, 0] = fx * xd + cx
        cikti[i, :, 1] = fy * yd + cy
    return cikti


def jacobian(f, p, h_bagil=1e-6):
    """Merkezî fark ile J = dr/dp (sütun sütun)."""
    r0 = f(p)
    J = np.empty((len(r0), len(p)))
    for j in range(len(p)):
        h = h_bagil * max(1.0, abs(p[j]))
        e = np.zeros_like(p)
        e[j] = h
        J[:, j] = (f(p + e) - f(p - e)) / (2 * h)
    return J


def lm(f, p0, maks=100, lam0=1e-3, yontem="lm", eta=None, kayit=None, yazdir=False):
    """Levenberg-Marquardt (SZ A.48-A.50, Marquardt ölçeklemesi diag(J^T J)).
    yontem: 'lm' | 'gn' (lambda = 0, her adım kabul) | 'gd' (ölçekli gradyan, geri izlemeli adım).
    Maliyet F = 0.5 ||r||^2. Kabul: rho > 0. Uyarlama: kabulde lambda/10, rette lambda*10."""
    p = p0.copy()
    r = f(p)
    F = 0.5 * r @ r
    lam = lam0
    for k in range(maks):
        J = jacobian(f, p)
        A, g = J.T @ J, J.T @ r
        Dg = np.diag(A).copy()
        ret = 0
        while True:
            if yontem == "gd":
                delta = -eta * g / Dg
            else:
                delta = np.linalg.solve(A + lam * np.diag(Dg), -g)
            r_yeni = f(p + delta)
            F_yeni = 0.5 * r_yeni @ r_yeni
            tahmin = -(g @ delta + 0.5 * delta @ A @ delta)   # L(0) - L(delta)
            rho = (F - F_yeni) / tahmin
            if yontem == "gn" or (yontem == "lm" and rho > 0) or (yontem == "gd" and F_yeni < F):
                break
            if yontem == "gd":
                eta *= 0.5
            else:
                lam *= 10
            ret += 1
        if yazdir:
            print(f"  {k + 1:3d}  RMS={np.sqrt(2 * F_yeni / (len(r) / 2)):.6f} px  "
                  f"lambda={lam:.1e}  rho={rho:7.4f}  ret={ret}  |delta|={np.linalg.norm(delta):.2e}")
        p, r, F_eski, F = p + delta, r_yeni, F, F_yeni
        if yontem == "lm":
            lam = max(lam / 10, 1e-12)
        if kayit is not None:
            kayit.append(np.sqrt(2 * F / (len(r) / 2)))
        if np.linalg.norm(delta) < 1e-10 * (np.linalg.norm(p) + 1e-10) or abs(F_eski - F) < 1e-14 * F_eski:
            break
    return p, k + 1


def kisitla(f, p_tam, serbest):
    """Yalnız serbest indisli parametreleri değiştiren alt problem (ör. k3 = 0 sabit)."""
    def birlestir(q):
        p = p_tam.copy()
        p[serbest] = q
        return p
    return (lambda q: f(birlestir(q))), p_tam[serbest].copy(), birlestir


def rms(r):
    """Nokta başına RMS yeniden projeksiyon hatası: sqrt(sum |e|^2 / nokta sayısı)."""
    return np.sqrt(np.sum(r**2) / (len(r) / 2))


# ---------------------------------------------------------------- sentetik sahne
def rastgele_poz(rng, aci_der, nesne, K, boyut, derinlik=(450, 650)):
    """Rastgele eksen etrafında aci_der derece döndürülmüş, görüntüye sığan düzlem pozu."""
    w, h = boyut
    merkez = nesne.mean(axis=0)
    for _ in range(1000):
        eks = rng.normal(size=3)
        eks /= np.linalg.norm(eks)
        rv = np.deg2rad(aci_der) * eks
        R = cv2.Rodrigues(rv)[0]
        Z = rng.uniform(*derinlik)
        ofs = rng.uniform(-0.2, 0.2, 2) * Z
        t = np.array([ofs[0], ofs[1], Z]) - R @ merkez
        Xc = nesne @ R.T + t
        u = Xc[:, 0] / Xc[:, 2] * K[0, 0] + K[0, 2]
        v = Xc[:, 1] / Xc[:, 2] * K[1, 1] + K[1, 2]
        if Xc[:, 2].min() > 0 and u.min() > 10 and u.max() < w - 10 and v.min() > 10 and v.max() < h - 10:
            return rv, t
    raise RuntimeError("poz bulunamadı")


def gozlem(K, D, pozlar, nesne, rng, sigma):
    p = np.r_[K[0, 0], K[1, 1], K[0, 2], K[1, 2], D, np.concatenate([np.r_[rv, t] for rv, t in pozlar])]
    m = proje(p, nesne, len(pozlar))
    return m + rng.normal(scale=sigma, size=m.shape), p


def zincir(nesne, goruntu, boyut, yazdir=False):
    """Zhang zinciri: homografi -> kapalı çözüm -> dış parametre -> doğrusal k1,k2 -> başlangıç p."""
    n = len(goruntu)
    Hler = [homografi_dlt(nesne[:, :2], g) for g in goruntu]
    K = zhang_kapali(Hler, boyut)
    poz = []
    for H in Hler:
        _, R, t, _ = dis_parametre(K, H)
        poz.append(np.r_[cv2.Rodrigues(R)[0].ravel(), t])
    p = np.r_[K[0, 0], K[1, 1], K[0, 2], K[1, 2], np.zeros(5), np.concatenate(poz)]
    p[4:6] = dogrusal_k(p, nesne, goruntu)
    return p, K, Hler


def dogrusal_k(p, nesne, goruntu):
    """ZH (11)-(13): ideal pikseller (u, v) ve gözlem farkından k = (D^T D)^-1 D^T d."""
    q = p.copy()
    q[4:9] = 0
    ideal = proje(q, nesne, len(goruntu))
    fx, fy, cx, cy = p[:4]
    Dsat, dsat = [], []
    for i in range(len(goruntu)):
        u, v = ideal[i, :, 0], ideal[i, :, 1]
        x, y = (u - cx) / fx, (v - cy) / fy
        r2 = x * x + y * y
        Dsat += [np.c_[(u - cx) * r2, (u - cx) * r2**2], np.c_[(v - cy) * r2, (v - cy) * r2**2]]
        dsat += [goruntu[i][:, 0] - u, goruntu[i][:, 1] - v]
    Dm, dv = np.vstack(Dsat), np.concatenate(dsat)
    return np.linalg.solve(Dm.T @ Dm, Dm.T @ dv)


# ================================================================== 1
print(f"OpenCV {cv2.__version__}, NumPy {np.__version__}")
print("\n=== 1. Elle örnek ===")
K0 = np.array([[200.0, 0, 100], [0, 200, 80], [0, 0, 1]])
r1, r2, t0 = np.array([1.0, 0, 0]), np.array([0, 0.8, 0.6]), np.array([-1.0, -0.5, 5])
H0 = K0 @ np.c_[r1, r2, t0]
print("H = K[r1 r2 t] =\n", H0)
Hs = H0 / H0[2, 2]
print("H / H33 =\n", Hs)
b_dogru = np.array([1, 0, 1, -100, -80, 56400.0])    # 40000 * B
print("v12 =", v_ij(Hs, 0, 1), f" v12.b = {v_ij(Hs, 0, 1) @ b_dogru:.1e}")
print("v11 - v22 =", v_ij(Hs, 0, 0) - v_ij(Hs, 1, 1),
      f" (v11-v22).b = {(v_ij(Hs, 0, 0) - v_ij(Hs, 1, 1)) @ b_dogru:.1e}")
print("Ek B ile b'den K =\n", K_from_b(b_dogru))
Q, R, t, oran = dis_parametre(K0, Hs)
print("1/mu = 1/||K^-1 h1|| =", 1 / np.linalg.norm(np.linalg.inv(K0) @ Hs[:, 0]))
print("R =\n", R, "\nt =", t)
Qg = np.array([[1, -0.1, 0], [0.1, 1, 0], [0, 0, 1.0]])
print("Q (ölçekli dönme) için en yakın dönme =\n", en_yakin_donme(Qg))
# tek değişkenli LM: r(p) = p^2 - 2, p0 = 1
p_, r_, J_ = 1.0, 1.0**2 - 2, 2.0
for ad, d_ in (("GN", -J_ * r_ / J_**2), ("LM lambda=1", -J_ * r_ / (J_**2 + 1 * J_**2))):
    rn = (p_ + d_)**2 - 2
    tah = 0.5 * r_**2 - 0.5 * (r_ + J_ * d_)**2
    print(f"{ad}: delta = {d_:.4f}, F: {0.5 * r_**2:.5f} -> {0.5 * rn**2:.5f}, tahmin edilen azalma {tah:.5f}, "
          f"rho = {(0.5 * r_**2 - 0.5 * rn**2) / tah:.4f}")

# ================================================================== 2
print("\n=== 2. Sentetik veri ve homografi ===")
rng = np.random.default_rng(0)
BOYUT = (640, 480)
K_dogru = np.array([[820.0, 0, 330], [0, 810, 245], [0, 0, 1]])
D_dogru = np.array([-0.28, 0.10, 0.001, -0.0005, 0.0])
gx, gy = np.meshgrid(np.arange(DESEN[0]), np.arange(DESEN[1]))
NESNE = np.c_[gx.ravel() * 25.0, gy.ravel() * 25.0, np.zeros(gx.size)]   # mm, Z = 0
pozlar = [rastgele_poz(rng, rng.uniform(20, 45), NESNE, K_dogru, BOYUT) for _ in range(10)]
gozlem_temiz, p_dogru = gozlem(K_dogru, np.zeros(5), pozlar, NESNE, rng, 0.0)
H1 = homografi_dlt(NESNE[:, :2], gozlem_temiz[0])
Rg = cv2.Rodrigues(pozlar[0][0])[0]
H1_dogru = K_dogru @ np.c_[Rg[:, 0], Rg[:, 1], pozlar[0][1]]
print("görüntü 1: |H_DLT - H_doğru| / |H| =",
      f"{np.linalg.norm(H1 - H1_dogru / H1_dogru[2, 2]) / np.linalg.norm(H1):.2e}  (gürültüsüz, bozulmasız)")

# ================================================================== 3
print("\n=== 3. Zhang kapalı çözümü ===")
Hler = [homografi_dlt(NESNE[:, :2], g) for g in gozlem_temiz]
Kz, S = zhang_kapali(Hler, BOYUT, bilgi=True)
print("gürültüsüz, bozulmasız: K =\n", Kz)
print(f"en büyük bağıl hata {np.abs(Kz - K_dogru).max() / 820:.2e}; V tekil değerleri (normalleştirilmiş) {S}")
_, S_ham = zhang_kapali(Hler, None, bilgi=True)
print(f"V koşul sayısı s1/s5: ham piksel {S_ham[0] / S_ham[4]:.2e}, normalleştirilmiş {S[0] / S[4]:.2e}")
gozlem_gurultu, _ = gozlem(K_dogru, np.zeros(5), pozlar, NESNE, rng, 0.5)
Hn = [homografi_dlt(NESNE[:, :2], g) for g in gozlem_gurultu]
Kn = zhang_kapali(Hn, BOYUT)
Kh = zhang_kapali(Hn, None)
print("sigma = 0.5 px: K (normalleştirilmiş) =\n", Kn)
print("sigma = 0.5 px: K (ham piksel) =\n", Kh)
Q, R, t, oran = dis_parametre(Kn, Hn[0])
print(f"görüntü 1: ||Q^T Q - I||_F = {np.linalg.norm(Q.T @ Q - np.eye(3)):.2e}, det Q = {np.linalg.det(Q):.6f}, "
      f"||K^-1 h1|| / ||K^-1 h2|| = {oran:.6f}")
print(f"           ||R^T R - I||_F = {np.linalg.norm(R.T @ R - np.eye(3)):.2e}, det R = {np.linalg.det(R):.6f}, "
      f"açı farkı R ile doğru = {np.rad2deg(np.linalg.norm(cv2.Rodrigues(R @ Rg.T)[0])):.4f} derece")
print(f"           t = {t}, doğru t = {pozlar[0][1]}")

# ================================================================== 4
print("\n=== 4. Bozulma: doğrusal en küçük kareler ===")
gozlem_boz, p_dogru = gozlem(K_dogru, D_dogru, pozlar, NESNE, rng, 0.3)
f_boz = lambda p: (proje(p, NESNE, 10) - gozlem_boz).ravel()
p_bas0 = zincir(NESNE, gozlem_boz, BOYUT)[0].copy()
p_bas0[4:6] = 0
p_bas, K_bas, _ = zincir(NESNE, gozlem_boz, BOYUT)
print("bozulmalı veride kapalı çözüm K =\n", K_bas)
print(f"doğrusal k1, k2 = {p_bas[4]:.5f}, {p_bas[5]:.5f}  (doğru {D_dogru[0]}, {D_dogru[1]})")
print(f"RMS: kapalı çözüm (k = 0) {rms(f_boz(p_bas0)):.3f} px, k eklenince {rms(f_boz(p_bas)):.3f} px")
print("aynı formül doğru K ve doğru pozlarla: k1, k2 =", dogrusal_k(p_dogru, NESNE, gozlem_boz))

# ================================================================== 5
print("\n=== 5. Levenberg-Marquardt ===")
SERBEST = np.r_[0:8, 9:len(p_bas)]          # k3 (indis 8) sıfırda sabit; 8 iç + 60 dış parametre
f5, q_bas, birlestir = kisitla(f_boz, p_bas, SERBEST)
r0 = f5(q_bas)
J0 = jacobian(f5, q_bas)
A0, g0 = J0.T @ J0, J0.T @ r0
d_gn = np.linalg.solve(A0, -g0)
d_gd = -g0 / np.diag(A0)
cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)
print(f"J boyutu {J0.shape}, cond(J^T J) = {np.linalg.cond(A0):.2e}")
print(" lambda     cos(GN)   cos(-D^-1 g)   |delta|")
for lam in (1e-6, 1e-3, 1e-1, 1e1, 1e3, 1e6):
    d = np.linalg.solve(A0 + lam * np.diag(np.diag(A0)), -g0)
    print(f" {lam:7.0e}   {cos(d, d_gn):7.4f}   {cos(d, d_gd):10.4f}    {np.linalg.norm(d):.3e}")
print("LM adımları:")
iz_lm, iz_gn, iz_gd = [rms(r0)], [rms(r0)], [rms(r0)]
t0_ = time.perf_counter()
q_lm, n_lm = lm(f5, q_bas, kayit=iz_lm, yazdir=True)
p_lm = birlestir(q_lm)
print(f"LM: {n_lm} adım, {time.perf_counter() - t0_:.2f} s, RMS {iz_lm[-1]:.6f} px")
q_gn, n_gn = lm(f5, q_bas, yontem="gn", maks=50, kayit=iz_gn)
print(f"GN (lambda = 0): {n_gn} adım, RMS {iz_gn[-1]:.6f} px")
q_gd, n_gd = lm(f5, q_bas, maks=200, yontem="gd", eta=1.0, kayit=iz_gd)
print(f"ölçekli gradyan inişi: {n_gd} adım, RMS {iz_gd[-1]:.6f} px")
# kötü başlangıç: f = 400, ana nokta merkez, k = 0
q_kotu = q_bas.copy()
q_kotu[:8] = [400, 400, 320, 240, 0, 0, 0, 0]
iz_lm2, iz_gn2 = [rms(f5(q_kotu))], [rms(f5(q_kotu))]
q_lm2, n_lm2 = lm(f5, q_kotu, kayit=iz_lm2)
q_gn2, n_gn2 = lm(f5, q_kotu, yontem="gn", maks=30, kayit=iz_gn2)
print(f"kötü başlangıç (f = 400, k = 0), RMS {iz_lm2[0]:.1f} px: LM {n_lm2} adım RMS {iz_lm2[-1]:.6f}; "
      f"GN {n_gn2} adım RMS {iz_gn2[-1]:.6g}, en büyük ara RMS {max(iz_gn2):.3g}")
nesneler = [NESNE.astype(np.float32)] * 10
goruntuler = [g.astype(np.float32).reshape(-1, 1, 2) for g in gozlem_boz]
rms_cv, K_cv, D_cv, _, _ = cv2.calibrateCamera(nesneler, goruntuler, BOYUT, None, None, flags=cv2.CALIB_FIX_K3)
rms_cv5, K_cv5, D_cv5, _, _ = cv2.calibrateCamera(nesneler, goruntuler, BOYUT, None, None)
p_lm5, _ = lm(f_boz, p_lm)
print(f"cv2.calibrateCamera (k3 sabit) RMS = {rms_cv:.6f} px; NumPy LM RMS = {iz_lm[-1]:.6f} px")
print("             fx        fy        cx        cy        k1        k2        p1         p2         k3")
for ad, q in (("doğru", p_dogru[:9]), ("NumPy LM", p_lm[:9]),
              ("OpenCV", np.r_[K_cv[0, 0], K_cv[1, 1], K_cv[0, 2], K_cv[1, 2], D_cv.ravel()]),
              ("LM, k3 de", p_lm5[:9]),
              ("OpenCV 5k", np.r_[K_cv5[0, 0], K_cv5[1, 1], K_cv5[0, 2], K_cv5[1, 2], D_cv5.ravel()])):
    print(f"{ad:9s}" + "".join(f"{v:10.4f}" for v in q[:4]) + "".join(f"{v:10.5f}" for v in q[4:]))
print(f"k3 serbest: NumPy LM RMS {rms(f_boz(p_lm5)):.6f} px, OpenCV RMS {rms_cv5:.6f} px")
print("OpenCV initCameraMatrix2D başlangıcı =\n", cv2.initCameraMatrix2D(nesneler, goruntuler, BOYUT))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].semilogy(iz_lm, "o-", label="LM")
ax[0].semilogy(iz_gn, "s--", label="Gauss-Newton")
ax[0].semilogy(iz_gd, "-", label="ölçekli gradyan inişi")
ax[0].axhline(0.3 * np.sqrt(2 * (len(r0) - len(q_bas)) / len(r0)), color="0.6", lw=0.8, ls=":")   # sigma sqrt(2(M-P)/M)
ax[0].set_xlim(0, 60); ax[0].set_xlabel("adım"); ax[0].set_ylabel("RMS (px)")
ax[0].set_title("Zhang başlangıcından"); ax[0].legend()
ax[1].semilogy(iz_lm2, "o-", label="LM")
ax[1].semilogy(iz_gn2, "s--", label="Gauss-Newton")
ax[1].set_xlabel("adım"); ax[1].set_title("kötü başlangıç (f = 400, k = 0)"); ax[1].legend()
fig.tight_layout(); fig.savefig(CIKTI / "0013_lm_yakinsama.png", dpi=110); plt.close(fig)


# ================================================================== 6
print("\n=== 6. Poz çeşitliliği ve dejenere durum ===")
BAYRAK0 = (cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST)


def deneme(rng, n, aci, sigma=0.5, deneme_sayisi=50):
    """Bozulmasız kamera; kapalı çözüm ve OpenCV iyileştirmesinde fx bağıl hata (%) ve cx hatası."""
    hk, hl, cxk, cxl, basarisiz = [], [], [], [], 0
    for _ in range(deneme_sayisi):
        pz = [rastgele_poz(rng, aci, NESNE, K_dogru, BOYUT) for _ in range(n)]
        g, _ = gozlem(K_dogru, np.zeros(5), pz, NESNE, rng, sigma)
        Hl = [homografi_dlt(NESNE[:, :2], x) for x in g]
        with np.errstate(invalid="ignore"):
            K = zhang_kapali(Hl, BOYUT, carpiklik_sifir=(n == 2))
        if not np.all(np.isfinite(K)) or not (0 < K[0, 2] < BOYUT[0] and 0 < K[1, 2] < BOYUT[1]):
            basarisiz += 1                  # B pozitif tanımlı değil ya da ana nokta görüntü dışında
            continue
        K[0, 1] = 0                         # OpenCV çarpıklık kestirmez
        _, Kc, _, _, _ = cv2.calibrateCamera([NESNE.astype(np.float32)] * n,
                                             [x.astype(np.float32).reshape(-1, 1, 2) for x in g], BOYUT,
                                             K.copy(), np.zeros(5), flags=BAYRAK0 | cv2.CALIB_USE_INTRINSIC_GUESS)
        hk.append(abs(K[0, 0] - 820) / 820 * 100); hl.append(abs(Kc[0, 0] - 820) / 820 * 100)
        cxk.append(abs(K[0, 2] - 330)); cxl.append(abs(Kc[0, 2] - 330))
    return np.mean(hk), np.mean(hl), np.mean(cxk), np.mean(cxl), basarisiz


rng6 = np.random.default_rng(1)
acilar = [5, 15, 30, 45, 60, 75]
print("3 görüntü, sigma = 0.5 px, 50 deneme. açı: fx bağıl hata % (kapalı / LM), |cx hata| px (kapalı / LM), başarısız")
sonuc_aci = []
for a in acilar:
    s = deneme(rng6, 3, a)
    sonuc_aci.append(s)
    print(f"  {a:2d}°: {s[0]:7.3f} / {s[1]:6.3f}   {s[2]:7.2f} / {s[3]:6.2f}   {s[4]}")
print("45°, görüntü sayısı (n = 2'de gamma = 0 satırı eklenir):")
sayilar = [2, 3, 5, 10, 15]
sonuc_n = []
for n in sayilar:
    s = deneme(rng6, n, 45)
    sonuc_n.append(s)
    print(f"  n = {n:2d}: {s[0]:7.3f} / {s[1]:6.3f}   {s[2]:7.2f} / {s[3]:6.2f}   {s[4]}")
# paralel düzlemler: yalnız z ekseni etrafında dönme (ZH Önerme 1)
R1 = cv2.Rodrigues(np.deg2rad(np.array([30.0, 10, 0])))[0]
Hp = []
for i, th in enumerate((0, 40, 80)):
    Rz = cv2.Rodrigues(np.array([0, 0, np.deg2rad(th)]))[0]
    R = R1 @ Rz
    t = np.array([-100.0 + 20 * i, -60, 550]) - R @ NESNE.mean(axis=0) + np.array([0, 0, 0])
    Hp.append(K_dogru @ np.c_[R[:, 0], R[:, 1], t])
with np.errstate(invalid="ignore"):         # dejenere: B'den K çıkmaz (karekök negatif)
    _, Sp = zhang_kapali(Hp, BOYUT, bilgi=True)
BILIMSEL = {"float": "{:.2e}".format}
print("paralel 3 düzlem, gürültüsüz: V'nin tekil değerleri =", np.array2string(Sp, formatter=BILIMSEL))
_, Sg = zhang_kapali(Hler[:3], BOYUT, bilgi=True)
print("farklı yönlü 3 düzlem, gürültüsüz: V'nin tekil değerleri =", np.array2string(Sg, formatter=BILIMSEL))

# kapsama: tahta yalnız merkezde (uzak) ile her yerde
print("kapsama (10 görüntü, sigma = 0.3 px, 20 deneme): sol üst köşe pikselinde bozulma hatası (px)")
rng6b = np.random.default_rng(2)
for ad, der, ofs_k in (("merkez", (1100, 1300), 0.0), ("yayılmış", (450, 650), 1.0)):
    hata5, hata4 = [], []
    for _ in range(20):
        pz = []
        while len(pz) < 10:
            rv, t = rastgele_poz(rng6b, rng6b.uniform(20, 45), NESNE, K_dogru, BOYUT, der)
            if ofs_k == 0.0:
                t = t - np.r_[t[:2] + (cv2.Rodrigues(rv)[0] @ NESNE.mean(axis=0))[:2], 0]   # merkeze çek
            pz.append((rv, t))
        g, _ = gozlem(K_dogru, D_dogru, pz, NESNE, rng6b, 0.3)
        nesn = [NESNE.astype(np.float32)] * 10
        gor = [x.astype(np.float32).reshape(-1, 1, 2) for x in g]
        kose = np.array([[[0.0, 0.0]]])
        dogru_ideal = cv2.undistortPoints(kose, K_dogru, D_dogru, P=K_dogru,
                                          criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-12))
        for bay, liste in ((0, hata5), (cv2.CALIB_FIX_K3, hata4)):
            _, Kc, Dc, _, _ = cv2.calibrateCamera(nesn, gor, BOYUT, None, None, flags=bay)
            ide = cv2.undistortPoints(kose, Kc, Dc, P=Kc,
                                      criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-12))
            # aynı ideal ışın, doğru K ile piksele: K farkından bağımsız karşılaştırma
            x_ = (ide[0, 0] - Kc[[0, 1], [2, 2]]) / Kc[[0, 1], [0, 1]]
            x_d = (dogru_ideal[0, 0] - K_dogru[[0, 1], [2, 2]]) / K_dogru[[0, 1], [0, 1]]
            liste.append(np.linalg.norm((x_ - x_d) * 815))
    gor_r = np.hypot(*(np.array(g).reshape(-1, 2) - [330, 245]).T).max()
    print(f"  {ad:8s}: köşelerin en uzak yarıçapı {gor_r:5.0f} px (görüntü köşesi 410 px); "
          f"hata 5 katsayı {np.median(hata5):7.2f} px, k3 sabit {np.median(hata4):6.2f} px (medyan)")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
sa = np.array(sonuc_aci); sn = np.array(sonuc_n)
ax[0].semilogy(acilar, sa[:, 0], "o-", label="kapalı çözüm"); ax[0].semilogy(acilar, sa[:, 1], "s-", label="LM sonrası")
ax[0].set_xlabel("düzlemin eğim açısı (derece)"); ax[0].set_ylabel("fx bağıl hata (%)")
ax[0].set_title("3 görüntü, σ = 0,5 px"); ax[0].legend()
ax[1].semilogy(sayilar, sn[:, 0], "o-", label="kapalı çözüm"); ax[1].semilogy(sayilar, sn[:, 1], "s-", label="LM sonrası")
ax[1].set_xlabel("görüntü sayısı"); ax[1].set_title("45°, σ = 0,5 px"); ax[1].legend()
fig.tight_layout(); fig.savefig(CIKTI / "0013_poz_cesitliligi.png", dpi=110); plt.close(fig)


# ================================================================== 7
print("\n=== 7. Kalibrasyon hedefleri (sentetik görüntü, bilinen köşe) ===")


def isle(desen, Hs, boyut=BOYUT, ss=8, arka=150):
    """desen piksel koordinatından (merkez kuralı) sahne pikseline Hs ile, 8x süper örnekleme."""
    S8 = np.array([[ss, 0, (ss - 1) / 2], [0, ss, (ss - 1) / 2], [0, 0, 1.0]])
    buyuk = cv2.warpPerspective(desen, S8 @ Hs, (boyut[0] * ss, boyut[1] * ss),
                                flags=cv2.INTER_LINEAR, borderValue=arka)
    return cv2.resize(buyuk, boyut, interpolation=cv2.INTER_AREA)


def gurultu_ekle(img, rng):
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.7)
    return np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)


def eslesme_hatasi(tespit, dogru):
    d = np.linalg.norm(tespit[:, None, :] - dogru[None, :, :], axis=2)
    return d.min(axis=1)


rng7 = np.random.default_rng(3)
KARE, KENAR = 60, 60
desen = np.full((7 * KARE + 2 * KENAR, 10 * KARE + 2 * KENAR), 255, np.uint8)
for j in range(7):
    for i in range(10):
        if (i + j) % 2 == 0:
            desen[KENAR + j * KARE: KENAR + (j + 1) * KARE, KENAR + i * KARE: KENAR + (i + 1) * KARE] = 0
kose_desen = np.array([[KENAR + (i + 1) * KARE - 0.5, KENAR + (j + 1) * KARE - 0.5]
                       for j in range(6) for i in range(9)])
mm = 25.0 / KARE
M = np.array([[mm, 0, -(KENAR + KARE - 0.5) * mm], [0, mm, -(KENAR + KARE - 0.5) * mm], [0, 0, 1]])
on_hata, son_hata = [], []
for k in range(10):
    rv, t = pozlar[k]
    R = cv2.Rodrigues(rv)[0]
    Hs = K_dogru @ np.c_[R[:, 0], R[:, 1], t] @ M
    img = gurultu_ekle(isle(desen, Hs), rng7)
    dogru = cv2.perspectiveTransform(kose_desen.reshape(-1, 1, 2), Hs).reshape(-1, 2)
    ok, c = cv2.findChessboardCorners(img, DESEN)
    if not ok:
        continue
    on_hata.append(eslesme_hatasi(c.reshape(-1, 2), dogru))
    c2 = cv2.cornerSubPix(img, c.copy(), (11, 11), (-1, -1),
                          (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 1e-3))
    son_hata.append(eslesme_hatasi(c2.reshape(-1, 2), dogru))
    if k == 0:
        ornek_img, ornek_c = img, c2
on_hata, son_hata = np.concatenate(on_hata), np.concatenate(son_hata)
print(f"satranç: {len(on_hata) // 54}/10 görüntüde bulundu. Köşe hatası (px): findChessboardCorners "
      f"ortalama {on_hata.mean():.3f}, en büyük {on_hata.max():.3f}; cornerSubPix sonrası ortalama "
      f"{son_hata.mean():.3f}, en büyük {son_hata.max():.3f}")
# yarısı örtülü satranç ve ChArUco
aru = cv2.aruco
sozluk = aru.getPredefinedDictionary(aru.DICT_4X4_50)
pano = aru.CharucoBoard((10, 7), 0.025, 0.018, sozluk)
ch_desen = pano.generateImage((10 * KARE + 2 * KENAR, 7 * KARE + 2 * KENAR), marginSize=KENAR)
ch_dogru_desen = pano.getChessboardCorners()[:, :2] / 0.025 * KARE + KENAR - 0.5
dedektor = aru.CharucoDetector(pano)
rv, t = pozlar[1]
R = cv2.Rodrigues(rv)[0]
Hs = K_dogru @ np.c_[R[:, 0], R[:, 1], t] @ M
for ad, ortu in (("tam", False), ("sağ yarısı örtülü", True)):
    img_s = gurultu_ekle(isle(desen, Hs), rng7)
    img_c = gurultu_ekle(isle(ch_desen, Hs), rng7)
    if ortu:
        img_s[:, 330:] = 150
        img_c[:, 330:] = 150
    ok, _ = cv2.findChessboardCorners(img_s, DESEN)
    cc, ci, _, _ = dedektor.detectBoard(img_c)
    n_c = 0 if ci is None else len(ci)
    if n_c:
        dogru = cv2.perspectiveTransform(ch_dogru_desen[ci.ravel()].reshape(-1, 1, 2), Hs).reshape(-1, 2)
        h = np.linalg.norm(cc.reshape(-1, 2) - dogru, axis=1)
        print(f"{ad:18s}: satranç bulundu = {ok}; ChArUco {n_c}/54 köşe, kimlikle eşleşmiş hata "
              f"ortalama {h.mean():.3f} px, en büyük {h.max():.3f} px")
    else:
        print(f"{ad:18s}: satranç bulundu = {ok}; ChArUco 0 köşe")
# simetrik nokta ızgarası: görünen merkez ile izdüşen merkez farkı
YAR = 18
nokta_desen = np.full((5 * KARE + 2 * KENAR, 7 * KARE + 2 * KENAR), 255, np.uint8)
merkezler = np.array([[KENAR + KARE / 2 + i * KARE - 0.5, KENAR + KARE / 2 + j * KARE - 0.5]
                      for j in range(5) for i in range(7)])
for (x, y) in merkezler:
    cv2.circle(nokta_desen, (int(round(x * 16)), int(round(y * 16))), YAR * 16, 0, -1, cv2.LINE_AA, shift=4)
for ad, aci in (("paralel (0°)", 0.0), ("eğik (45°)", 45.0)):
    R = cv2.Rodrigues(np.array([np.deg2rad(aci), 0, 0]))[0]
    t = np.array([0, 0, 500.0]) - R @ np.array([4 * 25.0, 3 * 25.0, 0])
    Hs = K_dogru @ np.c_[R[:, 0], R[:, 1], t] @ M
    img = gurultu_ekle(isle(nokta_desen, Hs, arka=255), rng7)
    ok, c = cv2.findCirclesGrid(img, (7, 5), flags=cv2.CALIB_CB_SYMMETRIC_GRID)
    dogru = cv2.perspectiveTransform(merkezler.reshape(-1, 1, 2), Hs).reshape(-1, 2)
    if ok:
        h = eslesme_hatasi(c.reshape(-1, 2), dogru)
        print(f"nokta ızgarası {ad}: bulundu, merkez hatası ortalama {h.mean():.3f} px, en büyük {h.max():.3f} px")
    else:
        print(f"nokta ızgarası {ad}: bulunamadı")


# ================================================================== 8
print("\n=== 8. Gerçek görüntü: OpenCV örneği left01..14 ===")
adlar = [f"left{i:02d}.jpg" for i in range(1, 15) if i != 10]
gri_ler, ham_koseler = [], []
for ad in adlar:
    g = cv2.imread(str(veri_yolu(ad)), cv2.IMREAD_GRAYSCALE)
    ok, c = cv2.findChessboardCorners(g, DESEN)
    if not ok:
        print(ad, "köşe bulunamadı")
        continue
    gri_ler.append(g); ham_koseler.append(c)
n_r = len(ham_koseler)
BOYUT_R = gri_ler[0].shape[::-1]
NESNE_R = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]          # birim kare (kare boyu bilinmiyor)
en_kucuk_kare = min(min(np.linalg.norm(np.diff(c.reshape(6, 9, 2), axis=a), axis=2).min() for a in (0, 1))
                    for c in ham_koseler)
print(f"{n_r} görüntü, {BOYUT_R[0]}x{BOYUT_R[1]}; en küçük kare kenarı görüntüde {en_kucuk_kare:.1f} px")
KRITER_SP = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 1e-3)
for yari in (11, 5):
    kos = [cv2.cornerSubPix(g, c.copy(), (yari, yari), (-1, -1), KRITER_SP) for g, c in zip(gri_ler, ham_koseler)]
    kayma = np.concatenate([np.linalg.norm((a - b).reshape(-1, 2), axis=1) for a, b in zip(kos, ham_koseler)])
    rm, _, _, _, _, _, _, pve = cv2.calibrateCameraExtended([NESNE_R.astype(np.float32)] * n_r, kos, BOYUT_R,
                                                             None, None, flags=cv2.CALIB_FIX_K3)
    print(f"cornerSubPix winSize=({yari},{yari}) (pencere {2 * yari + 1} px): kayma ortalama {kayma.mean():.3f}, "
          f"en büyük {kayma.max():.3f} px; RMS (k3 sabit) {rm:.4f} px; left02 {pve[1, 0]:.3f}, left13 {pve[11, 0]:.3f}")
koseler = [k.reshape(-1, 2).astype(np.float64) for k in kos]       # winSize=(5,5) ile devam
p0_r, K0_r, _ = zincir(NESNE_R, koseler, BOYUT_R)
f_r = lambda p: (proje(p, NESNE_R, n_r) - np.array(koseler)).ravel()
print("kapalı çözüm K =\n", K0_r)
print(f"doğrusal k1, k2 = {p0_r[4]:.4f}, {p0_r[5]:.4f}; başlangıç RMS {rms(f_r(p0_r)):.4f} px")
t0_ = time.perf_counter()
p_r, n_it = lm(f_r, p0_r)
print(f"NumPy LM: {n_it} adım, {time.perf_counter() - t0_:.2f} s, RMS {rms(f_r(p_r)):.6f} px")
nes_r = [NESNE_R.astype(np.float32)] * n_r
gor_r = [k.astype(np.float32).reshape(-1, 1, 2) for k in koseler]
sonuc = {}
for ad, bay in (("5 katsayı", 0), ("k3 sabit", cv2.CALIB_FIX_K3), ("en-boy sabit", cv2.CALIB_FIX_ASPECT_RATIO)):
    out = cv2.calibrateCameraExtended(nes_r, gor_r, BOYUT_R, None, None, flags=bay)
    sonuc[ad] = out
    rmsv, K, D, _, _, sdi, _, pve = out
    print(f"{ad:12s}: RMS {rmsv:.6f} px; fx {K[0, 0]:.3f} ± {sdi[0, 0]:.3f}, fy {K[1, 1]:.3f} ± {sdi[1, 0]:.3f}, "
          f"cx {K[0, 2]:.3f} ± {sdi[2, 0]:.3f}, cy {K[1, 2]:.3f} ± {sdi[3, 0]:.3f}")
    print(f"              D = {D.ravel()}; std = {sdi[4:9, 0]}")
rmsv, K_r, D_r, rv_r, tv_r, _, _, pve = sonuc["5 katsayı"]
print("NumPy LM - OpenCV (5 katsayı):", (p_r[:9] - np.r_[K_r[0, 0], K_r[1, 1], K_r[0, 2], K_r[1, 2], D_r.ravel()]))
# belirsizlik: Cov = s^2 (J^T J)^-1, s^2 = ||r||^2 / (M - P)
J_r, r_r = jacobian(f_r, p_r), f_r(p_r)
s2 = r_r @ r_r / (len(r_r) - len(p_r))
std_r = np.sqrt(s2 * np.diag(np.linalg.inv(J_r.T @ J_r)))
print(f"M = {len(r_r)}, P = {len(p_r)}, sigma_hat = {np.sqrt(s2):.4f} px; NumPy std (fx fy cx cy k1 k2 p1 p2 k3) =",
      std_r[:9])
C_r = np.linalg.inv(J_r.T @ J_r)
print(f"korelasyon: k2-k3 {C_r[5, 8] / np.sqrt(C_r[5, 5] * C_r[8, 8]):.4f}, k1-k2 "
      f"{C_r[4, 5] / np.sqrt(C_r[4, 4] * C_r[5, 5]):.4f}, fx-fy {C_r[0, 1] / np.sqrt(C_r[0, 0] * C_r[1, 1]):.4f}")
print("görünüm başına RMS:", " ".join(f"{a[4:6]}:{e:.3f}" for a, e in zip(adlar, pve.ravel())))
fs = cv2.FileStorage(str(veri_yolu("left_intrinsics.yml")), cv2.FILE_STORAGE_READ)
K_yml = fs.getNode("camera_matrix").mat()
print(f"left_intrinsics.yml: fx = fy = {K_yml[0, 0]:.3f}, RMS {fs.getNode('avg_reprojection_error').real():.4f}, "
      f"kare {fs.getNode('square_size').real():.4f} m, flags {int(fs.getNode('flags').real())}")
# dışarıda bırakma: k3 serbest ve sabit
print("birini dışarıda bırak (12 görüntüyle kalibre et, 13.'yü solvePnP ile yerleştirip RMS ölç):")
for ad, bay in (("5 katsayı", 0), ("k3 sabit", cv2.CALIB_FIX_K3), ("yalnız k1", cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST)):
    egit, test, k3ler = [], [], []
    for i in range(n_r):
        idx = [j for j in range(n_r) if j != i]
        rm, K, D, _, _ = cv2.calibrateCamera([nes_r[j] for j in idx], [gor_r[j] for j in idx], BOYUT_R, None, None, flags=bay)
        ok, rv, tv = cv2.solvePnP(nes_r[i], gor_r[i], K, D)
        ok, rv, tv = cv2.solvePnP(nes_r[i], gor_r[i], K, D, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
        pr, _ = cv2.projectPoints(nes_r[i], rv, tv, K, D)
        egit.append(rm); test.append(np.sqrt(np.mean(np.sum((pr - gor_r[i]).reshape(-1, 2)**2, axis=1))))
        k3ler.append(D.ravel()[4])
    print(f"  {ad:10s}: eğitim RMS ort. {np.mean(egit):.4f}, dışarıdaki RMS ort. {np.mean(test):.4f}, "
          f"en kötü {np.max(test):.4f} px; k3 aralığı [{min(k3ler):.3f}, {max(k3ler):.3f}]")
# görüntü sayısı
rng8 = np.random.default_rng(4)
print("rastgele alt kümeler (her boyut 20 kez, k3 sabit): fx ortalama ± std")
for m in (3, 5, 8, 13):
    fxs = []
    for _ in range(20 if m < 13 else 1):
        idx = rng8.choice(n_r, m, replace=False)
        _, K, _, _, _ = cv2.calibrateCamera([nes_r[j] for j in idx], [gor_r[j] for j in idx], BOYUT_R, None, None,
                                            flags=cv2.CALIB_FIX_K3)
        fxs.append(K[0, 0])
    print(f"  {m:2d} görüntü: fx = {np.mean(fxs):.2f} ± {np.std(fxs):.2f}")

# şekil: tespit edilen köşeler ve artık vektörleri
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
ciz = cv2.cvtColor(gri_ler[0], cv2.COLOR_GRAY2RGB)
cv2.drawChessboardCorners(ciz, DESEN, gor_r[0], True)
ax[0].imshow(ciz); ax[0].set_title(f"{adlar[0]}: 54 köşe (cornerSubPix)"); ax[0].axis("off")
artik = (proje(p_r, NESNE_R, n_r) - np.array(koseler))
tum = np.array(koseler).reshape(-1, 2); a = artik.reshape(-1, 2)
ax[1].quiver(tum[:, 0], tum[:, 1], a[:, 0], a[:, 1], angles="xy", scale_units="xy", scale=1 / 100, width=0.003)
ax[1].set_xlim(0, 640); ax[1].set_ylim(480, 0); ax[1].set_aspect("equal")
ax[1].set_title(f"13 görüntünün artıkları (100 kat büyütülmüş), RMS {rms(artik.ravel()):.3f} px")
fig.tight_layout(); fig.savefig(CIKTI / "0013_gercek_kalibrasyon.png", dpi=110); plt.close(fig)


# ================================================================== 9
print("\n=== 9. Doğrulama ===")


def duzluk(nok):
    """Her satır (9 nokta) ve sütuna (6 nokta) doğru uydur; dik uzaklık RMS."""
    nok = nok.reshape(6, 9, 2)
    e = []
    for grup in list(nok) + list(nok.transpose(1, 0, 2)):
        m = grup - grup.mean(axis=0)
        _, _, Vt = np.linalg.svd(m)
        e.append(m @ Vt[1])
    return np.sqrt(np.mean(np.concatenate(e)**2))


kriter = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 50, 1e-10)
ham, duz = [], []
for k in koseler:
    ham.append(duzluk(k))
    duz.append(duzluk(cv2.undistortPoints(k.reshape(-1, 1, 2), K_r, D_r, P=K_r, criteria=kriter).reshape(-1, 2)))
print(f"düz çizgi testi (satır ve sütunlara doğru): ham köşe RMS {np.mean(ham):.3f} px, "
      f"düzeltilmiş {np.mean(duz):.3f} px; en kötü görüntü {np.max(duz):.3f} px")

# bilinen uzunluk: 4 dış köşeden poz, iç köşeleri düzleme geri izdüşür, kare kenarını ölç
dis4 = [0, 8, 45, 53]


def uzunluk_testi(K, D):
    kenar, konum = [], []
    for k in koseler:
        ok, rv, tv = cv2.solvePnP(NESNE_R[dis4].astype(np.float32), k[dis4].astype(np.float32), K, D,
                                  flags=cv2.SOLVEPNP_IPPE)
        R = cv2.Rodrigues(rv)[0]
        xn = cv2.undistortPoints(k.reshape(-1, 1, 2), K, D, criteria=kriter).reshape(-1, 2)
        isin = np.c_[xn, np.ones(len(xn))]                   # kamera ışınları
        # düzlem: n . X = n . t,  n = R e3 ; ışın X = s * isin
        nrm = R[:, 2]
        s = (nrm @ tv.ravel()) / (isin @ nrm)
        Xc = isin * s[:, None]
        Xd = (Xc - tv.ravel()) @ R                            # tahta koordinatı (birim kare)
        konum.append(np.linalg.norm(Xd[:, :2] - NESNE_R[:, :2], axis=1))
        g = Xd[:, :2].reshape(6, 9, 2)
        kenar += list(np.linalg.norm(np.diff(g, axis=1), axis=2).ravel())
        kenar += list(np.linalg.norm(np.diff(g, axis=0), axis=2).ravel())
    return np.array(kenar), np.concatenate(konum)


for ad, (K, D) in (("kalibre K, D", (K_r, D_r)), ("bozulma yok sayılırsa", (K_r, np.zeros(5)))):
    kenar, konum = uzunluk_testi(K, D)
    print(f"bilinen uzunluk ({ad:22s}): kare kenarı {kenar.mean():.4f} ± {kenar.std():.4f} kare "
          f"(25 mm ise {25 * kenar.mean():.2f} ± {25 * kenar.std():.2f} mm); konum hatası RMS "
          f"{np.sqrt(np.mean(konum**2)):.4f} kare")
# odak değişimi: gerçek odak değişti, eski K ile çalışıyoruz (otomatik odak / zoom)
tz0 = None
for olcek in (1.0, 1.005, 1.01, 1.02):
    K2 = K_r.copy(); K2[0, 0] *= olcek; K2[1, 1] *= olcek
    e, tz = [], []
    for i in range(n_r):
        ok, rv, tv = cv2.solvePnP(nes_r[i], gor_r[i], K2, D_r)
        pr, _ = cv2.projectPoints(nes_r[i], rv, tv, K2, D_r)
        e.append(np.sum((pr - gor_r[i]).reshape(-1, 2)**2, axis=1)); tz.append(tv[2, 0])
    tz0 = np.array(tz) if tz0 is None else tz0
    print(f"odak x{olcek:.3f}: poz yeniden kestirilince RMS {np.sqrt(np.mean(np.concatenate(e))):.4f} px; "
          f"kestirilen uzaklık oranı {np.mean(np.array(tz) / tz0):.4f}; poz sabit olsaydı 300 px uzaktaki nokta "
          f"{300 * (olcek - 1):.1f} px kayardı")

# ================================================================== özet
print("\n=== Doğrulama özeti (eşikler) ===")
std_cv = sonuc["5 katsayı"][5][:9, 0]
denetim = [
    ("Zhang kapalı çözüm, gürültüsüz: max |K - K_doğru| / fx", np.abs(Kz - K_dogru).max() / 820, 1e-9),
    ("Elle örnek: max |K_EkB - K|", np.abs(K_from_b(b_dogru) - K0).max(), 1e-9),
    ("Sentetik: |RMS_NumPyLM - RMS_OpenCV| (px)", abs(iz_lm[-1] - rms_cv), 1e-5),
    ("Sentetik: max |fx, fy, cx, cy farkı| NumPy LM - OpenCV (px)",
     np.abs(p_lm[:4] - np.r_[K_cv[0, 0], K_cv[1, 1], K_cv[0, 2], K_cv[1, 2]]).max(), 1e-2),
    ("Gerçek: RMS yeniden projeksiyon (px)", sonuc["5 katsayı"][0], 0.5),
    ("Gerçek: max |K farkı| NumPy LM - OpenCV (px)",
     np.abs(p_r[:4] - np.r_[K_r[0, 0], K_r[1, 1], K_r[0, 2], K_r[1, 2]]).max(), 1e-2),
    ("Gerçek: max bağıl std farkı NumPy - OpenCV", np.max(np.abs(std_r[:9] - std_cv) / std_cv), 1e-2),
]
for ad, deger, esik in denetim:
    print(f"{ad}: {deger:.2e} < {esik:.0e}  {'GEÇTİ' if deger < esik else 'KALDI'}")
print("\nPNG: 0013_lm_yakinsama.png, 0013_poz_cesitliligi.png, 0013_gercek_kalibrasyon.png")
```

Gerçek çıktı (bu makine; süreler makineye özgüdür, diğer sayılar her çalıştırmada aynıdır):

```
OpenCV 5.1.0, NumPy 2.5.5

=== 1. Elle örnek ===
H = K[r1 r2 t] =
 [[200.   60.  300. ]
 [  0.  208.  300. ]
 [  0.    0.6   5. ]]
H / H33 =
 [[40.   12.   60.  ]
 [ 0.   41.6  60.  ]
 [ 0.    0.12  1.  ]]
v12 = [ 480.  1664.     0.     4.8    0.     0. ]  v12.b = 1.8e-14
v11 - v22 = [ 1456.      -998.4    -1730.56      -2.88      -9.984     -0.0144]  (v11-v22).b = -1.2e-13
Ek B ile b'den K =
 [[200.  -0. 100.]
 [  0. 200.  80.]
 [  0.   0.   1.]]
1/mu = 1/||K^-1 h1|| = 5.0
R =
 [[ 1.   0.   0. ]
 [ 0.   0.8 -0.6]
 [ 0.   0.6  0.8]] 
t = [-1.  -0.5  5. ]
Q (ölçekli dönme) için en yakın dönme =
 [[ 0.995037 -0.099504  0.      ]
 [ 0.099504  0.995037  0.      ]
 [ 0.        0.        1.      ]]
GN: delta = 0.5000, F: 0.50000 -> 0.03125, tahmin edilen azalma 0.50000, rho = 0.9375
LM lambda=1: delta = 0.2500, F: 0.50000 -> 0.09570, tahmin edilen azalma 0.37500, rho = 1.0781

=== 2. Sentetik veri ve homografi ===
görüntü 1: |H_DLT - H_doğru| / |H| = 2.75e-16  (gürültüsüz, bozulmasız)

=== 3. Zhang kapalı çözümü ===
gürültüsüz, bozulmasız: K =
 [[820.   0. 330.]
 [  0. 810. 245.]
 [  0.   0.   1.]]
en büyük bağıl hata 1.25e-15; V tekil değerleri (normalleştirilmiş) [0.000025 0.00002  0.000011 0.000008 0.000003 0.      ]
V koşul sayısı s1/s5: ham piksel 2.58e+03, normalleştirilmiş 7.88e+00
sigma = 0.5 px: K (normalleştirilmiş) =
 [[823.689464  -2.779016 329.358641]
 [  0.       813.761915 241.043972]
 [  0.         0.         1.      ]]
sigma = 0.5 px: K (ham piksel) =
 [[823.738164  -2.77809  329.394992]
 [  0.       813.810352 241.072707]
 [  0.         0.         1.      ]]
görüntü 1: ||Q^T Q - I||_F = 9.97e-03, det Q = 0.993017, ||K^-1 h1|| / ||K^-1 h2|| = 1.003510
           ||R^T R - I||_F = 5.50e-16, det R = 1.000000, açı farkı R ile doğru = 0.7117 derece
           t = [ 27.626228 -37.955688 676.355482], doğru t = [ 27.515556 -41.220721 675.4848  ]

=== 4. Bozulma: doğrusal en küçük kareler ===
bozulmalı veride kapalı çözüm K =
 [[783.989267  -5.565103 346.441796]
 [  0.       768.40998  187.603504]
 [  0.         0.         1.      ]]
doğrusal k1, k2 = -0.13737, 0.76533  (doğru -0.28, 0.1)
RMS: kapalı çözüm (k = 0) 4.940 px, k eklenince 4.874 px
aynı formül doğru K ve doğru pozlarla: k1, k2 = [-0.282871  0.16013 ]

=== 5. Levenberg-Marquardt ===
J boyutu (1080, 68), cond(J^T J) = 7.91e+09
 lambda     cos(GN)   cos(-D^-1 g)   |delta|
   1e-06    0.9986       0.0578    1.255e+02
   1e-03    0.4318       0.0803    4.671e+01
   1e-01    0.2291       0.1995    2.133e+01
   1e+01    0.0668       0.9890    1.358e+00
   1e+03    0.0553       1.0000    1.700e-02
   1e+06    0.0552       1.0000    1.705e-05
LM adımları:
    1  RMS=1.138856 px  lambda=1.0e-03  rho= 0.9551  ret=0  |delta|=4.67e+01
    2  RMS=0.463056 px  lambda=1.0e-04  rho= 0.9946  ret=0  |delta|=6.30e+01
    3  RMS=0.430858 px  lambda=1.0e-05  rho= 0.8830  ret=0  |delta|=6.00e+01
    4  RMS=0.419211 px  lambda=1.0e-06  rho= 0.5667  ret=0  |delta|=7.69e+01
    5  RMS=0.409989 px  lambda=1.0e-07  rho= 0.9986  ret=0  |delta|=1.06e+01
    6  RMS=0.409971 px  lambda=1.0e-08  rho= 1.0009  ret=0  |delta|=3.94e-01
    7  RMS=0.409971 px  lambda=1.0e-09  rho= 1.0015  ret=0  |delta|=5.31e-03
    8  RMS=0.409971 px  lambda=1.0e-10  rho= 0.9689  ret=0  |delta|=1.20e-02
    9  RMS=0.409971 px  lambda=1.0e-11  rho= 0.9485  ret=0  |delta|=5.29e-04
   10  RMS=0.409971 px  lambda=1.0e-12  rho= 1.0029  ret=0  |delta|=4.44e-04
   11  RMS=0.409971 px  lambda=1.0e-12  rho= 0.9096  ret=0  |delta|=2.96e-05
   12  RMS=0.409971 px  lambda=1.0e-11  rho= 0.3270  ret=1  |delta|=5.41e-05
LM: 12 adım, 0.88 s, RMS 0.409971 px
GN (lambda = 0): 50 adım, RMS 0.437847 px
ölçekli gradyan inişi: 200 adım, RMS 0.632726 px
kötü başlangıç (f = 400, k = 0), RMS 83.4 px: LM 14 adım RMS 0.409971; GN 30 adım RMS 0.413563, en büyük ara RMS 83.4
cv2.calibrateCamera (k3 sabit) RMS = 0.409971 px; NumPy LM RMS = 0.409971 px
             fx        fy        cx        cy        k1        k2        p1         p2         k3
doğru      820.0000  810.0000  330.0000  245.0000  -0.28000   0.10000   0.00100  -0.00050   0.00000
NumPy LM   821.2028  810.8732  335.8908  245.8746  -0.27151   0.05511   0.00137  -0.00069   0.00000
OpenCV     821.2030  810.8734  335.8908  245.8747  -0.27151   0.05511   0.00137  -0.00069   0.00000
LM, k3 de  820.7642  810.3896  335.9745  245.9162  -0.24291  -0.44032   0.00129  -0.00063   2.40902
OpenCV 5k  820.7644  810.3898  335.9746  245.9163  -0.24291  -0.44034   0.00129  -0.00063   2.40910
k3 serbest: NumPy LM RMS 0.409721 px, OpenCV RMS 0.409720 px
OpenCV initCameraMatrix2D başlangıcı =
 [[845.2935   0.     319.5   ]
 [  0.     845.2935 239.5   ]
 [  0.       0.       1.    ]]

=== 6. Poz çeşitliliği ve dejenere durum ===
3 görüntü, sigma = 0.5 px, 50 deneme. açı: fx bağıl hata % (kapalı / LM), |cx hata| px (kapalı / LM), başarısız
   5°:  40.963 / 26.531     20.45 /  13.01   8
  15°:   6.449 /  6.160     10.17 /   8.31   2
  30°:   2.951 /  1.770     10.80 /   5.32   0
  45°:   1.510 /  1.176      8.12 /   4.34   0
  60°:   1.453 /  0.948      8.82 /   4.95   1
  75°:   0.891 /  0.697      9.86 /   4.75   1
45°, görüntü sayısı (n = 2'de gamma = 0 satırı eklenir):
  n =  2:   2.283 /  2.194     15.74 /  15.57   3
  n =  3:   2.670 /  1.175      9.92 /   4.83   0
  n =  5:   0.929 /  0.671      3.76 /   2.49   0
  n = 10:   0.437 /  0.359      2.19 /   1.57   0
  n = 15:   0.363 /  0.271      1.82 /   1.33   0
paralel 3 düzlem, gürültüsüz: V'nin tekil değerleri = [4.95e+00 4.32e+00 9.24e-16 2.30e-16 9.96e-17 3.84e-18]
farklı yönlü 3 düzlem, gürültüsüz: V'nin tekil değerleri = [1.32e-05 1.07e-05 4.06e-06 2.31e-06 4.79e-07 1.55e-21]
kapsama (10 görüntü, sigma = 0.3 px, 20 deneme): sol üst köşe pikselinde bozulma hatası (px)
  merkez  : köşelerin en uzak yarıçapı    83 px (görüntü köşesi 410 px); hata 5 katsayı   44.80 px, k3 sabit  57.76 px (medyan)
  yayılmış: köşelerin en uzak yarıçapı   258 px (görüntü köşesi 410 px); hata 5 katsayı   11.34 px, k3 sabit   5.26 px (medyan)

=== 7. Kalibrasyon hedefleri (sentetik görüntü, bilinen köşe) ===
satranç: 10/10 görüntüde bulundu. Köşe hatası (px): findChessboardCorners ortalama 0.056, en büyük 0.188; cornerSubPix sonrası ortalama 0.023, en büyük 0.054
tam               : satranç bulundu = True; ChArUco 54/54 köşe, kimlikle eşleşmiş hata ortalama 0.056 px, en büyük 0.309 px
sağ yarısı örtülü : satranç bulundu = False; ChArUco 34/54 köşe, kimlikle eşleşmiş hata ortalama 0.072 px, en büyük 0.381 px
nokta ızgarası paralel (0°): bulundu, merkez hatası ortalama 0.019 px, en büyük 0.035 px
nokta ızgarası eğik (45°): bulundu, merkez hatası ortalama 0.131 px, en büyük 0.164 px

=== 8. Gerçek görüntü: OpenCV örneği left01..14 ===
13 görüntü, 640x480; en küçük kare kenarı görüntüde 21.8 px
cornerSubPix winSize=(11,11) (pencere 23 px): kayma ortalama 0.306, en büyük 6.636 px; RMS (k3 sabit) 0.4089 px; left02 1.220, left13 0.464
cornerSubPix winSize=(5,5) (pencere 11 px): kayma ortalama 0.224, en büyük 1.210 px; RMS (k3 sabit) 0.1957 px; left02 0.172, left13 0.192
kapalı çözüm K =
 [[533.697767  -2.341309 350.72707 ]
 [  0.       535.060417 234.465564]
 [  0.         0.         1.      ]]
doğrusal k1, k2 = 0.1272, -0.8523; başlangıç RMS 2.9290 px
NumPy LM: 8 adım, 1.24 s, RMS 0.195431 px
5 katsayı   : RMS 0.195431 px; fx 532.827 ± 0.438, fy 532.946 ± 0.459, cx 342.487 ± 0.462, cy 233.856 ± 0.510
              D = [-0.280881  0.025172  0.001217 -0.000135  0.163447]; std = [0.005426 0.041582 0.000112 0.00014  0.088741]
k3 sabit    : RMS 0.195682 px; fx 533.091 ± 0.414, fy 533.216 ± 0.435, cx 342.487 ± 0.463, cy 233.870 ± 0.511
              D = [-0.289987  0.100368  0.00121  -0.000155  0.      ]; std = [0.002226 0.00777  0.000112 0.00014  0.      ]
en-boy sabit: RMS 0.195554 px; fx 532.757 ± 0.000, fy 532.757 ± 0.435, cx 342.482 ± 0.462, cy 233.743 ± 0.502
              D = [-0.280373  0.022387  0.001247 -0.000183  0.166979]; std = [0.005404 0.041431 0.000109 0.000136 0.088413]
NumPy LM - OpenCV (5 katsayı): [-0.       -0.        0.000001  0.        0.        0.        0.
  0.       -0.      ]
M = 1404, P = 87, sigma_hat = 0.1427 px; NumPy std (fx fy cx cy k1 k2 p1 p2 k3) = [0.437923 0.458804 0.462061 0.509661 0.005426 0.041582 0.000112 0.00014
 0.088741]
korelasyon: k2-k3 -0.9825, k1-k2 -0.9664, fx-fy 0.9800
görünüm başına RMS: 01:0.189 02:0.171 03:0.207 04:0.196 05:0.206 06:0.176 07:0.197 08:0.256 09:0.198 11:0.163 12:0.202 13:0.191 14:0.172
left_intrinsics.yml: fx = fy = 535.916, RMS 0.3926, kare 0.0250 m, flags 2
birini dışarıda bırak (12 görüntüyle kalibre et, 13.'yü solvePnP ile yerleştirip RMS ölç):
  5 katsayı : eğitim RMS ort. 0.1952, dışarıdaki RMS ort. 0.1997, en kötü 0.2672 px; k3 aralığı [0.113, 0.286]
  k3 sabit  : eğitim RMS ort. 0.1955, dışarıdaki RMS ort. 0.1998, en kötü 0.2664 px; k3 aralığı [0.000, 0.000]
  yalnız k1 : eğitim RMS ort. 0.2176, dışarıdaki RMS ort. 0.2255, en kötü 0.3048 px; k3 aralığı [0.000, 0.000]
rastgele alt kümeler (her boyut 20 kez, k3 sabit): fx ortalama ± std
   3 görüntü: fx = 534.57 ± 9.12
   5 görüntü: fx = 533.47 ± 1.21
   8 görüntü: fx = 533.03 ± 0.39
  13 görüntü: fx = 533.09 ± 0.00

=== 9. Doğrulama ===
düz çizgi testi (satır ve sütunlara doğru): ham köşe RMS 0.662 px, düzeltilmiş 0.098 px; en kötü görüntü 0.149 px
bilinen uzunluk (kalibre K, D          ): kare kenarı 1.0006 ± 0.0046 kare (25 mm ise 25.02 ± 0.11 mm); konum hatası RMS 0.0086 kare
bilinen uzunluk (bozulma yok sayılırsa ): kare kenarı 1.0106 ± 0.0280 kare (25 mm ise 25.27 ± 0.70 mm); konum hatası RMS 0.0858 kare
odak x1.000: poz yeniden kestirilince RMS 0.1954 px; kestirilen uzaklık oranı 1.0000; poz sabit olsaydı 300 px uzaktaki nokta 0.0 px kayardı
odak x1.005: poz yeniden kestirilince RMS 0.1988 px; kestirilen uzaklık oranı 1.0050; poz sabit olsaydı 300 px uzaktaki nokta 1.5 px kayardı
odak x1.010: poz yeniden kestirilince RMS 0.2086 px; kestirilen uzaklık oranı 1.0099; poz sabit olsaydı 300 px uzaktaki nokta 3.0 px kayardı
odak x1.020: poz yeniden kestirilince RMS 0.2432 px; kestirilen uzaklık oranı 1.0199; poz sabit olsaydı 300 px uzaktaki nokta 6.0 px kayardı

=== Doğrulama özeti (eşikler) ===
Zhang kapalı çözüm, gürültüsüz: max |K - K_doğru| / fx: 1.25e-15 < 1e-09  GEÇTİ
Elle örnek: max |K_EkB - K|: 0.00e+00 < 1e-09  GEÇTİ
Sentetik: |RMS_NumPyLM - RMS_OpenCV| (px): 4.32e-09 < 1e-05  GEÇTİ
Sentetik: max |fx, fy, cx, cy farkı| NumPy LM - OpenCV (px): 1.92e-04 < 1e-02  GEÇTİ
Gerçek: RMS yeniden projeksiyon (px): 1.95e-01 < 5e-01  GEÇTİ
Gerçek: max |K farkı| NumPy LM - OpenCV (px): 5.62e-07 < 1e-02  GEÇTİ
Gerçek: max bağıl std farkı NumPy - OpenCV: 1.81e-08 < 1e-02  GEÇTİ

PNG: 0013_lm_yakinsama.png, 0013_poz_cesitliligi.png, 0013_gercek_kalibrasyon.png
```

Müfredattaki doğrulamaların sonucu (özetteki eşikler):

- NumPy ile Zhang kapalı çözümü, sentetik veri: gürültüsüz *K* hatası 1,25×10⁻¹⁵ (eşik 10⁻⁹), geçti. Elle örnekte *K* tam.
- NumPy LM ile `cv2.calibrateCamera`, sentetik veri: RMS farkı 4,3×10⁻⁹ px (eşik 10⁻⁵); *K* farkı 1,9×10⁻⁴ px (eşik 10⁻²), geçti.
- `cv2.calibrateCamera` ile OpenCV örnek görüntülerinde kalibrasyon: RMS 0,1954 px (eşik 0,5 px), geçti. Kendi LM'imiz OpenCV'ye 5,6×10⁻⁷ px; standart sapmalar 1,8×10⁻⁸ bağıl farkla eşit.

![Bulunan satranç köşeleri ve 13 görüntünün yeniden projeksiyon artıkları](gorsel/k5-sek-06.png)

*Şekil 6. Sol: `left01.jpg`'de bulunan 54 köşe. Sağ: 13 görüntünün bütün artık vektörleri, 100 kat büyütülmüş. Desensiz, yönsüz bir bulut: model sistematik hata bırakmamıştır. Köşeler görüntünün sol kenarına ve dört köşesine ulaşmaz; oralarda bozulma ekstrapolasyondur (bölüm 12).*

### Sık yapılan hatalar

**Hata 1: cornerSubPix penceresini kareden büyük seçmek.** Belirti: bir iki görüntünün görünüm başına hatası diğerlerinin 2-6 katıdır (`left02` 1,22 px, `left13` 0,46 px); RMS "makul" görünür. Neden: `winSize=(11, 11)` 23 piksellik penceredir; uzak ya da eğik görüntüde kare 21,8 pikseldir ve pencere komşu köşeye taşar. Örnek veride köşeler 6,6 piksele kadar kayar; `left02` 1,22 px, toplam RMS 0,409 px. `(5, 5)` ile 0,172 px ve 0,196 px. OpenCV'nin kendi `left_intrinsics.yml` dosyasında da `left02` 1,18 px'tir: aynı belirti. Düzeltme: 2*w* + 1'i en küçük kare kenarından belirgin küçük seç; görünüm başına hatayı her zaman yazdır.

**Hata 2: Düşük RMS için k3'ü serbest bırakmak.** Belirti: RMS biraz düşer; ama *k*₂, *k*₃ büyük ve zıt işaretlidir, her kalibrasyonda farklı çıkar; görüntü kenarında düzeltme bozulur. Neden: *r*⁴ ve *r*⁶ görülen aralıkta neredeyse aynı fonksiyondur (korelasyon −0,98). Gerçek veride *k*₃ RMS'i 0,00025 px düşürür, dışarıdaki hatayı hiç düşürmez, *k*₂ belirsizliğini 5 kat artırır. Düzeltme: `CALIB_FIX_K3` ile başla; *k*₃'ü yalnız geniş açıda, kapsama tam ve dışarıdaki hata düşüyorsa serbest bırak.

**Hata 3: Hedefi hep aynı yönde tutmak.** Belirti: *f* ya da ana nokta saçma çıkar; kapalı çözümde karekök altı negatif olur; tekrarlanan kalibrasyonlar çok farklı sonuç verir. Neden: paralel düzlemler yeni kısıt vermez (ZH Önerme 1). 5° eğimli 3 görüntüde 50 denemenin 8'i başarısız, kalanlarda *f*ₓ hatası %27. Düzeltme: hedefi farklı eksenlerde 30°-60° eğ; en az 10 görüntü al.

**Hata 4: Hedefi yalnız görüntünün ortasında tutmak.** Belirti: merkezde düzeltme iyi, köşelerde düz çizgiler eğri kalır. Neden: bozulma polinomu yalnız köşelerin bulunduğu yarıçapta sınanır. Sentetik deneyde köşeler 83 px yarıçapta toplanınca görüntü köşesinde hata 44,8 px. Düzeltme: hedefi görüntünün dört köşesine ve kenarlarına götür; tahta sığmıyorsa ChArUco kullan.

**Hata 5: Kalibrasyondan sonra odak ya da zoom değiştirmek.** Belirti: yeniden projeksiyon hatası düşük, ama ölçülen uzaklıklar sabit bir oranla yanlış. Neden: *f* ile *Z* birlikte ölçeklenince izdüşüm değişmez. %1 odak kayması RMS'i 0,195'ten 0,209 px'e çıkarır, uzaklığı %1 kaydırır. Düzeltme: otomatik odağı kilitle; her zoom değeri için ayrı *K*; kurulumdan sonra bilinen uzunluk testi.

**Hata 6: Kapalı çözümün Q'sunu dönme sanmak.** Belirti: pozdan hesaplanan açılar biraz tutarsız; det 1'den farklı; LM başlangıcında garip sıçrama. Neden: gürültüde *Q* = [*r*₁ *r*₂ *r*₁×*r*₂] dik değildir (`‖Q^T Q − I‖_F ≈ 10^(−2)`). Düzeltme: *R* = *U* diag(1, 1, det *UV*ᵀ)*V*ᵀ. Ayrıca `t_z < 0` ise *H*'nin işaretini çevir.

**Hata 7: Kare boyunu K'yı belirler sanmak.** Belirti: kare boyunu milimetre yerine metre girince *K*'nın değişmesini beklemek ya da ölçümdeki hatayı *K*'da aramak. Neden: nesne noktalarını *κ* ile ölçeklemek, *t*'yi *κ* ile ölçekler; izdüşüm *K*(*RX* + *t*) homojen olduğu için aynı kalır. *K* ve bozulma kare boyundan bağımsızdır; yalnız *t* ve ölçülen uzunluklar ölçeklenir. Düzeltme: kare boyunu kumpasla ölç ve doğru birimle gir; ölçüm hatasını bilinen uzunluk testiyle ara.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Düzlem hedefin her görüntüsü iç parametreler hakkında neden yalnız iki denklem verir?

a) *B* simetrik olduğu için denklemlerin yarısı tekrar eder

b) Homografi 8 serbestliklidir; bunun 6'sı o görüntünün dönme ve ötelemesine gider

c) Satranç tahtası iki boyutludur; her boyut bir denklem verir

d) SVD yalnız iki tekil vektör döndürür

**Soru 2.** Hedefi hep kameraya paralel tutup yalnız kendi düzleminde döndürerek 10 görüntü aldın. Sonuç?

a) 10 görüntü 20 denklem verir; kalibrasyon çok iyidir

b) Yalnız ana nokta bulunamaz; odak uzaklığı doğrudur

c) Bozulma katsayıları bulunamaz; *K* doğrudur

d) Yeni görüntüler yeni kısıt vermez; *V*'nin rütbesi 2'de kalır ve *K* bulunamaz

**Soru 3.** LM'de *λ* çok büyük seçilirse adım neye benzer?

a) Adımı yaklaşık 1/*λ* olan, her parametreyi 1/(*J*ᵀ*J*)ⱼⱼ ile ölçekleyen gradyan inişine

b) Gauss-Newton adımına

c) Newton adımına (gerçek Hessian ile)

d) Rastgele bir yöne; *λ* yönü bozar

**Soru 4.** Kapalı çözümden *Q* = [*r*₁ *r*₂ *r*₁×*r*₂] bulundu; det *Q* = 0,993. Ne yapılır?

a) Her sütunu ayrı ayrı birim boya getir

b) *Q*'yu `det Q^(1/3)`'e böl

c) *Q* = *USV*ᵀ yaz; *R* = *U* diag(1, 1, det *UV*ᵀ) *V*ᵀ al

d) Hiçbir şey; LM nasıl olsa düzeltir, *Q*'yu doğrudan kullan

**Soru 5.** Gerçek veride *k*₃ serbest: RMS 0,195431; *k*₃ sabit: 0,195682. Dışarıdaki hata 0,1997 ve 0,1998. *k*₂ std 0,042 ve 0,0078. Hangisi seçilir?

a) *k*₃ serbest; RMS daha düşük

b) *k*₃ sabit; yeni veride fark yok, belirsizlik 5 kat az

c) İkisi de yanlış; yalnız *k*₁ kullanılmalı

d) Fark etmez; iki model aynı parametreleri verir

### Kendin yap

1. **Ek B'yi tersten doğrula.** *f*ₓ = 500, `f_y = 400`, *s* = 2, *c*ₓ = 300, `c_y = 200` seç. (a) Bölüm 5 formülleriyle *B*'yi hesapla ve rastgele bir *ν* = 7 ile çarp. (b) Ek B formüllerini uygula; beş parametreyi geri bul. (c) `B_11 B_22 − B_12^2 = ν^2/(f_x^2 f_y^2)` eşitliğini sayıyla denetle. **Cevap:** (a) *B*₁₁ = 1/500² = 4×10⁻⁶; *B*₁₂ = −2/(500²·400) = −2×10⁻⁸; *B*₂₂ = 4/(500²·400²) + 1/400² = 10⁻¹⁰ + 6,25×10⁻⁶ = 6,2501×10⁻⁶. `q = s c_y − c_x f_y = 400 − 120000 = −119600`; *B*₁₃ = *q*/(500²·400) = −1,196×10⁻³; *B*₂₃ = −2*q*/(500²·400²) − 200/400² = 5,98×10⁻⁶ − 1,25×10⁻³ = −1,24402×10⁻³; *B*₃₃ = *q*²/(500²·400²) + 200²/400² + 1 = 0,357604 + 0,25 + 1 = 1,607604. Hepsi 7 ile çarpılır. (c) *B*₁₁*B*₂₂ − *B*₁₂² = 49·(4×10⁻⁶·6,2501×10⁻⁶ − 4×10⁻¹⁶) = 49·2,5×10⁻¹¹ = 1,225×10⁻⁹; `ν^2/(f_x^2 f_y^2) = 49/(4×10^10) = 1,225×10^(−9)`. Eşit. (b) `K_from_b(7*b)` beş parametreyi makine duyarlığında verir; elle: *B*₁₂*B*₁₃ − *B*₁₁*B*₂₃ = 49 (2,392×10⁻¹¹ + 4,97608×10⁻⁹) = 49·5×10⁻⁹; `c_y = 5×10^(−9)/2,5×10^(−11) = 200`. Diğerleri aynı yoldan çıkar: *ν* = 7, *f*ₓ = √(7/(2,8×10⁻⁵)) = 500.
2. **İki görüntüyle kalibrasyon.** Kodun `deneme` fonksiyonunu *n* = 2 için `carpiklik_sifir=False` ile çalıştır. Ne olur? Sonra çarpıklık satırıyla dene. Neden iki görüntü 3'ten kötü değil gibi görünüyor (kapalı çözümde %2,28 ve %2,67)? **Cevap:** Satır olmadan *V* 4×6'dır; boş uzayı en az 2 boyutludur. SVD'nin son sağ tekil vektörü bu uzayda keyfi bir yöndür; *B* çoğu zaman pozitif tanımlı çıkmaz ve karekök altı negatif olur. Bu makinede (tohum 1, 45°, *σ* = 0,5 px) 50 denemenin 35'i başarısız oldu; kalan 15'te *f*ₓ hatası ortalama %17,4. Satırla *V* 5×6 olur ve genel durumda tek çözüm verir. Kodun çıktısında *n* = 2: kapalı çözüm %2,28, LM %2,19, 50 denemenin 3'ü başarısız. *n* = 3'te kapalı çözüm %2,67'dir, çünkü orada *s* serbesttir ve gürültü *s*'yi de bozar; *n* = 2'de *s* = 0 bilgisi bedavaya eklenmiştir. LM sonrası (çarpıklık her ikisinde 0) *n* = 3 belirgin biçimde iyidir: %1,18 ve %2,19.
3. **Pencere boyu deneyi.** Gerçek görüntülerde `cornerSubPix`'i `winSize` = 3, 5, 7, 11 ile çalıştır. Her biri için `CALIB_FIX_K3` ile RMS, *f*ₓ ve `left02`, `left13`'ün görünüm başına hatasını yaz. Hangi pencere seçilir? **Cevap:** Bu makinede ölçülen (RMS / *f*ₓ / left02 / left13): 3 → 0,231 / 532,87 / 0,207 / 0,222; 5 → 0,1957 / 533,09 / 0,172 / 0,192; 7 → 0,1833 / 533,13 / 0,165 / 0,173; 11 → 0,4089 / 536,46 / 1,220 / 0,464. Çok küçük pencere az piksel görür; gürültüye duyarlıdır. 11, en küçük kareyi (21,8 px) aşar ve komşu köşeyi görür. 5 ve 7 güvenli aralıktadır; 7 bu veride en iyisidir. Kural: 2*w* + 1 en küçük kare kenarının yarısı ile yaklaşık %70'i arasında olsun (burada 10,9-15,3 px); *w* = 7 (15 px) bu aralığın üst sınırındadır.

**Medium yazısı fikri.** Başlık: "Aynı 13 görüntü, yarı yarıya hata: bir cornerSubPix penceresinin hikâyesi". Şekiller: (1) Şekil 1'deki *H* = *K*[*r*₁ *r*₂ *t*] çizimi; (2) `left02`'de 11 ve 5 pencereyle bulunan köşeler; (3) artık vektör bulutu. Ana fikir: RMS bir özet sayıdır; görünüm başına hata ve doğrulama testi olmadan kalibrasyona güvenme.

## Cevaplar

### Konu 1: SIFT: ölçek uzayı ve tanımlayıcı

#### Önce hatırla

**Soru 1.** Yapı tensörü *M* sabit boyutlu bir pencerede toplanır. Pencere piksel cinsinden sabit kalır. Görüntü *c* kat ölçeklenince pencere sahnede başka büyüklükte bir bölgeyi kapsar; *M*'nin içeriği değişir. Ders 0006'da ölçek 0,5'te tekrarlanabilirlik aynı *σ* ile 0,612'ye düştü; *σ*'lar ölçeklenince bile 0,848 kaldı, 1'e ulaşmadı. Çözüm, ölçeği de noktayla birlikte kestirmektir. Bu ders bunu yapar.

**Soru 2.** İki Gauss'un konvolüsyonu Gauss'tur; varyanslar toplanır: *σ*₁² + *σ*² = *σ*₂². O hâlde *σ* = √(2,0159² − 1,6²) = √(4,0638 − 2,56) = √(1,5038) = 1,2263. SIFT piramidi her katmanı bir öncekinden bu kuralla üretir (Bölüm 3). Kod aynı sayıyı yazar: `ek sigma ... 1.2263`.

**Soru 3.** Kenar: değişim yalnız bir yönde büyüktür. Harris özdeğerleri ayrı ayrı bulmaz; det *M* = *λ*₁*λ*₂ ve tr *M* = *λ*₁ + *λ*₂ ile çalışır. SIFT'in kenar elemesi aynı numarayı DoG'nin Hessian'ı üzerinde yapar (Bölüm 8). Fark: Harris gradyanların ikinci momentini, SIFT ise yanıt yüzeyinin eğriliğini ölçer.

#### Kendini sına

**Soru 1: c)** Doğru: `σ*^2 = (γ/(4 − γ))s_0^2 = s_0^2` (Bölüm 1). "Tepe yok" *γ* = 0 içindir. 5/√2, *γ* = 4/3'e karşılık gelir: (4/3)/(8/3) = 1/2.

**Soru 2: b)** Doğru: uç değer *s* = 4 DoG katmanında aranır; her birinin altı ve üstü gerekir: *s* + 2 = 6 DoG, *s* + 3 = 7 Gauss (LOWE s. 7; Bölüm 3). 6 Gauss ve 5 DoG *s* = 3 içindir.

**Soru 3: d)** Doğru: tr = −33, det = 90; 1089/90 = 12,1. Koşul tr²/det < (*r* + 1)²/*r* = 12,1 sağlanmaz; OpenCV de `>=` ile atar (Bölüm 7). Determinant +90'dır.

**Soru 4: a)** Doğru: ∇*I*′ = 0,5∇*I*; vektör 0,5**v** olur; normalleştirme bunu geri alır (Bölüm 9). Kırpma birim vektörde yapılır; ölçekten etkilenmez. Kod 6. bölüm: kosinüs medyanı 1,0000.

**Soru 5: c)** Doğru: kolay sorguyu yaklaşık arama da bulur; zor (belirsiz) sorgular zaten reddedilir (LOWE s. 21; Bölüm 12). Kod: hepsinde 0,551, oran testini geçenlerde 0,961. Oran 1'i aşamaz: *d*₁ ≤ *d*₂.

### Konu 2: ORB ve ikili tanımlayıcılar

#### Önce hatırla

**Soru 1.** Merkez *I*ₚ çevresinde 16 piksellik bir çember alınır. Çemberde en az 9 ardışık pikselin hepsi *I*ₚ + *t*'den parlak ya da hepsi *I*ₚ − *t*'den koyu ise piksel köşedir. Çember dönmeyle kendine döner; test dönmeye yaklaşık değişmezdir. Çemberin yarıçapı piksel cinsinden sabittir (3 piksel); bu yüzden FAST ölçeğe değişmez değildir. FAST yalnız yer verir; yön vermez. Bu derste ölçek için piramit, yön için yoğunluk merkezi eklenir.

**Soru 2.** 4×4×8 = 128 boyutlu, kayan noktalı bir vektördür; Öklid (L2) uzaklığıyla eşlenir. Bellekte 128×4 = 512 bayt tutar. Oran testi en yakın komşu uzaklığı *d*₁ ile ikinci en yakın *d*₂'yi karşılaştırır: *d*₁/*d*₂ < 0,8 ise eşleşme tutulur (LOWE §7.1). Oran küçükse eşleşme belirgindir; büyükse tanımlayıcı birden çok noktaya benzer. Bu derste aynı test Hamming uzaklığında denenir.

**Soru 3.** Küçültme örnekleme sıklığını düşürür. Yeni Nyquist sınırının üstündeki frekanslar düşük frekansa katlanır (örtüşme). Önce alçak geçiren süzgeç bu frekansları bastırır. Klasik Gauss piramidinde oran 2'dir (`cv2.pyrDown`). ORB'nin piramidi 2 yerine *s* = 1,2 oranını kullanır ve iki doğrusal ara değerlemeyle küçültür (Bölüm 4).

#### Kendini sına

**Soru 1: b)** Doğru: *a*ᵢ ⊕ *b*ᵢ Bernoulli(1/2); toplam Binom(256, 1/2). Ortalama *np* = 128, varyans *np*(1 − *p*) = 64, std 8 (Bölüm 1 adım 5). 64 varyanstır, std değil. Kod: ortalama 127,998, std 8,002.

**Soru 2: d)** Doğru: `m′_10 = 0,5 m_10 + 40 Σ_D x = 0,5 m_10`, çünkü simetrik dairede `Σ_D x = 0`; *m*₀₁ için de aynı. atan2 pozitif ölçeğe duyarsız (Bölüm 5 adım 6). Merkez *C* gerçekten merkeze doğru kayar (*m*′₀₀ = 0,5 *m*₀₀ + 40|*D*| > 0,5 *m*₀₀, öyleyse |*C*′| = 0,5|*m*|/*m*′₀₀ < |*C*|), ama yönü değişmez. Elle örnek: *θ* = 327,9946° iki durumda da.

**Soru 3: a)** Doğru: `P = 1 − (1 − p_k)^(n_tab)` her *d* için `n_tab` ile artar. *d* = 30: 0,768 → 0,997; *d* = 100: 0,013 → 0,052. Daha çok aday, daha çok tam uzaklık hesabı ve bellek. Uzak çiftleri bastıran *k*'dır (Şekil 3).

**Soru 4: c)** Doğru: yön, moment vektörünü +*x* eksenine çevirir (Bölüm 7 adım 2). Bütün yamalar aynı yöne hizalandığı için solu sağıyla karşılaştıran testler çoğunlukla aynı cevabı verir. Kod: |*μ* − 0,5| ortalaması 0,040'tan 0,176'ya çıkar. rBRIEF bu yüzden testleri hizalanmış yamalarda yeniden seçer.

**Soru 5: b)** Doğru: süre piksel yüküyle orantılıdır (Bölüm 12). Kod: çözünürlük ×0,5 → 2,37 ms; `nlevels` 4 → 4,29 ms, 1 → 1,63 ms. `nfeatures` 250 → 5,37 ms (az düştü, yarıya inmedi). `fastThreshold` 5 → 11,85 ms (yavaşladı). Bedel: küçük çözünürlükte küçük nesneler, az düzeyde ölçek aralığı kaybolur.

### Konu 3: RANSAC ve sağlam kestirim

#### Önce hatırla

**Soru 1.** Atmaz. Oran testi yalnız belirsiz eşleşmeleri atar: en yakın komşu ikinciden açıkça yakın değilse eşleşme silinir. Tekrarlı doku (tuğla, pencere sırası), benzer harfler ve ayna yansıması tek ve yanlış bir en yakın komşu verebilir. Bu eşleşmeler testi geçer. Kalan yanlışlar geometriye uymaz: iki görüntü arasındaki dönüşümden (homografi, temel matris) bağımsız, rastgele yerlere düşerler. Bu derste bunlara aykırı değer diyeceğiz. Kodun 9. bölümünde `box.png` ile `box_in_scene.png` arasında oran testinden sonra 94 eşleşme kalır; eşik 3 pikselde bunların 15'i homografiye uymaz.

**Soru 2.** Log-olabilirlik Σ*i* ln(1/(√(2π) σ) · e−*r**i*²/(2σ²)) = −*n* ln(√(2π) σ) − (1/(2σ²)) Σ*i* *r**i*², *r*ᵢ = *y*ᵢ − *f*(*x*ᵢ; *θ*). İlk terim *θ*'ya bağlı değildir. En büyüklemek Σᵢ *r*ᵢ²'yi en küçüklemektir: en küçük kareler. Varsayım Gauss gürültüsüdür. Gürültü uzun kuyruklu olursa (aykırı değer) en küçük kareler artık en büyük olabilirlik değildir. Bölüm 7, kuyruğu kalın bir karışım modelinden kesik kare kaybı türetir.

**Soru 3.** Spektral teorem: *S* = *Q*Λ*Q*ᵀ. *z* = *Q*ᵀ*n* birim vektördür. *n*ᵀ*Sn* = *λ*₁*z*₁² + *λ*₂*z*₂², ağırlıklar toplamı 1. En küçük değer *λ*ₘᵢₙ'dir; *n* ona karşılık gelen özvektördür (Rayleigh bölümü). Bölüm 6, iç değerlere dik uzaklıkla doğru uydururken tam bu sonucu kullanır.

#### Kendini sına

**Soru 1: b)** Doğru: *N* ≈ 4,6/*w*ˢ; *w* = 0,5 ile her fazla nokta *N*'yi iki katına çıkarır. *s* = 5: 146, *s* = 8: 1 177; oran 8,06 (Bölüm 3 tablosu).

**Soru 2: d)** Doğru: ‖*e*‖²/*σ*² ∼ *χ*₂², `P(χ_2^2 ≤ u) = 1 − e^(−u/2)` ⇒ *u* = 2 ln 20 = 5,99, *t* = 2,448 *σ* (Bölüm 5). 1,96, tek bileşenli artığın (*m* = 1) çarpanıdır.

**Soru 3: a)** Doğru: RANSAC'ın 0-1 kaybı bant içinde sabittir; iki modelin puanı eşit. MSAC bant içinde *r*² toplar. *ŵ* iç değer sayısından gelir; o da eşit. Elle örnekte A ve B: 1,00 ve 1,64.

**Soru 4: c)** Doğru: Huber artığın etkisini sınırlar, kaldıracı sınırlamaz; LS'den başlayan Cauchy, aykırılara çekilmiş başlangıçta yerel en küçüğe takılır. RANSAC yalnız iç değer sayısına bakar. Kod B senaryosu: Huber 2,57, Cauchy (LS'den) 2,58, RANSAC 0,021.

**Soru 5: b)** Doğru: MAGSAC++ *σ*'yı marjinalleştirir; model eşiğe duyarsızdır (Bölüm 10). Dönen maske yine verilen eşikle hesaplanır. RANSAC'ın köşe hatası aynı aralıkta 0,64-1,55 px oynadı.

### Konu 4: Homografi, DLT ve düzlem tabanlı eşleme

#### Önce hatırla

**Soru 1.** ‖*Ax*‖² = *x*ᵀ*A*ᵀ*Ax* bir Rayleigh bölümüdür (‖*x*‖ = 1 iken). En küçük değeri *A*ᵀ*A*'nın en küçük özdeğeridir; bu da *A*'nın en küçük tekil değerinin karesidir. Çözüm, SVD *A* = *U*Σ*V*ᵀ'de en küçük tekil değere karşılık gelen sağ tekil vektördür: *V*'nin son sütunu. Bu derste DLT tam olarak bu problemdir.

**Soru 2.** Son bileşene böl: (6/2, 4/2) = (3, 2). *P* ile *λP* aynı pikseli verir; çünkü pay ve payda aynı *λ* ile çarpılır. Homografi de 3×3 bir matristir ve aynı nedenle ölçeğe kadar tanımlıdır. Bu, serbestlik sayısını 9'dan 8'e indirir.

**Soru 3.** *N* = ln(1 − *p*)/ln(1 − *w*ˢ) = ln(0,01)/ln(1 − 0,0625) = −4,60517/ − 0,0645385 = 71,36. Yukarı yuvarla: 72. Homografi için *s* = 4'tür, çünkü 4 nokta çifti 8 denklem verir.

#### Kendini sına

**Soru 1: c)** Doğru: 9 eleman eksi ölçek = 8. Her çift iki denklem verir (*x*′ ve *y*′); 8/2 = 4. 6 serbestlik afin dönüşümündür (3 çift).

**Soru 2: b)** Doğru: paralaks terimi (*δ*/*d*) *t* hem *δ* ≠ 0 hem *t* ≠ 0 iken sıfırdan farklıdır. Zoom, *K*'yi *K*′'ye değiştirir; *t* = 0 olduğundan *H* = *K*′*RK*⁻¹ (burada *R* = *I*) geçerlidir.

**Soru 3: d)** Doğru: ‖*Ah*‖² = Σᵢ *σ*ᵢ²*y*ᵢ², *y* = *V*ᵀ*h*. En küçük değer *σ*₉², *y* = *e*₉ iken: *h* = *v*₉. Bu, *A*ᵀ*A*'nın *en küçük* özdeğerinin özvektörüdür.

**Soru 4: a)** Doğru: *T*′**x**′ ∼ *ĤT***x**; soldan *T*′⁻¹: **x**′ ∼ *T*′⁻¹*ĤT***x**. Önce *T* uygulanır (sağda), en son *T*′⁻¹.

**Soru 5: c)** Doğru: ölçülen = gerçek ×*h*/(*h* − *z*) = gerçek ×8/6. Gerçek = 60·6/8 = 45 km/h. Yüksek nokta hızı hep büyük gösterir.

### Konu 5: Kamera kalibrasyonu: Zhang yöntemi

#### Önce hatırla

**Soru 1.** *K* en çok 5 serbestliklidir: `f_x, f_y, c_x, c_y` ve çarpıklık *s*. *R* 3, *t* 3 serbestliklidir. Toplam 11; *P*'nin 12 elemanı ölçeğe kadar tanımlı olduğu için yine 11. *R*'nin 9 elemanı *R*ᵀ*R* = *I* ile 6 kısıta bağlıdır; geriye 3 serbestlik kalır. Rodrigues (eksen-açı) vektörü **r** = *θk̂* bu 3 serbestliği kısıtsız yazar. Bu derste doğrusal olmayan iyileştirme dönmeyi tam bu vektörle yazar.

**Soru 2.** 3×3 matrisin 9 elemanı ölçeğe kadar tanımlıdır: 8 serbestlik. Her nokta çifti iki doğrusal denklem verir; 4 nokta yeter. DLT ‖**h**‖ = 1 kısıtıyla ‖*A***h**‖'yi en küçük yapar. Çözüm, *A*'nın en küçük tekil değerine ait sağ tekil vektördür ([Aşama 1, Ders 0002](../../asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html)). Önce Hartley normalleştirmesi yapılır. Bu derste aynı SVD hilesini *V***b** = 0 için bir kez daha kullanacağız.

**Soru 3.** Normalleştirilmiş görüntü koordinatında: *x* = *X*/*Z*, *y* = *Y*/*Z*. Önce bozulma, sonra *K* uygulanır. Sıra (*k*₁, *k*₂, *p*₁, *p*₂, *k*₃). Bozulmalı izdüşüm bilinmeyenlerde doğrusal değildir; bu yüzden DLT ile kestirilemez. Zhang önce bozulmasız kapalı çözüm bulur, sonra hepsini doğrusal olmayan en küçük karelerle iyileştirir. Bu ders o zinciri baştan sona kurar.

#### Kendini sına

**Soru 1: b)** Doğru: 8 − 6 = 2. Bu iki bilgi *r*₁ ⊥ *r*₂ ve ‖*r*₁‖ = ‖*r*₂‖ kısıtlarıdır (ZH 3-4). *K*'nın 5 bilinmeyeni için en az 3 farklı yönlü görüntü gerekir; 2 görüntüde *s* = 0 varsayılır.

**Soru 2: d)** Doğru: paralel düzlemde *h*₁⁽²⁾, *h*₂⁽²⁾, görüntü 1'in sütunlarının dönmüş birleşimidir; iki kısıt da görüntü 1'inkilerin doğrusal birleşimidir (ZH Önerme 1). Kod: tekil değerler 4,95 ve 4,32; kalan dördü 10⁻¹⁵'ten küçük.

**Soru 3: a)** Doğru: (*A* + *λD*)Δ = −**g**'de *λD* baskın olur: Δ ≈ −*D*⁻¹**g**/*λ*. Kod bölüm 5 tablosu: *λ* = 10³'te adımın ölçekli gradyanla kosinüsü 1,0000. *λ* → 0 Gauss-Newton'dur.

**Soru 4: c)** Doğru: `‖R − Q‖_F`'yi en küçük yapan dik matris *UV*ᵀ'dir (ZH Ek C); determinant düzeltmesi yansımayı önler. Sütunları ayrı normalleştirmek dikliği sağlamaz. LM Rodrigues vektörüyle çalışır; dik olmayan *Q* Rodrigues'e doğru dönüştürülemez.

**Soru 5: b)** Doğru: eğitim RMS'indeki 0,00025 px'lik düşüş gürültüyü açıklamaktır. Dışarıdaki hata değişmez; buna karşılık *k*₂-*k*₃ korelasyonu −0,98 ve parametreler kararsızdır. "Yalnız *k*₁" eksik öğrenir: dışarıdaki hata 0,2255 px'e çıkar.

## Ders özeti

- SIFT ölçek uzayında DoG uç değerlerini bulur; alt piksel konum Taylor ile iyileşir, düşük kontrast ve kenar noktaları elenir. Tanımlayıcı 4×4×8 = 128 boyutludur; oran testi ve karşılıklı denetim yanlış eşleşmeyi azaltır.
- ORB, FAST köşelerini Harris yanıtıyla sıralar, yönü yoğunluk merkezinden alır ve ikili tanımlayıcıyı Hamming uzaklığıyla eşler. SIFT'ten çok daha hızlıdır; ödünleşim doğrulukta ortaya çıkar ve ms olarak ölçülür.
- RANSAC en küçük örnekten model kurar ve iç değerleri sayar; yineleme sayısı *N* = ln(1 − *p*)/ln(1 − *w*s) formülüyle bulunur. Eşik gürültü σ'dan χ² ile seçilir; son adım iç değerlerle en küçük karelerdir.
- Homografi 8 serbestliklidir ve yalnız düzlem sahnede ya da saf dönmede geçerlidir. DLT *Ah* = 0 sistemini SVD ile çözer; Hartley normalleştirmesi koşul sayısını 10⁶'dan 4'e indirir.
- Zhang yöntemi her görüntüden *B* = *K*⁻ᵀ*K*⁻¹ için iki doğrusal denklem çıkarır, *K*'yı kapalı biçimde bulur, sonra bozulmayı da katarak yeniden projeksiyon hatasını en küçükler. Düşük RMS yetmez; düz çizgi ve bilinen uzunluk testi gerekir.

## Gezinme

- Önceki ders: Derin Öğrenme 4.2 — Filtreleme, frekans ve verimli uygulama (yakında)
- Sonraki ders: Derin Öğrenme 4.4 — İki görüntü geometrisi ve stereo (yakında)
- Aşama dizini: [Derin Öğrenme 4 — Görüntü işleme ve geometrik görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-4/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Lowe — Distinctive Image Features from Scale-Invariant Keypoints](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf) — Konu 1: (IJCV 2004). §1 aşamalar ve 3 eşleşme gereği (s. 2); §3 ölçek uzayı, (1) DoG, ∂*G*/∂*σ* = *σ*∇²*G* ve *G*(*kσ*) − *G*(*σ*) ≈ (*k* − 1)*σ*²∇²*G* (s. 5-7), Şekil 1 oktav, `k = 2^(1/s)`, *s* + 3 katman; §3.1 26 komşu, Şekil 2 (s. 7); §3.2 oktav başına 3 ölçek, Şekil 3, ölçek ve konum eşleme ölçütü (s. 8-9); §3.3 *σ* = 1,6, 0,5 varsayımı ve iki kat büyütme (s. 10); §4 (2) Taylor açılımı, (3) **x̂**, *D*(**x̂**), 0,5 kuralı, |*D*| < 0,03, Şekil 5 (s. 10-12); §4.1 (4) Hessian, Tr²/Det < (*r* + 1)²/*r*, *r* = 10 (s. 12); §5 yönelim: *m*, *θ*, 36 kutu, 1,5*σ*, %80, parabol (s. 13); §6.1 tanımlayıcı: Gauss penceresi, 4×4 hücre, üç doğrusal ağırlık, birim norm, 0,2 kırpma (s. 15-16); §6.2 Şekil 8 (s. 16-17); §7.1 en yakın komşu ve 0,8 oran testi, Şekil 11 (s. 19-20); §7.2 BBF, 200 aday (s. 20-21). Konu 2: §7.1 en yakın komşu oran testi (0,8); Ders 0009'daki SIFT karşılaştırmasının dayanağı.

Kaynak 2: [Szeliski — Computer Vision: Algorithms and Applications](https://szeliski.org/Book/) — Konu 1: (1. baskı taslağı, 3 Eylül 2010). (3.24) Gauss, (3.26) LoG; §4.1.1 ölçek değişmezliği (s. 216-218): (4.12) Hessian, (4.13) kenar eşiği (bu derste LOWE'un kuralıyla farkı not edildi), Şekil 4.11; yönelim kestirimi (s. 218-219), Şekil 4.12; §4.1.2 SIFT tanımlayıcısı (s. 223-224), Şekil 4.18; §4.1.3 eşleme stratejisi (s. 225-231): (4.14)-(4.17) TPR, FPR, PPV, ACC, (4.18) NNDR, Şekil 4.24-4.25; verimli eşleme (s. 232-234): k-d ağacı, BBF, Şekil 4.27, Muja ve Lowe (2009). Konu 2: (1. baskı taslağı, 3 Eylül 2010). §4.1.1: ANMS (s. 215) ve Şekil 4.9 (s. 216), ölçek değişmezliği ve piramit (s. 216), yönelim: ortalama gradyan ve yön histogramı, Şekil 4.12 (s. 219), Rosten ve Drummond'un FAST'i (s. 221); §4.1.2 öznitelik tanımlayıcıları (s. 222-); §4.1.3 öznitelik eşleme (s. 225-): (4.18) en yakın komşu uzaklık oranı ve Şekil 4.24 (s. 230), çok boyutlu karma ve MOPS Haar karması (s. 232), konuma duyarlı karma ve ikili kodların Hamming uzaklığı (s. 233), k-d ağacı (s. 233-234). Szeliski'nin bu taslağı BRIEF ve ORB'den öncedir; ikili tanımlayıcıyı yalnız Hamming ile karşılaştırılan ikili kodlar bağlamında anar. Konu 3: (1. baskı taslağı, 3 Eylül 2010). §6.1.4 sağlam en küçük kareler ve RANSAC (s. 318-320): (6.25) sağlam kayıp `E_RLS`, (6.26) etki fonksiyonu *ψ*, (6.27) IRLS, (6.28) artık, iç değer eşiği *ε* "çoğu zaman 1-3 piksel", Preemptive RANSAC ve PROSAC, (6.29)-(6.30) yineleme sayısı, Tablo 6.2 (Stewart 1999); Ek B.3 sağlam istatistik (s. 760-762): (B.17)-(B.19) M-tahminci ve IRLS, (B.20) MAD ve 1,4 çarpanı; §8.1 (s. 384-385): (8.2) sağlam hata ölçütü, (8.4) Geman-McClure kaybı. SZ'nin aktardığı özgün çalışmalar: Fischler ve Bolles (1981), Rousseeuw (1984, LMS), Huber (1981), Nistér (2003), Chum ve Matas (2005, PROSAC), Stewart (1999). Konu 4: (1. baskı taslağı, 3 Eylül 2010). §2.1.2 izdüşümsel dönüşüm (2.20)-(2.21) (s. 37), doğru dönüşümü (2.22) (s. 37), Tablo 2.1 dönüşüm hiyerarşisi (s. 38); §2.1.5 düzlem artı paralaks (2.66) (s. 55), kameradan kameraya eşleme (2.68)-(2.71) (s. 56), saf dönme (2.72) (s. 57); §2.2.3 düğüm noktası ve paralakssız panorama (s. 71); §3.6.1 ileri ve ters eşleme, Algoritma 3.1-3.2 (s. 164-166); §6.1.3 homografinin doğrusal kestirimi (6.19)-(6.24) ve 6. dipnot (s. 316-317); §6.1.4 RANSAC (s. 318); §7.2 nokta normalleştirmesi (7.15)-(7.17) ve 3. dipnot (s. 349-350); §9.1.1 düzlemsel perspektif hareket (9.1)-(9.3) (s. 431-432); §9.1.3 dönme panoraması (9.5)-(9.7), Şekil 9.3-9.4 (s. 433-435); §9.1.4 açıklık kapatma (s. 435); §9.2 küresel hizalama (s. 441). Konu 5: (1. baskı taslağı, 3 Eylül 2010). §6.1.3 Iterative algorithms (s. 315-316): (6.13)-(6.18), sönümlü normal denklem (6.18) ve "Hessian" dipnotu 5; §6.1.4 Robust least squares and RANSAC, "Uncertainty modeling" paragrafı (s. 319-320): ters Hessian ve Cramér-Rao alt sınırı; §6.3 ve §6.3.1 Calibration patterns (s. 327-329): hedef türleri, kovaryansla doğrulama önerisi, düzlem hedef homografisi (6.49) ve *B* = *K*⁻ᵀ*K*⁻¹; §6.3.5 Radial distortion (s. 334-335): (6.59), çekül doğrusu yöntemi; Ek A.3 Non-linear least squares (s. 746-747): (A.45)-(A.50), sönüm parametresinin uyarlanması ve Levenberg-Marquardt adı.

Kaynak 3: [OpenCV 4.x belgesi](https://docs.opencv.org/4.x/) — Konu 1: features2d: `SIFT_create` (parametreler; `contrastThreshold`'un *s*'ye bölünmesi ve 0,09 notu), `KeyPoint`, `BFMatcher` (`crossCheck`), `FlannBasedMatcher`, `drawMatches`; imgproc: `GaussianBlur`, `getGaussianKernel`, `resize`; calib3d: `findHomography`. Bütün adlar OpenCV 5.1.0'da denendi. 5.x farkı: SIFT kaynağı `modules/features` altındadır (hata iletisinde görünür); Python adları aynıdır. Konu 2: features2d: `ORB_create` (`nfeatures`, `scaleFactor`, `nlevels`, `edgeThreshold`, `firstLevel`, `WTA_K`, `scoreType`, `patchSize`, `fastThreshold`), `FastFeatureDetector`, `BFMatcher` (`NORM_HAMMING`, `NORM_HAMMING2`, `crossCheck`), `FlannBasedMatcher` (LSH dizini); xfeatures2d: `BriefDescriptorExtractor`. Bu derste OpenCV 5.1.0 kullanıldı; ORB'nin nokta seçimi, düzey payları ve yönelim açısı NumPy ile birebir yeniden üretildi (kod 4-6). ORB makalesi indirilemedi; ORB'ye özgü ayrıntılar bu belgeden ve kodla doğrulanan davranıştan alındı. Konu 3: calib3d: `findHomography` (yöntem bayrakları `RANSAC`, `USAC_DEFAULT`, `USAC_PROSAC`, `USAC_MAGSAC`; `ransacReprojThreshold`, `maxIters`, `confidence`; dönen maske), `UsacParams`; features2d: `SIFT_create`, `BFMatcher.knnMatch`. Bu derste OpenCV 5.1.0 kullanıldı; bütün adlar bu sürümde mevcut. Konu 4: calib3d: `findHomography` (yöntemler, `ransacReprojThreshold`, Levenberg-Marquardt iyileştirmesi), `findChessboardCorners`, `undistortPoints`; imgproc: `warpPerspective` (`WARP_INVERSE_MAP`), `undistort`; core: `perspectiveTransform`; features2d: `SIFT_create`, `BFMatcher`. Bu derste OpenCV 5.1.0 ile denendi. Konu 5: : `cornerSubPix` (formülün dayanağı ve `winSize`'ın yarı boy olması). Konu 5: : `CharucoBoard`, `CharucoDetector`; kısmi görünümde köşe kimliği.

Kaynak 4: [Schönberger, Frahm — Structure-from-Motion Revisited](https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html) — Konu 1: (CVPR 2016). §5: deneylerde RootSIFT kullanımı (s. 7).

Kaynak 5: [Sarlin ve ark. — SuperGlue](https://arxiv.org/abs/1911.11763) — Konu 1: (2019). §2: klasik hat; oran testi ve karşılıklı denetim (s. 2).

Kaynak 6: [Campos ve ark. — ORB-SLAM3 (2020)](https://arxiv.org/abs/2007.11898) — Konu 2: §II (ilgili çalışmalar): ORB-SLAM ailesinin ORB öznitelikleriyle kısa ve orta vadeli veri ilişkilendirmesi, DBoW2 ile döngü kapatma. Izgara ve dörtlü ağaç ayrıntısı bu metinde yoktur; Bölüm 9'daki ayarlar ORB-SLAM'in açık kaynak kodundan bilinir.

Kaynak 7:  — Konu 3: LG: Lindenberger, Sarlin, Pollefeys. [LightGlue](https://arxiv.org/abs/2306.13643) (2023). s. 6-7: göreli pozda düz RANSAC ile LO-RANSAC karşılaştırması; s. 15: homografi değerlendirmesinde OpenCV USAC MAGSAC ve yönteme göre ayarlanan eşik.

Kaynak 8:  — Konu 3: Kaynak notunda metni bulunmayan özgün çalışmalar (yalnız adıyla anıldı): Torr ve Zisserman (2000, MLESAC/MSAC), Chum, Matas ve Kittler (2003, LO-RANSAC), Barath, Matas ve Noskova (2019, MAGSAC; LG kaynakçasında [3]), Barath ve ark. (2020, MAGSAC++). MAGSAC++'ın ağırlık formülü bu derste yeniden yazılmadı.

Kaynak 9: [Zhang — A Flexible New Technique for Camera Calibration](https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/) — Konu 4: (MSR-TR-98-71, 1998). §2.2 model düzlemi ile görüntü arası homografi, (2): *H* = *A*[*r*₁ *r*₂ *t*] (s. 4); Ek A: homografinin en büyük olabilirlik kestirimi, *Lx* = 0, en küçük tekil vektör ve veri normalleştirmesi (s. 17-18). Konu 5: (MSR-TR-98-71; TPAMI 2000). Notasyon: *A* = bu dersin *K*'sı. §2.1 denklem (1); §2.2 homografi (2); §2.3 kısıtlar (3)-(4); §2.4 mutlak konik yorumu; §3.1 kapalı çözüm: *B* (5), **b** (6), **v**ᵢⱼ (7), görüntü başına iki denklem (8), *V***b** = 0 (9), dış parametreler; §3.2 en büyük olabilirlik (10), Rodrigues parametreleştirmesi, Levenberg-Marquardt; §3.3 radyal bozulma (11)-(12), doğrusal kestirim (13), tam kestirim (14); §3.4 önerilen adımlar; §4 Önerme 1 (paralel düzlemler); §5.1 gürültü, görüntü sayısı (Şekil 2) ve eğim (Şekil 3) deneyleri; Ek A homografi kestirimi; Ek B *B*'den iç parametreler (metinde *λA*⁻ᵀ*A* dizgi hatası); Ek C en yakın dönme matrisi (15).

Kaynak 10: [OpenCV belgesi — Camera Calibration and 3D Reconstruction](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) — Konu 5: : `findChessboardCorners`, `findCirclesGrid` (5.1.0 docstring: perspektifte görünen merkez ile izdüşen merkez farkı notu), `calibrateCamera` (ilk dönüş RMS), `calibrateCameraExtended` (`stdDeviationsIntrinsics`, `perViewErrors`), `initCameraMatrix2D`, `CALIB_FIX_K3`, `CALIB_FIX_ASPECT_RATIO`, `CALIB_USE_INTRINSIC_GUESS`, `solvePnP` (`SOLVEPNP_IPPE`), `undistortPoints`. OpenCV 5.x'te bu fonksiyonlar aynı Python adlarıyla durur; 5.1.0'da `CALIB_USE_INTRINSIC_GUESS` ile verilen başlangıç *K*'da çarpıklık sıfır değilse ya da ana nokta görüntü dışındaysa fonksiyon hata verir (bu derste denendi).

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
