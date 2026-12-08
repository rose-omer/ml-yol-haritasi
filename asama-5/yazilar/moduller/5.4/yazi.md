# Derin Öğrenme 5.4 — Öz-denetimli öğrenme: SimCLR, MoCo, MAE ve DINO ailesi

Derin Öğrenme Türkçe · Aşama 5 · Ders 5.4 · Okuma süresi: yaklaşık 204 dk

**Bu dersin sonunda:**

- Öz-denetimli öğrenmenin öncül görev fikrini anlatır, InfoNCE ve NT-Xent kaybını yazar, sıcaklığın sert negatiflere etkisini gradyanla gösterir, SimCLR ve MoCo'nun farkını açıklarsın.
- Maskeli görüntü modellemenin dildeki farkını, MAE'nin %75 maskelemesini, asimetrik kodlayıcı-çözücüyü ve hesap tasarrufunu belirteç sayısıyla hesaplarsın.
- DINO'da öğrenci ve EMA öğretmen, çoklu kırpma, merkezleme ve keskinleştirmeyle çöküşün nasıl önlendiğini, DINOv2 ve DINOv3'ün eklediklerini açıklarsın.
- Doğrusal yoklama, k-NN ve ince ayarı ayırır; dondurulmuş omurga ile ince ayar arasındaki seçimi yaparsın.
- NT-Xent, MAE maskeleme ve DINO kaybını PyTorch ile sıfırdan yazar, CIFAR-10'da kısa eğitimle doğrusal yoklama doğruluğunu ölçersin.

## Bu derste

- Konu 1: Kontrastif öğrenme: SimCLR ve MoCo
- Konu 2: Maskeli otokodlayıcı: MAE
- Konu 3: Öz-damıtma: DINO, DINOv2, DINOv3

## Konu 1: Kontrastif öğrenme: SimCLR ve MoCo

### Önce hatırla

Ön koşul: [Aşama 1, Ders 0006](../../asama-1/lessons/0006-bilgi-kurami-entropi-kl.html) (bilgi kuramı, karşılıklı bilgi). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Aşama 1, Ders 0006](../../asama-1/lessons/0006-bilgi-kurami-entropi-kl.html)): Karşılıklı bilgi *I*(*X*; *Y*)'yi KL sapmasıyla yaz. Neden hiçbir zaman negatif olmaz? Ne zaman 0'dır?

**Soru 2.** Soru 2 ([Aşama 3, Ders 0007](../../asama-3/lessons/0007-softmax-capraz-entropi-gradyani.html)): Logit vektörü *s*, hedef sınıf *j*. *L* = −ln softmax(*s*)ⱼ kaybının *s*ₖ'ya göre türevi nedir?

**Soru 3.** Soru 3 ([Aşama 3, Ders 0016](../../asama-3/lessons/0016-batchnorm.html)): Eğitim kipinde BatchNorm bir örneğin çıkışını hesaplarken hangi bilgiyi kullanır? Bu, örnekler arasında ne tür bir bağ kurar?

### Neden gerekli

Etiket pahalıdır; etiketsiz görüntü bedavadır. Bir güvenlik kamerası günde milyonlarca kare üretir; bunların çok küçük bir kısmı etiketlenir. Denetimli ön eğitim (ImageNet sınıflandırması) uzun yıllar standart başlangıç noktasıydı. Ama iki sorunu var: (1) 1,28 milyon etiketli görüntüye bağlıdır; (2) öğrendiği öznitelik, 1000 sınıfı ayırmaya yarayan bilgiyle sınırlıdır.

Öz-denetimli öğrenme (self-supervised learning) etiketi verinin kendisinden üretir. Ağ, insan etiketi gerektirmeyen bir yan görevi çözer; bu sırada öğrendiği temsil (representation) asıl göreve aktarılır (UDL §9.3.7). MoCo makalesi bu yan göreve öncül görev (pretext task) der: "çözülen görev asıl ilgi konusu değildir; yalnız iyi bir veri temsili öğrenmek için çözülür" (MoCo §2).

Kontrastif öğrenme (contrastive learning) bu ailenin 2020'de ilk kez denetimli ön eğitimi yakalayan koludur. SimCLR, ResNet-50 (4×) ile ImageNet doğrusal yoklamada %76,5 top-1'e ulaşır; bu, denetimli ResNet-50'nin düzeyidir (SimCLR §6, Tablo 6). MoCo'nun öz-denetimli ön eğitimi, nesne tespiti ve bölütleme gibi 7 aşağı akış (downstream) görevinde denetimli ImageNet ön eğitimini geçer (MoCo, özet ve §1). Bu dersten sonra gelen yöntemlerin (MAE, DINO, CLIP) hepsi bu dersin kavramlarıyla konuşur: görünüm, pozitif, negatif, sıcaklık, EMA öğretmen, çöküş, doğrusal yoklama.

Mühendis için pratik kazanç: elinde 100 bin etiketsiz ve 2 bin etiketli fabrika görüntüsü varsa, önce etiketsiz veride kontrastif ön eğitim yap, sonra az etiketle ince ayar yap. SimCLR, ImageNet etiketlerinin yalnız %1'iyle ince ayarda %85,8 top-5'e ulaşır (ResNet-50 (4×); ResNet-50 ile %75,5); aynı etiketle sıfırdan eğitilen denetimli ResNet-50 tabanı %48,4'te kalır (SimCLR Tablo 7).

### Sezgi

**Öncül görevler.** İlk öz-denetimli yöntemler elle tasarlanmış görevler kurdu: görüntüyü döndür ve dönme açısını tahmin et; görüntüyü parçalara böl, karıştır ve sırayı bul (yapboz); gri görüntüyü renklendir; iki yamanın göreli konumunu bul (SimCLR §7, "Handcrafted pretext tasks"; MoCo §2). Bu görevler işe yarar ama keyfidir: her biri temsile kendi önyargısını sokar. Dönme tahmini, dönmesi belirsiz nesnelerde (top, tabak) anlamsızdır.

**Örnek ayırt etme (instance discrimination).** Kontrastif öğrenme daha genel bir görev kurar: her görüntü kendi sınıfıdır. Bir görüntüden iki rastgele görünüm (view) üret: farklı kırpma, farklı renk. Bu iki görünüm bir pozitif çifttir (positive pair). Batch'teki başka görüntülerin görünümleri negatiftir (negative). Ağdan istenen şudur: bir görünümün temsili, kendi eşinin temsiline diğer bütün adaylardan daha çok benzesin (SimCLR §2.1; MoCo §3.3).

Bu görevi çözmek için ağ, artırmanın değiştirdiği şeyleri (kırpma konumu, renk tonu, parlaklık) yok saymalı; değiştirmediği şeyleri (nesnenin biçimi, dokusu, parçaları) kodlamalıdır. Artırma ailesi, temsilin neye karşı değişmez (invariant) olacağını tanımlar. Bu yüzden artırma, yöntemin en önemli tasarım kararıdır (SimCLR §3).

**İki kuvvet.** Kontrastif kayıp temsil uzayında iki kuvvet uygular. Çekme: pozitif çifti yaklaştırır (hizalama, alignment). İtme: negatifleri uzaklaştırır; temsiller birim küreye yayılır (düzgünlük, uniformity). Yalnız çekme olsaydı en kolay çözüm her görüntüye aynı vektörü vermek olurdu: bütün çiftler mükemmel hizalanır, ama temsil hiçbir şey taşımaz. Buna çöküş (collapse) denir (Bölüm 11). Negatifler tam bunu engeller.

![SimCLR çerçevesi: bir görüntüden iki artırılmış görünüm, kodlayıcı f, izdüşüm başlığı g ve kontrastif kayıp](gorsel/k1-sek-01.png)

*Şekil 1. SimCLR çerçevesi (SimCLR §2.1, Şekil 2'nin yeniden çizimi). Aynı artırma ailesinden iki işlem *t*, *t*′ çekilir ve aynı görüntüye uygulanır. Ortak ağırlıklı kodlayıcı *f* temsili *h*'yi, izdüşüm başlığı *g* kaybın uygulandığı *z*'yi üretir. Eğitimden sonra *g* atılır; aşağı akış görevi *h*'yi kullanır (Bölüm 8).*

**MoCo'nun bakışı: sözlükte arama.** MoCo aynı görevi başka bir dille anlatır. Bir görünüm sorgudur (query) *q*. Diğer görünümlerin temsilleri bir sözlüğün anahtarlarıdır (key) *k*₀, *k*₁, …. Görev, sorguya ait tek pozitif anahtarı bulmaktır (MoCo §3.1). İyi bir sözlük iki şey ister: büyük olmalı (görsel uzayı iyi örneklesin) ve tutarlı olmalı (bütün anahtarlar aynı ya da çok benzer bir kodlayıcıyla üretilsin). SimCLR sözlüğü batch'in kendisidir: tutarlıdır ama boyu batch'e bağlıdır. MoCo sözlüğü geçmiş batch'lerden oluşan bir kuyruktur (queue); anahtarlar yavaş değişen bir momentum kodlayıcıyla (momentum encoder) üretilir. Böylece sözlük hem büyük hem tutarlı olur.

**Değerlendirme.** Etiketsiz öğrenilen temsil, etiketle ölçülür. Üç yol var: kodlayıcıyı dondurup üstüne tek bir doğrusal katman eğit (doğrusal yoklama, linear probe); hiç eğitme, en yakın komşuların etiketine bak (k-NN); bütün ağı etiketle eğit (ince ayar, fine-tuning). Her biri farklı bir soruyu cevaplar (Bölüm 12).

### Matematik: adım adım

**Gösterim.** Batch'te *N* görüntü `x_1, …, x_N` var. Her görüntüden iki görünüm üretilir; toplam 2*N* görünüm. Kodun sırasıyla görünüm *i* ∈ {1, …, 2*N*}: ilk *N* görünüm her görüntünün birinci görünümü, sonraki *N* ikinci görünümüdür. *i*'nin pozitif eşi *j*(*i*): *i* ≤ *N* ise *j* = *i* + *N*, değilse *j* = *i* − *N*. (SimCLR Algoritma 1 sırayı 2*k* − 1, 2*k* diye iç içe yazar; sıra sonucu değiştirmez.) Kodlayıcı *f*, temsil `h_i = f(x̃_i) ∈ ℝ^(d_h)`; izdüşüm başlığı *g*, *z*ᵢ = *g*(*h*ᵢ) ∈ ℝᵈ. Birim vektör *u*ᵢ = *z*ᵢ/‖*z*ᵢ‖. Kosinüs benzerliği *c*ᵢₖ = *u*ᵢᵀ*u*ₖ. Sıcaklık (temperature) *τ* > 0; bu derste *τ* yalnız sıcaklıktır (Aşama 3'teki norm kırpma eşiği değil). Kayıp *L*, tek çiftin kaybı ℓ. MoCo'nun momentum katsayısı makaledeki gibi *m*; SGD momentumu *β* ile karıştırma. Karşılıklı bilgi *I*(*X*; *Y*), birim nat.

#### 1. Öz-denetimli kurgu: görünüm, pozitif, negatif

![Türetme kartı: 1. Öz-denetimli kurgu: görünüm, pozitif, negatif](gorsel/k1-tur-01.png)

*Türetme kartı: Öz-denetimli kurgu: görünüm, pozitif, negatif (adımlar numaralı).*

#### 2. Kosinüs benzerliği ve NT-Xent

SimCLR denklem (1), bir pozitif çift (*i*, *j*) için:

![Formül: \ell_{i,j} = -\ln \frac{\exp\!\big(\mathrm{sim}(z_i, z_j)/\tau\big)}{\sum_{k=1}^{2N} \mathbf{1}[k \ne i]\,\exp\!\big(\mathrm{sim}(z_i, z_k)/\tau\big)}, \qquad \mathrm{sim}(u, v) = \frac{u^\top v}{\|u\|\,\|v\|}.](gorsel/k1-form-01.png)

![Türetme kartı: 2. Kosinüs benzerliği ve NT-Xent](gorsel/k1-tur-02.png)

*Türetme kartı: Kosinüs benzerliği ve NT-Xent (adımlar numaralı).*

![Altı görünümlü batch için 6 çarpı 6 benzerlik matrisi: köşegen maskeli, pozitifler işaretli](gorsel/k1-sek-02.png)

*Şekil 2. *N* = 3 görüntü (a, b, c), 2*N* = 6 görünüm için benzerlik matrisi. Kod sırası: önce birinci görünümler, sonra ikinci görünümler. Her satır 2*N* − 1 = 5 sınıflı bir sınıflandırmadır: köşegen maskelenir, yeşil hücre hedeftir, mavi hücreler negatiftir. Matris bir kez hesaplanır; 2*N* kayıp terimi aynı matristen çıkar.*

#### 3. InfoNCE ve NT-Xent'in ilişkisi

MoCo denklem (1) InfoNCE kaybını şöyle yazar (Oord ve ark. 2018'e atıfla; o makale indirilmedi, adla anılır):

![Formül: L_q = -\ln \frac{\exp(q\cdot k_+/\tau)}{\sum_{i=0}^{K}\exp(q\cdot k_i/\tau)} .](gorsel/k1-form-02.png)

- Toplam bir pozitif ve *K* negatif üstündedir. Bu, (*K* + 1) sınıflı, softmax tabanlı bir sınıflandırıcının log kaybıdır; sınıflandırıcı *q*'yu *k*₊ olarak sınıflandırmaya çalışır (MoCo §3.1).
- MoCo'da *q* ve *k* zaten ℓ₂ normalize edilmiştir (MoCo §3.3, "Technical details"); *q*·*k* kosinüs benzerliğidir.
- NT-Xent, InfoNCE'nin bir örneğidir: çapa *z*ᵢ, pozitif *z*ⱼ, negatifler aynı batch'in diğer 2*N* − 2 görünümü, eleştirmen (critic) *T*(*z*ᵢ, *z*ₖ) = *c*ᵢₖ/*τ*. Fark yalnız negatiflerin nereden geldiğidir: SimCLR'da batch'ten, MoCo'da kuyruktan.

#### 4. InfoNCE, karşılıklı bilginin alt sınırıdır

Bu bölüm D2L §37.7.3.1 ve §37.7.4.2'deki ispatı adım adım izler (denklem 37.75 ve 37.78-37.80).

**Kurgu.** (*X*, *Y*₁) ∼ *p*(*x*, *y*) bir pozitif çifttir (aynı görüntünün iki görünümü gibi). `Y_2, …, Y_N` negatiflerdir. Eleştirmen *T*(*x*, *y*) herhangi bir ölçülebilir fonksiyondur (sinir ağı, kosinüs/*τ*). InfoNCE kaybı:

![Formül: L_{\mathrm{NCE}} = -\mathbb{E}\left[\ln \frac{e^{T(X, Y_1)}}{\sum_{j=1}^{N} e^{T(X, Y_j)}}\right] .](gorsel/k1-form-03.png)

**Varsayımlar.** (V1) Negatifler `Y_2, …, Y_N`, *p*(*y*) marjinalinden bağımsız ve özdeş dağılımlıdır (i.i.d.). (V2) Negatifler (*X*, *Y*₁) çiftinden bağımsızdır. (V3) Beklenen değerler tanımlıdır (*T* ölçülebilir, gerekli integraller sonlu).

**Önerme.** Her eleştirmen *T* ve her *N* ≥ 1 için `I(X; Y) ≥ ln N − L_NCE`. Ayrıca sağ taraf en çok ln *N*'dir.

**Yardımcı önerme (Barber-Agakov sınırı, oran biçimi; D2L denklem 37.75).** Herhangi bir koşullu yoğunluk *q*(*v* | *x*) için `I(X; V) ≥ 𝔼_(p(x,v))[ln((q(v | x))/p(v))]`.

![Türetme kartı: 4. InfoNCE, karşılıklı bilginin alt sınırıdır](gorsel/k1-tur-03.png)

*Türetme kartı: InfoNCE, karşılıklı bilginin alt sınırıdır (adımlar numaralı).*

**Ana ispat.** Adayları bir "torba" olarak topla: `V = (Y_1, Y_2, …, Y_N)`.

![Türetme kartı: 4. InfoNCE, karşılıklı bilginin alt sınırıdır](gorsel/k1-tur-04.png)

*Türetme kartı: InfoNCE, karşılıklı bilginin alt sınırıdır (adımlar numaralı).*

**Yorum.**

- Kaybı küçültmek, *I*(*X*; *Y*)'nin sertifikalı alt sınırını büyütür. İki görünüm arasındaki paylaşılan bilgi, tam da nesnenin artırmaya karşı korunan içeriğidir.
- Tavan ln *N*'dir: *N* adaydan doğruyu seçmek, en çok ln *N* nat bilgi kanıtlar. *N* = 128 için 4,85 nat. Tavan büyük batch'in (ya da MoCo'da büyük kuyruğun) bir gerekçesidir (Bölüm 8). Kodun 3. bölümü sınırı korelasyonlu Gauss çiftinde ölçer: *I* = 4 nat iken *N* = 2, 16, 128 sırasıyla 0,684, 2,554, 3,668 nat verir; hepsi hem *I*'nın hem ln *N*'nin altındadır.
- **SimCLR'da varsayımlar tam sağlanmaz.** NT-Xent'in 2*N* − 2 negatifi, *N* − 1 görüntünün ikişer görünümüdür; bir negatif çift birbirinden bağımsız değildir. (V1) bozulur ve adım 4'teki yer değiştirme simetrisi kesin olarak geçerli değildir. Bu yüzden kodda yazılan ln(2*N* − 1) − *L* değeri bir göstergedir, kesin bir sınır değildir.
- **Sınır temsil kalitesini açıklamaz.** SimCLR makalesi uyarır: kontrastif yöntemlerin başarısının karşılıklı bilgiden mi, yoksa kaybın özel biçiminden mi geldiği açık değildir (SimCLR §7, Tschannen ve ark. 2019'a atıfla). D2L de aynı noktayı vurgular: daha sıkı bir sınır, daha iyi temsil demek değildir (D2L §37.7.4.2 sonu).
- Aynı kayıp, metin ile görüntüyü hizalamak için CLIP'te kullanılır: iki görünüm yerine bir görüntü ve onun açıklaması pozitif çifttir ([Ders 0022](0022-clip-siglip.html) ve [Aşama 7, Ders 0028](../../asama-7/lessons/0028-clip-ve-siglip-kayiplari.html)).

#### 5. NT-Xent'in gradyanı

Satır *i*'nin kaybı: `ℓ_i = −s_ij + ln Σ_(k≠i) e^(s_ik)`, *s*ᵢₖ = *u*ᵢᵀ*u*ₖ/*τ*. Satırın softmax olasılıkları `p_ik = e^(s_ik)/Σ_(k′≠i) e^(s_(ik′))`, *k* ≠ *i*.

![Türetme kartı: 5. NT-Xent'in gradyanı](gorsel/k1-tur-05.png)

*Türetme kartı: NT-Xent'in gradyanı (adımlar numaralı).*

#### 6. Sıcaklık ve sert negatifler

Sert negatif (hard negative), çapaya pozitif kadar benzeyen ama farklı görüntüden gelen adaydır. Adım 5.3'e göre negatif *k*'nin gradyandaki ağırlığı *p*ᵢₖ/*τ*'dur. Negatiflerin kendi aralarındaki payı:

![Formül: w_k = \frac{p_{ik}}{\sum_{k'\in\mathcal{N}_i} p_{ik'}} = \frac{e^{c_{ik}/\tau}}{\sum_{k'\in\mathcal{N}_i} e^{c_{ik'}/\tau}}, \qquad \mathcal{N}_i = \{k : k \ne i, j\}.](gorsel/k1-form-04.png)

![Türetme kartı: 6. Sıcaklık ve sert negatifler](gorsel/k1-tur-06.png)

*Türetme kartı: Sıcaklık ve sert negatifler (adımlar numaralı).*

SimCLR Tablo 5 (ImageNet, batch 4096): *τ* = 0,05; 0,1; 0,5; 1 için doğrusal yoklama %59,7; %64,4; %60,7; %58,0. Çok küçük *τ* de kötüdür: çıkışın entropisi 1,0'a düşer; gradyan birkaç negatife yığılır ve gürültülü olur. Makale "uygun bir sıcaklık modelin sert negatiflerden öğrenmesine yardım eder" der (SimCLR §5.1). Kodun 2. bölümü ve Şekil 4 paylaşımı sayısal gösterir.

#### 7. SimCLR: artırma bileşimi

![Türetme kartı: 7. SimCLR: artırma bileşimi](gorsel/k1-tur-07.png)

*Türetme kartı: SimCLR: artırma bileşimi (adımlar numaralı).*

#### 8. SimCLR: izdüşüm başlığı ve büyük batch

![Türetme kartı: 8. SimCLR: izdüşüm başlığı ve büyük batch](gorsel/k1-tur-08.png)

*Türetme kartı: SimCLR: izdüşüm başlığı ve büyük batch (adımlar numaralı).*

#### 9. MoCo: kuyruk ve momentum kodlayıcı

![Türetme kartı: 9. MoCo: kuyruk ve momentum kodlayıcı](gorsel/k1-tur-09.png)

*Türetme kartı: MoCo: kuyruk ve momentum kodlayıcı (adımlar numaralı).*

![MoCo: sorgu kodlayıcı gradyanla, anahtar kodlayıcı momentumla güncellenir; anahtarlar kuyruğa girer](gorsel/k1-sek-03.png)

*Şekil 3. MoCo (MoCo §3.2, Şekil 1-2 ve Algoritma 1'in birleşimi). Aynı görüntünün iki görünümü `x_q` ve *x*ₖ. Sorgu kodlayıcı `f_q` gradyanla, anahtar kodlayıcı *f*ₖ momentum güncellemesiyle değişir. Pozitif anahtar *k*₊ aynı batch'ten gelir; negatifler kuyruktadır. Adım sonunda o anki anahtarlar kuyruğa girer, en eski batch çıkar.*

#### 10. SimCLR ile MoCo'nun karşılaştırması

![Tablo](gorsel/k1-tab-01.png)

#### 11. Çöküş

![Türetme kartı: 11. Çöküş](gorsel/k1-tur-10.png)

*Türetme kartı: Çöküş (adımlar numaralı).*

#### 12. Değerlendirme: doğrusal yoklama, k-NN, ince ayar

![Türetme kartı: 12. Değerlendirme: doğrusal yoklama, k-NN, ince ayar](gorsel/k1-tur-11.png)

*Türetme kartı: Değerlendirme: doğrusal yoklama, k-NN, ince ayar (adımlar numaralı).*

### Elle örnek

Dört küçük hesap. Her ara sonucu kâğıda yaz; kodun 1., 2. ve 6. bölümü aynı sayıları basar.

#### Adım 1: NT-Xent, 2 görüntü, 4 görünüm

İki görüntü A ve B. Görünümler düzlemde vektörlerdir. Kod sırası [*a*₁, *b*₁, *a*₂, *b*₂]. Açılar: *a*₁ 0°, *b*₁ 180°, *a*₂ 60°, *b*₂ 120°. Uzunluklar 2; 1; 0,5; 3 (normalleştirme uzunluğu siler). *τ* = 0,5.

- Kosinüsler, cos(*α* − *β*): *c*(*a*₁, *b*₁) = cos 180° = −1; *c*(*a*₁, *a*₂) = cos 60° = 0,5; *c*(*a*₁, *b*₂) = cos 120° = −0,5; *c*(*b*₁, *a*₂) = cos 120° = −0,5; *c*(*b*₁, *b*₂) = cos 60° = 0,5; *c*(*a*₂, *b*₂) = cos 60° = 0,5.
- Satır *a*₁ (pozitif *a*₂): logitler *c*/*τ*: *b*₁: −2; *a*₂: 1; *b*₂: −1. *e*¹ = 2,718282, *e*⁻² = 0,135335, *e*⁻¹ = 0,367879. Payda 3,221497. *p*(*a*₂) = 2,718282/3,221497 = 0,843795. ℓ(*a*₁, *a*₂) = −ln 0,843795 = −1 + ln 3,221497 = −1 + 1,169846 = 0,169846.
- Satır *a*₂ (pozitif *a*₁): logitler *a*₁: 1; *b*₁: −1; *b*₂: 1. Payda 2*e* + *e*⁻¹ = 5,436564 + 0,367879 = 5,804443. *p*(*a*₁) = 0,468311. ℓ(*a*₂, *a*₁) = −1 + ln 5,804443 = −1 + 1,758624 = 0,758624. Burada *b*₂ sert bir negatiftir: çapaya pozitif kadar benzer (*c* = 0,5).
- Satır *b*₁ (pozitif *b*₂): logitler *a*₁: −2; *a*₂: −1; *b*₂: 1. Satır *a*₁ ile aynı küme: ℓ(*b*₁, *b*₂) = 0,169846. Satır *b*₂ (pozitif *b*₁): *a*₁: −1; *b*₁: 1; *a*₂: 1: ℓ(*b*₂, *b*₁) = 0,758624.
- Toplam: *L* = (1/4)(0,169846 + 0,169846 + 0,758624 + 0,758624) = 1,856940/4 = 0,464235.

#### Adım 2: aynı satırın gradyanı

- Satır *a*₂'nin olasılıkları: *p*(*a*₁) = 0,468311, *p*(*b*₁) = *e*⁻¹/5,804443 = 0,063379, *p*(*b*₂) = 0,468311. Toplam 1.
- Logite göre (Bölüm 5.1): *p* − **1**[*k* = *a*₁] = (−0,531689; 0,063379; 0,468311). Pozitif yukarı, en sert negatif *b*₂ kolay negatif *b*₁'in 7,4 katı itilir (0,468311/0,063379).
- Birim vektörler: `u_(a_1) = (1, 0)`, `u_(b_1) = (−1, 0)`, `u_(a_2) = (0,5; 0,866025)`, `u_(b_2) = (−0,5; 0,866025)`.
- Σₖ *p*ₖ*u*ₖ = 0,468311(1, 0) + 0,063379(−1, 0) + 0,468311(−0,5; 0,866025) = (0,170777; 0,405569).
- Bölüm 5.3: `∂ℓ/∂u_(a_2) = (1/0,5)[(0,170777; 0,405569) − (1, 0)] = (−1,658447; 0,811138)`.
- Bölüm 5.4: `u_(a_2)·g = 0,5(−1,658447) + 0,866025(0,811138) = −0,829224 + 0,702466 = −0,126757`. Radyal bileşeni çıkar: `g − (−0,126757) u_(a_2) = (−1,595069; 0,920913)`. `‖z_(a_2)‖ = 0,5`'e böl: `∂ℓ/∂z_(a_2) = (−3,190137; 1,841826)`. Bu vektör `u_(a_2)`'ye diktir: 0,5(−3,190137) + 0,866025(1,841826) = 0.

#### Adım 3: sıcaklığın negatif paylarına etkisi

Pozitif kosinüs 0,8; negatifler 0,7; 0,4; 0,1; −0,2; −0,5. *τ* = 0,5:

- `e^(c/τ)`: negatifler `e^(1,4) = 4,0552`; `e^(0,8) = 2,2255`; `e^(0,2) = 1,2214`; `e^(−0,4) = 0,6703`; *e*⁻¹ = 0,3679. Toplam 8,5403. Pozitif `e^(1,6) = 4,9530`.
- Negatif payları: 4,0552/8,5403 = 0,4748; 0,2606; 0,1430; 0,0785; 0,0431.
- *p*₊ = 4,9530/(4,9530 + 8,5403) = 0,3671.
- En sert / en kolay: `e^((0,7 + 0,5)/0,5) = e^(2,4) = 11,0`. *τ* = 0,1'de *e*¹² = 1,63×10⁵: en sert negatif payın %95'ini alır.

#### Adım 4: EMA ve çöküş değeri

- EMA, skaler, *m* = 0,9, *θ*ₖ⁽⁰⁾ = 0, `θ_q^((1)) = 1`, `θ_q^((2)) = 2`. Adım 1: 0,9·0 + 0,1·1 = 0,1. Adım 2: 0,9·0,1 + 0,1·2 = 0,29. Kapalı biçim: 0,9²·0 + 0,1(0,9·1 + 2) = 0,29. Anahtar kodlayıcı, sorgunun 2'ye çıkmasını çok geriden izler.
- Çöküş, Adım 1'deki batch'te: dört temsil aynı olsun. Her logit 1/0,5 = 2. ℓ = −2 + ln(3*e*²) = ln 3 = 1,0986. Adım 1'deki 0,464'ten büyük: NT-Xent çöküşü ödüllendirmez. Hizalama kaybı ise çöküşte −1'dir, Adım 1'de −(1/4)(0,5·4) = −0,5: yalnız hizalama çöküşü tercih eder.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0011_simclr_moco.py`. Çalıştırma (GPU kuralı, tek GPU süreci):

```
asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe -u asama-5\kod\0011_simclr_moco.py
```

Ortam: Python 3.12, PyTorch 2.15.0+cu132, torchvision 0.29.2, NumPy, Matplotlib. GPU: RTX 5070 Ti (canlı uygulama yaklaşık 7 GB tutar). Toplam süre 428 saniye; tepe GPU belleği SimCLR'da 3,03 GiB. Tohum sabit; cuDNN'in hızlı algoritma seçimi (`benchmark`) açık olduğu için eğitim sayıları çalıştırmadan çalıştırmaya son basamakta oynayabilir. Hiçbir ağırlık indirilmez; CIFAR-10 `asama-5/veri/cifar-10-batches-py` altındaki pickle dosyalarından okunur ve bütünüyle GPU'ya konur (150 MB).

**Yardımcı parçalar.**

- `nt_xent_dongu`: denklem (1)'in döngülü, tanıma birebir yazımı. `nt_xent`: matris biçimi; 2*N*×2*N* benzerlik, köşegen −∞, satır başına `cross_entropy`, hedef *j*(*i*).
- `kirp_boyutla`: örnek başına rastgele kırp + yeniden boyutla + çevir. Her örneğin kutusu bir afin matrise yazılır; `affine_grid` + `grid_sample` bütün batch'i tek çağrıda işler. torchvision'un `RandomResizedCrop`'undan farkı: kutu görüntüden taşarsa yeniden çekmek yerine kenara kırpılır.
- `renk_boz`: SimCLR Ek A'daki renk titretme (olasılık 0,8) ve gri tonlama (olasılık 0,2), güç *s* = 0,5. Sıra sabit; ton kayması YIQ uzayında döndürmeyle yaklaşık yapılır (torchvision HSV kullanır).
- `kodlayici`: torchvision ResNet-18; kök 3×3/1, en büyük havuzlama yok, `fc` kaldırılır; *h* 512 boyut. `SimCLRAg`: *f* + *g* (512 → 512 → 128).
- `momentum_guncelle`: denklem (2). `Kuyruk`: halka tampon; yazma göstergesi *N* ilerler, *K*'de başa döner: en eski batch'in üstüne yazılır. `moco_kayip`: Algoritma 1'in `l_pos`, `l_neg`, hedef 0. `parcali_ileri`: karıştırılmış BN taklidi.
- `dogrusal_yoklama`: standartlaştırılmış dondurulmuş öznitelik + tek doğrusal katman, Adam, 100 epoch. `knn`: kosinüs, *k* = 20, çoğunluk oyu. `ince_ayar`: bütün ağ, %10 etiket, 30 epoch.
- Karışık duyarlık: ileri geçiş bfloat16 otomatik dönüşümle (`autocast`); kayıp float32'de hesaplanır (Hata 6).

**Bölümler ve eşikler.**

1. NT-Xent elle örnek (float64): elle hesapla fark < 10⁻⁶ (elle değerler 6 basamağa yuvarlıdır); döngü ile matris farkı < 10⁻¹²; gradyan formülleri autograd ile.
2. Sıcaklık: negatif payları tablosu, Şekil 4.
3. InfoNCE: her *I* ve *N* için ortalama tahmin ≤ *I* + 0,02 (örnekleme payı) ve ≤ ln *N*.
4. Renk histogramı kestirmesi: kırpma + renk bozma, eşi bulmayı belirgin düşürmeli.
5. SimCLR: kayıp ilk epoch'tan en az 0,5 düşmeli.
6. MoCo: EMA kapalı biçimle fark < 10⁻¹², FIFO sırası, kayıp = denklem (1); kısa eğitim.
7. Değerlendirme: SimCLR *h*'nin doğrusal yoklaması rastgele kodlayıcıdan en az 10 puan iyi; *h* *z*'den iyi; %10 etiketle SimCLR başlangıçlı ince ayar rastgele başlangıçlıdan iyi.
8. Çöküş: yalnız hizalama ile 300 adımda boyut başına std < 0,01 ve farklı görüntülerin ortalama kosinüsü > 0,9.

```
"""Ders 0011 — Kontrastif öğrenme: SimCLR ve MoCo.

Bölümler:
  1. NT-Xent sıfırdan: elle örnek (2 görüntü, 4 görünüm), döngü ve matris sürümü,
     cross_entropy ile eşitlik, gradyan formülleri autograd ile
  2. Sıcaklık ve sert negatifler: negatif ağırlıkları tau'ya göre
  3. InfoNCE alt sınırı: korelasyonlu Gauss çiftinde ln N - L <= I(X;Y) ve <= ln N
  4. Artırma: renk histogramı kestirmesi (yalnız kırpma ve kırpma + renk bozma)
  5. SimCLR: CIFAR-10'da küçük ResNet-18, kısa eğitim (GPU, AMP)
  6. MoCo: momentum kodlayıcı ve kuyruk; birim denetimleri ve kısa eğitim
  7. Değerlendirme: doğrusal yoklama, k-NN, %10 etiketle ince ayar; h ve z karşılaştırması
  8. Çöküş: yalnız pozitif çifti yaklaştıran kayıp
Çalıştırma (GPU için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-5/kod/0011_simclr_moco.py
Tohum sabit. Veri: asama-5/veri/cifar-10-batches-py.
"""
import math
import pickle
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                          # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "cifar-10-batches-py"
t_bas = time.time()
sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe karakter


def tohum(s):
    # Python, NumPy ve PyTorch (CPU + GPU) üreteçlerini aynı tohuma kur.
    np.random.seed(s)
    torch.manual_seed(s)


tohum(0)
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True          # sabit girdi boyunda en hızlı evrişim algoritmasını seç
print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, cihaz {cihaz}")


# ---------------------------------------------------------------------------
# 1. NT-Xent sıfırdan
# ---------------------------------------------------------------------------
def nt_xent_dongu(z, n, tau):
    """SimCLR denklem (1)'i döngüyle, tanımdaki gibi hesaplar.

    z: (2n, d). Sıra: [görüntü 1..n'nin 1. görünümü, görüntü 1..n'nin 2. görünümü].
    i'nin pozitifi j = (i + n) mod 2n. Payda k != i bütün terimleri toplar.
    """
    u = z / z.norm(dim=1, keepdim=True)        # l2 normalleştirme
    toplam = 0.0
    for i in range(2 * n):
        j = (i + n) % (2 * n)
        pay = torch.exp(u[i] @ u[j] / tau)
        payda = sum(torch.exp(u[i] @ u[k] / tau) for k in range(2 * n) if k != i)
        toplam = toplam - torch.log(pay / payda)   # l(i, j)
    return toplam / (2 * n)                    # bütün (i,j) ve (j,i) çiftlerinin ortalaması


def nt_xent(z, tau):
    """NT-Xent, matris biçimi: 2n x 2n benzerlik, köşegen maskeli, satır başına cross_entropy."""
    n2 = z.shape[0]
    n = n2 // 2
    u = F.normalize(z, dim=1)                  # u_i = z_i / ||z_i||
    s = u @ u.T / tau                          # s_ik = cos(z_i, z_k) / tau
    maske = torch.eye(n2, dtype=torch.bool, device=z.device)
    s = s.masked_fill(maske, float("-inf"))    # k = i terimi paydaya girmez: exp(-inf) = 0
    hedef = torch.cat([torch.arange(n, n2), torch.arange(0, n)]).to(z.device)  # i'nin pozitifi
    return F.cross_entropy(s, hedef)           # ortalama -log softmax(s_i)[j]


print("\n=== 1. NT-Xent: elle örnek ===")
# İki görüntü (A, B), her birinin iki görünümü. Sıra: [a1, b1, a2, b2].
# Açılar: a1 0°, a2 60°, b1 180°, b2 120°. Uzunluklar 1 değil: normalleştirme sınansın.
aci = torch.tensor([0.0, 180.0, 60.0, 120.0], dtype=torch.float64) * math.pi / 180
uzunluk = torch.tensor([2.0, 1.0, 0.5, 3.0], dtype=torch.float64)
z_el = torch.stack([torch.cos(aci), torch.sin(aci)], 1) * uzunluk[:, None]
tau = 0.5
u_el = F.normalize(z_el, dim=1)
print("kosinüs matrisi (sıra a1, b1, a2, b2):")
print(np.round((u_el @ u_el.T).numpy(), 4))
el = {"l(a1,a2)": 0.169846, "l(a2,a1)": 0.758624, "L": 0.464235}   # metindeki elle hesap
L_dongu = nt_xent_dongu(z_el, 2, tau)
L_matris = nt_xent(z_el, tau)
s_el = (u_el @ u_el.T / tau).masked_fill(torch.eye(4, dtype=torch.bool), float("-inf"))
satir = -F.log_softmax(s_el, dim=1)
print(f"l(a1,a2) = {satir[0, 2].item():.6f}  (elle {el['l(a1,a2)']})")
print(f"l(b1,b2) = {satir[1, 3].item():.6f}")
print(f"l(a2,a1) = {satir[2, 0].item():.6f}  (elle {el['l(a2,a1)']})")
print(f"l(b2,b1) = {satir[3, 1].item():.6f}")
print(f"L döngü = {L_dongu.item():.6f}, L matris = {L_matris.item():.6f}, elle {el['L']}")
fark_el = max(abs(satir[0, 2].item() - el["l(a1,a2)"]), abs(satir[2, 0].item() - el["l(a2,a1)"]),
              abs(L_matris.item() - el["L"]))
print(f"elle hesapla en büyük fark {fark_el:.1e} (eşik 1e-6): {'GEÇTİ' if fark_el < 1e-6 else 'KALDI'}")
print(f"|döngü - matris| = {abs(L_dongu - L_matris).item():.1e} (eşik 1e-12): "
      f"{'GEÇTİ' if abs(L_dongu - L_matris).item() < 1e-12 else 'KALDI'}")

# Gradyan 1: benzerlik matrisine göre. S'yi serbest yaprak yap (simetri bağı yok).
S = (u_el @ u_el.T).clone().requires_grad_(True)
s_t = (S / tau).masked_fill(torch.eye(4, dtype=torch.bool), float("-inf"))
hedef_el = torch.tensor([2, 3, 0, 1])
F.cross_entropy(s_t, hedef_el).backward()
p = torch.softmax(s_t.detach(), dim=1)
formul = (p - F.one_hot(hedef_el, 4).double()) / (tau * 4)   # (p_ik - 1[k=j]) / (tau * 2N)
formul.fill_diagonal_(0.0)
print("dL/ds formülü (satır a2):", np.round(formul[2].numpy() * tau * 4, 6), "x 1/(tau*2N)")
print(f"|autograd - formül| = {(S.grad - formul).abs().max().item():.1e} (eşik 1e-12)")

# Gradyan 2: tek satır kaybının birim vektör u_i'ye göre gradyanı.
u_yap = u_el.clone().requires_grad_(True)
s_y = (u_yap @ u_yap.T / tau).masked_fill(torch.eye(4, dtype=torch.bool), float("-inf"))
l_a2 = -F.log_softmax(s_y[2], dim=0)[0]        # l(a2, a1): çapa a2, pozitif a1
g_u = torch.autograd.grad(l_a2, u_yap)[0][2]   # yalnız u_a2'ye göre (u_a2 sütunda da var: bakınız metin)
p2 = torch.softmax(s_y[2].detach(), dim=0)
g_formul = (sum(p2[k] * u_el[k] for k in [0, 1, 3]) - u_el[0]) / tau
print(f"dl/du_a2 autograd {np.round(g_u.numpy(), 6)}, formül {np.round(g_formul.numpy(), 6)}")
print(f"|fark| = {(g_u - g_formul).abs().max().item():.1e}")

# Gradyan 3: normalleştirmeden geçiş, z'ye göre: (I - u u^T)/||z|| * dl/du
z_yap = z_el.clone().requires_grad_(True)
u_z = F.normalize(z_yap, dim=1)
u_sabit = u_z.detach()
s_z = torch.stack([u_z[2] @ u_sabit[k] for k in range(4)]) / tau   # çapa a2 türevlenir, diğerleri sabit
s_z = s_z.masked_fill(torch.arange(4) == 2, float("-inf"))
l_z = -F.log_softmax(s_z, dim=0)[0]
g_z = torch.autograd.grad(l_z, z_yap)[0][2]
P = torch.eye(2, dtype=torch.float64) - torch.outer(u_el[2], u_el[2])
g_z_formul = P @ g_formul / z_el[2].norm()
print(f"dl/dz_a2 autograd {np.round(g_z.numpy(), 6)}, formül {np.round(g_z_formul.numpy(), 6)}")
print(f"|fark| = {(g_z - g_z_formul).abs().max().item():.1e}; g_z . u_a2 = {(g_z @ u_el[2]).item():.1e}"
      " (radyal bileşen 0)")


# ---------------------------------------------------------------------------
# 2. Sıcaklık ve sert negatifler
# ---------------------------------------------------------------------------
print("\n=== 2. Sıcaklık: gradyanın negatiflere paylaşımı ===")
poz = 0.8
neg = torch.tensor([0.7, 0.4, 0.1, -0.2, -0.5], dtype=torch.float64)   # en sert 0.7
print("negatif kosinüsler:", neg.tolist(), " pozitif:", poz)
print(" tau   | p+     | negatif payları (p_k / sum p_neg)          | 1-p+   | en sert / en kolay")
taular = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
paylar = []
for t in taular:
    logit = torch.cat([torch.tensor([poz], dtype=torch.float64), neg]) / t
    pr = torch.softmax(logit, 0)
    pay = pr[1:] / pr[1:].sum()
    paylar.append(pay.numpy())
    print(f" {t:<5} | {pr[0].item():.4f} | {np.array2string(pay.numpy(), precision=4)} | "
          f"{1 - pr[0].item():.4f} | {(pr[1] / pr[-1]).item():.3g}")

t_ince = np.logspace(-2, 1, 200)
en_sert_pay = []
for t in t_ince:
    w = np.exp(neg.numpy() / t)
    en_sert_pay.append(w[0] / w.sum())
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].semilogx(t_ince, en_sert_pay, color="C0")
ax[0].axhline(1 / len(neg), color="gray", ls="--", lw=1)
ax[0].text(3, 1 / len(neg) + 0.03, "düzgün (1/5)", color="gray", fontsize=9)
ax[0].set_xlabel("sıcaklık τ (log)")
ax[0].set_ylabel("en sert negatifin gradyan payı")
ax[0].set_title("τ küçüldükçe gradyan en sert negatife yığılır")
genislik = 0.25
for i, t in enumerate([0.1, 0.5, 2.0]):
    ax[1].bar(np.arange(len(neg)) + (i - 1) * genislik, paylar[taular.index(t)], genislik, label=f"τ = {t}")
ax[1].set_xticks(np.arange(len(neg)), [f"{c:.1f}" for c in neg.tolist()])
ax[1].set_xlabel("negatifin kosinüs benzerliği")
ax[1].set_ylabel("gradyandaki pay")
ax[1].legend()
ax[1].set_title("negatif başına pay")
fig.tight_layout()
fig.savefig(CIKTI / "0011_sicaklik.png", dpi=130)
plt.close(fig)


# ---------------------------------------------------------------------------
# 3. InfoNCE alt sınırı
# ---------------------------------------------------------------------------
print("\n=== 3. InfoNCE: ln N - L <= I(X;Y) ve <= ln N ===")


def pmi_gauss(x, y, rho):
    # Standart iki değişkenli Gauss, korelasyon rho: ln p(x,y) - ln p(x) - ln p(y).
    return (-0.5 * math.log(1 - rho ** 2)
            - (rho ** 2 * x ** 2 - 2 * rho * x * y + rho ** 2 * y ** 2) / (2 * (1 - rho ** 2)))


ureteç = torch.Generator().manual_seed(1)
sonuc_mi = {}
I_list = [0.5, 1.0, 2.0, 4.0]
print(" I (nat) | N=2    N=16   N=128  | ln N: 0.693 2.773 4.852")
gecti_mi = True
for I in I_list:
    rho = math.sqrt(1 - math.exp(-2 * I))      # I = -0.5 ln(1 - rho^2) tersi
    satir_mi = []
    for N in [2, 16, 128]:
        tahmin = []
        for _ in range(400):
            x = torch.randn(N, generator=ureteç, dtype=torch.float64)
            y = rho * x + math.sqrt(1 - rho ** 2) * torch.randn(N, generator=ureteç, dtype=torch.float64)
            T = pmi_gauss(x[:, None], y[None, :], rho)          # T_ij = pmi(x_i, y_j); köşegen pozitif
            L = F.cross_entropy(T, torch.arange(N))             # InfoNCE kaybı
            tahmin.append(math.log(N) - L.item())
        e = float(np.mean(tahmin))
        satir_mi.append(e)
        if e > I + 0.02 or e > math.log(N) + 1e-9:
            gecti_mi = False
    sonuc_mi[I] = satir_mi
    print(f" {I:<7} | " + "  ".join(f"{v:.3f}" for v in satir_mi))
print(f"her tahmin <= I (+0.02 örnekleme payı) ve <= ln N: {'GEÇTİ' if gecti_mi else 'KALDI'}")


# ---------------------------------------------------------------------------
# Veri: CIFAR-10 doğrudan pickle'dan, bütünüyle GPU'ya
# ---------------------------------------------------------------------------
def cifar_oku(dosyalar):
    xs, ys = [], []
    for d in dosyalar:
        with open(VERI / d, "rb") as f:
            sozluk = pickle.load(f, encoding="bytes")
        xs.append(sozluk[b"data"].reshape(-1, 3, 32, 32))
        ys.append(np.array(sozluk[b"labels"]))
    return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))


x_egitim, y_egitim = cifar_oku([f"data_batch_{i}" for i in range(1, 6)])
x_test, y_test = cifar_oku(["test_batch"])
x_egitim, y_egitim = x_egitim.to(cihaz), y_egitim.to(cihaz)   # uint8, 150 MB
x_test, y_test = x_test.to(cihaz), y_test.to(cihaz)
ORT = torch.tensor([0.4914, 0.4822, 0.4465], device=cihaz).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616], device=cihaz).view(1, 3, 1, 1)
print(f"\nCIFAR-10: eğitim {tuple(x_egitim.shape)}, test {tuple(x_test.shape)}")


# ---------------------------------------------------------------------------
# GPU'da örnek başına artırma (SimCLR Ek A; CIFAR için Ek B.9: renk gücü 0.5, bulanıklık yok)
# ---------------------------------------------------------------------------
def kirp_boyutla(x, olcek=(0.08, 1.0), oran=(3 / 4, 4 / 3), cevir=True):
    """Rastgele kırp + 32x32'ye yeniden boyutla + yatay çevir; her örnek kendi parametresiyle.

    x: (B,3,32,32) float [0,1]. Alan payı a ~ U(olcek), en-boy r: log r ~ U(log oran).
    Kesir cinsinden genişlik w = sqrt(a r), yükseklik h = sqrt(a / r) (1'e kırpılır).
    affine_grid normalize koordinatta çalışır: çıkış x_o -> girdi w*x_o + cx.
    """
    B = x.shape[0]
    a = torch.empty(B, device=x.device).uniform_(*olcek)
    logr = torch.empty(B, device=x.device).uniform_(math.log(oran[0]), math.log(oran[1]))
    r = torch.exp(logr)
    w = torch.sqrt(a * r).clamp(max=1.0)
    h = torch.sqrt(a / r).clamp(max=1.0)
    cx = (torch.rand(B, device=x.device) * 2 - 1) * (1 - w)    # kutu görüntü içinde kalsın
    cy = (torch.rand(B, device=x.device) * 2 - 1) * (1 - h)
    isaret = torch.where(torch.rand(B, device=x.device) < 0.5, -1.0, 1.0) if cevir else torch.ones(B, device=x.device)
    theta = torch.zeros(B, 2, 3, device=x.device)
    theta[:, 0, 0] = w * isaret
    theta[:, 0, 2] = cx
    theta[:, 1, 1] = h
    theta[:, 1, 2] = cy
    izgara = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, izgara, mode="bilinear", padding_mode="reflection", align_corners=False)


def gri(x):
    # ITU-R 601 parlaklık ağırlıkları (torchvision rgb_to_grayscale ile aynı)
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def renk_boz(x, s=0.5, p_titre=0.8, p_gri=0.2):
    """Renk titretme (parlaklık, karşıtlık, doygunluk, ton; güç 0.8s, 0.8s, 0.8s, 0.2s), p=0.8;
    ardından gri tonlama p=0.2. Sıra sabittir (torchvision sırayı karıştırır). Ton kayması YIQ
    uzayında I-Q düzleminde döndürme ile yaklaşık yapılır (torchvision HSV kullanır)."""
    B = x.shape[0]
    d = x.device
    b, c, sa, hu = 0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s
    uygula = (torch.rand(B, 1, 1, 1, device=d) < p_titre).float()
    y = x
    f_b = torch.empty(B, 1, 1, 1, device=d).uniform_(1 - b, 1 + b)
    y = (y * f_b).clamp(0, 1)                                          # parlaklık
    f_c = torch.empty(B, 1, 1, 1, device=d).uniform_(1 - c, 1 + c)
    m = gri(y).mean(dim=(1, 2, 3), keepdim=True)
    y = ((y - m) * f_c + m).clamp(0, 1)                                # karşıtlık
    f_s = torch.empty(B, 1, 1, 1, device=d).uniform_(1 - sa, 1 + sa)
    g = gri(y)
    y = ((y - g) * f_s + g).clamp(0, 1)                                # doygunluk
    teta = torch.empty(B, device=d).uniform_(-hu, hu) * 2 * math.pi    # ton: açı
    rgb2yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=d)
    yiq2rgb = torch.linalg.inv(rgb2yiq)
    cs, sn = torch.cos(teta), torch.sin(teta)
    R = torch.zeros(B, 3, 3, device=d)
    R[:, 0, 0] = 1
    R[:, 1, 1], R[:, 1, 2], R[:, 2, 1], R[:, 2, 2] = cs, -sn, sn, cs
    M = yiq2rgb @ R @ rgb2yiq                                          # (B,3,3)
    y = torch.einsum("bij,bjhw->bihw", M, y).clamp(0, 1)
    x = uygula * y + (1 - uygula) * x
    gri_yap = (torch.rand(B, 1, 1, 1, device=d) < p_gri).float()
    return gri_yap * gri(x).expand_as(x) + (1 - gri_yap) * x


def norm(x):
    return (x - ORT) / STD


def simclr_artir(xu8, s=0.5):
    x = xu8.float() / 255
    return norm(renk_boz(kirp_boyutla(x), s=s))


# ---------------------------------------------------------------------------
# 4. Renk histogramı kestirmesi
# ---------------------------------------------------------------------------
print("\n=== 4. Artırma: renk histogramı kestirmesi (SimCLR §3.1, Şekil 6) ===")


def renk_hist(x, kutu=8):
    # x: (B,3,32,32) [0,1]. Kanal başına 8 kutulu histogram, birleştir, l1 normalize -> (B, 24)
    q = (x * kutu).long().clamp(max=kutu - 1)
    h = F.one_hot(q, kutu).float().sum(dim=(2, 3))                    # (B,3,kutu)
    h = h.flatten(1)
    return h / h.sum(1, keepdim=True)


def hist_bulma(xu8, renk):
    # İki görünüm üret; 1. görünümün histogramına en yakın 2. görünüm (l1) doğru eş mi?
    x = xu8.float() / 255
    v1 = kirp_boyutla(x)
    v2 = kirp_boyutla(x)
    if renk:
        v1, v2 = renk_boz(v1), renk_boz(v2)
    h1, h2 = renk_hist(v1), renk_hist(v2)
    uzak = torch.cdist(h1, h2, p=1)                                   # (B,B)
    return (uzak.argmin(1) == torch.arange(len(x), device=x.device)).float().mean().item()


tohum(2)
alt = x_egitim[:1000]
for ad, renk in [("yalnız kırpma", False), ("kırpma + renk bozma (s=0.5)", True)]:
    print(f"{ad:<28}: 1000 aday içinde eşi bulma doğruluğu {hist_bulma(alt, renk):.3f} (şans 0.001)")

# Şekil: görünümler
tohum(3)
ornek = x_egitim[[0, 1, 4, 7]].float() / 255
sutunlar = [("özgün", ornek)]
for k in range(3):
    sutunlar.append((f"kırpma {k + 1}", kirp_boyutla(ornek)))
for k in range(3):
    sutunlar.append((f"kırpma+renk {k + 1}", renk_boz(kirp_boyutla(ornek))))
fig, ax = plt.subplots(4, len(sutunlar), figsize=(1.45 * len(sutunlar), 6.2))
for j, (ad, v) in enumerate(sutunlar):
    for i in range(4):
        ax[i, j].imshow(v[i].permute(1, 2, 0).cpu().numpy())
        ax[i, j].axis("off")
    ax[0, j].set_title(ad, fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0011_gorunumler.png", dpi=130)
plt.close(fig)


# ---------------------------------------------------------------------------
# Model: CIFAR için ResNet-18 (SimCLR Ek B.9: ilk 7x7/2 evrişim yerine 3x3/1, en büyük havuzlama yok)
# ---------------------------------------------------------------------------
def kodlayici():
    m = torchvision.models.resnet18(num_classes=10)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Identity()                       # çıkış h: küresel ortalama havuzlamadan sonra 512 boyut
    return m


class SimCLRAg(nn.Module):
    def __init__(self, z_boyut=128):
        super().__init__()
        self.f = kodlayici()
        # izdüşüm başlığı g: z = W2 ReLU(W1 h) (SimCLR §2.1)
        self.g = nn.Sequential(nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Linear(512, z_boyut))

    def forward(self, x):
        h = self.f(x)
        return h, self.g(h)


def kosinus_lr(adim, toplam, taban, isinma):
    # doğrusal ısınma, sonra yeniden başlatmasız kosinüs sönümü
    if adim < isinma:
        return taban * (adim + 1) / isinma
    q = (adim - isinma) / max(1, toplam - isinma)
    return taban * 0.5 * (1 + math.cos(math.pi * q))


@torch.no_grad()
def oznitelik(f, x_u8, bs=1000, bas=False):
    # Artırmasız, eval kipinde öznitelik; bas=True ise başlıktan da geçir (z).
    f.eval()
    cikis = []
    for i in range(0, len(x_u8), bs):
        x = norm(x_u8[i:i + bs].float() / 255).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = f(x)
        if bas:
            o = o[1]
        elif isinstance(o, tuple):
            o = o[0]
        cikis.append(o.float())
    return torch.cat(cikis)


@torch.no_grad()
def knn(oz_e, y_e, oz_t, y_t, k=20):
    # Kosinüs benzerliğiyle en yakın k eğitim örneğinin çoğunluk oyu.
    a = F.normalize(oz_e, dim=1)
    b = F.normalize(oz_t, dim=1)
    dogru = 0
    for i in range(0, len(b), 1000):
        s = b[i:i + 1000] @ a.T
        idx = s.topk(k, dim=1).indices
        oy = F.one_hot(y_e[idx], 10).sum(1)
        dogru += (oy.argmax(1) == y_t[i:i + 1000]).sum().item()
    return dogru / len(b)


SIMCLR_EPOCH = 20
BS = 512
TAU_SIMCLR = 0.5
print(f"\n=== 5. SimCLR: ResNet-18 (CIFAR kökü), {SIMCLR_EPOCH} epoch, batch {BS}, tau {TAU_SIMCLR} ===")
tohum(0)
simclr = SimCLRAg().to(cihaz).to(memory_format=torch.channels_last)
print(f"parametre: kodlayıcı f {sum(p.numel() for p in simclr.f.parameters()) / 1e6:.2f} M, "
      f"başlık g {sum(p.numel() for p in simclr.g.parameters()) / 1e6:.2f} M")
adim_epoch = len(x_egitim) // BS               # son eksik batch atılır
toplam_adim = SIMCLR_EPOCH * adim_epoch
opt = torch.optim.SGD(simclr.parameters(), lr=0.0, momentum=0.9, weight_decay=5e-4)
taban_lr = 0.06 * BS / 256 * 4                 # 0.48
torch.cuda.reset_peak_memory_stats()
kayip_simclr, knn_simclr = [], []
adim = 0
t0 = time.time()
for ep in range(SIMCLR_EPOCH):
    simclr.train()
    sira = torch.randperm(len(x_egitim), device=cihaz)
    toplam = 0.0
    for b in range(adim_epoch):
        idx = sira[b * BS:(b + 1) * BS]
        xb = x_egitim[idx]
        x2 = torch.cat([simclr_artir(xb), simclr_artir(xb)]).contiguous(memory_format=torch.channels_last)
        for gr in opt.param_groups:
            gr["lr"] = kosinus_lr(adim, toplam_adim, taban_lr, adim_epoch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, z = simclr(x2)
        loss = nt_xent(z.float(), TAU_SIMCLR)  # kayıp float32'de: exp(s/tau) taşmasın
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        toplam += loss.item()
        adim += 1
    kayip_simclr.append(toplam / adim_epoch)
    if ep % 5 == 4 or ep == 0:
        oe = oznitelik(simclr, x_egitim[:10000])
        ot = oznitelik(simclr, x_test[:2000])
        knn_simclr.append((ep + 1, knn(oe, y_egitim[:10000], ot, y_test[:2000])))
        print(f"epoch {ep + 1:>2}: kayıp {kayip_simclr[-1]:.4f}, k-NN (10k banka, 2k test) "
              f"{knn_simclr[-1][1]:.3f}, süre {time.time() - t0:.0f} s")
sure_simclr = time.time() - t0
print(f"SimCLR süresi {sure_simclr:.0f} s, tepe GPU belleği "
      f"{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
L_son = kayip_simclr[-1]
print(f"son kayıp {L_son:.4f}; ln(2N-1) = {math.log(2 * BS - 1):.4f}; "
      f"gösterge ln(2N-1) - L = {math.log(2 * BS - 1) - L_son:.3f} nat (bkz. metin: negatifler bağımsız değil)")
print(f"kayıp azaldı mı (ilk {kayip_simclr[0]:.4f} -> son {L_son:.4f}): "
      f"{'GEÇTİ' if L_son < kayip_simclr[0] - 0.5 else 'KALDI'}")


# ---------------------------------------------------------------------------
# 6. MoCo
# ---------------------------------------------------------------------------
print("\n=== 6. MoCo: momentum kodlayıcı ve kuyruk ===")


@torch.no_grad()
def momentum_guncelle(f_k, f_q, m):
    # theta_k <- m theta_k + (1 - m) theta_q   (MoCo denklem 2). Yalnız parametreler.
    for pk, pq in zip(f_k.parameters(), f_q.parameters()):
        pk.mul_(m).add_(pq.detach(), alpha=1 - m)


# Birim denetimi 1: EMA kapalı biçimi
tohum(4)
aq = nn.Linear(3, 2).double()
ak = nn.Linear(3, 2).double()
ak.load_state_dict(aq.state_dict())            # f_k.params = f_q.params (başlangıç)
theta0 = aq.weight.detach().clone()
m_dene = 0.9
gecmis = []
for t in range(1, 6):
    with torch.no_grad():
        aq.weight.add_(torch.randn_like(aq.weight))   # sorgu kodlayıcı "eğitimle" değişir
    gecmis.append(aq.weight.detach().clone())
    momentum_guncelle(ak, aq, m_dene)
kapali = m_dene ** 5 * theta0 + sum((1 - m_dene) * m_dene ** (5 - s) * gecmis[s - 1] for s in range(1, 6))
print(f"EMA: |theta_k - kapalı biçim| = {(ak.weight - kapali).abs().max().item():.1e} (eşik 1e-12)")
print(f"etkin pencere 1/(1-m): m=0.9 -> {1 / (1 - 0.9):.0f}, m=0.99 -> {1 / (1 - 0.99):.0f}, "
      f"m=0.999 -> {1 / (1 - 0.999):.0f} adım")


class Kuyruk:
    """K anahtarlık FIFO sözlük. En eski mini-batch çıkar, yenisi girer."""
    def __init__(self, K, d, dev):
        self.k = F.normalize(torch.randn(K, d, device=dev), dim=1)   # rastgele başlangıç
        self.ptr = 0
        self.K = K

    @torch.no_grad()
    def ekle(self, anahtar):
        n = anahtar.shape[0]
        assert self.K % n == 0                 # batch K'yi böler: yazma hep bitişik
        self.k[self.ptr:self.ptr + n] = anahtar
        self.ptr = (self.ptr + n) % self.K


# Birim denetimi 2: FIFO
kq = Kuyruk(6, 1, "cpu")
for v in range(5):
    kq.ekle(torch.full((2, 1), float(v)))
print("kuyruk (K=6, 5 batch x 2 eklendi):", kq.k.flatten().tolist(), "-> en eski 0 ve 1 çıktı")


def moco_kayip(q, k, kuyruk, tau):
    # Algoritma 1: l_pos (N,1), l_neg (N,K), logit (N,1+K), hedef 0. Denklem (1).
    l_pos = (q * k).sum(1, keepdim=True)
    l_neg = q @ kuyruk.T
    logit = torch.cat([l_pos, l_neg], 1) / tau
    return F.cross_entropy(logit, torch.zeros(len(q), dtype=torch.long, device=q.device))


# Birim denetimi 3: kayıp = denklem (1)'in doğrudan yazımı
tohum(5)
q_ = F.normalize(torch.randn(3, 4, dtype=torch.float64), dim=1)
k_ = F.normalize(torch.randn(3, 4, dtype=torch.float64), dim=1)
kuy_ = F.normalize(torch.randn(5, 4, dtype=torch.float64), dim=1)
dogrudan = torch.stack([-torch.log(torch.exp(q_[i] @ k_[i] / 0.2) /
                                   (torch.exp(q_[i] @ k_[i] / 0.2) + torch.exp(kuy_ @ q_[i] / 0.2).sum()))
                        for i in range(3)]).mean()
print(f"MoCo kaybı: |cross_entropy - denklem (1)| = {(moco_kayip(q_, k_, kuy_, 0.2) - dogrudan).abs().item():.1e}")


class MoCoAg(nn.Module):
    def __init__(self, z_boyut=128):
        super().__init__()
        self.f = kodlayici()
        self.fc = nn.Linear(512, z_boyut)      # MoCo v1: GAP sonrası tek doğrusal katman, 128 boyut

    def forward(self, x):
        h = self.f(x)
        return h, self.fc(h)


def parcali_ileri(ag, x, parca=4):
    # Tek GPU'da "karıştırılmış BN" taklidi: batch'i 4 parçaya böl, her parça BN istatistiğini ayrı alır.
    return torch.cat([ag(xp)[1] for xp in x.chunk(parca)])


MOCO_EPOCH = SIMCLR_EPOCH
K_KUYRUK = 4096
M_MOM = 0.99
TAU_MOCO = 0.2
print(f"MoCo eğitimi: {MOCO_EPOCH} epoch, batch {BS}, K {K_KUYRUK}, m {M_MOM}, tau {TAU_MOCO}")
tohum(0)
moco_q = MoCoAg().to(cihaz).to(memory_format=torch.channels_last)
moco_k = MoCoAg().to(cihaz).to(memory_format=torch.channels_last)
moco_k.load_state_dict(moco_q.state_dict())
for p_ in moco_k.parameters():
    p_.requires_grad_(False)                   # anahtar kodlayıcıya gradyan gitmez
kuyruk = Kuyruk(K_KUYRUK, 128, cihaz)
opt = torch.optim.SGD(moco_q.parameters(), lr=0.0, momentum=0.9, weight_decay=5e-4)
toplam_adim = MOCO_EPOCH * adim_epoch
torch.cuda.reset_peak_memory_stats()
kayip_moco, knn_moco = [], []
adim = 0
t0 = time.time()
for ep in range(MOCO_EPOCH):
    moco_q.train()
    moco_k.train()
    sira = torch.randperm(len(x_egitim), device=cihaz)
    toplam = 0.0
    for b in range(adim_epoch):
        idx = sira[b * BS:(b + 1) * BS]
        xb = x_egitim[idx]
        xq = simclr_artir(xb).contiguous(memory_format=torch.channels_last)
        xk = simclr_artir(xb).contiguous(memory_format=torch.channels_last)
        for gr in opt.param_groups:
            gr["lr"] = kosinus_lr(adim, toplam_adim, taban_lr, adim_epoch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = parcali_ileri(moco_q, xq)
            with torch.no_grad():
                karis = torch.randperm(BS, device=cihaz)          # anahtarları karıştır
                k = parcali_ileri(moco_k, xk[karis])
                k = k[torch.argsort(karis)]                       # eski sıraya döndür
        q = F.normalize(q.float(), dim=1)
        k = F.normalize(k.float(), dim=1)
        loss = moco_kayip(q, k, kuyruk.k, TAU_MOCO)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        momentum_guncelle(moco_k, moco_q, M_MOM)
        kuyruk.ekle(k)
        toplam += loss.item()
        adim += 1
    kayip_moco.append(toplam / adim_epoch)
    if ep % 5 == 4 or ep == 0:
        oe = oznitelik(moco_k.f, x_egitim[:10000])
        ot = oznitelik(moco_k.f, x_test[:2000])
        knn_moco.append((ep + 1, knn(oe, y_egitim[:10000], ot, y_test[:2000])))
        print(f"epoch {ep + 1:>2}: kayıp {kayip_moco[-1]:.4f}, k-NN (anahtar kodlayıcı) {knn_moco[-1][1]:.3f}, "
              f"süre {time.time() - t0:.0f} s")
sure_moco = time.time() - t0
print(f"MoCo süresi {sure_moco:.0f} s, tepe GPU belleği {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
print(f"ln(1+K) = {math.log(1 + K_KUYRUK):.4f}; son kayıp {kayip_moco[-1]:.4f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(range(1, SIMCLR_EPOCH + 1), kayip_simclr, label=f"SimCLR (NT-Xent, τ={TAU_SIMCLR}, 2N-1={2 * BS - 1})")
ax[0].plot(range(1, MOCO_EPOCH + 1), kayip_moco, label=f"MoCo (InfoNCE, τ={TAU_MOCO}, 1+K={1 + K_KUYRUK})")
ax[0].set_xlabel("epoch")
ax[0].set_ylabel("eğitim kaybı")
ax[0].legend(fontsize=8)
ax[0].set_title("kontrastif kayıp")
ax[1].plot(*zip(*knn_simclr), "o-", label="SimCLR")
ax[1].plot(*zip(*knn_moco), "s-", label="MoCo (anahtar kodlayıcı)")
ax[1].set_xlabel("epoch")
ax[1].set_ylabel("k-NN doğruluğu (k=20)")
ax[1].set_title("10k banka, 2k test")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0011_egitim.png", dpi=130)
plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Değerlendirme
# ---------------------------------------------------------------------------
print("\n=== 7. Değerlendirme: doğrusal yoklama, k-NN, ince ayar ===")


def dogrusal_yoklama(oz_e, y_e, oz_t, y_t, epoch=100, bs=1024):
    # Dondurulmuş öznitelik üstünde tek doğrusal katman (lojistik regresyon). Öznitelik
    # eğitim istatistiğiyle standartlaştırılır. Adam, kosinüs öğrenme oranı.
    tohum(6)
    mu, sd = oz_e.mean(0), oz_e.std(0) + 1e-6
    a, b = (oz_e - mu) / sd, (oz_t - mu) / sd
    lin = nn.Linear(a.shape[1], 10).to(cihaz)
    o = torch.optim.Adam(lin.parameters(), lr=1e-3, weight_decay=1e-5)
    adimlar = epoch * math.ceil(len(a) / bs)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, adimlar)
    for _ in range(epoch):
        s = torch.randperm(len(a), device=cihaz)
        for i in range(0, len(a), bs):
            j = s[i:i + bs]
            l = F.cross_entropy(lin(a[j]), y_e[j])
            o.zero_grad()
            l.backward()
            o.step()
            sch.step()
    with torch.no_grad():
        return (lin(b).argmax(1) == y_t).float().mean().item()


tohum(0)
rastgele = SimCLRAg().to(cihaz).to(memory_format=torch.channels_last)   # eğitilmemiş, aynı mimari
tablo = {}
for ad, ag, bas in [("rastgele kodlayıcı (h)", rastgele, False), ("SimCLR h (512)", simclr, False),
                    ("SimCLR z = g(h) (128)", simclr, True), ("MoCo h (anahtar, 512)", moco_k.f, False)]:
    oe = oznitelik(ag, x_egitim, bas=bas)
    ot = oznitelik(ag, x_test, bas=bas)
    dy = dogrusal_yoklama(oe, y_egitim, ot, y_test)
    kn = knn(oe, y_egitim, ot, y_test)
    tablo[ad] = (dy, kn)
    print(f"{ad:<24}: doğrusal yoklama {dy:.4f}, k-NN (k=20, 50k banka) {kn:.4f}")

fark_rastgele = tablo["SimCLR h (512)"][0] - tablo["rastgele kodlayıcı (h)"][0]
print(f"SimCLR h - rastgele (doğrusal yoklama) = {fark_rastgele * 100:.1f} puan (eşik 10): "
      f"{'GEÇTİ' if fark_rastgele > 0.10 else 'KALDI'}")
fark_hz = tablo["SimCLR h (512)"][0] - tablo["SimCLR z = g(h) (128)"][0]
print(f"h - z (doğrusal yoklama) = {fark_hz * 100:.1f} puan (beklenen > 0): {'GEÇTİ' if fark_hz > 0 else 'KALDI'}")

# %10 etiket: 500 örnek/sınıf
tohum(7)
etiketli = torch.cat([torch.nonzero(y_egitim == c).flatten()[torch.randperm(5000, device=cihaz)[:500]]
                      for c in range(10)])
print(f"\n%10 etiket: {len(etiketli)} örnek (sınıf başına 500)")
oe = oznitelik(simclr, x_egitim[etiketli])
ot = oznitelik(simclr, x_test)
dy10 = dogrusal_yoklama(oe, y_egitim[etiketli], ot, y_test, epoch=200, bs=256)
print(f"SimCLR h, doğrusal yoklama (%10 etiket): {dy10:.4f}")


def ince_ayar(baslangic, epoch=30, bs=256, lr=0.05):
    # Bütün ağ eğitilir: kodlayıcı + yeni doğrusal sınıflandırıcı. Artırma: kırp (0.5-1) + çevir.
    tohum(8)
    f = kodlayici().to(cihaz).to(memory_format=torch.channels_last)
    if baslangic is not None:
        f.load_state_dict(baslangic.state_dict())
    bas = nn.Linear(512, 10).to(cihaz)
    params = list(f.parameters()) + list(bas.parameters())
    o = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
    xe, ye = x_egitim[etiketli], y_egitim[etiketli]
    adim_ep = math.ceil(len(xe) / bs)
    a = 0
    for _ in range(epoch):
        f.train()
        s = torch.randperm(len(xe), device=cihaz)
        for i in range(0, len(xe), bs):
            j = s[i:i + bs]
            x = norm(kirp_boyutla(xe[j].float() / 255, olcek=(0.5, 1.0))).contiguous(memory_format=torch.channels_last)
            for gr in o.param_groups:
                gr["lr"] = kosinus_lr(a, epoch * adim_ep, lr, adim_ep)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l = F.cross_entropy(bas(f(x)).float(), ye[j])
            o.zero_grad(set_to_none=True)
            l.backward()
            o.step()
            a += 1
    f.eval()
    dogru = 0
    with torch.no_grad():
        for i in range(0, len(x_test), 1000):
            x = norm(x_test[i:i + 1000].float() / 255).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dogru += (bas(f(x)).argmax(1) == y_test[i:i + 1000]).sum().item()
    return dogru / len(x_test)


t0 = time.time()
ia_simclr = ince_ayar(simclr.f)
ia_rastgele = ince_ayar(None)
print(f"ince ayar (%10 etiket, 30 epoch): SimCLR başlangıçlı {ia_simclr:.4f}, rastgele başlangıçlı "
      f"{ia_rastgele:.4f}, süre {time.time() - t0:.0f} s")
print(f"SimCLR ince ayar > rastgele ince ayar: {'GEÇTİ' if ia_simclr > ia_rastgele else 'KALDI'}")


# ---------------------------------------------------------------------------
# 8. Çöküş
# ---------------------------------------------------------------------------
print("\n=== 8. Çöküş: yalnız pozitif çifti yaklaştıran kayıp ===")


@torch.no_grad()
def yayilim_olc(ag):
    z = F.normalize(oznitelik(ag, x_test[:2000], bas=True), dim=1)
    std = z.std(0).mean().item()               # boyut başına standart sapmanın ortalaması
    c = z @ z.T
    ort_cos = (c.sum() - c.diagonal().sum()).item() / (len(z) * (len(z) - 1))
    return std, ort_cos


tohum(0)
cok = SimCLRAg().to(cihaz).to(memory_format=torch.channels_last)
cok.load_state_dict(simclr.state_dict())       # yayılmış (eğitilmiş) SimCLR ağından başla
s0, c0 = yayilim_olc(cok)
print(f"adım   0 (SimCLR ağırlığı): boyut başına std {s0:.4f}, farklı görüntülerin ort. kosinüsü {c0:.4f}")
o = torch.optim.SGD(cok.parameters(), lr=0.05, momentum=0.9)
for a in range(1, 301):
    cok.train()
    idx = torch.randint(0, len(x_egitim), (BS,), device=cihaz)
    xb = x_egitim[idx]
    x2 = torch.cat([simclr_artir(xb), simclr_artir(xb)]).contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, z = cok(x2)
    z = F.normalize(z.float(), dim=1)
    loss = -(z[:BS] * z[BS:]).sum(1).mean()    # yalnız hizalama: -cos(z_i, z_j); negatif terimi yok
    o.zero_grad(set_to_none=True)
    loss.backward()
    o.step()
    if a in (25, 100, 300):
        s1, c1 = yayilim_olc(cok)
        print(f"adım {a:>3} (yalnız hizalama): boyut başına std {s1:.4f}, ort. kosinüs {c1:.4f}, "
              f"kayıp {loss.item():.4f}")
print(f"düzgün dağılım referansı 1/sqrt(128) = {1 / math.sqrt(128):.4f}")
print(f"çöküş: 300 adımda std < 0.01 ve ort. kosinüs > 0.9: {'GEÇTİ' if s1 < 0.01 and c1 > 0.9 else 'KALDI'}")

print(f"\ntoplam süre {time.time() - t_bas:.0f} s")
```

Çıktı (son çalıştırma, birebir):

```
torch 2.15.0+cu132, torchvision 0.29.2+cu132, cihaz cuda

=== 1. NT-Xent: elle örnek ===
kosinüs matrisi (sıra a1, b1, a2, b2):
[[ 1.  -1.   0.5 -0.5]
 [-1.   1.  -0.5  0.5]
 [ 0.5 -0.5  1.   0.5]
 [-0.5  0.5  0.5  1. ]]
l(a1,a2) = 0.169846  (elle 0.169846)
l(b1,b2) = 0.169846
l(a2,a1) = 0.758624  (elle 0.758624)
l(b2,b1) = 0.758624
L döngü = 0.464235, L matris = 0.464235, elle 0.464235
elle hesapla en büyük fark 3.2e-07 (eşik 1e-6): GEÇTİ
|döngü - matris| = 1.1e-16 (eşik 1e-12): GEÇTİ
dL/ds formülü (satır a2): [-0.531689  0.063379  0.        0.468311] x 1/(tau*2N)
|autograd - formül| = 1.4e-17 (eşik 1e-12)
dl/du_a2 autograd [-1.658447  0.811138], formül [-1.658447  0.811138]
|fark| = 0.0e+00
dl/dz_a2 autograd [-3.190137  1.841826], formül [-3.190137  1.841826]
|fark| = 0.0e+00; g_z . u_a2 = -2.2e-16 (radyal bileşen 0)

=== 2. Sıcaklık: gradyanın negatiflere paylaşımı ===
negatif kosinüsler: [0.7, 0.4, 0.1, -0.2, -0.5]  pozitif: 0.8
 tau   | p+     | negatif payları (p_k / sum p_neg)          | 1-p+   | en sert / en kolay
 0.05  | 0.8805 | [9.9752e-01 2.4726e-03 6.1290e-06 1.5192e-08 3.7658e-11] | 0.1195 | 2.65e+10
 0.1   | 0.7209 | [9.5021e-01 4.7308e-02 2.3553e-03 1.1727e-04 5.8383e-06] | 0.2791 | 1.63e+05
 0.2   | 0.5617 | [0.7773 0.1734 0.0387 0.0086 0.0019] | 0.4383 | 403
 0.5   | 0.3671 | [0.4748 0.2606 0.143  0.0785 0.0431] | 0.6329 | 11
 1.0   | 0.2694 | [0.3336 0.2472 0.1831 0.1356 0.1005] | 0.7306 | 3.32
 2.0   | 0.2172 | [0.264  0.2272 0.1956 0.1683 0.1449] | 0.7828 | 1.82

=== 3. InfoNCE: ln N - L <= I(X;Y) ve <= ln N ===
 I (nat) | N=2    N=16   N=128  | ln N: 0.693 2.773 4.852
 0.5     | 0.206  0.459  0.498
 1.0     | 0.370  0.891  0.990
 2.0     | 0.556  1.683  1.949
 4.0     | 0.684  2.554  3.668
her tahmin <= I (+0.02 örnekleme payı) ve <= ln N: GEÇTİ

CIFAR-10: eğitim (50000, 3, 32, 32), test (10000, 3, 32, 32)

=== 4. Artırma: renk histogramı kestirmesi (SimCLR §3.1, Şekil 6) ===
yalnız kırpma               : 1000 aday içinde eşi bulma doğruluğu 0.495 (şans 0.001)
kırpma + renk bozma (s=0.5) : 1000 aday içinde eşi bulma doğruluğu 0.048 (şans 0.001)

=== 5. SimCLR: ResNet-18 (CIFAR kökü), 20 epoch, batch 512, tau 0.5 ===
parametre: kodlayıcı f 11.17 M, başlık g 0.33 M
epoch  1: kayıp 6.2118, k-NN (10k banka, 2k test) 0.397, süre 13 s
epoch  5: kayıp 5.6787, k-NN (10k banka, 2k test) 0.502, süre 50 s
epoch 10: kayıp 5.5689, k-NN (10k banka, 2k test) 0.571, süre 93 s
epoch 15: kayıp 5.4754, k-NN (10k banka, 2k test) 0.629, süre 140 s
epoch 20: kayıp 5.4183, k-NN (10k banka, 2k test) 0.636, süre 185 s
SimCLR süresi 185 s, tepe GPU belleği 3.03 GiB
son kayıp 5.4183; ln(2N-1) = 6.9305; gösterge ln(2N-1) - L = 1.512 nat (bkz. metin: negatifler bağımsız değil)
kayıp azaldı mı (ilk 6.2118 -> son 5.4183): GEÇTİ

=== 6. MoCo: momentum kodlayıcı ve kuyruk ===
EMA: |theta_k - kapalı biçim| = 2.2e-16 (eşik 1e-12)
etkin pencere 1/(1-m): m=0.9 -> 10, m=0.99 -> 100, m=0.999 -> 1000 adım
kuyruk (K=6, 5 batch x 2 eklendi): [3.0, 3.0, 4.0, 4.0, 2.0, 2.0] -> en eski 0 ve 1 çıktı
MoCo kaybı: |cross_entropy - denklem (1)| = 0.0e+00
MoCo eğitimi: 20 epoch, batch 512, K 4096, m 0.99, tau 0.2
epoch  1: kayıp 7.3198, k-NN (anahtar kodlayıcı) 0.371, süre 9 s
epoch  5: kayıp 6.2672, k-NN (anahtar kodlayıcı) 0.459, süre 37 s
epoch 10: kayıp 5.7386, k-NN (anahtar kodlayıcı) 0.511, süre 74 s
epoch 15: kayıp 5.4186, k-NN (anahtar kodlayıcı) 0.564, süre 112 s
epoch 20: kayıp 5.2467, k-NN (anahtar kodlayıcı) 0.582, süre 148 s
MoCo süresi 148 s, tepe GPU belleği 1.71 GiB
ln(1+K) = 8.3180; son kayıp 5.2467

=== 7. Değerlendirme: doğrusal yoklama, k-NN, ince ayar ===
rastgele kodlayıcı (h)  : doğrusal yoklama 0.4326, k-NN (k=20, 50k banka) 0.3968
SimCLR h (512)          : doğrusal yoklama 0.7159, k-NN (k=20, 50k banka) 0.6614
SimCLR z = g(h) (128)   : doğrusal yoklama 0.6303, k-NN (k=20, 50k banka) 0.6464
MoCo h (anahtar, 512)   : doğrusal yoklama 0.6775, k-NN (k=20, 50k banka) 0.6113
SimCLR h - rastgele (doğrusal yoklama) = 28.3 puan (eşik 10): GEÇTİ
h - z (doğrusal yoklama) = 8.6 puan (beklenen > 0): GEÇTİ

%10 etiket: 5000 örnek (sınıf başına 500)
SimCLR h, doğrusal yoklama (%10 etiket): 0.6867
ince ayar (%10 etiket, 30 epoch): SimCLR başlangıçlı 0.8020, rastgele başlangıçlı 0.6775, süre 30 s
SimCLR ince ayar > rastgele ince ayar: GEÇTİ

=== 8. Çöküş: yalnız pozitif çifti yaklaştıran kayıp ===
adım   0 (SimCLR ağırlığı): boyut başına std 0.0870, farklı görüntülerin ort. kosinüsü 0.0020
adım  25 (yalnız hizalama): boyut başına std 0.0439, ort. kosinüs 0.7312, kayıp -0.9684
adım 100 (yalnız hizalama): boyut başına std 0.0132, ort. kosinüs 0.9753, kayıp -0.9973
adım 300 (yalnız hizalama): boyut başına std 0.0069, ort. kosinüs 0.9935, kayıp -0.9992
düzgün dağılım referansı 1/sqrt(128) = 0.0884
çöküş: 300 adımda std < 0.01 ve ort. kosinüs > 0.9: GEÇTİ

toplam süre 428 s
```

**Çıktıyı oku.**

- **Bölüm 1.** Elle hesap, döngü ve matris aynı sayıyı verir. Gradyan formülleri autograd ile makine duyarlığında aynıdır; *z*'ye göre gradyanın *u* yönündeki bileşeni 10⁻¹⁶ düzeyindedir: radyal bileşen 0.
- **Bölüm 2.** *τ* = 0,05'te en sert negatif payın %99,75'ini alır; *τ* = 2'de paylar düzgüne yaklaşır (0,26 ile 0,14 arası).
- **Bölüm 3.** Tahmin hiçbir satırda *I*'yı ya da ln *N*'yi geçmez. *I* küçükken (0,5 nat) *N* = 128 gerçeğe çok yakındır (0,498); *I* = 4'te *N* = 128 bile 3,668'de kalır: sınır ln *N*'ye yaklaşmadan bükülür.
- **Bölüm 4.** Yalnız kırpmada renk histogramı eşi 0,495 oranında bulur (şansın yaklaşık 495 katı). Renk bozma bunu 0,048'e indirir: kestirme kapanır.
- **Bölüm 5.** Kayıp 6,2118'den 5,4183'ye iner. Taban hesabı (Bölüm 6.5): *τ* = 0,5 ile kayıp 2,98'in altına inemez; negatifler dik olsa 4,94 olurdu. k-NN doğruluğu (10k banka) 0,397'den 0,636'ye çıkar.
- **Bölüm 6.** MoCo kaybının ilk epoch ortalaması 7,3198, son epoch'unki 5,2467'dir. *τ* = 0,2 ve 4097 aday SimCLR'dan farklı olduğu için iki kaybın değeri karşılaştırılamaz. MoCo adım başına bir yön geri yayılım yaptığından daha hızlıdır (148 s, SimCLR 185 s).
- **Bölüm 7.** Tablo:

![Tablo](gorsel/k1-tab-02.png)

SimCLR *h* rastgele kodlayıcıdan 28,3 puan iyidir (eşik 10). *h*, *z*'den 8,6 puan iyidir: SimCLR §4.2'nin bulgusu bu küçük ölçekte de görünür. k-NN'de *h* ile *z* arasındaki fark küçüktür (0,6614 ve 0,6464): *z*'nin uzayı tam da kosinüs komşuluğu için eğitilmiştir; doğrusal yoklama ise *z*'nin attığı bilgiyi kaçırır. MoCo *h*, SimCLR *h*'nin 3,8 puan altındadır; sıcaklık, başlık ve aday sayısı farklı olduğu için bu bir yöntem karşılaştırması değildir. Rastgele kodlayıcı bile 0,43 verir; taban budur. 20 epoch'luk sonuç, makalenin CIFAR-10'da ResNet-50 ile uzun eğitimde ulaştığı %94,0'ün (SimCLR Ek B.9) çok altındadır. k-NN eğrisi (Şekil 6) son 5 epoch'ta yatışır (0,629 → 0,636): öğrenme oranı kosinüs çizelgesiyle sıfıra iner. Makaleye göre kontrastif öğrenme uzun eğitimden denetimli öğrenmeden daha çok kazanır (SimCLR §5.2, Şekil B.7).

- **Bölüm 7, %10 etiket.** Aynı 5000 etiketle: SimCLR *h* üstünde doğrusal yoklama 0,6867; SimCLR başlangıçlı ince ayar 0,8020; rastgele başlangıçlı ince ayar 0,6775. Ön eğitim ince ayarda 12,5 puan kazandırır: etiketsiz 50 bin görüntü, etiketli 5 bin görüntünün tek başına öğretemediğini öğretti. İnce ayar dondurulmuş yoklamadan 11,5 puan iyidir: temsil göreve uyarlanır (Bölüm 12).
- **Bölüm 8.** SimCLR ağı yayılmıştır: boyut başına std 0,0870, düzgün dağılım referansı 0,0884'e yakın; farklı görüntülerin ortalama kosinüsü 0,0020. Negatif terimi kaldırılıp yalnız hizalama eğitilince ortalama kosinüs 25 adımda 0,73'e, 300 adımda 0,9935'e çıkar; std 0,0069'a düşer. Kayıp −0,9992 ile neredeyse küresel en küçük değerdedir (Bölüm 11.2): ağ görevi "çözdü", ama temsil artık görüntüleri ayırmıyor.

![Sıcaklığa göre en sert negatifin gradyan payı ve üç sıcaklıkta negatif başına pay](gorsel/k1-sek-04.png)

*Şekil 4. Sıcaklık ve sert negatifler (kodun 2. bölümü). Sol: en sert negatifin (kosinüs 0,7) negatif gradyanı içindeki payı; *τ* küçüldükçe 1'e, büyüdükçe 1/5'e gider. Sağ: üç sıcaklıkta beş negatifin payı. *τ* = 0,1'de gradyan neredeyse tek bir negatiften gelir.*

![Dört CIFAR-10 görüntüsünün özgün hâli, üç rastgele kırpması ve üç kırpma artı renk bozmalı görünümü](gorsel/k1-sek-05.png)

*Şekil 5. Artırılmış görünümler. Sol sütun özgün görüntü; sonraki üç sütun yalnız kırpma (renk korunur); son üç sütun kırpma + renk bozma (ton, doygunluk değişir, bazıları gri). Yalnız kırpmada iki görünümün renk dağılımı benzer kalır; ağ eşini renge bakarak bulabilir.*

![SimCLR ve MoCo eğitim kaybı eğrileri ve epoch'a göre k-NN doğruluğu](gorsel/k1-sek-06.png)

*Şekil 6. Kısa eğitim. Sol: kontrastif kayıp (iki yöntemin kaybı farklı aday sayısı ve sıcaklıkla hesaplanır; değerleri karşılaştırılmaz, yalnız eğilim okunur). Sağ: 10 bin görüntülük banka ve 2 bin test görüntüsüyle k-NN doğruluğu.*

### Sık yapılan hatalar

**Hata 1: Köşegeni maskelememek.** Belirti: kayıp ln 2 = 0,693'ün altına hiç inmez; temsiller kötü. Neden: *c*ᵢᵢ = 1 ≥ *c*ᵢⱼ her satırda en büyük logittir. Paydada kalırsa pozitifin olasılığı `e^(c_ij/τ)/(e^(1/τ) + e^(c_ij/τ) + …) ≤ 1/2` olur; en iyi durumda bile pozitif, çapanın kendi kopyasıyla payı yarı yarıya böler. Düzeltme: köşegeni −∞ ile maskele (`masked_fill(eye, -inf)`); 0 ile değil, çünkü *e*⁰ = 1 yine paydaya girer.

**Hata 2: Normalleştirmeyi unutmak ya da sıcaklığı 1 bırakmak.** Belirti: kontrastif doğruluk yüksek, doğrusal yoklama düşük. Neden: normalleştirmesiz nokta çarpım sınırsızdır; ağ vektörü uzatarak görevi çözer. *τ* = 1 ise kosinüs logitleri [−1, 1]'e sıkışır; en iyi durumda bile kayıp yüksek kalır ve sert negatifler ayrışmaz (Bölüm 6.5). Düzeltme: `F.normalize(z, dim=1)` ve *τ* ∈ [0,1; 0,5]; SimCLR Tablo 5'te en iyisi 0,1.

**Hata 3: Aşağı akışta z'yi kullanmak.** Belirti: doğrusal yoklama beklenenden 10 puan kadar düşük. Neden: *z* artırmaya karşı değişmez olmaya zorlanmıştır; renk, yönelim gibi bilgiyi atar (SimCLR §4.2, Tablo 3). Düzeltme: eğitimden sonra *g*'yi at, *h* = *f*(*x*) (küresel ortalama havuzlamanın çıkışı) kullan. Kodda fark 8,6 puan.

**Hata 4: Doğrusal yoklamayı yanlış kurmak.** Belirti: "doğrusal yoklama" sonucu çok iyi ya da çalıştırmadan çalıştırmaya oynuyor. Neden: kodlayıcı dondurulmamıştır (gradyan kodlayıcıya akar; bu artık ince ayardır), ya da `train()` kipinde öznitelik alınır (BN batch istatistiği kullanır), ya da öznitelik eğitim artırmasıyla çıkarılır. Düzeltme: `eval()`, `torch.no_grad()`, artırmasız öznitelik; özniteliği bir kez hesapla ve sakla. Rastgele kodlayıcının yoklama sonucunu taban olarak raporla.

**Hata 5: MoCo'da anahtarı gradyanla ya da yanlış sırada güncellemek.** Belirti: bellek her adım büyür ya da eğitim çöker. Neden: `k` gradyan grafiğiyle kuyruğa yazılırsa bütün geçmiş grafikler bellekte kalır; anahtar kodlayıcı optimizer'a verilirse EMA bozulur. Düzeltme: anahtar ileri geçişini `torch.no_grad()` içinde yap ve `requires_grad_(False)`; sıra: kayıp → geri yayılım → `opt.step()` → momentum güncellemesi → kuyruğa ekle (MoCo Algoritma 1). Kuyruğa ekleme kayıptan sonra gelir: o anki anahtarlar kendi batch'inin negatifi olmaz.

**Hata 6: Kaybı yarım duyarlıkta hesaplamak.** Belirti: küçük *τ*'da kayıp `inf` ya da `nan`. Neden: *τ* = 0,05'te logit 20'ye çıkar; float16'nın en büyük değeri 65 504 ≈ *e*¹¹'dir; *e*²⁰ taşar. Düzeltme: `z.float()` ile kaybı float32'de hesapla; `cross_entropy` logsumexp ile kararlıdır, kendi formülünü yazıyorsan en büyük logiti çıkar.

**Hata 7: BN sızıntısını yok saymak.** Belirti: kontrastif kayıp çok hızlı düşer, temsil kötü. Neden: çok GPU'da her cihaz kendi BN istatistiğini alır; pozitif çift aynı cihazdadır ve ağ batch istatistiği üstünden "hile" yapar (MoCo §3.3; SimCLR §2.2). Düzeltme: SimCLR'da senkron (global) BN, MoCo'da anahtar batch'ini karıştırarak BN.

**Hata 8: Renk bozmasız kontrastif eğitim.** Belirti: kontrastif görev doğruluğu yüksek, aktarım kötü. Neden: aynı görüntünün kırpmaları benzer renk histogramı taşır; ağ renk kestirmesini öğrenir (SimCLR §3.1, Şekil 6). Kodda renk histogramı tek başına eşi 0,495 oranında bulur. Düzeltme: kırpmayı güçlü renk bozmayla birleştir; denetimli eğitimden daha güçlü artırma kullan.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** SimCLR'da batch *N* = 256 görüntüdür. Bir çapa görünümünün NT-Xent paydasında kaç negatif vardır?

a) 255

b) 510

c) 511

d) 512

**Soru 2.** NT-Xent'te sıcaklık *τ*'yu 0,5'ten 0,05'e indiriyorsun. Negatiflerden gelen gradyana ne olur?

a) Bütün negatifler eşit itilir

b) Negatiflerin gradyanı tamamen 0 olur

c) Kolay negatifler daha çok itilir

d) Gradyan en sert (çapaya en benzeyen) birkaç negatife yığılır

**Soru 3.** SimCLR eğitimi bitti. Aşağı akış sınıflandırması için hangi temsili kullanırsın?

a) *h* = *f*(*x*): izdüşüm başlığından önceki temsil

b) *z* = *g*(*h*): kaybın uygulandığı temsil

c) *z*/‖*z*‖: normalize edilmiş izdüşüm

d) *h* ile *z*'nin birleşimi; ikisi aynı bilgiyi taşır

**Soru 4.** MoCo'da momentum katsayısını *m* = 0 yapıyorsun. Ne olur?

a) Anahtar kodlayıcı hiç değişmez; rastgele kalır

b) Daha iyi sonuç: anahtarlar en güncel kodlayıcıdan gelir

c) Anahtar kodlayıcı her adım sorgunun kopyası olur; kuyruktaki anahtarlar tutarsızlaşır ve eğitim yakınsamaz

d) Kuyruk boşalır; sözlük yalnız o anki batch'ten oluşur

**Soru 5.** Bir öz-denetimli modelin doğrusal yoklaması düşük, ama aynı az etiketle ince ayarı yüksek çıkıyor. En doğru yorum hangisi?

a) Model çökmüştür

b) Temsil doğrusal olarak ayrılabilir değil ama iyi bir başlangıç noktası; ince ayar onu göreve uyarlayabiliyor

c) Doğrusal yoklama hatalıdır; iki ölçü hep aynı sırayı vermelidir

d) İnce ayar test kümesini ezberlemiştir

### Kendin yap

1. **Elle NT-Xent ve sıcaklık.** Elle örnekteki dört görünümle *τ* = 1 ve *τ* = 0,25 için ℓ(*a*₁, *a*₂), ℓ(*a*₂, *a*₁) ve *L*'yi hesapla. *τ* küçülünce hangi satırın kaybı neden artar ya da azalır? Kodun `nt_xent` fonksiyonuyla doğrula (`nt_xent(z_el, 1.0)`). **Cevap:**  *τ* = 1. Satır *a*₁: logitler −1; 0,5; −0,5. Payda `e^(−1) + e^(0,5) + e^(−0,5) = 0,367879 + 1,648721 + 0,606531 = 2,623131`. ℓ(*a*₁, *a*₂) = −0,5 + ln 2,623131 = −0,5 + 0,964369 = 0,464369. Satır *a*₂: logitler 0,5; −0,5; 0,5. Payda 2(1,648721) + 0,606531 = 3,903973. ℓ(*a*₂, *a*₁) = −0,5 + 1,361995 = 0,861995. *L* = (0,464369 + 0,861995)/2 = 0,663182. *τ* = 0,25. Satır *a*₁: logitler −4; 2; −2. Payda 0,018316 + 7,389056 + 0,135335 = 7,542707. ℓ = −2 + 2,020581 = 0,020581. Satır *a*₂: logitler 2; −2; 2. Payda 2(7,389056) + 0,135335 = 14,913447. ℓ = −2 + 2,702263 = 0,702263. *L* = (0,020581 + 0,702263)/2 = 0,361422. Yorum: satır *a*₁'de bütün negatifler pozitiften açıkça uzaktır; küçük *τ* farkı büyütür, kayıp 0'a gider (0,464 → 0,170 → 0,021). Satır *a*₂'de sert negatif *b*₂ pozitifle aynı benzerliktedir; *τ* ne olursa olsun pozitif ile *b*₂ eşit pay alır ve kayıp ln 2 = 0,693'ün altına inemez (0,862 → 0,759 → 0,702). Küçük *τ* kolay negatifleri yok sayar; kayıp yalnız sert negatife bakar.
2. **Çöküş ve kaybın tabanı.** (a) 2*N* görünümün hepsi aynı temsile çökerse NT-Xent'in ln(2*N* − 1) olduğunu ispatla. (b) Kosinüs [−1, 1] içinde olduğu için `ℓ_(i,j) ≥ ln(1 + (2N − 2)e^(−2/τ))` olduğunu göster. (c) *N* = 512 için *τ* = 0,1 ve *τ* = 1'de bu tabanı hesapla. Kodun SimCLR son kaybıyla karşılaştır. **Cevap:**  (a) Her *u*ₖ = *u*: her *c*ᵢₖ = 1, her logit 1/*τ*. `ℓ = −1/τ + ln(Σ_(k≠i) e^(1/τ)) = −1/τ + ln(2N − 1) + 1/τ = ln(2N − 1)`. Her satır aynı: *L* = ln(2*N* − 1). (b) `ℓ = −ln(e^(c_(ij)/τ))/(e^(c_(ij)/τ) + Σ_(k∈N_i)e^(c_(ik)/τ)) = ln(1 + Σ_(k∈N_i)e^((c_(ik) − c_(ij))/τ))`. Her üs ≥ (−1 − 1)/*τ* = −2/*τ*; `|N_i| = 2N − 2`. Logaritma artan olduğu için `ℓ ≥ ln(1 + (2N − 2)e^(−2/τ))`. (c) *τ* = 0,1: 1022 *e*⁻²⁰ = 2,1×10⁻⁶; taban ≈ 2,1×10⁻⁶: pratikte 0. *τ* = 1: 1022 *e*⁻² = 138,3; taban ln 139,3 = 4,94. *τ* = 0,5'te taban 2,98'dir; koddaki son kayıp 5,4183 bu tabanın ve ln 1023 = 6,93'ün arasındadır.
3. **EMA'nın unutma hızı.** (a) MoCo güncellemesinde *a* adım önceki sorgu parametresinin ağırlığının (1 − *m*)*m*ᵃ olduğunu ve başlangıç parametresinin ağırlığının *t* adım sonra *m*ᵗ olduğunu göster. (b) *m* = 0,99 ve *m* = 0,999 için başlangıcın ağırlığı kaç adımda %5'in altına iner? (c) Bu dersin MoCo ayarında (*K* = 4096, *N* = 512, 1940 adım) kuyruk kaç adımlık anahtar tutar? *m* = 0,999 bu kısa eğitim için neden uygun olmayabilir? **Cevap:**  (a) Kapalı biçimde `θ_q^((s))`'nin katsayısı (1 − *m*)*m*ᵗ⁻ˢ; *a* = *t* − *s* koy. *θ*ₖ⁽⁰⁾'ın katsayısı *m*ᵗ (Bölüm 9.4). (b) *m*ᵗ < 0,05 ⇔ *t* > ln 0,05/ln *m* = −2,9957/ln *m*. *m* = 0,99: ln 0,99 = −0,01005, *t* > 298. *m* = 0,999: ln 0,999 = −0,0010005, *t* > 2994. (c) *K*/*N* = 4096/512 = 8 adım. Toplam 1940 adımda *m* = 0,999 ile anahtar kodlayıcı başlangıç ağırlığını %5'in altına ancak 2994 adımda indirir: eğitimin büyük kısmında rastgele başlangıca yakın kalır. Makalenin 200 epoch × 5000 adımlık eğitiminde bu sorun önemsizdir. Bu yüzden ders *m* = 0,99 kullanır: yarı ömür yaklaşık 69 adım.

**Medium yazısı fikri.** Başlık: "Etiketsiz öğrenmenin matematiği: NT-Xent'i 40 satırda yazmak ve sıcaklığı anlamak." Üç şekil: (1) Şekil 2'deki benzerlik matrisi ve köşegen maskesi; (2) Şekil 4'teki sıcaklık-sert negatif ilişkisi ve elle örnekteki ℓ(*a*₂, *a*₁)'in ln 2 tabanı; (3) kodun 8. bölümündeki çöküş: negatif terimini sil, temsil dakikalar içinde tek noktaya düşer.

## Konu 2: Maskeli otokodlayıcı: MAE

### Önce hatırla

Ön koşul: [Ders 0008](0008-oz-dikkat-ve-vit.html) (ViT, konum gömmesi, blok FLOP'u), [Ders 0011](0011-kontrastif-ogrenme-simclr.html) (kontrastif öğrenme) ve [Aşama 1, Ders 0003](../../asama-1/lessons/0003-pca-ozdeger-ve-varyans.html) (PCA). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0008](0008-oz-dikkat-ve-vit.html)): Bir ViT bloğunun ileri geçiş FLOP'u *n* belirteç ve *D* genişlikte nedir? Hangi terim belirteç sayısıyla karesel büyür?

**Soru 2.** Soru 2 ([Ders 0008](0008-oz-dikkat-ve-vit.html), Bölüm 3): Konum gömmesi olmayan bir transformer bloğuna *Y* dizisini ve onun satırları permüte edilmiş *PY* hâlini verirsen çıkışlar arasında ne ilişki olur?

**Soru 3.** Soru 3 ([Ders 0011](0011-kontrastif-ogrenme-simclr.html)): SimCLR'ın öğrenme sinyali nereden gelir? Veri artırma kaldırılırsa ne olur?

### Neden gerekli

- **Etiketsiz veriden güçlü omurga.** Elinde etiketsiz milyonlarca kamera karesi, birkaç bin etiketli örnek varsa MAE ile ön eğitim yapılır; sonra az etiketle ince ayar yapılır. ViT-L'de bu, sıfırdan eğitime göre ImageNet'te 82,5'ten 84,9'a çıkar (MAE §4, temel çizgi).
- **Hızlı ön eğitim.** Kodlayıcı yalnız görünen yamaları işler. %75 maskeyle hesap 3,3 kat, duvar saati 2,8-4,1 kat azalır (MAE Tablo 1c, Tablo 2). Aynı GPU bütçesiyle daha büyük model eğitilir.
- **Hazır modellerin içini anlamak.** SAM'in görüntü kodlayıcısı MAE ile ön eğitilmiş ViT-H'dir; SAM 2'nin Hiera kodlayıcısı da MAE ile ön eğitilmiştir (Ders 0027). VideoMAE (Ders 0035) aynı fikri videoya taşır. Bu modellerin neden ince ayarda iyi, doğrusal yoklamada zayıf olduğunu bu ders açıklar.
- **Değerlendirme tuzağı.** Bir öz-denetimli modeli yalnız doğrusal yoklamayla değerlendirirsen MAE'yi yanlışlıkla zayıf bulursun. MAE ViT-L doğrusal yoklamada MoCo v3'ün gerisindedir, bir blok ince ayarla öne geçer (MAE Şekil 9). Hangi protokolle ölçtüğünü bilmen gerekir.

### Sezgi

Bir fotoğrafın yamalarının dörtte üçünü sil. Geriye dağınık 49 yama kalır. Bir insan yine de "bu bir köpek, kafası sağ üstte, gövdesi aşağıda" der ve eksik yerleri kabaca doldurur. Bunu yapmak için nesnenin bütününü (gestalt) bilmek gerekir; komşu pikselleri uzatmak yetmez. MAE bu oyunu bir ağa oynatır.

Dil ile görüntü burada ayrılır. Bir cümleden %15 kelime silersen eksik kelimeyi bulmak zordur: her kelime çok bilgi taşır. Bir görüntüden %15 yama silersen eksik yamayı komşulardan ara değerlemeyle (interpolation) neredeyse bulursun: görüntü artıklıklıdır (redundant). Görev kolay olursa ağ anlam öğrenmez. MAE'nin cevabı basittir: çok yüksek oranda, %75 maskele.

Yüksek oranın ikinci bir kazancı vardır. Kodlayıcı silinen yamaları hiç görmez; yalnız görünen %25'i işler. Silinen yamaların yerini, kodlayıcıdan *sonra*, küçük bir çözücü doldurur. Büyük kodlayıcı dörtte bir belirteçle çalışır; bütün belirteçleri hafif çözücü işler. Ön eğitim bittiğinde çözücü atılır; kodlayıcı tam görüntüye uygulanır (MAE Şekil 1).

MAE iki aileye köprüdür. UDL öz-denetimli öğrenmeyi ikiye ayırır: verinin bir kısmını gizleyip tahmin ettiren *üretken* (generative) yöntemler ve örnek çiftlerini karşılaştıran *kontrastif* yöntemler (UDL §9.3.7, Şekil 9.12c). Ders 0011 ikinci aileydi; MAE birincidir. Ders 0013'teki DINO ikisinin arasında durur.

### Matematik: adım adım

**Gösterim.** Görüntü `x ∈ ℝ^(C×H×W)`, yama kenarı *P*, yama sayısı *N* = *HW*/*P*². *i*. yamanın düzleştirilmiş pikselleri `x_i ∈ ℝ^(P^2C)`. Maske oranı *r*, görünür yama sayısı *n*ᵥ = ⌊*N*(1 − *r*)⌋, maskeli küme `M`, `|M| = N − n_v`; görünür küme `V`. Maske vektörü *m* ∈ {0, 1}ᴺ, `m_i = 1 \iff i ∈ M`. Kodlayıcı genişliği *D*, blok sayısı *M*; çözücü genişliği `D_d`, blok sayısı `M_d`. Belirteçler satırdır (Ders 0008 ile aynı düzen). *L* kayıptır. CIFAR-10 kodunda *C* = 3, *P* = 4, *N* = 64, *r* = 0,75, *n*ᵥ = 16.

#### 1. Otokodlayıcı, gürültü giderici otokodlayıcı ve PCA

Otokodlayıcı (autoencoder) iki fonksiyondur: kodlayıcı (encoder) `z = g_ϕ (x)` girdiyi gizil bir temsile, çözücü (decoder) `x̂ = h_ψ (z)` temsili girdiye geri götürür. Kayıp yeniden yapılandırma hatasıdır:

![Formül: L(\phi, \psi) = \frac{1}{N_{\text{örnek}}}\sum_{k} \big\lVert x^{(k)} - h_\psi\big(g_\phi(x^{(k)})\big)\big\rVert_2^2 .](gorsel/k2-form-01.png)

![Türetme kartı: 1. Otokodlayıcı, gürültü giderici otokodlayıcı ve PCA](gorsel/k2-tur-01.png)

*Türetme kartı: Otokodlayıcı, gürültü giderici otokodlayıcı ve PCA (adımlar numaralı).*

#### 2. Maskeli modelleme: dilde ve görüntüde

BERT'in maskeli dil modellemesi (masked language modeling, MLM) konumların bir alt kümesini `M` seçer (tipik *p* = %15), bu konumlardaki belirteçleri özel bir `<mask>` belirteciyle değiştirir ve yalnız o konumlarda çapraz entropi hesaplar (D2L §11.4.2.2, denklem 11.10; UDL §12.6.1, Şekil 12.10):

![Formül: L_{\text{MLM}}(\theta) = -\frac{1}{|\mathcal{M}|}\sum_{i\in\mathcal{M}} \ln P_\theta(x_i \mid \tilde x).](gorsel/k2-form-02.png)

Görüntüde aynı kalıp, sınıf olasılığı yerine piksel regresyonuyla yazılır (MAE §3, "Reconstruction target"):

![Formül: L_{\text{MAE}} = \frac{1}{|\mathcal{M}|}\sum_{i\in\mathcal{M}} \frac{1}{P^2C}\,\big\lVert \hat x_i - t_i\big\rVert_2^2 ,](gorsel/k2-form-03.png)

*t*ᵢ hedeftir: ham piksel *x*ᵢ ya da yama başına normalleştirilmiş *x*ᵢ (Bölüm 7). Kalıp aynıdır; MAE §1 üç farkı sayar:

![Türetme kartı: 2. Maskeli modelleme: dilde ve görüntüde](gorsel/k2-tur-02.png)

*Türetme kartı: Maskeli modelleme: dilde ve görüntüde (adımlar numaralı).*

#### 3. Rastgele maskeleme ve `argsort` hilesi

MAE yamaları yerine koymadan (without replacement), düzgün dağılımla seçer: her *n*ᵥ-elemanlı alt küme eşit olasılıklıdır (MAE §3, "Masking"). Uygulama seyrek işlem gerektirmez; gürültüyü sıralar (MAE §3, "Simple implementation"; Dikkat notu: `ids_shuffle = argsort(noise)`, `ids_restore = argsort(ids_shuffle)`).

![Türetme kartı: 3. Rastgele maskeleme ve argsort hilesi](gorsel/k2-tur-03.png)

*Türetme kartı: Rastgele maskeleme ve argsort hilesi (adımlar numaralı).*

#### 4. Ters permütasyon ve geri sıralama

Kodlayıcı belirteçleri karışık sırada işler. Çözücüye vermeden önce özgün sıraya dönmek gerekir. Önerme: *ρ* = argsort(*σ*) ise *ρ* = *σ*⁻¹, yani *σ*(*ρ*(*i*)) = *i* ve *ρ*(*σ*(*j*)) = *j*.

![Türetme kartı: 4. Ters permütasyon ve geri sıralama](gorsel/k2-tur-04.png)

*Türetme kartı: Ters permütasyon ve geri sıralama (adımlar numaralı).*

#### 5. Asimetrik kodlayıcı: yalnız görünen yamalar

MAE kodlayıcısı standart bir ViT'dir (Ders 0008); farkı yalnız görünen yamalara uygulanmasıdır (MAE §3, "MAE encoder"):

![Formül: h_i = x_iE + p_i \quad (i = 1..N), \qquad Z^{(0)} = \big[\,c + p_0;\ h_{\sigma(1)};\ \dots;\ h_{\sigma(n_v)}\,\big],](gorsel/k2-form-04.png)

![Formül: Z^{(l)} = \mathrm{Blok}_l\big(Z^{(l-1)}\big),\ l = 1..M, \qquad Z = \mathrm{LN}\big(Z^{(M)}\big) \in \mathbb{R}^{(1+n_v)\times D}.](gorsel/k2-form-05.png)

![Türetme kartı: 5. Asimetrik kodlayıcı: yalnız görünen yamalar](gorsel/k2-tur-05.png)

*Türetme kartı: Asimetrik kodlayıcı: yalnız görünen yamalar (adımlar numaralı).*

#### 6. Çözücü: maske belirteci ve konum gömmesi

Çözücü girdisi bütün kümedir: kodlanmış görünür belirteçler ve maske belirteçleri (MAE §3, "MAE decoder"):

![Formül: \tilde Z = ZW_d + \mathbf{1}b_d^\top \in \mathbb{R}^{(1+n_v)\times D_d}, \qquad Y^{(0)}_i = \begin{cases} \tilde Z_{1+\rho(i)} + q_i, & i\in\mathcal{V} \\ \mathbf{m} + q_i, & i\in\mathcal{M}\end{cases}](gorsel/k2-form-06.png)

![Formül: Y = \mathrm{LN}\big(\mathrm{Blok}^d_{M_d}\circ\dots\circ\mathrm{Blok}^d_1\big(Y^{(0)}\big)\big), \qquad \hat x_i = Y_iW_p + b_p \in \mathbb{R}^{P^2C}.](gorsel/k2-form-07.png)

![Türetme kartı: 6. Çözücü: maske belirteci ve konum gömmesi](gorsel/k2-tur-06.png)

*Türetme kartı: Çözücü: maske belirteci ve konum gömmesi (adımlar numaralı).*

#### 7. Kayıp: yalnız maskeli yamalar ve normalleştirilmiş piksel hedefi

Hedef yama başına normalleştirilir (MAE §3, "Reconstruction target"; Tablo 1d):

![Formül: \mu_i = \frac{1}{P^2C}\sum_{k=1}^{P^2C} x_{ik}, \qquad s_i^2 = \frac{1}{P^2C-1}\sum_{k=1}^{P^2C}(x_{ik}-\mu_i)^2, \qquad t_i = \frac{x_i - \mu_i\mathbf{1}}{\sqrt{s_i^2 + \epsilon}},](gorsel/k2-form-08.png)

![Formül: L = \frac{\sum_{i=1}^{N} m_i\,\ell_i}{\sum_{i=1}^{N} m_i}, \qquad \ell_i = \frac{1}{P^2C}\lVert \hat x_i - t_i\rVert_2^2 .](gorsel/k2-form-09.png)

![Türetme kartı: 7. Kayıp: yalnız maskeli yamalar ve normalleştirilmiş piksel hedefi](gorsel/k2-tur-07.png)

*Türetme kartı: Kayıp: yalnız maskeli yamalar ve normalleştirilmiş piksel hedefi (adımlar numaralı).*

#### 8. Hesap tasarrufunun belirteç sayısıyla hesaplanması

Ders 0008'in blok formülü `F_(blok) (n, D) = 24nD^2 + 4n^2 D`'dir (yalnız matris çarpımları, ileri geçiş). MAE'nin bir ileri geçişi beş parçadır:

![Formül: F(r) = \underbrace{2N\,P^2C\,D}_{\text{yama gömme}} + \underbrace{M\,F_{\text{blok}}(n_e, D)}_{\text{kodlayıcı}} + \underbrace{2n_eDD_d}_{W_d} + \underbrace{M_d\,F_{\text{blok}}(N+1, D_d)}_{\text{çözücü}} + \underbrace{2N D_d P^2C}_{\text{tahmin başı}},](gorsel/k2-form-10.png)

*n*ₑ = 1 + *n*ᵥ (MAE) ya da *n*ₑ = 1 + *N* (maske belirteci kodlayıcıda). Yama gömme bütün *N* yamaya uygulanır, çünkü maskeleme gömmeden sonra yapılır.

![Türetme kartı: 8. Hesap tasarrufunun belirteç sayısıyla hesaplanması](gorsel/k2-tur-08.png)

*Türetme kartı: Hesap tasarrufunun belirteç sayısıyla hesaplanması (adımlar numaralı).*

#### 9. Maske oranı deneyi ve yüksek oranın gerekçesi

MAE Şekil 5, ViT-L'de oranı %10'dan %90'a tarar. Doğrusal yoklama %75'e kadar düzenli artar, sonra düşer: %10'da 54,6, %75'te 73,5, %90'da 66,1. İnce ayar daha az duyarlıdır: %40-80 arası 84,5-85,0. Bütün ince ayar sonuçları sıfırdan eğitimden (82,5) iyidir (MAE §4.1, "Masking ratio"). BERT'in tipik oranı %15'tir; görüde önceki çalışmalar %20-50 kullanır.

Gerekçeyi sayıyla görelim. Bir maskeli yama komşularından kurtarılabiliyorsa görev "ara değerle"ye iner. Bir iç yamanın dört komşusunun (yukarı, aşağı, sol, sağ) da maskeli olma olasılığını hesaplayalım.

![Türetme kartı: 9. Maske oranı deneyi ve yüksek oranın gerekçesi](gorsel/k2-tur-09.png)

*Türetme kartı: Maske oranı deneyi ve yüksek oranın gerekçesi (adımlar numaralı).*

#### 10. Doğrusal yoklamada zayıf, ince ayarda güçlü

1. **İki protokol.** Doğrusal yoklama (linear probing): kodlayıcı dondurulur, üstüne yalnız doğrusal sınıflandırıcı eğitilir. Ölçtüğü şey özniteliklerin doğrusal ayrılabilirliğidir. MAE yoklamada özniteliğin önüne afinsiz bir BatchNorm koyar; eğitimden sonra doğrusal katmana katlanabilir, yani doğrusal kalır (MAE Ek A.1). İnce ayar (fine-tuning): bütün ağ eğitilir.
2. **MAE'nin özellikleri az doğrusal ayrılabilir.** ViT-L'de MAE doğrusal yoklamada 73,5 (1600 epoch'ta 75,8), MoCo v3 77,6'dır (MAE Ek B, Şekil 9). Ama yalnız son bloğu ayarlamak MAE'yi 73,5'ten 81,0'a çıkarır; son bloğun yalnız MLP yarısı bile 79,1 verir. Bir ya da daha çok blok ayarlanınca MAE her durumda MoCo v3'ten iyidir; dört blokta fark 2,6 puandır (MAE §4.3, Şekil 9).
3. **Neden?** MAE'nin öğrendiği öznitelikler güçlü ama *doğrusal olmayan* özniteliklerdir. Kontrastif kayıp (Ders 0011) sınıf benzeri bir benzerlik yapısını doğrudan son katmana yazar. MAE'nin amacı piksel üretmektir; son katmanların bir kısmı yeniden yapılandırmaya özelleşir.
4. **Çözücü derinliğinin etkisi.** Çözücü derinleşince yeniden yapılandırmaya özelleşme çözücüye kayar; kodlayıcının son katmanları daha soyut kalır. 1 bloklu çözücüyle yoklama 65,5, 8 bloklu çözücüyle 73,5'tir; ince ayar 84,8 ve 84,9 ile neredeyse aynıdır (MAE Tablo 1a). İnce ayarda kodlayıcının son katmanları zaten yeniden uyarlanır.
5. **Değerlendirme dersi.** Doğrusal yoklama ile ince ayar büyük ölçüde ilişkisizdir; doğrusal ayrılabilirlik temsil kalitesinin tek ölçüsü değildir. Yoklama, tespit gibi aktarım görevleriyle de iyi ilişkili değildir (MAE §4.3 sonu).

#### 11. Kontrastif yöntemlerle karşılaştırma

![Tablo](gorsel/k2-tab-01.png)

Ek olarak MAE negatif örnek, büyük batch ya da momentum kodlayıcı gerektirmez. Bedeli: çıktı piksellerdir; öznitelikler doğrudan "benzerlik araması" için hazır değildir. DINO ailesi (Ders 0013) bu iki dünyayı birleştirir: DINOv2'nin iBOT kaybı maskeli yama tahminini öz-damıtma ile yapar.

#### 12. MAE ile ön eğitilmiş ViT: SAM ve yoğun görevler

![Türetme kartı: 12. MAE ile ön eğitilmiş ViT: SAM ve yoğun görevler](gorsel/k2-tur-10.png)

*Türetme kartı: MAE ile ön eğitilmiş ViT: SAM ve yoğun görevler (adımlar numaralı).*

#### 13. Videoya genişleme: tüp maskeleme

![Türetme kartı: 13. Videoya genişleme: tüp maskeleme](gorsel/k2-tur-11.png)

*Türetme kartı: Videoya genişleme: tüp maskeleme (adımlar numaralı).*

![MAE akışı: yamalar, maskeleme, kodlayıcı yalnız görünen yamalarda, geri sıralama ve maske belirteçleri, hafif çözücü, maskeli yamalarda kayıp](gorsel/k2-sek-01.png)

*Şekil 1. MAE'nin asimetrik kodlayıcı-çözücüsü (MAE Şekil 1'in şematik hâli). 16 yamalı bir girdide 4 yama görünür kalır. Kodlayıcı yalnız bu 4 yamayı (ve CLS'i) işler. Maske belirteçleri kodlayıcıdan sonra eklenir; `ids_restore` ile özgün sıraya dizilir ve çözücü konum gömmesini alır.*

### Elle örnek

#### Örnek 1: 8 yamada `argsort` hilesi

*N* = 8, *r* = 0,75. *n*ᵥ = ⌊8·0,25⌋ = 2. Gürültü:

![Formül: u = (0{,}42;\ 0{,}91;\ 0{,}07;\ 0{,}66;\ 0{,}23;\ 0{,}85;\ 0{,}54;\ 0{,}12).](gorsel/k2-form-11.png)

![Türetme kartı: Örnek 1: 8 yamada argsort hilesi](gorsel/k2-tur-12.png)

*Türetme kartı: Örnek 1: 8 yamada argsort hilesi (adımlar numaralı).*

Kod bölüm 1 bu ara sonuçların hepsini yazdırır (Şekil 2 aynı örneği gösterir).

![Örnek 1: gürültü, ids_shuffle, ids_restore ve geri sıralama](gorsel/k2-sek-02.png)

*Şekil 2. Örnek 1. Üstte özgün sıra, altta karışık sıra. `ids_shuffle` karışık dizinin her yerine hangi yamanın geldiğini, `ids_restore` her yamanın karışık dizide nerede olduğunu söyler. Oklar *i* → *ρ*(*i*) eşlemesidir; geri sıralamada *y*ᵢ = *ỹ*ᵨ₍ᵢ₎ okunur.*

#### Örnek 2: komşuların hepsinin maskeli olma olasılığı

*N* = 64 (8×8), *n*ᵥ = 16, *k* = 4 komşu. Bölüm 9'un çarpımı:

![Formül: \frac{47}{63}\cdot\frac{46}{62}\cdot\frac{45}{61}\cdot\frac{44}{60} = 0{,}746032\cdot0{,}741935\cdot0{,}737705\cdot0{,}733333.](gorsel/k2-form-12.png)

Adım adım: 0,746032·0,741935 = 0,553507; ·0,737705 = 0,408325; ·0,733333 = 0,299438. Yaklaşık formül 0,75⁴ = 0,316406. Paydalar 63'ten başlar: *i* maskeli verildiği için evren *N* − 1 = 63 yamadır; bunların 63 − 16 = 47'si maskelidir (ilk payın kaynağı). *r* = 0,15 için *n*ᵥ = ⌊64·0,85⌋ = 54: 9/63·8/62·7/61·6/60 = 0,000211. Kod bölüm 3 formülü 20 000 maskeli örnekte Monte Carlo ile doğrular.

#### Örnek 3: yama başına normalleştirme ve maskeli kayıp

Üç tek kanallı 2×2 yama (*P*²*C* = 4), düzleştirilmiş:

![Formül: x_1 = (2, 4, 4, 6),\quad x_2 = (0{,}1;\ 0{,}2;\ 0{,}2;\ 0{,}3),\quad x_3 = (5, 5, 5, 5).](gorsel/k2-form-13.png)

![Türetme kartı: Örnek 3: yama başına normalleştirme ve maskeli kayıp](gorsel/k2-tur-13.png)

*Türetme kartı: Örnek 3: yama başına normalleştirme ve maskeli kayıp (adımlar numaralı).*

#### Örnek 4: ViT-L'de belirteç sayısı ve FLOP

Bölüm 8'in sayıları elle bulunur; burada kısa özet. *n*ₑ: 197 → 50. Kodlayıcı bloğu: doğrusal terim 4,958 → 1,258 GFLOP (oran 197/50 = 3,94), karesel terim 0,159 → 0,010 GFLOP (oran (197/50)² = 15,5). Toplam 134,02/41,51 = 3,23. Kod bölüm 5 aynı oranı `FlopCounterMode` ile gerçek ViT-L boyutlu MAE üzerinde ölçer.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0012_mae_maskeleme.py`. Çalıştırma (GPU kilidi ve bellek kapısıyla): `asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe asama-5\kod\0012_mae_maskeleme.py`. Ortam: Python 3.12, PyTorch 2.15.0+cu132, torchvision 0.29.2, timm 1.0.31, NumPy 2.5.4, Matplotlib 3.11.2; GPU RTX 5070 Ti. Tohum sabit. Veri: CIFAR-10 (`asama-5/veri`, torchvision). Önceden eğitilmiş ağırlık indirilmez; bütün modeller bu betikte eğitilir. Bölüm 1-4 CPU'da, 5-8 GPU'da çalışır; ön eğitim ve ince ayar bf16 otomatik karışık duyarlıkla ([Aşama 3, Ders 0027](../../asama-3/lessons/0027-amp-karisik-duyarlik.html)).

**Fonksiyonlar ve sınıflar.**

- `rastgele_maskele(x, oran)`: Bölüm 3-4. `torch.rand(B, N)` gürültü, `argsort` ile `ids_shuffle`, ikinci `argsort` ile `ids_restore`. `gather` görünür belirteçleri seçer; `expand` dizini *D* eksenine kopyasız yayar. Maske karışık sırada kurulur, `ids_restore` ile özgün sıraya döner.
- `geri_sirala(z, maske_belirteci, ids_restore)`: Bölüm 4, adım 4. Maske belirtecini *N* − *n*ᵥ kez yayar, sona ekler, `gather(ids_restore)` ile özgün sıraya dizer.
- `patchify`, `unpatchify`: (*B*, *C*, *H*, *W*) ↔ (*B*, *N*, *P*²*C*); yama içi sıra (satır, sütun, kanal). `einsum` eksenleri yeniden düzenler. Bölüm 4 sonucu `F.unfold` ile karşılaştırır.
- `yama_normu`, `maskeli_kayip`: Bölüm 7'nin iki denklemi.
- `sincos_2b`: Bölüm 5, adım 2. İlk satır CLS içindir (sıfır).
- `MAE`: Bölüm 5-6. Bloklar `timm`'in `Block` sınıfıdır: Ders 0008'de sıfırdan yazdığımız ön-normalizasyonlu blokla aynı yapı, dikkat `F.scaled_dot_product_attention` ile. Konum gömmeleri öğrenilmez (`register_buffer`). `kodlayicida_maske=True` Tablo 1c'nin karşılaştırma modelidir: maskeli yamaların yerine kodlayıcıda öğrenilen bir maske belirteci konur, kodlayıcı *N* + 1 belirteç işler. `cozucu_konum=False` Bölüm 6'nın önermesini sınar. İlklendirme MAE Ek A.1'e uyar: doğrusal katmanlar Xavier düzgün, yama gömme evrişimi doğrusal katman gibi.
- `mae_flop_formulu`: Bölüm 8'in formülü. `flop_say`: `FlopCounterMode`; yalnız matris çarpımı, evrişim ve dikkat çekirdeklerini sayar.
- `artir`: GPU'da örnek başına rastgele boyutlu kırpma (alan oranı 0,35-1) ve yatay çevirme. `affine_grid` ile her örneğe ayrı ölçek ve öteleme verilir; `grid_sample` çift doğrusal örnekler. Renk titremesi yok (MAE Tablo 1e).
- `on_egit`: AdamW, *β* = (0,9; 0,95), ağırlık sönümü 0,05 (MAE Tablo 8), 2 epoch doğrusal warmup ve kosinüs. Öğrenme oranı 1,5×10⁻³, batch 256. MAE'nin kuralı 1,5×10⁻⁴·*B*/256 olurdu; çok kısa eğitim için 10 kat büyük seçildi.
- `dogrusal_yoklama`: kodlayıcı dondurulur, maskesiz (`oran=0`) çıkışında yama belirteçlerinin ortalaması alınır. Üstüne `BatchNorm1d(affine=False)` + `Linear` (MAE Ek A.1), SGD, momentum 0,9, ağırlık sönümü 0, kosinüs, 100 epoch.
- `ince_ayar`: aynı başlık (BN'siz doğrusal), AdamW, 15 epoch, etiket yumuşatma 0,1, kırpma+çevirme. `"son_blok"` yalnız son bloğu, son LayerNorm'u ve başlığı eğitir (MAE §4.3 kısmi ince ayar); `"tam"` hepsini.

**Bölümler ve eşikler.**

1. Örnek 1: bütün ara diziler; `ids_shuffle[ids_restore]` = birim.
2. 4096 örnekte: her örnekte tam 48 maskeli; ters permütasyon; geri sıralamada görünür belirteç farkı 0; maskelenme sıklığı her yamada 0,75 ± 3*σ* (binom *σ* = 0,0068); merkez ile kenar farkı ≤ 3*σ*.
3. Komşuluk olasılığı: formül ile Monte Carlo farkı < 0,005.
4. `patchify` ↔ `F.unfold` (fark 0); gidiş-dönüş (fark 0); Örnek 3'ün sayıları; görünür yama gradyanı 0; konumsuz çözücüde maskeli tahminler arası fark 0.
5. FLOP formülü ↔ `FlopCounterMode` (fark 0); ViT-L oranı ≈ 3,3; ViT-B'de GPU süresi.
6. Ön eğitim: eğitim ve test kaybı, eğitilmemiş modelden ve "ortalama yama" taban çizgisinden düşük olmalı; görseller (PNG).
7. Maske oranı taraması: 4 oran, doğrusal yoklama.
8. Rastgele ilklendirme ile MAE: doğrusal yoklama, son blok, tam ince ayar.

```
"""Ders 0012 — Maskeli otokodlayıcı: MAE.

Bölümler:
  1. Elle örnek: 8 yama, %75 maske; argsort hilesi (ids_shuffle, ids_restore, maske) ve geri sıralama
  2. rastgele_maskele sıfırdan (batch): tutulan sayı, ters permütasyon, düzgünlük (merkez önyargısı yok)
  3. Komşuluk olasılığı: maskeli yamanın 4 komşusunun da maskeli olma olasılığı (formül ve Monte Carlo)
  4. patchify ↔ F.unfold; yama başına normalleştirilmiş hedef; elle kayıp; görünür yamaya gradyan 0;
     çözücüde konum gömmesi yoksa bütün maske belirteçlerinin aynı çıktıyı vermesi
  5. Hesap tasarrufu: FLOP formülü ↔ FlopCounterMode; ViT-L/16 + 8x512 çözücüde [M]'li ve [M]'siz oran;
     ViT-B/16'da GPU'da ileri+geri süre
  6. CIFAR-10'da MAE ön eğitimi (%75, normalleştirilmiş piksel) ve yeniden yapılandırma görselleri
  7. Maske oranı deneyi: 4 oran, kısa ön eğitim, doğrusal yoklama
  8. Doğrusal yoklama, kısmi ince ayar (son blok) ve tam ince ayar: rastgele ilklendirme ile MAE
GPU bölümleri gpu_calistir.py ile çalışır. Tohum sabit. Veri: asama-5/veri/cifar-10-batches-py.
"""
import copy
import math
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from timm.models.vision_transformer import Block
from torch.utils.flop_counter import FlopCounterMode

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri"
torch.manual_seed(0)
np.random.seed(0)
DEV = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
np.set_printoptions(precision=4, suppress=True)


# ---------------------------------------------------------------- yardımcılar
def rastgele_maskele(x, oran, uretec=None):
    """x: (B, N, D). Her örnekte N(1-oran) belirteci düzgün, yerine koymadan seçer."""
    B, N, D = x.shape
    tut = int(N * (1 - oran))
    gurultu = torch.rand(B, N, device=x.device, generator=uretec)
    ids_shuffle = torch.argsort(gurultu, dim=1)          # küçük gürültü önde: tutulacaklar
    ids_restore = torch.argsort(ids_shuffle, dim=1)      # ters permütasyon
    ids_keep = ids_shuffle[:, :tut]
    x_gorunen = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
    maske = torch.ones(B, N, device=x.device)            # 1: maskeli, 0: görünür
    maske[:, :tut] = 0                                   # karışık sırada ilk 'tut' görünür
    maske = torch.gather(maske, 1, ids_restore)          # özgün sıraya döndür
    return x_gorunen, maske, ids_restore, ids_keep


def geri_sirala(z_gorunen, maske_belirteci, ids_restore):
    """z_gorunen: (B, tut, D) karışık sırada. Maske belirteçlerini ekler, özgün sıraya dizer."""
    B, tut, D = z_gorunen.shape
    N = ids_restore.shape[1]
    z = torch.cat([z_gorunen, maske_belirteci.expand(B, N - tut, D)], dim=1)
    return torch.gather(z, 1, ids_restore.unsqueeze(-1).expand(-1, -1, D))


def patchify(img, p):
    """(B, C, H, W) → (B, N, p*p*C); yama içi sıra (satır, sütun, kanal)."""
    B, C, H, W = img.shape
    h, w = H // p, W // p
    x = img.reshape(B, C, h, p, w, p)
    x = torch.einsum("bchpwq->bhwpqc", x)
    return x.reshape(B, h * w, p * p * C)


def unpatchify(x, p, C=3):
    B, N, _ = x.shape
    h = w = int(round(math.sqrt(N)))
    x = x.reshape(B, h, w, p, p, C)
    x = torch.einsum("bhwpqc->bchpwq", x)
    return x.reshape(B, C, h * p, w * p)


def yama_normu(hedef, eps=1e-6):
    ort = hedef.mean(dim=-1, keepdim=True)
    var = hedef.var(dim=-1, keepdim=True)                # yansız (n-1), PyTorch varsayılanı
    return (hedef - ort) / (var + eps) ** 0.5, ort, var


def maskeli_kayip(tahmin, hedef, maske):
    k = ((tahmin - hedef) ** 2).mean(dim=-1)             # (B, N): yama başına MSE
    return (k * maske).sum() / maske.sum()               # yalnız maskeli yamaların ortalaması


def sincos_2b(D, izgara, cls=True):
    """Sabit 2B sinüs-kosinüs konum gömmesi: D/2 kanal satır, D/2 kanal sütun koordinatı."""
    def bir_b(d, konum):
        omega = 1.0 / 10000 ** (torch.arange(d // 2, dtype=torch.float64) / (d / 2))
        aci = konum[:, None] * omega[None, :]
        return torch.cat([torch.sin(aci), torch.cos(aci)], dim=1)
    i, j = torch.meshgrid(torch.arange(izgara, dtype=torch.float64),
                          torch.arange(izgara, dtype=torch.float64), indexing="ij")
    e = torch.cat([bir_b(D // 2, i.flatten()), bir_b(D // 2, j.flatten())], dim=1)
    if cls:
        e = torch.cat([torch.zeros(1, D, dtype=torch.float64), e], dim=0)
    return e.float().unsqueeze(0)


class MAE(nn.Module):
    def __init__(self, img=32, p=4, D=192, M=6, h=3, Dd=128, Md=4, hd=4,
                 norm_hedef=True, kodlayicida_maske=False, cozucu_konum=True):
        super().__init__()
        self.p, self.N = p, (img // p) ** 2
        self.norm_hedef, self.kodlayicida_maske, self.cozucu_konum = norm_hedef, kodlayicida_maske, cozucu_konum
        izgara = img // p
        self.patch_embed = nn.Conv2d(3, D, p, stride=p)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, D))
        self.register_buffer("pos_embed", sincos_2b(D, izgara))
        self.blocks = nn.ModuleList([Block(D, h, mlp_ratio=4, qkv_bias=True) for _ in range(M)])
        self.norm = nn.LayerNorm(D)
        if kodlayicida_maske:                               # Tablo 1c karşılaştırması için
            self.enc_mask_token = nn.Parameter(torch.zeros(1, 1, D))
        self.decoder_embed = nn.Linear(D, Dd)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, Dd))
        self.register_buffer("decoder_pos_embed", sincos_2b(Dd, izgara))
        self.decoder_blocks = nn.ModuleList([Block(Dd, hd, mlp_ratio=4, qkv_bias=True) for _ in range(Md)])
        self.decoder_norm = nn.LayerNorm(Dd)
        self.decoder_pred = nn.Linear(Dd, p * p * 3)
        self._ilklendir()

    def _ilklendir(self):
        w = self.patch_embed.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))      # evrişimi doğrusal katman gibi ilklendir
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        if self.kodlayicida_maske:
            nn.init.normal_(self.enc_mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def kodla(self, img, oran):
        x = self.patch_embed(img).flatten(2).transpose(1, 2)        # (B, N, D)
        x = x + self.pos_embed[:, 1:]                               # konum, maskelemeden ÖNCE
        B, N, D = x.shape
        if oran == 0:
            maske = torch.zeros(B, N, device=x.device)
            ids_restore = torch.arange(N, device=x.device).expand(B, N)
        elif self.kodlayicida_maske:                                # [M] kodlayıcıda: N belirteç
            _, maske, ids_restore, _ = rastgele_maskele(x, oran)
            mt = self.enc_mask_token + self.pos_embed[:, 1:]
            x = x * (1 - maske.unsqueeze(-1)) + mt * maske.unsqueeze(-1)
        else:
            x, maske, ids_restore, _ = rastgele_maskele(x, oran)
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x), maske, ids_restore

    def coz(self, z, ids_restore):
        z = self.decoder_embed(z)
        if self.kodlayicida_maske and z.shape[1] == self.N + 1:      # sıra zaten özgün
            y = z[:, 1:]
        else:
            y = geri_sirala(z[:, 1:], self.mask_token, ids_restore)
        y = torch.cat([z[:, :1], y], dim=1)
        if self.cozucu_konum:
            y = y + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            y = blk(y)
        y = self.decoder_norm(y)
        return self.decoder_pred(y[:, 1:])                          # CLS atılır: (B, N, p*p*3)

    def forward(self, img, oran=0.75):
        z, maske, ids_restore = self.kodla(img, oran)
        tahmin = self.coz(z, ids_restore)
        hedef = patchify(img, self.p)
        if self.norm_hedef:
            hedef, _, _ = yama_normu(hedef)
        return maskeli_kayip(tahmin, hedef, maske), tahmin, maske


def mae_flop_formulu(N, oran, p, D, M, Dd, Md, kodlayicida_maske=False):
    """Matris çarpımı FLOP'u (ileri geçiş, batch 1). Blok: 24 n D^2 + 4 n^2 D (Ders 0008)."""
    tut = N if (kodlayicida_maske or oran == 0) else int(N * (1 - oran))
    n_e, n_d = tut + 1, N + 1
    yama = 2 * N * (p * p * 3) * D
    kod = M * (24 * n_e * D ** 2 + 4 * n_e ** 2 * D)
    gec = 2 * n_e * D * Dd
    coz = Md * (24 * n_d * Dd ** 2 + 4 * n_d ** 2 * Dd)
    bas = 2 * N * Dd * (p * p * 3)
    return yama + kod + gec + coz + bas, kod, coz


def flop_say(model, x, oran):
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x, oran)
    return fc.get_total_flops()


# ------------------------------------------------------------ 1. elle örnek
print("=== 1. Elle örnek: 8 yama, oran 0.75, argsort hilesi ===")
gurultu = torch.tensor([[0.42, 0.91, 0.07, 0.66, 0.23, 0.85, 0.54, 0.12]])
ids_shuffle = torch.argsort(gurultu, dim=1)
ids_restore = torch.argsort(ids_shuffle, dim=1)
tut = int(8 * (1 - 0.75))
print("gürültü      ", [round(v, 2) for v in gurultu[0].tolist()])
print("ids_shuffle  ", ids_shuffle[0].tolist())
print("ids_restore  ", ids_restore[0].tolist())
print("tut =", tut, " ids_keep", ids_shuffle[0, :tut].tolist())
m = torch.ones(1, 8); m[:, :tut] = 0
print("maske (karışık sıra)", m[0].int().tolist())
m = torch.gather(m, 1, ids_restore)
print("maske (özgün sıra)  ", m[0].int().tolist())
x = (torch.arange(8.) * 10).view(1, 8, 1)
gor = torch.gather(x, 1, ids_shuffle[:, :tut].unsqueeze(-1))
print("x", x.flatten().tolist(), "→ görünür", gor.flatten().tolist())
z = gor + 1                                                          # "kodlayıcı": +1
y = geri_sirala(z, torch.tensor(-1.).view(1, 1, 1), ids_restore)
print("kodlayıcı(+1) sonrası geri sıralı:", y.flatten().tolist())
print("ids_shuffle[ids_restore] =", ids_shuffle[0, ids_restore[0]].tolist())

# ------------------------------------------------------------ 2. toplu maskeleme denetimleri
print("\n=== 2. rastgele_maskele (B=4096, N=64, D=8, oran 0.75) ===")
g = torch.Generator().manual_seed(1)
x = torch.randn(4096, 64, 8, generator=g)
xg, maske, ids_restore, ids_keep = rastgele_maskele(x, 0.75, g)
print("x_gorunen şekli", tuple(xg.shape), " örnek başına maskeli sayısı min/max",
      int(maske.sum(1).min()), int(maske.sum(1).max()))
ar = torch.arange(64).expand(4096, 64)
ids_shuffle = torch.argsort(ids_restore, dim=1)
print("ters permütasyon: ids_shuffle[ids_restore] == arange:",
      bool((torch.gather(ids_shuffle, 1, ids_restore) == ar).all()))
dolu = geri_sirala(xg, torch.zeros(1, 1, 8), ids_restore)
gorunen = (maske == 0).unsqueeze(-1)
print("geri sıralı dizide görünür belirteç = özgün belirteç (fark):",
      float((dolu - x).abs().masked_select(gorunen).max()))
print("maskeli konumlar maske belirteci (0) mı:", bool((dolu.masked_select(~gorunen) == 0).all()))
frek = maske.mean(0).view(8, 8)
merkez = frek[2:6, 2:6].mean().item(); kenar = (frek.sum() - frek[2:6, 2:6].sum()).item() / 48
print(f"yama başına maskelenme sıklığı: ort {frek.mean():.4f}, min {frek.min():.4f}, max {frek.max():.4f}")
print(f"merkez 4x4 ortalaması {merkez:.4f}, kenar halkası ortalaması {kenar:.4f}")
std_bek = math.sqrt(0.75 * 0.25 / 4096)
print(f"binom standart sapması sqrt(0.75*0.25/4096) = {std_bek:.4f}; "
      f"en büyük sapma / std = {(frek - 0.75).abs().max().item() / std_bek:.2f}")

# ------------------------------------------------------------ 3. komşuluk olasılığı
print("\n=== 3. Maskeli iç yamanın 4 komşusunun da maskeli olma olasılığı (8x8 ızgara) ===")
def hepsi_maskeli_formul(N, tut, k):
    return math.comb(N - 1 - k, tut) / math.comb(N - 1, tut)
g = torch.Generator().manual_seed(2)
for oran in [0.15, 0.5, 0.75, 0.9]:
    tut = int(64 * (1 - oran))
    _, mk, _, _ = rastgele_maskele(torch.zeros(20000, 64, 1), oran, g)
    mk = mk.view(-1, 8, 8)
    ic = mk[:, 1:7, 1:7]
    komsu = mk[:, 0:6, 1:7] * mk[:, 2:8, 1:7] * mk[:, 1:7, 0:6] * mk[:, 1:7, 2:8]
    mc = (komsu * ic).sum() / ic.sum()
    print(f"oran {oran:.2f} (tut {tut:2d}): formül {hepsi_maskeli_formul(64, tut, 4):.4f}  "
          f"Monte Carlo {mc.item():.4f}  yaklaşık r^4 = {oran ** 4:.4f}")

# ------------------------------------------------------------ 4. hedef ve kayıp
print("\n=== 4. patchify, yama normu, maskeli kayıp ===")
img = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(3))
pt = patchify(img, 4)
uf = F.unfold(img, 4, stride=4).transpose(1, 2)                      # (B, N, C*p*p) kanal önde
uf = uf.reshape(2, 64, 3, 16).transpose(2, 3).reshape(2, 64, 48)     # (satır, sütun, kanal) sırası
print("patchify şekli", tuple(pt.shape), " F.unfold ile fark", float((pt - uf).abs().max()),
      " unpatchify gidiş-dönüş farkı", float((unpatchify(pt, 4) - img).abs().max()))
e = torch.tensor([[[2., 4., 4., 6.], [0.1, 0.2, 0.2, 0.3], [5., 5., 5., 5.]]])
t, ort, var = yama_normu(e)
print("elle yamalar\n", e[0].numpy())
print("ortalama", [round(v, 4) for v in ort.flatten().tolist()], " yansız varyans", [round(v, 6) for v in var.flatten().tolist()])
print("normalleştirilmiş hedef\n", t[0].numpy())
tah = torch.tensor([[[-1., 0., 0.5, 1.], [0., 0., 0., 0.], [0.2, -0.2, 0., 0.]]], requires_grad=True)
mk = torch.tensor([[1., 0., 1.]])
yb = ((tah - t) ** 2).mean(-1)
print("yama başına MSE", [round(v, 6) for v in yb.flatten().tolist()])
L = maskeli_kayip(tah, t, mk)
L.backward()
print(f"maskeli kayıp = (yama1 + yama3) / 2 = {L.item():.6f}")
print("görünür yamaya (2.) gelen gradyan normu:", float(tah.grad[0, 1].norm()))

torch.manual_seed(0)
m_konumsuz = MAE(cozucu_konum=False).eval()
with torch.no_grad():
    _, tahmin, mk = m_konumsuz(torch.randn(2, 3, 32, 32), 0.75)
tm = tahmin[0][mk[0] == 1]
print("çözücüde konum gömmesi YOKKEN maskeli 48 tahmin arasındaki en büyük fark:",
      float((tm - tm[0]).abs().max()))
torch.manual_seed(0)
m_konumlu = MAE().eval()
with torch.no_grad():
    _, tahmin, mk = m_konumlu(torch.randn(2, 3, 32, 32), 0.75)
tm = tahmin[0][mk[0] == 1]
print("çözücüde konum gömmesi VARKEN aynı fark:", round(float((tm - tm[0]).abs().max()), 4))

# ------------------------------------------------------------ 5. hesap tasarrufu
print("\n=== 5. Hesap: FLOP formülü ve ölçüm ===")
torch.manual_seed(0)
kucuk = MAE().to(DEV).eval()
xk = torch.randn(1, 3, 32, 32, device=DEV)
for oran in [0.0, 0.75]:
    f_form, _, _ = mae_flop_formulu(64, oran, 4, 192, 6, 128, 4)
    f_olc = flop_say(kucuk, xk, oran)
    print(f"küçük MAE, oran {oran:.2f}: formül {f_form:,}  FlopCounterMode {f_olc:,}  fark {f_olc - f_form}")
kucuk_m = MAE(kodlayicida_maske=True).to(DEV).eval()
f_form, _, _ = mae_flop_formulu(64, 0.75, 4, 192, 6, 128, 4, kodlayicida_maske=True)
print(f"küçük MAE, [M] kodlayıcıda: formül {f_form:,}  FlopCounterMode {flop_say(kucuk_m, xk, 0.75):,}")
del kucuk, kucuk_m

print("\nViT-L/16 kodlayıcı (D=1024, M=24) + çözücü (512, 8 blok), 224 piksel, N=196:")
toplam = {}
for ad, km in [("[M] kodlayıcıda", True), ("[M] yalnız çözücüde", False)]:
    f, kod, coz = mae_flop_formulu(196, 0.75, 16, 1024, 24, 512, 8, kodlayicida_maske=km)
    toplam[ad] = f
    print(f"  {ad:20s}: kodlayıcı {kod / 1e9:7.2f} GFLOP, çözücü {coz / 1e9:6.2f} GFLOP, toplam {f / 1e9:7.2f} GFLOP")
print(f"  oran = {toplam['[M] kodlayıcıda'] / toplam['[M] yalnız çözücüde']:.3f}  (makale Tablo 1c: 3.3x)")
_, kod, coz = mae_flop_formulu(196, 0.0, 16, 1024, 24, 512, 8)
print(f"  belirteç başına çözücü / kodlayıcı FLOP: {coz / kod:.4f}  (makale §4.1: %9)")
for oran in [0.5, 0.75, 0.9]:
    a, _, _ = mae_flop_formulu(196, oran, 16, 1024, 24, 512, 8, kodlayicida_maske=True)
    b, _, _ = mae_flop_formulu(196, oran, 16, 1024, 24, 512, 8)
    print(f"  maske oranı {oran:.2f}: kodlayıcı belirteci {int(196 * (1 - oran)) + 1:3d}, tasarruf {a / b:.2f}x")

torch.manual_seed(0)
f_olc = {}
for ad, km in [("[M] kodlayıcıda", True), ("[M] yalnız çözücüde", False)]:
    vl = MAE(img=224, p=16, D=1024, M=24, h=16, Dd=512, Md=8, hd=16, kodlayicida_maske=km).to(DEV).eval()
    f_olc[ad] = flop_say(vl, torch.randn(1, 3, 224, 224, device=DEV), 0.75)
    del vl
    torch.cuda.empty_cache()
print("  FlopCounterMode (ViT-L, batch 1):",
      ", ".join(f"{k} {v / 1e9:.2f} GFLOP" for k, v in f_olc.items()),
      f"→ oran {f_olc['[M] kodlayıcıda'] / f_olc['[M] yalnız çözücüde']:.3f}")

print("\nGPU süresi, ViT-B/16 (D=768, M=12) + çözücü (512, 8 blok), batch 32, bf16, ileri+geri:")
sure = {}
for ad, km in [("[M] kodlayıcıda", True), ("[M] yalnız çözücüde", False)]:
    torch.manual_seed(0)
    vb = MAE(img=224, p=16, D=768, M=12, h=12, Dd=512, Md=8, hd=16, kodlayicida_maske=km).to(DEV)
    xb = torch.randn(32, 3, 224, 224, device=DEV)
    torch.cuda.reset_peak_memory_stats()
    for i in range(13):
        if i == 3:
            torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kayip, _, _ = vb(xb, 0.75)
        kayip.backward()
        vb.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    sure[ad] = (time.perf_counter() - t0) / 10 * 1000
    print(f"  {ad:20s}: {sure[ad]:6.1f} ms/adım, tepe bellek {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    del vb, xb
    torch.cuda.empty_cache()
print(f"  hızlanma {sure['[M] kodlayıcıda'] / sure['[M] yalnız çözücüde']:.2f}x")

# ------------------------------------------------------------ 6. CIFAR-10 ön eğitim
print("\n=== 6. CIFAR-10'da MAE ön eğitimi ===")
tr = torchvision.datasets.CIFAR10(VERI, train=True, download=False)
te = torchvision.datasets.CIFAR10(VERI, train=False, download=False)
ORT = torch.tensor([0.4914, 0.4822, 0.4465], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616], device=DEV).view(1, 3, 1, 1)
def tensore(ds):
    x = torch.from_numpy(ds.data).to(DEV).permute(0, 3, 1, 2).float() / 255
    return (x - ORT) / STD, torch.tensor(ds.targets, device=DEV)
Xtr, Ytr = tensore(tr)
Xte, Yte = tensore(te)
g = torch.Generator().manual_seed(0)
on_idx = torch.randperm(50000, generator=g)[:20000].to(DEV)          # ön eğitim alt kümesi (etiketsiz)
et_idx = torch.randperm(50000, generator=g)[:10000].to(DEV)          # etiketli alt küme (yoklama, ince ayar)
print(f"ön eğitim: {len(on_idx)} görüntü (etiket kullanılmaz); yoklama/ince ayar: {len(et_idx)} etiketli; "
      f"test: {len(Xte)}")


def artir(x, olcek=(0.35, 1.0)):
    """GPU'da örnek başına rastgele boyutlu kırpma + yatay çevirme (affine_grid ile)."""
    B = x.shape[0]
    s = torch.empty(B, device=x.device).uniform_(*olcek).sqrt()     # kenar oranı = sqrt(alan oranı)
    tx = (torch.rand(B, device=x.device) * 2 - 1) * (1 - s)
    ty = (torch.rand(B, device=x.device) * 2 - 1) * (1 - s)
    cev = torch.where(torch.rand(B, device=x.device) < 0.5, -1.0, 1.0)
    teta = torch.zeros(B, 2, 3, device=x.device)
    teta[:, 0, 0] = s * cev; teta[:, 0, 2] = tx
    teta[:, 1, 1] = s; teta[:, 1, 2] = ty
    izgara = F.affine_grid(teta, x.shape, align_corners=False)
    return F.grid_sample(x, izgara, mode="bilinear", padding_mode="reflection", align_corners=False)


def cizelge(adim, toplam, isinma):
    if adim < isinma:
        return (adim + 1) / isinma
    return 0.5 * (1 + math.cos(math.pi * (adim - isinma) / (toplam - isinma)))


def on_egit(oran, epok, B=256, lr=1.5e-3, kayit=None, tohum=0):
    torch.manual_seed(tohum)
    model = MAE().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    adim_ep = len(on_idx) // B
    toplam = epok * adim_ep
    adim = 0
    for ep in range(epok):
        sira = on_idx[torch.randperm(len(on_idx), device=DEV)]
        top = 0.0
        for i in range(adim_ep):
            for gr in opt.param_groups:
                gr["lr"] = lr * cizelge(adim, toplam, 2 * adim_ep)
            xb = artir(Xtr[sira[i * B:(i + 1) * B]])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                kayip, _, _ = model(xb, oran)
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
            adim += 1
            top += kayip.item()
        if kayit is not None:
            kayit.append(top / adim_ep)
    return model


@torch.no_grad()
def test_kaybi(model, oran, n=2000):
    torch.manual_seed(123)
    top = 0.0
    for i in range(0, n, 500):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            k, _, _ = model(Xte[i:i + 500], oran)
        top += k.item() * 500
    return top / n


EPOK_ANA = 80
torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
egri = []
mae = on_egit(0.75, EPOK_ANA, kayit=egri)
torch.cuda.synchronize()
print(f"ViT (D=192, 6 blok, 3 baş) + çözücü (128, 4 blok), 4x4 yama, N=64, oran 0.75, {EPOK_ANA} epoch, "
      f"süre {time.perf_counter() - t0:.0f} s, tepe bellek {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
print("eğitim kaybı (normalleştirilmiş piksel, maskeli yamalar): epoch 1 {:.4f}, 10 {:.4f}, 40 {:.4f}, {} {:.4f}"
      .format(egri[0], egri[9], egri[39], EPOK_ANA, egri[-1]))
mae.eval()
for oran in [0.75, 0.85, 0.95]:
    print(f"test kaybı, oran {oran:.2f}: {test_kaybi(mae, oran):.4f}")
torch.manual_seed(0)
rast = MAE().to(DEV).eval()
print(f"eğitilmemiş model test kaybı, oran 0.75: {test_kaybi(rast, 0.75):.4f} (hedefin varyansı ≈ 1)")

# ortalama yama tahmini (taban çizgisi): her maskeli yamayı 0 (yamanın kendi ortalaması) tahmin et
print("taban çizgisi 'her pikseli yamanın ortalaması say' (normalleştirilmiş hedefte tahmin 0): kayıp ≈ "
      f"{float(yama_normu(patchify(Xte[:2000], 4))[0].pow(2).mean()):.4f}")


@torch.no_grad()
def gorsel(model, x, oran, tohum):
    torch.manual_seed(tohum)
    _, tahmin, maske = model(x, oran)
    hedef = patchify(x, 4)
    _, ort, var = yama_normu(hedef)
    tahmin_px = tahmin.float() * (var + 1e-6) ** 0.5 + ort         # görüntüleme için normu geri al
    m = maske.unsqueeze(-1)
    maskeli_girdi = unpatchify(hedef * (1 - m), 4)                 # maskeli yama 0: veri ortalaması rengi
    birlesik = unpatchify(hedef * (1 - m) + tahmin_px * m, 4)
    duz = unpatchify(tahmin_px, 4)
    return maskeli_girdi, duz, birlesik, maske


def goster(t):
    return (t * STD + ORT).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()


sec = Xte[torch.arange(8, device=DEV) * 125]
fig, ax = plt.subplots(8, 6, figsize=(9, 12.5))
basliklar = ["özgün", "maskeli %75", "çıktı (ham)", "görünür + tahmin", "maskeli %95", "görünür + tahmin"]
mg75, duz75, bir75, _ = gorsel(mae, sec, 0.75, 7)
mg95, _, bir95, _ = gorsel(mae, sec, 0.95, 7)
for j, t in enumerate([sec, mg75, duz75, bir75, mg95, bir95]):
    im = goster(t)
    for i in range(8):
        a = ax[i, j]
        a.imshow(im[i], interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
        if i == 0:
            a.set_title(basliklar[j], fontsize=9)
fig.suptitle("CIFAR-10 test: küçük MAE, %75 maskeyle eğitildi (normalleştirilmiş piksel hedefi)", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0012_yeniden_yapilandirma.png", dpi=110)
plt.close(fig)

# ------------------------------------------------------------ 7. maske oranı deneyi
print("\n=== 7. Maske oranı deneyi: 25 epoch ön eğitim + doğrusal yoklama ===")


@torch.no_grad()
def oznitelik(model, X):
    model.eval()
    out = []
    for i in range(0, len(X), 1000):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, _, _ = model.kodla(X[i:i + 1000], 0.0)
        out.append(z[:, 1:].float().mean(1))                         # yama belirteçlerinin ortalaması
    return torch.cat(out)


def dogrusal_yoklama(model, epok=100):
    torch.manual_seed(0)
    ftr, fte = oznitelik(model, Xtr[et_idx]), oznitelik(model, Xte)
    ytr = Ytr[et_idx]
    bas = nn.Sequential(nn.BatchNorm1d(ftr.shape[1], affine=False), nn.Linear(ftr.shape[1], 10)).to(DEV)
    opt = torch.optim.SGD(bas.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0)
    B, adim_ep = 256, len(ftr) // 256
    toplam, adim = epok * adim_ep, 0
    for ep in range(epok):
        sira = torch.randperm(len(ftr), device=DEV)
        bas.train()
        for i in range(adim_ep):
            for gr in opt.param_groups:
                gr["lr"] = 0.1 * cizelge(adim, toplam, adim_ep)
            j = sira[i * B:(i + 1) * B]
            k = F.cross_entropy(bas(ftr[j]), ytr[j])
            opt.zero_grad(); k.backward(); opt.step(); adim += 1
    bas.eval()
    with torch.no_grad():
        return (bas(fte).argmax(1) == Yte).float().mean().item()


EPOK_TARAMA = 25
oran_sonuc = {}
t0 = time.perf_counter()
for oran in [0.25, 0.5, 0.75, 0.9]:
    mdl = on_egit(oran, EPOK_TARAMA)
    oran_sonuc[oran] = dogrusal_yoklama(mdl)
    print(f"oran {oran:.2f}: kodlayıcı belirteci {int(64 * (1 - oran)) + 1:2d}, doğrusal yoklama {oran_sonuc[oran]:.4f}")
    del mdl
print(f"(tarama süresi {time.perf_counter() - t0:.0f} s)")
torch.manual_seed(0)
lin_rast = dogrusal_yoklama(MAE().to(DEV))
print(f"eğitilmemiş (rastgele) kodlayıcı, doğrusal yoklama {lin_rast:.4f}")

# ------------------------------------------------------------ 8. yoklama ve ince ayar
print(f"\n=== 8. Doğrusal yoklama ve ince ayar (10 000 etiketli, 15 epoch; ana MAE: {EPOK_ANA} epoch) ===")


class Siniflandirici(nn.Module):
    def __init__(self, mae):
        super().__init__()
        self.mae = mae
        self.bas = nn.Linear(192, 10)
        nn.init.trunc_normal_(self.bas.weight, std=0.02); nn.init.zeros_(self.bas.bias)

    def forward(self, x):
        z, _, _ = self.mae.kodla(x, 0.0)
        return self.bas(z[:, 1:].mean(1))


def ince_ayar(mae, kip, epok=15, B=128, lr=1e-3):
    torch.manual_seed(0)
    model = Siniflandirici(mae).to(DEV)
    for prm in model.mae.parameters():
        prm.requires_grad = False
    if kip == "tam":
        for prm in model.mae.parameters():
            prm.requires_grad = True
    elif kip == "son_blok":
        for prm in list(model.mae.blocks[-1].parameters()) + list(model.mae.norm.parameters()):
            prm.requires_grad = True
    egitilen = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(egitilen, lr=lr, weight_decay=0.05)
    adim_ep = len(et_idx) // B
    toplam, adim = epok * adim_ep, 0
    for ep in range(epok):
        model.train()
        sira = et_idx[torch.randperm(len(et_idx), device=DEV)]
        for i in range(adim_ep):
            for gr in opt.param_groups:
                gr["lr"] = lr * cizelge(adim, toplam, adim_ep)
            j = sira[i * B:(i + 1) * B]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                k = F.cross_entropy(model(artir(Xtr[j], (0.5, 1.0))), Ytr[j], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); k.backward(); opt.step(); adim += 1
    model.eval()
    dogru = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(Xte), 1000):
            dogru += (model(Xte[i:i + 1000]).argmax(1) == Yte[i:i + 1000]).sum().item()
    return dogru / len(Xte), sum(p.numel() for p in egitilen)


lin_mae = dogrusal_yoklama(mae)
sonuc = {"doğrusal": {"rastgele": lin_rast, "MAE": lin_mae}}
for kip in ["son_blok", "tam"]:
    sonuc[kip] = {}
    for ad in ["rastgele", "MAE"]:
        torch.manual_seed(0)
        kaynak = MAE().to(DEV) if ad == "rastgele" else copy.deepcopy(mae)
        acc, n = ince_ayar(kaynak, kip)
        sonuc[kip][ad] = acc
        print(f"{kip:9s} {ad:9s}: test doğruluğu {acc:.4f}  (eğitilen parametre {n:,})")
print(f"doğrusal  rastgele : test doğruluğu {lin_rast:.4f}")
print(f"doğrusal  MAE      : test doğruluğu {lin_mae:.4f}")
print(f"MAE'nin son blok ayarıyla kazancı (doğrusala göre): {sonuc['son_blok']['MAE'] - lin_mae:+.4f}")

# ------------------------------------------------------------ şekil: kayıp, oran, yoklama
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].plot(range(1, EPOK_ANA + 1), egri, color="#2563eb")
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("maskeli yamalarda MSE"); ax[0].set_title("Ön eğitim kaybı (%75)")
ax[0].grid(alpha=.3)
o = list(oran_sonuc)
ax[1].plot([100 * v for v in o], [100 * oran_sonuc[v] for v in o], "o-", color="#2563eb", label="MAE")
ax[1].axhline(100 * lin_rast, ls="--", color="#888", label="rastgele kodlayıcı")
ax[1].set_xlabel("maske oranı (%)"); ax[1].set_ylabel("doğrusal yoklama (%)")
ax[1].set_title(f"Maske oranı ({EPOK_TARAMA} epoch)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
kipler = ["doğrusal", "son_blok", "tam"]
xs = np.arange(3)
ax[2].bar(xs - 0.18, [100 * sonuc[k]["rastgele"] for k in kipler], 0.36, color="#bbb", label="rastgele ilk.")
ax[2].bar(xs + 0.18, [100 * sonuc[k]["MAE"] for k in kipler], 0.36, color="#2563eb", label="MAE")
for i, k in enumerate(kipler):
    for dx, ad in [(-0.18, "rastgele"), (0.18, "MAE")]:
        ax[2].text(i + dx, 100 * sonuc[k][ad] + 0.5, f"{100 * sonuc[k][ad]:.1f}", ha="center", fontsize=8)
ax[2].set_xticks(xs, ["doğrusal\nyoklama", "son blok\n+ baş", "tam ince\nayar"])
ax[2].set_ylabel("test doğruluğu (%)"); ax[2].set_title("10 000 etiketle"); ax[2].legend(fontsize=8)
ax[2].set_ylim(0, 100)
fig.tight_layout()
fig.savefig(CIKTI / "0012_oran_yoklama.png", dpi=120)
plt.close(fig)
print("\nPNG: cikti/0012_yeniden_yapilandirma.png, 0012_oran_yoklama.png")
```

**Çıktı** (bu makinede, GPU kilidi beklemesi hariç yaklaşık 8,5 dakika; ilk satır PyTorch'un `FlopCounterMode` uyarısıdır (triton kurulu değil; bu derste triton çekirdeği yok, sayım etkilenmez)):

```
W1201 02:54:57.357000 23780 Lib\site-packages\torch\utils\flop_counter.py:113] triton not found; flop counting will not work for triton kernels
=== 1. Elle örnek: 8 yama, oran 0.75, argsort hilesi ===
gürültü       [0.42, 0.91, 0.07, 0.66, 0.23, 0.85, 0.54, 0.12]
ids_shuffle   [2, 7, 4, 0, 6, 3, 5, 1]
ids_restore   [3, 7, 0, 5, 2, 6, 4, 1]
tut = 2  ids_keep [2, 7]
maske (karışık sıra) [0, 0, 1, 1, 1, 1, 1, 1]
maske (özgün sıra)   [1, 1, 0, 1, 1, 1, 1, 0]
x [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0] → görünür [20.0, 70.0]
kodlayıcı(+1) sonrası geri sıralı: [-1.0, -1.0, 21.0, -1.0, -1.0, -1.0, -1.0, 71.0]
ids_shuffle[ids_restore] = [0, 1, 2, 3, 4, 5, 6, 7]

=== 2. rastgele_maskele (B=4096, N=64, D=8, oran 0.75) ===
x_gorunen şekli (4096, 16, 8)  örnek başına maskeli sayısı min/max 48 48
ters permütasyon: ids_shuffle[ids_restore] == arange: True
geri sıralı dizide görünür belirteç = özgün belirteç (fark): 0.0
maskeli konumlar maske belirteci (0) mı: True
yama başına maskelenme sıklığı: ort 0.7500, min 0.7349, max 0.7637
merkez 4x4 ortalaması 0.7492, kenar halkası ortalaması 0.7503
binom standart sapması sqrt(0.75*0.25/4096) = 0.0068; en büyük sapma / std = 2.24

=== 3. Maskeli iç yamanın 4 komşusunun da maskeli olma olasılığı (8x8 ızgara) ===
oran 0.15 (tut 54): formül 0.0002  Monte Carlo 0.0003  yaklaşık r^4 = 0.0005
oran 0.50 (tut 32): formül 0.0528  Monte Carlo 0.0524  yaklaşık r^4 = 0.0625
oran 0.75 (tut 16): formül 0.2994  Monte Carlo 0.2996  yaklaşık r^4 = 0.3164
oran 0.90 (tut  6): formül 0.6631  Monte Carlo 0.6634  yaklaşık r^4 = 0.6561

=== 4. patchify, yama normu, maskeli kayıp ===
patchify şekli (2, 64, 48)  F.unfold ile fark 0.0  unpatchify gidiş-dönüş farkı 0.0
elle yamalar
 [[2.  4.  4.  6. ]
 [0.1 0.2 0.2 0.3]
 [5.  5.  5.  5. ]]
ortalama [4.0, 0.2, 5.0]  yansız varyans [2.666667, 0.006667, 0.0]
normalleştirilmiş hedef
 [[-1.2247  0.      0.      1.2247]
 [-1.2247  0.      0.      1.2247]
 [ 0.      0.      0.      0.    ]]
yama başına MSE [0.087755, 0.749888, 0.02]
maskeli kayıp = (yama1 + yama3) / 2 = 0.053878
görünür yamaya (2.) gelen gradyan normu: 0.0
çözücüde konum gömmesi YOKKEN maskeli 48 tahmin arasındaki en büyük fark: 0.0
çözücüde konum gömmesi VARKEN aynı fark: 1.8473

=== 5. Hesap: FLOP formülü ve ölçüm ===
küçük MAE, oran 0.00: formül 480,565,760  FlopCounterMode 480,565,760  fark 0
küçük MAE, oran 0.75: formül 205,265,408  FlopCounterMode 205,265,408  fark 0
küçük MAE, [M] kodlayıcıda: formül 480,565,760  FlopCounterMode 480,565,760

ViT-L/16 kodlayıcı (D=1024, M=24) + çözücü (512, 8 blok), 224 piksel, N=196:
  [M] kodlayıcıda     : kodlayıcı  122.80 GFLOP, çözücü  10.55 GFLOP, toplam  134.02 GFLOP
  [M] yalnız çözücüde : kodlayıcı   30.44 GFLOP, çözücü  10.55 GFLOP, toplam   41.51 GFLOP
  oran = 3.229  (makale Tablo 1c: 3.3x)
  belirteç başına çözücü / kodlayıcı FLOP: 0.0859  (makale §4.1: %9)
  maske oranı 0.50: kodlayıcı belirteci  99, tasarruf 1.86x
  maske oranı 0.75: kodlayıcı belirteci  50, tasarruf 3.23x
  maske oranı 0.90: kodlayıcı belirteci  20, tasarruf 5.79x
  FlopCounterMode (ViT-L, batch 1): [M] kodlayıcıda 134.02 GFLOP, [M] yalnız çözücüde 41.51 GFLOP → oran 3.229

GPU süresi, ViT-B/16 (D=768, M=12) + çözücü (512, 8 blok), batch 32, bf16, ileri+geri:
  [M] kodlayıcıda     :   81.2 ms/adım, tepe bellek 3.62 GB
  [M] yalnız çözücüde :   41.1 ms/adım, tepe bellek 2.57 GB
  hızlanma 1.97x

=== 6. CIFAR-10'da MAE ön eğitimi ===
ön eğitim: 20000 görüntü (etiket kullanılmaz); yoklama/ince ayar: 10000 etiketli; test: 10000
ViT (D=192, 6 blok, 3 baş) + çözücü (128, 4 blok), 4x4 yama, N=64, oran 0.75, 80 epoch, süre 160 s, tepe bellek 1.71 GB
eğitim kaybı (normalleştirilmiş piksel, maskeli yamalar): epoch 1 0.9249, 10 0.4610, 40 0.3944, 80 0.3754
test kaybı, oran 0.75: 0.4778
test kaybı, oran 0.85: 0.5714
test kaybı, oran 0.95: 0.7225
eğitilmemiş model test kaybı, oran 0.75: 1.8885 (hedefin varyansı ≈ 1)
taban çizgisi 'her pikseli yamanın ortalaması say' (normalleştirilmiş hedefte tahmin 0): kayıp ≈ 0.9791

=== 7. Maske oranı deneyi: 25 epoch ön eğitim + doğrusal yoklama ===
oran 0.25: kodlayıcı belirteci 49, doğrusal yoklama 0.5360
oran 0.50: kodlayıcı belirteci 33, doğrusal yoklama 0.5579
oran 0.75: kodlayıcı belirteci 17, doğrusal yoklama 0.5589
oran 0.90: kodlayıcı belirteci  7, doğrusal yoklama 0.5572
(tarama süresi 236 s)
eğitilmemiş (rastgele) kodlayıcı, doğrusal yoklama 0.4323

=== 8. Doğrusal yoklama ve ince ayar (10 000 etiketli, 15 epoch; ana MAE: 80 epoch) ===
son_blok  rastgele : test doğruluğu 0.4852  (eğitilen parametre 447,178)
son_blok  MAE      : test doğruluğu 0.6732  (eğitilen parametre 447,178)
tam       rastgele : test doğruluğu 0.5680  (eğitilen parametre 3,505,466)
tam       MAE      : test doğruluğu 0.7334  (eğitilen parametre 3,505,466)
doğrusal  rastgele : test doğruluğu 0.4323
doğrusal  MAE      : test doğruluğu 0.6041
MAE'nin son blok ayarıyla kazancı (doğrusala göre): +0.0691

PNG: cikti/0012_yeniden_yapilandirma.png, 0012_oran_yoklama.png
```

**Okuma.**

- **1. bölüm:** Örnek 1'in bütün ara dizileri birebir çıkar. `ids_shuffle[ids_restore]` birim permütasyondur (Bölüm 4).
- **2. bölüm:** her örnekte tam 48 maskeli yama vardır; maske sayısı rastgele değil, sabittir. Geri sıralamada görünür belirteç farkı tam 0. Yama başına maskelenme sıklığı 0,7349-0,7637; en büyük sapma binom standart sapmasının 2,24 katı, 3*σ* eşiğinin altında. Merkez 4×4 bölge 0,7492, kenar halkası 0,7503: merkez önyargısı yok (Bölüm 3, adım 5).
- **3. bölüm:** formül ile Monte Carlo en çok 0,0004 farklı (eşik 0,005). %15'te maskeli bir iç yamanın dört komşusunun da maskeli olma olasılığı 0,0002; %75'te 0,2994; %90'da 0,6631. *r*⁴ yaklaşımı küçük ızgarada 0,3 ile 1,7 puan arasında sapar (%75'te 0,3164 ile 0,2994; Bölüm 9, adım 3).
- **4. bölüm:** `patchify` ile `F.unfold` (kanal sırası düzeltilince) ve gidiş-dönüş farkı 0. Örnek 3'ün sayıları çıkar: ℓ = (0,087755; 0,749888; 0,02), *L* = 0,053878; görünür yamanın gradyan normu 0. Çözücüde konum gömmesi yokken 48 maskeli tahminin en büyük farkı tam 0 (Bölüm 6, önerme); konum gömmesiyle 1,85.
- **5. bölüm:** küçük modelde formül ile `FlopCounterMode` farkı 0; %75 maskeyle ileri geçiş 480,6 → 205,3 MFLOP (2,34 kat). ViT-L/16 boyutlu gerçek MAE'de ölçüm de formül de 134,02 ve 41,51 GFLOP verir: oran 3,229, makalenin 3,3 katına yakın (Bölüm 8). Çözücünün belirteç başına payı 0,086 (makale: %9). ViT-B/16'da ileri+geri adım 81,2 ms'den 41,1 ms'ye iner: 1,97 kat; tepe bellek 3,62 GB'tan 2,57 GB'a. Makale ViT-L'de 2,8 kat ölçer (Tablo 2); kodlayıcı büyüdükçe kazanç büyür (Alıştırma 2).
- **6. bölüm:** 80 epoch ön eğitim 160 s, tepe bellek 1,71 GB. Eğitim kaybı 0,925'ten 0,375'e iner; Şekil 5 solda eğri ilk 10 epoch'ta hızla düşer, sonra yavaşça iner. Test kaybı %75'te 0,478; "her pikseli yamanın ortalaması say" taban çizgisi 0,979; eğitilmemiş model 1,889. Model maskeli yamaların desenini gerçekten tahmin eder. %75'le eğitilen model %85 ve %95'te de çalışır; kayıp 0,571 ve 0,723'e çıkar (MAE Şekil 4'ün küçük ölçekli karşılığı).
- **7. bölüm:** 25 epoch'luk taramada doğrusal yoklama %25'te 53,6, %50'de 55,8, %75'te 55,9, %90'da 55,7. Düşük oran açıkça geride; %50-90 arası farklar 0,3 puanın altında ve tek tohumla ölçüldü, yani gürültü düzeyinde. Makalenin ViT-L eğrisindeki belirgin %75 tepesi (Şekil 5) bu küçük modelde ve kısa eğitimde ortaya çıkmaz; görülen eğilim "düşük oran kötü, yüksek oran en az o kadar iyi ve 4 kat ucuz"dur. Eğitilmemiş kodlayıcı 43,2 verir.
- **8. bölüm:** 80 epoch'luk MAE doğrusal yoklamada 60,4 (25 epoch'luk modelden 4,5 puan iyi: uzun eğitim yoklamayı artırır, MAE Şekil 7). Yalnız son blok ve başlık ayarlanınca 67,3 (+6,9); tam ince ayarda 73,3. Rastgele ilklendirmeyle aynı protokoller 43,2, 48,5 ve 56,8 verir: 10 000 etiketle MAE ön eğitimi tam ince ayarda 16,5 puan kazandırır. Doğrusal yoklamadan bir blok ayarına geçişin MAE'de rastgele modelden büyük olması (6,9 ile 5,3) Bölüm 10'un küçük ölçekli izidir. Kontrastif modelle karşılaştırma bu betikte yapılmadı; o karşılaştırma için MAE Şekil 9'a bak.

![Üç maske biçimi: rastgele yüzde 75, blok yüzde 50, ızgara yüzde 75](gorsel/k2-sek-03.png)

*Şekil 3. Maske biçimleri (yeşil: görünür) ve MAE Tablo 1f'nin ViT-L sonuçları (ft: ince ayar, lin: doğrusal yoklama). Blok maskeleme görevi zorlaştırır, yeniden yapılandırma bulanıklaşır; ızgara maskeleme kolaylaştırır, temsil zayıflar. Rastgele örnekleme hem yüksek orana izin verir hem en iyi sonucu verir. Rastgele örnekteki 16 yeşil yama yalnız gösterim içindir.*

![CIFAR-10 test görüntüleri: özgün, yüzde 75 maskeli girdi, ham çıktı, görünür yamalarla birleştirilmiş tahmin, yüzde 95 maskeli girdi ve birleştirilmiş tahmin](gorsel/k2-sek-04.png)

*Şekil 4. Küçük MAE'nin CIFAR-10 test görüntülerinde yeniden yapılandırması. "Çıktı (ham)": modelin bütün 64 yama için çıktısı; görünür yamalarda kayıp olmadığı için oradaki çıktı daha kötüdür (renkli gürültü), makalenin Şekil 2 dipnotundaki olgu. "Görünür + tahmin": görünür yamalar gerçek, maskeli yamalar tahmin. Normalleştirilmiş hedef yüzünden tahmin gerçek yamanın ortalaması ve standart sapmasıyla piksele çevrildi (Bölüm 7, adım 6). %95 sütununda yalnız 3 yama görünür, buna rağmen renkler doğru görünür: bu renk modelden değil, sızıntıdan gelir (Hata 4). Desen ise modelden gelir: kamyonun kırmızı gövdesi, geminin beyaz silueti, köpeğin koyu yüzü kabaca yerindedir.*

![Solda ön eğitim kaybı, ortada maske oranına göre doğrusal yoklama doğruluğu, sağda doğrusal yoklama, son blok ve tam ince ayar doğrulukları](gorsel/k2-sek-05.png)

*Şekil 5. Sol: 80 epoch ön eğitimde maskeli yamalardaki MSE (normalleştirilmiş hedef; hedefin varyansı yaklaşık 1). Orta: 25 epoch ön eğitimde maske oranı ve doğrusal yoklama; kesikli çizgi eğitilmemiş kodlayıcıdır. Sağ: 10 000 etiketli alt kümede üç protokol; gri rastgele ilklendirme, mavi MAE ile ön eğitilmiş kodlayıcı. Bütün sayılar tek tohumlu, CIFAR-10 test kümesinin tamamında (10 000 görüntü).*

### Sık yapılan hatalar

**Hata 1: Geri sıralamada ids\_shuffle kullanmak.** Belirti: kayıp düşer ama yavaş; yeniden yapılandırmalar yamaların yerini karıştırır. Neden: `gather(z, 1, ids_shuffle)` karışık diziyi bir kez daha karıştırır; özgün sıra *ỹ*ᵨ₍ᵢ₎ ister (Bölüm 4). Düzeltme: `ids_restore = argsort(ids_shuffle)` ile `gather`; testi yaz: görünür konumlarda geri sıralı belirteç = özgün belirteç (kod bölüm 2, fark 0).

**Hata 2: Konum gömmesini maskelemeden sonra eklemek ya da çözücüde unutmak.** Belirti: kodlayıcıya karışık sırada konum eklenirse yamalar yanlış konumu alır; çözücüde konum yoksa bütün maskeli yamalara aynı bulanık tahmin çizilir. Neden: seçimden sonra `pos_embed[:, :n_v]` eklemek ilk *n*ᵥ konumu verir, gerçek konumları değil; çözücü sıra değişimine eşdeğişkendir (Bölüm 6, önerme). Düzeltme: kodlayıcıda konum, `rastgele_maskele`'den önce; çözücüde geri sıralamadan sonra bütün *N* + 1 belirtece.

**Hata 3: Kaybı bütün yamalara bölmek ya da maskeyi ters kullanmak.** Belirti: `(k * maske).mean()` kaybı `|M|/N` kat küçültür; öğrenme oranı fiilen değişir, oran taramasında oranlar adil karşılaştırılmaz. `maske`'yi "görünür = 1" sanmak görünür yamaları eğitir: kayıp çabuk düşer (kopyalama), temsil zayıf kalır. Düzeltme: Σ *m*ᵢℓᵢ/Σ *m*ᵢ; kural "1 = maskeli = kayba girer"; görünür yamaya gradyanın 0 olduğunu test et (kod bölüm 4).

**Hata 4: Normalleştirilmiş hedefle eğitilen modelin görselini "kalite" diye okumak.** Belirti: yeniden yapılandırmalar şaşırtıcı derecede doğru renkte. Neden: çıktıyı görüntüye çevirmek için maskeli yamanın *gerçek* ortalaması ve standart sapması kullanılır (Bölüm 7, adım 6); renk ve parlaklık modelden değil, sızıntıdan gelir. Düzeltme: görseli yalnız desen için yorumla; nicel karşılaştırmada test kaybını ve aşağı akış doğruluğunu kullan. Sayısal yeniden yapılandırma kalitesi istiyorsan ham piksel hedefli (`norm_hedef=False`) model eğit.

**Hata 5: MAE kodlayıcısını yalnız doğrusal yoklamayla değerlendirmek.** Belirti: MAE, kontrastif modelden kötü görünür; ekip yöntemi bırakır. Neden: MAE öznitelikleri güçlü ama doğrusal olmayan özniteliklerdir (Bölüm 10). Düzeltme: en az bir blok ya da MLP başlığıyla kısmi ince ayar ölç; tespit ve bölütleme için aktarım sonucuna bak (MAE Şekil 9, Tablo 4).

**Hata 6: Kullanımda maskelemeyi açık bırakmak.** Belirti: ince ayar ve çıkarım her çalıştırmada farklı sonuç verir; doğruluk düşük. Neden: `forward` varsayılan oranla (0,75) çağrılır; kodlayıcı rastgele 16 yama görür. Düzeltme: öznitelik çıkarımında `oran=0`; bu yolda karıştırma da yapılmamalı. Kod `oran == 0` için ayrı yol açar.

**Hata 7: Görünür sayıyı yuvarlarken şaşırmak.** Belirti: *N* = 64, *r* = 0,9 için 6 değil 7 görünür yama bekleyen kod şekil hatası verir. Neden: *n*ᵥ = ⌊*N*(1 − *r*)⌋ ve kayan nokta: 1 − 0,9 = 0,0999…; 64·0,0999… = 6,39 → 6. Düzeltme: *n*ᵥ'yi tek yerde hesapla, şekilleri ondan türet; oranı raporlarken gerçek oranı (58/64 = 0,906) yaz.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** `ids_shuffle = (3, 0, 2, 1)`. `ids_restore` nedir?

a) (3, 0, 2, 1)

b) (1, 3, 2, 0)

c) (0, 1, 2, 3)

d) (2, 3, 1, 0)

**Soru 2.** Çözücüye konum gömmesi eklemeyi unuttun. Eğitimden sonra maskeli yamaların tahminleri için ne beklersin?

a) Daha keskin olurlar, çünkü kodlayıcıda konum vardır

b) Rastgele farklı olurlar

c) Bir görüntünün bütün maskeli yamaları aynı tahmini alır

d) Görünür yamalarla aynı olurlar

**Soru 3.** ViT-L/16 MAE'de maske oranını 0,75'ten 0,5'e indirirsen kodlayıcı-[M]'li modele göre FLOP tasarrufu yaklaşık nasıl değişir?

a) 3,2 kattan 1,9 kata iner

b) 3,2 kattan 2 kata, çünkü tasarruf 1/(1 − *r*)'dir

c) Değişmez; çözücü baskındır

d) 3,2 kattan 6,4 kata çıkar

**Soru 4.** MAE ViT-L doğrusal yoklamada MoCo v3'ün gerisinde, ama yalnız son bloğu ince ayarlayınca öne geçiyor. En iyi açıklama hangisi?

a) MAE daha az epoch eğitildi

b) MAE'nin öznitelikleri zayıf; son blok onları baştan öğreniyor

c) Doğrusal yoklamada BatchNorm kullanıldığı için MAE cezalanıyor

d) MAE öznitelikleri güçlü ama doğrusal ayrılabilir değil; son katmanlar yeniden yapılandırmaya özelleşiyor

**Soru 5.** Bir video MAE'sinde her kareye bağımsız rastgele maske koydun; kayıp çok çabuk düşüyor ama temsil zayıf. Önerilen düzeltme nedir?

a) Maske oranını %15'e indirmek

b) Aynı uzamsal maskeyi bütün karelere uygulamak (tüp maskeleme) ve oranı %90'a çıkarmak

c) Kayıp hesabına görünür yamaları da katmak

d) Çözücüdeki konum gömmesini kaldırmak

### Kendin yap

1. **Elle maskeleme.** *N* = 6, *r* = 0,5, gürültü *u* = (0,8; 0,1; 0,5; 0,3; 0,9; 0,2). `ids_shuffle`, `ids_restore`, `ids_keep` ve özgün sıradaki maskeyi elle bul. Belirteçler *x*ᵢ = *i* ise ve "kodlayıcı" belirteci 10 ile çarpıyorsa, maske belirteci −1 ile geri sıralı diziyi yaz. `rastgele_maskele` yerine sabit gürültüyle aynı adımları kodla doğrula.

**Cevap:**

*n*ᵥ = ⌊6·0,5⌋ = 3. Sıralı: 0,1 (1), 0,2 (5), 0,3 (3), 0,5 (2), 0,8 (0), 0,9 (4). *σ* = (1, 5, 3, 2, 0, 4); `\textttids_keep = (1, 5, 3)`. *ρ*: 0 konum 4'te, 1 konum 0'da, 2 konum 3'te, 3 konum 2'de, 4 konum 5'te, 5 konum 1'de: *ρ* = (4, 0, 3, 2, 5, 1). Karışık maske (0, 0, 0, 1, 1, 1); özgün *m*ᵢ = *m̃*ᵨ₍ᵢ₎ = (1, 0, 1, 0, 1, 0). Görünür (*x*₁, *x*₅, *x*₃) = (1, 5, 3), kodlayıcı sonrası (10, 50, 30). Karışık dizi (10, 50, 30, −1, −1, −1); *y*ᵢ = *ỹ*ᵨ₍ᵢ₎: (−1, 10, −1, 30, −1, 50).

```
u = torch.tensor([[0.8, 0.1, 0.5, 0.3, 0.9, 0.2]])
s = u.argsort(1); r = s.argsort(1)
z = torch.gather(torch.arange(6.).view(1, 6, 1), 1, s[:, :3, None]) * 10
print(s, r, geri_sirala(z, torch.tensor(-1.).view(1, 1, 1), r).flatten())
# tensor([[1, 5, 3, 2, 0, 4]]) tensor([[4, 0, 3, 2, 5, 1]]) tensor([-1., 10., -1., 30., -1., 50.])
```

1. **ViT-B/16 için tasarruf.** *D* = 768, *M* = 12; çözücü `D_d = 512`, `M_d = 8`; 224 piksel. Bölüm 8'in formülüyle [M]'li ve [M]'siz toplam FLOP'u ve oranı bul. Oran ViT-L'den neden küçük? Kod bölüm 5'teki ölçülen hızlanmayla karşılaştır.

**Cevap:**

Kodlayıcı bloğu *n* = 197: 24·197·589 824 + 4·38 809·768 = 2 788 687 872 + 119 221 248 = 2 907 909 120; 12 blok 34,895 GFLOP. *n* = 50: 24·50·589 824 + 4·2 500·768 = 707 788 800 + 7 680 000 = 715 468 800; 12 blok 8,586 GFLOP. Çözücü 10,551 GFLOP. Yama gömme 2·196·768·768 = 0,231; `W_d`: 2·197·768·512 = 0,155 ya da 2·50·768·512 = 0,039; baş 0,154. [M]'li 0,231 + 34,895 + 0,155 + 10,551 + 0,154 = 45,99; [M]'siz 0,231 + 8,586 + 0,039 + 10,551 + 0,154 = 19,56 GFLOP. Oran 2,35. Kodlayıcı küçüldü, çözücü aynı kaldı: çözücünün payı 10,55/19,56 = %54'e çıktı. Büyük kodlayıcıda MAE'nin kazancı daha büyüktür; makalenin ViT-H'de 3,5-4,1 kat hızlanma bulması bununla uyumludur. Kod bölüm 5 bu yapılandırmada ileri+geri adımda 1,97 kat hızlanma ölçer: FLOP oranından (2,35) küçük. Neden: LayerNorm, softmax, gather ve bellek kopyası gibi işlemler FLOP formülünde yoktur; küçük belirteç sayısında GPU da tam dolmaz.

```
a, _, _ = mae_flop_formulu(196, 0.75, 16, 768, 12, 512, 8, kodlayicida_maske=True)
b, _, _ = mae_flop_formulu(196, 0.75, 16, 768, 12, 512, 8)
print(a / 1e9, b / 1e9, a / b)   # 45.99 19.56 2.35
```

1. **Tüp maskeleme.** `rastgele_maskele`'yi `(B, T·N_xy, D)` video belirteçleri için genişlet: `tup=True` iken gürültü `(B, N_xy)` üretilsin, bütün *T* zaman dilimine aynı maske uygulansın. Belirteç sırası zaman öncelikli olsun: `n = t·N_xy + j`. *T* = 8, `N_xy = 196`, *r* = 0,9 için her örnekte kaç görünür belirteç kalır? Testi yaz: her konumun maskesi bütün zamanlarda aynı mı?

**Cevap:**

```
def tup_maskele(x, oran, T):
    B, N, D = x.shape
    Nxy = N // T
    tut_xy = int(Nxy * (1 - oran))
    gurultu = torch.rand(B, Nxy, device=x.device)
    ids_xy = gurultu.argsort(1)[:, :tut_xy]                        # görünür uzamsal konumlar
    t = torch.arange(T, device=x.device).view(1, T, 1) * Nxy
    ids_keep = (t + ids_xy.unsqueeze(1)).reshape(B, T * tut_xy)     # her zamanda aynı konumlar
    maske_xy = torch.ones(B, Nxy, device=x.device)
    maske_xy.scatter_(1, ids_xy, 0)
    maske = maske_xy.repeat(1, T)                                   # (B, T*Nxy), zaman öncelikli
    x_gor = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
    return x_gor, maske, ids_keep

x = torch.randn(2, 8 * 196, 4)
xg, m, _ = tup_maskele(x, 0.9, 8)
print(xg.shape, bool((m.view(2, 8, 196) == m.view(2, 8, 196)[:, :1]).all()))
# torch.Size([2, 152, 4]) True
```

⌊196·0,1⌋ = 19 uzamsal konum, 19·8 = 152 görünür belirteç (1568'den). Geri sıralama için `ids_restore` gerekmez; çözücüde `scatter` ile maske belirteçlerinin üstüne görünürleri yazmak yeter (ya da `ids_keep`'i tam bir permütasyona tamamlayıp `argsort` al). VideoMAE ayrıca 2 karelik küp gömme kullanır; *T* burada küp sayısıdır (Ders 0035).

**Medium yazısı fikri.** Başlık: "Görüntünün dörtte üçünü silmek: MAE'yi 300 satırda yazıp CIFAR-10'da eğitmek." Üç şekil: (1) Şekil 2 gibi `argsort` hilesinin tek bir 8 yamalık örnekte gösterimi; (2) Bölüm 9'daki komşu olasılığı tablosu ve %15 ile %75'in farkı; (3) Şekil 4'teki yeniden yapılandırmalar ve "renk sızıntısı" uyarısı.

## Konu 3: Öz-damıtma: DINO, DINOv2, DINOv3

### Önce hatırla

Ön koşul: [Ders 0011](0011-kontrastif-ogrenme-simclr.html) (momentum kodlayıcı, negatifler), [Ders 0012](0012-maskeli-otokodlayici-mae.html) (yama düzeyinde maskeleme), [Ders 0008](0008-oz-dikkat-ve-vit.html) (ViT, CLS belirteci), [Aşama 1, Ders 0006](../../asama-1/lessons/0006-bilgi-kurami-entropi-kl.html) (entropi, KL sapması) ve [Aşama 3, Ders 0007](../../asama-3/lessons/0007-softmax-capraz-entropi-gradyani.html) (softmax-çapraz entropi gradyanı). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 3, Ders 0007): *z* logit vektörü, *p* = softmax(*z*), *q* sabit bir hedef dağılımı. *H*(*q*, *p*) = −Σᵢ *q*ᵢ ln *p*ᵢ için ∂*H*/∂*z*ⱼ nedir?

**Soru 2.** Soru 2 (Aşama 1, Ders 0006): `H(q, p) = h(q) + D_KL (q‖ p)` ayrışımını yaz. Hangi terim *p*'ye bağlıdır? `D_KL = 0` ne demektir?

**Soru 3.** Soru 3 ([Ders 0011](0011-kontrastif-ogrenme-simclr.html), Bölüm 9): MoCo'da momentum kodlayıcı neden gradyanla değil, üstel hareketli ortalamayla (EMA) güncellenir? SimCLR'ın DINO'ya göre ek maliyeti nedir?

### Neden gerekli

- **Etiketsiz veriden hazır omurga.** DINOv2 ve DINOv3 dondurulmuş omurga olarak kullanılır: öznitelik çıkar, üstüne doğrusal katman ya da k-NN koy. Bu derste 5000 CIFAR-10 görüntüsüyle ViT-S/14 doğrusal yoklamada 0,963 doğruluk verir (Bölüm 11).
- **Yoğun öznitelikler.** Bölütleme, derinlik, eşleme ve izleme yama öznitelikleri ister. DINO ailesi sınıflandırma için eğitilmedi; yine de yama düzeyi kayıpla (iBOT) ve DINOv3'te Gram anchoring ile yoğun görevlerde önde olacak şekilde ayarlandı. Mozaik bölütleme deneyimizde denetimli ViT-S 0,415 mIoU verirken DINOv2 ViT-S 0,612 verir.
- **Sonraki derslerin temeli.** RF-DETR (Ders 0020) omurgasını DINOv2 ağırlıklarıyla ilklendirir; Depth Anything (Ders 0038) DINOv2 ile eğitilmiş kodlayıcılar kullanır. (Grounding DINO'nun "DINO"su başka bir yöntemdir: DETR'in gürültü giderme çeşidi; öz-damıtmayla ilgisi yok.) Bu omurgaların neden ince ayar istemediğini ve nerede bozulduğunu bu ders açıklar.
- **Çöküş bir mühendislik hatasıdır.** Kayıp 0'a iner, eğitim "başarılı" görünür, öznitelikler sabittir. Kendi öz-denetimli eğitiminde bunu kayıptan değil, *h*(*P*ₜ) ve `D_KL` izinden anlarsın (Bölüm 3, 4).

### Sezgi

İki kişi aynı fotoğrafın farklı parçalarına bakıyor. Öğretmen fotoğrafın büyük, geniş görünümlerini görür. Öğrenci hem geniş görünümleri hem küçük yamaları görür. Öğrenciden istenen: küçük bir yamadan bakıp "öğretmen bu fotoğraf için ne diyecekti?" sorusunu cevaplamak. "Ne diyecekti" dediğimiz şey etiket değil, *K* boyutlu bir olasılık dağılımıdır. Öğretmen etiket bilmez; kendisi de öğrencinin geçmiş hâlidir.

Bu kurgunun bariz bir hilesi var: iki ağ da her girdiye aynı cevabı verirse (ör. her zaman "boyut 7"), uyum mükemmeldir ve kayıp sıfırdır. Kontrastif yöntemler bunu negatif örneklerle yasaklar. DINO negatif kullanmaz. Öğretmenin çıkışına iki müdahale yapar. Birincisi çıkıştan batch ortalamasını çıkarır: hiçbir boyut her girdide üstün olamaz. İkincisi dağılımı sıcaklıkla keskinleştirir: öğretmen "hepsi aynı olasılıkta" diyemez. İki müdahale birbirine ters yönde çeker; denge çöküşü önler.

Bu yöntem eğitim sonunda beklenmedik bir şey verir. Öğrencinin dikkat haritaları nesnelerin biçimini izler (Şekil 4). Etiket yok, bölütleme kaybı yok; yalnız "aynı görüntünün farklı parçaları aynı dağılımı versin" kuralı var. Nesneyi tanımadan o kuralı sağlamak zordur.

DINOv2 üç şey ekler: yama düzeyinde de aynı oyun (iBOT), çıkışları dağıtan bir düzenlileştirici (KoLeo) ve rastgele web yerine otomatik düzenlenmiş veri. DINOv3 ölçeği 7 milyar parametreye çıkarır ve yeni bir sorunla karşılaşır: eğitim uzadıkça sınıflandırma iyileşir, yama öznitelikleri bozulur. Çözüm "öznitelikler değişse de yamalar arası benzerlik yapısı değişmesin" kuralıdır.

### Matematik: adım adım

**Gösterim.** Görüntü *x*. Ağ *g* = *h*∘*f*: *f* omurga (ViT ya da CNN), *h* izdüşüm başı (projection head). Özniteliği *f*'nin çıkışı oluşturur; *h* yalnız eğitimde kullanılır. *K* başın çıkış boyutudur (prototip sayısı). Öğrenci ağırlıkları *θ*ₛ, öğretmen ağırlıkları *θ*ₜ; iki ağın mimarisi aynıdır. *P*ₛ(*x*), *P*ₜ(*x*) ∈ Δᴷ⁻¹ olasılık dağılımları, *τ*ₛ, *τ*ₜ > 0 sıcaklıklar. *c* ∈ ℝᴷ merkez (center). *B* batch boyu. Bir görüntüden *V* görünüm üretilir: iki küresel (global) *x*₁ᵍ, *x*₂ᵍ ve *V* − 2 yerel (local) kırpım. *H*(*a*, *b*) = −Σᵢ *a*ᵢ ln *b*ᵢ çapraz entropi; *h*(*a*) = *H*(*a*, *a*) entropi; `D_KL (a‖b) = Σ_i a_i ln(a_i/b_i)`. Kaynak: DINO §3.1 (Denklem 1-4), §5.3 (Denklem 5); DINOv2 §4; DINOv3 §3.2 ve §4.

#### 1. Öz-damıtma: öğrenci öğretmenin dağılımını taklit eder

Bilgi damıtmada (knowledge distillation) hazır bir öğretmen `g_(θ_t)` vardır; öğrenci onun çıkışını taklit eder (Hinton ve ark.; DINO §2). DINO'da öğretmen önceden verilmez; öğrencinin geçmiş hâlinden kurulur. Bu yüzden "öz-damıtma". Her iki ağ çıkışını softmax ile dağılıma çevirir (DINO Denklem 1):

![Formül: P_s(x)^{(i)} = \frac{\exp\big(g_{\theta_s}(x)^{(i)}/\tau_s\big)}{\sum_{k=1}^{K}\exp\big(g_{\theta_s}(x)^{(k)}/\tau_s\big)}, \qquad P_t \text{ için aynı biçim, } \tau_t.](gorsel/k3-form-01.png)

Sabit bir öğretmen için hedef (DINO Denklem 2):

![Formül: \min_{\theta_s} H\big(P_t(x), P_s(x)\big).](gorsel/k3-form-02.png)

**Gradyan.** `z = g_(θ_s) (x)/τ_s` olsun. *P*ₜ sabittir (durdurulmuş gradyan, *stop-gradient*). `H = −Σ_i P_t^((i)) z_i + ln Σ_k e^(z_k)`, çünkü Σᵢ *P*ₜ⁽ⁱ⁾ = 1. Türev:

![Formül: \frac{\partial H}{\partial z_j} = -P_t^{(j)} + \frac{e^{z_j}}{\sum_k e^{z_k}} = P_s^{(j)} - P_t^{(j)}, \qquad \frac{\partial H}{\partial g_{\theta_s}^{(j)}} = \frac{1}{\tau_s}\big(P_s^{(j)} - P_t^{(j)}\big).](gorsel/k3-form-03.png)

Gradyan öğrencinin dağılımını öğretmeninkine doğru çeker; *P*ₛ = *P*ₜ olunca sıfırdır. Kod bu formülü otomatik türevle karşılaştırır (Bölüm 2: fark 8,3×10⁻¹⁷). Öğretmenin gradyanı yoktur: koddaki `t.detach()`. Öğretmen de gradyan alırsa iki ağ birlikte kayabilir; öğretmeni EMA ile yavaş değiştirmek bunu önler.

#### 2. Çoklu kırpım: yerelden küresele

Bir görüntüden *V* görünüm üretilir. Küresel görünümler görüntünün büyük bölümünü kapsar (DINO: alanın %50'sinden fazlası, 224×224); yerel görünümler küçük bölümü (alanın %50'sinden azı, 96×96). Hepsi öğrenciden geçer; yalnız küresel görünümler öğretmenden geçer. Kayıp (DINO Denklem 3):

![Formül: \mathcal{L}_{\mathrm{DINO}} = \sum_{x \in \{x^g_1, x^g_2\}}\ \sum_{\substack{x' \in \text{tüm görünümler}\\ x' \ne x}} H\big(P_t(x),\, P_s(x')\big).](gorsel/k3-form-04.png)

İç toplamda *x*′ ≠ *x* koşulu şudur: öğretmenin gördüğü küresel görünüm kendisiyle eşleştirilmez. Her küresel görünüm için *V* − 1 çift vardır; toplam 2(*V* − 1) çift. Algoritma 1 ve kod çiftlerin *ortalamasını* alır (1/(2(*V* − 1)) ile); toplamla ortalama yalnız sabit bir çarpan farkıdır, öğrenme oranına karışır. *V* = 2 için Algoritma 1'deki *H*(*t*₁, *s*₂)/2 + *H*(*t*₂, *s*₁)/2 çıkar.

Neden "yerelden küresele"? Öğrenci küçük bir yamadan görüntünün bütününe ait dağılımı tahmin etmek zorundadır; bunun için yamanın hangi nesnenin parçası olduğunu çıkarır. Maliyet: ViT-S/16'da 224×224 görünüm 196 yama, 96×96 görünüm 36 yama verir. DINO Tablo 8 (ViT-S/16, 100 epoch): 2×224² ile %67,8 (15,3 saat); 2×224² + 6×96² ile %73,8 (20,3 saat, bellek 9,3 GB'tan 12,9 GB'a). Alıştırma 3 bu sayılarla yama sayısı ve süre oranını karşılaştırır.

![DINO akışı: bir görüntüden iki küresel ve birkaç yerel kırpım; öğrenci hepsini, öğretmen yalnız küresel kırpımları işler; öğretmen çıkışı merkezlenir ve keskinleştirilir; çapraz entropi yalnız öğrenciye gradyan verir; öğretmen öğrencinin EMA'sıdır](gorsel/k3-sek-01.png)

*Şekil 1. DINO akışı (DINO Şekil 2 ve Denklem 3). Yeşil: öğretmen yolu; mavi: öğrenci yolu. Öğretmen yalnız küresel kırpımları görür; öğrenci hepsini görür. Kayıp *x* ≠ *x*′ çiftlerinin ortalamasıdır: *V* görünümde 2(*V* − 1) çift. Kesikli ok: öğretmen ağırlıkları öğrencinin EMA'sıdır, gradyanla değişmez. Merkez *c* öğretmen çıkışlarının batch ortalamasıyla güncellenir ve öğretmen logit'inden çıkarılır.*

#### 3. EMA öğretmen

Öğretmen öğrencinin üstel hareketli ortalamasıdır (DINO §3.1, "Teacher network"):

![Formül: \theta_t \leftarrow \lambda\,\theta_t + (1-\lambda)\,\theta_s, \qquad \lambda:\ 0{,}996 \to 1 \ (\text{kosinüs çizelgesi}).](gorsel/k3-form-05.png)

Açarsak: sabit *λ* için `θ_t^((n)) = (1 − λ) Σ_(j≥0) λ^jθ_s^((n−j))` (+ başlangıç terimi *λ*ⁿ*θ*ₜ⁽⁰⁾). Ağırlıklar toplamı (1 − *λ*) Σⱼ *λ*ʲ = 1; son ≈ 1/(1 − *λ*) adımın ortalamasıdır: *λ* = 0,996 için yaklaşık 250 adım. Makale bunu Polyak-Ruppert ortalamasına benzetir ve öğretmenin eğitim boyunca öğrenciden iyi çıktığını söyler. Öğretmeni öğrencinin kopyasına eşitlemek (*λ* = 0) yakınsamaz (DINO §5.2). Bu kurgu MoCo'nun momentum kodlayıcısıyla aynı denklemdir ([Ders 0011](0011-kontrastif-ogrenme-simclr.html), Bölüm 9); fark, DINO'da kuyruk ve kontrastif kayıp olmamasıdır.

#### 4. Çöküş, merkezleme ve keskinleştirme

Kayıp `ℒ_(DINO)` basit bir çözüm kabul eder: iki ağ da girdiden bağımsız sabit bir çıkış verir. İki tür sabit çıkış vardır: (a) *tek boyut baskın*: her girdide *P*ₜ bir *k* noktasında tepe yapar (one-hot), (b) *düzgün dağılım*: *P*ₜ = (1/*K*, …, 1/*K*). İkisinde de öğrenci öğretmeni kusursuz taklit eder, `D_KL = 0`.

**Merkezleme.** Öğretmenin logit'ine bir sapma terimi *c* eklenir; *c* öğretmen çıkışlarının batch ortalamasının EMA'sıdır (DINO Denklem 4):

![Formül: P_t(x) = \mathrm{softmax}\!\Big(\frac{g_{\theta_t}(x) - c}{\tau_t}\Big), \qquad c \leftarrow m\,c + (1-m)\,\frac{1}{B}\sum_{i=1}^{B} g_{\theta_t}(x_i).](gorsel/k3-form-06.png)

Kararlı durumda `c ≈ 𝔼_x[g_(θ_t) (x)]`; yani `𝔼_x[g_(θ_t) (x) − c] ≈ 0` boyut boyut. Bir boyut her girdide yüksekse *c* o boyutta yükselir ve fark sıfıra iner: hiçbir boyut sürekli üstün kalamaz. (a) önlenir. Yan etkisi: çıkış girdiden bağımsız sabit olursa `g_(θ_t) (x) − c → 0` ve softmax düzgün olur. Merkezleme (b)'ye iter. Yalnız birinci dereceden batch istatistiğine dayanır (DINO §3.1); küçük batch'te de çalışır (DINO Tablo 9: batch 128 ile k-NN %57,9; 1024 ile %59,9).

**Keskinleştirme.** *τ*ₜ küçük seçilir (DINO: 0,04'ten 0,07'ye, ilk 30 epoch'ta doğrusal ısınma; *τ*ₛ = 0,1). *β* = 1/*τ* ve `p_i = e^(βz_i)/Z` için *h* = −*β* 𝔼[*z*] + ln *Z*. *d* ln *Z*/*dβ* = 𝔼[*z*] ve *d* 𝔼[*z*]/*dβ* = Varₚ(*z*) olduğundan

![Formül: \frac{dh}{d\beta} = -\mathbb{E}[z] - \beta\,\mathrm{Var}_p(z) + \mathbb{E}[z] = -\beta\,\mathrm{Var}_p(z) \le 0.](gorsel/k3-form-07.png)

*τ*ₜ küçüldükçe (*β* büyüdükçe) entropi azalır; dağılım keskinleşir. Keskinleştirme (b)'yi önler, (a)'ya iter. İki işlem ters yöne çeker; birlikte denge sağlar (DINO §3.1, "Avoiding collapse").

**Ölçü: `H = h + D_KL`.** DINO §5.3 çapraz entropiyi ayrıştırır (Denklem 5):

![Formül: H(P_t, P_s) = h(P_t) + D_{\mathrm{KL}}(P_t \,\|\, P_s).](gorsel/k3-form-08.png)

Çöküşte KL sıfıra gider. Entropi ise türe göre farklı değere gider: merkezleme yoksa *h* → 0 (tek boyut), keskinleştirme yoksa *h* → ln *K* (düzgün). Makale Şekil 7 bunu çizer. Bölüm 3 aynı grafiği kendi küçük ağımızda üretir. Kayıp tek başına çöküşü göstermez: iki çöküşte de kayıp *h*'ya eşittir ve ya 0 ya ln *K* olur. İzlenecekler: *h*(*P*ₜ), `D_KL` ve `max_k overline(P_t)^((k))` (batch ortalama dağılımında en büyük boyut payı).

![Çöküşün iki türü ve denge: yalnız keskinleştirme tek boyuta, yalnız merkezleme düzgün dağılıma çöker; ikisi birlikte dengeli bir dağılım verir](gorsel/k3-sek-02.png)

*Şekil 2. Çöküşün iki türü (DINO §5.3, Şekil 7). Barlar *P*ₜ'nin boyutlara dağılımı (şematik). Alttaki sayılar bu dersin kodunun gerçek ölçümüdür: *h*(*P*ₜ) entropi, KL `D_KL (P_t‖P_s)`, "en büyük pay" batch ortalama dağılımında en büyük boyutun payı. İki çöküşte de KL sıfırdır ve kayıp *h*'ya eşittir (0 ya da ln *K*); kayıp tek başına çöküşü göstermez.*

#### 5. İzdüşüm başı ve öğrenme kuralı

DINO başı: 3 katmanlı MLP (gizli boyut 2048), ardından ℓ₂ normalizasyon ve ağırlığı normalize edilmiş doğrusal katman (*K* çıkış) (DINO §3.1, "Network architecture"). ViT için BN yoktur; sistem BN'siz kalır. Kodumuz aynı yapıyı küçük boyutla kurar (64 darboğaz, *K* = 1024); orada girdi ve son katman ağırlığı ℓ₂ normalize edildiği için her logit bir kosinüstür, [−1, 1] aralığındadır ve *τ* küçük seçilmek zorundadır (0,04-0,1). Bu normalizasyonun ayrıntısı makalede değil, bu dersin kodundadır. Eniyileyici AdamW, öğrenme oranı 0,0005·*B*/256, 10 epoch doğrusal ısınma ve kosinüs sönümü; ağırlık sönümü 0,04'ten 0,4'e kosinüs (DINO §3.2).

#### 6. DINOv2: DINO + iBOT + Sinkhorn-Knopp + KoLeo

DINOv2 (§4) "DINO ve iBOT kayıplarını SwAV'ın merkezlemesiyle birleştirir; öznitelikleri yaymak için düzenlileştirici ve kısa bir yüksek çözünürlük aşaması ekler". Kayıp bileşenleri:

- **Görüntü düzeyi `ℒ_(DINO)`**: öğrenci ve öğretmen CLS belirteçlerinin DINO başı çıkışları arasında çapraz entropi (yukarıdaki kayıp).
- **Yama düzeyi `ℒ_(iBOT)`**: öğrenciye girmeden önce bazı yamalar maskelenir; öğretmen maskesiz görüntüyü görür. Öğrencinin *maskeli* yama belirteçleri iBOT başından geçer; hedef, öğretmenin aynı konumdaki (görünür) yama belirteçlerinin dağılımıdır:

![Formül: \mathcal{L}_{\mathrm{iBOT}} = -\sum_{i \in \mathcal{M}} P_{t,i}\,\ln P_{s,i},](gorsel/k3-form-09.png)

`M` maskeli yama indeksleri. Bu, Ders 0012'deki MAE'nin piksel yerine öğretmen dağılımını tahmin eden biçimidir.

- **Başların ayrılması.** DINO ve iBOT kendi MLP başını kullanır. iBOT makalesi paylaşımın daha iyi olduğunu göstermişti; DINOv2 ölçekte tersini gözler ve başları ayırır (§4, "Untying head weights").
- **Sinkhorn-Knopp merkezleme.** Öğretmenin softmax+merkezleme adımı yerine SwAV'ın Sinkhorn-Knopp (SK) batch normalizasyonu konur; 3 yineleme. Öğrenci için softmax kalır.
- **KoLeo düzenlileştiricisi** ağırlık 0,1 ile (Ek B.1: ilk küresel kırpımın CLS belirteçleri, GPU içindeki örnekler arasında).

Toplam kayıp: `ℒ = ℒ_(DINO) + ℒ_(iBOT) + 0,1 ℒ_(koleo)` (DINOv3 Denklem 1 aynı biçimdedir).

**Sinkhorn-Knopp.** *B* örnek, *K* prototip. Öğretmen skorlarından `Q_kb = exp(s_bk/τ)` (*K*×*B*) kurulur. Amaç, satır ve sütun toplamları belirli bir matris bulmaktır: her prototip toplamda 1/*K* pay alır, her örnek toplamda 1/*B* pay alır. Algoritma, matrisi sırayla normalleştirir:

![Formül: Q \leftarrow Q / \textstyle\sum_{kb} Q_{kb};\quad \text{tekrarla: } Q_{kb} \leftarrow \dfrac{Q_{kb}}{K\sum_{b'} Q_{kb'}},\quad Q_{kb} \leftarrow \dfrac{Q_{kb}}{B\sum_{k'} Q_{k'b}}.](gorsel/k3-form-10.png)

Sonunda `P_t (x_b) = B·Q_(·b)` olur (sütun toplamı 1). Son adım sütun normalleştirmesi olduğu için her örneğin dağılımı kesin bir olasılıktır; prototip payları yinelemeyle eşitlenir. Softmax'ta böyle bir garanti yoktur: bir prototip bütün örneklerde baskınsa (a) türü çöküş vardır. SK bunu *batch genelinde eşit kullanım* kuralıyla önler; merkezleme ise bunu EMA ile gevşek önler. SK sert bir kuraldır ve batch'e bağımlıdır; DINOv2 Tablo 1'de batch 3k ile çalışır. DINOv3 de iki kayıpta SK kullanır (DINOv3 §3.2). Elle örnek 2 ve kod bölüm 1-2 SK'yı doğrular.

**KoLeo.** Kozachenko-Leonenko diferansiyel entropi tahmincisinden türetilir; batch içinde noktaları düzgün yaymayı amaçlar. *n* vektör *x*₁, …, *x*ₙ önce ℓ₂ normalize edilir, sonra

![Formül: \mathcal{L}_{\mathrm{koleo}} = -\frac{1}{n}\sum_{i=1}^{n}\ln d_{n,i}, \qquad d_{n,i} = \min_{j \ne i}\|x_i - x_j\|.](gorsel/k3-form-11.png)

Gradyan: `∇_(x_i) (−ln ‖x_i − x_j‖) = −(x_i − x_j)/‖x_i − x_j‖^2`. Gradyanın negatifi +(*x*ᵢ − *x*ⱼ)/*d*² yönündedir: *x*ᵢ en yakın komşusundan *uzaklaşır*. Yakın komşusu olan nokta daha çok itilir (1/*d*²). Kayıp yalnız en yakın komşuya bakar; bu, kümelenmeyi ucuzca cezalandırır. DINOv2 Tablo 3a: KoLeo ile örnek getirme (Oxford-M mAP) 55,6'dan 63,9'a çıkar; ImageNet doğrusal yoklama ve segmentasyon bozulmaz (85,3 → 85,8; ADE20k 47,2 → 47,1). Tablo 1: KoLeo, k-NN'i 76,6'dan 78,9'a çıkarır.

#### 7. DINOv2: veri düzenleme, ölçek ve damıtma

**Veri düzenleme hattı (§3).** Etiket, metin ya da meta veri kullanılmaz; yalnız görüntü benzerliği.

![Türetme kartı: 7. DINOv2: veri düzenleme, ölçek ve damıtma](gorsel/k3-tur-01.png)

*Türetme kartı: DINOv2: veri düzenleme, ölçek ve damıtma (adımlar numaralı).*

Ablasyon: ViT-g büyüdükçe LVD-142M, ImageNet-22k'dan daha yararlı hâle gelir; düzenlenmemiş rastgele 142 milyon görüntüyle LVD-142M karşılaştırılır (DINOv2 §6.2). Ana model ViT-g/14: 1,1 milyar parametre, boyut 1536, 24 baş (baş başına 64). Küçük modeller sıfırdan eğitilmez; ViT-g'den damıtılır: dondurulmuş büyük model öğretmen, öğrencinin EMA'sı son model, maskeleme ve stokastik derinlik kapalı, iBOT iki küresel kırpıma uygulanır. Damıtılmış ViT-L/14, sıfırdan eğitilene üstün gelir (§5, §6.5). Eğitimin sonunda kısa bir evre 518×518 çözünürlükle çalışır (§4).

**Tablo 1 (ViT-L, ImageNet-22k, k-NN) — ilgili adımlar.** iBOT 72,9; kendi yeniden üretimleri 74,5; +KoLeo 78,9; +Sinkhorn-Knopp 81,7 (değişim yok: =); başları ayır = DINOv2 82,0. Makale, k-NN için eniyilediklerini ve SK'nın tek başına doğruluk artışı vermediğini yazar; SK'yı DINOv2 ve DINOv3 yine de seçer (DINOv2 §4: Ruan ve ark. 2023 önerisi).

**MIM terimi (Tablo 3b).** iBOT yama kaybı kaldırılırsa ADE20k bölütleme 47,1'den 44,2'ye düşer (~3 mIoU); ImageNet doğrusal yoklama 85,8'den 85,3'e. Yama kaybı yoğun görevler içindir.

**Kayıt belirteçleri (register tokens).** Büyük ViT'lerde bazı yama çıkışları aşırı yüksek norm alır ve dikkat haritasında tek başına parlar; bunlar Darcet ve ark.'nın (2024) tanımladığı aykırı değerlerdir (DINOv3 §4.1'de anılır). Çözüm: diziye *R* fazladan öğrenilen belirteç ekle (*kayıt*), çıkışta at. DINOv3 Tablo 2'ye göre ViT-g ve ViT-7B 4 kayıt kullanır; kayıtlarla "yama normları eğitim boyunca kararlı kalır" (§4.1). Kod, `timm`'in 4 kayıtlı DINOv2 ViT-S/14 sürümünü (`reg4`) kullanır; `num_prefix_tokens` CLS'yi ve kayıtları (5 belirteç) yamalardan ayırır. Son LayerNorm'dan önceki yama normlarını Bölüm 5'te ölçeriz.

#### 8. DINOv3: ölçek, yoğun öznitelik bozulması, Gram anchoring

**Ölçek.** Öğretmen ViT-7B: 6,7 milyar parametre, 40 blok, boyut 4096, yama 16, RoPE konum kodlaması (RoPE-box jittering: koordinat kutusu [−1, 1] rastgele [−*s*, *s*], *s* ∈ [0,5; 2]), 4 kayıt, SwiGLU (Tablo 2). Veri LVD-1689M: yaklaşık 17 milyar Instagram görüntüsünden hiyerarşik k-means (5 düzey: 200M, 8M, 800k, 100k, 25k küme) ile dengeli örneklenmiş 1689 milyon görüntü; buna DINOv2'ye benzer bir getirme tabanlı küme ve ImageNet-1k/22k ile Mapillary eklenir (§3.1). Eğitim: batch 4096 (256 GPU), görüntü başına 2 küresel (256) + 8 yerel (112) kırpım; öğrenme oranı, ağırlık sönümü ve EMA momentumu *sabit* (çizelgesiz; yalnız öğrenme oranı ve öğretmen sıcaklığı için doğrusal ısınma var), böylece iyileşme sürdükçe eğitim uzatılabilir (§3.2).

**Sorun: uzun eğitimde yoğun bozulma (§4.1).** Küresel metrikler (ImageNet CLS doğrusal yoklama) eğitim boyunca iyileşir. Bölütleme (Pascal VOC, doğrusal yama yoklaması) yaklaşık 200 bin yinelemeden sonra düşer; ViT-7B'de erken değerlerinin altına iner. Nedeni yama düzeyi tutarsızlıktır: referans yamanın benzerlik haritası 200k'de pürüzsüz ve yerel, 600k'dan sonra alakasız yamalar da yüksek benzerlik alır (DINOv3 Şekil 6). Aykırı yüksek norm yamalar değildir (kayıtlar bunu çözmüştür); değişen şey CLS belirteciyle yama çıkışları arasındaki kosinüstür: eğitimle artar, yani yamalar yereli bırakıp küresel bilgiyi taşımaya başlar (Şekil 5a).

**Gram anchoring (§4.2).** Bir görüntü *P* yama içerir, ağ *d* boyutta çalışır. `X_S` (*P*×*d*) öğrencinin, `X_G` (*P*×*d*) *Gram öğretmeninin* ℓ₂ normalize yama öznitelikleridir. Gram öğretmeni, yoğun özellikleri hâlâ iyi olan erken bir EMA öğretmen yinelemesidir. Gram matrisi *XX*ᵀ ∈ ℝᴾˣᴾ, yamalar arası bütün kosinüs benzerliklerini toplar. Kayıp (DINOv3 Denklem 2):

![Formül: \mathcal{L}_{\mathrm{Gram}} = \big\| X_S X_S^\top - X_G X_G^\top \big\|_F^2 .](gorsel/k3-form-12.png)

**Döndürmeye değişmezlik.** *Q* ∈ ℝᵈˣᵈ dikgen (*QQ*ᵀ = *I*) ise `(X_S Q)(X_S Q)^T = X_S QQ^T X_S^T = X_S X_S^T`. Yani `ℒ_(Gram)` özniteliğin kendisini değil, yamalar arası benzerlik *yapısını* sabitler. Öznitelikler dönebilir, kayabilir, yeni bilgi öğrenebilir; yamaların birbirine göre konumu aynı kalmalıdır. Makale bunu şöyle söyler: "yerel öznitelikler, benzerlik yapısı aynı kaldıkça serbesttir." Kod bölüm 2: `‖XQ − X‖_F = 395` iken `ℒ_(Gram) (XQ, X) = 4,8×10^(−28)`.

![Gram anchoring: erken bir Gram öğretmeni iki kat çözünürlükte öznitelik üretir, harita küçültülür, yama benzerlik matrisi hesaplanır; öğrencinin yama benzerlik matrisi bu matrise Frobenius normuyla yaklaştırılır](gorsel/k3-sek-03.png)

*Şekil 3. Gram anchoring (DINOv3 §4.2-4.3, Denklem 2). Gram öğretmeni erken bir EMA öğretmen yinelemesidir; yüksek çözünürlük ve küçültmeyle yamalar arası benzerlik matrisi daha pürüzsüz olur. Öğrenci, öznitelikleri değil, *P*×*P* benzerlik matrisini bu hedefe yaklaştırır. Kayıp yalnız küresel kırpımlarda hesaplanır.*

Ayrıntılar: kayıp yalnız küresel kırpımlarda hesaplanır; verimlilik için 1 milyon yinelemeden sonra başlar (yine de "bozulmuş yerel öznitelikleri onarır"); Gram öğretmeni her 10 bin yinelemede ana EMA öğretmenle eşitlenir. Bu ikinci evre *iyileştirme adımıdır* (refinement):

![Formül: \mathcal{L}_{\mathrm{Ref}} = w_D\,\mathcal{L}_{\mathrm{DINO}} + \mathcal{L}_{\mathrm{iBOT}} + w_{DK}\,\mathcal{L}_{\mathrm{koleo}} + w_{\mathrm{Gram}}\,\mathcal{L}_{\mathrm{Gram}}](gorsel/k3-form-13.png)

(DINOv3 Denklem 3; `w_D, w_DK, w_(Gram)` ağırlıklarının değerleri için makalenin ekine ve kod yayınına bak; bu derste verilmedi.) Etki: Gram kaybı iBOT kaybını daha hızlı düşürür; DINO kaybını belirgin etkilemez. İlk 10 bin yinelemede yoğun görevlerde belirgin kazanç gelir (Şekil 8).

**Yüksek çözünürlüklü Gram (§4.3).** `X_G`'yi daha iyi yapmak için Gram öğretmenine *iki kat çözünürlükte* görüntü verilir; çıkan öznitelik haritası bikübik ara değerlemeyle 2 kat küçültülür. Yüksek çözünürlük ince ayrıntı, küçültme ise aykırı yamaları yumuşatma etkisi verir. Bu `X_G` ile eğitilen amaç `ℒ_(HRef)`'dir; ADE20k'ta ek +2 mIoU getirir. Çok geç bir Gram öğretmeni (1M yineleme) zararlıdır: onun yama tutarlılığı zaten bozuktur. 100k ya da 200k seçmek fark etmez.

**Yüksek çözünürlük uyarlaması (§5.1).** Küresel kırpım boyutları {512, 768}, yerel {112, 168, 224, 336}; 10 bin ek yineleme; Gram anchoring açık, Gram öğretmeni 7B. Gram olmadan yoğun görev başarımı belirgin düşer. Uyarlanmış model eğitim çözünürlüğünün (768) ötesinde, 4k üstünde bile kararlı öznitelik haritası verir.

**Küçük modellere damıtma (§5.2).** 7B model, EMA yerine doğrudan sabit öğretmen olarak ViT-S (21M), ViT-S+ (29M, özel), ViT-B (86M), ViT-L (0,3B), ViT-H+ (0,8B, özel) öğrencilerine damıtılır. Aynı eğitim hedefi kullanılır; Gram anchoring uygulanmaz, çünkü öğrencilerde yama tutarlılığı sorunu gözlenmez. Çoklu öğrenci damıtma: öğretmen çıkarımı bütün GPU'lar arasında bir kez hesaplanıp (all-gather) birçok öğrenci grubuyla paylaşılır; öğrenci eklemek öğretmen maliyetini artırmaz (§5.2, Şekil 12). Bölüm 5'teki DINOv3 ViT-S/16 bu damıtılmış ViT-S'dir (timm kartı: `lvd1689m`).

#### 9. Üç yöntem yan yana

![Tablo](gorsel/k3-tab-01.png)

#### 10. Yoğun öznitelik kalitesini ölçmek

Sınıflandırma doğruluğu yoğun kaliteyi söylemez (DINOv3 Şekil 5: iki ölçü zıt yönde gidebilir). Dört ölçü:

1. **Doğrusal bölütleme yoklaması.** Omurga dondurulur; yama belirteçlerine tek bir doğrusal katman uygulanıp sınıf logit haritası üretilir, tam çözünürlüğe büyütülür (DINOv2 Ek, "Dense Recognition Tasks": yama 16'da 32×32 harita, 512×512'ye büyütme). Kodda bunun küçültülmüş hâli: 2×2 CIFAR mozaiği, yama başına doğrusal sınıflandırıcı, mIoU.
2. **Yama benzerlik haritası.** Bir referans yama *r* için cos(*y*ᵣ, *y*ⱼ), *j* = 1..*P*. Pürüzsüz, nesneye hizalı harita iyi; gürültülü ya da alakasız yamaları parlatan harita kötü (DINOv3 Şekil 6, 9).
3. **CLS-yama kosinüsü.** `overline(cos)(CLS, y_j)` ortalaması. DINOv3 §4.1'e göre bu değer arttıkça yoğun başarım düşer.
4. **Komşu fazlası (bu dersin ölçüsü).** Izgaradaki 4-komşu yama çiftlerinin ortalama kosinüsü eksi bütün çiftlerin ortalama kosinüsü: `Δ = overline(cos)_(komşu) − overline(cos)_(tümü)`. Yerellik yüksekse Δ büyüktür. Makalede yoktur; kendi tanımımızdır ve yalnız göreli karşılaştırma içindir.

**PCA renklendirme (DINOv2 Ek, "PCA of patch features").** Yama öznitelikleri merkezlenir, SVD ile ilk bileşen bulunur; ilk bileşen puanı pozitif olan yamalar ön plan sayılır (işaret belirsizdir; kodda kenarın çoğunluğu arka plan kabul edilir). Ön plandaki yamalara ikinci bir PCA uygulanıp ilk üç bileşen RGB'ye eşlenir. Makale bunu, eğitimde nesne parçası etiketi olmamasına rağmen parçaların kategoriler arasında eşleştiğini göstermek için kullanır.

#### 11. Dondurulmuş omurga ya da ince ayar

Kural bu dersin ve kaynakların kanıtlarıyla kurulur (ders içi öneri, makale hükmü değil):

- **Dondur** (öznitelik + doğrusal ya da k-NN): sınıflandırma, örnek getirme, az etiketli bölütleme. Kanıt: DINOv2'de ImageNet ince ayarı doğrusal yoklamaya göre yalnız mütevazı kazanç verir ("öznitelikler kutudan çıktığı gibi iyi"; Tablo 5). Bu derste dondurulmuş DINOv2 ViT-S 5000 CIFAR-10 örneğiyle 0,963 verir.
- **Dondur + güçlü başlık**: DINOv2 §7 omurgayı dondurup ViT-Adapter ve Mask2Former başlığını eğitir (ağırlıkların %66'sı dondurulu) ve en iyi sonuçlara yaklaşır. Veri azsa ilk deneme budur.
- **İnce ayar**: alan kayması büyükse (ör. tıbbi, uydu, bu dersin ölçeğinden çok farklı çözünürlük), ya da başlığın ihtiyaç duyduğu yoğun hassasiyeti dondurulmuş özniteliklerin vermediği ölçülmüşse. Önce dondurulmuş sonucu ölç; ince ayarın kazancını onunla karşılaştır. MAE (Ders 0012) bunun tersidir: doğrusal yoklamada zayıf, ince ayarda güçlü.

### Elle örnek

Dört örnek. Her ara sayı yazıldı; sayıların hepsi kodun Bölüm 1 çıktısıyla (float64) aynıdır.

#### Örnek 1: *K* = 3 için DINO kaybı, gradyan, sıcaklık ve merkez güncellemesi

Öğretmen çıkışı *g*ₜ = (1; 0,5; 0), merkez *c* = (0,5; 0; 0), *τ*ₜ = 0,25. Öğrenci çıkışı *g*ₛ = (0,5; 0; 0,5), *τ*ₛ = 0,5.

1. **Merkezle ve keskinleştir.** *g*ₜ − *c* = (0,5; 0,5; 0). *τ*ₜ'ye böl: *z* = (2; 2; 0). *e*ᶻ = (7,3891; 7,3891; 1), toplam 15,7781. *P*ₜ = (0,4683; 0,4683; 0,0634).
2. **Öğrenci dağılımı.** *g*ₛ/*τ*ₛ = (1; 0; 1). `e^((·)) = (2,7183; 1; 2,7183)`, toplam 6,4366. *P*ₛ = (0,4223; 0,1554; 0,4223). ln *P*ₛ = (−0,8620; −1,8620; −0,8620).
3. **Çapraz entropi.** *H* = 0,4683·0,8620 + 0,4683·1,8620 + 0,0634·0,8620 = 0,4037 + 0,8720 + 0,0547 = 1,3304. Kod: 1,3303 (yuvarlama).
4. **Ayrışım.** *h*(*P*ₜ) = 2·0,4683·0,7587 + 0,0634·2,7585 = 0,8854 (ln 0,4683 = −0,7587, ln 0,0634 = −2,7585). `D_KL = H − h = 0,4449`. Kod: `h + D_KL = 1,3303`.
5. **Gradyan.** (*P*ₛ − *P*ₜ)/*τ*ₛ = ((0,4223 − 0,4683)/0,5; (0,1554 − 0,4683)/0,5; (0,4223 − 0,0634)/0,5) = (−0,0920; −0,6259; 0,7179). Toplamı 0'dır (softmax girdiye sabit eklenmesine duyarsız). Otomatik türev aynı sayıları verir. Gradyan inişi *g*ₛ'nin 2. boyutunu artırır (öğretmen orada 0,4683 veriyor, öğrenci 0,1554), 3. boyutunu azaltır.
6. **Sıcaklık ve merkezleme.** Aynı *g*ₜ ve *c* ile *τ*ₜ'yi değiştir:

![Tablo](gorsel/k3-tab-02.png)

*τ*ₜ küçüldükçe entropi azalır (Bölüm 4'ün *dh*/*dβ* ≤ 0 sonucu). Merkezsiz durumda boyut 1 (*g*ₜ⁽¹⁾ = 1) baskındır (0,8668); merkezleme boyut 1'in üstünlüğünü azaltır. En büyük entropi ln 3 = 1,0986 düzgün dağılımdır.

1. **Merkez güncellemesi.** Batch'te iki örnek var; öğretmen çıkışları (1; 0,5; 0) ve (0; 1,5; 0,5). Ortalama (0,5; 1; 0,25). *m* = 0,9: `c_(yeni) = 0,9 (0,5; 0; 0) + 0,1 (0,5; 1; 0,25) = (0,5; 0,1; 0,025)`.

#### Örnek 2: Sinkhorn-Knopp, 3 örnek ve 2 prototip

exp(skor/*τ*) matrisi (satır: örnek, sütun: prototip) `M = [4 1; 3 1; 1 2]` olsun. Düz softmax: her satırı kendi toplamına böl: (0,8; 0,2), (0,75; 0,25), (0,3333; 0,6667). Prototip payları (sütun ortalamaları): (0,6278; 0,3722). Prototip 1 baskındır.

1. *Q* = *M*ᵀ/12 (*K*×*B*, toplam 12): `Q = 1/12[4 3 1; 1 1 2]`. Satır toplamları 8/12 ve 4/12.
2. **Yineleme 1, satır adımı.** Her satırı kendi toplamına böl, *K* = 2'ye böl: satır 1 (4, 3, 1)/8/2 = (0,25; 0,1875; 0,0625); satır 2 (1, 1, 2)/4/2 = (0,125; 0,125; 0,25).
3. **Sütun adımı.** Sütun toplamları (0,375; 0,3125; 0,3125). Her sütunu kendi toplamına böl (ve *B* = 3'e böl, sonra ×*B*): örnek 1 (0,25; 0,125)/0,375 = (0,6667; 0,3333); örnek 2 (0,1875; 0,125)/0,3125 = (0,6; 0,4); örnek 3 (0,0625; 0,25)/0,3125 = (0,2; 0,8). Prototip payları (0,6667 + 0,6 + 0,2)/3 = 0,4889 ve 0,5111.
4. **Yineleme 2 ve 3** (kod):

![Tablo](gorsel/k3-tab-03.png)

Her satır toplamı 1'dir; prototip payları 0,5'e yaklaşır. SK, örneklerin sıralamasını korur (örnek 3 hep 2. prototipi tercih eder) ama kullanım dengesini zorlar.

#### Örnek 3: KoLeo, birim çember üzerinde 3 nokta

İki yerleşim: açılar 0°, 90°, 180° ve 0°, 45°, 180°. Birim çemberde Δ*θ* açısı için kiriş uzunluğu 2 sin(Δ*θ*/2).

![Türetme kartı: Örnek 3: KoLeo, birim çember üzerinde 3 nokta](gorsel/k3-tur-02.png)

*Türetme kartı: Örnek 3: KoLeo, birim çember üzerinde 3 nokta (adımlar numaralı).*

#### Örnek 4: Gram kaybı, 2 yama ve 2 boyut

Öğrenci `X_S = [1 0; 0,6 0,8]` (satırlar birim norm), Gram öğretmeni `X_G = [1 0; 0 1]`.

![Türetme kartı: Örnek 4: Gram kaybı, 2 yama ve 2 boyut](gorsel/k3-tur-03.png)

*Türetme kartı: Örnek 4: Gram kaybı, 2 yama ve 2 boyut (adımlar numaralı).*

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0013_dino_oz_damitma.py`. Çalıştırma (GPU kilidi ve bellek kapısıyla): `asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe asama-5\kod\0013_dino_oz_damitma.py`. Ortam: Python 3.12, PyTorch 2.15.0+cu132, torchvision 0.29.2, timm 1.0.31, `transformers`, OpenCV, NumPy, Matplotlib; GPU RTX 5070 Ti. Tohum sabit; üç ayrı çalıştırma aynı sayıları verdi. Tepe GPU belleği 3,40 GiB. Veri: CIFAR-10 (`asama-5/veri`, torchvision) ve `asama-4/veri/opencv/` görüntüleri (`fruits`, `messi5`, `baboon`, `building`).

**Ağırlıklar.** Hepsi `timm`'in Hugging Face üzerindeki yeniden paketlemeleridir. DINOv2 için resmî `facebook/dinov2-small` ile eşdeğerlik Bölüm 5'in ilk adımında sınanır.

- `vit_small_patch16_224.dino`: DINO ViT-S/16 (ImageNet-1k, etiketsiz).
- `vit_small_patch14_dinov2.lvd142m` ve `vit_small_patch14_reg4_dinov2.lvd142m`: DINOv2 ViT-S/14, 4 kayıtsız ve 4 kayıtlı. DINOv2 kodu ve ağırlıkları Apache 2.0 (DINOv2 §5, dipnot 1).
- `vit_small_patch16_dinov3.lvd1689m`: DINOv3 ViT-S/16, 7B öğretmenden damıtılmış. DINOv3 ağırlıkları Meta'nın DINOv3 lisansıyla dağıtılır; Hugging Face'te erişim onayı istenebilir. Bu makinede `timm` deposundan onaysız indi ve çalıştı. Kullanım koşulları için model kartını oku.
- `vit_small_patch16_224.augreg_in21k_ft_in1k`: karşılaştırma için denetimli ViT-S/16.

**Fonksiyonlar ve sınıflar.**

- `DINOKaybi`: Bölüm 2'nin Denklem 3 ve 4'ü. Öğrenci çıkışı (*V*·*B*, *K*), öğretmen (2*B*, *K*); `t.detach()` durdurulmuş gradyan, `j == i` atlanır, merkez `register_buffer`, sıcaklık `tau_t` her adımda dışarıdan gelir. `merkez=False` merkezlemeyi kapatır.
- `ibot_kaybi`: Bölüm 6. Yalnız maskeli yamalarda çapraz entropi, maskeli yama sayısına bölünür (Ders 0012 Hata 3'teki kural).
- `sinkhorn_knopp`: Bölüm 6. *Q* (*K*×*B*), satır adımı 1/*K*, sütun adımı 1/*B*; sonuç ×*B*.
- `koleo`: ℓ₂ normalize, `cdist`, köşegen +∞, −ln min ortalaması. `gram_kaybi`: Frobenius norm karesi (`sum`), satırlar ℓ₂ normalize.
- `kirp`: GPU'da örnek başına rastgele boyutlu kırpma (`roi_align` ile, Ders 0015'te açıklanacak), yatay çevirme, parlaklık-karşıtlık-doygunluk, %20 gri. `Omurga` (GroupNorm'lu küçük CNN: batch'e bağlı normalizasyon yok, çöküşü yalnız merkezleme ve keskinleştirme önler), `Bas` (3 katmanlı MLP, 64 darboğaz, ℓ₂, ağırlığı normalize doğrusal katman, *K* = 1024), `DinoAg`.
- `dino_egit`: AdamW (lr 10⁻³, ısınma %10, kosinüs), *λ* kosinüsle 0,99 → 1 (kısa eğitim için DINO'nun 0,996'sı yerine), *τ*ₛ = 0,1, *τ*ₜ: 0,04 → 0,07 (ilk %30'da doğrusal), 2 küresel 32×32 (alan 0,4-1) + 4 yerel 16×16 (alan 0,1-0,4) kırpım, bf16 otomatik karışık duyarlık. Her epoch *h*(*P*ₜ), `D_KL` ve `max_k overline(P_t)^((k))` kaydedilir.
- `knn` (DINO'nun ağırlıklı k-NN'i: *k* = 20, *T* = 0,07), `kutle_maskesi` (dikkat kütlesinin %60'ını tutan en küçük yama kümesi; DINO Şekil 4), `ozellik_vit` (CLS ve yamalar; kayıt belirteçleri atılır), `komsu_fazlasi`, `dogrusal_yoklama`, `miou`.

**Bölümler ve eşikler.**

1. Elle örnekler: Örnek 1-4'ün sayıları.
2. DINO kaybı: vektörel ve üç iç içe döngülü tanım farkı < 10⁻¹²; analitik gradyan ile otomatik türev farkı < 10⁻¹²; öğretmen gradyanı `None`; merkez güncellemesi farkı < 10⁻¹²; iBOT vektörel ile döngülü aynı; SK 3 yinelemede prototip payı ×*K* aralığı softmax'tan dar; Gram döndürmeye değişmez (< 10⁻²⁰); KoLeo adımı en yakın çiftin uzaklığını artırır.
3. CIFAR-10'da DINO eğitimi (10 000 görüntü, 30 epoch, üç varyant): çöküş türlerinin izi.
4. Dikkat haritaları: DINO ve denetimli ViT-S/16, 448×448, son blok CLS satırı.
5. Dondurulmuş öznitelikler: timm ile HF eşdeğerliği, yama benzerlik haritası, PCA, CLS-yama kosinüsü, yama normu (kayıt etkisi), yüksek çözünürlüklü Gram.
6. Doğrusal yoklama: 5000 CIFAR-10 eğitim, 2000 test; mozaik bölütleme (2×2 CIFAR, 224×224).

```
"""Ders 0013 — Öz-damıtma: DINO, DINOv2, DINOv3.

Bölümler:
  1. Elle örnekler: DINO kaybı (K=3), merkez güncellemesi, H = h + KL,
     Sinkhorn-Knopp (3 örnek, 2 prototip), KoLeo (3 nokta), Gram kaybı (2 yama)
  2. DINO kaybı sıfırdan (çoklu kırpım, merkezleme, sıcaklık): döngülü tanımla
     karşılaştırma, analitik gradyan, durdurulmuş gradyan; iBOT kaybı,
     Sinkhorn-Knopp ve Gram kaybının döndürmeye değişmezliği
  3. CIFAR-10'da kısa DINO eğitimi: merkezleme ve keskinleştirmenin çöküşe etkisi
  4. DINO ViT-S/16 ve denetimli ViT-S/16: son katman CLS dikkat haritaları
  5. DINOv2 ve DINOv3 dondurulmuş yama öznitelikleri: benzerlik haritası,
     PCA renklendirme, CLS-yama kosinüsü, yüksek çözünürlüklü Gram
  6. Doğrusal yoklama: CIFAR-10 sınıflandırma (CLS) ve mozaik bölütleme (yama)
GPU, gpu_calistir.py ile çalıştırılır. Tohum sabit. Ağırlıklar asama-5/agirlik altına iner.
"""
import copy
import sys
import math
import os
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
KOK = Path(__file__).resolve().parents[2]                 # ml-yol-haritasi
os.environ.setdefault("TORCH_HOME", str(KOK / "asama-5/agirlik/torch"))
os.environ.setdefault("HF_HOME", str(KOK / "asama-5/agirlik/hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cv2
import matplotlib
matplotlib.use("Agg")                                     # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.ops import roi_align

t_bas = time.time()
CIKTI = KOK / "asama-5/kod/cikti"
CIKTI.mkdir(exist_ok=True)
GORUNTU = KOK / "asama-4/veri/opencv"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def tohum(s=0):
    torch.manual_seed(s)
    np.random.seed(s)


def baslik(s):
    print(f"\n=== {s} ===")


def v(t, n=4):                                            # tensörü kısa yaz
    return "(" + ", ".join(f"{x:.{n}f}" for x in t.flatten().tolist()) + ")"


print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, timm {timm.__version__}, "
      f"GPU: {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'yok'}")
tohum(0)

# ---------------------------------------------------------------------------
# Ortak kayıp fonksiyonları (Bölüm 2'de denetlenir, Bölüm 3'te kullanılır)
# ---------------------------------------------------------------------------


class DINOKaybi(nn.Module):
    """DINO denklem (3): öğretmen yalnız küresel kırpımları, öğrenci hepsini görür."""

    def __init__(self, K, tau_s=0.1, m=0.9, merkez=True):
        super().__init__()
        self.tau_s, self.m, self.merkez = tau_s, m, merkez
        self.register_buffer("c", torch.zeros(1, K))      # merkez c (denklem 4)

    def forward(self, s_cikti, t_cikti, tau_t, n_kuresel=2):
        # s_cikti: (V*B, K) öğrenci çıkışı; önce 2 küresel, sonra yerel kırpımlar
        # t_cikti: (2*B, K) öğretmen çıkışı; yalnız küresel kırpımlar
        B = t_cikti.shape[0] // n_kuresel
        V = s_cikti.shape[0] // B
        s_log = F.log_softmax(s_cikti / self.tau_s, dim=-1).chunk(V)
        t = t_cikti.detach()                              # durdurulmuş gradyan
        Pt = F.softmax((t - self.c) / tau_t, dim=-1).chunk(n_kuresel)  # merkezle + keskinleştir
        toplam, n = 0.0, 0
        for i, pt in enumerate(Pt):
            for j, ls in enumerate(s_log):
                if j == i:                                # aynı görünüm çifti atlanır (x' != x)
                    continue
                toplam = toplam + (-(pt * ls).sum(-1)).mean()
                n += 1
        if self.merkez:
            self.merkezi_guncelle(t)
        return toplam / n

    @torch.no_grad()
    def merkezi_guncelle(self, t):
        self.c.mul_(self.m).add_((1 - self.m) * t.mean(0, keepdim=True))


def ibot_kaybi(s_yama, t_yama, maske, tau_s, tau_t, c):
    """iBOT: yalnız öğrencide maskeli yamalarda öğretmen dağılımı ile çapraz entropi."""
    pt = F.softmax((t_yama.detach() - c) / tau_t, dim=-1)
    ls = F.log_softmax(s_yama / tau_s, dim=-1)
    k = -(pt * ls).sum(-1)                                # (B, P)
    m = maske.float()
    return ((k * m).sum(-1) / m.sum(-1).clamp(min=1)).mean()


@torch.no_grad()
def sinkhorn_knopp(skor, tau, n_yineleme=3, iz=None):
    """DINOv2 açık kodundaki biçim: Q (K x B); prototip satırı 1/K, örnek sütunu 1/B."""
    Q = torch.exp(skor / tau).t()                         # (K, B)
    K, B = Q.shape
    Q = Q / Q.sum()
    for _ in range(n_yineleme):
        Q = Q / Q.sum(dim=1, keepdim=True) / K            # her prototipin toplam payı 1/K
        Q = Q / Q.sum(dim=0, keepdim=True) / B            # her örneğin toplamı 1/B
        if iz is not None:
            iz.append((Q * B).t().clone())
    return (Q * B).t()                                    # (B, K), her satır toplamı 1


def koleo(x, eps=1e-8):
    """KoLeo: -(1/n) sum_i ln(min_{j != i} ||x_i - x_j||), x önce L2-normalize."""
    x = F.normalize(x, dim=-1)
    d = torch.cdist(x, x)
    d = d + torch.diag(torch.full((len(x),), float("inf"), dtype=x.dtype, device=x.device))
    return -torch.log(d.min(dim=1).values + eps).mean()


def gram_kaybi(Xs, Xg):
    """DINOv3 denklem (2): || Xs Xs^T - Xg Xg^T ||_F^2, satırlar L2-normalize."""
    Xs, Xg = F.normalize(Xs, dim=-1), F.normalize(Xg, dim=-1)
    return ((Xs @ Xs.T - Xg @ Xg.T) ** 2).sum()


# ---------------------------------------------------------------------------
baslik("1. Elle örnekler (float64)")
d64 = torch.float64
gt = torch.tensor([1.0, 0.5, 0.0], dtype=d64)            # öğretmen çıkışı g_t(x)
c = torch.tensor([0.5, 0.0, 0.0], dtype=d64)             # merkez
gs = torch.tensor([0.5, 0.0, 0.5], dtype=d64, requires_grad=True)  # öğrenci çıkışı
tau_t, tau_s = 0.25, 0.5
z = (gt - c) / tau_t
Pt = F.softmax(z, dim=0)
Ps = F.softmax(gs / tau_s, dim=0)
H = -(Pt * Ps.log()).sum()
H.backward()
h = -(Pt * Pt.log()).sum()
KL = (Pt * (Pt.log() - Ps.log())).sum()
print(f"(g_t - c)/tau_t = {v(z)}   P_t = {v(Pt)}")
print(f"g_s/tau_s = {v(gs.detach() / tau_s)}   P_s = {v(Ps.detach())}")
print(f"H(P_t, P_s) = {H.item():.4f}   h(P_t) = {h.item():.4f}   KL(P_t||P_s) = {KL.item():.4f}   h + KL = {(h + KL).item():.4f}")
print(f"analitik gradyan (P_s - P_t)/tau_s = {v((Ps - Pt).detach() / tau_s)}   autograd = {v(gs.grad)}")
for tt in [1.0, 0.25, 0.04]:
    p = F.softmax((gt - c) / tt, dim=0)
    print(f"merkezli, tau_t = {tt:<4}: P_t = {v(p)}  entropi {-(p * p.clamp_min(1e-300).log()).sum().item():.4f}")
p = F.softmax(gt / tau_t, dim=0)
print(f"merkezsiz, tau_t = 0.25: P_t = {v(p)}  entropi {-(p * p.log()).sum().item():.4f}   (ln 3 = {math.log(3):.4f})")
T = torch.tensor([[1.0, 0.5, 0.0], [0.0, 1.5, 0.5]], dtype=d64)
c_yeni = 0.9 * c + 0.1 * T.mean(0)
print(f"merkez güncellemesi m = 0.9: batch ortalaması {v(T.mean(0))} -> c = {v(c_yeni)}")

M = torch.tensor([[4.0, 1.0], [3.0, 1.0], [1.0, 2.0]], dtype=d64)  # exp(skor/tau), tau = 1
iz = []
P_sk = sinkhorn_knopp(M.log(), 1.0, 3, iz)
print(f"softmax (satır normalleştirme): {v(M / M.sum(1, keepdim=True))}  prototip payları {v((M / M.sum(1, keepdim=True)).mean(0))}")
for i, P in enumerate(iz, 1):
    print(f"SK yineleme {i}: P = {v(P)}  prototip payları {v(P.mean(0))}  satır toplamları {v(P.sum(1), 2)}")

for ad, aci in [("0, 90, 180 derece", [0, 90, 180]), ("0, 45, 180 derece", [0, 45, 180])]:
    a = torch.tensor(aci, dtype=d64) * math.pi / 180
    X = torch.stack([a.cos(), a.sin()], 1)
    dd = torch.cdist(X, X) + torch.diag(torch.full((3,), float("inf"), dtype=d64))
    print(f"KoLeo {ad}: en yakın uzaklıklar {v(dd.min(1).values)}  L_koleo = {koleo(X).item():.4f}")

Xs = torch.tensor([[1.0, 0.0], [0.6, 0.8]], dtype=d64)
Xg = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=d64)
R = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=d64)   # 90 derece döndürme
print(f"Gram: Xs Xs^T = {v(Xs @ Xs.T)}  Xg Xg^T = {v(Xg @ Xg.T)}  L_Gram = {gram_kaybi(Xs, Xg).item():.4f}")
print(f"Gram: Xs R ile L_Gram(Xs R, Xg) = {gram_kaybi(Xs @ R, Xg).item():.4f}  L_Gram(Xs R, Xs) = {gram_kaybi(Xs @ R, Xs).item():.4f}  ||Xs R - Xs||_F = {(Xs @ R - Xs).norm().item():.4f}")

# ---------------------------------------------------------------------------
baslik("2. DINO kaybı sıfırdan ve denetimler")
tohum(0)
B, K, V = 8, 64, 6                                        # 2 küresel + 4 yerel kırpım
s_cikti = torch.randn(V * B, K, dtype=d64, requires_grad=True)
t_cikti = torch.randn(2 * B, K, dtype=d64, requires_grad=True)
kayip_fn = DINOKaybi(K, tau_s=0.1, m=0.9).double()
kayip_fn.c.copy_(0.3 * torch.randn(1, K, dtype=d64))
c0 = kayip_fn.c.clone()
L = kayip_fn(s_cikti, t_cikti, tau_t=0.04)
L.backward()
# döngülü tanım: denklem (3), her örnek ve her (x, x') çifti ayrı
toplam, n_cift = 0.0, 0
for b in range(B):
    for i in range(2):
        pt = F.softmax((t_cikti[i * B + b].detach() - c0[0]) / 0.04, 0)
        for j in range(V):
            if j == i:
                continue
            toplam += -(pt * F.log_softmax(s_cikti[j * B + b].detach() / 0.1, 0)).sum().item()
            n_cift += 1
L_dongu = toplam / n_cift
print(f"çift sayısı 2*(V-1) = {n_cift // B}; vektörel {L.item():.10f}  döngülü {L_dongu:.10f}  fark {abs(L.item() - L_dongu):.1e}")
# analitik gradyan: dL/dg_s(x') = sum_{i != j} (P_s - P_t,i) / (tau_s * n_cift)
Ps_all = F.softmax(s_cikti.detach() / 0.1, -1).view(V, B, K)
Pt_all = F.softmax((t_cikti.detach() - c0) / 0.04, -1).view(2, B, K)
g = torch.zeros(V, B, K, dtype=d64)
for j in range(V):
    for i in range(2):
        if i != j:
            g[j] += (Ps_all[j] - Pt_all[i]) / (0.1 * 2 * (V - 1) * B)
print(f"analitik gradyan ile autograd max fark: {(g.view(V * B, K) - s_cikti.grad).abs().max().item():.1e}")
print(f"öğretmen çıkışının gradyanı: {t_cikti.grad}  (durdurulmuş gradyan)")
print(f"merkez: güncelleme sonrası c - (0.9 c0 + 0.1 ort(t)) max fark "
      f"{(kayip_fn.c - (0.9 * c0 + 0.1 * t_cikti.detach().mean(0, keepdim=True))).abs().max().item():.1e}")

P_ = 10
s_y = torch.randn(B, P_, K, dtype=d64)
t_y = torch.randn(B, P_, K, dtype=d64)
maske = torch.rand(B, P_) < 0.4
Li = ibot_kaybi(s_y, t_y, maske, 0.1, 0.04, c0)
top = []
for b in range(B):
    terimler = [-(F.softmax((t_y[b, p] - c0[0]) / 0.04, 0) * F.log_softmax(s_y[b, p] / 0.1, 0)).sum().item()
                for p in range(P_) if maske[b, p]]
    top.append(sum(terimler) / max(len(terimler), 1))
print(f"iBOT kaybı: vektörel {Li.item():.10f}  döngülü {sum(top) / B:.10f}  maskeli yama oranı {maske.float().mean().item():.3f}")

tohum(0)
skor = torch.randn(256, 512) * 0.2 + torch.linspace(0, 0.5, 512)  # bazı prototipler sistematik yüksek
for n_it in [0, 1, 3]:
    if n_it == 0:
        P = F.softmax(skor / 0.05, -1)
        ad = "softmax"
    else:
        P = sinkhorn_knopp(skor, 0.05, n_it)
        ad = f"SK {n_it} yineleme"
    pay = P.mean(0) * 512
    print(f"{ad:<14}: satır toplamı sapması {(P.sum(1) - 1).abs().max().item():.1e}; "
          f"prototip payı x K: en küçük {pay.min().item():.3f}, en büyük {pay.max().item():.3f}")

tohum(0)
X = torch.randn(196, 384, dtype=d64)
Q, _ = torch.linalg.qr(torch.randn(384, 384, dtype=d64))
print(f"Gram değişmezliği (P=196, d=384): ||XQ - X||_F = {(X @ Q - X).norm().item():.2f}, "
      f"L_Gram(XQ, X) = {gram_kaybi(X @ Q, X).item():.1e}")
Xk = F.normalize(torch.randn(64, 32, dtype=d64), dim=-1)
Xk.requires_grad_(True)
lk = koleo(Xk)
lk.backward()
dd = torch.cdist(Xk.detach(), Xk.detach()) + torch.diag(torch.full((64,), float("inf"), dtype=d64))
i = dd.min(1).values.argmin().item()
j = dd[i].argmin().item()
adim = Xk.detach() - 0.01 * Xk.grad
print(f"KoLeo: en yakın çift ({i}, {j}) uzaklık {dd[i, j].item():.4f}; -0.01*gradyan adımından sonra "
      f"{(F.normalize(adim[i], dim=0) - F.normalize(adim[j], dim=0)).norm().item():.4f}")

# ---------------------------------------------------------------------------
baslik("3. CIFAR-10'da kısa DINO eğitimi: çöküş deneyi")
egitim = torchvision.datasets.CIFAR10(root=str(KOK / "asama-5/veri"), train=True, download=False)
test = torchvision.datasets.CIFAR10(root=str(KOK / "asama-5/veri"), train=False, download=False)
g_np = np.random.default_rng(0)
i_egt = g_np.choice(50000, 10000, replace=False)
i_tst = g_np.choice(10000, 2000, replace=False)
Xtr = torch.tensor(egitim.data[i_egt]).permute(0, 3, 1, 2).float().div(255).to(dev)
ytr = torch.tensor(np.array(egitim.targets)[i_egt]).to(dev)
Xte = torch.tensor(test.data[i_tst]).permute(0, 3, 1, 2).float().div(255).to(dev)
yte = torch.tensor(np.array(test.targets)[i_tst]).to(dev)
C_ORT = torch.tensor([0.4914, 0.4822, 0.4465], device=dev).view(1, 3, 1, 1)
C_STD = torch.tensor([0.2470, 0.2435, 0.2616], device=dev).view(1, 3, 1, 1)


def kirp(x, boy, olcek):
    """Rastgele boyutlu kırpım + yatay çevirme + renk bozma + gri; hepsi örnek başına."""
    n = x.shape[0]
    s = torch.empty(n, device=dev).uniform_(*olcek)                     # alan oranı
    r = torch.exp(torch.empty(n, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3)))
    w = (32 * torch.sqrt(s * r)).clamp(max=32)
    hh = (32 * torch.sqrt(s / r)).clamp(max=32)
    x0 = torch.rand(n, device=dev) * (32 - w)
    y0 = torch.rand(n, device=dev) * (32 - hh)
    kutu = torch.stack([torch.arange(n, device=dev).float(), x0, y0, x0 + w, y0 + hh], 1)
    y = roi_align(x, kutu, output_size=boy, spatial_scale=1.0, sampling_ratio=2, aligned=True)
    cev = torch.rand(n, 1, 1, 1, device=dev) < 0.5
    y = torch.where(cev, y.flip(-1), y)
    renk = torch.rand(n, 1, 1, 1, device=dev) < 0.8
    par = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.6, 1.4)
    kar = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.6, 1.4)
    doy = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.6, 1.4)
    gri = (0.299 * y[:, :1] + 0.587 * y[:, 1:2] + 0.114 * y[:, 2:])
    z = y * par
    z = (z - z.mean((1, 2, 3), keepdim=True)) * kar + z.mean((1, 2, 3), keepdim=True)
    gz = 0.299 * z[:, :1] + 0.587 * z[:, 1:2] + 0.114 * z[:, 2:]
    z = (z - gz) * doy + gz
    y = torch.where(renk, z.clamp(0, 1), y)
    y = torch.where(torch.rand(n, 1, 1, 1, device=dev) < 0.2, gri.expand_as(y), y)
    return (y - C_ORT) / C_STD


class Omurga(nn.Module):
    """Küçük CNN; GroupNorm: batch'e bağlı normalizasyon yok, çöküşü yalnız merkezleme ve keskinleştirme önler."""

    def __init__(self):
        super().__init__()
        def blok(a, b, s):
            return [nn.Conv2d(a, b, 3, s, 1, bias=False), nn.GroupNorm(8, b), nn.GELU()]
        self.net = nn.Sequential(*blok(3, 64, 1), *blok(64, 128, 2), *blok(128, 128, 1),
                                 *blok(128, 256, 2), *blok(256, 256, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x)


class Bas(nn.Module):
    """İzdüşüm başı: 3 katmanlı MLP, d = 64 darboğaz, L2 normalize, ağırlığı normalize doğrusal katman (K)."""

    def __init__(self, D=256, K=1024):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(D, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 64))
        self.son = nn.Parameter(torch.randn(K, 64) * 0.02)

    def forward(self, f):
        z = F.normalize(self.mlp(f), dim=-1)
        return z @ F.normalize(self.son, dim=-1).T          # her logit bir kosinüs: [-1, 1]


class DinoAg(nn.Module):
    def __init__(self, K=1024):
        super().__init__()
        self.f, self.h = Omurga(), Bas(256, K)

    def forward(self, x):
        return self.h(self.f(x))


@torch.no_grad()
def ozellik_cnn(f, X, n=1000):
    f.eval()
    return torch.cat([f((X[i:i + n] - C_ORT) / C_STD).float() for i in range(0, len(X), n)])


@torch.no_grad()
def knn(ftr, ytr_, fte, yte_, k=20, T=0.07):
    """DINO'nun k-NN değerlendirmesi: kosinüs benzerliği, exp(s/T) ağırlıklı oy."""
    ftr, fte = F.normalize(ftr, dim=1), F.normalize(fte, dim=1)
    s, i = (fte @ ftr.T).topk(k, dim=1)
    oy = torch.zeros(len(fte), 10, device=fte.device).scatter_add_(1, ytr_[i], (s / T).exp())
    return (oy.argmax(1) == yte_).float().mean().item()


K_CIK, BATCH, EPOCH, N_YEREL = 1024, 256, 30, 4
ADIM = len(Xtr) // BATCH


def dino_egit(merkez, tau_t_fn):
    tohum(0)
    ogr = DinoAg(K_CIK).to(dev)
    ogrt = copy.deepcopy(ogr)
    ogrt.requires_grad_(False)
    kf = DINOKaybi(K_CIK, tau_s=0.1, m=0.9, merkez=merkez).to(dev)
    opt = torch.optim.AdamW(ogr.parameters(), lr=1e-3, weight_decay=0.04)
    top = EPOCH * ADIM
    gecmis = []
    for ep in range(EPOCH):
        perm = torch.randperm(len(Xtr), device=dev)
        top_h = top_kl = top_bas = top_L = 0.0
        ogr.train()
        for j in range(ADIM):
            k = ep * ADIM + j
            lr = 1e-3 * min(1.0, (k + 1) / (0.1 * top)) * 0.5 * (1 + math.cos(math.pi * k / top))
            for gp in opt.param_groups:
                gp["lr"] = lr
            beta = 1 - (1 - 0.99) * (math.cos(math.pi * k / top) + 1) / 2   # 0.99 -> 1, kosinüs
            tau_t = tau_t_fn(k / top)
            xb = Xtr[perm[j * BATCH:(j + 1) * BATCH]]
            kur = torch.cat([kirp(xb, 32, (0.4, 1.0)) for _ in range(2)])
            yer = torch.cat([kirp(xb, 16, (0.1, 0.4)) for _ in range(N_YEREL)])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = torch.cat([ogr(kur), ogr(yer)]).float()
                with torch.no_grad():
                    t = ogrt(kur).float()
            with torch.no_grad():                         # ölçüler: merkez güncellenmeden önce
                pt = F.softmax((t[:BATCH] - kf.c) / tau_t, -1)
                lps = F.log_softmax(s[BATCH:2 * BATCH] / 0.1, -1)
                top_h += torch.special.entr(pt).sum(-1).mean().item()
                top_kl += (torch.special.xlogy(pt, pt) - pt * lps).sum(-1).mean().item()
                top_bas += pt.mean(0).max().item()
            L = kf(s, t, tau_t)
            opt.zero_grad(set_to_none=True)
            L.backward()
            nn.utils.clip_grad_norm_(ogr.parameters(), 3.0)
            opt.step()
            top_L += L.item()
            with torch.no_grad():                         # öğretmen = öğrencinin EMA'sı
                for po, pg in zip(ogrt.parameters(), ogr.parameters()):
                    po.mul_(beta).add_(pg.detach(), alpha=1 - beta)
        gecmis.append((top_h / ADIM, top_kl / ADIM, top_bas / ADIM, top_L / ADIM))
    return ogr, ogrt, gecmis


tohum(0)
f_rast = Omurga().to(dev)
knn_rast = knn(ozellik_cnn(f_rast, Xtr), ytr, ozellik_cnn(f_rast, Xte), yte)
print(f"veri: 10000 eğitim, 2000 test; batch {BATCH}, {EPOCH} epoch ({EPOCH * ADIM} adım), "
      f"2 küresel 32x32 + {N_YEREL} yerel 16x16 kırpım, K = {K_CIK}, tau_s = 0.1")
print(f"rastgele ilklendirilmiş omurga k-NN (k=20): {knn_rast:.3f}")
VARYANT = {
    "merkezleme + keskinleştirme": (True, lambda u: 0.04 + 0.03 * min(1.0, u / 0.3)),
    "yalnız keskinleştirme":       (False, lambda u: 0.04 + 0.03 * min(1.0, u / 0.3)),
    "yalnız merkezleme":           (True, lambda u: 0.1),
}
SONUC3 = {}
for ad, (mz, fn) in VARYANT.items():
    t0 = time.time()
    ogr, ogrt, gec = dino_egit(mz, fn)
    a_t = knn(ozellik_cnn(ogrt.f, Xtr), ytr, ozellik_cnn(ogrt.f, Xte), yte)
    a_s = knn(ozellik_cnn(ogr.f, Xtr), ytr, ozellik_cnn(ogr.f, Xte), yte)
    SONUC3[ad] = (gec, ogrt)
    print(f"[{ad}] süre {time.time() - t0:.0f} s; k-NN öğretmen {a_t:.3f}, öğrenci {a_s:.3f}")
    for ep in [0, 4, 9, 19, EPOCH - 1]:
        hh, kl, bs, LL = gec[ep]
        print(f"   epoch {ep + 1:>2}: kayıp {LL:.3f}  h(P_t) {hh:.3f}  KL {kl:.3f}  max_k ort(P_t) {bs:.3f}")
print(f"ln K = {math.log(K_CIK):.3f}; düzgün dağılımda max_k ort(P_t) = 1/K = {1 / K_CIK:.4f}")

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for ad, (gec, _) in SONUC3.items():
    e = np.arange(1, EPOCH + 1)
    ax[0].plot(e, [g[0] for g in gec], label=ad)
    ax[1].plot(e, [g[1] for g in gec], label=ad)
    ax[2].plot(e, [g[2] for g in gec], label=ad)
ax[0].axhline(math.log(K_CIK), ls="--", c="gray", lw=0.8)
ax[0].text(22, math.log(K_CIK) + 0.12, "ln K", color="gray", fontsize=8)
ax[0].set_title("öğretmen entropisi h(P_t)")
ax[1].set_title("KL(P_t || P_s)")
ax[2].set_title("en baskın boyutun payı max_k ort(P_t)")
ax[2].set_yscale("log")
for a in ax:
    a.set_xlabel("epoch")
ax[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0013_cokus.png", dpi=110)
plt.close(fig)
TOY_OGRT = SONUC3["merkezleme + keskinleştirme"][1]
del SONUC3
torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
baslik("4. DINO dikkat haritaları: CLS sorgusu, son katman")
MODELLER = {
    "denetimli ViT-S/16": "vit_small_patch16_224.augreg_in21k_ft_in1k",
    "DINO ViT-S/16": "vit_small_patch16_224.dino",
    "DINOv2 ViT-S/14": "vit_small_patch14_dinov2.lvd142m",
    "DINOv2 ViT-S/14 reg4": "vit_small_patch14_reg4_dinov2.lvd142m",
    "DINOv3 ViT-S/16": "vit_small_patch16_dinov3.lvd1689m",
}


def model_yukle(ad):
    m = timm.create_model(MODELLER[ad], pretrained=True, num_classes=0, dynamic_img_size=True).to(dev).eval()
    m.requires_grad_(False)
    ort = torch.tensor(m.pretrained_cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(m.pretrained_cfg["std"], device=dev).view(1, 3, 1, 1)
    return m, ort, std


def goruntu(ad, boy):
    im = cv2.cvtColor(cv2.imread(str(GORUNTU / ad)), cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (boy, boy), interpolation=cv2.INTER_AREA)
    return im, torch.tensor(im).permute(2, 0, 1).float().div(255).unsqueeze(0).to(dev)


def kutle_maskesi(a, oran=0.6):
    """Dikkat kütlesinin en az %60'ını tutan en küçük yama kümesi (DINO Şekil 4)."""
    s, i = a.sort(descending=True)
    tut = (s.cumsum(0) - s) < oran                        # bu yama eklenmeden önce kütle < oran
    m = torch.zeros_like(a, dtype=torch.bool)
    m[i[tut]] = True
    return m


RESIMLER = ["fruits.jpg", "messi5.jpg", "baboon.jpg", "building.jpg"]
DIKKAT = {}
for ad in ["DINO ViT-S/16", "denetimli ViT-S/16"]:
    m, ort, std = model_yukle(ad)
    son = m.blocks[-1].attn
    son.fused_attn = False
    kayit = {}
    kanca = son.attn_drop.register_forward_hook(lambda mod, i, o: kayit.__setitem__("A", o))
    for r in RESIMLER:
        im, x = goruntu(r, 448)
        with torch.no_grad():
            m.forward_features((x - ort) / std)
        A = kayit["A"][0, :, 0, 1:].float()               # (6 baş, 784): CLS satırı, yalnız yamalar
        A = A / A.sum(-1, keepdim=True)                   # CLS'nin kendine giden payı atıldı
        maskeler = [kutle_maskesi(A[hd]) for hd in range(A.shape[0])]
        alan = np.mean([mk.float().mean().item() for mk in maskeler])
        ent = (torch.special.entr(A).sum(-1) / math.log(A.shape[1])).mean().item()
        kutle = np.mean([A[hd][maskeler[hd]].sum().item() for hd in range(A.shape[0])])
        DIKKAT[(ad, r)] = (im, A.view(-1, 28, 28).cpu().numpy())
        print(f"{ad:<19} {r:<13} %60 kütle maskesi: alan payı (baş ort.) {alan:.3f}, tutulan kütle {kutle:.3f}; "
              f"normalize entropi {ent:.3f}")
    kanca.remove()
    del m
fig, ax = plt.subplots(4, 7, figsize=(14, 8.4))
for r_i, (r, ad) in enumerate([(r, a) for r in ["fruits.jpg", "messi5.jpg"] for a in ["DINO ViT-S/16", "denetimli ViT-S/16"]]):
    im, A = DIKKAT[(ad, r)]
    ax[r_i, 0].imshow(im)
    ax[r_i, 0].set_ylabel(ad, fontsize=9)
    for hd in range(6):
        ax[r_i, hd + 1].imshow(A[hd], cmap="inferno")
        if r_i == 0:
            ax[r_i, hd + 1].set_title(f"baş {hd + 1}", fontsize=9)
    for a in ax[r_i]:
        a.set_xticks([])
        a.set_yticks([])
fig.suptitle("Son katman, CLS sorgusunun yamalara dikkati (448x448, 28x28 yama)", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0013_dino_dikkat.png", dpi=100)
plt.close(fig)

# ---------------------------------------------------------------------------
baslik("5. Dondurulmuş yama öznitelikleri: benzerlik, PCA, CLS-yama kosinüsü, Gram")


@torch.no_grad()
def ozellik_vit(m, ort, std, x):
    o = m.forward_features((x - ort) / std).float()
    return o[:, 0], o[:, m.num_prefix_tokens:]           # CLS, yamalar (kayıtlar atıldı)


def komsu_fazlasi(Y, g):
    """4-komşu kosinüs ortalaması - bütün çiftlerin kosinüs ortalaması (yerellik)."""
    Yn = F.normalize(Y, dim=-1).view(g, g, -1)
    kom = torch.cat([(Yn[1:] * Yn[:-1]).sum(-1).flatten(), (Yn[:, 1:] * Yn[:, :-1]).sum(-1).flatten()]).mean()
    Yf = Yn.view(g * g, -1)
    hep = (Yf @ Yf.T).mean()
    return kom.item(), hep.item()


# timm DINOv2 yeniden paketlemesi ile resmî Hugging Face facebook/dinov2-small aynı ağırlık mı? (konum gömmesi yerel ızgarada)
from transformers import AutoModel
m_tm, ort_tm, std_tm = model_yukle("DINOv2 ViT-S/14")
m_hf = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval()
for boy_hf in [518, 224]:                                 # 518 = eğitim ızgarası (37x37); 224 = ara değerleme gerekir
    _, x_hf = goruntu("fruits.jpg", boy_hf)
    with torch.no_grad():
        a_tm = m_tm.forward_features((x_hf - ort_tm) / std_tm).float()
        a_hf = m_hf(pixel_values=(x_hf - ort_tm) / std_tm).last_hidden_state.float()
    cos_hf = F.cosine_similarity(a_tm[0, 1:], a_hf[0, 1:], dim=-1)
    print(f"timm ve HF facebook/dinov2-small, girdi {boy_hf}x{boy_hf}: en büyük mutlak fark {(a_tm - a_hf).abs().max().item():.2e}; "
          f"yama başına en küçük kosinüs {cos_hf.min().item():.4f}")
del m_tm, m_hf
torch.cuda.empty_cache()

REF = {"fruits.jpg": [(0.62, 0.35), (0.78, 0.82)], "messi5.jpg": [(0.44, 0.45), (0.91, 0.66)]}
BENZ, PCA_SON = {}, {}
for ad in MODELLER:
    m, ort, std = model_yukle(ad)
    yama = m.patch_embed.patch_size[0]
    boy = 32 * yama                                       # her modelde 32x32 yama ızgarası
    satir = []
    kayit_n = {}
    kanca_n = m.blocks[-1].register_forward_hook(lambda mod, i, o: kayit_n.__setitem__("o", o))  # son LayerNorm öncesi
    for r in RESIMLER:
        im, x = goruntu(r, boy)
        cls, Y = ozellik_vit(m, ort, std, x)
        Y = Y[0]
        cos_cls = F.cosine_similarity(cls, Y, dim=-1).mean().item()
        kom, hep = komsu_fazlasi(Y, 32)
        nr = kayit_n["o"][0, m.num_prefix_tokens:].float().norm(dim=-1)   # son LayerNorm öncesi yama normları (Darcet ve ark.)
        satir.append((cos_cls, kom, hep, (nr.max() / nr.median()).item(), (nr > 2 * nr.median()).sum().item()))
        if r in REF:
            Yn = F.normalize(Y, dim=-1)
            for (py, px) in REF[r]:
                k = int(py * 32) * 32 + int(px * 32)
                BENZ[(ad, r, (py, px))] = (im, (Yn @ Yn[k]).view(32, 32).cpu().numpy())
        # PCA (DINOv2 Şekil 1 ve 9): 1. bileşen ön plan, kalanlarda 3 bileşen -> RGB
        Yc = Y - Y.mean(0)
        _, _, Vt = torch.linalg.svd(Yc, full_matrices=False)
        p1 = (Yc @ Vt[0]).view(32, 32)
        kenar = torch.cat([p1[0], p1[-1], p1[:, 0], p1[:, -1]])
        if (kenar > 0).float().mean() > 0.5:              # işaret belirsiz: kenarın çoğu arka plan sayılır
            p1 = -p1
        on = (p1 > 0).flatten()
        Yo = Y[on] - Y[on].mean(0)
        _, _, V2 = torch.linalg.svd(Yo, full_matrices=False)
        rgb = torch.zeros(32 * 32, 3, device=dev)
        P3 = Yo @ V2[:3].T
        P3 = (P3 - P3.min(0).values) / (P3.max(0).values - P3.min(0).values)
        rgb[on] = P3
        PCA_SON[(ad, r)] = (im, rgb.view(32, 32, 3).cpu().numpy(), on.float().mean().item())
    cc = np.mean([s[0] for s in satir])
    kf_ = np.mean([s[1] - s[2] for s in satir])
    kanca_n.remove()
    nr_oran = np.mean([s_[3] for s_ in satir])
    nr_say = [int(s_[4]) for s_ in satir]
    on_pay = " ".join(f"{PCA_SON[(ad, r)][2]:.2f}" for r in RESIMLER)
    print(f"{ad:<21} girdi {boy}x{boy}: ort. cos(CLS, yama) {cc:.3f}; komşu fazlası {kf_:.3f}; "
          f"ön plan payı (4 görüntü) {on_pay}")
    print(f"{'':<21} yama normu: en büyük / medyan (4 görüntü ort.) {nr_oran:.2f}; medyanın 2 katını aşan yama sayısı {nr_say}")
    if ad in ["DINOv2 ViT-S/14 reg4", "DINOv3 ViT-S/16"]:
        # DINOv3 §4.3: Gram öğretmeni 2x çözünürlükte çalışır, öznitelik haritası 2x küçültülür (bikübik)
        for r in ["fruits.jpg", "messi5.jpg"]:
            _, x1 = goruntu(r, boy)
            _, x2 = goruntu(r, 2 * boy)
            _, Y1 = ozellik_vit(m, ort, std, x1)
            _, Y2 = ozellik_vit(m, ort, std, x2)
            Y2k = F.interpolate(Y2[0].T.reshape(1, -1, 64, 64), size=(32, 32), mode="bicubic",
                                align_corners=False)[0].reshape(Y2.shape[-1], -1).T
            Lg = gram_kaybi(Y1[0], Y2k).item() / (32 * 32) ** 2
            kom1, hep1 = komsu_fazlasi(Y1[0], 32)
            kom2, hep2 = komsu_fazlasi(Y2k, 32)
            print(f"   {r:<12} Gram: L_Gram / P^2 (normal ile 2x+küçültme) {Lg:.4f}; komşu fazlası "
                  f"normal {kom1 - hep1:.3f}, 2x+küçültme {kom2 - hep2:.3f}")
            if r == "fruits.jpg" and ad == "DINOv3 ViT-S/16":
                Yn = F.normalize(Y2k, dim=-1)
                k = int(0.62 * 32) * 32 + int(0.35 * 32)
                BENZ[("DINOv3 2x+küçültme", r, (0.62, 0.35))] = (None, (Yn @ Yn[k]).view(32, 32).cpu().numpy())
    del m
    torch.cuda.empty_cache()

sutun = list(MODELLER) + ["DINOv3 2x+küçültme"]
satirlar = [("fruits.jpg", (0.62, 0.35)), ("fruits.jpg", (0.78, 0.82)), ("messi5.jpg", (0.44, 0.45)),
            ("messi5.jpg", (0.91, 0.66))]
fig, ax = plt.subplots(4, 7, figsize=(15, 8.8))
for ri, (r, (py, px)) in enumerate(satirlar):
    im = BENZ[("DINO ViT-S/16", r, (py, px))][0]
    ax[ri, 0].imshow(im)
    ax[ri, 0].plot(px * im.shape[1], py * im.shape[0], "c+", ms=14, mew=2.5)
    for ci, ad in enumerate(sutun):
        anahtar = (ad, r, (py, px))
        if anahtar in BENZ:
            ax[ri, ci + 1].imshow(BENZ[anahtar][1], cmap="viridis", vmin=-0.2, vmax=1)
            ax[ri, ci + 1].plot(px * 32 - 0.5, py * 32 - 0.5, "r+", ms=10, mew=2)
        else:
            ax[ri, ci + 1].axis("off")
        if ri == 0:
            ax[ri, ci + 1].set_title(ad, fontsize=8)
    for a in ax[ri]:
        a.set_xticks([])
        a.set_yticks([])
fig.suptitle("Referans yamanın (+) bütün yamalarla kosinüs benzerliği, 32x32 ızgara", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0013_benzerlik.png", dpi=95)
plt.close(fig)

pca_mod = ["DINO ViT-S/16", "DINOv2 ViT-S/14 reg4", "DINOv3 ViT-S/16", "denetimli ViT-S/16"]
fig, ax = plt.subplots(5, 4, figsize=(10, 12.5))
for ci, r in enumerate(RESIMLER):
    ax[0, ci].imshow(PCA_SON[(pca_mod[0], r)][0])
    ax[0, ci].set_title(r, fontsize=9)
    for ri, ad in enumerate(pca_mod, 1):
        ax[ri, ci].imshow(PCA_SON[(ad, r)][1], interpolation="nearest")
        if ci == 0:
            ax[ri, ci].set_ylabel(ad, fontsize=9)
for a in ax.flat:
    a.set_xticks([])
    a.set_yticks([])
fig.suptitle("PCA renklendirme: 1. bileşen > 0 ön plan; ön planda 3 bileşen -> RGB", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0013_pca.png", dpi=90)
plt.close(fig)

# ---------------------------------------------------------------------------
baslik("6. Doğrusal yoklama: CIFAR-10 sınıflandırma ve mozaik bölütleme")
g_np = np.random.default_rng(1)
i_y_egt = g_np.choice(50000, 5000, replace=False)
i_y_tst = g_np.choice(10000, 2000, replace=False)
Ytr_img = torch.tensor(egitim.data[i_y_egt]).permute(0, 3, 1, 2)
Yte_img = torch.tensor(test.data[i_y_tst]).permute(0, 3, 1, 2)
y_y_tr = torch.tensor(np.array(egitim.targets)[i_y_egt]).to(dev)
y_y_te = torch.tensor(np.array(test.targets)[i_y_tst]).to(dev)
# mozaik: 4 CIFAR görüntüsü 2x2, her biri 112x112 -> 224x224; yama etiketi = çeyreğin sınıfı
N_MOZ_EGT, N_MOZ_TST = 2000, 500
i_m_egt = g_np.choice(50000, 4 * N_MOZ_EGT, replace=False)
i_m_tst = g_np.choice(10000, 4 * N_MOZ_TST, replace=False)


def mozaik(veri, hedef, idx):
    x = torch.tensor(veri[idx]).permute(0, 3, 1, 2).view(-1, 4, 3, 32, 32)
    y = torch.tensor(np.array(hedef)[idx]).view(-1, 4)
    return x, y


Mtr_img, Mtr_y = mozaik(egitim.data, egitim.targets, i_m_egt)
Mte_img, Mte_y = mozaik(test.data, test.targets, i_m_tst)


def buyut(x8, boy):                                       # uint8 (n,3,32,32) -> [0,1] (n,3,boy,boy)
    return F.interpolate(x8.to(dev).float().div(255), size=(boy, boy), mode="bicubic",
                         align_corners=False).clamp(0, 1)


@torch.no_grad()
def cls_ozellik(m, ort, std, X8, n=250):
    a, b = [], []
    for i in range(0, len(X8), n):
        cls, Y = ozellik_vit(m, ort, std, buyut(X8[i:i + n], 224))
        a.append(cls)
        b.append(torch.cat([cls, Y.mean(1)], 1))
    return torch.cat(a), torch.cat(b)


@torch.no_grad()
def mozaik_ozellik(m, ort, std, M8, n=100):
    out = []
    for i in range(0, len(M8), n):
        q = M8[i:i + n]
        k = q.shape[0]
        parca = buyut(q.reshape(-1, 3, 32, 32), 112).view(k, 4, 3, 112, 112)
        ust = torch.cat([parca[:, 0], parca[:, 1]], dim=3)
        alt = torch.cat([parca[:, 2], parca[:, 3]], dim=3)
        _, Y = ozellik_vit(m, ort, std, torch.cat([ust, alt], dim=2))
        out.append(Y.half())
    return torch.cat(out)                                 # (n, g*g, D)


def mozaik_etiket(y4, g):
    h = g // 2
    ust = torch.cat([y4[:, 0, None, None].expand(-1, h, h), y4[:, 1, None, None].expand(-1, h, h)], 2)
    alt = torch.cat([y4[:, 2, None, None].expand(-1, h, h), y4[:, 3, None, None].expand(-1, h, h)], 2)
    return torch.cat([ust, alt], 1).reshape(len(y4), g * g).to(dev)


def dogrusal_yoklama(Xa, ya, Xb, yb, adim=500, lr=1e-2, wd=1e-3, batch=None, epoch=None):
    tohum(0)
    mu, sd = Xa.float().mean(0), Xa.float().std(0) + 1e-6
    lin = nn.Linear(Xa.shape[1], 10).to(dev)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    if batch is None:
        Xn = (Xa.float() - mu) / sd
        for _ in range(adim):
            L = F.cross_entropy(lin(Xn), ya)
            opt.zero_grad()
            L.backward()
            opt.step()
    else:
        for _ in range(epoch):
            perm = torch.randperm(len(Xa), device=dev)
            for i in range(0, len(Xa), batch):
                q = perm[i:i + batch]
                L = F.cross_entropy(lin((Xa[q].float() - mu) / sd), ya[q])
                opt.zero_grad()
                L.backward()
                opt.step()
    with torch.no_grad():
        tah = torch.cat([lin((Xb[i:i + 65536].float() - mu) / sd).argmax(1) for i in range(0, len(Xb), 65536)])
    return tah


def miou(tah, y):
    iou = []
    for c_ in range(10):
        a, b = tah == c_, y == c_
        iou.append((a & b).sum().item() / max((a | b).sum().item(), 1))
    return float(np.mean(iou))


TABLO = []
f_toy_tr = ozellik_cnn(TOY_OGRT.f, Ytr_img.to(dev).float().div(255))
f_toy_te = ozellik_cnn(TOY_OGRT.f, Yte_img.to(dev).float().div(255))
tah = dogrusal_yoklama(f_toy_tr, y_y_tr, f_toy_te, y_y_te)
TABLO.append(("küçük DINO CNN (Bölüm 3)", (tah == y_y_te).float().mean().item(), float("nan"),
              knn(f_toy_tr, y_y_tr, f_toy_te, y_y_te), float("nan"), float("nan")))
for ad in MODELLER:
    t0 = time.time()
    m, ort, std = model_yukle(ad)
    ctr, btr = cls_ozellik(m, ort, std, Ytr_img)
    cte, bte = cls_ozellik(m, ort, std, Yte_img)
    a_cls = (dogrusal_yoklama(ctr, y_y_tr, cte, y_y_te) == y_y_te).float().mean().item()
    a_bir = (dogrusal_yoklama(btr, y_y_tr, bte, y_y_te) == y_y_te).float().mean().item()
    a_knn = knn(ctr, y_y_tr, cte, y_y_te)
    Ztr = mozaik_ozellik(m, ort, std, Mtr_img)
    Zte = mozaik_ozellik(m, ort, std, Mte_img)
    g = int(round(Ztr.shape[1] ** 0.5))
    Ltr, Lte = mozaik_etiket(Mtr_y, g), mozaik_etiket(Mte_y, g)
    tah = dogrusal_yoklama(Ztr.reshape(-1, Ztr.shape[-1]), Ltr.flatten(), Zte.reshape(-1, Zte.shape[-1]),
                           Lte.flatten(), batch=4096, epoch=5, lr=3e-3)
    TABLO.append((ad, a_cls, a_bir, a_knn, (tah == Lte.flatten()).float().mean().item(), miou(tah, Lte.flatten())))
    print(f"{ad:<21} yama ızgarası {g}x{g}; süre {time.time() - t0:.0f} s")
    del m, Ztr, Zte
    torch.cuda.empty_cache()
print(f"\n{'model':<26}{'CLS doğ.':>9}{'CLS+ort.':>9}{'k-NN':>7}{'mozaik yama doğ.':>18}{'mozaik mIoU':>13}")
for ad, a, b, k_, pa, mi in TABLO:
    print(f"{ad:<26}{a:>9.3f}{b:>9.3f}{k_:>7.3f}{pa:>18.3f}{mi:>13.3f}")
print("şans düzeyi: doğruluk 0.100")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
adlar = [t[0] for t in TABLO[1:]]
yy = np.arange(len(adlar))
ax[0].barh(yy - 0.2, [t[1] for t in TABLO[1:]], 0.4, label="CLS doğrusal")
ax[0].barh(yy + 0.2, [t[3] for t in TABLO[1:]], 0.4, label="CLS k-NN")
ax[0].set_title("CIFAR-10 (5000 eğitim, 2000 test), dondurulmuş")
ax[1].barh(yy, [t[5] for t in TABLO[1:]], 0.5, color="C2")
ax[1].set_title("mozaik bölütleme, yama başına doğrusal: mIoU")
for a in ax:
    a.set_yticks(yy)
    a.set_yticklabels(adlar, fontsize=8)
    a.set_xlim(0, 1)
    a.invert_yaxis()
ax[0].legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(CIKTI / "0013_yoklama.png", dpi=110)
plt.close(fig)

if dev.type == "cuda":
    print(f"\ntepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
print(f"toplam süre {time.time() - t_bas:.0f} s")
```

**Çıktı** (bu makinede, GPU kilidi beklemesi hariç yaklaşık 4,5 dakika; `cikti/0013_cikti.txt` dosyasından birebir):

```
torch 2.15.0+cu132, torchvision 0.29.2+cu132, timm 1.0.31, GPU: NVIDIA GeForce RTX 5070 Ti

=== 1. Elle örnekler (float64) ===
(g_t - c)/tau_t = (2.0000, 2.0000, 0.0000)   P_t = (0.4683, 0.4683, 0.0634)
g_s/tau_s = (1.0000, 0.0000, 1.0000)   P_s = (0.4223, 0.1554, 0.4223)
H(P_t, P_s) = 1.3303   h(P_t) = 0.8854   KL(P_t||P_s) = 0.4449   h + KL = 1.3303
analitik gradyan (P_s - P_t)/tau_s = (-0.0920, -0.6259, 0.7179)   autograd = (-0.0920, -0.6259, 0.7179)
merkezli, tau_t = 1.0 : P_t = (0.3837, 0.3837, 0.2327)  entropi 1.0744
merkezli, tau_t = 0.25: P_t = (0.4683, 0.4683, 0.0634)  entropi 0.8854
merkezli, tau_t = 0.04: P_t = (0.5000, 0.5000, 0.0000)  entropi 0.6932
merkezsiz, tau_t = 0.25: P_t = (0.8668, 0.1173, 0.0159)  entropi 0.4411   (ln 3 = 1.0986)
merkez güncellemesi m = 0.9: batch ortalaması (0.5000, 1.0000, 0.2500) -> c = (0.5000, 0.1000, 0.0250)
softmax (satır normalleştirme): (0.8000, 0.2000, 0.7500, 0.2500, 0.3333, 0.6667)  prototip payları (0.6278, 0.3722)
SK yineleme 1: P = (0.6667, 0.3333, 0.6000, 0.4000, 0.2000, 0.8000)  prototip payları (0.4889, 0.5111)  satır toplamları (1.00, 1.00, 1.00)
SK yineleme 2: P = (0.6765, 0.3235, 0.6106, 0.3894, 0.2072, 0.7928)  prototip payları (0.4981, 0.5019)  satır toplamları (1.00, 1.00, 1.00)
SK yineleme 3: P = (0.6781, 0.3219, 0.6124, 0.3876, 0.2085, 0.7915)  prototip payları (0.4997, 0.5003)  satır toplamları (1.00, 1.00, 1.00)
KoLeo 0, 90, 180 derece: en yakın uzaklıklar (1.4142, 1.4142, 1.4142)  L_koleo = -0.3466
KoLeo 0, 45, 180 derece: en yakın uzaklıklar (0.7654, 0.7654, 1.8478)  L_koleo = -0.0264
Gram: Xs Xs^T = (1.0000, 0.6000, 0.6000, 1.0000)  Xg Xg^T = (1.0000, 0.0000, 0.0000, 1.0000)  L_Gram = 0.7200
Gram: Xs R ile L_Gram(Xs R, Xg) = 0.7200  L_Gram(Xs R, Xs) = 0.0000  ||Xs R - Xs||_F = 2.0000

=== 2. DINO kaybı sıfırdan ve denetimler ===
çift sayısı 2*(V-1) = 10; vektörel 23.9600764547  döngülü 23.9600764547  fark 1.1e-14
analitik gradyan ile autograd max fark: 8.3e-17
öğretmen çıkışının gradyanı: None  (durdurulmuş gradyan)
merkez: güncelleme sonrası c - (0.9 c0 + 0.1 ort(t)) max fark 5.6e-17
iBOT kaybı: vektörel 26.6732652053  döngülü 26.6732652053  maskeli yama oranı 0.412
softmax       : satır toplamı sapması 4.2e-07; prototip payı x K: en küçük 0.000, en büyük 9.964
SK 1 yineleme : satır toplamı sapması 2.4e-07; prototip payı x K: en küçük 0.410, en büyük 1.589
SK 3 yineleme : satır toplamı sapması 3.0e-07; prototip payı x K: en küçük 0.643, en büyük 1.084
Gram değişmezliği (P=196, d=384): ||XQ - X||_F = 394.98, L_Gram(XQ, X) = 4.8e-28
KoLeo: en yakın çift (39, 42) uzaklık 0.9891; -0.01*gradyan adımından sonra 0.9896

=== 3. CIFAR-10'da kısa DINO eğitimi: çöküş deneyi ===
veri: 10000 eğitim, 2000 test; batch 256, 30 epoch (1170 adım), 2 küresel 32x32 + 4 yerel 16x16 kırpım, K = 1024, tau_s = 0.1
rastgele ilklendirilmiş omurga k-NN (k=20): 0.344
[merkezleme + keskinleştirme] süre 63 s; k-NN öğretmen 0.347, öğrenci 0.378
   epoch  1: kayıp 6.560  h(P_t) 6.318  KL 0.234  max_k ort(P_t) 0.013
   epoch  5: kayıp 6.785  h(P_t) 6.638  KL 0.127  max_k ort(P_t) 0.006
   epoch 10: kayıp 6.742  h(P_t) 6.624  KL 0.091  max_k ort(P_t) 0.006
   epoch 20: kayıp 6.604  h(P_t) 6.449  KL 0.112  max_k ort(P_t) 0.008
   epoch 30: kayıp 6.562  h(P_t) 6.403  KL 0.109  max_k ort(P_t) 0.008
[yalnız keskinleştirme] süre 56 s; k-NN öğretmen 0.369, öğrenci 0.374
   epoch  1: kayıp 3.706  h(P_t) 3.395  KL 0.306  max_k ort(P_t) 0.210
   epoch  5: kayıp 0.019  h(P_t) 0.016  KL 0.002  max_k ort(P_t) 0.997
   epoch 10: kayıp 0.001  h(P_t) 0.000  KL 0.000  max_k ort(P_t) 1.000
   epoch 20: kayıp 0.000  h(P_t) 0.000  KL 0.000  max_k ort(P_t) 1.000
   epoch 30: kayıp 0.000  h(P_t) 0.000  KL 0.000  max_k ort(P_t) 1.000
[yalnız merkezleme] süre 77 s; k-NN öğretmen 0.354, öğrenci 0.352
   epoch  1: kayıp 6.905  h(P_t) 6.817  KL 0.086  max_k ort(P_t) 0.003
   epoch  5: kayıp 6.930  h(P_t) 6.928  KL 0.002  max_k ort(P_t) 0.001
   epoch 10: kayıp 6.931  h(P_t) 6.930  KL 0.000  max_k ort(P_t) 0.001
   epoch 20: kayıp 6.931  h(P_t) 6.931  KL 0.000  max_k ort(P_t) 0.001
   epoch 30: kayıp 6.931  h(P_t) 6.931  KL 0.000  max_k ort(P_t) 0.001
ln K = 6.931; düzgün dağılımda max_k ort(P_t) = 1/K = 0.0010

=== 4. DINO dikkat haritaları: CLS sorgusu, son katman ===
DINO ViT-S/16       fruits.jpg    %60 kütle maskesi: alan payı (baş ort.) 0.254, tutulan kütle 0.601; normalize entropi 0.937
DINO ViT-S/16       messi5.jpg    %60 kütle maskesi: alan payı (baş ort.) 0.229, tutulan kütle 0.601; normalize entropi 0.921
DINO ViT-S/16       baboon.jpg    %60 kütle maskesi: alan payı (baş ort.) 0.288, tutulan kütle 0.601; normalize entropi 0.950
DINO ViT-S/16       building.jpg  %60 kütle maskesi: alan payı (baş ort.) 0.338, tutulan kütle 0.601; normalize entropi 0.966
denetimli ViT-S/16  fruits.jpg    %60 kütle maskesi: alan payı (baş ort.) 0.142, tutulan kütle 0.605; normalize entropi 0.833
denetimli ViT-S/16  messi5.jpg    %60 kütle maskesi: alan payı (baş ort.) 0.040, tutulan kütle 0.604; normalize entropi 0.718
denetimli ViT-S/16  baboon.jpg    %60 kütle maskesi: alan payı (baş ort.) 0.066, tutulan kütle 0.617; normalize entropi 0.680
denetimli ViT-S/16  building.jpg  %60 kütle maskesi: alan payı (baş ort.) 0.095, tutulan kütle 0.611; normalize entropi 0.749

=== 5. Dondurulmuş yama öznitelikleri: benzerlik, PCA, CLS-yama kosinüsü, Gram ===
timm ve HF facebook/dinov2-small, girdi 518x518: en büyük mutlak fark 0.00e+00; yama başına en küçük kosinüs 1.0000
timm ve HF facebook/dinov2-small, girdi 224x224: en büyük mutlak fark 3.21e+00; yama başına en küçük kosinüs 0.9289
denetimli ViT-S/16    girdi 512x512: ort. cos(CLS, yama) 0.549; komşu fazlası 0.195; ön plan payı (4 görüntü) 0.51 0.49 0.51 0.59
                      yama normu: en büyük / medyan (4 görüntü ort.) 4.41; medyanın 2 katını aşan yama sayısı [13, 17, 12, 10]
DINO ViT-S/16         girdi 512x512: ort. cos(CLS, yama) 0.008; komşu fazlası 0.503; ön plan payı (4 görüntü) 0.48 0.44 0.45 0.55
                      yama normu: en büyük / medyan (4 görüntü ort.) 1.57; medyanın 2 katını aşan yama sayısı [0, 0, 0, 0]
DINOv2 ViT-S/14       girdi 448x448: ort. cos(CLS, yama) 0.346; komşu fazlası 0.443; ön plan payı (4 görüntü) 0.53 0.46 0.50 0.50
                      yama normu: en büyük / medyan (4 görüntü ort.) 1.24; medyanın 2 katını aşan yama sayısı [0, 0, 0, 0]
DINOv2 ViT-S/14 reg4  girdi 448x448: ort. cos(CLS, yama) 0.419; komşu fazlası 0.396; ön plan payı (4 görüntü) 0.55 0.45 0.48 0.48
                      yama normu: en büyük / medyan (4 görüntü ort.) 1.23; medyanın 2 katını aşan yama sayısı [0, 0, 0, 0]
   fruits.jpg   Gram: L_Gram / P^2 (normal ile 2x+küçültme) 0.0074; komşu fazlası normal 0.390, 2x+küçültme 0.383
   messi5.jpg   Gram: L_Gram / P^2 (normal ile 2x+küçültme) 0.0094; komşu fazlası normal 0.393, 2x+küçültme 0.412
DINOv3 ViT-S/16       girdi 512x512: ort. cos(CLS, yama) 0.315; komşu fazlası 0.401; ön plan payı (4 görüntü) 0.55 0.37 0.44 0.48
                      yama normu: en büyük / medyan (4 görüntü ort.) 1.13; medyanın 2 katını aşan yama sayısı [0, 0, 0, 0]
   fruits.jpg   Gram: L_Gram / P^2 (normal ile 2x+küçültme) 0.0027; komşu fazlası normal 0.406, 2x+küçültme 0.402
   messi5.jpg   Gram: L_Gram / P^2 (normal ile 2x+küçültme) 0.0013; komşu fazlası normal 0.369, 2x+küçültme 0.373

=== 6. Doğrusal yoklama: CIFAR-10 sınıflandırma ve mozaik bölütleme ===
denetimli ViT-S/16    yama ızgarası 14x14; süre 9 s
DINO ViT-S/16         yama ızgarası 14x14; süre 9 s
DINOv2 ViT-S/14       yama ızgarası 16x16; süre 11 s
DINOv2 ViT-S/14 reg4  yama ızgarası 16x16; süre 11 s
DINOv3 ViT-S/16       yama ızgarası 14x14; süre 11 s

model                      CLS doğ. CLS+ort.   k-NN  mozaik yama doğ.  mozaik mIoU
küçük DINO CNN (Bölüm 3)      0.523      nan  0.354               nan          nan
denetimli ViT-S/16            0.948    0.953  0.956             0.584        0.415
DINO ViT-S/16                 0.916    0.920  0.916             0.550        0.382
DINOv2 ViT-S/14               0.963    0.959  0.960             0.758        0.612
DINOv2 ViT-S/14 reg4          0.959    0.964  0.961             0.773        0.633
DINOv3 ViT-S/16               0.944    0.944  0.951             0.758        0.615
şans düzeyi: doğruluk 0.100

tepe GPU belleği 3.40 GiB
toplam süre 260 s
```

#### Çıktıyı okumak

- **Bölüm 1-2: türetmeler tutuyor.** Elle sayılar çıktıyla aynı. Vektörel DINO kaybı 23,9600764547, döngülü tanım aynı (fark 10⁻¹⁴). Analitik gradyan (*P*ₛ − *P*ₜ)/*τ*ₛ ile otomatik türev farkı 8,3×10⁻¹⁷. SK: softmax'ta bir prototip beklenen payın 9,964 katını alır, 0,000 katına inenler vardır; SK 3 yinelemede aralık 0,643-1,084. *d* = 384 boyutta `‖XQ − X‖_F = 394,98` iken `ℒ_(Gram) = 4,8×10^(−28)`. KoLeo gradyan adımı en yakın çiftin uzaklığını 0,9891'den 0,9896'ya çıkarır (küçük ama doğru yönde).
- **Bölüm 3: çöküş türleri yeniden üretildi (Şekil 2, 4).** Merkezleme ve keskinleştirme birlikte: *h*(*P*ₜ) = 6,403 (ln *K* = 6,931 altında), `D_KL = 0,109`, en büyük pay 0,008. Yalnız keskinleştirme: epoch 5'te *h* = 0,016, en büyük pay 0,997; epoch 10'dan sonra kayıp 0,000. Yalnız merkezleme: *h* → 6,931 = ln *K*, KL → 0. Makalenin Şekil 7'siyle aynı iki sonuç (*h* → 0 ve *h* → ln *K*). **Sınır:** bu küçük eğitim temsil kalitesini göstermez. Rastgele ilklendirilmiş omurga k-NN doğruluğu 0,344; sağlıklı DINO öğretmeni 0,347, çöken varyantlar 0,369 ve 0,354. Farklar tek tohumlu ve 0,03 içinde; yorumlama. (Doğrusal yoklamada sağlıklı model 0,523.) Deney çöküşün ölçüsünü ve nedenini doğrular; 10 000 görüntü ve 30 epoch DINO'nun 77,0'lık ImageNet sonucuna yaklaşmaz.
- **Bölüm 3: öğretmen öğrenciden iyi mi?** DINO makalesinde EMA öğretmen eğitim boyunca öğrenciden iyidir. Bizde sağlıklı varyantta k-NN öğrenci 0,378, öğretmen 0,347: kısa eğitimde öğretmen geride kalır. Olası neden: *λ* = 0,99'da öğretmen son yaklaşık 100 adımın ortalamasıdır ve eğitim yalnız 1170 adımdır; öğretmen eski, daha az eğitilmiş ağırlıkları taşır. Bu açıklamayı ayrıca sınamadık.

![Üç varyant için epoch'a göre öğretmen entropisi, KL ve en baskın boyut payı](gorsel/k3-sek-04.png)

*Şekil 4. CIFAR-10'da küçük DINO, üç varyant (30 epoch). Sol: öğretmen entropisi *h*(*P*ₜ); yalnız keskinleştirme 0'a (tek boyut), yalnız merkezleme ln *K*'ye (düzgün) iner; ikisi birlikte aralarında kalır. Orta: `D_KL (P_t‖P_s)`; çöken iki varyantta sıfıra gider. Sağ: batch ortalama dağılımında en büyük boyutun payı (log ölçek); tek boyut çöküşünde 1'e çıkar.*

- **Bölüm 4: dikkat (Şekil 5).** DINO ViT-S/16'da CLS dikkati %60 kütle maskesi için görüntü alanının 0,229-0,338'ini kaplar; denetimli ViT-S/16'da 0,040-0,142. Sayı dikkatin ne kadar dağınık olduğunu söyler, kalitesini söylemez. Şekle bakınca: `messi5.jpg`'de DINO başları oyuncunun silüetini, bacakları ve topu izler (baş 5 gövde ve uzuvlar, baş 4 uzanmış uzuv). Denetimli modelde dikkat birkaç yalıtılmış parlak yamaya toplanır: bunlar büyük olasılıkla aykırı yüksek norm yamalardır (Bölüm 5'te ölçülür). `fruits.jpg`'de DINO başlarının çoğu portakal ya da limon yerine sol kenara (kivi ve görüntü kenarı) yönelir: makalenin Şekil 3-4'ündeki temiz nesne haritaları bu görüntüde ve bu çözünürlükte çıkmadı. Dikkat haritasından nesne bölütlemesi elde edilebilir ama garanti değildir.

![DINO ve denetimli ViT-S/16'nın son blokta CLS belirtecinin yamalara dikkati, fruits ve messi5 görüntülerinde, altı baş](gorsel/k3-sek-05.png)

*Şekil 5. Son blok, CLS sorgusunun 28×28 yamaya dikkati (448×448 girdi), baş başına. Satırlar: DINO ve denetimli ViT-S/16, iki görüntü. Denetimli modelde yalıtılmış parlak yamalar görülür; bunlar nesne dışı aykırı belirteçlerdir. DINO'da `messi5`'te dikkat silüeti izler; `fruits`'ta sol kenara kayar.*

- **Bölüm 5: HF denetimi ve yama normu.** Eğitim ızgarası 518×518'de timm ve resmî Hugging Face `facebook/dinov2-small` çıktıları birebir aynıdır (en büyük mutlak fark 0, yama başına en küçük kosinüs 1,0000). 224×224'te fark vardır (en büyük mutlak fark 3,21; en küçük kosinüs 0,9289): konum gömmesinin ara değerlemesi iki kütüphanede farklıdır. Ağırlık aynıdır; fark çözünürlükten gelir (Hata 7).
- **Bölüm 5: yama normu (kayıt belirteçleri).** Son LayerNorm'dan önce yama normunun en büyüğü ÷ medyanı (4 görüntü ortalaması, 512×512): denetimli 4,41 (medyanın 2 katını aşan yama sayısı 13, 17, 12, 10; yani 1024 yamanın yaklaşık %1-2'si), DINO 1,57 (0), DINOv2 1,24 (0), DINOv2 reg4 1,23 (0), DINOv3 1,13 (0). Aykırı yüksek norm yamalar denetimli ViT-S'de açıkça vardır ve Şekil 5'teki yalıtılmış parlak yamalarla uyumludur. DINOv2 ViT-S/14'te kayıtlı (1,23) ve kayıtsız (1,24) sürüm aynıdır: kayıtların etkisini bu küçük modelde ölçemedik. DINOv3 makalesi kayıtların yama normlarını kararlı tuttuğunu büyük modellerde bildirir (§4.1).
- **Bölüm 5: CLS-yama kosinüsü ve yerellik.** Ortalama cos(CLS, yama): denetimli 0,549, DINO 0,008, DINOv2 0,346, DINOv2 reg4 0,419, DINOv3 0,315. DINOv3 makalesinde bu değerin *aynı eğitimin içinde* artması yoğun başarımın düştüğünü gösterir (§4.1). Modeller arası karşılaştırmada böyle bir sıralama kurma: farklı veri, farklı tarif. Nitekim DINO'nun değeri en düşüktür ama mozaik mIoU'su en yüksek değildir (0,382). Δ "komşu fazlası": denetimli 0,195, DINO 0,503, DINOv2 0,443, reg4 0,396, DINOv3 0,401. Bu ölçü DINO'yu öne koyar, çünkü DINO'nun tüm çiftlerdeki ortalama benzerliği düşüktür; Şekil 6'daki görsel sıralamayla (DINOv3 ve DINOv2 daha pürüzsüz) örtüşmez. Ölçünün sınırı budur; tek başına kullanma.
- **Bölüm 5: yüksek çözünürlüklü Gram.** Görüntüyü 2 kat büyütüp öznitelik haritasını bikübik 2 kat küçültünce yamalar arası benzerlik yapısı ne kadar değişiyor? `ℒ_(Gram)/P^2` (*P* = 1024): DINOv2 reg4 için 0,0074 (`fruits`) ve 0,0094 (`messi5`); DINOv3 için 0,0027 ve 0,0013. DINOv3'te benzerlik yapısı çözünürlük değişiminde 2,7-7,2 kat daha kararlı. DINOv3 Gram anchoring'iyle bu kararlılığı hedefler (§4.3). Sınır: iki görüntü, tek tohum; ViT-S DINOv3, 7B öğretmenden damıtılmıştır ve damıtmada Gram uygulanmaz (§5.2); kararlılık öğretmenden gelir.

![Referans yamanın bütün yamalarla kosinüs benzerliği: denetimli, DINO, DINOv2, DINOv2 reg4, DINOv3 ve DINOv3 iki kat çözünürlük sonrası küçültülmüş, fruits ve messi5 görüntülerinde](gorsel/k3-sek-06.png)

*Şekil 6. Referans yamanın (+) 32×32 ızgaradaki bütün yamalarla kosinüs benzerliği. Denetimli model gürültülü ve nesne dışı yamaları da parlatır. DINO keskin, DINOv2 ve DINOv3 pürüzsüz ve nesneye hizalıdır. Sağ üst: DINOv3 için 2× çözünürlük ve bikübik küçültmeyle (Gram öğretmeninin yolu) hesaplanan harita; çıplak haritayla neredeyse aynı.*

![PCA renklendirme: dört görüntü, dört model; ilk bileşen pozitif olan yamalarda üç bileşen RGB](gorsel/k3-sek-07.png)

*Şekil 7. PCA renklendirme (DINOv2 Ek, "PCA of patch features"). İlk bileşen > 0 olan yamalar ön plan sayılır (işaret kenarın çoğunluğuna göre seçildi; bu yüzden her modelde ön plan payı yaklaşık 0,5'tir ve kalite göstergesi değildir). Ön planda ikinci PCA'nın ilk üç bileşeni RGB'dir. Denetimli modelde gürültülü yamalar ve aykırı renkli noktalar vardır; DINOv2 ve DINOv3'te ön plan nesne biçimini izler ve renkler nesnenin bölgelerine göre pürüzsüz bölünür (DINOv3'te en pürüzsüz).*

- **Bölüm 6: doğrusal yoklama (Şekil 8).** CIFAR-10 (5000 eğitim, 2000 test; görüntüler 224'e bikübik büyütüldü), CLS doğrusal doğruluğu: denetimli 0,948, DINO 0,916, DINOv2 0,963, DINOv2 reg4 0,959, DINOv3 0,944; k-NN neredeyse aynı sırada. Mozaik bölütleme (yama başına doğrusal sınıflandırıcı, 4 CIFAR görüntüsü 2×2) mIoU: denetimli 0,415, DINO 0,382, DINOv2 0,612, reg4 0,633, DINOv3 0,615. **Okuma:** CLS doğruluğu denetimli ve DINOv2 için yakındır (0,948 ve 0,963); mozaikte fark 0,415 ve 0,612. Sınıflandırma doğruluğu yoğun kaliteyi öngörmez. Denetimli model ImageNet-21k etiketleriyle eğitildiği için CIFAR sınıflarına zaten yakındır; DINO'nun 0,916'sı ImageNet-1k, DINOv2'nin 0,963'ü çok daha büyük ve düzenli veriyle açıklanabilir ama bu deney veri ve tarifi ayırmaz. Küçük DINO CNN'imiz (Bölüm 3) CLS yoklamada 0,523 verir; bu rakam çöküşsüz ama kısa eğitimin işaretidir, kıyas değildir.

![Sol: CIFAR-10 doğrusal ve k-NN doğruluğu, sağ: mozaik bölütleme mIoU, beş dondurulmuş model](gorsel/k3-sek-08.png)

*Şekil 8. Dondurulmuş ViT-S omurgalarıyla doğrusal yoklama. Sol: CIFAR-10 (5000 eğitim, 2000 test) CLS doğrusal ve k-NN. Sağ: 2×2 CIFAR mozaiğinde yama başına doğrusal bölütleme, mIoU. Sınıflandırmada modeller yakındır; yoğun görevde DINOv2 ve DINOv3 öne geçer. Tek tohum, tek bölünme; 0,01-0,02 farklar anlamlı sayılmaz.*

### Sık yapılan hatalar

**Hata 1: Kayıp 0'a indi diye eğitimin iyi gittiğini sanmak.** Belirti: kayıp birkaç epoch'ta 0,000 olur, öznitelikler her girdide aynıdır, k-NN şansa yakındır. Neden: tek boyut çöküşünde *P*ₜ one-hot, *P*ₛ onu kusursuz taklit eder; kayıp *h*(*P*ₜ) = 0'a eşittir (Bölüm 3: yalnız keskinleştirme, epoch 10'da 0,001). Düzeltme: her epoch *h*(*P*ₜ), `D_KL` ve `max_k overline(P_t)^((k))` kaydet; *h* ≈ 0 ya da *h* ≈ ln *K* ve KL ≈ 0 görürsen dur. Kaybın kendisi çöküşte "mükemmel" görünür.

**Hata 2: Öğretmene gradyan akıtmak ya da öğretmeni her adımda öğrenciyle eşitlemek.** Belirti: eğitim yakınsamaz ya da çabuk çöker. Neden: öğretmen de gradyan alırsa iki ağ aynı sabit çıkışa birlikte kayabilir; *λ* = 0 (kopya) DINO §5.2'de yakınsamaz. Düzeltme: `t = t_cikti.detach()`, `ogretmen.requires_grad_(False)`, *θ*ₜ ← *λθ*ₜ + (1 − *λ*)*θ*ₛ ve *λ* → 1. Test: bu dersin kodu ∂ℒ/∂*g*ₜ'nin `None` olduğunu doğrular.

**Hata 3: Aynı görünüm çiftini kayba katmak ya da yerel kırpımı öğretmene vermek.** Belirti: kayıp ilk adımlarda çok düşük; öğrenci kopyalıyor. Ya da: eğitim yavaşlar ve "yerelden küresele" etkisi kaybolur. Neden: Denklem 3'te *x*′ ≠ *x* koşulu vardır; aynı görünümün öğretmen ve öğrenci çıkışları arasında kayıp artırılacak bir bilgi yoktur. Öğretmen yerel kırpımı da görürse hem maliyet artar hem öğrencinin görevi (küçük yamadan bütünü tahmin) ortadan kalkar. Düzeltme: `if j == i: continue`; öğretmene yalnız iki küresel kırpım ver.

**Hata 4: Tek bir dikkat haritasını "nesneyi bulur" kanıtı saymak.** Belirti: denetimli ViT'de de parlak yamalar görürsün ya da DINO haritası bir görüntüde kenara kayar (Şekil 5, `fruits.jpg`). Neden: denetimli ViT-S'de son LayerNorm'dan önce yama normunun en büyüğü medyanın 4,41 katıdır ve 10-17 yama medyanın 2 katını aşar; dikkat bu aykırı yamalara toplanır, nesneye değil. "Kütle maskesi alan payı" nesne doğruluğunu ölçmez. Düzeltme: birçok görüntüde, gerçek maskeyle Jaccard benzerliği ölç (DINO Şekil 4, PASCAL VOC); kayıt belirteçli bir model dene.

**Hata 5: Yama özniteliğinde ön ek belirteçlerini yama saymak, ya da girdi boyutunu yama kenarının katına ayarlamamak.** Belirti: `reshape` hatası (DINOv2 reg4 için 256 + 5 belirteç, 16×16 ızgara beklenir), ya da harita bir yama kayık çıkar. Neden: ViT çıkışının başında CLS ve kayıtlar vardır. DINOv2'de yama 14'tür; 450 piksel girdi 32 yama değil 32,14 yama demektir. Düzeltme: `o[:, model.num_prefix_tokens:]`; boyutu 14×*g* (448, 518) ya da 16×*g* (512) seç; ortalama ve standart sapmayı `pretrained_cfg`'den al (bu dersteki dört model aynı normalleştirmeyi kullanmaz).

**Hata 6: Sınıflandırma doğruluğundan yoğun kaliteyi çıkarmak.** Belirti: CLS doğrusal yoklaması iyi olan model bölütlemede kötüdür. Neden: CLS bütün görüntüyü özetler; yama belirteçlerinin yerel tutarlılığı ayrı bir özelliktir. Bu derste denetimli ViT-S CLS'te 0,948, mozaik bölütlemede 0,415 mIoU verir; DINOv2 0,963 ve 0,612. DINOv3'te aynı eğitim içinde CLS iyileşirken bölütleme düşer (§4.1). Düzeltme: görevin kendisinin ölçüsünü kullan: yama başına doğrusal yoklama, benzerlik haritası.

**Hata 7: HF ve timm ağırlıklarını farklı çözünürlükte karşılaştırıp "ağırlıklar farklı" sanmak.** Belirti: aynı DINOv2 ağırlığı iki kütüphanede farklı çıktı verir. Neden: konum gömmesi 518 girdide yerel ızgaradır (37×37); başka çözünürlükte ara değerlenir ve kütüphaneler ara değerlemeyi farklı yapar. Bu derste 518×518'de fark 0 (kosinüs 1,0000), 224×224'te 3,21 (en küçük yama kosinüsü 0,9289) (Bölüm 5). Düzeltme: eşdeğerliği eğitim ızgarasında sına; sonra çözünürlüğü ve ara değerleme kipini tek bir kütüphanede sabitle.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** DINO'da merkezlemeyi bırakıp yalnız keskinleştirmeyi çıkarırsan (yani *τ*ₜ büyük, merkez var) çöküş nasıl görünür?

a) *h*(*P*ₜ) → 0, tek boyut baskın, en büyük pay 1'e gider

b) *h*(*P*ₜ) → ln *K*, `D_KL → 0`, düzgün dağılım

c) Çöküş olmaz; keskinleştirme gereksizdir

d) Gradyan patlar, kayıp NaN olur

**Soru 2.** Bir görüntüden 2 küresel ve 6 yerel kırpım üretildi (*V* = 8). Öğretmen yalnız küresel kırpımları görür. DINO kaybında kaç (*x*, *x*′) çifti toplanır?

a) 8

b) 12

c) 14

d) 16

**Soru 3.** Sinkhorn-Knopp merkezlemesi (DINOv2) bitince hangi garanti vardır?

a) Her örnek ayrı bir prototipe atanır

b) Öğretmen dağılımının entropisi ln *K* olur

c) `D_KL (P_t‖P_s) = 0` olur

d) Her örneğin dağılımı olasılıktır (toplam 1) ve prototiplerin batch toplam payları eşitlenmeye yaklaşır

**Soru 4.** Öğrencinin bütün yama özniteliklerini dikgen bir *Q* ile döndürdün: `X_S → X_S Q`. Gram kaybı `ℒ_(Gram) (X_S, X_G)` ne olur?

a) Değişmez: `(X_S Q)(X_S Q)^T = X_S X_S^T`

b) Sıfır olur

c) Artar, çünkü öznitelikler öğretmenden uzaklaştı

d) Q'nun determinantına bağlıdır

**Soru 5.** DINOv3'ün ViT-7B eğitiminde CLS ile ImageNet doğrusal yoklama eğitim boyunca artıyor, ama doğrusal bölütleme yaklaşık 200 bin yinelemeden sonra düşüyor. DINOv3'ün tanısı ve çözümü hangisidir?

a) Aykırı yüksek norm yamalar; çözüm kayıt belirteci eklemek

b) Yama düzeyi tutarsızlık (CLS-yama kosinüsü artar, benzerlik haritaları bozulur); çözüm yama benzerlik yapısını erken bir Gram öğretmenine bağlamak

c) Aşırı öğrenme; çözüm ağırlık sönümünü artırmak

d) KoLeo ağırlığı küçük; çözüm 0,1'i 1'e çıkarmak

### Kendin yap

1. **Elle DINO kaybı.** *K* = 3, *g*ₜ = (0,6; 0,2; 0), *c* = (0,2; 0; 0), *τ*ₜ = 0,2. Öğrenci için *g*ₛ/*τ*ₛ = (0; 1; 0), *τ*ₛ = 0,5. *P*ₜ, *P*ₛ, *H*, *h*(*P*ₜ), `D_KL` ve *g*ₛ'ye göre gradyanı elle bul; kodla doğrula.

**Cevap:**

(*g*ₜ − *c*)/*τ*ₜ = (2; 1; 0); `e^((·)) = (7,3891; 2,7183; 1)`, toplam 11,1074; *P*ₜ = (0,6652; 0,2447; 0,0900). `e^(g_s/τ_s) = (1; 2,7183; 1)`, toplam 4,7183; *P*ₛ = (0,2119; 0,5761; 0,2119); ln *P*ₛ = (−1,5514; −0,5514; −1,5514). *H* = 0,6652·1,5514 + 0,2447·0,5514 + 0,0900·1,5514 = 1,3065 (kod 1,3067, yuvarlama). *h*(*P*ₜ) = 0,8324; `D_KL = 0,4743`. Gradyan (*P*ₛ − *P*ₜ)/0,5 = (−0,9066; 0,6628; 0,2438); toplamı 0.

```
import torch, torch.nn.functional as F
gt, c = torch.tensor([0.6, 0.2, 0.0]).double(), torch.tensor([0.2, 0.0, 0.0]).double()
Pt = F.softmax((gt - c) / 0.2, 0)
gs = torch.tensor([0.0, 0.5, 0.0]).double().requires_grad_(True)   # gs / 0.5 = (0, 1, 0)
Ps = F.softmax(gs / 0.5, 0)
H = -(Pt * Ps.log()).sum(); H.backward()
h = -(Pt * Pt.log()).sum()
print(Pt, Ps, H.item(), h.item(), (H - h).item(), gs.grad)
# H = 1.3067, h = 0.8324, KL = 0.4743, grad = (-0.9066, 0.6628, 0.2438)
```

1. **KoLeo ile yayılım.** Birim çemberde dört nokta: A açıları 0°, 90°, 180°, 270°; B açıları 0°, 90°, 180°, 200°; C açıları 0°, 10°, 180°, 190°. Her biri için ℒₖₒₗₑₒ değerini elle bul ve sırala. Kaybı en düşük yapan şey nedir?

**Cevap:**

A: dört en yakın uzaklık √2 = 1,4142; ℒ = −ln 1,4142 = −0,3466. B: 0° ve 90° için 1,4142; 180° ve 200° birbirine 2 sin 10° = 0,3473; ℒ = −(2 ln 1,4142 + 2 ln 0,3473)/4 = −(0,6931 − 2,1150)/4 = 0,3555. C: iki çift de 2 sin 5° = 0,1743 uzaklıkta; hepsi 0,1743; ℒ = −ln 0,1743 = 1,7469. Sıra A < B < C. En düşük kayıp, her noktanın en yakın komşusunun en uzak olduğu düzgün yerleşimdedir; KoLeo yalnız en yakın komşuya baktığı için iki sıkışık çift (C) en çok cezalanır.

```
import math, torch, torch.nn.functional as F
def koleo(aci):
    a = torch.tensor(aci).double() * math.pi / 180
    X = F.normalize(torch.stack([a.cos(), a.sin()], 1), dim=-1)
    D = torch.cdist(X, X) + torch.diag(torch.full((len(X),), float("inf")).double())
    return -D.min(1).values.log().mean().item()
print([round(koleo(a), 4) for a in ([0, 90, 180, 270], [0, 90, 180, 200], [0, 10, 180, 190])])
# [-0.3466, 0.3555, 1.7469]
```

1. **Çoklu kırpımın maliyeti.** ViT-S/16'da 224×224 görünüm 196, 96×96 görünüm 36 yama verir. (a) 2×224² ile 2×224² + 6×96² için öğrenci belirteç sayısı oranını bul. (b) Öğretmen yalnız 2 küresel kırpımı görür ve ileri geçiş yapar; öğrenci ileri+geri geçiş yapar (öğrenci maliyetini belirteç başına 3 birim, öğretmeni 1 birim al). Toplam maliyet oranını bul ve DINO Tablo 8'deki ölçülen süre (15,3 → 20,3 saat) ve bellek (9,3 → 12,9 GB) oranlarıyla karşılaştır. (c) Doğruluk kazancı nedir?

**Cevap:**

(a) 392 ve 2·196 + 6·36 = 608 belirteç; oran 1,55. (b) Taban: 392·3 + 392 = 1568; çoklu kırpım: 608·3 + 392 = 2216; oran 1,41. Ölçülen süre oranı 20,3/15,3 = 1,33, bellek oranı 12,9/9,3 = 1,39. Birinci derece model süreyi biraz fazla, belleği yaklaşık doğru tahmin eder; GPU'da küçük diziler verimsizdir ve kırpımlar paralel işlenir. (c) %67,8 → %73,8: +6,0 puan; yaklaşık %33 daha uzun süreye karşılık. Makale ayrıca 2×224² ile 300 epoch'un 46 saatte %72,5 verdiğini, 2×224² + 10×96² ile %74,6'nın 24 saatte (100 epoch) geldiğini yazar: yerel kırpım daha uzun eğitimden ucuzdur (DINO §5.4).

```
a = 2 * 196; b = 2 * 196 + 6 * 36
print(a, b, b / a, (3 * b + 392) / (3 * a + 392), 20.3 / 15.3, 12.9 / 9.3)
# 392 608 1.551 1.413 1.327 1.387
```

## Cevaplar

### Konu 1: Kontrastif öğrenme: SimCLR ve MoCo

#### Önce hatırla

**Soru 1.** `I(X; Y) = D_KL (p(x, y)‖ p(x)p(y)) = 𝔼_(p(x,y))[ln(p(x, y)/p(x)p(y))]`. KL sapması Gibbs eşitsizliğine göre negatif olmaz; eşitlik yalnız iki dağılım aynıyken sağlanır. Yani *I*(*X*; *Y*) = 0 ⇔ *p*(*x*, *y*) = *p*(*x*)*p*(*y*): *X* ile *Y* bağımsızdır. Eşdeğer yazımlar: `I(X; Y) = H(X) − H(X | Y) = 𝔼_(p(x,y))[ln((p(x | y))/p(x))]`. Birim nattır (ln). Bu dersin 4. bölümündeki ispat tam bu son yazımı ve Gibbs eşitsizliğini kullanır.

**Soru 2.** `L = −s_j + ln Σ_k e^(s_k)`. Türev: ∂*L*/∂*s*ₖ = *p*ₖ − **1**[*k* = *j*], burada `p_k = e^(s_k)/Σ_(k′) e^(s_(k′))`. Hedefin logiti 1 − *p*ⱼ kadar yukarı, diğer her logit kendi olasılığı kadar aşağı itilir. Bu dersteki bütün kontrastif kayıplar bu çapraz entropinin özel durumudur: "sınıflar" batch'teki diğer örneklerdir.

**Soru 3.** Eğitim kipinde BatchNorm her kanalın ortalamasını ve varyansını o anki batch'ten hesaplar: `x̂_i = (x_i − μ_B)/√(σ_B^2 + ε)`. `μ_B` ve `σ_B^2` batch'teki bütün örneklere bağlıdır. Yani bir örneğin çıkışı, aynı batch'teki diğer örneklere de bağlıdır: örnekler arasında bilgi akar. Sınıflandırmada bu zararsızdır. Kontrastif öğrenmede ise ağ bu akışı "hangi iki görünüm aynı batch'te birlikte?" sorusunu çözmek için kullanabilir. SimCLR (§2.2, Global BN) ve MoCo (§3.3, Shuffling BN) bu sızıntıyı ayrıca önler (Bölüm 8 ve 9).

#### Kendini sına

**Soru 1: b)** Doğru: 2*N* = 512 görünüm var. Çapanın kendisi paydaya girmez (**1**[*k* ≠ *i*]), biri pozitiftir; kalan 2*N* − 2 = 2(*N* − 1) = 510 negatiftir (SimCLR §2.1). 511, paydadaki toplam terim sayısıdır (pozitif dahil). 255 yalnız diğer görüntüleri sayar, ikinci görünümlerini unutur.

**Soru 2: d)** Doğru: negatif payları softmax(*c*ᵢₖ/*τ*)'dur; iki negatifin oranı `e^((c_a−c_b)/τ)` (Bölüm 6). *τ* küçüldükçe oran üstel büyür; kodda *τ* = 0,05'te en sert negatif payın %99,75'ini alır. Eşit itme *τ* → ∞ limitidir.

**Soru 3: a)** Doğru: *h*, *z*'den %10'dan fazla iyidir (SimCLR §4.2). *z* artırmaya karşı değişmez olmaya zorlanır ve renk, yönelim gibi bilgiyi atar (Tablo 3: dönme tahmininde *h* %67,6, *g*(*h*) %25,6). Kodda fark 8,6 puandır. *g* eğitimden sonra atılır.

**Soru 4: c)** Doğru: *m* = 0 iken `θ_k ← θ_q`; kodlayıcı adım adım hızla değişir, farklı adımlarda yazılan anahtarlar karşılaştırılamaz. MoCo §4.1: *m* = 0'da kayıp salınır ve eğitim başarısız olur; *m* = 0,999 en iyisidir (%59,0). "Hiç değişmez" *m* = 1'dir. Kuyruk *m*'den bağımsız dolar.

**Soru 5: b)** Doğru: doğrusal yoklama dondurulmuş temsilin doğrusal ayrılabilirliğini, ince ayar ilklendirmenin kalitesini ölçer (Bölüm 12). İkisi farklı sırada olabilir; MAE bunun bilinen örneğidir (Ders 0012). Çökmüş bir model ince ayarda da rastgele başlangıçtan iyi olmazdı.

### Konu 2: Maskeli otokodlayıcı: MAE

#### Önce hatırla

**Soru 1.** 24*nD*² + 4*n*²*D*. İlk terim izdüşümler ve MLP'dir (*qkv*: 6*nD*², çıkış izdüşümü 2*nD*², MLP 16*nD*²); *n* ile doğrusal büyür. İkinci terim *QK*ᵀ ve *AV* çarpımlarıdır; *n*² ile büyür. Bu derste kodlayıcıya giren belirteç sayısını 4'te birine indireceğiz: ilk terim 4, ikinci terim 16 kat küçülür (Bölüm 8).

**Soru 2.** *f*(*PY*) = *Pf*(*Y*): blok sıra değişimine eşdeğişkendir (permutation equivariant). Satır satır işlemler (LayerNorm, MLP, izdüşümler) permütasyonla değişir; dikkat softmax(*PQK*ᵀ*P*ᵀ)*PV* = *P* softmax(*QK*ᵀ)*V* verir. Bölüm 6'da bu önermeyi çözücüdeki maske belirteçlerine uygulayacağız.

**Soru 3.** Aynı görüntünün iki artırılmış görünümü pozitif çift, batch'teki öteki görüntüler negatiftir; NT-Xent pozitif çiftin benzerliğini artırır. Artırma yoksa iki görünüm aynıdır; model pozitifi kopyalamakla tanır ve anlamlı öznitelik öğrenmesi gerekmez. SimCLR bu yüzden artırma bileşimine çok duyarlıdır. MAE'nin bu bağımlılığı yoktur (Bölüm 11).

#### Kendini sına

**Soru 1: b)** Doğru: *ρ*(*i*) = *i*'nin *σ*'daki yeri. 0 konum 1'de, 1 konum 3'te, 2 konum 2'de, 3 konum 0'da: (1, 3, 2, 0). Denetim: *σ*(*ρ*(0)) = *σ*(1) = 0. (3, 0, 2, 1) *σ*'nın kendisidir; bu permütasyon kendi tersi değildir (Bölüm 4).

**Soru 2: c)** Doğru: maskeli konumların girdisi aynı vektördür (**m**). Çözücü sıra değişimine eşdeğişken olduğundan iki maskeli satırı değiştirmek çıktıyı değiştirmez; bu satırların çıktısı eşit olmak zorundadır (Bölüm 6, önerme; kod bölüm 4'te fark 0). Kodlayıcıdaki konum görünür belirteçlerin içindedir; maske belirteçlerine ulaşmaz.

**Soru 3: a)** Doğru: Bölüm 8'in formülüyle *r* = 0,5'te *n*ₑ = 99, oran 1,86. 1/(1 − *r*) = 2 yalnız kodlayıcının doğrusal terimi için geçerlidir; çözücü ve yama gömme iki durumda aynı olduğu için toplam oran bunun altında kalır. Çözücü baskın değildir: 134 GFLOP'un 10,6'sı.

**Soru 4: d)** Doğru: piksel üretme amacı son katmanları yeniden yapılandırmaya iter; bilgi orada ama doğrusal bir sınıflandırıcıya hazır değil. Bir blok ayarı 73,5'i 81,0'a çıkarır (MAE §4.3). Daha derin çözücü bu özelleşmeyi çözücüye kaydırır ve yoklamayı yükseltir (Tablo 1a). BatchNorm afinsizdir, doğrusal kalır ve bütün yöntemlere aynı uygulanır (Ek A.1).

**Soru 5: b)** Doğru: bağımsız maskede bir yamanın komşu karedeki karşılığı çoğu zaman görünür; model hareketsiz bölgeyi kopyalar (sızıntı). Tüp maskeleme bir konumu bütün zaman ekseninde maskeler; zamansal artıklık yüzünden oran da %90-95'e çıkarılır (VideoMAE §3.3; Ders 0035). Oranı düşürmek görevi daha da kolaylaştırır.

### Konu 3: Öz-damıtma: DINO, DINOv2, DINOv3

#### Önce hatırla

**Soru 1.** *p*ⱼ − *q*ⱼ. Türetme: `H = −Σ_i q_i z_i + ln Σ_k e^(z_k)` (çünkü Σᵢ *q*ᵢ = 1); ∂/∂*z*ⱼ verir −*q*ⱼ + *p*ⱼ. Bu derste *z* = *g*ₛ/*τ*ₛ olacak ve gradyan (*P*ₛ − *P*ₜ)/*τ*ₛ çıkacak (Bölüm 1).

**Soru 2.** −Σ *q* ln *p* = −Σ *q* ln *q* + Σ *q* ln(*q*/*p*). Yalnız KL terimi *p*'ye bağlıdır. `D_KL = 0` iff *p* = *q*: öğrenci öğretmeni birebir kopyalıyor, kayıp *h*(*q*)'ya eşit ve öğrenecek bir şey kalmamış. Bölüm 4'te çöküşü bu terimlerin davranışıyla tanımlayacağız.

**Soru 3.** Kuyruktaki anahtarların aynı kalmaya yakın bir kodlayıcıdan gelmesi gerekir; EMA kodlayıcıyı yavaş değiştirir. SimCLR çok büyük batch ister, çünkü negatifler batch'ten gelir (2*N* − 2 negatif). DINO negatif örnek kullanmaz; çöküşü merkezleme ve keskinleştirmeyle önler (Bölüm 4).

#### Kendini sına

**Soru 1: b)** Doğru: merkezleme tek boyutun üstünlüğünü bastırır ama çıkışı düzgüne iter; keskinleştirme olmadığı için bunu dengeleyen kuvvet yoktur. Bölüm 3'te "yalnız merkezleme" varyantı *h* = 6,931 = ln 1024, KL = 0,000 verir (Şekil 2, 4; DINO §5.3). Birinci seçenek tersi durumdur (merkezleme yok, keskinleştirme var).

**Soru 2: c)** Doğru: her küresel *x* için *x*′ ≠ *x* olan *V* − 1 = 7 görünüm vardır; iki küresel için 2×7 = 14 (Bölüm 2). 16, *x*′ = *x* çiftlerini de sayardı; 12 yalnız yerel görünümleri sayardı (6 × 2).

**Soru 3: d)** Doğru: son adım sütun normalleştirmesidir (her örneğin dağılımı toplam 1), prototip payları 3 yinelemede 1/*K*'ya yakınsar (Örnek 2: (0,4997; 0,5003)). Örnekler yine farklı dağılımlar alabilir (seçenek 1 değil); entropi ln *K* olmaz; KL öğrenciyle ilgilidir ve SK öğretmeni normalize eder.

**Soru 4: a)** Doğru: `X_S QQ^T X_S^T = X_S X_S^T`. Kayıp öznitelikleri değil, yamalar arası benzerlik yapısını ölçer; döndürme bu yapıyı değiştirmez. Sıfır olmaz (Örnek 4: 0,72 kalır); sıfır olması için yapının hedefle aynı olması gerekir. Kod bölüm 2: `‖XQ − X‖_F = 395` iken `ℒ_(Gram) (XQ, X) = 4,8×10^(−28)`.

**Soru 5: b)** Doğru (DINOv3 §4.1-4.2). Makale yama bozulmalarının Darcet ve ark.'nın yüksek norm aykırı yamalarından farklı olduğunu söyler: kayıtlar zaten vardır ve yama normları kararlıdır. Bozulan şey CLS belirteciyle yama çıkışları arasındaki kosinüsün artması ve benzerlik haritalarının gürültülenmesidir. Çözüm `ℒ_(Gram)` ve 10 bin yinelemede bir güncellenen erken Gram öğretmenidir. Seçenek 3 ve 4 makalede önerilen çözümler değildir.

## Ders özeti

- SimCLR aynı görüntünün iki artırılmış görünümünü yaklaştırır, diğerlerini uzaklaştırır; güçlü renk bozma ve kırpma gerekir, izdüşüm başlığı değerlendirmeden önce atılır, büyük batch ister. MoCo momentum kodlayıcı ve negatif kuyruğu ile bunu aşar.
- MAE yamaların %75'ini maskeler; kodlayıcı yalnız görünen yamaları işler, kayıp yalnız maskeli yamalarda hesaplanır. Özellikler doğrusal yoklamada zayıf, ince ayarda güçlüdür.
- DINO negatif örnek kullanmaz; öğrenci EMA öğretmeni taklit eder, merkezleme ve keskinleştirme çöküşü önler. DINOv2 DINO ve iBOT kayıplarını birleştirir; DINOv3 uzun eğitimde bozulan yoğun öznitelikleri Gram anchoring ile korur.

## Gezinme

- Önceki ders: Derin Öğrenme 5.3 — Görü transformer'ları ve yorumlama (yakında)
- Sonraki ders: Derin Öğrenme 5.5 — Nesne tespiti (yakında)
- Aşama dizini: [Derin Öğrenme 5 — Modern bilgisayarlı görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-5/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1:  — Konu 1: Chen, Kornblith, Norouzi, Hinton — [A Simple Framework for Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709) (SimCLR, arXiv 2002.05709). §2.1 çerçeve ve denklem (1) NT-Xent (s. 2), Algoritma 1 (s. 3); §2.2 büyük batch, LARS, Global BN (s. 3); §2.3 değerlendirme protokolü (s. 3); §3.1 artırma bileşimi, Şekil 5-6 (s. 4-5); §3.2 ve Tablo 1 renk bozma gücü (s. 5); §4.2 izdüşüm başlığı, Şekil 8, Tablo 3 (s. 6); §5.1 Tablo 2 (gradyanlar), Tablo 5 (normalleştirme ve sıcaklık) (s. 6-7); §5.2 Şekil 9 batch boyu (s. 7); §6 Tablo 6-8 (s. 7-8); §7 ilgili çalışmalar ve karşılıklı bilgi uyarısı (s. 8); Ek A artırma ayrıntıları (s. 12-13); Ek B.6 doğrusal yoklama (s. 15), Ek B.9 CIFAR-10 ve Şekil B.7 (s. 18).

Kaynak 2:  — Konu 1: He, Fan, Wu, Xie, Girshick — [Momentum Contrast for Unsupervised Visual Representation Learning](https://arxiv.org/abs/1911.05722) (MoCo, arXiv 1911.05722). §2 öncül görev tanımı (s. 2); §3.1 sözlükte arama ve denklem (1) InfoNCE (s. 2); §3.2 kuyruk ve denklem (2) momentum güncellemesi, Şekil 2 üç mekanizma (s. 3); Algoritma 1 (s. 4); §3.3 öncül görev, teknik ayrıntılar, karıştırılmış BN (s. 4); §4 eğitim ayarı (s. 5); §4.1 doğrusal yoklama, Şekil 3, momentum ablasyonu (s. 5).

Kaynak 3:  — Konu 1: Zhang, Lipton, Li, Smola — [Dive into Deep Learning](https://d2l.ai) (çevrim içi PDF). §37.7.3.1 Barber-Agakov sınırı, denklem 37.75; §37.7.4.1-37.7.4.2 InfoNCE kaybı ve alt sınırın ispatı, denklem 37.78-37.80; §37.7.4.3 kesin eleştirmenle tavan, denklem 37.81-37.82.

Kaynak 4: [Prince — Understanding Deep Learning](https://udlbook.github.io/udlbook/) — Konu 1: (MIT Press 2023; PDF sürümü 2026-09-02). §9.3.7 öz-denetimli öğrenme: üretken ve kontrastif aileler. Konu 2: (MIT Press 2023; PDF sürümü 2026-09-02). §9.3.7 öz-denetimli öğrenme, üretken ve kontrastif aileler, Şekil 9.12c (s. 152-153); §12.6.1 BERT ön eğitimi, Şekil 12.10 (s. 220); Böl. 17 notları, "Relation to other models": otokodlayıcı, doğrusal otokodlayıcı ve PCA (s. 345). Konu 3: (MIT Press 2023; PDF sürümü 2026-09-02). Öz-denetimli öğrenme ve kontrastif ile üretken ayrımı: Ders 0012'deki gönderme (§9.3.7).

Kaynak 5: [He ve ark. 2022 — Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377) — Konu 2: (arXiv 2111.06377). §1 (i)-(iii) dil ile görü farkı, Şekil 1 mimari; §2 otokodlayıcı ve DAE; §3 maskeleme, MAE kodlayıcısı, çözücüsü, yeniden yapılandırma hedefi, dipnot 1 (kaybın yalnız maskeli yamada olması), "Simple implementation" (karıştırma ve geri sıralama); §4.1 Şekil 4-5 maske oranı, Tablo 1a-f (çözücü derinliği ve genişliği, maske belirteci, hedef, artırma, maske biçimi), Tablo 2 duvar saati, Şekil 6 maske biçimleri, Şekil 7 eğitim süresi; §4.2 Tablo 3; §4.3 Şekil 9 kısmi ince ayar; §5 Tablo 4-5 COCO ve ADE20K; Ek A.1 ViT yapısı, sinüs-kosinüs konum gömmesi, kukla sınıf belirteci, Tablo 8 ön eğitim ayarı, doğrusal yoklamada afinsiz BatchNorm; Ek B doğrusal yoklama karşılaştırması.

Kaynak 6: [Zhang, Lipton, Li, Smola — Dive into Deep Learning](https://d2l.ai) — Konu 2: (çevrim içi PDF). §11.4.2.2 maskeli dil modelleme amacı, denklem (11.10), tipik oran %15.

Kaynak 7: [Kirillov ve ark. 2023 — Segment Anything](https://arxiv.org/abs/2304.02643) — Konu 2: (arXiv 2304.02643). §3 "Image encoder" (MAE ile ön eğitilmiş ViT); Ek A "Image encoder" (ViT-H/16, pencereli ve küresel dikkat, 16 kat küçültülmüş gömme).

Kaynak 8: [Ravi ve ark. 2024 — SAM 2: Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714) — Konu 2: (arXiv 2408.00714). §4 "Image encoder" (MAE ile ön eğitilmiş Hiera).

Kaynak 9: [Tong ve ark. 2022 — VideoMAE](https://arxiv.org/abs/2203.12602) — Konu 2: (arXiv 2203.12602). §3.1 görüntü MAE'sinin özeti; §3.3 tüp maskeleme ve %90-95 oran.

Kaynak 10:  — Konu 2: Adla anılan, bu aşamaya indirilmeyen çalışmalar: Devlin ve ark. 2019 (BERT); Vincent ve ark. 2008 (gürültü giderici otokodlayıcı); Chen, Xie, He 2021 (MoCo v3); Bao ve ark. 2021 (BEiT). Sayfa ve denklem numarası verilmedi. MoCo v3 ve BYOL sayıları MAE makalesinden aktarıldı.

Kaynak 11:  — Konu 2: PyTorch belgesi: [`torch.argsort`](https://docs.pytorch.org/docs/stable/generated/torch.argsort.html), [`torch.gather`](https://docs.pytorch.org/docs/stable/generated/torch.gather.html). `timm` 1.0.31: `timm.models.vision_transformer.Block`.

Kaynak 12: [Caron ve ark. 2021 — Emerging Properties in Self-Supervised Vision Transformers](https://arxiv.org/abs/2104.14294) — Konu 3: (arXiv 2104.14294). §3.1 öz-damıtma, Denklem 1-4, Şekil 2, Algoritma 1 (s. 3-4); "Teacher network", "Network architecture", "Avoiding collapse" (s. 4); §3.2 uygulama (s. 5); §4.2.2 öz-dikkat haritaları, Şekil 3-4 (s. 7-8); Tablo 2 (doğrusal ve k-NN); Tablo 6 (aktarım ince ayarı); §5.3 çöküş, Denklem 5, Şekil 7 (s. 9); §5.4 Tablo 8 (çoklu kırpım maliyeti); §5.5 Tablo 9 (batch boyu).

Kaynak 13: [Oquab ve ark. 2024 — DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193) — Konu 3: (arXiv 2304.07193). §3 veri işleme (LVD-142M); §4 ayırıcı öz-denetimli ön eğitim: DINO, iBOT, başların ayrılması, Sinkhorn-Knopp, KoLeo, çözünürlük uyarlaması (s. 5-6); §5 verimli uygulama ve damıtma (s. 6-7); §6.1 Tablo 1; §6.4 Tablo 3 (KoLeo ve MIM); §6.5 damıtma; Tablo 5 (ImageNet ince ayarı); Ek: "Dense Recognition Tasks" (s. 15), "PCA of patch features" (s. 17), B.1 (s. 29), Tablo 15 (LVD-142M bileşimi).

Kaynak 14: [Siméoni ve ark. 2025 — DINOv3](https://arxiv.org/abs/2508.10104) — Konu 3: (arXiv 2508.10104). §3.1 veri, §3.2 öğrenme hedefi ve eniyileme, Denklem 1, Tablo 2 (s. 8-10); §4.1 yama tutarlılığı kaybı, Şekil 5-6 (s. 11); §4.2 Gram anchoring, Denklem 2-3, Şekil 7-8 (s. 12-13); §4.3 yüksek çözünürlüklü öznitelik, Şekil 9-10 (s. 13-14); §5.1 yüksek çözünürlük uyarlaması; §5.2 damıtma, çoklu öğrenci damıtma, Şekil 12.

Kaynak 15:  — Konu 3: Adla anılan, bu aşamaya indirilmeyen çalışmalar: Hinton ve ark. (bilgi damıtma); Caron ve ark. 2020 (SwAV, Sinkhorn-Knopp); Zhou ve ark. 2022 (iBOT); Sablayrolles ve ark. 2019 (KoLeo); Darcet ve ark. 2024 (kayıt belirteçleri); Su ve ark. 2024 (RoPE); Vo ve ark. 2024 (hiyerarşik k-means düzenleme). Sayfa ve denklem numarası verilmedi; ilgili ayrıntılar DINOv2 ve DINOv3 makalelerinden aktarıldı.

Kaynak 16:  — Konu 3: Model kartları: `timm/vit_small_patch16_224.dino`, `timm/vit_small_patch14_dinov2.lvd142m`, `timm/vit_small_patch14_reg4_dinov2.lvd142m`, `timm/vit_small_patch16_dinov3.lvd1689m`, `facebook/dinov2-small` (Hugging Face). `timm` 1.0.31: `VisionTransformer.num_prefix_tokens`, `forward_features`.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
